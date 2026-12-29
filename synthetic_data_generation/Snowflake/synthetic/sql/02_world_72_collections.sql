-- =============================================================================
-- SnowTelco world model, part 7c: bill totals, invoice numbers, payments, receipts,
-- collections and prepaid top-ups. Runs after 02_world_71, so the bills include the
-- billing errors and the credits that answer contested bills.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Bill totals with VAT.
CREATE OR REPLACE TABLE W_BILL_TOTAL AS
SELECT b.BILL_N, b.ACCOUNT_N, b.CUST_N, b.MONTH_START, b.BILL_DATE, b.DUE_DATE, b.INVOICE_NO,
       ROUND(SUM((ch.AMOUNT_NET)::NUMBER(38,12))::FLOAT, 2) AS TOTAL_NET,
       ROUND(SUM((ch.AMOUNT_NET)::NUMBER(38,12))::FLOAT * t.VAT_RATE, 2) AS VAT_AMOUNT,
       ROUND(SUM((ch.AMOUNT_NET)::NUMBER(38,12))::FLOAT * (1 + t.VAT_RATE), 2) AS TOTAL_GROSS, t.VAT_RATE
FROM W_BILL b
JOIN W_CHARGE ch ON ch.BILL_N = b.BILL_N
JOIN W_CUST_TRAIT t ON t.CUST_N = b.CUST_N
GROUP BY b.BILL_N, b.ACCOUNT_N, b.CUST_N, b.MONTH_START, b.BILL_DATE, b.DUE_DATE, b.INVOICE_NO, t.VAT_RATE
HAVING SUM((ch.AMOUNT_NET)::NUMBER(38,12))::FLOAT > 0;

-- Invoice numbers: one series per year, numbered without gaps in issue order, as
-- Portuguese invoicing rules require (only bills actually issued are numbered).
CREATE OR REPLACE TABLE W_INVOICE_NO AS
SELECT BILL_N, 'FT ' || YEAR(BILL_DATE) || '/' || LPAD(ROW_NUMBER() OVER (PARTITION BY YEAR(BILL_DATE) ORDER BY BILL_DATE, BILL_N)::VARCHAR, 8, '0') AS INVOICE_NO
FROM W_BILL_TOTAL;
UPDATE W_BILL_TOTAL t SET INVOICE_NO = n.INVOICE_NO FROM W_INVOICE_NO n WHERE n.BILL_N = t.BILL_N;
UPDATE W_BILL b SET INVOICE_NO = n.INVOICE_NO FROM W_INVOICE_NO n WHERE n.BILL_N = b.BILL_N;

-- Payments. Direct debit collects on the due date, or the next TARGET2 day when that is a
-- weekend or bank holiday (SEPA debits settle only on TARGET2 days, W_CAL); ~8.5% of
-- collections fail first time and are presented again or paid by Multibanco reference
-- 5-20 days later (Banco de Portugal: 11.5% of SEPA core debits rejected or returned in
-- 2025 across all sectors; telecom share est.). Others pay with a customer-specific delay,
-- before the service would be suspended; fraud never pays, and a customer who stops paying
-- (W_DEFAULT, 02_world_30) leaves every bill from that service month on unpaid, whatever the
-- payment method. A bill run after the customer left is still collected by direct debit (the
-- mandate stays active), but nobody else pays it.
-- ~12% of customers who leave during the lock-in leave the final bill with the
-- early-termination charge unpaid (est.; direct debits are refused when the customer cancels
-- the mandate on switching), so it goes to collections.
CREATE OR REPLACE TABLE W_PAYMENT AS
WITH pen AS (
  SELECT DISTINCT BILL_N FROM W_CHARGE WHERE CHARGE_TYPE = 'PENALIZACAO'
), b AS (
  SELECT bt.*, c.PAYMENT_METHOD, c.U_PAY_BEHAVIOUR, c.IS_SUBSCRIPTION_FRAUD,
         SYN_U(bt.BILL_N, 'pay') AS U, e.ERROR_N IS NOT NULL AS AFTER_LEAVING, pen.BILL_N IS NOT NULL AS HAS_EXIT_FEE,
         COALESCE(bt.MONTH_START >= d.DEFAULT_MONTH, FALSE) AS IN_DEFAULT
  FROM W_BILL_TOTAL bt JOIN W_CUSTOMER c ON c.CUST_N = bt.CUST_N
  LEFT JOIN W_BILLING_ERROR e ON e.BILL_N = bt.BILL_N AND e.KIND = 'POS_CESSACAO'
  LEFT JOIN pen ON pen.BILL_N = bt.BILL_N
  LEFT JOIN W_DEFAULT d ON d.CUST_N = bt.CUST_N
), p AS (
  SELECT b.BILL_N, b.CUST_N, b.ACCOUNT_N, b.PAYMENT_METHOD, b.TOTAL_GROSS AS AMOUNT,
         CASE
           WHEN b.IS_SUBSCRIPTION_FRAUD OR b.IN_DEFAULT THEN NULL
           WHEN b.AFTER_LEAVING AND b.PAYMENT_METHOD <> 'DEBITO_DIRETO' THEN NULL
           WHEN b.HAS_EXIT_FEE AND SYN_U(b.BILL_N, 'penpay') < 0.12 THEN NULL
           WHEN b.PAYMENT_METHOD = 'DEBITO_DIRETO' AND b.U < 0.085 THEN DATEADD(day, 5 + FLOOR(SYN_U(b.BILL_N, 'retry') * 16), b.DUE_DATE)
           WHEN b.PAYMENT_METHOD = 'DEBITO_DIRETO' THEN b.DUE_DATE
           -- Others pay around the due date, never before the bill is issued.
           ELSE GREATEST(b.BILL_DATE, DATEADD(day, ROUND(-6 + 30 * POWER(b.U_PAY_BEHAVIOUR, 3) + 4 * SYN_N(b.BILL_N, 'delay')), b.DUE_DATE))
         END AS PAY_DRAW,
         b.DUE_DATE
  FROM b
)
SELECT p.BILL_N, p.CUST_N, p.ACCOUNT_N, p.PAYMENT_METHOD, p.AMOUNT,
       IFF(p.PAYMENT_METHOD = 'DEBITO_DIRETO', COALESCE(k.NEXT_TARGET_DAY, p.PAY_DRAW), p.PAY_DRAW) AS PAID_DATE,
       p.DUE_DATE,
       -- The first collection attempt of a direct debit (the due date or the next TARGET2 day).
       IFF(p.PAYMENT_METHOD = 'DEBITO_DIRETO', COALESCE(kd.NEXT_TARGET_DAY, p.DUE_DATE), NULL) AS COLLECTION_DATE,
       NULL::VARCHAR AS RECEIPT_NO
FROM p
LEFT JOIN W_CAL k ON k.D = p.PAY_DRAW
LEFT JOIN W_CAL kd ON kd.D = p.DUE_DATE;
UPDATE W_PAYMENT SET PAID_DATE = NULL WHERE PAID_DATE > (SELECT END_DATE FROM W_PARAM);

-- Receipts (recibos): one per payment, numbered without gaps per year in payment order.
UPDATE W_PAYMENT p SET RECEIPT_NO = r.RECEIPT_NO
FROM (SELECT BILL_N, 'RC ' || YEAR(PAID_DATE) || '/' || LPAD(ROW_NUMBER() OVER (PARTITION BY YEAR(PAID_DATE) ORDER BY PAID_DATE, BILL_N)::VARCHAR, 8, '0') AS RECEIPT_NO
      FROM W_PAYMENT WHERE PAID_DATE IS NOT NULL) r
WHERE r.BILL_N = p.BILL_N;

-- Dunning (Lei 16/2022 art. 127.º and 128.º, REF_COMPLAINT_RULE): a consumer's bill unpaid 10
-- days after the due date gets a written pre-notice with 30 more days to pay; still unpaid,
-- the service is suspended 10 days later (50 days after the due date) and, after 30 days of
-- suspension, the contract ends and the debt is written off. A business customer's case opens
-- 15 days after the due date and the account manager follows up first: suspension after 90
-- days, termination and write-off 30 days later (SnowTelco practice). Only the customers who
-- stopped paying (W_DEFAULT) reach suspension; their service ends then (02_world_30). A bill
-- contested in writing before its suspension date is not suspended while the contestation is
-- open (art. 128.º): rejected, collections resume 15 days after the answer; upheld for the
-- whole bill, the debt is cancelled (and there is no case at all if the answer came before the
-- pre-notice). A customer who stopped paying contests nothing (02_world_71).
CREATE OR REPLACE TABLE W_DUNNING AS
WITH r AS (
  SELECT MAX(IFF(RULE_CODE = 'SUSPENSION_PRENOTICE_SEND_DAYS', VALUE, NULL))::INT AS PRENOTICE_DAYS,
         MAX(IFF(RULE_CODE = 'SUSPENSION_NOTICE_DAYS', VALUE, NULL))::INT
           + MAX(IFF(RULE_CODE = 'SUSPENSION_PRENOTICE_SEND_DAYS', VALUE, NULL))::INT
           + MAX(IFF(RULE_CODE = 'SUSPENSION_EXECUTE_WITHIN_DAYS', VALUE, NULL))::INT AS SUSPEND_DAYS,
         MAX(IFF(RULE_CODE = 'SUSPENSION_PERIOD_DAYS', VALUE, NULL))::INT AS SUSPENSION_PERIOD
  FROM REF_COMPLAINT_RULE
), dsp AS (
  SELECT BILL_N, MIN(WRITTEN_TS)::DATE AS WRITTEN_DATE, MAX(DECIDED_TS)::DATE AS DECIDED_DATE,
         BOOLOR_AGG(KIND = 'POS_CESSACAO' AND OUTCOME = 'PROCEDENTE') AS ANNULLED
  FROM W_DISPUTE GROUP BY BILL_N
), p AS (
  SELECT p.*, c.IS_BUSINESS, IFF(c.IS_BUSINESS, 15, r.PRENOTICE_DAYS) AS NOTICE_AFTER_DAYS,
         IFF(c.IS_BUSINESS, 90, r.SUSPEND_DAYS) AS SUSPEND_AFTER_DAYS, r.SUSPENSION_PERIOD, d.DECIDED_DATE, COALESCE(d.ANNULLED, FALSE) AS ANNULLED,
         COALESCE(d.WRITTEN_DATE < DATEADD(day, IFF(c.IS_BUSINESS, 90, r.SUSPEND_DAYS), p.DUE_DATE), FALSE) AS HOLD, l.CHURN_DATE
  FROM W_PAYMENT p JOIN W_CUSTOMER c ON c.CUST_N = p.CUST_N CROSS JOIN r
  JOIN W_CUST_LIFE l ON l.CUST_N = p.CUST_N
  LEFT JOIN dsp d ON d.BILL_N = p.BILL_N
), q AS (
  SELECT p.*, DATEADD(day, p.NOTICE_AFTER_DAYS, p.DUE_DATE) AS NOTICE_DATE,
         CASE WHEN p.ANNULLED OR (p.HOLD AND p.DECIDED_DATE IS NULL) THEN NULL
              WHEN p.HOLD THEN GREATEST(DATEADD(day, p.SUSPEND_AFTER_DAYS, p.DUE_DATE), DATEADD(day, 15, p.DECIDED_DATE))
              ELSE DATEADD(day, p.SUSPEND_AFTER_DAYS, p.DUE_DATE) END AS SUSPEND_FROM,
         -- A debt is written off when the contract ends, never while the customer still has one
         -- (a fraudulent subscription's first bill can mature before its service is cut).
         GREATEST(DATEADD(day, p.SUSPENSION_PERIOD, SUSPEND_FROM), COALESCE(p.CHURN_DATE, SUSPEND_FROM)) AS WRITE_OFF_FROM
  FROM p
)
SELECT q.BILL_N, q.CUST_N, q.ACCOUNT_N, q.AMOUNT, q.NOTICE_DATE AS CASE_START,
       CASE WHEN q.PAID_DATE IS NOT NULL THEN 'Regularizado'
            WHEN q.ANNULLED THEN 'Anulado (contestação procedente)'
            WHEN q.HOLD AND q.DECIDED_DATE IS NULL THEN 'Suspenso por contestação'
            WHEN q.WRITE_OFF_FROM < (SELECT END_DATE FROM W_PARAM) THEN 'Abatido ao ativo'
            WHEN q.SUSPEND_FROM < (SELECT END_DATE FROM W_PARAM) THEN 'Serviço suspenso'
            ELSE 'Em cobrança' END AS STATUS,
       q.PAID_DATE, q.SUSPEND_AFTER_DAYS, q.SUSPEND_FROM, q.WRITE_OFF_FROM, q.HOLD AS DISPUTE_HOLD
FROM q
WHERE COALESCE(q.PAID_DATE, (SELECT END_DATE FROM W_PARAM)) > q.NOTICE_DATE
  AND q.NOTICE_DATE <= (SELECT END_DATE FROM W_PARAM)
  AND NOT (q.ANNULLED AND q.DECIDED_DATE <= q.NOTICE_DATE);

-- Prepaid renewals and top-ups (no bills; data release V5). The Snow Cartão (CAT_OFFER: 15 GB for
-- each 30 days with a EUR 15 top-up) renews every month on the day of the month the card was
-- activated (the month's last day in a shorter month), and the renewal takes the plan's fee (the
-- price with the customer's VAT) from the card's credit; everything rated against the card
-- (02_world_68: days abroad outside roam like at home, EU fair-use and permanent-roaming
-- surcharges) is taken from it on the day it is used. A prepaid credit never goes below zero, so
-- the customer tops up before a renewal the credit left would not pay for: on the day or up to
-- three days ahead, inside the renewal's month (est.), with the month's use abroad in view (a
-- traveller tops up before leaving). Each customer has a usual amount (EUR 10, 15, 20, 25 or 30,
-- est.) and tops up the smallest multiple of it that covers what the credit lacks; SnowTelco's
-- channels (MB WAY, Multibanco references, Payshop agents) sell top-ups in steps of EUR 5 (est.).
-- Every top-up being a multiple of the usual amount U, the top-ups up to a renewal add up to
-- U x CEIL(what the renewals so far took / U), so each top-up is the step between two such sums.
-- A card renews, and tops up, while it is active: 02_world_60 gives it usage every day until it
-- ends (02_world_30), so its plan was paid until then. A card activated before the data starts
-- carries in the credit its first days need before its first renewal (est.: the credit carried
-- in is unknown; 02_world_99f).
CREATE OR REPLACE TABLE W_PREPAID_CYCLE AS
WITH c AS (
  SELECT lm.LINE_N, lm.CUST_N, l.START_DATE, lm.MONTH_START, lm.MONTH_IDX, lm.ACT_FROM, lm.ACT_TO, l.OFFER_CODE,
         DATEADD(day, LEAST(DAY(l.START_DATE), DAY(LAST_DAY(lm.MONTH_START))) - 1, lm.MONTH_START) AS RENEWAL_DATE,
         -- usual top-up per card (est.): EUR 10 10%, EUR 15 60% (the plan's own amount), EUR 20 18%, EUR 25 6%, EUR 30 6%
         CASE WHEN SYN_U(lm.LINE_N, '72_tuhab') < 0.10 THEN 10 WHEN SYN_U(lm.LINE_N, '72_tuhab') < 0.70 THEN 15
              WHEN SYN_U(lm.LINE_N, '72_tuhab') < 0.88 THEN 20 WHEN SYN_U(lm.LINE_N, '72_tuhab') < 0.94 THEN 25 ELSE 30 END AS USUAL_AMOUNT
  FROM W_LINE_MONTH lm
  JOIN W_LINE l ON l.LINE_N = lm.LINE_N
  WHERE l.COMPONENT = 'MOBILE_PREPAID'
), r AS (
  -- each record rated against a card, with VAT, in cents, in the cycle of the renewal before it
  SELECT r.LINE_N,
         IFF(r.D >= DATEADD(day, LEAST(DAY(l.START_DATE), DAY(LAST_DAY(r.D))) - 1, DATE_TRUNC(month, r.D)),
             DATE_TRUNC(month, r.D), DATEADD(month, -1, DATE_TRUNC(month, r.D)))::DATE AS CYCLE_MONTH,
         SUM(ROUND(r.AMOUNT_NET * (1 + ct.VAT_RATE), 2)::NUMBER(38, 2)) AS RATED
  FROM W_RATED_USAGE r
  JOIN W_LINE l ON l.LINE_N = r.LINE_N AND l.COMPONENT = 'MOBILE_PREPAID'
  JOIN W_CUST_TRAIT ct ON ct.CUST_N = r.CUST_N
  GROUP BY 1, 2
), k AS (
  -- one renewal a month, while the card is active and inside the data
  SELECT c.*, ROUND(pr.MONTHLY_NET_EUR * (1 + ct.VAT_RATE), 2)::NUMBER(38, 2) AS FEE, COALESCE(r.RATED, 0)::NUMBER(38, 2) AS RATED
  FROM c
  JOIN W_CUST_TRAIT ct ON ct.CUST_N = c.CUST_N
  JOIN CAT_PRICE pr ON pr.OFFER_CODE = c.OFFER_CODE AND c.RENEWAL_DATE BETWEEN pr.VALID_FROM AND COALESCE(pr.VALID_TO, '9999-12-31')
  LEFT JOIN r ON r.LINE_N = c.LINE_N AND r.CYCLE_MONTH = c.MONTH_START
  WHERE c.RENEWAL_DATE BETWEEN c.ACT_FROM AND c.ACT_TO AND c.RENEWAL_DATE <= (SELECT END_DATE FROM W_PARAM)
), n AS (
  SELECT k.*, SUM(k.FEE + k.RATED) OVER (PARTITION BY k.LINE_N ORDER BY k.MONTH_START ROWS UNBOUNDED PRECEDING) AS NEEDS_CUM,
         (k.USUAL_AMOUNT * CEIL(NEEDS_CUM / k.USUAL_AMOUNT))::NUMBER(38, 2) AS TOPUPS_CUM
  FROM k
)
SELECT n.LINE_N, n.CUST_N, n.MONTH_START, n.MONTH_IDX, n.RENEWAL_DATE, n.USUAL_AMOUNT, n.FEE, n.RATED, n.NEEDS_CUM, n.TOPUPS_CUM,
       (n.TOPUPS_CUM - LAG(n.TOPUPS_CUM, 1, 0) OVER (PARTITION BY n.LINE_N ORDER BY n.MONTH_START))::NUMBER(38, 2) AS TOPUP_AMOUNT,
       -- 0 to 3 days ahead of the renewal (est.: 40%, 30%, 20%, 10%), never before the month or the card
       IFF(TOPUP_AMOUNT > 0,
           GREATEST(DATEADD(day, -CASE WHEN SYN_U2(n.LINE_N, n.MONTH_IDX, '72_tulead') < 0.40 THEN 0 WHEN SYN_U2(n.LINE_N, n.MONTH_IDX, '72_tulead') < 0.70 THEN 1
                                       WHEN SYN_U2(n.LINE_N, n.MONTH_IDX, '72_tulead') < 0.90 THEN 2 ELSE 3 END, n.RENEWAL_DATE),
                    n.MONTH_START, n.START_DATE), NULL) AS TOPUP_DATE,
       IFF(TOPUP_AMOUNT > 0, IFF(SYN_U2(n.LINE_N, n.MONTH_IDX, 'tuch') < 0.55, 'MBWAY', IFF(SYN_U2(n.LINE_N, n.MONTH_IDX, 'tuch') < 0.85, 'MULTIBANCO', 'PAYSHOP')),
           NULL)::VARCHAR AS CHANNEL,
       -- what the cycle leaves before the next renewal's top-up
       (n.TOPUPS_CUM - n.NEEDS_CUM)::NUMBER(38, 2) AS CREDIT_AFTER
FROM n;

-- The top-ups: at most one per card and month, in the month of the renewal it pays for.
CREATE OR REPLACE TABLE W_TOPUP AS
SELECT LINE_N, CUST_N, TOPUP_DATE, TOPUP_AMOUNT::NUMBER(4, 0) AS AMOUNT, CHANNEL
FROM W_PREPAID_CYCLE
WHERE TOPUP_AMOUNT > 0;

SELECT CASE WHEN COUNT(INVOICE_NO) < COUNT(*) OR COUNT(DISTINCT INVOICE_NO) < COUNT(*) THEN 'CHECK FAILED (billing): invoice numbers missing or repeated'
            WHEN (SELECT COUNT_IF(PAID_DATE IS NOT NULL) - COUNT(DISTINCT RECEIPT_NO) FROM W_PAYMENT) <> 0
              THEN 'CHECK FAILED (billing): receipt numbers missing or repeated'
            WHEN (SELECT COUNT(*) FROM W_PAYMENT p JOIN W_BILL_TOTAL t ON t.BILL_N = p.BILL_N WHERE p.PAID_DATE < t.BILL_DATE) > 0
              THEN 'CHECK FAILED (billing): payments before the bill date'
            WHEN (SELECT COUNT(*) FROM W_PAYMENT p JOIN W_CAL k ON k.D = p.PAID_DATE WHERE p.PAYMENT_METHOD = 'DEBITO_DIRETO' AND NOT k.IS_TARGET_DAY) > 0
              THEN 'CHECK FAILED (billing): direct debits collected on a day TARGET2 is closed'
            WHEN (SELECT COUNT(*) FROM W_TOPUP t JOIN W_LINE l ON l.LINE_N = t.LINE_N
                  WHERE t.TOPUP_DATE < l.START_DATE OR t.TOPUP_DATE > COALESCE(l.END_DATE, '9999-12-31')) > 0
              THEN 'CHECK FAILED (billing): top-ups outside the line''s life'
            WHEN (SELECT COUNT_IF(DAY(TOPUP_DATE) >= 28) FROM W_TOPUP) = 0
              THEN 'CHECK FAILED (billing): no top-ups on the 28th to 31st of a month'
            WHEN (SELECT COUNT(*) - COUNT(DISTINCT LINE_N, DATE_TRUNC(month, TOPUP_DATE)) FROM W_TOPUP) <> 0
              THEN 'CHECK FAILED (billing): two top-ups of a prepaid card in one month'
            WHEN (SELECT COUNT(*) FROM W_PREPAID_CYCLE
                  WHERE CREDIT_AFTER < 0 OR TOPUP_AMOUNT < 0
                     OR (TOPUP_AMOUNT > 0 AND (TOPUP_DATE > RENEWAL_DATE OR TOPUP_DATE < MONTH_START OR MOD(TOPUP_AMOUNT, USUAL_AMOUNT) <> 0))) > 0
              THEN 'CHECK FAILED (billing): a prepaid card left below zero, or a top-up after the renewal it pays for or not a multiple of the card''s usual amount'
            WHEN (SELECT COUNT(*) FROM W_BILL b WHERE NOT EXISTS (SELECT 1 FROM W_BILL_TOTAL t WHERE t.BILL_N = b.BILL_N)
                    AND EXISTS (SELECT 1 FROM W_CHARGE ch WHERE ch.BILL_N = b.BILL_N AND ch.CHARGE_TYPE IN ('AJUSTE', 'BONIFICACAO'))) > 0
              THEN 'CHECK FAILED (billing): a credit made a bill zero or negative, so it was never issued'
            WHEN (SELECT COUNT(*) FROM W_DISPUTE d JOIN W_BILL b ON b.BILL_N = d.BILL_N WHERE b.INVOICE_NO IS NULL)
                 + (SELECT COUNT(*) FROM W_BILLING_ERROR e JOIN W_BILL b ON b.BILL_N = e.BILL_N WHERE b.INVOICE_NO IS NULL) > 0
              THEN 'CHECK FAILED (billing): a billing error or contestation on a bill that was never issued'
            WHEN (SELECT COUNT(*) FROM W_DUNNING d
                  JOIN (SELECT BILL_N, MIN(WRITTEN_TS)::DATE AS W0, MAX(DECIDED_TS)::DATE AS W1 FROM W_DISPUTE WHERE WRITTEN_TS IS NOT NULL GROUP BY 1) x
                    ON x.BILL_N = d.BILL_N
                  WHERE d.SUSPEND_FROM BETWEEN x.W0 AND COALESCE(x.W1, '9999-12-31')) > 0
              THEN 'CHECK FAILED (billing): service suspended while a written contestation of the bill was open'
            WHEN (SELECT COUNT(*) FROM W_DUNNING WHERE STATUS = 'Abatido ao ativo'
                    AND BILL_N IN (SELECT BILL_N FROM W_DISPUTE WHERE KIND = 'POS_CESSACAO' AND OUTCOME = 'PROCEDENTE')) > 0
              THEN 'CHECK FAILED (billing): an annulled bill was written off'
            WHEN (SELECT COUNT(*) FROM W_DUNNING d JOIN W_CUST_LIFE l ON l.CUST_N = d.CUST_N
                  WHERE d.STATUS = 'Abatido ao ativo' AND COALESCE(l.CHURN_DATE, '9999-12-31') > d.WRITE_OFF_FROM) > 0
              THEN 'CHECK FAILED (billing): a bill written off while the customer still has a contract'
            -- (fraudulent subscriptions are cut by the fraud review, on its own date)
            WHEN (SELECT COUNT(*) FROM W_DUNNING d JOIN W_CUST_LIFE l ON l.CUST_N = d.CUST_N
                  JOIN W_CUSTOMER c ON c.CUST_N = d.CUST_N AND NOT c.IS_SUBSCRIPTION_FRAUD
                  WHERE d.SUSPEND_FROM <= (SELECT END_DATE FROM W_PARAM) AND d.PAID_DATE IS NULL AND NOT d.DISPUTE_HOLD
                    AND COALESCE(l.CHURN_DATE, '9999-12-31') > d.SUSPEND_FROM) > 0
              THEN 'CHECK FAILED (billing): a service suspended for non-payment that is still in use'
            ELSE 'billing OK: ' || COUNT(*) || ' bills, avg gross ' || ROUND(AVG(TOTAL_GROSS), 2) || ' EUR; payments '
                 || (SELECT COUNT_IF(PAID_DATE IS NOT NULL) FROM W_PAYMENT) || '; dunning cases ' || (SELECT COUNT(*) FROM W_DUNNING)
                 || ' (' || (SELECT COUNT_IF(DISPUTE_HOLD) FROM W_DUNNING) || ' held by a written contestation, '
                 || (SELECT COUNT_IF(STATUS LIKE 'Anulado%') FROM W_DUNNING) || ' annulled); top-ups ' || (SELECT COUNT(*) FROM W_TOPUP)
                 || ' (EUR ' || (SELECT ROUND(SUM(AMOUNT) / 1e6, 1) FROM W_TOPUP) || 'M) to ' || (SELECT COUNT(*) FROM W_PREPAID_CYCLE)
                 || ' prepaid renewals' END
FROM W_BILL_TOTAL;
