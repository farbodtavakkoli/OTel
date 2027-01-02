-- =============================================================================
-- SnowTelco world model, part 9f (data release V5): payments. Payment agreements on
-- bills in dunning, contestations withdrawn once the charge is explained, refunds of
-- credit notes on paid bills, handsets paid at checkout, and each prepaid card's credit
-- (its top-ups, renewals and rated usage). Runs after every other layer and creates only its own
-- tables; its draws are labelled 99f_.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- -----------------------------------------------------------------------------
-- Payment agreements (acordos de pagamento). A customer who asks about a bill while one of
-- their bills is in dunning (the pre-notice sent and the bill unpaid, 02_world_72) agrees in
-- 60% of these contacts (est.) when the debt will be paid: one payment by a date 2 to 10 days
-- ahead (est.), before the suspension date or, once suspended, before termination. A customer
-- who stopped paying (W_DEFAULT) and owes EUR 150 or more (est.) is offered instalments
-- instead: up to six monthly payments of about EUR 50 (est.), the first by that date. The
-- outcome is the payment recorded for the bill (W_PAYMENT holds one per bill): paid by the
-- date, kept; paid later, kept late; unpaid once the date has passed, broken, and the case goes
-- on to suspension and write-off on 02_world_72's dates; unpaid with the date still to come at
-- the end of the data, open. A plan of several instalments is never kept: every paying customer
-- clears an overdue bill in one payment before the next one falls overdue, so only customers
-- who stopped paying, and never pay, have plans of several instalments. Collection calls are
-- not modelled, so agreements come only from these contacts; a debt already written off goes
-- to recovery, with no agreement.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_PAYMENT_AGREEMENT AS
WITH p AS (
  SELECT END_DATE FROM W_PARAM
), c AS (
  SELECT k.CONTACT_N, k.CUST_N, k.CONTACT_TS, k.CHANNEL, d.ACCOUNT_N, d.BILL_N, d.AMOUNT, d.PAID_DATE,
         IFF(k.CONTACT_TS::DATE < d.SUSPEND_FROM, d.SUSPEND_FROM, d.WRITE_OFF_FROM) AS DEADLINE
  FROM W_CONTACT k
  CROSS JOIN p
  JOIN W_DUNNING d ON d.CUST_N = k.CUST_N AND k.CONTACT_TS::DATE >= d.CASE_START
   AND k.CONTACT_TS::DATE <= COALESCE(d.PAID_DATE, p.END_DATE) AND k.CONTACT_TS::DATE < COALESCE(d.WRITE_OFF_FROM, '9999-12-31')
  WHERE k.REASON = 'Dúvida sobre fatura'
), a AS (
  -- Each contact settles every case of the account open at the time; the first contact that
  -- reaches an agreement on the account's oldest open bill makes it.
  SELECT c.CONTACT_N, c.CUST_N, c.ACCOUNT_N, c.CONTACT_TS, c.CHANNEL, MIN(c.BILL_N) AS AGREEMENT_N, COUNT(*) AS BILLS,
         COUNT(c.PAID_DATE) AS BILLS_PAID, MAX(c.PAID_DATE) AS PAID_DATE, SUM((c.AMOUNT)::NUMBER(38,12))::NUMBER(38, 2) AS DEBT,
         MIN(c.DEADLINE) AS DEADLINE
  FROM c
  WHERE SYN_U(c.CONTACT_N, '99f_pa') < 0.60
  GROUP BY c.CONTACT_N, c.CUST_N, c.ACCOUNT_N, c.CONTACT_TS, c.CHANNEL
  QUALIFY ROW_NUMBER() OVER (PARTITION BY MIN(c.BILL_N) ORDER BY c.CONTACT_TS, c.CONTACT_N) = 1
), s AS (
  -- A debt left unpaid by a customer who stopped paying gets instalments; a paying customer with
  -- two bills in dunning at once (a handful in the data) is left out.
  SELECT a.*, cu.PAYMENT_METHOD, COALESCE(df.CUST_N IS NOT NULL AND a.BILLS_PAID < a.BILLS, FALSE) AS IN_DEFAULT,
         IFF(IN_DEFAULT AND a.DEBT >= 150, LEAST(6, CEIL(a.DEBT / 50)), 1)::INT AS INSTALMENTS,
         LEAST(GREATEST(a.CONTACT_TS::DATE, DATEADD(day, -1, COALESCE(a.DEADLINE, DATEADD(day, 30, a.CONTACT_TS::DATE)))),
               DATEADD(day, 2 + FLOOR(9 * SYN_U(a.AGREEMENT_N, '99f_pad'))::INT, a.CONTACT_TS::DATE)) AS FIRST_DUE
  FROM a
  JOIN W_CUSTOMER cu ON cu.CUST_N = a.CUST_N
  LEFT JOIN W_DEFAULT df ON df.CUST_N = a.CUST_N
  WHERE (df.CUST_N IS NOT NULL AND a.BILLS_PAID < a.BILLS) OR a.BILLS = 1
)
SELECT s.AGREEMENT_N, s.CONTACT_N, s.CUST_N, s.ACCOUNT_N, s.CONTACT_TS AS AGREED_TS, s.CHANNEL, s.PAYMENT_METHOD, s.IN_DEFAULT,
       s.BILLS, s.DEBT AS TOTAL_AMOUNT, s.INSTALMENTS, (CEIL(s.DEBT * 100 / s.INSTALMENTS) / 100)::NUMBER(38, 2) AS MAX_AMOUNT,
       s.FIRST_DUE, DATEADD(month, s.INSTALMENTS - 1, s.FIRST_DUE) AS LAST_DUE, s.PAID_DATE,
       CASE WHEN s.BILLS_PAID = s.BILLS AND s.PAID_DATE <= s.FIRST_DUE THEN 'Cumprido'
            WHEN s.BILLS_PAID = s.BILLS THEN 'Cumprido com atraso'
            WHEN s.FIRST_DUE <= p.END_DATE THEN 'Incumprido'
            ELSE 'Em curso' END::VARCHAR AS STATUS,
       CASE WHEN s.BILLS_PAID = s.BILLS THEN s.PAID_DATE WHEN s.FIRST_DUE <= p.END_DATE THEN DATEADD(day, 1, s.FIRST_DUE) END AS ENDED_ON,
       'AP-' || YEAR(s.CONTACT_TS) || '-' || LPAD(ROW_NUMBER() OVER (PARTITION BY YEAR(s.CONTACT_TS) ORDER BY s.CONTACT_TS, s.AGREEMENT_N)::VARCHAR, 6, '0') AS AGREEMENT_ID
FROM s CROSS JOIN p;

-- -----------------------------------------------------------------------------
-- Contestations withdrawn (desistências). A customer who asks about a correctly billed charge
-- on the bill just received (roaming outside the EU of EUR 15 or more, three or more extra data
-- packs, the first bill after a price rise: 02_world_71's candidates) sometimes contests it and,
-- once the charge is explained, withdraws: 8% of the contestations of correct charges (est.), so
-- each kind's withdrawals are 8/92 of its contestations in 02_world_71, drawn among the bill
-- queries (W_CONTACT 'Dúvida sobre fatura') on bills nobody contested. The contestation opens at
-- the query and is withdrawn 1 to 4 working days later (est.), before an answer would come
-- (02_world_71 answers in about 4 working days), between 10:00 and 19:00: mostly when the back
-- office calls back with the explanation, otherwise by e-mail or in the app (est.). Queries made
-- while a bill is in dunning are left out (they are the payment agreements above), as are the
-- bills of customers who had stopped paying (they contest nothing, 02_world_71).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_DISPUTE_WITHDRAWN AS
WITH p AS (
  SELECT END_DATE FROM W_PARAM
), dk AS (
  SELECT DISTINCT k.CONTACT_N
  FROM W_CONTACT k CROSS JOIN p
  JOIN W_DUNNING d ON d.CUST_N = k.CUST_N AND k.CONTACT_TS::DATE >= d.CASE_START AND k.CONTACT_TS::DATE <= COALESCE(d.PAID_DATE, p.END_DATE)
  WHERE k.REASON = 'Dúvida sobre fatura'
), qb AS (
  -- The bill a query is about: the customer's latest issued bill, received in the last 30 days.
  SELECT k.CONTACT_N, k.CUST_N, k.CONTACT_TS, k.CHANNEL, t.BILL_N, t.ACCOUNT_N, t.BILL_DATE, t.DUE_DATE, t.INVOICE_NO, t.MONTH_START
  FROM W_CONTACT k
  LEFT JOIN dk ON dk.CONTACT_N = k.CONTACT_N
  JOIN W_BILL_TOTAL t ON t.CUST_N = k.CUST_N AND t.BILL_DATE <= k.CONTACT_TS::DATE AND k.CONTACT_TS::DATE < DATEADD(day, 30, t.BILL_DATE)
  WHERE k.REASON = 'Dúvida sobre fatura' AND dk.CONTACT_N IS NULL
  QUALIFY ROW_NUMBER() OVER (PARTITION BY k.CONTACT_N ORDER BY t.BILL_DATE DESC, t.BILL_N DESC) = 1
), cand AS (
  SELECT ch.BILL_N, 'ROAMING'::VARCHAR AS KIND, ch.CHARGE_N, ch.AMOUNT_NET AS CONTESTED_NET
  FROM W_CHARGE ch WHERE ch.CHARGE_TYPE = 'USO_ROAMING' AND ch.AMOUNT_NET >= 15
  UNION ALL
  SELECT ch.BILL_N, 'PACOTES_DADOS', ch.CHARGE_N, ch.AMOUNT_NET
  FROM W_CHARGE ch WHERE ch.CHARGE_TYPE = 'USO_DADOS' AND ch.AMOUNT_NET >= 13.88
  UNION ALL
  SELECT ch.BILL_N, 'ATUALIZACAO_PRECO', ch.CHARGE_N, ROUND(pr.MONTHLY_NET_EUR - pp.MONTHLY_NET_EUR, 2)
  FROM W_CHARGE ch
  JOIN W_BILL b ON b.BILL_N = ch.BILL_N
  JOIN W_SUBSCRIPTION s ON s.SUB_N = ch.SUB_N
  JOIN CAT_PRICE pr ON pr.OFFER_CODE = s.OFFER_CODE AND pr.VALID_FROM = ch.PRICE_FROM AND pr.VALID_FROM = b.MONTH_START
  JOIN CAT_PRICE pp ON pp.OFFER_CODE = pr.OFFER_CODE AND pp.VALID_TO = DATEADD(day, -1, pr.VALID_FROM)
  WHERE ch.CHARGE_TYPE = 'RECORRENTE' AND ch.ADDON_LINE_N IS NULL AND pr.VALID_FROM IN ('2025-02-01', '2026-02-01')
    AND pr.MONTHLY_NET_EUR > pp.MONTHLY_NET_EUR
), qc AS (
  -- A query on a bill with a contestable charge, the largest one on the bill.
  SELECT qb.*, cd.KIND, cd.CHARGE_N, cd.CONTESTED_NET
  FROM qb
  JOIN cand cd ON cd.BILL_N = qb.BILL_N
  LEFT JOIN (SELECT DISTINCT BILL_N FROM W_DISPUTE) dp ON dp.BILL_N = qb.BILL_N
  LEFT JOIN W_DEFAULT df ON df.CUST_N = qb.CUST_N AND qb.MONTH_START >= df.DEFAULT_MONTH
  WHERE dp.BILL_N IS NULL AND df.CUST_N IS NULL
  QUALIFY ROW_NUMBER() OVER (PARTITION BY qb.CONTACT_N ORDER BY cd.CONTESTED_NET DESC, cd.KIND, cd.CHARGE_N) = 1
), kf AS (
  SELECT q.KIND, 0.08 / 0.92 * d.N / q.N AS P
  FROM (SELECT KIND, COUNT(*) AS N FROM qc GROUP BY 1) q
  JOIN (SELECT KIND, COUNT(*) AS N FROM W_DISPUTE GROUP BY 1) d ON d.KIND = q.KIND
), w AS (
  SELECT qc.*, k0.OFFICE_IDX AS OPEN_IDX
  FROM qc
  JOIN kf ON kf.KIND = qc.KIND
  JOIN W_CAL k0 ON k0.D = qc.CONTACT_TS::DATE
  WHERE SYN_U(qc.CONTACT_N, '99f_wd') < kf.P
  QUALIFY ROW_NUMBER() OVER (PARTITION BY qc.BILL_N ORDER BY qc.CONTACT_TS, qc.CONTACT_N) = 1
), x AS (
  SELECT w.CONTACT_N AS WITHDRAWN_N, w.CONTACT_N, w.CUST_N, w.ACCOUNT_N, w.BILL_N, w.INVOICE_NO, w.MONTH_START, w.DUE_DATE, w.CHARGE_N,
         w.KIND, w.CONTESTED_NET, w.CONTACT_TS AS OPENED_TS, w.CHANNEL,
         DATEADD(minute, 600 + FLOOR(540 * SYN_U(w.CONTACT_N, '99f_wdm'))::INT, k1.D::TIMESTAMP_NTZ) AS WITHDRAWN_TS,
         CASE WHEN SYN_U(w.CONTACT_N, '99f_wdv') < 0.70 THEN 'Contacto telefónico da SnowTelco'
              WHEN SYN_U(w.CONTACT_N, '99f_wdv') < 0.90 THEN 'E-mail' ELSE 'App Snow' END::VARCHAR AS WITHDRAWN_VIA
  FROM w
  JOIN W_CAL k1 ON k1.OFFICE_IDX = w.OPEN_IDX + 1 + FLOOR(4 * SYN_U(w.CONTACT_N, '99f_wdd'))::INT AND k1.IS_OFFICE_DAY
)
SELECT x.*,
       'MCD-' || YEAR(x.OPENED_TS) || '-' || LPAD(ROW_NUMBER() OVER (PARTITION BY YEAR(x.OPENED_TS) ORDER BY x.OPENED_TS, x.WITHDRAWN_N)::VARCHAR, 6, '0') AS WITHDRAWN_ID
FROM x CROSS JOIN p
WHERE x.WITHDRAWN_TS < DATEADD(day, 1, p.END_DATE);

-- -----------------------------------------------------------------------------
-- Refunds (reembolsos). A credit note on a bill the customer had paid (02_world_71: a bill
-- annulled because it came after the contract ended, or a credit the next bill could not take)
-- is paid back 2 to 5 working days after the note, or after the payment when the bill was paid
-- later (est.): to the IBAN of the direct-debit mandate, back onto the card, by MB WAY, or by
-- transfer to the IBAN a Multibanco or bank-transfer payer gives. Never more than was paid. A
-- credit note on an unpaid bill only lowers the debt; refunds due after the end of the data are
-- still to be made.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_REFUND AS
WITH r AS (
  SELECT n.CN_N AS REFUND_N, n.CN_N, n.NC_NO, n.DISPUTE_N, n.KIND, n.CUST_N, n.ACCOUNT_N, n.BILL_N, b.INVOICE_NO, n.ISSUE_DATE, p.PAID_DATE,
         c.PAYMENT_METHOD, LEAST((-n.GROSS)::NUMBER(38, 2), (p.AMOUNT)::NUMBER(38, 2)) AS AMOUNT, k1.D AS REFUND_DATE
  FROM W_CREDIT_NOTE n
  JOIN W_PAYMENT p ON p.BILL_N = n.BILL_N AND p.PAID_DATE IS NOT NULL
  JOIN W_BILL b ON b.BILL_N = n.BILL_N
  JOIN W_CUSTOMER c ON c.CUST_N = n.CUST_N
  JOIN W_CAL k0 ON k0.D = GREATEST(n.ISSUE_DATE, p.PAID_DATE)
  JOIN W_CAL k1 ON k1.OFFICE_IDX = k0.OFFICE_IDX + 2 + FLOOR(4 * SYN_U(n.CN_N, '99f_rfd'))::INT AND k1.IS_OFFICE_DAY
  WHERE k1.D <= (SELECT END_DATE FROM W_PARAM)
)
SELECT r.*,
       CASE r.PAYMENT_METHOD WHEN 'DEBITO_DIRETO' THEN 'Transferência para o IBAN da autorização de débito'
                             WHEN 'CARTAO' THEN 'Estorno no cartão' WHEN 'MBWAY' THEN 'MB WAY'
                             ELSE 'Transferência para o IBAN indicado pelo cliente' END::VARCHAR AS REFUND_VIA,
       'REE ' || YEAR(r.REFUND_DATE) || '/' || LPAD(ROW_NUMBER() OVER (PARTITION BY YEAR(r.REFUND_DATE) ORDER BY r.REFUND_DATE, r.REFUND_N)::VARCHAR, 6, '0') AS REFUND_NO
FROM r;

-- -----------------------------------------------------------------------------
-- Handsets paid at checkout (vendas a pronto pagamento). 02_world_40 gives 38% of postpaid
-- lines a handset bought from SnowTelco (est.), and no bill charges one, so it was paid with the
-- order: at the counter in a shop, at checkout in the online shop, or, for telesales, by
-- Multibanco reference or MB WAY before it ships (est.). One payment per order, for all its
-- handsets, each at its launch price (REF_HANDSET: the RRP with VAT, est.) less 10% for every
-- full year since launch, down to half (est.), ending in ,99. Dealers (channel 4) take the
-- payment themselves, business account managers (5) invoice the company and door-to-door
-- sellers (6) carry no handsets (est.), so their handsets have no SnowTelco payment here. The
-- payment mix (est.): shop 70% card, 20% MB WAY, 10% cash; online 45% card, 40% MB WAY, 15%
-- Multibanco reference, paid within 2 days; telesales 60% Multibanco reference, 40% MB WAY.
-- Shops take payments from 10:00 to 20:00, the online shop at any hour from 08:00 (est.). A
-- payment never falls after the handset was shipped or the line started. Each sale gets an
-- invoice-receipt (fatura-recibo, FR series, numbered without gaps per year).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_CHECKOUT_SALE AS
WITH h AS (
  SELECT d.DEVICE_N, d.INSTALL_DATE, d.BRAND, d.MODEL, i.ORDER_N, i.SUB_N, o.CUST_N, o.SALES_CHANNEL, o.ORDER_DATE, o.ORDER_TYPE, o.IS_BUSINESS,
         CEIL(rh.LAUNCH_PRICE_EUR * GREATEST(0.5, 1 - 0.10 * FLOOR(DATEDIFF(month, rh.LAUNCH_DATE, o.ORDER_DATE) / 12))) - 0.01 AS PRICE
  FROM W_DEVICE d
  JOIN W_ORDER_ITEM i ON i.LINE_N = d.LINE_N AND i.ORDER_TYPE <> 'CESSACAO'
  JOIN W_ORDER o ON o.ORDER_N = i.ORDER_N
  JOIN REF_HANDSET rh ON rh.BRAND = d.BRAND AND rh.MODEL = d.MODEL
  WHERE d.DEVICE_TYPE = 'HANDSET' AND d.INSTALL_DATE >= (SELECT START_DATE FROM W_PARAM) AND o.SALES_CHANNEL IN (1, 2, 3)
  QUALIFY ROW_NUMBER() OVER (PARTITION BY d.DEVICE_N ORDER BY o.ORDER_DATE, o.ORDER_N) = 1
), oi AS (
  -- The offering order item each order's handsets were sold with, numbered as loads/orders.py does.
  SELECT ORDER_N, SUB_N, ORDER_N * 10000 + DENSE_RANK() OVER (PARTITION BY ORDER_N ORDER BY SUB_N) AS OFFER_ITEM_N
  FROM (SELECT DISTINCT ORDER_N, SUB_N FROM W_ORDER_ITEM)
), o AS (
  SELECT h.ORDER_N, h.CUST_N, h.SALES_CHANNEL, h.ORDER_DATE, h.ORDER_TYPE, h.IS_BUSINESS, MIN(oi.OFFER_ITEM_N) AS OFFER_ITEM_N,
         COUNT(*) AS HANDSETS, SUM((h.PRICE)::NUMBER(38, 2)) AS AMOUNT, MIN(h.INSTALL_DATE) AS HANDED_OVER,
         LISTAGG(h.BRAND || ' ' || h.MODEL, ', ') WITHIN GROUP (ORDER BY h.DEVICE_N) AS ITEMS
  FROM h JOIN oi ON oi.ORDER_N = h.ORDER_N AND oi.SUB_N = h.SUB_N
  GROUP BY h.ORDER_N, h.CUST_N, h.SALES_CHANNEL, h.ORDER_DATE, h.ORDER_TYPE, h.IS_BUSINESS
), m AS (
  SELECT o.*, sh.SHIPPED_DATE, SYN_U(o.ORDER_N, '99f_ckpm') AS U,
         CASE o.SALES_CHANNEL
           WHEN 1 THEN CASE WHEN U < 0.70 THEN 'CARTAO' WHEN U < 0.90 THEN 'MBWAY' ELSE 'NUMERARIO' END
           WHEN 2 THEN CASE WHEN U < 0.45 THEN 'CARTAO' WHEN U < 0.85 THEN 'MBWAY' ELSE 'MULTIBANCO' END
           ELSE IFF(U < 0.60, 'MULTIBANCO', 'MBWAY') END::VARCHAR AS PAYMENT_METHOD
  FROM o
  LEFT JOIN (SELECT ORDER_N, MIN(SHIPPED_DATE) AS SHIPPED_DATE FROM W_SHIPMENT GROUP BY 1) sh ON sh.ORDER_N = o.ORDER_N
), t AS (
  SELECT m.*,
         LEAST(DATEADD(day, IFF(m.PAYMENT_METHOD = 'MULTIBANCO', FLOOR(3 * SYN_U(m.ORDER_N, '99f_ckd'))::INT, 0), m.ORDER_DATE),
               COALESCE(m.SHIPPED_DATE, m.HANDED_OVER), m.HANDED_OVER) AS PAID_DATE
  FROM m
), ts AS (
  SELECT t.*,
         DATEADD(minute, IFF(t.SALES_CHANNEL = 1, 600 + FLOOR(600 * SYN_U(t.ORDER_N, '99f_ckm')), 480 + FLOOR(959 * SYN_U(t.ORDER_N, '99f_ckm')))::INT,
                 t.PAID_DATE::TIMESTAMP_NTZ) AS PAID_TS
  FROM t
)
SELECT ts.ORDER_N AS SALE_N, ts.ORDER_N, ts.OFFER_ITEM_N, ts.CUST_N, ts.SALES_CHANNEL, ts.ORDER_TYPE, ts.IS_BUSINESS, ts.HANDSETS, ts.ITEMS,
       ts.AMOUNT, ts.PAYMENT_METHOD, ts.ORDER_DATE, ts.SHIPPED_DATE, ts.HANDED_OVER, ts.PAID_TS,
       'FR ' || YEAR(ts.PAID_TS) || '/' || LPAD(ROW_NUMBER() OVER (PARTITION BY YEAR(ts.PAID_TS) ORDER BY ts.PAID_TS, ts.ORDER_N)::VARCHAR, 8, '0') AS FR_NO
FROM ts;

-- -----------------------------------------------------------------------------
-- Prepaid credit. Each card's credit, event by event: what it carried in on 1 October 2024 (a card
-- activated before then: what its first days took before its first renewal in the data, est.: the
-- credit carried in is unknown), its top-ups and the plan's fee at each renewal (W_PREPAID_CYCLE,
-- 02_world_72), and every record rated against it (W_RATED_USAGE, with the customer's VAT, in
-- cents, on its day). On one day the top-up comes first, then the renewal, then the day's use. The
-- credit never goes below zero (the check below). The SID loads state each card's credit balance
-- from it (loads/payments.py): on the last day of the data, or what was left when the card ended
-- (credit left on a card that ends is not paid back here).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_PREPAID_CREDIT AS
WITH cy AS (
  SELECT LINE_N, MIN(RENEWAL_DATE) AS FIRST_RENEWAL, COUNT(*) AS RENEWALS, COUNT_IF(TOPUP_AMOUNT > 0) AS TOPUPS,
         SUM(TOPUP_AMOUNT) AS TOPUPS_EUR, SUM(FEE) AS FEES_EUR, MAX(USUAL_AMOUNT) AS USUAL_AMOUNT
  FROM W_PREPAID_CYCLE GROUP BY 1
), ru AS (
  SELECT r.RATED_N, r.LINE_N, r.D, ROUND(r.AMOUNT_NET * (1 + ct.VAT_RATE), 2)::NUMBER(38, 2) AS AMOUNT
  FROM W_RATED_USAGE r
  JOIN W_LINE l ON l.LINE_N = r.LINE_N AND l.COMPONENT = 'MOBILE_PREPAID'
  JOIN W_CUST_TRAIT ct ON ct.CUST_N = r.CUST_N
), op AS (
  SELECT ru.LINE_N, SUM(ru.AMOUNT) AS OPENING
  FROM ru LEFT JOIN cy ON cy.LINE_N = ru.LINE_N
  WHERE ru.D < COALESCE(cy.FIRST_RENEWAL, '9999-12-31')
  GROUP BY 1
), e AS (
  SELECT op.LINE_N, (SELECT START_DATE FROM W_PARAM) AS D, 0::NUMBER(1, 0) AS ORD, 0::NUMBER(38, 0) AS K, op.OPENING::NUMBER(38, 2) AS AMOUNT FROM op
  UNION ALL SELECT LINE_N, TOPUP_DATE, 1, MONTH_IDX, TOPUP_AMOUNT FROM W_PREPAID_CYCLE WHERE TOPUP_AMOUNT > 0
  UNION ALL SELECT LINE_N, RENEWAL_DATE, 2, MONTH_IDX, -FEE FROM W_PREPAID_CYCLE
  UNION ALL SELECT LINE_N, D, 3, RATED_N, -AMOUNT FROM ru
), b AS (
  SELECT e.LINE_N, e.D, e.AMOUNT, SUM(e.AMOUNT) OVER (PARTITION BY e.LINE_N ORDER BY e.D, e.ORD, e.K ROWS UNBOUNDED PRECEDING) AS CREDIT
  FROM e
), x AS (
  SELECT LINE_N, SUM(AMOUNT) AS FINAL_CREDIT, MIN(CREDIT) AS MIN_CREDIT, MIN(IFF(CREDIT < 0, DATE_TRUNC(month, D), NULL)) AS FIRST_SHORT_MONTH
  FROM b GROUP BY 1
)
SELECT l.LINE_N, l.CUST_N, l.CUST_N * 100 AS ACCOUNT_N, l.LINE_SEQ, l.START_DATE, l.END_DATE, cy.USUAL_AMOUNT, cy.FIRST_RENEWAL,
       COALESCE(cy.RENEWALS, 0) AS MONTHS, COALESCE(cy.TOPUPS, 0) AS TOPUPS, COALESCE(cy.TOPUPS_EUR, 0)::NUMBER(38, 2) AS TOPUPS_EUR,
       COALESCE(cy.FEES_EUR, 0)::NUMBER(38, 2) AS FEES_EUR, COALESCE(rt.RATED, 0)::NUMBER(38, 2) AS RATED_EUR,
       COALESCE(op.OPENING, 0)::NUMBER(38, 2) AS OPENING_EUR, COALESCE(x.FINAL_CREDIT, 0)::NUMBER(38, 2) AS CREDIT_EUR,
       COALESCE(x.MIN_CREDIT, 0)::NUMBER(38, 2) AS MIN_CREDIT_EUR, x.FIRST_SHORT_MONTH
FROM W_LINE l
LEFT JOIN cy ON cy.LINE_N = l.LINE_N
LEFT JOIN op ON op.LINE_N = l.LINE_N
LEFT JOIN (SELECT LINE_N, SUM(AMOUNT) AS RATED FROM ru GROUP BY 1) rt ON rt.LINE_N = l.LINE_N
LEFT JOIN x ON x.LINE_N = l.LINE_N
WHERE l.COMPONENT = 'MOBILE_PREPAID';

-- One check, failing closed: agreements match the payments recorded, withdrawn contestations
-- stand apart from the decided ones, refunds never exceed what was paid, handsets are paid with
-- their order and before they are handed over, the document series have no gaps, and no prepaid
-- card's credit goes below zero.
SELECT CASE
         WHEN (SELECT COUNT(*) - COUNT(DISTINCT AGREEMENT_N) FROM W_PAYMENT_AGREEMENT) <> 0
              OR (SELECT COUNT(*) - COUNT(DISTINCT AGREEMENT_ID) FROM W_PAYMENT_AGREEMENT) <> 0
           THEN 'CHECK FAILED (payments): payment agreement keys or numbers repeat'
         WHEN (SELECT COUNT(*) FROM W_PAYMENT_AGREEMENT WHERE STATUS LIKE 'Cumprido%' AND (INSTALMENTS <> 1 OR BILLS <> 1)) > 0
           THEN 'CHECK FAILED (payments): a kept agreement with more payments than its bill has'
         WHEN (SELECT COUNT(*) FROM W_PAYMENT_AGREEMENT a JOIN W_PAYMENT p ON p.BILL_N = a.AGREEMENT_N
               WHERE (a.STATUS LIKE 'Cumprido%') <> (p.PAID_DATE IS NOT NULL)
                  OR (a.STATUS LIKE 'Cumprido%' AND (p.PAID_DATE < a.AGREED_TS::DATE OR a.TOTAL_AMOUNT <> (p.AMOUNT)::NUMBER(38, 2)))) > 0
              OR (SELECT COUNT(*) FROM W_PAYMENT_AGREEMENT a LEFT JOIN W_PAYMENT p ON p.BILL_N = a.AGREEMENT_N WHERE p.BILL_N IS NULL) > 0
           THEN 'CHECK FAILED (payments): an agreement whose outcome or amount disagrees with the payment recorded for its bill'
         WHEN (SELECT COUNT(*) FROM W_PAYMENT_AGREEMENT
               WHERE FIRST_DUE < AGREED_TS::DATE OR (STATUS = 'Em curso' AND FIRST_DUE <= (SELECT END_DATE FROM W_PARAM))
                  OR (INSTALMENTS > 1 AND NOT IN_DEFAULT)) > 0
           THEN 'CHECK FAILED (payments): an agreed date before the agreement, an open agreement past its date, or instalments for a paying customer'
         WHEN (SELECT COUNT(*) - COUNT(DISTINCT BILL_N) FROM W_DISPUTE_WITHDRAWN) <> 0
              OR (SELECT COUNT(*) FROM W_DISPUTE_WITHDRAWN w JOIN W_DISPUTE d ON d.BILL_N = w.BILL_N) > 0
              OR (SELECT COUNT(*) FROM W_DISPUTE_WITHDRAWN w JOIN W_BILL b ON b.BILL_N = w.BILL_N
                  WHERE w.WITHDRAWN_TS <= w.OPENED_TS OR w.OPENED_TS::DATE < b.BILL_DATE OR b.INVOICE_NO IS NULL) > 0
           THEN 'CHECK FAILED (payments): a withdrawn contestation on a contested or unissued bill, or withdrawn before it opened'
         WHEN (SELECT COUNT(*) FROM W_REFUND r JOIN W_PAYMENT p ON p.BILL_N = r.BILL_N
               WHERE r.AMOUNT <= 0 OR r.AMOUNT > p.AMOUNT + 0.001 OR r.REFUND_DATE < r.ISSUE_DATE OR r.REFUND_DATE < p.PAID_DATE) > 0
              OR (SELECT COUNT(*) - COUNT(DISTINCT REFUND_N) FROM W_REFUND) <> 0
           THEN 'CHECK FAILED (payments): a refund above what was paid, before the credit note or the payment, or twice'
         WHEN (SELECT COUNT(*) FROM W_CHECKOUT_SALE WHERE PAID_TS::DATE < ORDER_DATE OR PAID_TS::DATE > HANDED_OVER
                  OR PAID_TS::DATE > COALESCE(SHIPPED_DATE, '9999-12-31') OR AMOUNT <= 0 OR OFFER_ITEM_N IS NULL) > 0
              OR (SELECT COUNT(*) - COUNT(DISTINCT ORDER_N) FROM W_CHECKOUT_SALE) <> 0
           THEN 'CHECK FAILED (payments): a handset paid before its order or after it was handed over, or an order paid twice'
         WHEN (SELECT COUNT(*) FROM (SELECT LEFT(FR_NO, 7) AS Y, COUNT(*) AS N, MAX(SPLIT_PART(FR_NO, '/', 2)::INT) AS M FROM W_CHECKOUT_SALE GROUP BY 1) WHERE N <> M) > 0
              OR (SELECT COUNT(*) FROM (SELECT LEFT(REFUND_NO, 8) AS Y, COUNT(*) AS N, MAX(SPLIT_PART(REFUND_NO, '/', 2)::INT) AS M FROM W_REFUND GROUP BY 1) WHERE N <> M) > 0
            THEN 'CHECK FAILED (payments): invoice-receipt or refund numbers have gaps'
         WHEN (SELECT COUNT_IF(MIN_CREDIT_EUR < 0 OR FIRST_SHORT_MONTH IS NOT NULL OR CREDIT_EUR <> TOPUPS_EUR + OPENING_EUR - FEES_EUR - RATED_EUR)
               FROM W_PREPAID_CREDIT) > 0
              OR (SELECT COUNT(*) FROM W_PREPAID_CREDIT) <> (SELECT COUNT(*) FROM W_LINE WHERE COMPONENT = 'MOBILE_PREPAID')
              OR (SELECT SUM(TOPUPS_EUR) FROM W_PREPAID_CREDIT) <> (SELECT SUM(AMOUNT) FROM W_TOPUP)
           THEN 'CHECK FAILED (payments): a prepaid card''s credit goes below zero, or the credits miss a card or disagree with its top-ups, fees and usage'
         ELSE 'payments OK: ' || (SELECT COUNT(*) FROM W_PAYMENT_AGREEMENT) || ' payment agreements ('
              || (SELECT LISTAGG(STATUS || ' ' || N, ', ') WITHIN GROUP (ORDER BY STATUS) FROM (SELECT STATUS, COUNT(*) AS N FROM W_PAYMENT_AGREEMENT GROUP BY 1))
              || '; ' || (SELECT COUNT_IF(INSTALMENTS > 1) FROM W_PAYMENT_AGREEMENT) || ' in instalments); '
              || (SELECT COUNT(*) FROM W_DISPUTE_WITHDRAWN) || ' contestations withdrawn ('
              || (SELECT LISTAGG(KIND || ' ' || N, ', ') WITHIN GROUP (ORDER BY KIND) FROM (SELECT KIND, COUNT(*) AS N FROM W_DISPUTE_WITHDRAWN GROUP BY 1))
              || '); ' || (SELECT COUNT(*) FROM W_REFUND) || ' refunds (EUR ' || (SELECT ROUND(SUM(AMOUNT)) FROM W_REFUND) || '); '
              || (SELECT COUNT(*) FROM W_CHECKOUT_SALE) || ' checkout sales of ' || (SELECT SUM(HANDSETS) FROM W_CHECKOUT_SALE)
              || ' handsets (EUR ' || (SELECT ROUND(SUM(AMOUNT) / 1e6, 1) FROM W_CHECKOUT_SALE) || 'M); prepaid credit never below zero on '
              || (SELECT COUNT(*) FROM W_PREPAID_CREDIT) || ' cards (' || (SELECT SUM(TOPUPS) FROM W_PREPAID_CREDIT) || ' top-ups, '
              || (SELECT SUM(MONTHS) FROM W_PREPAID_CREDIT) || ' renewals; EUR ' || (SELECT ROUND(SUM(CREDIT_EUR) / 1e6, 2) FROM W_PREPAID_CREDIT)
              || 'M left on the cards)' END;
