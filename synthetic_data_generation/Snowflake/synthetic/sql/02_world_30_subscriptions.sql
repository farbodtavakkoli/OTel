-- =============================================================================
-- SnowTelco world model, part 3: subscriptions (product offering instances),
-- contracts with minimum terms, plan changes and the monthly churn model.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Latent network experience: rural and island customers see more problems.
CREATE OR REPLACE TABLE W_CUST_TRAIT AS
SELECT c.CUST_N,
       LEAST(1, GREATEST(0, 0.25 + 0.30 * (1 - m.URBANITY) + IFF(m.REGION_TYPE <> 'mainland', 0.10, 0)
             + 0.15 * SYN_N(c.CUST_N, 'netpain'))) AS NETWORK_PAIN,
       m.URBANITY, m.REGION_TYPE, m.VAT_RATE
FROM W_CUSTOMER c JOIN W_MUNI m ON m.DICOFRE = c.DICOFRE;

-- First subscription: what the customer has on START_DATE (existing) or buys on ACQ_DATE (new).
CREATE OR REPLACE TABLE W_SUB_FIRST AS
WITH c AS (
  SELECT c.*, t.URBANITY, SYN_U(c.CUST_N, 'offer') AS U
  FROM W_CUSTOMER c JOIN W_CUST_TRAIT t USING (CUST_N)
)
SELECT c.CUST_N,
       CASE
         WHEN c.CUST_TYPE = 'RES_BUNDLE' AND c.BRAND = 'Floco' THEN IFF(c.U < 0.45, 'FL_FIB500', 'FL_FIB1G_MOV')
         WHEN c.CUST_TYPE = 'RES_BUNDLE' AND c.URBANITY < 0.04 AND SYN_U(c.CUST_N, 'sat') < 0.35 THEN 'SC_CASASAT'
         WHEN c.CUST_TYPE = 'RES_BUNDLE' THEN
           CASE WHEN c.U < 0.39 THEN 'SC_4_500' WHEN c.U < 0.57 THEN 'SC_4_1G' WHEN c.U < 0.61 THEN 'SC_5_MAX'
                WHEN c.U < 0.78 THEN 'SC_CASA500' WHEN c.U < 0.88 THEN 'SC_CASA1G' WHEN c.U < 0.91 THEN 'SC_CASASAT'
                WHEN c.U < 0.95 THEN 'SC_FIB200_VOZ' ELSE 'SC_FIB500' END
         WHEN c.CUST_TYPE = 'RES_MOBILE' AND c.BRAND = 'Floco' THEN IFF(c.U < 0.70, 'FL_MOV50', 'FL_MOVUNL')
         WHEN c.CUST_TYPE = 'RES_MOBILE' THEN CASE WHEN c.U < 0.35 THEN 'SC_MOV10' WHEN c.U < 0.80 THEN 'SC_MOV30' ELSE 'SC_MOVUNL' END
         WHEN c.CUST_TYPE = 'RES_PREPAID' THEN 'SC_CARTAO'
         WHEN c.CUST_TYPE = 'SOHO' THEN IFF(c.U < 0.40, 'SB_FIB1G_VOZ', NULL)
         WHEN c.CUST_TYPE = 'SME' THEN IFF(c.BUSINESS_LINES <= 5 AND c.U < 0.50, 'SB_ESCRITORIO', 'SB_FIB1G_VOZ')
         ELSE 'SB_FIB1G_VOZ'
       END AS OFFER_CODE
FROM c;

-- Subscriptions: one per fixed/residential plan, and one per business mobile line.
CREATE OR REPLACE TABLE W_SUBSCRIPTION AS
WITH p AS (SELECT * FROM W_PARAM),
res AS (
  SELECT c.CUST_N, f.OFFER_CODE, 0 AS LINE_K, c.ACQ_DATE, c.IS_NEW
  FROM W_CUSTOMER c JOIN W_SUB_FIRST f USING (CUST_N) WHERE f.OFFER_CODE IS NOT NULL
),
bus AS (
  SELECT c.CUST_N,
         CASE WHEN c.CUST_TYPE = 'SOHO' THEN IFF(SYN_U2(c.CUST_N, k.INDEX, 'bplan') < 0.70, 'SB_MOV20', 'SB_MOVUNL')
              WHEN c.IS_IOT_ANCHOR OR SYN_U2(c.CUST_N, k.INDEX, 'bplan') < 0.12 THEN 'SB_M2M'
              WHEN SYN_U2(c.CUST_N, k.INDEX, 'bplan') < 0.50 THEN 'SB_MOV20'
              WHEN SYN_U2(c.CUST_N, k.INDEX, 'bplan') < 0.82 THEN 'SB_MOVUNL' ELSE 'SB_POOL' END AS OFFER_CODE,
         k.INDEX + 1 AS LINE_K, c.ACQ_DATE, c.IS_NEW
  FROM W_CUSTOMER c
  JOIN W_SUB_FIRST f USING (CUST_N),
  -- LINE_K stays below 9000 (TV packs use 9001/9002).
  TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, LEAST(c.BUSINESS_LINES, IFF(c.IS_IOT_ANCHOR, 8999, 3000))))) k
  -- The first three lines of an 'Escritório' bundle are part of the bundle itself (SOHO
  -- customers without a fixed plan have no first offer: all their lines are mobile plans).
  WHERE c.IS_BUSINESS AND NOT (COALESCE(f.OFFER_CODE, '') = 'SB_ESCRITORIO' AND k.INDEX < 3)
),
s AS (SELECT * FROM res UNION ALL SELECT * FROM bus)
SELECT s.CUST_N * 10000 + s.LINE_K AS SUB_N,
       s.CUST_N, s.LINE_K, 1 AS SUB_SEQ, s.OFFER_CODE, o.BRAND, o.OFFER_TYPE, o.LOYALTY_MONTHS,
       -- Business lines are added over the customer's life, not all on day one.
       CASE WHEN s.IS_NEW THEN DATEADD(day, IFF(s.LINE_K > 1, FLOOR(SYN_U(s.CUST_N * 10000 + s.LINE_K, 'grow') * 200), 0), s.ACQ_DATE)
            -- Existing: current plan started at the last renewal (within ~2.5 years) but not before launch.
            ELSE GREATEST(s.ACQ_DATE, DATEADD(day, FLOOR(SYN_U(s.CUST_N * 10000 + s.LINE_K, 'launch') * 120)::INT, o.LAUNCH_DATE),
                          DATEADD(day, -FLOOR(SYN_U(s.CUST_N * 10000 + s.LINE_K, 'renew') * 900), p.START_DATE))
       END AS START_DATE,
       NULL::DATE AS END_DATE, NULL::VARCHAR AS END_REASON, NULL::NUMBER AS PREV_SUB_N
FROM s JOIN CAT_OFFER o ON o.OFFER_CODE = s.OFFER_CODE, p;

-- Extra residential mobile plans (LINE_K 1-2): second and third lines of mobile-only
-- customers (45% / 16%), and separate mobile plans in 35% of homes whose fixed bundle
-- has no mobile (1-2 lines). New customers add them within ~8 months; existing
-- households mostly had them before the window (est. 92%), the rest join during it.
INSERT INTO W_SUBSCRIPTION
WITH x AS (
  SELECT c.CUST_N, c.IS_NEW, c.BRAND, k.K, f.OFFER_CODE AS MAIN_OFFER, s.START_DATE AS MAIN_START,
         CASE WHEN c.BRAND = 'Floco' THEN IFF(SYN_U2(c.CUST_N, k.K, 'xplan') < 0.7, 'FL_MOV50', 'FL_MOVUNL')
              WHEN SYN_U2(c.CUST_N, k.K, 'xplan') < 0.40 THEN 'SC_MOV10'
              WHEN SYN_U2(c.CUST_N, k.K, 'xplan') < 0.85 THEN 'SC_MOV30' ELSE 'SC_MOVUNL' END AS OFFER_CODE
  FROM W_CUSTOMER c
  JOIN W_SUB_FIRST f USING (CUST_N)
  JOIN W_SUBSCRIPTION s ON s.CUST_N = c.CUST_N AND s.LINE_K = 0
  JOIN CAT_OFFER fo ON fo.OFFER_CODE = f.OFFER_CODE
  CROSS JOIN (SELECT 1 AS K UNION ALL SELECT 2) k
  WHERE (c.CUST_TYPE = 'RES_MOBILE' AND SYN_U2(c.CUST_N, k.K, 'xline') < IFF(k.K = 1, 0.45, 0.35)
         AND (k.K = 1 OR SYN_U2(c.CUST_N, 1, 'xline') < 0.45))
     OR (c.CUST_TYPE = 'RES_BUNDLE' AND fo.MOBILE_LINES = 0 AND SYN_U(c.CUST_N, 'sepmob') < 0.35
         AND (k.K = 1 OR SYN_U(c.CUST_N, 'sepmob2') < 0.45))
)
SELECT x.CUST_N * 10000 + x.K, x.CUST_N, x.K, 1, x.OFFER_CODE, o.BRAND, o.OFFER_TYPE, o.LOYALTY_MONTHS,
       GREATEST(o.LAUNCH_DATE,
                CASE WHEN x.IS_NEW THEN DATEADD(day, FLOOR(SYN_U2(x.CUST_N, x.K, 'xstart') * 240)::INT, x.MAIN_START)
                     WHEN x.MAIN_START < p.START_DATE AND SYN_U2(x.CUST_N, x.K, 'xinwin') < 0.92
                       THEN DATEADD(day, FLOOR(SYN_U2(x.CUST_N, x.K, 'xstart') * DATEDIFF(day, x.MAIN_START, p.START_DATE))::INT, x.MAIN_START)
                     ELSE DATEADD(day, FLOOR(SYN_U2(x.CUST_N, x.K, 'xstart') * (DATEDIFF(day, GREATEST(x.MAIN_START, p.START_DATE), p.END_DATE) + 1))::INT,
                                  GREATEST(x.MAIN_START, p.START_DATE)) END),
       NULL, NULL, NULL
FROM x JOIN CAT_OFFER o ON o.OFFER_CODE = x.OFFER_CODE, W_PARAM p;

-- Fleet growth and late extra lines can start after the end of the window.
DELETE FROM W_SUBSCRIPTION WHERE START_DATE > (SELECT END_DATE FROM W_PARAM);

-- Plan changes in the window (at most one per customer): move to Floco, upgrade
-- 3P to 4P, or downgrade after a price rise. The old subscription ends the day before.
-- These are residential offers, so business bundles (Escritório) do not take them.
CREATE OR REPLACE TABLE W_SUB_CHANGE AS
WITH s AS (
  SELECT s.*, c.PRICE_SENSITIVITY, c.CUST_TYPE
  FROM W_SUBSCRIPTION s JOIN W_CUSTOMER c USING (CUST_N)
  WHERE s.LINE_K = 0 AND s.BRAND = 'SnowTelco'
), pick AS (
  SELECT s.*,
         SYN_U(s.SUB_N, 'chg') AS U,
         CASE
           WHEN s.CUST_TYPE = 'RES_MOBILE' AND s.PRICE_SENSITIVITY > 0.6 AND SYN_U(s.SUB_N, 'chg') < 0.10 THEN 'FL_MOV50'
           WHEN s.CUST_TYPE <> 'RES_BUNDLE' THEN NULL
           WHEN s.OFFER_TYPE IN ('3P', '4P') AND s.PRICE_SENSITIVITY > 0.7 AND SYN_U(s.SUB_N, 'chg') < 0.05 THEN 'FL_FIB1G_MOV'
           WHEN s.OFFER_TYPE = '3P' AND SYN_U(s.SUB_N, 'chg') < 0.10 THEN IFF(s.OFFER_CODE = 'SC_CASA1G', 'SC_4_1G', 'SC_4_500')
           WHEN s.OFFER_CODE = 'SC_5_MAX' AND s.PRICE_SENSITIVITY > 0.55 AND SYN_U(s.SUB_N, 'chg') < 0.07 THEN 'SC_4_1G'
           WHEN s.OFFER_TYPE = '4P' AND s.PRICE_SENSITIVITY > 0.65 AND SYN_U(s.SUB_N, 'chg') < 0.05 THEN 'SC_CASA500'
         END AS NEW_OFFER
  FROM s
)
SELECT pick.SUB_N, pick.CUST_N, pick.NEW_OFFER,
       CASE
         WHEN pick.NEW_OFFER LIKE 'FL_%' THEN DATEADD(day, FLOOR(SYN_U(pick.SUB_N, 'chgd') * 640), '2025-02-10'::DATE)
         WHEN pick.NEW_OFFER IN ('SC_4_1G', 'SC_CASA500') AND pick.OFFER_TYPE <> '3P'
           THEN DATEADD(day, FLOOR(SYN_U(pick.SUB_N, 'chgd') * 50), IFF(SYN_U(pick.SUB_N, 'yr') < 0.5, '2025-02-01'::DATE, '2026-02-01'::DATE))
         -- Upgrades are sold like sign-ups: on the commercial calendar (Black Friday, Christmas, launches).
         ELSE sb.D
       END AS CHANGE_DATE
FROM pick
LEFT JOIN W_SALES_BIN sb ON sb.B = SYN_B(pick.SUB_N, 'chgday')
WHERE pick.NEW_OFFER IS NOT NULL;

DELETE FROM W_SUB_CHANGE ch
USING W_SUBSCRIPTION s
WHERE s.SUB_N = ch.SUB_N AND (ch.CHANGE_DATE <= DATEADD(day, 30, s.START_DATE) OR ch.CHANGE_DATE > (SELECT END_DATE FROM W_PARAM));

UPDATE W_SUBSCRIPTION s SET END_DATE = DATEADD(day, -1, ch.CHANGE_DATE),
       END_REASON = IFF(ch.NEW_OFFER LIKE 'FL_%', 'Migração para Floco', 'Alteração de tarifário')
FROM W_SUB_CHANGE ch WHERE ch.SUB_N = s.SUB_N;

INSERT INTO W_SUBSCRIPTION
SELECT ch.SUB_N + 5000, ch.CUST_N, 0, 2, ch.NEW_OFFER, o.BRAND, o.OFFER_TYPE, o.LOYALTY_MONTHS,
       ch.CHANGE_DATE, NULL, NULL, ch.SUB_N
FROM W_SUB_CHANGE ch JOIN CAT_OFFER o ON o.OFFER_CODE = ch.NEW_OFFER;

-- TV packs bought on top of a TV bundle (~9% sports, ~7% cinema, est.). They are
-- separate subscriptions (LINE_K 9001/9002) and end when the bundle moves to Floco;
-- a pack whose purchase date falls after that move was never bought.
INSERT INTO W_SUBSCRIPTION
SELECT s.CUST_N * 10000 + 9000 + a.K, s.CUST_N, 9000 + a.K, 1, a.OFFER_CODE, o.BRAND, o.OFFER_TYPE, o.LOYALTY_MONTHS,
       DATEADD(day, FLOOR(SYN_U2(s.SUB_N, a.K, 'addond') * 300)::INT, s.START_DATE),
       IFF(s.END_REASON = 'Migração para Floco', s.END_DATE, NULL),
       IFF(s.END_REASON = 'Migração para Floco', 'Cancelamento do pacote', NULL), NULL
FROM W_SUBSCRIPTION s
JOIN CAT_OFFER bo ON bo.OFFER_CODE = s.OFFER_CODE AND bo.TV_CHANNELS > 0
CROSS JOIN (SELECT 1 AS K, 'SC_ADD_DESP' AS OFFER_CODE, 0.09 AS P UNION ALL SELECT 2, 'SC_ADD_CINE', 0.07) a
JOIN CAT_OFFER o ON o.OFFER_CODE = a.OFFER_CODE
WHERE s.SUB_SEQ = 1 AND s.LINE_K = 0 AND SYN_U2(s.SUB_N, a.K, 'addon') < a.P;
DELETE FROM W_SUBSCRIPTION WHERE START_DATE > (SELECT END_DATE FROM W_PARAM) OR (LINE_K > 9000 AND START_DATE >= COALESCE(END_DATE, '9999-12-31'));

-- -----------------------------------------------------------------------------
-- Monthly churn model. Hazard = base(type) x minimum term x price sensitivity x
-- DIGI effect x price-rise months x network pain x brand. The first month whose
-- draw falls under the hazard is the churn month.
-- -----------------------------------------------------------------------------
-- The customer's main subscription decides whether they are inside a minimum term.
CREATE OR REPLACE TABLE W_ANCHOR_SUB AS
SELECT CUST_N, START_DATE, LOYALTY_MONTHS
FROM W_SUBSCRIPTION WHERE SUB_SEQ = 1
QUALIFY ROW_NUMBER() OVER (PARTITION BY CUST_N ORDER BY LINE_K) = 1;

CREATE OR REPLACE TABLE W_CHURN_MONTH AS
WITH cm AS (
  SELECT c.CUST_N, c.CUST_TYPE, c.BRAND, c.PRICE_SENSITIVITY, c.ACQ_DATE, c.IS_SUBSCRIPTION_FRAUD,
         t.NETWORK_PAIN, t.URBANITY, m.MONTH_START, m.MONTH_IDX
  FROM W_CUSTOMER c
  JOIN W_CUST_TRAIT t USING (CUST_N)
  JOIN W_MONTH m ON m.MONTH_START >= DATE_TRUNC(month, DATEADD(month, 1, c.ACQ_DATE)) OR (NOT c.IS_NEW)
), loy AS (
  -- Inside a minimum term this month? The first 24 months always are; at each
  -- later term end 65% renew for another 24 months (est.).
  SELECT cm.*, a.LOYALTY_MONTHS,
         IFF(a.LOYALTY_MONTHS > 0,
             DATEDIFF(month, a.START_DATE, cm.MONTH_START) < 24
               OR SYN_U2(cm.CUST_N, FLOOR(DATEDIFF(month, a.START_DATE, cm.MONTH_START) / 24), 'renew') < 0.65,
             FALSE) AS IN_TERM
  FROM cm JOIN W_ANCHOR_SUB a USING (CUST_N)
)
SELECT CUST_N, MONTH_START, MONTH_IDX, IN_TERM,
       CASE CUST_TYPE WHEN 'RES_BUNDLE' THEN 0.0070 WHEN 'RES_MOBILE' THEN 0.0100 WHEN 'RES_PREPAID' THEN 0.0110
                      WHEN 'SOHO' THEN 0.0100 WHEN 'SME' THEN 0.0080 WHEN 'CORP' THEN 0.0040 ELSE 0.0030 END
       * IFF(IN_TERM, 0.25, IFF(LOYALTY_MONTHS > 0, 1.40, 1.0))
       * (0.50 + 1.40 * PRICE_SENSITIVITY)
       * (1 + IFF(MONTH_START >= '2024-11-01',
                  IFF(MONTH_START < '2025-07-01', 1.1, 0.6) * PRICE_SENSITIVITY * (0.35 + 0.65 * URBANITY), 0))
       * IFF(MONTH_START IN ('2025-02-01', '2025-03-01', '2026-02-01', '2026-03-01'), 1.35, 1.0)
       -- Competitors' back-to-school and Black Friday/Christmas campaigns pull customers too (est.).
       * CASE MONTH(MONTH_START) WHEN 9 THEN 1.10 WHEN 10 THEN 1.05 WHEN 11 THEN 1.15 WHEN 12 THEN 1.15 ELSE 1.0 END
       * (0.70 + 0.90 * NETWORK_PAIN)
       * IFF(BRAND = 'Floco', 1.60, 1.0) AS HAZARD,
       SYN_U2(CUST_N, MONTH_IDX, 'churn') AS U
FROM loy
WHERE NOT IS_SUBSCRIPTION_FRAUD;

-- -----------------------------------------------------------------------------
-- Terminations for non-payment (Lei 16/2022 art. 127.º and 128.º, REF_COMPLAINT_RULE). A
-- postpaid customer who stops paying leaves every bill from one service month on unpaid
-- (DEFAULT_MONTH; its bill falls due on FIRST_UNPAID_DUE). A consumer gets a written
-- pre-notice within 10 days of the due date and 30 more days to pay; the service is
-- suspended within 10 days after that and, still unpaid after 30 days of suspension, the
-- contract ends and the debt is written off. Businesses are suspended 90 days after the due
-- date, after the written warning of art. 127.º, and terminated 30 days later (SnowTelco
-- practice). The service is neither used nor billed while suspended, so the suspension is
-- the customer's churn date; 02_world_72 dates the dunning steps and the write-off. Monthly
-- hazard (est.): 0.05%, five times that below a credit score of 500, and rising with the
-- customer's payment behaviour; large accounts (CORP, PUB) are followed up by their account
-- managers and never terminated, and fraudulent subscriptions end their own way (below).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_DEFAULT AS
WITH r AS (
  SELECT MAX(IFF(RULE_CODE = 'SUSPENSION_PRENOTICE_SEND_DAYS', VALUE, NULL)) AS PRENOTICE_DAYS,
         MAX(IFF(RULE_CODE = 'SUSPENSION_NOTICE_DAYS', VALUE, NULL)) AS NOTICE_DAYS,
         MAX(IFF(RULE_CODE = 'SUSPENSION_EXECUTE_WITHIN_DAYS', VALUE, NULL)) AS EXECUTE_DAYS,
         MAX(IFF(RULE_CODE = 'SUSPENSION_PERIOD_DAYS', VALUE, NULL)) AS SUSPENSION_DAYS
  FROM REF_COMPLAINT_RULE
), mo AS (
  -- The window's months, and the two before it, so that suspensions run from the first days of
  -- the window (the unpaid bills of those two months are before the data).
  SELECT MONTH_START, MONTH_IDX FROM W_MONTH
  UNION ALL
  SELECT DATEADD(month, -k.V, DATE_TRUNC(month, (SELECT START_DATE FROM W_PARAM))), -k.V FROM (SELECT 1 AS V UNION ALL SELECT 2) k
), m AS (
  SELECT c.CUST_N, c.IS_BUSINESS, c.BILL_CYCLE, w.MONTH_START,
         0.0005 * IFF(c.CREDIT_SCORE < 500, 5, 1) * (0.4 + 1.2 * c.U_PAY_BEHAVIOUR) AS HAZARD,
         SYN_U2(c.CUST_N, w.MONTH_IDX, 'default') AS U
  FROM W_CUSTOMER c
  JOIN mo w ON w.MONTH_START >= DATE_TRUNC(month, DATEADD(month, 1, c.ACQ_DATE))
  WHERE c.CUST_TYPE IN ('RES_BUNDLE', 'RES_MOBILE', 'SOHO', 'SME') AND NOT c.IS_SUBSCRIPTION_FRAUD
), d AS (
  SELECT CUST_N, IS_BUSINESS, BILL_CYCLE, MIN(MONTH_START) AS DEFAULT_MONTH FROM m WHERE U < HAZARD GROUP BY 1, 2, 3
)
-- A service month's bill is issued on the cycle's day of the next month and falls due 20 days
-- later (02_world_70).
SELECT d.CUST_N, d.IS_BUSINESS, d.DEFAULT_MONTH,
       DATEADD(day, 20 + (d.BILL_CYCLE - 1) * 7, DATEADD(month, 1, d.DEFAULT_MONTH)) AS FIRST_UNPAID_DUE,
       DATEADD(day, IFF(d.IS_BUSINESS, 90, r.PRENOTICE_DAYS + r.NOTICE_DAYS + r.EXECUTE_DAYS)::INT, FIRST_UNPAID_DUE) AS SUSPEND_DATE,
       DATEADD(day, r.SUSPENSION_DAYS::INT, SUSPEND_DATE) AS TERMINATION_DATE
FROM d CROSS JOIN r;

CREATE OR REPLACE TABLE W_CUST_LIFE AS
WITH first_churn AS (
  SELECT CUST_N, MIN(MONTH_START) AS CHURN_MONTH
  FROM W_CHURN_MONTH WHERE U < HAZARD GROUP BY CUST_N
), vol AS (
  SELECT c.CUST_N,
         CASE
           -- Subscription fraud: service cut after ~3 unpaid bills, account written off.
           WHEN c.IS_SUBSCRIPTION_FRAUD THEN DATEADD(day, 95 + FLOOR(SYN_U(c.CUST_N, 'fraudend') * 30), c.ACQ_DATE)
           WHEN f.CHURN_MONTH IS NOT NULL THEN GREATEST(DATEADD(day, 20, c.ACQ_DATE),
                                                        DATEADD(day, FLOOR(SYN_U(c.CUST_N, 'churnday') * 28), f.CHURN_MONTH))
         END AS CHURN_DATE,
         CASE
           WHEN c.IS_SUBSCRIPTION_FRAUD THEN 'Cessação por incumprimento'
           WHEN f.CHURN_MONTH IS NULL THEN NULL
           WHEN c.CUST_TYPE = 'RES_PREPAID' AND SYN_U(c.CUST_N, 'why') < 0.65 THEN 'Inatividade do cartão pré-pago'
           WHEN SYN_U(c.CUST_N, 'why') < 0.08 THEN 'Mudança de residência'
           WHEN SYN_U(c.CUST_N, 'why') < 0.11 THEN 'Falecimento do titular'
           WHEN f.CHURN_MONTH IN ('2025-02-01', '2025-03-01', '2026-02-01', '2026-03-01') AND SYN_U(c.CUST_N, 'why2') < 0.5 THEN 'Aumento de preço'
           WHEN t.NETWORK_PAIN > 0.6 AND SYN_U(c.CUST_N, 'why2') < 0.5 THEN 'Qualidade de serviço'
           ELSE 'Mudança de operador'
         END AS CHURN_REASON
  FROM W_CUSTOMER c
  JOIN W_CUST_TRAIT t USING (CUST_N)
  LEFT JOIN first_churn f USING (CUST_N)
)
-- A suspension for non-payment ends the service, unless the customer had already left.
SELECT v.CUST_N,
       IFF(d.SUSPEND_DATE < COALESCE(v.CHURN_DATE, '9999-12-31'), d.SUSPEND_DATE, v.CHURN_DATE) AS CHURN_DATE,
       IFF(d.SUSPEND_DATE < COALESCE(v.CHURN_DATE, '9999-12-31'), 'Cessação por incumprimento', v.CHURN_REASON) AS CHURN_REASON
FROM vol v
LEFT JOIN W_DEFAULT d ON d.CUST_N = v.CUST_N;

DELETE FROM W_CUST_LIFE WHERE CHURN_DATE > (SELECT END_DATE FROM W_PARAM);
INSERT INTO W_CUST_LIFE SELECT CUST_N, NULL, NULL FROM W_CUSTOMER WHERE CUST_N NOT IN (SELECT CUST_N FROM W_CUST_LIFE);

-- The defaults that happen: the customer was still with us at the suspension (or is in arrears
-- at the end of the data), and the first unpaid bill fell due by the end of the data.
DELETE FROM W_DEFAULT d USING W_CUST_LIFE l
WHERE l.CUST_N = d.CUST_N AND (l.CHURN_DATE < d.SUSPEND_DATE OR d.FIRST_UNPAID_DUE > (SELECT END_DATE FROM W_PARAM));

-- Churn closes every open subscription; subscriptions that would start after churn are removed.
DELETE FROM W_SUBSCRIPTION s USING W_CUST_LIFE l WHERE l.CUST_N = s.CUST_N AND l.CHURN_DATE IS NOT NULL AND s.START_DATE >= l.CHURN_DATE;
UPDATE W_SUBSCRIPTION s SET END_DATE = l.CHURN_DATE, END_REASON = l.CHURN_REASON
FROM W_CUST_LIFE l
WHERE l.CUST_N = s.CUST_N AND l.CHURN_DATE IS NOT NULL AND (s.END_DATE IS NULL OR s.END_DATE > l.CHURN_DATE);

-- Billing accounts, built here because the rating layer (02_world_68) bills by account
-- before the billing layer (02_world_70). One billing account per customer;
-- corporate/public accounts get one per cost centre.
CREATE OR REPLACE TABLE W_ACCOUNT AS
SELECT c.CUST_N * 100 AS ACCOUNT_N, c.CUST_N, NULL::NUMBER AS ORG_N, c.PAYMENT_METHOD, c.BILL_CYCLE, 'Conta principal'::VARCHAR AS ACCOUNT_NAME
FROM W_CUSTOMER c WHERE c.CUST_TYPE <> 'RES_PREPAID'
UNION ALL
SELECT o.CUST_N * 100 + ROW_NUMBER() OVER (PARTITION BY o.CUST_N ORDER BY o.ORG_N), o.CUST_N, o.ORG_N, c.PAYMENT_METHOD, c.BILL_CYCLE,
       'Conta ' || SPLIT_PART(o.LEGAL_NAME, ' / ', 2)
FROM W_ORG o JOIN W_CUSTOMER c ON c.CUST_N = o.CUST_N WHERE o.ORG_UNIT_TYPE = 'COST_CENTRE';

-- Subscriptions are billed to the main account; business lines are dealt round-robin over
-- the cost centres, so every cost centre bills something when there are enough lines.
CREATE OR REPLACE TABLE W_SUB_ACCOUNT AS
WITH cc AS (
  SELECT CUST_N, ACCOUNT_N, ROW_NUMBER() OVER (PARTITION BY CUST_N ORDER BY ACCOUNT_N) AS IDX, COUNT(*) OVER (PARTITION BY CUST_N) AS N
  FROM W_ACCOUNT WHERE ORG_N IS NOT NULL
)
SELECT s.SUB_N, COALESCE(cc.ACCOUNT_N, s.CUST_N * 100) AS ACCOUNT_N
FROM (SELECT s.*, ROW_NUMBER() OVER (PARTITION BY s.CUST_N ORDER BY HASH(s.SUB_N, 'cc')) - 1 AS SUB_RK FROM W_SUBSCRIPTION s) s
JOIN W_CUSTOMER c ON c.CUST_N = s.CUST_N
LEFT JOIN (SELECT CUST_N, MAX(N) AS N FROM cc GROUP BY CUST_N) ccn ON ccn.CUST_N = s.CUST_N
LEFT JOIN cc ON cc.CUST_N = s.CUST_N AND cc.IDX = 1 + MOD(s.SUB_RK, ccn.N)
WHERE c.CUST_TYPE <> 'RES_PREPAID';

SELECT IFF(x.WRONG_SEGMENT > 0,
           'CHECK FAILED (subscriptions): ' || x.WRONG_SEGMENT || ' subscriptions on an offer for the other segment (business vs residential)',
           'subscriptions OK: ' || COUNT(*) || ' (' || COUNT_IF(s.END_DATE IS NULL) || ' active); churned customers: '
             || (SELECT COUNT_IF(CHURN_DATE IS NOT NULL) FROM W_CUST_LIFE))
FROM W_SUBSCRIPTION s,
     (SELECT COUNT(*) AS WRONG_SEGMENT FROM W_SUBSCRIPTION s JOIN W_CUSTOMER c ON c.CUST_N = s.CUST_N JOIN CAT_OFFER o ON o.OFFER_CODE = s.OFFER_CODE
      WHERE (o.SEGMENT = 'BUS') <> c.IS_BUSINESS) x
GROUP BY x.WRONG_SEGMENT;
