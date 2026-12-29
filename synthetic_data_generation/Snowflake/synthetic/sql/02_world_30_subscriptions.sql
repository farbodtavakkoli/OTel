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
-- What the churn model reads, drawn before it: the price-update letters, each customer's main
-- contract and its minimum-term blocks with the retention offers made at their ends, and the
-- marketing campaign plan. Each is drawn without knowing who leaves, and what turns out not to
-- have happened (a letter or a contact after the customer left, a block they never began) is
-- marked or removed once churn is known (below).
-- -----------------------------------------------------------------------------
-- The churn model's multipliers and the rules of the retention offers and campaigns, as rows: what
-- W_CONTRACT_TERM, W_CAMPAIGN_PLAN and W_CHURN_MONTH read, and what an analysis that measures them
-- is checked against (est.).
CREATE OR REPLACE TABLE W_CHURN_RULE AS
SELECT column1::VARCHAR AS RULE_CODE, column2::VARCHAR AS LEVEL, column3::FLOAT AS VALUE, column4::VARCHAR AS DESCRIPTION
FROM VALUES
  ('BASE_HAZARD', 'RES_BUNDLE', 0.0070, 'Monthly chance of leaving before the multipliers: residential bundle'),
  ('BASE_HAZARD', 'RES_MOBILE', 0.0100, 'Monthly chance of leaving before the multipliers: residential mobile'),
  ('BASE_HAZARD', 'RES_PREPAID', 0.0110, 'Monthly chance of leaving before the multipliers: prepaid card'),
  ('BASE_HAZARD', 'SOHO', 0.0100, 'Monthly chance of leaving before the multipliers: sole trader'),
  ('BASE_HAZARD', 'SME', 0.0080, 'Monthly chance of leaving before the multipliers: small or medium company'),
  ('BASE_HAZARD', 'CORP', 0.0040, 'Monthly chance of leaving before the multipliers: large company'),
  ('BASE_HAZARD', 'PUB', 0.0030, 'Monthly chance of leaving before the multipliers: public sector'),
  ('TERM', 'IN_TERM', 0.25, 'A month inside a minimum term of the main contract'),
  ('TERM', 'AFTER_TERM', 1.40, 'A month on a main plan with a minimum term, after one ended without renewal'),
  ('PRICE_LETTER', NULL, 1.35, 'The month a price update takes effect and the next, for a customer who got its letter'),
  ('SEASON', '9', 1.10, 'September: competitors'' back-to-school campaigns'),
  ('SEASON', '10', 1.05, 'October: competitors'' back-to-school campaigns'),
  ('SEASON', '11', 1.15, 'November: Black Friday'),
  ('SEASON', '12', 1.15, 'December: Christmas'),
  ('BRAND', 'Floco', 1.60, 'A month on a Floco main plan'),
  ('RETENTION_CAMPAIGN', NULL, 0.30, 'A month within the effect of a retention campaign the customer responded to'),
  ('RETENTION_CAMPAIGN_MONTHS', NULL, 12, 'Months the effect lasts, from the month after the contact'),
  ('CAMPAIGN_TARGET_SHARE', NULL, 0.47, 'Share of a campaign''s eligible customers drawn as targets; the rest are its control group'),
  -- A term is renewed only by a signed contract (W_CONTRACT_TERM): an accepted retention offer, (1 - 0.10 held out) x
  -- 0.40 accepting, or, for a large company or public body, the renewal deal of 02_world_92, which is lost only when the
  -- customer leaves for a reason a rival wins (another operator, the price, the quality of service) soon after the term end.
  ('RENEWAL_SHARE', 'RES_BUNDLE', 0.36, 'Share of minimum-term ends renewed for another 24 months: the retention offers accepted'),
  ('RENEWAL_SHARE', 'SOHO', 0.36, 'Share of minimum-term ends renewed for another 24 months: the retention offers accepted'),
  ('RENEWAL_SHARE', 'SME', 0.36, 'Share of minimum-term ends renewed for another 24 months: the retention offers accepted'),
  ('RENEWAL_SHARE', 'CORP', 1, 'Share of minimum-term ends renewed for another 24 months: every term end of a customer who stays, by the contract its account manager negotiates'),
  ('RENEWAL_SHARE', 'PUB', 1, 'Share of minimum-term ends renewed for another 24 months: every term end of a customer who stays, by a new public procurement'),
  ('RENEWAL_LOST_DAYS', 'CORP', 180, 'Days after a term end within which a customer leaving for another operator, the price or the quality of service lost the renewal (02_world_92)'),
  ('RENEWAL_LOST_DAYS', 'PUB', 180, 'Days after a term end within which a customer leaving for another operator, the price or the quality of service lost the renewal (02_world_92)'),
  ('RETENTION_OFFER_HOLDOUT', NULL, 0.10, 'Share of the term ends in the offers'' scope held out from the retention offer'),
  ('RETENTION_OFFER_ACCEPT', NULL, 0.40, 'Share of retention offers accepted');

-- Price-update letters, at least a month before the update takes effect on 1 February (Lei
-- 16/2022). A customer gets the year's letter when, on the day it is sent, they hold a plan
-- whose price rises that day (CAT_PRICE): prepaid cards and M2M lines keep their prices, as do
-- the TV packs in 2025 and Floco in 2026, so their holders get none. The 2026 letter went out the
-- day MEO and Vodafone announced theirs (2 Dec 2025, Lusa); MEO's 2025 notice came only ~2 weeks
-- ahead.
CREATE OR REPLACE TABLE W_PRICE_LETTER AS
WITH y AS (
  SELECT 1 AS LETTER_K, '2024-12-30'::DATE AS SENT_DATE, '2025-02-01'::DATE AS EFFECTIVE_DATE,
         'Atualização de preços a partir de 1 de fevereiro de 2025' AS SUBJECT
  UNION ALL SELECT 2, '2025-12-02'::DATE, '2026-02-01'::DATE, 'Atualização de preços a partir de 1 de fevereiro de 2026'
), r AS (
  SELECT y.LETTER_K, s.CUST_N, p1.MONTHLY_NET_EUR - p0.MONTHLY_NET_EUR AS RISE
  FROM y
  JOIN W_SUBSCRIPTION s ON s.START_DATE <= y.SENT_DATE AND COALESCE(s.END_DATE, '9999-12-31') > y.SENT_DATE
  JOIN CAT_PRICE p0 ON p0.OFFER_CODE = s.OFFER_CODE AND DATEADD(day, -1, y.EFFECTIVE_DATE) BETWEEN p0.VALID_FROM AND COALESCE(p0.VALID_TO, '9999-12-31')
  JOIN CAT_PRICE p1 ON p1.OFFER_CODE = s.OFFER_CODE AND y.EFFECTIVE_DATE BETWEEN p1.VALID_FROM AND COALESCE(p1.VALID_TO, '9999-12-31')
  WHERE p1.MONTHLY_NET_EUR > p0.MONTHLY_NET_EUR
)
SELECT r.CUST_N * 10 + y.LETTER_K AS NOTIF_N, r.CUST_N, y.LETTER_K, y.SENT_DATE, y.EFFECTIVE_DATE, y.SUBJECT::VARCHAR AS SUBJECT,
       COUNT(*) AS RISING_SUBS, ROUND(SUM(r.RISE), 2) AS RISE_NET_EUR
FROM r
JOIN y ON y.LETTER_K = r.LETTER_K
JOIN W_CUSTOMER c ON c.CUST_N = r.CUST_N AND c.ACQ_DATE < y.SENT_DATE
GROUP BY r.CUST_N, y.LETTER_K, y.SENT_DATE, y.EFFECTIVE_DATE, y.SUBJECT;

-- The customer's main contract over time: their first plan (the one W_ANCHOR_SUB names) until a
-- plan change, then the new plan from the change date. Its brand and minimum term are what the
-- churn model reads each month, so a move to Floco ends the lock-in and adds Floco's hazard, and
-- a SnowTelco plan change starts a new 24-month term, as the contract SID records for it.
-- CONTRACT_END is exclusive: the next contract starts on it.
CREATE OR REPLACE TABLE W_MAIN_CONTRACT AS
WITH a AS (
  SELECT s.CUST_N, s.SUB_N, s.OFFER_CODE, s.BRAND, s.LOYALTY_MONTHS, s.START_DATE
  FROM W_SUBSCRIPTION s WHERE s.SUB_SEQ = 1
  QUALIFY ROW_NUMBER() OVER (PARTITION BY s.CUST_N ORDER BY s.LINE_K) = 1
)
SELECT a.CUST_N, 1 AS CONTRACT_SEQ, a.SUB_N AS CONTRACT_SUB_N, a.OFFER_CODE, a.BRAND, a.LOYALTY_MONTHS,
       a.START_DATE AS CONTRACT_START, ch.CHANGE_DATE AS CONTRACT_END
FROM a LEFT JOIN W_SUB_CHANGE ch ON ch.SUB_N = a.SUB_N
UNION ALL
SELECT a.CUST_N, 2, ch.SUB_N + 5000, ch.NEW_OFFER, o.BRAND, o.LOYALTY_MONTHS, ch.CHANGE_DATE, NULL
FROM a
JOIN W_SUB_CHANGE ch ON ch.SUB_N = a.SUB_N
JOIN CAT_OFFER o ON o.OFFER_CODE = ch.NEW_OFFER;

-- Minimum-term blocks of each main contract with a lock-in: 24 months from its start (block 0),
-- then a block every 24 months. A block from the first on is a new minimum term only by a contract
-- the customer signs. Residential bundle, sole-trader and SME customers get a retention offer 30
-- to 90 days before the new block, except a random 10% held out so its effect can be measured; 40%
-- of those offered accept (W_CHURN_RULE), and an accepted offer renews the term (REFIDELIZACAO). A
-- large company or public body renews by contract (RENOVACAO_CONTRATUAL): 02_world_92's renewal
-- deal, negotiated by its account manager or, for a public body, by a new public procurement, won
-- at every block end unless the customer leaves for another operator, over the price or the quality
-- of service within RENEWAL_LOST_DAYS of it; such a block lapses once churn is drawn (below). A
-- renewed term keeps the 24-month block, though the deal's service contract runs 12 to 36 months
-- (02_world_92): the churn model, the bills' loyalty discount and early-exit fee and the term ends
-- SID shows all run on the main contract's 24-month clock. A renewal carries the loyalty discount
-- of 5-36.5% (est., calibrated to ANACOM bundle ARPU, ex-VAT, and so that the renewals are billed
-- about what the loyalty discounts came to in 2025), the benefit a lock-in must give (Lei 16/2022
-- art. 131.º n.º 4), and an early-exit fee while it runs. Every other block end (an offer refused
-- or held out, a business renewal lost) leaves the contract running without a minimum term
-- (SEM_FIDELIZACAO): no loyalty discount and no early-exit fee, since a contract with a lock-in
-- that is extended automatically can be ended at any time, at a month's notice at most and at no
-- cost (art. 132.º n.º 1; art. 120.º n.os 10 and 12: the terms change only by express agreement).
-- V4 renewed 45.3% of the block ends without an accepted offer silently, large accounts' included.
-- Block 0 of an existing customer whose current plan started at an earlier renewal
-- (W_SUBSCRIPTION.START_DATE after ACQ_DATE) is an offer accepted before the data and carries the
-- discount too. A block governs the churn model from the calendar month it starts in, so none is
-- drawn that would start in the month of a plan change. IN_TERM_IF_NOT_OFFERED and
-- IN_TERM_IF_NO_LETTER are the block's term without the retention offers and without the price
-- letter (W_CHURN_KEY); STATUS, OFFER_MADE and END_DATE are set once churn is known (below).
CREATE OR REPLACE TABLE W_CONTRACT_TERM AS
WITH p AS (SELECT * FROM W_PARAM),
r AS (
  SELECT MAX(IFF(RULE_CODE = 'RETENTION_OFFER_HOLDOUT', VALUE, NULL)) AS HOLDOUT,
         MAX(IFF(RULE_CODE = 'RETENTION_OFFER_ACCEPT', VALUE, NULL)) AS ACCEPT
  FROM W_CHURN_RULE
), mc AS (
  SELECT mc.*, c.CUST_TYPE, c.IS_NEW, c.ACQ_DATE,
         IFF(mc.CONTRACT_SEQ = 1, mc.CUST_N, mc.CONTRACT_SUB_N) AS DRAW_KEY
  FROM W_MAIN_CONTRACT mc JOIN W_CUSTOMER c ON c.CUST_N = mc.CUST_N
  WHERE mc.LOYALTY_MONTHS > 0
), b AS (
  SELECT mc.*, k.INDEX::INT AS TERM_K, DATEADD(month, 24 * k.INDEX, mc.CONTRACT_START) AS TERM_START
  FROM mc CROSS JOIN p,
  TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, 1 + GREATEST(0, FLOOR(DATEDIFF(month, mc.CONTRACT_START, p.END_DATE) / 24))::INT))) k
  WHERE DATE_TRUNC(month, DATEADD(month, 24 * k.INDEX, mc.CONTRACT_START)) < DATE_TRUNC(month, COALESCE(mc.CONTRACT_END, '9999-12-31'))
), d AS (
  SELECT b.*,
         b.TERM_K >= 1 AND b.CUST_TYPE IN ('RES_BUNDLE', 'SOHO', 'SME') AS IN_OFFER_SCOPE,
         b.TERM_K >= 1 AND b.CUST_TYPE IN ('CORP', 'PUB') AS RENEWS_BY_CONTRACT,
         SYN_U2(b.DRAW_KEY, b.TERM_K, 'rethold') AS U_HOLDOUT,
         SYN_U2(b.DRAW_KEY, b.TERM_K, 'retacc') AS U_ACCEPT,
         SYN_U2(b.DRAW_KEY, b.TERM_K, 'retdisc') AS U_DISCOUNT
  FROM b
), e AS (
  SELECT d.*,
         d.IN_OFFER_SCOPE AND d.U_HOLDOUT < r.HOLDOUT AS RET_HOLDOUT,
         d.IN_OFFER_SCOPE AND d.U_HOLDOUT >= r.HOLDOUT AS RET_OFFERED,
         d.IN_OFFER_SCOPE AND d.U_HOLDOUT >= r.HOLDOUT AND d.U_ACCEPT < r.ACCEPT AS RET_ACCEPTED
  FROM d CROSS JOIN r
)
SELECT e.CUST_N, e.CONTRACT_SEQ, e.CONTRACT_SUB_N, e.TERM_K, e.TERM_START,
       LEAST(DATEADD(day, -1, DATEADD(month, 24 * (e.TERM_K + 1), e.CONTRACT_START)),
             DATEADD(day, -1, COALESCE(e.CONTRACT_END, '9999-12-31'))) AS TERM_END,
       CASE WHEN e.TERM_K = 0 AND e.CONTRACT_SEQ = 2 THEN 'ALTERACAO'
            WHEN e.TERM_K = 0 AND NOT e.IS_NEW AND e.CONTRACT_START > e.ACQ_DATE THEN 'RENOVACAO_ANTERIOR'
            WHEN e.TERM_K = 0 THEN 'ADESAO'
            WHEN e.RET_ACCEPTED THEN 'REFIDELIZACAO'
            WHEN e.RENEWS_BY_CONTRACT THEN 'RENOVACAO_CONTRATUAL'
            ELSE 'SEM_FIDELIZACAO' END::VARCHAR AS TERM_KIND,
       e.TERM_K = 0 OR e.RET_ACCEPTED OR e.RENEWS_BY_CONTRACT AS IS_IN_TERM,
       -- without the retention offers only the first block and the business renewals are minimum terms; without
       -- the price letter the same blocks as with it, until a business renewal follows its own churn (below)
       e.TERM_K = 0 OR e.RENEWS_BY_CONTRACT AS IN_TERM_IF_NOT_OFFERED,
       e.TERM_K = 0 OR e.RET_ACCEPTED OR e.RENEWS_BY_CONTRACT AS IN_TERM_IF_NO_LETTER,
       e.IN_OFFER_SCOPE, e.RET_HOLDOUT, e.RET_OFFERED, e.RET_ACCEPTED,
       IFF(e.IN_OFFER_SCOPE, DATEADD(day, -(30 + FLOOR(60 * SYN_U2(e.DRAW_KEY, e.TERM_K, 'retoffd')))::INT, e.TERM_START), NULL) AS RET_OFFER_DATE,
       IFF((e.TERM_K = 0 AND NOT e.IS_NEW AND e.CONTRACT_SEQ = 1 AND e.CONTRACT_START > e.ACQ_DATE) OR e.RET_ACCEPTED OR e.RENEWS_BY_CONTRACT,
            0.05 + 0.315 * e.U_DISCOUNT, NULL) AS DISCOUNT_PCT,
       e.U_HOLDOUT, e.U_ACCEPT,
       NULL::BOOLEAN AS OFFER_MADE, NULL::DATE AS END_DATE, NULL::VARCHAR AS STATUS
FROM e;

-- Marketing campaigns.
CREATE OR REPLACE TABLE W_CAMPAIGN AS
SELECT column1 AS CAMPAIGN_N, column2 AS NAME, column3::DATE AS START_DATE, column4::DATE AS END_DATE, column5 AS CAMPAIGN_TYPE,
       column6 AS TARGET, column7 AS OFFER_CODE
FROM VALUES
  (1, 'Black Friday 2024 - Snow 4 1 Giga', '2024-11-22', '2024-12-02', 'Aquisição', 'RES_MOBILE', 'SC_4_1G'),
  (2, 'Retenção pós-entrada DIGI', '2024-11-15', '2025-03-31', 'Retenção', 'OUT_OF_TERM', 'SC_4_500'),
  (3, 'Lançamento Floco', '2025-02-03', '2025-04-30', 'Aquisição', 'ALL', 'FL_MOV50'),
  (4, 'Upgrade Fibra 1 Giga', '2025-05-15', '2025-07-15', 'Upsell', 'RES_BUNDLE', 'SC_CASA1G'),
  (5, 'Verão em roaming', '2025-07-01', '2025-08-31', 'Fidelização', 'RES_MOBILE', 'SC_MOVUNL'),
  (6, 'Regresso às aulas - Móvel Ilimitado 5G', '2025-09-01', '2025-10-15', 'Upsell', 'RES_MOBILE', 'SC_MOVUNL'),
  (7, 'Black Friday 2025 - Snow 5 Max', '2025-11-21', '2025-12-01', 'Aquisição', 'RES_BUNDLE', 'SC_5_MAX'),
  (8, 'Retenção fim de fidelização 2026', '2026-01-15', '2026-06-30', 'Retenção', 'OUT_OF_TERM', 'SC_4_1G'),
  (9, 'Empresas: Frota 5G', '2026-03-01', '2026-05-31', 'Upsell', 'SME', 'SB_MOVUNL'),
  (10, 'Regresso às aulas 2026', '2026-09-01', '2026-10-15', 'Upsell', 'RES_MOBILE', 'SC_MOVUNL');

-- GDPR (RGPD) consents. Four purposes per customer: e-mail, SMS and phone marketing, and
-- profiling (usage analysis for offers). The choice is recorded at sign-up (customers older than
-- the GDPR re-confirmed in spring 2018); ~4% change their mind during the window (in the app, the
-- customer area, a shop or by phone: 02_world_75, which also removes a change dated after the
-- customer left). Drawn here because the campaign plan below reaches customers only through a
-- channel they consented to. Opt-outs that follow a campaign contact are added by the engagement
-- layer (02_world_80). Consent rates (est., in line with European telco opt-in levels): e-mail
-- ~50% of customers with an address, SMS ~42%, phone ~27%, profiling ~38%.
CREATE OR REPLACE TABLE W_CONSENT_PURPOSE AS
SELECT column1 AS PURPOSE_K, column2 AS PURPOSE, column3 AS CHANNEL, column4 AS DESCRIPTION
FROM VALUES
  (1, 'Marketing por e-mail', 'E-mail', 'Envio de ofertas e novidades por e-mail'),
  (2, 'Marketing por SMS', 'SMS', 'Envio de ofertas e novidades por SMS'),
  (3, 'Marketing por telefone', 'Telemarketing', 'Contacto telefónico com ofertas comerciais'),
  (4, 'Definição de perfis', NULL, 'Análise de consumos e utilização para personalizar ofertas');

CREATE OR REPLACE TABLE W_CONSENT_BASE AS
WITH c AS (
  SELECT c.CUST_N, c.ACQ_DATE, c.IS_ORGANIZATION, c.AGE_AT_START, i.HAS_EMAIL,
         -- Customers from before the GDPR confirmed their choices in the spring 2018 re-permission campaign.
         IFF(c.ACQ_DATE < '2018-05-25', GREATEST(c.ACQ_DATE, DATEADD(day, -FLOOR(SYN_U(c.CUST_N, 'gdpr') * 80)::INT, '2018-05-25'::DATE)),
             c.ACQ_DATE) AS CONSENT_DATE,
         IFF(c.ACQ_DATE < '2018-03-01', 'Renovação de consentimentos RGPD (2018)', 'Contrato de adesão')::VARCHAR AS CONSENT_SOURCE
  FROM W_CUSTOMER c
  JOIN W_PERSON_ID i ON i.PERSON_N = IFF(c.IS_ORGANIZATION, 5000000 + c.CUST_N, c.CUST_N)
), x AS (
  SELECT c.*, p.PURPOSE_K, p.CHANNEL,
         CASE p.PURPOSE_K
           WHEN 1 THEN c.HAS_EMAIL AND SYN_U2(c.CUST_N, 1, 'consent') < IFF(c.IS_ORGANIZATION, 0.62, 0.50 + IFF(c.AGE_AT_START < 40, 0.06, 0))
           WHEN 2 THEN SYN_U2(c.CUST_N, 2, 'consent') < IFF(c.IS_ORGANIZATION, 0.30, 0.42 + IFF(c.AGE_AT_START < 40, 0.05, 0))
           WHEN 3 THEN SYN_U2(c.CUST_N, 3, 'consent') < IFF(c.IS_ORGANIZATION, 0.45, 0.25 + IFF(c.AGE_AT_START > 60, 0.06, 0))
           ELSE SYN_U2(c.CUST_N, 4, 'consent') < IFF(c.IS_ORGANIZATION, 0.30, 0.38)
         END AS INITIAL_GIVEN,
         -- A later change of mind during the window for ~4% of customer-purposes (where: 02_world_75).
         GREATEST(DATEADD(day, 1, c.CONSENT_DATE), (SELECT START_DATE FROM W_PARAM)) AS CHANGE_FROM,
         (SELECT END_DATE FROM W_PARAM) AS CHANGE_TO
  FROM c CROSS JOIN W_CONSENT_PURPOSE p
)
SELECT x.CUST_N, x.PURPOSE_K, x.CHANNEL, x.CONSENT_DATE, x.CONSENT_SOURCE, x.INITIAL_GIVEN,
       IFF(SYN_U2(x.CUST_N, x.PURPOSE_K, 'cchg') < 0.04 AND x.CHANGE_FROM < x.CHANGE_TO
             AND (x.PURPOSE_K <> 1 OR x.HAS_EMAIL),
           DATEADD(day, FLOOR(SYN_U2(x.CUST_N, x.PURPOSE_K, 'cchgd') * DATEDIFF(day, x.CHANGE_FROM, x.CHANGE_TO))::INT, x.CHANGE_FROM),
           NULL) AS CHANGE_DATE,
       NOT x.INITIAL_GIVEN AS CHANGE_TO_GIVEN,
       NULL::VARCHAR AS CHANGE_SOURCE
FROM x;

-- The campaign plan: one row per campaign and eligible customer, drawn before churn so that a
-- campaign can change who leaves. Of each campaign's eligible customers 47% are targeted at
-- random (ALVO) and the rest are its control group (CONTROLO), never contacted. A target is
-- planned for a day within the campaign and reached on the first channel, in a random preference
-- order (e-mail first 60%, SMS first 30%, phone first 10%), that they consented to on that day;
-- no consent, no contact. A contact can trigger an opt-out (unsubscribe link, STOP reply, "do not
-- call": e-mail 2.5%, SMS 4%, phone 6%, est.), after which that channel is never used again.
-- Retention campaigns (OUT_OF_TERM) are for residential postpaid customers out of commitment: the
-- block of the main contract the churn model reads for the campaign's first month is not in term
-- (W_CONTRACT_TERM). Who would respond is drawn for both groups, by campaign type and channel
-- (est.): retention 6% by e-mail, 9% by SMS and 25% by phone, more for price-sensitive customers;
-- upsell 2%, 3% and 8%; acquisition and loyalty 1.5%, 2.5% and 6%. A customer who responds to a
-- retention campaign has a 70% lower churn hazard for the 12 months after the month of the
-- contact (W_CHURN_RULE); the other campaigns change nothing about churn, so they are controls for
-- a measure of uplift. The contacts that happen (a target still with us on the planned day) are
-- W_CAMPAIGN_TARGET (02_world_80).
CREATE OR REPLACE TABLE W_CAMPAIGN_PLAN AS
WITH r AS (
  SELECT MAX(IFF(RULE_CODE = 'CAMPAIGN_TARGET_SHARE', VALUE, NULL)) AS TARGET_SHARE,
         MAX(IFF(RULE_CODE = 'RETENTION_CAMPAIGN', VALUE, NULL)) AS RET_EFFECT,
         MAX(IFF(RULE_CODE = 'RETENTION_CAMPAIGN_MONTHS', VALUE, NULL))::INT AS RET_MONTHS
  FROM W_CHURN_RULE
), ctr AS (
  -- The main contract of the campaign's first month and the block of it, as the churn model reads them.
  SELECT cp.CAMPAIGN_N, mc.CUST_N, mc.CONTRACT_SEQ,
         GREATEST(0, FLOOR(DATEDIFF(month, mc.CONTRACT_START, cp.START_DATE) / 24))::INT AS TERM_K
  FROM W_CAMPAIGN cp
  JOIN W_MAIN_CONTRACT mc ON mc.CONTRACT_SEQ = 1 OR DATE_TRUNC(month, mc.CONTRACT_START) <= DATE_TRUNC(month, cp.START_DATE)
  WHERE cp.TARGET = 'OUT_OF_TERM'
  QUALIFY ROW_NUMBER() OVER (PARTITION BY cp.CAMPAIGN_N, mc.CUST_N ORDER BY mc.CONTRACT_SEQ DESC) = 1
), in_term AS (
  SELECT ctr.CAMPAIGN_N, ctr.CUST_N
  FROM ctr JOIN W_CONTRACT_TERM t ON t.CUST_N = ctr.CUST_N AND t.CONTRACT_SEQ = ctr.CONTRACT_SEQ AND t.TERM_K = ctr.TERM_K
  WHERE t.IS_IN_TERM
), elig AS (
  SELECT cp.CAMPAIGN_N, cp.CAMPAIGN_TYPE, c.CUST_N, c.PRICE_SENSITIVITY,
         IFF(SYN_U2(c.CUST_N, cp.CAMPAIGN_N, 'target') < r.TARGET_SHARE, 'ALVO', 'CONTROLO')::VARCHAR AS ARM,
         DATEADD(day, FLOOR(SYN_U2(c.CUST_N, cp.CAMPAIGN_N, 'ctday') * DATEDIFF(day, cp.START_DATE, cp.END_DATE))::INT, cp.START_DATE) AS PLANNED_CONTACT_DATE,
         SYN_U2(c.CUST_N, cp.CAMPAIGN_N, 'ctch') AS U_CH
  FROM W_CAMPAIGN cp
  CROSS JOIN r
  JOIN W_CUSTOMER c ON (cp.TARGET = 'ALL' OR cp.TARGET = c.CUST_TYPE OR (cp.TARGET = 'OUT_OF_TERM' AND c.CUST_TYPE IN ('RES_BUNDLE', 'RES_MOBILE')))
  LEFT JOIN in_term it ON it.CAMPAIGN_N = cp.CAMPAIGN_N AND it.CUST_N = c.CUST_N
  WHERE c.ACQ_DATE < cp.START_DATE AND it.CUST_N IS NULL AND cp.START_DATE <= (SELECT END_DATE FROM W_PARAM)
), ok AS (
  -- Consent for each channel on the planned day (initial choice, then any later change).
  SELECT e.CAMPAIGN_N, e.CUST_N,
         BOOLOR_AGG(b.PURPOSE_K = 1 AND IFF(b.CHANGE_DATE <= e.PLANNED_CONTACT_DATE, b.CHANGE_TO_GIVEN, b.INITIAL_GIVEN)) AS OK_EMAIL,
         BOOLOR_AGG(b.PURPOSE_K = 2 AND IFF(b.CHANGE_DATE <= e.PLANNED_CONTACT_DATE, b.CHANGE_TO_GIVEN, b.INITIAL_GIVEN)) AS OK_SMS,
         BOOLOR_AGG(b.PURPOSE_K = 3 AND IFF(b.CHANGE_DATE <= e.PLANNED_CONTACT_DATE, b.CHANGE_TO_GIVEN, b.INITIAL_GIVEN)) AS OK_PHONE
  FROM elig e JOIN W_CONSENT_BASE b ON b.CUST_N = e.CUST_N AND b.PURPOSE_K IN (1, 2, 3)
  GROUP BY 1, 2
), ch AS (
  SELECT e.*,
         CASE WHEN e.U_CH < 0.6 THEN CASE WHEN ok.OK_EMAIL THEN 'E-mail' WHEN ok.OK_SMS THEN 'SMS' WHEN ok.OK_PHONE THEN 'Telemarketing' END
              WHEN e.U_CH < 0.9 THEN CASE WHEN ok.OK_SMS THEN 'SMS' WHEN ok.OK_EMAIL THEN 'E-mail' WHEN ok.OK_PHONE THEN 'Telemarketing' END
              ELSE CASE WHEN ok.OK_PHONE THEN 'Telemarketing' WHEN ok.OK_SMS THEN 'SMS' WHEN ok.OK_EMAIL THEN 'E-mail' END
         END::VARCHAR AS CHANNEL
  FROM elig e JOIN ok ON ok.CAMPAIGN_N = e.CAMPAIGN_N AND ok.CUST_N = e.CUST_N
), opt AS (
  SELECT ch.*,
         ch.CHANNEL IS NOT NULL
           AND SYN_U2(ch.CUST_N, ch.CAMPAIGN_N, 'optout') < CASE ch.CHANNEL WHEN 'E-mail' THEN 0.025 WHEN 'SMS' THEN 0.04 ELSE 0.06 END AS OPTS_OUT_IF_CONTACTED,
         CASE ch.CAMPAIGN_TYPE
           WHEN 'Retenção' THEN DECODE(ch.CHANNEL, 'E-mail', 0.06, 'SMS', 0.09, 0.25) * (0.6 + 0.8 * ch.PRICE_SENSITIVITY)
           WHEN 'Upsell' THEN DECODE(ch.CHANNEL, 'E-mail', 0.02, 'SMS', 0.03, 0.08)
           ELSE DECODE(ch.CHANNEL, 'E-mail', 0.015, 'SMS', 0.025, 0.06) END AS P_RESPONSE
  FROM ch
), seq AS (
  -- A target who opted out of a channel after an earlier campaign is not reached on it again.
  SELECT opt.*,
         COUNT_IF(opt.ARM = 'ALVO' AND opt.OPTS_OUT_IF_CONTACTED)
           OVER (PARTITION BY opt.CUST_N, opt.CHANNEL ORDER BY opt.PLANNED_CONTACT_DATE, opt.CAMPAIGN_N
                 ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS EARLIER_OPT_OUTS
  FROM opt
)
SELECT CAMPAIGN_N, CUST_N, ARM, PLANNED_CONTACT_DATE, CHANNEL,
       ARM = 'ALVO' AND CHANNEL IS NOT NULL AND COALESCE(EARLIER_OPT_OUTS, 0) = 0 AS IS_PLANNED_CONTACT,
       COALESCE(EARLIER_OPT_OUTS, 0) > 0 AS IS_SUPPRESSED,
       OPTS_OUT_IF_CONTACTED,
       ROUND(P_RESPONSE, 5) AS P_RESPONSE,
       CHANNEL IS NOT NULL AND SYN_U2(CUST_N, CAMPAIGN_N, 'cmpresp') < P_RESPONSE AS RESPONDS_IF_CONTACTED,
       IFF(CAMPAIGN_TYPE = 'Retenção', r.RET_EFFECT, 1.0) AS EFFECT_MULT,
       DATE_TRUNC(month, DATEADD(month, 1, PLANNED_CONTACT_DATE)) AS EFFECT_FROM_MONTH,
       DATEADD(month, r.RET_MONTHS, DATE_TRUNC(month, PLANNED_CONTACT_DATE)) AS EFFECT_TO_MONTH
FROM seq CROSS JOIN r;

-- -----------------------------------------------------------------------------
-- Monthly churn model. Hazard = base(type) x minimum term x price sensitivity x DIGI effect x
-- price letter x season x network pain x brand x retention campaign (W_CHURN_RULE). The first
-- month whose draw falls under the hazard is the churn month. Each month reads the main contract
-- then in force (W_MAIN_CONTRACT; a contract governs from the calendar month it starts in, so a
-- move to Floco brings Floco's hazard and ends the lock-in, and a SnowTelco plan change starts a
-- new term) and the 24-month block of it the month falls in (W_CONTRACT_TERM). Every factor is
-- kept, with the hazards the customer would have had without the price letter, without the
-- retention offers and without the retention campaigns, on the same draws (W_CHURN_KEY).
-- -----------------------------------------------------------------------------
-- The customer's first main subscription (02_world_88 reads it).
CREATE OR REPLACE TABLE W_ANCHOR_SUB AS
SELECT CUST_N, START_DATE, LOYALTY_MONTHS
FROM W_SUBSCRIPTION WHERE SUB_SEQ = 1
QUALIFY ROW_NUMBER() OVER (PARTITION BY CUST_N ORDER BY LINE_K) = 1;

CREATE OR REPLACE TABLE W_CHURN_MONTH AS
WITH r AS (
  SELECT MAX(IFF(RULE_CODE = 'TERM' AND LEVEL = 'IN_TERM', VALUE, NULL)) AS IN_TERM,
         MAX(IFF(RULE_CODE = 'TERM' AND LEVEL = 'AFTER_TERM', VALUE, NULL)) AS AFTER_TERM,
         MAX(IFF(RULE_CODE = 'PRICE_LETTER', VALUE, NULL)) AS LETTER,
         MAX(IFF(RULE_CODE = 'BRAND' AND LEVEL = 'Floco', VALUE, NULL)) AS FLOCO
  FROM W_CHURN_RULE
), cm AS (
  SELECT c.CUST_N, c.CUST_TYPE, c.PRICE_SENSITIVITY, t.NETWORK_PAIN, t.URBANITY, m.MONTH_START, m.MONTH_IDX
  FROM W_CUSTOMER c
  JOIN W_CUST_TRAIT t USING (CUST_N)
  JOIN W_ANCHOR_SUB a USING (CUST_N)
  JOIN W_MONTH m ON m.MONTH_START >= DATE_TRUNC(month, DATEADD(month, 1, c.ACQ_DATE)) OR (NOT c.IS_NEW)
  WHERE NOT c.IS_SUBSCRIPTION_FRAUD
), k AS (
  -- The main contract of the month, and the 24-month block of it the month falls in.
  SELECT cm.*,
         IFF(m2.CUST_N IS NULL, 1, 2) AS CONTRACT_SEQ,
         IFF(m2.CUST_N IS NULL, m1.BRAND, m2.BRAND) AS BRAND,
         IFF(m2.CUST_N IS NULL, m1.LOYALTY_MONTHS, m2.LOYALTY_MONTHS) AS LOYALTY_MONTHS,
         GREATEST(0, FLOOR(DATEDIFF(month, IFF(m2.CUST_N IS NULL, m1.CONTRACT_START, m2.CONTRACT_START), cm.MONTH_START) / 24))::INT AS BLOCK_K
  FROM cm
  JOIN W_MAIN_CONTRACT m1 ON m1.CUST_N = cm.CUST_N AND m1.CONTRACT_SEQ = 1
  LEFT JOIN W_MAIN_CONTRACT m2 ON m2.CUST_N = cm.CUST_N AND m2.CONTRACT_SEQ = 2 AND DATE_TRUNC(month, m2.CONTRACT_START) <= cm.MONTH_START
), ce AS (
  -- Months within the effect of a retention campaign the customer responds to when contacted as
  -- planned. The effect starts the month after the contact, so it never reaches a customer who
  -- left before it.
  SELECT p.CUST_N, m.MONTH_START, MIN(p.EFFECT_MULT) AS F_CAMPAIGN
  FROM W_CAMPAIGN_PLAN p JOIN W_MONTH m ON m.MONTH_START BETWEEN p.EFFECT_FROM_MONTH AND p.EFFECT_TO_MONTH
  WHERE p.IS_PLANNED_CONTACT AND p.RESPONDS_IF_CONTACTED AND p.EFFECT_MULT < 1
  GROUP BY 1, 2
), f AS (
  SELECT k.CUST_N, k.MONTH_START, k.MONTH_IDX, k.CONTRACT_SEQ, k.BRAND,
         IFF(k.LOYALTY_MONTHS > 0, k.BLOCK_K, NULL) AS TERM_K,
         COALESCE(t.IS_IN_TERM, FALSE) AS IN_TERM,
         COALESCE(t.IN_TERM_IF_NOT_OFFERED, FALSE) AS IN_TERM_IF_NOT_OFFERED,
         COALESCE(t.IN_TERM_IF_NO_LETTER, FALSE) AS IN_TERM_IF_NO_LETTER,
         -- the month a price update the customer was written to about takes effect, or the next
         l.CUST_N IS NOT NULL AS IS_LETTER_MONTH,
         b.VALUE AS F_BASE,
         IFF(COALESCE(t.IS_IN_TERM, FALSE), r.IN_TERM, IFF(k.LOYALTY_MONTHS > 0, r.AFTER_TERM, 1.0)) AS F_TERM,
         IFF(COALESCE(t.IN_TERM_IF_NOT_OFFERED, FALSE), r.IN_TERM, IFF(k.LOYALTY_MONTHS > 0, r.AFTER_TERM, 1.0)) AS F_TERM_IF_NOT_OFFERED,
         IFF(COALESCE(t.IN_TERM_IF_NO_LETTER, FALSE), r.IN_TERM, IFF(k.LOYALTY_MONTHS > 0, r.AFTER_TERM, 1.0)) AS F_TERM_IF_NO_LETTER,
         0.50 + 1.40 * k.PRICE_SENSITIVITY AS F_PRICE_SENSITIVITY,
         1 + IFF(k.MONTH_START >= '2024-11-01',
                 IFF(k.MONTH_START < '2025-07-01', 1.1, 0.6) * k.PRICE_SENSITIVITY * (0.35 + 0.65 * k.URBANITY), 0) AS F_DIGI,
         IFF(l.CUST_N IS NOT NULL, r.LETTER, 1.0) AS F_LETTER,
         COALESCE(s.VALUE, 1.0) AS F_SEASON,
         0.70 + 0.90 * k.NETWORK_PAIN AS F_NETWORK,
         IFF(k.BRAND = 'Floco', r.FLOCO, 1.0) AS F_BRAND,
         COALESCE(ce.F_CAMPAIGN, 1.0) AS F_CAMPAIGN,
         SYN_U2(k.CUST_N, k.MONTH_IDX, 'churn') AS U
  FROM k
  CROSS JOIN r
  JOIN W_CHURN_RULE b ON b.RULE_CODE = 'BASE_HAZARD' AND b.LEVEL = k.CUST_TYPE
  LEFT JOIN W_CHURN_RULE s ON s.RULE_CODE = 'SEASON' AND s.LEVEL = MONTH(k.MONTH_START)::VARCHAR
  LEFT JOIN W_CONTRACT_TERM t ON t.CUST_N = k.CUST_N AND t.CONTRACT_SEQ = k.CONTRACT_SEQ AND t.TERM_K = k.BLOCK_K
  LEFT JOIN W_PRICE_LETTER l ON l.CUST_N = k.CUST_N AND k.MONTH_START IN (l.EFFECTIVE_DATE, DATEADD(month, 1, l.EFFECTIVE_DATE))
  LEFT JOIN ce ON ce.CUST_N = k.CUST_N AND ce.MONTH_START = k.MONTH_START
)
SELECT f.*,
       F_BASE * F_TERM * F_PRICE_SENSITIVITY * F_DIGI * F_LETTER * F_SEASON * F_NETWORK * F_BRAND * F_CAMPAIGN AS HAZARD,
       F_BASE * F_TERM_IF_NO_LETTER * F_PRICE_SENSITIVITY * F_DIGI * F_SEASON * F_NETWORK * F_BRAND * F_CAMPAIGN AS HAZARD_IF_NO_LETTER,
       F_BASE * F_TERM_IF_NOT_OFFERED * F_PRICE_SENSITIVITY * F_DIGI * F_LETTER * F_SEASON * F_NETWORK * F_BRAND * F_CAMPAIGN AS HAZARD_IF_NOT_OFFERED,
       F_BASE * F_TERM * F_PRICE_SENSITIVITY * F_DIGI * F_LETTER * F_SEASON * F_NETWORK * F_BRAND AS HAZARD_IF_NO_CAMPAIGN
FROM f;

-- A large company's or public body's renewal is won unless the customer leaves for a reason a rival
-- wins (another operator, the price or the quality of service: W_CUST_LIFE's reasons once the 'why'
-- draw is 0.11 or more) after the term end, within RENEWAL_LOST_DAYS of it and by the end of the data,
-- as 02_world_92 decides its renewal deal; a renewal lost leaves the block without a minimum term. The
-- renewal and the churn decide each other, so the churn drawn above, with every business block
-- renewed, decides which are lost: a lapse only raises the block's months to the after-term factor
-- from its start, so the churn can only come earlier, and a lost renewal stays lost (or the customer
-- leaves before the block, which then never began). The same is done with the churn the customer
-- would have had without the price letter, for IN_TERM_IF_NO_LETTER; the retention offers and
-- campaigns never reach these customers.
UPDATE W_CONTRACT_TERM t
SET TERM_KIND = IFF(x.LOST, 'SEM_FIDELIZACAO', t.TERM_KIND),
    IS_IN_TERM = t.IS_IN_TERM AND NOT x.LOST,
    IN_TERM_IF_NOT_OFFERED = t.IN_TERM_IF_NOT_OFFERED AND NOT x.LOST,
    IN_TERM_IF_NO_LETTER = t.IN_TERM_IF_NO_LETTER AND NOT x.LOST_IF_NO_LETTER,
    DISCOUNT_PCT = IFF(x.LOST, NULL, t.DISCOUNT_PCT)
FROM (
  SELECT b.CUST_N, b.CONTRACT_SEQ, b.TERM_K,
         COALESCE(l.CHURN_DATE > b.TERM_START AND l.CHURN_DATE <= DATEADD(day, r.VALUE, b.TERM_START) AND l.CHURN_DATE <= p.END_DATE, FALSE) AS LOST,
         COALESCE(l.CHURN_DATE_IF_NO_LETTER > b.TERM_START AND l.CHURN_DATE_IF_NO_LETTER <= DATEADD(day, r.VALUE, b.TERM_START)
                  AND l.CHURN_DATE_IF_NO_LETTER <= p.END_DATE, FALSE) AS LOST_IF_NO_LETTER
  FROM W_CONTRACT_TERM b
  CROSS JOIN W_PARAM p
  JOIN (SELECT m.CUST_N, c.CUST_TYPE,
               -- the churn day as W_CUST_LIFE dates it
               GREATEST(DATEADD(day, 20, c.ACQ_DATE),
                        DATEADD(day, FLOOR(SYN_U(m.CUST_N, 'churnday') * 28), MIN(IFF(m.U < m.HAZARD, m.MONTH_START, NULL)))) AS CHURN_DATE,
               GREATEST(DATEADD(day, 20, c.ACQ_DATE),
                        DATEADD(day, FLOOR(SYN_U(m.CUST_N, 'churnday') * 28), MIN(IFF(m.U < m.HAZARD_IF_NO_LETTER, m.MONTH_START, NULL)))) AS CHURN_DATE_IF_NO_LETTER
        FROM W_CHURN_MONTH m JOIN W_CUSTOMER c ON c.CUST_N = m.CUST_N
        WHERE c.CUST_TYPE IN ('CORP', 'PUB') AND SYN_U(m.CUST_N, 'why') >= 0.11
        GROUP BY m.CUST_N, c.CUST_TYPE, c.ACQ_DATE) l ON l.CUST_N = b.CUST_N
  JOIN W_CHURN_RULE r ON r.RULE_CODE = 'RENEWAL_LOST_DAYS' AND r.LEVEL = l.CUST_TYPE
  WHERE b.TERM_KIND = 'RENOVACAO_CONTRATUAL'
) x
WHERE x.CUST_N = t.CUST_N AND x.CONTRACT_SEQ = t.CONTRACT_SEQ AND x.TERM_K = t.TERM_K AND (x.LOST OR x.LOST_IF_NO_LETTER);

-- The months of a block that lapsed follow it, at the after-term factor, in each world.
UPDATE W_CHURN_MONTH m
SET IN_TERM = t.IS_IN_TERM, IN_TERM_IF_NOT_OFFERED = t.IN_TERM_IF_NOT_OFFERED, IN_TERM_IF_NO_LETTER = t.IN_TERM_IF_NO_LETTER,
    F_TERM = IFF(t.IS_IN_TERM, r.IN_TERM, r.AFTER_TERM),
    F_TERM_IF_NOT_OFFERED = IFF(t.IN_TERM_IF_NOT_OFFERED, r.IN_TERM, r.AFTER_TERM),
    F_TERM_IF_NO_LETTER = IFF(t.IN_TERM_IF_NO_LETTER, r.IN_TERM, r.AFTER_TERM),
    HAZARD = m.F_BASE * IFF(t.IS_IN_TERM, r.IN_TERM, r.AFTER_TERM) * m.F_PRICE_SENSITIVITY * m.F_DIGI * m.F_LETTER * m.F_SEASON
             * m.F_NETWORK * m.F_BRAND * m.F_CAMPAIGN,
    HAZARD_IF_NO_LETTER = m.F_BASE * IFF(t.IN_TERM_IF_NO_LETTER, r.IN_TERM, r.AFTER_TERM) * m.F_PRICE_SENSITIVITY * m.F_DIGI * m.F_SEASON
                          * m.F_NETWORK * m.F_BRAND * m.F_CAMPAIGN,
    HAZARD_IF_NOT_OFFERED = m.F_BASE * IFF(t.IN_TERM_IF_NOT_OFFERED, r.IN_TERM, r.AFTER_TERM) * m.F_PRICE_SENSITIVITY * m.F_DIGI * m.F_LETTER
                            * m.F_SEASON * m.F_NETWORK * m.F_BRAND * m.F_CAMPAIGN,
    HAZARD_IF_NO_CAMPAIGN = m.F_BASE * IFF(t.IS_IN_TERM, r.IN_TERM, r.AFTER_TERM) * m.F_PRICE_SENSITIVITY * m.F_DIGI * m.F_LETTER * m.F_SEASON
                            * m.F_NETWORK * m.F_BRAND
FROM W_CONTRACT_TERM t,
     (SELECT MAX(IFF(RULE_CODE = 'TERM' AND LEVEL = 'IN_TERM', VALUE, NULL)) AS IN_TERM,
             MAX(IFF(RULE_CODE = 'TERM' AND LEVEL = 'AFTER_TERM', VALUE, NULL)) AS AFTER_TERM
      FROM W_CHURN_RULE) r
WHERE t.CUST_N = m.CUST_N AND t.CONTRACT_SEQ = m.CONTRACT_SEQ AND t.TERM_K = m.TERM_K
  AND (m.IN_TERM <> t.IS_IN_TERM OR m.IN_TERM_IF_NOT_OFFERED <> t.IN_TERM_IF_NOT_OFFERED OR m.IN_TERM_IF_NO_LETTER <> t.IN_TERM_IF_NO_LETTER);

-- Each customer's voluntary churn month (W_CUST_LIFE adds non-payment and fraud) and the one they
-- would have had without the price letter (then a business renewal follows that churn), without the
-- retention offers (then no term is renewed after the first but by a business contract) or without
-- the retention campaigns: the first month whose draw falls under each hazard, NULL for none by the
-- end of the data. The answer key of the price-rise, retention-offer and campaign-uplift analyses.
CREATE OR REPLACE TABLE W_CHURN_KEY AS
SELECT CUST_N,
       MIN(IFF(U < HAZARD, MONTH_START, NULL)) AS CHURN_MONTH,
       MIN(IFF(U < HAZARD_IF_NO_LETTER, MONTH_START, NULL)) AS CHURN_MONTH_IF_NO_LETTER,
       MIN(IFF(U < HAZARD_IF_NOT_OFFERED, MONTH_START, NULL)) AS CHURN_MONTH_IF_NOT_OFFERED,
       MIN(IFF(U < HAZARD_IF_NO_CAMPAIGN, MONTH_START, NULL)) AS CHURN_MONTH_IF_NO_CAMPAIGN
FROM W_CHURN_MONTH
GROUP BY CUST_N;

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
  SELECT m.CUST_N, m.MONTH_START AS CHURN_MONTH, m.IS_LETTER_MONTH
  FROM W_CHURN_KEY k JOIN W_CHURN_MONTH m ON m.CUST_N = k.CUST_N AND m.MONTH_START = k.CHURN_MONTH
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
           -- only a customer told their price was rising leaves for that reason
           WHEN f.IS_LETTER_MONTH AND SYN_U(c.CUST_N, 'why2') < 0.5 THEN 'Aumento de preço'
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

-- What was drawn before churn, once churn is known. A letter reaches only a customer still with us
-- on the day it is sent, and a plan change dated after the customer left never happened.
DELETE FROM W_PRICE_LETTER l USING W_CUST_LIFE c WHERE c.CUST_N = l.CUST_N AND c.CHURN_DATE <= l.SENT_DATE;
DELETE FROM W_MAIN_CONTRACT mc USING W_CUST_LIFE c
WHERE c.CUST_N = mc.CUST_N AND mc.CONTRACT_SEQ = 2 AND c.CHURN_DATE <= mc.CONTRACT_START;
UPDATE W_MAIN_CONTRACT SET CONTRACT_END = NULL
WHERE CONTRACT_SEQ = 1 AND CONTRACT_END IS NOT NULL
  AND CUST_N NOT IN (SELECT CUST_N FROM W_MAIN_CONTRACT WHERE CONTRACT_SEQ = 2);

-- Each minimum-term block: its retention offer was made if the customer was still with us on the
-- day (within the data); the block never began (NAO_INICIADO, the customer left first), ended
-- with them (CESSADO), ran its course (CONCLUIDO), was running at the end of the data (EM_CURSO)
-- or begins after it (POR_INICIAR). A block that never began or begins later is kept only when
-- its offer was made. END_DATE is the block's last day.
UPDATE W_CONTRACT_TERM t
SET OFFER_MADE = t.RET_OFFERED AND t.RET_OFFER_DATE <= p.END_DATE AND COALESCE(l.CHURN_DATE, '9999-12-31') > t.RET_OFFER_DATE,
    STATUS = CASE WHEN l.CHURN_DATE <= t.TERM_START THEN 'NAO_INICIADO'
                  WHEN t.TERM_START > p.END_DATE THEN 'POR_INICIAR'
                  WHEN l.CHURN_DATE <= t.TERM_END THEN 'CESSADO'
                  WHEN t.TERM_END <= p.END_DATE THEN 'CONCLUIDO'
                  ELSE 'EM_CURSO' END,
    END_DATE = CASE WHEN l.CHURN_DATE <= t.TERM_START THEN NULL
                    WHEN l.CHURN_DATE <= t.TERM_END THEN l.CHURN_DATE
                    WHEN t.TERM_END <= p.END_DATE THEN t.TERM_END END
FROM W_CUST_LIFE l, W_PARAM p
WHERE l.CUST_N = t.CUST_N;
DELETE FROM W_CONTRACT_TERM WHERE STATUS IN ('NAO_INICIADO', 'POR_INICIAR') AND NOT OFFER_MADE;

-- A campaign is for the customers still with us on its first day: who left before it was never in it.
DELETE FROM W_CAMPAIGN_PLAN p USING W_CUST_LIFE l, W_CAMPAIGN cp
WHERE l.CUST_N = p.CUST_N AND cp.CAMPAIGN_N = p.CAMPAIGN_N AND l.CHURN_DATE <= cp.START_DATE;

-- The churn model reads every customer-month once and each rule as W_CHURN_RULE states it, each
-- hazard is its factors' product and each month of a block that began is in term in each world
-- exactly when the block is, a price-rise leaver got the letter, no block of a customer type the
-- offers serve is renewed or discounted without an accepted offer, a large company's or public
-- body's block is renewed, with its discount, exactly when its customer did not leave for another
-- operator, the price or the quality of service within RENEWAL_LOST_DAYS of its start (in the world
-- without the letter too, unless the customer would have left before it), and the renewal and offer
-- shares of the blocks that began are what the rules say for each customer type, over the customers
-- who stay where the rule says so (within a point, or 3.5 standard errors where a type is small, as
-- at 1% scale).
SELECT CASE
         WHEN x.ROWS_ <> x.CUSTOMER_MONTHS OR x.ROWS_ <> x.EXPECTED
           THEN 'CHECK FAILED (churn model): ' || x.ROWS_ || ' rows for ' || x.CUSTOMER_MONTHS || ' customer-months, '
                || x.EXPECTED || ' expected'
         WHEN x.BAD_HAZARD > 0 THEN 'CHECK FAILED (churn model): ' || x.BAD_HAZARD || ' hazards outside (0, 1)'
         WHEN x.BAD_PRODUCT > 0 THEN 'CHECK FAILED (churn model): ' || x.BAD_PRODUCT || ' customer-months whose hazards are not their factors'' product'
         WHEN x.BAD_LETTER > 0 THEN 'CHECK FAILED (churn model): ' || x.BAD_LETTER || ' price-rise leavers or letter months without a letter'
         WHEN y.OUT_OF_STEP > 0 THEN 'CHECK FAILED (churn model): ' || y.OUT_OF_STEP || ' customer-months in or out of term unlike their block'
         WHEN y.UNACCEPTED > 0
           THEN 'CHECK FAILED (churn model): ' || y.UNACCEPTED || ' terms renewed or discounted without an accepted retention offer'
         WHEN z.BAD_RENEWAL > 0
           THEN 'CHECK FAILED (churn model): ' || z.BAD_RENEWAL || ' term ends of large companies or public bodies renewed though the customer '
                || 'left for a rival within RENEWAL_LOST_DAYS, or not renewed though it stayed'
         WHEN g.OFF_TYPES > 0 OR ABS(y.HELD_OUT - 0.10) > 0.01 OR ABS(y.ACCEPTED - 0.40) > 0.01
           THEN 'CHECK FAILED (churn model): term ends renewed ' || g.BY_TYPE || ' (want the RENEWAL_SHARE rules), offers held out '
                || ROUND(100 * y.HELD_OUT, 1) || '%, accepted ' || ROUND(100 * y.ACCEPTED, 1) || '% (want 10, 40)'
         ELSE 'churn model OK: ' || k.LEAVERS || ' voluntary leavers; without the price letter ' || k.IF_NO_LETTER
              || ', without the retention offers ' || k.IF_NOT_OFFERED || ', without the retention campaigns ' || k.IF_NO_CAMPAIGN
              || '; letters ' || (SELECT COUNT_IF(LETTER_K = 1) || ' (2025) and ' || COUNT_IF(LETTER_K = 2) || ' (2026)' FROM W_PRICE_LETTER)
              || '; term ends renewed ' || ROUND(100 * y.RENEWED, 1) || '% (' || g.BY_TYPE || ', large companies and public bodies over the '
              || 'customers who stay): ' || y.BY_OFFER || ' by an accepted offer and ' || z.RENEWED || ' by a business contract, '
              || z.LOST || ' business renewals lost to a rival within ' || z.LOST_DAYS || ' days; retention offers made '
              || (SELECT COUNT_IF(OFFER_MADE) FROM W_CONTRACT_TERM)
       END
FROM (SELECT COUNT(*) AS ROWS_, COUNT(DISTINCT CUST_N, MONTH_START) AS CUSTOMER_MONTHS,
             (SELECT COUNT(*) FROM W_CUSTOMER c JOIN W_ANCHOR_SUB a USING (CUST_N)
              JOIN W_MONTH m ON m.MONTH_START >= DATE_TRUNC(month, DATEADD(month, 1, c.ACQ_DATE)) OR (NOT c.IS_NEW)
              WHERE NOT c.IS_SUBSCRIPTION_FRAUD) AS EXPECTED,
             COUNT_IF(HAZARD <= 0 OR HAZARD >= 1) AS BAD_HAZARD,
             COUNT_IF(ABS(HAZARD - F_BASE * F_TERM * F_PRICE_SENSITIVITY * F_DIGI * F_LETTER * F_SEASON * F_NETWORK * F_BRAND * F_CAMPAIGN) > 1e-12
                      OR ABS(HAZARD_IF_NO_LETTER - F_BASE * F_TERM_IF_NO_LETTER * F_PRICE_SENSITIVITY * F_DIGI * F_SEASON * F_NETWORK * F_BRAND * F_CAMPAIGN) > 1e-12
                      OR ABS(HAZARD_IF_NOT_OFFERED - F_BASE * F_TERM_IF_NOT_OFFERED * F_PRICE_SENSITIVITY * F_DIGI * F_LETTER * F_SEASON * F_NETWORK * F_BRAND
                                                     * F_CAMPAIGN) > 1e-12
                      OR ABS(HAZARD_IF_NO_CAMPAIGN - F_BASE * F_TERM * F_PRICE_SENSITIVITY * F_DIGI * F_LETTER * F_SEASON * F_NETWORK * F_BRAND) > 1e-12) AS BAD_PRODUCT,
             COUNT_IF(IS_LETTER_MONTH <> (F_LETTER > 1))
               + (SELECT COUNT(*) FROM W_CUST_LIFE l
                  WHERE l.CHURN_REASON = 'Aumento de preço'
                    AND NOT EXISTS (SELECT 1 FROM W_PRICE_LETTER p WHERE p.CUST_N = l.CUST_N
                                      AND DATE_TRUNC(month, l.CHURN_DATE) IN (p.EFFECTIVE_DATE, DATEADD(month, 1, p.EFFECTIVE_DATE)))) AS BAD_LETTER
      FROM W_CHURN_MONTH) x,
     (SELECT COUNT_IF(CHURN_MONTH IS NOT NULL) AS LEAVERS, COUNT_IF(CHURN_MONTH_IF_NO_LETTER IS NOT NULL) AS IF_NO_LETTER,
             COUNT_IF(CHURN_MONTH_IF_NOT_OFFERED IS NOT NULL) AS IF_NOT_OFFERED, COUNT_IF(CHURN_MONTH_IF_NO_CAMPAIGN IS NOT NULL) AS IF_NO_CAMPAIGN
      FROM W_CHURN_KEY) k,
     (SELECT AVG(IFF(t.STATUS IN ('CONCLUIDO', 'CESSADO', 'EM_CURSO'), IFF(t.IS_IN_TERM, 1, 0), NULL)) AS RENEWED,
             AVG(IFF(t.STATUS IN ('CONCLUIDO', 'CESSADO', 'EM_CURSO') AND t.IN_OFFER_SCOPE, IFF(t.RET_HOLDOUT, 1, 0), NULL)) AS HELD_OUT,
             AVG(IFF(t.STATUS IN ('CONCLUIDO', 'CESSADO', 'EM_CURSO') AND t.RET_OFFERED, IFF(t.RET_ACCEPTED, 1, 0), NULL)) AS ACCEPTED,
             COUNT_IF(t.STATUS IN ('CONCLUIDO', 'CESSADO', 'EM_CURSO') AND t.TERM_KIND = 'REFIDELIZACAO') AS BY_OFFER,
             -- the customer types that renew by contract are checked against their churn below
             COUNT_IF(d.LEVEL IS NULL AND (t.IS_IN_TERM OR t.DISCOUNT_PCT IS NOT NULL OR t.TERM_KIND <> 'SEM_FIDELIZACAO') AND NOT t.RET_ACCEPTED) AS UNACCEPTED,
             (SELECT COUNT(*) FROM W_CHURN_MONTH m
              JOIN W_CONTRACT_TERM b ON b.CUST_N = m.CUST_N AND b.CONTRACT_SEQ = m.CONTRACT_SEQ AND b.TERM_K = m.TERM_K
                   AND b.STATUS IN ('CONCLUIDO', 'CESSADO', 'EM_CURSO')
              WHERE m.IN_TERM <> b.IS_IN_TERM OR m.IN_TERM_IF_NOT_OFFERED <> b.IN_TERM_IF_NOT_OFFERED
                 OR m.IN_TERM_IF_NO_LETTER <> b.IN_TERM_IF_NO_LETTER) AS OUT_OF_STEP
      FROM W_CONTRACT_TERM t JOIN W_CUSTOMER c ON c.CUST_N = t.CUST_N
      LEFT JOIN W_CHURN_RULE d ON d.RULE_CODE = 'RENEWAL_LOST_DAYS' AND d.LEVEL = c.CUST_TYPE
      WHERE t.TERM_K >= 1) y,
     (SELECT COUNT_IF(TERM_KIND <> IFF(LOST, 'SEM_FIDELIZACAO', 'RENOVACAO_CONTRATUAL') OR IS_IN_TERM = LOST OR IN_TERM_IF_NOT_OFFERED = LOST
                      OR (DISCOUNT_PCT IS NULL) <> LOST OR IN_OFFER_SCOPE
                      OR (IN_TERM_IF_NO_LETTER = LOST_IF_NO_LETTER AND COALESCE(CHURN_DATE_IF_NO_LETTER > TERM_START, TRUE))) AS BAD_RENEWAL,
             COUNT_IF(NOT LOST) AS RENEWED, COUNT_IF(LOST) AS LOST, MAX(LOST_DAYS) AS LOST_DAYS
      FROM (SELECT t.*, d.VALUE AS LOST_DAYS, q.CHURN_DATE_IF_NO_LETTER,
                   COALESCE(l.CHURN_REASON IN ('Mudança de operador', 'Aumento de preço', 'Qualidade de serviço')
                            AND l.CHURN_DATE > t.TERM_START AND l.CHURN_DATE <= DATEADD(day, d.VALUE, t.TERM_START), FALSE) AS LOST,
                   -- without the letter: the same reasons, which do not depend on it ('why' 0.11 or more)
                   COALESCE(SYN_U(t.CUST_N, 'why') >= 0.11 AND q.CHURN_DATE_IF_NO_LETTER > t.TERM_START
                            AND q.CHURN_DATE_IF_NO_LETTER <= DATEADD(day, d.VALUE, t.TERM_START)
                            AND q.CHURN_DATE_IF_NO_LETTER <= (SELECT END_DATE FROM W_PARAM), FALSE) AS LOST_IF_NO_LETTER
            FROM W_CONTRACT_TERM t
            JOIN W_CUSTOMER c ON c.CUST_N = t.CUST_N
            JOIN W_CHURN_RULE d ON d.RULE_CODE = 'RENEWAL_LOST_DAYS' AND d.LEVEL = c.CUST_TYPE
            JOIN W_CUST_LIFE l ON l.CUST_N = t.CUST_N
            LEFT JOIN (SELECT k.CUST_N, GREATEST(DATEADD(day, 20, c2.ACQ_DATE),
                                                 DATEADD(day, FLOOR(SYN_U(k.CUST_N, 'churnday') * 28), k.CHURN_MONTH_IF_NO_LETTER)) AS CHURN_DATE_IF_NO_LETTER
                       FROM W_CHURN_KEY k JOIN W_CUSTOMER c2 ON c2.CUST_N = k.CUST_N) q ON q.CUST_N = t.CUST_N
            WHERE t.TERM_K >= 1 AND t.STATUS IN ('CONCLUIDO', 'CESSADO', 'EM_CURSO'))) z,
     (SELECT COUNT_IF(r.VALUE IS NULL OR ABS(s.SHARE - r.VALUE) > GREATEST(0.01, 3.5 * SQRT(r.VALUE * (1 - r.VALUE) / s.N))) AS OFF_TYPES,
             LISTAGG(s.CUST_TYPE || ' ' || ROUND(100 * s.SHARE, 1) || '%', ', ') WITHIN GROUP (ORDER BY s.CUST_TYPE) AS BY_TYPE
      FROM (SELECT c.CUST_TYPE, COUNT(*) AS N, AVG(IFF(t.IS_IN_TERM, 1, 0)) AS SHARE
            FROM W_CONTRACT_TERM t JOIN W_CUSTOMER c ON c.CUST_N = t.CUST_N
            JOIN W_CUST_LIFE l ON l.CUST_N = t.CUST_N
            LEFT JOIN W_CHURN_RULE d ON d.RULE_CODE = 'RENEWAL_LOST_DAYS' AND d.LEVEL = c.CUST_TYPE
            WHERE t.TERM_K >= 1 AND t.STATUS IN ('CONCLUIDO', 'CESSADO', 'EM_CURSO')
              -- a customer who left for a rival within RENEWAL_LOST_DAYS of the term end did not stay
              AND NOT COALESCE(l.CHURN_REASON IN ('Mudança de operador', 'Aumento de preço', 'Qualidade de serviço')
                               AND l.CHURN_DATE > t.TERM_START AND l.CHURN_DATE <= DATEADD(day, d.VALUE, t.TERM_START), FALSE)
            GROUP BY 1) s
      LEFT JOIN W_CHURN_RULE r ON r.RULE_CODE = 'RENEWAL_SHARE' AND r.LEVEL = s.CUST_TYPE) g;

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
