-- =============================================================================
-- SnowTelco world model, part 9b: sales. The leads, deals and quotes behind the orders
-- that already exist (they explain them; no order, customer or porting volume changes),
-- the prospects that never became customers, SnowTelco's account managers, and the
-- competitors with their offers over time.
--   B2C: every new postpaid customer's first order follows a lead (shop visit, online
--     form, telesales call, agent, door-to-door visit); for each sale ~1-1.5 leads are
--     lost (prospect persons and companies). Campaign responses are upsell leads.
--   B2B: account-managed deals for SOHO/SME (channel 5), corporate and public customers,
--     with versioned quotes; new business is won at about 40% (SOHO/SME) and 25%
--     (corporate, public) - SnowTelco as a challenger (est.; global vendor benchmarks
--     18-30%, no Portuguese figures). Lost deals go to MEO, NOS or Vodafone by their
--     non-residential shares (DIGI does not sell to businesses). Public bodies buy
--     through the public procurement procedure their contract value requires.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- -----------------------------------------------------------------------------
-- Account managers. Key accounts (every corporate and public customer) and SME books
-- (SOHO/SME customers who buy through channel 5), by NUTS II region: one manager per
-- ~25 key accounts or ~1,500 SME accounts, staying ~4 years (est.). A customer stays in
-- its manager's seat; when a manager leaves, the successor takes over the next day.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_ACCOUNT_BOOK AS
SELECT c.CUST_N, c.CUST_TYPE, m.NUTS2 AS REGION,
       IFF(c.CUST_TYPE IN ('CORP', 'PUB'), 'GRANDES_CONTAS', 'PME')::VARCHAR AS BOOK
FROM W_CUSTOMER c JOIN W_MUNI m ON m.DICOFRE = c.DICOFRE
WHERE c.CUST_TYPE IN ('CORP', 'PUB')
   OR (c.CUST_TYPE IN ('SOHO', 'SME') AND c.CUST_N IN (SELECT CUST_N FROM W_ORDER WHERE SALES_CHANNEL = 5));

CREATE OR REPLACE TABLE W_ACCOUNT_SEAT AS
SELECT BOOK, REGION, GREATEST(1, ROUND(COUNT(*) / IFF(BOOK = 'GRANDES_CONTAS', 25, 1500)))::INT AS N_SEATS
FROM W_ACCOUNT_BOOK GROUP BY 1, 2;

CREATE OR REPLACE TABLE W_ACCOUNT_MANAGER AS
WITH seats AS (
  SELECT s.BOOK, s.REGION, k.INDEX + 1 AS SEAT, HASH(s.BOOK, s.REGION, k.INDEX) AS SK
  FROM W_ACCOUNT_SEAT s, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, s.N_SEATS))) k
), gen AS (
  SELECT s.*, g.INDEX AS GEN,
         GREATEST(180, ROUND(-LN(1 - SYN_U2(s.SK, g.INDEX, 'amten')) * 1460))::INT AS TENURE,
         DATEADD(day, -250 - FLOOR(SYN_U(s.SK, 'am0') * 1460)::INT, (SELECT START_DATE FROM W_PARAM)) AS START0
  FROM seats s, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, 20))) g
), c AS (
  SELECT g.*, SUM(g.TENURE) OVER (PARTITION BY g.BOOK, g.REGION, g.SEAT ORDER BY g.GEN ROWS UNBOUNDED PRECEDING) - g.TENURE AS OFFS FROM gen g
), a AS (
  SELECT c.BOOK, c.REGION, c.SEAT, c.GEN, c.SK, DATEADD(day, c.OFFS, c.START0) AS START_DATE,
         DATEADD(day, c.OFFS + c.TENURE - 1, c.START0) AS END_RAW
  FROM c
  WHERE DATEADD(day, c.OFFS, c.START0) <= (SELECT END_DATE FROM W_PARAM)
    AND DATEADD(day, c.OFFS + c.TENURE - 1, c.START0) >= DATEADD(day, -250, (SELECT START_DATE FROM W_PARAM))
)
SELECT ROW_NUMBER() OVER (ORDER BY a.BOOK, a.REGION, a.SEAT, a.GEN) AS AM_N, a.BOOK, a.REGION, a.SEAT, a.GEN, a.START_DATE,
       IFF(a.END_RAW >= (SELECT END_DATE FROM W_PARAM), NULL, a.END_RAW) AS END_DATE,
       IFF(SYN_U2(a.SK, a.GEN, 'amgen') < 0.52, 'F', 'M')::VARCHAR AS GENDER,
       DATEADD(day, -FLOOR((26 + 30 * SYN_U2(a.SK, a.GEN, 'amage')) * 365.25)::INT, a.START_DATE) AS BIRTH_DATE
FROM a;

-- Names from the national frequency lists (birth decade clamped to the lists' range).
CREATE OR REPLACE TABLE W_ACCOUNT_MANAGER_NAME AS
WITH d AS (SELECT MIN(BIRTH_DECADE) AS LO, MAX(BIRTH_DECADE) AS HI FROM REF_FIRST_NAME),
t AS (SELECT w.*, LEAST(d.HI, GREATEST(d.LO, FLOOR(YEAR(w.BIRTH_DATE) / 10) * 10)) AS DEC_KEY, 830000000 + w.AM_N AS NAME_KEY
      FROM W_ACCOUNT_MANAGER w, d)
SELECT t.AM_N, g1.ITEM AS GIVEN1, s1.ITEM AS FAMILY_MOTHER, s2.ITEM AS FAMILY_FATHER
FROM t
JOIN W_PICK g1 ON g1.LIST = 'FN_' || t.GENDER || '_' || t.DEC_KEY AND g1.B = SYN_B(t.NAME_KEY, 'given1')
JOIN W_PICK s1 ON s1.LIST = 'SURNAME' AND s1.B = SYN_B(t.NAME_KEY, 'mother')
JOIN W_PICK s2 ON s2.LIST = 'SURNAME' AND s2.B = SYN_B(t.NAME_KEY, 'father');

-- The seat that looks after each account-managed customer.
CREATE OR REPLACE TABLE W_CUST_SEAT AS
SELECT b.CUST_N, b.BOOK, b.REGION, 1 + FLOOR(SYN_U(b.CUST_N, 'amseat') * s.N_SEATS)::INT AS SEAT
FROM W_ACCOUNT_BOOK b JOIN W_ACCOUNT_SEAT s ON s.BOOK = b.BOOK AND s.REGION = b.REGION;

-- -----------------------------------------------------------------------------
-- Each new customer's first order (the one that made them a customer).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_FIRST_ORDER AS
SELECT o.CUST_N, o.ORDER_N, o.OFFER_CODE, o.SALES_CHANNEL, o.ORDER_DATE
FROM W_ORDER o JOIN W_CUSTOMER c ON c.CUST_N = o.CUST_N
WHERE o.ORDER_TYPE = 'ADESAO' AND c.ACQ_DATE >= (SELECT START_DATE FROM W_PARAM)
QUALIFY ROW_NUMBER() OVER (PARTITION BY o.CUST_N ORDER BY o.ORDER_DATE, o.ORDER_N) = 1;

-- -----------------------------------------------------------------------------
-- B2B deals (opportunities). Kinds:
--   NOVO_CLIENTE won: every corporate and public customer gained in the window, and the
--     SOHO/SME customers whose first order came through their account manager; the deal
--     covers the lines ordered through channel 5 in the first 200 days.
--   NOVO_CLIENTE lost: 2-4 per won corporate or public deal (3 on average) and 1-2 per
--     won SOHO/SME deal (1.5): win rates 25% and 40% (est.), with prospects of the same
--     region and similar size.
--   RENOVACAO: corporate and public contracts at each renewal of their minimum term in the
--     window (W_CONTRACT_TERM); lost when the customer leaves within 6 months (to its port-out
--     operator).
--   RETENCAO: lost deals for corporate and public customers that left at another time.
--   EXPANSAO: more lines for an existing corporate or public customer (grouped by quarter).
-- Sales cycles (est.): SOHO/SME 1-8 weeks; corporate 1-6 months; public bodies by the
-- procedure (direct award 2-6 weeks, prior consultation 1-2 months, public tender 2-5 months).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_DEAL_ORDER AS
SELECT f.CUST_N, o.ORDER_N, o.OFFER_CODE, o.ORDER_DATE
FROM W_FIRST_ORDER f
JOIN W_CUSTOMER c ON c.CUST_N = f.CUST_N
JOIN W_ORDER o ON o.CUST_N = f.CUST_N AND o.ORDER_TYPE = 'ADESAO' AND o.SALES_CHANNEL = 5
              AND o.ORDER_DATE BETWEEN f.ORDER_DATE AND DATEADD(day, 200, f.ORDER_DATE)
WHERE c.CUST_TYPE IN ('CORP', 'PUB') OR (c.CUST_TYPE IN ('SOHO', 'SME') AND f.SALES_CHANNEL = 5);

-- The operator a new business customer brought most of its numbers from (its incumbent).
CREATE OR REPLACE TABLE W_DEAL_INCUMBENT AS
SELECT p.CUST_N, p.OTHER_OPERATOR AS INCUMBENT
FROM W_PORT p JOIN W_FIRST_ORDER f ON f.CUST_N = p.CUST_N
WHERE p.DIRECTION = 'IN' AND p.OTHER_OPERATOR IN ('MEO', 'NOS', 'Vodafone')
  AND p.PORT_DATE BETWEEN f.ORDER_DATE AND DATEADD(day, 200, f.ORDER_DATE)
GROUP BY 1, 2
QUALIFY ROW_NUMBER() OVER (PARTITION BY p.CUST_N ORDER BY COUNT(*) DESC, p.OTHER_OPERATOR) = 1;

-- Public bodies that are not (and never were) customers: the municipalities without any
-- public-sector customer, each with its câmara, school groups and municipal services.
CREATE OR REPLACE TABLE W_PUB_PROSPECT_BODY AS
SELECT ROW_NUMBER() OVER (ORDER BY mn.DICOFRE, k.K) AS BODY_N, mn.DICOFRE, k.K,
       CASE WHEN k.K = 1 THEN 'Câmara Municipal ' WHEN k.K = 2 THEN 'Agrupamento de Escolas '
            WHEN k.K = 3 THEN 'Serviços Municipalizados ' ELSE 'Agrupamento de Escolas n.º ' || (k.K - 2) || ' ' END
         || mn.ART || ' ' || mn.MUNICIPALITY || COALESCE(' (' || mn.REGION_TAG || ')', '') AS LEGAL_NAME,
       CASE WHEN k.K = 1 THEN 0.40 WHEN k.K = 2 THEN 0.30 ELSE 0.15 END AS W
FROM W_MUNI_NAME mn
CROSS JOIN (SELECT column1 AS K FROM VALUES (1), (2), (3), (4)) k
WHERE mn.DICOFRE NOT IN (SELECT DICOFRE FROM W_CUSTOMER WHERE CUST_TYPE = 'PUB');

CREATE OR REPLACE TABLE W_OPP_RAW AS
WITH won AS (
  SELECT f.CUST_N, c.CUST_TYPE, c.DICOFRE, f.ORDER_DATE AS FIRST_DATE, i.INCUMBENT
  FROM W_FIRST_ORDER f JOIN W_CUSTOMER c ON c.CUST_N = f.CUST_N
  LEFT JOIN W_DEAL_INCUMBENT i ON i.CUST_N = f.CUST_N
  WHERE f.CUST_N IN (SELECT CUST_N FROM W_DEAL_ORDER)
), lost AS (
  SELECT w.CUST_N AS SIB_CUST_N, w.CUST_TYPE, w.DICOFRE, w.FIRST_DATE, k.INDEX AS J
  FROM won w,
       TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, FLOOR(IFF(w.CUST_TYPE IN ('CORP', 'PUB'), 2.5 + 2 * SYN_U(w.CUST_N, 'nlostopp'),
                                                       1.5 + SYN_U(w.CUST_N, 'nlostopp')))::INT))) k
), churn AS (
  SELECT c.CUST_N, c.CUST_TYPE, c.DICOFRE, c.ACQ_DATE, cl.CHURN_DATE
  FROM W_CUSTOMER c JOIN W_CUST_LIFE cl ON cl.CUST_N = c.CUST_N
  WHERE c.CUST_TYPE IN ('CORP', 'PUB') AND cl.CHURN_REASON IN ('Mudança de operador', 'Aumento de preço', 'Qualidade de serviço')
    AND cl.CHURN_DATE BETWEEN (SELECT START_DATE FROM W_PARAM) AND (SELECT END_DATE FROM W_PARAM)
), anniv AS (
  -- Each renewal of the main contract's minimum term in the window (W_CONTRACT_TERM, block 1 on)
  -- while the customer is still with us.
  SELECT c.CUST_N, c.CUST_TYPE, c.DICOFRE, t.TERM_START AS ANNIV, cl.CHURN_DATE
  FROM W_CUSTOMER c
  JOIN W_CUST_LIFE cl ON cl.CUST_N = c.CUST_N
  JOIN W_CONTRACT_TERM t ON t.CUST_N = c.CUST_N AND t.TERM_K >= 1
  WHERE c.CUST_TYPE IN ('CORP', 'PUB')
    AND t.TERM_START BETWEEN (SELECT START_DATE FROM W_PARAM) AND (SELECT END_DATE FROM W_PARAM)
    AND t.TERM_START < COALESCE(cl.CHURN_DATE, '9999-12-31')
), renew AS (
  -- A contract that ends within 6 months of its anniversary was lost at that renewal.
  SELECT a.*, ch.CUST_N IS NOT NULL AND a.CHURN_DATE <= DATEADD(day, 180, a.ANNIV) AS IS_LOST
  FROM anniv a LEFT JOIN churn ch ON ch.CUST_N = a.CUST_N
), retain AS (
  SELECT ch.* FROM churn ch
  LEFT JOIN (SELECT DISTINCT CUST_N FROM renew WHERE IS_LOST) r ON r.CUST_N = ch.CUST_N
  WHERE r.CUST_N IS NULL
), exp AS (
  SELECT o.CUST_N, c.CUST_TYPE, c.DICOFRE, DATE_TRUNC(quarter, o.ORDER_DATE) AS Q, MIN(o.ORDER_DATE) AS FIRST_DATE
  FROM W_ORDER o JOIN W_CUSTOMER c ON c.CUST_N = o.CUST_N
  LEFT JOIN W_DEAL_ORDER d ON d.ORDER_N = o.ORDER_N
  WHERE c.CUST_TYPE IN ('CORP', 'PUB') AND o.ORDER_TYPE = 'ADESAO' AND o.SALES_CHANNEL = 5 AND d.ORDER_N IS NULL
  GROUP BY 1, 2, 3, 4
)
SELECT 'NOVO_CLIENTE'::VARCHAR AS KIND, 'GANHA'::VARCHAR AS OUTCOME, w.CUST_N, NULL::NUMBER AS SIB_CUST_N, w.CUST_TYPE, w.DICOFRE,
       w.FIRST_DATE AS ANCHOR, w.INCUMBENT::VARCHAR AS COMPETITOR, HASH(w.CUST_N, 'won') AS K
FROM won w
UNION ALL
SELECT 'NOVO_CLIENTE', 'PERDIDA', NULL, l.SIB_CUST_N, l.CUST_TYPE, l.DICOFRE,
       DATEADD(day, ROUND(120 * (SYN_U2(l.SIB_CUST_N, l.J, 'lostdt') - 0.5))::INT, l.FIRST_DATE), NULL, HASH(l.SIB_CUST_N, l.J, 'lost')
FROM lost l
UNION ALL
SELECT 'RENOVACAO', IFF(r.IS_LOST, 'PERDIDA', 'GANHA'), r.CUST_N, NULL, r.CUST_TYPE, r.DICOFRE, r.ANNIV, NULL, HASH(r.CUST_N, r.ANNIV, 'renov')
FROM renew r
UNION ALL
SELECT 'RETENCAO', 'PERDIDA', t.CUST_N, NULL, t.CUST_TYPE, t.DICOFRE, DATEADD(day, -30, t.CHURN_DATE), NULL, HASH(t.CUST_N, 'retain')
FROM retain t
UNION ALL
SELECT 'EXPANSAO', 'GANHA', e.CUST_N, NULL, e.CUST_TYPE, e.DICOFRE, e.FIRST_DATE, NULL, HASH(e.CUST_N, e.Q, 'expand')
FROM exp e;

-- Deal lines. Won new business: the lines ordered; lost: the sibling's lines resized
-- (x0.5-1.5); renewals and retention: the subscriptions live 90 days before the deal's
-- date; expansions: the quarter's orders.
CREATE OR REPLACE TABLE W_OPP_LINE_RAW AS
SELECT r.K, d.OFFER_CODE, COUNT(*) AS LINES
FROM W_OPP_RAW r JOIN W_DEAL_ORDER d ON d.CUST_N = r.CUST_N
WHERE r.KIND = 'NOVO_CLIENTE' AND r.OUTCOME = 'GANHA' GROUP BY 1, 2
UNION ALL
SELECT r.K, d.OFFER_CODE, GREATEST(1, ROUND(COUNT(*) * (0.5 + SYN_U(r.K, 'lsize'))))::INT
FROM W_OPP_RAW r JOIN W_DEAL_ORDER d ON d.CUST_N = r.SIB_CUST_N
WHERE r.KIND = 'NOVO_CLIENTE' AND r.OUTCOME = 'PERDIDA' GROUP BY r.K, d.OFFER_CODE
UNION ALL
SELECT r.K, s.OFFER_CODE, COUNT(*)
FROM W_OPP_RAW r JOIN W_SUBSCRIPTION s ON s.CUST_N = r.CUST_N AND s.LINE_K < 9000
     AND s.START_DATE <= DATEADD(day, -90, r.ANCHOR) AND COALESCE(s.END_DATE, '9999-12-31') > DATEADD(day, -90, r.ANCHOR)
WHERE r.KIND IN ('RENOVACAO', 'RETENCAO') GROUP BY 1, 2
UNION ALL
SELECT r.K, o.OFFER_CODE, COUNT(*)
FROM W_OPP_RAW r JOIN W_ORDER o ON o.CUST_N = r.CUST_N AND o.ORDER_TYPE = 'ADESAO' AND o.SALES_CHANNEL = 5
     AND DATE_TRUNC(quarter, o.ORDER_DATE) = DATE_TRUNC(quarter, r.ANCHOR)
LEFT JOIN W_DEAL_ORDER d ON d.ORDER_N = o.ORDER_N
WHERE r.KIND = 'EXPANSAO' AND d.ORDER_N IS NULL GROUP BY 1, 2;

-- The deals, with value, term, procurement procedure, dates and outcome. Values are the
-- monthly recurring amount at list price, VAT excluded (SID: the frequency of revenue).
-- Public bodies buy by the contract value: direct award below the CCP threshold, prior
-- consultation below the next one, public tender above (REF_SALES_RULE; DL 177/2026 raised
-- both thresholds for procedures started from 1 Oct 2026, from 20k / 75k to 75k / 130k).
-- Terms (est.): SOHO/SME 24 months; corporate 24 or 36; public 12, 24 or 36 (CCP art.
-- 48.º: longer than 3 years must be justified).
CREATE OR REPLACE TABLE W_OPPORTUNITY AS
WITH thr AS (
  SELECT MAX(IFF(RULE_CODE = 'CCP_DIRECT_AWARD_MAX_EUR_PRE_2026_10', VALUE, NULL)) AS AD_OLD,
         MAX(IFF(RULE_CODE = 'CCP_PRIOR_CONSULTATION_MAX_EUR_PRE_2026_10', VALUE, NULL)) AS CP_OLD,
         MAX(IFF(RULE_CODE = 'CCP_DIRECT_AWARD_MAX_EUR', VALUE, NULL)) AS AD_NEW,
         MAX(IFF(RULE_CODE = 'CCP_PRIOR_CONSULTATION_MAX_EUR', VALUE, NULL)) AS CP_NEW,
         '2026-10-01'::DATE AS NEW_FROM
  FROM REF_SALES_RULE
), v AS (
  SELECT r.K, SUM(l.LINES) AS LINES, SUM(l.LINES * p.MONTHLY_NET_EUR) AS MRR, COUNT(*) AS N_ITEMS
  FROM W_OPP_RAW r JOIN W_OPP_LINE_RAW l ON l.K = r.K
  JOIN CAT_PRICE p ON p.OFFER_CODE = l.OFFER_CODE AND r.ANCHOR BETWEEN p.VALID_FROM AND COALESCE(p.VALID_TO, '9999-12-31')
  GROUP BY 1
), t AS (
  SELECT r.*, v.LINES, v.MRR, v.N_ITEMS, m.NUTS2 AS REGION,
         CASE WHEN r.CUST_TYPE IN ('SOHO', 'SME') THEN 24
              WHEN r.CUST_TYPE = 'CORP' THEN IFF(SYN_U(r.K, 'term') < 0.5, 24, 36)
              WHEN SYN_U(r.K, 'term') < 0.35 THEN 12 WHEN SYN_U(r.K, 'term') < 0.70 THEN 24 ELSE 36 END AS CONTRACT_MONTHS
  FROM W_OPP_RAW r JOIN v ON v.K = r.K JOIN W_MUNI m ON m.DICOFRE = r.DICOFRE
), p AS (
  -- A body may always use a more open procedure than its contract value requires (est.):
  -- most direct awards go to the one operator invited, so SnowTelco wins most of those it
  -- bids for; the deals it loses mostly had several operators consulted or competing.
  -- Drawn under both regimes: the same draws give a procedure that is never more open
  -- under the higher DL 177/2026 thresholds (so never a longer cycle).
  SELECT t.*, ROUND(t.MRR * t.CONTRACT_MONTHS, 2) AS CONTRACT_VALUE, g.REGIME, g.NEW_FROM,
         CASE WHEN t.CUST_TYPE <> 'PUB' OR t.KIND = 'EXPANSAO' THEN NULL
              WHEN t.MRR * t.CONTRACT_MONTHS >= g.CP_MAX THEN 'CONCURSO_PUBLICO'
              WHEN t.MRR * t.CONTRACT_MONTHS >= g.AD_MAX THEN IFF(SYN_U(t.K, 'proc') < 0.40, 'CONSULTA_PREVIA', 'CONCURSO_PUBLICO')
              WHEN t.OUTCOME = 'GANHA' THEN CASE WHEN SYN_U(t.K, 'proc') < 0.88 THEN 'AJUSTE_DIRETO'
                                                 WHEN SYN_U(t.K, 'proc') < 0.95 THEN 'CONSULTA_PREVIA' ELSE 'CONCURSO_PUBLICO' END
              ELSE CASE WHEN SYN_U(t.K, 'proc') < 0.25 THEN 'AJUSTE_DIRETO'
                        WHEN SYN_U(t.K, 'proc') < 0.75 THEN 'CONSULTA_PREVIA' ELSE 'CONCURSO_PUBLICO' END END::VARCHAR AS PROCEDURE
  FROM t CROSS JOIN (SELECT 'ANTERIOR' AS REGIME, AD_OLD AS AD_MAX, CP_OLD AS CP_MAX, NEW_FROM FROM thr
                     UNION ALL SELECT 'DL_177_2026', AD_NEW, CP_NEW, NEW_FROM FROM thr) g
), d AS (
  SELECT p.*,
         -- Days from opening to the decision.
         GREATEST(5, ROUND(CASE
           WHEN p.KIND = 'EXPANSAO' THEN 10 + 30 * SYN_U(p.K, 'cyc')
           WHEN p.PROCEDURE = 'AJUSTE_DIRETO' THEN 14 + 28 * SYN_U(p.K, 'cyc')
           WHEN p.PROCEDURE = 'CONSULTA_PREVIA' THEN 30 + 35 * SYN_U(p.K, 'cyc')
           WHEN p.PROCEDURE = 'CONCURSO_PUBLICO' THEN 60 + 90 * SYN_U(p.K, 'cyc')
           WHEN p.CUST_TYPE = 'CORP' THEN LEAST(180, 30 + EXP(3.6 + 0.6 * SYN_N(p.K, 'cyc')))
           WHEN p.KIND IN ('RENOVACAO', 'RETENCAO') THEN 45 + 75 * SYN_U(p.K, 'cyc')
           ELSE LEAST(56, 7 + EXP(2.6 + 0.6 * SYN_N(p.K, 'cyc'))) END))::INT AS CYCLE_DAYS,
         -- The contract is signed 0-5 days before the first order; a renewal is decided in the
         -- month before the anniversary; a customer that leaves decides some weeks before.
         CASE WHEN p.OUTCOME = 'GANHA' AND p.KIND IN ('NOVO_CLIENTE', 'EXPANSAO') THEN DATEADD(day, -FLOOR(6 * SYN_U(p.K, 'sign'))::INT, p.ANCHOR)
              WHEN p.KIND IN ('RENOVACAO', 'RETENCAO') THEN DATEADD(day, -FLOOR(30 * SYN_U(p.K, 'sign'))::INT, p.ANCHOR)
              ELSE p.ANCHOR END AS DECISION_DRAW
  FROM p
), o AS (
  SELECT d.*, COALESCE(k.PREV_OFFICE_DAY, d.DECISION_DRAW) AS CLOSE_DRAW
  FROM d LEFT JOIN W_CAL k ON k.D = d.DECISION_DRAW
), o2 AS (
  SELECT o.*, COALESCE(ko.PREV_OFFICE_DAY, DATEADD(day, -o.CYCLE_DAYS, o.CLOSE_DRAW)) AS OPEN_DATE
  FROM o LEFT JOIN W_CAL ko ON ko.D = DATEADD(day, -o.CYCLE_DAYS, o.CLOSE_DRAW)
), o3 AS (
  -- The regime in force when the procedure started: DL 177/2026 for procedures started from
  -- 1 Oct 2026 (its art. 7.º n.º 2 keeps the old thresholds for earlier ones).
  SELECT o2.* FROM o2
  QUALIFY o2.REGIME = IFF(MAX(IFF(o2.REGIME = 'ANTERIOR', o2.OPEN_DATE, NULL)) OVER (PARTITION BY o2.K) >= o2.NEW_FROM,
                          'DL_177_2026', 'ANTERIOR')
)
SELECT ROW_NUMBER() OVER (ORDER BY o3.OPEN_DATE, o3.KIND, o3.K) AS OPP_N, o3.KIND,
       -- A deal decided after the end of the data is still being negotiated.
       IFF(o3.CLOSE_DRAW > (SELECT END_DATE FROM W_PARAM), 'EM_CURSO', o3.OUTCOME)::VARCHAR AS OUTCOME,
       o3.CUST_N, o3.SIB_CUST_N, o3.CUST_TYPE, o3.DICOFRE, o3.REGION, IFF(o3.CUST_TYPE IN ('CORP', 'PUB'), 'GRANDES_CONTAS', 'PME')::VARCHAR AS BOOK,
       o3.OPEN_DATE, IFF(o3.CLOSE_DRAW > (SELECT END_DATE FROM W_PARAM), NULL, o3.CLOSE_DRAW) AS CLOSE_DATE, o3.ANCHOR,
       o3.CONTRACT_MONTHS, o3.LINES, o3.N_ITEMS, ROUND(o3.MRR, 2) AS MRR, o3.CONTRACT_VALUE, o3.PROCEDURE,
       IFF(o3.PROCEDURE IS NULL, NULL, o3.REGIME)::VARCHAR AS PROCUREMENT_REGIME,
       o3.COMPETITOR, NULL::VARCHAR AS LOST_REASON, NULL::NUMBER AS AM_N, NULL::NUMBER AS LEAD_N,
       NULL::NUMBER AS PROSPECT_N, NULL::VARCHAR AS PARTY_KIND, NULL::NUMBER AS PARTY_N, o3.K
FROM o3
-- Deals that would only open after the end of the data do not exist yet.
WHERE o3.OPEN_DATE <= (SELECT END_DATE FROM W_PARAM);

-- Who won the deals SnowTelco lost: a customer that left goes to the operator its
-- numbers ported to; otherwise MEO, NOS or Vodafone by their non-residential shares
-- (54.1 / 25.7 / 16.6, ANACOM 4T2025). A won customer's incumbent is the operator it
-- brought most of its numbers from (else drawn the same way). Lost reasons: est. shares.
CREATE OR REPLACE TABLE W_OPP_COMPETITOR AS
SELECT o.OPP_N,
       COALESCE(IFF(o.KIND IN ('RENOVACAO', 'RETENCAO'), po.OP, NULL),
                IFF(o.KIND = 'NOVO_CLIENTE' AND o.CUST_N IS NOT NULL, o.COMPETITOR, NULL),
                CASE WHEN SYN_U(o.K, 'winner') < 54.1 / 96.4 THEN 'MEO' WHEN SYN_U(o.K, 'winner') < 79.8 / 96.4 THEN 'NOS' ELSE 'Vodafone' END)::VARCHAR AS OP
FROM W_OPPORTUNITY o
LEFT JOIN (SELECT CUST_N, OTHER_OPERATOR AS OP FROM W_PORT WHERE DIRECTION = 'OUT' GROUP BY 1, 2
           QUALIFY ROW_NUMBER() OVER (PARTITION BY CUST_N ORDER BY COUNT(*) DESC, OTHER_OPERATOR) = 1) po ON po.CUST_N = o.CUST_N
WHERE o.KIND = 'NOVO_CLIENTE' OR (o.KIND IN ('RENOVACAO', 'RETENCAO') AND o.OUTCOME = 'PERDIDA');
UPDATE W_OPPORTUNITY o SET COMPETITOR = c.OP FROM W_OPP_COMPETITOR c WHERE c.OPP_N = o.OPP_N;
UPDATE W_OPPORTUNITY SET COMPETITOR = NULL WHERE KIND = 'EXPANSAO' OR (KIND = 'RENOVACAO' AND OUTCOME <> 'PERDIDA');

UPDATE W_OPPORTUNITY SET LOST_REASON = CASE
    WHEN KIND IN ('RENOVACAO', 'RETENCAO') THEN IFF(SYN_U(K, 'why') < 0.6, 'Preço', 'Condições da proposta concorrente')
    WHEN SYN_U(K, 'why') < 0.45 THEN 'Preço' WHEN SYN_U(K, 'why') < 0.75 THEN 'Manteve o operador atual'
    WHEN SYN_U(K, 'why') < 0.90 THEN 'Condições técnicas' ELSE 'Prazo de instalação' END
WHERE OUTCOME = 'PERDIDA';

-- The account manager in charge on the day the deal opened (customers keep their seat;
-- a prospect goes to a seat of its region's book).
CREATE OR REPLACE TABLE W_OPP_AM AS
SELECT x.OPP_N, a.AM_N
FROM W_OPPORTUNITY x
LEFT JOIN W_CUST_SEAT cs ON cs.CUST_N = COALESCE(x.CUST_N, -1)
JOIN W_ACCOUNT_SEAT s ON s.BOOK = x.BOOK AND s.REGION = x.REGION
JOIN W_ACCOUNT_MANAGER a ON a.BOOK = x.BOOK AND a.REGION = x.REGION
     AND a.SEAT = COALESCE(cs.SEAT, 1 + FLOOR(SYN_U(x.K, 'pseat') * s.N_SEATS)::INT)
     AND x.OPEN_DATE BETWEEN a.START_DATE AND COALESCE(a.END_DATE, '9999-12-31');
UPDATE W_OPPORTUNITY o SET AM_N = a.AM_N FROM W_OPP_AM a WHERE a.OPP_N = o.OPP_N;

CREATE OR REPLACE TABLE W_OPP_ITEM AS
SELECT o.OPP_N, ROW_NUMBER() OVER (PARTITION BY o.OPP_N ORDER BY l.OFFER_CODE) AS ITEM_K, l.OFFER_CODE, l.LINES,
       p.MONTHLY_NET_EUR AS UNIT_PRICE, ROUND(l.LINES * p.MONTHLY_NET_EUR, 2) AS MRR
FROM W_OPPORTUNITY o
JOIN W_OPP_LINE_RAW l ON l.K = o.K
JOIN CAT_PRICE p ON p.OFFER_CODE = l.OFFER_CODE AND o.ANCHOR BETWEEN p.VALID_FROM AND COALESCE(p.VALID_TO, '9999-12-31');

-- -----------------------------------------------------------------------------
-- Leads (the S of SPANCO). Every new postpaid customer's first order follows one, except
-- deals an account manager opened. Lead before the order (est.): shop same day (55%) or
-- 1-14 days; online form or simulator median ~3 days; telesales 0-7; agent 0-5; door to
-- door the same visit (80%) or 1-3 days. Lost leads per sale (est. conversion of leads
-- that left their details): shop 50% (1.0 lost per sale), online 38% (1.63), telesales
-- 42% (1.38), agent 50% (1.0), door to door 40% (1.5), SOHO/SME in shops 50% (1.0).
-- Campaign responses are upsell leads, converted by an order within 45 days. 60% of
-- SOHO/SME account-managed deals start as an inbound request (est.).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_LEAD AS
WITH sale AS (
  SELECT f.CUST_N, f.ORDER_N, f.OFFER_CODE, f.SALES_CHANNEL AS CHANNEL, f.ORDER_DATE, c.CUST_TYPE, c.DICOFRE,
         DATEADD(day, -CASE f.SALES_CHANNEL
             WHEN 1 THEN IFF(SYN_U(f.CUST_N, 'ldlag') < 0.55, 0, 1 + FLOOR(14 * SYN_U(f.CUST_N, 'ldlag2')))
             WHEN 2 THEN LEAST(45, FLOOR(EXP(1.1 + 0.9 * SYN_N(f.CUST_N, 'ldlag'))))
             WHEN 3 THEN FLOOR(8 * SYN_U(f.CUST_N, 'ldlag'))
             WHEN 4 THEN FLOOR(6 * SYN_U(f.CUST_N, 'ldlag'))
             ELSE IFF(SYN_U(f.CUST_N, 'ldlag') < 0.8, 0, 1 + FLOOR(3 * SYN_U(f.CUST_N, 'ldlag2'))) END::INT, f.ORDER_DATE) AS LEAD_DATE
  FROM W_FIRST_ORDER f JOIN W_CUSTOMER c ON c.CUST_N = f.CUST_N
  WHERE c.CUST_TYPE IN ('RES_BUNDLE', 'RES_MOBILE', 'SOHO', 'SME') AND f.SALES_CHANNEL <> 5
), lost AS (
  SELECT s.*, k.INDEX AS J
  FROM sale s,
       TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, FLOOR(
         IFF(s.CUST_TYPE IN ('SOHO', 'SME'), 1.0, CASE s.CHANNEL WHEN 1 THEN 1.0 WHEN 2 THEN 1.63 WHEN 3 THEN 1.38 WHEN 4 THEN 1.0 ELSE 1.5 END)
         + SYN_U(s.CUST_N, 'nlost'))::INT))) k
), camp AS (
  SELECT t.CAMPAIGN_N, t.CUST_N, t.CHANNEL AS CONTACT_CHANNEL, cp.OFFER_CODE, c.CUST_TYPE, c.DICOFRE,
         DATEADD(day, FLOOR(3 * SYN_U2(t.CAMPAIGN_N, t.CUST_N, 'resp'))::INT, t.CONTACT_DATE) AS LEAD_DATE
  FROM W_CAMPAIGN_TARGET t JOIN W_CAMPAIGN cp ON cp.CAMPAIGN_N = t.CAMPAIGN_N JOIN W_CUSTOMER c ON c.CUST_N = t.CUST_N
  WHERE t.RESPONDED
), camp_conv AS (
  -- The first order within 45 days of the response, outside the account-managed channel
  -- (an order counts for one lead only).
  SELECT cm.CAMPAIGN_N, cm.CUST_N, o.ORDER_N, o.ORDER_DATE
  FROM camp cm JOIN W_ORDER o ON o.CUST_N = cm.CUST_N AND o.ORDER_TYPE IN ('ADESAO', 'ALTERACAO', 'ADICAO') AND o.SALES_CHANNEL <> 5
       AND o.ORDER_DATE BETWEEN cm.LEAD_DATE AND DATEADD(day, 45, cm.LEAD_DATE)
  QUALIFY ROW_NUMBER() OVER (PARTITION BY cm.CAMPAIGN_N, cm.CUST_N ORDER BY o.ORDER_DATE, o.ORDER_N) = 1
      AND ROW_NUMBER() OVER (PARTITION BY o.ORDER_N ORDER BY cm.LEAD_DATE, cm.CAMPAIGN_N) = 1
), b2b AS (
  -- Inbound requests behind SOHO/SME account-managed deals (won and lost).
  SELECT o.OPP_N, o.OUTCOME, o.CUST_N, o.SIB_CUST_N, o.CUST_TYPE, o.DICOFRE, o.OPEN_DATE, o.CLOSE_DATE, o.K
  FROM W_OPPORTUNITY o
  WHERE o.KIND = 'NOVO_CLIENTE' AND o.CUST_TYPE IN ('SOHO', 'SME') AND SYN_U(o.K, 'inbound') < 0.60
), u AS (
  SELECT 'AQUISICAO'::VARCHAR AS KIND, 'CONVERTIDA'::VARCHAR AS OUTCOME, s.CUST_N, NULL::NUMBER AS SIB_CUST_N, s.CUST_TYPE, s.DICOFRE,
         CASE s.CHANNEL WHEN 1 THEN 'LOJA' WHEN 2 THEN 'ONLINE' WHEN 3 THEN 'TELEVENDAS' WHEN 4 THEN 'AGENTE' ELSE 'PORTA_A_PORTA' END::VARCHAR AS SOURCE,
         s.OFFER_CODE, s.LEAD_DATE, s.ORDER_DATE AS CLOSE_DATE, s.ORDER_N, NULL::NUMBER AS CAMPAIGN_N,
         NULL::NUMBER AS OPP_N, NULL::VARCHAR AS LOST_REASON, HASH(s.CUST_N, 'lead') AS K
  FROM sale s
  UNION ALL
  SELECT 'AQUISICAO', 'PERDIDA', NULL, l.CUST_N, l.CUST_TYPE, l.DICOFRE,
         CASE l.CHANNEL WHEN 1 THEN 'LOJA' WHEN 2 THEN 'ONLINE' WHEN 3 THEN 'TELEVENDAS' WHEN 4 THEN 'AGENTE' ELSE 'PORTA_A_PORTA' END,
         l.OFFER_CODE,
         LEAST((SELECT END_DATE FROM W_PARAM), GREATEST((SELECT START_DATE FROM W_PARAM),
               DATEADD(day, ROUND(30 * (SYN_U2(l.CUST_N, l.J, 'lldate') - 0.5))::INT, l.LEAD_DATE))),
         NULL, NULL, NULL, NULL, NULL, HASH(l.CUST_N, l.J, 'lostlead')
  FROM lost l
  UNION ALL
  -- A campaign response is a lead when it led to an order, or when the customer asked to
  -- be contacted about the offer (3.5% of the other responses, est.: about a quarter of
  -- campaign leads convert).
  SELECT 'CAMPANHA', IFF(cc.ORDER_N IS NOT NULL, 'CONVERTIDA', 'PERDIDA'), cm.CUST_N, NULL, cm.CUST_TYPE, cm.DICOFRE,
         'CAMPANHA_' || UPPER(REPLACE(SYN_ASCII(cm.CONTACT_CHANNEL), '-', '')), cm.OFFER_CODE, cm.LEAD_DATE, cc.ORDER_DATE, cc.ORDER_N,
         cm.CAMPAIGN_N, NULL, NULL, HASH(cm.CAMPAIGN_N, cm.CUST_N, 'camplead')
  FROM camp cm LEFT JOIN camp_conv cc ON cc.CAMPAIGN_N = cm.CAMPAIGN_N AND cc.CUST_N = cm.CUST_N
  WHERE cc.ORDER_N IS NOT NULL OR SYN_U2(cm.CAMPAIGN_N, cm.CUST_N, 'campqual') < 0.035
  UNION ALL
  SELECT 'EMPRESAS', CASE b.OUTCOME WHEN 'GANHA' THEN 'CONVERTIDA' WHEN 'PERDIDA' THEN 'PERDIDA' ELSE 'EM_CURSO' END, b.CUST_N, b.SIB_CUST_N,
         b.CUST_TYPE, b.DICOFRE, 'PEDIDO_EMPRESAS', NULL, DATEADD(day, -1 - FLOOR(10 * SYN_U(b.K, 'inblag'))::INT, b.OPEN_DATE),
         b.CLOSE_DATE, NULL, NULL, b.OPP_N, NULL, HASH(b.OPP_N, 'b2blead')
  FROM b2b b
)
SELECT ROW_NUMBER() OVER (ORDER BY u.LEAD_DATE, u.KIND, u.K) AS LEAD_N, u.*,
       NULL::NUMBER AS PROSPECT_N, NULL::VARCHAR AS PARTY_KIND, NULL::NUMBER AS PARTY_N
FROM u;

-- Lost leads close after the last follow-up, 1-6 weeks on (est.); later ones are open.
-- Reasons (est. shares): no answer 30%, price 25%, stayed with their operator 20%,
-- chose another operator 15%, no fibre at the address 10% (fixed offers; else price).
UPDATE W_LEAD l SET CLOSE_DATE = IFF(x.C > (SELECT END_DATE FROM W_PARAM), NULL, x.C),
                    OUTCOME = IFF(x.C > (SELECT END_DATE FROM W_PARAM), 'EM_CURSO', 'PERDIDA'),
                    LOST_REASON = IFF(x.C > (SELECT END_DATE FROM W_PARAM), NULL, CASE
                      WHEN SYN_U(l.K, 'lwhy') < 0.30 THEN 'Sem resposta aos contactos'
                      WHEN SYN_U(l.K, 'lwhy') < 0.55 THEN 'Preço'
                      WHEN SYN_U(l.K, 'lwhy') < 0.75 THEN 'Ficou no operador atual'
                      WHEN SYN_U(l.K, 'lwhy') < 0.90 THEN 'Escolheu outro operador'
                      WHEN x.HAS_FIBRE THEN 'Sem cobertura de fibra na morada' ELSE 'Preço' END)
FROM (SELECT l.K, DATEADD(day, 7 + FLOOR(36 * SYN_U(l.K, 'lclose'))::INT, l.LEAD_DATE) AS C, COALESCE(o.COMPONENTS LIKE '%FIBRE%', FALSE) AS HAS_FIBRE
      FROM W_LEAD l LEFT JOIN CAT_OFFER o ON o.OFFER_CODE = l.OFFER_CODE
      WHERE l.KIND = 'AQUISICAO' AND l.OUTCOME = 'PERDIDA') x
WHERE x.K = l.K;
UPDATE W_LEAD SET CLOSE_DATE = DATEADD(day, 45, LEAD_DATE), LOST_REASON = 'Sem compra após a resposta'
WHERE KIND = 'CAMPANHA' AND OUTCOME = 'PERDIDA';
UPDATE W_LEAD SET OUTCOME = 'EM_CURSO', CLOSE_DATE = NULL, LOST_REASON = NULL
WHERE KIND = 'CAMPANHA' AND OUTCOME = 'PERDIDA' AND CLOSE_DATE > (SELECT END_DATE FROM W_PARAM);
UPDATE W_LEAD l SET LOST_REASON = o.LOST_REASON FROM W_OPPORTUNITY o WHERE l.KIND = 'EMPRESAS' AND o.OPP_N = l.OPP_N;
UPDATE W_OPPORTUNITY o SET LEAD_N = l.LEAD_N FROM W_LEAD l WHERE l.KIND = 'EMPRESAS' AND l.OPP_N = o.OPP_N;

-- -----------------------------------------------------------------------------
-- Prospects that never became customers: a person for each lost residential or SOHO
-- lead or deal, a company for each lost SME or corporate one, and the public bodies of
-- the municipalities SnowTelco does not serve. Customers and the people who became
-- customers keep their own party.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_PROSPECT_NEED AS
SELECT 'LEAD'::VARCHAR AS SRC, l.K, l.SIB_CUST_N, l.CUST_TYPE, l.DICOFRE, l.LEAD_DATE AS D,
       IFF(l.CUST_TYPE IN ('SME', 'CORP'), 'ORG', 'PERSON')::VARCHAR AS NEED
FROM W_LEAD l WHERE l.CUST_N IS NULL AND l.KIND = 'AQUISICAO'
UNION ALL
SELECT 'OPP', o.K, o.SIB_CUST_N, o.CUST_TYPE, o.DICOFRE, o.OPEN_DATE,
       CASE WHEN o.CUST_TYPE = 'PUB' THEN 'PUB' WHEN o.CUST_TYPE IN ('SME', 'CORP') THEN 'ORG' ELSE 'PERSON' END
FROM W_OPPORTUNITY o WHERE o.CUST_N IS NULL;

CREATE OR REPLACE TABLE W_PROSPECT_PERSON AS
WITH d AS (SELECT MIN(BIRTH_DECADE) AS LO, MAX(BIRTH_DECADE) AS HI FROM REF_FIRST_NAME),
n0 AS (
  SELECT ROW_NUMBER() OVER (ORDER BY x.D, x.SRC, x.K) AS PP_N, x.*,
         IFF(SYN_U(x.K, 'ppg') < 0.5, 'F', 'M')::VARCHAR AS GENDER,
         DATEADD(day, -FLOOR((20 + 55 * SYN_U(x.K, 'ppage')) * 365.25)::INT, x.D) AS BIRTH_DATE
  FROM W_PROSPECT_NEED x WHERE x.NEED = 'PERSON'
), n AS (
  SELECT n0.*, LEAST(d.HI, GREATEST(d.LO, FLOOR(YEAR(n0.BIRTH_DATE) / 10) * 10)) AS DEC_KEY, 840000000 + n0.PP_N AS NAME_KEY
  FROM n0 CROSS JOIN d
)
SELECT n.PP_N, n.SRC, n.K, n.SIB_CUST_N, n.CUST_TYPE, n.DICOFRE, n.D, n.GENDER, n.BIRTH_DATE,
       g1.ITEM AS GIVEN1, IFF(SYN_U(n.K, 'ppn2') < 0.62 AND g2.ITEM <> g1.ITEM, g2.ITEM, NULL) AS GIVEN2,
       IFF(SYN_U(n.K, 'pps2') < 0.88 AND s1.ITEM <> s2.ITEM, s1.ITEM, NULL) AS FAMILY_MOTHER, s2.ITEM AS FAMILY_FATHER
FROM n
JOIN W_PICK g1 ON g1.LIST = 'FN_' || n.GENDER || '_' || n.DEC_KEY AND g1.B = SYN_B(n.NAME_KEY, 'given1')
JOIN W_PICK g2 ON g2.LIST = 'FN_' || n.GENDER || '_' || n.DEC_KEY AND g2.B = SYN_B(n.NAME_KEY, 'given2')
JOIN W_PICK s1 ON s1.LIST = 'SURNAME' AND s1.B = SYN_B(n.NAME_KEY, 'mother')
JOIN W_PICK s2 ON s2.LIST = 'SURNAME' AND s2.B = SYN_B(n.NAME_KEY, 'father');

-- Contacts the prospect left: a mobile on another operator's range (odd slots above the
-- customers' ranks, so never a customer's or a ported number) and, for most, an e-mail
-- in the customers' patterns, numbered after any customer with the same address.
CREATE OR REPLACE TABLE W_PROSPECT_CONTACT AS
WITH b AS (
  SELECT p.PP_N, p.K, CASE FLOOR(SYN_U(p.K, 'ppmobp') * 10) WHEN 0 THEN '91' WHEN 1 THEN '91' WHEN 2 THEN '91'
                                WHEN 3 THEN '93' WHEN 4 THEN '93' WHEN 5 THEN '93' ELSE '96' END AS MOB_PREFIX,
         SYN_U(p.K, 'pphasmail') < IFF(YEAR(p.BIRTH_DATE) < 1950, 0.45, 0.90) AS HAS_EMAIL,
         CASE WHEN SYN_U(p.K, 'ppmdom') < 0.52 THEN 'gmail.com' WHEN SYN_U(p.K, 'ppmdom') < 0.70 THEN 'hotmail.com'
              WHEN SYN_U(p.K, 'ppmdom') < 0.82 THEN 'sapo.pt' WHEN SYN_U(p.K, 'ppmdom') < 0.90 THEN 'outlook.pt'
              WHEN SYN_U(p.K, 'ppmdom') < 0.95 THEN 'outlook.com' ELSE 'live.com.pt' END AS DOMAIN,
         REGEXP_REPLACE(SYN_ASCII(p.GIVEN1), '[^a-z]', '') AS G, REGEXP_REPLACE(SYN_ASCII(p.FAMILY_FATHER), '[^a-z]', '') AS F,
         YEAR(p.BIRTH_DATE) AS BIRTH_YEAR, SYN_U(p.K, 'ppmailpat') AS U
  FROM W_PROSPECT_PERSON p
), l AS (
  SELECT b.*,
         CASE WHEN b.U < 0.35 THEN b.G || '.' || b.F
              WHEN b.U < 0.60 THEN b.G || '.' || b.F || RIGHT(b.BIRTH_YEAR::VARCHAR, 2)
              WHEN b.U < 0.75 THEN b.G || b.F || LPAD(MOD(ABS(b.K), 100)::VARCHAR, 2, '0')
              WHEN b.U < 0.90 THEN LEFT(b.G, 1) || '.' || b.F
              ELSE b.G || '_' || b.F || b.BIRTH_YEAR END AS LOCAL_PART
  FROM b
), cust AS (
  SELECT SPLIT_PART(EMAIL_ADDRESS, '@', 2) AS DOMAIN, REGEXP_REPLACE(SPLIT_PART(EMAIL_ADDRESS, '@', 1), '\\.[0-9]+$', '') AS LOCAL_PART, COUNT(*) AS C
  FROM W_PERSON_EMAIL GROUP BY 1, 2
), r AS (
  SELECT l.*, COALESCE(c.C, 0) + ROW_NUMBER() OVER (PARTITION BY l.HAS_EMAIL, l.DOMAIN, l.LOCAL_PART ORDER BY l.PP_N) AS RN,
         ROW_NUMBER() OVER (PARTITION BY l.MOB_PREFIX ORDER BY l.PP_N) AS MR
  FROM l LEFT JOIN cust c ON c.DOMAIN = l.DOMAIN AND c.LOCAL_PART = l.LOCAL_PART
)
SELECT r.PP_N,
       r.MOB_PREFIX || LPAD(SYN_SLOT(2 * (1500000 + r.MR - 1) + 1, 10000000)::VARCHAR, 7, '0') AS MOBILE,
       IFF(r.HAS_EMAIL, r.LOCAL_PART || IFF(r.RN > 1, '.' || (r.RN - 1), '') || '@' || r.DOMAIN, NULL) AS EMAIL
FROM r;

-- Prospect companies: the next names of the customers' name pool (unique, as the RNPC
-- requires), NIPCs on odd slots above the dealers', a company mobile and a sales mailbox.
CREATE OR REPLACE TABLE W_PROSPECT_ORG AS
WITH base AS (SELECT COUNT(*) AS N0 FROM W_ORG WHERE ORG_UNIT_TYPE = 'HEAD' AND CUST_TYPE <> 'PUB'),
cdom AS (SELECT EMAIL_DOMAIN, COUNT(*) AS N FROM W_ORG WHERE ORG_UNIT_TYPE = 'HEAD' GROUP BY 1),
n AS (
  SELECT ROW_NUMBER() OVER (ORDER BY x.D, x.SRC, x.K) AS PO_N, x.*
  FROM W_PROSPECT_NEED x WHERE x.NEED = 'ORG'
), nm AS (
  SELECT n.*,
         IFF(n.CUST_TYPE = 'CORP' AND SYN_U(n.K, 'grupo') < 0.30, 'Grupo ' || p.STEM, p.STEM)
           || CASE WHEN n.CUST_TYPE = 'CORP' THEN ', S.A.'
                   WHEN p.KIND <> 'FILHOS' AND SYN_U(n.K, 'unip') < 0.35 THEN ', Unipessoal Lda.' ELSE ', Lda.' END AS LEGAL_NAME,
         LOWER(REGEXP_REPLACE(SYN_ASCII(REPLACE(IFF(n.CUST_TYPE = 'CORP' AND SYN_U(n.K, 'grupo') < 0.30, 'Grupo ' || p.STEM, p.STEM), '&', 'e')),
                              '[^a-z0-9]', '')) AS SLUG
  FROM n CROSS JOIN base JOIN W_ORG_NAME_POOL p ON p.RK = n.PO_N + base.N0
), dom AS (
  -- A domain already taken (by a customer or another prospect) gets a number.
  SELECT nm.*, ROW_NUMBER() OVER (PARTITION BY nm.SLUG ORDER BY nm.PO_N) + COALESCE(cd.N, 0) AS DN,
         FLOOR(SYN_U(nm.K, 'pomobp') * 3)::INT AS MP
  FROM nm LEFT JOIN cdom cd ON cd.EMAIL_DOMAIN = nm.SLUG || '.pt'
)
SELECT d.PO_N, d.SRC, d.K, d.SIB_CUST_N, d.CUST_TYPE, d.DICOFRE, d.D, d.LEGAL_NAME,
       SYN_NIF('5' || LPAD(SYN_SLOT(2 * (200000 + d.PO_N) + 1, 10000000)::VARCHAR, 7, '0')) AS NIPC,
       d.SLUG || IFF(d.DN > 1, d.DN::VARCHAR, '') || '.pt' AS EMAIL_DOMAIN,
       'comercial@' || d.SLUG || IFF(d.DN > 1, d.DN::VARCHAR, '') || '.pt' AS EMAIL,
       CASE d.MP WHEN 0 THEN '91' WHEN 1 THEN '93' ELSE '96' END
         || LPAD(SYN_SLOT(2 * (4000000 + ROW_NUMBER() OVER (PARTITION BY d.MP ORDER BY d.PO_N) - 1) + 1, 10000000)::VARCHAR, 7, '0') AS MOBILE
FROM dom d;

-- Lost public deals: a body of a municipality SnowTelco does not serve (câmara 40%,
-- school group 30%, municipal services or a second school group 15% each, est.).
CREATE OR REPLACE TABLE W_PROSPECT_PUB AS
WITH b AS (
  SELECT b.*, COALESCE(SUM(b.W) OVER (ORDER BY b.BODY_N ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0) / SUM(b.W) OVER () AS LO,
         SUM(b.W) OVER (ORDER BY b.BODY_N ROWS UNBOUNDED PRECEDING) / SUM(b.W) OVER () AS HI
  FROM W_PUB_PROSPECT_BODY b
)
SELECT x.K, b.BODY_N
FROM W_PROSPECT_NEED x JOIN b ON SYN_U(x.K, 'pubbody') >= b.LO AND SYN_U(x.K, 'pubbody') < b.HI
WHERE x.NEED = 'PUB';

-- The party behind each lead and deal.
UPDATE W_LEAD l SET PARTY_KIND = IFF(c.IS_ORGANIZATION, 'ORG', 'PERSON'), PARTY_N = l.CUST_N
FROM W_CUSTOMER c WHERE c.CUST_N = l.CUST_N;
UPDATE W_LEAD l SET PARTY_KIND = 'PROSPECT_PERSON', PARTY_N = p.PP_N FROM W_PROSPECT_PERSON p WHERE p.SRC = 'LEAD' AND p.K = l.K;
UPDATE W_LEAD l SET PARTY_KIND = 'PROSPECT_ORG', PARTY_N = p.PO_N FROM W_PROSPECT_ORG p WHERE p.SRC = 'LEAD' AND p.K = l.K;
UPDATE W_OPPORTUNITY o SET PARTY_KIND = IFF(c.IS_ORGANIZATION, 'ORG', 'PERSON'), PARTY_N = o.CUST_N
FROM W_CUSTOMER c WHERE c.CUST_N = o.CUST_N;
UPDATE W_OPPORTUNITY o SET PARTY_KIND = 'PROSPECT_PERSON', PARTY_N = p.PP_N FROM W_PROSPECT_PERSON p WHERE p.SRC = 'OPP' AND p.K = o.K;
UPDATE W_OPPORTUNITY o SET PARTY_KIND = 'PROSPECT_ORG', PARTY_N = p.PO_N FROM W_PROSPECT_ORG p WHERE p.SRC = 'OPP' AND p.K = o.K;
UPDATE W_OPPORTUNITY o SET PARTY_KIND = 'PUB_BODY', PARTY_N = p.BODY_N FROM W_PROSPECT_PUB p WHERE p.K = o.K;
-- An inbound request and the deal it became share the party.
UPDATE W_LEAD l SET PARTY_KIND = o.PARTY_KIND, PARTY_N = o.PARTY_N FROM W_OPPORTUNITY o WHERE l.KIND = 'EMPRESAS' AND o.OPP_N = l.OPP_N;

-- Prospect roles (SID PartyRole "Prospect"): one per lead, and one per new-business deal
-- that did not start from a lead; open from the first contact until it converts or is lost.
CREATE OR REPLACE TABLE W_PROSPECT AS
SELECT ROW_NUMBER() OVER (ORDER BY x.START_DATE, x.SRC, x.REF_N) AS PROSPECT_N, x.*
FROM (
  SELECT 'LEAD'::VARCHAR AS SRC, l.LEAD_N AS REF_N, l.PARTY_KIND, l.PARTY_N, l.CUST_N, l.CUST_TYPE, l.LEAD_DATE AS START_DATE, l.CLOSE_DATE AS END_DATE,
         CASE l.OUTCOME WHEN 'CONVERTIDA' THEN 'Convertido' WHEN 'PERDIDA' THEN 'Perdido' ELSE 'Em curso' END::VARCHAR AS STATUS
  FROM W_LEAD l
  UNION ALL
  SELECT 'OPP', o.OPP_N, o.PARTY_KIND, o.PARTY_N, o.CUST_N, o.CUST_TYPE, o.OPEN_DATE, o.CLOSE_DATE,
         CASE o.OUTCOME WHEN 'GANHA' THEN 'Convertido' WHEN 'PERDIDA' THEN 'Perdido' ELSE 'Em curso' END
  FROM W_OPPORTUNITY o WHERE o.KIND = 'NOVO_CLIENTE' AND o.LEAD_N IS NULL
) x;
UPDATE W_LEAD l SET PROSPECT_N = p.PROSPECT_N FROM W_PROSPECT p WHERE p.SRC = 'LEAD' AND p.REF_N = l.LEAD_N;
UPDATE W_OPPORTUNITY o SET PROSPECT_N = p.PROSPECT_N FROM W_PROSPECT p WHERE p.SRC = 'OPP' AND p.REF_N = o.OPP_N;
UPDATE W_OPPORTUNITY o SET PROSPECT_N = l.PROSPECT_N FROM W_LEAD l WHERE l.LEAD_N = o.LEAD_N;

-- -----------------------------------------------------------------------------
-- Quotes (propostas). Versions (est.): SOHO/SME 1-2, corporate new business 1-3, public
-- bodies 1 (a binding proposal in the procedure), renewals and expansions 1-2. Valid
-- for 30 days (SOHO/SME), 60 (corporate) or the proposal validity of public procedures
-- (REF_SALES_RULE). All versions quote list prices; the winning new-business one adds
-- the standard 25% off the first 6 months that the bills apply. Earlier versions differ
-- in the number of lines (x0.8-1.25); a lost corporate or public bid's last version adds
-- 5-15% off. The accepted quote proposes the deal's orders.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_QUOTE AS
WITH val AS (SELECT MAX(IFF(RULE_CODE = 'CCP_PROPOSAL_VALIDITY_DAYS', VALUE, NULL)) AS PUB_DAYS FROM REF_SALES_RULE),
v AS (
  SELECT o.*, COALESCE(o.CLOSE_DATE, (SELECT END_DATE FROM W_PARAM)) AS END_D,
         CASE WHEN o.CUST_TYPE = 'PUB' AND o.KIND <> 'EXPANSAO' THEN 1
              WHEN o.CUST_TYPE = 'CORP' AND o.KIND = 'NOVO_CLIENTE' THEN 1 + FLOOR(3 * SYN_U(o.K, 'nver'))
              ELSE 1 + FLOOR(2 * SYN_U(o.K, 'nver')) END::INT AS N_VERSIONS,
         CASE WHEN o.CUST_TYPE = 'PUB' AND o.KIND <> 'EXPANSAO' THEN val.PUB_DAYS
              WHEN o.CUST_TYPE = 'CORP' THEN 60 ELSE 30 END::INT AS VALIDITY_DAYS
  FROM W_OPPORTUNITY o CROSS JOIN val
), q AS (
  SELECT v.*, k.INDEX + 1 AS VERSION,
         -- The last version comes up to a quarter of the cycle before the decision (and within
         -- its validity); earlier ones are spread over the cycle.
         IFF(k.INDEX + 1 = v.N_VERSIONS,
             DATEADD(day, -LEAST(v.VALIDITY_DAYS - 1, FLOOR(0.25 * DATEDIFF(day, v.OPEN_DATE, v.END_D) * SYN_U(v.K, 'qlast')))::INT, v.END_D),
             DATEADD(day, FLOOR(DATEDIFF(day, v.OPEN_DATE, v.END_D) * (k.INDEX + 0.3) / v.N_VERSIONS)::INT, v.OPEN_DATE)) AS QUOTE_DRAW
  FROM v, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, v.N_VERSIONS))) k
), d AS (
  SELECT q.*, GREATEST(q.OPEN_DATE, LEAST(q.QUOTE_DRAW, q.END_D)) AS QUOTE_DATE FROM q
)
SELECT ROW_NUMBER() OVER (ORDER BY d.OPP_N, d.VERSION) AS QUOTE_N, d.OPP_N, d.VERSION, d.N_VERSIONS, d.VALIDITY_DAYS, d.QUOTE_DATE,
       DATEADD(day, d.VALIDITY_DAYS - 1, d.QUOTE_DATE) AS VALID_TO,
       CASE WHEN d.VERSION < d.N_VERSIONS THEN 'Substituída'
            WHEN d.OUTCOME = 'GANHA' THEN 'Aceite'
            WHEN d.OUTCOME = 'PERDIDA' THEN 'Rejeitada'
            WHEN DATEADD(day, d.VALIDITY_DAYS - 1, d.QUOTE_DATE) < (SELECT END_DATE FROM W_PARAM) THEN 'Expirada'
            ELSE 'Em análise' END::VARCHAR AS STATUS,
       IFF(d.VERSION = d.N_VERSIONS AND d.OUTCOME <> 'GANHA' AND d.CUST_TYPE IN ('CORP', 'PUB') AND d.KIND = 'NOVO_CLIENTE',
           ROUND(0.05 + 0.10 * SYN_U(d.K, 'qdisc'), 2), 0) AS DISCOUNT_PCT,
       d.VERSION = d.N_VERSIONS AND d.OUTCOME = 'GANHA' AND d.KIND IN ('NOVO_CLIENTE', 'EXPANSAO') AS HAS_ADESAO_DISCOUNT,
       COALESCE(d.PROCEDURE, 'COMERCIAL')::VARCHAR AS SPEC, NULL::NUMBER(14, 2) AS VALUE
FROM d;

-- Quote lines quote the list price in force on the quote's date.
CREATE OR REPLACE TABLE W_QUOTE_ITEM AS
SELECT qt.QUOTE_N, i.ITEM_K, i.OFFER_CODE,
       IFF(qt.VERSION = qt.N_VERSIONS, i.LINES, GREATEST(1, ROUND(i.LINES * (0.8 + 0.45 * SYN_U2(qt.QUOTE_N, i.ITEM_K, 'qqty')))))::INT AS QTY,
       p.MONTHLY_NET_EUR AS LIST_PRICE, ROUND(p.MONTHLY_NET_EUR * (1 - qt.DISCOUNT_PCT), 4) AS UNIT_PRICE
FROM W_QUOTE qt JOIN W_OPP_ITEM i ON i.OPP_N = qt.OPP_N
JOIN CAT_PRICE p ON p.OFFER_CODE = i.OFFER_CODE AND qt.QUOTE_DATE BETWEEN p.VALID_FROM AND COALESCE(p.VALID_TO, '9999-12-31');

UPDATE W_QUOTE q SET VALUE = x.V
FROM (SELECT QUOTE_N, ROUND(SUM((QTY * UNIT_PRICE)::NUMBER(38,12))::FLOAT, 2) AS V FROM W_QUOTE_ITEM GROUP BY 1) x WHERE x.QUOTE_N = q.QUOTE_N;

-- The orders an accepted quote proposed: a new customer's deal lines, an expansion's quarter.
CREATE OR REPLACE TABLE W_QUOTE_ORDER AS
SELECT qt.QUOTE_N, d.ORDER_N
FROM W_QUOTE qt JOIN W_OPPORTUNITY o ON o.OPP_N = qt.OPP_N JOIN W_DEAL_ORDER d ON d.CUST_N = o.CUST_N
WHERE qt.STATUS = 'Aceite' AND o.KIND = 'NOVO_CLIENTE'
UNION ALL
SELECT qt.QUOTE_N, ord.ORDER_N
FROM W_QUOTE qt JOIN W_OPPORTUNITY o ON o.OPP_N = qt.OPP_N
JOIN W_ORDER ord ON ord.CUST_N = o.CUST_N AND ord.ORDER_TYPE = 'ADESAO' AND ord.SALES_CHANNEL = 5
     AND DATE_TRUNC(quarter, ord.ORDER_DATE) = DATE_TRUNC(quarter, o.ANCHOR)
LEFT JOIN W_DEAL_ORDER dd ON dd.ORDER_N = ord.ORDER_N
WHERE qt.STATUS = 'Aceite' AND o.KIND = 'EXPANSAO' AND dd.ORDER_N IS NULL;

-- The lead behind each order: a new customer's first order, an order after a campaign
-- response, and the orders of a deal that started as an inbound request.
CREATE OR REPLACE TABLE W_ORDER_LEAD AS
SELECT ORDER_N, LEAD_N FROM W_LEAD WHERE ORDER_N IS NOT NULL AND OUTCOME = 'CONVERTIDA'
UNION ALL
SELECT qo.ORDER_N, o.LEAD_N
FROM W_QUOTE_ORDER qo JOIN W_QUOTE qt ON qt.QUOTE_N = qo.QUOTE_N JOIN W_OPPORTUNITY o ON o.OPP_N = qt.OPP_N
WHERE o.LEAD_N IS NOT NULL;

-- The account manager who booked each order of the account-managed channel (5): the one
-- in the customer's seat on the order date.
CREATE OR REPLACE TABLE W_ORDER_AM AS
SELECT o.ORDER_N, a.AM_N
FROM W_ORDER o
JOIN W_CUST_SEAT cs ON cs.CUST_N = o.CUST_N
JOIN W_ACCOUNT_MANAGER a ON a.BOOK = cs.BOOK AND a.REGION = cs.REGION AND a.SEAT = cs.SEAT
     AND o.ORDER_DATE BETWEEN a.START_DATE AND COALESCE(a.END_DATE, '9999-12-31')
WHERE o.SALES_CHANNEL = 5;

-- -----------------------------------------------------------------------------
-- Competitors: the five national operators, the segments each sells to (DIGI residential
-- from its launch on 4 Nov 2024 and no business offer; Lycamobile prepaid only), ranked
-- by ANACOM share; and their retail offers over time (price barometer editions, launch
-- prices and price changes, REF_COMPETITOR_OFFER), each against SnowTelco's nearest offer.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_COMPETITOR AS
SELECT e.ORG_N, e.NAME AS OPERATOR, e.LEGAL_NAME, e.SINCE_DATE, rc.MOBILE_SHARE_4Q2025, rc.FIXED_BROADBAND_SHARE_4Q2025, rc.COMMERCIAL_LAUNCH_DATE
FROM W_EXT_ORG e JOIN REF_COMPETITOR rc ON rc.OPERATOR = e.REF_KEY
WHERE e.ORG_KIND = 'OPERADOR_NACIONAL';

CREATE OR REPLACE TABLE W_COMPETITOR_SEGMENT AS
WITH s AS (
  SELECT c.ORG_N, c.OPERATOR, seg.CUST_TYPE,
         CASE WHEN seg.CUST_TYPE IN ('RES_MOBILE', 'RES_PREPAID') THEN c.MOBILE_SHARE_4Q2025
              WHEN seg.CUST_TYPE = 'RES_BUNDLE' THEN COALESCE(c.FIXED_BROADBAND_SHARE_4Q2025, 0)
              ELSE CASE c.OPERATOR WHEN 'MEO' THEN 54.1 WHEN 'NOS' THEN 25.7 WHEN 'Vodafone' THEN 16.6 END END AS SHARE,
         IFF(c.OPERATOR = 'DIGI', '2024-11-04'::DATE, NULL) AS ENTRY_DATE
  FROM W_COMPETITOR c
  CROSS JOIN (SELECT column1 AS CUST_TYPE FROM VALUES ('RES_BUNDLE'), ('RES_MOBILE'), ('RES_PREPAID'), ('SOHO'), ('SME'), ('CORP'), ('PUB')) seg
  WHERE c.OPERATOR IN ('MEO', 'NOS', 'Vodafone')
     OR (c.OPERATOR = 'DIGI' AND seg.CUST_TYPE IN ('RES_BUNDLE', 'RES_MOBILE'))
     OR (c.OPERATOR = 'Lycamobile' AND seg.CUST_TYPE = 'RES_PREPAID')
)
SELECT s.*, ROW_NUMBER() OVER (PARTITION BY s.CUST_TYPE ORDER BY s.SHARE DESC NULLS LAST, s.OPERATOR) AS RANK FROM s;

-- An observation holds until the offer's next one, or until the first full barometer edition
-- (30+ offers) that no longer lists it (the offer was withdrawn or renamed).
CREATE OR REPLACE TABLE W_COMPETITOR_OFFER AS
WITH r AS (
  SELECT o.*, c.ORG_N,
         o.BRAND IN ('Uzo', 'Woo', 'Amigo') OR o.OPERATOR IN ('DIGI', 'Lycamobile') AS LOW_COST
  FROM REF_COMPETITOR_OFFER o JOIN W_COMPETITOR c ON c.OPERATOR = o.OPERATOR
  WHERE o.MONTHLY_PRICE_EUR IS NOT NULL
  -- One observation per offer and date (the same offer can appear in two sources; a
  -- figure read in the page wins over a search snippet).
  QUALIFY ROW_NUMBER() OVER (PARTITION BY o.OPERATOR, o.BRAND, o.OFFER_NAME, o.VALID_FROM
                             ORDER BY IFF(o.STATUS = 'page', 0, 1), o.SOURCE_URL) = 1
), ed AS (
  SELECT VALID_FROM AS D FROM r GROUP BY 1 HAVING COUNT(*) >= 30
), gone AS (
  SELECT r.OPERATOR, r.BRAND, r.OFFER_NAME, r.VALID_FROM, MIN(ed.D) AS FIRST_MISSING
  FROM r JOIN ed ON ed.D > r.VALID_FROM
  LEFT JOIN r r2 ON r2.OPERATOR = r.OPERATOR AND r2.BRAND = r.BRAND AND r2.OFFER_NAME = r.OFFER_NAME AND r2.VALID_FROM = ed.D
  WHERE r2.OFFER_NAME IS NULL
  GROUP BY 1, 2, 3, 4
), t AS (
  SELECT r.*, LEAST(COALESCE(LEAD(r.VALID_FROM) OVER (PARTITION BY r.OPERATOR, r.BRAND, r.OFFER_NAME ORDER BY r.VALID_FROM), '9999-12-31'),
                    COALESCE(g.FIRST_MISSING, '9999-12-31')) AS NEXT_D
  FROM r LEFT JOIN gone g ON g.OPERATOR = r.OPERATOR AND g.BRAND = r.BRAND AND g.OFFER_NAME = r.OFFER_NAME AND g.VALID_FROM = r.VALID_FROM
)
SELECT ROW_NUMBER() OVER (ORDER BY t.VALID_FROM, t.OPERATOR, t.BRAND, t.OFFER_NAME) AS CI_N, t.ORG_N, t.OPERATOR, t.BRAND, t.OFFER_NAME,
       t.OFFER_TYPE, t.MONTHLY_PRICE_EUR, t.DATA_GB, t.DOWNLOAD_MBPS, t.LOYALTY_MONTHS, t.VALID_FROM,
       IFF(t.NEXT_D = '9999-12-31', NULL, DATEADD(day, -1, t.NEXT_D)) AS VALID_TO,
       t.SOURCE_URL, t.STATUS, t.NOTES,
       CASE t.OFFER_TYPE
         WHEN 'fixed_internet' THEN IFF(t.LOW_COST, 'FL_FIB500', 'SC_FIB500')
         WHEN 'mobile_postpaid' THEN IFF(t.LOW_COST, IFF(COALESCE(t.DATA_GB, 999) <= 50, 'FL_MOV50', 'FL_MOVUNL'),
                                         CASE WHEN COALESCE(t.DATA_GB, 999) <= 15 THEN 'SC_MOV10'
                                              WHEN COALESCE(t.DATA_GB, 999) <= 30 THEN 'SC_MOV30' ELSE 'SC_MOVUNL' END)
         WHEN 'mobile_prepaid' THEN 'SC_CARTAO'
         WHEN 'bundle_2p' THEN IFF(t.LOW_COST, 'FL_FIB1G_MOV', 'SC_FIB200_VOZ')
         WHEN 'bundle_3p' THEN IFF(COALESCE(t.DOWNLOAD_MBPS, 0) > 500, 'SC_CASA1G', 'SC_CASA500')
         WHEN 'bundle_4p' THEN IFF(COALESCE(t.DOWNLOAD_MBPS, 0) > 500, 'SC_4_1G', 'SC_4_500') END::VARCHAR AS COMPARABLE_OFFER
FROM t;

-- -----------------------------------------------------------------------------
-- Checks.
-- -----------------------------------------------------------------------------
SELECT CASE WHEN COUNT(*) = 0 THEN 'CHECK FAILED (sales): no leads'
            WHEN COUNT(*) <> COUNT(DISTINCT LEAD_N) OR COUNT_IF(PROSPECT_N IS NULL) > 0 OR COUNT_IF(PARTY_N IS NULL) > 0
              THEN 'CHECK FAILED (sales): lead numbers repeat, or a lead has no prospect or party'
            WHEN (SELECT COUNT(*) FROM W_LEAD l JOIN W_ORDER o ON o.ORDER_N = l.ORDER_N
                  WHERE l.OUTCOME = 'CONVERTIDA' AND (o.ORDER_DATE < l.LEAD_DATE OR o.CUST_N <> l.CUST_N)) > 0
              THEN 'CHECK FAILED (sales): a converted lead''s order is before the lead or for someone else'
            WHEN COUNT_IF(OUTCOME = 'CONVERTIDA' AND KIND IN ('AQUISICAO', 'CAMPANHA') AND ORDER_N IS NULL) > 0
              THEN 'CHECK FAILED (sales): converted lead without an order'
            WHEN (SELECT COUNT(*) - COUNT(DISTINCT ORDER_N) FROM W_ORDER_LEAD) <> 0 THEN 'CHECK FAILED (sales): an order with two leads'
            WHEN (SELECT COUNT(*) FROM W_ORDER o LEFT JOIN W_ORDER_AM a ON a.ORDER_N = o.ORDER_N WHERE o.SALES_CHANNEL = 5 AND a.AM_N IS NULL) > 0
                 OR (SELECT COUNT(*) - COUNT(DISTINCT ORDER_N) FROM W_ORDER_AM) <> 0
              THEN 'CHECK FAILED (sales): an account-managed order without exactly one account manager'
            WHEN (SELECT COUNT(*) FROM W_LEAD l JOIN W_CUSTOMER c ON c.CUST_N = l.CUST_N WHERE c.CUST_TYPE = 'RES_PREPAID' AND l.KIND = 'AQUISICAO') > 0
              THEN 'CHECK FAILED (sales): a prepaid sale with a lead'
            WHEN (SELECT COUNT(*) - COUNT(DISTINCT K) FROM W_OPPORTUNITY) <> 0 THEN 'CHECK FAILED (sales): deal keys repeat'
            WHEN (SELECT COUNT(*) FROM W_OPPORTUNITY WHERE AM_N IS NULL OR PARTY_N IS NULL OR (PROSPECT_N IS NULL AND KIND = 'NOVO_CLIENTE')) > 0
              THEN 'CHECK FAILED (sales): a deal without account manager, party or prospect'
            WHEN (SELECT COUNT(*) FROM W_OPPORTUNITY o JOIN W_ACCOUNT_MANAGER a ON a.AM_N = o.AM_N
                  WHERE o.OPEN_DATE NOT BETWEEN a.START_DATE AND COALESCE(a.END_DATE, '9999-12-31')) > 0
              THEN 'CHECK FAILED (sales): an account manager not in post when the deal opened'
            WHEN (SELECT COUNT(*) FROM W_OPPORTUNITY WHERE OUTCOME = 'PERDIDA' AND COMPETITOR IS NULL) > 0
              THEN 'CHECK FAILED (sales): a lost deal without a winner'
            WHEN (SELECT COUNT(*) FROM W_OPPORTUNITY WHERE COMPETITOR NOT IN ('MEO', 'NOS', 'Vodafone')) > 0
              THEN 'CHECK FAILED (sales): a business deal involving an operator that does not sell to businesses'
            WHEN (SELECT COUNT(*) FROM W_OPPORTUNITY o
                  CROSS JOIN (SELECT MAX(IFF(RULE_CODE = 'CCP_DIRECT_AWARD_MAX_EUR_PRE_2026_10', VALUE, NULL)) AS AD_OLD,
                                     MAX(IFF(RULE_CODE = 'CCP_PRIOR_CONSULTATION_MAX_EUR_PRE_2026_10', VALUE, NULL)) AS CP_OLD,
                                     MAX(IFF(RULE_CODE = 'CCP_DIRECT_AWARD_MAX_EUR', VALUE, NULL)) AS AD_NEW,
                                     MAX(IFF(RULE_CODE = 'CCP_PRIOR_CONSULTATION_MAX_EUR', VALUE, NULL)) AS CP_NEW FROM REF_SALES_RULE) t
                  WHERE (o.PROCEDURE = 'AJUSTE_DIRETO' AND o.CONTRACT_VALUE >= 0.01 + IFF(o.PROCUREMENT_REGIME = 'DL_177_2026', t.AD_NEW, t.AD_OLD))
                     OR (o.PROCEDURE = 'CONSULTA_PREVIA' AND o.CONTRACT_VALUE >= 0.01 + IFF(o.PROCUREMENT_REGIME = 'DL_177_2026', t.CP_NEW, t.CP_OLD))
                     OR (o.PROCUREMENT_REGIME = 'DL_177_2026') <> (o.PROCEDURE IS NOT NULL AND o.OPEN_DATE >= '2026-10-01')) > 0
              THEN 'CHECK FAILED (sales): a public procedure the contract value does not allow, or under the wrong regime'
            WHEN (SELECT COUNT(*) FROM W_OPPORTUNITY o
                  LEFT JOIN (SELECT OPP_N, SUM(MRR) AS M FROM W_OPP_ITEM GROUP BY 1) i ON i.OPP_N = o.OPP_N
                  WHERE ABS(o.MRR - COALESCE(i.M, -1)) > 0.05) > 0
              THEN 'CHECK FAILED (sales): a deal''s value is not the sum of its items'
            WHEN (SELECT COUNT(*) FROM W_OPPORTUNITY o
                  LEFT JOIN (SELECT DISTINCT OPP_N FROM W_QUOTE WHERE STATUS = 'Aceite') a ON a.OPP_N = o.OPP_N
                  WHERE o.OUTCOME = 'GANHA' AND a.OPP_N IS NULL) > 0
              THEN 'CHECK FAILED (sales): a won deal without an accepted quote'
            WHEN (SELECT COUNT(*) FROM W_QUOTE q JOIN W_OPPORTUNITY o ON o.OPP_N = q.OPP_N
                  WHERE q.QUOTE_DATE < o.OPEN_DATE OR q.QUOTE_DATE > COALESCE(o.CLOSE_DATE, (SELECT END_DATE FROM W_PARAM))
                     OR (q.STATUS = 'Aceite' AND o.CLOSE_DATE > q.VALID_TO) OR q.VALUE IS NULL) > 0
              THEN 'CHECK FAILED (sales): a quote outside its deal, without a value, or accepted after it expired'
            WHEN (SELECT COUNT(*) FROM W_QUOTE_ORDER qo JOIN W_QUOTE q ON q.QUOTE_N = qo.QUOTE_N JOIN W_ORDER o ON o.ORDER_N = qo.ORDER_N
                  WHERE o.ORDER_DATE < q.QUOTE_DATE) > 0
              THEN 'CHECK FAILED (sales): an order before the quote that proposed it'
            WHEN (SELECT COUNT(*) FROM W_PROSPECT_ORG p JOIN W_ORG o ON o.LEGAL_NAME = p.LEGAL_NAME OR o.NIPC = p.NIPC OR o.EMAIL_DOMAIN = p.EMAIL_DOMAIN) > 0
                 OR (SELECT COUNT(*) - COUNT(DISTINCT LEGAL_NAME) FROM W_PROSPECT_ORG) <> 0
                 OR (SELECT COUNT(*) - COUNT(DISTINCT NIPC) FROM W_PROSPECT_ORG) <> 0
                 OR (SELECT COUNT(*) - COUNT(DISTINCT EMAIL_DOMAIN) FROM W_PROSPECT_ORG) <> 0
              THEN 'CHECK FAILED (sales): a prospect company repeats a customer''s or another prospect''s name, NIPC or domain'
            WHEN (SELECT COUNT(*) FROM W_PROSPECT_CONTACT p JOIN W_PERSON_ID i ON i.CONTACT_MOBILE = p.MOBILE) > 0
                 OR (SELECT COUNT(*) FROM W_PROSPECT_CONTACT p JOIN W_PERSON_EMAIL e ON LOWER(e.EMAIL_ADDRESS) = LOWER(p.EMAIL)) > 0
                 OR (SELECT COUNT(EMAIL) - COUNT(DISTINCT LOWER(EMAIL)) FROM W_PROSPECT_CONTACT) <> 0
                 OR (SELECT COUNT(*) - COUNT(DISTINCT MOBILE) FROM (SELECT MOBILE FROM W_PROSPECT_CONTACT UNION ALL SELECT MOBILE FROM W_PROSPECT_ORG)) <> 0
              THEN 'CHECK FAILED (sales): a prospect contact repeats a customer''s or another prospect''s'
            WHEN (SELECT COUNT(*) FROM W_COMPETITOR_OFFER WHERE COMPARABLE_OFFER IS NULL) > 0
              THEN 'CHECK FAILED (sales): a competitor offer without a comparable SnowTelco offer'
            ELSE 'sales OK: ' || COUNT(*) || ' leads (' || COUNT_IF(OUTCOME = 'CONVERTIDA') || ' converted, ' || COUNT_IF(OUTCOME = 'PERDIDA') || ' lost, '
                 || COUNT_IF(OUTCOME = 'EM_CURSO') || ' open; ' || (SELECT COUNT(*) FROM W_PROSPECT_PERSON) || ' prospect persons, '
                 || (SELECT COUNT(*) FROM W_PROSPECT_ORG) || ' prospect companies); '
                 || ROUND(COUNT_IF(KIND = 'AQUISICAO' AND OUTCOME <> 'CONVERTIDA') / NULLIF(COUNT_IF(KIND = 'AQUISICAO' AND OUTCOME = 'CONVERTIDA'), 0), 2)
                 || ' lost per sale; ' || (SELECT COUNT(*) FROM W_OPPORTUNITY) || ' deals ('
                 || (SELECT LISTAGG(KIND || ' ' || N, ', ') WITHIN GROUP (ORDER BY KIND) FROM (SELECT KIND, COUNT(*) AS N FROM W_OPPORTUNITY GROUP BY 1)) || '), '
                 || (SELECT COUNT(*) FROM W_QUOTE) || ' quotes; ' || (SELECT COUNT(*) FROM W_ACCOUNT_MANAGER) || ' account managers; '
                 || (SELECT COUNT(*) FROM W_COMPETITOR_OFFER) || ' competitor offer observations' END
FROM W_LEAD;
