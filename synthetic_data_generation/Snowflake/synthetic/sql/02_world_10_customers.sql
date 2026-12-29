-- =============================================================================
-- SnowTelco world model, part 1: customers (who they are, where they live, how
-- they behave). Every later table is derived from W_CUSTOMER.
-- Shares marked (est.) are modelling assumptions calibrated to ANACOM totals.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

CREATE OR REPLACE TABLE W_CUSTOMER AS
WITH p AS (SELECT * FROM W_PARAM),
-- N_NEW is the sign-ups up to 30 days before the end, the span it was calibrated on; the pool
-- adds the sales calendar's weight of those last 30 days, so every day keeps its expected sales.
cal AS (
  SELECT SUM((W)::NUMBER(38,12)) / SUM(IFF(D <= DATEADD(day, -30, (SELECT END_DATE FROM W_PARAM)), W, 0)::NUMBER(38,12)) AS WIDEN
  FROM W_SALES_DAY
),
n AS (
  SELECT SEQ4() + 1 AS CUST_N FROM TABLE(GENERATOR(ROWCOUNT => 4000000))
),
base AS (
  SELECT n.CUST_N,
         n.CUST_N > p.N_EXISTING AS IS_NEW,
         -- The customers Floco wins from other operators (N_FLOCO_MARKET) are numbered after the others.
         n.CUST_N > p.N_EXISTING + ROUND(p.N_NEW * cal.WIDEN) AS IS_FLOCO_MARKET,
         SYN_U(n.CUST_N, 'type') AS U_TYPE,
         p.START_DATE, p.END_DATE
  FROM n, p, cal
  WHERE n.CUST_N <= p.N_EXISTING + ROUND(p.N_NEW * cal.WIDEN) + p.N_FLOCO_MARKET
),
typed AS (
  SELECT b.*,
         -- Existing base: prepaid cards are ~38% of customers (one SIM each), so prepaid is ~24%
         -- of SIMs as in ANACOM 4Q2024; bundles carry most of the postpaid SIMs.
         CASE WHEN NOT IS_NEW THEN
                CASE WHEN U_TYPE < 0.5178 THEN 'RES_BUNDLE' WHEN U_TYPE < 0.5583 THEN 'RES_MOBILE'
                     WHEN U_TYPE < 0.9434 THEN 'RES_PREPAID' WHEN U_TYPE < 0.9717 THEN 'SOHO'
                     WHEN U_TYPE < 0.99935 THEN 'SME' WHEN U_TYPE < 0.99988 THEN 'CORP' ELSE 'PUB' END
              -- Floco sells residential mobile and fibre, mobile ~55% as in its other sign-ups (est.).
              WHEN IS_FLOCO_MARKET THEN IFF(U_TYPE < 0.55, 'RES_MOBILE', 'RES_BUNDLE')
              ELSE
                CASE WHEN U_TYPE < 0.42 THEN 'RES_BUNDLE' WHEN U_TYPE < 0.60 THEN 'RES_MOBILE'
                     WHEN U_TYPE < 0.88 THEN 'RES_PREPAID' WHEN U_TYPE < 0.94 THEN 'SOHO'
                     WHEN U_TYPE < 0.998 THEN 'SME' WHEN U_TYPE < 0.9995 THEN 'CORP' ELSE 'PUB' END
         END AS CUST_TYPE,
         -- Existing customers: tenure ~ exponential, mean 6 years, from 2005 at the earliest.
         -- New customers: the day they signed up follows the real commercial calendar
         -- (W_SALES_DAY: Black Friday, Christmas, iPhone and Galaxy launches, back to school;
         -- 02_world_05_events; Floco's market wins from its launch), and the service goes live
         -- after the usual lead time: a prepaid card the same day, a SIM by courier or in a shop
         -- 1-4 days later, a fibre install a few days later (est., as in 02_world_85).
         IFF(IS_FLOCO_MARKET, fb.D, sb.D) AS SALE_DRAW,
         CASE WHEN NOT IS_NEW THEN
                GREATEST('2005-01-02'::DATE,
                         DATEADD(day, -GREATEST(20, ROUND(-LN(1 - SYN_U(CUST_N, 'tenure')) * 6 * 365.25)), START_DATE))
              ELSE DATEADD(day, CASE CUST_TYPE WHEN 'RES_PREPAID' THEN 0 WHEN 'RES_MOBILE' THEN 1 + FLOOR(SYN_U(CUST_N, 'slead') * 4)
                                     ELSE 4 + FLOOR(EXP(0.9 + 0.55 * SYN_N(CUST_N, 'slead'))) END::INT, SALE_DRAW)
         END AS ACQ_DRAW,
         IFF(IS_NEW, SALE_DRAW, NULL) AS SALE_DATE
  FROM base b
  LEFT JOIN W_SALES_BIN sb ON sb.B = SYN_B(b.CUST_N, 'saleday')
  LEFT JOIN W_FLOCO_SALES_BIN fb ON fb.B = SYN_B(b.CUST_N, 'flday')
),
dated AS (
  -- Fixed installations are not activated on Sundays or national holidays (no installer
  -- visits those days): those sign-ups go live on the next working day (W_CAL).
  -- Mobile-only sign-ups activate any day.
  SELECT t.*,
         IFF(t.IS_NEW AND t.CUST_TYPE NOT IN ('RES_MOBILE', 'RES_PREPAID'), COALESCE(k.NEXT_VISIT_DAY, t.ACQ_DRAW), t.ACQ_DRAW) AS ACQ_DATE
  FROM typed t LEFT JOIN W_CAL k ON k.D = t.ACQ_DRAW
),
branded AS (
  SELECT t.*,
         -- Floco (launched 2025-02-03) wins a share of new residential mobile and broadband sales,
         -- and customers of its own from other operators.
         IFF(IS_FLOCO_MARKET OR (IS_NEW AND ACQ_DATE >= '2025-02-03' AND (
               (CUST_TYPE = 'RES_MOBILE' AND SYN_U(CUST_N, 'floco') < 0.40) OR
               (CUST_TYPE = 'RES_BUNDLE' AND SYN_U(CUST_N, 'floco') < 0.14))), 'Floco', 'SnowTelco') AS BRAND,
         CUST_TYPE IN ('SOHO', 'SME', 'CORP', 'PUB') AS IS_BUSINESS,
         CUST_TYPE IN ('SME', 'CORP', 'PUB') AS IS_ORGANIZATION,
         -- Where a new customer came from (SID cannot tell): won by Floco from another operator
         -- (FLOCO_MARKET), a Floco sale SnowTelco would otherwise have made (FLOCO_DIVERTED), or a
         -- SnowTelco sale; and the operator a Floco market win leaves, by the shares its ported
         -- numbers come from (W_PICK DONOR).
         CASE WHEN IS_FLOCO_MARKET THEN 'FLOCO_MARKET' WHEN IS_NEW AND BRAND = 'Floco' THEN 'FLOCO_DIVERTED'
              WHEN IS_NEW THEN 'SNOWTELCO' END::VARCHAR AS ACQ_SOURCE,
         IFF(IS_FLOCO_MARKET, dn.ITEM, NULL)::VARCHAR AS WON_FROM
  FROM dated t
  LEFT JOIN W_PICK dn ON dn.LIST = 'DONOR' AND dn.B = SYN_B(t.CUST_N, 'flwin')
)
SELECT c.*,
       -- Home / head-office municipality: population-weighted (business more urban).
       mp.ITEM AS DICOFRE,
       -- Account holder age (est.): prepaid skews young and old, bundles to families. Holders
       -- were adults when they signed up, so long-standing customers are at least 18 + tenure.
       CASE WHEN c.IS_ORGANIZATION THEN NULL
            ELSE LEAST(94, GREATEST(IFF(c.IS_NEW, 18, 19 + CEIL(DATEDIFF(day, c.ACQ_DATE, c.START_DATE) / 365.25)), ROUND(
              CASE c.CUST_TYPE
                WHEN 'RES_PREPAID' THEN IFF(SYN_U(c.CUST_N, 'agemix') < 0.55, 27 + 7 * SYN_N(c.CUST_N, 'age'), 68 + 9 * SYN_N(c.CUST_N, 'age'))
                WHEN 'RES_MOBILE' THEN 36 + 13 * SYN_N(c.CUST_N, 'age')
                WHEN 'SOHO' THEN 47 + 11 * SYN_N(c.CUST_N, 'age')
                ELSE 52 + 15 * SYN_N(c.CUST_N, 'age') END
              + IFF(c.BRAND = 'Floco', -10, 0)))) END AS AGE_AT_START,
       IFF(c.IS_ORGANIZATION, NULL, IFF(SYN_U(c.CUST_N, 'gender') < 0.515, 'F', 'M')) AS GENDER,
       -- Household size (INE 2021 average 2.5) drives mobile lines in family bundles.
       IFF(c.CUST_TYPE = 'RES_BUNDLE',
           CASE WHEN SYN_U(c.CUST_N, 'hh') < 0.22 THEN 1 WHEN SYN_U(c.CUST_N, 'hh') < 0.55 THEN 2
                WHEN SYN_U(c.CUST_N, 'hh') < 0.76 THEN 3 WHEN SYN_U(c.CUST_N, 'hh') < 0.93 THEN 4 ELSE 5 END,
           NULL) AS HOUSEHOLD_SIZE,
       -- IoT anchor accounts (utilities' smart meters, card terminals, fleets, alarms):
       -- ~1.8% of corporate customers, 3,000-9,000 M2M SIMs each, so M2M is ~7% of mobile
       -- accesses as in ANACOM (est.).
       c.CUST_TYPE = 'CORP' AND SYN_U(c.CUST_N, 'iot') < 0.018 AS IS_IOT_ANCHOR,
       -- Business size: lines per business customer, heavy tailed.
       CASE c.CUST_TYPE
         -- Calibrated so business lines are ~19% of SIMs excl. M2M (ANACOM: 18.6-19.2%).
         WHEN 'SOHO' THEN 1 + FLOOR(-LN(1 - SYN_U(c.CUST_N, 'size')) * 1.0)
         WHEN 'SME' THEN 2 + FLOOR(EXP(1.25 + 0.8 * SYN_N(c.CUST_N, 'size')))
         WHEN 'CORP' THEN IFF(IS_IOT_ANCHOR, 3000 + FLOOR(SYN_U(c.CUST_N, 'iotsize') * 5999),
                              25 + FLOOR(EXP(3.7 + 0.9 * SYN_N(c.CUST_N, 'size'))))
         WHEN 'PUB' THEN 20 + FLOOR(EXP(3.6 + 0.9 * SYN_N(c.CUST_N, 'size')))
       END AS BUSINESS_LINES,
       -- Latent behaviour (0..1) that later drives churn, payments and usage.
       LEAST(1, GREATEST(0, 0.45 + 0.18 * SYN_N(c.CUST_N, 'price')
             + IFF(c.CUST_TYPE = 'RES_PREPAID', 0.20, 0) + IFF(c.BRAND = 'Floco', 0.25, 0)
             - IFF(c.IS_ORGANIZATION, 0.15, 0))) AS PRICE_SENSITIVITY,
       LEAST(999, GREATEST(150, ROUND(690 + 110 * SYN_N(c.CUST_N, 'credit')
             - IFF(c.CUST_TYPE = 'RES_PREPAID', 60, 0) + IFF(c.IS_ORGANIZATION, 40, 0)))) AS CREDIT_SCORE,
       SYN_U(c.CUST_N, 'paylate') AS U_PAY_BEHAVIOUR,
       -- Payment method (est.): direct debit dominates postpaid in Portugal.
       CASE WHEN c.CUST_TYPE = 'RES_PREPAID' THEN 'SALDO'
            WHEN c.IS_ORGANIZATION THEN IFF(SYN_U(c.CUST_N, 'pm') < 0.62, 'DEBITO_DIRETO', 'TRANSFERENCIA')
            WHEN SYN_U(c.CUST_N, 'pm') < 0.68 THEN 'DEBITO_DIRETO'
            WHEN SYN_U(c.CUST_N, 'pm') < 0.88 THEN 'MULTIBANCO'
            WHEN SYN_U(c.CUST_N, 'pm') < 0.96 THEN 'MBWAY'
            ELSE 'CARTAO' END AS PAYMENT_METHOD,
       1 + MOD(ABS(HASH(c.CUST_N, 'cycle')), 4) AS BILL_CYCLE,   -- cycles bill on the 1st, 8th, 15th, 22nd
       -- Storyline flags.
       c.IS_NEW AND c.ACQ_DATE BETWEEN '2025-07-01' AND '2025-09-30' AND c.CUST_TYPE IN ('RES_MOBILE', 'RES_BUNDLE')
         AND SYN_U(c.CUST_N, 'subfraud') < 0.012 AS IS_SUBSCRIPTION_FRAUD,
       NOT c.IS_NEW AND c.CUST_TYPE IN ('RES_BUNDLE', 'RES_MOBILE') AND SYN_U(c.CUST_N, 'simswap') < 0.0004 AS IS_SIM_SWAP_VICTIM,
       c.CUST_TYPE IN ('SME', 'CORP') AND SYN_U(c.CUST_N, 'irsf') < 0.0009 AS IS_IRSF_VICTIM
        -- Data-quality defects are not part of the world: 02_world_93_data_quality.sql plans
        -- what SID records wrongly (W_DQ_PLAN), and the quality phase applies and logs it.
FROM branded c
JOIN W_PICK mp ON mp.LIST = IFF(c.IS_BUSINESS, 'MUNI_BUS', 'MUNI_RES') AND mp.B = SYN_B(c.CUST_N, 'muni')
-- A sign-up whose service would go live after the last day is an order still in progress,
-- which SID does not keep: it is not a customer yet.
WHERE NOT (c.IS_NEW AND c.ACQ_DATE > c.END_DATE);

ALTER TABLE W_CUSTOMER ADD COLUMN BIRTH_DATE DATE;
UPDATE W_CUSTOMER
SET BIRTH_DATE = DATEADD(day, -ROUND(AGE_AT_START * 365.25 + SYN_U(CUST_N, 'bday') * 364), START_DATE)
WHERE AGE_AT_START IS NOT NULL;

-- New customers sign up before they go live, and Black Friday stands out: its sign-ups
-- beat the average November weekday of the same year by at least 1.5x (SIBS: +79% spend).
SELECT CASE WHEN COUNT(*) = 0 OR COUNT_IF(DICOFRE IS NULL) > 0
              THEN 'CHECK FAILED (customers): ' || COUNT(*) || ' rows, ' || COUNT_IF(DICOFRE IS NULL) || ' without municipality'
            WHEN COUNT_IF(IS_NEW AND (SALE_DATE IS NULL OR SALE_DATE > ACQ_DATE)) > 0
              THEN 'CHECK FAILED (customers): ' || COUNT_IF(IS_NEW AND (SALE_DATE IS NULL OR SALE_DATE > ACQ_DATE)) || ' new customers live before signing up'
            WHEN COUNT_IF(ACQ_DATE > END_DATE) > 0
              THEN 'CHECK FAILED (customers): ' || COUNT_IF(ACQ_DATE > END_DATE) || ' customers go live after the last day'
            -- the sales calendar runs to the end: the final week sells as the weeks before it
            WHEN COUNT_IF(SALE_DATE BETWEEN DATEADD(day, -6, END_DATE) AND END_DATE AND CUST_TYPE = 'RES_PREPAID')
                 < 0.5 * COUNT_IF(SALE_DATE BETWEEN DATEADD(day, -34, END_DATE) AND DATEADD(day, -28, END_DATE) AND CUST_TYPE = 'RES_PREPAID')
              THEN 'CHECK FAILED (customers): prepaid sign-ups collapse in the final week'
            WHEN (SELECT MIN(BF_X) FROM (
                    SELECT YEAR(s.D) AS Y,
                           SUM(IFF(s.IS_BLACK_FRIDAY, s.N, 0)) / NULLIF(AVG(IFF(NOT s.IS_BLACK_FRIDAY AND s.DOW_OK, s.N, NULL)), 0) AS BF_X
                    FROM (SELECT sd.D, sd.IS_BLACK_FRIDAY, DAYOFWEEKISO(sd.D) < 6 AND MONTH(sd.D) = 11 AS DOW_OK, COUNT(c.CUST_N) AS N
                          FROM W_SALES_DAY sd LEFT JOIN W_CUSTOMER c ON c.SALE_DATE = sd.D
                          WHERE MONTH(sd.D) = 11 AND YEAR(sd.D) IN (2024, 2025) GROUP BY 1, 2, 3) s
                    GROUP BY 1)) < 1.5
              THEN 'CHECK FAILED (customers): Black Friday sign-ups are not a peak'
            WHEN COUNT_IF(ACQ_SOURCE = 'FLOCO_MARKET' AND (BRAND <> 'Floco' OR SALE_DATE < '2025-02-03' OR WON_FROM IS NULL)) > 0
              THEN 'CHECK FAILED (customers): Floco market wins off brand, before its launch or without the operator they left'
            ELSE 'customers OK: ' || COUNT(*) || ' (' || COUNT_IF(IS_BUSINESS) || ' business, ' || COUNT_IF(BRAND = 'Floco') || ' Floco, '
                 || COUNT_IF(ACQ_SOURCE = 'FLOCO_MARKET') || ' of them won from other operators); Black Friday 2025 sign-ups '
                 || COUNT_IF(SALE_DATE = '2025-11-28') || ' vs ' || ROUND(COUNT_IF(SALE_DATE BETWEEN '2025-11-03' AND '2025-11-21' AND DAYOFWEEKISO(SALE_DATE) < 6) / 15)
                 || ' on an early-November weekday' END
FROM W_CUSTOMER;
