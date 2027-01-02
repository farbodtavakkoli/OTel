-- =============================================================================
-- Semantic layer: roaming portfolio, the UK (SV_PRICING)
-- Since 2021 SnowTelco has kept the UK in roam-like-at-home with the EU (zone 1), though wholesale it is
-- outside the EU: EE charges us a flat rate per GB with no regulated cap, and the EU fair-use limit is the
-- only brake. Does the UK need a cap of its own, or a pass for the customers who are there most months?
-- And what does EE pay us for its own customers here, at the same rate?
--   FCT_UK_ROAMING_MONTH   by month: the lines in the UK, the data EE carried for them and what it cost,
--                          the fair-use surcharges billed, and what EE paid us for its customers here.
--   FCT_UK_ROAMING_LINE    by line and year: the months in the UK, its share of the data EE carried, what
--                          that cost and the surcharges it paid. SID records where a line roamed each
--                          month and its data for the month, not its data abroad: each month's GB from
--                          EE is spread over the lines in the UK by their data, which reads frequent
--                          roamers low (they stay longer than the others), so their figures are a floor.
--   FCT_UK_ROAMING_OPTION  by year: keeping the UK as it is, a UK cap of 5 or 10 GB a month, and a pass
--                          for the lines in the UK six months or more: what each saves or earns. Over a
--                          cap, customers react as they do to the fair-use alert: the share that paid a
--                          surcharge in the month of their alert pays, the rest stop using data.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_UK_ROAMING_LINE: by line and year, its use of the UK.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_UK_ROAMING_LINE (
    ACCESS_ID           NUMBER(38,0) NOT NULL COMMENT 'Mobile line (access)',
    CUSTOMER_ID         NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    YEAR                NUMBER(4,0)  NOT NULL COMMENT 'Year',
    UK_MONTHS           NUMBER(2,0)  NOT NULL COMMENT 'Months the line roamed in the UK',
    IS_FREQUENT         BOOLEAN      NOT NULL COMMENT 'In the UK six months or more of the year',
    UK_GB               NUMBER(12,3) NOT NULL COMMENT 'Its share of the data EE carried for our lines those months, GB (a floor for frequent roamers)',
    COST_EUR            NUMBER(12,2) NOT NULL COMMENT 'What that data cost at EE''s rate, EUR',
    MAX_MONTH_GB        NUMBER(12,3) NOT NULL COMMENT 'Its largest month in the UK, GB',
    GB_OVER_5           NUMBER(12,3) NOT NULL COMMENT 'GB above 5 GB in its UK months',
    GB_OVER_10          NUMBER(12,3) NOT NULL COMMENT 'GB above 10 GB in its UK months',
    SURCHARGE_EUR       NUMBER(12,2) NOT NULL COMMENT 'Fair-use surcharges it paid in the UK in those months, EUR before VAT',
    CONSTRAINT PK_FCT_UK_ROAMING_LINE PRIMARY KEY (ACCESS_ID, YEAR) RELY
) COMMENT = 'UK roaming: each line and year, its months in the UK, its share of the data EE carried, the cost and the surcharges'
AS
WITH ee AS (
    SELECT SERVICE_MONTH, GB_OUT, DATA_PAYABLE_EUR / NULLIF(GB_OUT, 0) AS RATE
    FROM SID_ANALYTICS.SEMANTIC.FCT_ROAMING_SETTLEMENT WHERE COUNTRY = 'Reino Unido'
), s AS (
    SELECT ACCESS_ID, USAGE_MONTH, SUM(AMOUNT_EUR) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE WHERE COUNTRY = 'Reino Unido' AND CHARGE_KIND_CODE = 'UP-SOBRETAXA-UE'
    GROUP BY 1, 2
), m AS (
    -- each line in the UK in a month EE has settled, with its share of the month's UK data, EE's GB that month spread by
    -- it, and the surcharges it paid in the UK that month
    SELECT u.ACCESS_ID, u.CUSTOMER_ID, u.MONTH_START,
           ee.GB_OUT * u.DATA_MB / NULLIF(SUM(u.DATA_MB) OVER (PARTITION BY u.MONTH_START), 0) AS GB, ee.RATE, COALESCE(s.EUR, 0) AS SURCHARGE
    FROM SID_ANALYTICS.SEMANTIC.FCT_LINE_USAGE_MONTH u
    JOIN ee ON ee.SERVICE_MONTH = u.MONTH_START
    LEFT JOIN s ON s.ACCESS_ID = u.ACCESS_ID AND s.USAGE_MONTH = u.MONTH_START
    WHERE u.ROAMING_COUNTRY = 'GB'
)
SELECT ACCESS_ID, ANY_VALUE(CUSTOMER_ID), YEAR(MONTH_START), COUNT(*), COUNT(*) >= 6, ROUND(SUM(GB), 3), ROUND(SUM(GB * RATE), 2),
       ROUND(MAX(GB), 3), ROUND(SUM(GREATEST(GB - 5, 0)), 3), ROUND(SUM(GREATEST(GB - 10, 0)), 3), SUM(SURCHARGE)
FROM m
GROUP BY ACCESS_ID, YEAR(MONTH_START);

-- -----------------------------------------------------------------------------
-- FCT_UK_ROAMING_MONTH: by month, the UK both ways.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_UK_ROAMING_MONTH (
    MONTH_START         DATE         NOT NULL COMMENT 'Month',
    LINE_MONTHS         NUMBER(9,0)  NOT NULL COMMENT 'Our lines that roamed in the UK',
    GB_OUT              NUMBER(12,2) NOT NULL COMMENT 'Data EE carried for them, GB',
    COST_EUR            NUMBER(12,2) NOT NULL COMMENT 'What EE charged us for it, EUR',
    SURCHARGED_GB       NUMBER(12,2) NOT NULL COMMENT 'Data above the fair-use limit our customers paid a surcharge on in the UK, GB',
    SURCHARGE_EUR       NUMBER(12,2) NOT NULL COMMENT 'Those surcharges, EUR before VAT',
    GB_IN               NUMBER(12,2) NOT NULL COMMENT 'Data EE''s customers used on our network, GB',
    EE_PAID_EUR         NUMBER(12,2) NOT NULL COMMENT 'What EE paid us for it, EUR',
    DATA_RATE_EUR       NUMBER(8,4)  COMMENT 'The rate per GB, the same both ways',
    CONSTRAINT PK_FCT_UK_ROAMING_MONTH PRIMARY KEY (MONTH_START) RELY
) COMMENT = 'UK roaming: by month, the data EE carried for our customers and its cost, the surcharges, and what EE paid us for its customers here'
AS
WITH s AS (
    SELECT USAGE_MONTH, SUM(DATA_MB) / 1024 AS GB, SUM(AMOUNT_EUR) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE WHERE COUNTRY = 'Reino Unido' AND CHARGE_KIND_CODE = 'UP-SOBRETAXA-UE'
    GROUP BY 1
), n AS (
    SELECT MONTH_START, COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.FCT_LINE_USAGE_MONTH WHERE ROAMING_COUNTRY = 'GB' GROUP BY 1
)
SELECT e.SERVICE_MONTH, COALESCE(n.N, 0), e.GB_OUT, e.DATA_PAYABLE_EUR, ROUND(COALESCE(s.GB, 0), 2), ROUND(COALESCE(s.EUR, 0), 2), e.GB_IN, e.DATA_RECEIVABLE_EUR, e.DATA_RATE_EUR
FROM SID_ANALYTICS.SEMANTIC.FCT_ROAMING_SETTLEMENT e
LEFT JOIN n ON n.MONTH_START = e.SERVICE_MONTH
LEFT JOIN s ON s.USAGE_MONTH = e.SERVICE_MONTH
WHERE e.COUNTRY = 'Reino Unido';

-- -----------------------------------------------------------------------------
-- FCT_UK_ROAMING_OPTION: by year, what each option for the UK saves or earns.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_UK_ROAMING_OPTION (
    YEAR                NUMBER(4,0)  NOT NULL COMMENT 'Year',
    OPTION_ORDER        NUMBER(1,0)  NOT NULL COMMENT '1 to 4',
    OPTION_CODE         VARCHAR      NOT NULL COMMENT 'MANTER, LIMITE_5GB, LIMITE_10GB or PASSE',
    OPTION_NAME         VARCHAR      NOT NULL COMMENT 'Manter como na UE, Limite de 5 GB por mês, Limite de 10 GB por mês, or Passe para quem está 6 meses ou mais',
    LINES               NUMBER(9,0)  NOT NULL COMMENT 'Lines it reaches',
    GB                  NUMBER(14,2) NOT NULL COMMENT 'The data it applies to, GB: all the UK data, the GB above the cap, or the frequent roamers'' data',
    COST_EUR            NUMBER(14,2) NOT NULL COMMENT 'What that data costs at EE''s rate, EUR',
    SAVED_EUR           NUMBER(14,2) NOT NULL COMMENT 'Wholesale cost saved: the GB above the cap of the customers who stop using data',
    EARNED_EUR          NUMBER(14,2) NOT NULL COMMENT 'Surcharges earned: the GB above the cap of the customers who pay, at the year''s rate',
    PRICE_TO_COVER_EUR  NUMBER(8,2)  COMMENT 'For the pass: the price a month that would cover what the frequent roamers'' data costs us',
    PAY_SHARE           NUMBER(6,4)  COMMENT 'Share of customers alerted at the fair-use limit who then paid a surcharge, the reaction a cap is assumed to get',
    CONSTRAINT PK_FCT_UK_ROAMING_OPTION PRIMARY KEY (YEAR, OPTION_CODE) RELY
) COMMENT = 'UK roaming: keeping the UK as in the EU, a UK cap of 5 or 10 GB a month, or a pass for frequent roamers, and what each saves or earns'
AS
WITH l AS (
    SELECT YEAR, COUNT(*) AS LINES, SUM(UK_GB) AS GB, SUM(COST_EUR) AS COST, SUM(SURCHARGE_EUR) AS SURCHARGE,
           COUNT_IF(GB_OVER_5 > 0) AS L5, SUM(GB_OVER_5) AS GB5, COUNT_IF(GB_OVER_10 > 0) AS L10, SUM(GB_OVER_10) AS GB10,
           COUNT_IF(IS_FREQUENT) AS LF, SUM(IFF(IS_FREQUENT, UK_GB, 0)) AS GBF, SUM(IFF(IS_FREQUENT, COST_EUR, 0)) AS COSTF, SUM(IFF(IS_FREQUENT, UK_MONTHS, 0)) AS MF
    FROM SID_ANALYTICS.SEMANTIC.FCT_UK_ROAMING_LINE GROUP BY 1
), r AS (
    SELECT YEAR(MONTH_START) AS YEAR, SUM(COST_EUR) / NULLIF(SUM(GB_OUT), 0) AS EE_RATE FROM SID_ANALYTICS.SEMANTIC.FCT_UK_ROAMING_MONTH GROUP BY 1
), a AS (
    -- how customers react at the fair-use limit: the share alerted in a month who paid a surcharge that month, and the rate
    SELECT YEAR(a.ALERT_MONTH) AS YEAR, COUNT(s.CUSTOMER_ID) / NULLIF(COUNT(*), 0) AS PAY_SHARE, MAX(a.RATE_MB) * 1024 AS RATE_GB
    FROM (SELECT CUSTOMER_ID, ALERT_MONTH, ANY_VALUE(SURCHARGE_EUR_PER_MB) AS RATE_MB FROM SID_ANALYTICS.SEMANTIC.FCT_ROAMING_ALERT
          WHERE ALERT_KIND = 'Limite de utilização razoável na UE' GROUP BY 1, 2) a
    LEFT JOIN (SELECT DISTINCT CUSTOMER_ID, USAGE_MONTH FROM SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE WHERE CHARGE_KIND_CODE = 'UP-SOBRETAXA-UE') s
      ON s.CUSTOMER_ID = a.CUSTOMER_ID AND s.USAGE_MONTH = a.ALERT_MONTH
    GROUP BY 1
)
SELECT l.YEAR, 1, 'MANTER', 'Manter como na UE', l.LINES, ROUND(l.GB, 2), ROUND(l.COST, 2), 0, ROUND(l.SURCHARGE, 2), NULL, NULL
FROM l
UNION ALL
SELECT l.YEAR, 2, 'LIMITE_5GB', 'Limite de 5 GB por mês', l.L5, ROUND(l.GB5, 2), ROUND(l.GB5 * r.EE_RATE, 2),
       ROUND(l.GB5 * (1 - a.PAY_SHARE) * r.EE_RATE, 2), ROUND(l.GB5 * a.PAY_SHARE * a.RATE_GB, 2), NULL, ROUND(a.PAY_SHARE, 4)
FROM l JOIN r ON r.YEAR = l.YEAR JOIN a ON a.YEAR = l.YEAR
UNION ALL
SELECT l.YEAR, 3, 'LIMITE_10GB', 'Limite de 10 GB por mês', l.L10, ROUND(l.GB10, 2), ROUND(l.GB10 * r.EE_RATE, 2),
       ROUND(l.GB10 * (1 - a.PAY_SHARE) * r.EE_RATE, 2), ROUND(l.GB10 * a.PAY_SHARE * a.RATE_GB, 2), NULL, ROUND(a.PAY_SHARE, 4)
FROM l JOIN r ON r.YEAR = l.YEAR JOIN a ON a.YEAR = l.YEAR
UNION ALL
SELECT l.YEAR, 4, 'PASSE', 'Passe para quem está 6 meses ou mais', l.LF, ROUND(l.GBF, 2), ROUND(l.COSTF, 2), 0, 0, ROUND(l.COSTF / NULLIF(l.MF, 0), 2), NULL
FROM l;
