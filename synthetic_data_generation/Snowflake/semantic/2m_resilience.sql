-- =============================================================================
-- Semantic layer: resilience by value (SV_NETWORK)
-- Where hardening the network keeps the most customers in service per euro: burying aerial fibre
-- cables, and longer battery autonomy at the radio sites that went dark when the mains failed.
--   Cables    a cable's yearly customer-hours at risk are its expected cuts (its length times the
--             plant's cut rate for its kind and medium, per kilometre and year) times the customers
--             behind it today (traced on the plant as 2b_incidents.sql does) times the mean repair
--             time of its kind. Storms do not fall where they fell before (a municipality's cut rate
--             in one year says almost nothing about the next), so the ranking reads exposure, not
--             history, and FCT_RESILIENCE_BACKTEST grades it on the latest year against a ranking
--             by the cuts before it. Burying an aerial cable lowers its rate to the plant's
--             underground rate for the same kind.
--   Sites     a site's battery autonomy is measured: the minutes from its mains-failure alarm to its
--             batteries-exhausted alarm, the same in every event. Its customer-hours at risk are
--             the hours it was dark in the events of the data, a year, times the customers around
--             it, as Capex by value counts them: SID records the mobile lines each outage took
--             down, not every line a site serves. Four more hours of battery would have kept it
--             up for up to four of those hours.
--   Value     one ranking across both, by euros per customer-hour kept in service a year; the
--             outage credits each avoids (Lei 16/2022, art. 129.º) are shown beside it.
-- The costs are estimates (RESILIENCE_INFO lists them), and the customer-hours are scenarios, not
-- savings: they assume the next years' storms and blackouts are like those in the data.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- RESILIENCE_CABLE_CUT: one row per cut cable and customer behind it when it was cut, with the
-- hours the cut lasted (to the end of the data when not yet repaired) and the outage credit the
-- customer got for it; an intermediate of FCT_RESILIENCE_ASSET and FCT_RESILIENCE_BACKTEST.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.RESILIENCE_CABLE_CUT (
    CABLE_ID     NUMBER(38,0) NOT NULL COMMENT 'Fibre cable (FCT_FIBRE_CABLE)',
    PROBLEM_ID   NUMBER(38,0) NOT NULL COMMENT 'Service problem of the cut (FCT_INCIDENT)',
    CUSTOMER_ID  NUMBER(38,0) NOT NULL COMMENT 'Customer behind the cable when it was cut',
    CUT_DATE     DATE         NOT NULL,
    HOURS        FLOAT        NOT NULL COMMENT 'Hours from the cut to the repair, or to the end of the data',
    CREDIT_EUR   NUMBER(12,2) NOT NULL COMMENT 'Outage credit of the customer for the problem, counted on one of its cut cables only',
    CONSTRAINT PK_RESILIENCE_CABLE_CUT PRIMARY KEY (CABLE_ID, PROBLEM_ID, CUSTOMER_ID) RELY
) COMMENT = 'Resilience by value: the customers behind each cut cable, the hours and the credits'
AS
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), cut_box AS (
    SELECT DISTINCT cc.CABLE_ID, cc.PROBLEM_ID, cc.CUT_TS, cc.CUT_DATE,
           COALESCE(cc.REPAIR_HOURS, DATEDIFF(hour, cc.CUT_TS, cal.DATA_END)) AS HOURS,
           IFF(cc.CABLE_KIND = 'Distribuição', fc.TERMINATION_BOX_CODE, d.TERMINATION_BOX_CODE) AS BOX_CODE
    FROM SID_ANALYTICS.SEMANTIC.FCT_CABLE_CUT cc
    JOIN SID_ANALYTICS.SEMANTIC.FCT_FIBRE_CABLE fc ON fc.CABLE_ID = cc.CABLE_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_FIBRE_CABLE d
      ON cc.CABLE_KIND = 'Alimentação' AND d.CABLE_KIND = 'Distribuição' AND d.CABINET_CODE = fc.CABINET_CODE
    CROSS JOIN cal
), behind AS (
    SELECT b.CABLE_ID, b.PROBLEM_ID, dv.CUSTOMER_ID, MIN(b.CUT_DATE) AS CUT_DATE, MAX(b.HOURS) AS HOURS
    FROM cut_box b
    JOIN SID_ANALYTICS.COMMON.ROOT_ENTITY re ON re.ID = b.BOX_CODE
    JOIN SID_CORE.RESOURCE.RESOURCE_RELATIONSHIP rr
      ON rr.TYPE = 'Ligado à caixa de terminação' AND rr.RESOURCE2_ID = re.ROOT_ENTITY_ID
     AND rr.VALID_FOR_START_DATE_TIME <= b.CUT_TS AND (rr.VALID_FOR_END_DATE_TIME IS NULL OR rr.VALID_FOR_END_DATE_TIME > b.CUT_TS)
    JOIN SID_ANALYTICS.SEMANTIC.FCT_DEVICE dv ON dv.DEVICE_ID = rr.RESOURCE_ID
    WHERE dv.CUSTOMER_ID IS NOT NULL
    GROUP BY 1, 2, 3
), credited AS (
    SELECT PROBLEM_ID, CUSTOMER_ID, SUM(AMOUNT_EUR) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_SERVICE_CREDIT
    WHERE CREDIT_KIND = 'Indisponibilidade' AND PROBLEM_ID IS NOT NULL AND CUSTOMER_ID IS NOT NULL
    GROUP BY 1, 2
)
SELECT b.CABLE_ID, b.PROBLEM_ID, b.CUSTOMER_ID, b.CUT_DATE, b.HOURS,
       -- a customer behind several cut cables of one problem was credited once: the credit goes to the longest cut
       IFF(ROW_NUMBER() OVER (PARTITION BY b.PROBLEM_ID, b.CUSTOMER_ID ORDER BY b.HOURS DESC, b.CABLE_ID) = 1, COALESCE(c.EUR, 0), 0)
FROM behind b
LEFT JOIN credited c ON c.PROBLEM_ID = b.PROBLEM_ID AND c.CUSTOMER_ID = b.CUSTOMER_ID;

-- -----------------------------------------------------------------------------
-- FCT_SITE_BLACKOUT: one row per radio site and event in which its mains failed: when the mains
-- went, when its batteries ran out (its autonomy) and how long it was dark.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SITE_BLACKOUT (
    SITE_ID              NUMBER(38,0)  NOT NULL COMMENT 'Radio site (DIM_SITE)',
    EVENT                VARCHAR       NOT NULL COMMENT 'Event that cut the mains: the Iberian blackout, a storm or a fire',
    EVENT_KIND           VARCHAR       NOT NULL COMMENT 'Apagão, Tempestade or Incêndio',
    MAINS_FAILED_TS      TIMESTAMP_NTZ NOT NULL COMMENT 'The site''s mains-failure alarm',
    MAINS_BACK_TS        TIMESTAMP_NTZ COMMENT 'When the mains came back (the alarm cleared)',
    BATTERY_EMPTY_TS     TIMESTAMP_NTZ COMMENT 'Its batteries-exhausted alarm, when the site went dark; NULL when it held out',
    AUTONOMY_MINUTES     NUMBER(6,0)   COMMENT 'Minutes the batteries kept the site on air (measured when it went dark)',
    WENT_DARK            BOOLEAN       NOT NULL COMMENT 'The batteries ran out before the mains came back',
    DARK_MINUTES         NUMBER(8,0)   NOT NULL COMMENT 'Minutes off air after the batteries ran out',
    MAINS_OUT_MINUTES    NUMBER(8,0)   COMMENT 'Minutes without mains',
    CONSTRAINT PK_FCT_SITE_BLACKOUT PRIMARY KEY (SITE_ID, EVENT) RELY
) COMMENT = 'Resilience by value: each radio site''s mains failures, its battery autonomy and how long it was dark'
AS
WITH mains AS (
    SELECT SITE_ID, EVENT, MIN(EVENT_KIND) AS EVENT_KIND, MIN(RAISED_TS) AS MAINS_TS, MAX(CLEARED_TS) AS BACK_TS
    FROM SID_ANALYTICS.SEMANTIC.FCT_NETWORK_ALARM WHERE IS_POWER_FAILURE AND EVENT IS NOT NULL GROUP BY 1, 2
), dark AS (
    SELECT SITE_ID, EVENT, MIN(RAISED_TS) AS DARK_TS, MAX(CLEARED_TS) AS UP_TS
    FROM SID_ANALYTICS.SEMANTIC.FCT_NETWORK_ALARM WHERE SPECIFIC_PROBLEM ILIKE '%baterias esgotadas%' AND EVENT IS NOT NULL GROUP BY 1, 2
)
SELECT m.SITE_ID, m.EVENT, m.EVENT_KIND, m.MAINS_TS, m.BACK_TS, d.DARK_TS, DATEDIFF(minute, m.MAINS_TS, d.DARK_TS),
       d.SITE_ID IS NOT NULL, COALESCE(DATEDIFF(minute, d.DARK_TS, d.UP_TS), 0), DATEDIFF(minute, m.MAINS_TS, m.BACK_TS)
FROM mains m LEFT JOIN dark d ON d.SITE_ID = m.SITE_ID AND d.EVENT = m.EVENT;

-- -----------------------------------------------------------------------------
-- RESILIENCE_RATE: the plant's cuts per kilometre and year by cable kind and medium, and the mean
-- repair hours of each kind, before the latest year (for the back-test) and over all the data.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.RESILIENCE_RATE (
    CABLE_KIND        VARCHAR NOT NULL COMMENT 'Alimentação (feeder) or Distribuição',
    MEDIUM            VARCHAR NOT NULL COMMENT 'Aéreo, Fachada or Subterrâneo',
    WINDOW            VARCHAR NOT NULL COMMENT 'Antes do teste (before the latest year) or Tudo (all the data)',
    KM                FLOAT   NOT NULL COMMENT 'Kilometres of cable',
    CUTS              NUMBER(9,0) NOT NULL,
    CUTS_PER_KM_YEAR  FLOAT   NOT NULL,
    MEAN_REPAIR_HOURS FLOAT   NOT NULL COMMENT 'Mean hours from cut to repair for the kind, every medium together',
    CONSTRAINT PK_RESILIENCE_RATE PRIMARY KEY (CABLE_KIND, MEDIUM, WINDOW) RELY
) COMMENT = 'Resilience by value: the plant''s cut rates by cable kind and medium, and its repair times'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS DATA_START, MAX(SNAPSHOT_DATE) AS DATA_END, DATE_TRUNC(year, MAX(SNAPSHOT_DATE)) AS TEST_FROM
    FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), w AS (
    SELECT 'Antes do teste' AS WINDOW, cal.DATA_START AS F, cal.TEST_FROM AS T FROM cal
    UNION ALL SELECT 'Tudo', cal.DATA_START, DATEADD(day, 1, cal.DATA_END) FROM cal
), km AS (
    SELECT CABLE_KIND, MEDIUM, SUM(LENGTH_M) / 1000 AS KM FROM SID_ANALYTICS.SEMANTIC.FCT_FIBRE_CABLE GROUP BY 1, 2
), cuts AS (
    SELECT w.WINDOW, c.CABLE_KIND, c.MEDIUM, COUNT(DISTINCT c.CABLE_ID || '-' || c.PROBLEM_ID) AS CUTS
    FROM SID_ANALYTICS.SEMANTIC.FCT_CABLE_CUT c JOIN w ON c.CUT_DATE >= w.F AND c.CUT_DATE < w.T GROUP BY 1, 2, 3
), rep AS (
    SELECT w.WINDOW, c.CABLE_KIND, AVG(COALESCE(c.REPAIR_HOURS, DATEDIFF(hour, c.CUT_TS, cal.DATA_END))) AS H
    FROM SID_ANALYTICS.SEMANTIC.FCT_CABLE_CUT c JOIN w ON c.CUT_DATE >= w.F AND c.CUT_DATE < w.T CROSS JOIN cal GROUP BY 1, 2
)
SELECT k.CABLE_KIND, k.MEDIUM, w.WINDOW, k.KM, COALESCE(c.CUTS, 0), COALESCE(c.CUTS, 0) / k.KM / (DATEDIFF(day, w.F, w.T) / 365.25), r.H
FROM km k CROSS JOIN w
LEFT JOIN cuts c ON c.WINDOW = w.WINDOW AND c.CABLE_KIND = k.CABLE_KIND AND c.MEDIUM = k.MEDIUM
JOIN rep r ON r.WINDOW = w.WINDOW AND r.CABLE_KIND = k.CABLE_KIND;

-- -----------------------------------------------------------------------------
-- RESILIENCE_CABLE_BEHIND: the customers behind every cable at the end of the data and at the start
-- of the latest year (a distribution cable's termination box; every box of a feeder's cabinet).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.RESILIENCE_CABLE_BEHIND (
    CABLE_ID          NUMBER(38,0) NOT NULL COMMENT 'Fibre cable (FCT_FIBRE_CABLE)',
    CUSTOMERS_NOW     NUMBER(9,0)  NOT NULL COMMENT 'Customers behind it at the end of the data',
    CUSTOMERS_AT_TEST NUMBER(9,0)  NOT NULL COMMENT 'Customers behind it on the first day of the latest year',
    CONSTRAINT PK_RESILIENCE_CABLE_BEHIND PRIMARY KEY (CABLE_ID) RELY
) COMMENT = 'Resilience by value: the customers behind every fibre cable, now and at the start of the latest year'
AS
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE)::TIMESTAMP_NTZ AS NOW_TS, DATE_TRUNC(year, MAX(SNAPSHOT_DATE))::TIMESTAMP_NTZ AS TEST_TS FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), box AS (
    SELECT re.ID AS BOX_CODE,
           COUNT(DISTINCT IFF(rr.VALID_FOR_START_DATE_TIME <= cal.NOW_TS AND (rr.VALID_FOR_END_DATE_TIME IS NULL OR rr.VALID_FOR_END_DATE_TIME > cal.NOW_TS), dv.CUSTOMER_ID, NULL)) AS NOW_N,
           COUNT(DISTINCT IFF(rr.VALID_FOR_START_DATE_TIME <= cal.TEST_TS AND (rr.VALID_FOR_END_DATE_TIME IS NULL OR rr.VALID_FOR_END_DATE_TIME > cal.TEST_TS), dv.CUSTOMER_ID, NULL)) AS TEST_N
    FROM SID_CORE.RESOURCE.RESOURCE_RELATIONSHIP rr
    JOIN SID_ANALYTICS.COMMON.ROOT_ENTITY re ON re.ROOT_ENTITY_ID = rr.RESOURCE2_ID
    JOIN SID_ANALYTICS.SEMANTIC.FCT_DEVICE dv ON dv.DEVICE_ID = rr.RESOURCE_ID
    CROSS JOIN cal
    WHERE rr.TYPE = 'Ligado à caixa de terminação' AND dv.CUSTOMER_ID IS NOT NULL
    GROUP BY 1
), cabinet AS (
    SELECT f.CABINET_CODE, SUM(b.NOW_N) AS NOW_N, SUM(b.TEST_N) AS TEST_N
    FROM SID_ANALYTICS.SEMANTIC.FCT_FIBRE_CABLE f JOIN box b ON b.BOX_CODE = f.TERMINATION_BOX_CODE
    WHERE f.CABLE_KIND = 'Distribuição' GROUP BY 1
)
SELECT f.CABLE_ID, COALESCE(IFF(f.CABLE_KIND = 'Distribuição', b.NOW_N, k.NOW_N), 0), COALESCE(IFF(f.CABLE_KIND = 'Distribuição', b.TEST_N, k.TEST_N), 0)
FROM SID_ANALYTICS.SEMANTIC.FCT_FIBRE_CABLE f
LEFT JOIN box b ON f.CABLE_KIND = 'Distribuição' AND b.BOX_CODE = f.TERMINATION_BOX_CODE
LEFT JOIN cabinet k ON f.CABLE_KIND = 'Alimentação' AND k.CABINET_CODE = f.CABINET_CODE;

-- -----------------------------------------------------------------------------
-- RESILIENCE_INFO: the assumptions and one row of results. The costs are estimates, to replace
-- with the network team's own: burying a cable in micro-trench or duct, per metre; a battery
-- extension of four hours for a macro site.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.RESILIENCE_INFO (
    DATA_FROM                   DATE    NOT NULL COMMENT 'First day of the data',
    DATA_TO                     DATE    NOT NULL COMMENT 'Last day of the data',
    YEARS                       FLOAT   NOT NULL COMMENT 'Years of data the losses are annualised over',
    TEST_FROM                   DATE    NOT NULL COMMENT 'First day of the latest year, the back-test''s',
    BURY_DISTRIBUTION_EUR_M     NUMBER(8,2) NOT NULL COMMENT 'Cost of burying a distribution cable, per metre (estimate)',
    BURY_FEEDER_EUR_M           NUMBER(8,2) NOT NULL COMMENT 'Cost of burying a feeder cable, per metre (estimate)',
    BATTERY_EUR_SITE            NUMBER(10,2) NOT NULL COMMENT 'Cost of four more hours of battery at a site (estimate)',
    BATTERY_EXTRA_MINUTES       NUMBER(5,0) NOT NULL COMMENT 'The extra autonomy: 240 minutes',
    CONSTRAINT PK_RESILIENCE_INFO PRIMARY KEY (DATA_FROM) RELY
) COMMENT = 'Resilience by value: the period and the cost assumptions'
AS
SELECT MIN(MONTH_START), MAX(SNAPSHOT_DATE), DATEDIFF(day, MIN(MONTH_START), MAX(SNAPSHOT_DATE)) / 365.25, DATE_TRUNC(year, MAX(SNAPSHOT_DATE)),
       40, 70, 6000, 240
FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH;

-- -----------------------------------------------------------------------------
-- FCT_RESILIENCE_ASSET: every fibre cable and every radio site whose mains failed, with what it has
-- cost so far, the customer-hours it puts at risk each year, its hardening option, what that costs
-- and keeps in service, and its rank by euros per customer-hour kept a year.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_RESILIENCE_ASSET (
    ASSET_ID                 NUMBER(38,0) NOT NULL COMMENT 'Cable (FCT_FIBRE_CABLE) or site (DIM_SITE) ID',
    ASSET_KIND               VARCHAR      NOT NULL COMMENT 'Cabo de alimentação (feeder), Cabo de distribuição or Site rádio',
    ASSET_CODE               VARCHAR      NOT NULL COMMENT 'Cable or site code',
    OLT_CODE                 VARCHAR      COMMENT 'OLT a cable belongs to',
    DISTRICT                 VARCHAR      COMMENT 'District',
    MUNICIPALITY             VARCHAR      COMMENT 'Municipality',
    LATITUDE                 FLOAT        COMMENT 'Street cabinet of a cable, or the site',
    LONGITUDE                FLOAT,
    MEDIUM                   VARCHAR      COMMENT 'Aéreo, Fachada or Subterrâneo for a cable',
    INFRASTRUCTURE_OWNER     VARCHAR      COMMENT 'Whose poles or ducts a cable runs on',
    LENGTH_M                 NUMBER(9,0)  COMMENT 'Cable length, metres',
    BATTERY_AUTONOMY_MINUTES NUMBER(6,0)  COMMENT 'A site''s measured battery autonomy',
    CUSTOMERS                NUMBER(9,0)  NOT NULL COMMENT 'Customers behind a cable at the end of the data, or around a site',
    FAILURES                 NUMBER(6,0)  NOT NULL COMMENT 'Cuts of a cable, or events a site went dark in, over the data',
    HOURS_DOWN               FLOAT        NOT NULL COMMENT 'Hours those failures lasted, together',
    CUSTOMER_HOURS_LOST      FLOAT        NOT NULL COMMENT 'Customers times hours without service over the data (around a site: an estimate)',
    CREDITS_EUR              NUMBER(12,2) NOT NULL COMMENT 'Outage credits for those failures (cables)',
    EXPECTED_CUTS_YEAR       FLOAT        COMMENT 'A cable''s expected cuts a year at the plant''s rate for its kind and medium',
    AT_RISK_CUSTOMER_HOURS_YEAR FLOAT     NOT NULL COMMENT 'Customer-hours without service to expect a year',
    HARDENING                VARCHAR      NOT NULL COMMENT 'Enterrar (bury an aerial cable), Reforçar baterias (four more hours at a site) or Nenhuma',
    HARDENING_COST_EUR       NUMBER(12,2) NOT NULL COMMENT 'Its estimated cost',
    KEPT_CUSTOMER_HOURS_YEAR FLOAT        NOT NULL COMMENT 'Customer-hours a year it would keep in service',
    KEPT_CREDITS_EUR_YEAR    NUMBER(12,2) NOT NULL COMMENT 'Outage credits a year it would avoid, at the plant''s credits per customer-hour',
    EUR_PER_CUSTOMER_HOUR    FLOAT        COMMENT 'Cost per customer-hour kept a year: the ranking',
    VALUE_RANK               NUMBER(9,0)  COMMENT 'Rank by it, 1 the best value; NULL with no hardening',
    CUMULATIVE_COST_EUR      NUMBER(14,2) COMMENT 'Cost of hardening this asset and every better-ranked one',
    CONSTRAINT PK_FCT_RESILIENCE_ASSET PRIMARY KEY (ASSET_KIND, ASSET_ID) RELY
) COMMENT = 'Resilience by value: fibre cables and radio sites by the customer-hours they put at risk, their hardening and its value'
AS
WITH info AS (
    SELECT * FROM SID_ANALYTICS.SEMANTIC.RESILIENCE_INFO
), credit_rate AS (
    -- credits per customer-hour lost, over every cut of the data
    SELECT SUM(CREDIT_EUR) / NULLIF(SUM(HOURS), 0) AS EUR_PER_CH FROM SID_ANALYTICS.SEMANTIC.RESILIENCE_CABLE_CUT
), hist AS (
    SELECT CABLE_ID, COUNT(DISTINCT PROBLEM_ID) AS CUTS, SUM(HOURS) AS CH, SUM(CREDIT_EUR) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.RESILIENCE_CABLE_CUT GROUP BY 1
), hours AS (
    SELECT c.CABLE_ID, SUM(COALESCE(c.REPAIR_HOURS, 0)) AS H FROM SID_ANALYTICS.SEMANTIC.FCT_CABLE_CUT c GROUP BY 1
), cables AS (
    SELECT f.CABLE_ID AS ASSET_ID, IFF(f.CABLE_KIND = 'Alimentação', 'Cabo de alimentação', 'Cabo de distribuição') AS ASSET_KIND, f.CABLE_CODE AS ASSET_CODE,
           f.OLT_CODE, f.DISTRICT, f.MUNICIPALITY, f.CABINET_LATITUDE AS LATITUDE, f.CABINET_LONGITUDE AS LONGITUDE, f.MEDIUM, f.INFRASTRUCTURE_OWNER,
           f.LENGTH_M, NULL::NUMBER AS AUTONOMY, b.CUSTOMERS_NOW AS CUSTOMERS, COALESCE(h.CUTS, 0) AS FAILURES, COALESCE(hr.H, 0) AS HOURS_DOWN,
           COALESCE(h.CH, 0) AS CH_LOST, COALESCE(h.EUR, 0) AS EUR,
           r.CUTS_PER_KM_YEAR * f.LENGTH_M / 1000 AS EXP_CUTS,
           r.CUTS_PER_KM_YEAR * f.LENGTH_M / 1000 * b.CUSTOMERS_NOW * r.MEAN_REPAIR_HOURS AS AT_RISK,
           IFF(f.MEDIUM = 'Aéreo', 'Enterrar', 'Nenhuma') AS HARDENING,
           IFF(f.MEDIUM = 'Aéreo', f.LENGTH_M * IFF(f.CABLE_KIND = 'Alimentação', info.BURY_FEEDER_EUR_M, info.BURY_DISTRIBUTION_EUR_M), 0) AS COST,
           IFF(f.MEDIUM = 'Aéreo', GREATEST(1 - u.CUTS_PER_KM_YEAR / NULLIF(r.CUTS_PER_KM_YEAR, 0), 0), 0) * AT_RISK AS KEPT
    FROM SID_ANALYTICS.SEMANTIC.FCT_FIBRE_CABLE f
    JOIN SID_ANALYTICS.SEMANTIC.RESILIENCE_CABLE_BEHIND b ON b.CABLE_ID = f.CABLE_ID
    JOIN SID_ANALYTICS.SEMANTIC.RESILIENCE_RATE r ON r.CABLE_KIND = f.CABLE_KIND AND r.MEDIUM = f.MEDIUM AND r.WINDOW = 'Tudo'
    JOIN SID_ANALYTICS.SEMANTIC.RESILIENCE_RATE u ON u.CABLE_KIND = f.CABLE_KIND AND u.MEDIUM = 'Subterrâneo' AND u.WINDOW = 'Tudo'
    LEFT JOIN hist h ON h.CABLE_ID = f.CABLE_ID
    LEFT JOIN hours hr ON hr.CABLE_ID = f.CABLE_ID
    CROSS JOIN info
), site_customers AS (
    SELECT SITE_ID, CUSTOMERS_NEARBY FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_PRIORITY WHERE IS_LATEST_QUARTER
), sites AS (
    SELECT s.SITE_ID AS ASSET_ID, 'Site rádio' AS ASSET_KIND, s.SITE_CODE AS ASSET_CODE, NULL AS OLT_CODE, s.DISTRICT, s.MUNICIPALITY, s.LATITUDE, s.LONGITUDE,
           NULL AS MEDIUM, NULL AS INFRASTRUCTURE_OWNER, NULL::NUMBER AS LENGTH_M, MAX(b.AUTONOMY_MINUTES) AS AUTONOMY,
           ROUND(COALESCE(c.CUSTOMERS_NEARBY, 0)) AS CUSTOMERS, COUNT_IF(b.WENT_DARK) AS FAILURES, SUM(b.DARK_MINUTES) / 60 AS HOURS_DOWN,
           SUM(b.DARK_MINUTES) / 60 * COALESCE(c.CUSTOMERS_NEARBY, 0) AS CH_LOST, 0 AS EUR, NULL::FLOAT AS EXP_CUTS,
           SUM(b.DARK_MINUTES) / 60 * COALESCE(c.CUSTOMERS_NEARBY, 0) / info.YEARS AS AT_RISK,
           IFF(COUNT_IF(b.WENT_DARK) > 0, 'Reforçar baterias', 'Nenhuma') AS HARDENING,
           IFF(COUNT_IF(b.WENT_DARK) > 0, info.BATTERY_EUR_SITE, 0) AS COST,
           SUM(LEAST(b.DARK_MINUTES, info.BATTERY_EXTRA_MINUTES)) / 60 * COALESCE(c.CUSTOMERS_NEARBY, 0) / info.YEARS AS KEPT
    FROM SID_ANALYTICS.SEMANTIC.DIM_SITE s
    JOIN SID_ANALYTICS.SEMANTIC.FCT_SITE_BLACKOUT b ON b.SITE_ID = s.SITE_ID
    LEFT JOIN site_customers c ON c.SITE_ID = s.SITE_ID
    CROSS JOIN info
    GROUP BY s.SITE_ID, s.SITE_CODE, s.DISTRICT, s.MUNICIPALITY, s.LATITUDE, s.LONGITUDE, c.CUSTOMERS_NEARBY,
             info.YEARS, info.BATTERY_EUR_SITE, info.BATTERY_EXTRA_MINUTES
), a AS (
    SELECT * FROM cables UNION ALL SELECT * FROM sites
), ranked AS (
    SELECT a.*, IFF(a.HARDENING <> 'Nenhuma' AND a.KEPT > 0, a.COST / a.KEPT, NULL) AS EUR_PER_CH,
           IFF(EUR_PER_CH IS NULL, NULL, ROW_NUMBER() OVER (PARTITION BY EUR_PER_CH IS NULL ORDER BY EUR_PER_CH, a.ASSET_KIND, a.ASSET_ID)) AS RNK
    FROM a
)
-- an asset with no customers behind or around it keeps nothing in service: no hardening proposed
SELECT r.ASSET_ID, r.ASSET_KIND, r.ASSET_CODE, r.OLT_CODE, r.DISTRICT, r.MUNICIPALITY, r.LATITUDE, r.LONGITUDE, r.MEDIUM, r.INFRASTRUCTURE_OWNER,
       r.LENGTH_M, r.AUTONOMY, r.CUSTOMERS, r.FAILURES, r.HOURS_DOWN, r.CH_LOST, r.EUR, r.EXP_CUTS, r.AT_RISK,
       IFF(r.KEPT > 0, r.HARDENING, 'Nenhuma'), IFF(r.KEPT > 0, r.COST, 0), r.KEPT,
       ROUND(r.KEPT * cr.EUR_PER_CH, 2), r.EUR_PER_CH, r.RNK,
       IFF(r.RNK IS NULL, NULL, SUM(r.COST) OVER (PARTITION BY r.RNK IS NULL ORDER BY r.RNK ROWS UNBOUNDED PRECEDING))
FROM ranked r CROSS JOIN credit_rate cr
ORDER BY r.ASSET_KIND, r.DISTRICT;

-- -----------------------------------------------------------------------------
-- FCT_RESILIENCE_BACKTEST: was exposure the right thing to rank by? The aerial cables (those that
-- could be buried), ranked before the latest year by exposure per metre (the plant's rate for their
-- kind before that year times their customers at its start and the mean repair hours) and by the
-- customer-hours they had lost before it (ties in a fixed random order): the share of the latest
-- year's customer-hours lost on those cables that each ranking held in its first share of kilometres.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_RESILIENCE_BACKTEST (
    RANKING      VARCHAR     NOT NULL COMMENT 'Exposição (exposure per metre), Histórico (customer-hours lost before) or Ao acaso (a fixed random order)',
    PCT_KM       NUMBER(3,0) NOT NULL COMMENT 'Share of the aerial cables'' kilometres, ranked first, %',
    PCT_LOST     FLOAT       NOT NULL COMMENT 'Share of the latest year''s customer-hours lost on aerial cables that those kilometres held, %',
    CONSTRAINT PK_FCT_RESILIENCE_BACKTEST PRIMARY KEY (RANKING, PCT_KM) RELY
) COMMENT = 'Resilience by value: the exposure ranking graded on the latest year against a ranking by the cuts before it'
AS
WITH info AS (SELECT TEST_FROM FROM SID_ANALYTICS.SEMANTIC.RESILIENCE_INFO), k AS (
    SELECT c.CABLE_ID,
           SUM(IFF(c.CUT_DATE < info.TEST_FROM, c.HOURS, 0)) AS BEFORE_CH, SUM(IFF(c.CUT_DATE >= info.TEST_FROM, c.HOURS, 0)) AS TEST_CH
    FROM SID_ANALYTICS.SEMANTIC.RESILIENCE_CABLE_CUT c CROSS JOIN info GROUP BY 1
), s AS (
    SELECT f.CABLE_ID, f.LENGTH_M, COALESCE(k.TEST_CH, 0) AS TEST_CH,
           r.CUTS_PER_KM_YEAR * b.CUSTOMERS_AT_TEST * r.MEAN_REPAIR_HOURS AS EXPOSURE_PER_KM,
           COALESCE(k.BEFORE_CH, 0) / f.LENGTH_M AS BEFORE_PER_M, ABS(HASH(f.CABLE_ID, 'resilience-random')) AS RND
    FROM SID_ANALYTICS.SEMANTIC.FCT_FIBRE_CABLE f
    JOIN SID_ANALYTICS.SEMANTIC.RESILIENCE_CABLE_BEHIND b ON b.CABLE_ID = f.CABLE_ID
    JOIN SID_ANALYTICS.SEMANTIC.RESILIENCE_RATE r ON r.CABLE_KIND = f.CABLE_KIND AND r.MEDIUM = f.MEDIUM AND r.WINDOW = 'Antes do teste'
    LEFT JOIN k ON k.CABLE_ID = f.CABLE_ID
    WHERE f.MEDIUM = 'Aéreo' AND f.LENGTH_M > 0
), x AS (
    SELECT 'Exposição' AS RANKING, LENGTH_M, TEST_CH, ROW_NUMBER() OVER (ORDER BY EXPOSURE_PER_KM DESC, RND) AS RN FROM s
    UNION ALL SELECT 'Histórico', LENGTH_M, TEST_CH, ROW_NUMBER() OVER (ORDER BY BEFORE_PER_M DESC, RND) FROM s
    UNION ALL SELECT 'Ao acaso', LENGTH_M, TEST_CH, ROW_NUMBER() OVER (ORDER BY RND) FROM s
), c AS (
    SELECT RANKING, TEST_CH, CEIL(100 * SUM(LENGTH_M) OVER (PARTITION BY RANKING ORDER BY RN ROWS UNBOUNDED PRECEDING)
                                 / SUM(LENGTH_M) OVER (PARTITION BY RANKING)) AS PCT
    FROM x
), p AS (
    SELECT RANKING, PCT, SUM(TEST_CH) AS CH FROM c GROUP BY 1, 2
)
SELECT RANKING, PCT, 100 * SUM(CH) OVER (PARTITION BY RANKING ORDER BY PCT) / NULLIF(SUM(CH) OVER (PARTITION BY RANKING), 0)
FROM p;

-- -----------------------------------------------------------------------------
-- FCT_RESILIENCE_CURVE: what each budget buys: the assets ranked by value, hardened in that order,
-- at every €250,000 up to €25 million: their cost, the customer-hours a year they keep in service
-- and the credits they avoid, cables and sites apart.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_RESILIENCE_CURVE (
    BUDGET_EUR                NUMBER(12,0) NOT NULL COMMENT 'Budget, in steps of €250,000',
    ASSETS                    NUMBER(9,0)  NOT NULL COMMENT 'Assets it hardens, best value first',
    CABLES                    NUMBER(9,0)  NOT NULL COMMENT 'Of which aerial cables buried',
    SITES                     NUMBER(9,0)  NOT NULL COMMENT 'Of which sites given four more hours of battery',
    COST_EUR                  NUMBER(14,2) NOT NULL COMMENT 'What they cost, within the budget',
    KEPT_CUSTOMER_HOURS_YEAR  FLOAT        NOT NULL COMMENT 'Customer-hours a year they keep in service',
    KEPT_CREDITS_EUR_YEAR     NUMBER(12,2) NOT NULL COMMENT 'Outage credits a year they avoid',
    CONSTRAINT PK_FCT_RESILIENCE_CURVE PRIMARY KEY (BUDGET_EUR) RELY
) COMMENT = 'Resilience by value: what each budget buys, hardening the best-value assets first'
AS
WITH b AS (SELECT 250000 * ROW_NUMBER() OVER (ORDER BY SEQ4()) AS BUDGET FROM TABLE(GENERATOR(ROWCOUNT => 100)))
SELECT b.BUDGET, COUNT(a.ASSET_ID), COUNT_IF(a.ASSET_KIND <> 'Site rádio'), COUNT_IF(a.ASSET_KIND = 'Site rádio'),
       COALESCE(SUM(a.HARDENING_COST_EUR), 0), COALESCE(SUM(a.KEPT_CUSTOMER_HOURS_YEAR), 0), COALESCE(SUM(a.KEPT_CREDITS_EUR_YEAR), 0)
FROM b LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_RESILIENCE_ASSET a ON a.VALUE_RANK IS NOT NULL AND a.CUMULATIVE_COST_EUR <= b.BUDGET
GROUP BY b.BUDGET;

-- -----------------------------------------------------------------------------
-- FCT_BATTERY_SCENARIO: the events again, with every site that went dark given 1, 2, 4 or 8 more
-- hours of battery: how many would still have gone dark, and the dark site-hours and customer-hours
-- around them that would have been kept.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_BATTERY_SCENARIO (
    EXTRA_HOURS            NUMBER(2,0)  NOT NULL COMMENT 'Hours of battery added at every site',
    EVENT                  VARCHAR      NOT NULL COMMENT 'Event that cut the mains',
    EVENT_KIND             VARCHAR      NOT NULL,
    SITES_ON_BATTERY       NUMBER(6,0)  NOT NULL COMMENT 'Sites whose mains failed',
    SITES_DARK             NUMBER(6,0)  NOT NULL COMMENT 'Sites that went dark, as it happened',
    SITES_STILL_DARK       NUMBER(6,0)  NOT NULL COMMENT 'Sites that would still have gone dark with the extra hours',
    DARK_SITE_HOURS        FLOAT        NOT NULL COMMENT 'Hours sites were dark, together, as it happened',
    KEPT_SITE_HOURS        FLOAT        NOT NULL COMMENT 'Of those, the hours the extra battery would have kept on air',
    KEPT_CUSTOMER_HOURS    FLOAT        NOT NULL COMMENT 'Those hours times the customers around each site',
    CONSTRAINT PK_FCT_BATTERY_SCENARIO PRIMARY KEY (EXTRA_HOURS, EVENT) RELY
) COMMENT = 'Resilience by value: what more battery at every site would have kept on air in each event'
AS
WITH c AS (
    SELECT SITE_ID, CUSTOMERS_NEARBY FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_PRIORITY WHERE IS_LATEST_QUARTER
), h AS (SELECT * FROM VALUES (1), (2), (4), (8) AS v (EXTRA_HOURS))
SELECT h.EXTRA_HOURS, b.EVENT, MIN(b.EVENT_KIND), COUNT(*), COUNT_IF(b.WENT_DARK), COUNT_IF(b.DARK_MINUTES > 60 * h.EXTRA_HOURS),
       SUM(b.DARK_MINUTES) / 60, SUM(LEAST(b.DARK_MINUTES, 60 * h.EXTRA_HOURS)) / 60,
       SUM(LEAST(b.DARK_MINUTES, 60 * h.EXTRA_HOURS) / 60 * COALESCE(c.CUSTOMERS_NEARBY, 0))
FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_BLACKOUT b CROSS JOIN h
LEFT JOIN c ON c.SITE_ID = b.SITE_ID
GROUP BY h.EXTRA_HOURS, b.EVENT;
