-- =============================================================================
-- Semantic layer: price position against rivals (SV_MARKET_PLAN)
-- The rivals' published prices for the offers comparable to ours, as the market survey records them: an
-- observed price holds until the next observation of the offer, or until a full survey no longer lists it.
-- A monitor: SnowTelco is dearer than every rival in every kind of offer, by a gap that has widened
-- since the end of 2024, when six rival offers were still cheaper than ours (V4).
-- Low-cost brands are compared with Floco, the main brands with the SnowTelco offer the survey names.
--   FCT_PRICE_POSITION_DAY  one row per rival offer and month end it was in force (the last day of the
--                           data for the month it ends in): its price, ours, the gap and the like-for-like
--                           prices per GB and per Mbit/s. It fills the months without a survey, which the
--                           observations alone leave empty (April and August 2025).
--   FCT_PRICE_CHANGE        one row per change of a rival offer's price: when, from what to what, and our
--                           price that day.
-- Prices include VAT, as published; ours is our comparable offer's list price with VAT on the day the rival's price was
-- observed.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_PRICE_POSITION_DAY: one row per rival offer and month end it was in force.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_PRICE_POSITION_DAY (
    OBSERVATION_ID      NUMBER(38,0) NOT NULL COMMENT 'The observation in force (FCT_COMPETITOR_PRICE)',
    AT_DATE             DATE         NOT NULL COMMENT 'Month end (the last day of the data for its month)',
    MONTH_START         DATE         NOT NULL COMMENT 'Its month',
    COMPETITOR          VARCHAR      NOT NULL COMMENT 'Rival group: DIGI, MEO, NOS, Vodafone or Lycamobile',
    BRAND               VARCHAR      NOT NULL COMMENT 'Rival brand, e.g. Uzo, Woo, Amigo, NOWO',
    IS_LOW_COST         BOOLEAN      NOT NULL COMMENT 'A low-cost brand (DIGI, NOWO, Uzo, Woo, Amigo, Lycamobile), compared with Floco',
    OFFER               VARCHAR      NOT NULL COMMENT 'Rival offer',
    OFFER_TYPE          VARCHAR      NOT NULL COMMENT 'Pacote 4P, Pacote 3P, Pacote 2P, Internet fixa, Móvel pós-pago or Móvel pré-pago',
    PRICE_EUR           NUMBER(8,2)  NOT NULL COMMENT 'Rival''s monthly price, VAT included',
    SNOWTELCO_PRICE_EUR NUMBER(8,2)  COMMENT 'Our comparable offer''s monthly list price, VAT included, on the day the rival''s price was observed; NULL before Floco launched',
    GAP_EUR             NUMBER(8,2)  COMMENT 'Ours less theirs, EUR a month: positive when we are dearer',
    GAP_PCT             NUMBER(7,4)  COMMENT 'The gap as a share of their price (a decimal)',
    DATA_GB             NUMBER(8,1)  COMMENT 'GB a month in the rival offer; NULL for unlimited or none',
    DOWNLOAD_MBPS       NUMBER(8,0)  COMMENT 'Download speed of the rival offer, Mbit/s',
    EUR_PER_GB          NUMBER(8,4)  COMMENT 'Rival price per GB a month',
    EUR_PER_MBPS        NUMBER(8,4)  COMMENT 'Rival price per Mbit/s',
    CONSTRAINT PK_FCT_PRICE_POSITION_DAY PRIMARY KEY (OBSERVATION_ID, AT_DATE) RELY
) COMMENT = 'Price position: each rival offer at each month end it was in force, its price against ours'
AS
WITH cal AS (
    SELECT MONTH_START, LEAST(LAST_DAY(MONTH_START), (SELECT MAX(SNAPSHOT_DATE) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)) AS AT_DATE FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
)
SELECT p.OBSERVATION_ID, c.AT_DATE, c.MONTH_START, p.COMPETITOR, p.BRAND, p.BRAND IN ('DIGI', 'NOWO', 'Uzo', 'Woo', 'Amigo', 'Lycamobile'), p.OFFER, p.OFFER_TYPE,
       p.PRICE_EUR, p.SNOWTELCO_PRICE_EUR, p.SNOWTELCO_PRICE_EUR - p.PRICE_EUR, ROUND((p.SNOWTELCO_PRICE_EUR - p.PRICE_EUR) / NULLIF(p.PRICE_EUR, 0), 4),
       p.DATA_GB, p.DOWNLOAD_MBPS, ROUND(p.PRICE_EUR / NULLIF(p.DATA_GB, 0), 4), ROUND(p.PRICE_EUR / NULLIF(p.DOWNLOAD_MBPS, 0), 4)
FROM SID_ANALYTICS.SEMANTIC.FCT_COMPETITOR_PRICE p
JOIN cal c ON c.AT_DATE >= p.VALID_FROM AND (p.VALID_TO IS NULL OR c.AT_DATE <= p.VALID_TO);

-- -----------------------------------------------------------------------------
-- FCT_PRICE_CHANGE: one row per change of a rival offer's price.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_PRICE_CHANGE (
    OBSERVATION_ID      NUMBER(38,0) NOT NULL COMMENT 'The observation with the new price (FCT_COMPETITOR_PRICE)',
    CHANGED_ON          DATE         NOT NULL COMMENT 'Day the new price took effect',
    MONTH_START         DATE         NOT NULL COMMENT 'Its month',
    COMPETITOR          VARCHAR      NOT NULL COMMENT 'Rival group',
    BRAND               VARCHAR      NOT NULL COMMENT 'Rival brand',
    OFFER               VARCHAR      NOT NULL COMMENT 'Rival offer',
    OFFER_TYPE          VARCHAR      NOT NULL COMMENT 'Kind of offer',
    PRICE_BEFORE_EUR    NUMBER(8,2)  NOT NULL COMMENT 'Price before, VAT included',
    PRICE_AFTER_EUR     NUMBER(8,2)  NOT NULL COMMENT 'Price after',
    CHANGE_EUR          NUMBER(8,2)  NOT NULL COMMENT 'After less before: negative for a cut',
    DIRECTION           VARCHAR      NOT NULL COMMENT 'Descida or Subida',
    SNOWTELCO_PRICE_EUR NUMBER(8,2)  COMMENT 'Our comparable price that day',
    CONSTRAINT PK_FCT_PRICE_CHANGE PRIMARY KEY (OBSERVATION_ID) RELY
) COMMENT = 'Price position: each change of a rival offer''s price'
AS
WITH o AS (
    SELECT p.*, LAG(p.PRICE_EUR) OVER (PARTITION BY p.COMPETITOR, p.BRAND, p.OFFER ORDER BY p.VALID_FROM, p.OBSERVATION_ID) AS PREV
    FROM SID_ANALYTICS.SEMANTIC.FCT_COMPETITOR_PRICE p
)
SELECT OBSERVATION_ID, VALID_FROM, DATE_TRUNC(month, VALID_FROM), COMPETITOR, BRAND, OFFER, OFFER_TYPE, PREV, PRICE_EUR, PRICE_EUR - PREV,
       IFF(PRICE_EUR < PREV, 'Descida', 'Subida'), SNOWTELCO_PRICE_EUR
FROM o
WHERE PREV IS NOT NULL AND PRICE_EUR <> PREV;
