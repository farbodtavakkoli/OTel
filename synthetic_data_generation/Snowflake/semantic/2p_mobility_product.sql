-- =============================================================================
-- Semantic layer: tourism and mobility, as a data product (SV_DATA_OFFICE)
-- What the network sees of visitors and crowds, made safe to share with tourism boards and
-- municipalities: no row is a person or a line, and no published cell is small.
--   Visitors  the foreign visitors on SnowTelco's network (FCT_ROAMING_VISITOR_DAY, from the
--             visitors' usage records, US-10) are sampled on 77 days over 10 months, so a month is
--             its average sampled day: visitor-site-days by district and home country (one visitor
--             seen at three sites counts three). A cell under 100 visitor-site-days on the average
--             day is not published on its own: the district's small countries of the month are
--             pooled as 'Outros países', published when the pool reaches 100 and holds at least two
--             countries, withheld otherwise. What is published and withheld adds up to the source.
--   Events    the crowds of the anomaly radar (FCT_ANOMALY_EVENT, category Multidão): the H3
--             hexagons (resolution 6) of the event's districts whose mobile traffic rose at least 25%
--             over its usual level on a day of the event, and the traffic above usual there. The
--             traffic is everyone's on SnowTelco's cells, subscribers and visitors alike.
--   Product   SID_PRODUCTS.MOBILITY holds what is shared, as dynamic tables refreshed daily from
--             these tables: the published cells, the event footprints, and the sampled days behind
--             an aggregation policy (a query must group at least five of them), ready to be shared.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_MOBILITY_MONTH: the average sampled day of each month, by district and home country, with
-- what is published. One row per country of a district and month, and one 'Outros países' row
-- where small countries are pooled.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_MOBILITY_MONTH (
    MONTH_START   DATE         NOT NULL COMMENT 'Month',
    DISTRICT      VARCHAR      NOT NULL COMMENT 'District of the sites',
    REGION        VARCHAR      COMMENT 'Region (NUTS II) of the district',
    HOME_COUNTRY  VARCHAR      NOT NULL COMMENT 'Country of the visitors'' operator, or Outros países for the small countries pooled',
    SAMPLE_DAYS   NUMBER(3,0)  NOT NULL COMMENT 'Days of the month the visitor data samples',
    COUNTRIES     NUMBER(3,0)  NOT NULL COMMENT 'Countries in the row: 1, or those pooled',
    AVG_DAY_VISITOR_SITE_DAYS NUMBER(12,1) NOT NULL COMMENT 'Visitor-site-days on the average sampled day',
    AVG_DAY_DATA_GB NUMBER(14,3) NOT NULL COMMENT 'Data the visitors used on the average sampled day, GB',
    AVG_DAY_VOICE_MINUTES NUMBER(14,1) NOT NULL COMMENT 'Voice minutes on the average sampled day',
    DISCLOSURE    VARCHAR      NOT NULL COMMENT 'Publicado (published), Agrupado (a small country, inside its district''s Outros países row) or Retido (withheld)',
    IS_PUBLISHED  BOOLEAN      NOT NULL COMMENT 'The row is in the data product',
    CONSTRAINT PK_FCT_MOBILITY_MONTH PRIMARY KEY (MONTH_START, DISTRICT, HOME_COUNTRY) RELY
) COMMENT = 'Tourism and mobility: foreign visitors on the average sampled day of each month, by district and home country, with small cells pooled or withheld'
AS
WITH days AS (
    SELECT MONTH_START, COUNT(DISTINCT VISIT_DATE) AS SAMPLE_DAYS FROM SID_ANALYTICS.SEMANTIC.FCT_ROAMING_VISITOR_DAY GROUP BY 1
), cell AS (
    SELECT v.MONTH_START, v.DISTRICT, v.HOME_COUNTRY, d.SAMPLE_DAYS,
           SUM(v.VISITOR_SITE_DAYS) / d.SAMPLE_DAYS AS VISITORS, SUM(v.DATA_GB) / d.SAMPLE_DAYS AS GB, SUM(v.VOICE_MINUTES) / d.SAMPLE_DAYS AS MINUTES
    FROM SID_ANALYTICS.SEMANTIC.FCT_ROAMING_VISITOR_DAY v JOIN days d ON d.MONTH_START = v.MONTH_START
    GROUP BY 1, 2, 3, 4
), pool AS (
    SELECT MONTH_START, DISTRICT, MIN(SAMPLE_DAYS) AS SAMPLE_DAYS, COUNT(*) AS COUNTRIES, SUM(VISITORS) AS VISITORS, SUM(GB) AS GB, SUM(MINUTES) AS MINUTES
    FROM cell WHERE VISITORS < 100 GROUP BY 1, 2
)
SELECT c.MONTH_START, c.DISTRICT, dd.REGION, c.HOME_COUNTRY, c.SAMPLE_DAYS, 1, ROUND(c.VISITORS, 1), ROUND(c.GB, 3), ROUND(c.MINUTES, 1),
       IFF(c.VISITORS >= 100, 'Publicado', 'Agrupado'), c.VISITORS >= 100
FROM cell c LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_DISTRICT dd ON dd.DISTRICT = c.DISTRICT
UNION ALL
SELECT p.MONTH_START, p.DISTRICT, dd.REGION, 'Outros países', p.SAMPLE_DAYS, p.COUNTRIES, ROUND(p.VISITORS, 1), ROUND(p.GB, 3), ROUND(p.MINUTES, 1),
       IFF(p.VISITORS >= 100 AND p.COUNTRIES >= 2, 'Publicado', 'Retido'), p.VISITORS >= 100 AND p.COUNTRIES >= 2
FROM pool p LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_DISTRICT dd ON dd.DISTRICT = p.DISTRICT;

-- -----------------------------------------------------------------------------
-- FCT_EVENT_FOOTPRINT: each crowd of the anomaly radar, with the hexagons its traffic surged in
-- and the traffic above usual.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_EVENT_FOOTPRINT (
    EVENT_KEY          VARCHAR      NOT NULL COMMENT 'Event (FCT_ANOMALY_EVENT)',
    EVENT_NAME         VARCHAR      NOT NULL COMMENT 'Event, e.g. Rock in Rio Lisboa 2026 (11th edition)',
    START_DATE         DATE         NOT NULL COMMENT 'First day',
    END_DATE           DATE         NOT NULL COMMENT 'Last day',
    START_MONTH        DATE         NOT NULL COMMENT 'Month of the first day',
    DISTRICTS          VARCHAR      NOT NULL COMMENT 'Districts of the event, | separated',
    ATTENDANCE         NUMBER(9,0)  COMMENT 'Attendance the organisers published, where they did',
    SURGE_HEXAGONS     NUMBER(6,0)  NOT NULL COMMENT 'Hexagons (H3 resolution 6) of the event''s districts whose traffic rose at least 25% over usual on a day of the event',
    SURGE_HEX_DAYS     NUMBER(6,0)  NOT NULL COMMENT 'Hexagon-days of such a surge',
    EXTRA_TRAFFIC_GB   NUMBER(12,1) NOT NULL COMMENT 'Mobile traffic above usual on those hexagon-days, GB',
    PEAK_H3_R6         VARCHAR      COMMENT 'Hexagon of the largest surge',
    PEAK_DAY           DATE         COMMENT 'Its day',
    PEAK_DEVIATION_PCT FLOAT        COMMENT 'Its traffic against usual, %',
    PEAK_LATITUDE      FLOAT        COMMENT 'Centre of the peak hexagon',
    PEAK_LONGITUDE     FLOAT        COMMENT 'Centre of the peak hexagon',
    CONSTRAINT PK_FCT_EVENT_FOOTPRINT PRIMARY KEY (EVENT_KEY) RELY
) COMMENT = 'Tourism and mobility: the footprint of each crowd on the mobile network: hexagons that surged, traffic above usual and the peak'
AS
WITH e AS (
    SELECT EVENT_KEY, NAME, START_DATE, END_DATE, START_MONTH, DISTRICTS, ATTENDANCE
    FROM SID_ANALYTICS.SEMANTIC.FCT_ANOMALY_EVENT WHERE CATEGORY = 'Multidão'
), ed AS (
    SELECT e.EVENT_KEY, TRIM(d.VALUE::VARCHAR) AS DISTRICT FROM e, LATERAL SPLIT_TO_TABLE(e.DISTRICTS, '|') d
), s AS (
    SELECT ed.EVENT_KEY, h.H3_R6, h.DAY, h.LATITUDE, h.LONGITUDE, h.DEVIATION_PCT, h.TRAFFIC_GB - h.USUAL_GB AS EXTRA_GB
    FROM ed
    JOIN e ON e.EVENT_KEY = ed.EVENT_KEY
    JOIN SID_ANALYTICS.SEMANTIC.FCT_HEX_ANOMALY_DAY h ON h.DISTRICT = ed.DISTRICT AND h.DAY BETWEEN e.START_DATE AND e.END_DATE
    WHERE h.DEVIATION_PCT >= 25 AND h.USUAL_GB > 0
)
SELECT e.EVENT_KEY, e.NAME, e.START_DATE, e.END_DATE, e.START_MONTH, e.DISTRICTS, e.ATTENDANCE,
       COUNT(DISTINCT s.H3_R6), COUNT(s.H3_R6), ROUND(COALESCE(SUM(s.EXTRA_GB), 0), 1),
       MAX_BY(s.H3_R6, s.DEVIATION_PCT), MAX_BY(s.DAY, s.DEVIATION_PCT), ROUND(MAX(s.DEVIATION_PCT), 1),
       MAX_BY(s.LATITUDE, s.DEVIATION_PCT), MAX_BY(s.LONGITUDE, s.DEVIATION_PCT)
FROM e LEFT JOIN s ON s.EVENT_KEY = e.EVENT_KEY
GROUP BY 1, 2, 3, 4, 5, 6, 7;

-- -----------------------------------------------------------------------------
-- The data product: SID_PRODUCTS.MOBILITY (setup/02_databases.sql), dynamic tables refreshed daily
-- on the extra-small admin warehouse. Recreated with the tables above, they read them by name.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE DYNAMIC TABLE SID_PRODUCTS.MOBILITY.VISITOR_MONTH
  TARGET_LAG = '1 day' WAREHOUSE = SID_ADMIN_WH REFRESH_MODE = FULL
  COMMENT = 'Foreign visitors on SnowTelco''s network on the average sampled day of each month, by district and home country: visitor-site-days (a visitor seen at three sites counts three), data and voice. Cells under 100 visitor-site-days are pooled as Outros países or withheld.'
AS
SELECT MONTH_START, DISTRICT, REGION, HOME_COUNTRY, SAMPLE_DAYS, COUNTRIES,
       AVG_DAY_VISITOR_SITE_DAYS, AVG_DAY_DATA_GB, AVG_DAY_VOICE_MINUTES
FROM SID_ANALYTICS.SEMANTIC.FCT_MOBILITY_MONTH
WHERE IS_PUBLISHED;

CREATE OR REPLACE DYNAMIC TABLE SID_PRODUCTS.MOBILITY.EVENT_FOOTPRINT
  TARGET_LAG = '1 day' WAREHOUSE = SID_ADMIN_WH REFRESH_MODE = FULL
  COMMENT = 'The footprint of each crowd on the mobile network: the H3 hexagons (resolution 6) whose traffic rose at least 25% over usual, the traffic above usual and the peak.'
AS
SELECT EVENT_NAME, START_DATE, END_DATE, DISTRICTS, ATTENDANCE, SURGE_HEXAGONS, SURGE_HEX_DAYS, EXTRA_TRAFFIC_GB,
       PEAK_H3_R6, PEAK_DAY, PEAK_DEVIATION_PCT, PEAK_LATITUDE, PEAK_LONGITUDE
FROM SID_ANALYTICS.SEMANTIC.FCT_EVENT_FOOTPRINT;

CREATE OR REPLACE DYNAMIC TABLE SID_PRODUCTS.MOBILITY.VISITOR_DAY
  TARGET_LAG = '1 day' WAREHOUSE = SID_ADMIN_WH REFRESH_MODE = FULL
  COMMENT = 'The sampled days behind VISITOR_MONTH, by day, district and home country. Aggregation-constrained: a query must group at least five rows.'
AS
SELECT VISIT_DATE, MONTH_START, DISTRICT, HOME_COUNTRY, VISITOR_SITE_DAYS, DATA_GB, VOICE_MINUTES
FROM SID_ANALYTICS.SEMANTIC.FCT_ROAMING_VISITOR_DAY;

-- Anyone outside the data office must aggregate the sampled days, five rows to a group at least.
CREATE AGGREGATION POLICY IF NOT EXISTS SID_PRODUCTS.GOVERNANCE.FIVE_ROWS_OR_MORE
  AS () RETURNS AGGREGATION_CONSTRAINT -> AGGREGATION_CONSTRAINT(MIN_GROUP_SIZE => 5)
  COMMENT = 'Queries must group at least five rows, except for the data office (SID_ADMIN)';

ALTER AGGREGATION POLICY SID_PRODUCTS.GOVERNANCE.FIVE_ROWS_OR_MORE SET BODY ->
  CASE WHEN IS_ROLE_IN_SESSION('SID_ADMIN') THEN NO_AGGREGATION_CONSTRAINT()
       ELSE AGGREGATION_CONSTRAINT(MIN_GROUP_SIZE => 5) END;

ALTER DYNAMIC TABLE SID_PRODUCTS.MOBILITY.VISITOR_DAY SET AGGREGATION POLICY SID_PRODUCTS.GOVERNANCE.FIVE_ROWS_OR_MORE;
