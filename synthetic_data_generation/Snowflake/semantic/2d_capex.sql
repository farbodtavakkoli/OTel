-- =============================================================================
-- Semantic layer: value-based capex, the capacity plan ranked by value (SV_NETWORK)
-- SnowTelco's quarterly capacity review orders an upgrade for every radio site whose busiest
-- 800/1800 MHz cell passed 80% busy-hour load on 10 or more days of the quarter, whoever the
-- site serves (DIM_INTENT, Remediação de capacidade). This ranks the same sites by the value at
-- stake instead: the revenue of the customers who live around the site, times the share of the
-- quarter's days it was congested. A value-based plan of the same size upgrades the top sites
-- of that rank among those congested on 5 or more days, so some sites the rule picks wait and
-- some it leaves are brought forward.
-- SID records the mobile lines each outage of a site took down, not every line the site serves
-- (data release V5), so "around the site" is its H3 hexagon at resolution 7
-- (about 5 km2): the customers whose address is in it, and their bills and top-ups, shared
-- equally between the hexagon's radio sites. It is a proxy for the customers a site serves, and
-- the revenue at risk a ranking weight, not revenue lost. One row per complete quarter and site.
-- =============================================================================

CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SITE_PRIORITY (
    QUARTER_START        DATE         NOT NULL COMMENT 'First day of the quarter reviewed',
    QUARTER_LABEL        VARCHAR      NOT NULL COMMENT 'Quarter as YYYYQn, e.g. 2026Q3',
    IS_LATEST_QUARTER    BOOLEAN      NOT NULL COMMENT 'TRUE for the latest complete quarter',
    SITE_ID              NUMBER(38,0) NOT NULL COMMENT 'Radio site (DIM_SITE)',
    SITE_CODE            VARCHAR      NOT NULL,
    MUNICIPALITY         VARCHAR,
    DISTRICT             VARCHAR,
    LATITUDE             FLOAT        COMMENT 'Site latitude (WGS84)',
    LONGITUDE            FLOAT        COMMENT 'Site longitude (WGS84)',
    H3_R7                VARCHAR      COMMENT 'H3 cell of the site at resolution 7 (about 5 km2)',
    HOT_DAYS             NUMBER(3,0)  NOT NULL COMMENT 'Days of the quarter the site''s busiest 800/1800 MHz cell passed 80% busy-hour load (the planning threshold)',
    AVG_BUSY_HOUR_PRB    NUMBER(5,1)  COMMENT 'Mean busy-hour load of those cells in the quarter (%)',
    TRAFFIC_TB           NUMBER(12,3) COMMENT 'Data the site''s cells carried in the quarter, TB',
    CUSTOMERS_NEARBY     NUMBER(9,1)  COMMENT 'Active customers whose address is in the site''s hexagon at the quarter''s end, shared between the hexagon''s radio sites',
    REVENUE_NEARBY_EUR   NUMBER(14,2) COMMENT 'Their bills and top-ups in the quarter, before VAT, shared the same way, EUR',
    REVENUE_AT_RISK_EUR  NUMBER(14,2) COMMENT 'That revenue times the share of the quarter''s days the site was congested: the value at stake the ranking uses, EUR',
    IS_RULE_CANDIDATE    BOOLEAN      NOT NULL COMMENT 'TRUE when the site met the plan''s rule: 10 or more congested days',
    IS_VALUE_CANDIDATE   BOOLEAN      NOT NULL COMMENT 'TRUE when the site was congested on 5 or more days, the candidates a value rank chooses from',
    IS_IN_PLAN           BOOLEAN      NOT NULL COMMENT 'TRUE when the quarter''s capacity review ordered an upgrade (a capacity alert)',
    ALERT_NUMBER         VARCHAR      COMMENT 'The capacity alert, e.g. ALC-20261002-1234',
    WORK_ORDER_NUMBER    VARCHAR      COMMENT 'The upgrade work order; NULL while not yet done',
    GO_LIVE_DATE         DATE         COMMENT 'Night the upgrade went live',
    PLANNED_UPGRADES     NUMBER(6,0)  NOT NULL COMMENT 'Upgrades the plan ordered from the quarter''s review (all sites)',
    VALUE_RANK           NUMBER(6,0)  COMMENT 'Rank by revenue at risk among the candidates, 1 the highest; NULL for sites congested on fewer than 5 days',
    IS_VALUE_PICK        BOOLEAN      NOT NULL COMMENT 'TRUE when its value rank is within the number of upgrades the plan ordered: a value-based plan of the same size would upgrade it',
    DECISION             VARCHAR      NOT NULL COMMENT 'Manter (both plans upgrade it), Adiar (the plan upgrades it, a value rank would not yet), Antecipar (a value rank would upgrade it, the plan does not) or Sem alteração (neither)',
    CONSTRAINT PK_FCT_SITE_PRIORITY PRIMARY KEY (QUARTER_START, SITE_ID) RELY
) COMMENT = 'The quarterly capacity plan ranked by value: each radio site''s congestion, the revenue around it and what a value-based plan of the same size would do'
AS
WITH quarter AS (
    -- complete quarters of the reporting calendar
    SELECT DATE_TRUNC(quarter, MONTH_START)::DATE AS QUARTER_START, MIN(QUARTER) AS QUARTER_LABEL,
           DATEADD(day, -1, DATEADD(quarter, 1, DATE_TRUNC(quarter, MONTH_START)))::DATE AS QUARTER_END
    FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
    GROUP BY 1, 3
    HAVING COUNT(*) = 3 AND COUNT_IF(IS_COMPLETE) = 3
), cell AS (
    -- the cells the planning rule judges: the 800/1800 MHz layer, not the upgrades' own carriers
    SELECT DATE_TRUNC(quarter, d.KPI_DATE)::DATE AS QUARTER_START, c.SITE_ID, d.CELL_ID,
           COUNT_IF(d.IS_CONGESTED) AS HOT, AVG(d.PRB_PCT) AS PRB
    FROM SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY d
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CELL c ON c.CELL_ID = d.CELL_ID
    WHERE c.TECHNOLOGY = '4G' AND NOT c.IS_CAPACITY_UPGRADE
    GROUP BY 1, 2, 3
), traffic AS (
    SELECT DATE_TRUNC(quarter, d.KPI_DATE)::DATE AS QUARTER_START, c.SITE_ID, SUM(d.TRAFFIC_GB) / 1000 AS TB
    FROM SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY d
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CELL c ON c.CELL_ID = d.CELL_ID
    GROUP BY 1, 2
), site_q AS (
    SELECT QUARTER_START, SITE_ID, MAX(HOT) AS HOT_DAYS, AVG(PRB) AS PRB FROM cell GROUP BY 1, 2
), hex_sites AS (
    SELECT s.H3_R7, COUNT(DISTINCT s.SITE_ID) AS N
    FROM SID_ANALYTICS.SEMANTIC.DIM_SITE s
    WHERE EXISTS (SELECT 1 FROM SID_ANALYTICS.SEMANTIC.DIM_CELL c WHERE c.SITE_ID = s.SITE_ID)
    GROUP BY 1
), hex_revenue AS (
    SELECT DATE_TRUNC(quarter, r.MONTH_START)::DATE AS QUARTER_START, c.HOME_H3_R7 AS H3_R7,
           SUM(COALESCE(r.BILLED_NET_EUR, 0) + COALESCE(r.TOPUP_NET_EUR, 0)) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_REVENUE_MONTH r
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = r.CUSTOMER_ID
    WHERE c.HOME_H3_R7 IS NOT NULL
    GROUP BY 1, 2
), hex_customers AS (
    SELECT q.QUARTER_START, c.HOME_H3_R7 AS H3_R7, COUNT(*) AS N
    FROM quarter q
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c
      ON c.CUSTOMER_SINCE <= q.QUARTER_END AND (c.CUSTOMER_UNTIL IS NULL OR c.CUSTOMER_UNTIL > q.QUARTER_END)
    WHERE c.HOME_H3_R7 IS NOT NULL
    GROUP BY 1, 2
), plan AS (
    -- the capacity review of a quarter raises its alerts at the start of the next one
    SELECT DATEADD(quarter, -1, DATE_TRUNC(quarter, ALERT_DATE))::DATE AS QUARTER_START, SITE_ID,
           ANY_VALUE(ALERT_NUMBER) AS ALERT_NUMBER, ANY_VALUE(WORK_ORDER_NUMBER) AS WORK_ORDER_NUMBER, ANY_VALUE(GO_LIVE_DATE) AS GO_LIVE_DATE
    FROM SID_ANALYTICS.SEMANTIC.DIM_INTENT
    WHERE INTENT_KIND = 'Remediação de capacidade' AND CAPACITY_KIND = 'Rádio' AND SITE_ID IS NOT NULL
    GROUP BY 1, 2
), x AS (
    SELECT q.QUARTER_START, q.QUARTER_LABEL, q.QUARTER_START = MAX(q.QUARTER_START) OVER () AS IS_LATEST, sq.SITE_ID, s.SITE_CODE, s.MUNICIPALITY,
           s.DISTRICT, s.LATITUDE, s.LONGITUDE, s.H3_R7, sq.HOT_DAYS, sq.PRB, t.TB,
           hc.N / NULLIF(hs.N, 0) AS CUSTOMERS, hr.EUR / NULLIF(hs.N, 0) AS REVENUE,
           hr.EUR / NULLIF(hs.N, 0) * sq.HOT_DAYS / (DATEDIFF(day, q.QUARTER_START, q.QUARTER_END) + 1) AS AT_RISK,
           p.SITE_ID IS NOT NULL AS IN_PLAN, p.ALERT_NUMBER, p.WORK_ORDER_NUMBER, p.GO_LIVE_DATE
    FROM site_q sq
    JOIN quarter q ON q.QUARTER_START = sq.QUARTER_START
    JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE s ON s.SITE_ID = sq.SITE_ID
    LEFT JOIN traffic t ON t.QUARTER_START = sq.QUARTER_START AND t.SITE_ID = sq.SITE_ID
    LEFT JOIN hex_sites hs ON hs.H3_R7 = s.H3_R7
    LEFT JOIN hex_revenue hr ON hr.QUARTER_START = sq.QUARTER_START AND hr.H3_R7 = s.H3_R7
    LEFT JOIN hex_customers hc ON hc.QUARTER_START = sq.QUARTER_START AND hc.H3_R7 = s.H3_R7
    LEFT JOIN plan p ON p.QUARTER_START = sq.QUARTER_START AND p.SITE_ID = sq.SITE_ID
), ranked AS (
    SELECT x.*, COUNT_IF(IN_PLAN) OVER (PARTITION BY QUARTER_START) AS PLANNED,
           IFF(HOT_DAYS >= 5, ROW_NUMBER() OVER (PARTITION BY QUARTER_START, HOT_DAYS >= 5 ORDER BY AT_RISK DESC NULLS LAST, SITE_ID), NULL) AS RNK
    FROM x
)
SELECT QUARTER_START, QUARTER_LABEL, IS_LATEST, SITE_ID, SITE_CODE, MUNICIPALITY, DISTRICT, LATITUDE, LONGITUDE, H3_R7,
       HOT_DAYS, ROUND(PRB, 1), ROUND(TB, 3), ROUND(CUSTOMERS, 1), ROUND(REVENUE, 2), ROUND(AT_RISK, 2),
       HOT_DAYS >= 10, HOT_DAYS >= 5, IN_PLAN, ALERT_NUMBER, WORK_ORDER_NUMBER, GO_LIVE_DATE, PLANNED, RNK,
       COALESCE(RNK <= PLANNED, FALSE),
       CASE WHEN IN_PLAN AND COALESCE(RNK <= PLANNED, FALSE) THEN 'Manter'
            WHEN IN_PLAN THEN 'Adiar'
            WHEN COALESCE(RNK <= PLANNED, FALSE) THEN 'Antecipar'
            ELSE 'Sem alteração' END
FROM ranked;
