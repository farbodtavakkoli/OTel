-- =============================================================================
-- Semantic layer: backhaul capacity plan (SV_NETWORK_PLAN)
-- A radio site's backhaul is a fibre port or a microwave hop. Each quarter's review widens the
-- hops that ran over 70% of their capacity on 10 days or more at their current step (a microwave
-- channel of 28 to 56 MHz, then 112 MHz; an E-band channel of 250 MHz to 2 GHz); the alert is
-- raised on the first office day after the quarter and the wider channel goes live weeks later.
-- ANACOM's fee for a hop grows with its channel, so each widening also doubles the hop's fee.
--   FCT_BACKHAUL_QUARTER   one row per hop and complete quarter: the hot days at the step it ended
--                          the quarter on, whether the review widened it (SID's alert), and what was
--                          known on day 54 of the quarter, as a test of the nowcast below.
--   FCT_BACKHAUL_NOWCAST   one row per hop for the quarter the data ends in (day 54 of 2026Q4): the
--                          hot days so far at its current step, the projection to the quarter's end,
--                          what to do, and the fee before and after widening.
--   FCT_BACKHAUL_BACKTEST  by complete quarter, how the nowcast on day 54 did against the review.
-- The nowcast: the hot days so far, scaled to the whole quarter. A hop with 10 already will be
-- widened; one projected to reach 10 likely will.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_BACKHAUL_QUARTER: one row per hop and complete quarter.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_QUARTER (
    LINK_ID             NUMBER(38,0) NOT NULL COMMENT 'Backhaul link (DIM_SITE.BACKHAUL_LINK_ID)',
    SITE_ID             NUMBER(38,0) NOT NULL COMMENT 'Site it serves (DIM_SITE)',
    SITE_CODE           VARCHAR      NOT NULL COMMENT 'Site code',
    DISTRICT            VARCHAR      COMMENT 'District',
    MEDIUM              VARCHAR      NOT NULL COMMENT 'Fibra or Feixe hertziano',
    QUARTER_START       DATE         NOT NULL COMMENT 'First day of the quarter',
    DAYS                NUMBER(3,0)  NOT NULL COMMENT 'Days of the quarter in the data',
    CAPACITY_END_MBPS   NUMBER(7,0)  NOT NULL COMMENT 'Capacity at the step it ended the quarter on, Mbit/s',
    HOT_DAYS            NUMBER(3,0)  NOT NULL COMMENT 'Days over 70% of capacity at that step',
    IS_WIDENED          BOOLEAN      NOT NULL COMMENT 'The review after the quarter widened it: SID has its alert',
    ALERT_NUMBER        VARCHAR      COMMENT 'The capacity alert (DIM_INTENT)',
    HOT_BY_DAY_54       NUMBER(3,0)  NOT NULL COMMENT 'Hot days in the first 54 days of the quarter, at the step it had on day 54',
    PROJECTED_HOT_DAYS  NUMBER(5,1)  NOT NULL COMMENT 'Those scaled to the whole quarter: the nowcast on day 54',
    IS_FLAGGED          BOOLEAN      NOT NULL COMMENT 'The nowcast on day 54 expected 10 hot days or more',
    CONSTRAINT PK_FCT_BACKHAUL_QUARTER PRIMARY KEY (LINK_ID, QUARTER_START) RELY
) COMMENT = 'Backhaul capacity plan: each backhaul link and complete quarter, its hot days, the review''s widening and the nowcast on day 54'
AS
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), d AS (
    SELECT b.LINK_ID, b.SITE_ID, b.MEDIUM, b.KPI_DATE, b.CAPACITY_MBPS, b.UTILISATION_PCT, DATE_TRUNC(quarter, b.KPI_DATE) AS QUARTER_START,
           DATEDIFF(day, DATE_TRUNC(quarter, b.KPI_DATE), b.KPI_DATE) + 1 AS DAY_N
    FROM SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_DAY b CROSS JOIN cal
    WHERE b.KPI_DATE < DATE_TRUNC(quarter, DATEADD(day, 1, cal.DATA_END))
), s AS (
    SELECT d.*,
           LAST_VALUE(CAPACITY_MBPS) OVER (PARTITION BY LINK_ID, QUARTER_START ORDER BY KPI_DATE ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS END_CAP,
           MAX(IFF(DAY_N <= 54, CAPACITY_MBPS, NULL)) OVER (PARTITION BY LINK_ID, QUARTER_START) AS CAP_54
    FROM d
), q AS (
    SELECT LINK_ID, ANY_VALUE(SITE_ID) AS SITE_ID, ANY_VALUE(MEDIUM) AS MEDIUM, QUARTER_START, COUNT(*) AS DAYS, ANY_VALUE(END_CAP) AS END_CAP,
           COUNT_IF(CAPACITY_MBPS = END_CAP AND UTILISATION_PCT > 70) AS HOT,
           COUNT_IF(DAY_N <= 54) AS DAYS_54, COUNT_IF(DAY_N <= 54 AND CAPACITY_MBPS = CAP_54 AND UTILISATION_PCT > 70) AS HOT_54
    FROM s GROUP BY LINK_ID, QUARTER_START
), alert AS (
    -- the review after the quarter raises the alert on its first office days
    SELECT SITE_ID, DATE_TRUNC(quarter, DATEADD(day, -15, ALERT_DATE)) AS QUARTER_START, ANY_VALUE(ALERT_NUMBER) AS ALERT_NUMBER
    FROM SID_ANALYTICS.SEMANTIC.DIM_INTENT WHERE CAPACITY_KIND = 'Backhaul' AND ALERT_DATE IS NOT NULL
    GROUP BY 1, 2
)
SELECT q.LINK_ID, q.SITE_ID, si.SITE_CODE, si.DISTRICT, q.MEDIUM, q.QUARTER_START, q.DAYS, q.END_CAP, q.HOT, a.SITE_ID IS NOT NULL, a.ALERT_NUMBER,
       q.HOT_54, ROUND(q.HOT_54 * q.DAYS / NULLIF(q.DAYS_54, 0), 1), COALESCE(q.HOT_54 * q.DAYS / NULLIF(q.DAYS_54, 0), 0) >= 10
FROM q
JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE si ON si.SITE_ID = q.SITE_ID
LEFT JOIN alert a ON a.SITE_ID = q.SITE_ID AND a.QUARTER_START = q.QUARTER_START;

-- -----------------------------------------------------------------------------
-- FCT_BACKHAUL_NOWCAST: one row per backhaul link for the quarter the data ends in.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_NOWCAST (
    LINK_ID             NUMBER(38,0) NOT NULL COMMENT 'Backhaul link',
    SITE_ID             NUMBER(38,0) NOT NULL COMMENT 'Site it serves (DIM_SITE)',
    SITE_CODE           VARCHAR      NOT NULL COMMENT 'Site code',
    DISTRICT            VARCHAR      COMMENT 'District',
    MUNICIPALITY        VARCHAR      COMMENT 'Municipality',
    MEDIUM              VARCHAR      NOT NULL COMMENT 'Fibra or Feixe hertziano',
    MW_BAND             VARCHAR      COMMENT 'Microwave band, e.g. 23 GHz, 80 GHz (banda E)',
    HOP_KM              NUMBER(6,2)  COMMENT 'Length of the hop, km',
    QUARTER_START       DATE         NOT NULL COMMENT 'The quarter the data ends in',
    DAYS_SO_FAR         NUMBER(3,0)  NOT NULL COMMENT 'Days of the quarter in the data',
    QUARTER_DAYS        NUMBER(3,0)  NOT NULL COMMENT 'Days in the quarter',
    CHANNEL_MHZ         NUMBER(6,0)  COMMENT 'Channel the hop has now, MHz',
    CAPACITY_MBPS       NUMBER(7,0)  NOT NULL COMMENT 'Capacity now, Mbit/s',
    HOT_DAYS_SO_FAR     NUMBER(3,0)  NOT NULL COMMENT 'Days over 70% so far this quarter, at the capacity it has now',
    PROJECTED_HOT_DAYS  NUMBER(5,1)  NOT NULL COMMENT 'Those scaled to the whole quarter',
    PEAK_UTILISATION_PCT NUMBER(5,1) COMMENT 'Highest daily utilisation so far this quarter, %',
    IS_ORDER_PENDING    BOOLEAN      NOT NULL COMMENT 'A widening the last review ordered has not gone live yet',
    STATUS              VARCHAR      NOT NULL COMMENT 'Já encomendado, Ampliar (10 hot days already), Provável (projected to reach 10), Vigiar (3 or more so far) or Sem necessidade',
    FEE_EUR             NUMBER(10,2) COMMENT 'ANACOM fee for the hop a year now, EUR',
    NEXT_CHANNEL_MHZ    NUMBER(6,0)  COMMENT 'The channel the next step would give it: twice a microwave channel, 2 GHz for an E-band one',
    FEE_AFTER_EUR       NUMBER(10,2) COMMENT 'The fee at that channel: the fee grows with the channel''s width',
    FEE_INCREASE_EUR    NUMBER(10,2) COMMENT 'What widening it adds to the fee a year',
    CONSTRAINT PK_FCT_BACKHAUL_NOWCAST PRIMARY KEY (LINK_ID) RELY
) COMMENT = 'Backhaul capacity plan: each backhaul link in the quarter the data ends in, its hot days so far, what to do and what widening it costs'
AS
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE) AS DATA_END, DATE_TRUNC(quarter, MAX(SNAPSHOT_DATE)) AS Q FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), d AS (
    SELECT b.*, LAST_VALUE(b.CAPACITY_MBPS) OVER (PARTITION BY b.LINK_ID ORDER BY b.KPI_DATE ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS CAP_NOW
    FROM SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_DAY b CROSS JOIN cal
    WHERE b.KPI_DATE >= cal.Q
), h AS (
    SELECT LINK_ID, ANY_VALUE(SITE_ID) AS SITE_ID, ANY_VALUE(MEDIUM) AS MEDIUM, COUNT(*) AS DAYS, ANY_VALUE(CAP_NOW) AS CAP,
           COUNT_IF(CAPACITY_MBPS = CAP_NOW AND UTILISATION_PCT > 70) AS HOT, MAX(UTILISATION_PCT) AS PEAK
    FROM d GROUP BY 1
), pending AS (
    SELECT DISTINCT SITE_ID FROM SID_ANALYTICS.SEMANTIC.DIM_INTENT WHERE CAPACITY_KIND = 'Backhaul' AND WORK_ORDER_ID IS NULL
), fee AS (
    SELECT SITE_CODE, ANY_VALUE(MHZ) AS MHZ, SUM(ANNUAL_FEE_EUR) AS FEE
    FROM SID_ANALYTICS.SEMANTIC.FCT_LICENCE WHERE LICENCE_NUMBER = 'LRSF-SNOWTELCO' GROUP BY 1
), x AS (
    SELECT h.*, si.SITE_CODE, si.DISTRICT, si.MUNICIPALITY, si.BACKHAUL_BAND, si.BACKHAUL_KM, si.BACKHAUL_CHANNEL_MHZ, cal.Q,
           DATEDIFF(day, cal.Q, DATEADD(quarter, 1, cal.Q)) AS Q_DAYS, h.HOT * DATEDIFF(day, cal.Q, DATEADD(quarter, 1, cal.Q)) / h.DAYS AS PROJ,
           p.SITE_ID IS NOT NULL AS PENDING, f.FEE,
           CASE WHEN si.BACKHAUL_BAND LIKE '%banda E%' THEN 2000 WHEN h.MEDIUM = 'Feixe hertziano' THEN 2 * si.BACKHAUL_CHANNEL_MHZ END AS NEXT_MHZ
    FROM h CROSS JOIN cal
    JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE si ON si.SITE_ID = h.SITE_ID
    LEFT JOIN pending p ON p.SITE_ID = h.SITE_ID
    LEFT JOIN fee f ON f.SITE_CODE = si.SITE_CODE
)
SELECT LINK_ID, SITE_ID, SITE_CODE, DISTRICT, MUNICIPALITY, MEDIUM, BACKHAUL_BAND, BACKHAUL_KM, Q, DAYS, Q_DAYS, BACKHAUL_CHANNEL_MHZ, CAP, HOT, ROUND(PROJ, 1),
       ROUND(PEAK, 1), PENDING,
       CASE WHEN PENDING THEN 'Já encomendado' WHEN HOT >= 10 THEN 'Ampliar' WHEN PROJ >= 10 THEN 'Provável' WHEN HOT >= 3 THEN 'Vigiar' ELSE 'Sem necessidade' END,
       FEE, NEXT_MHZ, ROUND(FEE * NEXT_MHZ / NULLIF(BACKHAUL_CHANNEL_MHZ, 0), 2), ROUND(FEE * NEXT_MHZ / NULLIF(BACKHAUL_CHANNEL_MHZ, 0) - FEE, 2)
FROM x;

-- -----------------------------------------------------------------------------
-- FCT_BACKHAUL_BACKTEST: the nowcast on day 54 against the review, quarter by quarter.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_BACKTEST (
    QUARTER_START       DATE         NOT NULL COMMENT 'The quarter reviewed',
    WIDENED             NUMBER(6,0)  NOT NULL COMMENT 'Links the review widened',
    FLAGGED             NUMBER(6,0)  NOT NULL COMMENT 'Links the nowcast on day 54 expected to reach 10 hot days',
    CAUGHT              NUMBER(6,0)  NOT NULL COMMENT 'Of them, widened',
    PRECISION           NUMBER(6,4)  COMMENT 'Share of the flagged that were widened (a decimal)',
    RECALL              NUMBER(6,4)  COMMENT 'Share of the widened that were flagged (a decimal)',
    CONSTRAINT PK_FCT_BACKHAUL_BACKTEST PRIMARY KEY (QUARTER_START) RELY
) COMMENT = 'Backhaul capacity plan: the nowcast on day 54 of each quarter against the links the review widened'
AS
SELECT QUARTER_START, COUNT_IF(IS_WIDENED), COUNT_IF(IS_FLAGGED), COUNT_IF(IS_FLAGGED AND IS_WIDENED),
       ROUND(COUNT_IF(IS_FLAGGED AND IS_WIDENED) / NULLIF(COUNT_IF(IS_FLAGGED), 0), 4), ROUND(COUNT_IF(IS_FLAGGED AND IS_WIDENED) / NULLIF(COUNT_IF(IS_WIDENED), 0), 4)
FROM SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_QUARTER
GROUP BY 1;
