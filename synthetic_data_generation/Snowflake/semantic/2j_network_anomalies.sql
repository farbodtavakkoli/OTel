-- =============================================================================
-- Semantic layer: the network anomaly radar (SV_NETWORK)
-- Where and when mobile traffic broke from its usual level, found by SNOWFLAKE.ML.ANOMALY_DETECTION
-- on every H3 hexagon of the radio network (resolution 6, about 36 km2; the 1,329 with sites), and
-- graded against what the data was built with.
--   Series     each hexagon's daily traffic (FCT_CELL_DAY, every cell of its sites) over its usual
--              level: the median of the same month's other days of the same kind (working days, or
--              Saturdays, Sundays and holidays) on which its cells were up. A day its cells lost a
--              fifth or more of their time (FCT_CELL_DAY.AVAILABILITY_PCT, the operator's own
--              record) is left out, so a long outage does not become the usual level and make the
--              month's ordinary days look like surges; a month with fewer than three such days of
--              the kind takes them from the months either side, times the month's level against
--              them (the median over the other hexagons). SID spreads most usage as monthly totals
--              over the month's days, so a trailing baseline would move with every month's length;
--              the radar looks back at months, it is not a live alarm. On the 153 days SID also
--              holds day by day (FCT_USAGE_DAY), traffic runs 4 to 9% above the month's other days:
--              their usual level is the month's other days times that month's uplift (the median
--              over hexagons), or, in a month SID holds day by day throughout (September to
--              November 2026), the month's other days.
--   Models     two, as an operator would retrain them. Model A learns October 2024 to March 2025
--              and checks April to September 2025 (the blackout, Fátima, the summer festivals, the
--              August fires); model B learns October 2024 to September 2025 and checks October 2025
--              to the end of the data (Web Summit, storms Cláudia and Kristin, Rock in Rio, NOS
--              Alive). They learn only what is known in advance, the kind of day; the training days
--              the rule below flags are labelled anomalous, so that the models learn ordinary days.
--              A day is flagged when the model puts its traffic at 1 in 100,000 or less on either
--              side of its forecast (PERCENTILE). The model forecasts each day from the days before
--              it, so an outage that lasts weeks (storm Kristin's, February 2026) becomes its new
--              normal after about two weeks; the rule below, whose usual level leaves out the days
--              the cells were down, keeps flagging it.
--   Benchmark  a rule: traffic more than 3.5 robust standard deviations (1.4826 times the median
--              absolute deviation of the hexagon's training days) from its usual level.
--   Answer key from the generator (SID_RAW.SYNTH), as revenue assurance's KNOWN_DEFECT: the
--              traffic the crowds at 23 public events brought to the sites nearest their venues
--              (W_CROWD_SITE_DAY), and the traffic the outages of radio sites took
--              (W_SITE_DOWN_DAY: the lines a site serves use 60% less for the share of the day it
--              is down). A hexagon-day is in the key when either moved at least a tenth of its
--              usual traffic. A flag outside the key is explained when a public event (storms,
--              fires, crowds, the blackout, the DDoS on MEO, the summer movement of residents) was
--              in the hexagon's district from the day before it to two days after, or when its cells
--              were down that day or in the 14 days before (the operator's record of a recent outage,
--              after which the model's forecast lags the recovery); the rest are
--              unexplained.
-- SID's day-to-day noise is drawn independently for each site and day (a 6% log-normal), so a
-- well-set rule is close to the best detector on this data, and the models' work is to set each
-- hexagon's range for its kinds of day: the page shows both. The models are trained when the
-- layer is built and their results stored; nothing calls them while the portal is used. The
-- algorithm cannot be seeded, so a rebuild can move a few flags. (On a medium warehouse: about
-- a minute per 1,000 hexagon-days to learn, and as long to check.)
-- =============================================================================

-- -----------------------------------------------------------------------------
-- ANOMALY_MODEL_RUN: the two models' windows, the cut-off and the key's threshold.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.ANOMALY_MODEL_RUN (
    MODEL        VARCHAR NOT NULL COMMENT 'A (checks April to September 2025) or B (checks October 2025 to the end of the data)',
    TRAIN_FROM   DATE    NOT NULL COMMENT 'First day the model learned from',
    TRAIN_TO     DATE    NOT NULL COMMENT 'Last day the model learned from',
    CHECK_FROM   DATE    NOT NULL COMMENT 'First day the model checked',
    CHECK_TO     DATE    NOT NULL COMMENT 'Last day the model checked',
    CUT_OFF      FLOAT   NOT NULL COMMENT 'A day is flagged when the model puts its traffic at this probability or less on either side of its forecast',
    RULE_SIGMAS  FLOAT   NOT NULL COMMENT 'The benchmark rule flags traffic more than this many robust standard deviations from its usual level',
    KEY_SHARE    FLOAT   NOT NULL COMMENT 'A hexagon-day is in the answer key when a crowd or an outage moved at least this share of its usual traffic',
    CONSTRAINT PK_ANOMALY_MODEL_RUN PRIMARY KEY (MODEL) RELY
) COMMENT = 'The network anomaly radar''s two models: the days each learned from and checked, and the settings the radar is graded with'
AS
SELECT 'A', '2024-10-01'::DATE, '2025-03-31'::DATE, '2025-04-01'::DATE, '2025-09-30'::DATE, 0.00001, 3.5, 0.1
UNION ALL
SELECT 'B', '2024-10-01'::DATE, '2025-09-30'::DATE, '2025-10-01'::DATE, (SELECT MAX(KPI_DATE) FROM SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY), 0.00001, 3.5, 0.1;

-- -----------------------------------------------------------------------------
-- DIM_PUBLIC_EVENT: the public events in the data window that move mobile traffic, from the
-- generator's reference list of real Portuguese events (reference/events.csv). Storms, fires and
-- the blackout carry SID's own names (FCT_NETWORK_ALARM.EVENT). Year-long seasons, the wildfire
-- seasons and the festival that was not held are left out.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DIM_PUBLIC_EVENT (
    EVENT_KEY    VARCHAR      NOT NULL COMMENT 'Event key, e.g. CROWD_FATIMA_MAY_2025, STORM_KRISTIN_2026',
    CATEGORY     VARCHAR      NOT NULL COMMENT 'Multidão (a crowd at an event), Tempestade (a storm or tornado), Incêndio (a wildfire), Apagão (the Iberian blackout), Ciberataque (the DDoS on MEO''s network) or Migração de verão (residents'' summer movement)',
    NAME         VARCHAR      NOT NULL COMMENT 'Name: SID''s for storms, fires and the blackout, the published one otherwise',
    START_DATE   DATE         NOT NULL COMMENT 'First day',
    END_DATE     DATE         NOT NULL COMMENT 'Last day (the first for a one-day event)',
    START_MONTH  DATE         NOT NULL COMMENT 'Month of the first day',
    DISTRICTS    VARCHAR      NOT NULL COMMENT 'The districts it touched, separated by |',
    VENUE        VARCHAR      COMMENT 'Crowds: the venue',
    ATTENDANCE   NUMBER(38,0) COMMENT 'Crowds: the published attendance, where there is one',
    LATITUDE     FLOAT        COMMENT 'Crowds: the venue''s latitude',
    LONGITUDE    FLOAT        COMMENT 'Crowds: the venue''s longitude',
    SOURCE       VARCHAR      COMMENT 'Where the event and its numbers were published',
    CONSTRAINT PK_DIM_PUBLIC_EVENT PRIMARY KEY (EVENT_KEY) RELY
) COMMENT = 'Public events in the data window that move mobile traffic: crowds at real events, storms, wildfires, the 28 April 2025 blackout, the September 2026 DDoS on MEO and residents'' movement in summer 2026'
AS
SELECT e.EVENT_KEY,
       CASE e.CATEGORY WHEN 'CROWD' THEN 'Multidão' WHEN 'STORM' THEN 'Tempestade' WHEN 'WILDFIRE' THEN 'Incêndio'
                       WHEN 'SEASON' THEN 'Migração de verão'
                       ELSE IFF(e.EVENT_KEY LIKE 'BLACKOUT%', 'Apagão', 'Ciberataque') END,
       COALESCE(UPPER(LEFT(l.LABEL, 1)) || SUBSTR(l.LABEL, 2), e.NAME),
       e.START_DATE, COALESCE(e.END_DATE, e.START_DATE), DATE_TRUNC(month, e.START_DATE),
       e.DISTRICTS, e.VENUE, e.ATTENDANCE, e.LATITUDE, e.LONGITUDE, e.SOURCE
FROM SID_RAW.SYNTH.REF_EVENT e
LEFT JOIN SID_RAW.SYNTH.W_EVENT_LABEL l ON l.EVENT_KEY = e.EVENT_KEY
WHERE (e.CATEGORY IN ('CROWD', 'STORM', 'WILDFIRE', 'NETWORK')
       AND e.EVENT_KEY NOT LIKE 'WILDFIRE_SEASON%' AND e.EVENT_KEY NOT LIKE '%_CANCELLED')
   OR e.EVENT_KEY = 'SEASON_SUMMER_2026_NOS_MOBILITY';

-- -----------------------------------------------------------------------------
-- HEX_TRAFFIC_DAY: what the models read, one row per hexagon and day: the traffic, its usual
-- level, the ratio of the two, which model checks the day, and the training labels.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.HEX_TRAFFIC_DAY (
    H3_R6          VARCHAR       NOT NULL COMMENT 'H3 hexagon at resolution 6 (DIM_SITE.H3_R6)',
    DAY            DATE          NOT NULL COMMENT 'Day',
    DAY_TS         TIMESTAMP_NTZ NOT NULL COMMENT 'The day as a timestamp, for the models',
    MONTH_START    DATE          NOT NULL COMMENT 'Month of the day',
    DAY_KIND       VARCHAR       NOT NULL COMMENT 'Dia útil, Sábado, Domingo or Feriado (a national public holiday, REF_PUBLIC_HOLIDAY)',
    IS_DETAIL_DAY  BOOLEAN       NOT NULL COMMENT 'TRUE on the 153 days SID holds usage day by day (FCT_USAGE_DAY)',
    TRAFFIC_GB     FLOAT         NOT NULL COMMENT 'Mobile data on the hexagon''s cells that day, GB',
    DOWN_SHARE     FLOAT         NOT NULL COMMENT 'Share of its cells'' time they were unavailable (1 - mean FCT_CELL_DAY.AVAILABILITY_PCT): the operator''s record, not the answer key',
    IS_DOWN_DAY    BOOLEAN       NOT NULL COMMENT 'TRUE when its cells lost 5% or more of their time: left out of the usual level of other days',
    USUAL_GB       FLOAT         NOT NULL COMMENT 'Its usual level: the median of the month''s other days of the same kind its cells were up (see the file header)',
    RATIO          FLOAT         NOT NULL COMMENT 'TRAFFIC_GB / USUAL_GB',
    MODEL          VARCHAR       COMMENT 'The model that checks the day: A, B, or NULL for the days only learned from (October 2024 to March 2025)',
    SIGMA_A        FLOAT         NOT NULL COMMENT 'Robust standard deviation of RATIO over model A''s training days (1.4826 x median absolute deviation from 1)',
    SIGMA_B        FLOAT         NOT NULL COMMENT 'The same over model B''s training days',
    IS_OUTLIER_A   BOOLEAN       NOT NULL COMMENT 'More than RULE_SIGMAS x SIGMA_A from 1: model A''s training label, and the rule''s flag on its days',
    IS_OUTLIER_B   BOOLEAN       NOT NULL COMMENT 'The same against SIGMA_B',
    CONSTRAINT PK_HEX_TRAFFIC_DAY PRIMARY KEY (H3_R6, DAY) RELY
) COMMENT = 'The network anomaly radar''s input: each H3 hexagon''s daily mobile traffic against its usual level, with the models'' windows and training labels'
AS
WITH detail AS (
    SELECT DISTINCT USAGE_DATE AS DAY FROM SID_ANALYTICS.SEMANTIC.FCT_USAGE_DAY
), hex AS (
    SELECT s.H3_R6, c.KPI_DATE AS DAY, SUM(c.TRAFFIC_GB) AS TRAFFIC_GB, COALESCE(1 - AVG(c.AVAILABILITY_PCT) / 100, 0) AS DOWN_SHARE
    FROM SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY c
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CELL dc ON dc.CELL_ID = c.CELL_ID
    JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE s ON s.SITE_ID = dc.SITE_ID
    GROUP BY 1, 2
), k AS (
    SELECT h.H3_R6, h.DAY, h.TRAFFIC_GB, h.DOWN_SHARE, h.DOWN_SHARE >= 0.2 AS IS_DOWN, DATE_TRUNC(month, h.DAY) AS MONTH_START,
           CASE WHEN ph.DAY IS NOT NULL THEN 'Feriado' WHEN DAYOFWEEKISO(h.DAY) = 7 THEN 'Domingo'
                WHEN DAYOFWEEKISO(h.DAY) = 6 THEN 'Sábado' ELSE 'Dia útil' END AS DAY_KIND,
           IFF(ph.DAY IS NULL AND DAYOFWEEKISO(h.DAY) <= 5, 'W', 'E') AS KIND_GROUP,
           x.DAY IS NOT NULL AS IS_DETAIL_DAY
    FROM hex h
    LEFT JOIN SID_ANALYTICS.SEMANTIC.REF_PUBLIC_HOLIDAY ph ON ph.DAY = h.DAY
    LEFT JOIN detail x ON x.DAY = h.DAY
), med AS (
    -- The month's other days of the same kind its cells were up, ordinary and day-by-day ones apart (and all of them, for
    -- the rare hexagon down throughout three months).
    SELECT a.H3_R6, a.DAY,
           MEDIAN(IFF(b.IS_DETAIL_DAY OR b.IS_DOWN, NULL, b.TRAFFIC_GB)) AS ORD_GB, COUNT_IF(NOT b.IS_DETAIL_DAY AND NOT b.IS_DOWN) AS ORD_DAYS,
           MEDIAN(IFF(b.IS_DETAIL_DAY AND NOT b.IS_DOWN, b.TRAFFIC_GB, NULL)) AS DET_GB, COUNT_IF(b.IS_DETAIL_DAY AND NOT b.IS_DOWN) AS DET_DAYS,
           MEDIAN(b.TRAFFIC_GB) AS ALL_GB
    FROM k a
    JOIN k b ON b.H3_R6 = a.H3_R6 AND b.MONTH_START = a.MONTH_START AND b.KIND_GROUP = a.KIND_GROUP AND b.DAY <> a.DAY
    GROUP BY 1, 2
), hm AS (
    -- Each hexagon's month and kind of day: the median of the days its cells were up, and of those of the months either side.
    SELECT a.H3_R6, a.MONTH_START, a.KIND_GROUP,
           MEDIAN(IFF(b.MONTH_START = a.MONTH_START, b.TRAFFIC_GB, NULL)) AS MONTH_GB, COUNT_IF(b.MONTH_START = a.MONTH_START) AS MONTH_DAYS,
           MEDIAN(b.TRAFFIC_GB) AS WIDE_GB
    FROM (SELECT DISTINCT H3_R6, MONTH_START, KIND_GROUP FROM k) a
    JOIN k b ON b.H3_R6 = a.H3_R6 AND b.KIND_GROUP = a.KIND_GROUP AND NOT b.IS_DOWN
            AND b.MONTH_START BETWEEN DATEADD(month, -1, a.MONTH_START) AND DATEADD(month, 1, a.MONTH_START)
    GROUP BY 1, 2, 3
), mfac AS (
    -- A month's level against the months either side (a short month runs higher, as SID spreads monthly totals over its
    -- days): the median over the hexagons with enough days of their own.
    SELECT MONTH_START, KIND_GROUP, MEDIAN(MONTH_GB / WIDE_GB) AS MONTH_FACTOR
    FROM hm WHERE MONTH_DAYS >= 5
    GROUP BY 1, 2
), uplift AS (
    SELECT k.MONTH_START, k.KIND_GROUP, MEDIAN(k.TRAFFIC_GB / m.ORD_GB) AS UPLIFT
    FROM k JOIN med m ON m.H3_R6 = k.H3_R6 AND m.DAY = k.DAY
    WHERE k.IS_DETAIL_DAY AND NOT k.IS_DOWN AND m.ORD_DAYS >= 4
    GROUP BY 1, 2
), r AS (
    SELECT k.H3_R6, k.DAY, k.MONTH_START, k.DAY_KIND, k.IS_DETAIL_DAY, k.TRAFFIC_GB, k.DOWN_SHARE, k.IS_DOWN,
           CASE WHEN m.ORD_DAYS + m.DET_DAYS < 3 THEN COALESCE(w.WIDE_GB * f.MONTH_FACTOR, m.ALL_GB)
                WHEN NOT k.IS_DETAIL_DAY THEN IFF(m.ORD_DAYS > 0, m.ORD_GB, m.DET_GB / u.UPLIFT)
                WHEN m.ORD_DAYS >= 4 THEN m.ORD_GB * u.UPLIFT
                ELSE COALESCE(m.DET_GB, m.ORD_GB * u.UPLIFT) END AS USUAL_GB
    FROM k
    JOIN med m ON m.H3_R6 = k.H3_R6 AND m.DAY = k.DAY
    LEFT JOIN hm w ON w.H3_R6 = k.H3_R6 AND w.MONTH_START = k.MONTH_START AND w.KIND_GROUP = k.KIND_GROUP
    LEFT JOIN mfac f ON f.MONTH_START = k.MONTH_START AND f.KIND_GROUP = k.KIND_GROUP
    LEFT JOIN uplift u ON u.MONTH_START = k.MONTH_START AND u.KIND_GROUP = k.KIND_GROUP
), runs AS (
    SELECT MAX(IFF(MODEL = 'A', TRAIN_FROM, NULL)) AS A_TRAIN_FROM, MAX(IFF(MODEL = 'A', TRAIN_TO, NULL)) AS A_TRAIN_TO,
           MAX(IFF(MODEL = 'A', CHECK_FROM, NULL)) AS A_CHECK_FROM, MAX(IFF(MODEL = 'A', CHECK_TO, NULL)) AS A_CHECK_TO,
           MAX(IFF(MODEL = 'B', TRAIN_FROM, NULL)) AS B_TRAIN_FROM, MAX(IFF(MODEL = 'B', TRAIN_TO, NULL)) AS B_TRAIN_TO,
           MAX(IFF(MODEL = 'B', CHECK_FROM, NULL)) AS B_CHECK_FROM, MAX(IFF(MODEL = 'B', CHECK_TO, NULL)) AS B_CHECK_TO,
           MAX(RULE_SIGMAS) AS RULE_SIGMAS
    FROM SID_ANALYTICS.SEMANTIC.ANOMALY_MODEL_RUN
), sig AS (
    -- the day-to-day noise of the hexagon's training days its cells were up
    SELECT r.H3_R6,
           1.4826 * MEDIAN(IFF(r.DAY BETWEEN u.A_TRAIN_FROM AND u.A_TRAIN_TO AND NOT r.IS_DOWN, ABS(r.TRAFFIC_GB / r.USUAL_GB - 1), NULL)) AS SIGMA_A,
           1.4826 * MEDIAN(IFF(r.DAY BETWEEN u.B_TRAIN_FROM AND u.B_TRAIN_TO AND NOT r.IS_DOWN, ABS(r.TRAFFIC_GB / r.USUAL_GB - 1), NULL)) AS SIGMA_B
    FROM r CROSS JOIN runs u
    GROUP BY 1
)
SELECT r.H3_R6, r.DAY, r.DAY::TIMESTAMP_NTZ, r.MONTH_START, r.DAY_KIND, r.IS_DETAIL_DAY, r.TRAFFIC_GB, r.DOWN_SHARE, r.IS_DOWN, r.USUAL_GB,
       r.TRAFFIC_GB / r.USUAL_GB,
       CASE WHEN r.DAY BETWEEN u.A_CHECK_FROM AND u.A_CHECK_TO THEN 'A' WHEN r.DAY BETWEEN u.B_CHECK_FROM AND u.B_CHECK_TO THEN 'B' END,
       s.SIGMA_A, s.SIGMA_B,
       ABS(r.TRAFFIC_GB / r.USUAL_GB - 1) > u.RULE_SIGMAS * s.SIGMA_A,
       ABS(r.TRAFFIC_GB / r.USUAL_GB - 1) > u.RULE_SIGMAS * s.SIGMA_B
FROM r
JOIN sig s ON s.H3_R6 = r.H3_R6
CROSS JOIN runs u;

-- -----------------------------------------------------------------------------
-- The two models. Each learns the ratio of every hexagon (one series per hexagon) with the kind
-- of day, and the days the rule flags as anomalous.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE SNOWFLAKE.ML.ANOMALY_DETECTION SID_ANALYTICS.SEMANTIC.NETWORK_ANOMALY_MODEL_A(
    INPUT_DATA => SYSTEM$QUERY_REFERENCE('SELECT t.H3_R6, t.DAY_TS, t.RATIO, t.DAY_KIND, t.IS_OUTLIER_A AS IS_OUTLIER FROM SID_ANALYTICS.SEMANTIC.HEX_TRAFFIC_DAY t JOIN SID_ANALYTICS.SEMANTIC.ANOMALY_MODEL_RUN r ON r.MODEL = ''A'' AND t.DAY BETWEEN r.TRAIN_FROM AND r.TRAIN_TO'),
    SERIES_COLNAME => 'H3_R6', TIMESTAMP_COLNAME => 'DAY_TS', TARGET_COLNAME => 'RATIO', LABEL_COLNAME => 'IS_OUTLIER',
    CONFIG_OBJECT => {'evaluate': FALSE});

CREATE OR REPLACE SNOWFLAKE.ML.ANOMALY_DETECTION SID_ANALYTICS.SEMANTIC.NETWORK_ANOMALY_MODEL_B(
    INPUT_DATA => SYSTEM$QUERY_REFERENCE('SELECT t.H3_R6, t.DAY_TS, t.RATIO, t.DAY_KIND, t.IS_OUTLIER_B AS IS_OUTLIER FROM SID_ANALYTICS.SEMANTIC.HEX_TRAFFIC_DAY t JOIN SID_ANALYTICS.SEMANTIC.ANOMALY_MODEL_RUN r ON r.MODEL = ''B'' AND t.DAY BETWEEN r.TRAIN_FROM AND r.TRAIN_TO'),
    SERIES_COLNAME => 'H3_R6', TIMESTAMP_COLNAME => 'DAY_TS', TARGET_COLNAME => 'RATIO', LABEL_COLNAME => 'IS_OUTLIER',
    CONFIG_OBJECT => {'evaluate': FALSE});

-- HEX_ANOMALY_OUTPUT: each model's check of its days, as the models return it.
EXECUTE IMMEDIATE $$
BEGIN
    CALL SID_ANALYTICS.SEMANTIC.NETWORK_ANOMALY_MODEL_A!DETECT_ANOMALIES(
        INPUT_DATA => SYSTEM$QUERY_REFERENCE('SELECT H3_R6, DAY_TS, RATIO, DAY_KIND FROM SID_ANALYTICS.SEMANTIC.HEX_TRAFFIC_DAY WHERE MODEL = ''A'''),
        SERIES_COLNAME => 'H3_R6', TIMESTAMP_COLNAME => 'DAY_TS', TARGET_COLNAME => 'RATIO',
        CONFIG_OBJECT => {'prediction_interval': 0.99});
    CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.HEX_ANOMALY_OUTPUT (
        MODEL       VARCHAR NOT NULL COMMENT 'A or B',
        H3_R6       VARCHAR NOT NULL COMMENT 'H3 hexagon at resolution 6',
        DAY         DATE    NOT NULL COMMENT 'Day checked',
        RATIO       FLOAT   COMMENT 'Traffic over its usual level',
        FORECAST    FLOAT   COMMENT 'The model''s forecast of RATIO',
        LOWER_BOUND FLOAT   COMMENT 'Lower end of the model''s 99% range',
        UPPER_BOUND FLOAT   COMMENT 'Upper end of the model''s 99% range',
        PERCENTILE  FLOAT   COMMENT 'Where RATIO falls in the model''s forecast distribution, 0 to 1',
        CONSTRAINT PK_HEX_ANOMALY_OUTPUT PRIMARY KEY (H3_R6, DAY) RELY
    ) COMMENT = 'The network anomaly models'' output, as DETECT_ANOMALIES returns it'
    AS SELECT 'A', SERIES::VARCHAR, TS::DATE, Y, FORECAST, LOWER_BOUND, UPPER_BOUND, PERCENTILE FROM TABLE(RESULT_SCAN(LAST_QUERY_ID()));
    CALL SID_ANALYTICS.SEMANTIC.NETWORK_ANOMALY_MODEL_B!DETECT_ANOMALIES(
        INPUT_DATA => SYSTEM$QUERY_REFERENCE('SELECT H3_R6, DAY_TS, RATIO, DAY_KIND FROM SID_ANALYTICS.SEMANTIC.HEX_TRAFFIC_DAY WHERE MODEL = ''B'''),
        SERIES_COLNAME => 'H3_R6', TIMESTAMP_COLNAME => 'DAY_TS', TARGET_COLNAME => 'RATIO',
        CONFIG_OBJECT => {'prediction_interval': 0.99});
    INSERT INTO SID_ANALYTICS.SEMANTIC.HEX_ANOMALY_OUTPUT
    SELECT 'B', SERIES::VARCHAR, TS::DATE, Y, FORECAST, LOWER_BOUND, UPPER_BOUND, PERCENTILE FROM TABLE(RESULT_SCAN(LAST_QUERY_ID()));
END;
$$;

-- -----------------------------------------------------------------------------
-- FCT_HEX_ANOMALY_DAY: one row per hexagon and day: the traffic against its usual level, the
-- model's range and flag, the rule's flag, the answer key, and what each flag turned out to be.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_HEX_ANOMALY_DAY (
    H3_R6           VARCHAR      NOT NULL COMMENT 'H3 hexagon at resolution 6 (DIM_SITE.H3_R6)',
    DAY             DATE         NOT NULL COMMENT 'Day',
    MONTH_START     DATE         NOT NULL COMMENT 'Month of the day',
    DISTRICT        VARCHAR      NOT NULL COMMENT 'District of most of the hexagon''s sites',
    MUNICIPALITY    VARCHAR      NOT NULL COMMENT 'Municipality of most of the hexagon''s sites',
    SITES           NUMBER(5,0)  NOT NULL COMMENT 'Radio sites in the hexagon',
    LATITUDE        FLOAT        NOT NULL COMMENT 'The hexagon''s centre',
    LONGITUDE       FLOAT        NOT NULL COMMENT 'The hexagon''s centre',
    DAY_KIND        VARCHAR      NOT NULL COMMENT 'Dia útil, Sábado, Domingo or Feriado',
    TRAFFIC_GB      FLOAT        NOT NULL COMMENT 'Mobile data on the hexagon''s cells that day, GB',
    USUAL_GB        FLOAT        NOT NULL COMMENT 'Its usual level: the month''s other days of the same kind (HEX_TRAFFIC_DAY)',
    DEVIATION_PCT   FLOAT        NOT NULL COMMENT 'How far traffic was from its usual level, % (positive above it)',
    MODEL           VARCHAR      COMMENT 'The model that checked the day (A or B); NULL on the days only learned from',
    IS_CHECKED      BOOLEAN      NOT NULL COMMENT 'TRUE on the days a model checked (April 2025 to the end of the data)',
    EXPECTED_GB     FLOAT        COMMENT 'The model''s forecast, GB',
    LOW_GB          FLOAT        COMMENT 'Lower end of the model''s 99% range, GB',
    HIGH_GB         FLOAT        COMMENT 'Upper end of the model''s 99% range, GB',
    PERCENTILE      FLOAT        COMMENT 'Where the traffic fell in the model''s forecast distribution, 0 to 1',
    IS_FLAGGED      BOOLEAN      NOT NULL COMMENT 'The model flagged the day: PERCENTILE at or beyond its cut-off (ANOMALY_MODEL_RUN.CUT_OFF) on either side',
    IS_RULE_FLAGGED BOOLEAN      NOT NULL COMMENT 'The benchmark rule flagged the day (more than RULE_SIGMAS robust standard deviations from its usual level); checked days only',
    DIRECTION       VARCHAR      NOT NULL COMMENT 'Acima do habitual (traffic above its usual level) or Abaixo do habitual (below it)',
    CROWD_GB        FLOAT        NOT NULL COMMENT 'Answer key: traffic the crowd at a public event brought to the hexagon''s sites, GB (W_CROWD_SITE_DAY)',
    OUTAGE_GB       FLOAT        NOT NULL COMMENT 'Answer key: traffic its sites'' outages took, GB (W_SITE_DOWN_DAY)',
    KEY_CAUSE       VARCHAR      COMMENT 'In the answer key: Multidão (a crowd), Apagão (the blackout), Tempestade, Incêndio or Avaria (a fault on the site); NULL outside it',
    KEY_EVENT_KEY   VARCHAR      COMMENT 'In the answer key: the public event behind it (DIM_PUBLIC_EVENT); NULL for a fault',
    KEY_SIZE        VARCHAR      COMMENT 'In the answer key: how much of its usual traffic the event moved: 10 a 20%, 20 a 50% or 50% ou mais',
    IS_IN_KEY       BOOLEAN      NOT NULL COMMENT 'A crowd or an outage moved at least ANOMALY_MODEL_RUN.KEY_SHARE of the day''s usual traffic',
    NEAR_EVENT_KEY  VARCHAR      COMMENT 'A public event in the hexagon''s district from the day before it to two days after (the latest to start)',
    RECENT_OUTAGE   BOOLEAN      NOT NULL COMMENT 'Its cells were down (HEX_TRAFFIC_DAY.IS_DOWN_DAY) that day or in the 14 days before: an outage the operator recorded, after which the model''s forecast can lag the recovery',
    MODEL_RESULT    VARCHAR      COMMENT 'A model flag: Acerto (in the key, the right way), Evento público (outside the key, by a public event in the district), Indisponibilidade recente (outside the key, after an outage its cells recorded in the 14 days before) or Sem explicação; NULL when not flagged',
    RULE_RESULT     VARCHAR      COMMENT 'The same for the rule''s flags',
    CONSTRAINT PK_FCT_HEX_ANOMALY_DAY PRIMARY KEY (H3_R6, DAY) RELY
) COMMENT = 'The network anomaly radar: every H3 hexagon''s daily mobile traffic against its usual level, the anomaly model''s range and flag, the benchmark rule''s flag, the answer key of crowds and outages, and what each flag turned out to be'
AS
WITH site_hex AS (
    SELECT ws.SITE_N, s.SITE_ID, s.H3_R6 FROM SID_RAW.SYNTH.W_SITE ws JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE s ON s.SITE_CODE = ws.SITE_CODE
), place AS (
    SELECT H3_R6, COUNT(*) AS SITES,
           MODE(DISTRICT) AS DISTRICT, MODE(MUNICIPALITY) AS MUNICIPALITY,
           ST_Y(H3_CELL_TO_POINT(H3_R6)) AS LATITUDE, ST_X(H3_CELL_TO_POINT(H3_R6)) AS LONGITUDE
    FROM SID_ANALYTICS.SEMANTIC.DIM_SITE GROUP BY 1
), site_share AS (
    -- Each site's share of its hexagon's traffic in the month, for the traffic an outage took.
    SELECT s.SITE_ID, DATE_TRUNC(month, c.KPI_DATE) AS MONTH_START,
           SUM(c.TRAFFIC_GB) / SUM(SUM(c.TRAFFIC_GB)) OVER (PARTITION BY s.H3_R6, DATE_TRUNC(month, c.KPI_DATE)) AS SHARE
    FROM SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY c
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CELL dc ON dc.CELL_ID = c.CELL_ID
    JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE s ON s.SITE_ID = dc.SITE_ID
    GROUP BY s.SITE_ID, s.H3_R6, DATE_TRUNC(month, c.KPI_DATE)
), crowd AS (
    SELECT sh.H3_R6, c.D AS DAY, SUM(c.DATA_MB) / 1024 AS GB, MAX_BY(c.EVENT_KEY, c.DATA_MB) AS EVENT_KEY
    FROM SID_RAW.SYNTH.W_CROWD_SITE_DAY c JOIN site_hex sh ON sh.SITE_N = c.SITE_N
    GROUP BY 1, 2
), outage AS (
    SELECT sh.H3_R6, d.D AS DAY, t.USUAL_GB, SUM(t.USUAL_GB * ss.SHARE * 0.6 * LEAST(d.DOWN_MIN, 1440) / 1440) AS GB,
           MAX_BY(d.EVENT_KEY, d.DOWN_MIN) AS EVENT_KEY, BOOLOR_AGG(d.IS_BLACKOUT) AS IS_BLACKOUT
    FROM SID_RAW.SYNTH.W_SITE_DOWN_DAY d
    JOIN site_hex sh ON sh.SITE_N = d.SITE_N
    JOIN site_share ss ON ss.SITE_ID = sh.SITE_ID AND ss.MONTH_START = DATE_TRUNC(month, d.D)
    JOIN SID_ANALYTICS.SEMANTIC.HEX_TRAFFIC_DAY t ON t.H3_R6 = sh.H3_R6 AND t.DAY = d.D
    GROUP BY 1, 2, 3
), event_district AS (
    SELECT e.EVENT_KEY, e.START_DATE, e.END_DATE, TRIM(f.value::VARCHAR) AS DISTRICT
    FROM SID_ANALYTICS.SEMANTIC.DIM_PUBLIC_EVENT e, LATERAL FLATTEN(INPUT => SPLIT(e.DISTRICTS, '|')) f
), recent AS (
    SELECT H3_R6, DAY, MAX(IFF(IS_DOWN_DAY, 1, 0)) OVER (PARTITION BY H3_R6 ORDER BY DAY ROWS BETWEEN 14 PRECEDING AND CURRENT ROW) = 1 AS RECENT_OUTAGE
    FROM SID_ANALYTICS.SEMANTIC.HEX_TRAFFIC_DAY
), j AS (
    SELECT t.*, ro.RECENT_OUTAGE, p.DISTRICT, p.MUNICIPALITY, p.SITES, p.LATITUDE, p.LONGITUDE,
           o.FORECAST, o.LOWER_BOUND, o.UPPER_BOUND, o.PERCENTILE,
           COALESCE(c.GB, 0) AS CROWD_GB, COALESCE(g.GB, 0) AS OUTAGE_GB, c.EVENT_KEY AS CROWD_EVENT, g.EVENT_KEY AS OUTAGE_EVENT, g.IS_BLACKOUT,
           COALESCE(c.GB, 0) / t.USUAL_GB AS CROWD_SHARE, COALESCE(g.GB, 0) / t.USUAL_GB AS OUTAGE_SHARE,
           run.CUT_OFF, run.KEY_SHARE,
           CASE t.MODEL WHEN 'A' THEN t.IS_OUTLIER_A WHEN 'B' THEN t.IS_OUTLIER_B ELSE FALSE END AS IS_RULE_FLAGGED,
           COALESCE(o.PERCENTILE <= run.CUT_OFF OR o.PERCENTILE >= 1 - run.CUT_OFF, FALSE) AS IS_FLAGGED
    FROM SID_ANALYTICS.SEMANTIC.HEX_TRAFFIC_DAY t
    JOIN place p ON p.H3_R6 = t.H3_R6
    JOIN recent ro ON ro.H3_R6 = t.H3_R6 AND ro.DAY = t.DAY
    LEFT JOIN SID_ANALYTICS.SEMANTIC.HEX_ANOMALY_OUTPUT o ON o.H3_R6 = t.H3_R6 AND o.DAY = t.DAY
    LEFT JOIN crowd c ON c.H3_R6 = t.H3_R6 AND c.DAY = t.DAY
    LEFT JOIN outage g ON g.H3_R6 = t.H3_R6 AND g.DAY = t.DAY
    LEFT JOIN SID_ANALYTICS.SEMANTIC.ANOMALY_MODEL_RUN run ON run.MODEL = COALESCE(t.MODEL, 'A')
), near AS (
    SELECT j.H3_R6, j.DAY, MAX_BY(ed.EVENT_KEY, ed.START_DATE) AS EVENT_KEY
    FROM j JOIN event_district ed ON ed.DISTRICT = j.DISTRICT AND j.DAY BETWEEN ed.START_DATE - 1 AND ed.END_DATE + 2
    GROUP BY 1, 2
), keyed AS (
    SELECT j.*, n.EVENT_KEY AS NEAR_EVENT_KEY, oe.CATEGORY AS OUTAGE_CATEGORY,
           GREATEST(j.CROWD_SHARE, j.OUTAGE_SHARE) >= j.KEY_SHARE AS IS_IN_KEY,
           j.RATIO >= 1 AS IS_UP,
           (j.RATIO >= 1 AND j.CROWD_SHARE >= j.KEY_SHARE) OR (j.RATIO < 1 AND j.OUTAGE_SHARE >= j.KEY_SHARE) AS IS_KEY_HIT
    FROM j
    LEFT JOIN near n ON n.H3_R6 = j.H3_R6 AND n.DAY = j.DAY
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_PUBLIC_EVENT oe ON oe.EVENT_KEY = j.OUTAGE_EVENT
)
SELECT k.H3_R6, k.DAY, k.MONTH_START, k.DISTRICT, k.MUNICIPALITY, k.SITES, k.LATITUDE, k.LONGITUDE, k.DAY_KIND,
       ROUND(k.TRAFFIC_GB, 2), ROUND(k.USUAL_GB, 2), ROUND(100 * (k.RATIO - 1), 2),
       k.MODEL, k.MODEL IS NOT NULL,
       ROUND(k.FORECAST * k.USUAL_GB, 2), ROUND(k.LOWER_BOUND * k.USUAL_GB, 2), ROUND(k.UPPER_BOUND * k.USUAL_GB, 2), k.PERCENTILE,
       k.IS_FLAGGED, k.IS_RULE_FLAGGED,
       IFF(k.IS_UP, 'Acima do habitual', 'Abaixo do habitual'),
       ROUND(k.CROWD_GB, 2), ROUND(k.OUTAGE_GB, 2),
       CASE WHEN NOT k.IS_IN_KEY THEN NULL
            WHEN k.CROWD_SHARE >= k.OUTAGE_SHARE THEN 'Multidão'
            WHEN k.IS_BLACKOUT THEN 'Apagão'
            ELSE COALESCE(k.OUTAGE_CATEGORY, 'Avaria') END,
       CASE WHEN NOT k.IS_IN_KEY THEN NULL WHEN k.CROWD_SHARE >= k.OUTAGE_SHARE THEN k.CROWD_EVENT ELSE k.OUTAGE_EVENT END,
       CASE WHEN NOT k.IS_IN_KEY THEN NULL WHEN GREATEST(k.CROWD_SHARE, k.OUTAGE_SHARE) >= 0.5 THEN '50% ou mais'
            WHEN GREATEST(k.CROWD_SHARE, k.OUTAGE_SHARE) >= 0.2 THEN '20 a 50%' ELSE '10 a 20%' END,
       k.IS_IN_KEY, k.NEAR_EVENT_KEY, k.RECENT_OUTAGE,
       CASE WHEN NOT k.IS_FLAGGED THEN NULL WHEN k.IS_KEY_HIT THEN 'Acerto' WHEN k.NEAR_EVENT_KEY IS NOT NULL THEN 'Evento público'
            WHEN k.RECENT_OUTAGE THEN 'Indisponibilidade recente' ELSE 'Sem explicação' END,
       CASE WHEN NOT k.IS_RULE_FLAGGED THEN NULL WHEN k.IS_KEY_HIT THEN 'Acerto' WHEN k.NEAR_EVENT_KEY IS NOT NULL THEN 'Evento público'
            WHEN k.RECENT_OUTAGE THEN 'Indisponibilidade recente' ELSE 'Sem explicação' END
FROM keyed k;

-- -----------------------------------------------------------------------------
-- FCT_ANOMALY_EVENT: one row per public event, with how the model and the rule did on it.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_ANOMALY_EVENT (
    EVENT_KEY          VARCHAR      NOT NULL COMMENT 'The public event (DIM_PUBLIC_EVENT)',
    NAME               VARCHAR      NOT NULL COMMENT 'Its name',
    CATEGORY           VARCHAR      NOT NULL COMMENT 'Multidão, Tempestade, Incêndio, Apagão, Ciberataque or Migração de verão',
    START_DATE         DATE         NOT NULL COMMENT 'First day',
    END_DATE           DATE         NOT NULL COMMENT 'Last day',
    START_MONTH        DATE         NOT NULL COMMENT 'Month of the first day',
    DISTRICTS          VARCHAR      NOT NULL COMMENT 'The districts it touched, separated by |',
    ATTENDANCE         NUMBER(38,0) COMMENT 'Crowds: the published attendance',
    MODEL              VARCHAR      COMMENT 'The model that checked it (A or B); NULL when it fell in the days only learned from',
    IS_CHECKED         BOOLEAN      NOT NULL COMMENT 'TRUE when a model checked its days',
    KEY_HEX_DAYS       NUMBER(9,0)  NOT NULL COMMENT 'Hexagon-days it put in the answer key (it moved at least a tenth of their traffic)',
    FOUND_HEX_DAYS     NUMBER(9,0)  NOT NULL COMMENT 'Of those, the ones the model flagged the right way',
    RULE_FOUND_HEX_DAYS NUMBER(9,0) NOT NULL COMMENT 'Of those, the ones the rule flagged the right way',
    IS_FOUND           BOOLEAN      COMMENT 'The model flagged at least one of its hexagon-days in the key; NULL when it put none in the key',
    IS_FOUND_BY_RULE   BOOLEAN      COMMENT 'The same for the rule',
    FLAGS_NEARBY       NUMBER(9,0)  NOT NULL COMMENT 'Model flags outside the key explained by it (a hexagon in its districts, from the day before it to two days after)',
    PEAK_H3_R6         VARCHAR      COMMENT 'The hexagon of its largest deviation among its key days and flags',
    PEAK_DAY           DATE         COMMENT 'The day of that deviation',
    PEAK_DEVIATION_PCT FLOAT        COMMENT 'That deviation, % from the usual level',
    CONSTRAINT PK_FCT_ANOMALY_EVENT PRIMARY KEY (EVENT_KEY) RELY
) COMMENT = 'Public events and how the network anomaly radar did on them: the hexagon-days each put in the answer key, how many the model and the rule found, and the flags it explains'
AS
WITH days AS (
    SELECT COALESCE(KEY_EVENT_KEY, IFF(MODEL_RESULT = 'Evento público', NEAR_EVENT_KEY, NULL)) AS EVENT_KEY, d.*
    FROM SID_ANALYTICS.SEMANTIC.FCT_HEX_ANOMALY_DAY d
    WHERE d.IS_CHECKED AND (d.KEY_EVENT_KEY IS NOT NULL OR d.MODEL_RESULT = 'Evento público')
), agg AS (
    SELECT EVENT_KEY,
           COUNT_IF(IS_IN_KEY AND KEY_EVENT_KEY = EVENT_KEY) AS KEY_HEX_DAYS,
           COUNT_IF(IS_IN_KEY AND KEY_EVENT_KEY = EVENT_KEY AND MODEL_RESULT = 'Acerto') AS FOUND,
           COUNT_IF(IS_IN_KEY AND KEY_EVENT_KEY = EVENT_KEY AND RULE_RESULT = 'Acerto') AS RULE_FOUND,
           COUNT_IF(MODEL_RESULT = 'Evento público') AS NEARBY,
           MAX_BY(H3_R6, ABS(DEVIATION_PCT)) AS PEAK_H3_R6, MAX_BY(DAY, ABS(DEVIATION_PCT)) AS PEAK_DAY,
           MAX_BY(DEVIATION_PCT, ABS(DEVIATION_PCT)) AS PEAK_DEVIATION_PCT
    FROM days GROUP BY 1
), runs AS (
    SELECT MODEL, CHECK_FROM, CHECK_TO FROM SID_ANALYTICS.SEMANTIC.ANOMALY_MODEL_RUN
)
SELECT e.EVENT_KEY, e.NAME, e.CATEGORY, e.START_DATE, e.END_DATE, e.START_MONTH, e.DISTRICTS, e.ATTENDANCE,
       r.MODEL, r.MODEL IS NOT NULL,
       COALESCE(a.KEY_HEX_DAYS, 0), COALESCE(a.FOUND, 0), COALESCE(a.RULE_FOUND, 0),
       IFF(COALESCE(a.KEY_HEX_DAYS, 0) > 0, a.FOUND > 0, NULL), IFF(COALESCE(a.KEY_HEX_DAYS, 0) > 0, a.RULE_FOUND > 0, NULL),
       COALESCE(a.NEARBY, 0), a.PEAK_H3_R6, a.PEAK_DAY, a.PEAK_DEVIATION_PCT
FROM SID_ANALYTICS.SEMANTIC.DIM_PUBLIC_EVENT e
LEFT JOIN runs r ON e.START_DATE BETWEEN r.CHECK_FROM AND r.CHECK_TO
LEFT JOIN agg a ON a.EVENT_KEY = e.EVENT_KEY;
