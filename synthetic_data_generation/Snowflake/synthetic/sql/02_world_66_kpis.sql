-- =============================================================================
-- SnowTelco world model, part 6c: network KPIs. Daily per radio cell and per OLT
-- for the whole window, hourly per cell on 28-29 April 2025 (blackout). Driven by
-- the traffic of the lines each site serves, visitors in roaming, and outages.
-- Typical values (est., public benchmarks of European LTE/NR and GPON networks):
-- availability > 99.5%, VoLTE drop rate 0.2-0.6%, busy-hour radio load 20-60%.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- (Minutes each site was down per day: W_SITE_DOWN_DAY, built with the outages in 02_world_50.)

-- Visitors in roaming for every day: sampled days as generated, other days from the
-- site's November level (taken back to mid-2025 use per visitor, then grown ~1.8% a month
-- as in 02_world_65) times the month's tourism factor (fitted to the samples: August ~3x
-- November, winter ~0.85x) and the emigrants' summer return in its district.
CREATE OR REPLACE TABLE W_ROAM_IN_SITE_DAY AS
WITH base AS (
  SELECT SITE_N, SUM((DATA_MB / POWER(1.018, DATEDIFF(month, '2025-06-01', D)))::NUMBER(38,12))::FLOAT / 21 AS DATA_MB,
         SUM((VOICE_MIN)::NUMBER(38,12))::FLOAT / 21 AS VOICE_MIN, SUM((VISITORS)::NUMBER(38,12))::FLOAT / 21 AS VISITORS
  FROM W_INBOUND_ROAMING WHERE MONTH(D) = 11 GROUP BY 1
), mf AS (
  SELECT column1 AS M, column2 AS F FROM VALUES (1, 0.86), (2, 0.86), (3, 1.20), (4, 1.42), (5, 1.41), (6, 1.90),
                                              (7, 2.60), (8, 3.14), (9, 2.20), (10, 1.45), (11, 1.00), (12, 0.95)
), sampled AS (
  SELECT SITE_N, D, SUM((DATA_MB)::NUMBER(38,12))::FLOAT AS DATA_MB, SUM((VOICE_MIN)::NUMBER(38,12))::FLOAT AS VOICE_MIN, SUM((VISITORS)::NUMBER(38,12))::FLOAT AS VISITORS FROM W_INBOUND_ROAMING GROUP BY 1, 2
), em AS (
  SELECT s.SITE_N, mo.MONTH_NO, 1 + COALESCE(sx.EMIG, 0) * mo.EMIG_F AS F
  FROM W_SITE s CROSS JOIN W_SEASON_MONTH mo LEFT JOIN W_SEASON_DISTRICT sx ON sx.DISTRICT = s.DISTRICT
)
SELECT b.SITE_N, d.D,
       COALESCE(s.DATA_MB, b.DATA_MB * POWER(1.018, DATEDIFF(month, '2025-06-01', d.D)) * mf.F * em.F * EXP(0.10 * SYN_N2(b.SITE_N, d.DAY_IDX, 'rid'))) AS DATA_MB,
       COALESCE(s.VOICE_MIN, b.VOICE_MIN * mf.F * em.F * EXP(0.10 * SYN_N2(b.SITE_N, d.DAY_IDX, 'riv'))) AS VOICE_MIN,
       COALESCE(s.VISITORS, ROUND(b.VISITORS * mf.F * em.F * EXP(0.10 * SYN_N2(b.SITE_N, d.DAY_IDX, 'rin')))) AS VISITORS,
       s.SITE_N IS NOT NULL AS IS_SAMPLED
FROM base b
CROSS JOIN W_DAY d
JOIN mf ON mf.M = MONTH(d.D)
JOIN em ON em.SITE_N = b.SITE_N AND em.MONTH_NO = MONTH(d.D)
LEFT JOIN sampled s ON s.SITE_N = b.SITE_N AND s.D = d.D;

-- Crowds at real events (W_CROWD_DAY): SnowTelco's share of the people there (its active
-- mobile lines, M2M excluded, over ANACOM's mobile accesses in use) on the radio sites
-- nearest the venue, weighted 1/rank. Operators bring temporary cells to big crowds (NOS put
-- 140 mobile cells at NOS Alive 2026), so those sites get 2.5x capacity that day (est.).
CREATE OR REPLACE TABLE W_CROWD_SITE_DAY AS
WITH share AS (
  SELECT (SELECT COUNT(*) FROM W_LINE WHERE LINE_TYPE = 'MOBILE' AND COMPONENT <> 'M2M_1GB'
            AND START_DATE <= '2025-12-31' AND COALESCE(END_DATE, '9999-12-31') > '2025-12-31')
         / (SELECT VALUE FROM REF_USAGE_BENCHMARK WHERE METRIC = 'mobile_accesses_effective_use_excl_m2m' AND PERIOD = '2025Q4') AS SHARE
), near AS (
  SELECT c.EVENT_KEY, c.D, c.PEOPLE, c.MB_PP, c.MIN_PP, c.N_SITES, s.SITE_N,
         ROW_NUMBER() OVER (PARTITION BY c.EVENT_KEY, c.D ORDER BY HAVERSINE(c.LATITUDE, c.LONGITUDE, s.LATITUDE, s.LONGITUDE), s.SITE_N) AS RK
  FROM W_CROWD_DAY c
  JOIN W_SITE s ON ABS(s.LATITUDE - c.LATITUDE) < 0.3 AND ABS(s.LONGITUDE - c.LONGITUDE) < 0.3
  QUALIFY RK <= c.N_SITES
)
SELECT n.EVENT_KEY, n.D, n.SITE_N, n.RK,
       n.PEOPLE * sh.SHARE * (1 / n.RK) / SUM(1 / n.RK) OVER (PARTITION BY n.EVENT_KEY, n.D) AS VISITORS,
       VISITORS * n.MB_PP AS DATA_MB, VISITORS * n.MIN_PP AS VOICE_MIN
FROM near n CROSS JOIN share sh;

-- Subscriber traffic per site and day: the daily usage where it exists, otherwise the
-- month spread over its days (weekends and holidays +12%) and reduced while the site was down.
-- A customer abroad is not on the home site: the trip's days come off the month (data the
-- customer stopped using abroad at the EU fair-use limit, W_USAGE_MONTH.FUP_CUT_MB, was never
-- part of the home share).
-- People move: in summer part of each district's traffic is carried by coastal and interior
-- sites (W_SEASON_DISTRICT), and on crowd days the visitors' traffic is carried at the venue and
-- taken off the rest of the network, so the national total still equals the subscribers' use.
CREATE OR REPLACE TABLE W_SITE_TRAFFIC_DAY AS
WITH sm AS (
  SELECT ls.SITE_N, u.MONTH_START, SUM((u.HOME_MB)::NUMBER(38,12))::FLOAT AS DATA_MB, SUM((u.VOICE_MIN * u.HOME_F)::NUMBER(38,12))::FLOAT AS VOICE_MIN,
         SUM((u.HOME_MB * u.SHARE_5G)::NUMBER(38,12))::FLOAT / NULLIF(SUM((u.HOME_MB)::NUMBER(38,12))::FLOAT, 0) AS SHARE_5G
  FROM (SELECT u.*, 1 - COALESCE(LEAST(1, u.ROAM_DAYS / NULLIF(mo.DAYS_IN_MONTH * u.ACTIVE_FRACTION, 0)), 0) AS HOME_F,
               (u.DATA_MB + COALESCE(u.FUP_CUT_MB, 0)) * HOME_F AS HOME_MB
        FROM W_USAGE_MONTH u JOIN W_MONTH mo ON mo.MONTH_START = u.MONTH_START
        WHERE u.LINE_TYPE = 'MOBILE') u
  JOIN W_LINE_SITE ls ON ls.LINE_N = u.LINE_N
  GROUP BY 1, 2
), dw AS (
  SELECT d.*, IFF(d.IS_WEEKEND OR d.IS_HOLIDAY, 1.12, 0.95) / SUM(IFF(d.IS_WEEKEND OR d.IS_HOLIDAY, 1.12, 0.95)) OVER (PARTITION BY d.MONTH_START) AS W
  FROM W_DAY d
), daily AS (
  SELECT ls.SITE_N, u.D, SUM((IFF(u.ROAM_COUNTRY IS NULL, u.DATA_MB, 0))::NUMBER(38,12))::FLOAT AS DATA_MB, SUM((IFF(u.ROAM_COUNTRY IS NULL, u.VOICE_MIN, 0))::NUMBER(38,12))::FLOAT AS VOICE_MIN
  FROM W_USAGE_DAY u JOIN W_LINE_SITE ls ON ls.LINE_N = u.LINE_N
  WHERE u.LINE_TYPE = 'MOBILE' GROUP BY 1, 2
), base AS (
  SELECT sm.SITE_N, s.DISTRICT, dw.D, dw.DAY_IDX, dw.MONTH_START, COALESCE(sd.DOWN_MIN, 0) AS DOWN_MIN, COALESCE(sd.IS_BLACKOUT, FALSE) AS IS_BLACKOUT,
         COALESCE(dl.DATA_MB, sm.DATA_MB * dw.W * (1 - 0.6 * COALESCE(sd.DOWN_MIN, 0) / 1440) * EXP(0.06 * SYN_N2(sm.SITE_N, dw.DAY_IDX, 'std'))) AS SUB_MB,
         COALESCE(dl.VOICE_MIN, sm.VOICE_MIN * dw.W * (1 - 0.9 * COALESCE(sd.DOWN_MIN, 0) / 1440) * EXP(0.06 * SYN_N2(sm.SITE_N, dw.DAY_IDX, 'stv'))) AS SUB_MIN,
         COALESCE(ri.DATA_MB, 0) * (1 - COALESCE(sd.DOWN_MIN, 0) / 1440) AS RI_MB,
         COALESCE(ri.VOICE_MIN, 0) * (1 - COALESCE(sd.DOWN_MIN, 0) / 1440) AS RI_MIN,
         COALESCE(sm.SHARE_5G, 0) AS SHARE_5G, dl.SITE_N IS NOT NULL AS FROM_DAILY_USAGE,
         COALESCE(sx.OUT_SHARE, 0) * COALESCE(mo.MOVE_F, 0) AS OUT_F, COALESCE(sx.IN_SHARE, 0) AS IN_SHARE
  FROM sm
  JOIN dw ON dw.MONTH_START = sm.MONTH_START
  JOIN W_SITE s ON s.SITE_N = sm.SITE_N
  LEFT JOIN daily dl ON dl.SITE_N = sm.SITE_N AND dl.D = dw.D
  LEFT JOIN W_SITE_DOWN_DAY sd ON sd.SITE_N = sm.SITE_N AND sd.D = dw.D
  LEFT JOIN W_ROAM_IN_SITE_DAY ri ON ri.SITE_N = sm.SITE_N AND ri.D = dw.D
  LEFT JOIN W_SEASON_DISTRICT sx ON sx.DISTRICT = s.DISTRICT
  LEFT JOIN W_SEASON_MONTH mo ON mo.MONTH_NO = MONTH(dw.D)
), moved AS (
  -- Each day: the traffic that left with the summer movers (IN_SHARE sums to 1, so it all
  -- lands), spread inside each receiving district over its sites by their usual traffic.
  SELECT b.*,
         (SUM((b.SUB_MB * b.OUT_F)::NUMBER(38,12)) OVER (PARTITION BY b.D))::FLOAT AS OUT_MB_DAY,
         (SUM((b.SUB_MIN * b.OUT_F)::NUMBER(38,12)) OVER (PARTITION BY b.D))::FLOAT AS OUT_MIN_DAY,
         b.SUB_MB / NULLIF((SUM((b.SUB_MB)::NUMBER(38,12)) OVER (PARTITION BY b.D, b.DISTRICT))::FLOAT, 0) AS DISTRICT_W,
         b.SUB_MIN / NULLIF((SUM((b.SUB_MIN)::NUMBER(38,12)) OVER (PARTITION BY b.D, b.DISTRICT))::FLOAT, 0) AS DISTRICT_WV,
         (SUM((b.SUB_MB)::NUMBER(38,12)) OVER (PARTITION BY b.D))::FLOAT AS TOT_MB_DAY,
         (SUM((b.SUB_MIN)::NUMBER(38,12)) OVER (PARTITION BY b.D))::FLOAT AS TOT_MIN_DAY
  FROM base b
), crowd AS (
  SELECT SITE_N, D, SUM((DATA_MB)::NUMBER(38,12))::FLOAT AS DATA_MB, SUM((VOICE_MIN)::NUMBER(38,12))::FLOAT AS VOICE_MIN FROM W_CROWD_SITE_DAY GROUP BY 1, 2
), crowd_day AS (
  SELECT D, SUM((DATA_MB)::NUMBER(38,12))::FLOAT AS DATA_MB, SUM((VOICE_MIN)::NUMBER(38,12))::FLOAT AS VOICE_MIN FROM W_CROWD_SITE_DAY GROUP BY 1
)
SELECT m.SITE_N, m.D, m.DAY_IDX, m.MONTH_START, m.DOWN_MIN, m.IS_BLACKOUT,
       m.SUB_MB * (1 - m.OUT_F) + m.IN_SHARE * COALESCE(m.DISTRICT_W, 0) * m.OUT_MB_DAY
         - m.SUB_MB * COALESCE(cd.DATA_MB, 0) / NULLIF(m.TOT_MB_DAY, 0)
         + COALESCE(c.DATA_MB, 0) * (1 - m.DOWN_MIN / 1440) + m.RI_MB AS DATA_MB,
       m.SUB_MIN * (1 - m.OUT_F) + m.IN_SHARE * COALESCE(m.DISTRICT_WV, 0) * m.OUT_MIN_DAY
         - m.SUB_MIN * COALESCE(cd.VOICE_MIN, 0) / NULLIF(m.TOT_MIN_DAY, 0)
         + COALESCE(c.VOICE_MIN, 0) * (1 - m.DOWN_MIN / 1440) + m.RI_MIN AS VOICE_MIN,
       m.SHARE_5G, m.FROM_DAILY_USAGE,
       -- Temporary cells at the venue on crowd days.
       IFF(c.SITE_N IS NOT NULL, 2.5, 1.0) AS CAPACITY_F, COALESCE(c.DATA_MB, 0) AS CROWD_MB
FROM moved m
LEFT JOIN crowd c ON c.SITE_N = m.SITE_N AND c.D = m.D
LEFT JOIN crowd_day cd ON cd.D = m.D;

-- -----------------------------------------------------------------------------
-- Radio capacity. Each sector's busy-hour demand against the capacity of its carriers
-- (W_CARRIER, 02_world_51): the LTE base cell stands for the sector's 800/1800 MHz carriers
-- (40-60 Mbps by urbanity), 3.6 GHz NR 400 Mbps, 700 MHz NR 30 Mbps, and the LTE capacity
-- carriers 25 Mbps (2100 MHz) and 35 Mbps (2600 MHz) (est.). NR carries the 5G share of the
-- users' traffic (devices and plans, 02_world_60): over the whole network exactly that share
-- each day, split so a site with 3.6 GHz carries 1.5 times the NR share of one with 700 MHz
-- only, a coverage layer (est.). Busy hour: 8.5% of the day, and a crowd's own traffic another 6.5% (it is
-- packed into the event hours); radio load (PRB) saturates as demand nears capacity:
-- PRB = 1 - exp(-1.5 x demand / capacity).
--
-- Capacity planning: at the end of each quarter planners list the sites with a sector whose
-- LTE busy-hour load, as the cells report it (the PRB counters of W_CELL_KPI_DAY, with their
-- day-to-day spread), passed 80% (the usual planning threshold; REF_USAGE_BENCHMARK
-- prb_planning_threshold_pct) on 10 days or more, and order the next step: a 2100 MHz
-- carrier, then 2600 MHz, then 3.6 GHz NR on sites with 700 MHz NR (sites without it lack the
-- antenna space or power, 02_world_50) (est.). It goes live on a maintenance night 3-9 weeks
-- into the next quarter (Monday to Thursday, not a holiday), and the load falls from that day.
-- Each step is decided on the load with the steps before it in place. The 3.6 GHz rollout by
-- plan (below) is decided first, so the planners' NR split is the one the cells will carry.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_CAPACITY_UPGRADE (UPGRADE_N NUMBER(38,0), SITE_N NUMBER(38,0), STEP NUMBER(1,0), BAND VARCHAR, LAYER NUMBER(1,0),
                                            ORDER_Q DATE, LIVE_ON DATE, HOT_SECTOR_DAYS NUMBER(5,0));

-- The 3.6 GHz rollout also goes on by plan, beyond congestion: each quarter from 2025 the 40
-- busiest sites with only 700 MHz NR get it (est.; 3.6 GHz base stations in Portugal grew
-- from 5,387 to 5,896 between 3Q2025 and 2Q2026, ANACOM), on a maintenance night 3-9 weeks
-- into the quarter.
INSERT INTO W_CAPACITY_UPGRADE
WITH cand AS (
  SELECT s.SITE_N, SUM((t.DATA_MB)::NUMBER(38,12))::FLOAT AS MB
  FROM W_SITE s JOIN W_SITE_TRAFFIC_DAY t ON t.SITE_N = s.SITE_N
  WHERE s.HAS_N28 AND t.D < '2025-01-01'
  GROUP BY 1
), q AS (
  SELECT DISTINCT DATE_TRUNC(quarter, D) AS Q FROM W_DAY WHERE D >= '2025-01-01' AND D < DATE_TRUNC(quarter, (SELECT END_DATE FROM W_PARAM))
), r AS (
  SELECT c.SITE_N, ROW_NUMBER() OVER (ORDER BY c.MB DESC, c.SITE_N) - 1 AS RK FROM cand c
), pick AS (
  SELECT r.SITE_N, q.Q AS ORDER_Q
  FROM r JOIN q ON q.Q = DATEADD(quarter, FLOOR(r.RK / 40), '2025-01-01'::DATE)
), night AS (
  SELECT p.SITE_N, p.ORDER_Q, d.D, ROW_NUMBER() OVER (PARTITION BY p.SITE_N ORDER BY HASH(p.SITE_N, 'n78plan', d.D)) AS RN
  FROM pick p
  JOIN W_CAL d ON d.D BETWEEN DATEADD(day, 21, p.ORDER_Q) AND DATEADD(day, 63, p.ORDER_Q) AND d.DOW BETWEEN 1 AND 4 AND NOT d.IS_HOLIDAY
)
SELECT ROW_NUMBER() OVER (ORDER BY n.SITE_N), n.SITE_N, 3, 'n78', 1, DATEADD(quarter, -1, n.ORDER_Q), n.D, NULL
FROM night n WHERE n.RN = 1;

CREATE OR REPLACE TABLE W_SECTOR_DEMAND AS
WITH sec AS (
  SELECT s.SITE_N, k.INDEX + 1 AS SECTOR, m.URBANITY,
         (0.8 + 0.4 * SYN_U2(s.SITE_N, k.INDEX + 1, 'secw')) / (SUM((0.8 + 0.4 * SYN_U2(s.SITE_N, k.INDEX + 1, 'secw'))::NUMBER(38,12)) OVER (PARTITION BY s.SITE_N))::FLOAT AS SECTOR_W
  FROM W_SITE s JOIN W_MUNI m ON m.DICOFRE = s.DICOFRE
  CROSS JOIN TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, 3))) k
), nr AS (
  SELECT c.SITE_N, MIN(IFF(c.LAYER = 1, c.START_DATE, NULL)) AS N78_FROM, MIN(IFF(c.LAYER = 2, c.START_DATE, NULL)) AS N28_FROM,
         ANY_VALUE(p.LIVE_ON) AS N78_PLAN_ON
  FROM W_CELL c
  LEFT JOIN W_CAPACITY_UPGRADE p ON p.SITE_N = c.SITE_N AND p.STEP = 3 AND p.LIVE_ON <= (SELECT END_DATE FROM W_PARAM)
  WHERE c.UPGRADE_N IS NULL GROUP BY 1
)
SELECT sec.SITE_N, sec.SECTOR, sec.URBANITY, t.D, t.DAY_IDX, DATE_TRUNC(quarter, t.D) AS Q, t.CAPACITY_F, t.DOWN_MIN, t.IS_BLACKOUT,
       t.SHARE_5G, nr.N78_FROM, nr.N28_FROM, 40 + 20 * sec.URBANITY AS BASE_MBPS,
       t.DATA_MB * sec.SECTOR_W AS DATA_MB, t.VOICE_MIN * sec.SECTOR_W AS VOICE_MIN,
       (t.DATA_MB * 0.085 + t.CROWD_MB * 0.065) * sec.SECTOR_W * 8 / 3600 AS BH_MBPS,
       -- NR share with the 5G layers as built and the planned 3.6 GHz rollout, for planning.
       CASE WHEN t.D >= COALESCE(LEAST(nr.N78_FROM, nr.N78_PLAN_ON), nr.N78_FROM, nr.N78_PLAN_ON) THEN 1.5
            WHEN t.D >= nr.N28_FROM THEN 1.0 ELSE 0 END AS NR_W_PLAN,
       LEAST(0.75, t.SHARE_5G * NR_W_PLAN * (SUM((t.DATA_MB * sec.SECTOR_W * t.SHARE_5G)::NUMBER(38,12)) OVER (PARTITION BY t.D))::FLOAT
                   / NULLIF((SUM((t.DATA_MB * sec.SECTOR_W * t.SHARE_5G * NR_W_PLAN)::NUMBER(38,12)) OVER (PARTITION BY t.D))::FLOAT, 0)) AS NR_SHARE_PLAN
FROM sec JOIN W_SITE_TRAFFIC_DAY t ON t.SITE_N = sec.SITE_N
LEFT JOIN nr ON nr.SITE_N = sec.SITE_N;

-- Three planning passes, one per step. A sector-day is hot when any of its LTE cells reports
-- over 80% PRB: load above -ln(0.2)/1.5 = 1.073 with the cell's daily spread (the same
-- SYN_N2 term as W_CELL_KPI_DAY), the base cell (layer 0) and the 2100/2600 MHz cells once live.
EXECUTE IMMEDIATE $$
BEGIN
  FOR k IN 1 TO 3 DO
    INSERT INTO W_CAPACITY_UPGRADE
    WITH done AS (
      SELECT SITE_N, MAX(IFF(STEP = 1, LIVE_ON, NULL)) AS B1_ON, MAX(IFF(STEP = 2, LIVE_ON, NULL)) AS B7_ON,
             MAX(IFF(STEP = 3, LIVE_ON, NULL)) AS N78_ON
      FROM W_CAPACITY_UPGRADE GROUP BY 1
    ), ld AS (
      -- LTE load each day with the carriers in place (base, plus 2100 and 2600 MHz once live).
      SELECT d.SITE_N, d.SECTOR, d.Q,
             d.BH_MBPS * (1 - d.NR_SHARE_PLAN)
               / ((d.BASE_MBPS + IFF(d.D >= dn.B1_ON, 25, 0) + IFF(d.D >= dn.B7_ON, 35, 0)) * d.CAPACITY_F)
               * EXP(0.15 * GREATEST(SYN_N2(d.SITE_N * 100 + d.SECTOR - 1, d.DAY_IDX, 'prb'),
                                     IFF(d.D >= dn.B1_ON, SYN_N2(d.SITE_N * 100 + 30 + d.SECTOR - 1, d.DAY_IDX, 'prb'), -99),
                                     IFF(d.D >= dn.B7_ON, SYN_N2(d.SITE_N * 100 + 40 + d.SECTOR - 1, d.DAY_IDX, 'prb'), -99))) AS LOAD
      FROM W_SECTOR_DEMAND d LEFT JOIN done dn ON dn.SITE_N = d.SITE_N
      WHERE (:k = 1 AND dn.B1_ON IS NULL)
         OR (:k = 2 AND dn.B1_ON IS NOT NULL AND dn.B7_ON IS NULL AND d.D >= dn.B1_ON)
         OR (:k = 3 AND dn.B7_ON IS NOT NULL AND dn.N78_ON IS NULL AND d.D >= dn.B7_ON)
    ), hot AS (
      -- Reviews up to the last full quarter.
      SELECT SITE_N, Q, MAX(N) AS HOT_DAYS
      FROM (SELECT SITE_N, SECTOR, Q, COUNT_IF(LOAD > 1.073) AS N FROM ld
            WHERE Q < DATE_TRUNC(quarter, (SELECT END_DATE FROM W_PARAM)) GROUP BY 1, 2, 3)
      GROUP BY 1, 2
    ), pick AS (
      SELECT h.SITE_N, MIN(h.Q) AS ORDER_Q, MIN_BY(h.HOT_DAYS, h.Q) AS HOT_DAYS
      FROM hot h JOIN W_SITE s ON s.SITE_N = h.SITE_N
      WHERE h.HOT_DAYS >= (SELECT VALUE FROM REF_NETWORK_RULE WHERE RULE_CODE = 'CAPACITY_REVIEW_HOT_DAYS') AND (:k < 3 OR s.HAS_N28)
      GROUP BY 1
    ), night AS (
      SELECT p.SITE_N, p.ORDER_Q, p.HOT_DAYS, d.D,
             ROW_NUMBER() OVER (PARTITION BY p.SITE_N ORDER BY HASH(p.SITE_N, :k, d.D)) AS RN
      FROM pick p
      JOIN W_CAL d ON d.D BETWEEN DATEADD(day, 21, DATEADD(quarter, 1, p.ORDER_Q)) AND DATEADD(day, 63, DATEADD(quarter, 1, p.ORDER_Q))
       AND d.DOW BETWEEN 1 AND 4 AND NOT d.IS_HOLIDAY
    )
    SELECT (SELECT COALESCE(MAX(UPGRADE_N), 0) FROM W_CAPACITY_UPGRADE) + ROW_NUMBER() OVER (ORDER BY n.SITE_N),
           n.SITE_N, :k, CASE :k WHEN 1 THEN 'B1' WHEN 2 THEN 'B7' ELSE 'n78' END, CASE :k WHEN 1 THEN 3 WHEN 2 THEN 4 ELSE 1 END,
           n.ORDER_Q, n.D, n.HOT_DAYS
    FROM night n WHERE n.RN = 1;
  END FOR;
  RETURN 'capacity upgrades planned';
END;
$$;

-- Per site, the day each upgrade went live (NULL if none, or not before the end of the window).
CREATE OR REPLACE TABLE W_SITE_UPGRADE AS
SELECT SITE_N, MAX(IFF(STEP = 1, LIVE_ON, NULL)) AS B1_ON, MAX(IFF(STEP = 2, LIVE_ON, NULL)) AS B7_ON, MAX(IFF(STEP = 3, LIVE_ON, NULL)) AS N78_ON
FROM W_CAPACITY_UPGRADE WHERE LIVE_ON <= (SELECT END_DATE FROM W_PARAM) GROUP BY 1;

-- The upgrades' cells: three sectors each (2100 and 2600 MHz on layers 3 and 4; 3.6 GHz as
-- the site's layer 1). Rerunning this layer replaces them.
DELETE FROM W_CELL WHERE UPGRADE_N IS NOT NULL;
INSERT INTO W_CELL (CELL_N, SITE_N, SECTOR, LAYER, TECHNOLOGY, CELL_NAME, BAND, MCC, MNC, TAC, CELL_IDENTITY, START_DATE, UPGRADE_N)
SELECT u.SITE_N * 100 + u.LAYER * 10 + k.INDEX, u.SITE_N, k.INDEX + 1, u.LAYER, IFF(u.BAND = 'n78', '5G', '4G'),
       s.SITE_CODE || '_' || (k.INDEX + 1) || CASE u.LAYER WHEN 3 THEN 'U' WHEN 4 THEN 'T' ELSE 'N' END,
       u.BAND, 268, 19, 1000 + FLOOR(u.SITE_N / 50), u.SITE_N * 256 + u.LAYER * 16 + k.INDEX, u.LIVE_ON, u.UPGRADE_N
FROM W_CAPACITY_UPGRADE u JOIN W_SITE s ON s.SITE_N = u.SITE_N, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, 3))) k
WHERE u.LIVE_ON <= (SELECT END_DATE FROM W_PARAM);

-- Usage events follow the carriers: from a 2100/2600 MHz go-live, LTE data events on the
-- sector move to the new carriers in proportion to their capacity; from a 3.6 GHz go-live,
-- 85% of the sector's NR events move from 700 MHz to it (the rest are cell-edge users).
-- Rerunning this layer first puts them back on the cells 02_world_65 chose.
UPDATE W_EVENT e SET CELL_N = FLOOR(e.CELL_N / 100) * 100 + MOD(e.CELL_N, 10) + IFF(e.RAT = '5G', IFF(s.HAS_N78, 10, 20), 0)
FROM W_SITE s
WHERE s.SITE_N = FLOOR(e.CELL_N / 100) AND e.EVENT_TYPE = 'DADOS'
  AND e.CELL_N <> FLOOR(e.CELL_N / 100) * 100 + MOD(e.CELL_N, 10) + IFF(e.RAT = '5G', IFF(s.HAS_N78, 10, 20), 0);
UPDATE W_EVENT e SET CELL_N = x.NEW_CELL_N
FROM (
  SELECT ev.EVENT_N,
         ev.SITE_N * 100 + MOD(ev.CELL_N, 10)
           + 10 * CASE WHEN ev.RAT = '5G' THEN IFF(SYN_U(ev.EVENT_N, 'carrier') < 0.85, 1, 2)
                       WHEN ev.D >= up.B7_ON AND SYN_U(ev.EVENT_N, 'carrier') < 60 / (40 + 20 * m.URBANITY + 60)
                         THEN IFF(SYN_U(ev.EVENT_N, 'carrier2') < 25 / 60, 3, 4)
                       WHEN ev.D >= up.B1_ON AND ev.D < COALESCE(up.B7_ON, '9999-12-31') AND SYN_U(ev.EVENT_N, 'carrier') < 25 / (40 + 20 * m.URBANITY + 25)
                         THEN 3
                       ELSE 0 END AS NEW_CELL_N
  FROM (SELECT EVENT_N, CELL_N, RAT, START_TS::DATE AS D, FLOOR(CELL_N / 100) AS SITE_N FROM W_EVENT
        WHERE CELL_N IS NOT NULL AND EVENT_TYPE = 'DADOS') ev
  JOIN W_SITE_UPGRADE up ON up.SITE_N = ev.SITE_N
  JOIN W_SITE s ON s.SITE_N = ev.SITE_N
  JOIN W_MUNI m ON m.DICOFRE = s.DICOFRE
  WHERE (ev.RAT = '4G' AND ev.D >= up.B1_ON) OR (ev.RAT = '5G' AND ev.D >= up.N78_ON)
) x
WHERE e.EVENT_N = x.EVENT_N AND e.CELL_N <> x.NEW_CELL_N;

-- -----------------------------------------------------------------------------
-- Planned works: every change to a site is made on a maintenance night, 00:00-06:00
-- (REF_NETWORK_RULE MAINTENANCE_WINDOW_*), with the site or its cells down for a short
-- spell: capacity upgrades (~40 min, ~90 for 3.6 GHz), the two yearly software releases of
-- each radio vendor (Ericsson in April and October, Nokia in May and November, rolled out
-- over three weeks; ~12 min), and preventive maintenance of power and antennas about every
-- two years (~90 min) (est.). They raise a planned-outage alarm and count neither against
-- availability nor SLAs.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_PLANNED_WORK AS
WITH nights AS (
  -- Maintenance nights: Monday to Thursday, not a national holiday.
  SELECT D, ROW_NUMBER() OVER (ORDER BY D) AS NIGHT_K FROM W_CAL WHERE DOW BETWEEN 1 AND 4 AND NOT IS_HOLIDAY
), rel AS (
  -- Software releases: per vendor, two a year, a three-week wave over its sites (one of the
  -- wave's nights each).
  SELECT s.SITE_N, r.REL_N, r.REL_NAME, n.D
  FROM W_SITE s
  JOIN (SELECT column1::VARCHAR AS VENDOR, column2 AS REL_N, column3::VARCHAR AS REL_NAME, column4::DATE AS WAVE_FROM FROM VALUES
          ('Ericsson', 1, 'RAN 24.Q4', '2024-10-07'), ('Ericsson', 2, 'RAN 25.Q2', '2025-04-07'), ('Ericsson', 3, 'RAN 25.Q4', '2025-10-06'),
          ('Ericsson', 4, 'RAN 26.Q2', '2026-04-06'), ('Ericsson', 5, 'RAN 26.Q4', '2026-10-05'),
          ('Nokia', 1, 'SRAN 24R3', '2024-11-04'), ('Nokia', 2, 'SRAN 25R1', '2025-05-05'), ('Nokia', 3, 'SRAN 25R3', '2025-11-03'),
          ('Nokia', 4, 'SRAN 26R1', '2026-05-04'), ('Nokia', 5, 'SRAN 26R3', '2026-11-02')) r ON r.VENDOR = s.RAN_VENDOR
  JOIN nights n ON n.D BETWEEN r.WAVE_FROM AND DATEADD(day, 20, r.WAVE_FROM)
  QUALIFY ROW_NUMBER() OVER (PARTITION BY s.SITE_N, r.REL_N ORDER BY HASH(s.SITE_N, r.REL_N, n.D)) = 1
), pm AS (
  -- Preventive maintenance: each site about every 24 months (batteries, rectifiers, antenna
  -- alignment), on the first maintenance night from its due date.
  SELECT s.SITE_N, k.INDEX AS K, MIN(n.D) AS D
  FROM W_SITE s, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, 2))) k, nights n
  WHERE n.D BETWEEN DATEADD(day, FLOOR(SYN_U(s.SITE_N, 'pm0') * 730)::INT + k.INDEX * 730, '2024-10-01'::DATE)
                AND DATEADD(day, FLOOR(SYN_U(s.SITE_N, 'pm0') * 730)::INT + k.INDEX * 730 + 6, '2024-10-01'::DATE)
  GROUP BY 1, 2
), w AS (
  SELECT 'CAPACIDADE'::VARCHAR AS KIND, u.SITE_N, u.LIVE_ON AS D, u.UPGRADE_N AS REF_N,
         CASE u.STEP WHEN 1 THEN 'Ativação de portadora LTE 2100 MHz (B1)' WHEN 2 THEN 'Ativação de portadora LTE 2600 MHz (B7)'
                     ELSE 'Instalação de 5G NR 3,6 GHz (n78)' END::VARCHAR AS DESCRIPTION,
         IFF(u.STEP = 3, 90, 40) AS MED_MIN, u.LAYER AS CELL_LAYER
  FROM W_CAPACITY_UPGRADE u
  UNION ALL
  SELECT 'SOFTWARE', r.SITE_N, r.D, r.REL_N, 'Atualização de software ' || s.RAN_VENDOR || ' ' || r.REL_NAME, 12, NULL
  FROM rel r JOIN W_SITE s ON s.SITE_N = r.SITE_N
  UNION ALL
  SELECT 'PREVENTIVA', p.SITE_N, p.D, p.K, 'Manutenção preventiva de energia e antenas', 90, NULL FROM pm p
)
SELECT ROW_NUMBER() OVER (ORDER BY w.D, w.SITE_N, w.KIND, w.REF_N) AS WORK_N, w.KIND, w.SITE_N, w.D AS WORK_DATE, w.REF_N, w.DESCRIPTION, w.CELL_LAYER,
       -- The window opens at 00:00 of the work date; the outage starts 0:30-3:30 into it.
       DATEADD(minute, 30 + FLOOR(SYN_U2(w.SITE_N, DATEDIFF(day, '2020-01-01', w.D), w.KIND) * 180)::INT, w.D::TIMESTAMP_NTZ) AS DOWN_FROM,
       LEAST(DATEADD(minute, GREATEST(5, ROUND(w.MED_MIN * EXP(0.35 * SYN_N2(w.SITE_N, DATEDIFF(day, '2020-01-01', w.D), w.KIND || 'd')))), DOWN_FROM),
             DATEADD(hour, 6, w.D::TIMESTAMP_NTZ)) AS DOWN_TO
FROM w
WHERE w.D BETWEEN (SELECT START_DATE FROM W_PARAM) AND (SELECT END_DATE FROM W_PARAM);

-- Unplanned cell faults (resets, radio-unit and baseband failures, loss of sync) on ~0.3% of
-- cell-days, 5-60 min, each raising a cell alarm (est.; the earlier model had 0.8% of
-- unexplained short faults, part of which were works, now planned).
CREATE OR REPLACE TABLE W_CELL_FAULT AS
SELECT c.CELL_N, c.SITE_N, d.D, d.DAY_IDX,
       DATEADD(minute, FLOOR(SYN_U2(c.CELL_N, d.DAY_IDX, 'cfltt') * 1380)::INT, d.D::TIMESTAMP_NTZ) AS DOWN_FROM,
       5 + FLOOR(55 * SYN_U2(c.CELL_N, d.DAY_IDX, 'cfltm')) AS DOWN_MIN,
       CASE FLOOR(SYN_U2(c.CELL_N, d.DAY_IDX, 'cfltk') * 4) WHEN 0 THEN 'Unidade de rádio sem resposta'
            WHEN 1 THEN 'Reinício de célula por falha de software' WHEN 2 THEN 'Falha da placa de banda base' ELSE 'Perda de sincronismo' END::VARCHAR AS PROBLEM
FROM W_CELL c JOIN W_DAY d ON d.D >= c.START_DATE
WHERE SYN_U2(c.CELL_N, d.DAY_IDX, 'cflt') < 0.003;

-- Alarms of planned works (site-wide, or on the cells being added) and of cell faults
-- (rerunning this layer replaces them).
DELETE FROM W_ALARM WHERE ORIGIN IN ('PLANNED', 'CELL_FAULT');
INSERT INTO W_ALARM (ALARM_N, ORIGIN, SITE_N, RAISED, CLEARED, ALARM_TYPE, SPECIFIC_PROBLEM, PROBABLE_CAUSE, SEVERITY, SERVICE_AFFECTING, EVENT_KEY, CELL_N, IS_PLANNED)
SELECT (SELECT MAX(ALARM_N) FROM W_ALARM) + ROW_NUMBER() OVER (ORDER BY x.RAISED, x.SITE_N, x.CELL_N), x.*
FROM (
  SELECT 'PLANNED'::VARCHAR AS ORIGIN, w.SITE_N, w.DOWN_FROM AS RAISED, w.DOWN_TO AS CLEARED, 'equipmentAlarm'::VARCHAR AS ALARM_TYPE,
         ('Trabalho programado: ' || w.DESCRIPTION)::VARCHAR AS SPECIFIC_PROBLEM, 'unavailable'::VARCHAR AS PROBABLE_CAUSE,
         'warning'::VARCHAR AS SEVERITY, TRUE AS SERVICE_AFFECTING, NULL::VARCHAR AS EVENT_KEY,
         IFF(w.CELL_LAYER IS NULL, NULL, w.SITE_N * 100 + w.CELL_LAYER * 10)::NUMBER(38,0) AS CELL_N, TRUE AS IS_PLANNED
  FROM W_PLANNED_WORK w
  UNION ALL
  SELECT 'CELL_FAULT', f.SITE_N, f.DOWN_FROM, DATEADD(minute, f.DOWN_MIN, f.DOWN_FROM), 'equipmentAlarm', f.PROBLEM,
         IFF(f.PROBLEM LIKE 'Perda%', 'timingProblem', 'equipmentMalfunction'), 'major', TRUE, NULL, f.CELL_N, FALSE
  FROM W_CELL_FAULT f
) x;

-- Cell KPIs per day. Each sector's traffic splits between NR and LTE, and over the LTE
-- carriers by capacity (voice too: VoLTE); each cell's PRB is its share of the sector's
-- busy-hour demand against its capacity. A cell is down for its site's outages, its own
-- faults and planned works; availability counts only the unplanned ones (planned works are
-- excluded, as SLAs exclude them).
CREATE OR REPLACE TABLE W_CELL_KPI_DAY AS
WITH sd0 AS (
  SELECT d.*, COALESCE(LEAST(d.N78_FROM, up.N78_ON), d.N78_FROM, up.N78_ON) AS N78_LIVE,
         CASE WHEN d.D >= N78_LIVE THEN 1.5 WHEN d.D >= d.N28_FROM THEN 1.0 ELSE 0 END AS NR_W,
         IFF(d.D >= up.B1_ON, 25, 0) AS B1_MBPS, IFF(d.D >= up.B7_ON, 35, 0) AS B7_MBPS
  FROM W_SECTOR_DEMAND d LEFT JOIN W_SITE_UPGRADE up ON up.SITE_N = d.SITE_N
), sd AS (
  SELECT sd0.*,
         LEAST(0.75, sd0.SHARE_5G * sd0.NR_W * (SUM((sd0.DATA_MB * sd0.SHARE_5G)::NUMBER(38,12)) OVER (PARTITION BY sd0.D))::FLOAT
                     / NULLIF((SUM((sd0.DATA_MB * sd0.SHARE_5G * sd0.NR_W)::NUMBER(38,12)) OVER (PARTITION BY sd0.D))::FLOAT, 0)) AS NR_SHARE
  FROM sd0
), planned AS (
  SELECT SITE_N, WORK_DATE AS D, SUM(DATEDIFF(minute, DOWN_FROM, DOWN_TO)) AS PLANNED_MIN FROM W_PLANNED_WORK GROUP BY 1, 2
), base AS (
  SELECT c.CELL_N, c.SITE_N, c.TECHNOLOGY, c.BAND, c.LAYER, sd.URBANITY, sd.D, sd.DAY_IDX, sd.IS_BLACKOUT,
         -- Share of the LTE traffic (and VoLTE) this carrier takes.
         CASE c.LAYER WHEN 0 THEN sd.BASE_MBPS WHEN 3 THEN sd.B1_MBPS WHEN 4 THEN sd.B7_MBPS ELSE 0 END
           / (sd.BASE_MBPS + sd.B1_MBPS + sd.B7_MBPS) AS LTE_W,
         -- Share of the sector's data the cell carries.
         CASE WHEN c.TECHNOLOGY = '4G' THEN (1 - sd.NR_SHARE) * LTE_W
              -- 3.6 GHz takes the NR traffic; where it was added to a 700 MHz site, the 700 MHz
              -- cells keep the cell-edge users (~15%, est.).
              WHEN c.LAYER = 1 THEN IFF(sd.D >= sd.N78_LIVE, sd.NR_SHARE * IFF(sd.N28_FROM IS NOT NULL, 0.85, 1), 0)
              ELSE IFF(sd.D >= sd.N78_LIVE, 0.15 * sd.NR_SHARE, sd.NR_SHARE) END AS DATA_W,
         CASE c.LAYER WHEN 0 THEN sd.BASE_MBPS WHEN 3 THEN 25 WHEN 4 THEN 35 WHEN 1 THEN 400 ELSE 30 END * sd.CAPACITY_F AS CAPACITY_MBPS,
         sd.DATA_MB, sd.VOICE_MIN, sd.BH_MBPS,
         LEAST(1440, sd.DOWN_MIN + COALESCE(f.DOWN_MIN, 0)) AS UNPLANNED_DOWN_MIN, COALESCE(p.PLANNED_MIN, 0) AS PLANNED_DOWN_MIN
  FROM W_CELL c
  JOIN sd ON sd.SITE_N = c.SITE_N AND sd.SECTOR = c.SECTOR AND sd.D >= c.START_DATE
  LEFT JOIN W_CELL_FAULT f ON f.CELL_N = c.CELL_N AND f.D = sd.D
  LEFT JOIN planned p ON p.SITE_N = c.SITE_N AND p.D = sd.D
), k AS (
  SELECT b.*, b.DATA_MB * b.DATA_W / 1024 AS TRAFFIC_GB,
         LEAST(98, 100 * (1 - EXP(-1.5 * b.BH_MBPS * b.DATA_W / b.CAPACITY_MBPS * EXP(0.15 * SYN_N2(b.CELL_N, b.DAY_IDX, 'prb'))))) AS PRB_PCT
  FROM base b
)
SELECT k.CELL_N, k.SITE_N, k.TECHNOLOGY, k.BAND, k.LAYER, k.D, k.DAY_IDX, k.IS_BLACKOUT,
       k.UNPLANNED_DOWN_MIN AS CELL_DOWN_MIN, k.PLANNED_DOWN_MIN,
       ROUND(100 * (1 - k.UNPLANNED_DOWN_MIN / 1440), 3) AS AVAILABILITY_PCT,
       ROUND(k.TRAFFIC_GB, 2) AS TRAFFIC_GB,
       ROUND(k.VOICE_MIN * k.LTE_W / 60 / 24, 2) AS VOICE_ERLANG,
       ROUND(k.PRB_PCT, 1) AS PRB_PCT,
       ROUND(GREATEST(2, IFF(k.LAYER = 1, 300 * (1 - 0.6 * k.PRB_PCT / 100), 45 * (1 - 0.8 * k.PRB_PCT / 100))
                         * EXP(0.12 * SYN_N2(k.CELL_N, k.DAY_IDX, 'tput'))), 1) AS DL_THROUGHPUT_MBPS,
       -- VoLTE drop rate (NR: session drop rate); worse under load, in rural cells and on outage days.
       ROUND(LEAST(15, IFF(k.TECHNOLOGY = '5G', 0.20, 0.30) * (1 + 1.5 * GREATEST(0, k.PRB_PCT / 100 - 0.6))
                       * (0.8 + 0.6 * (1 - k.URBANITY)) * EXP(0.35 * SYN_N2(k.CELL_N, k.DAY_IDX, 'drop'))
                       + IFF(k.UNPLANNED_DOWN_MIN > 0, 0.4 + 0.8 * k.UNPLANNED_DOWN_MIN / 1440, 0)), 3) AS DROP_RATE_PCT
FROM k;

-- Hourly cell KPIs on 28-29 April 2025: the day's traffic spread over the hours the
-- site was up, with the usual daily curve (quiet nights, evening peak).
CREATE OR REPLACE TABLE W_CELL_KPI_HOUR AS
WITH hw AS (
  SELECT column1 AS H, column2 / SUM(column2) OVER () AS W FROM VALUES
    (0, 0.020), (1, 0.012), (2, 0.008), (3, 0.006), (4, 0.006), (5, 0.010), (6, 0.020), (7, 0.035), (8, 0.048), (9, 0.052),
    (10, 0.054), (11, 0.056), (12, 0.058), (13, 0.056), (14, 0.054), (15, 0.054), (16, 0.056), (17, 0.058), (18, 0.060),
    (19, 0.062), (20, 0.066), (21, 0.068), (22, 0.058), (23, 0.040)
), ch AS (
  SELECT k.CELL_N, k.SITE_N, k.TECHNOLOGY, k.D, k.DAY_IDX, k.TRAFFIC_GB, k.DROP_RATE_PCT, hw.H, hw.W,
         DATEADD(hour, hw.H, k.D::TIMESTAMP_NTZ) AS H_FROM
  FROM W_CELL_KPI_DAY k CROSS JOIN hw
  WHERE k.D IN ('2025-04-28', '2025-04-29')
), up AS (
  SELECT ch.*,
         60 - LEAST(60, COALESCE(SUM(GREATEST(0, DATEDIFF(minute, GREATEST(o.DOWN_FROM, ch.H_FROM), LEAST(o.DOWN_TO, DATEADD(hour, 1, ch.H_FROM))))), 0)) AS UP_MIN
  FROM ch
  LEFT JOIN W_SITE_OUTAGE o ON o.SITE_N = ch.SITE_N AND o.DOWN_FROM < DATEADD(hour, 1, ch.H_FROM) AND o.DOWN_TO > ch.H_FROM
  GROUP BY ch.CELL_N, ch.SITE_N, ch.TECHNOLOGY, ch.D, ch.DAY_IDX, ch.TRAFFIC_GB, ch.DROP_RATE_PCT, ch.H, ch.W, ch.H_FROM
)
SELECT up.CELL_N, up.SITE_N, up.TECHNOLOGY, up.D, up.H, up.H_FROM,
       ROUND(100 * up.UP_MIN / 60, 2) AS AVAILABILITY_PCT,
       ROUND(up.TRAFFIC_GB * up.W * up.UP_MIN / 60 / NULLIF(SUM(up.W * up.UP_MIN / 60) OVER (PARTITION BY up.CELL_N, up.D), 0), 3) AS TRAFFIC_GB,
       -- Calls drop as the site loses power; the hour it comes back is unstable too.
       ROUND(LEAST(40, up.DROP_RATE_PCT * 0.6 * EXP(0.3 * SYN_N2(up.CELL_N, up.DAY_IDX * 100 + up.H, 'hdrop'))
                       + IFF(up.UP_MIN BETWEEN 1 AND 59, 6 + 10 * SYN_U2(up.CELL_N, up.DAY_IDX * 100 + up.H, 'hdrop2'), 0)), 3) AS DROP_RATE_PCT
FROM up;

-- OLT KPIs per day. Routers online come from the port assignments; central offices
-- ride out outages better than radio sites (batteries and generators), so an OLT is
-- down for half of its central office's outage (est.). Homes whose access a storm or fire
-- cut (W_FIXED_OUTAGE) are offline until it is repaired. PON peak load is the OLT's busiest
-- splitter tree in the busy hour (11% of the day's fixed traffic) at 2.5x the hourly
-- average, against the tree's line rate: 2,488 Mbit/s GPON, plus 9,953 Mbit/s once it has an
-- XGS-PON port alongside (ITU-T G.984.2, G.9807.1; REF_NETWORK_RULE).
CREATE OR REPLACE TABLE W_TREE_MONTH AS
SELECT op.OLT_N, op.TREE_N, u.MONTH_START, SUM((u.DATA_MB)::NUMBER(38,12))::FLOAT AS DATA_MB,
       MAX(IFF(op.TECH = 'XGS-PON', 1, 0)) AS HAS_XGS_ROUTER
FROM W_USAGE_MONTH u
JOIN W_ONT_PORT op ON op.LINE_N = u.LINE_N
WHERE u.LINE_TYPE = 'BROADBAND'
GROUP BY 1, 2, 3;

CREATE OR REPLACE TABLE W_OLT_PON_MONTH AS
WITH xgs AS (SELECT OLT_N, TREE_N, MIN(FIRST_USE) AS XGS_FROM FROM W_PON_PORT WHERE TECH = 'XGS-PON' GROUP BY 1, 2)
SELECT t.OLT_N, t.MONTH_START,
       MAX(t.DATA_MB * 0.11 / 30.4 * 8 / 3600 * 2.5
           / (IFF(x.XGS_FROM <= LAST_DAY(t.MONTH_START), (SELECT VALUE FROM REF_NETWORK_RULE WHERE RULE_CODE = 'XGSPON_DOWN_MBPS'), 0)
              + (SELECT VALUE FROM REF_NETWORK_RULE WHERE RULE_CODE = 'GPON_DOWN_MBPS'))) AS PEAK_LOAD
FROM W_TREE_MONTH t LEFT JOIN xgs x ON x.OLT_N = t.OLT_N AND x.TREE_N = t.TREE_N
GROUP BY 1, 2;

CREATE OR REPLACE TABLE W_OLT_KPI_DAY AS
WITH ev AS (
  SELECT OLT_N, GREATEST(START_DATE, (SELECT START_DATE FROM W_PARAM)) AS D, 1 AS DELTA FROM W_ONT_PORT
  WHERE COALESCE(END_DATE, '9999-12-31') > (SELECT START_DATE FROM W_PARAM)
  UNION ALL
  SELECT OLT_N, END_DATE, -1 FROM W_ONT_PORT WHERE END_DATE > (SELECT START_DATE FROM W_PARAM)
), evd AS (
  SELECT OLT_N, D, SUM(DELTA) AS DELTA FROM ev GROUP BY 1, 2
), cut AS (
  -- Homes offline for most of the day (cut before 12:00 and not back before 12:00).
  SELECT ls.OLT_N, d.D, COUNT(DISTINCT f.LINE_N) AS ONTS_CUT
  FROM W_FIXED_OUTAGE f
  JOIN W_LINE_SITE ls ON ls.LINE_N = f.LINE_N
  JOIN W_DAY d ON DATEADD(hour, 12, d.D::TIMESTAMP_NTZ) BETWEEN f.DOWN_FROM AND f.DOWN_TO
  WHERE ls.OLT_N IS NOT NULL
  GROUP BY 1, 2
), online AS (
  SELECT ch.OLT_N, d.D, d.DAY_IDX, d.MONTH_START, d.IS_WEEKEND OR d.IS_HOLIDAY AS IS_OFF,
         SUM(COALESCE(e.DELTA, 0)) OVER (PARTITION BY ch.OLT_N ORDER BY d.D ROWS UNBOUNDED PRECEDING) AS ONTS_ACTIVE
  FROM W_OLT_CHASSIS ch CROSS JOIN W_DAY d
  LEFT JOIN evd e ON e.OLT_N = ch.OLT_N AND e.D = d.D
), x AS (
  SELECT o.*, ch.CO_SITE_N, m.DAYS_COVERED,
         LEAST(1440, ROUND(0.5 * COALESCE(sd.DOWN_MIN, 0))) AS DOWN_MIN,
         LEAST(1440, ROUND(0.5 * COALESCE(sd.EVENT_DOWN_MIN, 0))) AS EVENT_DOWN_MIN,
         LEAST(o.ONTS_ACTIVE, COALESCE(c.ONTS_CUT, 0)) AS ONTS_CUT,
         -- The busiest tree's load on the day: weekends and holidays carry 8% more.
         COALESCE(pm.PEAK_LOAD, 0) * 30.4 / m.DAYS_COVERED * IFF(o.IS_OFF, 1.08, 0.97) AS PON_LOAD
  FROM online o
  JOIN W_OLT_CHASSIS ch ON ch.OLT_N = o.OLT_N
  JOIN W_MONTH m ON m.MONTH_START = o.MONTH_START
  LEFT JOIN W_OLT_PON_MONTH pm ON pm.OLT_N = o.OLT_N AND pm.MONTH_START = o.MONTH_START
  LEFT JOIN W_SITE_DOWN_DAY sd ON sd.SITE_N = ch.CO_SITE_N AND sd.D = o.D
  LEFT JOIN cut c ON c.OLT_N = o.OLT_N AND c.D = o.D
)
SELECT x.OLT_N, x.D, x.DAY_IDX, x.DOWN_MIN, x.EVENT_DOWN_MIN, x.ONTS_CUT,
       ROUND(100 * (1 - x.DOWN_MIN / 1440), 3) AS AVAILABILITY_PCT,
       ROUND((x.ONTS_ACTIVE - x.ONTS_CUT) * (1 - x.DOWN_MIN / 1440)) AS ONTS_ONLINE,
       ROUND(LEAST(95, 100 * x.PON_LOAD * EXP(0.10 * SYN_N2(x.OLT_N, x.DAY_IDX, 'pon'))), 1) AS PON_PEAK_PCT,
       ROUND(GREATEST(1.5, 2.8 + 0.4 * SYN_N2(x.OLT_N, x.DAY_IDX, 'lat')) * (1 + IFF(x.DOWN_MIN > 0, 0.6, 0)), 2) AS LATENCY_MS
FROM x;

-- Radio load depends on the subscriber traffic, so its band only applies at full scale.
-- Every crowd day lands on venue sites, and the biggest crowd (Fátima, 12 May 2025) loads them.
-- Upgrades relieve the load (the LTE sectors over 80% fall after the go-live), NR carries the
-- users' 5G share, planned works stay in the night window and every cell outage has an alarm.
SELECT CASE WHEN COUNT(*) = 0 OR AVG(AVAILABILITY_PCT) < 99
                 OR ((SELECT SCALE FROM W_PARAM) >= 0.5 AND MEDIAN(PRB_PCT) NOT BETWEEN 15 AND 60)
              THEN 'CHECK FAILED (kpis): cell-days ' || COUNT(*) || ', availability ' || ROUND(AVG(AVAILABILITY_PCT), 3) || ', median PRB ' || MEDIAN(PRB_PCT)
            WHEN (SELECT COUNT(*) FROM W_CROWD_DAY c LEFT JOIN (SELECT DISTINCT EVENT_KEY, D FROM W_CROWD_SITE_DAY) s ON s.EVENT_KEY = c.EVENT_KEY AND s.D = c.D
                  WHERE s.EVENT_KEY IS NULL) > 0
              THEN 'CHECK FAILED (kpis): crowd days without venue sites'
            WHEN (SELECT COUNT(*) - COUNT(DISTINCT CELL_N) FROM W_CELL) > 0 OR (SELECT COUNT(*) - COUNT(DISTINCT CELL_NAME) FROM W_CELL) > 0
                 OR (SELECT COUNT(*) FROM W_CAPACITY_UPGRADE u JOIN W_CAPACITY_UPGRADE p ON p.SITE_N = u.SITE_N AND p.STEP = 1
                     WHERE u.STEP = 2 AND u.LIVE_ON <= p.LIVE_ON) > 0
                 OR (SELECT COUNT(*) - COUNT(DISTINCT SITE_N, STEP) FROM W_CAPACITY_UPGRADE) > 0
                 OR (SELECT COUNT(*) FROM W_CAPACITY_UPGRADE u JOIN W_SITE s ON s.SITE_N = u.SITE_N WHERE u.STEP = 3 AND (s.HAS_N78 OR NOT s.HAS_N28)) > 0
              THEN 'CHECK FAILED (kpis): repeated cells, an upgrade step before the one it follows, or 3.6 GHz added where it cannot go'
            -- Each upgraded sector's LTE load is lower in the 30 days after the go-live than before.
            WHEN (SELECT AVG(IFF(a.PRB_AFTER < a.PRB_BEFORE, 1, 0)) FROM (
                    SELECT u.UPGRADE_N, AVG(IFF(k.D < u.LIVE_ON, k.PRB_PCT, NULL)) AS PRB_BEFORE, AVG(IFF(k.D >= u.LIVE_ON, k.PRB_PCT, NULL)) AS PRB_AFTER
                    FROM W_CAPACITY_UPGRADE u
                    JOIN W_CELL_KPI_DAY k ON k.SITE_N = u.SITE_N AND k.LAYER = 0 AND k.D BETWEEN DATEADD(day, -30, u.LIVE_ON) AND DATEADD(day, 29, u.LIVE_ON)
                    WHERE u.STEP < 3 AND u.LIVE_ON <= DATEADD(day, -30, (SELECT END_DATE FROM W_PARAM)) GROUP BY 1) a) < 0.95
              THEN 'CHECK FAILED (kpis): capacity upgrades do not relieve the LTE load'
            -- Every LTE sector the cells report over 80% PRB on 10+ days of a full quarter has an
            -- answer: an upgrade ordered at that review, one on order going live then or later,
            -- or no step left (2600 MHz live, and 3.6 GHz in place, planned or impossible).
            WHEN (SELECT COUNT(*) FROM (
                    SELECT k.SITE_N, DATE_TRUNC(quarter, k.D) AS Q, MOD(k.CELL_N, 10) AS SECTOR_K,
                           COUNT(DISTINCT IFF(k.PRB_PCT > 80, k.D, NULL)) AS HOT_DAYS
                    FROM W_CELL_KPI_DAY k
                    WHERE k.TECHNOLOGY = '4G' AND k.D < DATE_TRUNC(quarter, (SELECT END_DATE FROM W_PARAM))
                    GROUP BY 1, 2, 3 HAVING HOT_DAYS >= 10) h
                  JOIN W_SITE s ON s.SITE_N = h.SITE_N
                  LEFT JOIN (SELECT SITE_N, MAX(IFF(STEP = 2, LIVE_ON, NULL)) AS B7_ON, MAX(IFF(STEP = 3, 1, 0)) AS HAS_N78_STEP
                             FROM W_CAPACITY_UPGRADE GROUP BY 1) st ON st.SITE_N = h.SITE_N
                  LEFT JOIN (SELECT DISTINCT u.SITE_N, q.Q FROM W_CAPACITY_UPGRADE u
                             JOIN (SELECT DISTINCT DATE_TRUNC(quarter, D) AS Q FROM W_DAY) q
                               ON q.Q BETWEEN u.ORDER_Q AND DATE_TRUNC(quarter, u.LIVE_ON)) a ON a.SITE_N = h.SITE_N AND a.Q = h.Q
                  WHERE a.SITE_N IS NULL
                    AND NOT (st.B7_ON < DATEADD(quarter, 1, h.Q) AND (s.HAS_N78 OR NOT s.HAS_N28 OR st.HAS_N78_STEP = 1))) > 0
              THEN 'CHECK FAILED (kpis): LTE sectors over 80% PRB on 10+ days of a quarter with no capacity step ordered'
            -- NR carries the users' 5G share of the traffic, within 3 points each quarter.
            WHEN (SELECT MAX(ABS(c.NR_PCT - u.USE_PCT)) FROM
                    (SELECT DATE_TRUNC(quarter, D) AS Q, 100 * SUM(IFF(TECHNOLOGY = '5G', TRAFFIC_GB, 0)) / SUM(TRAFFIC_GB) AS NR_PCT FROM W_CELL_KPI_DAY GROUP BY 1) c
                    JOIN (SELECT DATE_TRUNC(quarter, D) AS Q, 100 * SUM(DATA_MB * SHARE_5G) / SUM(DATA_MB) AS USE_PCT FROM W_SECTOR_DEMAND GROUP BY 1) u ON u.Q = c.Q) > 3
              THEN 'CHECK FAILED (kpis): NR traffic share off the users'' 5G share'
            WHEN (SELECT COUNT(*) FROM W_PLANNED_WORK WHERE DOWN_FROM < WORK_DATE::TIMESTAMP_NTZ OR DOWN_TO > DATEADD(hour, 6, WORK_DATE::TIMESTAMP_NTZ)
                    OR DOWN_TO <= DOWN_FROM) > 0
                 OR (SELECT COUNT(*) FROM W_PLANNED_WORK w JOIN W_CAL c ON c.D = w.WORK_DATE WHERE c.IS_HOLIDAY OR c.DOW > 4) > 0
                 OR (SELECT COUNT(*) FROM W_CELL_FAULT f LEFT JOIN W_ALARM a ON a.CELL_N = f.CELL_N AND a.RAISED = f.DOWN_FROM AND a.ORIGIN = 'CELL_FAULT'
                     WHERE a.ALARM_N IS NULL) > 0
                 OR (SELECT COUNT(*) FROM W_PLANNED_WORK w LEFT JOIN W_ALARM a ON a.SITE_N = w.SITE_N AND a.RAISED = w.DOWN_FROM AND a.IS_PLANNED
                     WHERE a.ALARM_N IS NULL) > 0
              THEN 'CHECK FAILED (kpis): planned works outside the night window or on a holiday, or a fault or work without its alarm'
            ELSE 'kpis OK: ' || COUNT(*) || ' cell-days, availability ' || ROUND(AVG(AVAILABILITY_PCT), 3) || '% (blackout day '
                 || ROUND(AVG(IFF(D = '2025-04-28', AVAILABILITY_PCT, NULL)), 1) || '%, Kristin day ' || ROUND(AVG(IFF(D = '2026-01-28', AVAILABILITY_PCT, NULL)), 2)
                 || '%), median busy-hour PRB ' || MEDIAN(PRB_PCT) || '% (Fátima venue on 12 May 2025: '
                 || (SELECT ROUND(AVG(k.PRB_PCT), 1) FROM W_CELL_KPI_DAY k JOIN W_CROWD_SITE_DAY s ON s.SITE_N = k.SITE_N AND s.D = k.D
                     WHERE s.EVENT_KEY = 'CROWD_FATIMA_MAY_2025' AND s.D = '2025-05-12') || '%)'
                 || ', median drop ' || MEDIAN(DROP_RATE_PCT) || '%; upgrades ' || (SELECT COUNT_IF(STEP = 1) || ' B1 / ' || COUNT_IF(STEP = 2) || ' B7 / '
                 || COUNT_IF(STEP = 3) || ' n78' FROM W_CAPACITY_UPGRADE) || '; planned works ' || (SELECT COUNT(*) FROM W_PLANNED_WORK)
                 || ', cell faults ' || (SELECT COUNT(*) FROM W_CELL_FAULT) || '; OLT-days ' || (SELECT COUNT(*) FROM W_OLT_KPI_DAY)
                 || ' (median PON peak ' || (SELECT MEDIAN(PON_PEAK_PCT) FROM W_OLT_KPI_DAY) || '%)'
                 || '; cell-hours ' || (SELECT COUNT(*) FROM W_CELL_KPI_HOUR) END
FROM W_CELL_KPI_DAY;
