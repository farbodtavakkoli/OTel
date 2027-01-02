-- =============================================================================
-- SnowTelco world model, part 6h: backhaul capacity and the capacity alerts.
--
-- Every radio site but the central offices reaches its central office over one backhaul
-- link (W_BACKHAUL, 02_world_55): fibre, or a microwave hop whose band follows its length
-- (rain fade keeps the high bands on short hops: the 80 GHz E-band up to 3 km, 38 GHz up to
-- 7, 23 GHz up to 12, 18 GHz up to 20, 13 GHz beyond; est.). A link carries:
--   * fibre: a BH_FIBRE_PORT_MBPS_STANDARD port, upgraded to BH_FIBRE_PORT_MBPS_UPGRADED;
--   * microwave in 13-38 GHz: a 28 MHz channel (MW_CAPACITY_MBPS_28MHZ), widened to 56 MHz
--     and then 112 MHz (MW_CAPACITY_MBPS_56MHZ, _112MHZ) with a new consignment and fee;
--   * E-band: a 250 MHz channel (EBAND_CAPACITY_MBPS_250MHZ), widened to 2 GHz
--     (EBAND_CAPACITY_MBPS_2000MHZ).
-- Its busy-hour demand each day is the sum of its three sectors' (W_SECTOR_DEMAND, the
-- planner's busy-hour Mbit/s). Each quarter the capacity review counts the days a link ran
-- over BH_UTIL_UPGRADE_THRESHOLD_PCT of its capacity (utilisation rounded to 0.1%, as the
-- link's KPI reports it); from 10 days it orders the next step, which goes live on a
-- maintenance night 3-9 weeks into the next quarter, as the cell upgrades do (est.). The
-- links stay as built: no microwave hop is replaced by fibre (est.), and backhaul load does
-- not feed back into the cells' KPIs.
-- Capacity alerts: the review raises one on the first office day after the quarter for each
-- upgrade it decides, for the cells (W_CAPACITY_UPGRADE with hot days: the 3.6 GHz rollout
-- of the 5G plan has none) and for the backhaul. The cells' alert gives the planner's count
-- of hot sector-days; the cell KPIs, rounded to 0.1%, show the same or up to two fewer.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- The capacity of each step of each kind of link (Mbit/s), from REF_NETWORK_RULE.
CREATE OR REPLACE TABLE W_BACKHAUL_STEP AS
WITH r AS (SELECT RULE_CODE, VALUE FROM REF_NETWORK_RULE)
SELECT v.KIND, v.STEP, v.LABEL, v.CHANNEL_MHZ, r.VALUE AS CAPACITY_MBPS
FROM (SELECT column1::VARCHAR AS KIND, column2 AS STEP, column3::VARCHAR AS LABEL, column4 AS CHANNEL_MHZ, column5::VARCHAR AS RULE_CODE FROM VALUES
        ('FIBRA', 0, 'Fibra 1 GbE', NULL, 'BH_FIBRE_PORT_MBPS_STANDARD'),
        ('FIBRA', 1, 'Fibra 10 GbE', NULL, 'BH_FIBRE_PORT_MBPS_UPGRADED'),
        ('MW', 0, 'Canal de 28 MHz', 28, 'MW_CAPACITY_MBPS_28MHZ'),
        ('MW', 1, 'Canal de 56 MHz', 56, 'MW_CAPACITY_MBPS_56MHZ'),
        ('MW', 2, 'Canal de 112 MHz', 112, 'MW_CAPACITY_MBPS_112MHZ'),
        ('EBAND', 0, 'Canal de 250 MHz', 250, 'EBAND_CAPACITY_MBPS_250MHZ'),
        ('EBAND', 1, 'Canal de 2 GHz', 2000, 'EBAND_CAPACITY_MBPS_2000MHZ')) v
JOIN r ON r.RULE_CODE = v.RULE_CODE;

-- The links, with the kind that sets their capacity steps.
CREATE OR REPLACE TABLE W_BACKHAUL_LINK AS
SELECT b.LINK_N, b.SITE_N, b.SITE_CODE, b.CO_SITE_N, b.MEDIA, b.LENGTH_KM, b.IN_SERVICE_DATE,
       CASE WHEN b.MEDIA <> 'MW' THEN NULL WHEN b.LENGTH_KM <= 3 THEN '80 GHz (banda E)' WHEN b.LENGTH_KM <= 7 THEN '38 GHz'
            WHEN b.LENGTH_KM <= 12 THEN '23 GHz' WHEN b.LENGTH_KM <= 20 THEN '18 GHz' ELSE '13 GHz' END::VARCHAR AS MW_BAND,
       CASE WHEN b.MEDIA <> 'MW' THEN 'FIBRA' WHEN b.LENGTH_KM <= 3 THEN 'EBAND' ELSE 'MW' END::VARCHAR AS STEP_KIND
FROM W_BACKHAUL b;

-- Busy-hour demand per link and day.
CREATE OR REPLACE TABLE W_BACKHAUL_DEMAND AS
SELECT l.LINK_N, d.D, d.DAY_IDX, DATE_TRUNC(quarter, d.D)::DATE AS Q, SUM((d.BH_MBPS)::NUMBER(38,12))::FLOAT AS DEMAND_MBPS
FROM W_BACKHAUL_LINK l JOIN W_SECTOR_DEMAND d ON d.SITE_N = l.SITE_N
GROUP BY 1, 2, 3, 4;

-- Upgrades, one pass per step: a link hot on 10+ days of a reviewed quarter at its current
-- step gets the next one.
CREATE OR REPLACE TABLE W_BACKHAUL_UPGRADE (
  BH_UPGRADE_N NUMBER(38,0), LINK_N NUMBER(38,0), SITE_N NUMBER(38,0), STEP NUMBER(2,0), STEP_KIND VARCHAR,
  FROM_LABEL VARCHAR, TO_LABEL VARCHAR, FROM_MBPS NUMBER(10,0), TO_MBPS NUMBER(10,0), ORDER_Q DATE, LIVE_ON DATE, HOT_DAYS NUMBER(3,0));
EXECUTE IMMEDIATE $$
BEGIN
  FOR k IN 1 TO 2 DO
    INSERT INTO W_BACKHAUL_UPGRADE
    WITH cur AS (
      -- The link's step before this pass, and when it went live.
      SELECT l.LINK_N, l.SITE_N, l.STEP_KIND, COALESCE(MAX(u.STEP), 0) AS STEP, MAX(u.LIVE_ON) AS SINCE
      FROM W_BACKHAUL_LINK l LEFT JOIN W_BACKHAUL_UPGRADE u ON u.LINK_N = l.LINK_N
      GROUP BY 1, 2, 3
    ), nxt AS (
      SELECT c.*, s0.LABEL AS FROM_LABEL, s0.CAPACITY_MBPS AS FROM_MBPS, s1.LABEL AS TO_LABEL, s1.CAPACITY_MBPS AS TO_MBPS
      FROM cur c
      JOIN W_BACKHAUL_STEP s0 ON s0.KIND = c.STEP_KIND AND s0.STEP = c.STEP
      JOIN W_BACKHAUL_STEP s1 ON s1.KIND = c.STEP_KIND AND s1.STEP = c.STEP + 1
      WHERE c.STEP = :k - 1
    ), hot AS (
      -- Reviews up to the last full quarter, on the days at the current step.
      SELECT n.LINK_N, d.Q, COUNT_IF(ROUND(100 * d.DEMAND_MBPS / n.FROM_MBPS, 1)
                                     > (SELECT VALUE FROM REF_NETWORK_RULE WHERE RULE_CODE = 'BH_UTIL_UPGRADE_THRESHOLD_PCT')) AS HOT_DAYS
      FROM nxt n JOIN W_BACKHAUL_DEMAND d ON d.LINK_N = n.LINK_N AND d.D >= COALESCE(n.SINCE, '1900-01-01'::DATE)
      WHERE d.Q < DATE_TRUNC(quarter, (SELECT END_DATE FROM W_PARAM))
      GROUP BY 1, 2
    ), pick AS (
      SELECT LINK_N, MIN(Q) AS ORDER_Q, MIN_BY(HOT_DAYS, Q) AS HOT_DAYS FROM hot
      WHERE HOT_DAYS >= (SELECT VALUE FROM REF_NETWORK_RULE WHERE RULE_CODE = 'CAPACITY_REVIEW_HOT_DAYS') GROUP BY 1
    ), night AS (
      SELECT p.LINK_N, p.ORDER_Q, p.HOT_DAYS, d.D,
             ROW_NUMBER() OVER (PARTITION BY p.LINK_N ORDER BY HASH(p.LINK_N, 'bh' || :k, d.D)) AS RN
      FROM pick p
      JOIN W_CAL d ON d.D BETWEEN DATEADD(day, 21, DATEADD(quarter, 1, p.ORDER_Q)) AND DATEADD(day, 63, DATEADD(quarter, 1, p.ORDER_Q))
       AND d.DOW BETWEEN 1 AND 4 AND NOT d.IS_HOLIDAY
    )
    SELECT (SELECT COALESCE(MAX(BH_UPGRADE_N), 0) FROM W_BACKHAUL_UPGRADE) + ROW_NUMBER() OVER (ORDER BY n.LINK_N),
           n.LINK_N, x.SITE_N, :k, x.STEP_KIND, x.FROM_LABEL, x.TO_LABEL, x.FROM_MBPS, x.TO_MBPS, n.ORDER_Q, n.D, n.HOT_DAYS
    FROM night n JOIN nxt x ON x.LINK_N = n.LINK_N
    WHERE n.RN = 1;
  END FOR;
  RETURN 'backhaul upgrades planned';
END;
$$;

-- Each link's capacity and utilisation every day of the window. A link offered more than its
-- capacity (a few event days) runs full: it carries its capacity and reports 100%.
CREATE OR REPLACE TABLE W_BACKHAUL_DAY AS
WITH st AS (
  SELECT l.LINK_N, l.STEP_KIND, s.STEP, s.LABEL, s.CHANNEL_MHZ, s.CAPACITY_MBPS,
         COALESCE(u.LIVE_ON, '1900-01-01'::DATE) AS FROM_D,
         COALESCE(LEAD(u.LIVE_ON) OVER (PARTITION BY l.LINK_N ORDER BY s.STEP), '9999-12-31'::DATE) AS TO_D
  FROM W_BACKHAUL_LINK l
  JOIN W_BACKHAUL_STEP s ON s.KIND = l.STEP_KIND
  LEFT JOIN W_BACKHAUL_UPGRADE u ON u.LINK_N = l.LINK_N AND u.STEP = s.STEP
  WHERE s.STEP = 0 OR u.LINK_N IS NOT NULL
)
SELECT d.LINK_N, d.D, d.DAY_IDX, ROUND(d.DEMAND_MBPS, 1) AS DEMAND_MBPS, ROUND(LEAST(d.DEMAND_MBPS, st.CAPACITY_MBPS), 1) AS CARRIED_MBPS,
       st.CAPACITY_MBPS, st.STEP, st.LABEL AS CAPACITY_LABEL, st.CHANNEL_MHZ,
       ROUND(LEAST(100, 100 * d.DEMAND_MBPS / st.CAPACITY_MBPS), 1) AS UTIL_PCT
FROM W_BACKHAUL_DEMAND d
JOIN st ON st.LINK_N = d.LINK_N AND d.D >= st.FROM_D AND d.D < st.TO_D
WHERE d.D BETWEEN (SELECT START_DATE FROM W_PARAM) AND (SELECT END_DATE FROM W_PARAM);

-- The backhaul upgrade nights: a short outage of the site while the radios or the port are
-- changed (about 30 minutes for a microwave channel, 15 for a fibre port, est.), like the
-- radio works of 02_world_66, with their planned alarms. Rerunning this layer replaces them.
DELETE FROM W_ALARM WHERE ORIGIN = 'PLANNED' AND SPECIFIC_PROBLEM LIKE 'Trabalho programado: Ampliação do backhaul%';
DELETE FROM W_PLANNED_WORK WHERE KIND = 'BACKHAUL';
INSERT INTO W_PLANNED_WORK (WORK_N, KIND, SITE_N, WORK_DATE, REF_N, DESCRIPTION, CELL_LAYER, DOWN_FROM, DOWN_TO)
SELECT (SELECT MAX(WORK_N) FROM W_PLANNED_WORK) + ROW_NUMBER() OVER (ORDER BY u.LIVE_ON, u.SITE_N), 'BACKHAUL', u.SITE_N, u.LIVE_ON, u.BH_UPGRADE_N,
       'Ampliação do backhaul: ' || IFF(u.STEP_KIND = 'FIBRA', 'porta de ', 'feixe hertziano, ')
         || LOWER(LEFT(u.FROM_LABEL, 1)) || SUBSTR(u.FROM_LABEL, 2) || ' para ' || LOWER(LEFT(u.TO_LABEL, 1)) || SUBSTR(u.TO_LABEL, 2),
       NULL,
       DATEADD(minute, 30 + FLOOR(SYN_U2(u.SITE_N, DATEDIFF(day, '2020-01-01', u.LIVE_ON), 'BACKHAUL') * 180)::INT, u.LIVE_ON::TIMESTAMP_NTZ),
       LEAST(DATEADD(minute, GREATEST(5, ROUND(IFF(u.STEP_KIND = 'FIBRA', 15, 30) * EXP(0.35 * SYN_N2(u.SITE_N, DATEDIFF(day, '2020-01-01', u.LIVE_ON), 'BACKHAULd')))),
                     DATEADD(minute, 30 + FLOOR(SYN_U2(u.SITE_N, DATEDIFF(day, '2020-01-01', u.LIVE_ON), 'BACKHAUL') * 180)::INT, u.LIVE_ON::TIMESTAMP_NTZ)),
             DATEADD(hour, 6, u.LIVE_ON::TIMESTAMP_NTZ))
FROM W_BACKHAUL_UPGRADE u
WHERE u.LIVE_ON BETWEEN (SELECT START_DATE FROM W_PARAM) AND (SELECT END_DATE FROM W_PARAM);
INSERT INTO W_ALARM (ALARM_N, ORIGIN, SITE_N, RAISED, CLEARED, ALARM_TYPE, SPECIFIC_PROBLEM, PROBABLE_CAUSE, SEVERITY, SERVICE_AFFECTING, EVENT_KEY, CELL_N, IS_PLANNED)
SELECT (SELECT MAX(ALARM_N) FROM W_ALARM) + ROW_NUMBER() OVER (ORDER BY w.DOWN_FROM, w.SITE_N), 'PLANNED', w.SITE_N, w.DOWN_FROM, w.DOWN_TO, 'communicationsAlarm',
       'Trabalho programado: ' || w.DESCRIPTION, 'unavailable', 'warning', TRUE, NULL, NULL, TRUE
FROM W_PLANNED_WORK w WHERE w.KIND = 'BACKHAUL';
-- The site's cells are down for the night's works (planned minutes of W_CELL_KPI_DAY, which
-- 02_world_66 counted before these works existed).
UPDATE W_CELL_KPI_DAY k SET PLANNED_DOWN_MIN = p.PLANNED_MIN
FROM (SELECT SITE_N, WORK_DATE AS D, SUM(DATEDIFF(minute, DOWN_FROM, DOWN_TO)) AS PLANNED_MIN FROM W_PLANNED_WORK GROUP BY 1, 2) p
WHERE p.SITE_N = k.SITE_N AND p.D = k.D AND k.PLANNED_DOWN_MIN <> p.PLANNED_MIN;

-- Capacity alerts of the quarterly review, one per upgrade it decided.
CREATE OR REPLACE TABLE W_CAPACITY_ALERT AS
WITH rev AS (
  -- The review: the first office day after the quarter reviewed.
  SELECT q.Q, MIN(c.D) AS RAISED_ON
  FROM (SELECT DISTINCT DATE_TRUNC(quarter, D)::DATE AS Q FROM W_CAL) q
  JOIN W_CAL c ON c.IS_OFFICE_DAY AND c.D >= DATEADD(quarter, 1, q.Q)
  GROUP BY 1
), a AS (
  SELECT 'CELULA'::VARCHAR AS KIND, u.UPGRADE_N AS REF_N, u.SITE_N, NULL::NUMBER AS LINK_N, u.ORDER_Q, u.HOT_SECTOR_DAYS AS HOT_DAYS,
         (SELECT VALUE FROM REF_USAGE_BENCHMARK WHERE METRIC = 'prb_planning_threshold_pct' AND VALUE > 0 LIMIT 1) AS THRESHOLD_PCT,
         ('Revisão de capacidade: ' || u.HOT_SECTOR_DAYS || ' dias com ocupação de PRB acima de 80% na hora de ponta no trimestre; recomenda '
          || CASE u.STEP WHEN 1 THEN 'portadora LTE 2100 MHz (B1)' WHEN 2 THEN 'portadora LTE 2600 MHz (B7)' ELSE '5G NR 3,6 GHz (n78)' END)::VARCHAR AS MESSAGE
  FROM W_CAPACITY_UPGRADE u WHERE u.HOT_SECTOR_DAYS IS NOT NULL
  UNION ALL
  SELECT 'BACKHAUL', b.BH_UPGRADE_N, b.SITE_N, b.LINK_N, b.ORDER_Q, b.HOT_DAYS,
         (SELECT VALUE FROM REF_NETWORK_RULE WHERE RULE_CODE = 'BH_UTIL_UPGRADE_THRESHOLD_PCT'),
         'Revisão de capacidade: ' || b.HOT_DAYS || ' dias com o backhaul acima de '
         || (SELECT VALUE FROM REF_NETWORK_RULE WHERE RULE_CODE = 'BH_UTIL_UPGRADE_THRESHOLD_PCT')::INT || '% na hora de ponta no trimestre ('
         || b.FROM_LABEL || ', ' || b.FROM_MBPS || ' Mbit/s); recomenda ' || LOWER(LEFT(b.TO_LABEL, 1)) || SUBSTR(b.TO_LABEL, 2)
  FROM W_BACKHAUL_UPGRADE b
)
SELECT ROW_NUMBER() OVER (ORDER BY rev.RAISED_ON, a.KIND, a.SITE_N, a.REF_N) AS ALERT_N, a.*, rev.RAISED_ON
FROM a JOIN rev ON rev.Q = a.ORDER_Q
WHERE rev.RAISED_ON <= (SELECT END_DATE FROM W_PARAM);

SELECT CASE
         WHEN (SELECT COUNT(*) FROM W_BACKHAUL_STEP) <> 7 OR (SELECT COUNT_IF(CAPACITY_MBPS IS NULL OR CAPACITY_MBPS <= 0) FROM W_BACKHAUL_STEP) > 0
              OR (SELECT COUNT(*) FROM REF_NETWORK_RULE WHERE RULE_CODE = 'BH_UTIL_UPGRADE_THRESHOLD_PCT' AND VALUE BETWEEN 30 AND 100) <> 1
              OR (SELECT COUNT(*) FROM REF_USAGE_BENCHMARK WHERE METRIC = 'prb_planning_threshold_pct' AND VALUE > 0) = 0
           THEN 'CHECK FAILED (backhaul): capacity rules missing (REF_NETWORK_RULE MW_CAPACITY_*, EBAND_CAPACITY_*, BH_*)'
         -- Each step faster than the one before; every link every day of the window, once.
         WHEN (SELECT COUNT(*) FROM W_BACKHAUL_STEP a JOIN W_BACKHAUL_STEP b ON b.KIND = a.KIND AND b.STEP = a.STEP + 1
               WHERE b.CAPACITY_MBPS <= a.CAPACITY_MBPS) > 0
              OR (SELECT COUNT(*) FROM W_BACKHAUL_DAY) <> (SELECT COUNT(*) FROM W_BACKHAUL_LINK) * (SELECT COUNT(*) FROM W_DAY)
              OR (SELECT COUNT(*) - COUNT(DISTINCT LINK_N, D) FROM W_BACKHAUL_DAY) > 0
              OR (SELECT COUNT(*) FROM W_BACKHAUL_DAY WHERE UTIL_PCT > 100 OR CARRIED_MBPS > CAPACITY_MBPS OR CARRIED_MBPS > DEMAND_MBPS) > 0
           THEN 'CHECK FAILED (backhaul): capacity steps out of order, a link-day missing or repeated, or carrying more than it can'
         -- An upgrade relieves its link: the hot days of the quarter after it are fewer than in
         -- the quarter reviewed; and steps follow each other.
         WHEN (SELECT COUNT(*) FROM W_BACKHAUL_UPGRADE u
               JOIN (SELECT LINK_N, DATE_TRUNC(quarter, D) AS Q,
                            COUNT_IF(UTIL_PCT > (SELECT VALUE FROM REF_NETWORK_RULE WHERE RULE_CODE = 'BH_UTIL_UPGRADE_THRESHOLD_PCT')) AS HOT
                     FROM W_BACKHAUL_DAY GROUP BY 1, 2) h ON h.LINK_N = u.LINK_N AND h.Q = DATEADD(quarter, 2, u.ORDER_Q)
               WHERE h.HOT >= u.HOT_DAYS) > 0
              OR (SELECT COUNT(*) FROM W_BACKHAUL_UPGRADE a JOIN W_BACKHAUL_UPGRADE b ON b.LINK_N = a.LINK_N AND b.STEP = a.STEP + 1
                  WHERE b.ORDER_Q <= a.ORDER_Q OR b.LIVE_ON <= a.LIVE_ON) > 0
           THEN 'CHECK FAILED (backhaul): an upgrade that did not relieve its link, or steps out of order'
         -- Every upgrade night in the window has its planned work and alarm, inside 00:00-06:00.
         WHEN (SELECT COUNT(*) FROM W_BACKHAUL_UPGRADE u LEFT JOIN W_PLANNED_WORK w ON w.KIND = 'BACKHAUL' AND w.REF_N = u.BH_UPGRADE_N
               WHERE u.LIVE_ON BETWEEN (SELECT START_DATE FROM W_PARAM) AND (SELECT END_DATE FROM W_PARAM) AND w.WORK_N IS NULL) > 0
              OR (SELECT COUNT(*) FROM W_PLANNED_WORK w WHERE w.KIND = 'BACKHAUL'
                  AND (w.DOWN_FROM < w.WORK_DATE::TIMESTAMP_NTZ OR w.DOWN_TO > DATEADD(hour, 6, w.WORK_DATE::TIMESTAMP_NTZ) OR w.DOWN_TO <= w.DOWN_FROM)) > 0
              OR (SELECT COUNT(*) FROM W_PLANNED_WORK WHERE KIND = 'BACKHAUL')
                 <> (SELECT COUNT(*) FROM W_ALARM WHERE ORIGIN = 'PLANNED' AND SPECIFIC_PROBLEM LIKE 'Trabalho programado: Ampliação do backhaul%')
           THEN 'CHECK FAILED (backhaul): an upgrade night without its work or alarm, or outside the window'
         -- One alert per upgrade the review decided (cells with hot days, backhaul), raised
         -- before its work order is created (5 days after the quarter) and never for the 5G plan.
         WHEN (SELECT COUNT(*) FROM W_CAPACITY_ALERT WHERE KIND = 'CELULA')
              <> (SELECT COUNT(*) FROM W_CAPACITY_UPGRADE WHERE HOT_SECTOR_DAYS IS NOT NULL AND DATEADD(quarter, 1, ORDER_Q) <= (SELECT END_DATE FROM W_PARAM))
              OR (SELECT COUNT(*) FROM W_CAPACITY_ALERT WHERE KIND = 'BACKHAUL')
                 <> (SELECT COUNT(*) FROM W_BACKHAUL_UPGRADE WHERE DATEADD(quarter, 1, ORDER_Q) <= (SELECT END_DATE FROM W_PARAM))
              OR (SELECT COUNT(*) FROM W_CAPACITY_ALERT WHERE RAISED_ON > DATEADD(day, 5, DATEADD(quarter, 1, ORDER_Q))
                  OR HOT_DAYS < (SELECT VALUE FROM REF_NETWORK_RULE WHERE RULE_CODE = 'CAPACITY_REVIEW_HOT_DAYS')) > 0
           THEN 'CHECK FAILED (backhaul): a capacity upgrade without its alert, or an alert after its work order'
         ELSE 'backhaul OK: ' || (SELECT COUNT(*) FROM W_BACKHAUL_LINK) || ' links; upgrades '
              || (SELECT LISTAGG(STEP_KIND || ' ' || FROM_LABEL || ' -> ' || TO_LABEL || ' ' || N, ', ') WITHIN GROUP (ORDER BY STEP_KIND, STEP)
                  FROM (SELECT STEP_KIND, STEP, FROM_LABEL, TO_LABEL, COUNT(*) AS N FROM W_BACKHAUL_UPGRADE GROUP BY 1, 2, 3, 4))
              || '; busy-hour utilisation over the threshold on '
              || (SELECT ROUND(100 * COUNT_IF(UTIL_PCT > (SELECT VALUE FROM REF_NETWORK_RULE WHERE RULE_CODE = 'BH_UTIL_UPGRADE_THRESHOLD_PCT')) / COUNT(*), 2)
                  FROM W_BACKHAUL_DAY) || '% of link-days, median '
              || (SELECT MEDIAN(UTIL_PCT) FROM W_BACKHAUL_DAY WHERE D >= DATEADD(day, -30, (SELECT END_DATE FROM W_PARAM))) || '% in the last 30 days; '
              || (SELECT COUNT(*) FROM W_CAPACITY_ALERT) || ' capacity alerts (' || (SELECT COUNT_IF(KIND = 'CELULA') FROM W_CAPACITY_ALERT) || ' cells)'
       END;
