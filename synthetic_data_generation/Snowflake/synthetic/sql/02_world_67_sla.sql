-- =============================================================================
-- SnowTelco world model, part 6d: service level agreements for business
-- customers. Corporate and public-sector customers have SLA Ouro (99.9% monthly
-- availability, 4h restore); ~6% of SMEs with fibre buy SLA Prata (99.5%, 8h).
-- Availability comes from real outages of the customer's OLT and from access
-- faults; downtime a real event caused (the 28 April 2025 blackout, storms, wildfires) is
-- força maior: reported, never credited under the SLA (the legal 24-hour credit still applies).
-- Credits (5% of the monthly fee per started 0.1 point below target, +10% for a
-- late restore, max 30%) are applied on the next bill by the billing layer.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

CREATE OR REPLACE TABLE W_SLA AS
WITH main_fixed AS (
  -- The customer's first fibre line decides the OLT the SLA is measured on.
  SELECT l.CUST_N, ls.OLT_N, l.START_DATE AS LINE_START
  FROM W_LINE l JOIN W_LINE_SITE ls ON ls.LINE_N = l.LINE_N
  WHERE l.LINE_TYPE = 'BROADBAND' AND ls.OLT_N IS NOT NULL
  QUALIFY ROW_NUMBER() OVER (PARTITION BY l.CUST_N ORDER BY l.START_DATE, l.LINE_N) = 1
), main_site AS (
  -- The radio site serving most of the customer's mobile lines.
  SELECT l.CUST_N, ls.SITE_N
  FROM W_LINE l JOIN W_LINE_SITE ls ON ls.LINE_N = l.LINE_N
  WHERE l.LINE_TYPE = 'MOBILE'
  GROUP BY l.CUST_N, ls.SITE_N
  QUALIFY ROW_NUMBER() OVER (PARTITION BY l.CUST_N ORDER BY COUNT(*) DESC, ls.SITE_N) = 1
)
SELECT c.CUST_N AS SLA_N, c.CUST_N, c.CUST_TYPE,
       IFF(c.CUST_TYPE IN ('CORP', 'PUB'), 'OURO', 'PRATA')::VARCHAR AS TIER,
       IFF(c.CUST_TYPE IN ('CORP', 'PUB'), 99.9, 99.5) AS TARGET_PCT,
       IFF(c.CUST_TYPE IN ('CORP', 'PUB'), 4, 8) AS RESTORE_TARGET_H,
       -- SLAs are signed with the business contract, or at the yearly review for older customers,
       -- and never before the fibre access they cover is in service.
       GREATEST(c.ACQ_DATE, f.LINE_START, DATEADD(day, -FLOOR(SYN_U(c.CUST_N, 'slastart') * 700)::INT, (SELECT START_DATE FROM W_PARAM))) AS START_DATE,
       cl.CHURN_DATE AS END_DATE, f.OLT_N, s.SITE_N AS MOBILE_SITE_N
FROM W_CUSTOMER c
JOIN W_CUST_LIFE cl ON cl.CUST_N = c.CUST_N
JOIN main_fixed f ON f.CUST_N = c.CUST_N
LEFT JOIN main_site s ON s.CUST_N = c.CUST_N
WHERE c.CUST_TYPE IN ('CORP', 'PUB') OR (c.CUST_TYPE = 'SME' AND SYN_U(c.CUST_N, 'slabuy') < 0.06);

-- One row per SLA and month of the window it was in force.
CREATE OR REPLACE TABLE W_SLA_MONTH AS
WITH sm AS (
  SELECT s.*, m.MONTH_START, m.MONTH_IDX,
         GREATEST(s.START_DATE, m.MONTH_START) AS FROM_D,
         LEAST(COALESCE(s.END_DATE, '9999-12-31'), m.MONTH_END) AS TO_D
  FROM W_SLA s JOIN W_MONTH m ON m.MONTH_END >= s.START_DATE AND m.MONTH_START <= COALESCE(s.END_DATE, '9999-12-31')
), olt AS (
  -- Downtime a real event caused (the blackout, storms, fires) is força maior.
  SELECT sm.SLA_N, sm.MONTH_START,
         SUM(k.DOWN_MIN - k.EVENT_DOWN_MIN) AS NET_DOWN_MIN,
         SUM(k.EVENT_DOWN_MIN) AS FM_DOWN_MIN,
         COUNT_IF(k.DOWN_MIN - k.EVENT_DOWN_MIN > 0) AS NET_INCIDENTS,
         MAX(k.DOWN_MIN - k.EVENT_DOWN_MIN) AS NET_MAX_MIN,
         MAX(IFF(k.EVENT_DOWN_MIN > 0, sd.EVENT_KEY, NULL)) AS FM_EVENT_KEY
  FROM sm JOIN W_OLT_KPI_DAY k ON k.OLT_N = sm.OLT_N AND k.D BETWEEN sm.FROM_D AND sm.TO_D AND k.DOWN_MIN > 0
  JOIN W_OLT_CHASSIS ch ON ch.OLT_N = k.OLT_N
  LEFT JOIN W_SITE_DOWN_DAY sd ON sd.SITE_N = ch.CO_SITE_N AND sd.D = k.D
  GROUP BY 1, 2
), cut AS (
  -- The customer's own fixed access cut by a storm or fire: força maior too.
  SELECT sm.SLA_N, sm.MONTH_START, MAX(f.EVENT_KEY) AS FM_EVENT_KEY,
         SUM(DATEDIFF(minute, GREATEST(f.DOWN_FROM, sm.FROM_D::TIMESTAMP_NTZ), LEAST(f.DOWN_TO, DATEADD(day, 1, sm.TO_D)::TIMESTAMP_NTZ))) AS CUT_MIN
  FROM sm JOIN W_FIXED_OUTAGE f ON f.CUST_N = sm.CUST_N AND f.DOWN_FROM < DATEADD(day, 1, sm.TO_D) AND f.DOWN_TO > sm.FROM_D
  GROUP BY 1, 2
), mob AS (
  SELECT sm.SLA_N, sm.MONTH_START, SUM(d.DOWN_MIN - d.EVENT_DOWN_MIN) AS MOB_DOWN_MIN
  FROM sm JOIN W_SITE_DOWN_DAY d ON d.SITE_N = sm.MOBILE_SITE_N AND d.D BETWEEN sm.FROM_D AND sm.TO_D
  GROUP BY 1, 2
), x AS (
  SELECT sm.*, DATEDIFF(minute, sm.FROM_D::TIMESTAMP_NTZ, DATEADD(day, 1, sm.TO_D)::TIMESTAMP_NTZ) AS MONTH_MIN,
         COALESCE(o.NET_DOWN_MIN, 0) AS NET_DOWN_MIN,
         LEAST(DATEDIFF(minute, sm.FROM_D::TIMESTAMP_NTZ, DATEADD(day, 1, sm.TO_D)::TIMESTAMP_NTZ) - COALESCE(o.NET_DOWN_MIN, 0),
               COALESCE(o.FM_DOWN_MIN, 0) + COALESCE(ct.CUT_MIN, 0)) AS FM_DOWN_MIN,
         COALESCE(ct.FM_EVENT_KEY, o.FM_EVENT_KEY) AS FM_EVENT_KEY,
         COALESCE(o.NET_INCIDENTS, 0) AS NET_INCIDENTS, COALESCE(o.NET_MAX_MIN, 0) AS NET_MAX_MIN,
         COALESCE(mb.MOB_DOWN_MIN, 0) AS MOB_DOWN_MIN,
         -- Access faults on the customer's own fibre or equipment that the 4G backup router
         -- does not cover: ~3% of months for Ouro, ~4.5% for Prata, restored in a lognormal
         -- time around 2.5h (Ouro, priority dispatch) or 5h (Prata) (est.).
         SYN_U2(sm.SLA_N, sm.MONTH_IDX, 'slaflt') < IFF(sm.TIER = 'OURO', 0.03, 0.045) AS HAS_FAULT,
         ROUND(60 * IFF(sm.TIER = 'OURO', 2.5, 5) * EXP(0.6 * SYN_N2(sm.SLA_N, sm.MONTH_IDX, 'slattr'))) AS FAULT_MIN
  FROM sm
  LEFT JOIN olt o ON o.SLA_N = sm.SLA_N AND o.MONTH_START = sm.MONTH_START
  LEFT JOIN mob mb ON mb.SLA_N = sm.SLA_N AND mb.MONTH_START = sm.MONTH_START
  LEFT JOIN cut ct ON ct.SLA_N = sm.SLA_N AND ct.MONTH_START = sm.MONTH_START
  WHERE sm.FROM_D <= sm.TO_D
), y AS (
  SELECT x.*,
         x.NET_DOWN_MIN + IFF(x.HAS_FAULT, x.FAULT_MIN, 0) AS DOWN_MIN,
         x.NET_INCIDENTS + IFF(x.HAS_FAULT, 1, 0) AS INCIDENTS,
         GREATEST(x.NET_MAX_MIN, IFF(x.HAS_FAULT, x.FAULT_MIN, 0)) / 60 AS MAX_RESTORE_H,
         ROUND(100 * (1 - (x.NET_DOWN_MIN + IFF(x.HAS_FAULT, x.FAULT_MIN, 0)) / x.MONTH_MIN), 3) AS AVAILABILITY_PCT,
         ROUND(100 * (1 - (x.NET_DOWN_MIN + x.FM_DOWN_MIN + IFF(x.HAS_FAULT, x.FAULT_MIN, 0)) / x.MONTH_MIN), 3) AS RAW_AVAILABILITY_PCT,
         ROUND(100 * (1 - x.MOB_DOWN_MIN / x.MONTH_MIN), 3) AS MOBILE_AVAILABILITY_PCT
  FROM x
)
SELECT y.SLA_N, y.CUST_N, y.TIER, y.TARGET_PCT, y.RESTORE_TARGET_H, y.MONTH_START, y.MONTH_IDX, y.MONTH_MIN,
       y.DOWN_MIN, y.FM_DOWN_MIN, y.INCIDENTS, ROUND(y.MAX_RESTORE_H, 2) AS MAX_RESTORE_H,
       ROUND(IFF(y.INCIDENTS > 0, y.DOWN_MIN / 60 / y.INCIDENTS, 0), 2) AS MTTR_H,
       y.AVAILABILITY_PCT, y.RAW_AVAILABILITY_PCT, y.MOBILE_AVAILABILITY_PCT,
       y.AVAILABILITY_PCT < y.TARGET_PCT AS AVAILABILITY_BREACH,
       y.MAX_RESTORE_H > y.RESTORE_TARGET_H AS RESTORE_BREACH,
       LEAST(0.30, IFF(y.AVAILABILITY_PCT < y.TARGET_PCT, 0.05 * CEIL((y.TARGET_PCT - y.AVAILABILITY_PCT) / 0.1), 0)
                   + IFF(y.MAX_RESTORE_H > y.RESTORE_TARGET_H, 0.10, 0)) AS CREDIT_PCT,
       -- The real event behind the month's força maior minutes (REF_EVENT).
       IFF(y.FM_DOWN_MIN > 0, y.FM_EVENT_KEY, NULL) AS FM_EVENT_KEY
FROM y;

-- The breach-rate band is statistical, so it only applies at full scale.
SELECT IFF(COUNT(*) = 0 OR ((SELECT SCALE FROM W_PARAM) >= 0.5 AND COUNT_IF(CREDIT_PCT > 0) / COUNT(*) > 0.05)
             OR COUNT_IF(FM_DOWN_MIN > 0 AND FM_EVENT_KEY IS NULL) > 0,
           'CHECK FAILED (sla): ' || COUNT(*) || ' SLA-months, breached ' || COUNT_IF(CREDIT_PCT > 0)
             || ', força maior without an event ' || COUNT_IF(FM_DOWN_MIN > 0 AND FM_EVENT_KEY IS NULL),
           'sla OK: ' || (SELECT COUNT(*) FROM W_SLA) || ' SLAs (' || (SELECT COUNT_IF(TIER = 'OURO') FROM W_SLA) || ' Ouro), '
             || COUNT(*) || ' SLA-months, ' || ROUND(100 * COUNT_IF(CREDIT_PCT > 0) / COUNT(*), 2) || '% breached; força maior minutes '
             || SUM(FM_DOWN_MIN) || ' in ' || COUNT_IF(FM_DOWN_MIN > 0) || ' SLA-months (blackout '
             || SUM(IFF(FM_EVENT_KEY = 'BLACKOUT_2025_04_28', FM_DOWN_MIN, 0)) || ', Kristin '
             || SUM(IFF(FM_EVENT_KEY = 'STORM_KRISTIN_2026', FM_DOWN_MIN, 0)) || '), never credited')
FROM W_SLA_MONTH;
