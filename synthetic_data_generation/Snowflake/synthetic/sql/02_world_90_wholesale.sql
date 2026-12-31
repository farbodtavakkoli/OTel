-- =============================================================================
-- SnowTelco world model, part 9b: wholesale traffic by day. Roaming partners swap
-- the records of each other's customers every day (TAP files through the data
-- clearing house) and national operators reconcile interconnect minutes daily; the
-- month's invoice (W_SETTLEMENT_LINE) is the sum of those days. Each settled month
-- is spread over its days by the day's share of the traffic behind it, so the days
-- add up to what was invoiced:
--   roaming in   visitors on our sites that day (W_ROAM_IN_SITE_DAY),
--   roaming out  our customers abroad that day in the partner's country (trip days),
--   interconnect voice minutes on our network that day (W_SITE_TRAFFIC_DAY).
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

CREATE OR REPLACE TABLE W_WHOLESALE_DAY AS
WITH vis AS (
  SELECT D, SUM((VISITORS)::NUMBER(38,12))::FLOAT AS W FROM W_ROAM_IN_SITE_DAY GROUP BY 1
), abroad AS (
  SELECT u.ROAM_COUNTRY AS ISO2, d.D, COUNT(*) AS W
  FROM W_USAGE_MONTH u
  JOIN W_DAY d ON d.MONTH_START = u.MONTH_START AND d.D BETWEEN u.ROAM_FROM AND DATEADD(day, u.ROAM_DAYS - 1, u.ROAM_FROM)
  WHERE u.ROAM_COUNTRY IS NOT NULL
  GROUP BY 1, 2
), voice AS (
  SELECT D, SUM((VOICE_MIN)::NUMBER(38,12))::FLOAT AS W FROM W_SITE_TRAFFIC_DAY GROUP BY 1
), shape AS (
  SELECT l.LINE_N, l.SETTLEMENT_N, l.ORG_N, l.KIND, l.DIRECTION, l.SERVICE, l.UNIT, l.VOLUME, l.RATE_EUR, l.RATE_CODE, p.ISO2,
         d.D, d.DAY_IDX,
         COALESCE(CASE WHEN l.KIND = 'INTERLIGACAO' THEN v.W WHEN l.DIRECTION = 'A_RECEBER' THEN vi.W ELSE a.W END, 0) AS W
  FROM W_SETTLEMENT_LINE l
  LEFT JOIN W_ROAM_PARTNER p ON p.ORG_N = l.ORG_N
  JOIN W_DAY d ON d.MONTH_START = l.MONTH_START
  LEFT JOIN voice v ON v.D = d.D
  LEFT JOIN vis vi ON vi.D = d.D
  LEFT JOIN abroad a ON a.ISO2 = p.ISO2 AND a.D = d.D
), shares AS (
  -- A month with no trips to that country in the sample of trip days spreads evenly.
  SELECT s.*, IFF((SUM((s.W)::NUMBER(38,12)) OVER (PARTITION BY s.LINE_N))::FLOAT > 0, s.W / (SUM((s.W)::NUMBER(38,12)) OVER (PARTITION BY s.LINE_N))::FLOAT,
                  1 / COUNT(*) OVER (PARTITION BY s.LINE_N)) AS SHARE
  FROM shape s
)
SELECT ROW_NUMBER() OVER (ORDER BY D, LINE_N) AS WDAY_N, LINE_N, SETTLEMENT_N, ORG_N, KIND, DIRECTION, SERVICE, UNIT, ISO2, D, DAY_IDX,
       ROUND(VOLUME * SHARE, IFF(SERVICE = 'DADOS', 4, 2)) AS VOLUME, RATE_EUR, RATE_CODE, ROUND(VOLUME * SHARE * RATE_EUR, 4) AS AMOUNT_EUR
FROM shares
WHERE VOLUME * SHARE > 0;

SELECT IFF(MAX(ABS(d.VOL - l.VOLUME) / NULLIF(l.VOLUME, 0)) > 0.001 OR COUNT_IF(d.LINE_N IS NULL) > 0,
           'CHECK FAILED (wholesale): days do not add up to the invoiced month, worst ' || ROUND(100 * MAX(ABS(d.VOL - l.VOLUME) / NULLIF(l.VOLUME, 0)), 3)
             || '%; lines without days ' || COUNT_IF(d.LINE_N IS NULL),
           'wholesale OK: ' || (SELECT COUNT(*) FROM W_WHOLESALE_DAY) || ' partner-days for ' || COUNT(*) || ' settlement lines; roaming in on the busiest day '
             || (SELECT ROUND(MAX(V)) FROM (SELECT D, SUM(VOLUME) AS V FROM W_WHOLESALE_DAY WHERE KIND = 'ROAMING' AND DIRECTION = 'A_RECEBER' AND SERVICE = 'DADOS' GROUP BY 1))
             || ' GB (' || (SELECT MAX_BY(D, V) FROM (SELECT D, SUM(VOLUME) AS V FROM W_WHOLESALE_DAY WHERE KIND = 'ROAMING' AND DIRECTION = 'A_RECEBER' AND SERVICE = 'DADOS' GROUP BY 1)) || ')')
FROM W_SETTLEMENT_LINE l
LEFT JOIN (SELECT LINE_N, SUM(VOLUME) AS VOL FROM W_WHOLESALE_DAY GROUP BY 1) d ON d.LINE_N = l.LINE_N;
