-- =============================================================================
-- SnowTelco world model, part 6b: every call, SMS and data session for the last
-- 7 days on a 10% sample of mobile lines plus every IRSF fraud line, and daily
-- inbound-roaming (foreign visitor) traffic per site.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Hour-of-day profiles (share of daily volume per hour, Lisbon time, est.).
CREATE OR REPLACE TABLE W_HOUR_PICK AS
WITH w AS (
  SELECT h.INDEX AS HOUR,
         ARRAY_CONSTRUCT(0.6,0.3,0.2,0.15,0.15,0.3,1.0,2.6,4.6,6.0,6.6,6.8,6.4,5.4,5.6,6.0,6.2,6.6,7.0,7.0,6.2,5.0,3.4,1.9)[h.INDEX]::FLOAT AS VOICE_W,
         ARRAY_CONSTRUCT(2.2,1.3,0.8,0.6,0.5,0.6,1.3,2.6,3.6,4.0,4.2,4.5,5.0,5.0,4.6,4.5,4.6,5.0,5.4,6.0,6.6,7.0,6.6,4.0)[h.INDEX]::FLOAT AS DATA_W
  FROM TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, 24))) h
), ends AS (
  SELECT HOUR, 'VOICE' AS PROFILE, FLOOR(100000 * (SUM((VOICE_W)::NUMBER(38,12)) OVER (ORDER BY HOUR))::FLOAT / (SUM((VOICE_W)::NUMBER(38,12)) OVER ())::FLOAT) AS B_TO FROM w
  UNION ALL
  SELECT HOUR, 'DATA', FLOOR(100000 * (SUM((DATA_W)::NUMBER(38,12)) OVER (ORDER BY HOUR))::FLOAT / (SUM((DATA_W)::NUMBER(38,12)) OVER ())::FLOAT) FROM w
), cum AS (
  -- Each hour starts where the previous one ends, so the bucket ranges tile 0..99999 exactly
  -- (computing the start separately let float rounding put one bucket in two hours).
  SELECT PROFILE, HOUR, COALESCE(LAG(B_TO) OVER (PARTITION BY PROFILE ORDER BY HOUR), 0) AS B_FROM,
         IFF(HOUR = 23, 100000, B_TO) AS B_TO
  FROM ends
)
SELECT c.PROFILE, b.B, c.HOUR
FROM cum c
JOIN (SELECT SEQ4() AS B FROM TABLE(GENERATOR(ROWCOUNT => 100000))) b ON b.B >= c.B_FROM AND b.B < c.B_TO;

SELECT IFF(COUNT(*) <> 200000 OR COUNT(DISTINCT PROFILE, B) <> 200000,
           'CHECK FAILED (hour profiles): ' || COUNT(*) || ' rows, ' || COUNT(DISTINCT PROFILE, B) || ' distinct buckets (want 200000)',
           'hour profiles OK')
FROM W_HOUR_PICK;

-- Lines hit by the IRSF attack: a quarter of the victim companies' mobile lines
-- active through November 2026. Shared with the fraud incidents (part 8).
CREATE OR REPLACE TABLE W_IRSF_LINE AS
SELECT l.LINE_N, l.CUST_N
FROM W_CUSTOMER c
JOIN W_LINE l ON l.CUST_N = c.CUST_N AND l.LINE_TYPE = 'MOBILE' AND l.START_DATE < '2026-11-01'
     AND COALESCE(l.END_DATE, '9999-12-31') > '2026-11-23'
WHERE c.IS_IRSF_VICTIM AND SYN_U(l.LINE_N, 'irsfline') < 0.25;

-- Lines in the event sample.
CREATE OR REPLACE TABLE W_EVENT_LINE AS
SELECT DISTINCT l.LINE_N, l.LINE_SEQ, l.CUST_N, f.LINE_N IS NOT NULL AS IS_IRSF_LINE
FROM W_LINE l
LEFT JOIN W_IRSF_LINE f ON f.LINE_N = l.LINE_N
WHERE l.LINE_TYPE = 'MOBILE' AND l.COMPONENT <> 'M2M_1GB'
  AND (SYN_U(l.LINE_N, 'evsample') < <% event_sample_pct %> / 100 OR f.LINE_N IS NOT NULL);

CREATE OR REPLACE TABLE W_EVENT AS
WITH ld AS (
  SELECT d.LINE_N, e.LINE_SEQ, d.CUST_N, d.D, DATEDIFF(day, (SELECT EVENTS_FROM FROM W_PARAM), d.D) AS DAY_K,
         d.VOICE_MIN, d.SMS_COUNT, d.DATA_MB, d.SHARE_5G, d.ROAM_COUNTRY, ls.SITE_N, s.HAS_5G, s.HAS_N78
  FROM W_USAGE_DAY d
  JOIN W_EVENT_LINE e ON e.LINE_N = d.LINE_N
  JOIN W_LINE_SITE ls ON ls.LINE_N = d.LINE_N
  JOIN W_SITE s ON s.SITE_N = ls.SITE_N
  WHERE d.HAS_EVENTS
), voice AS (
  SELECT ld.*, 1 AS TYPE_K, k.INDEX AS K
  FROM ld, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, LEAST(200, ROUND(COALESCE(ld.VOICE_MIN, 0) / 2.6))))) k
), sms AS (
  SELECT ld.*, 2 AS TYPE_K, k.INDEX AS K
  FROM ld, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, LEAST(200, COALESCE(ld.SMS_COUNT, 0))))) k
), data AS (
  SELECT ld.*, 3 AS TYPE_K, k.INDEX AS K
  FROM ld, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, IFF(ld.DATA_MB > 0, 6 + MOD(ABS(HASH(ld.LINE_N, ld.DAY_K, 'nsess')), 7), 0)))) k
), ev AS (
  SELECT * FROM voice UNION ALL SELECT * FROM sms UNION ALL SELECT * FROM data
), timed AS (
  SELECT ev.*,
         (ev.LINE_SEQ * 10 + ev.DAY_K) * 10000 + ev.TYPE_K * 1000 + ev.K AS EVENT_N,
         h.HOUR,
         SYN_U2(ev.LINE_N, ev.DAY_K * 10000 + ev.TYPE_K * 1000 + ev.K, 'u') AS U,
         SYN_U2(ev.LINE_N, ev.DAY_K * 10000 + ev.TYPE_K * 1000 + ev.K, 'dest') AS U_DEST,
         ev.TYPE_K = 3 AND (ev.HAS_5G OR ev.ROAM_COUNTRY IS NOT NULL)
           AND SYN_U2(ev.LINE_N, ev.DAY_K * 10000 + ev.TYPE_K * 1000 + ev.K, '5g') < ev.SHARE_5G AS ON_5G
  FROM ev
  JOIN W_HOUR_PICK h ON h.PROFILE = IFF(ev.TYPE_K = 3, 'DATA', 'VOICE')
       AND h.B = SYN_B(ev.LINE_N * 10000 + ev.DAY_K * 1000 + ev.TYPE_K * 300 + ev.K, 'hour')
)
SELECT t.EVENT_N, t.LINE_N, t.LINE_SEQ, t.CUST_N,
       DATEADD(second, FLOOR(SYN_U2(t.EVENT_N, 1, 'sec') * 3600)::INT, DATEADD(hour, t.HOUR, t.D::TIMESTAMP_NTZ)) AS START_TS,
       CASE t.TYPE_K WHEN 1 THEN IFF(t.U < 0.52, 'VOZ_ORIGINADA', 'VOZ_TERMINADA')
                     WHEN 2 THEN IFF(t.U < 0.55, 'SMS_ORIGINADO', 'SMS_TERMINADO') ELSE 'DADOS' END::VARCHAR AS EVENT_TYPE,
       -- Call durations: lognormal, median ~95 s, mean ~150 s.
       IFF(t.TYPE_K = 1, GREATEST(3, ROUND(EXP(4.55 + 0.95 * SYN_N2(t.EVENT_N, 1, 'dur')))), NULL) AS DURATION_S,
       IFF(t.TYPE_K = 3, ROUND(t.DATA_MB * (0.4 + SYN_U2(t.EVENT_N, 1, 'share')) / 8.1, 3), NULL) AS VOLUME_MB,
       IFF(t.TYPE_K = 3, GREATEST(60, ROUND(EXP(7.2 + 0.8 * SYN_N2(t.EVENT_N, 1, 'sdur')))), NULL) AS SESSION_S,
       -- Other party: national mobile by operator share, fixed, international, short codes (est.).
       CASE WHEN t.TYPE_K = 3 THEN NULL
            WHEN t.U_DEST < 0.24 THEN '96' || LPAD(MOD(ABS(HASH(t.EVENT_N, 'b')), 10000000)::VARCHAR, 7, '0')
            WHEN t.U_DEST < 0.45 THEN '93' || LPAD(MOD(ABS(HASH(t.EVENT_N, 'b')), 10000000)::VARCHAR, 7, '0')
            WHEN t.U_DEST < 0.63 THEN '91' || LPAD(MOD(ABS(HASH(t.EVENT_N, 'b')), 10000000)::VARCHAR, 7, '0')
            WHEN t.U_DEST < 0.75 THEN '92' || LPAD(MOD(ABS(HASH(t.EVENT_N, 'b')), 10000000)::VARCHAR, 7, '0')
            WHEN t.U_DEST < 0.93 THEN '2' || LPAD(MOD(ABS(HASH(t.EVENT_N, 'b')), 100000000)::VARCHAR, 8, '0')
            WHEN t.U_DEST < 0.97 THEN '00' || CASE MOD(ABS(HASH(t.EVENT_N, 'cc')), 6) WHEN 0 THEN '34' WHEN 1 THEN '33' WHEN 2 THEN '44'
                                                                                 WHEN 3 THEN '55' WHEN 4 THEN '238' ELSE '41' END
                                 || LPAD(MOD(ABS(HASH(t.EVENT_N, 'b')), 1000000000)::VARCHAR, 9, '0')
            ELSE '16' || LPAD(MOD(ABS(HASH(t.EVENT_N, 'b')), 1000)::VARCHAR, 3, '0') END AS OTHER_PARTY,
       CASE WHEN t.TYPE_K = 3 THEN NULL WHEN t.U_DEST < 0.75 THEN 'Móvel nacional' WHEN t.U_DEST < 0.93 THEN 'Fixo nacional'
            WHEN t.U_DEST < 0.97 THEN 'Internacional' ELSE 'Número curto' END::VARCHAR AS DESTINATION_TYPE,
       -- Abroad the line is on a partner network: no SnowTelco cell. At home, NR traffic is on
       -- the site's 3.6 GHz layer (else 700 MHz) and LTE on its first carrier; 02_world_66 moves
       -- LTE events to the capacity carriers it adds (W_CELL layers 3-4) in proportion to them.
       IFF(t.ROAM_COUNTRY IS NULL, t.SITE_N * 100 + IFF(t.ON_5G, IFF(t.HAS_N78, 10, 20), 0) + MOD(ABS(HASH(t.EVENT_N, 'sector')), 3), NULL) AS CELL_N,
       IFF(t.ON_5G, '5G', '4G')::VARCHAR AS RAT,
       t.ROAM_COUNTRY
FROM timed t;

-- IRSF attack: Saturday-Sunday 21-22 Nov 2026, night-time calls to premium international ranges.
INSERT INTO W_EVENT
WITH f AS (
  SELECT e.LINE_N, e.LINE_SEQ, e.CUST_N, d.D, DATEDIFF(day, (SELECT EVENTS_FROM FROM W_PARAM), d.D) AS DAY_K, ls.SITE_N
  FROM W_EVENT_LINE e
  JOIN W_DAY d ON d.D IN ('2026-11-21', '2026-11-22') AND d.D <= (SELECT END_DATE FROM W_PARAM)
  JOIN W_LINE_SITE ls ON ls.LINE_N = e.LINE_N
  WHERE e.IS_IRSF_LINE
), k AS (
  SELECT f.*, x.INDEX AS K FROM f, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, 40 + MOD(ABS(HASH(f.LINE_N, f.DAY_K, 'nirsf')), 80)))) x
)
SELECT (k.LINE_SEQ * 10 + k.DAY_K) * 10000 + 4000 + k.K,
       k.LINE_N, k.LINE_SEQ, k.CUST_N,
       DATEADD(second, FLOOR(SYN_U2(k.LINE_N, k.DAY_K * 1000 + k.K, 'irt') * 5 * 3600)::INT, DATEADD(hour, 1, k.D::TIMESTAMP_NTZ)),
       'VOZ_ORIGINADA', ROUND(1200 + 2400 * SYN_U2(k.LINE_N, k.DAY_K * 1000 + k.K, 'irdur')), NULL, NULL,
       '00' || COALESCE(p.ITEM, '882') || LPAD(MOD(ABS(HASH(k.LINE_N, k.K, 'irn')), 100000000)::VARCHAR, 8, '0'),
       'Internacional (tarifação premium)', k.SITE_N * 100 + MOD(k.K, 3), '4G', NULL
FROM k
LEFT JOIN W_PICK p ON p.LIST = 'IRSF' AND p.B = SYN_B(k.LINE_N * 1000 + k.K, 'irsfdest');

-- Inbound roaming: daily foreign-visitor traffic per site on the storyline weeks and the
-- last 14 days (network-level, so it does not scale with the customer base). Tourist
-- weight per site by district, fitted with the emigrants' EMIG (W_SEASON_DISTRICT) to
-- NOS's August 2026 split of foreign users (Lisboa 20%, Faro 15.6%, Porto 13.9%, Braga
-- 6.2%, Setúbal ~5%, the Alentejo ~1% each), peaking in August (est.); emigrants coming
-- home on foreign SIMs add to the north, the interior and the islands in summer and at
-- Christmas. A visitor passes through several sites a day, so per visitor-site-day ~260 MB
-- in mid-2025 and ~0.9 voice minutes; each visitor's data grows ~1.8% a month (ANACOM's
-- in/out ratio eased only from 2.4x to 2.0x between 4Q2024 and 4Q2025 while our customers'
-- use grew ~40%). Volumes are set so that visitors' traffic over our customers' own
-- roaming matches ANACOM's roaming in/out ratios (internet 1.9-3.4x by quarter in
-- 2024-2025, 3.4x in 3Q2025; minutes 0.8-1.0x, 1.7x in 3Q2024): visitors carry ~6% of the
-- network's mobile data over the year and ~13% in August.
CREATE OR REPLACE TABLE W_INBOUND_ROAMING AS
WITH sd AS (
  SELECT s.SITE_N, s.DISTRICT, s.REGION_TYPE, d.D, d.DAY_IDX,
         CASE WHEN s.DISTRICT = 'Faro' THEN 6.0 WHEN s.DISTRICT = 'Lisboa' THEN 3.0 WHEN s.DISTRICT = 'Porto' THEN 1.7
              WHEN s.DISTRICT = 'Setúbal' THEN 1.4 WHEN s.REGION_TYPE = 'madeira' THEN 2.6 WHEN s.REGION_TYPE = 'azores' THEN 0.9
              WHEN s.DISTRICT = 'Beja' THEN 0.8 WHEN s.DISTRICT IN ('Évora', 'Portalegre') THEN 0.65 ELSE 0.5 END
         * CASE MONTH(d.D) WHEN 8 THEN 2.2 WHEN 7 THEN 1.8 WHEN 9 THEN 1.4 WHEN 6 THEN 1.3 WHEN 12 THEN 0.9
                           WHEN 1 THEN 0.6 WHEN 2 THEN 0.6 WHEN 11 THEN 0.7 ELSE 1.0 END
         * (1 + COALESCE(sx.EMIG, 0) * COALESCE(mo.EMIG_F, 0)) AS VISITOR_INDEX
  FROM W_SITE s JOIN W_DAY d ON d.STORY_WEEK IS NOT NULL OR d.D > DATEADD(day, -14, (SELECT END_DATE FROM W_PARAM))
  LEFT JOIN W_SEASON_DISTRICT sx ON sx.DISTRICT = s.DISTRICT
  LEFT JOIN W_SEASON_MONTH mo ON mo.MONTH_NO = MONTH(d.D)
), sk AS (
  SELECT sd.*, k.INDEX AS K FROM sd, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, 3))) k
), c AS (
  SELECT sk.*, rc.ITEM AS COUNTRY_ISO2
  FROM sk JOIN W_PICK rc ON rc.LIST = 'ROAM_IN' AND rc.B = SYN_B(sk.SITE_N * 10000 + sk.DAY_IDX * 3 + sk.K, 'roamin')
)
SELECT c.SITE_N, c.D, c.DAY_IDX, c.K, c.COUNTRY_ISO2,
       GREATEST(1, ROUND(c.VISITOR_INDEX * 24.5 * EXP(0.5 * SYN_N2(c.SITE_N, c.DAY_IDX * 3 + c.K, 'vis')) / (1 + c.K))) AS VISITORS,
       ROUND(c.VISITOR_INDEX * 24.5 * 260 * POWER(1.018, DATEDIFF(month, '2025-06-01', c.D))
             * EXP(0.6 * SYN_N2(c.SITE_N, c.DAY_IDX * 3 + c.K, 'vmb')) / (1 + c.K), 1) AS DATA_MB,
       ROUND(c.VISITOR_INDEX * 24.5 * 0.9 * EXP(0.6 * SYN_N2(c.SITE_N, c.DAY_IDX * 3 + c.K, 'vmin')) / (1 + c.K), 1) AS VOICE_MIN
FROM c
QUALIFY ROW_NUMBER() OVER (PARTITION BY c.SITE_N, c.D, c.COUNTRY_ISO2 ORDER BY c.K) = 1;

SELECT 'events OK: ' || COUNT(*) || ' events on ' || (SELECT COUNT(*) FROM W_EVENT_LINE) || ' lines ('
       || COUNT_IF(EVENT_N % 10000 >= 4000 AND EVENT_N % 10000 < 5000) || ' IRSF calls); inbound roaming rows '
       || (SELECT COUNT(*) FROM W_INBOUND_ROAMING)
FROM W_EVENT;
