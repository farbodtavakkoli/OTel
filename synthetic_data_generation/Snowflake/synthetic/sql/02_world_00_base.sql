-- =============================================================================
-- SnowTelco world model, part 0: deterministic randomness, calendars, pick lists
--
-- Every random value is derived from a record key and a purpose label through
-- HASH, never RANDOM(), so the same seed always reproduces the same data no
-- matter how Snowflake parallelises the work. Two rules keep it so:
--   * FLOAT sums and averages add exact decimals, SUM((x)::NUMBER(38,12))::FLOAT:
--     Snowflake adds FLOATs in parallel in no fixed order, so a float sum can differ
--     in its last bits between runs and a cent or a threshold rounded from it flips.
--   * Every ROW_NUMBER, pick and UDTF input order ends in a key that breaks ties.
-- Template variables: <% seed %>, <% scale %>, <% start_date %>, <% end_date %>,
--                     <% daily_from %>, <% events_from %>
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Uniform (0,1) from a key and a purpose label. Computed in FLOAT: fixed-point division
-- keeps ~7 decimals and would round the extremes to exactly 0 or 1 (then LN fails).
CREATE OR REPLACE FUNCTION SYN_U(K NUMBER, P VARCHAR) RETURNS FLOAT
  AS '(MOD(ABS(HASH(K, P, <% seed %>)), 1000000007)::FLOAT + 0.5) / 1000000008.0::FLOAT';
CREATE OR REPLACE FUNCTION SYN_U2(K1 NUMBER, K2 NUMBER, P VARCHAR) RETURNS FLOAT
  AS '(MOD(ABS(HASH(K1, K2, P, <% seed %>)), 1000000007)::FLOAT + 0.5) / 1000000008.0::FLOAT';
-- Standard normal (Box-Muller).
CREATE OR REPLACE FUNCTION SYN_N(K NUMBER, P VARCHAR) RETURNS FLOAT
  AS 'SQRT(-2 * LN((MOD(ABS(HASH(K, P, ''a'', <% seed %>)), 1000000007)::FLOAT + 0.5) / 1000000008.0::FLOAT))
      * COS(2 * PI() * MOD(ABS(HASH(K, P, ''b'', <% seed %>)), 1000000007)::FLOAT / 1000000007.0::FLOAT)';
CREATE OR REPLACE FUNCTION SYN_N2(K1 NUMBER, K2 NUMBER, P VARCHAR) RETURNS FLOAT
  AS 'SQRT(-2 * LN((MOD(ABS(HASH(K1, K2, P, ''a'', <% seed %>)), 1000000007)::FLOAT + 0.5) / 1000000008.0::FLOAT))
      * COS(2 * PI() * MOD(ABS(HASH(K1, K2, P, ''b'', <% seed %>)), 1000000007)::FLOAT / 1000000007.0::FLOAT)';
-- Bucket 0..99999 for weighted picks.
CREATE OR REPLACE FUNCTION SYN_B(K NUMBER, P VARCHAR) RETURNS NUMBER
  AS 'MOD(ABS(HASH(K, P, ''bucket'', <% seed %>)), 100000)';
-- Collision-free identifiers: scatter a rank (0, 1, 2 ...) over a number space of
-- size SPACE. The multiplier is coprime to 2 and 5, so the map is a bijection on
-- 0..SPACE-1 whenever SPACE is a power of 10 or of 2: distinct ranks never share a slot.
CREATE OR REPLACE FUNCTION SYN_SLOT(R NUMBER, SPACE NUMBER) RETURNS NUMBER
  AS 'MOD(R * 7368787 + 2718281, SPACE)';
-- Type-coded IDs: code * 10^13 + local number. Far above the shared SID sequence.
-- IDs stay below 2^53 (safe for JSON/JavaScript clients); an out-of-range N yields
-- NULL, which the NOT NULL primary key rejects.
CREATE OR REPLACE FUNCTION SYN_ID(CODE NUMBER, N NUMBER) RETURNS NUMBER(38,0)
  AS 'IFF(N >= 0 AND N < 10000000000000 AND CODE BETWEEN 1 AND 899, CODE * 10000000000000 + N, NULL)';
-- Portuguese NIF check digit for an 8-digit base (mod 11).
CREATE OR REPLACE FUNCTION SYN_NIF(BASE8 VARCHAR) RETURNS VARCHAR
  AS 'BASE8 || CASE WHEN 11 - MOD(
        SUBSTR(BASE8,1,1)::INT*9 + SUBSTR(BASE8,2,1)::INT*8 + SUBSTR(BASE8,3,1)::INT*7 + SUBSTR(BASE8,4,1)::INT*6 +
        SUBSTR(BASE8,5,1)::INT*5 + SUBSTR(BASE8,6,1)::INT*4 + SUBSTR(BASE8,7,1)::INT*3 + SUBSTR(BASE8,8,1)::INT*2, 11) >= 10
      THEN ''0'' ELSE (11 - MOD(
        SUBSTR(BASE8,1,1)::INT*9 + SUBSTR(BASE8,2,1)::INT*8 + SUBSTR(BASE8,3,1)::INT*7 + SUBSTR(BASE8,4,1)::INT*6 +
        SUBSTR(BASE8,5,1)::INT*5 + SUBSTR(BASE8,6,1)::INT*4 + SUBSTR(BASE8,7,1)::INT*3 + SUBSTR(BASE8,8,1)::INT*2, 11))::VARCHAR END';
-- Portuguese IBAN from bank(4) + branch(4) + account(11): NIB check digits make every PT IBAN start PT50.
CREATE OR REPLACE FUNCTION SYN_IBAN(BANK VARCHAR, BRANCH VARCHAR, ACCT VARCHAR) RETURNS VARCHAR
  AS '''PT50'' || BANK || BRANCH || ACCT || LPAD((98 - MOD((BANK || BRANCH || ACCT)::NUMBER(38,0) * 100, 97))::VARCHAR, 2, ''0'')';
-- Multibanco payment reference (9 digits): a 7-digit document number plus two check digits,
-- MOD 97-10 over entity (5 digits), number and amount in cents (8 digits), as payment-service
-- references are built, so a reference only pays its own amount. Shown as 3 groups of 3.
CREATE OR REPLACE FUNCTION SYN_MB_DIGITS(ENTITY VARCHAR, REF7 VARCHAR, AMOUNT FLOAT) RETURNS VARCHAR
  AS 'REF7 || LPAD((98 - MOD((ENTITY || REF7 || LPAD(ROUND(AMOUNT * 100)::VARCHAR, 8, ''0''))::NUMBER(38,0) * 100, 97))::VARCHAR, 2, ''0'')';
CREATE OR REPLACE FUNCTION SYN_MB_REF(ENTITY VARCHAR, REF7 VARCHAR, AMOUNT FLOAT) RETURNS VARCHAR
  AS 'SUBSTR(SID_RAW.SYNTH.SYN_MB_DIGITS(ENTITY, REF7, AMOUNT), 1, 3) || '' '' || SUBSTR(SID_RAW.SYNTH.SYN_MB_DIGITS(ENTITY, REF7, AMOUNT), 4, 3)
      || '' '' || SUBSTR(SID_RAW.SYNTH.SYN_MB_DIGITS(ENTITY, REF7, AMOUNT), 7, 3)';
-- Luhn check digit (ICCID, IMEI): double every second digit from the right.
CREATE OR REPLACE FUNCTION SYN_LUHN(DIGITS VARCHAR) RETURNS VARCHAR LANGUAGE JAVASCRIPT
  AS 'var s = 0, dbl = true;
      for (var i = DIGITS.length - 1; i >= 0; i--) {
        var d = DIGITS.charCodeAt(i) - 48;
        if (dbl) { d *= 2; if (d > 9) d -= 9; }
        s += d; dbl = !dbl;
      }
      return DIGITS + ((10 - s % 10) % 10);';
-- Strip Portuguese accents (for e-mail addresses).
CREATE OR REPLACE FUNCTION SYN_ASCII(S VARCHAR) RETURNS VARCHAR
  AS 'TRANSLATE(LOWER(S), ''áàãâäéèêëíìîïóòõôöúùûüçñ'', ''aaaaaeeeeiiiiooooouuuucn'')';

-- -----------------------------------------------------------------------------
-- Run parameters
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_PARAM AS
SELECT <% scale %>::FLOAT AS SCALE,
       '<% start_date %>'::DATE AS START_DATE,
       '<% end_date %>'::DATE AS END_DATE,
       '<% daily_from %>'::DATE AS DAILY_FROM,
       '<% events_from %>'::DATE AS EVENTS_FROM,
       ROUND(2410000 * <% scale %>) AS N_EXISTING,   -- customers already with SnowTelco on START_DATE (incl. ~0.93M prepaid)
       ROUND(540000 * <% scale %>) AS N_NEW,         -- customers acquired up to 30 days before the end (keeps the base roughly flat vs the market);
                                                      -- 02_world_10 extends it to the last day at the same daily rate
       ROUND(40000 * <% scale %>) AS N_FLOCO_MARKET; -- residential customers Floco wins from other operators from its launch, on top of
                                                      -- N_NEW (est.: ~40% of its sign-ups; the rest would have joined SnowTelco)

-- -----------------------------------------------------------------------------
-- Calendars
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_DAY AS
WITH d AS (
  SELECT DATEADD(day, SEQ4(), (SELECT START_DATE FROM W_PARAM)) AS D
  FROM TABLE(GENERATOR(ROWCOUNT => 1200))
)
SELECT d.D,
       DATEDIFF(day, (SELECT START_DATE FROM W_PARAM), d.D) AS DAY_IDX,
       DATE_TRUNC(month, d.D) AS MONTH_START,
       DAYOFWEEKISO(d.D) AS DOW,
       DAYOFWEEKISO(d.D) >= 6 AS IS_WEEKEND,
       h.NAME IS NOT NULL AS IS_HOLIDAY,
       h.NAME AS HOLIDAY_NAME,
       -- Storyline weeks that get daily usage in addition to the last 90 days.
       CASE
         WHEN d.D BETWEEN '2024-11-01' AND '2024-11-07' THEN 'DIGI_LAUNCH'
         WHEN d.D BETWEEN '2025-01-06' AND '2025-01-12' THEN 'PRICE_RISE_2025'
         WHEN d.D BETWEEN '2025-02-03' AND '2025-02-09' THEN 'FLOCO_LAUNCH'
         WHEN d.D BETWEEN '2025-04-21' AND '2025-05-04' THEN 'BLACKOUT'   -- a week either side of 28 April
         WHEN d.D BETWEEN '2025-08-10' AND '2025-08-16' THEN 'SUMMER_PEAK'   -- also the worst days of the August 2025 fires
         -- Storms Ingrid, Joseph, Kristin (28 Jan), Leonardo and Marta (events.csv).
         WHEN d.D BETWEEN '2026-01-26' AND '2026-02-08' THEN 'STORMS_2026'
         WHEN d.D BETWEEN '2026-03-09' AND '2026-03-15' THEN 'SIM_SWAP_WAVE'
       END AS STORY_WEEK,
       d.D >= (SELECT DAILY_FROM FROM W_PARAM) OR STORY_WEEK IS NOT NULL AS HAS_DAILY_USAGE,
       d.D >= (SELECT EVENTS_FROM FROM W_PARAM) AS HAS_EVENTS,
       -- Seasonal traffic multipliers: August tourism, Christmas, summer-holiday dip in business traffic.
       CASE MONTH(d.D) WHEN 8 THEN 1.10 WHEN 12 THEN 1.06 WHEN 7 THEN 1.05 ELSE 1.0 END AS SEASON_FACTOR
FROM d
LEFT JOIN (SELECT DATE, MIN(NAME) AS NAME FROM REF_HOLIDAY WHERE SCOPE = 'national' GROUP BY DATE) h ON h.DATE = d.D
WHERE d.D <= (SELECT END_DATE FROM W_PARAM);

CREATE OR REPLACE TABLE W_MONTH AS
SELECT MONTH_START,
       ROW_NUMBER() OVER (ORDER BY MONTH_START) - 1 AS MONTH_IDX,
       MAX(D) AS MONTH_END,
       COUNT(*) AS DAYS_COVERED,
       DAY(LAST_DAY(MONTH_START)) AS DAYS_IN_MONTH,
       COUNT(*) < DAY(LAST_DAY(MONTH_START)) AS IS_PARTIAL
FROM W_DAY GROUP BY MONTH_START;

-- Business calendar over a wider range than W_DAY (due dates and lead times run past the
-- window): national holidays; TARGET2 days, the only days SEPA direct debits settle (not
-- weekends, 1 Jan, Good Friday, Easter Monday, 1 May, 25-26 Dec); field-work days (Monday
-- to Saturday, not a national holiday); office and courier days (Monday to Friday, not a
-- holiday; OFFICE_IDX counts them, so "n working days later" is an equality join); days
-- the shops close (25 Dec, 1 Jan, est.); and the spring DST change (last Sunday of March:
-- Lisbon clocks jump from 01:00 to 02:00).
CREATE OR REPLACE TABLE W_CAL AS
WITH d AS (
  SELECT DATEADD(day, SEQ4(), DATEADD(day, -120, (SELECT START_DATE FROM W_PARAM))) AS D
  FROM TABLE(GENERATOR(ROWCOUNT => 1500))
), hol AS (
  SELECT DISTINCT DATE AS D FROM REF_HOLIDAY WHERE SCOPE = 'national'
), easter AS (
  SELECT DATE AS D FROM REF_HOLIDAY WHERE SCOPE = 'national' AND NAME = 'Sexta-feira Santa'
  UNION SELECT DATEADD(day, 3, DATE) FROM REF_HOLIDAY WHERE SCOPE = 'national' AND NAME = 'Sexta-feira Santa'
), f AS (
  SELECT d.D, DAYOFWEEKISO(d.D) AS DOW, h.D IS NOT NULL AS IS_HOLIDAY,
         DAYOFWEEKISO(d.D) < 6 AND TO_CHAR(d.D, 'MM-DD') NOT IN ('01-01', '05-01', '12-25', '12-26') AND e.D IS NULL AS IS_TARGET_DAY,
         DAYOFWEEKISO(d.D) < 7 AND h.D IS NULL AS IS_VISIT_DAY,
         DAYOFWEEKISO(d.D) < 6 AND h.D IS NULL AS IS_OFFICE_DAY,
         TO_CHAR(d.D, 'MM-DD') IN ('12-25', '01-01') AS IS_SHOP_CLOSED,
         MONTH(d.D) = 3 AND DAYOFWEEKISO(d.D) = 7 AND d.D > DATEADD(day, -7, LAST_DAY(d.D)) AS IS_DST_START
  FROM d LEFT JOIN hol h ON h.D = d.D LEFT JOIN easter e ON e.D = d.D
)
SELECT f.*,
       MIN(IFF(IS_TARGET_DAY, D, NULL)) OVER (ORDER BY D ROWS BETWEEN CURRENT ROW AND 10 FOLLOWING) AS NEXT_TARGET_DAY,
       MIN(IFF(IS_VISIT_DAY, D, NULL)) OVER (ORDER BY D ROWS BETWEEN CURRENT ROW AND 7 FOLLOWING) AS NEXT_VISIT_DAY,
       MAX(IFF(IS_VISIT_DAY, D, NULL)) OVER (ORDER BY D ROWS BETWEEN 7 PRECEDING AND CURRENT ROW) AS PREV_VISIT_DAY,
       MIN(IFF(IS_OFFICE_DAY, D, NULL)) OVER (ORDER BY D ROWS BETWEEN CURRENT ROW AND 7 FOLLOWING) AS NEXT_OFFICE_DAY,
       MAX(IFF(IS_OFFICE_DAY, D, NULL)) OVER (ORDER BY D ROWS BETWEEN 7 PRECEDING AND CURRENT ROW) AS PREV_OFFICE_DAY,
       SUM(IS_OFFICE_DAY::INT) OVER (ORDER BY D ROWS UNBOUNDED PRECEDING) AS OFFICE_IDX
FROM f;

-- Streets per municipality, numbered so a pick is SYN_U * street count. STREET_FULL writes out
-- the names the CTT file abbreviates (R., Av., Tv.): the plant and the address points use it.
CREATE OR REPLACE TABLE W_STREET AS
SELECT DICOFRE,
       ROW_NUMBER() OVER (PARTITION BY DICOFRE ORDER BY CP4, CP3, STREET_NAME) AS IDX,
       CP4, CP3, POSTAL_DESIGNATION, LOCALITY, STREET_TYPE, STREET_NAME,
       CASE WHEN STARTSWITH(STREET_NAME, 'R. ') THEN 'Rua ' || SUBSTR(STREET_NAME, 4)
            WHEN STARTSWITH(STREET_NAME, 'Av. ') THEN 'Avenida ' || SUBSTR(STREET_NAME, 5)
            WHEN STARTSWITH(STREET_NAME, 'Tv. ') THEN 'Travessa ' || SUBSTR(STREET_NAME, 5)
            ELSE STREET_NAME END::VARCHAR AS STREET_FULL
FROM REF_POSTAL_STREET
WHERE STREET_NAME IS NOT NULL AND CP4 IS NOT NULL;
CREATE OR REPLACE TABLE W_MUNI AS
SELECT m.*, s.N_STREETS,
       COALESCE(v.STANDARD_RATE_PCT, 23) / 100 AS VAT_RATE,
       -- Urban density proxy drives apartment share, site density and DIGI exposure.
       LEAST(1, m.POPULATION_2021 / 250000) AS URBANITY
FROM REF_MUNICIPALITY m
JOIN (SELECT DICOFRE, COUNT(*) AS N_STREETS FROM W_STREET GROUP BY DICOFRE) s ON s.DICOFRE = m.DICOFRE
LEFT JOIN REF_VAT v ON v.REGION_TYPE = m.REGION_TYPE AND v.VALID_TO IS NULL;
-- The land of each municipality (reference/municipality_land.csv: its CAOP outline less the sea,
-- estuaries, lagoons, rivers and reservoirs Overture Maps maps in it) and the anchor point on it.
-- Sites and addresses are drawn around the municipal seat and redrawn around the anchor until they
-- fall on their municipality's land (02_world_20, 02_world_50), so no point lands in the sea, in an
-- estuary or in the next municipality; the plant's boxes and cabinets stay on it too (02_world_52).
-- The tests are planar in longitude and latitude (GEOMETRY): over edges of at most a few hundred
-- metres that is the same line as on the sphere, and much cheaper.
CREATE OR REPLACE TABLE W_MUNI_AREA AS
SELECT a.DICOFRE, TO_GEOMETRY(l.WKT) AS AREA, a.ANCHOR_LATITUDE, a.ANCHOR_LONGITUDE
FROM REF_MUNICIPALITY_AREA a
JOIN REF_MUNICIPALITY_LAND l ON l.DICOFRE = a.DICOFRE;

-- -----------------------------------------------------------------------------
-- Weighted pick lists: 100,000 buckets per list, so a pick is an equality join
-- on SYN_B(key, purpose) instead of a range join.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_PICK_SOURCE (LIST VARCHAR, ITEM VARCHAR, WEIGHT FLOAT);
INSERT INTO W_PICK_SOURCE
-- Only municipalities with real CTT street data receive customers.
SELECT 'MUNI_RES', DICOFRE, POPULATION_2021 FROM W_MUNI
UNION ALL SELECT 'MUNI_BUS', DICOFRE, POWER(POPULATION_2021, 1.15) FROM W_MUNI
UNION ALL SELECT 'SURNAME', SURNAME, WEIGHT FROM REF_SURNAME WHERE WEIGHT > 0
UNION ALL SELECT 'FN_' || GENDER || '_' || BIRTH_DECADE, NAME, WEIGHT FROM REF_FIRST_NAME WHERE WEIGHT > 0
UNION ALL SELECT 'BANK', BANK_CODE, WEIGHT FROM REF_BANK WHERE WEIGHT > 0
UNION ALL SELECT 'ROAM_OUT', ISO2, OUTBOUND_WEIGHT FROM REF_ROAMING_COUNTRY WHERE OUTBOUND_WEIGHT > 0
UNION ALL SELECT 'ROAM_IN', ISO2, INBOUND_WEIGHT FROM REF_ROAMING_COUNTRY WHERE INBOUND_WEIGHT > 0
UNION ALL SELECT 'IRSF', PREFIX, IFF(RISK_LEVEL = 'high', 3, 1) FROM REF_IRSF_DEST
-- Donor operators for numbers ported in: market share of the operators that existed at the time.
UNION ALL SELECT 'DONOR', OPERATOR, MOBILE_SHARE_4Q2025 FROM REF_COMPETITOR WHERE MOBILE_SHARE_4Q2025 > 0
-- Handsets on sale in each year, newer models favoured.
UNION ALL
SELECT 'HANDSET_' || y.Y, h.BRAND || '|' || h.MODEL,
       h.WEIGHT * EXP(-0.45 * GREATEST(0, y.Y - YEAR(h.LAUNCH_DATE)))
FROM REF_HANDSET h
JOIN (SELECT 2016 + SEQ4() AS Y FROM TABLE(GENERATOR(ROWCOUNT => 11))) y ON YEAR(h.LAUNCH_DATE) <= y.Y
WHERE h.WEIGHT > 0;

CREATE OR REPLACE TABLE W_PICK AS
WITH hi AS (
  SELECT LIST, ITEM,
         (SUM((WEIGHT)::NUMBER(38,12)) OVER (PARTITION BY LIST ORDER BY ITEM ROWS UNBOUNDED PRECEDING))::FLOAT
           / (SUM((WEIGHT)::NUMBER(38,12)) OVER (PARTITION BY LIST))::FLOAT AS HI
  FROM W_PICK_SOURCE
), w AS (
  -- Each item's range starts exactly where the previous one ends, so every bucket maps to
  -- one item (a separately computed lower edge can differ by float rounding).
  SELECT LIST, ITEM, COALESCE(LAG(HI) OVER (PARTITION BY LIST ORDER BY ITEM), 0) AS LO,
         IFF(ROW_NUMBER() OVER (PARTITION BY LIST ORDER BY ITEM DESC) = 1, 2, HI) AS HI
  FROM hi
), b AS (SELECT SEQ4() AS B FROM TABLE(GENERATOR(ROWCOUNT => 100000)))
SELECT w.LIST, b.B, w.ITEM
FROM b JOIN w ON (b.B + 0.5) / 100000 >= w.LO AND (b.B + 0.5) / 100000 < w.HI;

SELECT IFF(COUNT(*) = 0 OR MAX(N) <> 100000 OR MIN(N) <> 100000 OR MAX(D) <> 100000,
           'CHECK FAILED (pick lists): every list needs exactly one item per bucket 0..99999; got '
             || LISTAGG(IFF(N <> 100000 OR D <> 100000, LIST || '=' || N || '/' || D, NULL), ', '),
           'pick lists OK: ' || COUNT(*) || ' lists')
FROM (SELECT LIST, COUNT(*) AS N, COUNT(DISTINCT B) AS D FROM W_PICK GROUP BY LIST);
