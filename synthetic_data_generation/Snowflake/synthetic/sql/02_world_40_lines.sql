-- =============================================================================
-- SnowTelco world model, part 4: lines (every SIM and fixed access), numbers,
-- SIM cards, handsets and home equipment, porting in.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Components of each subscription become lines. Family bundles add extra SIMs
-- for larger households (add-on cards).
CREATE OR REPLACE TABLE W_LINE AS
WITH comp AS (
  SELECT s.SUB_N, s.CUST_N, s.SUB_SEQ, s.OFFER_CODE, s.BRAND, s.START_DATE, s.END_DATE, s.END_REASON, s.PREV_SUB_N,
         f.INDEX AS COMP_K, f.VALUE::VARCHAR AS COMPONENT
  FROM W_SUBSCRIPTION s
  JOIN CAT_OFFER o ON o.OFFER_CODE = s.OFFER_CODE,
  TABLE(FLATTEN(SPLIT(o.COMPONENTS, '|'))) f
), addon_base AS (
  -- Extra SIM cards in SnowTelco residential bundles with mobile: one per household member
  -- beyond the included cards (85%), plus a data SIM for a tablet or watch in 18% of homes.
  SELECT s.*, c.HOUSEHOLD_SIZE, c.IS_NEW, o.MOBILE_LINES
  FROM W_SUBSCRIPTION s
  JOIN W_CUSTOMER c ON c.CUST_N = s.CUST_N AND c.CUST_TYPE = 'RES_BUNDLE'
  JOIN CAT_OFFER o ON o.OFFER_CODE = s.OFFER_CODE AND o.MOBILE_LINES > 0 AND o.BRAND = 'SnowTelco' AND o.OFFER_TYPE IN ('4P', '5P')
), addons AS (
  -- New households add extra cards within ~16 months; existing households mostly had them
  -- before the window (est. 92%), the rest join during it. A card that would join after
  -- the bundle ended was never added (removed below).
  SELECT a.SUB_N, a.CUST_N, a.SUB_SEQ, a.OFFER_CODE, a.BRAND,
         CASE WHEN a.IS_NEW THEN DATEADD(day, FLOOR(SYN_U2(a.SUB_N, k.INDEX, 'addstart') * 500)::INT, a.START_DATE)
              WHEN a.START_DATE < p.START_DATE AND SYN_U2(a.SUB_N, k.INDEX, 'addinwin') < 0.92
                THEN DATEADD(day, FLOOR(SYN_U2(a.SUB_N, k.INDEX, 'addstart') * DATEDIFF(day, a.START_DATE, p.START_DATE))::INT, a.START_DATE)
              ELSE DATEADD(day, FLOOR(SYN_U2(a.SUB_N, k.INDEX, 'addstart') * (DATEDIFF(day, GREATEST(a.START_DATE, p.START_DATE), p.END_DATE) + 1))::INT,
                           GREATEST(a.START_DATE, p.START_DATE)) END AS START_DATE,
         a.END_DATE, a.END_REASON, a.PREV_SUB_N,
         10 + k.INDEX AS COMP_K, 'MOBILE_30GB' AS COMPONENT
  FROM addon_base a, W_PARAM p,
  TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, GREATEST(0, a.HOUSEHOLD_SIZE - a.MOBILE_LINES) + 1))) k
  WHERE IFF(k.INDEX < GREATEST(0, a.HOUSEHOLD_SIZE - a.MOBILE_LINES),
            SYN_U2(a.SUB_N, k.INDEX, 'addon') < 0.85,
            SYN_U(a.SUB_N, 'datasim') < 0.18)
)
SELECT x.SUB_N * 100 + x.COMP_K AS LINE_N,
       -- Dense line number for derived SID IDs (devices, usage, events) so they stay below 10^13 per type.
       ROW_NUMBER() OVER (ORDER BY x.SUB_N * 100 + x.COMP_K) AS LINE_SEQ,
       x.*,
       CASE WHEN x.COMPONENT LIKE 'MOBILE%' OR x.COMPONENT = 'M2M_1GB' THEN 'MOBILE'
            WHEN x.COMPONENT LIKE 'FIBRE%' OR x.COMPONENT LIKE 'DSL%' THEN 'BROADBAND'
            WHEN x.COMPONENT IN ('TV_SPORTS', 'TV_MOVIES') THEN 'TV_PACK'
            WHEN x.COMPONENT LIKE 'TV%' THEN 'TV'
            WHEN x.COMPONENT = 'VOICE_FIXED' THEN 'FIXED_VOICE'
            ELSE 'OTT' END AS LINE_TYPE,
       x.COMP_K >= 10 AS IS_ADDON
FROM (SELECT * FROM comp UNION ALL SELECT * FROM addons) x;

DELETE FROM W_LINE WHERE START_DATE > (SELECT END_DATE FROM W_PARAM) OR START_DATE > COALESCE(END_DATE, '9999-12-31')
                      OR (IS_ADDON AND START_DATE >= COALESCE(END_DATE, '9999-12-31'));

-- Plan changes keep the same SIMs and numbers: link the new line to the old one.
CREATE OR REPLACE TABLE W_LINE_CONTINUITY AS
SELECT n.LINE_N AS NEW_LINE_N, o.LINE_N AS OLD_LINE_N
FROM W_LINE n
JOIN W_LINE o ON o.SUB_N = n.PREV_SUB_N AND o.LINE_TYPE = n.LINE_TYPE
QUALIFY ROW_NUMBER() OVER (PARTITION BY n.LINE_N ORDER BY ABS(o.COMP_K - n.COMP_K), o.LINE_N) = 1
    AND ROW_NUMBER() OVER (PARTITION BY o.LINE_N ORDER BY ABS(o.COMP_K - n.COMP_K), n.LINE_N) = 1;

-- Numbering and identifiers. The "number owner" line is the first line that used the number.
-- Every number is unique: numbers are handed out by rank within their range (SYN_SLOT),
-- never drawn at random.
CREATE OR REPLACE TABLE W_NUMBER AS
WITH l AS (
  SELECT l.*, COALESCE(c.OLD_LINE_N, l.LINE_N) AS NUM_LINE_N
  FROM W_LINE l LEFT JOIN W_LINE_CONTINUITY c ON c.NEW_LINE_N = l.LINE_N
  WHERE l.LINE_TYPE IN ('MOBILE', 'FIXED_VOICE')
), first_use AS (
  SELECT l.*, cu.IS_NEW, cu.CUST_TYPE, cu.WON_FROM, a.FIXED_AREA_CODE,
         -- When the number was obtained: at the line's start for new customers; for existing
         -- ones some time between joining and the current plan.
         IFF(cu.IS_NEW, l.START_DATE,
             DATEADD(day, FLOOR(SYN_U(l.LINE_N, 'nsince') * GREATEST(0, DATEDIFF(day, cu.ACQ_DATE, l.START_DATE)))::INT, cu.ACQ_DATE)) AS NUMBER_SINCE
  FROM l
  JOIN W_CUSTOMER cu ON cu.CUST_N = l.CUST_N
  JOIN W_ADDRESS a ON a.PERSON_N = IFF(cu.IS_ORGANIZATION, 5000000 + cu.CUST_N, cu.CUST_N)
  WHERE l.NUM_LINE_N = l.LINE_N
), pt AS (
  -- Mobile numbers ported in keep the donor's prefix. SnowTelco has no historical range: its
  -- own blocks are in the 92 range, which ANACOM opened to new operators in July 2007, so
  -- older numbers are all ported, and most long-standing customers brought their number
  -- from MEO, NOS or Vodafone (est. 70%; 50% of new customers port in, and 65% of those Floco
  -- wins from another operator, from that operator). The donor must have been operating when
  -- the number was obtained (before 2007: 2006 shares, est.).
  SELECT f.*,
         f.LINE_TYPE = 'MOBILE' AND f.COMPONENT <> 'M2M_1GB'
           AND (f.NUMBER_SINCE < '2007-07-12'
                OR SYN_U(f.LINE_N, 'portin') < CASE WHEN f.WON_FROM IS NOT NULL THEN 0.65 WHEN f.IS_NEW THEN 0.50 ELSE 0.70 END) AS PORTED,
         CASE WHEN f.WON_FROM IS NOT NULL THEN f.WON_FROM
              WHEN d.ITEM IS NOT NULL AND COALESCE(rc.COMMERCIAL_LAUNCH_DATE, '1990-01-01') < f.NUMBER_SINCE THEN d.ITEM
              WHEN SYN_U(f.LINE_N, 'hdonor') < 0.46 THEN 'MEO' WHEN SYN_U(f.LINE_N, 'hdonor') < 0.81 THEN 'Vodafone' ELSE 'NOS' END AS DONOR,
         -- New customers bring their fixed number too: 22% of homes and 55% of businesses (est.),
         -- calibrated with the port-outs (W_PORT) to SnowTelco's ~25% of fixed voice in ANACOM's
         -- 23-35 thousand geographic ports a quarter. A geographic number keeps its area code,
         -- so it is numbered like SnowTelco's own (the donor's block inside the area is not
         -- modelled). Donors by fixed direct-access share (MEO 42.0, NOS 34.4, Vodafone 21.1,
         -- DIGI/NOWO 1.9, ANACOM 4T2025); a business brings its lines from MEO, NOS or Vodafone
         -- (non-residential shares 54.1 / 25.7 / 16.6), one operator per company.
         f.LINE_TYPE = 'FIXED_VOICE' AND f.IS_NEW
           AND SYN_U(f.LINE_N, 'fportin') < IFF(f.CUST_TYPE IN ('SOHO', 'SME', 'CORP', 'PUB'), 0.55, 0.22) AS FIXED_PORTED,
         CASE WHEN f.CUST_TYPE IN ('SOHO', 'SME', 'CORP', 'PUB')
              THEN CASE WHEN SYN_U(f.CUST_N, 'fdonor') < 54.1 / 96.4 THEN 'MEO' WHEN SYN_U(f.CUST_N, 'fdonor') < 79.8 / 96.4 THEN 'NOS' ELSE 'Vodafone' END
              WHEN SYN_U(f.LINE_N, 'fdonor') < 42.0 / 99.4 THEN 'MEO' WHEN SYN_U(f.LINE_N, 'fdonor') < 76.4 / 99.4 THEN 'NOS'
              WHEN SYN_U(f.LINE_N, 'fdonor') < 97.5 / 99.4 THEN 'Vodafone' WHEN f.NUMBER_SINCE < '2024-11-04' THEN 'NOWO' ELSE 'DIGI' END AS FIXED_DONOR
  FROM first_use f
  LEFT JOIN W_PICK d ON d.LIST = 'DONOR' AND d.B = SYN_B(f.LINE_N, 'donor')
  LEFT JOIN REF_COMPETITOR rc ON rc.OPERATOR = d.ITEM
), pre AS (
  SELECT p.*,
         CASE WHEN p.LINE_TYPE = 'FIXED_VOICE' THEN 'FIXED' WHEN p.COMPONENT = 'M2M_1GB' THEN 'M2M'
              WHEN p.PORTED THEN 'PORTED' ELSE 'OWN' END AS POOL,
         CASE WHEN p.LINE_TYPE = 'FIXED_VOICE' THEN p.FIXED_AREA_CODE
              -- M2M/IoT SIMs use a long, non-dialable machine range (12 digits; format is an assumption).
              WHEN p.COMPONENT = 'M2M_1GB' THEN '61'
              -- Ported-in numbers keep a block the donor really holds (ANACOM numbering register),
              -- picked in proportion to the block's size, so mostly the historical two-digit
              -- range (91/93/96), and always that range before 2007.
              WHEN p.PORTED THEN dp.PREFIX END AS FIXED_PREFIX
  FROM pt p
  LEFT JOIN (
    SELECT x.*, SUM(x.CAP) OVER (PARTITION BY x.OPERATOR ORDER BY x.K ROWS UNBOUNDED PRECEDING) - x.CAP AS LO,
           SUM(x.CAP) OVER (PARTITION BY x.OPERATOR) AS TOT
    FROM (SELECT c.OPERATOR, f.VALUE::VARCHAR AS PREFIX, f.INDEX AS K, POWER(10, 9 - LENGTH(f.VALUE::VARCHAR)) AS CAP
          FROM REF_COMPETITOR c, TABLE(FLATTEN(SPLIT(c.ORIGINAL_MOBILE_PREFIXES, '|'))) f) x
  ) dp ON p.PORTED AND dp.OPERATOR = p.DONOR
      AND IFF(p.NUMBER_SINCE < '2007-07-12', dp.K = 0,
              SYN_U(p.LINE_N, 'dblk') * dp.TOT >= dp.LO AND SYN_U(p.LINE_N, 'dblk') * dp.TOT < dp.LO + dp.CAP)
), own AS (
  -- SnowTelco's own numbering: the 19 four-digit 92 blocks not held by MEO, NOS, Vodafone,
  -- DIGI or Lycamobile in the register (SnowTelco is fictional; holding these blocks is an
  -- assumption), taken up in this order as the base grew: oldest numbers in 9234.
  SELECT LINE_N, FLOOR((ROW_NUMBER() OVER (ORDER BY NUMBER_SINCE, LINE_N) - 1) * 19 / COUNT(*) OVER ()) AS BLK
  FROM pre WHERE POOL = 'OWN'
), r0 AS (
  SELECT pre.*,
         COALESCE(pre.FIXED_PREFIX, ARRAY_CONSTRUCT('9234', '9285', '9286', '9287', '9288', '9289', '9223', '9224', '9225', '9226',
                                                    '9227', '9228', '9229', '9295', '9296', '9297', '9298', '9299', '9209')[own.BLK]::VARCHAR) AS PREFIX
  FROM pre LEFT JOIN own ON own.LINE_N = pre.LINE_N
), r AS (
  SELECT r0.*, IFF(r0.POOL = 'M2M', 10, 9 - LENGTH(r0.PREFIX)) AS DIGITS,
         ROW_NUMBER() OVER (PARTITION BY r0.POOL, r0.PREFIX ORDER BY IFF(r0.POOL = 'OWN', r0.NUMBER_SINCE, NULL), HASH(r0.LINE_N, 'nrank')) - 1 AS WR
  FROM r0
)
SELECT r.LINE_N AS NUM_LINE_N, r.LINE_TYPE, r.POOL = 'PORTED' OR (r.POOL = 'FIXED' AND r.FIXED_PORTED) AS IS_PORTED_IN,
       CASE WHEN r.POOL = 'PORTED' THEN r.DONOR WHEN r.POOL = 'FIXED' AND r.FIXED_PORTED THEN r.FIXED_DONOR END AS DONOR_OPERATOR,
       -- Ported-in numbers take even slots of the donor range; other operators' customers
       -- (contact numbers, part 2) hold the odd ones.
       r.PREFIX || LPAD(SYN_SLOT(IFF(r.POOL = 'PORTED', 2 * r.WR, r.WR), POWER(10, r.DIGITS)::NUMBER(38, 0))::VARCHAR, r.DIGITS, '0') AS PHONE_NUMBER,
       r.NUMBER_SINCE
FROM r;

-- Every numbered line and the line that owns its number (plan changes keep the number).
CREATE OR REPLACE TABLE W_LINE_NUMBER AS
SELECT l.LINE_N, n.NUM_LINE_N, n.PHONE_NUMBER
FROM W_LINE l
LEFT JOIN W_LINE_CONTINUITY c ON c.NEW_LINE_N = l.LINE_N
JOIN W_NUMBER n ON n.NUM_LINE_N = COALESCE(c.OLD_LINE_N, l.LINE_N);

-- Contact number on file: most account holders give their own SnowTelco mobile (est. 85%),
-- company contact persons one of the company's lines; the rest keep another operator's number.
UPDATE W_PERSON_ID i SET CONTACT_MOBILE = x.PHONE_NUMBER
FROM (
  SELECT p.PERSON_N, ln.PHONE_NUMBER
  FROM W_PERSON p
  JOIN W_LINE l ON l.CUST_N = p.CUST_N AND l.LINE_TYPE = 'MOBILE' AND l.COMPONENT <> 'M2M_1GB'
  JOIN W_LINE_NUMBER ln ON ln.LINE_N = l.LINE_N
  WHERE SYN_U(p.PERSON_N, 'ownmob') < 0.85
  QUALIFY ROW_NUMBER() OVER (PARTITION BY p.PERSON_N ORDER BY l.START_DATE, l.LINE_N) = 1
) x
WHERE x.PERSON_N = i.PERSON_N;

-- Equipment: SIMs (ICCID/IMSI), handsets (IMEI), fibre routers and TV boxes.
-- DEVICE_N = LINE_N * 10 + kind (1 SIM, 2 handset, 3 router, 4 TV box, 5-6 replacement SIMs).
-- Every identifier is unique: ICCID = 89 351 19 + card serial (line sequence and kind),
-- IMSI = 268 19 + scattered MSIN, IMEI = TAC + serial ranked within the TAC, router and
-- TV box serials = vendor code + hex serial ranked within the vendor.
CREATE OR REPLACE TABLE W_DEVICE AS
SELECT l.LINE_N * 10 + 1 AS DEVICE_N, l.LINE_N, 'SIM'::VARCHAR AS DEVICE_TYPE, NULL::VARCHAR AS BRAND, 'USIM 5G'::VARCHAR AS MODEL,
       SYN_LUHN('8935119' || LPAD((l.LINE_SEQ * 10 + 1)::VARCHAR, 12, '0')) AS SERIAL,
       '26819' || LPAD(SYN_SLOT(l.LINE_SEQ * 10 + 1, 10000000000)::VARCHAR, 10, '0') AS SECONDARY_ID,
       l.START_DATE AS INSTALL_DATE, NULL::DATE AS REMOVED_DATE
FROM W_LINE l WHERE l.LINE_TYPE = 'MOBILE'
UNION ALL
SELECT h.LINE_N * 10 + 2, h.LINE_N, 'HANDSET', SPLIT_PART(h.ITEM, '|', 1), SPLIT_PART(h.ITEM, '|', 2),
       SYN_LUHN(h.TAC || LPAD(SYN_SLOT(ROW_NUMBER() OVER (PARTITION BY h.TAC ORDER BY h.LINE_N) - 1, 1000000)::VARCHAR, 6, '0')),
       NULL, h.START_DATE, NULL
FROM (
  SELECT x.*, COALESCE(NULLIF(rh.TAC, ''), LPAD((35000000 + MOD(ABS(HASH(x.ITEM)), 999999))::VARCHAR, 8, '0')) AS TAC
  FROM (
    -- A model still unreleased on the line's start date is swapped for the pick from the
    -- previous year's range (handsets are never sold before their launch).
    SELECT l.LINE_N, l.START_DATE, IFF(COALESCE(r1.LAUNCH_DATE, '1900-01-01') <= l.START_DATE, h1.ITEM, h0.ITEM) AS ITEM
    FROM W_LINE l
    JOIN W_PICK h1 ON h1.LIST = 'HANDSET_' || LEAST(2026, GREATEST(2016, YEAR(l.START_DATE))) AND h1.B = SYN_B(l.LINE_N, 'handset')
    JOIN W_PICK h0 ON h0.LIST = 'HANDSET_' || LEAST(2026, GREATEST(2016, YEAR(l.START_DATE) - 1)) AND h0.B = SYN_B(l.LINE_N, 'handset')
    LEFT JOIN REF_HANDSET r1 ON r1.BRAND || '|' || r1.MODEL = h1.ITEM
    WHERE l.LINE_TYPE = 'MOBILE' AND l.COMPONENT NOT IN ('M2M_1GB', 'MOBILE_PREPAID')
      AND SYN_U(l.LINE_N, 'hashandset') < 0.38   -- share of postpaid lines that bought a handset from SnowTelco (est.)
  ) x
  LEFT JOIN REF_HANDSET rh ON rh.BRAND || '|' || rh.MODEL = x.ITEM
) h
UNION ALL
SELECT r.LINE_N * 10 + 3, r.LINE_N, IFF(r.COMPONENT LIKE 'DSL%', 'ROUTER_DSL', 'ONT_ROUTER'), IFF(r.IS_ZTE, 'ZTE', 'Huawei'),
       -- GPON ONTs for fibre; ADSL2+/VDSL2 home gateways for copper lines.
       CASE WHEN r.COMPONENT LIKE 'DSL%' THEN IFF(r.IS_ZTE, 'ZXHN H298A', 'HG658 V2')
            ELSE IFF(r.IS_ZTE, 'ZXHN F6640', 'HG8245X6') END,
       IFF(r.IS_ZTE, 'ZTEG', 'HWTC') || TO_CHAR(SYN_SLOT(ROW_NUMBER() OVER (PARTITION BY r.IS_ZTE ORDER BY r.LINE_N) - 1, 4294967296), '0XXXXXXX'),
       NULL, r.START_DATE, NULL
FROM (SELECT l.*, SYN_U(l.LINE_N, 'ontv') < 0.6 AS IS_ZTE FROM W_LINE l WHERE l.LINE_TYPE = 'BROADBAND') r
UNION ALL
SELECT l.LINE_N * 10 + 4, l.LINE_N, 'TV_BOX', 'Kaonmedia', IFF(l.COMPONENT = 'TV_SAT_100', 'KSTB6077 Sat', 'KSTB7260 4K'),
       'KAON' || TO_CHAR(SYN_SLOT(ROW_NUMBER() OVER (ORDER BY l.LINE_N) - 1, 1099511627776), '0XXXXXXXXX'), NULL, l.START_DATE, NULL
FROM W_LINE l WHERE l.LINE_TYPE = 'TV';

SELECT CASE WHEN (SELECT COUNT(*) - COUNT(DISTINCT PHONE_NUMBER) FROM W_NUMBER) > 0 THEN 'CHECK FAILED (lines): duplicate phone numbers'
            WHEN (SELECT COUNT(*) - COUNT(DISTINCT SERIAL) FROM W_DEVICE) > 0 THEN 'CHECK FAILED (lines): duplicate device serials'
            WHEN (SELECT COUNT(SECONDARY_ID) - COUNT(DISTINCT SECONDARY_ID) FROM W_DEVICE) > 0 THEN 'CHECK FAILED (lines): duplicate IMSIs'
            WHEN (SELECT COUNT(*) - COUNT(DISTINCT CONTACT_MOBILE) FROM W_PERSON_ID) > 0 THEN 'CHECK FAILED (lines): shared contact numbers'
            WHEN COUNT_IF(IS_ADDON AND START_DATE >= COALESCE(END_DATE, '9999-12-31')) > 0 THEN 'CHECK FAILED (lines): zero-length add-on lines'
            WHEN (SELECT COUNT(*) FROM W_DEVICE d JOIN REF_HANDSET rh ON rh.BRAND = d.BRAND AND rh.MODEL = d.MODEL
                  WHERE d.DEVICE_TYPE = 'HANDSET' AND d.INSTALL_DATE < rh.LAUNCH_DATE) > 0 THEN 'CHECK FAILED (lines): handsets sold before launch'
            ELSE 'lines OK: ' || COUNT(*) || ' lines, ' || COUNT_IF(LINE_TYPE = 'MOBILE') || ' mobile, '
                 || COUNT_IF(LINE_TYPE = 'BROADBAND') || ' broadband; numbers: ' || (SELECT COUNT(*) FROM W_NUMBER)
                 || ' (' || (SELECT COUNT_IF(IS_PORTED_IN) FROM W_NUMBER) || ' ported in); devices: ' || (SELECT COUNT(*) FROM W_DEVICE) END
FROM W_LINE;
