-- =============================================================================
-- SnowTelco world model, part 6e: rating. What the charging system adds to raw
-- usage: the countries and currencies the partners use, SnowTelco's roaming zones
-- and usage tariff, the chargeable usage outside the plan rated per line and day
-- (roaming outside the EU), and the data allowance of capped plans as a balance:
-- credited at the start of each cycle and by extra packs, debited by use, slowed
-- to 128 kbps at zero. Billing (02_world_70) charges what is rated here.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Countries (Portugal and every roaming partner country) and their currencies.
CREATE OR REPLACE TABLE W_COUNTRY AS
SELECT ROW_NUMBER() OVER (ORDER BY column1) AS COUNTRY_N, column1::VARCHAR AS ISO2, column2::VARCHAR AS ISO3,
       column3::VARCHAR AS NAME_PT, column4::VARCHAR AS CURRENCY_CODE
FROM VALUES
  ('AO', 'AGO', 'Angola', 'AOA'), ('AT', 'AUT', 'Áustria', 'EUR'), ('AU', 'AUS', 'Austrália', 'AUD'), ('BE', 'BEL', 'Bélgica', 'EUR'),
  ('BR', 'BRA', 'Brasil', 'BRL'), ('CA', 'CAN', 'Canadá', 'CAD'), ('CH', 'CHE', 'Suíça', 'CHF'), ('CN', 'CHN', 'China', 'CNY'),
  ('CV', 'CPV', 'Cabo Verde', 'CVE'), ('CZ', 'CZE', 'Chéquia', 'CZK'), ('DE', 'DEU', 'Alemanha', 'EUR'), ('DK', 'DNK', 'Dinamarca', 'DKK'),
  ('ES', 'ESP', 'Espanha', 'EUR'), ('FI', 'FIN', 'Finlândia', 'EUR'), ('FR', 'FRA', 'França', 'EUR'), ('GB', 'GBR', 'Reino Unido', 'GBP'),
  ('GR', 'GRC', 'Grécia', 'EUR'), ('HR', 'HRV', 'Croácia', 'EUR'), ('HU', 'HUN', 'Hungria', 'HUF'), ('IE', 'IRL', 'Irlanda', 'EUR'),
  ('IS', 'ISL', 'Islândia', 'ISK'), ('IT', 'ITA', 'Itália', 'EUR'), ('JP', 'JPN', 'Japão', 'JPY'), ('KR', 'KOR', 'Coreia do Sul', 'KRW'),
  ('LU', 'LUX', 'Luxemburgo', 'EUR'), ('MA', 'MAR', 'Marrocos', 'MAD'), ('MT', 'MLT', 'Malta', 'EUR'), ('MZ', 'MOZ', 'Moçambique', 'MZN'),
  ('NL', 'NLD', 'Países Baixos', 'EUR'), ('NO', 'NOR', 'Noruega', 'NOK'), ('PL', 'POL', 'Polónia', 'PLN'), ('PT', 'PRT', 'Portugal', 'EUR'),
  ('RO', 'ROU', 'Roménia', 'RON'), ('SE', 'SWE', 'Suécia', 'SEK'), ('TR', 'TUR', 'Turquia', 'TRY'), ('UA', 'UKR', 'Ucrânia', 'UAH'),
  ('US', 'USA', 'Estados Unidos', 'USD'), ('ZA', 'ZAF', 'África do Sul', 'ZAR');

CREATE OR REPLACE TABLE W_CURRENCY AS
SELECT ROW_NUMBER() OVER (ORDER BY c.CODE) AS CURRENCY_N, c.CODE, s.SYMBOL
FROM (SELECT DISTINCT CURRENCY_CODE AS CODE FROM W_COUNTRY) c
LEFT JOIN (SELECT column1::VARCHAR AS CODE, column2::VARCHAR AS SYMBOL FROM VALUES
  ('EUR', '€'), ('USD', 'US$'), ('GBP', '£'), ('CHF', 'CHF'), ('BRL', 'R$'), ('AOA', 'Kz'), ('CVE', 'CVE'), ('CZK', 'Kč'),
  ('DKK', 'kr.'), ('HUF', 'Ft'), ('ISK', 'kr'), ('JPY', '¥'), ('KRW', '₩'), ('MAD', 'DH'), ('MZN', 'MT'), ('NOK', 'kr'),
  ('PLN', 'zł'), ('RON', 'lei'), ('SEK', 'kr'), ('TRY', '₺'), ('UAH', '₴'), ('ZAR', 'R'), ('AUD', 'A$'), ('CAD', 'C$'), ('CNY', '¥')) s
  ON s.CODE = c.CODE;

-- Exchange rates (units of currency per euro), one per currency and month (fx_rates.csv).
CREATE OR REPLACE TABLE W_FX_RATE AS
SELECT ROW_NUMBER() OVER (ORDER BY f.ISO_CODE, f.RATE_DATE) AS FX_N, f.ISO_CODE AS CURRENCY_CODE,
       DATE_TRUNC(month, f.RATE_DATE)::DATE AS MONTH_START, f.RATE_PER_EUR,
       CASE WHEN f.SOURCE ILIKE '%EXR.M.%' THEN 'média mensal do BCE' WHEN f.STATUS = 'estimate' THEN 'estimativa'
            ELSE 'taxa de referência' END AS BASIS
FROM REF_FX_RATE f
WHERE f.RATE_PER_EUR > 0
QUALIFY ROW_NUMBER() OVER (PARTITION BY f.ISO_CODE, DATE_TRUNC(month, f.RATE_DATE) ORDER BY f.RATE_DATE DESC) = 1;

-- -----------------------------------------------------------------------------
-- SnowTelco roaming zones (catalog/roaming_zone_countries.csv): zone 1 is roam like at
-- home (EU/EEA, the UK, Ukraine from 2026); zones 2-4 price calls and SMS, data zones 1-3
-- price data. Each country's zones and each zone's prices are the median of MEO, NOS and
-- Vodafone (reference/roaming_zones.csv, retail_usage_rates.csv).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_ROAM_ZONE AS
SELECT column1 AS ZONE_N, column2::VARCHAR AS ZONE_CODE, column3::VARCHAR AS ZONE_NAME, column4::DATE AS VALID_FROM, NULL::DATE AS VALID_TO
FROM VALUES
  (1, 'Z1', 'Zona 1 - UE/EEE e Reino Unido (roam like at home)', '2017-06-15'),
  (2, 'Z2', 'Zona 2 - voz e SMS', '2017-06-15'), (3, 'Z3', 'Zona 3 - voz e SMS', '2017-06-15'), (4, 'Z4', 'Zona 4 - voz e SMS', '2017-06-15'),
  (5, 'D1', 'Dados 1 - Suíça', '2017-06-15'), (6, 'D2', 'Dados 2', '2017-06-15'), (7, 'D3', 'Dados 3', '2017-06-15');

CREATE OR REPLACE TABLE W_ZONE_COUNTRY AS
SELECT ROW_NUMBER() OVER (ORDER BY m.ISO2, m.VALID_FROM, m.ZONE_CODE) AS MEMBER_N, z.ZONE_N, m.ZONE_CODE, m.ISO2, m.VALID_FROM, m.VALID_TO
FROM (SELECT ISO2, VOICE_ZONE AS ZONE_CODE, VALID_FROM, VALID_TO FROM CAT_ROAM_ZONE_COUNTRY
      UNION SELECT ISO2, DATA_ZONE, VALID_FROM, VALID_TO FROM CAT_ROAM_ZONE_COUNTRY) m
JOIN W_ROAM_ZONE z ON z.ZONE_CODE = m.ZONE_CODE;

-- Usage tariff (catalog/usage_tariff.csv), prices net of VAT.
CREATE OR REPLACE TABLE W_USAGE_TARIFF AS
SELECT ROW_NUMBER() OVER (ORDER BY t.RATE_CODE, t.ZONE_CODE, t.VALID_FROM) AS TARIFF_N,
       t.RATE_CODE || '-' || t.ZONE_CODE || '-' || TO_VARCHAR(t.VALID_FROM, 'YYYYMMDD') AS RATE_ID, t.RATE_CODE, t.NAME,
       t.DERIVATION AS DESCRIPTION, z.ZONE_N, t.ZONE_CODE, t.SERVICE, t.UNIT, t.PRICE_EUR_EXCL_VAT AS PRICE_NET, t.PRICE_EUR_INCL_VAT AS PRICE_GROSS,
       t.VALID_FROM, t.VALID_TO,
       -- usage it rates (rating.py PRODUCT_USAGE_SPECS): 2 extra packs, 5 EU fair-use and
       -- permanent-roaming surcharges, 1 roaming outside the EU
       CASE t.RATE_CODE WHEN 'PACOTE_DADOS_5GB' THEN 2 WHEN 'SOBRETAXA_DADOS_UE' THEN 5 ELSE 1 END AS USAGE_SPEC_K
FROM CAT_USAGE_TARIFF t
LEFT JOIN W_ROAM_ZONE z ON z.ZONE_CODE = t.ZONE_CODE;

-- Rated usage outside the plan: each day abroad outside roam like at home (W_ROAM_DAY,
-- 02_world_60) at the zone's prices. A day pass day costs the pass and includes 30 minutes
-- (made and received) and 30 SMS; beyond them, and on days without the pass, minutes and
-- SMS cost the zone's price. Extra data packs are added below, with the allowances.
CREATE OR REPLACE TABLE W_RATED_USAGE AS
WITH t AS (
  SELECT RATE_CODE, ZONE_CODE, PRICE_NET AS P, VALID_FROM, COALESCE(VALID_TO, '9999-12-31'::DATE) AS VALID_TO FROM W_USAGE_TARIFF
), r AS (
  SELECT rd.*, l.LINE_SEQ, l.SUB_N, d.HAS_DAILY_USAGE AS HAS_DAILY, c.NAME_PT AS COUNTRY, z.ZONE_NAME,
         vo.P AS P_VO, vi.P AS P_VI, sm.P AS P_SMS, dm.P AS P_MB, ps.P AS P_PASS,
         rd.ON_PASS AND rd.DATA_MB > 0 AS PASS_USED
  FROM W_ROAM_DAY rd
  JOIN W_LINE l ON l.LINE_N = rd.LINE_N
  JOIN W_DAY d ON d.D = rd.D
  JOIN W_COUNTRY c ON c.ISO2 = rd.ISO2
  JOIN W_ROAM_ZONE z ON z.ZONE_CODE = rd.VOICE_ZONE
  JOIN t vo ON vo.RATE_CODE = 'ROAM_VOZ_EFETUADA' AND vo.ZONE_CODE = rd.VOICE_ZONE AND rd.D BETWEEN vo.VALID_FROM AND vo.VALID_TO
  JOIN t vi ON vi.RATE_CODE = 'ROAM_VOZ_RECEBIDA' AND vi.ZONE_CODE = rd.VOICE_ZONE AND rd.D BETWEEN vi.VALID_FROM AND vi.VALID_TO
  JOIN t sm ON sm.RATE_CODE = 'ROAM_SMS' AND sm.ZONE_CODE = rd.VOICE_ZONE AND rd.D BETWEEN sm.VALID_FROM AND sm.VALID_TO
  JOIN t dm ON dm.RATE_CODE = 'ROAM_DADOS' AND dm.ZONE_CODE = rd.DATA_ZONE AND rd.D BETWEEN dm.VALID_FROM AND dm.VALID_TO
  JOIN t ps ON ps.RATE_CODE = 'ROAM_PASSE_DIA' AND rd.D BETWEEN ps.VALID_FROM AND ps.VALID_TO
), a AS (
  SELECT r.*,
         IFF(r.PASS_USED, r.P_PASS, r.DATA_MB * r.P_MB) AS AMOUNT_DATA,
         IFF(r.PASS_USED, GREATEST(0, r.VOICE_OUT_MIN + r.VOICE_IN_MIN - 30) * r.P_VO, r.VOICE_OUT_MIN * r.P_VO + r.VOICE_IN_MIN * r.P_VI) AS AMOUNT_VOICE,
         IFF(r.PASS_USED, GREATEST(0, r.SMS - 30), r.SMS) * r.P_SMS AS AMOUNT_SMS
  FROM r
)
SELECT a.LINE_SEQ * 1000 + a.DAY_IDX AS RATED_N, 'ROAMING'::VARCHAR AS KIND, a.LINE_N, a.CUST_N, a.SUB_N, a.MONTH_START, a.MONTH_IDX,
       a.D, a.DAY_IDX, a.HAS_DAILY, a.ISO2, a.COUNTRY, a.VOICE_ZONE AS ZONE_CODE, a.ZONE_NAME, a.DATA_ZONE, a.PASS_USED, a.DATA_BARRED,
       a.DATA_MB, a.VOICE_OUT_MIN, a.VOICE_IN_MIN, a.SMS,
       ROUND(a.AMOUNT_DATA, 4) AS AMOUNT_DATA, ROUND(a.AMOUNT_VOICE + a.AMOUNT_SMS, 4) AS AMOUNT_VOICE_SMS,
       ROUND(a.AMOUNT_DATA + a.AMOUNT_VOICE + a.AMOUNT_SMS, 4) AS AMOUNT_NET
FROM a
WHERE a.DATA_MB > 0 OR a.VOICE_OUT_MIN > 0 OR a.VOICE_IN_MIN > 0 OR a.SMS > 0;

-- -----------------------------------------------------------------------------
-- Data allowances of capped plans in the last three cycles (September to November
-- 2026; November is still open at the end of the data). Closed cycles come from the
-- month's usage; the open one day by day, so its daily debits add up to its balance.
-- Data used outside roam like at home is charged (above), not taken from the allowance.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TRANSIENT TABLE W_ALLOWANCE_OPEN_DAY AS
SELECT u.LINE_N, u.D, u.DAY_IDX, IFF(rd.LINE_N IS NOT NULL, 0, u.DATA_MB) AS MB,
       (SUM((IFF(rd.LINE_N IS NOT NULL, 0, u.DATA_MB))::NUMBER(38,12)) OVER (PARTITION BY u.LINE_N ORDER BY u.D))::FLOAT AS CUM
FROM W_USAGE_DAY u
JOIN W_LINE l ON l.LINE_N = u.LINE_N AND l.COMPONENT IN ('MOBILE_10GB', 'MOBILE_20GB', 'MOBILE_30GB', 'MOBILE_50GB')
LEFT JOIN W_ROAM_DAY rd ON rd.LINE_N = u.LINE_N AND rd.D = u.D
WHERE u.D >= (SELECT DATE_TRUNC(month, END_DATE) FROM W_PARAM);

CREATE OR REPLACE TABLE W_ALLOWANCE_MONTH AS
WITH win AS (
  SELECT DATEADD(month, 1, DATE_TRUNC(month, DAILY_FROM))::DATE AS M0, DATE_TRUNC(month, END_DATE)::DATE AS M_OPEN, END_DATE FROM W_PARAM
), lm AS (
  SELECT u.LINE_N, l.LINE_SEQ, u.CUST_N, l.SUB_N, sa.ACCOUNT_N, l.COMPONENT, u.MONTH_START, u.MONTH_IDX, u.CAP_MB, u.EXTRA_PACKS,
         u.DATA_MB, u.CAP_HIT_DATE, lmo.ACT_FROM, IFF(lmo.ACT_TO = w.END_DATE, LAST_DAY(u.MONTH_START), lmo.ACT_TO) AS CYCLE_TO,
         u.MONTH_START = w.M_OPEN AS IS_OPEN,
         -- the same customers buy packs as in the usage layer (02_world_60)
         SYN_U2(u.LINE_N, u.MONTH_IDX, 'xpack') < 0.15 AS BUYS_PACKS
  FROM W_USAGE_MONTH u
  JOIN win w ON u.MONTH_START >= w.M0
  JOIN W_LINE l ON l.LINE_N = u.LINE_N
  JOIN W_LINE_MONTH lmo ON lmo.LINE_N = u.LINE_N AND lmo.MONTH_START = u.MONTH_START
  LEFT JOIN W_SUB_ACCOUNT sa ON sa.SUB_N = l.SUB_N
  WHERE u.CAP_MB IS NOT NULL AND u.ACTIVE_FRACTION > 0
), noneu AS (
  SELECT LINE_N, MONTH_START, SUM((DATA_MB)::NUMBER(38,12))::FLOAT AS MB FROM W_RATED_USAGE WHERE KIND = 'ROAMING' GROUP BY 1, 2
), open_use AS (
  SELECT LINE_N, MAX(CUM) AS MB FROM W_ALLOWANCE_OPEN_DAY GROUP BY 1
), b AS (
  SELECT lm.*, ROUND(lm.CAP_MB, 1) AS GRANT_MB,
         IFF(lm.IS_OPEN, COALESCE(ou.MB, 0), GREATEST(0, lm.DATA_MB - COALESCE(ne.MB, 0))) AS USED_MB
  FROM lm
  LEFT JOIN noneu ne ON ne.LINE_N = lm.LINE_N AND ne.MONTH_START = lm.MONTH_START
  LEFT JOIN open_use ou ON ou.LINE_N = lm.LINE_N AND lm.IS_OPEN
)
SELECT b.LINE_SEQ * 100 + b.MONTH_IDX AS ALLOW_N, b.LINE_N, b.LINE_SEQ, b.CUST_N, b.SUB_N, b.ACCOUNT_N, b.COMPONENT,
       CASE b.COMPONENT WHEN 'MOBILE_10GB' THEN 10 WHEN 'MOBILE_20GB' THEN 20 WHEN 'MOBILE_30GB' THEN 30 ELSE 50 END AS CAP_GB,
       b.MONTH_START, b.MONTH_IDX, b.ACT_FROM AS CYCLE_FROM, b.CYCLE_TO, b.IS_OPEN, b.BUYS_PACKS, b.GRANT_MB,
       IFF(b.IS_OPEN, IFF(b.BUYS_PACKS AND b.USED_MB > b.GRANT_MB, LEAST(10, CEIL((b.USED_MB - b.GRANT_MB) / 5120)), 0), b.EXTRA_PACKS) AS PACKS,
       ROUND(b.USED_MB, 1) AS USED_MB,
       ROUND(LEAST(b.USED_MB, b.GRANT_MB + PACKS * 5120), 1) AS COUNTED_MB,
       ROUND(b.USED_MB - COUNTED_MB, 1) AS SLOWED_MB,
       ROUND(b.GRANT_MB + PACKS * 5120 - COUNTED_MB, 1) AS REMAINING_MB,
       IFF(b.IS_OPEN, NULL, b.CAP_HIT_DATE) AS SLOWED_FROM
FROM b;

-- Credits: the cycle's allowance on its first day, and each extra pack on the day the
-- balance ran out (open cycle: from the days so far; closed cycles: at the month's pace).
CREATE OR REPLACE TABLE W_ALLOWANCE_CREDIT AS
WITH packs AS (
  SELECT a.*, k.INDEX + 1 AS K, LEAST(a.CYCLE_TO, (SELECT END_DATE FROM W_PARAM)) AS LAST_D
  FROM W_ALLOWANCE_MONTH a, TABLE(FLATTEN(INPUT => ARRAY_GENERATE_RANGE(0, a.PACKS))) k
  WHERE a.PACKS > 0
), open_pack AS (
  SELECT p.ALLOW_N, p.K, MIN(o.D) AS D
  FROM packs p JOIN W_ALLOWANCE_OPEN_DAY o ON o.LINE_N = p.LINE_N AND o.CUM > p.GRANT_MB + (p.K - 1) * 5120
  WHERE p.IS_OPEN
  GROUP BY 1, 2
)
SELECT a.ALLOW_N * 100 AS CREDIT_N, a.ALLOW_N, a.LINE_N, a.MONTH_START, 0 AS K, 'PLAFOND' AS KIND, a.CYCLE_FROM AS D, a.GRANT_MB AS MB
FROM W_ALLOWANCE_MONTH a
UNION ALL
SELECT p.ALLOW_N * 100 + p.K, p.ALLOW_N, p.LINE_N, p.MONTH_START, p.K, 'PACOTE',
       COALESCE(op.D, DATEADD(day, LEAST(DATEDIFF(day, p.CYCLE_FROM, p.LAST_D),
                                         GREATEST(0, CEIL((DATEDIFF(day, p.CYCLE_FROM, p.LAST_D) + 1) * (p.GRANT_MB + (p.K - 1) * 5120)
                                                          / NULLIF(p.USED_MB, 0)) - 1))::INT, p.CYCLE_FROM)),
       5120
FROM packs p
LEFT JOIN open_pack op ON op.ALLOW_N = p.ALLOW_N AND op.K = p.K;

-- Daily debits of the open cycle on the sample lines (those with every call and session
-- in the last week, W_EVENT_LINE): what each day took from the balance, and the balance
-- after it. A line stops debiting the day it is slowed: when the allowance runs out, or
-- for pack buyers after their tenth pack.
CREATE OR REPLACE TABLE W_ALLOWANCE_DEBIT_DAY AS
WITH x AS (
  SELECT a.ALLOW_N, a.LINE_N, a.LINE_SEQ, a.GRANT_MB, o.D, o.DAY_IDX, o.MB, o.CUM, o.CUM - o.MB AS CUM_BEFORE,
         a.GRANT_MB + IFF(a.BUYS_PACKS, 10 * 5120, 0) AS LIMIT_MB,
         IFF(a.BUYS_PACKS AND o.CUM > a.GRANT_MB, LEAST(10, CEIL((o.CUM - a.GRANT_MB) / 5120)), 0) AS PACKS_BY_DAY
  FROM W_ALLOWANCE_MONTH a
  JOIN W_EVENT_LINE el ON el.LINE_N = a.LINE_N
  JOIN W_ALLOWANCE_OPEN_DAY o ON o.LINE_N = a.LINE_N
  WHERE a.IS_OPEN
)
SELECT LINE_SEQ * 1000 + DAY_IDX AS DEBIT_N, ALLOW_N, LINE_N, D, DAY_IDX,
       ROUND(LEAST(CUM, LIMIT_MB) - LEAST(CUM_BEFORE, LIMIT_MB), 1) AS MB,
       ROUND(GRANT_MB + PACKS_BY_DAY * 5120 - LEAST(CUM, LIMIT_MB), 1) AS BALANCE_AFTER_MB,
       CUM > LIMIT_MB AND CUM_BEFORE <= LIMIT_MB AS EMPTIES
FROM x
WHERE LEAST(CUM, LIMIT_MB) - LEAST(CUM_BEFORE, LIMIT_MB) > 0;

DROP TABLE IF EXISTS W_ALLOWANCE_OPEN_DAY;

-- Extra data packs as rated usage, on the day each was bought (billed on the next bill;
-- those of the open cycle are rated but not yet billed).
INSERT INTO W_RATED_USAGE (RATED_N, KIND, LINE_N, CUST_N, SUB_N, MONTH_START, MONTH_IDX, D, DAY_IDX, HAS_DAILY, AMOUNT_NET)
SELECT 5000000000000 + c.CREDIT_N, 'PACOTE', c.LINE_N, a.CUST_N, a.SUB_N, c.MONTH_START, a.MONTH_IDX, c.D, d.DAY_IDX, d.HAS_DAILY_USAGE,
       (SELECT PRICE_NET FROM W_USAGE_TARIFF WHERE RATE_CODE = 'PACOTE_DADOS_5GB')
FROM W_ALLOWANCE_CREDIT c
JOIN W_ALLOWANCE_MONTH a ON a.ALLOW_N = c.ALLOW_N
JOIN W_DAY d ON d.D = c.D
WHERE c.KIND = 'PACOTE';

-- EU fair-use surcharges (02_world_60), at the wholesale cap per MB (SOBRETAXA_DADOS_UE): the
-- data used above the month's limit by customers who carried on after the alert, on the alert
-- day; and, for lines warned for permanent roaming that did not show stable links, the data
-- used in the EU/EEA from 14 days after the warning, on the trip's last day. A month with a
-- permanent-roaming surcharge pays only that one. Prepaid lines are rated against their credit
-- (no bill).
INSERT INTO W_RATED_USAGE (RATED_N, KIND, LINE_N, CUST_N, SUB_N, MONTH_START, MONTH_IDX, D, DAY_IDX, HAS_DAILY, ISO2, COUNTRY,
                           ZONE_CODE, ZONE_NAME, DATA_ZONE, PASS_USED, DATA_BARRED, DATA_MB, AMOUNT_DATA, AMOUNT_VOICE_SMS, AMOUNT_NET)
WITH s AS (
  SELECT 6000000000000 + l.LINE_SEQ * 100 + f.MONTH_IDX AS RATED_N, 'SOBRETAXA_UE' AS KIND, f.LINE_N, f.CUST_N, l.SUB_N, f.MONTH_START,
         f.MONTH_IDX, f.ALERT_D AS D, f.ROAM_COUNTRY AS ISO2, f.EXCESS_MB AS MB
  FROM W_FUP_MONTH f JOIN W_LINE l ON l.LINE_N = f.LINE_N
  WHERE f.EXCESS_MB > 0
    AND NOT EXISTS (SELECT 1 FROM W_ROAM_PERM_MONTH p WHERE p.LINE_N = f.LINE_N AND p.MONTH_START = f.MONTH_START AND p.SURCHARGE_MB > 0)
  UNION ALL
  SELECT 7000000000000 + l.LINE_SEQ * 100 + p.MONTH_IDX, 'SOBRETAXA_PERM', p.LINE_N, p.CUST_N, l.SUB_N, p.MONTH_START, p.MONTH_IDX,
         DATEADD(day, u.ROAM_DAYS - 1, u.ROAM_FROM), u.ROAM_COUNTRY, p.SURCHARGE_MB
  FROM W_ROAM_PERM_MONTH p
  JOIN W_USAGE_MONTH u ON u.LINE_N = p.LINE_N AND u.MONTH_START = p.MONTH_START
  JOIN W_LINE l ON l.LINE_N = p.LINE_N
  WHERE p.SURCHARGE_MB > 0
)
SELECT s.RATED_N, s.KIND, s.LINE_N, s.CUST_N, s.SUB_N, s.MONTH_START, s.MONTH_IDX, s.D, d.DAY_IDX, d.HAS_DAILY_USAGE, s.ISO2, c.NAME_PT,
       'Z1', z.ZONE_NAME, NULL, FALSE, FALSE, s.MB, ROUND(s.MB * t.PRICE_NET, 4), 0, ROUND(s.MB * t.PRICE_NET, 4)
FROM s
JOIN W_DAY d ON d.D = s.D
JOIN W_COUNTRY c ON c.ISO2 = s.ISO2
JOIN W_ROAM_ZONE z ON z.ZONE_CODE = 'Z1'
JOIN W_USAGE_TARIFF t ON t.RATE_CODE = 'SOBRETAXA_DADOS_UE' AND s.D BETWEEN t.VALID_FROM AND COALESCE(t.VALID_TO, '9999-12-31')
WHERE s.D <= (SELECT END_DATE FROM W_PARAM);

-- When each rated record reached billing (dq_rules.csv). A roaming day outside the EU comes in
-- the visited operator's daily TAP file, within DQ_ROAMING_ONTIME_LAG_H hours of the day's end
-- (GSMA TD.57); packs and surcharges are SnowTelco's own and are there at once. A bill run,
-- on the account's cycle day (1st, 8th, 15th, 22nd) of the next month, takes what came in by
-- the day before, so the lag alone makes the last day or so of a month miss the bills dated the
-- 1st. Delayed and resent partner files make up the rest of DQ_ROAMING_LATE_PCT, with delays
-- chosen so all late records follow DQ_ROAMING_LATE_*_PCT: the next bill, two bills later,
-- three or four bills later (always within six months of the call), or seven months and more
-- after the usage month, past the prescription. Each window follows the bill calendar; records
-- spread evenly within it (est.). The bill each goes on is decided in 02_world_70 (W_RATED_BILLING).
ALTER TABLE W_RATED_USAGE ADD COLUMN ARRIVAL_TS TIMESTAMP_NTZ, IS_LATE BOOLEAN;
UPDATE W_RATED_USAGE SET ARRIVAL_TS = DATEADD(hour, 12, D::TIMESTAMP_NTZ), IS_LATE = FALSE WHERE KIND <> 'ROAMING';
UPDATE W_RATED_USAGE r
SET ARRIVAL_TS = x.ARRIVAL_TS, IS_LATE = x.ARRIVAL_TS >= x.CUT_OFF
FROM (
  WITH q AS (
    SELECT MAX(IFF(RULE_CODE = 'DQ_ROAMING_LATE_PCT', VALUE, NULL)) / 100 AS T,
           MAX(IFF(RULE_CODE = 'DQ_ROAMING_ONTIME_LAG_H', VALUE, NULL)) AS LAG_H,
           MAX(IFF(RULE_CODE = 'DQ_ROAMING_LATE_1M_PCT', VALUE, NULL)) / 100 AS S1,
           MAX(IFF(RULE_CODE = 'DQ_ROAMING_LATE_2M_PCT', VALUE, NULL)) / 100 AS S2,
           MAX(IFF(RULE_CODE = 'DQ_ROAMING_LATE_3_5M_PCT', VALUE, NULL)) / 100 AS S3
    FROM REF_DQ_RULE
  ), a AS (
    SELECT u.RATED_N, u.MONTH_START,
           DATEADD(day, (cu.BILL_CYCLE - 1) * 7, DATEADD(month, 1, u.MONTH_START))::TIMESTAMP_NTZ AS CUT_OFF,
           DATEADD(minute, ROUND(60 * (24 + q.LAG_H * SYN_U(u.RATED_N, 'tap_lag'))), u.D::TIMESTAMP_NTZ) AS FILE_TS
    FROM W_RATED_USAGE u
    JOIN W_CUSTOMER cu ON cu.CUST_N = u.CUST_N
    CROSS JOIN q
    WHERE u.KIND = 'ROAMING'
  ), n AS (
    -- N: share late from the lag alone; E: share still to delay; C1-C3: delay bands of the delayed
    SELECT a.*, AVG(IFF(a.FILE_TS >= a.CUT_OFF, 1, 0)) OVER () AS N FROM a
  ), b AS (
    SELECT n.*, q.T - n.N AS E,
           GREATEST(0, q.S1 * q.T - n.N) / (q.T - n.N) AS C1,
           (GREATEST(0, q.S1 * q.T - n.N) + q.S2 * q.T) / (q.T - n.N) AS C2,
           (GREATEST(0, q.S1 * q.T - n.N) + (q.S2 + q.S3) * q.T) / (q.T - n.N) AS C3,
           SYN_U(n.RATED_N, 'tap_bucket') AS K, SYN_U(n.RATED_N, 'tap_delay') AS V
    FROM n CROSS JOIN q
  )
  SELECT b.RATED_N, b.CUT_OFF,
         CASE WHEN b.FILE_TS >= b.CUT_OFF OR SYN_U(b.RATED_N, 'tap_late') >= b.E / (1 - b.N) THEN b.FILE_TS
              WHEN b.K < b.C1 THEN DATEADD(minute, ROUND(60 + 1440 * 26 * b.V), b.CUT_OFF)
              WHEN b.K < b.C2 THEN DATEADD(minute, ROUND(1440 * (32 + 23 * b.V)), b.CUT_OFF)
              WHEN b.K < b.C3 THEN DATEADD(minute, ROUND(1440 * (63 + 57 * b.V)), b.CUT_OFF)
              ELSE DATEADD(minute, ROUND(1440 * 90 * b.V), DATEADD(month, 7, b.MONTH_START)::TIMESTAMP_NTZ) END AS ARRIVAL_TS
  FROM b
) x
WHERE x.RATED_N = r.RATED_N;

SELECT IFF(COUNT(*) - COUNT(DISTINCT RATED_N) > 0 OR COUNT_IF(AMOUNT_NET < 0) > 0
             OR (SELECT COUNT(*) FROM (SELECT LINE_N, MONTH_START, SUM(IFF(PASS_USED, 0, AMOUNT_DATA)) AS D
                                       FROM W_RATED_USAGE WHERE KIND = 'ROAMING' GROUP BY 1, 2)
                 WHERE D > (SELECT PRICE_EUR_EXCL_VAT FROM CAT_USAGE_TARIFF WHERE RATE_CODE = 'LIMITE_DADOS_ROAMING') + 0.01) > 0
             OR (SELECT COUNT(*) FROM W_ROAM_DAY WHERE DATA_MB > 0 OR VOICE_OUT_MIN > 0 OR VOICE_IN_MIN > 0 OR SMS > 0) <> COUNT_IF(KIND = 'ROAMING')
             OR (SELECT COUNT(*) FROM W_RATED_USAGE r WHERE r.KIND = 'ROAMING' AND r.HAS_DAILY
                 AND NOT EXISTS (SELECT 1 FROM W_USAGE_DAY u WHERE u.LINE_N = r.LINE_N AND u.D = r.D)) > 0
             -- EU surcharges never above the year's wholesale data cap per GB (1 GB = 1024 MB, as counted)
             OR (SELECT COUNT(*) FROM W_RATED_USAGE r
                 JOIN REF_POLICY_RULE c ON c.RULE_CODE = 'FUP_WHOLESALE_DATA_EUR_GB_' || YEAR(r.D)
                 WHERE r.KIND LIKE 'SOBRETAXA%' AND r.AMOUNT_NET > r.DATA_MB * c.VALUE / 1024 + 0.00005) > 0,
           'CHECK FAILED (rating): repeated or negative rated usage, data charged above the EUR 50 monthly limit, days with usage left unrated, rated days without their daily usage, or EU surcharges above the wholesale cap',
           'rating OK: ' || COUNT_IF(KIND = 'ROAMING') || ' rated days abroad outside roam like at home ('
              || ROUND(100 * COUNT_IF(PASS_USED) / NULLIF(COUNT_IF(KIND = 'ROAMING'), 0), 1) || '% on the day pass, '
              || (SELECT COUNT(*) FROM (SELECT DISTINCT LINE_N, MONTH_START FROM W_RATED_USAGE WHERE DATA_BARRED)) || ' line-months barred at EUR 50), EUR '
              || ROUND(SUM(IFF(KIND = 'ROAMING', AMOUNT_NET, 0)) / 1e6, 2) || 'M net; ' || COUNT_IF(KIND = 'PACOTE') || ' extra packs rated; '
              || COUNT_IF(KIND = 'SOBRETAXA_UE') || ' EU fair-use and ' || COUNT_IF(KIND = 'SOBRETAXA_PERM') || ' permanent-roaming surcharges, EUR '
              || ROUND(SUM(IFF(KIND LIKE 'SOBRETAXA%', AMOUNT_NET, 0)) / 1e6, 2) || 'M net')
FROM W_RATED_USAGE;

SELECT IFF((SELECT COUNT(*) FROM W_ALLOWANCE_MONTH WHERE REMAINING_MB < -0.05 OR COUNTED_MB > GRANT_MB + PACKS * 5120 + 0.05) > 0
             OR (SELECT COUNT(*) FROM W_ALLOWANCE_MONTH a
                 JOIN (SELECT ALLOW_N, SUM(MB) AS MB, MIN_BY(BALANCE_AFTER_MB, -DAY_IDX) AS LAST_BAL FROM W_ALLOWANCE_DEBIT_DAY GROUP BY 1) d ON d.ALLOW_N = a.ALLOW_N
                 WHERE ABS(d.MB - a.COUNTED_MB) > 2.5 OR ABS(d.LAST_BAL - a.REMAINING_MB) > 2.5) > 0
             OR (SELECT COUNT(*) - COUNT(DISTINCT CREDIT_N) FROM W_ALLOWANCE_CREDIT) > 0
             OR (SELECT COUNT(*) FROM W_ALLOWANCE_CREDIT c JOIN W_ALLOWANCE_MONTH a ON a.ALLOW_N = c.ALLOW_N
                 WHERE c.D < a.CYCLE_FROM OR c.D > LEAST(a.CYCLE_TO, (SELECT END_DATE FROM W_PARAM))) > 0,
           'CHECK FAILED (allowances): negative or overspent balances, debits not adding up to the open balance, or credits outside their cycle',
           'allowances OK: ' || COUNT(*) || ' balances in ' || COUNT(DISTINCT MONTH_START) || ' cycles ('
             || COUNT_IF(IS_OPEN) || ' open); ' || ROUND(100 * COUNT_IF(REMAINING_MB = 0) / COUNT(*), 1) || '% ran out, '
             || ROUND(100 * COUNT_IF(PACKS > 0) / COUNT(*), 1) || '% bought packs; credits ' || (SELECT COUNT(*) FROM W_ALLOWANCE_CREDIT)
             || ', open-cycle debits ' || (SELECT COUNT(*) FROM W_ALLOWANCE_DEBIT_DAY))
FROM W_ALLOWANCE_MONTH;
