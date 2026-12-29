-- =============================================================================
-- SnowTelco world model, part 9e: energy. Each radio site draws power for its
-- baseband, transmission and rectifiers, and for each cell: a cell's draw when idle
-- plus a part that grows with its load, and more for cooling in summer (est.). When
-- the mains fail (the power events of 02_world_50) a site runs on its batteries, then
-- on its own or a mobile generator, or goes dark; a generator burns diesel. Grid
-- electricity costs the Eurostat price for Portuguese non-household consumers of
-- SnowTelco's size (nrg_pc_205, band IF, 70-150 GWh a year, excl. VAT).
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

CREATE OR REPLACE TABLE W_ENERGY_RULE AS
SELECT column1::VARCHAR AS RULE_CODE, column2::VARCHAR AS LEVEL, column3::FLOAT AS VALUE, column4::VARCHAR AS DESCRIPTION
FROM VALUES
  ('SITE_BASE_KW', 'Torre', 0.45, 'Baseband, transmission and rectifier losses of a tower site, kW (est.)'),
  ('SITE_BASE_KW', 'Rooftop', 0.40, 'Baseband, transmission and rectifier losses of a rooftop site, kW (est.)'),
  ('CELL_IDLE_KW', '4G', 0.13, 'An LTE cell with no traffic, kW (est.)'),
  ('CELL_LOAD_KW', '4G', 0.25, 'An LTE cell at full load, more than idle, kW (est.)'),
  ('CELL_IDLE_KW', '5G n28', 0.15, 'A 700 MHz NR cell with no traffic, kW (est.)'),
  ('CELL_LOAD_KW', '5G n28', 0.22, 'A 700 MHz NR cell at full load, more than idle, kW (est.)'),
  ('CELL_IDLE_KW', '5G n78', 0.32, 'A 3.5 GHz NR massive-MIMO cell with no traffic, kW (est.)'),
  ('CELL_LOAD_KW', '5G n78', 0.55, 'A 3.5 GHz NR massive-MIMO cell at full load, more than idle, kW (est.)'),
  ('DAY_LOAD_SHARE', NULL, 0.55, 'A cell''s average load over the day as a share of its busiest hour''s (est.)'),
  ('COOLING_WINTER', 'Torre', 1.03, 'Cooling and losses of a tower''s outdoor cabinets in winter, factor (est.)'),
  ('COOLING_SUMMER', 'Torre', 1.20, 'Cooling and losses of a tower''s outdoor cabinets in July and August, factor (est.)'),
  ('COOLING_WINTER', 'Rooftop', 1.10, 'Air conditioning of a rooftop shelter in winter, factor (est.)'),
  ('COOLING_SUMMER', 'Rooftop', 1.40, 'Air conditioning of a rooftop shelter in July and August, factor (est.)'),
  ('GENERATOR_KVA', NULL, 20, 'Size of a site''s own or mobile generator, kVA (est.)'),
  ('DIESEL_L_PER_KWH', NULL, 0.30, 'Diesel a site generator burns per kWh (est.)'),
  ('DIESEL_EUR_L', NULL, 1.35, 'Road diesel for companies, excl. VAT, EUR a litre (est.)'),
  ('TARIFF_EUR_KWH', '2024-S2', 0.1140, 'Electricity, Portugal, non-household band IF, excl. VAT (Eurostat nrg_pc_205)'),
  ('TARIFF_EUR_KWH', '2025-S1', 0.1011, 'Electricity, Portugal, non-household band IF, excl. VAT (Eurostat nrg_pc_205)'),
  ('TARIFF_EUR_KWH', '2025-S2', 0.0950, 'Electricity, Portugal, non-household band IF, excl. VAT (Eurostat nrg_pc_205)'),
  ('TARIFF_EUR_KWH', '2026-S1', 0.0789, 'Electricity, Portugal, non-household band IF, excl. VAT (Eurostat nrg_pc_205)'),
  ('TARIFF_EUR_KWH', '2026-S2', 0.0789, 'Not published by the end of the data: 2026-S1 carried forward');

-- How much more a site draws for cooling, from winter (December to February) to July and August.
CREATE OR REPLACE TABLE W_ENERGY_SEASON AS
SELECT column1 AS MONTH_NO, column2::FLOAT AS SUMMER_SHARE
FROM VALUES (1, 0), (2, 0), (3, 0.2), (4, 0.4), (5, 0.6), (6, 0.8), (7, 1), (8, 1), (9, 0.8), (10, 0.4), (11, 0.2), (12, 0);

-- Each mains failure of a site (02_world_50's power alarms): the batteries carry it until its own
-- generator starts (a minute later; also in the blackout, which raised no generator alarm), a
-- mobile generator is hooked up or the batteries run out; a site with neither goes dark until the
-- mains come back.
CREATE OR REPLACE TABLE W_SITE_POWER_EVENT AS
WITH m AS (
  SELECT a.ALARM_N, a.SITE_N, a.ORIGIN, a.EVENT_KEY, a.RAISED AS MAINS_LOST, a.CLEARED AS MAINS_BACK
  FROM W_ALARM a WHERE a.SPECIFIC_PROBLEM LIKE 'Falha de alimentação da rede elétrica%'
), g AS (
  SELECT SITE_N, EVENT_KEY, MIN(RAISED) AS GEN_FROM, MAX(CLEARED) AS GEN_TO, MIN(SPECIFIC_PROBLEM) AS KIND
  FROM W_ALARM WHERE SPECIFIC_PROBLEM IN ('Gerador do site em funcionamento', 'Gerador móvel ligado ao site') GROUP BY 1, 2
), d AS (
  SELECT SITE_N, EVENT_KEY, MIN(RAISED) AS DARK_FROM, MAX(CLEARED) AS DARK_TO
  FROM W_ALARM WHERE SPECIFIC_PROBLEM = 'Site fora de serviço: baterias esgotadas' GROUP BY 1, 2
)
SELECT m.ALARM_N AS POWER_EVENT_N, m.SITE_N, m.ORIGIN, m.EVENT_KEY, m.MAINS_LOST, m.MAINS_BACK,
       COALESCE(g.GEN_FROM, IFF(s.HAS_GENERATOR, DATEADD(minute, 1, m.MAINS_LOST), NULL)) AS GEN_FROM,
       IFF(g.GEN_FROM IS NOT NULL OR s.HAS_GENERATOR, m.MAINS_BACK, NULL) AS GEN_TO,
       CASE WHEN s.HAS_GENERATOR THEN 'PROPRIO' WHEN g.GEN_FROM IS NOT NULL THEN 'MOVEL' END::VARCHAR AS GENERATOR,
       d.DARK_FROM, d.DARK_TO,
       -- on batteries until a generator starts, they run out or the mains come back
       ROUND(DATEDIFF(minute, m.MAINS_LOST, LEAST(COALESCE(GEN_FROM, m.MAINS_BACK), COALESCE(d.DARK_FROM, m.MAINS_BACK), m.MAINS_BACK)) / 60, 2) AS BATTERY_H
FROM m
JOIN W_SITE s ON s.SITE_N = m.SITE_N
LEFT JOIN g ON g.SITE_N = m.SITE_N AND g.EVENT_KEY IS NOT DISTINCT FROM m.EVENT_KEY
LEFT JOIN d ON d.SITE_N = m.SITE_N AND d.EVENT_KEY IS NOT DISTINCT FROM m.EVENT_KEY;

-- Each site's energy each day: the cells' draw (idle plus their part of full load at the day's
-- average load) and the site's own, while they were up, times the month's cooling factor. What a
-- generator supplied comes off the grid's share and burns diesel; the batteries are recharged from
-- the grid, so they count as grid energy.
CREATE OR REPLACE TABLE W_SITE_ENERGY_DAY AS
WITH r AS (
  SELECT MAX(IFF(RULE_CODE = 'DAY_LOAD_SHARE', VALUE, NULL)) AS DAY_LOAD, MAX(IFF(RULE_CODE = 'DIESEL_L_PER_KWH', VALUE, NULL)) AS L_KWH
  FROM W_ENERGY_RULE
), c AS (
  -- sums through exact decimals, so a rebuild gives the same last digits (the base layer's header)
  SELECT k.SITE_N, k.D, SUM((k.TRAFFIC_GB)::NUMBER(38,12))::FLOAT AS TRAFFIC_GB,
         (SUM((k.AVAILABILITY_PCT)::NUMBER(38,12)) / COUNT(k.AVAILABILITY_PCT))::FLOAT / 100 AS UP_SHARE,
         SUM((ri.VALUE + rl.VALUE * LEAST(1, r.DAY_LOAD * k.PRB_PCT / 100))::NUMBER(38,12))::FLOAT AS CELLS_KW
  FROM W_CELL_KPI_DAY k
  CROSS JOIN r
  JOIN W_ENERGY_RULE ri ON ri.RULE_CODE = 'CELL_IDLE_KW' AND ri.LEVEL = IFF(k.TECHNOLOGY = '5G', '5G ' || k.BAND, k.TECHNOLOGY)
  JOIN W_ENERGY_RULE rl ON rl.RULE_CODE = 'CELL_LOAD_KW' AND rl.LEVEL = ri.LEVEL
  GROUP BY 1, 2
), s AS (
  SELECT c.*, (b.VALUE + c.CELLS_KW) * (cw.VALUE + (cs.VALUE - cw.VALUE) * se.SUMMER_SHARE) AS UP_KW
  FROM c
  JOIN W_SITE si ON si.SITE_N = c.SITE_N
  JOIN W_ENERGY_SEASON se ON se.MONTH_NO = MONTH(c.D)
  JOIN W_ENERGY_RULE b ON b.RULE_CODE = 'SITE_BASE_KW' AND b.LEVEL = si.SITE_KIND
  JOIN W_ENERGY_RULE cw ON cw.RULE_CODE = 'COOLING_WINTER' AND cw.LEVEL = si.SITE_KIND
  JOIN W_ENERGY_RULE cs ON cs.RULE_CODE = 'COOLING_SUMMER' AND cs.LEVEL = si.SITE_KIND
), g AS (
  -- hours on a generator each day
  SELECT e.SITE_N, dd.D,
         SUM(DATEDIFF(minute, GREATEST(e.GEN_FROM, dd.D::TIMESTAMP_NTZ), LEAST(e.GEN_TO, DATEADD(day, 1, dd.D)::TIMESTAMP_NTZ))) / 60 AS GEN_H
  FROM W_SITE_POWER_EVENT e
  JOIN W_DAY dd ON dd.D BETWEEN e.GEN_FROM::DATE AND e.GEN_TO::DATE
  WHERE e.GEN_FROM < e.GEN_TO
  GROUP BY 1, 2
)
SELECT s.SITE_N, s.D, ROUND(s.TRAFFIC_GB, 3) AS TRAFFIC_GB, ROUND(s.UP_KW, 3) AS UP_KW, ROUND(s.UP_SHARE, 5) AS UP_SHARE,
       ROUND(24 * s.UP_KW * s.UP_SHARE, 2) AS KWH,
       ROUND(LEAST(24 * s.UP_KW * s.UP_SHARE, COALESCE(g.GEN_H, 0) * s.UP_KW), 2) AS KWH_GENERATOR,
       KWH - KWH_GENERATOR AS KWH_GRID,
       ROUND(KWH_GENERATOR * r.L_KWH, 1) AS DIESEL_L,
       ROUND(KWH / NULLIF(s.TRAFFIC_GB, 0), 4) AS KWH_PER_GB
FROM s
CROSS JOIN r
LEFT JOIN g ON g.SITE_N = s.SITE_N AND g.D = s.D;

-- Each site's power: its grid connection (E-REDES on the mainland, EDA in the Azores, EEM in
-- Madeira) in low voltage at the standard step above its design peak (all cells at full load in
-- summer; special low voltage, BTE, above 41.4 kVA, power factor 0.9, est.), its batteries (the
-- hours they last at the average draw) and a generator at 8% of sites (02_world_50).
CREATE OR REPLACE TABLE W_SITE_POWER AS
WITH pk AS (
  SELECT c.SITE_N, SUM((ri.VALUE + rl.VALUE)::NUMBER(38,12))::FLOAT AS CELLS_FULL_KW
  FROM W_CELL c
  JOIN W_ENERGY_RULE ri ON ri.RULE_CODE = 'CELL_IDLE_KW' AND ri.LEVEL = IFF(c.TECHNOLOGY = '5G', '5G ' || c.BAND, c.TECHNOLOGY)
  JOIN W_ENERGY_RULE rl ON rl.RULE_CODE = 'CELL_LOAD_KW' AND rl.LEVEL = ri.LEVEL
  GROUP BY 1
), dk AS (SELECT SITE_N, (SUM((UP_KW)::NUMBER(38,12)) / COUNT(UP_KW))::FLOAT AS AVG_KW FROM W_SITE_ENERGY_DAY GROUP BY 1)
SELECT s.SITE_N, s.SITE_CODE,
       CASE s.REGION_TYPE WHEN 'azores' THEN 'EDA - Electricidade dos Açores' WHEN 'madeira' THEN 'EEM - Empresa de Electricidade da Madeira'
            ELSE 'E-REDES' END::VARCHAR AS GRID_OPERATOR,
       ROUND((b.VALUE + pk.CELLS_FULL_KW) * cs.VALUE, 2) AS PEAK_KW,
       CASE WHEN PEAK_KW / 0.9 > 41.4 THEN 'BTE' ELSE 'BTN' END::VARCHAR AS VOLTAGE_LEVEL,
       CASE WHEN PEAK_KW / 0.9 <= 6.9 THEN 6.9 WHEN PEAK_KW / 0.9 <= 10.35 THEN 10.35 WHEN PEAK_KW / 0.9 <= 13.8 THEN 13.8
            WHEN PEAK_KW / 0.9 <= 17.25 THEN 17.25 WHEN PEAK_KW / 0.9 <= 20.7 THEN 20.7 WHEN PEAK_KW / 0.9 <= 27.6 THEN 27.6
            WHEN PEAK_KW / 0.9 <= 34.5 THEN 34.5 WHEN PEAK_KW / 0.9 <= 41.4 THEN 41.4 ELSE CEIL(PEAK_KW / 0.9 / 5) * 5 END AS CONTRACTED_KVA,
       s.BATTERY_HOURS, ROUND(s.BATTERY_HOURS * dk.AVG_KW, 1) AS BATTERY_KWH,
       s.HAS_GENERATOR, IFF(s.HAS_GENERATOR, (SELECT VALUE FROM W_ENERGY_RULE WHERE RULE_CODE = 'GENERATOR_KVA'), NULL) AS GENERATOR_KVA,
       s.IN_SERVICE_DATE
FROM W_SITE s
JOIN pk ON pk.SITE_N = s.SITE_N
JOIN dk ON dk.SITE_N = s.SITE_N
JOIN W_ENERGY_RULE b ON b.RULE_CODE = 'SITE_BASE_KW' AND b.LEVEL = s.SITE_KIND
JOIN W_ENERGY_RULE cs ON cs.RULE_CODE = 'COOLING_SUMMER' AND cs.LEVEL = s.SITE_KIND;

-- Each site's energy and its cost each month: grid electricity at the half-year's price, and the
-- diesel the generators burnt.
CREATE OR REPLACE TABLE W_SITE_ENERGY_MONTH AS
SELECT e.SITE_N, DATE_TRUNC(month, e.D) AS MONTH_START, COUNT(*) AS DAYS,
       ROUND(SUM((e.KWH)::NUMBER(38,12)), 1)::FLOAT AS KWH, ROUND(SUM((e.KWH_GRID)::NUMBER(38,12)), 1)::FLOAT AS KWH_GRID,
       ROUND(SUM((e.KWH_GENERATOR)::NUMBER(38,12)), 1)::FLOAT AS KWH_GENERATOR,
       ROUND(SUM((e.DIESEL_L)::NUMBER(38,12)), 1)::FLOAT AS DIESEL_L, ROUND(SUM((e.TRAFFIC_GB)::NUMBER(38,12)), 2)::FLOAT AS TRAFFIC_GB,
       ANY_VALUE(t.VALUE) AS TARIFF_EUR_KWH, ROUND(SUM((e.KWH_GRID)::NUMBER(38,12)) * ANY_VALUE(t.VALUE), 2) AS GRID_EUR,
       ROUND(SUM((e.DIESEL_L)::NUMBER(38,12)) * ANY_VALUE(dz.VALUE), 2) AS DIESEL_EUR
FROM W_SITE_ENERGY_DAY e
JOIN W_ENERGY_RULE t ON t.RULE_CODE = 'TARIFF_EUR_KWH' AND t.LEVEL = YEAR(e.D) || '-S' || IFF(MONTH(e.D) <= 6, '1', '2')
JOIN W_ENERGY_RULE dz ON dz.RULE_CODE = 'DIESEL_EUR_L'
GROUP BY 1, 2;

-- Every site-day the radio KPIs cover has its energy, a priced month and a power entry; generators
-- ran only through mains failures, and the blackout burnt diesel at the sites that have one.
SELECT CASE
         WHEN (SELECT COUNT(DISTINCT SITE_N, D) FROM W_CELL_KPI_DAY) <> COUNT(*) THEN 'CHECK FAILED (energy): site-days without energy'
         WHEN (SELECT COUNT(*) FROM W_SITE_ENERGY_MONTH WHERE TARIFF_EUR_KWH IS NULL) > 0
              OR (SELECT COUNT(*) FROM W_SITE) <> (SELECT COUNT(*) FROM W_SITE_POWER) THEN 'CHECK FAILED (energy): a month without a price or a site without power'
         WHEN (SELECT COUNT(*) FROM W_SITE_ENERGY_DAY x
               WHERE x.KWH_GENERATOR > 0
                 AND NOT EXISTS (SELECT 1 FROM W_SITE_POWER_EVENT p WHERE p.SITE_N = x.SITE_N AND x.D BETWEEN p.MAINS_LOST::DATE AND p.MAINS_BACK::DATE)) > 0
              OR COUNT_IF(KWH_GRID < 0) > 0 THEN 'CHECK FAILED (energy): generators running with the mains on, or negative grid energy'
         WHEN SUM(IFF(D = '2025-04-28', DIESEL_L, 0)) <= 0 THEN 'CHECK FAILED (energy): no diesel burnt in the blackout'
         ELSE 'energy OK: ' || ROUND(SUM(IFF(YEAR(D) = 2025, KWH, 0)) / 1e6, 1) || ' GWh in 2025 ('
              || ROUND(SUM(IFF(YEAR(D) = 2025, KWH, 0)) / NULLIF(SUM(IFF(YEAR(D) = 2025, TRAFFIC_GB, 0)), 0), 3) || ' kWh/GB), '
              || ROUND(SUM(IFF(YEAR(D) = 2026, KWH, 0)) / NULLIF(SUM(IFF(YEAR(D) = 2026, TRAFFIC_GB, 0)), 0), 3) || ' kWh/GB in 2026; diesel '
              || ROUND(SUM(DIESEL_L)) || ' l (' || ROUND(SUM(IFF(D = '2025-04-28', DIESEL_L, 0))) || ' l in the blackout); grid cost 2025 EUR '
              || (SELECT ROUND(SUM(GRID_EUR) / 1e6, 2) FROM W_SITE_ENERGY_MONTH WHERE YEAR(MONTH_START) = 2025) || 'M'
       END
FROM W_SITE_ENERGY_DAY e;
