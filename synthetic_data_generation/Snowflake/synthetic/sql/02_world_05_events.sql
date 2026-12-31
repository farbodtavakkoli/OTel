-- =============================================================================
-- SnowTelco world model, part 0b: real Portuguese events on their real dates
-- (reference/events.csv and event_impacts.csv, loaded as REF_EVENT and
-- REF_EVENT_IMPACT). Storms and wildfires knock out power, transmission and fixed
-- access where they hit; later layers turn that into alarms, outages, usage dips,
-- complaints, repairs and credits. Model parameters are derived from the published
-- impact figures where those exist, as noted at each one; the rest are estimates.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Municipalities each event touched: the listed municipality codes, else every
-- municipality of the listed districts.
CREATE OR REPLACE TABLE W_EVENT_MUNI AS
WITH d AS (
  SELECT e.EVENT_KEY, TRIM(f.VALUE::VARCHAR) AS DISTRICT
  FROM REF_EVENT e, TABLE(FLATTEN(SPLIT(e.DISTRICTS, '|'))) f
  WHERE e.DICOFRE IS NULL AND e.DISTRICTS IS NOT NULL
), m AS (
  SELECT e.EVENT_KEY, LPAD(TRIM(f.VALUE::VARCHAR), 4, '0') AS DICOFRE
  FROM REF_EVENT e, TABLE(FLATTEN(SPLIT(e.DICOFRE, '|'))) f
  WHERE e.DICOFRE IS NOT NULL
)
SELECT d.EVENT_KEY, w.DICOFRE, w.DISTRICT FROM d JOIN W_MUNI w ON w.DISTRICT = d.DISTRICT
UNION
SELECT m.EVENT_KEY, w.DICOFRE, w.DISTRICT FROM m JOIN W_MUNI w ON w.DICOFRE = m.DICOFRE;

-- -----------------------------------------------------------------------------
-- Weather damage model, one row per storm or wildfire that hurt the networks.
--   HIT_FROM / HIT_HOURS: when mains and links fail (IPMA warnings, E-REDES timelines).
--   MAINS_MED_H / MAINS_SIGMA: lognormal time to get mains power back at a site, fitted to
--     the E-REDES restoration curves (e.g. Kirk: 400k customers at 08:30, 205k at 11:00;
--     Martinho: 185k at 01:00, 82k at 07:30, 2k a day later; Kristin: 1.0M at 06:00, 686k
--     at 10:00 and parts of Leiria still dark a week later).
--   GENSET_P / GENSET_MED_H: sites still dark after their batteries that get a portable
--     generator, and how long after the mains loss it arrives (est.).
--   LINK_FACTOR, TOWER_FACTOR: transmission cuts and structural damage, as a share of
--     the sites that lost mains (est.); Kristin destroyed towers and aerial fibre and
--     ANACOM says mobile networks were only fully back in early April 2026.
--   FIXED_FACTOR: fixed accesses with plant damage, as a share of the area's mains-loss
--     rate: 0.15 for ordinary wind storms and 0.3-0.6 for floods (est.; no telecom figures
--     were published for them); fires burn mostly rural plant, 0.35 (est.). Kristin: ANACOM
--     counted >300k customers affected at all operators on 28 Jan
--     (~0.43 of the power-loss rate across the districts hit), 20k fixed accesses still
--     down on 24 Apr and 1.6k on 21 Jul, 53k without service a month on (Renascença); a
--     79/21 mix of quick repairs (median 2.5 days) and rebuilt plant (median 70 days)
--     reproduces all three (21% / 6.8% / 0.46% still down).
--   UNLIMITED_DATA_DAYS: free unlimited mobile data in the hardest-hit districts (MEO, NOS
--     and Vodafone offered 30 days after Kristin, ECO 5 Feb 2026). Service down for more
--     than 24 h is credited on the next bill by law, whatever the cause (02_world_70).
-- Wildfires burn power lines and the aerial fibre feeding sites and homes: Sernancelhe
-- had no internet and no MEO mobile from 14 Aug 2025 to at least 19 Aug (Lusa).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_WEATHER_EVENT AS
SELECT v.column1::VARCHAR AS EVENT_KEY, v.column2::TIMESTAMP_NTZ AS HIT_FROM, v.column3 AS HIT_HOURS,
       v.column4 AS MAINS_MED_H, v.column5 AS MAINS_SIGMA, v.column6 AS GENSET_P, v.column7 AS GENSET_MED_H,
       v.column8 AS LINK_FACTOR, v.column9 AS LINK_MED_H, v.column10 AS TOWER_FACTOR, v.column11 AS TOWER_MED_D, v.column12 AS TOWER_MAX_D,
       v.column13 AS FIXED_FACTOR, v.column14 AS FIXED_FAST_MED_D, v.column15 AS FIXED_SLOW_SHARE, v.column16 AS FIXED_SLOW_MED_D,
       v.column17 AS FIXED_SLOW_SIGMA, v.column18 AS UNLIMITED_DATA_DAYS,
       e.CATEGORY, e.NAME, e.START_DATE, COALESCE(e.END_DATE, DATEADD(day, 4, e.START_DATE)) AS END_DATE,
       DENSE_RANK() OVER (ORDER BY v.column2, v.column1) AS EVENT_IDX
FROM VALUES
  -- key, hit from, hit h, mains med h, sigma, genset p, genset med h, link f, link med h, tower f, tower med d, tower max d,
  -- fixed f, fixed fast med d, slow share, slow med d, slow sigma, unlimited data days
  ('STORM_KIRK_2024',        '2024-10-09 05:00', 4,   4.5, 1.1, 0.30, 10, 0.10, 8,  0,    0,  0, 0.15, 1.0, 0.05, 7,  0.5, 0),
  ('STORM_MARTINHO_2025',    '2025-03-19 22:00', 6,   5.5, 0.9, 0.30, 10, 0.10, 8,  0,    0,  0, 0.15, 1.0, 0.05, 7,  0.5, 0),
  ('STORM_CLAUDIA_2025',     '2025-11-13 02:00', 10,  4.0, 0.7, 0.20, 10, 0.10, 8,  0,    0,  0,  0.60, 1.0, 0.05, 6,  0.5, 0),
  ('TORNADO_ALBUFEIRA_2025', '2025-11-15 10:00', 0.5, 6.0, 0.8, 0.30, 8,  1.00, 12, 0.50, 6,  15, 0.40, 1.5, 0.10, 10, 0.5, 0),
  ('STORM_FRANCIS_2026',     '2025-12-31 20:00', 12,  4.0, 0.8, 0.30, 10, 0.10, 8,  0,    0,  0, 0.15, 1.0, 0.05, 6,  0.5, 0),
  ('STORM_INGRID_2026',      '2026-01-22 15:00', 27,  8.0, 0.8, 0.30, 12, 0.10, 10, 0,    0,  0, 0.15, 1.0, 0.05, 6,  0.5, 0),
  ('STORM_KRISTIN_2026',     '2026-01-28 03:00', 4,   30,  1.4, 0.50, 16, 0.20, 30, 0.04, 25, 68, 0.43, 2.5, 0.21, 70, 0.45, 30),
  ('STORM_LEONARDO_2026',    '2026-02-03 18:00', 36,  10,  1.0, 0.30, 12, 0.10, 12, 0,    0,  0, 0.30, 1.5, 0.08, 10, 0.5, 0),
  ('STORM_MARTA_2026',       '2026-02-07 08:00', 14,  8.0, 1.0, 0.40, 12, 0.15, 12, 0,    0,  0, 0.25, 1.5, 0.08, 10, 0.5, 0),
  ('STORM_CHARLES_2026',     '2026-11-10 20:00', 22,  4.0, 0.8, 0.30, 10, 0.10, 8,  0,    0,  0,  1.00, 1.0, 0.05, 6,  0.5, 0),
  -- Wildfires: the fire front reaches sites over the days it burns; fibre and poles burn.
  ('FIRE_JUL_2025_PONTE_DA_BARCA', '2025-07-26 14:00', 120, 30, 0.8, 0.20, 12, 0.60, 72, 0.05, 20, 45, 0.35, 4.0, 0.30, 12, 0.5, 0),
  ('FIRE_AUG_2025_VILA_REAL',      '2025-08-02 14:00', 72,  30, 0.8, 0.20, 12, 0.60, 72, 0.05, 20, 45, 0.35, 4.0, 0.30, 12, 0.5, 0),
  ('FIRE_AUG_2025_TRANCOSO_SATAO', '2025-08-09 17:00', 192, 30, 0.8, 0.20, 12, 0.60, 72, 0.05, 20, 45, 0.35, 4.0, 0.30, 12, 0.5, 0),
  ('FIRE_AUG_2025_ARGANIL',        '2025-08-13 06:00', 192, 30, 0.8, 0.20, 12, 0.60, 72, 0.05, 20, 45, 0.35, 4.0, 0.30, 12, 0.5, 0),
  ('FIRE_AUG_2025_SABUGAL',        '2025-08-15 14:00', 72,  30, 0.8, 0.20, 12, 0.60, 72, 0.05, 20, 45, 0.35, 4.0, 0.30, 12, 0.5, 0),
  ('FIRE_AUG_2025_FREIXO',         '2025-08-15 14:00', 72,  30, 0.8, 0.20, 12, 0.60, 72, 0.05, 20, 45, 0.35, 4.0, 0.30, 12, 0.5, 0),
  ('FIRE_AUG_2025_GUARDA',         '2025-08-15 14:00', 48,  30, 0.8, 0.20, 12, 0.60, 72, 0.05, 20, 45, 0.35, 4.0, 0.30, 12, 0.5, 0),
  ('FIRE_AUG_2025_MIRANDELA',      '2025-08-17 14:00', 48,  30, 0.8, 0.20, 12, 0.60, 72, 0.05, 20, 45, 0.35, 4.0, 0.30, 12, 0.5, 0),
  ('FIRE_JUL_2026_VOUZELA',        '2026-07-02 03:00', 80,  30, 0.8, 0.20, 12, 0.60, 72, 0.05, 20, 45, 0.35, 4.0, 0.30, 12, 0.5, 0),
  ('FIRE_JUL_2026_VALPACOS',       '2026-07-28 15:00', 86,  30, 0.8, 0.20, 12, 0.60, 72, 0.05, 20, 45, 0.35, 4.0, 0.30, 12, 0.5, 0)
  v
JOIN REF_EVENT e ON e.EVENT_KEY = v.column1;

-- Share of radio sites losing mains power, per event and municipality. Storms: E-REDES'
-- peak customers without power over the ~0.65 low-voltage customers per resident (est.)
-- of the districts it named, weighted towards the worst ones. Kristin: Leiria ~half of
-- all customers (E-REDES), the other landfall districts ~45%, the districts where ANACOM
-- saw telecom instability 20% / 5%: ~1.0M customers in total. Kirk: 400k, mostly
-- Viana do Castelo, Braga, Porto, Aveiro. Martinho: 185k, worst Leiria, Coimbra, Viana.
-- Wildfires: the share of a burned municipality's sites the fire front reached, by the
-- burned area (ICNF) over the municipalities it spread to (est.).
CREATE OR REPLACE TABLE W_WEATHER_AREA AS
WITH a AS (
  SELECT column1::VARCHAR AS EVENT_KEY, column2::VARCHAR AS AREA, column3 AS P_MAINS FROM VALUES
    ('STORM_KIRK_2024', 'Viana do Castelo|Braga|Porto|Aveiro', 0.16), ('STORM_KIRK_2024', 'Viseu|Vila Real', 0.06),
    ('STORM_MARTINHO_2025', 'Leiria|Coimbra|Viana do Castelo', 0.14), ('STORM_MARTINHO_2025', 'Lisboa|Setúbal|Santarém', 0.037),
    ('STORM_CLAUDIA_2025', 'Setúbal|Santarém|Faro', 0.012), ('STORM_CLAUDIA_2025', 'Lisboa|Porto', 0.0025),
    ('TORNADO_ALBUFEIRA_2025', '0801', 0.05),
    ('STORM_FRANCIS_2026', 'Região Autónoma da Madeira', 0.03),
    ('STORM_INGRID_2026', 'Braga|Porto|Viana do Castelo|Vila Real|Viseu|Aveiro|Coimbra|Lisboa', 0.0045),
    ('STORM_KRISTIN_2026', 'Leiria', 0.50), ('STORM_KRISTIN_2026', 'Coimbra|Santarém|Castelo Branco|Portalegre', 0.45),
    ('STORM_KRISTIN_2026', 'Lisboa|Setúbal|Viseu', 0.20), ('STORM_KRISTIN_2026', 'Porto|Faro', 0.05),
    ('STORM_LEONARDO_2026', 'Évora|Setúbal|Beja|Lisboa|Leiria|Santarém', 0.03),
    -- Marta: 124k of the 167k peak in the Kristin zone, ~56k of them already dark before.
    ('STORM_MARTA_2026', 'Leiria|Santarém|Castelo Branco|Coimbra', 0.07),
    ('STORM_MARTA_2026', 'Viana do Castelo|Braga|Porto|Aveiro|Lisboa|Setúbal|Beja|Faro', 0.009),
    ('STORM_CHARLES_2026', 'Lisboa|Setúbal|Faro|Santarém|Leiria|Castelo Branco|Beja|Portalegre', 0.0013),
    ('STORM_CHARLES_2026', 'Região Autónoma da Madeira', 0.01),
    ('FIRE_JUL_2025_PONTE_DA_BARCA', '1606', 0.20),
    ('FIRE_AUG_2025_VILA_REAL', '1714', 0.12),
    ('FIRE_AUG_2025_TRANCOSO_SATAO', '0913|1817|1818|1807|1812|1815|0901|0905|0909|0903|0914', 0.25),
    ('FIRE_AUG_2025_ARGANIL', '0601|0612|0611|0912|0502|0504|0503', 0.30),
    ('FIRE_AUG_2025_SABUGAL', '0911', 0.35),
    ('FIRE_AUG_2025_FREIXO', '0404', 0.30),
    ('FIRE_AUG_2025_GUARDA', '0907', 0.15),
    ('FIRE_AUG_2025_MIRANDELA', '0407', 0.12),
    -- 2026 was ~70% milder; Vouzela 12.8k ha over 4 municipalities, Valpaços 11.6k ha over 3.
    ('FIRE_JUL_2026_VOUZELA', '1824|1810|1821|0101', 0.15),
    ('FIRE_JUL_2026_VALPACOS', '1712|0407|0412', 0.10)
), f AS (
  SELECT a.EVENT_KEY, TRIM(x.VALUE::VARCHAR) AS AREA, a.P_MAINS FROM a, TABLE(FLATTEN(SPLIT(a.AREA, '|'))) x
)
SELECT f.EVENT_KEY, m.DICOFRE, m.DISTRICT, m.URBANITY, MAX(f.P_MAINS) AS P_MAINS
FROM f JOIN W_MUNI m ON m.DISTRICT = f.AREA OR m.DICOFRE = f.AREA
JOIN W_WEATHER_EVENT w ON w.EVENT_KEY = f.EVENT_KEY
GROUP BY 1, 2, 3, 4;

-- Short Portuguese names for invoices, notices and NOC alarm texts.
CREATE OR REPLACE TABLE W_EVENT_LABEL AS
SELECT column1::VARCHAR AS EVENT_KEY, column2::VARCHAR AS LABEL FROM VALUES
  ('BLACKOUT_2025_04_28', 'apagão ibérico de 28/04/2025'),
  ('STORM_KIRK_2024', 'tempestade Kirk'), ('STORM_MARTINHO_2025', 'depressão Martinho'),
  ('STORM_CLAUDIA_2025', 'depressão Cláudia'), ('TORNADO_ALBUFEIRA_2025', 'tornado de Albufeira'),
  ('STORM_FRANCIS_2026', 'depressão Francis'), ('STORM_INGRID_2026', 'depressão Ingrid'),
  ('STORM_KRISTIN_2026', 'tempestade Kristin'), ('STORM_LEONARDO_2026', 'depressão Leonardo'),
  ('STORM_MARTA_2026', 'depressão Marta'), ('STORM_CHARLES_2026', 'depressão Charles'),
  ('FIRE_JUL_2025_PONTE_DA_BARCA', 'incêndio de Ponte da Barca'), ('FIRE_AUG_2025_VILA_REAL', 'incêndio de Vila Real'),
  ('FIRE_AUG_2025_TRANCOSO_SATAO', 'incêndios de Trancoso e Sátão'), ('FIRE_AUG_2025_ARGANIL', 'incêndio de Arganil'),
  ('FIRE_AUG_2025_SABUGAL', 'incêndios do Sabugal'), ('FIRE_AUG_2025_FREIXO', 'incêndio de Freixo de Espada à Cinta'),
  ('FIRE_AUG_2025_GUARDA', 'incêndio da Guarda'), ('FIRE_AUG_2025_MIRANDELA', 'incêndio de Mirandela'),
  ('FIRE_JUL_2026_VOUZELA', 'incêndio de Vouzela'), ('FIRE_JUL_2026_VALPACOS', 'incêndio de Valpaços');

-- -----------------------------------------------------------------------------
-- Crowds (events.csv CROWD rows, venue coordinates approximate): people on site per day
-- (day weights: opening nights, the night before a holiday, Web Summit 2026's day lost to
-- storm Charles), data and voice per person-day, and how many radio sites around the
-- venue carry them. Operator figures: NOS carried 20 TB over the three days of NOS Alive
-- 2025 (~160k admissions, ~30% NOS share -> ~400 MB per person-day); MEO carried 7.7 TB and
-- 78k calls at Mares Vivas 2025 (120k admissions, ~40% share -> ~160 MB, ~1.6 calls). People
-- without a published count are estimates (est. column = TRUE).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_CROWD_DAY AS
WITH m AS (
  SELECT column1::VARCHAR AS EVENT_KEY, column2 AS PEOPLE, column3::BOOLEAN AS PEOPLE_EST, column4 AS MB_PP, column5 AS MIN_PP,
         column6 AS N_SITES, column7::VARCHAR AS DAY_WEIGHTS
  FROM VALUES
    -- key, people at the peak day, people est., MB per person-day, voice min, sites, weight per day from START_DATE
    ('CROWD_WEBSUMMIT_2024', 50000, TRUE, 250, 2, 6, '0.6,1,1,0.8'),      -- ~70% of 71.5k attendees each day
    ('CROWD_WEBSUMMIT_2025', 50000, TRUE, 250, 2, 6, '0.6,1,1,0.8'),
    ('CROWD_WEBSUMMIT_2026', 50000, TRUE, 250, 2, 6, '0.6,1,0.3,1.3'),    -- 11 Nov suspended (storm Charles)
    ('CROWD_FATIMA_OCT_2024', 180000, FALSE, 150, 4, 6, '1,0.8'),
    ('CROWD_FATIMA_MAY_2025', 470000, FALSE, 150, 4, 8, '1,0.8'),
    ('CROWD_FATIMA_OCT_2025', 137000, TRUE, 150, 4, 6, '1,0.8'),          -- 110k on the 13th (Sanctuary)
    ('CROWD_FATIMA_MAY_2026', 250000, FALSE, 150, 4, 7, '1,0.8'),
    ('CROWD_FATIMA_OCT_2026', 130000, FALSE, 150, 4, 6, '1,0.77'),        -- 130k on the 12th, 100k on the 13th
    ('CROWD_NOSALIVE_2025', 53000, TRUE, 400, 2, 4, '1,1,1'),
    ('CROWD_NOSALIVE_2026', 53300, FALSE, 450, 2, 4, '1,1,1'),            -- 160k over 3 days
    ('CROWD_ROCKINRIO_2026', 82500, FALSE, 350, 2, 6, '1,1,0,0,0,0,0,1,1'), -- show days 20, 21, 27, 28 Jun
    ('CROWD_MARESVIVAS_2025', 40000, FALSE, 160, 3, 4, '1,1,1'),
    ('CROWD_SANTOANTONIO_2025', 400000, TRUE, 150, 3, 12, '1,0.4'),
    ('CROWD_SANTOANTONIO_2026', 400000, TRUE, 150, 3, 12, '1,0.4'),
    ('CROWD_SAOJOAO_2025', 500000, TRUE, 150, 3, 12, '1,0.4'),
    ('CROWD_SAOJOAO_2026', 500000, TRUE, 150, 3, 12, '1.2,0.4'),          -- World Cup screening, then the night
    ('CROWD_NYE_LISBOA_2024_25', 130000, FALSE, 120, 6, 4, '1,0.4'),
    ('CROWD_NYE_LISBOA_2025_26', 130000, TRUE, 120, 6, 4, '1,0.4'),
    ('CROWD_NYE_FUNCHAL_2024_25', 87000, TRUE, 120, 6, 5, '1,0.3'),       -- land crowd est. + ~27k on cruise ships
    ('CROWD_NYE_FUNCHAL_2025_26', 87000, TRUE, 120, 6, 5, '1,0.3'),
    ('CROWD_FOOTBALL_SPORTING_2025', 100000, TRUE, 200, 3, 4, '0.6,0.6'), -- Marquês from 21:30, peak 01:20-03:00
    ('CROWD_FOOTBALL_PORTO_2026_TITLE', 50000, FALSE, 200, 3, 3, '1,0.2'),
    ('CROWD_FOOTBALL_PORTO_2026_PARADE', 80000, TRUE, 200, 3, 4, '1,0.2')
)
SELECT e.EVENT_KEY, e.NAME, e.VENUE, e.LATITUDE, e.LONGITUDE, DATEADD(day, w.INDEX, e.START_DATE) AS D,
       ROUND(m.PEOPLE * w.VALUE::FLOAT) AS PEOPLE, m.PEOPLE_EST, m.MB_PP, m.MIN_PP, m.N_SITES
FROM m
JOIN REF_EVENT e ON e.EVENT_KEY = m.EVENT_KEY,
TABLE(FLATTEN(SPLIT(m.DAY_WEIGHTS, ','))) w
WHERE w.VALUE::FLOAT > 0 AND DATEADD(day, w.INDEX, e.START_DATE) <= COALESCE(e.END_DATE, e.START_DATE);

-- -----------------------------------------------------------------------------
-- Summer: Lisbon empties towards the coast and the interior, and emigrants come home on
-- foreign SIMs. NOS measured (2026, Jornal Económico 28 Sep): Lisboa the only district
-- losing users in August (-9%; 40% of those leaving went to the Algarve, ~1/3 to the
-- Setúbal peninsula and Alentejo coast), +80% users in Guarda, +56% Viana do Castelo, +51%
-- Faro and Bragança, +47% Vila Real; international users 67% of the August total in the
-- Azores, 66% Madeira, 61% Viana, 59% Faro, 50% Vila Real. NOS counts its own users, so
-- its district changes are changes in the people present; here they are matched by each
-- district's traffic growth over the national growth per line (scorecard). Per district:
-- OUT_SHARE of the residents' traffic that leaves in August (every district sends people
-- on holiday, Lisbon most: NOS has it as the only district with a net loss), IN_SHARE of
-- what leaves that arrives there (Algarve ~35%, Setúbal peninsula and Alentejo coast ~20%,
-- the rest to the home towns of the north and the interior), and EMIG, extra foreign-SIM
-- visitors (emigrants) on the inbound-roaming index in August. OUT_SHARE and IN_SHARE are
-- fitted to NOS's district changes and EMIG to NOS's August split of foreign users by
-- district (Lisboa 20%, Faro 15.6%, Porto 13.9%, Braga 6.2%, Setúbal and Viana ~5%,
-- Beja 1.1%, Évora 0.9%, Portalegre 0.8%), together with the inbound tourist weights in
-- 02_world_65 (est.).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_SEASON_DISTRICT AS
SELECT column1::VARCHAR AS DISTRICT, column2 AS OUT_SHARE, column3 AS IN_SHARE, column4 AS EMIG
FROM VALUES
  ('Lisboa', 0.20, 0, 0), ('Porto', 0.08, 0, 0.3), ('Braga', 0.05, 0.005, 2.6), ('Aveiro', 0.05, 0.005, 1.0),
  ('Faro', 0, 0.345, 0), ('Setúbal', 0.04, 0.17, 0), ('Beja', 0, 0.045, 0), ('Évora', 0, 0.01, 0),
  ('Leiria', 0.04, 0.03, 1.0), ('Coimbra', 0.05, 0.005, 1.0), ('Viana do Castelo', 0, 0.09, 5.5), ('Guarda', 0, 0.10, 4.5),
  ('Viseu', 0, 0.045, 2.5), ('Bragança', 0, 0.045, 4.0), ('Vila Real', 0, 0.065, 3.0), ('Castelo Branco', 0, 0.03, 2.0),
  ('Santarém', 0.06, 0, 0), ('Portalegre', 0, 0.01, 0),
  ('Região Autónoma dos Açores', 0, 0, 1.6), ('Região Autónoma da Madeira', 0, 0, 0.4);

-- Month profile of the moves (August = 1). Domestic moves follow INE's residents' guest
-- nights per day above January's (2025: 1.3M in January, 2.0M in May, 2.9M in July, 3.8M in
-- August, 2.5M in September; INE Atividade Turística monthly releases); emigrants come home
-- in July and August and at Christmas (est.).
CREATE OR REPLACE TABLE W_SEASON_MONTH AS
SELECT column1 AS MONTH_NO, column2 AS MOVE_F, column3 AS EMIG_F
FROM VALUES (1, 0, 0), (2, 0.10, 0), (3, 0.16, 0), (4, 0.31, 0.05), (5, 0.28, 0), (6, 0.47, 0.1), (7, 0.64, 0.4),
            (8, 1.0, 1.0), (9, 0.51, 0.1), (10, 0.28, 0), (11, 0.18, 0), (12, 0.16, 0.15);

-- Commercial calendar: weight of each day for sign-ups and upgrades. Black Friday (SIBS:
-- spending +79% on the November daily average in 2025, online +126%), the week before
-- it and the weekend and Cyber Monday after; Christmas shopping to the 23rd (SIBS: busiest
-- day 23 Dec); iPhone and Galaxy launch days and the two weeks after (events.csv); back to
-- school in September; quiet August and January; Sundays, holidays and closed days low.
-- Weights other than SIBS' Black Friday uplift are estimates.
CREATE OR REPLACE TABLE W_SALES_DAY AS
WITH launch AS (
  SELECT e.END_DATE AS D0, e.EVENT_KEY FROM REF_EVENT e
  WHERE e.CATEGORY = 'COMMERCIAL' AND (e.EVENT_KEY LIKE 'COMMERCIAL_IPHONE%' OR e.EVENT_KEY LIKE 'COMMERCIAL_GALAXY%')
), bf AS (
  SELECT START_DATE AS D0 FROM REF_EVENT WHERE EVENT_KEY LIKE 'COMMERCIAL_BLACKFRIDAY%'
  -- Black Friday 2026 (27 Nov) is after the window; its week-before still counts.
  UNION ALL SELECT '2026-11-27'::DATE
), d AS (
  SELECT c.D, c.DOW, c.IS_HOLIDAY, c.IS_SHOP_CLOSED,
         MAX(DATEDIFF(day, bf.D0, c.D)) AS BF_OFFSET,
         -- The latest launch counts when two overlap (Galaxy S26 and iPhone 17e share 11 Mar 2026).
         MIN(DATEDIFF(day, la.D0, c.D)) AS LAUNCH_OFFSET
  FROM W_CAL c
  LEFT JOIN bf ON c.D BETWEEN DATEADD(day, -6, bf.D0) AND DATEADD(day, 3, bf.D0)
  LEFT JOIN launch la ON c.D BETWEEN la.D0 AND DATEADD(day, 13, la.D0)
  WHERE c.D BETWEEN (SELECT START_DATE FROM W_PARAM) AND (SELECT END_DATE FROM W_PARAM)
  GROUP BY 1, 2, 3, 4
)
-- Day weights: shops closed 0.08, holidays 0.45, Sundays 0.55, Saturdays 1.15; Black Friday
-- 1.79 (SIBS +79%), its weekend and Cyber Monday 1.35, the week before 1.25; launch day 1.6
-- and the next two weeks 1.15; December to the 23rd 1.20, Christmas Eve 0.7, after 0.8; back
-- to school 1.10; August 0.85; January 0.9 (est., except Black Friday).
SELECT d.D,
       CASE WHEN d.IS_SHOP_CLOSED THEN 0.08 WHEN d.IS_HOLIDAY THEN 0.45 WHEN d.DOW = 7 THEN 0.55 WHEN d.DOW = 6 THEN 1.15 ELSE 1.0 END
       * CASE WHEN d.BF_OFFSET = 0 THEN 1.79 WHEN d.BF_OFFSET BETWEEN 1 AND 3 THEN 1.35 WHEN d.BF_OFFSET < 0 THEN 1.25 ELSE 1.0 END
       * CASE WHEN d.LAUNCH_OFFSET = 0 THEN 1.6 WHEN d.LAUNCH_OFFSET > 0 THEN 1.15 ELSE 1.0 END
       * CASE WHEN MONTH(d.D) = 12 AND DAY(d.D) <= 23 THEN 1.20 WHEN MONTH(d.D) = 12 AND DAY(d.D) = 24 THEN 0.7
              WHEN MONTH(d.D) = 12 THEN 0.8 WHEN MONTH(d.D) = 9 AND DAY(d.D) <= 20 THEN 1.10
              WHEN MONTH(d.D) = 8 THEN 0.85 WHEN MONTH(d.D) = 1 THEN 0.9 ELSE 1.0 END AS W,
       COALESCE(d.BF_OFFSET = 0, FALSE) AS IS_BLACK_FRIDAY, COALESCE(d.LAUNCH_OFFSET = 0, FALSE) AS IS_LAUNCH_DAY
FROM d;

-- 100,000 buckets over every sales day of the window (as W_PICK), so a draw is an equality
-- join. Sales run to the last day; a sale whose service would go live after it is still an
-- order in progress, which SID does not keep, so 02_world_10 leaves those customers out.
CREATE OR REPLACE TABLE W_SALES_BIN AS
WITH r AS (
  SELECT D, SUM(W) OVER (ORDER BY D ROWS UNBOUNDED PRECEDING) / SUM(W) OVER () AS HI
  FROM W_SALES_DAY
), w AS (
  SELECT D, COALESCE(LAG(HI) OVER (ORDER BY D), 0) AS LO, IFF(ROW_NUMBER() OVER (ORDER BY D DESC) = 1, 2, HI) AS HI FROM r
), b AS (SELECT SEQ4() AS B FROM TABLE(GENERATOR(ROWCOUNT => 100000)))
SELECT b.B, w.D FROM b JOIN w ON (b.B + 0.5) / 100000 >= w.LO AND (b.B + 0.5) / 100000 < w.HI;

-- The same from Floco's launch (3 Feb 2025), for the customers it wins from other operators
-- (02_world_10): they sign up on the same commercial calendar.
CREATE OR REPLACE TABLE W_FLOCO_SALES_BIN AS
WITH r AS (
  SELECT D, SUM(W) OVER (ORDER BY D ROWS UNBOUNDED PRECEDING) / SUM(W) OVER () AS HI
  FROM W_SALES_DAY WHERE D >= '2025-02-03'
), w AS (
  SELECT D, COALESCE(LAG(HI) OVER (ORDER BY D), 0) AS LO, IFF(ROW_NUMBER() OVER (ORDER BY D DESC) = 1, 2, HI) AS HI FROM r
), b AS (SELECT SEQ4() AS B FROM TABLE(GENERATOR(ROWCOUNT => 100000)))
SELECT b.B, w.D FROM b JOIN w ON (b.B + 0.5) / 100000 >= w.LO AND (b.B + 0.5) / 100000 < w.HI;

SELECT IFF((SELECT COUNT(*) FROM W_WEATHER_EVENT) <> 20
           OR (SELECT COUNT(DISTINCT EVENT_KEY) FROM W_WEATHER_AREA) <> (SELECT COUNT(*) FROM W_WEATHER_EVENT)
           OR (SELECT COUNT(*) FROM W_WEATHER_EVENT WHERE HIT_FROM::DATE NOT BETWEEN START_DATE AND END_DATE) > 0
           OR (SELECT COUNT(*) FROM W_WEATHER_EVENT w WHERE NOT EXISTS (SELECT 1 FROM W_EVENT_LABEL l WHERE l.EVENT_KEY = w.EVENT_KEY)) > 0
           OR (SELECT COUNT(*) FROM W_EVENT_LABEL l WHERE NOT EXISTS (SELECT 1 FROM REF_EVENT e WHERE e.EVENT_KEY = l.EVENT_KEY)) > 0,
           'CHECK FAILED (events): weather events ' || (SELECT COUNT(*) FROM W_WEATHER_EVENT) || ' of 20 found in events.csv, '
             || (SELECT COUNT(DISTINCT EVENT_KEY) FROM W_WEATHER_AREA) || ' with an area, '
             || (SELECT COUNT(*) FROM W_WEATHER_EVENT WHERE HIT_FROM::DATE NOT BETWEEN START_DATE AND END_DATE) || ' hit outside their dates, '
             || (SELECT COUNT(*) FROM W_EVENT_LABEL l WHERE NOT EXISTS (SELECT 1 FROM REF_EVENT e WHERE e.EVENT_KEY = l.EVENT_KEY)) || ' labels for unknown events',
           'events OK: ' || (SELECT COUNT(*) FROM REF_EVENT) || ' real events, ' || (SELECT COUNT(*) FROM W_WEATHER_EVENT)
             || ' storms and fires over ' || (SELECT COUNT(*) FROM W_WEATHER_AREA) || ' event-municipalities');
