-- =============================================================================
-- SnowTelco world model, part 5: radio sites, cells, fibre OLTs, line-to-site
-- assignment, network alarms and the 28 April 2025 blackout.
-- The network is generated at full size regardless of --scale.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- ~5,200 radio sites: population^0.6 spreads sites into rural areas, minimum 3 per municipality.
-- A site is drawn around the municipal seat, further out in rural areas, and kept where that
-- falls on the municipality's land (W_MUNI_AREA); otherwise it is redrawn around the anchor, each
-- redraw closer in (spread x 0.8^k, up to 15), and failing that placed on the anchor.
CREATE OR REPLACE TABLE W_SITE AS
WITH alloc AS (
  SELECT m.*, GREATEST(3, ROUND(5200 * POWER(m.POPULATION_2021, 0.6) / (SUM((POWER(m.POPULATION_2021, 0.6))::NUMBER(38,12)) OVER ())::FLOAT)) AS N_SITES
  FROM W_MUNI m
), s AS (
  SELECT a.*, k.INDEX AS K
  FROM alloc a, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, a.N_SITES))) k
), c AS (
  SELECT s.DICOFRE, s.K, d.INDEX AS DRAW, g.ANCHOR_LATITUDE, g.ANCHOR_LONGITUDE,
         IFF(d.INDEX = 0, s.LATITUDE + (0.012 + 0.05 * (1 - s.URBANITY)) * SYN_N(HASH(s.DICOFRE, s.K), 'slat'),
             g.ANCHOR_LATITUDE + (0.012 + 0.05 * (1 - s.URBANITY)) * POWER(0.8, d.INDEX) * SYN_N2(HASH(s.DICOFRE, s.K), d.INDEX, 'slat')) AS C_LAT,
         IFF(d.INDEX = 0, s.LONGITUDE + (0.012 + 0.05 * (1 - s.URBANITY)) * SYN_N(HASH(s.DICOFRE, s.K), 'slon'),
             g.ANCHOR_LONGITUDE + (0.012 + 0.05 * (1 - s.URBANITY)) * POWER(0.8, d.INDEX) * SYN_N2(HASH(s.DICOFRE, s.K), d.INDEX, 'slon')) AS C_LON,
         ST_CONTAINS(g.AREA, ST_MAKEGEOMPOINT(C_LON, C_LAT)) AS INSIDE
  FROM s JOIN W_MUNI_AREA g ON g.DICOFRE = s.DICOFRE, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, 16))) d
), p AS (
  SELECT DICOFRE, K,
         COALESCE(MIN_BY(C_LAT, IFF(INSIDE, DRAW, NULL)), ANY_VALUE(ANCHOR_LATITUDE)) AS LATITUDE,
         COALESCE(MIN_BY(C_LON, IFF(INSIDE, DRAW, NULL)), ANY_VALUE(ANCHOR_LONGITUDE)) AS LONGITUDE
  FROM c GROUP BY 1, 2
)
SELECT ROW_NUMBER() OVER (ORDER BY s.DICOFRE, s.K) AS SITE_N,
       s.DICOFRE, s.K AS SITE_K, s.REGION_TYPE, s.DISTRICT, s.MUNICIPALITY,
       -- Site code: three letters of the municipality and a number. Municipalities that share
       -- the letters (Braga / Bragança) share one numbering, so codes never repeat.
       s.PFX || LPAD(ROW_NUMBER() OVER (PARTITION BY s.PFX ORDER BY s.DICOFRE, s.K)::VARCHAR,
                     GREATEST(3, LENGTH(COUNT(*) OVER (PARTITION BY s.PFX)::VARCHAR)), '0') AS SITE_CODE,
       st.LOCALITY AS SITE_LOCALITY,
       p.LATITUDE, p.LONGITUDE,
       -- 3.6 GHz NR on about a third of the sites, mostly urban (est.; in 2Q2026 5,896 of
       -- Portugal's 16,142 5G base stations used 3.6 GHz, ANACOM), above the 1,649 sites the
       -- 90 MHz right requires (02_world_51).
       SYN_U(s.SITE_N_KEY, '5g') < 0.19 + 0.55 * s.URBANITY AS HAS_N78,
       -- 5G on 700 MHz (n28) for the 700 MHz coverage obligations (95% of the population by the
       -- end of 2025, Regulamento 987-A/2020): on the sites without 3.6 GHz, except ~5% whose
       -- antenna space or power does not allow it (est.).
       NOT HAS_N78 AND SYN_U(s.SITE_N_KEY, 'n28') < 0.95 AS HAS_N28,
       HAS_N78 OR HAS_N28 AS HAS_5G,
       IFF(SYN_U(s.SITE_N_KEY, 'tower') < 0.45 * s.URBANITY, 'Rooftop', 'Torre') AS SITE_KIND,
       SYN_U(s.SITE_N_KEY, 'genset') < 0.08 AS HAS_GENERATOR,
       -- Battery autonomy: ~2 h was typical in the April 2025 blackout and the best operator had
       -- 5 h+ at 60% of its sites (ERSE/ANACOM reports); SnowTelco sits between (median 3 h).
       LEAST(10, GREATEST(1, 3 * EXP(0.8 * SYN_N(s.SITE_N_KEY, 'battery')))) AS BATTERY_HOURS,
       DATEADD(day, FLOOR(SYN_U(s.SITE_N_KEY, 'built') * 5000)::INT, '2008-01-01'::DATE) AS IN_SERVICE_DATE,
       -- Radio vendor by region (est.): Ericsson from Aveiro and Viseu northwards and on the islands, Nokia elsewhere.
       IFF(s.REGION_TYPE <> 'mainland' OR s.DISTRICT IN ('Porto', 'Braga', 'Viana do Castelo', 'Vila Real', 'Bragança', 'Aveiro', 'Viseu'),
           'Ericsson', 'Nokia')::VARCHAR AS RAN_VENDOR
FROM (SELECT s.*, HASH(s.DICOFRE, s.K) AS SITE_N_KEY, UPPER(LEFT(SYN_ASCII(REPLACE(s.MUNICIPALITY, ' ', '')), 3)) AS PFX FROM s) s
JOIN p ON p.DICOFRE = s.DICOFRE AND p.K = s.K
LEFT JOIN W_STREET st ON st.DICOFRE = s.DICOFRE AND st.IDX = 1 + MOD(ABS(s.SITE_N_KEY), s.N_STREETS);

-- Cells: three sectors per site, in layers. CELL_N = SITE_N * 100 + LAYER * 10 + sector (0-2):
-- layer 0 LTE on 1800 MHz (B3) or 800 MHz (B20) by sector, layer 1 NR on 3.6 GHz (n78),
-- layer 2 NR on 700 MHz (n28); layers 3 and 4 are the LTE capacity carriers on 2100 MHz
-- (B1) and 2600 MHz (B7) that 02_world_66 adds where a sector stays congested.
-- LTE since the 2012 launch, 3.6 GHz NR after the 5G auction (from Dec 2021, all live before
-- the window, ahead of the 3-year site obligation), 700 MHz NR in 2022-2023 (est.).
CREATE OR REPLACE TABLE W_CELL AS
WITH l AS (
  SELECT column1 AS LAYER, column2::VARCHAR AS TECHNOLOGY, column3::VARCHAR AS SUFFIX FROM VALUES (0, '4G', 'L'), (1, '5G', 'N'), (2, '5G', 'C')
)
SELECT s.SITE_N * 100 + l.LAYER * 10 + k.INDEX AS CELL_N, s.SITE_N, k.INDEX + 1 AS SECTOR, l.LAYER, l.TECHNOLOGY,
       s.SITE_CODE || '_' || (k.INDEX + 1) || l.SUFFIX AS CELL_NAME,
       CASE l.LAYER WHEN 1 THEN 'n78' WHEN 2 THEN 'n28' ELSE IFF(MOD(k.INDEX, 2) = 0, 'B3', 'B20') END::VARCHAR AS BAND,
       268 AS MCC, 19 AS MNC, 1000 + FLOOR(s.SITE_N / 50) AS TAC,
       s.SITE_N * 256 + l.LAYER * 16 + k.INDEX AS CELL_IDENTITY,
       -- The 4G layer goes on air the Monday after the 800/1800/2600 MHz rights were granted
       -- (9 Mar 2012, REF_SPECTRUM_PORTFOLIO), so no cell uses spectrum before SnowTelco held it.
       GREATEST(s.IN_SERVICE_DATE, CASE l.LAYER
         WHEN 1 THEN DATEADD(day, FLOOR(SYN_U(s.SITE_N, 'n78d') * 1000)::INT, '2021-12-01'::DATE)
         WHEN 2 THEN DATEADD(day, FLOOR(SYN_U(s.SITE_N, 'n28d') * 540)::INT, '2022-07-01'::DATE)
         ELSE '2012-03-12'::DATE END) AS START_DATE,
       -- The capacity upgrade that added the cell (02_world_66); NULL for the original layers.
       NULL::NUMBER(38,0) AS UPGRADE_N
FROM W_SITE s, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, 3))) k, l
WHERE l.LAYER = 0 OR (l.LAYER = 1 AND s.HAS_N78) OR (l.LAYER = 2 AND s.HAS_N28);

-- Every line is served from its customer's home: a mobile line by a site (its home cell site),
-- the fixed lines of a fibre home (fibre, IPTV and voice over fibre) by the fibre plant
-- (ON_PLANT). 02_world_52 builds the plant and the OLTs and sets the OLT the home's splitter
-- tree hangs from. ADSL runs on MEO's rented copper loop and satellite TV needs no fixed
-- access, so neither is on the plant.
CREATE OR REPLACE TABLE W_LINE_SITE AS
WITH ls AS (
  SELECT l.LINE_N, l.LINE_TYPE, l.COMPONENT, l.CUST_N, c.DICOFRE,
         BOOLOR_AGG(l.COMPONENT LIKE 'FIBRE%') OVER (PARTITION BY l.CUST_N) AS FIBRE_HOME
  FROM W_LINE l JOIN W_CUSTOMER c ON c.CUST_N = l.CUST_N
), site_idx AS (
  SELECT SITE_N, DICOFRE, ROW_NUMBER() OVER (PARTITION BY DICOFRE ORDER BY SITE_N) AS IDX, COUNT(*) OVER (PARTITION BY DICOFRE) AS N FROM W_SITE
)
SELECT ls.LINE_N, ls.LINE_TYPE, ls.DICOFRE, s.SITE_N, NULL::NUMBER(38,0) AS OLT_N,
       ls.FIBRE_HOME AND ls.LINE_TYPE IN ('BROADBAND', 'TV', 'FIXED_VOICE') AND ls.COMPONENT NOT IN ('DSL_30', 'TV_SAT_100') AS ON_PLANT
FROM ls
JOIN (SELECT DICOFRE, MAX(N) AS N FROM site_idx GROUP BY DICOFRE) sn ON sn.DICOFRE = ls.DICOFRE
JOIN site_idx s ON s.DICOFRE = ls.DICOFRE AND s.IDX = 1 + MOD(ABS(HASH(ls.LINE_N, 'site')), sn.N);

-- -----------------------------------------------------------------------------
-- Alarms. Background: ~0.6 per site per month (ITU X.733 style fields).
-- Blackout 2025-04-28 11:33 Lisbon (UTC+1): every mainland site loses mains power.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_ALARM AS
WITH bg AS (
  SELECT s.SITE_N, s.REGION_TYPE, m.MONTH_START, m.DAYS_COVERED, k.INDEX AS K
  FROM W_SITE s CROSS JOIN W_MONTH m,
  TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, FLOOR(-LN(1 - SYN_U2(s.SITE_N, m.MONTH_IDX, 'nalarm')) * 0.6 + 0.3)))) k
), bg2 AS (
  SELECT bg.*,
         DATEADD(second, FLOOR(SYN_U2(bg.SITE_N * 100 + bg.K, DATEDIFF(day, '2000-01-01', bg.MONTH_START), 'at') * bg.DAYS_COVERED * 86400),
                 bg.MONTH_START::TIMESTAMP_NTZ) AS RAISED,
         FLOOR(SYN_U2(bg.SITE_N * 100 + bg.K, DATEDIFF(day, '2000-01-01', bg.MONTH_START), 'atype') * 8) AS T
  FROM bg
)
SELECT 'BG'::VARCHAR AS ORIGIN, SITE_N, RAISED,
       DATEADD(minute, ROUND(EXP(3.4 + 1.1 * SYN_N2(SITE_N, DATEDIFF(minute, '2000-01-01', RAISED), 'dur'))), RAISED) AS CLEARED,
       CASE T WHEN 0 THEN 'communicationsAlarm' WHEN 1 THEN 'communicationsAlarm' WHEN 2 THEN 'equipmentAlarm' WHEN 3 THEN 'equipmentAlarm'
              WHEN 4 THEN 'environmentalAlarm' WHEN 5 THEN 'qualityOfServiceAlarm' WHEN 6 THEN 'processingErrorAlarm' ELSE 'equipmentAlarm' END::VARCHAR AS ALARM_TYPE,
       CASE T WHEN 0 THEN 'Perda de sinal na ligação de transmissão' WHEN 1 THEN 'Célula indisponível' WHEN 2 THEN 'Falha de unidade de rádio (RRU)'
              WHEN 3 THEN 'VSWR elevado na antena' WHEN 4 THEN 'Temperatura elevada no armário' WHEN 5 THEN 'Degradação de throughput'
              WHEN 6 THEN 'Reinício inesperado da unidade de banda base' ELSE 'Falha na fonte de alimentação' END::VARCHAR AS SPECIFIC_PROBLEM,
       CASE T WHEN 0 THEN 'lossOfSignal' WHEN 1 THEN 'unavailable' WHEN 2 THEN 'equipmentMalfunction' WHEN 3 THEN 'antennaFailure'
              WHEN 4 THEN 'temperatureUnacceptable' WHEN 5 THEN 'degradedSignal' WHEN 6 THEN 'softwareError' ELSE 'powerProblem' END::VARCHAR AS PROBABLE_CAUSE,
       CASE WHEN T IN (0, 1, 2) THEN 'critical' WHEN T IN (3, 7) THEN 'major' WHEN T = 5 THEN 'minor' ELSE 'warning' END::VARCHAR AS SEVERITY,
       T IN (0, 1, 2) AS SERVICE_AFFECTING,
       -- The real event behind the alarm (REF_EVENT), for the blackout, storms and fires.
       NULL::VARCHAR AS EVENT_KEY
FROM bg2
WHERE RAISED < DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM));

INSERT INTO W_ALARM
WITH b AS (
  SELECT s.SITE_N, s.HAS_GENERATOR, s.BATTERY_HOURS, s.DISTRICT,
         DATEADD(second, FLOOR(SYN_U(s.SITE_N, 'bo_t') * 40)::INT, '2025-04-28 11:33:00'::TIMESTAMP_NTZ) AS MAINS_LOST,
         -- Power came back north to south from the black starts at Castelo do Bode and Tapada do
         -- Outeiro, Lisbon, Setúbal and the Algarve last: E-REDES had 4.0M of 6.4M customers back
         -- at 22:30 and 6.2M at midnight; REN's grid was whole at 23:22 (ERSE, E-REDES).
         DATEADD(minute, FLOOR(60 * CASE WHEN s.DISTRICT IN ('Lisboa', 'Setúbal', 'Évora', 'Beja', 'Faro') THEN 3.5 + 2.75 * SYN_U(s.SITE_N, 'bo_r')
                                         WHEN s.DISTRICT IN ('Coimbra', 'Leiria', 'Castelo Branco', 'Santarém', 'Portalegre') THEN 1.5 + 4 * SYN_U(s.SITE_N, 'bo_r')
                                         ELSE 5 * SYN_U(s.SITE_N, 'bo_r') END)::INT,
                 '2025-04-28 18:00:00'::TIMESTAMP_NTZ) AS MAINS_BACK
  FROM W_SITE s WHERE s.REGION_TYPE = 'mainland'
)
SELECT 'BLACKOUT', SITE_N, MAINS_LOST, MAINS_BACK, 'equipmentAlarm', 'Falha de alimentação da rede elétrica (apagão)', 'powerProblem',
       'major', FALSE, 'BLACKOUT_2025_04_28'
FROM b
UNION ALL
SELECT 'BLACKOUT', SITE_N, DATEADD(minute, ROUND(BATTERY_HOURS * 60), MAINS_LOST), DATEADD(minute, 4, MAINS_BACK),
       'communicationsAlarm', 'Site fora de serviço: baterias esgotadas', 'powerProblem', 'critical', TRUE, 'BLACKOUT_2025_04_28'
FROM b WHERE NOT HAS_GENERATOR AND DATEADD(minute, ROUND(BATTERY_HOURS * 60), MAINS_LOST) < MAINS_BACK;

-- Storms and wildfires (02_world_05_events): in the area an event hit, a share of the sites
-- lose mains power (rural sites more often) at a moment of the damaging phase. A site with
-- its own generator rides through; the others run on batteries and go dark when they are
-- spent, until the mains come back or a portable generator is hooked up. Some sites also
-- lose their transmission link (fallen trees, burned fibre) or have antennas or the tower
-- damaged, which takes days or weeks to repair. Fires heat the cabinets before the front
-- arrives.
INSERT INTO W_ALARM
WITH hit AS (
  SELECT s.SITE_N, s.HAS_GENERATOR, s.BATTERY_HOURS, w.*,
         LEAST(0.95, a.P_MAINS * (0.7 + 0.6 * (1 - a.URBANITY))) AS P_SITE
  FROM W_SITE s
  JOIN W_WEATHER_AREA a ON a.DICOFRE = s.DICOFRE
  JOIN W_WEATHER_EVENT w ON w.EVENT_KEY = a.EVENT_KEY
  WHERE SYN_U(s.SITE_N, w.EVENT_KEY) < LEAST(0.95, a.P_MAINS * (0.7 + 0.6 * (1 - a.URBANITY)))
), t AS (
  SELECT h.*,
         DATEADD(minute, FLOOR(SYN_U(h.SITE_N, h.EVENT_KEY || 't') * h.HIT_HOURS * 60)::INT, h.HIT_FROM) AS MAINS_LOST,
         DATEADD(minute, ROUND(60 * LEAST(24 * 21, h.MAINS_MED_H * EXP(h.MAINS_SIGMA * SYN_N(h.SITE_N, h.EVENT_KEY || 'r')))), MAINS_LOST) AS MAINS_BACK,
         DATEADD(minute, ROUND(h.BATTERY_HOURS * 60), MAINS_LOST) AS BATTERY_OUT,
         IFF(NOT h.HAS_GENERATOR AND SYN_U(h.SITE_N, h.EVENT_KEY || 'g') < h.GENSET_P,
             DATEADD(minute, ROUND(60 * h.GENSET_MED_H * EXP(0.5 * SYN_N(h.SITE_N, h.EVENT_KEY || 'gt'))), MAINS_LOST), NULL) AS GENSET_ON,
         LEAST(MAINS_BACK, COALESCE(GENSET_ON, MAINS_BACK)) AS POWER_BACK,
         SYN_U(h.SITE_N, h.EVENT_KEY || 'l') < h.LINK_FACTOR AS LINK_CUT,
         DATEADD(minute, ROUND(60 * LEAST(24 * 30, h.LINK_MED_H * EXP(0.9 * SYN_N(h.SITE_N, h.EVENT_KEY || 'lr')))), MAINS_LOST) AS LINK_BACK,
         SYN_U(h.SITE_N, h.EVENT_KEY || 'tw') < h.TOWER_FACTOR AS TOWER_HIT,
         DATEADD(minute, ROUND(1440 * LEAST(h.TOWER_MAX_D, h.TOWER_MED_D * EXP(0.6 * SYN_N(h.SITE_N, h.EVENT_KEY || 'twr')))), MAINS_LOST) AS TOWER_BACK
  FROM hit h
)
SELECT CATEGORY, SITE_N, MAINS_LOST, MAINS_BACK, 'equipmentAlarm', 'Falha de alimentação da rede elétrica', 'powerProblem', 'major', FALSE, EVENT_KEY
FROM t
UNION ALL
SELECT CATEGORY, SITE_N, IFF(HAS_GENERATOR, DATEADD(minute, 1, MAINS_LOST), GENSET_ON), MAINS_BACK, 'equipmentAlarm',
       IFF(HAS_GENERATOR, 'Gerador do site em funcionamento', 'Gerador móvel ligado ao site'), 'powerProblem', 'warning', FALSE, EVENT_KEY
FROM t WHERE HAS_GENERATOR OR GENSET_ON < MAINS_BACK
UNION ALL
SELECT CATEGORY, SITE_N, BATTERY_OUT, DATEADD(minute, 4, POWER_BACK), 'communicationsAlarm', 'Site fora de serviço: baterias esgotadas',
       'powerProblem', 'critical', TRUE, EVENT_KEY
FROM t WHERE NOT HAS_GENERATOR AND BATTERY_OUT < POWER_BACK
UNION ALL
SELECT CATEGORY, SITE_N, DATEADD(minute, 2, MAINS_LOST), LINK_BACK, 'communicationsAlarm', 'Perda de sinal na ligação de transmissão',
       'lossOfSignal', 'critical', TRUE, EVENT_KEY
FROM t WHERE LINK_CUT
UNION ALL
SELECT CATEGORY, SITE_N, DATEADD(minute, 1, MAINS_LOST), TOWER_BACK, 'equipmentAlarm',
       IFF(CATEGORY = 'WILDFIRE', 'Antenas e cablagem danificadas pelo fogo', 'Antenas danificadas pelo vento (estrutura afetada)'),
       'antennaFailure', 'critical', TRUE, EVENT_KEY
FROM t WHERE TOWER_HIT
UNION ALL
SELECT CATEGORY, SITE_N, DATEADD(minute, -20 - FLOOR(40 * SYN_U(SITE_N, EVENT_KEY || 'heat'))::INT, MAINS_LOST), DATEADD(minute, 30, MAINS_LOST),
       'environmentalAlarm', 'Temperatura elevada no armário', 'temperatureUnacceptable', 'major', FALSE, EVENT_KEY
FROM t WHERE CATEGORY = 'WILDFIRE';

-- Stable alarm key (alarms have no natural key). Site alarms name no cell; the cell-level
-- faults and planned works of 02_world_66 do.
CREATE OR REPLACE TABLE W_ALARM AS
SELECT ROW_NUMBER() OVER (ORDER BY SITE_N, RAISED, ORIGIN, SPECIFIC_PROBLEM, CLEARED) AS ALARM_N, a.*,
       NULL::NUMBER(38,0) AS CELL_N, FALSE AS IS_PLANNED
FROM W_ALARM a;

-- Site outages: service-affecting alarms of 2+ hours, and every outage a real event caused
-- (one per site and event, however many days it lasted). They become SERVICE_PROBLEMs and
-- drive the usage drop and complaints.
CREATE OR REPLACE TABLE W_SITE_OUTAGE AS
SELECT ROW_NUMBER() OVER (ORDER BY SITE_N, MIN(RAISED), ORIGIN) AS OUTAGE_N,
       SITE_N, MIN(RAISED) AS DOWN_FROM, MAX(CLEARED) AS DOWN_TO, DATEDIFF(minute, MIN(RAISED), MAX(CLEARED)) / 60 AS HOURS_DOWN, ORIGIN, EVENT_KEY
FROM W_ALARM WHERE SERVICE_AFFECTING AND (EVENT_KEY IS NOT NULL OR DATEDIFF(minute, RAISED, CLEARED) >= 120)
GROUP BY SITE_N, ORIGIN, EVENT_KEY, IFF(EVENT_KEY IS NULL, RAISED::DATE, NULL);

-- Minutes each site was down per day (outages can span midnight), and how many of them a
-- real event caused (força maior for SLAs).
CREATE OR REPLACE TABLE W_SITE_DOWN_DAY AS
WITH x AS (
  SELECT o.SITE_N, o.ORIGIN, o.EVENT_KEY, DATEADD(day, k.INDEX, o.DOWN_FROM::DATE) AS D,
         DATEDIFF(minute, GREATEST(o.DOWN_FROM, DATEADD(day, k.INDEX, o.DOWN_FROM::DATE)::TIMESTAMP_NTZ),
                  LEAST(o.DOWN_TO, DATEADD(day, k.INDEX + 1, o.DOWN_FROM::DATE)::TIMESTAMP_NTZ)) AS MIN_DOWN
  FROM W_SITE_OUTAGE o,
  TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, DATEDIFF(day, o.DOWN_FROM::DATE, o.DOWN_TO::DATE) + 1))) k
)
SELECT SITE_N, D, LEAST(1440, SUM(MIN_DOWN)) AS DOWN_MIN, BOOLOR_AGG(ORIGIN = 'BLACKOUT') AS IS_BLACKOUT,
       LEAST(1440, SUM(IFF(EVENT_KEY IS NULL, 0, MIN_DOWN))) AS EVENT_DOWN_MIN, MAX(EVENT_KEY) AS EVENT_KEY
FROM x WHERE MIN_DOWN > 0
GROUP BY 1, 2;

-- Fixed accesses cut by storms and fires are drawn on the fibre plant (02_world_52), which
-- this layer does not have yet: a cut takes down every home behind the damaged section.

SELECT CASE WHEN COUNT(*) > COUNT(DISTINCT SITE_CODE)
              OR (SELECT COUNT(*) - COUNT(DISTINCT CELL_NAME) FROM W_CELL) > 0 OR (SELECT COUNT(*) - COUNT(DISTINCT CELL_N) FROM W_CELL) > 0
              THEN 'CHECK FAILED (network): site or cell codes repeat'
            -- Every site with 5G carries it on 3.6 GHz or 700 MHz, never both from this layer.
            WHEN (SELECT COUNT(*) FROM W_SITE WHERE HAS_N78 AND HAS_N28) > 0
                 OR (SELECT COUNT(*) FROM W_SITE s LEFT JOIN (SELECT DISTINCT SITE_N FROM W_CELL WHERE TECHNOLOGY = '5G') c ON c.SITE_N = s.SITE_N
                     WHERE s.HAS_5G AND c.SITE_N IS NULL) > 0
              THEN 'CHECK FAILED (network): a 5G site without NR cells, or with both NR layers'
            -- Copper and satellite lines are never on the fibre plant.
            WHEN (SELECT COUNT(*) FROM W_LINE_SITE ls JOIN W_LINE l ON l.LINE_N = ls.LINE_N
                  WHERE l.COMPONENT IN ('DSL_30', 'TV_SAT_100') AND ls.ON_PLANT) > 0
              THEN 'CHECK FAILED (network): a copper or satellite line on the fibre plant'
            -- Event alarms only at sites in the event's area and inside its damaging phase.
            WHEN (SELECT COUNT(*) FROM W_ALARM a JOIN W_WEATHER_EVENT w ON w.EVENT_KEY = a.EVENT_KEY JOIN W_SITE s ON s.SITE_N = a.SITE_N
                  WHERE NOT EXISTS (SELECT 1 FROM W_WEATHER_AREA ar WHERE ar.EVENT_KEY = a.EVENT_KEY AND ar.DICOFRE = s.DICOFRE)
                     OR a.RAISED NOT BETWEEN DATEADD(hour, -2, w.HIT_FROM) AND DATEADD(day, 70, DATEADD(hour, w.HIT_HOURS + 2, w.HIT_FROM))
                     OR (a.PROBABLE_CAUSE = 'powerProblem' AND a.SPECIFIC_PROBLEM LIKE 'Falha%'
                         AND a.RAISED > DATEADD(hour, w.HIT_HOURS, w.HIT_FROM))) > 0
              THEN 'CHECK FAILED (network): storm or fire alarms outside the event area or time'
            -- Every storm or fire expected to hit 10+ sites leaves at least one site outage.
            WHEN (SELECT COUNT(*) FROM (SELECT ar.EVENT_KEY FROM W_WEATHER_AREA ar JOIN W_SITE s ON s.DICOFRE = ar.DICOFRE GROUP BY 1
                                        HAVING SUM(LEAST(0.95, ar.P_MAINS * (0.7 + 0.6 * (1 - ar.URBANITY)))) >= 10) x
                  WHERE NOT EXISTS (SELECT 1 FROM W_SITE_OUTAGE o WHERE o.EVENT_KEY = x.EVENT_KEY)) > 0
              THEN 'CHECK FAILED (network): a storm or fire left no site outage'
            ELSE 'network OK: ' || COUNT(*) || ' sites (' || COUNT_IF(HAS_N78) || ' with 3.6 GHz, ' || COUNT_IF(HAS_N28) || ' with 700 MHz), '
                 || (SELECT COUNT(*) FROM W_CELL) || ' cells, ' || (SELECT COUNT_IF(ON_PLANT) FROM W_LINE_SITE)
                 || ' lines on the fibre plant, ' || (SELECT COUNT(*) FROM W_ALARM) || ' alarms (' || (SELECT COUNT_IF(ORIGIN = 'BLACKOUT') FROM W_ALARM) || ' blackout, '
                 || (SELECT COUNT_IF(ORIGIN IN ('STORM', 'WILDFIRE')) FROM W_ALARM) || ' storms and fires); event site outages '
                 || (SELECT COUNT_IF(ORIGIN IN ('STORM', 'WILDFIRE')) FROM W_SITE_OUTAGE) END
FROM W_SITE;
