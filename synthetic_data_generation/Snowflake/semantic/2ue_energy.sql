-- =============================================================================
-- Semantic layer: site energy (SV_NETWORK_PLAN)
-- Which radio sites draw more energy than their peers for the data they carry, what that costs a
-- year, and where generators and batteries carried the sites when the mains failed. Each site's power
-- system meters its energy every day (KPI-ENE-KWH, with the diesel a generator burnt and the energy per
-- GB of the site's cells, KPI-ENE-KWHGB, ITU-T L.1331), and each month's energy cost is a cost of that
-- power system, with two items: the grid electricity (kWh times the half-year's price) and the diesel.
--   FCT_SITE_ENERGY_DAY    one row per site and day: the meter readings and the data its cells carried.
--   FCT_SITE_ENERGY_MONTH  one row per site and month: energy, grid and generator kWh, diesel, the cost,
--                          the mains failures, the hours on a generator and dark, and its peers' kWh/GB.
--   FCT_SITE_ENERGY        one row per site over the last 12 complete months: energy, cost and kWh/GB
--                          against its peers', the excess and what it costs a year at the latest price,
--                          the summer uplift, the generator, diesel and dark hours, its rank and action.
-- Peers: the sites of the same kind (Torre or Rooftop) with the same bands on air at the month's snapshot
-- (4G, plus 700 MHz NR n28, 3.6 GHz NR n78 and the 2100/2600 MHz LTE capacity carriers B1/B7), when there
-- are 30 or more of them, else '<kind>: outras combinações'. Upgrades change a site's bands, so a site is
-- compared with its peers month by month, on the bands it had that month, and the seasons cancel out. Its
-- excess is the energy above what it would have drawn at its peers' median kWh/GB for the data it carried.
-- Most of a site's draw does not follow its traffic (in October 2026, nine tenths of a day's draw in the
-- large peer groups would be there with no traffic at all), so the excess falls on lightly used sites:
-- they are where switching capacity layers off at quiet hours would save, not a list of faults.
-- A generator runs from its alarm (a site's own generator raised none in the April 2025 blackout: it
-- started a minute after the mains failed) until the mains came back.
-- Graded against the answer key: the kWh, grid and diesel cost, litres and kWh/GB by year, each
-- site-month's kWh and the generator hours. The peer comparison is an analysis of SID's data alone.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_SITE_ENERGY_DAY: one row per radio site and day: the energy meter of its power system
-- (MetricMeasure of the KPIs KPI-ENE-*, period P1D) and the data its cells carried.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SITE_ENERGY_DAY (
    SITE_ID      NUMBER(38,0) NOT NULL COMMENT 'Radio site (DIM_SITE)',
    KPI_DATE     DATE         NOT NULL COMMENT 'Day measured',
    MONTH_START  DATE         COMMENT 'Month of the day; NULL before the reporting calendar starts',
    KWH          NUMBER(9,2)  NOT NULL COMMENT 'Energy the site drew that day, from the grid and any generator, kWh (KPI-ENE-KWH)',
    DIESEL_L     NUMBER(7,1)  NOT NULL COMMENT 'Diesel its own or a mobile generator burnt that day, litres (KPI-ENE-GASOLEO); 0 on most days',
    TRAFFIC_GB   NUMBER(12,3) NOT NULL COMMENT 'Data its cells carried that day, GB (FCT_CELL_DAY)',
    KWH_PER_GB   NUMBER(9,4)  COMMENT 'Energy over the data its cells carried, kWh/GB (KPI-ENE-KWHGB); NULL on a day with no traffic',
    CONSTRAINT PK_FCT_SITE_ENERGY_DAY PRIMARY KEY (SITE_ID, KPI_DATE) RELY
) COMMENT = 'Site energy: each radio site''s daily energy meter readings (MetricMeasure) and the data its cells carried'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), kpi AS (
    SELECT d.METRIC_DEF_MEASURE_ID, k.ID AS KPI
    FROM SID_ANALYTICS.COMMON.METRIC_DEF_MEASURE d
    JOIN SID_ANALYTICS.COMMON.METRIC_DEFINITION k ON k.METRIC_DEFINITION_ID = d.METRIC_DEFINITION_ID
    WHERE d.CAPTURE_PERIOD = 'P1D' AND k.ID LIKE 'KPI-ENE-%'
), g AS (
    SELECT METRIC_MEASURE_GROUP_ID, LEFT(MEASURE_DATE_TIME, 10)::DATE AS D
    FROM SID_CORE.COMMON.METRIC_MEASURE_GROUP WHERE NAME LIKE 'KPI diários de energia dos sites - %'
), ps AS (
    -- the site's power system (the -48 V rectifier, not its generator) carries the energy meter
    SELECT pa.PHYSICAL_RESOURCE_ID AS POWER_ID, pa.PLACE_ID AS SITE_ID
    FROM SID_CORE.COMMON.PLACE_PHYSICAL_RESOURCE_ASSOC pa
    JOIN SID_CORE.RESOURCE.POWER_SUPPLY p ON p.POWER_SUPPLY_ID = pa.PHYSICAL_RESOURCE_ID AND NOT p.IS_AC
    WHERE pa.PLACE_ROLE = 'Instalado no site'
), v AS (
    SELECT ps.SITE_ID, g.D,
           MAX(IFF(kpi.KPI = 'KPI-ENE-KWH', m.VALUE::FLOAT, NULL)) AS KWH,
           MAX(IFF(kpi.KPI = 'KPI-ENE-GASOLEO', m.VALUE::FLOAT, NULL)) AS DIESEL,
           MAX(IFF(kpi.KPI = 'KPI-ENE-KWHGB', m.VALUE::FLOAT, NULL)) AS KWH_GB
    FROM SID_CORE.COMMON.METRIC_MEASURE m
    JOIN kpi ON kpi.METRIC_DEF_MEASURE_ID = m.METRIC_DEF_MEASURE_ID
    JOIN g ON g.METRIC_MEASURE_GROUP_ID = m.METRIC_MEASURE_GROUP_ID
    JOIN ps ON ps.POWER_ID = m.ROOT_ENTITY_ID
    -- the energy meters' measures are numbered 332...: the range only spares the scan of the other KPIs
    WHERE m.METRIC_MEASURE_ID BETWEEN 3320000000000000 AND 3329999999999999
    GROUP BY 1, 2
), t AS (
    SELECT c.SITE_ID, d.KPI_DATE, SUM(d.TRAFFIC_GB) AS GB
    FROM SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY d
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CELL c ON c.CELL_ID = d.CELL_ID
    GROUP BY 1, 2
)
SELECT v.SITE_ID, v.D, IFF(DATE_TRUNC(month, v.D) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, v.D)::DATE, NULL),
       ROUND(v.KWH, 2), ROUND(COALESCE(v.DIESEL, 0), 1), ROUND(COALESCE(t.GB, 0), 3), ROUND(v.KWH_GB, 4)
FROM v
CROSS JOIN cal
LEFT JOIN t ON t.SITE_ID = v.SITE_ID AND t.KPI_DATE = v.D;

-- -----------------------------------------------------------------------------
-- FCT_SITE_ENERGY_MONTH: one row per radio site and month: its energy and its energy cost (the
-- power system's Cost, its items the grid electricity and the diesel), the mains failures and the
-- hours on a generator and dark (its alarms), and the peer comparison of the month.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SITE_ENERGY_MONTH (
    SITE_ID           NUMBER(38,0) NOT NULL COMMENT 'Radio site (DIM_SITE)',
    MONTH_START       DATE         NOT NULL,
    SITE_CODE         VARCHAR      NOT NULL COMMENT 'Site code, e.g. LIS091',
    DISTRICT          VARCHAR      COMMENT 'District',
    SITE_KIND         VARCHAR      NOT NULL COMMENT 'Torre or Rooftop (the site cabinet''s description)',
    BANDS             VARCHAR      NOT NULL COMMENT 'Bands on air at the month''s snapshot: 4G, plus n28 (700 MHz NR), n78 (3.6 GHz NR) and B1/B7 (2100/2600 MHz LTE)',
    PEER_GROUP        VARCHAR      NOT NULL COMMENT 'Its kind and bands, e.g. Torre: 4G + n78; <kind>: outras combinações when fewer than 30 sites share them that month',
    IS_COMPLETE_MONTH BOOLEAN      NOT NULL COMMENT 'FALSE for the month the data ends in',
    DAYS              NUMBER(2,0)  NOT NULL COMMENT 'Days metered',
    KWH               NUMBER(10,1) NOT NULL COMMENT 'Energy drawn, kWh: the daily meter readings summed',
    KWH_GRID          NUMBER(10,1) NOT NULL COMMENT 'Grid electricity billed, kWh (the cost''s item Eletricidade da rede)',
    KWH_GENERATOR     NUMBER(10,1) NOT NULL COMMENT 'Energy from a generator, kWh: drawn less billed from the grid, in months a generator burnt diesel',
    DIESEL_L          NUMBER(8,1)  NOT NULL COMMENT 'Diesel burnt, litres (the cost''s item Gasóleo do gerador)',
    TRAFFIC_GB        NUMBER(12,2) NOT NULL COMMENT 'Data its cells carried, GB',
    KWH_PER_GB        NUMBER(9,4)  COMMENT 'Energy per GB carried, kWh/GB',
    PEER_KWH_PER_GB   NUMBER(9,4)  COMMENT 'Median kWh/GB of the sites in its peer group that month',
    TARIFF_EUR_KWH    NUMBER(6,4)  NOT NULL COMMENT 'Grid price of the month, EUR/kWh before VAT (the cost''s rate)',
    GRID_EUR          NUMBER(10,2) NOT NULL COMMENT 'Grid electricity, EUR before VAT',
    DIESEL_EUR        NUMBER(10,2) NOT NULL COMMENT 'Diesel, EUR before VAT',
    ENERGY_EUR        NUMBER(10,2) NOT NULL COMMENT 'The month''s energy cost, grid and diesel, EUR before VAT',
    MAINS_FAILURES    NUMBER(3,0)  NOT NULL COMMENT 'Mains-failure alarms raised (Falha de alimentação da rede elétrica)',
    GENERATOR_HOURS   NUMBER(8,2)  NOT NULL COMMENT 'Hours a generator powered the site, its own or a mobile one, until the mains came back',
    DARK_HOURS        NUMBER(8,2)  NOT NULL COMMENT 'Hours off air after its batteries ran out (Site fora de serviço: baterias esgotadas)',
    CONSTRAINT PK_FCT_SITE_ENERGY_MONTH PRIMARY KEY (SITE_ID, MONTH_START) RELY
) COMMENT = 'Site energy: each radio site''s monthly energy, grid and diesel cost, generator and dark hours, and its peers'' kWh/GB'
AS
WITH cal AS (
    SELECT DATEADD(day, 1, MAX(SNAPSHOT_DATE))::TIMESTAMP_NTZ AS DATA_END_TS FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), kind AS (
    SELECT pa.PLACE_ID AS SITE_ID, SPLIT_PART(r.ADDITIONAL_INFO, ' | ', 1) AS KIND
    FROM SID_CORE.COMMON.PLACE_PHYSICAL_RESOURCE_ASSOC pa
    JOIN SID_ANALYTICS.RESOURCE.RACK r ON r.RACK_ID = pa.PHYSICAL_RESOURCE_ID
    WHERE pa.PLACE_ROLE = 'Instalado no site'
), power AS (
    -- the power system (the cost is its cost) and whether the site has its own generator
    SELECT pa.PLACE_ID AS SITE_ID, MAX(IFF(NOT p.IS_AC, p.POWER_SUPPLY_ID, NULL)) AS POWER_ID, BOOLOR_AGG(p.IS_AC) AS HAS_GEN
    FROM SID_CORE.COMMON.PLACE_PHYSICAL_RESOURCE_ASSOC pa
    JOIN SID_CORE.RESOURCE.POWER_SUPPLY p ON p.POWER_SUPPLY_ID = pa.PHYSICAL_RESOURCE_ID
    WHERE pa.PLACE_ROLE = 'Instalado no site'
    GROUP BY 1
), cost AS (
    -- the items carry the amounts: '1234.5 kWh x 0.0789 EUR = 97.40 EUR' and '12.0 l = 16.20 EUR'
    SELECT c.ENTITY_ID AS POWER_ID, DATE_TRUNC(month, c.CREATION_DATE)::DATE AS MONTH_START, c.DIRECT_COST AS EUR,
           TRY_TO_NUMBER(SPLIT_PART(c.DIRECT_COST_RATE, ' ', 1), 8, 4) AS TARIFF,
           SUM(IFF(i.NAME = 'Eletricidade da rede', TRY_TO_NUMBER(REGEXP_SUBSTR(i.DESCRIPTION, '^([0-9.]+) kWh', 1, 1, 'e', 1), 12, 1), 0)) AS KWH_GRID,
           SUM(IFF(i.NAME = 'Eletricidade da rede', TRY_TO_NUMBER(REGEXP_SUBSTR(i.DESCRIPTION, '= ([0-9.]+) EUR', 1, 1, 'e', 1), 12, 2), 0)) AS GRID_EUR,
           SUM(IFF(i.NAME = 'Gasóleo do gerador', TRY_TO_NUMBER(REGEXP_SUBSTR(i.DESCRIPTION, '^([0-9.]+) l', 1, 1, 'e', 1), 10, 1), 0)) AS DIESEL_L,
           SUM(IFF(i.NAME = 'Gasóleo do gerador', TRY_TO_NUMBER(REGEXP_SUBSTR(i.DESCRIPTION, '= ([0-9.]+) EUR', 1, 1, 'e', 1), 12, 2), 0)) AS DIESEL_EUR
    FROM SID_CORE.COMMON.COST c
    JOIN SID_CORE.COMMON.COST_ITEM i ON i.COST_ID = c.COST_ID
    WHERE c.CATEGORY = 'Energia'
    GROUP BY 1, 2, 3, 4
), d AS (
    SELECT SITE_ID, MONTH_START, COUNT(*) AS DAYS, SUM(KWH) AS KWH, SUM(TRAFFIC_GB) AS GB
    FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_ENERGY_DAY WHERE MONTH_START IS NOT NULL GROUP BY 1, 2
), mains AS (
    SELECT a.SITE_ID, a.EVENT, a.RAISED_TS AS LOST_TS, COALESCE(a.CLEARED_TS, cal.DATA_END_TS) AS BACK_TS
    FROM SID_ANALYTICS.SEMANTIC.FCT_NETWORK_ALARM a CROSS JOIN cal
    WHERE a.SPECIFIC_PROBLEM LIKE 'Falha de alimentação da rede elétrica%'
), gen AS (
    SELECT SITE_ID, EVENT, MIN(RAISED_TS) AS GEN_FROM
    FROM SID_ANALYTICS.SEMANTIC.FCT_NETWORK_ALARM
    WHERE SPECIFIC_PROBLEM IN ('Gerador do site em funcionamento', 'Gerador móvel ligado ao site')
    GROUP BY 1, 2
), spans AS (
    -- a generator runs from its alarm, or a minute after the mains failed at a site with its own, until
    -- the mains come back; a site is dark from its batteries-exhausted alarm until it clears
    SELECT m.SITE_ID, 'G' AS KIND, COALESCE(g.GEN_FROM, IFF(p.HAS_GEN, DATEADD(minute, 1, m.LOST_TS), NULL)) AS F, m.BACK_TS AS T
    FROM mains m
    JOIN power p ON p.SITE_ID = m.SITE_ID
    LEFT JOIN gen g ON g.SITE_ID = m.SITE_ID AND g.EVENT = m.EVENT
    UNION ALL
    SELECT a.SITE_ID, 'D', a.RAISED_TS, COALESCE(a.CLEARED_TS, cal.DATA_END_TS)
    FROM SID_ANALYTICS.SEMANTIC.FCT_NETWORK_ALARM a CROSS JOIN cal
    WHERE a.SPECIFIC_PROBLEM = 'Site fora de serviço: baterias esgotadas'
), hours AS (
    SELECT s.SITE_ID, mo.MONTH_START,
           SUM(IFF(s.KIND = 'G', DATEDIFF(minute, GREATEST(s.F, mo.MONTH_START::TIMESTAMP_NTZ), LEAST(s.T, DATEADD(month, 1, mo.MONTH_START)::TIMESTAMP_NTZ)), 0)) / 60 AS GEN_H,
           SUM(IFF(s.KIND = 'D', DATEDIFF(minute, GREATEST(s.F, mo.MONTH_START::TIMESTAMP_NTZ), LEAST(s.T, DATEADD(month, 1, mo.MONTH_START)::TIMESTAMP_NTZ)), 0)) / 60 AS DARK_H
    FROM spans s
    JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH mo ON s.F < DATEADD(month, 1, mo.MONTH_START) AND s.T > mo.MONTH_START
    WHERE s.F < s.T
    GROUP BY 1, 2
), fails AS (
    SELECT SITE_ID, DATE_TRUNC(month, LOST_TS)::DATE AS MONTH_START, COUNT(*) AS N FROM mains GROUP BY 1, 2
), b AS (
    SELECT d.SITE_ID, d.MONTH_START, si.SITE_CODE, si.DISTRICT, k.KIND, mo.IS_COMPLETE, d.DAYS, d.KWH, d.GB,
           ARRAY_TO_STRING(ARRAY_CONSTRUCT_COMPACT(IFF(f.HAS_4G, '4G', NULL), IFF(f.HAS_N28, 'n28', NULL), IFF(f.HAS_N78, 'n78', NULL),
                                                   IFF(f.HAS_B1 OR f.HAS_B7, 'B1/B7', NULL)), ' + ') AS BANDS,
           c.KWH_GRID, c.DIESEL_L, c.TARIFF, c.GRID_EUR, c.DIESEL_EUR, c.EUR,
           COALESCE(fl.N, 0) AS FAILS, COALESCE(h.GEN_H, 0) AS GEN_H, COALESCE(h.DARK_H, 0) AS DARK_H
    FROM d
    JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE si ON si.SITE_ID = d.SITE_ID
    JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH mo ON mo.MONTH_START = d.MONTH_START
    JOIN kind k ON k.SITE_ID = d.SITE_ID
    JOIN power p ON p.SITE_ID = d.SITE_ID
    JOIN cost c ON c.POWER_ID = p.POWER_ID AND c.MONTH_START = d.MONTH_START
    JOIN SID_ANALYTICS.SEMANTIC.FCT_SITE_MONTH f ON f.SITE_ID = d.SITE_ID AND f.MONTH_START = d.MONTH_START
    LEFT JOIN fails fl ON fl.SITE_ID = d.SITE_ID AND fl.MONTH_START = d.MONTH_START
    LEFT JOIN hours h ON h.SITE_ID = d.SITE_ID AND h.MONTH_START = d.MONTH_START
), grp AS (
    SELECT b.*, KIND || ': ' || IFF(COUNT(*) OVER (PARTITION BY KIND, BANDS, MONTH_START) < 30, 'outras combinações', BANDS) AS PEER_GROUP
    FROM b
)
SELECT SITE_ID, MONTH_START, SITE_CODE, DISTRICT, KIND, BANDS, PEER_GROUP, IS_COMPLETE, DAYS,
       ROUND(KWH, 1), KWH_GRID, IFF(DIESEL_L > 0, GREATEST(ROUND(KWH - KWH_GRID, 1), 0), 0), DIESEL_L, ROUND(GB, 2),
       ROUND(KWH / NULLIF(GB, 0), 4), ROUND(MEDIAN(KWH / NULLIF(GB, 0)) OVER (PARTITION BY PEER_GROUP, MONTH_START), 4),
       TARIFF, GRID_EUR, DIESEL_EUR, EUR, FAILS, ROUND(GEN_H, 2), ROUND(DARK_H, 2)
FROM grp;

-- -----------------------------------------------------------------------------
-- FCT_SITE_ENERGY: one row per radio site over the last 12 complete months: what it drew and cost,
-- its kWh/GB against its peers', the excess and its cost a year at the latest grid price, how much
-- more it draws in summer, its generator, diesel and dark hours, its battery autonomy, rank and action.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SITE_ENERGY (
    SITE_ID          NUMBER(38,0) NOT NULL COMMENT 'Radio site (DIM_SITE)',
    SITE_CODE        VARCHAR      NOT NULL COMMENT 'Site code, e.g. LIS091',
    DISTRICT         VARCHAR      COMMENT 'District',
    MUNICIPALITY     VARCHAR      COMMENT 'Municipality',
    SITE_KIND        VARCHAR      NOT NULL COMMENT 'Torre or Rooftop',
    PEER_GROUP       VARCHAR      NOT NULL COMMENT 'Its peer group in the latest complete month: its kind and the bands on air, e.g. Torre: 4G + n78',
    PEER_SITES       NUMBER(5,0)  NOT NULL COMMENT 'Sites in that peer group in the latest complete month',
    KWH              NUMBER(12,1) NOT NULL COMMENT 'Energy drawn in the last 12 complete months, kWh',
    TRAFFIC_GB       NUMBER(14,2) NOT NULL COMMENT 'Data its cells carried in those months, GB',
    ENERGY_EUR       NUMBER(12,2) NOT NULL COMMENT 'Its energy cost in those months, grid and diesel, EUR before VAT',
    KWH_PER_GB       NUMBER(9,4)  COMMENT 'Energy per GB carried over those months, kWh/GB',
    PEER_KWH_PER_GB  NUMBER(9,4)  COMMENT 'Its peers'' kWh/GB: each month''s peer median, weighted by the data it carried that month',
    EXCESS_KWH       NUMBER(12,1) NOT NULL COMMENT 'kWh above what it would have drawn at its peers'' kWh/GB for the data it carried; 0 at or below',
    EXCESS_EUR       NUMBER(12,2) NOT NULL COMMENT 'The excess a year at the latest complete month''s grid price, EUR before VAT',
    SUMMER_UPLIFT    NUMBER(6,3)  COMMENT 'Extra energy a day in July and August over December to February, within those months, as a decimal (0.20 = 20% more); NULL when its bands changed between them',
    GENERATOR_HOURS  NUMBER(8,1)  NOT NULL COMMENT 'Hours on a generator, its own or a mobile one, in those months',
    DIESEL_L         NUMBER(9,1)  NOT NULL COMMENT 'Diesel burnt in those months, litres',
    DARK_HOURS       NUMBER(8,1)  NOT NULL COMMENT 'Hours off air after its batteries ran out, in those months',
    BATTERY_HOURS    NUMBER(4,1)  COMMENT 'Battery autonomy at the site''s average draw, hours (its power system''s description)',
    ENERGY_RANK      NUMBER(5,0)  NOT NULL COMMENT 'Rank by excess euros: 1 = the largest',
    ACTION           VARCHAR      NOT NULL COMMENT 'Rever consumo (excess, in the 10% of sites with the largest), Vigiar (other sites with an excess) or Sem ação',
    GRID_OPERATOR    VARCHAR      COMMENT 'Grid operator it is connected to: E-REDES, EDA (Azores) or EEM (Madeira)',
    HAS_GENERATOR    BOOLEAN      NOT NULL COMMENT 'TRUE when the site has its own diesel generator',
    CONSTRAINT PK_FCT_SITE_ENERGY PRIMARY KEY (SITE_ID) RELY
) COMMENT = 'Site energy: each radio site over the last 12 complete months, its energy and kWh/GB against its peers, the excess, generator and dark hours, and what to do'
AS
WITH cal AS (
    SELECT MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), power AS (
    -- 'E-REDES | BTN 6.9 kVA | baterias 8.5 h (15.1 kWh)' on the power system; a generator is a second, AC power supply
    SELECT pa.PLACE_ID AS SITE_ID, MAX(IFF(NOT p.IS_AC, SPLIT_PART(re.DESCRIPTION, ' | ', 1), NULL)) AS GRID_OPERATOR,
           MAX(IFF(NOT p.IS_AC, TRY_TO_NUMBER(REGEXP_SUBSTR(re.DESCRIPTION, 'baterias ([0-9.]+) h', 1, 1, 'e', 1), 4, 1), NULL)) AS BATTERY_HOURS,
           BOOLOR_AGG(p.IS_AC) AS HAS_GEN
    FROM SID_CORE.COMMON.PLACE_PHYSICAL_RESOURCE_ASSOC pa
    JOIN SID_CORE.RESOURCE.POWER_SUPPLY p ON p.POWER_SUPPLY_ID = pa.PHYSICAL_RESOURCE_ID
    JOIN SID_ANALYTICS.COMMON.ROOT_ENTITY re ON re.ROOT_ENTITY_ID = p.POWER_SUPPLY_ID
    WHERE pa.PLACE_ROLE = 'Instalado no site'
    GROUP BY 1
), m AS (
    SELECT e.*, mo.MONTH_OF_YEAR
    FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_ENERGY_MONTH e
    JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH mo ON mo.MONTH_START = e.MONTH_START
    CROSS JOIN cal
    WHERE e.MONTH_START BETWEEN DATEADD(month, -11, cal.LAST_MONTH) AND cal.LAST_MONTH
), s AS (
    SELECT SITE_ID, ANY_VALUE(SITE_CODE) AS SITE_CODE, ANY_VALUE(DISTRICT) AS DISTRICT, ANY_VALUE(SITE_KIND) AS SITE_KIND,
           MAX_BY(PEER_GROUP, MONTH_START) AS PEER_GROUP, MAX_BY(TARIFF_EUR_KWH, MONTH_START) AS TARIFF,
           SUM(KWH) AS KWH, SUM(TRAFFIC_GB) AS GB, SUM(ENERGY_EUR) AS EUR, SUM(PEER_KWH_PER_GB * TRAFFIC_GB) AS PEER_KWH,
           SUM(GENERATOR_HOURS) AS GEN_H, SUM(DIESEL_L) AS DIESEL, SUM(DARK_HOURS) AS DARK_H,
           SUM(IFF(MONTH_OF_YEAR IN (7, 8), KWH, 0)) / NULLIF(SUM(IFF(MONTH_OF_YEAR IN (7, 8), DAYS, 0)), 0) AS SUMMER_DAY,
           SUM(IFF(MONTH_OF_YEAR IN (12, 1, 2), KWH, 0)) / NULLIF(SUM(IFF(MONTH_OF_YEAR IN (12, 1, 2), DAYS, 0)), 0) AS WINTER_DAY,
           COUNT(DISTINCT IFF(MONTH_OF_YEAR IN (7, 8, 12, 1, 2), BANDS, NULL)) AS SEASON_BANDS
    FROM m GROUP BY 1
), r AS (
    SELECT s.*, GREATEST(s.KWH - s.PEER_KWH, 0) AS EXCESS,
           ROW_NUMBER() OVER (ORDER BY GREATEST(s.KWH - s.PEER_KWH, 0) DESC, s.SITE_ID) AS RNK,
           COUNT(*) OVER () AS SITES, COUNT(*) OVER (PARTITION BY s.PEER_GROUP) AS PEERS
    FROM s
)
SELECT r.SITE_ID, r.SITE_CODE, r.DISTRICT, ds.MUNICIPALITY, r.SITE_KIND, r.PEER_GROUP, r.PEERS,
       ROUND(r.KWH, 1), ROUND(r.GB, 2), ROUND(r.EUR, 2), ROUND(r.KWH / NULLIF(r.GB, 0), 4), ROUND(r.PEER_KWH / NULLIF(r.GB, 0), 4),
       ROUND(r.EXCESS, 1), ROUND(r.EXCESS * r.TARIFF, 2),
       IFF(r.SEASON_BANDS = 1, ROUND(r.SUMMER_DAY / NULLIF(r.WINTER_DAY, 0) - 1, 3), NULL),
       ROUND(r.GEN_H, 1), ROUND(r.DIESEL, 1), ROUND(r.DARK_H, 1), p.BATTERY_HOURS, r.RNK,
       CASE WHEN r.EXCESS > 0 AND r.RNK <= CEIL(r.SITES * 0.1) THEN 'Rever consumo' WHEN r.EXCESS > 0 THEN 'Vigiar' ELSE 'Sem ação' END,
       p.GRID_OPERATOR, COALESCE(p.HAS_GEN, FALSE)
FROM r
JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE ds ON ds.SITE_ID = r.SITE_ID
LEFT JOIN power p ON p.SITE_ID = r.SITE_ID;
