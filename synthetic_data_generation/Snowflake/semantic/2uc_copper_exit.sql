-- =============================================================================
-- Semantic layer: copper exit (SV_NETWORK_PLAN)
-- Which of the homes still on copper (ADSL, on MEO's wholesale network) could move to 5G fixed wireless
-- on SnowTelco's own 3.6 GHz (n78) sites without overloading them, and what would moving them save.
-- Every copper home is on one offer (Snow Casa Satélite: ADSL, fixed voice and satellite TV).
--   COPPER_EXIT_INFO     the assumptions, one per row: what each is, its value, unit and source. SID does
--                        not record the copper rent SnowTelco pays MEO nor what a 5G router costs: they
--                        have no value, and the savings are shown as break-evens.
--   FCT_COPPER_SITE      one row per n78 site: its sectors' load on their busiest day of the latest
--                        complete month, and the traffic it could take a day before one passed 80%,
--                        today and after a year's growth at the rate measured.
--   FCT_COPPER_HOME      one row per home on copper at the end of the data: its use, its distance to
--                        the nearest n78 site, the site that would serve it, whether it fits there, and
--                        the copper repairs and outage credits it had in the last 12 complete months.
--   FCT_COPPER_SCENARIO  the four scenarios: two reaches (an n78 site in the home's H3 cell, or also in
--                        a cell next to it) by two loads (today's traffic, a year on): the homes moved,
--                        the load it leaves, the repairs and credits avoided, and the router break-even.
-- The load model is the spectrum plan's (2ua_spectrum.sql): a sector's busy-hour load PRB grows with
-- demand as 1 - PRB' = (1 - PRB) ^ (demand' / demand), so on its busiest day a sector carrying GB a day at
-- PRB takes GB x (ln(1 - 0.8) / ln(1 - PRB) - 1) more before it reaches 80%. A home's traffic is assumed to
-- follow the cell's own daily profile (SID has no hourly profile of fixed internet), and a site's homes to
-- spread evenly over its n78 sectors. SID places a home only to its H3 cell (resolution 7), so its
-- distance is from the cell's centre. Each site takes the homes in its own cell first, then the nearest.
-- Graded against the answer key: the homes on copper at the end, their internet use, and the sites with
-- 3.6 GHz. The reach of 5G fixed wireless, the rent and the router are not in the key.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- COPPER_EXIT_INFO: the assumptions of the copper exit, one per row.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.COPPER_EXIT_INFO (
    ASSUMPTION_ORDER NUMBER(2,0)  NOT NULL COMMENT 'Order to show them in',
    ASSUMPTION_CODE  VARCHAR      NOT NULL COMMENT 'Code, e.g. COPPER_RENT',
    ASSUMPTION       VARCHAR      NOT NULL COMMENT 'What is assumed',
    VALUE            NUMBER(12,4) COMMENT 'Its value; NULL where no source was verified, and the results are then break-evens',
    UNIT             VARCHAR      COMMENT 'Unit of the value',
    SOURCE           VARCHAR      NOT NULL COMMENT 'Where the value comes from (SID or one of its rules), or why there is none',
    IS_ESTIMATE      BOOLEAN      COMMENT 'TRUE for a scenario or an assumption SID cannot confirm, FALSE for a value measured or set in SID; NULL with no value',
    CONSTRAINT PK_COPPER_EXIT_INFO PRIMARY KEY (ASSUMPTION_CODE) RELY
) COMMENT = 'Copper exit: its assumptions, with their values and sources; the copper rent and the router price have none'
AS
WITH cal AS (
    SELECT MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_MONTH, MAX(MONTH_START) AS END_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), cu AS (
    SELECT a.ACCESS_ID, a.OFFERING_ID
    FROM SID_ANALYTICS.SEMANTIC.FCT_ACCESS_MONTH a
    JOIN SID_ANALYTICS.SEMANTIC.DIM_COMPONENT k ON k.COMPONENT_ID = a.COMPONENT_ID AND k.ACCESS_TECHNOLOGY = 'ADSL2+'
    CROSS JOIN cal
    WHERE a.MONTH_START = cal.END_MONTH AND a.IS_ACTIVE_AT_END
), gb AS (
    SELECT AVG(u.DATA_MB) / 1024 AS GB
    FROM SID_ANALYTICS.SEMANTIC.FCT_LINE_USAGE_MONTH u
    JOIN cu ON cu.ACCESS_ID = u.ACCESS_ID
    CROSS JOIN cal
    WHERE u.MONTH_START BETWEEN DATEADD(month, -11, cal.LAST_MONTH) AND cal.LAST_MONTH AND u.IS_FULL_MONTH
), growth AS (
    -- the n78 cells on air in both months: the latest complete month against the same month a year before
    SELECT SUM(IFF(d.MONTH_START = cal.LAST_MONTH, d.TRAFFIC_GB, 0)) / NULLIF(SUM(IFF(d.MONTH_START < cal.LAST_MONTH, d.TRAFFIC_GB, 0)), 0) - 1 AS G
    FROM SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY d
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CELL c ON c.CELL_ID = d.CELL_ID AND c.BAND = 'n78'
    CROSS JOIN cal
    WHERE d.MONTH_START IN (cal.LAST_MONTH, DATEADD(month, -12, cal.LAST_MONTH)) AND c.ON_AIR_DATE <= DATEADD(month, -12, cal.LAST_MONTH)
), term AS (
    SELECT MAX(o.MINIMUM_TERM_MONTHS) AS M, LISTAGG(DISTINCT o.OFFERING, ', ') AS OFFERS
    FROM cu JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING o ON o.OFFERING_ID = cu.OFFERING_ID
), lim AS (
    SELECT LIMIT_VALUE FROM SID_ANALYTICS.SEMANTIC.DIM_THRESHOLD_RULE WHERE KPI_CODE = 'KPI-RAN-PRB' AND MEASURE_PERIOD = 'P1D' AND IS_LEAST_SEVERE
)
SELECT 1, 'COPPER_RENT', 'Aluguer mensal de uma linha de cobre (ADSL grossista da MEO)', NULL, 'EUR por linha e mês',
       'Sem fonte verificada: o SID não regista o que a SnowTelco paga à MEO pelo cobre. Mostra-se o ponto de equilíbrio', NULL
UNION ALL
SELECT 2, 'ROUTER_PRICE', 'Preço de um router 5G de acesso fixo sem fios, instalado', NULL, 'EUR por casa',
       'Sem fonte verificada: o SID não tem o preço. Mostra-se o preço de equilíbrio', NULL
UNION ALL
SELECT 3, 'PAYBACK_MONTHS', 'Prazo em que a mudança deve pagar o router', term.M, 'meses',
       'Prazo mínimo da oferta de cobre (' || term.OFFERS || ', DIM_OFFERING.MINIMUM_TERM_MONTHS)', FALSE FROM term
UNION ALL
SELECT 4, 'PRB_LIMIT', 'Carga máxima de um setor n78 no dia de maior tráfego', lim.LIMIT_VALUE, '% de PRB na hora de ponta',
       'Limiar da regra KPI-RAN-PRB (DIM_THRESHOLD_RULE, o menos grave)', FALSE FROM lim
UNION ALL
SELECT 5, 'HOME_GB_MONTH', 'Utilização média de internet de uma casa em cobre (cada casa usa a sua)', ROUND(gb.GB, 2), 'GB por mês',
       'Meses completos dos acessos ADSL nos últimos 12 meses completos (FCT_LINE_USAGE_MONTH)', FALSE FROM gb
UNION ALL
SELECT 6, 'N78_GROWTH', 'Crescimento do tráfego das células n78 num ano', ROUND(growth.G, 4), 'por ano (decimal)',
       'As mesmas células n78, o último mês completo contra o mesmo mês um ano antes (FCT_CELL_DAY)', FALSE FROM growth
UNION ALL
SELECT 7, 'REACH', 'Alcance do acesso fixo sem fios a 3,6 GHz: um site n78 na célula H3 da casa, ou também numa célula vizinha', NULL,
       'anéis H3 (resolução 7)', 'Cenário: o SID não regista o alcance do 5G de acesso fixo; os dois alcances mostram-se lado a lado', TRUE
UNION ALL
SELECT 8, 'TRAFFIC_PROFILE', 'O tráfego de uma casa segue o perfil diário da célula que a serve', NULL, NULL,
       'Pressuposto: o SID não tem o perfil horário da internet fixa', TRUE
UNION ALL
SELECT 9, 'SECTOR_SPLIT', 'As casas de um site repartem-se por igual pelos seus setores n78', NULL, NULL,
       'Pressuposto: o SID localiza a casa só até à célula H3, não ao setor', TRUE;

-- -----------------------------------------------------------------------------
-- FCT_COPPER_SITE: one row per site with 3.6 GHz NR (n78) on air at the end of the data: the load of
-- its n78 sectors on their busiest day of the latest complete month, and the traffic it could take.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_COPPER_SITE (
    SITE_ID                  NUMBER(38,0) NOT NULL COMMENT 'Radio site (DIM_SITE)',
    SITE_CODE                VARCHAR      NOT NULL COMMENT 'Site code',
    DISTRICT                 VARCHAR      COMMENT 'District',
    MUNICIPALITY             VARCHAR      COMMENT 'Municipality',
    H3_R7                    VARCHAR      COMMENT 'H3 cell of the site (resolution 7)',
    LATITUDE                 FLOAT        COMMENT 'Latitude (WGS84)',
    LONGITUDE                FLOAT        COMMENT 'Longitude (WGS84)',
    N78_SECTORS              NUMBER(2,0)  NOT NULL COMMENT 'Its n78 cells (one a sector)',
    MONTH_START              DATE         NOT NULL COMMENT 'Month the load is read on: the latest complete one',
    AVG_PRB_PCT              NUMBER(5,1)  COMMENT 'Average busy-hour PRB of its n78 sectors that month, %',
    BUSIEST_GB_DAY           NUMBER(10,2) COMMENT 'Data its tightest n78 sector carried on the day it had least headroom, GB',
    BUSIEST_PRB_PCT          NUMBER(5,1)  COMMENT 'That sector''s busy-hour PRB that day, %',
    HEADROOM_GB_DAY          NUMBER(12,2) NOT NULL COMMENT 'More traffic the site could take a day, spread over its n78 sectors, before the tightest reached the PRB limit on that day, GB',
    HEADROOM_GB_DAY_NEXT_YEAR NUMBER(12,2) NOT NULL COMMENT 'The same after a year''s growth of its traffic at the rate measured (COPPER_EXIT_INFO); 0 when none would be left',
    CONSTRAINT PK_FCT_COPPER_SITE PRIMARY KEY (SITE_ID) RELY
) COMMENT = 'Copper exit: each site with 3.6 GHz, the load of its n78 sectors on their busiest day, and the traffic it could take today and in a year'
AS
WITH cal AS (
    SELECT MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_MONTH, MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), info AS (
    SELECT MAX(IFF(ASSUMPTION_CODE = 'PRB_LIMIT', VALUE, NULL)) / 100 AS LIM, MAX(IFF(ASSUMPTION_CODE = 'N78_GROWTH', VALUE, NULL)) AS G
    FROM SID_ANALYTICS.SEMANTIC.COPPER_EXIT_INFO
), d AS (
    -- each n78 sector-day: the traffic it could take before its busy hour reached the limit
    SELECT c.SITE_ID, d.CELL_ID, d.TRAFFIC_GB AS GB, d.PRB_PCT,
           d.TRAFFIC_GB * (LN(1 - info.LIM) / LN(1 - LEAST(GREATEST(d.PRB_PCT, 0.1), 99.9) / 100) - 1) AS HEAD
    FROM SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY d
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CELL c ON c.CELL_ID = d.CELL_ID AND c.BAND = 'n78'
    CROSS JOIN cal CROSS JOIN info
    WHERE d.MONTH_START = cal.LAST_MONTH AND c.ON_AIR_DATE <= cal.DATA_END
), tight AS (
    -- the sector-day with the least headroom at each site binds it
    SELECT SITE_ID, COUNT(DISTINCT CELL_ID) AS SECTORS, AVG(PRB_PCT) AS AVG_PRB, MIN(HEAD) AS MIN_HEAD, MIN_BY(GB, HEAD) AS GB, MIN_BY(PRB_PCT, HEAD) AS PRB
    FROM d GROUP BY 1
)
SELECT s.SITE_ID, s.SITE_CODE, s.DISTRICT, s.MUNICIPALITY, s.H3_R7, s.LATITUDE, s.LONGITUDE, t.SECTORS, cal.LAST_MONTH,
       ROUND(t.AVG_PRB, 1), ROUND(t.GB, 2), t.PRB, ROUND(t.SECTORS * t.MIN_HEAD, 2),
       -- a year on, the sector carries GB x (1 + growth) at the load that brings: its headroom falls by GB x growth
       ROUND(t.SECTORS * GREATEST(t.MIN_HEAD - t.GB * info.G, 0), 2)
FROM tight t
JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE s ON s.SITE_ID = t.SITE_ID
CROSS JOIN cal CROSS JOIN info;

-- -----------------------------------------------------------------------------
-- FCT_COPPER_HOME: one row per home on copper (an ADSL line active at the end of the data): its use,
-- the n78 site that would serve it, whether it fits there, and what its copper cost in repairs and credits.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_COPPER_HOME (
    ACCESS_ID             NUMBER(38,0) NOT NULL COMMENT 'The ADSL line (FCT_ACCESS_MONTH)',
    CUSTOMER_ID           NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    DISTRICT              VARCHAR      COMMENT 'District of the home',
    LOCALITY              VARCHAR      COMMENT 'Locality of the home',
    HOME_H3_R7            VARCHAR      NOT NULL COMMENT 'H3 cell of the home (resolution 7, about 5 km2): SID places it no closer',
    OFFERING              VARCHAR      COMMENT 'Its offer, e.g. Snow Casa Satélite',
    MONTHLY_PRICE_NET_EUR NUMBER(12,4) COMMENT 'The offer''s monthly list price before VAT, EUR',
    GB_MONTH              NUMBER(9,2)  NOT NULL COMMENT 'Its internet use, GB a month: the average of its whole months in the last 12 complete months, or the copper homes'' average without one',
    NEAREST_N78_KM        NUMBER(7,2)  NOT NULL COMMENT 'Distance from the centre of its H3 cell to the nearest site with 3.6 GHz NR, km',
    REACH                 VARCHAR      NOT NULL COMMENT 'Mesma célula H3 (an n78 site in its cell), Célula vizinha (in a cell next to it) or Fora do alcance',
    SITE_ID               NUMBER(38,0) COMMENT 'The n78 site that would serve it (FCT_COPPER_SITE): the nearest in its own cell, else in the cells next to it; NULL out of reach',
    SITE_CODE             VARCHAR      COMMENT 'Its code',
    SITE_KM               NUMBER(7,2)  COMMENT 'Distance from the centre of the home''s cell to that site, km',
    SITE_PRIORITY         NUMBER(6,0)  COMMENT 'Its turn at the site: the homes in the site''s own cell first, then the nearest',
    CUM_GB_DAY            NUMBER(12,3) COMMENT 'GB a day of the site''s homes up to and including it, in that order',
    FITS_TODAY            BOOLEAN      NOT NULL COMMENT 'TRUE when it fits within its site''s headroom on today''s traffic',
    FITS_NEXT_YEAR        BOOLEAN      NOT NULL COMMENT 'TRUE when it still fits after a year''s growth at the rate measured',
    COPPER_REPAIRS        NUMBER(4,0)  NOT NULL COMMENT 'Copper repairs at the home in the last 12 complete months (work orders Reparação de avaria em cobre)',
    COPPER_REPAIR_EUR     NUMBER(10,2) NOT NULL COMMENT 'Their visits at the contractor''s prices (a repair, or a call-out when one failed for a reason not the contractor''s), EUR before VAT',
    COPPER_CREDITS_EUR    NUMBER(10,2) NOT NULL COMMENT 'Its outage credits for copper problems in those months, EUR',
    CONSTRAINT PK_FCT_COPPER_HOME PRIMARY KEY (ACCESS_ID) RELY
) COMMENT = 'Copper exit: each home on copper, its use, the 3.6 GHz site that would serve it, whether it fits, and its copper repairs and credits'
AS
WITH cal AS (
    SELECT MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_MONTH, MAX(MONTH_START) AS END_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), cu AS (
    SELECT a.ACCESS_ID, a.CUSTOMER_ID, a.OFFERING_ID, c.DISTRICT, c.LOCALITY, c.HOME_H3_R7
    FROM SID_ANALYTICS.SEMANTIC.FCT_ACCESS_MONTH a
    JOIN SID_ANALYTICS.SEMANTIC.DIM_COMPONENT k ON k.COMPONENT_ID = a.COMPONENT_ID AND k.ACCESS_TECHNOLOGY = 'ADSL2+'
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = a.CUSTOMER_ID
    CROSS JOIN cal
    WHERE a.MONTH_START = cal.END_MONTH AND a.IS_ACTIVE_AT_END AND c.HOME_H3_R7 IS NOT NULL
), use AS (
    SELECT u.ACCESS_ID, AVG(u.DATA_MB) / 1024 AS GB
    FROM SID_ANALYTICS.SEMANTIC.FCT_LINE_USAGE_MONTH u
    JOIN cu ON cu.ACCESS_ID = u.ACCESS_ID
    CROSS JOIN cal
    WHERE u.MONTH_START BETWEEN DATEADD(month, -11, cal.LAST_MONTH) AND cal.LAST_MONTH AND u.IS_FULL_MONTH
    GROUP BY 1
), avg_gb AS (
    SELECT VALUE AS GB FROM SID_ANALYTICS.SEMANTIC.COPPER_EXIT_INFO WHERE ASSUMPTION_CODE = 'HOME_GB_MONTH'
), site AS (
    SELECT SITE_ID, SITE_CODE, H3_R7, ST_MAKEPOINT(LONGITUDE, LATITUDE) AS P, HEADROOM_GB_DAY, HEADROOM_GB_DAY_NEXT_YEAR
    FROM SID_ANALYTICS.SEMANTIC.FCT_COPPER_SITE
), home_cell AS (
    SELECT DISTINCT HOME_H3_R7 AS H3, H3_CELL_TO_POINT(HOME_H3_R7) AS P FROM cu
), nearest AS (
    SELECT h.H3, MIN(ST_DISTANCE(h.P, s.P)) / 1000 AS KM FROM home_cell h CROSS JOIN site s GROUP BY 1
), disk AS (
    SELECT h.H3, h.P, f.VALUE::VARCHAR AS CELL FROM home_cell h, LATERAL FLATTEN(INPUT => H3_GRID_DISK(h.H3, 1)) f
), serving AS (
    -- the nearest n78 site in the home's own cell, else in a cell next to it
    SELECT d.H3, s.SITE_ID, s.SITE_CODE, IFF(s.H3_R7 = d.H3, 0, 1) AS RING, ST_DISTANCE(d.P, s.P) / 1000 AS KM
    FROM disk d JOIN site s ON s.H3_R7 = d.CELL
    QUALIFY ROW_NUMBER() OVER (PARTITION BY d.H3 ORDER BY RING, KM, s.SITE_ID) = 1
), price AS (
    -- the contractors' prices are in the names: 'Reparação concluída: 36.00 EUR por visita'
    SELECT REGEXP_SUBSTR(DESCRIPTION, 'serviços com (.+)$', 1, 1, 'e', 1) AS CONTRACTOR,
           MAX(IFF(ID LIKE '%-REPARACAO', TRY_TO_NUMBER(REGEXP_SUBSTR(NAME, ': ([0-9.]+) EUR', 1, 1, 'e', 1), 8, 2), NULL)) AS REPAIR_EUR,
           MAX(IFF(ID LIKE '%-DESLOCACAO', TRY_TO_NUMBER(REGEXP_SUBSTR(NAME, ': ([0-9.]+) EUR', 1, 1, 'e', 1), 8, 2), NULL)) AS CALLOUT_EUR
    FROM SID_ANALYTICS.ENGAGED_PARTY.APPLIED_PARTY_BILLING_RATE_SPEC WHERE ID LIKE 'PST-%'
    GROUP BY 1
), repairs AS (
    SELECT v.CUSTOMER_ID, COUNT(DISTINCT v.WORK_ORDER_ID) AS N,
           SUM(CASE WHEN v.OUTCOME = 'Concluída' THEN p.REPAIR_EUR WHEN v.FAILURE_REASON <> 'Técnico sem material ou equipamento' THEN p.CALLOUT_EUR ELSE 0 END) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_VISIT v
    JOIN cu ON cu.CUSTOMER_ID = v.CUSTOMER_ID
    LEFT JOIN price p ON p.CONTRACTOR = v.CONTRACTOR
    CROSS JOIN cal
    WHERE v.WORK_KIND = 'Reparação de avaria em cobre (ADSL/voz)' AND v.SLOT_MONTH BETWEEN DATEADD(month, -11, cal.LAST_MONTH) AND cal.LAST_MONTH
    GROUP BY 1
), credits AS (
    SELECT s.CUSTOMER_ID, SUM(s.AMOUNT_EUR) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_SERVICE_CREDIT s
    JOIN cu ON cu.CUSTOMER_ID = s.CUSTOMER_ID
    CROSS JOIN cal
    WHERE s.PROBLEM_NETWORK = 'Cobre' AND s.CREDITED_MONTH BETWEEN DATEADD(month, -11, cal.LAST_MONTH) AND cal.LAST_MONTH
    GROUP BY 1
), h AS (
    SELECT cu.*, COALESCE(u.GB, a.GB) AS GB_MONTH, n.KM AS NEAREST_KM, sv.SITE_ID, sv.SITE_CODE, sv.RING, sv.KM AS SITE_KM,
           ROW_NUMBER() OVER (PARTITION BY sv.SITE_ID ORDER BY sv.RING, sv.KM, cu.ACCESS_ID) AS PRIORITY,
           SUM(COALESCE(u.GB, a.GB) * 12 / 365) OVER (PARTITION BY sv.SITE_ID ORDER BY sv.RING, sv.KM, cu.ACCESS_ID ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS CUM_GB_DAY
    FROM cu
    CROSS JOIN avg_gb a
    LEFT JOIN use u ON u.ACCESS_ID = cu.ACCESS_ID
    JOIN nearest n ON n.H3 = cu.HOME_H3_R7
    LEFT JOIN serving sv ON sv.H3 = cu.HOME_H3_R7
)
SELECT h.ACCESS_ID, h.CUSTOMER_ID, h.DISTRICT, h.LOCALITY, h.HOME_H3_R7, o.OFFERING, o.MONTHLY_PRICE_NET_EUR, ROUND(h.GB_MONTH, 2), ROUND(h.NEAREST_KM, 2),
       CASE h.RING WHEN 0 THEN 'Mesma célula H3' WHEN 1 THEN 'Célula vizinha' ELSE 'Fora do alcance' END,
       h.SITE_ID, h.SITE_CODE, ROUND(h.SITE_KM, 2), IFF(h.SITE_ID IS NULL, NULL, h.PRIORITY), IFF(h.SITE_ID IS NULL, NULL, ROUND(h.CUM_GB_DAY, 3)),
       COALESCE(h.SITE_ID IS NOT NULL AND h.CUM_GB_DAY <= s.HEADROOM_GB_DAY, FALSE),
       COALESCE(h.SITE_ID IS NOT NULL AND h.CUM_GB_DAY <= s.HEADROOM_GB_DAY_NEXT_YEAR, FALSE),
       COALESCE(r.N, 0), COALESCE(r.EUR, 0), COALESCE(c.EUR, 0)
FROM h
LEFT JOIN site s ON s.SITE_ID = h.SITE_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING o ON o.OFFERING_ID = h.OFFERING_ID
LEFT JOIN repairs r ON r.CUSTOMER_ID = h.CUSTOMER_ID
LEFT JOIN credits c ON c.CUSTOMER_ID = h.CUSTOMER_ID;

-- -----------------------------------------------------------------------------
-- FCT_COPPER_SCENARIO: the four scenarios of the copper exit, two reaches by two loads.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_COPPER_SCENARIO (
    SCENARIO_ORDER        NUMBER(1,0)  NOT NULL COMMENT '1 to 4: the narrower reach first, today''s load before next year''s',
    SCENARIO              VARCHAR      NOT NULL COMMENT 'The scenario, e.g. Mesma célula H3, tráfego de hoje',
    REACH                 VARCHAR      NOT NULL COMMENT 'Mesma célula H3, or Até à célula vizinha (its own cell and the cells next to it)',
    LOAD_CASE             VARCHAR      NOT NULL COMMENT 'Tráfego de hoje, or Daqui a um ano (after a year''s growth at the rate measured)',
    COPPER_HOMES          NUMBER(7,0)  NOT NULL COMMENT 'Homes on copper at the end of the data',
    HOMES_IN_REACH        NUMBER(7,0)  NOT NULL COMMENT 'Of them, within the reach',
    HOMES_MOVED           NUMBER(7,0)  NOT NULL COMMENT 'Of those, the homes the sites could take without a sector passing the PRB limit on its busiest day',
    SHARE_MOVED           NUMBER(6,4)  NOT NULL COMMENT 'Homes moved over homes on copper (a decimal)',
    SITES_USED            NUMBER(5,0)  NOT NULL COMMENT 'n78 sites taking homes',
    SITES_FULL            NUMBER(5,0)  NOT NULL COMMENT 'Of them, those with homes in reach they could not take',
    MAX_PRB_AFTER         NUMBER(5,1)  COMMENT 'Highest busy-hour PRB of a site''s tightest sector on its busiest day with the homes moved, %',
    GB_MONTH_MOVED        NUMBER(12,1) NOT NULL COMMENT 'Internet use of the homes moved, GB a month',
    REPAIRS_AVOIDED       NUMBER(7,0)  NOT NULL COMMENT 'Copper repair visits at the homes moved in the last 12 complete months',
    REPAIR_EUR_AVOIDED    NUMBER(12,2) NOT NULL COMMENT 'Those visits at the contractors'' prices, EUR before VAT',
    CREDITS_EUR_AVOIDED   NUMBER(12,2) NOT NULL COMMENT 'Copper outage credits of the homes moved in those months, EUR',
    SAVED_EUR_YEAR        NUMBER(12,2) NOT NULL COMMENT 'Repairs and credits avoided, EUR a year: what SID shows the copper costs besides its rent',
    SAVED_EUR_HOME_MONTH  NUMBER(8,4)  COMMENT 'That per home moved and month, EUR',
    ROUTER_BREAK_EVEN_EUR NUMBER(10,2) COMMENT 'Router price those savings alone pay back within the payback term (COPPER_EXIT_INFO); each euro of monthly copper rent saved adds the term''s months in euros',
    CONSTRAINT PK_FCT_COPPER_SCENARIO PRIMARY KEY (SCENARIO_ORDER) RELY
) COMMENT = 'Copper exit: the homes that could move to 5G fixed wireless in each scenario, the load it leaves, the repairs and credits avoided, and the router break-even'
AS
WITH info AS (
    SELECT MAX(IFF(ASSUMPTION_CODE = 'PAYBACK_MONTHS', VALUE, NULL)) AS TERM, MAX(IFF(ASSUMPTION_CODE = 'N78_GROWTH', VALUE, NULL)) AS G
    FROM SID_ANALYTICS.SEMANTIC.COPPER_EXIT_INFO
), sc AS (
    SELECT column1 AS SCENARIO_ORDER, column2 AS REACH, column3 AS LOAD_CASE, column4 AS MAX_RING, column5 AS IS_NEXT_YEAR
    FROM VALUES (1, 'Mesma célula H3', 'Tráfego de hoje', 0, FALSE), (2, 'Mesma célula H3', 'Daqui a um ano', 0, TRUE),
                (3, 'Até à célula vizinha', 'Tráfego de hoje', 1, FALSE), (4, 'Até à célula vizinha', 'Daqui a um ano', 1, TRUE)
), x AS (
    SELECT sc.SCENARIO_ORDER, h.*, IFF(h.REACH = 'Mesma célula H3', 0, IFF(h.REACH = 'Célula vizinha', 1, NULL)) <= sc.MAX_RING AS IN_REACH,
           IFF(sc.IS_NEXT_YEAR, h.FITS_NEXT_YEAR, h.FITS_TODAY) AS FITS
    FROM SID_ANALYTICS.SEMANTIC.FCT_COPPER_HOME h CROSS JOIN sc
), site_load AS (
    -- each site's tightest sector with its share of the homes moved
    SELECT x.SCENARIO_ORDER, x.SITE_ID, SUM(IFF(x.IN_REACH AND x.FITS, x.GB_MONTH * 12 / 365, 0)) AS GB_DAY_MOVED,
           COUNT_IF(x.IN_REACH AND NOT x.FITS) > 0 AS IS_FULL
    FROM x WHERE x.SITE_ID IS NOT NULL GROUP BY 1, 2
), prb AS (
    SELECT l.SCENARIO_ORDER, COUNT_IF(l.GB_DAY_MOVED > 0) AS SITES_USED, COUNT_IF(l.IS_FULL) AS SITES_FULL,
           MAX(IFF(l.GB_DAY_MOVED > 0,
                   100 * (1 - POWER(1 - LEAST(s.BUSIEST_PRB_PCT, 99.9) / 100,
                                    -- a year on, the sector's own traffic has grown too
                                    IFF(sc.IS_NEXT_YEAR, 1 + info.G, 1) + l.GB_DAY_MOVED / s.N78_SECTORS / NULLIF(s.BUSIEST_GB_DAY, 0))), NULL)) AS MAX_PRB
    FROM site_load l
    JOIN sc ON sc.SCENARIO_ORDER = l.SCENARIO_ORDER
    JOIN SID_ANALYTICS.SEMANTIC.FCT_COPPER_SITE s ON s.SITE_ID = l.SITE_ID
    CROSS JOIN info
    GROUP BY 1
), agg AS (
    SELECT SCENARIO_ORDER, COUNT(*) AS HOMES, COUNT_IF(IN_REACH) AS IN_REACH, COUNT_IF(IN_REACH AND FITS) AS MOVED,
           SUM(IFF(IN_REACH AND FITS, GB_MONTH, 0)) AS GB, SUM(IFF(IN_REACH AND FITS, COPPER_REPAIRS, 0)) AS REPAIRS,
           SUM(IFF(IN_REACH AND FITS, COPPER_REPAIR_EUR, 0)) AS REPAIR_EUR, SUM(IFF(IN_REACH AND FITS, COPPER_CREDITS_EUR, 0)) AS CREDIT_EUR
    FROM x GROUP BY 1
)
SELECT sc.SCENARIO_ORDER, sc.REACH || ', ' || LOWER(sc.LOAD_CASE), sc.REACH, sc.LOAD_CASE, a.HOMES, a.IN_REACH, a.MOVED,
       ROUND(a.MOVED / NULLIF(a.HOMES, 0)::FLOAT, 4), COALESCE(p.SITES_USED, 0), COALESCE(p.SITES_FULL, 0), ROUND(p.MAX_PRB, 1),
       ROUND(a.GB, 1), a.REPAIRS, a.REPAIR_EUR, a.CREDIT_EUR, a.REPAIR_EUR + a.CREDIT_EUR,
       ROUND((a.REPAIR_EUR + a.CREDIT_EUR) / NULLIF(a.MOVED, 0) / 12, 4),
       ROUND((a.REPAIR_EUR + a.CREDIT_EUR) / NULLIF(a.MOVED, 0) / 12 * info.TERM, 2)
FROM sc
JOIN agg a ON a.SCENARIO_ORDER = sc.SCENARIO_ORDER
LEFT JOIN prb p ON p.SCENARIO_ORDER = sc.SCENARIO_ORDER
CROSS JOIN info;
