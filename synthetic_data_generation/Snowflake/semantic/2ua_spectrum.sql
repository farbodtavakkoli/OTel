-- =============================================================================
-- Semantic layer: spectrum renewal (SV_NETWORK_PLAN)
-- Four of SnowTelco's seven rights of use of frequencies end on 9 March 2027 (800, 900, 1800 and
-- 2600 MHz) and ANACOM has drafted their renewal. What each band carries for its fee, and what
-- handing one back, or renewing half of it, would do to the cells.
--   FCT_SPECTRUM_BAND      one row per right: its fee, end and draft renewal, the cells and sites on
--                          it, the traffic and load of the last 12 complete months, the layer's fee
--                          per GB, and what to do at renewal. SID labels the base 4G cell of a sector
--                          1800 MHz (B3) on sectors 1 and 3 and 800 MHz (B20) on sector 2, but it is
--                          one layer that needs both rights: the two are read together.
--   FCT_SPECTRUM_HANDBACK  one row per sector with 2600 MHz, since it went live: the band's share of
--                          the sector's 4G traffic, and the load and the days over 80% as they are,
--                          with half the band, with none, and with none but 3.6 GHz on the sites that
--                          have 700 MHz NR and not 3.6 GHz yet (3.6 GHz goes only where 5G already is).
--   FCT_SPECTRUM_SCENARIO  the 2600 MHz renewal's four scenarios over those sectors: the fee, the
--                          saving and the congestion each brings.
--   FCT_SPECTRUM_BACKTEST  the test of the model, one row per sector: the load in the 28 days before
--                          2600 MHz went live, against what the model gives for them from the 28 days
--                          after by taking the band away.
-- The model: a sector's 4G carriers share its traffic in proportion to their capacity and load as
-- PRB = 1 - exp(-k * demand / capacity), so taking away a carrier that holds a share s of the traffic
-- leaves 1 - PRB' = (1 - PRB) ^ (1 / (1 - s)), and keeping half of it (1 - PRB) ^ (1 / (1 - s / 2)).
-- 3.6 GHz takes 4G traffic with it: the share of a site's 4G traffic that stays when 3.6 GHz goes live
-- is measured on the sites where it did (28 days before against 28 days after, the growth of demand
-- left in), and lowers the demand the same way, (1 - PRB) ^ stays.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_SPECTRUM_BAND: one row per right of use of frequencies.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SPECTRUM_BAND (
    LICENCE_ITEM_ID     NUMBER(38,0) NOT NULL COMMENT 'The right (FCT_LICENCE)',
    ITEM_CODE           VARCHAR      NOT NULL COMMENT 'SPEC-700, SPEC-800, SPEC-900, SPEC-1800, SPEC-2100, SPEC-2600 or SPEC-3600',
    BAND                VARCHAR      NOT NULL COMMENT 'The band, e.g. 2600 MHz',
    BAND_CODE           VARCHAR      NOT NULL COMMENT '3GPP band, e.g. B7, n78',
    LAYER               VARCHAR      NOT NULL COMMENT 'The layer it serves: Camada base 4G (800 + 1800 MHz), or the band',
    MHZ                 NUMBER(6,1)  NOT NULL COMMENT 'MHz held',
    AWARD               VARCHAR      COMMENT 'How it was awarded',
    VALID_TO            DATE         NOT NULL COMMENT 'When the right ends',
    RENEWAL_PROPOSED_TO DATE         COMMENT 'Until when ANACOM''s draft would renew it; NULL for the rights of the 2021 auction, which end in 2041',
    ENDS_IN_2027        BOOLEAN      NOT NULL COMMENT 'TRUE for the rights that end on 9 March 2027',
    ANNUAL_FEE_EUR      NUMBER(12,2) NOT NULL COMMENT 'Fee a year, EUR',
    IS_DEPLOYED         BOOLEAN      NOT NULL COMMENT 'Whether any cell uses it',
    CELLS               NUMBER(9,0)  NOT NULL COMMENT 'Cells on the band at the end of the data',
    SITES               NUMBER(9,0)  NOT NULL COMMENT 'Sites with such a cell',
    TRAFFIC_GB          NUMBER(14,0) NOT NULL COMMENT 'Mobile data its cells carried in the last 12 complete months, GB',
    TRAFFIC_SHARE       NUMBER(7,4)  NOT NULL COMMENT 'Share of all the mobile data of those months (a decimal)',
    AVG_PRB_PCT         NUMBER(5,1)  COMMENT 'Average load of its cells (PRB, %)',
    P95_PRB_PCT         NUMBER(5,1)  COMMENT '95th percentile of the load of its cells',
    CONGESTED_CELL_DAYS NUMBER(9,0)  NOT NULL COMMENT 'Cell-days over 80% load, which SID flags as congested',
    LAYER_FEE_EUR       NUMBER(12,2) NOT NULL COMMENT 'Fee a year of the whole layer (both rights for the base layer)',
    LAYER_TRAFFIC_GB    NUMBER(14,0) NOT NULL COMMENT 'Data the whole layer carried in the 12 months, GB',
    FEE_PER_GB_EUR      NUMBER(10,4) COMMENT 'The layer''s fee for a year over the data it carried, EUR per GB; NULL for a band that carries nothing',
    DECISION            VARCHAR      NOT NULL COMMENT 'Renovar, Devolver, Ver os cenários (2600 MHz) or Fora desta renovação',
    DECISION_REASON     VARCHAR      NOT NULL COMMENT 'Why',
    CONSTRAINT PK_FCT_SPECTRUM_BAND PRIMARY KEY (LICENCE_ITEM_ID) RELY
) COMMENT = 'Spectrum renewal: each right of use of frequencies with its fee, end, use and what to do at renewal'
AS
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE) AS DATA_END, MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LATEST FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), lic AS (
    SELECT l.*, IFF(l.BAND_CODE IN ('B3', 'B20'), 'Camada base 4G (800 + 1800 MHz)', l.BAND) AS LAYER
    FROM SID_ANALYTICS.SEMANTIC.FCT_LICENCE l
    WHERE l.LICENCE_KIND = 'Direitos de utilização de frequências'
), cell AS (
    -- each cell under the band code its right carries (the 700 MHz right is B28/n28, its cells n28)
    SELECT c.CELL_ID, c.SITE_ID, c.ON_AIR_DATE, IFF(c.BAND = 'n28', 'B28/n28', c.BAND) AS BAND_CODE
    FROM SID_ANALYTICS.SEMANTIC.DIM_CELL c CROSS JOIN cal
    WHERE c.ON_AIR_DATE <= cal.DATA_END
), use AS (
    SELECT c.BAND_CODE, SUM(d.TRAFFIC_GB) AS GB, AVG(d.PRB_PCT) AS PRB, APPROX_PERCENTILE(d.PRB_PCT, 0.95) AS P95, COUNT_IF(d.PRB_PCT > 80) AS HOT
    FROM cell c CROSS JOIN cal
    JOIN SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY d ON d.CELL_ID = c.CELL_ID AND d.MONTH_START BETWEEN DATEADD(month, -11, cal.LATEST) AND cal.LATEST
    GROUP BY 1
), n AS (
    SELECT BAND_CODE, COUNT(*) AS CELLS, COUNT(DISTINCT SITE_ID) AS SITES FROM cell GROUP BY 1
), b AS (
    SELECT l.*, l.VALID_TO = '2027-03-09' AS ENDS_IN_2027, COALESCE(n.CELLS, 0) AS CELLS, COALESCE(n.SITES, 0) AS SITES,
           COALESCE(u.GB, 0) AS GB, u.PRB, u.P95, COALESCE(u.HOT, 0) AS HOT,
           SUM(l.ANNUAL_FEE_EUR) OVER (PARTITION BY l.LAYER) AS LAYER_FEE, SUM(COALESCE(u.GB, 0)) OVER (PARTITION BY l.LAYER) AS LAYER_GB,
           SUM(COALESCE(u.GB, 0)) OVER () AS ALL_GB
    FROM lic l
    LEFT JOIN n ON n.BAND_CODE = l.BAND_CODE
    LEFT JOIN use u ON u.BAND_CODE = l.BAND_CODE
)
SELECT LICENCE_ITEM_ID, ITEM_CODE, BAND, BAND_CODE, LAYER, MHZ, AWARD, VALID_TO, RENEWAL_PROPOSED_TO, ENDS_IN_2027, ANNUAL_FEE_EUR,
       CELLS > 0, CELLS, SITES, ROUND(GB), ROUND(GB / NULLIF(ALL_GB, 0), 4), ROUND(PRB, 1), ROUND(P95, 1), HOT,
       LAYER_FEE, ROUND(LAYER_GB), ROUND(LAYER_FEE / NULLIF(LAYER_GB, 0), 4),
       CASE WHEN NOT ENDS_IN_2027 THEN 'Fora desta renovação'
            WHEN CELLS = 0 THEN 'Devolver'
            WHEN LAYER LIKE 'Camada base%' THEN 'Renovar'
            ELSE 'Ver os cenários' END,
       CASE WHEN NOT ENDS_IN_2027 THEN 'Termina depois desta renovação'
            WHEN CELLS = 0 THEN 'Nenhuma célula a usa: não transporta tráfego'
            WHEN LAYER LIKE 'Camada base%' THEN 'Camada base do 4G em todos os sites: transporta a maior parte do tráfego móvel'
            ELSE 'Ainda a entrar nos sites mais carregados: ver o que a devolução faria a esses setores' END
FROM b;

-- -----------------------------------------------------------------------------
-- FCT_SPECTRUM_HANDBACK: one row per sector with 2600 MHz, since it went live.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SPECTRUM_HANDBACK (
    SITE_ID             NUMBER(38,0) NOT NULL COMMENT 'Site (DIM_SITE)',
    SITE_CODE           VARCHAR      NOT NULL COMMENT 'Site code',
    DISTRICT            VARCHAR      COMMENT 'District',
    MUNICIPALITY        VARCHAR      COMMENT 'Municipality',
    SECTOR              NUMBER(2,0)  NOT NULL COMMENT 'Sector of the site',
    LIVE_ON             DATE         NOT NULL COMMENT 'Day 2600 MHz went live on the sector',
    HAS_700_NR          BOOLEAN      NOT NULL COMMENT 'The site has 700 MHz NR (n28) at the end of the data, so 3.6 GHz could go there',
    HAS_3600            BOOLEAN      NOT NULL COMMENT 'The site already has 3.6 GHz (n78), so it brings no more relief',
    CAN_TAKE_3600       BOOLEAN      NOT NULL COMMENT 'It has 700 MHz NR and not 3.6 GHz yet: 3.6 GHz could take 4G traffic from it',
    SECTOR_DAYS         NUMBER(6,0)  NOT NULL COMMENT 'Days since 2600 MHz went live',
    LTE_GB              NUMBER(12,1) NOT NULL COMMENT '4G data the sector carried in those days, GB',
    B7_SHARE            NUMBER(6,4)  NOT NULL COMMENT 'Share of it on 2600 MHz (a decimal)',
    PRB_NOW_PCT         NUMBER(5,1)  NOT NULL COMMENT 'Average 4G load of the sector as it is (PRB %, weighted by traffic)',
    PRB_HALF_PCT        NUMBER(5,1)  NOT NULL COMMENT 'The same with half of 2600 MHz renewed (20 MHz)',
    PRB_NONE_PCT        NUMBER(5,1)  NOT NULL COMMENT 'The same with 2600 MHz handed back',
    PRB_NONE_N78_PCT    NUMBER(5,1)  NOT NULL COMMENT 'Handed back, with 3.6 GHz on the site where it can go',
    DAYS_OVER_80_NOW    NUMBER(6,0)  NOT NULL COMMENT 'Days the sector''s 4G load is over 80% as it is',
    DAYS_OVER_80_HALF   NUMBER(6,0)  NOT NULL COMMENT 'With 20 MHz',
    DAYS_OVER_80_NONE   NUMBER(6,0)  NOT NULL COMMENT 'Handed back',
    DAYS_OVER_80_NONE_N78 NUMBER(6,0) NOT NULL COMMENT 'Handed back, with 3.6 GHz where it can go',
    CONSTRAINT PK_FCT_SPECTRUM_HANDBACK PRIMARY KEY (SITE_ID, SECTOR) RELY
) COMMENT = 'Spectrum renewal: each sector with 2600 MHz and what renewing half of it, or handing it back, would do to its load'
AS
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), live AS (
    SELECT SITE_ID, SECTOR, MIN(ON_AIR_DATE) AS LIVE_ON FROM SID_ANALYTICS.SEMANTIC.DIM_CELL WHERE BAND = 'B7' GROUP BY 1, 2
), n78 AS (
    -- the sites where 3.6 GHz went live with 28 days of data either side
    SELECT c.SITE_ID, MIN(c.ON_AIR_DATE) AS LIVE_ON
    FROM SID_ANALYTICS.SEMANTIC.DIM_CELL c
    WHERE c.BAND = 'n78'
    GROUP BY 1
    HAVING MIN(c.ON_AIR_DATE) BETWEEN DATEADD(day, 28, (SELECT MIN(KPI_DATE) FROM SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY))
                                  AND DATEADD(day, -28, (SELECT DATA_END FROM cal))
), stays AS (
    -- the share of a site's 4G traffic that stays on 4G when 3.6 GHz goes live
    SELECT SUM(IFF(d.KPI_DATE >= n.LIVE_ON, d.TRAFFIC_GB, 0)) / NULLIF(SUM(IFF(d.KPI_DATE < n.LIVE_ON, d.TRAFFIC_GB, 0)), 0) AS STAYS
    FROM n78 n
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CELL c ON c.SITE_ID = n.SITE_ID AND c.TECHNOLOGY = '4G'
    JOIN SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY d ON d.CELL_ID = c.CELL_ID AND d.KPI_DATE BETWEEN DATEADD(day, -28, n.LIVE_ON) AND DATEADD(day, 27, n.LIVE_ON)
), nr AS (
    SELECT SITE_ID, BOOLOR_AGG(HAS_N28) AS HAS_N28, BOOLOR_AGG(HAS_N78) AS HAS_N78
    FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_MONTH
    WHERE MONTH_START = (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_MONTH)
    GROUP BY 1
), sd AS (
    -- each sector-day since 2600 MHz went live: the 4G traffic, the part on 2600 MHz and the load weighted by traffic
    SELECT l.SITE_ID, l.SECTOR, l.LIVE_ON, d.KPI_DATE, SUM(d.TRAFFIC_GB) AS GB, SUM(IFF(c.BAND = 'B7', d.TRAFFIC_GB, 0)) AS B7_GB,
           COALESCE(SUM(d.PRB_PCT * d.TRAFFIC_GB) / NULLIF(SUM(d.TRAFFIC_GB), 0), AVG(d.PRB_PCT)) AS PRB
    FROM live l
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CELL c ON c.SITE_ID = l.SITE_ID AND c.SECTOR = l.SECTOR AND c.TECHNOLOGY = '4G'
    JOIN SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY d ON d.CELL_ID = c.CELL_ID AND d.KPI_DATE >= l.LIVE_ON
    GROUP BY 1, 2, 3, 4
), s AS (
    SELECT sd.*, COALESCE(nr.HAS_N28, FALSE) AS HAS_N28, COALESCE(nr.HAS_N78, FALSE) AS HAS_N78, HAS_N28 AND NOT HAS_N78 AS CAN_N78,
           COALESCE(sd.B7_GB / NULLIF(sd.GB, 0), 0) AS SHARE,
           1 - LEAST(sd.PRB, 99.9) / 100 AS FREE_NOW,
           100 * (1 - POWER(FREE_NOW, 1 / (1 - SHARE / 2))) AS PRB_HALF,
           100 * (1 - POWER(FREE_NOW, 1 / GREATEST(1 - SHARE, 0.05))) AS PRB_NONE,
           IFF(CAN_N78, 100 * (1 - POWER(1 - LEAST(PRB_NONE, 99.9) / 100, st.STAYS)), PRB_NONE) AS PRB_NONE_N78
    FROM sd
    CROSS JOIN stays st
    LEFT JOIN nr ON nr.SITE_ID = sd.SITE_ID
)
SELECT s.SITE_ID, si.SITE_CODE, si.DISTRICT, si.MUNICIPALITY, s.SECTOR, s.LIVE_ON, ANY_VALUE(s.HAS_N28), ANY_VALUE(s.HAS_N78), ANY_VALUE(s.CAN_N78),
       COUNT(*), ROUND(SUM(s.GB), 1),
       ROUND(SUM(s.B7_GB) / NULLIF(SUM(s.GB), 0), 4),
       ROUND(SUM(s.PRB * s.GB) / NULLIF(SUM(s.GB), 0), 1), ROUND(SUM(s.PRB_HALF * s.GB) / NULLIF(SUM(s.GB), 0), 1),
       ROUND(SUM(s.PRB_NONE * s.GB) / NULLIF(SUM(s.GB), 0), 1), ROUND(SUM(s.PRB_NONE_N78 * s.GB) / NULLIF(SUM(s.GB), 0), 1),
       COUNT_IF(s.PRB > 80), COUNT_IF(s.PRB_HALF > 80), COUNT_IF(s.PRB_NONE > 80), COUNT_IF(s.PRB_NONE_N78 > 80)
FROM s
JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE si ON si.SITE_ID = s.SITE_ID
GROUP BY s.SITE_ID, si.SITE_CODE, si.DISTRICT, si.MUNICIPALITY, s.SECTOR, s.LIVE_ON;

-- -----------------------------------------------------------------------------
-- FCT_SPECTRUM_SCENARIO: the 2600 MHz renewal's four scenarios.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SPECTRUM_SCENARIO (
    SCENARIO_ORDER      NUMBER(1,0)  NOT NULL COMMENT '1 to 4, from keeping everything to handing it all back',
    SCENARIO_CODE       VARCHAR      NOT NULL COMMENT 'RENOVAR_40, RENOVAR_20, DEVOLVER or DEVOLVER_N78',
    SCENARIO            VARCHAR      NOT NULL COMMENT 'Renovar os 40 MHz, Renovar 20 MHz, Devolver, or Devolver e ligar 3,6 GHz onde há 700 MHz NR',
    FEE_EUR             NUMBER(12,2) NOT NULL COMMENT 'Fee a year for 2600 MHz, EUR',
    SAVING_EUR          NUMBER(12,2) NOT NULL COMMENT 'Fee saved a year against renewing it all',
    SITES               NUMBER(6,0)  NOT NULL COMMENT 'Sites with 2600 MHz',
    SECTORS             NUMBER(6,0)  NOT NULL COMMENT 'Their sectors with 2600 MHz',
    SITES_FOR_3600      NUMBER(6,0)  NOT NULL COMMENT 'Of the sites, those with 700 MHz NR and not 3.6 GHz yet, where 3.6 GHz can go',
    SECTOR_DAYS         NUMBER(9,0)  NOT NULL COMMENT 'Sector-days since 2600 MHz went live',
    AVG_PRB_PCT         NUMBER(5,1)  NOT NULL COMMENT 'Average 4G load of those sectors (weighted by traffic)',
    DAYS_OVER_80        NUMBER(9,0)  NOT NULL COMMENT 'Sector-days over 80% load',
    EXTRA_DAYS_OVER_80  NUMBER(9,0)  NOT NULL COMMENT 'Against renewing it all',
    CONSTRAINT PK_FCT_SPECTRUM_SCENARIO PRIMARY KEY (SCENARIO_CODE) RELY
) COMMENT = 'Spectrum renewal: what renewing all of 2600 MHz, half of it or none would cost and do to the cells'
AS
WITH f AS (
    SELECT ANNUAL_FEE_EUR AS FEE FROM SID_ANALYTICS.SEMANTIC.FCT_LICENCE WHERE BAND_CODE = 'B7' AND LICENCE_KIND = 'Direitos de utilização de frequências'
), h AS (
    SELECT COUNT(DISTINCT SITE_ID) AS SITES, COUNT(*) AS SECTORS, COUNT(DISTINCT IFF(CAN_TAKE_3600, SITE_ID, NULL)) AS NR_SITES, SUM(SECTOR_DAYS) AS DAYS,
           SUM(PRB_NOW_PCT * LTE_GB) / NULLIF(SUM(LTE_GB), 0) AS P_NOW, SUM(PRB_HALF_PCT * LTE_GB) / NULLIF(SUM(LTE_GB), 0) AS P_HALF,
           SUM(PRB_NONE_PCT * LTE_GB) / NULLIF(SUM(LTE_GB), 0) AS P_NONE, SUM(PRB_NONE_N78_PCT * LTE_GB) / NULLIF(SUM(LTE_GB), 0) AS P_N78,
           SUM(DAYS_OVER_80_NOW) AS D_NOW, SUM(DAYS_OVER_80_HALF) AS D_HALF, SUM(DAYS_OVER_80_NONE) AS D_NONE, SUM(DAYS_OVER_80_NONE_N78) AS D_N78
    FROM SID_ANALYTICS.SEMANTIC.FCT_SPECTRUM_HANDBACK
), s AS (
    SELECT 1 AS O, 'RENOVAR_40' AS CODE, 'Renovar os 40 MHz' AS NAME, f.FEE AS FEE, h.P_NOW AS P, h.D_NOW AS D FROM f CROSS JOIN h
    UNION ALL SELECT 2, 'RENOVAR_20', 'Renovar 20 MHz', f.FEE / 2, h.P_HALF, h.D_HALF FROM f CROSS JOIN h
    UNION ALL SELECT 3, 'DEVOLVER', 'Devolver', 0, h.P_NONE, h.D_NONE FROM f CROSS JOIN h
    UNION ALL SELECT 4, 'DEVOLVER_N78', 'Devolver e ligar 3,6 GHz onde há 700 MHz NR', 0, h.P_N78, h.D_N78 FROM f CROSS JOIN h
)
SELECT s.O, s.CODE, s.NAME, s.FEE, f.FEE - s.FEE, h.SITES, h.SECTORS, h.NR_SITES, h.DAYS, ROUND(s.P, 1), s.D, s.D - h.D_NOW
FROM s CROSS JOIN f CROSS JOIN h;

-- -----------------------------------------------------------------------------
-- FCT_SPECTRUM_BACKTEST: the hand-back model against the days before 2600 MHz went live.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SPECTRUM_BACKTEST (
    SITE_ID             NUMBER(38,0) NOT NULL COMMENT 'Site (DIM_SITE)',
    SECTOR              NUMBER(2,0)  NOT NULL COMMENT 'Sector',
    LIVE_ON             DATE         NOT NULL COMMENT 'Day 2600 MHz went live on the sector',
    PRB_BEFORE_PCT      NUMBER(5,1)  NOT NULL COMMENT 'Average 4G load in the 28 days before, as measured (PRB %, weighted by traffic)',
    PRB_MODEL_PCT       NUMBER(5,1)  NOT NULL COMMENT 'What the model gives for those days from the 28 days after, taking 2600 MHz away',
    PRB_AFTER_PCT       NUMBER(5,1)  NOT NULL COMMENT 'Average 4G load in the 28 days after, as measured',
    ABS_ERROR_PCT       NUMBER(5,1)  NOT NULL COMMENT 'How far the model is from the measured load, in points',
    CONSTRAINT PK_FCT_SPECTRUM_BACKTEST PRIMARY KEY (SITE_ID, SECTOR) RELY
) COMMENT = 'Spectrum renewal: the hand-back model tested on the days before 2600 MHz went live'
AS
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), live AS (
    SELECT SITE_ID, SECTOR, MIN(ON_AIR_DATE) AS LIVE_ON FROM SID_ANALYTICS.SEMANTIC.DIM_CELL WHERE BAND = 'B7' GROUP BY 1, 2
    HAVING MIN(ON_AIR_DATE) <= DATEADD(day, -28, (SELECT DATA_END FROM cal))
), sd AS (
    SELECT l.SITE_ID, l.SECTOR, l.LIVE_ON, d.KPI_DATE, SUM(d.TRAFFIC_GB) AS GB, SUM(IFF(c.BAND = 'B7', d.TRAFFIC_GB, 0)) AS B7_GB,
           COALESCE(SUM(d.PRB_PCT * d.TRAFFIC_GB) / NULLIF(SUM(d.TRAFFIC_GB), 0), AVG(d.PRB_PCT)) AS PRB
    FROM live l
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CELL c ON c.SITE_ID = l.SITE_ID AND c.SECTOR = l.SECTOR AND c.TECHNOLOGY = '4G'
    JOIN SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY d ON d.CELL_ID = c.CELL_ID AND d.KPI_DATE BETWEEN DATEADD(day, -28, l.LIVE_ON) AND DATEADD(day, 27, l.LIVE_ON)
    GROUP BY 1, 2, 3, 4
), t AS (
    SELECT SITE_ID, SECTOR, LIVE_ON,
           SUM(IFF(KPI_DATE < LIVE_ON, PRB * GB, 0)) / NULLIF(SUM(IFF(KPI_DATE < LIVE_ON, GB, 0)), 0) AS BEFORE,
           SUM(IFF(KPI_DATE >= LIVE_ON AND B7_GB > 0, GB * 100 * (1 - POWER(1 - LEAST(PRB, 99.9) / 100, 1 / GREATEST(1 - B7_GB / GB, 0.05))), 0))
             / NULLIF(SUM(IFF(KPI_DATE >= LIVE_ON AND B7_GB > 0, GB, 0)), 0) AS MODEL,
           SUM(IFF(KPI_DATE >= LIVE_ON, PRB * GB, 0)) / NULLIF(SUM(IFF(KPI_DATE >= LIVE_ON, GB, 0)), 0) AS AFTER
    FROM sd GROUP BY 1, 2, 3
)
SELECT SITE_ID, SECTOR, LIVE_ON, ROUND(BEFORE, 1), ROUND(MODEL, 1), ROUND(AFTER, 1), ROUND(ABS(MODEL - BEFORE), 1)
FROM t WHERE BEFORE IS NOT NULL AND MODEL IS NOT NULL AND AFTER IS NOT NULL;
