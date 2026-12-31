-- =============================================================================
-- Semantic layer: network facts (SV_NETWORK)
-- Radio sites and cells with their carriers and backhaul, daily cell KPIs and the hourly ones
-- of the blackout, daily OLT and backhaul KPIs, the bands on air at each month end, network
-- alarms, network work orders with the notices sent before plant works and the capacity
-- alerts behind upgrades, service problems (site outages and fixed-network cuts) and the
-- cables each cut, the passive fibre plant, the fixed accesses' IPv4 addresses and IPv6
-- prefixes, the mobile lines' data profiles and monthly usage, and the spectrum and
-- microwave licences, rebuilt from SID.
--
-- Places come from SID links, not names (municipality names repeat across districts:
-- Calheta and Lagoa). An OLT's district is the one of the broadband network gateway it is
-- aggregated on ('Agregado no BNG'; each gateway serves one district). A radio site's
-- district is that of the central-office rack its backhaul lands on (the rack holding an
-- OLT chassis), or of its own racks when the site is the central office. A cable's is that
-- of the OLT whose rack its cabinet's feeder lands on. A copper (ADSL) cut names only a
-- municipality: its district is that of the customers whose tickets point to it, else the
-- one district with that municipality, else the one the same event hit.
-- Some values are read from SID texts: the municipality in a rack's description, an access
-- address's validity ('de ... a ...'), a licence item's dates and fee, a plant work
-- order's district, a cable's medium and owner, and a capacity alert's hot days.
-- 90_checks.sql checks they are complete. A mobile line's district is its customer's.
-- Month keys are NULL outside the reporting calendar (DIM_MONTH starts in October 2024).
-- =============================================================================

-- -----------------------------------------------------------------------------
-- DIM_DISTRICT: one row per district (or autonomous region), from the gateway serving it.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DIM_DISTRICT (
    DISTRICT    VARCHAR      NOT NULL COMMENT 'District, or autonomous region for Madeira and the Azores (the names DIM_CUSTOMER uses)',
    REGION      VARCHAR      NOT NULL COMMENT 'Continente, Madeira or Açores',
    BNG_ID      NUMBER(38,0) NOT NULL COMMENT 'SID Equipment ID of the broadband network gateway (BNG) serving the district',
    BNG_CODE    VARCHAR      NOT NULL COMMENT 'Gateway code, e.g. BNG04-BRAG',
    BNG_MODEL   VARCHAR      COMMENT 'Gateway model',
    BNG_CENTRAL VARCHAR      COMMENT 'Municipality of the central office hosting the gateway',
    CONSTRAINT PK_DIM_DISTRICT PRIMARY KEY (DISTRICT) RELY
) COMMENT = 'Districts and autonomous regions, with the broadband network gateway serving each'
AS
SELECT REGEXP_SUBSTR(e.ADDITIONAL_INFO, 'distrito de ([^:]+):', 1, 1, 'e', 1) AS DISTRICT,
       CASE WHEN DISTRICT LIKE '%Madeira' THEN 'Madeira' WHEN DISTRICT LIKE '%Açores' THEN 'Açores' ELSE 'Continente' END,
       e.EQUIPMENT_ID, e.ID, e.INSTALLED_EQUIPMENT_TYPE,
       REGEXP_SUBSTR(e.DESCRIPTION, 'na central de (.+) \\| em serviço', 1, 1, 'e', 1)
FROM SID_ANALYTICS.RESOURCE.EQUIPMENT e
JOIN SID_ANALYTICS.RESOURCE.PHYSICAL_RESOURCE_SPEC sp ON sp.PHYSICAL_RESOURCE_SPEC_ID = e.PHYSICAL_RESOURCE_SPEC_ID
WHERE sp.ID = 'RS-BNG';

-- -----------------------------------------------------------------------------
-- DIM_OLT: one row per OLT, with its central-office rack and site and its district. It
-- places sites, cables and cuts; SV_NETWORK exposes it with the OLTs' daily KPIs.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DIM_OLT (
    OLT_ID       NUMBER(38,0) NOT NULL COMMENT 'SID Equipment ID of the OLT',
    OLT_CODE     VARCHAR      NOT NULL COMMENT 'OLT code, e.g. OLT-BARC-11',
    MODEL        VARCHAR      COMMENT 'Huawei MA5800-X17 or Nokia ISAM FX-16',
    CO_RACK_ID   NUMBER(38,0) NOT NULL COMMENT 'Central-office rack holding its chassis; backhaul links and feeder cables land on it',
    CO_SITE_ID   NUMBER(38,0) COMMENT 'Central-office site (GeographicSite) of the rack',
    MUNICIPALITY VARCHAR      COMMENT 'Municipality of the central office (from the rack description)',
    DISTRICT     VARCHAR      NOT NULL COMMENT 'District of the gateway the OLT is aggregated on',
    VENDOR       VARCHAR      COMMENT 'Huawei or Nokia',
    CONSTRAINT PK_DIM_OLT PRIMARY KEY (OLT_ID) RELY
) COMMENT = 'Fibre OLTs with their central office and district (OLT -> chassis -> rack; OLT -> BNG)'
AS
SELECT o.EQUIPMENT_ID, o.ID, o.INSTALLED_EQUIPMENT_TYPE, rk.RACK_ID, pa.PLACE_ID,
       REGEXP_SUBSTR(rk.DESCRIPTION, '\\(([^)]+)\\)', 1, 1, 'e', 1), d.DISTRICT, o.MANUFACTURER
FROM SID_ANALYTICS.RESOURCE.EQUIPMENT o
JOIN SID_ANALYTICS.RESOURCE.PHYSICAL_RESOURCE_SPEC sp ON sp.PHYSICAL_RESOURCE_SPEC_ID = o.PHYSICAL_RESOURCE_SPEC_ID AND sp.ID = 'RS-OLT'
JOIN SID_CORE.RESOURCE.RESOURCE_RELATIONSHIP ch ON ch.RESOURCE_ID = o.EQUIPMENT_ID AND ch.TYPE = 'Composto por (subbastidor)'
JOIN SID_CORE.RESOURCE.HARDWARE hw ON hw.HARDWARE_ID = ch.RESOURCE2_ID
JOIN SID_ANALYTICS.RESOURCE.RACK rk ON rk.RACK_ID = hw.EQUIPMENT_HOLDER2_ID
JOIN SID_CORE.RESOURCE.RESOURCE_RELATIONSHIP ag ON ag.RESOURCE_ID = o.EQUIPMENT_ID AND ag.TYPE LIKE 'Agregado no BNG%'
JOIN SID_ANALYTICS.SEMANTIC.DIM_DISTRICT d ON d.BNG_ID = ag.RESOURCE2_ID
LEFT JOIN SID_CORE.COMMON.PLACE_PHYSICAL_RESOURCE_ASSOC pa ON pa.PHYSICAL_RESOURCE_ID = rk.RACK_ID AND pa.PLACE_ROLE = 'Sala de equipamentos da central';

-- -----------------------------------------------------------------------------
-- DIM_SITE: one row per radio site (a GeographicSite with a site cabinet).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DIM_SITE (
    SITE_ID           NUMBER(38,0) NOT NULL COMMENT 'SID GeographicSite ID of the radio site',
    SITE_CODE         VARCHAR      NOT NULL COMMENT 'Site code, e.g. LIS091',
    SITE_NAME         VARCHAR      COMMENT 'Site code and locality',
    MUNICIPALITY      VARCHAR      COMMENT 'Municipality (from the site cabinet''s description)',
    DISTRICT          VARCHAR      NOT NULL COMMENT 'District of the central office the site''s backhaul lands on (or of the site, when it is the central office)',
    REGION            VARCHAR      NOT NULL COMMENT 'Continente, Madeira or Açores',
    LATITUDE          FLOAT        COMMENT 'Latitude (WGS84)',
    LONGITUDE         FLOAT        COMMENT 'Longitude (WGS84)',
    H3_R6             VARCHAR      COMMENT 'H3 cell of the site at resolution 6 (about 36 km2), for maps',
    H3_R7             VARCHAR      COMMENT 'H3 cell of the site at resolution 7 (about 5 km2), for maps',
    IN_SERVICE_DATE   DATE         COMMENT 'Day the site went into service',
    RAN_VENDOR        VARCHAR      COMMENT 'Ericsson or Nokia (the radio equipment manufacturer)',
    IS_CENTRAL_OFFICE BOOLEAN      NOT NULL COMMENT 'TRUE when the site is also the central office of its municipality (it hosts OLT racks)',
    BACKHAUL          VARCHAR      COMMENT 'Fibra or Feixe hertziano: the link to the central office; NULL at a central office',
    BACKHAUL_KM       NUMBER(6,1)  COMMENT 'Length of the backhaul link in km',
    BACKHAUL_LINK_ID  NUMBER(38,0) COMMENT 'SID PhysicalLink ID of the backhaul link; NULL at a central office',
    BACKHAUL_CODE     VARCHAR      COMMENT 'Backhaul link code, e.g. BH-LIS091',
    BACKHAUL_BAND     VARCHAR      COMMENT 'Microwave band: 13, 18, 23 or 38 GHz, or 80 GHz (banda E); NULL for fibre',
    BACKHAUL_CHANNEL_MHZ   NUMBER(5,0) COMMENT 'Microwave channel width today (MHz), after any widening',
    BACKHAUL_CAPACITY_MBPS NUMBER(6,0) COMMENT 'Capacity of the link today (Mbit/s): the fibre port, or the microwave channel',
    CONSTRAINT PK_DIM_SITE PRIMARY KEY (SITE_ID) RELY
) COMMENT = 'Radio sites (GeographicSite) with coordinates, district, vendor and backhaul'
AS
WITH site_rack AS (
    SELECT pa.PLACE_ID AS SITE_ID, r.RACK_ID, REGEXP_SUBSTR(r.DESCRIPTION, '\\(([^)]+)\\)', 1, 1, 'e', 1) AS MUNICIPALITY
    FROM SID_CORE.COMMON.PLACE_PHYSICAL_RESOURCE_ASSOC pa
    JOIN SID_ANALYTICS.RESOURCE.RACK r ON r.RACK_ID = pa.PHYSICAL_RESOURCE_ID
    WHERE pa.PLACE_ROLE = 'Instalado no site'
), bh AS (
    -- The site cabinet's backhaul link and the central-office rack at its other end.
    SELECT sr.SITE_ID, l.PHYSICAL_LINK_ID AS LINK_ID, l.ID AS LINK_CODE, l.IS_WIRELESS,
           TRY_TO_NUMBER(SPLIT_PART(l.CURRENT_LENGTH, ' ', 1), 6, 1) AS KM, o.DISTRICT
    FROM site_rack sr
    JOIN SID_CORE.RESOURCE.LINK_HAS_HARDWARE h1 ON h1.HARDWARE_ID = sr.RACK_ID
    JOIN SID_ANALYTICS.RESOURCE.PHYSICAL_LINK l ON l.PHYSICAL_LINK_ID = h1.PHYSICAL_LINK_ID
    JOIN SID_CORE.RESOURCE.LINK_HAS_HARDWARE h2 ON h2.PHYSICAL_LINK_ID = h1.PHYSICAL_LINK_ID AND h2.HARDWARE_ID <> h1.HARDWARE_ID
    JOIN SID_ANALYTICS.SEMANTIC.DIM_OLT o ON o.CO_RACK_ID = h2.HARDWARE_ID
), bhc AS (
    -- The link's characteristics today (open values): band, channel width and capacity.
    SELECT bh.LINK_ID,
           MAX(IFF(cs.NAME = 'Banda de frequência', cv.VALUE, NULL)) AS BAND,
           MAX(IFF(cs.NAME = 'Largura do canal', cv.VALUE, NULL)) AS CHANNEL,
           MAX(IFF(cs.NAME = 'Capacidade', cv.VALUE, NULL)) AS CAPACITY
    FROM bh
    JOIN SID_CORE.RESOURCE.RESOURCE_CHARACTERISTIC_VALUE rcv ON rcv.RESOURCE_ID = bh.LINK_ID
    JOIN SID_CORE.COMMON.CHARACTERISTIC_VALUE cv ON cv.CHARACTERISTIC_VALUE_ID = rcv.RESOURCE_CHARACTERISTIC_VALUE_ID AND cv.VALID_FOR_END_DATE_TIME IS NULL
    JOIN SID_CORE.COMMON.CHARACTERISTIC_SPECIFICATION cs ON cs.CHARACTERISTIC_SPECIFICATION_ID = rcv.RESOURCE_SPEC_CHARACTERISTIC_ID
    GROUP BY 1
), co AS (
    SELECT CO_SITE_ID AS SITE_ID, ANY_VALUE(DISTRICT) AS DISTRICT FROM SID_ANALYTICS.SEMANTIC.DIM_OLT WHERE CO_SITE_ID IS NOT NULL GROUP BY 1
), vendor AS (
    SELECT pa.PLACE_ID AS SITE_ID, MODE(e.MANUFACTURER) AS VENDOR
    FROM SID_CORE.COMMON.PLACE_PHYSICAL_RESOURCE_ASSOC pa
    JOIN SID_ANALYTICS.RESOURCE.EQUIPMENT e ON e.EQUIPMENT_ID = pa.PHYSICAL_RESOURCE_ID
    JOIN SID_ANALYTICS.RESOURCE.PHYSICAL_RESOURCE_SPEC sp ON sp.PHYSICAL_RESOURCE_SPEC_ID = e.PHYSICAL_RESOURCE_SPEC_ID AND sp.ID IN ('RS-CELL_4G', 'RS-CELL_5G')
    WHERE pa.PLACE_ROLE = 'Instalado no site'
    GROUP BY 1
), loc AS (
    -- GEOMETRY is 'POINT(longitude latitude)'. The site's own point (type Sítio de rádio): a central
    -- office on a radio site has a second location of its own (Central de telecomunicações, V5).
    SELECT g.GEOGRAPHIC_SITE1_ID AS SITE_ID,
           TRY_TO_DOUBLE(SPLIT_PART(TRIM(REPLACE(REPLACE(g.GEOMETRY, 'POINT(', ''), ')', '')), ' ', 2)) AS LAT,
           TRY_TO_DOUBLE(SPLIT_PART(TRIM(REPLACE(REPLACE(g.GEOMETRY, 'POINT(', ''), ')', '')), ' ', 1)) AS LON
    FROM SID_ANALYTICS.COMMON.GEOGRAPHIC_LOCATION g
    JOIN SID_ANALYTICS.COMMON.GEOGRAPHIC_LOCATION_TYPE t ON t.GEOGRAPHIC_LOCATION_TYPE_ID = g.GEOGRAPHIC_LOCATION_TYPE_ID
    WHERE g.GEOGRAPHIC_SITE1_ID IS NOT NULL AND t.NAME = 'Sítio de rádio'
)
SELECT s.GEOGRAPHIC_SITE_ID, s.CODE, s.NAME, sr.MUNICIPALITY, COALESCE(bh.DISTRICT, co.DISTRICT), d.REGION,
       loc.LAT, loc.LON, H3_LATLNG_TO_CELL_STRING(loc.LAT, loc.LON, 6), H3_LATLNG_TO_CELL_STRING(loc.LAT, loc.LON, 7),
       s.VALID_FOR_START_DATE_TIME::DATE, v.VENDOR, co.SITE_ID IS NOT NULL,
       IFF(bh.SITE_ID IS NULL, NULL, IFF(bh.IS_WIRELESS, 'Feixe hertziano', 'Fibra')), bh.KM, bh.LINK_ID, bh.LINK_CODE, bhc.BAND,
       TRY_TO_NUMBER(SPLIT_PART(bhc.CHANNEL, ' ', 1)) * IFF(bhc.CHANNEL LIKE '% GHz', 1000, 1),
       TRY_TO_NUMBER(SPLIT_PART(bhc.CAPACITY, ' ', 1)) * IFF(bhc.CAPACITY LIKE '% Gbit/s', 1000, 1)
FROM SID_ANALYTICS.COMMON.GEOGRAPHIC_SITE s
JOIN site_rack sr ON sr.SITE_ID = s.GEOGRAPHIC_SITE_ID
LEFT JOIN bh ON bh.SITE_ID = s.GEOGRAPHIC_SITE_ID
LEFT JOIN bhc ON bhc.LINK_ID = bh.LINK_ID
LEFT JOIN co ON co.SITE_ID = s.GEOGRAPHIC_SITE_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_DISTRICT d ON d.DISTRICT = COALESCE(bh.DISTRICT, co.DISTRICT)
LEFT JOIN vendor v ON v.SITE_ID = s.GEOGRAPHIC_SITE_ID
LEFT JOIN loc ON loc.SITE_ID = s.GEOGRAPHIC_SITE_ID;

-- -----------------------------------------------------------------------------
-- DIM_CELL: one row per radio cell, with its carrier (ResourceCharacteristicValue).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DIM_CELL (
    CELL_ID             NUMBER(38,0) NOT NULL COMMENT 'SID Equipment ID of the cell',
    CELL_NAME           VARCHAR      NOT NULL COMMENT 'Site, sector and layer, e.g. LIS091_2L (L 800/1800 MHz LTE, U 2100 MHz, T 2600 MHz, N 3.6 GHz, C 700 MHz)',
    SITE_ID             NUMBER(38,0) NOT NULL COMMENT 'Radio site the cell is installed on',
    SECTOR              NUMBER(1,0)  COMMENT 'Sector 1 to 3',
    TECHNOLOGY          VARCHAR      NOT NULL COMMENT '4G (LTE) or 5G (NR)',
    BAND                VARCHAR      NOT NULL COMMENT '3GPP band: B20, B3, B1, B7 (LTE) or n28, n78 (NR)',
    FREQUENCY_BAND      VARCHAR      COMMENT '800 MHz, 1800 MHz, 2100 MHz, 2600 MHz, 700 MHz or 3,6 GHz',
    CHANNEL_MHZ         NUMBER(4,0)  COMMENT 'Channel width in MHz',
    ARFCN               NUMBER(9,0)  COMMENT 'Downlink channel number (EARFCN for LTE, NR-ARFCN for NR)',
    DL_CENTRE_MHZ       NUMBER(9,2)  COMMENT 'Downlink centre frequency in MHz',
    ANTENNA_CONFIG      VARCHAR      COMMENT 'Transmit and receive chains (MIMO), e.g. 4T4R or 64T64R (MIMO massivo)',
    VENDOR              VARCHAR      COMMENT 'Ericsson or Nokia',
    ON_AIR_DATE         DATE         NOT NULL COMMENT 'Day the cell went on air',
    IS_CAPACITY_UPGRADE BOOLEAN      NOT NULL COMMENT 'TRUE for cells a capacity upgrade added (2100 MHz, 2600 MHz, or 3.6 GHz on a 700 MHz site)',
    CONSTRAINT PK_DIM_CELL PRIMARY KEY (CELL_ID) RELY
) COMMENT = 'Radio cells (Equipment) with their band, channel, antenna configuration and on-air date'
AS
WITH ch AS (
    SELECT rcv.RESOURCE_ID AS CELL_ID,
           MAX(IFF(cs.NAME = 'Banda de frequência', cv.VALUE, NULL)) AS BAND_TEXT,
           MAX(IFF(cs.NAME = 'Banda de frequência', cv.VALID_FOR_START_DATE_TIME, NULL))::DATE AS ON_AIR,
           MAX(IFF(cs.NAME = 'Largura do canal', cv.VALUE, NULL)) AS CHANNEL,
           MAX(IFF(cs.NAME = 'ARFCN descendente', cv.VALUE, NULL)) AS ARFCN,
           MAX(IFF(cs.NAME = 'Frequência central descendente', cv.VALUE, NULL)) AS CENTRE,
           MAX(IFF(cs.NAME = 'Configuração de antena', cv.VALUE, NULL)) AS ANTENNA
    FROM SID_CORE.RESOURCE.RESOURCE_CHARACTERISTIC_VALUE rcv
    JOIN SID_CORE.COMMON.CHARACTERISTIC_VALUE cv ON cv.CHARACTERISTIC_VALUE_ID = rcv.RESOURCE_CHARACTERISTIC_VALUE_ID
    JOIN SID_CORE.COMMON.CHARACTERISTIC_SPECIFICATION cs ON cs.CHARACTERISTIC_SPECIFICATION_ID = rcv.RESOURCE_SPEC_CHARACTERISTIC_ID
    GROUP BY 1
), up AS (
    -- Capacity works: the site they were done on, the band added and the night it went live.
    SELECT pa.PLACE_ID AS SITE_ID, wo.START_DATE::DATE AS D,
           CASE WHEN wo.DESCRIPTION LIKE '%(B1)%' THEN 'B1' WHEN wo.DESCRIPTION LIKE '%(B7)%' THEN 'B7' WHEN wo.DESCRIPTION LIKE '%(n78)%' THEN 'n78' END AS BAND
    FROM SID_ANALYTICS.COMMON.WORK_ORDER wo
    JOIN SID_CORE.COMMON.WORK_ORDER_ITEM it ON it.WORK_ORDER_ID = wo.WORK_ORDER_ID
    JOIN SID_CORE.COMMON.BUSINESS_INTERACTION_ITEM bii ON bii.BUSINESS_INTERACTION_ITEM_ID = it.WORK_ORDER_ITEM_ID AND bii.ACTION = 'Ativação de capacidade'
    JOIN SID_CORE.COMMON.PLACE_PHYSICAL_RESOURCE_ASSOC pa ON pa.PHYSICAL_RESOURCE_ID = bii.RESOURCE_ID AND pa.PLACE_ROLE = 'Instalado no site'
)
SELECT e.EQUIPMENT_ID, e.NAME, pa.PLACE_ID, TRY_TO_NUMBER(LEFT(SPLIT_PART(e.NAME, '_', 2), 1)),
       IFF(sp.ID = 'RS-CELL_5G', '5G', '4G'), SPLIT_PART(ch.BAND_TEXT, ' ', 1),
       REGEXP_SUBSTR(ch.BAND_TEXT, '\\(([^)]+)\\)', 1, 1, 'e', 1),
       TRY_TO_NUMBER(SPLIT_PART(ch.CHANNEL, ' ', 1)), TRY_TO_NUMBER(ch.ARFCN),
       TRY_TO_NUMBER(REPLACE(SPLIT_PART(ch.CENTRE, ' ', 1), ',', '.'), 9, 2),
       ch.ANTENNA, e.MANUFACTURER, ch.ON_AIR, up.SITE_ID IS NOT NULL
FROM SID_ANALYTICS.RESOURCE.EQUIPMENT e
JOIN SID_ANALYTICS.RESOURCE.PHYSICAL_RESOURCE_SPEC sp ON sp.PHYSICAL_RESOURCE_SPEC_ID = e.PHYSICAL_RESOURCE_SPEC_ID AND sp.ID IN ('RS-CELL_4G', 'RS-CELL_5G')
JOIN SID_CORE.COMMON.PLACE_PHYSICAL_RESOURCE_ASSOC pa ON pa.PHYSICAL_RESOURCE_ID = e.EQUIPMENT_ID AND pa.PLACE_ROLE = 'Instalado no site'
JOIN ch ON ch.CELL_ID = e.EQUIPMENT_ID
LEFT JOIN up ON up.SITE_ID = pa.PLACE_ID AND up.BAND = SPLIT_PART(ch.BAND_TEXT, ' ', 1) AND up.D = ch.ON_AIR;

-- -----------------------------------------------------------------------------
-- FCT_CELL_DAY: one row per cell and day, the daily KPIs (MetricMeasure of the KPIs
-- KPI-RAN-*, period P1D) side by side.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY (
    CELL_ID            NUMBER(38,0) NOT NULL COMMENT 'Cell measured',
    KPI_DATE           DATE         NOT NULL COMMENT 'Day measured',
    MONTH_START        DATE         COMMENT 'Month of the day; NULL before the reporting calendar starts',
    AVAILABILITY_PCT   NUMBER(7,3)  COMMENT 'Availability (%): unplanned downtime only; planned works are excluded, as SLAs exclude them',
    DROP_RATE_PCT      NUMBER(7,3)  COMMENT 'VoLTE call drops (LTE) or session drops (NR), % of ended connections; NULL when the cell was down all day',
    DL_THROUGHPUT_MBPS NUMBER(8,1)  COMMENT 'Average downlink throughput per active user (Mbit/s); NULL when the cell was down all day',
    PRB_PCT            NUMBER(5,1)  COMMENT 'Downlink PRB occupation in the busiest hour of the day (%)',
    TRAFFIC_GB         NUMBER(12,2) COMMENT 'Data carried by the cell in the day (GB), subscribers, roamers and crowds',
    IS_CONGESTED       BOOLEAN      NOT NULL COMMENT 'TRUE when the busy-hour PRB passed 80%, the planning threshold',
    IS_DOWN_ALL_DAY    BOOLEAN      NOT NULL COMMENT 'TRUE when the cell was unavailable the whole day',
    CONSTRAINT PK_FCT_CELL_DAY PRIMARY KEY (CELL_ID, KPI_DATE) RELY
) COMMENT = 'Daily radio KPIs per cell (MetricMeasure): availability, drops, throughput, busy-hour PRB and traffic'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), kpi AS (
    SELECT d.METRIC_DEF_MEASURE_ID, k.ID AS KPI
    FROM SID_ANALYTICS.COMMON.METRIC_DEF_MEASURE d
    JOIN SID_ANALYTICS.COMMON.METRIC_DEFINITION k ON k.METRIC_DEFINITION_ID = d.METRIC_DEFINITION_ID
    WHERE d.CAPTURE_PERIOD = 'P1D' AND k.ID LIKE 'KPI-RAN-%'
), g AS (
    SELECT METRIC_MEASURE_GROUP_ID, LEFT(MEASURE_DATE_TIME, 10)::DATE AS D
    FROM SID_CORE.COMMON.METRIC_MEASURE_GROUP WHERE NAME LIKE 'KPI diários de célula rádio - %'
), v AS (
    SELECT m.ROOT_ENTITY_ID AS CELL_ID, g.D,
           MAX(IFF(kpi.KPI = 'KPI-RAN-DISP', m.VALUE::FLOAT, NULL)) AS AV,
           MAX(IFF(kpi.KPI = 'KPI-RAN-QUEDAS', m.VALUE::FLOAT, NULL)) AS DR,
           MAX(IFF(kpi.KPI = 'KPI-RAN-DEBITO', m.VALUE::FLOAT, NULL)) AS TP,
           MAX(IFF(kpi.KPI = 'KPI-RAN-PRB', m.VALUE::FLOAT, NULL)) AS PRB,
           MAX(IFF(kpi.KPI = 'KPI-RAN-TRAFEGO', m.VALUE::FLOAT, NULL)) AS GB
    FROM SID_CORE.COMMON.METRIC_MEASURE m
    JOIN kpi ON kpi.METRIC_DEF_MEASURE_ID = m.METRIC_DEF_MEASURE_ID
    JOIN g ON g.METRIC_MEASURE_GROUP_ID = m.METRIC_MEASURE_GROUP_ID
    GROUP BY 1, 2
)
SELECT v.CELL_ID, v.D, IFF(DATE_TRUNC(month, v.D) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, v.D)::DATE, NULL),
       v.AV, v.DR, v.TP, v.PRB, v.GB, COALESCE(v.PRB > lim.PRB, FALSE), COALESCE(v.AV = 0, FALSE)
FROM v CROSS JOIN cal
-- The planning limit is the capacity-planning rule of the KPI (its least severe threshold).
CROSS JOIN (SELECT LIMIT_VALUE AS PRB FROM SID_ANALYTICS.SEMANTIC.DIM_THRESHOLD_RULE
            WHERE KPI_CODE = 'KPI-RAN-PRB' AND MEASURE_PERIOD = 'P1D' AND IS_LEAST_SEVERE) lim;

-- -----------------------------------------------------------------------------
-- FCT_CELL_HOUR: one row per cell and hour of 28-29 April 2025, the blackout and the day
-- after (the hourly KPIs kept, MetricMeasure of the KPIs KPI-RAN-*, period PT1H).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CELL_HOUR (
    CELL_ID          NUMBER(38,0)  NOT NULL COMMENT 'Cell measured',
    KPI_HOUR         TIMESTAMP_NTZ NOT NULL COMMENT 'Start of the hour measured, Lisbon time',
    KPI_DATE         DATE          NOT NULL COMMENT 'Day of the hour',
    MONTH_START      DATE          COMMENT 'Month of the hour; NULL before the reporting calendar starts',
    HOUR_OF_DAY      NUMBER(2,0)   NOT NULL COMMENT 'Hour of the day (0 to 23)',
    AVAILABILITY_PCT NUMBER(7,2)   COMMENT 'Share of the hour the cell was available (%)',
    DROP_RATE_PCT    NUMBER(7,3)   COMMENT 'VoLTE call drops (LTE) or session drops (NR), % of ended connections; NULL when the cell was down the whole hour',
    TRAFFIC_GB       NUMBER(12,3)  COMMENT 'Data carried by the cell in the hour (GB)',
    IS_DOWN          BOOLEAN       NOT NULL COMMENT 'TRUE when the cell was unavailable the whole hour',
    CONSTRAINT PK_FCT_CELL_HOUR PRIMARY KEY (CELL_ID, KPI_HOUR) RELY
) COMMENT = 'Hourly radio KPIs per cell on 28-29 April 2025 (MetricMeasure): availability, drops and traffic through the blackout'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), kpi AS (
    SELECT d.METRIC_DEF_MEASURE_ID, k.ID AS KPI
    FROM SID_ANALYTICS.COMMON.METRIC_DEF_MEASURE d
    JOIN SID_ANALYTICS.COMMON.METRIC_DEFINITION k ON k.METRIC_DEFINITION_ID = d.METRIC_DEFINITION_ID
    WHERE d.CAPTURE_PERIOD = 'PT1H' AND k.ID LIKE 'KPI-RAN-%'
), g AS (
    SELECT METRIC_MEASURE_GROUP_ID, TRY_TO_TIMESTAMP_NTZ(MEASURE_DATE_TIME, 'YYYY-MM-DD"T"HH24:MI:SS') AS H
    FROM SID_CORE.COMMON.METRIC_MEASURE_GROUP WHERE NAME LIKE 'KPI horários de célula rádio - %'
), v AS (
    SELECT m.ROOT_ENTITY_ID AS CELL_ID, g.H,
           MAX(IFF(kpi.KPI = 'KPI-RAN-DISP', m.VALUE::FLOAT, NULL)) AS AV,
           MAX(IFF(kpi.KPI = 'KPI-RAN-QUEDAS', m.VALUE::FLOAT, NULL)) AS DR,
           MAX(IFF(kpi.KPI = 'KPI-RAN-TRAFEGO', m.VALUE::FLOAT, NULL)) AS GB
    FROM SID_CORE.COMMON.METRIC_MEASURE m
    JOIN kpi ON kpi.METRIC_DEF_MEASURE_ID = m.METRIC_DEF_MEASURE_ID
    JOIN g ON g.METRIC_MEASURE_GROUP_ID = m.METRIC_MEASURE_GROUP_ID
    GROUP BY 1, 2
)
SELECT v.CELL_ID, v.H, v.H::DATE, IFF(DATE_TRUNC(month, v.H) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, v.H)::DATE, NULL),
       HOUR(v.H), v.AV, v.DR, v.GB, COALESCE(v.AV = 0, FALSE)
FROM v CROSS JOIN cal;

-- -----------------------------------------------------------------------------
-- FCT_OLT_DAY: one row per OLT and day, the daily KPIs (MetricMeasure of the KPIs
-- KPI-OLT-*, period P1D) side by side, and whether its software was upgraded that night.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_OLT_DAY (
    OLT_ID             NUMBER(38,0) NOT NULL COMMENT 'OLT measured',
    KPI_DATE           DATE         NOT NULL COMMENT 'Day measured',
    MONTH_START        DATE         COMMENT 'Month of the day; NULL before the reporting calendar starts',
    AVAILABILITY_PCT   NUMBER(7,3)  COMMENT 'Availability of the OLT (%): unplanned downtime only; its software nights are planned and excluded',
    PON_PEAK_PCT       NUMBER(5,1)  COMMENT 'Busy-hour traffic of its most loaded PON tree over the port capacity (GPON 2.488 Gbit/s, plus 9.953 with XGS-PON) (%)',
    LATENCY_MS         NUMBER(7,2)  COMMENT 'Average round trip to the broadband network gateway (TWAMP probes), ms',
    ONTS_ONLINE        NUMBER(9,0)  COMMENT 'Average customer ONTs online',
    IS_DEGRADED        BOOLEAN      NOT NULL COMMENT 'TRUE when availability was under 99.9% (the NOC''s major threshold)',
    HAD_SOFTWARE_NIGHT BOOLEAN      NOT NULL COMMENT 'TRUE when the OLT''s software was upgraded that night (a planned OLT software work)',
    CONSTRAINT PK_FCT_OLT_DAY PRIMARY KEY (OLT_ID, KPI_DATE) RELY
) COMMENT = 'Daily fibre KPIs per OLT (MetricMeasure): availability, PON peak load, latency and ONTs online'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), kpi AS (
    SELECT d.METRIC_DEF_MEASURE_ID, k.ID AS KPI
    FROM SID_ANALYTICS.COMMON.METRIC_DEF_MEASURE d
    JOIN SID_ANALYTICS.COMMON.METRIC_DEFINITION k ON k.METRIC_DEFINITION_ID = d.METRIC_DEFINITION_ID
    WHERE d.CAPTURE_PERIOD = 'P1D' AND k.ID LIKE 'KPI-OLT-%'
), g AS (
    SELECT METRIC_MEASURE_GROUP_ID, LEFT(MEASURE_DATE_TIME, 10)::DATE AS D
    FROM SID_CORE.COMMON.METRIC_MEASURE_GROUP WHERE NAME LIKE 'KPI diários de OLT GPON - %'
), v AS (
    SELECT m.ROOT_ENTITY_ID AS OLT_ID, g.D,
           MAX(IFF(kpi.KPI = 'KPI-OLT-DISP', m.VALUE::FLOAT, NULL)) AS AV,
           MAX(IFF(kpi.KPI = 'KPI-OLT-PON', m.VALUE::FLOAT, NULL)) AS PON,
           MAX(IFF(kpi.KPI = 'KPI-OLT-LAT', m.VALUE::FLOAT, NULL)) AS LAT,
           MAX(IFF(kpi.KPI = 'KPI-OLT-ONT', m.VALUE::FLOAT, NULL)) AS ONT
    FROM SID_CORE.COMMON.METRIC_MEASURE m
    JOIN kpi ON kpi.METRIC_DEF_MEASURE_ID = m.METRIC_DEF_MEASURE_ID
    JOIN g ON g.METRIC_MEASURE_GROUP_ID = m.METRIC_MEASURE_GROUP_ID
    GROUP BY 1, 2
), sw AS (
    -- The nights of the OLT's software works (the work order item is the OLT).
    SELECT DISTINCT bii.RESOURCE_ID AS OLT_ID, w.START_DATE::DATE AS D
    FROM SID_ANALYTICS.COMMON.WORK_ORDER w
    JOIN SID_CORE.COMMON.WORK_ORDER_ITEM it ON it.WORK_ORDER_ID = w.WORK_ORDER_ID
    JOIN SID_CORE.COMMON.BUSINESS_INTERACTION_ITEM bii ON bii.BUSINESS_INTERACTION_ITEM_ID = it.WORK_ORDER_ITEM_ID
     AND bii.ACTION = 'Atualização de software do OLT'
)
SELECT v.OLT_ID, v.D, IFF(DATE_TRUNC(month, v.D) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, v.D)::DATE, NULL),
       v.AV, v.PON, v.LAT, v.ONT, COALESCE(v.AV < lim.AV, FALSE), sw.OLT_ID IS NOT NULL
FROM v CROSS JOIN cal
CROSS JOIN (SELECT LIMIT_VALUE AS AV FROM SID_ANALYTICS.SEMANTIC.DIM_THRESHOLD_RULE
            WHERE KPI_CODE = 'KPI-OLT-DISP' AND MEASURE_PERIOD = 'P1D' AND IS_LEAST_SEVERE) lim
LEFT JOIN sw ON sw.OLT_ID = v.OLT_ID AND sw.D = v.D;

-- -----------------------------------------------------------------------------
-- FCT_BACKHAUL_DAY: one row per radio site's backhaul link and day: the busy-hour
-- utilisation and throughput (MetricMeasure of the KPIs KPI-BH-*), with the capacity the
-- link had that day (its step: ResourceCharacteristicValue 'Capacidade' and its validity).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_DAY (
    SITE_ID           NUMBER(38,0) NOT NULL COMMENT 'Radio site the link connects to its central office (one link per site)',
    LINK_ID           NUMBER(38,0) NOT NULL COMMENT 'SID PhysicalLink ID of the backhaul link',
    KPI_DATE          DATE         NOT NULL COMMENT 'Day measured',
    MONTH_START       DATE         COMMENT 'Month of the day; NULL before the reporting calendar starts',
    MEDIUM            VARCHAR      NOT NULL COMMENT 'Fibra or Feixe hertziano',
    CAPACITY_MBPS     NUMBER(6,0)  COMMENT 'Capacity of the link that day (Mbit/s): its fibre port or microwave channel',
    UTILISATION_PCT   NUMBER(5,1)  COMMENT 'Busy-hour throughput over capacity (%); 100 when the link ran full',
    THROUGHPUT_MBPS   NUMBER(9,1)  COMMENT 'Throughput carried in the busiest hour of the day (Mbit/s)',
    IS_OVER_THRESHOLD BOOLEAN      NOT NULL COMMENT 'TRUE when the busy-hour utilisation passed 70%, the upgrade threshold',
    IS_SATURATED      BOOLEAN      NOT NULL COMMENT 'TRUE when the link ran full (100%) in the busy hour',
    CONSTRAINT PK_FCT_BACKHAUL_DAY PRIMARY KEY (SITE_ID, KPI_DATE) RELY
) COMMENT = 'Daily backhaul KPIs per radio site (MetricMeasure): busy-hour utilisation, throughput and the link''s capacity'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), kpi AS (
    SELECT d.METRIC_DEF_MEASURE_ID, k.ID AS KPI
    FROM SID_ANALYTICS.COMMON.METRIC_DEF_MEASURE d
    JOIN SID_ANALYTICS.COMMON.METRIC_DEFINITION k ON k.METRIC_DEFINITION_ID = d.METRIC_DEFINITION_ID
    WHERE d.CAPTURE_PERIOD = 'P1D' AND k.ID LIKE 'KPI-BH-%'
), g AS (
    SELECT METRIC_MEASURE_GROUP_ID, LEFT(MEASURE_DATE_TIME, 10)::DATE AS D
    FROM SID_CORE.COMMON.METRIC_MEASURE_GROUP WHERE NAME LIKE 'KPI diários de backhaul - %'
), v AS (
    SELECT m.ROOT_ENTITY_ID AS LINK_ID, g.D,
           MAX(IFF(kpi.KPI = 'KPI-BH-OCUP', m.VALUE::FLOAT, NULL)) AS UTIL,
           MAX(IFF(kpi.KPI = 'KPI-BH-DEBITO', m.VALUE::FLOAT, NULL)) AS MBPS
    FROM SID_CORE.COMMON.METRIC_MEASURE m
    JOIN kpi ON kpi.METRIC_DEF_MEASURE_ID = m.METRIC_DEF_MEASURE_ID
    JOIN g ON g.METRIC_MEASURE_GROUP_ID = m.METRIC_MEASURE_GROUP_ID
    GROUP BY 1, 2
), cap AS (
    -- Each step of the link's capacity, from the day it went live.
    SELECT rcv.RESOURCE_ID AS LINK_ID, cv.VALID_FOR_START_DATE_TIME::DATE AS FROM_D, cv.VALID_FOR_END_DATE_TIME::DATE AS TO_D,
           TRY_TO_NUMBER(SPLIT_PART(cv.VALUE, ' ', 1)) * IFF(cv.VALUE LIKE '% Gbit/s', 1000, 1) AS MBPS
    FROM SID_CORE.RESOURCE.RESOURCE_CHARACTERISTIC_VALUE rcv
    JOIN SID_CORE.COMMON.CHARACTERISTIC_VALUE cv ON cv.CHARACTERISTIC_VALUE_ID = rcv.RESOURCE_CHARACTERISTIC_VALUE_ID
    JOIN SID_CORE.COMMON.CHARACTERISTIC_SPECIFICATION cs ON cs.CHARACTERISTIC_SPECIFICATION_ID = rcv.RESOURCE_SPEC_CHARACTERISTIC_ID AND cs.NAME = 'Capacidade'
)
SELECT s.SITE_ID, v.LINK_ID, v.D, IFF(DATE_TRUNC(month, v.D) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, v.D)::DATE, NULL),
       s.BACKHAUL, cap.MBPS, v.UTIL, v.MBPS, COALESCE(v.UTIL > lim.UTIL, FALSE), COALESCE(v.UTIL >= 100, FALSE)
FROM v
CROSS JOIN cal
CROSS JOIN (SELECT LIMIT_VALUE AS UTIL FROM SID_ANALYTICS.SEMANTIC.DIM_THRESHOLD_RULE
            WHERE KPI_CODE = 'KPI-BH-OCUP' AND MEASURE_PERIOD = 'P1D' AND IS_LEAST_SEVERE) lim
JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE s ON s.BACKHAUL_LINK_ID = v.LINK_ID
LEFT JOIN cap ON cap.LINK_ID = v.LINK_ID AND v.D >= cap.FROM_D AND v.D < COALESCE(cap.TO_D, '9999-12-31'::DATE);

-- -----------------------------------------------------------------------------
-- FCT_SITE_MONTH: one row per radio site and month, the bands on air on the snapshot date.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SITE_MONTH (
    SITE_ID       NUMBER(38,0) NOT NULL,
    MONTH_START   DATE         NOT NULL,
    SNAPSHOT_DATE DATE         NOT NULL COMMENT 'Day of the month-end snapshot (DIM_MONTH)',
    IS_ON_AIR     BOOLEAN      NOT NULL COMMENT 'TRUE when the site was in service on the snapshot date',
    CELLS_ON_AIR  NUMBER(4,0)  NOT NULL COMMENT 'Cells on air on the snapshot date',
    HAS_4G        BOOLEAN      NOT NULL COMMENT 'An LTE cell on air on the snapshot date',
    HAS_5G        BOOLEAN      NOT NULL COMMENT 'An NR cell (700 MHz or 3.6 GHz) on air on the snapshot date',
    HAS_N78       BOOLEAN      NOT NULL COMMENT '3.6 GHz NR (n78) on air on the snapshot date',
    HAS_N28       BOOLEAN      NOT NULL COMMENT '700 MHz NR (n28) on air on the snapshot date',
    HAS_B1        BOOLEAN      NOT NULL COMMENT '2100 MHz LTE (B1, a capacity upgrade) on air on the snapshot date',
    HAS_B7        BOOLEAN      NOT NULL COMMENT '2600 MHz LTE (B7, a capacity upgrade) on air on the snapshot date',
    CONSTRAINT PK_FCT_SITE_MONTH PRIMARY KEY (SITE_ID, MONTH_START) RELY
) COMMENT = 'Month-end snapshot of each radio site: the technologies and bands on air'
AS
SELECT s.SITE_ID, m.MONTH_START, m.SNAPSHOT_DATE, COALESCE(s.IN_SERVICE_DATE <= m.SNAPSHOT_DATE, FALSE),
       COUNT_IF(c.ON_AIR_DATE <= m.SNAPSHOT_DATE),
       COALESCE(BOOLOR_AGG(c.TECHNOLOGY = '4G' AND c.ON_AIR_DATE <= m.SNAPSHOT_DATE), FALSE),
       COALESCE(BOOLOR_AGG(c.TECHNOLOGY = '5G' AND c.ON_AIR_DATE <= m.SNAPSHOT_DATE), FALSE),
       COALESCE(BOOLOR_AGG(c.BAND = 'n78' AND c.ON_AIR_DATE <= m.SNAPSHOT_DATE), FALSE),
       COALESCE(BOOLOR_AGG(c.BAND = 'n28' AND c.ON_AIR_DATE <= m.SNAPSHOT_DATE), FALSE),
       COALESCE(BOOLOR_AGG(c.BAND = 'B1' AND c.ON_AIR_DATE <= m.SNAPSHOT_DATE), FALSE),
       COALESCE(BOOLOR_AGG(c.BAND = 'B7' AND c.ON_AIR_DATE <= m.SNAPSHOT_DATE), FALSE)
FROM SID_ANALYTICS.SEMANTIC.DIM_SITE s
CROSS JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH m
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CELL c ON c.SITE_ID = s.SITE_ID
GROUP BY s.SITE_ID, m.MONTH_START, m.SNAPSHOT_DATE, s.IN_SERVICE_DATE;

-- -----------------------------------------------------------------------------
-- FCT_NETWORK_ALARM: one row per network alarm (ResourceAlarm, X.733). The detector is a
-- cell (the affected one, or the site's first LTE cell for site-wide alarms), an OLT (its
-- software nights; the alarm's site is the OLT's central office) or a site's backhaul link
-- (its upgrade nights).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_NETWORK_ALARM (
    ALARM_ID             NUMBER(38,0)  NOT NULL COMMENT 'SID ResourceAlarm ID',
    ALARM_NUMBER         VARCHAR       NOT NULL COMMENT 'Alarm ID, e.g. ALM-20251022-115979',
    SITE_ID              NUMBER(38,0)  NOT NULL COMMENT 'Radio site of the detector: the cell''s, the OLT''s central office, or the site the backhaul link serves',
    DETECTOR_KIND        VARCHAR       NOT NULL COMMENT 'Célula, OLT or Ligação de backhaul',
    DETECTOR_CODE        VARCHAR       NOT NULL COMMENT 'Cell name, OLT code or backhaul link code that raised the alarm',
    DETECTOR_CELL        VARCHAR       COMMENT 'Cell that raised the alarm (the site''s first LTE cell for site-wide alarms); NULL for OLT and backhaul alarms',
    RAISED_TS            TIMESTAMP_NTZ NOT NULL COMMENT 'Raised, Lisbon time',
    CLEARED_TS           TIMESTAMP_NTZ COMMENT 'Cleared, Lisbon time',
    RAISED_DATE          DATE          NOT NULL,
    RAISED_MONTH         DATE          COMMENT 'Month raised; NULL before the reporting calendar starts',
    RAISED_HOUR          NUMBER(2,0)   NOT NULL COMMENT 'Hour of the day raised (0 to 23)',
    DURATION_MINUTES     NUMBER(9,0)   COMMENT 'Minutes from raised to cleared',
    IS_PLANNED           BOOLEAN       NOT NULL COMMENT 'TRUE for planned works (plannedOutageIndication), in the 00:00-06:00 window',
    SEVERITY             VARCHAR       COMMENT 'critical, major, minor or warning (X.733 perceived severity)',
    PROBABLE_CAUSE       VARCHAR       COMMENT 'X.733 probable cause, e.g. powerProblem, lossOfSignal, unavailable, timingProblem',
    SPECIFIC_PROBLEM     VARCHAR       COMMENT 'The specific problem, e.g. Falha de alimentação AC, Trabalho programado: ...',
    ALARM_TYPE           VARCHAR       COMMENT 'X.733 event type, e.g. equipmentAlarm, communicationsAlarm',
    IS_SERVICE_AFFECTING BOOLEAN       COMMENT 'TRUE when the alarm affects service',
    IS_POWER_FAILURE     BOOLEAN       NOT NULL COMMENT 'TRUE for mains power failures (Falha de alimentação)',
    EVENT                VARCHAR       COMMENT 'Real event behind the alarm: Apagão ibérico de 28/04/2025, a storm (Tempestade Kristin ...) or a fire; NULL otherwise',
    EVENT_KIND           VARCHAR       COMMENT 'Apagão, Tempestade or Incêndio',
    MANAGED_OBJECT_CLASS VARCHAR       COMMENT 'EUtranCellFDD, NRCellDU, PowerSystem, Cabinet, OLT or TransportLink',
    ESCALATION_LEVEL     NUMBER(2,0)   COMMENT '0 none, 1 critical alarm open over 2 hours, 2 blackout',
    CONSTRAINT PK_FCT_NETWORK_ALARM PRIMARY KEY (ALARM_ID) RELY
) COMMENT = 'Network alarms (ResourceAlarm) with their site, cause, planned flag and the real event behind them'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
)
SELECT a.RESOURCE_ALARM_ID, a.ALARM_ID, COALESCE(c.SITE_ID, o.CO_SITE_ID, b.SITE_ID),
       CASE WHEN c.CELL_ID IS NOT NULL THEN 'Célula' WHEN o.OLT_ID IS NOT NULL THEN 'OLT' WHEN b.SITE_ID IS NOT NULL THEN 'Ligação de backhaul' END,
       COALESCE(c.CELL_NAME, o.OLT_CODE, b.BACKHAUL_CODE), c.CELL_NAME, a.ALARM_RAISED_TIME, a.ALARM_CLEARED_TIME, a.ALARM_RAISED_TIME::DATE,
       IFF(DATE_TRUNC(month, a.ALARM_RAISED_TIME) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, a.ALARM_RAISED_TIME)::DATE, NULL),
       HOUR(a.ALARM_RAISED_TIME), DATEDIFF(minute, a.ALARM_RAISED_TIME, a.ALARM_CLEARED_TIME), a.PLANNED_OUTAGE_INDICATION = 'Sim',
       a.PERCEIVED_SEVERITY, a.PROBABLE_CAUSE, a.SPECIFIC_PROBLEM, a.ALARM_TYPE, a.SERVICE_AFFECTING = 'Sim',
       COALESCE(a.SPECIFIC_PROBLEM LIKE 'Falha de alimentação%', FALSE),
       CASE WHEN a.ADDITIONAL_TEXT LIKE 'Apagão ibérico%' OR a.ADDITIONAL_TEXT LIKE '% - danos de vento e chuva na rede'
                 OR a.ADDITIONAL_TEXT LIKE '% - fogo na área do site' THEN SPLIT_PART(a.ADDITIONAL_TEXT, ' - ', 1) END,
       CASE WHEN a.ADDITIONAL_TEXT LIKE 'Apagão ibérico%' THEN 'Apagão' WHEN a.ADDITIONAL_TEXT LIKE '% - danos de vento e chuva na rede' THEN 'Tempestade'
            WHEN a.ADDITIONAL_TEXT LIKE '% - fogo na área do site' THEN 'Incêndio' END,
       a.MANAGED_OBJECT_CLASS, a.ALARM_ESCALATION
FROM SID_CORE.COMMON.RESOURCE_ALARM a
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CELL c ON c.CELL_ID = a.ALARM_DETECTOR_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_OLT o ON o.OLT_ID = a.ALARM_DETECTOR_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE b ON b.BACKHAUL_LINK_ID = a.ALARM_DETECTOR_ID
CROSS JOIN cal;

-- -----------------------------------------------------------------------------
-- FCT_NETWORK_WORK_ORDER: one row per network work order (WorkOrder 'OTR-'): planned works
-- on the radio sites, their backhaul, the OLTs and the fibre plant, cable diversions for
-- third-party road works, and cable repairs after storms and fires, with the notices sent
-- before plant works and, for capacity and backhaul upgrades, the capacity alert behind
-- them (the work order references it) and the load before and after.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_NETWORK_WORK_ORDER (
    WORK_ORDER_ID      NUMBER(38,0)  NOT NULL COMMENT 'SID WorkOrder ID',
    WORK_ORDER_NUMBER  VARCHAR       NOT NULL COMMENT 'Work order number, e.g. OTR-77966',
    WORK_DOMAIN        VARCHAR       NOT NULL COMMENT 'Rede rádio or Rede de fibra',
    WORK_KIND          VARCHAR       NOT NULL COMMENT 'Ativação de capacidade, Ampliação do backhaul, Atualização de software, Manutenção preventiva (radio); Intervenção no armário de rua, Instalação de placa XGS-PON, Atualização de software do OLT, Desvio de cabo por obras de terceiros or Reparação de cabo (fibre)',
    DESCRIPTION        VARCHAR       COMMENT 'What was done, e.g. Ativação de portadora LTE 2100 MHz (B1)',
    IS_PLANNED         BOOLEAN       NOT NULL COMMENT 'TRUE for planned works (night window, 00:00-06:00); FALSE for repairs after a cut',
    CAPACITY_BAND      VARCHAR       COMMENT 'Band a capacity work added: B1, B7 or n78',
    REPAIR_EVENT       VARCHAR       COMMENT 'Storm or fire a cable repair followed, e.g. Tempestade Kristin',
    DISTRICT           VARCHAR       NOT NULL COMMENT 'District worked in (the site''s for radio works; the plant area''s, from the work order, for fibre works)',
    SITE_ID            NUMBER(38,0)  COMMENT 'Radio site worked on',
    SITE_CODE          VARCHAR       COMMENT 'Radio site code',
    RESOURCE_ID        NUMBER(38,0)  COMMENT 'Resource worked on (WorkOrderItem.resource)',
    RESOURCE_CODE      VARCHAR       COMMENT 'Site cabinet, backhaul link, street cabinet, OLT card, OLT or cable worked on, e.g. ARM-1304-0019, BH-LIS091 or CB-CTO-1012-000313',
    CREW               VARCHAR       COMMENT 'SnowTelco (network operations) or the regional contractor',
    IS_CONTRACTOR      BOOLEAN       COMMENT 'TRUE when a contractor did the work',
    START_TS           TIMESTAMP_NTZ NOT NULL COMMENT 'Start, Lisbon time (for a repair, when the cable was cut)',
    END_TS             TIMESTAMP_NTZ COMMENT 'End, Lisbon time; NULL while open',
    WORK_DATE          DATE          NOT NULL,
    WORK_MONTH         DATE          COMMENT 'Month started; NULL before the reporting calendar starts',
    DURATION_MINUTES   NUMBER(9,0)   COMMENT 'Minutes from start to end',
    STATUS             VARCHAR       COMMENT 'Concluída or Em curso',
    CUSTOMERS_NOTIFIED NUMBER(9,0)   NOT NULL COMMENT 'Notices of the work sent to customers (one per customer)',
    NOTICES_BY_SMS     NUMBER(9,0)   NOT NULL COMMENT 'Notices sent by SMS (persons)',
    NOTICES_BY_EMAIL   NUMBER(9,0)   NOT NULL COMMENT 'Notices sent by e-mail (organisations)',
    NOTICE_DAYS_TOTAL  NUMBER(12,0)  NOT NULL COMMENT 'Days between each notice and the work, summed over the notices',
    PRB_BEFORE_30D     NUMBER(5,1)   COMMENT 'Capacity works: average busy-hour PRB of the site''s 800/1800 MHz cells in the 30 days before',
    PRB_AFTER_30D      NUMBER(5,1)   COMMENT 'Capacity works: the same in the 30 days from the go-live night',
    BH_UTIL_BEFORE_30D NUMBER(5,1)   COMMENT 'Backhaul upgrades: average busy-hour utilisation of the link in the 30 days before (%)',
    BH_UTIL_AFTER_30D  NUMBER(5,1)   COMMENT 'Backhaul upgrades: the same in the 30 days from the go-live night',
    ALERT_NUMBER       VARCHAR       COMMENT 'Capacity alert of the quarterly review that led to the upgrade, e.g. ALC-20250402-77',
    ALERT_DATE         DATE          COMMENT 'Day the capacity alert was raised (the first office day after the quarter reviewed)',
    ALERT_HOT_DAYS     NUMBER(3,0)   COMMENT 'Days over the threshold in the quarter reviewed, as the alert states (cells: sector-days with busy-hour PRB over 80%; backhaul: days over 70%)',
    DAYS_ALERT_TO_WORK NUMBER(4,0)   COMMENT 'Days from the capacity alert to the upgrade night',
    CONSTRAINT PK_FCT_NETWORK_WORK_ORDER PRIMARY KEY (WORK_ORDER_ID) RELY
) COMMENT = 'Network work orders (WorkOrder): planned works on sites, backhaul, OLTs and plant, diversions, cable repairs, notices, capacity alerts and relief'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), wo AS (
    SELECT w.WORK_ORDER_ID, w.ID, w.DESCRIPTION, w.START_DATE, w.END_DATE, w.STATUS, bii.ACTION, bii.RESOURCE_ID, rre.ID AS RESOURCE_CODE
    FROM SID_ANALYTICS.COMMON.WORK_ORDER w
    JOIN SID_CORE.COMMON.WORK_ORDER_ITEM it ON it.WORK_ORDER_ID = w.WORK_ORDER_ID
    JOIN SID_CORE.COMMON.BUSINESS_INTERACTION_ITEM bii ON bii.BUSINESS_INTERACTION_ITEM_ID = it.WORK_ORDER_ITEM_ID
    LEFT JOIN SID_ANALYTICS.COMMON.ROOT_ENTITY rre ON rre.ROOT_ENTITY_ID = bii.RESOURCE_ID
    WHERE w.ID LIKE 'OTR-%'
), site AS (
    SELECT pa.PHYSICAL_RESOURCE_ID AS RACK_ID, s.SITE_ID, s.SITE_CODE, s.DISTRICT
    FROM SID_CORE.COMMON.PLACE_PHYSICAL_RESOURCE_ASSOC pa
    JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE s ON s.SITE_ID = pa.PLACE_ID
    WHERE pa.PLACE_ROLE = 'Instalado no site'
), crew AS (
    SELECT p.WORK_ORDER_ID, ANY_VALUE(re.NAME) AS CREW, BOOLOR_AGG(re.NAME <> 'SnowTelco') AS IS_CONTRACTOR
    FROM SID_CORE.COMMON.PARTY_ROLE_INVOLVED_IN_WORK_ORDER p
    JOIN SID_ANALYTICS.COMMON.ROOT_ENTITY re ON re.ROOT_ENTITY_ID = p.PARTY_ROLE_ID
    GROUP BY 1
), notice AS (
    SELECT r.RELATED_BUSINESS_INTERACTION_ID AS WORK_ORDER_ID, COUNT(*) AS N,
           COUNT_IF(n.DESCRIPTION LIKE '%(SMS)') AS SMS, COUNT_IF(n.DESCRIPTION LIKE '%(E-mail)') AS EMAIL,
           SUM(DATEDIFF(day, n.START_DATE, w.START_DATE)) AS DAYS_TOTAL
    FROM SID_CORE.COMMON.BUSINESS_INTERACTION n
    JOIN SID_CORE.COMMON.BUSINESS_INTERACTION_TYPE t ON t.BUSINESS_INTERACTION_TYPE_ID = n.BUSINESS_INTERACTION_TYPE_ID
     AND t.NAME = 'Aviso de trabalhos programados'
    JOIN SID_CORE.COMMON.BUSINESS_INTERACTION_REFERENCES r ON r.BUSINESS_INTERACTION_ID = n.BUSINESS_INTERACTION_ID
    JOIN SID_CORE.COMMON.BUSINESS_INTERACTION w ON w.BUSINESS_INTERACTION_ID = r.RELATED_BUSINESS_INTERACTION_ID
    GROUP BY 1
), relief AS (
    -- The site's 800/1800 MHz cells, 30 days either side of the go-live night.
    SELECT wo.WORK_ORDER_ID,
           AVG(IFF(d.KPI_DATE < wo.START_DATE::DATE, d.PRB_PCT, NULL)) AS BEFORE_30D,
           AVG(IFF(d.KPI_DATE >= wo.START_DATE::DATE, d.PRB_PCT, NULL)) AS AFTER_30D
    FROM wo
    JOIN site s ON s.RACK_ID = wo.RESOURCE_ID
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CELL c ON c.SITE_ID = s.SITE_ID AND c.BAND IN ('B3', 'B20')
    JOIN SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY d ON d.CELL_ID = c.CELL_ID
     AND d.KPI_DATE BETWEEN DATEADD(day, -30, wo.START_DATE::DATE) AND DATEADD(day, 29, wo.START_DATE::DATE)
    WHERE wo.ACTION = 'Ativação de capacidade'
    GROUP BY 1
), bh_relief AS (
    -- Backhaul upgrades: the link's busy-hour utilisation 30 days either side of the go-live night.
    SELECT wo.WORK_ORDER_ID,
           AVG(IFF(d.KPI_DATE < wo.START_DATE::DATE, d.UTILISATION_PCT, NULL)) AS BEFORE_30D,
           AVG(IFF(d.KPI_DATE >= wo.START_DATE::DATE, d.UTILISATION_PCT, NULL)) AS AFTER_30D
    FROM wo
    JOIN SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_DAY d ON d.LINK_ID = wo.RESOURCE_ID
     AND d.KPI_DATE BETWEEN DATEADD(day, -30, wo.START_DATE::DATE) AND DATEADD(day, 29, wo.START_DATE::DATE)
    WHERE wo.ACTION = 'Ampliação do backhaul'
    GROUP BY 1
), alert AS (
    -- The capacity alert an upgrade's work order references.
    SELECT r.BUSINESS_INTERACTION_ID AS WORK_ORDER_ID, n.ID AS ALERT_NUMBER, n.START_DATE::DATE AS ALERT_DATE,
           TRY_TO_NUMBER(REGEXP_SUBSTR(n.DESCRIPTION, 'Revisão de capacidade: ([0-9]+) dias', 1, 1, 'e', 1)) AS HOT_DAYS
    FROM SID_ANALYTICS.COMMON.CONSEQUENCE_METRIC_NOTIFICATION n
    JOIN SID_CORE.COMMON.BUSINESS_INTERACTION_REFERENCES r ON r.RELATED_BUSINESS_INTERACTION_ID = n.CONSEQUENCE_METRIC_NOTIFICATION_ID
    WHERE n.ID LIKE 'ALC-%'
), x AS (
    SELECT wo.*, SPLIT_PART(wo.DESCRIPTION, ' | ', 1) AS WHAT,
           REGEXP_SUBSTR(SPLIT_PART(wo.DESCRIPTION, ' | ', 1), ' - (.+)$', 1, 1, 'e', 1) AS EVENT_LABEL
    FROM wo
)
SELECT x.WORK_ORDER_ID, x.ID,
       IFF(x.ACTION IN ('Ativação de capacidade', 'Ampliação do backhaul', 'Atualização de software', 'Manutenção preventiva'), 'Rede rádio', 'Rede de fibra'),
       x.ACTION, x.WHAT, x.DESCRIPTION LIKE '%trabalho programado%',
       CASE WHEN x.ACTION <> 'Ativação de capacidade' THEN NULL WHEN x.WHAT LIKE '%(B1)%' THEN 'B1' WHEN x.WHAT LIKE '%(B7)%' THEN 'B7'
            WHEN x.WHAT LIKE '%(n78)%' THEN 'n78' END,
       IFF(x.ACTION = 'Reparação de cabo', UPPER(LEFT(x.EVENT_LABEL, 1)) || SUBSTR(x.EVENT_LABEL, 2), NULL),
       COALESCE(s.DISTRICT, sb.DISTRICT, SPLIT_PART(x.DESCRIPTION, ' | ', 2)), COALESCE(s.SITE_ID, sb.SITE_ID), COALESCE(s.SITE_CODE, sb.SITE_CODE),
       x.RESOURCE_ID, x.RESOURCE_CODE, cr.CREW, cr.IS_CONTRACTOR,
       x.START_DATE, x.END_DATE, x.START_DATE::DATE,
       IFF(DATE_TRUNC(month, x.START_DATE) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, x.START_DATE)::DATE, NULL),
       DATEDIFF(minute, x.START_DATE, x.END_DATE), x.STATUS,
       COALESCE(n.N, 0), COALESCE(n.SMS, 0), COALESCE(n.EMAIL, 0), COALESCE(n.DAYS_TOTAL, 0),
       ROUND(r.BEFORE_30D, 1), ROUND(r.AFTER_30D, 1), ROUND(br.BEFORE_30D, 1), ROUND(br.AFTER_30D, 1),
       al.ALERT_NUMBER, al.ALERT_DATE, al.HOT_DAYS, DATEDIFF(day, al.ALERT_DATE, x.START_DATE::DATE)
FROM x
CROSS JOIN cal
LEFT JOIN site s ON s.RACK_ID = x.RESOURCE_ID
-- A backhaul upgrade's site: the one its link serves.
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE sb ON sb.BACKHAUL_LINK_ID = x.RESOURCE_ID
LEFT JOIN crew cr ON cr.WORK_ORDER_ID = x.WORK_ORDER_ID
LEFT JOIN notice n ON n.WORK_ORDER_ID = x.WORK_ORDER_ID
LEFT JOIN relief r ON r.WORK_ORDER_ID = x.WORK_ORDER_ID
LEFT JOIN bh_relief br ON br.WORK_ORDER_ID = x.WORK_ORDER_ID
LEFT JOIN alert al ON al.WORK_ORDER_ID = x.WORK_ORDER_ID;

-- -----------------------------------------------------------------------------
-- FCT_FIBRE_CABLE: one row per fibre cable of the passive plant (Cable): feeders from the
-- central office to a street cabinet, distribution cables from it to a termination box.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_FIBRE_CABLE (
    CABLE_ID             NUMBER(38,0) NOT NULL COMMENT 'SID Cable ID',
    CABLE_CODE           VARCHAR      NOT NULL COMMENT 'Cable code: CB- and the cabinet (feeder) or termination box (distribution)',
    CABLE_KIND           VARCHAR      NOT NULL COMMENT 'Alimentação (central office to street cabinet) or Distribuição (street cabinet to termination box)',
    CABINET_CODE         VARCHAR      NOT NULL COMMENT 'Street cabinet the cable starts or ends at, e.g. ARM-1317-0258',
    TERMINATION_BOX_CODE VARCHAR      COMMENT 'Termination box a distribution cable ends at, e.g. CTO-1317-015741',
    MEDIUM               VARCHAR      NOT NULL COMMENT 'Aéreo (poles), Subterrâneo (ducts) or Fachada (building facades)',
    INFRASTRUCTURE_OWNER VARCHAR      NOT NULL COMMENT 'Whose ducts or poles: MEO (ORAC) ducts, MEO (ORAP) poles, E-REDES poles, Própria or Proprietário do edifício',
    FIBRES               NUMBER(4,0)  COMMENT 'Fibres in the cable',
    LENGTH_M             NUMBER(9,0)  NOT NULL COMMENT 'Length in metres',
    BUILT_DATE           DATE         COMMENT 'Day installed',
    BUILT_YEAR           NUMBER(4,0)  COMMENT 'Year installed',
    OLT_CODE             VARCHAR      NOT NULL COMMENT 'OLT whose central-office rack the cabinet''s feeder lands on',
    MUNICIPALITY         VARCHAR      COMMENT 'Municipality of that central office',
    DISTRICT             VARCHAR      NOT NULL COMMENT 'District of that OLT',
    CABINET_LATITUDE     FLOAT        COMMENT 'Latitude of the street cabinet (its GeographicLocation, WGS84)',
    CABINET_LONGITUDE    FLOAT        COMMENT 'Longitude of the street cabinet',
    CONSTRAINT PK_FCT_FIBRE_CABLE PRIMARY KEY (CABLE_ID) RELY
) COMMENT = 'Passive fibre plant (Cable): feeder and distribution cables with medium, infrastructure owner, length and district'
AS
WITH c AS (
    SELECT cb.CABLE_ID, cb.ID, sp.ID AS SPEC, cb.DESCRIPTION, TRY_TO_NUMBER(SPLIT_PART(cb.CURRENT_LENGTH, ' ', 1)) AS LEN
    FROM SID_ANALYTICS.RESOURCE.CABLE cb
    JOIN SID_ANALYTICS.RESOURCE.PHYSICAL_RESOURCE_SPEC sp ON sp.PHYSICAL_RESOURCE_SPEC_ID = cb.PHYSICAL_RESOURCE_SPEC_ID
    WHERE sp.ID IN ('RS-CABO-ALIM', 'RS-CABO-DIST')
), ends AS (
    -- The hardware at each end (LinkHasHardware): street cabinet, central-office rack, termination box.
    SELECT h.PHYSICAL_LINK_ID AS CABLE_ID,
           MAX(IFF(rsp.ID = 'RS-ARM-ODN', h.HARDWARE_ID, NULL)) AS CABINET_ID,
           MAX(IFF(rsp.ID = 'RS-BAST-42U', h.HARDWARE_ID, NULL)) AS CO_RACK_ID,
           MAX(IFF(rsp.ID = 'RS-CTO-1X8', h.HARDWARE_ID, NULL)) AS BOX_ID
    FROM SID_CORE.RESOURCE.LINK_HAS_HARDWARE h
    JOIN SID_CORE.RESOURCE.PHYSICAL_RESOURCE pr ON pr.PHYSICAL_RESOURCE_ID = h.HARDWARE_ID
    JOIN SID_ANALYTICS.RESOURCE.PHYSICAL_RESOURCE_SPEC rsp ON rsp.PHYSICAL_RESOURCE_SPEC_ID = pr.PHYSICAL_RESOURCE_SPEC_ID
    WHERE rsp.ID IN ('RS-ARM-ODN', 'RS-BAST-42U', 'RS-CTO-1X8')
    GROUP BY 1
), cab_olt AS (
    -- Each street cabinet's OLT: the central-office rack its feeder lands on.
    SELECT e.CABINET_ID, o.OLT_CODE, o.MUNICIPALITY, o.DISTRICT
    FROM ends e JOIN c ON c.CABLE_ID = e.CABLE_ID AND c.SPEC = 'RS-CABO-ALIM'
    JOIN SID_ANALYTICS.SEMANTIC.DIM_OLT o ON o.CO_RACK_ID = e.CO_RACK_ID
), cab_loc AS (
    -- Where each street cabinet stands (GEOMETRY is 'POINT(longitude latitude)').
    SELECT pa.PHYSICAL_RESOURCE_ID AS CABINET_ID,
           TRY_TO_DOUBLE(SPLIT_PART(TRIM(REPLACE(REPLACE(gl.GEOMETRY, 'POINT(', ''), ')', '')), ' ', 2)) AS LAT,
           TRY_TO_DOUBLE(SPLIT_PART(TRIM(REPLACE(REPLACE(gl.GEOMETRY, 'POINT(', ''), ')', '')), ' ', 1)) AS LON
    FROM SID_CORE.COMMON.PLACE_PHYSICAL_RESOURCE_ASSOC pa
    JOIN SID_ANALYTICS.COMMON.GEOGRAPHIC_LOCATION gl ON gl.GEOGRAPHIC_LOCATION_ID = pa.PLACE_ID
    WHERE pa.PLACE_ROLE = 'Instalado na via pública'
)
SELECT c.CABLE_ID, c.ID, IFF(c.SPEC = 'RS-CABO-ALIM', 'Alimentação', 'Distribuição'), cab.ID, box.ID,
       SPLIT_PART(SPLIT_PART(c.DESCRIPTION, ' | ', 2), ' (', 1),
       REGEXP_SUBSTR(SPLIT_PART(c.DESCRIPTION, ' | ', 2), '\\((.*)\\)$', 1, 1, 'e', 1),
       TRY_TO_NUMBER(SPLIT_PART(c.DESCRIPTION, ' fibras', 1)), c.LEN,
       TRY_TO_DATE(REGEXP_SUBSTR(c.DESCRIPTION, 'instalado em ([0-9]{4}-[0-9]{2}-[0-9]{2})', 1, 1, 'e', 1)),
       YEAR(TRY_TO_DATE(REGEXP_SUBSTR(c.DESCRIPTION, 'instalado em ([0-9]{4}-[0-9]{2}-[0-9]{2})', 1, 1, 'e', 1))),
       co.OLT_CODE, co.MUNICIPALITY, co.DISTRICT, cl.LAT, cl.LON
FROM c
JOIN ends e ON e.CABLE_ID = c.CABLE_ID
JOIN cab_olt co ON co.CABINET_ID = e.CABINET_ID
LEFT JOIN cab_loc cl ON cl.CABINET_ID = e.CABINET_ID
LEFT JOIN SID_ANALYTICS.COMMON.ROOT_ENTITY cab ON cab.ROOT_ENTITY_ID = e.CABINET_ID
LEFT JOIN SID_ANALYTICS.COMMON.ROOT_ENTITY box ON box.ROOT_ENTITY_ID = e.BOX_ID;

-- -----------------------------------------------------------------------------
-- FCT_NETWORK_PROBLEM: one row per service problem: a radio site out of service, or a cut
-- of the fixed network (the fibre of an OLT area, or MEO's copper in a municipality).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_NETWORK_PROBLEM (
    PROBLEM_ID        NUMBER(38,0)  NOT NULL COMMENT 'SID ServiceProblem ID',
    PROBLEM_NUMBER    VARCHAR       NOT NULL COMMENT 'Problem identifier, e.g. SP-20260128-F2510',
    PROBLEM_KIND      VARCHAR       NOT NULL COMMENT 'Indisponibilidade de site or Corte de rede fixa',
    NETWORK           VARCHAR       NOT NULL COMMENT 'Rede rádio, Fibra or Cobre (MEO''s wholesale ADSL)',
    SITE_ID           NUMBER(38,0)  COMMENT 'Radio site out of service',
    SITE_CODE         VARCHAR,
    OLT_CODE          VARCHAR       COMMENT 'OLT area of a fibre cut',
    MUNICIPALITY      VARCHAR,
    DISTRICT          VARCHAR       NOT NULL,
    EVENT             VARCHAR       COMMENT 'Real event behind it, e.g. Tempestade Kristin, Apagão ibérico de 28/04/2025',
    EVENT_KIND        VARCHAR       COMMENT 'Apagão, Tempestade or Incêndio',
    REASON            VARCHAR       COMMENT 'Reason recorded on the problem',
    RAISED_TS         TIMESTAMP_NTZ NOT NULL COMMENT 'First cut or outage, Lisbon time',
    CLEARED_TS        TIMESTAMP_NTZ COMMENT 'Last access or the site back, Lisbon time',
    RAISED_DATE       DATE          NOT NULL,
    RAISED_MONTH      DATE          COMMENT 'Month raised; NULL before the reporting calendar starts',
    DURATION_HOURS    NUMBER(9,1)   COMMENT 'Hours from raised to cleared',
    IS_OPEN           BOOLEAN       NOT NULL COMMENT 'TRUE when still open at the end of the data',
    ACCESSES_AFFECTED NUMBER(9,0)   COMMENT 'Fixed accesses cut, or the mobile lines the site serves',
    CABLES_CUT        NUMBER(6,0)   COMMENT 'Fibre cables cut (PROBLEM_HAS_ROOT_CAUSE_RESOURCES)',
    FEEDER_CABLES_CUT NUMBER(6,0)   COMMENT 'Of them, feeder cables (each takes a whole street cabinet down)',
    TICKETS_LINKED    NUMBER(9,0)   NOT NULL COMMENT 'Customer trouble tickets linked to the problem',
    LATITUDE          FLOAT         COMMENT 'Where the problem is mapped: the radio site, or the central office of the cut''s OLT (MEO''s copper: of its municipality)',
    LONGITUDE         FLOAT         COMMENT 'Longitude of that place (WGS84)',
    H3_R7             VARCHAR       COMMENT 'H3 cell of that place at resolution 7 (about 5 km2)',
    CONSTRAINT PK_FCT_NETWORK_PROBLEM PRIMARY KEY (PROBLEM_ID) RELY
) COMMENT = 'Service problems (ServiceProblem): radio sites out of service and cuts of the fixed network, with event, cables and tickets'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), alarm_site AS (
    SELECT u.PROBLEM_ID, ANY_VALUE(a.SITE_ID) AS SITE_ID, ANY_VALUE(a.EVENT) AS EVENT, ANY_VALUE(a.EVENT_KIND) AS EVENT_KIND
    FROM SID_CORE.SERVICE.SERVICE_PROBLEM_HAS_UNDERLYING_ALARMS u
    JOIN SID_ANALYTICS.SEMANTIC.FCT_NETWORK_ALARM a ON a.ALARM_ID = u.UNDERLYING_ALARMS_ID
    GROUP BY 1
), cables AS (
    SELECT rc.PROBLEM2_ID AS PROBLEM_ID, COUNT(*) AS N, COUNT_IF(fc.CABLE_KIND = 'Alimentação') AS FEEDERS,
           ANY_VALUE(fc.DISTRICT) AS DISTRICT, ANY_VALUE(fc.OLT_CODE) AS OLT_CODE, ANY_VALUE(fc.MUNICIPALITY) AS MUNICIPALITY
    FROM SID_CORE.COMMON.PROBLEM_HAS_ROOT_CAUSE_RESOURCES rc
    JOIN SID_ANALYTICS.SEMANTIC.FCT_FIBRE_CABLE fc ON fc.CABLE_ID = rc.ROOT_CAUSE_RESOURCES_ID
    GROUP BY 1
), tickets AS (
    SELECT pt.PROBLEM_ID, COUNT(DISTINCT pt.ASSOCIATED_TROUBLE_TICKETS_ID) AS N, COUNT(DISTINCT dc.DISTRICT) AS DISTRICTS, ANY_VALUE(dc.DISTRICT) AS DISTRICT
    FROM SID_CORE.COMMON.PROBLEM_HAS_ASSOCIATED_TROUBLE_TICKET pt
    LEFT JOIN SID_ANALYTICS.COMMON.PARTY_INTERACTION_ROLE pir ON pir.BUSINESS_INTERACTION_ID = pt.ASSOCIATED_TROUBLE_TICKETS_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER dc ON dc.CUSTOMER_ID = pir.PARTY_ROLE_ID
    GROUP BY 1
), muni AS (
    -- Municipality names found in one district only (Calheta and Lagoa are in two).
    SELECT MUNICIPALITY, ANY_VALUE(DISTRICT) AS DISTRICT FROM SID_ANALYTICS.SEMANTIC.DIM_OLT
    GROUP BY 1 HAVING COUNT(DISTINCT DISTRICT) = 1
), base AS (
    SELECT p.SERVICE_PROBLEM_ID, p.PROBLEM_IDENTIFIER, p.CATEGORY, p.REASON, p.TIME_RAISED, p.TIME_CHANGED, p.ACTIVITY_STATUS,
           p.AFFECTED_SERVICE_NUMBER,
           CASE WHEN p.CATEGORY <> 'Corte de rede fixa' THEN 'Rede rádio' WHEN p.DESCRIPTION LIKE 'Rede de fibra%' THEN 'Fibra' ELSE 'Cobre' END AS NETWORK,
           SPLIT_PART(p.REASON, ': ', 2) AS CUT_LABEL,
           COALESCE(als.SITE_ID, sx.SITE_ID) AS SITE_ID,
           COALESCE(s.SITE_CODE, sx.SITE_CODE) AS SITE_CODE,
           COALESCE(s.MUNICIPALITY, sx.MUNICIPALITY, cb.MUNICIPALITY,
                    REGEXP_SUBSTR(p.DESCRIPTION, 'Rede de cobre da MEO em (.+) \\(acesso grossista', 1, 1, 'e', 1)) AS MUNICIPALITY,
           als.EVENT AS ALARM_EVENT, als.EVENT_KIND AS ALARM_EVENT_KIND, cb.OLT_CODE, cb.N AS CABLES, cb.FEEDERS, COALESCE(t.N, 0) AS TICKETS,
           COALESCE(s.DISTRICT, sx.DISTRICT, cb.DISTRICT, IFF(t.DISTRICTS = 1, t.DISTRICT, NULL)) AS DISTRICT_LINKED,
           COALESCE(s.LATITUDE, sx.LATITUDE) AS SITE_LAT, COALESCE(s.LONGITUDE, sx.LONGITUDE) AS SITE_LON, COALESCE(s.H3_R7, sx.H3_R7) AS SITE_H3_R7
    FROM SID_ANALYTICS.SERVICE.SERVICE_PROBLEM p
    LEFT JOIN alarm_site als ON als.PROBLEM_ID = p.SERVICE_PROBLEM_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE s ON s.SITE_ID = als.SITE_ID
    -- A site outage names its site ('Site PAR022 (Paredes) sem serviço ...'): used when no alarm is linked.
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE sx ON als.SITE_ID IS NULL AND p.CATEGORY <> 'Corte de rede fixa'
     AND sx.SITE_CODE = REGEXP_SUBSTR(p.DESCRIPTION, '^Site ([A-Z0-9]+) ', 1, 1, 'e', 1)
    LEFT JOIN cables cb ON cb.PROBLEM_ID = p.SERVICE_PROBLEM_ID
    LEFT JOIN tickets t ON t.PROBLEM_ID = p.SERVICE_PROBLEM_ID
    -- One row per site outage or cut: an event's major incident (Incidente maior, V5) is the parent of
    -- its problems (PROBLEM_HAS_UNDERLYING_PROBLEMS), so counting it too would count them twice.
    WHERE p.CATEGORY <> 'Incidente maior'
), named AS (
    SELECT b.*,
           CASE WHEN b.CATEGORY = 'Corte de rede fixa' THEN UPPER(LEFT(b.CUT_LABEL, 1)) || SUBSTR(b.CUT_LABEL, 2) ELSE b.ALARM_EVENT END AS EVENT,
           CASE WHEN b.CATEGORY <> 'Corte de rede fixa' THEN b.ALARM_EVENT_KIND WHEN LOWER(b.CUT_LABEL) LIKE 'incêndio%' THEN 'Incêndio' ELSE 'Tempestade' END AS EVENT_KIND,
           COALESCE(b.DISTRICT_LINKED, mu.DISTRICT) AS DISTRICT_KNOWN
    FROM base b LEFT JOIN muni mu ON mu.MUNICIPALITY = b.MUNICIPALITY
), event_district AS (
    SELECT DISTINCT EVENT, DISTRICT_KNOWN AS DISTRICT FROM named WHERE EVENT IS NOT NULL AND DISTRICT_KNOWN IS NOT NULL
), fill AS (
    -- The rest: the districts with that municipality name that the same event hit.
    SELECT n.SERVICE_PROBLEM_ID, ANY_VALUE(o.DISTRICT) AS DISTRICT, COUNT(DISTINCT o.DISTRICT) AS N
    FROM named n
    JOIN (SELECT DISTINCT MUNICIPALITY, DISTRICT FROM SID_ANALYTICS.SEMANTIC.DIM_OLT) o ON o.MUNICIPALITY = n.MUNICIPALITY
    JOIN event_district ed ON ed.EVENT = n.EVENT AND ed.DISTRICT = o.DISTRICT
    WHERE n.DISTRICT_KNOWN IS NULL
    GROUP BY 1
)
SELECT n.SERVICE_PROBLEM_ID, n.PROBLEM_IDENTIFIER, n.CATEGORY, n.NETWORK, n.SITE_ID, n.SITE_CODE, n.OLT_CODE, n.MUNICIPALITY,
       COALESCE(n.DISTRICT_KNOWN, IFF(f.N = 1, f.DISTRICT, NULL)), n.EVENT, n.EVENT_KIND, n.REASON, n.TIME_RAISED, n.TIME_CHANGED, n.TIME_RAISED::DATE,
       IFF(DATE_TRUNC(month, n.TIME_RAISED) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, n.TIME_RAISED)::DATE, NULL),
       ROUND(DATEDIFF(minute, n.TIME_RAISED, n.TIME_CHANGED) / 60, 1), n.ACTIVITY_STATUS = 'Em curso',
       n.AFFECTED_SERVICE_NUMBER, n.CABLES, n.FEEDERS, n.TICKETS,
       COALESCE(n.SITE_LAT, os.LATITUDE, ms.LATITUDE), COALESCE(n.SITE_LON, os.LONGITUDE, ms.LONGITUDE), COALESCE(n.SITE_H3_R7, os.H3_R7, ms.H3_R7)
FROM named n
CROSS JOIN cal
LEFT JOIN fill f ON f.SERVICE_PROBLEM_ID = n.SERVICE_PROBLEM_ID
-- A fixed-network cut is mapped at the central office of its OLT, or for MEO's copper at its
-- municipality's (every OLT of a municipality is in the same central office).
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_OLT o ON o.OLT_CODE = n.OLT_CODE
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE os ON os.SITE_ID = o.CO_SITE_ID
LEFT JOIN (SELECT MUNICIPALITY, DISTRICT, MIN(CO_SITE_ID) AS CO_SITE_ID FROM SID_ANALYTICS.SEMANTIC.DIM_OLT GROUP BY 1, 2) mo
  ON n.SITE_ID IS NULL AND n.OLT_CODE IS NULL AND mo.MUNICIPALITY = n.MUNICIPALITY
 AND mo.DISTRICT = COALESCE(n.DISTRICT_KNOWN, IFF(f.N = 1, f.DISTRICT, NULL))
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE ms ON ms.SITE_ID = mo.CO_SITE_ID;

-- -----------------------------------------------------------------------------
-- FCT_CABLE_CUT: one row per cable a storm or fire cut (the problem's root-cause cables),
-- with its repair work order.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CABLE_CUT (
    CABLE_ID             NUMBER(38,0)  NOT NULL COMMENT 'Cable cut',
    PROBLEM_ID           NUMBER(38,0)  NOT NULL COMMENT 'Fixed-network cut (ServiceProblem) it caused',
    PROBLEM_NUMBER       VARCHAR       NOT NULL,
    CABLE_CODE           VARCHAR       NOT NULL,
    CABLE_KIND           VARCHAR       NOT NULL COMMENT 'Alimentação (takes a whole street cabinet down) or Distribuição (a termination box)',
    MEDIUM               VARCHAR       NOT NULL COMMENT 'Aéreo, Subterrâneo or Fachada',
    INFRASTRUCTURE_OWNER VARCHAR       NOT NULL,
    FIBRES               NUMBER(4,0),
    LENGTH_M             NUMBER(9,0),
    DISTRICT             VARCHAR       NOT NULL,
    MUNICIPALITY         VARCHAR,
    EVENT                VARCHAR       COMMENT 'Storm or fire, e.g. Tempestade Kristin',
    EVENT_KIND           VARCHAR       COMMENT 'Tempestade or Incêndio',
    CUT_TS               TIMESTAMP_NTZ NOT NULL COMMENT 'When the cable was cut (start of its repair work order), Lisbon time',
    REPAIRED_TS          TIMESTAMP_NTZ COMMENT 'When the repair ended and the homes behind it came back; NULL while open',
    CUT_DATE             DATE          NOT NULL,
    CUT_MONTH            DATE          COMMENT 'Month cut; NULL before the reporting calendar starts',
    REPAIR_HOURS         NUMBER(9,1)   COMMENT 'Hours from the cut to the repair',
    IS_REBUILD           BOOLEAN       NOT NULL COMMENT 'TRUE when the route had to be rebuilt (reconstrução do traçado), the long repairs',
    IS_REPAIRED          BOOLEAN       NOT NULL COMMENT 'TRUE when repaired by the end of the data',
    REPAIR_WORK_ORDER    VARCHAR       NOT NULL COMMENT 'Repair work order, e.g. OTR-50814',
    CREW                 VARCHAR       COMMENT 'Contractor that repaired it',
    LATITUDE             FLOAT         COMMENT 'Latitude of the cable''s street cabinet (WGS84)',
    LONGITUDE            FLOAT         COMMENT 'Longitude of the cable''s street cabinet',
    H3_R7                VARCHAR       COMMENT 'H3 cell of the cabinet at resolution 7 (about 5 km2)',
    CONSTRAINT PK_FCT_CABLE_CUT PRIMARY KEY (CABLE_ID, PROBLEM_ID) RELY
) COMMENT = 'Fibre cables cut by storms and fires (ProblemHasRootCauseResources) with medium, owner and repair'
AS
SELECT rc.ROOT_CAUSE_RESOURCES_ID, rc.PROBLEM2_ID, pr.PROBLEM_NUMBER, fc.CABLE_CODE, fc.CABLE_KIND, fc.MEDIUM, fc.INFRASTRUCTURE_OWNER, fc.FIBRES,
       fc.LENGTH_M, pr.DISTRICT, fc.MUNICIPALITY, pr.EVENT, pr.EVENT_KIND, wo.START_TS, wo.END_TS, wo.WORK_DATE, wo.WORK_MONTH,
       ROUND(DATEDIFF(minute, wo.START_TS, wo.END_TS) / 60, 1), wo.DESCRIPTION LIKE '%(reconstrução do traçado)%', wo.END_TS IS NOT NULL,
       wo.WORK_ORDER_NUMBER, wo.CREW,
       fc.CABINET_LATITUDE, fc.CABINET_LONGITUDE, H3_LATLNG_TO_CELL_STRING(fc.CABINET_LATITUDE, fc.CABINET_LONGITUDE, 7)
FROM SID_CORE.COMMON.PROBLEM_HAS_ROOT_CAUSE_RESOURCES rc
JOIN SID_ANALYTICS.SEMANTIC.FCT_NETWORK_PROBLEM pr ON pr.PROBLEM_ID = rc.PROBLEM2_ID
JOIN SID_ANALYTICS.SEMANTIC.FCT_FIBRE_CABLE fc ON fc.CABLE_ID = rc.ROOT_CAUSE_RESOURCES_ID
-- The repair is the cable's work order of the same event (a cable can be cut again by a
-- later storm while an earlier problem in its area is still open).
JOIN SID_ANALYTICS.SEMANTIC.FCT_NETWORK_WORK_ORDER wo ON wo.RESOURCE_ID = rc.ROOT_CAUSE_RESOURCES_ID AND wo.WORK_KIND = 'Reparação de cabo'
 AND wo.REPAIR_EVENT = pr.EVENT AND wo.START_TS BETWEEN pr.RAISED_TS AND pr.CLEARED_TS;

-- -----------------------------------------------------------------------------
-- FCT_FIXED_IP_MONTH: per month-end snapshot, district, access technology and kind of IPv4
-- address, the fixed lines with an IPv4 address in use and those with an IPv6 prefix too.
-- A line is the product its router realises; its addresses require that router.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_FIXED_IP_MONTH (
    MONTH_START       DATE        NOT NULL,
    SNAPSHOT_DATE     DATE        NOT NULL COMMENT 'Day of the month-end snapshot (DIM_MONTH)',
    DISTRICT          VARCHAR     NOT NULL COMMENT 'District of the customer address the router is installed at',
    ACCESS_TECHNOLOGY VARCHAR     NOT NULL COMMENT 'Fibra or ADSL',
    IPV4_KIND         VARCHAR     NOT NULL COMMENT 'CGNAT (a shared public address and port block), IP fixo (business fixed IP) or IP público a pedido',
    LINES_WITH_IPV4   NUMBER(9,0) NOT NULL COMMENT 'Fixed broadband lines with an IPv4 address in use on the snapshot date',
    LINES_WITH_IPV6   NUMBER(9,0) NOT NULL COMMENT 'Of them, lines with an IPv6 prefix delegated too (dual stack)',
    CONSTRAINT PK_FCT_FIXED_IP_MONTH PRIMARY KEY (MONTH_START, DISTRICT, ACCESS_TECHNOLOGY, IPV4_KIND) RELY
) COMMENT = 'Month-end snapshot of fixed-access IP addressing (IPv4Address, IpAddress): lines with IPv4 and with IPv6'
AS
WITH a AS (
    SELECT re.ID, ls.ID AS SPEC, re.DESCRIPTION, pr.PRODUCT_ID AS ACCESS_ID,
           TRY_TO_DATE(REGEXP_SUBSTR(re.DESCRIPTION, '\\| de ([0-9]{4}-[0-9]{2}-[0-9]{2})', 1, 1, 'e', 1)) AS VALID_FROM,
           TRY_TO_DATE(REGEXP_SUBSTR(re.DESCRIPTION, ' a ([0-9]{4}-[0-9]{2}-[0-9]{2})$', 1, 1, 'e', 1)) AS VALID_TO,
           IFF(rsp.ID = 'RS-ROUTER_DSL', 'ADSL', 'Fibra') AS TECH, adr.STATE_OR_PROVINCE AS DISTRICT
    FROM SID_CORE.RESOURCE.LOGICAL_RESOURCE lr
    JOIN SID_ANALYTICS.RESOURCE.LOGICAL_RESOURCE_SPEC ls ON ls.LOGICAL_RESOURCE_SPEC_ID = lr.LOGICAL_RESOURCE_SPEC_ID
     AND ls.ID IN ('RS-IPV4-ACESSO', 'RS-IPV6-PD')
    JOIN SID_ANALYTICS.COMMON.ROOT_ENTITY re ON re.ROOT_ENTITY_ID = lr.LOGICAL_RESOURCE_ID
    JOIN SID_CORE.RESOURCE.LOGICAL_RESOURCE_REQUIRES_PHYSICAL_RESOURCE rq ON rq.LOGICAL_RESOURCE_ID = lr.LOGICAL_RESOURCE_ID
    JOIN SID_CORE.PRODUCT.PRODUCT_REALIZED_AS_RESOURCE pr ON pr.RESOURCE_ID = rq.PHYSICAL_RESOURCE_ID
    JOIN SID_CORE.RESOURCE.PHYSICAL_RESOURCE ph ON ph.PHYSICAL_RESOURCE_ID = rq.PHYSICAL_RESOURCE_ID
    JOIN SID_ANALYTICS.RESOURCE.PHYSICAL_RESOURCE_SPEC rsp ON rsp.PHYSICAL_RESOURCE_SPEC_ID = ph.PHYSICAL_RESOURCE_SPEC_ID
    JOIN SID_CORE.COMMON.PLACE_PHYSICAL_RESOURCE_ASSOC pa ON pa.PHYSICAL_RESOURCE_ID = rq.PHYSICAL_RESOURCE_ID
     AND pa.PLACE_ROLE = 'Instalado na morada do cliente'
    JOIN SID_CORE.COMMON.GEOGRAPHIC_ADDRESS adr ON adr.GEOGRAPHIC_ADDRESS_ID = pa.PLACE_ID
), v4 AS (
    SELECT ACCESS_ID, VALID_FROM, VALID_TO, TECH, DISTRICT,
           CASE WHEN DESCRIPTION LIKE 'CGNAT:%' THEN 'CGNAT' WHEN DESCRIPTION LIKE 'IP fixo%' THEN 'IP fixo' ELSE 'IP público a pedido' END AS KIND
    FROM a WHERE SPEC = 'RS-IPV4-ACESSO'
), v6 AS (
    SELECT ACCESS_ID, VALID_FROM, VALID_TO FROM a WHERE SPEC = 'RS-IPV6-PD'
)
SELECT m.MONTH_START, m.SNAPSHOT_DATE, v4.DISTRICT, v4.TECH, v4.KIND, COUNT(*), COUNT(v6.ACCESS_ID)
FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH m
JOIN v4 ON v4.VALID_FROM <= m.SNAPSHOT_DATE AND COALESCE(v4.VALID_TO, '9999-12-31'::DATE) > m.SNAPSHOT_DATE
LEFT JOIN v6 ON v6.ACCESS_ID = v4.ACCESS_ID AND v6.VALID_FROM <= m.SNAPSHOT_DATE AND COALESCE(v6.VALID_TO, '9999-12-31'::DATE) > m.SNAPSHOT_DATE
GROUP BY 1, 2, 3, 4, 5;

-- -----------------------------------------------------------------------------
-- FCT_MOBILE_IP_MONTH: per month-end snapshot, district, packet gateway, APN and PDN type,
-- the active mobile lines with that data profile: the ServiceCharacteristicValues of the
-- line's radio access service (RFS), one period per profile (SID keeps no per-session
-- addresses: sessions take a private IPv4 address behind the mobile CGNAT and, on IPv4v6,
-- an IPv6 /64 prefix). A line's district is its customer's (RFS -> CFS -> product).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_MOBILE_IP_MONTH (
    MONTH_START    DATE        NOT NULL,
    SNAPSHOT_DATE  DATE        NOT NULL COMMENT 'Day of the month-end snapshot (DIM_MONTH)',
    DISTRICT       VARCHAR     NOT NULL COMMENT 'District of the customer',
    PACKET_GATEWAY VARCHAR     NOT NULL COMMENT 'Packet gateway anchoring the line''s data sessions: PGW01-LISB or PGW02-PORT',
    APN            VARCHAR     NOT NULL COMMENT 'internet, or iot for M2M lines',
    PDN_TYPE       VARCHAR     NOT NULL COMMENT 'IPv4, or IPv4v6 (dual stack: an IPv6 /64 prefix with the shared IPv4 address)',
    MOBILE_LINES   NUMBER(9,0) NOT NULL COMMENT 'Active mobile lines with that data profile on the snapshot date',
    CONSTRAINT PK_FCT_MOBILE_IP_MONTH PRIMARY KEY (MONTH_START, DISTRICT, PACKET_GATEWAY, APN, PDN_TYPE) RELY
) COMMENT = 'Month-end snapshot of the mobile lines'' data profiles (ServiceCharacteristicValue): APN, IPv4 or IPv4v6, packet gateway'
AS
WITH v AS (
    SELECT sd.SERVICE_ID, v.VALID_FOR_START_DATE_TIME::DATE AS VALID_FROM, v.VALID_FOR_END_DATE_TIME::DATE AS VALID_TO,
           MAX(IFF(cs.NAME = 'APN', v.VALUE, NULL)) AS APN, MAX(IFF(cs.NAME = 'Tipo de PDN', v.VALUE, NULL)) AS PDN_TYPE,
           MAX(IFF(cs.NAME = 'Gateway de pacotes', v.VALUE, NULL)) AS PGW
    FROM SID_ANALYTICS.SERVICE.SERVICE_CHARACTERISTIC_VALUE v
    JOIN SID_CORE.SERVICE.SERVICE_DESCRIBED_BY sd ON sd.SERVICE_CHARACTERISTIC_VALUE_ID = v.SERVICE_CHARACTERISTIC_VALUE_ID
    JOIN SID_CORE.COMMON.CHARACTERISTIC_SPECIFICATION cs ON cs.CHARACTERISTIC_SPECIFICATION_ID = v.SERVICE_SPEC_CHARACTERISTIC_ID
     AND cs.NAME IN ('APN', 'Tipo de PDN', 'Gateway de pacotes')
    GROUP BY 1, 2, 3
), p AS (
    SELECT v.*, dc.DISTRICT
    FROM v
    JOIN SID_CORE.SERVICE.CF_SERVICE_REQUIRES_RF_SERVICES rf ON rf.RESOURCE_FACING_SERVICE_ID = v.SERVICE_ID
    JOIN SID_CORE.SERVICE.PRODUCT_REALIZED_AS_CF_SERVICE pc ON pc.CUSTOMER_FACING_SERVICE_ID = rf.CUSTOMER_FACING_SERVICE_ID
    JOIN SID_ANALYTICS.PRODUCT.ATOMIC_PRODUCT ap ON ap.ATOMIC_PRODUCT_ID = pc.PRODUCT_ID
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER dc ON dc.CUSTOMER_ID = ap.CUSTOMER_ID
)
SELECT m.MONTH_START, m.SNAPSHOT_DATE, p.DISTRICT, p.PGW, p.APN, p.PDN_TYPE, COUNT(*)
FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH m
JOIN p ON p.VALID_FROM <= m.SNAPSHOT_DATE AND COALESCE(p.VALID_TO, '9999-12-31'::DATE) > m.SNAPSHOT_DATE
GROUP BY 1, 2, 3, 4, 5, 6;

-- -----------------------------------------------------------------------------
-- FCT_MOBILE_USAGE_MONTH: per month, district and kind of SIM, the mobile lines' monthly
-- usage (ServiceUsage of spec US-1 on the line's customer-facing service, with its
-- UsageCharacteristicValues): data, the part on 5G, voice and SMS. This is the customers'
-- usage; cell traffic (cell_days) also carries roamers and crowds.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_MOBILE_USAGE_MONTH (
    MONTH_START      DATE         NOT NULL COMMENT 'Month of use',
    DISTRICT         VARCHAR      NOT NULL COMMENT 'District of the customer',
    IS_M2M           BOOLEAN      NOT NULL COMMENT 'TRUE for M2M/IoT SIMs',
    LINES_WITH_USAGE NUMBER(9,0)  NOT NULL COMMENT 'Mobile lines with a usage record for the month',
    DATA_GB          NUMBER(16,3) NOT NULL COMMENT 'Mobile data used (GB of 1024 MB)',
    DATA_5G_GB       NUMBER(16,3) NOT NULL COMMENT 'Of it, data on 5G (each line''s share of its traffic on 5G)',
    VOICE_MINUTES    NUMBER(16,1) NOT NULL COMMENT 'Voice minutes',
    SMS_COUNT        NUMBER(14,0) NOT NULL COMMENT 'SMS sent',
    CONSTRAINT PK_FCT_MOBILE_USAGE_MONTH PRIMARY KEY (MONTH_START, DISTRICT, IS_M2M) RELY
) COMMENT = 'Monthly mobile usage of the customers'' lines (ServiceUsage): data, 5G data, voice and SMS by district'
AS
WITH u AS (
    SELECT su.SERVICE_USAGE_ID, su.SERVICE_ID, su.USAGE_DATE::DATE AS MONTH_START
    FROM SID_ANALYTICS.SERVICE.SERVICE_USAGE su
    JOIN SID_ANALYTICS.COMMON.USAGE_SPECIFICATION us ON us.USAGE_SPECIFICATION_ID = su.USAGE_SPECIFICATION_ID AND us.ID = 'US-1'
    JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH m ON m.MONTH_START = su.USAGE_DATE::DATE
), v AS (
    SELECT u.SERVICE_ID, u.MONTH_START,
           SUM(IFF(cs.ID = 'CAR-U1', TRY_TO_DOUBLE(c.VALUE), 0)) AS MB,
           SUM(IFF(cs.ID = 'CAR-U2', TRY_TO_DOUBLE(c.VALUE), 0)) AS MINUTES,
           SUM(IFF(cs.ID = 'CAR-U3', TRY_TO_DOUBLE(c.VALUE), 0)) AS SMS,
           MAX(IFF(cs.ID = 'CAR-U4', TRY_TO_DOUBLE(c.VALUE), NULL)) AS SHARE_5G
    FROM u
    JOIN SID_ANALYTICS.COMMON.USAGE_CHARACTERISTIC_VALUE c ON c.USAGE_ID = u.SERVICE_USAGE_ID
    JOIN SID_ANALYTICS.COMMON.CHARACTERISTIC_SPECIFICATION cs ON cs.CHARACTERISTIC_SPECIFICATION_ID = c.USAGE_SPEC_CHARACTERISTIC_ID
     AND cs.ID IN ('CAR-U1', 'CAR-U2', 'CAR-U3', 'CAR-U4')
    GROUP BY 1, 2
)
SELECT v.MONTH_START, dc.DISTRICT, k.IS_M2M, COUNT(*), ROUND(SUM(v.MB) / 1024, 3), ROUND(SUM(v.MB * COALESCE(v.SHARE_5G, 0)) / 1024, 3),
       ROUND(SUM(v.MINUTES), 1), SUM(v.SMS)
FROM v
JOIN SID_CORE.SERVICE.PRODUCT_REALIZED_AS_CF_SERVICE pc ON pc.CUSTOMER_FACING_SERVICE_ID = v.SERVICE_ID
JOIN SID_ANALYTICS.PRODUCT.ATOMIC_PRODUCT ap ON ap.ATOMIC_PRODUCT_ID = pc.PRODUCT_ID
JOIN SID_ANALYTICS.SEMANTIC.DIM_COMPONENT k ON k.COMPONENT_ID = ap.ATOMIC_PRODUCT_SPECIFICATION_ID
JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER dc ON dc.CUSTOMER_ID = ap.CUSTOMER_ID
GROUP BY 1, 2, 3;

-- -----------------------------------------------------------------------------
-- FCT_LICENCE: one row per item of SnowTelco's licences from ANACOM (AgreementItem): the
-- rights of use of its spectrum (title TDUF-SNOWTELCO) and the microwave hops consigned in
-- its fixed-service network licence (LRSF-SNOWTELCO).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_LICENCE (
    LICENCE_ITEM_ID     NUMBER(38,0) NOT NULL COMMENT 'SID AgreementItem ID',
    LICENCE_NUMBER      VARCHAR      NOT NULL COMMENT 'TDUF-SNOWTELCO (spectrum) or LRSF-SNOWTELCO (microwave)',
    LICENCE_KIND        VARCHAR      NOT NULL COMMENT 'Direitos de utilização de frequências or Feixes hertzianos (serviço fixo)',
    ITEM_CODE           VARCHAR      NOT NULL COMMENT 'Right of use (e.g. SPEC-3600) or hop (FH- and the site code)',
    ITEM_NAME           VARCHAR,
    BAND                VARCHAR      COMMENT 'Frequency band, e.g. 3600 MHz or 23 GHz',
    BAND_CODE           VARCHAR      COMMENT '3GPP band of a right of use, e.g. n78, B28/n28',
    DUPLEX              VARCHAR      COMMENT 'FDD or TDD (spectrum); Bidirecional (microwave)',
    MHZ                 NUMBER(6,1)  COMMENT 'MHz assigned (both directions for FDD) or the hop''s channel width',
    AWARD               VARCHAR      COMMENT 'How the right was awarded, e.g. Leilão 5G e outras faixas (2021)',
    VALID_FROM          DATE,
    VALID_TO            DATE         COMMENT 'End of the right of use; NULL for microwave hops (no end)',
    RENEWAL_PROPOSED_TO DATE         COMMENT 'End proposed in ANACOM''s draft renewal decision (projeto de decisão)',
    ANNUAL_FEE_EUR      NUMBER(14,2) COMMENT 'Annual fee to ANACOM',
    AUCTION_PRICE_EUR   NUMBER(14,0) COMMENT 'Price paid at auction (2021 rights)',
    IS_DEPLOYED         BOOLEAN      NOT NULL COMMENT 'FALSE for spectrum held but not used in the network (900 MHz)',
    LINK_KM             NUMBER(6,1)  COMMENT 'Microwave hop length in km',
    SITE_CODE           VARCHAR      COMMENT 'Radio site of a microwave hop',
    CHANNEL_WIDENED_ON  DATE         COMMENT 'Day a microwave hop''s channel was widened by a backhaul upgrade (its MHz and fee are the new ones); NULL if never',
    CONSTRAINT PK_FCT_LICENCE PRIMARY KEY (LICENCE_ITEM_ID) RELY
) COMMENT = 'SnowTelco''s licences from ANACOM (AgreementItem): spectrum rights of use and microwave hops, with dates and fees'
AS
WITH i AS (
    SELECT ai.AGREEMENT_ITEM_ID, bi.ID AS LICENCE, ai.ID, ai.NAME, ai.DESCRIPTION, ai.QUANTITY, bi.ID = 'TDUF-SNOWTELCO' AS IS_SPECTRUM
    FROM SID_ANALYTICS.COMMON.AGREEMENT_ITEM ai
    JOIN SID_CORE.COMMON.BUSINESS_INTERACTION bi ON bi.BUSINESS_INTERACTION_ID = ai.AGREEMENT_ID
    WHERE bi.ID IN ('TDUF-SNOWTELCO', 'LRSF-SNOWTELCO')
)
SELECT i.AGREEMENT_ITEM_ID, i.LICENCE, IFF(i.IS_SPECTRUM, 'Direitos de utilização de frequências', 'Feixes hertzianos (serviço fixo)'), i.ID, i.NAME,
       IFF(i.IS_SPECTRUM, SPLIT_PART(i.NAME, ' (', 1), REGEXP_SUBSTR(i.NAME, ' \\((.*)\\)$', 1, 1, 'e', 1)),
       IFF(i.IS_SPECTRUM, REGEXP_SUBSTR(i.NAME, '\\(([^)]+)\\)', 1, 1, 'e', 1), NULL),
       IFF(i.IS_SPECTRUM, SPLIT_PART(i.DESCRIPTION, ' ', 1), 'Bidirecional'),
       TRY_TO_NUMBER(SPLIT_PART(i.QUANTITY, ' ', 1), 6, 1),
       IFF(i.IS_SPECTRUM, SPLIT_PART(i.DESCRIPTION, ' | ', 2), NULL),
       TRY_TO_DATE(REGEXP_SUBSTR(i.DESCRIPTION, 'de ([0-9]{4}-[0-9]{2}-[0-9]{2})', 1, 1, 'e', 1)),
       TRY_TO_DATE(REGEXP_SUBSTR(i.DESCRIPTION, 'de [0-9]{4}-[0-9]{2}-[0-9]{2} a ([0-9]{4}-[0-9]{2}-[0-9]{2})', 1, 1, 'e', 1)),
       TRY_TO_DATE(REGEXP_SUBSTR(i.DESCRIPTION, 'renovação proposta até ([0-9]{4}-[0-9]{2}-[0-9]{2})', 1, 1, 'e', 1)),
       -- Spectrum fees are written 3.632.000 EUR, microwave fees 1234,56 EUR.
       IFF(i.IS_SPECTRUM, TRY_TO_NUMBER(REPLACE(REGEXP_SUBSTR(i.DESCRIPTION, 'taxa anual ([0-9.]+) EUR', 1, 1, 'e', 1), '.', ''), 14, 2),
           TRY_TO_NUMBER(REPLACE(REGEXP_SUBSTR(i.DESCRIPTION, 'taxa anual ([0-9,]+) EUR', 1, 1, 'e', 1), ',', '.'), 14, 2)),
       TRY_TO_NUMBER(REPLACE(REGEXP_SUBSTR(i.DESCRIPTION, 'preço no leilão ([0-9.]+) EUR', 1, 1, 'e', 1), '.', '')),
       NOT COALESCE(i.DESCRIPTION LIKE '%não utilizada%', FALSE),
       IFF(i.IS_SPECTRUM, NULL, TRY_TO_NUMBER(REGEXP_SUBSTR(i.DESCRIPTION, '\\| ([0-9.]+) km \\|', 1, 1, 'e', 1), 6, 1)),
       IFF(i.IS_SPECTRUM, NULL, SPLIT_PART(SPLIT_PART(i.NAME, 'Feixe hertziano ', 2), ' - ', 1)),
       TRY_TO_DATE(REGEXP_SUBSTR(i.DESCRIPTION, 'alargado de [0-9]+ MHz em ([0-9]{4}-[0-9]{2}-[0-9]{2})', 1, 1, 'e', 1))
FROM i;
