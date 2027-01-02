-- =============================================================================
-- Semantic layer: stock, courier shipments and the resource inventory (SV_DELIVERY, SV_NETWORK)
-- Stock: every stock item (one per equipment model: SIM cards, handsets, fibre and ADSL
-- routers, TV boxes) with its type and manufacturer, every stock location (the central
-- warehouse, five regional warehouses and the shops) with its district, the month-end count of
-- each item at each location against its reorder point, and the restock requests a count below
-- it raised (shops ask their regional warehouse, warehouses the central one, the central one the
-- supplier). Shipments: every CTT Expresso parcel from the central warehouse to a customer, with
-- what it carried, when it was accepted, the delivery promised, the failed attempts and when it
-- was delivered (the tracking checkpoints).
-- Resource inventory: every piece of customer equipment (PhysicalDevice: SIM card, handset,
-- router, TV box) with the line it serves and when it went into and out of service, and the
-- month-end positions of equipment and phone numbers (ResourceNumber), with what was added and
-- removed in each month. A device serves from its line's start (a replacement SIM from the day
-- the card before it was deactivated) until it is deactivated or the line ends; a number is in
-- use from the start of the first line it served until the last one ended.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- DIM_STOCK_ITEM: one row per stock item (equipment model).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DIM_STOCK_ITEM (
    STOCK_ITEM_ID     NUMBER(38,0) NOT NULL COMMENT 'SID StockItem ID',
    SKU               VARCHAR      NOT NULL COMMENT 'Stock keeping unit (StockItem.ID)',
    MODEL             VARCHAR      COMMENT 'Model with its manufacturer, e.g. Apple iPhone 16 (StockItem.codeModel)',
    ITEM_TYPE_CODE    VARCHAR      NOT NULL COMMENT 'SIM, HANDSET, ONT_ROUTER, ROUTER_DSL or TV_BOX',
    ITEM_TYPE         VARCHAR      NOT NULL COMMENT 'Cartão SIM, Telemóvel, Router de fibra (ONT), Router ADSL or Box de televisão',
    MAKER             VARCHAR      COMMENT 'Manufacturer (characteristic Fabricante), e.g. Samsung; NULL for SIM cards',
    OPERATING_SYSTEM  VARCHAR      COMMENT 'Handsets: Android or iOS',
    IS_5G             BOOLEAN      COMMENT 'Handsets: TRUE when the model supports 5G',
    LAUNCH_DATE       DATE         COMMENT 'Handsets: commercial launch',
    LAUNCH_PRICE_EUR  NUMBER(10,2) COMMENT 'Handsets: recommended EU price at launch, VAT included',
    CONSTRAINT PK_DIM_STOCK_ITEM PRIMARY KEY (STOCK_ITEM_ID) RELY
) COMMENT = 'Stock items (StockItem): one per equipment model, with type and handset data'
AS
WITH ch AS (
    SELECT u.STOCK_ITEM_ID,
           MAX(IFF(c.NAME = 'Fabricante', v.VALUE, NULL)) AS MAKER,
           MAX(IFF(c.NAME = 'Sistema operativo', v.VALUE, NULL)) AS OS,
           MAX(IFF(c.NAME = 'Tecnologia móvel', v.VALUE, NULL)) AS TECH,
           MAX(IFF(c.NAME = 'Data de lançamento', v.VALUE, NULL)) AS LAUNCH,
           MAX(IFF(c.NAME = 'Preço de lançamento', v.VALUE, NULL)) AS PRICE
    FROM SID_ANALYTICS.PRODUCT.STOCK_ITEM_CHAR_VALUE_USE u
    JOIN SID_ANALYTICS.PRODUCT.STOCK_ITEM_CHAR_VALUE v ON v.STOCK_ITEM_CHAR_VALUE_ID = u.STOCK_ITEM_CHAR_VALUE_ID
    JOIN SID_ANALYTICS.PRODUCT.STOCK_ITEM_CHARACTERISTIC c ON c.STOCK_ITEM_CHARACTERISTIC_ID = v.CHARACTERISTIC_SPECIFICATION_ID
    GROUP BY 1
), t AS (
    -- The resource specification an item is taken for gives its type.
    SELECT x.STOCK_ITEM_ID,
           CASE WHEN rs.NAME ILIKE 'Cartão SIM%' THEN 'SIM' WHEN rs.NAME = 'Telemóvel' THEN 'HANDSET' WHEN rs.NAME ILIKE '%ONT%' THEN 'ONT_ROUTER'
                WHEN rs.NAME ILIKE '%ADSL%' THEN 'ROUTER_DSL' WHEN rs.NAME ILIKE 'Box%' THEN 'TV_BOX' END AS CODE
    FROM SID_ANALYTICS.PRODUCT.RESOURCE_FROM_STOCK_ITEM_CHOICE x
    JOIN SID_ANALYTICS.RESOURCE.RESOURCE_SPECIFICATION rs ON rs.RESOURCE_SPECIFICATION_ID = x.RESOURCE_SPECIFICATION_ID
    QUALIFY ROW_NUMBER() OVER (PARTITION BY x.STOCK_ITEM_ID ORDER BY x.RESOURCE_SPECIFICATION_ID) = 1
)
SELECT si.STOCK_ITEM_ID, si.ID, si.CODE_MODEL, t.CODE,
       DECODE(t.CODE, 'SIM', 'Cartão SIM', 'HANDSET', 'Telemóvel', 'ONT_ROUTER', 'Router de fibra (ONT)', 'ROUTER_DSL', 'Router ADSL', 'Box de televisão'),
       ch.MAKER, ch.OS, IFF(t.CODE = 'HANDSET', ch.TECH = '5G', NULL), TRY_TO_DATE(ch.LAUNCH), TRY_TO_NUMBER(ch.PRICE, 10, 2)
FROM SID_ANALYTICS.PRODUCT.STOCK_ITEM si
JOIN t ON t.STOCK_ITEM_ID = si.STOCK_ITEM_ID
LEFT JOIN ch ON ch.STOCK_ITEM_ID = si.STOCK_ITEM_ID;

-- -----------------------------------------------------------------------------
-- DIM_STOCK_LOCATION: one row per stock location.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DIM_STOCK_LOCATION (
    LOCATION_ID    NUMBER(38,0) NOT NULL COMMENT 'SID StockLocation ID',
    LOCATION_CODE  VARCHAR      NOT NULL COMMENT 'ARM01 (central warehouse), ARM02 to ARM06 (regional warehouses) or LOJ001 onwards (shops)',
    LOCATION_NAME  VARCHAR      COMMENT 'e.g. Armazém regional Norte - Maia',
    LOCATION_TYPE  VARCHAR      NOT NULL COMMENT 'Armazém central, Armazém regional or Loja',
    DISTRICT       VARCHAR      COMMENT 'District, or autonomous region, of its address',
    LOCALITY       VARCHAR      COMMENT 'Postal locality of its address',
    CONSTRAINT PK_DIM_STOCK_LOCATION PRIMARY KEY (LOCATION_ID) RELY
) COMMENT = 'Stock locations (StockLocation): the central warehouse, the regional warehouses and the shops'
AS
SELECT l.STOCK_LOCATION_ID, l.ID, l.NAME,
       CASE WHEN l.ID LIKE 'LOJ%' THEN 'Loja' WHEN l.ID = 'ARM01' THEN 'Armazém central' ELSE 'Armazém regional' END,
       a.STATE_OR_PROVINCE, a.LOCALITY
FROM SID_ANALYTICS.PRODUCT.STOCK_LOCATION l
LEFT JOIN SID_ANALYTICS.COMMON.URBAN_PROPERTY_ADDRESS a ON a.URBAN_PROPERTY_ADDRESS_ID = l.PLACE_ID;

-- -----------------------------------------------------------------------------
-- FCT_STOCK_LEVEL: one row per stock item, location and month-end count.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_STOCK_LEVEL (
    STOCK_LEVEL_ID         NUMBER(38,0) NOT NULL COMMENT 'SID StockItemStockLevel ID',
    MONTH_START            DATE         NOT NULL COMMENT 'Month of the count',
    INVENTORY_DATE         DATE         NOT NULL COMMENT 'Day of the count: the last day of the month',
    STOCK_ITEM_ID          NUMBER(38,0) NOT NULL,
    SKU                    VARCHAR      COMMENT 'Stock keeping unit',
    MODEL                  VARCHAR      COMMENT 'Model with its manufacturer',
    ITEM_TYPE              VARCHAR      NOT NULL COMMENT 'Cartão SIM, Telemóvel, Router de fibra (ONT), Router ADSL or Box de televisão',
    MAKER                  VARCHAR      COMMENT 'Manufacturer; NULL for SIM cards',
    LOCATION_ID            NUMBER(38,0) NOT NULL,
    LOCATION_CODE          VARCHAR      COMMENT 'ARM01 to ARM06 (warehouses) or LOJ001 onwards (shops)',
    LOCATION_NAME          VARCHAR,
    LOCATION_TYPE          VARCHAR      NOT NULL COMMENT 'Armazém central, Armazém regional or Loja',
    LOCATION_DISTRICT      VARCHAR      COMMENT 'District of the location',
    QUANTITY               NUMBER(10,0) NOT NULL COMMENT 'Units counted',
    BOOKED_QUANTITY        NUMBER(10,0) COMMENT 'Units reserved for orders',
    REORDER_LEVEL          NUMBER(10,0) COMMENT 'Reorder point: a count below it raises a restock request',
    REORDER_QUANTITY       NUMBER(10,0) COMMENT 'Units a restock request asks for, besides the units booked',
    STATUS                 VARCHAR      NOT NULL COMMENT 'Disponível, Abaixo do ponto de encomenda or Esgotado',
    IS_OUT_OF_STOCK        BOOLEAN      NOT NULL COMMENT 'TRUE when none was left',
    IS_BELOW_REORDER_LEVEL BOOLEAN      NOT NULL COMMENT 'TRUE when the count was below the reorder point, out of stock included',
    CONSTRAINT PK_FCT_STOCK_LEVEL PRIMARY KEY (STOCK_LEVEL_ID) RELY
) COMMENT = 'Month-end stock counts of every item at every location (StockItemStockLevel), against the reorder point'
AS
SELECT sl.STOCK_ITEM_STOCK_LEVEL_ID, DATE_TRUNC(month, sl.INVENTORY_DATE)::DATE, sl.INVENTORY_DATE::DATE,
       i.STOCK_ITEM_ID, i.SKU, i.MODEL, i.ITEM_TYPE, i.MAKER,
       l.LOCATION_ID, l.LOCATION_CODE, l.LOCATION_NAME, l.LOCATION_TYPE, l.DISTRICT,
       sl.QUANTITY, sl.BOOKED_QUANTITY, sl.REORDER_LEVEL, sl.REORDER_QUANTITY, sl.STATUS,
       sl.QUANTITY = 0, sl.QUANTITY < sl.REORDER_LEVEL
FROM SID_ANALYTICS.PRODUCT.STOCK_ITEM_STOCK_LEVEL sl
JOIN SID_ANALYTICS.SEMANTIC.DIM_STOCK_ITEM i ON i.STOCK_ITEM_ID = sl.STOCK_ITEM_ID
JOIN SID_ANALYTICS.SEMANTIC.DIM_STOCK_LOCATION l ON l.LOCATION_ID = sl.STOCK_LOCATION_ID;

-- -----------------------------------------------------------------------------
-- FCT_STOCK_REQUEST: one row per restock request, at the location whose count raised it.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_STOCK_REQUEST (
    REQUEST_ID         NUMBER(38,0) NOT NULL COMMENT 'SID StockItemRequest ID',
    REQUEST_TYPE       VARCHAR      NOT NULL COMMENT 'Reposição de loja (from the regional warehouse), Reposição de armazém regional (from the central one) or Encomenda ao fornecedor',
    STOCK_ITEM_ID      NUMBER(38,0) NOT NULL,
    MODEL              VARCHAR      COMMENT 'Model with its manufacturer',
    ITEM_TYPE          VARCHAR      NOT NULL COMMENT 'Cartão SIM, Telemóvel, Router de fibra (ONT), Router ADSL or Box de televisão',
    MAKER              VARCHAR      COMMENT 'Manufacturer; NULL for SIM cards',
    LOCATION_ID        NUMBER(38,0) NOT NULL COMMENT 'Location whose month-end count raised the request',
    LOCATION_CODE      VARCHAR,
    LOCATION_NAME      VARCHAR,
    LOCATION_TYPE      VARCHAR      NOT NULL COMMENT 'Armazém central, Armazém regional or Loja',
    LOCATION_DISTRICT  VARCHAR,
    QUANTITY           NUMBER(10,0) NOT NULL COMMENT 'Units requested: the reorder quantity plus the units booked',
    REQUESTED_DATE     DATE         NOT NULL COMMENT 'Day of the request: the day of the count',
    REQUESTED_MONTH    DATE         COMMENT 'Month of the request; NULL before the reporting calendar starts',
    FULFILLED_DATE     DATE         COMMENT 'Day the stock arrived; NULL while on the way',
    DAYS_TO_FULFIL     NUMBER(5,0)  COMMENT 'Days from the request to the stock arriving',
    STATUS             VARCHAR      NOT NULL COMMENT 'Concluído or Em curso',
    IS_OPEN            BOOLEAN      NOT NULL COMMENT 'TRUE while the stock had not arrived by the end of the data',
    CONSTRAINT PK_FCT_STOCK_REQUEST PRIMARY KEY (REQUEST_ID) RELY
) COMMENT = 'Restock requests (StockItemRequest) raised by month-end counts below the reorder point'
AS
WITH cal AS (SELECT MIN(MONTH_START) AS FIRST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)
SELECT r.STOCK_ITEM_REQUEST_ID, r.REQUEST_TYPE, i.STOCK_ITEM_ID, i.MODEL, i.ITEM_TYPE, i.MAKER,
       l.LOCATION_ID, l.LOCATION_CODE, l.LOCATION_NAME, l.LOCATION_TYPE, l.DISTRICT,
       r.QUANTITY, r.VALID_FOR_START_DATE_TIME::DATE,
       IFF(DATE_TRUNC(month, r.VALID_FOR_START_DATE_TIME) >= cal.FIRST_MONTH, DATE_TRUNC(month, r.VALID_FOR_START_DATE_TIME)::DATE, NULL),
       r.VALID_FOR_END_DATE_TIME::DATE, DATEDIFF(day, r.VALID_FOR_START_DATE_TIME, r.VALID_FOR_END_DATE_TIME),
       r.STATUS, r.VALID_FOR_END_DATE_TIME IS NULL
FROM SID_ANALYTICS.PRODUCT.STOCK_ITEM_REQUEST r
JOIN SID_ANALYTICS.PRODUCT.STOCK_ITEM_REQUEST_CONCERNS rc ON rc.STOCK_ITEM_REQUEST_ID = r.STOCK_ITEM_REQUEST_ID
JOIN SID_ANALYTICS.SEMANTIC.DIM_STOCK_ITEM i ON i.STOCK_ITEM_ID = rc.STOCK_ITEM_ID
JOIN SID_ANALYTICS.PRODUCT.STOCK_ITEM_REQUEST_SPECIFIED_FOR sf ON sf.STOCK_ITEM_REQUEST_ID = r.STOCK_ITEM_REQUEST_ID
JOIN SID_ANALYTICS.PRODUCT.STOCK_ITEM_STOCK_LEVEL sl ON sl.STOCK_ITEM_STOCK_LEVEL_ID = sf.STOCK_ITEM_STOCK_LEVEL_ID
JOIN SID_ANALYTICS.SEMANTIC.DIM_STOCK_LOCATION l ON l.LOCATION_ID = sl.STOCK_LOCATION_ID
CROSS JOIN cal;

-- -----------------------------------------------------------------------------
-- FCT_SHIPMENT: one row per courier shipment to a customer, from its tracking checkpoints.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SHIPMENT (
    SHIPMENT_ID            NUMBER(38,0)  NOT NULL COMMENT 'SID StockItemShipment ID',
    SHIPMENT_NUMBER        VARCHAR       NOT NULL COMMENT 'Shipment reference, e.g. EXP-2025-000012345',
    TRACKING_CODE          VARCHAR       COMMENT 'CTT Expresso tracking code',
    CUSTOMER_ID            NUMBER(38,0)  COMMENT 'Customer it was sent to',
    DISTRICT               VARCHAR       COMMENT 'District of the delivery address',
    CONTENTS               VARCHAR       COMMENT 'What the parcel carried, e.g. Cartão SIM or Cartão SIM e telemóvel',
    HAS_HANDSET            BOOLEAN       NOT NULL COMMENT 'TRUE when it carried a handset',
    ITEMS                  NUMBER(4,0)   NOT NULL COMMENT 'Units in the parcel',
    ACCEPTED_TS            TIMESTAMP_NTZ COMMENT 'When CTT accepted the parcel at the central warehouse',
    SHIPPED_DATE           DATE          COMMENT 'Day CTT accepted it',
    SHIPPED_MONTH          DATE          COMMENT 'Month CTT accepted it; NULL before the reporting calendar starts',
    PROMISED_TS            TIMESTAMP_NTZ COMMENT 'Delivery promised to the customer (18:00 of the estimated day)',
    DELIVERED_TS           TIMESTAMP_NTZ COMMENT 'When it was delivered; NULL while on the way',
    FAILED_ATTEMPTS        NUMBER(3,0)   NOT NULL COMMENT 'Delivery attempts that failed (no one at the address)',
    HOURS_TO_DELIVER       NUMBER(8,1)   COMMENT 'Hours from acceptance to delivery',
    DAYS_TO_DELIVER        NUMBER(4,0)   COMMENT 'Calendar days from acceptance to delivery (1 = the next day)',
    IS_DELIVERED           BOOLEAN       NOT NULL COMMENT 'TRUE when delivered by the end of the data',
    IS_ON_TIME             BOOLEAN       COMMENT 'TRUE when delivered by the promised time; NULL while on the way',
    IS_FIRST_ATTEMPT       BOOLEAN       COMMENT 'TRUE when delivered at the first attempt; NULL while on the way',
    STATUS                 VARCHAR       NOT NULL COMMENT 'Tracking status at the end of the data, e.g. Entregue, Em distribuição',
    CONSTRAINT PK_FCT_SHIPMENT PRIMARY KEY (SHIPMENT_ID) RELY
) COMMENT = 'Courier shipments of SIM cards and handsets to customers (StockItemShipment), with CTT Expresso tracking'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), cp AS (
    SELECT SHIPMENT_TRACKING_ID,
           MIN(IFF(MESSAGE LIKE 'Objeto aceite%', DATE, NULL)) AS ACCEPTED_TS,
           MIN(IFF(MESSAGE = 'Entregue', DATE, NULL)) AS DELIVERED_TS,
           COUNT_IF(MESSAGE LIKE 'Tentativa de entrega sem sucesso%') AS FAILED
    FROM SID_ANALYTICS.PRODUCT.SHIPMENT_CHECK_POINT
    GROUP BY 1
), it AS (
    SELECT x.STOCK_ITEM_SHIPMENT_ID, SUM(x.QUANTITY) AS ITEMS, BOOLOR_AGG(i.ITEM_TYPE_CODE = 'HANDSET') AS HAS_HANDSET,
           LISTAGG(DISTINCT i.ITEM_TYPE, ' e ') WITHIN GROUP (ORDER BY i.ITEM_TYPE) AS CONTENTS
    FROM SID_ANALYTICS.PRODUCT.STOCK_ITEM_SHIPMENT_ITEM x
    JOIN SID_ANALYTICS.SEMANTIC.DIM_STOCK_ITEM i ON i.STOCK_ITEM_ID = x.STOCK_ITEM_ID
    GROUP BY 1
)
SELECT s.STOCK_ITEM_SHIPMENT_ID, s.ID, t.CARRIER_SHIPMENT_ID, s.PARTY_ROLE_ID, c.DISTRICT,
       it.CONTENTS, COALESCE(it.HAS_HANDSET, FALSE), COALESCE(it.ITEMS, 0),
       cp.ACCEPTED_TS, cp.ACCEPTED_TS::DATE,
       IFF(DATE_TRUNC(month, cp.ACCEPTED_TS) >= cal.FIRST_MONTH, DATE_TRUNC(month, cp.ACCEPTED_TS)::DATE, NULL),
       t.ESTIMATED_DELIVERY_DATE, cp.DELIVERED_TS, COALESCE(cp.FAILED, 0),
       ROUND(DATEDIFF(minute, cp.ACCEPTED_TS, cp.DELIVERED_TS) / 60, 1), DATEDIFF(day, cp.ACCEPTED_TS, cp.DELIVERED_TS),
       cp.DELIVERED_TS IS NOT NULL,
       IFF(cp.DELIVERED_TS IS NULL, NULL, cp.DELIVERED_TS <= t.ESTIMATED_DELIVERY_DATE),
       IFF(cp.DELIVERED_TS IS NULL, NULL, COALESCE(cp.FAILED, 0) = 0),
       t.STATUS
FROM SID_ANALYTICS.PRODUCT.STOCK_ITEM_SHIPMENT s
JOIN SID_ANALYTICS.PRODUCT.SHIPMENT_TRACKING t ON t.STOCK_ITEM_SHIPMENT_ID = s.STOCK_ITEM_SHIPMENT_ID
LEFT JOIN cp ON cp.SHIPMENT_TRACKING_ID = t.SHIPMENT_TRACKING_ID
LEFT JOIN it ON it.STOCK_ITEM_SHIPMENT_ID = s.STOCK_ITEM_SHIPMENT_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = s.PARTY_ROLE_ID
CROSS JOIN cal
-- Parcels to customers only: since V5 SID also holds SnowTelco's own stock movements (supplier
-- deliveries to the central warehouse, REC-, and transfers between stock locations, TRF-).
WHERE s.REQUEST_TYPE LIKE 'Envio por transportadora%';

-- -----------------------------------------------------------------------------
-- FCT_DEVICE: one row per piece of customer equipment (PhysicalDevice), with the line it
-- serves and its time in service. Home equipment carries its installation at the customer's
-- address (PlacePhysicalResourceAssoc); a SIM card or handset serves from its line's start, a
-- replacement SIM from the day the card before it on the line was deactivated.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_DEVICE (
    DEVICE_ID         NUMBER(38,0) NOT NULL COMMENT 'SID PhysicalDevice ID',
    SERIAL_NUMBER     VARCHAR      COMMENT 'ICCID (SIM), IMEI (handset) or the vendor serial number (routers, TV boxes)',
    DEVICE_TYPE_CODE  VARCHAR      NOT NULL COMMENT 'SIM, HANDSET, ONT_ROUTER, ROUTER_DSL or TV_BOX',
    DEVICE_TYPE       VARCHAR      NOT NULL COMMENT 'Cartão SIM, Telemóvel, Router de fibra (ONT), Router ADSL or Box de televisão',
    MODEL             VARCHAR      COMMENT 'Model with its manufacturer, e.g. Samsung Galaxy A55',
    MAKER             VARCHAR      COMMENT 'Manufacturer (from the stock item of the model); NULL for SIM cards',
    IS_5G_CAPABLE     BOOLEAN      COMMENT 'Handsets: TRUE when the model supports 5G',
    ACCESS_ID         NUMBER(38,0) COMMENT 'Line (AtomicProduct) the device serves',
    ACCESS_TYPE_CODE  VARCHAR      COMMENT 'MOBILE, BROADBAND or TV: the kind of line',
    IS_M2M            BOOLEAN      COMMENT 'TRUE for the SIM card of an M2M/IoT line',
    IS_PREPAID        BOOLEAN      COMMENT 'TRUE for the SIM card of a prepaid line',
    CUSTOMER_ID       NUMBER(38,0) COMMENT 'Customer of the line',
    IS_BUSINESS       BOOLEAN      COMMENT 'TRUE when the customer is a business (Empresarial)',
    DISTRICT          VARCHAR      COMMENT 'District of the customer',
    MANUFACTURE_DATE  DATE         COMMENT 'Day the device was made',
    IN_SERVICE_FROM   DATE         NOT NULL COMMENT 'Day it went into service',
    IN_SERVICE_UNTIL  DATE         COMMENT 'Day it left service (deactivated, or its line ended); NULL while in service',
    REMOVAL_REASON    VARCHAR      COMMENT 'Desativado (replaced while the line continued) or Fim da linha; NULL while in service',
    IS_IN_SERVICE     BOOLEAN      NOT NULL COMMENT 'TRUE when in service at the end of the data (PhysicalResource.powerState 1)',
    AGE_YEARS         NUMBER(5,1)  COMMENT 'Years from manufacture to the end of the data, or to leaving service',
    CONSTRAINT PK_FCT_DEVICE PRIMARY KEY (DEVICE_ID) RELY
) COMMENT = 'Customer equipment (PhysicalDevice): SIM cards, handsets, routers and TV boxes, with the line they serve and their time in service'
AS
WITH last_day AS (
    SELECT MAX(SNAPSHOT_DATE) AS END_DATE FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), d AS (
    SELECT pd.PHYSICAL_DEVICE_ID, pd.SERIAL_NUMBER, pd.NAME, pd.POWER_STATE, pd.MANUFACTURE_DATE::DATE AS MANUFACTURE_DATE,
           pd.PHYSICAL_RESOURCE_SPEC_ID, pd.PRODUCT_ID,
           CASE WHEN rs.NAME ILIKE 'Cartão SIM%' THEN 'SIM' WHEN rs.NAME = 'Telemóvel' THEN 'HANDSET' WHEN rs.NAME ILIKE '%ONT%' THEN 'ONT_ROUTER'
                WHEN rs.NAME ILIKE '%ADSL%' THEN 'ROUTER_DSL' WHEN rs.NAME ILIKE 'Box%' THEN 'TV_BOX' END AS CODE,
           TRY_TO_DATE(REGEXP_SUBSTR(pd.DESCRIPTION, 'desativado em ([0-9]{4}-[0-9]{2}-[0-9]{2})', 1, 1, 'e', 1)) AS DEACTIVATED,
           pl.VALID_FOR_START_DATE_TIME::DATE AS INSTALLED, p.VALID_FOR_START_DATE_TIME::DATE AS LINE_START,
           p.VALID_FOR_END_DATE_TIME::DATE AS LINE_END, p.CUSTOMER_ID, k.ACCESS_TYPE_CODE, k.IS_M2M, k.IS_PREPAID
    FROM SID_ANALYTICS.RESOURCE.PHYSICAL_DEVICE pd
    JOIN SID_ANALYTICS.RESOURCE.RESOURCE_SPECIFICATION rs ON rs.RESOURCE_SPECIFICATION_ID = pd.PHYSICAL_RESOURCE_SPEC_ID
    LEFT JOIN SID_ANALYTICS.PRODUCT.ATOMIC_PRODUCT p ON p.ATOMIC_PRODUCT_ID = pd.PRODUCT_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_COMPONENT k ON k.COMPONENT_ID = p.ATOMIC_PRODUCT_SPECIFICATION_ID
    LEFT JOIN SID_ANALYTICS.COMMON.PLACE_PHYSICAL_RESOURCE_ASSOC pl ON pl.PHYSICAL_RESOURCE_ID = pd.PHYSICAL_DEVICE_ID
), s AS (
    -- A line's devices of one type follow each other: each starts when the one before it was
    -- deactivated (the first at the line's start, or its installation at the address).
    SELECT d.*,
           COALESCE(d.INSTALLED,
                    LAG(d.DEACTIVATED) OVER (PARTITION BY d.PRODUCT_ID, d.CODE ORDER BY COALESCE(d.DEACTIVATED, '9999-12-31'), d.PHYSICAL_DEVICE_ID),
                    d.LINE_START) AS FROM_DATE,
           COALESCE(d.DEACTIVATED, d.LINE_END) AS UNTIL_DATE
    FROM d
), m AS (
    -- Manufacturer and 5G support of the model: the stock item of the same model and type.
    SELECT MODEL, ITEM_TYPE_CODE, MAX(MAKER) AS MAKER, MAX(IS_5G) AS IS_5G
    FROM SID_ANALYTICS.SEMANTIC.DIM_STOCK_ITEM GROUP BY 1, 2
)
SELECT s.PHYSICAL_DEVICE_ID, s.SERIAL_NUMBER, s.CODE,
       DECODE(s.CODE, 'SIM', 'Cartão SIM', 'HANDSET', 'Telemóvel', 'ONT_ROUTER', 'Router de fibra (ONT)', 'ROUTER_DSL', 'Router ADSL', 'Box de televisão'),
       s.NAME, m.MAKER, IFF(s.CODE = 'HANDSET', m.IS_5G, NULL),
       s.PRODUCT_ID, s.ACCESS_TYPE_CODE, IFF(s.CODE = 'SIM', s.IS_M2M, NULL), IFF(s.CODE = 'SIM', s.IS_PREPAID, NULL),
       s.CUSTOMER_ID, c.IS_BUSINESS, c.DISTRICT, s.MANUFACTURE_DATE, s.FROM_DATE, s.UNTIL_DATE,
       CASE WHEN s.DEACTIVATED IS NOT NULL THEN 'Desativado' WHEN s.LINE_END IS NOT NULL THEN 'Fim da linha' END,
       s.POWER_STATE = 1,
       ROUND(DATEDIFF(day, s.MANUFACTURE_DATE, COALESCE(s.UNTIL_DATE, ld.END_DATE)) / 365.25, 1)
FROM s
CROSS JOIN last_day ld
LEFT JOIN m ON m.MODEL = s.NAME AND m.ITEM_TYPE_CODE = s.CODE
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = s.CUSTOMER_ID;

-- -----------------------------------------------------------------------------
-- FCT_DEVICE_MONTH: equipment in service at each month end, and installed and removed in the
-- month, by type, manufacturer and district.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_DEVICE_MONTH (
    MONTH_START        DATE        NOT NULL,
    DEVICE_TYPE_CODE   VARCHAR     NOT NULL COMMENT 'SIM, HANDSET, ONT_ROUTER, ROUTER_DSL or TV_BOX',
    DEVICE_TYPE        VARCHAR     NOT NULL COMMENT 'Cartão SIM, Telemóvel, Router de fibra (ONT), Router ADSL or Box de televisão',
    MAKER              VARCHAR     NOT NULL COMMENT 'Manufacturer; n/d for SIM cards',
    IS_5G_CAPABLE      BOOLEAN     NOT NULL COMMENT 'Handsets: TRUE when the model supports 5G (FALSE for other equipment)',
    IS_M2M             BOOLEAN     NOT NULL COMMENT 'SIM cards: TRUE for M2M/IoT lines (FALSE for other equipment)',
    DISTRICT           VARCHAR     NOT NULL COMMENT 'District of the customer',
    IN_SERVICE_AT_END  NUMBER(10,0) NOT NULL COMMENT 'Devices in service at the month end',
    INSTALLED          NUMBER(10,0) NOT NULL COMMENT 'Devices that went into service in the month',
    REMOVED            NUMBER(10,0) NOT NULL COMMENT 'Devices that left service in the month',
    REPLACED           NUMBER(10,0) NOT NULL COMMENT 'Of them, deactivated while their line continued (a replacement SIM card)',
    CONSTRAINT PK_FCT_DEVICE_MONTH PRIMARY KEY (MONTH_START, DEVICE_TYPE_CODE, MAKER, IS_5G_CAPABLE, IS_M2M, DISTRICT) RELY
) COMMENT = 'Customer equipment in service at each month end, installed and removed in the month (PhysicalDevice)'
AS
SELECT m.MONTH_START, d.DEVICE_TYPE_CODE, d.DEVICE_TYPE, COALESCE(d.MAKER, 'n/d'), COALESCE(d.IS_5G_CAPABLE, FALSE), COALESCE(d.IS_M2M, FALSE),
       COALESCE(d.DISTRICT, 'n/d'),
       COUNT_IF(d.IN_SERVICE_FROM <= m.SNAPSHOT_DATE AND COALESCE(d.IN_SERVICE_UNTIL > m.SNAPSHOT_DATE, TRUE)),
       COUNT_IF(d.IN_SERVICE_FROM >= m.MONTH_START),
       COUNT_IF(d.IN_SERVICE_UNTIL <= m.SNAPSHOT_DATE),
       COUNT_IF(d.IN_SERVICE_UNTIL <= m.SNAPSHOT_DATE AND d.REMOVAL_REASON = 'Desativado')
FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH m
JOIN SID_ANALYTICS.SEMANTIC.FCT_DEVICE d
  ON d.IN_SERVICE_FROM <= m.SNAPSHOT_DATE AND COALESCE(d.IN_SERVICE_UNTIL >= m.MONTH_START, TRUE)
GROUP BY 1, 2, 3, 4, 5, 6, 7;

-- -----------------------------------------------------------------------------
-- FCT_NUMBER_MONTH: phone numbers in use at each month end, and brought into use, ported out
-- and released in the month, by kind, origin and district. A number is in use from the start
-- of the first line it served to the end of the last; at the end it is ported to another
-- operator or released into quarantine.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_NUMBER_MONTH (
    MONTH_START        DATE        NOT NULL,
    NUMBER_TYPE        VARCHAR     NOT NULL COMMENT 'Número móvel, Número fixo geográfico or Número M2M (the ResourceNumber specification)',
    NUMBER_ORIGIN      VARCHAR     NOT NULL COMMENT 'Numeração SnowTelco (its own ranges) or Portado de <operator>, e.g. Portado de MEO',
    IS_PORTED_IN       BOOLEAN     NOT NULL COMMENT 'TRUE for a number ported in from another operator',
    DISTRICT           VARCHAR     NOT NULL COMMENT 'District of the customer of its latest line',
    IN_USE_AT_END      NUMBER(10,0) NOT NULL COMMENT 'Numbers in use at the month end',
    BROUGHT_INTO_USE   NUMBER(10,0) NOT NULL COMMENT 'Numbers whose first line started in the month',
    PORTED_OUT         NUMBER(10,0) NOT NULL COMMENT 'Numbers ported to another operator in the month',
    RELEASED           NUMBER(10,0) NOT NULL COMMENT 'Numbers whose last line ended in the month without a port-out (into quarantine)',
    CONSTRAINT PK_FCT_NUMBER_MONTH PRIMARY KEY (MONTH_START, NUMBER_TYPE, NUMBER_ORIGIN, DISTRICT) RELY
) COMMENT = 'Phone numbers in use at each month end, brought into use, ported out and released in the month (ResourceNumber)'
AS
WITH n AS (
    SELECT rn.RESOURCE_NUMBER_ID, rs.NAME AS NUMBER_TYPE, SPLIT_PART(rn.DESCRIPTION, ' | ', 1) AS ORIGIN,
           TRY_TO_DATE(REGEXP_SUBSTR(rn.DESCRIPTION, 'portado para outro operador em ([0-9]{4}-[0-9]{2}-[0-9]{2})', 1, 1, 'e', 1)) AS PORTED_OUT_DATE,
           MIN(p.VALID_FOR_START_DATE_TIME)::DATE AS FROM_DATE,
           IFF(COUNT_IF(p.VALID_FOR_END_DATE_TIME IS NULL) > 0, NULL, MAX(p.VALID_FOR_END_DATE_TIME)::DATE) AS UNTIL_DATE,
           MAX_BY(p.CUSTOMER_ID, p.VALID_FOR_START_DATE_TIME) AS CUSTOMER_ID
    FROM SID_ANALYTICS.RESOURCE.RESOURCE_NUMBER rn
    JOIN SID_ANALYTICS.RESOURCE.RESOURCE_SPECIFICATION rs ON rs.RESOURCE_SPECIFICATION_ID = rn.RESOURCE_NUMBER_SPECIFICATION_ID
    JOIN SID_ANALYTICS.PRODUCT.PRODUCT_REALIZED_AS_RESOURCE pr ON pr.RESOURCE_ID = rn.RESOURCE_NUMBER_ID
    JOIN SID_ANALYTICS.PRODUCT.ATOMIC_PRODUCT p ON p.ATOMIC_PRODUCT_ID = pr.PRODUCT_ID
    GROUP BY 1, 2, 3, 4
)
SELECT m.MONTH_START, n.NUMBER_TYPE, n.ORIGIN, n.ORIGIN LIKE 'Portado de%', COALESCE(c.DISTRICT, 'n/d'),
       COUNT_IF(n.FROM_DATE <= m.SNAPSHOT_DATE AND COALESCE(n.UNTIL_DATE > m.SNAPSHOT_DATE, TRUE)),
       COUNT_IF(n.FROM_DATE >= m.MONTH_START),
       COUNT_IF(n.UNTIL_DATE <= m.SNAPSHOT_DATE AND n.PORTED_OUT_DATE IS NOT NULL),
       COUNT_IF(n.UNTIL_DATE <= m.SNAPSHOT_DATE AND n.PORTED_OUT_DATE IS NULL)
FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH m
JOIN n ON n.FROM_DATE <= m.SNAPSHOT_DATE AND COALESCE(n.UNTIL_DATE >= m.MONTH_START, TRUE)
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = n.CUSTOMER_ID
GROUP BY 1, 2, 3, 4, 5;
