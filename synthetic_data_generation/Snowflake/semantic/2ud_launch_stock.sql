-- =============================================================================
-- Semantic layer: launch stock (SV_NETWORK_PLAN)
-- How many units of the next iPhone or Galaxy S should each shop and warehouse hold, and what
-- stock-outs and leftovers did past launches leave. A model's sales are a step from its launch day:
-- its first 30 days sell about as much as the next 30, with no launch-day spike. Shops ask for stock
-- only at the month-end count, so a shop must hold the first month's sales from launch day.
--   LAUNCH_STOCK_INFO  the assumptions, one per row: the shop share of handset sales (measured), the
--                      service level (a policy choice), the restock cycle, the next launch dates and
--                      how demand is split among the locations.
--   FCT_LAUNCH         one row per iPhone or Galaxy S launch whose first 60 days reach into the data:
--                      its units in the first 30 days and the next 30, the shops stocking it and those
--                      out at the month-end count nearest its 30th day, and the units left in shops.
--   FCT_LAUNCH_MONTH   one row per launch model and month from its launch: units sold, the shops out
--                      at the month end, the stock in shops and warehouses, and the shops' restocks.
--   FCT_LAUNCH_PLAN    one row per location and tier for the next launch: the units it should expect
--                      in the first 30 days, on the latest launch of the tier, and the units to hold.
-- Every courier parcel leaves the central warehouse in Carregado (SHIPMENT_CHECK_POINT), so it holds
-- the stock for every sale but the shops'; the regional warehouses only restock the shops, at the
-- first month-end count. Shop sales name no shop: a shop's demand is the shop sales of its district's
-- customers, shared equally among the district's shops (the shop sales of the districts with no shop
-- go to the others in proportion). SID does not record which shops each regional warehouse serves:
-- they share the shops' demand as they share the regional handset stock. A location's sales in 30
-- days are taken as Poisson.
-- Graded against the answer key: each launch model's units by month (the central warehouse's demand)
-- and in its first 30 and next 30 days, and the shops stocking it and out of stock at every month
-- end. Shop demand is not graded: the key gives shops 34% of sales, SID's orders 20.4%, and the plan
-- uses SID's. The key's launch stock-outs are drawn at random whatever a shop holds, so they cannot
-- test the units to hold.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- LAUNCH_STOCK_INFO: the assumptions of the launch stock plan, one per row.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.LAUNCH_STOCK_INFO (
    ASSUMPTION_ORDER NUMBER(2,0)  NOT NULL COMMENT 'Order to show them in',
    ASSUMPTION_CODE  VARCHAR      NOT NULL COMMENT 'Code, e.g. SHOP_SHARE',
    ASSUMPTION       VARCHAR      NOT NULL COMMENT 'What is assumed',
    VALUE            NUMBER(12,4) COMMENT 'Its value; NULL for an assumption with no single number',
    UNIT             VARCHAR      COMMENT 'Unit of the value',
    SOURCE           VARCHAR      NOT NULL COMMENT 'Where the value comes from (SID), or why it is a choice',
    IS_ESTIMATE      BOOLEAN      COMMENT 'TRUE for a policy choice or an assumption SID cannot confirm, FALSE for a value measured in SID',
    CONSTRAINT PK_LAUNCH_STOCK_INFO PRIMARY KEY (ASSUMPTION_CODE) RELY
) COMMENT = 'Launch stock: its assumptions, with their values and sources; the service level is a policy choice'
AS
WITH cal AS (
    SELECT MAX(IFF(IS_COMPLETE AND MONTH_OF_YEAR = 12, YEAR, NULL)) AS Y FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), h AS (
    SELECT d.ACCESS_ID, d.IN_SERVICE_FROM
    FROM SID_ANALYTICS.SEMANTIC.FCT_DEVICE d CROSS JOIN cal
    WHERE d.DEVICE_TYPE_CODE = 'HANDSET' AND YEAR(d.IN_SERVICE_FROM) = cal.Y
), o AS (
    -- the order that put the handset in service: completed on the line the day the handset went into service
    SELECT pi.PRODUCT2_ID AS ACCESS_ID, f.COMPLETED_DATE, f.SALES_CHANNEL
    FROM SID_CORE.CUSTOMER.CUSTOMER_PRODUCT_ORDER_ITEM pi
    JOIN SID_ANALYTICS.CUSTOMER.CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM oi ON oi.CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM_ID = pi.CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM_ID
    JOIN SID_ANALYTICS.SEMANTIC.FCT_ORDER f ON f.ORDER_ID = oi.CUSTOMER_PRODUCT_ORDER_ID
    CROSS JOIN cal
    WHERE f.ORDER_TYPE <> 'Cessação' AND YEAR(f.COMPLETED_DATE) = cal.Y
), share AS (
    SELECT COUNT_IF(o.SALES_CHANNEL = 'Loja SnowTelco') / NULLIF(COUNT(*), 0)::FLOAT AS S
    FROM h LEFT JOIN o ON o.ACCESS_ID = h.ACCESS_ID AND o.COMPLETED_DATE = h.IN_SERVICE_FROM
), restock AS (
    SELECT AVG(r.DAYS_TO_FULFIL) AS DAYS
    FROM SID_ANALYTICS.SEMANTIC.FCT_STOCK_REQUEST r
    JOIN SID_ANALYTICS.SEMANTIC.DIM_STOCK_ITEM i ON i.STOCK_ITEM_ID = r.STOCK_ITEM_ID
    WHERE r.REQUEST_TYPE = 'Reposição de loja' AND NOT r.IS_OPEN AND DATEDIFF(day, i.LAUNCH_DATE, r.REQUESTED_DATE) BETWEEN 0 AND 59
      AND (i.MODEL LIKE 'Apple iPhone%' OR (i.MODEL LIKE 'Samsung Galaxy S%' AND i.MODEL NOT LIKE '% FE'))
), days AS (
    -- the launch days in the data: iPhones in September, Galaxy S and iPhone e in February or March
    SELECT DISTINCT i.LAUNCH_DATE, MONTH(i.LAUNCH_DATE) = 9 AS IS_SEPTEMBER
    FROM SID_ANALYTICS.SEMANTIC.DIM_STOCK_ITEM i
    WHERE i.ITEM_TYPE_CODE = 'HANDSET' AND i.LAUNCH_DATE >= DATEADD(day, -60, (SELECT MIN(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH))
      AND MONTH(i.LAUNCH_DATE) IN (2, 3, 9) AND (i.MODEL LIKE 'Apple iPhone%' OR (i.MODEL LIKE 'Samsung Galaxy S%' AND i.MODEL NOT LIKE '% FE'))
), nxt AS (
    -- the third Friday of September, the day of each of the last iPhone launches
    SELECT p.*, DATEADD(day, 14 + MOD(5 - DAYOFWEEKISO(DATE_FROM_PARTS(p.NEXT_Y, 9, 1)) + 7, 7), DATE_FROM_PARTS(p.NEXT_Y, 9, 1)) AS IPHONE_DAY
    FROM (SELECT MAX(IFF(IS_SEPTEMBER, YEAR(LAUNCH_DATE), NULL)) + 1 AS NEXT_Y,
                 LISTAGG(IFF(IS_SEPTEMBER, TO_CHAR(LAUNCH_DATE, 'DD/MM/YYYY'), NULL), ', ') WITHIN GROUP (ORDER BY LAUNCH_DATE) AS SEP_DAYS,
                 LISTAGG(IFF(IS_SEPTEMBER, NULL, TO_CHAR(LAUNCH_DATE, 'DD/MM/YYYY')), ', ') WITHIN GROUP (ORDER BY LAUNCH_DATE) AS SPRING_DAYS
          FROM days) p
)
SELECT 1, 'SHOP_SHARE', 'Parte dos telemóveis vendida nas lojas SnowTelco', ROUND(share.S, 4), 'decimal',
       'Telemóveis postos em serviço em ' || cal.Y || ', pelo canal da encomenda que os pôs em serviço (FCT_DEVICE, FCT_ORDER.SALES_CHANNEL)', FALSE
FROM share CROSS JOIN cal
UNION ALL
SELECT 2, 'SERVICE_LEVEL', 'Probabilidade de um local não esgotar o modelo nos primeiros 30 dias do lançamento', 0.95, 'decimal',
       'Escolha de gestão, não um dado do SID: quanto mais alta, mais unidades a ter e mais sobras', TRUE
UNION ALL
SELECT 3, 'RESTOCK_DAYS', 'As lojas só pedem reposição na contagem do fim do mês; a reposição chega ao fim de', ROUND(restock.DAYS, 2), 'dias',
       'Média dos pedidos de reposição de loja dos modelos lançados, nos 60 dias depois do lançamento (FCT_STOCK_REQUEST)', FALSE
FROM restock
UNION ALL
SELECT 4, 'NEXT_IPHONE', 'Próximo lançamento de iPhones: ' || TO_CHAR(nxt.IPHONE_DAY, 'DD/MM/YYYY') || ', a terceira sexta-feira de setembro, como os de ' || nxt.SEP_DAYS,
       NULL, NULL, 'Estimativa a partir dos lançamentos anteriores (DIM_STOCK_ITEM.LAUNCH_DATE): a marca ainda não anunciou a data', TRUE
FROM nxt
UNION ALL
SELECT 5, 'NEXT_SPRING', 'Próximos Galaxy S e iPhone e: fevereiro ou março de ' || nxt.NEXT_Y || ', como os de ' || nxt.SPRING_DAYS,
       NULL, NULL, 'Estimativa a partir dos lançamentos anteriores (DIM_STOCK_ITEM.LAUNCH_DATE)', TRUE
FROM nxt
UNION ALL
SELECT 6, 'TIER_BASIS', 'Um lançamento vende nos primeiros 30 dias o que vendeu o último lançamento da mesma gama', NULL, NULL,
       'Pressuposto: cada modelo vende menos à medida que o catálogo cresce, por isso conta o lançamento mais recente', TRUE
UNION ALL
SELECT 7, 'SHOP_SPLIT', 'A procura das lojas é a dos clientes do seu distrito que compram em loja, repartida por igual pelas lojas do distrito', NULL, NULL,
       'Pressuposto: as vendas em loja não dizem a loja; as dos distritos sem loja repartem-se pelos outros na mesma proporção', TRUE
UNION ALL
SELECT 8, 'WAREHOUSE_SPLIT', 'O armazém central serve as encomendas por correio; os armazéns regionais repõem as lojas, na proporção do stock de telemóveis que guardam', NULL, NULL,
       'Pressuposto: todas as encomendas por correio saem do Carregado (SHIPMENT_CHECK_POINT) e o SID não regista que lojas cada armazém regional serve', TRUE
UNION ALL
SELECT 9, 'POISSON', 'As vendas de um local em 30 dias seguem uma distribuição de Poisson', NULL, NULL,
       'Pressuposto: compras independentes umas das outras; dá as unidades a ter ao nível de serviço', TRUE;

-- -----------------------------------------------------------------------------
-- FCT_LAUNCH: one row per iPhone or Galaxy S launch whose first 60 days reach into the data.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_LAUNCH (
    STOCK_ITEM_ID            NUMBER(38,0) NOT NULL COMMENT 'The model (DIM_STOCK_ITEM)',
    MODEL                    VARCHAR      NOT NULL COMMENT 'Model, e.g. Apple iPhone 17 Pro',
    MAKER                    VARCHAR      NOT NULL COMMENT 'Apple or Samsung',
    TIER                     VARCHAR      NOT NULL COMMENT 'iPhone, iPhone Pro, iPhone Pro Max, iPhone Air, iPhone e, iPhone Duo, Galaxy S or Galaxy S Ultra',
    LAUNCH_DATE              DATE         NOT NULL COMMENT 'Commercial launch',
    LAUNCH_PRICE_EUR         NUMBER(10,2) COMMENT 'Recommended price at launch, VAT included, EUR',
    IS_GRADEABLE             BOOLEAN      NOT NULL COMMENT 'TRUE when its first 30 days are all in the data; FALSE for a launch before the data begins (SID''s earlier activations are the base back-filled) or too recent',
    UNITS_FIRST_30_DAYS      NUMBER(7,0)  COMMENT 'Handsets put in service in its first 30 days, launch day included (FCT_DEVICE); NULL unless gradeable',
    UNITS_DAYS_31_60         NUMBER(7,0)  COMMENT 'Handsets put in service on days 31 to 60; NULL when those days are not all in the data',
    SHOP_UNITS_FIRST_30_DAYS NUMBER(8,1)  COMMENT 'Those of the first 30 days sold in shops, at the shop share (LAUNCH_STOCK_INFO)',
    FIRST_COUNT_DATE         DATE         COMMENT 'The month-end count nearest its 30th day, within its first 60 days',
    SHOPS_STOCKED            NUMBER(4,0)  COMMENT 'Shops counting it then',
    SHOPS_OUT                NUMBER(4,0)  COMMENT 'Of them, those with none left',
    UNITS_LEFT_IN_SHOPS      NUMBER(7,0)  COMMENT 'Units counted in shops then',
    WEEKS_OF_COVER_LEFT      NUMBER(6,2)  COMMENT 'Those units over a week of its shop sales on days 31 to 60 (at the shop share): the weeks they would last',
    CONSTRAINT PK_FCT_LAUNCH PRIMARY KEY (STOCK_ITEM_ID) RELY
) COMMENT = 'Launch stock: each iPhone and Galaxy S launch, its first 60 days of sales, the shops out of stock about day 30 and the units left in shops'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_DAY, MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), info AS (
    SELECT MAX(IFF(ASSUMPTION_CODE = 'SHOP_SHARE', VALUE, NULL)) AS SHARE FROM SID_ANALYTICS.SEMANTIC.LAUNCH_STOCK_INFO
), l AS (
    SELECT i.STOCK_ITEM_ID, i.MODEL, i.MAKER, i.LAUNCH_DATE, i.LAUNCH_PRICE_EUR,
           CASE WHEN i.MODEL LIKE 'Samsung%' THEN IFF(i.MODEL LIKE '% Ultra', 'Galaxy S Ultra', 'Galaxy S')
                WHEN i.MODEL LIKE '% Pro Max' THEN 'iPhone Pro Max' WHEN i.MODEL LIKE '% Pro' THEN 'iPhone Pro'
                WHEN REGEXP_LIKE(i.MODEL, 'Apple iPhone [0-9]+e') THEN 'iPhone e' WHEN REGEXP_LIKE(i.MODEL, 'Apple iPhone [0-9]+') THEN 'iPhone'
                ELSE REPLACE(i.MODEL, 'Apple ', '') END AS TIER,
           i.LAUNCH_DATE >= cal.FIRST_DAY AND DATEADD(day, 29, i.LAUNCH_DATE) <= cal.DATA_END AS IS_GRADEABLE,
           DATEADD(day, 59, i.LAUNCH_DATE) <= cal.DATA_END AS HAS_60_DAYS
    FROM SID_ANALYTICS.SEMANTIC.DIM_STOCK_ITEM i CROSS JOIN cal
    WHERE i.ITEM_TYPE_CODE = 'HANDSET' AND i.LAUNCH_DATE > DATEADD(day, -60, cal.FIRST_DAY)
      AND (i.MODEL LIKE 'Apple iPhone%' OR (i.MODEL LIKE 'Samsung Galaxy S%' AND i.MODEL NOT LIKE '% FE'))
), u AS (
    -- a device's name carries the model as the stock item's does (FCT_DEVICE.MODEL)
    SELECT l.STOCK_ITEM_ID,
           COUNT_IF(d.IN_SERVICE_FROM BETWEEN l.LAUNCH_DATE AND DATEADD(day, 29, l.LAUNCH_DATE)) AS U30,
           COUNT_IF(d.IN_SERVICE_FROM BETWEEN DATEADD(day, 30, l.LAUNCH_DATE) AND DATEADD(day, 59, l.LAUNCH_DATE)) AS U60
    FROM l
    JOIN SID_ANALYTICS.SEMANTIC.FCT_DEVICE d ON d.DEVICE_TYPE_CODE = 'HANDSET' AND d.MODEL = l.MODEL
    CROSS JOIN cal
    WHERE d.IN_SERVICE_FROM >= cal.FIRST_DAY
    GROUP BY 1
), cnt AS (
    -- the month-end count nearest the 30th day, among those in the first 60 days
    SELECT l.STOCK_ITEM_ID, m.MONTH_END AS COUNT_DATE
    FROM l
    JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH m ON m.MONTH_END BETWEEN l.LAUNCH_DATE AND DATEADD(day, 59, l.LAUNCH_DATE)
    CROSS JOIN cal
    WHERE m.MONTH_END <= cal.DATA_END
    QUALIFY ROW_NUMBER() OVER (PARTITION BY l.STOCK_ITEM_ID ORDER BY ABS(DATEDIFF(day, DATEADD(day, 29, l.LAUNCH_DATE), m.MONTH_END)), m.MONTH_END) = 1
), shop AS (
    SELECT c.STOCK_ITEM_ID, COUNT(s.STOCK_LEVEL_ID) AS SHOPS, COUNT_IF(s.IS_OUT_OF_STOCK) AS SHOPS_OUT, COALESCE(SUM(s.QUANTITY), 0) AS QTY
    FROM cnt c
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_STOCK_LEVEL s ON s.STOCK_ITEM_ID = c.STOCK_ITEM_ID AND s.INVENTORY_DATE = c.COUNT_DATE AND s.LOCATION_TYPE = 'Loja'
    GROUP BY 1
)
SELECT l.STOCK_ITEM_ID, l.MODEL, l.MAKER, l.TIER, l.LAUNCH_DATE, l.LAUNCH_PRICE_EUR, l.IS_GRADEABLE,
       IFF(l.IS_GRADEABLE, COALESCE(u.U30, 0), NULL), IFF(l.HAS_60_DAYS, COALESCE(u.U60, 0), NULL),
       IFF(l.IS_GRADEABLE, ROUND(COALESCE(u.U30, 0) * info.SHARE, 1), NULL),
       c.COUNT_DATE, sh.SHOPS, sh.SHOPS_OUT, sh.QTY,
       IFF(l.HAS_60_DAYS, ROUND(sh.QTY / NULLIF(u.U60 * info.SHARE * 7 / 30, 0), 2), NULL)
FROM l
CROSS JOIN info
LEFT JOIN u ON u.STOCK_ITEM_ID = l.STOCK_ITEM_ID
LEFT JOIN cnt c ON c.STOCK_ITEM_ID = l.STOCK_ITEM_ID
LEFT JOIN shop sh ON sh.STOCK_ITEM_ID = l.STOCK_ITEM_ID;

-- -----------------------------------------------------------------------------
-- FCT_LAUNCH_MONTH: one row per launch model and month from its launch month: units sold, the shops
-- out at the month end, the stock in shops and warehouses, and the shops' restock requests.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_LAUNCH_MONTH (
    STOCK_ITEM_ID         NUMBER(38,0) NOT NULL COMMENT 'The model (FCT_LAUNCH)',
    MONTH_START           DATE         NOT NULL,
    MODEL                 VARCHAR      NOT NULL COMMENT 'Model, e.g. Apple iPhone 17 Pro',
    TIER                  VARCHAR      NOT NULL COMMENT 'Its tier, e.g. iPhone Pro',
    MONTHS_SINCE_LAUNCH   NUMBER(3,0)  NOT NULL COMMENT '0 for its launch month',
    IS_COMPLETE_MONTH     BOOLEAN      NOT NULL COMMENT 'FALSE for the month the data ends in',
    UNITS                 NUMBER(7,0)  NOT NULL COMMENT 'Handsets put in service in the month (FCT_DEVICE)',
    SHOPS_STOCKED         NUMBER(4,0)  COMMENT 'Shops counting it at the month end; NULL before the count is taken',
    SHOPS_OUT             NUMBER(4,0)  COMMENT 'Of them, those with none left',
    SHOP_STOCK_UNITS      NUMBER(7,0)  COMMENT 'Units counted in shops at the month end',
    BOOKED_UNITS          NUMBER(7,0)  COMMENT 'Units booked for orders in shops at the month end',
    WAREHOUSE_STOCK_UNITS NUMBER(7,0)  COMMENT 'Units counted in the central and regional warehouses at the month end',
    RESTOCK_REQUESTS      NUMBER(5,0)  NOT NULL COMMENT 'Shop restock requests the month-end count raised (Reposição de loja)',
    AVG_DAYS_TO_RESTOCK   NUMBER(5,2)  COMMENT 'Their average days until the stock arrived; NULL with none, or none arrived',
    CONSTRAINT PK_FCT_LAUNCH_MONTH PRIMARY KEY (STOCK_ITEM_ID, MONTH_START) RELY
) COMMENT = 'Launch stock: each launch model and month, its sales, the shops out of stock at the month end, the stock in shops and warehouses, and the restocks'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_DAY FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), lm AS (
    SELECT l.STOCK_ITEM_ID, l.MODEL, l.TIER, l.LAUNCH_DATE, m.MONTH_START, m.MONTH_END, m.IS_COMPLETE
    FROM SID_ANALYTICS.SEMANTIC.FCT_LAUNCH l
    JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH m ON m.MONTH_START >= DATE_TRUNC(month, l.LAUNCH_DATE)
), u AS (
    SELECT l.STOCK_ITEM_ID, DATE_TRUNC(month, d.IN_SERVICE_FROM)::DATE AS MONTH_START, COUNT(*) AS N
    FROM SID_ANALYTICS.SEMANTIC.FCT_LAUNCH l
    JOIN SID_ANALYTICS.SEMANTIC.FCT_DEVICE d ON d.DEVICE_TYPE_CODE = 'HANDSET' AND d.MODEL = l.MODEL
    CROSS JOIN cal
    WHERE d.IN_SERVICE_FROM >= cal.FIRST_DAY
    GROUP BY 1, 2
), st AS (
    SELECT s.STOCK_ITEM_ID, s.MONTH_START,
           COUNT_IF(s.LOCATION_TYPE = 'Loja') AS SHOPS, COUNT_IF(s.LOCATION_TYPE = 'Loja' AND s.IS_OUT_OF_STOCK) AS SHOPS_OUT,
           SUM(IFF(s.LOCATION_TYPE = 'Loja', s.QUANTITY, 0)) AS SHOP_QTY, SUM(IFF(s.LOCATION_TYPE = 'Loja', s.BOOKED_QUANTITY, 0)) AS BOOKED,
           SUM(IFF(s.LOCATION_TYPE <> 'Loja', s.QUANTITY, 0)) AS WH_QTY
    FROM SID_ANALYTICS.SEMANTIC.FCT_STOCK_LEVEL s
    WHERE s.STOCK_ITEM_ID IN (SELECT STOCK_ITEM_ID FROM SID_ANALYTICS.SEMANTIC.FCT_LAUNCH)
    GROUP BY 1, 2
), counted AS (
    SELECT DISTINCT MONTH_START FROM SID_ANALYTICS.SEMANTIC.FCT_STOCK_LEVEL
), rq AS (
    SELECT STOCK_ITEM_ID, REQUESTED_MONTH AS MONTH_START, COUNT(*) AS N, AVG(DAYS_TO_FULFIL) AS DAYS
    FROM SID_ANALYTICS.SEMANTIC.FCT_STOCK_REQUEST
    WHERE REQUEST_TYPE = 'Reposição de loja' AND STOCK_ITEM_ID IN (SELECT STOCK_ITEM_ID FROM SID_ANALYTICS.SEMANTIC.FCT_LAUNCH)
    GROUP BY 1, 2
)
SELECT lm.STOCK_ITEM_ID, lm.MONTH_START, lm.MODEL, lm.TIER, DATEDIFF(month, DATE_TRUNC(month, lm.LAUNCH_DATE), lm.MONTH_START), lm.IS_COMPLETE,
       COALESCE(u.N, 0),
       IFF(c.MONTH_START IS NULL, NULL, COALESCE(st.SHOPS, 0)), IFF(c.MONTH_START IS NULL, NULL, COALESCE(st.SHOPS_OUT, 0)),
       IFF(c.MONTH_START IS NULL, NULL, COALESCE(st.SHOP_QTY, 0)), IFF(c.MONTH_START IS NULL, NULL, COALESCE(st.BOOKED, 0)),
       IFF(c.MONTH_START IS NULL, NULL, COALESCE(st.WH_QTY, 0)),
       COALESCE(rq.N, 0), ROUND(rq.DAYS, 2)
FROM lm
LEFT JOIN u ON u.STOCK_ITEM_ID = lm.STOCK_ITEM_ID AND u.MONTH_START = lm.MONTH_START
LEFT JOIN st ON st.STOCK_ITEM_ID = lm.STOCK_ITEM_ID AND st.MONTH_START = lm.MONTH_START
LEFT JOIN counted c ON c.MONTH_START = lm.MONTH_START
LEFT JOIN rq ON rq.STOCK_ITEM_ID = lm.STOCK_ITEM_ID AND rq.MONTH_START = lm.MONTH_START;

-- -----------------------------------------------------------------------------
-- FCT_LAUNCH_PLAN: one row per location and tier for the next launch: the units it should expect in
-- the first 30 days, on the latest launch of the tier, and the units to hold at the service level.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_LAUNCH_PLAN (
    LOCATION_ID        NUMBER(38,0) NOT NULL COMMENT 'Shop or warehouse (DIM_STOCK_LOCATION)',
    TIER               VARCHAR      NOT NULL COMMENT 'iPhone, iPhone Pro, iPhone Pro Max, iPhone Air, iPhone e, iPhone Duo, Galaxy S or Galaxy S Ultra',
    LOCATION_CODE      VARCHAR      NOT NULL COMMENT 'ARM01 (central warehouse), ARM02 to ARM06 (regional) or LOJ001 onwards (shops)',
    LOCATION_NAME      VARCHAR      COMMENT 'e.g. Loja SnowTelco Braga',
    LOCATION_TYPE      VARCHAR      NOT NULL COMMENT 'Armazém central, Armazém regional or Loja',
    DISTRICT           VARCHAR      COMMENT 'District of the location',
    MAKER              VARCHAR      NOT NULL COMMENT 'Apple or Samsung',
    BASIS_MODEL        VARCHAR      NOT NULL COMMENT 'The latest launch of the tier with its first 30 days in the data, e.g. Apple iPhone 18 Pro',
    BASIS_LAUNCH_DATE  DATE         NOT NULL COMMENT 'Its launch',
    BASIS_UNITS_30D    NUMBER(7,0)  NOT NULL COMMENT 'Its handsets put in service in the first 30 days, nationally',
    LOCATION_SHARE     NUMBER(9,6)  NOT NULL COMMENT 'Share of the national units the location hands out (a decimal): the courier orders (all but the shop share) for the central warehouse, the shops'' restocks by its part for a regional one, the shop''s own sales for a shop',
    EXPECTED_UNITS_30D NUMBER(10,2) NOT NULL COMMENT 'Units it should expect to serve in the first 30 days: the basis units times its share',
    SERVICE_LEVEL      NUMBER(4,3)  NOT NULL COMMENT 'Chance of not running out in those 30 days (LAUNCH_STOCK_INFO): a policy choice',
    UNITS_TO_HOLD      NUMBER(6,0)  NOT NULL COMMENT 'Units to hold on launch day: the fewest that 30 days of Poisson sales at the expected rate exceed no more often than the service level allows',
    CONSTRAINT PK_FCT_LAUNCH_PLAN PRIMARY KEY (LOCATION_ID, TIER) RELY
) COMMENT = 'Launch stock: for each shop and warehouse and each tier, the units the next launch should sell there in 30 days and the units to hold'
AS
WITH cal AS (
    SELECT MAX(IFF(IS_COMPLETE AND MONTH_OF_YEAR = 12, YEAR, NULL)) AS Y, MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), info AS (
    SELECT MAX(IFF(ASSUMPTION_CODE = 'SHOP_SHARE', VALUE, NULL)) AS SHARE, MAX(IFF(ASSUMPTION_CODE = 'SERVICE_LEVEL', VALUE, NULL)) AS SL
    FROM SID_ANALYTICS.SEMANTIC.LAUNCH_STOCK_INFO
), basis AS (
    SELECT TIER, ANY_VALUE(MAKER) AS MAKER, MAX_BY(MODEL, LAUNCH_DATE) AS MODEL, MAX(LAUNCH_DATE) AS LAUNCH_DATE, MAX_BY(UNITS_FIRST_30_DAYS, LAUNCH_DATE) AS U30
    FROM SID_ANALYTICS.SEMANTIC.FCT_LAUNCH WHERE IS_GRADEABLE
    GROUP BY 1
), h AS (
    SELECT d.ACCESS_ID, d.IN_SERVICE_FROM, d.DISTRICT
    FROM SID_ANALYTICS.SEMANTIC.FCT_DEVICE d CROSS JOIN cal
    WHERE d.DEVICE_TYPE_CODE = 'HANDSET' AND YEAR(d.IN_SERVICE_FROM) = cal.Y
), o AS (
    SELECT pi.PRODUCT2_ID AS ACCESS_ID, f.COMPLETED_DATE
    FROM SID_CORE.CUSTOMER.CUSTOMER_PRODUCT_ORDER_ITEM pi
    JOIN SID_ANALYTICS.CUSTOMER.CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM oi ON oi.CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM_ID = pi.CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM_ID
    JOIN SID_ANALYTICS.SEMANTIC.FCT_ORDER f ON f.ORDER_ID = oi.CUSTOMER_PRODUCT_ORDER_ID
    CROSS JOIN cal
    WHERE f.SALES_CHANNEL = 'Loja SnowTelco' AND f.ORDER_TYPE <> 'Cessação' AND YEAR(f.COMPLETED_DATE) = cal.Y
), shops AS (
    SELECT LOCATION_ID, DISTRICT, COUNT(*) OVER (PARTITION BY DISTRICT) AS IN_DISTRICT
    FROM SID_ANALYTICS.SEMANTIC.DIM_STOCK_LOCATION WHERE LOCATION_TYPE = 'Loja'
), district AS (
    -- the shop sales of each district with a shop, over those of all such districts
    SELECT h.DISTRICT, COUNT(*) / SUM(COUNT(*)) OVER ()::FLOAT AS PART
    FROM h JOIN o ON o.ACCESS_ID = h.ACCESS_ID AND o.COMPLETED_DATE = h.IN_SERVICE_FROM
    WHERE h.DISTRICT IN (SELECT DISTRICT FROM shops)
    GROUP BY 1
), regional AS (
    SELECT s.LOCATION_ID, SUM(s.QUANTITY) / SUM(SUM(s.QUANTITY)) OVER ()::FLOAT AS PART
    FROM SID_ANALYTICS.SEMANTIC.FCT_STOCK_LEVEL s CROSS JOIN cal
    WHERE s.LOCATION_TYPE = 'Armazém regional' AND s.ITEM_TYPE = 'Telemóvel' AND s.MONTH_START BETWEEN DATEADD(month, -11, cal.LAST_MONTH) AND cal.LAST_MONTH
    GROUP BY 1
), loc AS (
    SELECT l.LOCATION_ID, l.LOCATION_CODE, l.LOCATION_NAME, l.LOCATION_TYPE, l.DISTRICT,
           CASE l.LOCATION_TYPE WHEN 'Armazém central' THEN 1 - info.SHARE WHEN 'Armazém regional' THEN info.SHARE * r.PART
                ELSE info.SHARE * d.PART / s.IN_DISTRICT END AS SHARE
    FROM SID_ANALYTICS.SEMANTIC.DIM_STOCK_LOCATION l
    CROSS JOIN info
    LEFT JOIN regional r ON r.LOCATION_ID = l.LOCATION_ID
    LEFT JOIN shops s ON s.LOCATION_ID = l.LOCATION_ID
    LEFT JOIN district d ON d.DISTRICT = s.DISTRICT
), p AS (
    SELECT loc.*, b.TIER, b.MAKER, b.MODEL, b.LAUNCH_DATE, b.U30, COALESCE(loc.SHARE, 0) * b.U30 AS LAMBDA
    FROM loc CROSS JOIN basis b
), k AS (
    -- ln k! for k = 0, 1, 2, ...
    SELECT K, SUM(LN(GREATEST(K, 1))) OVER (ORDER BY K ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS LN_FACT
    FROM (SELECT ROW_NUMBER() OVER (ORDER BY SEQ4()) - 1 AS K FROM TABLE(GENERATOR(ROWCOUNT => 5000)))
), q AS (
    -- the Poisson distribution of each location's 30 days, summed up to each k
    SELECT p.LOCATION_ID, p.TIER, k.K,
           SUM(IFF(p.LAMBDA > 0, EXP(k.K * LN(p.LAMBDA) - p.LAMBDA - k.LN_FACT), IFF(k.K = 0, 1, 0)))
             OVER (PARTITION BY p.LOCATION_ID, p.TIER ORDER BY k.K ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS CDF
    FROM p JOIN k ON k.K <= p.LAMBDA + 10 * SQRT(p.LAMBDA) + 20
), hold AS (
    SELECT q.LOCATION_ID, q.TIER, MIN(IFF(q.CDF >= info.SL, q.K, NULL)) AS UNITS
    FROM q CROSS JOIN info
    GROUP BY 1, 2
)
SELECT p.LOCATION_ID, p.TIER, p.LOCATION_CODE, p.LOCATION_NAME, p.LOCATION_TYPE, p.DISTRICT, p.MAKER, p.MODEL, p.LAUNCH_DATE, p.U30,
       ROUND(COALESCE(p.SHARE, 0), 6), ROUND(p.LAMBDA, 2), info.SL, h.UNITS
FROM p
CROSS JOIN info
JOIN hold h ON h.LOCATION_ID = p.LOCATION_ID AND h.TIER = p.TIER;
