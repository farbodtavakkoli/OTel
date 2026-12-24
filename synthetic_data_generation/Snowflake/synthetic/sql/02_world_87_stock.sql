-- =============================================================================
-- SnowTelco world model, part 8d: stock. Items are the equipment the world already
-- hands out (SIM cards, fibre routers, TV boxes, handsets); locations are the
-- central warehouse (Carregado, Alenquer), five regional warehouses and the
-- SnowTelco shops (more in bigger municipalities). Month-end stock levels follow
-- the real device activations: shops hold SIMs and handsets on sale, warehouses
-- hold everything; new iPhones sell out after their September launch and best
-- sellers run short around Black Friday. Low stock triggers restock requests.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Stock items: one per equipment model.
CREATE OR REPLACE TABLE W_STOCK_ITEM AS
WITH m AS (
  SELECT DISTINCT d.DEVICE_TYPE, COALESCE(d.BRAND, '') AS BRAND, d.MODEL FROM W_DEVICE d
)
SELECT ROW_NUMBER() OVER (ORDER BY m.DEVICE_TYPE, m.BRAND, m.MODEL) AS ITEM_N, m.DEVICE_TYPE, NULLIF(m.BRAND, '') AS BRAND, m.MODEL,
       h.LAUNCH_DATE, h.LAUNCH_PRICE_EUR,
       CASE m.DEVICE_TYPE WHEN 'SIM' THEN 'SIM-USIM5G' WHEN 'HANDSET' THEN 'TLM-' || UPPER(LEFT(m.BRAND, 3)) || '-' || ROW_NUMBER() OVER (PARTITION BY m.DEVICE_TYPE ORDER BY m.BRAND, m.MODEL)
            ELSE UPPER(REPLACE(m.MODEL, ' ', '')) END AS SKU
FROM m LEFT JOIN REF_HANDSET h ON m.DEVICE_TYPE = 'HANDSET' AND h.BRAND = m.BRAND AND h.MODEL = m.MODEL;

-- Locations: warehouses and shops (one per ~55,000 residents in municipalities of 40,000+).
CREATE OR REPLACE TABLE W_STOCK_LOCATION AS
WITH wh AS (
  SELECT column1 AS LOC_N, column2 AS KIND, column3 AS NAME, column4 AS DICOFRE, column5 AS SERVES
  FROM VALUES
    (1, 'ARMAZEM_CENTRAL', 'Armazém central - Carregado (Alenquer)', '1101', 'ALL'),
    (2, 'ARMAZEM_REGIONAL', 'Armazém regional Norte - Maia', '1306', 'Porto|Braga|Viana do Castelo|Vila Real|Bragança'),
    (3, 'ARMAZEM_REGIONAL', 'Armazém regional Centro - Coimbra', '0603', 'Coimbra|Aveiro|Viseu|Guarda|Castelo Branco|Leiria'),
    (4, 'ARMAZEM_REGIONAL', 'Armazém regional Sul - Loulé', '0808', 'Faro|Beja|Évora|Portalegre|Setúbal|Santarém|Lisboa'),
    (5, 'ARMAZEM_REGIONAL', 'Armazém regional Madeira - Funchal', '3103', 'Região Autónoma da Madeira'),
    (6, 'ARMAZEM_REGIONAL', 'Armazém regional Açores - Ponta Delgada', '4203', 'Região Autónoma dos Açores')
), shops AS (
  SELECT m.DICOFRE, m.MUNICIPALITY, m.DISTRICT, k.INDEX + 1 AS K
  FROM W_MUNI m, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, GREATEST(1, FLOOR(m.POPULATION_2021 / 55000))::INT))) k
  WHERE m.POPULATION_2021 >= 40000
)
SELECT wh.LOC_N, wh.KIND, wh.NAME, COALESCE(m.DICOFRE, wh.DICOFRE) AS DICOFRE, m.DISTRICT, wh.SERVES
FROM wh LEFT JOIN W_MUNI m ON m.DICOFRE = wh.DICOFRE
UNION ALL
SELECT 100 + ROW_NUMBER() OVER (ORDER BY s.DICOFRE, s.K), 'LOJA',
       'Loja SnowTelco ' || s.MUNICIPALITY || IFF(COUNT(*) OVER (PARTITION BY s.DICOFRE) > 1, ' ' || s.K, ''),
       s.DICOFRE, s.DISTRICT, NULL
FROM shops s;

-- Street address of every location (real CTT street in its municipality; the central
-- warehouse is in the Carregado logistics area of Alenquer).
CREATE OR REPLACE TABLE W_STOCK_LOCATION_ADDRESS AS
WITH carregado AS (
  SELECT st.*, ROW_NUMBER() OVER (ORDER BY st.IDX) AS K, COUNT(*) OVER () AS N
  FROM W_STREET st WHERE st.DICOFRE = '1101' AND st.POSTAL_DESIGNATION = 'CARREGADO'
)
SELECT l.LOC_N, st.STREET_TYPE, st.STREET_NAME, 1 + FLOOR(EXP(2.2 + 0.9 * SYN_N(l.LOC_N, 'locdoor')))::INT AS DOOR_NUMBER,
       st.CP4, st.CP3, st.POSTAL_DESIGNATION, m.DISTRICT, m.REGION_TYPE
FROM W_STOCK_LOCATION l
JOIN W_MUNI m ON m.DICOFRE = l.DICOFRE
JOIN W_STREET st ON st.DICOFRE = l.DICOFRE AND st.IDX = 1 + FLOOR(SYN_U(l.LOC_N, 'locstreet') * m.N_STREETS)
WHERE l.KIND <> 'ARMAZEM_CENTRAL' OR NOT EXISTS (SELECT 1 FROM carregado)
UNION ALL
SELECT l.LOC_N, c.STREET_TYPE, c.STREET_NAME, 1 + FLOOR(EXP(2.2 + 0.9 * SYN_N(l.LOC_N, 'locdoor')))::INT,
       c.CP4, c.CP3, c.POSTAL_DESIGNATION, m.DISTRICT, m.REGION_TYPE
FROM W_STOCK_LOCATION l
JOIN W_MUNI m ON m.DICOFRE = l.DICOFRE
JOIN carregado c ON c.K = 1 + FLOOR(SYN_U(l.LOC_N, 'locstreet') * c.N)
WHERE l.KIND = 'ARMAZEM_CENTRAL';

-- Monthly demand per item: activations in the month, nationally and by shop. Shop
-- demand is the activations of customers in the shop's municipality bought in shops
-- (~34% of sales), split across the municipality's shops.
CREATE OR REPLACE TABLE W_STOCK_DEMAND AS
WITH act AS (
  SELECT si.ITEM_N, si.DEVICE_TYPE, DATE_TRUNC(month, d.INSTALL_DATE)::DATE AS MONTH_START, c.DICOFRE, m.DISTRICT, COUNT(*) AS N
  FROM W_DEVICE d
  JOIN W_STOCK_ITEM si ON si.DEVICE_TYPE = d.DEVICE_TYPE AND COALESCE(si.BRAND, '') = COALESCE(d.BRAND, '') AND si.MODEL = d.MODEL
  JOIN W_LINE l ON l.LINE_N = d.LINE_N
  JOIN W_CUSTOMER c ON c.CUST_N = l.CUST_N
  JOIN W_MUNI m ON m.DICOFRE = c.DICOFRE
  WHERE d.INSTALL_DATE >= (SELECT START_DATE FROM W_PARAM)
  GROUP BY 1, 2, 3, 4, 5
), shop_n AS (SELECT DICOFRE, COUNT(*) AS N_SHOPS FROM W_STOCK_LOCATION WHERE KIND = 'LOJA' GROUP BY 1)
-- Shops: SIM cards and handsets.
SELECT l.LOC_N, a.ITEM_N, a.MONTH_START, SUM(a.N) * 0.34 / MAX(sn.N_SHOPS) AS DEMAND
FROM act a JOIN shop_n sn ON sn.DICOFRE = a.DICOFRE
JOIN W_STOCK_LOCATION l ON l.KIND = 'LOJA' AND l.DICOFRE = a.DICOFRE
WHERE a.DEVICE_TYPE IN ('SIM', 'HANDSET')
GROUP BY 1, 2, 3
UNION ALL
-- Regional warehouses: routers and TV boxes for the technicians, SIMs and handsets for courier orders.
SELECT l.LOC_N, a.ITEM_N, a.MONTH_START, SUM(a.N) * IFF(a.DEVICE_TYPE IN ('SIM', 'HANDSET'), 0.40, 1.0)
FROM act a JOIN W_STOCK_LOCATION l ON l.KIND = 'ARMAZEM_REGIONAL' AND ARRAY_CONTAINS(a.DISTRICT::VARIANT, SPLIT(l.SERVES, '|'))
GROUP BY l.LOC_N, a.ITEM_N, a.MONTH_START, a.DEVICE_TYPE
UNION ALL
-- Central warehouse: replenishes everything.
SELECT 1, a.ITEM_N, a.MONTH_START, SUM(a.N) FROM act a GROUP BY 2, 3;

-- Month-end stock levels. Target cover: shops ~3 weeks, warehouses ~5 weeks of demand.
-- Launch shortage: an Apple model launched in the last 60 days sells out in ~45% of
-- shops; Black Friday (November) empties ~25% of shops for the five best sellers.
CREATE OR REPLACE TABLE W_STOCK_LEVEL AS
WITH b AS (
  SELECT d.*, l.KIND, si.DEVICE_TYPE, si.BRAND, si.LAUNCH_DATE,
         LAST_DAY(d.MONTH_START) AS INVENTORY_DATE,
         RANK() OVER (PARTITION BY d.LOC_N, d.MONTH_START ORDER BY d.DEMAND DESC) AS DEMAND_RANK
  FROM W_STOCK_DEMAND d JOIN W_STOCK_LOCATION l ON l.LOC_N = d.LOC_N JOIN W_STOCK_ITEM si ON si.ITEM_N = d.ITEM_N
  WHERE d.DEMAND >= 0.5
), s AS (
  SELECT b.*,
         b.KIND = 'LOJA' AND b.BRAND = 'Apple' AND DATEDIFF(day, b.LAUNCH_DATE, b.INVENTORY_DATE) BETWEEN 0 AND 60
           AND SYN_U2(b.LOC_N * 1000 + b.ITEM_N, DATEDIFF(month, '2020-01-01', b.MONTH_START), 'launchout') < 0.45 AS LAUNCH_OUT,
         b.KIND = 'LOJA' AND MONTH(b.MONTH_START) = 11 AND b.DEVICE_TYPE = 'HANDSET' AND b.DEMAND_RANK <= 5
           AND SYN_U2(b.LOC_N * 1000 + b.ITEM_N, DATEDIFF(month, '2020-01-01', b.MONTH_START), 'bfout') < 0.25 AS BF_OUT
  FROM b
)
SELECT s.LOC_N, s.ITEM_N, s.MONTH_START, s.INVENTORY_DATE, s.KIND, s.DEVICE_TYPE, ROUND(s.DEMAND, 1) AS DEMAND,
       -- At least one unit on display in shops, two in warehouses; ~2% ordinary stock-outs in
       -- shops and regional warehouses (the central warehouse is never empty).
       IFF(s.LAUNCH_OUT OR s.BF_OUT
             OR (s.KIND <> 'ARMAZEM_CENTRAL' AND SYN_U2(s.LOC_N * 1000 + s.ITEM_N, DATEDIFF(month, '2020-01-01', s.MONTH_START), 'nout') < 0.02), 0,
           GREATEST(IFF(s.KIND = 'LOJA', 1, 2),
                    ROUND(s.DEMAND * IFF(s.KIND = 'LOJA', 0.75, 1.25) * EXP(0.35 * SYN_N2(s.LOC_N * 1000 + s.ITEM_N, DATEDIFF(month, '2020-01-01', s.MONTH_START), 'qty'))))) AS QUANTITY,
       IFF(s.LAUNCH_OUT OR s.BF_OUT, CEIL(s.DEMAND * 0.3 * (1 + SYN_U2(s.LOC_N, s.ITEM_N, 'book'))), ROUND(s.DEMAND * 0.05)) AS BOOKED_QUANTITY,
       GREATEST(1, ROUND(s.DEMAND * IFF(s.KIND = 'LOJA', 0.35, 0.60))) AS REORDER_LEVEL,
       GREATEST(2, ROUND(s.DEMAND * IFF(s.KIND = 'LOJA', 0.75, 1.25))) AS REORDER_QUANTITY,
       s.LAUNCH_OUT, s.BF_OUT
FROM s;

UPDATE W_STOCK_LEVEL SET QUANTITY = 0 WHERE QUANTITY < 0;

-- Restock requests when a month ends below the reorder level (shops ask their regional
-- warehouse; warehouses ask the central one; the central one orders from the supplier).
CREATE OR REPLACE TABLE W_STOCK_REQUEST AS
SELECT ROW_NUMBER() OVER (ORDER BY sl.INVENTORY_DATE, sl.LOC_N, sl.ITEM_N) AS REQUEST_N, sl.LOC_N, sl.ITEM_N, sl.INVENTORY_DATE AS REQUESTED_DATE,
       DATEADD(day, IFF(sl.KIND = 'LOJA', 2, 5) + FLOOR(SYN_U2(sl.LOC_N, sl.ITEM_N, 'rsd') * 3)::INT
                    + IFF(sl.LAUNCH_OUT, 10, 0), sl.INVENTORY_DATE) AS FULFILLED_DATE,
       sl.REORDER_QUANTITY + sl.BOOKED_QUANTITY AS QUANTITY, sl.KIND,
       IFF(sl.KIND = 'LOJA', 'Reposição de loja', IFF(sl.KIND = 'ARMAZEM_REGIONAL', 'Reposição de armazém regional', 'Encomenda ao fornecedor'))::VARCHAR AS REQUEST_TYPE
FROM W_STOCK_LEVEL sl
WHERE sl.QUANTITY < sl.REORDER_LEVEL AND sl.INVENTORY_DATE < (SELECT END_DATE FROM W_PARAM);

SELECT IFF(COUNT_IF(QUANTITY < 0) > 0 OR COUNT(*) = 0,
           'CHECK FAILED (stock): negative stock rows ' || COUNT_IF(QUANTITY < 0),
           'stock OK: ' || (SELECT COUNT(*) FROM W_STOCK_ITEM) || ' items, ' || (SELECT COUNT(*) FROM W_STOCK_LOCATION) || ' locations ('
             || (SELECT COUNT_IF(KIND = 'LOJA') FROM W_STOCK_LOCATION) || ' shops); ' || COUNT(*) || ' month-end levels, '
             || COUNT_IF(QUANTITY = 0) || ' out of stock (' || COUNT_IF(LAUNCH_OUT) || ' iPhone launch, ' || COUNT_IF(BF_OUT) || ' Black Friday); '
             || (SELECT COUNT(*) FROM W_STOCK_REQUEST) || ' restock requests')
FROM W_STOCK_LEVEL;
