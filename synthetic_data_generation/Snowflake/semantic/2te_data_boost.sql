-- =============================================================================
-- Semantic layer: a data boost for long radio outages (SV_SERVICE_QUALITY)
-- When a radio site is down for more than 24 hours, should the mobile customers it left without
-- service get a free data pack, on top of the outage credit the law gives them? Whom can SID reach,
-- what would it cost, and what is it worth to the customer?
--   DATA_BOOST_INFO      the assumptions, one per row: the threshold (24 hours, as the outage credit of
--                        Lei 16/2022, art. 129.º), the pack (the 5 GB pack SnowTelco sells), its price
--                        and how often capped postpaid lines buy it, the energy a GB carried costs, and
--                        whom a boost can reach.
--   FCT_DATA_BOOST       one row per radio problem over 24 hours and customer it reached: how SID knows
--                        (the customer reported it, was credited for it, or only SID's record of the
--                        services it hit tells), its mobile lines in the month, whether a pack has a
--                        line to go on, and what giving it would cost and be worth.
--   FCT_DATA_BOOST_MONTH by month: the problems, the customers reached, the boosts and what they cost,
--                        against the outage credits paid.
-- Since data release V5, SID records the mobile services each radio problem hit: the lines homed on
-- the site with service while it was down (SERVICE_PROBLEM_HAS_AFFECTED_SERVICES). So a boost reaches
-- every customer of those lines, not only those who reported the problem or were credited for it. The
-- pack goes on a capped postpaid line: unlimited lines gain nothing and no pack is sold for prepaid.
-- What a boost costs is the energy of the data if all of it is used (at the average energy per GB, more
-- than one more GB costs) and the pack sales it takes the place of (the chance the line would have
-- bought one that month, at the pack's price); what it is worth to the customer is the pack's price.
-- The check grades the customers SID reaches against those the data was built with on each problem's
-- site (a mobile line homed on it, in service while it was down): that SID reaches every one of them;
-- and the credits against the outage credits SID books for those problems.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- DATA_BOOST_INFO: the assumptions of the data boost, one per row.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DATA_BOOST_INFO (
    ASSUMPTION_ORDER NUMBER(2,0)  NOT NULL COMMENT 'Order to show them in',
    ASSUMPTION_CODE  VARCHAR      NOT NULL COMMENT 'Code, e.g. PACK_PRICE',
    ASSUMPTION       VARCHAR      NOT NULL COMMENT 'What is assumed',
    VALUE            NUMBER(14,6) COMMENT 'Its value; NULL for a rule with no number',
    UNIT             VARCHAR      COMMENT 'Unit of the value',
    SOURCE           VARCHAR      NOT NULL COMMENT 'Where the value comes from (SID, or the law), or why there is none',
    IS_ESTIMATE      BOOLEAN      NOT NULL COMMENT 'TRUE for an assumption SID cannot confirm, FALSE for a value measured or set in SID',
    CONSTRAINT PK_DATA_BOOST_INFO PRIMARY KEY (ASSUMPTION_CODE) RELY
) COMMENT = 'Data boost for long radio outages: its assumptions, one a row: the threshold, the pack, its price and how often it is bought, and the energy a GB costs'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS DATA_FROM, MAX(SNAPSHOT_DATE) AS DATA_TO, MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_COMPLETE
    FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), pack AS (
    SELECT CHARGE_KIND_CODE AS CODE, ANY_VALUE(CHARGE_KIND) AS NAME, MEDIAN(AMOUNT_EUR) AS PRICE, MIN(USAGE_MONTH) AS FROM_MONTH
    FROM SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE WHERE CHARGE_KIND_CODE = 'UP-PACOTE-5GB' GROUP BY 1
), lines AS (
    -- the capped postpaid mobile lines of each complete month the pack was sold in
    SELECT DISTINCT u.MONTH_START, u.ACCESS_ID
    FROM SID_ANALYTICS.SEMANTIC.FCT_LINE_USAGE_MONTH u
    JOIN SID_ANALYTICS.SEMANTIC.DIM_COMPONENT k ON k.COMPONENT_ID = u.COMPONENT_ID
    CROSS JOIN pack CROSS JOIN cal
    WHERE u.MONTH_START BETWEEN pack.FROM_MONTH AND cal.LAST_COMPLETE AND k.ACCESS_TYPE_CODE = 'MOBILE'
      AND NOT k.IS_PREPAID AND NOT k.IS_M2M AND NOT k.IS_UNLIMITED_DATA AND k.DATA_ALLOWANCE_GB > 0
), bought AS (
    SELECT DISTINCT r.USAGE_MONTH AS MONTH_START, r.ACCESS_ID
    FROM SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE r JOIN pack ON pack.CODE = r.CHARGE_KIND_CODE
), buy AS (
    SELECT COUNT(b.ACCESS_ID)::FLOAT / COUNT(*) AS RATE
    FROM lines l LEFT JOIN bought b ON b.MONTH_START = l.MONTH_START AND b.ACCESS_ID = l.ACCESS_ID
), energy AS (
    -- the energy bills of the sites (COMMON.COST, one per site and month: CE-<site>-<YYYYMM>) against the data their cells carried
    SELECT YEAR(ANY_VALUE(cal.LAST_COMPLETE)) AS YR, SUM(e.EUR) / NULLIF(SUM(t.GB), 0) AS EUR_PER_GB
    FROM (SELECT TRY_TO_DATE(RIGHT(ID, 6), 'YYYYMM') AS M, SUM(DIRECT_COST) AS EUR FROM SID_ANALYTICS.COMMON.COST WHERE CATEGORY = 'Energia' GROUP BY 1) e
    JOIN (SELECT MONTH_START AS M, SUM(TRAFFIC_GB) AS GB FROM SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY GROUP BY 1) t ON t.M = e.M
    CROSS JOIN cal
    WHERE YEAR(e.M) = YEAR(cal.LAST_COMPLETE) AND e.M <= cal.LAST_COMPLETE
)
SELECT 1, 'OUTAGE_HOURS', 'Horas que um problema da rede rádio tem de durar para dar o pacote', 24, 'horas',
       'O limiar da compensação por falha do serviço (Lei 16/2022, art. 129.º): FCT_INCIDENT.IS_OVER_24H', FALSE
UNION ALL
SELECT 2, 'PACK_GB', 'Dados oferecidos: um ' || pack.NAME || ' (' || pack.CODE || ') numa linha pós-paga com plafond de dados',
       TRY_TO_NUMBER(REGEXP_SUBSTR(pack.NAME, '(\\d+) GB', 1, 1, 'e', 1)), 'GB',
       'O pacote de dados que a SnowTelco vende (FCT_RATED_USAGE), à venda desde ' || TO_VARCHAR(pack.FROM_MONTH, 'YYYY-MM')
         || '; as linhas ilimitadas nada ganham e não há pacote para o pré-pago', FALSE
FROM pack
UNION ALL
SELECT 3, 'PACK_PRICE', 'Preço do pacote, sem IVA: o que vale para o cliente', pack.PRICE, 'EUR',
       'Mediana do valor tarifado do pacote (FCT_RATED_USAGE)', FALSE
FROM pack
UNION ALL
SELECT 4, 'PACK_BUY_RATE', 'Parte das linhas pós-pagas com plafond que compram o pacote num mês: as vendas que a oferta substitui', buy.RATE, 'por mês (decimal)',
       'Meses completos em que o pacote se vendeu, de ' || TO_VARCHAR(pack.FROM_MONTH, 'YYYY-MM') || ' a ' || TO_VARCHAR(cal.LAST_COMPLETE, 'YYYY-MM')
         || ' (FCT_RATED_USAGE sobre FCT_LINE_USAGE_MONTH)', FALSE
FROM buy CROSS JOIN pack CROSS JOIN cal
UNION ALL
SELECT 5, 'ENERGY_EUR_PER_GB', 'Energia de um GB transportado: uma média, por isso um GB a mais custa menos', energy.EUR_PER_GB, 'EUR por GB',
       'Faturas de energia dos sites (COMMON.COST, Energia) sobre os dados das suas células (FCT_CELL_DAY), nos meses completos de ' || energy.YR, FALSE
FROM energy
UNION ALL
SELECT 6, 'ALL_USED', 'Os dados oferecidos são usados por inteiro', NULL, NULL,
       'Pressuposto: dá o custo de energia mais alto que a oferta pode ter', TRUE
UNION ALL
SELECT 7, 'REACH', 'A oferta chega a todos os clientes cujas linhas móveis o problema afetou: as linhas do site com serviço durante a falha', NULL, NULL,
       'Os serviços que o SID regista cada problema afetar (SERVICE_PROBLEM_HAS_AFFECTED_SERVICES, desde a versão de dados V5)', FALSE;

-- -----------------------------------------------------------------------------
-- FCT_DATA_BOOST: each radio problem over 24 hours and customer it reached, with the boost it
-- would get.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_DATA_BOOST (
    PROBLEM_ID         NUMBER(38,0) NOT NULL COMMENT 'Radio network problem over 24 hours (FCT_INCIDENT)',
    CUSTOMER_ID        NUMBER(38,0) NOT NULL COMMENT 'Customer it reached (FCT_INCIDENT_CUSTOMER)',
    PROBLEM_NUMBER     VARCHAR      NOT NULL COMMENT 'Problem number',
    RAISED_DATE        DATE         NOT NULL COMMENT 'Day the problem was raised',
    RAISED_MONTH       DATE         NOT NULL COMMENT 'Month the problem was raised',
    HOURS_DOWN         NUMBER(8,2)  COMMENT 'Hours to restore the site; NULL while open',
    EVENT              VARCHAR      COMMENT 'The storm, fire or blackout behind it; NULL for an ordinary fault',
    SITE_CODE          VARCHAR      COMMENT 'Site down',
    DISTRICT           VARCHAR      COMMENT 'District of the site',
    MUNICIPALITY       VARCHAR      COMMENT 'Municipality of the site',
    KNOWN_BY           VARCHAR      NOT NULL COMMENT 'Reportou (the customer contacted us or has a ticket), Creditado (credited for it) or Serviço afetado (only SID''s record of the services the problem hit)',
    IS_BUSINESS        BOOLEAN      NOT NULL COMMENT 'A business customer',
    SEGMENT_CODE       VARCHAR      COMMENT 'Segment code, e.g. RES_MOBILE, SME',
    CAPPED_LINES       NUMBER(5,0)  NOT NULL COMMENT 'Postpaid mobile lines with a data allowance in the month raised: the lines a pack adds to',
    UNLIMITED_LINES    NUMBER(5,0)  NOT NULL COMMENT 'Postpaid mobile lines with unlimited data',
    PREPAID_LINES      NUMBER(5,0)  NOT NULL COMMENT 'Prepaid lines: no pack is sold for them',
    ELIGIBILITY        VARCHAR      NOT NULL COMMENT 'Pacote de dados (a capped postpaid line to put it on), Só ilimitado, Só pré-pago or Sem linha móvel',
    BOOST_GB           NUMBER(4,0)  NOT NULL COMMENT 'Data given: one pack on one capped line; 0 when there is none',
    ENERGY_EUR         NUMBER(9,4)  NOT NULL COMMENT 'Energy of those GB if all are used, at the average EUR per GB: an upper bound',
    DISPLACED_PACK_EUR NUMBER(9,4)  NOT NULL COMMENT 'Pack sales it takes the place of: the pack''s price times the chance the line bought one in a month',
    BOOST_COST_EUR     NUMBER(9,4)  NOT NULL COMMENT 'What the boost costs: energy plus the sales it takes the place of',
    RETAIL_VALUE_EUR   NUMBER(8,2)  NOT NULL COMMENT 'What it is worth to the customer: the pack''s price',
    IS_CREDITED        BOOLEAN      NOT NULL COMMENT 'It got the outage credit for this problem',
    CREDIT_EUR         NUMBER(10,2) COMMENT 'That credit, EUR before VAT',
    CONSTRAINT PK_FCT_DATA_BOOST PRIMARY KEY (PROBLEM_ID, CUSTOMER_ID) RELY
) COMMENT = 'Data boost for long radio outages: each radio problem over 24 hours and customer it reached, how SID knows, its lines and the boost it would get'
AS
WITH info AS (
    SELECT MAX(IFF(ASSUMPTION_CODE = 'PACK_GB', VALUE, NULL)) AS PACK_GB, MAX(IFF(ASSUMPTION_CODE = 'PACK_PRICE', VALUE, NULL)) AS PACK_PRICE_EUR,
           MAX(IFF(ASSUMPTION_CODE = 'PACK_BUY_RATE', VALUE, NULL)) AS PACK_BUY_RATE, MAX(IFF(ASSUMPTION_CODE = 'ENERGY_EUR_PER_GB', VALUE, NULL)) AS ENERGY_EUR_PER_GB
    FROM SID_ANALYTICS.SEMANTIC.DATA_BOOST_INFO
), pc AS (
    SELECT i.PROBLEM_ID, ic.CUSTOMER_ID, i.PROBLEM_NUMBER, i.RAISED_DATE, i.RAISED_MONTH, i.HOURS_TO_RESTORE, i.EVENT, i.SITE_CODE, i.DISTRICT,
           i.MUNICIPALITY, ic.IMPACT_BASIS, ic.IS_BUSINESS, ic.IS_CREDITED, ic.CREDIT_EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_INCIDENT i
    JOIN SID_ANALYTICS.SEMANTIC.FCT_INCIDENT_CUSTOMER ic ON ic.PROBLEM_ID = i.PROBLEM_ID
    WHERE i.NETWORK = 'Rede rádio' AND i.IS_OVER_24H
), cm AS (
    SELECT DISTINCT CUSTOMER_ID, RAISED_MONTH FROM pc
), lines AS (
    -- each customer's mobile lines in the month the problem was raised
    SELECT u.CUSTOMER_ID, u.MONTH_START,
           COUNT(DISTINCT IFF(NOT k.IS_PREPAID AND NOT k.IS_M2M AND NOT k.IS_UNLIMITED_DATA AND k.DATA_ALLOWANCE_GB > 0, u.ACCESS_ID, NULL)) AS CAPPED,
           COUNT(DISTINCT IFF(NOT k.IS_PREPAID AND NOT k.IS_M2M AND k.IS_UNLIMITED_DATA, u.ACCESS_ID, NULL)) AS UNLIMITED,
           COUNT(DISTINCT IFF(k.IS_PREPAID, u.ACCESS_ID, NULL)) AS PREPAID
    FROM SID_ANALYTICS.SEMANTIC.FCT_LINE_USAGE_MONTH u
    JOIN cm ON cm.CUSTOMER_ID = u.CUSTOMER_ID AND cm.RAISED_MONTH = u.MONTH_START
    JOIN SID_ANALYTICS.SEMANTIC.DIM_COMPONENT k ON k.COMPONENT_ID = u.COMPONENT_ID AND k.ACCESS_TYPE_CODE = 'MOBILE'
    GROUP BY 1, 2
), x AS (
    SELECT pc.*, c.SEGMENT_CODE, COALESCE(l.CAPPED, 0) AS N_CAPPED, COALESCE(l.UNLIMITED, 0) AS N_UNLIMITED, COALESCE(l.PREPAID, 0) AS N_PREPAID,
           CASE WHEN N_CAPPED > 0 THEN 'Pacote de dados' WHEN N_UNLIMITED > 0 THEN 'Só ilimitado' WHEN N_PREPAID > 0 THEN 'Só pré-pago' ELSE 'Sem linha móvel' END AS ELIGIBILITY,
           IFF(N_CAPPED > 0, info.PACK_GB, 0) AS GB,
           IFF(N_CAPPED > 0, info.PACK_GB * info.ENERGY_EUR_PER_GB, 0) AS ENERGY,
           IFF(N_CAPPED > 0, info.PACK_BUY_RATE * info.PACK_PRICE_EUR, 0) AS DISPLACED,
           IFF(N_CAPPED > 0, info.PACK_PRICE_EUR, 0) AS VALUE_
    FROM pc
    CROSS JOIN info
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = pc.CUSTOMER_ID
    LEFT JOIN lines l ON l.CUSTOMER_ID = pc.CUSTOMER_ID AND l.MONTH_START = pc.RAISED_MONTH
)
SELECT PROBLEM_ID, CUSTOMER_ID, PROBLEM_NUMBER, RAISED_DATE, RAISED_MONTH, HOURS_TO_RESTORE, EVENT, SITE_CODE, DISTRICT, MUNICIPALITY,
       IMPACT_BASIS, IS_BUSINESS, SEGMENT_CODE, N_CAPPED, N_UNLIMITED, N_PREPAID, ELIGIBILITY, GB, ROUND(ENERGY, 4), ROUND(DISPLACED, 4),
       ROUND(ENERGY, 4) + ROUND(DISPLACED, 4), VALUE_, COALESCE(IS_CREDITED, FALSE), CREDIT_EUR
FROM x
ORDER BY RAISED_MONTH;

-- -----------------------------------------------------------------------------
-- FCT_DATA_BOOST_MONTH: by month, the boosts against the outage credits.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_DATA_BOOST_MONTH (
    MONTH_START         DATE         NOT NULL COMMENT 'Month the problems were raised',
    PROBLEMS            NUMBER(6,0)  NOT NULL COMMENT 'Radio problems over 24 hours with a customer they reached',
    CUSTOMER_PROBLEMS   NUMBER(9,0)  NOT NULL COMMENT 'Customers each reached, problem by problem',
    REPORTED            NUMBER(9,0)  NOT NULL COMMENT 'Of them, who reported it',
    CREDITED_ONLY       NUMBER(9,0)  NOT NULL COMMENT 'Of them, known from the outage credit and not a report',
    BOOSTS              NUMBER(9,0)  NOT NULL COMMENT 'Of them, with a capped postpaid line for a pack',
    BOOST_GB            NUMBER(12,0) NOT NULL COMMENT 'Data the boosts give, GB',
    ENERGY_EUR          NUMBER(12,2) NOT NULL COMMENT 'Energy of that data if all used, EUR: an upper bound',
    DISPLACED_PACK_EUR  NUMBER(12,2) NOT NULL COMMENT 'Pack sales the boosts take the place of, EUR before VAT',
    BOOST_COST_EUR      NUMBER(12,2) NOT NULL COMMENT 'What the boosts cost, EUR',
    RETAIL_VALUE_EUR    NUMBER(12,2) NOT NULL COMMENT 'What they are worth to the customers at the pack''s price, EUR before VAT',
    CREDITED            NUMBER(9,0)  NOT NULL COMMENT 'Customer-problems with the outage credit',
    CREDIT_EUR          NUMBER(12,2) NOT NULL COMMENT 'The outage credits paid for them, EUR before VAT',
    SERVICE_ONLY        NUMBER(9,0)  NOT NULL COMMENT 'Of the customers, known only from the services SID records the problem hitting: neither reported nor credited',
    CONSTRAINT PK_FCT_DATA_BOOST_MONTH PRIMARY KEY (MONTH_START) RELY
) COMMENT = 'Data boost for long radio outages: by month, the customers long radio problems reached, the boosts and what they cost, against the outage credits paid'
AS
SELECT m.MONTH_START, COUNT(DISTINCT b.PROBLEM_ID), COUNT(b.CUSTOMER_ID), COUNT_IF(b.KNOWN_BY = 'Reportou'), COUNT_IF(b.KNOWN_BY = 'Creditado'),
       COUNT_IF(b.BOOST_GB > 0), COALESCE(SUM(b.BOOST_GB), 0), COALESCE(ROUND(SUM(b.ENERGY_EUR), 2), 0), COALESCE(ROUND(SUM(b.DISPLACED_PACK_EUR), 2), 0),
       COALESCE(ROUND(SUM(b.BOOST_COST_EUR), 2), 0), COALESCE(SUM(b.RETAIL_VALUE_EUR), 0), COUNT_IF(b.IS_CREDITED), COALESCE(SUM(b.CREDIT_EUR), 0),
       COUNT_IF(b.KNOWN_BY = 'Serviço afetado')
FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH m
LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_DATA_BOOST b ON b.RAISED_MONTH = m.MONTH_START
GROUP BY m.MONTH_START;
