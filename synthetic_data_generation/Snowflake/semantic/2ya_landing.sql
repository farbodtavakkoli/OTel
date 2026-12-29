-- =============================================================================
-- Semantic layer: year-end landing (SV_FINANCE)
-- Where the year will land against the annual plan, KPI by KPI, from the year's first ten months: the
-- figures the executive scorecard shows, each forecast for November and December by a stated method and
-- tested by running the same method on 2025, whose November and December are known. SID has no November
-- 2026 bill run yet, so October is the last month of revenue for both years.
--   FCT_LANDING_MONTH  one row per KPI and month: the actual (as the semantic views define it), the plan's
--                      target, and the forecast for November and December of 2025 (the test) and 2026.
--   FCT_LANDING        one row per KPI and year: the actual to October, the forecast for November and
--                      December, the landing against the plan, and for 2025 the actual year and the error.
-- The methods, the same for both years:
--   Receita retalhista       October times last year's November/October and December/October ratios;
--   Novos clientes           the sales calendar forecast of new customers' first orders (2wa_sales_calendar.sql);
--   Clientes perdidos        the year's average month to October (last year's ratios carry the 2024 launch of a
--                            low-cost rival and miss by far);
--   Reclamações escritas     the average of August to October; a price update letter in December, as in 2025,
--                            adds a wave this does not foresee;
--   Clientes ativos, Cartões SIM móveis, Banda larga fixa   October plus the year's average monthly change;
--   Nível de serviço, Disponibilidade das células           the median month to October.
-- A flow lands at the year's sum, a stock at its December value, a rate at the average of its months.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_LANDING_MONTH: one row per KPI and month.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_LANDING_MONTH (
    KPI_ORDER           NUMBER(2,0)  NOT NULL COMMENT 'Order of the scorecard',
    KPI_CODE            VARCHAR      NOT NULL COMMENT 'RECEITA, CLIENTES, ADESOES, CESSACOES, SIMS, BANDA_LARGA, NIVEL_SERVICO, DISPONIBILIDADE or RECLAMACOES',
    KPI                 VARCHAR      NOT NULL COMMENT 'The KPI in words, e.g. Receita retalhista, Clientes perdidos',
    KPI_KIND            VARCHAR      NOT NULL COMMENT 'Fluxo (summed over the year), Saldo (at the month end) or Taxa (a share or percentage)',
    BETTER              VARCHAR      NOT NULL COMMENT 'Acima (higher is better) or Abaixo',
    MONTH_START         DATE         NOT NULL COMMENT 'Month',
    ACTUAL              NUMBER(18,4) COMMENT 'The month''s actual, as the semantic views define it; NULL for a month without it',
    TARGET              NUMBER(18,4) COMMENT 'The annual plan''s target for the month',
    FORECAST            NUMBER(18,4) COMMENT 'The forecast for November or December, from the year''s months to October',
    CONSTRAINT PK_FCT_LANDING_MONTH PRIMARY KEY (KPI_CODE, MONTH_START) RELY
) COMMENT = 'Year-end landing: each scorecard KPI by month, its actual, the plan''s target and the forecast for November and December'
AS
WITH cust AS (
    -- the scorecard's KPIs as the semantic views define them (SV_CUSTOMER_BASE, SV_REVENUE, SV_CARE, SV_NETWORK), read from
    -- their tables: this file is built before the views
    SELECT MONTH_START, COUNT_IF(IS_ACQUIRED) AS CUSTOMERS_ACQUIRED, COUNT_IF(IS_CHURNED) AS CUSTOMERS_CHURNED, COUNT_IF(IS_ACTIVE_AT_END) AS ACTIVE_CUSTOMERS
    FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH GROUP BY 1
), acc AS (
    SELECT MONTH_START, COUNT_IF(IS_ACTIVE_AT_END AND ACCESS_TYPE_CODE = 'MOBILE' AND NOT IS_M2M) AS ACTIVE_MOBILE_SIMS,
           COUNT_IF(IS_ACTIVE_AT_END AND ACCESS_TYPE_CODE = 'BROADBAND') AS ACTIVE_FIXED_BROADBAND
    FROM SID_ANALYTICS.SEMANTIC.FCT_ACCESS_MONTH GROUP BY 1
), rev AS (
    -- retail revenue: bill lines without VAT by bill month, plus prepaid top-ups without VAT
    SELECT MONTH_START, SUM(EUR) AS RETAIL_REVENUE
    FROM (SELECT BILL_MONTH AS MONTH_START, SUM(IFF(IS_VAT, 0, AMOUNT_EUR)) AS EUR FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE GROUP BY 1
          UNION ALL
          SELECT TOPUP_MONTH, SUM(AMOUNT_NET_EUR) FROM SID_ANALYTICS.SEMANTIC.FCT_TOPUP GROUP BY 1)
    GROUP BY 1
), care AS (
    SELECT k.MONTH_START, k.N AS COMPLAINT_COUNT, q.SL AS SERVICE_LEVEL_60S
    FROM (SELECT FILED_MONTH AS MONTH_START, COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT WHERE FILED_MONTH IS NOT NULL GROUP BY 1) k
    FULL JOIN (SELECT d.MONTH_START, SUM(q.ANSWERED_WITHIN_60S) / NULLIF(SUM(q.CALLS_ANSWERED) + SUM(q.CALLS_ABANDONED), 0) AS SL
               FROM SID_ANALYTICS.SEMANTIC.FCT_QUEUE_INTERVAL q JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_DAY d ON d.DAY = q.INTERVAL_DAY GROUP BY 1) q
      ON q.MONTH_START = k.MONTH_START
), net AS (
    SELECT MONTH_START, AVG(AVAILABILITY_PCT) AS AVG_AVAILABILITY FROM SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY GROUP BY 1
), cal AS (
    SELECT m.MONTH_START, m.IS_COMPLETE,
           -- a month without its bill run has no revenue yet
           m.MONTH_START <= (SELECT MAX(BILL_MONTH) FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE WHERE NOT IS_CREDIT_NOTE AND BILL_DATE IS NOT NULL) AS HAS_BILL_RUN
    FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH m
), kpi AS (
    SELECT column1 AS KPI_ORDER, column2 AS KPI_CODE, column3 AS KPI, column4 AS KPI_KIND, column5 AS BETTER FROM VALUES
      (1, 'RECEITA', 'Receita retalhista', 'Fluxo', 'Acima'), (2, 'CLIENTES', 'Clientes ativos', 'Saldo', 'Acima'),
      (3, 'ADESOES', 'Novos clientes', 'Fluxo', 'Acima'), (4, 'CESSACOES', 'Clientes perdidos', 'Fluxo', 'Abaixo'),
      (5, 'SIMS', 'Cartões SIM móveis', 'Saldo', 'Acima'), (6, 'BANDA_LARGA', 'Banda larga fixa', 'Saldo', 'Acima'),
      (7, 'NIVEL_SERVICO', 'Chamadas atendidas em 60 s', 'Taxa', 'Acima'), (8, 'DISPONIBILIDADE', 'Disponibilidade das células', 'Taxa', 'Acima'),
      (9, 'RECLAMACOES', 'Reclamações escritas', 'Fluxo', 'Abaixo')
), a AS (
    -- each KPI's actual by complete month (revenue only where the month's bill run is in the data)
    SELECT k.*, c.MONTH_START,
           CASE WHEN NOT c.IS_COMPLETE THEN NULL
                WHEN k.KPI_CODE = 'RECEITA' THEN IFF(c.HAS_BILL_RUN, r.RETAIL_REVENUE, NULL)
                WHEN k.KPI_CODE = 'CLIENTES' THEN cu.ACTIVE_CUSTOMERS WHEN k.KPI_CODE = 'ADESOES' THEN cu.CUSTOMERS_ACQUIRED
                WHEN k.KPI_CODE = 'CESSACOES' THEN cu.CUSTOMERS_CHURNED WHEN k.KPI_CODE = 'SIMS' THEN ac.ACTIVE_MOBILE_SIMS
                WHEN k.KPI_CODE = 'BANDA_LARGA' THEN ac.ACTIVE_FIXED_BROADBAND WHEN k.KPI_CODE = 'NIVEL_SERVICO' THEN ca.SERVICE_LEVEL_60S
                WHEN k.KPI_CODE = 'DISPONIBILIDADE' THEN n.AVG_AVAILABILITY WHEN k.KPI_CODE = 'RECLAMACOES' THEN ca.COMPLAINT_COUNT END AS ACTUAL,
           CASE k.KPI_CODE WHEN 'RECEITA' THEN p.RETAIL_REVENUE_TARGET WHEN 'CLIENTES' THEN p.ACTIVE_CUSTOMERS_TARGET WHEN 'ADESOES' THEN p.CUSTOMERS_ACQUIRED_TARGET
                WHEN 'CESSACOES' THEN p.CUSTOMERS_CHURNED_TARGET WHEN 'SIMS' THEN p.MOBILE_SIMS_TARGET WHEN 'BANDA_LARGA' THEN p.FIXED_BROADBAND_TARGET
                WHEN 'NIVEL_SERVICO' THEN p.SERVICE_LEVEL_60S_TARGET WHEN 'DISPONIBILIDADE' THEN p.CELL_AVAILABILITY_TARGET WHEN 'RECLAMACOES' THEN p.COMPLAINTS_TARGET END AS TARGET
    FROM kpi k CROSS JOIN cal c
    LEFT JOIN cust cu ON cu.MONTH_START = c.MONTH_START
    LEFT JOIN acc ac ON ac.MONTH_START = c.MONTH_START
    LEFT JOIN rev r ON r.MONTH_START = c.MONTH_START
    LEFT JOIN care ca ON ca.MONTH_START = c.MONTH_START
    LEFT JOIN net n ON n.MONTH_START = c.MONTH_START
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_PLAN_MONTH p ON p.MONTH_START = c.MONTH_START
), months_ahead AS (
    -- the months to forecast: November and December of each plan year, from its months to October
    SELECT y.YEAR, DATE_FROM_PARTS(y.YEAR, m.M, 1) AS MONTH_START, m.M - 10 AS K
    FROM (SELECT DISTINCT PLAN_YEAR AS YEAR FROM SID_ANALYTICS.SEMANTIC.FCT_PLAN_MONTH) y
    CROSS JOIN (SELECT column1 AS M FROM VALUES (11), (12)) m
), basis AS (
    SELECT a.KPI_CODE, YEAR(a.MONTH_START) AS YEAR,
           MAX(IFF(MONTH(a.MONTH_START) = 10, a.ACTUAL, NULL)) AS OCT_,
           MAX(IFF(MONTH(a.MONTH_START) = 1, a.ACTUAL, NULL)) AS JAN_,
           AVG(IFF(MONTH(a.MONTH_START) <= 10, a.ACTUAL, NULL)) AS AVG_TO_OCT,
           MEDIAN(IFF(MONTH(a.MONTH_START) <= 10, a.ACTUAL, NULL)) AS MEDIAN_TO_OCT,
           AVG(IFF(MONTH(a.MONTH_START) BETWEEN 8 AND 10, a.ACTUAL, NULL)) AS AVG_AUG_OCT,
           MAX(IFF(MONTH(a.MONTH_START) = 11, a.ACTUAL, NULL)) AS NOV_, MAX(IFF(MONTH(a.MONTH_START) = 12, a.ACTUAL, NULL)) AS DEC_
    FROM a GROUP BY 1, 2
), sales AS (
    -- the sales calendar's first orders by month: the test run for 2025, the forecast run after
    SELECT MONTH_START, SUM(IFF(YEAR(MONTH_START) = 2025, TEST_FORECAST, FORECAST)) AS N
    FROM SID_ANALYTICS.SEMANTIC.FCT_SALES_DAY GROUP BY 1
), f AS (
    SELECT b.KPI_CODE, m.MONTH_START,
           CASE b.KPI_CODE
                WHEN 'RECEITA' THEN b.OCT_ * IFF(m.K = 1, l.NOV_, l.DEC_) / NULLIF(l.OCT_, 0)
                WHEN 'ADESOES' THEN s.N
                WHEN 'CESSACOES' THEN b.AVG_TO_OCT
                WHEN 'RECLAMACOES' THEN b.AVG_AUG_OCT
                WHEN 'NIVEL_SERVICO' THEN b.MEDIAN_TO_OCT
                WHEN 'DISPONIBILIDADE' THEN b.MEDIAN_TO_OCT
                ELSE b.OCT_ + m.K * (b.OCT_ - b.JAN_) / 9 END AS FORECAST
    FROM months_ahead m
    JOIN basis b ON b.YEAR = m.YEAR
    LEFT JOIN basis l ON l.KPI_CODE = b.KPI_CODE AND l.YEAR = m.YEAR - 1
    LEFT JOIN sales s ON s.MONTH_START = m.MONTH_START
)
SELECT a.KPI_ORDER, a.KPI_CODE, a.KPI, a.KPI_KIND, a.BETTER, a.MONTH_START, a.ACTUAL, a.TARGET, f.FORECAST
FROM a
LEFT JOIN f ON f.KPI_CODE = a.KPI_CODE AND f.MONTH_START = a.MONTH_START
UNION ALL
-- the months to forecast past the end of the data (December 2026)
SELECT k.KPI_ORDER, k.KPI_CODE, k.KPI, k.KPI_KIND, k.BETTER, f.MONTH_START, NULL,
       CASE k.KPI_CODE WHEN 'RECEITA' THEN p.RETAIL_REVENUE_TARGET WHEN 'CLIENTES' THEN p.ACTIVE_CUSTOMERS_TARGET WHEN 'ADESOES' THEN p.CUSTOMERS_ACQUIRED_TARGET
            WHEN 'CESSACOES' THEN p.CUSTOMERS_CHURNED_TARGET WHEN 'SIMS' THEN p.MOBILE_SIMS_TARGET WHEN 'BANDA_LARGA' THEN p.FIXED_BROADBAND_TARGET
            WHEN 'NIVEL_SERVICO' THEN p.SERVICE_LEVEL_60S_TARGET WHEN 'DISPONIBILIDADE' THEN p.CELL_AVAILABILITY_TARGET WHEN 'RECLAMACOES' THEN p.COMPLAINTS_TARGET END,
       f.FORECAST
FROM f JOIN kpi k ON k.KPI_CODE = f.KPI_CODE
LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_PLAN_MONTH p ON p.MONTH_START = f.MONTH_START
WHERE f.MONTH_START NOT IN (SELECT MONTH_START FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH);

-- -----------------------------------------------------------------------------
-- FCT_LANDING: one row per KPI and plan year.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_LANDING (
    YEAR                NUMBER(4,0)  NOT NULL COMMENT 'Plan year: 2025 is the test (its November and December are known), 2026 the landing',
    KPI_ORDER           NUMBER(2,0)  NOT NULL COMMENT 'Order of the scorecard',
    KPI_CODE            VARCHAR      NOT NULL COMMENT 'The KPI as a code',
    KPI                 VARCHAR      NOT NULL COMMENT 'The KPI in words',
    KPI_KIND            VARCHAR      NOT NULL COMMENT 'Fluxo, Saldo or Taxa',
    BETTER              VARCHAR      NOT NULL COMMENT 'Acima or Abaixo',
    METHOD              VARCHAR      NOT NULL COMMENT 'How November and December are forecast',
    ACTUAL_TO_OCT       NUMBER(18,4) COMMENT 'Flow: January to October summed; stock: October; rate: the average month',
    FORECAST_NOV        NUMBER(18,4) COMMENT 'November''s forecast',
    FORECAST_DEC        NUMBER(18,4) COMMENT 'December''s forecast',
    LANDING             NUMBER(18,4) COMMENT 'Where the year lands: flow, the year''s sum; stock, December; rate, the average of its months',
    PLAN                NUMBER(18,4) COMMENT 'The plan for the year, on the same basis',
    LANDING_VS_PLAN     NUMBER(18,4) COMMENT 'Landing less plan',
    LANDING_VS_PLAN_PCT NUMBER(9,4)  COMMENT 'As a share of the plan (a decimal); for a rate, the gap in points',
    ACTUAL_NOV          NUMBER(18,4) COMMENT 'For the test year: November''s actual',
    ACTUAL_DEC          NUMBER(18,4) COMMENT 'For the test year: December''s actual',
    ACTUAL_YEAR         NUMBER(18,4) COMMENT 'For the test year: the year''s actual, on the landing''s basis',
    LANDING_ERROR_PCT   NUMBER(9,4)  COMMENT 'For the test year: landing less actual, as a share of the actual (a decimal; in points for a rate)',
    IS_ON_PLAN          BOOLEAN      COMMENT 'The landing is on the better side of the plan',
    CONSTRAINT PK_FCT_LANDING PRIMARY KEY (YEAR, KPI_CODE) RELY
) COMMENT = 'Year-end landing: each scorecard KPI''s landing against the plan, tested on 2025'
AS
WITH y AS (
    SELECT YEAR(MONTH_START) AS YEAR, KPI_ORDER, KPI_CODE, KPI, KPI_KIND, BETTER,
           SUM(IFF(MONTH(MONTH_START) <= 10, ACTUAL, 0)) AS FLOW_TO_OCT,
           MAX(IFF(MONTH(MONTH_START) = 10, ACTUAL, NULL)) AS OCT_,
           AVG(IFF(MONTH(MONTH_START) <= 10, ACTUAL, NULL)) AS RATE_TO_OCT,
           MAX(IFF(MONTH(MONTH_START) = 11, FORECAST, NULL)) AS F_NOV, MAX(IFF(MONTH(MONTH_START) = 12, FORECAST, NULL)) AS F_DEC,
           MAX(IFF(MONTH(MONTH_START) = 11, ACTUAL, NULL)) AS A_NOV, MAX(IFF(MONTH(MONTH_START) = 12, ACTUAL, NULL)) AS A_DEC,
           SUM(TARGET) AS T_SUM, MAX(IFF(MONTH(MONTH_START) = 12, TARGET, NULL)) AS T_DEC, AVG(TARGET) AS T_AVG,
           SUM(ACTUAL) AS A_SUM, AVG(ACTUAL) AS A_AVG, COUNT(ACTUAL) AS A_MONTHS
    FROM SID_ANALYTICS.SEMANTIC.FCT_LANDING_MONTH
    WHERE YEAR(MONTH_START) IN (SELECT DISTINCT PLAN_YEAR FROM SID_ANALYTICS.SEMANTIC.FCT_PLAN_MONTH)
    GROUP BY 1, 2, 3, 4, 5, 6
), l AS (
    SELECT y.*,
           CASE KPI_KIND WHEN 'Fluxo' THEN FLOW_TO_OCT WHEN 'Saldo' THEN OCT_ ELSE RATE_TO_OCT END AS TO_OCT,
           CASE KPI_KIND WHEN 'Fluxo' THEN FLOW_TO_OCT + F_NOV + F_DEC WHEN 'Saldo' THEN F_DEC ELSE (RATE_TO_OCT * 10 + F_NOV + F_DEC) / 12 END AS LAND,
           CASE KPI_KIND WHEN 'Fluxo' THEN T_SUM WHEN 'Saldo' THEN T_DEC ELSE T_AVG END AS PLAN_,
           IFF(A_MONTHS = 12, CASE KPI_KIND WHEN 'Fluxo' THEN A_SUM WHEN 'Saldo' THEN A_DEC ELSE A_AVG END, NULL) AS A_YEAR
    FROM y
)
SELECT YEAR, KPI_ORDER, KPI_CODE, KPI, KPI_KIND, BETTER,
       CASE KPI_CODE WHEN 'RECEITA' THEN 'Outubro vezes os rácios novembro/outubro e dezembro/outubro do ano anterior'
            WHEN 'ADESOES' THEN 'Previsão do calendário de vendas (primeiras encomendas de novos clientes)'
            WHEN 'CESSACOES' THEN 'Média mensal até outubro'
            WHEN 'RECLAMACOES' THEN 'Média de agosto a outubro'
            WHEN 'NIVEL_SERVICO' THEN 'Mediana mensal até outubro' WHEN 'DISPONIBILIDADE' THEN 'Mediana mensal até outubro'
            ELSE 'Outubro mais a variação mensal média do ano' END,
       TO_OCT, F_NOV, F_DEC, LAND, PLAN_, LAND - PLAN_,
       IFF(KPI_KIND = 'Taxa', LAND - PLAN_, (LAND - PLAN_) / NULLIF(PLAN_, 0)),
       A_NOV, A_DEC, A_YEAR,
       IFF(A_YEAR IS NULL, NULL, IFF(KPI_KIND = 'Taxa', LAND - A_YEAR, (LAND - A_YEAR) / NULLIF(A_YEAR, 0))),
       IFF(BETTER = 'Acima', LAND >= PLAN_, LAND <= PLAN_)
FROM l;
