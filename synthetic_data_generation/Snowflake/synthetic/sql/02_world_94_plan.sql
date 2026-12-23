-- =============================================================================
-- SnowTelco world model, part 9d: the annual plan. Each December the executive committee
-- approves the next year's plan: a monthly target for each company KPI the business
-- scorecard tracks. Flows (revenue, new and lost customers, complaints) are planned month by
-- month, stocks (SIM cards, fixed broadband) as a straight line from their December forecast
-- to a year-end target, active customers as that forecast plus the planned net adds, and
-- service quality at SnowTelco's own operational thresholds. The 2025 plan (approved in
-- December 2024) has only October and November 2024 to build on, the months before it in the
-- data, so its flows are flat; its complaints come from the latest published rate instead,
-- because complaints follow their cause by weeks and build up over the data's first months.
-- The 2026 plan builds on each month of 2025. The targets and
-- dates are in plan_rules.csv (REF_PLAN_RULE), all estimates: no Portuguese operator
-- publishes its plan. The KPIs are measured here as the semantic layer measures them
-- (billed revenue by month of service plus top-ups without VAT; customers and lines active
-- on the last day of the month).
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- The plans and when they were approved.
CREATE OR REPLACE TABLE W_PLAN AS
SELECT y.PLAN_YEAR,
       TO_DATE(MAX(IFF(r.RULE_CODE = 'PLAN_' || y.PLAN_YEAR || '_APPROVED_DATE', r.VALUE, NULL))::INT::VARCHAR, 'YYYYMMDD') AS APPROVED_DATE
FROM (SELECT 2025 AS PLAN_YEAR UNION ALL SELECT 2026) y
CROSS JOIN REF_PLAN_RULE r
GROUP BY 1;

-- The company KPIs of the scorecard: how each is aggregated (a monthly flow, a month-end
-- stock or a monthly rate) and which way is better.
CREATE OR REPLACE TABLE W_PLAN_KPI AS
SELECT column1 AS KPI_N, column2 AS KPI_CODE, column3 AS NAME, column4 AS UNIT, column5 AS KIND, column6 AS BETTER,
       column7 AS PERSPECTIVE, column8 AS DESCRIPTION
FROM VALUES
  (1, 'KPI-EMP-RECEITA', 'Receita de retalho', 'EUR', 'FLUXO', 'SUBIR', 'Financeira',
   'Receita faturada sem IVA, por mês de serviço, e carregamentos pré-pagos sem IVA, por mês do carregamento'),
  (2, 'KPI-EMP-CLIENTES', 'Clientes ativos', 'n.º', 'STOCK', 'SUBIR', 'Cliente', 'Clientes com serviço ativo no último dia do mês'),
  (3, 'KPI-EMP-ENTRADAS', 'Novos clientes', 'n.º', 'FLUXO', 'SUBIR', 'Cliente', 'Clientes cujo primeiro serviço entrou em funcionamento no mês'),
  (4, 'KPI-EMP-SAIDAS', 'Clientes perdidos', 'n.º', 'FLUXO', 'DESCER', 'Cliente', 'Clientes que deixaram de ter serviço no mês'),
  (5, 'KPI-EMP-SIM', 'Cartões SIM móveis', 'n.º', 'STOCK', 'SUBIR', 'Cliente', 'Cartões SIM pré e pós-pagos ativos no último dia do mês, sem M2M'),
  (6, 'KPI-EMP-BLF', 'Acessos de banda larga fixa', 'n.º', 'STOCK', 'SUBIR', 'Cliente', 'Acessos de fibra e ADSL ativos no último dia do mês'),
  (7, 'KPI-EMP-NS60', 'Chamadas atendidas em 60 s', '%', 'TAXA', 'SUBIR', 'Cliente',
   'Chamadas da linha de apoio atendidas em 60 segundos, das atendidas ou abandonadas'),
  (8, 'KPI-EMP-DISP', 'Disponibilidade das células', '%', 'TAXA', 'SUBIR', 'Rede', 'Disponibilidade média das células rádio, sem paragens planeadas'),
  (9, 'KPI-EMP-RECLAMACOES', 'Reclamações escritas', 'n.º', 'FLUXO', 'DESCER', 'Cliente',
   'Reclamações no livro de reclamações e no serviço de reclamações da ANACOM');

-- The actuals the plans build on, October 2024 to December 2025.
CREATE OR REPLACE TABLE W_PLAN_ACTUAL AS
WITH m AS (
  SELECT MONTH_START, MONTH_END FROM W_MONTH WHERE MONTH_START < '2026-01-01'
), rev AS (
  SELECT b.MONTH_START, SUM((ch.AMOUNT_NET)::NUMBER(38,12)) AS BILLED
  FROM W_CHARGE ch JOIN W_BILL b ON b.BILL_N = ch.BILL_N
  GROUP BY 1
), tu AS (
  SELECT DATE_TRUNC(month, t.TOPUP_DATE) AS MONTH_START, SUM((t.AMOUNT / (1 + tr.VAT_RATE))::NUMBER(38,12)) AS PREPAID
  FROM W_TOPUP t JOIN W_CUST_TRAIT tr ON tr.CUST_N = t.CUST_N
  GROUP BY 1
), cu AS (
  SELECT m.MONTH_START,
         COUNT_IF(c.ACQ_DATE <= m.MONTH_END AND COALESCE(l.CHURN_DATE, '9999-12-31') > m.MONTH_END) AS CUSTOMERS,
         COUNT_IF(c.ACQ_DATE BETWEEN m.MONTH_START AND m.MONTH_END) AS ACQUIRED,
         COUNT_IF(l.CHURN_DATE BETWEEN m.MONTH_START AND m.MONTH_END) AS CHURNED
  FROM m CROSS JOIN W_CUSTOMER c JOIN W_CUST_LIFE l ON l.CUST_N = c.CUST_N
  GROUP BY 1
), li AS (
  SELECT m.MONTH_START,
         COUNT_IF(l.LINE_TYPE = 'MOBILE' AND l.COMPONENT <> 'M2M_1GB') AS SIMS, COUNT_IF(l.LINE_TYPE = 'BROADBAND') AS FBB
  FROM m JOIN W_LINE l ON l.START_DATE <= m.MONTH_END AND COALESCE(l.END_DATE, '9999-12-31') > m.MONTH_END
  WHERE l.LINE_TYPE IN ('MOBILE', 'BROADBAND')
  GROUP BY 1
), co AS (
  SELECT DATE_TRUNC(month, FILED_TS) AS MONTH_START, COUNT(*) AS COMPLAINTS FROM W_COMPLAINT GROUP BY 1
)
SELECT m.MONTH_START, COALESCE(rev.BILLED, 0) + COALESCE(tu.PREPAID, 0) AS REVENUE,
       cu.CUSTOMERS, cu.ACQUIRED, cu.CHURNED, li.SIMS, li.FBB, COALESCE(co.COMPLAINTS, 0) AS COMPLAINTS
FROM m
LEFT JOIN rev ON rev.MONTH_START = m.MONTH_START
LEFT JOIN tu ON tu.MONTH_START = m.MONTH_START
LEFT JOIN cu ON cu.MONTH_START = m.MONTH_START
LEFT JOIN li ON li.MONTH_START = m.MONTH_START
LEFT JOIN co ON co.MONTH_START = m.MONTH_START;

-- Monthly targets, one row per plan year, KPI and month.
CREATE OR REPLACE TABLE W_PLAN_TARGET AS
WITH r AS (
  SELECT RULE_CODE, VALUE FROM REF_PLAN_RULE
), ix AS (
  SELECT y.PLAN_YEAR,
         MAX(IFF(r.RULE_CODE = 'PLAN_' || y.PLAN_YEAR || '_REVENUE_INDEX_PCT', r.VALUE, NULL)) / 100 AS REVENUE,
         MAX(IFF(r.RULE_CODE = 'PLAN_' || y.PLAN_YEAR || '_ACQUISITIONS_INDEX_PCT', r.VALUE, NULL)) / 100 AS ACQUIRED,
         MAX(IFF(r.RULE_CODE = 'PLAN_' || y.PLAN_YEAR || '_CHURN_INDEX_PCT', r.VALUE, NULL)) / 100 AS CHURNED,
         MAX(IFF(r.RULE_CODE = 'PLAN_' || y.PLAN_YEAR || '_SIM_INDEX_PCT', r.VALUE, NULL)) / 100 AS SIMS,
         MAX(IFF(r.RULE_CODE = 'PLAN_' || y.PLAN_YEAR || '_FBB_INDEX_PCT', r.VALUE, NULL)) / 100 AS FBB,
         MAX(IFF(r.RULE_CODE = 'PLAN_' || y.PLAN_YEAR || '_COMPLAINTS_INDEX_PCT', r.VALUE, NULL)) / 100 AS COMPLAINTS,
         MAX(IFF(r.RULE_CODE = 'PLAN_SERVICE_LEVEL_60S_PCT', r.VALUE, NULL)) AS SERVICE_LEVEL,
         MAX(IFF(r.RULE_CODE = 'PLAN_CELL_AVAILABILITY_PCT', r.VALUE, NULL)) AS AVAILABILITY
  FROM W_PLAN y CROSS JOIN r
  GROUP BY 1
), mm AS (
  SELECT y.PLAN_YEAR, k.K, DATE_FROM_PARTS(y.PLAN_YEAR, k.K, 1) AS MONTH_START
  FROM W_PLAN y CROSS JOIN (SELECT SEQ4() + 1 AS K FROM TABLE(GENERATOR(ROWCOUNT => 12))) k
), a AS (
  SELECT * FROM W_PLAN_ACTUAL
), fc AS (
  -- What the committee knows in December: the 2025 plan the October-November 2024 average of
  -- each flow; the 2026 plan each month of 2025, with December (not yet closed) forecast from
  -- November and 2024's December-to-November ratio. Stocks are forecast to the end of
  -- December as November's level plus November's change. The data's first months understate
  -- complaints (386 in October 2024, about 1,200 a month from January 2025), so the 2025 plan
  -- takes them from NOS's 2023 rate, the latest ANACOM had published, on the December forecast.
  SELECT 2025 AS PLAN_YEAR, NULL::INT AS K,
         AVG(REVENUE) AS REVENUE, AVG(ACQUIRED) AS ACQUIRED, AVG(CHURNED) AS CHURNED,
         (SELECT VALUE FROM REF_USAGE_BENCHMARK WHERE METRIC = 'complaints_per_1000_customers_nos' AND PERIOD = '2023') / 1000 / 12
           * (2 * MAX(IFF(MONTH_START = '2024-11-01', CUSTOMERS, NULL)) - MAX(IFF(MONTH_START = '2024-10-01', CUSTOMERS, NULL))) AS COMPLAINTS,
         2 * MAX(IFF(MONTH_START = '2024-11-01', CUSTOMERS, NULL)) - MAX(IFF(MONTH_START = '2024-10-01', CUSTOMERS, NULL)) AS CUSTOMERS,
         2 * MAX(IFF(MONTH_START = '2024-11-01', SIMS, NULL)) - MAX(IFF(MONTH_START = '2024-10-01', SIMS, NULL)) AS SIMS,
         2 * MAX(IFF(MONTH_START = '2024-11-01', FBB, NULL)) - MAX(IFF(MONTH_START = '2024-10-01', FBB, NULL)) AS FBB
  FROM a WHERE MONTH_START IN ('2024-10-01', '2024-11-01')
  UNION ALL
  SELECT 2026, MONTH(a.MONTH_START), a.REVENUE, a.ACQUIRED, a.CHURNED, a.COMPLAINTS, NULL, NULL, NULL
  FROM a WHERE a.MONTH_START BETWEEN '2025-01-01' AND '2025-11-01'
  UNION ALL
  SELECT 2026, 12, n25.REVENUE * d24.REVENUE / n24.REVENUE, n25.ACQUIRED * d24.ACQUIRED / n24.ACQUIRED,
         n25.CHURNED * d24.CHURNED / n24.CHURNED, n25.COMPLAINTS * d24.COMPLAINTS / NULLIF(n24.COMPLAINTS, 0), NULL, NULL, NULL
  FROM (SELECT * FROM a WHERE MONTH_START = '2025-11-01') n25
  CROSS JOIN (SELECT * FROM a WHERE MONTH_START = '2024-11-01') n24
  CROSS JOIN (SELECT * FROM a WHERE MONTH_START = '2024-12-01') d24
  UNION ALL
  SELECT 2026, NULL, NULL, NULL, NULL, NULL,
         2 * MAX(IFF(MONTH_START = '2025-11-01', CUSTOMERS, NULL)) - MAX(IFF(MONTH_START = '2025-10-01', CUSTOMERS, NULL)),
         2 * MAX(IFF(MONTH_START = '2025-11-01', SIMS, NULL)) - MAX(IFF(MONTH_START = '2025-10-01', SIMS, NULL)),
         2 * MAX(IFF(MONTH_START = '2025-11-01', FBB, NULL)) - MAX(IFF(MONTH_START = '2025-10-01', FBB, NULL))
  FROM a WHERE MONTH_START IN ('2025-10-01', '2025-11-01')
), flow AS (
  -- Each month's flow targets: the base of the plan year (the same each month for 2025, the
  -- same month of 2025 for 2026) times the plan's index.
  SELECT mm.PLAN_YEAR, mm.K, mm.MONTH_START,
         ROUND(b.REVENUE * ix.REVENUE, 2) AS REVENUE, ROUND(b.ACQUIRED * ix.ACQUIRED) AS ACQUIRED,
         ROUND(b.CHURNED * ix.CHURNED) AS CHURNED, ROUND(b.COMPLAINTS * ix.COMPLAINTS) AS COMPLAINTS
  FROM mm JOIN ix ON ix.PLAN_YEAR = mm.PLAN_YEAR
  JOIN fc b ON b.PLAN_YEAR = mm.PLAN_YEAR AND COALESCE(b.K, mm.K) = mm.K AND b.REVENUE IS NOT NULL
), stock AS (
  SELECT fc.PLAN_YEAR, fc.CUSTOMERS, fc.SIMS, fc.FBB FROM fc WHERE fc.CUSTOMERS IS NOT NULL
)
SELECT f.PLAN_YEAR, k.KPI_N, f.MONTH_START,
       CASE k.KPI_N
         WHEN 1 THEN f.REVENUE
         -- active customers: December's forecast plus the planned net adds to date
         WHEN 2 THEN s.CUSTOMERS + SUM(f.ACQUIRED - f.CHURNED) OVER (PARTITION BY f.PLAN_YEAR, k.KPI_N ORDER BY f.K ROWS UNBOUNDED PRECEDING)
         WHEN 3 THEN f.ACQUIRED
         WHEN 4 THEN f.CHURNED
         WHEN 5 THEN ROUND(s.SIMS * (1 + (ix.SIMS - 1) * f.K / 12))
         WHEN 6 THEN ROUND(s.FBB * (1 + (ix.FBB - 1) * f.K / 12))
         WHEN 7 THEN ix.SERVICE_LEVEL
         WHEN 8 THEN ix.AVAILABILITY
         WHEN 9 THEN f.COMPLAINTS
       END::NUMBER(18,2) AS TARGET
FROM flow f
JOIN stock s ON s.PLAN_YEAR = f.PLAN_YEAR
JOIN ix ON ix.PLAN_YEAR = f.PLAN_YEAR
CROSS JOIN W_PLAN_KPI k;

-- Every KPI has a positive target in each of the 24 months, and the plans were approved
-- before their year began, after the months they build on.
SELECT CASE WHEN COUNT(*) <> 2 * 12 * (SELECT COUNT(*) FROM W_PLAN_KPI) OR COUNT_IF(TARGET IS NULL OR TARGET <= 0) > 0
              THEN 'CHECK FAILED (plan): ' || COUNT(*) || ' targets, ' || COUNT_IF(TARGET IS NULL OR TARGET <= 0) || ' missing or not positive'
            WHEN (SELECT COUNT(*) FROM W_PLAN WHERE APPROVED_DATE IS NULL OR APPROVED_DATE >= DATE_FROM_PARTS(PLAN_YEAR, 1, 1)
                    OR APPROVED_DATE < DATE_FROM_PARTS(PLAN_YEAR - 1, 12, 1)) > 0
              THEN 'CHECK FAILED (plan): a plan approved after its year began, or before the December that precedes it'
            ELSE 'plan OK: ' || COUNT(*) || ' monthly targets of ' || (SELECT COUNT(*) FROM W_PLAN_KPI) || ' KPIs; 2026 retail revenue target '
                 || ROUND(SUM(IFF(KPI_N = 1 AND YEAR(MONTH_START) = 2026, TARGET, 0)) / 1e6, 1) || ' M EUR, active customers at the end of 2026 '
                 || MAX(IFF(KPI_N = 2 AND MONTH_START = '2026-12-01', TARGET, NULL)) END
FROM W_PLAN_TARGET;
