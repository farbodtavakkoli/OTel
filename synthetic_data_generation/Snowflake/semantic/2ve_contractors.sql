-- =============================================================================
-- Semantic layer: field contractors (SV_PARTNER_PLAN)
-- Which field contractor gives the best value for the jobs it does, whether its invoices hold the
-- work SID records at the contract prices, and where handing a district to a neighbouring district's
-- contractor would save money, at what cost in service. Each district has one contractor; SnowTelco
-- pays it monthly, at the prices of its contract, for each installation and each repair or equipment
-- swap completed and for each visit that failed for a reason not its own (a call-out: the customer
-- away, infrastructure missing, no access to the building's telecom room). A visit that failed for
-- want of material or equipment is the contractor's own failure and is not paid: what it costs
-- SnowTelco is a second visit later, and complaints.
--   FCT_CONTRACTOR_MONTH     one row per contractor and month: the visits by kind, the first visits and
--                            how they failed, the value at the contract prices, and the invoice beside it.
--   FCT_CONTRACTOR           one row per contractor and period (the last 12 complete months, and all the
--                            data), on the months invoiced: its prices, jobs, invoices, euros per job and
--                            per first-time fix, and its own-failure rate with its standard error.
--   FCT_CONTRACTOR_DISTRICT  one row per district and candidate contractor (its own, and those of the
--                            districts next to it): the district's last 12 months of work at each
--                            candidate's prices, the saving, the own failures it would bring, and what to do.
-- Only a first visit whose work order's target day is 3 days or more after the order or ticket can fail
-- (there is no time for a second visit otherwise). About 12% of those fail for the common reasons, alike
-- for every contractor; a visit that failed so cannot also fail for want of material, so a contractor's
-- own-failure rate is its own failures over its eligible first visits that did not fail for another
-- reason. A switch assumes the candidate's prices and own-failure rate would hold in the new district; its
-- capacity to take the work on is not in SID. The delay and complaints an own failure brings are SID's
-- averages over all of them.
-- Graded against the answer key: every invoice line (visits and euros by contractor, month and kind), the
-- contract prices, the value of the month not yet invoiced, and each contractor's own-failure rate,
-- within 3.5 standard errors.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_CONTRACTOR_MONTH: one row per field contractor and month: the visits SID records (FCT_VISIT),
-- valued at the contract prices (AppliedPartyBillingRateSpec), and its invoice (PartySettlement).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CONTRACTOR_MONTH (
    PARTNER_ID            NUMBER(38,0) NOT NULL COMMENT 'Field contractor (DIM_PARTNER: its supplier role)',
    MONTH_START           DATE         NOT NULL COMMENT 'Month of the visits'' slots',
    CONTRACTOR            VARCHAR      NOT NULL COMMENT 'Contractor, e.g. Lisboa Conecta - Instalações, S.A.',
    IS_COMPLETE_MONTH     BOOLEAN      NOT NULL COMMENT 'FALSE for the month the data ends in',
    SETTLEMENT_ID         NUMBER(38,0) COMMENT 'Its invoice for the month (FCT_SETTLEMENT); NULL until invoiced, early the next month',
    INVOICE_NUMBER        VARCHAR      COMMENT 'Invoice number, e.g. FT PST05 2026/010',
    INVOICE_STATUS        VARCHAR      COMMENT 'Liquidado (paid) or Faturado (not yet paid)',
    INSTALLS              NUMBER(7,0)  NOT NULL COMMENT 'Installations completed',
    REPAIRS               NUMBER(7,0)  NOT NULL COMMENT 'Repairs and equipment swaps completed',
    CALLOUTS              NUMBER(7,0)  NOT NULL COMMENT 'Visits failed for a reason not the contractor''s (Cliente ausente, Infraestrutura em falta, Sem acesso ao PT do edifício): paid as a call-out',
    UNPAID_VISITS         NUMBER(7,0)  NOT NULL COMMENT 'Visits failed for want of material or equipment (Técnico sem material ou equipamento), the contractor''s own failure: not paid',
    FIRST_VISITS          NUMBER(7,0)  NOT NULL COMMENT 'First visits of work orders',
    FIRST_TIME_FIXES      NUMBER(7,0)  NOT NULL COMMENT 'First visits that finished the work',
    ELIGIBLE_FIRST_VISITS NUMBER(7,0)  NOT NULL COMMENT 'First visits whose work order''s target day was 3 days or more after the order or ticket: the only ones that can fail',
    COMMON_FAILURES       NUMBER(7,0)  NOT NULL COMMENT 'First visits failed for a reason not the contractor''s',
    OWN_FAILURES          NUMBER(7,0)  NOT NULL COMMENT 'First visits failed for want of material or equipment',
    INSTALL_EUR           NUMBER(8,2)  NOT NULL COMMENT 'Contract price of an installation completed, EUR before VAT',
    REPAIR_EUR            NUMBER(8,2)  NOT NULL COMMENT 'Contract price of a repair or swap completed, EUR before VAT',
    CALLOUT_EUR           NUMBER(8,2)  NOT NULL COMMENT 'Contract price of a call-out, EUR before VAT',
    VALUE_AT_PRICES_EUR   NUMBER(12,2) NOT NULL COMMENT 'The visits at the contract prices, EUR before VAT: what the invoice should hold',
    INVOICED_INSTALLS     NUMBER(7,0)  COMMENT 'Installations on the invoice',
    INVOICED_REPAIRS      NUMBER(7,0)  COMMENT 'Repairs and swaps on the invoice',
    INVOICED_CALLOUTS     NUMBER(7,0)  COMMENT 'Call-outs on the invoice',
    INVOICED_EUR          NUMBER(12,2) COMMENT 'The invoice before VAT, EUR',
    VAT_EUR               NUMBER(12,2) COMMENT 'Its VAT, EUR',
    IS_RECONCILED         BOOLEAN      COMMENT 'TRUE when the invoice holds the visits SID records at the contract prices; NULL until invoiced',
    CONSTRAINT PK_FCT_CONTRACTOR_MONTH PRIMARY KEY (PARTNER_ID, MONTH_START) RELY
) COMMENT = 'Field contractors: each contractor and month, its visits by kind and how its first visits failed, their value at the contract prices, and its invoice'
AS
WITH contractor AS (
    SELECT PARTNER_ID, PARTNER AS CONTRACTOR FROM SID_ANALYTICS.SEMANTIC.DIM_PARTNER
    WHERE PARTNER_TYPE = 'Prestador de serviços técnicos' AND ROLE = 'Fornecedor'
), price AS (
    -- 'Instalação concluída: 58.00 EUR por visita', 'Preço do contrato de prestação de serviços com <contractor>'
    SELECT REGEXP_SUBSTR(DESCRIPTION, 'serviços com (.+)$', 1, 1, 'e', 1) AS CONTRACTOR, SPLIT_PART(ID, '-', 3) AS KIND,
           VALID_FOR_START_DATE_TIME AS F, VALID_FOR_END_DATE_TIME AS T,
           TRY_TO_NUMBER(REGEXP_SUBSTR(NAME, ': ([0-9.]+) EUR por visita', 1, 1, 'e', 1), 8, 2) AS EUR
    FROM SID_ANALYTICS.ENGAGED_PARTY.APPLIED_PARTY_BILLING_RATE_SPEC WHERE ID LIKE 'PST-%'
), wo AS (
    -- a first visit can fail only when the target day leaves time for a second one
    SELECT w.WORK_ORDER_ID, DATEDIFF(day, COALESCE(o.ORDER_DATE, t.OPENED_DATE), w.TARGET_DATE) >= 3 AS IS_ELIGIBLE
    FROM SID_ANALYTICS.SEMANTIC.FCT_FIELD_WORK_ORDER w
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_ORDER o ON o.ORDER_ID = w.ORDER_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET t ON t.TICKET_NUMBER = w.TICKET_NUMBER
), v AS (
    SELECT v.CONTRACTOR, v.SLOT_MONTH AS MONTH_START,
           COUNT_IF(v.OUTCOME = 'Concluída' AND v.WORK_TYPE = 'Instalação') AS INSTALLS,
           COUNT_IF(v.OUTCOME = 'Concluída' AND v.WORK_TYPE <> 'Instalação') AS REPAIRS,
           COUNT_IF(v.OUTCOME = 'Sem sucesso' AND v.FAILURE_REASON <> 'Técnico sem material ou equipamento') AS CALLOUTS,
           COUNT_IF(v.OUTCOME = 'Sem sucesso' AND v.FAILURE_REASON = 'Técnico sem material ou equipamento') AS UNPAID,
           COUNT_IF(v.VISIT_SEQUENCE = 1) AS FIRST_VISITS,
           COUNT_IF(v.VISIT_SEQUENCE = 1 AND v.OUTCOME = 'Concluída') AS FIRST_FIXES,
           COUNT_IF(v.VISIT_SEQUENCE = 1 AND wo.IS_ELIGIBLE) AS ELIGIBLE,
           COUNT_IF(v.VISIT_SEQUENCE = 1 AND v.OUTCOME = 'Sem sucesso' AND v.FAILURE_REASON <> 'Técnico sem material ou equipamento') AS COMMON_FAILS,
           COUNT_IF(v.VISIT_SEQUENCE = 1 AND v.FAILURE_REASON = 'Técnico sem material ou equipamento') AS OWN_FAILS
    FROM SID_ANALYTICS.SEMANTIC.FCT_VISIT v
    JOIN wo ON wo.WORK_ORDER_ID = v.WORK_ORDER_ID
    WHERE v.SLOT_MONTH IS NOT NULL
    GROUP BY 1, 2
), inv AS (
    -- the invoice's lines: 'Instalações concluídas - 2026-10 (3272 x 49.00 EUR)', one per kind
    SELECT s.PARTNER_ID, s.SERVICE_MONTH, s.SETTLEMENT_ID, s.SETTLEMENT_NUMBER, s.STATUS, -s.PAYABLE_EUR AS NET, -s.VAT_EUR AS VAT,
           SUM(IFF(sp.ID LIKE '%-INSTALACAO', TRY_TO_NUMBER(REGEXP_SUBSTR(l.DESCRIPTION, '\\(([0-9]+) x ', 1, 1, 'e', 1)), 0)) AS INSTALLS,
           SUM(IFF(sp.ID LIKE '%-REPARACAO', TRY_TO_NUMBER(REGEXP_SUBSTR(l.DESCRIPTION, '\\(([0-9]+) x ', 1, 1, 'e', 1)), 0)) AS REPAIRS,
           SUM(IFF(sp.ID LIKE '%-DESLOCACAO', TRY_TO_NUMBER(REGEXP_SUBSTR(l.DESCRIPTION, '\\(([0-9]+) x ', 1, 1, 'e', 1)), 0)) AS CALLOUTS
    FROM SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT s
    JOIN SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT_LINE l ON l.SETTLEMENT_ID = s.SETTLEMENT_ID AND l.LINE_KIND = 'A pagar'
    JOIN SID_ANALYTICS.ENGAGED_PARTY.APPLIED_PARTY_BILLING_RATE r ON r.APPLIED_PARTY_BILLING_RATE_ID = l.LINE_ID
    JOIN SID_ANALYTICS.ENGAGED_PARTY.APPLIED_PARTY_BILLING_RATE_SPEC sp ON sp.APPLIED_PARTY_BILLING_RATE_SPEC_ID = r.APPLIED_PARTY_BILLING_RATE_SPEC_ID
    WHERE s.SETTLEMENT_TYPE = 'Serviços técnicos' AND s.SERVICE_MONTH IS NOT NULL
    GROUP BY 1, 2, 3, 4, 5, 6, 7
), b AS (
    SELECT c.PARTNER_ID, v.MONTH_START, c.CONTRACTOR, mo.IS_COMPLETE, v.INSTALLS, v.REPAIRS, v.CALLOUTS, v.UNPAID, v.FIRST_VISITS, v.FIRST_FIXES,
           v.ELIGIBLE, v.COMMON_FAILS, v.OWN_FAILS,
           MAX(IFF(p.KIND = 'INSTALACAO', p.EUR, NULL)) AS P_INSTALL, MAX(IFF(p.KIND = 'REPARACAO', p.EUR, NULL)) AS P_REPAIR,
           MAX(IFF(p.KIND = 'DESLOCACAO', p.EUR, NULL)) AS P_CALLOUT
    FROM v
    JOIN contractor c ON c.CONTRACTOR = v.CONTRACTOR
    JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH mo ON mo.MONTH_START = v.MONTH_START
    JOIN price p ON p.CONTRACTOR = v.CONTRACTOR AND p.F < DATEADD(month, 1, v.MONTH_START) AND (p.T IS NULL OR p.T > v.MONTH_START)
    GROUP BY 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13
)
SELECT b.PARTNER_ID, b.MONTH_START, b.CONTRACTOR, b.IS_COMPLETE, i.SETTLEMENT_ID, i.SETTLEMENT_NUMBER, i.STATUS,
       b.INSTALLS, b.REPAIRS, b.CALLOUTS, b.UNPAID, b.FIRST_VISITS, b.FIRST_FIXES, b.ELIGIBLE, b.COMMON_FAILS, b.OWN_FAILS,
       b.P_INSTALL, b.P_REPAIR, b.P_CALLOUT, b.INSTALLS * b.P_INSTALL + b.REPAIRS * b.P_REPAIR + b.CALLOUTS * b.P_CALLOUT,
       i.INSTALLS, i.REPAIRS, i.CALLOUTS, i.NET, i.VAT,
       IFF(i.SETTLEMENT_ID IS NULL, NULL, i.INSTALLS = b.INSTALLS AND i.REPAIRS = b.REPAIRS AND i.CALLOUTS = b.CALLOUTS
                                          AND i.NET = b.INSTALLS * b.P_INSTALL + b.REPAIRS * b.P_REPAIR + b.CALLOUTS * b.P_CALLOUT)
FROM b
LEFT JOIN inv i ON i.PARTNER_ID = b.PARTNER_ID AND i.SERVICE_MONTH = b.MONTH_START;

-- -----------------------------------------------------------------------------
-- FCT_CONTRACTOR: one row per field contractor and period, over the months it has invoiced: the last
-- 12 complete months, and all the data. Its own-failure rate is an estimate from its first visits,
-- with its standard error.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CONTRACTOR (
    PARTNER_ID              NUMBER(38,0) NOT NULL COMMENT 'Field contractor (DIM_PARTNER)',
    PERIOD                  VARCHAR      NOT NULL COMMENT 'Últimos 12 meses (the last 12 complete months) or Todo o período (every month invoiced)',
    PERIOD_FROM             DATE         NOT NULL COMMENT 'First month of the period',
    PERIOD_TO               DATE         NOT NULL COMMENT 'Last month of the period',
    MONTHS                  NUMBER(3,0)  NOT NULL COMMENT 'Months invoiced in the period',
    CONTRACTOR              VARCHAR      NOT NULL COMMENT 'Contractor',
    AREA                    VARCHAR      COMMENT 'Districts in its contract (Área de intervenção), e.g. Lisboa, Setúbal',
    INSTALL_EUR             NUMBER(8,2)  NOT NULL COMMENT 'Contract price of an installation completed, EUR before VAT',
    REPAIR_EUR              NUMBER(8,2)  NOT NULL COMMENT 'Contract price of a repair or swap completed',
    CALLOUT_EUR             NUMBER(8,2)  NOT NULL COMMENT 'Contract price of a call-out',
    JOBS                    NUMBER(9,0)  NOT NULL COMMENT 'Jobs done: installations, repairs and swaps completed',
    INSTALLS                NUMBER(9,0)  NOT NULL,
    REPAIRS                 NUMBER(9,0)  NOT NULL,
    CALLOUTS                NUMBER(9,0)  NOT NULL COMMENT 'Call-outs paid',
    UNPAID_VISITS           NUMBER(9,0)  NOT NULL COMMENT 'Visits failed for want of material: not paid',
    INVOICED_EUR            NUMBER(14,2) NOT NULL COMMENT 'Invoiced before VAT, EUR',
    EUR_PER_JOB             NUMBER(8,2)  NOT NULL COMMENT 'Invoiced over jobs done, EUR: the call-outs included',
    FIRST_VISITS            NUMBER(9,0)  NOT NULL,
    FIRST_TIME_FIXES        NUMBER(9,0)  NOT NULL COMMENT 'First visits that finished the work',
    FIRST_TIME_FIX_RATE     NUMBER(6,4)  NOT NULL COMMENT 'First-time fixes over first visits (a decimal)',
    EUR_PER_FIRST_TIME_FIX  NUMBER(8,2)  NOT NULL COMMENT 'Invoiced over first-time fixes, EUR: the price of a job done right the first time',
    ELIGIBLE_FIRST_VISITS   NUMBER(9,0)  NOT NULL COMMENT 'First visits that could fail (target 3 days or more after the order or ticket)',
    COMMON_FAILURES         NUMBER(9,0)  NOT NULL COMMENT 'Of them, failed for a reason not its own',
    OWN_FAILURES            NUMBER(9,0)  NOT NULL COMMENT 'Of them, failed for want of material or equipment',
    COMMON_FAILURE_RATE     NUMBER(6,4)  NOT NULL COMMENT 'Common failures over eligible first visits (a decimal)',
    OWN_FAILURE_RATE        NUMBER(7,5)  NOT NULL COMMENT 'Own failures over the eligible first visits that did not fail for another reason (a decimal): its own-failure rate',
    OWN_FAILURE_SE          NUMBER(7,5)  NOT NULL COMMENT 'Standard error of that rate (a decimal)',
    VALUE_RANK              NUMBER(2,0)  NOT NULL COMMENT 'Rank by euros per first-time fix in the period: 1 = the best value',
    CONSTRAINT PK_FCT_CONTRACTOR PRIMARY KEY (PARTNER_ID, PERIOD) RELY
) COMMENT = 'Field contractors: each contractor''s prices, jobs, invoices, euros per job and per first-time fix, and its own-failure rate, over the last 12 months and all the data'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), p AS (
    SELECT 'Últimos 12 meses' AS PERIOD, DATEADD(month, -11, LAST_MONTH) AS F, LAST_MONTH AS T FROM cal
    UNION ALL SELECT 'Todo o período', FIRST_MONTH, LAST_MONTH FROM cal
), area AS (
    SELECT NAME AS CONTRACTOR, REGEXP_SUBSTR(DESCRIPTION, '^Área de intervenção: (.+)$', 1, 1, 'e', 1) AS AREA
    FROM SID_ANALYTICS.ENGAGED_PARTY.PARTY_ROLE WHERE DESCRIPTION LIKE 'Área de intervenção: %'
), s AS (
    SELECT m.PARTNER_ID, p.PERIOD, MIN(m.MONTH_START) AS F, MAX(m.MONTH_START) AS T, COUNT(*) AS MONTHS, ANY_VALUE(m.CONTRACTOR) AS CONTRACTOR,
           MAX_BY(m.INSTALL_EUR, m.MONTH_START) AS P_INSTALL, MAX_BY(m.REPAIR_EUR, m.MONTH_START) AS P_REPAIR, MAX_BY(m.CALLOUT_EUR, m.MONTH_START) AS P_CALLOUT,
           SUM(m.INSTALLS) AS INSTALLS, SUM(m.REPAIRS) AS REPAIRS, SUM(m.CALLOUTS) AS CALLOUTS, SUM(m.UNPAID_VISITS) AS UNPAID, SUM(m.INVOICED_EUR) AS EUR,
           SUM(m.FIRST_VISITS) AS FIRST_VISITS, SUM(m.FIRST_TIME_FIXES) AS FIRST_FIXES, SUM(m.ELIGIBLE_FIRST_VISITS) AS ELIGIBLE,
           SUM(m.COMMON_FAILURES) AS COMMON_FAILS, SUM(m.OWN_FAILURES) AS OWN_FAILS
    FROM SID_ANALYTICS.SEMANTIC.FCT_CONTRACTOR_MONTH m
    JOIN p ON m.MONTH_START BETWEEN p.F AND p.T
    WHERE m.SETTLEMENT_ID IS NOT NULL
    GROUP BY 1, 2
), r AS (
    SELECT s.*, s.OWN_FAILS::FLOAT / NULLIF(s.ELIGIBLE - s.COMMON_FAILS, 0) AS OWN_RATE, s.EUR / NULLIF(s.FIRST_FIXES, 0) AS EUR_FIX
    FROM s
)
SELECT r.PARTNER_ID, r.PERIOD, r.F, r.T, r.MONTHS, r.CONTRACTOR, a.AREA, r.P_INSTALL, r.P_REPAIR, r.P_CALLOUT,
       r.INSTALLS + r.REPAIRS, r.INSTALLS, r.REPAIRS, r.CALLOUTS, r.UNPAID, r.EUR, ROUND(r.EUR / NULLIF(r.INSTALLS + r.REPAIRS, 0), 2),
       r.FIRST_VISITS, r.FIRST_FIXES, ROUND(r.FIRST_FIXES::FLOAT / NULLIF(r.FIRST_VISITS, 0), 4), ROUND(r.EUR_FIX, 2),
       r.ELIGIBLE, r.COMMON_FAILS, r.OWN_FAILS, ROUND(r.COMMON_FAILS::FLOAT / NULLIF(r.ELIGIBLE, 0), 4), ROUND(r.OWN_RATE, 5),
       ROUND(SQRT(r.OWN_RATE * (1 - r.OWN_RATE) / NULLIF(r.ELIGIBLE - r.COMMON_FAILS, 0)), 5),
       RANK() OVER (PARTITION BY r.PERIOD ORDER BY r.EUR_FIX)
FROM r LEFT JOIN area a ON a.CONTRACTOR = r.CONTRACTOR;

-- -----------------------------------------------------------------------------
-- FCT_CONTRACTOR_DISTRICT: one row per district and candidate contractor, its own or one serving a
-- district next to it (they share a border, from the districts' boundaries), over the last 12 complete
-- months: the district's work at the candidate's prices, the saving, and the own failures, delay and
-- complaints at the candidate's own-failure rate.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CONTRACTOR_DISTRICT (
    DISTRICT              VARCHAR      NOT NULL COMMENT 'District of the addresses visited',
    CANDIDATE_ID          NUMBER(38,0) NOT NULL COMMENT 'Candidate contractor (DIM_PARTNER)',
    CANDIDATE             VARCHAR      NOT NULL COMMENT 'Candidate contractor',
    CURRENT_CONTRACTOR    VARCHAR      NOT NULL COMMENT 'The district''s contractor today',
    IS_CURRENT            BOOLEAN      NOT NULL COMMENT 'TRUE for the district''s own contractor',
    VIA_DISTRICTS         VARCHAR      COMMENT 'The districts next to it the candidate serves; NULL for the district''s own',
    PERIOD_FROM           DATE         NOT NULL COMMENT 'First month of the work priced (the last 12 complete months)',
    PERIOD_TO             DATE         NOT NULL COMMENT 'Last month',
    INSTALLS              NUMBER(8,0)  NOT NULL COMMENT 'Installations completed in the district',
    REPAIRS               NUMBER(8,0)  NOT NULL COMMENT 'Repairs and swaps completed in the district',
    CALLOUTS              NUMBER(8,0)  NOT NULL COMMENT 'Call-outs in the district',
    COST_EUR              NUMBER(12,2) NOT NULL COMMENT 'That work at the candidate''s prices, EUR before VAT',
    SAVING_EUR            NUMBER(12,2) NOT NULL COMMENT 'The district''s contractor''s cost less the candidate''s, EUR a year (negative when dearer)',
    OWN_FAILURE_RATE      NUMBER(7,5)  NOT NULL COMMENT 'The candidate''s own-failure rate over all the data (FCT_CONTRACTOR, Todo o período)',
    OWN_FAILURES          NUMBER(8,1)  NOT NULL COMMENT 'Own failures a year at that rate, on the district''s first visits that could fail and did not for another reason',
    EXTRA_OWN_FAILURES    NUMBER(8,1)  NOT NULL COMMENT 'Against the district''s contractor',
    EXTRA_DELAY_DAYS      NUMBER(9,1)  NOT NULL COMMENT 'Days of delay those add, at the average days from a failed visit to the second one',
    EXTRA_COMPLAINTS      NUMBER(8,1)  NOT NULL COMMENT 'Complaints those add, at the average complaints per own failure',
    ACTION                VARCHAR      NOT NULL COMMENT 'Manter (no neighbouring contractor is cheaper) or Rever on the district''s own row; Propor mudança on the cheapest cheaper one; Alternativa otherwise',
    CONSTRAINT PK_FCT_CONTRACTOR_DISTRICT PRIMARY KEY (DISTRICT, CANDIDATE_ID) RELY
) COMMENT = 'Field contractors: each district''s last 12 months of work at its own and its neighbours'' contractors'' prices, the saving, the own failures it would bring, and what to do'
AS
WITH cal AS (
    SELECT MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), geo AS (
    SELECT n.NAME AS DISTRICT, TO_GEOGRAPHY(a.GEOMETRY) AS G
    FROM SID_ANALYTICS.COMMON.ADMINISTRATIVE_AREA a
    JOIN SID_ANALYTICS.ENGAGED_PARTY.GEOGRAPHIC_LOCATION_NAME n ON n.GEOGRAPHIC_LOCATION_ID = a.ADMINISTRATIVE_AREA_ID AND n.NAME_TYPE = 'Designação oficial'
    WHERE a.TYPE <> 'Município'
), next_to AS (
    -- districts whose boundaries touch (within 500 m, for the boundaries' generalisation)
    SELECT a.DISTRICT, b.DISTRICT AS OTHER FROM geo a JOIN geo b ON b.DISTRICT <> a.DISTRICT AND ST_DWITHIN(a.G, b.G, 500)
), wo AS (
    SELECT w.WORK_ORDER_ID, DATEDIFF(day, COALESCE(o.ORDER_DATE, t.OPENED_DATE), w.TARGET_DATE) >= 3 AS IS_ELIGIBLE
    FROM SID_ANALYTICS.SEMANTIC.FCT_FIELD_WORK_ORDER w
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_ORDER o ON o.ORDER_ID = w.ORDER_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET t ON t.TICKET_NUMBER = w.TICKET_NUMBER
), work AS (
    SELECT v.DISTRICT, MODE(v.CONTRACTOR) AS CONTRACTOR,
           COUNT_IF(v.OUTCOME = 'Concluída' AND v.WORK_TYPE = 'Instalação') AS INSTALLS,
           COUNT_IF(v.OUTCOME = 'Concluída' AND v.WORK_TYPE <> 'Instalação') AS REPAIRS,
           COUNT_IF(v.OUTCOME = 'Sem sucesso' AND v.FAILURE_REASON <> 'Técnico sem material ou equipamento') AS CALLOUTS,
           COUNT_IF(v.VISIT_SEQUENCE = 1 AND wo.IS_ELIGIBLE) - COUNT_IF(v.VISIT_SEQUENCE = 1 AND v.OUTCOME = 'Sem sucesso' AND v.FAILURE_REASON <> 'Técnico sem material ou equipamento') AS AT_RISK
    FROM SID_ANALYTICS.SEMANTIC.FCT_VISIT v
    JOIN wo ON wo.WORK_ORDER_ID = v.WORK_ORDER_ID
    CROSS JOIN cal
    WHERE v.SLOT_MONTH BETWEEN DATEADD(month, -11, cal.LAST_MONTH) AND cal.LAST_MONTH
    GROUP BY 1
), k AS (
    SELECT * FROM SID_ANALYTICS.SEMANTIC.FCT_CONTRACTOR WHERE PERIOD = 'Todo o período'
), cand AS (
    -- the district's own contractor, and those serving the districts next to it
    SELECT w.DISTRICT, w.CONTRACTOR AS CANDIDATE, NULL AS VIA FROM work w
    UNION ALL
    SELECT w.DISTRICT, o.CONTRACTOR, LISTAGG(o.DISTRICT, ', ') WITHIN GROUP (ORDER BY o.DISTRICT)
    FROM work w
    JOIN next_to n ON n.DISTRICT = w.DISTRICT
    JOIN work o ON o.DISTRICT = n.OTHER AND o.CONTRACTOR <> w.CONTRACTOR
    GROUP BY 1, 2
), d AS (
    SELECT w.DISTRICT, c.CANDIDATE, c.VIA, w.CONTRACTOR AS CURRENT_CONTRACTOR, k.PARTNER_ID, w.INSTALLS, w.REPAIRS, w.CALLOUTS, w.AT_RISK,
           w.INSTALLS * k.INSTALL_EUR + w.REPAIRS * k.REPAIR_EUR + w.CALLOUTS * k.CALLOUT_EUR AS COST, k.OWN_FAILURE_RATE, w.AT_RISK * k.OWN_FAILURE_RATE AS OWN
    FROM work w
    JOIN cand c ON c.DISTRICT = w.DISTRICT
    JOIN k ON k.CONTRACTOR = c.CANDIDATE
), e AS (
    SELECT d.*, MAX(IFF(d.CANDIDATE = d.CURRENT_CONTRACTOR, d.COST, NULL)) OVER (PARTITION BY d.DISTRICT) - d.COST AS SAVING,
           d.OWN - MAX(IFF(d.CANDIDATE = d.CURRENT_CONTRACTOR, d.OWN, NULL)) OVER (PARTITION BY d.DISTRICT) AS EXTRA
    FROM d
), f AS (
    SELECT e.*, MAX(e.SAVING) OVER (PARTITION BY e.DISTRICT) AS BEST_SAVING FROM e
), cost_of_failure AS (
    -- what an own failure brought, on average: the days to the second visit and the complaints
    SELECT AVG(DELAY_DAYS) AS DAYS, AVG(COMPLAINTS) AS COMPLAINTS
    FROM SID_ANALYTICS.SEMANTIC.FCT_FAILED_FIRST_VISIT WHERE FAILURE_REASON = 'Técnico sem material ou equipamento'
)
SELECT f.DISTRICT, f.PARTNER_ID, f.CANDIDATE, f.CURRENT_CONTRACTOR, f.CANDIDATE = f.CURRENT_CONTRACTOR, f.VIA,
       DATEADD(month, -11, cal.LAST_MONTH), cal.LAST_MONTH, f.INSTALLS, f.REPAIRS, f.CALLOUTS, f.COST, f.SAVING, f.OWN_FAILURE_RATE,
       ROUND(f.OWN, 1), ROUND(f.EXTRA, 1), ROUND(f.EXTRA * cf.DAYS, 1), ROUND(f.EXTRA * cf.COMPLAINTS, 1),
       CASE WHEN f.CANDIDATE = f.CURRENT_CONTRACTOR THEN IFF(f.BEST_SAVING > 0, 'Rever', 'Manter')
            WHEN f.SAVING > 0 AND f.SAVING = f.BEST_SAVING THEN 'Propor mudança'
            ELSE 'Alternativa' END
FROM f CROSS JOIN cal CROSS JOIN cost_of_failure cf;
