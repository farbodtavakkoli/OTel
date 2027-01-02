-- =============================================================================
-- Semantic layer: care make-or-buy (SV_PARTNER_PLAN)
-- What a care contact costs bought from the outsourcer Atalaia Contact against made in house, queue
-- by queue, and how much overhead an in-house team could carry before making costs more than buying.
-- Each queue has one employer: Atalaia Contact runs Comercial, Faturação, Apoio técnico, Chat e
-- e-mail and Televendas (which sells and handles no care contacts); SnowTelco's own staff run the
-- Linha Empresas, Retenção, the billing back office and the written complaints.
--   CARE_SOURCING_INFO       the assumptions, one per row: the employer's social security (sourced),
--                            the staff turnover on each side (measured), the in-house overheads (no
--                            verified figure, no value) and what the comparison assumes.
--   FCT_CARE_SOURCING_MONTH  one row per month the outsourcer has invoiced and queue: the hours worked
--                            on the roster (training included), the contacts and their quality, the
--                            hours bought at the outsourcer's prices and made at SnowTelco's own pay.
--   FCT_CARE_SOURCING        one row per year and queue: the same over the year, the cost per contact
--                            each way, and the break-even overhead.
-- Bought: the outsourcer bills each hour its agents and supervisors work on their shifts, training
-- included, at a price by role and year; a queue's hours bought are its share of the invoice's hours
-- of the role, so the outsourced queues add up to the invoice. Made: SnowTelco's own loaded pay per
-- hour worked, by role, over the month (FCT_CARE_SOURCING_MONTH) or the year (FCT_CARE_SOURCING): the
-- pay slips with the holiday and Christmas subsidies spread over the year (each a month's base pay),
-- loaded with the employer's social security on all but the meal allowance. A salaried team's cost an
-- hour swings from month to month with holidays, so the year's figures are the ones to compare.
-- Neither side counts the seats, IT, recruitment and management an in-house team needs on top of
-- its pay: SID has no figure for them, so the comparison is a break-even, the overhead an hour at
-- which making costs as much as buying. Both sides are taken to give the same service: SID cannot
-- show it, as no queue has both employers.
-- Graded against the answer key: the hours bought and their cost, month by month, to the cent; the
-- in-house loaded pay, month by month, to the cent; the in-house hours worked. The overheads, and
-- whether the service would be the same, are not in the key.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- CARE_SOURCING_INFO: the assumptions of the care make-or-buy, one per row.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.CARE_SOURCING_INFO (
    ASSUMPTION_ORDER NUMBER(2,0)  NOT NULL COMMENT 'Order to show them in',
    ASSUMPTION_CODE  VARCHAR      NOT NULL COMMENT 'Code, e.g. OVERHEAD_EUR_HOUR',
    ASSUMPTION       VARCHAR      NOT NULL COMMENT 'What is assumed',
    VALUE            NUMBER(12,4) COMMENT 'Its value; NULL where no source was verified, and the results are then break-evens',
    UNIT             VARCHAR      COMMENT 'Unit of the value',
    SOURCE           VARCHAR      NOT NULL COMMENT 'Where the value comes from (SID, or the law it cites), or why there is none',
    IS_ESTIMATE      BOOLEAN      COMMENT 'TRUE for an assumption SID cannot confirm, FALSE for a value measured in SID or set by law; NULL with no value',
    CONSTRAINT PK_CARE_SOURCING_INFO PRIMARY KEY (ASSUMPTION_CODE) RELY
) COMMENT = 'Care make-or-buy: its assumptions, with their values and sources; the in-house overheads have none'
AS
WITH y AS (
    SELECT MAX(IFF(IS_COMPLETE AND MONTH_OF_YEAR = 12, YEAR, NULL)) AS Y FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), hc AS (
    -- permanent staff at each month end of the year, and those who left in it
    SELECT n.EMPLOYER, AVG(n.N) AS AVG_STAFF, MAX(l.LEAVERS) AS LEAVERS
    FROM (SELECT a.EMPLOYER, m.MONTH_START, COUNT(*) AS N
          FROM SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT a
          JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH m ON a.HIRE_DATE <= m.MONTH_END AND (a.LEAVE_DATE IS NULL OR a.LEAVE_DATE >= m.MONTH_END)
          WHERE a.CONTRACT = 'Sem termo' AND m.YEAR = (SELECT Y FROM y)
          GROUP BY 1, 2) n
    JOIN (SELECT EMPLOYER, COUNT_IF(YEAR(LEAVE_DATE) = (SELECT Y FROM y)) AS LEAVERS
          FROM SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT WHERE CONTRACT = 'Sem termo' GROUP BY 1) l ON l.EMPLOYER = n.EMPLOYER
    GROUP BY 1
)
SELECT 1, 'SOCIAL_SECURITY', 'Taxa social única a cargo da entidade empregadora, sobre a remuneração sem o subsídio de refeição', 0.2375, 'decimal',
       'Código dos Regimes Contributivos (Lei 110/2009), art. 53.º: entidade empregadora 23,75%, trabalhador 11% (ISS, Guia Prático de inscrição de trabalhador por conta de outrem)', FALSE
UNION ALL
SELECT 2, 'OVERHEAD_EUR_HOUR', 'Custos de uma equipa própria além do salário, por hora trabalhada: posto e instalações, informática, recrutamento e formação, chefias', NULL, 'EUR por hora',
       'Sem fonte verificada: o SID não os regista. Mostra-se o custo de equilíbrio por hora', NULL
UNION ALL
SELECT 3, 'TURNOVER_IN_HOUSE', 'Saída do pessoal efetivo da SnowTelco em ' || y.Y, ROUND(h.LEAVERS / h.AVG_STAFF, 4), 'por ano (decimal)',
       'Efetivos (contrato sem termo) que saíram no ano sobre os efetivos médios no fim de cada mês (DIM_CARE_AGENT)', FALSE
FROM hc h CROSS JOIN y WHERE h.EMPLOYER = 'SnowTelco'
UNION ALL
SELECT 4, 'TURNOVER_OUTSOURCER', 'Saída do pessoal efetivo da Atalaia Contact em ' || y.Y, ROUND(h.LEAVERS / h.AVG_STAFF, 4), 'por ano (decimal)',
       'Efetivos (contrato sem termo) que saíram no ano sobre os efetivos médios no fim de cada mês (DIM_CARE_AGENT)', FALSE
FROM hc h CROSS JOIN y WHERE h.EMPLOYER = 'Atalaia Contact'
UNION ALL
SELECT 5, 'SAME_QUALITY', 'Feito em casa ou comprado, o serviço é o mesmo: os mesmos tempos de atendimento e de espera e os mesmos contactos repetidos', NULL, NULL,
       'Pressuposto: cada fila tem um só empregador, por isso o SID não compara a mesma fila feita dos dois modos', TRUE
UNION ALL
SELECT 6, 'SAME_PAY', 'Feito em casa, cada hora custa o salário carregado do pessoal próprio de hoje, por função, antiguidade incluída', NULL, NULL,
       'Pressuposto: uma equipa nova poderia ganhar menos antes de ganhar antiguidade', TRUE
UNION ALL
SELECT 7, 'SUBSIDY_SPREAD', 'Os subsídios de férias e de Natal (um salário-base cada) repartem-se pelos 12 meses do ano', NULL, NULL,
       'Convenção: o custo de um mês não salta em junho e novembro, quando os subsídios se pagam (FCT_PAY_SLIP)', TRUE;

-- -----------------------------------------------------------------------------
-- FCT_CARE_SOURCING_MONTH: one row per month the outsourcer has invoiced and queue: the hours, the
-- contacts and their quality, and the hours bought at the outsourcer's prices and made at SnowTelco's.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CARE_SOURCING_MONTH (
    MONTH_START              DATE         NOT NULL COMMENT 'Month (one the outsourcer has invoiced)',
    QUEUE_ID                 NUMBER(38,0) NOT NULL COMMENT 'Queue (DIM_CARE_QUEUE)',
    QUEUE_NAME               VARCHAR      NOT NULL COMMENT 'Queue, e.g. Faturação e pagamentos',
    EMPLOYER                 VARCHAR      NOT NULL COMMENT 'Who runs it: Atalaia Contact (bought) or SnowTelco (made in house)',
    IS_OUTSOURCED            BOOLEAN      NOT NULL COMMENT 'TRUE for the outsourcer''s queues',
    AGENT_HOURS              NUMBER(10,2) NOT NULL COMMENT 'Hours its agents worked on the roster, training included',
    SUPERVISOR_HOURS         NUMBER(10,2) NOT NULL COMMENT 'Hours its supervisors worked on the roster',
    TRAINING_HOURS           NUMBER(10,2) NOT NULL COMMENT 'Of those, hours in training (Formação)',
    CONTACTS                 NUMBER(9,0)  NOT NULL COMMENT 'Contact-centre contacts its agents handled; 0 for Televendas, the back office and the written complaints, which handle none',
    CALLS_HANDLED            NUMBER(9,0)  NOT NULL COMMENT 'Of them, calls (the voice queues)',
    HANDLE_MINUTES           NUMBER(12,1) COMMENT 'Minutes its agents spent on those calls; NULL with no calls',
    CALLS_ANSWERED           NUMBER(9,0)  NOT NULL COMMENT 'Calls answered, on the voice queues',
    CALLS_WITHIN_60S         NUMBER(9,0)  NOT NULL COMMENT 'Of them, answered within 60 seconds of the caller asking for an agent (DL 134/2009)',
    REPEAT_CONTACTS          NUMBER(9,0)  NOT NULL COMMENT 'Contacts handled whose customer came back to the contact centre within 7 days',
    AHT_MIN                  NUMBER(6,2)  COMMENT 'Average minutes handling a call; NULL with no calls',
    SL60_PCT                 NUMBER(6,2)  COMMENT 'Calls answered within 60 seconds over calls answered, %; NULL off the voice queues',
    REPEAT_7D_PCT            NUMBER(6,2)  COMMENT 'Repeat contacts over contacts handled, %; NULL with none handled',
    BUY_AGENT_EUR_HOUR       NUMBER(10,4) NOT NULL COMMENT 'The outsourcer''s price of an agent hour that month: its invoice''s agent amount over the hours its agents worked, EUR before VAT',
    BUY_SUPERVISOR_EUR_HOUR  NUMBER(10,4) NOT NULL COMMENT 'Its price of a supervisor hour, EUR before VAT',
    MAKE_AGENT_EUR_HOUR      NUMBER(10,4) NOT NULL COMMENT 'SnowTelco''s own loaded pay per agent hour worked that month, EUR',
    MAKE_SUPERVISOR_EUR_HOUR NUMBER(10,4) NOT NULL COMMENT 'Its loaded pay per supervisor hour worked, EUR',
    BOUGHT_EUR               NUMBER(14,4) NOT NULL COMMENT 'The hours at the outsourcer''s prices, EUR before VAT: for its queues, their share of the invoice',
    MADE_PAY_EUR             NUMBER(14,4) NOT NULL COMMENT 'The hours at SnowTelco''s own loaded pay, EUR: for its queues, their share of the pay',
    MADE_EUR                 NUMBER(14,4) COMMENT 'The made pay plus the in-house overheads (CARE_SOURCING_INFO); NULL while the overheads have no verified value',
    BREAK_EVEN_OVERHEAD_EUR_HOUR NUMBER(10,4) COMMENT 'Bought less made pay over the hours, EUR: the overheads an hour an in-house team could carry before making cost more than buying',
    CONSTRAINT PK_FCT_CARE_SOURCING_MONTH PRIMARY KEY (MONTH_START, QUEUE_ID) RELY
) COMMENT = 'Care make-or-buy: each month and queue, the hours, contacts and quality, and the hours bought at the outsourcer''s prices and made at SnowTelco''s own pay'
AS
WITH info AS (
    SELECT MAX(IFF(ASSUMPTION_CODE = 'SOCIAL_SECURITY', VALUE, NULL)) AS SS, MAX(IFF(ASSUMPTION_CODE = 'OVERHEAD_EUR_HOUR', VALUE, NULL)) AS OH
    FROM SID_ANALYTICS.SEMANTIC.CARE_SOURCING_INFO
), inv AS (
    -- the invoice's lines by role: 'Horas de atendimento - Atalaia Contact - Centro do Porto - 2025-03 (18290.0 h x 14.32 EUR)'
    SELECT i.SERVICE_MONTH AS MONTH_START,
           SUM(IFF(r.DESCRIPTION LIKE 'Horas de atendimento%', -r.QUANTITY, 0)) AS AGENT_EUR,
           SUM(IFF(r.DESCRIPTION LIKE 'Horas de supervisão%', -r.QUANTITY, 0)) AS SUP_EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_OUTSOURCER_INVOICE i
    JOIN SID_ANALYTICS.ENGAGED_PARTY.APPLIED_PARTY_BILLING_RATE r ON r.PARTY_SETTLEMENT_ID = i.INVOICE_ID
    WHERE r.DESCRIPTION LIKE 'Horas de %'
    GROUP BY 1
), ros AS (
    SELECT r.ROSTER_MONTH AS MONTH_START, r.QUEUE_ID,
           SUM(IFF(a.ROLE = 'Supervisor', 0, r.WORKED_MINUTES)) / 60 AS AGENT_H, SUM(IFF(a.ROLE = 'Supervisor', r.WORKED_MINUTES, 0)) / 60 AS SUP_H,
           SUM(IFF(r.ENTRY_KIND = 'Formação', r.WORKED_MINUTES, 0)) / 60 AS TRAINING_H
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_ROSTER r
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT a ON a.AGENT_ID = r.AGENT_ID
    WHERE r.ROSTER_MONTH IN (SELECT MONTH_START FROM inv)
    GROUP BY 1, 2
), emp_h AS (
    SELECT r.MONTH_START, q.EMPLOYER, SUM(r.AGENT_H) AS AGENT_H, SUM(r.SUP_H) AS SUP_H
    FROM ros r JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_QUEUE q ON q.QUEUE_ID = r.QUEUE_ID
    GROUP BY 1, 2
), price AS (
    -- the invoice's amount by role over the hours the outsourcer's staff worked: its queues add up to the invoice
    SELECT i.MONTH_START, i.AGENT_EUR / NULLIF(h.AGENT_H, 0) AS AGENT_RATE, i.SUP_EUR / NULLIF(h.SUP_H, 0) AS SUP_RATE
    FROM inv i JOIN emp_h h ON h.MONTH_START = i.MONTH_START AND h.EMPLOYER = 'Atalaia Contact'
), pay AS (
    -- loaded pay: the base with the two subsidies spread over the year (14/12), the night premium, both
    -- with the employer's social security, and the meal allowance
    SELECT p.PAY_MONTH AS MONTH_START,
           SUM(IFF(a.ROLE = 'Supervisor', 0, (p.BASE_PAY_EUR * 14 / 12 + p.NIGHT_PAY_EUR) * (1 + info.SS) + p.MEAL_ALLOWANCE_EUR)) AS AGENT_EUR,
           SUM(IFF(a.ROLE = 'Supervisor', (p.BASE_PAY_EUR * 14 / 12 + p.NIGHT_PAY_EUR) * (1 + info.SS) + p.MEAL_ALLOWANCE_EUR, 0)) AS SUP_EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_PAY_SLIP p
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT a ON a.AGENT_ID = p.AGENT_ID
    CROSS JOIN info
    WHERE p.PAY_MONTH IN (SELECT MONTH_START FROM inv)
    GROUP BY 1
), con AS (
    -- contact-centre contacts, each with the customer's next one
    SELECT c.CONTACT_MONTH AS MONTH_START, c.QUEUE_ID, c.IS_HANDLED_BY_AGENT, c.CALL_HANDLE_SECONDS, c.ANSWER_WAIT_SECONDS, c.IS_ANSWERED_WITHIN_60S,
           DATEDIFF(day, c.CONTACT_DAY, LEAD(c.CONTACT_DAY) OVER (PARTITION BY c.CUSTOMER_ID ORDER BY c.START_TS, c.CONTACT_ID)) <= 7 AND c.CUSTOMER_ID IS NOT NULL AS IS_REPEAT
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT c
    WHERE c.IS_CONTACT_CENTRE_CHANNEL
), q AS (
    SELECT c.MONTH_START, c.QUEUE_ID, COUNT_IF(c.IS_HANDLED_BY_AGENT) AS N, SUM(IFF(c.IS_HANDLED_BY_AGENT, c.CALL_HANDLE_SECONDS, NULL)) / 60 AS HANDLE_MIN,
           COUNT_IF(c.IS_HANDLED_BY_AGENT AND c.CALL_HANDLE_SECONDS IS NOT NULL) AS CALLS,
           COUNT_IF(c.ANSWER_WAIT_SECONDS IS NOT NULL) AS ANSWERED, COUNT_IF(c.IS_ANSWERED_WITHIN_60S) AS WITHIN_60, COUNT_IF(c.IS_HANDLED_BY_AGENT AND c.IS_REPEAT) AS REPEATS
    FROM con c
    WHERE c.MONTH_START IN (SELECT MONTH_START FROM inv)
    GROUP BY 1, 2
), b AS (
    SELECT r.*, qu.QUEUE_NAME, qu.EMPLOYER, qu.EMPLOYER = 'Atalaia Contact' AS IS_OUT, qu.IS_VOICE_QUEUE,
           i.AGENT_RATE, i.SUP_RATE, p.AGENT_EUR / NULLIF(o.AGENT_H, 0) AS MAKE_AGENT, p.SUP_EUR / NULLIF(o.SUP_H, 0) AS MAKE_SUP,
           COALESCE(q.N, 0) AS N, q.HANDLE_MIN, q.CALLS, COALESCE(q.ANSWERED, 0) AS ANSWERED, COALESCE(q.WITHIN_60, 0) AS WITHIN_60, COALESCE(q.REPEATS, 0) AS REPEATS
    FROM ros r
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_QUEUE qu ON qu.QUEUE_ID = r.QUEUE_ID
    JOIN price i ON i.MONTH_START = r.MONTH_START
    JOIN pay p ON p.MONTH_START = r.MONTH_START
    JOIN emp_h o ON o.MONTH_START = r.MONTH_START AND o.EMPLOYER = 'SnowTelco'
    LEFT JOIN q ON q.MONTH_START = r.MONTH_START AND q.QUEUE_ID = r.QUEUE_ID
), c AS (
    SELECT b.*, b.AGENT_H * b.AGENT_RATE + b.SUP_H * b.SUP_RATE AS BOUGHT, b.AGENT_H * b.MAKE_AGENT + b.SUP_H * b.MAKE_SUP AS MADE_PAY
    FROM b
)
SELECT c.MONTH_START, c.QUEUE_ID, c.QUEUE_NAME, c.EMPLOYER, c.IS_OUT, ROUND(c.AGENT_H, 2), ROUND(c.SUP_H, 2), ROUND(c.TRAINING_H, 2),
       c.N, COALESCE(c.CALLS, 0), ROUND(c.HANDLE_MIN, 1), c.ANSWERED, c.WITHIN_60, c.REPEATS,
       ROUND(c.HANDLE_MIN / NULLIF(c.CALLS, 0), 2), IFF(c.IS_VOICE_QUEUE, ROUND(100 * c.WITHIN_60 / NULLIF(c.ANSWERED, 0), 2), NULL),
       ROUND(100 * c.REPEATS / NULLIF(c.N, 0), 2),
       ROUND(c.AGENT_RATE, 4), ROUND(c.SUP_RATE, 4), ROUND(c.MAKE_AGENT, 4), ROUND(c.MAKE_SUP, 4),
       ROUND(c.BOUGHT, 4), ROUND(c.MADE_PAY, 4), ROUND(c.MADE_PAY + info.OH * (c.AGENT_H + c.SUP_H), 4),
       ROUND((c.BOUGHT - c.MADE_PAY) / NULLIF(c.AGENT_H + c.SUP_H, 0), 4)
FROM c CROSS JOIN info;

-- -----------------------------------------------------------------------------
-- FCT_CARE_SOURCING: one row per year and queue: the hours, contacts and quality of its invoiced
-- months, the cost bought and made, the cost per contact each way, and the break-even overhead.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CARE_SOURCING (
    YEAR                         NUMBER(4,0)  NOT NULL COMMENT 'Year',
    QUEUE_ID                     NUMBER(38,0) NOT NULL COMMENT 'Queue (DIM_CARE_QUEUE)',
    QUEUE_NAME                   VARCHAR      NOT NULL COMMENT 'Queue, e.g. Faturação e pagamentos',
    EMPLOYER                     VARCHAR      NOT NULL COMMENT 'Atalaia Contact (bought) or SnowTelco (made in house)',
    IS_OUTSOURCED                BOOLEAN      NOT NULL COMMENT 'TRUE for the outsourcer''s queues',
    MONTHS                       NUMBER(2,0)  NOT NULL COMMENT 'Months of the year the outsourcer has invoiced: 12 for a whole year',
    IS_COMPLETE_YEAR             BOOLEAN      NOT NULL COMMENT 'TRUE when all 12 months are in',
    AGENT_HOURS                  NUMBER(12,2) NOT NULL COMMENT 'Hours its agents worked, training included',
    SUPERVISOR_HOURS             NUMBER(12,2) NOT NULL COMMENT 'Hours its supervisors worked',
    CONTACTS                     NUMBER(10,0) NOT NULL COMMENT 'Contact-centre contacts its agents handled',
    AHT_MIN                      NUMBER(6,2)  COMMENT 'Average minutes handling a call; NULL with no calls',
    SL60_PCT                     NUMBER(6,2)  COMMENT 'Calls answered within 60 seconds over calls answered, %; NULL off the voice queues',
    REPEAT_7D_PCT                NUMBER(6,2)  COMMENT 'Contacts handled whose customer came back within 7 days, %',
    BUY_AGENT_EUR_HOUR           NUMBER(10,4) NOT NULL COMMENT 'The outsourcer''s price of an agent hour over the year: its invoices over its agents'' hours, EUR before VAT',
    BUY_SUPERVISOR_EUR_HOUR      NUMBER(10,4) NOT NULL COMMENT 'Its price of a supervisor hour, EUR before VAT',
    MAKE_AGENT_EUR_HOUR          NUMBER(10,4) NOT NULL COMMENT 'SnowTelco''s own loaded pay per agent hour worked over the year, EUR: its agents'' loaded pay over their hours',
    MAKE_SUPERVISOR_EUR_HOUR     NUMBER(10,4) NOT NULL COMMENT 'Its loaded pay per supervisor hour worked, EUR',
    BOUGHT_EUR                   NUMBER(14,2) NOT NULL COMMENT 'The hours at the outsourcer''s prices, EUR before VAT: for its queues, what it invoiced',
    MADE_PAY_EUR                 NUMBER(14,2) NOT NULL COMMENT 'The year''s hours at the year''s own loaded pay per hour, EUR: for SnowTelco''s queues, their share of its pay',
    MADE_EUR                     NUMBER(14,2) COMMENT 'The made pay plus the in-house overheads; NULL while the overheads have no verified value',
    SAVING_EUR                   NUMBER(14,2) COMMENT 'Bought less made, EUR (positive when making costs less); NULL while the overheads have no verified value',
    BOUGHT_EUR_PER_CONTACT       NUMBER(8,2)  COMMENT 'Bought over the contacts handled, EUR; NULL with none',
    MADE_PAY_EUR_PER_CONTACT     NUMBER(8,2)  COMMENT 'Made pay over the contacts handled, EUR: before the overheads',
    MADE_EUR_PER_CONTACT         NUMBER(8,2)  COMMENT 'Made, overheads included, over the contacts handled; NULL while the overheads have no verified value',
    BREAK_EVEN_OVERHEAD_EUR      NUMBER(14,2) NOT NULL COMMENT 'Bought less made pay, EUR: the overheads a year an in-house team could carry before making cost more than buying',
    BREAK_EVEN_OVERHEAD_EUR_HOUR NUMBER(10,4) COMMENT 'The same per hour worked, EUR: needs no overhead figure',
    BREAK_EVEN_OVERHEAD_PCT      NUMBER(7,4)  COMMENT 'The same over the made pay, %',
    CONSTRAINT PK_FCT_CARE_SOURCING PRIMARY KEY (YEAR, QUEUE_ID) RELY
) COMMENT = 'Care make-or-buy: each year and queue, the contacts and quality, the cost bought and made at SnowTelco''s own pay, the cost per contact each way, and the overhead an hour at which they break even'
AS
WITH info AS (
    SELECT MAX(IFF(ASSUMPTION_CODE = 'SOCIAL_SECURITY', VALUE, NULL)) AS SS, MAX(IFF(ASSUMPTION_CODE = 'OVERHEAD_EUR_HOUR', VALUE, NULL)) AS OH
    FROM SID_ANALYTICS.SEMANTIC.CARE_SOURCING_INFO
), y AS (
    SELECT YEAR(m.MONTH_START) AS YEAR, m.QUEUE_ID, ANY_VALUE(m.QUEUE_NAME) AS QUEUE_NAME, ANY_VALUE(m.EMPLOYER) AS EMPLOYER, ANY_VALUE(m.IS_OUTSOURCED) AS IS_OUT,
           COUNT(*) AS MONTHS, SUM(m.AGENT_HOURS) AS AGENT_H, SUM(m.SUPERVISOR_HOURS) AS SUP_H, SUM(m.CONTACTS) AS N,
           SUM(m.HANDLE_MINUTES) / NULLIF(SUM(m.CALLS_HANDLED), 0) AS AHT,
           SUM(m.CALLS_WITHIN_60S) / NULLIF(SUM(m.CALLS_ANSWERED), 0) AS SL, SUM(m.REPEAT_CONTACTS) / NULLIF(SUM(m.CONTACTS), 0) AS REP,
           ANY_VALUE(qu.IS_VOICE_QUEUE) AS IS_VOICE, SUM(m.BOUGHT_EUR) AS BOUGHT,
           SUM(m.AGENT_HOURS * m.BUY_AGENT_EUR_HOUR) AS BUY_AGENT_EUR, SUM(m.SUPERVISOR_HOURS * m.BUY_SUPERVISOR_EUR_HOUR) AS BUY_SUP_EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_SOURCING_MONTH m
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_QUEUE qu ON qu.QUEUE_ID = m.QUEUE_ID
    GROUP BY 1, 2
), pay AS (
    -- SnowTelco's own loaded pay in the year's months, by role, as in FCT_CARE_SOURCING_MONTH
    SELECT YEAR(p.PAY_MONTH) AS YEAR,
           SUM(IFF(a.ROLE = 'Supervisor', 0, (p.BASE_PAY_EUR * 14 / 12 + p.NIGHT_PAY_EUR) * (1 + info.SS) + p.MEAL_ALLOWANCE_EUR)) AS AGENT_EUR,
           SUM(IFF(a.ROLE = 'Supervisor', (p.BASE_PAY_EUR * 14 / 12 + p.NIGHT_PAY_EUR) * (1 + info.SS) + p.MEAL_ALLOWANCE_EUR, 0)) AS SUP_EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_PAY_SLIP p
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT a ON a.AGENT_ID = p.AGENT_ID
    CROSS JOIN info
    WHERE p.PAY_MONTH IN (SELECT DISTINCT MONTH_START FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_SOURCING_MONTH)
    GROUP BY 1
), r AS (
    -- the year's prices by role: the outsourcer's invoices over its staff's hours, SnowTelco's own pay over its own staff's hours
    SELECT y.YEAR, SUM(IFF(y.IS_OUT, y.BUY_AGENT_EUR, 0)) / NULLIF(SUM(IFF(y.IS_OUT, y.AGENT_H, 0)), 0) AS BUY_AGENT,
           SUM(IFF(y.IS_OUT, y.BUY_SUP_EUR, 0)) / NULLIF(SUM(IFF(y.IS_OUT, y.SUP_H, 0)), 0) AS BUY_SUP,
           MAX(p.AGENT_EUR) / NULLIF(SUM(IFF(y.IS_OUT, 0, y.AGENT_H)), 0) AS MAKE_AGENT, MAX(p.SUP_EUR) / NULLIF(SUM(IFF(y.IS_OUT, 0, y.SUP_H)), 0) AS MAKE_SUP
    FROM y JOIN pay p ON p.YEAR = y.YEAR
    GROUP BY 1
), z AS (
    SELECT y.*, y.AGENT_H * r.MAKE_AGENT + y.SUP_H * r.MAKE_SUP AS MADE_PAY, r.BUY_AGENT, r.BUY_SUP, r.MAKE_AGENT, r.MAKE_SUP
    FROM y JOIN r ON r.YEAR = y.YEAR
)
SELECT z.YEAR, z.QUEUE_ID, z.QUEUE_NAME, z.EMPLOYER, z.IS_OUT, z.MONTHS, z.MONTHS = 12, z.AGENT_H, z.SUP_H, z.N,
       ROUND(z.AHT, 2), IFF(z.IS_VOICE, ROUND(100 * z.SL, 2), NULL), ROUND(100 * z.REP, 2),
       ROUND(z.BUY_AGENT, 4), ROUND(z.BUY_SUP, 4), ROUND(z.MAKE_AGENT, 4), ROUND(z.MAKE_SUP, 4),
       ROUND(z.BOUGHT, 2), ROUND(z.MADE_PAY, 2), ROUND(z.MADE_PAY + info.OH * (z.AGENT_H + z.SUP_H), 2),
       ROUND(z.BOUGHT - z.MADE_PAY - info.OH * (z.AGENT_H + z.SUP_H), 2),
       ROUND(z.BOUGHT / NULLIF(z.N, 0), 2), ROUND(z.MADE_PAY / NULLIF(z.N, 0), 2), ROUND((z.MADE_PAY + info.OH * (z.AGENT_H + z.SUP_H)) / NULLIF(z.N, 0), 2),
       ROUND(z.BOUGHT - z.MADE_PAY, 2), ROUND((z.BOUGHT - z.MADE_PAY) / NULLIF(z.AGENT_H + z.SUP_H, 0), 4), ROUND(100 * (z.BOUGHT - z.MADE_PAY) / NULLIF(z.MADE_PAY, 0), 4)
FROM z CROSS JOIN info;
