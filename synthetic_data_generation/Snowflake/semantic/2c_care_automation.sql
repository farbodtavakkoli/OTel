-- =============================================================================
-- Semantic layer: the business case for AI in customer care (SV_CARE)
-- What the contact centre costs each month (SnowTelco's agents at their gross pay, Atalaia
-- Contact's at its invoices), and every contact-centre contact (helpline, chat, e-mail)
-- by month, channel and reason, classed by what AI could do with it, with the cost of the
-- contacts agents handled. The class is a rule, stated here and in the view:
--   Resolúvel por um agente de IA  routine requests an AI agent can resolve end to end through
--                                  the APIs: bill questions, tariff changes, sales information
--                                  and price complaints (first-contact resolution 86-98% on the
--                                  helpline, so they need no follow-up);
--   Evitável com aviso proativo    contacts about an incident (through their trouble ticket) that
--                                  came 15 minutes or more after it was raised, which a notice
--                                  sent by then would have reached first (FCT_INCIDENT);
--   Assistido por IA               the rest, where an AI assistant helps the agent: faults,
--                                  equipment, coverage, disputes, cancellations, complaints.
-- Each employer's month is spread evenly over the contacts its agents handled; contacts the
-- virtual assistant or the IVR closed carry no agent cost. Atalaia Contact invoices a month
-- after it ends, so the latest, partial month has no cost for it yet (IS_INVOICED FALSE). The savings in SV_CARE are scenarios
-- (shares of the first two classes), not measurements.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_CARE_COST_MONTH: one row per month and employer: agents, hours worked, what they cost
-- and the contacts they handled.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CARE_COST_MONTH (
    MONTH_START          DATE         NOT NULL COMMENT 'Month',
    EMPLOYER             VARCHAR      NOT NULL COMMENT 'SnowTelco (in-house) or Atalaia Contact (the outsourcer)',
    AGENTS               NUMBER(6,0)  NOT NULL COMMENT 'Agents and supervisors rostered in the month',
    WORKED_HOURS         NUMBER(12,1) NOT NULL COMMENT 'Hours worked on the roster',
    IS_INVOICED          BOOLEAN      NOT NULL COMMENT 'TRUE when the month''s cost is known: SnowTelco''s pay slips or Atalaia Contact''s invoice issued',
    COST_EUR             NUMBER(14,2) COMMENT 'SnowTelco: gross pay on the pay slips; Atalaia Contact: its invoice before VAT; NULL until invoiced',
    AGENT_CONTACTS       NUMBER(9,0)  NOT NULL COMMENT 'Contacts the employer''s agents handled (any contact-centre channel)',
    COST_PER_CONTACT_EUR NUMBER(10,2) COMMENT 'Cost over the contacts handled',
    CONSTRAINT PK_FCT_CARE_COST_MONTH PRIMARY KEY (MONTH_START, EMPLOYER) RELY
) COMMENT = 'Contact-centre cost by month and employer: agents, hours, pay or invoices, contacts handled and the cost of each'
AS
WITH cal AS (
    SELECT MONTH_START FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), ros AS (
    SELECT ROSTER_MONTH AS MONTH_START, EMPLOYER, COUNT(DISTINCT AGENT_ID) AS AGENTS, SUM(WORKED_MINUTES) / 60 AS HOURS
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_ROSTER GROUP BY 1, 2
), pay AS (
    SELECT PAY_MONTH AS MONTH_START, SUM(GROSS_PAY_EUR) AS EUR FROM SID_ANALYTICS.SEMANTIC.FCT_PAY_SLIP GROUP BY 1
), inv AS (
    SELECT SERVICE_MONTH AS MONTH_START, SUM(NET_EUR) AS EUR FROM SID_ANALYTICS.SEMANTIC.FCT_OUTSOURCER_INVOICE GROUP BY 1
), con AS (
    SELECT c.CONTACT_MONTH AS MONTH_START, a.EMPLOYER, COUNT(*) AS N
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT c JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT a ON a.AGENT_ID = c.AGENT_ID
    WHERE c.IS_HANDLED_BY_AGENT AND c.IS_CONTACT_CENTRE_CHANNEL
    GROUP BY 1, 2
)
SELECT r.MONTH_START, r.EMPLOYER, r.AGENTS, ROUND(r.HOURS, 1),
       IFF(r.EMPLOYER = 'SnowTelco', p.EUR, i.EUR) IS NOT NULL, IFF(r.EMPLOYER = 'SnowTelco', p.EUR, i.EUR), COALESCE(c.N, 0),
       ROUND(IFF(r.EMPLOYER = 'SnowTelco', p.EUR, i.EUR) / NULLIF(c.N, 0), 2)
FROM ros r
JOIN cal ON cal.MONTH_START = r.MONTH_START
LEFT JOIN pay p ON p.MONTH_START = r.MONTH_START
LEFT JOIN inv i ON i.MONTH_START = r.MONTH_START
LEFT JOIN con c ON c.MONTH_START = r.MONTH_START AND c.EMPLOYER = r.EMPLOYER;

-- -----------------------------------------------------------------------------
-- FCT_CARE_AUTOMATION: one row per month, channel, reason and class of contact-centre
-- contacts: how many, how many agents handled, their handle time, cost and hours.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CARE_AUTOMATION (
    MONTH_START            DATE         NOT NULL COMMENT 'Month of the contacts',
    CHANNEL                VARCHAR      NOT NULL COMMENT 'Linha de apoio (helpline), Chat or E-mail',
    REASON                 VARCHAR      NOT NULL COMMENT 'Reason for the contact, e.g. Dúvida sobre fatura, Avaria técnica',
    AUTOMATION_CLASS       VARCHAR      NOT NULL COMMENT 'What AI could do with it: Resolúvel por um agente de IA, Evitável com aviso proativo or Assistido por IA',
    CONTACTS               NUMBER(9,0)  NOT NULL COMMENT 'Contacts',
    AGENT_CONTACTS         NUMBER(9,0)  NOT NULL COMMENT 'Of them, handled by an agent (the rest the virtual assistant or the IVR closed)',
    RESOLVED_FIRST_CONTACT NUMBER(9,0)  NOT NULL COMMENT 'Of them, resolved at the first contact',
    HANDLE_HOURS           NUMBER(12,1) NOT NULL COMMENT 'Agent handle time of the helpline calls, hours (chats and e-mails record none)',
    COST_EUR               NUMBER(14,2) NOT NULL COMMENT 'The agent-handled contacts at their employer''s cost per contact handled that month (FCT_CARE_COST_MONTH), EUR; nothing for a month not yet invoiced',
    AGENT_HOURS            NUMBER(12,1) NOT NULL COMMENT 'The agent-handled contacts at their employer''s worked hours per contact handled that month',
    CONSTRAINT PK_FCT_CARE_AUTOMATION PRIMARY KEY (MONTH_START, CHANNEL, REASON, AUTOMATION_CLASS) RELY
) COMMENT = 'Contact-centre contacts by month, channel, reason and what AI could do with them, with the cost and hours of those agents handled'
AS
WITH unit AS (
    SELECT MONTH_START, EMPLOYER, COST_EUR / NULLIF(AGENT_CONTACTS, 0) AS EUR_PER_CONTACT, WORKED_HOURS / NULLIF(AGENT_CONTACTS, 0) AS HOURS_PER_CONTACT
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_COST_MONTH
), reachable AS (
    -- contacts about an incident, 15 minutes or more after it was raised
    SELECT c.CONTACT_ID
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT c
    JOIN SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET t ON t.TICKET_NUMBER = c.TICKET_NUMBER
    JOIN SID_ANALYTICS.SEMANTIC.FCT_INCIDENT i ON i.PROBLEM_ID = t.NETWORK_PROBLEM_ID
    WHERE DATEDIFF(minute, i.RAISED_TS, c.START_TS) >= 15
), x AS (
    SELECT c.CONTACT_MONTH AS MONTH_START, c.CHANNEL, c.REASON,
           CASE WHEN r.CONTACT_ID IS NOT NULL THEN 'Evitável com aviso proativo'
                WHEN c.REASON IN ('Dúvida sobre fatura', 'Alteração de tarifário', 'Informações comerciais', 'Reclamação de preço')
                  THEN 'Resolúvel por um agente de IA'
                ELSE 'Assistido por IA' END AS AUTOMATION_CLASS,
           c.IS_HANDLED_BY_AGENT, c.IS_RESOLVED_FIRST_CONTACT, c.CALL_HANDLE_SECONDS,
           IFF(c.IS_HANDLED_BY_AGENT, COALESCE(u.EUR_PER_CONTACT, 0), 0) AS EUR, IFF(c.IS_HANDLED_BY_AGENT, COALESCE(u.HOURS_PER_CONTACT, 0), 0) AS HOURS
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT c
    LEFT JOIN reachable r ON r.CONTACT_ID = c.CONTACT_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT a ON a.AGENT_ID = c.AGENT_ID
    LEFT JOIN unit u ON u.MONTH_START = c.CONTACT_MONTH AND u.EMPLOYER = a.EMPLOYER
    WHERE c.IS_CONTACT_CENTRE_CHANNEL AND c.CONTACT_MONTH IS NOT NULL
)
SELECT x.MONTH_START, x.CHANNEL, x.REASON, x.AUTOMATION_CLASS, COUNT(*), COUNT_IF(x.IS_HANDLED_BY_AGENT), COUNT_IF(x.IS_RESOLVED_FIRST_CONTACT),
       ROUND(COALESCE(SUM(x.CALL_HANDLE_SECONDS), 0) / 3600, 1), ROUND(SUM(x.EUR), 2), ROUND(SUM(x.HOURS), 1)
FROM x
GROUP BY x.MONTH_START, x.CHANNEL, x.REASON, x.AUTOMATION_CLASS;
