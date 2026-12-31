-- =============================================================================
-- Semantic layer: contact-centre facts (SV_CARE)
-- The queues and who staffs them, the agents and supervisors (SnowTelco's own team and the
-- outsourcer Atalaia Contact), every customer contact in every channel with its queue, call
-- attempts, wait, agent, callback and whether it was resolved at first contact, the
-- helpline's half-hourly queue counts, the rosters (shifts, training, leave, absence),
-- callbacks, employment days for headcount and turnover, the agents' monthly performance, the staff's
-- pay slips, the outsourcer's monthly invoices, telemarketing calls, roaming alerts and the
-- business rules broken into their statements, rebuilt from SID.
--
-- Two calendars come from SID itself. A working day is a day on which the queues that open
-- on working days only ('Dias úteis') have shifts, so weekends and public holidays are not.
-- An event day is a day with contacts about a storm, a fire or the blackout, a repeat contact
-- about service still not restored, or the SIM-swap fraud wave.
-- Some values are read from SID texts: a call attempt's outcome, wait, arrival minute and
-- queue; an agent's site, contract and weekly hours; a roster entry's meal break and
-- overtime; an invoice line's hours, rate and month; an alert's fair-use limit and price.
-- A contact's trouble ticket carries the contact's number (TT-<date>-<n> for
-- INT-<date>-<n>) and a callback names its contact ('(INT-<n>)'): SID has no other link for
-- either. 90_checks.sql checks they are complete.
-- Month keys are NULL outside the reporting calendar (DIM_MONTH starts in October 2024).
-- =============================================================================

-- -----------------------------------------------------------------------------
-- DIM_CARE_DAY: one row per day of the reporting calendar, with the working days and the
-- event days read from SID.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DIM_CARE_DAY (
    DAY            DATE        NOT NULL COMMENT 'Calendar day',
    MONTH_START    DATE        NOT NULL COMMENT 'First day of the month (DIM_MONTH)',
    DAY_OF_WEEK    NUMBER(1,0) NOT NULL COMMENT 'Day of the week, 1 = Monday to 7 = Sunday',
    DAY_NAME       VARCHAR     NOT NULL COMMENT 'segunda-feira to domingo',
    IS_WEEKEND     BOOLEAN     NOT NULL COMMENT 'TRUE on Saturdays and Sundays',
    IS_WORKING_DAY BOOLEAN     NOT NULL COMMENT 'TRUE on working days (dias úteis), the days the working-day-only queues have shifts; weekends and public holidays are not',
    IS_EVENT_DAY   BOOLEAN     NOT NULL COMMENT 'TRUE on days with contacts about a storm, a fire, the blackout, service still not restored after one, or the SIM-swap fraud wave',
    EVENT_REASONS  VARCHAR     COMMENT 'The event reasons of the day''s contacts, e.g. Falha de serviço (intempérie)',
    CONSTRAINT PK_DIM_CARE_DAY PRIMARY KEY (DAY) RELY
) COMMENT = 'Days of the reporting calendar with working days and the storm, fire, blackout and fraud days, as SID records them'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_DAY, MAX(SNAPSHOT_DATE) AS LAST_DAY FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), d AS (
    SELECT DATEADD(day, g.N, cal.FIRST_DAY) AS DAY
    FROM (SELECT ROW_NUMBER() OVER (ORDER BY SEQ4()) - 1 AS N FROM TABLE(GENERATOR(ROWCOUNT => 4000))) g
    CROSS JOIN cal
    WHERE DATEADD(day, g.N, cal.FIRST_DAY) <= cal.LAST_DAY
), wd AS (
    SELECT DISTINCT ce.VALID_FOR_START_DATE_TIME::DATE AS DAY
    FROM SID_ANALYTICS.COMMON.CALENDAR_EVENT ce
    JOIN SID_ANALYTICS.COMMON.WORK_SCHEDULE ws ON ws.WORK_SCHEDULE_ID = ce.CALENDAR_ID
    WHERE ce.ID LIKE 'TRN-%' AND ws.DESCRIPTION LIKE '%: Dias úteis,%'
), ev AS (
    SELECT TO_DATE(LEFT(PERIOD, 10)) AS DAY, LISTAGG(DISTINCT DESCRIPTION, ', ') WITHIN GROUP (ORDER BY DESCRIPTION) AS REASONS
    FROM SID_ANALYTICS.COMMON.COMMUNICATION_INTERACTION
    WHERE ID LIKE 'INT-%'
      AND DESCRIPTION IN ('Falha de serviço (intempérie)', 'Falha de serviço (incêndio)', 'Falha de serviço (apagão)',
                          'Reclamação: serviço ainda não reposto', 'Perda de serviço móvel - suspeita de SIM swap')
    GROUP BY 1
)
SELECT d.DAY, DATE_TRUNC(month, d.DAY)::DATE, DAYOFWEEKISO(d.DAY),
       DECODE(DAYOFWEEKISO(d.DAY), 1, 'segunda-feira', 2, 'terça-feira', 3, 'quarta-feira', 4, 'quinta-feira', 5, 'sexta-feira', 6, 'sábado', 'domingo'),
       DAYOFWEEKISO(d.DAY) >= 6, wd.DAY IS NOT NULL, ev.DAY IS NOT NULL, ev.REASONS
FROM d
LEFT JOIN wd ON wd.DAY = d.DAY
LEFT JOIN ev ON ev.DAY = d.DAY
ORDER BY d.DAY;

-- -----------------------------------------------------------------------------
-- FCT_CALL_ATTEMPT: one row per helpline call attempt and per chat's callback request,
-- parsed from the contact's items. It feeds FCT_CARE_CONTACT and FCT_QUEUE_INTERVAL and is
-- not in the view (queue counts come from FCT_QUEUE_INTERVAL).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CALL_ATTEMPT (
    ATTEMPT_ID      NUMBER(38,0)  NOT NULL COMMENT 'SID CommunicationInteractionItem ID of the attempt',
    CONTACT_ID      NUMBER(38,0)  NOT NULL COMMENT 'Care contact (CommunicationInteraction) the attempt belongs to',
    ATTEMPT_NUMBER  NUMBER(1,0)   NOT NULL COMMENT '1 for the call, 2 and 3 for redials after hanging up; 0 for a chat''s callback request',
    QUEUE_ID        NUMBER(38,0)  NOT NULL COMMENT 'Queue team (WorkforceOrganizationRole) the attempt waited in',
    OUTCOME         VARCHAR       NOT NULL COMMENT 'Atendida, Desligou (hung up, called again), Desistiu (hung up, did not call again), Encerrada (fim do horário) or Pedido de chamada de retorno',
    ARRIVAL_TS      TIMESTAMP_NTZ NOT NULL COMMENT 'When the call reached the queue (an answered call''s is its answer less the wait, to the second), or the chat asked for a callback',
    INTERVAL_START  TIMESTAMP_NTZ NOT NULL COMMENT 'Half-hour the call arrived in (from the arrival minute SID records for an answered call)',
    ANSWER_TS       TIMESTAMP_NTZ COMMENT 'When an agent answered',
    END_TS          TIMESTAMP_NTZ COMMENT 'End of the conversation, or of the wait',
    WAIT_SECONDS    NUMBER(9,0)   COMMENT 'Seconds waiting before the answer or the hang-up',
    HANDLE_SECONDS  NUMBER(9,0)   COMMENT 'Seconds from the answer to the end of an answered call',
    IS_OFFERED      BOOLEAN       NOT NULL COMMENT 'TRUE for the helpline attempts the queue counts as offered (all attempts but a chat''s callback request)',
    CONSTRAINT PK_FCT_CALL_ATTEMPT PRIMARY KEY (ATTEMPT_ID) RELY
) COMMENT = 'Helpline call attempts (hang-ups, answers, closing messages, callback requests) and chats'' callback requests, parsed from SID items'
AS
WITH q AS (
    SELECT WORKFORCE_ORGANIZATION_ROLE_ID AS QUEUE_ID, NAME FROM SID_ANALYTICS.ENGAGED_PARTY.WORKFORCE_ORGANIZATION_ROLE WHERE ID LIKE 'FILA-%'
), a AS (
    SELECT it.COMMUNICATION_INTERACTION_ITEM_ID AS ATTEMPT_ID, it.COMPOSITE_INTERACTION_ID AS CONTACT_ID, it.DESCRIPTION AS D,
           IFF(it.TYPE = 'Pedido de chamada de retorno', 0, TRY_TO_NUMBER(RIGHT(it.TYPE, 1))) AS K,
           TO_TIMESTAMP_NTZ(SPLIT_PART(it.PERIOD, '/', 1)) AS T0, TRY_TO_TIMESTAMP_NTZ(SPLIT_PART(it.PERIOD, '/', 2)) AS T1,
           TRY_TO_NUMBER(REGEXP_SUBSTR(it.DESCRIPTION, 'após ([0-9]+) s em espera', 1, 1, 'e', 1)) AS WAIT_S,
           TRY_TO_TIME(REGEXP_SUBSTR(it.DESCRIPTION, '\\(chamada às ([0-9]{2}:[0-9]{2})\\)', 1, 1, 'e', 1)) AS ARRIVED_HM,
           REGEXP_SUBSTR(it.DESCRIPTION, ' - fila (.+)$', 1, 1, 'e', 1) AS QUEUE_NAME
    FROM SID_ANALYTICS.COMMON.COMMUNICATION_INTERACTION_ITEM it
    WHERE it.TYPE LIKE 'Tentativa de chamada _' OR it.TYPE = 'Pedido de chamada de retorno'
), b AS (
    SELECT a.*,
           CASE WHEN a.D LIKE 'Atendida após%' THEN 'Atendida'
                WHEN a.D LIKE '%e não voltou a ligar%' THEN 'Desistiu'
                WHEN a.D LIKE 'O cliente desligou%' THEN 'Desligou'
                WHEN a.D LIKE 'Mensagem de fim do horário%' THEN 'Encerrada (fim do horário)'
                WHEN a.D LIKE 'Pedido de chamada de retorno%' THEN 'Pedido de chamada de retorno' END AS OUTCOME,
           -- an answered attempt's period starts at the answer; it arrived the wait before, at the minute its text names
           DATEADD(second, -a.WAIT_S, a.T0) AS BACK,
           TIMESTAMP_NTZ_FROM_PARTS(DATEADD(second, -a.WAIT_S, a.T0)::DATE, a.ARRIVED_HM) AS AT_MINUTE
    FROM a
)
SELECT b.ATTEMPT_ID, b.CONTACT_ID, b.K, q.QUEUE_ID, b.OUTCOME,
       IFF(b.OUTCOME = 'Atendida', b.BACK, b.T0),
       TIME_SLICE(IFF(b.OUTCOME = 'Atendida',
                      CASE WHEN b.AT_MINUTE > DATEADD(minute, 1, b.BACK) THEN DATEADD(day, -1, b.AT_MINUTE)
                           WHEN b.AT_MINUTE < DATEADD(minute, -2, b.BACK) THEN DATEADD(day, 1, b.AT_MINUTE)
                           ELSE b.AT_MINUTE END,
                      b.T0), 30, 'MINUTE'),
       IFF(b.OUTCOME = 'Atendida', b.T0, NULL), b.T1, b.WAIT_S,
       IFF(b.OUTCOME = 'Atendida', DATEDIFF(second, b.T0, b.T1), NULL), b.K >= 1
FROM b
JOIN q ON q.NAME = b.QUEUE_NAME;

-- -----------------------------------------------------------------------------
-- DIM_CARE_QUEUE: one row per contact-centre queue, with its team's employer and hours.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DIM_CARE_QUEUE (
    QUEUE_ID             NUMBER(38,0) NOT NULL COMMENT 'SID WorkforceOrganizationRole ID of the queue''s team',
    QUEUE_CODE           VARCHAR      NOT NULL COMMENT 'Queue code, e.g. TECNICO, FATURACAO, DIGITAL, OUTBOUND (the team''s ID is FILA-<code>)',
    QUEUE_NAME           VARCHAR      NOT NULL COMMENT 'Queue name, e.g. Apoio técnico (avarias 24 horas), Chat e e-mail, Televendas',
    EMPLOYER             VARCHAR      NOT NULL COMMENT 'Who staffs the queue: SnowTelco (its own team in Lisboa) or Atalaia Contact (the outsourcer, in Porto and Covilhã)',
    OPENING_HOURS        VARCHAR      COMMENT 'Opening hours, e.g. Todos os dias, 08:00-24:00 or Dias úteis, 09:00-18:00',
    IS_WORKING_DAYS_ONLY BOOLEAN      NOT NULL COMMENT 'TRUE when the queue opens on working days only',
    IS_VOICE_QUEUE       BOOLEAN      NOT NULL COMMENT 'TRUE for the helpline queues that take calls',
    CONSTRAINT PK_DIM_CARE_QUEUE PRIMARY KEY (QUEUE_ID) RELY
) COMMENT = 'Contact-centre queues: the five helpline queues, chat and e-mail, written complaints, the billing back office and telemarketing'
AS
WITH emp AS (
    SELECT ORGANIZATION_ID,
           COALESCE(MAX(IFF(NAME_TYPE = 'Nome comercial', TRADING_NAME, NULL)),
                    REGEXP_REPLACE(MAX(IFF(NAME_TYPE = 'Denominação social', TRADING_NAME, NULL)), ' - .*$', '')) AS EMPLOYER
    FROM SID_CORE.ENGAGED_PARTY.ORGANIZATION_NAME
    GROUP BY 1
)
SELECT w.WORKFORCE_ORGANIZATION_ROLE_ID, SUBSTR(w.ID, 6), w.NAME, e.EMPLOYER, SPLIT_PART(w.DESCRIPTION, ' | ', 1),
       SPLIT_PART(w.DESCRIPTION, ' | ', 1) LIKE 'Dias úteis%',
       w.WORKFORCE_ORGANIZATION_ROLE_ID IN (SELECT QUEUE_ID FROM SID_ANALYTICS.SEMANTIC.FCT_CALL_ATTEMPT WHERE ATTEMPT_NUMBER >= 1)
FROM SID_ANALYTICS.ENGAGED_PARTY.WORKFORCE_ORGANIZATION_ROLE w
JOIN emp e ON e.ORGANIZATION_ID = w.ORGANIZATION_ID
WHERE w.ID LIKE 'FILA-%';

-- -----------------------------------------------------------------------------
-- DIM_CARE_AGENT: one row per contact-centre agent or supervisor (CustomerServiceRepresentative),
-- by staff number. Names are left out, as for customers.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT (
    AGENT_ID      NUMBER(38,0) NOT NULL COMMENT 'SID CustomerServiceRepresentative (party role) ID',
    STAFF_NUMBER  VARCHAR      NOT NULL COMMENT 'Staff number: SNW-nnnnn for SnowTelco, ATC-nnnnn for Atalaia Contact',
    ROLE          VARCHAR      NOT NULL COMMENT 'Assistente (agent) or Supervisor',
    EMPLOYER      VARCHAR      NOT NULL COMMENT 'SnowTelco or Atalaia Contact (the outsourcer)',
    SITE          VARCHAR      COMMENT 'Contact centre the person works at, e.g. Atalaia Contact - Centro do Porto',
    CITY          VARCHAR      COMMENT 'Lisboa, Porto or Covilhã',
    QUEUE_ID      NUMBER(38,0) COMMENT 'Queue team the person works in',
    QUEUE_NAME    VARCHAR      COMMENT 'Name of that queue',
    CONTRACT      VARCHAR      NOT NULL COMMENT 'Sem termo (permanent) or A termo (fixed-term, the peak months)',
    IS_PART_TIME  BOOLEAN      NOT NULL COMMENT 'TRUE for part-time contracts (25 h a week)',
    WEEKLY_HOURS  NUMBER(3,0)  COMMENT 'Contract hours a week: 40 or 25',
    HIRE_DATE     DATE         NOT NULL COMMENT 'First day of employment',
    LEAVE_DATE    DATE         COMMENT 'Day the person left (no longer employed from that day); NULL while employed',
    STATUS        VARCHAR      COMMENT 'Ativo or Cessado at the end of the data',
    CONSTRAINT PK_DIM_CARE_AGENT PRIMARY KEY (AGENT_ID) RELY
) COMMENT = 'Contact-centre agents and supervisors of SnowTelco and the outsourcer Atalaia Contact, with queue, site, contract and dates'
AS
WITH emp AS (
    SELECT ORGANIZATION_ID,
           COALESCE(MAX(IFF(NAME_TYPE = 'Nome comercial', TRADING_NAME, NULL)),
                    REGEXP_REPLACE(MAX(IFF(NAME_TYPE = 'Denominação social', TRADING_NAME, NULL)), ' - .*$', '')) AS EMPLOYER
    FROM SID_CORE.ENGAGED_PARTY.ORGANIZATION_NAME
    GROUP BY 1
)
SELECT r.CUSTOMER_SERVICE_REPRESENTATIVE_ID, r.ID, IFF(sp.ID = 'SUPERV-CC', 'Supervisor', 'Assistente'), e.EMPLOYER,
       SPLIT_PART(r.DESCRIPTION, ' | ', 1), REGEXP_SUBSTR(SPLIT_PART(r.DESCRIPTION, ' | ', 1), '[^ ]+$'),
       qu.QUEUE_ID, qu.NAME,
       IFF(r.DESCRIPTION LIKE '%| contrato sem termo %', 'Sem termo', 'A termo'), r.DESCRIPTION LIKE '%a tempo parcial%',
       TRY_TO_NUMBER(REGEXP_SUBSTR(r.DESCRIPTION, '\\(([0-9]+) h\\)$', 1, 1, 'e', 1)),
       r.VALID_FOR_START_DATE_TIME::DATE, r.VALID_FOR_END_DATE_TIME::DATE, r.STATUS
FROM SID_ANALYTICS.CUSTOMER.CUSTOMER_SERVICE_REPRESENTATIVE r
JOIN SID_CORE.COMMON.ROOT_ENTITY sp ON sp.ROOT_ENTITY_ID = r.PARTY_ROLE_SPECIFICATION_ID
JOIN emp e ON e.ORGANIZATION_ID = r.ORGANIZATION_ID
LEFT JOIN (SELECT WORKFORCE_ORGANIZATION_ROLE_ID AS QUEUE_ID, NAME FROM SID_ANALYTICS.ENGAGED_PARTY.WORKFORCE_ORGANIZATION_ROLE WHERE ID LIKE 'FILA-%') qu
  ON qu.NAME = SUBSTR(r.NAME, POSITION(' - ' IN r.NAME) + 3)
WHERE sp.ID IN ('ASSIST-CC', 'SUPERV-CC');

-- -----------------------------------------------------------------------------
-- FCT_CARE_CONTACT: one row per customer contact (INT-...), in every channel, with what the
-- contact centre did with it.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT (
    CONTACT_ID                NUMBER(38,0)  NOT NULL COMMENT 'SID CommunicationInteraction ID of the contact',
    CONTACT_NUMBER            VARCHAR       NOT NULL COMMENT 'Contact number, e.g. INT-20260128-4478129915',
    CUSTOMER_ID               NUMBER(38,0)  COMMENT 'Customer who made the contact',
    CHANNEL                   VARCHAR       NOT NULL COMMENT 'Linha de apoio (helpline), Chat, E-mail, Loja (shop), App Snow, Livro de Reclamações or ANACOM',
    REASON                    VARCHAR       COMMENT 'Contact reason, e.g. Dúvida sobre fatura, Avaria técnica, Falha de serviço (intempérie)',
    START_TS                  TIMESTAMP_NTZ NOT NULL COMMENT 'Start of the contact (a call''s arrival), Lisbon time',
    END_TS                    TIMESTAMP_NTZ COMMENT 'End of the handling; NULL for an e-mail not yet answered',
    CONTACT_DAY               DATE          NOT NULL COMMENT 'Day the contact started',
    CONTACT_MONTH             DATE          COMMENT 'Month the contact started; NULL outside the reporting calendar',
    START_HOUR                NUMBER(2,0)   NOT NULL COMMENT 'Hour of the day the contact started (0 to 23)',
    QUEUE_ID                  NUMBER(38,0)  COMMENT 'Queue that took the contact: a call''s queue, the queue a chat''s callback was asked for, or the handling agent''s',
    AGENT_ID                  NUMBER(38,0)  COMMENT 'Agent who handled it (answered the call, took over the chat, replied to the e-mail)',
    OUTCOME                   VARCHAR       NOT NULL COMMENT 'Atendida, Atendimento automático (IVR), Chamada de retorno pedida, Desistiu, Encerrada (fim do horário); for chats Resolvido pelo assistente virtual, Transferido para um assistente or Pedido de contacto (fora do horário dos assistentes); Respondido or Por responder for e-mails; Atendido na loja, Tratado na App Snow or Reclamação registada',
    IS_CONTACT_CENTRE_CHANNEL BOOLEAN       NOT NULL COMMENT 'TRUE for the channels the contact centre works: the helpline, chat and e-mail',
    IS_HANDLED_BY_AGENT       BOOLEAN       NOT NULL COMMENT 'TRUE when an agent handled the contact',
    CALL_ATTEMPTS             NUMBER(1,0)   COMMENT 'Helpline call attempts: 1, or 2-3 when the caller hung up and called again',
    ANSWER_WAIT_SECONDS       NUMBER(9,0)   COMMENT 'Seconds the answered call waited in the queue',
    IS_ANSWERED_WITHIN_60S    BOOLEAN       COMMENT 'TRUE when the call was answered within 60 seconds (DL 134/2009)',
    CALL_HANDLE_SECONDS       NUMBER(9,0)   COMMENT 'Seconds from the answer to the end of the call',
    CALLBACK_REQUESTED_TS     TIMESTAMP_NTZ COMMENT 'When the customer asked for a callback: on the helpline when the wait would pass 60 s, or in a chat outside the assistants'' hours',
    CALLBACK_TS               TIMESTAMP_NTZ COMMENT 'Start of the callback call',
    CALLBACK_END_TS           TIMESTAMP_NTZ COMMENT 'End of the callback call',
    CALLBACK_STAFF_NUMBER     VARCHAR       COMMENT 'Staff number of the agent who made the callback',
    CALLBACK_WORKING_DAYS     NUMBER(3,0)   COMMENT 'Working days after the request day, up to the callback day (the law allows 2)',
    HAS_TICKET                BOOLEAN       NOT NULL COMMENT 'TRUE when the contact opened a trouble ticket',
    TICKET_NUMBER             VARCHAR       COMMENT 'Trouble ticket opened from the contact, e.g. TT-20250129-640030',
    BILL_INQUIRY_TYPE         VARCHAR       COMMENT 'Bill query or contestation the contact led to: Pedido de informação sobre fatura, Contestação de fatura or Contestação de fatura por escrito',
    HAS_WRITTEN_CONTESTATION  BOOLEAN       NOT NULL COMMENT 'TRUE when the bill was contested in writing (from the start, or later in the complaints book)',
    IS_RESOLVED_FIRST_CONTACT BOOLEAN       COMMENT 'For contacts an agent handled: TRUE when no ticket and no written contestation followed; NULL when no agent handled it',
    CONSTRAINT PK_FCT_CARE_CONTACT PRIMARY KEY (CONTACT_ID) RELY
) COMMENT = 'Customer contacts in every channel (helpline, chat, e-mail, shops, App Snow, complaints book, ANACOM): queue, attempts, wait, agent, outcome, callback and first-contact resolution'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), c AS (
    SELECT ci.COMMUNICATION_INTERACTION_ID AS CONTACT_ID, ci.ID AS CONTACT_NUMBER, ci.DESCRIPTION AS REASON,
           TO_TIMESTAMP_NTZ(SPLIT_PART(ci.PERIOD, '/', 1)) AS START_TS, TRY_TO_TIMESTAMP_NTZ(SPLIT_PART(ci.PERIOD, '/', 2)) AS END_TS
    FROM SID_ANALYTICS.COMMON.COMMUNICATION_INTERACTION ci
    WHERE ci.ID LIKE 'INT-%'
), ch AS (
    SELECT m.INTERACTION_ID AS CONTACT_ID, ANY_VALUE(m.NAME) AS CHANNEL
    FROM SID_CORE.COMMON.COMMUNICATION_INTERACTION_MEANS m JOIN c ON c.CONTACT_ID = m.INTERACTION_ID
    GROUP BY 1
), who AS (
    SELECT p.COMMUNICATION_INTERACTION_ID AS CONTACT_ID, MAX(cu.CUSTOMER_ID) AS CUSTOMER_ID, MAX(ag.AGENT_ID) AS AGENT_ID
    FROM SID_CORE.COMMON.PARTY_ROLE_INVOLVED_IN_COMMUNICATION_INTERACTION p
    JOIN c ON c.CONTACT_ID = p.COMMUNICATION_INTERACTION_ID
    LEFT JOIN SID_CORE.CUSTOMER.CUSTOMER cu ON cu.CUSTOMER_ID = p.PARTY_ROLE_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT ag ON ag.AGENT_ID = p.PARTY_ROLE_ID
    GROUP BY 1
), att AS (
    SELECT CONTACT_ID,
           COUNT_IF(ATTEMPT_NUMBER >= 1) AS ATTEMPTS,
           MIN_BY(QUEUE_ID, ATTEMPT_NUMBER) AS QUEUE_ID,
           MAX_BY(OUTCOME, ATTEMPT_NUMBER) AS LAST_OUTCOME,
           MAX(IFF(OUTCOME = 'Atendida', WAIT_SECONDS, NULL)) AS ANSWER_WAIT,
           MAX(IFF(OUTCOME = 'Atendida', HANDLE_SECONDS, NULL)) AS HANDLE_S,
           MAX(IFF(OUTCOME = 'Pedido de chamada de retorno', ARRIVAL_TS, NULL)) AS CALLBACK_ASKED
    FROM SID_ANALYTICS.SEMANTIC.FCT_CALL_ATTEMPT
    GROUP BY 1
), it AS (
    SELECT i.COMPOSITE_INTERACTION_ID AS CONTACT_ID,
           BOOLOR_AGG(i.TYPE = 'Atendimento automático (IVR)') AS IVR,
           MAX(IFF(i.TYPE = 'Resultado do chat', SPLIT_PART(i.DESCRIPTION, ' | ', 1), NULL)) AS CHAT_OUTCOME
    FROM SID_ANALYTICS.COMMON.COMMUNICATION_INTERACTION_ITEM i
    WHERE i.TYPE IN ('Atendimento automático (IVR)', 'Resultado do chat')
    GROUP BY 1
), cb AS (
    -- callbacks name their contact's number in the text: 'Chamada de retorno pedida ... (INT-<n>): <reason>'
    SELECT REGEXP_SUBSTR(r.DESCRIPTION, '\\(INT-([0-9]+)\\)', 1, 1, 'e', 1) AS CONTACT_N,
           TO_TIMESTAMP_NTZ(SPLIT_PART(r.PERIOD, '/', 1)) AS T0, TO_TIMESTAMP_NTZ(SPLIT_PART(r.PERIOD, '/', 2)) AS T1, ag.STAFF_NUMBER
    FROM SID_ANALYTICS.COMMON.COMMUNICATION_INTERACTION r
    LEFT JOIN SID_CORE.COMMON.PARTY_ROLE_INVOLVED_IN_COMMUNICATION_INTERACTION p ON p.COMMUNICATION_INTERACTION_ID = r.COMMUNICATION_INTERACTION_ID
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT ag ON ag.AGENT_ID = p.PARTY_ROLE_ID
    WHERE r.ID LIKE 'RET-%'
), tk AS (
    SELECT ID AS TICKET_NUMBER FROM SID_ANALYTICS.COMMON.TROUBLE_TICKET WHERE ID LIKE 'TT-%'
), inq AS (
    SELECT ri.COMMUNICATION_INTERACTION_ID AS CONTACT_ID,
           MAX(t.NAME) AS INQUIRY_TYPE, BOOLOR_AGG(t.NAME = 'Contestação de fatura por escrito') AS WRITTEN
    FROM SID_CORE.COMMON.COMMUNICATION_INTERATION_RESULTS_IN ri
    JOIN SID_CORE.CUSTOMER.CUSTOMER_BILLING_INQUIRY q ON q.CUSTOMER_BILLING_DISPUTE_ID = ri.ROOT_ENTITY_ID
    JOIN SID_CORE.COMMON.BUSINESS_INTERACTION b ON b.BUSINESS_INTERACTION_ID = q.CUSTOMER_BILLING_INQUIRY_ID
    JOIN SID_ANALYTICS.COMMON.BUSINESS_INTERACTION_TYPE t ON t.BUSINESS_INTERACTION_TYPE_ID = b.BUSINESS_INTERACTION_TYPE_ID
    GROUP BY 1
), x AS (
    SELECT c.*, ch.CHANNEL, w.CUSTOMER_ID, w.AGENT_ID, a.ATTEMPTS, a.LAST_OUTCOME, a.ANSWER_WAIT, a.HANDLE_S, a.CALLBACK_ASKED,
           COALESCE(a.QUEUE_ID, ag.QUEUE_ID) AS QUEUE_ID, it.IVR, it.CHAT_OUTCOME,
           cb.T0 AS CB_T0, cb.T1 AS CB_T1, cb.STAFF_NUMBER AS CB_STAFF, tk.TICKET_NUMBER, inq.INQUIRY_TYPE, COALESCE(inq.WRITTEN, FALSE) AS WRITTEN
    FROM c
    JOIN ch ON ch.CONTACT_ID = c.CONTACT_ID
    LEFT JOIN who w ON w.CONTACT_ID = c.CONTACT_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT ag ON ag.AGENT_ID = w.AGENT_ID
    LEFT JOIN att a ON a.CONTACT_ID = c.CONTACT_ID
    LEFT JOIN it ON it.CONTACT_ID = c.CONTACT_ID
    LEFT JOIN cb ON cb.CONTACT_N = SPLIT_PART(c.CONTACT_NUMBER, '-', 3)
    LEFT JOIN tk ON tk.TICKET_NUMBER = 'TT-' || SUBSTR(c.CONTACT_NUMBER, 5)
    LEFT JOIN inq ON inq.CONTACT_ID = c.CONTACT_ID
), wd AS (
    SELECT x.CONTACT_ID, COUNT_IF(d.IS_WORKING_DAY) AS N
    FROM x JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_DAY d ON d.DAY > x.CALLBACK_ASKED::DATE AND d.DAY <= x.CB_T0::DATE
    WHERE x.CB_T0 IS NOT NULL
    GROUP BY 1
)
SELECT x.CONTACT_ID, x.CONTACT_NUMBER, x.CUSTOMER_ID, x.CHANNEL, x.REASON, x.START_TS, x.END_TS, x.START_TS::DATE,
       IFF(DATE_TRUNC(month, x.START_TS) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, x.START_TS)::DATE, NULL),
       HOUR(x.START_TS), x.QUEUE_ID, x.AGENT_ID,
       CASE x.CHANNEL
            WHEN 'Linha de apoio' THEN IFF(x.IVR, 'Atendimento automático (IVR)',
                                           DECODE(x.LAST_OUTCOME, 'Pedido de chamada de retorno', 'Chamada de retorno pedida', x.LAST_OUTCOME))
            WHEN 'Chat' THEN x.CHAT_OUTCOME
            WHEN 'E-mail' THEN IFF(x.END_TS IS NULL, 'Por responder', 'Respondido')
            WHEN 'Loja' THEN 'Atendido na loja'
            WHEN 'App Snow' THEN 'Tratado na App Snow'
            ELSE 'Reclamação registada' END,
       x.CHANNEL IN ('Linha de apoio', 'Chat', 'E-mail'), x.AGENT_ID IS NOT NULL,
       IFF(x.CHANNEL = 'Linha de apoio' AND NOT COALESCE(x.IVR, FALSE), x.ATTEMPTS, NULL),
       x.ANSWER_WAIT, IFF(x.ANSWER_WAIT IS NULL, NULL, x.ANSWER_WAIT <= lim.WAIT_S), x.HANDLE_S,
       x.CALLBACK_ASKED, x.CB_T0, x.CB_T1, x.CB_STAFF, IFF(x.CB_T0 IS NULL, NULL, COALESCE(wd.N, 0)),
       x.TICKET_NUMBER IS NOT NULL, x.TICKET_NUMBER, x.INQUIRY_TYPE, x.WRITTEN,
       IFF(x.AGENT_ID IS NULL, NULL, x.TICKET_NUMBER IS NULL AND NOT x.WRITTEN)
FROM x
CROSS JOIN cal
-- The 60 s limit is the policy value of rule CC-ESPERA-60S (DL 134/2009), keyed by its reference rule.
CROSS JOIN (SELECT ANY_VALUE(re.NAME)::NUMBER AS WAIT_S
            FROM SID_CORE.COMMON.POLICY p JOIN SID_CORE.COMMON.ROOT_ENTITY re ON re.ROOT_ENTITY_ID = p.POLICY_ID
            WHERE p.KEY_WORDS = 'CARE_MAX_WAIT_S' AND re.ID LIKE 'VAL-%') lim
LEFT JOIN wd ON wd.CONTACT_ID = x.CONTACT_ID
ORDER BY x.START_TS;

-- -----------------------------------------------------------------------------
-- FCT_CALLBACK: one row per callback (RET-...): the call back to a customer who asked for one
-- on the helpline (the wait would pass 60 s) or in a chat (outside the assistants' hours),
-- on the day it was made.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CALLBACK (
    CALLBACK_ID       NUMBER(38,0)  NOT NULL COMMENT 'SID CommunicationInteraction ID of the callback',
    CALLBACK_NUMBER   VARCHAR       NOT NULL COMMENT 'Callback ID, e.g. RET-20260130-4478129915',
    CONTACT_ID        NUMBER(38,0)  NOT NULL COMMENT 'Contact in which the customer asked for it',
    CUSTOMER_ID       NUMBER(38,0)  COMMENT 'Customer called back',
    AGENT_ID          NUMBER(38,0)  NOT NULL COMMENT 'Agent who made the callback',
    QUEUE_ID          NUMBER(38,0)  NOT NULL COMMENT 'Queue the callback was asked for',
    REQUEST_CHANNEL   VARCHAR       NOT NULL COMMENT 'Where the customer asked: Linha de apoio or Chat',
    REQUESTED_TS      TIMESTAMP_NTZ NOT NULL COMMENT 'When the customer asked for the callback',
    START_TS          TIMESTAMP_NTZ NOT NULL COMMENT 'Start of the callback call, Lisbon time',
    END_TS            TIMESTAMP_NTZ NOT NULL COMMENT 'End of the callback call',
    CALLBACK_DAY      DATE          NOT NULL COMMENT 'Day the callback was made',
    DURATION_SECONDS  NUMBER(9,0)   NOT NULL COMMENT 'Seconds the callback call lasted',
    HOURS_TO_CALLBACK NUMBER(9,2)   NOT NULL COMMENT 'Hours from the request to the callback',
    WORKING_DAYS      NUMBER(3,0)   NOT NULL COMMENT 'Working days after the request day up to the callback day',
    IS_ON_TIME        BOOLEAN       NOT NULL COMMENT 'TRUE when made within 2 working days of the request (DL 134/2009)',
    CONSTRAINT PK_FCT_CALLBACK PRIMARY KEY (CALLBACK_ID) RELY
) COMMENT = 'Callbacks to customers who asked for one on the helpline or in a chat, on the day they were made, with the agent and the working days taken'
AS
SELECT r.COMMUNICATION_INTERACTION_ID, r.ID, c.CONTACT_ID, c.CUSTOMER_ID, ag.AGENT_ID, c.QUEUE_ID, c.CHANNEL, c.CALLBACK_REQUESTED_TS,
       c.CALLBACK_TS, c.CALLBACK_END_TS, c.CALLBACK_TS::DATE, DATEDIFF(second, c.CALLBACK_TS, c.CALLBACK_END_TS),
       ROUND(DATEDIFF(second, c.CALLBACK_REQUESTED_TS, c.CALLBACK_TS) / 3600, 2), c.CALLBACK_WORKING_DAYS, c.CALLBACK_WORKING_DAYS <= 2
FROM SID_ANALYTICS.COMMON.COMMUNICATION_INTERACTION r
JOIN SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT c ON SPLIT_PART(c.CONTACT_NUMBER, '-', 3) = REGEXP_SUBSTR(r.DESCRIPTION, '\\(INT-([0-9]+)\\)', 1, 1, 'e', 1)
 AND c.CALLBACK_TS IS NOT NULL
JOIN SID_CORE.COMMON.PARTY_ROLE_INVOLVED_IN_COMMUNICATION_INTERACTION p ON p.COMMUNICATION_INTERACTION_ID = r.COMMUNICATION_INTERACTION_ID
JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT ag ON ag.AGENT_ID = p.PARTY_ROLE_ID
WHERE r.ID LIKE 'RET-%'
ORDER BY c.CALLBACK_TS;

-- -----------------------------------------------------------------------------
-- FCT_QUEUE_INTERVAL: one row per helpline queue and half-hour: the calls that arrived in it
-- (each attempt counts, so a redial is offered again), the callbacks that started in it, and
-- the agents on shift (KPI-CC-AGENTES). The handled time of a call counts in the half-hour
-- it arrived in, as the queue KPIs count it.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_QUEUE_INTERVAL (
    QUEUE_ID               NUMBER(38,0)  NOT NULL COMMENT 'Helpline queue',
    INTERVAL_START         TIMESTAMP_NTZ NOT NULL COMMENT 'Start of the half-hour, Lisbon time',
    INTERVAL_DAY           DATE          NOT NULL COMMENT 'Day of the half-hour',
    INTERVAL_MONTH         DATE          COMMENT 'Month of the half-hour; NULL outside the reporting calendar',
    HALF_HOUR              VARCHAR       NOT NULL COMMENT 'Time of day the half-hour starts, e.g. 09:30',
    CALLS_OFFERED          NUMBER(9,0)   NOT NULL COMMENT 'Call attempts that reached the queue (answered, hung up, closed by the end-of-hours message or turned into a callback request); a redial counts again',
    CALLS_ANSWERED         NUMBER(9,0)   NOT NULL COMMENT 'Calls an agent answered',
    ANSWERED_WITHIN_60S    NUMBER(9,0)   NOT NULL COMMENT 'Calls answered within 60 seconds',
    CALLS_ABANDONED        NUMBER(9,0)   NOT NULL COMMENT 'Attempts where the caller hung up while waiting (whether or not they called again) or the end-of-hours message closed the call',
    CALLBACK_REQUESTS      NUMBER(9,0)   NOT NULL COMMENT 'Calls the queue turned into a callback request because the wait would pass 60 s',
    WAIT_SECONDS           NUMBER(12,0)  NOT NULL COMMENT 'Seconds the answered calls waited',
    HANDLE_SECONDS         NUMBER(12,0)  NOT NULL COMMENT 'Seconds of conversation: answered calls (in the half-hour they arrived in) and callbacks (in the half-hour they started in)',
    CALLBACKS_MADE         NUMBER(9,0)   NOT NULL COMMENT 'Callbacks the queue''s agents started in the half-hour',
    AGENTS_ON_SHIFT        NUMBER(5,0)   NOT NULL COMMENT 'Agents on shift and not on their meal break at the start of the half-hour (KPI-CC-AGENTES)',
    CONSTRAINT PK_FCT_QUEUE_INTERVAL PRIMARY KEY (QUEUE_ID, INTERVAL_START) RELY
) COMMENT = 'Helpline queues per half-hour: calls offered, answered, answered within 60 s and abandoned, waits, handled time, callbacks and agents on shift'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), kpi AS (
    SELECT m.ROOT_ENTITY_ID AS QUEUE_ID, TRY_TO_TIMESTAMP_NTZ(g.MEASURE_DATE_TIME, 'YYYY-MM-DD"T"HH24:MI:SS') AS T, m.VALUE::FLOAT AS AGENTS
    FROM SID_CORE.COMMON.METRIC_MEASURE m
    JOIN SID_CORE.COMMON.METRIC_MEASURE_GROUP g ON g.METRIC_MEASURE_GROUP_ID = m.METRIC_MEASURE_GROUP_ID
     AND g.NAME LIKE 'KPI de meia hora das filas de atendimento - %'
    JOIN SID_ANALYTICS.COMMON.METRIC_DEF_MEASURE dm ON dm.METRIC_DEF_MEASURE_ID = m.METRIC_DEF_MEASURE_ID
    JOIN SID_ANALYTICS.COMMON.METRIC_DEFINITION k ON k.METRIC_DEFINITION_ID = dm.METRIC_DEFINITION_ID AND k.ID = 'KPI-CC-AGENTES'
), att AS (
    SELECT QUEUE_ID, INTERVAL_START AS T,
           COUNT_IF(IS_OFFERED) AS OFFERED, COUNT_IF(OUTCOME = 'Atendida') AS ANSWERED,
           COUNT_IF(OUTCOME = 'Atendida' AND WAIT_SECONDS <= lim.WAIT_S) AS IN60,
           COUNT_IF(OUTCOME IN ('Desligou', 'Desistiu', 'Encerrada (fim do horário)')) AS ABANDONED,
           COUNT_IF(OUTCOME = 'Pedido de chamada de retorno') AS REQUESTS,
           SUM(IFF(OUTCOME = 'Atendida', WAIT_SECONDS, 0)) AS WAIT_S, SUM(IFF(OUTCOME = 'Atendida', HANDLE_SECONDS, 0)) AS HANDLE_S
    FROM SID_ANALYTICS.SEMANTIC.FCT_CALL_ATTEMPT
    -- The 60 s limit: the policy value of rule CC-ESPERA-60S, as in FCT_CARE_CONTACT.
    CROSS JOIN (SELECT ANY_VALUE(re.NAME)::NUMBER AS WAIT_S
                FROM SID_CORE.COMMON.POLICY p JOIN SID_CORE.COMMON.ROOT_ENTITY re ON re.ROOT_ENTITY_ID = p.POLICY_ID
                WHERE p.KEY_WORDS = 'CARE_MAX_WAIT_S' AND re.ID LIKE 'VAL-%') lim
    WHERE ATTEMPT_NUMBER >= 1
    GROUP BY 1, 2
), cb AS (
    SELECT QUEUE_ID, TIME_SLICE(START_TS, 30, 'MINUTE') AS T, COUNT(*) AS N, SUM(DURATION_SECONDS) AS S
    FROM SID_ANALYTICS.SEMANTIC.FCT_CALLBACK
    GROUP BY 1, 2
), k AS (
    SELECT QUEUE_ID, T FROM kpi UNION SELECT QUEUE_ID, T FROM att UNION SELECT QUEUE_ID, T FROM cb
)
SELECT k.QUEUE_ID, k.T, k.T::DATE,
       IFF(DATE_TRUNC(month, k.T) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, k.T)::DATE, NULL), TO_VARCHAR(k.T, 'HH24:MI'),
       COALESCE(a.OFFERED, 0), COALESCE(a.ANSWERED, 0), COALESCE(a.IN60, 0), COALESCE(a.ABANDONED, 0), COALESCE(a.REQUESTS, 0),
       COALESCE(a.WAIT_S, 0), COALESCE(a.HANDLE_S, 0) + COALESCE(cb.S, 0), COALESCE(cb.N, 0), COALESCE(kpi.AGENTS, 0)
FROM k
CROSS JOIN cal
LEFT JOIN kpi ON kpi.QUEUE_ID = k.QUEUE_ID AND kpi.T = k.T
LEFT JOIN att a ON a.QUEUE_ID = k.QUEUE_ID AND a.T = k.T
LEFT JOIN cb ON cb.QUEUE_ID = k.QUEUE_ID AND cb.T = k.T
ORDER BY k.T, k.QUEUE_ID;

-- -----------------------------------------------------------------------------
-- FCT_CARE_ROSTER: one row per roster entry: a shift, a training day, a leave day or an
-- absence day of an agent or supervisor, on the schedule of the person's queue.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CARE_ROSTER (
    ENTRY_ID       NUMBER(38,0)  NOT NULL COMMENT 'SID CalendarEntry ID',
    ENTRY_NUMBER   VARCHAR       NOT NULL COMMENT 'Entry ID, e.g. TRN-ATC-00265-20260130 (TRN shift, FOR training, FER leave, AUS absence)',
    AGENT_ID       NUMBER(38,0)  NOT NULL COMMENT 'Agent or supervisor',
    QUEUE_ID       NUMBER(38,0)  NOT NULL COMMENT 'Queue whose schedule the entry is on',
    EMPLOYER       VARCHAR       NOT NULL COMMENT 'SnowTelco or Atalaia Contact',
    ROSTER_DAY     DATE          NOT NULL COMMENT 'Day of the entry (a night shift belongs to the day it starts)',
    ROSTER_MONTH   DATE          COMMENT 'Month of the entry; NULL outside the reporting calendar',
    ENTRY_KIND     VARCHAR       NOT NULL COMMENT 'Turno (shift), Formação (training), Férias (leave) or Ausência (absence: sickness or another reason)',
    START_TS       TIMESTAMP_NTZ NOT NULL COMMENT 'Start, Lisbon time (leave and absence run from 00:00 to 00:00)',
    END_TS         TIMESTAMP_NTZ NOT NULL COMMENT 'End, Lisbon time',
    BREAK_FROM     TIMESTAMP_NTZ COMMENT 'Start of the meal break (none on 5-hour shifts)',
    BREAK_TO       TIMESTAMP_NTZ COMMENT 'End of the meal break',
    IS_OVERTIME    BOOLEAN       NOT NULL COMMENT 'TRUE for a shift worked as overtime (trabalho suplementar)',
    SPAN_MINUTES   NUMBER(5,0)   NOT NULL COMMENT 'Minutes from start to end of a shift or training day, the meal break included; 0 for leave and absence',
    WORKED_MINUTES NUMBER(5,0)   NOT NULL COMMENT 'Minutes worked: the span less the meal break; 0 for leave and absence',
    CONSTRAINT PK_FCT_CARE_ROSTER PRIMARY KEY (ENTRY_ID) RELY
) COMMENT = 'Contact-centre rosters: shifts with their meal breaks and overtime, training days, leave and absences'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), e AS (
    SELECT ce.CALENDAR_ENTRY_ID, ce.ID, ce.SUMMARY, ce.DESCRIPTION, cp.PARTY_ROLE_ID AS AGENT_ID, ws.WORKFORCE_ORGANIZATION_ROLE_ID AS QUEUE_ID,
           ae.VALID_FOR_START_DATE_TIME::TIMESTAMP_NTZ AS T0, ae.VALID_FOR_END_DATE_TIME::TIMESTAMP_NTZ AS T1,
           DECODE(LEFT(ce.ID, 4), 'TRN-', 'Turno', 'FOR-', 'Formação', 'FER-', 'Férias', 'AUS-', 'Ausência') AS KIND,
           TRY_TO_TIME(REGEXP_SUBSTR(ce.DESCRIPTION, 'pausa ([0-9]{2}:[0-9]{2})-', 1, 1, 'e', 1)) AS B0,
           TRY_TO_TIME(REGEXP_SUBSTR(ce.DESCRIPTION, 'pausa [0-9]{2}:[0-9]{2}-([0-9]{2}:[0-9]{2})', 1, 1, 'e', 1)) AS B1
    FROM SID_CORE.COMMON.CALENDAR_ENTRY ce
    JOIN SID_CORE.COMMON.CALENDAR_ACTION_ENTRY ae ON ae.CALENDAR_ACTION_ENTRY_ID = ce.CALENDAR_ENTRY_ID
    JOIN SID_CORE.COMMON.CALENDAR_ENTRY_PARTICIPATION cp ON cp.CALENDAR_ENTRY_ID = ce.CALENDAR_ENTRY_ID
    JOIN SID_ANALYTICS.COMMON.WORK_SCHEDULE ws ON ws.WORK_SCHEDULE_ID = ce.CALENDAR_ID
    WHERE ws.ID LIKE 'ESCALA-%'
)
SELECT e.CALENDAR_ENTRY_ID, e.ID, e.AGENT_ID, e.QUEUE_ID, a.EMPLOYER, e.T0::DATE,
       IFF(DATE_TRUNC(month, e.T0) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, e.T0)::DATE, NULL),
       e.KIND, e.T0, e.T1,
       TIMESTAMP_NTZ_FROM_PARTS(e.T0::DATE, e.B0), TIMESTAMP_NTZ_FROM_PARTS(e.T0::DATE, e.B1),
       COALESCE(e.SUMMARY LIKE '%(trabalho suplementar)', FALSE),
       IFF(e.KIND IN ('Turno', 'Formação'), DATEDIFF(minute, e.T0, e.T1), 0),
       IFF(e.KIND IN ('Turno', 'Formação'), DATEDIFF(minute, e.T0, e.T1) - COALESCE(DATEDIFF(minute, e.B0, e.B1), 0), 0)
FROM e
CROSS JOIN cal
JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT a ON a.AGENT_ID = e.AGENT_ID;

-- -----------------------------------------------------------------------------
-- FCT_CARE_STAFF_DAY: one row per agent or supervisor and day of employment in the reporting
-- calendar, plus the day they left, for headcount, average headcount, hires and leavers.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CARE_STAFF_DAY (
    AGENT_ID       NUMBER(38,0) NOT NULL COMMENT 'Agent or supervisor',
    STAFF_DAY      DATE         NOT NULL COMMENT 'Day',
    ROLE           VARCHAR      NOT NULL COMMENT 'Assistente or Supervisor (as DIM_CARE_AGENT)',
    EMPLOYER       VARCHAR      NOT NULL COMMENT 'SnowTelco or Atalaia Contact',
    CONTRACT       VARCHAR      NOT NULL COMMENT 'Sem termo (permanent) or A termo (fixed-term)',
    IS_EMPLOYED    BOOLEAN      NOT NULL COMMENT 'TRUE when the person was employed that day (FALSE only on the day they left)',
    IS_HIRING_DAY  BOOLEAN      NOT NULL COMMENT 'TRUE on the first day of employment',
    IS_LEAVING_DAY BOOLEAN      NOT NULL COMMENT 'TRUE on the day the person left',
    CONSTRAINT PK_FCT_CARE_STAFF_DAY PRIMARY KEY (AGENT_ID, STAFF_DAY) RELY
) COMMENT = 'Employment days of the contact-centre staff, with the days they were hired and left'
AS
SELECT a.AGENT_ID, d.DAY, a.ROLE, a.EMPLOYER, a.CONTRACT,
       a.LEAVE_DATE IS NULL OR d.DAY < a.LEAVE_DATE, d.DAY = a.HIRE_DATE, COALESCE(d.DAY = a.LEAVE_DATE, FALSE)
FROM SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT a
JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_DAY d ON d.DAY >= a.HIRE_DATE AND (a.LEAVE_DATE IS NULL OR d.DAY <= a.LEAVE_DATE)
ORDER BY d.DAY, a.AGENT_ID;

-- -----------------------------------------------------------------------------
-- FCT_AGENT_MONTH: one row per agent or supervisor and month, the monthly performance SID
-- records for them (Performance with the indicators CC-*).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_AGENT_MONTH (
    PERFORMANCE_ID      NUMBER(38,0) NOT NULL COMMENT 'SID Performance ID',
    AGENT_ID            NUMBER(38,0) NOT NULL COMMENT 'Agent or supervisor',
    MONTH_START         DATE         NOT NULL COMMENT 'Month',
    SHIFTS              NUMBER(5,0)  COMMENT 'Shifts worked (CC-TURNOS; training days are not shifts)',
    SHIFT_HOURS         NUMBER(9,2)  COMMENT 'Hours on shift, meal breaks excluded (CC-HORAS)',
    CALLS_ANSWERED      NUMBER(7,0)  COMMENT 'Helpline calls answered (CC-CONTACTOS)',
    OTHER_CONTACTS      NUMBER(7,0)  COMMENT 'Other contacts handled: chats, e-mails, callbacks, written complaints, contestations, telemarketing calls (CC-TAREFAS)',
    AVG_HANDLE_SECONDS  NUMBER(9,1)  COMMENT 'Mean handling time of the calls answered, seconds (CC-TMO); NULL without calls',
    OCCUPANCY_PCT       NUMBER(7,2)  COMMENT 'Time handling contacts over time on shift, % (CC-OCUPACAO); NULL without shift hours',
    ABSENCE_DAYS        NUMBER(5,0)  COMMENT 'Days absent (CC-AUSENCIA)',
    OVERTIME_SHIFTS     NUMBER(5,0)  COMMENT 'Shifts worked as overtime (CC-EXTRA)',
    CONSTRAINT PK_FCT_AGENT_MONTH PRIMARY KEY (PERFORMANCE_ID) RELY
) COMMENT = 'Monthly performance of each agent and supervisor as SID records it: shifts, hours, contacts, handling time, occupancy, absence, overtime'
AS
SELECT p.PERFORMANCE_ID, p.PARTY_ROLE_ID, p.INTERVAL_TIME::DATE,
       MAX(IFF(s.ID = 'CC-TURNOS', TRY_TO_DOUBLE(pi.VALUE), NULL)), MAX(IFF(s.ID = 'CC-HORAS', TRY_TO_DOUBLE(pi.VALUE), NULL)),
       MAX(IFF(s.ID = 'CC-CONTACTOS', TRY_TO_DOUBLE(pi.VALUE), NULL)), MAX(IFF(s.ID = 'CC-TAREFAS', TRY_TO_DOUBLE(pi.VALUE), NULL)),
       MAX(IFF(s.ID = 'CC-TMO', TRY_TO_DOUBLE(pi.VALUE), NULL)), MAX(IFF(s.ID = 'CC-OCUPACAO', TRY_TO_DOUBLE(pi.VALUE), NULL)),
       MAX(IFF(s.ID = 'CC-AUSENCIA', TRY_TO_DOUBLE(pi.VALUE), NULL)), MAX(IFF(s.ID = 'CC-EXTRA', TRY_TO_DOUBLE(pi.VALUE), NULL))
FROM SID_ANALYTICS.COMMON.PERFORMANCE p
JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT a ON a.AGENT_ID = p.PARTY_ROLE_ID
JOIN SID_ANALYTICS.COMMON.PERFORMANCE_INDICATOR pi ON pi.PERFORMANCE_ID = p.PERFORMANCE_ID
JOIN SID_CORE.COMMON.PERFORMANCE_INDICATOR_SPEC_DEFINES sd ON sd.PERFORMANCE_INDICATOR_ID = pi.PERFORMANCE_INDICATOR_ID
JOIN SID_ANALYTICS.COMMON.PERFORMANCE_INDICATOR_SPECIFICATION s ON s.PERFORMANCE_INDICATOR_SPECIFICATION_ID = sd.PERFORMANCE_INDICATOR_SPECIFICATION_ID
WHERE s.ID LIKE 'CC-%'
GROUP BY 1, 2, 3;

-- -----------------------------------------------------------------------------
-- FCT_PAY_SLIP: one row per monthly pay slip of SnowTelco's own staff (the outsourcer pays
-- its own), with its components.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_PAY_SLIP (
    PAY_SLIP_ID       NUMBER(38,0)  NOT NULL COMMENT 'SID EmployeePay ID',
    PAY_SLIP_NUMBER   VARCHAR       NOT NULL COMMENT 'Pay slip ID, e.g. RV-SNW-00444-202411',
    AGENT_ID          NUMBER(38,0)  NOT NULL COMMENT 'Agent or supervisor',
    PAY_MONTH         DATE          NOT NULL COMMENT 'Month paid',
    GROSS_PAY_EUR     NUMBER(10,2)  NOT NULL COMMENT 'Gross pay, EUR',
    BASE_PAY_EUR      NUMBER(10,2)  COMMENT 'Base pay (Vencimento base), EUR; prorated in the months of hiring and leaving',
    NIGHT_PAY_EUR     NUMBER(10,2)  COMMENT 'Night-work premium (Trabalho noturno), EUR',
    MEAL_ALLOWANCE_EUR NUMBER(10,2) COMMENT 'Meal allowance (Subsídio de refeição), EUR',
    HOLIDAY_PAY_EUR   NUMBER(10,2)  COMMENT 'Holiday subsidy (Subsídio de férias, paid in June), EUR',
    CHRISTMAS_PAY_EUR NUMBER(10,2)  COMMENT 'Christmas subsidy (Subsídio de Natal, paid in November), EUR',
    IS_FULL_MONTH     BOOLEAN       NOT NULL COMMENT 'TRUE for a month after the hiring month and before the leaving month',
    HAS_SUBSIDY       BOOLEAN       NOT NULL COMMENT 'TRUE when the slip carries the holiday or Christmas subsidy',
    CONSTRAINT PK_FCT_PAY_SLIP PRIMARY KEY (PAY_SLIP_ID) RELY
) COMMENT = 'Monthly pay slips of SnowTelco''s contact-centre staff (14 payments a year): base pay, night premium, meal allowance and subsidies'
AS
WITH comp AS (
    SELECT EMPLOYEE_PAY_ID,
           SUM(IFF(NAME = 'Vencimento base', AMOUNT, 0)) AS BASE, SUM(IFF(NAME = 'Trabalho noturno', AMOUNT, 0)) AS NIGHT,
           SUM(IFF(NAME = 'Subsídio de refeição', AMOUNT, 0)) AS MEAL, SUM(IFF(NAME = 'Subsídio de férias', AMOUNT, 0)) AS HOLIDAY,
           SUM(IFF(NAME = 'Subsídio de Natal', AMOUNT, 0)) AS XMAS
    FROM SID_ANALYTICS.ENGAGED_PARTY.EMPLOYEE_PAY_COMPONENT
    GROUP BY 1
)
SELECT ep.EMPLOYEE_PAY_ID, ep.ID, a.AGENT_ID, ep.VALID_FOR_START_DATE_TIME::DATE, ep.AMOUNT,
       c.BASE, c.NIGHT, c.MEAL, c.HOLIDAY, c.XMAS,
       ep.VALID_FOR_START_DATE_TIME::DATE > DATE_TRUNC(month, a.HIRE_DATE)
         AND (a.LEAVE_DATE IS NULL OR ep.VALID_FOR_START_DATE_TIME::DATE < DATE_TRUNC(month, a.LEAVE_DATE)),
       COALESCE(c.HOLIDAY, 0) + COALESCE(c.XMAS, 0) > 0
FROM SID_ANALYTICS.ENGAGED_PARTY.EMPLOYEE_PAY ep
JOIN SID_CORE.ENGAGED_PARTY.PARTY_ROLE wr ON wr.PARTY_ROLE_ID = ep.WORKFORCE_EMPLOYEE_ROLE_ID
JOIN SID_CORE.ENGAGED_PARTY.PARTY_ROLE rr ON rr.PARTY_ID = wr.PARTY_ID
JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT a ON a.AGENT_ID = rr.PARTY_ROLE_ID
LEFT JOIN comp c ON c.EMPLOYEE_PAY_ID = ep.EMPLOYEE_PAY_ID;

-- -----------------------------------------------------------------------------
-- FCT_OUTSOURCER_INVOICE: one row per monthly invoice of the outsourcer Atalaia Contact
-- (PartySettlement), with the hours billed and its payment.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_OUTSOURCER_INVOICE (
    INVOICE_ID        NUMBER(38,0) NOT NULL COMMENT 'SID PartySettlement ID',
    INVOICE_NUMBER    VARCHAR      NOT NULL COMMENT 'Invoice number, e.g. ATC FT 2025/012 (the year of the invoice, the service month)',
    SERVICE_MONTH     DATE         NOT NULL COMMENT 'Month of the service billed',
    INVOICE_DATE      DATE         NOT NULL COMMENT 'Invoice date (early in the next month)',
    AGENT_HOURS       NUMBER(10,1) NOT NULL COMMENT 'Agent hours billed (Horas de atendimento)',
    SUPERVISOR_HOURS  NUMBER(10,1) NOT NULL COMMENT 'Supervisor hours billed (Horas de supervisão)',
    NET_EUR           NUMBER(12,2) NOT NULL COMMENT 'Amount before VAT, EUR',
    VAT_EUR           NUMBER(12,2) NOT NULL COMMENT 'VAT at 23%, EUR',
    TOTAL_EUR         NUMBER(12,2) NOT NULL COMMENT 'Amount with VAT, EUR',
    PAID_DATE         DATE         COMMENT 'Day SnowTelco paid it by transfer; NULL while unpaid',
    CONSTRAINT PK_FCT_OUTSOURCER_INVOICE PRIMARY KEY (INVOICE_ID) RELY
) COMMENT = 'Monthly invoices of the outsourcer Atalaia Contact: agent and supervisor hours by site, net, VAT and payment'
AS
WITH s AS (
    SELECT ps.PARTY_SETTLEMENT_ID, ps.SETTLEMENT_NUMBER, ps.SETTLEMENT_DATE::DATE AS INVOICE_DATE, -ps.AMOUNT AS TOTAL
    FROM SID_ANALYTICS.COMMON.PARTY_SETTLEMENT ps
    JOIN SID_ANALYTICS.COMMON.PARTY_SETTLEMENT_SPECIFICATION sp ON sp.PARTY_SETTLEMENT_SPECIFICATION_ID = ps.PARTY_SETTLEMENT_SPECIFICATION_ID
    WHERE sp.NAME = 'Fatura mensal de prestação de serviços de contact center'
), l AS (
    SELECT r.PARTY_SETTLEMENT_ID,
           MAX(TRY_TO_DATE(REGEXP_SUBSTR(r.DESCRIPTION, ' - ([0-9]{4}-[0-9]{2}) \\(', 1, 1, 'e', 1), 'YYYY-MM')) AS SERVICE_MONTH,
           SUM(IFF(r.DESCRIPTION LIKE 'Horas de atendimento%', TRY_TO_NUMBER(REGEXP_SUBSTR(r.DESCRIPTION, '\\(([0-9.]+) h x', 1, 1, 'e', 1), 12, 1), 0)) AS AGENT_H,
           SUM(IFF(r.DESCRIPTION LIKE 'Horas de supervisão%', TRY_TO_NUMBER(REGEXP_SUBSTR(r.DESCRIPTION, '\\(([0-9.]+) h x', 1, 1, 'e', 1), 12, 1), 0)) AS SUP_H,
           -SUM(IFF(r.DESCRIPTION LIKE 'Horas de %', r.QUANTITY, 0)) AS NET, -SUM(IFF(r.DESCRIPTION LIKE 'IVA %', r.QUANTITY, 0)) AS VAT
    FROM SID_ANALYTICS.ENGAGED_PARTY.APPLIED_PARTY_BILLING_RATE r
    JOIN s ON s.PARTY_SETTLEMENT_ID = r.PARTY_SETTLEMENT_ID
    GROUP BY 1
), p AS (
    SELECT sp.PARTY_SETTLEMENT_ID, MAX(pp.DATE)::DATE AS PAID
    FROM SID_CORE.COMMON.PARTY_SETTLEMENT_PAYMENT sp
    JOIN SID_ANALYTICS.ENGAGED_PARTY.PARTY_PAYMENT pp ON pp.PARTY_PAYMENT_ID = sp.PARTY_SETTLEMENT_PAYMENT_ID
    GROUP BY 1
)
SELECT s.PARTY_SETTLEMENT_ID, s.SETTLEMENT_NUMBER, l.SERVICE_MONTH, s.INVOICE_DATE, l.AGENT_H, l.SUP_H, l.NET, l.VAT, s.TOTAL, p.PAID
FROM s
JOIN l ON l.PARTY_SETTLEMENT_ID = s.PARTY_SETTLEMENT_ID
LEFT JOIN p ON p.PARTY_SETTLEMENT_ID = s.PARTY_SETTLEMENT_ID;

-- -----------------------------------------------------------------------------
-- FCT_TELEMARKETING_CALL: one row per telemarketing call of a marketing campaign, made by
-- the outsourcer's agents of the Televendas queue.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_TELEMARKETING_CALL (
    CALL_ID          NUMBER(38,0)  NOT NULL COMMENT 'SID CommunicationInteraction ID of the campaign contact',
    CALL_NUMBER      VARCHAR       NOT NULL COMMENT 'Campaign contact ID, CMPC-<campaign>-<customer>',
    CUSTOMER_ID      NUMBER(38,0)  COMMENT 'Customer called',
    AGENT_ID         NUMBER(38,0)  COMMENT 'Agent who made the call',
    CAMPAIGN_CODE    VARCHAR       NOT NULL COMMENT 'Marketing campaign ID',
    CAMPAIGN_NAME    VARCHAR       COMMENT 'Marketing campaign name',
    START_TS         TIMESTAMP_NTZ COMMENT 'Start of the call, Lisbon time',
    END_TS           TIMESTAMP_NTZ COMMENT 'End of the call, Lisbon time',
    CALL_DAY         DATE          NOT NULL COMMENT 'Day of the call',
    CALL_MONTH       DATE          COMMENT 'Month of the call; NULL outside the reporting calendar',
    DURATION_SECONDS NUMBER(9,0)   COMMENT 'Seconds the call lasted',
    IS_RESPONDED     BOOLEAN       NOT NULL COMMENT 'TRUE when the customer responded to the campaign',
    CONSTRAINT PK_FCT_TELEMARKETING_CALL PRIMARY KEY (CALL_ID) RELY
) COMMENT = 'Telemarketing calls of SnowTelco''s marketing campaigns, made by the outsourcer''s Televendas agents, and whether the customer responded'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), t AS (
    SELECT ci.COMMUNICATION_INTERACTION_ID, ci.ID, ci.DESCRIPTION, ci.WAVE_LIST_ID,
           TRY_TO_TIMESTAMP_NTZ(SPLIT_PART(ci.PERIOD, '/', 1)) AS T0, TRY_TO_TIMESTAMP_NTZ(SPLIT_PART(ci.PERIOD, '/', 2)) AS T1
    FROM SID_ANALYTICS.COMMON.COMMUNICATION_INTERACTION ci
    JOIN SID_CORE.COMMON.COMMUNICATION_INTERACTION_MEANS m ON m.INTERACTION_ID = ci.COMMUNICATION_INTERACTION_ID AND m.NAME = 'Telemarketing'
    WHERE ci.ID LIKE 'CMPC-%'
), who AS (
    SELECT p.COMMUNICATION_INTERACTION_ID, MAX(cu.CUSTOMER_ID) AS CUSTOMER_ID, MAX(ag.AGENT_ID) AS AGENT_ID
    FROM SID_CORE.COMMON.PARTY_ROLE_INVOLVED_IN_COMMUNICATION_INTERACTION p
    JOIN t ON t.COMMUNICATION_INTERACTION_ID = p.COMMUNICATION_INTERACTION_ID
    LEFT JOIN SID_CORE.CUSTOMER.CUSTOMER cu ON cu.CUSTOMER_ID = p.PARTY_ROLE_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT ag ON ag.AGENT_ID = p.PARTY_ROLE_ID
    GROUP BY 1
)
SELECT t.COMMUNICATION_INTERACTION_ID, t.ID, w.CUSTOMER_ID, w.AGENT_ID, mc.ID, mc.NAME, t.T0, t.T1, t.T0::DATE,
       IFF(DATE_TRUNC(month, t.T0) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, t.T0)::DATE, NULL),
       DATEDIFF(second, t.T0, t.T1), t.DESCRIPTION LIKE '%| respondeu'
FROM t
CROSS JOIN cal
JOIN SID_CORE.MARKET_SALES.WAVE_LIST wl ON wl.WAVE_LIST_ID = t.WAVE_LIST_ID
JOIN SID_CORE.MARKET_SALES.MKT_CAMPAIGN_SPLIT_INTO_MKT_CAMPAIGN_WAVE sw ON sw.MKT_CAMPAIGN_WAVE_ID = wl.MKT_CAMPAIGN_WAVE_ID
JOIN SID_CORE.MARKET_SALES.MARKETING_CAMPAIGN mc ON mc.MARKETING_CAMPAIGN_ID = sw.MARKETING_CAMPAIGN_ID
LEFT JOIN who w ON w.COMMUNICATION_INTERACTION_ID = t.COMMUNICATION_INTERACTION_ID;

-- -----------------------------------------------------------------------------
-- FCT_ROAMING_ALERT: one row per roaming SMS alert (Notification 'Alerta de roaming'): the EU
-- fair-use limit reached, or the permanent-roaming warning. SID records the customer, not
-- the line.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_ROAMING_ALERT (
    ALERT_ID             NUMBER(38,0)  NOT NULL COMMENT 'SID Notification ID',
    ALERT_NUMBER         VARCHAR       NOT NULL COMMENT 'Alert ID: ALR-UE-... (fair-use limit) or ALR-RP-... (permanent roaming)',
    CUSTOMER_ID          NUMBER(38,0)  COMMENT 'Customer alerted',
    ALERT_DAY            DATE          NOT NULL COMMENT 'Day the SMS was sent',
    ALERT_MONTH          DATE          COMMENT 'Month the SMS was sent; NULL outside the reporting calendar',
    ALERT_KIND           VARCHAR       NOT NULL COMMENT 'Limite de utilização razoável na UE (the month''s EU data limit reached) or Aviso de roaming permanente (the 14-day warning)',
    FAIR_USE_LIMIT_GB    NUMBER(8,1)   COMMENT 'The month''s EU fair-use data limit the SMS names, GB',
    SURCHARGE_EUR_PER_MB NUMBER(10,6)  COMMENT 'Surcharge the SMS quotes for data beyond the limit, EUR per MB excluding VAT',
    SMS_TEXT             VARCHAR       COMMENT 'Text of the SMS',
    CONSTRAINT PK_FCT_ROAMING_ALERT PRIMARY KEY (ALERT_ID) RELY
) COMMENT = 'Roaming SMS alerts under the EU fair-use and permanent-roaming rules (Implementing Regulation (EU) 2016/2286)'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
)
SELECT n.NOTIFICATION_ID, n.ID, r.PARTY_ROLE_ID, n.START_DATE::DATE,
       IFF(DATE_TRUNC(month, n.START_DATE) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, n.START_DATE)::DATE, NULL),
       IFF(n.ID LIKE 'ALR-UE-%', 'Limite de utilização razoável na UE', 'Aviso de roaming permanente'),
       TRY_TO_NUMBER(REPLACE(REGEXP_SUBSTR(n.DESCRIPTION, '\\(([0-9]+,[0-9]) GB\\)', 1, 1, 'e', 1), ',', '.'), 8, 1),
       TRY_TO_NUMBER(REPLACE(REGEXP_SUBSTR(n.DESCRIPTION, 'custam ([0-9]+,[0-9]+) EUR/MB', 1, 1, 'e', 1), ',', '.'), 10, 6),
       n.DESCRIPTION
FROM SID_ANALYTICS.COMMON.NOTIFICATION n
CROSS JOIN cal
JOIN SID_ANALYTICS.COMMON.BUSINESS_INTERACTION_TYPE t ON t.BUSINESS_INTERACTION_TYPE_ID = n.BUSINESS_INTERACTION_TYPE_ID AND t.NAME = 'Alerta de roaming'
LEFT JOIN SID_ANALYTICS.COMMON.PARTY_INTERACTION_ROLE r ON r.BUSINESS_INTERACTION_ID = n.NOTIFICATION_ID AND r.NAME = 'Destinatário';

-- -----------------------------------------------------------------------------
-- FCT_POLICY_STATEMENT: one row per statement of a business rule (PolicyStatement): a
-- condition or an action, as variable, operator and value, with its rule, domain, event,
-- decision and enforcement points, and where the value comes from.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_POLICY_STATEMENT (
    STATEMENT_ID      NUMBER(38,0) NOT NULL COMMENT 'SID PolicyStatement ID',
    STATEMENT_CODE    VARCHAR      NOT NULL COMMENT 'Statement ID, e.g. STM-101',
    RULE_CODE         VARCHAR      NOT NULL COMMENT 'Rule ID, e.g. DR-LEMBRETE, FUP-SOBRETAXA, CC-NS60',
    RULE_NAME         VARCHAR      NOT NULL COMMENT 'Rule name',
    RULE_DESCRIPTION  VARCHAR      COMMENT 'What the rule does, with its legal basis where it has one',
    RULE_DOMAIN       VARCHAR      COMMENT 'Policy domain of the rule, e.g. Faturação e cobrança, Atendimento ao cliente',
    TRIGGER_EVENT     VARCHAR      COMMENT 'Event that triggers the rule',
    DECISION_POINT    VARCHAR      COMMENT 'System that evaluates the rule',
    ENFORCEMENT_POINT VARCHAR      COMMENT 'Where its actions take effect',
    STATEMENT_KIND    VARCHAR      NOT NULL COMMENT 'Condição (condition) or Ação (action)',
    SEQUENCE_NUMBER   NUMBER(3,0)  COMMENT 'Order of the condition or action in the rule',
    CONDITION_GROUP   NUMBER(3,0)  COMMENT 'Group of a condition: conditions in a group are OR-ed and groups AND-ed (conjunctive normal form)',
    IS_NEGATED        BOOLEAN      COMMENT 'TRUE for a negated condition (NÃO)',
    STATEMENT_TEXT    VARCHAR      NOT NULL COMMENT 'The statement as variable, operator and value, e.g. dias_desde_vencimento >= 15',
    DESCRIPTION       VARCHAR      COMMENT 'The statement in words',
    VARIABLE_CODE     VARCHAR      COMMENT 'Variable, e.g. VAR-dias_desde_vencimento',
    OPERATOR          VARCHAR      COMMENT 'Operator, e.g. >=, =, :=',
    VALUE_TEXT        VARCHAR      COMMENT 'Value',
    REFERENCE_CODE    VARCHAR      COMMENT 'Code of the value in the reference rules (care_rules.csv or policy_rules.csv), e.g. CARE_MAX_WAIT_S',
    VALUE_SOURCE      VARCHAR      COMMENT 'Where the value comes from: the reference file, code, unit and legal basis',
    CONSTRAINT PK_FCT_POLICY_STATEMENT PRIMARY KEY (STATEMENT_ID) RELY
) COMMENT = 'Business rules broken into their conditions and actions (TM Forum SID Policy): dunning, loyalty, commissions, data allowances, EU roaming, exit fees, outage credits, contact-centre and labour rules'
AS
WITH pts AS (
    SELECT u.POLICY_ID, MAX(dp.NAME) AS PDP, MAX(ep.NAME) AS PEP
    FROM SID_CORE.COMMON.POLICY_APP_USES_POLICY u
    LEFT JOIN SID_ANALYTICS.COMMON.POLICY_DECISION_POINT dp ON dp.POLICY_DECISION_POINT_ID = u.POLICY_APPLICATION_ID
    LEFT JOIN SID_ANALYTICS.COMMON.POLICY_ENFORCEMENT_POINT ep ON ep.POLICY_ENFORCEMENT_POINT_ID = u.POLICY_APPLICATION_ID
    GROUP BY 1
), rl AS (
    SELECT r.POLICY_RULE_ID, r.ID, r.NAME, r.DESCRIPTION, dom.NAME AS DOMAIN, ev.NAME AS EVENT, pts.PDP, pts.PEP
    FROM SID_ANALYTICS.MARKET_SALES.POLICY_RULE r
    LEFT JOIN SID_CORE.COMMON.POLICY_APPLIES_TO_DETAILS ad ON ad.POLICY_ID = r.POLICY_RULE_ID
    LEFT JOIN SID_ANALYTICS.COMMON.POLICY_DOMAIN dom ON dom.POLICY_DOMAIN_ID = ad.POLICY_DOMAIN_ID
    LEFT JOIN SID_CORE.MARKET_SALES.POLICY_RULE_IS_TRIGGERED_BY tb ON tb.POLICY_RULE_BASE_ID = r.POLICY_RULE_ID
    LEFT JOIN SID_ANALYTICS.COMMON.POLICY_EVENT_ATOMIC ev ON ev.POLICY_EVENT_ATOMIC_ID = tb.POLICY_EVENT_ID
    LEFT JOIN pts ON pts.POLICY_ID = r.POLICY_RULE_ID
)
SELECT s.POLICY_STATEMENT_ID, s.ID, rl.ID, rl.NAME, rl.DESCRIPTION, rl.DOMAIN, rl.EVENT, rl.PDP, rl.PEP,
       IFF(s.POLICY_CONDITION_ATOMIC_ID IS NOT NULL, 'Condição', 'Ação'),
       COALESCE(ca.CONDITION_SEQUENCE_NUMBER, aa.ACTION_SEQUENCE_NUMBER), cd.GROUP_NUMBER, cd.IS_NEGATED,
       s.NAME, s.DESCRIPTION, var.ID, op.ID, val.NAME, s.KEY_WORDS, val.DESCRIPTION
FROM SID_ANALYTICS.COMMON.POLICY_STATEMENT s
LEFT JOIN SID_CORE.MARKET_SALES.POLICY_RULE_EVALUATES e ON e.POLICY_CONDITION_ID = s.POLICY_CONDITION_ATOMIC_ID
LEFT JOIN SID_CORE.MARKET_SALES.POLICY_RULE_TRIGGERS t ON t.POLICY_ACTION_ID = s.POLICY_ACTION_ATOMIC_ID
JOIN rl ON rl.POLICY_RULE_ID = COALESCE(e.POLICY_RULE_ID, t.POLICY_RULE_ID)
LEFT JOIN SID_ANALYTICS.COMMON.POLICY_CONDITION_ATOMIC ca ON ca.POLICY_CONDITION_ATOMIC_ID = s.POLICY_CONDITION_ATOMIC_ID
LEFT JOIN SID_ANALYTICS.COMMON.POLICY_ACTION_ATOMIC aa ON aa.POLICY_ACTION_ATOMIC_ID = s.POLICY_ACTION_ATOMIC_ID
LEFT JOIN SID_CORE.COMMON.POLICY_CONDITION_RULE_DETAILS cd ON cd.POLICY_CONDITION_ID = s.POLICY_CONDITION_ATOMIC_ID
LEFT JOIN SID_CORE.COMMON.USES_VARIABLE uv ON uv.POLICY_STATEMENT_ID = s.POLICY_STATEMENT_ID
LEFT JOIN SID_CORE.COMMON.ROOT_ENTITY var ON var.ROOT_ENTITY_ID = uv.POLICY_VARIABLE_ID
LEFT JOIN SID_ANALYTICS.COMMON.POLICY_OPERATOR op ON op.POLICY_OPERATOR_ID = s.POLICY_OPERATOR_ID
LEFT JOIN SID_CORE.COMMON.USES_VALUE uval ON uval.POLICY_STATEMENT_ID = s.POLICY_STATEMENT_ID
LEFT JOIN SID_ANALYTICS.COMMON.POLICY_VALUE val ON val.POLICY_VALUE_ID = uval.POLICY_VALUE_ID;
