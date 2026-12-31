-- =============================================================================
-- SnowTelco semantic layer: trouble tickets, written complaints, fraud cases and RGPD consents.
-- Trouble tickets (TroubleTicket 'TT-') with the customer, reason, severity, the real event
-- behind a service failure, and the time to restore service, plus the tickets still open at
-- each month end; written complaints (CustomerProblem filed in the complaints book or with
-- ANACOM) with their subject, the 15-working-day reply and its outcome; fraud cases
-- (SecurityIncident) with their type, detection and investigation; and the customers' RGPD
-- consents, each change and every active customer's consents at each month end.
--
-- Every ticket except fraud's was opened from a customer contact (FCT_CARE_CONTACT), and a
-- repair that needed a technician has its work order (FCT_FIELD_WORK_ORDER). A ticket is
-- dated when it was opened, a complaint when it was filed, a fraud case when it was detected
-- and a consent change on its day. Times are Lisbon wall-clock. Month keys are NULL outside
-- the reporting calendar (DIM_MONTH starts in October 2024).
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_TROUBLE_TICKET: one row per trouble ticket, with the customer, what it was about, the
-- real event behind a service failure (storm, fire or the blackout) and when service came back.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET (
    TICKET_ID             NUMBER(38,0)  NOT NULL COMMENT 'SID TroubleTicket ID',
    TICKET_NUMBER         VARCHAR       NOT NULL COMMENT 'Ticket number, e.g. TT-20250129-640030',
    CUSTOMER_ID           NUMBER(38,0)  COMMENT 'Customer the ticket is for',
    TICKET_TYPE           VARCHAR       NOT NULL COMMENT 'Avaria (fault), Equipamento (equipment) or Fraude (fraud)',
    REASON                VARCHAR       NOT NULL COMMENT 'Avaria técnica, Cobertura de rede, Equipamento, Falha de serviço (apagão), Falha de serviço (intempérie), Falha de serviço (incêndio) or a fraud reason',
    SEVERITY              VARCHAR       COMMENT 'Crítica, Alta, Média or Baixa',
    EVENT                 VARCHAR       COMMENT 'Storm or fire behind a service failure, e.g. tempestade Kristin or incêndio de Arganil; NULL otherwise (the blackout is its own reason)',
    IMPACT                VARCHAR       COMMENT 'For a storm or fire: Acesso fixo cortado (fixed access cut) or Site móvel sem serviço (serving mobile site down)',
    CONTACT_CHANNEL       VARCHAR       COMMENT 'Channel of the customer contact that opened the ticket (FCT_CARE_CONTACT); NULL for fraud tickets',
    OPENED_TS             TIMESTAMP_NTZ NOT NULL COMMENT 'When the trouble was reported',
    OPENED_DATE           DATE          NOT NULL COMMENT 'Day the ticket was opened',
    OPENED_MONTH          DATE          COMMENT 'Month the ticket was opened; NULL before the reporting calendar starts',
    RESTORED_TS           TIMESTAMP_NTZ COMMENT 'When service was restored; NULL while the ticket is open',
    HOURS_TO_RESTORE      NUMBER(9,1)   COMMENT 'Hours from opening to service restored',
    IS_RESTORED_WITHIN_24H BOOLEAN      NOT NULL COMMENT 'TRUE when service came back within 24 hours of the report',
    IS_OPEN               BOOLEAN       NOT NULL COMMENT 'TRUE when the ticket was still open at the end of the data',
    REPAIR_WORK_ORDER_ID  NUMBER(38,0)  COMMENT 'Repair work order (WorkOrder ''OT-'') when a technician went out',
    NETWORK_PROBLEM_ID    NUMBER(38,0)  COMMENT 'Network problem (ServiceProblem) the ticket is part of: a site down in the blackout or a storm, or plant cut',
    CONSTRAINT PK_FCT_TROUBLE_TICKET PRIMARY KEY (TICKET_ID) RELY
) COMMENT = 'Trouble tickets (TroubleTicket): type, reason, severity, the event behind a service failure, the contact that opened it and the time to restore service'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), cust AS (
    SELECT r.BUSINESS_INTERACTION_ID AS TICKET_ID, MAX(c.CUSTOMER_ID) AS CUSTOMER_ID
    FROM SID_ANALYTICS.COMMON.PARTY_INTERACTION_ROLE r
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = r.PARTY_ROLE_ID
    WHERE FLOOR(r.BUSINESS_INTERACTION_ID / 1e13) = 602
    GROUP BY 1
), contact AS (
    SELECT TICKET_NUMBER, MIN_BY(CHANNEL, START_TS) AS CHANNEL
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT WHERE TICKET_NUMBER IS NOT NULL GROUP BY 1
), repair AS (
    SELECT TICKET_NUMBER, MIN(WORK_ORDER_ID) AS WORK_ORDER_ID
    FROM SID_ANALYTICS.SEMANTIC.FCT_FIELD_WORK_ORDER WHERE TICKET_NUMBER IS NOT NULL GROUP BY 1
), problem AS (
    SELECT ASSOCIATED_TROUBLE_TICKETS_ID AS TICKET_ID, MIN(PROBLEM_ID) AS PROBLEM_ID
    FROM SID_CORE.COMMON.PROBLEM_HAS_ASSOCIATED_TROUBLE_TICKET GROUP BY 1
), t AS (
    -- An event ticket reads 'Reportado pelo cliente: <reason> - <event>, <impact>'. Customer tickets only: the
    -- revenue-assurance cases the writeback phase adds to SID (V5) are trouble tickets too, and not care's.
    SELECT t.*, REGEXP_SUBSTR(t.DESCRIPTION, ' - ([^,]+), ', 1, 1, 'e') AS EVENT_LABEL,
           REGEXP_SUBSTR(t.DESCRIPTION, ', ([^,]+)$', 1, 1, 'e') AS IMPACT_LABEL
    FROM SID_ANALYTICS.COMMON.TROUBLE_TICKET t
    WHERE NOT EXISTS (SELECT 1 FROM SID_ANALYTICS.COMMON.REVENUE_ASSURANCE_TROUBLE_TICKET ra
                      WHERE ra.REVENUE_ASSURANCE_TROUBLE_TICKET_ID = t.TROUBLE_TICKET_ID)
)
SELECT t.TROUBLE_TICKET_ID, t.ID, cu.CUSTOMER_ID, t.TICKET_TYPE, t.NAME, t.SEVERITY,
       t.EVENT_LABEL, IFF(t.EVENT_LABEL IS NULL, NULL, UPPER(LEFT(t.IMPACT_LABEL, 1)) || SUBSTR(t.IMPACT_LABEL, 2)),
       co.CHANNEL, t.TROUBLE_DETECTION_DATE, t.TROUBLE_DETECTION_DATE::DATE,
       IFF(DATE_TRUNC(month, t.TROUBLE_DETECTION_DATE) >= cal.FIRST_MONTH, DATE_TRUNC(month, t.TROUBLE_DETECTION_DATE)::DATE, NULL),
       t.SERVICE_RESTORED_DATE, ROUND(DATEDIFF(minute, t.TROUBLE_DETECTION_DATE, t.SERVICE_RESTORED_DATE) / 60, 1),
       COALESCE(DATEDIFF(minute, t.TROUBLE_DETECTION_DATE, t.SERVICE_RESTORED_DATE) <= 24 * 60, FALSE),
       t.TROUBLE_TICKET_STATE = 'Em curso', rp.WORK_ORDER_ID, pr.PROBLEM_ID
FROM t
CROSS JOIN cal
LEFT JOIN cust cu ON cu.TICKET_ID = t.TROUBLE_TICKET_ID
LEFT JOIN contact co ON co.TICKET_NUMBER = t.ID
LEFT JOIN repair rp ON rp.TICKET_NUMBER = t.ID
LEFT JOIN problem pr ON pr.TICKET_ID = t.TROUBLE_TICKET_ID;

-- -----------------------------------------------------------------------------
-- FCT_TICKET_BACKLOG: one row per ticket still open at a month end (the snapshot day's end),
-- with how long it had been open.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_TICKET_BACKLOG (
    MONTH_START     DATE          NOT NULL COMMENT 'Month whose end the snapshot is taken at',
    TICKET_ID       NUMBER(38,0)  NOT NULL COMMENT 'Ticket open at the snapshot',
    TICKET_NUMBER   VARCHAR       NOT NULL,
    TICKET_TYPE     VARCHAR       NOT NULL COMMENT 'Avaria, Equipamento or Fraude',
    REASON          VARCHAR       NOT NULL COMMENT 'Reason of the ticket, as in FCT_TROUBLE_TICKET',
    SEVERITY        VARCHAR       COMMENT 'Crítica, Alta, Média or Baixa',
    DAYS_OPEN       NUMBER(7,1)   NOT NULL COMMENT 'Days since the ticket was opened',
    AGE_BAND        VARCHAR       NOT NULL COMMENT 'Até 1 dia, 1 a 3 dias, 3 a 7 dias or Mais de 7 dias',
    AGE_BAND_ORDER  NUMBER(1,0)   NOT NULL COMMENT '1 to 4, the age bands in order',
    CONSTRAINT PK_FCT_TICKET_BACKLOG PRIMARY KEY (MONTH_START, TICKET_ID) RELY
) COMMENT = 'Trouble tickets open at each month end, with their age'
AS
WITH snap AS (
    SELECT MONTH_START, DATEADD(day, 1, SNAPSHOT_DATE)::TIMESTAMP_NTZ AS AT_TS FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), b AS (
    SELECT s.MONTH_START, t.TICKET_ID, t.TICKET_NUMBER, t.TICKET_TYPE, t.REASON, t.SEVERITY,
           ROUND(DATEDIFF(minute, t.OPENED_TS, s.AT_TS) / 1440, 1) AS DAYS_OPEN
    FROM snap s
    JOIN SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET t
      ON t.OPENED_TS < s.AT_TS AND (t.RESTORED_TS IS NULL OR t.RESTORED_TS >= s.AT_TS)
)
SELECT MONTH_START, TICKET_ID, TICKET_NUMBER, TICKET_TYPE, REASON, SEVERITY, DAYS_OPEN,
       CASE WHEN DAYS_OPEN <= 1 THEN 'Até 1 dia' WHEN DAYS_OPEN <= 3 THEN '1 a 3 dias' WHEN DAYS_OPEN <= 7 THEN '3 a 7 dias' ELSE 'Mais de 7 dias' END,
       CASE WHEN DAYS_OPEN <= 1 THEN 1 WHEN DAYS_OPEN <= 3 THEN 2 WHEN DAYS_OPEN <= 7 THEN 3 ELSE 4 END
FROM b;

-- -----------------------------------------------------------------------------
-- FCT_COMPLAINT: one row per written complaint: the electronic or paper complaints book, or
-- ANACOM's complaint service. Each is filed under ANACOM's subject and must be answered within
-- 15 working days (DL 156/2005); a paper sheet also goes to ANACOM within 15 working days.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT (
    COMPLAINT_ID          NUMBER(38,0)  NOT NULL COMMENT 'SID CustomerProblem ID',
    COMPLAINT_NUMBER      VARCHAR       NOT NULL COMMENT 'Complaint reference: LRE (electronic book), LRF (paper book) or ANACOM, the year and a number',
    CUSTOMER_ID           NUMBER(38,0)  COMMENT 'Customer who complained',
    CHANNEL               VARCHAR       NOT NULL COMMENT 'Livro de Reclamações Eletrónico, Livro de Reclamações em papel or Serviço de reclamações da ANACOM',
    SUBJECT               VARCHAR       NOT NULL COMMENT 'ANACOM complaint subject: Faturação, Avarias, Contratação, Assistência técnica, Cessação do contrato, Portabilidade or Atendimento',
    CAUSE                 VARCHAR       COMMENT 'What it was about, e.g. contestação de fatura, avaria repetida em menos de 30 dias, serviço fixo ainda não reposto depois da tempestade',
    ABOUT                 VARCHAR       COMMENT 'Kind of interaction it refers to: Avaria (a trouble ticket), Fatura contestada, Visita técnica, Carta de atualização de preços or Pedido de cessação',
    SEVERITY              VARCHAR       COMMENT 'Alta (faults and technical assistance) or Média',
    FILED_TS              TIMESTAMP_NTZ NOT NULL COMMENT 'When the complaint was filed',
    FILED_DATE            DATE          NOT NULL COMMENT 'Day it was filed',
    FILED_MONTH           DATE          COMMENT 'Month it was filed; NULL before the reporting calendar starts',
    REPLY_DUE_DATE        DATE          COMMENT 'Last day to reply: 15 working days after filing',
    REPLIED_TS            TIMESTAMP_NTZ COMMENT 'When SnowTelco replied; NULL while it awaits a reply',
    WORKING_DAYS_TO_REPLY NUMBER(4,0)   COMMENT 'Working days after the filing day up to the reply day',
    IS_REPLIED            BOOLEAN       NOT NULL COMMENT 'TRUE once replied',
    IS_REPLIED_ON_TIME    BOOLEAN       NOT NULL COMMENT 'TRUE when replied by the due date (15 working days)',
    IS_OVERDUE            BOOLEAN       NOT NULL COMMENT 'TRUE when still unanswered after its due date at the end of the data',
    REPLY_TASK_STATUS     VARCHAR       COMMENT 'Reply task: Concluída, Concluída fora do prazo, Em atraso or Em curso',
    IS_SHEET_SENT_ON_TIME BOOLEAN       COMMENT 'Paper book only: TRUE when the original sheet reached ANACOM within 15 working days',
    OUTCOME               VARCHAR       COMMENT 'The reply, e.g. Procedente: valor creditado (12,40 € sem IVA)',
    OUTCOME_KIND          VARCHAR       COMMENT 'Procedente (upheld), Parcialmente procedente, Improcedente (not upheld) or Esclarecimento (explained or resolved)',
    CONSTRAINT PK_FCT_COMPLAINT PRIMARY KEY (COMPLAINT_ID) RELY
) COMMENT = 'Written complaints (CustomerProblem): complaints book and ANACOM, with subject, cause, the 15-working-day reply and its outcome'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), cust AS (
    SELECT r.BUSINESS_INTERACTION_ID AS COMPLAINT_ID, MAX(c.CUSTOMER_ID) AS CUSTOMER_ID
    FROM SID_ANALYTICS.COMMON.PARTY_INTERACTION_ROLE r
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = r.PARTY_ROLE_ID
    WHERE FLOOR(r.BUSINESS_INTERACTION_ID / 1e13) = 640
    GROUP BY 1
), task AS (
    SELECT CUSTOMER_PROBLEM_ID,
           MAX(IFF(ID LIKE 'RESP-%', DUE_DATE::DATE, NULL)) AS REPLY_DUE, MAX(IFF(ID LIKE 'RESP-%', STATUS, NULL)) AS REPLY_STATUS,
           MAX(IFF(ID LIKE 'ORIG-%', STATUS = 'Concluída', NULL)) AS SHEET_ON_TIME
    FROM SID_CORE.CUSTOMER.CUSTOMER_PROBLEM_TASK
    WHERE FLOOR(CUSTOMER_PROBLEM_ID / 1e13) = 640
    GROUP BY 1
), about AS (
    SELECT BUSINESS_INTERACTION_ID AS COMPLAINT_ID,
           MAX(CASE FLOOR(RELATED_BUSINESS_INTERACTION_ID / 1e13) WHEN 602 THEN 'Avaria' WHEN 418 THEN 'Fatura contestada'
                   WHEN 225 THEN 'Visita técnica' WHEN 703 THEN 'Carta de atualização de preços' WHEN 705 THEN 'Pedido de cessação' END) AS ABOUT
    FROM SID_CORE.COMMON.BUSINESS_INTERACTION_REFERENCES
    WHERE FLOOR(BUSINESS_INTERACTION_ID / 1e13) = 640
    GROUP BY 1
), k AS (
    -- The description reads 'Reclamação escrita (<channel>) - <subject>: <cause>'.
    SELECT p.*, REGEXP_SUBSTR(p.DESCRIPTION, '^Reclamação escrita \\(([^)]+)\\)', 1, 1, 'e') AS CHANNEL_PT,
           REGEXP_SUBSTR(p.DESCRIPTION, '\\) - ([^:]+):', 1, 1, 'e') AS SUBJECT_PT,
           REGEXP_SUBSTR(p.DESCRIPTION, ': (.+)$', 1, 1, 'e') AS CAUSE_PT
    FROM SID_ANALYTICS.CUSTOMER.CUSTOMER_PROBLEM p
    WHERE FLOOR(p.CUSTOMER_PROBLEM_ID / 1e13) = 640
), wd AS (
    SELECT DAY, SUM(IS_WORKING_DAY::INT) OVER (ORDER BY DAY) AS N FROM SID_ANALYTICS.SEMANTIC.DIM_CARE_DAY
)
SELECT k.CUSTOMER_PROBLEM_ID, k.ID, cu.CUSTOMER_ID, k.CHANNEL_PT, UPPER(LEFT(k.SUBJECT_PT, 1)) || SUBSTR(k.SUBJECT_PT, 2), k.CAUSE_PT,
       ab.ABOUT, k.SEVERITY, k.START_DATE, k.START_DATE::DATE,
       IFF(DATE_TRUNC(month, k.START_DATE) >= cal.FIRST_MONTH, DATE_TRUNC(month, k.START_DATE)::DATE, NULL),
       tk.REPLY_DUE, cl.CLOSE_DATE, w1.N - w0.N, cl.CLOSE_DATE IS NOT NULL,
       COALESCE(cl.CLOSE_DATE::DATE <= tk.REPLY_DUE, FALSE), COALESCE(tk.REPLY_STATUS = 'Em atraso', FALSE), tk.REPLY_STATUS, tk.SHEET_ON_TIME,
       cl.DESCRIPTION,
       CASE WHEN cl.DESCRIPTION IS NULL THEN NULL WHEN cl.DESCRIPTION LIKE 'Procedente%' THEN 'Procedente'
            WHEN cl.DESCRIPTION LIKE 'Parcialmente procedente%' THEN 'Parcialmente procedente'
            WHEN cl.DESCRIPTION LIKE 'Improcedente%' THEN 'Improcedente' ELSE 'Esclarecimento' END
FROM k
CROSS JOIN cal
LEFT JOIN cust cu ON cu.COMPLAINT_ID = k.CUSTOMER_PROBLEM_ID
LEFT JOIN task tk ON tk.CUSTOMER_PROBLEM_ID = k.CUSTOMER_PROBLEM_ID
LEFT JOIN about ab ON ab.COMPLAINT_ID = k.CUSTOMER_PROBLEM_ID
LEFT JOIN SID_ANALYTICS.CUSTOMER.CLOSE_CUSTOMER_PROBLEM_SUMMARY cl ON cl.CUSTOMER_PROBLEM_ID = k.CUSTOMER_PROBLEM_ID
LEFT JOIN wd w0 ON w0.DAY = k.START_DATE::DATE
LEFT JOIN wd w1 ON w1.DAY = cl.CLOSE_DATE::DATE;

-- -----------------------------------------------------------------------------
-- FCT_FRAUD_CASE: one row per fraud case (SecurityIncident): subscription fraud with a stolen
-- identity, SIM swaps with forged documents, and international revenue share fraud (premium-
-- rate calls), with how it was detected, the party involved and the investigation.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_FRAUD_CASE (
    CASE_ID           NUMBER(38,0)  NOT NULL COMMENT 'SID SecurityIncident ID',
    CASE_NUMBER       VARCHAR       NOT NULL COMMENT 'Number of the security event that started it, e.g. SE-123',
    FRAUD_TYPE_CODE   VARCHAR       NOT NULL COMMENT 'SUBSCRIPTION, SIM_SWAP or IRSF',
    FRAUD_TYPE        VARCHAR       NOT NULL COMMENT 'Fraude de subscrição (stolen identity), Troca fraudulenta de cartão SIM (SIM swap) or Fraude de tarifação internacional (IRSF)',
    TRIGGER_EVENT     VARCHAR       COMMENT 'What raised it, e.g. Pedido de 2.ª via de cartão SIM com documento falsificado',
    DETECTION_METHOD  VARCHAR       COMMENT 'How it was found: the customer''s complaint, the fraud management system or the collections review',
    TARGET            VARCHAR       COMMENT 'What was targeted: Cartão SIM, Linha móvel empresarial or Identidade do titular',
    CUSTOMER_ID       NUMBER(38,0)  COMMENT 'Customer involved (the victim, or the account opened with the stolen identity)',
    PARTY_ROLE        VARCHAR       COMMENT 'Vítima (victim) or Titular suspeito (identidade usurpada)',
    TICKET_NUMBER     VARCHAR       COMMENT 'Fraud trouble ticket of the case (one per customer)',
    DETECTED_TS       TIMESTAMP_NTZ NOT NULL COMMENT 'When the fraud was detected',
    DETECTED_DATE     DATE          NOT NULL COMMENT 'Day it was detected',
    DETECTED_MONTH    DATE          COMMENT 'Month it was detected; NULL before the reporting calendar starts',
    REPORTED_TS       TIMESTAMP_NTZ COMMENT 'When it was first reported',
    CLOSED_TS         TIMESTAMP_NTZ COMMENT 'When the investigation closed; NULL while it is open',
    DAYS_TO_CLOSE     NUMBER(6,1)   COMMENT 'Days from detection to closure',
    STATUS            VARCHAR       NOT NULL COMMENT 'Fechado or Em investigação',
    IS_OPEN           BOOLEAN       NOT NULL COMMENT 'TRUE while under investigation at the end of the data',
    CONSTRAINT PK_FCT_FRAUD_CASE PRIMARY KEY (CASE_ID) RELY
) COMMENT = 'Fraud cases (SecurityIncident): type, trigger, detection, the party involved, the ticket and the investigation'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), ev AS (
    -- Fraud cases only: the other security incidents (network, attacks, breaches) carry their
    -- own category codes on the event and are FCT_SECURITY_INCIDENT's. The case's own event, the
    -- one its category is on, whatever detections V5 adds to an incident.
    SELECT p.SECURITY_INCIDENT_ID, MIN_BY(e.ID, e.SECURITY_EVENT_ID) AS CASE_NUMBER, MIN_BY(e.DESCRIPTION, e.SECURITY_EVENT_ID) AS CODE,
           MIN_BY(e.NAME, e.SECURITY_EVENT_ID) AS EVENT_NAME
    FROM SID_CORE.COMMON.SECURITY_EVENT_IS_PART_OF p
    JOIN SID_ANALYTICS.COMMON.SECURITY_EVENT e ON e.SECURITY_EVENT_ID = p.SECURITY_EVENT_ID
    WHERE e.DESCRIPTION IN ('SUBSCRIPTION', 'SIM_SWAP', 'IRSF')
    GROUP BY 1
), party AS (
    SELECT rp.SECURITY_INCIDENT_ID, MIN(c.CUSTOMER_ID) AS CUSTOMER_ID, MAX(rp.ROLE) AS ROLE
    FROM SID_ANALYTICS.ENGAGED_PARTY.SECURITY_INCIDENT_RELATED_PARTY rp
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.PARTY_ID = rp.PARTY_ID
    GROUP BY 1
), ticket AS (
    SELECT r.SECURITY_INCIDENT_ID, MAX(t.ID) AS TICKET_NUMBER
    FROM SID_CORE.COMMON.SECURITY_INCIDENT_REFERENCES r
    JOIN SID_ANALYTICS.COMMON.TROUBLE_TICKET t ON t.TROUBLE_TICKET_ID = r.TROUBLE_TICKET_ID
    GROUP BY 1
)
SELECT si.SECURITY_INCIDENT_ID, ev.CASE_NUMBER, ev.CODE,
       CASE ev.CODE WHEN 'SUBSCRIPTION' THEN 'Fraude de subscrição' WHEN 'SIM_SWAP' THEN 'Troca fraudulenta de cartão SIM'
                    WHEN 'IRSF' THEN 'Fraude de tarifação internacional' ELSE ev.CODE END,
       ev.EVENT_NAME, si.DETECTION_METHOD, si.TARGET_USED_AS, pa.CUSTOMER_ID, pa.ROLE, tk.TICKET_NUMBER,
       si.INITIAL_DETECTION_DATE_TIME, si.INITIAL_DETECTION_DATE_TIME::DATE,
       IFF(DATE_TRUNC(month, si.INITIAL_DETECTION_DATE_TIME) >= cal.FIRST_MONTH, DATE_TRUNC(month, si.INITIAL_DETECTION_DATE_TIME)::DATE, NULL),
       si.IN_TIALLY_REPORTED_DATE_TIME, si.VALID_FOR_END_DATE_TIME,
       ROUND(DATEDIFF(minute, si.INITIAL_DETECTION_DATE_TIME, si.VALID_FOR_END_DATE_TIME) / 1440, 1),
       si.STATUS, si.STATUS <> 'Fechado'
FROM SID_ANALYTICS.COMMON.SECURITY_INCIDENT si
CROSS JOIN cal
JOIN ev ON ev.SECURITY_INCIDENT_ID = si.SECURITY_INCIDENT_ID
LEFT JOIN party pa ON pa.SECURITY_INCIDENT_ID = si.SECURITY_INCIDENT_ID
LEFT JOIN ticket tk ON tk.SECURITY_INCIDENT_ID = si.SECURITY_INCIDENT_ID;

-- -----------------------------------------------------------------------------
-- FCT_CONSENT_CHANGE: one row per change a customer made to an RGPD consent after their first
-- declaration (PartyPrivacyAgreement): consent given or withdrawn, for which purpose, and where:
-- in a shop, App Snow, the customer area, the helpline, or an opt-out after a campaign.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CONSENT_CHANGE (
    CHANGE_ID          NUMBER(38,0)  NOT NULL COMMENT 'SID PartyPrivacyAgreement ID of the change',
    DOCUMENT_NUMBER    VARCHAR       COMMENT 'Agreement document number, e.g. RGPD-2025-00123456-12',
    CUSTOMER_ID        NUMBER(38,0)  NOT NULL COMMENT 'Customer who changed the consent',
    PURPOSE_CODE       VARCHAR       NOT NULL COMMENT 'RGPD-MKT_EMAIL, RGPD-MKT_SMS, RGPD-MKT_TELEFONE or RGPD-PERFIS',
    PURPOSE            VARCHAR       NOT NULL COMMENT 'Marketing por e-mail, Marketing por SMS, Marketing por telefone or Definição de perfis (profiling)',
    IS_GIVEN           BOOLEAN       NOT NULL COMMENT 'TRUE when consent was given, FALSE when withdrawn',
    CHANGE_TYPE        VARCHAR       NOT NULL COMMENT 'Consentimento (given) or Retirada de consentimento (withdrawn)',
    SOURCE             VARCHAR       NOT NULL COMMENT 'Where: Loja, App Snow, Área de cliente, Linha de apoio, or Pedido de remoção após campanha N (canal)',
    IS_CAMPAIGN_OPT_OUT BOOLEAN      NOT NULL COMMENT 'TRUE for an opt-out sent in reply to a campaign (unsubscribe link, STOP reply or do-not-call)',
    CHANGE_DATE        DATE          NOT NULL COMMENT 'Day of the change',
    CHANGE_MONTH       DATE          COMMENT 'Month of the change; NULL before the reporting calendar starts',
    IS_CURRENT         BOOLEAN       NOT NULL COMMENT 'TRUE when it is still the customer''s choice at the end of the data',
    CONSTRAINT PK_FCT_CONSENT_CHANGE PRIMARY KEY (CHANGE_ID) RELY
) COMMENT = 'Changes to the customers'' RGPD consents after their first declaration: purpose, given or withdrawn, and where'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), v AS (
    -- Each change approves one consent value of the customer's privacy profile.
    SELECT cv.PARTY_PRIVACY_AGREEMENT_ID, MAX(p.PARTY_ROLE2_ID) AS CUSTOMER_ID, MAX(ch.ID) AS PURPOSE_CODE, MAX(ch.NAME) AS PURPOSE
    FROM SID_CORE.COMMON.PARTY_PRIVACY_PROFILE_CHAR_VALUE cv
    JOIN SID_CORE.COMMON.PARTY_PRIVACY_PROFILE p ON p.PARTY_PRIVACY_PROFILE_ID = cv.PRIVACY_PARTY_PROFILE_ID
    JOIN SID_CORE.COMMON.PARTY_PRIVACY_PROFILE_CHAR_VALUE_INSTANTIATES i ON i.PARTY_PRIVACY_PROFILE_CHAR_VALUE_ID = cv.PARTY_PRIVACY_PROFILE_CHAR_VALUE_ID
    JOIN SID_CORE.ENGAGED_PARTY.PARTY_PRIVACY_PROFILE_TYPE_CHAR_VALUE tv ON tv.PARTY_PRIVACY_PROFILE_TYPE_CHAR_VALUE_ID = i.PARTY_PRIVACY_PROFILE_TYPE_CHAR_VALUE_ID
    JOIN SID_CORE.ENGAGED_PARTY.PARTY_PRIVACY_PROFILE_TYPE_CHARACTERISTIC ch
      ON ch.PARTY_PRIVACY_PROFILE_TYPE_CHARACTERISTIC_ID = tv.PRIVACY_PARTY_PROFILE_TYPE_CHARACTERISTIC_ID
    GROUP BY 1
)
SELECT a.PARTY_PRIVACY_AGREEMENT_ID, a.DOCUMENT_NUMBER, v.CUSTOMER_ID, v.PURPOSE_CODE, v.PURPOSE,
       a.TYPE = 'Consentimento', a.TYPE, a.DESCRIPTION, a.DESCRIPTION LIKE 'Pedido de remoção após campanha%',
       a.VALID_FOR_START_DATE_TIME::DATE,
       IFF(DATE_TRUNC(month, a.VALID_FOR_START_DATE_TIME) >= cal.FIRST_MONTH, DATE_TRUNC(month, a.VALID_FOR_START_DATE_TIME)::DATE, NULL),
       a.STATUS = 'Em vigor'
FROM SID_ANALYTICS.COMMON.PARTY_PRIVACY_AGREEMENT a
CROSS JOIN cal
JOIN v ON v.PARTY_PRIVACY_AGREEMENT_ID = a.PARTY_PRIVACY_AGREEMENT_ID
JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = v.CUSTOMER_ID
WHERE a.TYPE IN ('Consentimento', 'Retirada de consentimento');

-- -----------------------------------------------------------------------------
-- FCT_CONSENT_MONTH: one row per customer active at a month end (the snapshot day's end), with
-- the RGPD consents they had then: each purpose's value valid at the snapshot is Consentimento
-- dado. At the latest month it agrees with DIM_CUSTOMER's current consents.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CONSENT_MONTH (
    MONTH_START            DATE          NOT NULL COMMENT 'Month whose end the snapshot is taken at',
    CUSTOMER_ID            NUMBER(38,0)  NOT NULL COMMENT 'Customer active at the month end',
    HAS_EMAIL_CONSENT      BOOLEAN       NOT NULL COMMENT 'TRUE when consenting to e-mail marketing',
    HAS_SMS_CONSENT        BOOLEAN       NOT NULL COMMENT 'TRUE when consenting to SMS marketing',
    HAS_PHONE_CONSENT      BOOLEAN       NOT NULL COMMENT 'TRUE when consenting to telephone marketing',
    HAS_PROFILING_CONSENT  BOOLEAN       NOT NULL COMMENT 'TRUE when consenting to profiling',
    HAS_ANY_MARKETING      BOOLEAN       NOT NULL COMMENT 'TRUE when consenting to marketing in at least one channel',
    CONSTRAINT PK_FCT_CONSENT_MONTH PRIMARY KEY (MONTH_START, CUSTOMER_ID) RELY
) COMMENT = 'Every customer active at a month end with the RGPD consents they had then (e-mail, SMS and telephone marketing, profiling)'
AS
WITH snap AS (
    SELECT MONTH_START, DATEADD(day, 1, SNAPSHOT_DATE)::TIMESTAMP_NTZ AS AT_TS FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), v AS (
    SELECT p.PARTY_ROLE2_ID AS CUSTOMER_ID, ch.ID AS PURPOSE_CODE, cv.VALUE = 'Consentimento dado' AS GIVEN,
           cv.VALID_FOR_START_DATE_TIME AS VALID_FROM, COALESCE(cv.VALID_FOR_END_DATE_TIME, '9999-12-31'::TIMESTAMP_NTZ) AS VALID_TO
    FROM SID_CORE.COMMON.PARTY_PRIVACY_PROFILE_CHAR_VALUE cv
    JOIN SID_CORE.COMMON.PARTY_PRIVACY_PROFILE p ON p.PARTY_PRIVACY_PROFILE_ID = cv.PRIVACY_PARTY_PROFILE_ID
    JOIN SID_CORE.COMMON.PARTY_PRIVACY_PROFILE_CHAR_VALUE_INSTANTIATES i ON i.PARTY_PRIVACY_PROFILE_CHAR_VALUE_ID = cv.PARTY_PRIVACY_PROFILE_CHAR_VALUE_ID
    JOIN SID_CORE.ENGAGED_PARTY.PARTY_PRIVACY_PROFILE_TYPE_CHAR_VALUE tv ON tv.PARTY_PRIVACY_PROFILE_TYPE_CHAR_VALUE_ID = i.PARTY_PRIVACY_PROFILE_TYPE_CHAR_VALUE_ID
    JOIN SID_CORE.ENGAGED_PARTY.PARTY_PRIVACY_PROFILE_TYPE_CHARACTERISTIC ch
      ON ch.PARTY_PRIVACY_PROFILE_TYPE_CHARACTERISTIC_ID = tv.PRIVACY_PARTY_PROFILE_TYPE_CHARACTERISTIC_ID
), m AS (
    SELECT cm.MONTH_START, cm.CUSTOMER_ID, s.AT_TS
    FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH cm
    JOIN snap s ON s.MONTH_START = cm.MONTH_START
    WHERE cm.IS_ACTIVE_AT_END
)
SELECT m.MONTH_START, m.CUSTOMER_ID,
       COALESCE(BOOLOR_AGG(v.PURPOSE_CODE = 'RGPD-MKT_EMAIL' AND v.GIVEN), FALSE),
       COALESCE(BOOLOR_AGG(v.PURPOSE_CODE = 'RGPD-MKT_SMS' AND v.GIVEN), FALSE),
       COALESCE(BOOLOR_AGG(v.PURPOSE_CODE = 'RGPD-MKT_TELEFONE' AND v.GIVEN), FALSE),
       COALESCE(BOOLOR_AGG(v.PURPOSE_CODE = 'RGPD-PERFIS' AND v.GIVEN), FALSE),
       COALESCE(BOOLOR_AGG(v.PURPOSE_CODE IN ('RGPD-MKT_EMAIL', 'RGPD-MKT_SMS', 'RGPD-MKT_TELEFONE') AND v.GIVEN), FALSE)
FROM m
LEFT JOIN v ON v.CUSTOMER_ID = m.CUSTOMER_ID AND v.VALID_FROM < m.AT_TS AND v.VALID_TO >= m.AT_TS
GROUP BY 1, 2;
