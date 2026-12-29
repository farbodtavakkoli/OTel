-- =============================================================================
-- Semantic layer: the annual plan and security incidents (SV_REVENUE, SV_CUSTOMER_BASE,
-- SV_CARE, SV_NETWORK; SV_RISK)
-- The plan: each year's Goals (ENTERPRISE.GOAL, one per company KPI) and their monthly targets
-- (MetricMeasures of the KPI's monthly target measure, KPI-EMP-*), one row per month, so a
-- view can show a KPI against its plan for the same period. Flow targets (revenue, customers
-- acquired and lost, complaints) add up over months; stock targets (customers, SIMs, fixed
-- broadband) are month-end positions; rate targets (service level, cell availability) are
-- flat. The plans start in January 2025: earlier months have no targets.
-- Security incidents: every SecurityIncident that is not a fraud case (FCT_FRAUD_CASE has
-- those): losses of network integrity notified to ANACOM, DDoS attacks, phishing campaigns,
-- credential stuffing and personal data breaches, with their category (the code on the
-- security event that raised it), impact, the authority notified and how fast, from the
-- incident's history.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_PLAN_MONTH: one row per month with a plan, the target of each company KPI.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_PLAN_MONTH (
    MONTH_START                DATE         NOT NULL COMMENT 'Month the targets are for',
    PLAN_YEAR                  NUMBER(4,0)  NOT NULL COMMENT 'Year of the annual plan',
    PLAN_APPROVED_DATE         DATE         COMMENT 'Day the executive committee approved the plan (the Goal''s creation date)',
    RETAIL_REVENUE_TARGET      NUMBER(16,2) COMMENT 'Retail revenue target, EUR excluding VAT: billed revenue and prepaid top-ups (KPI-EMP-RECEITA)',
    ACTIVE_CUSTOMERS_TARGET    NUMBER(12,0) COMMENT 'Customers with an active service at the month end (KPI-EMP-CLIENTES)',
    CUSTOMERS_ACQUIRED_TARGET  NUMBER(12,0) COMMENT 'Customers whose first service went live in the month (KPI-EMP-ENTRADAS)',
    CUSTOMERS_CHURNED_TARGET   NUMBER(12,0) COMMENT 'Customers whose last service ended in the month (KPI-EMP-SAIDAS)',
    MOBILE_SIMS_TARGET         NUMBER(12,0) COMMENT 'Prepaid and postpaid SIM cards at the month end, excluding M2M (KPI-EMP-SIM)',
    FIXED_BROADBAND_TARGET     NUMBER(12,0) COMMENT 'Fibre and ADSL accesses at the month end (KPI-EMP-BLF)',
    SERVICE_LEVEL_60S_TARGET   NUMBER(6,4)  COMMENT 'Calls answered within 60 seconds, as a decimal (KPI-EMP-NS60)',
    CELL_AVAILABILITY_TARGET   NUMBER(7,3)  COMMENT 'Mean availability of the radio cells, per cent (KPI-EMP-DISP)',
    COMPLAINTS_TARGET          NUMBER(12,0) COMMENT 'Written complaints filed in the month (KPI-EMP-RECLAMACOES)',
    CONSTRAINT PK_FCT_PLAN_MONTH PRIMARY KEY (MONTH_START) RELY
) COMMENT = 'The annual plan''s monthly targets for the company KPIs (SID Goals and their MetricMeasures)'
AS
WITH t AS (
    SELECT TO_DATE(LEFT(g.MEASURE_DATE_TIME, 10)) AS MONTH_START, md.ID AS KPI_CODE, TRY_TO_DOUBLE(mm.VALUE) AS TARGET,
           go.CREATION_DATE::DATE AS APPROVED_DATE
    FROM SID_CORE.COMMON.METRIC_MEASURE mm
    JOIN SID_CORE.COMMON.METRIC_DEF_MEASURE dm ON dm.METRIC_DEF_MEASURE_ID = mm.METRIC_DEF_MEASURE_ID
    JOIN SID_CORE.COMMON.METRIC_DEFINITION md ON md.METRIC_DEFINITION_ID = dm.METRIC_DEFINITION_ID AND md.ID LIKE 'KPI-EMP-%'
    JOIN SID_CORE.COMMON.METRIC_MEASURE_GROUP g ON g.METRIC_MEASURE_GROUP_ID = mm.METRIC_MEASURE_GROUP_ID
    JOIN SID_CORE.ENTERPRISE.GOAL go ON go.GOAL_ID = mm.ROOT_ENTITY_ID
)
SELECT MONTH_START, YEAR(MONTH_START), MIN(APPROVED_DATE),
       MAX(IFF(KPI_CODE = 'KPI-EMP-RECEITA', TARGET, NULL)),
       ROUND(MAX(IFF(KPI_CODE = 'KPI-EMP-CLIENTES', TARGET, NULL))),
       ROUND(MAX(IFF(KPI_CODE = 'KPI-EMP-ENTRADAS', TARGET, NULL))),
       ROUND(MAX(IFF(KPI_CODE = 'KPI-EMP-SAIDAS', TARGET, NULL))),
       ROUND(MAX(IFF(KPI_CODE = 'KPI-EMP-SIM', TARGET, NULL))),
       ROUND(MAX(IFF(KPI_CODE = 'KPI-EMP-BLF', TARGET, NULL))),
       -- the plan states the service level in per cent; SV_CARE's service_level_60s is a decimal
       MAX(IFF(KPI_CODE = 'KPI-EMP-NS60', TARGET, NULL)) / 100,
       MAX(IFF(KPI_CODE = 'KPI-EMP-DISP', TARGET, NULL)),
       ROUND(MAX(IFF(KPI_CODE = 'KPI-EMP-RECLAMACOES', TARGET, NULL)))
FROM t
GROUP BY 1, 2;

-- -----------------------------------------------------------------------------
-- FCT_SECURITY_INCIDENT: one row per security incident that is not a fraud case. The
-- category is the code on the security event that raised it; the notifications, the public
-- notice, the people told and the containment are steps of its history.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SECURITY_INCIDENT (
    INCIDENT_ID                 NUMBER(38,0)  NOT NULL COMMENT 'SID SecurityIncident ID',
    INCIDENT_NUMBER             VARCHAR       NOT NULL COMMENT 'Incident number, e.g. INC-SEG-2025-0079 (the security event''s ID)',
    CATEGORY_CODE               VARCHAR       NOT NULL COMMENT 'REDE, DDOS, PHISHING, ACESSO_INDEVIDO or DADOS_PESSOAIS',
    CATEGORY                    VARCHAR       NOT NULL COMMENT 'Perda de integridade da rede, Ataque DDoS, Campanha de phishing, Credential stuffing or Violação de dados pessoais',
    SUBTYPE                     VARCHAR       COMMENT 'What happened, e.g. Evento: tempestade Kristin, Smishing: falsa fatura em atraso',
    DETECTION_METHOD            VARCHAR       COMMENT 'How it was found, e.g. Alarmes da rede no centro de operações de rede',
    TARGET                      VARCHAR       COMMENT 'What was hit, e.g. Rede de acesso móvel e fixa na área afetada',
    SYNOPSIS                    VARCHAR       COMMENT 'One-line account of the incident',
    CAUSE                       VARCHAR       COMMENT 'Assessed cause, e.g. Fenómeno natural: tempestade, Erro humano',
    WEAKNESS                    VARCHAR       COMMENT 'Weakness that let it happen',
    ATTACK_VECTOR               VARCHAR       COMMENT 'Attacks: how the attack came in, e.g. SMS com ligação para sítio falso',
    IMPACT_TIER                 NUMBER(1,0)   COMMENT 'Losses of network integrity: impact tier 1 (I, most significant) to 6 (VI) of Regulamento 303/2019',
    IMPACT_TIER_LABEL           VARCHAR       COMMENT 'The tier as ANACOM writes it: I to VI',
    ACCESSES_AFFECTED           NUMBER(12,0)  COMMENT 'Network incidents and DDoS attacks: subscribers'' accesses affected',
    PEOPLE_AFFECTED             NUMBER(12,0)  COMMENT 'Personal data breaches: people whose data or account was exposed',
    IS_DATA_BREACH              BOOLEAN       NOT NULL COMMENT 'TRUE for a personal data breach (including accounts opened by credential stuffing)',
    OUTAGE_CREDITS_EUR          NUMBER(14,2)  COMMENT 'Network incidents caused by a real event: the outage credits on customers'' bills (Lei 16/2022 art. 129.º)',
    ACCESS_LEVEL                VARCHAR       COMMENT 'Access the incident gave to data, e.g. Sem acesso a dados (perda de disponibilidade)',
    AVAILABILITY_IMPACT         VARCHAR       COMMENT 'Nenhum, Baixo, Médio, Elevado or Crítico',
    CONFIDENTIALITY_IMPACT      VARCHAR       COMMENT 'Nenhum, Baixo, Médio or Elevado',
    INTEGRITY_IMPACT            VARCHAR       COMMENT 'Nenhum or Baixo',
    OVERALL_IMPACT              VARCHAR       COMMENT 'Overall impact: Baixo, Médio, Elevado or Crítico',
    STARTED_TS                  TIMESTAMP_NTZ COMMENT 'When it started',
    DETECTED_TS                 TIMESTAMP_NTZ NOT NULL COMMENT 'When it was detected',
    DETECTED_DATE               DATE          NOT NULL COMMENT 'Day it was detected',
    DETECTED_MONTH              DATE          COMMENT 'Month it was detected; NULL before the reporting calendar starts',
    NOTIFIED_TO                 VARCHAR       COMMENT 'Authority notified: ANACOM (network integrity) or CNPD (personal data); NULL when not notifiable',
    NOTIFIED_TS                 TIMESTAMP_NTZ COMMENT 'When the (initial) notification was sent',
    HOURS_TO_NOTIFY             NUMBER(8,2)   COMMENT 'Hours to the notification: from reaching the impact tier (ANACOM) or from detection (CNPD)',
    NOTIFICATION_DEADLINE_HOURS NUMBER(4,0)   COMMENT 'The deadline: 1 hour (ANACOM), 24 hours (CNPD, customer data) or 72 hours (CNPD, RGPD)',
    IS_NOTIFIED_LATE            BOOLEAN       COMMENT 'TRUE when the notification was sent after its deadline',
    HAS_PUBLIC_NOTICE           BOOLEAN       NOT NULL COMMENT 'TRUE when the public was informed on SnowTelco''s website (network tiers I to IV)',
    ARE_PEOPLE_INFORMED         BOOLEAN       NOT NULL COMMENT 'TRUE when the people affected were told of the breach',
    CONTAINED_TS                TIMESTAMP_NTZ COMMENT 'When it was contained: the end of significant impact, mitigation, the last domain removed or the breach contained',
    HOURS_TO_CONTAIN            NUMBER(10,2)  COMMENT 'Hours from detection to containment',
    CLOSED_TS                   TIMESTAMP_NTZ COMMENT 'When it was closed (network: the final report to ANACOM); NULL while open',
    DAYS_TO_CLOSE               NUMBER(7,1)   COMMENT 'Days from detection to closure',
    STATUS                      VARCHAR       NOT NULL COMMENT 'Fechado, Em investigação, Em curso or Aguarda notificação final',
    IS_OPEN                     BOOLEAN       NOT NULL COMMENT 'TRUE while not closed at the end of the data',
    CONSTRAINT PK_FCT_SECURITY_INCIDENT PRIMARY KEY (INCIDENT_ID) RELY
) COMMENT = 'Security incidents other than fraud (SecurityIncident): network integrity, DDoS, phishing, credential stuffing and personal data breaches, with impact and notifications'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), ev AS (
    -- The incident's own event, the one its category is on: since V5 an incident also holds the
    -- detections that raised it (edge IDS, mail gateway), whose description is their sensor.
    SELECT p.SECURITY_INCIDENT_ID, MIN_BY(e.ID, e.SECURITY_EVENT_ID) AS INCIDENT_NUMBER, MIN_BY(e.DESCRIPTION, e.SECURITY_EVENT_ID) AS CODE,
           MIN_BY(e.NAME, e.SECURITY_EVENT_ID) AS SUBTYPE, MIN_BY(a.LOG_DATA, e.SECURITY_EVENT_ID) AS LOG_DATA
    FROM SID_CORE.COMMON.SECURITY_EVENT_IS_PART_OF p
    JOIN SID_ANALYTICS.COMMON.SECURITY_EVENT e ON e.SECURITY_EVENT_ID = p.SECURITY_EVENT_ID
    LEFT JOIN SID_CORE.COMMON.ANOMALY_SECURITY_EVENT a ON a.ANOMALY_SECURITY_EVENT_ID = p.SECURITY_EVENT_ID
    WHERE e.DESCRIPTION IN ('REDE', 'DDOS', 'PHISHING', 'ACESSO_INDEVIDO', 'DADOS_PESSOAIS')
    GROUP BY 1
), imp AS (
    SELECT sa.SECURITY_INCIDENT_ID, sa.INCIDENT_CAUSE, sa.WEAKNESS_ALLOWING_INCIDENT_TO_OCCUR AS WEAKNESS, im.ACCESS_LEVEL,
           im.TOTAL_RESOURCES_AFFECTED, im.ENCOMPASSING_FINANCIAL_IMPACT, lv.AVAILABILITY, lv.CONFIDENTIALITY, lv.INTEGRITY, lv.OVERALL
    FROM SID_CORE.COMMON.SECURITY_INCIDENT_ASSESSMENT sa
    JOIN SID_CORE.ENGAGED_PARTY.SECURITY_INCIDENT_IMPACT im ON im.SECURITY_INCIDENT_ASSESSMENT_ID = sa.SECURITY_INCIDENT_ASSESSMENT_ID
    LEFT JOIN SID_CORE.ENGAGED_PARTY.SECURITY_INCIDENT_IMPACT_LEVEL lv ON lv.SECURITY_INCIDENT_ASSESSMENT_IMPACT_ID = im.SECURITY_INCIDENT_IMPACT_ID
), am AS (
    SELECT SECURITY_INCIDENT_ID, MIN(ATTACK_VECTOR) AS ATTACK_VECTOR FROM SID_CORE.COMMON.SECURITY_INCIDENT_ATTACK_METHOD GROUP BY 1
), h AS (
    -- The steps of the history that say when it became notifiable, was notified, told the public
    -- and the people affected, and was contained.
    SELECT SECURITY_INCIDENT_ID,
           MIN(IFF(DESCRIPTION LIKE 'Atinge o patamar%', DATE_TIME, NULL)) AS NOTIFIABLE_TS,
           MIN(IFF(DESCRIPTION LIKE 'Notificação inicial à ANACOM%' OR DESCRIPTION LIKE 'Notificação à CNPD%', DATE_TIME, NULL)) AS NOTIFIED_TS,
           MAX(IFF(DESCRIPTION LIKE 'Notificação inicial à ANACOM%', 'ANACOM', IFF(DESCRIPTION LIKE 'Notificação à CNPD%', 'CNPD', NULL))) AS NOTIFIED_TO,
           BOOLOR_AGG(DESCRIPTION LIKE 'Notificação à CNPD (RGPD%') AS IS_RGPD,
           BOOLOR_AGG((DESCRIPTION LIKE 'Notificação inicial à ANACOM%' OR DESCRIPTION LIKE 'Notificação à CNPD%') AND DESCRIPTION LIKE '%, fora do prazo') AS IS_LATE,
           BOOLOR_AGG(DESCRIPTION LIKE 'Informação ao público%') AS HAS_PUBLIC_NOTICE,
           BOOLOR_AGG(DESCRIPTION LIKE 'Titulares dos dados informados%') AS ARE_PEOPLE_INFORMED,
           MIN(IFF(DESCRIPTION LIKE 'Fim do impacto significativo%' OR DESCRIPTION LIKE 'Contenção:%' OR DESCRIPTION LIKE 'Tráfego desviado%'
                   OR DESCRIPTION LIKE 'Último domínio%' OR DESCRIPTION LIKE 'A MEO repõe%', DATE_TIME, NULL)) AS CONTAINED_TS
    FROM SID_CORE.COMMON.SECURITY_INCIDENT_HISTORY
    GROUP BY 1
), j AS (
    SELECT si.SECURITY_INCIDENT_ID, ev.INCIDENT_NUMBER, ev.CODE, ev.SUBTYPE, si.DETECTION_METHOD, si.TARGET_USED_AS, si.SYNOPSIS,
           imp.INCIDENT_CAUSE, imp.WEAKNESS, am.ATTACK_VECTOR,
           IFF(ev.CODE = 'REDE', REGEXP_SUBSTR(ev.LOG_DATA, 'patamar=([IV]+)', 1, 1, 'e', 1), NULL) AS TIER_LABEL,
           imp.TOTAL_RESOURCES_AFFECTED, imp.ENCOMPASSING_FINANCIAL_IMPACT, imp.ACCESS_LEVEL,
           imp.AVAILABILITY, imp.CONFIDENTIALITY, imp.INTEGRITY, imp.OVERALL,
           si.VALID_FOR_START_DATE_TIME AS STARTED_TS, si.INITIAL_DETECTION_DATE_TIME AS DETECTED_TS,
           h.NOTIFIABLE_TS, h.NOTIFIED_TS, h.NOTIFIED_TO, h.IS_RGPD, h.IS_LATE, h.HAS_PUBLIC_NOTICE, h.ARE_PEOPLE_INFORMED, h.CONTAINED_TS,
           si.VALID_FOR_END_DATE_TIME AS CLOSED_TS, si.STATUS
    FROM SID_ANALYTICS.COMMON.SECURITY_INCIDENT si
    JOIN ev ON ev.SECURITY_INCIDENT_ID = si.SECURITY_INCIDENT_ID
    LEFT JOIN imp ON imp.SECURITY_INCIDENT_ID = si.SECURITY_INCIDENT_ID
    LEFT JOIN am ON am.SECURITY_INCIDENT_ID = si.SECURITY_INCIDENT_ID
    LEFT JOIN h ON h.SECURITY_INCIDENT_ID = si.SECURITY_INCIDENT_ID
)
SELECT j.SECURITY_INCIDENT_ID, j.INCIDENT_NUMBER, j.CODE,
       CASE j.CODE WHEN 'REDE' THEN 'Perda de integridade da rede' WHEN 'DDOS' THEN 'Ataque DDoS' WHEN 'PHISHING' THEN 'Campanha de phishing'
                   WHEN 'ACESSO_INDEVIDO' THEN 'Credential stuffing' ELSE 'Violação de dados pessoais' END,
       j.SUBTYPE, j.DETECTION_METHOD, j.TARGET_USED_AS, j.SYNOPSIS, j.INCIDENT_CAUSE, j.WEAKNESS, j.ATTACK_VECTOR,
       DECODE(j.TIER_LABEL, 'I', 1, 'II', 2, 'III', 3, 'IV', 4, 'V', 5, 'VI', 6), j.TIER_LABEL,
       IFF(j.CODE IN ('REDE', 'DDOS'), j.TOTAL_RESOURCES_AFFECTED, NULL),
       IFF(j.CODE IN ('DADOS_PESSOAIS', 'ACESSO_INDEVIDO'), j.TOTAL_RESOURCES_AFFECTED, NULL),
       j.CODE = 'DADOS_PESSOAIS' OR (j.CODE = 'ACESSO_INDEVIDO' AND COALESCE(j.TOTAL_RESOURCES_AFFECTED, 0) > 0),
       j.ENCOMPASSING_FINANCIAL_IMPACT, j.ACCESS_LEVEL, j.AVAILABILITY, j.CONFIDENTIALITY, j.INTEGRITY, j.OVERALL,
       j.STARTED_TS, j.DETECTED_TS, j.DETECTED_TS::DATE,
       IFF(DATE_TRUNC(month, j.DETECTED_TS) >= cal.FIRST_MONTH, DATE_TRUNC(month, j.DETECTED_TS)::DATE, NULL),
       j.NOTIFIED_TO, j.NOTIFIED_TS,
       ROUND(DATEDIFF(minute, IFF(j.NOTIFIED_TO = 'ANACOM', j.NOTIFIABLE_TS, j.DETECTED_TS), j.NOTIFIED_TS) / 60, 2),
       CASE j.NOTIFIED_TO WHEN 'ANACOM' THEN 1 WHEN 'CNPD' THEN IFF(j.IS_RGPD, 72, 24) END,
       IFF(j.NOTIFIED_TO IS NULL, NULL, COALESCE(j.IS_LATE, FALSE)),
       COALESCE(j.HAS_PUBLIC_NOTICE, FALSE), COALESCE(j.ARE_PEOPLE_INFORMED, FALSE),
       j.CONTAINED_TS, ROUND(DATEDIFF(minute, j.DETECTED_TS, j.CONTAINED_TS) / 60, 2),
       j.CLOSED_TS, ROUND(DATEDIFF(minute, j.DETECTED_TS, j.CLOSED_TS) / 1440, 1),
       j.STATUS, j.CLOSED_TS IS NULL
FROM j CROSS JOIN cal;
