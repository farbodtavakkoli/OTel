-- =============================================================================
-- SV_RISK: SnowTelco's fraud cases, security incidents and RGPD consents on the SID-compliant model for
-- Cortex Analyst and BI. Every fraud case (SecurityIncident): subscription fraud with a stolen
-- identity, SIM swaps with forged documents and international revenue share fraud on premium-rate
-- numbers, with how it was detected, the customer involved, the fraud ticket and the
-- investigation; every other security incident (losses of network integrity notified to ANACOM,
-- DDoS attacks, phishing campaigns, credential stuffing and personal data breaches notified to
-- CNPD) with its impact and how fast it was notified and contained; every change the customers
-- made to their RGPD consents (given or withdrawn, for e-mail, SMS and telephone marketing and
-- for profiling, and where they made it); and every active customer's consents at each month end.
--
-- Every table relates to months by one path: fraud cases and security incidents by the month
-- they were detected, consent changes by the month they were made, and consent months by their
-- snapshot month (read those one month at a time). CREATE OR REPLACE ... COPY GRANTS keeps the grants across
-- runs (CREATE OR ALTER cannot set the SID tags on the logical tables).
-- =============================================================================
CREATE OR REPLACE SEMANTIC VIEW SID_ANALYTICS.SEMANTIC.SV_RISK
  TABLES (
    months AS SID_ANALYTICS.SEMANTIC.DIM_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('calendar', 'period', 'mês', 'período')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Reporting months (October 2024 onwards). Fraud cases and security incidents count in the month they were detected, consent changes in the month they were made, consents at the month''s end.',
    customers AS SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER PRIMARY KEY (CUSTOMER_ID)
      WITH SYNONYMS ('clientes', 'customer accounts')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerPartyRoles, Party')
      COMMENT = 'SID Customer party roles with segment, market, party type (person or organisation), brand and address.',
    fraud_cases AS SID_ANALYTICS.SEMANTIC.FCT_FRAUD_CASE PRIMARY KEY (CASE_ID)
      WITH SYNONYMS ('fraud', 'fraud incidents', 'fraude', 'casos de fraude')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Fraud cases (SecurityIncident) in the month they were detected: subscription fraud, SIM swaps and international revenue share fraud, with the trigger, detection, the customer involved, the fraud ticket and the investigation.',
    security_incidents AS SID_ANALYTICS.SEMANTIC.FCT_SECURITY_INCIDENT PRIMARY KEY (INCIDENT_ID)
      WITH SYNONYMS ('security incidents', 'cyber incidents', 'incidentes de segurança', 'violações de dados')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Security incidents other than fraud (SecurityIncident), in the month they were detected: losses of network integrity notified to ANACOM, DDoS attacks, phishing campaigns, credential stuffing and personal data breaches notified to CNPD, with impact, notification and containment.',
    consent_changes AS SID_ANALYTICS.SEMANTIC.FCT_CONSENT_CHANGE PRIMARY KEY (CHANGE_ID)
      WITH SYNONYMS ('consent changes', 'opt-outs', 'opt-ins', 'alterações de consentimento')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Agreement')
      COMMENT = 'Changes customers made to their RGPD consents after their first declaration, on the day they made them: purpose, given or withdrawn, and where (shop, App Snow, customer area, helpline, or an opt-out after a campaign).',
    consent_months AS SID_ANALYTICS.SEMANTIC.FCT_CONSENT_MONTH PRIMARY KEY (MONTH_START, CUSTOMER_ID)
      WITH SYNONYMS ('consents', 'marketing consents', 'RGPD', 'GDPR', 'consentimentos')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Every customer active at a month end with the RGPD consents they had then. A month-end snapshot: read one month at a time.'
  )
  RELATIONSHIPS (
    fraud_cases_to_months AS fraud_cases (DETECTED_MONTH) REFERENCES months,
    fraud_cases_to_customers AS fraud_cases (CUSTOMER_ID) REFERENCES customers,
    security_incidents_to_months AS security_incidents (DETECTED_MONTH) REFERENCES months,
    consent_changes_to_months AS consent_changes (CHANGE_MONTH) REFERENCES months,
    consent_changes_to_customers AS consent_changes (CUSTOMER_ID) REFERENCES customers,
    consent_months_to_months AS consent_months (MONTH_START) REFERENCES months,
    consent_months_to_customers AS consent_months (CUSTOMER_ID) REFERENCES customers
  )
  DIMENSIONS (
    months.month AS months.MONTH_START WITH SYNONYMS ('month start', 'mês') COMMENT = 'First day of the month',
    months.month_label AS months.MONTH_LABEL COMMENT = 'Month as YYYY-MM',
    months.quarter AS months.QUARTER WITH SYNONYMS ('trimestre') COMMENT = 'Quarter as YYYYQn, e.g. 2025Q1',
    months.year AS months.YEAR WITH SYNONYMS ('ano'),
    months.is_complete_month AS months.IS_COMPLETE COMMENT = 'FALSE for the current, partial month (November 2026, to the 23rd)',

    customers.customer_number AS customers.CUSTOMER_NUMBER COMMENT = 'Customer number',
    customers.segment AS customers.SEGMENT WITH SYNONYMS ('customer segment', 'segmento')
      COMMENT = 'Residencial - pacotes fixos, Residencial - móvel pós-pago, Residencial - pré-pago, Empresários em nome individual e micro empresas, Pequenas e médias empresas, Grandes empresas, Setor público',
    customers.segment_code AS customers.SEGMENT_CODE COMMENT = 'RES_BUNDLE, RES_MOBILE, RES_PREPAID, SOHO, SME, CORP or PUB',
    customers.market AS customers.MARKET WITH SYNONYMS ('mercado') COMMENT = 'Residencial or Empresarial',
    customers.customer_brand AS customers.BRAND WITH SYNONYMS ('brand', 'marca') COMMENT = 'SnowTelco or Floco',
    customers.customer_district AS customers.DISTRICT WITH SYNONYMS ('distrito do cliente') COMMENT = 'District of the customer''s address',

    fraud_cases.case_number AS fraud_cases.CASE_NUMBER COMMENT = 'Number of the security event that started the case, e.g. SE-123',
    fraud_cases.fraud_type AS fraud_cases.FRAUD_TYPE WITH SYNONYMS ('type of fraud', 'tipo de fraude')
      COMMENT = 'Fraude de subscrição (an account opened with a stolen identity), Troca fraudulenta de cartão SIM (SIM swap) or Fraude de tarifação internacional (international revenue share fraud, IRSF)',
    fraud_cases.fraud_type_code AS fraud_cases.FRAUD_TYPE_CODE COMMENT = 'SUBSCRIPTION, SIM_SWAP or IRSF',
    fraud_cases.trigger_event AS fraud_cases.TRIGGER_EVENT COMMENT = 'What raised the case, e.g. Pedido de 2.ª via de cartão SIM com documento falsificado',
    fraud_cases.detection_method AS fraud_cases.DETECTION_METHOD WITH SYNONYMS ('how it was detected', 'deteção')
      COMMENT = 'Reclamação do cliente (perda de serviço), Sistema de gestão de fraude (regra de destinos premium) or Análise de cobranças (faturas por pagar)',
    fraud_cases.fraud_target AS fraud_cases.TARGET COMMENT = 'What was targeted: Cartão SIM, Linha móvel empresarial or Identidade do titular',
    fraud_cases.party_role AS fraud_cases.PARTY_ROLE COMMENT = 'Vítima (victim) or Titular suspeito (identidade usurpada), for the account opened with a stolen identity',
    fraud_cases.fraud_ticket_number AS fraud_cases.TICKET_NUMBER COMMENT = 'Fraud trouble ticket of the case (one per customer; the ticket is in SV_CARE)',
    fraud_cases.detected_at AS fraud_cases.DETECTED_TS COMMENT = 'When the fraud was detected, Lisbon time',
    fraud_cases.detected_date AS fraud_cases.DETECTED_DATE COMMENT = 'Day the fraud was detected',
    fraud_cases.fraud_status AS fraud_cases.STATUS COMMENT = 'Fechado (closed) or Em investigação (under investigation at the end of the data)',
    fraud_cases.is_case_open AS fraud_cases.IS_OPEN COMMENT = 'TRUE while under investigation at the end of the data',

    security_incidents.incident_number AS security_incidents.INCIDENT_NUMBER COMMENT = 'Incident number, e.g. INC-SEG-2025-0079',
    security_incidents.incident_category AS security_incidents.CATEGORY WITH SYNONYMS ('kind of incident', 'tipo de incidente')
      COMMENT = 'Perda de integridade da rede, Ataque DDoS, Campanha de phishing, Credential stuffing or Violação de dados pessoais',
    security_incidents.incident_category_code AS security_incidents.CATEGORY_CODE COMMENT = 'REDE, DDOS, PHISHING, ACESSO_INDEVIDO or DADOS_PESSOAIS',
    security_incidents.incident_subtype AS security_incidents.SUBTYPE
      COMMENT = 'What happened, e.g. Evento: tempestade Kristin, Falha de um site, Ataque a cliente, Smishing: falsa fatura em atraso, Erro humano: fatura ou carta enviada a outro cliente',
    security_incidents.incident_detection_method AS security_incidents.DETECTION_METHOD COMMENT = 'How it was found, e.g. Regras de deteção de bots da firewall aplicacional (WAF)',
    security_incidents.incident_target AS security_incidents.TARGET COMMENT = 'What was hit, e.g. Área de cliente e App Snow, Dados pessoais de clientes',
    security_incidents.incident_cause AS security_incidents.CAUSE WITH SYNONYMS ('root cause', 'causa')
      COMMENT = 'Assessed cause, e.g. Fenómeno natural: tempestade, Falha de terceiros: corte geral do fornecimento de energia elétrica, Erro humano, Engenharia social (phishing)',
    security_incidents.attack_vector AS security_incidents.ATTACK_VECTOR COMMENT = 'Attacks: how the attack came in, e.g. SMS com ligação para sítio falso',
    security_incidents.impact_tier AS security_incidents.IMPACT_TIER_LABEL WITH SYNONYMS ('patamar de impacto')
      COMMENT = 'Losses of network integrity: impact tier I (500,000+ accesses) to VI (1,000+ accesses for 8 hours) of Regulamento 303/2019',
    security_incidents.impact_tier_order AS security_incidents.IMPACT_TIER COMMENT = '1 (tier I, most significant) to 6 (tier VI)',
    security_incidents.overall_impact AS security_incidents.OVERALL_IMPACT COMMENT = 'Baixo, Médio, Elevado or Crítico',
    security_incidents.availability_impact AS security_incidents.AVAILABILITY_IMPACT COMMENT = 'Nenhum, Baixo, Médio, Elevado or Crítico',
    security_incidents.confidentiality_impact AS security_incidents.CONFIDENTIALITY_IMPACT COMMENT = 'Nenhum, Baixo, Médio or Elevado',
    security_incidents.notified_to AS security_incidents.NOTIFIED_TO WITH SYNONYMS ('authority', 'regulator notified')
      COMMENT = 'ANACOM (losses of network integrity, Regulamento 303/2019) or CNPD (personal data breaches); NULL when nothing had to be notified',
    security_incidents.is_notified_late AS security_incidents.IS_NOTIFIED_LATE COMMENT = 'TRUE when the notification was sent after its deadline (1 hour to ANACOM; 24 hours to CNPD for customer data, 72 under the RGPD)',
    security_incidents.has_public_notice AS security_incidents.HAS_PUBLIC_NOTICE COMMENT = 'TRUE when the public was informed on SnowTelco''s website (network tiers I to IV)',
    security_incidents.is_data_breach AS security_incidents.IS_DATA_BREACH COMMENT = 'TRUE for a personal data breach, including accounts opened by credential stuffing',
    security_incidents.incident_status AS security_incidents.STATUS COMMENT = 'Fechado, Em investigação, Em curso or Aguarda notificação final',
    security_incidents.is_incident_open AS security_incidents.IS_OPEN COMMENT = 'TRUE while not closed at the end of the data',
    security_incidents.incident_detected_date AS security_incidents.DETECTED_DATE COMMENT = 'Day the incident was detected',
    security_incidents.notified_date AS security_incidents.NOTIFIED_TS::DATE COMMENT = 'Day the (initial) notification was sent to ANACOM or CNPD',
    security_incidents.notified_year AS YEAR(security_incidents.NOTIFIED_TS)
      COMMENT = 'Year the notification was sent, as the regulators count them (an incident detected late in December can be notified in January)',

    consent_changes.purpose AS consent_changes.PURPOSE WITH SYNONYMS ('consent purpose', 'finalidade')
      COMMENT = 'Marketing por e-mail, Marketing por SMS, Marketing por telefone or Definição de perfis (profiling)',
    consent_changes.purpose_code AS consent_changes.PURPOSE_CODE COMMENT = 'RGPD-MKT_EMAIL, RGPD-MKT_SMS, RGPD-MKT_TELEFONE or RGPD-PERFIS',
    consent_changes.change_type AS consent_changes.CHANGE_TYPE COMMENT = 'Consentimento (given) or Retirada de consentimento (withdrawn)',
    consent_changes.is_consent_given AS consent_changes.IS_GIVEN COMMENT = 'TRUE when consent was given, FALSE when withdrawn',
    consent_changes.consent_source AS consent_changes.SOURCE WITH SYNONYMS ('where', 'channel', 'canal')
      COMMENT = 'Loja, App Snow, Área de cliente, Linha de apoio, or Pedido de remoção após campanha N (E-mail, SMS or Telefone)',
    consent_changes.is_campaign_opt_out AS consent_changes.IS_CAMPAIGN_OPT_OUT COMMENT = 'TRUE for an opt-out sent in reply to a campaign (unsubscribe link, STOP reply or do-not-call)',
    consent_changes.consent_channel AS IFF(consent_changes.IS_CAMPAIGN_OPT_OUT, 'Resposta a uma campanha', consent_changes.SOURCE)
      WITH SYNONYMS ('consent channel', 'canal do consentimento')
      COMMENT = 'Where the change was made, with every campaign opt-out together: Loja, App Snow, Área de cliente, Linha de apoio or Resposta a uma campanha',
    consent_changes.change_date AS consent_changes.CHANGE_DATE COMMENT = 'Day of the change',
    consent_changes.is_current_choice AS consent_changes.IS_CURRENT COMMENT = 'TRUE when it is still the customer''s choice at the end of the data'
  )
  METRICS (
    fraud_cases.fraud_case_count AS COUNT(fraud_cases.CASE_ID) WITH SYNONYMS ('fraud cases', 'number of frauds', 'casos de fraude') COMMENT = 'Fraud cases detected',
    fraud_cases.subscription_fraud_cases AS COUNT_IF(fraud_cases.FRAUD_TYPE_CODE = 'SUBSCRIPTION') COMMENT = 'Accounts opened with a stolen identity',
    fraud_cases.sim_swap_cases AS COUNT_IF(fraud_cases.FRAUD_TYPE_CODE = 'SIM_SWAP') WITH SYNONYMS ('SIM swaps') COMMENT = 'SIM cards swapped with forged documents',
    fraud_cases.irsf_cases AS COUNT_IF(fraud_cases.FRAUD_TYPE_CODE = 'IRSF') WITH SYNONYMS ('premium-rate fraud', 'IRSF') COMMENT = 'Lines used for international revenue share fraud (premium-rate calls)',
    fraud_cases.open_fraud_cases AS COUNT_IF(fraud_cases.IS_OPEN) COMMENT = 'Cases still under investigation at the end of the data',
    fraud_cases.closed_fraud_cases AS COUNT_IF(NOT fraud_cases.IS_OPEN) COMMENT = 'Cases closed',
    fraud_cases.avg_days_to_close AS AVG(fraud_cases.DAYS_TO_CLOSE) COMMENT = 'Mean days from detection to closing the case, over closed cases',
    fraud_cases.fraud_customers AS COUNT(DISTINCT fraud_cases.CUSTOMER_ID) COMMENT = 'Customers involved in the cases',

    security_incidents.security_incident_count AS COUNT(security_incidents.INCIDENT_ID) WITH SYNONYMS ('security incidents', 'incidentes de segurança')
      COMMENT = 'Security incidents detected, fraud cases excluded',
    security_incidents.network_integrity_incidents AS COUNT_IF(security_incidents.CATEGORY_CODE = 'REDE')
      WITH SYNONYMS ('notifiable network incidents', 'losses of integrity') COMMENT = 'Losses of network integrity at an impact tier, each notified to ANACOM',
    security_incidents.public_network_incidents AS COUNT_IF(security_incidents.HAS_PUBLIC_NOTICE) COMMENT = 'Network incidents the public was informed of (tiers I to IV)',
    security_incidents.ddos_attacks AS COUNT_IF(security_incidents.CATEGORY_CODE = 'DDOS') WITH SYNONYMS ('DDoS') COMMENT = 'DDoS attacks handled as incidents',
    security_incidents.phishing_campaigns AS COUNT_IF(security_incidents.CATEGORY_CODE = 'PHISHING') WITH SYNONYMS ('smishing') COMMENT = 'Phishing and smishing campaigns using the SnowTelco brand',
    security_incidents.credential_stuffing_attacks AS COUNT_IF(security_incidents.CATEGORY_CODE = 'ACESSO_INDEVIDO') COMMENT = 'Credential-stuffing attacks on the customer area and the App Snow',
    security_incidents.data_breaches AS COUNT_IF(security_incidents.IS_DATA_BREACH) WITH SYNONYMS ('personal data breaches', 'violações de dados pessoais')
      COMMENT = 'Personal data breaches, accounts opened by credential stuffing included',
    security_incidents.incidents_notified AS COUNT_IF(security_incidents.NOTIFIED_TO IS NOT NULL) COMMENT = 'Incidents notified to ANACOM or CNPD',
    security_incidents.anacom_notifications AS COUNT_IF(security_incidents.NOTIFIED_TO = 'ANACOM') COMMENT = 'Incidents notified to ANACOM',
    security_incidents.cnpd_notifications AS COUNT_IF(security_incidents.NOTIFIED_TO = 'CNPD') COMMENT = 'Personal data breaches notified to CNPD',
    security_incidents.late_notifications AS COUNT_IF(security_incidents.IS_NOTIFIED_LATE) COMMENT = 'Notifications sent after their deadline',
    security_incidents.notified_on_time_rate AS COUNT_IF(NOT security_incidents.IS_NOTIFIED_LATE) / NULLIF(COUNT_IF(security_incidents.NOTIFIED_TO IS NOT NULL), 0)
      COMMENT = 'Notifications sent by their deadline over all notifications, as a decimal',
    security_incidents.avg_hours_to_notify AS AVG(security_incidents.HOURS_TO_NOTIFY)
      COMMENT = 'Mean hours to the notification: from reaching the impact tier (ANACOM) or from detection (CNPD)',
    security_incidents.avg_hours_to_contain AS AVG(security_incidents.HOURS_TO_CONTAIN) COMMENT = 'Mean hours from detection to containment',
    security_incidents.accesses_affected AS SUM(security_incidents.ACCESSES_AFFECTED) COMMENT = 'Subscribers'' accesses affected by network incidents and DDoS attacks',
    security_incidents.people_affected AS SUM(security_incidents.PEOPLE_AFFECTED) COMMENT = 'People whose data or account a breach exposed',
    security_incidents.breaches_people_informed AS COUNT_IF(security_incidents.ARE_PEOPLE_INFORMED) COMMENT = 'Breaches after which the people affected were told',
    security_incidents.incident_outage_credits AS SUM(security_incidents.OUTAGE_CREDITS_EUR)
      COMMENT = 'Outage credits on customers'' bills for the network incidents real events caused (Lei 16/2022 art. 129.º), EUR excluding VAT',
    security_incidents.open_security_incidents AS COUNT_IF(security_incidents.IS_OPEN) COMMENT = 'Incidents not closed at the end of the data',
    security_incidents.avg_days_to_close_incident AS AVG(security_incidents.DAYS_TO_CLOSE) COMMENT = 'Mean days from detection to closing, over closed incidents',

    consent_changes.consent_change_count AS COUNT(consent_changes.CHANGE_ID) COMMENT = 'Consent changes made',
    consent_changes.consents_given AS COUNT_IF(consent_changes.IS_GIVEN) WITH SYNONYMS ('opt-ins') COMMENT = 'Consents given',
    consent_changes.consents_withdrawn AS COUNT_IF(NOT consent_changes.IS_GIVEN) WITH SYNONYMS ('opt-outs', 'withdrawals', 'consentimentos retirados') COMMENT = 'Consents withdrawn',
    consent_changes.campaign_opt_outs AS COUNT_IF(consent_changes.IS_CAMPAIGN_OPT_OUT) COMMENT = 'Opt-outs sent in reply to a campaign',
    consent_changes.customers_changing_consent AS COUNT(DISTINCT consent_changes.CUSTOMER_ID) COMMENT = 'Customers who changed a consent',

    consent_months.consent_base AS COUNT(consent_months.CUSTOMER_ID) COMMENT = 'Customers active at the month end; read one month at a time',
    consent_months.email_consents AS COUNT_IF(consent_months.HAS_EMAIL_CONSENT) COMMENT = 'Active customers consenting to e-mail marketing at the month end',
    consent_months.sms_consents AS COUNT_IF(consent_months.HAS_SMS_CONSENT) COMMENT = 'Active customers consenting to SMS marketing at the month end',
    consent_months.phone_consents AS COUNT_IF(consent_months.HAS_PHONE_CONSENT) COMMENT = 'Active customers consenting to telephone marketing at the month end',
    consent_months.profiling_consents AS COUNT_IF(consent_months.HAS_PROFILING_CONSENT) COMMENT = 'Active customers consenting to profiling at the month end',
    consent_months.marketing_consents AS COUNT_IF(consent_months.HAS_ANY_MARKETING) COMMENT = 'Active customers consenting to marketing in at least one channel at the month end',
    consent_months.email_consent_share AS COUNT_IF(consent_months.HAS_EMAIL_CONSENT) / NULLIF(COUNT(consent_months.CUSTOMER_ID), 0)
      WITH SYNONYMS ('e-mail opt-in rate') COMMENT = 'Share of active customers consenting to e-mail marketing at the month end, as a decimal',
    consent_months.sms_consent_share AS COUNT_IF(consent_months.HAS_SMS_CONSENT) / NULLIF(COUNT(consent_months.CUSTOMER_ID), 0)
      COMMENT = 'Share of active customers consenting to SMS marketing at the month end, as a decimal',
    consent_months.phone_consent_share AS COUNT_IF(consent_months.HAS_PHONE_CONSENT) / NULLIF(COUNT(consent_months.CUSTOMER_ID), 0)
      COMMENT = 'Share of active customers consenting to telephone marketing at the month end, as a decimal',
    consent_months.profiling_consent_share AS COUNT_IF(consent_months.HAS_PROFILING_CONSENT) / NULLIF(COUNT(consent_months.CUSTOMER_ID), 0)
      COMMENT = 'Share of active customers consenting to profiling at the month end, as a decimal',
    consent_months.marketing_consent_share AS COUNT_IF(consent_months.HAS_ANY_MARKETING) / NULLIF(COUNT(consent_months.CUSTOMER_ID), 0)
      WITH SYNONYMS ('marketable customers', 'contactáveis') COMMENT = 'Share of active customers consenting to marketing in at least one channel at the month end, as a decimal'
  )
  COMMENT = 'SnowTelco fraud cases, security incidents and RGPD consents on a SID-compliant model: subscription fraud, SIM swaps and international revenue share fraud with their detection and investigation; losses of network integrity, DDoS, phishing, credential stuffing and personal data breaches with their impact and notifications; every consent change, and the consents of every active customer at each month end.'
  AI_SQL_GENERATION 'Text values are in Portuguese: fraud_type ''Fraude de subscrição'', ''Troca fraudulenta de cartão SIM'' (SIM swap) or ''Fraude de tarifação internacional'' (IRSF), with fraud_type_code ''SUBSCRIPTION'', ''SIM_SWAP'' or ''IRSF''; fraud_status ''Fechado'' or ''Em investigação''; purpose ''Marketing por e-mail'', ''Marketing por SMS'', ''Marketing por telefone'' or ''Definição de perfis''; change_type ''Consentimento'' (given) or ''Retirada de consentimento'' (withdrawn); consent_source ''Loja'', ''App Snow'', ''Área de cliente'', ''Linha de apoio'' or ''Pedido de remoção após campanha N (E-mail)'' (also SMS and Telefone); consent_channel puts every campaign opt-out together as ''Resposta a uma campanha''. Fraud came in waves: subscription frauds from September to December 2025, SIM swaps with forged documents from 9 to 15 March 2026, and premium-rate (IRSF) fraud on 21 November 2026, in the partial month, so leave months.is_complete_month out of fraud questions unless they ask for complete months. avg_days_to_close is over closed cases. Security incidents: incident_category ''Perda de integridade da rede'', ''Ataque DDoS'', ''Campanha de phishing'', ''Credential stuffing'' or ''Violação de dados pessoais''; notified_to ''ANACOM'' or ''CNPD''; impact_tier ''I'' to ''VI'' (order by impact_tier_order); incident_status ''Fechado'', ''Em investigação'', ''Em curso'' or ''Aguarda notificação final''. Losses of network integrity are the outages at an impact tier of Regulamento 303/2019 (storms, fires, the 28 April 2025 blackout and long single-site outages), each notified to ANACOM within 1 hour of reaching its tier; months follow the day an incident was detected, so count notifications in a year by notified_year, as ANACOM and CNPD do; personal data breaches are notified to CNPD within 24 hours (customer data, Lei 41/2004) or 72 hours (staff data, RGPD). consent_months is a month-end snapshot of every active customer: read its counts and shares one month at a time, never sum them over months; the shares are over the customers active at that month end. consent_changes count each change after the customer''s first declaration (at sign-up, or the 2018 RGPD renewal), on the day it was made. Return shares and rates as decimals.'
  AI_QUESTION_CATEGORIZATION 'This view covers fraud cases (accounts opened with a stolen identity, SIM swaps with forged documents, international revenue share fraud on premium-rate numbers) with how they were detected, the customers involved and the investigations, and the customers'' RGPD consents for e-mail, SMS and telephone marketing and for profiling: every change (given or withdrawn, and where) and the share of active customers consenting at each month end. The fraud trouble tickets are in SV_CARE, failed sign-ins and account lockouts in SV_DIGITAL, and the customers'' current consents also in SV_CUSTOMER_BASE. Security incidents other than fraud (network integrity, DDoS, phishing, credential stuffing, personal data breaches) and their notifications to ANACOM and CNPD are here too; the network outages behind them, cell by cell, are in SV_NETWORK. The campaign contacts that opt-outs reply to are in SV_SALES.'
  AI_VERIFIED_QUERIES (
    vq_fraud_by_type AS (
      QUESTION 'How many fraud cases did we have by type, and how long did the investigations take?'
      VERIFIED_AT 1796169600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_RISK METRICS fraud_cases.fraud_case_count, fraud_cases.open_fraud_cases, fraud_cases.avg_days_to_close, fraud_cases.fraud_customers DIMENSIONS fraud_cases.fraud_type) ORDER BY fraud_case_count DESC'
    ),
    vq_fraud_by_month AS (
      QUESTION 'How many fraud cases were detected each month, by type?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_RISK METRICS fraud_cases.fraud_case_count DIMENSIONS months.month_label, fraud_cases.fraud_type) ORDER BY month_label'
    ),
    vq_fraud_detection AS (
      QUESTION 'How were the fraud cases detected, and what did they target?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_RISK METRICS fraud_cases.fraud_case_count DIMENSIONS fraud_cases.detection_method, fraud_cases.fraud_target) ORDER BY fraud_case_count DESC'
    ),
    vq_security_by_category AS (
      QUESTION 'How many security incidents of each kind did we have in 2025, and how many were notified to the authorities?'
      VERIFIED_AT 1796256000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_RISK METRICS security_incidents.security_incident_count, security_incidents.incidents_notified, security_incidents.late_notifications DIMENSIONS security_incidents.incident_category WHERE months.year = 2025) ORDER BY security_incident_count DESC'
    ),
    vq_network_incidents_by_tier AS (
      QUESTION 'Which losses of network integrity were notified to ANACOM in 2025, at which impact tier?'
      VERIFIED_AT 1796256000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_RISK METRICS security_incidents.network_integrity_incidents, security_incidents.accesses_affected, security_incidents.avg_hours_to_notify DIMENSIONS security_incidents.impact_tier_order, security_incidents.impact_tier WHERE months.year = 2025 AND security_incidents.incident_category_code = ''REDE'') ORDER BY impact_tier_order'
    ),
    vq_breach_notifications AS (
      QUESTION 'How fast were personal data breaches notified to CNPD each year, and how many people did they affect?'
      VERIFIED_AT 1796256000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_RISK METRICS security_incidents.cnpd_notifications, security_incidents.avg_hours_to_notify, security_incidents.notified_on_time_rate, security_incidents.people_affected DIMENSIONS months.year WHERE security_incidents.is_data_breach = TRUE) ORDER BY year'
    ),
    vq_consent_shares AS (
      QUESTION 'What share of our active customers consented to e-mail, SMS and telephone marketing and to profiling at the end of October 2026?'
      VERIFIED_AT 1796169600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_RISK METRICS consent_months.consent_base, consent_months.email_consent_share, consent_months.sms_consent_share, consent_months.phone_consent_share, consent_months.profiling_consent_share WHERE months.month = ''2026-10-01'')'
    ),
    vq_consent_shares_by_segment AS (
      QUESTION 'How do marketing consents differ between customer segments at the end of October 2026?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_RISK METRICS consent_months.consent_base, consent_months.marketing_consent_share, consent_months.email_consent_share, consent_months.sms_consent_share DIMENSIONS customers.segment WHERE months.month = ''2026-10-01'') ORDER BY consent_base DESC'
    ),
    vq_withdrawals_by_source AS (
      QUESTION 'Where did customers withdraw their marketing consents in 2025, and for which purpose?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_RISK METRICS consent_changes.consents_withdrawn DIMENSIONS consent_changes.consent_source, consent_changes.purpose WHERE months.year = 2025 AND consent_changes.is_consent_given = FALSE) ORDER BY consents_withdrawn DESC'
    )
  )
  COPY GRANTS;
