-- =============================================================================
-- SV_ASSURANCE: SnowTelco's service assurance on the SID-compliant model for Cortex Analyst and BI.
-- The business SLAs and how every month measured against them (availability, incidents,
-- restore times, breaches, notices, força maior), the KPI threshold rules and every value
-- that crossed one with the NOC alerts raised, the intents that state the objectives (TM
-- Forum Intent Ontology v3, TR290 v3.8: one per SLA tier, per daily KPI rule set and per
-- capacity alert) with their reports and condition reports, and the service credits paid for
-- outages (Lei 16/2022, art. 129.º) and missed SLAs, each outage credit with its problem.
-- The incidents follow each service problem from outage to resolution (2b_incidents.sql):
-- root cause, the customers behind it, the contacts and tickets it raised, credits, repair.
--
-- Every table relates to months by one path: condition reports reach months and intents
-- through their report, SLA months reach customers through their SLA. Crossings and
-- condition reports share the threshold rules. Intents carry their parent and a
-- remediation's work order as attributes, not relationships.
-- CREATE OR REPLACE ... COPY GRANTS keeps the grants across runs (CREATE OR ALTER
-- cannot set the SID tags on the logical tables).
-- =============================================================================
CREATE OR REPLACE SEMANTIC VIEW SID_ANALYTICS.SEMANTIC.SV_ASSURANCE
  TABLES (
    months AS SID_ANALYTICS.SEMANTIC.DIM_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('calendar', 'period', 'mês', 'período')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Reporting months (October 2024 onwards). SLA months and crossings count in the month measured, intent reports in the month they are about, service credits in the month they compensate.',
    customers AS SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER PRIMARY KEY (CUSTOMER_ID)
      WITH SYNONYMS ('clientes', 'customer accounts')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerPartyRoles, Party')
      COMMENT = 'SID Customer party roles with segment, market, party type (person or organisation), brand and address.',
    slas AS SID_ANALYTICS.SEMANTIC.DIM_SLA PRIMARY KEY (SLA_ID)
      WITH SYNONYMS ('service level agreements', 'SLAs', 'acordos de nível de serviço')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerServiceLevelAgreement')
      COMMENT = 'Business SLAs on fibre accesses: Ouro (corporate and public sector, 99.9% a month, 4 h restore) and Prata (SMEs, 99.5%, 8 h); the largest companies and the municipalities that buy by tender negotiate their own restore time and credits.',
    sla_months AS SID_ANALYTICS.SEMANTIC.FCT_SLA_MONTH PRIMARY KEY (SLA_MONTH_ID)
      WITH SYNONYMS ('SLA performance', 'SLA reports', 'desempenho mensal do SLA')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Performance')
      COMMENT = 'One row per SLA and month: availability, incidents and restore times against the objectives, breaches, breach notices and força maior.',
    threshold_rules AS SID_ANALYTICS.SEMANTIC.DIM_THRESHOLD_RULE PRIMARY KEY (THRESHOLD_RULE_ID)
      WITH SYNONYMS ('KPI thresholds', 'threshold rules', 'limiares', 'regras de limiar')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Performance')
      COMMENT = 'The KPI threshold rules: KPI, period, radio layer, severity, limit, allowed crossings and what a crossing triggers.',
    crossings AS SID_ANALYTICS.SEMANTIC.FCT_THRESHOLD_CROSSING PRIMARY KEY (CROSSING_ID)
      WITH SYNONYMS ('threshold crossings', 'threshold violations', 'TCAs', 'violações de limiar')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Performance')
      COMMENT = 'Every daily (or blackout hourly) KPI value that crossed a threshold rule, under the most severe rule crossed, with the member measured and the NOC alert it raised.',
    intents AS SID_ANALYTICS.SEMANTIC.DIM_INTENT PRIMARY KEY (INTENT_ID)
      WITH SYNONYMS ('intents', 'objectives', 'intenções', 'intent-based assurance')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Intent')
      COMMENT = 'Intents in the TM Forum Intent Ontology (TR290): one per SLA tier, one per daily KPI threshold rule set and one capacity remediation per capacity alert, with owner, handler, state and targets.',
    intent_reports AS SID_ANALYTICS.SEMANTIC.FCT_INTENT_REPORT PRIMARY KEY (REPORT_ID)
      WITH SYNONYMS ('intent reports', 'relatórios de intenção')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Intent')
      COMMENT = 'Intent reports: acceptance, the monthly evaluations, a remediation''s go-live and its check 30 days later, each compliant or degraded.',
    intent_conditions AS SID_ANALYTICS.SEMANTIC.FCT_INTENT_CONDITION PRIMARY KEY (REPORT_ID, CONDITION_KEY)
      WITH SYNONYMS ('condition reports', 'expectation results', 'condições')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Intent')
      COMMENT = 'The conditions each intent report evaluated: met or not, members evaluated and affected, crossings, compliant share, worst value, reason.',
    credits AS SID_ANALYTICS.SEMANTIC.FCT_SERVICE_CREDIT PRIMARY KEY (CREDIT_ID)
      WITH SYNONYMS ('service credits', 'outage credits', 'compensations', 'créditos', 'compensações')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'AppliedCustomerBillingRate')
      COMMENT = 'Credits on bills for more than 24 h without service in a month (Lei 16/2022, art. 129.º), with the service problem behind them, and for missed business SLAs.',
    incidents AS SID_ANALYTICS.SEMANTIC.FCT_INCIDENT PRIMARY KEY (PROBLEM_ID)
      WITH SYNONYMS ('outages', 'service problems', 'network incidents', 'incidentes', 'avarias de rede')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'SERVICE', SID_CORE.GOVERNANCE.SID_ABE = 'ServiceProblem')
      COMMENT = 'Every service problem from outage to resolution: a radio site out of service or a cut of the fixed network, its root cause, the accesses and customers behind it, the contacts and tickets it raised with the minutes from detection, the credits it cost and the repair.',
    incident_customers AS SID_ANALYTICS.SEMANTIC.FCT_INCIDENT_CUSTOMER PRIMARY KEY (PROBLEM_ID, CUSTOMER_ID)
      WITH SYNONYMS ('affected customers', 'customers behind an outage', 'clientes afetados')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerProblem, ServiceProblem')
      COMMENT = 'Customers behind each service problem: traced on the fibre plant behind the cut cables, the customers of the services SID records it hitting (a radio site''s mobile lines, MEO''s copper accesses), and those who reported it or were credited; with their first contact about it and their credit.'
  )
  RELATIONSHIPS (
    slas_to_customers AS slas (CUSTOMER_ID) REFERENCES customers,
    sla_months_to_slas AS sla_months (SLA_ID) REFERENCES slas,
    sla_months_to_months AS sla_months (MONTH_START) REFERENCES months,
    crossings_to_rules AS crossings (THRESHOLD_RULE_ID) REFERENCES threshold_rules,
    crossings_to_months AS crossings (MONTH_START) REFERENCES months,
    intent_reports_to_intents AS intent_reports (INTENT_ID) REFERENCES intents,
    intent_reports_to_months AS intent_reports (PERIOD_MONTH) REFERENCES months,
    intent_conditions_to_reports AS intent_conditions (REPORT_ID) REFERENCES intent_reports,
    intent_conditions_to_rules AS intent_conditions (THRESHOLD_RULE_ID) REFERENCES threshold_rules,
    credits_to_customers AS credits (CUSTOMER_ID) REFERENCES customers,
    credits_to_months AS credits (CREDITED_MONTH) REFERENCES months,
    incidents_to_months AS incidents (RAISED_MONTH) REFERENCES months,
    incident_customers_to_incidents AS incident_customers (PROBLEM_ID) REFERENCES incidents,
    incident_customers_to_customers AS incident_customers (CUSTOMER_ID) REFERENCES customers
  )
  FACTS (
    sla_months.month_availability AS sla_months.AVAILABILITY_PCT COMMENT = 'Monthly availability of the access, força maior excluded (%)',
    sla_months.month_down_minutes AS sla_months.DOWN_MINUTES COMMENT = 'Minutes of unavailability SnowTelco answers for',
    crossings.crossing_value AS crossings.MEASURED_VALUE COMMENT = 'Value that crossed the rule, in the KPI''s unit',
    intent_conditions.condition_members AS intent_conditions.MEMBERS COMMENT = 'Members the condition was evaluated on',
    intent_conditions.condition_members_affected AS intent_conditions.MEMBERS_AFFECTED COMMENT = 'Members that broke the condition at least once in the period',
    credits.credit_amount AS credits.AMOUNT_EUR COMMENT = 'Credit before VAT, EUR, as a positive amount',
    incidents.restore_hours AS incidents.HOURS_TO_RESTORE COMMENT = 'Hours from the problem raised to the service back',
    incident_customers.minutes_to_first_contact AS incident_customers.MINUTES_TO_FIRST_CONTACT COMMENT = 'Minutes from the problem raised to the customer''s first contact about it'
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
    customers.customer_district AS customers.DISTRICT WITH SYNONYMS ('distrito do cliente') COMMENT = 'District of the customer''s address',

    slas.sla_number AS slas.SLA_NUMBER COMMENT = 'Agreement number, e.g. SLA-2025-00157959',
    slas.sla_tier AS slas.TIER WITH SYNONYMS ('tier', 'SLA level', 'nível do SLA') COMMENT = 'Ouro or Prata',
    slas.target_availability_pct AS slas.TARGET_AVAILABILITY_PCT COMMENT = 'Monthly availability objective (%): 99.9 Ouro, 99.5 Prata',
    slas.restore_target_hours AS slas.RESTORE_TARGET_HOURS COMMENT = 'Longest restore the SLA allows (h): 4 Ouro, 8 Prata',
    slas.sla_offering AS slas.OFFERING COMMENT = 'Business fibre offering the SLA covers',
    slas.sla_status AS slas.STATUS COMMENT = 'Em vigor (in force) or Cessado (ended)',
    slas.sla_start_date AS slas.START_DATE COMMENT = 'Day the SLA started',
    slas.sla_end_date AS slas.END_DATE COMMENT = 'Day the SLA ended; NULL while in force',

    sla_months.is_complete_sla_month AS sla_months.IS_COMPLETE_MONTH COMMENT = 'FALSE for the current, partial month: values provisional, no breach judged',
    sla_months.is_availability_breach AS sla_months.IS_AVAILABILITY_BREACH COMMENT = 'Availability under the objective',
    sla_months.is_restore_breach AS sla_months.IS_RESTORE_BREACH COMMENT = 'A restore longer than the objective',
    sla_months.is_sla_breach AS sla_months.IS_BREACH WITH SYNONYMS ('SLA missed', 'incumprimento') COMMENT = 'Either objective missed',
    sla_months.has_force_majeure AS sla_months.HAS_FORCE_MAJEURE COMMENT = 'TRUE when força maior minutes were excluded from the month',
    sla_months.force_majeure_event AS sla_months.FORCE_MAJEURE_EVENT WITH SYNONYMS ('força maior') COMMENT = 'Event the força maior notice names, e.g. Tempestade Kristin, Apagão ibérico de 28/04/2025',
    sla_months.breach_notice_number AS sla_months.BREACH_NOTICE_NUMBER COMMENT = 'Breach notice sent to the customer, e.g. AV-SLA-202504-157959',

    threshold_rules.rule_name AS threshold_rules.RULE_NAME WITH SYNONYMS ('threshold', 'limiar')
      COMMENT = 'Rule, e.g. Ocupação de PRB na hora de ponta (DL) acima de 80%, Débito médio por utilizador (DL) abaixo de 50 Mbit/s (NR 3,5 GHz)',
    threshold_rules.kpi_code AS threshold_rules.KPI_CODE COMMENT = 'KPI judged: KPI-RAN-DISP, KPI-RAN-QUEDAS, KPI-RAN-DEBITO, KPI-RAN-PRB, KPI-OLT-DISP, KPI-OLT-PON, KPI-OLT-LAT, KPI-BH-OCUP, KPI-CC-NS60, KPI-CC-ABANDONO',
    threshold_rules.kpi_name AS threshold_rules.KPI_NAME WITH SYNONYMS ('KPI', 'indicador') COMMENT = 'KPI name, e.g. Ocupação de PRB na hora de ponta (DL)',
    threshold_rules.measure_period AS threshold_rules.MEASURE_PERIOD COMMENT = 'P1D (daily values) or PT1H (hourly values of 28-29 April 2025)',
    threshold_rules.rule_technology AS threshold_rules.TECHNOLOGY COMMENT = 'Radio layer a rule is limited to: LTE, NR 3,5 GHz or NR 700 MHz; NULL when it judges every member',
    threshold_rules.severity AS threshold_rules.SEVERITY WITH SYNONYMS ('gravidade') COMMENT = 'critical, major or minor',
    threshold_rules.limit_value AS threshold_rules.LIMIT_VALUE COMMENT = 'Limit; a value beyond it is a crossing',
    threshold_rules.allowed_crossings AS threshold_rules.ALLOWED_CROSSINGS COMMENT = 'Crossings allowed within the tolerance period before the consequence applies (the capacity review allows 9 a quarter)',
    threshold_rules.tolerance_period AS threshold_rules.TOLERANCE_PERIOD COMMENT = 'P1D, PT1H, or P3M for the quarterly capacity review',
    threshold_rules.consequence AS threshold_rules.CONSEQUENCE COMMENT = 'What a crossing triggers, e.g. Planeamento de capacidade, Incidente NOC prioridade 1',
    threshold_rules.is_least_severe AS threshold_rules.IS_LEAST_SEVERE COMMENT = 'TRUE for the rule a value must meet to raise nothing: the limit the KPI intents state',

    crossings.crossing_date AS crossings.CROSSING_DATE WITH SYNONYMS ('day') COMMENT = 'Day measured',
    crossings.measured_at AS crossings.MEASURED_AT COMMENT = 'Start of the day or hour measured, Lisbon time',
    crossings.resource_kind AS crossings.RESOURCE_KIND WITH SYNONYMS ('member type', 'tipo de recurso') COMMENT = 'Célula rádio, OLT, Ligação de backhaul or Fila do contact center',
    crossings.resource_name AS crossings.RESOURCE_NAME COMMENT = 'Cell name, OLT code, backhaul code or queue name',
    crossings.cell_technology AS crossings.CELL_TECHNOLOGY COMMENT = 'Radio layer of a cell: LTE, NR 3,5 GHz or NR 700 MHz',
    crossings.site_code AS crossings.SITE_CODE COMMENT = 'Radio site of a cell or backhaul link',
    crossings.resource_district AS crossings.DISTRICT WITH SYNONYMS ('distrito') COMMENT = 'District of the site or OLT; NULL for queues',
    crossings.consequence_code AS crossings.CONSEQUENCE_CODE COMMENT = 'NOC-P1, NOC-P2, ENG-QOS, PLAN-CAP or CC-WFM',
    crossings.is_noc_alert AS crossings.IS_NOC_ALERT COMMENT = 'TRUE when the crossing raised a NOC threshold alert (the start or escalation of a run of major or critical crossings)',
    crossings.noc_alert_number AS crossings.NOC_ALERT_NUMBER COMMENT = 'NOC alert ID, e.g. TCA-2025042812-...',

    intents.intent_code AS intents.INTENT_CODE COMMENT = 'Intent code, e.g. INT-SLA-OURO, INT-KPI-PRB, INT-CAP-ALC-20250402-77',
    intents.intent_name AS intents.INTENT_NAME WITH SYNONYMS ('intent', 'intenção') COMMENT = 'Intent name, e.g. Ocupação de PRB na hora de ponta, SLA Ouro: disponibilidade e reposição dos acessos de fibra',
    intents.intent_description AS intents.DESCRIPTION COMMENT = 'What the intent asks for',
    intents.intent_kind AS intents.INTENT_KIND WITH SYNONYMS ('intent type', 'tipo de intenção')
      COMMENT = 'Acordo de nível de serviço (one per SLA tier), Limiar de KPI (one per daily KPI rule set) or Remediação de capacidade (one per capacity alert)',
    intents.intent_owner AS intents.OWNER WITH SYNONYMS ('owner') COMMENT = 'Intent manager that owns it: BusinessIntentManager, ServiceIntentManager or CapacityPlanningIntentManager',
    intents.intent_handler AS intents.HANDLER WITH SYNONYMS ('handler', 'domain') COMMENT = 'Intent manager that handles it: ServiceIntentManager, RanIntentManager, FibreIntentManager, TransportIntentManager or CareIntentManager',
    intents.handling_state AS intents.HANDLING_STATE WITH SYNONYMS ('intent state', 'estado') COMMENT = 'State after the latest report: StateCompliant, StateDegraded or StateIntentReceived',
    intents.is_compliant_now AS intents.IS_COMPLIANT COMMENT = 'TRUE when the latest report found the intent compliant; NULL before the first judgment',
    intents.is_active_intent AS intents.IS_ACTIVE COMMENT = 'TRUE while in force at the end of the data (a remediation ends once checked)',
    intents.intent_valid_from AS intents.VALID_FROM COMMENT = 'When the intent took effect',
    intents.parent_intent_code AS intents.PARENT_INTENT_CODE COMMENT = 'Remediations: the KPI intent they derive from (INT-KPI-PRB or INT-KPI-BACKHAUL)',
    intents.alert_number AS intents.ALERT_NUMBER COMMENT = 'Remediations: the capacity alert that raised it, e.g. ALC-20250402-77',
    intents.alert_date AS intents.ALERT_DATE COMMENT = 'Remediations: day the alert was raised',
    intents.alert_hot_days AS intents.ALERT_HOT_DAYS COMMENT = 'Remediations: days over the planning limit in the quarter reviewed (10 or more order an upgrade)',
    intents.capacity_kind AS intents.CAPACITY_KIND COMMENT = 'Remediations: Rádio (the site''s 800/1800 MHz cells) or Backhaul',
    intents.remediation_site AS intents.SITE_CODE COMMENT = 'Remediations: the radio site',
    intents.remediation_district AS intents.DISTRICT COMMENT = 'Remediations: the site''s district',
    intents.work_order_number AS intents.WORK_ORDER_NUMBER COMMENT = 'Remediations: the upgrade work order (in SV_NETWORK); NULL while not yet done',
    intents.go_live_date AS intents.GO_LIVE_DATE COMMENT = 'Remediations: night the upgrade went live',
    intents.max_days_over_limit_after AS intents.MAX_DAYS_OVER_LIMIT_AFTER COMMENT = 'Remediations: most days a targeted cell (or the link) was over the planning limit in the 30 days from go-live',

    intent_reports.report_code AS intent_reports.REPORT_CODE COMMENT = 'Report code, e.g. INT-KPI-PRB-R9',
    intent_reports.report_number AS intent_reports.REPORT_NUMBER COMMENT = 'Number of the report for its intent, from 1',
    intent_reports.report_date AS intent_reports.REPORT_DATE COMMENT = 'Day the report was generated',
    intent_reports.report_stage AS intent_reports.REPORT_STAGE WITH SYNONYMS ('stage', 'fase')
      COMMENT = 'Aceitação (intent accepted), Mensal (a month evaluated), Execução (a remediation''s upgrade live) or Verificação (a remediation checked 30 days after go-live)',
    intent_reports.report_state AS intent_reports.HANDLING_STATE COMMENT = 'Compliant or Degraded; NULL when the report judged nothing',
    intent_reports.is_compliant_report AS intent_reports.IS_COMPLIANT COMMENT = 'TRUE compliant, FALSE degraded, NULL not judged',
    intent_reports.state_event AS intent_reports.STATE_EVENT COMMENT = 'Complies or Degrades when the report records a change of state (the first judgment included)',
    intent_reports.report_summary AS intent_reports.SUMMARY COMMENT = 'Summary, starting with the outcome: Accepted, Compliant or Degraded',

    intent_conditions.condition_key AS intent_conditions.CONDITION_KEY COMMENT = 'Condition of the intent: c1, c2, c3 (by radio layer where the rules split), availability or restoreTime (SLA)',
    intent_conditions.condition_text AS intent_conditions.CONDITION_TEXT WITH SYNONYMS ('condition', 'condição')
      COMMENT = 'The condition as the intent states it, e.g. Débito médio por utilizador (DL) de pelo menos 10 Mbit/s em cada célula LTE, todos os dias',
    intent_conditions.is_condition_met AS intent_conditions.IS_MET COMMENT = 'TRUE when every member met the condition in the period',
    intent_conditions.worst_value AS intent_conditions.WORST_VALUE COMMENT = 'Worst value of the period: a member''s day (KPI) or an SLA''s month (SLA)',
    intent_conditions.worst_unit AS intent_conditions.WORST_UNIT COMMENT = 'Unit of the worst value: %, Mbit/s, ms or h',
    intent_conditions.worst_resource_kind AS intent_conditions.WORST_RESOURCE_KIND COMMENT = 'KPI intents: cell, olt, backhaulLink or queue',
    intent_conditions.days_over_limit AS intent_conditions.DAYS_OVER_LIMIT COMMENT = 'Remediations: days over the planning limit in the quarter reviewed, or the most in the 30 days after go-live (verification)',
    intent_conditions.condition_reason AS intent_conditions.REASON COMMENT = 'Why the condition was not met, as reported',

    credits.credit_kind AS credits.CREDIT_KIND WITH SYNONYMS ('credit type', 'tipo de crédito')
      COMMENT = 'Indisponibilidade (more than 24 h without service in a month, Lei 16/2022 art. 129.º) or SLA (a business SLA missed)',
    credits.credit_sla_tier AS credits.SLA_TIER COMMENT = 'SLA credits: Ouro or Prata',
    credits.bill_month AS credits.BILL_MONTH COMMENT = 'Month of service of the bill that carries the credit (as SV_REVENUE counts it), one month after the month credited',
    credits.days_down AS credits.DAYS_DOWN COMMENT = 'Outage credits: days without service in the month, as the bill states',
    credits.credit_event AS credits.EVENT WITH SYNONYMS ('storm', 'fire', 'evento') COMMENT = 'Outage credits: the storm or fire the bill line names, e.g. tempestade Kristin; NULL when none',
    credits.problem_number AS credits.PROBLEM_NUMBER COMMENT = 'Outage credits: the service problem behind them, e.g. SP-20260128-F2510 (in SV_NETWORK)',
    credits.problem_network AS credits.PROBLEM_NETWORK COMMENT = 'Network of the problem: Rede rádio, Fibra or Cobre (MEO''s wholesale ADSL)',

    incidents.incident_number AS incidents.PROBLEM_NUMBER WITH SYNONYMS ('problem number', 'service problem') COMMENT = 'Problem identifier, e.g. SP-20260128-F2510',
    incidents.incident_network AS incidents.NETWORK WITH SYNONYMS ('network', 'rede') COMMENT = 'Rede rádio, Fibra or Cobre (MEO''s wholesale ADSL)',
    incidents.incident_kind AS incidents.PROBLEM_KIND COMMENT = 'Indisponibilidade de site (a radio site out of service) or Corte de rede fixa (a cut of the fixed network)',
    incidents.incident_site_code AS incidents.SITE_CODE COMMENT = 'Radio site out of service',
    incidents.incident_olt_code AS incidents.OLT_CODE COMMENT = 'OLT area of a fibre cut',
    incidents.incident_municipality AS incidents.MUNICIPALITY WITH SYNONYMS ('concelho') COMMENT = 'Municipality of the problem',
    incidents.incident_district AS incidents.DISTRICT WITH SYNONYMS ('distrito') COMMENT = 'District of the problem',
    incidents.incident_event AS incidents.EVENT WITH SYNONYMS ('storm', 'fire', 'blackout', 'evento') COMMENT = 'Real event behind it, e.g. Tempestade Kristin, Apagão ibérico de 28/04/2025; NULL for a fault of its own',
    incidents.incident_event_kind AS incidents.EVENT_KIND COMMENT = 'Apagão, Tempestade or Incêndio',
    incidents.root_cause AS incidents.ROOT_CAUSE WITH SYNONYMS ('cause', 'causa') COMMENT = 'What took the service down: the first alarm''s specific problem at a radio site (e.g. Falha de alimentação da rede elétrica), Cabo de alimentação cortado, Cabo de distribuição cortado, or Rede de cobre da MEO',
    incidents.root_cause_group AS incidents.ROOT_CAUSE_GROUP WITH SYNONYMS ('cause group') COMMENT = 'Energia, Transmissão, Equipamento, Temperatura, Cabo de alimentação, Cabo de distribuição, Cobre (MEO) or Sem alarme',
    incidents.incident_raised_date AS incidents.RAISED_DATE WITH SYNONYMS ('day') COMMENT = 'Day the problem was raised',
    incidents.incident_raised_ts AS incidents.RAISED_TS COMMENT = 'When the problem was raised (first cut or outage), Lisbon time',
    incidents.is_open_incident AS incidents.IS_OPEN COMMENT = 'TRUE when still open at the end of the data',
    incidents.is_over_24h AS incidents.IS_OVER_24H COMMENT = 'TRUE when the outage lasted more than 24 hours, the threshold of the legal credit',
    incidents.incident_latitude AS incidents.LATITUDE COMMENT = 'Where the problem is mapped: the radio site, or the central office of the cut''s OLT (WGS84)',
    incidents.incident_longitude AS incidents.LONGITUDE COMMENT = 'Longitude of that place (WGS84)',
    incidents.incident_h3_r7 AS incidents.H3_R7 COMMENT = 'H3 cell of that place at resolution 7 (about 5 km2)',

    incident_customers.impact_basis AS incident_customers.IMPACT_BASIS COMMENT = 'How the customer is known: Rastreado na rede de fibra, Reportou or Creditado',
    incident_customers.is_traced AS incident_customers.IS_TRACED COMMENT = 'TRUE when found behind a cut cable on the fibre plant',
    incident_customers.is_business_affected AS incident_customers.IS_BUSINESS COMMENT = 'TRUE for a business customer',
    incident_customers.has_sla_affected AS incident_customers.HAS_SLA COMMENT = 'TRUE when the customer had a business SLA in force on the day the problem was raised',
    incident_customers.has_ticket_affected AS incident_customers.HAS_TICKET COMMENT = 'TRUE when the customer opened a trouble ticket about it',
    incident_customers.first_contact_window AS incident_customers.FIRST_CONTACT_WINDOW WITH SYNONYMS ('time to first contact')
      COMMENT = 'When the customer''s first contact came after the problem was raised: Menos de 15 min, 15 a 60 min, 1 a 6 h, 6 a 24 h, 1 a 3 dias, Mais de 3 dias',
    incident_customers.first_contact_from_min AS incident_customers.FIRST_CONTACT_FROM_MIN COMMENT = 'Start of the first contact''s window in minutes after the problem was raised (0, 15, 60, 360, 1440, 4320): sorts the windows',
    incident_customers.first_contact_channel AS incident_customers.FIRST_CONTACT_CHANNEL COMMENT = 'Channel of that contact: Linha de apoio, App Snow, Loja, Chat, E-mail',
    incident_customers.is_credited_affected AS incident_customers.IS_CREDITED COMMENT = 'TRUE when the customer was credited for more than 24 h without service'
  )
  METRICS (
    slas.sla_count AS COUNT(slas.SLA_ID) WITH SYNONYMS ('number of SLAs', 'número de SLA') COMMENT = 'Business SLAs signed',
    slas.slas_in_force AS COUNT_IF(slas.STATUS = 'Em vigor') COMMENT = 'SLAs in force at the end of the data',

    sla_months.sla_month_count AS COUNT(sla_months.SLA_MONTH_ID) COMMENT = 'SLA months measured',
    sla_months.judged_sla_months AS COUNT_IF(sla_months.IS_COMPLETE_MONTH) COMMENT = 'SLA months judged (complete months)',
    sla_months.sla_breaches AS COUNT_IF(sla_months.IS_BREACH) WITH SYNONYMS ('SLA misses', 'incumprimentos') COMMENT = 'SLA months that missed an objective',
    sla_months.availability_breaches AS COUNT_IF(sla_months.IS_AVAILABILITY_BREACH) COMMENT = 'SLA months under the availability objective',
    sla_months.restore_breaches AS COUNT_IF(sla_months.IS_RESTORE_BREACH) COMMENT = 'SLA months with a restore longer than the objective',
    sla_months.sla_breach_rate AS COUNT_IF(sla_months.IS_BREACH) / NULLIF(COUNT_IF(sla_months.IS_COMPLETE_MONTH), 0)
      WITH SYNONYMS ('breach rate', 'taxa de incumprimento') COMMENT = 'SLA months that missed an objective over SLA months judged, as a decimal',
    sla_months.avg_availability_pct AS AVG(sla_months.AVAILABILITY_PCT) WITH SYNONYMS ('availability', 'disponibilidade')
      COMMENT = 'Mean monthly availability of the SLA accesses, força maior excluded (%)',
    sla_months.avg_availability_with_fm_pct AS AVG(sla_months.AVAILABILITY_WITH_FM_PCT) COMMENT = 'Mean monthly availability counting força maior (%)',
    sla_months.worst_availability_pct AS MIN(sla_months.AVAILABILITY_PCT) COMMENT = 'Lowest monthly availability of an SLA access (%)',
    sla_months.sla_down_hours AS SUM(sla_months.DOWN_MINUTES) / 60 COMMENT = 'Hours of unavailability SnowTelco answers for',
    sla_months.force_majeure_hours AS SUM(sla_months.FORCE_MAJEURE_MINUTES) / 60 COMMENT = 'Hours of unavailability from força maior, excluded from the SLAs',
    sla_months.sla_months_with_force_majeure AS COUNT_IF(sla_months.HAS_FORCE_MAJEURE) COMMENT = 'SLA months with força maior minutes excluded',
    sla_months.sla_incidents AS SUM(sla_months.INCIDENTS) COMMENT = 'Incidents SnowTelco answers for',
    sla_months.sla_mttr_hours AS SUM(sla_months.MTTR_HOURS * sla_months.INCIDENTS) / NULLIF(SUM(IFF(sla_months.MTTR_HOURS IS NULL, 0, sla_months.INCIDENTS)), 0)
      WITH SYNONYMS ('MTTR', 'mean time to restore', 'tempo médio de reposição') COMMENT = 'Mean hours to restore an incident, weighted by incidents',
    sla_months.longest_restore_hours AS MAX(sla_months.MAX_RESTORE_HOURS) COMMENT = 'Longest restore (h)',
    sla_months.breach_notices AS COUNT(sla_months.BREACH_NOTICE_NUMBER) COMMENT = 'Breach notices sent to customers',

    threshold_rules.threshold_rule_count AS COUNT(threshold_rules.THRESHOLD_RULE_ID) COMMENT = 'Threshold rules',

    crossings.crossing_count AS COUNT(crossings.CROSSING_ID) WITH SYNONYMS ('threshold crossings', 'violations', 'cruzamentos de limiar')
      COMMENT = 'KPI values that crossed a threshold rule (one per member and day, or hour)',
    crossings.noc_alerts AS COUNT_IF(crossings.IS_NOC_ALERT) WITH SYNONYMS ('NOC alerts', 'threshold alerts', 'alertas NOC') COMMENT = 'NOC threshold alerts raised',
    crossings.members_crossing AS COUNT(DISTINCT crossings.RESOURCE_ID) COMMENT = 'Cells, OLTs, links or queues with at least one crossing',
    crossings.avg_crossing_value AS AVG(crossings.MEASURED_VALUE) COMMENT = 'Mean value of the crossings, in the KPI''s unit (filter one KPI)',

    intents.intent_count AS COUNT(intents.INTENT_ID) WITH SYNONYMS ('number of intents', 'número de intenções') COMMENT = 'Intents',
    intents.compliant_intents AS COUNT_IF(intents.HANDLING_STATE = 'StateCompliant') COMMENT = 'Intents compliant after their latest report',
    intents.degraded_intents AS COUNT_IF(intents.HANDLING_STATE = 'StateDegraded') COMMENT = 'Intents degraded after their latest report',
    intents.active_intents AS COUNT_IF(intents.IS_ACTIVE) COMMENT = 'Intents in force at the end of the data',
    intents.remediations_verified AS COUNT(intents.MAX_DAYS_OVER_LIMIT_AFTER) COMMENT = 'Remediations checked 30 days after go-live',
    intents.avg_load_before_upgrade_pct AS AVG(intents.LOAD_BEFORE_30D_PCT) COMMENT = 'Remediations: mean busy-hour load in the 30 days before go-live (%)',
    intents.avg_load_after_upgrade_pct AS AVG(intents.LOAD_AFTER_30D_PCT) COMMENT = 'Remediations: mean busy-hour load in the 30 days from go-live (%)',
    intents.avg_days_alert_to_go_live AS AVG(DATEDIFF(day, intents.ALERT_DATE, intents.GO_LIVE_DATE)) COMMENT = 'Remediations: mean days from the capacity alert to the upgrade night',

    intent_reports.report_count AS COUNT(intent_reports.REPORT_ID) WITH SYNONYMS ('reports') COMMENT = 'Intent reports',
    intent_reports.judged_reports AS COUNT(intent_reports.IS_COMPLIANT) COMMENT = 'Reports that judged the intent (compliant or degraded)',
    intent_reports.compliant_reports AS COUNT_IF(intent_reports.IS_COMPLIANT) COMMENT = 'Reports that found the intent compliant',
    intent_reports.degraded_reports AS COUNT_IF(NOT intent_reports.IS_COMPLIANT) COMMENT = 'Reports that found the intent degraded',
    intent_reports.report_compliance_rate AS COUNT_IF(intent_reports.IS_COMPLIANT) / NULLIF(COUNT(intent_reports.IS_COMPLIANT), 0)
      WITH SYNONYMS ('compliance rate', 'taxa de cumprimento') COMMENT = 'Compliant reports over reports that judged, as a decimal',
    intent_reports.degradations AS COUNT_IF(intent_reports.STATE_EVENT = 'Degrades') COMMENT = 'Reports where an intent became degraded',
    intent_reports.recoveries AS COUNT_IF(intent_reports.STATE_EVENT = 'Complies') COMMENT = 'Reports where an intent became compliant',

    intent_conditions.condition_count AS COUNT(intent_conditions.CONDITION_KEY) COMMENT = 'Conditions evaluated in the reports',
    intent_conditions.conditions_not_met AS COUNT_IF(NOT intent_conditions.IS_MET) COMMENT = 'Conditions not met',
    intent_conditions.condition_met_rate AS COUNT_IF(intent_conditions.IS_MET) / NULLIF(COUNT(intent_conditions.CONDITION_KEY), 0)
      COMMENT = 'Conditions met over conditions evaluated, as a decimal',
    intent_conditions.members_evaluated AS SUM(intent_conditions.MEMBERS) COMMENT = 'Members evaluated, summed over the conditions (a member counts once per condition and period)',
    intent_conditions.affected_members AS SUM(intent_conditions.MEMBERS_AFFECTED) WITH SYNONYMS ('affected members', 'elementos afetados')
      COMMENT = 'Members that broke a condition at least once in its period, summed over the conditions',
    intent_conditions.member_compliance_rate AS 1 - SUM(intent_conditions.MEMBERS_AFFECTED) / NULLIF(SUM(IFF(intent_conditions.MEMBERS_AFFECTED IS NULL, 0, intent_conditions.MEMBERS)), 0)
      WITH SYNONYMS ('share of members compliant', 'percentagem de elementos conformes') COMMENT = 'Members that met their condition over members evaluated (KPI and SLA conditions), as a decimal',
    intent_conditions.reported_crossings AS SUM(intent_conditions.THRESHOLD_CROSSINGS) COMMENT = 'KPI intents: crossings the reports counted',

    credits.credit_count AS COUNT(credits.CREDIT_ID) COMMENT = 'Service credits on bills',
    credits.credited_eur AS SUM(credits.AMOUNT_EUR) WITH SYNONYMS ('compensation paid', 'credits paid', 'valor creditado') COMMENT = 'Credits before VAT, EUR',
    credits.outage_credits_eur AS SUM(IFF(credits.CREDIT_KIND = 'Indisponibilidade', credits.AMOUNT_EUR, 0)) WITH SYNONYMS ('outage compensation')
      COMMENT = 'Credits for more than 24 h without service, EUR (Lei 16/2022 art. 129.º)',
    credits.sla_credits_eur AS SUM(IFF(credits.CREDIT_KIND = 'SLA', credits.AMOUNT_EUR, 0)) COMMENT = 'Credits for missed business SLAs, EUR',
    credits.credited_customers AS COUNT(DISTINCT credits.CUSTOMER_ID) COMMENT = 'Customers credited',
    credits.avg_days_down AS AVG(credits.DAYS_DOWN) COMMENT = 'Outage credits: mean days without service in the month credited',

    incidents.incident_count AS COUNT(incidents.PROBLEM_ID) WITH SYNONYMS ('incidents', 'outages', 'número de incidentes') COMMENT = 'Service problems (incidents)',
    incidents.incidents_over_24h AS COUNT_IF(incidents.IS_OVER_24H) COMMENT = 'Incidents that lasted more than 24 hours',
    incidents.incident_accesses_affected AS SUM(incidents.ACCESSES_AFFECTED) WITH SYNONYMS ('accesses affected', 'acessos afetados')
      COMMENT = 'Accesses affected as SID records them: fixed accesses cut, or the mobile lines homed on the site with service while it was down',
    incidents.traced_customers AS SUM(incidents.CUSTOMERS_TRACED) COMMENT = 'Fibre: customers behind the cut cables on the plant',
    incidents.traced_business_customers AS SUM(incidents.BUSINESS_CUSTOMERS_TRACED) COMMENT = 'Fibre: business customers behind the cut cables',
    incidents.traced_sla_customers AS SUM(incidents.SLA_CUSTOMERS_TRACED) COMMENT = 'Fibre: customers with a business SLA in force behind the cut cables',
    incidents.reporting_customers AS SUM(incidents.CUSTOMERS_REPORTING) COMMENT = 'Customers who opened a trouble ticket about an incident',
    incidents.incident_tickets AS SUM(incidents.TICKETS) COMMENT = 'Trouble tickets about the incidents',
    incidents.incident_contacts AS SUM(incidents.CONTACTS) WITH SYNONYMS ('outage contacts', 'outage calls', 'contactos por avaria')
      COMMENT = 'Contacts that opened those tickets, in any channel',
    incidents.first_hour_contacts AS SUM(incidents.CONTACTS_FIRST_HOUR) COMMENT = 'Contacts in the first hour after the problem was raised',
    incidents.notice_reachable_contacts AS SUM(incidents.CONTACTS_AFTER_15_MIN)
      COMMENT = 'Contacts that came 15 minutes or more after the problem was raised: those a notice sent within 15 minutes would have reached first',
    incidents.notice_reach_share AS SUM(incidents.CONTACTS_AFTER_15_MIN) / NULLIF(SUM(incidents.CONTACTS), 0) WITH SYNONYMS ('proactive notice reach')
      COMMENT = 'Share of the contacts that came 15 minutes or more after the problem was raised, as a decimal',
    incidents.contacts_per_incident AS SUM(incidents.CONTACTS) / NULLIF(COUNT(incidents.PROBLEM_ID), 0) COMMENT = 'Contacts per incident',
    incidents.median_minutes_to_contact AS MEDIAN(incidents.MEDIAN_MINUTES_TO_CONTACT) COMMENT = 'Median over the incidents of their median minutes from the problem raised to a contact',
    incidents.outage_helpline_calls AS SUM(incidents.HELPLINE_CALLS) COMMENT = 'Helpline calls about the incidents',
    incidents.outage_helpline_hours AS SUM(incidents.HELPLINE_HANDLE_HOURS) COMMENT = 'Agent hours those calls took (handle time)',
    incidents.incident_credits_eur AS SUM(incidents.CREDITS_EUR) COMMENT = 'Outage credits the incidents cost, EUR before VAT',
    incidents.incident_credited_customers AS SUM(incidents.CREDITED_CUSTOMERS) COMMENT = 'Customers credited for the incidents',
    incidents.avg_hours_to_restore AS AVG(incidents.HOURS_TO_RESTORE) WITH SYNONYMS ('MTTR', 'tempo médio de reposição') COMMENT = 'Mean hours from the problem raised to the service back',
    incidents.median_hours_to_restore AS MEDIAN(incidents.HOURS_TO_RESTORE) COMMENT = 'Median hours from the problem raised to the service back',
    incidents.incident_cables_cut AS SUM(incidents.CABLES_CUT) COMMENT = 'Fibre cables cut',

    incident_customers.affected_customer_incidents AS COUNT(incident_customers.CUSTOMER_ID)
      COMMENT = 'Customers behind the incidents, counted once per incident (a customer hit twice counts twice)',
    incident_customers.affected_customers AS COUNT(DISTINCT incident_customers.CUSTOMER_ID) WITH SYNONYMS ('customers affected', 'clientes afetados')
      COMMENT = 'Distinct customers behind the incidents',
    incident_customers.affected_reporting AS COUNT_IF(incident_customers.HAS_TICKET) COMMENT = 'Of them, customers who opened a ticket',
    incident_customers.avg_minutes_to_first_contact AS AVG(incident_customers.MINUTES_TO_FIRST_CONTACT) COMMENT = 'Mean minutes from the problem raised to a customer''s first contact about it'
  )
  COMMENT = 'SnowTelco service assurance on a SID-compliant model: business SLAs and their months, KPI threshold rules and crossings with the NOC alerts, the intents (TM Forum Intent Ontology, TR290) with their reports and conditions, the service credits for outages and missed SLAs, and every incident from outage to resolution with the customers behind it.'
  AI_SQL_GENERATION 'Incidents (incidents, incident_customers) follow each service problem from outage to resolution, one row per problem: count them in the month raised (months via the raised month). A fibre cut lists the customers behind its cut cables (impact_basis ''Rastreado na rede de fibra''); a radio site or MEO''s copper lists the customers of the services SID records it hitting (impact_basis ''Serviço afetado'' when they neither reported it nor were credited), and incident_accesses_affected is the count of those lines or accesses: never present reporting_customers as the customers affected. A contact counts for an incident through its trouble ticket; notice_reachable_contacts are those a notice sent within 15 minutes of detection would have reached first. root_cause_group values: Energia, Transmissão, Equipamento, Temperatura, Cabo de alimentação, Cabo de distribuição, Cobre (MEO), Sem alarme. Text values are in Portuguese: sla_tier ''Ouro'' or ''Prata''; intent_kind ''Acordo de nível de serviço'', ''Limiar de KPI'', ''Remediação de capacidade''; report_stage ''Aceitação'', ''Mensal'', ''Execução'', ''Verificação''; credit_kind ''Indisponibilidade'' or ''SLA''; resource_kind ''Célula rádio'', ''OLT'', ''Ligação de backhaul'', ''Fila do contact center''. Intent and report states are TM Forum terms in English: handling_state ''StateCompliant'', ''StateDegraded'', ''StateIntentReceived''; report_state ''Compliant'' or ''Degraded''; state_event ''Complies'' or ''Degrades''. Intents follow TR290 strictly: a month is compliant only if every member (every cell, OLT, link, queue or SLA) met the condition, so most network KPI intents are degraded every month while a handful of thousands of cells cross: report affected_members and member_compliance_rate next to compliance, and say so. Each KPI intent states the least severe limit of its rule set (threshold_rules.is_least_severe); a crossing counts under the most severe rule it crossed, so filter crossings by kpi_code (and rule_technology), not by rule_name, to count everything that broke an intent''s condition. Intent reports count in the month they are about (months via period_month): a monthly report issued on 2 June 2025 is about May. Acceptance reports judge nothing (report_state NULL); a remediation is accepted and executed degraded and judged at its 30-day verification. SLA months exclude força maior from availability; breaches are judged on complete months only (November 2026 is partial). Service credits count in the month they compensate, one month before the bill that carries them; SV_REVENUE counts the same credits by bill month. members_evaluated and affected_members add up members per condition and period: never present them as distinct members. The PON rules (70% and 85% of a GPON port) raise no crossings: the busiest tree peaks at about 20%. The latest month is partial when months.is_complete_month is FALSE. Return shares and rates as decimals.'
  AI_QUESTION_CATEGORIZATION 'This view covers service assurance: every incident from outage to resolution (root cause, the accesses and customers behind it, the contacts and tickets it raised and how long after detection, the credits it cost, the repair); the business SLAs (Ouro, Prata) and each month''s availability, incidents, restore times, breaches, breach notices and força maior; the KPI threshold rules and every value that crossed one, by KPI, severity, radio layer, member and district, with the NOC alerts raised; the intents of intent-based assurance (TM Forum TR290: SLA tiers, KPI rule sets, capacity remediations raised by the quarterly capacity review) with their owner and handler intent managers, state, reports and conditions (met or not, members affected, worst value, reason); and the service credits for outages of more than 24 hours (with the storm or fire and the service problem behind them) and for missed SLAs. The daily KPIs themselves, sites, cells, alarms, works and upgrades are in SV_NETWORK; bills and revenue in SV_REVENUE; customer contacts about outages in SV_CARE; subscriptions in SV_CUSTOMER_BASE.'
  AI_VERIFIED_QUERIES (
    vq_intents_by_state AS (
      QUESTION 'Which intents are degraded now, by kind and the intent manager that handles them?'
      VERIFIED_AT 1795996800
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_ASSURANCE METRICS intents.intent_count, intents.compliant_intents, intents.degraded_intents DIMENSIONS intents.intent_kind, intents.intent_handler WHERE intents.is_active_intent = TRUE) ORDER BY intent_kind, intent_handler'
    ),
    vq_kpi_intent_compliance_2025 AS (
      QUESTION 'How often were the KPI intents compliant in 2025, and what share of their members met the condition?'
      VERIFIED_AT 1795996800
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT r.intent_name, r.judged_reports, r.compliant_reports, r.report_compliance_rate, c.affected_members, c.member_compliance_rate FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_ASSURANCE METRICS intent_reports.judged_reports, intent_reports.compliant_reports, intent_reports.report_compliance_rate DIMENSIONS intents.intent_name WHERE intents.intent_kind = ''Limiar de KPI'' AND months.year = 2025) r JOIN SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_ASSURANCE METRICS intent_conditions.affected_members, intent_conditions.member_compliance_rate DIMENSIONS intents.intent_name WHERE intents.intent_kind = ''Limiar de KPI'' AND months.year = 2025) c ON c.intent_name = r.intent_name ORDER BY r.report_compliance_rate, r.intent_name'
    ),
    vq_throughput_conditions AS (
      QUESTION 'How many cells broke the downlink throughput intent each month of 2026, by radio layer?'
      VERIFIED_AT 1795996800
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_ASSURANCE METRICS intent_conditions.members_evaluated, intent_conditions.affected_members, intent_conditions.reported_crossings DIMENSIONS months.month_label, threshold_rules.rule_technology WHERE intents.intent_code = ''INT-KPI-DEBITO'' AND months.year = 2026) ORDER BY month_label, rule_technology'
    ),
    vq_remediation_outcomes AS (
      QUESTION 'Did the capacity remediations bring the load back under the planning limit, by kind of upgrade?'
      VERIFIED_AT 1795996800
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_ASSURANCE METRICS intents.intent_count, intents.remediations_verified, intents.compliant_intents, intents.avg_load_before_upgrade_pct, intents.avg_load_after_upgrade_pct, intents.avg_days_alert_to_go_live DIMENSIONS intents.capacity_kind WHERE intents.intent_kind = ''Remediação de capacidade'') ORDER BY capacity_kind'
    ),
    vq_sla_breaches_by_tier AS (
      QUESTION 'How often did we miss our business SLAs each quarter, by tier, and what was the mean availability?'
      VERIFIED_AT 1795996800
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_ASSURANCE METRICS sla_months.judged_sla_months, sla_months.sla_breaches, sla_months.sla_breach_rate, sla_months.avg_availability_pct DIMENSIONS months.quarter, slas.sla_tier WHERE sla_months.is_complete_sla_month = TRUE) ORDER BY quarter, sla_tier'
    ),
    vq_force_majeure AS (
      QUESTION 'Which events were excluded from the SLAs as força maior, and how many hours?'
      VERIFIED_AT 1795996800
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_ASSURANCE METRICS sla_months.sla_months_with_force_majeure, sla_months.force_majeure_hours DIMENSIONS sla_months.force_majeure_event WHERE sla_months.has_force_majeure = TRUE) ORDER BY force_majeure_hours DESC'
    ),
    vq_outage_credits_by_event AS (
      QUESTION 'Which storms and fires cost us the most in outage credits, and on which network were the problems behind them?'
      VERIFIED_AT 1795996800
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_ASSURANCE METRICS credits.credit_count, credits.outage_credits_eur, credits.credited_customers, credits.avg_days_down DIMENSIONS credits.credit_event, credits.problem_network WHERE credits.credit_kind = ''Indisponibilidade'') ORDER BY outage_credits_eur DESC LIMIT 20'
    ),
    vq_noc_alerts AS (
      QUESTION 'How many threshold crossings and NOC alerts did each KPI raise per quarter in 2026, by severity?'
      VERIFIED_AT 1795996800
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_ASSURANCE METRICS crossings.crossing_count, crossings.noc_alerts, crossings.members_crossing DIMENSIONS months.quarter, threshold_rules.kpi_name, threshold_rules.severity WHERE months.year = 2026) ORDER BY quarter, crossing_count DESC'
    ),
    vq_incidents_by_cause AS (
      QUESTION 'What took the service down in 2026, and how many contacts and credits did each cause cost?'
      VERIFIED_AT 1796601600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_ASSURANCE METRICS incidents.incident_count, incidents.incident_accesses_affected, incidents.incident_contacts, incidents.incident_credits_eur, incidents.median_hours_to_restore DIMENSIONS incidents.incident_network, incidents.root_cause_group WHERE months.year = 2026) ORDER BY incident_contacts DESC'
    ),
    vq_notice_reach AS (
      QUESTION 'How many outage contacts came 15 minutes or more after detection, when a notice could have reached the customer first?'
      VERIFIED_AT 1796601600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_ASSURANCE METRICS incidents.incident_contacts, incidents.first_hour_contacts, incidents.notice_reachable_contacts, incidents.notice_reach_share DIMENSIONS months.quarter WHERE months.year >= 2025) ORDER BY quarter'
    ),
    vq_fibre_cut_customers AS (
      QUESTION 'Which fibre cuts left the most customers without service, and how many of them were business customers with an SLA?'
      VERIFIED_AT 1796601600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_ASSURANCE METRICS incidents.traced_customers, incidents.traced_business_customers, incidents.traced_sla_customers, incidents.incident_contacts, incidents.incident_credits_eur DIMENSIONS incidents.incident_number, incidents.incident_event, incidents.incident_municipality, incidents.root_cause WHERE incidents.incident_network = ''Fibra'') ORDER BY traced_customers DESC LIMIT 10'
    ),
    vq_intent_rules AS (
      QUESTION 'What limits do the KPI intents state, and what does a crossing trigger?'
      VERIFIED_AT 1795996800
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_ASSURANCE DIMENSIONS threshold_rules.kpi_name, threshold_rules.rule_technology, threshold_rules.rule_name, threshold_rules.severity, threshold_rules.limit_value, threshold_rules.consequence WHERE threshold_rules.is_least_severe = TRUE AND threshold_rules.measure_period = ''P1D'') ORDER BY kpi_name, rule_technology'
    )
  )
  COPY GRANTS;
