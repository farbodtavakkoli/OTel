-- =============================================================================
-- SV_CARE: SnowTelco's customer contacts and contact centre on the SID-compliant model for Cortex
-- Analyst and BI. Contacts in every channel and how they were handled (queue, waits,
-- attempts, agent, callbacks, first-contact resolution), the helpline queues per half-hour,
-- the agents and supervisors of SnowTelco and the outsourcer Atalaia Contact with their
-- rosters, headcount, turnover, monthly performance and pay, the outsourcer's invoices,
-- telemarketing calls, roaming alerts and the business rules broken into statements; trouble
-- tickets with the tickets open at each month end, and written complaints (complaints book and
-- ANACOM) with their 15-working-day reply; and the helpline forecast with the agents each
-- half-hour needs (2g_care_forecast.sql).
--
-- Headcount metrics are snapshots on the last day of the queried period: NON ADDITIVE BY
-- (days.calendar_day), and their ratio is a derived metric (only derived metrics can use
-- semi-additive ones). Every table relates to days or months, customers, queues and agents
-- by one path only; the agents' own queue is an attribute, not a relationship.
-- CREATE OR REPLACE ... COPY GRANTS keeps the grants across runs (CREATE OR ALTER
-- cannot set the SID tags on the logical tables).
-- =============================================================================
CREATE OR REPLACE SEMANTIC VIEW SID_ANALYTICS.SEMANTIC.SV_CARE
  TABLES (
    months AS SID_ANALYTICS.SEMANTIC.DIM_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('calendar', 'period', 'mês', 'período')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Reporting months (October 2024 onwards). Pay slips and agent months count in the month paid or measured, outsourcer invoices in the month of service.',
    days AS SID_ANALYTICS.SEMANTIC.DIM_CARE_DAY PRIMARY KEY (DAY)
      WITH SYNONYMS ('dates', 'dias')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Calendar')
      COMMENT = 'Days, with working days and the days of storms, fires, the blackout and the SIM-swap fraud wave. Contacts count on the day they started, queue half-hours on their day, roster entries on the day they start.',
    customers AS SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER PRIMARY KEY (CUSTOMER_ID)
      WITH SYNONYMS ('clientes', 'customer accounts')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerPartyRoles, Party')
      COMMENT = 'SID Customer party roles with segment, market, party type (person or organisation), brand and address.',
    queues AS SID_ANALYTICS.SEMANTIC.DIM_CARE_QUEUE PRIMARY KEY (QUEUE_ID)
      WITH SYNONYMS ('contact centre queues', 'skills', 'filas', 'filas de atendimento')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'PartyRole')
      COMMENT = 'The nine contact-centre queues (WorkforceOrganizationRole teams): five helpline queues, chat and e-mail, written complaints, the billing back office and telemarketing.',
    agents AS SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT PRIMARY KEY (AGENT_ID)
      WITH SYNONYMS ('staff', 'employees', 'representatives', 'assistentes', 'operadores', 'supervisores')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerPartyRoles')
      COMMENT = 'Contact-centre agents and supervisors (CustomerServiceRepresentative) of SnowTelco and the outsourcer Atalaia Contact, by staff number.',
    contacts AS SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT PRIMARY KEY (CONTACT_ID)
      WITH SYNONYMS ('customer contacts', 'interactions', 'calls', 'contactos', 'chamadas', 'interações')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'CommunicationInteraction')
      COMMENT = 'Customer contacts in every channel: helpline calls, chats, e-mails, shop visits, App Snow requests, complaints-book and ANACOM complaints, with what the contact centre did with them.',
    tickets AS SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET PRIMARY KEY (TICKET_ID)
      WITH SYNONYMS ('trouble tickets', 'fault tickets', 'tickets de avaria', 'pedidos de assistência')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'TroubleTicket')
      COMMENT = 'Trouble tickets (faults, equipment and fraud) on the day they were opened: reason, severity, the storm or fire behind a service failure, the contact that opened it, and the hours to restore service.',
    ticket_backlog AS SID_ANALYTICS.SEMANTIC.FCT_TICKET_BACKLOG PRIMARY KEY (MONTH_START, TICKET_ID)
      WITH SYNONYMS ('open tickets', 'ticket backlog', 'tickets em aberto')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'TroubleTicket')
      COMMENT = 'Trouble tickets still open at each month end, with how long they had been open. A month-end snapshot: read one month at a time.',
    complaints AS SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT PRIMARY KEY (COMPLAINT_ID)
      WITH SYNONYMS ('written complaints', 'complaints book', 'livro de reclamações', 'reclamações escritas')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerProblem')
      COMMENT = 'Written complaints on the day they were filed: the electronic and paper complaints book and ANACOM''s complaint service, by ANACOM subject, with the reply due within 15 working days and its outcome.',
    callbacks AS SID_ANALYTICS.SEMANTIC.FCT_CALLBACK PRIMARY KEY (CALLBACK_ID)
      WITH SYNONYMS ('call-backs', 'return calls', 'chamadas de retorno')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'CommunicationInteraction')
      COMMENT = 'Callbacks to customers who asked for one on the helpline or in a chat, on the day they were made, with the agent who made them.',
    queue_intervals AS SID_ANALYTICS.SEMANTIC.FCT_QUEUE_INTERVAL PRIMARY KEY (QUEUE_ID, INTERVAL_START)
      WITH SYNONYMS ('queue statistics', 'half-hour intervals', 'intervalos', 'estatísticas das filas')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'CommunicationInteraction, Performance')
      COMMENT = 'Helpline queues per half-hour: calls offered (each attempt), answered, answered within 60 s and abandoned, waits, handled time, callbacks and agents on shift.',
    rosters AS SID_ANALYTICS.SEMANTIC.FCT_CARE_ROSTER PRIMARY KEY (ENTRY_ID)
      WITH SYNONYMS ('schedules', 'shifts', 'escalas', 'turnos')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Calendar')
      COMMENT = 'Roster entries of agents and supervisors: shifts with meal breaks and overtime, training days, leave and absences.',
    staff_days AS SID_ANALYTICS.SEMANTIC.FCT_CARE_STAFF_DAY PRIMARY KEY (AGENT_ID, STAFF_DAY)
      WITH SYNONYMS ('headcount', 'employment', 'efetivos')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'PartyRole')
      COMMENT = 'One row per person and day of employment, and the day they left: headcount, average headcount, hires, leavers and turnover.',
    agent_months AS SID_ANALYTICS.SEMANTIC.FCT_AGENT_MONTH PRIMARY KEY (PERFORMANCE_ID)
      WITH SYNONYMS ('agent performance', 'agent scorecards', 'desempenho dos assistentes')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Performance')
      COMMENT = 'Monthly performance of each agent and supervisor as SID records it (Performance): shifts, hours, calls, other contacts, handling time, occupancy, absence, overtime.',
    pay_slips AS SID_ANALYTICS.SEMANTIC.FCT_PAY_SLIP PRIMARY KEY (PAY_SLIP_ID)
      WITH SYNONYMS ('payroll', 'salaries', 'recibos de vencimento', 'salários')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'PartyRole')
      COMMENT = 'Monthly pay slips of SnowTelco''s own contact-centre staff (the outsourcer pays its people): base pay, night premium, meal allowance, holiday and Christmas subsidies.',
    outsourcer_invoices AS SID_ANALYTICS.SEMANTIC.FCT_OUTSOURCER_INVOICE PRIMARY KEY (INVOICE_ID)
      WITH SYNONYMS ('BPO invoices', 'outsourcing cost', 'faturas da Atalaia', 'custo do outsourcing')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'PartyRole')
      COMMENT = 'Monthly invoices of the outsourcer Atalaia Contact (PartySettlement): agent and supervisor hours billed, net, VAT and payment.',
    telemarketing_calls AS SID_ANALYTICS.SEMANTIC.FCT_TELEMARKETING_CALL PRIMARY KEY (CALL_ID)
      WITH SYNONYMS ('outbound sales calls', 'campaign calls', 'televendas', 'chamadas de campanha')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'CommunicationInteraction, MarketSalesPartyRoles')
      COMMENT = 'Telemarketing calls of SnowTelco''s marketing campaigns, made by the outsourcer''s Televendas agents, and whether the customer responded.',
    roaming_alerts AS SID_ANALYTICS.SEMANTIC.FCT_ROAMING_ALERT PRIMARY KEY (ALERT_ID)
      WITH SYNONYMS ('fair use alerts', 'roaming SMS', 'alertas de roaming')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'BusinessInteraction')
      COMMENT = 'SMS alerts of the EU roaming rules: the month''s fair-use data limit reached, and the permanent-roaming warning.',
    rule_statements AS SID_ANALYTICS.SEMANTIC.FCT_POLICY_STATEMENT PRIMARY KEY (STATEMENT_ID)
      WITH SYNONYMS ('business rules', 'policies', 'regras de negócio', 'políticas')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Policy')
      COMMENT = 'SnowTelco''s 35 business rules (TM Forum SID Policy) broken into their conditions and actions: dunning, loyalty, commissions, data allowances, EU roaming, exit fees, outage credits, contact-centre and labour rules.',
    plan_months AS SID_ANALYTICS.SEMANTIC.FCT_PLAN_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('plan', 'budget', 'targets', 'objetivos', 'plano anual')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE', SID_CORE.GOVERNANCE.SID_ABE = 'Goal')
      COMMENT = 'The annual plan''s monthly targets for the company KPIs (SID Goals), from January 2025; months before have none.',
    care_costs AS SID_ANALYTICS.SEMANTIC.FCT_CARE_COST_MONTH PRIMARY KEY (MONTH_START, EMPLOYER)
      WITH SYNONYMS ('contact centre cost', 'care cost', 'custo do contact center')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE', SID_CORE.GOVERNANCE.SID_ABE = 'PartyRole')
      COMMENT = 'What the contact centre cost each month, by employer: agents rostered, hours worked, SnowTelco''s gross pay or Atalaia Contact''s invoice, the contacts their agents handled and the cost of each.',
    care_automation AS SID_ANALYTICS.SEMANTIC.FCT_CARE_AUTOMATION PRIMARY KEY (MONTH_START, CHANNEL, REASON, AUTOMATION_CLASS)
      WITH SYNONYMS ('AI in care', 'care automation', 'business case for AI', 'automação do atendimento')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CommunicationInteraction')
      COMMENT = 'Contact-centre contacts (helpline, chat, e-mail) by month, channel, reason and what AI could do with them, with the agent cost and hours of those agents handled. The savings are scenarios, not measurements.',
    care_forecast_days AS SID_ANALYTICS.SEMANTIC.FCT_CARE_FORECAST_DAY PRIMARY KEY (QUEUE_ID, DAY)
      WITH SYNONYMS ('call forecast', 'demand forecast', 'previsão de chamadas')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CommunicationInteraction')
      COMMENT = 'Helpline forecasts per queue and day (SNOWFLAKE.ML.FORECAST on the routine new calls): the test over the last two complete months against what happened, and the 14 days after the data, with 90% intervals and a baseline.',
    care_forecasts AS SID_ANALYTICS.SEMANTIC.FCT_CARE_FORECAST PRIMARY KEY (QUEUE_ID, INTERVAL_START)
      WITH SYNONYMS ('staffing plan', 'agents needed', 'workforce plan', 'planeamento de assistentes')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'PartyRole')
      COMMENT = 'Helpline forecasts per queue and half-hour with the agents each needs by Erlang C (80% within 60 s, 15% shrinkage) and, in the test, the agents on shift, the shortfall and the service the half-hour got.'
  )
  RELATIONSHIPS (
    days_to_months AS days (MONTH_START) REFERENCES months,
    contacts_to_days AS contacts (CONTACT_DAY) REFERENCES days,
    contacts_to_customers AS contacts (CUSTOMER_ID) REFERENCES customers,
    contacts_to_queues AS contacts (QUEUE_ID) REFERENCES queues,
    contacts_to_agents AS contacts (AGENT_ID) REFERENCES agents,
    callbacks_to_days AS callbacks (CALLBACK_DAY) REFERENCES days,
    callbacks_to_customers AS callbacks (CUSTOMER_ID) REFERENCES customers,
    callbacks_to_queues AS callbacks (QUEUE_ID) REFERENCES queues,
    callbacks_to_agents AS callbacks (AGENT_ID) REFERENCES agents,
    queue_intervals_to_days AS queue_intervals (INTERVAL_DAY) REFERENCES days,
    queue_intervals_to_queues AS queue_intervals (QUEUE_ID) REFERENCES queues,
    rosters_to_days AS rosters (ROSTER_DAY) REFERENCES days,
    rosters_to_agents AS rosters (AGENT_ID) REFERENCES agents,
    rosters_to_queues AS rosters (QUEUE_ID) REFERENCES queues,
    staff_days_to_days AS staff_days (STAFF_DAY) REFERENCES days,
    staff_days_to_agents AS staff_days (AGENT_ID) REFERENCES agents,
    agent_months_to_months AS agent_months (MONTH_START) REFERENCES months,
    agent_months_to_agents AS agent_months (AGENT_ID) REFERENCES agents,
    pay_slips_to_months AS pay_slips (PAY_MONTH) REFERENCES months,
    pay_slips_to_agents AS pay_slips (AGENT_ID) REFERENCES agents,
    outsourcer_invoices_to_months AS outsourcer_invoices (SERVICE_MONTH) REFERENCES months,
    telemarketing_calls_to_days AS telemarketing_calls (CALL_DAY) REFERENCES days,
    telemarketing_calls_to_customers AS telemarketing_calls (CUSTOMER_ID) REFERENCES customers,
    telemarketing_calls_to_agents AS telemarketing_calls (AGENT_ID) REFERENCES agents,
    roaming_alerts_to_days AS roaming_alerts (ALERT_DAY) REFERENCES days,
    roaming_alerts_to_customers AS roaming_alerts (CUSTOMER_ID) REFERENCES customers,
    tickets_to_days AS tickets (OPENED_DATE) REFERENCES days,
    tickets_to_customers AS tickets (CUSTOMER_ID) REFERENCES customers,
    ticket_backlog_to_months AS ticket_backlog (MONTH_START) REFERENCES months,
    complaints_to_days AS complaints (FILED_DATE) REFERENCES days,
    complaints_to_customers AS complaints (CUSTOMER_ID) REFERENCES customers,
    plan_months_to_months AS plan_months (MONTH_START) REFERENCES months,
    care_costs_to_months AS care_costs (MONTH_START) REFERENCES months,
    care_automation_to_months AS care_automation (MONTH_START) REFERENCES months,
    -- the forecasts reach 14 days past the calendar, so they relate to the queues only and carry their own days
    care_forecast_days_to_queues AS care_forecast_days (QUEUE_ID) REFERENCES queues,
    care_forecasts_to_queues AS care_forecasts (QUEUE_ID) REFERENCES queues
  )
  FACTS (
    contacts.answer_wait AS contacts.ANSWER_WAIT_SECONDS COMMENT = 'Seconds the answered call waited in the queue',
    contacts.call_talk_seconds AS contacts.CALL_HANDLE_SECONDS COMMENT = 'Seconds from the answer to the end of the call',
    queue_intervals.interval_agents_on_shift AS queue_intervals.AGENTS_ON_SHIFT COMMENT = 'Agents on shift and off their meal break at the start of the half-hour',
    rosters.entry_worked_minutes AS rosters.WORKED_MINUTES COMMENT = 'Minutes worked in the entry, meal break excluded',
    telemarketing_calls.call_seconds AS telemarketing_calls.DURATION_SECONDS COMMENT = 'Seconds the telemarketing call lasted',
    outsourcer_invoices.invoice_net_eur AS outsourcer_invoices.NET_EUR COMMENT = 'Invoice amount before VAT, EUR'
  )
  DIMENSIONS (
    months.month AS months.MONTH_START WITH SYNONYMS ('month start', 'mês') COMMENT = 'First day of the month',
    months.month_label AS months.MONTH_LABEL COMMENT = 'Month as YYYY-MM',
    months.quarter AS months.QUARTER WITH SYNONYMS ('trimestre') COMMENT = 'Quarter as YYYYQn, e.g. 2025Q1',
    months.year AS months.YEAR WITH SYNONYMS ('ano'),
    months.is_complete_month AS months.IS_COMPLETE COMMENT = 'FALSE for the current, partial month (November 2026, to the 23rd)',

    days.calendar_day AS days.DAY WITH SYNONYMS ('date', 'day', 'data', 'dia') COMMENT = 'Calendar day',
    days.day_of_week AS days.DAY_OF_WEEK COMMENT = 'Day of the week, 1 = Monday to 7 = Sunday',
    days.day_name AS days.DAY_NAME WITH SYNONYMS ('weekday', 'dia da semana') COMMENT = 'segunda-feira, terça-feira, quarta-feira, quinta-feira, sexta-feira, sábado or domingo',
    days.is_weekend AS days.IS_WEEKEND COMMENT = 'TRUE on Saturdays and Sundays',
    days.is_working_day AS days.IS_WORKING_DAY WITH SYNONYMS ('business day', 'dia útil') COMMENT = 'TRUE on working days; weekends and public holidays are not',
    days.is_event_day AS days.IS_EVENT_DAY WITH SYNONYMS ('storm day', 'abnormal day', 'dia de evento')
      COMMENT = 'TRUE on days with contacts about a storm, a fire, the blackout, service still not restored after one, or the SIM-swap fraud wave',
    days.event_reasons AS days.EVENT_REASONS COMMENT = 'The event reasons of the day''s contacts, e.g. Falha de serviço (intempérie), Falha de serviço (apagão)',

    customers.customer_number AS customers.CUSTOMER_NUMBER COMMENT = 'Customer number',
    customers.segment AS customers.SEGMENT WITH SYNONYMS ('customer segment', 'segmento')
      COMMENT = 'Residencial - pacotes fixos, Residencial - móvel pós-pago, Residencial - pré-pago, Empresários em nome individual e micro empresas, Pequenas e médias empresas, Grandes empresas, Setor público',
    customers.segment_code AS customers.SEGMENT_CODE COMMENT = 'RES_BUNDLE, RES_MOBILE, RES_PREPAID, SOHO, SME, CORP or PUB',
    customers.party_type AS customers.PARTY_TYPE COMMENT = 'Pessoa singular or Organização',
    customers.customer_district AS customers.DISTRICT WITH SYNONYMS ('distrito') COMMENT = 'District of the customer''s address',
    customers.customer_h3_r7 AS customers.HOME_H3_R7 COMMENT = 'H3 cell of the customer''s address, resolution 7 (about 5 km2), for maps',

    queues.queue_code AS queues.QUEUE_CODE COMMENT = 'TECNICO, FATURACAO, COMERCIAL, RETENCAO, EMPRESAS (helpline), DIGITAL (chat and e-mail), RECLAMACOES, BACKOFFICE or OUTBOUND (telemarketing)',
    queues.queue_name AS queues.QUEUE_NAME WITH SYNONYMS ('queue', 'fila')
      COMMENT = 'Apoio técnico (avarias 24 horas), Faturação e pagamentos, Comercial e tarifários, Retenção, Linha Empresas, Chat e e-mail, Reclamações escritas, Back office de faturação (contestações) or Televendas',
    queues.queue_employer AS queues.EMPLOYER COMMENT = 'Who staffs the queue: SnowTelco or Atalaia Contact',
    queues.opening_hours AS queues.OPENING_HOURS COMMENT = 'Opening hours, e.g. Todos os dias, 08:00-24:00',
    queues.is_voice_queue AS queues.IS_VOICE_QUEUE COMMENT = 'TRUE for the five helpline queues that take calls',

    agents.staff_number AS agents.STAFF_NUMBER WITH SYNONYMS ('agent', 'employee number', 'número de colaborador') COMMENT = 'SNW-nnnnn for SnowTelco, ATC-nnnnn for Atalaia Contact',
    agents.agent_role AS agents.ROLE WITH SYNONYMS ('role', 'função') COMMENT = 'Assistente (agent) or Supervisor',
    agents.agent_employer AS agents.EMPLOYER WITH SYNONYMS ('employer', 'outsourced or in-house', 'entidade empregadora') COMMENT = 'SnowTelco or Atalaia Contact (the outsourcer)',
    agents.contact_centre_site AS agents.SITE WITH SYNONYMS ('site', 'centro') COMMENT = 'Centro de Apoio ao Cliente SnowTelco - Lisboa, Atalaia Contact - Centro do Porto or Atalaia Contact - Centro da Covilhã',
    agents.site_city AS agents.CITY COMMENT = 'Lisboa, Porto or Covilhã',
    agents.agent_queue AS agents.QUEUE_NAME COMMENT = 'Queue the person works in',
    agents.contract_type AS agents.CONTRACT WITH SYNONYMS ('contract', 'contrato') COMMENT = 'Sem termo (permanent) or A termo (fixed-term, hired for the peak months)',
    agents.is_part_time AS agents.IS_PART_TIME COMMENT = 'TRUE for part-time contracts (25 h a week)',
    agents.hire_date AS agents.HIRE_DATE COMMENT = 'First day of employment',
    agents.leave_date AS agents.LEAVE_DATE COMMENT = 'Day the person left; NULL while employed',
    agents.agent_status AS agents.STATUS COMMENT = 'Ativo or Cessado at the end of the data',

    contacts.contact_number AS contacts.CONTACT_NUMBER COMMENT = 'Contact number, e.g. INT-20260128-4478129915',
    contacts.channel AS contacts.CHANNEL WITH SYNONYMS ('contact channel', 'canal')
      COMMENT = 'Linha de apoio (helpline), Chat, E-mail, Loja (shop), App Snow, Livro de Reclamações or ANACOM',
    contacts.reason AS contacts.REASON WITH SYNONYMS ('contact reason', 'motivo') COMMENT = 'Contact reason, e.g. Dúvida sobre fatura, Avaria técnica, Falha de serviço (intempérie)',
    contacts.contact_outcome AS contacts.OUTCOME WITH SYNONYMS ('outcome', 'resultado')
      COMMENT = 'Helpline: Atendida, Atendimento automático (IVR), Chamada de retorno pedida, Desistiu (hung up and did not call again), Encerrada (fim do horário); chats: Resolvido pelo assistente virtual, Transferido para um assistente, Pedido de contacto (fora do horário dos assistentes); e-mails: Respondido, Por responder; Atendido na loja, Tratado na App Snow, Reclamação registada',
    contacts.start_hour AS contacts.START_HOUR COMMENT = 'Hour of the day the contact started (0 to 23)',
    contacts.contact_start AS contacts.START_TS COMMENT = 'Start of the contact (a call''s arrival), Lisbon time',
    contacts.is_contact_centre_channel AS contacts.IS_CONTACT_CENTRE_CHANNEL COMMENT = 'TRUE for the helpline, chat and e-mail',
    contacts.is_handled_by_agent AS contacts.IS_HANDLED_BY_AGENT COMMENT = 'TRUE when an agent handled the contact (answered the call, took over the chat, replied to the e-mail)',
    contacts.is_resolved_first_contact AS contacts.IS_RESOLVED_FIRST_CONTACT COMMENT = 'For contacts an agent handled: TRUE when no trouble ticket and no written contestation followed',
    contacts.is_answered_within_60s AS contacts.IS_ANSWERED_WITHIN_60S COMMENT = 'TRUE when the call was answered within 60 seconds',
    contacts.call_attempts AS contacts.CALL_ATTEMPTS COMMENT = 'Helpline call attempts: 1, or 2-3 when the caller hung up and called again',
    contacts.has_ticket AS contacts.HAS_TICKET COMMENT = 'TRUE when the contact opened a trouble ticket',
    contacts.ticket_number AS contacts.TICKET_NUMBER COMMENT = 'Trouble ticket opened from the contact',
    contacts.bill_inquiry_type AS contacts.BILL_INQUIRY_TYPE COMMENT = 'Pedido de informação sobre fatura, Contestação de fatura or Contestação de fatura por escrito',
    contacts.has_written_contestation AS contacts.HAS_WRITTEN_CONTESTATION COMMENT = 'TRUE when the bill was contested in writing',
    contacts.journey AS CASE WHEN contacts.REASON IN ('Dúvida sobre fatura', 'Contestação de fatura', 'Reclamação de preço') THEN 'Faturação e pagamentos'
                             WHEN contacts.REASON IN ('Avaria técnica', 'Cobertura de rede', 'Equipamento', 'Reclamação: serviço ainda não reposto')
                               OR contacts.REASON LIKE 'Falha de serviço%' THEN 'Avarias e falhas de serviço'
                             WHEN contacts.REASON IN ('Alteração de tarifário', 'Informações comerciais') THEN 'Tarifários e ofertas'
                             WHEN contacts.REASON = 'Pedido de cancelamento' THEN 'Cancelamento'
                             WHEN contacts.REASON LIKE 'Reclamação escrita%' THEN 'Reclamação escrita'
                             WHEN contacts.REASON LIKE '%SIM swap%' THEN 'Fraude'
                             ELSE 'Outro' END
      WITH SYNONYMS ('customer journey', 'jornada do cliente')
      COMMENT = 'The customer journey the contact reason belongs to: Faturação e pagamentos (bills, contestations, prices), Avarias e falhas de serviço (faults, coverage, equipment, outages), Tarifários e ofertas (plan changes, sales information), Cancelamento, Reclamação escrita or Fraude (suspected SIM swap)',

    tickets.ticket_number AS tickets.TICKET_NUMBER COMMENT = 'Ticket number, e.g. TT-20250129-640030',
    tickets.ticket_type AS tickets.TICKET_TYPE WITH SYNONYMS ('ticket type', 'tipo de ticket') COMMENT = 'Avaria (fault), Equipamento (equipment) or Fraude (fraud)',
    tickets.ticket_reason AS tickets.REASON WITH SYNONYMS ('fault reason', 'motivo da avaria')
      COMMENT = 'Avaria técnica, Cobertura de rede, Equipamento, Falha de serviço (apagão), Falha de serviço (intempérie), Falha de serviço (incêndio) or Fraude: subscrição com identidade usurpada',
    tickets.ticket_severity AS tickets.SEVERITY WITH SYNONYMS ('severity', 'gravidade') COMMENT = 'Crítica, Alta, Média or Baixa',
    tickets.ticket_event AS tickets.EVENT WITH SYNONYMS ('storm', 'fire', 'tempestade', 'incêndio')
      COMMENT = 'Storm or fire behind a service failure, e.g. tempestade Kristin, depressão Martinho, incêndio de Arganil; NULL otherwise',
    tickets.ticket_impact AS tickets.IMPACT COMMENT = 'For a storm or fire: Acesso fixo cortado (fixed access cut) or Site móvel sem serviço (serving mobile site down)',
    tickets.ticket_contact_channel AS tickets.CONTACT_CHANNEL COMMENT = 'Channel of the contact that opened the ticket: Linha de apoio, Chat, E-mail, Loja or App Snow',
    tickets.ticket_opened AS tickets.OPENED_TS COMMENT = 'When the trouble was reported, Lisbon time',
    tickets.is_ticket_open AS tickets.IS_OPEN COMMENT = 'TRUE when the ticket was still open at the end of the data',
    tickets.is_restored_within_24h AS tickets.IS_RESTORED_WITHIN_24H COMMENT = 'TRUE when service came back within 24 hours of the report',

    ticket_backlog.backlog_age_band AS ticket_backlog.AGE_BAND WITH SYNONYMS ('ticket age', 'antiguidade')
      COMMENT = 'How long the ticket had been open at the month end: Até 1 dia, 1 a 3 dias, 3 a 7 dias or Mais de 7 dias',
    ticket_backlog.backlog_age_band_order AS ticket_backlog.AGE_BAND_ORDER COMMENT = '1 to 4, the age bands in order',
    ticket_backlog.backlog_ticket_type AS ticket_backlog.TICKET_TYPE COMMENT = 'Avaria, Equipamento or Fraude',
    ticket_backlog.backlog_reason AS ticket_backlog.REASON COMMENT = 'Reason of the open ticket',

    complaints.complaint_number AS complaints.COMPLAINT_NUMBER COMMENT = 'Complaint reference, e.g. LRE-2025-0012345 (electronic book), LRF- (paper book) or ANACOM-',
    complaints.complaint_channel AS complaints.CHANNEL WITH SYNONYMS ('complaint channel', 'canal da reclamação')
      COMMENT = 'Livro de Reclamações Eletrónico, Livro de Reclamações em papel or Serviço de reclamações da ANACOM',
    complaints.complaint_subject AS complaints.SUBJECT WITH SYNONYMS ('complaint subject', 'assunto', 'tema')
      COMMENT = 'ANACOM complaint subject: Faturação, Avarias, Contratação, Assistência técnica, Cessação do contrato, Portabilidade or Atendimento',
    complaints.complaint_cause AS complaints.CAUSE WITH SYNONYMS ('complaint cause', 'causa')
      COMMENT = 'What it was about, e.g. contestação de fatura, avaria repetida em menos de 30 dias, serviço fixo ainda não reposto depois da tempestade, atualização de preços',
    complaints.complaint_about AS complaints.ABOUT COMMENT = 'Interaction it refers to: Avaria, Fatura contestada, Visita técnica, Carta de atualização de preços or Pedido de cessação',
    complaints.complaint_outcome_kind AS complaints.OUTCOME_KIND WITH SYNONYMS ('upheld', 'resultado da reclamação')
      COMMENT = 'Procedente (upheld), Parcialmente procedente, Improcedente (not upheld) or Esclarecimento (explained or resolved); NULL while unanswered',
    complaints.complaint_outcome AS complaints.OUTCOME COMMENT = 'The reply, e.g. Procedente: valor creditado (12,40 € sem IVA)',
    complaints.is_complaint_replied AS complaints.IS_REPLIED COMMENT = 'TRUE once replied',
    complaints.is_replied_on_time AS complaints.IS_REPLIED_ON_TIME COMMENT = 'TRUE when replied within 15 working days (DL 156/2005)',
    complaints.is_complaint_overdue AS complaints.IS_OVERDUE COMMENT = 'TRUE when still unanswered after its due date at the end of the data',
    complaints.reply_task_status AS complaints.REPLY_TASK_STATUS COMMENT = 'Concluída, Concluída fora do prazo, Em atraso or Em curso',

    callbacks.callback_number AS callbacks.CALLBACK_NUMBER COMMENT = 'Callback ID, e.g. RET-20260130-4478129915',
    callbacks.request_channel AS callbacks.REQUEST_CHANNEL WITH SYNONYMS ('asked in', 'pedido em') COMMENT = 'Where the customer asked for the callback: Linha de apoio or Chat',
    callbacks.callback_requested_at AS callbacks.REQUESTED_TS COMMENT = 'When the customer asked for the callback',
    callbacks.callback_start AS callbacks.START_TS COMMENT = 'Start of the callback call, Lisbon time',
    callbacks.callback_working_days AS callbacks.WORKING_DAYS COMMENT = 'Working days after the request day up to the callback day (the law allows 2)',
    callbacks.is_callback_on_time AS callbacks.IS_ON_TIME COMMENT = 'TRUE when made within 2 working days of the request',

    queue_intervals.interval_start AS queue_intervals.INTERVAL_START COMMENT = 'Start of the half-hour, Lisbon time',
    queue_intervals.half_hour AS queue_intervals.HALF_HOUR WITH SYNONYMS ('time of day', 'meia hora') COMMENT = 'Time of day the half-hour starts, e.g. 09:30',

    rosters.entry_number AS rosters.ENTRY_NUMBER COMMENT = 'Roster entry ID, e.g. TRN-ATC-00265-20260130',
    rosters.entry_kind AS rosters.ENTRY_KIND WITH SYNONYMS ('roster entry type', 'tipo') COMMENT = 'Turno (shift), Formação (training), Férias (leave) or Ausência (absence)',
    rosters.is_overtime AS rosters.IS_OVERTIME COMMENT = 'TRUE for a shift worked as overtime (trabalho suplementar)',
    rosters.shift_start AS rosters.START_TS COMMENT = 'Start of the entry, Lisbon time',
    rosters.shift_end AS rosters.END_TS COMMENT = 'End of the entry, Lisbon time',

    pay_slips.pay_slip_number AS pay_slips.PAY_SLIP_NUMBER COMMENT = 'Pay slip ID, e.g. RV-SNW-00444-202411',
    pay_slips.is_full_month AS pay_slips.IS_FULL_MONTH COMMENT = 'TRUE for a month after the hiring month and before the leaving month',
    pay_slips.has_subsidy AS pay_slips.HAS_SUBSIDY COMMENT = 'TRUE when the slip carries the holiday (June) or Christmas (November) subsidy',

    outsourcer_invoices.invoice_number AS outsourcer_invoices.INVOICE_NUMBER COMMENT = 'Invoice number, e.g. ATC FT 2025/012',
    outsourcer_invoices.invoice_date AS outsourcer_invoices.INVOICE_DATE COMMENT = 'Invoice date',
    outsourcer_invoices.paid_date AS outsourcer_invoices.PAID_DATE COMMENT = 'Day SnowTelco paid it; NULL while unpaid',

    telemarketing_calls.campaign_code AS telemarketing_calls.CAMPAIGN_CODE COMMENT = 'Marketing campaign ID',
    telemarketing_calls.campaign_name AS telemarketing_calls.CAMPAIGN_NAME WITH SYNONYMS ('campaign', 'campanha') COMMENT = 'Marketing campaign name',
    telemarketing_calls.is_responded AS telemarketing_calls.IS_RESPONDED COMMENT = 'TRUE when the customer responded to the campaign',

    roaming_alerts.alert_kind AS roaming_alerts.ALERT_KIND WITH SYNONYMS ('alert type', 'tipo de alerta')
      COMMENT = 'Limite de utilização razoável na UE (the month''s EU data limit reached) or Aviso de roaming permanente (the 14-day warning)',
    roaming_alerts.fair_use_limit_gb AS roaming_alerts.FAIR_USE_LIMIT_GB COMMENT = 'The month''s EU fair-use data limit the SMS names, GB',
    roaming_alerts.surcharge_eur_per_mb AS roaming_alerts.SURCHARGE_EUR_PER_MB COMMENT = 'Surcharge quoted for data beyond the limit, EUR per MB excluding VAT',

    rule_statements.rule_code AS rule_statements.RULE_CODE WITH SYNONYMS ('rule', 'regra')
      COMMENT = 'Rule ID, e.g. CC-ESPERA-60S, CC-RETORNO, UE-AVISO, UE-SOBRETAXA, RP-AVISO, RP-SOBRETAXA, CESS-ENCARGO, CRED-24H, DR-SUSPENSAO, SP-R01, RH-JORNADA',
    rule_statements.rule_name AS rule_statements.RULE_NAME COMMENT = 'Rule name, e.g. Espera máxima de 60 segundos',
    rule_statements.rule_description AS rule_statements.RULE_DESCRIPTION COMMENT = 'What the rule does, with its legal basis where it has one',
    rule_statements.rule_domain AS rule_statements.RULE_DOMAIN WITH SYNONYMS ('policy domain', 'domínio')
      COMMENT = 'Atendimento ao cliente, Faturação e cobranças, Utilização e roaming, Fidelização, Parceiros e comissões or Recursos humanos do contact center',
    rule_statements.trigger_event AS rule_statements.TRIGGER_EVENT COMMENT = 'Event that triggers the rule',
    rule_statements.decision_point AS rule_statements.DECISION_POINT COMMENT = 'System that evaluates the rule',
    rule_statements.enforcement_point AS rule_statements.ENFORCEMENT_POINT COMMENT = 'Where the rule''s actions take effect',
    rule_statements.statement_kind AS rule_statements.STATEMENT_KIND COMMENT = 'Condição (condition) or Ação (action)',
    rule_statements.statement_sequence AS rule_statements.SEQUENCE_NUMBER COMMENT = 'Order of the condition or action in the rule',
    rule_statements.condition_group AS rule_statements.CONDITION_GROUP COMMENT = 'Conditions in a group are OR-ed, groups are AND-ed',
    rule_statements.is_negated AS rule_statements.IS_NEGATED COMMENT = 'TRUE for a negated condition',
    rule_statements.statement_text AS rule_statements.STATEMENT_TEXT COMMENT = 'Variable, operator and value, e.g. espera_prevista_s > 60',
    rule_statements.statement_description AS rule_statements.DESCRIPTION COMMENT = 'The statement in words',
    rule_statements.value_text AS rule_statements.VALUE_TEXT COMMENT = 'Value of the statement',
    rule_statements.reference_code AS rule_statements.REFERENCE_CODE COMMENT = 'Code of the value in the reference rules, e.g. CARE_MAX_WAIT_S',
    rule_statements.value_source AS rule_statements.VALUE_SOURCE COMMENT = 'Where the value comes from: reference file, code, unit and legal basis',

    care_costs.employer AS care_costs.EMPLOYER WITH SYNONYMS ('employer', 'empregador') COMMENT = 'SnowTelco (in-house) or Atalaia Contact (the outsourcer)',
    care_automation.automation_channel AS care_automation.CHANNEL COMMENT = 'Linha de apoio (helpline), Chat or E-mail',
    care_automation.automation_reason AS care_automation.REASON COMMENT = 'Reason for the contact, e.g. Dúvida sobre fatura, Avaria técnica',
    care_automation.automation_class AS care_automation.AUTOMATION_CLASS WITH SYNONYMS ('what AI could do', 'classe de automação')
      COMMENT = 'Resolúvel por um agente de IA (bill questions, tariff changes, sales information, price complaints), Evitável com aviso proativo (contacts about an incident 15 minutes or more after it was raised) or Assistido por IA (the rest: an AI assistant helps the agent)',
    care_forecast_days.forecast_run AS care_forecast_days.FORECAST_RUN COMMENT = 'Teste (the backtest over the last two complete months, against what happened) or Previsão (the 14 days after the data)',
    care_forecast_days.forecast_day AS care_forecast_days.DAY COMMENT = 'Day forecast',
    care_forecast_days.forecast_day_kind AS care_forecast_days.DAY_KIND COMMENT = 'Dia útil, Sábado, Domingo or Feriado (a national public holiday)',
    care_forecasts.staffing_run AS care_forecasts.FORECAST_RUN COMMENT = 'Teste or Previsão, as forecast_run',
    care_forecasts.staffing_day AS care_forecasts.INTERVAL_DAY COMMENT = 'Day of the half-hour',
    care_forecasts.staffing_half_hour AS care_forecasts.HALF_HOUR COMMENT = 'Time of day the half-hour starts, e.g. 09:30',
    care_forecasts.staffing_hour AS care_forecasts.INTERVAL_HOUR COMMENT = 'Hour of the day the half-hour is in (0 to 23)',
    care_forecasts.staffing_day_kind AS care_forecasts.DAY_KIND COMMENT = 'Dia útil, Sábado, Domingo or Feriado',
    care_forecasts.is_short_staffed AS care_forecasts.AGENTS_SHORT > 0 WITH SYNONYMS ('understaffed', 'short of agents')
      COMMENT = 'TRUE when fewer agents were on shift than the forecast needed (test only; NULL after the data)'
  )
  METRICS (
    queue_intervals.offered_calls AS SUM(queue_intervals.CALLS_OFFERED) WITH SYNONYMS ('calls offered', 'chamadas oferecidas')
      COMMENT = 'Call attempts that reached a helpline queue; a caller who hangs up and calls again is offered again',
    queue_intervals.answered_calls AS SUM(queue_intervals.CALLS_ANSWERED) WITH SYNONYMS ('calls answered', 'chamadas atendidas')
      COMMENT = 'Calls an agent answered',
    queue_intervals.calls_answered_in_60s AS SUM(queue_intervals.ANSWERED_WITHIN_60S) COMMENT = 'Calls answered within 60 seconds',
    queue_intervals.abandoned_calls AS SUM(queue_intervals.CALLS_ABANDONED) WITH SYNONYMS ('calls abandoned', 'chamadas abandonadas')
      COMMENT = 'Attempts where the caller hung up while waiting or the end-of-hours message closed the call',
    queue_intervals.queue_callback_requests AS SUM(queue_intervals.CALLBACK_REQUESTS)
      COMMENT = 'Calls turned into a callback request because the wait would pass 60 s',
    queue_intervals.completed_callbacks AS SUM(queue_intervals.CALLBACKS_MADE) COMMENT = 'Callbacks started by the queue''s agents',
    queue_intervals.service_level_60s AS SUM(queue_intervals.ANSWERED_WITHIN_60S) / NULLIF(SUM(queue_intervals.CALLS_ANSWERED) + SUM(queue_intervals.CALLS_ABANDONED), 0)
      WITH SYNONYMS ('service level', 'SLA 60 s', 'nível de serviço')
      COMMENT = 'Calls answered within 60 s over calls answered or abandoned (callback requests excluded), as a decimal; SnowTelco staffs to 0.80',
    queue_intervals.abandonment_rate AS SUM(queue_intervals.CALLS_ABANDONED) / NULLIF(SUM(queue_intervals.CALLS_OFFERED), 0)
      WITH SYNONYMS ('abandon rate', 'taxa de abandono') COMMENT = 'Abandoned attempts over offered attempts, as a decimal',
    queue_intervals.average_speed_of_answer_s AS SUM(queue_intervals.WAIT_SECONDS) / NULLIF(SUM(queue_intervals.CALLS_ANSWERED), 0)
      WITH SYNONYMS ('ASA', 'mean wait', 'time to answer', 'tempo médio de espera') COMMENT = 'Mean seconds an answered call waited',
    queue_intervals.agent_hours_on_shift AS SUM(queue_intervals.AGENTS_ON_SHIFT) / 2
      COMMENT = 'Hours the helpline agents were on shift and off their meal break',
    queue_intervals.handled_hours AS SUM(queue_intervals.HANDLE_SECONDS) / 3600 COMMENT = 'Hours of conversation: answered calls and callbacks',
    queue_intervals.occupancy_of_shift_time AS SUM(queue_intervals.HANDLE_SECONDS) / NULLIF(SUM(queue_intervals.AGENTS_ON_SHIFT) * 1800, 0)
      WITH SYNONYMS ('occupancy', 'taxa de ocupação')
      COMMENT = 'Conversation time over the agents'' shift time (meal breaks excluded), as a decimal; divide by 0.85 for occupancy of available time as APCC reports it',
    queue_intervals.peak_agents_on_shift AS MAX(queue_intervals.AGENTS_ON_SHIFT) COMMENT = 'Most agents on shift in any half-hour',

    contacts.contact_count AS COUNT(contacts.CONTACT_ID) WITH SYNONYMS ('number of contacts', 'número de contactos') COMMENT = 'Customer contacts started in the period',
    contacts.agent_handled_contacts AS COUNT_IF(contacts.IS_HANDLED_BY_AGENT) COMMENT = 'Contacts an agent handled',
    contacts.first_contact_resolutions AS COUNT_IF(contacts.IS_RESOLVED_FIRST_CONTACT) COMMENT = 'Contacts an agent handled with no trouble ticket or written contestation after',
    contacts.first_contact_resolution_rate AS COUNT_IF(contacts.IS_RESOLVED_FIRST_CONTACT) / NULLIF(COUNT_IF(contacts.IS_HANDLED_BY_AGENT), 0)
      WITH SYNONYMS ('FCR', 'first call resolution', 'resolução ao primeiro contacto')
      COMMENT = 'Contacts resolved at first contact over contacts an agent handled, as a decimal',
    contacts.helpline_calls AS COUNT_IF(contacts.CHANNEL = 'Linha de apoio') WITH SYNONYMS ('inbound calls', 'chamadas recebidas') COMMENT = 'Calls to the helpline (each call once, however many attempts)',
    contacts.agent_answered_calls AS COUNT_IF(contacts.OUTCOME = 'Atendida') COMMENT = 'Helpline calls an agent answered',
    contacts.ivr_answered_calls AS COUNT_IF(contacts.OUTCOME = 'Atendimento automático (IVR)') COMMENT = 'Helpline calls the IVR answered (fault in the area, bill information)',
    contacts.given_up_calls AS COUNT_IF(contacts.OUTCOME = 'Desistiu') COMMENT = 'Helpline calls whose caller hung up and did not call again',
    contacts.avg_call_handling_minutes AS AVG(contacts.CALL_HANDLE_SECONDS) / 60
      WITH SYNONYMS ('AHT', 'average handling time', 'tempo médio de atendimento') COMMENT = 'Mean minutes from the answer to the end of an answered helpline call',
    contacts.avg_answer_wait_seconds AS AVG(contacts.ANSWER_WAIT_SECONDS) COMMENT = 'Mean seconds an answered call waited',
    contacts.callback_requests AS COUNT(contacts.CALLBACK_REQUESTED_TS) WITH SYNONYMS ('pedidos de chamada de retorno')
      COMMENT = 'Contacts where the customer asked for a callback, on the day of the contact (callbacks made are in callbacks)',
    contacts.contacts_with_ticket AS COUNT_IF(contacts.HAS_TICKET) COMMENT = 'Contacts that opened a trouble ticket',
    contacts.written_contestations AS COUNT_IF(contacts.HAS_WRITTEN_CONTESTATION) COMMENT = 'Contacts whose bill was contested in writing',
    contacts.unanswered_emails AS COUNT_IF(contacts.OUTCOME = 'Por responder') COMMENT = 'E-mails not yet answered',
    contacts.avg_email_reply_hours AS AVG(IFF(contacts.CHANNEL = 'E-mail', DATEDIFF(minute, contacts.START_TS, contacts.END_TS), NULL)) / 60
      COMMENT = 'Mean hours from an e-mail to its reply',
    contacts.contacting_customers AS COUNT(DISTINCT contacts.CUSTOMER_ID) COMMENT = 'Customers with at least one contact in the period',

    callbacks.callbacks_made AS COUNT(callbacks.CALLBACK_ID) WITH SYNONYMS ('callbacks', 'return calls made', 'chamadas de retorno feitas')
      COMMENT = 'Callbacks made in the period, on the day they were made',
    callbacks.late_callbacks AS COUNT_IF(NOT callbacks.IS_ON_TIME) COMMENT = 'Callbacks made more than 2 working days after the request',
    callbacks.callbacks_on_time_rate AS COUNT_IF(callbacks.IS_ON_TIME) / NULLIF(COUNT(callbacks.CALLBACK_ID), 0)
      COMMENT = 'Callbacks within 2 working days of the request over callbacks made, as a decimal (DL 134/2009)',
    callbacks.avg_hours_to_callback AS AVG(callbacks.HOURS_TO_CALLBACK) WITH SYNONYMS ('callback delay') COMMENT = 'Mean hours from the request to the callback',
    callbacks.avg_callback_minutes AS AVG(callbacks.DURATION_SECONDS) / 60 COMMENT = 'Mean minutes per callback call',

    rosters.shift_count AS COUNT_IF(rosters.ENTRY_KIND = 'Turno') WITH SYNONYMS ('shifts', 'turnos') COMMENT = 'Shifts worked',
    rosters.overtime_shifts AS COUNT_IF(rosters.IS_OVERTIME) COMMENT = 'Shifts worked as overtime',
    rosters.training_days AS COUNT_IF(rosters.ENTRY_KIND = 'Formação') COMMENT = 'Training days',
    rosters.leave_days AS COUNT_IF(rosters.ENTRY_KIND = 'Férias') WITH SYNONYMS ('holidays', 'férias') COMMENT = 'Days of leave',
    rosters.absence_days AS COUNT_IF(rosters.ENTRY_KIND = 'Ausência') WITH SYNONYMS ('sick days', 'ausências') COMMENT = 'Days absent (sickness or another reason)',
    rosters.worked_hours AS SUM(rosters.WORKED_MINUTES) / 60 COMMENT = 'Hours worked on shifts and training days, meal breaks excluded',
    rosters.shift_hours AS SUM(IFF(rosters.ENTRY_KIND = 'Turno', rosters.SPAN_MINUTES, 0)) / 60 COMMENT = 'Hours from the start to the end of shifts, meal breaks included',
    rosters.absenteeism_rate AS COUNT_IF(rosters.ENTRY_KIND = 'Ausência') / NULLIF(COUNT_IF(rosters.ENTRY_KIND IN ('Turno', 'Formação', 'Ausência')), 0)
      WITH SYNONYMS ('absenteeism', 'taxa de absentismo') COMMENT = 'Absence days over scheduled days (shifts, training days and absences), as a decimal',
    rosters.outsourced_share_of_shift_hours AS SUM(IFF(rosters.ENTRY_KIND = 'Turno' AND rosters.EMPLOYER = 'Atalaia Contact', rosters.SPAN_MINUTES, 0))
        / NULLIF(SUM(IFF(rosters.ENTRY_KIND = 'Turno', rosters.SPAN_MINUTES, 0)), 0)
      WITH SYNONYMS ('outsourcing share', 'peso do outsourcing') COMMENT = 'Shift hours at the outsourcer over all shift hours, as a decimal',

    staff_days.staff_headcount NON ADDITIVE BY (days.calendar_day) AS COUNT_IF(staff_days.IS_EMPLOYED)
      WITH SYNONYMS ('headcount', 'staff', 'efetivo') COMMENT = 'Agents and supervisors employed on the last day of the period',
    staff_days.agent_headcount NON ADDITIVE BY (days.calendar_day) AS COUNT_IF(staff_days.IS_EMPLOYED AND staff_days.ROLE = 'Assistente')
      WITH SYNONYMS ('agents', 'número de assistentes') COMMENT = 'Agents employed on the last day of the period',
    staff_days.supervisor_headcount NON ADDITIVE BY (days.calendar_day) AS COUNT_IF(staff_days.IS_EMPLOYED AND staff_days.ROLE = 'Supervisor')
      WITH SYNONYMS ('supervisors', 'número de supervisores') COMMENT = 'Supervisors employed on the last day of the period',
    staff_days.average_headcount AS COUNT_IF(staff_days.IS_EMPLOYED) / NULLIF(COUNT(DISTINCT staff_days.STAFF_DAY), 0)
      COMMENT = 'People employed on an average day of the period',
    staff_days.hires AS COUNT_IF(staff_days.IS_HIRING_DAY) WITH SYNONYMS ('new hires', 'admissões') COMMENT = 'People hired in the period',
    staff_days.leavers AS COUNT_IF(staff_days.IS_LEAVING_DAY) WITH SYNONYMS ('exits', 'saídas') COMMENT = 'People who left in the period',
    staff_days.turnover_rate AS COUNT_IF(staff_days.IS_LEAVING_DAY) / NULLIF(COUNT_IF(staff_days.IS_EMPLOYED) / NULLIF(COUNT(DISTINCT staff_days.STAFF_DAY), 0), 0)
      WITH SYNONYMS ('attrition', 'staff turnover', 'rotatividade') COMMENT = 'Leavers over average headcount in the period, as a decimal',

    agent_months.agent_month_count AS COUNT(agent_months.PERFORMANCE_ID) COMMENT = 'Agent months SID records performance for',
    agent_months.recorded_calls_answered AS SUM(agent_months.CALLS_ANSWERED) COMMENT = 'Helpline calls answered, as the agents'' monthly performance records them',
    agent_months.recorded_other_contacts AS SUM(agent_months.OTHER_CONTACTS) COMMENT = 'Chats, e-mails, callbacks, complaints, contestations and telemarketing calls handled, as recorded',
    agent_months.avg_monthly_shift_hours AS AVG(agent_months.SHIFT_HOURS) COMMENT = 'Mean hours on shift per agent and month',
    agent_months.avg_recorded_occupancy_pct AS AVG(agent_months.OCCUPANCY_PCT) COMMENT = 'Mean of the agents'' monthly occupancy, % (an unweighted average of agents)',

    pay_slips.pay_slip_count AS COUNT(pay_slips.PAY_SLIP_ID) COMMENT = 'Pay slips issued',
    pay_slips.gross_pay AS SUM(pay_slips.GROSS_PAY_EUR) WITH SYNONYMS ('payroll cost', 'massa salarial') COMMENT = 'Gross pay, EUR',
    pay_slips.base_pay_total AS SUM(pay_slips.BASE_PAY_EUR) COMMENT = 'Base pay, EUR',
    pay_slips.meal_allowances AS SUM(pay_slips.MEAL_ALLOWANCE_EUR) COMMENT = 'Meal allowances, EUR',
    pay_slips.subsidies AS SUM(pay_slips.HOLIDAY_PAY_EUR + pay_slips.CHRISTMAS_PAY_EUR) COMMENT = 'Holiday and Christmas subsidies, EUR',
    pay_slips.average_full_month_base_pay AS AVG(IFF(pay_slips.IS_FULL_MONTH AND NOT pay_slips.HAS_SUBSIDY, pay_slips.BASE_PAY_EUR, NULL))
      WITH SYNONYMS ('average salary', 'salário base médio') COMMENT = 'Mean monthly base pay over full months without a subsidy, EUR',

    outsourcer_invoices.invoiced_net AS SUM(outsourcer_invoices.NET_EUR) WITH SYNONYMS ('outsourcing cost', 'custo do outsourcing') COMMENT = 'Invoiced by Atalaia Contact before VAT, EUR',
    outsourcer_invoices.invoiced_vat AS SUM(outsourcer_invoices.VAT_EUR) COMMENT = 'VAT invoiced, EUR',
    outsourcer_invoices.invoiced_total AS SUM(outsourcer_invoices.TOTAL_EUR) COMMENT = 'Invoiced with VAT, EUR',
    outsourcer_invoices.billed_agent_hours AS SUM(outsourcer_invoices.AGENT_HOURS) COMMENT = 'Agent hours billed',
    outsourcer_invoices.billed_supervisor_hours AS SUM(outsourcer_invoices.SUPERVISOR_HOURS) COMMENT = 'Supervisor hours billed',
    outsourcer_invoices.average_hourly_rate AS SUM(outsourcer_invoices.NET_EUR) / NULLIF(SUM(outsourcer_invoices.AGENT_HOURS + outsourcer_invoices.SUPERVISOR_HOURS), 0)
      WITH SYNONYMS ('price per hour', 'preço por hora') COMMENT = 'Net invoiced per hour billed, EUR',
    outsourcer_invoices.unpaid_invoices AS COUNT_IF(outsourcer_invoices.PAID_DATE IS NULL) COMMENT = 'Invoices not yet paid',
    outsourcer_invoices.avg_days_to_pay AS AVG(DATEDIFF(day, outsourcer_invoices.INVOICE_DATE, outsourcer_invoices.PAID_DATE)) COMMENT = 'Mean days from invoice to payment',

    telemarketing_calls.telemarketing_call_count AS COUNT(telemarketing_calls.CALL_ID) COMMENT = 'Telemarketing calls made',
    telemarketing_calls.telemarketing_responses AS COUNT_IF(telemarketing_calls.IS_RESPONDED) COMMENT = 'Calls whose customer responded to the campaign',
    telemarketing_calls.telemarketing_response_rate AS COUNT_IF(telemarketing_calls.IS_RESPONDED) / NULLIF(COUNT(telemarketing_calls.CALL_ID), 0)
      WITH SYNONYMS ('response rate', 'taxa de resposta') COMMENT = 'Responses over telemarketing calls, as a decimal',
    telemarketing_calls.avg_telemarketing_call_minutes AS AVG(telemarketing_calls.DURATION_SECONDS) / 60 COMMENT = 'Mean minutes per telemarketing call',

    roaming_alerts.roaming_alert_count AS COUNT(roaming_alerts.ALERT_ID) COMMENT = 'Roaming SMS alerts sent',
    roaming_alerts.fair_use_alerts AS COUNT_IF(roaming_alerts.ALERT_KIND = 'Limite de utilização razoável na UE') COMMENT = 'Alerts that the month''s EU fair-use data limit was reached',
    roaming_alerts.permanent_roaming_warnings AS COUNT_IF(roaming_alerts.ALERT_KIND = 'Aviso de roaming permanente') COMMENT = 'Permanent-roaming warnings (14 days before a surcharge)',
    roaming_alerts.alerted_customers AS COUNT(DISTINCT roaming_alerts.CUSTOMER_ID) COMMENT = 'Customers who received an alert',

    rule_statements.rule_count AS COUNT(DISTINCT rule_statements.RULE_CODE) COMMENT = 'Business rules',
    rule_statements.statement_count AS COUNT(rule_statements.STATEMENT_ID) COMMENT = 'Conditions and actions of the rules',

    tickets.ticket_count AS COUNT(tickets.TICKET_ID) WITH SYNONYMS ('tickets opened', 'number of tickets', 'tickets abertos') COMMENT = 'Trouble tickets opened',
    tickets.fault_tickets AS COUNT_IF(tickets.TICKET_TYPE = 'Avaria') WITH SYNONYMS ('fault reports', 'avarias reportadas')
      COMMENT = 'Fault tickets: technical faults, coverage and service failures',
    tickets.equipment_tickets AS COUNT_IF(tickets.TICKET_TYPE = 'Equipamento') COMMENT = 'Equipment tickets (routers, TV boxes, handsets)',
    tickets.fraud_tickets AS COUNT_IF(tickets.TICKET_TYPE = 'Fraude') COMMENT = 'Fraud tickets (the cases are in SV_RISK)',
    tickets.service_failure_tickets AS COUNT_IF(tickets.REASON LIKE 'Falha de serviço%') COMMENT = 'Tickets about a service failure in a storm, a fire or the blackout',
    tickets.avg_hours_to_restore AS AVG(tickets.HOURS_TO_RESTORE) WITH SYNONYMS ('time to restore', 'MTTR', 'tempo de reposição')
      COMMENT = 'Mean hours from the report to service restored, over restored tickets',
    tickets.restored_within_24h_rate AS COUNT_IF(tickets.IS_RESTORED_WITHIN_24H) / NULLIF(COUNT(tickets.RESTORED_TS), 0)
      COMMENT = 'Tickets restored within 24 hours over tickets restored, as a decimal',
    tickets.tickets_with_repair_visit AS COUNT(tickets.REPAIR_WORK_ORDER_ID) COMMENT = 'Tickets a technician went out for (a repair work order)',
    tickets.tickets_still_open AS COUNT_IF(tickets.IS_OPEN) COMMENT = 'Tickets of the period still open at the end of the data',

    ticket_backlog.open_tickets AS COUNT(ticket_backlog.TICKET_ID) WITH SYNONYMS ('ticket backlog', 'tickets em aberto')
      COMMENT = 'Tickets open at the month end; read one month at a time',
    ticket_backlog.avg_open_ticket_days AS AVG(ticket_backlog.DAYS_OPEN) COMMENT = 'Mean days the open tickets had been open at the month end',
    ticket_backlog.tickets_open_over_7_days AS COUNT_IF(ticket_backlog.AGE_BAND_ORDER = 4) COMMENT = 'Tickets open for more than 7 days at the month end',

    complaints.complaint_count AS COUNT(complaints.COMPLAINT_ID) WITH SYNONYMS ('written complaints', 'reclamações escritas') COMMENT = 'Written complaints filed',
    complaints.complaints_replied AS COUNT_IF(complaints.IS_REPLIED) COMMENT = 'Complaints replied',
    complaints.complaints_replied_on_time AS COUNT_IF(complaints.IS_REPLIED_ON_TIME) COMMENT = 'Complaints replied within 15 working days',
    complaints.on_time_reply_rate AS COUNT_IF(complaints.IS_REPLIED_ON_TIME) / NULLIF(COUNT_IF(complaints.IS_REPLIED), 0)
      WITH SYNONYMS ('replied within 15 working days', 'respostas no prazo') COMMENT = 'Complaints replied within 15 working days over complaints replied, as a decimal',
    complaints.avg_working_days_to_reply AS AVG(complaints.WORKING_DAYS_TO_REPLY) COMMENT = 'Mean working days from filing to the reply',
    complaints.complaints_awaiting_reply AS COUNT_IF(NOT complaints.IS_REPLIED) COMMENT = 'Complaints not yet replied at the end of the data',
    complaints.overdue_complaints AS COUNT_IF(complaints.IS_OVERDUE) COMMENT = 'Complaints still unanswered after their due date at the end of the data',
    complaints.upheld_complaints AS COUNT_IF(complaints.OUTCOME_KIND IN ('Procedente', 'Parcialmente procedente')) COMMENT = 'Complaints upheld in full or in part',
    complaints.upheld_rate AS COUNT_IF(complaints.OUTCOME_KIND IN ('Procedente', 'Parcialmente procedente')) / NULLIF(COUNT(complaints.OUTCOME_KIND), 0)
      COMMENT = 'Complaints upheld in full or in part over complaints replied, as a decimal',

    agents_per_supervisor AS staff_days.agent_headcount / NULLIF(staff_days.supervisor_headcount, 0)
      WITH SYNONYMS ('span of control', 'rácio assistentes por supervisor') COMMENT = 'Agents over supervisors employed on the last day of the period',
    plan_months.service_level_60s_plan AS AVG(plan_months.SERVICE_LEVEL_60S_TARGET)
      COMMENT = 'The annual plan''s target for calls answered within 60 seconds, as a decimal: compare with service_level_60s',
    plan_months.complaint_count_plan AS SUM(plan_months.COMPLAINTS_TARGET)
      COMMENT = 'The annual plan''s ceiling for written complaints in the period: compare with complaint_count',

    care_costs.care_cost_eur AS SUM(care_costs.COST_EUR) WITH SYNONYMS ('contact centre cost', 'custo do atendimento')
      COMMENT = 'What the contact centre cost: SnowTelco''s agents at their gross pay plus Atalaia Contact''s invoices before VAT, EUR',
    care_costs.cost_per_handled_contact AS SUM(care_costs.COST_EUR) / NULLIF(SUM(care_costs.AGENT_CONTACTS), 0) WITH SYNONYMS ('cost per contact')
      COMMENT = 'Cost over the contacts the agents handled, EUR',
    care_costs.care_cost_hours AS SUM(care_costs.WORKED_HOURS) COMMENT = 'Hours the agents and supervisors worked on the roster',
    care_costs.care_cost_contacts AS SUM(care_costs.AGENT_CONTACTS) COMMENT = 'Contacts the agents handled',

    care_automation.automation_contacts AS SUM(care_automation.CONTACTS) COMMENT = 'Contact-centre contacts (helpline, chat, e-mail)',
    care_automation.automation_agent_contacts AS SUM(care_automation.AGENT_CONTACTS) COMMENT = 'Of them, handled by an agent',
    care_automation.automation_cost_eur AS SUM(care_automation.COST_EUR) COMMENT = 'Agent cost of those contacts at the month''s cost per contact handled, EUR',
    care_automation.automation_agent_hours AS SUM(care_automation.AGENT_HOURS) COMMENT = 'Agent hours of those contacts at the month''s worked hours per contact handled',
    care_automation.ai_resolvable_contacts AS SUM(IFF(care_automation.AUTOMATION_CLASS = 'Resolúvel por um agente de IA', care_automation.CONTACTS, 0))
      WITH SYNONYMS ('contacts an AI agent could resolve') COMMENT = 'Routine requests an AI agent could resolve end to end: bill questions, tariff changes, sales information, price complaints',
    care_automation.notice_avoidable_contacts AS SUM(IFF(care_automation.AUTOMATION_CLASS = 'Evitável com aviso proativo', care_automation.CONTACTS, 0))
      WITH SYNONYMS ('contacts a notice would pre-empt') COMMENT = 'Contacts about an incident that came 15 minutes or more after it was raised, which a notice sent by then would have reached first',
    care_automation.ai_addressable_share AS SUM(IFF(care_automation.AUTOMATION_CLASS <> 'Assistido por IA', care_automation.CONTACTS, 0)) / NULLIF(SUM(care_automation.CONTACTS), 0)
      COMMENT = 'Share of the contacts an AI agent could resolve or a notice would pre-empt, as a decimal',
    care_automation.ai_addressable_cost_eur AS SUM(IFF(care_automation.AUTOMATION_CLASS <> 'Assistido por IA', care_automation.COST_EUR, 0))
      COMMENT = 'Agent cost of the contacts an AI agent could resolve or a notice would pre-empt, EUR',
    care_automation.saving_30pct_eur AS 0.30 * SUM(IFF(care_automation.AUTOMATION_CLASS <> 'Assistido por IA', care_automation.COST_EUR, 0))
      COMMENT = 'Scenario: agent cost saved if AI took on 30% of those contacts, EUR',
    care_automation.saving_45pct_eur AS 0.45 * SUM(IFF(care_automation.AUTOMATION_CLASS <> 'Assistido por IA', care_automation.COST_EUR, 0))
      COMMENT = 'Scenario: agent cost saved if AI took on 45% of those contacts (the low end of an industry review''s 45-60% care productivity), EUR',
    care_automation.saving_60pct_eur AS 0.60 * SUM(IFF(care_automation.AUTOMATION_CLASS <> 'Assistido por IA', care_automation.COST_EUR, 0))
      COMMENT = 'Scenario: agent cost saved if AI took on 60% of those contacts (the high end of an industry review''s 45-60% range), EUR',
    care_automation.hours_saved_45pct AS 0.45 * SUM(IFF(care_automation.AUTOMATION_CLASS <> 'Assistido por IA', care_automation.AGENT_HOURS, 0))
      COMMENT = 'Scenario: agent hours freed if AI took on 45% of those contacts',

    care_forecast_days.forecast_new_calls AS SUM(care_forecast_days.FORECAST_CALLS) WITH SYNONYMS ('forecast calls', 'chamadas previstas')
      COMMENT = 'Routine new calls the model forecast (first attempts; calls about storms, fires, the blackout or SIM swaps are not forecast)',
    care_forecast_days.forecast_low_calls AS SUM(care_forecast_days.FORECAST_LOW) COMMENT = 'Lower end of the forecast''s 90% interval, day by day',
    care_forecast_days.forecast_high_calls AS SUM(care_forecast_days.FORECAST_HIGH) COMMENT = 'Upper end of the forecast''s 90% interval, day by day',
    care_forecast_days.baseline_new_calls AS SUM(care_forecast_days.BASELINE_CALLS) COMMENT = 'The baseline: the same queue and kind of day over the 28 days the model learned last',
    care_forecast_days.routine_new_calls AS SUM(care_forecast_days.ROUTINE_CALLS) COMMENT = 'Routine new calls that came (test only)',
    care_forecast_days.event_new_calls AS SUM(care_forecast_days.EVENT_CALLS) COMMENT = 'New calls about an event that came (test only), which the forecast leaves out',
    care_forecast_days.forecast_error_rate AS SUM(ABS(care_forecast_days.FORECAST_CALLS - care_forecast_days.ROUTINE_CALLS)) / NULLIF(SUM(care_forecast_days.ROUTINE_CALLS), 0)
      WITH SYNONYMS ('forecast accuracy', 'WAPE', 'forecast error') COMMENT = 'The forecast''s error by day: the absolute misses over the calls that came (WAPE), as a decimal; test only',
    care_forecast_days.baseline_error_rate AS SUM(ABS(care_forecast_days.BASELINE_CALLS - care_forecast_days.ROUTINE_CALLS)) / NULLIF(SUM(care_forecast_days.ROUTINE_CALLS), 0)
      COMMENT = 'The baseline''s error by day, the same way, as a decimal',
    care_forecast_days.forecast_bias AS SUM(IFF(care_forecast_days.ROUTINE_CALLS IS NULL, NULL, care_forecast_days.FORECAST_CALLS - care_forecast_days.ROUTINE_CALLS)) / NULLIF(SUM(care_forecast_days.ROUTINE_CALLS), 0)
      COMMENT = 'How far the forecast ran over (positive) or under (negative) the calls that came, as a decimal',
    care_forecast_days.forecast_interval_hit_rate AS AVG(IFF(care_forecast_days.IS_OPEN AND care_forecast_days.ROUTINE_CALLS IS NOT NULL, IFF(care_forecast_days.ROUTINE_CALLS BETWEEN care_forecast_days.FORECAST_LOW AND care_forecast_days.FORECAST_HIGH, 1, 0), NULL))
      COMMENT = 'Share of the open days whose calls fell inside the forecast''s 90% interval, as a decimal',

    care_forecasts.agent_hours_needed AS SUM(care_forecasts.AGENTS_NEEDED) / 2 WITH SYNONYMS ('required agent hours', 'horas de assistente necessárias')
      COMMENT = 'Agent-hours on shift the forecast needs (Erlang C for 80% within 60 s, 15% shrinkage)',
    care_forecasts.baseline_agent_hours_needed AS SUM(care_forecasts.BASELINE_AGENTS_NEEDED) / 2 COMMENT = 'Agent-hours the baseline needs, by the same rule',
    care_forecasts.agent_hours_needed_in_hindsight AS SUM(care_forecasts.AGENTS_NEEDED_IN_HINDSIGHT) / 2 COMMENT = 'Agent-hours the calls that came (routine and about events) needed, by the same rule (test only)',
    care_forecasts.agent_hours_rostered AS SUM(care_forecasts.AGENTS_ON_SHIFT) / 2 COMMENT = 'Agent-hours on shift (test only)',
    care_forecasts.agent_hours_short AS SUM(care_forecasts.AGENTS_SHORT) / 2 WITH SYNONYMS ('staffing gap', 'agent-hours missing')
      COMMENT = 'Agent-hours the forecast needed beyond those on shift, half-hour by half-hour (test only)',
    care_forecasts.short_staffed_half_hours AS SUM(IFF(care_forecasts.AGENTS_SHORT > 0, 1, 0)) COMMENT = 'Open half-hours with fewer agents on shift than the forecast needed (test only)',
    care_forecasts.open_half_hours AS SUM(IFF(care_forecasts.IS_OPEN, 1, 0)) COMMENT = 'Half-hours the queues were open',
    care_forecasts.forecast_service_level_60s AS SUM(IFF(care_forecasts.IS_OPEN, care_forecasts.ANSWERED_WITHIN_60S, 0)) / NULLIF(SUM(IFF(care_forecasts.IS_OPEN, care_forecasts.CALLS_ANSWERED + care_forecasts.CALLS_ABANDONED, 0)), 0)
      COMMENT = 'Calls answered within 60 s over calls answered or abandoned while the queue was open (the end-of-hours message aside), as a decimal (test only)',
    care_forecasts.missed_half_hours AS SUM(IFF(care_forecasts.IS_OPEN AND care_forecasts.ANSWERED_WITHIN_60S / NULLIF(care_forecasts.CALLS_ANSWERED + care_forecasts.CALLS_ABANDONED, 0) < 0.8, 1, 0))
      COMMENT = 'Open half-hours that answered under 80% of their calls within 60 s (test only)',
    care_forecasts.missed_flagged_share AS SUM(IFF(care_forecasts.IS_OPEN AND care_forecasts.AGENTS_SHORT > 0 AND care_forecasts.ANSWERED_WITHIN_60S / NULLIF(care_forecasts.CALLS_ANSWERED + care_forecasts.CALLS_ABANDONED, 0) < 0.8, 1, 0))
      / NULLIF(SUM(IFF(care_forecasts.IS_OPEN AND care_forecasts.ANSWERED_WITHIN_60S / NULLIF(care_forecasts.CALLS_ANSWERED + care_forecasts.CALLS_ABANDONED, 0) < 0.8, 1, 0)), 0)
      COMMENT = 'Of the open half-hours that missed 80% within 60 s, the share the forecast had flagged short of agents beforehand, as a decimal',
    care_forecasts.peak_agents_needed AS MAX(care_forecasts.AGENTS_NEEDED) COMMENT = 'Most agents the forecast needs on shift in any one half-hour'
  )
  COMMENT = 'SnowTelco customer contacts and contact centre on a SID-compliant model: contacts in every channel, the helpline queues and their service levels, agents and supervisors of SnowTelco and the outsourcer, rosters, headcount, pay, the outsourcer''s invoices, telemarketing, roaming alerts, the business rules, trouble tickets with the tickets open at each month end, and written complaints with their replies.'
  AI_SQL_GENERATION 'The business case for AI (care_costs, care_automation) is by month: care_costs gives what the contact centre cost by employer (SnowTelco at its gross pay, Atalaia Contact at its invoices); care_automation classes every helpline, chat and e-mail contact by automation_class with the agent cost of those agents handled. The saving_* metrics are scenarios at fixed shares (30%, 45%, 60%) of the contacts an AI agent could resolve or a notice would pre-empt: present them as scenarios, never as savings made. Text values are in Portuguese: channel ''Linha de apoio'' (helpline), ''Chat'', ''E-mail'', ''Loja'', ''App Snow'', ''Livro de Reclamações'', ''ANACOM''; agent_employer and queue_employer ''SnowTelco'' or ''Atalaia Contact'' (the outsourcer); agent_role ''Assistente'' or ''Supervisor''; contract_type ''Sem termo'' (permanent) or ''A termo''; entry_kind ''Turno'', ''Formação'', ''Férias'', ''Ausência''. Queue statistics (service level, abandonment, mean wait, occupancy) come from queue_intervals, which count every call attempt: a caller who hangs up and calls again is offered again. abandoned_calls includes callers who hung up (whether or not they called again) and calls closed by the end-of-hours message; service_level_60s is calls answered within 60 s over calls answered or abandoned. The forecasts (care_forecast_days, care_forecasts) are not on the months calendar: they reach 14 days past the data, so filter them by forecast_run (''Teste'' for the backtest over the last two complete months, ''Previsão'' for the 14 days after the data) and by their own days, never by months or days. They forecast routine new calls (first attempts; redials and calls about storms, fires, the blackout or SIM swaps are not forecast), so compare forecast_error_rate with baseline_error_rate, and agent_hours_needed with agent_hours_rostered half-hour by half-hour: agent_hours_short is the gap a planner with the forecast would have seen before the day. Agents needed follow Erlang C for 80% of calls within 60 s with 15% in-shift shrinkage: planning assumptions, stated as such. Storms, fires, the blackout of 28 April 2025 and the SIM-swap wave flood the faults queue: compare service levels on normal days with days.is_event_day = FALSE, and say so. occupancy_of_shift_time is conversation time over the agents'' shift time; occupancy as the sector (APCC) reports it uses available time, about 85% of shift time, so divide by 0.85 to compare. contacts has one row per customer contact; helpline_calls counts each call once. first_contact_resolution_rate is over contacts an agent handled (calls answered, chats taken over, e-mails answered): calls answered by the IVR, chats the virtual assistant closed and contacts in shops or the app are not in it. A contact that opens a trouble ticket is not resolved at first contact: almost every faults call opens one, so the faults queue (Apoio técnico) resolves almost none at first contact while billing and sales calls almost all are; say so when comparing queues. A callback is due within 2 working days of the request (DL 134/2009): callback_working_days counts working days after the request day up to the callback day. callbacks count on the day they were made, with the agent who made them; callback_requests (in contacts) count on the day of the contact in which the customer asked. Headcount metrics (staff_headcount, agent_headcount, supervisor_headcount, agents_per_supervisor) are on the last day of the queried period: never sum them over periods. turnover_rate is leavers over average headcount in the period; for the sector comparison use permanent agents (agent_role ''Assistente'', contract_type ''Sem termo''), since the fixed-term agents of the peak months stay about three months. pay_slips cover SnowTelco''s own staff only; the outsourcer is paid by the hour through outsourcer_invoices, which count in their service month. Roaming alerts are per customer: SID does not record the line. The money of the customer rules is in SV_REVENUE (early_termination_fees, eu_roaming_surcharges, the outage credits). rule_statements relates to no other table. tickets has one row per trouble ticket on the day it was opened, ticket_type ''Avaria'', ''Equipamento'' or ''Fraude''; avg_hours_to_restore and restored_within_24h_rate are over restored tickets; storms, fires and the blackout of 28 April 2025 raise the fault tickets, and ticket_event names the storm or fire (e.g. ''tempestade Kristin''). ticket_backlog is a month-end snapshot of the tickets still open: read open_tickets one month at a time, never sum it over months. complaints has one row per written complaint (the complaints book or ANACOM''s service) on the day it was filed; complaint_subject is ANACOM''s subject (''Faturação'', ''Avarias'', ''Contratação'', ''Assistência técnica'', ''Cessação do contrato'', ''Portabilidade'', ''Atendimento''); on_time_reply_rate is over complaints replied, and the law allows 15 working days (DL 156/2005). contacts.journey groups the contact reasons into customer journeys. Repeat contacts are modelled only for customers whose fixed service was still down two weeks after a storm or a fire (reason ''Reclamação: serviço ainda não reposto''): do not compute a general repeat-contact rate, and say so. The latest month is partial when months.is_complete_month is FALSE (November 2026, to the 23rd). Return shares and rates as decimals. service_level_60s_plan and complaint_count_plan are the annual plan''s targets (from January 2025; earlier months have no plan): compare them with service_level_60s and complaint_count for the same period.'
  AI_QUESTION_CATEGORIZATION 'This view covers the business case for AI in customer care (what the contact centre costs, which contacts an AI agent could resolve or a notice would pre-empt, and scenario savings), and customer contacts in every channel (helpline calls, chats, e-mails, shop visits, App Snow requests, complaints) and how they were handled: helpline queues per half-hour with service level, abandonment, waits, handling time and occupancy, IVR, callbacks and their delay, first-contact resolution, tickets and written contestations; the contact centre''s agents and supervisors at SnowTelco and the outsourcer Atalaia Contact, their rosters, absence, headcount, hires, leavers, turnover, monthly performance and pay; the outsourcer''s invoices; telemarketing calls of marketing campaigns; roaming fair-use and permanent-roaming SMS alerts; and the business rules with their conditions and actions. It has no revenue, bill amounts or credits (use SV_REVENUE), no digital sessions, devices or accounts (use SV_DIGITAL), no subscriptions or churn (use SV_CUSTOMER_BASE), no leads or deals (use SV_SALES) and no network data (use SV_NETWORK). Trouble tickets (opened, restored, open at each month end, the storms and fires behind them) and written complaints with their replies are here too. E-mail and SMS marketing contacts are in SV_SALES (campaign contacts, with the telemarketing calls seen from their campaigns), and so is the Snow Pontos loyalty programme. The outsourcer''s invoices also appear among the partner settlements in SV_PARTNERS. Fraud cases and RGPD consents are in SV_RISK. The contact-centre intents (service level and abandonment) and their threshold crossings are in SV_ASSURANCE. The repair visits that follow a fault (technicians, first-time fix, failed visits) are in SV_DELIVERY. The helpline forecast (calls per queue and day, the agents each half-hour needs and the shortfall against the roster) is here too; what SnowTelco AI costs to run is in SV_AI_COST.'
  AI_VERIFIED_QUERIES (
    vq_ai_case_by_class AS (
      QUESTION 'Which of our 2025 contact-centre contacts could an AI agent resolve, and what would AI save at 30%, 45% and 60% of them?'
      VERIFIED_AT 1796601600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS care_automation.automation_contacts, care_automation.automation_agent_contacts, care_automation.automation_cost_eur, care_automation.saving_30pct_eur, care_automation.saving_45pct_eur, care_automation.saving_60pct_eur DIMENSIONS care_automation.automation_class WHERE months.year = 2025) ORDER BY automation_contacts DESC'
    ),
    vq_care_cost_by_employer AS (
      QUESTION 'What did the contact centre cost each quarter of 2025, by employer, and how much was each contact handled?'
      VERIFIED_AT 1796601600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS care_costs.care_cost_eur, care_costs.care_cost_contacts, care_costs.cost_per_handled_contact DIMENSIONS months.quarter, care_costs.employer WHERE months.year = 2025) ORDER BY quarter, employer'
    ),
    vq_forecast_accuracy AS (
      QUESTION 'How accurate was the helpline call forecast in its test, by queue, against a simple baseline?'
      VERIFIED_AT 1796601600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS care_forecast_days.routine_new_calls, care_forecast_days.forecast_new_calls, care_forecast_days.forecast_error_rate, care_forecast_days.baseline_error_rate, care_forecast_days.forecast_interval_hit_rate DIMENSIONS queues.queue_name WHERE care_forecast_days.forecast_run = ''Teste'') ORDER BY routine_new_calls DESC'
    ),
    vq_staffing_gap AS (
      QUESTION 'Where did the roster fall short of the agents the forecast needed, and how did those half-hours go?'
      VERIFIED_AT 1796601600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS care_forecasts.open_half_hours, care_forecasts.short_staffed_half_hours, care_forecasts.agent_hours_short, care_forecasts.forecast_service_level_60s DIMENSIONS queues.queue_name WHERE care_forecasts.staffing_run = ''Teste'') ORDER BY agent_hours_short DESC'
    ),
    vq_agents_next_two_weeks AS (
      QUESTION 'How many calls and agent-hours does each helpline queue need over the next two weeks?'
      VERIFIED_AT 1796601600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS care_forecasts.agent_hours_needed, care_forecasts.peak_agents_needed DIMENSIONS queues.queue_name WHERE care_forecasts.staffing_run = ''Previsão'') ORDER BY agent_hours_needed DESC'
    ),
    vq_service_level_by_queue AS (
      QUESTION 'What share of helpline calls was answered within 60 seconds in 2025, by queue?'
      VERIFIED_AT 1795824000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS queue_intervals.offered_calls, queue_intervals.service_level_60s, queue_intervals.abandonment_rate, queue_intervals.average_speed_of_answer_s DIMENSIONS queues.queue_name WHERE months.year = 2025) ORDER BY offered_calls DESC'
    ),
    vq_service_level_normal_vs_event_days AS (
      QUESTION 'How did the helpline service level on storm, fire and blackout days compare with normal days in 2025?'
      VERIFIED_AT 1795824000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS queue_intervals.offered_calls, queue_intervals.service_level_60s, queue_intervals.abandonment_rate DIMENSIONS days.is_event_day WHERE months.year = 2025)'
    ),
    vq_contacts_by_channel AS (
      QUESTION 'How many customer contacts did we have in each channel per quarter?'
      VERIFIED_AT 1795824000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS contacts.contact_count DIMENSIONS months.quarter, contacts.channel) ORDER BY quarter, contact_count DESC'
    ),
    vq_fcr_by_queue AS (
      QUESTION 'What was first-contact resolution by queue in 2025?'
      VERIFIED_AT 1795824000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS contacts.agent_handled_contacts, contacts.first_contact_resolution_rate DIMENSIONS queues.queue_name WHERE months.year = 2025 AND contacts.is_handled_by_agent = TRUE) ORDER BY agent_handled_contacts DESC'
    ),
    vq_headcount_now AS (
      QUESTION 'How many agents and supervisors do we have now at each employer, and how many agents per supervisor?'
      VERIFIED_AT 1795824000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS staff_days.agent_headcount, staff_days.supervisor_headcount, agents_per_supervisor DIMENSIONS agents.agent_employer WHERE months.month_label = ''2026-11'')'
    ),
    vq_blackout_day AS (
      QUESTION 'How did each helpline queue cope on the day of the blackout, 28 April 2025?'
      VERIFIED_AT 1795824000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS queue_intervals.offered_calls, queue_intervals.answered_calls, queue_intervals.abandonment_rate, queue_intervals.peak_agents_on_shift DIMENSIONS queues.queue_name WHERE days.calendar_day = ''2025-04-28'') ORDER BY offered_calls DESC'
    ),
    vq_callbacks_on_time AS (
      QUESTION 'Do we make callbacks within the two working days the law requires?'
      VERIFIED_AT 1795824000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS callbacks.callbacks_made, callbacks.late_callbacks, callbacks.callbacks_on_time_rate, callbacks.avg_hours_to_callback DIMENSIONS months.quarter) ORDER BY quarter'
    ),
    vq_outsourcer_cost AS (
      QUESTION 'What did Atalaia Contact invoice us each quarter, and at what price per hour?'
      VERIFIED_AT 1795824000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS outsourcer_invoices.invoiced_net, outsourcer_invoices.billed_agent_hours, outsourcer_invoices.billed_supervisor_hours, outsourcer_invoices.average_hourly_rate DIMENSIONS months.quarter) ORDER BY quarter'
    ),
    vq_absenteeism_turnover AS (
      QUESTION 'What were absenteeism and the turnover of permanent agents in 2025 at SnowTelco and at the outsourcer?'
      VERIFIED_AT 1795824000
      SQL 'SELECT a.agent_employer, a.absenteeism_rate, t.turnover_rate FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS rosters.absenteeism_rate DIMENSIONS agents.agent_employer WHERE months.year = 2025 AND agents.agent_role = ''Assistente'') a JOIN SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS staff_days.turnover_rate DIMENSIONS agents.agent_employer WHERE months.year = 2025 AND agents.agent_role = ''Assistente'' AND agents.contract_type = ''Sem termo'') t ON t.agent_employer = a.agent_employer'
    ),
    vq_telemarketing_campaigns AS (
      QUESTION 'Which telemarketing campaigns had the best response rate?'
      VERIFIED_AT 1795824000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS telemarketing_calls.telemarketing_call_count, telemarketing_calls.telemarketing_response_rate DIMENSIONS telemarketing_calls.campaign_name) ORDER BY telemarketing_response_rate DESC'
    ),
    vq_roaming_alerts AS (
      QUESTION 'How many EU fair-use roaming alerts and permanent-roaming warnings did we send each quarter?'
      VERIFIED_AT 1795824000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS roaming_alerts.fair_use_alerts, roaming_alerts.permanent_roaming_warnings, roaming_alerts.alerted_customers DIMENSIONS months.quarter) ORDER BY quarter'
    ),
    vq_tickets_by_reason AS (
      QUESTION 'How many trouble tickets were opened in 2025 by reason, and how fast was service restored?'
      VERIFIED_AT 1796169600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS tickets.ticket_count, tickets.avg_hours_to_restore, tickets.restored_within_24h_rate DIMENSIONS tickets.ticket_reason WHERE months.year = 2025) ORDER BY ticket_count DESC'
    ),
    vq_kristin_tickets AS (
      QUESTION 'How many trouble tickets did storm Kristin cause, and how long did service take to come back?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS tickets.ticket_count, tickets.avg_hours_to_restore, tickets.restored_within_24h_rate DIMENSIONS tickets.ticket_impact WHERE tickets.ticket_event = ''tempestade Kristin'')'
    ),
    vq_open_tickets_by_age AS (
      QUESTION 'How many trouble tickets were still open at the end of February 2026, and how old were they?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS ticket_backlog.open_tickets, ticket_backlog.avg_open_ticket_days DIMENSIONS ticket_backlog.backlog_age_band, ticket_backlog.backlog_age_band_order WHERE months.month = ''2026-02-01'') ORDER BY backlog_age_band_order'
    ),
    vq_complaints_by_subject AS (
      QUESTION 'How many written complaints did we receive in 2025 by subject, and how many did we answer within 15 working days?'
      VERIFIED_AT 1796169600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS complaints.complaint_count, complaints.on_time_reply_rate, complaints.avg_working_days_to_reply DIMENSIONS complaints.complaint_subject WHERE months.year = 2025) ORDER BY complaint_count DESC'
    ),
    vq_contacts_by_journey AS (
      QUESTION 'How many contacts did each customer journey bring in 2025, and what share was resolved at first contact?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS contacts.contact_count, contacts.first_contact_resolution_rate DIMENSIONS contacts.journey WHERE months.year = 2025) ORDER BY contact_count DESC'
    ),
    vq_rule_breakdown AS (
      QUESTION 'What are the conditions and actions of the 60-second waiting rule?'
      VERIFIED_AT 1795824000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE DIMENSIONS rule_statements.rule_name, rule_statements.statement_kind, rule_statements.statement_sequence, rule_statements.statement_text, rule_statements.statement_description, rule_statements.value_source WHERE rule_statements.rule_code = ''CC-ESPERA-60S'') ORDER BY statement_kind DESC, statement_sequence'
    )
  )
  COPY GRANTS;
