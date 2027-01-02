-- =============================================================================
-- SV_SERVICE_QUALITY: service quality as the customer feels it, for Cortex Analyst and BI: the
-- written complaints against the annual plan, what each comes from and the levers that bring them
-- back to plan; bills right first time (the checks before the bill run, graded against the billing
-- errors the data was built with); every contested bill with its answer, credit and escalation; and
-- what a goodwill credit does; installs within 10 days, faults by age, outage credits under 24 hours, a
-- data boost for long radio outages and the SLA credits owed. Built by 2s_disputes.sql,
-- 2sa_bills_right.sql, 2sb_goodwill.sql, 2sc_complaints_plan.sql, 2ta_installs.sql, 2tb_fault_ageing.sql,
-- 2tc_outage_credits.sql, 2td_sla_accrual.sql and 2te_data_boost.sql. The complaints themselves, their replies and the contact centre are in SV_CARE;
-- bills and revenue in SV_REVENUE; orders and field work in SV_DELIVERY; network incidents and SLAs in
-- SV_ASSURANCE.
-- CREATE OR REPLACE ... COPY GRANTS keeps the grants across runs.
-- =============================================================================
CREATE OR REPLACE SEMANTIC VIEW SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY
  TABLES (
    months AS SID_ANALYTICS.SEMANTIC.DIM_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('calendar', 'meses')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Calendar months of the data.',
    complaint_plan AS SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT_PLAN PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('complaints against plan', 'complaints target', 'reclamações face ao plano')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerProblem')
      COMMENT = 'Written complaints filed each month (the complaints book and ANACOM) against the annual plan''s target.',
    complaint_sources AS SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT_SOURCE PRIMARY KEY (COMPLAINT_ID)
      WITH SYNONYMS ('complaint sources', 'why customers complain', 'origem das reclamações')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerProblem')
      COMMENT = 'Each written complaint with what it came from: a billing error, a correct charge contested, a fault, a visit, an installation, a sale, the price letter, leaving, a port or care.',
    complaint_triggers AS SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT_TRIGGER PRIMARY KEY (TRIGGER_CODE)
      WITH SYNONYMS ('complaint triggers', 'what becomes a complaint', 'conversion to complaint')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerProblem')
      COMMENT = 'How often each kind of event became a written complaint, over the whole data.',
    complaint_levers AS SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT_LEVER PRIMARY KEY (MONTH_START, LEVER_CODE)
      WITH SYNONYMS ('complaint levers', 'complaints avoided', 'alavancas')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerProblem')
      COMMENT = 'By month, the written complaints each lever would have avoided (they do not overlap, so they add up), and what the goodwill credits would have cost.',
    disputes AS SID_ANALYTICS.SEMANTIC.FCT_DISPUTE PRIMARY KEY (DISPUTE_ID)
      WITH SYNONYMS ('contested bills', 'billing disputes', 'contestações de faturas')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerBillingDispute')
      COMMENT = 'Every contested bill: what was contested and how, the answer and when, the credit, and whether it became a written complaint.',
    bill_checks AS SID_ANALYTICS.SEMANTIC.FCT_BILL_CHECK PRIMARY KEY (CHECK_CODE)
      WITH SYNONYMS ('bills right first time', 'billing checks', 'controlo de faturas')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerBill')
      COMMENT = 'The three checks a bill run can make before the bills go out, each scored against the billing errors the data was built with.',
    bill_check_months AS SID_ANALYTICS.SEMANTIC.FCT_BILL_CHECK_MONTH PRIMARY KEY (ISSUE_MONTH, CHECK_CODE)
      WITH SYNONYMS ('billing errors by month', 'erros de faturação')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerBill')
      COMMENT = 'By month the bills were issued, what the checks would have caught: billed wrongly, credited back or not, and the complaints that followed.',
    goodwill_test AS SID_ANALYTICS.SEMANTIC.FCT_GOODWILL_TEST PRIMARY KEY (KIND_CODE, OUTCOME, HAS_GOODWILL, ANSWER)
      WITH SYNONYMS ('goodwill experiment', 'goodwill effect', 'bonificação comercial')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerBillingDispute')
      COMMENT = 'How often an answered contestation was taken to the complaints book, by kind, outcome, goodwill credit and answer time, graded against the rule the data was built with.',
    goodwill_policy AS SID_ANALYTICS.SEMANTIC.FCT_GOODWILL_POLICY PRIMARY KEY (MONTH_START, KIND_CODE)
      WITH SYNONYMS ('goodwill policy', 'goodwill that pays')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerBillingDispute')
      COMMENT = 'By month and kind of contestation, the complaints a goodwill credit on every rejection, or every answer within 15 working days, would have avoided, and what the credit costs.',
    installs AS SID_ANALYTICS.SEMANTIC.FCT_INSTALL PRIMARY KEY (ORDER_ID)
      WITH SYNONYMS ('installations', 'installs within 10 days', 'instalações')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'SERVICE', SID_CORE.GOVERNANCE.SID_ABE = 'ServiceOrder')
      COMMENT = 'Each sign-up with an installation: whether it was known on the order day to go past 10 days, the monthly fee put off and the complaint about the delay.',
    install_leads AS SID_ANALYTICS.SEMANTIC.FCT_INSTALL_LEAD PRIMARY KEY (LEAD_BAND)
      WITH SYNONYMS ('complaints by installation delay')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'SERVICE', SID_CORE.GOVERNANCE.SID_ABE = 'ServiceOrder')
      COMMENT = 'Installs past 10 days by how long they took, with the complaints, over the whole data.',
    faults AS SID_ANALYTICS.SEMANTIC.FCT_FAULT PRIMARY KEY (TICKET_ID)
      WITH SYNONYMS ('fault ageing', 'repeat faults', 'avarias')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'SERVICE', SID_CORE.GOVERNANCE.SID_ABE = 'TroubleTicket')
      COMMENT = 'Each regular fault (no storm, fire or blackout): its hours open, whether it ran past 72 hours or repeated within 30 days, and the complaint about it.',
    fault_ageing AS SID_ANALYTICS.SEMANTIC.FCT_FAULT_AGEING PRIMARY KEY (AGE_HOURS)
      WITH SYNONYMS ('chance a fault runs long')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'SERVICE', SID_CORE.GOVERNANCE.SID_ABE = 'TroubleTicket')
      COMMENT = 'Of the faults still open at 12, 24, 36, 48 and 60 hours, the share that went past 72, over the whole data.',
    fault_watchlist AS SID_ANALYTICS.SEMANTIC.FCT_FAULT_WATCHLIST PRIMARY KEY (TICKET_ID)
      WITH SYNONYMS ('open faults to chase', 'fault watchlist')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'SERVICE', SID_CORE.GOVERNANCE.SID_ABE = 'TroubleTicket')
      COMMENT = 'The regular faults open at the end of the data for a day or more, with the chance their age gives of going past 72 hours.',
    short_outages AS SID_ANALYTICS.SEMANTIC.FCT_SHORT_OUTAGE PRIMARY KEY (CUSTOMER_ID, MONTH_START)
      WITH SYNONYMS ('outages under 24 hours', 'short outages')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'SERVICE', SID_CORE.GOVERNANCE.SID_ABE = 'ServiceProblem')
      COMMENT = 'Each customer and month with 12 to 24 hours without fixed service, traced on the fibre plant: the credit the law''s formula would give it and the contestation that followed.',
    short_outage_policy AS SID_ANALYTICS.SEMANTIC.FCT_SHORT_OUTAGE_POLICY PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('outage credit policy')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'SERVICE', SID_CORE.GOVERNANCE.SID_ABE = 'ServiceProblem')
      COMMENT = 'By month, what crediting 12 to 24 hours without service unasked would cost against a goodwill credit on the contestations.',
    sla_accruals AS SID_ANALYTICS.SEMANTIC.FCT_SLA_ACCRUAL PRIMARY KEY (SLA_ID, MONTH_START)
      WITH SYNONYMS ('SLA credits owed', 'SLA accrual')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'SERVICE', SID_CORE.GOVERNANCE.SID_ABE = 'ServiceLevelAgreement')
      COMMENT = 'Each month an SLA was missed: the credit owed and whether it has been credited.',
    sla_balances AS SID_ANALYTICS.SEMANTIC.FCT_SLA_ACCRUAL_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('SLA refund liability')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'SERVICE', SID_CORE.GOVERNANCE.SID_ABE = 'ServiceLevelAgreement')
      COMMENT = 'At each month end, the SLA credits owed and not yet credited.',

    data_boosts AS SID_ANALYTICS.SEMANTIC.FCT_DATA_BOOST PRIMARY KEY (PROBLEM_ID, CUSTOMER_ID)
      WITH SYNONYMS ('data boost', 'free data after an outage', 'bónus de dados')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'SERVICE', SID_CORE.GOVERNANCE.SID_ABE = 'ServiceProblem')
      COMMENT = 'Each radio problem over 24 hours and customer it reached: how SID knows, the mobile lines it has, and the data boost it would get, with its cost and its worth.',
    data_boost_months AS SID_ANALYTICS.SEMANTIC.FCT_DATA_BOOST_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('data boost policy')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'SERVICE', SID_CORE.GOVERNANCE.SID_ABE = 'ServiceProblem')
      COMMENT = 'By month, the customers long radio problems reached, the boosts and what they cost, against the outage credits paid.',

    data_boost_info AS SID_ANALYTICS.SEMANTIC.DATA_BOOST_INFO PRIMARY KEY (ASSUMPTION_CODE)
      WITH SYNONYMS ('data boost assumptions', 'pressupostos do bónus de dados')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE', SID_CORE.GOVERNANCE.SID_ABE = 'BusinessPlan')
      COMMENT = 'The data boost''s assumptions, one a row, with their values, units and sources: the threshold, the pack, its price and how often it is bought, the energy a GB costs, and whom a boost can reach.'
  )
  RELATIONSHIPS (
    complaint_plan_to_months AS complaint_plan (MONTH_START) REFERENCES months,
    complaint_sources_to_months AS complaint_sources (FILED_MONTH) REFERENCES months,
    complaint_levers_to_months AS complaint_levers (MONTH_START) REFERENCES months,
    disputes_to_months AS disputes (OPENED_MONTH) REFERENCES months,
    bill_check_months_to_months AS bill_check_months (ISSUE_MONTH) REFERENCES months,
    goodwill_policy_to_months AS goodwill_policy (MONTH_START) REFERENCES months,
    installs_to_months AS installs (ORDER_MONTH) REFERENCES months,
    faults_to_months AS faults (OPENED_MONTH) REFERENCES months,
    short_outages_to_months AS short_outages (MONTH_START) REFERENCES months,
    short_outage_policy_to_months AS short_outage_policy (MONTH_START) REFERENCES months,
    sla_accruals_to_months AS sla_accruals (MONTH_START) REFERENCES months,
    sla_balances_to_months AS sla_balances (MONTH_START) REFERENCES months,

    data_boosts_to_months AS data_boosts (RAISED_MONTH) REFERENCES months,
    data_boost_months_to_months AS data_boost_months (MONTH_START) REFERENCES months
  )
  DIMENSIONS (
    months.month AS months.MONTH_START WITH SYNONYMS ('month start', 'mês') COMMENT = 'First day of the month',
    months.month_label AS months.MONTH_LABEL COMMENT = 'Month as YYYY-MM',
    months.year AS months.YEAR WITH SYNONYMS ('ano'),
    months.is_complete_month AS months.IS_COMPLETE COMMENT = 'FALSE for the current, partial month',

    complaint_sources.complaint_source AS complaint_sources.SOURCE WITH SYNONYMS ('source', 'origem')
      COMMENT = 'What the complaint came from, e.g. Erro de faturação, Contestação de cobrança correta, Avaria repetida em 30 dias, Cessação do contrato',
    complaint_sources.complaint_source_code AS complaint_sources.SOURCE_CODE COMMENT = 'ERRO_FATURACAO, COBRANCA_CORRETA, AVARIA_REPETIDA, AVARIA_LONGA, TEMPESTADE, APAGAO, VISITA_FALHADA, INSTALACAO_LENTA, PORTA_A_PORTA, CARTA_PRECOS, CESSACAO, PORTABILIDADE or ATENDIMENTO',
    complaint_sources.is_from_billing_error AS complaint_sources.IS_FROM_BILLING_ERROR COMMENT = 'TRUE when it comes from a contestation of a real billing error',

    complaint_triggers.trigger_event AS complaint_triggers.TRIGGER_EVENT WITH SYNONYMS ('event', 'evento')
      COMMENT = 'The event, e.g. Instalação a mais de 10 dias da encomenda, Segunda avaria em 30 dias',

    complaint_levers.lever AS complaint_levers.LEVER WITH SYNONYMS ('lever', 'alavanca')
      COMMENT = 'Verificar as faturas antes de as emitir, Responder às contestações em 15 dias úteis, or Bonificação: <kind of contestation>',
    complaint_levers.lever_code AS complaint_levers.LEVER_CODE COMMENT = 'FATURA_CERTA, RESPOSTA_NO_PRAZO or BONIFICACAO_<kind>',
    complaint_levers.lever_order AS complaint_levers.LEVER_ORDER COMMENT = 'Order to take the levers in: those without a credit first, then goodwill from the cheapest per complaint avoided',

    disputes.dispute_kind AS disputes.KIND WITH SYNONYMS ('what was contested', 'motivo da contestação')
      COMMENT = 'What was contested, e.g. Mensalidade cobrada em duplicado, Consumos de roaming fora da UE, Pacotes de dados adicionais',
    disputes.dispute_kind_code AS disputes.KIND_CODE COMMENT = 'MENSALIDADE_DUPLICADA, DESCONTO_EM_FALTA, POS_CESSACAO, ROAMING, PACOTES_DADOS, ATUALIZACAO_PRECO or CREDITO_AVARIA',
    disputes.dispute_is_billing_error AS disputes.IS_BILLING_ERROR_KIND COMMENT = 'TRUE when what was contested is a billing error; FALSE for a correct charge',
    disputes.dispute_channel AS disputes.CHANNEL COMMENT = 'Linha de apoio, App Snow, Loja, Chat, E-mail or Livro de Reclamações',
    disputes.dispute_outcome AS disputes.OUTCOME COMMENT = 'Procedente, Parcialmente procedente, Improcedente or Em análise',
    disputes.dispute_has_goodwill AS disputes.HAS_GOODWILL COMMENT = 'Rejected with a goodwill credit',
    disputes.dispute_on_time AS disputes.IS_DECIDED_ON_TIME COMMENT = 'Answered within 15 working days',
    disputes.dispute_credit_via AS disputes.CREDIT_VIA COMMENT = 'Fatura seguinte, Nota de crédito or A emitir',

    bill_checks.bill_check AS bill_checks.CHECK_NAME WITH SYNONYMS ('check', 'controlo')
      COMMENT = 'Mensalidade em duplicado, Fatura após a cessação or Desconto em falta',
    bill_checks.bill_check_code AS bill_checks.CHECK_CODE COMMENT = 'BR-01, BR-02 or BR-03',
    bill_checks.bill_check_rule AS bill_checks.RULE COMMENT = 'What the check looks for',
    bill_check_months.monthly_bill_check AS bill_check_months.CHECK_NAME COMMENT = 'The check, by month',

    goodwill_test.test_kind AS goodwill_test.KIND COMMENT = 'What was contested',
    goodwill_test.test_is_billing_error AS goodwill_test.IS_BILLING_ERROR_KIND COMMENT = 'TRUE for the billing errors, FALSE for correct charges',
    goodwill_test.test_outcome AS goodwill_test.OUTCOME COMMENT = 'Procedente, Parcialmente procedente or Improcedente',
    goodwill_test.test_has_goodwill AS goodwill_test.HAS_GOODWILL COMMENT = 'Rejected with a goodwill credit',
    goodwill_test.test_answer AS goodwill_test.ANSWER COMMENT = 'No prazo (within 15 working days) or Fora do prazo',

    goodwill_policy.policy_kind AS goodwill_policy.KIND COMMENT = 'What was contested',
    goodwill_policy.policy_kind_code AS goodwill_policy.KIND_CODE COMMENT = 'The kind as a code',
    goodwill_policy.policy_is_billing_error AS goodwill_policy.IS_BILLING_ERROR_KIND COMMENT = 'TRUE for the billing errors, FALSE for correct charges',

    installs.install_offering AS installs.OFFERING COMMENT = 'Offering sold',
    installs.install_channel AS installs.SALES_CHANNEL COMMENT = 'Channel of the sale',
    installs.install_district AS installs.DISTRICT COMMENT = 'District of the installation',
    installs.install_over_10_days AS installs.IS_OVER_10_DAYS COMMENT = 'Went live more than 10 days after the order',
    installs.install_known_at_order AS installs.IS_KNOWN_AT_ORDER COMMENT = 'Its target day was more than 10 days after the order: known on the order day',
    installs.install_first_visit_failed AS installs.FIRST_VISIT_FAILED COMMENT = 'The first technician visit failed',
    install_leads.install_lead_band AS install_leads.LEAD_BAND COMMENT = '11 a 12 dias, 13 a 14 dias, 15 a 17 dias, 18 a 19 dias or 20 dias ou mais',
    install_leads.install_lead_band_order AS install_leads.LEAD_BAND_ORDER COMMENT = 'Order of the bands',

    faults.fault_reason AS faults.REASON COMMENT = 'Avaria técnica, Cobertura de rede or Equipamento',
    faults.fault_severity AS faults.SEVERITY COMMENT = 'Severity',
    faults.fault_segment AS faults.SEGMENT COMMENT = 'Customer segment',
    faults.fault_region AS faults.REGION COMMENT = 'Continente, Madeira or Açores',
    faults.fault_over_72h AS faults.IS_OVER_72H COMMENT = 'Ran past 72 hours',
    faults.fault_is_repeat AS faults.IS_REPEAT COMMENT = 'The customer''s second fault within 30 days',
    faults.fault_has_repair_visit AS faults.HAS_REPAIR_VISIT COMMENT = 'A repair visit was booked',
    fault_ageing.fault_age_hours AS fault_ageing.AGE_HOURS COMMENT = 'Hours the fault has been open: 12, 24, 36, 48 or 60',
    fault_ageing.fault_age AS fault_ageing.AGE_LABEL COMMENT = 'The age in words, e.g. Aberta há 48 horas',
    fault_watchlist.watch_ticket AS fault_watchlist.TICKET_NUMBER COMMENT = 'Ticket number',
    fault_watchlist.watch_age_band AS fault_watchlist.AGE_BAND COMMENT = '24 a 48 horas, 48 a 72 horas or Mais de 72 horas',
    fault_watchlist.watch_reason AS fault_watchlist.REASON COMMENT = 'Avaria técnica, Cobertura de rede or Equipamento',
    fault_watchlist.watch_rank AS fault_watchlist.PRIORITY_RANK COMMENT = '1 for the fault to act on first',
    fault_watchlist.watch_hours_open AS fault_watchlist.HOURS_OPEN COMMENT = 'Hours open at the end of the data',
    fault_watchlist.watch_chance AS fault_watchlist.CHANCE_PAST_72H COMMENT = 'Chance a fault that old goes past 72 hours (a decimal)',

    short_outages.outage_event AS short_outages.EVENT COMMENT = 'The storm or fire behind it',
    short_outages.outage_has_next_bill AS short_outages.HAS_NEXT_BILL COMMENT = 'There is a next bill to put a credit on',
    short_outages.outage_contested AS short_outages.IS_CONTESTED COMMENT = 'The customer contested the next bill for it',

    sla_accruals.sla_tier AS sla_accruals.TIER COMMENT = 'Ouro or Prata',
    sla_accruals.sla_offering AS sla_accruals.OFFERING COMMENT = 'Offering the SLA covers',
    sla_accruals.sla_credit_status AS sla_accruals.STATUS COMMENT = 'Creditado, Por creditar or Sem fatura',
    sla_accruals.sla_restore_breach AS sla_accruals.IS_RESTORE_BREACH COMMENT = 'A restore slower than the target',

    data_boosts.boost_problem AS data_boosts.PROBLEM_NUMBER COMMENT = 'Problem number',
    data_boosts.boost_event AS data_boosts.EVENT COMMENT = 'The storm, fire or blackout behind the problem; NULL for an ordinary fault',
    data_boosts.boost_site AS data_boosts.SITE_CODE COMMENT = 'Site down',
    data_boosts.boost_district AS data_boosts.DISTRICT COMMENT = 'District of the site',
    data_boosts.boost_known_by AS data_boosts.KNOWN_BY COMMENT = 'Reportou (the customer contacted us or has a ticket), Creditado (credited, no report) or Serviço afetado (only SID''s record of the services the problem hit)',
    data_boosts.boost_eligibility AS data_boosts.ELIGIBILITY WITH SYNONYMS ('can take a pack')
      COMMENT = 'Pacote de dados (a capped postpaid line to put it on), Só ilimitado, Só pré-pago or Sem linha móvel',
    data_boosts.boost_is_business AS data_boosts.IS_BUSINESS COMMENT = 'A business customer',
    data_boosts.boost_segment_code AS data_boosts.SEGMENT_CODE COMMENT = 'Segment code, e.g. RES_MOBILE, SME',
    data_boosts.boost_is_credited AS data_boosts.IS_CREDITED COMMENT = 'It got the outage credit for the problem',

    data_boost_info.boost_assumption_order AS data_boost_info.ASSUMPTION_ORDER COMMENT = 'Order to show the assumptions in',
    data_boost_info.boost_assumption_code AS data_boost_info.ASSUMPTION_CODE COMMENT = 'OUTAGE_HOURS, PACK_GB, PACK_PRICE, PACK_BUY_RATE, ENERGY_EUR_PER_GB, ALL_USED or REACH',
    data_boost_info.boost_assumption AS data_boost_info.ASSUMPTION COMMENT = 'What is assumed, in Portuguese',
    data_boost_info.boost_assumption_unit AS data_boost_info.UNIT COMMENT = 'Unit of the value',
    data_boost_info.boost_assumption_source AS data_boost_info.SOURCE COMMENT = 'Where the value comes from, or why there is none',
    data_boost_info.boost_assumption_is_estimate AS data_boost_info.IS_ESTIMATE COMMENT = 'TRUE for a value from outside SID or an assumption SID cannot confirm, FALSE for one measured in SID'
  )
  METRICS (
    complaint_plan.complaints_filed AS SUM(complaint_plan.COMPLAINTS) WITH SYNONYMS ('complaints', 'reclamações') COMMENT = 'Written complaints filed',
    complaint_plan.complaints_target AS SUM(complaint_plan.TARGET) WITH SYNONYMS ('target', 'plan', 'objetivo') COMMENT = 'The annual plan''s target',
    complaint_plan.complaints_over_plan AS SUM(complaint_plan.OVER_PLAN) COMMENT = 'Complaints above the target (negative below it)',

    complaint_sources.complaints_by_source AS COUNT(complaint_sources.COMPLAINT_ID) COMMENT = 'Written complaints, to split by what they came from',

    complaint_triggers.trigger_events AS SUM(complaint_triggers.EVENTS) COMMENT = 'Events',
    complaint_triggers.trigger_complaints AS SUM(complaint_triggers.COMPLAINTS) COMMENT = 'Of them, followed by a written complaint',
    complaint_triggers.trigger_conversion AS SUM(complaint_triggers.COMPLAINTS) / NULLIF(SUM(complaint_triggers.EVENTS), 0)
      COMMENT = 'Share of the events that became a written complaint (a decimal)',

    complaint_levers.complaints_avoided AS SUM(complaint_levers.COMPLAINTS_AVOIDED) WITH SYNONYMS ('avoided complaints')
      COMMENT = 'Complaints the lever would have avoided; the levers do not overlap, so they add up',
    complaint_levers.lever_credit_cost_eur AS SUM(complaint_levers.CREDIT_COST_EUR)
      COMMENT = 'What the goodwill credits would have cost, EUR before VAT; 0 for the other levers, whose cost SID does not show',

    disputes.dispute_count AS COUNT(disputes.DISPUTE_ID) WITH SYNONYMS ('contestations') COMMENT = 'Contested bills',
    disputes.disputes_escalated AS COUNT_IF(disputes.IS_ESCALATED) COMMENT = 'Taken to the complaints book or ANACOM after being contested another way',
    disputes.dispute_escalation_rate AS COUNT_IF(disputes.IS_ESCALATED) / NULLIF(COUNT_IF(COALESCE(disputes.CHANNEL, '') <> 'Livro de Reclamações'), 0)
      COMMENT = 'Share of the contestations not made in the complaints book that were taken there or to ANACOM (a decimal)',
    disputes.disputes_answered_late AS COUNT_IF(disputes.IS_DECIDED AND NOT disputes.IS_DECIDED_ON_TIME) COMMENT = 'Answered after 15 working days',
    disputes.dispute_on_time_rate AS COUNT_IF(disputes.IS_DECIDED_ON_TIME) / NULLIF(COUNT_IF(disputes.IS_DECIDED), 0)
      COMMENT = 'Share of the answered contestations answered within 15 working days (a decimal)',
    disputes.contested_eur AS SUM(disputes.CONTESTED_EUR) COMMENT = 'Amount contested, EUR before VAT',
    disputes.dispute_credit_eur AS SUM(disputes.CREDIT_EUR) COMMENT = 'Credited, EUR before VAT',
    disputes.goodwill_credits AS COUNT_IF(disputes.HAS_GOODWILL) COMMENT = 'Rejections with a goodwill credit',

    bill_checks.check_findings AS SUM(bill_checks.FINDINGS) COMMENT = 'Bills or lines the check found, over the whole data',
    bill_checks.check_known_errors AS SUM(bill_checks.KNOWN_ERRORS) COMMENT = 'Billing errors of the kind the data was built with (the answer key)',
    bill_checks.check_precision AS SUM(bill_checks.KNOWN_ERRORS_FOUND) / NULLIF(SUM(bill_checks.FINDINGS), 0) WITH SYNONYMS ('precision')
      COMMENT = 'Share of the findings that are real errors (a decimal)',
    bill_checks.check_recall AS SUM(bill_checks.KNOWN_ERRORS_FOUND) / NULLIF(SUM(bill_checks.KNOWN_ERRORS), 0) WITH SYNONYMS ('recall')
      COMMENT = 'Share of the real errors found (a decimal)',

    bill_check_months.bills_found AS SUM(bill_check_months.FINDINGS) COMMENT = 'Bills or lines the checks found',
    bill_check_months.billed_wrongly_eur AS SUM(bill_check_months.WRONG_EUR) WITH SYNONYMS ('billing errors in euros')
      COMMENT = 'Billed wrongly, EUR before VAT, where the amount is known',
    bill_check_months.credited_back_eur AS SUM(bill_check_months.CREDITED_EUR) COMMENT = 'Credited back after a contestation',
    bill_check_months.never_credited_eur AS SUM(bill_check_months.NEVER_CREDITED_EUR) COMMENT = 'Billed wrongly and not credited back',
    bill_check_months.bill_error_contestations AS SUM(bill_check_months.CONTESTED) COMMENT = 'Findings the customer contested',
    bill_check_months.bill_error_complaints AS SUM(bill_check_months.COMPLAINTS) COMMENT = 'Contestations of them that became written complaints',

    goodwill_test.test_disputes AS SUM(goodwill_test.DISPUTES) COMMENT = 'Contestations answered at least 30 days before the end of the data',
    goodwill_test.test_escalated AS SUM(goodwill_test.ESCALATED) COMMENT = 'Of them, taken further',
    goodwill_test.test_escalation_rate AS SUM(goodwill_test.ESCALATED) / NULLIF(SUM(goodwill_test.DISPUTES), 0)
      COMMENT = 'Share taken further (a decimal)',
    goodwill_test.rule_escalation_rate AS SUM(goodwill_test.RULE_ESCALATION_RATE * goodwill_test.DISPUTES) / NULLIF(SUM(goodwill_test.DISPUTES), 0)
      COMMENT = 'The share the rule the data was built with gives the same contestations (a decimal)',

    goodwill_policy.goodwill_given_eur AS SUM(goodwill_policy.GOODWILL_GIVEN_EUR) COMMENT = 'Goodwill credited, EUR before VAT',
    goodwill_policy.policy_candidates AS SUM(goodwill_policy.POLICY_CANDIDATES) COMMENT = 'Rejections answered on time without a credit, which the goodwill policy would credit',
    goodwill_policy.policy_cost_eur AS SUM(goodwill_policy.POLICY_GOODWILL_EUR) COMMENT = 'What crediting them would cost, EUR before VAT',
    goodwill_policy.policy_complaints_avoided AS SUM(goodwill_policy.GOODWILL_COMPLAINTS_AVOIDED) COMMENT = 'Complaints the credit would avoid',
    goodwill_policy.policy_cost_per_complaint AS SUM(goodwill_policy.POLICY_GOODWILL_EUR) / NULLIF(SUM(goodwill_policy.GOODWILL_COMPLAINTS_AVOIDED), 0)
      WITH SYNONYMS ('cost per complaint avoided') COMMENT = 'EUR of goodwill per complaint avoided',
    goodwill_policy.answered_late AS SUM(goodwill_policy.ANSWERED_LATE) COMMENT = 'Contestations answered after 15 working days',
    goodwill_policy.on_time_complaints_avoided AS SUM(goodwill_policy.ON_TIME_COMPLAINTS_AVOIDED) COMMENT = 'Complaints answering them within 15 working days would avoid',

    installs.install_count AS COUNT(installs.ORDER_ID) WITH SYNONYMS ('installs') COMMENT = 'Sign-ups with an installation',
    installs.installs_over_10_days AS COUNT_IF(installs.IS_OVER_10_DAYS) COMMENT = 'Went live more than 10 days after the order',
    installs.installs_known_at_order AS COUNT_IF(installs.IS_KNOWN_AT_ORDER) COMMENT = 'Known on the order day to go past 10 days',
    installs.share_over_10_days AS COUNT_IF(installs.IS_OVER_10_DAYS) / NULLIF(COUNT(installs.ORDER_ID), 0) COMMENT = 'Share of the installs past 10 days (a decimal)',
    installs.install_complaints AS COUNT_IF(installs.HAS_COMPLAINT) COMMENT = 'Written complaints about the delay',
    installs.fee_put_off_eur AS SUM(installs.FEE_PUT_OFF_EUR) COMMENT = 'Monthly fee put off by the days past the tenth, EUR before VAT',
    installs.avg_install_lead_days AS AVG(installs.LEAD_DAYS) COMMENT = 'Average days from order to go-live',
    install_leads.lead_band_installs AS SUM(install_leads.INSTALLS) COMMENT = 'Installs past 10 days in the band',
    install_leads.lead_band_complaints AS SUM(install_leads.COMPLAINTS) COMMENT = 'Of them, followed by a complaint',
    install_leads.lead_band_conversion AS SUM(install_leads.COMPLAINTS) / NULLIF(SUM(install_leads.INSTALLS), 0) COMMENT = 'Share that became a complaint (a decimal)',

    faults.fault_count AS COUNT(faults.TICKET_ID) WITH SYNONYMS ('faults') COMMENT = 'Regular faults',
    faults.faults_over_72h AS COUNT_IF(faults.IS_OVER_72H) COMMENT = 'Ran past 72 hours',
    faults.long_fault_rate AS COUNT_IF(faults.IS_OVER_72H) / NULLIF(COUNT(faults.TICKET_ID), 0) COMMENT = 'Share past 72 hours (a decimal)',
    faults.repeat_faults AS COUNT_IF(faults.IS_REPEAT) COMMENT = 'Second faults within 30 days',
    faults.repeat_fault_rate AS COUNT_IF(faults.IS_REPEAT) / NULLIF(COUNT(faults.TICKET_ID), 0) COMMENT = 'Share that were a second fault within 30 days (a decimal)',
    faults.long_fault_complaints AS COUNT_IF(faults.HAS_LONG_COMPLAINT) COMMENT = 'Complaints about a fault open over three days',
    faults.repeat_fault_complaints AS COUNT_IF(faults.HAS_REPEAT_COMPLAINT) COMMENT = 'Complaints about a fault repeated within 30 days',
    faults.avg_fault_hours AS AVG(faults.HOURS_OPEN) COMMENT = 'Average hours open',
    fault_ageing.faults_open_at_age AS SUM(fault_ageing.OPEN_AT_AGE) COMMENT = 'Faults still open at that age',
    fault_ageing.faults_went_past_72h AS SUM(fault_ageing.WENT_PAST_72H) COMMENT = 'Of them, went past 72 hours',
    fault_ageing.chance_past_72h AS SUM(fault_ageing.WENT_PAST_72H) / NULLIF(SUM(fault_ageing.OPEN_AT_AGE), 0)
      COMMENT = 'The chance a fault that old goes past 72 hours (a decimal); read one age at a time',
    fault_watchlist.watchlist_faults AS COUNT(fault_watchlist.TICKET_ID) COMMENT = 'Open faults on the watchlist',
    fault_watchlist.expected_long_faults AS SUM(fault_watchlist.CHANCE_PAST_72H) COMMENT = 'How many of them their age says will go past 72 hours',

    short_outages.short_outage_months AS COUNT(short_outages.CUSTOMER_ID) COMMENT = 'Customer-months with 12 to 24 hours without fixed service',
    short_outages.short_outage_credit_eur AS SUM(IFF(short_outages.HAS_NEXT_BILL, short_outages.CREDIT_EUR, 0))
      COMMENT = 'The credit the law''s formula would give them, where there is a next bill, EUR before VAT',
    short_outages.short_outage_contested AS COUNT_IF(short_outages.IS_CONTESTED) COMMENT = 'Of them, contested the next bill for it',
    short_outages.short_outage_escalated AS COUNT_IF(short_outages.IS_ESCALATED) COMMENT = 'Contestations taken to the complaints book',
    short_outage_policy.unasked_credits_eur AS SUM(short_outage_policy.UNASKED_CREDIT_EUR) COMMENT = 'What crediting every customer-month unasked would cost, EUR before VAT',
    short_outage_policy.unasked_complaints_avoided AS SUM(short_outage_policy.ESCALATED) COMMENT = 'Complaints crediting unasked would avoid: all those that followed a contestation',
    short_outage_policy.outage_goodwill_eur AS SUM(short_outage_policy.GOODWILL_EUR) COMMENT = 'What a goodwill credit on every rejected contestation would cost',
    short_outage_policy.outage_goodwill_avoided AS SUM(short_outage_policy.GOODWILL_AVOIDED) COMMENT = 'Complaints that goodwill would avoid',
    short_outage_policy.unasked_cost_per_complaint AS SUM(short_outage_policy.UNASKED_CREDIT_EUR) / NULLIF(SUM(short_outage_policy.ESCALATED), 0)
      COMMENT = 'EUR of unasked credits per complaint avoided',
    short_outage_policy.goodwill_cost_per_complaint AS SUM(short_outage_policy.GOODWILL_EUR) / NULLIF(SUM(short_outage_policy.GOODWILL_AVOIDED), 0)
      COMMENT = 'EUR of goodwill per complaint avoided',

    sla_accruals.sla_months_with_credit AS COUNT(sla_accruals.SLA_ID) COMMENT = 'SLA months missed with a credit',
    sla_accruals.sla_credit_owed_eur AS SUM(sla_accruals.OWED_EUR) COMMENT = 'Credit they earn, EUR before VAT',
    sla_accruals.sla_credits_never_booked AS COUNT_IF(sla_accruals.STATUS = 'Sem fatura') COMMENT = 'Never credited: the main subscription ended before the next bill',
    sla_balances.sla_balance_owed_eur AS SUM(sla_balances.OWED_EUR)
      COMMENT = 'SLA credits owed and not yet credited at the month end, EUR before VAT: a balance, so read one month at a time',
    sla_balances.sla_balance_months AS SUM(sla_balances.MONTHS_OWED) COMMENT = 'SLA months owed at the month end: a balance, read one month at a time',
    sla_balances.sla_credited_eur AS SUM(sla_balances.CREDITED_EUR) COMMENT = 'SLA credits on the bills issued in the month',

    data_boosts.boost_customers AS COUNT(data_boosts.CUSTOMER_ID) COMMENT = 'Customers the problems reached, problem by problem',
    data_boosts.boost_problems AS COUNT(DISTINCT data_boosts.PROBLEM_ID) COMMENT = 'Radio problems over 24 hours',
    data_boosts.boost_eligible AS COUNT_IF(data_boosts.BOOST_GB > 0) COMMENT = 'Of the customers, those with a capped postpaid line to put a pack on',
    data_boosts.boost_gb_given AS SUM(data_boosts.BOOST_GB) COMMENT = 'Data the boosts give, GB',
    data_boosts.boost_energy_eur AS SUM(data_boosts.ENERGY_EUR) COMMENT = 'Energy of that data if all used, at the average EUR per GB: an upper bound, EUR',
    data_boosts.boost_displaced_eur AS SUM(data_boosts.DISPLACED_PACK_EUR) COMMENT = 'Pack sales the boosts take the place of, EUR before VAT',
    data_boosts.boost_total_cost_eur AS SUM(data_boosts.BOOST_COST_EUR) WITH SYNONYMS ('cost of the data boost')
      COMMENT = 'What the boosts cost: energy plus the pack sales they take the place of, EUR',
    data_boosts.boost_retail_value_eur AS SUM(data_boosts.RETAIL_VALUE_EUR) COMMENT = 'What the boosts are worth to the customers at the pack''s price, EUR before VAT',
    data_boosts.boost_credit_eur AS SUM(data_boosts.CREDIT_EUR) COMMENT = 'Outage credits paid to those customers for the problems, EUR before VAT',
    data_boost_months.boost_customer_problems AS SUM(data_boost_months.CUSTOMER_PROBLEMS) COMMENT = 'Customers long radio problems reached, problem by problem',
    data_boost_months.boost_month_count AS SUM(data_boost_months.BOOSTS) COMMENT = 'Boosts given: the customers with a capped postpaid line',
    data_boost_months.boost_month_cost_eur AS SUM(data_boost_months.BOOST_COST_EUR) COMMENT = 'What the boosts cost, EUR',
    data_boost_months.boost_month_value_eur AS SUM(data_boost_months.RETAIL_VALUE_EUR) COMMENT = 'What they are worth to the customers at the pack''s price, EUR before VAT',
    data_boost_months.boost_month_credits_eur AS SUM(data_boost_months.CREDIT_EUR) COMMENT = 'Outage credits paid for those problems, EUR before VAT',

    data_boost_info.boost_assumption_value AS SUM(data_boost_info.VALUE) COMMENT = 'The assumption''s value, in its unit; NULL for a rule with no number. Read one assumption at a time'
  )
  COMMENT = 'Service quality as the customer feels it: complaints against the plan and the levers that bring them back, bills right first time, contested bills and what goodwill does, installs within 10 days, faults by age, outage credits under 24 hours, a data boost for long radio outages and SLA credits owed.'
  AI_SQL_GENERATION 'Complaints against the plan (complaint_plan) and the levers (complaint_levers) are monthly: filter months.month_label or months.year, and use months.is_complete_month = TRUE for whole months. The levers do not overlap, so complaints_avoided adds up over levers; complaints_over_plan is the gap they are measured against. Verificar as faturas antes de as emitir avoids every complaint from a contestation of a real billing error; Responder às contestações em 15 dias úteis and each Bonificação lever avoid complaints in proportion to the rates the goodwill experiment measured. complaint_triggers is over the whole data: never filter it by month. bill_checks is over the whole data; precision and recall grade each check against the billing errors the data was built with, so quote them as how well the checks work; bill_check_months is by the month the bills were issued. goodwill_test compares contestations answered with and without a goodwill credit: which got one was left to chance, so the difference is what the credit does; test it on test_outcome = ''Improcedente'' and test_is_billing_error = FALSE, by test_kind and test_answer. installs are by the month of the order; install_known_at_order is what the work order''s target day says on the order day, and it flags every install that goes past 10 days. install_leads and fault_ageing are over the whole data: never filter them by month; read chance_past_72h one fault_age_hours at a time. faults are regular faults only (no storm, fire or blackout) by the month they were opened. fault_watchlist is the faults open at the end of the data. short_outages are fixed customers only, traced on the plant: SID records the mobile lines a radio outage hit, but not how long each was without service (a line falls back on neighbouring sites). data_boosts are the customers each radio problem over 24 hours reached, by the month the problem was raised: every customer of a mobile line SID records the problem hitting (the lines homed on the site with service while it was down), whether or not they reported it or were credited for it (boost_known_by ''Reportou'', ''Creditado'' or ''Serviço afetado''). A boost is one 5 GB pack on a capped postpaid line: boost_total_cost_eur is the energy of its data if all used plus the pack sales it takes the place of; boost_retail_value_eur is the pack''s price. data_boost_months adds them up by month; data_boost_info lists the assumptions one a row (boost_assumption_value, one assumption at a time). sla_balances is a balance at each month end: read it one month at a time, never summed over months. Text values are in Portuguese, e.g. dispute_outcome ''Improcedente'', test_answer ''No prazo'', sla_credit_status ''Por creditar''. Return shares and rates as decimals.'
  AI_QUESTION_CATEGORIZATION 'This view covers the written complaints against the annual plan and what brings them back to it: what each complaint came from, how often events become complaints, the levers (checks before the bill run, answering contestations on time, goodwill credits) and what they cost; the checks before the bill run graded against the billing errors the data was built with; every contested bill with its answer, credit and escalation; and the goodwill experiment; installs that go past 10 days and the fee they put off; faults by age and the chance they run past 72 hours; what crediting outages of 12 to 24 hours would cost against goodwill; a free data boost for the mobile customers long radio outages reach (whom it reaches, what the boost would cost and what it is worth, against the outage credits paid); and the SLA credits owed and not yet credited. The complaints themselves, their replies and deadlines, the contact centre and the care queues are in SV_CARE; bills, revenue and collections in SV_REVENUE; orders, visits and field work in SV_DELIVERY; network incidents and SLA months in SV_ASSURANCE.'
  AI_VERIFIED_QUERIES (
    vq_complaints_against_plan AS (
      QUESTION 'How many written complaints did we get each month of 2026 against the plan?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS complaint_plan.complaints_filed, complaint_plan.complaints_target, complaint_plan.complaints_over_plan DIMENSIONS months.month_label WHERE months.year = 2026 AND months.is_complete_month = TRUE) ORDER BY month_label'
    ),
    vq_complaint_levers AS (
      QUESTION 'Which levers would bring the 2026 complaints back to plan, and what do they cost?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS complaint_levers.complaints_avoided, complaint_levers.lever_credit_cost_eur DIMENSIONS complaint_levers.lever_order, complaint_levers.lever WHERE months.year = 2026 AND months.is_complete_month = TRUE) ORDER BY lever_order'
    ),
    vq_complaint_sources AS (
      QUESTION 'What did the written complaints of 2026 come from?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS complaint_sources.complaints_by_source DIMENSIONS complaint_sources.complaint_source WHERE months.year = 2026 AND months.is_complete_month = TRUE) ORDER BY complaints_by_source DESC'
    ),
    vq_complaint_triggers AS (
      QUESTION 'How often does each kind of event turn into a written complaint?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS complaint_triggers.trigger_events, complaint_triggers.trigger_complaints, complaint_triggers.trigger_conversion DIMENSIONS complaint_triggers.trigger_event) ORDER BY trigger_conversion DESC'
    ),
    vq_bill_checks AS (
      QUESTION 'How well would checks before the bill run catch our billing errors?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS bill_checks.check_findings, bill_checks.check_known_errors, bill_checks.check_precision, bill_checks.check_recall DIMENSIONS bill_checks.bill_check_code, bill_checks.bill_check) ORDER BY bill_check_code'
    ),
    vq_billing_errors_never_credited AS (
      QUESTION 'How much did we bill wrongly in 2026, and how much was never credited back?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS bill_check_months.billed_wrongly_eur, bill_check_months.credited_back_eur, bill_check_months.never_credited_eur, bill_check_months.bill_error_complaints DIMENSIONS bill_check_months.monthly_bill_check WHERE months.year = 2026 AND months.is_complete_month = TRUE) ORDER BY billed_wrongly_eur DESC'
    ),
    vq_goodwill_effect AS (
      QUESTION 'Does a goodwill credit stop rejected contestations becoming complaints?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS goodwill_test.test_disputes, goodwill_test.test_escalation_rate, goodwill_test.rule_escalation_rate DIMENSIONS goodwill_test.test_kind, goodwill_test.test_has_goodwill WHERE goodwill_test.test_outcome = ''Improcedente'' AND goodwill_test.test_is_billing_error = FALSE AND goodwill_test.test_answer = ''No prazo'') ORDER BY test_kind, test_has_goodwill'
    ),
    vq_goodwill_policy AS (
      QUESTION 'What would a goodwill credit on every rejected contestation in 2026 cost per complaint avoided?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS goodwill_policy.policy_candidates, goodwill_policy.policy_cost_eur, goodwill_policy.policy_complaints_avoided, goodwill_policy.policy_cost_per_complaint DIMENSIONS goodwill_policy.policy_kind WHERE months.year = 2026 AND months.is_complete_month = TRUE AND goodwill_policy.policy_is_billing_error = FALSE) ORDER BY policy_cost_per_complaint'
    ),
    vq_installs_over_10_days AS (
      QUESTION 'How many installations took more than 10 days each month of 2026, and how many complaints did they bring?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS installs.install_count, installs.installs_over_10_days, installs.installs_known_at_order, installs.install_complaints, installs.fee_put_off_eur DIMENSIONS months.month_label WHERE months.year = 2026 AND months.is_complete_month = TRUE) ORDER BY month_label'
    ),
    vq_install_delay_complaints AS (
      QUESTION 'Do longer installation delays bring more complaints?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS install_leads.lead_band_installs, install_leads.lead_band_complaints, install_leads.lead_band_conversion DIMENSIONS install_leads.install_lead_band_order, install_leads.install_lead_band) ORDER BY install_lead_band_order'
    ),
    vq_fault_ageing AS (
      QUESTION 'Once a fault has been open a day or two, how likely is it to run past 72 hours?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS fault_ageing.faults_open_at_age, fault_ageing.faults_went_past_72h, fault_ageing.chance_past_72h DIMENSIONS fault_ageing.fault_age_hours, fault_ageing.fault_age) ORDER BY fault_age_hours'
    ),
    vq_fault_watchlist AS (
      QUESTION 'Which open faults should we chase first?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY DIMENSIONS fault_watchlist.watch_rank, fault_watchlist.watch_ticket, fault_watchlist.watch_reason, fault_watchlist.watch_age_band, fault_watchlist.watch_hours_open, fault_watchlist.watch_chance) ORDER BY watch_rank LIMIT 20'
    ),
    vq_short_outage_credit AS (
      QUESTION 'Would crediting outages of 12 to 24 hours unasked cost more per complaint avoided than goodwill on the contestations?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS short_outage_policy.unasked_credits_eur, short_outage_policy.unasked_complaints_avoided, short_outage_policy.unasked_cost_per_complaint, short_outage_policy.outage_goodwill_eur, short_outage_policy.outage_goodwill_avoided, short_outage_policy.goodwill_cost_per_complaint WHERE months.year = 2026 AND months.is_complete_month = TRUE)'
    ),
    vq_short_outages_by_month AS (
      QUESTION 'How many customers were without fixed service for 12 to 24 hours each month of 2026?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS short_outages.short_outage_months, short_outages.short_outage_credit_eur, short_outages.short_outage_contested DIMENSIONS months.month_label WHERE months.year = 2026) ORDER BY month_label'
    ),
    vq_sla_credits_owed AS (
      QUESTION 'How much do we owe business customers in SLA credits not yet credited, month end by month end?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS sla_balances.sla_balance_months, sla_balances.sla_balance_owed_eur, sla_balances.sla_credited_eur DIMENSIONS months.month_label WHERE months.year = 2026) ORDER BY month_label'
    ),
    vq_sla_credit_status AS (
      QUESTION 'Of the SLA credits earned in 2026, how many were credited and how many are still owed?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS sla_accruals.sla_months_with_credit, sla_accruals.sla_credit_owed_eur DIMENSIONS sla_accruals.sla_credit_status WHERE months.year = 2026) ORDER BY sla_credit_status'
    ),

    vq_data_boost_cost AS (
      QUESTION 'What would a free data pack for the customers of radio outages over 24 hours have cost each month of 2026, against the outage credits we paid?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS data_boost_months.boost_customer_problems, data_boost_months.boost_month_count, data_boost_months.boost_month_cost_eur, data_boost_months.boost_month_value_eur, data_boost_months.boost_month_credits_eur DIMENSIONS months.month_label WHERE months.year = 2026) ORDER BY month_label'
    ),
    vq_data_boost_reach AS (
      QUESTION 'Of the customers we know long radio outages reached in 2026, how many could take a data pack, and how do we know they were reached?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS data_boosts.boost_customers, data_boosts.boost_eligible, data_boosts.boost_total_cost_eur, data_boosts.boost_retail_value_eur, data_boosts.boost_credit_eur DIMENSIONS data_boosts.boost_eligibility, data_boosts.boost_known_by WHERE months.year = 2026) ORDER BY boost_customers DESC'
    )
  )
  WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER')
  COPY GRANTS;
