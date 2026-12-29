-- =============================================================================
-- SV_PARTNER_PLAN: the partners we exchange traffic or work with, for Cortex Analyst and BI: the roaming
-- partner scorecard (each partner's traffic and money each way, the net, what cutting the reciprocal rates
-- would do to it, and how it pays), the interconnect balance with the other Portuguese operators, the
-- field contractors (value per job done right first time, invoices against the work SID records, and
-- district switches), and the dealer channels (what a new customer is worth by sales channel and dealer,
-- net of commissions and clawbacks, and which dealers differ beyond chance), and the care outsourcer
-- (what a care contact costs bought from it against made in house, and the overhead an in-house team
-- could carry). Built by 2va_roaming_partners.sql, 2vb_dealers.sql, 2vc_make_or_buy.sql,
-- 2vd_interconnect.sql and 2ve_contractors.sql.
-- Channel partners, suppliers and every settlement are in SV_PARTNERS.
-- CREATE OR REPLACE ... COPY GRANTS keeps the grants across runs.
-- =============================================================================
CREATE OR REPLACE SEMANTIC VIEW SID_ANALYTICS.SEMANTIC.SV_PARTNER_PLAN
  TABLES (
    months AS SID_ANALYTICS.SEMANTIC.DIM_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('calendar', 'meses')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Calendar months of the data.',
    roaming_settlements AS SID_ANALYTICS.SEMANTIC.FCT_ROAMING_SETTLEMENT PRIMARY KEY (SETTLEMENT_ID)
      WITH SYNONYMS ('roaming settlements', 'roaming by month')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'PartnerSettlement')
      COMMENT = 'Each roaming partner and month settled: the GB, minutes and SMS each way, what each side owes, and when it was paid.',
    roaming_partners AS SID_ANALYTICS.SEMANTIC.FCT_ROAMING_PARTNER PRIMARY KEY (PARTNER_ID, YEAR)
      WITH SYNONYMS ('roaming partner scorecard', 'roaming partners', 'parceiros de roaming')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'Partner')
      COMMENT = 'Each roaming partner and year: the traffic and money each way, the net and what a rate cut would do to it, how it pays, and what to do.',
    interconnect AS SID_ANALYTICS.SEMANTIC.FCT_INTERCONNECT_MONTH PRIMARY KEY (PARTNER_ID, SERVICE_MONTH, TERMINATION)
      WITH SYNONYMS ('interconnect balance', 'interligação', 'termination')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'PartnerSettlement')
      COMMENT = 'Each Portuguese operator, month and kind of termination: the minutes and money each way, and the settlement''s status.',

    contractor_months AS SID_ANALYTICS.SEMANTIC.FCT_CONTRACTOR_MONTH PRIMARY KEY (PARTNER_ID, MONTH_START)
      WITH SYNONYMS ('contractor invoices', 'installer invoices', 'faturas dos prestadores')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'PartnerSettlement')
      COMMENT = 'Each field contractor and month: the visits by kind, how its first visits failed, their value at the contract prices, and its invoice beside it.',
    contractors AS SID_ANALYTICS.SEMANTIC.FCT_CONTRACTOR PRIMARY KEY (PARTNER_ID, PERIOD)
      WITH SYNONYMS ('field contractors', 'installers', 'contractor scorecard', 'prestadores de serviços técnicos')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'PartyRole')
      COMMENT = 'Each field contractor over the last 12 complete months and over all the data: its prices, jobs, invoices, euros per job and per first-time fix, and its own-failure rate.',
    contractor_districts AS SID_ANALYTICS.SEMANTIC.FCT_CONTRACTOR_DISTRICT PRIMARY KEY (DISTRICT, CANDIDATE_ID)
      WITH SYNONYMS ('contractor switches', 'contractor by district')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'PartyRole')
      COMMENT = 'Each district and candidate contractor, its own or one serving a district next to it: the last 12 months of the district''s work at the candidate''s prices, the saving, and the own failures, delay and complaints it would bring.',

    dealer_value_info AS SID_ANALYTICS.SEMANTIC.DEALER_VALUE_INFO PRIMARY KEY (ASSUMPTION_CODE)
      WITH SYNONYMS ('dealer value assumptions')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE', SID_CORE.GOVERNANCE.SID_ABE = 'BusinessPlan')
      COMMENT = 'The dealer channel value''s assumptions, one a row, with their values, units and sources; the gross margin and the other channels'' own cost per sale have none.',
    channel_value AS SID_ANALYTICS.SEMANTIC.FCT_CHANNEL_VALUE PRIMARY KEY (SALES_CHANNEL, BRAND, SIGNUP_QUARTER)
      WITH SYNONYMS ('channel value', 'value per sale', 'valor por canal')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES', SID_CORE.GOVERNANCE.SID_ABE = 'SalesChannel')
      COMMENT = 'New residential customers by sales channel, brand and quarter of sign-up: who left within 180 and 365 days, their first year''s revenue, the commissions and clawbacks, and the value per sale.',
    dealers AS SID_ANALYTICS.SEMANTIC.FCT_DEALER_VALUE PRIMARY KEY (PARTNER_ID)
      WITH SYNONYMS ('dealers', 'authorised agents', 'door-to-door firms', 'revendedores', 'agentes')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'PartyRole')
      COMMENT = 'Each authorised agent and door-to-door firm: its sales, commissions and clawbacks, its new customers'' first-year churn against its type''s with its standard error, the value per sale, and what to do.',

    care_sourcing_info AS SID_ANALYTICS.SEMANTIC.CARE_SOURCING_INFO PRIMARY KEY (ASSUMPTION_CODE)
      WITH SYNONYMS ('make or buy assumptions')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE', SID_CORE.GOVERNANCE.SID_ABE = 'BusinessPlan')
      COMMENT = 'The care make-or-buy''s assumptions, one a row, with their values, units and sources; the in-house overheads have none.',
    care_sourcing_months AS SID_ANALYTICS.SEMANTIC.FCT_CARE_SOURCING_MONTH PRIMARY KEY (MONTH_START, QUEUE_ID)
      WITH SYNONYMS ('care make or buy by month')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'PartnerSettlement')
      COMMENT = 'Each month the outsourcer invoiced and queue: the hours, contacts and their quality, and the hours bought at the outsourcer''s prices and made at SnowTelco''s own pay.',
    care_sourcing AS SID_ANALYTICS.SEMANTIC.FCT_CARE_SOURCING PRIMARY KEY (YEAR, QUEUE_ID)
      WITH SYNONYMS ('make or buy', 'outsourcing', 'insourcing', 'contact centre outsourcing', 'Atalaia Contact')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'PartnerSettlement')
      COMMENT = 'Each year and queue: the contacts and quality, the cost bought from Atalaia Contact and made at SnowTelco''s own pay, the cost per contact each way, and the overhead an hour at which they break even.'
  )
  RELATIONSHIPS (
    roaming_settlements_to_months AS roaming_settlements (SERVICE_MONTH) REFERENCES months,
    interconnect_to_months AS interconnect (SERVICE_MONTH) REFERENCES months,

    contractor_months_to_months AS contractor_months (MONTH_START) REFERENCES months,

    channel_value_to_months AS channel_value (SIGNUP_QUARTER) REFERENCES months,

    care_sourcing_months_to_months AS care_sourcing_months (MONTH_START) REFERENCES months
  )
  DIMENSIONS (
    months.month AS months.MONTH_START WITH SYNONYMS ('month start', 'mês') COMMENT = 'First day of the month of the traffic',
    months.month_label AS months.MONTH_LABEL COMMENT = 'Month as YYYY-MM',
    months.year AS months.YEAR WITH SYNONYMS ('ano'),
    months.is_complete_month AS months.IS_COMPLETE COMMENT = 'FALSE for the current, partial month',

    roaming_settlements.settlement_partner AS roaming_settlements.PARTNER COMMENT = 'Roaming partner',
    roaming_settlements.settlement_country AS roaming_settlements.COUNTRY COMMENT = 'Country, in Portuguese',
    roaming_settlements.settlement_is_eu AS roaming_settlements.IS_EU COMMENT = 'In the EU/EEA',
    roaming_settlements.settlement_status AS roaming_settlements.STATUS COMMENT = 'Liquidado, Faturado or Em atraso',
    roaming_settlements.settlement_number AS roaming_settlements.SETTLEMENT_NUMBER COMMENT = 'Settlement number',

    roaming_partners.partner AS roaming_partners.PARTNER WITH SYNONYMS ('operator', 'parceiro') COMMENT = 'Roaming partner, e.g. Movistar (Telefónica España), EE, T-Mobile USA',
    roaming_partners.partner_country AS roaming_partners.COUNTRY COMMENT = 'Country, in Portuguese, e.g. Espanha, Reino Unido',
    roaming_partners.partner_is_eu AS roaming_partners.IS_EU COMMENT = 'In the EU/EEA, where wholesale rates are capped',
    roaming_partners.partner_year AS roaming_partners.YEAR COMMENT = 'Year of the traffic; 2026 covers the months settled so far',
    roaming_partners.partner_net_rank AS roaming_partners.NET_RANK COMMENT = '1 for the partner worth most to us in the year',
    roaming_partners.partner_is_net_outbound AS roaming_partners.IS_NET_OUTBOUND COMMENT = 'We paid it more than it paid us',
    roaming_partners.partner_action AS roaming_partners.ACTION COMMENT = 'Cobrar, Renegociar a tarifa, Acompanhar os pagamentos or Manter',

    interconnect.operator AS interconnect.OPERATOR COMMENT = 'MEO, NOS, Vodafone, DIGI or Lycamobile',
    interconnect.termination AS interconnect.TERMINATION COMMENT = 'Terminação móvel or Terminação fixa',
    interconnect.interconnect_status AS interconnect.STATUS COMMENT = 'Liquidado, Faturado or Em atraso',
    interconnect.interconnect_is_open AS interconnect.IS_OPEN COMMENT = 'Not paid yet',

    contractor_months.invoice_contractor AS contractor_months.CONTRACTOR COMMENT = 'Field contractor',
    contractor_months.invoice_number AS contractor_months.INVOICE_NUMBER COMMENT = 'Invoice number, e.g. FT PST05 2026/010',
    contractor_months.invoice_status AS contractor_months.INVOICE_STATUS COMMENT = 'Liquidado or Faturado; NULL until invoiced',
    contractor_months.invoice_is_reconciled AS contractor_months.IS_RECONCILED COMMENT = 'The invoice holds the visits SID records at the contract prices; NULL until invoiced',

    contractors.contractor AS contractors.CONTRACTOR WITH SYNONYMS ('installer', 'field contractor', 'prestador')
      COMMENT = 'Field contractor, e.g. Lisboa Conecta - Instalações, S.A.',
    contractors.contractor_period AS contractors.PERIOD COMMENT = 'Últimos 12 meses (the last 12 complete months) or Todo o período (every month invoiced)',
    contractors.contractor_area AS contractors.AREA COMMENT = 'Districts in its contract',
    contractors.contractor_value_rank AS contractors.VALUE_RANK COMMENT = 'Rank by euros per first-time fix in the period, 1 = the best value',
    contractors.contractor_install_price AS contractors.INSTALL_EUR COMMENT = 'Contract price of an installation completed, EUR before VAT',
    contractors.contractor_repair_price AS contractors.REPAIR_EUR COMMENT = 'Contract price of a repair or swap completed, EUR before VAT',
    contractors.contractor_callout_price AS contractors.CALLOUT_EUR COMMENT = 'Contract price of a visit failed for a reason not its own, EUR before VAT',

    contractor_districts.switch_district AS contractor_districts.DISTRICT COMMENT = 'District',
    contractor_districts.switch_current_contractor AS contractor_districts.CURRENT_CONTRACTOR COMMENT = 'The district''s contractor today',
    contractor_districts.switch_candidate AS contractor_districts.CANDIDATE COMMENT = 'Candidate contractor: the district''s own, or one serving a district next to it',
    contractor_districts.switch_is_current AS contractor_districts.IS_CURRENT COMMENT = 'The district''s own contractor',
    contractor_districts.switch_via_districts AS contractor_districts.VIA_DISTRICTS COMMENT = 'The districts next to it the candidate serves',
    contractor_districts.switch_action AS contractor_districts.ACTION WITH SYNONYMS ('contractor action')
      COMMENT = 'Manter or Rever on the district''s own row; Propor mudança on the cheapest cheaper neighbour; Alternativa otherwise',

    dealer_value_info.dealer_assumption_order AS dealer_value_info.ASSUMPTION_ORDER COMMENT = 'Order to show the assumptions in',
    dealer_value_info.dealer_assumption_code AS dealer_value_info.ASSUMPTION_CODE COMMENT = 'CLAWBACK_FULL_DAYS, CLAWBACK_HALF_DAYS, OUTLIER_SE, GROSS_MARGIN, OWN_COST_PER_SALE, LIFETIME_MONTHS, DISCOUNT_RATE or SAME_BRAND',
    dealer_value_info.dealer_assumption AS dealer_value_info.ASSUMPTION COMMENT = 'What is assumed, in Portuguese',
    dealer_value_info.dealer_assumption_unit AS dealer_value_info.UNIT COMMENT = 'Unit of the value',
    dealer_value_info.dealer_assumption_source AS dealer_value_info.SOURCE COMMENT = 'Where the value comes from, or why there is none',
    dealer_value_info.dealer_assumption_is_estimate AS dealer_value_info.IS_ESTIMATE COMMENT = 'TRUE for a choice or an assumption SID cannot confirm; NULL with no value',

    channel_value.channel_sales_channel AS channel_value.SALES_CHANNEL WITH SYNONYMS ('sales channel', 'canal de venda')
      COMMENT = 'Loja SnowTelco, Loja online e app, Televendas, Agentes e revendedores or Venda porta-a-porta',
    channel_value.channel_brand AS channel_value.BRAND COMMENT = 'Brand the customer signed with: SnowTelco or Floco',
    channel_value.channel_signup_quarter AS channel_value.SIGNUP_QUARTER COMMENT = 'First day of the quarter of the sign-up',
    channel_value.channel_is_dealer AS channel_value.IS_DEALER_CHANNEL COMMENT = 'The channel earns a commission (authorised agents, door-to-door firms)',
    channel_value.channel_is_complete AS channel_value.IS_COMPLETE COMMENT = 'Every sign-up of the quarter has a year in the data, so its first-year measures are final',

    dealers.dealer AS dealers.DEALER WITH SYNONYMS ('dealer name', 'revendedor') COMMENT = 'Dealer, e.g. Agente SnowTelco Funchal 2',
    dealers.dealer_type AS dealers.DEALER_TYPE COMMENT = 'Agente autorizado or Empresa de venda porta a porta',
    dealers.dealer_area AS dealers.AREA COMMENT = 'Where it sells: a district for an agent, a region for a door-to-door firm',
    dealers.dealer_is_outlier AS dealers.IS_OUTLIER COMMENT = 'Its customers'' first-year churn is beyond 3.5 standard errors of its type''s: only then more than chance',
    dealers.dealer_action AS dealers.DEALER_ACTION WITH SYNONYMS ('grow or cut') COMMENT = 'Manter; Rever or Fazer crescer only for an outlier',

    care_sourcing_info.care_assumption_order AS care_sourcing_info.ASSUMPTION_ORDER COMMENT = 'Order to show the assumptions in',
    care_sourcing_info.care_assumption_code AS care_sourcing_info.ASSUMPTION_CODE COMMENT = 'SOCIAL_SECURITY, OVERHEAD_EUR_HOUR, TURNOVER_IN_HOUSE, TURNOVER_OUTSOURCER, SAME_QUALITY, SAME_PAY or SUBSIDY_SPREAD',
    care_sourcing_info.care_assumption AS care_sourcing_info.ASSUMPTION COMMENT = 'What is assumed, in Portuguese',
    care_sourcing_info.care_assumption_unit AS care_sourcing_info.UNIT COMMENT = 'Unit of the value',
    care_sourcing_info.care_assumption_source AS care_sourcing_info.SOURCE COMMENT = 'Where the value comes from, or why there is none',
    care_sourcing_info.care_assumption_is_estimate AS care_sourcing_info.IS_ESTIMATE COMMENT = 'TRUE for an assumption SID cannot confirm; NULL with no value',

    care_sourcing_months.care_month_queue AS care_sourcing_months.QUEUE_NAME COMMENT = 'Queue',
    care_sourcing_months.care_month_employer AS care_sourcing_months.EMPLOYER COMMENT = 'Atalaia Contact or SnowTelco',
    care_sourcing_months.care_month_is_outsourced AS care_sourcing_months.IS_OUTSOURCED COMMENT = 'The outsourcer''s queue',

    care_sourcing.care_year AS care_sourcing.YEAR COMMENT = 'Year; 2025 is the latest whole one',
    care_sourcing.care_is_complete_year AS care_sourcing.IS_COMPLETE_YEAR COMMENT = 'All 12 months invoiced',
    care_sourcing.care_queue AS care_sourcing.QUEUE_NAME WITH SYNONYMS ('queue', 'fila') COMMENT = 'Queue, e.g. Faturação e pagamentos, Linha Empresas',
    care_sourcing.care_employer AS care_sourcing.EMPLOYER WITH SYNONYMS ('outsourcer or in house') COMMENT = 'Atalaia Contact (bought) or SnowTelco (made in house)',
    care_sourcing.care_is_outsourced AS care_sourcing.IS_OUTSOURCED COMMENT = 'The outsourcer''s queue',
    care_sourcing.care_handles_contacts AS care_sourcing.CONTACTS > 0
      COMMENT = 'The queue handles contact-centre contacts: FALSE for Televendas (which sells), the billing back office and the written complaints'
  )
  METRICS (
    roaming_settlements.roaming_gb_in AS SUM(roaming_settlements.GB_IN) COMMENT = 'GB partners'' customers used on our network',
    roaming_settlements.roaming_gb_out AS SUM(roaming_settlements.GB_OUT) COMMENT = 'GB our customers used abroad',
    roaming_settlements.roaming_receivable_eur AS SUM(roaming_settlements.RECEIVABLE_EUR) COMMENT = 'What partners owed us, EUR',
    roaming_settlements.roaming_payable_eur AS SUM(roaming_settlements.PAYABLE_EUR) COMMENT = 'What we owed partners, EUR',
    roaming_settlements.roaming_net_eur AS SUM(roaming_settlements.NET_EUR) COMMENT = 'Receivable less payable, EUR',
    roaming_settlements.roaming_settlements_paid_late AS COUNT_IF(roaming_settlements.IS_PAID_LATE) COMMENT = 'Settlements paid after the due date',
    roaming_settlements.roaming_overdue_eur AS SUM(roaming_settlements.OVERDUE_EUR) COMMENT = 'Still owed past the due date at the end of the data, EUR',

    roaming_partners.partner_count AS COUNT(roaming_partners.PARTNER_ID) COMMENT = 'Roaming partners',
    roaming_partners.partner_gb_in AS SUM(roaming_partners.GB_IN) COMMENT = 'GB the partner''s customers used on our network',
    roaming_partners.partner_gb_out AS SUM(roaming_partners.GB_OUT) COMMENT = 'GB our customers used on the partner''s',
    roaming_partners.partner_data_rate_eur AS AVG(roaming_partners.DATA_RATE_EUR) COMMENT = 'Rate per GB, the same both ways; read one partner at a time',
    roaming_partners.partner_receivable_eur AS SUM(roaming_partners.RECEIVABLE_EUR) COMMENT = 'What the partner owed us, EUR',
    roaming_partners.partner_payable_eur AS SUM(roaming_partners.PAYABLE_EUR) COMMENT = 'What we owed the partner, EUR',
    roaming_partners.partner_net_eur AS SUM(roaming_partners.NET_EUR) WITH SYNONYMS ('net contribution') COMMENT = 'Receivable less payable, EUR',
    roaming_partners.rate_cut_effect_eur AS SUM(roaming_partners.RATE_CUT_EFFECT_EUR)
      COMMENT = 'What cutting the reciprocal rates by a tenth would do to the net, EUR: positive only where we are net outbound',
    roaming_partners.partner_paid_late AS SUM(roaming_partners.PAID_LATE) COMMENT = 'Settlements paid late',
    roaming_partners.partner_overdue_eur AS SUM(roaming_partners.OVERDUE_EUR) COMMENT = 'Owed past the due date at the end of the data, EUR',

    interconnect.minutes_in AS SUM(interconnect.MINUTES_IN) COMMENT = 'Minutes the operators'' customers ended on our network',
    interconnect.minutes_out AS SUM(interconnect.MINUTES_OUT) COMMENT = 'Minutes our customers ended on theirs',
    interconnect.interconnect_receivable_eur AS SUM(interconnect.RECEIVABLE_EUR) COMMENT = 'What the operators owe us, EUR',
    interconnect.interconnect_payable_eur AS SUM(interconnect.PAYABLE_EUR) COMMENT = 'What we owe them, EUR',
    interconnect.interconnect_net_eur AS SUM(interconnect.NET_EUR) COMMENT = 'Receivable less payable, EUR',
    interconnect.interconnect_open_eur AS SUM(IFF(interconnect.IS_OPEN, interconnect.NET_EUR, 0)) COMMENT = 'Net of the settlements not paid yet, EUR',

    contractor_months.contractor_installs AS SUM(contractor_months.INSTALLS) COMMENT = 'Installations completed',
    contractor_months.contractor_repairs AS SUM(contractor_months.REPAIRS) COMMENT = 'Repairs and equipment swaps completed',
    contractor_months.contractor_callouts AS SUM(contractor_months.CALLOUTS) COMMENT = 'Visits failed for a reason not the contractor''s, paid as call-outs',
    contractor_months.contractor_unpaid_visits AS SUM(contractor_months.UNPAID_VISITS) COMMENT = 'Visits failed for want of material, not paid',
    contractor_months.contractor_value_eur AS SUM(contractor_months.VALUE_AT_PRICES_EUR) COMMENT = 'The visits at the contract prices, EUR before VAT',
    contractor_months.contractor_invoiced_eur AS SUM(contractor_months.INVOICED_EUR) WITH SYNONYMS ('contractor spend') COMMENT = 'Invoiced before VAT, EUR',
    contractor_months.contractor_not_invoiced_eur AS SUM(IFF(contractor_months.SETTLEMENT_ID IS NULL, contractor_months.VALUE_AT_PRICES_EUR, 0))
      COMMENT = 'Work done but not invoiced yet, at the contract prices, EUR',
    contractor_months.contractor_invoice_count AS COUNT(contractor_months.SETTLEMENT_ID) COMMENT = 'Invoices',
    contractor_months.contractor_month_first_time_fix_rate AS SUM(contractor_months.FIRST_TIME_FIXES) / NULLIF(SUM(contractor_months.FIRST_VISITS), 0)
      COMMENT = 'First visits that finished the work (a decimal)',
    contractor_months.contractor_month_own_failure_rate AS SUM(contractor_months.OWN_FAILURES) / NULLIF(SUM(contractor_months.ELIGIBLE_FIRST_VISITS) - SUM(contractor_months.COMMON_FAILURES), 0)
      COMMENT = 'Own failures over the first visits that could fail and did not for another reason (a decimal)',

    contractors.contractor_count AS COUNT(contractors.PARTNER_ID) COMMENT = 'Field contractors',
    contractors.contractor_jobs AS SUM(contractors.JOBS) COMMENT = 'Jobs done: installations, repairs and swaps completed',
    contractors.contractor_period_invoiced_eur AS SUM(contractors.INVOICED_EUR) COMMENT = 'Invoiced before VAT in the period, EUR',
    contractors.contractor_eur_per_job AS SUM(contractors.INVOICED_EUR) / NULLIF(SUM(contractors.JOBS), 0) COMMENT = 'Invoiced per job done, EUR',
    contractors.contractor_eur_per_first_time_fix AS SUM(contractors.INVOICED_EUR) / NULLIF(SUM(contractors.FIRST_TIME_FIXES), 0) WITH SYNONYMS ('value for money')
      COMMENT = 'Invoiced per first visit that finished the work, EUR: the price of a job done right first time',
    contractors.contractor_first_time_fix_rate AS SUM(contractors.FIRST_TIME_FIXES) / NULLIF(SUM(contractors.FIRST_VISITS), 0) COMMENT = 'First-time fixes over first visits (a decimal)',
    contractors.contractor_own_failure_rate AS SUM(contractors.OWN_FAILURES) / NULLIF(SUM(contractors.ELIGIBLE_FIRST_VISITS) - SUM(contractors.COMMON_FAILURES), 0)
      COMMENT = 'Own-failure rate: first visits failed for want of material over those that could fail and did not for another reason (a decimal)',
    contractors.contractor_own_failure_se AS AVG(contractors.OWN_FAILURE_SE) COMMENT = 'Standard error of the own-failure rate (a decimal); read one contractor at a time',

    contractor_districts.switch_cost_eur AS SUM(contractor_districts.COST_EUR) COMMENT = 'The district''s last 12 months of work at the candidate''s prices, EUR before VAT',
    contractor_districts.switch_saving_eur AS SUM(contractor_districts.SAVING_EUR) COMMENT = 'Saving a year against the district''s own contractor, EUR (negative when dearer)',
    contractor_districts.switch_own_failures AS SUM(contractor_districts.OWN_FAILURES) COMMENT = 'Own failures a year at the candidate''s rate',
    contractor_districts.switch_extra_own_failures AS SUM(contractor_districts.EXTRA_OWN_FAILURES) COMMENT = 'Against the district''s own contractor',
    contractor_districts.switch_extra_delay_days AS SUM(contractor_districts.EXTRA_DELAY_DAYS) COMMENT = 'Days of delay those add',
    contractor_districts.switch_extra_complaints AS SUM(contractor_districts.EXTRA_COMPLAINTS) COMMENT = 'Complaints those add',

    dealer_value_info.dealer_assumption_value AS SUM(dealer_value_info.VALUE) COMMENT = 'The assumption''s value, in its unit; NULL where no source was verified. Read one assumption at a time',

    channel_value.channel_signups AS SUM(channel_value.SIGNUPS) WITH SYNONYMS ('new customers', 'sign-ups') COMMENT = 'New residential customers signed',
    channel_value.channel_left_180d AS SUM(channel_value.LEFT_180D) COMMENT = 'Of them, those who left within 180 days (the clawback window)',
    channel_value.channel_left_365d AS SUM(channel_value.LEFT_365D) COMMENT = 'Those who left within 365 days, in the complete quarters',
    channel_value.channel_first_year_churn AS SUM(channel_value.LEFT_365D) / NULLIF(SUM(IFF(channel_value.IS_COMPLETE, channel_value.SIGNUPS, 0)), 0)
      WITH SYNONYMS ('first-year churn') COMMENT = 'Share of the new customers of the complete quarters who left within 365 days (a decimal)',
    channel_value.channel_revenue_12m_eur AS SUM(channel_value.REVENUE_12M_EUR) COMMENT = 'Their first year''s revenue, billed and top-ups, before VAT, EUR',
    channel_value.channel_revenue_per_sale AS SUM(channel_value.REVENUE_12M_EUR) / NULLIF(SUM(IFF(channel_value.IS_COMPLETE, channel_value.SIGNUPS, 0)), 0)
      COMMENT = 'First-year revenue per new customer, EUR',
    channel_value.channel_commission_eur AS SUM(channel_value.COMMISSION_EUR) COMMENT = 'Commission paid on their sign-ups, before VAT, EUR',
    channel_value.channel_clawbacks AS SUM(channel_value.CLAWBACKS) COMMENT = 'Commissions clawed back on them',
    channel_value.channel_clawback_eur AS SUM(channel_value.CLAWBACK_EUR) COMMENT = 'Amount clawed back, EUR',
    channel_value.channel_net_commission_per_sale AS (SUM(channel_value.COMMISSION_EUR) - SUM(channel_value.CLAWBACK_EUR)) / NULLIF(SUM(channel_value.SIGNUPS), 0)
      COMMENT = 'Commission less clawbacks per new customer, EUR',
    channel_value.channel_value_per_sale AS (SUM(channel_value.REVENUE_12M_EUR) - SUM(IFF(channel_value.IS_COMPLETE, channel_value.COMMISSION_EUR - channel_value.CLAWBACK_EUR, 0)))
      / NULLIF(SUM(IFF(channel_value.IS_COMPLETE, channel_value.SIGNUPS, 0)), 0)
      WITH SYNONYMS ('value of a sale', 'customer value') COMMENT = 'First-year revenue less the net commission per new customer of the complete quarters, EUR: before the gross margin and the channel''s own costs',
    channel_value.channel_break_even_own_cost AS SUM(channel_value.BREAK_EVEN_OWN_COST_EUR * channel_value.SIGNUPS) / NULLIF(SUM(IFF(channel_value.BREAK_EVEN_OWN_COST_EUR IS NULL, 0, channel_value.SIGNUPS)), 0)
      COMMENT = 'For shops, online and telesales: the own cost per sale up to which their sale is worth at least an authorised agent''s in the same brand, EUR',

    dealers.dealer_count AS COUNT(dealers.PARTNER_ID) COMMENT = 'Dealers',
    dealers.dealer_sales AS SUM(dealers.SALES) COMMENT = 'Orders they were paid a commission on',
    dealers.dealer_commission_eur AS SUM(dealers.COMMISSION_EUR) WITH SYNONYMS ('commissions paid') COMMENT = 'Commissions, before VAT, EUR',
    dealers.dealer_clawbacks AS SUM(dealers.CLAWBACKS) COMMENT = 'Commissions clawed back',
    dealers.dealer_clawback_eur AS SUM(dealers.CLAWBACK_EUR) COMMENT = 'Amount clawed back, EUR',
    dealers.dealer_commission_per_sale AS (SUM(dealers.COMMISSION_EUR) - SUM(dealers.CLAWBACK_EUR)) / NULLIF(SUM(dealers.SALES), 0) COMMENT = 'Commission less clawbacks per sale, EUR',
    dealers.dealer_cohort_sales AS SUM(dealers.COHORT_SALES) COMMENT = 'Their new residential customers in the complete quarters: the base of the churn and value measures',
    dealers.dealer_first_year_churn AS SUM(dealers.LEFT_365D) / NULLIF(SUM(dealers.COHORT_SALES), 0) COMMENT = 'Share of those who left within 365 days (a decimal)',
    dealers.dealer_gap_to_type_pp AS AVG(dealers.GAP_TO_TYPE_PP) COMMENT = 'Its first-year churn less its type''s, percentage points; read one dealer at a time',
    dealers.dealer_churn_se_pp AS AVG(dealers.LEFT_365D_SE_PP) COMMENT = 'What chance alone moves its rate by (one standard error), percentage points; read one dealer at a time',
    dealers.dealer_z_score AS AVG(dealers.Z_SCORE) COMMENT = 'Its gap in standard errors; beyond 3.5 either way it is an outlier. Read one dealer at a time',
    dealers.dealer_outliers AS COUNT_IF(dealers.IS_OUTLIER) COMMENT = 'Dealers whose customers leave more or less than their type''s beyond chance',
    dealers.dealer_type_spread_pp AS AVG(dealers.TYPE_SPREAD_PP) COMMENT = 'Spread of the first-year churn of the dealers of a type, percentage points; read one type at a time',
    dealers.dealer_type_chance_pp AS AVG(dealers.TYPE_CHANCE_PP) COMMENT = 'The spread chance alone would give them, percentage points; read one type at a time',
    dealers.dealer_value_per_sale AS SUM(dealers.VALUE_PER_SALE_EUR * dealers.COHORT_SALES) / NULLIF(SUM(dealers.COHORT_SALES), 0)
      COMMENT = 'First-year revenue less the net commission per new customer, before the gross margin, EUR',

    care_sourcing_info.care_assumption_value AS SUM(care_sourcing_info.VALUE) COMMENT = 'The assumption''s value, in its unit; NULL where no source was verified. Read one assumption at a time',

    care_sourcing_months.care_month_hours AS SUM(care_sourcing_months.AGENT_HOURS + care_sourcing_months.SUPERVISOR_HOURS) COMMENT = 'Hours worked, agents and supervisors, training included',
    care_sourcing_months.care_month_contacts AS SUM(care_sourcing_months.CONTACTS) COMMENT = 'Contact-centre contacts handled',
    care_sourcing_months.care_month_bought_eur AS SUM(care_sourcing_months.BOUGHT_EUR) COMMENT = 'The hours at the outsourcer''s prices, EUR before VAT',
    care_sourcing_months.care_month_made_pay_eur AS SUM(care_sourcing_months.MADE_PAY_EUR) COMMENT = 'The hours at SnowTelco''s own loaded pay, EUR, before overheads',
    care_sourcing_months.care_month_aht_min AS SUM(care_sourcing_months.HANDLE_MINUTES) / NULLIF(SUM(care_sourcing_months.CALLS_HANDLED), 0) COMMENT = 'Average minutes handling a call',
    care_sourcing_months.care_month_sl60 AS SUM(care_sourcing_months.CALLS_WITHIN_60S) / NULLIF(SUM(care_sourcing_months.CALLS_ANSWERED), 0)
      COMMENT = 'Calls answered within 60 seconds over calls answered (a decimal)',
    care_sourcing_months.care_month_repeat_rate AS SUM(care_sourcing_months.REPEAT_CONTACTS) / NULLIF(SUM(care_sourcing_months.CONTACTS), 0)
      COMMENT = 'Contacts whose customer came back within 7 days (a decimal)',

    care_sourcing.care_hours AS SUM(care_sourcing.AGENT_HOURS + care_sourcing.SUPERVISOR_HOURS) COMMENT = 'Hours worked, agents and supervisors, training included',
    care_sourcing.care_contacts AS SUM(care_sourcing.CONTACTS) COMMENT = 'Contact-centre contacts handled',
    care_sourcing.care_bought_eur AS SUM(care_sourcing.BOUGHT_EUR) WITH SYNONYMS ('outsourcing cost') COMMENT = 'The hours at the outsourcer''s prices, EUR before VAT: for its queues, what it invoiced',
    care_sourcing.care_made_pay_eur AS SUM(care_sourcing.MADE_PAY_EUR) WITH SYNONYMS ('in-house cost') COMMENT = 'The hours at SnowTelco''s own loaded pay, EUR: before the overheads, which have no value in SID',
    care_sourcing.care_bought_per_contact AS SUM(care_sourcing.BOUGHT_EUR) / NULLIF(SUM(care_sourcing.CONTACTS), 0) WITH SYNONYMS ('cost per contact bought')
      COMMENT = 'Bought over the contacts handled, EUR',
    care_sourcing.care_made_pay_per_contact AS SUM(care_sourcing.MADE_PAY_EUR) / NULLIF(SUM(care_sourcing.CONTACTS), 0) WITH SYNONYMS ('cost per contact made')
      COMMENT = 'Made pay over the contacts handled, EUR, before overheads',
    care_sourcing.care_break_even_overhead_eur AS SUM(care_sourcing.BREAK_EVEN_OVERHEAD_EUR) COMMENT = 'Bought less made pay, EUR: the overheads an in-house team could carry before making cost more',
    care_sourcing.care_break_even_overhead_hour AS SUM(care_sourcing.BREAK_EVEN_OVERHEAD_EUR) / NULLIF(SUM(care_sourcing.AGENT_HOURS + care_sourcing.SUPERVISOR_HOURS), 0)
      WITH SYNONYMS ('break-even overhead') COMMENT = 'The same per hour worked, EUR: the overhead an hour at which making costs as much as buying',
    care_sourcing.care_break_even_overhead_share AS SUM(care_sourcing.BREAK_EVEN_OVERHEAD_EUR) / NULLIF(SUM(care_sourcing.MADE_PAY_EUR), 0)
      COMMENT = 'The same over the made pay (a decimal)',
    care_sourcing.care_aht_min AS AVG(care_sourcing.AHT_MIN) COMMENT = 'Average minutes handling a call; read one queue at a time',
    care_sourcing.care_sl60_pct AS AVG(care_sourcing.SL60_PCT) COMMENT = 'Calls answered within 60 seconds, %; read one queue at a time',
    care_sourcing.care_repeat_7d_pct AS AVG(care_sourcing.REPEAT_7D_PCT) COMMENT = 'Contacts whose customer came back within 7 days, %; read one queue at a time',
    care_sourcing.care_buy_agent_eur_hour AS AVG(care_sourcing.BUY_AGENT_EUR_HOUR) COMMENT = 'The outsourcer''s price of an agent hour, EUR; read one year at a time',
    care_sourcing.care_make_agent_eur_hour AS AVG(care_sourcing.MAKE_AGENT_EUR_HOUR) COMMENT = 'SnowTelco''s own loaded pay per agent hour, EUR; read one year at a time'
  )
  COMMENT = 'The partners we exchange traffic or work with: roaming partners'' traffic and money each way, the interconnect balance with the Portuguese operators, and the field contractors: their value per job done right first time, their invoices against the work SID records, and where a neighbouring district''s contractor would cost less; and the dealer channels: what a new customer is worth in the first year by sales channel and dealer, after commissions and clawbacks, and which dealers keep their customers worse or better beyond chance; and care make-or-buy: what a care contact costs bought from the outsourcer against made in house, and the overhead an in-house team could carry before it costs more.'
  AI_SQL_GENERATION 'roaming_partners is by partner and year (partner_year): 2026 covers only the months settled so far, as a month is settled about 25 days after it ends; filter partner_year, never months, for it. roaming_settlements and interconnect are by month of the traffic: filter months.year or months.month_label. Rates are the same both ways, so a lower rate helps only where partner_is_net_outbound is TRUE: quote rate_cut_effect_eur for it. contractors is by contractor and period: filter contractor_period to ''Últimos 12 meses'' or ''Todo o período'', never both, and never months. contractor_months is by month of the visits; a month is invoiced early the next, so the last month shows contractor_not_invoiced_eur. contractor_districts covers the last 12 complete months; switch_action ''Propor mudança'' is the cheapest neighbouring contractor, and its extra own failures, delay and complaints are what the saving costs in service. Own-failure and first-time-fix rates are decimals. channel_value is by sales channel, brand and quarter of sign-up: filter channel_is_complete = TRUE for first-year measures, and compare channels within one channel_brand, as Floco customers leave far more and sign up almost only online. channel_value_per_sale is the first year''s revenue less the net commission, before the gross margin and the channels'' own costs, which SID does not hold (dealer_value_info): for shops, online and telesales quote channel_break_even_own_cost. dealers has one row a dealer; their first-year churn differs no more than chance makes it, so never call a dealer worse or better unless dealer_is_outlier is TRUE (beyond 3.5 standard errors), and say so. Shares are decimals; the _pp metrics are percentage points. care_sourcing is by year and queue: filter care_year (2025 is the latest whole year, care_is_complete_year), never months. For the cost per contact filter care_handles_contacts = TRUE: Televendas sells and the back office and written complaints handle no contact-centre contacts. care_made_pay_eur is SnowTelco''s own loaded pay before the overheads of an in-house team, which have no value in SID (care_sourcing_info): never state a saving from bringing care in house; quote care_break_even_overhead_hour, the overhead an hour at which making costs as much as buying. Each queue has one employer, so the same service either way is an assumption, and different queues are not like for like. care_sourcing_months is by month for trends; a salaried team''s cost an hour swings with holidays, so compare whole years. Country names are in Portuguese, e.g. Reino Unido, Espanha, Estados Unidos. Text values are in Portuguese, e.g. partner_action ''Cobrar'', termination ''Terminação fixa''.'
  AI_QUESTION_CATEGORIZATION 'This view covers the roaming partners (what they owe us and we owe them, the net, what a rate cut would do, who pays late) and the interconnect balance with MEO, NOS, Vodafone, DIGI and Lycamobile. It also covers the field contractors who install and repair at customers'' homes: their prices, value per job, own failures, invoices, and where switching a district to a neighbouring contractor would save money. It also covers the dealer channels: what a new customer is worth in the first year by sales channel and by authorised agent or door-to-door firm, net of commissions and clawbacks, and which dealers keep their customers worse than chance would explain. It also covers the care make-or-buy: what a care contact costs bought from the outsourcer Atalaia Contact against made by SnowTelco''s own staff, and how much overhead an in-house team could carry before it cost more. Channel partners, suppliers, commissions and every other settlement are in SV_PARTNERS; our customers'' roaming use and bills in SV_REVENUE.'
  AI_VERIFIED_QUERIES (
    vq_roaming_partner_net AS (
      QUESTION 'Which roaming partners were worth most to us in 2025, and which cost us?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNER_PLAN METRICS roaming_partners.partner_receivable_eur, roaming_partners.partner_payable_eur, roaming_partners.partner_net_eur, roaming_partners.rate_cut_effect_eur DIMENSIONS roaming_partners.partner, roaming_partners.partner_country, roaming_partners.partner_action WHERE roaming_partners.partner_year = 2025) ORDER BY partner_net_eur DESC'
    ),
    vq_roaming_partner_actions AS (
      QUESTION 'Which roaming partners owe us money past due, and where would renegotiating the rate pay?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNER_PLAN METRICS roaming_partners.partner_count, roaming_partners.partner_net_eur, roaming_partners.partner_overdue_eur, roaming_partners.rate_cut_effect_eur DIMENSIONS roaming_partners.partner_action WHERE roaming_partners.partner_year = 2026) ORDER BY partner_overdue_eur DESC'
    ),
    vq_interconnect_balance AS (
      QUESTION 'What is our interconnect balance with each operator, by kind of termination?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNER_PLAN METRICS interconnect.minutes_in, interconnect.minutes_out, interconnect.interconnect_net_eur DIMENSIONS interconnect.operator, interconnect.termination WHERE months.year = 2025) ORDER BY operator, termination'
    ),
    vq_interconnect_by_month AS (
      QUESTION 'How has the interconnect balance moved month by month?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNER_PLAN METRICS interconnect.interconnect_receivable_eur, interconnect.interconnect_payable_eur, interconnect.interconnect_net_eur DIMENSIONS months.month_label) ORDER BY month_label'
    ),

    vq_contractor_value AS (
      QUESTION 'Which field contractor gives the best value per job done right the first time?'
      VERIFIED_AT 1798243200
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNER_PLAN METRICS contractors.contractor_jobs, contractors.contractor_eur_per_job, contractors.contractor_eur_per_first_time_fix, contractors.contractor_own_failure_rate DIMENSIONS contractors.contractor_value_rank, contractors.contractor, contractors.contractor_area WHERE contractors.contractor_period = ''Últimos 12 meses'') ORDER BY contractor_value_rank'
    ),
    vq_contractor_switches AS (
      QUESTION 'Where would handing a district to a neighbouring contractor save money, and what would it cost in service?'
      VERIFIED_AT 1798243200
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNER_PLAN METRICS contractor_districts.switch_saving_eur, contractor_districts.switch_extra_own_failures, contractor_districts.switch_extra_delay_days, contractor_districts.switch_extra_complaints DIMENSIONS contractor_districts.switch_district, contractor_districts.switch_current_contractor, contractor_districts.switch_candidate WHERE contractor_districts.switch_action = ''Propor mudança'') ORDER BY switch_saving_eur DESC'
    ),

    vq_channel_value AS (
      QUESTION 'What is a new customer worth in their first year by sales channel, after commissions and clawbacks?'
      VERIFIED_AT 1798243200
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNER_PLAN METRICS channel_value.channel_signups, channel_value.channel_first_year_churn, channel_value.channel_revenue_per_sale, channel_value.channel_net_commission_per_sale, channel_value.channel_value_per_sale, channel_value.channel_break_even_own_cost DIMENSIONS channel_value.channel_brand, channel_value.channel_sales_channel WHERE channel_value.channel_is_complete = TRUE) ORDER BY channel_brand DESC, channel_value_per_sale DESC'
    ),
    vq_dealer_outliers AS (
      QUESTION 'Which dealers keep their customers worse than the rest, beyond chance?'
      VERIFIED_AT 1798243200
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNER_PLAN METRICS dealers.dealer_cohort_sales, dealers.dealer_first_year_churn, dealers.dealer_gap_to_type_pp, dealers.dealer_churn_se_pp, dealers.dealer_z_score DIMENSIONS dealers.dealer, dealers.dealer_type, dealers.dealer_area, dealers.dealer_is_outlier, dealers.dealer_action) ORDER BY dealer_z_score DESC'
    ),

    vq_care_make_or_buy AS (
      QUESTION 'What does a care contact cost bought from the outsourcer against made in house, queue by queue, in 2025?'
      VERIFIED_AT 1798243200
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNER_PLAN METRICS care_sourcing.care_contacts, care_sourcing.care_bought_per_contact, care_sourcing.care_made_pay_per_contact, care_sourcing.care_aht_min, care_sourcing.care_sl60_pct, care_sourcing.care_repeat_7d_pct DIMENSIONS care_sourcing.care_employer, care_sourcing.care_queue WHERE care_sourcing.care_year = 2025 AND care_sourcing.care_handles_contacts = TRUE) ORDER BY care_employer, care_queue'
    ),
    vq_care_break_even AS (
      QUESTION 'How much overhead an hour could an in-house team carry before it costs more than the outsourcer?'
      VERIFIED_AT 1798243200
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNER_PLAN METRICS care_sourcing.care_hours, care_sourcing.care_bought_eur, care_sourcing.care_made_pay_eur, care_sourcing.care_break_even_overhead_eur, care_sourcing.care_break_even_overhead_hour, care_sourcing.care_break_even_overhead_share DIMENSIONS care_sourcing.care_employer WHERE care_sourcing.care_year = 2025 AND care_sourcing.care_handles_contacts = TRUE) ORDER BY care_employer'
    )
  )
  WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY')
  COPY GRANTS;
