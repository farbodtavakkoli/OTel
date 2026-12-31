-- =============================================================================
-- SV_FINANCE: the finance office's figures, for Cortex Analyst and BI: the year-end landing against the
-- annual plan (tested on 2025), the bad-debt provision on the open receivables (learned on 2025 month
-- ends, tested on 2026's), the loyalty points liability and breakage, the cost of non-quality, what
-- moving the customers on paper bills to electronic invoices saves, and the cost to serve each
-- customer against its revenue. Built by 2sd_bad_debt_provision.sql, 2se_digital_shift.sql,
-- 2ya_landing.sql, 2yb_loyalty_liability.sql, 2yc_non_quality.sql and 2yd_cost_to_serve.sql.
-- Revenue, bills and collections are in SV_REVENUE; the plan's targets by KPI in the views that own each
-- KPI; the loyalty programme's tiers and movements in SV_SALES.
-- CREATE OR REPLACE ... COPY GRANTS keeps the grants across runs.
-- =============================================================================
CREATE OR REPLACE SEMANTIC VIEW SID_ANALYTICS.SEMANTIC.SV_FINANCE
  TABLES (
    months AS SID_ANALYTICS.SEMANTIC.DIM_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('calendar', 'meses')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Calendar months of the data.',
    landing_months AS SID_ANALYTICS.SEMANTIC.FCT_LANDING_MONTH PRIMARY KEY (KPI_CODE, MONTH_START)
      WITH SYNONYMS ('landing by month')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE', SID_CORE.GOVERNANCE.SID_ABE = 'BusinessPlan')
      COMMENT = 'Each scorecard KPI by month: its actual, the plan''s target, and the forecast for November and December.',
    landing AS SID_ANALYTICS.SEMANTIC.FCT_LANDING PRIMARY KEY (YEAR, KPI_CODE)
      WITH SYNONYMS ('year-end landing', 'landing against plan', 'fecho do ano')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE', SID_CORE.GOVERNANCE.SID_ABE = 'BusinessPlan')
      COMMENT = 'Each scorecard KPI''s landing against the plan for the year, tested on 2025.',
    receivables AS SID_ANALYTICS.SEMANTIC.FCT_RECEIVABLE_MONTH PRIMARY KEY (MONTH_END, AGE_BUCKET, CREDIT_RATING)
      WITH SYNONYMS ('receivables', 'open bills by age', 'dívidas de clientes')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerBill')
      COMMENT = 'The bills open at each month end, by age past due and credit rating, with what of them was later written off.',
    provision_rates AS SID_ANALYTICS.SEMANTIC.FCT_PROVISION_RATE PRIMARY KEY (AGE_BUCKET, CREDIT_RATING)
      WITH SYNONYMS ('loss rates', 'provision matrix')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerBill')
      COMMENT = 'The provision matrix: the share of each age and credit rating''s open bills later written off, learned on 2025''s month ends and tested on 2026''s.',
    provisions AS SID_ANALYTICS.SEMANTIC.FCT_PROVISION_MONTH PRIMARY KEY (MONTH_END)
      WITH SYNONYMS ('bad-debt provision', 'imparidade de clientes')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerBill')
      COMMENT = 'At each month end: the open receivables, the provision the matrix gives, the simpler rules, and what was later written off.',
    loyalty_months AS SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_POINTS_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('Snow Pontos', 'loyalty points')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'LoyaltyProgram')
      COMMENT = 'By month: the Snow Pontos earned, redeemed, cancelled and held, and their value.',
    loyalty_members AS SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_MEMBER PRIMARY KEY (CUSTOMER_ID)
      WITH SYNONYMS ('loyalty liability', 'points liability', 'breakage')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'LoyaltyAccount')
      COMMENT = 'Each member at the end of the data: the points held and what their history says they will redeem.',
    non_quality AS SID_ANALYTICS.SEMANTIC.FCT_NON_QUALITY_MONTH PRIMARY KEY (MONTH_START, ITEM_CODE)
      WITH SYNONYMS ('cost of non-quality', 'cost of poor quality', 'custo da não qualidade')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE', SID_CORE.GOVERNANCE.SID_ABE = 'BusinessPlan')
      COMMENT = 'By month, each cost of service failing the customer, with what it is in the accounts.',

    paper_customers AS SID_ANALYTICS.SEMANTIC.FCT_PAPER_BILL_CUSTOMER PRIMARY KEY (CUSTOMER_ID)
      WITH SYNONYMS ('paper bills', 'paper invoices', 'faturas em papel', 'move to electronic invoices')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerBill')
      COMMENT = 'Each customer on paper bills at the end of the data: its paper bills in 12 months, whether it can take electronic invoices, the postage against the e-invoice discount, and what to do.',
    paper_switch_test AS SID_ANALYTICS.SEMANTIC.FCT_PAPER_SWITCH_TEST PRIMARY KEY (COHORT, READINESS)
      WITH SYNONYMS ('e-invoice switch rates', 'moves to electronic invoices')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerBill')
      COMMENT = 'The share of the customers on paper who were on electronic invoices a year on, by readiness: learned on 2024-25 and tested on 2025-26.',

    cost_to_serve AS SID_ANALYTICS.SEMANTIC.FCT_COST_TO_SERVE PRIMARY KEY (YEAR, CUSTOMER_ID)
      WITH SYNONYMS ('cost to serve', 'customer profitability', 'custo de servir')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'Customer')
      COMMENT = 'Each customer and year: its revenue, what serving it cost item by item (care, repairs, roaming, interconnect, network energy, postage, bad debt), the margin, and what winning it cost.',
    cost_pools AS SID_ANALYTICS.SEMANTIC.FCT_COST_TO_SERVE_POOL PRIMARY KEY (YEAR, POOL_CODE)
      WITH SYNONYMS ('cost pools', 'cost to serve by item')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE', SID_CORE.GOVERNANCE.SID_ABE = 'BusinessPlan')
      COMMENT = 'Each year''s costs as their sources hold them, what was shared out to the customers, by what, and what was left unallocated.',

    digital_shift_info AS SID_ANALYTICS.SEMANTIC.DIGITAL_SHIFT_INFO PRIMARY KEY (ASSUMPTION_CODE)
      WITH SYNONYMS ('paper bill assumptions', 'pressupostos da fatura eletrónica')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE', SID_CORE.GOVERNANCE.SID_ABE = 'BusinessPlan')
      COMMENT = 'The assumptions of the move from paper bills to electronic invoices, one a row, with their values, units and sources: CTT''s postage, the e-invoice discount measured on the bills; printing has none.'
  )
  RELATIONSHIPS (
    landing_months_to_months AS landing_months (MONTH_START) REFERENCES months,
    loyalty_months_to_months AS loyalty_months (MONTH_START) REFERENCES months,
    non_quality_to_months AS non_quality (MONTH_START) REFERENCES months
  )
  DIMENSIONS (
    months.month AS months.MONTH_START WITH SYNONYMS ('month start', 'mês') COMMENT = 'First day of the month',
    months.month_label AS months.MONTH_LABEL COMMENT = 'Month as YYYY-MM',
    months.year AS months.YEAR WITH SYNONYMS ('ano'),
    months.is_complete_month AS months.IS_COMPLETE COMMENT = 'FALSE for the current, partial month',

    landing_months.landing_month AS landing_months.MONTH_START COMMENT = 'Month; the landing runs to December, past the months of the data',
    landing_months.month_kpi AS landing_months.KPI COMMENT = 'The KPI, e.g. Receita retalhista',
    landing_months.month_kpi_code AS landing_months.KPI_CODE COMMENT = 'RECEITA, CLIENTES, ADESOES, CESSACOES, SIMS, BANDA_LARGA, NIVEL_SERVICO, DISPONIBILIDADE or RECLAMACOES',

    landing.landing_year AS landing.YEAR COMMENT = 'Plan year: 2025 is the test, 2026 the landing',
    landing.kpi AS landing.KPI WITH SYNONYMS ('KPI', 'indicador') COMMENT = 'Receita retalhista, Clientes ativos, Novos clientes, Clientes perdidos, Cartões SIM móveis, Banda larga fixa, Chamadas atendidas em 60 s, Disponibilidade das células or Reclamações escritas',
    landing.kpi_code AS landing.KPI_CODE COMMENT = 'The KPI as a code',
    landing.kpi_order AS landing.KPI_ORDER COMMENT = 'Order of the scorecard',
    landing.kpi_kind AS landing.KPI_KIND COMMENT = 'Fluxo (the year''s sum), Saldo (December) or Taxa (the average month)',
    landing.landing_method AS landing.METHOD COMMENT = 'How November and December are forecast',
    landing.is_on_plan AS landing.IS_ON_PLAN COMMENT = 'The landing is on the better side of the plan',

    receivables.receivable_month_end AS receivables.MONTH_END COMMENT = 'Month end',
    receivables.age_bucket AS receivables.AGE_BUCKET COMMENT = 'Age past due: Por vencer, 1-30, 31-60, 61-90, 91-120 or Mais de 120 (days)',
    receivables.age_order AS receivables.AGE_ORDER COMMENT = 'Order of the ages',
    receivables.credit_rating AS receivables.CREDIT_RATING COMMENT = 'Credit rating, 1 (lowest risk) to 5',
    receivables.is_outcome_final AS receivables.IS_OUTCOME_FINAL COMMENT = 'Long enough ago for the write-offs to be known',

    provision_rates.rate_age_bucket AS provision_rates.AGE_BUCKET COMMENT = 'Age past due',
    provision_rates.rate_age_order AS provision_rates.AGE_ORDER COMMENT = 'Order of the ages',
    provision_rates.rate_credit_rating AS provision_rates.CREDIT_RATING COMMENT = 'Credit rating',

    provisions.provision_month_end AS provisions.MONTH_END COMMENT = 'Month end',
    provisions.provision_period AS provisions.PERIOD COMMENT = 'Aprendizagem (2025, the matrix was learned on it), Teste (2026, write-offs known) or Em curso (write-offs still to come)',

    loyalty_members.member_class AS loyalty_members.MEMBER_CLASS COMMENT = 'Resgata, Não resgata (no redemption in 14 months or more) or Recente',
    loyalty_members.member_tier AS loyalty_members.TIER COMMENT = 'Bronze, Prata or Ouro',

    non_quality.item AS non_quality.ITEM WITH SYNONYMS ('cost item') COMMENT = 'The item, e.g. Créditos por indisponibilidade, Contactos sobre avarias',
    non_quality.item_code AS non_quality.ITEM_CODE COMMENT = 'The item as a code',
    non_quality.item_order AS non_quality.ITEM_ORDER COMMENT = 'Order of the items',
    non_quality.item_kind AS non_quality.ITEM_KIND COMMENT = 'Receita devolvida (already inside revenue), Custo, Passivo or Volume',
    non_quality.is_loss AS non_quality.IS_LOSS COMMENT = 'Counts in the cost of non-quality',
    non_quality.volume_unit AS non_quality.VOLUME_UNIT COMMENT = 'créditos, contactos, horas de técnico, faturas or reclamações',

    paper_customers.paper_segment AS paper_customers.SEGMENT COMMENT = 'Segment, e.g. Residencial - pacotes fixos',
    paper_customers.paper_segment_code AS paper_customers.SEGMENT_CODE COMMENT = 'RES_BUNDLE, RES_MOBILE, SOHO, SME or CORP',
    paper_customers.paper_is_business AS paper_customers.IS_BUSINESS COMMENT = 'A business customer: its bills carry no e-invoice discount',
    paper_customers.paper_region AS paper_customers.REGION COMMENT = 'Continente, Madeira or Açores',
    paper_customers.paper_district AS paper_customers.DISTRICT COMMENT = 'District of the customer''s address',
    paper_customers.paper_age_band AS paper_customers.AGE_BAND COMMENT = '18-24, 25-34, 35-44, 45-54, 55-64, 65-74 or 75+; NULL for an organisation',
    paper_customers.paper_readiness AS paper_customers.READINESS WITH SYNONYMS ('readiness', 'e-mail or app')
      COMMENT = 'E-mail e app, Só e-mail, Só app or Sem e-mail nem app',
    paper_customers.paper_can_switch AS paper_customers.CAN_SWITCH COMMENT = 'It can take electronic invoices now: it has an e-mail or the app',
    paper_customers.paper_postage_zone AS paper_customers.POSTAGE_ZONE COMMENT = 'Zona A (Lisbon and Porto, estimated from the postcode) or Zona B',
    paper_customers.paper_action AS paper_customers.ACTION WITH SYNONYMS ('what to do')
      COMMENT = 'Convidar (the postage alone pays), Depende do custo de impressão (pays only if printing costs more than the break-even) or Pedir e-mail ou app (cannot move yet)',
    paper_switch_test.switch_cohort AS paper_switch_test.COHORT COMMENT = 'Aprendizagem (October 2024 to October 2025) or Teste (October 2025 to October 2026)',
    paper_switch_test.switch_readiness AS paper_switch_test.READINESS COMMENT = 'E-mail e app, Só e-mail, Só app or Sem e-mail nem app',

    cost_to_serve.cts_year AS cost_to_serve.YEAR COMMENT = 'Calendar year: 2025 whole, 2026 to the last month every cost is known for (cts_months)',
    cost_to_serve.cts_months AS cost_to_serve.MONTHS COMMENT = 'Months in the year: 12, or fewer for the latest',
    cost_to_serve.cts_segment AS cost_to_serve.SEGMENT WITH SYNONYMS ('segment') COMMENT = 'Segment, e.g. Residencial - pacotes fixos, Pequenas e médias empresas',
    cost_to_serve.cts_segment_code AS cost_to_serve.SEGMENT_CODE COMMENT = 'RES_BUNDLE, RES_MOBILE, RES_PREPAID, SOHO, SME, CORP or PUB',
    cost_to_serve.cts_is_business AS cost_to_serve.IS_BUSINESS COMMENT = 'A business customer',
    cost_to_serve.cts_brand AS cost_to_serve.BRAND COMMENT = 'SnowTelco or Floco',
    cost_to_serve.cts_region AS cost_to_serve.REGION COMMENT = 'Continente, Madeira or Açores',
    cost_to_serve.cts_cost_above_revenue AS cost_to_serve.IS_COST_ABOVE_REVENUE COMMENT = 'Its cost to serve was more than its revenue',
    cost_pools.pool_year AS cost_pools.YEAR COMMENT = 'Calendar year',
    cost_pools.pool_order AS cost_pools.POOL_ORDER COMMENT = 'Order of the costs',
    cost_pools.pool_code AS cost_pools.POOL_CODE COMMENT = 'ATENDIMENTO, REPARACOES, ROAMING, INTERLIGACAO, ENERGIA, CORREIO, INCOBRAVEIS, TELEVENDAS, INSTALACOES, COMISSOES or CREDITOS',
    cost_pools.cost_pool AS cost_pools.POOL WITH SYNONYMS ('cost item') COMMENT = 'The cost in words, e.g. Atendimento, Roaming dos clientes',
    cost_pools.pool_kind AS cost_pools.POOL_KIND COMMENT = 'Custo de servir, Aquisição or Receita devolvida (already inside revenue)',
    cost_pools.pool_allocation AS cost_pools.ALLOCATION COMMENT = 'Medido, Repartido (shared by a driver), Estimado (a price list) or Não alocado',
    cost_pools.pool_driver AS cost_pools.DRIVER COMMENT = 'What the cost is shared out by',
    cost_pools.pool_source_table AS cost_pools.SOURCE_TABLE COMMENT = 'The table its total comes from',

    digital_shift_info.paper_assumption_order AS digital_shift_info.ASSUMPTION_ORDER COMMENT = 'Order to show the assumptions in',
    digital_shift_info.paper_assumption_code AS digital_shift_info.ASSUMPTION_CODE COMMENT = 'BILL_MONTHS, POSTAGE_ZONE_A, POSTAGE_ZONE_B, ZONE_A_POSTCODES, LETTER, DISCOUNT_CONTINENTE, DISCOUNT_MADEIRA, DISCOUNT_ACORES, DISCOUNT_BUSINESS, PRINT_COST or SWITCH_PACE',
    digital_shift_info.paper_assumption AS digital_shift_info.ASSUMPTION COMMENT = 'What is assumed, in Portuguese',
    digital_shift_info.paper_assumption_unit AS digital_shift_info.UNIT COMMENT = 'Unit of the value',
    digital_shift_info.paper_assumption_source AS digital_shift_info.SOURCE COMMENT = 'Where the value comes from, or why there is none',
    digital_shift_info.paper_assumption_is_estimate AS digital_shift_info.IS_ESTIMATE COMMENT = 'TRUE for a value from outside SID or an assumption SID cannot confirm, FALSE for one measured in SID'
  )
  METRICS (
    landing_months.month_actual AS SUM(landing_months.ACTUAL) COMMENT = 'The month''s actual; read one KPI at a time',
    landing_months.month_target AS SUM(landing_months.TARGET) COMMENT = 'The plan''s target for the month; read one KPI at a time',
    landing_months.month_forecast AS SUM(landing_months.FORECAST) COMMENT = 'The forecast for November or December; read one KPI at a time',

    landing.actual_to_october AS SUM(landing.ACTUAL_TO_OCT) COMMENT = 'Flow: January to October; stock: October; rate: the average month; read one KPI at a time',
    landing.forecast_november AS SUM(landing.FORECAST_NOV) COMMENT = 'November''s forecast',
    landing.forecast_december AS SUM(landing.FORECAST_DEC) COMMENT = 'December''s forecast',
    landing.year_landing AS SUM(landing.LANDING) WITH SYNONYMS ('landing', 'forecast for the year') COMMENT = 'Where the year lands, on the KPI''s basis; read one KPI at a time',
    landing.year_plan AS SUM(landing.PLAN) COMMENT = 'The plan for the year, on the same basis',
    landing.landing_gap AS SUM(landing.LANDING_VS_PLAN) COMMENT = 'Landing less plan',
    landing.landing_gap_pct AS SUM(landing.LANDING_VS_PLAN_PCT) COMMENT = 'Landing against plan as a share of the plan (a decimal; points for a rate); read one KPI at a time',
    landing.year_actual AS SUM(landing.ACTUAL_YEAR) COMMENT = 'For the test year 2025: the year''s actual',
    landing.landing_error_pct AS SUM(landing.LANDING_ERROR_PCT) COMMENT = 'For the test year 2025: how far the landing was from the actual (a decimal; points for a rate)',

    receivables.open_receivables_eur AS SUM(receivables.OPEN_EUR) COMMENT = 'Open at the month end, EUR; a balance, read one month end at a time',
    receivables.open_bills AS SUM(receivables.OPEN_BILLS) COMMENT = 'Bills open at the month end',
    receivables.written_off_later_eur AS SUM(receivables.WRITTEN_OFF_LATER_EUR) COMMENT = 'Of them, written off later, EUR',

    provision_rates.loss_rate AS SUM(provision_rates.TRAIN_WRITTEN_OFF_EUR) / NULLIF(SUM(provision_rates.TRAIN_OPEN_EUR), 0)
      COMMENT = 'Share of the open amount later written off on the 2025 month ends (a decimal)',
    provision_rates.test_loss_rate AS SUM(provision_rates.TEST_WRITTEN_OFF_EUR) / NULLIF(SUM(provision_rates.TEST_OPEN_EUR), 0)
      COMMENT = 'The same on the 2026 month ends whose outcome is known (a decimal)',

    provisions.provision_eur AS SUM(provisions.PROVISION_EUR) WITH SYNONYMS ('provision') COMMENT = 'The provision the matrix gives at the month end, EUR; a balance, read one month end at a time',
    provisions.provision_ageing_only_eur AS SUM(provisions.PROVISION_AGEING_EUR) COMMENT = 'The provision by age alone, EUR',
    provisions.provision_90_days_eur AS SUM(provisions.PROVISION_90_DAYS_EUR) COMMENT = 'The provision of everything over 90 days past due, EUR',
    provisions.provision_open_eur AS SUM(provisions.OPEN_EUR) COMMENT = 'Open receivables at the month end, EUR',
    provisions.provision_written_off_later_eur AS SUM(provisions.WRITTEN_OFF_LATER_EUR) COMMENT = 'Of them, written off later, EUR',
    provisions.provision_error_pct AS AVG(provisions.ERROR_PCT) COMMENT = 'The matrix''s provision against what was written off (a decimal); read one month end at a time',

    loyalty_months.points_members AS SUM(loyalty_months.MEMBERS) COMMENT = 'Members at the month end; a balance, read one month at a time',
    loyalty_months.points_earned AS SUM(loyalty_months.POINTS_EARNED) COMMENT = 'Points earned',
    loyalty_months.points_redeemed AS SUM(loyalty_months.POINTS_REDEEMED) COMMENT = 'Points redeemed',
    loyalty_months.points_cancelled AS SUM(loyalty_months.POINTS_CANCELLED) COMMENT = 'Points cancelled when members left',
    loyalty_months.points_balance AS SUM(loyalty_months.BALANCE_POINTS) COMMENT = 'Points held at the month end; a balance, read one month at a time',
    loyalty_months.points_face_eur AS SUM(loyalty_months.BALANCE_FACE_EUR) COMMENT = 'The balance at face value, EUR',
    loyalty_months.points_redeemed_eur AS SUM(loyalty_months.REDEEMED_EUR) COMMENT = 'The points redeemed, EUR',
    loyalty_months.points_cancelled_eur AS SUM(loyalty_months.CANCELLED_EUR) COMMENT = 'The points cancelled, EUR',

    loyalty_members.member_count AS COUNT(loyalty_members.CUSTOMER_ID) COMMENT = 'Members at the end of the data',
    loyalty_members.member_points_held AS SUM(loyalty_members.BALANCE_POINTS) COMMENT = 'Points they hold',
    loyalty_members.points_to_redeem AS SUM(loyalty_members.TO_REDEEM_POINTS) COMMENT = 'Points of the balance expected to be redeemed',
    loyalty_members.points_lost AS SUM(loyalty_members.BREAKAGE_POINTS) COMMENT = 'Points of the balance not expected to be redeemed',
    loyalty_members.breakage_rate AS SUM(loyalty_members.BREAKAGE_POINTS) / NULLIF(SUM(loyalty_members.BALANCE_POINTS), 0) WITH SYNONYMS ('breakage')
      COMMENT = 'Share of the balance not expected to be redeemed (a decimal)',
    loyalty_members.points_liability_eur AS SUM(loyalty_members.LIABILITY_EUR) WITH SYNONYMS ('loyalty liability')
      COMMENT = 'The points expected to be redeemed at their value: the liability to carry, EUR',
    loyalty_members.member_face_value_eur AS SUM(loyalty_members.FACE_VALUE_EUR) COMMENT = 'The whole balance at face value, EUR',

    non_quality.non_quality_eur AS SUM(IFF(non_quality.IS_LOSS, non_quality.AMOUNT_EUR, 0)) WITH SYNONYMS ('cost of non-quality')
      COMMENT = 'What service failing the customer cost, EUR before VAT: revenue given back, costs and the refunds owed',
    non_quality.item_amount_eur AS SUM(non_quality.AMOUNT_EUR) COMMENT = 'Each item''s amount, EUR, whether or not it counts in the cost',
    non_quality.item_volume AS SUM(non_quality.VOLUME) COMMENT = 'What is behind each item, in its unit; read one item at a time',

    paper_customers.paper_customer_count AS COUNT(paper_customers.CUSTOMER_ID) WITH SYNONYMS ('customers on paper')
      COMMENT = 'Customers on paper bills at the end of the data',
    paper_customers.paper_customers_ready AS COUNT_IF(paper_customers.CAN_SWITCH) COMMENT = 'Of them, able to take electronic invoices now',
    paper_customers.paper_bills_sent AS SUM(paper_customers.PAPER_BILLS_12M) COMMENT = 'Paper bills they were sent in the 12 complete months to the end of the data',
    paper_customers.paper_postage_eur AS SUM(paper_customers.POSTAGE_12M_EUR) WITH SYNONYMS ('postage')
      COMMENT = 'Postage of those bills a year at CTT''s 2026 bulk prices, EUR',
    paper_customers.paper_discount_eur AS SUM(paper_customers.DISCOUNT_12M_EUR) COMMENT = 'The e-invoice discount moving them would give on as many bills, EUR before VAT',
    paper_customers.paper_net_saving_eur AS SUM(paper_customers.NET_SAVING_12M_EUR) WITH SYNONYMS ('saving from electronic invoices')
      COMMENT = 'Postage saved less discount given, a year, before printing, EUR: negative when the discount costs more',
    paper_customers.paper_break_even_print_eur AS SUM(paper_customers.BREAK_EVEN_PRINT_EUR * paper_customers.PAPER_BILLS_12M) / NULLIF(SUM(paper_customers.PAPER_BILLS_12M), 0)
      COMMENT = 'Printing and envelope cost per bill above which moving them saves money, EUR (weighted by their bills)',
    paper_customers.paper_expected_switches AS SUM(paper_customers.SWITCH_RATE_12M) COMMENT = 'How many would move within a year at the pace of the latest year',
    paper_switch_test.switch_on_paper AS SUM(paper_switch_test.ON_PAPER) COMMENT = 'Customers on paper on the cohort''s snapshot',
    paper_switch_test.switch_still_active AS SUM(paper_switch_test.STILL_ACTIVE) COMMENT = 'Of them, still customers a year on',
    paper_switch_test.switch_moved AS SUM(paper_switch_test.SWITCHED) COMMENT = 'Of those, on electronic invoices a year on',
    paper_switch_test.switch_share AS SUM(paper_switch_test.SWITCHED) / NULLIF(SUM(paper_switch_test.STILL_ACTIVE), 0) COMMENT = 'Share that moved within the year (a decimal)',
    paper_switch_test.switch_predicted AS SUM(paper_switch_test.PREDICTED_SWITCHES) COMMENT = 'For the test year: the moves the rates learned the year before predicted',

    cost_to_serve.cts_customers AS COUNT(cost_to_serve.CUSTOMER_ID) COMMENT = 'Customers with revenue or a cost in the year',
    cost_to_serve.cts_customer_months AS SUM(cost_to_serve.MONTHS_ACTIVE) COMMENT = 'Months they were customers',
    cost_to_serve.cts_revenue_eur AS SUM(cost_to_serve.REVENUE_EUR) COMMENT = 'Billed and topped up, before VAT, EUR (credits already netted)',
    cost_to_serve.cts_cost_eur AS SUM(cost_to_serve.COST_TO_SERVE_EUR) WITH SYNONYMS ('cost to serve', 'custo de servir')
      COMMENT = 'Care, repairs, roaming, interconnect, network energy, postage and bad debt, EUR',
    cost_to_serve.cts_care_eur AS SUM(cost_to_serve.CARE_EUR) COMMENT = 'Care contacts at the month''s cost per contact, EUR',
    cost_to_serve.cts_repair_eur AS SUM(cost_to_serve.REPAIR_EUR) COMMENT = 'Repair and equipment visits at the contractors'' prices, EUR',
    cost_to_serve.cts_roaming_eur AS SUM(cost_to_serve.ROAMING_EUR) COMMENT = 'What the partner networks billed for the customers'' roaming, EUR',
    cost_to_serve.cts_interconnect_eur AS SUM(cost_to_serve.INTERCONNECT_EUR) COMMENT = 'Termination of their calls on MEO''s networks, EUR',
    cost_to_serve.cts_energy_eur AS SUM(cost_to_serve.ENERGY_EUR) COMMENT = 'Network energy of their mobile data, EUR',
    cost_to_serve.cts_postage_eur AS SUM(cost_to_serve.POSTAGE_EUR) COMMENT = 'Postage of their paper bills at CTT''s 2026 prices (an estimate), EUR',
    cost_to_serve.cts_bad_debt_eur AS SUM(cost_to_serve.BAD_DEBT_EUR) COMMENT = 'Their bills written off, without VAT, EUR',
    cost_to_serve.cts_margin_eur AS SUM(cost_to_serve.MARGIN_EUR) COMMENT = 'Revenue less the cost to serve, EUR (before acquisition and the network''s fixed costs)',
    cost_to_serve.cts_acquisition_eur AS SUM(cost_to_serve.ACQUISITION_EUR) COMMENT = 'Installations and dealers'' commissions, EUR',
    cost_to_serve.cts_credits_eur AS SUM(cost_to_serve.CREDITS_EUR) COMMENT = 'Outage and SLA credits: revenue given back, already inside the revenue, EUR; never subtract it again',
    cost_to_serve.cts_cost_share AS SUM(cost_to_serve.COST_TO_SERVE_EUR) / NULLIF(SUM(cost_to_serve.REVENUE_EUR), 0) COMMENT = 'Cost to serve over revenue (a decimal)',
    cost_to_serve.cts_cost_per_customer_month AS SUM(cost_to_serve.COST_TO_SERVE_EUR) / NULLIF(SUM(cost_to_serve.MONTHS_ACTIVE), 0)
      COMMENT = 'Cost to serve a customer-month, EUR: compares years of different lengths',
    cost_to_serve.cts_loss_making_customers AS COUNT_IF(cost_to_serve.IS_COST_ABOVE_REVENUE) COMMENT = 'Customers whose cost to serve was more than their revenue',
    cost_to_serve.cts_care_contacts AS SUM(cost_to_serve.CARE_CONTACTS) COMMENT = 'Contacts an agent handled',
    cost_to_serve.cts_repair_visits AS SUM(cost_to_serve.REPAIR_VISITS) COMMENT = 'Paid repair and equipment visits',
    cost_pools.pool_source_eur AS SUM(cost_pools.SOURCE_EUR) COMMENT = 'The cost as its source holds it, EUR before VAT',
    cost_pools.pool_allocated_eur AS SUM(cost_pools.ALLOCATED_EUR) COMMENT = 'Of it, shared out to the customers, EUR',
    cost_pools.pool_unallocated_eur AS SUM(cost_pools.UNALLOCATED_EUR) COMMENT = 'Of it, not shared out (visitors'' energy, telesales), EUR',
    cost_pools.pool_volume AS SUM(cost_pools.VOLUME) COMMENT = 'What it was shared out on, in its unit; read one cost at a time',

    digital_shift_info.paper_assumption_value AS SUM(digital_shift_info.VALUE) COMMENT = 'The assumption''s value, in its unit; NULL for a rule with no number, and for printing, which has no verified source. Read one assumption at a time'
  )
  COMMENT = 'The finance office''s figures: the year-end landing, the bad-debt provision, the loyalty points liability, the cost of non-quality, what moving the customers on paper bills to electronic invoices saves, and the cost to serve each customer.'
  AI_SQL_GENERATION 'landing is by plan year (landing_year): 2026 is the landing, 2025 the test whose November and December are known; read its metrics one KPI at a time (filter landing.kpi_code or group by landing.kpi). landing_months runs to December, past the months of the data: use landing_months.landing_month, not months, for December of the last year. receivables, provisions and loyalty balances are balances at a month end: read one month end at a time, never summed over months. loyalty_members is the end of the data. In non_quality, Receita devolvida is already inside retail revenue, so never subtract it from revenue again; non_quality_eur adds only the items that count. paper_customers is the customers on paper bills at the end of the data: never filter it by month. paper_net_saving_eur is before printing, which SID does not cost: paper_break_even_print_eur is what printing and the envelope must cost a bill for moving the customers to pay; business bills carry no e-invoice discount, so their postage is saved whole. The postage is CTT''s 2026 bulk price, with the postcodes of its Zona A an estimate. digital_shift_info lists the assumptions one a row (paper_assumption_value, one assumption at a time). paper_switch_test is by cohort: Teste is the year the rates learned on Aprendizagem were tested on. cost_to_serve and cost_pools are by calendar year (cts_year, pool_year), never by month: 2025 is whole and 2026 runs to the last month every cost is known for (cts_months), so compare years per customer-month (cts_cost_per_customer_month). The revenue already has the outage and SLA credits netted: cts_credits_eur is shown, never subtracted again. The cost to serve leaves out acquisition (cts_acquisition_eur: installations and commissions) and the network''s fixed costs; energy and interconnect are shared out by usage (pool_allocation ''Repartido''), postage is CTT''s price list (''Estimado''). Text values are in Portuguese, e.g. kpi_code ''RECEITA'', member_class ''Não resgata'', item_kind ''Custo''. Return shares and rates as decimals.'
  AI_QUESTION_CATEGORIZATION 'This view covers the year-end landing against the annual plan, the bad-debt provision on the open receivables, the Snow Pontos liability and breakage, and the cost of non-quality. It also covers the customers still on paper bills: what moving them to electronic invoices saves in postage against the e-invoice discount, who can move now (an e-mail or the app), and how fast they move. It also covers the cost to serve: what serving each customer costs in care, repairs, roaming, interconnect, network energy, postage and bad debt, against its revenue, by segment and year. Revenue, bills and collections are in SV_REVENUE; the loyalty programme''s tiers and movements in SV_SALES; complaints in SV_CARE and SV_SERVICE_QUALITY.'
  AI_VERIFIED_QUERIES (
    vq_year_end_landing AS (
      QUESTION 'Where will 2026 land against the plan, KPI by KPI?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_FINANCE METRICS landing.actual_to_october, landing.year_landing, landing.year_plan, landing.landing_gap_pct DIMENSIONS landing.kpi_order, landing.kpi, landing.landing_method, landing.is_on_plan WHERE landing.landing_year = 2026) ORDER BY kpi_order'
    ),
    vq_landing_test AS (
      QUESTION 'How close would the same landing method have been for 2025?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_FINANCE METRICS landing.year_landing, landing.year_actual, landing.landing_error_pct DIMENSIONS landing.kpi_order, landing.kpi WHERE landing.landing_year = 2025) ORDER BY kpi_order'
    ),
    vq_bad_debt_provision AS (
      QUESTION 'What bad-debt provision do the open receivables need at each month end, and how did it compare with what was written off?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_FINANCE METRICS provisions.provision_open_eur, provisions.provision_eur, provisions.provision_written_off_later_eur, provisions.provision_error_pct DIMENSIONS provisions.provision_month_end, provisions.provision_period) ORDER BY provision_month_end'
    ),
    vq_provision_matrix AS (
      QUESTION 'What share of open bills is later written off, by age and credit rating?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_FINANCE METRICS provision_rates.loss_rate, provision_rates.test_loss_rate DIMENSIONS provision_rates.rate_age_order, provision_rates.rate_age_bucket, provision_rates.rate_credit_rating) ORDER BY rate_age_order, rate_credit_rating'
    ),
    vq_loyalty_liability AS (
      QUESTION 'How much of the Snow Pontos balance will be redeemed, and what liability should we carry?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_FINANCE METRICS loyalty_members.member_count, loyalty_members.member_points_held, loyalty_members.points_to_redeem, loyalty_members.breakage_rate, loyalty_members.points_liability_eur, loyalty_members.member_face_value_eur DIMENSIONS loyalty_members.member_class) ORDER BY member_points_held DESC'
    ),
    vq_loyalty_points_by_month AS (
      QUESTION 'How have Snow Pontos earned, redeemed and cancelled moved month by month?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_FINANCE METRICS loyalty_months.points_earned, loyalty_months.points_redeemed, loyalty_months.points_cancelled, loyalty_months.points_balance DIMENSIONS months.month_label WHERE months.year = 2026) ORDER BY month_label'
    ),
    vq_cost_of_non_quality AS (
      QUESTION 'What did poor service cost us in 2026, item by item?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_FINANCE METRICS non_quality.item_amount_eur, non_quality.item_volume DIMENSIONS non_quality.item_order, non_quality.item, non_quality.item_kind, non_quality.is_loss, non_quality.volume_unit WHERE months.year = 2026 AND months.is_complete_month = TRUE) ORDER BY item_order'
    ),
    vq_non_quality_by_month AS (
      QUESTION 'How has the cost of non-quality moved month by month?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_FINANCE METRICS non_quality.non_quality_eur DIMENSIONS months.month_label, non_quality.item_kind WHERE months.is_complete_month = TRUE AND non_quality.is_loss = TRUE) ORDER BY month_label, item_kind'
    ),

    vq_paper_bills_saving AS (
      QUESTION 'What would moving our customers on paper bills to electronic invoices save a year, and whom should we ask first?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_FINANCE METRICS paper_customers.paper_customer_count, paper_customers.paper_bills_sent, paper_customers.paper_postage_eur, paper_customers.paper_discount_eur, paper_customers.paper_net_saving_eur, paper_customers.paper_break_even_print_eur, paper_customers.paper_expected_switches DIMENSIONS paper_customers.paper_action, paper_customers.paper_is_business) ORDER BY paper_action, paper_is_business'
    ),
    vq_paper_switch_test AS (
      QUESTION 'How fast do customers on paper move to electronic invoices, and did last year''s rates predict this year''s moves?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_FINANCE METRICS paper_switch_test.switch_still_active, paper_switch_test.switch_moved, paper_switch_test.switch_share, paper_switch_test.switch_predicted DIMENSIONS paper_switch_test.switch_cohort, paper_switch_test.switch_readiness) ORDER BY switch_readiness, switch_cohort'
    ),

    vq_cost_to_serve_by_segment AS (
      QUESTION 'What did it cost to serve each segment in 2025, against what it paid us?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_FINANCE METRICS cost_to_serve.cts_customers, cost_to_serve.cts_revenue_eur, cost_to_serve.cts_cost_eur, cost_to_serve.cts_cost_share, cost_to_serve.cts_cost_per_customer_month, cost_to_serve.cts_margin_eur, cost_to_serve.cts_loss_making_customers DIMENSIONS cost_to_serve.cts_segment WHERE cost_to_serve.cts_year = 2025) ORDER BY cts_cost_eur DESC'
    ),
    vq_cost_to_serve_items AS (
      QUESTION 'What made up the cost to serve in 2025, cost by cost, and how much of it was shared out to the customers?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_FINANCE METRICS cost_pools.pool_source_eur, cost_pools.pool_allocated_eur, cost_pools.pool_unallocated_eur DIMENSIONS cost_pools.pool_order, cost_pools.cost_pool, cost_pools.pool_kind, cost_pools.pool_allocation, cost_pools.pool_driver WHERE cost_pools.pool_year = 2025) ORDER BY pool_order'
    )
  )
  WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE')
  COPY GRANTS;
