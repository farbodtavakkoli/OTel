-- =============================================================================
-- SV_PRICING: what we charge and what it earns against what it costs, for Cortex Analyst and BI: the UK in
-- roam-like-at-home, what its data costs us against the surcharges and what EE pays us, and the options of
-- a UK cap or a pass for the customers there most months; the minimum term (how it holds customers, who
-- renews and how); the right plan for repeat data-pack buyers; the yearly price rise and the customers it
-- drives away; and whether the retention offer at the end of the term pays. Built by
-- 2xa_roaming_portfolio.sql, 2xb_minimum_term.sql, 2xc_right_plan.sql, 2xd_price_rise.sql and
-- 2xe_retention_return.sql. Prices,
-- offerings, discounts and our customers' roaming bills are in SV_REVENUE and SV_SALES; the roaming
-- partners in SV_PARTNER_PLAN.
-- CREATE OR REPLACE ... COPY GRANTS keeps the grants across runs.
-- =============================================================================
CREATE OR REPLACE SEMANTIC VIEW SID_ANALYTICS.SEMANTIC.SV_PRICING
  TABLES (
    months AS SID_ANALYTICS.SEMANTIC.DIM_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('calendar', 'meses')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Calendar months of the data.',
    uk_months AS SID_ANALYTICS.SEMANTIC.FCT_UK_ROAMING_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('UK roaming', 'roaming no Reino Unido')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'ProductOffering')
      COMMENT = 'By month: our lines in the UK, the data EE carried for them and its cost, the fair-use surcharges, and what EE paid us for its customers here.',
    uk_lines AS SID_ANALYTICS.SEMANTIC.FCT_UK_ROAMING_LINE PRIMARY KEY (ACCESS_ID, YEAR)
      WITH SYNONYMS ('UK roamers', 'lines in the UK')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'ProductOffering')
      COMMENT = 'Each line and year: its months in the UK, its share of the data EE carried (a floor for frequent roamers), the cost and the surcharges.',
    uk_options AS SID_ANALYTICS.SEMANTIC.FCT_UK_ROAMING_OPTION PRIMARY KEY (YEAR, OPTION_CODE)
      WITH SYNONYMS ('UK roaming options', 'UK pass', 'UK cap')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'ProductOffering')
      COMMENT = 'By year: keeping the UK as in the EU, a UK cap of 5 or 10 GB a month, or a pass for the lines there six months or more, and what each saves or earns.',

    term_ends AS SID_ANALYTICS.SEMANTIC.FCT_TERM_END PRIMARY KEY (CUSTOMER_ID, TERM_END_DATE)
      WITH SYNONYMS ('term ends', 'renewals due', 'fins de fidelização', 'refidelizações')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Agreement')
      COMMENT = 'Each renewal falling due on a customer''s main contract (a commitment end, or two years out of term after one not renewed): renewed or not, how and with what loyalty discount, the retention offer before it, and whether the customer left within a year.',
    term_months AS SID_ANALYTICS.SEMANTIC.FCT_MINIMUM_TERM_MONTH PRIMARY KEY (MONTH_START, SEGMENT_CODE, TERM_STATE)
      WITH SYNONYMS ('minimum term', 'lock-in', 'fidelização', 'churn by term')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Agreement')
      COMMENT = 'By month, segment and term state (in term, the month a term ends, after a term ended without a renewal, without a term): the customers at the start of the month, the voluntary leavers, the terminations for non-payment and the early-termination charges.',
    term_curve AS SID_ANALYTICS.SEMANTIC.FCT_TERM_END_CURVE PRIMARY KEY (SEGMENT_CODE, IS_RENEWED, MONTHS_AFTER)
      WITH SYNONYMS ('churn after the term ends', 'term-end curve')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Agreement')
      COMMENT = 'The 12 months after a commitment ends, renewed or not: the customers still with us at the start of each month and the voluntary leavers.',

    pack_line_months AS SID_ANALYTICS.SEMANTIC.FCT_PACK_LINE_MONTH PRIMARY KEY (ACCESS_ID, MONTH_START)
      WITH SYNONYMS ('data packs', 'extra data', 'pacotes de dados')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'ProductOffering')
      COMMENT = 'Each mobile line and month with extra data packs of 5 GB: how many, what they cost, and how SID shows the line bought them (rated on the line, shown by its data, or the account''s packs left over).',
    pack_lines AS SID_ANALYTICS.SEMANTIC.FCT_PACK_LINE PRIMARY KEY (ACCESS_ID)
      WITH SYNONYMS ('repeat pack buyers', 'pack buyers')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'ProductOffering')
      COMMENT = 'Each mobile line with data packs in the last 12 complete months: its plan at the end, its pack months and spend, the next plan up and what it would cost or save the line over a year.',
    right_plan AS SID_ANALYTICS.SEMANTIC.FCT_RIGHT_PLAN PRIMARY KEY (FROM_OFFERING_CODE, CHANNEL)
      WITH SYNONYMS ('right plan', 'right-size offer', 'plano certo')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'ProductOffering')
      COMMENT = 'By step to the next plan up and channel: the repeat pack buyers a campaign can reach, the revenue change over a year if all moved, at the share that said yes on the channel and with those who save first, and the extra churn that would cancel it.',
    right_plan_info AS SID_ANALYTICS.SEMANTIC.RIGHT_PLAN_INFO PRIMARY KEY (ASSUMPTION_CODE)
      WITH SYNONYMS ('right plan assumptions')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'ProductOffering')
      COMMENT = 'The right plan''s assumptions, one a row, with their values, units and sources: the year read, the pack, how SID shows which line bought it, the take-up by channel and the published experiment.',

    price_rises AS SID_ANALYTICS.SEMANTIC.FCT_PRICE_RISE PRIMARY KEY (RISE_YEAR)
      WITH SYNONYMS ('price rise', 'price increase', 'atualização de preços', 'aumento de preços')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'ProductOffering')
      COMMENT = 'Each yearly price rise: the letters, the list rise, the leavers it drove away (read from churn, with a 95% range) against those who gave it as their reason, the rise kept, the loyalty discounts it raised, the revenue lost and what is left.',
    price_rise_months AS SID_ANALYTICS.SEMANTIC.FCT_PRICE_RISE_MONTH PRIMARY KEY (RISE_YEAR, PRICE_GROUP, MONTH_START)
      WITH SYNONYMS ('churn around the price rise')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'ProductOffering')
      COMMENT = 'Each rise, group (with the letter or not) and month from the month before the rise: customers, voluntary leavers, those who gave the rise as their reason, and care contacts.',
    price_rise_offerings AS SID_ANALYTICS.SEMANTIC.FCT_PRICE_RISE_OFFERING PRIMARY KEY (RISE_YEAR, OFFERING_ID)
      WITH SYNONYMS ('price rise by plan')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'ProductOffering')
      COMMENT = 'Each rise and offering held on the day the letters went: the list price before and after, the rise and the subscriptions it reached.',
    price_rise_customers AS SID_ANALYTICS.SEMANTIC.FCT_PRICE_RISE_CUSTOMER PRIMARY KEY (RISE_YEAR, CUSTOMER_ID)
      WITH SYNONYMS ('price letter recipients')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'ProductOffering')
      COMMENT = 'Each rise and customer with us on the day the letters went: the letter or why none, the rise a month, whether they left in the two months the letter bites, the rise kept and the disputes.',

    retention_trial AS SID_ANALYTICS.SEMANTIC.FCT_RETENTION_TRIAL PRIMARY KEY (CUSTOMER_ID, TERM_END_DATE)
      WITH SYNONYMS ('retention offer trial', 'retention holdout', 'ofertas de retenção')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Agreement')
      COMMENT = 'Each term end of the retention trial: offered or held out, accepted, renewed, whether the customer left within a year, and that year''s revenue and loyalty discounts.',
    retention_return_months AS SID_ANALYTICS.SEMANTIC.FCT_RETENTION_RETURN_MONTH PRIMARY KEY (COHORT, MONTHS_AFTER)
      WITH SYNONYMS ('retention payback')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Agreement')
      COMMENT = 'Month by month from the term-end month: revenue per term end with and without the offer, the loyalty discounts, and the gap added up, for the whole trial over its first year and for its earliest term ends to the end of the data.',
    retention_return AS SID_ANALYTICS.SEMANTIC.FCT_RETENTION_RETURN PRIMARY KEY (SEGMENT_CODE)
      WITH SYNONYMS ('retention offer return', 'does the retention offer pay')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Agreement')
      COMMENT = 'By segment and in total (one TOTAL row): the leaving the retention offer prevents, its first-year cost or gain, and the month it pays back.'
  )
  RELATIONSHIPS (
    uk_months_to_months AS uk_months (MONTH_START) REFERENCES months,

    term_ends_to_months AS term_ends (TERM_END_MONTH) REFERENCES months,
    term_months_to_months AS term_months (MONTH_START) REFERENCES months,

    pack_line_months_to_months AS pack_line_months (MONTH_START) REFERENCES months,

    price_rise_months_to_months AS price_rise_months (MONTH_START) REFERENCES months,

    retention_trial_to_months AS retention_trial (TERM_END_MONTH) REFERENCES months
  )
  DIMENSIONS (
    months.month AS months.MONTH_START WITH SYNONYMS ('month start', 'mês') COMMENT = 'First day of the month',
    months.month_label AS months.MONTH_LABEL COMMENT = 'Month as YYYY-MM',
    months.year AS months.YEAR WITH SYNONYMS ('ano'),
    months.is_complete_month AS months.IS_COMPLETE COMMENT = 'FALSE for the current, partial month',

    uk_lines.uk_year AS uk_lines.YEAR COMMENT = 'Year',
    uk_lines.uk_months_in AS uk_lines.UK_MONTHS COMMENT = 'Months the line roamed in the UK in the year',
    uk_lines.uk_is_frequent AS uk_lines.IS_FREQUENT COMMENT = 'In the UK six months or more of the year',

    uk_options.option_year AS uk_options.YEAR COMMENT = 'Year',
    uk_options.uk_option AS uk_options.OPTION_NAME WITH SYNONYMS ('option') COMMENT = 'Manter como na UE, Limite de 5 GB por mês, Limite de 10 GB por mês, or Passe para quem está 6 meses ou mais',
    uk_options.uk_option_code AS uk_options.OPTION_CODE COMMENT = 'MANTER, LIMITE_5GB, LIMITE_10GB or PASSE',
    uk_options.uk_option_order AS uk_options.OPTION_ORDER COMMENT = '1 to 4',

    term_ends.term_end_date AS term_ends.TERM_END_DATE COMMENT = 'Day the renewal falls due: a renewal starts that day',
    term_ends.term_end_kind AS term_ends.TERM_END_KIND COMMENT = 'Fim da fidelização (a commitment ends) or Dois anos sem fidelização (two years after a term end not renewed)',
    term_ends.term_end_segment AS term_ends.SEGMENT COMMENT = 'Segment, e.g. Residencial - pacotes fixos',
    term_ends.term_end_segment_code AS term_ends.SEGMENT_CODE COMMENT = 'RES_BUNDLE, SOHO, SME, CORP or PUB',
    term_ends.ending_contract_kind AS term_ends.ENDING_CONTRACT_KIND COMMENT = 'The contract whose commitment ends: Contrato de adesão, Refidelização, Renovação do contrato or Renovação do período de fidelização',
    term_ends.renewal_kind AS term_ends.RENEWAL_KIND WITH SYNONYMS ('how renewed')
      COMMENT = 'Refidelização (accepted from a retention offer) or Renovação do contrato (a large company''s or public body''s renewal by contract); NULL when not renewed',
    term_ends.is_renewed AS term_ends.IS_RENEWED WITH SYNONYMS ('renewed', 'refidelizado') COMMENT = 'A renewal signed on the day',
    term_ends.is_customer_at_term_end AS term_ends.IS_CUSTOMER_AT_TERM_END COMMENT = 'Still a customer after the day: the renewals a renewal share is taken over',
    term_ends.has_retention_offer AS term_ends.HAS_RETENTION_OFFER COMMENT = 'The retention team made an offer 30 to 90 days before',
    term_ends.is_offer_accepted AS term_ends.IS_OFFER_ACCEPTED COMMENT = 'The offer was accepted',
    term_ends.term_end_months_observed AS term_ends.MONTHS_OBSERVED COMMENT = 'Complete months of the data from the term-end month on, up to 12',

    term_months.term_state AS term_months.TERM_STATE WITH SYNONYMS ('term state', 'estado da fidelização')
      COMMENT = 'Em fidelização, Mês do fim da fidelização, Após a fidelização (a term ended without a renewal) or Sem fidelização',
    term_months.term_state_order AS term_months.TERM_STATE_ORDER COMMENT = '1 to 4',
    term_months.term_month_segment AS term_months.SEGMENT COMMENT = 'Segment, e.g. Residencial - pacotes fixos',
    term_months.term_month_segment_code AS term_months.SEGMENT_CODE COMMENT = 'RES_BUNDLE, SOHO, SME, CORP or PUB',

    term_curve.curve_segment AS term_curve.SEGMENT COMMENT = 'Segment, e.g. Residencial - pacotes fixos',
    term_curve.curve_segment_code AS term_curve.SEGMENT_CODE COMMENT = 'RES_BUNDLE, SOHO, SME, CORP or PUB',
    term_curve.curve_is_renewed AS term_curve.IS_RENEWED COMMENT = 'The term was renewed on the day it ended',
    term_curve.curve_months_after AS term_curve.MONTHS_AFTER COMMENT = 'Months after the term-end month, 1 to 12',

    pack_line_months.pack_source AS pack_line_months.PACK_SOURCE
      COMMENT = 'Tarifado (SID rates the pack on the line, from September 2026), Consumo (the line''s data shows it) or Atribuído (the account''s packs left over)',
    pack_line_months.pack_plan_code AS pack_line_months.OFFERING_CODE COMMENT = 'The line''s plan that month, e.g. SC_MOV10',
    pack_line_months.pack_is_additional_card AS pack_line_months.IS_ADDITIONAL_CARD COMMENT = 'An additional card of a bundle',

    pack_lines.pack_line_plan AS pack_lines.OFFERING COMMENT = 'The line''s plan at the end of the year, e.g. Snow Móvel 10 GB',
    pack_lines.pack_line_plan_code AS pack_lines.OFFERING_CODE COMMENT = 'Its code, e.g. SC_MOV10',
    pack_lines.pack_months_in_year AS pack_lines.PACK_MONTHS COMMENT = 'Months of the year with packs, 1 to 12',
    pack_lines.is_repeat_buyer AS pack_lines.IS_REPEAT_BUYER WITH SYNONYMS ('repeat buyer') COMMENT = 'Packs in three months of the year or more',
    pack_lines.pack_line_is_additional_card AS pack_lines.IS_ADDITIONAL_CARD COMMENT = 'An additional card of a bundle: no step of its own',
    pack_lines.pack_line_is_account_managed AS pack_lines.IS_ACCOUNT_MANAGED COMMENT = 'A large company or the public sector, offered plans by account managers',
    pack_lines.pack_line_is_active AS pack_lines.IS_ACTIVE_AT_END COMMENT = 'With us at the end of the year',
    pack_lines.step_plan AS pack_lines.STEP_OFFERING COMMENT = 'The next plan up, e.g. Snow Móvel 30 GB; NULL when the plan has none',
    pack_lines.step_plan_code AS pack_lines.STEP_OFFERING_CODE COMMENT = 'Its code',
    pack_lines.would_save AS pack_lines.WOULD_SAVE COMMENT = 'The next plan would have cost the line less over the year',

    right_plan.rp_from_plan AS right_plan.FROM_OFFERING COMMENT = 'The plan the lines are on, e.g. Snow Móvel 10 GB',
    right_plan.rp_from_plan_code AS right_plan.FROM_OFFERING_CODE COMMENT = 'Its code',
    right_plan.rp_to_plan AS right_plan.TO_OFFERING COMMENT = 'The next plan up',
    right_plan.rp_to_plan_code AS right_plan.TO_OFFERING_CODE COMMENT = 'Its code',
    right_plan.rp_channel AS right_plan.CHANNEL WITH SYNONYMS ('channel', 'canal') COMMENT = 'E-mail, SMS or Telemarketing',
    right_plan.rp_channel_order AS right_plan.CHANNEL_ORDER COMMENT = '1 to 3',

    right_plan_info.rp_assumption_order AS right_plan_info.ASSUMPTION_ORDER COMMENT = 'Order to show the assumptions in',
    right_plan_info.rp_assumption_code AS right_plan_info.ASSUMPTION_CODE COMMENT = 'YEAR_READ, REPEAT_MIN_MONTHS, PACK_GB, PACK_PRICE, RATED_FROM, SLOW_MARGIN_MB, MAX_PACKS_MONTH, UPSELL_CONTACTS, TAKE_UP_EMAIL, TAKE_UP_SMS, TAKE_UP_TELEMARKETING, STUDY_CONTROL_CHURN, STUDY_TREATED_CHURN or STUDY_EXTRA_CHURN',
    right_plan_info.rp_assumption AS right_plan_info.ASSUMPTION COMMENT = 'What is assumed, in Portuguese',
    right_plan_info.rp_assumption_unit AS right_plan_info.UNIT COMMENT = 'Unit of the value',
    right_plan_info.rp_assumption_source AS right_plan_info.SOURCE COMMENT = 'Where the value comes from (SID, or the published study), or the choice it is',
    right_plan_info.rp_assumption_is_estimate AS right_plan_info.IS_ESTIMATE COMMENT = 'TRUE for a choice of this analysis or a value from outside SID, FALSE for one measured in SID',

    price_rises.pr_year AS price_rises.RISE_YEAR WITH SYNONYMS ('rise year') COMMENT = 'Year the rise takes effect',
    price_rises.pr_sent_date AS price_rises.SENT_DATE COMMENT = 'Day the letters went',
    price_rises.pr_effective_date AS price_rises.EFFECTIVE_DATE COMMENT = 'Day the new prices apply',
    price_rises.pr_horizon_months AS price_rises.HORIZON_MONTHS COMMENT = 'Complete months of the data from the rise on, up to 12: what the revenue figures cover',

    price_rise_months.prm_year AS price_rise_months.RISE_YEAR COMMENT = 'Year the rise takes effect',
    price_rise_months.prm_group AS price_rise_months.PRICE_GROUP WITH SYNONYMS ('price group')
      COMMENT = 'Com carta (got the letter), Pré-pago, Floco or Outros sem carta',
    price_rise_months.prm_group_order AS price_rise_months.PRICE_GROUP_ORDER COMMENT = '1 to 4',
    price_rise_months.prm_months_from_rise AS price_rise_months.MONTHS_FROM_RISE COMMENT = 'Months from the month of the rise: -1 the month before, 0 its month',
    price_rise_months.prm_month_role AS price_rise_months.MONTH_ROLE
      COMMENT = 'Antes (the month before), Carta (the month of the rise and the next, when the letter bites), Depois (the month after those) or Mais tarde',

    price_rise_offerings.pro_year AS price_rise_offerings.RISE_YEAR COMMENT = 'Year the rise takes effect',
    price_rise_offerings.pro_offering AS price_rise_offerings.OFFERING COMMENT = 'Offering, e.g. Snow 4 500',
    price_rise_offerings.pro_offering_code AS price_rise_offerings.OFFERING_CODE COMMENT = 'Its code',
    price_rise_offerings.pro_brand AS price_rise_offerings.BRAND COMMENT = 'SnowTelco or Floco',

    price_rise_customers.prc_year AS price_rise_customers.RISE_YEAR COMMENT = 'Year the rise takes effect',
    price_rise_customers.prc_group AS price_rise_customers.PRICE_GROUP COMMENT = 'Com carta, Pré-pago, Floco or Outros sem carta',
    price_rise_customers.prc_segment_code AS price_rise_customers.SEGMENT_CODE COMMENT = 'Segment code, e.g. RES_BUNDLE, SME',
    price_rise_customers.prc_left_in_letter_months AS price_rise_customers.LEFT_IN_LETTER_MONTHS
      COMMENT = 'Left for a reason other than non-payment in the month the rise took effect or the next',
    price_rise_customers.prc_churn_reason AS price_rise_customers.CHURN_REASON COMMENT = 'Why they left, e.g. Aumento de preço',

    retention_trial.rt_arm AS retention_trial.ARM WITH SYNONYMS ('arm', 'offered or held out')
      COMMENT = 'Com oferta (a retention offer was made) or Sem oferta (held out)',
    retention_trial.rt_arm_order AS retention_trial.ARM_ORDER COMMENT = '1 or 2',
    retention_trial.rt_segment AS retention_trial.SEGMENT COMMENT = 'Segment, e.g. Residencial - pacotes fixos',
    retention_trial.rt_segment_code AS retention_trial.SEGMENT_CODE COMMENT = 'RES_BUNDLE, SOHO or SME',
    retention_trial.rt_is_offer_accepted AS retention_trial.IS_OFFER_ACCEPTED COMMENT = 'The offer was accepted',
    retention_trial.rt_is_renewed AS retention_trial.IS_RENEWED COMMENT = 'The term was renewed on the day it ended',
    retention_trial.rt_renewal_kind AS retention_trial.RENEWAL_KIND COMMENT = 'Refidelização or Renovação do período de fidelização',
    retention_trial.rt_is_early_cohort AS retention_trial.IS_EARLY_COHORT COMMENT = 'A term end of the trial''s first three months: followed longest',
    retention_trial.rt_left_within_12m AS retention_trial.LEFT_WITHIN_12M COMMENT = 'Left for a reason other than non-payment within the year',

    retention_return_months.rrm_cohort AS retention_return_months.COHORT
      COMMENT = 'Todo o ensaio (every term end, over its first year) or Primeiros três meses (the earliest term ends, to the end of the data)',
    retention_return_months.rrm_cohort_order AS retention_return_months.COHORT_ORDER COMMENT = '1 or 2',
    retention_return_months.rrm_months_after AS retention_return_months.MONTHS_AFTER COMMENT = 'Months from the term-end month: 0 for its month',

    retention_return.rr_segment AS retention_return.SEGMENT COMMENT = 'Segment, or Total',
    retention_return.rr_segment_code AS retention_return.SEGMENT_CODE COMMENT = 'RES_BUNDLE, SOHO, SME or TOTAL',
    retention_return.rr_segment_order AS retention_return.SEGMENT_ORDER COMMENT = '1 for the total, 2 to 4 for the segments'
  )
  METRICS (
    uk_months.uk_line_months AS SUM(uk_months.LINE_MONTHS) COMMENT = 'Our lines that roamed in the UK, counted once a month',
    uk_months.uk_gb_out AS SUM(uk_months.GB_OUT) COMMENT = 'Data EE carried for our customers, GB',
    uk_months.uk_cost_eur AS SUM(uk_months.COST_EUR) COMMENT = 'What EE charged us for it, EUR',
    uk_months.uk_surcharged_gb AS SUM(uk_months.SURCHARGED_GB) COMMENT = 'Data above the fair-use limit our customers paid a surcharge on, GB',
    uk_months.uk_surcharge_eur AS SUM(uk_months.SURCHARGE_EUR) COMMENT = 'Those surcharges, EUR before VAT',
    uk_months.uk_gb_in AS SUM(uk_months.GB_IN) COMMENT = 'Data EE''s customers used on our network, GB',
    uk_months.ee_paid_eur AS SUM(uk_months.EE_PAID_EUR) COMMENT = 'What EE paid us for it, EUR',

    uk_lines.uk_lines_count AS COUNT(uk_lines.ACCESS_ID) COMMENT = 'Lines that roamed in the UK',
    uk_lines.uk_line_gb AS SUM(uk_lines.UK_GB) COMMENT = 'Their share of the data EE carried, GB',
    uk_lines.uk_line_cost_eur AS SUM(uk_lines.COST_EUR) COMMENT = 'What it cost, EUR',
    uk_lines.uk_line_surcharge_eur AS SUM(uk_lines.SURCHARGE_EUR) COMMENT = 'Surcharges they paid in the UK, EUR',

    uk_options.option_lines AS SUM(uk_options.LINES) COMMENT = 'Lines the option reaches',
    uk_options.option_gb AS SUM(uk_options.GB) COMMENT = 'The data it applies to, GB',
    uk_options.option_cost_eur AS SUM(uk_options.COST_EUR) COMMENT = 'What that data costs at EE''s rate, EUR',
    uk_options.option_saved_eur AS SUM(uk_options.SAVED_EUR) COMMENT = 'Wholesale cost saved, EUR',
    uk_options.option_earned_eur AS SUM(uk_options.EARNED_EUR) COMMENT = 'Surcharges earned, EUR',
    uk_options.pass_price_to_cover_eur AS AVG(uk_options.PRICE_TO_COVER_EUR) COMMENT = 'For the pass: the price a month that covers the frequent roamers'' data, EUR',

    term_ends.renewals_due AS COUNT_IF(term_ends.IS_CUSTOMER_AT_TERM_END) WITH SYNONYMS ('term ends')
      COMMENT = 'Renewals falling due, the customer still with us after the day',
    term_ends.renewals AS COUNT_IF(term_ends.IS_CUSTOMER_AT_TERM_END AND term_ends.IS_RENEWED) WITH SYNONYMS ('refidelizações')
      COMMENT = 'Of them, renewed for another 24 months',
    term_ends.renewals_from_offer AS COUNT_IF(term_ends.IS_CUSTOMER_AT_TERM_END AND term_ends.RENEWAL_KIND = 'Refidelização')
      COMMENT = 'Of the renewals, those accepted from a retention offer (Refidelização)',
    term_ends.avg_loyalty_discount AS AVG(term_ends.LOYALTY_DISCOUNT_PCT) COMMENT = 'Average loyalty discount of the renewals, as a decimal',
    term_ends.term_ends_followed_12m AS COUNT_IF(term_ends.IS_CUSTOMER_AT_TERM_END AND term_ends.MONTHS_OBSERVED = 12)
      COMMENT = 'Renewals due whose next 12 months the data covers in full',
    term_ends.left_within_12m AS COUNT_IF(term_ends.IS_CUSTOMER_AT_TERM_END AND term_ends.MONTHS_OBSERVED = 12 AND term_ends.LEFT_WITHIN_12M)
      COMMENT = 'Of them, left for a reason other than non-payment in the term-end month or the 11 after it',
    term_months.term_customers AS SUM(term_months.CUSTOMERS) COMMENT = 'Customers with us at the start of the month, counted once a month',
    term_months.term_leavers AS SUM(term_months.VOLUNTARY_LEAVERS) COMMENT = 'Of them, left in the month for a reason other than non-payment',
    term_months.term_nonpayment_leavers AS SUM(term_months.NONPAYMENT_LEAVERS) COMMENT = 'Of them, terminated for non-payment',
    term_months.term_exit_fees_eur AS SUM(term_months.EXIT_FEES_EUR) WITH SYNONYMS ('early-termination charges', 'penalizações')
      COMMENT = 'Early-termination charges billed, EUR before VAT',
    term_curve.curve_customers AS SUM(term_curve.CUSTOMERS) COMMENT = 'Customers whose term ended, still with us at the start of the month after it',
    term_curve.curve_leavers AS SUM(term_curve.VOLUNTARY_LEAVERS) COMMENT = 'Of them, left in that month for a reason other than non-payment',

    renewal_share AS term_ends.renewals / NULLIF(term_ends.renewals_due, 0) WITH SYNONYMS ('renewal rate', 'taxa de refidelização')
      COMMENT = 'Renewals over renewals due, as a decimal',
    term_churn_rate AS term_months.term_leavers / NULLIF(term_months.term_customers, 0) WITH SYNONYMS ('churn rate by term state')
      COMMENT = 'Voluntary leavers over customers at the start of the month, as a decimal: the monthly churn rate',
    curve_churn_rate AS term_curve.curve_leavers / NULLIF(term_curve.curve_customers, 0)
      COMMENT = 'Voluntary leavers over customers in that month after the term ended, as a decimal',
    left_within_12m_share AS term_ends.left_within_12m / NULLIF(term_ends.term_ends_followed_12m, 0)
      COMMENT = 'Share of the renewals due followed for 12 months whose customer left within them, as a decimal',

    pack_line_months.pack_line_months_count AS COUNT(pack_line_months.ACCESS_ID) COMMENT = 'Lines with packs, counted once a month',
    pack_line_months.packs_bought AS SUM(pack_line_months.PACKS) COMMENT = 'Packs of 5 GB bought',
    pack_line_months.pack_spend_eur AS SUM(pack_line_months.PACK_EUR) WITH SYNONYMS ('pack revenue') COMMENT = 'What they cost, EUR before VAT',
    pack_lines.pack_lines_count AS COUNT(pack_lines.ACCESS_ID) COMMENT = 'Lines with packs in the year',
    pack_lines.pack_line_spend_eur AS SUM(pack_lines.PACK_EUR) COMMENT = 'Their packs over the year, EUR before VAT',
    pack_lines.pack_lines_saving AS COUNT_IF(pack_lines.WOULD_SAVE) COMMENT = 'Of them, those the next plan up would have cost less',
    pack_lines.pack_line_year_change_eur AS SUM(pack_lines.YEAR_CHANGE_EUR) COMMENT = 'What they would have paid more (below zero, less) over the year on the next plan up, EUR before VAT',
    right_plan.rp_lines NON ADDITIVE BY (right_plan.rp_channel_order) AS SUM(right_plan.LINES)
      COMMENT = 'Repeat pack buyers a campaign can reach on the plan (the same on every channel)',
    right_plan.rp_lines_saving NON ADDITIVE BY (right_plan.rp_channel_order) AS SUM(right_plan.LINES_SAVING)
      COMMENT = 'Of them, those the next plan would have cost less',
    right_plan.rp_pack_eur NON ADDITIVE BY (right_plan.rp_channel_order) AS SUM(right_plan.PACK_EUR) COMMENT = 'Their packs over the year, EUR before VAT',
    right_plan.rp_plan_eur NON ADDITIVE BY (right_plan.rp_channel_order) AS SUM(right_plan.PLAN_EUR) COMMENT = 'Their plans over a year at the latest list price, EUR before VAT',
    right_plan.rp_change_if_all_eur NON ADDITIVE BY (right_plan.rp_channel_order) AS SUM(right_plan.CHANGE_IF_ALL_EUR)
      WITH SYNONYMS ('full take-up') COMMENT = 'The revenue change over a year if they all moved, EUR before VAT',
    right_plan.rp_change_if_savers_eur NON ADDITIVE BY (right_plan.rp_channel_order) AS SUM(right_plan.CHANGE_IF_SAVERS_EUR)
      COMMENT = 'The same if only those who save moved: what the offer gives away, EUR before VAT',
    right_plan.rp_take_up AS AVG(right_plan.TAKE_UP) WITH SYNONYMS ('take-up', 'said yes') COMMENT = 'Share of our upsell contacts on the channel that said yes: a response, not an order',
    right_plan.rp_movers AS SUM(right_plan.MOVERS) COMMENT = 'Lines that would say yes at that share',
    right_plan.rp_change_at_take_up_eur AS SUM(right_plan.CHANGE_AT_TAKE_UP_EUR) COMMENT = 'The revenue change over a year at that share, alike across the lines, EUR before VAT',
    right_plan.rp_change_savers_first_eur AS SUM(right_plan.CHANGE_SAVERS_FIRST_EUR) COMMENT = 'The same if those who save most said yes first: the worse case, EUR before VAT',
    right_plan.rp_study_extra_churn AS MAX(right_plan.STUDY_EXTRA_CHURN) COMMENT = 'Extra churn in the three months after a plan recommendation in the published experiment, as a decimal: an estimate for our customers',
    right_plan_info.rp_assumption_value AS SUM(right_plan_info.VALUE) COMMENT = 'The assumption''s value, in its unit; NULL for a rule with no number. Read one assumption at a time',

    rp_break_even_extra_churn AS right_plan.rp_change_at_take_up_eur / NULLIF(right_plan.rp_plan_eur + right_plan.rp_pack_eur, 0)
      WITH SYNONYMS ('break-even churn')
      COMMENT = 'Share of the lines contacted whose leaving, with a year of their plan and packs, would cancel the revenue change at the take-up, as a decimal; group by rp_channel',

    price_rises.pr_letters AS SUM(price_rises.LETTERS) COMMENT = 'Customers who got the letter',
    price_rises.pr_list_rise_eur_month AS SUM(price_rises.LIST_RISE_EUR_MONTH) COMMENT = 'The rise of their list prices, EUR a month before VAT',
    price_rises.pr_rise_pct AS AVG(price_rises.RISE_PCT) COMMENT = 'That rise over the list prices that rose, as a decimal',
    price_rises.pr_letter_leavers AS SUM(price_rises.LETTER_LEAVERS) COMMENT = 'Customers with the letter who left in the two months it bites',
    price_rises.pr_expected_leavers AS SUM(price_rises.EXPECTED_LEAVERS) COMMENT = 'Those who would have left in those months had it not been sent',
    price_rises.pr_extra_leavers AS SUM(price_rises.EXTRA_LEAVERS) WITH SYNONYMS ('customers lost to the price rise')
      COMMENT = 'The difference: the customers the rise drove away',
    price_rises.pr_extra_leavers_low AS SUM(price_rises.EXTRA_LEAVERS_LOW) COMMENT = 'Low end of their 95% range',
    price_rises.pr_extra_leavers_high AS SUM(price_rises.EXTRA_LEAVERS_HIGH) COMMENT = 'High end of their 95% range',
    price_rises.pr_price_reason_leavers AS SUM(price_rises.PRICE_REASON_LEAVERS)
      COMMENT = 'Leavers with the letter who gave the rise as their reason: more than it drove away, since many would have left anyway',
    price_rises.pr_disputes AS SUM(price_rises.PRICE_DISPUTES) COMMENT = 'Disputes of the price update on the bills of the month of the rise and the next',
    price_rises.pr_rise_kept_eur AS SUM(price_rises.RISE_KEPT_EUR) COMMENT = 'The rise billed over the horizon to those who stayed, at list price, EUR before VAT',
    price_rises.pr_give_back_share AS AVG(price_rises.GIVE_BACK_SHARE) COMMENT = 'Share of the rise the percentage loyalty discounts took back, as a decimal',
    price_rises.pr_give_back_eur AS SUM(price_rises.GIVE_BACK_EUR) COMMENT = 'What they took back over the horizon, EUR before VAT',
    price_rises.pr_revenue_lost_eur AS SUM(price_rises.REVENUE_LOST_EUR) COMMENT = 'What the customers it drove away would have paid over the horizon, EUR before VAT',
    price_rises.pr_revenue_lost_low_eur AS SUM(price_rises.REVENUE_LOST_LOW_EUR) COMMENT = 'The same at the low end of the extra leavers',
    price_rises.pr_revenue_lost_high_eur AS SUM(price_rises.REVENUE_LOST_HIGH_EUR) COMMENT = 'The same at the high end',
    price_rises.pr_net_eur AS SUM(price_rises.NET_EUR) WITH SYNONYMS ('net gain of the price rise')
      COMMENT = 'The rise kept less the give-back and the revenue lost, EUR before VAT',
    price_rises.pr_net_eur_month AS SUM(price_rises.NET_EUR) / NULLIF(SUM(price_rises.HORIZON_MONTHS), 0)
      COMMENT = 'That net per month of its horizon, EUR before VAT: an average, to compare the rises; read one rise at a time',

    price_rise_months.prm_customers AS SUM(price_rise_months.CUSTOMERS) COMMENT = 'Customers of the group with us at the start of the month',
    price_rise_months.prm_leavers AS SUM(price_rise_months.VOLUNTARY_LEAVERS) COMMENT = 'Of them, left in the month for a reason other than non-payment',
    price_rise_months.prm_price_reason_leavers AS SUM(price_rise_months.PRICE_REASON_LEAVERS) COMMENT = 'Of those, the ones who gave the price rise as their reason',
    price_rise_months.prm_care_contacts AS SUM(price_rise_months.CARE_CONTACTS) COMMENT = 'Their contacts with customer care in the month',
    price_rise_months.prm_price_complaints AS SUM(price_rise_months.PRICE_COMPLAINTS) COMMENT = 'Of them, complaints about price',

    price_rise_offerings.pro_subscriptions AS SUM(price_rise_offerings.SUBSCRIPTIONS) COMMENT = 'Subscriptions held on the day the letters went',
    price_rise_offerings.pro_rise_eur_month AS SUM(price_rise_offerings.RISE_EUR_MONTH) COMMENT = 'The rise over those subscriptions, EUR a month before VAT',
    price_rise_offerings.pro_price_before_eur AS AVG(price_rise_offerings.PRICE_BEFORE_EUR) COMMENT = 'Monthly list price before the rise, EUR before VAT: read by offering',
    price_rise_offerings.pro_price_after_eur AS AVG(price_rise_offerings.PRICE_AFTER_EUR) COMMENT = 'Monthly list price after the rise: read by offering',

    price_rise_customers.prc_customers AS COUNT(price_rise_customers.CUSTOMER_ID) COMMENT = 'Customers with us on the day the letters went',
    price_rise_customers.prc_rise_eur_month AS SUM(price_rise_customers.RISE_EUR) COMMENT = 'The rise of their list prices, EUR a month before VAT',
    price_rise_customers.prc_rise_kept_eur AS SUM(price_rise_customers.RISE_KEPT_EUR) COMMENT = 'The rise billed to them over the horizon, EUR before VAT',
    price_rise_customers.prc_letter_month_leavers AS COUNT_IF(price_rise_customers.LEFT_IN_LETTER_MONTHS) COMMENT = 'Of them, left in the two months the letter bites',

    prm_churn_rate AS price_rise_months.prm_leavers / NULLIF(price_rise_months.prm_customers, 0)
      COMMENT = 'Voluntary leavers over customers at the start of the month, as a decimal',
    prm_care_per_customer AS price_rise_months.prm_care_contacts / NULLIF(price_rise_months.prm_customers, 0)
      COMMENT = 'Care contacts per customer in the month',

    retention_trial.rt_term_ends AS COUNT(retention_trial.CUSTOMER_ID) COMMENT = 'Term ends of the trial',
    retention_trial.rt_leavers_12m AS COUNT_IF(retention_trial.LEFT_WITHIN_12M) COMMENT = 'Of them, the customer left within the year',
    retention_trial.rt_renewals AS COUNT_IF(retention_trial.IS_RENEWED) COMMENT = 'Of them, renewed on the day',
    retention_trial.rt_net_12m_eur AS SUM(retention_trial.NET_12M_EUR) COMMENT = 'Billed in the year from the term-end month, discounts taken off, EUR before VAT',
    retention_trial.rt_discount_12m_eur AS SUM(retention_trial.LOYALTY_DISCOUNT_12M_EUR) COMMENT = 'Loyalty discounts on those bills, EUR before VAT',

    retention_return_months.rrm_offered_net_eur AS SUM(retention_return_months.OFFERED_NET_EUR)
      COMMENT = 'Billed per offered term end, EUR before VAT; over several months, their total',
    retention_return_months.rrm_held_out_net_eur AS SUM(retention_return_months.HELD_OUT_NET_EUR) COMMENT = 'Billed per held-out term end',
    retention_return_months.rrm_offered_discount_eur AS SUM(retention_return_months.OFFERED_DISCOUNT_EUR) COMMENT = 'Loyalty discounts per offered term end',
    retention_return_months.rrm_held_out_discount_eur AS SUM(retention_return_months.HELD_OUT_DISCOUNT_EUR) COMMENT = 'Loyalty discounts per held-out term end',
    retention_return_months.rrm_gap_eur AS SUM(retention_return_months.GAP_EUR) COMMENT = 'Offered less held out per term end; over several months, the gap added up',
    retention_return_months.rrm_cum_gap_eur NON ADDITIVE BY (retention_return_months.rrm_months_after) AS SUM(retention_return_months.CUM_GAP_EUR)
      WITH SYNONYMS ('payback') COMMENT = 'The gap added up from the term-end month to the month: what an offer has earned by then, per term end',
    retention_return_months.rrm_offered_active_share NON ADDITIVE BY (retention_return_months.rrm_months_after) AS AVG(retention_return_months.OFFERED_ACTIVE_SHARE)
      COMMENT = 'Share of the offered still with us at the start of the month',
    retention_return_months.rrm_held_out_active_share NON ADDITIVE BY (retention_return_months.rrm_months_after) AS AVG(retention_return_months.HELD_OUT_ACTIVE_SHARE)
      COMMENT = 'Share of the held out still with us',

    retention_return.rr_offered_term_ends AS SUM(retention_return.OFFERED_TERM_ENDS) COMMENT = 'Term ends with an offer',
    retention_return.rr_held_out_term_ends AS SUM(retention_return.HELD_OUT_TERM_ENDS) COMMENT = 'Term ends held out',
    retention_return.rr_accept_rate AS AVG(retention_return.ACCEPT_RATE) COMMENT = 'Offers accepted over offers made, as a decimal',
    retention_return.rr_offered_churn_12m AS AVG(retention_return.OFFERED_CHURN_12M) COMMENT = 'Share of the offered who left within the year, as a decimal',
    retention_return.rr_held_out_churn_12m AS AVG(retention_return.HELD_OUT_CHURN_12M) COMMENT = 'Share of the held out who left within the year',
    retention_return.rr_churn_prevented AS AVG(retention_return.CHURN_PREVENTED) WITH SYNONYMS ('churn uplift', 'saves')
      COMMENT = 'The difference: the share of leaving the offer prevents, as a decimal',
    retention_return.rr_churn_prevented_se AS AVG(retention_return.CHURN_PREVENTED_SE) COMMENT = 'Its standard error',
    retention_return.rr_customers_kept AS SUM(retention_return.CUSTOMERS_KEPT) COMMENT = 'Customers the offers kept for the year',
    retention_return.rr_net_12m_gap_eur AS AVG(retention_return.NET_12M_GAP_EUR) COMMENT = 'What an offer earned (below zero, cost) in its first year, per term end, EUR before VAT',
    retention_return.rr_net_12m_gap_se AS AVG(retention_return.NET_12M_GAP_SE) COMMENT = 'Its standard error',
    retention_return.rr_offered_discount_12m_eur AS AVG(retention_return.OFFERED_DISCOUNT_12M_EUR) COMMENT = 'Loyalty discounts in the year per offered term end, EUR',
    retention_return.rr_held_out_discount_12m_eur AS AVG(retention_return.HELD_OUT_DISCOUNT_12M_EUR) COMMENT = 'Loyalty discounts in the year per held-out term end, EUR',
    retention_return.rr_year_one_return_eur AS SUM(retention_return.YEAR_ONE_RETURN_EUR) WITH SYNONYMS ('year-one return')
      COMMENT = 'What the offers earned (below zero, cost) in their first year, EUR before VAT',
    retention_return.rr_break_even_month AS MAX(retention_return.BREAK_EVEN_MONTH)
      COMMENT = 'For the earliest term ends, the months after the term-end month from which the gap added up stays above zero',
    retention_return.rr_early_cum_gap_eur AS AVG(retention_return.EARLY_CUM_GAP_EUR) COMMENT = 'Their gap added up at the last month followed, per term end, EUR',

    rt_churn_12m AS retention_trial.rt_leavers_12m / NULLIF(retention_trial.rt_term_ends, 0)
      COMMENT = 'Share of the term ends whose customer left within the year, as a decimal; group by rt_arm'
  )
  COMMENT = 'What we charge against what it costs: the UK in roam-like-at-home and the options of a UK cap or pass, the minimum term (how it holds customers and who renews), the right plan for repeat data-pack buyers, the yearly price rise and the customers it drives away, and whether the retention offer at the end of the term pays.'
  AI_SQL_GENERATION 'uk_months is by month: filter months.year or months.month_label; it covers the months EE has settled (about 25 days after the month ends). uk_lines and uk_options are by year: filter uk_year or option_year, never months. The SID data records the country a line roamed in each month and its data for the month, not its data abroad, so a line''s UK data is EE''s GB spread by the lines'' data; frequent roamers'' figures are a floor. term_months is by month, segment and term state: filter months.year or months.is_complete_month (the last month is partial, its leavers still to come) and use term_churn_rate, never an average of monthly rates. Leaving there counts voluntary exits only: terminations for non-payment are term_nonpayment_leavers. term_ends is one row per renewal falling due, by the month it falls due: renewals_due and renewal_share count only customers still with us after the day; term_end_kind ''Fim da fidelização'' is a commitment end, ''Dois anos sem fidelização'' two years after one not renewed. term_curve is not by month: filter curve_segment_code and curve_is_renewed, and read curve_months_after 1 to 12. pack_line_months is by month (filter months.year or months.month_label): before September 2026 SID shows packs on the bill, not the line, so pack_source says how a line got them. pack_lines and right_plan read the last 12 complete months and are not by month. right_plan has one row per step and channel: rp_lines, rp_pack_eur, rp_plan_eur and the rp_change_if_* metrics are the same on every channel, while rp_take_up, rp_movers, rp_change_at_take_up_eur, rp_change_savers_first_eur and rp_break_even_extra_churn differ by channel, so group by or filter rp_channel for them. The take-up is the share of upsell contacts that said yes, not orders, and the experiment''s extra churn (rp_study_extra_churn) was measured on another firm''s customers: an estimate for ours. right_plan_info lists the assumptions one a row (rp_assumption_value, one assumption at a time). price_rises has one row per rise (pr_year 2025 and 2026): the leavers it drove away are pr_extra_leavers, read from churn in the two months the letter bites against the months either side, never the leavers who gave the rise as their reason (pr_price_reason_leavers), which counts many who would have left anyway. Its revenue figures cover pr_horizon_months (12 for 2025, fewer for the latest rise): compare years with pr_net_eur_month, an average per month of the horizon, not with the totals. price_rise_months is by rise, group and month (filter prm_year and prm_group, or months.month_label); use prm_churn_rate, never an average of rates; care contacts there include a storm in January 2026. price_rise_offerings and price_rise_customers are by rise: filter pro_year or prc_year. retention_return has one row per segment and a TOTAL row: filter rr_segment_code = ''TOTAL'' for the whole trial, or group by rr_segment, never adding the TOTAL row to the segments. Its figures compare every term end of the trial in its arm, offered or held out, whether the customer stayed or not. retention_return_months is by cohort and month after the term end, not by calendar month: filter rrm_cohort (''Todo o ensaio'' covers the first year of every term end, ''Primeiros três meses'' the earliest term ends to the end of the data) and read rrm_cum_gap_eur for the payback. retention_trial is by the month the term ended (months.month_label). Text values are in Portuguese, e.g. uk_option ''Limite de 5 GB por mês'', term_state ''Em fidelização'', rt_arm ''Com oferta''.'
  AI_QUESTION_CATEGORIZATION 'This view covers the UK in roam-like-at-home: the data it costs us, the surcharges, what EE pays us for its customers here, and the options of a UK cap or a pass. It also covers the minimum term (fidelização): how often customers leave in term, in the month it ends and after it, the share who renew and how, the loyalty discount, and the 12 months after a term ends. It also covers the extra data packs lines buy and the right plan for repeat buyers: who would pay more or less on the next plan up, the revenue at full and measured take-up, and the extra churn that would cancel it. It also covers the yearly price rise: the letters, the rise by plan, the customers it drove away against those who gave it as their reason, the disputes and complaints, and what it earned once the leavers and the loyalty discounts are counted. It also covers the retention offer at the end of the minimum term: the leaving it prevents against the term ends held out from it, the loyalty discounts it gives, its first-year cost or gain and when it pays back. Our customers'' roaming bills and revenue are in SV_REVENUE; the roaming partners in SV_PARTNER_PLAN; the business accounts'' renewal risk in SV_SALES; the campaigns and what they changed in SV_MARKET_PLAN.'
  AI_VERIFIED_QUERIES (
    vq_uk_roaming_both_ways AS (
      QUESTION 'What does UK roaming cost us, and what does EE pay us?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PRICING METRICS uk_months.uk_line_months, uk_months.uk_gb_out, uk_months.uk_cost_eur, uk_months.uk_surcharge_eur, uk_months.uk_gb_in, uk_months.ee_paid_eur DIMENSIONS months.year) ORDER BY year'
    ),
    vq_uk_roaming_options AS (
      QUESTION 'Would a UK cap or a UK pass pay, on 2025''s use?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PRICING METRICS uk_options.option_lines, uk_options.option_gb, uk_options.option_cost_eur, uk_options.option_saved_eur, uk_options.option_earned_eur, uk_options.pass_price_to_cover_eur DIMENSIONS uk_options.uk_option_order, uk_options.uk_option WHERE uk_options.option_year = 2025) ORDER BY uk_option_order'
    ),

    vq_churn_by_term_state AS (
      QUESTION 'How much more often do residential bundle customers leave after their minimum term ends than during it?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PRICING METRICS term_months.term_customers, term_months.term_leavers, term_churn_rate DIMENSIONS term_months.term_state_order, term_months.term_state WHERE months.is_complete_month AND term_months.term_month_segment_code = ''RES_BUNDLE'') ORDER BY term_state_order'
    ),
    vq_renewal_share AS (
      QUESTION 'What share of customers renew their minimum term, by segment, how many of them from a retention offer, and at what loyalty discount?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PRICING METRICS term_ends.renewals_due, term_ends.renewals, renewal_share, term_ends.renewals_from_offer, term_ends.avg_loyalty_discount DIMENSIONS term_ends.term_end_segment_code) ORDER BY renewals_due DESC'
    ),

    vq_right_plan_pays AS (
      QUESTION 'Would moving our repeat data-pack buyers to the next plan up pay, plan by plan, if they all moved, or if only those who would save moved?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PRICING METRICS right_plan.rp_lines, right_plan.rp_lines_saving, right_plan.rp_pack_eur, right_plan.rp_change_if_all_eur, right_plan.rp_change_if_savers_eur DIMENSIONS right_plan.rp_from_plan, right_plan.rp_to_plan) ORDER BY rp_change_if_all_eur DESC'
    ),
    vq_right_plan_by_channel AS (
      QUESTION 'At the share that says yes on each channel, what would offering repeat pack buyers the next plan up earn in a year, and how much extra churn would cancel it?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PRICING METRICS right_plan.rp_lines, right_plan.rp_take_up, right_plan.rp_movers, right_plan.rp_change_at_take_up_eur, right_plan.rp_change_savers_first_eur, rp_break_even_extra_churn, right_plan.rp_study_extra_churn DIMENSIONS right_plan.rp_channel_order, right_plan.rp_channel) ORDER BY rp_channel_order'
    ),

    vq_price_rise_leavers AS (
      QUESTION 'How many customers did each yearly price rise drive away, against how many gave it as their reason?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PRICING METRICS price_rises.pr_letters, price_rises.pr_letter_leavers, price_rises.pr_expected_leavers, price_rises.pr_extra_leavers, price_rises.pr_extra_leavers_low, price_rises.pr_extra_leavers_high, price_rises.pr_price_reason_leavers DIMENSIONS price_rises.pr_year) ORDER BY pr_year'
    ),
    vq_price_rise_net AS (
      QUESTION 'What did each yearly price rise earn once the customers it drove away and the loyalty discounts it raised are counted?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PRICING METRICS price_rises.pr_list_rise_eur_month, price_rises.pr_rise_kept_eur, price_rises.pr_give_back_eur, price_rises.pr_revenue_lost_eur, price_rises.pr_net_eur DIMENSIONS price_rises.pr_year, price_rises.pr_horizon_months) ORDER BY pr_year'
    ),

    vq_retention_offer_return AS (
      QUESTION 'Does the retention offer at the end of the minimum term pay, against the term ends held out from it?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PRICING METRICS retention_return.rr_offered_term_ends, retention_return.rr_held_out_term_ends, retention_return.rr_offered_churn_12m, retention_return.rr_held_out_churn_12m, retention_return.rr_churn_prevented, retention_return.rr_customers_kept, retention_return.rr_net_12m_gap_eur, retention_return.rr_year_one_return_eur, retention_return.rr_break_even_month DIMENSIONS retention_return.rr_segment_order, retention_return.rr_segment) ORDER BY rr_segment_order'
    ),
    vq_retention_payback AS (
      QUESTION 'Month by month after the term ends, when does the retention offer pay back?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PRICING METRICS retention_return_months.rrm_offered_net_eur, retention_return_months.rrm_held_out_net_eur, retention_return_months.rrm_gap_eur, retention_return_months.rrm_cum_gap_eur DIMENSIONS retention_return_months.rrm_months_after WHERE retention_return_months.rrm_cohort = ''Primeiros três meses'') ORDER BY rrm_months_after'
    )
  )
  WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT')
  COPY GRANTS;
