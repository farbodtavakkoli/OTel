-- =============================================================================
-- SV_MARKET_PLAN: the market we sell into, for Cortex Analyst and BI: the sales calendar forecast (new
-- customers a day for the next 60 days, by kind of day, season and event, learned from SID and tested on
-- November and December 2025), the price position against the rivals (their prices in force at each
-- month end against ours, and each change they made), what each marketing campaign did against the control
-- group left out at random (leavers, orders, revenue), the contact policy (what a campaign contact costs in
-- consents on each channel against what it brings) and the Floco scorecard (its base counted by the plan's
-- brand, its wins from the market against the sales it diverted from SnowTelco, its donors, churn and
-- revenue per customer). Built by 2wa_sales_calendar.sql, 2wb_campaign_uplift.sql, 2wc_floco.sql,
-- 2wd_price_position.sql and 2we_contact_policy.sql. Orders, sales channels, leads and campaign contacts are
-- in SV_SALES; the customers' leaving to rivals in SV_CUSTOMER_BASE.
-- CREATE OR REPLACE ... COPY GRANTS keeps the grants across runs.
-- =============================================================================
CREATE OR REPLACE SEMANTIC VIEW SID_ANALYTICS.SEMANTIC.SV_MARKET_PLAN
  TABLES (
    months AS SID_ANALYTICS.SEMANTIC.DIM_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('calendar', 'meses')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Calendar months of the data.',
    sales_days AS SID_ANALYTICS.SEMANTIC.FCT_SALES_DAY PRIMARY KEY (DAY)
      WITH SYNONYMS ('sales calendar', 'sign-up forecast', 'previsão de adesões')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES', SID_CORE.GOVERNANCE.SID_ABE = 'SalesStatistic')
      COMMENT = 'Each day from October 2024 to 60 days after the data: its kind, season and event, new customers'' first orders, and the forecasts.',
    sales_factors AS SID_ANALYTICS.SEMANTIC.FCT_SALES_FACTOR PRIMARY KEY (RUN, FACTOR_KIND, FACTOR)
      WITH SYNONYMS ('calendar effects', 'Black Friday effect')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES', SID_CORE.GOVERNANCE.SID_ABE = 'SalesStatistic')
      COMMENT = 'What each kind of day, season and event does to sign-ups, learned from SID, for the test run and the forecast run.',
    price_position AS SID_ANALYTICS.SEMANTIC.FCT_PRICE_POSITION_DAY PRIMARY KEY (OBSERVATION_ID, AT_DATE)
      WITH SYNONYMS ('price position', 'rival prices', 'preços da concorrência')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES', SID_CORE.GOVERNANCE.SID_ABE = 'MarketSegment')
      COMMENT = 'Each rival offer at each month end it was in force: its price against ours.',
    price_changes AS SID_ANALYTICS.SEMANTIC.FCT_PRICE_CHANGE PRIMARY KEY (OBSERVATION_ID)
      WITH SYNONYMS ('rival price changes')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES', SID_CORE.GOVERNANCE.SID_ABE = 'MarketSegment')
      COMMENT = 'Each change of a rival offer''s price.',

    campaign_uplift AS SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_UPLIFT PRIMARY KEY (CAMPAIGN_ID, CUT, CUT_VALUE)
      WITH SYNONYMS ('campaign uplift', 'campaign effect', 'control group', 'efeito das campanhas', 'grupo de controlo')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES', SID_CORE.GOVERNANCE.SID_ABE = 'MarketingCampaign')
      COMMENT = 'Each marketing campaign against the control group left out of it at random, in total and by the consents customers held the day before (one row per campaign and cut): leavers by a fixed horizon, orders and revenue, with 95% intervals.',
    campaign_uplift_months AS SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_UPLIFT_MONTH PRIMARY KEY (CAMPAIGN_ID, MONTH_K)
      WITH SYNONYMS ('campaign uplift over time')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES', SID_CORE.GOVERNANCE.SID_ABE = 'MarketingCampaign')
      COMMENT = 'Month by month after each campaign began, the share of its targets and of its control group gone, to the end of the data.',

    floco_months AS SID_ANALYTICS.SEMANTIC.FCT_FLOCO_MONTH PRIMARY KEY (MONTH_START, SEGMENT_CODE)
      WITH SYNONYMS ('Floco scorecard', 'Floco base', 'marca Floco')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerPartyRoles, ProductOffering')
      COMMENT = 'By month and segment, the customers on a Floco plan (the SnowTelco customers who moved to it included), its sign-ups, movers, leavers, churn and revenue per customer, against the segment''s SnowTelco customers.',
    floco_wins AS SID_ANALYTICS.SEMANTIC.FCT_FLOCO_WINS PRIMARY KEY (SEGMENT_CODE)
      WITH SYNONYMS ('Floco wins', 'cannibalisation', 'canibalização')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES', SID_CORE.GOVERNANCE.SID_ABE = 'MarketSegment')
      COMMENT = 'Floco''s sign-ups split into the customers won from other operators and those diverted from SnowTelco, estimated with a 95% interval, by segment and in total; and the SnowTelco customers who moved to Floco.',
    floco_donors AS SID_ANALYTICS.SEMANTIC.FCT_FLOCO_DONOR PRIMARY KEY (DONOR_OPERATOR)
      WITH SYNONYMS ('Floco donors', 'operators Floco won from')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES', SID_CORE.GOVERNANCE.SID_ABE = 'Competitor')
      COMMENT = 'The operators Floco''s ported numbers came from, against SnowTelco''s own sign-ups, and Floco''s estimated wins from the market split by them.',

    contact_policy AS SID_ANALYTICS.SEMANTIC.FCT_CONTACT_POLICY PRIMARY KEY (CHANNEL, CAMPAIGN_TYPE)
      WITH SYNONYMS ('contact policy', 'opt-outs per response', 'política de contactos')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES', SID_CORE.GOVERNANCE.SID_ABE = 'MarketingCampaign, PartyPrivacyProfile')
      COMMENT = 'By channel and kind of campaign: the consents a contact costs against the responses it brings, what a response is worth in customers kept and orders, what a call costs, and the policy.',
    contact_pressure AS SID_ANALYTICS.SEMANTIC.FCT_CONTACT_PRESSURE PRIMARY KEY (CAMPAIGN_TYPE, CHANNEL, CONTACT_NTH)
      WITH SYNONYMS ('contact fatigue', 'contact pressure', 'pressão de contactos')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES', SID_CORE.GOVERNANCE.SID_ABE = 'MarketingCampaign, PartyPrivacyProfile')
      COMMENT = 'Responses and opt-outs by kind of campaign, channel and how many campaign contacts the customer had had.'
  )
  RELATIONSHIPS (
    sales_days_to_months AS sales_days (MONTH_START) REFERENCES months,
    price_position_to_months AS price_position (MONTH_START) REFERENCES months,
    price_changes_to_months AS price_changes (MONTH_START) REFERENCES months,

    floco_months_to_months AS floco_months (MONTH_START) REFERENCES months
  )
  DIMENSIONS (
    months.month AS months.MONTH_START WITH SYNONYMS ('month start', 'mês') COMMENT = 'First day of the month',
    months.month_label AS months.MONTH_LABEL COMMENT = 'Month as YYYY-MM',
    months.year AS months.YEAR WITH SYNONYMS ('ano'),
    months.is_complete_month AS months.IS_COMPLETE COMMENT = 'FALSE for the current, partial month',

    sales_days.sales_day AS sales_days.DAY WITH SYNONYMS ('day', 'dia') COMMENT = 'Day',
    sales_days.sales_month AS sales_days.MONTH_START COMMENT = 'Month of the day; the forecast runs past the months of the data',
    sales_days.kind_of_day AS sales_days.KIND_OF_DAY COMMENT = 'Dia útil, Sábado, Domingo, Feriado or Lojas fechadas',
    sales_days.season AS sales_days.SEASON COMMENT = 'Normal, Dezembro (1 a 23), Véspera de Natal, Natal a Ano Novo, Regresso às aulas (1 a 20 de setembro), Agosto or Janeiro',
    sales_days.sales_event AS sales_days.EVENT COMMENT = 'Nenhum, Black Friday, Semana antes da Black Friday, Fim de semana da Black Friday, Lançamento de telemóvel or Quinzena do lançamento',
    sales_days.sales_part AS sales_days.PART COMMENT = 'Histórico, Teste (November and December 2025), Dados incompletos (the last ten days of the data) or Previsão (after the data)',

    sales_factors.factor_run AS sales_factors.RUN COMMENT = 'Teste or Previsão',
    sales_factors.factor_kind AS sales_factors.FACTOR_KIND COMMENT = 'Base, Época, Evento or Nível (the level of the last eight weeks of training, on the days after it)',
    sales_factors.factor AS sales_factors.FACTOR COMMENT = 'The kind of day, season or event; Últimas 8 semanas for the level',

    price_position.position_date AS price_position.AT_DATE COMMENT = 'Month end (the last day of the data for its month)',
    price_position.competitor AS price_position.COMPETITOR WITH SYNONYMS ('rival') COMMENT = 'DIGI, MEO, NOS, Vodafone or Lycamobile',
    price_position.rival_brand AS price_position.BRAND COMMENT = 'Rival brand, e.g. Uzo, Woo, Amigo, NOWO',
    price_position.is_low_cost AS price_position.IS_LOW_COST COMMENT = 'A low-cost brand, compared with Floco',
    price_position.rival_offer AS price_position.OFFER COMMENT = 'Rival offer',
    price_position.offer_type AS price_position.OFFER_TYPE COMMENT = 'Pacote 4P, Pacote 3P, Pacote 2P, Internet fixa, Móvel pós-pago or Móvel pré-pago',

    price_changes.change_competitor AS price_changes.COMPETITOR COMMENT = 'Rival group',
    price_changes.change_offer_type AS price_changes.OFFER_TYPE COMMENT = 'Kind of offer',
    price_changes.change_direction AS price_changes.DIRECTION COMMENT = 'Descida or Subida',
    price_changes.changed_on AS price_changes.CHANGED_ON COMMENT = 'Day the new price took effect',

    campaign_uplift.uplift_campaign_code AS campaign_uplift.CAMPAIGN_CODE COMMENT = 'Campaign code, e.g. CMP-2024-02',
    campaign_uplift.uplift_campaign AS campaign_uplift.CAMPAIGN WITH SYNONYMS ('campaign', 'campanha') COMMENT = 'Campaign name, e.g. Retenção pós-entrada DIGI, Lançamento Floco, Black Friday 2025 - Snow 5 Max',
    campaign_uplift.uplift_campaign_type AS campaign_uplift.CAMPAIGN_TYPE WITH SYNONYMS ('campaign type', 'tipo de campanha') COMMENT = 'Aquisição, Retenção, Upsell or Fidelização',
    campaign_uplift.uplift_offer_code AS campaign_uplift.OFFER_CODE COMMENT = 'Offering the campaign promoted, e.g. SC_4_500',
    campaign_uplift.uplift_cut AS campaign_uplift.CUT COMMENT = 'Total, or Perfil de consentimento: always filter one',
    campaign_uplift.uplift_cut_value AS campaign_uplift.CUT_VALUE WITH SYNONYMS ('consent profile', 'perfil de consentimento')
      COMMENT = 'Todos for the Total; Nenhum, Só e-mail, Só SMS, Só telefone or Vários for a consent profile: Só telefone are the customers the campaign could reach by phone alone, Nenhum those it could not reach at all',
    campaign_uplift.uplift_horizon_end AS campaign_uplift.HORIZON_END COMMENT = 'Leavers counted before this day',
    campaign_uplift.uplift_horizon_months AS campaign_uplift.HORIZON_MONTHS COMMENT = 'Whole months the comparison covers: 12, fewer for the campaigns that began in 2026',
    campaign_uplift.uplift_is_significant AS campaign_uplift.IS_SIGNIFICANT COMMENT = 'TRUE when the churn interval leaves out zero',

    campaign_uplift_months.curve_campaign_code AS campaign_uplift_months.CAMPAIGN_CODE COMMENT = 'Campaign code',
    campaign_uplift_months.curve_month_k AS campaign_uplift_months.MONTH_K COMMENT = 'Whole months after the campaign''s first month began',
    campaign_uplift_months.curve_at_date AS campaign_uplift_months.AT_DATE COMMENT = 'Leavers counted before this day',

    floco_months.floco_segment AS floco_months.SEGMENT_CODE WITH SYNONYMS ('segment', 'segmento') COMMENT = 'RES_MOBILE or RES_BUNDLE',

    floco_wins.wins_segment AS floco_wins.SEGMENT_CODE COMMENT = 'RES_MOBILE, RES_BUNDLE or Total: filter one, never add the Total to the segments',
    floco_wins.wins_launch_date AS floco_wins.LAUNCH_DATE COMMENT = 'Floco''s launch',
    floco_wins.wins_window_from AS floco_wins.WINDOW_FROM COMMENT = 'First day of the window before the launch the estimate learns from',
    floco_wins.wins_window_to AS floco_wins.WINDOW_TO COMMENT = 'Last day of that window',

    floco_donors.donor_operator AS floco_donors.DONOR_OPERATOR WITH SYNONYMS ('donor', 'operador dador') COMMENT = 'MEO, NOS, Vodafone, DIGI or Lycamobile',

    contact_policy.policy_channel AS contact_policy.CHANNEL WITH SYNONYMS ('marketing channel', 'canal') COMMENT = 'E-mail, SMS or Telemarketing',
    contact_policy.policy_campaign_type AS contact_policy.CAMPAIGN_TYPE COMMENT = 'Aquisição, Retenção, Upsell or Fidelização',
    contact_policy.policy_decision AS contact_policy.POLICY WITH SYNONYMS ('policy', 'recommendation') COMMENT = 'Usar primeiro, Usar or Não usar',
    contact_policy.policy_reason AS contact_policy.POLICY_REASON COMMENT = 'Why, in the rule''s terms',

    contact_pressure.pressure_campaign_type AS contact_pressure.CAMPAIGN_TYPE COMMENT = 'Aquisição, Retenção, Upsell or Fidelização',
    contact_pressure.pressure_channel AS contact_pressure.CHANNEL COMMENT = 'E-mail, SMS or Telemarketing',
    contact_pressure.contact_nth AS contact_pressure.CONTACT_NTH WITH SYNONYMS ('contact number', 'nth contact') COMMENT = 'Which of the customer''s campaign contacts it was: 1, 2, 3, or 4 for the fourth and later'
  )
  METRICS (
    sales_days.sign_ups AS SUM(sales_days.FIRST_ORDERS) WITH SYNONYMS ('sign-ups', 'new customers', 'adesões') COMMENT = 'New customers'' first orders',
    sales_days.test_run_forecast AS SUM(sales_days.TEST_FORECAST) COMMENT = 'The test run''s forecast, for November and December 2025',
    sales_days.same_weekday_baseline AS SUM(sales_days.BASELINE) COMMENT = 'The same weekday''s average over the four weeks before, for November and December 2025',
    sales_days.sign_up_forecast AS SUM(sales_days.FORECAST) COMMENT = 'The forecast: for the 60 days after the data, and the fit on the days before',
    sales_days.test_error AS AVG(ABS(sales_days.TEST_FORECAST - sales_days.FIRST_ORDERS) / NULLIF(sales_days.FIRST_ORDERS, 0))
      COMMENT = 'Average daily error of the test forecast (a decimal)',
    sales_days.baseline_error AS AVG(ABS(sales_days.BASELINE - sales_days.FIRST_ORDERS) / NULLIF(sales_days.FIRST_ORDERS, 0))
      COMMENT = 'Average daily error of the same-weekday baseline (a decimal)',

    sales_factors.factor_value AS AVG(sales_factors.VALUE) COMMENT = 'Base: first orders a day; season, event or level: the multiplier on the base; read one factor at a time',
    sales_factors.factor_days AS SUM(sales_factors.DAYS_LEARNED) COMMENT = 'Days it was learned on',

    price_position.rival_offers AS COUNT(price_position.OBSERVATION_ID) COMMENT = 'Rival offers in force; read one month end at a time',
    price_position.avg_price_gap_eur AS AVG(price_position.GAP_EUR) WITH SYNONYMS ('price gap') COMMENT = 'Our price less theirs, average, EUR a month: positive when we are dearer',
    price_position.min_price_gap_eur AS MIN(price_position.GAP_EUR) COMMENT = 'The smallest gap, EUR a month',
    price_position.avg_price_gap_pct AS AVG(price_position.GAP_PCT) COMMENT = 'The gap as a share of their price, average (a decimal)',
    price_position.avg_rival_price_eur AS AVG(price_position.PRICE_EUR) COMMENT = 'Rivals'' average monthly price, VAT included',
    price_position.avg_our_price_eur AS AVG(price_position.SNOWTELCO_PRICE_EUR) COMMENT = 'Our comparable offers'' average monthly price, VAT included',
    price_position.offers_cheaper_than_us AS COUNT_IF(price_position.GAP_EUR > 0) COMMENT = 'Rival offers cheaper than ours',

    price_changes.price_changes_count AS COUNT(price_changes.OBSERVATION_ID) COMMENT = 'Rival price changes',
    price_changes.avg_price_change_eur AS AVG(price_changes.CHANGE_EUR) COMMENT = 'Average change, EUR a month: negative for cuts',

    campaign_uplift.uplift_eligible AS SUM(campaign_uplift.TARGETS + campaign_uplift.CONTROLS) COMMENT = 'Eligible customers, targets and controls',
    campaign_uplift.uplift_targets AS SUM(campaign_uplift.TARGETS) WITH SYNONYMS ('target group', 'grupo-alvo') COMMENT = 'Customers drawn as targets, reached or not',
    campaign_uplift.uplift_controls AS SUM(campaign_uplift.CONTROLS) WITH SYNONYMS ('holdout', 'controls') COMMENT = 'Customers left out at random, never contacted',
    campaign_uplift.uplift_control_share AS SUM(campaign_uplift.CONTROLS) / NULLIF(SUM(campaign_uplift.TARGETS + campaign_uplift.CONTROLS), 0) COMMENT = 'Controls over the eligible (a decimal)',
    campaign_uplift.uplift_contacted AS SUM(campaign_uplift.CONTACTED) COMMENT = 'Targets the campaign reached',
    campaign_uplift.uplift_responded AS SUM(campaign_uplift.RESPONDED) COMMENT = 'Targets who responded',
    campaign_uplift.uplift_response_rate AS SUM(campaign_uplift.RESPONDED) / NULLIF(SUM(campaign_uplift.CONTACTED), 0) COMMENT = 'Responses over contacts (a decimal): not sales',
    campaign_uplift.uplift_target_churn AS SUM(campaign_uplift.TARGETS_LEFT) / NULLIF(SUM(campaign_uplift.TARGETS), 0) COMMENT = 'Share of the targets who left by the horizon',
    campaign_uplift.uplift_control_churn AS SUM(campaign_uplift.CONTROLS_LEFT) / NULLIF(SUM(campaign_uplift.CONTROLS), 0) COMMENT = 'Share of the controls who left by the horizon',
    campaign_uplift.avg_churn_uplift AS AVG(campaign_uplift.CHURN_UPLIFT) WITH SYNONYMS ('uplift', 'retention uplift', 'efeito na retenção')
      COMMENT = 'Targets'' share who left less the controls'' (a decimal): negative when the campaign kept customers; read one campaign and cut at a time',
    campaign_uplift.avg_churn_uplift_low AS AVG(campaign_uplift.CHURN_UPLIFT_LOW) COMMENT = '95% interval of the churn uplift, low',
    campaign_uplift.avg_churn_uplift_high AS AVG(campaign_uplift.CHURN_UPLIFT_HIGH) COMMENT = '95% interval of the churn uplift, high',
    campaign_uplift.total_customers_kept AS SUM(campaign_uplift.CUSTOMERS_KEPT) WITH SYNONYMS ('customers saved', 'clientes retidos') COMMENT = 'Leavers the campaign avoided by the horizon',
    campaign_uplift.total_customers_kept_low AS SUM(campaign_uplift.CUSTOMERS_KEPT_LOW) COMMENT = '95% interval, low; read one campaign at a time, intervals do not add up',
    campaign_uplift.total_customers_kept_high AS SUM(campaign_uplift.CUSTOMERS_KEPT_HIGH) COMMENT = '95% interval, high',
    campaign_uplift.avg_kept_per_responder AS AVG(campaign_uplift.KEPT_PER_RESPONDER) COMMENT = 'Customers kept per target who responded',
    campaign_uplift.avg_offer_order_uplift AS AVG(campaign_uplift.OFFER_ORDER_UPLIFT) WITH SYNONYMS ('sales uplift', 'incremental sales', 'vendas incrementais')
      COMMENT = 'Share of the targets who ordered the promoted offering less the controls'' share (a decimal): the sales the campaign made',
    campaign_uplift.avg_offer_order_uplift_low AS AVG(campaign_uplift.OFFER_ORDER_UPLIFT_LOW) COMMENT = '95% interval, low',
    campaign_uplift.avg_offer_order_uplift_high AS AVG(campaign_uplift.OFFER_ORDER_UPLIFT_HIGH) COMMENT = '95% interval, high',
    campaign_uplift.avg_any_order_uplift AS AVG(campaign_uplift.ANY_ORDER_UPLIFT) COMMENT = 'Share of the targets who placed any order less the controls'' share',
    campaign_uplift.avg_any_order_uplift_low AS AVG(campaign_uplift.ANY_ORDER_UPLIFT_LOW) COMMENT = '95% interval, low',
    campaign_uplift.avg_any_order_uplift_high AS AVG(campaign_uplift.ANY_ORDER_UPLIFT_HIGH) COMMENT = '95% interval, high',
    campaign_uplift.avg_revenue_uplift_eur AS AVG(campaign_uplift.REVENUE_UPLIFT_EUR) COMMENT = 'Revenue per target less per control after the campaign began, adjusted for revenue before, EUR ex VAT',
    campaign_uplift.avg_revenue_uplift_low_eur AS AVG(campaign_uplift.REVENUE_UPLIFT_LOW_EUR) COMMENT = '95% interval, low',
    campaign_uplift.avg_revenue_uplift_high_eur AS AVG(campaign_uplift.REVENUE_UPLIFT_HIGH_EUR) COMMENT = '95% interval, high',
    campaign_uplift.total_revenue_uplift_eur AS SUM(campaign_uplift.REVENUE_UPLIFT_TOTAL_EUR) COMMENT = 'The revenue uplift times the targets, EUR ex VAT',

    campaign_uplift_months.curve_target_churn AS AVG(campaign_uplift_months.TARGET_CHURN) COMMENT = 'Share of the targets gone by then; read one campaign at a time',
    campaign_uplift_months.curve_control_churn AS AVG(campaign_uplift_months.CONTROL_CHURN) COMMENT = 'Share of the controls gone by then',
    campaign_uplift_months.curve_churn_uplift AS AVG(campaign_uplift_months.CHURN_UPLIFT) COMMENT = 'Targets'' share less the controls''',
    campaign_uplift_months.curve_churn_uplift_low AS AVG(campaign_uplift_months.CHURN_UPLIFT_LOW) COMMENT = '95% interval, low',
    campaign_uplift_months.curve_churn_uplift_high AS AVG(campaign_uplift_months.CHURN_UPLIFT_HIGH) COMMENT = '95% interval, high',
    campaign_uplift_months.curve_customers_kept AS SUM(campaign_uplift_months.CUSTOMERS_KEPT) COMMENT = 'Leavers avoided by then',

    floco_months.floco_customers AS SUM(floco_months.FLOCO_CUSTOMERS_END) WITH SYNONYMS ('Floco customers', 'clientes Floco')
      COMMENT = 'Customers on a Floco plan at the month end, movers from SnowTelco plans included; a snapshot: read one month at a time or group by month',
    floco_months.floco_customers_at_start AS SUM(floco_months.FLOCO_CUSTOMERS_START) COMMENT = 'Customers on a Floco plan at the start of the month',
    floco_months.floco_new_sign_ups AS SUM(floco_months.FLOCO_SIGN_UPS) COMMENT = 'New customers who joined on Floco',
    floco_months.floco_movers_in AS SUM(floco_months.MOVERS_IN) WITH SYNONYMS ('moves to Floco', 'migrações para Floco') COMMENT = 'SnowTelco customers who moved their plan to Floco',
    floco_months.floco_leaver_count AS SUM(floco_months.FLOCO_LEAVERS) COMMENT = 'Floco customers who left',
    floco_months.floco_churn_rate AS SUM(floco_months.FLOCO_LEAVERS) / NULLIF(SUM(floco_months.FLOCO_CUSTOMERS_START), 0) WITH SYNONYMS ('Floco churn rate') COMMENT = 'Leavers over Floco customers at the start (a decimal)',
    floco_months.floco_arpu AS SUM(floco_months.FLOCO_REVENUE_EUR) / NULLIF(SUM(IFF(floco_months.FLOCO_REVENUE_EUR IS NULL, NULL, floco_months.FLOCO_FULL_MONTH)), 0)
      WITH SYNONYMS ('Floco ARPU') COMMENT = 'Revenue per Floco customer of the whole month, EUR ex VAT; none for the partial last month',
    floco_months.snowtelco_customers_at_start AS SUM(floco_months.SNOWTELCO_CUSTOMERS_START) COMMENT = 'The segment''s customers not on a Floco plan at the start',
    floco_months.snowtelco_leaver_count AS SUM(floco_months.SNOWTELCO_LEAVERS) COMMENT = 'Of them, those who left',
    floco_months.snowtelco_churn_rate AS SUM(floco_months.SNOWTELCO_LEAVERS) / NULLIF(SUM(floco_months.SNOWTELCO_CUSTOMERS_START), 0) COMMENT = 'Leavers over the segment''s SnowTelco customers at the start (a decimal)',
    floco_months.snowtelco_arpu AS SUM(floco_months.SNOWTELCO_REVENUE_EUR) / NULLIF(SUM(IFF(floco_months.SNOWTELCO_REVENUE_EUR IS NULL, NULL, floco_months.SNOWTELCO_FULL_MONTH)), 0)
      COMMENT = 'Revenue per SnowTelco customer of the segment, EUR ex VAT',

    floco_wins.wins_floco_sign_ups AS SUM(floco_wins.FLOCO_SIGN_UPS) COMMENT = 'New customers who joined on Floco',
    floco_wins.wins_snowtelco_sign_ups AS SUM(floco_wins.SNOWTELCO_SIGN_UPS) COMMENT = 'New SnowTelco customers of the segment since Floco launched',
    floco_wins.expected_snowtelco_sign_ups AS SUM(floco_wins.EXPECTED_WITHOUT_FLOCO) COMMENT = 'What SnowTelco would have signed up without Floco',
    floco_wins.diverted_sign_ups AS SUM(floco_wins.DIVERTED) WITH SYNONYMS ('cannibalised sign-ups', 'diverted sales') COMMENT = 'Floco sign-ups SnowTelco would have made itself',
    floco_wins.floco_diversion_share AS AVG(floco_wins.DIVERSION_SHARE) COMMENT = 'Share of SnowTelco''s would-be sign-ups Floco took (a decimal)',
    floco_wins.floco_market_wins AS SUM(floco_wins.MARKET_WINS) WITH SYNONYMS ('wins from the market', 'customers won from rivals', 'conquistas ao mercado')
      COMMENT = 'Floco sign-ups won from other operators, an estimate: quote it with its interval',
    floco_wins.floco_market_wins_low AS SUM(floco_wins.MARKET_WINS_LOW) COMMENT = '95% interval, low',
    floco_wins.floco_market_wins_high AS SUM(floco_wins.MARKET_WINS_HIGH) COMMENT = '95% interval, high',
    floco_wins.floco_market_win_share AS AVG(floco_wins.MARKET_WIN_SHARE) COMMENT = 'Market wins over Floco sign-ups (a decimal)',
    floco_wins.wins_movers AS SUM(floco_wins.MOVERS) WITH SYNONYMS ('movers to Floco') COMMENT = 'SnowTelco customers who moved their own plan to Floco',
    floco_wins.movers_revenue_before_eur AS AVG(floco_wins.MOVER_REVENUE_BEFORE_EUR) COMMENT = 'Movers'' monthly revenue before the move, EUR ex VAT',
    floco_wins.movers_revenue_after_eur AS AVG(floco_wins.MOVER_REVENUE_AFTER_EUR) COMMENT = 'Movers'' monthly revenue after the move, EUR ex VAT',

    floco_donors.donor_floco_port_ins AS SUM(floco_donors.FLOCO_PORT_INS) COMMENT = 'Floco sign-ups whose first ported number came from the operator',
    floco_donors.donor_floco_share AS AVG(floco_donors.FLOCO_SHARE) COMMENT = 'The operator''s share of them (a decimal)',
    floco_donors.donor_snowtelco_share AS AVG(floco_donors.SNOWTELCO_SHARE) COMMENT = 'Its share of SnowTelco''s own sign-ups'' ported numbers since Floco launched',
    floco_donors.donor_market_wins AS SUM(floco_donors.MARKET_WINS) COMMENT = 'Floco''s estimated wins from the market from the operator',
    floco_donors.donor_market_wins_low AS SUM(floco_donors.MARKET_WINS_LOW) COMMENT = '95% interval, low',
    floco_donors.donor_market_wins_high AS SUM(floco_donors.MARKET_WINS_HIGH) COMMENT = '95% interval, high',

    contact_policy.policy_contacts AS SUM(contact_policy.CONTACTS) COMMENT = 'Campaign contacts',
    contact_policy.policy_responses AS SUM(contact_policy.RESPONSES) COMMENT = 'Responses to them',
    contact_policy.policy_opt_outs AS SUM(contact_policy.OPT_OUTS) WITH SYNONYMS ('opt-outs', 'unsubscribes', 'remoções') COMMENT = 'Consents withdrawn in reply to them',
    contact_policy.policy_response_rate AS SUM(contact_policy.RESPONSES) / NULLIF(SUM(contact_policy.CONTACTS), 0) COMMENT = 'Responses over contacts (a decimal)',
    contact_policy.policy_opt_out_rate AS SUM(contact_policy.OPT_OUTS) / NULLIF(SUM(contact_policy.CONTACTS), 0) COMMENT = 'Opt-outs over contacts (a decimal)',
    contact_policy.policy_opt_outs_per_response AS SUM(contact_policy.OPT_OUTS) / NULLIF(SUM(contact_policy.RESPONSES), 0) COMMENT = 'Consents lost per response',
    contact_policy.avg_opt_outs_per_response_low AS AVG(contact_policy.OPT_OUTS_PER_RESPONSE_LOW) COMMENT = '95% interval, low; read one channel and kind at a time',
    contact_policy.avg_opt_outs_per_response_high AS AVG(contact_policy.OPT_OUTS_PER_RESPONSE_HIGH) COMMENT = '95% interval, high',
    contact_policy.policy_responses_per_opt_out AS SUM(contact_policy.RESPONSES) / NULLIF(SUM(contact_policy.OPT_OUTS), 0) COMMENT = 'Responses a consent brings before it is withdrawn: under one, opt-outs outweigh responses from the first contact',
    contact_policy.policy_contacts_per_opt_out AS SUM(contact_policy.CONTACTS) / NULLIF(SUM(contact_policy.OPT_OUTS), 0) COMMENT = 'How many contacts a consent lasts on average',
    contact_policy.avg_kept_per_response AS AVG(contact_policy.KEPT_PER_RESPONSE) COMMENT = 'Customers a response kept, targets against controls; read one kind of campaign at a time',
    contact_policy.avg_kept_per_response_low AS AVG(contact_policy.KEPT_PER_RESPONSE_LOW) COMMENT = '95% interval, low',
    contact_policy.avg_kept_per_response_high AS AVG(contact_policy.KEPT_PER_RESPONSE_HIGH) COMMENT = '95% interval, high',
    contact_policy.avg_sales_per_response AS AVG(contact_policy.SALES_PER_RESPONSE) COMMENT = 'Orders a response made, targets against controls',
    contact_policy.avg_sales_per_response_low AS AVG(contact_policy.SALES_PER_RESPONSE_LOW) COMMENT = '95% interval, low',
    contact_policy.avg_sales_per_response_high AS AVG(contact_policy.SALES_PER_RESPONSE_HIGH) COMMENT = '95% interval, high',
    contact_policy.cost_per_call_eur AS AVG(contact_policy.COST_PER_CONTACT_EUR) COMMENT = 'What a telemarketing call costs: the outsourcer''s cost per contact handled, EUR ex VAT',
    contact_policy.channel_consented_customers AS MAX(contact_policy.CONSENTED_CUSTOMERS) COMMENT = 'Active customers consenting to the channel at the end of the data; read one channel at a time',
    contact_policy.total_targets_suppressed AS SUM(contact_policy.TARGETS_SUPPRESSED) COMMENT = 'Targets not contacted after an earlier opt-out on the channel',

    contact_pressure.pressure_contacts AS SUM(contact_pressure.CONTACTS) COMMENT = 'Campaign contacts',
    contact_pressure.pressure_responses AS SUM(contact_pressure.RESPONSES) COMMENT = 'Responses to them',
    contact_pressure.pressure_opt_outs AS SUM(contact_pressure.OPT_OUTS) COMMENT = 'Consents withdrawn in reply',
    contact_pressure.pressure_response_rate AS SUM(contact_pressure.RESPONSES) / NULLIF(SUM(contact_pressure.CONTACTS), 0) COMMENT = 'Responses over contacts (a decimal)',
    contact_pressure.pressure_opt_out_rate AS SUM(contact_pressure.OPT_OUTS) / NULLIF(SUM(contact_pressure.CONTACTS), 0) COMMENT = 'Opt-outs over contacts (a decimal)'
  )
  COMMENT = 'The market we sell into: the sales calendar forecast, the price position against the rivals, what each marketing campaign did against the control group left out of it at random, the contact policy by channel and kind of campaign, and the Floco scorecard.'
  AI_SQL_GENERATION 'sales_days is by day and runs 60 days past the data: filter sales_days.sales_part (Previsão for the forecast, Teste for the back-test on November and December 2025) or sales_days.sales_day; use sales_days.sales_month, not months, for the months after the data. Compare the forecast with the baseline only on sales_part = ''Teste''. price_position has one row per rival offer at each month end: always filter one position_date (the latest is the last day of the data) or group by it; never sum offers over month ends. GAP is ours less theirs, so positive means we are dearer. campaign_uplift has one row per campaign and cut: always filter campaign_uplift.uplift_cut (''Total'' for the whole campaign, ''Perfil de consentimento'' for the consent profiles, which stand in for the channels) and never sum across cuts. The *_uplift metrics are targets less controls, so a negative avg_churn_uplift means the campaign kept customers; read intervals one campaign at a time, they do not add up. Responses are not sales: answer what a campaign sold with avg_offer_order_uplift or avg_any_order_uplift, never with responses or leads. campaign_uplift_months has one row per campaign and month after it began: filter one campaign. contact_policy has one row per channel and kind of campaign, contact_pressure one per kind, channel and the customer''s nth campaign contact; their rates are ratios of sums, so group them freely, but read the intervals and the per-response values one row at a time. Compare contact numbers within one kind of campaign: across kinds the response rate seems to rise with the count only because the customers contacted most are the retention campaigns''. floco_months counts Floco by the plan''s brand (the SnowTelco customers who moved to a Floco plan included), not by the brand a customer joined on; floco_customers is a month-end snapshot, so read one month at a time or group by month; revenue per customer is empty for the partial last month. Compare churn mobile with mobile: Floco has no minimum term and most SnowTelco bundles are in one. floco_wins has a Total row: filter floco_wins.wins_segment and never add the Total to the segments; floco_market_wins is an estimate, so quote floco_market_wins_low and floco_market_wins_high with it. Text values are in Portuguese, e.g. kind_of_day ''Sábado'', sales_event ''Black Friday'', offer_type ''Pacote 3P''. Return shares and rates as decimals.'
  AI_QUESTION_CATEGORIZATION 'This view covers the sales calendar forecast (new customers a day, Black Friday, phone launches, Christmas, back to school) and the price position against DIGI, MEO, NOS, Vodafone and their low-cost brands. It also covers what the marketing campaigns did against their control groups (customers kept, sales and revenue, by campaign and consent profile), the contact policy (opt-outs per response by channel and kind of campaign, contact fatigue, and which channel to use for which campaign) and the Floco scorecard (its base, its wins from other operators against the sales it diverted from SnowTelco, the operators it won from, its churn and revenue per customer against SnowTelco''s). Orders, channels, sellers, leads and campaign contacts are in SV_SALES; customers leaving to rivals in SV_CUSTOMER_BASE.'
  AI_VERIFIED_QUERIES (
    vq_sign_up_forecast AS (
      QUESTION 'How many new customers will sign up each week of the next two months?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT DATE_TRUNC(week, sales_day) AS week_start, SUM(sign_up_forecast) AS sign_up_forecast FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_MARKET_PLAN METRICS sales_days.sign_up_forecast DIMENSIONS sales_days.sales_day WHERE sales_days.sales_part = ''Previsão'') GROUP BY 1 ORDER BY 1'
    ),
    vq_sales_calendar_backtest AS (
      QUESTION 'How well did the sales calendar forecast November and December 2025, against the usual same-weekday rule?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_MARKET_PLAN METRICS sales_days.sign_ups, sales_days.test_run_forecast, sales_days.same_weekday_baseline, sales_days.test_error, sales_days.baseline_error DIMENSIONS sales_days.sales_month WHERE sales_days.sales_part = ''Teste'') ORDER BY sales_month'
    ),
    vq_price_gap_now AS (
      QUESTION 'How much dearer are we than each rival, by kind of offer, at the end of the data?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_MARKET_PLAN METRICS price_position.rival_offers, price_position.avg_price_gap_eur, price_position.min_price_gap_eur DIMENSIONS price_position.offer_type, price_position.competitor WHERE price_position.position_date = ''2026-11-23'') ORDER BY offer_type, competitor'
    ),
    vq_price_gap_trend AS (
      QUESTION 'How has our price gap to the rivals moved month by month?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_MARKET_PLAN METRICS price_position.rival_offers, price_position.avg_price_gap_eur DIMENSIONS months.month_label, price_position.is_low_cost) ORDER BY month_label, is_low_cost'
    ),

    vq_campaign_retention_uplift AS (
      QUESTION 'Did our retention campaigns keep customers, against the control groups left out at random?'
      VERIFIED_AT 1798243200
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_MARKET_PLAN METRICS campaign_uplift.uplift_targets, campaign_uplift.uplift_controls, campaign_uplift.uplift_target_churn, campaign_uplift.uplift_control_churn, campaign_uplift.avg_churn_uplift, campaign_uplift.avg_churn_uplift_low, campaign_uplift.avg_churn_uplift_high, campaign_uplift.total_customers_kept DIMENSIONS campaign_uplift.uplift_campaign_code, campaign_uplift.uplift_campaign, campaign_uplift.uplift_horizon_months WHERE campaign_uplift.uplift_cut = ''Total'' AND campaign_uplift.uplift_campaign_type = ''Retenção'') ORDER BY uplift_campaign_code'
    ),
    vq_campaign_sales_uplift AS (
      QUESTION 'Did our acquisition and upsell campaigns sell more than their control groups bought anyway?'
      VERIFIED_AT 1798243200
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_MARKET_PLAN METRICS campaign_uplift.uplift_response_rate, campaign_uplift.avg_offer_order_uplift, campaign_uplift.avg_offer_order_uplift_low, campaign_uplift.avg_offer_order_uplift_high, campaign_uplift.avg_any_order_uplift, campaign_uplift.avg_any_order_uplift_low, campaign_uplift.avg_any_order_uplift_high DIMENSIONS campaign_uplift.uplift_campaign_code, campaign_uplift.uplift_campaign, campaign_uplift.uplift_campaign_type WHERE campaign_uplift.uplift_cut = ''Total'' AND campaign_uplift.uplift_campaign_type <> ''Retenção'') ORDER BY uplift_campaign_code'
    ),

    vq_floco_base_and_churn AS (
      QUESTION 'How many customers does Floco have, and how fast do they leave compared with SnowTelco?'
      VERIFIED_AT 1798243200
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_MARKET_PLAN METRICS floco_months.floco_customers, floco_months.floco_churn_rate, floco_months.snowtelco_churn_rate, floco_months.floco_arpu, floco_months.snowtelco_arpu DIMENSIONS months.month_label, floco_months.floco_segment WHERE months.is_complete_month) ORDER BY month_label, floco_segment'
    ),
    vq_floco_market_wins AS (
      QUESTION 'How many of Floco''s sign-ups did it win from other operators, and how many would have joined SnowTelco anyway?'
      VERIFIED_AT 1798243200
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_MARKET_PLAN METRICS floco_wins.wins_floco_sign_ups, floco_wins.diverted_sign_ups, floco_wins.floco_market_wins, floco_wins.floco_market_wins_low, floco_wins.floco_market_wins_high, floco_wins.wins_movers DIMENSIONS floco_wins.wins_segment) ORDER BY wins_segment'
    ),

    vq_contact_opt_outs_per_response AS (
      QUESTION 'How many consents does each channel lose per campaign response, by kind of campaign, and which channels should we use?'
      VERIFIED_AT 1798243200
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_MARKET_PLAN METRICS contact_policy.policy_contacts, contact_policy.policy_responses, contact_policy.policy_opt_outs, contact_policy.policy_opt_outs_per_response, contact_policy.policy_responses_per_opt_out DIMENSIONS contact_policy.policy_campaign_type, contact_policy.policy_channel, contact_policy.policy_decision) ORDER BY policy_campaign_type, policy_channel'
    ),
    vq_contact_fatigue AS (
      QUESTION 'Do customers opt out more often after their third or fourth campaign message?'
      VERIFIED_AT 1798243200
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_MARKET_PLAN METRICS contact_pressure.pressure_contacts, contact_pressure.pressure_opt_out_rate, contact_pressure.pressure_response_rate DIMENSIONS contact_pressure.pressure_channel, contact_pressure.contact_nth WHERE contact_pressure.pressure_campaign_type = ''Upsell'') ORDER BY pressure_channel, contact_nth'
    )
  )
  WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES')
  COPY GRANTS;
