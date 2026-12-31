-- =============================================================================
-- SV_NEXT_BEST_ACTION: SnowTelco's next best action for every active customer, on the SID-compliant model, for
-- Cortex Analyst and BI. For each customer active at the end of the data, the actions the rules allow
-- in order, rank 1 being the next best action: answer a complaint or follow up a fault, offer a
-- payment plan for a bill in dunning, retain (a renewal as the commitment ends, a contact for the
-- tenth most likely to leave), make an offer (the next plan up, mobile with fixed service, a TV pack,
-- a plan for a prepaid card), propose the direct debit or invite to the App Snow; with the offering,
-- the channel the customer consented to, why it may wait, the facts it rests on and its expected
-- value. Also the churn model's risk for every customer who allows profiling, how it ranked the
-- customers of its test months, and how much it leans on each feature.
--
-- A snapshot: decisions, churn scores, the model and its features relate to the last month of the
-- data; the model's test rows to July and August 2026. Every table reaches months by one path only:
-- a table keyed by its reference to customers would be one-to-one with them, and a second path, so
-- the churn scores are keyed by month and customer. CREATE OR REPLACE ... COPY GRANTS keeps the
-- grants across runs (CREATE OR ALTER cannot set the SID tags on the logical tables).
-- =============================================================================
CREATE OR REPLACE SEMANTIC VIEW SID_ANALYTICS.SEMANTIC.SV_NEXT_BEST_ACTION
  TABLES (
    months AS SID_ANALYTICS.SEMANTIC.DIM_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('calendar', 'period', 'mês', 'período')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Reporting months (October 2024 onwards). Decisions, churn scores and the model belong to the last month of the data (November 2026, to the 23rd); the churn model''s test rows to July and August 2026.',
    customers AS SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER PRIMARY KEY (CUSTOMER_ID)
      WITH SYNONYMS ('clientes', 'customer accounts')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerPartyRoles, Party')
      COMMENT = 'SID Customer party roles with segment, market, party type (person or organisation), brand and address.',
    actions AS SID_ANALYTICS.SEMANTIC.DIM_NBA_ACTION PRIMARY KEY (ACTION_CODE)
      WITH SYNONYMS ('actions', 'treatments', 'ações')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES')
      COMMENT = 'The actions: family (service, billing, retention, offer, digital), order of precedence, whether they are marketing and need profiling consent, their channels and estimated acceptance.',
    offerings AS SID_ANALYTICS.SEMANTIC.DIM_OFFERING PRIMARY KEY (OFFERING_ID)
      WITH SYNONYMS ('plans', 'tariffs', 'products', 'tarifários', 'ofertas', 'pacotes')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'ProductOfferingSpecification')
      COMMENT = 'SID ProductOfferingSpecifications: the plans, bundles and packs proposed, with brand, offer type and list price.',
    decisions AS SID_ANALYTICS.SEMANTIC.FCT_NEXT_BEST_ACTION PRIMARY KEY (CUSTOMER_ID, ACTION_CODE)
      WITH SYNONYMS ('next best action', 'next best offer', 'NBA', 'NBO', 'recommendations', 'próxima melhor ação')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES')
      COMMENT = 'For every customer active at the end of the data, each action its rules allow, in order (rank 1 is the next best action), with the offering, channel, why it waits, the facts it rests on, its expected value and the churn risk.',
    churn_scores AS SID_ANALYTICS.SEMANTIC.FCT_CHURN_SCORE PRIMARY KEY (MONTH_START, CUSTOMER_ID)
      WITH SYNONYMS ('churn risk', 'churn scores', 'propensity to leave', 'risco de abandono')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER')
      COMMENT = 'Churn risk of every active customer who allows profiling (large companies and public bodies aside), at the end of the data: the model''s score, its decile and the probability of leaving in the next two months.',
    churn_test AS SID_ANALYTICS.SEMANTIC.FCT_CHURN_TEST PRIMARY KEY (CUSTOMER_ID, MONTH_START)
      WITH SYNONYMS ('model test', 'hold-out', 'backtest')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER')
      COMMENT = 'The churn model''s test rows (customer-months of July and August 2026, customers who allow profiling): each customer''s risk decile and whether they left in the two following months.',
    model_info AS SID_ANALYTICS.SEMANTIC.NBA_MODEL_INFO PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('churn model', 'model quality')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'One row: what the churn model learned from and how it did on the test months (area under the ROC curve, the tenth most at risk''s share of leavers, lift).',
    model_features AS SID_ANALYTICS.SEMANTIC.NBA_MODEL_FEATURE PRIMARY KEY (FEATURE)
      WITH SYNONYMS ('feature importance', 'churn drivers', 'what drives churn')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'How much the churn model leans on each feature (shares adding up to 1).',
    churn_explained AS SID_ANALYTICS.SEMANTIC.FCT_CHURN_EXPLAINED PRIMARY KEY (MONTH_START, CUSTOMER_ID)
      WITH SYNONYMS ('explained churn risk', 'churn explained', 'why customers may leave')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER')
      COMMENT = 'The explained churn model''s risk for every active customer who allows profiling, at the end of the data: probability, decile, how far their odds are from the average customer''s, and the reason that moves them most.',
    churn_reasons AS SID_ANALYTICS.SEMANTIC.FCT_CHURN_REASON PRIMARY KEY (MONTH_START, CUSTOMER_ID, REASON_RANK)
      WITH SYNONYMS ('churn reasons', 'reasons to leave', 'Shapley values', 'SHAP')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER')
      COMMENT = 'Each scored customer''s reasons: the six features that move their odds of leaving most, with their value and factor, and the rest together; the factors multiply from the average customer''s odds to theirs.',
    churn_explained_test AS SID_ANALYTICS.SEMANTIC.FCT_CHURN_EXPLAINED_TEST PRIMARY KEY (CUSTOMER_ID, MONTH_START)
      WITH SYNONYMS ('explained model test', 'model comparison')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER')
      COMMENT = 'The test months (July and August 2026) scored by the explained model, the current model and the ceiling (the data generator''s own odds), with who left.',
    explained_info AS SID_ANALYTICS.SEMANTIC.CHURN_EXPLAINED_INFO PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('explained churn model', 'XGBoost model', 'Model Registry')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'One row: the explained churn model in the Model Registry, what it learned from, and how it did on the test months against the current model and the ceiling.',
    churn_drivers AS SID_ANALYTICS.SEMANTIC.FCT_CHURN_DRIVER PRIMARY KEY (FEATURE)
      WITH SYNONYMS ('what the explained model weighs', 'mean absolute Shapley value')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'What the explained churn model weighs, feature by feature (shares of the mean absolute Shapley value adding up to 1), with the data generator''s rule each feature carries.',
    churn_gain AS SID_ANALYTICS.SEMANTIC.FCT_CHURN_GAIN PRIMARY KEY (MODEL, PCT_CONTACTED)
      WITH SYNONYMS ('gain curve', 'cumulative gains')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Gain curves on the test months: of the leavers, the share each model finds among the share of customers it ranks most at risk.',
    churn_rules AS SID_ANALYTICS.SEMANTIC.FCT_CHURN_RULE_CHECK PRIMARY KEY (RULE)
      WITH SYNONYMS ('generator rules', 'did the model learn the rules')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'The data generator''s churn rules against the factors in the data and the ones the explained model learned, in matched groups, with why they differ.',
    churn_shap_sample AS SID_ANALYTICS.SEMANTIC.FCT_CHURN_SHAP_SAMPLE PRIMARY KEY (SAMPLE_ROW, FEATURE)
      WITH SYNONYMS ('beeswarm')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'A seeded sample of 1,500 test rows: the Shapley value of each of the 12 features the explained model weighs most, and where the row''s value sits.'
  )
  RELATIONSHIPS (
    decisions_to_months AS decisions (MONTH_START) REFERENCES months,
    decisions_to_customers AS decisions (CUSTOMER_ID) REFERENCES customers,
    decisions_to_actions AS decisions (ACTION_CODE) REFERENCES actions,
    decisions_to_offerings AS decisions (OFFERING_ID) REFERENCES offerings,
    churn_scores_to_months AS churn_scores (MONTH_START) REFERENCES months,
    churn_scores_to_customers AS churn_scores (CUSTOMER_ID) REFERENCES customers,
    churn_test_to_months AS churn_test (MONTH_START) REFERENCES months,
    churn_test_to_customers AS churn_test (CUSTOMER_ID) REFERENCES customers,
    model_info_to_months AS model_info (MONTH_START) REFERENCES months,
    model_features_to_months AS model_features (MONTH_START) REFERENCES months,
    churn_explained_to_months AS churn_explained (MONTH_START) REFERENCES months,
    churn_explained_to_customers AS churn_explained (CUSTOMER_ID) REFERENCES customers,
    churn_reasons_to_explained AS churn_reasons (MONTH_START, CUSTOMER_ID) REFERENCES churn_explained,
    churn_explained_test_to_months AS churn_explained_test (MONTH_START) REFERENCES months,
    churn_explained_test_to_customers AS churn_explained_test (CUSTOMER_ID) REFERENCES customers,
    explained_info_to_months AS explained_info (MONTH_START) REFERENCES months
  )
  DIMENSIONS (
    months.month AS months.MONTH_START WITH SYNONYMS ('month start', 'mês') COMMENT = 'First day of the month',
    months.month_label AS months.MONTH_LABEL COMMENT = 'Month as YYYY-MM',
    months.year AS months.YEAR WITH SYNONYMS ('ano'),

    customers.customer_number AS customers.CUSTOMER_NUMBER COMMENT = 'Customer number',
    customers.segment AS customers.SEGMENT WITH SYNONYMS ('customer segment', 'segmento')
      COMMENT = 'Residencial - pacotes fixos, Residencial - móvel pós-pago, Residencial - pré-pago, Empresários em nome individual e micro empresas, Pequenas e médias empresas, Grandes empresas, Setor público',
    customers.segment_code AS customers.SEGMENT_CODE COMMENT = 'RES_BUNDLE, RES_MOBILE, RES_PREPAID, SOHO, SME, CORP or PUB',
    customers.market AS customers.MARKET WITH SYNONYMS ('mercado') COMMENT = 'Residencial or Empresarial',
    customers.customer_brand AS customers.BRAND WITH SYNONYMS ('brand', 'marca') COMMENT = 'SnowTelco or Floco',
    customers.customer_district AS customers.DISTRICT WITH SYNONYMS ('distrito do cliente') COMMENT = 'District of the customer''s address',

    actions.action_name AS actions.ACTION WITH SYNONYMS ('action', 'ação', 'what to do')
      COMMENT = 'Responder à reclamação, Acompanhar a avaria, Propor um plano de pagamento, Contactar para reter, Renovar a fidelização com vantagem, Passar ao tarifário seguinte, Juntar o móvel, Juntar um pacote de televisão, Passar do cartão a um tarifário, Propor o débito direto, Convidar para a App Snow or Sem ação',
    actions.action_family AS actions.FAMILY WITH SYNONYMS ('kind of action', 'família')
      COMMENT = 'Serviço (service), Faturação (billing), Retenção (retention), Oferta (an offer), Digital or Sem ação (no action)',
    actions.priority_group AS actions.PRIORITY_GROUP COMMENT = 'Order of precedence: 1 a complaint, 2 a fault, 3 a bill in dunning, 4 retention, 5 offers, 6 the direct debit, 7 the App Snow, 9 Sem ação',
    actions.is_marketing_action AS actions.IS_MARKETING COMMENT = 'TRUE for a marketing contact: it needs the channel''s consent and can be held back',
    actions.needs_profiling AS actions.NEEDS_PROFILING COMMENT = 'TRUE when chosen from a churn score, usage or top-ups: only for customers who allow profiling',
    actions.acceptance_rate AS actions.ACCEPTANCE_RATE COMMENT = 'Share expected to take it up: 0.03 for offers, 0.40 for a renewal, 0.25 kept by a retention contact (est.)',
    actions.action_description AS actions.DESCRIPTION COMMENT = 'When the action applies and what it proposes',

    offerings.offering_name AS offerings.OFFERING WITH SYNONYMS ('offer', 'plan proposed', 'oferta')
      COMMENT = 'Offering proposed, e.g. Snow Móvel 30 GB, Snow Casa 4P 500 Mb, Snow 5 Max, Pacote Cinema',
    offerings.offering_code AS offerings.OFFERING_CODE COMMENT = 'Offering code, e.g. SC_MOV30',
    offerings.offering_price AS offerings.MONTHLY_PRICE_NET_EUR COMMENT = 'Monthly list price of the offering, EUR excluding VAT',

    decisions.action_code AS decisions.ACTION_CODE
      COMMENT = 'COMPLAINT_REPLY, SERVICE_FOLLOW_UP, PAYMENT_PLAN, RETENTION, RENEWAL, RIGHT_SIZE, CONVERGENCE, TV_PACK, PREPAID_TO_PLAN, DIRECT_DEBIT, APP_INVITE or NO_ACTION',
    decisions.action_rank AS decisions.ACTION_RANK COMMENT = 'Place among the customer''s actions: 1 is the next best action',
    decisions.is_best_action AS decisions.IS_BEST WITH SYNONYMS ('next best action', 'rank 1') COMMENT = 'TRUE for each customer''s next best action',
    decisions.is_contact_now AS decisions.IS_CONTACT_NOW WITH SYNONYMS ('act now', 'to contact') COMMENT = 'TRUE for a next best action that can be taken now',
    decisions.channel AS decisions.CHANNEL WITH SYNONYMS ('contact channel', 'canal')
      COMMENT = 'Telemarketing, E-mail or SMS for marketing (the first of the action''s channels the customer consented to), Contacto de serviço for service and billing; NULL when the customer consented to none of the action''s channels',
    decisions.hold_reason AS decisions.HOLD_REASON WITH SYNONYMS ('why held back', 'suppression', 'motivo de espera')
      COMMENT = 'Why a marketing action waits: Sem consentimento de marketing, Reclamação por responder, Avaria por resolver, Fatura em cobrança or Contactado há menos de 30 dias; for Sem ação, Gerido pelo gestor de cliente or Nada a propor',
    decisions.is_held_back AS decisions.HOLD_REASON IS NOT NULL AND decisions.ACTION_CODE <> 'NO_ACTION' COMMENT = 'TRUE for a marketing action that waits',
    decisions.reasons AS decisions.REASONS WITH SYNONYMS ('why', 'reason codes', 'motivos')
      COMMENT = 'Facts the action rests on, as codes separated by '', '': OPEN_COMPLAINT, OPEN_TICKET, NETWORK_FAULT, BILL_IN_DUNNING, PAID_LATE, COMMITMENT_ENDS, HIGH_CHURN_RISK, OUT_OF_COMMITMENT, OVER_ALLOWANCE, BUYS_DATA_PACKS, NO_MOBILE_LINE, TV_WITHOUT_PACK, STEADY_TOP_UPS, NO_APP_ACCOUNT, ACCOUNT_MANAGED, NOTHING_TO_PROPOSE',
    decisions.consent_basis AS decisions.CONSENT_BASIS COMMENT = 'Contrato (service and billing), Consentimento de marketing, or Consentimento de marketing e de perfis',
    decisions.decision_churn_decile AS decisions.CHURN_DECILE COMMENT = 'The customer''s churn risk decile, 1 to 10; NULL when not scored',
    decisions.commitment_end_date AS decisions.COMMITMENT_END_DATE COMMENT = 'First day out of commitment of the customer''s nearest contract in force',
    decisions.snapshot_date AS decisions.SNAPSHOT_DATE COMMENT = 'Day the decision describes: the end of the data (23 November 2026)',
    decisions.valid_until AS decisions.VALID_UNTIL COMMENT = 'Last day the decision holds: 30 days after the end of the data',

    churn_scores.churn_decile AS churn_scores.CHURN_DECILE WITH SYNONYMS ('risk decile', 'decil de risco')
      COMMENT = 'Churn risk decile by the test months'' bands: 1 (least likely to leave) to 10 (most likely)',
    churn_test.test_decile AS churn_test.CHURN_DECILE COMMENT = 'Risk decile among the test rows, 1 (least likely to leave) to 10',
    churn_test.left_within_two_months AS churn_test.IS_CHURNED_NEXT_2M COMMENT = 'TRUE when the customer left in either of the two months after the test month',
    model_features.feature AS model_features.FEATURE WITH SYNONYMS ('driver', 'variable')
      COMMENT = 'Feature of the churn model, e.g. CREDIT_SCORE, TENURE_MONTHS, REVENUE_3M_EUR, HOME_CELL_CUSTOMERS (customers in the 36 km² H3 cell: how urban the area is), MONTHS_TO_COMMITMENT_END',
    model_features.feature_rank AS model_features.FEATURE_RANK COMMENT = 'Rank by importance, 1 the most',
    churn_explained.explained_decile AS churn_explained.CHURN_DECILE COMMENT = 'The explained model''s risk decile by the test months'' bands: 1 (least likely to leave) to 10',
    churn_explained.explained_top_reason AS churn_explained.TOP_REASON WITH SYNONYMS ('main reason')
      COMMENT = 'The feature that moves the customer''s odds of leaving most, either way (a column of FCT_NBA_FEATURE)',
    churn_explained.explained_current_decile AS churn_explained.CURRENT_DECILE COMMENT = 'The current model''s decile for the customer',
    churn_reasons.reason_rank AS churn_reasons.REASON_RANK COMMENT = '1 to 6 by how much the feature moves the odds; 7 for the other features together',
    churn_reasons.reason_feature AS churn_reasons.FEATURE WITH SYNONYMS ('reason') COMMENT = 'Feature (a column of FCT_NBA_FEATURE), or OTHER for the rest together',
    churn_reasons.reason_value AS churn_reasons.VALUE_TEXT COMMENT = 'The customer''s value of the feature, as FCT_NBA_FEATURE holds it',
    churn_reasons.reason_raises_risk AS churn_reasons.FACTOR >= 1 COMMENT = 'TRUE for a reason that raises the customer''s odds of leaving (a factor of 1 or more)',
    churn_explained_test.explained_test_decile AS churn_explained_test.DECILE COMMENT = 'The explained model''s decile among the test rows, 1 to 10',
    churn_explained_test.ceiling_test_decile AS churn_explained_test.CEILING_DECILE COMMENT = 'The ceiling''s decile among the test rows, 1 to 10',
    churn_explained_test.explained_test_left AS churn_explained_test.IS_CHURNED_NEXT_2M COMMENT = 'TRUE when the customer left in either of the two months after the test month',
    explained_info.explained_model_name AS explained_info.MODEL_NAME COMMENT = 'The model in the Model Registry: SID_ANALYTICS.SEMANTIC.CHURN_EXPLAINED_MODEL',
    explained_info.explained_model_version AS explained_info.MODEL_VERSION COMMENT = 'Its version',
    churn_drivers.driver_feature AS churn_drivers.FEATURE WITH SYNONYMS ('driver') COMMENT = 'Feature (a column of FCT_NBA_FEATURE)',
    churn_drivers.driver_rank AS churn_drivers.DRIVER_RANK COMMENT = 'Rank by mean absolute Shapley value, 1 the most',
    churn_drivers.driver_generator_rule AS churn_drivers.GENERATOR_RULE COMMENT = 'The data generator''s rule the feature carries or stands for; NULL when the generator did not use it',
    churn_gain.gain_model AS churn_gain.MODEL COMMENT = 'Modelo explicado (the explained model), Modelo atual (the current model) or Teto (the ceiling)',
    churn_gain.gain_pct_contacted AS churn_gain.PCT_CONTACTED COMMENT = 'Share of the test customers ranked most at risk, %',
    churn_rules.rule_order AS churn_rules.RULE_ORDER COMMENT = 'Order on the page',
    churn_rules.rule_name AS churn_rules.RULE COMMENT = 'The rule: Em fidelização, Marca Floco, Pré-pago or Pacotes fixos',
    churn_rules.rule_group_a AS churn_rules.GROUP_A COMMENT = 'The group the factor applies to',
    churn_rules.rule_group_b AS churn_rules.GROUP_B COMMENT = 'The group it is compared with',
    churn_rules.rule_matched_on AS churn_rules.MATCHED_ON COMMENT = 'What the two groups are matched on',
    churn_rules.rule_why AS churn_rules.WHY_THEY_DIFFER COMMENT = 'Why the data''s factor differs from the generator''s',
    churn_shap_sample.shap_sample_row AS churn_shap_sample.SAMPLE_ROW COMMENT = 'Row of the sample, 1 to 1,500',
    churn_shap_sample.shap_feature AS churn_shap_sample.FEATURE COMMENT = 'Feature',
    churn_shap_sample.shap_driver_rank AS churn_shap_sample.DRIVER_RANK COMMENT = 'Its rank in churn_drivers'
  )
  METRICS (
    decisions.customers_decided AS COUNT_IF(decisions.IS_BEST) WITH SYNONYMS ('customers', 'next best actions')
      COMMENT = 'Customers with a next best action: every customer active at the end of the data, once',
    decisions.best_action_customers AS COUNT_IF(decisions.IS_BEST AND decisions.ACTION_CODE <> 'NO_ACTION')
      COMMENT = 'Customers whose next best action is an action, not Sem ação',
    decisions.contact_now_customers AS COUNT_IF(decisions.IS_CONTACT_NOW) WITH SYNONYMS ('customers to contact', 'contact now')
      COMMENT = 'Customers whose next best action can be taken now',
    decisions.held_back_customers AS COUNT_IF(decisions.IS_BEST AND decisions.HOLD_REASON IS NOT NULL AND decisions.ACTION_CODE <> 'NO_ACTION')
      WITH SYNONYMS ('suppressed customers') COMMENT = 'Customers whose next best action is a marketing action that waits',
    decisions.no_action_customers AS COUNT_IF(decisions.IS_BEST AND decisions.ACTION_CODE = 'NO_ACTION')
      COMMENT = 'Customers with nothing to propose, or looked after by an account manager',
    decisions.held_actions AS COUNT_IF(decisions.HOLD_REASON IS NOT NULL AND decisions.ACTION_CODE <> 'NO_ACTION')
      COMMENT = 'Marketing actions that wait, every rank (a complaint, fault or dunning case ranks its own action first and holds the marketing ones back)',
    decisions.customers_with_held_action AS COUNT(DISTINCT IFF(decisions.HOLD_REASON IS NOT NULL AND decisions.ACTION_CODE <> 'NO_ACTION', decisions.CUSTOMER_ID, NULL))
      COMMENT = 'Customers with at least one marketing action that waits',
    decisions.contact_now_share AS COUNT_IF(decisions.IS_CONTACT_NOW) / NULLIF(COUNT_IF(decisions.IS_BEST), 0)
      COMMENT = 'Share of active customers whose next best action can be taken now, as a decimal',
    decisions.eligible_actions AS COUNT(decisions.ACTION_CODE) COMMENT = 'Actions the rules allow, every rank (a customer has one or more)',
    decisions.expected_value_now AS SUM(IFF(decisions.IS_CONTACT_NOW, decisions.EXPECTED_VALUE_EUR, 0)) WITH SYNONYMS ('expected value', 'valor esperado')
      COMMENT = 'Expected value over 24 months of the next best actions to take now (offers and retention), EUR excluding VAT',
    decisions.avg_expected_value_now AS AVG(IFF(decisions.IS_CONTACT_NOW, decisions.EXPECTED_VALUE_EUR, NULL))
      COMMENT = 'Mean expected value of an offer or retention action to take now, EUR excluding VAT',
    decisions.revenue_change_if_accepted AS SUM(IFF(decisions.IS_CONTACT_NOW, decisions.REVENUE_CHANGE_EUR, 0))
      COMMENT = 'Monthly revenue change if every offer to make now were taken, EUR excluding VAT: a ceiling, as about 3% are expected to accept',
    decisions.avg_decision_churn_probability AS AVG(IFF(decisions.IS_BEST, decisions.CHURN_PROBABILITY, NULL))
      COMMENT = 'Mean probability of leaving in the next two months, over the customers scored',

    churn_scores.scored_customers AS COUNT(churn_scores.CUSTOMER_ID) COMMENT = 'Active customers scored for churn (those who allow profiling)',
    churn_scores.avg_churn_probability AS AVG(churn_scores.CHURN_PROBABILITY) WITH SYNONYMS ('churn risk', 'propensity')
      COMMENT = 'Mean probability of leaving in the next two months, as a decimal',
    churn_scores.expected_leavers AS SUM(churn_scores.CHURN_PROBABILITY) COMMENT = 'Scored customers expected to leave in the next two months',

    churn_test.test_rows AS COUNT(churn_test.CUSTOMER_ID) COMMENT = 'Customer-months the model was tested on',
    churn_test.test_leavers AS COUNT_IF(churn_test.IS_CHURNED_NEXT_2M) COMMENT = 'Of those, customers who left in the two following months',
    churn_test.test_churn_rate AS COUNT_IF(churn_test.IS_CHURNED_NEXT_2M) / NULLIF(COUNT(churn_test.CUSTOMER_ID), 0)
      COMMENT = 'Share of the test rows who left within two months, as a decimal',

    model_info.model_auc AS MAX(model_info.TEST_AUC) WITH SYNONYMS ('AUC', 'model accuracy')
      COMMENT = 'Area under the ROC curve on the test months: 0.5 is chance, 1 a perfect ranking',
    model_info.top_decile_lift AS MAX(model_info.TOP_DECILE_LIFT) WITH SYNONYMS ('lift')
      COMMENT = 'Share of leavers among the test months'' tenth most at risk over the share among all',
    model_info.top_decile_churn_rate AS MAX(model_info.TOP_DECILE_CHURN_RATE) COMMENT = 'Share who left within two months among the test months'' tenth most at risk, as a decimal',
    model_info.model_training_rows AS MAX(model_info.TRAINING_ROWS) COMMENT = 'Customer-months the model learned from',

    model_features.feature_importance AS SUM(model_features.IMPORTANCE) COMMENT = 'Share of the model''s splits on the feature (all features add up to 1)',

    churn_explained.explained_customers AS COUNT(churn_explained.CUSTOMER_ID) COMMENT = 'Active customers the explained model scored (those who allow profiling)',
    churn_explained.explained_avg_probability AS AVG(churn_explained.PROBABILITY) COMMENT = 'Mean probability of leaving in the next two months, explained model, as a decimal',
    churn_explained.explained_expected_leavers AS SUM(churn_explained.PROBABILITY) COMMENT = 'Scored customers expected to leave in the next two months, explained model',
    churn_explained.explained_avg_odds_factor AS AVG(churn_explained.ODDS_FACTOR) COMMENT = 'Mean of the customers'' odds of leaving over the average customer''s',
    churn_reasons.reason_customers AS COUNT(DISTINCT churn_reasons.CUSTOMER_ID) COMMENT = 'Customers with the reason (filter reason_rank = 1 for their main reason)',
    churn_reasons.reason_factor AS EXP(SUM(churn_reasons.CONTRIBUTION)) COMMENT = 'The factor on the odds of leaving of the reasons selected (one customer''s factors multiply)',
    churn_reasons.avg_reason_factor AS EXP(AVG(churn_reasons.CONTRIBUTION)) COMMENT = 'The typical factor of a reason across customers (e to the mean Shapley value)',
    churn_explained_test.explained_test_rows AS COUNT(churn_explained_test.CUSTOMER_ID) COMMENT = 'Test customer-months',
    churn_explained_test.explained_test_leavers AS COUNT_IF(churn_explained_test.IS_CHURNED_NEXT_2M) COMMENT = 'Of those, customers who left within two months',
    churn_explained_test.explained_test_churn_rate AS COUNT_IF(churn_explained_test.IS_CHURNED_NEXT_2M) / NULLIF(COUNT(churn_explained_test.CUSTOMER_ID), 0)
      COMMENT = 'Share who left within two months, as a decimal (by a decile, how well that model ranks)',
    explained_info.explained_auc AS MAX(explained_info.TEST_AUC) COMMENT = 'The explained model''s area under the ROC curve on the test months',
    explained_info.current_model_auc AS MAX(explained_info.CURRENT_TEST_AUC) COMMENT = 'The current model''s, on the same rows',
    explained_info.ceiling_auc AS MAX(explained_info.CEILING_TEST_AUC) COMMENT = 'The ceiling''s: the data generator''s own odds, which no model can reach',
    explained_info.explained_lift AS MAX(explained_info.TOP_DECILE_LIFT) COMMENT = 'The explained model''s top-decile lift on the test months',
    explained_info.current_model_lift AS MAX(explained_info.CURRENT_TOP_DECILE_LIFT) COMMENT = 'The current model''s',
    explained_info.ceiling_lift AS MAX(explained_info.CEILING_TOP_DECILE_LIFT) COMMENT = 'The ceiling''s',
    explained_info.explained_base_probability AS MAX(explained_info.BASE_PROBABILITY) COMMENT = 'The average customer''s probability of leaving within two months, where every explanation starts',
    explained_info.explained_trees AS MAX(explained_info.TREES) COMMENT = 'Trees in the explained model',
    explained_info.explanation_gap AS MAX(explained_info.MAX_EXPLANATION_GAP) COMMENT = 'Largest gap between a score and its explanation: about 0 when the explanations add up',
    churn_drivers.driver_share AS SUM(churn_drivers.SHARE) COMMENT = 'The feature''s share of the mean absolute Shapley values (all add up to 1)',
    churn_drivers.driver_factor_up AS MAX(churn_drivers.MEAN_FACTOR_UP) COMMENT = 'Mean factor on the odds where the feature raises the risk',
    churn_drivers.driver_factor_down AS MAX(churn_drivers.MEAN_FACTOR_DOWN) COMMENT = 'Mean factor where it lowers the risk',
    churn_gain.gain_pct_leavers AS MAX(churn_gain.PCT_LEAVERS) COMMENT = 'Share of the test months'' leavers found, %',
    churn_rules.rule_generator_factor AS MAX(churn_rules.GENERATOR_FACTOR) COMMENT = 'The factor the data generator applied',
    churn_rules.rule_observed_factor AS MAX(churn_rules.OBSERVED_FACTOR) COMMENT = 'The factor in the data, matched',
    churn_rules.rule_model_factor AS MAX(churn_rules.MODEL_FACTOR) COMMENT = 'The factor the explained model learned, matched the same way',
    churn_rules.rule_rows AS SUM(churn_rules.ROWS_A + churn_rules.ROWS_B) COMMENT = 'Labelled rows compared',
    churn_shap_sample.shap_contribution AS SUM(churn_shap_sample.CONTRIBUTION) COMMENT = 'Shapley value, log-odds',
    churn_shap_sample.shap_value_rank AS MAX(churn_shap_sample.VALUE_RANK) COMMENT = 'Where the row''s value sits among the sample''s: 0 the lowest, 1 the highest'
  )
  COMMENT = 'SnowTelco next best action on a SID-compliant model: for every customer active at the end of the data, the actions SnowTelco''s rules allow, in order, with the one to take now, its offering, channel, consent, reasons and expected value; the churn risk of the customers who allow profiling, from a gradient-boosting model, with its test and the features it weighs.'
  AI_SQL_GENERATION 'The explained churn model is a second churn model on the same features and rows (XGBoost in the Model Registry, SID_ANALYTICS.SEMANTIC.CHURN_EXPLAINED_MODEL): churn_explained has its risk for each scored customer and churn_reasons each customer''s reasons, the factors on the odds of leaving that take the average customer''s odds (explained_base_probability) to theirs; one customer''s reasons multiply (reason_factor over all their reason ranks is their odds over the average). explained_info compares it with the current model and with the ceiling, the data generator''s own odds; churn_explained_test has the test rows by both models'' deciles. churn_drivers, churn_gain, churn_rules and churn_shap_sample relate to nothing: query them on their own, with no month filter. Feature names are FCT_NBA_FEATURE''s columns (e.g. MAIN_OFFERING_CODE, MONTHS_TO_COMMITMENT_END, UNPAID_PAST_DUE). A snapshot at the end of the data (23 November 2026): decisions, churn_scores, model_info and model_features belong to months.month ''2026-11-01'' (a partial month: do not filter on complete months); churn_test holds the model''s test months, July and August 2026. Count customers with the decisions metrics, which read each customer''s next best action (rank 1) once: customers_decided by actions.action_name gives the mix of next best actions; eligible_actions counts every action the rules allow, all ranks. Next best actions are ranked with what can be done now first, so a complaint, fault or dunning case puts its own action at rank 1 and holds the customer''s marketing actions back below it: ask held_actions by hold_reason for why marketing waits, held_back_customers for next best actions that wait (only for want of consent at the end of the data, as no campaign contacted anyone in its last 30 days). To list one customer''s actions, filter customers.customer_number and order by decisions.action_rank. Text values are in Portuguese: action_family ''Serviço'', ''Faturação'', ''Retenção'', ''Oferta'', ''Digital'' or ''Sem ação''; channel ''Telemarketing'', ''E-mail'', ''SMS'' or ''Contacto de serviço''; hold_reason ''Sem consentimento de marketing'', ''Reclamação por responder'', ''Avaria por resolver'', ''Fatura em cobrança'' or ''Contactado há menos de 30 dias'' (for Sem ação: ''Gerido pelo gestor de cliente'' or ''Nada a propor''); action_code and reasons are English codes. Churn probabilities are for the next two months and exist only for customers who allow profiling (about 39% of active customers), large companies and public bodies aside; scored deciles follow the test months'' bands, so they are not equal in size. Expected values are over 24 months from acceptance rates that are the data''s averages (3% for offers, SnowTelco''s upsell campaign response; 40% renewals, the retention offers'' acceptance; 25% retention, est.), not learned per customer: the data''s campaigns have control groups to measure their uplift, but the model''s choice of customers cannot show uplift. A next plan up can have a negative expected value when it costs less than the data packs a customer buys. Large companies and public bodies get Sem ação (account managers decide).'
  AI_QUESTION_CATEGORIZATION 'This view covers the next best action (and next best offer) for every active customer: which action to take, when it must wait and why, which channel and offering, and its expected value; and churn risk (propensity to leave in the next two months) for the customers who allow profiling, with how the churn model did and what it weighs, and an explained churn model with each customer''s reasons to leave (Shapley values), compared with the current model, a ceiling and the data generator''s rules. Churn as it happened (customers who left, by reason and month) is in SV_CUSTOMER_BASE; campaign contacts and responses in SV_SALES; consents over time in SV_RISK; trouble tickets and complaints in SV_CARE; bills and dunning in SV_REVENUE.'
  AI_VERIFIED_QUERIES (
    vq_explained_vs_current AS (
      QUESTION 'How does the explained churn model compare with the current one, and with the best any model could do?'
      VERIFIED_AT 1796688000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NEXT_BEST_ACTION METRICS explained_info.explained_auc, explained_info.current_model_auc, explained_info.ceiling_auc, explained_info.explained_lift, explained_info.current_model_lift, explained_info.ceiling_lift)'
    ),
    vq_customer_reasons AS (
      QUESTION 'Why may customer 100001962 leave?'
      VERIFIED_AT 1796688000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NEXT_BEST_ACTION METRICS churn_reasons.reason_factor DIMENSIONS churn_reasons.reason_rank, churn_reasons.reason_feature, churn_reasons.reason_value WHERE customers.customer_number = ''100001962'') ORDER BY reason_rank'
    ),
    vq_best_action_mix AS (
      QUESTION 'What is the next best action for our active customers, and how many can we contact now?'
      VERIFIED_AT 1796428800
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NEXT_BEST_ACTION METRICS decisions.customers_decided, decisions.contact_now_customers, decisions.expected_value_now DIMENSIONS actions.action_family, actions.action_name) ORDER BY customers_decided DESC'
    ),
    vq_held_back AS (
      QUESTION 'Why do marketing actions have to wait, and for how many customers?'
      VERIFIED_AT 1796428800
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NEXT_BEST_ACTION METRICS decisions.held_actions, decisions.customers_with_held_action, decisions.held_back_customers DIMENSIONS decisions.hold_reason WHERE decisions.is_held_back = TRUE) ORDER BY held_actions DESC'
    ),
    vq_contact_channels AS (
      QUESTION 'Through which channels would we contact the customers whose next best action can be taken now?'
      VERIFIED_AT 1796428800
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NEXT_BEST_ACTION METRICS decisions.contact_now_customers DIMENSIONS decisions.channel, actions.action_family WHERE decisions.is_contact_now = TRUE) ORDER BY contact_now_customers DESC'
    ),
    vq_offers_now AS (
      QUESTION 'Which offers should we make now, and what are they worth?'
      VERIFIED_AT 1796428800
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NEXT_BEST_ACTION METRICS decisions.contact_now_customers, decisions.expected_value_now, decisions.revenue_change_if_accepted DIMENSIONS actions.action_name, offerings.offering_name WHERE decisions.is_contact_now = TRUE AND actions.action_family = ''Oferta'') ORDER BY expected_value_now DESC'
    ),
    vq_churn_risk_by_segment AS (
      QUESTION 'Which customer segments are most likely to leave in the next two months?'
      VERIFIED_AT 1796428800
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NEXT_BEST_ACTION METRICS churn_scores.scored_customers, churn_scores.avg_churn_probability, churn_scores.expected_leavers DIMENSIONS customers.segment) ORDER BY avg_churn_probability DESC'
    ),
    vq_model_test AS (
      QUESTION 'How well does the churn model rank customers: how many left in each risk decile in the test months?'
      VERIFIED_AT 1796428800
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NEXT_BEST_ACTION METRICS churn_test.test_rows, churn_test.test_leavers, churn_test.test_churn_rate DIMENSIONS churn_test.test_decile) ORDER BY test_decile'
    ),
    vq_churn_drivers AS (
      QUESTION 'What does the churn model weigh most?'
      VERIFIED_AT 1796428800
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NEXT_BEST_ACTION METRICS model_features.feature_importance DIMENSIONS model_features.feature_rank, model_features.feature) ORDER BY feature_rank LIMIT 10'
    )
  )
  COPY GRANTS;
