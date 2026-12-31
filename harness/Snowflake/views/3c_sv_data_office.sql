-- =============================================================================
-- SV_DATA_OFFICE: the data office's view, for Cortex Analyst and BI: how good SnowTelco's customer
-- data is (each data-quality rule graded against the answer key, every finding with its fix), where
-- the personal data is and how it is masked, how the two models in production are doing (their model
-- monitors), and the tourism and mobility data product (what is published and withheld, and the
-- footprints of crowds). Built by 2n_data_quality.sql, 2p_mobility_product.sql and
-- 2r_model_monitoring.sql; the golden record and the audiences it reaches are in SV_CUSTOMER_BASE.
-- CREATE OR REPLACE ... COPY GRANTS keeps the grants across runs.
-- =============================================================================
CREATE OR REPLACE SEMANTIC VIEW SID_ANALYTICS.SEMANTIC.SV_DATA_OFFICE
  TABLES (
    months AS SID_ANALYTICS.SEMANTIC.DIM_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('calendar', 'meses')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Calendar months of the data.',
    dq_rules AS SID_ANALYTICS.SEMANTIC.FCT_DQ_RULE PRIMARY KEY (DEFECT_TYPE, SID_TABLE)
      WITH SYNONYMS ('data quality rules', 'data quality', 'qualidade de dados', 'regras de qualidade')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'Party, ContactMedium')
      COMMENT = 'Each data-quality rule on SID''s customer data, its detector graded against the answer key of the defects the data was built with (precision, recall, right fixes), with the count of the data metric function that checks it every morning.',
    dq_findings AS SID_ANALYTICS.SEMANTIC.FCT_DQ_FINDING PRIMARY KEY (DEFECT_TYPE, SID_TABLE, SID_COLUMN, SID_ID)
      WITH SYNONYMS ('data quality findings', 'defects found', 'achados de qualidade')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'Party, ContactMedium')
      COMMENT = 'Every value a detector finds wrong in SID, with the customer, the fix (correct, confirm with the customer, merge or retire) and whether the answer key holds it.',
    pii_columns AS SID_ANALYTICS.SEMANTIC.FCT_PII_COLUMN PRIMARY KEY (DATABASE_KIND, SID_TABLE, COLUMN_NAME)
      WITH SYNONYMS ('personal data', 'PII', 'dados pessoais', 'masking')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'PartyPrivacyProfile')
      COMMENT = 'The personal data in SID, column by column: what it holds, how a role without SID_PII_READER sees it, and what Snowflake''s classifier made of the same column.',
    model_health AS SID_ANALYTICS.SEMANTIC.FCT_MODEL_HEALTH PRIMARY KEY (MODEL_NAME, MONTH_START, SAMPLE_ROLE)
      WITH SYNONYMS ('model monitoring', 'model health', 'model quality', 'monitorização de modelos')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE')
      COMMENT = 'The two models in production (churn explained, collections early warning), month by month, from their model monitors: AUC where outcomes are known (with our own SQL''s beside it), drift of the score and of the feature that moved most, and a status.',
    model_drift AS SID_ANALYTICS.SEMANTIC.FCT_MODEL_FEATURE_DRIFT PRIMARY KEY (MODEL_NAME, MONTH_START, COLUMN_NAME)
      WITH SYNONYMS ('feature drift', 'model drift')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE')
      COMMENT = 'Each model''s score and features, month by month, against their baseline (population stability index), as the model monitors measure it.',
    mobility_months AS SID_ANALYTICS.SEMANTIC.FCT_MOBILITY_MONTH PRIMARY KEY (MONTH_START, DISTRICT, HOME_COUNTRY)
      WITH SYNONYMS ('tourism', 'visitors', 'mobility data product', 'turismo', 'visitantes')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES')
      COMMENT = 'Tourism and mobility data product: foreign visitors on SnowTelco''s network on the average sampled day of each month, by district and home country, with what is published, pooled or withheld.',
    event_footprints AS SID_ANALYTICS.SEMANTIC.FCT_EVENT_FOOTPRINT PRIMARY KEY (EVENT_KEY)
      WITH SYNONYMS ('event footprints', 'crowds', 'multidões')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES')
      COMMENT = 'The footprint of each crowd on the mobile network: hexagons whose traffic surged, traffic above usual and the peak.'
  )
  RELATIONSHIPS (
    model_health_to_months AS model_health (MONTH_START) REFERENCES months,
    model_drift_to_months AS model_drift (MONTH_START) REFERENCES months,
    mobility_months_to_months AS mobility_months (MONTH_START) REFERENCES months,
    event_footprints_to_months AS event_footprints (START_MONTH) REFERENCES months
  )
  DIMENSIONS (
    months.month AS months.MONTH_START WITH SYNONYMS ('month start', 'mês') COMMENT = 'First day of the month',
    months.month_label AS months.MONTH_LABEL COMMENT = 'Month as YYYY-MM',
    months.year AS months.YEAR WITH SYNONYMS ('ano'),
    months.is_complete_month AS months.IS_COMPLETE COMMENT = 'FALSE for the current, partial month',

    dq_rules.rule_name AS dq_rules.RULE_NAME WITH SYNONYMS ('rule', 'check', 'regra') COMMENT = 'What the rule checks, e.g. Tax number with a wrong check digit',
    dq_rules.rule_code AS dq_rules.RULE_CODE COMMENT = 'Rule code, e.g. DQ_NIF_CHECK_DIGIT',
    dq_rules.defect_class AS dq_rules.DEFECT_CLASS COMMENT = 'Identifier, Name, Address, Contact, Duplicate or Migration leftover',
    dq_rules.rule_table AS dq_rules.SID_TABLE COMMENT = 'SID_CORE table the rule reads, schema.table',
    dq_rules.dmf_name AS dq_rules.DMF_NAME COMMENT = 'Data metric function that counts the rule every morning, if any',

    dq_findings.finding_defect_type AS dq_findings.DEFECT_TYPE COMMENT = 'Kind of defect, e.g. NIF_CHECK_DIGIT',
    dq_findings.finding_class AS dq_findings.DEFECT_CLASS COMMENT = 'Identifier, Name, Address, Contact, Duplicate or Migration leftover',
    dq_findings.finding_fix AS dq_findings.FIX WITH SYNONYMS ('fix', 'correção')
      COMMENT = 'Corrigir (correct the value), Confirmar com o cliente (ask the customer), Fundir (merge the copy into the customer) or Remover (retire the leftover)',
    dq_findings.finding_is_known AS dq_findings.IS_KNOWN_DEFECT COMMENT = 'TRUE when the answer key holds the defect',

    pii_columns.pii_database AS pii_columns.DATABASE_KIND COMMENT = 'SID_CORE (the model and its releases) or SID_ANALYTICS (the semantic layer''s copies)',
    pii_columns.pii_table AS pii_columns.SID_TABLE COMMENT = 'Schema and table',
    pii_columns.pii_column AS pii_columns.COLUMN_NAME,
    pii_columns.pii_category AS pii_columns.CATEGORY COMMENT = 'What it holds: NAME, TAX_ID, ID_DOCUMENT, EMAIL, PHONE, ADDRESS, POSTCODE, LOCATION, BIRTH_DATE, PAYMENT, SECRET, NETWORK_ID or DEFECT_VALUE',
    pii_columns.pii_masked_as AS pii_columns.MASKED_AS COMMENT = 'What a role without SID_PII_READER sees',
    pii_columns.pii_agreement AS pii_columns.AGREEMENT COMMENT = 'Ambos (our list and the classifier), Só a lista (only our list) or Só o classificador (only the classifier)',
    pii_columns.pii_why AS pii_columns.WHY COMMENT = 'Why the list and the classifier differ',

    model_health.model_label AS model_health.MODEL_LABEL WITH SYNONYMS ('model', 'modelo') COMMENT = 'Churn explicado or Alerta de cobrança',
    model_health.model_name AS model_health.MODEL_NAME COMMENT = 'Model in the Model Registry',
    model_health.model_sample_role AS model_health.SAMPLE_ROLE COMMENT = 'Teste (outcomes known) or Decisão (the latest month, outcomes to come)',
    model_health.model_status AS model_health.STATUS COMMENT = 'Estável, Atenção (a PSI over 0.10) or Alerta (a PSI over 0.25, or an AUC more than 0.05 under the test AUC)',
    model_health.top_drift_feature AS model_health.TOP_DRIFT_FEATURE COMMENT = 'Feature that drifted most that month (calendar features aside)',
    model_drift.drift_model AS model_drift.MODEL_NAME COMMENT = 'Model in the Model Registry',
    model_drift.drift_column AS model_drift.COLUMN_NAME COMMENT = 'Feature, or PROBABILITY for the score',
    model_drift.drift_column_kind AS model_drift.COLUMN_KIND COMMENT = 'Pontuação, Calendário (moves with time by design) or Atributo',

    mobility_months.visitor_district AS mobility_months.DISTRICT WITH SYNONYMS ('district', 'distrito'),
    mobility_months.visitor_region AS mobility_months.REGION COMMENT = 'Region (NUTS II)',
    mobility_months.home_country AS mobility_months.HOME_COUNTRY WITH SYNONYMS ('country', 'país') COMMENT = 'Country of the visitors'' operator, in Portuguese (e.g. Reino Unido), or Outros países for the small ones pooled',
    mobility_months.disclosure AS mobility_months.DISCLOSURE COMMENT = 'Publicado, Agrupado (inside Outros países) or Retido (withheld)',
    mobility_months.is_published AS mobility_months.IS_PUBLISHED COMMENT = 'The row is in the data product',

    event_footprints.event_name AS event_footprints.EVENT_NAME WITH SYNONYMS ('event', 'evento'),
    event_footprints.event_start AS event_footprints.START_DATE COMMENT = 'First day of the event',
    event_footprints.event_districts AS event_footprints.DISTRICTS COMMENT = 'Districts of the event, | separated'
  )
  METRICS (
    dq_rules.dq_known_defects AS SUM(dq_rules.KNOWN_DEFECTS) COMMENT = 'Defects of the answer key the rules cover',
    dq_rules.dq_findings_total AS SUM(dq_rules.FINDINGS) COMMENT = 'Values the detectors found',
    dq_rules.dq_true_findings AS SUM(dq_rules.TRUE_FINDINGS) COMMENT = 'Of them, defects of the answer key',
    dq_rules.dq_precision AS SUM(dq_rules.TRUE_FINDINGS) / NULLIF(SUM(dq_rules.FINDINGS), 0) WITH SYNONYMS ('precision')
      COMMENT = 'Share of the findings that are real defects (a decimal)',
    dq_rules.dq_recall AS SUM(dq_rules.TRUE_FINDINGS) / NULLIF(SUM(dq_rules.KNOWN_DEFECTS), 0) WITH SYNONYMS ('recall')
      COMMENT = 'Share of the real defects found (a decimal)',
    dq_rules.right_fix_share AS SUM(dq_rules.RIGHT_PROPOSALS) / NULLIF(SUM(dq_rules.PROPOSALS), 0)
      COMMENT = 'Share of the fixes proposed that are the answer key''s true value (a decimal)',
    dq_rules.customers_affected AS SUM(dq_rules.CUSTOMERS) COMMENT = 'Customers with a finding of the rule (a customer can count under several rules)',
    dq_rules.dq_dmf_count AS SUM(dq_rules.DMF_COUNT) COMMENT = 'What the rule''s data metric function counts',

    dq_findings.finding_count AS COUNT(dq_findings.SID_ID) COMMENT = 'Findings',
    dq_findings.finding_customers AS COUNT(DISTINCT dq_findings.CUSTOMER_ID) COMMENT = 'Customers with a finding',

    pii_columns.pii_column_count AS COUNT(pii_columns.COLUMN_NAME) COMMENT = 'Columns',
    pii_columns.pii_tagged_columns AS COUNT_IF(pii_columns.IS_TAGGED) COMMENT = 'Columns tagged personal data, so masked',
    pii_columns.pii_rows AS SUM(pii_columns.ROWS_HELD) COMMENT = 'Rows the columns'' tables hold',

    model_health.model_rows_scored AS SUM(model_health.ROWS_SCORED) COMMENT = 'Rows the model scored',
    model_health.model_outcomes_known AS SUM(model_health.OUTCOMES_KNOWN) COMMENT = 'Of them, with the outcome known',
    model_health.model_monitor_auc AS AVG(model_health.MONITOR_AUC) COMMENT = 'ROC AUC the model monitor measures: query it month by month',
    model_health.model_sql_auc AS AVG(model_health.SQL_AUC) COMMENT = 'ROC AUC our SQL measures on the same rows',
    model_health.model_test_auc AS MAX(model_health.TEST_AUC) COMMENT = 'The model''s AUC on its test rows when trained',
    model_health.model_score_psi AS MAX(model_health.SCORE_PSI) COMMENT = 'Drift of the score from the baseline (population stability index)',
    model_health.model_top_drift_psi AS MAX(model_health.TOP_DRIFT_PSI) COMMENT = 'PSI of the feature that drifted most',
    model_drift.feature_psi AS MAX(model_drift.PSI) COMMENT = 'Population stability index of the column against the baseline',

    mobility_months.avg_day_visitors AS SUM(mobility_months.AVG_DAY_VISITOR_SITE_DAYS) WITH SYNONYMS ('visitors', 'visitantes')
      COMMENT = 'Visitor-site-days on the average sampled day (a visitor seen at three sites counts three); add up over districts and countries, never over months',
    mobility_months.avg_day_data_gb AS SUM(mobility_months.AVG_DAY_DATA_GB) COMMENT = 'Data the visitors used on the average sampled day, GB',
    mobility_months.visitor_sample_days AS MAX(mobility_months.SAMPLE_DAYS) COMMENT = 'Days the month''s visitor data samples',
    mobility_months.published_cells AS COUNT_IF(mobility_months.IS_PUBLISHED) COMMENT = 'Cells in the data product',
    mobility_months.mobility_cells AS COUNT(mobility_months.HOME_COUNTRY) COMMENT = 'Cells, published or not: a month, district and home country, or a district''s pool of other countries',
    mobility_months.withheld_visitors AS SUM(IFF(mobility_months.IS_PUBLISHED, 0, mobility_months.AVG_DAY_VISITOR_SITE_DAYS))
      COMMENT = 'Visitor-site-days on the average day not published on their own (pooled or withheld)',

    event_footprints.events AS COUNT(event_footprints.EVENT_KEY) COMMENT = 'Crowds',
    event_footprints.event_surge_hexagons AS SUM(event_footprints.SURGE_HEXAGONS) COMMENT = 'Hexagons whose traffic rose at least 25% over usual',
    event_footprints.event_extra_traffic_gb AS SUM(event_footprints.EXTRA_TRAFFIC_GB) COMMENT = 'Mobile traffic above usual, GB',
    event_footprints.event_peak_deviation_pct AS MAX(event_footprints.PEAK_DEVIATION_PCT) COMMENT = 'Largest surge over usual, in per cent',
    event_footprints.event_attendance AS SUM(event_footprints.ATTENDANCE) COMMENT = 'Attendance the organisers published, where they did'
  )
  COMMENT = 'The data office: data quality graded against the answer key, the personal data and how it is masked, the models'' monitors, and the tourism and mobility data product.'
  AI_SQL_GENERATION 'Data quality (dq_rules, dq_findings) describes SID at the end of the data: do not filter it by month. Each rule''s detector reads SID and public reference data only; precision and recall grade it against the answer key of the defects the data was built with (KNOWN_DEFECT), so quote them as how well the rules work. dq_dmf_count is what the rule''s data metric function counts on SID_CORE every morning; it should equal dq_findings_total. A fix is a proposal a data steward approves through a TMF701 process: SID is not changed. Personal data (pii_columns): MASKED_AS says what a role without SID_PII_READER sees once masking is on. Model monitoring (model_health, model_drift) is month by month: query model_monitor_auc for one model and month at a time, or group by months.month_label and model_health.model_label; it is NULL for the decision month, whose outcomes are not known yet. Drift is a population stability index: under 0.10 stable, 0.10 to 0.25 a shift, over 0.25 a large one; calendar features (tenure, months to commitment end, month of the year) move by design and do not count towards the status. Tourism and mobility (mobility_months): a month is its average sampled day, so never sum avg_day_visitors over months; filter is_published = TRUE for what the data product publishes, and say that cells under 100 visitor-site-days are pooled as Outros países or withheld. Text values are in Portuguese, e.g. finding_fix ''Corrigir'', model_status ''Estável'', home_country ''Reino Unido''. Return shares and rates as decimals.'
  AI_QUESTION_CATEGORIZATION 'This view covers the data office: data-quality rules on the customer data and how well they find the known defects, every finding with its fix, where personal data sits and how it is masked, how the churn and collections models are doing in production (AUC and drift from their model monitors), and the tourism and mobility data product (foreign visitors by month, district and country, and the footprints of crowds). The golden record per customer and the audiences each marketing channel reaches are in SV_CUSTOMER_BASE; the collections early warning itself in SV_REVENUE; the churn scores and next best actions in SV_NEXT_BEST_ACTION; the anomaly radar behind the crowds in SV_NETWORK.'
  AI_VERIFIED_QUERIES (
    vq_dq_rules AS (
      QUESTION 'How well do our data-quality rules find the known defects in the customer data?'
      VERIFIED_AT 1797724800
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DATA_OFFICE METRICS dq_rules.dq_findings_total, dq_rules.dq_precision, dq_rules.dq_recall, dq_rules.right_fix_share, dq_rules.dq_dmf_count DIMENSIONS dq_rules.defect_class, dq_rules.rule_name) ORDER BY defect_class, rule_name'
    ),
    vq_personal_data AS (
      QUESTION 'Where is personal data held, and does Snowflake''s classifier agree with our list?'
      VERIFIED_AT 1797724800
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DATA_OFFICE METRICS pii_columns.pii_column_count, pii_columns.pii_tagged_columns DIMENSIONS pii_columns.pii_database, pii_columns.pii_agreement) ORDER BY pii_database, pii_agreement'
    ),
    vq_model_health AS (
      QUESTION 'How are our models doing in production, month by month?'
      VERIFIED_AT 1797724800
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DATA_OFFICE METRICS model_health.model_monitor_auc, model_health.model_sql_auc, model_health.model_score_psi, model_health.model_top_drift_psi DIMENSIONS model_health.model_label, months.month_label, model_health.model_status, model_health.top_drift_feature) ORDER BY model_label, month_label'
    ),
    vq_visitors_by_country AS (
      QUESTION 'Which countries'' visitors were on our network on an average day of August 2025?'
      VERIFIED_AT 1797724800
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DATA_OFFICE METRICS mobility_months.avg_day_visitors DIMENSIONS mobility_months.home_country WHERE months.month_label = ''2025-08'' AND mobility_months.is_published = TRUE) ORDER BY avg_day_visitors DESC LIMIT 10'
    ),
    vq_event_footprints AS (
      QUESTION 'Which crowds left the largest footprint on the mobile network?'
      VERIFIED_AT 1797724800
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DATA_OFFICE METRICS event_footprints.event_extra_traffic_gb, event_footprints.event_surge_hexagons, event_footprints.event_peak_deviation_pct DIMENSIONS event_footprints.event_name, event_footprints.event_start) ORDER BY event_extra_traffic_gb DESC LIMIT 10'
    )
  )
  WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE')
  COPY GRANTS;
