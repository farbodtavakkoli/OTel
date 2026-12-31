-- =============================================================================
-- Semantic layer: model monitoring (SV_DATA_OFFICE)
-- Snowflake model monitors on the two models in the Model Registry: churn explained
-- (2k_churn_explained.sql) and collections early warning (2l_collections_risk.sql). Each monitor reads
-- what its model scored (the test months, whose outcomes are known, and the decision month, whose
-- outcomes are not yet), refreshes daily on the extra-small admin warehouse and measures:
--   Quality   the ROC AUC each month, where outcomes are known;
--   Drift     how far each month's scores and features moved from a baseline (population stability
--             index): the rows each model was tested on (the churn model's two test months, the
--             collections model's first three), what it was shown to work on. Tenure, the months left
--             of a commitment and the month of the year move with the calendar by design: their
--             drift is shown, not alerted on.
-- FCT_MODEL_HEALTH reads the monitors back, month by month, with our own AUC beside the monitor's
-- (they must agree) and a status: a PSI over 0.10 needs a look, over 0.25 (or an AUC that fell
-- more than 0.05 below the model's test AUC) is an alert. SnowTelco AI's model_health tool raises
-- an alert as a TMF915 alarm for a person to approve.
-- The training procedures drop these monitors before they log a new model; this file creates them
-- again on the version they logged.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- What each monitor reads: the scored rows with their features, probability and outcome, as views
-- so that rebuilding the models' tables keeps them current.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW SID_ANALYTICS.SEMANTIC.COLLECTIONS_MONITOR_SOURCE
  COMMENT = 'Model monitoring: the bills the collections model scored, with their features, probability and outcome (NULL until due)'
AS
SELECT i.BILL_ID::VARCHAR AS BILL_ID, i.BILL_TS AS SCORED_TS, i.SAMPLE_ROLE,
       o.PROBABILITY::NUMBER(12,10) AS PROBABILITY, i.WENT_TO_DUNNING::NUMBER(1,0) AS WENT_TO_DUNNING,
       i.AMOUNT_EUR, i.PAYMENT_METHOD, i.IS_DIRECT_DEBIT, i.IS_BUSINESS, i.SEGMENT_CODE, i.BRAND, i.HAS_EXIT_FEE, i.IS_AFTER_LEAVING,
       i.TENURE_MONTHS, i.CREDIT_SCORE, i.BILLS_12M, i.LATE_BILLS_12M, i.LATE_SHARE_12M, i.LATE_BILLS_6M, i.AVG_DAYS_LATE_6M,
       i.MAX_DAYS_LATE_12M, i.DUNNING_CASES_12M, i.DD_RETRIES_12M, i.OVERDUE_BILLS, i.OVERDUE_EUR, i.LAST_BILL_LATE, i.AVG_AMOUNT_6M
FROM SID_ANALYTICS.SEMANTIC.COLLECTIONS_MODEL_INPUT i
JOIN SID_ANALYTICS.SEMANTIC.COLLECTIONS_MODEL_OUTPUT o ON o.BILL_ID = i.BILL_ID;

CREATE OR REPLACE VIEW SID_ANALYTICS.SEMANTIC.CHURN_MONITOR_SOURCE
  COMMENT = 'Model monitoring: the customer-months the churn model scored, with their features, probability and outcome (NULL for the decision month)'
AS
SELECT i.ROW_ID::VARCHAR AS ROW_ID, i.MONTH_START::TIMESTAMP_NTZ AS SCORED_TS, i.SAMPLE_ROLE,
       o.PROBABILITY::NUMBER(12,10) AS PROBABILITY, i.CHURN_NEXT_2M::NUMBER(1,0) AS CHURNED_NEXT_2M,
       i.SEGMENT_CODE, i.BRAND, i.REGION, i.DISTRICT, i.HOME_CELL_CUSTOMERS, i.TENURE_MONTHS, i.REVENUE_3M_EUR, i.MAIN_OFFERING_CODE,
       i.MAIN_OFFER_TYPE, i.MAIN_MINIMUM_TERM_MONTHS, i.MOBILE_LINES, i.HAS_BROADBAND, i.HAS_TV, i.TV_PACKS, i.IN_COMMITMENT,
       i.MONTHS_TO_COMMITMENT_END, i.PLAN_CHANGE_12M, i.MONTHS_OVER_ALLOWANCE_3M, i.LATE_BILLS_6M, i.UNPAID_PAST_DUE, i.CREDIT_SCORE,
       i.PAYMENT_METHOD, i.HAS_APP_ACCOUNT, i.IS_LOYALTY_MEMBER, i.TICKETS_6M, i.OUTAGE_DAYS_6M, i.CONTACTS_6M, i.COVERAGE_CONTACTS_6M,
       i.MONTH_OF_YEAR
FROM SID_ANALYTICS.SEMANTIC.CHURN_MODEL_INPUT i
JOIN SID_ANALYTICS.SEMANTIC.CHURN_MODEL_OUTPUT o ON o.ROW_ID = i.ROW_ID;

-- The baselines drift is measured from, frozen when the models are trained.
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.COLLECTIONS_MONITOR_BASELINE
  COMMENT = 'Model monitoring: the collections model''s baseline, its first three test months'
AS
SELECT * FROM SID_ANALYTICS.SEMANTIC.COLLECTIONS_MONITOR_SOURCE
WHERE SAMPLE_ROLE = 'Teste' AND SCORED_TS < DATEADD(month, 3, (SELECT DATE_TRUNC(month, MIN(SCORED_TS)) FROM SID_ANALYTICS.SEMANTIC.COLLECTIONS_MONITOR_SOURCE WHERE SAMPLE_ROLE = 'Teste'));

CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.CHURN_MONITOR_BASELINE
  COMMENT = 'Model monitoring: the churn model''s baseline, its test months'
AS
SELECT * FROM SID_ANALYTICS.SEMANTIC.CHURN_MONITOR_SOURCE WHERE SAMPLE_ROLE = 'Teste';

-- -----------------------------------------------------------------------------
-- The monitors. SAMPLE_ROLE is a segment, so a month can be read for the test or the decision rows.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE MODEL MONITOR SID_ANALYTICS.SEMANTIC.COLLECTIONS_RISK_MONITOR WITH
    MODEL = SID_ANALYTICS.SEMANTIC.COLLECTIONS_RISK_MODEL VERSION = 'V1' FUNCTION = 'PREDICT_PROBA'
    SOURCE = SID_ANALYTICS.SEMANTIC.COLLECTIONS_MONITOR_SOURCE BASELINE = SID_ANALYTICS.SEMANTIC.COLLECTIONS_MONITOR_BASELINE
    TIMESTAMP_COLUMN = SCORED_TS ID_COLUMNS = ('BILL_ID')
    PREDICTION_SCORE_COLUMNS = ('PROBABILITY') ACTUAL_CLASS_COLUMNS = ('WENT_TO_DUNNING')
    SEGMENT_COLUMNS = ('SAMPLE_ROLE')
    WAREHOUSE = SID_ADMIN_WH REFRESH_INTERVAL = '1 day' AGGREGATION_WINDOW = '1 day'
    COMMENT = 'Collections early warning: AUC on the bills whose outcome is known, drift of scores and features from the first test months';

CREATE OR REPLACE MODEL MONITOR SID_ANALYTICS.SEMANTIC.CHURN_EXPLAINED_MONITOR WITH
    MODEL = SID_ANALYTICS.SEMANTIC.CHURN_EXPLAINED_MODEL VERSION = 'V1' FUNCTION = 'PREDICT_PROBA'
    SOURCE = SID_ANALYTICS.SEMANTIC.CHURN_MONITOR_SOURCE BASELINE = SID_ANALYTICS.SEMANTIC.CHURN_MONITOR_BASELINE
    TIMESTAMP_COLUMN = SCORED_TS ID_COLUMNS = ('ROW_ID')
    PREDICTION_SCORE_COLUMNS = ('PROBABILITY') ACTUAL_CLASS_COLUMNS = ('CHURNED_NEXT_2M')
    SEGMENT_COLUMNS = ('SAMPLE_ROLE')
    WAREHOUSE = SID_ADMIN_WH REFRESH_INTERVAL = '1 day' AGGREGATION_WINDOW = '1 day'
    COMMENT = 'Churn explained: AUC on the test months, drift of scores and features from them';

-- -----------------------------------------------------------------------------
-- FCT_MODEL_FEATURE_DRIFT: each model's features, month by month, with their drift from the
-- baseline, as the monitors measure it.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_MODEL_FEATURE_DRIFT (
    MODEL_NAME   VARCHAR      NOT NULL COMMENT 'CHURN_EXPLAINED_MODEL or COLLECTIONS_RISK_MODEL',
    MONTH_START  DATE         NOT NULL COMMENT 'Month the rows were scored',
    COLUMN_NAME  VARCHAR      NOT NULL COMMENT 'Feature the model reads, or PROBABILITY for its score',
    COLUMN_KIND  VARCHAR      NOT NULL COMMENT 'Pontuação (the score), Calendário (tenure, months left of a commitment, month of the year: they move with time by design) or Atributo',
    PSI          FLOAT        COMMENT 'Population stability index against the baseline: under 0.10 stable, 0.10 to 0.25 a shift, over 0.25 a large one',
    ROWS_USED    NUMBER(12,0) COMMENT 'Rows the monitor used',
    CONSTRAINT PK_FCT_MODEL_FEATURE_DRIFT PRIMARY KEY (MODEL_NAME, MONTH_START, COLUMN_NAME) RELY
) COMMENT = 'Model monitoring: each model''s scores and features, month by month, against their baseline';

-- The drift function takes its monitor and column as constants: one call per model and column,
-- the columns read from the monitor's source view.
EXECUTE IMMEDIATE $$
DECLARE
    c CURSOR FOR
        SELECT 'COLLECTIONS_RISK_MODEL' AS MODEL_NAME, 'SID_ANALYTICS.SEMANTIC.COLLECTIONS_RISK_MONITOR' AS MONITOR, COLUMN_NAME
        FROM SID_ANALYTICS.INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = 'SEMANTIC' AND TABLE_NAME = 'COLLECTIONS_MONITOR_SOURCE' AND COLUMN_NAME NOT IN ('BILL_ID', 'SCORED_TS', 'SAMPLE_ROLE', 'WENT_TO_DUNNING')
        UNION ALL
        SELECT 'CHURN_EXPLAINED_MODEL', 'SID_ANALYTICS.SEMANTIC.CHURN_EXPLAINED_MONITOR', COLUMN_NAME
        FROM SID_ANALYTICS.INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = 'SEMANTIC' AND TABLE_NAME = 'CHURN_MONITOR_SOURCE' AND COLUMN_NAME NOT IN ('ROW_ID', 'SCORED_TS', 'SAMPLE_ROLE', 'CHURNED_NEXT_2M');
    n INTEGER DEFAULT 0;
BEGIN
    FOR r IN c DO
        EXECUTE IMMEDIATE 'INSERT INTO SID_ANALYTICS.SEMANTIC.FCT_MODEL_FEATURE_DRIFT '
            || 'SELECT ''' || r.MODEL_NAME || ''', EVENT_TIMESTAMP::DATE, ''' || r.COLUMN_NAME || ''', '
            || IFF(r.COLUMN_NAME = 'PROBABILITY', '''Pontuação''', IFF(r.COLUMN_NAME IN ('TENURE_MONTHS', 'MONTHS_TO_COMMITMENT_END', 'MONTH_OF_YEAR'), '''Calendário''', '''Atributo''')) || ', '
            || 'METRIC_VALUE, COUNT_USED '
            || 'FROM TABLE(MODEL_MONITOR_DRIFT_METRIC(''' || r.MONITOR || ''', ''POPULATION_STABILITY_INDEX'', ''' || r.COLUMN_NAME || ''', ''1 MONTH'', '
            || '''2024-01-01''::TIMESTAMP_NTZ, DATEADD(month, 1, CURRENT_DATE())::TIMESTAMP_NTZ))';
        n := n + 1;
    END FOR;
    RETURN n || ' columns';
END;
$$;

-- -----------------------------------------------------------------------------
-- FCT_MODEL_HEALTH: each model, month by month: the rows scored, the outcomes known, the AUC as the
-- monitor and as our SQL measure it, the score's drift, the feature that drifted most, and a status.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_MODEL_HEALTH (
    MODEL_NAME          VARCHAR      NOT NULL COMMENT 'CHURN_EXPLAINED_MODEL or COLLECTIONS_RISK_MODEL',
    MODEL_LABEL         VARCHAR      NOT NULL COMMENT 'Churn explicado or Alerta de cobrança',
    MONITOR_NAME        VARCHAR      NOT NULL COMMENT 'Its model monitor',
    MONTH_START         DATE         NOT NULL COMMENT 'Month the rows were scored',
    SAMPLE_ROLE         VARCHAR      NOT NULL COMMENT 'Teste (outcomes known) or Decisão (the latest month, outcomes to come)',
    ROWS_SCORED         NUMBER(12,0) NOT NULL COMMENT 'Rows the model scored',
    OUTCOMES_KNOWN      NUMBER(12,0) NOT NULL COMMENT 'Of them, with the outcome known',
    POSITIVE_RATE       FLOAT        COMMENT 'Share that left (churn) or went to dunning (collections)',
    MONITOR_AUC         FLOAT        COMMENT 'ROC AUC the monitor measures',
    SQL_AUC             FLOAT        COMMENT 'ROC AUC our SQL measures on the same rows: it must agree',
    TEST_AUC            FLOAT        NOT NULL COMMENT 'The model''s AUC on its test rows when it was trained',
    SCORE_PSI           FLOAT        COMMENT 'Drift of the probability from the baseline (population stability index)',
    TOP_DRIFT_FEATURE   VARCHAR      COMMENT 'Feature that drifted most that month (calendar features aside)',
    TOP_DRIFT_PSI       FLOAT        COMMENT 'Its PSI',
    STATUS              VARCHAR      NOT NULL COMMENT 'Estável, Atenção (a PSI over 0.10) or Alerta (a PSI over 0.25, or an AUC more than 0.05 under the test AUC)',
    CONSTRAINT PK_FCT_MODEL_HEALTH PRIMARY KEY (MODEL_NAME, MONTH_START, SAMPLE_ROLE) RELY
) COMMENT = 'Model monitoring: each model''s quality and drift month by month, from its model monitor, with our own AUC beside it'
AS
WITH src AS (
    SELECT 'COLLECTIONS_RISK_MODEL' AS MODEL_NAME, DATE_TRUNC(month, SCORED_TS)::DATE AS MONTH_START, SAMPLE_ROLE, PROBABILITY, WENT_TO_DUNNING AS Y
    FROM SID_ANALYTICS.SEMANTIC.COLLECTIONS_MONITOR_SOURCE
    UNION ALL
    SELECT 'CHURN_EXPLAINED_MODEL', DATE_TRUNC(month, SCORED_TS)::DATE, SAMPLE_ROLE, PROBABILITY, CHURNED_NEXT_2M
    FROM SID_ANALYTICS.SEMANTIC.CHURN_MONITOR_SOURCE WHERE SAMPLE_ROLE <> 'Treino'
), ranked AS (
    SELECT *, RANK() OVER (PARTITION BY MODEL_NAME, MONTH_START, SAMPLE_ROLE ORDER BY PROBABILITY) AS R
    FROM src WHERE Y IS NOT NULL
), sql_auc AS (
    -- the rank formula of the AUC (Mann-Whitney), ties at their lowest rank: close enough at these sizes
    SELECT MODEL_NAME, MONTH_START, SAMPLE_ROLE,
           (SUM(IFF(Y = 1, R, 0)) - COUNT_IF(Y = 1) * (COUNT_IF(Y = 1) + 1) / 2) / NULLIF(COUNT_IF(Y = 1) * COUNT_IF(Y = 0), 0) AS AUC
    FROM ranked GROUP BY 1, 2, 3
), counts AS (
    SELECT MODEL_NAME, MONTH_START, SAMPLE_ROLE, COUNT(*) AS N, COUNT(Y) AS KNOWN, AVG(Y) AS RATE FROM src GROUP BY 1, 2, 3
), mon AS (
    SELECT 'COLLECTIONS_RISK_MODEL' AS MODEL_NAME, EVENT_TIMESTAMP::DATE AS MONTH_START, METRIC_VALUE AS AUC
    FROM TABLE(MODEL_MONITOR_PERFORMANCE_METRIC('SID_ANALYTICS.SEMANTIC.COLLECTIONS_RISK_MONITOR', 'ROC_AUC', '1 MONTH',
                                                '2024-01-01'::TIMESTAMP_NTZ, DATEADD(month, 1, CURRENT_DATE())::TIMESTAMP_NTZ))
    UNION ALL
    SELECT 'CHURN_EXPLAINED_MODEL', EVENT_TIMESTAMP::DATE, METRIC_VALUE
    FROM TABLE(MODEL_MONITOR_PERFORMANCE_METRIC('SID_ANALYTICS.SEMANTIC.CHURN_EXPLAINED_MONITOR', 'ROC_AUC', '1 MONTH',
                                                '2024-01-01'::TIMESTAMP_NTZ, DATEADD(month, 1, CURRENT_DATE())::TIMESTAMP_NTZ))
), drift AS (
    SELECT MODEL_NAME, MONTH_START,
           MAX(IFF(COLUMN_NAME = 'PROBABILITY', PSI, NULL)) AS SCORE_PSI,
           MAX_BY(IFF(COLUMN_KIND = 'Atributo', COLUMN_NAME, NULL), IFF(COLUMN_KIND = 'Atributo', PSI, -1)) AS TOP_FEATURE,
           MAX(IFF(COLUMN_KIND = 'Atributo', PSI, NULL)) AS TOP_PSI
    FROM SID_ANALYTICS.SEMANTIC.FCT_MODEL_FEATURE_DRIFT GROUP BY 1, 2
), test_auc AS (
    SELECT 'COLLECTIONS_RISK_MODEL' AS MODEL_NAME, MODEL_AUC::FLOAT AS AUC FROM SID_ANALYTICS.SEMANTIC.COLLECTIONS_RISK_INFO
    UNION ALL
    SELECT 'CHURN_EXPLAINED_MODEL', TEST_AUC::FLOAT FROM SID_ANALYTICS.SEMANTIC.CHURN_EXPLAINED_INFO
)
SELECT c.MODEL_NAME, IFF(c.MODEL_NAME = 'CHURN_EXPLAINED_MODEL', 'Churn explicado', 'Alerta de cobrança'),
       IFF(c.MODEL_NAME = 'CHURN_EXPLAINED_MODEL', 'SID_ANALYTICS.SEMANTIC.CHURN_EXPLAINED_MONITOR', 'SID_ANALYTICS.SEMANTIC.COLLECTIONS_RISK_MONITOR'),
       c.MONTH_START, c.SAMPLE_ROLE, c.N, c.KNOWN, c.RATE,
       IFF(c.KNOWN > 0, m.AUC, NULL), s.AUC, t.AUC, d.SCORE_PSI, d.TOP_FEATURE, d.TOP_PSI,
       CASE WHEN GREATEST(COALESCE(d.SCORE_PSI, 0), COALESCE(d.TOP_PSI, 0)) > 0.25 OR (c.KNOWN > 0 AND m.AUC < t.AUC - 0.05) THEN 'Alerta'
            WHEN GREATEST(COALESCE(d.SCORE_PSI, 0), COALESCE(d.TOP_PSI, 0)) > 0.10 THEN 'Atenção'
            ELSE 'Estável' END
FROM counts c
LEFT JOIN sql_auc s ON s.MODEL_NAME = c.MODEL_NAME AND s.MONTH_START = c.MONTH_START AND s.SAMPLE_ROLE = c.SAMPLE_ROLE
LEFT JOIN mon m ON m.MODEL_NAME = c.MODEL_NAME AND m.MONTH_START = c.MONTH_START
LEFT JOIN drift d ON d.MODEL_NAME = c.MODEL_NAME AND d.MONTH_START = c.MONTH_START
JOIN test_auc t ON t.MODEL_NAME = c.MODEL_NAME;
