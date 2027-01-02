-- =============================================================================
-- Semantic layer: churn explained (SV_NEXT_BEST_ACTION)
-- The churn model again, as a model whose every score can be explained: XGBoost on the same 29
-- features and the same training rows as NBA_CHURN_MODEL (29_nba.sql), logged in the Snowflake
-- Model Registry (SID_ANALYTICS.SEMANTIC.CHURN_EXPLAINED_MODEL) with explanations on, so that
-- MODEL(...)!EXPLAIN gives any prediction's Shapley values from SQL. Here each score is stored
-- with those values: XGBoost computes them exactly for a tree model (TreeSHAP), in log-odds, so a
-- customer's reasons add up to their score: the average customer's odds of leaving, times each
-- feature's factor (e to its Shapley value), are the customer's odds.
--   Encoding  the text features (segment, brand, region, district, offering, offer type, payment
--             method, month) become their rank by the training rows' share of leavers
--             (CHURN_MODEL_CODE): a tree only uses a feature's order, so ranks keep every split a
--             category could make by churn rate. TRUE and FALSE become 1 and 0; a value the
--             training rows never had is missing, as XGBoost allows.
--   Model     gradient-boosted trees (binary log-loss, depth 4, learning rate 0.05), as many as a
--             seeded 15% of the training rows still improve on, then refitted on them all. The
--             seed is fixed, so a rebuild gives the same model.
--   Grading   on the test rows of NBA_CHURN_MODEL (July and August 2026), against it and against
--             a ceiling: the generator's own odds of leaving in the next two months
--             (SID_RAW.SYNTH.W_CHURN_MONTH), which no model can reach because they include traits
--             the data does not show (a customer's price sensitivity, their experience of the
--             network). The generator's rules (02_world_30_subscriptions.sql) are listed against
--             what the model learned (FCT_CHURN_DRIVER). The voluntary churn the generator draws
--             is the target's largest part; terminations for non-payment are drawn apart, so the
--             ceiling leaves them out.
-- As in 29_nba.sql, only customers who allow profiling are scored, outside large companies and
-- the public sector. The procedure trains when the layer is built (about two minutes) and scores
-- in batches; nothing calls the model while the portal is used.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- CHURN_MODEL_CODE: the code of each value of a text feature, its rank by the training rows'
-- share of leavers (1 the lowest).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.CHURN_MODEL_CODE (
    FEATURE      VARCHAR      NOT NULL COMMENT 'Text feature of FCT_NBA_FEATURE, e.g. DISTRICT',
    VALUE        VARCHAR      NOT NULL COMMENT 'One of its values',
    CODE         NUMBER(4,0)  NOT NULL COMMENT 'The value''s rank by the training rows'' share of leavers, 1 the lowest: what the model reads',
    TRAIN_ROWS   NUMBER(12,0) NOT NULL COMMENT 'Training rows with the value',
    CHURN_RATE   NUMBER(6,4)  NOT NULL COMMENT 'Their share who left within two months',
    CONSTRAINT PK_CHURN_MODEL_CODE PRIMARY KEY (FEATURE, VALUE) RELY
) COMMENT = 'Churn explained: how the explained churn model reads the text features, each value ranked by its training churn rate'
AS
WITH t AS (
    SELECT * FROM SID_ANALYTICS.SEMANTIC.FCT_NBA_FEATURE WHERE SAMPLE_ROLE = 'Treino'
), v AS (
    SELECT 'SEGMENT_CODE' AS FEATURE, SEGMENT_CODE AS VALUE, CHURN_NEXT_2M AS Y FROM t
    UNION ALL SELECT 'BRAND', BRAND, CHURN_NEXT_2M FROM t
    UNION ALL SELECT 'REGION', REGION, CHURN_NEXT_2M FROM t
    UNION ALL SELECT 'DISTRICT', DISTRICT, CHURN_NEXT_2M FROM t
    UNION ALL SELECT 'MAIN_OFFERING_CODE', MAIN_OFFERING_CODE, CHURN_NEXT_2M FROM t
    UNION ALL SELECT 'MAIN_OFFER_TYPE', MAIN_OFFER_TYPE, CHURN_NEXT_2M FROM t
    UNION ALL SELECT 'PAYMENT_METHOD', PAYMENT_METHOD, CHURN_NEXT_2M FROM t
    UNION ALL SELECT 'MONTH_OF_YEAR', MONTH_OF_YEAR, CHURN_NEXT_2M FROM t
)
SELECT FEATURE, VALUE, ROW_NUMBER() OVER (PARTITION BY FEATURE ORDER BY AVG(Y), VALUE), COUNT(*), ROUND(AVG(Y), 4)
FROM v WHERE VALUE IS NOT NULL
GROUP BY FEATURE, VALUE;

-- -----------------------------------------------------------------------------
-- CHURN_MODEL_INPUT: the rows the model learns from and scores, as numbers: the training rows,
-- and the test and decision rows NBA_SCORE scores.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.CHURN_MODEL_INPUT (
    ROW_ID                   NUMBER(12,0) NOT NULL COMMENT 'Row number, the key the procedure writes back by',
    CUSTOMER_ID              NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    MONTH_START              DATE         NOT NULL COMMENT 'Month whose end the features describe',
    SAMPLE_ROLE              VARCHAR      NOT NULL COMMENT 'Treino, Teste or Decisão (FCT_NBA_FEATURE)',
    CHURN_NEXT_2M            FLOAT        COMMENT 'Target: 1 when the customer left in either of the two following months; NULL on decision rows',
    SEGMENT_CODE             FLOAT COMMENT 'Code (CHURN_MODEL_CODE)', BRAND FLOAT COMMENT 'Code', REGION FLOAT COMMENT 'Code', DISTRICT FLOAT COMMENT 'Code',
    HOME_CELL_CUSTOMERS      FLOAT, TENURE_MONTHS FLOAT, REVENUE_3M_EUR FLOAT,
    MAIN_OFFERING_CODE       FLOAT COMMENT 'Code', MAIN_OFFER_TYPE FLOAT COMMENT 'Code', MAIN_MINIMUM_TERM_MONTHS FLOAT,
    MOBILE_LINES FLOAT, HAS_BROADBAND FLOAT, HAS_TV FLOAT, TV_PACKS FLOAT, IN_COMMITMENT FLOAT, MONTHS_TO_COMMITMENT_END FLOAT,
    PLAN_CHANGE_12M FLOAT, MONTHS_OVER_ALLOWANCE_3M FLOAT, LATE_BILLS_6M FLOAT, UNPAID_PAST_DUE FLOAT, CREDIT_SCORE FLOAT,
    PAYMENT_METHOD FLOAT COMMENT 'Code', HAS_APP_ACCOUNT FLOAT, IS_LOYALTY_MEMBER FLOAT, TICKETS_6M FLOAT, OUTAGE_DAYS_6M FLOAT,
    CONTACTS_6M FLOAT, COVERAGE_CONTACTS_6M FLOAT, MONTH_OF_YEAR FLOAT COMMENT 'Code',
    CONSTRAINT PK_CHURN_MODEL_INPUT PRIMARY KEY (ROW_ID) RELY
) COMMENT = 'Churn explained: the explained churn model''s input, the features of FCT_NBA_FEATURE as numbers'
AS
WITH c AS (SELECT FEATURE, VALUE, CODE FROM SID_ANALYTICS.SEMANTIC.CHURN_MODEL_CODE)
SELECT ROW_NUMBER() OVER (ORDER BY f.SAMPLE_ROLE, f.CUSTOMER_ID, f.MONTH_START), f.CUSTOMER_ID, f.MONTH_START, f.SAMPLE_ROLE, f.CHURN_NEXT_2M,
       c1.CODE, c2.CODE, c3.CODE, c4.CODE, f.HOME_CELL_CUSTOMERS, f.TENURE_MONTHS, f.REVENUE_3M_EUR,
       c5.CODE, c6.CODE, f.MAIN_MINIMUM_TERM_MONTHS, f.MOBILE_LINES, f.HAS_BROADBAND::INT, f.HAS_TV::INT, f.TV_PACKS,
       f.IN_COMMITMENT::INT, f.MONTHS_TO_COMMITMENT_END, f.PLAN_CHANGE_12M::INT, f.MONTHS_OVER_ALLOWANCE_3M, f.LATE_BILLS_6M,
       f.UNPAID_PAST_DUE::INT, f.CREDIT_SCORE, c7.CODE, f.HAS_APP_ACCOUNT::INT, f.IS_LOYALTY_MEMBER::INT, f.TICKETS_6M,
       f.OUTAGE_DAYS_6M, f.CONTACTS_6M, f.COVERAGE_CONTACTS_6M, c8.CODE
FROM SID_ANALYTICS.SEMANTIC.FCT_NBA_FEATURE f
LEFT JOIN c c1 ON c1.FEATURE = 'SEGMENT_CODE' AND c1.VALUE = f.SEGMENT_CODE
LEFT JOIN c c2 ON c2.FEATURE = 'BRAND' AND c2.VALUE = f.BRAND
LEFT JOIN c c3 ON c3.FEATURE = 'REGION' AND c3.VALUE = f.REGION
LEFT JOIN c c4 ON c4.FEATURE = 'DISTRICT' AND c4.VALUE = f.DISTRICT
LEFT JOIN c c5 ON c5.FEATURE = 'MAIN_OFFERING_CODE' AND c5.VALUE = f.MAIN_OFFERING_CODE
LEFT JOIN c c6 ON c6.FEATURE = 'MAIN_OFFER_TYPE' AND c6.VALUE = f.MAIN_OFFER_TYPE
LEFT JOIN c c7 ON c7.FEATURE = 'PAYMENT_METHOD' AND c7.VALUE = f.PAYMENT_METHOD
LEFT JOIN c c8 ON c8.FEATURE = 'MONTH_OF_YEAR' AND c8.VALUE = f.MONTH_OF_YEAR
WHERE f.SAMPLE_ROLE = 'Treino'
   OR (f.SAMPLE_ROLE IN ('Teste', 'Decisão') AND f.HAS_PROFILING_CONSENT AND f.SEGMENT_CODE NOT IN ('CORP', 'PUB'));

-- -----------------------------------------------------------------------------
-- CHURN_MODEL_OUTPUT: what the procedure writes for every row (the training rows too, to compare
-- what the model learned with the generator's rules): the probability, its log-odds, and each
-- feature's Shapley value in log-odds (C_<feature>).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.CHURN_MODEL_OUTPUT (
    ROW_ID NUMBER(12,0) NOT NULL COMMENT 'Row of CHURN_MODEL_INPUT',
    PROBABILITY FLOAT NOT NULL COMMENT 'Probability of leaving within two months',
    MARGIN FLOAT NOT NULL COMMENT 'Its log-odds: BASE_MARGIN plus every C_ column',
    BASE_MARGIN FLOAT NOT NULL COMMENT 'The average customer''s log-odds (the model''s expected value)',
    C_SEGMENT_CODE FLOAT, C_BRAND FLOAT, C_REGION FLOAT, C_DISTRICT FLOAT, C_HOME_CELL_CUSTOMERS FLOAT, C_TENURE_MONTHS FLOAT,
    C_REVENUE_3M_EUR FLOAT, C_MAIN_OFFERING_CODE FLOAT, C_MAIN_OFFER_TYPE FLOAT, C_MAIN_MINIMUM_TERM_MONTHS FLOAT, C_MOBILE_LINES FLOAT,
    C_HAS_BROADBAND FLOAT, C_HAS_TV FLOAT, C_TV_PACKS FLOAT, C_IN_COMMITMENT FLOAT, C_MONTHS_TO_COMMITMENT_END FLOAT, C_PLAN_CHANGE_12M FLOAT,
    C_MONTHS_OVER_ALLOWANCE_3M FLOAT, C_LATE_BILLS_6M FLOAT, C_UNPAID_PAST_DUE FLOAT, C_CREDIT_SCORE FLOAT, C_PAYMENT_METHOD FLOAT,
    C_HAS_APP_ACCOUNT FLOAT, C_IS_LOYALTY_MEMBER FLOAT, C_TICKETS_6M FLOAT, C_OUTAGE_DAYS_6M FLOAT, C_CONTACTS_6M FLOAT,
    C_COVERAGE_CONTACTS_6M FLOAT, C_MONTH_OF_YEAR FLOAT,
    CONSTRAINT PK_CHURN_MODEL_OUTPUT PRIMARY KEY (ROW_ID) RELY
) COMMENT = 'Churn explained: the explained churn model''s probability and Shapley values (log-odds) for every row it learned from or scored';

-- -----------------------------------------------------------------------------
-- TRAIN_CHURN_EXPLAINED: trains the model, logs it in the Model Registry and writes
-- CHURN_MODEL_OUTPUT. Returns a summary.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE PROCEDURE SID_ANALYTICS.SEMANTIC.TRAIN_CHURN_EXPLAINED()
RETURNS VARCHAR
LANGUAGE PYTHON
RUNTIME_VERSION = '3.12'
PACKAGES = ('snowflake-snowpark-python', 'snowflake-ml-python', 'xgboost', 'pandas', 'numpy', 'scikit-learn')
HANDLER = 'run'
COMMENT = 'Churn explained: trains the explained churn model (XGBoost), logs it in the Model Registry with explanations on, and writes every test and decision row''s probability and Shapley values'
EXECUTE AS CALLER
AS
$$
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from snowflake.ml.model import model_signature
from snowflake.ml.registry import Registry
from snowflake.snowpark.functions import col

DB, SCHEMA = "SID_ANALYTICS", "SEMANTIC"
FEATURES = ["SEGMENT_CODE", "BRAND", "REGION", "DISTRICT", "HOME_CELL_CUSTOMERS", "TENURE_MONTHS", "REVENUE_3M_EUR",
            "MAIN_OFFERING_CODE", "MAIN_OFFER_TYPE", "MAIN_MINIMUM_TERM_MONTHS", "MOBILE_LINES", "HAS_BROADBAND", "HAS_TV",
            "TV_PACKS", "IN_COMMITMENT", "MONTHS_TO_COMMITMENT_END", "PLAN_CHANGE_12M", "MONTHS_OVER_ALLOWANCE_3M",
            "LATE_BILLS_6M", "UNPAID_PAST_DUE", "CREDIT_SCORE", "PAYMENT_METHOD", "HAS_APP_ACCOUNT", "IS_LOYALTY_MEMBER",
            "TICKETS_6M", "OUTAGE_DAYS_6M", "CONTACTS_6M", "COVERAGE_CONTACTS_6M", "MONTH_OF_YEAR"]
PARAMS = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist", max_depth=4, learning_rate=0.05,
              min_child_weight=20, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=20261124, n_jobs=-1)
MODEL_NAME, VERSION = "CHURN_EXPLAINED_MODEL", "V1"


def frame(df):
    return df[FEATURES].astype("float64")


def run(session):
    inp = session.table(f"{DB}.{SCHEMA}.CHURN_MODEL_INPUT")
    train = (inp.filter(col("SAMPLE_ROLE") == "Treino").select(["ROW_ID", "CHURN_NEXT_2M"] + FEATURES).to_pandas()
             .sort_values("ROW_ID").reset_index(drop=True))   # a fixed order, so the seeded hold-out is the same rows
    x, y = frame(train), train["CHURN_NEXT_2M"].astype(int)

    # How many trees: as many as a seeded 15% of the training rows still improve on.
    hold = np.random.default_rng(20261124).random(len(x)) < 0.15
    probe = xgb.XGBClassifier(n_estimators=1500, early_stopping_rounds=50, **PARAMS)
    probe.fit(x[~hold], y[~hold], eval_set=[(x[hold], y[hold])], verbose=False)
    trees = probe.best_iteration + 1
    holdout_auc = roc_auc_score(y[hold], probe.predict_proba(x[hold])[:, 1])
    model = xgb.XGBClassifier(n_estimators=trees, **PARAMS)
    model.fit(x, y, verbose=False)

    # The Model Registry: the model and its EXPLAIN function, callable from SQL.
    reg = Registry(session=session, database_name=DB, schema_name=SCHEMA)
    if any(m.name == MODEL_NAME for m in reg.models()):
        # its monitor (2r_model_monitoring.sql) goes first; 2r creates it again on the new version
        session.sql(f"DROP MODEL MONITOR IF EXISTS {DB}.{SCHEMA}.CHURN_EXPLAINED_MONITOR").collect()
        reg.delete_model(MODEL_NAME)
    sample = x.head(100)
    reg.log_model(model, model_name=MODEL_NAME, version_name=VERSION,
                  signatures={"predict": model_signature.infer_signature(sample, model.predict(sample)),
                              "predict_proba": model_signature.infer_signature(sample, model.predict_proba(sample))},
                  options={"enable_explainability": True},
                  comment="Churn explained: XGBoost on the 29 features of FCT_NBA_FEATURE, codes from CHURN_MODEL_CODE")

    # Every row: probability, log-odds and exact TreeSHAP values, in batches.
    booster = model.get_booster()
    session.sql(f"TRUNCATE TABLE {DB}.{SCHEMA}.CHURN_MODEL_OUTPUT").collect()
    scored = 0
    rows = inp.select(["ROW_ID"] + FEATURES)
    for batch in rows.to_pandas_batches():
        if batch.empty:
            continue
        m = xgb.DMatrix(frame(batch), missing=np.nan)
        contrib = booster.predict(m, pred_contribs=True)
        margin = booster.predict(m, output_margin=True)
        out = pd.DataFrame(contrib[:, :-1], columns=["C_" + f for f in FEATURES])
        out.insert(0, "BASE_MARGIN", contrib[:, -1])
        out.insert(0, "MARGIN", margin)
        out.insert(0, "PROBABILITY", 1 / (1 + np.exp(-margin)))
        out.insert(0, "ROW_ID", batch["ROW_ID"].astype("int64").values)
        session.write_pandas(out, "CHURN_MODEL_OUTPUT", database=DB, schema=SCHEMA, auto_create_table=False, overwrite=False)
        scored += len(out)
    base = float(contrib[0, -1]) if scored else 0.0
    session.sql(f"""CREATE OR REPLACE TABLE {DB}.{SCHEMA}.CHURN_MODEL_RUN (
        MODEL_NAME    VARCHAR       NOT NULL COMMENT 'Model in the Model Registry',
        MODEL_VERSION VARCHAR       NOT NULL COMMENT 'Its version',
        TRAINED_AT    TIMESTAMP_NTZ NOT NULL COMMENT 'When it was trained (UTC)',
        TREES         NUMBER(5,0)   NOT NULL COMMENT 'Trees: as many as the hold-out rows still improved on',
        HOLDOUT_AUC   FLOAT         NOT NULL COMMENT 'Area under the ROC curve on the seeded 15% of training rows held out to count the trees',
        TRAINING_ROWS NUMBER(12,0)  NOT NULL COMMENT 'Customer-months it learned from',
        SCORED_ROWS   NUMBER(12,0)  NOT NULL COMMENT 'Rows scored and explained (training, test and decision)',
        BASE_MARGIN   FLOAT         NOT NULL COMMENT 'The average customer''s log-odds of leaving (the explanations'' starting point)',
        PARAMETERS    VARCHAR       NOT NULL COMMENT 'XGBoost parameters'
    ) COMMENT = 'Churn explained: the explained churn model''s training run'
    AS SELECT '{DB}.{SCHEMA}.{MODEL_NAME}', '{VERSION}', SYSDATE(), {trees}, {holdout_auc:.6f}, {len(x)}, {scored}, {base:.9f},
              '{", ".join(f"{k}={v}" for k, v in PARAMS.items() if k != "n_jobs")}'""").collect()
    return (f"churn explained: {trees} trees, hold-out AUC {holdout_auc:.4f}, {len(x)} training rows, "
            f"{scored} rows scored, model {DB}.{SCHEMA}.{MODEL_NAME} {VERSION}")
$$;

CALL SID_ANALYTICS.SEMANTIC.TRAIN_CHURN_EXPLAINED();

-- -----------------------------------------------------------------------------
-- FCT_CHURN_EXPLAINED_TEST: the test rows with the three scores side by side: the explained
-- model, NBA_CHURN_MODEL (FCT_CHURN_TEST) and the ceiling, the generator's own probability of a
-- voluntary departure in the two following months, each with its decile.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CHURN_EXPLAINED_TEST (
    MONTH_START          DATE         NOT NULL COMMENT 'Test month whose end the features describe (July or August 2026)',
    CUSTOMER_ID          NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    IS_CHURNED_NEXT_2M   BOOLEAN      NOT NULL COMMENT 'Left in either of the two following months',
    PROBABILITY          FLOAT        NOT NULL COMMENT 'The explained model''s probability of leaving within two months',
    DECILE               NUMBER(2,0)  NOT NULL COMMENT 'Its decile among the test rows: 1 (least likely to leave) to 10',
    CURRENT_SCORE        FLOAT        NOT NULL COMMENT 'NBA_CHURN_MODEL''s score (FCT_CHURN_TEST)',
    CURRENT_DECILE       NUMBER(2,0)  NOT NULL COMMENT 'Its decile (FCT_CHURN_TEST)',
    CEILING_PROBABILITY  FLOAT        NOT NULL COMMENT 'The generator''s own probability of a voluntary departure in the two following months (SID_RAW.SYNTH.W_CHURN_MONTH): what no model can reach',
    CEILING_DECILE       NUMBER(2,0)  NOT NULL COMMENT 'Its decile',
    CONSTRAINT PK_FCT_CHURN_EXPLAINED_TEST PRIMARY KEY (CUSTOMER_ID, MONTH_START) RELY
) COMMENT = 'Churn explained: the test months scored by the explained model, by NBA_CHURN_MODEL and by the generator''s own odds, with who left'
AS
WITH h AS (
    -- The generator's customer number to SID's customer ID (SID_RAW.SYNTH.SYN_ID with the CUSTOMER code, 105).
    SELECT 105 * 10000000000000 + CUST_N AS CUSTOMER_ID, MONTH_START, HAZARD FROM SID_RAW.SYNTH.W_CHURN_MONTH
), t AS (
    SELECT i.MONTH_START, i.CUSTOMER_ID, i.CHURN_NEXT_2M = 1 AS LEFT_, o.PROBABILITY, c.MODEL_SCORE, c.CHURN_DECILE,
           1 - (1 - COALESCE(h1.HAZARD, 0)) * (1 - COALESCE(h2.HAZARD, 0)) AS CEILING
    FROM SID_ANALYTICS.SEMANTIC.CHURN_MODEL_INPUT i
    JOIN SID_ANALYTICS.SEMANTIC.CHURN_MODEL_OUTPUT o ON o.ROW_ID = i.ROW_ID
    JOIN SID_ANALYTICS.SEMANTIC.FCT_CHURN_TEST c ON c.CUSTOMER_ID = i.CUSTOMER_ID AND c.MONTH_START = i.MONTH_START
    LEFT JOIN h h1 ON h1.CUSTOMER_ID = i.CUSTOMER_ID AND h1.MONTH_START = DATEADD(month, 1, i.MONTH_START)
    LEFT JOIN h h2 ON h2.CUSTOMER_ID = i.CUSTOMER_ID AND h2.MONTH_START = DATEADD(month, 2, i.MONTH_START)
    WHERE i.SAMPLE_ROLE = 'Teste'
)
SELECT MONTH_START, CUSTOMER_ID, LEFT_, PROBABILITY, NTILE(10) OVER (ORDER BY PROBABILITY, CUSTOMER_ID, MONTH_START),
       MODEL_SCORE, CHURN_DECILE, CEILING, NTILE(10) OVER (ORDER BY CEILING, CUSTOMER_ID, MONTH_START)
FROM t
ORDER BY MONTH_START, CUSTOMER_ID;

-- -----------------------------------------------------------------------------
-- FCT_CHURN_GAIN: the gain curves: of the test months' leavers, the share each model finds among
-- the given share of customers it ranks most at risk.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CHURN_GAIN (
    MODEL            VARCHAR     NOT NULL COMMENT 'Modelo explicado (the explained model), Modelo atual (NBA_CHURN_MODEL) or Teto (the generator''s own odds)',
    PCT_CONTACTED    NUMBER(3,0) NOT NULL COMMENT 'Share of the test customers, ranked most at risk first, %',
    PCT_LEAVERS      FLOAT       NOT NULL COMMENT 'Share of the test months'' leavers among them, %',
    CONSTRAINT PK_FCT_CHURN_GAIN PRIMARY KEY (MODEL, PCT_CONTACTED) RELY
) COMMENT = 'Churn explained: gain curves of the explained model, NBA_CHURN_MODEL and the ceiling on the test months'
AS
WITH s AS (
    SELECT 'Modelo explicado' AS MODEL, PROBABILITY AS SCORE, IS_CHURNED_NEXT_2M AS LEFT_, CUSTOMER_ID, MONTH_START FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_EXPLAINED_TEST
    UNION ALL SELECT 'Modelo atual', CURRENT_SCORE, IS_CHURNED_NEXT_2M, CUSTOMER_ID, MONTH_START FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_EXPLAINED_TEST
    UNION ALL SELECT 'Teto', CEILING_PROBABILITY, IS_CHURNED_NEXT_2M, CUSTOMER_ID, MONTH_START FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_EXPLAINED_TEST
), r AS (
    SELECT MODEL, LEFT_, CEIL(100 * ROW_NUMBER() OVER (PARTITION BY MODEL ORDER BY SCORE DESC, CUSTOMER_ID, MONTH_START) / COUNT(*) OVER (PARTITION BY MODEL)) AS PCT
    FROM s
), p AS (
    SELECT MODEL, PCT, COUNT_IF(LEFT_) AS N FROM r GROUP BY 1, 2
)
SELECT MODEL, PCT, 100 * SUM(N) OVER (PARTITION BY MODEL ORDER BY PCT) / SUM(N) OVER (PARTITION BY MODEL)
FROM p;

-- -----------------------------------------------------------------------------
-- The labelled rows (training and test) as one row per feature, with its value and Shapley value:
-- CHURN_LABELLED_CONTRIBUTION, an intermediate of FCT_CHURN_DRIVER, FCT_CHURN_RULE_CHECK and the
-- beeswarm sample.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.CHURN_LABELLED_CONTRIBUTION (
    ROW_ID        NUMBER(12,0) NOT NULL COMMENT 'Row of CHURN_MODEL_INPUT',
    SAMPLE_ROLE   VARCHAR      NOT NULL COMMENT 'Treino or Teste',
    FEATURE       VARCHAR      NOT NULL COMMENT 'Feature (a column of FCT_NBA_FEATURE)',
    VALUE_NUMBER  FLOAT        COMMENT 'The value the model read (a code for a text feature)',
    CONTRIBUTION  FLOAT        NOT NULL COMMENT 'Shapley value, log-odds',
    CONSTRAINT PK_CHURN_LABELLED_CONTRIBUTION PRIMARY KEY (ROW_ID, FEATURE) RELY
) COMMENT = 'Churn explained: each labelled row''s Shapley value per feature, long form'
AS
WITH c AS (
    SELECT i.SAMPLE_ROLE, o.* FROM SID_ANALYTICS.SEMANTIC.CHURN_MODEL_OUTPUT o
    JOIN SID_ANALYTICS.SEMANTIC.CHURN_MODEL_INPUT i ON i.ROW_ID = o.ROW_ID
    WHERE i.SAMPLE_ROLE IN ('Treino', 'Teste')
), cl AS (
    SELECT ROW_ID, SAMPLE_ROLE, SUBSTR(FEATURE, 3) AS FEATURE, CONTRIBUTION
    FROM c UNPIVOT (CONTRIBUTION FOR FEATURE IN (C_SEGMENT_CODE, C_BRAND, C_REGION, C_DISTRICT, C_HOME_CELL_CUSTOMERS, C_TENURE_MONTHS,
        C_REVENUE_3M_EUR, C_MAIN_OFFERING_CODE, C_MAIN_OFFER_TYPE, C_MAIN_MINIMUM_TERM_MONTHS, C_MOBILE_LINES, C_HAS_BROADBAND, C_HAS_TV,
        C_TV_PACKS, C_IN_COMMITMENT, C_MONTHS_TO_COMMITMENT_END, C_PLAN_CHANGE_12M, C_MONTHS_OVER_ALLOWANCE_3M, C_LATE_BILLS_6M,
        C_UNPAID_PAST_DUE, C_CREDIT_SCORE, C_PAYMENT_METHOD, C_HAS_APP_ACCOUNT, C_IS_LOYALTY_MEMBER, C_TICKETS_6M, C_OUTAGE_DAYS_6M,
        C_CONTACTS_6M, C_COVERAGE_CONTACTS_6M, C_MONTH_OF_YEAR))
), v AS (
    SELECT ROW_ID, FEATURE, VALUE_NUMBER
    FROM (SELECT * EXCLUDE (CUSTOMER_ID, MONTH_START, SAMPLE_ROLE, CHURN_NEXT_2M) FROM SID_ANALYTICS.SEMANTIC.CHURN_MODEL_INPUT WHERE SAMPLE_ROLE IN ('Treino', 'Teste'))
    UNPIVOT INCLUDE NULLS (VALUE_NUMBER FOR FEATURE IN (SEGMENT_CODE, BRAND, REGION, DISTRICT, HOME_CELL_CUSTOMERS, TENURE_MONTHS,
        REVENUE_3M_EUR, MAIN_OFFERING_CODE, MAIN_OFFER_TYPE, MAIN_MINIMUM_TERM_MONTHS, MOBILE_LINES, HAS_BROADBAND, HAS_TV,
        TV_PACKS, IN_COMMITMENT, MONTHS_TO_COMMITMENT_END, PLAN_CHANGE_12M, MONTHS_OVER_ALLOWANCE_3M, LATE_BILLS_6M,
        UNPAID_PAST_DUE, CREDIT_SCORE, PAYMENT_METHOD, HAS_APP_ACCOUNT, IS_LOYALTY_MEMBER, TICKETS_6M, OUTAGE_DAYS_6M,
        CONTACTS_6M, COVERAGE_CONTACTS_6M, MONTH_OF_YEAR))
)
SELECT cl.ROW_ID, cl.SAMPLE_ROLE, cl.FEATURE, v.VALUE_NUMBER, cl.CONTRIBUTION
FROM cl JOIN v ON v.ROW_ID = cl.ROW_ID AND v.FEATURE = cl.FEATURE;

-- -----------------------------------------------------------------------------
-- FCT_CHURN_DRIVER: what the explained model weighs, feature by feature: its mean absolute Shapley
-- value over the labelled rows, and the generator's rule the feature stands for, if any.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CHURN_DRIVER (
    FEATURE             VARCHAR     NOT NULL COMMENT 'Feature (a column of FCT_NBA_FEATURE)',
    DRIVER_RANK         NUMBER(3,0) NOT NULL COMMENT 'Rank by mean absolute Shapley value, 1 the most',
    MEAN_ABS_CONTRIBUTION FLOAT     NOT NULL COMMENT 'Mean absolute Shapley value over the training and test rows, log-odds',
    SHARE               FLOAT       NOT NULL COMMENT 'Its share of the features'' mean absolute Shapley values (they add up to 1)',
    MEAN_FACTOR_UP      FLOAT       COMMENT 'The mean factor on the odds where the feature raises the risk (e to the mean positive Shapley value)',
    MEAN_FACTOR_DOWN    FLOAT       COMMENT 'The mean factor where it lowers the risk',
    GENERATOR_RULE      VARCHAR     COMMENT 'What the data''s generator did with it: the rule the feature carries or stands for; NULL when the generator did not use it',
    CONSTRAINT PK_FCT_CHURN_DRIVER PRIMARY KEY (FEATURE) RELY
) COMMENT = 'Churn explained: what the explained churn model weighs, feature by feature, against what the data''s generator used'
AS
WITH a AS (
    SELECT FEATURE, AVG(ABS(CONTRIBUTION)) AS M,
           EXP(AVG(IFF(CONTRIBUTION > 0, CONTRIBUTION, NULL))) AS UP, EXP(AVG(IFF(CONTRIBUTION < 0, CONTRIBUTION, NULL))) AS DOWN
    FROM SID_ANALYTICS.SEMANTIC.CHURN_LABELLED_CONTRIBUTION GROUP BY 1
), rules (FEATURE, RULE) AS (
    SELECT * FROM VALUES
    ('SEGMENT_CODE', 'Base rate by kind of customer: 0.70% a month for fixed bundles, 1.00% mobile postpaid and sole traders, 1.10% prepaid, 0.80% SMEs'),
    ('MAIN_OFFERING_CODE', 'Stands for the kind of customer and whether the plan has a minimum term: the base rate, ×0.25 inside a term and ×1.40 after one'),
    ('MAIN_OFFER_TYPE', 'Stands for the kind of customer (the base rate: bundles 0.70%, mobile 1.00%, prepaid 1.10% a month)'),
    ('IN_COMMITMENT', 'Inside a minimum term ×0.25'),
    ('MONTHS_TO_COMMITMENT_END', 'Inside a minimum term ×0.25; after one ends, ×1.40. A term renews for another 24 months only by a signed contract, each a contract in SID: an accepted retention offer (36% of residential bundle, sole-trader and SME term ends) or, for large companies and public bodies, the renewal their account manager negotiates (every term end of a customer who stays, 99.7% of them); 36% of all term ends renew'),
    ('MAIN_MINIMUM_TERM_MONTHS', 'A plan with a minimum term: ×0.25 inside it, ×1.40 once it ended'),
    ('BRAND', 'A month on a Floco plan, the digital-only brand, ×1.60 (a move to Floco also ends the minimum term)'),
    ('MONTH_OF_YEAR', 'February and March ×1.35 for a customer sent the yearly price-update letter; competitors'' campaigns ×1.10 in September, ×1.05 in October, ×1.15 in November and December'),
    ('CREDIT_SCORE', 'Terminations for non-payment: 0.05% a month, five times that below a credit score of 500'),
    ('LATE_BILLS_6M', 'Stands for payment behaviour, which raises the risk of a termination for non-payment'),
    ('UNPAID_PAST_DUE', 'Terminations for non-payment: a customer who stops paying is suspended about two months after the first unpaid bill falls due, which counts as leaving'),
    ('OUTAGE_DAYS_6M', 'Stands for the customer''s experience of the network: ×0.70 to ×1.60 (the trait itself is hidden)'),
    ('COVERAGE_CONTACTS_6M', 'Stands for the customer''s experience of the network: ×0.70 to ×1.60 (the trait itself is hidden)'),
    ('TICKETS_6M', 'Stands for the customer''s experience of the network: ×0.70 to ×1.60 (the trait itself is hidden)'),
    ('DISTRICT', 'Stands for how urban the customer is, which sets the pull of DIGI''s launch (from November 2024)'),
    ('HOME_CELL_CUSTOMERS', 'Stands for how urban the customer is, which sets the pull of DIGI''s launch (from November 2024)')
)
SELECT a.FEATURE, ROW_NUMBER() OVER (ORDER BY a.M DESC), a.M, a.M / SUM(a.M) OVER (), a.UP, a.DOWN, r.RULE
FROM a LEFT JOIN rules r ON r.FEATURE = a.FEATURE;

-- -----------------------------------------------------------------------------
-- FCT_CHURN_RULE_CHECK: did the model learn the generator's rules? Each rule compares two groups of
-- labelled rows (training and test) matched on what else the generator used, so that the groups
-- differ only by the rule: the same offering, or the same segment and commitment state. Within
-- each matched cell the two groups' odds of leaving are compared, as observed (the share who left)
-- and as the model has them (its mean probability), and the cells are pooled weighted by their
-- smaller group (a Mantel-Haenszel-like average of log odds ratios). The generator's factor is on
-- the monthly hazard; over two months and at these rates it is close to the factor on the odds.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CHURN_RULE_CHECK (
    RULE_ORDER        NUMBER(2,0)  NOT NULL COMMENT 'Order on the page',
    RULE              VARCHAR      NOT NULL COMMENT 'The rule, e.g. Marca Floco',
    GROUP_A           VARCHAR      NOT NULL COMMENT 'The group the factor applies to',
    GROUP_B           VARCHAR      NOT NULL COMMENT 'The group it is compared with',
    MATCHED_ON        VARCHAR      NOT NULL COMMENT 'What the two groups are matched on',
    GENERATOR_FACTOR  FLOAT        NOT NULL COMMENT 'The factor on the monthly odds of leaving the generator applied (02_world_30_subscriptions.sql)',
    OBSERVED_FACTOR   FLOAT        COMMENT 'The factor in the data: group A''s odds of leaving over group B''s, matched; NULL with too few leavers',
    MODEL_FACTOR      FLOAT        NOT NULL COMMENT 'The factor the model learned: its odds for group A over group B, matched the same way',
    ROWS_A            NUMBER(12,0) NOT NULL COMMENT 'Labelled rows in group A, in matched cells',
    ROWS_B            NUMBER(12,0) NOT NULL COMMENT 'Labelled rows in group B, in matched cells',
    WHY_THEY_DIFFER   VARCHAR      NOT NULL COMMENT 'Why the data''s factor differs from the generator''s, as the generator''s hidden state shows it',
    CONSTRAINT PK_FCT_CHURN_RULE_CHECK PRIMARY KEY (RULE) RELY
) COMMENT = 'Churn explained: the data generator''s churn rules against the factors in the data and the ones the explained model learned, in matched groups'
AS
WITH f AS (
    SELECT n.BRAND, n.SEGMENT_CODE, n.IN_COMMITMENT, COALESCE(n.MAIN_MINIMUM_TERM_MONTHS, 0) > 0 AS HAS_TERM, n.MAIN_OFFERING_CODE,
           n.CHURN_NEXT_2M AS Y, o.PROBABILITY AS P
    FROM SID_ANALYTICS.SEMANTIC.CHURN_MODEL_INPUT i
    JOIN SID_ANALYTICS.SEMANTIC.CHURN_MODEL_OUTPUT o ON o.ROW_ID = i.ROW_ID
    JOIN SID_ANALYTICS.SEMANTIC.FCT_NBA_FEATURE n ON n.CUSTOMER_ID = i.CUSTOMER_ID AND n.MONTH_START = i.MONTH_START
    WHERE i.SAMPLE_ROLE IN ('Treino', 'Teste')
), rules (RULE_ORDER, RULE, GROUP_A, GROUP_B, MATCHED_ON, GENERATOR_FACTOR, WHY) AS (
    SELECT * FROM VALUES
    -- Inside a term against after it: 0.25 over 1.40.
    (1, 'Em fidelização', 'Inside a minimum term', 'Its term ended', 'The same offering', 0.1786,
     'SID records each renewal of a minimum term as a contract of its own, so a customer in commitment in SID is one the generator had in a term; what is left is the mix of hidden traits, such as price sensitivity, in each group'),
    (2, 'Marca Floco', 'Floco', 'SnowTelco', 'The same segment, commitment state and kind of plan', 1.60,
     'Floco''s customers are also more price-sensitive (0.69 against 0.44), a trait the generator multiplies in and SID does not hold'),
    -- The base rates: prepaid 1.10% and mobile postpaid 1.00% a month, over fixed bundles' 0.70%.
    (3, 'Pré-pago', 'Prepaid', 'Mobile postpaid', 'Plans without a minimum term, the same brand', 1.10,
     'Prepaid customers are also more price-sensitive (0.63 against 0.44), a trait the generator multiplies in and SID does not hold'),
    (4, 'Pacotes fixos', 'Fixed bundles', 'Mobile postpaid', 'The same commitment state, kind of plan and brand', 0.70,
     'Close: few bundles are without a minimum term, so the matched groups are small')
), g AS (
    -- Each row's group (A, B or none) and matched cell for every rule.
    SELECT r.RULE, f.Y, f.P,
           CASE r.RULE_ORDER
             WHEN 1 THEN IFF(f.HAS_TERM, IFF(f.IN_COMMITMENT, 'A', 'B'), NULL)
             WHEN 2 THEN IFF(f.BRAND = 'Floco', 'A', 'B')
             WHEN 3 THEN IFF(NOT f.HAS_TERM, CASE f.SEGMENT_CODE WHEN 'RES_PREPAID' THEN 'A' WHEN 'RES_MOBILE' THEN 'B' END, NULL)
             WHEN 4 THEN CASE f.SEGMENT_CODE WHEN 'RES_BUNDLE' THEN 'A' WHEN 'RES_MOBILE' THEN 'B' END
           END AS GRP,
           CASE r.RULE_ORDER
             WHEN 1 THEN f.MAIN_OFFERING_CODE
             WHEN 2 THEN f.SEGMENT_CODE || '|' || f.IN_COMMITMENT::VARCHAR || '|' || f.HAS_TERM::VARCHAR
             WHEN 3 THEN f.BRAND
             WHEN 4 THEN f.IN_COMMITMENT::VARCHAR || '|' || f.HAS_TERM::VARCHAR || '|' || f.BRAND
           END AS CELL
    FROM f CROSS JOIN rules r
), c AS (
    SELECT RULE, CELL,
           COUNT_IF(GRP = 'A') AS NA, COUNT_IF(GRP = 'B') AS NB,
           AVG(IFF(GRP = 'A', Y, NULL)) AS YA, AVG(IFF(GRP = 'B', Y, NULL)) AS YB,
           AVG(IFF(GRP = 'A', P, NULL)) AS PA, AVG(IFF(GRP = 'B', P, NULL)) AS PB
    FROM g WHERE GRP IS NOT NULL GROUP BY 1, 2
    HAVING NA >= 100 AND NB >= 100
), w AS (
    SELECT RULE, NA, NB, LEAST(NA, NB) AS W,
           IFF(YA > 0 AND YB > 0, LN(YA / (1 - YA)) - LN(YB / (1 - YB)), NULL) AS LOR_OBSERVED,
           LN(PA / (1 - PA)) - LN(PB / (1 - PB)) AS LOR_MODEL
    FROM c
)
SELECT r.RULE_ORDER, r.RULE, r.GROUP_A, r.GROUP_B, r.MATCHED_ON, r.GENERATOR_FACTOR,
       EXP(SUM(IFF(w.LOR_OBSERVED IS NULL, 0, w.W * w.LOR_OBSERVED)) / NULLIF(SUM(IFF(w.LOR_OBSERVED IS NULL, 0, w.W)), 0)),
       EXP(SUM(w.W * w.LOR_MODEL) / SUM(w.W)),
       SUM(w.NA), SUM(w.NB), r.WHY
FROM rules r JOIN w ON w.RULE = r.RULE
GROUP BY 1, 2, 3, 4, 5, 6, r.WHY;

-- -----------------------------------------------------------------------------
-- FCT_CHURN_SHAP_SAMPLE: the beeswarm: for a seeded sample of 1,500 test rows, the Shapley value
-- of each of the 12 features the model weighs most, and where the row's value sits among the
-- sample's (0 the lowest, 1 the highest; for a text feature, by its code, the value's churn rank).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CHURN_SHAP_SAMPLE (
    SAMPLE_ROW     NUMBER(6,0) NOT NULL COMMENT 'Row of the sample, 1 to 1,500',
    FEATURE        VARCHAR     NOT NULL COMMENT 'Feature (one of the 12 the model weighs most, FCT_CHURN_DRIVER)',
    DRIVER_RANK    NUMBER(3,0) NOT NULL COMMENT 'Its rank in FCT_CHURN_DRIVER',
    CONTRIBUTION   FLOAT       NOT NULL COMMENT 'Shapley value, log-odds',
    FACTOR         FLOAT       NOT NULL COMMENT 'The factor on the odds, e to the Shapley value',
    VALUE_RANK     FLOAT       COMMENT 'Where the row''s value sits among the sample''s: 0 the lowest, 1 the highest; NULL when missing',
    CONSTRAINT PK_FCT_CHURN_SHAP_SAMPLE PRIMARY KEY (SAMPLE_ROW, FEATURE) RELY
) COMMENT = 'Churn explained: a sample of test rows'' Shapley values for the model''s main features (the beeswarm)'
AS
WITH s AS (
    SELECT ROW_ID, ROW_NUMBER() OVER (ORDER BY HASH(ROW_ID, 'beeswarm')) AS SAMPLE_ROW
    FROM SID_ANALYTICS.SEMANTIC.CHURN_MODEL_INPUT WHERE SAMPLE_ROLE = 'Teste'
    QUALIFY SAMPLE_ROW <= 1500
)
SELECT s.SAMPLE_ROW, c.FEATURE, d.DRIVER_RANK, c.CONTRIBUTION, EXP(c.CONTRIBUTION),
       IFF(c.VALUE_NUMBER IS NULL, NULL, PERCENT_RANK() OVER (PARTITION BY c.FEATURE ORDER BY c.VALUE_NUMBER))
FROM s
JOIN SID_ANALYTICS.SEMANTIC.CHURN_LABELLED_CONTRIBUTION c ON c.ROW_ID = s.ROW_ID
JOIN SID_ANALYTICS.SEMANTIC.FCT_CHURN_DRIVER d ON d.FEATURE = c.FEATURE AND d.DRIVER_RANK <= 12;

-- -----------------------------------------------------------------------------
-- FCT_CHURN_EXPLAINED: the explained model's churn risk for every active customer who allows
-- profiling, outside large companies and the public sector, at the end of the data, as
-- FCT_CHURN_SCORE has it from NBA_CHURN_MODEL.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CHURN_EXPLAINED (
    MONTH_START        DATE         NOT NULL COMMENT 'Month of the decision: the last month of the data',
    CUSTOMER_ID        NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    PROBABILITY        FLOAT        NOT NULL COMMENT 'Probability of leaving in the next two months, from the last complete month''s features',
    CHURN_DECILE       NUMBER(2,0)  NOT NULL COMMENT 'Decile of the probability by the test months'' bands: 1 (least likely to leave) to 10',
    ODDS_FACTOR        FLOAT        NOT NULL COMMENT 'The customer''s odds of leaving over the average customer''s: the product of their reasons'' factors',
    BASE_PROBABILITY   FLOAT        NOT NULL COMMENT 'The average customer''s probability, where the explanation starts',
    TOP_REASON         VARCHAR      NOT NULL COMMENT 'The feature that moves the customer''s odds most, either way',
    TOP_REASON_FACTOR  FLOAT        NOT NULL COMMENT 'Its factor on the odds',
    CURRENT_DECILE     NUMBER(2,0)  COMMENT 'NBA_CHURN_MODEL''s decile for the customer (FCT_CHURN_SCORE)',
    CONSTRAINT PK_FCT_CHURN_EXPLAINED PRIMARY KEY (MONTH_START, CUSTOMER_ID) RELY
) COMMENT = 'Churn explained: every active customer''s churn risk from the explained model, with the reason that moves it most (customers who allow profiling)'
AS
WITH cal AS (
    SELECT MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), band AS (
    SELECT DECILE, MIN(PROBABILITY) AS LOW FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_EXPLAINED_TEST GROUP BY 1
), d AS (
    SELECT i.CUSTOMER_ID, o.*
    FROM SID_ANALYTICS.SEMANTIC.CHURN_MODEL_INPUT i JOIN SID_ANALYTICS.SEMANTIC.CHURN_MODEL_OUTPUT o ON o.ROW_ID = i.ROW_ID
    WHERE i.SAMPLE_ROLE = 'Decisão'
), top AS (
    SELECT CUSTOMER_ID, SUBSTR(FEATURE, 3) AS FEATURE, CONTRIBUTION
    FROM d UNPIVOT (CONTRIBUTION FOR FEATURE IN (C_SEGMENT_CODE, C_BRAND, C_REGION, C_DISTRICT, C_HOME_CELL_CUSTOMERS, C_TENURE_MONTHS,
        C_REVENUE_3M_EUR, C_MAIN_OFFERING_CODE, C_MAIN_OFFER_TYPE, C_MAIN_MINIMUM_TERM_MONTHS, C_MOBILE_LINES, C_HAS_BROADBAND, C_HAS_TV,
        C_TV_PACKS, C_IN_COMMITMENT, C_MONTHS_TO_COMMITMENT_END, C_PLAN_CHANGE_12M, C_MONTHS_OVER_ALLOWANCE_3M, C_LATE_BILLS_6M,
        C_UNPAID_PAST_DUE, C_CREDIT_SCORE, C_PAYMENT_METHOD, C_HAS_APP_ACCOUNT, C_IS_LOYALTY_MEMBER, C_TICKETS_6M, C_OUTAGE_DAYS_6M,
        C_CONTACTS_6M, C_COVERAGE_CONTACTS_6M, C_MONTH_OF_YEAR))
    QUALIFY ROW_NUMBER() OVER (PARTITION BY CUSTOMER_ID ORDER BY ABS(CONTRIBUTION) DESC, FEATURE) = 1
), dec AS (
    SELECT d.CUSTOMER_ID, COALESCE(MAX(b.DECILE), 1) AS DECILE FROM d LEFT JOIN band b ON b.LOW <= d.PROBABILITY GROUP BY 1
)
SELECT cal.LAST_MONTH, d.CUSTOMER_ID, d.PROBABILITY, dec.DECILE, EXP(d.MARGIN - d.BASE_MARGIN), 1 / (1 + EXP(-d.BASE_MARGIN)),
       t.FEATURE, EXP(t.CONTRIBUTION), s.CHURN_DECILE
FROM d
JOIN dec ON dec.CUSTOMER_ID = d.CUSTOMER_ID
JOIN top t ON t.CUSTOMER_ID = d.CUSTOMER_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_CHURN_SCORE s ON s.CUSTOMER_ID = d.CUSTOMER_ID
CROSS JOIN cal
ORDER BY d.CUSTOMER_ID;

-- -----------------------------------------------------------------------------
-- FCT_CHURN_REASON: each scored customer's reasons, for the Customer 360: the six features that
-- move their odds most, either way, with the customer's value, and the rest together (OTHER).
-- The factors multiply from the average customer's odds to theirs.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CHURN_REASON (
    MONTH_START    DATE         NOT NULL COMMENT 'Month of the decision: the last month of the data',
    CUSTOMER_ID    NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    REASON_RANK    NUMBER(2,0)  NOT NULL COMMENT '1 to 6 by how much the feature moves the odds; 7 for the other features together',
    FEATURE        VARCHAR      NOT NULL COMMENT 'Feature (a column of FCT_NBA_FEATURE), or OTHER',
    VALUE_TEXT     VARCHAR      COMMENT 'The customer''s value of it, as FCT_NBA_FEATURE holds it; NULL for OTHER or a missing value',
    CONTRIBUTION   FLOAT        NOT NULL COMMENT 'Shapley value, log-odds (for OTHER, the sum of the rest)',
    FACTOR         FLOAT        NOT NULL COMMENT 'Its factor on the odds of leaving, e to the Shapley value',
    CONSTRAINT PK_FCT_CHURN_REASON PRIMARY KEY (MONTH_START, CUSTOMER_ID, REASON_RANK) RELY
) COMMENT = 'Churn explained: each scored customer''s reasons, the factors that take the average customer''s odds of leaving to theirs'
AS
WITH cal AS (
    SELECT MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), d AS (
    SELECT i.CUSTOMER_ID, i.MONTH_START AS FEATURE_MONTH, o.*
    FROM SID_ANALYTICS.SEMANTIC.CHURN_MODEL_INPUT i JOIN SID_ANALYTICS.SEMANTIC.CHURN_MODEL_OUTPUT o ON o.ROW_ID = i.ROW_ID
    WHERE i.SAMPLE_ROLE = 'Decisão'
), c AS (
    SELECT CUSTOMER_ID, FEATURE_MONTH, SUBSTR(FEATURE, 3) AS FEATURE, CONTRIBUTION,
           ROW_NUMBER() OVER (PARTITION BY CUSTOMER_ID ORDER BY ABS(CONTRIBUTION) DESC, FEATURE) AS RK
    FROM d UNPIVOT (CONTRIBUTION FOR FEATURE IN (C_SEGMENT_CODE, C_BRAND, C_REGION, C_DISTRICT, C_HOME_CELL_CUSTOMERS, C_TENURE_MONTHS,
        C_REVENUE_3M_EUR, C_MAIN_OFFERING_CODE, C_MAIN_OFFER_TYPE, C_MAIN_MINIMUM_TERM_MONTHS, C_MOBILE_LINES, C_HAS_BROADBAND, C_HAS_TV,
        C_TV_PACKS, C_IN_COMMITMENT, C_MONTHS_TO_COMMITMENT_END, C_PLAN_CHANGE_12M, C_MONTHS_OVER_ALLOWANCE_3M, C_LATE_BILLS_6M,
        C_UNPAID_PAST_DUE, C_CREDIT_SCORE, C_PAYMENT_METHOD, C_HAS_APP_ACCOUNT, C_IS_LOYALTY_MEMBER, C_TICKETS_6M, C_OUTAGE_DAYS_6M,
        C_CONTACTS_6M, C_COVERAGE_CONTACTS_6M, C_MONTH_OF_YEAR))
), v AS (
    SELECT CUSTOMER_ID, MONTH_START, FEATURE, VALUE_TEXT
    FROM (SELECT CUSTOMER_ID, MONTH_START, SEGMENT_CODE, BRAND, REGION, DISTRICT, HOME_CELL_CUSTOMERS::VARCHAR AS HOME_CELL_CUSTOMERS,
                 TENURE_MONTHS::VARCHAR AS TENURE_MONTHS, TO_VARCHAR(REVENUE_3M_EUR, '999990.00') AS REVENUE_3M_EUR,
                 MAIN_OFFERING_CODE, MAIN_OFFER_TYPE, MAIN_MINIMUM_TERM_MONTHS::VARCHAR AS MAIN_MINIMUM_TERM_MONTHS,
                 MOBILE_LINES::VARCHAR AS MOBILE_LINES, HAS_BROADBAND::VARCHAR AS HAS_BROADBAND, HAS_TV::VARCHAR AS HAS_TV,
                 TV_PACKS::VARCHAR AS TV_PACKS, IN_COMMITMENT::VARCHAR AS IN_COMMITMENT, MONTHS_TO_COMMITMENT_END::VARCHAR AS MONTHS_TO_COMMITMENT_END,
                 PLAN_CHANGE_12M::VARCHAR AS PLAN_CHANGE_12M, MONTHS_OVER_ALLOWANCE_3M::VARCHAR AS MONTHS_OVER_ALLOWANCE_3M,
                 LATE_BILLS_6M::VARCHAR AS LATE_BILLS_6M, UNPAID_PAST_DUE::VARCHAR AS UNPAID_PAST_DUE, CREDIT_SCORE::VARCHAR AS CREDIT_SCORE,
                 PAYMENT_METHOD, HAS_APP_ACCOUNT::VARCHAR AS HAS_APP_ACCOUNT, IS_LOYALTY_MEMBER::VARCHAR AS IS_LOYALTY_MEMBER,
                 TICKETS_6M::VARCHAR AS TICKETS_6M, OUTAGE_DAYS_6M::VARCHAR AS OUTAGE_DAYS_6M, CONTACTS_6M::VARCHAR AS CONTACTS_6M,
                 COVERAGE_CONTACTS_6M::VARCHAR AS COVERAGE_CONTACTS_6M, MONTH_OF_YEAR
          FROM SID_ANALYTICS.SEMANTIC.FCT_NBA_FEATURE WHERE SAMPLE_ROLE = 'Decisão')
    UNPIVOT INCLUDE NULLS (VALUE_TEXT FOR FEATURE IN (SEGMENT_CODE, BRAND, REGION, DISTRICT, HOME_CELL_CUSTOMERS, TENURE_MONTHS,
        REVENUE_3M_EUR, MAIN_OFFERING_CODE, MAIN_OFFER_TYPE, MAIN_MINIMUM_TERM_MONTHS, MOBILE_LINES, HAS_BROADBAND, HAS_TV,
        TV_PACKS, IN_COMMITMENT, MONTHS_TO_COMMITMENT_END, PLAN_CHANGE_12M, MONTHS_OVER_ALLOWANCE_3M, LATE_BILLS_6M,
        UNPAID_PAST_DUE, CREDIT_SCORE, PAYMENT_METHOD, HAS_APP_ACCOUNT, IS_LOYALTY_MEMBER, TICKETS_6M, OUTAGE_DAYS_6M,
        CONTACTS_6M, COVERAGE_CONTACTS_6M, MONTH_OF_YEAR))
)
SELECT cal.LAST_MONTH, c.CUSTOMER_ID, c.RK, c.FEATURE, TRIM(v.VALUE_TEXT), c.CONTRIBUTION, EXP(c.CONTRIBUTION)
FROM c
LEFT JOIN v ON v.CUSTOMER_ID = c.CUSTOMER_ID AND v.MONTH_START = c.FEATURE_MONTH AND v.FEATURE = c.FEATURE
CROSS JOIN cal
WHERE c.RK <= 6
UNION ALL
SELECT cal.LAST_MONTH, c.CUSTOMER_ID, 7, 'OTHER', NULL, SUM(c.CONTRIBUTION), EXP(SUM(c.CONTRIBUTION))
FROM c CROSS JOIN cal
WHERE c.RK > 6
GROUP BY 1, 2
ORDER BY 2, 3;

-- -----------------------------------------------------------------------------
-- CHURN_EXPLAINED_INFO: one row on the explained model: what it learned from, how it did on the
-- test months against NBA_CHURN_MODEL and the ceiling, and that its explanations add up.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.CHURN_EXPLAINED_INFO (
    MONTH_START              DATE          NOT NULL COMMENT 'Month of the decision: the last month of the data',
    MODEL_NAME               VARCHAR       NOT NULL COMMENT 'The model in the Model Registry',
    MODEL_VERSION            VARCHAR       NOT NULL COMMENT 'Its version',
    TRAINED_AT               TIMESTAMP_NTZ NOT NULL COMMENT 'When it was trained (UTC)',
    TREES                    NUMBER(5,0)   NOT NULL COMMENT 'Trees',
    TRAINING_ROWS            NUMBER(12,0)  NOT NULL COMMENT 'Customer-months it learned from (NBA_CHURN_MODEL''s)',
    TEST_ROWS                NUMBER(12,0)  NOT NULL COMMENT 'Customer-months of the test (NBA_CHURN_MODEL''s)',
    TEST_CHURN_RATE          NUMBER(6,4)   NOT NULL COMMENT 'Their share who left within two months',
    TEST_AUC                 NUMBER(6,4)   NOT NULL COMMENT 'The explained model''s area under the ROC curve on the test months',
    CURRENT_TEST_AUC         NUMBER(6,4)   NOT NULL COMMENT 'NBA_CHURN_MODEL''s, on the same rows',
    CEILING_TEST_AUC         NUMBER(6,4)   NOT NULL COMMENT 'The generator''s own odds'', on the same rows: the ceiling',
    TOP_DECILE_LIFT          NUMBER(6,2)   NOT NULL COMMENT 'The explained model''s tenth most at risk: their share of leavers over the test months'' share',
    CURRENT_TOP_DECILE_LIFT  NUMBER(6,2)   NOT NULL COMMENT 'NBA_CHURN_MODEL''s',
    CEILING_TOP_DECILE_LIFT  NUMBER(6,2)   NOT NULL COMMENT 'The ceiling''s',
    BASE_PROBABILITY         NUMBER(8,6)   NOT NULL COMMENT 'The average customer''s probability of leaving within two months, where every explanation starts',
    SCORED_CUSTOMERS         NUMBER(12,0)  NOT NULL COMMENT 'Active customers scored at the end of the data (those who allow profiling)',
    FEATURES                 NUMBER(3,0)   NOT NULL COMMENT 'Features the model reads',
    MAX_EXPLANATION_GAP      FLOAT         NOT NULL COMMENT 'Largest gap between a row''s log-odds and the average customer''s plus its Shapley values: the explanations add up when it is about 0',
    CONSTRAINT PK_CHURN_EXPLAINED_INFO PRIMARY KEY (MONTH_START) RELY
) COMMENT = 'Churn explained: how the explained churn model was trained and how it did on the test months, against NBA_CHURN_MODEL and the ceiling'
AS
WITH cal AS (
    SELECT MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), m AS (
    SELECT 'NEW' AS M, PROBABILITY AS P, IS_CHURNED_NEXT_2M AS Y, DECILE AS D, CUSTOMER_ID, MONTH_START FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_EXPLAINED_TEST
    UNION ALL SELECT 'CUR', CURRENT_SCORE, IS_CHURNED_NEXT_2M, CURRENT_DECILE, CUSTOMER_ID, MONTH_START FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_EXPLAINED_TEST
    UNION ALL SELECT 'CEIL', CEILING_PROBABILITY, IS_CHURNED_NEXT_2M, CEILING_DECILE, CUSTOMER_ID, MONTH_START FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_EXPLAINED_TEST
), rn AS (
    SELECT M, P, Y, ROW_NUMBER() OVER (PARTITION BY M ORDER BY P, CUSTOMER_ID, MONTH_START) AS RN FROM m
), r AS (
    -- Tied scores share their average rank (the Mann-Whitney form of the AUC).
    SELECT M, Y, AVG(RN) OVER (PARTITION BY M, P) AS AR FROM rn
), auc AS (
    SELECT M, (SUM(IFF(Y, AR, 0)) - COUNT_IF(Y) * (COUNT_IF(Y) + 1) / 2) / NULLIF(COUNT_IF(Y) * COUNT_IF(NOT Y), 0) AS AUC FROM r GROUP BY 1
), lift AS (
    SELECT M, AVG(IFF(D = 10, IFF(Y, 1, 0), NULL)) / NULLIF(AVG(IFF(Y, 1, 0)), 0) AS LIFT, COUNT(*) AS N, AVG(IFF(Y, 1, 0)) AS RATE FROM m GROUP BY 1
), gap AS (
    SELECT MAX(ABS(MARGIN - (BASE_MARGIN + C_SEGMENT_CODE + C_BRAND + C_REGION + C_DISTRICT + C_HOME_CELL_CUSTOMERS + C_TENURE_MONTHS
               + C_REVENUE_3M_EUR + C_MAIN_OFFERING_CODE + C_MAIN_OFFER_TYPE + C_MAIN_MINIMUM_TERM_MONTHS + C_MOBILE_LINES + C_HAS_BROADBAND
               + C_HAS_TV + C_TV_PACKS + C_IN_COMMITMENT + C_MONTHS_TO_COMMITMENT_END + C_PLAN_CHANGE_12M + C_MONTHS_OVER_ALLOWANCE_3M
               + C_LATE_BILLS_6M + C_UNPAID_PAST_DUE + C_CREDIT_SCORE + C_PAYMENT_METHOD + C_HAS_APP_ACCOUNT + C_IS_LOYALTY_MEMBER
               + C_TICKETS_6M + C_OUTAGE_DAYS_6M + C_CONTACTS_6M + C_COVERAGE_CONTACTS_6M + C_MONTH_OF_YEAR))) AS G
    FROM SID_ANALYTICS.SEMANTIC.CHURN_MODEL_OUTPUT
)
SELECT cal.LAST_MONTH, run.MODEL_NAME, run.MODEL_VERSION, run.TRAINED_AT, run.TREES, run.TRAINING_ROWS,
       ln.N, ROUND(ln.RATE, 4),
       ROUND(an.AUC, 4), ROUND(ac.AUC, 4), ROUND(ax.AUC, 4),
       ROUND(ln.LIFT, 2), ROUND(lc.LIFT, 2), ROUND(lx.LIFT, 2),
       ROUND(1 / (1 + EXP(-run.BASE_MARGIN)), 6),
       (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_EXPLAINED), 29, gap.G
FROM cal
CROSS JOIN SID_ANALYTICS.SEMANTIC.CHURN_MODEL_RUN run
JOIN auc an ON an.M = 'NEW' JOIN auc ac ON ac.M = 'CUR' JOIN auc ax ON ax.M = 'CEIL'
JOIN lift ln ON ln.M = 'NEW' JOIN lift lc ON lc.M = 'CUR' JOIN lift lx ON lx.M = 'CEIL'
CROSS JOIN gap;
