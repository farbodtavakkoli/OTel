-- =============================================================================
-- Semantic layer: collections early warning (SV_REVENUE)
-- Which bills will go to dunning, scored when each bill is issued, so that collections can act
-- before the due date instead of after it: a reminder, an offer of direct debit, a payment plan.
--   Features  what is known when the bill is issued: the bill (amount, payment method, an
--             early-termination fee on it, a final bill after the customer left), the customer
--             (segment, brand, tenure, the credit score on that day) and their payment history,
--             which the Feature Store serves: a feature view of every customer's history at the
--             start of each month (late bills, days late, direct debits that failed, dunning cases,
--             bills still overdue), refreshed daily as a dynamic table, joined to each bill as of
--             the day it was issued (a point-in-time join, so no bill learns from its own future).
--   Model     XGBoost, as in churn explained (2k_churn_explained.sql): trained on a tenth of the
--             bills due in the twelve months before the test months, as many trees as a seeded 15%
--             of them still improve on; logged in the Model Registry as COLLECTIONS_RISK_MODEL with
--             explanations on, so each score comes with its reasons (Shapley values).
--   Grading   on a tenth of the bills due in the ten months before the last month of the data,
--             against the rule collections uses today (the credit rating) and a ceiling: the
--             generator's own probability of a dunning case (02_world_72_collections.sql), from
--             each customer's hidden payment habit, the fraud and default it knows of, and the
--             random failure of a direct debit, which no model can see coming.
--   Action    every bill issued but not yet due at the end of the data, its risk decile by the test
--             months' bands, and a treatment for the riskiest tenth: a payment plan for those already
--             behind, direct debit offered to those who pay by reference, card or transfer, a
--             reminder for the rest. The deciles below hold the direct debits that fail at random
--             (8.5% at the first presentation, about 5% of bills reaching dunning) and the customers
--             who always pay: no treatment changes either.
-- SID records no collection calls or reminders, so the treatments are targeting, not measured
-- savings: the page shows how many dunning cases each share of bills holds, not what acting saves.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- STANDARD_NORMAL_CDF: Φ(z), for the ceiling (Abramowitz and Stegun 7.1.26, error under 1.5e-7).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION SID_ANALYTICS.SEMANTIC.STANDARD_NORMAL_CDF(Z FLOAT)
RETURNS FLOAT
COMMENT = 'Probability that a standard normal value is at most Z'
AS
$$
0.5 * (1 + SIGN(Z) * (1 - (((((1.061405429 * (1 / (1 + 0.3275911 * ABS(Z) / SQRT(2))) - 1.453152027) * (1 / (1 + 0.3275911 * ABS(Z) / SQRT(2)))
    + 1.421413741) * (1 / (1 + 0.3275911 * ABS(Z) / SQRT(2))) - 0.284496736) * (1 / (1 + 0.3275911 * ABS(Z) / SQRT(2))) + 0.254829592)
    * (1 / (1 + 0.3275911 * ABS(Z) / SQRT(2)))) * EXP(-Z * Z / 2)))
$$;

-- -----------------------------------------------------------------------------
-- COLLECTIONS_SPINE: the bills the model learns from, is tested on and scores, with what is known
-- of each when it was issued. Training: a tenth of the bills due in the 12 months before the test
-- months; test: a tenth of those due in the 10 months before the last month; decision: every bill
-- not yet due at the end of the data.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.COLLECTIONS_SPINE (
    BILL_ID           NUMBER(38,0)  NOT NULL COMMENT 'Bill (FCT_BILL_COLLECTION)',
    CUSTOMER_ID       NUMBER(38,0)  NOT NULL COMMENT 'Customer, the Feature Store entity the payment history joins on',
    BILL_TS           TIMESTAMP_NTZ NOT NULL COMMENT 'Day the bill was issued: the point in time its features describe',
    SAMPLE_ROLE       VARCHAR       NOT NULL COMMENT 'Treino, Teste or Decisão',
    WENT_TO_DUNNING   FLOAT         COMMENT 'Target: 1 when a dunning case was opened for the bill; NULL for a bill not yet due',
    PAYMENT_METHOD    VARCHAR       NOT NULL COMMENT 'Payment method (FCT_BILL_COLLECTION)',
    SEGMENT_CODE      VARCHAR       NOT NULL COMMENT 'Customer segment code',
    BRAND             VARCHAR       NOT NULL COMMENT 'Brand',
    AMOUNT_EUR        FLOAT         NOT NULL COMMENT 'Amount due, VAT included',
    IS_DIRECT_DEBIT   FLOAT         NOT NULL COMMENT '1 when paid by SEPA direct debit',
    IS_BUSINESS       FLOAT         NOT NULL COMMENT '1 for a business customer (its dunning case opens after 15 days, not 10)',
    HAS_EXIT_FEE      FLOAT         NOT NULL COMMENT '1 when the bill carries an early-termination fee (RS-PENAL)',
    IS_AFTER_LEAVING  FLOAT         NOT NULL COMMENT '1 for a bill issued after the customer''s contract ended',
    TENURE_MONTHS     FLOAT         NOT NULL COMMENT 'Months a customer on the day the bill was issued',
    CREDIT_SCORE      FLOAT         COMMENT 'Credit score valid on the day the bill was issued (150 to 999)',
    CONSTRAINT PK_COLLECTIONS_SPINE PRIMARY KEY (BILL_ID) RELY
) COMMENT = 'Collections early warning: the bills the model learns from, is tested on and scores, as of the day each was issued'
AS
WITH cal AS (
    SELECT DATE_TRUNC(month, MAX(SNAPSHOT_DATE)) AS LAST_MONTH, MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), fee AS (
    SELECT DISTINCT CUSTOMER_BILL_ID FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE WHERE LINE_TYPE_CODE = 'RS-PENAL'
), b AS (
    SELECT b.*,
           CASE WHEN b.DUE_DATE >= DATEADD(month, -22, cal.LAST_MONTH) AND b.DUE_DATE < DATEADD(month, -10, cal.LAST_MONTH)
                     AND MOD(ABS(HASH(b.BILL_ID, 'collections-train')), 10) = 0 THEN 'Treino'
                WHEN b.DUE_DATE >= DATEADD(month, -10, cal.LAST_MONTH) AND b.DUE_DATE < cal.LAST_MONTH
                     AND MOD(ABS(HASH(b.BILL_ID, 'collections-test')), 10) = 0 THEN 'Teste'
                WHEN b.OUTCOME = 'Por vencer' THEN 'Decisão' END AS SAMPLE_ROLE
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION b CROSS JOIN cal
)
SELECT b.BILL_ID, b.CUSTOMER_ID, b.BILL_DATE::TIMESTAMP_NTZ, b.SAMPLE_ROLE,
       IFF(b.SAMPLE_ROLE = 'Decisão', NULL, IFF(b.HAS_DUNNING_CASE, 1, 0)),
       b.PAYMENT_METHOD, c.SEGMENT_CODE, c.BRAND, b.AMOUNT_EUR,
       IFF(b.PAYMENT_METHOD = 'Débito Direto SEPA', 1, 0), IFF(c.IS_BUSINESS, 1, 0), IFF(f.CUSTOMER_BILL_ID IS NOT NULL, 1, 0),
       IFF(c.CUSTOMER_UNTIL < b.BILL_DATE, 1, 0), GREATEST(DATEDIFF(month, c.CUSTOMER_SINCE, b.BILL_DATE), 0), cp.CREDIT_SCORE
FROM b
JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = b.CUSTOMER_ID
LEFT JOIN fee f ON f.CUSTOMER_BILL_ID = b.BILL_ID
LEFT JOIN SID_ANALYTICS.ENGAGED_PARTY.PARTY_CREDIT_PROFILE cp
  ON cp.CUSTOMER_ID = b.CUSTOMER_ID AND cp.VALID_FOR_START_DATE_TIME::DATE <= b.BILL_DATE
 AND COALESCE(cp.VALID_FOR_END_DATE_TIME::DATE > b.BILL_DATE, TRUE)
WHERE b.SAMPLE_ROLE IS NOT NULL
QUALIFY ROW_NUMBER() OVER (PARTITION BY b.BILL_ID ORDER BY cp.VALID_FOR_START_DATE_TIME DESC) = 1;

-- -----------------------------------------------------------------------------
-- COLLECTIONS_MODEL_CODE: each value of a text feature as the model reads it, its rank by the
-- training bills' dunning rate (1 the lowest).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.COLLECTIONS_MODEL_CODE (
    FEATURE      VARCHAR      NOT NULL COMMENT 'PAYMENT_METHOD, SEGMENT_CODE or BRAND',
    VALUE        VARCHAR      NOT NULL COMMENT 'One of its values',
    CODE         NUMBER(4,0)  NOT NULL COMMENT 'Its rank by the training bills'' dunning rate, 1 the lowest: what the model reads',
    TRAIN_ROWS   NUMBER(12,0) NOT NULL COMMENT 'Training bills with the value',
    DUNNING_RATE NUMBER(6,4)  NOT NULL COMMENT 'Their share that went to dunning',
    CONSTRAINT PK_COLLECTIONS_MODEL_CODE PRIMARY KEY (FEATURE, VALUE) RELY
) COMMENT = 'Collections early warning: how the model reads the text features, each value ranked by its training dunning rate'
AS
WITH t AS (SELECT * FROM SID_ANALYTICS.SEMANTIC.COLLECTIONS_SPINE WHERE SAMPLE_ROLE = 'Treino'),
v AS (
    SELECT 'PAYMENT_METHOD' AS FEATURE, PAYMENT_METHOD AS VALUE, WENT_TO_DUNNING AS Y FROM t
    UNION ALL SELECT 'SEGMENT_CODE', SEGMENT_CODE, WENT_TO_DUNNING FROM t
    UNION ALL SELECT 'BRAND', BRAND, WENT_TO_DUNNING FROM t
)
SELECT FEATURE, VALUE, ROW_NUMBER() OVER (PARTITION BY FEATURE ORDER BY AVG(Y), VALUE), COUNT(*), ROUND(AVG(Y), 4)
FROM v GROUP BY FEATURE, VALUE;

-- -----------------------------------------------------------------------------
-- COLLECTIONS_MODEL_OUTPUT: what the procedure writes for every test and decision bill: the
-- probability of a dunning case, its log-odds, and each feature's Shapley value (C_<feature>).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.COLLECTIONS_MODEL_OUTPUT (
    BILL_ID NUMBER(38,0) NOT NULL COMMENT 'Bill (COLLECTIONS_SPINE)',
    PROBABILITY FLOAT NOT NULL COMMENT 'Probability that a dunning case is opened for the bill',
    MARGIN FLOAT NOT NULL COMMENT 'Its log-odds: BASE_MARGIN plus every C_ column',
    BASE_MARGIN FLOAT NOT NULL COMMENT 'The average bill''s log-odds (the model''s expected value)',
    C_AMOUNT_EUR FLOAT, C_PAYMENT_METHOD FLOAT, C_IS_DIRECT_DEBIT FLOAT, C_IS_BUSINESS FLOAT, C_SEGMENT_CODE FLOAT, C_BRAND FLOAT,
    C_HAS_EXIT_FEE FLOAT, C_IS_AFTER_LEAVING FLOAT, C_TENURE_MONTHS FLOAT, C_CREDIT_SCORE FLOAT, C_BILLS_12M FLOAT,
    C_LATE_BILLS_12M FLOAT, C_LATE_SHARE_12M FLOAT, C_LATE_BILLS_6M FLOAT, C_AVG_DAYS_LATE_6M FLOAT, C_MAX_DAYS_LATE_12M FLOAT,
    C_DUNNING_CASES_12M FLOAT, C_DD_RETRIES_12M FLOAT, C_OVERDUE_BILLS FLOAT, C_OVERDUE_EUR FLOAT, C_LAST_BILL_LATE FLOAT,
    C_AVG_AMOUNT_6M FLOAT,
    CONSTRAINT PK_COLLECTIONS_MODEL_OUTPUT PRIMARY KEY (BILL_ID) RELY
) COMMENT = 'Collections early warning: the model''s probability and Shapley values (log-odds) for every test and decision bill';

-- -----------------------------------------------------------------------------
-- TRAIN_COLLECTIONS_RISK: registers the payment history in the Feature Store, builds the
-- point-in-time training set, trains the model, logs it in the Model Registry and writes
-- COLLECTIONS_MODEL_INPUT and COLLECTIONS_MODEL_OUTPUT. Returns a summary.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE PROCEDURE SID_ANALYTICS.SEMANTIC.TRAIN_COLLECTIONS_RISK()
RETURNS VARCHAR
LANGUAGE PYTHON
RUNTIME_VERSION = '3.12'
PACKAGES = ('snowflake-snowpark-python', 'snowflake-ml-python', 'xgboost', 'pandas', 'numpy', 'scikit-learn')
HANDLER = 'run'
COMMENT = 'Collections early warning: payment history in the Feature Store, XGBoost in the Model Registry, and every test and decision bill''s probability and Shapley values'
EXECUTE AS CALLER
AS
$$
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from snowflake.ml.feature_store import CreationMode, Entity, FeatureStore, FeatureView
from snowflake.ml.model import model_signature
from snowflake.ml.registry import Registry
from snowflake.snowpark.functions import col
from snowflake.snowpark.types import FloatType

DB, SCHEMA, FS_SCHEMA, WH = "SID_ANALYTICS", "SEMANTIC", "FEATURE_STORE", "SID_TRANSFORM_WH"
FEATURES = ["AMOUNT_EUR", "PAYMENT_METHOD", "IS_DIRECT_DEBIT", "IS_BUSINESS", "SEGMENT_CODE", "BRAND", "HAS_EXIT_FEE",
            "IS_AFTER_LEAVING", "TENURE_MONTHS", "CREDIT_SCORE", "BILLS_12M", "LATE_BILLS_12M", "LATE_SHARE_12M", "LATE_BILLS_6M",
            "AVG_DAYS_LATE_6M", "MAX_DAYS_LATE_12M", "DUNNING_CASES_12M", "DD_RETRIES_12M", "OVERDUE_BILLS", "OVERDUE_EUR",
            "LAST_BILL_LATE", "AVG_AMOUNT_6M"]
CODED = ["PAYMENT_METHOD", "SEGMENT_CODE", "BRAND"]
PARAMS = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist", max_depth=5, learning_rate=0.08,
              min_child_weight=50, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=20261221, n_jobs=-1)
MODEL_NAME, VERSION = "COLLECTIONS_RISK_MODEL", "V1"

# A customer's payment history at the start of each month: only bills due before that day, and only
# what was known of them then (a payment made later counts as still unpaid). A direct debit paid on
# the next banking day after a weekend due date is not late; one presented a second time is.
HISTORY_SQL = f"""
WITH m AS (
    SELECT MONTH_START AS M FROM {DB}.{SCHEMA}.DIM_MONTH
    WHERE MONTH_START >= DATEADD(month, -23, (SELECT MAX(MONTH_START) FROM {DB}.{SCHEMA}.DIM_MONTH))
), k AS (
    SELECT b.CUSTOMER_ID, m.M, b.DUE_DATE, b.AMOUNT_EUR, b.DUE_DATE >= DATEADD(month, -6, m.M) AS IN_6M,
           b.PAID_DATE IS NOT NULL AND b.PAID_DATE < m.M AS IS_PAID,
           b.IS_DD_SECOND_PRESENTATION AND b.PAID_DATE < m.M AS IS_RETRY,
           COALESCE(b.DUNNING_OPENED_DATE < m.M, FALSE) AS IS_DUNNING,
           CASE WHEN b.PAID_DATE IS NULL OR b.PAID_DATE >= m.M THEN DATEDIFF(day, b.DUE_DATE, m.M)
                WHEN b.PAYMENT_METHOD = 'Débito Direto SEPA' AND NOT b.IS_DD_SECOND_PRESENTATION THEN 0
                ELSE GREATEST(DATEDIFF(day, b.DUE_DATE, b.PAID_DATE), 0) END AS DAYS_LATE
    FROM m JOIN {DB}.{SCHEMA}.FCT_BILL_COLLECTION b ON b.DUE_DATE < m.M AND b.DUE_DATE >= DATEADD(month, -12, m.M)
)
SELECT CUSTOMER_ID, M::TIMESTAMP_NTZ AS FEATURE_TS,
       COUNT(*)::FLOAT AS BILLS_12M,
       COUNT_IF(DAYS_LATE > 0 OR IS_RETRY)::FLOAT AS LATE_BILLS_12M,
       (COUNT_IF(DAYS_LATE > 0 OR IS_RETRY) / COUNT(*))::FLOAT AS LATE_SHARE_12M,
       COUNT_IF(IN_6M AND (DAYS_LATE > 0 OR IS_RETRY))::FLOAT AS LATE_BILLS_6M,
       AVG(IFF(IN_6M, DAYS_LATE, NULL))::FLOAT AS AVG_DAYS_LATE_6M,
       MAX(DAYS_LATE)::FLOAT AS MAX_DAYS_LATE_12M,
       COUNT_IF(IS_DUNNING)::FLOAT AS DUNNING_CASES_12M,
       COUNT_IF(IS_RETRY)::FLOAT AS DD_RETRIES_12M,
       COUNT_IF(NOT IS_PAID)::FLOAT AS OVERDUE_BILLS,
       SUM(IFF(NOT IS_PAID, AMOUNT_EUR, 0))::FLOAT AS OVERDUE_EUR,
       MAX_BY(IFF(DAYS_LATE > 0 OR IS_RETRY, 1, 0), DUE_DATE)::FLOAT AS LAST_BILL_LATE,
       AVG(IFF(IN_6M, AMOUNT_EUR, NULL))::FLOAT AS AVG_AMOUNT_6M
FROM k GROUP BY 1, 2
"""


def frame(df):
    return df[FEATURES].astype("float64")


def run(session):
    # The Feature Store: the customer entity and its payment history, a dynamic table refreshed daily.
    fs = FeatureStore(session=session, database=DB, name=FS_SCHEMA, default_warehouse=WH,
                      creation_mode=CreationMode.CREATE_IF_NOT_EXIST)
    if not any(r["NAME"] == "CUSTOMER" for r in fs.list_entities().collect()):
        fs.register_entity(Entity(name="CUSTOMER", join_keys=["CUSTOMER_ID"], desc="A SnowTelco customer (DIM_CUSTOMER.CUSTOMER_ID)"))
    customer = fs.get_entity("CUSTOMER")
    draft = FeatureView(name="CUSTOMER_PAYMENT_HISTORY", entities=[customer], feature_df=session.sql(HISTORY_SQL),
                        timestamp_col="FEATURE_TS", refresh_freq="1 day",
                        desc="Each customer's bill payment history at the start of each month: late bills, days late, failed direct "
                             "debits, dunning cases and bills still overdue, from FCT_BILL_COLLECTION")
    history = fs.register_feature_view(feature_view=draft, version="V1", overwrite=True)

    # The point-in-time training set: each bill with its customer's history as of the day it was issued.
    spine = session.table(f"{DB}.{SCHEMA}.COLLECTIONS_SPINE")
    joined = fs.generate_training_set(spine_df=spine, features=[history], spine_timestamp_col="BILL_TS",
                                      spine_label_cols=["WENT_TO_DUNNING"])
    codes = session.table(f"{DB}.{SCHEMA}.COLLECTIONS_MODEL_CODE")
    for f in CODED:
        c = codes.filter(col("FEATURE") == f).select(col("VALUE").alias(f"{f}_V"), col("CODE").alias(f"{f}_C"))
        joined = joined.join(c, joined[f] == c[f"{f}_V"], how="left").drop(f, f"{f}_V").with_column_renamed(f"{f}_C", f)
    joined.select([col(k) for k in ["BILL_ID", "CUSTOMER_ID", "BILL_TS", "SAMPLE_ROLE", "WENT_TO_DUNNING"]]
                  + [col(f).cast(FloatType()).alias(f) for f in FEATURES]) \
          .write.save_as_table(f"{DB}.{SCHEMA}.COLLECTIONS_MODEL_INPUT", mode="overwrite")
    inp = session.table(f"{DB}.{SCHEMA}.COLLECTIONS_MODEL_INPUT")

    train = (inp.filter(col("SAMPLE_ROLE") == "Treino").select(["BILL_ID", "WENT_TO_DUNNING"] + FEATURES).to_pandas()
             .sort_values("BILL_ID").reset_index(drop=True))   # a fixed order, so the seeded hold-out is the same bills
    x, y = frame(train), train["WENT_TO_DUNNING"].astype(int)
    hold = np.random.default_rng(20261221).random(len(x)) < 0.15
    probe = xgb.XGBClassifier(n_estimators=1500, early_stopping_rounds=50, **PARAMS)
    probe.fit(x[~hold], y[~hold], eval_set=[(x[hold], y[hold])], verbose=False)
    trees = probe.best_iteration + 1
    holdout_auc = roc_auc_score(y[hold], probe.predict_proba(x[hold])[:, 1])
    model = xgb.XGBClassifier(n_estimators=trees, **PARAMS)
    model.fit(x, y, verbose=False)

    reg = Registry(session=session, database_name=DB, schema_name=SCHEMA)
    if any(m.name == MODEL_NAME for m in reg.models()):
        # its monitor (2r_model_monitoring.sql) goes first; 2r creates it again on the new version
        session.sql(f"DROP MODEL MONITOR IF EXISTS {DB}.{SCHEMA}.COLLECTIONS_RISK_MONITOR").collect()
        reg.delete_model(MODEL_NAME)
    sample = x.head(100)
    reg.log_model(model, model_name=MODEL_NAME, version_name=VERSION,
                  signatures={"predict": model_signature.infer_signature(sample, model.predict(sample)),
                              "predict_proba": model_signature.infer_signature(sample, model.predict_proba(sample))},
                  options={"enable_explainability": True},
                  comment="Collections early warning: XGBoost on 22 features of each bill when issued, its customer and their payment "
                          "history (Feature Store SID_ANALYTICS.FEATURE_STORE.CUSTOMER_PAYMENT_HISTORY), codes from COLLECTIONS_MODEL_CODE")

    # Test and decision bills: probability, log-odds and exact TreeSHAP values, in batches.
    booster = model.get_booster()
    session.sql(f"TRUNCATE TABLE {DB}.{SCHEMA}.COLLECTIONS_MODEL_OUTPUT").collect()
    scored, base = 0, 0.0
    rows = inp.filter(col("SAMPLE_ROLE") != "Treino").select(["BILL_ID"] + FEATURES)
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
        out.insert(0, "BILL_ID", batch["BILL_ID"].astype("int64").values)
        session.write_pandas(out, "COLLECTIONS_MODEL_OUTPUT", database=DB, schema=SCHEMA, auto_create_table=False, overwrite=False)
        scored += len(out)
        base = float(contrib[0, -1])
    session.sql(f"""CREATE OR REPLACE TABLE {DB}.{SCHEMA}.COLLECTIONS_MODEL_RUN (
        MODEL_NAME    VARCHAR       NOT NULL COMMENT 'Model in the Model Registry',
        MODEL_VERSION VARCHAR       NOT NULL COMMENT 'Its version',
        FEATURE_VIEW  VARCHAR       NOT NULL COMMENT 'Feature view of the Feature Store the payment history comes from',
        TRAINED_AT    TIMESTAMP_NTZ NOT NULL COMMENT 'When it was trained (UTC)',
        TREES         NUMBER(5,0)   NOT NULL COMMENT 'Trees: as many as the hold-out bills still improved on',
        HOLDOUT_AUC   FLOAT         NOT NULL COMMENT 'Area under the ROC curve on the seeded 15% of training bills held out to count the trees',
        TRAINING_ROWS NUMBER(12,0)  NOT NULL COMMENT 'Bills it learned from',
        SCORED_ROWS   NUMBER(12,0)  NOT NULL COMMENT 'Test and decision bills scored and explained',
        BASE_MARGIN   FLOAT         NOT NULL COMMENT 'The average bill''s log-odds of a dunning case (the explanations'' starting point)',
        PARAMETERS    VARCHAR       NOT NULL COMMENT 'XGBoost parameters'
    ) COMMENT = 'Collections early warning: the model''s training run'
    AS SELECT '{DB}.{SCHEMA}.{MODEL_NAME}', '{VERSION}', '{DB}.{FS_SCHEMA}.CUSTOMER_PAYMENT_HISTORY V1', SYSDATE(), {trees},
              {holdout_auc:.6f}, {len(x)}, {scored}, {base:.9f}, '{", ".join(f"{k}={v}" for k, v in PARAMS.items() if k != "n_jobs")}'""").collect()
    return (f"collections risk: {trees} trees, hold-out AUC {holdout_auc:.4f}, {len(x)} training bills, {scored} bills scored, "
            f"model {DB}.{SCHEMA}.{MODEL_NAME} {VERSION}")
$$;

CALL SID_ANALYTICS.SEMANTIC.TRAIN_COLLECTIONS_RISK();

-- -----------------------------------------------------------------------------
-- FCT_COLLECTION_TEST: the test bills with the three scores side by side: the model, the rule
-- (the credit rating, as collections ranks today) and the ceiling, the generator's probability of
-- a dunning case before the bill is paid. Payments by reference, MB WAY, card or transfer come
-- round(-6 + 30u³ + 4z) days after the due date (u the customer's hidden payment habit, z a normal
-- draw per bill); a direct debit fails at its first presentation 8.5% of the time and is collected
-- 5 to 20 days later; a dunning case opens 10 days after the due date (15 for a business). A
-- customer who stopped paying or a fraudulent subscription never pays, nor does a customer billed
-- after leaving who does not pay by direct debit, and 12% leave an early-termination fee unpaid.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_TEST (
    BILL_ID             NUMBER(38,0) NOT NULL COMMENT 'Bill (FCT_BILL_COLLECTION)',
    CUSTOMER_ID         NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    DUE_MONTH           DATE         NOT NULL COMMENT 'Month the bill fell due (a test month)',
    PAYMENT_METHOD      VARCHAR      NOT NULL COMMENT 'Payment method',
    AMOUNT_EUR          NUMBER(18,2) NOT NULL COMMENT 'Amount due, VAT included',
    WENT_TO_DUNNING     BOOLEAN      NOT NULL COMMENT 'A dunning case was opened for the bill',
    PROBABILITY         FLOAT        NOT NULL COMMENT 'The model''s probability of a dunning case',
    RISK_DECILE         NUMBER(2,0)  NOT NULL COMMENT 'Its decile among the test bills: 1 (least likely) to 10',
    CREDIT_RATING       NUMBER(1,0)  COMMENT 'Credit rating on the due date, the rule collections uses today: 1 (lowest risk) to 5',
    RULE_SCORE          FLOAT        NOT NULL COMMENT 'The rule''s ranking: the credit rating (3 when unknown), then the amount',
    RULE_DECILE         NUMBER(2,0)  NOT NULL COMMENT 'The bill''s decile when ranked by the rule',
    CEILING_PROBABILITY FLOAT        NOT NULL COMMENT 'The generator''s own probability of a dunning case: what no model on SID can reach',
    CEILING_DECILE      NUMBER(2,0)  NOT NULL COMMENT 'Its decile',
    CONSTRAINT PK_FCT_COLLECTION_TEST PRIMARY KEY (BILL_ID) RELY
) COMMENT = 'Collections early warning: the test bills scored by the model, the credit-rating rule and the generator''s ceiling'
AS
WITH g AS (
    -- The generator's state for each bill: SID's bill ID is 401 followed by the bill number, its customer ID 105 and the customer number.
    SELECT 401 * 10000000000000 + b.BILL_N AS BILL_ID, c.U_PAY_BEHAVIOUR AS U, c.IS_SUBSCRIPTION_FRAUD,
           c.IS_BUSINESS, COALESCE(b.MONTH_START >= d.DEFAULT_MONTH, FALSE) AS IN_DEFAULT, e.BILL_N IS NOT NULL AS AFTER_LEAVING
    FROM SID_RAW.SYNTH.W_BILL b
    JOIN SID_RAW.SYNTH.W_CUSTOMER c ON c.CUST_N = b.CUST_N
    LEFT JOIN SID_RAW.SYNTH.W_DEFAULT d ON d.CUST_N = b.CUST_N
    LEFT JOIN (SELECT DISTINCT BILL_N FROM SID_RAW.SYNTH.W_BILLING_ERROR WHERE KIND = 'POS_CESSACAO') e ON e.BILL_N = b.BILL_N
), t AS (
    SELECT s.BILL_ID, s.CUSTOMER_ID, f.DUE_MONTH, f.PAYMENT_METHOD, f.AMOUNT_EUR, s.WENT_TO_DUNNING = 1 AS WENT, o.PROBABILITY, f.CREDIT_RATING,
           IFF(g.IS_BUSINESS, 15, 10) AS NOTICE_DAYS,
           CASE WHEN f.PAYMENT_METHOD = 'Débito Direto SEPA' THEN 0.085 * IFF(g.IS_BUSINESS, 5, 10) / 16
                ELSE 1 - SID_ANALYTICS.SEMANTIC.STANDARD_NORMAL_CDF((IFF(g.IS_BUSINESS, 15, 10) + 6.5 - 30 * POWER(g.U, 3)) / 4) END AS BASE_P,
           CASE WHEN g.IS_SUBSCRIPTION_FRAUD OR g.IN_DEFAULT OR (g.AFTER_LEAVING AND f.PAYMENT_METHOD <> 'Débito Direto SEPA') THEN 1
                WHEN s.HAS_EXIT_FEE = 1 THEN 0.12 + 0.88 * BASE_P
                ELSE BASE_P END AS CEILING
    FROM SID_ANALYTICS.SEMANTIC.COLLECTIONS_SPINE s
    JOIN SID_ANALYTICS.SEMANTIC.COLLECTIONS_MODEL_OUTPUT o ON o.BILL_ID = s.BILL_ID
    JOIN SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION f ON f.BILL_ID = s.BILL_ID
    JOIN g ON g.BILL_ID = s.BILL_ID
    WHERE s.SAMPLE_ROLE = 'Teste'
)
SELECT BILL_ID, CUSTOMER_ID, DUE_MONTH, PAYMENT_METHOD, AMOUNT_EUR, WENT, PROBABILITY, NTILE(10) OVER (ORDER BY PROBABILITY, BILL_ID),
       CREDIT_RATING, COALESCE(CREDIT_RATING, 3) + LEAST(AMOUNT_EUR, 99999) / 1E5, NTILE(10) OVER (ORDER BY COALESCE(CREDIT_RATING, 3) + LEAST(AMOUNT_EUR, 99999) / 1E5, BILL_ID),
       CEILING, NTILE(10) OVER (ORDER BY CEILING, BILL_ID)
FROM t
ORDER BY DUE_MONTH, CUSTOMER_ID;

-- -----------------------------------------------------------------------------
-- FCT_COLLECTION_GAIN: the gain curves: of the test bills' dunning cases, the share each ranking
-- finds among the given share of bills it ranks most at risk.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_GAIN (
    MODEL          VARCHAR     NOT NULL COMMENT 'Modelo (the model), Regra atual (the credit rating) or Teto (the generator''s probability)',
    PCT_CONTACTED  NUMBER(3,0) NOT NULL COMMENT 'Share of the test bills, ranked most at risk first, %',
    PCT_DUNNING    FLOAT       NOT NULL COMMENT 'Share of the test bills'' dunning cases among them, %',
    CONSTRAINT PK_FCT_COLLECTION_GAIN PRIMARY KEY (MODEL, PCT_CONTACTED) RELY
) COMMENT = 'Collections early warning: gain curves of the model, the credit-rating rule and the ceiling on the test bills'
AS
WITH s AS (
    SELECT 'Modelo' AS MODEL, PROBABILITY AS SCORE, WENT_TO_DUNNING AS HIT, BILL_ID FROM SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_TEST
    UNION ALL SELECT 'Regra atual', RULE_SCORE, WENT_TO_DUNNING, BILL_ID FROM SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_TEST
    UNION ALL SELECT 'Teto', CEILING_PROBABILITY, WENT_TO_DUNNING, BILL_ID FROM SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_TEST
), r AS (
    SELECT MODEL, HIT, CEIL(100 * ROW_NUMBER() OVER (PARTITION BY MODEL ORDER BY SCORE DESC, BILL_ID) / COUNT(*) OVER (PARTITION BY MODEL)) AS PCT
    FROM s
), p AS (
    SELECT MODEL, PCT, COUNT_IF(HIT) AS N FROM r GROUP BY 1, 2
)
SELECT MODEL, PCT, 100 * SUM(N) OVER (PARTITION BY MODEL ORDER BY PCT) / SUM(N) OVER (PARTITION BY MODEL)
FROM p;

-- -----------------------------------------------------------------------------
-- COLLECTIONS_CONTRIBUTION: each test and decision bill's Shapley value per feature, long form,
-- with the value the model read; an intermediate of FCT_COLLECTION_DRIVER and FCT_COLLECTION_REASON.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.COLLECTIONS_CONTRIBUTION (
    BILL_ID       NUMBER(38,0) NOT NULL COMMENT 'Bill (COLLECTIONS_MODEL_OUTPUT)',
    SAMPLE_ROLE   VARCHAR      NOT NULL COMMENT 'Teste or Decisão',
    FEATURE       VARCHAR      NOT NULL COMMENT 'Feature the model reads',
    VALUE_NUMBER  FLOAT        COMMENT 'The value it read (a code for a text feature)',
    CONTRIBUTION  FLOAT        NOT NULL COMMENT 'Shapley value, log-odds',
    CONSTRAINT PK_COLLECTIONS_CONTRIBUTION PRIMARY KEY (BILL_ID, FEATURE) RELY
) COMMENT = 'Collections early warning: each scored bill''s Shapley value per feature, long form'
AS
WITH c AS (
    SELECT o.* FROM SID_ANALYTICS.SEMANTIC.COLLECTIONS_MODEL_OUTPUT o
), cl AS (
    SELECT BILL_ID, SUBSTR(FEATURE, 3) AS FEATURE, CONTRIBUTION
    FROM c UNPIVOT (CONTRIBUTION FOR FEATURE IN (C_AMOUNT_EUR, C_PAYMENT_METHOD, C_IS_DIRECT_DEBIT, C_IS_BUSINESS, C_SEGMENT_CODE, C_BRAND,
        C_HAS_EXIT_FEE, C_IS_AFTER_LEAVING, C_TENURE_MONTHS, C_CREDIT_SCORE, C_BILLS_12M, C_LATE_BILLS_12M, C_LATE_SHARE_12M, C_LATE_BILLS_6M,
        C_AVG_DAYS_LATE_6M, C_MAX_DAYS_LATE_12M, C_DUNNING_CASES_12M, C_DD_RETRIES_12M, C_OVERDUE_BILLS, C_OVERDUE_EUR, C_LAST_BILL_LATE,
        C_AVG_AMOUNT_6M))
), v AS (
    SELECT BILL_ID, SAMPLE_ROLE, FEATURE, VALUE_NUMBER
    FROM (SELECT * EXCLUDE (CUSTOMER_ID, BILL_TS, WENT_TO_DUNNING) FROM SID_ANALYTICS.SEMANTIC.COLLECTIONS_MODEL_INPUT WHERE SAMPLE_ROLE <> 'Treino')
    UNPIVOT INCLUDE NULLS (VALUE_NUMBER FOR FEATURE IN (AMOUNT_EUR, PAYMENT_METHOD, IS_DIRECT_DEBIT, IS_BUSINESS, SEGMENT_CODE, BRAND,
        HAS_EXIT_FEE, IS_AFTER_LEAVING, TENURE_MONTHS, CREDIT_SCORE, BILLS_12M, LATE_BILLS_12M, LATE_SHARE_12M, LATE_BILLS_6M,
        AVG_DAYS_LATE_6M, MAX_DAYS_LATE_12M, DUNNING_CASES_12M, DD_RETRIES_12M, OVERDUE_BILLS, OVERDUE_EUR, LAST_BILL_LATE, AVG_AMOUNT_6M))
)
SELECT cl.BILL_ID, v.SAMPLE_ROLE, cl.FEATURE, v.VALUE_NUMBER, cl.CONTRIBUTION
FROM cl JOIN v ON v.BILL_ID = cl.BILL_ID AND v.FEATURE = cl.FEATURE;

-- -----------------------------------------------------------------------------
-- FCT_COLLECTION_DRIVER: what the model weighs, on the test bills: each feature's share of the mean
-- absolute Shapley value, and the mean factor on the odds where it raises and where it lowers them.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_DRIVER (
    DRIVER_RANK  NUMBER(3,0) NOT NULL COMMENT 'Rank by share, 1 the most',
    FEATURE      VARCHAR     NOT NULL COMMENT 'Feature the model reads',
    SHARE        FLOAT       NOT NULL COMMENT 'Its share of the mean absolute Shapley value over the test bills (the shares add up to 1)',
    FACTOR_UP    FLOAT       COMMENT 'Mean factor on the odds of a dunning case where it raises them',
    FACTOR_DOWN  FLOAT       COMMENT 'Mean factor where it lowers them',
    CONSTRAINT PK_FCT_COLLECTION_DRIVER PRIMARY KEY (FEATURE) RELY
) COMMENT = 'Collections early warning: what the model weighs, over the test bills'
AS
WITH a AS (
    SELECT FEATURE, AVG(ABS(CONTRIBUTION)) AS MEAN_ABS, AVG(IFF(CONTRIBUTION > 0, EXP(CONTRIBUTION), NULL)) AS UP,
           AVG(IFF(CONTRIBUTION < 0, EXP(CONTRIBUTION), NULL)) AS DOWN
    FROM SID_ANALYTICS.SEMANTIC.COLLECTIONS_CONTRIBUTION WHERE SAMPLE_ROLE = 'Teste' GROUP BY 1
)
SELECT ROW_NUMBER() OVER (ORDER BY MEAN_ABS DESC, FEATURE), FEATURE, MEAN_ABS / SUM(MEAN_ABS) OVER (), ROUND(UP, 4), ROUND(DOWN, 4)
FROM a;

-- -----------------------------------------------------------------------------
-- FCT_COLLECTION_RISK: every bill issued but not yet due at the end of the data, with its risk, its
-- decile by the test bills' bands, the amount at risk and the treatment its decile calls for.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_RISK (
    BILL_ID            NUMBER(38,0) NOT NULL COMMENT 'Bill (FCT_BILL_COLLECTION), not yet due at the end of the data',
    BILL_NUMBER        VARCHAR      NOT NULL COMMENT 'Invoice number',
    CUSTOMER_ID        NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    ISSUE_MONTH        DATE         NOT NULL COMMENT 'Month the bill was issued',
    BILL_DATE          DATE         NOT NULL COMMENT 'Day it was issued',
    DUE_DATE           DATE         NOT NULL COMMENT 'Payment due date, after the end of the data',
    AMOUNT_EUR         NUMBER(18,2) NOT NULL COMMENT 'Amount due, VAT included',
    PAYMENT_METHOD     VARCHAR      NOT NULL COMMENT 'Payment method',
    CREDIT_RATING      NUMBER(1,0)  COMMENT 'Credit rating on the day the bill was issued: 1 (lowest risk) to 5',
    PROBABILITY        FLOAT        NOT NULL COMMENT 'The model''s probability that the bill goes to dunning',
    RISK_DECILE        NUMBER(2,0)  NOT NULL COMMENT 'Decile by the test bills'' bands: 1 (least likely) to 10',
    RISK_EUR           NUMBER(18,2) NOT NULL COMMENT 'Amount times probability: what the bill is expected to send to dunning',
    OVERDUE_BILLS      NUMBER(4,0)  NOT NULL COMMENT 'Other bills of the customer still unpaid past their due date when this one was issued',
    TREATMENT          VARCHAR      NOT NULL COMMENT 'Plano de pagamento, Débito direto, Lembrete or Nenhuma',
    TOP_REASON         VARCHAR      NOT NULL COMMENT 'The feature that raises the bill''s odds of dunning most',
    TOP_REASON_FACTOR  FLOAT        NOT NULL COMMENT 'Its factor on the odds',
    CONSTRAINT PK_FCT_COLLECTION_RISK PRIMARY KEY (BILL_ID) RELY
) COMMENT = 'Collections early warning: every bill not yet due at the end of the data, its risk of dunning and the treatment'
AS
WITH band AS (
    SELECT RISK_DECILE, MIN(PROBABILITY) AS LOW FROM SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_TEST GROUP BY 1
), top_reason AS (
    SELECT BILL_ID, FEATURE, EXP(CONTRIBUTION) AS FACTOR
    FROM SID_ANALYTICS.SEMANTIC.COLLECTIONS_CONTRIBUTION WHERE SAMPLE_ROLE = 'Decisão'
    QUALIFY ROW_NUMBER() OVER (PARTITION BY BILL_ID ORDER BY CONTRIBUTION DESC, FEATURE) = 1
), d AS (
    SELECT o.BILL_ID, o.PROBABILITY, COALESCE(MAX(b.RISK_DECILE), 1) AS RISK_DECILE
    FROM SID_ANALYTICS.SEMANTIC.COLLECTIONS_MODEL_OUTPUT o
    JOIN SID_ANALYTICS.SEMANTIC.COLLECTIONS_SPINE s ON s.BILL_ID = o.BILL_ID AND s.SAMPLE_ROLE = 'Decisão'
    LEFT JOIN band b ON b.LOW <= o.PROBABILITY
    GROUP BY 1, 2
)
SELECT f.BILL_ID, f.BILL_NUMBER, f.CUSTOMER_ID, DATE_TRUNC(month, f.BILL_DATE), f.BILL_DATE, f.DUE_DATE, f.AMOUNT_EUR, f.PAYMENT_METHOD,
       f.CREDIT_RATING, d.PROBABILITY, d.RISK_DECILE, ROUND(f.AMOUNT_EUR * d.PROBABILITY, 2), COALESCE(i.OVERDUE_BILLS, 0),
       CASE WHEN d.RISK_DECILE = 10 AND COALESCE(i.OVERDUE_BILLS, 0) >= 1 THEN 'Plano de pagamento'
            WHEN d.RISK_DECILE = 10 AND f.PAYMENT_METHOD <> 'Débito Direto SEPA' THEN 'Débito direto'
            WHEN d.RISK_DECILE = 10 THEN 'Lembrete'
            ELSE 'Nenhuma' END,
       r.FEATURE, ROUND(r.FACTOR, 4)
FROM d
JOIN SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION f ON f.BILL_ID = d.BILL_ID
JOIN SID_ANALYTICS.SEMANTIC.COLLECTIONS_MODEL_INPUT i ON i.BILL_ID = d.BILL_ID
JOIN top_reason r ON r.BILL_ID = d.BILL_ID
ORDER BY f.CUSTOMER_ID;

-- -----------------------------------------------------------------------------
-- FCT_COLLECTION_REASON: each open bill's three reasons that raise its odds of dunning most, and
-- the rest together, as factors on the average bill's odds (they multiply to the bill's own).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_REASON (
    BILL_ID      NUMBER(38,0) NOT NULL COMMENT 'Bill (FCT_COLLECTION_RISK)',
    REASON_RANK  NUMBER(2,0)  NOT NULL COMMENT '1 to 3 by how much the feature moves the odds (either way), 4 the rest together',
    FEATURE      VARCHAR      NOT NULL COMMENT 'Feature, or OTHER for the rest together',
    VALUE_NUMBER FLOAT        COMMENT 'The value the model read (a code for a text feature, NULL for OTHER)',
    VALUE_TEXT   VARCHAR      COMMENT 'The value in words for a text feature',
    FACTOR       FLOAT        NOT NULL COMMENT 'Factor on the odds of dunning: above 1 raises the risk',
    CONSTRAINT PK_FCT_COLLECTION_REASON PRIMARY KEY (BILL_ID, REASON_RANK) RELY
) COMMENT = 'Collections early warning: each open bill''s main reasons, as factors on the odds of a dunning case'
AS
WITH c AS (
    SELECT k.BILL_ID, k.FEATURE, k.VALUE_NUMBER, k.CONTRIBUTION,
           ROW_NUMBER() OVER (PARTITION BY k.BILL_ID ORDER BY ABS(k.CONTRIBUTION) DESC, k.FEATURE) AS RN
    FROM SID_ANALYTICS.SEMANTIC.COLLECTIONS_CONTRIBUTION k
    WHERE k.SAMPLE_ROLE = 'Decisão'
), g AS (
    SELECT BILL_ID, IFF(RN <= 3, RN, 4) AS REASON_RANK, IFF(RN <= 3, FEATURE, 'OTHER') AS FEATURE,
           IFF(RN <= 3, VALUE_NUMBER, NULL) AS VALUE_NUMBER, SUM(CONTRIBUTION) AS CONTRIBUTION
    FROM c GROUP BY 1, 2, 3, 4
)
SELECT g.BILL_ID, g.REASON_RANK, g.FEATURE, g.VALUE_NUMBER, mc.VALUE, ROUND(EXP(g.CONTRIBUTION), 4)
FROM g
LEFT JOIN SID_ANALYTICS.SEMANTIC.COLLECTIONS_MODEL_CODE mc ON mc.FEATURE = g.FEATURE AND mc.CODE = g.VALUE_NUMBER;

-- -----------------------------------------------------------------------------
-- COLLECTIONS_RISK_INFO: one row on how the three rankings did on the test bills and what the
-- open bills hold.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.COLLECTIONS_RISK_INFO (
    MODEL_NAME          VARCHAR      NOT NULL COMMENT 'Model in the Model Registry',
    MODEL_VERSION       VARCHAR      NOT NULL,
    FEATURE_VIEW        VARCHAR      NOT NULL COMMENT 'Feature Store feature view of the payment history',
    TREES               NUMBER(5,0)  NOT NULL,
    TRAINING_BILLS      NUMBER(12,0) NOT NULL COMMENT 'Bills the model learned from',
    TEST_FROM           DATE         NOT NULL COMMENT 'First month of the test bills'' due dates',
    TEST_TO             DATE         NOT NULL COMMENT 'Last month',
    TEST_BILLS          NUMBER(12,0) NOT NULL,
    TEST_DUNNING_RATE   NUMBER(6,4)  NOT NULL COMMENT 'Share of the test bills that went to dunning',
    MODEL_AUC           NUMBER(6,4)  NOT NULL COMMENT 'Area under the ROC curve: 0.5 is chance, 1 a perfect ranking',
    RULE_AUC            NUMBER(6,4)  NOT NULL COMMENT 'The credit-rating rule''s',
    CEILING_AUC         NUMBER(6,4)  NOT NULL COMMENT 'The ceiling''s',
    MODEL_TOP_CAPTURE   NUMBER(6,4)  NOT NULL COMMENT 'Share of the test bills'' dunning cases in the model''s riskiest tenth',
    RULE_TOP_CAPTURE    NUMBER(6,4)  NOT NULL COMMENT 'In the rule''s riskiest tenth',
    CEILING_TOP_CAPTURE NUMBER(6,4)  NOT NULL COMMENT 'In the ceiling''s riskiest tenth',
    BASE_PROBABILITY    NUMBER(6,4)  NOT NULL COMMENT 'The average bill''s probability of dunning, where every bill''s reasons start',
    OPEN_BILLS          NUMBER(12,0) NOT NULL COMMENT 'Bills not yet due at the end of the data, all scored',
    OPEN_EUR            NUMBER(18,2) NOT NULL COMMENT 'What they amount to',
    OPEN_RISK_EUR       NUMBER(18,2) NOT NULL COMMENT 'Amount times probability, over them all',
    CONSTRAINT PK_COLLECTIONS_RISK_INFO PRIMARY KEY (MODEL_NAME) RELY
) COMMENT = 'Collections early warning: how the model, the rule and the ceiling did on the test bills, and the open bills'
AS
WITH rn AS (
    SELECT WENT_TO_DUNNING AS Y, 'M' AS K, PROBABILITY AS S, BILL_ID FROM SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_TEST
    UNION ALL SELECT WENT_TO_DUNNING, 'R', RULE_SCORE, BILL_ID FROM SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_TEST
    UNION ALL SELECT WENT_TO_DUNNING, 'C', CEILING_PROBABILITY, BILL_ID FROM SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_TEST
), r AS (
    -- Tied scores share their average rank (the Mann-Whitney form of the AUC).
    SELECT K, Y, AVG(RN) OVER (PARTITION BY K, S) AS AVG_RANK
    FROM (SELECT K, Y, S, ROW_NUMBER() OVER (PARTITION BY K ORDER BY S, BILL_ID) AS RN FROM rn)
), auc AS (
    SELECT K, (SUM(IFF(Y, AVG_RANK, 0)) - COUNT_IF(Y) * (COUNT_IF(Y) + 1) / 2) / NULLIF(COUNT_IF(Y) * COUNT_IF(NOT Y), 0) AS AUC
    FROM r GROUP BY K
), g AS (
    SELECT MODEL, PCT_DUNNING / 100 AS CAPTURE FROM SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_GAIN WHERE PCT_CONTACTED = 10
), te AS (
    SELECT MIN(DUE_MONTH) AS F, MAX(DUE_MONTH) AS T, COUNT(*) AS N, AVG(IFF(WENT_TO_DUNNING, 1, 0)) AS R FROM SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_TEST
), o AS (
    SELECT COUNT(*) AS N, SUM(AMOUNT_EUR) AS EUR, SUM(RISK_EUR) AS RISK FROM SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_RISK
)
SELECT m.MODEL_NAME, m.MODEL_VERSION, m.FEATURE_VIEW, m.TREES, m.TRAINING_ROWS, te.F, te.T, te.N, ROUND(te.R, 4),
       ROUND((SELECT AUC FROM auc WHERE K = 'M'), 4), ROUND((SELECT AUC FROM auc WHERE K = 'R'), 4), ROUND((SELECT AUC FROM auc WHERE K = 'C'), 4),
       ROUND((SELECT CAPTURE FROM g WHERE MODEL = 'Modelo'), 4), ROUND((SELECT CAPTURE FROM g WHERE MODEL = 'Regra atual'), 4),
       ROUND((SELECT CAPTURE FROM g WHERE MODEL = 'Teto'), 4), ROUND(1 / (1 + EXP(-m.BASE_MARGIN)), 4), o.N, o.EUR, o.RISK
FROM SID_ANALYTICS.SEMANTIC.COLLECTIONS_MODEL_RUN m CROSS JOIN te CROSS JOIN o;
