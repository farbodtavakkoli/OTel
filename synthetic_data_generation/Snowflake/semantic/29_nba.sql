-- =============================================================================
-- SnowTelco semantic layer: next best action.
-- For every customer active at the end of the data, the actions SnowTelco could take next, in
-- order, with the one to take now: follow up a service issue or a complaint first, then a bill in
-- dunning, then retention, then offers, then the app. Each action carries its reasons as facts
-- (codes), its channel, the consent it rests on and, for retention and offers, an expected value.
--
-- Churn risk comes from a churn model (SNOWFLAKE.ML.CLASSIFICATION, gradient boosting) trained on
-- a hashed sample of customer-months of customers who allow profiling, and tested on later months.
-- Only those customers are scored: a score is profiling under the RGPD (art. 4(4) and 22), as are
-- offers chosen from a customer's usage or top-ups. Offers chosen from what a customer holds and
-- their contract need the channel's marketing consent only.
--
-- Campaign responses in the data depend on the channel and the kind of campaign, and each campaign
-- has a random control group (SID party profiles), so its uplift can be measured; the acceptance
-- rates below are the data's averages, not learned per customer, so the model cannot show that
-- its choice of customers beats random targeting. Features exclude what the data dates around a
-- departure: care contacts and tickets of the month itself, cancellation requests and complaints,
-- cancellation orders and port-outs. The model cannot be seeded, so scores can move slightly from
-- one build to the next; everything else is deterministic. Its object is not copied with the
-- database (releases are clones), so nothing outside this file reads it: the scores are tables.
-- Amounts are EUR excluding VAT.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- NBA_SPINE: the customer-months the churn model learns from (Treino), is tested on (Teste) and
-- decides for (Decisão). Features describe the end of the month; the target is a departure in
-- either of the next two months. Training takes 5% of the customer-months, by hash, from the
-- seventh month of the data (six months of history) to five months before the last complete
-- month; the test takes 10% of the third and second months before it, whose two following months
-- are complete; both only customers who allowed profiling that month, outside large companies and
-- the public sector (managed by their account managers). The decision rows are every customer
-- active at the end of the data, described by the last complete month.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.NBA_SPINE (
    CUSTOMER_ID     NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    MONTH_START     DATE         NOT NULL COMMENT 'Month whose end the features describe',
    SAMPLE_ROLE     VARCHAR      NOT NULL COMMENT 'Treino (the model learns from it), Teste (it is tested on it) or Decisão (decided for at the end of the data)',
    CHURN_NEXT_2M   NUMBER(1,0)  COMMENT '1 when the customer left in either of the two following months, else 0; NULL for decision rows',
    CONSTRAINT PK_NBA_SPINE PRIMARY KEY (CUSTOMER_ID, MONTH_START) RELY
) COMMENT = 'Next best action: the customer-months the churn model is trained on, tested on and decides for'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH,
           MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_COMPLETE
    FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), m AS (
    SELECT m.CUSTOMER_ID, m.MONTH_START, m.IS_ACTIVE_AT_END,
           IFF(COALESCE(LEAD(m.IS_CHURNED, 1) OVER (PARTITION BY m.CUSTOMER_ID ORDER BY m.MONTH_START), FALSE)
               OR COALESCE(LEAD(m.IS_CHURNED, 2) OVER (PARTITION BY m.CUSTOMER_ID ORDER BY m.MONTH_START), FALSE), 1, 0) AS CHURN_NEXT_2M
    FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH m
), learn AS (
    SELECT m.CUSTOMER_ID, m.MONTH_START, m.CHURN_NEXT_2M,
           CASE WHEN m.MONTH_START BETWEEN DATEADD(month, 6, cal.FIRST_MONTH) AND DATEADD(month, -5, cal.LAST_COMPLETE)
                     AND MOD(ABS(HASH(m.CUSTOMER_ID, m.MONTH_START, 'nba-train')), 100) < 5 THEN 'Treino'
                WHEN m.MONTH_START BETWEEN DATEADD(month, -3, cal.LAST_COMPLETE) AND DATEADD(month, -2, cal.LAST_COMPLETE)
                     AND MOD(ABS(HASH(m.CUSTOMER_ID, m.MONTH_START, 'nba-test')), 100) < 10 THEN 'Teste'
           END AS SAMPLE_ROLE
    FROM m
    JOIN SID_ANALYTICS.SEMANTIC.FCT_CONSENT_MONTH k ON k.CUSTOMER_ID = m.CUSTOMER_ID AND k.MONTH_START = m.MONTH_START AND k.HAS_PROFILING_CONSENT
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = m.CUSTOMER_ID AND c.SEGMENT_CODE NOT IN ('CORP', 'PUB')
    CROSS JOIN cal
    WHERE m.IS_ACTIVE_AT_END
), decide AS (
    -- Active at the end of the data, described by the last complete month they were a customer in.
    SELECT d.CUSTOMER_ID, cal.LAST_COMPLETE AS MONTH_START
    FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH d CROSS JOIN cal
    WHERE d.MONTH_START = cal.LAST_MONTH AND d.IS_ACTIVE_AT_END
)
SELECT CUSTOMER_ID, MONTH_START, SAMPLE_ROLE, CHURN_NEXT_2M FROM learn WHERE SAMPLE_ROLE IS NOT NULL
UNION ALL
SELECT CUSTOMER_ID, MONTH_START, 'Decisão', NULL FROM decide
ORDER BY CUSTOMER_ID, MONTH_START;

-- -----------------------------------------------------------------------------
-- FCT_NBA_FEATURE: what was known about each spine row's customer at the end of its month: who and
-- where they are (and how many customers share their 36 km² H3 cell, a measure of how urban the
-- area is), tenure, revenue, the main plan and the lines held, commitment, a recent plan change,
-- capped lines over their data allowance, bills not paid by their due date, the latest credit score
-- and payment method, App Snow and Snow Pontos, and the trouble tickets and outage days of the six
-- months before (the month itself is left out: contacts and tickets rise in the month before a
-- departure). Spend on extra data packs is rated only from August 2026, so the decisions read it and
-- the model does not.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_NBA_FEATURE (
    CUSTOMER_ID              NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    MONTH_START              DATE         NOT NULL COMMENT 'Month whose end the features describe (NBA_SPINE)',
    SAMPLE_ROLE              VARCHAR      NOT NULL COMMENT 'Treino, Teste or Decisão (NBA_SPINE)',
    CHURN_NEXT_2M            NUMBER(1,0)  COMMENT 'Target: 1 when the customer left in either of the two following months; NULL for decision rows',
    HAS_PROFILING_CONSENT    BOOLEAN      NOT NULL COMMENT 'Allows profiling (RGPD-PERFIS): that month for training and test rows, all of which do; now for decision rows. Only these customers are scored',
    SEGMENT_CODE             VARCHAR      COMMENT 'Customer segment code (DIM_CUSTOMER)',
    BRAND                    VARCHAR      COMMENT 'SnowTelco or Floco',
    REGION                   VARCHAR      COMMENT 'Continente, Açores or Madeira',
    DISTRICT                 VARCHAR      COMMENT 'District or autonomous region of the address',
    HOME_CELL_CUSTOMERS      NUMBER(10,0) COMMENT 'Customers whose address lies in the same H3 cell of resolution 6 (about 36 km²): how urban the area is',
    TENURE_MONTHS            NUMBER(6,0)  COMMENT 'Months as a customer at the end of the month',
    REVENUE_3M_EUR           NUMBER(12,2) COMMENT 'Average monthly billed revenue and top-ups of the month and the two before it, excluding VAT',
    MAIN_OFFERING_ID         NUMBER(38,0) COMMENT 'Main subscription at the end of the month: a bundle first, then the dearest plan (DIM_OFFERING)',
    MAIN_OFFERING_CODE       VARCHAR      COMMENT 'Its offering code',
    MAIN_OFFER_TYPE          VARCHAR      COMMENT 'Its offer type: 1P to 5P, MOBILE_POSTPAID, MOBILE_PREPAID, MOBILE_POOL or M2M',
    MAIN_MINIMUM_TERM_MONTHS NUMBER(3,0)  COMMENT 'Its minimum term in months (0 for Floco and the residential mobile plans)',
    MOBILE_LINES             NUMBER(8,0)  COMMENT 'Mobile lines active at the end of the month, IoT/M2M SIMs excluded',
    HAS_BROADBAND            BOOLEAN      COMMENT 'Fixed internet active at the end of the month',
    HAS_TV                   BOOLEAN      COMMENT 'Television active at the end of the month',
    TV_PACKS                 NUMBER(3,0)  COMMENT 'TV packs (cinema, sports) active at the end of the month',
    IN_COMMITMENT            BOOLEAN      COMMENT 'A contract in commitment on the month''s snapshot date (FCT_CONTRACT_MONTH)',
    MONTHS_TO_COMMITMENT_END NUMBER(4,0)  COMMENT 'Months from then to the nearest commitment end; NULL out of commitment',
    PLAN_CHANGE_12M          BOOLEAN      COMMENT 'Changed plan or moved to Floco in the twelve months to the end of the month',
    MONTHS_OVER_ALLOWANCE_3M NUMBER(1,0)  COMMENT 'Months, of the month and the two before it, in which a capped mobile line used more data than its allowance (full months)',
    OVER_ACCESS_ID           NUMBER(38,0) COMMENT 'The capped line most often over its allowance in those months; NULL when none was',
    OVER_OFFERING_ID         NUMBER(38,0) COMMENT 'That line''s offering at the end of the month',
    DATA_PACKS_EUR_MONTH     NUMBER(12,2) COMMENT 'Average monthly spend on extra 5 GB data packs in the month and the two before it, excluding VAT (rated from August 2026: read by the decisions, not by the model)',
    LATE_BILLS_6M            NUMBER(3,0)  COMMENT 'Bills due in the six months to the end of the month that were not paid by their due date',
    UNPAID_PAST_DUE          BOOLEAN      COMMENT 'A bill past its due date and still unpaid at the end of the month',
    CREDIT_SCORE             NUMBER(4,0)  COMMENT 'Credit score on the latest bill due by the end of the month (150 to 999); NULL without bills (prepaid)',
    PAYMENT_METHOD           VARCHAR      COMMENT 'Payment method of that bill',
    HAS_APP_ACCOUNT          BOOLEAN      COMMENT 'Customer-area or App Snow account open at the end of the month',
    IS_LOYALTY_MEMBER        BOOLEAN      COMMENT 'Snow Pontos member at the end of the month',
    TICKETS_6M               NUMBER(4,0)  COMMENT 'Trouble tickets opened in the six months before the month (the month itself left out)',
    OUTAGE_DAYS_6M           NUMBER(4,0)  COMMENT 'Days without service credited for outages in the six months before the month',
    CONTACTS_6M              NUMBER(5,0)  COMMENT 'Contacts with customer care in the six months before the month, cancellation requests and written complaints left out',
    COVERAGE_CONTACTS_6M     NUMBER(5,0)  COMMENT 'Of those, contacts about coverage, faults and service failures',
    MONTH_OF_YEAR            VARCHAR      COMMENT 'Month of the year, as text: the season of the two months the target looks at',
    CONSTRAINT PK_FCT_NBA_FEATURE PRIMARY KEY (CUSTOMER_ID, MONTH_START) RELY
) COMMENT = 'Next best action: what was known about each customer at the end of a month, for the churn model and the decisions'
AS
WITH s AS (
    SELECT s.*, LAST_DAY(s.MONTH_START) AS MONTH_END FROM SID_ANALYTICS.SEMANTIC.NBA_SPINE s
), cell AS (
    SELECT HOME_H3_R6, COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER WHERE HOME_H3_R6 IS NOT NULL GROUP BY 1
), rev AS (
    SELECT s.CUSTOMER_ID, s.MONTH_START, AVG(COALESCE(r.BILLED_NET_EUR, 0) + COALESCE(r.TOPUP_NET_EUR, 0)) AS REVENUE_3M_EUR
    FROM s JOIN SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_REVENUE_MONTH r
      ON r.CUSTOMER_ID = s.CUSTOMER_ID AND r.MONTH_START BETWEEN DATEADD(month, -2, s.MONTH_START) AND s.MONTH_START
    GROUP BY 1, 2
), main AS (
    SELECT s.CUSTOMER_ID, s.MONTH_START, o.OFFERING_ID, o.OFFERING_CODE, o.OFFER_TYPE, o.MINIMUM_TERM_MONTHS
    FROM s
    JOIN SID_ANALYTICS.SEMANTIC.FCT_SUBSCRIPTION_MONTH sm ON sm.CUSTOMER_ID = s.CUSTOMER_ID AND sm.MONTH_START = s.MONTH_START AND sm.IS_ACTIVE_AT_END
    JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING o ON o.OFFERING_ID = sm.OFFERING_ID AND o.OFFER_TYPE <> 'ADDON'
    QUALIFY ROW_NUMBER() OVER (PARTITION BY s.CUSTOMER_ID, s.MONTH_START
                               ORDER BY o.IS_BUNDLE DESC, o.MONTHLY_PRICE_NET_EUR DESC NULLS LAST, sm.SUBSCRIPTION_ID) = 1
), held AS (
    SELECT s.CUSTOMER_ID, s.MONTH_START,
           COUNT_IF(a.ACCESS_TYPE_CODE = 'MOBILE' AND NOT a.IS_M2M) AS MOBILE_LINES,
           BOOLOR_AGG(a.ACCESS_TYPE_CODE = 'BROADBAND') AS HAS_BROADBAND,
           BOOLOR_AGG(a.ACCESS_TYPE_CODE = 'TV') AS HAS_TV,
           COUNT_IF(a.ACCESS_TYPE_CODE = 'TV_PACK') AS TV_PACKS
    FROM s JOIN SID_ANALYTICS.SEMANTIC.FCT_ACCESS_MONTH a
      ON a.CUSTOMER_ID = s.CUSTOMER_ID AND a.MONTH_START = s.MONTH_START AND a.IS_ACTIVE_AT_END
    GROUP BY 1, 2
), term AS (
    SELECT s.CUSTOMER_ID, s.MONTH_START, BOOLOR_AGG(c.IS_IN_COMMITMENT_AT_END) AS IN_COMMITMENT,
           MIN(IFF(c.IS_IN_COMMITMENT_AT_END, c.MONTHS_TO_COMMITMENT_END, NULL)) AS MONTHS_TO_COMMITMENT_END
    FROM s JOIN SID_ANALYTICS.SEMANTIC.FCT_CONTRACT_MONTH c ON c.CUSTOMER_ID = s.CUSTOMER_ID AND c.MONTH_START = s.MONTH_START
    GROUP BY 1, 2
), chg AS (
    SELECT DISTINCT s.CUSTOMER_ID, s.MONTH_START
    FROM s JOIN SID_ANALYTICS.SEMANTIC.FCT_SUBSCRIPTION_MONTH sm
      ON sm.CUSTOMER_ID = s.CUSTOMER_ID AND sm.IS_MIGRATION AND sm.MONTH_START BETWEEN DATEADD(month, -11, s.MONTH_START) AND s.MONTH_START
), over_line AS (
    SELECT s.CUSTOMER_ID, s.MONTH_START, u.ACCESS_ID,
           COUNT_IF(u.DATA_MB > k.DATA_ALLOWANCE_GB * 1024) AS MONTHS_OVER, SUM(u.DATA_MB) AS MB
    FROM s
    JOIN SID_ANALYTICS.SEMANTIC.FCT_LINE_USAGE_MONTH u ON u.CUSTOMER_ID = s.CUSTOMER_ID
      AND u.MONTH_START BETWEEN DATEADD(month, -2, s.MONTH_START) AND s.MONTH_START AND u.IS_FULL_MONTH AND NOT u.IS_M2M
    JOIN SID_ANALYTICS.SEMANTIC.DIM_COMPONENT k ON k.COMPONENT_ID = u.COMPONENT_ID AND k.DATA_ALLOWANCE_GB IS NOT NULL AND NOT k.IS_UNLIMITED_DATA
    GROUP BY 1, 2, 3
), over_top AS (
    SELECT o.CUSTOMER_ID, o.MONTH_START, o.ACCESS_ID, o.MONTHS_OVER, a.OFFERING_ID
    FROM over_line o
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_ACCESS_MONTH a ON a.ACCESS_ID = o.ACCESS_ID AND a.MONTH_START = o.MONTH_START
    QUALIFY ROW_NUMBER() OVER (PARTITION BY o.CUSTOMER_ID, o.MONTH_START ORDER BY o.MONTHS_OVER DESC, o.MB DESC, o.ACCESS_ID) = 1
), packs AS (
    SELECT s.CUSTOMER_ID, s.MONTH_START, SUM(p.AMOUNT_EUR) / 3 AS DATA_PACKS_EUR_MONTH
    FROM s JOIN SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE p ON p.CUSTOMER_ID = s.CUSTOMER_ID AND p.CHARGE_KIND_CODE = 'UP-PACOTE-5GB'
      AND p.USAGE_MONTH BETWEEN DATEADD(month, -2, s.MONTH_START) AND s.MONTH_START
    GROUP BY 1, 2
), bills AS (
    -- What the month's end knew: a bill counts as late once its due date passed unpaid.
    SELECT s.CUSTOMER_ID, s.MONTH_START,
           COUNT_IF(b.DUE_DATE > DATEADD(month, -6, s.MONTH_END) AND COALESCE(b.PAID_DATE, '9999-12-31'::DATE) > b.DUE_DATE) AS LATE_BILLS_6M,
           BOOLOR_AGG(b.DUE_DATE < s.MONTH_END AND COALESCE(b.PAID_DATE, '9999-12-31'::DATE) > s.MONTH_END) AS UNPAID_PAST_DUE,
           MAX_BY(b.CREDIT_SCORE, b.DUE_DATE) AS CREDIT_SCORE,
           MAX_BY(b.PAYMENT_METHOD, b.DUE_DATE) AS PAYMENT_METHOD
    FROM s JOIN SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION b
      ON b.CUSTOMER_ID = s.CUSTOMER_ID AND b.DUE_DATE <= s.MONTH_END AND b.DUE_DATE > DATEADD(month, -12, s.MONTH_END)
    GROUP BY 1, 2
), tix AS (
    SELECT s.CUSTOMER_ID, s.MONTH_START, COUNT(*) AS TICKETS_6M
    FROM s JOIN SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET t ON t.CUSTOMER_ID = s.CUSTOMER_ID
      AND t.OPENED_MONTH BETWEEN DATEADD(month, -6, s.MONTH_START) AND DATEADD(month, -1, s.MONTH_START)
    GROUP BY 1, 2
), outage AS (
    SELECT s.CUSTOMER_ID, s.MONTH_START, SUM(sc.DAYS_DOWN) AS OUTAGE_DAYS_6M
    FROM s JOIN SID_ANALYTICS.SEMANTIC.FCT_SERVICE_CREDIT sc ON sc.CUSTOMER_ID = s.CUSTOMER_ID AND sc.CREDIT_KIND = 'Indisponibilidade'
      AND sc.CREDITED_MONTH BETWEEN DATEADD(month, -6, s.MONTH_START) AND DATEADD(month, -1, s.MONTH_START)
    GROUP BY 1, 2
), care AS (
    -- Contacts rise with how much trouble the network gives a customer, and again in the month a
    -- customer leaves and the month before: the month itself, cancellation requests and written
    -- complaints (dated around a departure) are left out.
    SELECT s.CUSTOMER_ID, s.MONTH_START, COUNT(*) AS CONTACTS_6M,
           COUNT_IF(k.REASON IN ('Cobertura de rede', 'Avaria técnica') OR k.REASON LIKE 'Falha de serviço%') AS COVERAGE_CONTACTS_6M
    FROM s JOIN SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT k ON k.CUSTOMER_ID = s.CUSTOMER_ID
      AND k.CONTACT_MONTH BETWEEN DATEADD(month, -6, s.MONTH_START) AND DATEADD(month, -1, s.MONTH_START)
      AND k.REASON <> 'Pedido de cancelamento' AND k.REASON NOT LIKE 'Reclamação%'
    GROUP BY 1, 2
)
SELECT s.CUSTOMER_ID, s.MONTH_START, s.SAMPLE_ROLE, s.CHURN_NEXT_2M,
       IFF(s.SAMPLE_ROLE = 'Decisão', COALESCE(c.CONSENT_PROFILING, FALSE), TRUE),
       c.SEGMENT_CODE, c.BRAND, c.REGION, c.DISTRICT, cell.N,
       cm.TENURE_MONTHS, ROUND(rev.REVENUE_3M_EUR, 2),
       main.OFFERING_ID, main.OFFERING_CODE, main.OFFER_TYPE, main.MINIMUM_TERM_MONTHS,
       COALESCE(held.MOBILE_LINES, 0), COALESCE(held.HAS_BROADBAND, FALSE), COALESCE(held.HAS_TV, FALSE), COALESCE(held.TV_PACKS, 0),
       COALESCE(term.IN_COMMITMENT, FALSE), term.MONTHS_TO_COMMITMENT_END, chg.CUSTOMER_ID IS NOT NULL,
       COALESCE(ov.MONTHS_OVER, 0), IFF(ov.MONTHS_OVER > 0, ov.ACCESS_ID, NULL), IFF(ov.MONTHS_OVER > 0, ov.OFFERING_ID, NULL),
       ROUND(COALESCE(packs.DATA_PACKS_EUR_MONTH, 0), 2),
       COALESCE(bills.LATE_BILLS_6M, 0), COALESCE(bills.UNPAID_PAST_DUE, FALSE), bills.CREDIT_SCORE, bills.PAYMENT_METHOD,
       COALESCE(d.HAS_ACCOUNT, FALSE), COALESCE(l.IS_MEMBER_AT_END, FALSE),
       COALESCE(tix.TICKETS_6M, 0), COALESCE(outage.OUTAGE_DAYS_6M, 0),
       COALESCE(care.CONTACTS_6M, 0), COALESCE(care.COVERAGE_CONTACTS_6M, 0),
       TO_VARCHAR(MONTH(s.MONTH_START))
FROM s
JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = s.CUSTOMER_ID
LEFT JOIN cell ON cell.HOME_H3_R6 = c.HOME_H3_R6
LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH cm ON cm.CUSTOMER_ID = s.CUSTOMER_ID AND cm.MONTH_START = s.MONTH_START
LEFT JOIN rev ON rev.CUSTOMER_ID = s.CUSTOMER_ID AND rev.MONTH_START = s.MONTH_START
LEFT JOIN main ON main.CUSTOMER_ID = s.CUSTOMER_ID AND main.MONTH_START = s.MONTH_START
LEFT JOIN held ON held.CUSTOMER_ID = s.CUSTOMER_ID AND held.MONTH_START = s.MONTH_START
LEFT JOIN term ON term.CUSTOMER_ID = s.CUSTOMER_ID AND term.MONTH_START = s.MONTH_START
LEFT JOIN chg ON chg.CUSTOMER_ID = s.CUSTOMER_ID AND chg.MONTH_START = s.MONTH_START
LEFT JOIN over_top ov ON ov.CUSTOMER_ID = s.CUSTOMER_ID AND ov.MONTH_START = s.MONTH_START
LEFT JOIN packs ON packs.CUSTOMER_ID = s.CUSTOMER_ID AND packs.MONTH_START = s.MONTH_START
LEFT JOIN bills ON bills.CUSTOMER_ID = s.CUSTOMER_ID AND bills.MONTH_START = s.MONTH_START
LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_DIGITAL_CUSTOMER_MONTH d ON d.CUSTOMER_ID = s.CUSTOMER_ID AND d.MONTH_START = s.MONTH_START
LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_MONTH l ON l.CUSTOMER_ID = s.CUSTOMER_ID AND l.MONTH_START = s.MONTH_START
LEFT JOIN tix ON tix.CUSTOMER_ID = s.CUSTOMER_ID AND tix.MONTH_START = s.MONTH_START
LEFT JOIN outage ON outage.CUSTOMER_ID = s.CUSTOMER_ID AND outage.MONTH_START = s.MONTH_START
LEFT JOIN care ON care.CUSTOMER_ID = s.CUSTOMER_ID AND care.MONTH_START = s.MONTH_START
ORDER BY s.CUSTOMER_ID, s.MONTH_START;

-- -----------------------------------------------------------------------------
-- NBA_CHURN_MODEL: gradient boosting (SNOWFLAKE.ML.CLASSIFICATION) trained on the training rows to
-- tell who leaves within two months. Its own evaluation is off: the test months below measure it.
-- The algorithm cannot be seeded, so a rebuild can move scores slightly.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE SNOWFLAKE.ML.CLASSIFICATION SID_ANALYTICS.SEMANTIC.NBA_CHURN_MODEL(
    INPUT_DATA => SYSTEM$QUERY_REFERENCE('SELECT SEGMENT_CODE, BRAND, REGION, DISTRICT, HOME_CELL_CUSTOMERS, TENURE_MONTHS, REVENUE_3M_EUR, MAIN_OFFERING_CODE, MAIN_OFFER_TYPE, MAIN_MINIMUM_TERM_MONTHS, MOBILE_LINES, HAS_BROADBAND, HAS_TV, TV_PACKS, IN_COMMITMENT, MONTHS_TO_COMMITMENT_END, PLAN_CHANGE_12M, MONTHS_OVER_ALLOWANCE_3M, LATE_BILLS_6M, UNPAID_PAST_DUE, CREDIT_SCORE, PAYMENT_METHOD, HAS_APP_ACCOUNT, IS_LOYALTY_MEMBER, TICKETS_6M, OUTAGE_DAYS_6M, CONTACTS_6M, COVERAGE_CONTACTS_6M, MONTH_OF_YEAR, CHURN_NEXT_2M FROM SID_ANALYTICS.SEMANTIC.FCT_NBA_FEATURE WHERE SAMPLE_ROLE = ''Treino'''),
    TARGET_COLNAME => 'CHURN_NEXT_2M',
    CONFIG_OBJECT => {'evaluate': FALSE}
);

-- NBA_SCORE: the model's score for the test rows and for the decision rows of customers who allow
-- profiling, outside large companies and the public sector, as in training (an intermediate of
-- FCT_CHURN_SCORE and FCT_CHURN_TEST). OBJECT_CONSTRUCT leaves a missing feature out, and the
-- model reads it as NULL, as in training.
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.NBA_SCORE (
    CUSTOMER_ID     NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    MONTH_START     DATE         NOT NULL COMMENT 'Month whose end the features describe (NBA_SPINE)',
    SAMPLE_ROLE     VARCHAR      NOT NULL COMMENT 'Teste or Decisão',
    CHURN_NEXT_2M   NUMBER(1,0)  COMMENT 'Target of the test rows: 1 when the customer left in either of the two following months',
    MODEL_SCORE     FLOAT        NOT NULL COMMENT 'The model''s probability of class 1 (it ranks customers; FCT_CHURN_SCORE calibrates it)',
    CONSTRAINT PK_NBA_SCORE PRIMARY KEY (CUSTOMER_ID, MONTH_START) RELY
) COMMENT = 'Next best action: the churn model''s raw score for the test and decision rows'
AS
SELECT f.CUSTOMER_ID, f.MONTH_START, f.SAMPLE_ROLE, f.CHURN_NEXT_2M,
       SID_ANALYTICS.SEMANTIC.NBA_CHURN_MODEL!PREDICT(INPUT_DATA => OBJECT_CONSTRUCT(
           'SEGMENT_CODE', f.SEGMENT_CODE, 'BRAND', f.BRAND, 'REGION', f.REGION, 'DISTRICT', f.DISTRICT,
           'HOME_CELL_CUSTOMERS', f.HOME_CELL_CUSTOMERS, 'TENURE_MONTHS', f.TENURE_MONTHS, 'REVENUE_3M_EUR', f.REVENUE_3M_EUR,
           'MAIN_OFFERING_CODE', f.MAIN_OFFERING_CODE, 'MAIN_OFFER_TYPE', f.MAIN_OFFER_TYPE, 'MAIN_MINIMUM_TERM_MONTHS', f.MAIN_MINIMUM_TERM_MONTHS,
           'MOBILE_LINES', f.MOBILE_LINES, 'HAS_BROADBAND', f.HAS_BROADBAND, 'HAS_TV', f.HAS_TV, 'TV_PACKS', f.TV_PACKS,
           'IN_COMMITMENT', f.IN_COMMITMENT, 'MONTHS_TO_COMMITMENT_END', f.MONTHS_TO_COMMITMENT_END, 'PLAN_CHANGE_12M', f.PLAN_CHANGE_12M,
           'MONTHS_OVER_ALLOWANCE_3M', f.MONTHS_OVER_ALLOWANCE_3M, 'LATE_BILLS_6M', f.LATE_BILLS_6M, 'UNPAID_PAST_DUE', f.UNPAID_PAST_DUE,
           'CREDIT_SCORE', f.CREDIT_SCORE, 'PAYMENT_METHOD', f.PAYMENT_METHOD, 'HAS_APP_ACCOUNT', f.HAS_APP_ACCOUNT,
           'IS_LOYALTY_MEMBER', f.IS_LOYALTY_MEMBER, 'TICKETS_6M', f.TICKETS_6M, 'OUTAGE_DAYS_6M', f.OUTAGE_DAYS_6M,
           'CONTACTS_6M', f.CONTACTS_6M, 'COVERAGE_CONTACTS_6M', f.COVERAGE_CONTACTS_6M,
           'MONTH_OF_YEAR', f.MONTH_OF_YEAR)):probability:"1"::FLOAT
FROM SID_ANALYTICS.SEMANTIC.FCT_NBA_FEATURE f
WHERE f.SAMPLE_ROLE IN ('Teste', 'Decisão') AND f.HAS_PROFILING_CONSENT AND f.SEGMENT_CODE NOT IN ('CORP', 'PUB')
ORDER BY f.CUSTOMER_ID, f.MONTH_START;

-- -----------------------------------------------------------------------------
-- FCT_CHURN_TEST: the test months, with each customer's score decile and whether they left. The
-- model trains with an AUC loss, so its scores rank well but are not probabilities: a decile's
-- share of leavers here is the probability FCT_CHURN_SCORE gives the same decile.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CHURN_TEST (
    MONTH_START     DATE         NOT NULL COMMENT 'Test month whose end the features describe',
    CUSTOMER_ID     NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    MODEL_SCORE     FLOAT        NOT NULL COMMENT 'The model''s score',
    CHURN_DECILE    NUMBER(2,0)  NOT NULL COMMENT 'Score decile among the test rows: 1 (least likely to leave) to 10 (most likely)',
    IS_CHURNED_NEXT_2M BOOLEAN   NOT NULL COMMENT 'Left in either of the two following months',
    CONSTRAINT PK_FCT_CHURN_TEST PRIMARY KEY (CUSTOMER_ID, MONTH_START) RELY
) COMMENT = 'Next best action: how the churn model ranked the customers of the test months, and who left'
AS
SELECT MONTH_START, CUSTOMER_ID, MODEL_SCORE,
       NTILE(10) OVER (ORDER BY MODEL_SCORE, CUSTOMER_ID, MONTH_START),
       CHURN_NEXT_2M = 1
FROM SID_ANALYTICS.SEMANTIC.NBA_SCORE WHERE SAMPLE_ROLE = 'Teste'
ORDER BY MONTH_START, CUSTOMER_ID;

-- -----------------------------------------------------------------------------
-- FCT_CHURN_SCORE: the churn risk of every active customer who allows profiling, outside large
-- companies and the public sector, at the end of the data: the model's score, its decile by the test
-- months' bands, and that decile's share of leavers in the test months as the probability of leaving
-- in the next two months.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CHURN_SCORE (
    MONTH_START       DATE         NOT NULL COMMENT 'Month of the decision: the last month of the data',
    CUSTOMER_ID       NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER), active at the end of the data and allowing profiling; large companies and public bodies are not scored',
    MODEL_SCORE       FLOAT        NOT NULL COMMENT 'The model''s score, from the last complete month',
    CHURN_DECILE      NUMBER(2,0)  NOT NULL COMMENT 'Decile of the score by the test months'' bands: 1 (least likely to leave) to 10 (most likely)',
    CHURN_PROBABILITY NUMBER(6,4)  NOT NULL COMMENT 'Probability of leaving in the next two months: the share of the test months'' customers in the same decile who left',
    -- Keyed by month and customer like the other month snapshots: a key of the customer alone would make the table one-to-one
    -- with DIM_CUSTOMER, and give the semantic view a second path from the decisions to the months.
    CONSTRAINT PK_FCT_CHURN_SCORE PRIMARY KEY (MONTH_START, CUSTOMER_ID) RELY
) COMMENT = 'Next best action: each active customer''s churn risk at the end of the data (customers who allow profiling)'
AS
WITH cal AS (
    SELECT MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), band AS (
    -- Each decile's share of leavers, never below the decile under it (deciles 8 to 10 differ by
    -- less than the sampling noise).
    SELECT CHURN_DECILE, LOW, MAX(RATE) OVER (ORDER BY CHURN_DECILE ROWS UNBOUNDED PRECEDING) AS RATE
    FROM (SELECT CHURN_DECILE, MIN(MODEL_SCORE) AS LOW, AVG(IFF(IS_CHURNED_NEXT_2M, 1, 0)) AS RATE
          FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_TEST GROUP BY 1)
), d AS (
    SELECT s.CUSTOMER_ID, s.MODEL_SCORE, COALESCE(MAX(b.CHURN_DECILE), 1) AS CHURN_DECILE
    FROM SID_ANALYTICS.SEMANTIC.NBA_SCORE s
    LEFT JOIN band b ON b.LOW <= s.MODEL_SCORE
    WHERE s.SAMPLE_ROLE = 'Decisão'
    GROUP BY 1, 2
)
SELECT cal.LAST_MONTH, d.CUSTOMER_ID, d.MODEL_SCORE, d.CHURN_DECILE, ROUND(b.RATE, 4)
FROM d JOIN band b ON b.CHURN_DECILE = d.CHURN_DECILE CROSS JOIN cal
ORDER BY d.CUSTOMER_ID;

-- -----------------------------------------------------------------------------
-- NBA_MODEL_FEATURE: how much the churn model leans on each feature (SHOW_FEATURE_IMPORTANCE),
-- saved from the method's result on this connection.
-- -----------------------------------------------------------------------------
EXECUTE IMMEDIATE $$
BEGIN
    CALL SID_ANALYTICS.SEMANTIC.NBA_CHURN_MODEL!SHOW_FEATURE_IMPORTANCE();
    CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.NBA_MODEL_FEATURE (
        MONTH_START   DATE         NOT NULL COMMENT 'Month of the decision: the last month of the data',
        FEATURE_RANK  NUMBER(3,0)  NOT NULL COMMENT 'Rank of the feature by importance, 1 the most',
        FEATURE       VARCHAR      NOT NULL COMMENT 'Feature (a column of FCT_NBA_FEATURE)',
        IMPORTANCE    FLOAT        NOT NULL COMMENT 'Its share of the model''s splits (the shares add up to 1)',
        CONSTRAINT PK_NBA_MODEL_FEATURE PRIMARY KEY (FEATURE) RELY
    ) COMMENT = 'Next best action: how much the churn model leans on each feature'
    AS SELECT (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH), $1, $2, $3
       FROM TABLE(RESULT_SCAN(LAST_QUERY_ID()));
    RETURN 'churn model: ' || (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.NBA_MODEL_FEATURE) || ' features ranked';
END;
$$;

-- -----------------------------------------------------------------------------
-- NBA_MODEL_INFO: one row on what the churn model learned from and how it did on the test months:
-- the area under the ROC curve (0.5 is chance) and the share of leavers among the tenth most at
-- risk against the share among all.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.NBA_MODEL_INFO (
    MONTH_START           DATE          NOT NULL COMMENT 'Month of the decision: the last month of the data',
    TRAINED_AT            TIMESTAMP_NTZ NOT NULL COMMENT 'When the model was trained (UTC)',
    TRAINING_FROM         DATE          NOT NULL COMMENT 'First month of the training rows',
    TRAINING_TO           DATE          NOT NULL COMMENT 'Last month of the training rows',
    TRAINING_ROWS         NUMBER(12,0)  NOT NULL COMMENT 'Customer-months the model learned from',
    TRAINING_CHURN_RATE   NUMBER(6,4)   NOT NULL COMMENT 'Their share who left within two months',
    TEST_FROM             DATE          NOT NULL COMMENT 'First test month',
    TEST_TO               DATE          NOT NULL COMMENT 'Last test month',
    TEST_ROWS             NUMBER(12,0)  NOT NULL COMMENT 'Customer-months the model was tested on',
    TEST_CHURN_RATE       NUMBER(6,4)   NOT NULL COMMENT 'Their share who left within two months',
    TEST_AUC              NUMBER(6,4)   NOT NULL COMMENT 'Area under the ROC curve on the test months: 0.5 is chance, 1 a perfect ranking',
    TOP_DECILE_CHURN_RATE NUMBER(6,4)   NOT NULL COMMENT 'Share who left among the test months'' tenth most at risk',
    TOP_DECILE_LIFT       NUMBER(6,2)   NOT NULL COMMENT 'That share over the test months'' share',
    SCORED_CUSTOMERS      NUMBER(12,0)  NOT NULL COMMENT 'Active customers scored at the end of the data (those who allow profiling)',
    FEATURES              NUMBER(3,0)   NOT NULL COMMENT 'Features the model reads',
    CONSTRAINT PK_NBA_MODEL_INFO PRIMARY KEY (MONTH_START) RELY
) COMMENT = 'Next best action: how the churn model was trained and how it did on the test months'
AS
WITH cal AS (
    SELECT MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), tr AS (
    SELECT MIN(MONTH_START) AS F, MAX(MONTH_START) AS T, COUNT(*) AS N, AVG(CHURN_NEXT_2M) AS R
    FROM SID_ANALYTICS.SEMANTIC.NBA_SPINE WHERE SAMPLE_ROLE = 'Treino'
), te AS (
    SELECT MIN(MONTH_START) AS F, MAX(MONTH_START) AS T, COUNT(*) AS N, AVG(IFF(IS_CHURNED_NEXT_2M, 1, 0)) AS R,
           AVG(IFF(CHURN_DECILE = 10, IFF(IS_CHURNED_NEXT_2M, 1, 0), NULL)) AS TOP
    FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_TEST
), rn AS (
    SELECT IS_CHURNED_NEXT_2M, MODEL_SCORE, ROW_NUMBER() OVER (ORDER BY MODEL_SCORE, CUSTOMER_ID, MONTH_START) AS RN
    FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_TEST
), r AS (
    -- Tied scores share their average rank (the Mann-Whitney form of the AUC).
    SELECT IS_CHURNED_NEXT_2M, AVG(RN) OVER (PARTITION BY MODEL_SCORE) AS AVG_RANK FROM rn
), auc AS (
    SELECT (SUM(IFF(IS_CHURNED_NEXT_2M, AVG_RANK, 0)) - COUNT_IF(IS_CHURNED_NEXT_2M) * (COUNT_IF(IS_CHURNED_NEXT_2M) + 1) / 2)
           / NULLIF(COUNT_IF(IS_CHURNED_NEXT_2M) * COUNT_IF(NOT IS_CHURNED_NEXT_2M), 0) AS AUC
    FROM r
)
SELECT cal.LAST_MONTH, SYSDATE(), tr.F, tr.T, tr.N, ROUND(tr.R, 4), te.F, te.T, te.N, ROUND(te.R, 4), ROUND(auc.AUC, 4),
       ROUND(te.TOP, 4), ROUND(te.TOP / NULLIF(te.R, 0), 2),
       (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_SCORE),
       (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.NBA_MODEL_FEATURE)
FROM cal CROSS JOIN tr CROSS JOIN te CROSS JOIN auc;

-- -----------------------------------------------------------------------------
-- DIM_NBA_ACTION: the actions, in their order of precedence. Service comes first (a complaint, an
-- open ticket or a fault), then a bill in dunning, then retention, then offers, then the direct
-- debit and the app; within a group the higher expected value goes first. Marketing actions need
-- the channel's consent (RGPD-MKT_*), and wait while a complaint, a fault or a dunning case is
-- open or when a campaign reached the customer in the last 30 days. Acceptance rates: 3% for offers,
-- the response to SnowTelco's upsell campaigns in the data (2% by e-mail to 8% by phone); 40% for a
-- renewal offered when the commitment ends, the share who accept the retention offer in the data;
-- 25% for a retention contact (est.: the share a retention call keeps).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DIM_NBA_ACTION (
    ACTION_CODE      VARCHAR      NOT NULL COMMENT 'Action code',
    ACTION           VARCHAR      NOT NULL COMMENT 'What to do',
    FAMILY           VARCHAR      NOT NULL COMMENT 'Serviço (service), Faturação (billing), Retenção (retention), Oferta (an offer), Digital or Sem ação (no action)',
    PRIORITY_GROUP   NUMBER(2,0)  NOT NULL COMMENT 'Order of precedence, 1 first; within a group the higher expected value comes first',
    IS_MARKETING     BOOLEAN      NOT NULL COMMENT 'A marketing contact: needs the channel''s marketing consent and waits while a complaint, a fault or a dunning case is open, or for 30 days after a campaign contact',
    NEEDS_PROFILING  BOOLEAN      NOT NULL COMMENT 'Chosen from a churn score, usage or top-ups: only for customers who allow profiling (RGPD-PERFIS)',
    CHANNELS         VARCHAR      COMMENT 'Marketing channels in order of preference: the first the customer consented to is used',
    ACCEPTANCE_RATE  NUMBER(4,3)  COMMENT 'Share expected to take it up: 0.03 for offers, 0.40 for a renewal, 0.25 kept by a retention contact (est.)',
    DESCRIPTION      VARCHAR      NOT NULL COMMENT 'When the action applies and what it proposes',
    CONSTRAINT PK_DIM_NBA_ACTION PRIMARY KEY (ACTION_CODE) RELY
) COMMENT = 'Next best action: the actions, their order of precedence and their rules'
AS
SELECT * FROM VALUES
    ('COMPLAINT_REPLY',   'Responder à reclamação',             'Serviço',    1, FALSE, FALSE, NULL, NULL,
     'A written complaint not yet answered: answer it before anything else'),
    ('SERVICE_FOLLOW_UP', 'Acompanhar a avaria',                'Serviço',    2, FALSE, FALSE, NULL, NULL,
     'An open trouble ticket, or a ticket on a network fault in the last 30 days: follow it up'),
    ('PAYMENT_PLAN',      'Propor um plano de pagamento',       'Faturação',  3, FALSE, FALSE, NULL, NULL,
     'A bill in dunning: offer to pay it in instalments before the service is suspended'),
    ('RETENTION',         'Contactar para reter',               'Retenção',   4, TRUE,  TRUE,  'Telemarketing,E-mail,SMS', 0.25,
     'Among the tenth most likely to leave: a retention offer by phone or in writing'),
    ('RENEWAL',           'Renovar a fidelização com vantagem', 'Retenção',   4, TRUE,  FALSE, 'Telemarketing,E-mail,SMS', 0.40,
     'The commitment ends within 90 days: a renewal with an advantage'),
    ('RIGHT_SIZE',        'Passar ao tarifário seguinte',       'Oferta',     5, TRUE,  TRUE,  'E-mail,SMS,Telemarketing', 0.03,
     'A capped line used more than its data in two of the last three months: the next plan up (10 GB to 30 GB to unlimited; 4P to Snow 5 Max)'),
    ('CONVERGENCE',       'Juntar o móvel',                     'Oferta',     5, TRUE,  FALSE, 'E-mail,SMS,Telemarketing', 0.03,
     'Fixed service without a mobile line: the same bundle with mobile, or a mobile plan beside it'),
    ('TV_PACK',           'Juntar um pacote de televisão',      'Oferta',     5, TRUE,  FALSE, 'E-mail,SMS,Telemarketing', 0.03,
     'Television without the cinema pack (or with it, without the sports pack)'),
    ('PREPAID_TO_PLAN',   'Passar do cartão a um tarifário',    'Oferta',     5, TRUE,  TRUE,  'SMS,E-mail,Telemarketing', 0.03,
     'A prepaid card topped up in each of the last three months, by less than Snow Móvel 10 GB costs'),
    ('DIRECT_DEBIT',      'Propor o débito direto',             'Faturação',  6, FALSE, FALSE, NULL, NULL,
     'Two or more of the last six bills paid after their due date, not by direct debit'),
    ('APP_INVITE',        'Convidar para a App Snow',           'Digital',    7, TRUE,  FALSE, 'SMS,E-mail', NULL,
     'No customer-area or App Snow account'),
    ('NO_ACTION',         'Sem ação',                           'Sem ação',   9, FALSE, FALSE, NULL, NULL,
     'Nothing to propose, or a large company or public body its account manager looks after');

-- -----------------------------------------------------------------------------
-- FCT_NEXT_BEST_ACTION: for every customer active at the end of the data, each action its rules
-- allow, in order: actions that can be taken now first (marketing actions held back go last), then
-- by precedence and expected value; rank 1 is the next best action, and it is to be taken now unless
-- it is held back. Large companies and public bodies get Sem ação: their account managers decide.
-- Expected values are over 24 months, excluding VAT: an offer's acceptance x its monthly revenue
-- change x 24; a retention action's acceptance x the probability of leaving within a year (from
-- the two-month probability) x the customer's monthly revenue x 24. Customers who are not scored
-- take their segment's share of leavers, in or out of commitment, in the test months.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_NEXT_BEST_ACTION (
    MONTH_START          DATE         NOT NULL COMMENT 'Month of the decision: the last month of the data',
    SNAPSHOT_DATE        DATE         NOT NULL COMMENT 'Day the decision describes: the end of the data',
    CUSTOMER_ID          NUMBER(38,0) NOT NULL COMMENT 'Customer active at the end of the data (DIM_CUSTOMER)',
    ACTION_RANK          NUMBER(2,0)  NOT NULL COMMENT 'The action''s place among the customer''s actions: 1 is the next best action',
    IS_BEST              BOOLEAN      NOT NULL COMMENT 'TRUE for the next best action (rank 1)',
    ACTION_CODE          VARCHAR      NOT NULL COMMENT 'Action (DIM_NBA_ACTION)',
    OFFERING_ID          NUMBER(38,0) COMMENT 'Offering proposed (DIM_OFFERING): the plan, bundle or pack; NULL for service, billing, retention and digital actions',
    CHANNEL              VARCHAR      COMMENT 'Contacto de serviço for service and billing; for marketing the first of the action''s channels (Telemarketing, E-mail, SMS) the customer consented to, NULL when none',
    IS_CONTACT_NOW       BOOLEAN      NOT NULL COMMENT 'TRUE for the next best action when it can be taken now (not held back, not Sem ação)',
    HOLD_REASON          VARCHAR      COMMENT 'Why a marketing action waits: Sem consentimento de marketing, Reclamação por responder, Avaria por resolver, Fatura em cobrança or Contactado há menos de 30 dias; for Sem ação, Gerido pelo gestor de cliente or Nada a propor',
    REASONS              VARCHAR      NOT NULL COMMENT 'The facts it rests on, as codes separated by '', '': OPEN_COMPLAINT, OPEN_TICKET, NETWORK_FAULT, BILL_IN_DUNNING, PAID_LATE, COMMITMENT_ENDS, HIGH_CHURN_RISK, OUT_OF_COMMITMENT, OVER_ALLOWANCE, BUYS_DATA_PACKS, NO_MOBILE_LINE, TV_WITHOUT_PACK, STEADY_TOP_UPS, NO_APP_ACCOUNT, ACCOUNT_MANAGED, NOTHING_TO_PROPOSE',
    EXPECTED_VALUE_EUR   NUMBER(12,2) COMMENT 'Expected value over 24 months, excluding VAT (offers and retention; NULL otherwise); negative for a next plan that costs less than the data packs it saves',
    REVENUE_CHANGE_EUR   NUMBER(10,2) COMMENT 'Monthly revenue change if an offer is taken, excluding VAT: the new price less the current one, or the price of the plan or pack added, less the data packs it saves',
    CUSTOMER_SAVING_EUR  NUMBER(10,2) COMMENT 'Monthly saving for the customer when the next plan costs less than the extra data packs they buy',
    MONTHLY_REVENUE_EUR  NUMBER(12,2) COMMENT 'Customer''s average monthly revenue of the last three complete months, excluding VAT',
    CHURN_PROBABILITY    NUMBER(6,4)  COMMENT 'Probability of leaving in the next two months (FCT_CHURN_SCORE); NULL for customers who do not allow profiling',
    CHURN_DECILE         NUMBER(2,0)  COMMENT 'Churn risk decile, 1 to 10 (FCT_CHURN_SCORE); NULL when not scored',
    CONSENT_BASIS        VARCHAR      NOT NULL COMMENT 'What the action rests on: Contrato (service and billing), Consentimento de marketing, or Consentimento de marketing e de perfis',
    COMMITMENT_END_DATE  DATE         COMMENT 'First day out of commitment of the customer''s nearest contract in force',
    VALID_UNTIL          DATE         NOT NULL COMMENT 'Last day the decision holds: 30 days after the end of the data',
    CONSTRAINT PK_FCT_NEXT_BEST_ACTION PRIMARY KEY (CUSTOMER_ID, ACTION_CODE) RELY
) COMMENT = 'Next best action: every active customer''s possible actions in order, with the one to take now'
AS
WITH cal AS (
    SELECT MAX(MONTH_START) AS LAST_MONTH, MAX(SNAPSHOT_DATE) AS DATA_END, MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_COMPLETE
    FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), base_rate AS (
    SELECT SEGMENT_CODE, IN_COMMITMENT, AVG(CHURN_NEXT_2M) AS P
    FROM SID_ANALYTICS.SEMANTIC.FCT_NBA_FEATURE WHERE SAMPLE_ROLE = 'Teste' GROUP BY 1, 2
), overall AS (
    SELECT AVG(CHURN_NEXT_2M) AS P FROM SID_ANALYTICS.SEMANTIC.FCT_NBA_FEATURE WHERE SAMPLE_ROLE = 'Teste'
), cust AS (
    SELECT f.CUSTOMER_ID, f.SEGMENT_CODE IN ('CORP', 'PUB') AS IS_ACCOUNT_MANAGED,
           COALESCE(f.REVENUE_3M_EUR, 0) AS MONTHLY_REVENUE, f.IN_COMMITMENT, f.MONTHS_OVER_ALLOWANCE_3M, f.OVER_OFFERING_ID,
           f.DATA_PACKS_EUR_MONTH, f.LATE_BILLS_6M, f.PAYMENT_METHOD,
           COALESCE(c.CONSENT_EMAIL_MARKETING, FALSE) AS EMAIL_OK, COALESCE(c.CONSENT_SMS_MARKETING, FALSE) AS SMS_OK,
           COALESCE(c.CONSENT_PHONE_MARKETING, FALSE) AS PHONE_OK, COALESCE(c.CONSENT_PROFILING, FALSE) AS PROFILING_OK,
           sc.CHURN_PROBABILITY, sc.CHURN_DECILE, COALESCE(sc.CHURN_PROBABILITY, br.P, o.P) AS P2
    FROM SID_ANALYTICS.SEMANTIC.FCT_NBA_FEATURE f
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = f.CUSTOMER_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_CHURN_SCORE sc ON sc.CUSTOMER_ID = f.CUSTOMER_ID
    LEFT JOIN base_rate br ON br.SEGMENT_CODE = f.SEGMENT_CODE AND br.IN_COMMITMENT = f.IN_COMMITMENT
    CROSS JOIN overall o
    WHERE f.SAMPLE_ROLE = 'Decisão'
), now_main AS (
    -- What they hold at the end of the data: the main subscription and the lines.
    SELECT sm.CUSTOMER_ID, o.OFFERING_CODE, o.MONTHLY_PRICE_NET_EUR AS PRICE, o.BRAND
    FROM SID_ANALYTICS.SEMANTIC.FCT_SUBSCRIPTION_MONTH sm
    CROSS JOIN cal
    JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING o ON o.OFFERING_ID = sm.OFFERING_ID AND o.OFFER_TYPE <> 'ADDON'
    WHERE sm.MONTH_START = cal.LAST_MONTH AND sm.IS_ACTIVE_AT_END
    QUALIFY ROW_NUMBER() OVER (PARTITION BY sm.CUSTOMER_ID ORDER BY o.IS_BUNDLE DESC, o.MONTHLY_PRICE_NET_EUR DESC NULLS LAST, sm.SUBSCRIPTION_ID) = 1
), now_held AS (
    SELECT a.CUSTOMER_ID,
           COUNT_IF(a.ACCESS_TYPE_CODE = 'MOBILE' AND NOT a.IS_M2M) AS MOBILE_LINES,
           BOOLOR_AGG(a.ACCESS_TYPE_CODE = 'TV') AS HAS_TV,
           BOOLOR_AGG(a.ACCESS_TYPE_CODE = 'TV_PACK' AND k.COMPONENT_CODE = 'TV_MOVIES') AS HAS_CINEMA,
           BOOLOR_AGG(a.ACCESS_TYPE_CODE = 'TV_PACK' AND k.COMPONENT_CODE = 'TV_SPORTS') AS HAS_SPORTS
    FROM SID_ANALYTICS.SEMANTIC.FCT_ACCESS_MONTH a
    CROSS JOIN cal
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_COMPONENT k ON k.COMPONENT_ID = a.COMPONENT_ID
    WHERE a.MONTH_START = cal.LAST_MONTH AND a.IS_ACTIVE_AT_END
    GROUP BY 1
), commit_end AS (
    SELECT k.CUSTOMER_ID, MIN(k.COMMITMENT_END_DATE) AS COMMITMENT_END_DATE
    FROM SID_ANALYTICS.SEMANTIC.FCT_CONTRACT k CROSS JOIN cal
    WHERE k.IS_IN_FORCE AND k.COMMITMENT_END_DATE > cal.DATA_END
    GROUP BY 1
), complaint AS (
    SELECT DISTINCT CUSTOMER_ID FROM SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT WHERE NOT IS_REPLIED
), ticket AS (
    SELECT t.CUSTOMER_ID, BOOLOR_AGG(t.IS_OPEN) AS OPEN_TICKET,
           BOOLOR_AGG(t.NETWORK_PROBLEM_ID IS NOT NULL AND t.OPENED_DATE > DATEADD(day, -30, cal.DATA_END)) AS NETWORK_FAULT
    FROM SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET t CROSS JOIN cal
    WHERE t.IS_OPEN OR (t.NETWORK_PROBLEM_ID IS NOT NULL AND t.OPENED_DATE > DATEADD(day, -30, cal.DATA_END))
    GROUP BY 1
), dunning AS (
    SELECT DISTINCT CUSTOMER_ID FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION
    WHERE OUTCOME = 'Em dívida' AND HAS_DUNNING_CASE AND SUSPENDED_DATE IS NULL AND WRITTEN_OFF_DATE IS NULL
), contacted AS (
    SELECT DISTINCT cc.CUSTOMER_ID FROM SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_CONTACT cc CROSS JOIN cal
    WHERE cc.CONTACT_DATE > DATEADD(day, -30, cal.DATA_END)
), app AS (
    SELECT d.CUSTOMER_ID FROM SID_ANALYTICS.SEMANTIC.FCT_DIGITAL_CUSTOMER_MONTH d CROSS JOIN cal
    WHERE d.MONTH_START = cal.LAST_MONTH AND d.HAS_ACCOUNT
), topup AS (
    SELECT r.CUSTOMER_ID, COUNT_IF(r.TOPUP_NET_EUR > 0) AS MONTHS_TOPPED, AVG(COALESCE(r.TOPUP_NET_EUR, 0)) AS AVG_TOPUP
    FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_REVENUE_MONTH r CROSS JOIN cal
    WHERE r.MONTH_START BETWEEN DATEADD(month, -2, cal.LAST_COMPLETE) AND cal.LAST_COMPLETE
    GROUP BY 1
), step AS (
    -- The next plan up for a capped line over its allowance.
    SELECT column1 AS FROM_CODE, column2 AS TO_CODE FROM VALUES
        ('SC_MOV10', 'SC_MOV30'), ('SC_MOV30', 'SC_MOVUNL'), ('FL_MOV50', 'FL_MOVUNL'), ('SB_MOV20', 'SB_MOVUNL'),
        ('SC_4_500', 'SC_5_MAX'), ('SC_4_1G', 'SC_5_MAX')
), conv AS (
    -- Fixed service without a mobile line: the same bundle with mobile (it replaces the bundle) or a mobile plan beside it.
    SELECT column1 AS FROM_CODE, column2 AS TO_CODE, column3 AS REPLACES FROM VALUES
        ('SC_CASA500', 'SC_4_500', TRUE), ('SC_CASA1G', 'SC_4_1G', TRUE), ('SC_CASASAT', 'SC_MOV30', FALSE),
        ('SC_FIB500', 'SC_MOV30', FALSE), ('SC_FIB200_VOZ', 'SC_MOV30', FALSE), ('FL_FIB500', 'FL_MOV50', FALSE),
        ('SB_FIB1G_VOZ', 'SB_MOV20', FALSE)
), x AS (
    SELECT u.*, m.OFFERING_CODE AS MAIN_CODE, m.PRICE AS MAIN_PRICE, m.BRAND AS MAIN_BRAND,
           COALESCE(h.MOBILE_LINES, 0) AS MOBILE_LINES_NOW, COALESCE(h.HAS_TV, FALSE) AS HAS_TV,
           COALESCE(h.HAS_CINEMA, FALSE) AS HAS_CINEMA, COALESCE(h.HAS_SPORTS, FALSE) AS HAS_SPORTS,
           ce.COMMITMENT_END_DATE, cp.CUSTOMER_ID IS NOT NULL AS OPEN_COMPLAINT,
           COALESCE(t.OPEN_TICKET, FALSE) AS OPEN_TICKET, COALESCE(t.NETWORK_FAULT, FALSE) AS NETWORK_FAULT,
           dn.CUSTOMER_ID IS NOT NULL AS IN_DUNNING, ct.CUSTOMER_ID IS NOT NULL AS CONTACTED_30D, ap.CUSTOMER_ID IS NOT NULL AS HAS_APP,
           COALESCE(tp.MONTHS_TOPPED, 0) AS MONTHS_TOPPED, tp.AVG_TOPUP
    FROM cust u
    LEFT JOIN now_main m ON m.CUSTOMER_ID = u.CUSTOMER_ID
    LEFT JOIN now_held h ON h.CUSTOMER_ID = u.CUSTOMER_ID
    LEFT JOIN commit_end ce ON ce.CUSTOMER_ID = u.CUSTOMER_ID
    LEFT JOIN complaint cp ON cp.CUSTOMER_ID = u.CUSTOMER_ID
    LEFT JOIN ticket t ON t.CUSTOMER_ID = u.CUSTOMER_ID
    LEFT JOIN dunning dn ON dn.CUSTOMER_ID = u.CUSTOMER_ID
    LEFT JOIN contacted ct ON ct.CUSTOMER_ID = u.CUSTOMER_ID
    LEFT JOIN app ap ON ap.CUSTOMER_ID = u.CUSTOMER_ID
    LEFT JOIN topup tp ON tp.CUSTOMER_ID = u.CUSTOMER_ID
), cand AS (
    SELECT CUSTOMER_ID, 'COMPLAINT_REPLY' AS ACTION_CODE, NULL::NUMBER(38,0) AS OFFERING_ID, NULL::FLOAT AS REVENUE_CHANGE,
           NULL::FLOAT AS SAVING, 'OPEN_COMPLAINT' AS REASONS
    FROM x WHERE OPEN_COMPLAINT AND NOT IS_ACCOUNT_MANAGED
    UNION ALL
    SELECT CUSTOMER_ID, 'SERVICE_FOLLOW_UP', NULL, NULL, NULL,
           ARRAY_TO_STRING(ARRAY_CONSTRUCT_COMPACT(IFF(OPEN_TICKET, 'OPEN_TICKET', NULL), IFF(NETWORK_FAULT, 'NETWORK_FAULT', NULL)), ', ')
    FROM x WHERE (OPEN_TICKET OR NETWORK_FAULT) AND NOT IS_ACCOUNT_MANAGED
    UNION ALL
    SELECT CUSTOMER_ID, 'PAYMENT_PLAN', NULL, NULL, NULL, 'BILL_IN_DUNNING' FROM x WHERE IN_DUNNING AND NOT IS_ACCOUNT_MANAGED
    UNION ALL
    SELECT CUSTOMER_ID, 'DIRECT_DEBIT', NULL, NULL, NULL, 'PAID_LATE' FROM x
    WHERE LATE_BILLS_6M >= 2 AND PAYMENT_METHOD <> 'Débito Direto SEPA' AND NOT IN_DUNNING AND NOT IS_ACCOUNT_MANAGED
    UNION ALL
    SELECT x.CUSTOMER_ID, 'RENEWAL', NULL, NULL, NULL,
           ARRAY_TO_STRING(ARRAY_CONSTRUCT_COMPACT('COMMITMENT_ENDS', IFF(x.CHURN_DECILE = 10, 'HIGH_CHURN_RISK', NULL)), ', ')
    FROM x CROSS JOIN cal WHERE x.COMMITMENT_END_DATE <= DATEADD(day, 90, cal.DATA_END) AND NOT x.IS_ACCOUNT_MANAGED
    UNION ALL
    SELECT CUSTOMER_ID, 'RETENTION', NULL, NULL, NULL,
           ARRAY_TO_STRING(ARRAY_CONSTRUCT_COMPACT('HIGH_CHURN_RISK', IFF(NOT IN_COMMITMENT, 'OUT_OF_COMMITMENT', NULL)), ', ')
    FROM x WHERE CHURN_DECILE = 10 AND PROFILING_OK AND NOT IS_ACCOUNT_MANAGED
    UNION ALL
    SELECT x.CUSTOMER_ID, 'RIGHT_SIZE', nxt.OFFERING_ID,
           nxt.MONTHLY_PRICE_NET_EUR - cur.MONTHLY_PRICE_NET_EUR - x.DATA_PACKS_EUR_MONTH,
           GREATEST(0, x.DATA_PACKS_EUR_MONTH - (nxt.MONTHLY_PRICE_NET_EUR - cur.MONTHLY_PRICE_NET_EUR)),
           ARRAY_TO_STRING(ARRAY_CONSTRUCT_COMPACT('OVER_ALLOWANCE', IFF(x.DATA_PACKS_EUR_MONTH > 0, 'BUYS_DATA_PACKS', NULL)), ', ')
    FROM x
    JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING cur ON cur.OFFERING_ID = x.OVER_OFFERING_ID
    JOIN step ON step.FROM_CODE = cur.OFFERING_CODE
    JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING nxt ON nxt.OFFERING_CODE = step.TO_CODE
    WHERE x.MONTHS_OVER_ALLOWANCE_3M >= 2 AND x.PROFILING_OK AND NOT x.IS_ACCOUNT_MANAGED
    UNION ALL
    SELECT x.CUSTOMER_ID, 'CONVERGENCE', nxt.OFFERING_ID,
           IFF(conv.REPLACES, nxt.MONTHLY_PRICE_NET_EUR - x.MAIN_PRICE, nxt.MONTHLY_PRICE_NET_EUR), NULL, 'NO_MOBILE_LINE'
    FROM x
    JOIN conv ON conv.FROM_CODE = x.MAIN_CODE
    JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING nxt ON nxt.OFFERING_CODE = conv.TO_CODE
    WHERE x.MOBILE_LINES_NOW = 0 AND NOT x.IS_ACCOUNT_MANAGED
    UNION ALL
    SELECT x.CUSTOMER_ID, 'TV_PACK', p.OFFERING_ID, p.MONTHLY_PRICE_NET_EUR, NULL, 'TV_WITHOUT_PACK'
    FROM x JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING p ON p.OFFERING_CODE = IFF(x.HAS_CINEMA, 'SC_ADD_DESP', 'SC_ADD_CINE')
    WHERE x.HAS_TV AND x.MAIN_BRAND = 'SnowTelco' AND NOT (x.HAS_CINEMA AND x.HAS_SPORTS) AND NOT x.IS_ACCOUNT_MANAGED
    UNION ALL
    SELECT x.CUSTOMER_ID, 'PREPAID_TO_PLAN', p.OFFERING_ID, p.MONTHLY_PRICE_NET_EUR - x.AVG_TOPUP, NULL, 'STEADY_TOP_UPS'
    FROM x JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING p ON p.OFFERING_CODE = 'SC_MOV10'
    WHERE x.MAIN_CODE = 'SC_CARTAO' AND x.MONTHS_TOPPED = 3 AND x.AVG_TOPUP < p.MONTHLY_PRICE_NET_EUR
      AND x.PROFILING_OK AND NOT x.IS_ACCOUNT_MANAGED
    UNION ALL
    SELECT CUSTOMER_ID, 'APP_INVITE', NULL, NULL, NULL, 'NO_APP_ACCOUNT' FROM x WHERE NOT HAS_APP AND NOT IS_ACCOUNT_MANAGED
), ch AS (
    SELECT a.ACTION_CODE, t.INDEX AS POS, TRIM(t.VALUE) AS CHANNEL
    FROM SID_ANALYTICS.SEMANTIC.DIM_NBA_ACTION a, TABLE(SPLIT_TO_TABLE(a.CHANNELS, ',')) t
), pick AS (
    -- The first of the action's channels the customer consented to.
    SELECT c.CUSTOMER_ID, c.ACTION_CODE, MIN_BY(ch.CHANNEL, ch.POS) AS CHANNEL
    FROM cand c
    JOIN x ON x.CUSTOMER_ID = c.CUSTOMER_ID
    JOIN ch ON ch.ACTION_CODE = c.ACTION_CODE
    WHERE (ch.CHANNEL = 'Telemarketing' AND x.PHONE_OK) OR (ch.CHANNEL = 'E-mail' AND x.EMAIL_OK) OR (ch.CHANNEL = 'SMS' AND x.SMS_OK)
    GROUP BY 1, 2
), rows_ AS (
    SELECT c.CUSTOMER_ID, c.ACTION_CODE, c.OFFERING_ID, c.REASONS, a.PRIORITY_GROUP,
           IFF(a.IS_MARKETING, p.CHANNEL, 'Contacto de serviço') AS CHANNEL,
           CASE WHEN NOT a.IS_MARKETING THEN NULL
                WHEN p.CHANNEL IS NULL THEN 'Sem consentimento de marketing'
                WHEN x.OPEN_COMPLAINT THEN 'Reclamação por responder'
                WHEN x.OPEN_TICKET OR x.NETWORK_FAULT THEN 'Avaria por resolver'
                WHEN x.IN_DUNNING THEN 'Fatura em cobrança'
                WHEN x.CONTACTED_30D THEN 'Contactado há menos de 30 dias' END AS HOLD_REASON,
           CASE WHEN a.FAMILY = 'Retenção' THEN a.ACCEPTANCE_RATE * (1 - POWER(1 - x.P2, 6)) * x.MONTHLY_REVENUE * 24
                WHEN a.FAMILY = 'Oferta' THEN a.ACCEPTANCE_RATE * c.REVENUE_CHANGE * 24 END AS EV,
           c.REVENUE_CHANGE, c.SAVING,
           CASE WHEN NOT a.IS_MARKETING THEN 'Contrato' WHEN a.NEEDS_PROFILING THEN 'Consentimento de marketing e de perfis'
                ELSE 'Consentimento de marketing' END AS CONSENT_BASIS
    FROM cand c
    JOIN SID_ANALYTICS.SEMANTIC.DIM_NBA_ACTION a ON a.ACTION_CODE = c.ACTION_CODE
    JOIN x ON x.CUSTOMER_ID = c.CUSTOMER_ID
    LEFT JOIN pick p ON p.CUSTOMER_ID = c.CUSTOMER_ID AND p.ACTION_CODE = c.ACTION_CODE
    UNION ALL
    SELECT x.CUSTOMER_ID, 'NO_ACTION', NULL, IFF(x.IS_ACCOUNT_MANAGED, 'ACCOUNT_MANAGED', 'NOTHING_TO_PROPOSE'), 9, NULL,
           IFF(x.IS_ACCOUNT_MANAGED, 'Gerido pelo gestor de cliente', 'Nada a propor'), NULL, NULL, NULL, 'Contrato'
    FROM x WHERE NOT EXISTS (SELECT 1 FROM cand c WHERE c.CUSTOMER_ID = x.CUSTOMER_ID)
), ranked AS (
    SELECT r.*, ROW_NUMBER() OVER (PARTITION BY r.CUSTOMER_ID
                                   ORDER BY r.HOLD_REASON IS NOT NULL, r.PRIORITY_GROUP, r.EV DESC NULLS LAST, r.ACTION_CODE) AS ACTION_RANK
    FROM rows_ r
)
SELECT cal.LAST_MONTH, cal.DATA_END, r.CUSTOMER_ID, r.ACTION_RANK, r.ACTION_RANK = 1, r.ACTION_CODE, r.OFFERING_ID, r.CHANNEL,
       r.ACTION_RANK = 1 AND r.HOLD_REASON IS NULL AND r.ACTION_CODE <> 'NO_ACTION',
       r.HOLD_REASON, r.REASONS, ROUND(r.EV, 2), ROUND(r.REVENUE_CHANGE, 2), ROUND(r.SAVING, 2),
       ROUND(x.MONTHLY_REVENUE, 2), x.CHURN_PROBABILITY, x.CHURN_DECILE, r.CONSENT_BASIS, x.COMMITMENT_END_DATE,
       DATEADD(day, 30, cal.DATA_END)
FROM ranked r
JOIN x ON x.CUSTOMER_ID = r.CUSTOMER_ID
CROSS JOIN cal
ORDER BY r.CUSTOMER_ID, r.ACTION_RANK;
