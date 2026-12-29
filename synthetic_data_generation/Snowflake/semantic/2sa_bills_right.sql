-- =============================================================================
-- Semantic layer: bills right first time (SV_SERVICE_QUALITY)
-- Three checks a bill run can make before the bills go out, each on SID alone:
--   BR-01 Mensalidade em duplicado  the same price (ProductPrice) charged twice on one bill;
--   BR-02 Fatura após a cessação    a monthly fee on a bill for a month that starts after the
--                                   subscription had ended;
--   BR-03 Desconto em falta         fewer sign-up or retention discounts than the bill's
--                                   subscriptions earn: a sign-up discount (Desconto de adesão) for
--                                   each subscription with a minimum term in its first six months,
--                                   and a retention discount (Desconto de fidelização) for each such
--                                   stand-alone subscription six months or older in a month the
--                                   customer's commitment is a renewal (Refidelização, Renovação do
--                                   período de fidelização or, for business and public customers
--                                   since V5, Renovação do contrato), except in the month the
--                                   customer leaves.
--                                   SID ties discounts to the bill, not to a subscription, so the
--                                   check counts them; the amount missing is the same discount on
--                                   the account's latest earlier bill (unknown without one).
-- FCT_BILL_CHECK_FINDING lists what each check finds, with whether the customer contested the
-- bill (FCT_DISPUTE), what was credited back and whether it became a written complaint.
-- FCT_BILL_CHECK scores each check against the billing errors the data was built with
-- (SID_RAW.SYNTH.W_BILLING_ERROR, the answer key, read only to score): precision (findings that
-- are real errors) and recall (real errors found). FCT_BILL_CHECK_MONTH sums the findings by the
-- month the bill was issued: billed wrongly, credited back, never credited back, complaints.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_BILL_CHECK_FINDING: one row per check and bill (BR-03) or bill line (BR-01, BR-02) found.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_BILL_CHECK_FINDING (
    CHECK_CODE         VARCHAR      NOT NULL COMMENT 'BR-01, BR-02 or BR-03',
    CHECK_NAME         VARCHAR      NOT NULL COMMENT 'Mensalidade em duplicado, Fatura após a cessação or Desconto em falta',
    ITEM_ID            NUMBER(38,0) NOT NULL COMMENT 'What was found: the wrong line (BR-01, BR-02) or the bill (BR-03)',
    CUSTOMER_BILL_ID   NUMBER(38,0) NOT NULL COMMENT 'SID CustomerBill ID of the bill found',
    INVOICE_NO         VARCHAR      COMMENT 'Its invoice number',
    BILL_LINE_ID       NUMBER(38,0) COMMENT 'BR-01, BR-02: the wrong line (SID AppliedCustomerBillingRate ID); NULL for BR-03',
    SUBSCRIPTION_ID    NUMBER(38,0) COMMENT 'BR-01, BR-02: the subscription charged',
    BILLING_ACCOUNT_ID NUMBER(38,0) COMMENT 'SID CustomerBillingAccount ID',
    CUSTOMER_ID        NUMBER(38,0) COMMENT 'Customer billed',
    BILL_MONTH         DATE         NOT NULL COMMENT 'Month of service of the bill',
    BILL_DATE          DATE         COMMENT 'Day the bill was issued',
    ISSUE_MONTH        DATE         COMMENT 'Month the bill was issued',
    DISCOUNTS_MISSING  NUMBER(4,0)  COMMENT 'BR-03: discounts the bill lacks',
    WRONG_EUR          NUMBER(12,2) COMMENT 'Billed wrongly, EUR before VAT: the duplicated fee, the fees after the contract ended, or the discounts missing (NULL when no earlier bill shows their amount)',
    IS_CONTESTED       BOOLEAN      NOT NULL COMMENT 'The customer contested the bill for this reason (FCT_DISPUTE)',
    DISPUTE_ID         NUMBER(38,0) COMMENT 'That contestation',
    CREDITED_EUR       NUMBER(12,2) NOT NULL COMMENT 'Credited back after the contestation, EUR before VAT',
    NEVER_CREDITED_EUR NUMBER(12,2) COMMENT 'Billed wrongly and not credited back',
    IS_COMPLAINT       BOOLEAN      NOT NULL COMMENT 'The contestation became a written complaint',
    IS_KNOWN_ERROR     BOOLEAN      NOT NULL COMMENT 'TRUE when the item is one of the billing errors the data was built with (the answer key): set after the check ran, to score it',
    CONSTRAINT PK_FCT_BILL_CHECK_FINDING PRIMARY KEY (CHECK_CODE, ITEM_ID) RELY
) COMMENT = 'Bills right first time: what three checks before the bill run find, bill by bill, with the contestation, the credit and the complaint that followed'
AS
WITH dup AS (
    -- BR-01: the second charge of the same price on a bill
    SELECT r.APPLIED_CUSTOMER_BILLING_RATE_ID AS BILL_LINE_ID, r.CUSTOMER_BILL_ID, r.QUANTITY AS AMOUNT,
           ROW_NUMBER() OVER (PARTITION BY r.CUSTOMER_BILL_ID, rc.RECURRING_PROD_PRICE_CHARGE_ID ORDER BY r.APPLIED_CUSTOMER_BILLING_RATE_ID) AS RN
    FROM SID_CORE.COMMON.APPLIED_CUSTOMER_BILLING_PRODUCT_RECURRING_CHARGE rc
    JOIN SID_CORE.COMMON.APPLIED_CUSTOMER_BILLING_RATE r ON r.APPLIED_CUSTOMER_BILLING_RATE_ID = rc.APPLIED_CUSTOMER_BILLING_PRODUCT_RECURRING_CHARGE_ID
    WHERE r.QUANTITY > 0
), fee AS (
    -- monthly fees charged to a subscription with its start, end and minimum term
    SELECT l.BILL_LINE_ID, l.CUSTOMER_BILL_ID, l.BILLING_ACCOUNT_ID, l.CUSTOMER_ID, l.BILL_MONTH, l.BILL_DATE, l.SUBSCRIPTION_ID,
           l.AMOUNT_EUR, o.MINIMUM_TERM_MONTHS, o.IS_SELLABLE_STAND_ALONE,
           poi.VALID_FOR_START_DATE_TIME::DATE AS SUB_START, poi.VALID_FOR_END_DATE_TIME::DATE AS SUB_END,
           c.CUSTOMER_UNTIL
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE l
    JOIN SID_CORE.CUSTOMER.PRODUCT_OFFERING_INSTANCE poi ON poi.PRODUCT_OFFERING_INSTANCE_ID = l.SUBSCRIPTION_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING o ON o.OFFERING_ID = l.OFFERING_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = l.CUSTOMER_ID
    WHERE l.LINE_TYPE_CODE = 'RS-MENS' AND NOT l.IS_CREDIT_NOTE AND l.ATTRIBUTION = 'Direta' AND l.AMOUNT_EUR > 0
), ended AS (
    -- BR-02: fees for a month that starts after the subscription ended
    SELECT CUSTOMER_BILL_ID, MIN(BILL_LINE_ID) AS BILL_LINE_ID, MIN(SUBSCRIPTION_ID) AS SUBSCRIPTION_ID, SUM(AMOUNT_EUR) AS AMOUNT
    FROM fee WHERE SUB_END < BILL_MONTH
    GROUP BY 1
), disc AS (
    -- sign-up and retention discounts on each bill, and their amounts
    SELECT CUSTOMER_BILL_ID, BILLING_ACCOUNT_ID, BILL_MONTH,
           COUNT(DISTINCT IFF(DESCRIPTION LIKE 'Desconto de adesão%', BILL_LINE_ID, NULL)) AS SIGNUP,
           COUNT(DISTINCT IFF(DESCRIPTION LIKE 'Desconto de fidelização%', BILL_LINE_ID, NULL)) AS RETENTION,
           -SUM(IFF(DESCRIPTION LIKE 'Desconto de adesão%', AMOUNT_EUR, 0)) AS SIGNUP_EUR,
           -SUM(IFF(DESCRIPTION LIKE 'Desconto de fidelização%', AMOUNT_EUR, 0)) AS RETENTION_EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE
    WHERE LINE_TYPE_CODE = 'RS-DESC' AND NOT IS_CREDIT_NOTE
    GROUP BY 1, 2, 3
), renewed AS (
    -- months a customer's commitment is a renewal: from the month it was signed to the month before
    -- its commitment ends, or before the month a plan change or the customer's exit cut it short
    SELECT DISTINCT k.CUSTOMER_ID, m.MONTH_START
    FROM SID_ANALYTICS.SEMANTIC.FCT_CONTRACT k
    JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH m ON m.MONTH_START >= DATE_TRUNC(month, k.SIGNED_DATE) AND m.MONTH_START < k.COMMITMENT_END_MONTH
     AND (k.ENDED_EARLY_DATE IS NULL OR m.MONTH_START < DATE_TRUNC(month, DATEADD(day, 1, k.ENDED_EARLY_DATE)))
    WHERE k.CONTRACT_KIND IN ('Refidelização', 'Renovação do período de fidelização', 'Renovação do contrato')
), expected AS (
    SELECT f.CUSTOMER_BILL_ID, ANY_VALUE(f.BILLING_ACCOUNT_ID) AS BILLING_ACCOUNT_ID, ANY_VALUE(f.CUSTOMER_ID) AS CUSTOMER_ID,
           ANY_VALUE(f.BILL_MONTH) AS BILL_MONTH, ANY_VALUE(f.BILL_DATE) AS BILL_DATE,
           COUNT(DISTINCT IFF(f.MINIMUM_TERM_MONTHS > 0 AND DATEDIFF(month, f.SUB_START, f.BILL_MONTH) < 6, f.SUBSCRIPTION_ID, NULL)) AS EXP_SIGNUP,
           COUNT(DISTINCT IFF(f.MINIMUM_TERM_MONTHS > 0 AND f.IS_SELLABLE_STAND_ALONE AND DATEDIFF(month, f.SUB_START, f.BILL_MONTH) >= 6
                              AND rn.CUSTOMER_ID IS NOT NULL
                              AND NOT COALESCE(f.CUSTOMER_UNTIL <= DATEADD(day, 1, LAST_DAY(f.BILL_MONTH)), FALSE), f.SUBSCRIPTION_ID, NULL)) AS EXP_RETENTION
    FROM fee f
    LEFT JOIN renewed rn ON rn.CUSTOMER_ID = f.CUSTOMER_ID AND rn.MONTH_START = f.BILL_MONTH
    GROUP BY 1
), missing AS (
    SELECT e.*, GREATEST(0, e.EXP_SIGNUP - COALESCE(d.SIGNUP, 0)) AS MISS_SIGNUP, GREATEST(0, e.EXP_RETENTION - COALESCE(d.RETENTION, 0)) AS MISS_RETENTION
    FROM expected e
    LEFT JOIN disc d ON d.CUSTOMER_BILL_ID = e.CUSTOMER_BILL_ID
    WHERE COALESCE(d.SIGNUP, 0) < e.EXP_SIGNUP OR COALESCE(d.RETENTION, 0) < e.EXP_RETENTION
), missing_eur AS (
    -- each missing discount at the average of the same discount on the account's latest earlier bill that had it
    SELECT m.CUSTOMER_BILL_ID,
           m.MISS_SIGNUP * MAX_BY(IFF(d.SIGNUP > 0, d.SIGNUP_EUR / d.SIGNUP, NULL), IFF(d.SIGNUP > 0, d.BILL_MONTH, NULL)) AS SIGNUP_EUR,
           m.MISS_RETENTION * MAX_BY(IFF(d.RETENTION > 0, d.RETENTION_EUR / d.RETENTION, NULL), IFF(d.RETENTION > 0, d.BILL_MONTH, NULL)) AS RETENTION_EUR
    FROM missing m
    LEFT JOIN disc d ON d.BILLING_ACCOUNT_ID = m.BILLING_ACCOUNT_ID AND d.BILL_MONTH < m.BILL_MONTH
    GROUP BY m.CUSTOMER_BILL_ID, m.MISS_SIGNUP, m.MISS_RETENTION
), found AS (
    SELECT 'BR-01' AS CHECK_CODE, 'Mensalidade em duplicado' AS CHECK_NAME, d.CUSTOMER_BILL_ID, d.BILL_LINE_ID,
           l.SUBSCRIPTION_ID, l.BILLING_ACCOUNT_ID, l.CUSTOMER_ID, l.BILL_MONTH, l.BILL_DATE, NULL::NUMBER AS DISCOUNTS_MISSING, d.AMOUNT AS WRONG,
           'MENSALIDADE_DUPLICADA' AS KIND_CODE
    FROM dup d
    JOIN SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE l ON l.BILL_LINE_ID = d.BILL_LINE_ID AND l.ALLOCATION_N = 1
    WHERE d.RN > 1
    UNION ALL
    SELECT 'BR-02', 'Fatura após a cessação', e.CUSTOMER_BILL_ID, e.BILL_LINE_ID, e.SUBSCRIPTION_ID, l.BILLING_ACCOUNT_ID, l.CUSTOMER_ID,
           l.BILL_MONTH, l.BILL_DATE, NULL, e.AMOUNT, 'POS_CESSACAO'
    FROM ended e
    JOIN SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE l ON l.BILL_LINE_ID = e.BILL_LINE_ID AND l.ALLOCATION_N = 1
    UNION ALL
    SELECT 'BR-03', 'Desconto em falta', m.CUSTOMER_BILL_ID, NULL, NULL, m.BILLING_ACCOUNT_ID, m.CUSTOMER_ID, m.BILL_MONTH, m.BILL_DATE,
           m.MISS_SIGNUP + m.MISS_RETENTION,
           -- unknown when a missing kind has no earlier bill to price it
           IFF((m.MISS_SIGNUP > 0 AND me.SIGNUP_EUR IS NULL) OR (m.MISS_RETENTION > 0 AND me.RETENTION_EUR IS NULL), NULL,
               COALESCE(me.SIGNUP_EUR, 0) + COALESCE(me.RETENTION_EUR, 0)),
           'DESCONTO_EM_FALTA'
    FROM missing m
    JOIN missing_eur me ON me.CUSTOMER_BILL_ID = m.CUSTOMER_BILL_ID
), keyed AS (
    -- the answer key, read only to score the checks
    SELECT 'MENSALIDADE_DUPLICADA' AS KIND, 4020000000000000 + CHARGE_N AS ITEM_ID FROM SID_RAW.SYNTH.W_BILLING_ERROR WHERE KIND = 'MENSALIDADE_DUPLICADA'
    UNION ALL
    SELECT KIND, 4010000000000000 + BILL_N FROM SID_RAW.SYNTH.W_BILLING_ERROR WHERE KIND IN ('POS_CESSACAO', 'DESCONTO_EM_FALTA')
)
SELECT f.CHECK_CODE, f.CHECK_NAME, COALESCE(f.BILL_LINE_ID, f.CUSTOMER_BILL_ID), f.CUSTOMER_BILL_ID, bc.BILL_NUMBER, f.BILL_LINE_ID,
       f.SUBSCRIPTION_ID, f.BILLING_ACCOUNT_ID, f.CUSTOMER_ID,
       f.BILL_MONTH, f.BILL_DATE, DATE_TRUNC(month, f.BILL_DATE)::DATE, f.DISCOUNTS_MISSING, ROUND(f.WRONG, 2),
       dp.DISPUTE_ID IS NOT NULL, dp.DISPUTE_ID, COALESCE(dp.CREDIT_EUR, 0),
       IFF(f.WRONG IS NULL, NULL, GREATEST(0, ROUND(f.WRONG, 2) - COALESCE(dp.CREDIT_EUR, 0))),
       COALESCE(dp.COMPLAINT_ID IS NOT NULL, FALSE),
       k.ITEM_ID IS NOT NULL
FROM found f
LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION bc ON bc.BILL_ID = f.CUSTOMER_BILL_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_DISPUTE dp ON dp.CUSTOMER_BILL_ID = f.CUSTOMER_BILL_ID AND dp.KIND_CODE = f.KIND_CODE
LEFT JOIN keyed k ON k.KIND = f.KIND_CODE AND k.ITEM_ID = IFF(f.CHECK_CODE = 'BR-01', f.BILL_LINE_ID, f.CUSTOMER_BILL_ID);

-- -----------------------------------------------------------------------------
-- FCT_BILL_CHECK: each check scored against the answer key, over the whole data.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_BILL_CHECK (
    CHECK_CODE         VARCHAR      NOT NULL COMMENT 'BR-01, BR-02 or BR-03',
    CHECK_NAME         VARCHAR      NOT NULL COMMENT 'Mensalidade em duplicado, Fatura após a cessação or Desconto em falta',
    RULE               VARCHAR      NOT NULL COMMENT 'What the check looks for, in words',
    FINDINGS           NUMBER(9,0)  NOT NULL COMMENT 'Bills (BR-03) or lines (BR-01, BR-02) the check found',
    KNOWN_ERRORS_FOUND NUMBER(9,0)  NOT NULL COMMENT 'Of them, billing errors the data was built with',
    KNOWN_ERRORS       NUMBER(9,0)  NOT NULL COMMENT 'Billing errors of this kind the data was built with (the answer key)',
    PRECISION          NUMBER(6,4)  COMMENT 'Share of the findings that are real errors',
    RECALL             NUMBER(6,4)  COMMENT 'Share of the real errors found',
    WRONG_EUR          NUMBER(14,2) COMMENT 'Billed wrongly on what it found, EUR before VAT, where the amount is known',
    KNOWN_WRONG_EUR    NUMBER(14,2) NOT NULL COMMENT 'Billed wrongly by the errors of this kind the data was built with',
    CONTESTED          NUMBER(9,0)  NOT NULL COMMENT 'Findings the customer contested',
    CREDITED_EUR       NUMBER(14,2) NOT NULL COMMENT 'Credited back after those contestations',
    COMPLAINTS         NUMBER(9,0)  NOT NULL COMMENT 'Contestations that became written complaints',
    CONSTRAINT PK_FCT_BILL_CHECK PRIMARY KEY (CHECK_CODE) RELY
) COMMENT = 'Bills right first time: each check before the bill run scored against the billing errors the data was built with (the answer key)'
AS
WITH k AS (
    SELECT DECODE(KIND, 'MENSALIDADE_DUPLICADA', 'BR-01', 'POS_CESSACAO', 'BR-02', 'BR-03') AS CHECK_CODE, COUNT(*) AS N, SUM(WRONG_NET) AS EUR
    FROM SID_RAW.SYNTH.W_BILLING_ERROR GROUP BY 1
)
SELECT f.CHECK_CODE, ANY_VALUE(f.CHECK_NAME),
       DECODE(f.CHECK_CODE, 'BR-01', 'The same price charged twice on one bill',
                            'BR-02', 'A monthly fee for a month that starts after the subscription ended',
                            'Fewer sign-up or retention discounts than the bill''s subscriptions earn'),
       COUNT(*), COUNT_IF(f.IS_KNOWN_ERROR), ANY_VALUE(k.N),
       ROUND(COUNT_IF(f.IS_KNOWN_ERROR) / COUNT(*), 4), ROUND(COUNT_IF(f.IS_KNOWN_ERROR) / ANY_VALUE(k.N), 4),
       SUM(f.WRONG_EUR), ROUND(ANY_VALUE(k.EUR), 2), COUNT_IF(f.IS_CONTESTED), SUM(f.CREDITED_EUR), COUNT_IF(f.IS_COMPLAINT)
FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_CHECK_FINDING f
JOIN k ON k.CHECK_CODE = f.CHECK_CODE
GROUP BY 1;

-- -----------------------------------------------------------------------------
-- FCT_BILL_CHECK_MONTH: the findings by the month the bill was issued and check.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_BILL_CHECK_MONTH (
    ISSUE_MONTH        DATE         NOT NULL COMMENT 'Month the bills were issued',
    CHECK_CODE         VARCHAR      NOT NULL COMMENT 'BR-01, BR-02 or BR-03',
    CHECK_NAME         VARCHAR      NOT NULL COMMENT 'Mensalidade em duplicado, Fatura após a cessação or Desconto em falta',
    FINDINGS           NUMBER(9,0)  NOT NULL COMMENT 'Bills or lines found',
    WRONG_EUR          NUMBER(14,2) COMMENT 'Billed wrongly, EUR before VAT, where the amount is known',
    CONTESTED          NUMBER(9,0)  NOT NULL COMMENT 'Contested by the customer',
    CREDITED_EUR       NUMBER(14,2) NOT NULL COMMENT 'Credited back',
    NEVER_CREDITED_EUR NUMBER(14,2) COMMENT 'Billed wrongly and not credited back',
    COMPLAINTS         NUMBER(9,0)  NOT NULL COMMENT 'Written complaints that followed',
    CONSTRAINT PK_FCT_BILL_CHECK_MONTH PRIMARY KEY (ISSUE_MONTH, CHECK_CODE) RELY
) COMMENT = 'Bills right first time by month: what the checks before the bill run would have caught, credited back or not, and the complaints that followed'
AS
SELECT ISSUE_MONTH, CHECK_CODE, ANY_VALUE(CHECK_NAME), COUNT(*), SUM(WRONG_EUR), COUNT_IF(IS_CONTESTED), SUM(CREDITED_EUR),
       SUM(NEVER_CREDITED_EUR), COUNT_IF(IS_COMPLAINT)
FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_CHECK_FINDING
WHERE ISSUE_MONTH IS NOT NULL
GROUP BY 1, 2;
