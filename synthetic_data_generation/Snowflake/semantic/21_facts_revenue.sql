-- =============================================================================
-- Semantic layer: revenue facts (SV_REVENUE)
-- Billed revenue at bill-line grain, attributed to subscriptions, and prepaid top-ups.
--
-- SID ties most bill lines to the offering instance (subscription) they charge:
--   recurring and one-time charges -> the ProductPrice they were rated from -> its
--     offering instance (ProductPrice.product)
--   usage charges -> the rated ProductUsage they bill -> the line product -> its
--     offering instance
--   credits that correct a charge (dispute adjustments and rebates) -> the charge they
--     credit (AppliedCustomerBillingCredit.appliedCustomerBillingRate) -> its subscription
-- Discounts, service credits, data packs billed before usage rating, and credit-note
-- lines carry only a bill. Those lines are spread over the subscriptions charged on the
-- bill (for a credit note, the bill it corrects), in proportion to their monthly fees
-- (IFRS 15 allocates a discount to the performance obligations of the contract in
-- proportion to their stand-alone prices):
--   discounts  -> subscriptions with a minimum term (fidelização), which is what the
--                 retention and sign-up discounts reward; all of them when none has one
--   data packs -> subscriptions with a capped postpaid mobile plan; all when none has
--   other lines -> all the subscriptions charged on the bill
-- VAT lines stay at bill level. Allocation keeps every amount: the shares of a line add
-- up to exactly 1. Lines of a monthly bill run count in its service month; credit notes,
-- which are off-cycle bills, in the month they are issued.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_BILL_LINE: one row per bill line, or per subscription a bill-level line is
-- spread over (ALLOCATION_N).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE (
    BILL_LINE_ID       NUMBER(38,0)  NOT NULL COMMENT 'SID AppliedCustomerBillingRate ID',
    ALLOCATION_N       NUMBER(5,0)   NOT NULL COMMENT '1 for a line kept whole; 1 to n when a bill-level line is spread over the bill''s subscriptions',
    CUSTOMER_BILL_ID   NUMBER(38,0)  NOT NULL COMMENT 'SID CustomerBill ID (a monthly bill or a credit note)',
    BILLING_ACCOUNT_ID NUMBER(38,0)  COMMENT 'SID CustomerBillingAccount ID',
    CUSTOMER_ID        NUMBER(38,0)  COMMENT 'Customer that possesses the billing account',
    SUBSCRIPTION_ID    NUMBER(38,0)  COMMENT 'ProductOfferingInstance the amount belongs to; NULL for VAT',
    OFFERING_ID        NUMBER(38,0)  COMMENT 'ProductOfferingSpecification of the subscription',
    BILL_MONTH         DATE          NOT NULL COMMENT 'Month of service of the monthly bill run (PartyBillingCycle); for a credit note, the month it was issued',
    BILL_DATE          DATE          COMMENT 'Issue date of the bill',
    IS_CREDIT_NOTE     BOOLEAN       NOT NULL COMMENT 'Line of a credit note (an off-cycle bill that corrects an earlier bill)',
    LINE_TYPE_CODE     VARCHAR       NOT NULL COMMENT 'RS-MENS, RS-ATIV, RS-ROAM, RS-DADOS, RS-PENAL, RS-SOBRETAXA, RS-DESC, RS-CRED, RS-ACERTO, RS-BONIF or RS-IVA',
    LINE_TYPE          VARCHAR       COMMENT 'Name of the AppliedCustomerBillingRateSpec',
    REVENUE_CODE       VARCHAR       COMMENT 'Ledger account of the line type',
    DESCRIPTION        VARCHAR       COMMENT 'Text printed on the invoice line',
    ROAMING_ZONE       VARCHAR       COMMENT 'Tariff zone of a roaming line (Zona 2 to Zona 4)',
    ROAMING_COUNTRY    VARCHAR       COMMENT 'Country of a roaming line',
    ATTRIBUTION        VARCHAR       NOT NULL COMMENT 'Direta (SID links the line to its subscription), Repartida (spread over the bill''s subscriptions) or Fatura (kept at bill level)',
    ALLOCATION_SHARE   NUMBER(38,12) NOT NULL COMMENT 'Share of the billed line in this row',
    AMOUNT_EUR         NUMBER(38,12) NOT NULL COMMENT 'EUR amount of the row: VAT lines carry VAT, discounts and credits are negative',
    IS_VAT             BOOLEAN       NOT NULL,
    USAGE_MONTH        DATE          COMMENT 'Month the usage on a usage line was used (AppliedCustomerBillingProductUsageRate.periodCoverage); NULL for other lines',
    IS_PRIOR_PERIOD_USAGE BOOLEAN    NOT NULL COMMENT 'Usage line for an earlier month than the bill: roaming records that reached SnowTelco after their month''s bill run',
    CONSTRAINT PK_FCT_BILL_LINE PRIMARY KEY (BILL_LINE_ID, ALLOCATION_N) RELY
) COMMENT = 'Bill lines (AppliedCustomerBillingRate) by type, attributed to the subscription they charge'
AS
WITH line AS (
    SELECT r.APPLIED_CUSTOMER_BILLING_RATE_ID AS BILL_LINE_ID, r.CUSTOMER_BILL_ID, r.CUSTOMER_BILLING_ACCOUNT_ID AS BILLING_ACCOUNT_ID,
           COALESCE(DATE_TRUNC(month, bc.CHARGE_DATE), DATE_TRUNC(month, r.DATE))::DATE AS BILL_MONTH,
           COALESCE(bc.BILLING_DATE, r.DATE)::DATE AS BILL_DATE, bc.PARTY_BILLING_CYCLE_ID IS NULL AS IS_CREDIT_NOTE,
           rs.ID AS LINE_TYPE_CODE, rs.NAME AS LINE_TYPE, rs.REVENUE_CODE, r.DESCRIPTION, r.QUANTITY AS AMOUNT,
           TRY_TO_DATE(ur.PERIOD_COVERAGE || '-01') AS USAGE_MONTH,
           -- the bill whose subscriptions a bill-level line is spread over
           COALESCE(cn.CUSTOMER_BILL_ID, cnb.CORRECTED_BILL_ID, r.CUSTOMER_BILL_ID) AS ALLOCATION_BILL_ID
    FROM SID_CORE.COMMON.APPLIED_CUSTOMER_BILLING_RATE r
    JOIN SID_ANALYTICS.COMMON.APPLIED_CUSTOMER_BILLING_RATE_SPEC rs ON rs.APPLIED_CUSTOMER_BILLING_RATE_SPEC_ID = r.APPLIED_CUSTOMER_BILLING_RATE_SPEC_ID
    LEFT JOIN SID_CORE.ENGAGED_PARTY.PARTY_BILLING_CYCLE bc ON bc.PARTY_BILLING_CYCLE_ID = r.PARTY_BILLING_CYCLE_ID
    LEFT JOIN SID_CORE.COMMON.APPLIED_CUSTOMER_BILLING_PRODUCT_USAGE_RATE ur
      ON ur.APPLIED_CUSTOMER_BILLING_PRODUCT_USAGE_RATE_ID = r.APPLIED_CUSTOMER_BILLING_RATE_ID
    -- a credit-note line adjusts an earlier bill; the credit note's other lines (its VAT) follow it
    LEFT JOIN SID_CORE.CUSTOMER.APPLIED_CUSTOMER_BILL_ADJUSTMENT_ADJUSTS_CUSTOMER_BILL cn
      ON cn.APPLIED_CUSTOMER_BILL_ADJUSTMENT_ID = r.APPLIED_CUSTOMER_BILLING_RATE_ID
    LEFT JOIN (SELECT a.CUSTOMER_BILL_ID AS CREDIT_NOTE_BILL_ID, MIN(x.CUSTOMER_BILL_ID) AS CORRECTED_BILL_ID
               FROM SID_CORE.COMMON.APPLIED_CUSTOMER_BILLING_RATE a
               JOIN SID_CORE.CUSTOMER.APPLIED_CUSTOMER_BILL_ADJUSTMENT_ADJUSTS_CUSTOMER_BILL x ON x.APPLIED_CUSTOMER_BILL_ADJUSTMENT_ID = a.APPLIED_CUSTOMER_BILLING_RATE_ID
               GROUP BY 1) cnb ON cnb.CREDIT_NOTE_BILL_ID = r.CUSTOMER_BILL_ID
    WHERE r.CUSTOMER_BILL_ID IS NOT NULL
), priced AS (
    SELECT rc.APPLIED_CUSTOMER_BILLING_PRODUCT_RECURRING_CHARGE_ID AS BILL_LINE_ID, pp.PRODUCT_ID AS SUBSCRIPTION_ID,
           COALESCE(op.APPLICATION_DURATION <> 'Sem fidelização', FALSE) AS HAS_MINIMUM_TERM
    FROM SID_CORE.COMMON.APPLIED_CUSTOMER_BILLING_PRODUCT_RECURRING_CHARGE rc
    JOIN SID_CORE.PRODUCT.PRODUCT_PRICE pp ON pp.PRODUCT_PRICE_ID = rc.RECURRING_PROD_PRICE_CHARGE_ID
    LEFT JOIN SID_CORE.COMMON.RECURRING_PROD_OFFER_PRICE_CHARGE op ON op.RECURRING_PROD_OFFER_PRICE_CHARGE_ID = pp.PRODUCT_OFFERING_PRICE_ID
    UNION ALL
    SELECT ot.APPLIED_CUSTOMER_BILLING_PRODUCT_ONE_TIME_CHARGE_ID, pp.PRODUCT_ID, FALSE
    FROM SID_CORE.COMMON.APPLIED_CUSTOMER_BILLING_PRODUCT_ONE_TIME_CHARGE ot
    JOIN SID_CORE.PRODUCT.PRODUCT_PRICE pp ON pp.PRODUCT_PRICE_ID = ot.N_1_ID
), rated AS (
    SELECT x.APPLIED_CUSTOMER_BILLING_PRODUCT_USAGE_RATE_ID AS BILL_LINE_ID, MIN(poc.PRODUCT_OFFERING_INSTANCE_ID) AS SUBSCRIPTION_ID
    FROM SID_CORE.COMMON.APPLIED_USAGE_RATE_REPRESENTS_RATED_APPLIED_CUSTOMER_BILLING_PRODUCT_USAGE_RATE x
    JOIN SID_CORE.COMMON.PRODUCT_USAGE pu ON pu.PRODUCT_USAGE_ID = x.PRODUCT_USAGE_ID
    JOIN SID_CORE.CUSTOMER.PRODUCT_OFFERING_INSTANCE_CONTAINS poc ON poc.PRODUCT_ID = pu.PRODUCT_ID
    GROUP BY 1
), charged AS (
    SELECT l.*, COALESCE(p.SUBSCRIPTION_ID, u.SUBSCRIPTION_ID) AS CHARGED_SUBSCRIPTION_ID, COALESCE(p.HAS_MINIMUM_TERM, FALSE) AS HAS_MINIMUM_TERM
    FROM line l
    LEFT JOIN priced p ON p.BILL_LINE_ID = l.BILL_LINE_ID
    LEFT JOIN rated u ON u.BILL_LINE_ID = l.BILL_LINE_ID
), credited AS (
    -- A credit that names the charge it corrects belongs to that charge's subscription.
    SELECT cr.APPLIED_CUSTOMER_BILLING_CREDIT_ID AS BILL_LINE_ID, k.CHARGED_SUBSCRIPTION_ID AS SUBSCRIPTION_ID
    FROM SID_CORE.COMMON.APPLIED_CUSTOMER_BILLING_CREDIT cr
    JOIN charged k ON k.BILL_LINE_ID = cr.APPLIED_CUSTOMER_BILLING_RATE_ID
    WHERE cr.APPLIED_CUSTOMER_BILLING_RATE_ID IS NOT NULL AND k.CHARGED_SUBSCRIPTION_ID IS NOT NULL
), direct AS (
    SELECT c.*, COALESCE(c.CHARGED_SUBSCRIPTION_ID, x.SUBSCRIPTION_ID) AS SUBSCRIPTION_ID
    FROM charged c
    LEFT JOIN credited x ON x.BILL_LINE_ID = c.BILL_LINE_ID
), capped_mobile AS (
    SELECT DISTINCT poc.PRODUCT_OFFERING_INSTANCE_ID AS SUBSCRIPTION_ID
    FROM SID_CORE.CUSTOMER.PRODUCT_OFFERING_INSTANCE_CONTAINS poc
    JOIN SID_CORE.PRODUCT.ATOMIC_PRODUCT ap ON ap.ATOMIC_PRODUCT_ID = poc.PRODUCT_ID
    JOIN SID_ANALYTICS.SEMANTIC.DIM_COMPONENT k ON k.COMPONENT_ID = ap.ATOMIC_PRODUCT_SPECIFICATION_ID
    WHERE k.ACCESS_TYPE_CODE = 'MOBILE' AND NOT k.IS_PREPAID AND NOT k.IS_M2M AND NOT k.IS_UNLIMITED_DATA
), need AS (
    -- Bill and line type pairs with an amount that SID does not tie to a subscription.
    SELECT DISTINCT ALLOCATION_BILL_ID, LINE_TYPE_CODE FROM direct WHERE SUBSCRIPTION_ID IS NULL AND LINE_TYPE_CODE <> 'RS-IVA'
), bill_sub AS (
    -- Subscriptions charged a monthly fee on those bills.
    SELECT d.CUSTOMER_BILL_ID AS ALLOCATION_BILL_ID, d.SUBSCRIPTION_ID, SUM(d.AMOUNT) AS FEES, BOOLOR_AGG(d.HAS_MINIMUM_TERM) AS HAS_TERM,
           ANY_VALUE(cm.SUBSCRIPTION_ID IS NOT NULL) AS HAS_CAPPED_MOBILE
    FROM direct d
    LEFT JOIN capped_mobile cm ON cm.SUBSCRIPTION_ID = d.SUBSCRIPTION_ID
    WHERE d.LINE_TYPE_CODE = 'RS-MENS' AND d.CUSTOMER_BILL_ID IN (SELECT ALLOCATION_BILL_ID FROM need)
    GROUP BY 1, 2
), weight AS (
    SELECT b.ALLOCATION_BILL_ID, b.SUBSCRIPTION_ID, n.LINE_TYPE_CODE,
           CASE n.LINE_TYPE_CODE WHEN 'RS-DESC' THEN IFF(b.HAS_TERM OR NOT b.BILL_HAS_TERM, b.FEES, 0)
                                 WHEN 'RS-DADOS' THEN IFF(b.HAS_CAPPED_MOBILE OR NOT b.BILL_HAS_CAPPED_MOBILE, b.FEES, 0)
                                 ELSE b.FEES END::NUMBER(38,12) AS W
    FROM (SELECT bs.*, BOOLOR_AGG(bs.HAS_TERM) OVER (PARTITION BY bs.ALLOCATION_BILL_ID) AS BILL_HAS_TERM,
                 BOOLOR_AGG(bs.HAS_CAPPED_MOBILE) OVER (PARTITION BY bs.ALLOCATION_BILL_ID) AS BILL_HAS_CAPPED_MOBILE
          FROM bill_sub bs) b
    JOIN need n ON n.ALLOCATION_BILL_ID = b.ALLOCATION_BILL_ID
), raw_share AS (
    SELECT ALLOCATION_BILL_ID, LINE_TYPE_CODE, SUBSCRIPTION_ID,
           (W / SUM(W) OVER (PARTITION BY ALLOCATION_BILL_ID, LINE_TYPE_CODE))::NUMBER(38,12) AS SHARE,
           ROW_NUMBER() OVER (PARTITION BY ALLOCATION_BILL_ID, LINE_TYPE_CODE ORDER BY SUBSCRIPTION_ID) AS ALLOCATION_N,
           COUNT(*) OVER (PARTITION BY ALLOCATION_BILL_ID, LINE_TYPE_CODE) AS N
    FROM weight
    WHERE W > 0
), share AS (
    -- The last subscription takes the remainder, so the shares of a line add up to exactly 1.
    SELECT ALLOCATION_BILL_ID, LINE_TYPE_CODE, SUBSCRIPTION_ID, ALLOCATION_N,
           IFF(ALLOCATION_N = N, 1 - (SUM(SHARE) OVER (PARTITION BY ALLOCATION_BILL_ID, LINE_TYPE_CODE) - SHARE), SHARE) AS SHARE
    FROM raw_share
)
SELECT d.BILL_LINE_ID, COALESCE(s.ALLOCATION_N, 1), d.CUSTOMER_BILL_ID, d.BILLING_ACCOUNT_ID, cp.CUSTOMER_ID,
       COALESCE(d.SUBSCRIPTION_ID, s.SUBSCRIPTION_ID), poi.PRODUCT_OFFERING_SPECIFICATION_ID,
       d.BILL_MONTH, d.BILL_DATE, d.IS_CREDIT_NOTE, d.LINE_TYPE_CODE, d.LINE_TYPE, d.REVENUE_CODE, d.DESCRIPTION,
       -- a roaming line for an earlier month ends '(utilização de MM/YYYY)'
       REGEXP_SUBSTR(REGEXP_REPLACE(d.DESCRIPTION, ' [(]utilização de [0-9]{2}/[0-9]{4}[)]$', ''), '^Roaming (Zona [0-9]+) - (.+)$', 1, 1, 'e', 1),
       REGEXP_SUBSTR(REGEXP_REPLACE(d.DESCRIPTION, ' [(]utilização de [0-9]{2}/[0-9]{4}[)]$', ''), '^Roaming (Zona [0-9]+) - (.+)$', 1, 1, 'e', 2),
       CASE WHEN d.SUBSCRIPTION_ID IS NOT NULL THEN 'Direta' WHEN s.SUBSCRIPTION_ID IS NOT NULL THEN 'Repartida' ELSE 'Fatura' END,
       COALESCE(s.SHARE, 1),
       d.AMOUNT * COALESCE(s.SHARE, 1),
       d.LINE_TYPE_CODE = 'RS-IVA',
       d.USAGE_MONTH, COALESCE(d.USAGE_MONTH < d.BILL_MONTH, FALSE)
FROM direct d
LEFT JOIN share s ON d.SUBSCRIPTION_ID IS NULL AND s.ALLOCATION_BILL_ID = d.ALLOCATION_BILL_ID AND s.LINE_TYPE_CODE = d.LINE_TYPE_CODE
LEFT JOIN SID_CORE.CUSTOMER.CUSTOMER_POSSESES cp ON cp.CUSTOMER_BILLING_ACCOUNT_ID = d.BILLING_ACCOUNT_ID
LEFT JOIN SID_CORE.CUSTOMER.PRODUCT_OFFERING_INSTANCE poi ON poi.PRODUCT_OFFERING_INSTANCE_ID = COALESCE(d.SUBSCRIPTION_ID, s.SUBSCRIPTION_ID)
-- by month, then customer: the dashboards read whole months, the Customer 360 one customer
ORDER BY d.BILL_MONTH, cp.CUSTOMER_ID;

-- -----------------------------------------------------------------------------
-- FCT_TOPUP: prepaid top-ups. They are customer payments that settle no bill (no
-- CustomerPaymentItem on a bill: since data release V5 a top-up has one, on the card's prepaid
-- balance) and are not points redemptions (no LoyaltyBurn), with a top-up's
-- business ID (CAR-...): since data release V5 SID also holds shop and online sales paid
-- at checkout, which settle no bill either. The net amount removes the VAT of the
-- customer's region, from TaxDefinition.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_TOPUP (
    TOPUP_ID         NUMBER(38,0)  NOT NULL COMMENT 'SID CustomerPayment ID',
    CUSTOMER_ID      NUMBER(38,0),
    TOPUP_DATE       DATE          NOT NULL,
    TOPUP_MONTH      DATE          NOT NULL,
    CHANNEL          VARCHAR       COMMENT 'Payment channel: MB WAY, Multibanco or Payshop',
    AMOUNT_GROSS_EUR NUMBER(18,2)  NOT NULL COMMENT 'Amount topped up, VAT included',
    VAT_RATE         NUMBER(5,4)   COMMENT 'VAT rate of the customer''s region (Continente 23%, Madeira 22%, Açores 16%)',
    AMOUNT_NET_EUR   NUMBER(38,6)  NOT NULL COMMENT 'Amount topped up, excluding VAT',
    CONSTRAINT PK_FCT_TOPUP PRIMARY KEY (TOPUP_ID) RELY
) COMMENT = 'Prepaid top-ups (CustomerPayment without a bill), gross and net of regional VAT'
AS
WITH vat AS (
    SELECT DECODE(ID, 'IVA-MADEIRA', 'Madeira', 'IVA-AZORES', 'Açores', 'Continente') AS REGION,
           TRY_TO_NUMBER(REGEXP_SUBSTR(NAME, '([0-9]+)%', 1, 1, 'e', 1)) / 100 AS RATE
    FROM SID_CORE.COMMON.TAX_DEFINITION
    WHERE CATEGORY = 'IVA' AND VALID_FOR_END_DATE_TIME IS NULL
)
SELECT cp.CUSTOMER_PAYMENT_ID, cp.CUSTOMER_ID, cp.DATE::DATE, DATE_TRUNC(month, cp.DATE)::DATE, pm.NAME,
       cp.AMOUNT, v.RATE, cp.AMOUNT / (1 + COALESCE(v.RATE, 0))
FROM SID_ANALYTICS.ENGAGED_PARTY.CUSTOMER_PAYMENT cp
LEFT JOIN SID_CORE.ENGAGED_PARTY.PAYMENT_METHOD pm ON pm.PAYMENT_METHOD_ID = cp.PAYMENT_METHOD_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = cp.CUSTOMER_ID
LEFT JOIN vat v ON v.REGION = COALESCE(c.REGION, 'Continente')
WHERE cp.ID LIKE 'CAR-%'
  AND NOT EXISTS (SELECT 1 FROM SID_CORE.COMMON.CUSTOMER_PAYMENT_ITEM pi WHERE pi.CUSTOMER_PAYMENT_ID = cp.CUSTOMER_PAYMENT_ID AND pi.CUSTOMER_BILL_ID IS NOT NULL)
  AND NOT EXISTS (SELECT 1 FROM SID_CORE.ENGAGED_PARTY.LOYALTY_BURN b WHERE b.CUSTOMER_PAYMENT_ID = cp.CUSTOMER_PAYMENT_ID)
ORDER BY 3;
