-- =============================================================================
-- Semantic layer: competitive churn, who goes to DIGI and what matching it costs (SV_CUSTOMER_BASE)
-- Where the customers who leave go, and what keeping them from DIGI would cost.
--   Capture   the rivals that take SnowTelco's leavers, from the numbers they port out (FCT_PORT):
--             DIGI, which launched on 4 November 2024, takes residential leavers only, and more of
--             the prepaid and Floco customers than of SnowTelco's postpaid ones. FCT_DIGI_RULE_CHECK
--             grades the shares against the rule the data was built with (each leaver's line went to
--             DIGI with probability 0.09 + 0.27 times the customer's hidden price sensitivity), as
--             the collections ceiling does: the rule is the answer key, never an input.
--   Exposure  each profiled active customer's probability of leaving in the next two months
--             (FCT_CHURN_SCORE) times the share of leavers like them (segment and brand) that DIGI
--             took in the last twelve months; the revenue a year that puts at risk (their last
--             complete month's revenue, lost for half the year on average); and DIGI's comparable
--             offer with the price gap (FCT_COMPETITOR_PRICE).
--   Matching  FCT_DIGI_MATCH sets what matching DIGI's price would cost a year against the most it
--             could protect: the revenue at risk of the customers it is offered to. What leavers
--             DIGI takes depends on who they are, not on how far our price is above DIGI's, so the
--             data cannot say how many a match would keep: the table gives the share it would have
--             to keep to pay for itself.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_RIVAL_CAPTURE: the numbers ported out, by month, kind, segment, brand and the rival that
-- took them.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_RIVAL_CAPTURE (
    MONTH_START    DATE        NOT NULL COMMENT 'Month of the port',
    TELEPHONY_TYPE VARCHAR     NOT NULL COMMENT 'Móvel or Fixo',
    SEGMENT_CODE   VARCHAR     NOT NULL COMMENT 'Segment of the customer who left (RES_BUNDLE, RES_MOBILE, RES_PREPAID, SOHO, SME, CORP, PUB)',
    BRAND          VARCHAR     NOT NULL COMMENT 'SnowTelco or Floco',
    RIVAL          VARCHAR     NOT NULL COMMENT 'Operator that took the number: MEO, NOS, Vodafone, DIGI, Lycamobile or NOWO',
    PORTS          NUMBER(9,0) NOT NULL COMMENT 'Numbers ported out to it',
    CUSTOMERS      NUMBER(9,0) NOT NULL COMMENT 'Customers they belonged to',
    CONSTRAINT PK_FCT_RIVAL_CAPTURE PRIMARY KEY (MONTH_START, TELEPHONY_TYPE, SEGMENT_CODE, BRAND, RIVAL) RELY
) COMMENT = 'Competitive churn: the numbers our leavers ported out, by month, segment, brand and the rival that took them'
AS
SELECT p.MONTH_START, p.TELEPHONY_TYPE, c.SEGMENT_CODE, c.BRAND, p.OTHER_OPERATOR, COUNT(*), COUNT(DISTINCT p.CUSTOMER_ID)
FROM SID_ANALYTICS.SEMANTIC.FCT_PORT p
JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = p.CUSTOMER_ID
WHERE p.DIRECTION = 'Saída'
GROUP BY 1, 2, 3, 4, 5;

-- -----------------------------------------------------------------------------
-- FCT_DIGI_RULE_CHECK: DIGI's measured share of the mobile numbers ported out since its launch,
-- by segment and brand, against the rule the data was built with.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_DIGI_RULE_CHECK (
    SEGMENT_CODE   VARCHAR      NOT NULL COMMENT 'Segment',
    BRAND          VARCHAR      NOT NULL COMMENT 'Brand',
    PORTS          NUMBER(9,0)  NOT NULL COMMENT 'Mobile numbers ported out since DIGI launched (4 November 2024)',
    DIGI_PORTS     NUMBER(9,0)  NOT NULL COMMENT 'Of them, to DIGI',
    MEASURED_SHARE NUMBER(6,4)  NOT NULL COMMENT 'DIGI''s share',
    RULE_SHARE     NUMBER(6,4)  NOT NULL COMMENT 'The share the rule gives the same lines: 0.09 + 0.27 times their customers'' hidden price sensitivity for residential customers, 0 for businesses',
    DIFFERENCE     NUMBER(6,4)  NOT NULL COMMENT 'Measured minus rule',
    CONSTRAINT PK_FCT_DIGI_RULE_CHECK PRIMARY KEY (SEGMENT_CODE, BRAND) RELY
) COMMENT = 'Competitive churn: DIGI''s share of our mobile leavers by segment and brand, against the rule the data was built with (the answer key)'
AS
SELECT c.SEGMENT_CODE, c.BRAND, COUNT(*), COUNT_IF(p.OTHER_OPERATOR = 'DIGI'),
       ROUND(COUNT_IF(p.OTHER_OPERATOR = 'DIGI') / COUNT(*), 4),
       ROUND(AVG(IFF(c.IS_BUSINESS, 0, 0.09 + 0.27 * w.PRICE_SENSITIVITY)), 4),
       ROUND(COUNT_IF(p.OTHER_OPERATOR = 'DIGI') / COUNT(*) - AVG(IFF(c.IS_BUSINESS, 0, 0.09 + 0.27 * w.PRICE_SENSITIVITY)), 4)
FROM SID_ANALYTICS.SEMANTIC.FCT_PORT p
JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = p.CUSTOMER_ID
-- the generator's customer behind each SID customer (CUSTOMER_ID = 105 * 10^13 + CUST_N)
JOIN SID_RAW.SYNTH.W_CUSTOMER w ON w.CUST_N = p.CUSTOMER_ID - 1050000000000000
WHERE p.DIRECTION = 'Saída' AND p.TELEPHONY_TYPE = 'Móvel' AND p.PORT_DATE >= '2024-11-04'
GROUP BY 1, 2;

-- -----------------------------------------------------------------------------
-- FCT_RIVAL_EXPOSURE: each profiled active customer at the end of the data, with the chance that
-- they leave to DIGI, the revenue it puts at risk and DIGI's comparable offer.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_RIVAL_EXPOSURE (
    MONTH_START          DATE         NOT NULL COMMENT 'Month of the decision: the last month of the data',
    CUSTOMER_ID          NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER): active and allowing profiling, as FCT_CHURN_SCORE',
    SEGMENT_CODE         VARCHAR      NOT NULL COMMENT 'Segment',
    BRAND                VARCHAR      NOT NULL COMMENT 'Brand',
    CHURN_PROBABILITY    NUMBER(6,4)  NOT NULL COMMENT 'Probability of leaving in the next two months (FCT_CHURN_SCORE)',
    CHURN_DECILE         NUMBER(2,0)  NOT NULL COMMENT 'Its decile, 1 to 10',
    DIGI_CAPTURE         NUMBER(6,4)  NOT NULL COMMENT 'Share of the mobile numbers of leavers of the same segment and brand that DIGI took in the last twelve months',
    MEO_CAPTURE          NUMBER(6,4)  NOT NULL COMMENT 'MEO''s share',
    NOS_CAPTURE          NUMBER(6,4)  NOT NULL COMMENT 'NOS''s share',
    VODAFONE_CAPTURE     NUMBER(6,4)  NOT NULL COMMENT 'Vodafone''s share',
    DIGI_PROBABILITY_2M  NUMBER(6,4)  NOT NULL COMMENT 'Probability of leaving to DIGI in the next two months: churn probability times DIGI''s capture',
    DIGI_PROBABILITY_YEAR NUMBER(6,4) NOT NULL COMMENT 'In the next twelve months, at the same two-monthly rate',
    MONTHLY_REVENUE_EUR  NUMBER(12,2) NOT NULL COMMENT 'Revenue of the last complete month, billed and top-ups, VAT excluded',
    REVENUE_AT_RISK_EUR_YEAR NUMBER(12,2) NOT NULL COMMENT 'Revenue a year expected to be lost to DIGI: the yearly probability times six months of revenue (a leaver goes half way through the year, on average)',
    EXPOSURE_DECILE      NUMBER(2,0)  NOT NULL COMMENT 'Decile of the probability of leaving to DIGI: 10 the most exposed',
    MAIN_OFFERING        VARCHAR      COMMENT 'The customer''s dearest active subscription',
    MAIN_PRICE_EUR       NUMBER(8,2)  COMMENT 'Its list price a month, VAT included',
    DIGI_OFFER           VARCHAR      COMMENT 'DIGI''s cheapest offer comparable with it today (FCT_COMPETITOR_PRICE), if any',
    DIGI_PRICE_EUR       NUMBER(8,2)  COMMENT 'Its price a month, VAT included',
    MATCH_DISCOUNT_EUR_MONTH NUMBER(8,2) COMMENT 'What matching DIGI''s price would take off a month, VAT excluded',
    HAS_SMS_CONSENT      BOOLEAN      NOT NULL COMMENT 'Consents to SMS marketing (FCT_CONSENT_MONTH, the latest month)',
    HAS_EMAIL_CONSENT    BOOLEAN      NOT NULL COMMENT 'Consents to e-mail marketing',
    ACTION               VARCHAR      NOT NULL COMMENT 'Oferta de retenção (the most exposed tenth, with a comparable DIGI offer), Contacto de retenção (the most exposed tenth, none comparable) or Nenhuma',
    CONSTRAINT PK_FCT_RIVAL_EXPOSURE PRIMARY KEY (MONTH_START, CUSTOMER_ID) RELY
) COMMENT = 'Competitive churn: each profiled active customer''s chance of leaving to DIGI, the revenue it puts at risk and DIGI''s comparable offer'
AS
WITH last_full AS (
    SELECT MAX(MONTH_START) AS M FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH WHERE IS_COMPLETE
), capture AS (
    -- the rivals' shares of the mobile numbers ported out in the last twelve months, by segment and brand
    SELECT c.SEGMENT_CODE, c.BRAND,
           COUNT_IF(p.OTHER_OPERATOR = 'DIGI') / COUNT(*) AS DIGI, COUNT_IF(p.OTHER_OPERATOR = 'MEO') / COUNT(*) AS MEO,
           COUNT_IF(p.OTHER_OPERATOR = 'NOS') / COUNT(*) AS NOS, COUNT_IF(p.OTHER_OPERATOR = 'Vodafone') / COUNT(*) AS VODAFONE
    FROM SID_ANALYTICS.SEMANTIC.FCT_PORT p
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = p.CUSTOMER_ID
    WHERE p.DIRECTION = 'Saída' AND p.TELEPHONY_TYPE = 'Móvel'
      AND p.MONTH_START > DATEADD(month, -12, (SELECT M FROM last_full)) AND p.MONTH_START <= (SELECT M FROM last_full)
    GROUP BY 1, 2
), revenue AS (
    SELECT CUSTOMER_ID, COALESCE(BILLED_NET_EUR, 0) + COALESCE(TOPUP_NET_EUR, 0) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_REVENUE_MONTH WHERE MONTH_START = (SELECT M FROM last_full)
), main AS (
    -- the dearest subscription active at the end of the data
    SELECT s.CUSTOMER_ID, o.OFFERING_ID, o.OFFERING, ROUND(o.MONTHLY_PRICE_NET_EUR * 1.23, 2) AS PRICE
    FROM SID_ANALYTICS.SEMANTIC.FCT_SUBSCRIPTION_MONTH s
    JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING o ON o.OFFERING_ID = s.OFFERING_ID
    WHERE s.MONTH_START = (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.FCT_SUBSCRIPTION_MONTH) AND s.IS_ACTIVE_AT_END
    QUALIFY ROW_NUMBER() OVER (PARTITION BY s.CUSTOMER_ID ORDER BY o.MONTHLY_PRICE_NET_EUR DESC NULLS LAST, s.SUBSCRIPTION_ID) = 1
), digi AS (
    -- DIGI's cheapest current offer comparable with each SnowTelco offering
    SELECT COMPARABLE_OFFERING_ID AS OFFERING_ID, MIN_BY(OFFER, PRICE_EUR) AS OFFER, MIN(PRICE_EUR) AS PRICE
    FROM SID_ANALYTICS.SEMANTIC.FCT_COMPETITOR_PRICE
    WHERE COMPETITOR = 'DIGI' AND VALID_TO IS NULL AND COMPARABLE_OFFERING_ID IS NOT NULL
    GROUP BY 1
), consent AS (
    SELECT CUSTOMER_ID, HAS_SMS_CONSENT, HAS_EMAIL_CONSENT FROM SID_ANALYTICS.SEMANTIC.FCT_CONSENT_MONTH
    WHERE MONTH_START = (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.FCT_CONSENT_MONTH)
), x AS (
    SELECT s.MONTH_START, s.CUSTOMER_ID, c.SEGMENT_CODE, c.BRAND, s.CHURN_PROBABILITY, s.CHURN_DECILE,
           COALESCE(k.DIGI, 0) AS DIGI, COALESCE(k.MEO, 0) AS MEO, COALESCE(k.NOS, 0) AS NOS, COALESCE(k.VODAFONE, 0) AS VODAFONE,
           s.CHURN_PROBABILITY * COALESCE(k.DIGI, 0) AS P2,
           (1 - POWER(1 - s.CHURN_PROBABILITY, 6)) * COALESCE(k.DIGI, 0) AS PY,
           COALESCE(r.EUR, 0) AS EUR, m.OFFERING, m.PRICE, d.OFFER AS DIGI_OFFER, d.PRICE AS DIGI_PRICE,
           IFF(d.PRICE IS NULL, NULL, GREATEST(0, (m.PRICE - d.PRICE) / 1.23)) AS DISCOUNT,
           COALESCE(cn.HAS_SMS_CONSENT, FALSE) AS SMS, COALESCE(cn.HAS_EMAIL_CONSENT, FALSE) AS EMAIL
    FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_SCORE s
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = s.CUSTOMER_ID
    LEFT JOIN capture k ON k.SEGMENT_CODE = c.SEGMENT_CODE AND k.BRAND = c.BRAND
    LEFT JOIN revenue r ON r.CUSTOMER_ID = s.CUSTOMER_ID
    LEFT JOIN main m ON m.CUSTOMER_ID = s.CUSTOMER_ID
    LEFT JOIN digi d ON d.OFFERING_ID = m.OFFERING_ID
    LEFT JOIN consent cn ON cn.CUSTOMER_ID = s.CUSTOMER_ID
)
SELECT MONTH_START, CUSTOMER_ID, SEGMENT_CODE, BRAND, CHURN_PROBABILITY, CHURN_DECILE,
       ROUND(DIGI, 4), ROUND(MEO, 4), ROUND(NOS, 4), ROUND(VODAFONE, 4), ROUND(P2, 4), ROUND(PY, 4),
       ROUND(EUR, 2), ROUND(PY * EUR * 6, 2),
       NTILE(10) OVER (ORDER BY P2, CUSTOMER_ID),
       OFFERING, PRICE, DIGI_OFFER, DIGI_PRICE, ROUND(DISCOUNT, 2), SMS, EMAIL,
       CASE WHEN NTILE(10) OVER (ORDER BY P2, CUSTOMER_ID) < 10 OR P2 = 0 THEN 'Nenhuma'
            WHEN DIGI_PRICE IS NOT NULL THEN 'Oferta de retenção' ELSE 'Contacto de retenção' END
FROM x;

-- -----------------------------------------------------------------------------
-- FCT_DIGI_MATCH: what matching DIGI's price a year would cost, for whom, against the most it could
-- protect, and the share of the would-be leavers it would have to keep to pay for itself.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_DIGI_MATCH (
    SCENARIO              VARCHAR      NOT NULL COMMENT 'Todos (every customer on an offer DIGI has a comparable one for), Os 10% mais expostos or Os 1% mais expostos of them',
    SCENARIO_ORDER        NUMBER(2,0)  NOT NULL COMMENT 'Order to show them in',
    CUSTOMERS             NUMBER(9,0)  NOT NULL COMMENT 'Customers the match is offered to',
    MATCH_COST_EUR_YEAR   NUMBER(14,2) NOT NULL COMMENT 'What it takes off their bills in a year, VAT excluded',
    REVENUE_AT_RISK_EUR_YEAR NUMBER(14,2) NOT NULL COMMENT 'The most it could protect: their revenue a year expected to be lost to DIGI',
    EXPECTED_DIGI_LEAVERS NUMBER(9,1)  NOT NULL COMMENT 'Of them, expected to leave to DIGI within a year',
    BREAK_EVEN_SHARE      NUMBER(8,2)  COMMENT 'Share of those leavers the match would have to keep to pay for itself; above 1, it cannot',
    CONSTRAINT PK_FCT_DIGI_MATCH PRIMARY KEY (SCENARIO) RELY
) COMMENT = 'Competitive churn: the cost of matching DIGI''s price against the most it could protect'
AS
WITH m AS (
    -- the customers we could match, ranked by their chance of leaving to DIGI
    SELECT e.*, PERCENT_RANK() OVER (ORDER BY e.DIGI_PROBABILITY_2M DESC, e.REVENUE_AT_RISK_EUR_YEAR DESC, e.CUSTOMER_ID) AS RANK_SHARE
    FROM SID_ANALYTICS.SEMANTIC.FCT_RIVAL_EXPOSURE e WHERE e.DIGI_PRICE_EUR IS NOT NULL
), s AS (
    SELECT * FROM VALUES ('Todos', 1, 1.0), ('Os 10% mais expostos', 2, 0.1), ('Os 1% mais expostos', 3, 0.01) AS v (SCENARIO, SCENARIO_ORDER, TOP_SHARE)
)
SELECT s.SCENARIO, s.SCENARIO_ORDER, COUNT(m.CUSTOMER_ID), COALESCE(ROUND(SUM(m.MATCH_DISCOUNT_EUR_MONTH) * 12, 2), 0),
       COALESCE(ROUND(SUM(m.REVENUE_AT_RISK_EUR_YEAR), 2), 0), COALESCE(ROUND(SUM(m.DIGI_PROBABILITY_YEAR), 1), 0),
       ROUND(SUM(m.MATCH_DISCOUNT_EUR_MONTH) * 12 / NULLIF(SUM(m.REVENUE_AT_RISK_EUR_YEAR), 0), 2)
FROM s LEFT JOIN m ON m.RANK_SHARE < s.TOP_SHARE OR s.TOP_SHARE = 1.0
GROUP BY 1, 2;
