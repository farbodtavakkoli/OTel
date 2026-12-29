-- =============================================================================
-- Semantic layer: customer base facts (SV_CUSTOMER_BASE)
-- Monthly snapshots of customers, subscriptions and accesses, built from the
-- validFor periods of the SID classes, and the number portability requests.
--
-- A validFor end is exclusive: the entity is active up to the day before. So, on a
-- month's snapshot date, an entity is active when it started on or before that day and
-- ends after it, which gives the identity
--     active at end = active at start + additions - removals
-- for every month. Each snapshot holds one row per entity and month in which the
-- entity was active on at least one day.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_CUSTOMER_MONTH: customers (Customer PartyRole validFor), month by month.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH (
    MONTH_START        DATE         NOT NULL,
    CUSTOMER_ID        NUMBER(38,0) NOT NULL,
    IS_ACTIVE_AT_START BOOLEAN      NOT NULL COMMENT 'A customer on the last day of the previous month',
    IS_ACTIVE_AT_END   BOOLEAN      NOT NULL COMMENT 'A customer on the snapshot date (DIM_MONTH.SNAPSHOT_DATE)',
    IS_ACQUIRED        BOOLEAN      NOT NULL COMMENT 'Became a customer during the month',
    IS_CHURNED         BOOLEAN      NOT NULL COMMENT 'Stopped being a customer during the month',
    TENURE_MONTHS      NUMBER(5,0)  COMMENT 'Whole months as a customer on the snapshot date',
    TENURE_BAND        VARCHAR      COMMENT '< 1 ano, 1-2 anos, 2-5 anos, 5-10 anos or 10+ anos',
    CONSTRAINT PK_FCT_CUSTOMER_MONTH PRIMARY KEY (CUSTOMER_ID, MONTH_START) RELY
) COMMENT = 'Customers by month: base at start and end, acquisitions and churn (from Customer.validFor)'
AS
SELECT m.MONTH_START, c.CUSTOMER_ID,
       c.CUSTOMER_SINCE < m.MONTH_START AND COALESCE(c.CUSTOMER_UNTIL >= m.MONTH_START, TRUE),
       COALESCE(c.CUSTOMER_UNTIL > m.SNAPSHOT_DATE, TRUE),
       c.CUSTOMER_SINCE >= m.MONTH_START,
       COALESCE(c.CUSTOMER_UNTIL <= m.SNAPSHOT_DATE, FALSE),
       FLOOR(MONTHS_BETWEEN(m.SNAPSHOT_DATE, c.CUSTOMER_SINCE)),
       CASE WHEN MONTHS_BETWEEN(m.SNAPSHOT_DATE, c.CUSTOMER_SINCE) < 12 THEN '< 1 ano' WHEN MONTHS_BETWEEN(m.SNAPSHOT_DATE, c.CUSTOMER_SINCE) < 24 THEN '1-2 anos'
            WHEN MONTHS_BETWEEN(m.SNAPSHOT_DATE, c.CUSTOMER_SINCE) < 60 THEN '2-5 anos' WHEN MONTHS_BETWEEN(m.SNAPSHOT_DATE, c.CUSTOMER_SINCE) < 120 THEN '5-10 anos'
            ELSE '10+ anos' END
FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH m
JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_SINCE <= m.SNAPSHOT_DATE AND COALESCE(c.CUSTOMER_UNTIL >= m.MONTH_START, TRUE)
ORDER BY m.MONTH_START;

-- -----------------------------------------------------------------------------
-- FCT_SUBSCRIPTION_MONTH: subscriptions (ProductOfferingInstance validFor), month by
-- month. A plan change or a move to Floco ends one subscription and starts another,
-- so those removals are flagged as migrations rather than churn.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SUBSCRIPTION_MONTH (
    MONTH_START        DATE         NOT NULL,
    SUBSCRIPTION_ID    NUMBER(38,0) NOT NULL COMMENT 'SID ProductOfferingInstance ID',
    CUSTOMER_ID        NUMBER(38,0),
    OFFERING_ID        NUMBER(38,0) COMMENT 'ProductOfferingSpecification the subscription instantiates',
    IS_BUNDLE          BOOLEAN      NOT NULL COMMENT 'Multiple-play bundle (2P to 5P)',
    IS_ACTIVE_AT_START BOOLEAN      NOT NULL,
    IS_ACTIVE_AT_END   BOOLEAN      NOT NULL,
    IS_GROSS_ADD       BOOLEAN      NOT NULL COMMENT 'Started during the month',
    IS_DISCONNECT      BOOLEAN      NOT NULL COMMENT 'Ended during the month',
    IS_MIGRATION       BOOLEAN      NOT NULL COMMENT 'Ended during the month by a plan change or a move to Floco',
    DISCONNECT_REASON  VARCHAR      COMMENT 'Why the subscription ended, for the month it ended',
    CONSTRAINT PK_FCT_SUBSCRIPTION_MONTH PRIMARY KEY (SUBSCRIPTION_ID, MONTH_START) RELY
) COMMENT = 'Subscriptions by month: base at start and end, gross adds and disconnects (from ProductOfferingInstance.validFor)'
AS
WITH s AS (
    SELECT poi.PRODUCT_OFFERING_INSTANCE_ID, poi.CUSTOMER_ID, poi.PRODUCT_OFFERING_SPECIFICATION_ID,
           poi.VALID_FOR_START_DATE_TIME::DATE AS START_DATE, poi.VALID_FOR_END_DATE_TIME::DATE AS END_DATE,
           REGEXP_SUBSTR(poi.DESCRIPTION, '^Terminada em [0-9-]+: (.+)$', 1, 1, 'e', 1) AS END_REASON
    FROM SID_ANALYTICS.CUSTOMER.PRODUCT_OFFERING_INSTANCE poi
)
SELECT m.MONTH_START, s.PRODUCT_OFFERING_INSTANCE_ID, s.CUSTOMER_ID, s.PRODUCT_OFFERING_SPECIFICATION_ID, COALESCE(o.IS_BUNDLE, FALSE),
       s.START_DATE < m.MONTH_START AND COALESCE(s.END_DATE >= m.MONTH_START, TRUE),
       COALESCE(s.END_DATE > m.SNAPSHOT_DATE, TRUE),
       s.START_DATE >= m.MONTH_START,
       COALESCE(s.END_DATE <= m.SNAPSHOT_DATE, FALSE),
       COALESCE(s.END_DATE <= m.SNAPSHOT_DATE AND s.END_REASON IN ('Alteração de tarifário', 'Migração para Floco'), FALSE),
       IFF(s.END_DATE <= m.SNAPSHOT_DATE, s.END_REASON, NULL)
FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH m
JOIN s ON s.START_DATE <= m.SNAPSHOT_DATE AND COALESCE(s.END_DATE >= m.MONTH_START, TRUE)
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING o ON o.OFFERING_ID = s.PRODUCT_OFFERING_SPECIFICATION_ID
-- by month, then customer: the dashboards read whole months, the Customer 360 one customer
ORDER BY m.MONTH_START, s.CUSTOMER_ID;

-- -----------------------------------------------------------------------------
-- FCT_ACCESS_MONTH: accesses, the line products of a subscription (AtomicProduct
-- validFor), month by month: mobile SIMs, fixed broadband, TV and fixed voice lines.
-- The access type and the customer's market are carried for the access metrics.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_ACCESS_MONTH (
    MONTH_START        DATE         NOT NULL,
    ACCESS_ID          NUMBER(38,0) NOT NULL COMMENT 'SID AtomicProduct ID of the line',
    CUSTOMER_ID        NUMBER(38,0),
    SUBSCRIPTION_ID    NUMBER(38,0) COMMENT 'ProductOfferingInstance that contains the line',
    OFFERING_ID        NUMBER(38,0),
    COMPONENT_ID       NUMBER(38,0) NOT NULL COMMENT 'AtomicProductSpecification of the line',
    ACCESS_TYPE_CODE   VARCHAR      NOT NULL COMMENT 'MOBILE, BROADBAND, FIXED_VOICE, TV, TV_PACK or OTT',
    IS_M2M             BOOLEAN      NOT NULL,
    IS_PREPAID         BOOLEAN      NOT NULL,
    IS_BUSINESS        BOOLEAN      NOT NULL COMMENT 'The line belongs to a business (Empresarial) customer',
    IS_ADDITIONAL_CARD BOOLEAN      NOT NULL COMMENT 'Extra SIM card added to a family bundle',
    IS_ACTIVE_AT_START BOOLEAN      NOT NULL,
    IS_ACTIVE_AT_END   BOOLEAN      NOT NULL,
    IS_GROSS_ADD       BOOLEAN      NOT NULL,
    IS_DISCONNECT      BOOLEAN      NOT NULL,
    CONSTRAINT PK_FCT_ACCESS_MONTH PRIMARY KEY (ACCESS_ID, MONTH_START) RELY
) COMMENT = 'Accesses (mobile SIMs, fixed broadband, TV, fixed voice) by month, from AtomicProduct.validFor'
AS
WITH a AS (
    SELECT p.ATOMIC_PRODUCT_ID, p.CUSTOMER_ID, poc.PRODUCT_OFFERING_INSTANCE_ID, poi.PRODUCT_OFFERING_SPECIFICATION_ID,
           p.ATOMIC_PRODUCT_SPECIFICATION_ID, k.ACCESS_TYPE_CODE, k.IS_M2M, k.IS_PREPAID, COALESCE(c.IS_BUSINESS, FALSE) AS IS_BUSINESS,
           COALESCE(p.DESCRIPTION LIKE '%cartão adicional%', FALSE) AS IS_ADDITIONAL_CARD,
           p.VALID_FOR_START_DATE_TIME::DATE AS START_DATE, p.VALID_FOR_END_DATE_TIME::DATE AS END_DATE
    FROM SID_ANALYTICS.PRODUCT.ATOMIC_PRODUCT p
    JOIN SID_ANALYTICS.SEMANTIC.DIM_COMPONENT k ON k.COMPONENT_ID = p.ATOMIC_PRODUCT_SPECIFICATION_ID
    LEFT JOIN SID_CORE.CUSTOMER.PRODUCT_OFFERING_INSTANCE_CONTAINS poc ON poc.PRODUCT_ID = p.ATOMIC_PRODUCT_ID
    LEFT JOIN SID_CORE.CUSTOMER.PRODUCT_OFFERING_INSTANCE poi ON poi.PRODUCT_OFFERING_INSTANCE_ID = poc.PRODUCT_OFFERING_INSTANCE_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = p.CUSTOMER_ID
    QUALIFY ROW_NUMBER() OVER (PARTITION BY p.ATOMIC_PRODUCT_ID ORDER BY poc.PRODUCT_OFFERING_INSTANCE_ID) = 1
)
SELECT m.MONTH_START, a.ATOMIC_PRODUCT_ID, a.CUSTOMER_ID, a.PRODUCT_OFFERING_INSTANCE_ID, a.PRODUCT_OFFERING_SPECIFICATION_ID,
       a.ATOMIC_PRODUCT_SPECIFICATION_ID, a.ACCESS_TYPE_CODE, a.IS_M2M, a.IS_PREPAID, a.IS_BUSINESS, a.IS_ADDITIONAL_CARD,
       a.START_DATE < m.MONTH_START AND COALESCE(a.END_DATE >= m.MONTH_START, TRUE),
       COALESCE(a.END_DATE > m.SNAPSHOT_DATE, TRUE),
       a.START_DATE >= m.MONTH_START,
       COALESCE(a.END_DATE <= m.SNAPSHOT_DATE, FALSE)
FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH m
JOIN a ON a.START_DATE <= m.SNAPSHOT_DATE AND COALESCE(a.END_DATE >= m.MONTH_START, TRUE)
-- by month, then customer: the dashboards read whole months, the Customer 360 one customer
ORDER BY m.MONTH_START, a.CUSTOMER_ID;

-- -----------------------------------------------------------------------------
-- FCT_PORT: one row per number portability request carried out (NumberPortInRequest or
-- NumberPortOutRequest), mobile or fixed (telephonyType). The port date is the day the number
-- moved, the request's end: since data release V5 programDate is the day agreed, which a late
-- port passed. Refused and withdrawn requests have no programDate, and a ported number returned
-- to its range holder after the quarantine (NumberRetirementRequest) is no port. The other
-- operator is the request's source. The line is the product realized by the ported number that
-- started (port-in) or ended (port-out) closest to the port date.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_PORT (
    PORT_REQUEST_ID NUMBER(38,0) NOT NULL COMMENT 'SID NumberPortabilityRequest ID',
    DIRECTION       VARCHAR      NOT NULL COMMENT 'Entrada (port-in, number won) or Saída (port-out, number lost)',
    TELEPHONY_TYPE  VARCHAR      NOT NULL COMMENT 'Móvel (mobile number) or Fixo (geographic fixed number)',
    PORT_DATE       DATE         NOT NULL COMMENT 'Day the number moved (the request''s end; programDate is the day agreed)',
    MONTH_START     DATE         NOT NULL COMMENT 'Month of the port date',
    REQUEST_DATE    DATE         COMMENT 'Day the request was made (BusinessInteraction start)',
    OTHER_OPERATOR  VARCHAR      COMMENT 'Donor operator of a port-in, recipient operator of a port-out',
    NUMBER_ID       NUMBER(38,0) COMMENT 'SID ResourceNumber ported',
    ACCESS_ID       NUMBER(38,0) COMMENT 'Line product that received or gave up the number',
    CUSTOMER_ID     NUMBER(38,0),
    CONSTRAINT PK_FCT_PORT PRIMARY KEY (PORT_REQUEST_ID) RELY
) COMMENT = 'Mobile and fixed number portability requests (port-ins and port-outs) with the other operator and the customer'
AS
WITH r AS (
    SELECT npr.NUMBER_PORTABILITY_REQUEST_ID, IFF(pin.NUMBER_PORT_IN_REQUEST_ID IS NOT NULL, 'Entrada', 'Saída') AS DIRECTION,
           npr.TELEPHONY_TYPE, bi.END_DATE::DATE AS PORT_DATE, bi.START_DATE::DATE AS REQUEST_DATE, npr.SOURCE, npr.RESOURCE_NUMBER_ID
    FROM SID_CORE.RESOURCE.NUMBER_PORTABILITY_REQUEST npr
    LEFT JOIN SID_CORE.RESOURCE.NUMBER_PORT_IN_REQUEST pin ON pin.NUMBER_PORT_IN_REQUEST_ID = npr.NUMBER_PORTABILITY_REQUEST_ID
    LEFT JOIN SID_CORE.RESOURCE.NUMBER_PORT_OUT_REQUEST pout ON pout.NUMBER_PORT_OUT_REQUEST_ID = npr.NUMBER_PORTABILITY_REQUEST_ID
    JOIN SID_CORE.COMMON.BUSINESS_INTERACTION bi ON bi.BUSINESS_INTERACTION_ID = npr.NUMBER_PORTABILITY_REQUEST_ID
    WHERE npr.PROGRAM_DATE IS NOT NULL AND (pin.NUMBER_PORT_IN_REQUEST_ID IS NOT NULL OR pout.NUMBER_PORT_OUT_REQUEST_ID IS NOT NULL)
), line AS (
    SELECT r.NUMBER_PORTABILITY_REQUEST_ID, p.PRODUCT_ID, p.CUSTOMER_ID
    FROM r
    JOIN SID_CORE.PRODUCT.PRODUCT_REALIZED_AS_RESOURCE prr ON prr.RESOURCE_ID = r.RESOURCE_NUMBER_ID
    JOIN SID_CORE.PRODUCT.PRODUCT p ON p.PRODUCT_ID = prr.PRODUCT_ID
    QUALIFY ROW_NUMBER() OVER (PARTITION BY r.NUMBER_PORTABILITY_REQUEST_ID
                               ORDER BY ABS(DATEDIFF(day, IFF(r.DIRECTION = 'Entrada', p.VALID_FOR_START_DATE_TIME,
                                                              COALESCE(p.VALID_FOR_END_DATE_TIME, '9999-12-31'::TIMESTAMP_NTZ)), r.PORT_DATE)),
                                        p.PRODUCT_ID) = 1
)
SELECT r.NUMBER_PORTABILITY_REQUEST_ID, r.DIRECTION, r.TELEPHONY_TYPE, r.PORT_DATE, DATE_TRUNC(month, r.PORT_DATE)::DATE, r.REQUEST_DATE, r.SOURCE,
       r.RESOURCE_NUMBER_ID, l.PRODUCT_ID, l.CUSTOMER_ID
FROM r LEFT JOIN line l ON l.NUMBER_PORTABILITY_REQUEST_ID = r.NUMBER_PORTABILITY_REQUEST_ID
ORDER BY r.PORT_DATE;
