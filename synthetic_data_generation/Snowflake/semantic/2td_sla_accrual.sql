-- =============================================================================
-- Semantic layer: SLA credits owed (SV_SERVICE_QUALITY)
-- A business customer's service level agreement credits a share of the monthly fee when a month
-- misses its availability target or a restore takes too long: 5% for each started 0.1 point below the
-- target, 10% more for a late restore, at most 30%. The credit goes on the bill of the month after,
-- issued in the month after that, so at every month end about two months of credits are owed and not
-- yet credited: a refund liability the accounts should carry.
--   FCT_SLA_ACCRUAL        one row per SLA month with a credit: the share, the monthly fee, what is
--                          owed, when it was or will be credited, and whether it is still owed.
--   FCT_SLA_ACCRUAL_MONTH  at each month end: the credits owed and not yet credited, and those
--                          credited that month.
-- What is owed is the credit as booked, or else the share of the SLA's offering's monthly fee on the
-- customer's latest bill (this reproduces the booked credits within a cent). A credit is never booked
-- when the customer's main subscription ended before the next bill.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_SLA_ACCRUAL: one row per SLA month with a credit.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SLA_ACCRUAL (
    SLA_ID              NUMBER(38,0) NOT NULL COMMENT 'Service level agreement (DIM_SLA)',
    SLA_NUMBER          VARCHAR      NOT NULL COMMENT 'SLA number',
    CUSTOMER_ID         NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    TIER                VARCHAR      COMMENT 'Ouro or Prata',
    OFFERING            VARCHAR      COMMENT 'Offering the SLA covers',
    MONTH_START         DATE         NOT NULL COMMENT 'Month the service level was missed',
    IS_COMPLETE_MONTH   BOOLEAN      NOT NULL COMMENT 'FALSE for the month the data ends in: its credit may still change',
    CREDIT_PCT          NUMBER(5,1)  NOT NULL COMMENT 'Share of the monthly fee credited, %',
    IS_AVAILABILITY_BREACH BOOLEAN   NOT NULL COMMENT 'Availability below the target',
    IS_RESTORE_BREACH   BOOLEAN      NOT NULL COMMENT 'A restore slower than the target',
    MONTHLY_FEE_EUR     NUMBER(10,2) COMMENT 'Monthly fee of the SLA''s offering on the customer''s latest bill up to that month, EUR before VAT',
    OWED_EUR            NUMBER(10,2) COMMENT 'The credit owed: as booked, or else the share of the fee',
    CREDIT_BILL_MONTH   DATE         NOT NULL COMMENT 'The bill it goes on: the month after',
    CREDITED_ON         DATE         COMMENT 'Day the bill with the credit was issued; NULL while it is owed',
    STATUS              VARCHAR      NOT NULL COMMENT 'Creditado, Por creditar (owed, its bill not issued yet) or Sem fatura (the main subscription ended first)',
    CONSTRAINT PK_FCT_SLA_ACCRUAL PRIMARY KEY (SLA_ID, MONTH_START) RELY
) COMMENT = 'SLA credits owed: each month an SLA was missed, the credit owed, and whether it has been credited'
AS
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), m AS (
    SELECT s.SLA_ID, s.SLA_NUMBER, s.CUSTOMER_ID, s.TIER, s.OFFERING, m.MONTH_START, m.IS_COMPLETE_MONTH, m.CREDIT_PCT,
           COALESCE(m.IS_AVAILABILITY_BREACH, FALSE) AS IS_AVAILABILITY_BREACH, COALESCE(m.IS_RESTORE_BREACH, FALSE) AS IS_RESTORE_BREACH
    FROM SID_ANALYTICS.SEMANTIC.FCT_SLA_MONTH m
    JOIN SID_ANALYTICS.SEMANTIC.DIM_SLA s ON s.SLA_ID = m.SLA_ID
    WHERE m.CREDIT_PCT > 0
), fee AS (
    -- each subscription's fee once a bill: a fee billed twice (BR-01, 2sa_bills_right.sql) is still one fee
    SELECT CUSTOMER_ID, OFFERING, BILL_MONTH, SUM(FEE) AS FEE
    FROM (SELECT b.CUSTOMER_ID, o.OFFERING, b.BILL_MONTH, b.SUBSCRIPTION_ID, MAX(b.AMOUNT_EUR) AS FEE
          FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE b
          JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING o ON o.OFFERING_ID = b.OFFERING_ID
          WHERE b.LINE_TYPE_CODE = 'RS-MENS' AND NOT b.IS_VAT AND NOT b.IS_CREDIT_NOTE AND b.CUSTOMER_ID IN (SELECT CUSTOMER_ID FROM SID_ANALYTICS.SEMANTIC.DIM_SLA)
          GROUP BY 1, 2, 3, 4)
    GROUP BY 1, 2, 3
), f AS (
    SELECT m.SLA_ID, m.MONTH_START, MAX_BY(fee.FEE, fee.BILL_MONTH) AS FEE
    FROM m JOIN fee ON fee.CUSTOMER_ID = m.CUSTOMER_ID AND fee.OFFERING = m.OFFERING AND fee.BILL_MONTH <= m.MONTH_START
    GROUP BY 1, 2
), booked AS (
    SELECT CUSTOMER_ID, CREDITED_MONTH, SUM(AMOUNT_EUR) AS EUR, MIN(BILL_DATE) AS BILL_DATE
    FROM SID_ANALYTICS.SEMANTIC.FCT_SERVICE_CREDIT WHERE CREDIT_KIND = 'SLA' GROUP BY 1, 2
), billed AS (
    -- the last month with a bill run in the data
    SELECT MAX(BILL_MONTH) AS LAST_RUN FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE WHERE NOT IS_CREDIT_NOTE AND BILL_DATE IS NOT NULL
)
SELECT m.SLA_ID, m.SLA_NUMBER, m.CUSTOMER_ID, m.TIER, m.OFFERING, m.MONTH_START, m.IS_COMPLETE_MONTH, m.CREDIT_PCT, m.IS_AVAILABILITY_BREACH, m.IS_RESTORE_BREACH,
       f.FEE, COALESCE(b.EUR, ROUND(f.FEE * m.CREDIT_PCT / 100, 2)), DATEADD(month, 1, m.MONTH_START), b.BILL_DATE,
       CASE WHEN b.EUR IS NOT NULL THEN 'Creditado' WHEN DATEADD(month, 1, m.MONTH_START) > bl.LAST_RUN THEN 'Por creditar' ELSE 'Sem fatura' END
FROM m CROSS JOIN billed bl
LEFT JOIN f ON f.SLA_ID = m.SLA_ID AND f.MONTH_START = m.MONTH_START
LEFT JOIN booked b ON b.CUSTOMER_ID = m.CUSTOMER_ID AND b.CREDITED_MONTH = m.MONTH_START;

-- -----------------------------------------------------------------------------
-- FCT_SLA_ACCRUAL_MONTH: at each month end, the SLA credits owed and not yet credited.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SLA_ACCRUAL_MONTH (
    MONTH_START         DATE         NOT NULL COMMENT 'Month; the balance is at its end (the last day of the data for the month it ends in)',
    BALANCE_DATE        DATE         NOT NULL COMMENT 'The day the balance is at',
    MONTHS_OWED         NUMBER(9,0)  NOT NULL COMMENT 'SLA months with a credit owed and not yet credited',
    OWED_EUR            NUMBER(12,2) NOT NULL COMMENT 'Those credits, EUR before VAT: the refund liability',
    PROVISIONAL_EUR     NUMBER(12,2) NOT NULL COMMENT 'Of them, for a month not yet complete',
    MISSED              NUMBER(9,0)  NOT NULL COMMENT 'SLA months missed in the month',
    MISSED_EUR          NUMBER(12,2) NOT NULL COMMENT 'Credit those months earn',
    CREDITED            NUMBER(9,0)  NOT NULL COMMENT 'SLA credits on the bills issued in the month',
    CREDITED_EUR        NUMBER(12,2) NOT NULL COMMENT 'Their amount',
    CONSTRAINT PK_FCT_SLA_ACCRUAL_MONTH PRIMARY KEY (MONTH_START) RELY
) COMMENT = 'SLA credits owed: at each month end, the credits owed and not yet credited, with the month''s new and credited ones'
AS
WITH cal AS (
    SELECT MONTH_START, LEAST(LAST_DAY(MONTH_START), (SELECT MAX(SNAPSHOT_DATE) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)) AS AT_DAY
    FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
)
SELECT c.MONTH_START, c.AT_DAY,
       COUNT_IF(a.MONTH_START <= c.MONTH_START AND a.STATUS <> 'Sem fatura' AND (a.CREDITED_ON IS NULL OR a.CREDITED_ON > c.AT_DAY)),
       COALESCE(SUM(IFF(a.MONTH_START <= c.MONTH_START AND a.STATUS <> 'Sem fatura' AND (a.CREDITED_ON IS NULL OR a.CREDITED_ON > c.AT_DAY), a.OWED_EUR, 0)), 0),
       COALESCE(SUM(IFF(a.MONTH_START = c.MONTH_START AND LAST_DAY(c.MONTH_START) > c.AT_DAY AND a.STATUS <> 'Sem fatura'
                        AND (a.CREDITED_ON IS NULL OR a.CREDITED_ON > c.AT_DAY), a.OWED_EUR, 0)), 0),
       COUNT_IF(a.MONTH_START = c.MONTH_START), COALESCE(SUM(IFF(a.MONTH_START = c.MONTH_START, a.OWED_EUR, 0)), 0),
       COUNT_IF(DATE_TRUNC(month, a.CREDITED_ON) = c.MONTH_START), COALESCE(SUM(IFF(DATE_TRUNC(month, a.CREDITED_ON) = c.MONTH_START, a.OWED_EUR, 0)), 0)
FROM cal c
LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_SLA_ACCRUAL a ON a.MONTH_START <= c.MONTH_START
GROUP BY c.MONTH_START, c.AT_DAY;
