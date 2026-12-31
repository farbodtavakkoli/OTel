-- =============================================================================
-- Semantic layer: interconnect balance (SV_PARTNER_PLAN)
-- What SnowTelco and the other Portuguese operators charge each other to end calls on their networks:
-- the regulated termination rates, per minute, on mobile and on fixed numbers, settled monthly. The
-- rates do not change, so the balance moves only with the minutes: SnowTelco ends more calls on fixed
-- numbers of other operators than they end on its fixed numbers, and slightly fewer on mobile. A monitor:
-- nothing here to change but the minutes and the money still open.
--   FCT_INTERCONNECT_MONTH  one row per operator, month and kind of termination: the minutes each way,
--                           the rate, what each side owes and the net, and the settlement's status.
-- =============================================================================

CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_INTERCONNECT_MONTH (
    PARTNER_ID          NUMBER(38,0) NOT NULL COMMENT 'Operator (DIM_PARTNER)',
    OPERATOR            VARCHAR      NOT NULL COMMENT 'MEO, NOS, Vodafone, DIGI or Lycamobile',
    SERVICE_MONTH       DATE         NOT NULL COMMENT 'Month of the calls',
    TERMINATION         VARCHAR      NOT NULL COMMENT 'Terminação móvel or Terminação fixa',
    MINUTES_IN          NUMBER(16,0) NOT NULL COMMENT 'Minutes the operator''s customers ended on our network: it pays us',
    MINUTES_OUT         NUMBER(16,0) NOT NULL COMMENT 'Minutes our customers ended on its network: we pay it',
    RATE_EUR            NUMBER(10,5) COMMENT 'Termination rate per minute, the same both ways',
    RECEIVABLE_EUR      NUMBER(14,2) NOT NULL COMMENT 'What the operator owes us, EUR',
    PAYABLE_EUR         NUMBER(14,2) NOT NULL COMMENT 'What we owe it, EUR (positive)',
    NET_EUR             NUMBER(14,2) NOT NULL COMMENT 'Receivable less payable',
    STATUS              VARCHAR      NOT NULL COMMENT 'Status of the month''s settlement: Liquidado, Faturado or Em atraso',
    DUE_DATE            DATE         COMMENT 'When the settlement is due',
    IS_OPEN             BOOLEAN      NOT NULL COMMENT 'The settlement is not paid yet',
    DAYS_OVERDUE        NUMBER(5,0)  COMMENT 'Days past its due date at the end of the data, for an open settlement past due',
    CONSTRAINT PK_FCT_INTERCONNECT_MONTH PRIMARY KEY (PARTNER_ID, SERVICE_MONTH, TERMINATION) RELY
) COMMENT = 'Interconnect balance: each operator, month and kind of termination, the minutes and money each way'
AS
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
)
SELECT s.PARTNER_ID, p.PARTNER, s.SERVICE_MONTH, l.SERVICE,
       SUM(IFF(l.DIRECTION = 'Entrada', l.VOLUME, 0)), SUM(IFF(l.DIRECTION = 'Saída', l.VOLUME, 0)), MAX(l.RATE_EUR),
       SUM(IFF(l.DIRECTION = 'Entrada', l.AMOUNT_EUR, 0)), -SUM(IFF(l.DIRECTION = 'Saída', l.AMOUNT_EUR, 0)), SUM(l.AMOUNT_EUR),
       ANY_VALUE(s.STATUS), ANY_VALUE(s.DUE_DATE), ANY_VALUE(s.PAID_DATE) IS NULL,
       IFF(ANY_VALUE(s.PAID_DATE) IS NULL AND ANY_VALUE(s.DUE_DATE) < ANY_VALUE(cal.DATA_END), DATEDIFF(day, ANY_VALUE(s.DUE_DATE), ANY_VALUE(cal.DATA_END)), NULL)
FROM SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT s CROSS JOIN cal
JOIN SID_ANALYTICS.SEMANTIC.DIM_PARTNER p ON p.PARTNER_ID = s.PARTNER_ID
JOIN SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT_LINE l ON l.SETTLEMENT_ID = s.SETTLEMENT_ID AND l.SERVICE IS NOT NULL
WHERE s.SETTLEMENT_TYPE = 'Interligação nacional'
GROUP BY s.PARTNER_ID, p.PARTNER, s.SERVICE_MONTH, l.SERVICE;
