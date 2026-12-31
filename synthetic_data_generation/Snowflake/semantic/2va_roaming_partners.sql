-- =============================================================================
-- Semantic layer: roaming partner scorecard (SV_PARTNER_PLAN)
-- SnowTelco has one roaming partner in each country, and each pair of operators charges the other the
-- same rate per GB, minute and SMS: we pay for our customers' use abroad (Saída) and are paid for the
-- partner's customers' use here (Entrada). So the money comes from the balance of traffic, not from the
-- rate: cutting a rate pays only where our customers use the partner more than its customers use us,
-- and costs us where it is the other way. Each month is settled about 25 days after it ends and paid 30
-- days later; a few partners pay late.
--   FCT_ROAMING_SETTLEMENT  one row per roaming partner and month settled: the GB, minutes and SMS each
--                           way, what each side owes, the data rate, and when it was paid.
--   FCT_ROAMING_PARTNER     one row per roaming partner and year: the traffic and money each way, the
--                           net, the effect on it of cutting the reciprocal rates by a tenth, how it
--                           pays, and what to do.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_ROAMING_SETTLEMENT: one row per roaming partner and month settled.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_ROAMING_SETTLEMENT (
    SETTLEMENT_ID       NUMBER(38,0) NOT NULL COMMENT 'Settlement (FCT_SETTLEMENT)',
    SETTLEMENT_NUMBER   VARCHAR      NOT NULL COMMENT 'Settlement number',
    PARTNER_ID          NUMBER(38,0) NOT NULL COMMENT 'Roaming partner (DIM_PARTNER)',
    PARTNER             VARCHAR      NOT NULL COMMENT 'Partner name, e.g. Movistar (Telefónica España), EE',
    COUNTRY             VARCHAR      NOT NULL COMMENT 'Country, in Portuguese, e.g. Espanha, Reino Unido',
    IS_EU               BOOLEAN      NOT NULL COMMENT 'In the EU/EEA, where the wholesale rates are capped by regulation',
    SERVICE_MONTH       DATE         NOT NULL COMMENT 'Month of the traffic',
    GB_IN               NUMBER(14,2) NOT NULL COMMENT 'GB the partner''s customers used on our network (Entrada)',
    GB_OUT              NUMBER(14,2) NOT NULL COMMENT 'GB our customers used on the partner''s (Saída)',
    MINUTES_IN          NUMBER(16,0) NOT NULL COMMENT 'Voice minutes in',
    MINUTES_OUT         NUMBER(16,0) NOT NULL COMMENT 'Voice minutes out',
    SMS_IN              NUMBER(16,0) NOT NULL COMMENT 'SMS in',
    SMS_OUT             NUMBER(16,0) NOT NULL COMMENT 'SMS out',
    DATA_RATE_EUR       NUMBER(10,4) COMMENT 'Rate per GB, the same both ways',
    RECEIVABLE_EUR      NUMBER(14,2) NOT NULL COMMENT 'What the partner owes us, EUR',
    PAYABLE_EUR         NUMBER(14,2) NOT NULL COMMENT 'What we owe the partner, EUR (positive)',
    DATA_RECEIVABLE_EUR NUMBER(14,2) NOT NULL COMMENT 'Of it, for data',
    DATA_PAYABLE_EUR    NUMBER(14,2) NOT NULL COMMENT 'Of what we owe, for data',
    NET_EUR             NUMBER(14,2) NOT NULL COMMENT 'Receivable less payable, EUR',
    STATUS              VARCHAR      NOT NULL COMMENT 'Liquidado, Faturado (not yet due) or Em atraso (past due)',
    DUE_DATE            DATE         COMMENT 'When it is due',
    PAID_DATE           DATE         COMMENT 'When it was paid; NULL while open',
    DAYS_LATE           NUMBER(5,0)  COMMENT 'Days paid after the due date',
    IS_PAID_LATE        BOOLEAN      NOT NULL COMMENT 'Paid after the due date',
    OVERDUE_EUR         NUMBER(14,2) NOT NULL COMMENT 'The net still owed past its due date at the end of the data, EUR',
    CONSTRAINT PK_FCT_ROAMING_SETTLEMENT PRIMARY KEY (SETTLEMENT_ID) RELY
) COMMENT = 'Roaming partner scorecard: each roaming partner and month settled, with the traffic and money each way and how it was paid'
AS
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), l AS (
    SELECT SETTLEMENT_ID,
           SUM(IFF(DIRECTION = 'Entrada' AND SERVICE = 'Dados', VOLUME, 0)) AS GB_IN, SUM(IFF(DIRECTION = 'Saída' AND SERVICE = 'Dados', VOLUME, 0)) AS GB_OUT,
           SUM(IFF(DIRECTION = 'Entrada' AND SERVICE = 'Voz', VOLUME, 0)) AS MIN_IN, SUM(IFF(DIRECTION = 'Saída' AND SERVICE = 'Voz', VOLUME, 0)) AS MIN_OUT,
           SUM(IFF(DIRECTION = 'Entrada' AND SERVICE = 'SMS', VOLUME, 0)) AS SMS_IN, SUM(IFF(DIRECTION = 'Saída' AND SERVICE = 'SMS', VOLUME, 0)) AS SMS_OUT,
           SUM(IFF(SERVICE = 'Dados', AMOUNT_EUR * SIGN(AMOUNT_EUR), 0)) / NULLIF(SUM(IFF(SERVICE = 'Dados', VOLUME, 0)), 0) AS DATA_RATE,
           SUM(IFF(DIRECTION = 'Entrada' AND SERVICE = 'Dados', AMOUNT_EUR, 0)) AS DATA_IN_EUR, -SUM(IFF(DIRECTION = 'Saída' AND SERVICE = 'Dados', AMOUNT_EUR, 0)) AS DATA_OUT_EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT_LINE
    WHERE SETTLEMENT_TYPE = 'Roaming internacional'
    GROUP BY 1
)
SELECT s.SETTLEMENT_ID, s.SETTLEMENT_NUMBER, s.PARTNER_ID, p.PARTNER, p.COUNTRY, p.ROAMING_ZONE = 'UE/EEE', s.SERVICE_MONTH,
       ROUND(COALESCE(l.GB_IN, 0), 2), ROUND(COALESCE(l.GB_OUT, 0), 2), COALESCE(l.MIN_IN, 0), COALESCE(l.MIN_OUT, 0), COALESCE(l.SMS_IN, 0), COALESCE(l.SMS_OUT, 0),
       ROUND(l.DATA_RATE, 4), s.RECEIVABLE_EUR, -s.PAYABLE_EUR, ROUND(COALESCE(l.DATA_IN_EUR, 0), 2), ROUND(COALESCE(l.DATA_OUT_EUR, 0), 2), s.NET_EUR,
       s.STATUS, s.DUE_DATE, s.PAID_DATE, s.DAYS_LATE, COALESCE(s.DAYS_LATE > 0, FALSE),
       IFF(s.PAID_DATE IS NULL AND s.DUE_DATE < cal.DATA_END, s.NET_EUR, 0)
FROM SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT s CROSS JOIN cal
JOIN SID_ANALYTICS.SEMANTIC.DIM_PARTNER p ON p.PARTNER_ID = s.PARTNER_ID
LEFT JOIN l ON l.SETTLEMENT_ID = s.SETTLEMENT_ID
WHERE s.SETTLEMENT_TYPE = 'Roaming internacional';

-- -----------------------------------------------------------------------------
-- FCT_ROAMING_PARTNER: one row per roaming partner and year.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_ROAMING_PARTNER (
    PARTNER_ID          NUMBER(38,0) NOT NULL COMMENT 'Roaming partner (DIM_PARTNER)',
    PARTNER             VARCHAR      NOT NULL COMMENT 'Partner name',
    COUNTRY             VARCHAR      NOT NULL COMMENT 'Country, in Portuguese',
    IS_EU               BOOLEAN      NOT NULL COMMENT 'In the EU/EEA, where the wholesale rates are capped by regulation',
    YEAR                NUMBER(4,0)  NOT NULL COMMENT 'Year of the traffic',
    MONTHS              NUMBER(2,0)  NOT NULL COMMENT 'Months settled in the year',
    GB_IN               NUMBER(14,2) NOT NULL COMMENT 'GB the partner''s customers used on our network',
    GB_OUT              NUMBER(14,2) NOT NULL COMMENT 'GB our customers used on the partner''s',
    DATA_RATE_EUR       NUMBER(10,4) COMMENT 'Average rate per GB, the same both ways',
    RECEIVABLE_EUR      NUMBER(14,2) NOT NULL COMMENT 'What the partner owed us, EUR',
    PAYABLE_EUR         NUMBER(14,2) NOT NULL COMMENT 'What we owed the partner, EUR',
    NET_EUR             NUMBER(14,2) NOT NULL COMMENT 'Receivable less payable',
    NET_RANK            NUMBER(4,0)  NOT NULL COMMENT '1 for the partner worth most to us in the year',
    IS_NET_OUTBOUND     BOOLEAN      NOT NULL COMMENT 'We paid the partner more than it paid us: lower reciprocal rates would save us money',
    RATE_CUT_EFFECT_EUR NUMBER(14,2) NOT NULL COMMENT 'What cutting the reciprocal rates by a tenth would have done to the net, EUR: positive where we are net outbound',
    SETTLEMENTS         NUMBER(4,0)  NOT NULL COMMENT 'Months settled',
    PAID_LATE           NUMBER(4,0)  NOT NULL COMMENT 'Of them, paid after the due date',
    AVG_DAYS_LATE       NUMBER(6,1)  COMMENT 'Average days late, of those paid late',
    OVERDUE_EUR         NUMBER(14,2) NOT NULL COMMENT 'Net still owed past its due date at the end of the data',
    ACTION              VARCHAR      NOT NULL COMMENT 'Cobrar (chase the money past due), Renegociar a tarifa (net outbound), Acompanhar os pagamentos (pays late) or Manter',
    CONSTRAINT PK_FCT_ROAMING_PARTNER PRIMARY KEY (PARTNER_ID, YEAR) RELY
) COMMENT = 'Roaming partner scorecard: each roaming partner and year, the traffic and money each way, the net and what a rate cut would do to it, and how it pays'
AS
WITH y AS (
    SELECT PARTNER_ID, ANY_VALUE(PARTNER) AS PARTNER, ANY_VALUE(COUNTRY) AS COUNTRY, ANY_VALUE(IS_EU) AS IS_EU, YEAR(SERVICE_MONTH) AS YEAR,
           COUNT(*) AS N, SUM(GB_IN) AS GB_IN, SUM(GB_OUT) AS GB_OUT,
           (SUM(DATA_RECEIVABLE_EUR) + SUM(DATA_PAYABLE_EUR)) / NULLIF(SUM(GB_IN) + SUM(GB_OUT), 0) AS RATE,
           SUM(RECEIVABLE_EUR) AS REC, SUM(PAYABLE_EUR) AS PAY, SUM(NET_EUR) AS NET, SUM(DATA_RECEIVABLE_EUR) AS DATA_REC, SUM(DATA_PAYABLE_EUR) AS DATA_PAY,
           COUNT_IF(IS_PAID_LATE) AS LATE, AVG(IFF(IS_PAID_LATE, DAYS_LATE, NULL)) AS DAYS_LATE, SUM(OVERDUE_EUR) AS OVERDUE
    FROM SID_ANALYTICS.SEMANTIC.FCT_ROAMING_SETTLEMENT
    GROUP BY PARTNER_ID, YEAR(SERVICE_MONTH)
)
SELECT PARTNER_ID, PARTNER, COUNTRY, IS_EU, YEAR, N, ROUND(GB_IN, 2), ROUND(GB_OUT, 2), ROUND(RATE, 4), REC, PAY, NET,
       ROW_NUMBER() OVER (PARTITION BY YEAR ORDER BY NET DESC, PARTNER_ID),
       PAY > REC,
       -- every rate a tenth lower: we would be paid a tenth less and pay a tenth less
       ROUND(-0.1 * (REC - PAY), 2),
       N, LATE, ROUND(DAYS_LATE, 1), OVERDUE,
       CASE WHEN OVERDUE > 0 THEN 'Cobrar'
            WHEN PAY > REC THEN 'Renegociar a tarifa'
            WHEN LATE >= 2 THEN 'Acompanhar os pagamentos'
            ELSE 'Manter' END
FROM y;
