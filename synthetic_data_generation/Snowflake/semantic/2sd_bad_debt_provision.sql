-- =============================================================================
-- Semantic layer: bad-debt provision graded on write-offs (SV_FINANCE)
-- How much of what customers owe at a month end we should expect to write off: a provision
-- matrix (IFRS 9's simplified approach for trade receivables), learned on 2025 and graded on
-- what was later written off.
--   The book    each month end's open bills (issued, neither paid nor written off by then,
--               FCT_BILL_COLLECTION), by days past due and the credit rating valid on the due date.
--               A bill is written off whole, within 120 days of its due date: so a month end's
--               outcome is final once 120 days have passed, and we know what part of its book was
--               written off later.
--   The rates   each cell's loss rate: the share of its euros written off later, over the twelve
--               month ends of 2025. Two simpler rules for comparison: the rates by days past due
--               alone (no credit rating), and providing in full for bills more than 90 days past due.
--   The test    the month ends of 2026 whose outcome is final, which the rates never saw: the
--               provision each method sets against what was written off. On 2025 the matrix is
--               within 5% of the write-offs after February; on 2026 it runs from 0.4% under to 10.5%
--               over them, and the days past due alone come as close (V4). Bills more than 90 days
--               past due hold under a tenth of what is later written off, so providing for them alone
--               falls far short.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_RECEIVABLE_MONTH: the open book at each month end, by days past due and credit rating.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_RECEIVABLE_MONTH (
    MONTH_END             DATE         NOT NULL COMMENT 'Month end (the last day of the month)',
    AGE_BUCKET            VARCHAR      NOT NULL COMMENT 'Days past due at the month end: Por vencer (not yet due), 1-30, 31-60, 61-90, 91-120 or Mais de 120',
    AGE_ORDER             NUMBER(1,0)  NOT NULL COMMENT '1 (not yet due) to 6 (more than 120 days)',
    CREDIT_RATING         NUMBER(1,0)  NOT NULL COMMENT 'Credit rating valid on the due date: 1 (lowest risk) to 5 (score under 500)',
    OPEN_BILLS            NUMBER(9,0)  NOT NULL COMMENT 'Bills open at the month end',
    OPEN_EUR              NUMBER(16,2) NOT NULL COMMENT 'What they amount to, VAT included',
    WRITTEN_OFF_LATER_EUR NUMBER(16,2) NOT NULL COMMENT 'Of it, written off after the month end',
    IS_OUTCOME_FINAL      BOOLEAN      NOT NULL COMMENT 'TRUE when 120 days have passed since the month end, so every bill open then is paid or written off',
    CONSTRAINT PK_FCT_RECEIVABLE_MONTH PRIMARY KEY (MONTH_END, AGE_BUCKET, CREDIT_RATING) RELY
) COMMENT = 'Bad-debt provision: each month end''s open bills by days past due and credit rating, with what was later written off'
AS
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), me AS (
    SELECT LAST_DAY(m.MONTH_START) AS MONTH_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH m CROSS JOIN cal WHERE LAST_DAY(m.MONTH_START) <= cal.DATA_END
), b AS (
    SELECT me.MONTH_END, DATEDIFF(day, c.DUE_DATE, me.MONTH_END) AS DPD, c.CREDIT_RATING, c.AMOUNT_EUR,
           IFF(c.WRITTEN_OFF_DATE > me.MONTH_END, c.WRITE_OFF_EUR, 0) AS LATER_EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION c
    JOIN me ON c.BILL_DATE <= me.MONTH_END
           AND COALESCE(c.PAID_DATE, '9999-12-31') > me.MONTH_END
           AND COALESCE(c.WRITTEN_OFF_DATE, '9999-12-31') > me.MONTH_END
)
SELECT b.MONTH_END,
       CASE WHEN DPD <= 0 THEN 'Por vencer' WHEN DPD <= 30 THEN '1-30' WHEN DPD <= 60 THEN '31-60' WHEN DPD <= 90 THEN '61-90'
            WHEN DPD <= 120 THEN '91-120' ELSE 'Mais de 120' END,
       CASE WHEN DPD <= 0 THEN 1 WHEN DPD <= 30 THEN 2 WHEN DPD <= 60 THEN 3 WHEN DPD <= 90 THEN 4 WHEN DPD <= 120 THEN 5 ELSE 6 END,
       b.CREDIT_RATING, COUNT(*), SUM(b.AMOUNT_EUR), SUM(b.LATER_EUR), b.MONTH_END <= DATEADD(day, -120, ANY_VALUE(cal.DATA_END))
FROM b CROSS JOIN cal
GROUP BY b.MONTH_END, 2, 3, b.CREDIT_RATING;

-- -----------------------------------------------------------------------------
-- FCT_PROVISION_RATE: the provision matrix, learned on 2025's month ends, and how each cell
-- did on 2026's.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_PROVISION_RATE (
    AGE_BUCKET            VARCHAR      NOT NULL COMMENT 'Days past due: Por vencer, 1-30, 31-60, 61-90, 91-120 or Mais de 120',
    AGE_ORDER             NUMBER(1,0)  NOT NULL COMMENT '1 to 6',
    CREDIT_RATING         NUMBER(1,0)  NOT NULL COMMENT 'Credit rating, 1 to 5',
    TRAIN_OPEN_EUR        NUMBER(16,2) NOT NULL COMMENT 'Open at the month ends of 2025, summed over them',
    TRAIN_WRITTEN_OFF_EUR NUMBER(16,2) NOT NULL COMMENT 'Of it, written off later',
    LOSS_RATE             NUMBER(9,6)  NOT NULL COMMENT 'The provision rate: written off over open, on 2025',
    AGEING_ONLY_RATE      NUMBER(9,6)  NOT NULL COMMENT 'The rate of the same days past due over every credit rating',
    TEST_OPEN_EUR         NUMBER(16,2) NOT NULL COMMENT 'Open at the month ends of 2026 whose outcome is final, summed over them',
    TEST_WRITTEN_OFF_EUR  NUMBER(16,2) NOT NULL COMMENT 'Of it, written off later',
    TEST_LOSS_RATE        NUMBER(9,6)  COMMENT 'Written off over open, on 2026',
    CONSTRAINT PK_FCT_PROVISION_RATE PRIMARY KEY (AGE_BUCKET, CREDIT_RATING) RELY
) COMMENT = 'Bad-debt provision: the provision matrix by days past due and credit rating, learned on 2025 and tested on 2026'
AS
WITH c AS (
    SELECT AGE_BUCKET, ANY_VALUE(AGE_ORDER) AS AGE_ORDER, CREDIT_RATING,
           SUM(IFF(YEAR(MONTH_END) = 2025, OPEN_EUR, 0)) AS TRAIN_OPEN, SUM(IFF(YEAR(MONTH_END) = 2025, WRITTEN_OFF_LATER_EUR, 0)) AS TRAIN_WO,
           SUM(IFF(YEAR(MONTH_END) = 2026 AND IS_OUTCOME_FINAL, OPEN_EUR, 0)) AS TEST_OPEN,
           SUM(IFF(YEAR(MONTH_END) = 2026 AND IS_OUTCOME_FINAL, WRITTEN_OFF_LATER_EUR, 0)) AS TEST_WO
    FROM SID_ANALYTICS.SEMANTIC.FCT_RECEIVABLE_MONTH
    GROUP BY AGE_BUCKET, CREDIT_RATING
)
SELECT AGE_BUCKET, AGE_ORDER, CREDIT_RATING, TRAIN_OPEN, TRAIN_WO, COALESCE(TRAIN_WO / NULLIF(TRAIN_OPEN, 0), 0),
       COALESCE(SUM(TRAIN_WO) OVER (PARTITION BY AGE_BUCKET) / NULLIF(SUM(TRAIN_OPEN) OVER (PARTITION BY AGE_BUCKET), 0), 0),
       TEST_OPEN, TEST_WO, TEST_WO / NULLIF(TEST_OPEN, 0)
FROM c;

-- -----------------------------------------------------------------------------
-- FCT_PROVISION_MONTH: by month end, the provision each method sets and what was written off.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_PROVISION_MONTH (
    MONTH_END              DATE         NOT NULL COMMENT 'Month end',
    PERIOD                 VARCHAR      NOT NULL COMMENT 'Aprendizagem (2025, where the rates were learned), Teste (2026 with a final outcome) or Em curso (outcome not final yet)',
    OPEN_EUR               NUMBER(16,2) NOT NULL COMMENT 'Open bills, VAT included',
    PAST_DUE_EUR           NUMBER(16,2) NOT NULL COMMENT 'Of it, past due',
    PROVISION_EUR          NUMBER(16,2) NOT NULL COMMENT 'The provision matrix: each cell at its 2025 loss rate',
    PROVISION_AGEING_EUR   NUMBER(16,2) NOT NULL COMMENT 'Days past due alone, without the credit rating',
    PROVISION_90_DAYS_EUR  NUMBER(16,2) NOT NULL COMMENT 'Bills more than 90 days past due, in full',
    WRITTEN_OFF_LATER_EUR  NUMBER(16,2) NOT NULL COMMENT 'What was written off after the month end (final only when PERIOD is not Em curso)',
    ERROR_PCT              NUMBER(9,4)  COMMENT 'The matrix''s provision over what was written off, minus one (final months only)',
    CONSTRAINT PK_FCT_PROVISION_MONTH PRIMARY KEY (MONTH_END) RELY
) COMMENT = 'Bad-debt provision by month end: the matrix and two simpler rules against what was written off later'
AS
SELECT r.MONTH_END,
       CASE WHEN YEAR(r.MONTH_END) = 2025 THEN 'Aprendizagem' WHEN BOOLAND_AGG(r.IS_OUTCOME_FINAL) THEN 'Teste' ELSE 'Em curso' END,
       SUM(r.OPEN_EUR), SUM(IFF(r.AGE_ORDER > 1, r.OPEN_EUR, 0)),
       SUM(r.OPEN_EUR * p.LOSS_RATE), SUM(r.OPEN_EUR * p.AGEING_ONLY_RATE), SUM(IFF(r.AGE_ORDER >= 5, r.OPEN_EUR, 0)),
       SUM(r.WRITTEN_OFF_LATER_EUR),
       IFF(BOOLAND_AGG(r.IS_OUTCOME_FINAL), SUM(r.OPEN_EUR * p.LOSS_RATE) / NULLIF(SUM(r.WRITTEN_OFF_LATER_EUR), 0) - 1, NULL)
FROM SID_ANALYTICS.SEMANTIC.FCT_RECEIVABLE_MONTH r
JOIN SID_ANALYTICS.SEMANTIC.FCT_PROVISION_RATE p ON p.AGE_BUCKET = r.AGE_BUCKET AND p.CREDIT_RATING = r.CREDIT_RATING
WHERE r.MONTH_END >= '2025-01-31'
GROUP BY r.MONTH_END;
