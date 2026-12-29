-- =============================================================================
-- Semantic layer: the return of the retention offer (SV_PRICING)
-- 30 to 90 days before a residential bundle, sole trader or SME customer's minimum term ends, the retention
-- team offers them a renewal with a loyalty discount (2xb_minimum_term.sql); a random tenth of the term ends
-- get no offer, so its effect can be measured. Does the offer pay? It keeps customers who would have left,
-- and it gives a discount to customers who would have stayed or renewed anyway.
--   FCT_RETENTION_TRIAL_MONTH  each term end of the trial and month from its month on: with us or not, the
--                              revenue billed and the loyalty discounts on it.
--   FCT_RETENTION_TRIAL        each term end of the trial: offered or not (the held-out arm is the term ends
--                              of those segments without an offer), accepted, renewed, whether the customer
--                              left within a year, and the revenue and loyalty discounts of that year.
--   FCT_RETENTION_RETURN_MONTH month by month from the term-end month, for the whole trial over its first
--                              year and for its first three months of term ends to the end of the data:
--                              revenue per term end in each arm and the gap between them, added up.
--   FCT_RETENTION_RETURN       by segment and in total: the leaving the offer prevents, what it costs and
--                              earns in the first year, and the month its added-up gap turns positive.
-- The trial is the term ends whose offers fall wholly within the data (from 90 days after its first day)
-- and whose first year the data covers. Revenue counts from the term-end month, every term end in its arm
-- whether the customer stayed or not. The check grades the arms, the accepting and the leaving prevented
-- against the draws the data was built with (SID_RAW.SYNTH.W_CONTRACT_TERM, W_CHURN_KEY); nothing here reads
-- them.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_RETENTION_TRIAL_MONTH: each term end of the trial and month, the revenue and the loyalty discounts.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_RETENTION_TRIAL_MONTH (
    CUSTOMER_ID           NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    TERM_END_DATE         DATE         NOT NULL COMMENT 'Day the minimum term ended (FCT_TERM_END)',
    MONTH_START           DATE         NOT NULL COMMENT 'Month, from the term-end month to the latest complete month',
    MONTHS_AFTER          NUMBER(2,0)  NOT NULL COMMENT 'Months from the term-end month: 0 for its month',
    IS_ACTIVE_AT_START    BOOLEAN      NOT NULL COMMENT 'The customer was with us at the start of the month',
    NET_EUR               NUMBER(10,2) NOT NULL COMMENT 'Billed for the month, discounts taken off, EUR before VAT (FCT_CUSTOMER_REVENUE_MONTH); 0 once the customer has gone',
    LOYALTY_DISCOUNT_EUR  NUMBER(10,2) NOT NULL COMMENT 'The loyalty discounts taken off that bill (Desconto de fidelização), EUR before VAT, as a positive amount',
    CONSTRAINT PK_FCT_RETENTION_TRIAL_MONTH PRIMARY KEY (CUSTOMER_ID, TERM_END_DATE, MONTH_START) RELY
) COMMENT = 'The retention offer''s return: each term end of the trial and month from its month on, the revenue billed and the loyalty discounts on it'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_DAY, MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_COMPLETE FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), t AS (
    -- the trial: term ends whose offer window (90 to 30 days before) lies within the data, with a first year in it, in
    -- the segments the retention team makes offers to
    SELECT e.CUSTOMER_ID, e.TERM_END_DATE, e.TERM_END_MONTH
    FROM SID_ANALYTICS.SEMANTIC.FCT_TERM_END e CROSS JOIN cal
    WHERE e.TERM_END_KIND = 'Fim da fidelização' AND e.TERM_END_DATE >= DATEADD(day, 90, cal.FIRST_DAY) AND e.MONTHS_OBSERVED = 12
      AND e.SEGMENT_CODE IN (SELECT DISTINCT SEGMENT_CODE FROM SID_ANALYTICS.SEMANTIC.FCT_TERM_END WHERE HAS_RETENTION_OFFER)
), disc AS (
    SELECT b.CUSTOMER_ID, b.BILL_MONTH, -SUM(b.AMOUNT_EUR) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE b CROSS JOIN cal
    WHERE b.BILL_MONTH BETWEEN (SELECT MIN(TERM_END_MONTH) FROM t) AND cal.LAST_COMPLETE
      AND b.LINE_TYPE_CODE = 'RS-DESC' AND b.DESCRIPTION LIKE 'Desconto de fidelização%' AND NOT b.IS_CREDIT_NOTE
      AND b.CUSTOMER_ID IN (SELECT CUSTOMER_ID FROM t)
    GROUP BY 1, 2
)
SELECT t.CUSTOMER_ID, t.TERM_END_DATE, m.MONTH_START, DATEDIFF(month, t.TERM_END_MONTH, m.MONTH_START),
       COALESCE(r.IS_ACTIVE_AT_START, FALSE), ROUND(COALESCE(r.BILLED_NET_EUR, 0), 2), ROUND(COALESCE(d.EUR, 0), 2)
FROM t
CROSS JOIN cal
JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH m ON m.MONTH_START BETWEEN t.TERM_END_MONTH AND cal.LAST_COMPLETE
LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_REVENUE_MONTH r ON r.CUSTOMER_ID = t.CUSTOMER_ID AND r.MONTH_START = m.MONTH_START
LEFT JOIN disc d ON d.CUSTOMER_ID = t.CUSTOMER_ID AND d.BILL_MONTH = m.MONTH_START;

-- -----------------------------------------------------------------------------
-- FCT_RETENTION_TRIAL: each term end of the trial, its arm and its first year.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_RETENTION_TRIAL (
    CUSTOMER_ID              NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER), with us 30 days before the term end',
    TERM_END_DATE            DATE         NOT NULL COMMENT 'Day the minimum term ended',
    TERM_END_MONTH           DATE         NOT NULL COMMENT 'Its month',
    SEGMENT_CODE             VARCHAR      NOT NULL COMMENT 'RES_BUNDLE, SOHO or SME',
    SEGMENT                  VARCHAR      NOT NULL COMMENT 'The segment in words',
    ARM_ORDER                NUMBER(1,0)  NOT NULL COMMENT '1 or 2',
    ARM                      VARCHAR      NOT NULL COMMENT 'Com oferta (a retention offer was made) or Sem oferta (held out: none was)',
    RETENTION_OFFER_DATE     DATE         COMMENT 'Day of the offer',
    IS_OFFER_ACCEPTED        BOOLEAN      COMMENT 'The offer was accepted',
    IS_RENEWED               BOOLEAN      NOT NULL COMMENT 'The term was renewed on the day it ended',
    RENEWAL_KIND             VARCHAR      COMMENT 'Refidelização (from the offer) or Renovação do período de fidelização',
    LOYALTY_DISCOUNT_PCT     NUMBER(5,4)  COMMENT 'The renewal''s loyalty discount, as a decimal',
    IS_EARLY_COHORT          BOOLEAN      NOT NULL COMMENT 'Its term-end month is one of the trial''s first three: the term ends followed longest',
    CUSTOMER_UNTIL           DATE         COMMENT 'Day the customer left, if they did',
    CHURN_REASON             VARCHAR      COMMENT 'Why they left (DIM_CUSTOMER)',
    LEFT_WITHIN_12M          BOOLEAN      NOT NULL COMMENT 'Left for a reason other than non-payment in the term-end month or the 11 after it',
    MONTHS_FOLLOWED          NUMBER(2,0)  NOT NULL COMMENT 'Complete months of the data from the term-end month on',
    NET_12M_EUR              NUMBER(10,2) NOT NULL COMMENT 'Billed over the term-end month and the 11 after it, discounts taken off, EUR before VAT',
    LOYALTY_DISCOUNT_12M_EUR NUMBER(10,2) NOT NULL COMMENT 'The loyalty discounts on those bills, EUR before VAT',
    GROSS_12M_EUR            NUMBER(10,2) NOT NULL COMMENT 'The two added: the bills before loyalty discounts',
    CONSTRAINT PK_FCT_RETENTION_TRIAL PRIMARY KEY (CUSTOMER_ID, TERM_END_DATE) RELY
) COMMENT = 'The retention offer''s return: each term end of the trial, offered or held out, accepted, renewed, whether the customer left within a year, and that year''s revenue and loyalty discounts'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_DAY FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), y AS (
    SELECT CUSTOMER_ID, TERM_END_DATE, COUNT(*) AS MONTHS, SUM(IFF(MONTHS_AFTER < 12, NET_EUR, 0)) AS NET,
           SUM(IFF(MONTHS_AFTER < 12, LOYALTY_DISCOUNT_EUR, 0)) AS DISC
    FROM SID_ANALYTICS.SEMANTIC.FCT_RETENTION_TRIAL_MONTH GROUP BY 1, 2
)
SELECT e.CUSTOMER_ID, e.TERM_END_DATE, e.TERM_END_MONTH, e.SEGMENT_CODE, e.SEGMENT,
       IFF(e.HAS_RETENTION_OFFER, 1, 2), IFF(e.HAS_RETENTION_OFFER, 'Com oferta', 'Sem oferta'),
       e.RETENTION_OFFER_DATE, e.IS_OFFER_ACCEPTED, e.IS_RENEWED, e.RENEWAL_KIND, e.LOYALTY_DISCOUNT_PCT,
       e.TERM_END_MONTH < DATEADD(month, 3, DATE_TRUNC(month, DATEADD(day, 90, cal.FIRST_DAY))),
       e.CUSTOMER_UNTIL, e.CHURN_REASON, e.LEFT_WITHIN_12M, y.MONTHS, y.NET, y.DISC, y.NET + y.DISC
FROM SID_ANALYTICS.SEMANTIC.FCT_TERM_END e
JOIN y ON y.CUSTOMER_ID = e.CUSTOMER_ID AND y.TERM_END_DATE = e.TERM_END_DATE
CROSS JOIN cal;

-- -----------------------------------------------------------------------------
-- FCT_RETENTION_RETURN_MONTH: month by month, revenue per term end in each arm and the gap added up.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_RETENTION_RETURN_MONTH (
    COHORT_ORDER            NUMBER(1,0)  NOT NULL COMMENT '1 or 2',
    COHORT                  VARCHAR      NOT NULL COMMENT 'Todo o ensaio (every term end, over its first year) or Primeiros três meses (the term ends of the trial''s first three months, to the end of the data)',
    MONTHS_AFTER            NUMBER(2,0)  NOT NULL COMMENT 'Months from the term-end month: 0 for its month',
    OFFERED_TERM_ENDS       NUMBER(9,0)  NOT NULL COMMENT 'Term ends with an offer',
    HELD_OUT_TERM_ENDS      NUMBER(9,0)  NOT NULL COMMENT 'Term ends held out',
    OFFERED_ACTIVE_SHARE    NUMBER(9,6)  NOT NULL COMMENT 'Share of the offered still with us at the start of the month',
    HELD_OUT_ACTIVE_SHARE   NUMBER(9,6)  NOT NULL COMMENT 'Share of the held out still with us',
    OFFERED_NET_EUR         NUMBER(10,4) NOT NULL COMMENT 'Billed per offered term end that month, discounts taken off, EUR before VAT',
    HELD_OUT_NET_EUR        NUMBER(10,4) NOT NULL COMMENT 'Billed per held-out term end',
    OFFERED_DISCOUNT_EUR    NUMBER(10,4) NOT NULL COMMENT 'Loyalty discounts per offered term end',
    HELD_OUT_DISCOUNT_EUR   NUMBER(10,4) NOT NULL COMMENT 'Loyalty discounts per held-out term end',
    GAP_EUR                 NUMBER(10,4) NOT NULL COMMENT 'Offered less held out, per term end',
    CUM_GAP_EUR             NUMBER(10,4) NOT NULL COMMENT 'The gap added up from the term-end month: what an offer has earned by the end of that month',
    CONSTRAINT PK_FCT_RETENTION_RETURN_MONTH PRIMARY KEY (COHORT, MONTHS_AFTER) RELY
) COMMENT = 'The retention offer''s return: month by month from the term-end month, revenue per term end with and without the offer, and the gap added up'
AS
WITH c AS (
    SELECT 1 AS COHORT_ORDER, 'Todo o ensaio' AS COHORT, t.ARM_ORDER, m.MONTHS_AFTER, m.IS_ACTIVE_AT_START, m.NET_EUR, m.LOYALTY_DISCOUNT_EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_RETENTION_TRIAL t
    JOIN SID_ANALYTICS.SEMANTIC.FCT_RETENTION_TRIAL_MONTH m ON m.CUSTOMER_ID = t.CUSTOMER_ID AND m.TERM_END_DATE = t.TERM_END_DATE AND m.MONTHS_AFTER < 12
    UNION ALL
    -- the early term ends, to the last month every one of them is followed
    SELECT 2, 'Primeiros três meses', t.ARM_ORDER, m.MONTHS_AFTER, m.IS_ACTIVE_AT_START, m.NET_EUR, m.LOYALTY_DISCOUNT_EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_RETENTION_TRIAL t
    JOIN SID_ANALYTICS.SEMANTIC.FCT_RETENTION_TRIAL_MONTH m ON m.CUSTOMER_ID = t.CUSTOMER_ID AND m.TERM_END_DATE = t.TERM_END_DATE
    WHERE t.IS_EARLY_COHORT AND m.MONTHS_AFTER < (SELECT MIN(MONTHS_FOLLOWED) FROM SID_ANALYTICS.SEMANTIC.FCT_RETENTION_TRIAL WHERE IS_EARLY_COHORT)
), a AS (
    SELECT COHORT_ORDER, COHORT, MONTHS_AFTER,
           COUNT_IF(ARM_ORDER = 1) AS N1, COUNT_IF(ARM_ORDER = 2) AS N2,
           COUNT_IF(ARM_ORDER = 1 AND IS_ACTIVE_AT_START)::FLOAT / NULLIF(COUNT_IF(ARM_ORDER = 1), 0) AS ACT1,
           COUNT_IF(ARM_ORDER = 2 AND IS_ACTIVE_AT_START)::FLOAT / NULLIF(COUNT_IF(ARM_ORDER = 2), 0) AS ACT2,
           SUM(IFF(ARM_ORDER = 1, NET_EUR, 0)) / NULLIF(COUNT_IF(ARM_ORDER = 1), 0) AS NET1,
           SUM(IFF(ARM_ORDER = 2, NET_EUR, 0)) / NULLIF(COUNT_IF(ARM_ORDER = 2), 0) AS NET2,
           SUM(IFF(ARM_ORDER = 1, LOYALTY_DISCOUNT_EUR, 0)) / NULLIF(COUNT_IF(ARM_ORDER = 1), 0) AS DISC1,
           SUM(IFF(ARM_ORDER = 2, LOYALTY_DISCOUNT_EUR, 0)) / NULLIF(COUNT_IF(ARM_ORDER = 2), 0) AS DISC2
    FROM c GROUP BY 1, 2, 3
)
SELECT COHORT_ORDER, COHORT, MONTHS_AFTER, N1, N2, ROUND(ACT1, 6), ROUND(ACT2, 6), ROUND(NET1, 4), ROUND(NET2, 4), ROUND(DISC1, 4), ROUND(DISC2, 4),
       ROUND(NET1 - NET2, 4), ROUND(SUM(NET1 - NET2) OVER (PARTITION BY COHORT ORDER BY MONTHS_AFTER), 4)
FROM a;

-- -----------------------------------------------------------------------------
-- FCT_RETENTION_RETURN: by segment and in total, what the offer prevents, costs and earns.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_RETENTION_RETURN (
    SEGMENT_ORDER              NUMBER(1,0)  NOT NULL COMMENT '1 for the total, 2 to 4 for RES_BUNDLE, SOHO and SME',
    SEGMENT_CODE               VARCHAR      NOT NULL COMMENT 'RES_BUNDLE, SOHO, SME or TOTAL',
    SEGMENT                    VARCHAR      NOT NULL COMMENT 'The segment in words, or Total',
    TERM_ENDS                  NUMBER(9,0)  NOT NULL COMMENT 'Term ends of the trial',
    OFFERED_TERM_ENDS          NUMBER(9,0)  NOT NULL COMMENT 'Of them, with an offer',
    HELD_OUT_TERM_ENDS         NUMBER(9,0)  NOT NULL COMMENT 'Held out: no offer',
    HOLDOUT_SHARE              NUMBER(9,6)  NOT NULL COMMENT 'The held out over the term ends',
    OFFERS_ACCEPTED            NUMBER(9,0)  NOT NULL COMMENT 'Offers accepted',
    ACCEPT_RATE                NUMBER(9,6)  COMMENT 'Offers accepted over offers made',
    OFFERED_RENEWAL_RATE       NUMBER(9,6)  COMMENT 'Term ends with an offer renewed on the day, either way',
    HELD_OUT_RENEWAL_RATE      NUMBER(9,6)  COMMENT 'Held-out term ends renewed on the day',
    OFFERED_CHURN_12M          NUMBER(9,6)  COMMENT 'Share of the offered who left within the year (voluntarily)',
    HELD_OUT_CHURN_12M         NUMBER(9,6)  COMMENT 'Share of the held out who left within the year',
    CHURN_PREVENTED            NUMBER(9,6)  COMMENT 'The difference: the share of leaving the offer prevents',
    CHURN_PREVENTED_SE         NUMBER(9,6)  COMMENT 'Its standard error',
    CUSTOMERS_KEPT             NUMBER(9,0)  COMMENT 'That share times the offered term ends: customers the offers kept for the year',
    OFFERED_NET_12M_EUR        NUMBER(10,2) COMMENT 'Billed in the year per offered term end, discounts taken off, EUR before VAT',
    HELD_OUT_NET_12M_EUR       NUMBER(10,2) COMMENT 'Billed in the year per held-out term end',
    NET_12M_GAP_EUR            NUMBER(10,2) COMMENT 'Offered less held out: what an offer earned in its first year, per term end',
    NET_12M_GAP_SE             NUMBER(10,2) COMMENT 'Its standard error',
    OFFERED_DISCOUNT_12M_EUR   NUMBER(10,2) COMMENT 'Loyalty discounts in the year per offered term end',
    HELD_OUT_DISCOUNT_12M_EUR  NUMBER(10,2) COMMENT 'Loyalty discounts in the year per held-out term end',
    OFFERED_GROSS_12M_EUR      NUMBER(10,2) COMMENT 'Billed before loyalty discounts per offered term end: what keeping customers brings in',
    HELD_OUT_GROSS_12M_EUR     NUMBER(10,2) COMMENT 'The same per held-out term end',
    YEAR_ONE_RETURN_EUR        NUMBER(14,2) COMMENT 'The first-year gap times the offered term ends: what the offers earned (below zero, cost) in their first year, EUR before VAT',
    EARLY_TERM_ENDS            NUMBER(9,0)  COMMENT 'Term ends of the trial''s first three months',
    EARLY_MONTHS_FOLLOWED      NUMBER(2,0)  COMMENT 'Months each of them is followed, from the term-end month',
    BREAK_EVEN_MONTH           NUMBER(2,0)  COMMENT 'For them, the months after the term-end month from which the gap added up stays above zero (MONTHS_AFTER of FCT_RETENTION_RETURN_MONTH); NULL if not by the end of the data',
    EARLY_CUM_GAP_EUR          NUMBER(10,2) COMMENT 'Their gap added up at the last month followed, per term end, EUR before VAT',
    CONSTRAINT PK_FCT_RETENTION_RETURN PRIMARY KEY (SEGMENT_CODE) RELY
) COMMENT = 'The retention offer''s return: by segment and in total, the leaving it prevents, its first-year cost or gain, and the month it pays back'
AS
WITH t AS (
    SELECT SEGMENT_CODE, SEGMENT, ARM_ORDER, IS_OFFER_ACCEPTED, IS_RENEWED, LEFT_WITHIN_12M, NET_12M_EUR, LOYALTY_DISCOUNT_12M_EUR, GROSS_12M_EUR,
           IS_EARLY_COHORT, CUSTOMER_ID, TERM_END_DATE
    FROM SID_ANALYTICS.SEMANTIC.FCT_RETENTION_TRIAL
), tt AS (
    -- each term end once in its segment and once in the total
    SELECT t.*, SEGMENT_CODE AS G_CODE, SEGMENT AS G_NAME, DECODE(SEGMENT_CODE, 'RES_BUNDLE', 2, 'SOHO', 3, 'SME', 4, 5) AS G_ORDER FROM t
    UNION ALL
    SELECT t.*, 'TOTAL', 'Total', 1 FROM t
), s AS (
    SELECT G_ORDER, G_CODE, G_NAME, COUNT(*) AS N, COUNT_IF(ARM_ORDER = 1) AS N1, COUNT_IF(ARM_ORDER = 2) AS N2,
           COUNT_IF(ARM_ORDER = 1 AND IS_OFFER_ACCEPTED) AS ACC,
           AVG(IFF(ARM_ORDER = 1, IFF(IS_RENEWED, 1, 0), NULL)) AS REN1, AVG(IFF(ARM_ORDER = 2, IFF(IS_RENEWED, 1, 0), NULL)) AS REN2,
           AVG(IFF(ARM_ORDER = 1, IFF(LEFT_WITHIN_12M, 1, 0), NULL)) AS P1, AVG(IFF(ARM_ORDER = 2, IFF(LEFT_WITHIN_12M, 1, 0), NULL)) AS P2,
           AVG(IFF(ARM_ORDER = 1, NET_12M_EUR, NULL)) AS NET1, AVG(IFF(ARM_ORDER = 2, NET_12M_EUR, NULL)) AS NET2,
           VARIANCE(IFF(ARM_ORDER = 1, NET_12M_EUR, NULL)) AS V1, VARIANCE(IFF(ARM_ORDER = 2, NET_12M_EUR, NULL)) AS V2,
           AVG(IFF(ARM_ORDER = 1, LOYALTY_DISCOUNT_12M_EUR, NULL)) AS DISC1, AVG(IFF(ARM_ORDER = 2, LOYALTY_DISCOUNT_12M_EUR, NULL)) AS DISC2,
           AVG(IFF(ARM_ORDER = 1, GROSS_12M_EUR, NULL)) AS GROSS1, AVG(IFF(ARM_ORDER = 2, GROSS_12M_EUR, NULL)) AS GROSS2,
           COUNT_IF(IS_EARLY_COHORT) AS EARLY_N
    FROM tt GROUP BY 1, 2, 3
), em AS (
    -- the early term ends, month by month: the gap per term end added up
    SELECT tt.G_CODE, m.MONTHS_AFTER,
           SUM(IFF(tt.ARM_ORDER = 1, m.NET_EUR, 0)) / NULLIF(COUNT_IF(tt.ARM_ORDER = 1), 0)
             - SUM(IFF(tt.ARM_ORDER = 2, m.NET_EUR, 0)) / NULLIF(COUNT_IF(tt.ARM_ORDER = 2), 0) AS GAP
    FROM tt
    JOIN SID_ANALYTICS.SEMANTIC.FCT_RETENTION_TRIAL_MONTH m ON m.CUSTOMER_ID = tt.CUSTOMER_ID AND m.TERM_END_DATE = tt.TERM_END_DATE
    WHERE tt.IS_EARLY_COHORT AND m.MONTHS_AFTER < (SELECT MIN(MONTHS_FOLLOWED) FROM SID_ANALYTICS.SEMANTIC.FCT_RETENTION_TRIAL WHERE IS_EARLY_COHORT)
    GROUP BY 1, 2
), ec AS (
    SELECT G_CODE, MONTHS_AFTER, SUM(GAP) OVER (PARTITION BY G_CODE ORDER BY MONTHS_AFTER) AS CUM FROM em
), be AS (
    -- the first month after the last one the added-up gap was at or below zero
    SELECT G_CODE, COUNT(*) AS MONTHS, MAX(IFF(CUM <= 0, MONTHS_AFTER, NULL)) AS LAST_NOT_POSITIVE, MAX_BY(CUM, MONTHS_AFTER) AS CUM_END
    FROM ec GROUP BY 1
)
SELECT s.G_ORDER, s.G_CODE, s.G_NAME, s.N, s.N1, s.N2, ROUND(s.N2 / s.N, 6), s.ACC, ROUND(s.ACC / NULLIF(s.N1, 0), 6),
       ROUND(s.REN1, 6), ROUND(s.REN2, 6), ROUND(s.P1, 6), ROUND(s.P2, 6), ROUND(s.P2 - s.P1, 6),
       ROUND(SQRT(s.P1 * (1 - s.P1) / NULLIF(s.N1, 0) + s.P2 * (1 - s.P2) / NULLIF(s.N2, 0)), 6), ROUND((s.P2 - s.P1) * s.N1),
       ROUND(s.NET1, 2), ROUND(s.NET2, 2), ROUND(s.NET1 - s.NET2, 2), ROUND(SQRT(s.V1 / NULLIF(s.N1, 0) + s.V2 / NULLIF(s.N2, 0)), 2),
       ROUND(s.DISC1, 2), ROUND(s.DISC2, 2), ROUND(s.GROSS1, 2), ROUND(s.GROSS2, 2), ROUND((s.NET1 - s.NET2) * s.N1, 2),
       s.EARLY_N, be.MONTHS,
       CASE WHEN be.LAST_NOT_POSITIVE IS NULL THEN 0 WHEN be.LAST_NOT_POSITIVE + 1 < be.MONTHS THEN be.LAST_NOT_POSITIVE + 1 END,
       ROUND(be.CUM_END, 2)
FROM s LEFT JOIN be ON be.G_CODE = s.G_CODE;
