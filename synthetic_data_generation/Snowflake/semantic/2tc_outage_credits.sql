-- =============================================================================
-- Semantic layer: outage credits under 24 hours (SV_SERVICE_QUALITY)
-- The law credits a service down for more than 24 hours in a month, on the next bill, unasked (Lei
-- 16/2022, art. 129.º), and SnowTelco does. A customer down for 12 to 24 hours gets nothing, and a few
-- of them contest the next bill for it; some of those go on to the complaints book. Should we credit
-- the 12 to 24 hours too, unasked, or keep a goodwill credit for the customers who contest?
--   FCT_SHORT_OUTAGE        one row per customer and month with 12 to 24 hours without fixed service,
--                           traced on the fibre plant: the cables cut, the hours, the monthly fees of
--                           the month, the credit the law's formula would give them, whether there is a
--                           next bill to put it on, and the contestation and complaint that followed.
--   FCT_SHORT_OUTAGE_POLICY by month: the customer-months, what crediting all of them unasked would
--                           cost against what a goodwill credit on the contestations costs, and the
--                           complaints each avoids.
-- Fixed service only: the customers behind a cut cable are traced on the plant as in
-- 2b_incidents.sql (its termination boxes, or every box of a cut feeder's cabinet, then the routers on
-- them at the time of the cut). Mobile customers are left out: SID records the mobile lines each radio
-- outage hit (since data release V5), but not how long each of them was without service, as a line
-- falls back on neighbouring sites; and most of those customers are prepaid, with no bill to credit.
-- The credit is the law's formula on 12 to 24 hours: the month's monthly fees (the RS-MENS lines of its
-- bill) times the share of the month without service.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_SHORT_OUTAGE: one row per customer and month with 12 to 24 hours without fixed service.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SHORT_OUTAGE (
    CUSTOMER_ID         NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    MONTH_START         DATE         NOT NULL COMMENT 'Month without service',
    PROBLEMS            NUMBER(4,0)  NOT NULL COMMENT 'Network problems (cut cables) behind it',
    EVENT               VARCHAR      COMMENT 'The storm or fire behind the longest of them',
    HOURS_DOWN          NUMBER(6,2)  NOT NULL COMMENT 'Hours without fixed service in the month, more than 12 and up to 24',
    MONTHLY_FEES_EUR    NUMBER(10,2) COMMENT 'The month''s monthly fees on the customer''s bill, EUR before VAT',
    CREDIT_EUR          NUMBER(10,2) COMMENT 'The credit the law''s formula gives those hours: the fees times the share of the month down',
    HAS_NEXT_BILL       BOOLEAN      NOT NULL COMMENT 'The customer has a bill for the next month to put a credit on',
    IS_CONTESTED        BOOLEAN      NOT NULL COMMENT 'The customer contested the next bill for not crediting the outage',
    DISPUTE_ID          NUMBER(38,0) COMMENT 'That contestation (FCT_DISPUTE)',
    HAS_GOODWILL        BOOLEAN      NOT NULL COMMENT 'The contestation was rejected with a goodwill credit',
    IS_ESCALATED        BOOLEAN      NOT NULL COMMENT 'It was taken to the complaints book',
    CONSTRAINT PK_FCT_SHORT_OUTAGE PRIMARY KEY (CUSTOMER_ID, MONTH_START) RELY
) COMMENT = 'Outage credits under 24 hours: each customer-month with 12 to 24 hours without fixed service, the credit it would get and the contestation that followed'
AS
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE) AS DATA_END, MIN(MONTH_START) AS FIRST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), box_down AS (
    -- the termination boxes a cut takes down, with when it was cut and repaired
    SELECT DISTINCT cc.PROBLEM_ID, cc.EVENT, IFF(cc.CABLE_KIND = 'Distribuição', fc.TERMINATION_BOX_CODE, d.TERMINATION_BOX_CODE) AS BOX_CODE, cc.CUT_TS,
           COALESCE(cc.REPAIRED_TS, DATEADD(day, 1, cal.DATA_END)::TIMESTAMP_NTZ) AS BACK_TS
    FROM SID_ANALYTICS.SEMANTIC.FCT_CABLE_CUT cc CROSS JOIN cal
    JOIN SID_ANALYTICS.SEMANTIC.FCT_FIBRE_CABLE fc ON fc.CABLE_ID = cc.CABLE_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_FIBRE_CABLE d
      ON cc.CABLE_KIND = 'Alimentação' AND d.CABLE_KIND = 'Distribuição' AND d.CABINET_CODE = fc.CABINET_CODE
), traced AS (
    -- each customer behind a problem, from its first cut to its last repair
    SELECT b.PROBLEM_ID, ANY_VALUE(b.EVENT) AS EVENT, dv.CUSTOMER_ID, MIN(b.CUT_TS) AS FROM_TS, MAX(b.BACK_TS) AS TO_TS
    FROM box_down b
    JOIN SID_ANALYTICS.COMMON.ROOT_ENTITY re ON re.ID = b.BOX_CODE
    JOIN SID_CORE.RESOURCE.RESOURCE_RELATIONSHIP rr
      ON rr.TYPE = 'Ligado à caixa de terminação' AND rr.RESOURCE2_ID = re.ROOT_ENTITY_ID
     AND rr.VALID_FOR_START_DATE_TIME <= b.CUT_TS AND (rr.VALID_FOR_END_DATE_TIME IS NULL OR rr.VALID_FOR_END_DATE_TIME > b.CUT_TS)
    JOIN SID_ANALYTICS.SEMANTIC.FCT_DEVICE dv ON dv.DEVICE_ID = rr.RESOURCE_ID
    WHERE dv.CUSTOMER_ID IS NOT NULL
    GROUP BY b.PROBLEM_ID, dv.CUSTOMER_ID
), by_month AS (
    -- the minutes of each customer's outage in each month it spans
    SELECT t.CUSTOMER_ID, m.MONTH_START, t.PROBLEM_ID, t.EVENT,
           DATEDIFF(minute, GREATEST(t.FROM_TS, m.MONTH_START::TIMESTAMP_NTZ), LEAST(t.TO_TS, DATEADD(month, 1, m.MONTH_START)::TIMESTAMP_NTZ)) AS MINUTES
    FROM traced t
    JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH m ON m.MONTH_START < t.TO_TS AND DATEADD(month, 1, m.MONTH_START) > t.FROM_TS
), cm AS (
    SELECT CUSTOMER_ID, MONTH_START, COUNT(DISTINCT PROBLEM_ID) AS PROBLEMS, MAX_BY(EVENT, MINUTES) AS EVENT, SUM(MINUTES) AS MINUTES
    FROM by_month GROUP BY 1, 2
    HAVING SUM(MINUTES) > 720 AND SUM(MINUTES) <= 1440
), fees AS (
    SELECT b.CUSTOMER_ID, b.BILL_MONTH, SUM(IFF(b.LINE_TYPE_CODE = 'RS-MENS' AND NOT b.IS_CREDIT_NOTE, b.AMOUNT_EUR, 0)) AS FEES
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE b
    WHERE NOT b.IS_VAT AND b.CUSTOMER_ID IN (SELECT CUSTOMER_ID FROM cm)
    GROUP BY 1, 2
), disp AS (
    SELECT CUSTOMER_ID, BILL_MONTH, MIN_BY(DISPUTE_ID, OPENED_TS) AS DISPUTE_ID, BOOLOR_AGG(HAS_GOODWILL) AS GW, BOOLOR_AGG(IS_ESCALATED) AS ESC
    FROM SID_ANALYTICS.SEMANTIC.FCT_DISPUTE WHERE KIND_CODE = 'CREDITO_AVARIA' GROUP BY 1, 2
)
SELECT cm.CUSTOMER_ID, cm.MONTH_START, cm.PROBLEMS, cm.EVENT, ROUND(cm.MINUTES / 60, 2), f.FEES,
       ROUND(f.FEES * cm.MINUTES / (1440 * DAY(LAST_DAY(cm.MONTH_START))), 2),
       nb.CUSTOMER_ID IS NOT NULL, d.DISPUTE_ID IS NOT NULL, d.DISPUTE_ID, COALESCE(d.GW, FALSE), COALESCE(d.ESC, FALSE)
FROM cm CROSS JOIN cal
LEFT JOIN fees f ON f.CUSTOMER_ID = cm.CUSTOMER_ID AND f.BILL_MONTH = cm.MONTH_START
LEFT JOIN fees nb ON nb.CUSTOMER_ID = cm.CUSTOMER_ID AND nb.BILL_MONTH = DATEADD(month, 1, cm.MONTH_START)
LEFT JOIN disp d ON d.CUSTOMER_ID = cm.CUSTOMER_ID AND d.BILL_MONTH = DATEADD(month, 1, cm.MONTH_START)
WHERE cm.MONTH_START >= cal.FIRST_MONTH;

-- -----------------------------------------------------------------------------
-- FCT_SHORT_OUTAGE_POLICY: by month, crediting 12 to 24 hours unasked against a goodwill credit on
-- the contestations.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SHORT_OUTAGE_POLICY (
    MONTH_START         DATE         NOT NULL COMMENT 'Month without service',
    CUSTOMER_MONTHS     NUMBER(9,0)  NOT NULL COMMENT 'Customers with 12 to 24 hours without fixed service in the month',
    CREDITABLE          NUMBER(9,0)  NOT NULL COMMENT 'Of them, with a next bill to put a credit on',
    UNASKED_CREDIT_EUR  NUMBER(12,2) NOT NULL COMMENT 'What crediting all of those unasked would cost, EUR before VAT',
    CONTESTED           NUMBER(9,0)  NOT NULL COMMENT 'Customers who contested the next bill for it',
    CONTESTED_REJECTED  NUMBER(9,0)  NOT NULL COMMENT 'Of the contestations, rejected without a goodwill credit',
    ESCALATED           NUMBER(9,0)  NOT NULL COMMENT 'Contestations taken to the complaints book',
    GOODWILL_EUR        NUMBER(12,2) NOT NULL COMMENT 'What a goodwill credit on every rejected contestation would cost (the goodwill policy, 2sb)',
    GOODWILL_AVOIDED    NUMBER(9,2)  NOT NULL COMMENT 'Complaints that goodwill would avoid, at the rates the goodwill experiment measured',
    CONSTRAINT PK_FCT_SHORT_OUTAGE_POLICY PRIMARY KEY (MONTH_START) RELY
) COMMENT = 'Outage credits under 24 hours: by month, what crediting 12 to 24 hours unasked would cost against a goodwill credit on the contestations'
AS
WITH o AS (
    SELECT MONTH_START, COUNT(*) AS N, COUNT_IF(HAS_NEXT_BILL) AS CREDITABLE, SUM(IFF(HAS_NEXT_BILL, COALESCE(CREDIT_EUR, 0), 0)) AS CREDIT,
           COUNT_IF(IS_CONTESTED) AS CONTESTED, COUNT_IF(IS_ESCALATED) AS ESCALATED
    FROM SID_ANALYTICS.SEMANTIC.FCT_SHORT_OUTAGE GROUP BY 1
), g AS (
    -- the goodwill policy books a contestation by the month it was opened; the outage is one or two months before
    SELECT d.BILL_MONTH, COUNT_IF(d.OUTCOME = 'Improcedente' AND NOT d.HAS_GOODWILL) AS REJECTED
    FROM SID_ANALYTICS.SEMANTIC.FCT_DISPUTE d WHERE d.KIND_CODE = 'CREDITO_AVARIA' GROUP BY 1
), rate AS (
    SELECT SUM(POLICY_GOODWILL_EUR) / NULLIF(SUM(POLICY_CANDIDATES), 0) AS EUR_EACH, SUM(GOODWILL_COMPLAINTS_AVOIDED) / NULLIF(SUM(POLICY_CANDIDATES), 0) AS AVOIDED_EACH
    FROM SID_ANALYTICS.SEMANTIC.FCT_GOODWILL_POLICY WHERE KIND_CODE = 'CREDITO_AVARIA'
)
SELECT o.MONTH_START, o.N, o.CREDITABLE, ROUND(o.CREDIT, 2), o.CONTESTED, COALESCE(g.REJECTED, 0), o.ESCALATED,
       ROUND(COALESCE(g.REJECTED, 0) * r.EUR_EACH, 2), ROUND(COALESCE(g.REJECTED, 0) * r.AVOIDED_EACH, 2)
FROM o CROSS JOIN rate r
LEFT JOIN g ON g.BILL_MONTH = DATEADD(month, 1, o.MONTH_START);
