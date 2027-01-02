-- =============================================================================
-- Semantic layer: Floco scorecard (SV_MARKET_PLAN)
-- Is Floco, the digital brand without minimum terms launched on 3 February 2025, growing the group or
-- eating SnowTelco? A customer is on Floco while a Floco offering (DIM_OFFERING.BRAND) is their plan:
-- the customers who joined on Floco and the SnowTelco customers who moved their plan to it
-- (DIM_CUSTOMER.BRAND keeps the brand a customer joined on, so it misses the movers). SID shows
-- which operator a Floco customer's ported number came from, but not whether SnowTelco would have won
-- the customer anyway: a Floco sign-up SnowTelco would otherwise have made ports in from the same
-- operators, in the same mix, as one Floco won from the market. So the wins are estimated from
-- what SnowTelco's own sign-ups lost when Floco launched: before the launch, the residential mobile
-- and bundle sign-ups stood in a steady ratio to the prepaid ones, a segment Floco does not sell;
-- after it, the prepaid sign-ups times that ratio are what SnowTelco would have signed, the shortfall
-- is what Floco diverted, and Floco's other sign-ups are its wins from the market. The window before
-- the launch starts once the data's first sales have all gone live (the 99.9th percentile of the days
-- from order to service of the sign-ups with an installation), and is short and seasonal (late
-- October to January, Black Friday and Christmas in it), so the estimate carries its 95% interval:
-- standard errors from the four counts as Poisson counts. It assumes the segment mix of sign-ups
-- would have stayed as it was without Floco.
--   FCT_FLOCO_MONTH   one row per month and segment from the launch: the customers on Floco, those
--                     who joined on it and moved to it, its leavers and churn, its revenue per customer,
--                     and the same for the segment's SnowTelco customers.
--   FCT_FLOCO_WINS    one row per segment and a Total: the window, the sign-ups, what SnowTelco would
--                     have signed without Floco, the sign-ups Floco diverted from it, the wins from the
--                     market with their interval, and the movers with their revenue before and after.
--   FCT_FLOCO_DONOR   one row per operator: the Floco sign-ups whose ported number came from it, against
--                     SnowTelco's own sign-ups since the launch, and the market wins split the same way.
-- Floco has no minimum term and most SnowTelco bundles are in one, so its churn is compared mobile with
-- mobile (SnowTelco's mobile plans have none either). Graded in 90_checks.sql against the answer key
-- (SID_RAW.SYNTH.W_CUSTOMER.ACQ_SOURCE and WON_FROM, W_MAIN_CONTRACT): the wins from the market, the
-- diverted sign-ups and the operators the wins left. Amounts are EUR excluding VAT.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_FLOCO_MONTH: one row per month and segment, Floco against SnowTelco.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_FLOCO_MONTH (
    MONTH_START               DATE         NOT NULL COMMENT 'Month, from the one Floco launched in',
    SEGMENT_CODE              VARCHAR      NOT NULL COMMENT 'RES_MOBILE or RES_BUNDLE: the segments Floco sells to',
    FLOCO_CUSTOMERS_START     NUMBER(9,0)  NOT NULL COMMENT 'Customers on a Floco plan (a Floco offering, DIM_OFFERING.BRAND) on the last day of the previous month, the movers from SnowTelco plans included',
    FLOCO_CUSTOMERS_END       NUMBER(9,0)  NOT NULL COMMENT 'Customers on a Floco plan on the snapshot date',
    FLOCO_SIGN_UPS            NUMBER(9,0)  NOT NULL COMMENT 'New customers who joined on Floco in the month (DIM_CUSTOMER.BRAND)',
    MOVERS_IN                 NUMBER(9,0)  NOT NULL COMMENT 'SnowTelco customers whose plan ended in the month by a move to Floco (Migração para Floco) and who then had a Floco plan',
    FLOCO_LEAVERS             NUMBER(9,0)  NOT NULL COMMENT 'Of the customers on a Floco plan at the start, those who left in the month',
    FLOCO_CHURN               NUMBER(8,6)  COMMENT 'Leavers over customers at the start (a decimal); NULL in the launch month',
    FLOCO_FULL_MONTH          NUMBER(9,0)  NOT NULL COMMENT 'Customers on a Floco plan at the start who were customers the whole month',
    FLOCO_REVENUE_EUR         NUMBER(14,2) COMMENT 'Their billed revenue and top-ups; NULL for the partial last month, not billed yet',
    FLOCO_ARPU_EUR            NUMBER(8,2)  COMMENT 'Revenue per such customer; NULL for the partial last month',
    SNOWTELCO_CUSTOMERS_START NUMBER(9,0)  NOT NULL COMMENT 'Customers of the segment not on a Floco plan at the start',
    SNOWTELCO_LEAVERS         NUMBER(9,0)  NOT NULL COMMENT 'Of them, those who left in the month',
    SNOWTELCO_CHURN           NUMBER(8,6)  COMMENT 'Leavers over customers at the start',
    SNOWTELCO_FULL_MONTH      NUMBER(9,0)  NOT NULL COMMENT 'Customers not on a Floco plan at the start who were customers the whole month',
    SNOWTELCO_REVENUE_EUR     NUMBER(14,2) COMMENT 'Their billed revenue and top-ups; NULL for the partial last month',
    SNOWTELCO_ARPU_EUR        NUMBER(8,2)  COMMENT 'Revenue per such customer; NULL for the partial last month',
    IS_COMPLETE               BOOLEAN      NOT NULL COMMENT 'FALSE for the data''s partial last month',
    CONSTRAINT PK_FCT_FLOCO_MONTH PRIMARY KEY (MONTH_START, SEGMENT_CODE) RELY
) COMMENT = 'Floco scorecard: by month and segment, the customers on a Floco plan (movers from SnowTelco included), its sign-ups, movers, leavers, churn and revenue per customer, against the segment''s SnowTelco customers'
AS
WITH launch AS (
    SELECT MIN(LAUNCH_DATE) AS D FROM SID_ANALYTICS.SEMANTIC.DIM_OFFERING WHERE BRAND = 'Floco'
), fs AS (
    -- each month's customers with a Floco plan, at its start and at its end
    SELECT s.MONTH_START, s.CUSTOMER_ID, BOOLOR_AGG(s.IS_ACTIVE_AT_START) AS AT_START, BOOLOR_AGG(s.IS_ACTIVE_AT_END) AS AT_END
    FROM SID_ANALYTICS.SEMANTIC.FCT_SUBSCRIPTION_MONTH s
    JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING o ON o.OFFERING_ID = s.OFFERING_ID AND o.BRAND = 'Floco'
    GROUP BY 1, 2
), mv AS (
    -- each move of a SnowTelco plan to Floco by a customer who then had a Floco plan, in the month it ended
    SELECT s.MONTH_START, s.CUSTOMER_ID
    FROM SID_ANALYTICS.SEMANTIC.FCT_SUBSCRIPTION_MONTH s
    WHERE s.IS_DISCONNECT AND s.DISCONNECT_REASON = 'Migração para Floco'
      AND s.CUSTOMER_ID IN (SELECT CUSTOMER_ID FROM fs)
    QUALIFY ROW_NUMBER() OVER (PARTITION BY s.CUSTOMER_ID ORDER BY s.MONTH_START) = 1
), cm AS (
    SELECT m.MONTH_START, d.SEGMENT_CODE, m.IS_ACTIVE_AT_START, m.IS_ACTIVE_AT_END, m.IS_CHURNED,
           COALESCE(fs.AT_START, FALSE) AS FLOCO_AT_START, COALESCE(fs.AT_END, FALSE) AS FLOCO_AT_END,
           COALESCE(r.BILLED_NET_EUR, 0) + COALESCE(r.TOPUP_NET_EUR, 0) AS REVENUE
    FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH m
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER d ON d.CUSTOMER_ID = m.CUSTOMER_ID AND d.SEGMENT_CODE IN ('RES_MOBILE', 'RES_BUNDLE')
    LEFT JOIN fs ON fs.MONTH_START = m.MONTH_START AND fs.CUSTOMER_ID = m.CUSTOMER_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_REVENUE_MONTH r ON r.MONTH_START = m.MONTH_START AND r.CUSTOMER_ID = m.CUSTOMER_ID
    WHERE m.MONTH_START >= (SELECT DATE_TRUNC(month, D) FROM launch)
), a AS (
    SELECT MONTH_START, SEGMENT_CODE,
           COUNT_IF(FLOCO_AT_START AND IS_ACTIVE_AT_START) AS FL_START,
           COUNT_IF(FLOCO_AT_END AND IS_ACTIVE_AT_END) AS FL_END,
           COUNT_IF(FLOCO_AT_START AND IS_ACTIVE_AT_START AND IS_CHURNED) AS FL_LEFT,
           COUNT_IF(FLOCO_AT_START AND IS_ACTIVE_AT_START AND IS_ACTIVE_AT_END) AS FL_FULL,
           SUM(IFF(FLOCO_AT_START AND IS_ACTIVE_AT_START AND IS_ACTIVE_AT_END, REVENUE, 0)) AS FL_REV,
           COUNT_IF(NOT FLOCO_AT_START AND IS_ACTIVE_AT_START) AS ST_START,
           COUNT_IF(NOT FLOCO_AT_START AND IS_ACTIVE_AT_START AND IS_CHURNED) AS ST_LEFT,
           COUNT_IF(NOT FLOCO_AT_START AND IS_ACTIVE_AT_START AND IS_ACTIVE_AT_END) AS ST_FULL,
           SUM(IFF(NOT FLOCO_AT_START AND IS_ACTIVE_AT_START AND IS_ACTIVE_AT_END, REVENUE, 0)) AS ST_REV
    FROM cm
    GROUP BY 1, 2
), su AS (
    SELECT DATE_TRUNC(month, CUSTOMER_SINCE) AS MONTH_START, SEGMENT_CODE, COUNT(*) AS N
    FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER WHERE BRAND = 'Floco'
    GROUP BY 1, 2
), mi AS (
    SELECT mv.MONTH_START, d.SEGMENT_CODE, COUNT(*) AS N
    FROM mv JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER d ON d.CUSTOMER_ID = mv.CUSTOMER_ID
    GROUP BY 1, 2
)
SELECT a.MONTH_START, a.SEGMENT_CODE, a.FL_START, a.FL_END, COALESCE(su.N, 0), COALESCE(mi.N, 0), a.FL_LEFT,
       ROUND(a.FL_LEFT / NULLIF(a.FL_START, 0), 6), a.FL_FULL,
       IFF(dm.IS_COMPLETE, ROUND(a.FL_REV, 2), NULL), IFF(dm.IS_COMPLETE, ROUND(a.FL_REV / NULLIF(a.FL_FULL, 0), 2), NULL),
       a.ST_START, a.ST_LEFT, ROUND(a.ST_LEFT / NULLIF(a.ST_START, 0), 6), a.ST_FULL,
       IFF(dm.IS_COMPLETE, ROUND(a.ST_REV, 2), NULL), IFF(dm.IS_COMPLETE, ROUND(a.ST_REV / NULLIF(a.ST_FULL, 0), 2), NULL),
       dm.IS_COMPLETE
FROM a
JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH dm ON dm.MONTH_START = a.MONTH_START
LEFT JOIN su ON su.MONTH_START = a.MONTH_START AND su.SEGMENT_CODE = a.SEGMENT_CODE
LEFT JOIN mi ON mi.MONTH_START = a.MONTH_START AND mi.SEGMENT_CODE = a.SEGMENT_CODE;

-- -----------------------------------------------------------------------------
-- FCT_FLOCO_WINS: one row per segment and a Total, the wins from the market and the diverted sales.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_FLOCO_WINS (
    SEGMENT_CODE             VARCHAR      NOT NULL COMMENT 'RES_MOBILE, RES_BUNDLE or Total (never add the Total to the segments)',
    LAUNCH_DATE              DATE         NOT NULL COMMENT 'Floco''s launch: the first day its offerings were on sale (DIM_OFFERING.LAUNCH_DATE)',
    WINDOW_FROM              DATE         NOT NULL COMMENT 'First day of the window before the launch: the data''s first day plus the 99.9th percentile of the days from order to service of the sign-ups with an installation, once the first sales have all gone live',
    WINDOW_TO                DATE         NOT NULL COMMENT 'Last day before the launch',
    PRE_SIGN_UPS             NUMBER(9,0)  NOT NULL COMMENT 'New customers of the segment whose service started in the window (all SnowTelco)',
    PRE_PREPAID              NUMBER(9,0)  NOT NULL COMMENT 'New prepaid customers in the same days: the yardstick, a segment Floco does not sell',
    POST_PREPAID             NUMBER(9,0)  NOT NULL COMMENT 'New prepaid customers from the launch to the end of the data',
    SNOWTELCO_SIGN_UPS       NUMBER(9,0)  NOT NULL COMMENT 'New SnowTelco customers of the segment from the launch',
    EXPECTED_WITHOUT_FLOCO   NUMBER(10,1) NOT NULL COMMENT 'What SnowTelco would have signed up without Floco: the new prepaid customers since the launch times the segment''s ratio to them in the window',
    DIVERTED                 NUMBER(10,1) NOT NULL COMMENT 'Floco sign-ups SnowTelco would have made itself: the expected less SnowTelco''s actual sign-ups (cannibalised)',
    DIVERSION_SHARE          NUMBER(7,5)  NOT NULL COMMENT 'The diverted over the expected: the share of SnowTelco''s would-be sign-ups Floco took',
    FLOCO_SIGN_UPS           NUMBER(9,0)  NOT NULL COMMENT 'New customers who joined on Floco (DIM_CUSTOMER.BRAND)',
    MARKET_WINS              NUMBER(10,1) NOT NULL COMMENT 'Floco sign-ups less the diverted: the customers Floco won from other operators',
    MARKET_WINS_SE           NUMBER(10,1) NOT NULL COMMENT 'Standard error of the market wins, and of the diverted, from the window''s and the later sign-ups of the segment and of prepaid as Poisson counts (the Total adds the segments'' errors, the prepaid counts they share counted once)',
    MARKET_WINS_LOW          NUMBER(10,1) NOT NULL COMMENT '95% interval, low: the wins less 1.96 standard errors',
    MARKET_WINS_HIGH         NUMBER(10,1) NOT NULL COMMENT '95% interval, high',
    MARKET_WIN_SHARE         NUMBER(7,5)  NOT NULL COMMENT 'Market wins over Floco sign-ups',
    MOVERS                   NUMBER(9,0)  NOT NULL COMMENT 'SnowTelco customers of the segment who moved their own plan to Floco and then had a Floco plan',
    MOVER_REVENUE_BEFORE_EUR NUMBER(8,2)  COMMENT 'Movers'' average monthly billed revenue and top-ups in the three months before the month of the move (complete months, customers the whole month)',
    MOVER_REVENUE_AFTER_EUR  NUMBER(8,2)  COMMENT 'The same in the second to fourth months after it',
    CONSTRAINT PK_FCT_FLOCO_WINS PRIMARY KEY (SEGMENT_CODE) RELY
) COMMENT = 'Floco scorecard: Floco''s sign-ups split into the customers won from other operators and those diverted from SnowTelco, estimated from SnowTelco''s sign-ups against prepaid ones before and after the launch, with a 95% interval; and the SnowTelco customers who moved to Floco'
AS
WITH launch AS (
    SELECT MIN(LAUNCH_DATE) AS D FROM SID_ANALYTICS.SEMANTIC.DIM_OFFERING WHERE BRAND = 'Floco'
), lead AS (
    -- the days from order to service that 99.9% of the sign-ups with an installation took at most
    SELECT CEIL(PERCENTILE_CONT(0.999) WITHIN GROUP (ORDER BY LEAD_DAYS))::INT AS DAYS
    FROM SID_ANALYTICS.SEMANTIC.FCT_ORDER WHERE ORDER_TYPE = 'Adesão' AND NEEDS_INSTALLATION
), w AS (
    SELECT launch.D AS LAUNCH_DATE, DATEADD(day, lead.DAYS, MIN(m.MONTH_START)) AS WINDOW_FROM, DATEADD(day, -1, launch.D) AS WINDOW_TO
    FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH m
    CROSS JOIN launch
    CROSS JOIN lead
    GROUP BY launch.D, lead.DAYS
), s AS (
    SELECT c.SEGMENT_CODE, c.BRAND, c.CUSTOMER_SINCE < w.LAUNCH_DATE AS IS_PRE
    FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c
    CROSS JOIN w
    WHERE c.CUSTOMER_SINCE >= w.WINDOW_FROM AND c.SEGMENT_CODE IN ('RES_MOBILE', 'RES_BUNDLE', 'RES_PREPAID')
), p AS (
    SELECT COUNT_IF(IS_PRE AND SEGMENT_CODE = 'RES_PREPAID') AS P_PRE, COUNT_IF(NOT IS_PRE AND SEGMENT_CODE = 'RES_PREPAID') AS P_POST FROM s
), g AS (
    SELECT SEGMENT_CODE, COUNT_IF(IS_PRE) AS A_PRE, COUNT_IF(NOT IS_PRE AND BRAND = 'SnowTelco') AS ST_POST, COUNT_IF(NOT IS_PRE AND BRAND = 'Floco') AS FLOCO
    FROM s WHERE SEGMENT_CODE <> 'RES_PREPAID'
    GROUP BY 1
), e AS (
    SELECT g.*, p.P_PRE, p.P_POST, p.P_POST * g.A_PRE::FLOAT / p.P_PRE AS EXPECTED FROM g CROSS JOIN p
), t AS (
    SELECT SEGMENT_CODE, A_PRE, P_PRE, P_POST, ST_POST, FLOCO, EXPECTED,
           EXPECTED * SQRT(1 / A_PRE::FLOAT + 1 / EXPECTED + 1 / P_PRE::FLOAT + 1 / P_POST::FLOAT) AS SE
    FROM e
    UNION ALL
    SELECT 'Total', SUM(A_PRE), ANY_VALUE(P_PRE), ANY_VALUE(P_POST), SUM(ST_POST), SUM(FLOCO), SUM(EXPECTED),
           SQRT(SUM(EXPECTED * EXPECTED * (1 / A_PRE::FLOAT + 1 / EXPECTED)) + POWER(SUM(EXPECTED), 2) * (1 / ANY_VALUE(P_PRE)::FLOAT + 1 / ANY_VALUE(P_POST)::FLOAT))
    FROM e
), fl AS (
    SELECT DISTINCT s.CUSTOMER_ID
    FROM SID_ANALYTICS.SEMANTIC.FCT_SUBSCRIPTION_MONTH s
    JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING o ON o.OFFERING_ID = s.OFFERING_ID AND o.BRAND = 'Floco'
), mv AS (
    -- each move of a SnowTelco plan to Floco by a customer who then had a Floco plan
    SELECT s.CUSTOMER_ID, d.SEGMENT_CODE, MIN(s.MONTH_START) AS MOVE_MONTH
    FROM SID_ANALYTICS.SEMANTIC.FCT_SUBSCRIPTION_MONTH s
    JOIN fl ON fl.CUSTOMER_ID = s.CUSTOMER_ID
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER d ON d.CUSTOMER_ID = s.CUSTOMER_ID
    WHERE s.IS_DISCONNECT AND s.DISCONNECT_REASON = 'Migração para Floco'
    GROUP BY 1, 2
), mr AS (
    SELECT mv.SEGMENT_CODE, mv.CUSTOMER_ID,
           AVG(IFF(DATEDIFF(month, mv.MOVE_MONTH, r.MONTH_START) BETWEEN -3 AND -1, COALESCE(r.BILLED_NET_EUR, 0) + COALESCE(r.TOPUP_NET_EUR, 0), NULL)) AS BEFORE_EUR,
           AVG(IFF(DATEDIFF(month, mv.MOVE_MONTH, r.MONTH_START) BETWEEN 2 AND 4, COALESCE(r.BILLED_NET_EUR, 0) + COALESCE(r.TOPUP_NET_EUR, 0), NULL)) AS AFTER_EUR
    FROM mv
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_REVENUE_MONTH r
      ON r.CUSTOMER_ID = mv.CUSTOMER_ID AND r.IS_ACTIVE_AT_START AND r.IS_ACTIVE_AT_END
     AND r.MONTH_START BETWEEN DATEADD(month, -3, mv.MOVE_MONTH) AND DATEADD(month, 4, mv.MOVE_MONTH)
     AND r.MONTH_START IN (SELECT MONTH_START FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH WHERE IS_COMPLETE)
    GROUP BY 1, 2
), ms AS (
    SELECT SEGMENT_CODE, COUNT(*) AS MOVERS, AVG(BEFORE_EUR) AS BEFORE_EUR, AVG(AFTER_EUR) AS AFTER_EUR FROM mr GROUP BY 1
    UNION ALL
    SELECT 'Total', COUNT(*), AVG(BEFORE_EUR), AVG(AFTER_EUR) FROM mr
)
SELECT t.SEGMENT_CODE, w.LAUNCH_DATE, w.WINDOW_FROM, w.WINDOW_TO, t.A_PRE, t.P_PRE, t.P_POST, t.ST_POST,
       ROUND(t.EXPECTED, 1), ROUND(t.EXPECTED - t.ST_POST, 1), ROUND((t.EXPECTED - t.ST_POST) / t.EXPECTED, 5), t.FLOCO,
       ROUND(t.FLOCO - (t.EXPECTED - t.ST_POST), 1), ROUND(t.SE, 1),
       ROUND(t.FLOCO - (t.EXPECTED - t.ST_POST) - 1.96 * t.SE, 1), ROUND(t.FLOCO - (t.EXPECTED - t.ST_POST) + 1.96 * t.SE, 1),
       ROUND((t.FLOCO - (t.EXPECTED - t.ST_POST)) / t.FLOCO, 5),
       COALESCE(ms.MOVERS, 0), ROUND(ms.BEFORE_EUR, 2), ROUND(ms.AFTER_EUR, 2)
FROM t
CROSS JOIN w
LEFT JOIN ms ON ms.SEGMENT_CODE = t.SEGMENT_CODE;

-- -----------------------------------------------------------------------------
-- FCT_FLOCO_DONOR: one row per operator a ported number came from.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_FLOCO_DONOR (
    DONOR_OPERATOR     VARCHAR      NOT NULL COMMENT 'Operator the number came from (FCT_PORT, the donor of a port-in): MEO, NOS, Vodafone, DIGI or Lycamobile',
    FLOCO_PORT_INS     NUMBER(9,0)  NOT NULL COMMENT 'Floco sign-ups whose first mobile number ported in came from it',
    FLOCO_SHARE        NUMBER(7,5)  NOT NULL COMMENT 'Its share of them (a decimal)',
    SNOWTELCO_PORT_INS NUMBER(9,0)  NOT NULL COMMENT 'SnowTelco''s own residential mobile and bundle sign-ups since Floco''s launch whose first mobile number came from it',
    SNOWTELCO_SHARE    NUMBER(7,5)  NOT NULL COMMENT 'Its share of them: the same mix as Floco''s, which is why a donor cannot tell a win from a diverted sale',
    MARKET_WINS        NUMBER(10,1) NOT NULL COMMENT 'Floco''s estimated wins from the market (FCT_FLOCO_WINS) split by the donors of its ported numbers',
    MARKET_WINS_LOW    NUMBER(10,1) NOT NULL COMMENT '95% interval, low: the Total''s interval split the same way',
    MARKET_WINS_HIGH   NUMBER(10,1) NOT NULL COMMENT '95% interval, high',
    CONSTRAINT PK_FCT_FLOCO_DONOR PRIMARY KEY (DONOR_OPERATOR) RELY
) COMMENT = 'Floco scorecard: the operators Floco''s ported numbers came from, against SnowTelco''s own sign-ups, and Floco''s estimated wins from the market split by them'
AS
WITH launch AS (
    SELECT MIN(LAUNCH_DATE) AS D FROM SID_ANALYTICS.SEMANTIC.DIM_OFFERING WHERE BRAND = 'Floco'
), p AS (
    -- each customer's first mobile number ported in
    SELECT CUSTOMER_ID, OTHER_OPERATOR
    FROM SID_ANALYTICS.SEMANTIC.FCT_PORT
    WHERE DIRECTION = 'Entrada' AND TELEPHONY_TYPE = 'Móvel'
    QUALIFY ROW_NUMBER() OVER (PARTITION BY CUSTOMER_ID ORDER BY PORT_DATE, PORT_REQUEST_ID) = 1
), x AS (
    SELECT p.OTHER_OPERATOR, COUNT_IF(d.BRAND = 'Floco') AS FL, COUNT_IF(d.BRAND = 'SnowTelco') AS ST
    FROM p
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER d
      ON d.CUSTOMER_ID = p.CUSTOMER_ID AND d.SEGMENT_CODE IN ('RES_MOBILE', 'RES_BUNDLE') AND d.CUSTOMER_SINCE >= (SELECT D FROM launch)
    GROUP BY 1
), sh AS (
    SELECT x.*, x.FL::FLOAT / SUM(x.FL) OVER () AS FL_SHARE, x.ST::FLOAT / SUM(x.ST) OVER () AS ST_SHARE FROM x
)
SELECT sh.OTHER_OPERATOR, sh.FL, ROUND(sh.FL_SHARE, 5), sh.ST, ROUND(sh.ST_SHARE, 5),
       ROUND(w.MARKET_WINS * sh.FL_SHARE, 1), ROUND(w.MARKET_WINS_LOW * sh.FL_SHARE, 1), ROUND(w.MARKET_WINS_HIGH * sh.FL_SHARE, 1)
FROM sh
CROSS JOIN (SELECT MARKET_WINS, MARKET_WINS_LOW, MARKET_WINS_HIGH FROM SID_ANALYTICS.SEMANTIC.FCT_FLOCO_WINS WHERE SEGMENT_CODE = 'Total') w;
