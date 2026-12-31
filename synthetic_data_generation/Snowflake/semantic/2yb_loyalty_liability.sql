-- =============================================================================
-- Semantic layer: loyalty points liability (SV_FINANCE)
-- Snow Pontos never expire but are cancelled when a customer leaves, and many members never redeem: so
-- only part of the points outstanding will ever cost us anything. The accounts should carry the points
-- expected to be redeemed at their value, not the whole balance at face value (IFRS 15, B39 to B43,
-- breakage). How much of today's balance will be redeemed, and by whom?
--   FCT_LOYALTY_POINTS_MONTH  by month: members, points earned, redeemed and cancelled, the balance at the
--                             month end and its face value.
--   FCT_LOYALTY_MEMBER        one row per member at the end of the data: points earned, redeemed and held,
--                             what the member's history says they will redeem of them, and its value.
-- Each member who has redeemed redeems up to a share of all they earn, in steps of 1,000 points: the share
-- is estimated from their last redemption, (points redeemed + 500) / points earned by then. A member who
-- has not redeemed in 14 months or more is taken never to redeem. A newer member who has not redeemed yet
-- is expected to redeem with the chance and the average share of the members who have been in 14 months
-- or more. Breakage is the share of the balance not expected to be redeemed. A point is worth what a
-- redemption gives for it.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_LOYALTY_POINTS_MONTH: by month, the points earned, redeemed, cancelled and held.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_POINTS_MONTH (
    MONTH_START         DATE         NOT NULL COMMENT 'Month',
    MEMBERS             NUMBER(9,0)  NOT NULL COMMENT 'Members at the month end',
    POINTS_EARNED       NUMBER(16,0) NOT NULL COMMENT 'Points earned in the month; the first month includes the balance carried into the data',
    POINTS_REDEEMED     NUMBER(16,0) NOT NULL COMMENT 'Points redeemed',
    POINTS_CANCELLED    NUMBER(16,0) NOT NULL COMMENT 'Points cancelled when members left',
    BALANCE_POINTS      NUMBER(16,0) NOT NULL COMMENT 'Points held at the month end',
    EUR_PER_POINT       NUMBER(10,6) NOT NULL COMMENT 'What a redemption gives for a point, EUR',
    BALANCE_FACE_EUR    NUMBER(14,2) NOT NULL COMMENT 'The balance at face value, EUR',
    REDEEMED_EUR        NUMBER(14,2) NOT NULL COMMENT 'The points redeemed, EUR',
    CANCELLED_EUR       NUMBER(14,2) NOT NULL COMMENT 'The points cancelled, EUR',
    CONSTRAINT PK_FCT_LOYALTY_POINTS_MONTH PRIMARY KEY (MONTH_START) RELY
) COMMENT = 'Loyalty points: by month, the points earned, redeemed, cancelled and held, and their value'
AS
WITH v AS (
    SELECT SUM(VALUE_EUR) / NULLIF(SUM(POINTS), 0) AS EUR FROM SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_MOVEMENT WHERE MOVEMENT_TYPE = 'Resgate' AND VALUE_EUR IS NOT NULL
)
SELECT m.MONTH_START, COUNT_IF(m.IS_MEMBER_AT_END), SUM(m.POINTS_EARNED), SUM(m.POINTS_REDEEMED), SUM(m.POINTS_CANCELLED), SUM(m.BALANCE_AT_END),
       ROUND(ANY_VALUE(v.EUR), 6), ROUND(SUM(m.BALANCE_AT_END) * ANY_VALUE(v.EUR), 2), ROUND(SUM(m.POINTS_REDEEMED) * ANY_VALUE(v.EUR), 2),
       ROUND(SUM(m.POINTS_CANCELLED) * ANY_VALUE(v.EUR), 2)
FROM SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_MONTH m CROSS JOIN v
GROUP BY m.MONTH_START;

-- -----------------------------------------------------------------------------
-- FCT_LOYALTY_MEMBER: one row per member at the end of the data.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_MEMBER (
    CUSTOMER_ID         NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    LOYALTY_ACCOUNT_ID  NUMBER(38,0) COMMENT 'Snow Pontos account',
    TIER                VARCHAR      COMMENT 'Bronze, Prata or Ouro',
    MONTHS_AS_MEMBER    NUMBER(4,0)  NOT NULL COMMENT 'Months a member in the data',
    POINTS_EARNED       NUMBER(14,0) NOT NULL COMMENT 'Points earned to date, the balance carried into the data included',
    POINTS_REDEEMED     NUMBER(14,0) NOT NULL COMMENT 'Points redeemed in the data',
    BALANCE_POINTS      NUMBER(14,0) NOT NULL COMMENT 'Points held at the end of the data',
    LAST_REDEMPTION     DATE         COMMENT 'Month of the last redemption',
    MEMBER_CLASS        VARCHAR      NOT NULL COMMENT 'Resgata (has redeemed), Não resgata (no redemption in 14 months or more) or Recente (newer, no redemption yet)',
    REDEMPTION_SHARE    NUMBER(7,4)  COMMENT 'The share of all they earn the member is expected to redeem',
    TO_REDEEM_POINTS    NUMBER(14,0) NOT NULL COMMENT 'Points of the balance expected to be redeemed',
    BREAKAGE_POINTS     NUMBER(14,0) NOT NULL COMMENT 'Points of the balance not expected to be redeemed',
    LIABILITY_EUR       NUMBER(12,2) NOT NULL COMMENT 'The points expected to be redeemed, at what a redemption gives for them, EUR',
    FACE_VALUE_EUR      NUMBER(12,2) NOT NULL COMMENT 'The whole balance at face value, EUR',
    CONSTRAINT PK_FCT_LOYALTY_MEMBER PRIMARY KEY (CUSTOMER_ID) RELY
) COMMENT = 'Loyalty points liability: each member at the end of the data, the points they hold and what their history says they will redeem'
AS
WITH last_m AS (
    SELECT MAX(MONTH_START) AS M FROM SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_MONTH
), v AS (
    SELECT SUM(VALUE_EUR) / NULLIF(SUM(POINTS), 0) AS EUR FROM SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_MOVEMENT WHERE MOVEMENT_TYPE = 'Resgate' AND VALUE_EUR IS NOT NULL
), h AS (
    -- each member's months, with the points earned up to each
    SELECT l.CUSTOMER_ID, l.MONTH_START, l.LOYALTY_ACCOUNT_ID, l.TIER, l.IS_MEMBER_AT_END, l.POINTS_EARNED, l.POINTS_REDEEMED, l.BALANCE_AT_END,
           SUM(l.POINTS_EARNED) OVER (PARTITION BY l.CUSTOMER_ID ORDER BY l.MONTH_START ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS EARNED_TO,
           l.MONTH_START = lm.M AND l.IS_MEMBER_AT_END AS IS_NOW
    FROM SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_MONTH l CROSS JOIN last_m lm
), m AS (
    SELECT h.CUSTOMER_ID,
           MAX_BY(h.LOYALTY_ACCOUNT_ID, h.MONTH_START) AS ACCOUNT, MAX_BY(h.TIER, h.MONTH_START) AS TIER,
           COUNT_IF(h.IS_MEMBER_AT_END) AS MONTHS, SUM(h.POINTS_EARNED) AS EARNED, SUM(h.POINTS_REDEEMED) AS REDEEMED,
           MAX_BY(h.BALANCE_AT_END, h.MONTH_START) AS BALANCE, MAX(IFF(h.POINTS_REDEEMED > 0, h.MONTH_START, NULL)) AS LAST_RED,
           MAX_BY(h.EARNED_TO, IFF(h.POINTS_REDEEMED > 0, h.MONTH_START, NULL)) AS EARNED_AT_LAST_RED,
           BOOLOR_AGG(h.IS_NOW) AS IS_MEMBER_NOW
    FROM h GROUP BY h.CUSTOMER_ID
), s AS (
    SELECT m.*, IFF(m.LAST_RED IS NOT NULL, LEAST((m.REDEEMED + 500) / NULLIF(m.EARNED_AT_LAST_RED, 0), 1), NULL) AS SHARE_
    FROM m WHERE m.IS_MEMBER_NOW
), base AS (
    -- among members of 14 months or more, the chance of redeeming and the average share of those who do
    SELECT COUNT_IF(LAST_RED IS NOT NULL) / NULLIF(COUNT(*), 0) AS P_REDEEM, AVG(SHARE_) AS AVG_SHARE FROM s WHERE MONTHS >= 14
), e AS (
    SELECT s.*,
           CASE WHEN s.LAST_RED IS NOT NULL THEN 'Resgata' WHEN s.MONTHS >= 14 THEN 'Não resgata' ELSE 'Recente' END AS CLASS_,
           CASE WHEN s.LAST_RED IS NOT NULL THEN s.SHARE_ WHEN s.MONTHS >= 14 THEN 0 ELSE b.P_REDEEM * b.AVG_SHARE END AS EXP_SHARE
    FROM s CROSS JOIN base b
)
SELECT e.CUSTOMER_ID, e.ACCOUNT, e.TIER, e.MONTHS, e.EARNED, e.REDEEMED, e.BALANCE, e.LAST_RED, e.CLASS_, ROUND(e.EXP_SHARE, 4),
       ROUND(LEAST(GREATEST(e.EXP_SHARE * e.EARNED - e.REDEEMED, 0), e.BALANCE)),
       e.BALANCE - ROUND(LEAST(GREATEST(e.EXP_SHARE * e.EARNED - e.REDEEMED, 0), e.BALANCE)),
       ROUND(LEAST(GREATEST(e.EXP_SHARE * e.EARNED - e.REDEEMED, 0), e.BALANCE) * v.EUR, 2), ROUND(e.BALANCE * v.EUR, 2)
FROM e CROSS JOIN v;
