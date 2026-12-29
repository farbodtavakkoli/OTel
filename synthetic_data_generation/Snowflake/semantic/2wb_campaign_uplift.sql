-- =============================================================================
-- Semantic layer: campaign uplift (SV_MARKET_PLAN)
-- What each marketing campaign did to the customers it targeted. Before a campaign began, its
-- eligible customers were split at random (SID PartyProfile): the targets (ALV-n), contacted on a
-- channel they had consented to, and a control group (CTL-n), never contacted. Comparing every
-- target with every control measures what the campaign changed, the targets it never reached
-- included (a target gone before its contact day, without consent, or held back after an earlier
-- opt-out still counts, so the two groups stay alike). The campaign chose a target's channel and a
-- control has none, so channels are read through the marketing consents each customer held the day
-- before the campaign began: a customer who consented to one channel could be reached on it alone,
-- and one who consented to none was never contacted, a placebo whose uplift should be nil.
--   FCT_CAMPAIGN_ELIGIBLE      one row per campaign and eligible customer: the group, the consents,
--                              the contact, the response, the opt-out, the departure, the orders, and
--                              the revenue before and after.
--   FCT_CAMPAIGN_UPLIFT        one row per campaign and cut (all its customers, or one consent
--                              profile): targets against controls for the leavers by a fixed
--                              horizon (12 whole months after the campaign's first month, or the
--                              data's last complete month if sooner), the orders of the promoted
--                              offering and of anything from the first day to 45 days after the
--                              last (the longest a campaign lead in SID took to convert), and the
--                              revenue, adjusted for what each customer paid before; each with its
--                              95% interval (1.96 standard errors of the difference).
--   FCT_CAMPAIGN_UPLIFT_MONTH  one row per campaign and month after its first: the share of each
--                              group gone by then, to the end of the data.
-- Responses are not sales: no campaign's targets ordered its offering, or anything, more often than
-- its control group did, beyond the play of chance, so the campaign leads SV_SALES counts as
-- converted are orders the customers would have placed anyway. Only the two retention campaigns
-- changed anything: fewer of their targets left, most of all those reachable by phone alone. Revenue
-- moves only with the leavers, and its interval is to be read with care: in two campaigns it leaves
-- out zero though neither sold anything, the groups having been drawn a little apart in what they pay
-- (the targets of Regresso às aulas 2026 paid less than its controls in every month before it too).
-- Graded in 90_checks.sql against the answer key
-- (SID_RAW.SYNTH.W_CAMPAIGN_PLAN, W_CHURN_KEY, W_CHURN_RULE): the share left out of each campaign
-- and the change in leavers its targeting made. Amounts are EUR excluding VAT.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_CAMPAIGN_ELIGIBLE: one row per campaign and eligible customer.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_ELIGIBLE (
    CAMPAIGN_ID         NUMBER(38,0) NOT NULL COMMENT 'SID MarketingCampaign ID',
    CAMPAIGN_CODE       VARCHAR      NOT NULL COMMENT 'Campaign code, e.g. CMP-2024-02',
    CAMPAIGN_TYPE       VARCHAR      NOT NULL COMMENT 'Aquisição, Retenção, Upsell or Fidelização',
    CAMPAIGN_START      DATE         NOT NULL COMMENT 'First day of the campaign',
    CUSTOMER_ID         NUMBER(38,0) NOT NULL COMMENT 'Eligible customer (DIM_CUSTOMER), a customer on the first day',
    ARM                 VARCHAR      NOT NULL COMMENT 'Alvo (drawn as a target: PartyProfile ALV-n) or Controlo (left out at random and never contacted: CTL-n)',
    SEGMENT_CODE        VARCHAR      COMMENT 'RES_BUNDLE, RES_MOBILE, RES_PREPAID, SOHO, SME, CORP or PUB',
    CONSENT_PROFILE     VARCHAR      NOT NULL COMMENT 'Marketing consents at the end of the day before the campaign began: Nenhum, Só e-mail, Só SMS, Só telefone or Vários',
    IS_CONTACTED        BOOLEAN      NOT NULL COMMENT 'The campaign reached the customer (FCT_CAMPAIGN_CONTACT); never a control',
    CHANNEL             VARCHAR      COMMENT 'E-mail, SMS or Telemarketing; NULL when not contacted',
    CONTACT_DATE        DATE         COMMENT 'Day of the contact',
    IS_RESPONDED        BOOLEAN      NOT NULL COMMENT 'Responded to the contact',
    IS_OPTED_OUT        BOOLEAN      NOT NULL COMMENT 'Withdrew the channel''s consent in reply (FCT_CONSENT_CHANGE: Pedido de remoção após campanha N)',
    OPT_OUT_DATE        DATE         COMMENT 'Day the withdrawal took effect',
    IS_SUPPRESSED       BOOLEAN      NOT NULL COMMENT 'A target not contacted who had withdrawn a consent in reply to an earlier campaign before this one began: reach lost to an opt-out',
    LEFT_DATE           DATE         COMMENT 'Day the customer left (DIM_CUSTOMER.CUSTOMER_UNTIL); NULL while a customer',
    HORIZON_END         DATE         NOT NULL COMMENT 'Leavers are counted before this day: 12 whole months after the campaign''s first month, or the first day of the data''s partial last month if sooner',
    HAS_LEFT            BOOLEAN      NOT NULL COMMENT 'Left before HORIZON_END, for any reason',
    HAS_ORDERED_OFFER   BOOLEAN      NOT NULL COMMENT 'Ordered the promoted offering from the campaign''s first day to 45 days after its last',
    HAS_ORDERED         BOOLEAN      NOT NULL COMMENT 'Placed any order but a cancellation in the same days',
    REVENUE_BEFORE_EUR  NUMBER(10,2) NOT NULL COMMENT 'Average monthly billed revenue and top-ups over the up to three months of the data before the campaign''s first month',
    REVENUE_AFTER_EUR   NUMBER(12,2) NOT NULL COMMENT 'Billed revenue and top-ups over the whole months after the campaign''s first month, up to the horizon; nothing after leaving',
    CONSTRAINT PK_FCT_CAMPAIGN_ELIGIBLE PRIMARY KEY (CAMPAIGN_ID, CUSTOMER_ID) RELY
) COMMENT = 'Campaign uplift: each campaign''s eligible customers, target or control, with their consents, contact, response, opt-out, departure, orders and revenue'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH,
           COALESCE(MIN(IFF(NOT IS_COMPLETE, MONTH_START, NULL)), DATEADD(day, 1, MAX(SNAPSHOT_DATE))) AS CAP
    FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), lag AS (
    -- the longest a campaign response took to become an order
    SELECT MAX(DAYS_TO_CLOSE) AS DAYS FROM SID_ANALYTICS.SEMANTIC.FCT_LEAD WHERE SOURCE_GROUP = 'Campanha' AND OUTCOME = 'Convertida'
), cp AS (
    -- each campaign: its number (the last part of its code, which its groups and its opt-outs name),
    -- its days, the offering it promoted, its horizon and the months of revenue before it
    SELECT mc.MARKETING_CAMPAIGN_ID, mc.ID AS CAMPAIGN_CODE, mc.MC_TYPE, TRY_TO_NUMBER(SPLIT_PART(mc.ID, '-', 3)) AS N,
           mc.VALID_FOR_START_DATE_TIME::DATE AS START_DATE,
           REGEXP_SUBSTR(mc.DESCRIPTION, 'oferta: ([A-Z0-9_]+)', 1, 1, 'e', 1) AS OFFER_CODE,
           LEAST(DATEADD(month, 12, DATE_TRUNC(month, mc.VALID_FOR_START_DATE_TIME::DATE)), cal.CAP) AS HORIZON_END,
           DATEADD(day, lag.DAYS, mc.VALID_FOR_END_DATE_TIME::DATE) AS ORDER_UNTIL,
           GREATEST(cal.FIRST_MONTH, DATEADD(month, -3, DATE_TRUNC(month, mc.VALID_FOR_START_DATE_TIME::DATE))) AS BEFORE_FROM
    FROM SID_CORE.MARKET_SALES.MARKETING_CAMPAIGN mc
    CROSS JOIN cal
    CROSS JOIN lag
), g AS (
    -- the groups each campaign drew before it began
    SELECT cp.*, pc.PARTY_ROLE_ID AS CUSTOMER_ID, IFF(pp.ID LIKE 'ALV-%', 'Alvo', 'Controlo') AS ARM
    FROM SID_CORE.MARKET_SALES.PARTY_PROFILE pp
    JOIN cp ON cp.N = TRY_TO_NUMBER(SPLIT_PART(pp.ID, '-', 2))
    JOIN SID_CORE.MARKET_SALES.PARTY_PROFILE_CATEGORIZES_PARTY_ROLE pc ON pc.PARTY_PROFILE_ID = pp.PARTY_PROFILE_ID
    WHERE pp.ID LIKE 'ALV-%' OR pp.ID LIKE 'CTL-%'
), v AS (
    -- each marketing consent value and when it held, as FCT_CONSENT_MONTH reads them
    SELECT p.PARTY_ROLE2_ID AS CUSTOMER_ID, ch.ID AS PURPOSE_CODE, cv.VALUE = 'Consentimento dado' AS GIVEN,
           cv.VALID_FOR_START_DATE_TIME AS VALID_FROM, COALESCE(cv.VALID_FOR_END_DATE_TIME, '9999-12-31'::TIMESTAMP_NTZ) AS VALID_TO
    FROM SID_CORE.COMMON.PARTY_PRIVACY_PROFILE_CHAR_VALUE cv
    JOIN SID_CORE.COMMON.PARTY_PRIVACY_PROFILE p ON p.PARTY_PRIVACY_PROFILE_ID = cv.PRIVACY_PARTY_PROFILE_ID
    JOIN SID_CORE.COMMON.PARTY_PRIVACY_PROFILE_CHAR_VALUE_INSTANTIATES i ON i.PARTY_PRIVACY_PROFILE_CHAR_VALUE_ID = cv.PARTY_PRIVACY_PROFILE_CHAR_VALUE_ID
    JOIN SID_CORE.ENGAGED_PARTY.PARTY_PRIVACY_PROFILE_TYPE_CHAR_VALUE tv ON tv.PARTY_PRIVACY_PROFILE_TYPE_CHAR_VALUE_ID = i.PARTY_PRIVACY_PROFILE_TYPE_CHAR_VALUE_ID
    JOIN SID_CORE.ENGAGED_PARTY.PARTY_PRIVACY_PROFILE_TYPE_CHARACTERISTIC ch
      ON ch.PARTY_PRIVACY_PROFILE_TYPE_CHARACTERISTIC_ID = tv.PRIVACY_PARTY_PROFILE_TYPE_CHARACTERISTIC_ID
    WHERE ch.ID IN ('RGPD-MKT_EMAIL', 'RGPD-MKT_SMS', 'RGPD-MKT_TELEFONE')
), k AS (
    -- the consents each customer held at the end of the day before the campaign began
    SELECT g.MARKETING_CAMPAIGN_ID, g.CUSTOMER_ID,
           BOOLOR_AGG(v.PURPOSE_CODE = 'RGPD-MKT_EMAIL' AND v.GIVEN) AS EMAIL,
           BOOLOR_AGG(v.PURPOSE_CODE = 'RGPD-MKT_SMS' AND v.GIVEN) AS SMS,
           BOOLOR_AGG(v.PURPOSE_CODE = 'RGPD-MKT_TELEFONE' AND v.GIVEN) AS PHONE
    FROM g
    JOIN v ON v.CUSTOMER_ID = g.CUSTOMER_ID AND v.VALID_FROM < g.START_DATE::TIMESTAMP_NTZ AND v.VALID_TO >= g.START_DATE::TIMESTAMP_NTZ
    GROUP BY 1, 2
), oo AS (
    -- the opt-outs sent in reply to a campaign, with the campaign's number and the channel they name
    SELECT CUSTOMER_ID, REGEXP_SUBSTR(SOURCE, 'campanha ([0-9]+)', 1, 1, 'e', 1)::INT AS N,
           REGEXP_SUBSTR(SOURCE, '\\(([^)]+)\\)', 1, 1, 'e', 1) AS CHANNEL, MIN(CHANGE_DATE) AS OPT_OUT_DATE
    FROM SID_ANALYTICS.SEMANTIC.FCT_CONSENT_CHANGE
    WHERE IS_CAMPAIGN_OPT_OUT
    GROUP BY 1, 2, 3
), first_oo AS (
    SELECT CUSTOMER_ID, MIN(OPT_OUT_DATE) AS FIRST_OPT_OUT FROM oo GROUP BY 1
), ord AS (
    -- orders from the campaign's first day to the lead time after its last
    SELECT g.MARKETING_CAMPAIGN_ID, g.CUSTOMER_ID, BOOLOR_AGG(COALESCE(d.OFFERING_CODE = g.OFFER_CODE, FALSE)) AS OFFER
    FROM g
    JOIN SID_ANALYTICS.SEMANTIC.FCT_ORDER o
      ON o.CUSTOMER_ID = g.CUSTOMER_ID AND o.ORDER_TYPE <> 'Cessação' AND o.ORDER_DATE BETWEEN g.START_DATE AND g.ORDER_UNTIL
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING d ON d.OFFERING_ID = o.OFFERING_ID
    GROUP BY 1, 2
), rev AS (
    -- revenue in the months before the campaign's first month, and in the whole months after it up to the horizon
    SELECT g.MARKETING_CAMPAIGN_ID, g.CUSTOMER_ID,
           SUM(IFF(r.MONTH_START < DATE_TRUNC(month, g.START_DATE), COALESCE(r.BILLED_NET_EUR, 0) + COALESCE(r.TOPUP_NET_EUR, 0), 0)) AS BEFORE_EUR,
           SUM(IFF(r.MONTH_START > DATE_TRUNC(month, g.START_DATE), COALESCE(r.BILLED_NET_EUR, 0) + COALESCE(r.TOPUP_NET_EUR, 0), 0)) AS AFTER_EUR
    FROM g
    JOIN SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_REVENUE_MONTH r
      ON r.CUSTOMER_ID = g.CUSTOMER_ID AND r.MONTH_START >= g.BEFORE_FROM AND r.MONTH_START < g.HORIZON_END
    GROUP BY 1, 2
)
SELECT g.MARKETING_CAMPAIGN_ID, g.CAMPAIGN_CODE, g.MC_TYPE, g.START_DATE, g.CUSTOMER_ID, g.ARM, c.SEGMENT_CODE,
       CASE WHEN NOT (COALESCE(k.EMAIL, FALSE) OR COALESCE(k.SMS, FALSE) OR COALESCE(k.PHONE, FALSE)) THEN 'Nenhum'
            WHEN k.EMAIL AND NOT k.SMS AND NOT k.PHONE THEN 'Só e-mail'
            WHEN k.SMS AND NOT k.EMAIL AND NOT k.PHONE THEN 'Só SMS'
            WHEN k.PHONE AND NOT k.EMAIL AND NOT k.SMS THEN 'Só telefone'
            ELSE 'Vários' END,
       t.CONTACT_ID IS NOT NULL, t.CHANNEL, t.CONTACT_DATE, COALESCE(t.IS_RESPONDED, FALSE),
       o.CUSTOMER_ID IS NOT NULL, o.OPT_OUT_DATE,
       g.ARM = 'Alvo' AND t.CONTACT_ID IS NULL AND COALESCE(f.FIRST_OPT_OUT < g.START_DATE, FALSE),
       c.CUSTOMER_UNTIL, g.HORIZON_END, COALESCE(c.CUSTOMER_UNTIL < g.HORIZON_END, FALSE),
       COALESCE(od.OFFER, FALSE), od.CUSTOMER_ID IS NOT NULL,
       ROUND(COALESCE(rv.BEFORE_EUR / NULLIF(DATEDIFF(month, g.BEFORE_FROM, DATE_TRUNC(month, g.START_DATE)), 0), 0), 2),
       ROUND(COALESCE(rv.AFTER_EUR, 0), 2)
FROM g
JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = g.CUSTOMER_ID
LEFT JOIN k ON k.MARKETING_CAMPAIGN_ID = g.MARKETING_CAMPAIGN_ID AND k.CUSTOMER_ID = g.CUSTOMER_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_CONTACT t ON t.CAMPAIGN_CODE = g.CAMPAIGN_CODE AND t.CUSTOMER_ID = g.CUSTOMER_ID
LEFT JOIN oo o ON o.CUSTOMER_ID = g.CUSTOMER_ID AND o.N = g.N AND o.CHANNEL = t.CHANNEL
LEFT JOIN first_oo f ON f.CUSTOMER_ID = g.CUSTOMER_ID
LEFT JOIN ord od ON od.MARKETING_CAMPAIGN_ID = g.MARKETING_CAMPAIGN_ID AND od.CUSTOMER_ID = g.CUSTOMER_ID
LEFT JOIN rev rv ON rv.MARKETING_CAMPAIGN_ID = g.MARKETING_CAMPAIGN_ID AND rv.CUSTOMER_ID = g.CUSTOMER_ID
-- by campaign, then customer: the uplift reads whole campaigns, a Customer 360 block one customer
ORDER BY g.MARKETING_CAMPAIGN_ID, g.CUSTOMER_ID;

-- -----------------------------------------------------------------------------
-- FCT_CAMPAIGN_UPLIFT: one row per campaign and cut, targets against controls.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_UPLIFT (
    CAMPAIGN_ID              NUMBER(38,0)  NOT NULL COMMENT 'SID MarketingCampaign ID',
    CAMPAIGN_CODE            VARCHAR       NOT NULL COMMENT 'Campaign code, e.g. CMP-2024-02',
    CAMPAIGN                 VARCHAR       NOT NULL COMMENT 'Campaign name, e.g. Retenção pós-entrada DIGI',
    CAMPAIGN_TYPE            VARCHAR       NOT NULL COMMENT 'Aquisição, Retenção, Upsell or Fidelização',
    OFFER_CODE               VARCHAR       COMMENT 'Offering the campaign promoted, e.g. SC_4_500',
    CUT                      VARCHAR       NOT NULL COMMENT 'Total, or Perfil de consentimento (the marketing consents the day before the campaign began)',
    CUT_VALUE                VARCHAR       NOT NULL COMMENT 'Todos for the Total; Nenhum, Só e-mail, Só SMS, Só telefone or Vários for a consent profile',
    HORIZON_END              DATE          NOT NULL COMMENT 'Leavers counted before this day: 12 whole months after the campaign''s first month, or the first day of the data''s partial last month if sooner',
    HORIZON_MONTHS           NUMBER(3,0)   NOT NULL COMMENT 'Whole months from the campaign''s first month to the horizon',
    TARGETS                  NUMBER(9,0)   NOT NULL COMMENT 'Customers drawn as targets (PartyProfile ALV-n), reached or not',
    CONTROLS                 NUMBER(9,0)   NOT NULL COMMENT 'Customers left out at random (PartyProfile CTL-n), never contacted',
    CONTROL_SHARE            NUMBER(7,5)   NOT NULL COMMENT 'Controls over the eligible customers (a decimal)',
    CONTACTED                NUMBER(9,0)   NOT NULL COMMENT 'Targets the campaign reached',
    RESPONDED                NUMBER(9,0)   NOT NULL COMMENT 'Of them, those who responded',
    OPTED_OUT                NUMBER(9,0)   NOT NULL COMMENT 'Of them, those who withdrew the channel''s consent in reply',
    TARGETS_LEFT             NUMBER(9,0)   NOT NULL COMMENT 'Targets who left before the horizon, for any reason',
    CONTROLS_LEFT            NUMBER(9,0)   NOT NULL COMMENT 'Controls who left before the horizon',
    TARGET_CHURN             NUMBER(8,6)   NOT NULL COMMENT 'Share of the targets who left (a decimal)',
    CONTROL_CHURN            NUMBER(8,6)   NOT NULL COMMENT 'Share of the controls who left',
    CHURN_UPLIFT             NUMBER(10,7)  NOT NULL COMMENT 'Targets'' share less the controls'': negative when the campaign kept customers',
    CHURN_UPLIFT_SE          NUMBER(10,7)  NOT NULL COMMENT 'Its standard error (the difference of two shares)',
    CHURN_UPLIFT_LOW         NUMBER(10,7)  NOT NULL COMMENT '95% interval, low: the uplift less 1.96 standard errors',
    CHURN_UPLIFT_HIGH        NUMBER(10,7)  NOT NULL COMMENT '95% interval, high',
    CUSTOMERS_KEPT           NUMBER(10,1)  NOT NULL COMMENT 'Leavers the campaign avoided by the horizon: minus the uplift times the targets',
    CUSTOMERS_KEPT_LOW       NUMBER(10,1)  NOT NULL COMMENT '95% interval, low',
    CUSTOMERS_KEPT_HIGH      NUMBER(10,1)  NOT NULL COMMENT '95% interval, high',
    KEPT_PER_RESPONDER       NUMBER(8,4)   COMMENT 'Customers kept per target who responded; NULL where fewer than half the targets were reached (the consent profile Nenhum)',
    KEPT_PER_CONTACTED       NUMBER(8,4)   COMMENT 'Customers kept per target reached; NULL where fewer than half the targets were reached',
    TARGET_OFFER_RATE        NUMBER(8,6)   NOT NULL COMMENT 'Share of the targets who ordered the promoted offering, from the first day to 45 days after the last',
    CONTROL_OFFER_RATE       NUMBER(8,6)   NOT NULL COMMENT 'The same for the controls',
    OFFER_ORDER_UPLIFT       NUMBER(10,7)  NOT NULL COMMENT 'Targets'' share less the controls'': the sales of the offering the campaign made',
    OFFER_ORDER_UPLIFT_SE    NUMBER(10,7)  NOT NULL COMMENT 'Its standard error',
    OFFER_ORDER_UPLIFT_LOW   NUMBER(10,7)  NOT NULL COMMENT '95% interval, low',
    OFFER_ORDER_UPLIFT_HIGH  NUMBER(10,7)  NOT NULL COMMENT '95% interval, high',
    TARGET_ORDER_RATE        NUMBER(8,6)   NOT NULL COMMENT 'Share of the targets who placed any order but a cancellation in the same days',
    CONTROL_ORDER_RATE       NUMBER(8,6)   NOT NULL COMMENT 'The same for the controls',
    ANY_ORDER_UPLIFT         NUMBER(10,7)  NOT NULL COMMENT 'Targets'' share less the controls'': the orders of any kind the campaign made',
    ANY_ORDER_UPLIFT_SE      NUMBER(10,7)  NOT NULL COMMENT 'Its standard error',
    ANY_ORDER_UPLIFT_LOW     NUMBER(10,7)  NOT NULL COMMENT '95% interval, low',
    ANY_ORDER_UPLIFT_HIGH    NUMBER(10,7)  NOT NULL COMMENT '95% interval, high',
    REVENUE_UPLIFT_EUR       NUMBER(10,2)  NOT NULL COMMENT 'Revenue per target less per control over the whole months after the first, up to the horizon, adjusted for each customer''s revenue before (the slope of after on before, both groups pooled)',
    REVENUE_UPLIFT_SE_EUR    NUMBER(10,2)  NOT NULL COMMENT 'Its standard error',
    REVENUE_UPLIFT_LOW_EUR   NUMBER(10,2)  NOT NULL COMMENT '95% interval, low',
    REVENUE_UPLIFT_HIGH_EUR  NUMBER(10,2)  NOT NULL COMMENT '95% interval, high',
    REVENUE_UPLIFT_TOTAL_EUR NUMBER(14,2)  NOT NULL COMMENT 'The revenue uplift times the targets',
    IS_SIGNIFICANT           BOOLEAN       NOT NULL COMMENT 'TRUE when the churn interval leaves out zero',
    CONSTRAINT PK_FCT_CAMPAIGN_UPLIFT PRIMARY KEY (CAMPAIGN_ID, CUT, CUT_VALUE) RELY
) COMMENT = 'Campaign uplift: what each campaign did to its targets against the control group left out at random (leavers, orders, revenue), with 95% intervals, in total and by consent profile'
AS
WITH e AS (
    SELECT e.*, 'Total' AS CUT, 'Todos' AS CUT_VALUE FROM SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_ELIGIBLE e
    UNION ALL
    SELECT e.*, 'Perfil de consentimento', e.CONSENT_PROFILE FROM SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_ELIGIBLE e
), th AS (
    -- the slope of revenue after on revenue before, both groups pooled: it takes out what customers already paid
    SELECT CAMPAIGN_ID, CUT, CUT_VALUE,
           COALESCE(COVAR_SAMP(REVENUE_BEFORE_EUR, REVENUE_AFTER_EUR) / NULLIF(VAR_SAMP(REVENUE_BEFORE_EUR), 0), 0) AS THETA
    FROM e
    GROUP BY 1, 2, 3
), a AS (
    SELECT e.CAMPAIGN_ID, e.CUT, e.CUT_VALUE, e.ARM, ANY_VALUE(e.HORIZON_END) AS HORIZON_END, ANY_VALUE(e.CAMPAIGN_START) AS CAMPAIGN_START,
           COUNT(*) AS N, COUNT_IF(e.IS_CONTACTED) AS CONTACTED, COUNT_IF(e.IS_RESPONDED) AS RESPONDED, COUNT_IF(e.IS_OPTED_OUT) AS OPTED_OUT,
           COUNT_IF(e.HAS_LEFT) AS LEFT_N, COUNT_IF(e.HAS_ORDERED_OFFER) AS OFFER_N, COUNT_IF(e.HAS_ORDERED) AS ORDER_N,
           AVG(e.REVENUE_AFTER_EUR - th.THETA * e.REVENUE_BEFORE_EUR) AS ADJ,
           COALESCE(VAR_SAMP(e.REVENUE_AFTER_EUR - th.THETA * e.REVENUE_BEFORE_EUR), 0) AS ADJ_VAR
    FROM e
    JOIN th ON th.CAMPAIGN_ID = e.CAMPAIGN_ID AND th.CUT = e.CUT AND th.CUT_VALUE = e.CUT_VALUE
    GROUP BY 1, 2, 3, 4
), d AS (
    SELECT t.CAMPAIGN_ID, t.CUT, t.CUT_VALUE, t.HORIZON_END, t.CAMPAIGN_START, t.N AS T_N, c.N AS C_N, t.CONTACTED, t.RESPONDED, t.OPTED_OUT,
           t.LEFT_N AS T_LEFT, c.LEFT_N AS C_LEFT,
           t.LEFT_N::FLOAT / t.N AS PT, c.LEFT_N::FLOAT / c.N AS PC,
           t.OFFER_N::FLOAT / t.N AS OT, c.OFFER_N::FLOAT / c.N AS OC,
           t.ORDER_N::FLOAT / t.N AS RT, c.ORDER_N::FLOAT / c.N AS RC,
           t.ADJ - c.ADJ AS REV, SQRT(t.ADJ_VAR / t.N + c.ADJ_VAR / c.N) AS REV_SE
    FROM a t
    JOIN a c ON c.CAMPAIGN_ID = t.CAMPAIGN_ID AND c.CUT = t.CUT AND c.CUT_VALUE = t.CUT_VALUE AND c.ARM = 'Controlo'
    WHERE t.ARM = 'Alvo'
), s AS (
    SELECT d.*, PT - PC AS U, SQRT(PT * (1 - PT) / T_N + PC * (1 - PC) / C_N) AS U_SE,
           OT - OC AS O, SQRT(OT * (1 - OT) / T_N + OC * (1 - OC) / C_N) AS O_SE,
           RT - RC AS R, SQRT(RT * (1 - RT) / T_N + RC * (1 - RC) / C_N) AS R_SE
    FROM d
)
SELECT s.CAMPAIGN_ID, mc.ID, mc.NAME, mc.MC_TYPE, REGEXP_SUBSTR(mc.DESCRIPTION, 'oferta: ([A-Z0-9_]+)', 1, 1, 'e', 1),
       s.CUT, s.CUT_VALUE, s.HORIZON_END, DATEDIFF(month, DATE_TRUNC(month, s.CAMPAIGN_START), s.HORIZON_END),
       s.T_N, s.C_N, ROUND(s.C_N / (s.T_N + s.C_N), 5), s.CONTACTED, s.RESPONDED, s.OPTED_OUT, s.T_LEFT, s.C_LEFT,
       ROUND(s.PT, 6), ROUND(s.PC, 6),
       ROUND(s.U, 7), ROUND(s.U_SE, 7), ROUND(s.U - 1.96 * s.U_SE, 7), ROUND(s.U + 1.96 * s.U_SE, 7),
       ROUND(-s.U * s.T_N, 1), ROUND(-(s.U + 1.96 * s.U_SE) * s.T_N, 1), ROUND(-(s.U - 1.96 * s.U_SE) * s.T_N, 1),
       IFF(s.CONTACTED >= 0.5 * s.T_N AND s.RESPONDED > 0, ROUND(-s.U * s.T_N / s.RESPONDED, 4), NULL),
       IFF(s.CONTACTED >= 0.5 * s.T_N, ROUND(-s.U * s.T_N / s.CONTACTED, 4), NULL),
       ROUND(s.OT, 6), ROUND(s.OC, 6),
       ROUND(s.O, 7), ROUND(s.O_SE, 7), ROUND(s.O - 1.96 * s.O_SE, 7), ROUND(s.O + 1.96 * s.O_SE, 7),
       ROUND(s.RT, 6), ROUND(s.RC, 6),
       ROUND(s.R, 7), ROUND(s.R_SE, 7), ROUND(s.R - 1.96 * s.R_SE, 7), ROUND(s.R + 1.96 * s.R_SE, 7),
       ROUND(s.REV, 2), ROUND(s.REV_SE, 2), ROUND(s.REV - 1.96 * s.REV_SE, 2), ROUND(s.REV + 1.96 * s.REV_SE, 2), ROUND(s.REV * s.T_N, 2),
       s.U + 1.96 * s.U_SE < 0 OR s.U - 1.96 * s.U_SE > 0
FROM s
JOIN SID_CORE.MARKET_SALES.MARKETING_CAMPAIGN mc ON mc.MARKETING_CAMPAIGN_ID = s.CAMPAIGN_ID;

-- -----------------------------------------------------------------------------
-- FCT_CAMPAIGN_UPLIFT_MONTH: month by month after a campaign began, the share of each group gone.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_UPLIFT_MONTH (
    CAMPAIGN_ID       NUMBER(38,0) NOT NULL COMMENT 'SID MarketingCampaign ID',
    CAMPAIGN_CODE     VARCHAR      NOT NULL COMMENT 'Campaign code, e.g. CMP-2024-02',
    MONTH_K           NUMBER(3,0)  NOT NULL COMMENT 'Whole months after the campaign''s first month began: 1 counts the leavers of that month',
    AT_DATE           DATE         NOT NULL COMMENT 'Leavers counted before this day (the first day of a month)',
    TARGET_CHURN      NUMBER(8,6)  NOT NULL COMMENT 'Share of the targets gone by then (a decimal)',
    CONTROL_CHURN     NUMBER(8,6)  NOT NULL COMMENT 'Share of the controls gone by then',
    CHURN_UPLIFT      NUMBER(10,7) NOT NULL COMMENT 'Targets'' share less the controls'': negative when the campaign kept customers',
    CHURN_UPLIFT_LOW  NUMBER(10,7) NOT NULL COMMENT '95% interval, low',
    CHURN_UPLIFT_HIGH NUMBER(10,7) NOT NULL COMMENT '95% interval, high',
    CUSTOMERS_KEPT    NUMBER(10,1) NOT NULL COMMENT 'Leavers avoided by then: minus the uplift times the targets',
    CONSTRAINT PK_FCT_CAMPAIGN_UPLIFT_MONTH PRIMARY KEY (CAMPAIGN_ID, MONTH_K) RELY
) COMMENT = 'Campaign uplift: month by month after each campaign began, the share of its targets and of its control group gone, to the end of the data'
AS
WITH cal AS (
    SELECT COALESCE(MIN(IFF(NOT IS_COMPLETE, MONTH_START, NULL)), DATEADD(day, 1, MAX(SNAPSHOT_DATE))) AS CAP
    FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), n AS (
    SELECT CAMPAIGN_ID, CAMPAIGN_CODE, DATE_TRUNC(month, CAMPAIGN_START) AS M0, COUNT_IF(ARM = 'Alvo') AS T_N, COUNT_IF(ARM = 'Controlo') AS C_N
    FROM SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_ELIGIBLE
    GROUP BY 1, 2, 3
), k AS (
    SELECT n.*, s.K, DATEADD(month, s.K, n.M0) AS AT_DATE
    FROM n
    CROSS JOIN (SELECT SEQ4() + 1 AS K FROM TABLE(GENERATOR(ROWCOUNT => 60))) s
    CROSS JOIN cal
    WHERE DATEADD(month, s.K, n.M0) <= cal.CAP
), l AS (
    SELECT CAMPAIGN_ID, DATE_TRUNC(month, LEFT_DATE) AS M, COUNT_IF(ARM = 'Alvo') AS T_L, COUNT_IF(ARM = 'Controlo') AS C_L
    FROM SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_ELIGIBLE
    WHERE LEFT_DATE IS NOT NULL
    GROUP BY 1, 2
), c AS (
    SELECT k.CAMPAIGN_ID, k.CAMPAIGN_CODE, k.K, k.AT_DATE, k.T_N, k.C_N,
           COALESCE(SUM(l.T_L), 0)::FLOAT / k.T_N AS PT, COALESCE(SUM(l.C_L), 0)::FLOAT / k.C_N AS PC
    FROM k
    LEFT JOIN l ON l.CAMPAIGN_ID = k.CAMPAIGN_ID AND l.M < k.AT_DATE
    GROUP BY 1, 2, 3, 4, 5, 6
)
SELECT CAMPAIGN_ID, CAMPAIGN_CODE, K, AT_DATE, ROUND(PT, 6), ROUND(PC, 6), ROUND(PT - PC, 7),
       ROUND(PT - PC - 1.96 * SQRT(PT * (1 - PT) / T_N + PC * (1 - PC) / C_N), 7),
       ROUND(PT - PC + 1.96 * SQRT(PT * (1 - PT) / T_N + PC * (1 - PC) / C_N), 7),
       ROUND(-(PT - PC) * T_N, 1)
FROM c;
