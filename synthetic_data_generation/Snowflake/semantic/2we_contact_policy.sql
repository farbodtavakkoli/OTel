-- =============================================================================
-- Semantic layer: contact policy (SV_MARKET_PLAN)
-- What a campaign contact costs in marketing consents on each channel, against what it brings, and the
-- policy that follows for each kind of campaign. A contact can bring a response, and it can lose the
-- channel for good: the customer unsubscribes, replies STOP or asks not to be called, an opt-out SID
-- records as a consent withdrawn in reply to the campaign (FCT_CONSENT_CHANGE). The share of
-- contacts that opt out does not rise with the number of contacts a customer has had, in any kind of
-- campaign or channel, so a customer's fourth message costs no more than the first: how many
-- contacts a customer can take before opt-outs outweigh responses comes down to each channel's
-- responses per consent lost, from the first contact on (and the response rate seems to rise with
-- the count only because the customers contacted most are the retention campaigns'). A response is
-- worth what it changes, and the campaigns' control groups measure that (FCT_CAMPAIGN_UPLIFT):
-- customers kept for retention, orders for the others, where no campaign sold more than its control
-- group bought anyway.
--   FCT_CONTACT_PRESSURE  one row per kind of campaign, channel and the customer's nth campaign
--                         contact (1 to 4, 4 for the fourth and later): contacts, responses,
--                         opt-outs and their rates.
--   FCT_CONTACT_POLICY    one row per channel and kind of campaign: opt-outs per response with its
--                         95% interval, how many contacts a consent lasts and the responses it brings,
--                         what a response is worth in customers kept and in orders, what a call costs,
--                         the customers consenting to the channel, the targets an earlier opt-out kept
--                         out of reach, and the policy. The rule: use a channel for a kind of campaign
--                         only where a consent lost brings at least one response and those responses
--                         change something measurable (customers kept or orders made, 95% interval
--                         above zero), the channel with the most responses per consent lost first.
-- Graded in 90_checks.sql against the answer key (SID_RAW.SYNTH.W_CAMPAIGN_TARGET and
-- W_CAMPAIGN_PLAN): opt-outs per response by channel and kind of campaign, against the opt-out and
-- response chances the data was built with.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_CONTACT_PRESSURE: responses and opt-outs by the customer's nth campaign contact.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CONTACT_PRESSURE (
    CAMPAIGN_TYPE   VARCHAR     NOT NULL COMMENT 'Aquisição, Retenção, Upsell or Fidelização',
    CHANNEL         VARCHAR     NOT NULL COMMENT 'E-mail, SMS or Telemarketing',
    CONTACT_NTH     NUMBER(2,0) NOT NULL COMMENT 'Which of the customer''s campaign contacts it was, on any channel: 1, 2, 3, or 4 for the fourth and later',
    CONTACTS        NUMBER(9,0) NOT NULL COMMENT 'Campaign contacts',
    RESPONSES       NUMBER(9,0) NOT NULL COMMENT 'Of them, answered with a response',
    OPT_OUTS        NUMBER(9,0) NOT NULL COMMENT 'Of them, answered by withdrawing the channel''s consent',
    RESPONSE_RATE   NUMBER(8,6) NOT NULL COMMENT 'Responses over contacts (a decimal)',
    OPT_OUT_RATE    NUMBER(8,6) NOT NULL COMMENT 'Opt-outs over contacts',
    OPT_OUT_RATE_SE NUMBER(8,6) NOT NULL COMMENT 'Standard error of the opt-out rate',
    CONSTRAINT PK_FCT_CONTACT_PRESSURE PRIMARY KEY (CAMPAIGN_TYPE, CHANNEL, CONTACT_NTH) RELY
) COMMENT = 'Contact policy: responses and opt-outs by kind of campaign, channel and how many campaign contacts the customer had had'
AS
WITH c AS (
    SELECT CAMPAIGN_TYPE, CHANNEL, IS_RESPONDED, IS_OPTED_OUT,
           LEAST(ROW_NUMBER() OVER (PARTITION BY CUSTOMER_ID ORDER BY CONTACT_DATE, CAMPAIGN_ID), 4) AS NTH
    FROM SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_ELIGIBLE
    WHERE IS_CONTACTED
)
SELECT CAMPAIGN_TYPE, CHANNEL, NTH, COUNT(*), COUNT_IF(IS_RESPONDED), COUNT_IF(IS_OPTED_OUT),
       ROUND(COUNT_IF(IS_RESPONDED)::FLOAT / COUNT(*), 6), ROUND(COUNT_IF(IS_OPTED_OUT)::FLOAT / COUNT(*), 6),
       ROUND(SQRT((COUNT_IF(IS_OPTED_OUT)::FLOAT / COUNT(*)) * (1 - COUNT_IF(IS_OPTED_OUT)::FLOAT / COUNT(*)) / COUNT(*)), 6)
FROM c
GROUP BY 1, 2, 3;

-- -----------------------------------------------------------------------------
-- FCT_CONTACT_POLICY: one row per channel and kind of campaign, and the policy.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CONTACT_POLICY (
    CHANNEL                    VARCHAR      NOT NULL COMMENT 'E-mail, SMS or Telemarketing',
    CAMPAIGN_TYPE              VARCHAR      NOT NULL COMMENT 'Aquisição, Retenção, Upsell or Fidelização',
    CONTACTS                   NUMBER(9,0)  NOT NULL COMMENT 'Campaign contacts on the channel',
    RESPONSES                  NUMBER(9,0)  NOT NULL COMMENT 'Of them, answered with a response',
    OPT_OUTS                   NUMBER(9,0)  NOT NULL COMMENT 'Of them, answered by withdrawing the channel''s consent',
    RESPONSE_RATE              NUMBER(8,6)  NOT NULL COMMENT 'Responses over contacts (a decimal)',
    OPT_OUT_RATE               NUMBER(8,6)  NOT NULL COMMENT 'Opt-outs over contacts',
    OPT_OUTS_PER_RESPONSE      NUMBER(9,4)  NOT NULL COMMENT 'Consents lost per response',
    OPT_OUTS_PER_RESPONSE_LOW  NUMBER(9,4)  NOT NULL COMMENT '95% interval, low (on the log of the ratio of two counts)',
    OPT_OUTS_PER_RESPONSE_HIGH NUMBER(9,4)  NOT NULL COMMENT '95% interval, high',
    RESPONSES_PER_OPT_OUT      NUMBER(9,4)  NOT NULL COMMENT 'Responses a consent brings before it is withdrawn: under one, opt-outs outweigh responses from the first contact on',
    CONTACTS_PER_OPT_OUT       NUMBER(9,1)  NOT NULL COMMENT 'How many contacts a consent lasts on average (one over the opt-out rate)',
    KEPT_PER_RESPONSE          NUMBER(9,5)  NOT NULL COMMENT 'Customers kept per response by the campaigns of this kind, targets against controls by each campaign''s horizon (FCT_CAMPAIGN_UPLIFT, the campaigns pooled)',
    KEPT_PER_RESPONSE_LOW      NUMBER(9,5)  NOT NULL COMMENT '95% interval, low',
    KEPT_PER_RESPONSE_HIGH     NUMBER(9,5)  NOT NULL COMMENT '95% interval, high',
    SALES_PER_RESPONSE         NUMBER(9,5)  NOT NULL COMMENT 'Orders of any kind the campaigns of this kind made, targets against controls, per response',
    SALES_PER_RESPONSE_LOW     NUMBER(9,5)  NOT NULL COMMENT '95% interval, low',
    SALES_PER_RESPONSE_HIGH    NUMBER(9,5)  NOT NULL COMMENT '95% interval, high',
    COST_PER_CONTACT_EUR       NUMBER(8,2)  COMMENT 'Telemarketing: the outsourcer''s cost per contact handled in the months of the calls (FCT_CARE_COST_MONTH), weighted by the calls, EUR ex VAT; NULL for e-mail and SMS, which SID does not cost',
    CONSENTED_CUSTOMERS        NUMBER(9,0)  NOT NULL COMMENT 'Active customers consenting to the channel at the end of the data (FCT_CONSENT_MONTH)',
    TARGETS_SUPPRESSED         NUMBER(9,0)  NOT NULL COMMENT 'Targets of campaigns of this kind not contacted after withdrawing this channel in reply to an earlier campaign: the reach the opt-outs cost',
    POLICY                     VARCHAR      NOT NULL COMMENT 'Usar primeiro, Usar or Não usar',
    POLICY_REASON              VARCHAR      NOT NULL COMMENT 'Why, in the rule''s terms',
    CONSTRAINT PK_FCT_CONTACT_POLICY PRIMARY KEY (CHANNEL, CAMPAIGN_TYPE) RELY
) COMMENT = 'Contact policy: by channel and kind of campaign, the consents a contact costs against the responses it brings and what a response is worth, and the policy'
AS
WITH c AS (
    SELECT CHANNEL, CAMPAIGN_TYPE, COUNT(*) AS CONTACTS, COUNT_IF(IS_RESPONDED) AS RESPONSES, COUNT_IF(IS_OPTED_OUT) AS OPT_OUTS
    FROM SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_ELIGIBLE
    WHERE IS_CONTACTED
    GROUP BY 1, 2
), u AS (
    -- what a response was worth in each kind of campaign: customers kept and orders made, targets against controls
    SELECT CAMPAIGN_TYPE, SUM(RESPONDED) AS RESPONDED,
           SUM(CUSTOMERS_KEPT) AS KEPT, SQRT(SUM(POWER(CHURN_UPLIFT_SE * TARGETS, 2))) AS KEPT_SE,
           SUM(ANY_ORDER_UPLIFT * TARGETS) AS SALES, SQRT(SUM(POWER(ANY_ORDER_UPLIFT_SE * TARGETS, 2))) AS SALES_SE
    FROM SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_UPLIFT
    WHERE CUT = 'Total'
    GROUP BY 1
), cost AS (
    -- the outsourcer's cost per contact handled, weighted by the campaign calls of each month
    SELECT SUM(e.CALLS * k.COST_EUR / NULLIF(k.AGENT_CONTACTS, 0)) / NULLIF(SUM(e.CALLS), 0) AS EUR
    FROM (SELECT DATE_TRUNC(month, CONTACT_DATE) AS MONTH_START, COUNT(*) AS CALLS
          FROM SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_ELIGIBLE
          WHERE IS_CONTACTED AND CHANNEL = 'Telemarketing'
          GROUP BY 1) e
    JOIN SID_ANALYTICS.SEMANTIC.FCT_CARE_COST_MONTH k ON k.MONTH_START = e.MONTH_START AND k.EMPLOYER <> 'SnowTelco' AND k.IS_INVOICED
), base AS (
    SELECT COUNT_IF(HAS_EMAIL_CONSENT) AS EMAIL, COUNT_IF(HAS_SMS_CONSENT) AS SMS, COUNT_IF(HAS_PHONE_CONSENT) AS PHONE
    FROM SID_ANALYTICS.SEMANTIC.FCT_CONSENT_MONTH
    WHERE MONTH_START = (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)
), sup AS (
    -- targets not contacted after an earlier opt-out, by the channel they had withdrawn
    SELECT s.CAMPAIGN_TYPE, o.CHANNEL, COUNT(DISTINCT s.CAMPAIGN_ID, s.CUSTOMER_ID) AS N
    FROM SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_ELIGIBLE s
    JOIN SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_ELIGIBLE o ON o.CUSTOMER_ID = s.CUSTOMER_ID AND o.IS_OPTED_OUT AND o.OPT_OUT_DATE < s.CAMPAIGN_START
    WHERE s.IS_SUPPRESSED
    GROUP BY 1, 2
), r AS (
    SELECT c.*, u.RESPONDED AS TYPE_RESPONDED, u.KEPT, u.KEPT_SE, u.SALES, u.SALES_SE,
           c.OPT_OUTS::FLOAT / c.RESPONSES AS OPR, SQRT(1 / c.OPT_OUTS::FLOAT + 1 / c.RESPONSES::FLOAT) AS LOG_SE
    FROM c
    JOIN u ON u.CAMPAIGN_TYPE = c.CAMPAIGN_TYPE
), p AS (
    SELECT r.*, KEPT / TYPE_RESPONDED AS KPR, (KEPT - 1.96 * KEPT_SE) / TYPE_RESPONDED AS KPR_LOW, (KEPT + 1.96 * KEPT_SE) / TYPE_RESPONDED AS KPR_HIGH,
           SALES / TYPE_RESPONDED AS SPR, (SALES - 1.96 * SALES_SE) / TYPE_RESPONDED AS SPR_LOW, (SALES + 1.96 * SALES_SE) / TYPE_RESPONDED AS SPR_HIGH,
           1 / OPR >= 1 AND (KEPT - 1.96 * KEPT_SE > 0 OR SALES - 1.96 * SALES_SE > 0) AS USE_IT
    FROM r
), q AS (
    SELECT p.*, ROW_NUMBER() OVER (PARTITION BY CAMPAIGN_TYPE ORDER BY USE_IT DESC, 1 / OPR DESC) AS RANK_IN_KIND FROM p
)
SELECT q.CHANNEL, q.CAMPAIGN_TYPE, q.CONTACTS, q.RESPONSES, q.OPT_OUTS,
       ROUND(q.RESPONSES::FLOAT / q.CONTACTS, 6), ROUND(q.OPT_OUTS::FLOAT / q.CONTACTS, 6),
       ROUND(q.OPR, 4), ROUND(q.OPR * EXP(-1.96 * q.LOG_SE), 4), ROUND(q.OPR * EXP(1.96 * q.LOG_SE), 4),
       ROUND(1 / q.OPR, 4), ROUND(q.CONTACTS::FLOAT / q.OPT_OUTS, 1),
       ROUND(q.KPR, 5), ROUND(q.KPR_LOW, 5), ROUND(q.KPR_HIGH, 5),
       ROUND(q.SPR, 5), ROUND(q.SPR_LOW, 5), ROUND(q.SPR_HIGH, 5),
       IFF(q.CHANNEL = 'Telemarketing', ROUND(cost.EUR, 2), NULL),
       DECODE(q.CHANNEL, 'E-mail', base.EMAIL, 'SMS', base.SMS, base.PHONE),
       COALESCE(sup.N, 0),
       CASE WHEN NOT q.USE_IT THEN 'Não usar' WHEN q.RANK_IN_KIND = 1 THEN 'Usar primeiro' ELSE 'Usar' END,
       'Each consent lost brings ' || TO_VARCHAR(1 / q.OPR, 'FM9990.00') || ' responses' || IFF(1 / q.OPR < 1, ', fewer than one', '')
       || CASE WHEN q.KPR_LOW > 0 THEN '; a response keeps ' || TO_VARCHAR(q.KPR, 'FM9990.000') || ' customers (95% interval '
                    || TO_VARCHAR(q.KPR_LOW, 'FM9990.000') || ' to ' || TO_VARCHAR(q.KPR_HIGH, 'FM9990.000') || ')'
               WHEN q.SPR_LOW > 0 THEN '; a response makes ' || TO_VARCHAR(q.SPR, 'FM9990.000') || ' orders (95% interval '
                    || TO_VARCHAR(q.SPR_LOW, 'FM9990.000') || ' to ' || TO_VARCHAR(q.SPR_HIGH, 'FM9990.000') || ')'
               ELSE '; a response brings no measured sale (' || TO_VARCHAR(q.SPR, 'FM9990.000') || ' orders per response, 95% interval '
                    || TO_VARCHAR(q.SPR_LOW, 'FM9990.000') || ' to ' || TO_VARCHAR(q.SPR_HIGH, 'FM9990.000') || ') and keeps no measured customer' END
       || IFF(q.CHANNEL = 'Telemarketing', '; a call costs about EUR ' || TO_VARCHAR(cost.EUR, 'FM9990.00'), '')
FROM q
CROSS JOIN cost
CROSS JOIN base
LEFT JOIN sup ON sup.CAMPAIGN_TYPE = q.CAMPAIGN_TYPE AND sup.CHANNEL = q.CHANNEL;
