-- =============================================================================
-- Semantic layer: goodwill that pays (SV_SERVICE_QUALITY)
-- When a customer contests a correct charge, we reject the contestation, sometimes with a goodwill
-- credit (bonificação comercial). Which rejections got one was left to chance, so comparing the
-- rejections with and without it measures what the credit does: how many fewer customers take the
-- contestation to the complaints book or ANACOM. A late answer, after 15 working days, is measured
-- the same way, for every outcome.
--   FCT_GOODWILL_TEST    the experiment over the whole data: contestations answered at least 30 days
--                        before the end of the data (so a complaint had time to follow), not made in
--                        the complaints book (which is a complaint already), by kind, outcome, goodwill
--                        and answer time, with how many were taken further. Each rate is graded
--                        against the rule the data was built with (SID_RAW.SYNTH.W_DISPUTE: the
--                        escalation propensity times its calibration), read only to grade.
--   FCT_GOODWILL_POLICY  what two policies would have done with each month's contestations, at the
--                        measured rates: the goodwill credit on every rejection of a kind answered on
--                        time, at the credit SID shows for the kind (price updates and outage credits:
--                        the amount contested; data packs: one 5 GB pack, EUR 4.63; roaming: half the
--                        line, up to EUR 30), and every contestation answered within 15 working days
--                        (the rates pooled by outcome, goodwill and whether the customer had left, as a
--                        late answer weighs on every outcome alike). What a complaint costs SID does not
--                        say, so the levers are ranked by their cost per complaint avoided, not judged
--                        against one.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_GOODWILL_TEST: how often an answered contestation was taken further, by kind, outcome,
-- goodwill and answer time.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_GOODWILL_TEST (
    KIND_CODE            VARCHAR      NOT NULL COMMENT 'What was contested (FCT_DISPUTE.KIND_CODE)',
    KIND                 VARCHAR      NOT NULL COMMENT 'The same in words',
    IS_BILLING_ERROR_KIND BOOLEAN     NOT NULL COMMENT 'TRUE for the billing errors, FALSE for correct charges',
    OUTCOME              VARCHAR      NOT NULL COMMENT 'Procedente, Parcialmente procedente or Improcedente',
    HAS_GOODWILL         BOOLEAN      NOT NULL COMMENT 'Rejected with a goodwill credit',
    ANSWER               VARCHAR      NOT NULL COMMENT 'No prazo (within 15 working days) or Fora do prazo',
    DISPUTES             NUMBER(9,0)  NOT NULL COMMENT 'Contestations answered',
    ESCALATED            NUMBER(9,0)  NOT NULL COMMENT 'Of them, taken to the complaints book or ANACOM',
    ESCALATION_RATE      NUMBER(7,5)  NOT NULL COMMENT 'Share taken further',
    AVG_CREDIT_EUR       NUMBER(10,2) COMMENT 'Average credit given, EUR before VAT',
    RULE_ESCALATION_RATE NUMBER(7,5)  COMMENT 'The share the rule the data was built with gives the same contestations (the answer key)',
    CONSTRAINT PK_FCT_GOODWILL_TEST PRIMARY KEY (KIND_CODE, OUTCOME, HAS_GOODWILL, ANSWER) RELY
) COMMENT = 'Goodwill that pays: how often an answered contestation was taken to the complaints book, by kind, outcome, goodwill credit and answer time, graded against the rule the data was built with'
AS
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), d AS (
    SELECT d.*, IFF(d.IS_DECIDED_ON_TIME, 'No prazo', 'Fora do prazo') AS ANSWER,
           -- the rule (answer key): no answer within 15 working days 0.30, rejected 0.20 (0.06 with a
           -- goodwill credit), partly upheld 0.10, upheld 0.02, twice for a bill after the contract ended,
           -- times the calibration to the complaint target
           LEAST(0.9, w.ESC_FACTOR * (IFF(w.DECISION_WD > 15, 0.30, 0)
                                       + CASE WHEN w.OUTCOME = 'IMPROCEDENTE' AND NOT w.GOODWILL THEN 0.20 WHEN w.OUTCOME = 'IMPROCEDENTE' THEN 0.06
                                              WHEN w.OUTCOME = 'PARCIAL' THEN 0.10 ELSE 0.02 END)
                                     * IFF(w.KIND = 'POS_CESSACAO', 2, 1)) AS RULE_P
    FROM SID_ANALYTICS.SEMANTIC.FCT_DISPUTE d
    CROSS JOIN cal
    LEFT JOIN SID_RAW.SYNTH.W_DISPUTE w ON w.DISPUTE_N = d.DISPUTE_ID - 4200000000000000
    WHERE d.IS_DECIDED AND COALESCE(d.CHANNEL, '') <> 'Livro de Reclamações' AND d.DECIDED_TS < DATEADD(day, -30, cal.DATA_END)
)
SELECT KIND_CODE, ANY_VALUE(KIND), ANY_VALUE(IS_BILLING_ERROR_KIND), OUTCOME, HAS_GOODWILL, ANSWER, COUNT(*), COUNT_IF(IS_ESCALATED),
       ROUND(COUNT_IF(IS_ESCALATED) / COUNT(*), 5), ROUND(AVG(NULLIF(CREDIT_EUR, 0)), 2), ROUND(AVG(RULE_P), 5)
FROM d
GROUP BY KIND_CODE, OUTCOME, HAS_GOODWILL, ANSWER;

-- -----------------------------------------------------------------------------
-- FCT_GOODWILL_POLICY: by month the bill was contested and kind, what the two policies would
-- have done.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_GOODWILL_POLICY (
    MONTH_START                 DATE         NOT NULL COMMENT 'Month the bills were contested',
    KIND_CODE                   VARCHAR      NOT NULL COMMENT 'What was contested',
    KIND                        VARCHAR      NOT NULL COMMENT 'The same in words',
    IS_BILLING_ERROR_KIND       BOOLEAN      NOT NULL COMMENT 'TRUE for the billing errors, FALSE for correct charges',
    CONTESTED                   NUMBER(9,0)  NOT NULL COMMENT 'Contestations not made in the complaints book',
    REJECTED                    NUMBER(9,0)  NOT NULL COMMENT 'Of them, rejected',
    WITH_GOODWILL               NUMBER(9,0)  NOT NULL COMMENT 'Rejected with a goodwill credit',
    GOODWILL_GIVEN_EUR          NUMBER(12,2) NOT NULL COMMENT 'Goodwill credited, EUR before VAT',
    POLICY_CANDIDATES           NUMBER(9,0)  NOT NULL COMMENT 'Correct charges: rejections answered on time without a credit, which the goodwill policy would credit',
    POLICY_GOODWILL_EUR         NUMBER(12,2) NOT NULL COMMENT 'What crediting them would cost, EUR before VAT, at the credit SID shows for the kind',
    GOODWILL_COMPLAINTS_AVOIDED NUMBER(10,2) NOT NULL COMMENT 'Complaints the credit would avoid: candidates times the drop in the share taken further that the experiment measured',
    ANSWERED_LATE               NUMBER(9,0)  NOT NULL COMMENT 'Contestations answered after 15 working days',
    ON_TIME_COMPLAINTS_AVOIDED  NUMBER(10,2) NOT NULL COMMENT 'Complaints answering them within 15 working days would avoid, at the measured rates',
    CONSTRAINT PK_FCT_GOODWILL_POLICY PRIMARY KEY (MONTH_START, KIND_CODE) RELY
) COMMENT = 'Goodwill that pays: by month and kind of contestation, the complaints a goodwill credit on every rejection, or every answer within 15 working days, would have avoided, and what the credit costs'
AS
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), measured AS (
    SELECT d.*, d.KIND_CODE = 'POS_CESSACAO' AS AFTER_LEAVING
    FROM SID_ANALYTICS.SEMANTIC.FCT_DISPUTE d CROSS JOIN cal
    WHERE d.IS_DECIDED AND COALESCE(d.CHANNEL, '') <> 'Livro de Reclamações' AND d.DECIDED_TS < DATEADD(day, -30, cal.DATA_END)
), gw AS (
    -- on-time rejections of correct charges: the share taken further without and with the credit, by kind
    SELECT KIND_CODE,
           COUNT_IF(IS_ESCALATED AND NOT HAS_GOODWILL) / NULLIF(COUNT_IF(NOT HAS_GOODWILL), 0) AS R_NONE,
           COUNT_IF(IS_ESCALATED AND HAS_GOODWILL) / NULLIF(COUNT_IF(HAS_GOODWILL), 0) AS R_GOODWILL
    FROM measured
    WHERE NOT IS_BILLING_ERROR_KIND AND OUTCOME = 'Improcedente' AND IS_DECIDED_ON_TIME
    GROUP BY 1
), late AS (
    -- the share taken further when answered late and on time, by outcome, goodwill and whether the customer had left
    SELECT OUTCOME, HAS_GOODWILL, AFTER_LEAVING,
           COUNT_IF(IS_ESCALATED AND NOT IS_DECIDED_ON_TIME) / NULLIF(COUNT_IF(NOT IS_DECIDED_ON_TIME), 0) AS R_LATE,
           COUNT_IF(IS_ESCALATED AND IS_DECIDED_ON_TIME) / NULLIF(COUNT_IF(IS_DECIDED_ON_TIME), 0) AS R_ON_TIME
    FROM measured
    GROUP BY 1, 2, 3
), d AS (
    SELECT d.*, d.KIND_CODE = 'POS_CESSACAO' AS AFTER_LEAVING,
           -- a candidate for the goodwill policy: a correct charge, rejected on time without a credit
           NOT d.IS_BILLING_ERROR_KIND AND d.OUTCOME = 'Improcedente' AND d.IS_DECIDED_ON_TIME AND NOT d.HAS_GOODWILL AS CANDIDATE,
           DECODE(d.KIND_CODE, 'PACOTES_DADOS', 4.63, 'ROAMING', LEAST(30, ROUND(d.CONTESTED_EUR / 2, 2)), d.CONTESTED_EUR) AS POLICY_CREDIT
    FROM SID_ANALYTICS.SEMANTIC.FCT_DISPUTE d
    WHERE COALESCE(d.CHANNEL, '') <> 'Livro de Reclamações'
)
SELECT d.OPENED_MONTH, d.KIND_CODE, ANY_VALUE(d.KIND), ANY_VALUE(d.IS_BILLING_ERROR_KIND),
       COUNT(*), COUNT_IF(d.OUTCOME = 'Improcedente'), COUNT_IF(d.HAS_GOODWILL), SUM(IFF(d.HAS_GOODWILL, d.CREDIT_EUR, 0)),
       COUNT_IF(d.CANDIDATE), SUM(IFF(d.CANDIDATE, d.POLICY_CREDIT, 0)),
       ROUND(COUNT_IF(d.CANDIDATE) * COALESCE(MAX(g.R_NONE) - MAX(g.R_GOODWILL), 0), 2),
       COUNT_IF(d.IS_DECIDED AND NOT d.IS_DECIDED_ON_TIME),
       ROUND(SUM(IFF(d.IS_DECIDED AND NOT d.IS_DECIDED_ON_TIME, GREATEST(0, COALESCE(l.R_LATE - l.R_ON_TIME, 0)), 0)), 2)
FROM d
LEFT JOIN gw g ON g.KIND_CODE = d.KIND_CODE
LEFT JOIN late l ON l.OUTCOME = d.OUTCOME AND l.HAS_GOODWILL = d.HAS_GOODWILL AND l.AFTER_LEAVING = d.AFTER_LEAVING
GROUP BY d.OPENED_MONTH, d.KIND_CODE;
