-- =============================================================================
-- Semantic layer: minimum term (SV_PRICING)
-- A residential bundle or a business plan commits the customer for 24 months (fidelização). When the
-- term ends the customer renews it for another 24 months with a loyalty discount only by a contract it
-- signs: a retention offer it accepts (Refidelização) or, for a large company or public body, the
-- renewal its account manager negotiates or a public procurement awards (Renovação do contrato);
-- otherwise it stays on without a commitment. How much does the term hold customers, what share renew,
-- and what happens in the months after a term ends without a renewal?
--   FCT_TERM_END            one row per renewal falling due on a customer's main contract in the data, the
--                           customer still with us 30 days before it (the last day a retention offer is
--                           made): renewed or not, how and with what discount, after which retention
--                           offer, and whether the customer left within a year. A renewal falls due every
--                           24 months from the main contract's start: when a commitment ends (Fim da
--                           fidelização) and, for a customer who did not renew, two years later again
--                           (Dois anos sem fidelização). 2xe_retention_return.sql reads it. The main
--                           contract is the customer's lowest-numbered contract that is not a renewal
--                           and, after a plan change, the contract signed the day after its subscription
--                           ended; only it renews, so a business customer's other lines keep their own
--                           sign-up contracts and are left out.
--   FCT_TERM_STATE_MONTH    each customer of a segment with minimum-term plans, month by month: in term,
--                           the month a term ends, after a term that ended without a renewal, or without a
--                           term (Floco, or after a move to it); whether they left that month, and any
--                           early-termination charge on the month's bill.
--   FCT_MINIMUM_TERM_MONTH  the same by month, segment and state: customers, leavers and the monthly rate.
--   FCT_TERM_END_CURVE      the 12 months after a commitment ends, renewed or not: customers and leavers.
-- Leaving counts voluntary exits only; a termination for non-payment has its own rule (2l). The month a
-- term ends is a state of its own: a customer who leaves that month before the renewal's first day never
-- shows a renewal in SID. The check grades each renewal and retention offer against its draw
-- (SID_RAW.SYNTH.W_CONTRACT_TERM) and each state's rate against the hazard the data was built with
-- (W_CHURN_MONTH); nothing here reads them.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_TERM_END: one row per renewal falling due on a customer's main contract.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_TERM_END (
    CUSTOMER_ID             NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    TERM_END_DATE           DATE         NOT NULL COMMENT 'Day the renewal falls due: the first day out of commitment (FCT_CONTRACT.COMMITMENT_END_DATE), or two years after a term end not renewed; a renewal starts that day',
    TERM_END_MONTH          DATE         NOT NULL COMMENT 'Its month',
    TERM_END_KIND           VARCHAR      NOT NULL COMMENT 'Fim da fidelização (a commitment ends) or Dois anos sem fidelização (two years out of term after a term end not renewed)',
    TERM_NUMBER             NUMBER(2,0)  NOT NULL COMMENT 'Which second anniversary of the main contract''s start: 1 for the end of its first term',
    SEGMENT_CODE            VARCHAR      NOT NULL COMMENT 'RES_BUNDLE, SOHO, SME, CORP or PUB',
    SEGMENT                 VARCHAR      NOT NULL COMMENT 'The segment in words, e.g. Residencial - pacotes fixos',
    SUBSCRIPTION_ID         NUMBER(38,0) NOT NULL COMMENT 'The main subscription',
    OFFERING_ID             NUMBER(38,0) COMMENT 'Its offering (DIM_OFFERING)',
    CONTRACT_ID             NUMBER(38,0) COMMENT 'The contract whose commitment ends (FCT_CONTRACT): a sign-up, a renewal or a contract signed at a plan change; NULL two years out of term',
    ENDING_CONTRACT_KIND    VARCHAR      COMMENT 'Contrato de adesão, Refidelização, Renovação do contrato or Renovação do período de fidelização (a plan renewed before the data)',
    IS_CUSTOMER_AT_TERM_END BOOLEAN      NOT NULL COMMENT 'Still a customer after the day: the renewals a renewal share is taken over',
    IS_RENEWED              BOOLEAN      NOT NULL COMMENT 'A renewal of the main subscription signed that day',
    RENEWAL_CONTRACT_ID     NUMBER(38,0) COMMENT 'The renewal (FCT_CONTRACT)',
    RENEWAL_KIND            VARCHAR      COMMENT 'Refidelização (accepted from a retention offer) or Renovação do contrato (a large company''s or public body''s renewal by contract)',
    LOYALTY_DISCOUNT_PCT    NUMBER(5,4)  COMMENT 'Loyalty discount the renewal carries, from its terms, as a decimal',
    HAS_RETENTION_OFFER     BOOLEAN      NOT NULL COMMENT 'The retention team made an offer 30 to 90 days before the day',
    RETENTION_OFFER_ID      NUMBER(38,0) COMMENT 'SID CommunicationInteraction ID of the offer (OFR-...)',
    RETENTION_OFFER_DATE    DATE         COMMENT 'Day of the offer',
    IS_OFFER_ACCEPTED       BOOLEAN      COMMENT 'The offer was accepted (aceite)',
    CUSTOMER_UNTIL          DATE         COMMENT 'Day the customer left, if they did',
    CHURN_REASON            VARCHAR      COMMENT 'Why they left (DIM_CUSTOMER)',
    MONTHS_OBSERVED         NUMBER(2,0)  NOT NULL COMMENT 'Complete months of the data from the term-end month on, up to 12',
    LEFT_WITHIN_12M         BOOLEAN      NOT NULL COMMENT 'Left for a reason other than non-payment in the term-end month or the 11 after it',
    CONSTRAINT PK_FCT_TERM_END PRIMARY KEY (CUSTOMER_ID, TERM_END_DATE) RELY
) COMMENT = 'Minimum term: each renewal falling due on a customer''s main contract (a term end, or two years out of term), renewed or not, how, after which retention offer, and whether the customer left within a year'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_DAY, MAX(SNAPSHOT_DATE) AS DATA_END, MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_COMPLETE
    FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), d AS (
    SELECT CUSTOMER_ID, SEGMENT_CODE, SEGMENT, CUSTOMER_UNTIL, CHURN_REASON
    FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER WHERE SEGMENT_CODE IN ('RES_BUNDLE', 'SOHO', 'SME', 'CORP', 'PUB')
), k AS (
    -- the contracts that commit a subscription (a business service contract commits none)
    SELECT c.*, c.CONTRACT_NUMBER LIKE '%-R%' AS IS_RENEWAL, d.CUSTOMER_UNTIL
    FROM SID_ANALYTICS.SEMANTIC.FCT_CONTRACT c JOIN d ON d.CUSTOMER_ID = c.CUSTOMER_ID
    WHERE c.CONTRACT_KIND IN ('Contrato de adesão', 'Refidelização', 'Renovação do período de fidelização', 'Renovação do contrato')
      AND c.SUBSCRIPTION_ID IS NOT NULL
), first_ AS (
    -- the main contract: the customer's lowest-numbered contract that is not a renewal, with the day its subscription ended
    SELECT k.*, poi.VALID_FOR_END_DATE_TIME::DATE AS SUB_END
    FROM k JOIN SID_CORE.CUSTOMER.PRODUCT_OFFERING_INSTANCE poi ON poi.PRODUCT_OFFERING_INSTANCE_ID = k.SUBSCRIPTION_ID
    WHERE NOT k.IS_RENEWAL
    QUALIFY ROW_NUMBER() OVER (PARTITION BY k.CUSTOMER_ID ORDER BY k.SUBSCRIPTION_ID) = 1
), main_sub AS (
    SELECT CUSTOMER_ID, SUBSCRIPTION_ID FROM first_
    UNION
    -- after a plan change: the contract signed the day after the main subscription ended, the customer staying
    SELECT k.CUSTOMER_ID, k.SUBSCRIPTION_ID
    FROM first_ f
    JOIN k ON k.CUSTOMER_ID = f.CUSTOMER_ID AND NOT k.IS_RENEWAL AND k.SUBSCRIPTION_ID <> f.SUBSCRIPTION_ID
     AND f.SUB_END < COALESCE(f.CUSTOMER_UNTIL, '9999-12-31') AND k.SIGNED_DATE = DATEADD(day, 1, f.SUB_END)
), mk AS (
    SELECT k.* FROM k JOIN main_sub m ON m.CUSTOMER_ID = k.CUSTOMER_ID AND m.SUBSCRIPTION_ID = k.SUBSCRIPTION_ID
), chain AS (
    -- each main subscription from its first contract to the day its plan changed, if the subscription ended with the
    -- customer staying (a move to Floco signs no new contract)
    SELECT mk.CUSTOMER_ID, mk.SUBSCRIPTION_ID, mk.OFFERING_ID, mk.SIGNED_DATE AS CHAIN_START, mk.CUSTOMER_UNTIL,
           IFF(poi.VALID_FOR_END_DATE_TIME::DATE < COALESCE(mk.CUSTOMER_UNTIL, '9999-12-31'), DATEADD(day, 1, poi.VALID_FOR_END_DATE_TIME::DATE), NULL) AS CHANGE_DATE
    FROM mk JOIN SID_CORE.CUSTOMER.PRODUCT_OFFERING_INSTANCE poi ON poi.PRODUCT_OFFERING_INSTANCE_ID = mk.SUBSCRIPTION_ID
    WHERE NOT mk.IS_RENEWAL
), te AS (
    -- a renewal falls due every 24 months from the start, renewed last time or not: each such day in the data, the customer
    -- still with us 30 days before it (the last day a retention offer is made), in a month before the plan changed
    SELECT c.*, g.VALUE::INT AS TERM_NUMBER, DATEADD(month, 24 * g.VALUE::INT, c.CHAIN_START) AS DUE_DATE
    FROM chain c
    CROSS JOIN cal
    CROSS JOIN TABLE(FLATTEN(ARRAY_GENERATE_RANGE(1, 11))) g
    WHERE DATEADD(month, 24 * g.VALUE::INT, c.CHAIN_START) BETWEEN cal.FIRST_DAY AND cal.DATA_END
      AND COALESCE(c.CUSTOMER_UNTIL, '9999-12-31') > DATEADD(day, -30, DATEADD(month, 24 * g.VALUE::INT, c.CHAIN_START))
      AND (c.CHANGE_DATE IS NULL OR DATE_TRUNC(month, DATEADD(month, 24 * g.VALUE::INT, c.CHAIN_START)) < DATE_TRUNC(month, c.CHANGE_DATE))
), rn AS (
    -- renewals, with the loyalty discount their terms state: '... (desconto de fidelização de 7%)'
    SELECT mk.CONTRACT_ID, mk.CUSTOMER_ID, mk.SUBSCRIPTION_ID, mk.SIGNED_DATE, mk.CONTRACT_KIND,
           TRY_TO_NUMBER(REGEXP_SUBSTR(a.STATEMENT_OF_INTENT, 'desconto de fidelização de ([0-9]+)%', 1, 1, 'e', 1)) / 100 AS DISCOUNT_PCT
    FROM mk JOIN SID_CORE.COMMON.AGREEMENT a ON a.AGREEMENT_ID = mk.CONTRACT_ID
    WHERE mk.IS_RENEWAL
), ofr AS (
    -- the retention team's offers: 'Oferta de retenção no fim do período de fidelização | aceite'
    SELECT ci.COMMUNICATION_INTERACTION_ID, p.PARTY_ROLE_ID AS CUSTOMER_ID, TO_DATE(SPLIT_PART(ci.PERIOD, '/', 1)) AS OFFER_DATE,
           ci.DESCRIPTION LIKE '%| aceite' AS IS_ACCEPTED
    FROM SID_CORE.COMMON.COMMUNICATION_INTERACTION ci
    JOIN SID_CORE.COMMON.PARTY_ROLE_INVOLVED_IN_COMMUNICATION_INTERACTION p ON p.COMMUNICATION_INTERACTION_ID = ci.COMMUNICATION_INTERACTION_ID
    WHERE ci.ID LIKE 'OFR-%'
)
SELECT te.CUSTOMER_ID, te.DUE_DATE, DATE_TRUNC(month, te.DUE_DATE),
       IFF(e.CONTRACT_ID IS NOT NULL, 'Fim da fidelização', 'Dois anos sem fidelização'), te.TERM_NUMBER,
       d.SEGMENT_CODE, d.SEGMENT, te.SUBSCRIPTION_ID, te.OFFERING_ID, e.CONTRACT_ID, e.CONTRACT_KIND,
       COALESCE(te.CUSTOMER_UNTIL, '9999-12-31') > te.DUE_DATE,
       rn.CONTRACT_ID IS NOT NULL, rn.CONTRACT_ID, rn.CONTRACT_KIND, rn.DISCOUNT_PCT,
       o.COMMUNICATION_INTERACTION_ID IS NOT NULL, o.COMMUNICATION_INTERACTION_ID, o.OFFER_DATE, o.IS_ACCEPTED,
       te.CUSTOMER_UNTIL, d.CHURN_REASON,
       LEAST(12, GREATEST(0, DATEDIFF(month, DATE_TRUNC(month, te.DUE_DATE), cal.LAST_COMPLETE) + 1)),
       COALESCE(DATE_TRUNC(month, te.CUSTOMER_UNTIL) < DATEADD(month, 12, DATE_TRUNC(month, te.DUE_DATE))
                AND d.CHURN_REASON <> 'Cessação por incumprimento', FALSE)
FROM te
CROSS JOIN cal
JOIN d ON d.CUSTOMER_ID = te.CUSTOMER_ID
LEFT JOIN mk e ON e.CUSTOMER_ID = te.CUSTOMER_ID AND e.SUBSCRIPTION_ID = te.SUBSCRIPTION_ID AND e.COMMITMENT_END_DATE = te.DUE_DATE
LEFT JOIN rn ON rn.CUSTOMER_ID = te.CUSTOMER_ID AND rn.SUBSCRIPTION_ID = te.SUBSCRIPTION_ID AND rn.SIGNED_DATE = te.DUE_DATE
LEFT JOIN ofr o ON o.CUSTOMER_ID = te.CUSTOMER_ID AND o.OFFER_DATE BETWEEN DATEADD(day, -90, te.DUE_DATE) AND DATEADD(day, -30, te.DUE_DATE)
QUALIFY ROW_NUMBER() OVER (PARTITION BY te.CUSTOMER_ID, te.DUE_DATE ORDER BY o.OFFER_DATE DESC NULLS LAST, e.CONTRACT_ID) = 1;

-- -----------------------------------------------------------------------------
-- FCT_TERM_STATE_MONTH: each customer and month, the state of the main contract's minimum term.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_TERM_STATE_MONTH (
    MONTH_START             DATE         NOT NULL COMMENT 'Month',
    CUSTOMER_ID             NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER), with us on the last day of the month before',
    SEGMENT_CODE            VARCHAR      NOT NULL COMMENT 'RES_BUNDLE, SOHO, SME, CORP or PUB',
    TERM_STATE_ORDER        NUMBER(1,0)  NOT NULL COMMENT '1 to 4',
    TERM_STATE              VARCHAR      NOT NULL COMMENT 'Em fidelização, Mês do fim da fidelização, Após a fidelização (a term ended without a renewal) or Sem fidelização',
    MONTHS_SINCE_TERM_END   NUMBER(3,0)  COMMENT 'Months since the latest commitment end of the main contract (0 in its month); NULL before the first',
    IS_VOLUNTARY_LEAVER     BOOLEAN      NOT NULL COMMENT 'Left that month for a reason other than non-payment',
    IS_NONPAYMENT_LEAVER    BOOLEAN      NOT NULL COMMENT 'Left that month for non-payment (Cessação por incumprimento)',
    EXIT_FEE_EUR            NUMBER(10,2) NOT NULL COMMENT 'Early-termination charges on the bill of the month (Encargos de cessação antecipada), EUR before VAT',
    CONSTRAINT PK_FCT_TERM_STATE_MONTH PRIMARY KEY (CUSTOMER_ID, MONTH_START) RELY
) COMMENT = 'Minimum term: each customer and month, in term, in the month a term ends, after a term ended without a renewal, or without a term, and whether they left'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), d AS (
    SELECT CUSTOMER_ID, SEGMENT_CODE, CUSTOMER_UNTIL, CHURN_REASON
    FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER WHERE SEGMENT_CODE IN ('RES_BUNDLE', 'SOHO', 'SME', 'CORP', 'PUB')
), k AS (
    SELECT c.*, c.CONTRACT_NUMBER LIKE '%-R%' AS IS_RENEWAL, d.CUSTOMER_UNTIL
    FROM SID_ANALYTICS.SEMANTIC.FCT_CONTRACT c JOIN d ON d.CUSTOMER_ID = c.CUSTOMER_ID
    WHERE c.CONTRACT_KIND IN ('Contrato de adesão', 'Refidelização', 'Renovação do período de fidelização', 'Renovação do contrato')
      AND c.SUBSCRIPTION_ID IS NOT NULL
), first_ AS (
    SELECT k.*, poi.VALID_FOR_END_DATE_TIME::DATE AS SUB_END
    FROM k JOIN SID_CORE.CUSTOMER.PRODUCT_OFFERING_INSTANCE poi ON poi.PRODUCT_OFFERING_INSTANCE_ID = k.SUBSCRIPTION_ID
    WHERE NOT k.IS_RENEWAL
    QUALIFY ROW_NUMBER() OVER (PARTITION BY k.CUSTOMER_ID ORDER BY k.SUBSCRIPTION_ID) = 1
), main_sub AS (
    SELECT CUSTOMER_ID, SUBSCRIPTION_ID FROM first_
    UNION
    SELECT k.CUSTOMER_ID, k.SUBSCRIPTION_ID
    FROM first_ f
    JOIN k ON k.CUSTOMER_ID = f.CUSTOMER_ID AND NOT k.IS_RENEWAL AND k.SUBSCRIPTION_ID <> f.SUBSCRIPTION_ID
     AND f.SUB_END < COALESCE(f.CUSTOMER_UNTIL, '9999-12-31') AND k.SIGNED_DATE = DATEADD(day, 1, f.SUB_END)
), mk AS (
    -- the main contracts, each governing from the calendar month it starts in to the month its commitment ends; one cut
    -- short by a plan change governs no longer than its last month, and none governs from the month the plan changed
    SELECT k.CUSTOMER_ID, DATE_TRUNC(month, k.SIGNED_DATE) AS FROM_M, k.COMMITMENT_END_MONTH AS TO_M, k.ENDED_EARLY_DATE,
           k.ENDED_EARLY_DATE IS NOT NULL AND k.ENDED_EARLY_DATE < COALESCE(k.CUSTOMER_UNTIL, '9999-12-31') AS CUT_BY_CHANGE,
           IFF(poi.VALID_FOR_END_DATE_TIME::DATE < COALESCE(k.CUSTOMER_UNTIL, '9999-12-31'),
               DATE_TRUNC(month, DATEADD(day, 1, poi.VALID_FOR_END_DATE_TIME::DATE)), NULL) AS CHANGE_M
    FROM k
    JOIN main_sub m ON m.CUSTOMER_ID = k.CUSTOMER_ID AND m.SUBSCRIPTION_ID = k.SUBSCRIPTION_ID
    JOIN SID_CORE.CUSTOMER.PRODUCT_OFFERING_INSTANCE poi ON poi.PRODUCT_OFFERING_INSTANCE_ID = k.SUBSCRIPTION_ID
), cm AS (
    SELECT m.MONTH_START, m.CUSTOMER_ID, m.IS_CHURNED, d.SEGMENT_CODE, d.CHURN_REASON
    FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH m
    JOIN d ON d.CUSTOMER_ID = m.CUSTOMER_ID
    CROSS JOIN cal
    WHERE m.IS_ACTIVE_AT_START AND m.MONTH_START >= cal.FIRST_MONTH
), s AS (
    SELECT cm.MONTH_START, cm.CUSTOMER_ID, ANY_VALUE(cm.SEGMENT_CODE) AS SEGMENT_CODE, ANY_VALUE(cm.IS_CHURNED) AS IS_CHURNED,
           ANY_VALUE(cm.CHURN_REASON) AS CHURN_REASON,
           COALESCE(BOOLOR_AGG(NOT mk.CUT_BY_CHANGE AND mk.TO_M = cm.MONTH_START), FALSE) AS IS_END_MONTH,
           COALESCE(BOOLOR_AGG(mk.FROM_M <= cm.MONTH_START AND cm.MONTH_START < mk.TO_M
                               AND (NOT mk.CUT_BY_CHANGE OR cm.MONTH_START < DATE_TRUNC(month, DATEADD(day, 1, mk.ENDED_EARLY_DATE)))), FALSE) AS IS_IN_TERM,
           -- the latest main contract begun by the month ran its course: its term ended, no renewal followed, and the plan
           -- has not changed since
           COALESCE(MAX_BY(NOT mk.CUT_BY_CHANGE AND mk.TO_M <= cm.MONTH_START AND COALESCE(cm.MONTH_START < mk.CHANGE_M, TRUE), mk.FROM_M), FALSE) AS IS_AFTER_TERM,
           MAX(IFF(NOT mk.CUT_BY_CHANGE AND mk.TO_M <= cm.MONTH_START AND COALESCE(cm.MONTH_START < mk.CHANGE_M, TRUE), mk.TO_M, NULL)) AS LAST_END_MONTH
    FROM cm LEFT JOIN mk ON mk.CUSTOMER_ID = cm.CUSTOMER_ID AND mk.FROM_M <= cm.MONTH_START
    GROUP BY 1, 2
), fee AS (
    SELECT b.CUSTOMER_ID, b.BILL_MONTH, SUM(b.AMOUNT_EUR) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE b CROSS JOIN cal
    WHERE b.BILL_MONTH >= cal.FIRST_MONTH AND b.LINE_TYPE_CODE = 'RS-PENAL' AND NOT b.IS_CREDIT_NOTE
    GROUP BY 1, 2
)
SELECT s.MONTH_START, s.CUSTOMER_ID, s.SEGMENT_CODE,
       CASE WHEN s.IS_END_MONTH THEN 2 WHEN s.IS_IN_TERM THEN 1 WHEN s.IS_AFTER_TERM THEN 3 ELSE 4 END,
       CASE WHEN s.IS_END_MONTH THEN 'Mês do fim da fidelização' WHEN s.IS_IN_TERM THEN 'Em fidelização'
            WHEN s.IS_AFTER_TERM THEN 'Após a fidelização' ELSE 'Sem fidelização' END,
       DATEDIFF(month, s.LAST_END_MONTH, s.MONTH_START),
       s.IS_CHURNED AND COALESCE(s.CHURN_REASON, '') <> 'Cessação por incumprimento',
       s.IS_CHURNED AND COALESCE(s.CHURN_REASON, '') = 'Cessação por incumprimento',
       ROUND(COALESCE(f.EUR, 0), 2)
FROM s
LEFT JOIN fee f ON f.CUSTOMER_ID = s.CUSTOMER_ID AND f.BILL_MONTH = s.MONTH_START
ORDER BY s.MONTH_START, s.CUSTOMER_ID;

-- -----------------------------------------------------------------------------
-- FCT_MINIMUM_TERM_MONTH: by month, segment and state, customers and leavers.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_MINIMUM_TERM_MONTH (
    MONTH_START             DATE         NOT NULL COMMENT 'Month',
    IS_COMPLETE_MONTH       BOOLEAN      NOT NULL COMMENT 'FALSE for the month the data ends in: leavers are still to come',
    SEGMENT_CODE            VARCHAR      NOT NULL COMMENT 'RES_BUNDLE, SOHO, SME, CORP or PUB',
    SEGMENT                 VARCHAR      NOT NULL COMMENT 'The segment in words',
    TERM_STATE_ORDER        NUMBER(1,0)  NOT NULL COMMENT '1 to 4',
    TERM_STATE              VARCHAR      NOT NULL COMMENT 'Em fidelização, Mês do fim da fidelização, Após a fidelização or Sem fidelização',
    CUSTOMERS               NUMBER(9,0)  NOT NULL COMMENT 'Customers with us at the start of the month in that state',
    VOLUNTARY_LEAVERS       NUMBER(9,0)  NOT NULL COMMENT 'Of them, left in the month for a reason other than non-payment',
    NONPAYMENT_LEAVERS      NUMBER(9,0)  NOT NULL COMMENT 'Of them, terminated for non-payment',
    CHURN_RATE              NUMBER(9,6)  COMMENT 'Voluntary leavers over customers: the monthly churn rate',
    EXIT_FEES_EUR           NUMBER(12,2) NOT NULL COMMENT 'Early-termination charges billed for the month, EUR before VAT',
    CONSTRAINT PK_FCT_MINIMUM_TERM_MONTH PRIMARY KEY (MONTH_START, SEGMENT_CODE, TERM_STATE) RELY
) COMMENT = 'Minimum term: by month, segment and term state, customers, voluntary leavers and the monthly churn rate'
AS
SELECT s.MONTH_START, m.IS_COMPLETE, s.SEGMENT_CODE, ANY_VALUE(g.SEGMENT), s.TERM_STATE_ORDER, s.TERM_STATE,
       COUNT(*), COUNT_IF(s.IS_VOLUNTARY_LEAVER), COUNT_IF(s.IS_NONPAYMENT_LEAVER),
       ROUND(COUNT_IF(s.IS_VOLUNTARY_LEAVER) / COUNT(*), 6), SUM(s.EXIT_FEE_EUR)
FROM SID_ANALYTICS.SEMANTIC.FCT_TERM_STATE_MONTH s
JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH m ON m.MONTH_START = s.MONTH_START
JOIN (SELECT DISTINCT SEGMENT_CODE, SEGMENT FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER) g ON g.SEGMENT_CODE = s.SEGMENT_CODE
GROUP BY s.MONTH_START, m.IS_COMPLETE, s.SEGMENT_CODE, s.TERM_STATE_ORDER, s.TERM_STATE;

-- -----------------------------------------------------------------------------
-- FCT_TERM_END_CURVE: the 12 months after a term ends, renewed or not.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_TERM_END_CURVE (
    SEGMENT_CODE            VARCHAR      NOT NULL COMMENT 'RES_BUNDLE, SOHO, SME, CORP or PUB',
    SEGMENT                 VARCHAR      NOT NULL COMMENT 'The segment in words',
    IS_RENEWED              BOOLEAN      NOT NULL COMMENT 'The term was renewed on the day it ended',
    MONTHS_AFTER            NUMBER(2,0)  NOT NULL COMMENT 'Months after the term-end month, 1 to 12',
    CUSTOMERS               NUMBER(9,0)  NOT NULL COMMENT 'Customers whose term ended, still with us at the start of that month (complete months of the data only)',
    VOLUNTARY_LEAVERS       NUMBER(9,0)  NOT NULL COMMENT 'Of them, left in the month for a reason other than non-payment',
    CHURN_RATE              NUMBER(9,6)  COMMENT 'Voluntary leavers over customers',
    CONSTRAINT PK_FCT_TERM_END_CURVE PRIMARY KEY (SEGMENT_CODE, IS_RENEWED, MONTHS_AFTER) RELY
) COMMENT = 'Minimum term: the monthly churn rate in each of the 12 months after a commitment ends, renewed or not'
AS
SELECT t.SEGMENT_CODE, ANY_VALUE(t.SEGMENT), t.IS_RENEWED, DATEDIFF(month, t.TERM_END_MONTH, m.MONTH_START),
       COUNT(*), COUNT_IF(m.IS_CHURNED AND COALESCE(t.CHURN_REASON, '') <> 'Cessação por incumprimento'),
       ROUND(COUNT_IF(m.IS_CHURNED AND COALESCE(t.CHURN_REASON, '') <> 'Cessação por incumprimento') / COUNT(*), 6)
FROM SID_ANALYTICS.SEMANTIC.FCT_TERM_END t
JOIN SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH m ON m.CUSTOMER_ID = t.CUSTOMER_ID AND m.IS_ACTIVE_AT_START
 AND m.MONTH_START BETWEEN DATEADD(month, 1, t.TERM_END_MONTH) AND DATEADD(month, 12, t.TERM_END_MONTH)
JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH dm ON dm.MONTH_START = m.MONTH_START AND dm.IS_COMPLETE
WHERE t.IS_CUSTOMER_AT_TERM_END AND t.TERM_END_KIND = 'Fim da fidelização'
GROUP BY t.SEGMENT_CODE, t.IS_RENEWED, DATEDIFF(month, t.TERM_END_MONTH, m.MONTH_START);
