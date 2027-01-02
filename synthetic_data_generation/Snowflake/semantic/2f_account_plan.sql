-- =============================================================================
-- Semantic layer: the B2B account plan (SV_SALES)
-- One row per business customer active at the end of the data: what it holds of the three
-- business product families (mobile, fixed bundles, IoT / M2M) against the accounts of its
-- segment, the family to propose next and the offering most sold of it in the segment, what the
-- account bills, when its commitments end, how its service has been (SLA breaches, trouble
-- tickets, outages) and its open deals, with a renewal risk band on the commitment of its main
-- plan (the first subscription it contracted, which its renewals keep):
--   Alto   the main plan is out of its minimum term: nothing holds the account;
--   Médio  the main plan's minimum term ends within 6 months;
--   Baixo  the main plan is in its minimum term for more than 6 months.
-- Within a band, take the accounts in the order of the churn model's score (CHURN_PROBABILITY,
-- CHURN_DECILE) where they are scored (SOHO and SME with profiling consent). SLA breaches, tickets
-- and outages stay as context: they do not tell which accounts leave.
--   FCT_RENEWAL_RISK_TEST  both rules, this one and the one used before it (a commitment ending
--                          within 6 months after an SLA breach, three or more tickets or two or
--                          more outages in 12 months), on every month end from October 2025 to
--                          April 2026, against the accounts that left by their own choice in the
--                          six months after it.
-- The next family is the one it does not hold that most accounts of its segment hold (at least
-- 20% of them); none when it holds every family its peers hold. The potential is one
-- subscription of the proposed offering at its list price: a floor, not a forecast.
-- The check grades the main plan's term state against the one the data was built with, and the
-- test's leavers against the departures it was built to draw.
-- =============================================================================

CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_ACCOUNT_PLAN (
    CUSTOMER_ID              NUMBER(38,0) NOT NULL COMMENT 'Business customer (DIM_CUSTOMER)',
    SNAPSHOT_MONTH           DATE         NOT NULL COMMENT 'Month of the snapshot: the latest of the data',
    CUSTOMER_NUMBER          VARCHAR      NOT NULL COMMENT 'Customer number',
    ACCOUNT_NAME             VARCHAR      WITH TAG (SID_CORE.GOVERNANCE.PII = 'NAME') COMMENT 'Business name of the account',
    SEGMENT_CODE             VARCHAR      NOT NULL COMMENT 'SOHO, SME, CORP or PUB',
    SEGMENT                  VARCHAR      NOT NULL,
    DISTRICT                 VARCHAR,
    ACCOUNT_MANAGER          VARCHAR      COMMENT 'Account manager of its latest business deal; NULL when none',
    MOBILE_SUBSCRIPTIONS     NUMBER(9,0)  NOT NULL COMMENT 'Active postpaid mobile subscriptions',
    BUNDLE_SUBSCRIPTIONS     NUMBER(9,0)  NOT NULL COMMENT 'Active fixed bundles (multiple play)',
    IOT_SUBSCRIPTIONS        NUMBER(9,0)  NOT NULL COMMENT 'Active IoT / M2M subscriptions',
    FAMILIES_HELD            NUMBER(1,0)  NOT NULL COMMENT 'Business product families it holds, of the three',
    MRR_EUR                  NUMBER(12,2) COMMENT 'Billed in the latest complete month, before VAT, EUR',
    REVENUE_12M_EUR          NUMBER(14,2) COMMENT 'Billed in the 12 complete months to it, before VAT, EUR',
    NEXT_FAMILY              VARCHAR      COMMENT 'Family to propose next: Móvel pós-pago, Pacote multiple play or IoT / M2M; NULL when none',
    PEER_ADOPTION_PCT        NUMBER(5,1)  COMMENT 'Share of the segment''s accounts that hold that family (%)',
    NEXT_OFFERING_CODE       VARCHAR      COMMENT 'Offering of that family most held in the segment, e.g. SB_FIB1G_VOZ',
    NEXT_OFFERING            VARCHAR      COMMENT 'Its name, e.g. Snow Empresas Fibra 1 Giga + Voz',
    POTENTIAL_MRR_EUR        NUMBER(10,2) COMMENT 'One subscription of it at its list price, before VAT, EUR a month',
    NEXT_COMMITMENT_END      DATE         COMMENT 'Earliest end of a commitment in force',
    MONTHS_TO_RENEWAL        NUMBER(4,0)  COMMENT 'Months from the snapshot to that end',
    RENEWAL_FEE_EUR          NUMBER(12,2) COMMENT 'Monthly fees of the contracts whose commitment ends within 6 months, EUR',
    MAIN_SUBSCRIPTION_ID     NUMBER(38,0) COMMENT 'Its main plan: the first subscription it contracted (FCT_CONTRACT), which its renewals keep; NULL with no contract',
    MAIN_COMMITMENT_END      DATE         COMMENT 'End of the main plan''s current minimum term, or of its last one when it is out of term',
    MAIN_TERM_STATE          VARCHAR      NOT NULL COMMENT 'On the snapshot date: Fora de fidelização (out of its minimum term, or none), Termina em 6 meses or Em fidelização (the term ends later)',
    HAS_SLA                  BOOLEAN      NOT NULL COMMENT 'TRUE with a business SLA in force',
    SLA_TIER                 VARCHAR      COMMENT 'Ouro or Prata',
    SLA_BREACHES_12M         NUMBER(4,0)  NOT NULL COMMENT 'SLA months missed in the last 12 complete months',
    TICKETS_12M              NUMBER(6,0)  NOT NULL COMMENT 'Trouble tickets opened in the last 12 months',
    OUTAGES_12M              NUMBER(6,0)  NOT NULL COMMENT 'Incidents that reached it in the last 12 months (FCT_INCIDENT_CUSTOMER)',
    OPEN_DEALS               NUMBER(4,0)  NOT NULL COMMENT 'Business deals still in negotiation',
    OPEN_DEALS_MRR_EUR       NUMBER(12,2) COMMENT 'Their monthly recurring revenue, EUR',
    CHURN_PROBABILITY        NUMBER(6,4)  COMMENT 'Churn risk in the next two months from the churn model (SV_NEXT_BEST_ACTION), when scored: SOHO and SME with profiling consent',
    CHURN_DECILE             NUMBER(2,0)  COMMENT 'Its decile of the churn model''s score, 10 the riskiest; NULL when not scored',
    RENEWAL_RISK             VARCHAR      NOT NULL COMMENT 'Alto (main plan out of its minimum term), Médio (its term ends within 6 months) or Baixo (rule in the file header)',
    CONSTRAINT PK_FCT_ACCOUNT_PLAN PRIMARY KEY (CUSTOMER_ID) RELY
) COMMENT = 'B2B account plan: each active business account''s products against its segment, the next offer, revenue, renewals, service and open deals'
AS
WITH snap AS (
    SELECT MAX(MONTH_START) AS M FROM SID_ANALYTICS.SEMANTIC.FCT_SUBSCRIPTION_MONTH
), complete AS (
    SELECT MAX(MONTH_START) AS M FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH WHERE IS_COMPLETE
), subs AS (
    SELECT s.CUSTOMER_ID, o.PRODUCT_FAMILY, o.OFFERING_ID, o.OFFERING_CODE
    FROM SID_ANALYTICS.SEMANTIC.FCT_SUBSCRIPTION_MONTH s
    JOIN snap ON snap.M = s.MONTH_START
    JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING o ON o.OFFERING_ID = s.OFFERING_ID
    WHERE s.IS_ACTIVE_AT_END
), acct AS (
    SELECT c.CUSTOMER_ID, c.CUSTOMER_NUMBER, c.ACCOUNT_NAME, c.SEGMENT_CODE, c.SEGMENT, c.DISTRICT,
           COUNT_IF(s.PRODUCT_FAMILY = 'Móvel pós-pago') AS MOB, COUNT_IF(s.PRODUCT_FAMILY = 'Pacote multiple play') AS BUN,
           COUNT_IF(s.PRODUCT_FAMILY = 'IoT / M2M') AS IOT
    FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c
    JOIN subs s ON s.CUSTOMER_ID = c.CUSTOMER_ID
    WHERE c.IS_BUSINESS
    GROUP BY 1, 2, 3, 4, 5, 6
), peer AS (
    -- each segment's adoption of each family, and the offering of it most held in the segment
    SELECT a.SEGMENT_CODE, f.FAMILY,
           100 * COUNT_IF(IFF(f.FAMILY = 'Móvel pós-pago', a.MOB, IFF(f.FAMILY = 'Pacote multiple play', a.BUN, a.IOT)) > 0) / COUNT(*) AS ADOPTION
    FROM acct a
    CROSS JOIN (SELECT * FROM VALUES ('Móvel pós-pago'), ('Pacote multiple play'), ('IoT / M2M') AS v (FAMILY)) f
    GROUP BY 1, 2
), top_offer AS (
    SELECT a.SEGMENT_CODE, s.PRODUCT_FAMILY, s.OFFERING_ID, COUNT(*) AS N
    FROM subs s JOIN acct a ON a.CUSTOMER_ID = s.CUSTOMER_ID
    GROUP BY 1, 2, 3
    QUALIFY ROW_NUMBER() OVER (PARTITION BY a.SEGMENT_CODE, s.PRODUCT_FAMILY ORDER BY COUNT(*) DESC, s.OFFERING_ID) = 1
), next_family AS (
    SELECT a.CUSTOMER_ID, p.FAMILY, p.ADOPTION
    FROM acct a
    JOIN peer p ON p.SEGMENT_CODE = a.SEGMENT_CODE AND p.ADOPTION >= 20
     AND IFF(p.FAMILY = 'Móvel pós-pago', a.MOB, IFF(p.FAMILY = 'Pacote multiple play', a.BUN, a.IOT)) = 0
    QUALIFY ROW_NUMBER() OVER (PARTITION BY a.CUSTOMER_ID ORDER BY p.ADOPTION DESC, p.FAMILY) = 1
), revenue AS (
    SELECT r.CUSTOMER_ID, SUM(IFF(r.MONTH_START = complete.M, r.BILLED_NET_EUR, 0)) AS MRR, SUM(r.BILLED_NET_EUR) AS R12
    FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_REVENUE_MONTH r CROSS JOIN complete
    WHERE r.MONTH_START > DATEADD(month, -12, complete.M) AND r.MONTH_START <= complete.M
    GROUP BY 1
), contracts AS (
    SELECT k.CUSTOMER_ID, MIN(k.COMMITMENT_END_DATE) AS NEXT_END,
           SUM(IFF(k.COMMITMENT_END_DATE < DATEADD(month, 7, snap.M), k.MONTHLY_FEE_EUR, 0)) AS FEE_6M
    FROM SID_ANALYTICS.SEMANTIC.FCT_CONTRACT k CROSS JOIN snap
    WHERE k.IS_IN_FORCE AND k.COMMITMENT_END_DATE >= snap.M
    GROUP BY 1
), main AS (
    -- the main plan (the first subscription contracted; its renewals keep it) and its minimum term on the snapshot date: a
    -- contract holds from the day it was signed to the day its term ends, unless it ended early
    SELECT m.CUSTOMER_ID, m.SUBSCRIPTION_ID,
           BOOLOR_AGG(k.SIGNED_DATE <= d.SNAPSHOT_DATE AND d.SNAPSHOT_DATE < k.COMMITMENT_END_DATE
                      AND COALESCE(k.ENDED_EARLY_DATE, '9999-12-31') > d.SNAPSHOT_DATE) AS IN_TERM,
           MAX(IFF(k.SIGNED_DATE <= d.SNAPSHOT_DATE, LEAST(k.COMMITMENT_END_DATE, COALESCE(k.ENDED_EARLY_DATE, k.COMMITMENT_END_DATE)), NULL)) AS TERM_END
    FROM (SELECT CUSTOMER_ID, MIN(SUBSCRIPTION_ID) AS SUBSCRIPTION_ID FROM SID_ANALYTICS.SEMANTIC.FCT_CONTRACT WHERE SUBSCRIPTION_ID IS NOT NULL GROUP BY 1) m
    CROSS JOIN snap
    JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH d ON d.MONTH_START = snap.M
    JOIN SID_ANALYTICS.SEMANTIC.FCT_CONTRACT k ON k.SUBSCRIPTION_ID = m.SUBSCRIPTION_ID
    GROUP BY 1, 2
), sla AS (
    SELECT s.CUSTOMER_ID, ANY_VALUE(s.TIER) AS TIER FROM SID_ANALYTICS.SEMANTIC.DIM_SLA s WHERE s.STATUS = 'Em vigor' GROUP BY 1
), breaches AS (
    SELECT s.CUSTOMER_ID, COUNT_IF(m.IS_BREACH) AS N
    FROM SID_ANALYTICS.SEMANTIC.FCT_SLA_MONTH m JOIN SID_ANALYTICS.SEMANTIC.DIM_SLA s ON s.SLA_ID = m.SLA_ID CROSS JOIN complete
    WHERE m.IS_COMPLETE_MONTH AND m.MONTH_START > DATEADD(month, -12, complete.M) AND m.MONTH_START <= complete.M
    GROUP BY 1
), tickets AS (
    SELECT t.CUSTOMER_ID, COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET t CROSS JOIN snap
    WHERE t.OPENED_DATE >= DATEADD(month, -12, snap.M) GROUP BY 1
), outages AS (
    SELECT ic.CUSTOMER_ID, COUNT(*) AS N
    FROM SID_ANALYTICS.SEMANTIC.FCT_INCIDENT_CUSTOMER ic JOIN SID_ANALYTICS.SEMANTIC.FCT_INCIDENT i ON i.PROBLEM_ID = ic.PROBLEM_ID CROSS JOIN snap
    WHERE i.RAISED_DATE >= DATEADD(month, -12, snap.M) GROUP BY 1
), deals AS (
    SELECT CUSTOMER_ID, COUNT_IF(STATUS = 'Em negociação') AS OPEN_N, SUM(IFF(STATUS = 'Em negociação', MRR_EUR, 0)) AS OPEN_MRR,
           MAX_BY(ACCOUNT_MANAGER, OPEN_DATE) AS MANAGER
    FROM SID_ANALYTICS.SEMANTIC.FCT_OPPORTUNITY WHERE CUSTOMER_ID IS NOT NULL GROUP BY 1
), churn AS (
    SELECT CUSTOMER_ID, CHURN_PROBABILITY, CHURN_DECILE FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_SCORE
    QUALIFY ROW_NUMBER() OVER (PARTITION BY CUSTOMER_ID ORDER BY MONTH_START DESC) = 1
), x AS (
    SELECT a.*, nf.FAMILY AS NEXT_FAMILY, nf.ADOPTION, o.OFFERING_CODE, o.OFFERING, o.MONTHLY_PRICE_NET_EUR, rv.MRR, rv.R12,
           ct.NEXT_END, DATEDIFF(month, snap.M, ct.NEXT_END) AS MONTHS_TO_END, ct.FEE_6M, sl.TIER, COALESCE(br.N, 0) AS BREACHES,
           COALESCE(tk.N, 0) AS TICKETS, COALESCE(ou.N, 0) AS OUTAGES, COALESCE(dl.OPEN_N, 0) AS OPEN_N, dl.OPEN_MRR, dl.MANAGER,
           ch.CHURN_PROBABILITY, ch.CHURN_DECILE, mn.SUBSCRIPTION_ID AS MAIN_SUB, mn.TERM_END AS MAIN_END,
           CASE WHEN NOT COALESCE(mn.IN_TERM, FALSE) THEN 'Fora de fidelização'
                WHEN DATEDIFF(month, snap.M, DATE_TRUNC(month, mn.TERM_END)) <= 6 THEN 'Termina em 6 meses'
                ELSE 'Em fidelização' END AS MAIN_STATE,
           snap.M AS SNAPSHOT
    FROM acct a
    CROSS JOIN snap
    LEFT JOIN next_family nf ON nf.CUSTOMER_ID = a.CUSTOMER_ID
    LEFT JOIN top_offer t ON t.SEGMENT_CODE = a.SEGMENT_CODE AND t.PRODUCT_FAMILY = nf.FAMILY
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING o ON o.OFFERING_ID = t.OFFERING_ID
    LEFT JOIN revenue rv ON rv.CUSTOMER_ID = a.CUSTOMER_ID
    LEFT JOIN contracts ct ON ct.CUSTOMER_ID = a.CUSTOMER_ID
    LEFT JOIN sla sl ON sl.CUSTOMER_ID = a.CUSTOMER_ID
    LEFT JOIN breaches br ON br.CUSTOMER_ID = a.CUSTOMER_ID
    LEFT JOIN tickets tk ON tk.CUSTOMER_ID = a.CUSTOMER_ID
    LEFT JOIN outages ou ON ou.CUSTOMER_ID = a.CUSTOMER_ID
    LEFT JOIN deals dl ON dl.CUSTOMER_ID = a.CUSTOMER_ID
    LEFT JOIN churn ch ON ch.CUSTOMER_ID = a.CUSTOMER_ID
    LEFT JOIN main mn ON mn.CUSTOMER_ID = a.CUSTOMER_ID
)
SELECT CUSTOMER_ID, SNAPSHOT, CUSTOMER_NUMBER, ACCOUNT_NAME, SEGMENT_CODE, SEGMENT, DISTRICT, MANAGER, MOB, BUN, IOT,
       IFF(MOB > 0, 1, 0) + IFF(BUN > 0, 1, 0) + IFF(IOT > 0, 1, 0), ROUND(MRR, 2), ROUND(R12, 2),
       NEXT_FAMILY, ROUND(ADOPTION, 1), OFFERING_CODE, OFFERING, MONTHLY_PRICE_NET_EUR,
       NEXT_END, MONTHS_TO_END, ROUND(FEE_6M, 2), MAIN_SUB, MAIN_END, MAIN_STATE,
       TIER IS NOT NULL, TIER, BREACHES, TICKETS, OUTAGES, OPEN_N, ROUND(OPEN_MRR, 2),
       ROUND(CHURN_PROBABILITY, 4), CHURN_DECILE,
       DECODE(MAIN_STATE, 'Fora de fidelização', 'Alto', 'Termina em 6 meses', 'Médio', 'Baixo')
FROM x
-- within a band, the accounts the churn model scores riskiest first
ORDER BY DECODE(MAIN_STATE, 'Fora de fidelização', 1, 'Termina em 6 meses', 2, 3), CHURN_PROBABILITY DESC NULLS LAST, MRR DESC NULLS LAST;

-- -----------------------------------------------------------------------------
-- FCT_RENEWAL_RISK_TEST: both rules on every month end with 12 months of history behind it and 6
-- complete months after it, against the accounts that left by their own choice in those 6 months.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_RENEWAL_RISK_TEST (
    SNAPSHOT_MONTH     DATE         NOT NULL COMMENT 'Month whose end the accounts are banded on',
    RULE_CODE          VARCHAR      NOT NULL COMMENT 'FIDELIZACAO (the main plan''s commitment, the rule of FCT_ACCOUNT_PLAN) or ANTERIOR (the rule used before it)',
    RULE               VARCHAR      NOT NULL COMMENT 'Fidelização do plano principal or Regra anterior (a commitment ending within 6 months after service failures)',
    RISK_BAND          VARCHAR      NOT NULL COMMENT 'Alto, Médio or Baixo',
    BAND_ORDER         NUMBER(1,0)  NOT NULL COMMENT '1 Alto, 2 Médio, 3 Baixo',
    ACCOUNTS           NUMBER(9,0)  NOT NULL COMMENT 'Business accounts active at the month end in the band',
    LEFT_6M            NUMBER(9,0)  NOT NULL COMMENT 'Of them, left by their own choice (not for non-payment) in the 6 months after',
    LEAVE_RATE         NUMBER(9,6)  COMMENT 'Left over accounts (a decimal)',
    SNAPSHOT_ACCOUNTS  NUMBER(9,0)  NOT NULL COMMENT 'Business accounts active at the month end, every band',
    SNAPSHOT_LEFT      NUMBER(9,0)  NOT NULL COMMENT 'Of them, left by their own choice in the 6 months after',
    SHARE_OF_LEAVERS   NUMBER(9,6)  COMMENT 'The band''s share of those who left (a decimal): how many of the leavers the band would have flagged',
    LIFT               NUMBER(9,4)  COMMENT 'Its leave rate over the rate of every account',
    CONSTRAINT PK_FCT_RENEWAL_RISK_TEST PRIMARY KEY (SNAPSHOT_MONTH, RULE_CODE, RISK_BAND) RELY
) COMMENT = 'B2B account plan: the renewal risk bands of the main plan''s commitment and of the rule before it, on seven month ends, against the accounts that left in the six months after'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_COMPLETE FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), snaps AS (
    SELECT m.MONTH_START AS M FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH m CROSS JOIN cal
    WHERE m.MONTH_START >= DATEADD(month, 12, cal.FIRST_MONTH) AND m.MONTH_START <= DATEADD(month, -6, cal.LAST_COMPLETE)
), acc AS (
    SELECT s.M, cm.CUSTOMER_ID
    FROM snaps s
    JOIN SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH cm ON cm.MONTH_START = s.M AND cm.IS_ACTIVE_AT_END
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = cm.CUSTOMER_ID AND c.IS_BUSINESS
), main AS (
    SELECT CUSTOMER_ID, MIN(SUBSCRIPTION_ID) AS SUBSCRIPTION_ID FROM SID_ANALYTICS.SEMANTIC.FCT_CONTRACT WHERE SUBSCRIPTION_ID IS NOT NULL GROUP BY 1
), term AS (
    -- the main plan's minimum term on each month end, read as FCT_ACCOUNT_PLAN reads it
    SELECT a.M, a.CUSTOMER_ID,
           BOOLOR_AGG(k.SIGNED_DATE <= d.SNAPSHOT_DATE AND d.SNAPSHOT_DATE < k.COMMITMENT_END_DATE
                      AND COALESCE(k.ENDED_EARLY_DATE, '9999-12-31') > d.SNAPSHOT_DATE) AS IN_TERM,
           MAX(IFF(k.SIGNED_DATE <= d.SNAPSHOT_DATE, LEAST(k.COMMITMENT_END_DATE, COALESCE(k.ENDED_EARLY_DATE, k.COMMITMENT_END_DATE)), NULL)) AS TERM_END
    FROM acc a
    JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH d ON d.MONTH_START = a.M
    JOIN main mn ON mn.CUSTOMER_ID = a.CUSTOMER_ID
    JOIN SID_ANALYTICS.SEMANTIC.FCT_CONTRACT k ON k.SUBSCRIPTION_ID = mn.SUBSCRIPTION_ID
    GROUP BY 1, 2
), next_end AS (
    -- for the rule before: the earliest end of a commitment in force at the month end
    SELECT a.M, a.CUSTOMER_ID, MIN(k.COMMITMENT_END_DATE) AS NEXT_END
    FROM acc a
    JOIN SID_ANALYTICS.SEMANTIC.FCT_CONTRACT k ON k.CUSTOMER_ID = a.CUSTOMER_ID
    WHERE k.SIGNED_DATE <= LAST_DAY(a.M) AND k.COMMITMENT_END_DATE >= a.M AND COALESCE(k.ENDED_EARLY_DATE, '9999-12-31') > LAST_DAY(a.M)
    GROUP BY 1, 2
), breaches AS (
    SELECT a.M, a.CUSTOMER_ID, COUNT(*) AS N
    FROM acc a
    JOIN SID_ANALYTICS.SEMANTIC.DIM_SLA s ON s.CUSTOMER_ID = a.CUSTOMER_ID
    JOIN SID_ANALYTICS.SEMANTIC.FCT_SLA_MONTH m ON m.SLA_ID = s.SLA_ID AND m.IS_BREACH AND m.MONTH_START > DATEADD(month, -12, a.M) AND m.MONTH_START <= a.M
    GROUP BY 1, 2
), tickets AS (
    SELECT a.M, a.CUSTOMER_ID, COUNT(*) AS N
    FROM acc a
    JOIN SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET t
      ON t.CUSTOMER_ID = a.CUSTOMER_ID AND t.OPENED_DATE >= DATEADD(month, -12, a.M) AND t.OPENED_DATE <= LAST_DAY(a.M)
    GROUP BY 1, 2
), outages AS (
    SELECT a.M, a.CUSTOMER_ID, COUNT(*) AS N
    FROM acc a
    JOIN SID_ANALYTICS.SEMANTIC.FCT_INCIDENT_CUSTOMER ic ON ic.CUSTOMER_ID = a.CUSTOMER_ID
    JOIN SID_ANALYTICS.SEMANTIC.FCT_INCIDENT i
      ON i.PROBLEM_ID = ic.PROBLEM_ID AND i.RAISED_DATE >= DATEADD(month, -12, a.M) AND i.RAISED_DATE <= LAST_DAY(a.M)
    GROUP BY 1, 2
), gone AS (
    -- left by their own choice (any reason but non-payment) in the six months after the month end
    SELECT DISTINCT a.M, a.CUSTOMER_ID
    FROM acc a
    JOIN SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH cm
      ON cm.CUSTOMER_ID = a.CUSTOMER_ID AND cm.IS_CHURNED AND cm.MONTH_START BETWEEN DATEADD(month, 1, a.M) AND DATEADD(month, 6, a.M)
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = a.CUSTOMER_ID AND COALESCE(c.CHURN_REASON, '') <> 'Cessação por incumprimento'
), banded AS (
    SELECT a.M, a.CUSTOMER_ID, g.CUSTOMER_ID IS NOT NULL AS HAS_LEFT,
           CASE WHEN NOT COALESCE(t.IN_TERM, FALSE) THEN 'Alto' WHEN DATEDIFF(month, a.M, DATE_TRUNC(month, t.TERM_END)) <= 6 THEN 'Médio' ELSE 'Baixo' END AS BAND_NEW,
           CASE WHEN DATEDIFF(month, a.M, n.NEXT_END) <= 6 AND (COALESCE(b.N, 0) > 0 OR COALESCE(tk.N, 0) >= 3 OR COALESCE(o.N, 0) >= 2) THEN 'Alto'
                WHEN DATEDIFF(month, a.M, n.NEXT_END) <= 6 THEN 'Médio' ELSE 'Baixo' END AS BAND_OLD
    FROM acc a
    LEFT JOIN term t ON t.M = a.M AND t.CUSTOMER_ID = a.CUSTOMER_ID
    LEFT JOIN next_end n ON n.M = a.M AND n.CUSTOMER_ID = a.CUSTOMER_ID
    LEFT JOIN breaches b ON b.M = a.M AND b.CUSTOMER_ID = a.CUSTOMER_ID
    LEFT JOIN tickets tk ON tk.M = a.M AND tk.CUSTOMER_ID = a.CUSTOMER_ID
    LEFT JOIN outages o ON o.M = a.M AND o.CUSTOMER_ID = a.CUSTOMER_ID
    LEFT JOIN gone g ON g.M = a.M AND g.CUSTOMER_ID = a.CUSTOMER_ID
), r AS (
    SELECT M, 'FIDELIZACAO' AS RULE_CODE, BAND_NEW AS BAND, COUNT(*) AS N, COUNT_IF(HAS_LEFT) AS LEFT_N FROM banded GROUP BY 1, 2, 3
    UNION ALL
    SELECT M, 'ANTERIOR', BAND_OLD, COUNT(*), COUNT_IF(HAS_LEFT) FROM banded GROUP BY 1, 2, 3
), bands AS (
    -- every band of both rules on every month end, empty or not
    SELECT s.M, rc.RULE_CODE, bd.BAND
    FROM snaps s
    CROSS JOIN (SELECT column1 AS RULE_CODE FROM VALUES ('FIDELIZACAO'), ('ANTERIOR')) rc
    CROSS JOIN (SELECT column1 AS BAND FROM VALUES ('Alto'), ('Médio'), ('Baixo')) bd
), x AS (
    SELECT b.M, b.RULE_CODE, b.BAND, COALESCE(r.N, 0) AS N, COALESCE(r.LEFT_N, 0) AS LEFT_N,
           SUM(COALESCE(r.N, 0)) OVER (PARTITION BY b.M, b.RULE_CODE) AS ALL_N, SUM(COALESCE(r.LEFT_N, 0)) OVER (PARTITION BY b.M, b.RULE_CODE) AS ALL_LEFT
    FROM bands b LEFT JOIN r ON r.M = b.M AND r.RULE_CODE = b.RULE_CODE AND r.BAND = b.BAND
)
SELECT M, RULE_CODE, IFF(RULE_CODE = 'FIDELIZACAO', 'Fidelização do plano principal', 'Regra anterior'), BAND, DECODE(BAND, 'Alto', 1, 'Médio', 2, 3),
       N, LEFT_N, LEFT_N::FLOAT / NULLIF(N, 0), ALL_N, ALL_LEFT, LEFT_N::FLOAT / NULLIF(ALL_LEFT, 0),
       (LEFT_N::FLOAT / NULLIF(N, 0)) / NULLIF(ALL_LEFT::FLOAT / NULLIF(ALL_N, 0), 0)
FROM x
ORDER BY M, RULE_CODE, BAND;
