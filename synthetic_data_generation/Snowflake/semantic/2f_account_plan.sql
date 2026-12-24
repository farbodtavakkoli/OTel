-- =============================================================================
-- Semantic layer: the B2B account plan (SV_SALES)
-- One row per business customer active at the end of the data: what it holds of the three
-- business product families (mobile, fixed bundles, IoT / M2M) against the accounts of its
-- segment, the family to propose next and the offering most sold of it in the segment, what the
-- account bills, when its commitments end, how its service has been (SLA breaches, trouble
-- tickets, outages) and its open deals, with a renewal risk band:
--   Alto   a commitment ends within 6 months and the last 12 months had an SLA breach, three or
--          more trouble tickets, or two or more outages that reached it;
--   Médio  a commitment ends within 6 months, without those;
--   Baixo  no commitment ends within 6 months.
-- The next family is the one it does not hold that most accounts of its segment hold (at least
-- 20% of them); none when it holds every family its peers hold. The potential is one
-- subscription of the proposed offering at its list price: a floor, not a forecast.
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
    HAS_SLA                  BOOLEAN      NOT NULL COMMENT 'TRUE with a business SLA in force',
    SLA_TIER                 VARCHAR      COMMENT 'Ouro or Prata',
    SLA_BREACHES_12M         NUMBER(4,0)  NOT NULL COMMENT 'SLA months missed in the last 12 complete months',
    TICKETS_12M              NUMBER(6,0)  NOT NULL COMMENT 'Trouble tickets opened in the last 12 months',
    OUTAGES_12M              NUMBER(6,0)  NOT NULL COMMENT 'Incidents that reached it in the last 12 months (FCT_INCIDENT_CUSTOMER)',
    OPEN_DEALS               NUMBER(4,0)  NOT NULL COMMENT 'Business deals still in negotiation',
    OPEN_DEALS_MRR_EUR       NUMBER(12,2) COMMENT 'Their monthly recurring revenue, EUR',
    CHURN_PROBABILITY        NUMBER(6,4)  COMMENT 'Churn risk in the next two months from the churn model (SV_NEXT_BEST_ACTION), when scored: SOHO and SME with profiling consent',
    RENEWAL_RISK             VARCHAR      NOT NULL COMMENT 'Alto, Médio or Baixo (rule in the file header)',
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
    SELECT CUSTOMER_ID, CHURN_PROBABILITY FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_SCORE
    QUALIFY ROW_NUMBER() OVER (PARTITION BY CUSTOMER_ID ORDER BY MONTH_START DESC) = 1
), x AS (
    SELECT a.*, nf.FAMILY AS NEXT_FAMILY, nf.ADOPTION, o.OFFERING_CODE, o.OFFERING, o.MONTHLY_PRICE_NET_EUR, rv.MRR, rv.R12,
           ct.NEXT_END, DATEDIFF(month, snap.M, ct.NEXT_END) AS MONTHS_TO_END, ct.FEE_6M, sl.TIER, COALESCE(br.N, 0) AS BREACHES,
           COALESCE(tk.N, 0) AS TICKETS, COALESCE(ou.N, 0) AS OUTAGES, COALESCE(dl.OPEN_N, 0) AS OPEN_N, dl.OPEN_MRR, dl.MANAGER, ch.CHURN_PROBABILITY,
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
)
SELECT CUSTOMER_ID, SNAPSHOT, CUSTOMER_NUMBER, ACCOUNT_NAME, SEGMENT_CODE, SEGMENT, DISTRICT, MANAGER, MOB, BUN, IOT,
       IFF(MOB > 0, 1, 0) + IFF(BUN > 0, 1, 0) + IFF(IOT > 0, 1, 0), ROUND(MRR, 2), ROUND(R12, 2),
       NEXT_FAMILY, ROUND(ADOPTION, 1), OFFERING_CODE, OFFERING, MONTHLY_PRICE_NET_EUR,
       NEXT_END, MONTHS_TO_END, ROUND(FEE_6M, 2), TIER IS NOT NULL, TIER, BREACHES, TICKETS, OUTAGES, OPEN_N, ROUND(OPEN_MRR, 2),
       ROUND(CHURN_PROBABILITY, 4),
       CASE WHEN MONTHS_TO_END <= 6 AND (BREACHES > 0 OR TICKETS >= 3 OR OUTAGES >= 2) THEN 'Alto'
            WHEN MONTHS_TO_END <= 6 THEN 'Médio' ELSE 'Baixo' END
FROM x;
