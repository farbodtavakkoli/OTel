-- =============================================================================
-- Semantic layer: service assurance facts (SV_ASSURANCE)
-- How SnowTelco assures its services, rebuilt from SID: the business SLAs and how each month
-- measured against them, the KPI threshold crossings with the NOC alerts they raised, the
-- intents that state the objectives (TM Forum Intent Ontology v3, TR290 v3.8) with their
-- reports and the condition reports in them, and the service credits paid when an outage or
-- an SLA miss compensates the customer.
--
-- SID keeps an intent and an intent report as a Turtle expression (TMF921). The facts read
-- the TIO terms out of it: the owner and handler, the handling state, the events, and each
-- condition report with its result and observations (members, members affected, crossings,
-- compliant share, worst value). 90_checks.sql checks the parse is complete and that the
-- reports agree with the crossings, the SLA months and the daily KPIs they summarise.
-- SID's monthly SLA performance names the customer, not the agreement: each customer has one
-- SLA. A service credit is dated by the month it compensates, the month before its bill.
-- Month keys are NULL outside the reporting calendar (DIM_MONTH starts in October 2024).
-- =============================================================================

-- -----------------------------------------------------------------------------
-- DIM_SLA: one row per business SLA (CustomerServiceLevelAgreement), with its tier and the
-- objectives of its service level specification.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DIM_SLA (
    SLA_ID                  NUMBER(38,0) NOT NULL COMMENT 'SID CustomerServiceLevelAgreement ID',
    SLA_NUMBER              VARCHAR      NOT NULL COMMENT 'Agreement number, e.g. SLA-2025-00157959',
    CUSTOMER_ID             NUMBER(38,0) NOT NULL COMMENT 'Customer holding the SLA (the party of its agreement role)',
    TIER                    VARCHAR      NOT NULL COMMENT 'Ouro (corporate and public-sector customers) or Prata (SMEs that buy it)',
    TARGET_AVAILABILITY_PCT NUMBER(6,3)  NOT NULL COMMENT 'Monthly availability objective of the fibre access (%), força maior excluded',
    RESTORE_TARGET_HOURS    NUMBER(5,1)  NOT NULL COMMENT 'Longest restore time the SLA allows (h)',
    OFFERING                VARCHAR      COMMENT 'Business fibre offering the SLA covers',
    STATUS                  VARCHAR      NOT NULL COMMENT 'Em vigor (in force) or Cessado (ended)',
    START_DATE              DATE         NOT NULL,
    END_DATE                DATE         COMMENT 'Day the SLA ended; NULL while in force',
    CONSTRAINT PK_DIM_SLA PRIMARY KEY (SLA_ID) RELY
) COMMENT = 'Business SLAs (CustomerServiceLevelAgreement): tier, availability and restore objectives, offering'
AS
WITH obj AS (
    SELECT SERVICE_LEVEL_SPECIFICATION_ID,
           MAX(IFF(CONFORMANCE_COMPARATOR = '>=', CONFORMANCE_TARGET::FLOAT, NULL)) AS TARGET_PCT,
           MAX(IFF(CONFORMANCE_COMPARATOR = '<=', CONFORMANCE_TARGET::FLOAT, NULL)) AS RESTORE_H
    FROM SID_ANALYTICS.COMMON.SERVICE_LEVEL_OBJECTIVE
    GROUP BY 1
)
SELECT a.CUSTOMER_SERVICE_LEVEL_AGREEMENT_ID, a.DOCUMENT_NUMBER, c.CUSTOMER_ID, REGEXP_SUBSTR(sp.NAME, '(Ouro|Prata)$'),
       obj.TARGET_PCT, obj.RESTORE_H, o.OFFERING, a.STATUS, a.VALID_FOR_START_DATE_TIME::DATE, a.VALID_FOR_END_DATE_TIME::DATE
FROM SID_ANALYTICS.CUSTOMER.CUSTOMER_SERVICE_LEVEL_AGREEMENT a
JOIN SID_ANALYTICS.COMMON.LEGALY_BINDING_AGREEMENT_SPECIFICATION sp
  ON sp.LEGALY_BINDING_AGREEMENT_SPECIFICATION_ID = a.LEGALY_BINDING_AGREEMENT_SPECIFICATION_ID
JOIN SID_CORE.COMMON.AGREEMENT_INVOLVES ai ON ai.AGREEMENT_ID = a.CUSTOMER_SERVICE_LEVEL_AGREEMENT_ID
JOIN SID_ANALYTICS.ENGAGED_PARTY.AGREEMENT_ROLE ar ON ar.AGREEMENT_ROLE_ID = ai.AGREEMENT_ROLE_ID
JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.PARTY_ID = ar.PARTY_ID
JOIN SID_ANALYTICS.COMMON.SERVICE_LEVEL_AGREEMENT_ITEM it ON it.AGREEMENT_ID = a.CUSTOMER_SERVICE_LEVEL_AGREEMENT_ID
JOIN SID_ANALYTICS.COMMON.SERV_LEVEL_AGREEMENT_ITEM_QUALITY_MEASURED_USING q ON q.SERVICE_LEVEL_AGREEMENT_ITEM_ID = it.SERVICE_LEVEL_AGREEMENT_ITEM_ID
JOIN obj ON obj.SERVICE_LEVEL_SPECIFICATION_ID = q.SERVICE_LEVEL_SPECIFICATION_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING o ON o.OFFERING_ID = it.PRODUCT_OFFERING_ID;

-- -----------------------------------------------------------------------------
-- FCT_SLA_MONTH: one row per SLA and month (Performance of the specification PS-SLA-MES) with
-- its nine indicators, the objectives it breached (SID records the breached indicators of
-- complete months only), the breach notice and the força maior notice.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SLA_MONTH (
    SLA_MONTH_ID             NUMBER(38,0) NOT NULL COMMENT 'SID Performance ID',
    SLA_ID                   NUMBER(38,0) NOT NULL COMMENT 'SLA measured',
    MONTH_START              DATE         COMMENT 'Month measured; NULL before the reporting calendar starts',
    OLT_ID                   NUMBER(38,0) COMMENT 'OLT the fibre access is measured on (ResourcePerformanceMeasuredBy)',
    AVAILABILITY_PCT         NUMBER(7,3)  COMMENT 'Monthly availability of the access, força maior excluded (SLA-DISP)',
    AVAILABILITY_WITH_FM_PCT NUMBER(7,3)  COMMENT 'Monthly availability counting força maior (SLA-DISP-FM)',
    DOWN_MINUTES             NUMBER(9,0)  COMMENT 'Minutes of unavailability SnowTelco answers for (SLA-MIN-IND)',
    FORCE_MAJEURE_MINUTES    NUMBER(9,0)  COMMENT 'Minutes of unavailability from força maior, excluded from the SLA (SLA-MIN-FM)',
    INCIDENTS                NUMBER(5,0)  COMMENT 'Incidents SnowTelco answers for (SLA-INCID)',
    MTTR_HOURS               NUMBER(7,2)  COMMENT 'Mean time to restore those incidents (h, SLA-MTTR); NULL in a month without one',
    MAX_RESTORE_HOURS        NUMBER(7,2)  COMMENT 'Longest restore of the month (h, SLA-REP-MAX)',
    MOBILE_AVAILABILITY_PCT  NUMBER(7,3)  COMMENT 'Availability of the radio site serving most of the customer''s mobile lines (SLA-DISP-MOVEL)',
    CREDIT_PCT               NUMBER(5,0)  COMMENT 'Credit the month earns, % of the monthly fee (SLA-CREDITO): at most 30 on the tier''s terms, up to the SLA''s own cap on negotiated ones',
    IS_COMPLETE_MONTH        BOOLEAN      NOT NULL COMMENT 'FALSE for the current, partial month: its values are provisional and no breach is judged',
    IS_AVAILABILITY_BREACH   BOOLEAN      COMMENT 'Availability under the objective; NULL in the partial month',
    IS_RESTORE_BREACH        BOOLEAN      COMMENT 'A restore longer than the objective; NULL in the partial month',
    IS_BREACH                BOOLEAN      COMMENT 'Either objective missed; NULL in the partial month',
    HAS_FORCE_MAJEURE        BOOLEAN      NOT NULL COMMENT 'TRUE when força maior minutes were excluded',
    FORCE_MAJEURE_EVENT      VARCHAR      COMMENT 'Event the força maior notice names, e.g. Tempestade Kristin',
    BREACH_NOTICE_NUMBER     VARCHAR      COMMENT 'Breach notice sent to the customer, e.g. AV-SLA-202504-157959',
    BREACH_NOTICE_DATE       DATE         COMMENT 'Day the breach notice went out (third working day of the next month)',
    CONSTRAINT PK_FCT_SLA_MONTH PRIMARY KEY (SLA_MONTH_ID) RELY
) COMMENT = 'SLA months (Performance): availability, incidents and restore times against the objectives, breaches, notices, força maior'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), perf AS (
    SELECT p.PERFORMANCE_ID, p.PARTY_ROLE_ID AS CUSTOMER_ID, p.INTERVAL_TIME::DATE AS MONTH_START
    FROM SID_CORE.COMMON.PERFORMANCE p
    JOIN SID_CORE.COMMON.PERFORMANCE_SPECIFICATION_DEFINES d ON d.PERFORMANCE_ID = p.PERFORMANCE_ID
    JOIN SID_ANALYTICS.RESOURCE.PERFORMANCE_SPECIFICATION s ON s.PERFORMANCE_SPECIFICATION_ID = d.PERFORMANCE_SPECIFICATION_ID
    WHERE s.ID = 'PS-SLA-MES'
), ind AS (
    SELECT i.PERFORMANCE_ID, s.ID AS CODE, TRY_TO_DOUBLE(i.VALUE) AS V, i.PERFORMANCE_INDICATOR_ID, b.PERFORMANCE_INDICATOR_ID IS NOT NULL AS BREACHED
    FROM SID_CORE.COMMON.PERFORMANCE_INDICATOR i
    JOIN SID_CORE.COMMON.PERFORMANCE_INDICATOR_SPEC_DEFINES d ON d.PERFORMANCE_INDICATOR_ID = i.PERFORMANCE_INDICATOR_ID
    JOIN SID_CORE.COMMON.PERFORMANCE_INDICATOR_SPECIFICATION s ON s.PERFORMANCE_INDICATOR_SPECIFICATION_ID = d.PERFORMANCE_INDICATOR_SPECIFICATION_ID
    LEFT JOIN (SELECT DISTINCT PERFORMANCE_INDICATOR_ID FROM SID_CORE.COMMON.PERFORMANCE_INDICATOR_RESULTS_IN) b
      ON b.PERFORMANCE_INDICATOR_ID = i.PERFORMANCE_INDICATOR_ID
    WHERE s.ID LIKE 'SLA-%'
), v AS (
    SELECT PERFORMANCE_ID,
           MAX(IFF(CODE = 'SLA-DISP', V, NULL)) AS AV, MAX(IFF(CODE = 'SLA-DISP-FM', V, NULL)) AS AV_FM,
           MAX(IFF(CODE = 'SLA-MIN-IND', V, NULL)) AS DOWN_MIN, MAX(IFF(CODE = 'SLA-MIN-FM', V, NULL)) AS FM_MIN,
           MAX(IFF(CODE = 'SLA-INCID', V, NULL)) AS INCIDENTS, MAX(IFF(CODE = 'SLA-MTTR', V, NULL)) AS MTTR,
           MAX(IFF(CODE = 'SLA-REP-MAX', V, NULL)) AS MAX_RESTORE, MAX(IFF(CODE = 'SLA-DISP-MOVEL', V, NULL)) AS MOBILE_AV,
           MAX(IFF(CODE = 'SLA-CREDITO', V, NULL)) AS CREDIT_PCT,
           BOOLOR_AGG(BREACHED AND CODE = 'SLA-DISP') AS AV_BREACH, BOOLOR_AGG(BREACHED AND CODE = 'SLA-REP-MAX') AS RS_BREACH
    FROM ind
    GROUP BY 1
), notice AS (
    SELECT ind.PERFORMANCE_ID, n.ID, n.START_DATE::DATE AS SENT
    FROM SID_ANALYTICS.COMMON.CONSEQUENCE_PERFORMANCE_NOTIFICATION n
    JOIN ind ON ind.PERFORMANCE_INDICATOR_ID = n.PERFORMANCE_INDICATOR_ID
    WHERE n.ID LIKE 'AV-SLA-%'
), fm AS (
    SELECT ind.PERFORMANCE_ID, REGEXP_SUBSTR(n.DESCRIPTION, '^Força maior no SLA [A-Za-z]+ de [0-9/]+: (.+) causou [0-9]+ min', 1, 1, 'e', 1) AS EVENT
    FROM SID_ANALYTICS.COMMON.PERFORMANCE_NOTIFICATION n
    JOIN ind ON ind.PERFORMANCE_INDICATOR_ID = n.PERFORMANCE_INDICATOR_ID
    WHERE n.ID LIKE 'FM-SLA-%'
)
SELECT p.PERFORMANCE_ID, s.SLA_ID,
       IFF(p.MONTH_START BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, p.MONTH_START, NULL), olt.RESOURCE_ID,
       v.AV, v.AV_FM, v.DOWN_MIN, v.FM_MIN, v.INCIDENTS, v.MTTR, v.MAX_RESTORE, v.MOBILE_AV, v.CREDIT_PCT,
       COALESCE(m.IS_COMPLETE, FALSE),
       IFF(COALESCE(m.IS_COMPLETE, FALSE), v.AV_BREACH, NULL), IFF(COALESCE(m.IS_COMPLETE, FALSE), v.RS_BREACH, NULL),
       IFF(COALESCE(m.IS_COMPLETE, FALSE), v.AV_BREACH OR v.RS_BREACH, NULL),
       COALESCE(v.FM_MIN > 0, FALSE), fm.EVENT, nt.ID, nt.SENT
FROM perf p
CROSS JOIN cal
JOIN SID_ANALYTICS.SEMANTIC.DIM_SLA s ON s.CUSTOMER_ID = p.CUSTOMER_ID
JOIN v ON v.PERFORMANCE_ID = p.PERFORMANCE_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH m ON m.MONTH_START = p.MONTH_START
LEFT JOIN SID_CORE.COMMON.RESOURCE_PERFORMANCE_MEASURED_BY olt ON olt.PERFORMANCE2_ID = p.PERFORMANCE_ID
LEFT JOIN notice nt ON nt.PERFORMANCE_ID = p.PERFORMANCE_ID
LEFT JOIN fm ON fm.PERFORMANCE_ID = p.PERFORMANCE_ID;

-- -----------------------------------------------------------------------------
-- FCT_THRESHOLD_CROSSING: one row per KPI value that crossed a threshold rule
-- (MetricMeasureThresholdRule), under the most severe rule it crossed, with the member it was
-- measured on, what the crossing triggers and the NOC alert it raised (the start or the
-- escalation of a run of major or critical crossings).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_THRESHOLD_CROSSING (
    CROSSING_ID       NUMBER(38,0)  NOT NULL COMMENT 'SID MetricMeasureThresholdRule ID',
    THRESHOLD_RULE_ID NUMBER(38,0)  NOT NULL COMMENT 'Rule crossed (DIM_THRESHOLD_RULE): the most severe the value crossed',
    MEASURED_AT       TIMESTAMP_NTZ NOT NULL COMMENT 'Start of the day or hour measured, Lisbon time',
    CROSSING_DATE     DATE          NOT NULL COMMENT 'Day measured',
    MONTH_START       DATE          COMMENT 'Month of the day; NULL before the reporting calendar starts',
    MEASURED_VALUE    FLOAT         COMMENT 'Value measured, in the KPI''s unit',
    RESOURCE_KIND     VARCHAR       NOT NULL COMMENT 'Célula rádio, OLT, Ligação de backhaul or Fila do contact center',
    RESOURCE_ID       NUMBER(38,0)  NOT NULL COMMENT 'Cell, OLT, backhaul link or queue measured',
    RESOURCE_NAME     VARCHAR       COMMENT 'Cell name, OLT code, backhaul code or queue name',
    CELL_TECHNOLOGY   VARCHAR       COMMENT 'Radio layer of a cell: LTE, NR 3,5 GHz or NR 700 MHz',
    SITE_ID           NUMBER(38,0)  COMMENT 'Radio site of a cell or of a backhaul link',
    SITE_CODE         VARCHAR,
    DISTRICT          VARCHAR       COMMENT 'District of the site or OLT; NULL for queues',
    CONSEQUENCE_CODE  VARCHAR       COMMENT 'What the crossing triggers: NOC-P1, NOC-P2, ENG-QOS, PLAN-CAP or CC-WFM',
    IS_NOC_ALERT      BOOLEAN       NOT NULL COMMENT 'TRUE when the crossing raised a NOC threshold alert',
    NOC_ALERT_NUMBER  VARCHAR       COMMENT 'NOC alert ID, e.g. TCA-2025042812-...',
    NOC_ALERT_TS      TIMESTAMP_NTZ COMMENT 'When the NOC alert was sent, Lisbon time',
    CONSTRAINT PK_FCT_THRESHOLD_CROSSING PRIMARY KEY (CROSSING_ID) RELY
) COMMENT = 'KPI threshold crossings (MetricMeasureThresholdRule): rule, member, value, consequence and the NOC alerts raised'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), x AS (
    SELECT t.METRIC_MEASURE_THRESHOLD_RULE_ID AS CROSSING_ID, d.METRIC_DEF_MEASURE_THRESHOLD_ID AS RULE_ID,
           TO_TIMESTAMP_NTZ(g.MEASURE_DATE_TIME) AS TS, TRY_TO_DOUBLE(m.VALUE) AS V, m.ROOT_ENTITY_ID AS RES_ID,
           mc.METRIC_MEASURE_CONSEQUENCE_ID AS CONSEQ_ID, c.ID AS CONSEQ_CODE
    FROM SID_CORE.COMMON.METRIC_MEASURE_THRESHOLD_RULE t
    JOIN SID_CORE.COMMON.METRIC_MEASURE m ON m.METRIC_MEASURE_ID = t.METRIC_MEASURE_ID
    JOIN SID_CORE.COMMON.METRIC_MEASURE_GROUP g ON g.METRIC_MEASURE_GROUP_ID = m.METRIC_MEASURE_GROUP_ID
    JOIN SID_CORE.COMMON.METRIC_DEF_MEASURE_THRESHOLD_DESCRIBES d ON d.METRIC_MEASURE_THRESHOLD_ID = t.METRIC_MEASURE_THRESHOLD_RULE_ID
    LEFT JOIN SID_CORE.COMMON.METRIC_MEASURE_CONSEQUENCE mc ON mc.METRIC_MEASURE_THRESHOLD_RULE_ID = t.METRIC_MEASURE_THRESHOLD_RULE_ID
    LEFT JOIN SID_CORE.COMMON.METRIC_DEF_MEASURE_CONSEQUENCE_DESCRIBES dc ON dc.METRIC_MEASURE_CONSEQUENCE_ID = mc.METRIC_MEASURE_CONSEQUENCE_ID
    LEFT JOIN SID_CORE.COMMON.METRIC_DEF_MEASURE_CONSEQUENCE c ON c.METRIC_DEF_MEASURE_CONSEQUENCE_ID = dc.METRIC_DEF_MEASURE_CONSEQUENCE_ID
), alert AS (
    SELECT METRIC_MEASURE_CONSEQUENCE_ID AS CONSEQ_ID, ID, START_DATE
    FROM SID_ANALYTICS.COMMON.CONSEQUENCE_METRIC_NOTIFICATION
    WHERE ID LIKE 'TCA-%'
)
SELECT x.CROSSING_ID, x.RULE_ID, x.TS, x.TS::DATE,
       IFF(DATE_TRUNC(month, x.TS) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, x.TS)::DATE, NULL), x.V,
       CASE WHEN ce.CELL_ID IS NOT NULL THEN 'Célula rádio' WHEN o.OLT_ID IS NOT NULL THEN 'OLT'
            WHEN bs.SITE_ID IS NOT NULL THEN 'Ligação de backhaul' WHEN q.QUEUE_ID IS NOT NULL THEN 'Fila do contact center' END,
       x.RES_ID, COALESCE(ce.CELL_NAME, o.OLT_CODE, bs.BACKHAUL_CODE, q.QUEUE_NAME),
       CASE WHEN ce.TECHNOLOGY = '4G' THEN 'LTE' WHEN ce.BAND = 'n78' THEN 'NR 3,5 GHz' WHEN ce.BAND = 'n28' THEN 'NR 700 MHz' END,
       COALESCE(cs.SITE_ID, bs.SITE_ID), COALESCE(cs.SITE_CODE, bs.SITE_CODE), COALESCE(cs.DISTRICT, bs.DISTRICT, o.DISTRICT),
       x.CONSEQ_CODE, a.ID IS NOT NULL, a.ID, a.START_DATE
FROM x
CROSS JOIN cal
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CELL ce ON ce.CELL_ID = x.RES_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE cs ON cs.SITE_ID = ce.SITE_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_OLT o ON o.OLT_ID = x.RES_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE bs ON bs.BACKHAUL_LINK_ID = x.RES_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_QUEUE q ON q.QUEUE_ID = x.RES_ID
LEFT JOIN alert a ON a.CONSEQ_ID = x.CONSEQ_ID;

-- -----------------------------------------------------------------------------
-- DIM_INTENT: one row per intent (TR290 icm:Intent): an SLA tier's business intent, a daily
-- KPI threshold rule set's intent, or a capacity alert's remediation. The owner and handler
-- (TR292 intent managers) are read from the expression; what the intent targets and the
-- intent a remediation derives from, from SID's ROOT_ENTITY_RELATIONSHIP. A remediation
-- carries its alert, its upgrade work order with the load before and after, and the most days
-- a targeted cell (or the link) was over the planning limit in the 30 days from go-live,
-- recounted from the daily KPIs.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DIM_INTENT (
    INTENT_ID                 NUMBER(38,0)  NOT NULL COMMENT 'SID Intent ID',
    INTENT_CODE               VARCHAR       NOT NULL COMMENT 'Intent code, e.g. INT-SLA-OURO, INT-KPI-PRB, INT-CAP-ALC-20250402-77',
    INTENT_NAME               VARCHAR       NOT NULL COMMENT 'Intent name, e.g. Ocupação de PRB na hora de ponta',
    DESCRIPTION               VARCHAR       COMMENT 'What the intent asks for',
    INTENT_KIND               VARCHAR       NOT NULL COMMENT 'Acordo de nível de serviço (one per SLA tier), Limiar de KPI (one per daily KPI threshold rule set) or Remediação de capacidade (one per capacity alert)',
    OWNER                     VARCHAR       NOT NULL COMMENT 'Intent manager that owns the intent (imo:owner): BusinessIntentManager, ServiceIntentManager or CapacityPlanningIntentManager',
    HANDLER                   VARCHAR       NOT NULL COMMENT 'Intent manager that handles it (imo:handler): ServiceIntentManager, RanIntentManager, FibreIntentManager, TransportIntentManager or CareIntentManager',
    HANDLING_STATE            VARCHAR       NOT NULL COMMENT 'State after the latest report: StateCompliant, StateDegraded or StateIntentReceived (accepted, nothing judged yet)',
    IS_COMPLIANT              BOOLEAN       COMMENT 'TRUE when the latest report found it compliant, FALSE when degraded; NULL before the first judgment',
    VALID_FROM                TIMESTAMP_NTZ NOT NULL COMMENT 'When the intent took effect, Lisbon time',
    VALID_TO                  TIMESTAMP_NTZ COMMENT 'When it ended (a remediation, once checked 30 days after go-live); NULL while in force',
    IS_ACTIVE                 BOOLEAN       NOT NULL COMMENT 'TRUE while in force at the end of the data',
    PARENT_INTENT_ID          NUMBER(38,0)  COMMENT 'Remediations: the KPI intent it derives from (PRB or backhaul)',
    PARENT_INTENT_CODE        VARCHAR       COMMENT 'e.g. INT-KPI-PRB',
    TARGET_COUNT              NUMBER(9,0)   NOT NULL COMMENT 'What the intent targets in SID: the SLA specification, resource specifications, queues, or a remediation''s cells or link',
    EXPECTATION_COUNT         NUMBER(3,0)   NOT NULL COMMENT 'Property expectations of the intent (icm:PropertyExpectation), its reporting expectation aside',
    CONDITION_COUNT           NUMBER(3,0)   NOT NULL COMMENT 'Conditions its expectations state (log:Condition)',
    ALERT_NUMBER              VARCHAR       COMMENT 'Remediations: the capacity alert of the quarterly review that raised it, e.g. ALC-20250402-77',
    ALERT_DATE                DATE          COMMENT 'Remediations: day the alert was raised',
    ALERT_HOT_DAYS            NUMBER(3,0)   COMMENT 'Remediations: days over the planning limit in the quarter reviewed, as the alert states',
    CAPACITY_KIND             VARCHAR       COMMENT 'Remediations: Rádio (the site''s 800/1800 MHz cells) or Backhaul (the site''s link)',
    SITE_ID                   NUMBER(38,0)  COMMENT 'Remediations: the radio site',
    SITE_CODE                 VARCHAR,
    DISTRICT                  VARCHAR       COMMENT 'Remediations: the site''s district',
    WORK_ORDER_ID             NUMBER(38,0)  COMMENT 'Remediations: the upgrade work order (FCT_NETWORK_WORK_ORDER); NULL while not yet done',
    WORK_ORDER_NUMBER         VARCHAR,
    GO_LIVE_DATE              DATE          COMMENT 'Remediations: night the upgrade went live',
    LOAD_BEFORE_30D_PCT       NUMBER(5,1)   COMMENT 'Remediations: average busy-hour PRB (radio) or link utilisation (backhaul) in the 30 days before go-live (%)',
    LOAD_AFTER_30D_PCT        NUMBER(5,1)   COMMENT 'The same in the 30 days from go-live (%)',
    MAX_DAYS_OVER_LIMIT_AFTER NUMBER(3,0)   COMMENT 'Remediations: most days a targeted cell (or the link) was over the planning limit in the 30 days from go-live; NULL until 30 days have passed',
    CONSTRAINT PK_DIM_INTENT PRIMARY KEY (INTENT_ID) RELY
) COMMENT = 'Intents (TR290 icm:Intent): SLA tiers, KPI threshold rule sets and capacity remediations, with owner, handler, state and targets'
AS
WITH i AS (
    SELECT INTENT_ID, ID, NAME, DESCRIPTION, EXPRESSION AS X, HANDLING_STATE,
           VALID_FOR_START_DATE_TIME AS VALID_FROM, VALID_FOR_END_DATE_TIME AS VALID_TO
    FROM SID_ANALYTICS.COMMON.INTENT
    WHERE ID LIKE 'INT-%'
), rel AS (
    SELECT r.ROOT_ENTITY_ID AS INTENT_ID, r.ROOT_ENTITY2_ID AS TARGET_ID, r.TYPE
    FROM SID_CORE.COMMON.ROOT_ENTITY_RELATIONSHIP r
    JOIN i ON i.INTENT_ID = r.ROOT_ENTITY_ID
    WHERE r.TYPE IN ('Alvo da intenção', 'Derivada da intenção')
), tgt AS (
    SELECT INTENT_ID, COUNT(*) AS N FROM rel WHERE TYPE = 'Alvo da intenção' GROUP BY 1
), parent AS (
    SELECT rel.INTENT_ID, p.INTENT_ID AS PARENT_ID, p.ID AS PARENT_CODE
    FROM rel JOIN i p ON p.INTENT_ID = rel.TARGET_ID
    WHERE rel.TYPE = 'Derivada da intenção'
), cap AS (
    -- A remediation's targets: the site's 800/1800 MHz cells, or the site's backhaul link.
    SELECT rel.INTENT_ID, rel.TARGET_ID, c.CELL_ID IS NOT NULL AS IS_CELL, COALESCE(c.SITE_ID, s.SITE_ID) AS SITE_ID
    FROM rel
    JOIN i ON i.INTENT_ID = rel.INTENT_ID AND i.ID LIKE 'INT-CAP-%'
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CELL c ON c.CELL_ID = rel.TARGET_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE s ON s.BACKHAUL_LINK_ID = rel.TARGET_ID
    WHERE rel.TYPE = 'Alvo da intenção'
), site AS (
    SELECT INTENT_ID, BOOLOR_AGG(IS_CELL) AS IS_RADIO, ANY_VALUE(SITE_ID) AS SITE_ID FROM cap GROUP BY 1
), alert AS (
    SELECT ID AS ALERT_NUMBER, START_DATE::DATE AS ALERT_DATE,
           TRY_TO_NUMBER(REGEXP_SUBSTR(DESCRIPTION, 'Revisão de capacidade: ([0-9]+) dias', 1, 1, 'e', 1)) AS HOT_DAYS
    FROM SID_ANALYTICS.COMMON.CONSEQUENCE_METRIC_NOTIFICATION
    WHERE ID LIKE 'ALC-%'
), wo AS (
    -- The upgrade work order references the alert (FCT_NETWORK_WORK_ORDER.ALERT_NUMBER).
    SELECT i.INTENT_ID, w.WORK_ORDER_ID, w.WORK_ORDER_NUMBER, w.WORK_DATE,
           COALESCE(w.PRB_BEFORE_30D, w.BH_UTIL_BEFORE_30D) AS BEFORE_30D, COALESCE(w.PRB_AFTER_30D, w.BH_UTIL_AFTER_30D) AS AFTER_30D
    FROM i JOIN SID_ANALYTICS.SEMANTIC.FCT_NETWORK_WORK_ORDER w ON w.ALERT_NUMBER = SUBSTR(i.ID, 9)
    WHERE i.ID LIKE 'INT-CAP-%'
), hot AS (
    -- Days over the planning limit per target in the 30 days from go-live, once they have passed.
    SELECT t.INTENT_ID, MAX(t.N) AS MAX_DAYS
    FROM (
        SELECT cap.INTENT_ID, cap.TARGET_ID, COUNT_IF(d.IS_CONGESTED) AS N
        FROM cap
        JOIN wo ON wo.INTENT_ID = cap.INTENT_ID
        JOIN SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY d ON d.CELL_ID = cap.TARGET_ID
         AND d.KPI_DATE BETWEEN wo.WORK_DATE AND DATEADD(day, 29, wo.WORK_DATE)
        WHERE cap.IS_CELL
        GROUP BY 1, 2
        UNION ALL
        SELECT cap.INTENT_ID, cap.TARGET_ID, COUNT_IF(d.IS_OVER_THRESHOLD)
        FROM cap
        JOIN wo ON wo.INTENT_ID = cap.INTENT_ID
        JOIN SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_DAY d ON d.LINK_ID = cap.TARGET_ID
         AND d.KPI_DATE BETWEEN wo.WORK_DATE AND DATEADD(day, 29, wo.WORK_DATE)
        WHERE NOT cap.IS_CELL
        GROUP BY 1, 2
    ) t
    JOIN wo ON wo.INTENT_ID = t.INTENT_ID
    WHERE DATEADD(day, 30, wo.WORK_DATE) <= (SELECT MAX(SNAPSHOT_DATE) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)
    GROUP BY 1
)
SELECT i.INTENT_ID, i.ID, i.NAME, i.DESCRIPTION,
       CASE WHEN i.ID LIKE 'INT-SLA-%' THEN 'Acordo de nível de serviço' WHEN i.ID LIKE 'INT-KPI-%' THEN 'Limiar de KPI'
            WHEN i.ID LIKE 'INT-CAP-%' THEN 'Remediação de capacidade' END,
       REGEXP_SUBSTR(i.X, 'imo:owner st:([A-Za-z]+)', 1, 1, 'e', 1), REGEXP_SUBSTR(i.X, 'imo:handler st:([A-Za-z]+)', 1, 1, 'e', 1),
       i.HANDLING_STATE, IFF(i.HANDLING_STATE = 'StateIntentReceived', NULL, i.HANDLING_STATE = 'StateCompliant'),
       i.VALID_FROM, i.VALID_TO, i.VALID_TO IS NULL, pa.PARENT_ID, pa.PARENT_CODE,
       COALESCE(tg.N, 0),
       REGEXP_COUNT(i.X, 'a icm:PropertyExpectation ;'), REGEXP_COUNT(i.X, 'a log:Condition ;'),
       al.ALERT_NUMBER, al.ALERT_DATE, al.HOT_DAYS,
       CASE WHEN st.INTENT_ID IS NULL THEN NULL WHEN st.IS_RADIO THEN 'Rádio' ELSE 'Backhaul' END,
       st.SITE_ID, ds.SITE_CODE, ds.DISTRICT, wo.WORK_ORDER_ID, wo.WORK_ORDER_NUMBER, wo.WORK_DATE,
       wo.BEFORE_30D, wo.AFTER_30D, h.MAX_DAYS
FROM i
LEFT JOIN tgt tg ON tg.INTENT_ID = i.INTENT_ID
LEFT JOIN parent pa ON pa.INTENT_ID = i.INTENT_ID
LEFT JOIN alert al ON i.ID LIKE 'INT-CAP-%' AND al.ALERT_NUMBER = SUBSTR(i.ID, 9)
LEFT JOIN site st ON st.INTENT_ID = i.INTENT_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE ds ON ds.SITE_ID = st.SITE_ID
LEFT JOIN wo ON wo.INTENT_ID = i.INTENT_ID
LEFT JOIN hot h ON h.INTENT_ID = i.INTENT_ID;

-- -----------------------------------------------------------------------------
-- FCT_INTENT_REPORT: one row per intent report (TR290 icm:IntentReport). The stage comes from
-- the events it carries: imo:IntentAccepted (acceptance), the monthly timer it:MonthWithoutReport
-- (a month evaluated), st:ActionExecuted (a remediation's upgrade live), and otherwise the
-- 30-day verification of a remediation; imo:Complies or imo:Degrades mark a change of state.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_INTENT_REPORT (
    REPORT_ID             NUMBER(38,0)  NOT NULL COMMENT 'SID IntentReport ID',
    INTENT_ID             NUMBER(38,0)  NOT NULL COMMENT 'Intent reported on (DIM_INTENT)',
    REPORT_NUMBER         NUMBER(5,0)   NOT NULL COMMENT 'Number of the report for its intent, from 1 (icm:reportNumber)',
    REPORT_CODE           VARCHAR       NOT NULL COMMENT 'Report code, e.g. INT-KPI-PRB-R9',
    REPORT_TS             TIMESTAMP_NTZ NOT NULL COMMENT 'When the report was generated, Lisbon time',
    REPORT_DATE           DATE          NOT NULL,
    PERIOD_MONTH          DATE          COMMENT 'Month the report is about: the month observed for monthly reports, the month issued for the others; NULL outside the reporting calendar',
    REPORT_STAGE          VARCHAR       NOT NULL COMMENT 'Aceitação (intent accepted), Mensal (a month evaluated), Execução (a remediation''s upgrade live) or Verificação (a remediation checked 30 days after go-live)',
    HANDLING_STATE        VARCHAR       COMMENT 'Compliant or Degraded (icm:intentHandlingState); NULL when the report judged nothing (the acceptance of an SLA or KPI intent)',
    IS_COMPLIANT          BOOLEAN       COMMENT 'TRUE compliant, FALSE degraded, NULL not judged',
    STATE_EVENT           VARCHAR       COMMENT 'Complies or Degrades when the report records a change of state, the first judgment included (imo:Complies, imo:Degrades)',
    EXPECTATIONS_REPORTED NUMBER(3,0)   NOT NULL COMMENT 'Property expectation reports in it',
    EXPECTATIONS_NOT_MET  NUMBER(3,0)   NOT NULL COMMENT 'Of them, not met',
    CONDITIONS_REPORTED   NUMBER(3,0)   NOT NULL COMMENT 'Condition reports in it (FCT_INTENT_CONDITION)',
    CONDITIONS_NOT_MET    NUMBER(3,0)   NOT NULL COMMENT 'Of them, not met',
    SUMMARY               VARCHAR       COMMENT 'Summary, starting with the outcome: Accepted, Compliant or Degraded',
    CONSTRAINT PK_FCT_INTENT_REPORT PRIMARY KEY (REPORT_ID) RELY
) COMMENT = 'Intent reports (TR290 icm:IntentReport): stage, handling state, state changes and what was met'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), r AS (
    SELECT r.INTENT_REPORT_ID, r.INTENT_ID, r.REPORT_SEQUENCE_NUMBER, r.ID, r.REPORT_TIMESTAMP AS TS, r.DESCRIPTION, r.EXPRESSION AS X,
           CASE WHEN r.EXPRESSION LIKE '% a imo:IntentAccepted .%' THEN 'Aceitação'
                WHEN r.EXPRESSION LIKE '% a it:MonthWithoutReport .%' THEN 'Mensal'
                WHEN r.EXPRESSION LIKE '% a st:ActionExecuted .%' THEN 'Execução' ELSE 'Verificação' END AS STAGE,
           REGEXP_SUBSTR(r.EXPRESSION, 'icm:intentHandlingState imo:State([A-Za-z]+)', 1, 1, 'e', 1) AS STATE,
           COALESCE(TRY_TO_DATE(REGEXP_SUBSTR(r.EXPRESSION, 'Mês observado: ([0-9]{4}-[0-9]{2})', 1, 1, 'e', 1) || '-01'),
                    DATE_TRUNC(month, r.REPORT_TIMESTAMP)::DATE) AS PERIOD
    FROM SID_ANALYTICS.COMMON.INTENT_REPORT r
    JOIN SID_ANALYTICS.SEMANTIC.DIM_INTENT i ON i.INTENT_ID = r.INTENT_ID
)
SELECT r.INTENT_REPORT_ID, r.INTENT_ID, r.REPORT_SEQUENCE_NUMBER, r.ID, r.TS, r.TS::DATE,
       IFF(r.PERIOD BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, r.PERIOD, NULL), r.STAGE, r.STATE,
       IFF(r.STATE IS NULL, NULL, r.STATE = 'Compliant'),
       CASE WHEN r.X LIKE '% a imo:Complies .%' THEN 'Complies' WHEN r.X LIKE '% a imo:Degrades .%' THEN 'Degrades' END,
       REGEXP_COUNT(r.X, 'a icm:PropertyExpectationReport ;'),
       REGEXP_COUNT(r.X, 'a icm:PropertyExpectationReport ;\n    icm:about it:[A-Za-z0-9]+ ;\n    icm:result false'),
       REGEXP_COUNT(r.X, 'a icm:ConditionReport ;'), REGEXP_COUNT(r.X, ': not met" ;'), r.DESCRIPTION
FROM r CROSS JOIN cal;

-- -----------------------------------------------------------------------------
-- FCT_INTENT_CONDITION: one row per condition report in an intent report (TR290
-- icm:ConditionReport): the condition as the intent states it, its result, the members of its
-- target, and the observations (met:observed): members affected, crossings, the compliant
-- share and the worst value with the member it was measured on; for a remediation, the days
-- over the planning limit and the load before and after. The rule a KPI condition states is
-- the intent's it:rule<k>, a remediation's the one its it:origin names.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_INTENT_CONDITION (
    REPORT_ID           NUMBER(38,0) NOT NULL COMMENT 'Intent report (FCT_INTENT_REPORT)',
    CONDITION_KEY       VARCHAR      NOT NULL COMMENT 'Condition of the intent: c1, c2, c3 (a KPI intent''s conditions, one per radio layer where the rules split), availability or restoreTime (SLA), c1 (remediation)',
    THRESHOLD_RULE_ID   NUMBER(38,0) COMMENT 'Threshold rule the condition states (DIM_THRESHOLD_RULE): a KPI intent''s least severe limit or a remediation''s planning limit; NULL for SLA conditions',
    CONDITION_TEXT      VARCHAR      NOT NULL COMMENT 'The condition as the intent states it, e.g. Débito médio por utilizador (DL) de pelo menos 10 Mbit/s em cada célula LTE, todos os dias',
    IS_MET              BOOLEAN      NOT NULL COMMENT 'TRUE when every member met the condition in the period (icm:result)',
    MEMBERS             NUMBER(9,0)  COMMENT 'Members evaluated (icm:targetCount): cells, OLTs, backhaul links, queues, SLAs, or a remediation''s cells or link',
    MEMBERS_AFFECTED    NUMBER(9,0)  COMMENT 'KPI and SLA intents: members that broke the condition at least once in the period (st:membersAffected)',
    THRESHOLD_CROSSINGS NUMBER(9,0)  COMMENT 'KPI intents: crossings in the period, one per member and day (st:thresholdCrossings)',
    COMPLIANT_SHARE_PCT NUMBER(6,2)  COMMENT 'KPI and SLA intents: share of members that met the condition (%, st:membersCompliantShare)',
    WORST_VALUE         FLOAT        COMMENT 'Worst value of the period: a member''s day (KPI) or an SLA''s month (SLA)',
    WORST_UNIT          VARCHAR      COMMENT 'Unit of the worst value: %, Mbit/s, ms or h',
    WORST_RESOURCE_KIND VARCHAR      COMMENT 'KPI intents: what the worst value was measured on: cell, olt, backhaulLink or queue',
    WORST_RESOURCE_ID   NUMBER(38,0) COMMENT 'The cell, OLT, backhaul link or queue',
    DAYS_OVER_LIMIT     NUMBER(3,0)  COMMENT 'Remediations: days over the planning limit in the quarter reviewed (acceptance, execution), or the most in the 30 days after go-live (verification)',
    LOAD_BEFORE_30D_PCT NUMBER(5,1)  COMMENT 'Remediation verification: mean busy-hour load in the 30 days before go-live (%)',
    LOAD_AFTER_30D_PCT  NUMBER(5,1)  COMMENT 'The same in the 30 days after (%)',
    REASON              VARCHAR      COMMENT 'Why the condition was not met, as reported (icm:Reason)',
    CONSTRAINT PK_FCT_INTENT_CONDITION PRIMARY KEY (REPORT_ID, CONDITION_KEY) RELY
) COMMENT = 'Condition reports of the intent reports (TR290 icm:ConditionReport): result, members affected, crossings, worst value, reason'
AS
WITH r AS (
    SELECT r.INTENT_REPORT_ID, r.INTENT_ID, r.EXPRESSION AS X
    FROM SID_ANALYTICS.COMMON.INTENT_REPORT r
    JOIN SID_ANALYTICS.SEMANTIC.FCT_INTENT_REPORT f ON f.REPORT_ID = r.INTENT_REPORT_ID
), stmt AS (
    -- The report's condition, target and reason reports: a statement runs from its subject to
    -- the last line indented under it.
    SELECT r.INTENT_REPORT_ID, r.INTENT_ID, f.VALUE::VARCHAR AS S,
           REGEXP_SUBSTR(f.VALUE::VARCHAR, '^ir:([A-Za-z0-9]+) a icm:', 1, 1, 'e', 1) AS K,
           REGEXP_SUBSTR(f.VALUE::VARCHAR, '^ir:[A-Za-z0-9]+ a icm:([A-Za-z]+) ;', 1, 1, 'e', 1) AS KIND
    FROM r, LATERAL FLATTEN(REGEXP_SUBSTR_ALL(r.X, 'ir:[A-Za-z0-9]+ a icm:(ConditionReport|TargetReport|Reason) ;(\n    [^\n]*)+')) f
), intent_part AS (
    -- The intent's conditions (their labels) and the rule each states.
    SELECT i.INTENT_ID, REGEXP_SUBSTR(f.VALUE::VARCHAR, '^it:([A-Za-z0-9]+) a ', 1, 1, 'e', 1) AS K, f.VALUE::VARCHAR AS S
    FROM SID_ANALYTICS.COMMON.INTENT i,
         LATERAL FLATTEN(REGEXP_SUBSTR_ALL(i.EXPRESSION, 'it:[A-Za-z0-9]+ a (log:Condition|icm:Information) ;(\n    [^\n]*)+')) f
    WHERE i.ID LIKE 'INT-%'
), cond AS (
    SELECT INTENT_ID, K, REGEXP_SUBSTR(S, 'rdfs:label "([^"]*)"', 1, 1, 'e', 1) AS LABEL FROM intent_part WHERE S LIKE '% a log:Condition ;%'
), rule AS (
    SELECT INTENT_ID, IFF(K = 'origin', 'c1', 'c' || SUBSTR(K, 5)) AS K,
           REGEXP_SUBSTR(S, 'thresholdRule/([0-9]+)>', 1, 1, 'e', 1)::NUMBER AS RULE_ID
    FROM intent_part WHERE K = 'origin' OR K LIKE 'rule%'
), c AS (
    SELECT stmt.*, REGEXP_SUBSTR(S, 'icm:about it:([A-Za-z0-9]+) ;', 1, 1, 'e', 1) AS ABOUT
    FROM stmt WHERE KIND = 'ConditionReport'
)
SELECT c.INTENT_REPORT_ID, c.ABOUT, ru.RULE_ID, co.LABEL,
       REGEXP_SUBSTR(c.S, 'icm:result (true|false)', 1, 1, 'e', 1) = 'true',
       t.N,
       REGEXP_SUBSTR(c.S, 'st:membersAffected ; rdf:value "([0-9]+)"', 1, 1, 'e', 1)::NUMBER,
       REGEXP_SUBSTR(c.S, 'st:thresholdCrossings ; rdf:value "([0-9]+)"', 1, 1, 'e', 1)::NUMBER,
       REGEXP_SUBSTR(c.S, 'st:membersCompliantShare ; rdf:value "([0-9.]+)%"', 1, 1, 'e', 1)::NUMBER(6,2),
       REGEXP_SUBSTR(c.S, 'st:worstMemberDay[^]]*rdf:value "([0-9.]+)', 1, 1, 'e', 1)::FLOAT,
       NULLIF(REGEXP_SUBSTR(c.S, 'st:worstMemberDay[^]]*rdf:value "[0-9.]+([^"]*)"', 1, 1, 'e', 1), ''),
       REGEXP_SUBSTR(c.S, 'st:observedResource <https://snowtelco[.]example/([A-Za-z]+)/', 1, 1, 'e', 1),
       REGEXP_SUBSTR(c.S, 'st:observedResource <https://snowtelco[.]example/[A-Za-z]+/([0-9]+)>', 1, 1, 'e', 1)::NUMBER,
       REGEXP_SUBSTR(c.S, 'st:daysOverLimit(InReview|After) ; rdf:value "([0-9]+)"', 1, 1, 'e', 2)::NUMBER,
       REGEXP_SUBSTR(c.S, 'st:mean30DaysBefore ; met:observedMetric st:[A-Za-z]+ ; rdf:value "([0-9.]+)%"', 1, 1, 'e', 1)::NUMBER(5,1),
       REGEXP_SUBSTR(c.S, 'st:mean30DaysAfter ; met:observedMetric st:[A-Za-z]+ ; rdf:value "([0-9.]+)%"', 1, 1, 'e', 1)::NUMBER(5,1),
       w.TXT
FROM c
JOIN cond co ON co.INTENT_ID = c.INTENT_ID AND co.K = c.ABOUT
LEFT JOIN rule ru ON ru.INTENT_ID = c.INTENT_ID AND ru.K = c.ABOUT
-- a KPI or remediation condition c<k> is about the target t<k>; the SLA conditions about it:services
LEFT JOIN (SELECT INTENT_REPORT_ID, K, REGEXP_SUBSTR(S, 'icm:targetCount "([0-9]+)"', 1, 1, 'e', 1)::NUMBER AS N
           FROM stmt WHERE KIND = 'TargetReport') t
  ON t.INTENT_REPORT_ID = c.INTENT_REPORT_ID AND t.K = IFF(c.ABOUT LIKE 'c%', 't' || SUBSTR(c.ABOUT, 2), 'services')
LEFT JOIN (SELECT INTENT_REPORT_ID, K, REGEXP_SUBSTR(S, 'rdfs:comment "([^"]*)"', 1, 1, 'e', 1) AS TXT
           FROM stmt WHERE KIND = 'Reason') w
  ON w.INTENT_REPORT_ID = c.INTENT_REPORT_ID AND w.K = REGEXP_SUBSTR(c.S, 'icm:reason ir:([A-Za-z0-9]+) ;', 1, 1, 'e', 1);

-- -----------------------------------------------------------------------------
-- FCT_SERVICE_CREDIT: one row per service credit on a bill (AppliedCustomerBillingRate of
-- type RS-CRED): the legal credit for more than 24 hours without service in a month (Lei
-- 16/2022, art. 129.º), with the service problem behind it as SID records it on the credit
-- (characteristic CAR-CRED-1), and the credit for a missed business SLA. The month credited
-- and the days down are read from the bill line's text.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SERVICE_CREDIT (
    CREDIT_ID          NUMBER(38,0) NOT NULL COMMENT 'SID AppliedCustomerBillingRate ID of the credit line',
    CUSTOMER_ID        NUMBER(38,0) COMMENT 'Customer credited',
    BILLING_ACCOUNT_ID NUMBER(38,0),
    CREDIT_KIND        VARCHAR      NOT NULL COMMENT 'Indisponibilidade (the legal credit for more than 24 h without service, Lei 16/2022 art. 129.º) or SLA (a business SLA missed)',
    SLA_TIER           VARCHAR      COMMENT 'SLA credits: Ouro or Prata',
    CREDITED_MONTH     DATE         COMMENT 'Month whose outage or SLA miss the credit compensates (the month before the bill''s); NULL before the reporting calendar',
    BILL_MONTH         DATE         NOT NULL COMMENT 'Month of service of the bill that carries the credit (as in SV_REVENUE)',
    BILL_DATE          DATE         COMMENT 'Issue date of that bill',
    AMOUNT_EUR         NUMBER(12,2) NOT NULL COMMENT 'Credit before VAT, EUR, as a positive amount',
    DAYS_DOWN          NUMBER(6,1)  COMMENT 'Outage credits: days without service in the month, as the bill line states',
    EVENT              VARCHAR      COMMENT 'Outage credits: the storm or fire the bill line names, e.g. tempestade Kristin; NULL when none',
    PROBLEM_ID         NUMBER(38,0) COMMENT 'Outage credits: the service problem behind it (FCT_NETWORK_PROBLEM)',
    PROBLEM_NUMBER     VARCHAR      COMMENT 'e.g. SP-20260128-F2510',
    PROBLEM_NETWORK    VARCHAR      COMMENT 'Network of the problem: Rede rádio, Fibra or Cobre',
    DESCRIPTION        VARCHAR      COMMENT 'Text on the bill line',
    CONSTRAINT PK_FCT_SERVICE_CREDIT PRIMARY KEY (CREDIT_ID) RELY
) COMMENT = 'Service credits (AppliedCustomerBillingRate RS-CRED): outage credits with the problem behind them, and SLA credits'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), line AS (
    -- a credit is spread over the bill's subscriptions in FCT_BILL_LINE: whole again here
    SELECT BILL_LINE_ID, ANY_VALUE(CUSTOMER_ID) AS CUSTOMER_ID, ANY_VALUE(BILLING_ACCOUNT_ID) AS BILLING_ACCOUNT_ID,
           ANY_VALUE(BILL_MONTH) AS BILL_MONTH, ANY_VALUE(BILL_DATE) AS BILL_DATE, ANY_VALUE(DESCRIPTION) AS DESCRIPTION,
           -SUM(AMOUNT_EUR) AS AMOUNT_EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE
    WHERE LINE_TYPE_CODE = 'RS-CRED' AND (DESCRIPTION LIKE 'Crédito por indisponibilidade%' OR DESCRIPTION LIKE 'Crédito SLA %')
    GROUP BY 1
), problem AS (
    SELECT cv.APPLIED_CUSTOMER_BILLING_RATE_ID AS CREDIT_ID, p.PROBLEM_ID, p.PROBLEM_NUMBER, p.NETWORK
    FROM SID_CORE.COMMON.CHARACTERISTIC_VALUE cv
    JOIN SID_ANALYTICS.COMMON.CHARACTERISTIC_SPECIFICATION cs
      ON cs.CHARACTERISTIC_SPECIFICATION_ID = cv.CHARACTERISTIC_SPECIFICATION_ID AND cs.ID = 'CAR-CRED-1'
    JOIN SID_ANALYTICS.SEMANTIC.FCT_NETWORK_PROBLEM p ON p.PROBLEM_NUMBER = cv.VALUE
), x AS (
    SELECT line.*, TRY_TO_DATE(REGEXP_SUBSTR(DESCRIPTION, ' ([0-9]{2}/[0-9]{4})', 1, 1, 'e', 1), 'MM/YYYY') AS CREDITED
    FROM line
)
SELECT x.BILL_LINE_ID, x.CUSTOMER_ID, x.BILLING_ACCOUNT_ID,
       IFF(x.DESCRIPTION LIKE 'Crédito SLA %', 'SLA', 'Indisponibilidade'), REGEXP_SUBSTR(x.DESCRIPTION, '^Crédito SLA (Ouro|Prata) ', 1, 1, 'e', 1),
       IFF(x.CREDITED BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, x.CREDITED, NULL), x.BILL_MONTH, x.BILL_DATE, x.AMOUNT_EUR,
       TRY_TO_NUMBER(REPLACE(REGEXP_SUBSTR(x.DESCRIPTION, '[(]([0-9]+,[0-9]) dias', 1, 1, 'e', 1), ',', '.'), 6, 1),
       REGEXP_SUBSTR(x.DESCRIPTION, ' dias, ([^)]+)[)]', 1, 1, 'e', 1), p.PROBLEM_ID, p.PROBLEM_NUMBER, p.NETWORK, x.DESCRIPTION
FROM x
CROSS JOIN cal
LEFT JOIN problem p ON p.CREDIT_ID = x.BILL_LINE_ID;
