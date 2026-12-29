-- =============================================================================
-- Semantic layer: fault ageing and repeat faults (SV_SERVICE_QUALITY)
-- A fault left open more than 72 hours, or the second fault of a customer within 30 days, turns
-- into a written complaint about one time in ten. Nothing known when a fault is opened tells which
-- will run long: its severity, reason, the customer's segment or region all give the same 2%. Its
-- age does: of the faults still open after 48 hours, about four in ten go past 72. So the lever is
-- a daily list of open faults by age, not a score at opening. A second fault is barely more likely
-- for any kind of customer or first fault, so it has no early list.
-- Regular faults only: tickets for technical faults, coverage or equipment without a named storm,
-- fire or blackout, which are handled as network incidents (SV_ASSURANCE) and never count here.
--   FCT_FAULT            one row per regular fault: when it was opened and restored, its hours, its
--                        repair visit, whether it ran past 72 hours or was the customer's second fault
--                        within 30 days, and the complaint about it.
--   FCT_FAULT_AGEING     of the faults still open at 12, 24, 36, 48 and 60 hours, the share that
--                        went past 72: how the chance grows with age.
--   FCT_FAULT_WATCHLIST  the regular faults open at the end of the data for 24 hours or more, oldest
--                        first, with the chance their age gives of going past 72 hours.
-- A complaint about a long or repeated fault names its ticket (BUSINESS_INTERACTION_REFERENCES), as
-- in 2sc_complaints_plan.sql.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_FAULT: one row per regular fault ticket.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_FAULT (
    TICKET_ID           NUMBER(38,0) NOT NULL COMMENT 'Trouble ticket (FCT_TROUBLE_TICKET)',
    TICKET_NUMBER       VARCHAR      NOT NULL COMMENT 'Ticket number',
    CUSTOMER_ID         NUMBER(38,0) COMMENT 'Customer (DIM_CUSTOMER)',
    SEGMENT             VARCHAR      COMMENT 'Customer segment',
    REGION              VARCHAR      COMMENT 'Continente, Madeira or Açores',
    REASON              VARCHAR      NOT NULL COMMENT 'Avaria técnica, Cobertura de rede or Equipamento',
    SEVERITY            VARCHAR      COMMENT 'Severity',
    OPENED_TS           TIMESTAMP_NTZ NOT NULL COMMENT 'When it was opened',
    OPENED_DATE         DATE         NOT NULL COMMENT 'Day it was opened',
    OPENED_MONTH        DATE         COMMENT 'Month it was opened; NULL before the reporting calendar starts',
    RESTORED_TS         TIMESTAMP_NTZ COMMENT 'When service was restored; NULL while it is open',
    HOURS_OPEN          NUMBER(9,1)  NOT NULL COMMENT 'Hours from opening to restoration, or to the end of the data while open',
    IS_OPEN             BOOLEAN      NOT NULL COMMENT 'Still open at the end of the data',
    IS_OVER_72H         BOOLEAN      NOT NULL COMMENT 'Restored more than 72 hours after opening, or open longer than that at the end of the data',
    HAS_REPAIR_VISIT    BOOLEAN      NOT NULL COMMENT 'A technician repair visit was booked for it',
    REPAIR_TARGET_DAYS  NUMBER(5,0)  COMMENT 'Days from opening to the repair visit''s target day',
    IS_REPEAT           BOOLEAN      NOT NULL COMMENT 'The customer''s previous regular fault was opened 30 days or less before',
    HAS_LONG_COMPLAINT  BOOLEAN      NOT NULL COMMENT 'A written complaint names it as a fault open over three days',
    HAS_REPEAT_COMPLAINT BOOLEAN     NOT NULL COMMENT 'A written complaint names it as a fault repeated within 30 days',
    CONSTRAINT PK_FCT_FAULT PRIMARY KEY (TICKET_ID) RELY
) COMMENT = 'Fault ageing: each regular fault with its hours open, whether it ran past 72 hours or repeated within 30 days, and the complaint about it'
AS
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE) AS DATA_END, MIN(MONTH_START) AS FIRST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), f AS (
    SELECT t.*, LAG(t.OPENED_TS) OVER (PARTITION BY t.CUSTOMER_ID ORDER BY t.OPENED_TS, t.TICKET_ID) AS PREV_TS
    FROM SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET t
    WHERE t.REASON IN ('Avaria técnica', 'Cobertura de rede', 'Equipamento')
), k AS (
    SELECT r.RELATED_BUSINESS_INTERACTION_ID AS TICKET_ID,
           BOOLOR_AGG(c.CAUSE = 'avaria por resolver há mais de três dias') AS LONG_,
           BOOLOR_AGG(c.CAUSE = 'avaria repetida em menos de 30 dias') AS REPEAT_
    FROM SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT c
    JOIN SID_CORE.COMMON.BUSINESS_INTERACTION_REFERENCES r ON r.BUSINESS_INTERACTION_ID = c.COMPLAINT_ID
    WHERE c.CAUSE IN ('avaria por resolver há mais de três dias', 'avaria repetida em menos de 30 dias')
    GROUP BY 1
)
SELECT f.TICKET_ID, f.TICKET_NUMBER, f.CUSTOMER_ID, cu.SEGMENT, cu.REGION, f.REASON, f.SEVERITY, f.OPENED_TS, f.OPENED_DATE,
       IFF(f.OPENED_MONTH >= cal.FIRST_MONTH, f.OPENED_MONTH, NULL), f.RESTORED_TS,
       ROUND(DATEDIFF(minute, f.OPENED_TS, COALESCE(f.RESTORED_TS, DATEADD(day, 1, cal.DATA_END)::TIMESTAMP_NTZ)) / 60, 1),
       f.RESTORED_TS IS NULL,
       DATEDIFF(hour, f.OPENED_TS, COALESCE(f.RESTORED_TS, DATEADD(day, 1, cal.DATA_END)::TIMESTAMP_NTZ)) > 72,
       w.WORK_ORDER_ID IS NOT NULL, DATEDIFF(day, f.OPENED_DATE, w.TARGET_DATE),
       COALESCE(DATEDIFF(day, f.PREV_TS, f.OPENED_TS) <= 30, FALSE),
       COALESCE(k.LONG_, FALSE), COALESCE(k.REPEAT_, FALSE)
FROM f CROSS JOIN cal
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER cu ON cu.CUSTOMER_ID = f.CUSTOMER_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_FIELD_WORK_ORDER w ON w.WORK_ORDER_ID = f.REPAIR_WORK_ORDER_ID
LEFT JOIN k ON k.TICKET_ID = f.TICKET_ID
WHERE f.EVENT IS NULL;

-- -----------------------------------------------------------------------------
-- FCT_FAULT_AGEING: of the faults still open at an age, the share that went past 72 hours.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_FAULT_AGEING (
    AGE_HOURS           NUMBER(3,0)  NOT NULL COMMENT '12, 24, 36, 48 or 60',
    AGE_LABEL           VARCHAR      NOT NULL COMMENT 'The age in words, e.g. Aberta há 48 horas',
    OPEN_AT_AGE         NUMBER(9,0)  NOT NULL COMMENT 'Regular faults still open at that age, opened 72 hours or more before the end of the data',
    WENT_PAST_72H       NUMBER(9,0)  NOT NULL COMMENT 'Of them, still open after 72 hours',
    SHARE_PAST_72H      NUMBER(7,5)  NOT NULL COMMENT 'The chance a fault that old goes past 72 hours (a decimal)',
    COMPLAINTS          NUMBER(9,0)  NOT NULL COMMENT 'Complaints about faults open over three days among them',
    CONSTRAINT PK_FCT_FAULT_AGEING PRIMARY KEY (AGE_HOURS) RELY
) COMMENT = 'Fault ageing: of the faults still open at each age, the share that went past 72 hours'
AS
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
)
SELECT a.H, 'Aberta há ' || a.H || ' horas', COUNT(*), COUNT_IF(f.IS_OVER_72H), ROUND(COUNT_IF(f.IS_OVER_72H) / COUNT(*), 5), COUNT_IF(f.HAS_LONG_COMPLAINT)
FROM SID_ANALYTICS.SEMANTIC.FCT_FAULT f CROSS JOIN cal
JOIN (SELECT column1 AS H FROM VALUES (12), (24), (36), (48), (60)) a
  ON DATEDIFF(minute, f.OPENED_TS, COALESCE(f.RESTORED_TS, '9999-12-31'::TIMESTAMP_NTZ)) > a.H * 60
WHERE f.OPENED_TS <= DATEADD(hour, -72, DATEADD(day, 1, cal.DATA_END)::TIMESTAMP_NTZ)
GROUP BY 1, 2;

-- -----------------------------------------------------------------------------
-- FCT_FAULT_WATCHLIST: the regular faults open at the end of the data for 24 hours or more.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_FAULT_WATCHLIST (
    TICKET_ID           NUMBER(38,0) NOT NULL COMMENT 'Trouble ticket (FCT_TROUBLE_TICKET)',
    TICKET_NUMBER       VARCHAR      NOT NULL COMMENT 'Ticket number',
    CUSTOMER_ID         NUMBER(38,0) COMMENT 'Customer (DIM_CUSTOMER)',
    SEGMENT             VARCHAR      COMMENT 'Customer segment',
    REASON              VARCHAR      NOT NULL COMMENT 'Avaria técnica, Cobertura de rede or Equipamento',
    SEVERITY            VARCHAR      COMMENT 'Severity',
    OPENED_TS           TIMESTAMP_NTZ NOT NULL COMMENT 'When it was opened',
    HOURS_OPEN          NUMBER(9,1)  NOT NULL COMMENT 'Hours open at the end of the data',
    AGE_BAND            VARCHAR      NOT NULL COMMENT '24 a 48 horas, 48 a 72 horas or Mais de 72 horas',
    CHANCE_PAST_72H     NUMBER(7,5)  NOT NULL COMMENT 'Chance a fault that old goes past 72 hours, from FCT_FAULT_AGEING; 1 once past it',
    HAS_REPAIR_VISIT    BOOLEAN      NOT NULL COMMENT 'A repair visit is booked',
    REPAIR_TARGET_DAYS  NUMBER(5,0)  COMMENT 'Days from opening to the repair visit''s target day',
    PRIORITY_RANK       NUMBER(9,0)  NOT NULL COMMENT '1 for the fault to act on first: the oldest not yet past 72 hours come first',
    CONSTRAINT PK_FCT_FAULT_WATCHLIST PRIMARY KEY (TICKET_ID) RELY
) COMMENT = 'Fault ageing: the regular faults open at the end of the data for a day or more, with the chance their age gives of going past 72 hours'
AS
WITH a AS (
    SELECT MAX(IFF(AGE_HOURS = 24, SHARE_PAST_72H, NULL)) AS S24, MAX(IFF(AGE_HOURS = 36, SHARE_PAST_72H, NULL)) AS S36,
           MAX(IFF(AGE_HOURS = 48, SHARE_PAST_72H, NULL)) AS S48, MAX(IFF(AGE_HOURS = 60, SHARE_PAST_72H, NULL)) AS S60
    FROM SID_ANALYTICS.SEMANTIC.FCT_FAULT_AGEING
), w AS (
    -- the chance of the latest age the fault has reached
    SELECT f.*, CASE WHEN f.HOURS_OPEN > 72 THEN 'Mais de 72 horas' WHEN f.HOURS_OPEN > 48 THEN '48 a 72 horas' ELSE '24 a 48 horas' END AS BAND,
           CASE WHEN f.HOURS_OPEN > 72 THEN 1 WHEN f.HOURS_OPEN >= 60 THEN a.S60 WHEN f.HOURS_OPEN >= 48 THEN a.S48 WHEN f.HOURS_OPEN >= 36 THEN a.S36
                ELSE a.S24 END AS CHANCE
    FROM SID_ANALYTICS.SEMANTIC.FCT_FAULT f CROSS JOIN a
    WHERE f.IS_OPEN AND f.HOURS_OPEN >= 24
)
SELECT TICKET_ID, TICKET_NUMBER, CUSTOMER_ID, SEGMENT, REASON, SEVERITY, OPENED_TS, HOURS_OPEN, BAND, COALESCE(CHANCE, 0), HAS_REPAIR_VISIT, REPAIR_TARGET_DAYS,
       ROW_NUMBER() OVER (ORDER BY HOURS_OPEN > 72, HOURS_OPEN DESC, TICKET_ID)
FROM w;
