-- =============================================================================
-- SnowTelco world model, part 9: calendar fix-ups once every layer is built.
-- Lisbon moves to summer time on the last Sunday of March: at 01:00 the clocks
-- jump to 02:00, so local times 01:00-01:59 do not exist that day (W_CAL). The
-- generators draw clock times without DST, so a time in the skipped hour moves on
-- by an hour, as a Lisbon clock shows it; an end time that would then come before
-- its start moves with it. Hourly records for the skipped hour are dropped.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

CREATE OR REPLACE TABLE W_DST_GAP AS
SELECT DATEADD(hour, 1, D::TIMESTAMP_NTZ) AS G0, DATEADD(hour, 2, D::TIMESTAMP_NTZ) AS G1
FROM W_CAL WHERE IS_DST_START;

-- Start/end pairs: the start first (taking the end along when it would come first), then ends.
UPDATE W_TICKET t
SET OPENED_TS = DATEADD(hour, 1, t.OPENED_TS),
    RESOLVED_TS = IFF(t.RESOLVED_TS < DATEADD(hour, 1, t.OPENED_TS), DATEADD(hour, 1, t.RESOLVED_TS), t.RESOLVED_TS)
FROM W_DST_GAP g WHERE t.OPENED_TS >= g.G0 AND t.OPENED_TS < g.G1;
UPDATE W_TICKET t SET RESOLVED_TS = DATEADD(hour, 1, t.RESOLVED_TS)
FROM W_DST_GAP g WHERE t.RESOLVED_TS >= g.G0 AND t.RESOLVED_TS < g.G1;

UPDATE W_ALARM a
SET RAISED = DATEADD(hour, 1, a.RAISED),
    CLEARED = IFF(a.CLEARED < DATEADD(hour, 1, a.RAISED), DATEADD(hour, 1, a.CLEARED), a.CLEARED)
FROM W_DST_GAP g WHERE a.RAISED >= g.G0 AND a.RAISED < g.G1;
UPDATE W_ALARM a SET CLEARED = DATEADD(hour, 1, a.CLEARED)
FROM W_DST_GAP g WHERE a.CLEARED >= g.G0 AND a.CLEARED < g.G1;

UPDATE W_SITE_OUTAGE o
SET DOWN_FROM = DATEADD(hour, 1, o.DOWN_FROM),
    DOWN_TO = IFF(o.DOWN_TO < DATEADD(hour, 1, o.DOWN_FROM), DATEADD(hour, 1, o.DOWN_TO), o.DOWN_TO)
FROM W_DST_GAP g WHERE o.DOWN_FROM >= g.G0 AND o.DOWN_FROM < g.G1;
UPDATE W_SITE_OUTAGE o SET DOWN_TO = DATEADD(hour, 1, o.DOWN_TO)
FROM W_DST_GAP g WHERE o.DOWN_TO >= g.G0 AND o.DOWN_TO < g.G1;

-- Storm and fire cuts of fixed access (repairs can end at any hour, weeks later).
UPDATE W_FIXED_OUTAGE f
SET DOWN_FROM = DATEADD(hour, 1, f.DOWN_FROM),
    DOWN_TO = IFF(f.DOWN_TO < DATEADD(hour, 1, f.DOWN_FROM), DATEADD(hour, 1, f.DOWN_TO), f.DOWN_TO)
FROM W_DST_GAP g WHERE f.DOWN_FROM >= g.G0 AND f.DOWN_FROM < g.G1;
UPDATE W_FIXED_OUTAGE f SET DOWN_TO = DATEADD(hour, 1, f.DOWN_TO)
FROM W_DST_GAP g WHERE f.DOWN_TO >= g.G0 AND f.DOWN_TO < g.G1;
-- The cable cuts behind them (the network work orders of 02_world_97 start from these), and
-- the cell faults behind their alarms (their alarms move above).
UPDATE W_PLANT_CUT c SET CUT_AT = DATEADD(hour, 1, c.CUT_AT)
FROM W_DST_GAP g WHERE c.CUT_AT >= g.G0 AND c.CUT_AT < g.G1;
UPDATE W_CELL_FAULT f SET DOWN_FROM = DATEADD(hour, 1, f.DOWN_FROM)
FROM W_DST_GAP g WHERE f.DOWN_FROM >= g.G0 AND f.DOWN_FROM < g.G1;

UPDATE W_SERVICE_ORDER s
SET START_TS = DATEADD(hour, 1, s.START_TS),
    END_TS = IFF(s.END_TS < DATEADD(hour, 1, s.START_TS), DATEADD(hour, 1, s.END_TS), s.END_TS)
FROM W_DST_GAP g WHERE s.START_TS >= g.G0 AND s.START_TS < g.G1;
UPDATE W_SERVICE_ORDER s SET END_TS = DATEADD(hour, 1, s.END_TS)
FROM W_DST_GAP g WHERE s.END_TS >= g.G0 AND s.END_TS < g.G1;

-- Single instants.
UPDATE W_CONTACT c SET CONTACT_TS = DATEADD(hour, 1, c.CONTACT_TS)
FROM W_DST_GAP g WHERE c.CONTACT_TS >= g.G0 AND c.CONTACT_TS < g.G1;
UPDATE W_FRAUD f SET EVENT_TS = DATEADD(hour, 1, f.EVENT_TS)
FROM W_DST_GAP g WHERE f.EVENT_TS >= g.G0 AND f.EVENT_TS < g.G1;
UPDATE W_EVENT e SET START_TS = DATEADD(hour, 1, e.START_TS)
FROM W_DST_GAP g WHERE e.START_TS >= g.G0 AND e.START_TS < g.G1;

-- The skipped hour has no hourly KPIs (that day has 23 hourly rows).
DELETE FROM W_CELL_KPI_HOUR k USING W_DST_GAP g WHERE k.H_FROM >= g.G0 AND k.H_FROM < g.G1;

SELECT IFF(n > 0, 'CHECK FAILED (calendar): ' || n || ' timestamps in the skipped DST hour',
           'calendar OK: no timestamps in the skipped DST hour (' || (SELECT COUNT(*) FROM W_DST_GAP) || ' spring changes)')
FROM (
  SELECT (SELECT COUNT(*) FROM W_TICKET t, W_DST_GAP g WHERE t.OPENED_TS >= g.G0 AND t.OPENED_TS < g.G1 OR t.RESOLVED_TS >= g.G0 AND t.RESOLVED_TS < g.G1)
       + (SELECT COUNT(*) FROM W_ALARM a, W_DST_GAP g WHERE a.RAISED >= g.G0 AND a.RAISED < g.G1 OR a.CLEARED >= g.G0 AND a.CLEARED < g.G1)
       + (SELECT COUNT(*) FROM W_SITE_OUTAGE o, W_DST_GAP g WHERE o.DOWN_FROM >= g.G0 AND o.DOWN_FROM < g.G1 OR o.DOWN_TO >= g.G0 AND o.DOWN_TO < g.G1)
       + (SELECT COUNT(*) FROM W_FIXED_OUTAGE f, W_DST_GAP g WHERE f.DOWN_FROM >= g.G0 AND f.DOWN_FROM < g.G1 OR f.DOWN_TO >= g.G0 AND f.DOWN_TO < g.G1)
       + (SELECT COUNT(*) FROM W_PLANT_CUT c, W_DST_GAP g WHERE c.CUT_AT >= g.G0 AND c.CUT_AT < g.G1)
       + (SELECT COUNT(*) FROM W_CELL_FAULT f, W_DST_GAP g WHERE f.DOWN_FROM >= g.G0 AND f.DOWN_FROM < g.G1)
       + (SELECT COUNT(*) FROM W_PLANNED_WORK w, W_DST_GAP g WHERE w.DOWN_FROM >= g.G0 AND w.DOWN_FROM < g.G1 OR w.DOWN_TO >= g.G0 AND w.DOWN_TO < g.G1)
       + (SELECT COUNT(*) FROM W_SERVICE_ORDER s, W_DST_GAP g WHERE s.START_TS >= g.G0 AND s.START_TS < g.G1 OR s.END_TS >= g.G0 AND s.END_TS < g.G1)
       + (SELECT COUNT(*) FROM W_CONTACT c, W_DST_GAP g WHERE c.CONTACT_TS >= g.G0 AND c.CONTACT_TS < g.G1)
       + (SELECT COUNT(*) FROM W_FRAUD f, W_DST_GAP g WHERE f.EVENT_TS >= g.G0 AND f.EVENT_TS < g.G1)
       + (SELECT COUNT(*) FROM W_EVENT e, W_DST_GAP g WHERE e.START_TS >= g.G0 AND e.START_TS < g.G1)
       + (SELECT COUNT(*) FROM W_VISIT v, W_DST_GAP g WHERE v.ARRIVED_TS >= g.G0 AND v.ARRIVED_TS < g.G1)
       + (SELECT COUNT(*) FROM W_SHIPMENT_CHECKPOINT k, W_DST_GAP g WHERE k.CHECKPOINT_TS >= g.G0 AND k.CHECKPOINT_TS < g.G1)
       + (SELECT COUNT(*) FROM W_CELL_KPI_HOUR k, W_DST_GAP g WHERE k.H_FROM >= g.G0 AND k.H_FROM < g.G1) AS N
);
