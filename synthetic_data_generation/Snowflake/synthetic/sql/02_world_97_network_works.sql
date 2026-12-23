-- =============================================================================
-- SnowTelco world model, part 9g: network works. The night works on the radio sites
-- (W_PLANNED_WORK, 02_world_66) and on the fibre plant, the advance notice fixed
-- customers get for plant works, and the network work orders behind them and behind every
-- storm or fire cable repair (02_world_52).
--
-- Fixed-plant works (est.): street-cabinet re-patching and splitter changes, feeder
-- splicing and OLT line-card swaps, on a maintenance night (00:00-06:00, Monday to
-- Thursday, not a holiday; REF_NETWORK_RULE MAINTENANCE_WINDOW_*), taking down the homes
-- behind the cabinet or card for 20-90 minutes. Each cabinet gets about one every four
-- years; XGS-PON card installs touch the OLT's existing trees for a few minutes. The homes
-- affected get a notice 5 working days ahead (MAINTENANCE_NOTICE_BUSINESS_WORKING_DAYS,
-- the only period found, used for every customer, est.) by SMS, or e-mail for businesses.
-- Planned works give no credit (they are short and announced, Lei 16/2022 art. 129.º
-- counts unavailability over 24 h) and SLAs exclude them (02_world_67).
-- Network work orders are done by SnowTelco's network crews (own staff and the contractors'
-- network teams), not the customer-visit technicians of 02_world_86.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Nights for works: Monday to Thursday, not a national holiday.
CREATE OR REPLACE TABLE W_WORK_NIGHT AS
SELECT D, ROW_NUMBER() OVER (ORDER BY D) AS NIGHT_K FROM W_CAL
WHERE DOW BETWEEN 1 AND 4 AND NOT IS_HOLIDAY AND D BETWEEN (SELECT START_DATE FROM W_PARAM) AND (SELECT END_DATE FROM W_PARAM);

-- Fixed-plant works: cabinets (about once in four years each, so ~16% of cabinets in the
-- window), the XGS-PON cards (one night per card installed in the window), the OLTs'
-- software (OLT_FIRMWARE_RELEASES_PER_YEAR releases a year per vendor, each rolled over the
-- vendor's OLTs in OLT_FIRMWARE_WAVE_WEEKS weeks, one night per OLT: Huawei's from March
-- and September, Nokia's from May and November, est.) and the diversion of underground
-- cables for third-party road and utility works (ROADWORKS_DIVERSIONS_PER_1000KM_YEAR; the
-- promoter tells the duct owner ROADWORKS_NOTICE_DAYS ahead and the cable is spliced onto
-- its new route on a maintenance night, ROADWORKS_DIVERSION_OUTAGE_MIN). A diversion is
-- planned, so it is not a cut: the homes behind the cable get the same notice as for
-- other plant works.
CREATE OR REPLACE TABLE W_PLANT_WORK AS
WITH r AS (
  SELECT MAX(IFF(RULE_CODE = 'OLT_FIRMWARE_RELEASES_PER_YEAR', VALUE, NULL)) AS FW_PER_YEAR,
         MAX(IFF(RULE_CODE = 'OLT_FIRMWARE_WAVE_WEEKS', VALUE, NULL)) AS FW_WEEKS,
         MAX(IFF(RULE_CODE = 'OLT_FIRMWARE_OUTAGE_MIN', VALUE, NULL)) AS FW_MIN,
         MAX(IFF(RULE_CODE = 'ROADWORKS_DIVERSIONS_PER_1000KM_YEAR', VALUE, NULL)) AS DIV_RATE,
         MAX(IFF(RULE_CODE = 'ROADWORKS_DIVERSION_OUTAGE_MIN', VALUE, NULL)) AS DIV_MIN
  FROM REF_NETWORK_RULE
), cab AS (
  SELECT cb.CABINET_N, cb.OLT_N, cb.CABINET_CODE,
         DATEADD(day, FLOOR(SYN_U(cb.CABINET_N, 'pwd') * (DATEDIFF(day, p.START_DATE, p.END_DATE) + 1))::INT, p.START_DATE) AS DUE,
         CASE FLOOR(SYN_U(cb.CABINET_N, 'pwk') * 3) WHEN 0 THEN 'Reorganização de ligações e substituição de divisor no armário'
              WHEN 1 THEN 'Fusões no cabo de alimentação do armário' ELSE 'Substituição de conectores e limpeza ótica no armário' END::VARCHAR AS DESCRIPTION
  FROM W_CABINET cb CROSS JOIN W_PARAM p
  WHERE SYN_U(cb.CABINET_N, 'pw') < 0.16 AND cb.BUILT_DATE < p.START_DATE  -- one work in about four years per cabinet
), xgs AS (
  SELECT c.OLT_N, c.SLOT_NO, c.INSTALL_DATE AS DUE, ch.OLT_CODE
  FROM W_CARD c JOIN W_OLT_CHASSIS ch ON ch.OLT_N = c.OLT_N
  WHERE c.CARD_TYPE = 'XGS-PON' AND c.INSTALL_DATE BETWEEN (SELECT START_DATE FROM W_PARAM) AND (SELECT END_DATE FROM W_PARAM)
), wave AS (
  -- Each vendor's release waves in the window: the first Monday of the wave's month. Release
  -- names follow each vendor's numbering style (Huawei VxxxRxxxCxx, Nokia Rxx.x, est.).
  SELECT v.VENDOR, v.MONTH_K, DATE_TRUNC(month, c.D)::DATE AS M,
         MIN(IFF(c.DOW = 1, c.D, NULL)) AS WAVE_FROM,
         IFF(v.VENDOR = 'Huawei', 'V100R0' || TO_CHAR(c.D, 'YY') || 'C' || (10 * v.MONTH_K)::VARCHAR,
             'R' || TO_CHAR(c.D, 'YY') || '.' || IFF(v.MONTH_K = 1, '06', '12')) AS RELEASE
  FROM (SELECT column1::VARCHAR AS VENDOR, column2 AS MONTH_NO, column3 AS MONTH_K FROM VALUES
          ('Huawei', 3, 1), ('Huawei', 9, 2), ('Nokia', 5, 1), ('Nokia', 11, 2)) v
  JOIN W_CAL c ON MONTH(c.D) = v.MONTH_NO
  CROSS JOIN r
  WHERE c.D BETWEEN (SELECT START_DATE FROM W_PARAM) AND (SELECT END_DATE FROM W_PARAM) AND v.MONTH_K <= r.FW_PER_YEAR
  GROUP BY v.VENDOR, v.MONTH_K, DATE_TRUNC(month, c.D), TO_CHAR(c.D, 'YY')
), fw AS (
  -- One of the wave's nights for each OLT in service by then (nights after the end of the
  -- window fall out of the data, as the wave is still under way).
  SELECT ch.OLT_N, ch.OLT_CODE, wv.VENDOR, wv.RELEASE, n.D AS DUE
  FROM W_OLT_CHASSIS ch
  JOIN W_OLT o ON o.OLT_N = ch.OLT_N
  JOIN wave wv ON wv.VENDOR = SPLIT_PART(o.MODEL, ' ', 1) AND wv.WAVE_FROM IS NOT NULL
  CROSS JOIN r
  JOIN W_CAL n ON n.D BETWEEN wv.WAVE_FROM AND DATEADD(day, 7 * r.FW_WEEKS - 1, wv.WAVE_FROM) AND n.DOW BETWEEN 1 AND 4 AND NOT n.IS_HOLIDAY
  WHERE ch.INSTALL_DATE < wv.WAVE_FROM
  QUALIFY ROW_NUMBER() OVER (PARTITION BY ch.OLT_N, wv.RELEASE ORDER BY HASH(ch.OLT_N, wv.RELEASE, n.D)) = 1
), dv AS (
  -- Underground cables in the plant before the window; the chance of a diversion grows with
  -- the cable's length and the years of the window.
  SELECT ca.CABLE_N, ca.CABINET_N, ca.OLT_N, ca.KIND AS CABLE_KIND, ca.UNIT_CODE, ca.INFRA_OWNER,
         DATEADD(day, FLOOR(SYN_U(ca.CABLE_N, 'divd') * (DATEDIFF(day, p.START_DATE, p.END_DATE) + 1))::INT, p.START_DATE) AS DUE
  FROM W_CABLE ca CROSS JOIN W_PARAM p CROSS JOIN r
  WHERE ca.MEDIA = 'Subterrâneo' AND ca.BUILT_DATE < p.START_DATE
    AND SYN_U(ca.CABLE_N, 'div') < r.DIV_RATE * ca.LENGTH_M / 1000000 * DATEDIFF(day, p.START_DATE, p.END_DATE) / 365.25
), w AS (
  SELECT 'ARMARIO'::VARCHAR AS KIND, c.CABINET_N, c.OLT_N, NULL::NUMBER AS SLOT_NO, NULL::NUMBER AS CABLE_N, c.DUE,
         (c.DESCRIPTION || ' ' || c.CABINET_CODE)::VARCHAR AS DESCRIPTION, 20 + FLOOR(70 * SYN_U(c.CABINET_N, 'pwm')) AS MINUTES
  FROM cab c
  UNION ALL
  SELECT 'XGS_PON', NULL, x.OLT_N, x.SLOT_NO, NULL, x.DUE, 'Instalação de placa XGS-PON no ' || x.OLT_CODE || ' (slot ' || x.SLOT_NO || ')',
         5 + FLOOR(10 * SYN_U2(x.OLT_N, x.SLOT_NO, 'xgsm'))
  FROM xgs x
  UNION ALL
  SELECT 'FIRMWARE_OLT', NULL, f.OLT_N, NULL, NULL, f.DUE, 'Atualização de software do ' || f.OLT_CODE || ' (' || f.VENDOR || ' ' || f.RELEASE || ')',
         GREATEST(3, ROUND(r.FW_MIN * EXP(0.35 * SYN_N2(f.OLT_N, DATEDIFF(day, '2020-01-01', f.DUE), 'fwm'))))
  FROM fw f CROSS JOIN r
  UNION ALL
  SELECT 'DESVIO_CABO', d.CABINET_N, d.OLT_N, NULL, d.CABLE_N, d.DUE,
         'Desvio do cabo ' || IFF(d.CABLE_KIND = 'FEEDER', 'de alimentação do ', 'de distribuição do ') || d.UNIT_CODE
           || ' por obras de terceiros na via pública (condutas ' || d.INFRA_OWNER || ')',
         GREATEST(20, ROUND(r.DIV_MIN * EXP(0.25 * SYN_N2(d.CABLE_N, DATEDIFF(day, '2020-01-01', d.DUE), 'divm'))))
  FROM dv d CROSS JOIN r
)
SELECT ROW_NUMBER() OVER (ORDER BY n.D, w.KIND, w.OLT_N, w.CABINET_N, w.SLOT_NO, w.CABLE_N) AS PLANT_WORK_N, w.KIND, w.CABINET_N, w.OLT_N, w.SLOT_NO, w.CABLE_N,
       n.D AS WORK_DATE, w.DESCRIPTION,
       -- The outage starts 1:00-3:30 into the night; a long one starts early enough to end by 06:00.
       DATEADD(minute, LEAST(60 + FLOOR(SYN_U2(COALESCE(w.CABLE_N, w.CABINET_N, w.OLT_N * 100 + COALESCE(w.SLOT_NO, 99)), DATEDIFF(day, '2020-01-01', n.D), 'pwt') * 150)::INT,
                             GREATEST(30, 355 - LEAST(w.MINUTES, 300))), n.D::TIMESTAMP_NTZ) AS DOWN_FROM,
       DATEADD(minute, LEAST(w.MINUTES, 300), DOWN_FROM) AS DOWN_TO
FROM w
-- The first work night on or after the due date (an XGS-PON card: on or before its install;
-- an OLT's software: the night its wave chose).
JOIN W_WORK_NIGHT n ON n.D BETWEEN IFF(w.KIND = 'XGS_PON', DATEADD(day, -6, w.DUE), w.DUE) AND IFF(w.KIND = 'XGS_PON', w.DUE, DATEADD(day, IFF(w.KIND = 'FIRMWARE_OLT', 0, 6), w.DUE))
QUALIFY ROW_NUMBER() OVER (PARTITION BY w.KIND, w.CABINET_N, w.OLT_N, w.SLOT_NO, w.CABLE_N, w.DESCRIPTION ORDER BY IFF(w.KIND = 'XGS_PON', -n.NIGHT_K, n.NIGHT_K)) = 1;

-- Homes affected by each plant work: the active fibre lines behind the cabinet, on the trees
-- that get the new card's XGS-PON ports, on the OLT, or behind the diverted cable.
CREATE OR REPLACE TABLE W_PLANT_WORK_LINE AS
WITH a AS (
  SELECT w.PLANT_WORK_N, l.LINE_N, l.CUST_N
  FROM W_PLANT_WORK w
  JOIN W_BOX_PLANT bp ON bp.CABINET_N = w.CABINET_N
  JOIN W_PREMISE_BOX pb ON pb.BOX_N = bp.BOX_N
  JOIN W_LINE l ON l.CUST_N = pb.CUST_N AND l.LINE_TYPE = 'BROADBAND' AND l.COMPONENT LIKE 'FIBRE%'
   AND w.WORK_DATE BETWEEN l.START_DATE AND COALESCE(l.END_DATE, '9999-12-31')
  WHERE w.KIND = 'ARMARIO'
  UNION ALL
  SELECT w.PLANT_WORK_N, l.LINE_N, l.CUST_N
  FROM W_PLANT_WORK w
  JOIN W_PON_PORT pp ON pp.OLT_N = w.OLT_N AND pp.SLOT_NO = w.SLOT_NO AND pp.TECH = 'XGS-PON'
  JOIN W_BOX_PLANT bp ON bp.TREE_N = pp.TREE_N
  JOIN W_PREMISE_BOX pb ON pb.BOX_N = bp.BOX_N
  JOIN W_LINE l ON l.CUST_N = pb.CUST_N AND l.LINE_TYPE = 'BROADBAND' AND l.COMPONENT LIKE 'FIBRE%'
   AND w.WORK_DATE BETWEEN l.START_DATE AND COALESCE(l.END_DATE, '9999-12-31')
  WHERE w.KIND = 'XGS_PON'
  UNION ALL
  SELECT w.PLANT_WORK_N, l.LINE_N, l.CUST_N
  FROM W_PLANT_WORK w
  JOIN W_LINE_SITE ls ON ls.OLT_N = w.OLT_N AND ls.LINE_TYPE = 'BROADBAND'
  JOIN W_LINE l ON l.LINE_N = ls.LINE_N AND l.COMPONENT LIKE 'FIBRE%' AND w.WORK_DATE BETWEEN l.START_DATE AND COALESCE(l.END_DATE, '9999-12-31')
  WHERE w.KIND = 'FIRMWARE_OLT'
  UNION ALL
  SELECT w.PLANT_WORK_N, l.LINE_N, l.CUST_N
  FROM W_PLANT_WORK w
  JOIN W_BOX_PLANT bp ON bp.DIST_CABLE_N = w.CABLE_N OR bp.FEEDER_CABLE_N = w.CABLE_N
  JOIN W_PREMISE_BOX pb ON pb.BOX_N = bp.BOX_N
  JOIN W_LINE l ON l.CUST_N = pb.CUST_N AND l.LINE_TYPE = 'BROADBAND' AND l.COMPONENT LIKE 'FIBRE%'
   AND w.WORK_DATE BETWEEN l.START_DATE AND COALESCE(l.END_DATE, '9999-12-31')
  WHERE w.KIND = 'DESVIO_CABO'
)
SELECT DISTINCT PLANT_WORK_N, LINE_N, CUST_N FROM a;

-- Advance notices to the customers of the homes affected, 5 working days before the night
-- (counted on office days, W_CAL.OFFICE_IDX); a customer gets one notice per work.
CREATE OR REPLACE TABLE W_WORK_NOTICE AS
WITH d AS (
  SELECT (SELECT VALUE FROM REF_NETWORK_RULE WHERE RULE_CODE = 'MAINTENANCE_NOTICE_BUSINESS_WORKING_DAYS') AS DAYS
), sent AS (
  SELECT w.PLANT_WORK_N, MIN(c2.D) AS SENT_DATE
  FROM W_PLANT_WORK w
  JOIN W_CAL c1 ON c1.D = w.WORK_DATE
  CROSS JOIN d
  JOIN W_CAL c2 ON c2.IS_OFFICE_DAY AND c2.OFFICE_IDX = c1.OFFICE_IDX - d.DAYS
  GROUP BY 1
)
SELECT ROW_NUMBER() OVER (ORDER BY s.SENT_DATE, wl.PLANT_WORK_N, wl.CUST_N) AS NOTICE_N, wl.PLANT_WORK_N, wl.CUST_N, s.SENT_DATE,
       IFF(c.IS_ORGANIZATION, 'E-mail', 'SMS')::VARCHAR AS CHANNEL,
       ('Trabalhos programados na rede de fibra na noite de ' || TO_VARCHAR(w.WORK_DATE, 'DD/MM/YYYY') || ', entre as 00h00 e as 06h00: o serviço pode '
        || 'estar indisponível durante cerca de ' || CEIL(DATEDIFF(minute, w.DOWN_FROM, w.DOWN_TO) / 10) * 10 || ' minutos.')::VARCHAR AS MESSAGE
FROM (SELECT DISTINCT PLANT_WORK_N, CUST_N FROM W_PLANT_WORK_LINE) wl
JOIN W_PLANT_WORK w ON w.PLANT_WORK_N = wl.PLANT_WORK_N
JOIN sent s ON s.PLANT_WORK_N = wl.PLANT_WORK_N
JOIN W_CUSTOMER c ON c.CUST_N = wl.CUST_N
JOIN W_CUST_LIFE cl ON cl.CUST_N = wl.CUST_N
WHERE c.ACQ_DATE <= s.SENT_DATE AND COALESCE(cl.CHURN_DATE, '9999-12-31') > s.SENT_DATE;

-- Network work orders: every planned work (radio, backhaul and plant) and every cable repair
-- after a storm or fire. Crews: SnowTelco's network operations for the radio sites and their
-- backhaul and for the OLTs' software (loaded remotely), the regional contractor's network
-- team for the plant (W_CONTRACTOR, 02_world_86) (est.). A capacity upgrade's order is
-- created at its quarter's review, with its alert (W_CAPACITY_ALERT, 02_world_69); a
-- diversion's when the works' promoter gives notice.
CREATE OR REPLACE TABLE W_NETWORK_WORK_ORDER AS
WITH w AS (
  SELECT 'RADIO'::VARCHAR AS DOMAIN, pw.KIND, pw.WORK_N AS SRC_N, pw.SITE_N, NULL::NUMBER AS CABINET_N, NULL::NUMBER AS OLT_N, NULL::NUMBER AS CABLE_N,
         s.DISTRICT, pw.DESCRIPTION, TRUE AS IS_PLANNED,
         -- Planned 4-8 weeks ahead (an upgrade at its quarter's review).
         COALESCE(u.ORDER_Q + INTERVAL '3 months' + INTERVAL '5 days', bu.ORDER_Q + INTERVAL '3 months' + INTERVAL '5 days',
                  DATEADD(day, -28 - FLOOR(SYN_U(pw.WORK_N, 'nwop') * 28)::INT, pw.WORK_DATE))::DATE AS CREATED_ON,
         pw.DOWN_FROM AS START_TS, pw.DOWN_TO AS END_TS
  FROM W_PLANNED_WORK pw
  JOIN W_SITE s ON s.SITE_N = pw.SITE_N
  LEFT JOIN W_CAPACITY_UPGRADE u ON pw.KIND = 'CAPACIDADE' AND u.UPGRADE_N = pw.REF_N
  LEFT JOIN W_BACKHAUL_UPGRADE bu ON pw.KIND = 'BACKHAUL' AND bu.BH_UPGRADE_N = pw.REF_N
  UNION ALL
  SELECT 'FIBRA', w.KIND, w.PLANT_WORK_N, NULL, w.CABINET_N, w.OLT_N, w.CABLE_N, m.DISTRICT, w.DESCRIPTION, TRUE,
         IFF(w.KIND = 'DESVIO_CABO', DATEADD(day, -(SELECT VALUE FROM REF_NETWORK_RULE WHERE RULE_CODE = 'ROADWORKS_NOTICE_DAYS')::INT, w.WORK_DATE),
             DATEADD(day, -21 - FLOOR(SYN_U(w.PLANT_WORK_N, 'pwop') * 21)::INT, w.WORK_DATE)), w.DOWN_FROM, w.DOWN_TO
  FROM W_PLANT_WORK w JOIN W_OLT o ON o.OLT_N = w.OLT_N JOIN W_MUNI m ON m.DICOFRE = o.DICOFRE
  UNION ALL
  -- A cable cut: the repair crew is sent within the hour; the work ends when the homes are back.
  SELECT 'FIBRA', 'REPARACAO_CABO', c.CABLE_N, NULL, cb.CABINET_N, cb.OLT_N, c.CABLE_N, m.DISTRICT,
         IFF(c.KIND = 'FEEDER', 'Reparação do cabo de alimentação do ', 'Reparação do cabo de distribuição do ') || ca.UNIT_CODE
           || IFF(c.IS_REBUILD, ' (reconstrução do traçado)', '') || ' - ' || COALESCE(lb.LABEL, c.EVENT_KEY),
         FALSE, c.CUT_AT::DATE, DATEADD(minute, 20 + FLOOR(40 * SYN_U(c.CABLE_N, c.EVENT_KEY || 'disp'))::INT, c.CUT_AT),
         DATEADD(minute, GREATEST(90, c.MIN_TO_FIX), c.CUT_AT)
  FROM W_PLANT_CUT c
  JOIN W_CABLE ca ON ca.CABLE_N = c.CABLE_N
  JOIN W_CABINET cb ON cb.CABINET_N = ca.CABINET_N
  JOIN W_MUNI m ON m.DICOFRE = cb.DICOFRE
  LEFT JOIN W_EVENT_LABEL lb ON lb.EVENT_KEY = c.EVENT_KEY
)
SELECT ROW_NUMBER() OVER (ORDER BY w.START_TS, w.DOMAIN, w.KIND, w.SRC_N) AS NWO_N, w.*,
       cd.CONTRACTOR_N,
       IFF(w.END_TS > DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM)), 'Em curso', 'Concluída')::VARCHAR AS STATUS
FROM w
LEFT JOIN W_CONTRACTOR_DISTRICT cd ON w.DOMAIN = 'FIBRA' AND w.KIND <> 'FIRMWARE_OLT' AND cd.DISTRICT = w.DISTRICT
WHERE w.START_TS::DATE <= (SELECT END_DATE FROM W_PARAM);

-- An OLT's software night raises a planned-outage alarm on the OLT (at its central office),
-- like the radio works' (02_world_66); its homes' outage is announced and counts neither
-- against the OLT's availability (KPI-OLT-DISP is unplanned downtime) nor against SLAs.
-- Rerunning this layer replaces them.
ALTER TABLE W_ALARM ADD COLUMN IF NOT EXISTS OLT_N NUMBER(38,0);
DELETE FROM W_ALARM WHERE ORIGIN = 'PLANNED' AND OLT_N IS NOT NULL;
INSERT INTO W_ALARM (ALARM_N, ORIGIN, SITE_N, RAISED, CLEARED, ALARM_TYPE, SPECIFIC_PROBLEM, PROBABLE_CAUSE, SEVERITY, SERVICE_AFFECTING, EVENT_KEY, CELL_N, IS_PLANNED, OLT_N)
SELECT (SELECT MAX(ALARM_N) FROM W_ALARM) + ROW_NUMBER() OVER (ORDER BY w.DOWN_FROM, w.OLT_N), 'PLANNED', ch.CO_SITE_N, w.DOWN_FROM, w.DOWN_TO,
       'equipmentAlarm', 'Trabalho programado: ' || w.DESCRIPTION, 'unavailable', 'warning', TRUE, NULL, NULL, TRUE, w.OLT_N
FROM W_PLANT_WORK w JOIN W_OLT_CHASSIS ch ON ch.OLT_N = w.OLT_N
WHERE w.KIND = 'FIRMWARE_OLT';

-- Business SLAs exclude planned works (02_world_67 counts only unplanned downtime); their
-- monthly report shows the planned minutes excluded, on the customer's fibre and on the radio
-- site serving most of its mobile lines.
CREATE OR REPLACE TABLE W_SLA_PLANNED AS
WITH fx AS (
  SELECT sm.SLA_N, sm.MONTH_START, SUM(DATEDIFF(minute, w.DOWN_FROM, w.DOWN_TO)) AS FIXED_MIN, COUNT(DISTINCT w.PLANT_WORK_N) AS FIXED_WORKS
  FROM W_SLA_MONTH sm
  JOIN (SELECT DISTINCT PLANT_WORK_N, CUST_N FROM W_PLANT_WORK_LINE) wl ON wl.CUST_N = sm.CUST_N
  JOIN W_PLANT_WORK w ON w.PLANT_WORK_N = wl.PLANT_WORK_N AND DATE_TRUNC(month, w.WORK_DATE) = sm.MONTH_START
  GROUP BY 1, 2
), mb AS (
  SELECT sm.SLA_N, sm.MONTH_START, SUM(DATEDIFF(minute, w.DOWN_FROM, w.DOWN_TO)) AS MOBILE_MIN, COUNT(*) AS MOBILE_WORKS
  FROM W_SLA_MONTH sm
  JOIN W_SLA s ON s.SLA_N = sm.SLA_N
  JOIN W_PLANNED_WORK w ON w.SITE_N = s.MOBILE_SITE_N AND DATE_TRUNC(month, w.WORK_DATE) = sm.MONTH_START
  GROUP BY 1, 2
)
SELECT sm.SLA_N, sm.MONTH_START, COALESCE(fx.FIXED_MIN, 0) AS FIXED_MIN, COALESCE(fx.FIXED_WORKS, 0) AS FIXED_WORKS,
       COALESCE(mb.MOBILE_MIN, 0) AS MOBILE_MIN, COALESCE(mb.MOBILE_WORKS, 0) AS MOBILE_WORKS
FROM W_SLA_MONTH sm
LEFT JOIN fx ON fx.SLA_N = sm.SLA_N AND fx.MONTH_START = sm.MONTH_START
LEFT JOIN mb ON mb.SLA_N = sm.SLA_N AND mb.MONTH_START = sm.MONTH_START
WHERE fx.SLA_N IS NOT NULL OR mb.SLA_N IS NOT NULL;

SELECT CASE
         WHEN (SELECT COUNT(*) FROM W_PLANT_WORK w JOIN W_CAL c ON c.D = w.WORK_DATE WHERE c.DOW > 4 OR c.IS_HOLIDAY) > 0
              OR (SELECT COUNT(*) FROM W_PLANT_WORK WHERE DOWN_FROM < WORK_DATE::TIMESTAMP_NTZ OR DOWN_TO > DATEADD(hour, 6, WORK_DATE::TIMESTAMP_NTZ)) > 0
           THEN 'CHECK FAILED (works): a plant work outside the night window or on a holiday'
          -- Every customer behind a plant work (and a customer by the notice day) gets its notice,
          -- 5 office days before. The notice day comes from the calendar: around holidays it is
          -- more than a week before the night.
          WHEN (SELECT COUNT(*) FROM (SELECT DISTINCT wl.PLANT_WORK_N, wl.CUST_N, w.WORK_DATE FROM W_PLANT_WORK_LINE wl
                                      JOIN W_PLANT_WORK w ON w.PLANT_WORK_N = wl.PLANT_WORK_N) x
                JOIN W_CAL wc ON wc.D = x.WORK_DATE
                JOIN W_CAL sc ON sc.IS_OFFICE_DAY
                 AND sc.OFFICE_IDX = wc.OFFICE_IDX - (SELECT VALUE FROM REF_NETWORK_RULE WHERE RULE_CODE = 'MAINTENANCE_NOTICE_BUSINESS_WORKING_DAYS')
                JOIN W_CUSTOMER c ON c.CUST_N = x.CUST_N AND c.ACQ_DATE <= sc.D
                JOIN W_CUST_LIFE cl ON cl.CUST_N = x.CUST_N AND COALESCE(cl.CHURN_DATE, '9999-12-31') > x.WORK_DATE
                LEFT JOIN W_WORK_NOTICE n ON n.PLANT_WORK_N = x.PLANT_WORK_N AND n.CUST_N = x.CUST_N WHERE n.NOTICE_N IS NULL) > 0
              OR (SELECT COUNT(*) FROM W_WORK_NOTICE n JOIN W_PLANT_WORK w ON w.PLANT_WORK_N = n.PLANT_WORK_N
                  JOIN W_CAL a ON a.D = n.SENT_DATE JOIN W_CAL b ON b.D = w.WORK_DATE WHERE b.OFFICE_IDX - a.OFFICE_IDX <> 5) > 0
           THEN 'CHECK FAILED (works): a customer behind a plant work without its notice 5 working days ahead'
         WHEN (SELECT COUNT(*) FROM W_NETWORK_WORK_ORDER WHERE END_TS <= START_TS OR CREATED_ON > START_TS::DATE) > 0
              OR (SELECT COUNT(*) FROM W_NETWORK_WORK_ORDER WHERE DOMAIN = 'FIBRA' AND KIND <> 'FIRMWARE_OLT' AND CONTRACTOR_N IS NULL) > 0
              OR (SELECT COUNT(*) FROM W_NETWORK_WORK_ORDER WHERE KIND = 'FIRMWARE_OLT' AND CONTRACTOR_N IS NOT NULL) > 0
           THEN 'CHECK FAILED (works): a work order that ends before it starts, is created after it starts, or a plant work without its crew'
         -- The rules the new works read exist; every OLT software night has its planned OLT
         -- alarm; diversions only on underground cables, ordered when the promoter gives
         -- notice; every backhaul upgrade night has its work order, created at its review.
         WHEN (SELECT COUNT(*) FROM REF_NETWORK_RULE WHERE VALUE > 0 AND RULE_CODE IN ('OLT_FIRMWARE_RELEASES_PER_YEAR', 'OLT_FIRMWARE_WAVE_WEEKS',
                 'OLT_FIRMWARE_OUTAGE_MIN', 'ROADWORKS_DIVERSIONS_PER_1000KM_YEAR', 'ROADWORKS_DIVERSION_OUTAGE_MIN', 'ROADWORKS_NOTICE_DAYS')) <> 6
              OR (SELECT COUNT_IF(KIND = 'FIRMWARE_OLT') FROM W_PLANT_WORK) = 0 OR (SELECT COUNT_IF(KIND = 'DESVIO_CABO') FROM W_PLANT_WORK) = 0
           THEN 'CHECK FAILED (works): OLT software or cable diversion rules missing (REF_NETWORK_RULE OLT_FIRMWARE_*, ROADWORKS_*), or none built'
         WHEN (SELECT COUNT(*) FROM W_PLANT_WORK w LEFT JOIN W_ALARM a ON a.ORIGIN = 'PLANNED' AND a.OLT_N = w.OLT_N AND a.RAISED = w.DOWN_FROM
               WHERE w.KIND = 'FIRMWARE_OLT' AND a.ALARM_N IS NULL) > 0
              OR (SELECT COUNT(*) FROM W_ALARM WHERE OLT_N IS NOT NULL) <> (SELECT COUNT_IF(KIND = 'FIRMWARE_OLT') FROM W_PLANT_WORK)
              OR (SELECT COUNT(*) FROM (SELECT OLT_N, DESCRIPTION FROM W_PLANT_WORK WHERE KIND = 'FIRMWARE_OLT' GROUP BY 1, 2 HAVING COUNT(*) > 1)) > 0
           THEN 'CHECK FAILED (works): an OLT software night without its planned alarm, or one OLT twice in a wave'
         WHEN (SELECT COUNT(*) FROM W_PLANT_WORK w JOIN W_CABLE c ON c.CABLE_N = w.CABLE_N WHERE w.KIND = 'DESVIO_CABO' AND c.MEDIA <> 'Subterrâneo') > 0
              OR (SELECT COUNT(*) FROM W_NETWORK_WORK_ORDER WHERE KIND = 'DESVIO_CABO'
                  AND CREATED_ON <> DATEADD(day, -(SELECT VALUE FROM REF_NETWORK_RULE WHERE RULE_CODE = 'ROADWORKS_NOTICE_DAYS')::INT, START_TS::DATE)) > 0
              OR (SELECT COUNT(*) FROM W_PLANNED_WORK pw LEFT JOIN W_NETWORK_WORK_ORDER w ON w.DOMAIN = 'RADIO' AND w.SRC_N = pw.WORK_N
                  LEFT JOIN W_BACKHAUL_UPGRADE u ON u.BH_UPGRADE_N = pw.REF_N
                  WHERE pw.KIND = 'BACKHAUL' AND (w.NWO_N IS NULL OR w.CREATED_ON <> DATEADD(day, 5, DATEADD(month, 3, u.ORDER_Q)))) > 0
           THEN 'CHECK FAILED (works): a diversion off the ducts or ordered off its notice, or a backhaul upgrade without its work order'
         ELSE 'works OK: ' || (SELECT COUNT(*) FROM W_PLANT_WORK) || ' plant works ('
              || (SELECT LISTAGG(KIND || ' ' || N, ', ') WITHIN GROUP (ORDER BY KIND) FROM (SELECT KIND, COUNT(*) AS N FROM W_PLANT_WORK GROUP BY 1))
              || '), ' || (SELECT COUNT(*) FROM W_PLANT_WORK_LINE) || ' line-nights, ' || (SELECT COUNT(*) FROM W_WORK_NOTICE)
              || ' notices; network work orders ' || (SELECT COUNT(*) FROM W_NETWORK_WORK_ORDER) || ' ('
              || (SELECT COUNT_IF(DOMAIN = 'RADIO') || ' radio (' || COUNT_IF(KIND = 'BACKHAUL') || ' backhaul), ' || COUNT_IF(DOMAIN = 'FIBRA' AND IS_PLANNED) || ' plant, '
                         || COUNT_IF(NOT IS_PLANNED) || ' cable repairs' FROM W_NETWORK_WORK_ORDER) || ')'
       END;
