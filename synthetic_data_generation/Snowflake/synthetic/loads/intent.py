"""Intents (TM Forum Intent Common Model TR290 v3.8, TIO v3) and the service problem behind each
outage credit.

SnowTelco's assurance already runs on objectives and rules held in SID. This module states them as
the intents an autonomous-networks intent manager would hold (IG1253, TR290):
- business intents, one per SLA tier (Ouro, Prata): every SLA customer's fibre access meets the
  tier's monthly availability and restore objectives (W_SLA, 02_world_67);
- service and resource intents, one per daily KPI threshold rule set (performance.RULES): every
  measured cell, OLT, backhaul link or contact-centre queue stays within the set's least severe
  limit. Sets 12 and 22, measured hourly on 28-29 April 2025 only, have none;
- capacity remediation intents, one per capacity alert of the quarterly review (02_world_69): the
  site's busy-hour PRB (or the link's utilisation) back under the planning limit once the upgrade
  is live. Each derives from the PRB or backhaul intent above it.
Reports follow TR290: one when the intent is accepted, then one a month (remediation: at
acceptance, at the go-live night and after 30 days in service). A month complies only if every
target member met every condition (TR290 compliance is true or false); the reports carry what was
observed: members measured and affected, crossings and the worst value. Intents run from the start
of the data window (est.: intent-based assurance came with the autonomous-networks programme).
The intents' and reports' expressions are Turtle in the TIO v3 vocabulary (see intent_ttl.py).
"""
from __future__ import annotations

from sidload import Entity, Link

from .assurance import FIXED_PROBLEMS, FP_BASE
from .catalog import vals
from .ids import CODES, W, register, sid
from .intent_ttl import intent_ttl_sql, report_ttl_sql

register("intent", {"INTENT": 820, "INTENT_REPORT": 821, "INTENT_LINK": 822, "CREDIT_CHAR_SPEC": 823, "CREDIT_CHAR": 824})

END = "'<% end_date %>'::DATE"
# Intent managers (TR292 imo:IntentManager) by operations layer (IG1251): the business layer sets
# customer intents, the service layer decomposes them, each resource domain handles its own.
KPI_INTENTS = [  # threshold set, code, name, owner, handler, layer, target (what each member is)
    (11, "DISP-CELULA", "Disponibilidade das células rádio", "ServiceIntentManager", "RanIntentManager", "RECURSO",
     "cada célula rádio LTE e NR"),
    (21, "QUEDAS", "Quedas de chamadas e sessões", "ServiceIntentManager", "RanIntentManager", "RECURSO",
     "cada célula rádio LTE e NR"),
    (31, "DEBITO", "Débito descendente por utilizador", "ServiceIntentManager", "RanIntentManager", "RECURSO",
     "cada célula rádio, por camada (LTE, NR 3,5 GHz, NR 700 MHz)"),
    (41, "PRB", "Ocupação de PRB na hora de ponta", "ServiceIntentManager", "RanIntentManager", "RECURSO",
     "cada célula rádio LTE e NR"),
    (61, "DISP-OLT", "Disponibilidade das OLT", "ServiceIntentManager", "FibreIntentManager", "RECURSO", "cada OLT GPON"),
    (71, "PON", "Ocupação de pico das portas PON", "ServiceIntentManager", "FibreIntentManager", "RECURSO", "cada OLT GPON"),
    (81, "LATENCIA", "Latência OLT-BNG", "ServiceIntentManager", "FibreIntentManager", "RECURSO", "cada OLT GPON"),
    (101, "BACKHAUL", "Ocupação do backhaul na hora de ponta", "ServiceIntentManager", "TransportIntentManager", "RECURSO",
     "cada ligação de backhaul"),
    (141, "NS60", "Nível de serviço do contact center (60 s)", "BusinessIntentManager", "CareIntentManager", "NEGOCIO",
     "cada fila de voz do contact center"),
    (171, "ABANDONO", "Abandono de chamadas no contact center", "BusinessIntentManager", "CareIntentManager", "NEGOCIO",
     "cada fila de voz do contact center"),
]
# What each KPI intent targets in SID (ROOT_ENTITY_RELATIONSHIP): the specifications of the
# measured resources (performance.MEASURED_SPECS), or the queues themselves.
KPI_TARGETS = [(s, "RESOURCE_SPEC", n) for s in (11, 21, 31, 41) for n in (6, 7)] + \
              [(s, "RESOURCE_SPEC", 8) for s in (61, 71, 81)] + [(101, "RESOURCE_SPEC", n) for n in (36, 37)]
PRB_INTENT, BACKHAUL_INTENT = 1000 + 41, 1000 + 101   # the parents of the remediation intents
CAPACITY_RULES = {"CELULA": 411, "BACKHAUL": 1011}    # the planning limits the remediation restores

PRELUDE = f"""
-- Load-time intents: the KPI intents' catalogue, one expectation per KPI condition, and the
-- members measured per month (what a month's compliance is counted over).
CREATE OR REPLACE TABLE {W}.L_INTENT_KPI AS
SELECT * FROM {vals(["SET_N", "CODE", "NAME", "OWNER", "HANDLER", "LAYER", "TARGET_TXT"], KPI_INTENTS)};

-- One expectation per KPI intent and technology: the set's least severe limit, the one a member
-- keeps to stay compliant (the more severe limits escalate the same crossing).
CREATE OR REPLACE TABLE {W}.L_INTENT_EXPECTATION AS
SELECT x.*, ROW_NUMBER() OVER (PARTITION BY x.INTENT_N ORDER BY x.RULE_N) AS EXP_K
FROM (SELECT 1000 + k.SET_N AS INTENT_N, k.SET_N, r.RULE_N, r.SRC, r.KPI_N, r.TECHNOLOGY, r.OP, r.LIMIT_V, r.LIMIT_TXT,
             r.UNIT_TXT, r.KPI_NAME
      FROM {W}.L_INTENT_KPI k JOIN {W}.L_PERFORMANCE_RULE r ON r.SET_N = k.SET_N
      QUALIFY ROW_NUMBER() OVER (PARTITION BY r.SET_N, COALESCE(r.TECHNOLOGY, '') ORDER BY r.SEV_RANK DESC, r.RULE_N) = 1) x;

-- Members measured per month: cells by technology and NR layer, as the throughput rules split
-- them, and all cells together; OLTs, backhaul links and contact-centre queues.
CREATE OR REPLACE TABLE {W}.L_INTENT_MEMBERS AS
WITH cell AS (
  SELECT DISTINCT DATE_TRUNC(month, k.D)::DATE AS MONTH_START, k.CELL_N,
         IFF(k.TECHNOLOGY = '5G', '5G ' || c.BAND, k.TECHNOLOGY) AS TECH
  FROM {W}.W_CELL_KPI_DAY k JOIN {W}.W_CELL c ON c.CELL_N = k.CELL_N
)
SELECT 1 AS SRC, TECH, MONTH_START, COUNT(*) AS MEMBERS FROM cell GROUP BY TECH, MONTH_START
UNION ALL SELECT 1, '', MONTH_START, COUNT(DISTINCT CELL_N) FROM cell GROUP BY MONTH_START
UNION ALL SELECT 3, '', DATE_TRUNC(month, D)::DATE, COUNT(DISTINCT OLT_N) FROM {W}.W_OLT_KPI_DAY GROUP BY DATE_TRUNC(month, D)
UNION ALL SELECT 4, '', DATE_TRUNC(month, D)::DATE, COUNT(DISTINCT LINK_N) FROM {W}.W_BACKHAUL_DAY GROUP BY DATE_TRUNC(month, D)
UNION ALL SELECT 6, '', DATE_TRUNC(month, D)::DATE, COUNT(DISTINCT QUEUE_K) FROM {W}.W_CARE_QUEUE_DAY GROUP BY DATE_TRUNC(month, D);

-- Each KPI expectation per month: members measured, members with a crossing, crossings and the
-- worst value with the member it was measured on (a crossing counts under its most severe rule,
-- which is in the same set).
CREATE OR REPLACE TABLE {W}.L_INTENT_KPI_MONTH AS
WITH x AS (
  SELECT e.INTENT_N, e.EXP_K, DATE_TRUNC(month, c.PERIOD_START)::DATE AS MONTH_START,
         COUNT(*) AS CROSSINGS, COUNT(DISTINCT c.OBJ_N) AS AFFECTED, MIN(c.V) AS MIN_V, MAX(c.V) AS MAX_V,
         GET(ARRAY_AGG(c.OBJ_N) WITHIN GROUP (ORDER BY c.V, c.OBJ_N), 0)::NUMBER AS MIN_OBJ,
         GET(ARRAY_AGG(c.OBJ_N) WITHIN GROUP (ORDER BY c.V DESC, c.OBJ_N), 0)::NUMBER AS MAX_OBJ
  FROM {W}.L_PERFORMANCE_CROSSING c
  JOIN {W}.L_PERFORMANCE_RULE r ON r.RULE_N = c.RULE_N
  JOIN {W}.L_INTENT_EXPECTATION e ON e.SET_N = r.SET_N AND COALESCE(e.TECHNOLOGY, '') = COALESCE(r.TECHNOLOGY, '')
  GROUP BY 1, 2, 3
)
SELECT e.INTENT_N, e.EXP_K, m.MONTH_START, m.MEMBERS, COALESCE(x.CROSSINGS, 0) AS CROSSINGS,
       COALESCE(x.AFFECTED, 0) AS AFFECTED, IFF(e.OP = '<', x.MIN_V, x.MAX_V) AS WORST_V,
       IFF(e.OP = '<', x.MIN_OBJ, x.MAX_OBJ) AS WORST_OBJ, COALESCE(x.AFFECTED, 0) = 0 AS RESULT
FROM {W}.L_INTENT_EXPECTATION e
JOIN {W}.L_INTENT_MEMBERS m ON m.SRC = e.SRC AND m.TECH = COALESCE(e.TECHNOLOGY, '')
LEFT JOIN x ON x.INTENT_N = e.INTENT_N AND x.EXP_K = e.EXP_K AND x.MONTH_START = m.MONTH_START;

-- Each SLA tier per month: SLA-months measured, those that missed availability or restore time
-- (força maior excluded upstream), the worst values and the credits billed.
CREATE OR REPLACE TABLE {W}.L_INTENT_SLA_MONTH AS
SELECT TIER_N AS INTENT_N, MONTH_START, ANY_VALUE(NOTICE_DATE) AS NOTICE_DATE, COUNT(*) AS MEMBERS,
       COUNT_IF(AVAILABILITY_BREACH) AS AV_AFFECTED, COUNT_IF(RESTORE_BREACH) AS RS_AFFECTED,
       COUNT_IF(AVAILABILITY_BREACH OR RESTORE_BREACH) AS AFFECTED,
       MIN(AVAILABILITY_PCT) AS WORST_AV, MAX(MAX_RESTORE_H) AS WORST_RS, SUM(COALESCE(CREDIT_EUR, 0)) AS CREDIT_EUR
FROM {W}.L_PERFORMANCE_SLA_MONTH
GROUP BY 1, 2;

-- Capacity alerts with the upgrade they led to and the load before and after it: the site's
-- 800/1800 MHz cells (or the backhaul link) 30 days either side of the go-live night, as the
-- semantic layer measures the relief (24_facts_network.sql), and the most days a cell (or the
-- link) was still over the planning limit in the 30 days after: the remediation holds while that
-- stays under the review's trigger (CAPACITY_REVIEW_HOT_DAYS), as the quarterly review judges it.
CREATE OR REPLACE TABLE {W}.L_INTENT_CAPACITY AS
WITH a AS (
  SELECT a.*, COALESCE(u.LIVE_ON, b.LIVE_ON) AS LIVE_ON, u.BAND AS NEW_BAND, b.TO_LABEL,
         r.RULE_N, r.LIMIT_V, r.LIMIT_TXT, r.UNIT_TXT, r.KPI_NAME
  FROM {W}.W_CAPACITY_ALERT a
  LEFT JOIN {W}.W_CAPACITY_UPGRADE u ON a.KIND = 'CELULA' AND u.UPGRADE_N = a.REF_N
  LEFT JOIN {W}.W_BACKHAUL_UPGRADE b ON a.KIND = 'BACKHAUL' AND b.BH_UPGRADE_N = a.REF_N
  JOIN {W}.L_PERFORMANCE_RULE r ON r.RULE_N = IFF(a.KIND = 'CELULA', {CAPACITY_RULES["CELULA"]}, {CAPACITY_RULES["BACKHAUL"]})
), d AS (
  -- Daily values as SID stores them (PRB to one decimal), so the averages match the facts'.
  SELECT a.ALERT_N, c.CELL_N AS OBJ_N, k.D >= a.LIVE_ON AS AFTER, ROUND(k.PRB_PCT, 1)::NUMBER(38, 12) AS V,
         ROUND(k.PRB_PCT, 1) > a.LIMIT_V AS HOT
  FROM a
  JOIN {W}.W_CELL c ON c.SITE_N = a.SITE_N AND c.BAND IN ('B3', 'B20')
  JOIN {W}.W_CELL_KPI_DAY k ON k.CELL_N = c.CELL_N AND k.D BETWEEN DATEADD(day, -30, a.LIVE_ON) AND DATEADD(day, 29, a.LIVE_ON)
  WHERE a.KIND = 'CELULA' AND a.LIVE_ON <= {END}
  UNION ALL
  SELECT a.ALERT_N, a.LINK_N, k.D >= a.LIVE_ON, k.UTIL_PCT::NUMBER(38, 12), k.UTIL_PCT > a.LIMIT_V
  FROM a JOIN {W}.W_BACKHAUL_DAY k ON k.LINK_N = a.LINK_N AND k.D BETWEEN DATEADD(day, -30, a.LIVE_ON) AND DATEADD(day, 29, a.LIVE_ON)
  WHERE a.KIND = 'BACKHAUL' AND a.LIVE_ON <= {END}
), hot AS (
  SELECT ALERT_N, MAX(N) AS HOT_AFTER FROM (SELECT ALERT_N, OBJ_N, COUNT_IF(AFTER AND HOT) AS N FROM d GROUP BY 1, 2) GROUP BY 1
), m AS (
  SELECT ALERT_N, AVG(IFF(NOT AFTER, V, NULL)) AS BEFORE_V, AVG(IFF(AFTER, V, NULL)) AS AFTER_V FROM d GROUP BY 1
)
SELECT a.*, s.SITE_CODE, 'ALC-' || TO_VARCHAR(a.RAISED_ON, 'YYYYMMDD') || '-' || a.ALERT_N AS ALERT_NUMBER,
       ROUND(m.BEFORE_V, 1)::FLOAT AS BEFORE_V, ROUND(m.AFTER_V, 1)::FLOAT AS AFTER_V, h.HOT_AFTER,
       (SELECT VALUE FROM {W}.REF_NETWORK_RULE WHERE RULE_CODE = 'CAPACITY_REVIEW_HOT_DAYS') AS REVIEW_HOT_DAYS
FROM a
JOIN {W}.W_SITE s ON s.SITE_N = a.SITE_N
LEFT JOIN m ON m.ALERT_N = a.ALERT_N
LEFT JOIN hot h ON h.ALERT_N = a.ALERT_N;

-- The intents.
CREATE OR REPLACE TABLE {W}.L_INTENT AS
WITH cond AS (
  SELECT INTENT_N, LISTAGG(KPI_NAME || IFF(OP = '<', ' de pelo menos ', ' até ') || LIMIT_TXT || UNIT_TXT
                           || CASE TECHNOLOGY WHEN '4G' THEN ' nas células LTE' WHEN '5G n78' THEN ' nas células NR 3,5 GHz'
                                              WHEN '5G n28' THEN ' nas células NR 700 MHz' ELSE '' END, '; ')
                   WITHIN GROUP (ORDER BY EXP_K) AS TXT
  FROM {W}.L_INTENT_EXPECTATION GROUP BY 1
)
SELECT t.TIER_N AS INTENT_N, 'SLA' AS KIND, 'NEGOCIO' AS LAYER, 'INT-SLA-' || t.TIER AS CODE,
       'SLA ' || t.TIER_NAME || ': disponibilidade e reposição dos acessos de fibra' AS NAME,
       'Cada acesso de fibra com SLA ' || t.TIER_NAME || ' tem disponibilidade mensal de pelo menos '
         || TO_VARCHAR(t.TARGET_PCT) || '% e reposição até ' || t.RESTORE_TARGET_H || ' h (sem força maior)' AS DESCR,
       'BusinessIntentManager' AS OWNER, 'ServiceIntentManager' AS HANDLER,
       p.START_DATE::TIMESTAMP_NTZ AS SINCE, NULL::TIMESTAMP_NTZ AS UNTIL, NULL::NUMBER AS PARENT_N,
       t.TIER_N, t.TIER, t.TIER_NAME, t.TARGET_PCT, t.RESTORE_TARGET_H, NULL::NUMBER AS SET_N, NULL::NUMBER AS ALERT_N
FROM {W}.L_PERFORMANCE_TIER t CROSS JOIN {W}.W_PARAM p
UNION ALL
SELECT 1000 + k.SET_N, 'KPI', k.LAYER, 'INT-KPI-' || k.CODE, k.NAME, k.NAME || ' em ' || k.TARGET_TXT || ': ' || c.TXT,
       k.OWNER, k.HANDLER, p.START_DATE::TIMESTAMP_NTZ, NULL, NULL, NULL, NULL, NULL, NULL, NULL, k.SET_N, NULL
FROM {W}.L_INTENT_KPI k JOIN cond c ON c.INTENT_N = 1000 + k.SET_N CROSS JOIN {W}.W_PARAM p
UNION ALL
SELECT 100000 + a.ALERT_N, 'CAPACIDADE', 'RECURSO', 'INT-CAP-' || a.ALERT_NUMBER,
       IFF(a.KIND = 'CELULA', 'Capacidade rádio do site ', 'Capacidade do backhaul do site ') || a.SITE_CODE,
       'Remediação do alerta ' || a.ALERT_NUMBER || ': ' || LOWER(a.KPI_NAME) || ' até ' || a.LIMIT_TXT || a.UNIT_TXT
         || IFF(a.KIND = 'CELULA', ' nas células 800/1800 MHz do site, com nova portadora ' || a.NEW_BAND,
                ' na ligação do site, com ' || LOWER(LEFT(a.TO_LABEL, 1)) || SUBSTR(a.TO_LABEL, 2)),
       'CapacityPlanningIntentManager', IFF(a.KIND = 'CELULA', 'RanIntentManager', 'TransportIntentManager'),
       DATEADD(hour, 9, a.RAISED_ON::TIMESTAMP_NTZ),
       IFF(DATEADD(day, 30, a.LIVE_ON) <= {END}, DATEADD(hour, 8, DATEADD(day, 30, a.LIVE_ON)::TIMESTAMP_NTZ), NULL),
       IFF(a.KIND = 'CELULA', {PRB_INTENT}, {BACKHAUL_INTENT}), NULL, NULL, NULL, NULL, NULL, NULL, a.ALERT_N
FROM {W}.L_INTENT_CAPACITY a;

-- The day monthly reports go out: the first working day after the month (KPI intents, 08:00).
-- SLA tiers report with the SLA reports, on the third working day (NOTICE_DATE, 10:00).
CREATE OR REPLACE TABLE {W}.L_INTENT_REPORT_DAY AS
SELECT DATEADD(month, -1, MONTH_START) AS MONTH_START, MIN(D) AS REPORT_DAY
FROM {W}.W_DAY WHERE NOT IS_WEEKEND AND NOT COALESCE(IS_HOLIDAY, FALSE)
GROUP BY 1;

-- The reports: on acceptance (TR290 IntentAccepted), then monthly; a remediation intent reports
-- on acceptance (still degraded: the alert's hot days), at the go-live night and 30 days later.
CREATE OR REPLACE TABLE {W}.L_INTENT_REPORT AS
WITH r AS (
  SELECT INTENT_N, 'ACEITE' AS STAGE, NULL::DATE AS MONTH_START, DATEADD(hour, 8, SINCE) AS TS, NULL::BOOLEAN AS COMPLIANT
  FROM {W}.L_INTENT WHERE KIND IN ('SLA', 'KPI')
  UNION ALL
  SELECT m.INTENT_N, 'MENSAL', m.MONTH_START, DATEADD(hour, 8, d.REPORT_DAY::TIMESTAMP_NTZ), BOOLAND_AGG(m.RESULT)
  FROM {W}.L_INTENT_KPI_MONTH m JOIN {W}.L_INTENT_REPORT_DAY d ON d.MONTH_START = m.MONTH_START
  GROUP BY 1, 2, 3, 4
  UNION ALL
  SELECT INTENT_N, 'MENSAL', MONTH_START, DATEADD(hour, 10, NOTICE_DATE::TIMESTAMP_NTZ), AFFECTED = 0
  FROM {W}.L_INTENT_SLA_MONTH WHERE NOTICE_DATE IS NOT NULL
  UNION ALL
  SELECT 100000 + ALERT_N, 'ACEITE', NULL, DATEADD(hour, 9, RAISED_ON::TIMESTAMP_NTZ), FALSE FROM {W}.L_INTENT_CAPACITY
  UNION ALL
  SELECT 100000 + ALERT_N, 'EXECUCAO', NULL, DATEADD(hour, 7, LIVE_ON::TIMESTAMP_NTZ), FALSE
  FROM {W}.L_INTENT_CAPACITY WHERE LIVE_ON <= {END}
  UNION ALL
  SELECT 100000 + ALERT_N, 'VERIFICACAO', NULL, DATEADD(hour, 8, DATEADD(day, 30, LIVE_ON)::TIMESTAMP_NTZ), HOT_AFTER < REVIEW_HOT_DAYS
  FROM {W}.L_INTENT_CAPACITY WHERE DATEADD(day, 30, LIVE_ON) <= {END}
)
SELECT r.*, ROW_NUMBER() OVER (PARTITION BY r.INTENT_N ORDER BY r.TS, r.STAGE) AS SEQ
FROM r WHERE r.TS < DATEADD(day, 1, {END});

-- Each intent's handling state is its latest report's (TR290: degraded until shown compliant).
CREATE OR REPLACE TABLE {W}.L_INTENT_STATE AS
SELECT INTENT_N, CASE WHEN COMPLIANT THEN 'StateCompliant' WHEN NOT COMPLIANT THEN 'StateDegraded' ELSE 'StateIntentReceived' END AS STATE
FROM {W}.L_INTENT_REPORT
QUALIFY ROW_NUMBER() OVER (PARTITION BY INTENT_N ORDER BY SEQ DESC) = 1;

-- What each intent is about (ROOT_ENTITY_RELATIONSHIP): an SLA tier's specification, the KPI
-- intents' measured resource specifications or queues, a remediation's cells or link, and the
-- intent a remediation derives from.
CREATE OR REPLACE TABLE {W}.L_INTENT_LINK AS
WITH l AS (
  SELECT INTENT_N, 'SLA_SPEC' AS TARGET_KIND, TIER_N AS TARGET_N, 'Alvo da intenção' AS TYPE, SINCE, UNTIL
  FROM {W}.L_INTENT WHERE KIND = 'SLA'
  UNION ALL
  SELECT 1000 + v.SET_N, v.KIND, v.N, 'Alvo da intenção', i.SINCE, i.UNTIL
  FROM {vals(["SET_N", "KIND", "N"], KPI_TARGETS)} JOIN {W}.L_INTENT i ON i.INTENT_N = 1000 + v.SET_N
  UNION ALL
  SELECT i.INTENT_N, 'QUEUE', 300 + q.QUEUE_K, 'Alvo da intenção', i.SINCE, i.UNTIL
  FROM {W}.L_INTENT i JOIN (SELECT DISTINCT QUEUE_K FROM {W}.W_CARE_QUEUE_DAY) q ON i.SET_N IN (141, 171)
  UNION ALL
  SELECT i.INTENT_N, 'CELL', c.CELL_N, 'Alvo da intenção', i.SINCE, i.UNTIL
  FROM {W}.L_INTENT i JOIN {W}.L_INTENT_CAPACITY a ON 100000 + a.ALERT_N = i.INTENT_N AND a.KIND = 'CELULA'
  JOIN {W}.W_CELL c ON c.SITE_N = a.SITE_N AND c.BAND IN ('B3', 'B20')
  UNION ALL
  SELECT i.INTENT_N, 'LINK', a.LINK_N, 'Alvo da intenção', i.SINCE, i.UNTIL
  FROM {W}.L_INTENT i JOIN {W}.L_INTENT_CAPACITY a ON 100000 + a.ALERT_N = i.INTENT_N AND a.KIND = 'BACKHAUL'
  UNION ALL
  SELECT INTENT_N, 'INTENT', PARENT_N, 'Derivada da intenção', SINCE, UNTIL FROM {W}.L_INTENT WHERE PARENT_N IS NOT NULL
)
SELECT l.*, ROW_NUMBER() OVER (ORDER BY l.INTENT_N, l.TARGET_KIND, l.TARGET_N) AS LINK_N FROM l;
"""

# The service problem behind each outage credit (Lei 16/2022 art. 129.º, 02_world_70). A fixed
# access month names the storm or fire that kept the line down longest: its problem is that
# event's cut in the line's OLT area (fibre) or municipality (copper), numbered as assurance.py
# numbers it. A mobile month: the longest outage of the radio site serving most of the
# customer's lines (the month's event first, when the credit names one).
CREDIT_PRELUDE = f"""
CREATE OR REPLACE TABLE {W}.L_INTENT_CREDIT_PROBLEM AS
WITH credit AS (
  SELECT ch.CHARGE_N, b.CUST_N, DATEADD(month, -1, b.MONTH_START) AS DOWN_MONTH, b.BILL_DATE
  FROM {W}.W_CHARGE ch JOIN {W}.W_BILL b ON b.BILL_N = ch.BILL_N
  WHERE ch.CHARGE_TYPE = 'CREDITO' AND ch.DESCRIPTION LIKE 'Crédito por indisponibilidade%'
), dn AS (
  SELECT * FROM {W}.W_SERVICE_DOWN_MONTH
  WHERE DOWN_MIN > (SELECT VALUE * 60 FROM {W}.REF_NETWORK_RULE WHERE RULE_CODE = 'OUTAGE_CREDIT_HOURS')
), fixed AS (
  SELECT f.CUST_N, m.MONTH_START, fp.FP_N, fp.DOWN_FROM,
         SUM(DATEDIFF(minute, GREATEST(f.DOWN_FROM, m.MONTH_START::TIMESTAMP_NTZ),
                      LEAST(f.DOWN_TO, DATEADD(day, 1, m.MONTH_END)::TIMESTAMP_NTZ))) AS MIN_DOWN
  FROM {W}.W_FIXED_OUTAGE f
  JOIN {W}.W_MONTH m ON f.DOWN_FROM < DATEADD(day, 1, m.MONTH_END) AND f.DOWN_TO > m.MONTH_START
  JOIN {W}.W_LINE_SITE ls ON ls.LINE_N = f.LINE_N
  JOIN {FIXED_PROBLEMS} ON fp.EVENT_KEY = f.EVENT_KEY AND fp.AREA_KIND = IFF(ls.OLT_N IS NULL, 'COBRE', 'FIBRA')
   AND fp.AREA_N = COALESCE(ls.OLT_N, ls.DICOFRE::NUMBER)
  JOIN dn ON dn.CUST_N = f.CUST_N AND dn.MONTH_START = m.MONTH_START AND dn.SERVICE = 'FIXED' AND dn.EVENT_KEY = f.EVENT_KEY
  GROUP BY 1, 2, 3, 4
  QUALIFY ROW_NUMBER() OVER (PARTITION BY f.CUST_N, m.MONTH_START ORDER BY MIN_DOWN DESC, fp.FP_N) = 1
), main_site AS (
  SELECT l.CUST_N, ls.SITE_N
  FROM {W}.W_LINE l JOIN {W}.W_LINE_SITE ls ON ls.LINE_N = l.LINE_N
  WHERE l.LINE_TYPE = 'MOBILE'
  GROUP BY l.CUST_N, ls.SITE_N
  QUALIFY ROW_NUMBER() OVER (PARTITION BY l.CUST_N ORDER BY COUNT(*) DESC, ls.SITE_N) = 1
), mob AS (
  SELECT dn.CUST_N, dn.MONTH_START, o.OUTAGE_N, o.DOWN_FROM
  FROM dn
  JOIN main_site ms ON ms.CUST_N = dn.CUST_N
  JOIN {W}.W_MONTH m ON m.MONTH_START = dn.MONTH_START
  JOIN {W}.W_SITE_OUTAGE o ON o.SITE_N = ms.SITE_N AND o.DOWN_FROM < DATEADD(day, 1, m.MONTH_END) AND o.DOWN_TO > m.MONTH_START
  WHERE dn.SERVICE = 'MOBILE'
  QUALIFY ROW_NUMBER() OVER (PARTITION BY dn.CUST_N, dn.MONTH_START
                             ORDER BY (o.EVENT_KEY IS NOT DISTINCT FROM dn.EVENT_KEY) DESC,
                                      DATEDIFF(minute, GREATEST(o.DOWN_FROM, m.MONTH_START::TIMESTAMP_NTZ),
                                               LEAST(o.DOWN_TO, DATEADD(day, 1, m.MONTH_END)::TIMESTAMP_NTZ)) DESC, o.OUTAGE_N) = 1
)
SELECT c.CHARGE_N, c.BILL_DATE, dn.SERVICE,
       COALESCE('SP-' || TO_VARCHAR(fx.DOWN_FROM, 'YYYYMMDD') || '-F' || fx.FP_N,
                'SP-' || TO_VARCHAR(mo.DOWN_FROM, 'YYYYMMDD') || '-' || mo.OUTAGE_N) AS PROBLEM_IDENTIFIER,
       IFF(fx.FP_N IS NOT NULL, {FP_BASE} + fx.FP_N, mo.OUTAGE_N) AS PROBLEM_N
FROM credit c
JOIN dn ON dn.CUST_N = c.CUST_N AND dn.MONTH_START = c.DOWN_MONTH
LEFT JOIN fixed fx ON dn.SERVICE = 'FIXED' AND fx.CUST_N = dn.CUST_N AND fx.MONTH_START = dn.MONTH_START
LEFT JOIN mob mo ON dn.SERVICE = 'MOBILE' AND mo.CUST_N = dn.CUST_N AND mo.MONTH_START = dn.MONTH_START;
"""
CREDIT_CHAR = ("Problema de serviço na origem", "string",
               "Identificador do problema de serviço (SP-...) cuja indisponibilidade originou o crédito automático "
               "(Lei 16/2022, art. 129.º)")


def specs() -> list:
    s: list = [PRELUDE]
    # The Turtle expressions (TIO v3) and report summaries, added to L_INTENT and L_INTENT_REPORT.
    s.append(intent_ttl_sql())
    s.append(report_ttl_sql())
    s.append(Entity(
        "INTENT", f"""{W}.L_INTENT i JOIN {W}.L_INTENT_STATE st ON st.INTENT_N = i.INTENT_N
JOIN {W}.L_INTENT_TTL x ON x.INTENT_N = i.INTENT_N""", sid("INTENT", "i.INTENT_N"),
        {"EXPRESSION": "x.TTL", "EXPRESSION_LANGUAGE": "'Turtle'", "HANDLING_STATE": "st.STATE",
         "INTENT.VALID_FOR_START_DATE_TIME": "i.SINCE", "INTENT.VALID_FOR_END_DATE_TIME": "i.UNTIL",
         "ROOT_ENTITY.ID": "i.CODE", "ROOT_ENTITY.NAME": "i.NAME", "ROOT_ENTITY.DESCRIPTION": "i.DESCR"},
        label="intents: SLA tiers, KPI threshold rule sets and capacity remediations"))
    s.append(Entity(
        "INTENT_REPORT", f"""{W}.L_INTENT_REPORT r JOIN {W}.L_INTENT i ON i.INTENT_N = r.INTENT_N
JOIN {W}.L_INTENT_REPORT_TTL x ON x.INTENT_N = r.INTENT_N AND x.SEQ = r.SEQ""",
        sid("INTENT_REPORT", "r.INTENT_N * 1000 + r.SEQ"),
        {"EXPRESSION": "x.TTL", "EXPRESSION_LANGUAGE": "'Turtle'", "REPORT_SEQUENCE_NUMBER": "r.SEQ", "REPORT_TIMESTAMP": "r.TS",
         "INTENT_ID": sid("INTENT", "r.INTENT_N"),
         # TMF921 conventions the portal's intent monitor reads: "Report N", and a summary that
         # starts with the outcome (Compliant, Degraded or Accepted).
         "ROOT_ENTITY.ID": "i.CODE || '-R' || r.SEQ", "ROOT_ENTITY.NAME": "'Report ' || r.SEQ",
         "ROOT_ENTITY.DESCRIPTION": "x.DESCR"},
        label="intent reports"))
    target = (f"CASE l.TARGET_KIND WHEN 'SLA_SPEC' THEN {sid('SLA_AGREEMENT_SPEC', 'l.TARGET_N')} "
              f"WHEN 'RESOURCE_SPEC' THEN {sid('RESOURCE_SPEC', 'l.TARGET_N')} WHEN 'QUEUE' THEN {sid('WF_ORG_ROLE', 'l.TARGET_N')} "
              f"WHEN 'CELL' THEN {sid('CELL_EQUIPMENT', 'l.TARGET_N')} WHEN 'LINK' THEN {sid('PHYS_LINK', 'l.TARGET_N')} "
              f"ELSE {sid('INTENT', 'l.TARGET_N')} END")
    s.append(Link(
        "ROOT_ENTITY_RELATIONSHIP", f"{W}.L_INTENT_LINK l",
        {"ROOT_ENTITY_RELATIONSHIP_ID": sid("INTENT_LINK", "l.LINK_N"), "ROOT_ENTITY_ID": sid("INTENT", "l.INTENT_N"),
         "ROOT_ENTITY2_ID": target, "TYPE": "l.TYPE", "MINIMUM_NUMBER": "1", "MAXIMUM_NUMBER": "1", "DEFAULT_NUMBER": "1",
         "VALID_FOR_START_DATE_TIME": "l.SINCE", "VALID_FOR_END_DATE_TIME": "l.UNTIL"},
        label="intent -> what it targets, and the intent a remediation derives from"))

    s.append(CREDIT_PRELUDE)
    s.append(Link(
        "CHARACTERISTIC_SPECIFICATION", vals(["NAME", "VALUE_TYPE", "DESCR"], [CREDIT_CHAR]),
        {"CHARACTERISTIC_SPECIFICATION_ID": sid("CREDIT_CHAR_SPEC", "1"), "NAME": "v.NAME", "VALUE_TYPE": "v.VALUE_TYPE",
         "DESCRIPTION": "v.DESCR", "ID": "'CAR-CRED-1'", "MIN_CARDINALITY": "0", "MAX_CARDINALITY": "1", "EXTENSIBLE": "FALSE"},
        label="outage credit characteristic: the service problem behind it"))
    s.append(Link(
        "CHARACTERISTIC_VALUE", f"{W}.L_INTENT_CREDIT_PROBLEM p",
        {"CHARACTERISTIC_VALUE_ID": sid("CREDIT_CHAR", "p.CHARGE_N"), "VALUE": "p.PROBLEM_IDENTIFIER",
         "VALID_FOR_START_DATE_TIME": "p.BILL_DATE::TIMESTAMP_NTZ", "APPLIED_CUSTOMER_BILLING_RATE_ID": sid("CHARGE", "p.CHARGE_N"),
         "CHARACTERISTIC_SPECIFICATION_ID": sid("CREDIT_CHAR_SPEC", "1")},
        where="p.PROBLEM_IDENTIFIER IS NOT NULL", label="outage credit -> the service problem behind it"))
    return s


def checks() -> str:
    """Validate rows (V_RESULT): intents, their reports and the outage credits' problems, read from SID."""
    def row(kind: str, name: str, value: str, ok: str, target: str) -> str:
        return (f"SELECT '{kind}', '{name} = ' || TO_VARCHAR({value}), IFF({ok}, 'OK', 'WARN'), '{target}', "
                "CURRENT_TIMESTAMP()::TIMESTAMP_NTZ FROM v")
    intent_code = f"FLOOR(i.INTENT_ID / 1e13) = {CODES['INTENT']}"
    return f"""
-- Intents (TR290 v3.8): one per SLA tier, per daily KPI threshold rule set and per capacity alert,
-- each with its reports in sequence from 1, Turtle expressions and SID's handling states; every
-- outage credit names the service problem behind it.
INSERT INTO {W}.V_RESULT
WITH i AS (
  SELECT i.INTENT_ID, i.HANDLING_STATE, i.EXPRESSION, i.EXPRESSION_LANGUAGE, re.ID
  FROM SID_CORE.COMMON.INTENT i JOIN SID_CORE.COMMON.ROOT_ENTITY re ON re.ROOT_ENTITY_ID = i.INTENT_ID
  WHERE {intent_code}
), r AS (
  SELECT r.INTENT_ID, COUNT(*) AS N, MIN(r.REPORT_SEQUENCE_NUMBER) AS FIRST_SEQ, MAX(r.REPORT_SEQUENCE_NUMBER) AS LAST_SEQ,
         COUNT_IF(r.EXPRESSION IS NULL OR r.EXPRESSION NOT LIKE '%icm:IntentReport%') AS NO_TTL
  FROM SID_CORE.COMMON.INTENT_REPORT r JOIN i ON i.INTENT_ID = r.INTENT_ID
  GROUP BY 1
), credit AS (
  SELECT rt.APPLIED_CUSTOMER_BILLING_RATE_ID AS RATE_ID, cv.VALUE, p.PROBLEM_IDENTIFIER
  FROM SID_CORE.COMMON.APPLIED_CUSTOMER_BILLING_RATE rt
  LEFT JOIN SID_CORE.COMMON.CHARACTERISTIC_VALUE cv ON cv.APPLIED_CUSTOMER_BILLING_RATE_ID = rt.APPLIED_CUSTOMER_BILLING_RATE_ID
   AND cv.CHARACTERISTIC_SPECIFICATION_ID = {sid('CREDIT_CHAR_SPEC', '1')}
  LEFT JOIN SID_CORE.COMMON.PROBLEM p ON p.PROBLEM_IDENTIFIER = cv.VALUE
  WHERE rt.DESCRIPTION LIKE 'Crédito por indisponibilidade%'
), v AS (
  SELECT (SELECT COUNT_IF(ID LIKE 'INT-SLA-%') FROM i) AS SLA_INTENTS, (SELECT COUNT_IF(ID LIKE 'INT-KPI-%') FROM i) AS KPI_INTENTS,
         (SELECT COUNT_IF(ID LIKE 'INT-CAP-%') FROM i) AS CAP_INTENTS, (SELECT COUNT(*) FROM {W}.W_CAPACITY_ALERT) AS ALERTS,
         (SELECT COUNT(*) FROM i LEFT JOIN r ON r.INTENT_ID = i.INTENT_ID
           WHERE r.N IS NULL OR r.FIRST_SEQ <> 1 OR r.LAST_SEQ <> r.N) AS BAD_SEQUENCE,
         (SELECT COALESCE(SUM(N), 0) FROM r) AS REPORTS, (SELECT COALESCE(SUM(NO_TTL), 0) FROM r) AS REPORTS_NO_TTL,
         (SELECT COUNT_IF(EXPRESSION_LANGUAGE <> 'Turtle' OR EXPRESSION NOT LIKE '%icm:Intent%'
                          OR HANDLING_STATE NOT IN ('StateIntentReceived', 'StateCompliant', 'StateDegraded', 'StateFinalizing')) FROM i)
           AS BAD_INTENTS,
         (SELECT COUNT(*) FROM credit) AS CREDITS, (SELECT COUNT_IF(PROBLEM_IDENTIFIER IS NULL) FROM credit) AS CREDITS_NO_PROBLEM
)
{row("STORY", "Intents: SLA tiers, KPI rule sets, capacity remediations (alerts)",
     "SLA_INTENTS || ', ' || KPI_INTENTS || ', ' || CAP_INTENTS || ' (' || ALERTS || ')'",
     "SLA_INTENTS = 2 AND KPI_INTENTS = 10 AND CAP_INTENTS = ALERTS AND ALERTS > 0", "2, 10, one per capacity alert")}
UNION ALL
{row("STORY", "Intents without reports numbered 1..n", "BAD_SEQUENCE", "BAD_SEQUENCE = 0", "0")}
UNION ALL
{row("STORY", "Intent reports without a TIO intent report expression", "REPORTS_NO_TTL || ' of ' || REPORTS",
     "REPORTS_NO_TTL = 0 AND REPORTS > 0", "0")}
UNION ALL
{row("STORY", "Intents not in Turtle or with a handling state SID does not list", "BAD_INTENTS", "BAD_INTENTS = 0", "0")}
UNION ALL
{row("STORY", "Outage credits without the service problem behind them", "CREDITS_NO_PROBLEM || ' of ' || CREDITS",
     "CREDITS_NO_PROBLEM = 0 AND CREDITS > 0", "0 (Lei 16/2022 art. 129.º)")};
"""
