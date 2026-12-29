-- =============================================================================
-- SnowTelco world model, part 8c: field force. Installation and repair visits are
-- done by technicians of contractor firms (fictional; W_CONTRACTOR, 02_world_85), each
-- serving a group of districts. Teams are sized for ~3.3 visits per technician per
-- working day. Every technician has fibre skills; satellite TV and copper (ADSL/voice)
-- jobs go only to technicians who have those skills.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Work specifications (one skill each).
CREATE OR REPLACE TABLE W_WORK_SPEC AS
SELECT column1 AS SPEC_K, column2 AS NAME, column3 AS STD_HOURS, column4 AS SKILL_POOL
FROM VALUES
  (1, 'Instalação de fibra ótica (FTTH)', 2.5, 'ALL'),
  (2, 'Instalação de TV por satélite', 2.0, 'SAT'),
  (3, 'Instalação de ADSL e voz fixa', 1.5, 'COPPER'),
  (4, 'Reparação de avaria em fibra', 1.5, 'ALL'),
  (5, 'Reparação de avaria em cobre (ADSL/voz)', 1.5, 'COPPER'),
  (6, 'Substituição de equipamento (router ou box)', 1.0, 'ALL');

-- The work each order needs, from the lines it installs or the line that failed.
CREATE OR REPLACE TABLE W_WORK_ORDER_SPEC AS
WITH inst AS (
  SELECT w.WORK_ORDER_N,
         CASE WHEN BOOLOR_AGG(i.COMPONENT = 'TV_SAT_100') AND NOT BOOLOR_AGG(i.COMPONENT LIKE 'FIBRE%') THEN 2
              WHEN BOOLOR_AGG(i.COMPONENT LIKE 'FIBRE%') THEN 1 WHEN BOOLOR_AGG(i.COMPONENT LIKE 'DSL%') THEN 3 ELSE 1 END AS SPEC_K
  FROM W_WORK_ORDER w JOIN W_ORDER_ITEM i ON i.ORDER_N = w.ORDER_N
  WHERE w.WORK_TYPE = 'INSTALACAO' GROUP BY 1
), rep AS (
  SELECT w.WORK_ORDER_N,
         CASE WHEN t.REASON = 'Equipamento' THEN 6 WHEN MAX(IFF(l.COMPONENT LIKE 'DSL%', 1, 0)) = 1 THEN 5 ELSE 4 END AS SPEC_K
  FROM W_WORK_ORDER w
  JOIN W_TICKET t ON t.TICKET_N = w.TICKET_N
  LEFT JOIN W_LINE l ON l.CUST_N = w.CUST_N AND l.LINE_TYPE = 'BROADBAND'
       AND w.REQUESTED_ON BETWEEN l.START_DATE AND COALESCE(l.END_DATE, '9999-12-31')
  WHERE w.WORK_TYPE = 'REPARACAO' GROUP BY w.WORK_ORDER_N, t.REASON
)
SELECT w.WORK_ORDER_N, COALESCE(i.SPEC_K, r.SPEC_K, 1) AS SPEC_K, m.DISTRICT, m.DICOFRE
FROM W_WORK_ORDER w
JOIN W_CUSTOMER c ON c.CUST_N = w.CUST_N
JOIN W_MUNI m ON m.DICOFRE = c.DICOFRE
LEFT JOIN inst i ON i.WORK_ORDER_N = w.WORK_ORDER_N
LEFT JOIN rep r ON r.WORK_ORDER_N = w.WORK_ORDER_N;

-- Technicians: team size per district from its visit load (~3.3 visits a working day
-- each). Satellite and copper specialists are sized from the district's own job mix
-- (~2.5 such jobs a day each) and take those jobs; the rest take fibre and equipment
-- jobs. Some generalists also hold satellite or copper skills (est.).
CREATE OR REPLACE TABLE W_TECHNICIAN AS
WITH wd AS (SELECT COUNT_IF(DOW <= 6 AND NOT IS_HOLIDAY) AS N FROM W_DAY),
load AS (
  SELECT s.DISTRICT, COUNT(*) / MAX(wd.N) AS VISITS_PER_DAY,
         COUNT_IF(ws.SKILL_POOL = 'SAT') / MAX(wd.N) AS SAT_PER_DAY, COUNT_IF(ws.SKILL_POOL = 'COPPER') / MAX(wd.N) AS CU_PER_DAY
  FROM W_VISIT v JOIN W_WORK_ORDER_SPEC s ON s.WORK_ORDER_N = v.WORK_ORDER_N JOIN W_WORK_SPEC ws ON ws.SPEC_K = s.SPEC_K, wd
  GROUP BY 1
), sz AS (
  SELECT l.DISTRICT, GREATEST(1, CEIL(l.SAT_PER_DAY / 2.5))::INT AS N_SAT, GREATEST(1, CEIL(l.CU_PER_DAY / 2.5))::INT AS N_CU,
         GREATEST(3, CEIL(l.VISITS_PER_DAY / 3.3)::INT, GREATEST(1, CEIL(l.SAT_PER_DAY / 2.5))::INT + GREATEST(1, CEIL(l.CU_PER_DAY / 2.5))::INT + 1) AS TEAM
  FROM load l
), t AS (
  SELECT sz.*, k.INDEX + 1 AS IDX FROM sz, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, sz.TEAM))) k
)
SELECT t.DISTRICT, t.IDX, cd.CONTRACTOR_N, FALSE AS IS_REINFORCEMENT,
       CASE WHEN t.IDX <= t.N_SAT THEN 'SAT' WHEN t.IDX > t.TEAM - t.N_CU THEN 'COPPER' ELSE 'ALL' END::VARCHAR AS DISPATCH_POOL,
       t.IDX <= t.N_SAT OR SYN_U(t.IDX, t.DISTRICT || 'sat') < 0.25 AS HAS_SAT,
       t.IDX > t.TEAM - t.N_CU OR SYN_U(t.IDX, t.DISTRICT || 'cu') < 0.30 AS HAS_COPPER
FROM t JOIN W_CONTRACTOR_DISTRICT cd ON cd.DISTRICT = t.DISTRICT;

-- Dispatch: within a district, day and pool, visits go round-robin to the pool's
-- technicians in slot order, up to 7 a day each (the rotation starts at a different
-- technician each day). Visits beyond that go to the contractor's reinforcement crew.
CREATE OR REPLACE TABLE W_VISIT_DISPATCH AS
WITH pool AS (
  SELECT DISTRICT, DISPATCH_POOL, IDX, ROW_NUMBER() OVER (PARTITION BY DISTRICT, DISPATCH_POOL ORDER BY IDX) AS POOL_IDX,
         COUNT(*) OVER (PARTITION BY DISTRICT, DISPATCH_POOL) AS POOL_SIZE
  FROM W_TECHNICIAN
), v AS (
  SELECT v.VISIT_N, v.WORK_ORDER_N, v.SLOT_DATE, v.SLOT_FROM, s.DISTRICT, s.SPEC_K, ws.SKILL_POOL,
         ROW_NUMBER() OVER (PARTITION BY s.DISTRICT, ws.SKILL_POOL, v.SLOT_DATE ORDER BY v.SLOT_FROM, v.VISIT_N) - 1 AS RN,
         DATEDIFF(day, '2024-01-01', v.SLOT_DATE) AS DAY_K
  FROM W_VISIT v
  JOIN W_WORK_ORDER_SPEC s ON s.WORK_ORDER_N = v.WORK_ORDER_N
  JOIN W_WORK_SPEC ws ON ws.SPEC_K = s.SPEC_K
), ps AS (SELECT DISTRICT, DISPATCH_POOL, MAX(POOL_SIZE) AS POOL_SIZE FROM pool GROUP BY 1, 2)
SELECT v.*, ps.POOL_SIZE, v.RN >= 7 * ps.POOL_SIZE AS OVERFLOW,
       IFF(v.RN < 7 * ps.POOL_SIZE, 1 + MOD(v.RN + v.DAY_K, ps.POOL_SIZE), NULL) AS POOL_IDX
FROM v JOIN ps ON ps.DISTRICT = v.DISTRICT AND ps.DISPATCH_POOL = v.SKILL_POOL;

-- Reinforcement technicians (multi-skilled), enough for the busiest day of each district.
INSERT INTO W_TECHNICIAN
WITH o AS (
  SELECT DISTRICT, MAX(N) AS PEAK FROM (SELECT DISTRICT, SLOT_DATE, COUNT_IF(OVERFLOW) AS N FROM W_VISIT_DISPATCH GROUP BY 1, 2) GROUP BY 1
), r AS (
  SELECT o.DISTRICT, k.INDEX + 1 AS K, (SELECT MAX(IDX) FROM W_TECHNICIAN t WHERE t.DISTRICT = o.DISTRICT) AS BASE
  FROM o, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, CEIL(o.PEAK / 7)::INT))) k
  WHERE o.PEAK > 0
)
SELECT r.DISTRICT, r.BASE + r.K, cd.CONTRACTOR_N, TRUE, 'REFORCO', TRUE, TRUE
FROM r JOIN W_CONTRACTOR_DISTRICT cd ON cd.DISTRICT = r.DISTRICT;

-- Technician attributes, numbered nationally.
CREATE OR REPLACE TABLE W_TECHNICIAN AS
SELECT ROW_NUMBER() OVER (ORDER BY t.DISTRICT, t.IDX) AS TECH_N, t.*,
       IFF(SYN_U(t.IDX * 1000 + LENGTH(t.DISTRICT), t.DISTRICT) < 0.88, 'M', 'F')::VARCHAR AS GENDER,
       DATEADD(day, -FLOOR(SYN_U(t.IDX, t.DISTRICT || 'born') * 11000)::INT, '2001-01-01'::DATE) AS BIRTH_DATE,
       CASE WHEN t.IS_REINFORCEMENT OR SYN_U(t.IDX, t.DISTRICT || 'lvl') >= 0.70 THEN 'Sénior'
            WHEN SYN_U(t.IDX, t.DISTRICT || 'lvl') < 0.25 THEN 'Júnior' ELSE 'Intermédio' END::VARCHAR AS SKILL_LEVEL,
       -- Hired within the last ~10 years, and not before turning 19.
       GREATEST(DATEADD(year, 19, BIRTH_DATE),
                DATEADD(day, -FLOOR(SYN_U(t.IDX, t.DISTRICT || 'hire') * 3600)::INT, (SELECT START_DATE FROM W_PARAM))) AS HIRE_DATE
FROM W_TECHNICIAN t;

-- Names from the national frequency lists (birth decade clamped to the lists' range).
CREATE OR REPLACE TABLE W_TECHNICIAN_NAME AS
WITH d AS (SELECT MIN(BIRTH_DECADE) AS LO, MAX(BIRTH_DECADE) AS HI FROM REF_FIRST_NAME),
t AS (SELECT w.*, LEAST(d.HI, GREATEST(d.LO, FLOOR(YEAR(w.BIRTH_DATE) / 10) * 10)) AS DEC_KEY, 800000000 + w.TECH_N AS NAME_KEY FROM W_TECHNICIAN w, d)
SELECT t.TECH_N, g1.ITEM AS GIVEN1, s1.ITEM AS FAMILY_MOTHER, s2.ITEM AS FAMILY_FATHER
FROM t
JOIN W_PICK g1 ON g1.LIST = 'FN_' || t.GENDER || '_' || t.DEC_KEY AND g1.B = SYN_B(t.NAME_KEY, 'given1')
JOIN W_PICK s1 ON s1.LIST = 'SURNAME' AND s1.B = SYN_B(t.NAME_KEY, 'mother')
JOIN W_PICK s2 ON s2.LIST = 'SURNAME' AND s2.B = SYN_B(t.NAME_KEY, 'father');

-- Final assignment: regular dispatch, overflow round-robin over the reinforcement crew.
CREATE OR REPLACE TABLE W_VISIT_TECH AS
WITH pool AS (
  SELECT TECH_N, DISTRICT, DISPATCH_POOL, ROW_NUMBER() OVER (PARTITION BY DISTRICT, DISPATCH_POOL ORDER BY IDX) AS POOL_IDX,
         COUNT(*) OVER (PARTITION BY DISTRICT, DISPATCH_POOL) AS POOL_SIZE
  FROM W_TECHNICIAN
), ov AS (
  SELECT d.*, ROW_NUMBER() OVER (PARTITION BY d.DISTRICT, d.SLOT_DATE ORDER BY d.SLOT_FROM, d.VISIT_N) - 1 AS ORN
  FROM W_VISIT_DISPATCH d WHERE d.OVERFLOW
)
SELECT d.VISIT_N, d.WORK_ORDER_N, d.SPEC_K, d.DISTRICT, p.TECH_N
FROM W_VISIT_DISPATCH d JOIN pool p ON p.DISTRICT = d.DISTRICT AND p.DISPATCH_POOL = d.SKILL_POOL AND p.POOL_IDX = d.POOL_IDX
WHERE NOT d.OVERFLOW
UNION ALL
SELECT ov.VISIT_N, ov.WORK_ORDER_N, ov.SPEC_K, ov.DISTRICT, p.TECH_N
FROM ov JOIN pool p ON p.DISTRICT = ov.DISTRICT AND p.DISPATCH_POOL = 'REFORCO' AND p.POOL_IDX = 1 + MOD(ov.ORN, p.POOL_SIZE);

-- What SnowTelco owes the contractors each month at their prices (W_CONTRACTOR): the installs and
-- repairs completed, and the visits that failed for a reason not their own (deslocação); a visit
-- that failed for want of material is not paid. One line per contractor, month and kind of visit.
CREATE OR REPLACE TABLE W_CONTRACTOR_INVOICE AS
WITH v AS (
  SELECT t.CONTRACTOR_N, DATE_TRUNC(month, v.SLOT_DATE) AS MONTH_START,
         CASE WHEN v.FAILED THEN 'DESLOCACAO' WHEN v.WORK_TYPE = 'INSTALACAO' THEN 'INSTALACAO' ELSE 'REPARACAO' END::VARCHAR AS SERVICE
  FROM W_VISIT v
  JOIN W_VISIT_TECH vt ON vt.VISIT_N = v.VISIT_N
  JOIN W_TECHNICIAN t ON t.TECH_N = vt.TECH_N
  WHERE v.SLOT_DATE <= (SELECT END_DATE FROM W_PARAM) AND COALESCE(v.FAIL_REASON, '') <> 'Técnico sem material ou equipamento'
)
SELECT ROW_NUMBER() OVER (ORDER BY v.MONTH_START, v.CONTRACTOR_N, v.SERVICE) AS INVOICE_LINE_N, v.CONTRACTOR_N, v.MONTH_START, v.SERVICE,
       COUNT(*) AS VISITS,
       ANY_VALUE(CASE v.SERVICE WHEN 'INSTALACAO' THEN k.INSTALL_EUR WHEN 'REPARACAO' THEN k.REPAIR_EUR ELSE k.CALLOUT_EUR END) AS EUR_VISIT,
       ROUND(COUNT(*) * ANY_VALUE(CASE v.SERVICE WHEN 'INSTALACAO' THEN k.INSTALL_EUR WHEN 'REPARACAO' THEN k.REPAIR_EUR ELSE k.CALLOUT_EUR END), 2) AS AMOUNT_NET
FROM v JOIN W_CONTRACTOR k ON k.CONTRACTOR_N = v.CONTRACTOR_N
GROUP BY v.CONTRACTOR_N, v.MONTH_START, v.SERVICE;

-- Every visit is dispatched, nobody does more than 7 a day, and each contractor fails first
-- visits for want of material at about its own rate (W_CONTRACTOR, within 0.6 points).
SELECT IFF((SELECT COUNT(*) FROM W_VISIT) <> COUNT(*) OR MAX(PER_DAY) > 7
             OR (SELECT COUNT(*) FROM (
                   SELECT k.CONTRACTOR_N, k.OWN_FAIL_PCT,
                          100 * AVG(IFF(v.FAIL_REASON = 'Técnico sem material ou equipamento', 1, 0)) / NULLIF(AVG(IFF(DATEDIFF(day, w.REQUESTED_ON, w.TARGET_DATE) >= 3, 1, 0)), 0) AS OWN_PCT
                   FROM W_VISIT v JOIN W_WORK_ORDER w ON w.WORK_ORDER_N = v.WORK_ORDER_N JOIN W_CONTRACTOR k ON k.CONTRACTOR_N = w.CONTRACTOR_N
                   WHERE v.VISIT_K = 1 GROUP BY 1, 2)
                 WHERE ABS(OWN_PCT - OWN_FAIL_PCT * (1 - 0.12)) > 0.6) > 0,
           'CHECK FAILED (field force): visits ' || (SELECT COUNT(*) FROM W_VISIT) || ' vs dispatched ' || COUNT(*) || ', max per technician-day ' || MAX(PER_DAY)
             || ', or a contractor''s own failures off its rate',
           'field force OK: ' || (SELECT COUNT(*) FROM W_TECHNICIAN) || ' technicians (' || (SELECT COUNT_IF(IS_REINFORCEMENT) FROM W_TECHNICIAN)
             || ' reinforcement) in ' || (SELECT COUNT(*) FROM W_CONTRACTOR) || ' contractors; ' || COUNT(*)
             || ' visits dispatched; per technician-day median ' || MEDIAN(PER_DAY) || ', max ' || MAX(PER_DAY)
             || '; contractor invoices EUR ' || (SELECT ROUND(SUM(AMOUNT_NET) / 1e6, 2) FROM W_CONTRACTOR_INVOICE) || 'M')
FROM (SELECT vt.TECH_N, v.SLOT_DATE, COUNT(*) OVER (PARTITION BY vt.TECH_N, v.SLOT_DATE) AS PER_DAY
      FROM W_VISIT_TECH vt JOIN W_VISIT v ON v.VISIT_N = vt.VISIT_N);
