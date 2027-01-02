-- =============================================================================
-- SnowTelco world model, part 5c: physical topology. Radio-site cabinets, OLT
-- racks and chassis in central offices, slots, line cards and ports, every fibre
-- router (ONT) on its splitter tree's PON port, site backhaul links and management
-- IP addresses.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Central office of each municipality: the site the OLTs are co-located with.
CREATE OR REPLACE TABLE W_CO AS
SELECT DICOFRE, MIN(SITE_N) AS CO_SITE_N FROM W_SITE GROUP BY DICOFRE;

-- OLT chassis: Huawei MA5800-X17 has 17 service slots, Nokia ISAM FX-16 has 16; both
-- have two control/uplink slots. Installed 2018-2021 (the MA5800 shipped from 2017),
-- ahead of the first fibre homes in 2022. XGS-PON cards arrive in 2025-26 as 1 Gb grows,
-- urban central offices first (est.).
CREATE OR REPLACE TABLE W_OLT_CHASSIS AS
SELECT o.OLT_N, o.DICOFRE, o.OLT_CODE, o.MODEL, co.CO_SITE_N,
       IFF(o.MODEL LIKE 'Huawei%', 17, 16) AS SERVICE_SLOTS,
       DATEADD(day, FLOOR(SYN_U(o.OLT_N, 'oltin') * 1400)::INT, '2018-03-01'::DATE) AS INSTALL_DATE,
       LEAST('2026-10-31'::DATE, GREATEST('2025-02-01'::DATE,
             DATEADD(day, ROUND(540 * (1 - m.URBANITY) + 60 * SYN_N(o.OLT_N, 'xgs'))::INT, '2025-03-01'::DATE))) AS XGS_FROM
FROM W_OLT o
JOIN W_CO co ON co.DICOFRE = o.DICOFRE
JOIN W_MUNI m ON m.DICOFRE = o.DICOFRE;

-- Fibre routers, the splitter tree they hang from (02_world_52) and the PON technology they
-- use: 1 Gb lines installed after the OLT got XGS-PON go on XGS-PON, everything else on GPON.
CREATE OR REPLACE TABLE W_ONT AS
SELECT d.DEVICE_N, d.LINE_N, l.LINE_SEQ, l.CUST_N, ls.OLT_N, bp.TREE_N, l.COMPONENT, l.START_DATE,
       COALESCE(d.REMOVED_DATE, l.END_DATE) AS END_DATE,
       IFF(l.COMPONENT = 'FIBRE_1000' AND l.START_DATE >= ch.XGS_FROM AND ch.XGS_FROM <= (SELECT END_DATE FROM W_PARAM),
           'XGS-PON', 'GPON')::VARCHAR AS TECH
FROM W_DEVICE d
JOIN W_LINE l ON l.LINE_N = d.LINE_N
JOIN W_LINE_SITE ls ON ls.LINE_N = d.LINE_N
JOIN W_OLT_CHASSIS ch ON ch.OLT_N = ls.OLT_N
JOIN W_PREMISE_BOX pb ON pb.CUST_N = l.CUST_N
JOIN W_BOX_PLANT bp ON bp.BOX_N = pb.BOX_N
WHERE d.DEVICE_TYPE = 'ONT_ROUTER';

-- PON ports: a splitter tree gets a GPON port when its first router is installed (ports fill
-- the OLT's 16-port GPON cards in that order). A tree with XGS-PON routers also gets a port on
-- a 16-port XGS-PON card from its first XGS-PON router, combined with its GPON port on the
-- same fibre by a coexistence filter (WDM) in the central office (ITU-T G.9807.1); XGS-PON
-- cards take the slots after the GPON cards.
CREATE OR REPLACE TABLE W_PON_PORT AS
WITH t AS (
  SELECT OLT_N, TREE_N, TECH, MIN(START_DATE) AS FIRST_USE FROM W_ONT GROUP BY 1, 2, 3
), g AS (
  SELECT OLT_N, TREE_N, MIN(FIRST_USE) AS FIRST_USE,
         ROW_NUMBER() OVER (PARTITION BY OLT_N ORDER BY MIN(FIRST_USE), TREE_N) - 1 AS IDX
  FROM t GROUP BY 1, 2
), x AS (
  SELECT OLT_N, TREE_N, FIRST_USE, ROW_NUMBER() OVER (PARTITION BY OLT_N ORDER BY FIRST_USE, TREE_N) - 1 AS IDX
  FROM t WHERE TECH = 'XGS-PON'
), gc AS (
  SELECT OLT_N, CEIL(COUNT(*) / 16) AS GPON_CARDS FROM g GROUP BY 1
)
SELECT g.OLT_N, g.TREE_N, 'GPON'::VARCHAR AS TECH, g.FIRST_USE, 1 + FLOOR(g.IDX / 16) AS SLOT_NO, 1 + MOD(g.IDX, 16) AS PORT_NO
FROM g
UNION ALL
SELECT x.OLT_N, x.TREE_N, 'XGS-PON', x.FIRST_USE, gc.GPON_CARDS + 1 + FLOOR(x.IDX / 16), 1 + MOD(x.IDX, 16)
FROM x JOIN gc ON gc.OLT_N = x.OLT_N;

-- Every router on its tree's port of its technology.
CREATE OR REPLACE TABLE W_ONT_PORT AS
SELECT o.DEVICE_N, o.LINE_N, o.LINE_SEQ, o.CUST_N, o.OLT_N, o.TREE_N, o.TECH, o.START_DATE, o.END_DATE, p.SLOT_NO, p.PORT_NO
FROM W_ONT o JOIN W_PON_PORT p ON p.OLT_N = o.OLT_N AND p.TREE_N = o.TREE_N AND p.TECH = o.TECH;

-- Line cards: one per used service slot, installed shortly before their first router (an
-- XGS-PON card not before the OLT's XGS-PON start); two control/uplink cards per chassis.
CREATE OR REPLACE TABLE W_CARD AS
SELECT ch.OLT_N, p.SLOT_NO, p.TECH AS CARD_TYPE, 16 AS PORTS,
       GREATEST(IFF(p.TECH = 'XGS-PON', ch.XGS_FROM, ch.INSTALL_DATE),
                DATEADD(day, -7 - FLOOR(SYN_U2(ch.OLT_N, p.SLOT_NO, 'cardin') * 21)::INT, MIN(p.FIRST_USE))) AS INSTALL_DATE
FROM W_PON_PORT p JOIN W_OLT_CHASSIS ch ON ch.OLT_N = p.OLT_N
GROUP BY ch.OLT_N, p.SLOT_NO, p.TECH, ch.INSTALL_DATE, ch.XGS_FROM
UNION ALL
SELECT ch.OLT_N, ch.SERVICE_SLOTS + k.K, 'CONTROL', 4, ch.INSTALL_DATE
FROM W_OLT_CHASSIS ch CROSS JOIN (SELECT 1 AS K UNION ALL SELECT 2) k;

-- Every slot of every chassis, used or empty.
CREATE OR REPLACE TABLE W_SLOT AS
WITH s AS (
  SELECT ch.OLT_N, ch.SERVICE_SLOTS, ch.INSTALL_DATE, k.INDEX + 1 AS SLOT_NO
  FROM W_OLT_CHASSIS ch, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, ch.SERVICE_SLOTS + 2))) k
)
SELECT s.OLT_N, s.SLOT_NO, IFF(s.SLOT_NO > s.SERVICE_SLOTS, 'Controlo e uplink', 'Serviço')::VARCHAR AS PURPOSE,
       c.CARD_TYPE, s.INSTALL_DATE
FROM s LEFT JOIN W_CARD c ON c.OLT_N = s.OLT_N AND c.SLOT_NO = s.SLOT_NO;

-- Ports: PON ports on line cards, four 10GE uplinks on each control card.
CREATE OR REPLACE TABLE W_HW_PORT AS
SELECT c.OLT_N, c.SLOT_NO, p.INDEX + 1 AS PORT_NO,
       CASE c.CARD_TYPE WHEN 'CONTROL' THEN '10GE uplink' ELSE c.CARD_TYPE END::VARCHAR AS PORT_TYPE, c.INSTALL_DATE
FROM W_CARD c, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, c.PORTS))) p;

-- Racks: an outdoor cabinet on every radio site, a 42U rack per OLT in the central office.
CREATE OR REPLACE TABLE W_RACK AS
SELECT s.SITE_N AS RACK_N, 'SITE'::VARCHAR AS KIND, s.SITE_N, NULL::NUMBER AS OLT_N, s.DICOFRE,
       s.SITE_CODE || '-ARM01' AS RACK_NAME, 1 AS TYPE_OF_RACK, IFF(s.SITE_KIND = 'Rooftop', 32, 24) AS HEIGHT_U, s.IN_SERVICE_DATE AS INSTALL_DATE
FROM W_SITE s
UNION ALL
SELECT 100000 + ch.OLT_N, 'CO', ch.CO_SITE_N, ch.OLT_N, ch.DICOFRE, ch.OLT_CODE || '-BAST01', 2, 42, ch.INSTALL_DATE
FROM W_OLT_CHASSIS ch;

-- Backhaul: every radio site outside the central office links to it. Rural sites
-- often use microwave (hops up to 40 km), the rest fibre with a 1.35 route factor (est.).
CREATE OR REPLACE TABLE W_BACKHAUL AS
WITH s AS (
  SELECT s.SITE_N, s.SITE_CODE, s.DICOFRE, s.IN_SERVICE_DATE, s.LATITUDE, s.LONGITUDE, m.URBANITY, co.CO_SITE_N,
         HAVERSINE(s.LATITUDE, s.LONGITUDE, cs.LATITUDE, cs.LONGITUDE) AS KM, fo.CO_OLT_N
  FROM W_SITE s
  JOIN W_CO co ON co.DICOFRE = s.DICOFRE
  JOIN W_SITE cs ON cs.SITE_N = co.CO_SITE_N
  JOIN W_MUNI m ON m.DICOFRE = s.DICOFRE
  LEFT JOIN (SELECT DICOFRE, MIN(OLT_N) AS CO_OLT_N FROM W_OLT GROUP BY DICOFRE) fo ON fo.DICOFRE = s.DICOFRE
  WHERE s.SITE_N <> co.CO_SITE_N
)
SELECT s.SITE_N AS LINK_N, s.SITE_N, s.SITE_CODE, s.CO_SITE_N, 100000 + s.CO_OLT_N AS CO_RACK_N, s.IN_SERVICE_DATE,
       IFF(SYN_U(s.SITE_N, 'mw') < 0.05 + 0.40 * (1 - s.URBANITY) AND s.KM <= 40, 'MW', 'FIBRA')::VARCHAR AS MEDIA,
       ROUND(GREATEST(0.3, s.KM * IFF(MEDIA = 'MW', 1.0, 1.35)), 1) AS LENGTH_KM
FROM s WHERE s.CO_OLT_N IS NOT NULL;

-- Management addresses (private 10/8 range): one per site cabinet and per OLT.
CREATE OR REPLACE TABLE W_MGMT_IP AS
SELECT 'SITE'::VARCHAR AS KIND, SITE_N AS N, '10.32.' || FLOOR(SITE_N / 250) || '.0' AS NETWORK,
       '10.32.' || FLOOR(SITE_N / 250) || '.' || (MOD(SITE_N, 250) + 2) AS HOST
FROM W_SITE
UNION ALL
SELECT 'OLT', OLT_N, '10.200.' || FLOOR(OLT_N / 250) || '.0', '10.200.' || FLOOR(OLT_N / 250) || '.' || (MOD(OLT_N, 250) + 2)
FROM W_OLT;

SELECT IFF(MAX(x.EVER) > 64 OR (SELECT COUNT(*) FROM W_ONT_PORT) <> (SELECT COUNT(*) FROM W_ONT)
             OR (SELECT COUNT(*) FROM W_ONT) <> (SELECT COUNT(*) FROM W_DEVICE WHERE DEVICE_TYPE = 'ONT_ROUTER')
             OR (SELECT COUNT(*) FROM (SELECT DEVICE_N FROM W_ONT_PORT GROUP BY 1 HAVING COUNT(*) > 1)) > 0
             OR (SELECT COUNT(*) - COUNT(DISTINCT OLT_N, SLOT_NO, PORT_NO) FROM W_PON_PORT) > 0
             OR (SELECT COUNT(*) - COUNT(DISTINCT TREE_N, TECH) FROM W_PON_PORT) > 0
             OR (SELECT COUNT(*) FROM W_CARD c JOIN W_OLT_CHASSIS ch ON ch.OLT_N = c.OLT_N
                 WHERE c.CARD_TYPE <> 'CONTROL' AND c.SLOT_NO > ch.SERVICE_SLOTS) > 0
             OR (SELECT COUNT(*) FROM W_CARD c JOIN W_OLT_CHASSIS ch ON ch.OLT_N = c.OLT_N
                 WHERE c.CARD_TYPE = 'XGS-PON' AND c.INSTALL_DATE < ch.XGS_FROM) > 0,
           'CHECK FAILED (topology): routers per port ' || MAX(x.EVER) || ', routers ' || (SELECT COUNT(*) FROM W_ONT)
             || ' vs placed ' || (SELECT COUNT(*) FROM W_ONT_PORT) || ', or a PON port shared by two trees, a card past the service slots or XGS-PON before its date',
           'topology OK: ' || (SELECT COUNT(*) FROM W_RACK) || ' racks, ' || (SELECT COUNT(*) FROM W_CARD) || ' cards ('
             || (SELECT COUNT_IF(CARD_TYPE = 'XGS-PON') FROM W_CARD) || ' XGS-PON), '
             || (SELECT COUNT(*) FROM W_HW_PORT) || ' ports, ' || COUNT(*) || ' PON ports in use (max ' || MAX(x.EVER)
             || ' routers per port), ' || (SELECT COUNT(*) FROM W_BACKHAUL) || ' backhaul links ('
             || (SELECT COUNT_IF(MEDIA = 'MW') FROM W_BACKHAUL) || ' microwave)')
FROM (SELECT OLT_N, SLOT_NO, PORT_NO, COUNT(*) AS EVER FROM W_ONT_PORT GROUP BY 1, 2, 3) x;
