-- =============================================================================
-- SnowTelco world model, part 5b: the passive fibre plant (ODN), the OLTs it hangs from and the
-- fixed accesses storms and fires cut on it.
--
-- Every fibre home hangs from a termination box (caixa de terminação ótica, CTO) with a
-- 1:8 splitter: one per building with flats, and on streets of houses one per stretch of
-- eight door numbers on one side (est.). Up to eight boxes share a primary 1:8 splitter in
-- a street cabinet (1:64 overall; GPON allows up to 1:64) fed from one OLT PON port: that
-- is a splitter tree. A cabinet holds up to eight trees and hangs from one OLT; a feeder
-- cable runs to it from the central office, a distribution cable from it to each box.
-- Boxes, trees and cabinets exist where SnowTelco has had fibre customers (homes passed but
-- never connected are not modelled).
--
-- Cables are aerial (poles), on building façades or underground (ducts) by how urban the
-- area is (est.). Aerial cable rides on MEO's poles (ORAP), E-REDES poles or SnowTelco's own;
-- underground cable in MEO's ducts (ORAC) or SnowTelco's own (est.).
--
-- Storms and fires cut cables, and a cut takes down every home behind it: a feeder cut a
-- whole cabinet, a distribution cut one box. Per event and municipality the number of fibre
-- accesses cut is the one the earlier per-access draw gave (the share of the area's mains
-- loss, 02_world_05), so event sizes and restoration curves keep their calibration; aerial
-- cable is hit first. ADSL runs on MEO's copper, which SnowTelco rents, so its cuts stay
-- drawn access by access.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Fibre premises: the home of every customer who has had fibre (an organisation's at its
-- contact person's address, as the SID postal contact), with its first connection, at the
-- address point (02_world_20: the postal area placed in the municipality, the street around it
-- and the door along the street, all inside the municipality), so neighbours share boxes and
-- cabinets (est.). The street name is written out (STREET_FULL).
CREATE OR REPLACE TABLE W_PREMISE AS
WITH f AS (
  SELECT CUST_N, MIN(START_DATE) AS FIRST_FIBRE FROM W_LINE WHERE COMPONENT LIKE 'FIBRE%' GROUP BY 1
), g AS (
  SELECT c.CUST_N, ad.DICOFRE, ad.CP4, ad.CP3, ad.DOOR_NUMBER::NUMBER AS DOOR, ad.FLOOR_SIDE IS NOT NULL AS IS_FLAT,
         m.URBANITY, f.FIRST_FIBRE, ad.STREET_FULL AS STREET_NAME, ad.LATITUDE, ad.LONGITUDE
  FROM f
  JOIN W_CUSTOMER c ON c.CUST_N = f.CUST_N
  JOIN W_ADDRESS ad ON ad.PERSON_N = IFF(c.IS_ORGANIZATION, 5000000 + c.CUST_N, c.CUST_N)
  JOIN W_MUNI m ON m.DICOFRE = ad.DICOFRE
)
SELECT g.CUST_N, g.DICOFRE, g.CP4, g.CP3, g.STREET_NAME, g.DOOR, g.IS_FLAT, g.URBANITY, g.FIRST_FIBRE,
       IFF(g.IS_FLAT, g.STREET_NAME || '|' || g.DOOR, g.STREET_NAME || '|' || MOD(g.DOOR, 2) || '|' || FLOOR((g.DOOR - 1) / 16))::VARCHAR AS SPOT_KEY,
       g.LATITUDE, g.LONGITUDE
FROM g;

-- Termination boxes: up to eight premises each (a large building gets one per eight homes,
-- in the order they connected). BOX_N follows the streets within each postal code.
CREATE OR REPLACE TABLE W_PREMISE_BOX AS
WITH r AS (
  SELECT p.CUST_N, p.DICOFRE, p.CP4, p.SPOT_KEY,
         FLOOR((ROW_NUMBER() OVER (PARTITION BY p.DICOFRE, p.CP4, p.SPOT_KEY ORDER BY p.FIRST_FIBRE, p.CUST_N) - 1) / 8) AS SUB_K
  FROM W_PREMISE p
)
SELECT r.CUST_N, DENSE_RANK() OVER (ORDER BY r.DICOFRE, r.CP4, b.CP3_MIN, r.SPOT_KEY, r.SUB_K) AS BOX_N
FROM r
JOIN (SELECT DICOFRE, CP4, SPOT_KEY, MIN(CP3) AS CP3_MIN FROM W_PREMISE GROUP BY 1, 2, 3) b
  ON b.DICOFRE = r.DICOFRE AND b.CP4 = r.CP4 AND b.SPOT_KEY = r.SPOT_KEY;

-- A box stands at the centre of its homes; where that centre falls off the municipality's land
-- (homes on both sides of an inlet or a river), at the home nearest to it.
CREATE OR REPLACE TABLE W_BOX AS
WITH b AS (
  SELECT pb.BOX_N, ANY_VALUE(p.DICOFRE) AS DICOFRE, ANY_VALUE(p.CP4) AS CP4, MIN(p.CP3) AS CP3, ANY_VALUE(p.STREET_NAME) AS STREET_NAME,
         BOOLOR_AGG(p.IS_FLAT) AS IS_BUILDING, COUNT(*) AS PREMISES, AVG((p.LATITUDE)::NUMBER(38,12))::FLOAT AS LATITUDE, AVG((p.LONGITUDE)::NUMBER(38,12))::FLOAT AS LONGITUDE,
         ANY_VALUE(p.URBANITY) AS URBANITY, MIN(p.FIRST_FIBRE) AS FIRST_FIBRE
  FROM W_PREMISE_BOX pb JOIN W_PREMISE p ON p.CUST_N = pb.CUST_N
  GROUP BY pb.BOX_N
), outside AS (
  SELECT b.BOX_N, b.LATITUDE, b.LONGITUDE FROM b JOIN W_MUNI_AREA g ON g.DICOFRE = b.DICOFRE
  WHERE NOT ST_CONTAINS(g.AREA, ST_MAKEGEOMPOINT(b.LONGITUDE, b.LATITUDE))
), nearest AS (
  SELECT o.BOX_N, p.LATITUDE, p.LONGITUDE
  FROM outside o JOIN W_PREMISE_BOX pb ON pb.BOX_N = o.BOX_N JOIN W_PREMISE p ON p.CUST_N = pb.CUST_N
  QUALIFY ROW_NUMBER() OVER (PARTITION BY o.BOX_N ORDER BY HAVERSINE(o.LATITUDE, o.LONGITUDE, p.LATITUDE, p.LONGITUDE), p.CUST_N) = 1
)
SELECT b.BOX_N, b.DICOFRE, b.CP4, b.CP3, b.STREET_NAME, b.IS_BUILDING, b.PREMISES,
       COALESCE(n.LATITUDE, b.LATITUDE) AS LATITUDE, COALESCE(n.LONGITUDE, b.LONGITUDE) AS LONGITUDE, b.URBANITY, b.FIRST_FIBRE
FROM b LEFT JOIN nearest n ON n.BOX_N = b.BOX_N;

-- Splitter trees: runs of up to eight consecutive boxes of a postal code, at most 40
-- premises (planning rule, well under the 1:64 split). A box opens a new tree once the
-- premises before it in its run reach a multiple of 33; with boxes of at most 8, no tree
-- passes 40. Each tree is one OLT PON port (02_world_55).
CREATE OR REPLACE TABLE W_BOX_TREE AS
WITH o AS (
  SELECT b.BOX_N, b.DICOFRE, b.CP4, b.PREMISES,
         FLOOR((ROW_NUMBER() OVER (PARTITION BY b.DICOFRE, b.CP4 ORDER BY b.BOX_N) - 1) / 8) AS RUN_K
  FROM W_BOX b
), c AS (
  SELECT o.*, SUM(o.PREMISES) OVER (PARTITION BY o.DICOFRE, o.CP4, o.RUN_K ORDER BY o.BOX_N ROWS UNBOUNDED PRECEDING) - o.PREMISES AS BEFORE_P
  FROM o
)
SELECT BOX_N, DICOFRE, CP4, RUN_K * 10 + FLOOR(BEFORE_P / 33) AS TREE_K FROM c;

CREATE OR REPLACE TABLE W_TREE AS
WITH t AS (
  SELECT bt.DICOFRE, bt.CP4, bt.TREE_K, MIN(bt.BOX_N) AS FIRST_BOX, COUNT(*) AS BOXES, SUM(b.PREMISES) AS PREMISES,
         MIN(b.FIRST_FIBRE) AS FIRST_FIBRE, AVG((b.LATITUDE)::NUMBER(38,12))::FLOAT AS LATITUDE, AVG((b.LONGITUDE)::NUMBER(38,12))::FLOAT AS LONGITUDE, ANY_VALUE(b.URBANITY) AS URBANITY
  FROM W_BOX_TREE bt JOIN W_BOX b ON b.BOX_N = bt.BOX_N
  GROUP BY 1, 2, 3
), k AS (
  SELECT t.*, ROW_NUMBER() OVER (PARTITION BY t.DICOFRE, t.CP4 ORDER BY t.FIRST_BOX) - 1 AS CP4_IDX FROM t
)
SELECT ROW_NUMBER() OVER (ORDER BY k.DICOFRE, k.FIRST_BOX) AS TREE_N, k.DICOFRE, k.CP4, k.TREE_K, k.FIRST_BOX, k.BOXES, k.PREMISES,
       k.FIRST_FIBRE, k.LATITUDE, k.LONGITUDE, k.URBANITY,
       FLOOR(k.CP4_IDX / 8) AS CABINET_K, MOD(k.CP4_IDX, 8) + 1 AS SPLITTER_NO
FROM k;

-- Fibre OLTs in central offices, sized from the plant: at least one per municipality, and
-- enough that each serves about 112 splitter trees at most (seven or eight 16-port GPON
-- cards, leaving the other slots for XGS-PON cards on the same trees, 02_world_55).
CREATE OR REPLACE TABLE W_OLT AS
WITH t AS (SELECT DICOFRE, COUNT(*) AS TREES FROM W_TREE GROUP BY 1)
SELECT ROW_NUMBER() OVER (ORDER BY m.DICOFRE, k.INDEX) AS OLT_N, m.DICOFRE, k.INDEX AS OLT_K,
       -- OLT code: four letters of the municipality and a number, numbered across all
       -- municipalities that share the letters (Vila Real, Vila Verde ...), so codes never repeat.
       'OLT-' || UPPER(LEFT(SYN_ASCII(REPLACE(m.MUNICIPALITY, ' ', '')), 4)) || '-'
         || LPAD(ROW_NUMBER() OVER (PARTITION BY UPPER(LEFT(SYN_ASCII(REPLACE(m.MUNICIPALITY, ' ', '')), 4)) ORDER BY m.DICOFRE, k.INDEX)::VARCHAR,
                 GREATEST(2, LENGTH(COUNT(*) OVER (PARTITION BY UPPER(LEFT(SYN_ASCII(REPLACE(m.MUNICIPALITY, ' ', '')), 4)))::VARCHAR)), '0') AS OLT_CODE,
       IFF(MOD(HASH(m.DICOFRE, k.INDEX), 2) = 0, 'Huawei MA5800-X17', 'Nokia ISAM FX-16') AS MODEL
FROM W_MUNI m
LEFT JOIN t ON t.DICOFRE = m.DICOFRE,
TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, GREATEST(1, CEIL(COALESCE(t.TREES, 0) / 112))))) k;

-- Street cabinets: up to eight trees of one postal code, on one OLT. Cabinets go to the
-- municipality's OLTs in street order, an equal share of trees each, so each OLT serves a
-- contiguous area. A cabinet stands at the centre of its trees, or at its box nearest to that
-- centre where it falls off the municipality's land. The feeder from the central office (the
-- municipality's first site, as W_CO in 02_world_55) follows the streets (1.35 x the straight
-- line, est.).
CREATE OR REPLACE TABLE W_CABINET AS
WITH c0 AS (
  SELECT t.DICOFRE, t.CP4, t.CABINET_K, MIN(t.TREE_N) AS FIRST_TREE, COUNT(*) AS TREES, SUM(t.PREMISES) AS PREMISES,
         MIN(t.FIRST_FIBRE) AS FIRST_FIBRE, AVG((t.LATITUDE)::NUMBER(38,12))::FLOAT AS LATITUDE, AVG((t.LONGITUDE)::NUMBER(38,12))::FLOAT AS LONGITUDE, ANY_VALUE(t.URBANITY) AS URBANITY
  FROM W_TREE t GROUP BY 1, 2, 3
), outside AS (
  SELECT c0.DICOFRE, c0.CP4, c0.CABINET_K, c0.LATITUDE, c0.LONGITUDE FROM c0 JOIN W_MUNI_AREA g ON g.DICOFRE = c0.DICOFRE
  WHERE NOT ST_CONTAINS(g.AREA, ST_MAKEGEOMPOINT(c0.LONGITUDE, c0.LATITUDE))
), nearest AS (
  SELECT o.DICOFRE, o.CP4, o.CABINET_K, b.LATITUDE, b.LONGITUDE
  FROM outside o
  JOIN W_TREE t ON t.DICOFRE = o.DICOFRE AND t.CP4 = o.CP4 AND t.CABINET_K = o.CABINET_K
  JOIN W_BOX_TREE bt ON bt.DICOFRE = t.DICOFRE AND bt.CP4 = t.CP4 AND bt.TREE_K = t.TREE_K
  JOIN W_BOX b ON b.BOX_N = bt.BOX_N
  QUALIFY ROW_NUMBER() OVER (PARTITION BY o.DICOFRE, o.CP4, o.CABINET_K
                             ORDER BY HAVERSINE(o.LATITUDE, o.LONGITUDE, b.LATITUDE, b.LONGITUDE), b.BOX_N) = 1
), c AS (
  SELECT c0.DICOFRE, c0.CP4, c0.CABINET_K, c0.FIRST_TREE, c0.TREES, c0.PREMISES, c0.FIRST_FIBRE,
         COALESCE(nb.LATITUDE, c0.LATITUDE) AS LATITUDE, COALESCE(nb.LONGITUDE, c0.LONGITUDE) AS LONGITUDE, c0.URBANITY
  FROM c0 LEFT JOIN nearest nb ON nb.DICOFRE = c0.DICOFRE AND nb.CP4 = c0.CP4 AND nb.CABINET_K = c0.CABINET_K
), n AS (
  SELECT c.*, ROW_NUMBER() OVER (ORDER BY c.DICOFRE, c.FIRST_TREE) AS CABINET_N,
         ROW_NUMBER() OVER (PARTITION BY c.DICOFRE ORDER BY c.FIRST_TREE) AS MUNI_IDX,
         SUM(c.TREES) OVER (PARTITION BY c.DICOFRE ORDER BY c.FIRST_TREE ROWS UNBOUNDED PRECEDING) - c.TREES AS TREES_BEFORE,
         SUM(c.TREES) OVER (PARTITION BY c.DICOFRE) AS MUNI_TREES
  FROM c
), olts AS (
  SELECT DICOFRE, OLT_N, OLT_K, COUNT(*) OVER (PARTITION BY DICOFRE) AS N FROM W_OLT
)
SELECT n.CABINET_N, n.DICOFRE, n.CP4, n.CABINET_K, n.FIRST_TREE, n.TREES, n.PREMISES, n.FIRST_FIBRE, n.LATITUDE, n.LONGITUDE, n.URBANITY,
       o.OLT_N, ('ARM-' || n.DICOFRE || '-' || LPAD(n.MUNI_IDX::VARCHAR, 4, '0'))::VARCHAR AS CABINET_CODE,
       -- The area was cabled ahead of its first customer (est.: 1-12 months).
       GREATEST('2019-01-01'::DATE, DATEADD(day, -30 - FLOOR(330 * SYN_U(n.CABINET_N, 'cabd'))::INT, n.FIRST_FIBRE)) AS BUILT_DATE,
       ROUND(1350 * GREATEST(0.2, HAVERSINE(n.LATITUDE, n.LONGITUDE, s.LATITUDE, s.LONGITUDE)))::NUMBER(9,0) AS FEEDER_M
FROM n
JOIN olts o ON o.DICOFRE = n.DICOFRE AND o.OLT_K = LEAST(o.N - 1, FLOOR(n.TREES_BEFORE * o.N / n.MUNI_TREES))
JOIN (SELECT DICOFRE, MIN(SITE_N) AS CO_SITE_N FROM W_SITE GROUP BY 1) co ON co.DICOFRE = n.DICOFRE
JOIN W_SITE s ON s.SITE_N = co.CO_SITE_N;

-- Cables: one feeder per cabinet and one distribution cable per box, aerial, on façades or
-- underground by urbanity (est.), with who owns the poles or ducts they use.
CREATE OR REPLACE TABLE W_CABLE AS
WITH f AS (
  SELECT 'FEEDER'::VARCHAR AS KIND, cb.CABINET_N, NULL::NUMBER(38,0) AS BOX_N, cb.DICOFRE, cb.OLT_N, cb.URBANITY,
         cb.FEEDER_M::NUMBER(9,0) AS LENGTH_M,
         -- 48 fibres up to four trees, 96 beyond (one lit fibre per tree, the rest spare).
         IFF(cb.TREES <= 4, 48, 96)::NUMBER(4,0) AS FIBRES, cb.BUILT_DATE, cb.CABINET_CODE::VARCHAR AS UNIT_CODE,
         SYN_U(cb.CABINET_N, 'fmed') AS U_MEDIA, SYN_U(cb.CABINET_N, 'fown') AS U_OWNER,
         (0.03 + 0.40 * (1 - cb.URBANITY))::FLOAT AS P_AERIAL, 0::FLOAT AS P_FACADE
  FROM W_CABINET cb
  UNION ALL
  SELECT 'DISTRIBUTION', cb.CABINET_N, b.BOX_N, b.DICOFRE, cb.OLT_N, b.URBANITY,
         ROUND(GREATEST(30, 1300 * HAVERSINE(b.LATITUDE, b.LONGITUDE, cb.LATITUDE, cb.LONGITUDE)) + 15)::NUMBER(9,0),
         IFF(b.PREMISES > 4 OR b.IS_BUILDING, 12, 8)::NUMBER(4,0),
         GREATEST(cb.BUILT_DATE, DATEADD(day, -3 - FLOOR(40 * SYN_U(b.BOX_N, 'boxd'))::INT, b.FIRST_FIBRE)),
         ('CTO-' || b.DICOFRE || '-' || LPAD(DENSE_RANK() OVER (PARTITION BY b.DICOFRE ORDER BY b.BOX_N)::VARCHAR, 6, '0'))::VARCHAR,
         SYN_U(b.BOX_N, 'dmed'), SYN_U(b.BOX_N, 'down'),
         (0.08 + 0.70 * (1 - b.URBANITY))::FLOAT, IFF(b.IS_BUILDING, 0.15 + 0.25 * b.URBANITY, 0.05)::FLOAT
  FROM W_BOX b
  JOIN W_BOX_TREE bt ON bt.BOX_N = b.BOX_N
  JOIN W_TREE t ON t.DICOFRE = bt.DICOFRE AND t.CP4 = bt.CP4 AND t.TREE_K = bt.TREE_K
  JOIN W_CABINET cb ON cb.DICOFRE = t.DICOFRE AND cb.CP4 = t.CP4 AND cb.CABINET_K = t.CABINET_K
), m AS (
  SELECT f.*, CASE WHEN f.U_MEDIA < f.P_AERIAL THEN 'Aéreo' WHEN f.U_MEDIA < f.P_AERIAL + f.P_FACADE THEN 'Fachada' ELSE 'Subterrâneo' END::VARCHAR AS MEDIA
  FROM f
)
SELECT ROW_NUMBER() OVER (ORDER BY m.KIND DESC, m.CABINET_N, m.BOX_N) AS CABLE_N, m.KIND, m.CABINET_N, m.BOX_N, m.DICOFRE, m.OLT_N,
       m.UNIT_CODE, m.MEDIA, m.LENGTH_M, m.FIBRES, m.BUILT_DATE, m.URBANITY,
       CASE m.MEDIA WHEN 'Aéreo' THEN CASE WHEN m.U_OWNER < 0.55 THEN 'MEO (ORAP)' WHEN m.U_OWNER < 0.90 THEN 'E-REDES' ELSE 'Própria' END
                    WHEN 'Subterrâneo' THEN IFF(m.U_OWNER < 0.70, 'MEO (ORAC)', 'Própria')
                    ELSE 'Proprietário do edifício' END::VARCHAR AS INFRA_OWNER
FROM m;

-- Every box with its tree, cabinet, OLT, codes and the cables that feed it.
CREATE OR REPLACE TABLE W_BOX_PLANT AS
SELECT b.BOX_N, b.DICOFRE, b.PREMISES, b.IS_BUILDING, b.FIRST_FIBRE, b.LATITUDE, b.LONGITUDE,
       t.TREE_N, t.SPLITTER_NO, cb.OLT_N, cb.CABINET_N, cb.CABINET_CODE, (cb.CABINET_CODE || '-S' || t.SPLITTER_NO)::VARCHAR AS TREE_CODE,
       d.CABLE_N AS DIST_CABLE_N, d.UNIT_CODE AS BOX_CODE, d.MEDIA AS DIST_MEDIA, d.BUILT_DATE AS BOX_BUILT,
       fe.CABLE_N AS FEEDER_CABLE_N, fe.MEDIA AS FEEDER_MEDIA
FROM W_BOX b
JOIN W_BOX_TREE bt ON bt.BOX_N = b.BOX_N
JOIN W_TREE t ON t.DICOFRE = bt.DICOFRE AND t.CP4 = bt.CP4 AND t.TREE_K = bt.TREE_K
JOIN W_CABINET cb ON cb.DICOFRE = t.DICOFRE AND cb.CP4 = t.CP4 AND cb.CABINET_K = t.CABINET_K
JOIN W_CABLE d ON d.KIND = 'DISTRIBUTION' AND d.BOX_N = b.BOX_N
JOIN W_CABLE fe ON fe.KIND = 'FEEDER' AND fe.CABINET_N = cb.CABINET_N;

-- The OLT of a fibre home (its fibre, IPTV and voice lines) is the one its tree hangs from.
UPDATE W_LINE_SITE ls SET OLT_N = bp.OLT_N
FROM W_LINE l, W_PREMISE_BOX pb, W_BOX_PLANT bp
WHERE l.LINE_N = ls.LINE_N AND pb.CUST_N = l.CUST_N AND bp.BOX_N = pb.BOX_N AND ls.ON_PLANT;

-- -----------------------------------------------------------------------------
-- Storm and fire cuts on the plant.
-- -----------------------------------------------------------------------------
-- Fibre accesses active when an event hit, in the municipalities it hit, with their box,
-- cabinet and the earlier model's per-access draw (the calibration target).
CREATE OR REPLACE TABLE W_EVENT_BOX_LINE AS
SELECT w.EVENT_KEY, ar.DICOFRE, bp.BOX_N, bp.CABINET_N, bp.DIST_CABLE_N, bp.FEEDER_CABLE_N, bp.DIST_MEDIA, bp.FEEDER_MEDIA,
       l.LINE_N, l.CUST_N, l.END_DATE AS LINE_END,
       SYN_U(l.LINE_N, w.EVENT_KEY || 'fx') < LEAST(0.9, w.FIXED_FACTOR * ar.P_MAINS) AS OLD_DRAW
FROM W_LINE l
JOIN W_PREMISE_BOX pb ON pb.CUST_N = l.CUST_N
JOIN W_BOX_PLANT bp ON bp.BOX_N = pb.BOX_N
JOIN W_WEATHER_AREA ar ON ar.DICOFRE = bp.DICOFRE
JOIN W_WEATHER_EVENT w ON w.EVENT_KEY = ar.EVENT_KEY
WHERE l.LINE_TYPE = 'BROADBAND' AND l.COMPONENT LIKE 'FIBRE%'
  AND w.HIT_FROM::DATE BETWEEN l.START_DATE AND COALESCE(l.END_DATE, '9999-12-31');

-- Cut cables per event and municipality. Feeders first, each taking a whole cabinet, up to
-- a quarter of the accesses to cut (est.); then boxes until the target is reached. Aerial
-- cable is hit first, façades half as often, underground (floods, fire heat) a fifth as
-- often (est.): the order is a weighted random race.
CREATE OR REPLACE TABLE W_PLANT_CUT AS
WITH tgt AS (
  SELECT EVENT_KEY, DICOFRE, COUNT_IF(OLD_DRAW) AS TARGET FROM W_EVENT_BOX_LINE GROUP BY 1, 2
), cab AS (
  SELECT e.EVENT_KEY, e.DICOFRE, e.CABINET_N, e.FEEDER_CABLE_N AS CABLE_N, COUNT(*) AS LINES,
         -LN(SYN_U(e.CABINET_N, e.EVENT_KEY || 'fcut')) / IFF(ANY_VALUE(e.FEEDER_MEDIA) = 'Aéreo', 1.0, 0.2) AS RACE
  FROM W_EVENT_BOX_LINE e GROUP BY 1, 2, 3, 4
), cab_pick AS (
  SELECT c.EVENT_KEY, c.DICOFRE, c.CABINET_N, c.CABLE_N, c.LINES
  FROM cab c JOIN tgt t ON t.EVENT_KEY = c.EVENT_KEY AND t.DICOFRE = c.DICOFRE
  WHERE c.LINES <= 0.5 * t.TARGET
  QUALIFY SUM(c.LINES) OVER (PARTITION BY c.EVENT_KEY, c.DICOFRE ORDER BY c.RACE ROWS UNBOUNDED PRECEDING) - c.LINES < 0.25 * t.TARGET
), cab_lines AS (
  SELECT EVENT_KEY, DICOFRE, SUM(LINES) AS LINES FROM cab_pick GROUP BY 1, 2
), box AS (
  SELECT e.EVENT_KEY, e.DICOFRE, e.BOX_N, e.DIST_CABLE_N AS CABLE_N, COUNT(*) AS LINES,
         -LN(SYN_U(e.BOX_N, e.EVENT_KEY || 'bcut')) / CASE ANY_VALUE(e.DIST_MEDIA) WHEN 'Aéreo' THEN 1.0 WHEN 'Fachada' THEN 0.5 ELSE 0.2 END AS RACE
  FROM W_EVENT_BOX_LINE e
  LEFT JOIN cab_pick c ON c.EVENT_KEY = e.EVENT_KEY AND c.CABINET_N = e.CABINET_N
  WHERE c.CABINET_N IS NULL
  GROUP BY 1, 2, 3, 4
), box_pick AS (
  SELECT b.EVENT_KEY, b.DICOFRE, b.BOX_N, b.CABLE_N, b.LINES
  FROM box b
  JOIN tgt t ON t.EVENT_KEY = b.EVENT_KEY AND t.DICOFRE = b.DICOFRE
  LEFT JOIN cab_lines cl ON cl.EVENT_KEY = b.EVENT_KEY AND cl.DICOFRE = b.DICOFRE
  QUALIFY COALESCE(cl.LINES, 0) + SUM(b.LINES) OVER (PARTITION BY b.EVENT_KEY, b.DICOFRE ORDER BY b.RACE ROWS UNBOUNDED PRECEDING) - b.LINES < t.TARGET
), u AS (
  SELECT EVENT_KEY, DICOFRE, CABLE_N, 'FEEDER'::VARCHAR AS KIND, CABINET_N, NULL::NUMBER(38,0) AS BOX_N, LINES FROM cab_pick
  UNION ALL
  SELECT EVENT_KEY, DICOFRE, CABLE_N, 'DISTRIBUTION', NULL, BOX_N, LINES FROM box_pick
), old AS (
  -- The calibrated repair times: the earlier per-access draw (most within days, a share
  -- waiting for the plant to be rebuilt) of the accesses it cut.
  SELECT e.EVENT_KEY, SYN_U(e.LINE_N, e.EVENT_KEY || 'fxs') < w.FIXED_SLOW_SHARE AS IS_REBUILD,
         ROUND(1440 * IFF(IS_REBUILD, w.FIXED_SLOW_MED_D * EXP(w.FIXED_SLOW_SIGMA * SYN_N(e.LINE_N, e.EVENT_KEY || 'fxd')),
                                      w.FIXED_FAST_MED_D * EXP(0.9 * SYN_N(e.LINE_N, e.EVENT_KEY || 'fxd')))) AS MIN_TO_FIX
  FROM W_EVENT_BOX_LINE e JOIN W_WEATHER_EVENT w ON w.EVENT_KEY = e.EVENT_KEY
  WHERE e.OLD_DRAW
), oq AS (
  SELECT EVENT_KEY, IS_REBUILD, MIN_TO_FIX,
         (ROW_NUMBER() OVER (PARTITION BY EVENT_KEY ORDER BY MIN_TO_FIX, IS_REBUILD) - 0.5) / COUNT(*) OVER (PARTITION BY EVENT_KEY) AS Q
  FROM old
  UNION ALL
  SELECT EVENT_KEY, FALSE, MIN(MIN_TO_FIX), 0 FROM old GROUP BY 1
), cq AS (
  -- Cables in random order, each at the middle of its accesses in the event's cumulative share.
  SELECT u.*, w.EVENT_IDX, w.CATEGORY,
         DATEADD(minute, FLOOR(SYN_U(u.CABLE_N, u.EVENT_KEY || 'fxt') * (w.HIT_HOURS + 2) * 60)::INT, w.HIT_FROM) AS CUT_AT,
         (SUM(u.LINES) OVER (PARTITION BY u.EVENT_KEY ORDER BY SYN_U(u.CABLE_N, u.EVENT_KEY || 'fxq'), u.CABLE_N ROWS UNBOUNDED PRECEDING) - u.LINES / 2)
           / SUM(u.LINES) OVER (PARTITION BY u.EVENT_KEY) AS QC
  FROM u JOIN W_WEATHER_EVENT w ON w.EVENT_KEY = u.EVENT_KEY
)
-- One repair per cut cable. Which cables wait longest is random, but each event keeps the
-- calibrated backlog: a cable takes the repair time at its accesses' quantile of the
-- per-access draw (homes behind one cable come back together, so drawing per cable alone
-- would let a few big feeders swing the backlog).
SELECT cq.EVENT_KEY, cq.DICOFRE, cq.CABLE_N, cq.KIND, cq.CABINET_N, cq.BOX_N, cq.EVENT_IDX, cq.CATEGORY, cq.CUT_AT, oq.IS_REBUILD, oq.MIN_TO_FIX
FROM cq ASOF JOIN oq MATCH_CONDITION(cq.QC >= oq.Q) ON oq.EVENT_KEY = cq.EVENT_KEY;

-- Fixed accesses cut: every fibre access behind a cut cable, and ADSL accesses drawn one by
-- one as before. One row per access and event.
CREATE OR REPLACE TABLE W_FIXED_OUTAGE AS
WITH cut AS (
  SELECT c.EVENT_KEY, c.EVENT_IDX, c.CATEGORY, c.CABLE_N, c.IS_REBUILD, c.CUT_AT, c.MIN_TO_FIX, e.LINE_N, e.CUST_N, e.LINE_END
  FROM W_PLANT_CUT c JOIN W_EVENT_BOX_LINE e ON e.EVENT_KEY = c.EVENT_KEY AND e.CABINET_N = c.CABINET_N
  WHERE c.KIND = 'FEEDER'
  UNION ALL
  SELECT c.EVENT_KEY, c.EVENT_IDX, c.CATEGORY, c.CABLE_N, c.IS_REBUILD, c.CUT_AT, c.MIN_TO_FIX, e.LINE_N, e.CUST_N, e.LINE_END
  FROM W_PLANT_CUT c JOIN W_EVENT_BOX_LINE e ON e.EVENT_KEY = c.EVENT_KEY AND e.BOX_N = c.BOX_N
  WHERE c.KIND = 'DISTRIBUTION'
), copper AS (
  SELECT w.EVENT_KEY, w.EVENT_IDX, w.CATEGORY, NULL::NUMBER(38,0) AS CABLE_N,
         SYN_U(l.LINE_N, w.EVENT_KEY || 'fxs') < w.FIXED_SLOW_SHARE AS IS_REBUILD,
         DATEADD(minute, FLOOR(SYN_U(l.LINE_N, w.EVENT_KEY || 'fxt') * (w.HIT_HOURS + 2) * 60)::INT, w.HIT_FROM) AS CUT_AT,
         ROUND(1440 * IFF(IS_REBUILD, w.FIXED_SLOW_MED_D * EXP(w.FIXED_SLOW_SIGMA * SYN_N(l.LINE_N, w.EVENT_KEY || 'fxd')),
                                      w.FIXED_FAST_MED_D * EXP(0.9 * SYN_N(l.LINE_N, w.EVENT_KEY || 'fxd')))) AS MIN_TO_FIX,
         l.LINE_N, l.CUST_N, l.END_DATE AS LINE_END
  FROM W_LINE_SITE ls
  JOIN W_LINE l ON l.LINE_N = ls.LINE_N AND l.COMPONENT NOT LIKE 'FIBRE%'
  JOIN W_WEATHER_AREA ar ON ar.DICOFRE = ls.DICOFRE
  JOIN W_WEATHER_EVENT w ON w.EVENT_KEY = ar.EVENT_KEY AND w.HIT_FROM::DATE BETWEEN l.START_DATE AND COALESCE(l.END_DATE, '9999-12-31')
  WHERE ls.LINE_TYPE = 'BROADBAND' AND SYN_U(l.LINE_N, w.EVENT_KEY || 'fx') < LEAST(0.9, w.FIXED_FACTOR * ar.P_MAINS)
), t AS (
  SELECT * FROM cut UNION ALL SELECT * FROM copper
)
SELECT t.EVENT_KEY, t.EVENT_IDX, t.CATEGORY, t.LINE_N, t.CUST_N, t.IS_REBUILD, t.CUT_AT AS DOWN_FROM,
       -- A customer who leaves meanwhile stops counting on the day the line ends.
       LEAST(DATEADD(minute, GREATEST(30, t.MIN_TO_FIX), t.CUT_AT),
             COALESCE(DATEADD(day, 1, t.LINE_END)::TIMESTAMP_NTZ, '9999-12-31'::TIMESTAMP_NTZ)) AS DOWN_TO,
       t.CABLE_N
FROM t
-- (A fire front can reach a home days after it started, when the line may already be gone.)
WHERE t.CUT_AT < COALESCE(DATEADD(day, 1, t.LINE_END)::TIMESTAMP_NTZ, '9999-12-31'::TIMESTAMP_NTZ);

SELECT CASE
         WHEN (SELECT COUNT(*) FROM W_PREMISE) <> (SELECT COUNT(DISTINCT CUST_N) FROM W_LINE WHERE COMPONENT LIKE 'FIBRE%')
              OR (SELECT COUNT(*) - COUNT(DISTINCT CUST_N) FROM W_PREMISE_BOX) <> 0 OR (SELECT COUNT(*) FROM W_PREMISE_BOX) <> (SELECT COUNT(*) FROM W_PREMISE)
           THEN 'CHECK FAILED (plant): fibre homes without exactly one box'
         WHEN (SELECT MAX(PREMISES) FROM W_BOX) > 8 OR (SELECT MAX(BOXES) FROM W_TREE) > 8 OR (SELECT MAX(PREMISES) FROM W_TREE) > 40
              OR (SELECT MAX(TREES) FROM W_CABINET) > 8
           THEN 'CHECK FAILED (plant): a box over 8 homes, a tree over 8 boxes or 40 homes, or a cabinet over 8 trees'
         WHEN (SELECT COUNT(*) FROM W_CABINET cb JOIN W_OLT o ON o.OLT_N = cb.OLT_N WHERE o.DICOFRE <> cb.DICOFRE) > 0
              OR (SELECT COUNT(*) FROM W_BOX_PLANT) <> (SELECT COUNT(*) FROM W_BOX)
              OR (SELECT COUNT(*) - COUNT(DISTINCT UNIT_CODE) FROM W_CABLE) > 0
              OR (SELECT COUNT(*) - COUNT(DISTINCT OLT_CODE) FROM W_OLT) > 0
              OR (SELECT MAX(N) FROM (SELECT OLT_N, SUM(TREES) AS N FROM W_CABINET GROUP BY 1)) > 120
           THEN 'CHECK FAILED (plant): a cabinet on another municipality''s OLT, a box off the plant, repeated codes, or an OLT over 120 trees'
         -- A home's fixed lines follow its plant to one OLT.
         WHEN (SELECT COUNT(*) FROM W_LINE_SITE ls JOIN W_LINE l ON l.LINE_N = ls.LINE_N JOIN W_PREMISE_BOX pb ON pb.CUST_N = l.CUST_N
               JOIN W_BOX_PLANT bp ON bp.BOX_N = pb.BOX_N WHERE ls.OLT_N IS NOT NULL AND ls.OLT_N <> bp.OLT_N) > 0
              OR (SELECT COUNT(*) FROM W_LINE_SITE WHERE ON_PLANT AND OLT_N IS NULL) > 0
              OR (SELECT COUNT(*) FROM W_LINE_SITE WHERE NOT ON_PLANT AND OLT_N IS NOT NULL) > 0
              OR (SELECT COUNT(*) FROM W_LINE_SITE ls JOIN W_LINE l ON l.LINE_N = ls.LINE_N WHERE l.COMPONENT LIKE 'FIBRE%' AND NOT ls.ON_PLANT) > 0
           THEN 'CHECK FAILED (plant): a fibre home''s line not on its plant''s OLT, or an OLT on a line off the plant'
         WHEN (SELECT COUNT(*) FROM W_FIXED_OUTAGE f JOIN W_LINE l ON l.LINE_N = f.LINE_N WHERE l.COMPONENT LIKE 'FIBRE%' AND f.CABLE_N IS NULL) > 0
              OR (SELECT COUNT(*) FROM W_FIXED_OUTAGE WHERE DOWN_TO <= DOWN_FROM) > 0
              OR (SELECT COUNT(*) - COUNT(DISTINCT EVENT_KEY, LINE_N) FROM W_FIXED_OUTAGE) > 0
           THEN 'CHECK FAILED (plant): a fibre cut without its cable, a cut that ends before it starts, or an access cut twice by one event'
         -- Each event and municipality keeps the earlier model's number of fibre accesses cut,
         -- give or take one box (8) for the last cut.
         WHEN (SELECT COUNT(*) FROM (SELECT e.EVENT_KEY, e.DICOFRE, COUNT_IF(e.OLD_DRAW) AS TARGET, COUNT(f.LINE_N) AS CUT
                                     FROM W_EVENT_BOX_LINE e LEFT JOIN W_FIXED_OUTAGE f ON f.EVENT_KEY = e.EVENT_KEY AND f.LINE_N = e.LINE_N
                                     GROUP BY 1, 2) x
               WHERE x.CUT > x.TARGET + 8 OR x.CUT < x.TARGET - 8) > 0
           THEN 'CHECK FAILED (plant): an event cut far more or fewer accesses than its calibration'
         ELSE 'plant OK: ' || (SELECT COUNT(*) FROM W_PREMISE) || ' fibre homes in ' || (SELECT COUNT(*) FROM W_BOX) || ' boxes, '
              || (SELECT COUNT(*) FROM W_TREE) || ' splitter trees, ' || (SELECT COUNT(*) FROM W_CABINET) || ' cabinets, '
              || (SELECT COUNT(*) FROM W_OLT) || ' OLTs (max ' || (SELECT MAX(N) FROM (SELECT OLT_N, SUM(TREES) AS N FROM W_CABINET GROUP BY 1))
              || ' trees); cables ' || (SELECT ROUND(SUM(LENGTH_M) / 1000) FROM W_CABLE) || ' km ('
              || (SELECT ROUND(100 * SUM(IFF(MEDIA = 'Aéreo', LENGTH_M, 0)) / SUM(LENGTH_M)) FROM W_CABLE) || '% aerial); '
              || (SELECT COUNT(*) FROM W_PLANT_CUT) || ' storm and fire cuts took down ' || (SELECT COUNT(*) FROM W_FIXED_OUTAGE)
              || ' accesses (Kristin ' || (SELECT COUNT_IF(EVENT_KEY = 'STORM_KRISTIN_2026') FROM W_FIXED_OUTAGE) || ')'
       END;

-- Geography: every site, address, fibre home, box and cabinet stands on its municipality's land
-- (W_MUNI_AREA: the outline less the water in it); the message counts the redraws.
SELECT CASE
         WHEN (SELECT COUNT(*) FROM W_SITE s JOIN W_MUNI_AREA g ON g.DICOFRE = s.DICOFRE
               WHERE NOT ST_CONTAINS(g.AREA, ST_MAKEGEOMPOINT(s.LONGITUDE, s.LATITUDE))) > 0
              OR (SELECT COUNT(*) FROM W_ADDRESS a JOIN W_MUNI_AREA g ON g.DICOFRE = a.DICOFRE
                  WHERE NOT ST_CONTAINS(g.AREA, ST_MAKEGEOMPOINT(a.LONGITUDE, a.LATITUDE))) > 0
              OR (SELECT COUNT(*) FROM W_PREMISE p JOIN W_MUNI_AREA g ON g.DICOFRE = p.DICOFRE
                  WHERE NOT ST_CONTAINS(g.AREA, ST_MAKEGEOMPOINT(p.LONGITUDE, p.LATITUDE))) > 0
              OR (SELECT COUNT(*) FROM W_BOX b JOIN W_MUNI_AREA g ON g.DICOFRE = b.DICOFRE
                  WHERE NOT ST_CONTAINS(g.AREA, ST_MAKEGEOMPOINT(b.LONGITUDE, b.LATITUDE))) > 0
              OR (SELECT COUNT(*) FROM W_CABINET c JOIN W_MUNI_AREA g ON g.DICOFRE = c.DICOFRE
                  WHERE NOT ST_CONTAINS(g.AREA, ST_MAKEGEOMPOINT(c.LONGITUDE, c.LATITUDE))) > 0
           THEN 'CHECK FAILED (geography): a site, address, fibre home, box or cabinet off its municipality''s land'
         ELSE 'geography OK: ' || (SELECT COUNT(*) FROM W_SITE) || ' sites; '
              || (SELECT COUNT_IF(DRAW > 0) FROM W_AREA_POINT) || ' of ' || (SELECT COUNT(*) FROM W_AREA_POINT) || ' postal areas and '
              || (SELECT COUNT_IF(DRAW > 0) FROM W_STREET_POINT) || ' of ' || (SELECT COUNT(*) FROM W_STREET_POINT) || ' streets redrawn, '
              || (SELECT COUNT_IF(DRAW IS NULL) FROM W_AREA_POINT) || ' areas on their anchor; '
              || (SELECT COUNT_IF(DOOR_SIDE = -1) FROM W_ADDRESS) || ' doors across the street and '
              || (SELECT COUNT_IF(DOOR_SIDE = 0) FROM W_ADDRESS) || ' on the street point, of ' || (SELECT COUNT(*) FROM W_ADDRESS) || ' addresses'
       END;
