-- =============================================================================
-- SnowTelco world model, part 5d: IP addressing of the fixed accesses and the mobile core.
--
-- Every fixed broadband line gets its IPv4 address (and, where dual-stack is live, an IPv6
-- prefix) from the broadband network gateway (BNG) of its district. All addresses come
-- from ranges reserved for documentation and testing, never from real operators' space:
--   * CGNAT: 100.64.0.0/10 (RFC 6598 shared address space), a block per BNG;
--   * public IPv4: 198.18.0.0/15 (RFC 2544 benchmarking range) stands in for SnowTelco's
--     allocation: business static addresses, residential public addresses on request, and
--     the public side of the fixed CGNAT; the mobile CGNAT's public side, which needs more
--     addresses than are left there, stands in at 240.0.0.0/4 (RFC 1112, reserved);
--   * IPv6: 2001:db8::/32 (RFC 3849 documentation prefix), a /37 per BNG and a /56 per line
--     (the /37 numbered 0 is kept for the network's own addresses), and a /37 per mobile
--     packet gateway;
--   * mobile sessions: 10.64.0.0/10 and 10.128.0.0/10 (RFC 1918), clear of the management
--     ranges (10.32.0.0/16 and 10.200.0.0/16, 02_world_55).
-- Residential and small-office lines sit behind CGNAT, with deterministic NAT (RFC 7422):
-- each private address maps to a fixed public address and a block of 504 ports, 128
-- subscribers per public address (est.), so no per-session NAT log is needed. Lines on the
-- business offer with a fixed IP (SB_FIB1G_VOZ) get a static public address, and about 0.5%
-- of residential fibre lines ask for a public address later (est.). ADSL rides on MEO's
-- wholesale bitstream and stays IPv4 only (est.). An address stays with its line for the
-- line's life (sticky RADIUS framed address, est.).
-- Dual-stack goes live central office by central office (OLT), urban first, so the share of
-- active fixed lines with IPv6 rises from about 38% to about 50% over the window (est., in
-- line with APNIC's 47.3% of Portuguese users IPv6-capable on 26.11.2026).
-- Mobile data sessions end on two packet gateways (see "Mobile packet core" below).
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Dotted quad of a 32-bit address.
CREATE OR REPLACE FUNCTION SYN_IPV4(N NUMBER) RETURNS VARCHAR
  AS 'FLOOR(N / 16777216) || ''.'' || MOD(FLOOR(N / 65536), 256) || ''.'' || MOD(FLOOR(N / 256), 256) || ''.'' || MOD(N, 256)';
-- IPv6 prefix in canonical text (RFC 5952) from the third and fourth 16-bit groups of
-- 2001:db8::/32; the rest are zero.
CREATE OR REPLACE FUNCTION SYN_IPV6(G3 NUMBER, G4 NUMBER, PLEN NUMBER) RETURNS VARCHAR
  AS '''2001:db8:'' || CASE WHEN G3 = 0 AND G4 = 0 THEN '''' WHEN G4 = 0 THEN LOWER(TO_CHAR(G3, ''FMXXXX'')) || '':''
                       ELSE LOWER(TO_CHAR(G3, ''FMXXXX'')) || '':'' || LOWER(TO_CHAR(G4, ''FMXXXX'')) || '':'' END
      || '':/'' || PLEN';

-- Broadband network gateways: one per district (each autonomous region counts as one), in
-- the central office of its most populous municipality. Vendors alternate (est.).
CREATE OR REPLACE TABLE W_BNG AS
WITH d AS (
  SELECT m.DISTRICT, ANY_VALUE(m.REGION_TYPE) AS REGION_TYPE,
         MAX_BY(m.DICOFRE, m.POPULATION_2021) AS HUB_DICOFRE, MAX_BY(m.MUNICIPALITY, m.POPULATION_2021) AS HUB_MUNICIPALITY
  FROM W_MUNI m GROUP BY 1
), l AS (
  SELECT m.DISTRICT, COUNT(*) AS LINES_EVER
  FROM W_LINE_SITE ls JOIN W_MUNI m ON m.DICOFRE = ls.DICOFRE
  WHERE ls.LINE_TYPE = 'BROADBAND' GROUP BY 1
), n AS (
  SELECT d.*, COALESCE(l.LINES_EVER, 0) AS LINES_EVER,
         ROW_NUMBER() OVER (ORDER BY COALESCE(l.LINES_EVER, 0) DESC, d.DISTRICT) AS BNG_N
  FROM d LEFT JOIN l ON l.DISTRICT = d.DISTRICT
)
SELECT n.BNG_N, n.DISTRICT, n.REGION_TYPE, n.HUB_DICOFRE, n.HUB_MUNICIPALITY, co.CO_SITE_N, n.LINES_EVER,
       ('BNG' || LPAD(n.BNG_N::VARCHAR, 2, '0') || '-' || UPPER(LEFT(SYN_ASCII(REPLACE(n.HUB_MUNICIPALITY, ' ', '')), 4)))::VARCHAR AS BNG_CODE,
       IFF(MOD(n.BNG_N, 2) = 1, 'Nokia 7750 SR-7s', 'Huawei NetEngine 8000 X8')::VARCHAR AS MODEL,
       -- In service with the first fibre homes (2022), the islands' a few months later (est.).
       IFF(n.REGION_TYPE = 'mainland', '2022-03-01', '2022-06-01')::DATE AS IN_SERVICE_DATE
FROM n JOIN W_CO co ON co.DICOFRE = n.HUB_DICOFRE;

-- Dual-stack per OLT: OLTs in a random order that favours urban areas; the first ones,
-- holding 38% of the active lines at the end of the window, were enabled before it; the
-- next ones, up to 50%, during it in that order; the rest not yet (est.).
CREATE OR REPLACE TABLE W_OLT_IPV6 AS
WITH a AS (
  SELECT ls.OLT_N, COUNT(*) AS ACTIVE
  FROM W_LINE_SITE ls JOIN W_LINE l ON l.LINE_N = ls.LINE_N
  WHERE ls.LINE_TYPE = 'BROADBAND' AND ls.OLT_N IS NOT NULL AND (l.END_DATE IS NULL OR l.END_DATE > (SELECT END_DATE FROM W_PARAM))
  GROUP BY 1
), o AS (
  SELECT ch.OLT_N, ch.INSTALL_DATE, COALESCE(a.ACTIVE, 0) AS ACTIVE, SYN_U(ch.OLT_N, 'v6') * (1.5 - m.URBANITY) AS K
  FROM W_OLT_CHASSIS ch JOIN W_MUNI m ON m.DICOFRE = ch.DICOFRE LEFT JOIN a ON a.OLT_N = ch.OLT_N
), c AS (
  SELECT o.*, SUM(o.ACTIVE) OVER (ORDER BY o.K, o.OLT_N ROWS UNBOUNDED PRECEDING)
              / (SELECT COUNT(*) FROM W_LINE_SITE ls JOIN W_LINE l ON l.LINE_N = ls.LINE_N
                 WHERE ls.LINE_TYPE = 'BROADBAND' AND (l.END_DATE IS NULL OR l.END_DATE > (SELECT END_DATE FROM W_PARAM))) AS CUM_SHARE
  FROM o
)
SELECT c.OLT_N, c.CUM_SHARE,
       CASE WHEN c.CUM_SHARE <= 0.38 THEN DATEADD(day, FLOOR(SYN_U(c.OLT_N, 'v6d') * 840)::INT, '2022-06-01'::DATE)
            WHEN c.CUM_SHARE <= 0.50 THEN DATEADD(day, ROUND((c.CUM_SHARE - 0.38) / 0.12 * DATEDIFF(day, p.START_DATE, p.END_DATE))::INT, p.START_DATE)
       END AS IPV6_FROM
FROM c CROSS JOIN W_PARAM p;

-- Every fixed broadband line ever, with its BNG, kind of IPv4 address and dual-stack date.
CREATE OR REPLACE TABLE W_BB_LINE AS
WITH l AS (
  SELECT l.LINE_N, l.CUST_N, l.COMPONENT, l.START_DATE, l.END_DATE, ls.OLT_N, b.BNG_N, c.IS_ORGANIZATION,
         s.OFFER_CODE = 'SB_FIB1G_VOZ' AS IS_STATIC,
         -- A residential fibre customer asks for a public address after some months (est.);
         -- a line with a static address (sole traders on the business offer too) never does.
         IFF(NOT c.IS_ORGANIZATION AND s.OFFER_CODE <> 'SB_FIB1G_VOZ' AND l.COMPONENT LIKE 'FIBRE%' AND SYN_U(l.LINE_N, 'pubip') < 0.005,
             DATEADD(day, 7 + FLOOR(-LN(SYN_U(l.LINE_N, 'pubipd')) * 240)::INT, l.START_DATE), NULL) AS ASK_DATE,
         IFF(l.COMPONENT LIKE 'FIBRE%', GREATEST(l.START_DATE, v6.IPV6_FROM), NULL) AS V6_DATE
  FROM W_LINE l
  JOIN W_LINE_SITE ls ON ls.LINE_N = l.LINE_N
  JOIN W_CUSTOMER c ON c.CUST_N = l.CUST_N
  JOIN W_SUBSCRIPTION s ON s.SUB_N = l.SUB_N
  JOIN W_MUNI m ON m.DICOFRE = ls.DICOFRE
  JOIN W_BNG b ON b.DISTRICT = m.DISTRICT
  LEFT JOIN W_OLT_IPV6 v6 ON v6.OLT_N = ls.OLT_N
  WHERE ls.LINE_TYPE = 'BROADBAND'
)
SELECT l.LINE_N, l.CUST_N, l.COMPONENT, l.START_DATE, l.END_DATE, l.OLT_N, l.BNG_N, l.IS_ORGANIZATION, l.IS_STATIC,
       IFF(l.ASK_DATE < COALESCE(l.END_DATE, p.END_DATE) AND l.ASK_DATE <= p.END_DATE, l.ASK_DATE, NULL) AS PUBLIC_FROM,
       IFF(l.V6_DATE < COALESCE(l.END_DATE, '9999-12-31'::DATE) AND l.V6_DATE <= p.END_DATE, l.V6_DATE, NULL) AS IPV6_FROM,
       -- Place of the line in its BNG's CGNAT pool and IPv6 block.
       IFF(l.IS_STATIC, NULL, ROW_NUMBER() OVER (PARTITION BY l.BNG_N, l.IS_STATIC ORDER BY l.START_DATE, l.LINE_N) - 1) AS CGN_IDX,
       ROW_NUMBER() OVER (PARTITION BY l.BNG_N ORDER BY l.START_DATE, l.LINE_N) - 1 AS V6_IDX
FROM l CROSS JOIN W_PARAM p;

-- Static addresses go back to the pool 90 days after their line ends (quarantine, est.).
-- Lines in start order take fresh addresses up to the most ever held at once; after that
-- each takes the address released k-th, which by then is free. An address passes along a
-- chain of lines, followed here from its first holder.
CREATE OR REPLACE TABLE W_STATIC_SLOT AS
WITH RECURSIVE s AS (
  SELECT LINE_N, START_DATE, END_DATE, ROW_NUMBER() OVER (ORDER BY START_DATE, LINE_N) - 1 AS I FROM W_BB_LINE WHERE IS_STATIC
), r AS (
  SELECT LINE_N, DATEADD(day, 90, END_DATE) AS FREE_FROM,
         ROW_NUMBER() OVER (ORDER BY DATEADD(day, 90, END_DATE), LINE_N) - 1 AS J
  FROM s WHERE END_DATE IS NOT NULL
), ev AS (
  -- Releases on a day count before that day's starts.
  SELECT FREE_FROM AS D, 0 AS ORD, NULL::NUMBER AS I FROM r
  UNION ALL SELECT START_DATE, 1, I FROM s
), held AS (
  SELECT I, I + 1 - SUM(IFF(ORD = 0, 1, 0)) OVER (ORDER BY D, ORD, I ROWS UNBOUNDED PRECEDING) AS NEED FROM ev
), fresh AS (
  SELECT MAX(NEED) AS N FROM held WHERE I IS NOT NULL
), chain AS (
  SELECT s.LINE_N, s.I AS SLOT FROM s, fresh WHERE s.I < fresh.N
  UNION ALL
  SELECT nx.LINE_N, ch.SLOT
  FROM chain ch
  JOIN r ON r.LINE_N = ch.LINE_N
  JOIN fresh ON TRUE
  JOIN s nx ON nx.I = fresh.N + r.J
)
SELECT LINE_N, SLOT FROM chain;

-- Address pools. CGNAT blocks are powers of two holding every line the BNG has served (plus
-- a quarter), largest first so each stays aligned in 100.64.0.0/10. 198.18.0.0/15 is split
-- into static business addresses (198.18.0.0-198.19.159.255), public addresses on request
-- (198.19.160.0/19) and the public side of the CGNAT (198.19.192.0/18), a consecutive
-- range per BNG at 128 subscribers per address.
CREATE OR REPLACE TABLE W_IP_POOL AS
WITH n AS (
  SELECT BNG_N, COUNT_IF(NOT IS_STATIC) AS CGN_LINES FROM W_BB_LINE GROUP BY 1
), c AS (
  SELECT b.BNG_N, b.BNG_CODE, b.IN_SERVICE_DATE, n.CGN_LINES,
         POWER(2, CEIL(LOG(2, GREATEST(1024, n.CGN_LINES * 1.25 + 2))))::NUMBER(38,0) AS CGN_SIZE,
         CEIL(n.CGN_LINES / 128)::NUMBER(38,0) AS NAT_SIZE
  FROM W_BNG b JOIN n ON n.BNG_N = b.BNG_N
), o AS (
  SELECT c.*,
         (100 * 16777216 + 64 * 65536 + SUM(c.CGN_SIZE) OVER (ORDER BY c.CGN_SIZE DESC, c.BNG_N ROWS UNBOUNDED PRECEDING) - c.CGN_SIZE)::NUMBER(38,0) AS CGN_BASE,
         (198 * 16777216 + 19 * 65536 + 192 * 256 + SUM(c.NAT_SIZE) OVER (ORDER BY c.BNG_N ROWS UNBOUNDED PRECEDING) - c.NAT_SIZE)::NUMBER(38,0) AS NAT_BASE
  FROM c
)
SELECT ('CGNAT-' || BNG_CODE)::VARCHAR AS POOL_CODE, 'CGNAT'::VARCHAR AS KIND, 'IPv4'::VARCHAR AS FAMILY, BNG_N, CGN_BASE AS BASE_INT, CGN_SIZE AS SIZE,
       (32 - LOG(2, CGN_SIZE))::NUMBER(3,0) AS PREFIX_LEN, (SYN_IPV4(CGN_BASE) || '/' || (32 - LOG(2, CGN_SIZE))::NUMBER(3,0))::VARCHAR AS RANGE_TEXT,
       ('Endereços partilhados (RFC 6598) dos clientes atrás de CGNAT no ' || BNG_CODE)::VARCHAR AS PURPOSE, IN_SERVICE_DATE,
       NULL::NUMBER(38,0) AS PGW_N
FROM o
UNION ALL
SELECT 'NAT-' || BNG_CODE, 'NAT_PUBLICO', 'IPv4', BNG_N, NAT_BASE, NAT_SIZE, NULL,
       SYN_IPV4(NAT_BASE) || ' - ' || SYN_IPV4(NAT_BASE + NAT_SIZE - 1),
       'Endereços públicos do CGNAT do ' || BNG_CODE || ' (NAT determinístico RFC 7422: 128 clientes por endereço, 504 portas cada)', IN_SERVICE_DATE, NULL
FROM o
UNION ALL
SELECT 'IPV6-' || BNG_CODE, 'IPV6_PD', 'IPv6', BNG_N, BNG_N * 2048, 524288, 37, SYN_IPV6(BNG_N * 2048, 0, 37),
       'Prefixos IPv6 delegados (/56 por acesso) do ' || BNG_CODE, IN_SERVICE_DATE, NULL
FROM o
UNION ALL
SELECT 'ESTATICO-EMPRESAS', 'ESTATICO', 'IPv4', NULL, 198 * 16777216 + 18 * 65536, 106496, NULL, '198.18.0.0 - 198.19.159.255',
       'Endereços IPv4 fixos dos acessos empresariais com IP fixo (reutilizados 90 dias depois de libertados)', '2022-03-01'::DATE, NULL
UNION ALL
SELECT 'PUBLICO-RESIDENCIAL', 'PUBLICO', 'IPv4', NULL, 198 * 16777216 + 19 * 65536 + 160 * 256, 8192, 19, '198.19.160.0/19',
       'Endereços IPv4 públicos atribuídos a pedido a clientes residenciais (fora do CGNAT)', '2022-03-01'::DATE, NULL;

-- Address assignments, one row per line, address family and period.
CREATE OR REPLACE TABLE W_LINE_IP AS
WITH cgn AS (SELECT * FROM W_IP_POOL WHERE KIND = 'CGNAT'),
nat AS (SELECT * FROM W_IP_POOL WHERE KIND = 'NAT_PUBLICO'),
a AS (
  -- Behind CGNAT until the customer gets a public address.
  SELECT bl.LINE_N, 'IPv4'::VARCHAR AS FAMILY, 'CGNAT'::VARCHAR AS KIND, cgn.POOL_CODE, bl.START_DATE AS VALID_FROM,
         COALESCE(bl.PUBLIC_FROM, bl.END_DATE) AS VALID_TO, (cgn.BASE_INT + 2 + bl.CGN_IDX)::NUMBER(38,0) AS ADDR_INT,
         (nat.BASE_INT + FLOOR(bl.CGN_IDX / 128))::NUMBER(38,0) AS NAT_INT, (1024 + MOD(bl.CGN_IDX, 128) * 504)::NUMBER(5,0) AS PORT_FROM
  FROM W_BB_LINE bl JOIN cgn ON cgn.BNG_N = bl.BNG_N JOIN nat ON nat.BNG_N = bl.BNG_N
  WHERE NOT bl.IS_STATIC
  UNION ALL
  SELECT bl.LINE_N, 'IPv4', 'ESTATICO', 'ESTATICO-EMPRESAS', bl.START_DATE, bl.END_DATE,
         198 * 16777216 + 18 * 65536 + 1 + ss.SLOT, NULL, NULL
  FROM W_BB_LINE bl JOIN W_STATIC_SLOT ss ON ss.LINE_N = bl.LINE_N
  UNION ALL
  SELECT bl.LINE_N, 'IPv4', 'PUBLICO', 'PUBLICO-RESIDENCIAL', bl.PUBLIC_FROM, bl.END_DATE,
         198 * 16777216 + 19 * 65536 + 160 * 256 + ROW_NUMBER() OVER (ORDER BY bl.PUBLIC_FROM, bl.LINE_N), NULL, NULL
  FROM W_BB_LINE bl WHERE bl.PUBLIC_FROM IS NOT NULL
)
SELECT ROW_NUMBER() OVER (ORDER BY a.LINE_N, a.VALID_FROM, a.FAMILY) AS IP_N, a.LINE_N, bl.CUST_N, bl.BNG_N, bl.OLT_N, a.FAMILY, a.KIND, a.POOL_CODE,
       a.VALID_FROM, a.VALID_TO, SYN_IPV4(a.ADDR_INT)::VARCHAR AS ADDRESS, a.ADDR_INT,
       IFF(a.KIND = 'CGNAT', SYN_IPV4(a.NAT_INT), NULL)::VARCHAR AS NAT_ADDRESS, a.PORT_FROM, (a.PORT_FROM + 503)::NUMBER(5,0) AS PORT_TO
FROM a JOIN W_BB_LINE bl ON bl.LINE_N = a.LINE_N
UNION ALL
-- IPv6: the line's /56 from its BNG's /37, from the day dual-stack reached its OLT.
SELECT 10000000 + ROW_NUMBER() OVER (ORDER BY bl.LINE_N), bl.LINE_N, bl.CUST_N, bl.BNG_N, bl.OLT_N, 'IPv6', 'PREFIXO_IPV6', 'IPV6-' || b.BNG_CODE,
       bl.IPV6_FROM, bl.END_DATE, SYN_IPV6(bl.BNG_N * 2048 + FLOOR(bl.V6_IDX / 256), MOD(bl.V6_IDX, 256) * 256, 56), NULL, NULL, NULL, NULL
FROM W_BB_LINE bl JOIN W_BNG b ON b.BNG_N = bl.BNG_N
WHERE bl.IPV6_FROM IS NOT NULL;

-- -----------------------------------------------------------------------------
-- Mobile packet core. Mobile data sessions end on two packet gateways (PGW, with the 5G
-- user plane, UPF) in the Lisboa and Porto central offices (MOBILE_PACKET_CORE_SITES): the
-- north on Porto's, the rest and the islands on Lisboa's, each the other's backup (est.).
-- A session gets a private IPv4 address from its gateway's pool and leaves through the
-- gateway's NAT (MOBILE_CGNAT_SUBSCRIBERS_PER_IPV4 lines per public address); on the IPv4v6
-- profile it also gets a /64 from the gateway's /37. Addresses are dynamic per session, so
-- they are kept as pools, not per line. What a line keeps is its data profile (APN
-- 'internet'): IPv4 only, or IPv4v6 from the day dual stack became the default for it.
-- M2M modules stay on IPv4 (APN 'iot', est.). The share of active mobile lines on IPv4v6
-- follows Vodafone Portugal's IPv6-capable users (APNIC, AS12353): from its first months
-- in the window to MOBILE_IPV4V6_DEFAULT_PCT_END_2026 at the end, rising steadily (a line
-- does not go back to IPv4); lines are moved in a random order, new lines take the default
-- of their activation day.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_PGW AS
SELECT IFF(b.DISTRICT = 'Lisboa', 1, 2) AS PGW_N, IFF(b.DISTRICT = 'Lisboa', 'PGW01-LISB', 'PGW02-PORT')::VARCHAR AS PGW_CODE,
       b.DISTRICT, b.HUB_MUNICIPALITY, b.CO_SITE_N,
       -- One vendor for the packet core, as operators usually have (est.).
       'Ericsson Packet Core Gateway'::VARCHAR AS MODEL,
       (SELECT MIN(START_DATE) FROM W_CELL WHERE TECHNOLOGY = '4G') AS IN_SERVICE_DATE
FROM W_BNG b WHERE b.DISTRICT IN ('Lisboa', 'Porto');

-- Every mobile line ever, with its gateway and the day it moved to IPv4v6 (NULL: never).
CREATE OR REPLACE TABLE W_MOBILE_LINE_IP AS
WITH p AS (
  SELECT p.START_DATE, p.END_DATE,
         (SELECT AVG((VALUE)::NUMBER(38,12))::FLOAT FROM REF_USAGE_BENCHMARK WHERE METRIC = 'ipv6_capable_users_pct_vodafone_monthly'
            AND PERIOD BETWEEN TO_CHAR(p.START_DATE, 'YYYY-MM') AND TO_CHAR(DATEADD(month, 2, p.START_DATE), 'YYYY-MM')) / 100 AS S_FROM,
         (SELECT VALUE FROM REF_NETWORK_RULE WHERE RULE_CODE = 'MOBILE_IPV4V6_DEFAULT_PCT_END_2026') / 100 AS S_TO
  FROM W_PARAM p
), act AS (
  -- M2M share of the active lines at both ends of the window: the targets are for all
  -- active mobile lines, and M2M lines never move.
  SELECT COUNT_IF(l.COMPONENT LIKE 'M2M%' AND l.START_DATE <= p.START_DATE AND COALESCE(l.END_DATE, '9999-12-31') > p.START_DATE)
           / NULLIF(COUNT_IF(l.START_DATE <= p.START_DATE AND COALESCE(l.END_DATE, '9999-12-31') > p.START_DATE), 0) AS M2M_FROM,
         COUNT_IF(l.COMPONENT LIKE 'M2M%' AND COALESCE(l.END_DATE, '9999-12-31') > p.END_DATE)
           / NULLIF(COUNT_IF(COALESCE(l.END_DATE, '9999-12-31') > p.END_DATE), 0) AS M2M_TO
  FROM W_LINE l CROSS JOIN W_PARAM p WHERE l.LINE_TYPE = 'MOBILE'
), t AS (
  SELECT p.*, p.S_FROM / (1 - a.M2M_FROM) AS U_FROM, p.S_TO / (1 - a.M2M_TO) AS U_TO FROM p CROSS JOIN act a
), l AS (
  SELECT l.LINE_N, l.CUST_N, l.COMPONENT, l.START_DATE, l.END_DATE, m.DISTRICT,
         IFF(m.DISTRICT IN ('Porto', 'Braga', 'Viana do Castelo', 'Vila Real', 'Bragança', 'Aveiro', 'Viseu', 'Guarda', 'Coimbra'), 2, 1) AS PGW_N,
         l.COMPONENT LIKE 'M2M%' AS IS_M2M, SYN_U(l.LINE_N, 'mv6') AS U
  FROM W_LINE l JOIN W_LINE_SITE ls ON ls.LINE_N = l.LINE_N JOIN W_MUNI m ON m.DICOFRE = ls.DICOFRE
  WHERE l.LINE_TYPE = 'MOBILE'
), d AS (
  SELECT l.*,
         -- The day dual stack became this line's default: before the window for the first
         -- U_FROM of lines (spread from 2020, est.), during it in proportion, never above U_TO.
         CASE WHEN l.IS_M2M OR l.U > t.U_TO THEN NULL
              WHEN l.U < t.U_FROM THEN DATEADD(day, FLOOR(SYN_U(l.LINE_N, 'mv6d') * DATEDIFF(day, '2020-01-01', t.START_DATE))::INT, '2020-01-01'::DATE)
              ELSE DATEADD(day, ROUND((l.U - t.U_FROM) / (t.U_TO - t.U_FROM) * DATEDIFF(day, t.START_DATE, t.END_DATE))::INT, t.START_DATE) END AS DEFAULT_ON
  FROM l CROSS JOIN t
)
SELECT LINE_N, CUST_N, COMPONENT, START_DATE, END_DATE, DISTRICT, PGW_N, IS_M2M,
       IFF(GREATEST(START_DATE, DEFAULT_ON) < COALESCE(END_DATE, '9999-12-31'::DATE) AND DEFAULT_ON <= (SELECT END_DATE FROM W_PARAM),
           GREATEST(START_DATE, DEFAULT_ON), NULL) AS IPV4V6_FROM
FROM d;

-- Data profiles, one row per line and period.
CREATE OR REPLACE TABLE W_MOBILE_PROFILE AS
SELECT ROW_NUMBER() OVER (ORDER BY x.LINE_N, x.VALID_FROM) AS PROFILE_N, x.*
FROM (
  SELECT LINE_N, CUST_N, PGW_N, IFF(IS_M2M, 'iot', 'internet')::VARCHAR AS APN, 'IPv4'::VARCHAR AS PDP_TYPE,
         START_DATE AS VALID_FROM, COALESCE(IPV4V6_FROM, END_DATE) AS VALID_TO
  FROM W_MOBILE_LINE_IP WHERE IPV4V6_FROM IS NULL OR IPV4V6_FROM > START_DATE
  UNION ALL
  SELECT LINE_N, CUST_N, PGW_N, 'internet', 'IPv4v6', IPV4V6_FROM, END_DATE
  FROM W_MOBILE_LINE_IP WHERE IPV4V6_FROM IS NOT NULL
) x;

-- The gateways' pools: a private /10 each, public NAT addresses sized at
-- MOBILE_CGNAT_SUBSCRIBERS_PER_IPV4 active lines per address, and a /37 each for the IPv6
-- sessions (/37s 24 and 25 of 2001:db8::/32; the BNGs use 1-20). 198.18.0.0/15 is all taken
-- by the fixed network, so the mobile NAT's public side stands in at 240.0.0.0/4 (RFC 1112
-- class E, reserved and never assigned to an operator).
INSERT INTO W_IP_POOL (POOL_CODE, KIND, FAMILY, BNG_N, BASE_INT, SIZE, PREFIX_LEN, RANGE_TEXT, PURPOSE, IN_SERVICE_DATE, PGW_N)
WITH n AS (
  SELECT g.PGW_N, g.PGW_CODE, g.IN_SERVICE_DATE,
         COUNT_IF(COALESCE(ml.END_DATE, '9999-12-31') > (SELECT END_DATE FROM W_PARAM)) AS ACTIVE,
         CEIL(COUNT_IF(COALESCE(ml.END_DATE, '9999-12-31') > (SELECT END_DATE FROM W_PARAM))
              / (SELECT VALUE FROM REF_NETWORK_RULE WHERE RULE_CODE = 'MOBILE_CGNAT_SUBSCRIBERS_PER_IPV4'))::NUMBER(38,0) AS NAT_SIZE
  FROM W_PGW g JOIN W_MOBILE_LINE_IP ml ON ml.PGW_N = g.PGW_N GROUP BY 1, 2, 3
), o AS (
  SELECT n.*, (240 * 16777216 + SUM(n.NAT_SIZE) OVER (ORDER BY n.PGW_N ROWS UNBOUNDED PRECEDING) - n.NAT_SIZE)::NUMBER(38,0) AS NAT_BASE
  FROM n
)
SELECT 'MOVEL-PRIV-' || PGW_CODE, 'MOVEL_PRIVADO', 'IPv4', NULL, (10 * 16777216 + 64 * PGW_N * 65536)::NUMBER(38,0), 4194304, 10,
       SYN_IPV4(10 * 16777216 + 64 * PGW_N * 65536) || '/10',
       'Endereços privados (RFC 1918) das sessões de dados móveis no ' || PGW_CODE || ' (atribuídos por sessão)', IN_SERVICE_DATE, PGW_N
FROM o
UNION ALL
SELECT 'MOVEL-NAT-' || PGW_CODE, 'MOVEL_NAT_PUBLICO', 'IPv4', NULL, NAT_BASE, NAT_SIZE, NULL,
       SYN_IPV4(NAT_BASE) || ' - ' || SYN_IPV4(NAT_BASE + NAT_SIZE - 1),
       'Endereços públicos do CGNAT móvel do ' || PGW_CODE || ' (' || ROUND(ACTIVE / NAT_SIZE) || ' linhas ativas por endereço)', IN_SERVICE_DATE, PGW_N
FROM o
UNION ALL
SELECT 'MOVEL-IPV6-' || PGW_CODE, 'MOVEL_IPV6', 'IPv6', NULL, (23 + PGW_N) * 2048, 134217728, 37, SYN_IPV6((23 + PGW_N) * 2048, 0, 37),
       'Prefixos IPv6 /64 das sessões de dados móveis IPv4v6 do ' || PGW_CODE, IN_SERVICE_DATE, PGW_N
FROM o;

SELECT CASE
         WHEN (SELECT COUNT(*) FROM W_BB_LINE) <> (SELECT COUNT(*) FROM W_LINE_SITE WHERE LINE_TYPE = 'BROADBAND')
              OR (SELECT COUNT(*) FROM W_BB_LINE bl LEFT JOIN W_LINE_IP ip ON ip.LINE_N = bl.LINE_N AND ip.FAMILY = 'IPv4' AND ip.VALID_FROM = bl.START_DATE
                  WHERE ip.LINE_N IS NULL) > 0
           THEN 'CHECK FAILED (ip): a broadband line without an IPv4 address from its first day'
         -- One IPv4 address at a time: a CGNAT period ends the day the public address starts.
         WHEN (SELECT COUNT(*) FROM (SELECT LINE_N FROM W_LINE_IP WHERE FAMILY = 'IPv4' GROUP BY 1
                                     HAVING COUNT(*) > 2 OR (COUNT(*) = 2 AND MIN_BY(VALID_TO, VALID_FROM) <> MAX(VALID_FROM)))) > 0
              OR (SELECT COUNT(*) FROM W_LINE_IP WHERE VALID_TO < VALID_FROM) > 0
           THEN 'CHECK FAILED (ip): overlapping or empty address periods'
         -- An address has one holder at a time (a static one is reused only 90 days after it
         -- was released), inside its pool; NAT port blocks are not shared.
         WHEN (SELECT COUNT(*) FROM (SELECT VALID_FROM, LAG(VALID_TO) OVER (PARTITION BY FAMILY, ADDRESS ORDER BY VALID_FROM) AS PREV_TO,
                                            ROW_NUMBER() OVER (PARTITION BY FAMILY, ADDRESS ORDER BY VALID_FROM) AS RN FROM W_LINE_IP) x
               WHERE x.RN > 1 AND (x.PREV_TO IS NULL OR x.VALID_FROM < DATEADD(day, 90, x.PREV_TO))) > 0
              OR (SELECT COUNT(*) FROM W_BB_LINE bl LEFT JOIN W_STATIC_SLOT ss ON ss.LINE_N = bl.LINE_N WHERE bl.IS_STATIC AND ss.LINE_N IS NULL) > 0
              OR (SELECT COUNT(*) - COUNT(DISTINCT LINE_N) FROM W_STATIC_SLOT) > 0
              OR (SELECT COUNT(*) - COUNT(DISTINCT NAT_ADDRESS, PORT_FROM) FROM W_LINE_IP WHERE KIND = 'CGNAT') > 0
              OR (SELECT COUNT(*) FROM W_LINE_IP ip JOIN W_IP_POOL p ON p.POOL_CODE = ip.POOL_CODE
                  WHERE ip.FAMILY = 'IPv4' AND (ip.ADDR_INT < p.BASE_INT OR ip.ADDR_INT >= p.BASE_INT + p.SIZE - 1)) > 0
              OR (SELECT COUNT(*) FROM W_LINE_IP ip JOIN W_BB_LINE bl ON bl.LINE_N = ip.LINE_N JOIN W_IP_POOL p ON p.KIND = 'NAT_PUBLICO' AND p.BNG_N = bl.BNG_N
                  WHERE ip.KIND = 'CGNAT' AND FLOOR(bl.CGN_IDX / 128) >= p.SIZE) > 0
           THEN 'CHECK FAILED (ip): an address given twice, outside its pool, or a NAT port block shared'
         -- The pools fit their reserved ranges.
         WHEN (SELECT SUM(SIZE) FROM W_IP_POOL WHERE KIND = 'CGNAT') > 4194304 OR (SELECT SUM(SIZE) FROM W_IP_POOL WHERE KIND = 'NAT_PUBLICO') > 16384
              OR (SELECT MAX(V6_IDX) FROM W_BB_LINE) >= 524288 OR (SELECT MAX(BNG_N) FROM W_BNG) > 31
              OR (SELECT COUNT(*) FROM W_BNG) <> (SELECT COUNT(DISTINCT DISTRICT) FROM W_MUNI)
           THEN 'CHECK FAILED (ip): pools overflow their reserved ranges, or a district without a BNG'
         -- Dual-stack reaches about half the active lines by the end of the window (est.).
          WHEN (SELECT COUNT_IF(IPV6_FROM IS NOT NULL) / COUNT(*) FROM W_BB_LINE WHERE END_DATE IS NULL OR END_DATE > (SELECT END_DATE FROM W_PARAM))
               NOT BETWEEN 0.45 AND 0.55
            THEN 'CHECK FAILED (ip): dual-stack share of active lines off target'
          -- Mobile core: the targets it reads exist; every mobile line has one gateway and an
          -- unbroken run of profiles from its first day; M2M never on IPv4v6; the share of
          -- active lines on IPv4v6 within 2 pp of its targets at both ends of the window.
          WHEN (SELECT COUNT(DISTINCT PERIOD) FROM REF_USAGE_BENCHMARK, W_PARAM p WHERE METRIC = 'ipv6_capable_users_pct_vodafone_monthly' AND VALUE > 0
                  AND PERIOD BETWEEN TO_CHAR(p.START_DATE, 'YYYY-MM') AND TO_CHAR(DATEADD(month, 2, p.START_DATE), 'YYYY-MM')) <> 3
               OR (SELECT COUNT(*) FROM REF_NETWORK_RULE WHERE RULE_CODE IN ('MOBILE_IPV4V6_DEFAULT_PCT_END_2026', 'MOBILE_CGNAT_SUBSCRIBERS_PER_IPV4') AND VALUE > 0) <> 2
               OR (SELECT COUNT(*) FROM W_PGW) <> 2
            THEN 'CHECK FAILED (ip): mobile core without its gateways or calibration (REF_NETWORK_RULE, ipv6_capable_users_pct_vodafone_monthly for the first 3 months)'
          WHEN (SELECT COUNT(*) FROM W_MOBILE_LINE_IP) <> (SELECT COUNT(*) FROM W_LINE WHERE LINE_TYPE = 'MOBILE')
               OR (SELECT COUNT(*) FROM W_MOBILE_LINE_IP ml LEFT JOIN W_MOBILE_PROFILE p ON p.LINE_N = ml.LINE_N AND p.VALID_FROM = ml.START_DATE WHERE p.LINE_N IS NULL) > 0
               OR (SELECT COUNT(*) FROM (SELECT VALID_FROM, LAG(VALID_TO) OVER (PARTITION BY LINE_N ORDER BY VALID_FROM) AS PREV_TO,
                                                ROW_NUMBER() OVER (PARTITION BY LINE_N ORDER BY VALID_FROM) AS RN FROM W_MOBILE_PROFILE) x
                   WHERE x.RN > 1 AND (x.PREV_TO IS NULL OR x.PREV_TO <> x.VALID_FROM)) > 0
               OR (SELECT COUNT(*) FROM W_MOBILE_PROFILE WHERE VALID_TO <= VALID_FROM) > 0
               OR (SELECT COUNT(*) FROM W_MOBILE_LINE_IP WHERE IS_M2M AND IPV4V6_FROM IS NOT NULL) > 0
            THEN 'CHECK FAILED (ip): a mobile line without its gateway or with broken data-profile periods, or an M2M line on IPv4v6'
          WHEN (SELECT COALESCE(ABS(COUNT_IF(ml.IPV4V6_FROM <= p.END_DATE) / COUNT(*) * 100
                                    - (SELECT VALUE FROM REF_NETWORK_RULE WHERE RULE_CODE = 'MOBILE_IPV4V6_DEFAULT_PCT_END_2026')), 100)
                FROM W_MOBILE_LINE_IP ml CROSS JOIN W_PARAM p WHERE COALESCE(ml.END_DATE, '9999-12-31') > p.END_DATE) > 2
               OR (SELECT COALESCE(ABS(COUNT_IF(ml.IPV4V6_FROM <= p.START_DATE) / COUNT(*) * 100
                              - (SELECT AVG(VALUE) FROM REF_USAGE_BENCHMARK WHERE METRIC = 'ipv6_capable_users_pct_vodafone_monthly'
                                   AND PERIOD BETWEEN (SELECT TO_CHAR(START_DATE, 'YYYY-MM') FROM W_PARAM)
                                                  AND (SELECT TO_CHAR(DATEADD(month, 2, START_DATE), 'YYYY-MM') FROM W_PARAM))), 100)
                   FROM W_MOBILE_LINE_IP ml CROSS JOIN W_PARAM p WHERE ml.START_DATE <= p.START_DATE AND COALESCE(ml.END_DATE, '9999-12-31') > p.START_DATE) > 2
            THEN 'CHECK FAILED (ip): share of active mobile lines on IPv4v6 off its targets'
          -- The mobile NAT ranges sit inside 240.0.0.0/4 without overlapping each other.
          WHEN (SELECT COUNT(*) FROM W_IP_POOL WHERE KIND = 'MOVEL_NAT_PUBLICO') <> 2
               OR (SELECT COUNT(*) FROM W_IP_POOL WHERE KIND = 'MOVEL_NAT_PUBLICO' AND (BASE_INT < 240 * 16777216 OR BASE_INT + SIZE > 256 * 16777216 OR SIZE <= 0)) > 0
               OR (SELECT COUNT(*) FROM W_IP_POOL a JOIN W_IP_POOL b ON a.KIND = 'MOVEL_NAT_PUBLICO' AND b.KIND = 'MOVEL_NAT_PUBLICO' AND a.PGW_N < b.PGW_N
                   AND a.BASE_INT + a.SIZE > b.BASE_INT) > 0
            THEN 'CHECK FAILED (ip): the mobile NAT addresses outside 240.0.0.0/4 or overlapping'
          ELSE 'ip OK: ' || (SELECT COUNT(*) FROM W_BNG) || ' BNGs; IPv4 ' || (SELECT COUNT_IF(KIND = 'CGNAT') FROM W_LINE_IP) || ' CGNAT, '
               || (SELECT COUNT_IF(KIND = 'ESTATICO') FROM W_LINE_IP) || ' static, ' || (SELECT COUNT_IF(KIND = 'PUBLICO') FROM W_LINE_IP)
               || ' public on request; ' || (SELECT COUNT(DISTINCT NAT_ADDRESS) FROM W_LINE_IP) || ' NAT addresses; IPv6 on '
               || (SELECT ROUND(100 * COUNT_IF(IPV6_FROM <= (SELECT START_DATE FROM W_PARAM)) / COUNT(*), 1) FROM W_BB_LINE
                   WHERE START_DATE <= (SELECT START_DATE FROM W_PARAM) AND (END_DATE IS NULL OR END_DATE > (SELECT START_DATE FROM W_PARAM)))
               || '% of active lines at the start, '
               || (SELECT ROUND(100 * COUNT_IF(IPV6_FROM IS NOT NULL) / COUNT(*), 1) FROM W_BB_LINE
                   WHERE END_DATE IS NULL OR END_DATE > (SELECT END_DATE FROM W_PARAM)) || '% at the end; mobile: '
               || (SELECT COUNT(*) FROM W_MOBILE_PROFILE) || ' data profiles, IPv4v6 on '
               || (SELECT ROUND(100 * COUNT_IF(ml.IPV4V6_FROM <= p.START_DATE) / COUNT(*), 1) FROM W_MOBILE_LINE_IP ml CROSS JOIN W_PARAM p
                   WHERE ml.START_DATE <= p.START_DATE AND COALESCE(ml.END_DATE, '9999-12-31') > p.START_DATE) || '% of active lines at the start, '
               || (SELECT ROUND(100 * COUNT_IF(ml.IPV4V6_FROM <= p.END_DATE) / COUNT(*), 1) FROM W_MOBILE_LINE_IP ml CROSS JOIN W_PARAM p
                   WHERE COALESCE(ml.END_DATE, '9999-12-31') > p.END_DATE) || '% at the end; '
               || (SELECT SUM(SIZE) FROM W_IP_POOL WHERE KIND = 'MOVEL_NAT_PUBLICO') || ' mobile NAT addresses'
        END;
