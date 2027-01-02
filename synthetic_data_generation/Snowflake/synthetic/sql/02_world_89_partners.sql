-- =============================================================================
-- SnowTelco world model, part 8f: partners and settlement.
-- * External organisations: ANACOM, the national operators SnowTelco interconnects
--   with, network and equipment suppliers, handset brands, the courier, the
--   field-service contractors, one roaming partner per country, and the dealer
--   network (fictional companies).
-- * Dealers: authorised agents ("agentes autorizados") selling in each district
--   (channel 4) and door-to-door firms per region (channel 6), with their sales
--   agents. Commissions per order: a multiple of the monthly fee (est.), paid on a
--   monthly statement; clawed back if the customer leaves within 6 months
--   (100% within 90 days, 50% from 91 to 180 days).
-- * Roaming settlement per partner and month: outbound (our customers abroad, we pay
--   the visited network) and inbound (visitors on our network, their operator pays
--   us). Inside the EU/EEA at negotiated rates below the wholesale caps of
--   Reg. (EU) 2022/612; outside at negotiated rates (est., REF_ROAMING_PARTNER).
-- * National interconnect per operator and month: call termination at the EU
--   rates of Delegated Reg. (EU) 2021/654 (mobile EUR 0.002/min from 2024, fixed
--   EUR 0.0007/min), with DIGI ramping up from its launch on 4 Nov 2024.
-- Names of real organisations are public trade names; their registration numbers
-- are not reproduced. All volumes and amounts are synthetic.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Sales regions of the door-to-door firms.
CREATE OR REPLACE TABLE W_SALES_REGION_DISTRICT AS
SELECT r.column1 AS REGION, d.VALUE::VARCHAR AS DISTRICT
FROM (SELECT * FROM VALUES
        ('Norte', 'Viana do Castelo|Braga|Porto|Vila Real|Bragança'),
        ('Centro', 'Aveiro|Viseu|Guarda|Coimbra|Castelo Branco|Leiria'),
        ('Lisboa e Vale do Tejo', 'Lisboa|Setúbal|Santarém'),
        ('Alentejo e Algarve', 'Portalegre|Évora|Beja|Faro'),
        ('Madeira', 'Região Autónoma da Madeira'),
        ('Açores', 'Região Autónoma dos Açores')) r,
     TABLE(FLATTEN(SPLIT(r.column2, '|'))) d;

-- ----------------------------------------------------------------------------
-- Dealers. Sized from the orders they sell: an authorised agent sells ~45
-- contracts a month, a door-to-door firm ~120 (est.). Each has its seat in a
-- municipality of its district (agents) or region (door-to-door), weighted by
-- population.
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_DEALER AS
WITH nm AS (SELECT COUNT(*) AS N FROM W_MONTH),
dv AS (
  SELECT m.DISTRICT, COUNT_IF(o.SALES_CHANNEL = 4) AS N4, COUNT_IF(o.SALES_CHANNEL = 6) AS N6
  FROM W_ORDER o JOIN W_CUSTOMER c ON c.CUST_N = o.CUST_N JOIN W_MUNI m ON m.DICOFRE = c.DICOFRE
  WHERE o.SALES_CHANNEL IN (4, 6) GROUP BY 1
), sz AS (
  SELECT r.DISTRICT, r.REGION, COALESCE(dv.N4, 0) / (SELECT N FROM nm) AS N4_PM, COALESCE(dv.N6, 0) / (SELECT N FROM nm) AS N6_PM
  FROM W_SALES_REGION_DISTRICT r LEFT JOIN dv ON dv.DISTRICT = r.DISTRICT
), rsz AS (
  SELECT REGION, SUM(N6_PM) AS N6_PM FROM sz GROUP BY 1
), d AS (
  SELECT 'AGENTE'::VARCHAR AS KIND, sz.REGION, sz.DISTRICT, k.INDEX + 1 AS AREA_K,
         sz.N4_PM / GREATEST(1, ROUND(sz.N4_PM / 45)) AS SALES_PM
  FROM sz, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, GREATEST(1, ROUND(sz.N4_PM / 45))::INT))) k
  UNION ALL
  SELECT 'VENDA_DIRETA', rsz.REGION, NULL, k.INDEX + 1, rsz.N6_PM / GREATEST(1, ROUND(rsz.N6_PM / 120))
  FROM rsz, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, GREATEST(1, ROUND(rsz.N6_PM / 120))::INT))) k
), n AS (
  SELECT ROW_NUMBER() OVER (ORDER BY d.KIND, d.REGION, d.DISTRICT, d.AREA_K) AS DEALER_N, d.* FROM d
), mc AS (
  -- Cumulative population shares of the municipalities within each district and region.
  SELECT m.DICOFRE, m.MUNICIPALITY, m.DISTRICT, r.REGION,
         COALESCE(SUM(m.POPULATION_2021) OVER (PARTITION BY m.DISTRICT ORDER BY m.DICOFRE ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0)
           / SUM(m.POPULATION_2021) OVER (PARTITION BY m.DISTRICT) AS D_LO,
         SUM(m.POPULATION_2021) OVER (PARTITION BY m.DISTRICT ORDER BY m.DICOFRE ROWS UNBOUNDED PRECEDING)
           / SUM(m.POPULATION_2021) OVER (PARTITION BY m.DISTRICT) AS D_HI,
         COALESCE(SUM(m.POPULATION_2021) OVER (PARTITION BY r.REGION ORDER BY m.DICOFRE ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0)
           / SUM(m.POPULATION_2021) OVER (PARTITION BY r.REGION) AS R_LO,
         SUM(m.POPULATION_2021) OVER (PARTITION BY r.REGION ORDER BY m.DICOFRE ROWS UNBOUNDED PRECEDING)
           / SUM(m.POPULATION_2021) OVER (PARTITION BY r.REGION) AS R_HI
  FROM W_MUNI m JOIN W_SALES_REGION_DISTRICT r ON r.DISTRICT = m.DISTRICT
), seat AS (
  SELECT n.*, mc.DICOFRE, mc.MUNICIPALITY, COALESCE(n.DISTRICT, mc.DISTRICT) AS SEAT_DISTRICT
  FROM n JOIN mc ON IFF(n.KIND = 'AGENTE', mc.DISTRICT = n.DISTRICT, mc.REGION = n.REGION)
       AND SYN_U(n.DEALER_N, 'dseat') >= IFF(n.KIND = 'AGENTE', mc.D_LO, mc.R_LO)
       AND SYN_U(n.DEALER_N, 'dseat') < IFF(n.KIND = 'AGENTE', mc.D_HI, mc.R_HI)
), nm2 AS (
  SELECT s.*, s1.ITEM AS SURNAME1, IFF(s2.ITEM = s1.ITEM, s3.ITEM, s2.ITEM) AS SURNAME2
  FROM seat s
  JOIN W_PICK s1 ON s1.LIST = 'SURNAME' AND s1.B = SYN_B(820000000 + s.DEALER_N, 'dsn1')
  JOIN W_PICK s2 ON s2.LIST = 'SURNAME' AND s2.B = SYN_B(820000000 + s.DEALER_N, 'dsn2')
  JOIN W_PICK s3 ON s3.LIST = 'SURNAME' AND s3.B = SYN_B(820000000 + s.DEALER_N, 'dsn3')
)
SELECT x.DEALER_N, 1000 + x.DEALER_N AS ORG_N, x.KIND, x.REGION, x.DISTRICT, x.AREA_K, ROUND(x.SALES_PM, 1) AS SALES_PM,
       IFF(x.KIND = 'AGENTE', GREATEST(2, CEIL(x.SALES_PM / 15)), GREATEST(3, CEIL(x.SALES_PM / 10)))::INT AS N_SLOTS,
       x.DICOFRE, x.MUNICIPALITY, x.SEAT_DISTRICT,
       IFF(x.KIND = 'AGENTE',
           'Agente SnowTelco ' || x.MUNICIPALITY
             || IFF(COUNT(*) OVER (PARTITION BY x.KIND, x.DICOFRE) > 1, ' ' || ROW_NUMBER() OVER (PARTITION BY x.KIND, x.DICOFRE ORDER BY x.DEALER_N), ''),
           'Vendas diretas SnowTelco - ' || x.REGION
             || IFF(COUNT(*) OVER (PARTITION BY x.KIND, x.REGION) > 1, ' ' || x.AREA_K, '')) AS NAME,
       CASE WHEN x.KIND = 'VENDA_DIRETA' AND MOD(x.DEALER_N, 2) = 0 THEN x.SURNAME1 || ' & ' || x.SURNAME2 || ' - Vendas Diretas, Lda.'
            WHEN x.KIND = 'VENDA_DIRETA' THEN x.SURNAME1 || ' Marketing Direto ' || x.MUNICIPALITY || ', Unipessoal Lda.'
            WHEN MOD(x.DEALER_N, 3) = 0 THEN x.SURNAME1 || ' & ' || x.SURNAME2 || ' - Comunicações, Lda.'
            WHEN MOD(x.DEALER_N, 3) = 1 THEN x.SURNAME1 || ' Telecom ' || x.MUNICIPALITY || ', Unipessoal Lda.'
            ELSE x.SURNAME1 || ', ' || x.SURNAME2 || ' & Filhos - Telecomunicações, Lda.' END::VARCHAR AS LEGAL_NAME,
       -- NIPC: odd slots of the 5xxxxxxx range (customers hold the even ones), so a dealer
       -- never shares a customer's NIPC.
       SYN_NIF('5' || LPAD(SYN_SLOT(2 * (ROW_NUMBER() OVER (ORDER BY x.DEALER_N) - 1) + 1, 10000000)::VARCHAR, 7, '0')) AS NIPC,
       GREATEST('2008-01-03'::DATE, DATEADD(day, -365 - FLOOR(SYN_U(x.DEALER_N, 'dsince') * 4000)::INT, (SELECT START_DATE FROM W_PARAM))) AS SINCE_DATE
FROM nm2 x;

-- Sales agents. Each dealer has a number of sales positions; when an agent leaves,
-- the next one starts the following day. Door-to-door agents stay ~9 months on
-- average, shop agents ~2.5 years (est.).
CREATE OR REPLACE TABLE W_SALES_AGENT AS
WITH slots AS (
  SELECT d.DEALER_N, d.ORG_N, d.KIND, d.SINCE_DATE, k.INDEX + 1 AS SLOT
  FROM W_DEALER d, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, d.N_SLOTS))) k
), gen AS (
  SELECT s.*, g.INDEX AS GEN,
         GREATEST(60, ROUND(-LN(1 - SYN_U2(s.ORG_N * 100 + s.SLOT, g.INDEX, 'agten')) * IFF(s.KIND = 'VENDA_DIRETA', 270, 900)))::INT AS TENURE,
         GREATEST(s.SINCE_DATE, DATEADD(day, -60 - FLOOR(SYN_U2(s.ORG_N, s.SLOT, 'ag0') * IFF(s.KIND = 'VENDA_DIRETA', 270, 900))::INT,
                                        (SELECT START_DATE FROM W_PARAM))) AS START0
  FROM slots s, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, 20))) g
), c AS (
  SELECT g.*, SUM(g.TENURE) OVER (PARTITION BY g.ORG_N, g.SLOT ORDER BY g.GEN ROWS UNBOUNDED PRECEDING) - g.TENURE AS OFFS FROM gen g
), a AS (
  SELECT c.DEALER_N, c.ORG_N, c.KIND, c.SLOT, c.GEN, DATEADD(day, c.OFFS, c.START0) AS START_DATE,
         DATEADD(day, c.OFFS + c.TENURE - 1, c.START0) AS END_RAW
  FROM c
  WHERE DATEADD(day, c.OFFS, c.START0) <= (SELECT END_DATE FROM W_PARAM)
    AND DATEADD(day, c.OFFS + c.TENURE - 1, c.START0) >= DATEADD(day, -45, (SELECT START_DATE FROM W_PARAM))
)
SELECT ROW_NUMBER() OVER (ORDER BY a.ORG_N, a.SLOT, a.GEN) AS AGENT_N, a.DEALER_N, a.ORG_N, a.KIND, a.SLOT, a.GEN, a.START_DATE,
       IFF(a.END_RAW >= (SELECT END_DATE FROM W_PARAM), NULL, a.END_RAW) AS END_DATE,
       IFF(SYN_U(a.ORG_N * 10000 + a.SLOT * 100 + a.GEN, 'aggen') < 0.55, 'F', 'M')::VARCHAR AS GENDER,
       DATEADD(day, -FLOOR(SYN_U(a.ORG_N * 10000 + a.SLOT * 100 + a.GEN, 'agborn') * 14600)::INT, '2004-01-01'::DATE) AS BIRTH_DATE
FROM a;

-- Names from the national frequency lists (birth decade clamped to the lists' range).
CREATE OR REPLACE TABLE W_SALES_AGENT_NAME AS
WITH d AS (SELECT MIN(BIRTH_DECADE) AS LO, MAX(BIRTH_DECADE) AS HI FROM REF_FIRST_NAME),
t AS (SELECT w.*, LEAST(d.HI, GREATEST(d.LO, FLOOR(YEAR(w.BIRTH_DATE) / 10) * 10)) AS DEC_KEY, 810000000 + w.AGENT_N AS NAME_KEY FROM W_SALES_AGENT w, d)
SELECT t.AGENT_N, g1.ITEM AS GIVEN1, s1.ITEM AS FAMILY_MOTHER, s2.ITEM AS FAMILY_FATHER
FROM t
JOIN W_PICK g1 ON g1.LIST = 'FN_' || t.GENDER || '_' || t.DEC_KEY AND g1.B = SYN_B(t.NAME_KEY, 'given1')
JOIN W_PICK s1 ON s1.LIST = 'SURNAME' AND s1.B = SYN_B(t.NAME_KEY, 'mother')
JOIN W_PICK s2 ON s2.LIST = 'SURNAME' AND s2.B = SYN_B(t.NAME_KEY, 'father');

-- ----------------------------------------------------------------------------
-- Roaming partners: one operator per country. Inside the EU/EEA the negotiated
-- rate is a share of the wholesale cap; partners with more of our traffic give
-- deeper data discounts (est.). Rates are reciprocal (same both ways).
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_ROAM_PARTNER AS
WITH p AS (
  SELECT 100 + ROW_NUMBER() OVER (ORDER BY c.ISO2) AS ORG_N, c.ISO2, c.COUNTRY, c.EU_ROAM_LIKE_AT_HOME AS IS_EU,
         c.INBOUND_WEIGHT, c.OUTBOUND_WEIGHT, rp.OPERATOR, rp.NON_EU_DATA_EUR_GB, rp.NON_EU_VOICE_EUR_MIN, rp.NON_EU_SMS_EUR
  FROM REF_ROAMING_COUNTRY c JOIN REF_ROAMING_PARTNER rp ON rp.ISO2 = c.ISO2
)
SELECT p.*,
       -- Ukraine settles at the EU caps from 1 Jan 2026 (EU-Ukraine roaming agreement; MEO, NOS and
       -- Vodafone put it in roam like at home that day, roaming_zones.csv).
       IFF(p.IS_EU OR p.ISO2 = 'UA', ROUND(0.75 - 0.40 * LEAST(1, p.OUTBOUND_WEIGHT / 10) + 0.05 * SYN_U(p.ORG_N, 'iotd'), 3), NULL) AS DATA_CAP_FACTOR,
       IFF(p.IS_EU OR p.ISO2 = 'UA', ROUND(0.80 + 0.20 * SYN_U(p.ORG_N, 'iotv'), 3), NULL) AS VOICE_SMS_CAP_FACTOR,
       IFF(p.ISO2 = 'UA', '2026-01-01'::DATE, NULL) AS EU_CAPS_FROM,
       DATEADD(day, FLOOR(SYN_U(p.ORG_N, 'rsince') * IFF(p.IS_EU, 700, 2500))::INT, '2008-01-03'::DATE) AS SINCE_DATE
FROM p;

-- ----------------------------------------------------------------------------
-- All external organisations, with the agreement SnowTelco has with each.
-- ORG_N blocks: 1 regulator, 2-9 national operators, 11-29 suppliers and courier,
-- 30-99 handset brands, 100-199 roaming partners, 200-299 field-service
-- contractors, 1000+ dealers.
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_EXT_ORG AS
WITH sup AS (
  SELECT column1 AS ORG_N, column2 AS ORG_KIND, column3 AS NAME, column4 AS COUNTRY_ISO2, column5 AS SUPPLIES, column6::DATE AS SINCE_DATE
  FROM VALUES
    (11, 'FORNECEDOR_REDE', 'Ericsson', 'SE', 'Rede de acesso rádio 4G/5G (Norte, Centro e ilhas)', '2007-06-01'),
    (12, 'FORNECEDOR_REDE', 'Nokia', 'FI', 'Rede de acesso rádio 4G/5G (Lisboa e Sul) e OLT Nokia ISAM FX-16', '2007-06-01'),
    (13, 'FORNECEDOR_REDE', 'Huawei', 'CN', 'OLT Huawei MA5800-X17, routers de fibra e ADSL, telemóveis', '2012-03-01'),
    (14, 'FORNECEDOR_EQUIPAMENTO', 'ZTE', 'CN', 'Routers de fibra e ADSL', '2014-05-01'),
    (15, 'FORNECEDOR_EQUIPAMENTO', 'Kaonmedia', 'KR', 'Boxes de TV', '2016-09-01'),
    (16, 'FORNECEDOR_EQUIPAMENTO', 'Thales', 'FR', 'Cartões SIM e perfis eSIM', '2008-01-03'),
    (20, 'LOGISTICA', 'CTT Expresso', 'PT', 'Entrega ao domicílio de equipamentos e cartões SIM', '2010-01-04')
), brands AS (
  SELECT BRAND, DATEADD(month, -3, MIN(LAUNCH_DATE)) AS SINCE_DATE FROM REF_HANDSET
  WHERE BRAND NOT IN (SELECT NAME FROM sup) GROUP BY 1
), o AS (
  SELECT 1 AS ORG_N, 'REGULADOR'::VARCHAR AS ORG_KIND, 'ANACOM'::VARCHAR AS NAME, 'Autoridade Nacional de Comunicações'::VARCHAR AS LEGAL_NAME,
         'PT'::VARCHAR AS COUNTRY_ISO2, NULL::VARCHAR AS NIPC, 'Regulador das comunicações eletrónicas'::VARCHAR AS SUPPLIES,
         '2005-01-02'::DATE AS SINCE_DATE, NULL::VARCHAR AS REF_KEY, NULL::VARCHAR AS DICOFRE,
         NULL::VARCHAR AS AGREEMENT_TYPE, NULL::VARCHAR AS AGREEMENT_NAME
  UNION ALL
  SELECT 1 + ROW_NUMBER() OVER (ORDER BY k.MOBILE_SHARE_4Q2025 DESC), 'OPERADOR_NACIONAL', k.OPERATOR, SPLIT_PART(k.LEGAL_NAME, ' (', 1), 'PT', NULL,
         IFF(k.FIXED_BROADBAND_SHARE_4Q2025 IS NULL, 'Interligação móvel', 'Interligação fixa e móvel'),
         GREATEST('2005-01-02'::DATE, k.COMMERCIAL_LAUNCH_DATE), k.OPERATOR, NULL,
         'INTERLIGACAO', 'Contrato de interligação com ' || k.OPERATOR
  FROM REF_COMPETITOR k
  UNION ALL
  SELECT s.ORG_N, s.ORG_KIND, s.NAME, IFF(s.ORG_N = 20, 'CTT Expresso - Serviços Postais e Logística, S.A.', s.NAME), s.COUNTRY_ISO2, NULL,
         s.SUPPLIES, s.SINCE_DATE, s.NAME, NULL,
         IFF(s.ORG_KIND = 'LOGISTICA', 'PRESTACAO_SERVICOS', 'FORNECIMENTO'),
         IFF(s.ORG_KIND = 'LOGISTICA', 'Contrato de prestação de serviços de entrega - ', 'Acordo-quadro de fornecimento - ') || s.NAME
  FROM sup s
  UNION ALL
  SELECT 29 + ROW_NUMBER() OVER (ORDER BY b.BRAND), 'FABRICANTE_TERMINAIS', b.BRAND, b.BRAND, NULL, NULL, 'Telemóveis', b.SINCE_DATE, b.BRAND, NULL,
         'FORNECIMENTO', 'Acordo-quadro de fornecimento de terminais - ' || b.BRAND
  FROM brands b
  UNION ALL
  SELECT p.ORG_N, 'OPERADOR_ROAMING', p.OPERATOR, p.OPERATOR, p.ISO2, NULL, 'Roaming internacional (' || p.COUNTRY || ')', p.SINCE_DATE, p.ISO2, NULL,
         'ROAMING', 'Acordo de roaming internacional (GSMA AA.12) - ' || p.OPERATOR
  FROM W_ROAM_PARTNER p
  UNION ALL
  SELECT 200 + w.CONTRACTOR_N, 'INSTALADOR', w.NAME, w.NAME, 'PT', SYN_NIF(w.NIPC_BASE), 'Instalação e reparação (' || REPLACE(w.DISTRICTS, '|', ', ') || ')',
         DATEADD(day, -30, MIN(t.HIRE_DATE)), w.CONTRACTOR_N::VARCHAR, NULL,
         'PRESTACAO_SERVICOS', 'Contrato de prestação de serviços técnicos - ' || w.NAME
  FROM W_CONTRACTOR w JOIN W_TECHNICIAN t ON t.CONTRACTOR_N = w.CONTRACTOR_N
  GROUP BY w.CONTRACTOR_N, w.NAME, w.NIPC_BASE, w.DISTRICTS
  UNION ALL
  SELECT d.ORG_N, IFF(d.KIND = 'AGENTE', 'AGENTE_AUTORIZADO', 'VENDA_DIRETA'), d.NAME, d.LEGAL_NAME, 'PT', d.NIPC,
         IFF(d.KIND = 'AGENTE', 'Venda em loja de agente (' || d.DISTRICT || ')', 'Venda porta a porta (' || d.REGION || ')'),
         d.SINCE_DATE, d.DEALER_N::VARCHAR, d.DICOFRE,
         'AGENCIA', 'Contrato de agência - ' || d.LEGAL_NAME
  FROM W_DEALER d
)
SELECT * FROM o;

-- ----------------------------------------------------------------------------
-- Sales by dealers: each agent-channel order goes to a dealer of the customer's
-- district, each door-to-door order to a firm of the customer's region, and then
-- to one of that dealer's agents working on the order date.
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_ORDER_SALE AS
WITH o AS (
  SELECT o.ORDER_N, o.CUST_N, o.ORDER_TYPE, o.SALES_CHANNEL, o.OFFER_CODE, o.ORDER_DATE, o.COMPLETED_DATE, m.DISTRICT, r.REGION
  FROM W_ORDER o JOIN W_CUSTOMER c ON c.CUST_N = o.CUST_N JOIN W_MUNI m ON m.DICOFRE = c.DICOFRE
  JOIN W_SALES_REGION_DISTRICT r ON r.DISTRICT = m.DISTRICT
  WHERE o.SALES_CHANNEL IN (4, 6)
), dd AS (
  SELECT d.DEALER_N, d.ORG_N, d.KIND, IFF(d.KIND = 'AGENTE', d.DISTRICT, d.REGION) AS AREA,
         ROW_NUMBER() OVER (PARTITION BY d.KIND, IFF(d.KIND = 'AGENTE', d.DISTRICT, d.REGION) ORDER BY d.DEALER_N) AS IDX,
         COUNT(*) OVER (PARTITION BY d.KIND, IFF(d.KIND = 'AGENTE', d.DISTRICT, d.REGION)) AS N
  FROM W_DEALER d
), od AS (
  SELECT o.*, dd.DEALER_N, dd.ORG_N
  FROM o JOIN dd ON dd.KIND = IFF(o.SALES_CHANNEL = 4, 'AGENTE', 'VENDA_DIRETA')
       AND dd.AREA = IFF(o.SALES_CHANNEL = 4, o.DISTRICT, o.REGION)
       AND dd.IDX = 1 + MOD(ABS(HASH(o.ORDER_N, 'dealer')), dd.N)
), oa AS (
  SELECT od.*, a.AGENT_N,
         ROW_NUMBER() OVER (PARTITION BY od.ORDER_N ORDER BY a.AGENT_N) AS AIDX, COUNT(*) OVER (PARTITION BY od.ORDER_N) AS NA
  FROM od JOIN W_SALES_AGENT a ON a.ORG_N = od.ORG_N AND od.ORDER_DATE BETWEEN a.START_DATE AND COALESCE(a.END_DATE, '9999-12-31')
)
SELECT ORDER_N, CUST_N, ORDER_TYPE, SALES_CHANNEL, OFFER_CODE, ORDER_DATE, COMPLETED_DATE, DISTRICT, REGION, DEALER_N, ORG_N, AGENT_N
FROM oa WHERE AIDX = 1 + MOD(ABS(HASH(ORDER_N, 'agent')), NA);

-- Commissions (est.): prepaid activation EUR 5; postpaid mobile 2x the monthly fee;
-- fibre-only and fibre + mobile 2.5x; TV bundles (3P-5P) 3x; door-to-door firms +10%.
CREATE OR REPLACE TABLE W_COMMISSION AS
WITH s AS (
  SELECT os.*, f.OFFER_TYPE, p.MONTHLY_NET_EUR, d.KIND AS DEALER_KIND, cl.CHURN_DATE
  FROM W_ORDER_SALE os
  JOIN W_DEALER d ON d.DEALER_N = os.DEALER_N
  JOIN CAT_OFFER f ON f.OFFER_CODE = os.OFFER_CODE
  LEFT JOIN CAT_PRICE p ON p.OFFER_CODE = os.OFFER_CODE AND os.ORDER_DATE BETWEEN p.VALID_FROM AND COALESCE(p.VALID_TO, '9999-12-31')
  LEFT JOIN W_CUST_LIFE cl ON cl.CUST_N = os.CUST_N
  WHERE os.COMPLETED_DATE <= (SELECT END_DATE FROM W_PARAM)
), c AS (
  SELECT s.*,
         CASE WHEN s.OFFER_TYPE = 'MOBILE_PREPAID' THEN 'COM_PRE' WHEN s.OFFER_TYPE LIKE 'MOBILE%' THEN 'COM_MOV'
              WHEN s.OFFER_TYPE IN ('1P', '2P') THEN 'COM_FIBRA' WHEN s.OFFER_TYPE = 'ADDON' THEN 'COM_ADICAO' ELSE 'COM_CONV' END AS PLAN_CODE,
         ROUND(IFF(s.OFFER_TYPE = 'MOBILE_PREPAID', 5,
                   COALESCE(s.MONTHLY_NET_EUR, 0) * CASE WHEN s.OFFER_TYPE LIKE 'MOBILE%' THEN 2.0 WHEN s.OFFER_TYPE IN ('1P', '2P') THEN 2.5
                                                        WHEN s.OFFER_TYPE = 'ADDON' THEN 1.0 ELSE 3.0 END)
               * IFF(s.DEALER_KIND = 'VENDA_DIRETA', 1.10, 1.0), 2) AS AMOUNT,
         IFF(s.CHURN_DATE <= (SELECT END_DATE FROM W_PARAM), DATEDIFF(day, s.COMPLETED_DATE, s.CHURN_DATE), NULL) AS DAYS_TO_CHURN
  FROM s
), k AS (
  SELECT c.*, CASE WHEN c.DAYS_TO_CHURN BETWEEN 0 AND 90 THEN 1.0 WHEN c.DAYS_TO_CHURN BETWEEN 91 AND 180 THEN 0.5 ELSE 0 END AS CLAWBACK_PCT
  FROM c
)
SELECT ROW_NUMBER() OVER (ORDER BY k.COMPLETED_DATE, k.ORDER_N) AS COMMISSION_N, k.ORDER_N, k.CUST_N, k.DEALER_N, k.ORG_N, k.AGENT_N,
       k.SALES_CHANNEL, k.OFFER_CODE, k.OFFER_TYPE, k.PLAN_CODE, k.MONTHLY_NET_EUR, k.AMOUNT, k.ORDER_DATE,
       k.COMPLETED_DATE AS EARNED_DATE, DATE_TRUNC(month, k.COMPLETED_DATE)::DATE AS EARNED_MONTH,
       k.CLAWBACK_PCT, ROUND(k.AMOUNT * k.CLAWBACK_PCT, 2) AS CLAWBACK_AMOUNT, IFF(k.CLAWBACK_PCT > 0, k.CHURN_DATE, NULL) AS CLAWBACK_DATE
FROM k;

-- Monthly commission statement per dealer: commissions earned in the month less the
-- clawbacks of customers who left in the month, plus VAT at the dealer's rate.
-- Issued on the 10th of the next month and paid 30 days later.
CREATE OR REPLACE TABLE W_COMMISSION_STATEMENT AS
WITH mv AS (
  SELECT DEALER_N, EARNED_MONTH AS MONTH_START, SUM(AMOUNT) AS GROSS, 0 AS CLAWBACK, COUNT(*) AS N_SALES, 0 AS N_CLAWBACKS
  FROM W_COMMISSION GROUP BY 1, 2
  UNION ALL
  SELECT DEALER_N, DATE_TRUNC(month, CLAWBACK_DATE)::DATE, 0, SUM(CLAWBACK_AMOUNT), 0, COUNT(*)
  FROM W_COMMISSION WHERE CLAWBACK_AMOUNT > 0 GROUP BY 1, 2
), t AS (
  SELECT DEALER_N, MONTH_START, SUM(GROSS) AS GROSS, SUM(CLAWBACK) AS CLAWBACK, SUM(N_SALES) AS N_SALES, SUM(N_CLAWBACKS) AS N_CLAWBACKS
  FROM mv GROUP BY 1, 2
)
SELECT ROW_NUMBER() OVER (ORDER BY t.MONTH_START, t.DEALER_N) AS STATEMENT_N, t.DEALER_N, d.ORG_N, t.MONTH_START, t.N_SALES, t.N_CLAWBACKS,
       ROUND(t.GROSS, 2) AS GROSS_EUR, ROUND(t.CLAWBACK, 2) AS CLAWBACK_EUR, ROUND(t.GROSS, 2) - ROUND(t.CLAWBACK, 2) AS NET_EUR,
       ROUND((ROUND(t.GROSS, 2) - ROUND(t.CLAWBACK, 2)) * m.VAT_RATE, 2) AS VAT_EUR, m.VAT_RATE,
       DATEADD(day, 9, DATEADD(month, 1, t.MONTH_START)) AS STATEMENT_DATE,
       IFF(DATEADD(day, 39, DATEADD(month, 1, t.MONTH_START)) <= (SELECT END_DATE FROM W_PARAM), DATEADD(day, 39, DATEADD(month, 1, t.MONTH_START)), NULL) AS PAID_DATE
FROM t
JOIN W_DEALER d ON d.DEALER_N = t.DEALER_N
JOIN W_MUNI m ON m.DICOFRE = d.DICOFRE
WHERE DATEADD(day, 9, DATEADD(month, 1, t.MONTH_START)) <= (SELECT END_DATE FROM W_PARAM);

-- ----------------------------------------------------------------------------
-- Roaming volumes per partner country and month.
-- Outbound: the trip from W_USAGE_MONTH (3-12 days of the month abroad, 4-13 in July,
-- 5-16 in August, 8-25 for frequent roamers). Under roam like at home a traveller uses ~115%
-- of their usual daily data and ~70% of their voice (est.); outside it, what was rated each
-- day (W_ROAM_DAY: ~25% turn data on, mostly on the day pass; calls made and received; SMS).
-- Inbound: visitors' traffic on our sites (as in the cell KPIs, reduced while a site
-- was down), split by country on days without generated visitor rows; ~0.3 SMS per
-- visitor-site-day (est.).
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_ROAM_OUT_MONTH AS
WITH u AS (
  -- Under roam like at home (SnowTelco zone 1 on the trip: the EU/EEA, the UK, Ukraine from
  -- 2026) usage abroad is the trip's share of the month (W_USAGE_MONTH.ROAM_DAYS): data ~15%
  -- above the home rate (no home Wi-Fi; as in W_USAGE_DAY), voice ~70%, SMS ~80% (est.). Outside it, the trip
  -- days as rated (W_ROAM_DAY: data only for those who turn it on, calls made and received, SMS).
  SELECT u.ROAM_COUNTRY AS ISO2, u.MONTH_START, u.MONTH_IDX, u.LINE_N, COALESCE(u.DATA_MB, 0) AS DATA_MB, u.EU_DATA_MB, COALESCE(u.VOICE_MIN, 0) AS VOICE_MIN,
         COALESCE(u.SMS_COUNT, 0) AS SMS_COUNT, z.VOICE_ZONE = 'Z1' AS IS_RLAH,
         u.ROAM_DAYS / (mo.DAYS_IN_MONTH * u.ACTIVE_FRACTION) AS TRIP_SHARE
  FROM W_USAGE_MONTH u
  JOIN W_MONTH mo ON mo.MONTH_START = u.MONTH_START
  JOIN CAT_ROAM_ZONE_COUNTRY z ON z.ISO2 = u.ROAM_COUNTRY AND u.ROAM_FROM BETWEEN z.VALID_FROM AND COALESCE(z.VALID_TO, '9999-12-31')
  WHERE u.ROAM_COUNTRY IS NOT NULL
), rd AS (
  SELECT LINE_N, MONTH_START, SUM((DATA_MB)::NUMBER(38,12))::FLOAT AS MB, SUM((VOICE_OUT_MIN + VOICE_IN_MIN)::NUMBER(38,12))::FLOAT AS VOICE_MIN, SUM((SMS)::NUMBER(38,12))::FLOAT AS SMS FROM W_ROAM_DAY GROUP BY 1, 2
)
SELECT u.ISO2, u.MONTH_START, COUNT(*) AS ROAMERS,
       -- under roam like at home, the data used in the EU/EEA as the usage layer records it
       -- (after any stop at the fair-use limit, 02_world_60)
       SUM((IFF(u.IS_RLAH, COALESCE(u.EU_DATA_MB, u.DATA_MB * LEAST(1, u.TRIP_SHARE * 1.15)), COALESCE(rd.MB, 0)))::NUMBER(38,12))::FLOAT / 1024 AS DATA_GB,
       SUM((IFF(u.IS_RLAH, u.VOICE_MIN * u.TRIP_SHARE * 0.7, COALESCE(rd.VOICE_MIN, 0)))::NUMBER(38,12))::FLOAT AS VOICE_MIN,
       SUM((IFF(u.IS_RLAH, u.SMS_COUNT * u.TRIP_SHARE * 0.8, COALESCE(rd.SMS, 0)))::NUMBER(38,12))::FLOAT AS SMS
FROM u LEFT JOIN rd ON rd.LINE_N = u.LINE_N AND rd.MONTH_START = u.MONTH_START
GROUP BY 1, 2;

CREATE OR REPLACE TABLE W_ROAM_IN_MONTH AS
WITH w AS (
  SELECT ISO2, INBOUND_WEIGHT / (SUM((INBOUND_WEIGHT)::NUMBER(38,12)) OVER ())::FLOAT AS SHARE FROM REF_ROAMING_COUNTRY WHERE INBOUND_WEIGHT > 0
), other_days AS (
  SELECT DATE_TRUNC(month, r.D)::DATE AS MONTH_START, SUM((r.VISITORS)::NUMBER(38,12))::FLOAT AS VISITORS,
         SUM((r.DATA_MB * (1 - COALESCE(dd.DOWN_MIN, 0) / 1440))::NUMBER(38,12))::FLOAT AS DATA_MB, SUM((r.VOICE_MIN * (1 - COALESCE(dd.DOWN_MIN, 0) / 1440))::NUMBER(38,12))::FLOAT AS VOICE_MIN
  FROM W_ROAM_IN_SITE_DAY r LEFT JOIN W_SITE_DOWN_DAY dd ON dd.SITE_N = r.SITE_N AND dd.D = r.D
  WHERE NOT r.IS_SAMPLED GROUP BY 1
), x AS (
  SELECT i.COUNTRY_ISO2 AS ISO2, DATE_TRUNC(month, i.D)::DATE AS MONTH_START, SUM((i.VISITORS)::NUMBER(38,12))::FLOAT AS VISITORS,
         SUM((i.DATA_MB * (1 - COALESCE(dd.DOWN_MIN, 0) / 1440))::NUMBER(38,12))::FLOAT AS DATA_MB, SUM((i.VOICE_MIN * (1 - COALESCE(dd.DOWN_MIN, 0) / 1440))::NUMBER(38,12))::FLOAT AS VOICE_MIN
  FROM W_INBOUND_ROAMING i LEFT JOIN W_SITE_DOWN_DAY dd ON dd.SITE_N = i.SITE_N AND dd.D = i.D
  WHERE i.D BETWEEN (SELECT START_DATE FROM W_PARAM) AND (SELECT END_DATE FROM W_PARAM)
  GROUP BY 1, 2
  UNION ALL
  SELECT w.ISO2, o.MONTH_START, o.VISITORS * w.SHARE, o.DATA_MB * w.SHARE, o.VOICE_MIN * w.SHARE FROM other_days o CROSS JOIN w
)
SELECT ISO2, MONTH_START, SUM((VISITORS)::NUMBER(38,12))::FLOAT AS VISITOR_DAYS, SUM((DATA_MB)::NUMBER(38,12))::FLOAT / 1024 AS DATA_GB, SUM((VOICE_MIN)::NUMBER(38,12))::FLOAT AS VOICE_MIN, SUM((VISITORS)::NUMBER(38,12))::FLOAT * 0.3 AS SMS
FROM x GROUP BY 1, 2;

-- ----------------------------------------------------------------------------
-- Settlement lines per partner, month, direction and service. A month is invoiced
-- 25 days after its end for roaming (via the data clearing house) and 15 days after
-- for interconnect; months not yet invoiced at the end of the window are left out.
-- Interconnect minutes from our subscribers' voice usage (est., as in the event
-- model): 52% of mobile minutes are outgoing, 75% of them to national mobiles (70%
-- of those off-net) and 18% to fixed lines (85% off-net); 55% of fixed-line minutes
-- are outgoing, 38% to mobiles and 55% to fixed lines. 62% of the calls our mobiles
-- receive and 70% of those our fixed lines receive come from other national networks.
-- Mobile market shares are ANACOM's for 4Q2025, with DIGI growing from 0.3% in Nov
-- 2024 by ~0.23 points a month (3.3% in Dec 2025) and the others giving up share in
-- proportion; fixed shares (fixed broadband, 4Q2025) are held constant.
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_SETTLEMENT_LINE AS
WITH caps AS (
  SELECT mo.MONTH_START,
         MAX(IFF(r.RATE_CODE = 'EU_ROAM_DATA', r.RATE_EUR, NULL)) AS CAP_DATA, MAX(IFF(r.RATE_CODE = 'EU_ROAM_VOICE', r.RATE_EUR, NULL)) AS CAP_VOICE,
         MAX(IFF(r.RATE_CODE = 'EU_ROAM_SMS', r.RATE_EUR, NULL)) AS CAP_SMS, MAX(IFF(r.RATE_CODE = 'EU_MTR', r.RATE_EUR, NULL)) AS MTR,
         MAX(IFF(r.RATE_CODE = 'EU_FTR', r.RATE_EUR, NULL)) AS FTR
  FROM W_MONTH mo JOIN REF_WHOLESALE_RATE r ON mo.MONTH_START BETWEEN r.VALID_FROM AND COALESCE(r.VALID_TO, '9999-12-31')
  GROUP BY 1
), sv AS (
  SELECT column1 AS SERVICE, column2 AS UNIT FROM VALUES ('DADOS', 'GB'), ('VOZ', 'min'), ('SMS', 'SMS')
), vol AS (
  SELECT ISO2, MONTH_START, 'A_PAGAR' AS DIRECTION, DATA_GB, VOICE_MIN, SMS FROM W_ROAM_OUT_MONTH
  UNION ALL
  SELECT ISO2, MONTH_START, 'A_RECEBER', DATA_GB, VOICE_MIN, SMS FROM W_ROAM_IN_MONTH
), roam AS (
  SELECT p.ORG_N, 'ROAMING'::VARCHAR AS KIND, v.MONTH_START, v.DIRECTION::VARCHAR AS DIRECTION, sv.SERVICE::VARCHAR AS SERVICE, sv.UNIT::VARCHAR AS UNIT,
         ROUND(CASE sv.SERVICE WHEN 'DADOS' THEN v.DATA_GB WHEN 'VOZ' THEN v.VOICE_MIN ELSE v.SMS END, IFF(sv.SERVICE = 'DADOS', 3, 0)) AS VOLUME,
         ROUND(IFF(p.IS_EU OR v.MONTH_START >= p.EU_CAPS_FROM,
                   CASE sv.SERVICE WHEN 'DADOS' THEN c.CAP_DATA * p.DATA_CAP_FACTOR WHEN 'VOZ' THEN c.CAP_VOICE * p.VOICE_SMS_CAP_FACTOR
                                   ELSE c.CAP_SMS * p.VOICE_SMS_CAP_FACTOR END,
                   CASE sv.SERVICE WHEN 'DADOS' THEN p.NON_EU_DATA_EUR_GB WHEN 'VOZ' THEN p.NON_EU_VOICE_EUR_MIN ELSE p.NON_EU_SMS_EUR END), 5) AS RATE_EUR,
         IFF(p.IS_EU OR v.MONTH_START >= p.EU_CAPS_FROM, CASE sv.SERVICE WHEN 'DADOS' THEN c.CAP_DATA WHEN 'VOZ' THEN c.CAP_VOICE ELSE c.CAP_SMS END, NULL) AS CAP_EUR,
         IFF(p.IS_EU OR v.MONTH_START >= p.EU_CAPS_FROM, CASE sv.SERVICE WHEN 'DADOS' THEN 'EU_ROAM_DATA' WHEN 'VOZ' THEN 'EU_ROAM_VOICE' ELSE 'EU_ROAM_SMS' END, 'IOT_NEGOCIADO')::VARCHAR AS RATE_CODE
  FROM vol v
  JOIN W_ROAM_PARTNER p ON p.ISO2 = v.ISO2
  JOIN caps c ON c.MONTH_START = v.MONTH_START
  CROSS JOIN sv
), digi AS (
  SELECT MONTH_START, IFF(MONTH_START < '2024-11-01', 0, 0.3 + 3.0 * DATEDIFF(month, '2024-11-01', MONTH_START) / 13) AS DIGI_PCT FROM W_MONTH
), shares AS (
  -- DIGI (incl. NOWO) only appears from its launch; before it, the fixed shares are renormalised without it.
  SELECT g.MONTH_START, e.ORG_N, k.OPERATOR,
         IFF(k.OPERATOR = 'DIGI', g.DIGI_PCT, k.MOBILE_SHARE_4Q2025 * (100 - g.DIGI_PCT) / (100 - 3.3)) / 100 AS MOBILE_SHARE,
         COALESCE(IFF(k.OPERATOR = 'DIGI' AND g.DIGI_PCT = 0, 0, k.FIXED_BROADBAND_SHARE_4Q2025), 0)
           / (SUM((COALESCE(IFF(k.OPERATOR = 'DIGI' AND g.DIGI_PCT = 0, 0, k.FIXED_BROADBAND_SHARE_4Q2025), 0))::NUMBER(38,12)) OVER (PARTITION BY g.MONTH_START))::FLOAT AS FIXED_SHARE
  FROM digi g CROSS JOIN REF_COMPETITOR k
  JOIN W_EXT_ORG e ON e.ORG_KIND = 'OPERADOR_NACIONAL' AND e.REF_KEY = k.OPERATOR
), vm AS (
  SELECT MONTH_START, SUM((IFF(LINE_TYPE = 'MOBILE', VOICE_MIN, 0))::NUMBER(38,12))::FLOAT AS MOB_MIN, SUM((IFF(LINE_TYPE = 'FIXED_VOICE', VOICE_MIN, 0))::NUMBER(38,12))::FLOAT AS FIX_MIN
  FROM W_USAGE_MONTH GROUP BY 1
), flows AS (
  SELECT MONTH_START,
         MOB_MIN * 0.52 * 0.75 * 0.70 + FIX_MIN * 0.55 * 0.38 * 0.70 AS OUT_TO_MOBILE,
         MOB_MIN * 0.52 * 0.18 * 0.85 + FIX_MIN * 0.55 * 0.55 * 0.85 AS OUT_TO_FIXED,
         MOB_MIN * 0.48 * 0.62 AS IN_TO_MOBILE,
         FIX_MIN * 0.45 * 0.70 AS IN_TO_FIXED
  FROM vm
), fl AS (
  SELECT column1 AS FLOW, column2 AS DIRECTION, column3 AS SERVICE FROM VALUES
    ('OUT_MOB', 'A_PAGAR', 'TERMINACAO_MOVEL'), ('OUT_FIX', 'A_PAGAR', 'TERMINACAO_FIXA'),
    ('IN_MOB', 'A_RECEBER', 'TERMINACAO_MOVEL'), ('IN_FIX', 'A_RECEBER', 'TERMINACAO_FIXA')
), ic AS (
  SELECT s.ORG_N, 'INTERLIGACAO'::VARCHAR AS KIND, f.MONTH_START, fl.DIRECTION::VARCHAR, fl.SERVICE::VARCHAR, 'min'::VARCHAR,
         ROUND(CASE fl.FLOW WHEN 'OUT_MOB' THEN f.OUT_TO_MOBILE * s.MOBILE_SHARE WHEN 'OUT_FIX' THEN f.OUT_TO_FIXED * s.FIXED_SHARE
                            WHEN 'IN_MOB' THEN f.IN_TO_MOBILE * s.MOBILE_SHARE
                            ELSE f.IN_TO_FIXED * (0.5 * s.MOBILE_SHARE + 0.5 * s.FIXED_SHARE) END) AS VOLUME,
         IFF(fl.SERVICE = 'TERMINACAO_MOVEL', c.MTR, c.FTR) AS RATE_EUR, IFF(fl.SERVICE = 'TERMINACAO_MOVEL', c.MTR, c.FTR) AS CAP_EUR,
         IFF(fl.SERVICE = 'TERMINACAO_MOVEL', 'EU_MTR', 'EU_FTR')::VARCHAR AS RATE_CODE
  FROM flows f
  JOIN shares s ON s.MONTH_START = f.MONTH_START
  JOIN caps c ON c.MONTH_START = f.MONTH_START
  CROSS JOIN fl
), l AS (
  SELECT * FROM roam UNION ALL SELECT * FROM ic
)
SELECT ROW_NUMBER() OVER (ORDER BY l.MONTH_START, l.KIND, l.ORG_N, l.DIRECTION, l.SERVICE) AS LINE_N, l.*, ROUND(l.VOLUME * l.RATE_EUR, 2) AS AMOUNT_EUR
FROM l
WHERE l.VOLUME > 0
  AND DATEADD(day, IFF(l.KIND = 'ROAMING', 25, 15), LAST_DAY(l.MONTH_START)) <= (SELECT END_DATE FROM W_PARAM);

-- One settlement per partner and month: what each side owes, settled net. Payment is
-- due 30 days after the invoice; most partners pay a few days early, some late
-- (more often the African partners, est.).
CREATE OR REPLACE TABLE W_SETTLEMENT AS
WITH t AS (
  SELECT ORG_N, KIND, MONTH_START, SUM((IFF(DIRECTION = 'A_RECEBER', AMOUNT_EUR, 0))::NUMBER(38,12))::FLOAT AS RECEIVABLE_EUR,
         SUM((IFF(DIRECTION = 'A_PAGAR', AMOUNT_EUR, 0))::NUMBER(38,12))::FLOAT AS PAYABLE_EUR, COUNT(*) AS N_LINES
  FROM W_SETTLEMENT_LINE GROUP BY 1, 2, 3
), d AS (
  SELECT t.*, DATEADD(day, IFF(t.KIND = 'ROAMING', 25, 15), LAST_DAY(t.MONTH_START)) AS INVOICE_DATE,
         DATEADD(day, 30 + IFF(t.KIND = 'ROAMING', 25, 15), LAST_DAY(t.MONTH_START)) AS DUE_DATE,
         SYN_U2(t.ORG_N, DATEDIFF(month, '2020-01-01', t.MONTH_START), 'late') < IFF(p.ISO2 IN ('AO', 'MZ', 'CV'), 0.30, 0.06) AS IS_LATE,
         SYN_U2(t.ORG_N, DATEDIFF(month, '2020-01-01', t.MONTH_START), 'payd') AS U_PAY
  FROM t LEFT JOIN W_ROAM_PARTNER p ON p.ORG_N = t.ORG_N
), x AS (
  SELECT d.*, DATEADD(day, IFF(d.IS_LATE, 5 + FLOOR(40 * d.U_PAY), -FLOOR(4 * d.U_PAY))::INT, d.DUE_DATE) AS PAY_RAW FROM d
)
SELECT ROW_NUMBER() OVER (ORDER BY x.MONTH_START, x.KIND, x.ORG_N) AS SETTLEMENT_N, x.ORG_N, x.KIND, x.MONTH_START, x.N_LINES,
       ROUND(x.RECEIVABLE_EUR, 2) AS RECEIVABLE_EUR, ROUND(x.PAYABLE_EUR, 2) AS PAYABLE_EUR,
       ROUND(x.RECEIVABLE_EUR, 2) - ROUND(x.PAYABLE_EUR, 2) AS NET_EUR,
       x.INVOICE_DATE, x.DUE_DATE,
       IFF(x.PAY_RAW <= (SELECT END_DATE FROM W_PARAM), x.PAY_RAW, NULL) AS PAID_DATE,
       CASE WHEN x.PAY_RAW <= (SELECT END_DATE FROM W_PARAM) THEN 'LIQUIDADO'
            WHEN x.DUE_DATE < (SELECT END_DATE FROM W_PARAM) THEN 'EM_ATRASO' ELSE 'FATURADO' END::VARCHAR AS STATUS
FROM x;

CREATE OR REPLACE TABLE W_SETTLEMENT_LINE AS
SELECT l.*, s.SETTLEMENT_N
FROM W_SETTLEMENT_LINE l JOIN W_SETTLEMENT s ON s.ORG_N = l.ORG_N AND s.KIND = l.KIND AND s.MONTH_START = l.MONTH_START;

-- ----------------------------------------------------------------------------
-- Checks.
-- ----------------------------------------------------------------------------
WITH chk AS (
  SELECT
    (SELECT COUNT(*) FROM W_SETTLEMENT_LINE WHERE CAP_EUR IS NOT NULL AND RATE_EUR > CAP_EUR) AS ABOVE_CAP,
    (SELECT COUNT(*) FROM W_ORDER o LEFT JOIN W_COMMISSION c ON c.ORDER_N = o.ORDER_N
      WHERE o.SALES_CHANNEL IN (4, 6) AND o.COMPLETED_DATE <= (SELECT END_DATE FROM W_PARAM) AND c.ORDER_N IS NULL) AS NO_COMMISSION,
    (SELECT COUNT(*) FROM W_COMMISSION c JOIN W_SALES_AGENT a ON a.AGENT_N = c.AGENT_N
      WHERE c.ORDER_DATE NOT BETWEEN a.START_DATE AND COALESCE(a.END_DATE, '9999-12-31') OR a.ORG_N <> c.ORG_N) AS AGENT_MISMATCH,
    (SELECT COUNT(*) FROM W_SETTLEMENT_LINE l JOIN W_EXT_ORG e ON e.ORG_N = l.ORG_N
      WHERE e.REF_KEY = 'DIGI' AND e.ORG_KIND = 'OPERADOR_NACIONAL' AND l.MONTH_START < '2024-11-01') AS DIGI_BEFORE_LAUNCH,
    (SELECT COUNT(*) - COUNT(DISTINCT LEGAL_NAME) FROM W_DEALER) AS DUP_DEALER_NAMES,
    (SELECT COUNT(*) - COUNT(DISTINCT ORG_N) FROM W_EXT_ORG) AS DUP_ORGS,
    (SELECT COUNT(DISTINCT m.DISTRICT) FROM W_MUNI m LEFT JOIN W_SALES_REGION_DISTRICT r ON r.DISTRICT = m.DISTRICT WHERE r.DISTRICT IS NULL) AS UNMAPPED_DISTRICTS,
    (SELECT COUNT(*) FROM W_SETTLEMENT_LINE WHERE SETTLEMENT_N IS NULL) AS ORPHAN_LINES
)
SELECT IFF(ABOVE_CAP + NO_COMMISSION + AGENT_MISMATCH + DIGI_BEFORE_LAUNCH + DUP_DEALER_NAMES + DUP_ORGS + UNMAPPED_DISTRICTS + ORPHAN_LINES > 0,
           'CHECK FAILED (partners): rates above cap ' || ABOVE_CAP || ', orders without commission ' || NO_COMMISSION
             || ', agent mismatches ' || AGENT_MISMATCH || ', DIGI before launch ' || DIGI_BEFORE_LAUNCH || ', duplicate dealer names ' || DUP_DEALER_NAMES
             || ', duplicate orgs ' || DUP_ORGS || ', unmapped districts ' || UNMAPPED_DISTRICTS || ', orphan lines ' || ORPHAN_LINES,
           'partners OK: ' || (SELECT COUNT(*) FROM W_EXT_ORG) || ' organisations; ' || (SELECT COUNT_IF(KIND = 'AGENTE') FROM W_DEALER) || ' agents and '
             || (SELECT COUNT_IF(KIND = 'VENDA_DIRETA') FROM W_DEALER) || ' door-to-door firms with '
             || (SELECT COUNT_IF(END_DATE IS NULL) FROM W_SALES_AGENT) || ' sales agents now (' || (SELECT COUNT(*) FROM W_SALES_AGENT) || ' over the window); '
             || (SELECT COUNT(*) FROM W_COMMISSION) || ' commissions (EUR ' || (SELECT ROUND(SUM(AMOUNT) / 1e6, 2) FROM W_COMMISSION) || 'M, clawed back '
             || (SELECT ROUND(100 * SUM(CLAWBACK_AMOUNT) / SUM(AMOUNT), 1) FROM W_COMMISSION) || '%); 2025 roaming receivable/payable EUR '
             || (SELECT ROUND(SUM(RECEIVABLE_EUR) / 1e6, 2) || 'M/' || ROUND(SUM(PAYABLE_EUR) / 1e6, 2) || 'M' FROM W_SETTLEMENT WHERE KIND = 'ROAMING' AND YEAR(MONTH_START) = 2025)
             || ', interconnect EUR ' || (SELECT ROUND(SUM(RECEIVABLE_EUR) / 1e6, 2) || 'M/' || ROUND(SUM(PAYABLE_EUR) / 1e6, 2) || 'M' FROM W_SETTLEMENT WHERE KIND = 'INTERLIGACAO' AND YEAR(MONTH_START) = 2025)
             || '; ' || (SELECT COUNT(*) FROM W_SETTLEMENT) || ' settlements (' || (SELECT COUNT_IF(STATUS = 'EM_ATRASO') FROM W_SETTLEMENT) || ' overdue)')
FROM chk;
