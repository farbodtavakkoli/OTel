-- =============================================================================
-- Semantic layer: one capex plan (SV_NETWORK_PLAN)
-- With one network budget, what comes first across the plans SID holds: the 2027 spectrum renewal
-- (2ua_spectrum.sql), resilience by value (2m_resilience.sql), the radio capacity plan (2d_capex.sql), the
-- backhaul widenings (2ub_backhaul.sql) and the radio sites' energy (2ue_energy.sql)? Their units do not
-- compare: a hardening keeps customer-hours in service, the capacity plan ranks its sites by the revenue
-- around them (a ranking weight, never euros of value), spectrum and backhaul are fees and energy a bill. So
-- each plan keeps its own order, by its own measure, and the plans meet in one order only through the value of
-- a customer-hour kept in service, which SID does not record: the outage credits imply what one is worth to
-- them (Lei 16/2022, art. 129.º), and three hypothetical values show how the order moves.
--   CAPEX_PLAN_INFO       the assumptions, one per row: what each is, its value, unit and source. SID has no
--                         value for a customer-hour, nor the cost of the hardware to widen a link or of an
--                         energy fix. Since data release V5 it holds a budget for each capacity and backhaul
--                         upgrade project (PROJECT), but an estimate with no published source, which this
--                         plan does not take as a cost: the results are break-evens.
--   FCT_CAPEX_PLAN_ITEM   one row per item of each plan: the spectrum decisions that change a fee, the
--                         hardenings the curve's largest budget reaches in the resilience plan's order, the
--                         upgrades the latest capacity review ordered that were still to do at the end of the
--                         data (those already live are spent: CAPEX_PLAN_INFO counts them), the backhaul links
--                         to widen and the sites drawing more energy than their peers: what each costs once and
--                         a year, keeps in service and avoids in credits, its rank in its plan, its break-even,
--                         and what it needs from another plan.
--   FCT_CAPEX_PLAN_CURVE  each budget (in the resilience curve's steps) and value of a customer-hour: the
--                         hardenings that pay back within the payback term at that value, best value first
--                         as far as the budget goes (the value of a customer-hour times the term decides what
--                         is funded), what they keep in service, and what is left of the budget: the most a
--                         capacity upgrade still to do, or a link's widening hardware, could cost to fit in it,
--                         each as if it alone took what is left.
-- The order: first what needs no capex and loses nothing (handing back 900 MHz, which no cell uses); then the
-- hardenings that pay back at the value of a customer-hour; what is left is the room for the capacity upgrades
-- still to do, the backhaul hardware and the energy fixes, which SID cannot cost from a verified source. Handing back 2600 MHz saves a
-- fee but congests sectors, which SID gives no value: it is shown as the fee saved per congested sector-day, both
-- a year (each sector's extra days since its 2600 MHz went live, as a share of those days, over a year; the
-- scenarios of 2ua count them over those days only). The plans are coupled: an upgrade adds a 2100 MHz carrier
-- at a site without one and a 2600 MHz carrier at a site with it, as every upgrade in the data did, so handing
-- 2600 MHz back takes the capacity of the upgrades on it; an upgrade at a site whose link is to be widened needs
-- the link. A site's backup counts once: an extra battery's customer-hours are resilience's, and the site's
-- energy item counts only its excess energy, though drawing less would also make its batteries last longer.
-- Fees and energy are operating costs, shown a year beside the capex and never added to it: SID has no cost of
-- capital to capitalise them. The customers around a site are a proxy, the residents of its H3 cell, as 2d and
-- 2m count them.
-- Graded against its sources plan by plan (each plan's own check grades the source against the answer key),
-- and the spectrum fees against the answer key.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- CAPEX_PLAN_INFO: the assumptions of the capex plan, one per row.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.CAPEX_PLAN_INFO (
    ASSUMPTION_ORDER NUMBER(2,0)  NOT NULL COMMENT 'Order to show them in',
    ASSUMPTION_CODE  VARCHAR      NOT NULL COMMENT 'Code, e.g. CH_VALUE_CREDITS',
    ASSUMPTION       VARCHAR      NOT NULL COMMENT 'What is assumed',
    VALUE            NUMBER(16,6) COMMENT 'Its value; NULL where no source was verified, and the results are then break-evens or shown over labelled values',
    UNIT             VARCHAR      COMMENT 'Unit of the value',
    SOURCE           VARCHAR      NOT NULL COMMENT 'Where the value comes from (SID or one of its rules), or why there is none',
    IS_ESTIMATE      BOOLEAN      COMMENT 'TRUE for an estimate, a scenario, a hypothetical value or a rule SID cannot confirm, FALSE for a value measured or set in SID; NULL with no value',
    CONSTRAINT PK_CAPEX_PLAN_INFO PRIMARY KEY (ASSUMPTION_CODE) RELY
) COMMENT = 'One capex plan: its assumptions, with their values and sources; a customer-hour, a capacity upgrade, a link''s widening hardware and an energy fix have no value'
AS
WITH res AS (
    SELECT * FROM SID_ANALYTICS.SEMANTIC.RESILIENCE_INFO
), cr AS (
    -- the outage credits a customer-hour kept avoids: the plant's credits per customer-hour lost, one rate for every hardening
    SELECT SUM(KEPT_CREDITS_EUR_YEAR) / NULLIF(SUM(KEPT_CUSTOMER_HOURS_YEAR), 0) AS V
    FROM SID_ANALYTICS.SEMANTIC.FCT_RESILIENCE_ASSET WHERE VALUE_RANK IS NOT NULL
), curve AS (
    SELECT MIN(BUDGET_EUR) AS STEP, MAX(BUDGET_EUR) AS TOP FROM SID_ANALYTICS.SEMANTIC.FCT_RESILIENCE_CURVE
), cap AS (
    -- the latest review's upgrades: those live by the end of the data are spent, the plan counts the others
    SELECT ANY_VALUE(p.QUARTER_LABEL) AS Q, MAX(p.PLANNED_UPGRADES) AS N, ANY_VALUE(cal.DATA_END) AS DATA_END,
           COUNT_IF(p.IS_IN_PLAN AND p.GO_LIVE_DATE <= cal.DATA_END) AS LIVE,
           COUNT_IF(p.IS_IN_PLAN AND (p.GO_LIVE_DATE IS NULL OR p.GO_LIVE_DATE > cal.DATA_END)) AS TO_DO
    FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_PRIORITY p
    CROSS JOIN (SELECT MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH) cal
    WHERE p.IS_LATEST_QUARTER
), bh AS (
    SELECT COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_NOWCAST WHERE STATUS IN ('Já encomendado', 'Ampliar', 'Provável')
), up AS (
    -- every capacity upgrade in the data, against the 2100 MHz its site had when it went live
    SELECT COUNT_IF(u.BAND = 'B1') AS B1, COUNT_IF(u.BAND = 'B1' AND b1.FIRST_ON >= u.ON_AIR) AS B1_FIRST,
           COUNT_IF(u.BAND = 'B7') AS B7, COUNT_IF(u.BAND = 'B7' AND b1.FIRST_ON < u.ON_AIR) AS B7_AFTER_B1
    FROM (SELECT SITE_ID, BAND, MIN(ON_AIR_DATE) AS ON_AIR FROM SID_ANALYTICS.SEMANTIC.DIM_CELL
          WHERE IS_CAPACITY_UPGRADE AND BAND IN ('B1', 'B7') GROUP BY 1, 2) u
    LEFT JOIN (SELECT SITE_ID, MIN(ON_AIR_DATE) AS FIRST_ON FROM SID_ANALYTICS.SEMANTIC.DIM_CELL WHERE BAND = 'B1' GROUP BY 1) b1 ON b1.SITE_ID = u.SITE_ID
)
SELECT 1, 'CH_VALUE', 'Valor de uma hora-cliente mantida em serviço', NULL, 'EUR por hora-cliente',
       'Sem fonte verificada: o SID só regista os créditos que uma falha custa. A ordem entre os planos mostra-se sobre o valor que os créditos implicam e três valores hipotéticos', NULL
UNION ALL
SELECT 2, 'CH_VALUE_CREDITS', 'Valor que os créditos implicam: os créditos por indisponibilidade que uma hora-cliente mantida evita', ROUND(cr.V, 6), 'EUR por hora-cliente',
       'Créditos dos cortes de cabo a dividir pelas horas-cliente que custaram (FCT_RESILIENCE_ASSET; Lei 16/2022, art. 129.º)', FALSE FROM cr
UNION ALL
SELECT 3, 'CH_VALUE_HYPOTHETICAL_1', 'Valor hipotético de uma hora-cliente', 0.5, 'EUR por hora-cliente',
       'Valor hipotético, para mostrar como muda a ordem: não é uma estimativa', TRUE
UNION ALL
SELECT 4, 'CH_VALUE_HYPOTHETICAL_2', 'Valor hipotético de uma hora-cliente', 2, 'EUR por hora-cliente',
       'Valor hipotético, para mostrar como muda a ordem: não é uma estimativa', TRUE
UNION ALL
SELECT 5, 'CH_VALUE_HYPOTHETICAL_3', 'Valor hipotético de uma hora-cliente', 10, 'EUR por hora-cliente',
       'Valor hipotético, para mostrar como muda a ordem: não é uma estimativa', TRUE
UNION ALL
SELECT 6, 'PAYBACK_YEARS', 'Prazo em que um reforço se deve pagar (retorno simples, sem desconto)', 10, 'anos',
       'Escolha desta análise: o SID não tem a vida útil de uma bateria nem de um cabo enterrado. O que se financia depende do valor da hora-cliente vezes o prazo: 2 EUR em 5 anos é o mesmo que 1 EUR em 10', TRUE
UNION ALL
SELECT 7, 'DISCOUNT_RATE', 'Taxa de desconto', NULL, '% ao ano',
       'Sem fonte verificada: o SID não tem o custo de capital. O retorno é simples, e as taxas e a energia ficam por ano, ao lado do capex', NULL
UNION ALL
SELECT 8, 'BATTERY_EUR_SITE', 'Quatro horas mais de bateria num site', res.BATTERY_EUR_SITE, 'EUR por site',
       'Estimativa da resiliência (RESILIENCE_INFO), a substituir pelo custo da equipa de rede', TRUE FROM res
UNION ALL
SELECT 9, 'BURY_DISTRIBUTION_EUR_M', 'Enterrar um cabo de distribuição', res.BURY_DISTRIBUTION_EUR_M, 'EUR por metro',
       'Estimativa da resiliência (RESILIENCE_INFO)', TRUE FROM res
UNION ALL
SELECT 10, 'BURY_FEEDER_EUR_M', 'Enterrar um cabo de alimentação', res.BURY_FEEDER_EUR_M, 'EUR por metro',
       'Estimativa da resiliência (RESILIENCE_INFO)', TRUE FROM res
UNION ALL
SELECT 11, 'CAPACITY_UPGRADE_EUR', 'Custo de uma ampliação de capacidade (uma nova portadora nos setores do site)', NULL, 'EUR por ampliação',
       'Sem fonte verificada: o SID não tem o custo. Mostra-se, para cada orçamento, o custo de equilíbrio (FCT_CAPEX_PLAN_CURVE)', NULL
UNION ALL
SELECT 12, 'BACKHAUL_HARDWARE_EUR', 'Equipamento para ampliar um feixe hertziano', NULL, 'EUR por feixe',
       'Sem fonte verificada: o SID tem a taxa da ANACOM de cada feixe, não o equipamento. Mostra-se, para cada orçamento, o custo de equilíbrio', NULL
UNION ALL
SELECT 13, 'ENERGY_FIX_EUR', 'Custo de tirar a energia a mais de um site (desligar camadas nas horas calmas)', NULL, 'EUR por site',
       'Sem fonte verificada: o SID não tem o custo. Mostra-se o custo que o excesso paga no prazo de retorno', NULL
UNION ALL
SELECT 14, 'CONGESTED_SECTOR_DAY_EUR', 'Custo de um setor-dia acima de 80% de carga', NULL, 'EUR por setor-dia',
       'Sem fonte verificada: o SID não dá valor à congestão. Mostra-se a taxa que devolver 2600 MHz poupa por setor-dia congestionado a mais', NULL
UNION ALL
SELECT 15, 'CAPACITY_UPGRADES_ORDERED', 'Ampliações de capacidade que a revisão do último trimestre completo encomendou', cap.N, 'ampliações',
       'FCT_SITE_PRIORITY (' || cap.Q || ', PLANNED_UPGRADES): as encomendadas, não uma recontagem da regra', FALSE FROM cap
UNION ALL
SELECT 16, 'CAPACITY_UPGRADES_LIVE', 'Delas, as que já estavam em serviço no fim dos dados: estão pagas e ficam fora do plano', cap.LIVE, 'ampliações',
       'FCT_SITE_PRIORITY.GO_LIVE_DATE até ' || TO_VARCHAR(cap.DATA_END, 'YYYY-MM-DD'), FALSE FROM cap
UNION ALL
SELECT 17, 'CAPACITY_UPGRADES', 'Ampliações de capacidade por fazer: as encomendadas que ainda não estavam em serviço; o plano, o orçamento e o custo de equilíbrio contam só estas', cap.TO_DO, 'ampliações',
       'FCT_SITE_PRIORITY (' || cap.Q || '): encomendadas sem entrada em serviço até ' || TO_VARCHAR(cap.DATA_END, 'YYYY-MM-DD'), FALSE FROM cap
UNION ALL
SELECT 18, 'BACKHAUL_WIDENINGS', 'Feixes a ampliar: já encomendados, a ampliar e prováveis', bh.N, 'feixes',
       'FCT_BACKHAUL_NOWCAST.STATUS no trimestre em que os dados acabam; o que cada um acrescenta à taxa vem do SID', FALSE FROM bh
UNION ALL
SELECT 19, 'BUDGET_STEP', 'Passo do orçamento na curva', curve.STEP, 'EUR', 'Os orçamentos da curva da resiliência (FCT_RESILIENCE_CURVE)', FALSE FROM curve
UNION ALL
SELECT 20, 'BUDGET_MAX', 'Maior orçamento da curva: os reforços do plano são os que ele alcança pela ordem da resiliência', curve.TOP, 'EUR',
       'FCT_RESILIENCE_CURVE; enterrar os outros cabos aéreos custaria muito mais e fica de fora', FALSE FROM curve
UNION ALL
SELECT 21, 'CARRIER_RULE', 'Uma ampliação acrescenta 2100 MHz (B1) a um site sem ele, e 2600 MHz (B7) a um site que já o tem', NULL, NULL,
       'Como todas as ampliações dos dados (DIM_CELL): ' || up.B1_FIRST || ' das ' || up.B1 || ' em 2100 MHz foram para um site sem ele, '
         || up.B7_AFTER_B1 || ' das ' || up.B7 || ' em 2600 MHz para um site que já tinha 2100 MHz', TRUE FROM up
UNION ALL
SELECT 22, 'REVENUE_AT_RISK_RULE', 'A receita em risco da capacidade é um peso para ordenar os sites, não receita perdida: nunca se soma a euros', NULL, NULL,
       'Regra de 2d_capex.sql: a receita dos clientes da célula H3 do site no trimestre, vezes a parte dos dias em que esteve congestionado', TRUE
UNION ALL
SELECT 23, 'BACKUP_ONCE', 'A bateria de um site conta só na resiliência; a energia conta só a energia a mais, sem horas mantidas', NULL, NULL,
       'Regra: as horas que uma bateria a mais mantém no ar não se contam duas vezes, ainda que gastar menos energia também faça as baterias durar mais', TRUE
UNION ALL
SELECT 24, 'OPEX_RULE', 'As taxas do espectro e dos feixes e a energia são custos de exploração: mostram-se por ano, ao lado do capex, nunca somados a ele', NULL, NULL,
       'Regra: sem o custo de capital no SID não há como capitalizá-los', TRUE;

-- -----------------------------------------------------------------------------
-- FCT_CAPEX_PLAN_ITEM: one row per item of each plan, ranked within its plan by the plan's own measure.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CAPEX_PLAN_ITEM (
    ITEM_ID                      VARCHAR      NOT NULL COMMENT 'The item: its plan''s code and the asset, e.g. ESP-2600-20, RES-LIS091, CAP-LIS091, BH-LIS091, ENE-LIS091',
    PLAN_ORDER                   NUMBER(1,0)  NOT NULL COMMENT 'Order to show the plans in: 1 Espectro, 2 Resiliência, 3 Capacidade rádio, 4 Backhaul, 5 Energia',
    SOURCE_PLAN                  VARCHAR      NOT NULL COMMENT 'Espectro (FCT_SPECTRUM_BAND, FCT_SPECTRUM_SCENARIO), Resiliência (FCT_RESILIENCE_ASSET), Capacidade rádio (FCT_SITE_PRIORITY), Backhaul (FCT_BACKHAUL_NOWCAST) or Energia (FCT_SITE_ENERGY)',
    ACTION                       VARCHAR      NOT NULL COMMENT 'What it does, e.g. Devolver 900 MHz, Reforçar baterias, Enterrar cabo de distribuição, Ampliar capacidade, Ampliar feixe hertziano, Reduzir consumo',
    ITEM                         VARCHAR      NOT NULL COMMENT 'Its asset: a site or cable code, or a band',
    SITE_ID                      NUMBER(38,0) COMMENT 'Radio site (DIM_SITE); NULL for a cable or a band',
    ASSET_ID                     NUMBER(38,0) COMMENT 'Resilience asset (FCT_RESILIENCE_ASSET: a cable or a site); NULL in the other plans',
    LICENCE_ITEM_ID              NUMBER(38,0) COMMENT 'Right of use of frequencies (FCT_SPECTRUM_BAND); NULL in the other plans',
    LINK_ID                      NUMBER(38,0) COMMENT 'Backhaul link (FCT_BACKHAUL_NOWCAST); NULL in the other plans',
    DISTRICT                     VARCHAR      COMMENT 'District; NULL for a band',
    STATUS                       VARCHAR      COMMENT 'Its status in its own plan: Devolver or Ver os cenários (spectrum), Encomendada (a capacity upgrade still to do; those already live are spent and not items), Já encomendado, Ampliar or Provável (a link), Rever consumo or Vigiar (energy); NULL for a hardening',
    CAPEX_EUR                    NUMBER(14,2) COMMENT 'What it costs once, EUR: a hardening''s estimate (CAPEX_PLAN_INFO), 0 for a spectrum decision; NULL where SID has no cost (a capacity upgrade, a link''s widening hardware, an energy fix)',
    OPEX_CHANGE_EUR_YEAR         NUMBER(14,2) COMMENT 'What it changes in the fees and energy SID records SnowTelco paying, EUR a year: negative a saving (a fee handed back, the energy above its peers), positive a cost (a widened link''s fee); 0 for a hardening; NULL for a capacity upgrade (SID does not record it)',
    CUSTOMER_HOURS_KEPT_YEAR     FLOAT        NOT NULL COMMENT 'Customer-hours a year it keeps in service: a hardening''s; 0 for every other item, so a site''s backup counts once',
    CREDITS_AVOIDED_EUR_YEAR     NUMBER(12,2) NOT NULL COMMENT 'Outage credits a year it avoids (a hardening); 0 for the others',
    REVENUE_AT_RISK_EUR          NUMBER(14,2) COMMENT 'A capacity upgrade''s ranking weight: the quarter''s revenue around the site times the share of its days it was congested (2d_capex.sql). Not revenue lost: never add it to euros. NULL in the other plans',
    CONGESTED_SECTOR_DAYS_ADDED  NUMBER(8,1)  COMMENT 'A spectrum decision''s sector-days a year over 80% load it adds: each 2600 MHz sector''s extra days since its 2600 MHz went live, as a share of those days, over a year; NULL in the other plans',
    VALUE_EUR_YEAR               NUMBER(14,2) COMMENT 'The euros a year SID can see: fees and energy saved less fees added, plus credits avoided. It leaves out what SID gives no value (congestion, a customer-hour beyond its credits); NULL for a capacity upgrade',
    RANK_MEASURE                 FLOAT        COMMENT 'The plan''s own measure its rank follows (RANK_MEASURE_UNIT); NULL for a spectrum decision that congests nothing',
    RANK_MEASURE_UNIT            VARCHAR      NOT NULL COMMENT 'What the measure is, and which comes first',
    PLAN_RANK                    NUMBER(9,0)  NOT NULL COMMENT 'Rank within its plan by that measure, 1 first',
    CUMULATIVE_CAPEX_EUR         NUMBER(14,2) COMMENT 'Capex of this item and every item ranked before it in its plan; NULL where SID has no cost',
    BREAK_EVEN_CUSTOMER_HOUR_EUR FLOAT        COMMENT 'A hardening: the value of a customer-hour from which it pays back within the payback term (CAPEX_PLAN_INFO), EUR; NULL for the others',
    BREAK_EVEN_SECTOR_DAY_EUR    NUMBER(12,2) COMMENT 'A 2600 MHz decision: the fee it saves a year per congested sector-day it adds a year, EUR; it pays if a congested sector-day costs less. NULL for the others',
    BREAK_EVEN_FIX_EUR           NUMBER(12,2) COMMENT 'An energy item: the most a fix could cost and pay back from the energy above its peers within the payback term, EUR; NULL for the others',
    CARRIER                      VARCHAR      COMMENT 'A capacity upgrade''s new carrier: 2100 MHz (B1) at a site without one, else 2600 MHz (B7); NULL in the other plans',
    VALUE_DECISION               VARCHAR      COMMENT 'A capacity upgrade: Manter (a value rank of the same size keeps it) or Adiar (it would wait), from 2d_capex.sql; NULL in the other plans',
    DEPENDS_ON                   VARCHAR      COMMENT 'What it needs from other items, separated by ; : an ITEM_ID it needs done, or sem <ITEM_ID> for one that must not be (an upgrade on 2600 MHz needs the band kept; one whose link is to be widened needs the link); NULL with none',
    CONSTRAINT PK_FCT_CAPEX_PLAN_ITEM PRIMARY KEY (ITEM_ID) RELY
) COMMENT = 'One capex plan: every item of the spectrum, resilience, capacity (the upgrades still to do), backhaul and energy plans, what it costs and keeps, its rank within its plan, its break-even and its couplings'
AS
WITH info AS (
    SELECT MAX(IFF(ASSUMPTION_CODE = 'PAYBACK_YEARS', VALUE, NULL)) AS YEARS, MAX(IFF(ASSUMPTION_CODE = 'BUDGET_MAX', VALUE, NULL)) AS TOP
    FROM SID_ANALYTICS.SEMANTIC.CAPEX_PLAN_INFO
), b7 AS (
    -- 2600 MHz and its two steps: renewing half of it (the scenario RENOVAR_20), then handing back the other half
    SELECT LICENCE_ITEM_ID, BAND, DECISION, 'ESP-' || REPLACE(BAND, ' MHz', '') AS CODE, (MHZ / 2)::INT AS HALF_MHZ, MHZ::INT AS ALL_MHZ
    FROM SID_ANALYTICS.SEMANTIC.FCT_SPECTRUM_BAND WHERE BAND_CODE = 'B7'
), sc AS (
    SELECT MAX(IFF(SCENARIO_CODE = 'RENOVAR_20', SAVING_EUR, NULL)) AS SAVE_HALF, MAX(IFF(SCENARIO_CODE = 'DEVOLVER', SAVING_EUR, NULL)) AS SAVE_ALL
    FROM SID_ANALYTICS.SEMANTIC.FCT_SPECTRUM_SCENARIO
), hb AS (
    -- each 2600 MHz sector's extra days over 80% since its 2600 MHz went live, as a share of those days, over a year
    SELECT SUM((DAYS_OVER_80_HALF - DAYS_OVER_80_NOW)::FLOAT / SECTOR_DAYS) * 365.25 AS HALF,
           SUM((DAYS_OVER_80_NONE - DAYS_OVER_80_NOW)::FLOAT / SECTOR_DAYS) * 365.25 AS ALL_
    FROM SID_ANALYTICS.SEMANTIC.FCT_SPECTRUM_HANDBACK
), spectrum AS (
    -- the rights this renewal ends that no cell uses: handing them back costs the network nothing
    SELECT 'ESP-' || REPLACE(BAND, ' MHz', '') AS ITEM_ID, 'Devolver ' || BAND AS ACTION, BAND AS ITEM, LICENCE_ITEM_ID, DECISION AS STATUS,
           ANNUAL_FEE_EUR AS SAVED, 0::FLOAT AS ADDED, NULL AS DEPENDS_ON
    FROM SID_ANALYTICS.SEMANTIC.FCT_SPECTRUM_BAND WHERE ENDS_IN_2027 AND DECISION = 'Devolver'
    UNION ALL
    SELECT b7.CODE || '-' || b7.HALF_MHZ, 'Renovar só ' || b7.HALF_MHZ || ' MHz de ' || b7.BAND, b7.BAND, b7.LICENCE_ITEM_ID, b7.DECISION, sc.SAVE_HALF, hb.HALF, NULL
    FROM b7 CROSS JOIN sc CROSS JOIN hb
    UNION ALL
    SELECT b7.CODE || '-' || b7.ALL_MHZ, 'Devolver os outros ' || b7.HALF_MHZ || ' MHz de ' || b7.BAND, b7.BAND, b7.LICENCE_ITEM_ID, b7.DECISION,
           sc.SAVE_ALL - sc.SAVE_HALF, hb.ALL_ - hb.HALF, b7.CODE || '-' || b7.HALF_MHZ
    FROM b7 CROSS JOIN sc CROSS JOIN hb
), q AS (
    SELECT MAX(QUARTER_START) AS QUARTER_START, (SELECT MAX(SNAPSHOT_DATE) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH) AS DATA_END
    FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_PRIORITY WHERE IS_LATEST_QUARTER
), bands AS (
    -- what each site had on air before the review's upgrades, which go live in the quarter after it
    SELECT c.SITE_ID, BOOLOR_AGG(c.BAND = 'B1') AS HAS_B1, BOOLOR_AGG(c.BAND = 'B7') AS HAS_B7
    FROM SID_ANALYTICS.SEMANTIC.DIM_CELL c CROSS JOIN q
    WHERE c.ON_AIR_DATE < DATEADD(quarter, 1, q.QUARTER_START)
    GROUP BY 1
), links AS (
    SELECT n.*, DECODE(n.STATUS, 'Já encomendado', 1, 'Ampliar', 2, 3) AS STATUS_ORDER
    FROM SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_NOWCAST n
    WHERE n.STATUS IN ('Já encomendado', 'Ampliar', 'Provável')
), cap AS (
    -- the latest review's upgrades still to do at the end of the data: those already live are spent
    SELECT p.*, IFF(COALESCE(b.HAS_B1, FALSE), IFF(COALESCE(b.HAS_B7, FALSE), NULL, '2600 MHz (B7)'), '2100 MHz (B1)') AS CARRIER, l.SITE_CODE AS LINK_SITE
    FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_PRIORITY p
    CROSS JOIN q
    LEFT JOIN bands b ON b.SITE_ID = p.SITE_ID
    LEFT JOIN links l ON l.SITE_ID = p.SITE_ID
    WHERE p.IS_LATEST_QUARTER AND p.IS_IN_PLAN AND (p.GO_LIVE_DATE IS NULL OR p.GO_LIVE_DATE > q.DATA_END)
), items AS (
    -- each plan's items in the same columns; SORT_KEY and TIE give the order within the plan
    SELECT s.ITEM_ID, 1 AS PLAN_ORDER, 'Espectro' AS SOURCE_PLAN, s.ACTION, s.ITEM, NULL AS SITE_ID, NULL AS ASSET_ID, s.LICENCE_ITEM_ID, NULL AS LINK_ID,
           NULL AS DISTRICT, s.STATUS, 0 AS CAPEX, -s.SAVED AS OPEX, 0 AS CH, 0 AS CREDITS, NULL AS AT_RISK, s.ADDED AS SECTOR_DAYS,
           s.SAVED / NULLIF(s.ADDED, 0) AS MEASURE,
           'EUR de taxa poupados por setor-dia congestionado a mais, ambos por ano (primeiro o que não congestiona, depois o mais alto)' AS UNIT,
           NULL AS BE_CH, s.SAVED / NULLIF(s.ADDED, 0) AS BE_SD, NULL AS BE_FIX, NULL AS CARRIER, NULL AS VALUE_DECISION, s.DEPENDS_ON,
           s.ADDED / NULLIF(s.SAVED, 0) AS SORT_KEY, s.LICENCE_ITEM_ID AS TIE
    FROM spectrum s
    UNION ALL
    SELECT 'RES-' || a.ASSET_CODE, 2, 'Resiliência', IFF(a.ASSET_KIND = 'Site rádio', a.HARDENING, a.HARDENING || ' ' || LOWER(a.ASSET_KIND)), a.ASSET_CODE,
           IFF(a.ASSET_KIND = 'Site rádio', a.ASSET_ID, NULL), a.ASSET_ID, NULL, NULL, a.DISTRICT, NULL, a.HARDENING_COST_EUR, 0,
           a.KEPT_CUSTOMER_HOURS_YEAR, a.KEPT_CREDITS_EUR_YEAR, NULL, NULL, a.EUR_PER_CUSTOMER_HOUR,
           'EUR de capex por hora-cliente mantida num ano (o mais baixo primeiro)',
           a.EUR_PER_CUSTOMER_HOUR / info.YEARS, NULL, NULL, NULL, NULL, NULL, a.VALUE_RANK, a.ASSET_ID
    FROM SID_ANALYTICS.SEMANTIC.FCT_RESILIENCE_ASSET a CROSS JOIN info
    -- the hardenings the curve's largest budget reaches, in the resilience plan's own order
    WHERE a.VALUE_RANK IS NOT NULL AND a.CUMULATIVE_COST_EUR <= info.TOP
    UNION ALL
    SELECT 'CAP-' || c.SITE_CODE, 3, 'Capacidade rádio', 'Ampliar capacidade', c.SITE_CODE, c.SITE_ID, NULL, NULL, NULL, c.DISTRICT,
           'Encomendada', NULL, NULL, 0, 0, c.REVENUE_AT_RISK_EUR, NULL, c.REVENUE_AT_RISK_EUR,
           'EUR de receita em risco no trimestre, um peso para ordenar (o mais alto primeiro)',
           NULL, NULL, NULL, c.CARRIER, c.DECISION,
           NULLIF(ARRAY_TO_STRING(ARRAY_CONSTRUCT_COMPACT(IFF(c.LINK_SITE IS NULL, NULL, 'BH-' || c.LINK_SITE),
                                                          IFF(c.CARRIER LIKE '2600%', 'sem ' || b7.CODE || '-' || b7.ALL_MHZ, NULL)), '; '), ''),
           -COALESCE(c.REVENUE_AT_RISK_EUR, 0), c.SITE_ID
    FROM cap c CROSS JOIN b7
    UNION ALL
    SELECT 'BH-' || l.SITE_CODE, 4, 'Backhaul', 'Ampliar ' || LOWER(l.MEDIUM), l.SITE_CODE, l.SITE_ID, NULL, NULL, l.LINK_ID, l.DISTRICT, l.STATUS,
           NULL, l.FEE_INCREASE_EUR, 0, 0, NULL, NULL, l.PROJECTED_HOT_DAYS,
           'Dias acima de 70% projetados no trimestre (primeiro os já encomendados, depois os a ampliar e os prováveis, o mais alto primeiro)',
           NULL, NULL, NULL, NULL, NULL, NULL, l.STATUS_ORDER * 1000 - l.PROJECTED_HOT_DAYS, l.LINK_ID
    FROM links l
    UNION ALL
    SELECT 'ENE-' || e.SITE_CODE, 5, 'Energia', 'Reduzir consumo', e.SITE_CODE, e.SITE_ID, NULL, NULL, NULL, e.DISTRICT, e.ACTION,
           NULL, -e.EXCESS_EUR, 0, 0, NULL, NULL, e.EXCESS_EUR, 'EUR de energia acima dos pares por ano (o mais alto primeiro)',
           NULL, NULL, e.EXCESS_EUR * info.YEARS, NULL, NULL, NULL, e.ENERGY_RANK, e.SITE_ID
    FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_ENERGY e CROSS JOIN info
    WHERE e.EXCESS_KWH > 0
)
SELECT ITEM_ID, PLAN_ORDER, SOURCE_PLAN, ACTION, ITEM, SITE_ID, ASSET_ID, LICENCE_ITEM_ID, LINK_ID, DISTRICT, STATUS, CAPEX, OPEX, CH, CREDITS,
       AT_RISK, ROUND(SECTOR_DAYS, 1), CREDITS - OPEX, MEASURE, UNIT,
       ROW_NUMBER() OVER (PARTITION BY PLAN_ORDER ORDER BY SORT_KEY, TIE),
       IFF(CAPEX IS NULL, NULL, SUM(CAPEX) OVER (PARTITION BY PLAN_ORDER ORDER BY SORT_KEY, TIE ROWS UNBOUNDED PRECEDING)),
       BE_CH, ROUND(BE_SD, 2), ROUND(BE_FIX, 2), CARRIER, VALUE_DECISION, DEPENDS_ON
FROM items;

-- -----------------------------------------------------------------------------
-- FCT_CAPEX_PLAN_CURVE: at each budget and value of a customer-hour, the hardenings that pay back within the
-- payback term, best value first as far as the budget goes, and what is left for the plans SID cannot cost. A
-- hardening pays back when its customer-hours a year, at the value, cover its cost within the term: the value of
-- a customer-hour times the term decides what is funded.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CAPEX_PLAN_CURVE (
    BUDGET_EUR               NUMBER(12,0) NOT NULL COMMENT 'Budget, in the resilience curve''s steps of EUR 250,000 up to its largest',
    VALUE_CASE               VARCHAR      NOT NULL COMMENT 'Créditos (the value the outage credits imply, from the data), or Hipotético 0,50 €, 2 € or 10 € (hypothetical values, labelled so)',
    VALUE_CASE_ORDER         NUMBER(1,0)  NOT NULL COMMENT '1 Créditos, then the hypothetical values from the lowest',
    CUSTOMER_HOUR_EUR        NUMBER(10,6) NOT NULL COMMENT 'The value of a customer-hour kept in service in the case, EUR (CAPEX_PLAN_INFO)',
    IS_HYPOTHETICAL          BOOLEAN      NOT NULL COMMENT 'TRUE for a hypothetical value, FALSE for the credits''',
    HARDENINGS               NUMBER(9,0)  NOT NULL COMMENT 'Hardenings the budget funds: those that pay back within the payback term at this value (the value times the term decides), best value first, as far as the budget goes',
    SITES                    NUMBER(9,0)  NOT NULL COMMENT 'Of which radio sites given four more hours of battery',
    CABLES                   NUMBER(9,0)  NOT NULL COMMENT 'Of which aerial cables buried',
    CAPEX_EUR                NUMBER(14,2) NOT NULL COMMENT 'What they cost, within the budget (the estimates of CAPEX_PLAN_INFO)',
    CUSTOMER_HOURS_KEPT_YEAR FLOAT        NOT NULL COMMENT 'Customer-hours a year they keep in service',
    CREDITS_AVOIDED_EUR_YEAR NUMBER(12,2) NOT NULL COMMENT 'Outage credits a year they avoid',
    KEPT_VALUE_EUR_YEAR      NUMBER(14,2) NOT NULL COMMENT 'Those customer-hours at the case''s value, EUR a year (in the Créditos case, what the credits pay for them)',
    PAYBACK_YEARS            NUMBER(8,2)  COMMENT 'Their capex over that value, years (simple payback); NULL with nothing funded',
    IS_BUDGET_BOUND          BOOLEAN      NOT NULL COMMENT 'TRUE when the budget, not the payback, stops the hardenings: more would pay back at this value',
    BUDGET_LEFT_EUR          NUMBER(14,2) NOT NULL COMMENT 'What is left for the plans SID cannot cost: the capacity upgrades still to do, the hardware to widen the links and the energy fixes',
    CAPACITY_BREAK_EVEN_EUR  NUMBER(12,2) NOT NULL COMMENT 'The most a capacity upgrade could cost for the upgrades still to do (CAPEX_PLAN_INFO) to fit in what is left, as if they alone took it: the backhaul hardware and the energy fixes get none of it',
    BACKHAUL_BREAK_EVEN_EUR  NUMBER(12,2) NOT NULL COMMENT 'The most the hardware to widen a link could cost for the links to widen to fit in what is left, as if they alone took it: the capacity upgrades and the energy fixes get none of it',
    CONSTRAINT PK_FCT_CAPEX_PLAN_CURVE PRIMARY KEY (BUDGET_EUR, VALUE_CASE) RELY
) COMMENT = 'One capex plan: at each budget and value of a customer-hour, the hardenings that pay back within the payback term (the value times the term decides what is funded), what they keep in service, and the room left for the capacity upgrades still to do and the backhaul hardware'
AS
WITH info AS (
    SELECT MAX(IFF(ASSUMPTION_CODE = 'CAPACITY_UPGRADES', VALUE, NULL)) AS UPGRADES, MAX(IFF(ASSUMPTION_CODE = 'BACKHAUL_WIDENINGS', VALUE, NULL)) AS WIDENINGS
    FROM SID_ANALYTICS.SEMANTIC.CAPEX_PLAN_INFO
), vc AS (
    SELECT IFF(ASSUMPTION_CODE = 'CH_VALUE_CREDITS', 'Créditos',
               'Hipotético ' || IFF(VALUE = TRUNC(VALUE), TO_VARCHAR(VALUE::INT), REPLACE(TO_VARCHAR(VALUE, 'FM9990.00'), '.', ',')) || ' €') AS VALUE_CASE,
           ROW_NUMBER() OVER (ORDER BY ASSUMPTION_CODE <> 'CH_VALUE_CREDITS', VALUE) AS VALUE_CASE_ORDER, VALUE AS V,
           ASSUMPTION_CODE <> 'CH_VALUE_CREDITS' AS IS_HYPOTHETICAL
    FROM SID_ANALYTICS.SEMANTIC.CAPEX_PLAN_INFO
    WHERE ASSUMPTION_CODE LIKE 'CH_VALUE_%' AND VALUE IS NOT NULL
), r AS (
    SELECT * FROM SID_ANALYTICS.SEMANTIC.FCT_CAPEX_PLAN_ITEM WHERE SOURCE_PLAN = 'Resiliência'
), paying AS (
    -- the hardenings that pay back at each value: they are the first of the resilience order, so their capex is the last one's cumulative
    SELECT vc.VALUE_CASE, MAX(r.CUMULATIVE_CAPEX_EUR) AS CAPEX
    FROM vc JOIN r ON r.BREAK_EVEN_CUSTOMER_HOUR_EUR <= vc.V
    GROUP BY 1
)
SELECT b.BUDGET_EUR, vc.VALUE_CASE, vc.VALUE_CASE_ORDER, vc.V, vc.IS_HYPOTHETICAL,
       COUNT(r.ITEM_ID), COUNT(r.SITE_ID), COUNT(r.ITEM_ID) - COUNT(r.SITE_ID),
       COALESCE(SUM(r.CAPEX_EUR), 0), COALESCE(SUM(r.CUSTOMER_HOURS_KEPT_YEAR), 0), COALESCE(SUM(r.CREDITS_AVOIDED_EUR_YEAR), 0),
       ROUND(COALESCE(SUM(r.CUSTOMER_HOURS_KEPT_YEAR), 0) * vc.V, 2),
       ROUND(SUM(r.CAPEX_EUR) / NULLIF(SUM(r.CUSTOMER_HOURS_KEPT_YEAR) * vc.V, 0), 2),
       COALESCE(ANY_VALUE(p.CAPEX) > b.BUDGET_EUR, FALSE),
       b.BUDGET_EUR - COALESCE(SUM(r.CAPEX_EUR), 0),
       ROUND((b.BUDGET_EUR - COALESCE(SUM(r.CAPEX_EUR), 0)) / info.UPGRADES, 2),
       ROUND((b.BUDGET_EUR - COALESCE(SUM(r.CAPEX_EUR), 0)) / info.WIDENINGS, 2)
FROM SID_ANALYTICS.SEMANTIC.FCT_RESILIENCE_CURVE b
CROSS JOIN vc
CROSS JOIN info
LEFT JOIN paying p ON p.VALUE_CASE = vc.VALUE_CASE
LEFT JOIN r ON r.CUMULATIVE_CAPEX_EUR <= b.BUDGET_EUR AND r.BREAK_EVEN_CUSTOMER_HOUR_EUR <= vc.V
GROUP BY b.BUDGET_EUR, vc.VALUE_CASE, vc.VALUE_CASE_ORDER, vc.V, vc.IS_HYPOTHETICAL, info.UPGRADES, info.WIDENINGS;
