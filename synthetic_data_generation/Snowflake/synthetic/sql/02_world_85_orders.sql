-- =============================================================================
-- SnowTelco world model, part 8b: orders and fulfilment. Every commercial event
-- already in the world (sign-up, plan change, add-on, cancellation) becomes a
-- customer order with items and a service order; orders that need network work
-- get a work order with appointments; equipment ordered online or by phone is
-- delivered by courier with tracking. Online journeys that never completed stay
-- as abandoned carts. Lead times (est.): fibre install 4-8 days, SIM delivery
-- 1-3 days, plan change next day; a cancellation is requested 1-20 days before
-- the customer leaves (same date as the cancellation request in engagement).
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Per subscription: does it bring a new fixed access (technician) or equipment (delivery)?
CREATE OR REPLACE TABLE W_SUB_FULFILMENT AS
SELECT l.SUB_N,
       BOOLOR_AGG(l.LINE_TYPE IN ('BROADBAND', 'TV') AND k.NEW_LINE_N IS NULL) AS NEEDS_VISIT,
       BOOLOR_AGG(d.DEVICE_N IS NOT NULL) AS HAS_EQUIPMENT
FROM W_LINE l
LEFT JOIN W_LINE_CONTINUITY k ON k.NEW_LINE_N = l.LINE_N
LEFT JOIN W_DEVICE d ON d.LINE_N = l.LINE_N AND MOD(d.DEVICE_N, 10) IN (1, 2, 3, 4)
GROUP BY l.SUB_N;

-- ----------------------------------------------------------------------------
-- Orders. Channels (catalog.py CHANNELS): 1 shop, 2 online, 3 telesales, 4 agent,
-- 5 business account manager, 6 door-to-door.
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_ORDER_EVENT AS
-- New subscriptions taken during the window.
SELECT 'ADESAO'::VARCHAR AS ORDER_TYPE, s.CUST_N, s.SUB_N, NULL::NUMBER AS PREV_SUB_N, s.START_DATE AS WANTED_DATE,
       s.OFFER_CODE, s.BRAND, c.IS_BUSINESS, c.CUST_TYPE
FROM W_SUBSCRIPTION s JOIN W_CUSTOMER c ON c.CUST_N = s.CUST_N
WHERE s.START_DATE >= (SELECT START_DATE FROM W_PARAM) AND s.SUB_SEQ = 1 AND s.LINE_K < 9000
UNION ALL
-- Plan changes: the order that ends the old subscription and starts the new one.
SELECT 'ALTERACAO', s.CUST_N, s.SUB_N, s.PREV_SUB_N, s.START_DATE, s.OFFER_CODE, s.BRAND, c.IS_BUSINESS, c.CUST_TYPE
FROM W_SUBSCRIPTION s JOIN W_CUSTOMER c ON c.CUST_N = s.CUST_N
WHERE s.SUB_SEQ = 2 AND s.START_DATE >= (SELECT START_DATE FROM W_PARAM)
UNION ALL
-- Add-on TV packs bought on top of a bundle.
SELECT 'ADICAO', s.CUST_N, s.SUB_N, NULL, s.START_DATE, s.OFFER_CODE, s.BRAND, c.IS_BUSINESS, c.CUST_TYPE
FROM W_SUBSCRIPTION s JOIN W_CUSTOMER c ON c.CUST_N = s.CUST_N
WHERE s.LINE_K >= 9000 AND s.START_DATE >= (SELECT START_DATE FROM W_PARAM)
UNION ALL
-- Cancellations requested by the customer (prepaid inactivity and debt terminations are not).
SELECT 'CESSACAO', cl.CUST_N, NULL, NULL, cl.CHURN_DATE, NULL, c.BRAND, c.IS_BUSINESS, c.CUST_TYPE
FROM W_CUST_LIFE cl JOIN W_CUSTOMER c ON c.CUST_N = cl.CUST_N
WHERE cl.CHURN_DATE IS NOT NULL AND cl.CHURN_REASON NOT IN ('Inatividade do cartão pré-pago', 'Cessação por incumprimento');

-- Extra SIM cards in family bundles: one order per card, a few weeks or months after the bundle.
CREATE OR REPLACE TABLE W_ORDER AS
WITH e AS (
  SELECT e.ORDER_TYPE, e.CUST_N, e.SUB_N, NULL::NUMBER AS LINE_N, e.PREV_SUB_N, e.WANTED_DATE, e.OFFER_CODE, e.BRAND, e.IS_BUSINESS, e.CUST_TYPE,
         IFF(e.ORDER_TYPE = 'CESSACAO', FALSE, COALESCE(f.NEEDS_VISIT, FALSE)) AS NEEDS_VISIT,
         IFF(e.ORDER_TYPE = 'ADESAO', COALESCE(f.HAS_EQUIPMENT, FALSE), FALSE) AS HAS_EQUIPMENT
  FROM W_ORDER_EVENT e LEFT JOIN W_SUB_FULFILMENT f ON f.SUB_N = e.SUB_N
  UNION ALL
  SELECT 'ADICAO', l.CUST_N, l.SUB_N, l.LINE_N, NULL, l.START_DATE, 'SC_ADD_MOB', l.BRAND, c.IS_BUSINESS, c.CUST_TYPE, FALSE, TRUE
  FROM W_LINE l JOIN W_CUSTOMER c ON c.CUST_N = l.CUST_N
  WHERE l.IS_ADDON AND l.START_DATE >= (SELECT START_DATE FROM W_PARAM)
), n AS (
  SELECT ROW_NUMBER() OVER (ORDER BY e.CUST_N, e.WANTED_DATE, e.ORDER_TYPE, e.SUB_N, e.LINE_N) AS ORDER_N, e.* FROM e
), ch0 AS (
  -- Online orders follow the digital profile (02_world_45): a new customer's first order is
  -- online when they signed up online; other orders only from account holders, each type
  -- keeping its online share (est.: plan changes 45%, add-ons 50%, cancellations 30%, extra
  -- subscriptions 26%; W_DIGITAL_TARGET), scaled by the share placed by account holders.
  SELECT n.*, SYN_U(n.ORDER_N, 'ochan') AS U_CH, SYN_U(n.ORDER_N, 'oonl') AS U_ON,
         cu.IS_NEW AND n.ORDER_TYPE = 'ADESAO' AND n.WANTED_DATE = cu.ACQ_DATE AS FIRST_SIGNUP,
         dg.ONLINE_SIGNUP, COALESCE(dg.REG_DATE <= n.WANTED_DATE, FALSE) AS EL_REG
  FROM n JOIN W_CUSTOMER cu ON cu.CUST_N = n.CUST_N JOIN W_DIGITAL_ID dg ON dg.CUST_N = n.CUST_N
), sh AS (
  SELECT ch0.ORDER_TYPE, MAX(t.V) / NULLIF(AVG(ch0.EL_REG::INT), 0) AS P_ONLINE
  FROM ch0 JOIN W_DIGITAL_TARGET t ON t.K = IFF(ch0.ORDER_TYPE = 'ADESAO', 'ONLINE_ADESAO_EXISTING', 'ONLINE_' || ch0.ORDER_TYPE)
  WHERE ch0.BRAND <> 'Floco' AND NOT ch0.FIRST_SIGNUP AND (ch0.ORDER_TYPE = 'CESSACAO' OR NOT ch0.IS_BUSINESS)
  GROUP BY 1
), cho AS (
  SELECT ch0.*,
         CASE WHEN ch0.BRAND = 'Floco' THEN IFF(ch0.FIRST_SIGNUP, ch0.ONLINE_SIGNUP, ch0.U_ON < IFF(ch0.ORDER_TYPE = 'CESSACAO', 0.70, 0.90))
              WHEN ch0.FIRST_SIGNUP THEN NOT ch0.IS_BUSINESS AND ch0.ONLINE_SIGNUP
              WHEN ch0.IS_BUSINESS AND ch0.ORDER_TYPE <> 'CESSACAO' THEN FALSE
              ELSE ch0.EL_REG AND ch0.U_ON < sh.P_ONLINE END AS IS_ONLINE
  FROM ch0 LEFT JOIN sh ON sh.ORDER_TYPE = ch0.ORDER_TYPE
), ch AS (
  SELECT n.*,
         CASE
           WHEN n.IS_ONLINE THEN 2
           -- Floco is a digital-only brand: sold and cancelled online, with telesales as backup.
           WHEN n.BRAND = 'Floco' THEN 3
           -- Offline, each type keeps its earlier mix: cancellations telesales 55 / shop 15;
           -- business 55% account managers, 25% telesales, 20% shops (corporate and public
           -- always account managers); plan changes telesales 30 / shop 25; add-ons shop 22 /
           -- telesales 28; sign-ups shop 34, telesales 16, agents 16, door to door 8 (est.).
           WHEN n.ORDER_TYPE = 'CESSACAO' THEN IFF(n.U_CH < 0.55 / 0.70, 3, 1)
           WHEN n.IS_BUSINESS AND n.CUST_TYPE IN ('CORP', 'PUB') THEN 5
           WHEN n.IS_BUSINESS THEN IFF(n.U_CH < 0.55, 5, IFF(n.U_CH < 0.80, 3, 1))
           WHEN n.ORDER_TYPE = 'ALTERACAO' THEN IFF(n.U_CH < 0.30 / 0.55, 3, 1)
           WHEN n.ORDER_TYPE = 'ADICAO' THEN IFF(n.U_CH < 0.22 / 0.50, 1, 3)
           WHEN n.U_CH < 34 / 74 THEN 1 WHEN n.U_CH < 50 / 74 THEN 3 WHEN n.U_CH < 66 / 74 THEN 4 ELSE 6
         END AS SALES_CHANNEL0,
         -- Days from order to the date the customer wanted (install, activation or leaving).
         CASE n.ORDER_TYPE
           WHEN 'ADESAO' THEN IFF(n.NEEDS_VISIT, 4 + FLOOR(EXP(0.9 + 0.55 * SYN_N(n.ORDER_N, 'olead')))::INT, 1 + FLOOR(SYN_U(n.ORDER_N, 'olead2') * 3)::INT)
           WHEN 'ALTERACAO' THEN IFF(n.NEEDS_VISIT, 3 + FLOOR(EXP(0.8 + 0.5 * SYN_N(n.ORDER_N, 'olead')))::INT, 1)
           WHEN 'ADICAO' THEN 1 + FLOOR(SYN_U(n.ORDER_N, 'olead3') * 4)::INT
           ELSE 1 + MOD(ABS(HASH(n.CUST_N, 'reqd')), 20)    -- = the cancellation request date (engagement.py)
         END AS LEAD_DAYS
  FROM cho n
), od AS (
  -- Shops, agents, door-to-door sellers and telesales do not work on 25 Dec and 1 Jan: an
  -- order those days was placed online. Business account managers book orders on office
  -- days (the last one before; W_CAL). A cancellation keeps its request date. A new
  -- customer's first order is placed on the day they signed up (W_CUSTOMER.SALE_DATE, from
  -- the commercial calendar), so Black Friday and launch-day peaks show on the order date.
  SELECT ch.*,
         IFF(k.IS_SHOP_CLOSED AND ch.SALES_CHANNEL0 IN (1, 3, 4, 6), 2, ch.SALES_CHANNEL0) AS SALES_CHANNEL,
         IFF(ch.SALES_CHANNEL0 = 5, COALESCE(k.PREV_OFFICE_DAY, ch.ORDER_DRAW), ch.ORDER_DRAW) AS ORDER_DATE1
  FROM (SELECT ch.*,
               IFF(ch.ORDER_TYPE = 'ADESAO' AND ch.WANTED_DATE = cu.ACQ_DATE AND cu.SALE_DATE <= ch.WANTED_DATE, cu.SALE_DATE,
                   DATEADD(day, -ch.LEAD_DAYS, ch.WANTED_DATE)) AS ORDER_DRAW
        FROM ch JOIN W_CUSTOMER cu ON cu.CUST_N = ch.CUST_N) ch
  LEFT JOIN W_CAL k ON k.D = ch.ORDER_DRAW
), cr AS (
  -- Equipment ordered online or by phone goes by courier (CTT Expresso, Monday to Friday
  -- except holidays): delivered on the last working day up to the activation (the customer
  -- activates the SIM when it arrives), dispatched 1-3 working days earlier, ~3% after a
  -- failed first attempt a working day before; ordered on the dispatch day or since the
  -- previous working day (evening and weekend orders ship next working day).
  SELECT od.*,
         od.HAS_EQUIPMENT AND NOT od.NEEDS_VISIT AND od.SALES_CHANNEL IN (2, 3) AS SHIPS,
         1 + FLOOR(SYN_U(od.ORDER_N, 'deliv') * 3)::INT AS TRANSIT_DAYS,
         SYN_U(od.ORDER_N, 'retry') < 0.03 AS SECOND_ATTEMPT,
         kw.PREV_OFFICE_DAY AS DELIVERED_DATE
  FROM od LEFT JOIN W_CAL kw ON kw.D = od.WANTED_DATE
), cs AS (
  SELECT cr.*, ks.D AS SHIPPED_DATE, kp.PREV_OFFICE_DAY AS SHIP_PREV,
         IFF(cr.SHIPS AND ks.D IS NOT NULL,
             DATEADD(day, -FLOOR(SYN_U(cr.ORDER_N, 'oday') * (DATEDIFF(day, kp.PREV_OFFICE_DAY, ks.D) + 1))::INT, ks.D),
             cr.ORDER_DATE1) AS ORDER_DATE
  FROM cr
  LEFT JOIN W_CAL kd ON kd.D = cr.DELIVERED_DATE
  LEFT JOIN W_CAL ks ON ks.IS_OFFICE_DAY AND ks.OFFICE_IDX = kd.OFFICE_IDX - cr.TRANSIT_DAYS - IFF(cr.SECOND_ATTEMPT, 1, 0)
  LEFT JOIN W_CAL kp ON kp.D = DATEADD(day, -1, ks.D)
)
SELECT cs.ORDER_N, cs.ORDER_TYPE, cs.CUST_N, cs.SUB_N, cs.LINE_N, cs.PREV_SUB_N, cs.OFFER_CODE, cs.BRAND, cs.IS_BUSINESS, cs.CUST_TYPE,
       -- (A courier order moved onto 25 Dec or 1 Jan was placed online, not by telesales.)
       IFF(cs.SALES_CHANNEL = 3 AND kf.IS_SHOP_CLOSED, 2, cs.SALES_CHANNEL) AS SALES_CHANNEL, cs.NEEDS_VISIT, cs.HAS_EQUIPMENT,
       cs.ORDER_DATE,
       cs.WANTED_DATE AS COMPLETED_DATE,
       -- The date asked for at ordering: usually what happened; ~22% of installs slipped 1-5 days.
       DATEADD(day, IFF(cs.NEEDS_VISIT AND SYN_U(cs.ORDER_N, 'oslip') < 0.22, -1 - FLOOR(SYN_U(cs.ORDER_N, 'oslip2') * 5)::INT, 0), cs.WANTED_DATE) AS REQUESTED_DATE,
       IFF(cs.IS_BUSINESS AND cs.CUST_TYPE IN ('CORP', 'PUB'), 2, 4) AS PRIORITY,
       IFF(cs.SHIPS, cs.SHIPPED_DATE, NULL) AS SHIPPED_DATE,
       IFF(cs.SHIPS, cs.DELIVERED_DATE, NULL) AS DELIVERED_DATE,
       IFF(cs.SHIPS, cs.SECOND_ATTEMPT, NULL) AS SECOND_ATTEMPT
FROM cs LEFT JOIN W_CAL kf ON kf.D = cs.ORDER_DATE
WHERE cs.ORDER_DATE >= DATEADD(day, -40, (SELECT START_DATE FROM W_PARAM));

-- Order items: one per line concerned. Cancellations cover every line that ends on the leaving date.
CREATE OR REPLACE TABLE W_ORDER_ITEM AS
WITH i AS (
  SELECT o.ORDER_N, o.ORDER_TYPE, o.CUST_N, l.LINE_N, l.LINE_SEQ, l.COMP_K, l.COMPONENT, l.LINE_TYPE, l.SUB_N
  FROM W_ORDER o JOIN W_LINE l ON l.SUB_N = o.SUB_N AND NOT l.IS_ADDON
  WHERE o.ORDER_TYPE IN ('ADESAO', 'ALTERACAO') OR (o.ORDER_TYPE = 'ADICAO' AND o.LINE_N IS NULL)
  UNION ALL
  SELECT o.ORDER_N, o.ORDER_TYPE, o.CUST_N, l.LINE_N, l.LINE_SEQ, l.COMP_K, l.COMPONENT, l.LINE_TYPE, l.SUB_N
  FROM W_ORDER o JOIN W_LINE l ON l.LINE_N = o.LINE_N
  UNION ALL
  SELECT o.ORDER_N, o.ORDER_TYPE, o.CUST_N, l.LINE_N, l.LINE_SEQ, l.COMP_K, l.COMPONENT, l.LINE_TYPE, l.SUB_N
  FROM W_ORDER o JOIN W_LINE l ON l.CUST_N = o.CUST_N AND l.END_DATE BETWEEN DATEADD(day, -1, o.COMPLETED_DATE) AND o.COMPLETED_DATE
  WHERE o.ORDER_TYPE = 'CESSACAO'
)
SELECT i.ORDER_N * 10000 + ROW_NUMBER() OVER (PARTITION BY i.ORDER_N ORDER BY i.SUB_N, i.COMP_K, i.LINE_N) AS ORDER_ITEM_N,
       i.ORDER_N, i.ORDER_TYPE, i.CUST_N, i.SUB_N, i.LINE_N, i.LINE_SEQ, i.COMPONENT, i.LINE_TYPE,
       CASE i.ORDER_TYPE WHEN 'ALTERACAO' THEN 'Alterar' WHEN 'CESSACAO' THEN 'Remover' ELSE 'Adicionar' END::VARCHAR AS ACTION,
       i.LINE_TYPE IN ('BROADBAND', 'TV') AND k.NEW_LINE_N IS NULL AND i.ORDER_TYPE <> 'CESSACAO' AS NEEDS_VISIT
FROM i LEFT JOIN W_LINE_CONTINUITY k ON k.NEW_LINE_N = i.LINE_N;

-- Customers who left before any of their services started have nothing to cancel.
DELETE FROM W_ORDER o WHERE o.ORDER_TYPE = 'CESSACAO' AND NOT EXISTS (SELECT 1 FROM W_ORDER_ITEM i WHERE i.ORDER_N = o.ORDER_N);

-- An online order needs an account: a customer who ordered online without one (on a day the
-- shops were closed, or before an account opened later) registered at the checkout that
-- day (02_world_45 profile, route 'Registo na loja online').
UPDATE W_DIGITAL_ID d
SET REG_DATE = x.FIRST_ONLINE,
    REG_ROUTE = IFF(d.REG_DATE IS NULL OR d.REG_ROUTE NOT IN ('Adesão online', 'Mudança para Floco'), 'Registo na loja online', d.REG_ROUTE)
FROM (SELECT CUST_N, MIN(ORDER_DATE) AS FIRST_ONLINE FROM W_ORDER WHERE SALES_CHANNEL = 2 GROUP BY 1) x
WHERE x.CUST_N = d.DIGITAL_N AND (d.REG_DATE IS NULL OR d.REG_DATE > x.FIRST_ONLINE);

-- ----------------------------------------------------------------------------
-- Service orders: the technical side of every order (activate, change, deactivate). They
-- open when the order is taken, inside the channel's hours (est.): online 08:00-24:00,
-- shops 10:00-21:00, telesales 09:00-21:00, account managers 09:00-18:00, agents and
-- door-to-door 10:00-19:00.
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_SERVICE_ORDER AS
SELECT o.ORDER_N AS SERVICE_ORDER_N, o.ORDER_N, o.CUST_N, o.ORDER_TYPE, o.NEEDS_VISIT,
       DATEADD(minute, (CASE o.SALES_CHANNEL WHEN 2 THEN 480 + FLOOR(SYN_U(o.ORDER_N, 'somin') * 960)
                                             WHEN 1 THEN 600 + FLOOR(SYN_U(o.ORDER_N, 'somin') * 660)
                                             WHEN 3 THEN 540 + FLOOR(SYN_U(o.ORDER_N, 'somin') * 720)
                                             WHEN 5 THEN 540 + FLOOR(SYN_U(o.ORDER_N, 'somin') * 540)
                                             ELSE 600 + FLOOR(SYN_U(o.ORDER_N, 'somin') * 540) END)::INT,
               o.ORDER_DATE::TIMESTAMP_NTZ) AS START_TS,
       DATEADD(hour, 18, o.COMPLETED_DATE::TIMESTAMP_NTZ) AS END_TS
FROM W_ORDER o;

-- ----------------------------------------------------------------------------
-- Work orders: installation and repair visits, with 2-hour appointment slots.
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_WORK_SOURCE AS
SELECT 'INSTALACAO'::VARCHAR AS WORK_TYPE, o.ORDER_N, NULL::NUMBER AS TICKET_N, o.CUST_N, o.ORDER_DATE AS REQUESTED_ON,
       o.COMPLETED_DATE AS TARGET_DATE, o.IS_BUSINESS, o.CUST_TYPE
FROM W_ORDER o WHERE o.NEEDS_VISIT
UNION ALL
-- Fault and equipment tickets of customers with an active fibre line that were not fixed
-- remotely within ~20 h; ~60% of those need a technician at home (est.). No visit is
-- booked for a fault the customer only had fixed after leaving.
SELECT 'REPARACAO', NULL, t.TICKET_N, t.CUST_N, t.OPENED_TS::DATE, t.RESOLVED_TS::DATE, c.IS_BUSINESS, c.CUST_TYPE
FROM W_TICKET t
JOIN W_CUSTOMER c ON c.CUST_N = t.CUST_N
JOIN W_CUST_LIFE cl ON cl.CUST_N = t.CUST_N
JOIN W_LINE l ON l.CUST_N = t.CUST_N AND l.LINE_TYPE = 'BROADBAND'
     AND t.OPENED_TS::DATE BETWEEN l.START_DATE AND COALESCE(l.END_DATE, '9999-12-31')
WHERE t.REASON IN ('Avaria técnica', 'Equipamento') AND t.RESOLVED_TS IS NOT NULL AND DAYOFWEEKISO(t.RESOLVED_TS) < 6
  AND t.RESOLVED_TS::DATE <= COALESCE(cl.CHURN_DATE, '9999-12-31')
  AND DATEDIFF(hour, t.OPENED_TS, t.RESOLVED_TS) >= 20 AND SYN_U(t.TICKET_N, 'needvisit') < 0.60
QUALIFY ROW_NUMBER() OVER (PARTITION BY t.TICKET_N ORDER BY l.LINE_N) = 1
UNION ALL
-- Storm and fire cuts of the fixed access: the outside plant is repaired by network crews,
-- and ~35% of the homes still need a technician to re-splice the drop cable or replace the
-- router (est.), booked for the day after the network is back; a first visit before that
-- finds the plant still down and fails.
SELECT 'REPARACAO', NULL, t.TICKET_N, t.CUST_N, t.OPENED_TS::DATE, DATEADD(day, 1, t.RESOLVED_TS::DATE), c.IS_BUSINESS, c.CUST_TYPE
FROM W_TICKET t
JOIN W_CUSTOMER c ON c.CUST_N = t.CUST_N
JOIN W_CUST_LIFE cl ON cl.CUST_N = t.CUST_N
WHERE t.IMPACT_KIND = 'FIXED' AND t.RESOLVED_TS IS NOT NULL
  AND DATEADD(day, 1, t.RESOLVED_TS::DATE) <= LEAST(COALESCE(cl.CHURN_DATE, '9999-12-31'), (SELECT END_DATE FROM W_PARAM))
  AND SYN_U(t.TICKET_N, 'needvisit') < 0.35;

-- Field contractors (fictional) carry out the visits, each in a group of districts
-- (02_world_86 dispatches them). Each has its own share of first visits that fail through its
-- own fault, the technician arriving without the material or equipment the job needs (est.:
-- 1.0-3.5%, about 2% across all visits; the cheaper contractors fail more often), and its own
-- prices per completed install and repair and per visit that fails for another reason
-- (deslocação, est.); a visit that fails through its own fault is not paid. SnowTelco pays
-- them monthly (02_world_89).
CREATE OR REPLACE TABLE W_CONTRACTOR AS
SELECT column1 AS CONTRACTOR_N, column2 AS NAME, column3 AS DISTRICTS, column4 AS NIPC_BASE,
       column5::FLOAT AS OWN_FAIL_PCT, column6::FLOAT AS INSTALL_EUR, column7::FLOAT AS REPAIR_EUR, column8::FLOAT AS CALLOUT_EUR
FROM VALUES
  (1, 'Fibranorte - Instalações Técnicas, Lda.', 'Viana do Castelo|Braga|Porto', '51420331', 1.4, 58.00, 36.00, 15.00),
  (2, 'TecnoDouro Telecomunicações, Lda.', 'Vila Real|Bragança|Viseu', '51473812', 3.1, 52.00, 33.00, 13.00),
  (3, 'Centro Redes - Serviços de Telecomunicações, S.A.', 'Aveiro|Coimbra|Leiria', '50991245', 2.2, 55.00, 34.50, 14.00),
  (4, 'Beira Fibra, Unipessoal Lda.', 'Guarda|Castelo Branco', '51539077', 1.0, 60.00, 37.00, 15.50),
  (5, 'Lisboa Conecta - Instalações, S.A.', 'Lisboa|Setúbal', '51012368', 2.4, 49.00, 31.00, 12.00),
  (6, 'Ribatejo Telecom Serviços, Lda.', 'Santarém|Portalegre', '51366549', 1.8, 54.00, 34.00, 13.50),
  (7, 'Sul Redes Técnicas, Lda.', 'Évora|Beja|Faro', '51288430', 3.5, 47.00, 30.00, 12.00),
  (8, 'Atlântico Telecom Ilhas, Lda.', 'Região Autónoma da Madeira|Região Autónoma dos Açores', '51190782', 1.6, 62.00, 39.00, 16.00);

CREATE OR REPLACE TABLE W_CONTRACTOR_DISTRICT AS
SELECT c.CONTRACTOR_N, d.VALUE::VARCHAR AS DISTRICT
FROM W_CONTRACTOR c, TABLE(FLATTEN(SPLIT(c.DISTRICTS, '|'))) d;

CREATE OR REPLACE TABLE W_WORK_ORDER AS
WITH w AS (
  SELECT ROW_NUMBER() OVER (ORDER BY s.CUST_N, s.TARGET_DATE, s.WORK_TYPE, COALESCE(s.ORDER_N, s.TICKET_N)) AS WORK_ORDER_N, s.*
  FROM W_WORK_SOURCE s
)
SELECT w.*, cd.CONTRACTOR_N,
       -- A first visit fails in ~12% of cases for reasons common to all contractors (55% customer
       -- away, 30% missing infrastructure that needs civil works, 15% no access to the building's
       -- telecom box), and in the contractor's own share for want of material, when there is time
       -- for a second visit before the target date.
       DATEDIFF(day, w.REQUESTED_ON, w.TARGET_DATE) >= 3
         AND (SYN_U(w.WORK_ORDER_N, 'fail') < 0.12 OR SYN_U(w.WORK_ORDER_N, 'failown') < k.OWN_FAIL_PCT / 100) AS FIRST_FAILS,
       CASE WHEN NOT FIRST_FAILS THEN NULL
            WHEN SYN_U(w.WORK_ORDER_N, 'fail') >= 0.12 THEN 'Técnico sem material ou equipamento'
            WHEN SYN_U(w.WORK_ORDER_N, 'failwhy') < 0.55 THEN 'Cliente ausente'
            WHEN SYN_U(w.WORK_ORDER_N, 'failwhy') < 0.85 THEN 'Infraestrutura em falta (necessita obra)'
            ELSE 'Sem acesso ao PT do edifício' END::VARCHAR AS FAIL_REASON
FROM w
JOIN W_CUSTOMER c ON c.CUST_N = w.CUST_N
JOIN W_MUNI m ON m.DICOFRE = c.DICOFRE
JOIN W_CONTRACTOR_DISTRICT cd ON cd.DISTRICT = m.DISTRICT
JOIN W_CONTRACTOR k ON k.CONTRACTOR_N = cd.CONTRACTOR_N;

-- Visits: the first one, plus the rescheduled one after a failure. Slots: 9-11, 11-13,
-- 14-16, 16-18 on weekdays and 9-11, 11-13 on Saturdays; none on Sundays or national holidays.
CREATE OR REPLACE TABLE W_VISIT AS
WITH v AS (
  SELECT w.WORK_ORDER_N, 1 AS VISIT_K, w.WORK_TYPE, w.CUST_N, w.FIRST_FAILS AS FAILED, w.FAIL_REASON, w.IS_BUSINESS, w.REQUESTED_ON,
         IFF(w.FIRST_FAILS,
             GREATEST(DATEADD(day, 1, w.REQUESTED_ON), DATEADD(day, -2 - FLOOR(SYN_U(w.WORK_ORDER_N, 'rev') * 5)::INT, w.TARGET_DATE)),
             w.TARGET_DATE) AS PLANNED_DATE
  FROM W_WORK_ORDER w
  UNION ALL
  SELECT w.WORK_ORDER_N, 2, w.WORK_TYPE, w.CUST_N, FALSE, NULL, w.IS_BUSINESS, w.REQUESTED_ON, w.TARGET_DATE
  FROM W_WORK_ORDER w WHERE w.FIRST_FAILS
), d AS (
  -- A visit planned on a Sunday or holiday moves: an installation to the working day before
  -- (it must not come after the activation) if that is not before the order, a repair to
  -- the next working day (W_CAL). Saturdays only have morning slots.
  SELECT v.*,
         COALESCE(CASE WHEN k.IS_VISIT_DAY THEN v.PLANNED_DATE
                       WHEN v.WORK_TYPE = 'INSTALACAO' AND k.PREV_VISIT_DAY >= v.REQUESTED_ON THEN k.PREV_VISIT_DAY
                       ELSE k.NEXT_VISIT_DAY END, v.PLANNED_DATE) AS SLOT_DATE,
         CASE FLOOR(SYN_U2(v.WORK_ORDER_N, v.VISIT_K, 'slot') * IFF(DAYOFWEEKISO(SLOT_DATE) = 6, 2, 4))
              WHEN 0 THEN 9 WHEN 1 THEN 11 WHEN 2 THEN 14 ELSE 16 END AS SLOT_HOUR
  FROM v LEFT JOIN W_CAL k ON k.D = v.PLANNED_DATE
)
SELECT d.WORK_ORDER_N * 10 + d.VISIT_K AS VISIT_N, d.WORK_ORDER_N, d.VISIT_K, d.WORK_TYPE, d.CUST_N, d.FAILED, d.FAIL_REASON, d.IS_BUSINESS,
       d.SLOT_DATE, DATEADD(hour, d.SLOT_HOUR, d.SLOT_DATE::TIMESTAMP_NTZ) AS SLOT_FROM,
       DATEADD(hour, d.SLOT_HOUR + 2, d.SLOT_DATE::TIMESTAMP_NTZ) AS SLOT_TO,
       -- Time on site: installs 1.5-3.5 h, repairs 0.5-2.5 h; a failed visit is short.
       ROUND(IFF(d.FAILED, 0.25 + 0.25 * SYN_U2(d.WORK_ORDER_N, d.VISIT_K, 'dur'),
                 IFF(d.WORK_TYPE = 'INSTALACAO', 1.5, 0.5) + 2.0 * SYN_U2(d.WORK_ORDER_N, d.VISIT_K, 'dur')), 2) AS DURATION_H,
       -- Arrival within the slot.
       DATEADD(minute, FLOOR(SYN_U2(d.WORK_ORDER_N, d.VISIT_K, 'arr') * 100)::INT, DATEADD(hour, d.SLOT_HOUR, d.SLOT_DATE::TIMESTAMP_NTZ)) AS ARRIVED_TS
FROM d;

-- A repair ticket is resolved when the technician closes the visit that fixed it
-- (10-40 minutes after leaving the customer, est.).
UPDATE W_TICKET t SET RESOLVED_TS = x.CLOSED_TS
FROM (
  SELECT w.TICKET_N,
         MAX(DATEADD(minute, ROUND(v.DURATION_H * 60 + 10 + 30 * SYN_U(v.VISIT_N, 'tclose'))::INT, v.ARRIVED_TS)) AS CLOSED_TS
  FROM W_WORK_ORDER w JOIN W_VISIT v ON v.WORK_ORDER_N = w.WORK_ORDER_N AND NOT v.FAILED
  WHERE w.WORK_TYPE = 'REPARACAO'
  GROUP BY 1
) x
WHERE t.TICKET_N = x.TICKET_N;

-- ----------------------------------------------------------------------------
-- Shipments: equipment ordered online or by phone is delivered by courier
-- (CTT Expresso); shop and agent orders hand it over at the counter. Fibre
-- routers and TV boxes come with the technician, so only SIM-only and handset
-- orders ship. Dates come from the courier timeline of the order (working days,
-- W_ORDER); ~3% need a second attempt.
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_SHIPMENT AS
WITH s AS (
  SELECT o.ORDER_N, o.CUST_N, o.SHIPPED_DATE, o.DELIVERED_DATE, o.SECOND_ATTEMPT,
         -- Tracking code serial: a permutation of the order number, so codes never repeat.
         LPAD(MOD(o.ORDER_N * 7919 + 13579, 100000000)::VARCHAR, 8, '0') AS SERIAL
  FROM W_ORDER o
  WHERE o.SHIPPED_DATE IS NOT NULL
), k AS (
  -- UPU S10 check digit: weights 8 6 4 2 3 5 9 7, 11 - (sum mod 11); 10 -> 0, 11 -> 5.
  SELECT s.*, 11 - MOD(SUBSTR(s.SERIAL, 1, 1)::INT * 8 + SUBSTR(s.SERIAL, 2, 1)::INT * 6 + SUBSTR(s.SERIAL, 3, 1)::INT * 4
                       + SUBSTR(s.SERIAL, 4, 1)::INT * 2 + SUBSTR(s.SERIAL, 5, 1)::INT * 3 + SUBSTR(s.SERIAL, 6, 1)::INT * 5
                       + SUBSTR(s.SERIAL, 7, 1)::INT * 9 + SUBSTR(s.SERIAL, 8, 1)::INT * 7, 11) AS C
  FROM s
)
SELECT k.ORDER_N AS SHIPMENT_N, k.ORDER_N, k.CUST_N, k.SECOND_ATTEMPT, k.SHIPPED_DATE,
       -- The date promised at dispatch is the first delivery attempt.
       COALESCE(ke.D, k.DELIVERED_DATE) AS ESTIMATED_DATE,
       k.DELIVERED_DATE,
       -- Tracking codes in the UPU S10 layout CTT uses (2 letters, 8-digit serial, check digit, PT).
       'DA' || k.SERIAL || CASE k.C WHEN 10 THEN '0' WHEN 11 THEN '5' ELSE k.C::VARCHAR END || 'PT' AS TRACKING_ID
FROM k
LEFT JOIN W_CAL kd ON kd.D = k.DELIVERED_DATE
LEFT JOIN W_CAL ke ON ke.IS_OFFICE_DAY AND ke.OFFICE_IDX = kd.OFFICE_IDX - IFF(k.SECOND_ATTEMPT, 1, 0);

CREATE OR REPLACE TABLE W_SHIPMENT_CHECKPOINT AS
SELECT sh.SHIPMENT_N * 10 + c.K AS CHECKPOINT_N, sh.SHIPMENT_N, c.K, c.MESSAGE,
       CASE c.K WHEN 1 THEN DATEADD(hour, 17, sh.SHIPPED_DATE::TIMESTAMP_NTZ)
                WHEN 2 THEN DATEADD(hour, 23, sh.SHIPPED_DATE::TIMESTAMP_NTZ)
                WHEN 3 THEN DATEADD(hour, 6, sh.DELIVERED_DATE::TIMESTAMP_NTZ)
                WHEN 4 THEN DATEADD(hour, 9, sh.DELIVERED_DATE::TIMESTAMP_NTZ)
                WHEN 5 THEN DATEADD(minute, 600 + FLOOR(SYN_U(sh.SHIPMENT_N, 'dlv') * 420)::INT, sh.DELIVERED_DATE::TIMESTAMP_NTZ)
                -- The failed attempt happened on the promised day.
                ELSE DATEADD(hour, 14, sh.ESTIMATED_DATE::TIMESTAMP_NTZ) END AS CHECKPOINT_TS,
       CASE c.K WHEN 2 THEN DATEADD(hour, 18, sh.ESTIMATED_DATE::TIMESTAMP_NTZ) END AS EXPECTED_TS
FROM W_SHIPMENT sh
JOIN (SELECT 1 AS K, 'Objeto aceite (expedidor SnowTelco, Carregado)' AS MESSAGE
      UNION ALL SELECT 2, 'Em trânsito'
      UNION ALL SELECT 3, 'Chegada ao centro de distribuição local'
      UNION ALL SELECT 4, 'Em distribuição'
      UNION ALL SELECT 5, 'Entregue'
      UNION ALL SELECT 6, 'Tentativa de entrega sem sucesso - destinatário ausente; nova tentativa no dia seguinte') c
  ON c.K <= 5 OR sh.SECOND_ATTEMPT;

-- ----------------------------------------------------------------------------
-- Abandoned carts: customers who clicked through a campaign and built a cart online
-- without ordering; carts expire after 30 days. The online shop shows the customer's own
-- offer to account holders only (02_world_45), so carts come from customers with an account
-- that day, as many as before (~6% of non-responding contacts overall, est.).
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_CART AS
WITH t AS (
  SELECT t.CUST_N, t.CAMPAIGN_N, t.CONTACT_DATE, cp.OFFER_CODE,
         DATEADD(day, FLOOR(SYN_U2(t.CUST_N, t.CAMPAIGN_N, 'cartd') * 10)::INT, t.CONTACT_DATE) AS CART_DATE,
         COALESCE(d.REG_DATE <= DATEADD(day, FLOOR(SYN_U2(t.CUST_N, t.CAMPAIGN_N, 'cartd') * 10)::INT, t.CONTACT_DATE), FALSE) AS EL_REG
  FROM W_CAMPAIGN_TARGET t JOIN W_CAMPAIGN cp ON cp.CAMPAIGN_N = t.CAMPAIGN_N JOIN W_DIGITAL_ID d ON d.CUST_N = t.CUST_N
  WHERE NOT t.RESPONDED
), c AS (
  SELECT t.* FROM t
  WHERE t.EL_REG AND SYN_U2(t.CUST_N, t.CAMPAIGN_N, 'cart') < (SELECT V FROM W_DIGITAL_TARGET WHERE K = 'CART_SHARE') / (SELECT AVG(EL_REG::INT) FROM t)
)
SELECT ROW_NUMBER() OVER (ORDER BY c.CUST_N, c.CART_DATE, c.CAMPAIGN_N) AS CART_N, c.CUST_N, c.CAMPAIGN_N, c.OFFER_CODE, c.CART_DATE,
       DATEADD(day, 30, c.CART_DATE) AS EXPIRES_DATE
FROM c JOIN W_CUST_LIFE cl ON cl.CUST_N = c.CUST_N
WHERE c.CART_DATE <= (SELECT END_DATE FROM W_PARAM) AND COALESCE(cl.CHURN_DATE, '9999-12-31') > c.CART_DATE;

-- Online orders and carts only from customers with an account that day (02_world_45).
SELECT IFF(N > 0, 'CHECK FAILED (orders): ' || N || ' online orders or carts from customers without an account that day',
           'online orders OK: every online order and cart comes from an account holder')
FROM (SELECT (SELECT COUNT(*) FROM W_ORDER o JOIN W_DIGITAL_ID d ON d.CUST_N = o.CUST_N
              WHERE o.SALES_CHANNEL = 2 AND NOT COALESCE(d.REG_DATE <= o.ORDER_DATE, FALSE))
           + (SELECT COUNT(*) FROM W_CART c JOIN W_DIGITAL_ID d ON d.CUST_N = c.CUST_N
              WHERE NOT COALESCE(d.REG_DATE <= c.CART_DATE, FALSE)) AS N);

SELECT IFF((SELECT COUNT(*) FROM W_ORDER_ITEM i LEFT JOIN W_ORDER o ON o.ORDER_N = i.ORDER_N WHERE o.ORDER_N IS NULL) > 0
             OR (SELECT COUNT(*) FROM W_ORDER WHERE ORDER_DATE > COMPLETED_DATE) > 0
             OR (SELECT COUNT(*) FROM W_ORDER o LEFT JOIN W_ORDER_ITEM i ON i.ORDER_N = o.ORDER_N WHERE i.ORDER_N IS NULL) > 0
             OR (SELECT COUNT(*) FROM W_VISIT v JOIN W_WORK_ORDER w ON w.WORK_ORDER_N = v.WORK_ORDER_N
                 WHERE v.SLOT_DATE < w.REQUESTED_ON OR v.SLOT_DATE > (SELECT END_DATE FROM W_PARAM)) > 0
             OR (SELECT COUNT(*) - COUNT(DISTINCT TRACKING_ID) FROM W_SHIPMENT) > 0
             OR (SELECT COUNT(*) FROM W_WORK_ORDER w JOIN W_TICKET t ON t.TICKET_N = w.TICKET_N
                 JOIN W_VISIT v ON v.WORK_ORDER_N = w.WORK_ORDER_N AND NOT v.FAILED
                 WHERE t.RESOLVED_TS < DATEADD(minute, ROUND(v.DURATION_H * 60)::INT, v.ARRIVED_TS)) > 0
             OR (SELECT COUNT(*) FROM W_VISIT v JOIN W_CAL k ON k.D = v.SLOT_DATE WHERE NOT k.IS_VISIT_DAY) > 0
             -- A storm or fire ticket never closes before the cut it reports is repaired.
             OR (SELECT COUNT(*) FROM W_TICKET t JOIN W_EVENT_CONTACT e ON e.CONTACT_N = t.TICKET_N
                 WHERE t.RESOLVED_TS < LEAST(e.DOWN_TO, DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM)))) > 0
             OR (SELECT COUNT(*) FROM W_SHIPMENT sh JOIN W_ORDER o ON o.ORDER_N = sh.ORDER_N JOIN W_CAL k ON k.D = sh.DELIVERED_DATE
                 WHERE NOT k.IS_OFFICE_DAY OR sh.DELIVERED_DATE > o.COMPLETED_DATE OR sh.SHIPPED_DATE < o.ORDER_DATE) > 0,
           'CHECK FAILED (orders): orders without items ' || (SELECT COUNT(*) FROM W_ORDER o LEFT JOIN W_ORDER_ITEM i ON i.ORDER_N = o.ORDER_N WHERE i.ORDER_N IS NULL)
             || ', visits out of range ' || (SELECT COUNT(*) FROM W_VISIT v JOIN W_WORK_ORDER w ON w.WORK_ORDER_N = v.WORK_ORDER_N
                                             WHERE v.SLOT_DATE < w.REQUESTED_ON OR v.SLOT_DATE > (SELECT END_DATE FROM W_PARAM))
             || ', visits on Sundays or holidays ' || (SELECT COUNT(*) FROM W_VISIT v JOIN W_CAL k ON k.D = v.SLOT_DATE WHERE NOT k.IS_VISIT_DAY)
             || ', deliveries off working days, after activation or before the order '
             || (SELECT COUNT(*) FROM W_SHIPMENT sh JOIN W_ORDER o ON o.ORDER_N = sh.ORDER_N JOIN W_CAL k ON k.D = sh.DELIVERED_DATE
                 WHERE NOT k.IS_OFFICE_DAY OR sh.DELIVERED_DATE > o.COMPLETED_DATE OR sh.SHIPPED_DATE < o.ORDER_DATE)
             || ', duplicate tracking codes ' || (SELECT COUNT(*) - COUNT(DISTINCT TRACKING_ID) FROM W_SHIPMENT)
             || ', repair tickets resolved before the visit ended ' || (SELECT COUNT(*) FROM W_WORK_ORDER w JOIN W_TICKET t ON t.TICKET_N = w.TICKET_N
                 JOIN W_VISIT v ON v.WORK_ORDER_N = w.WORK_ORDER_N AND NOT v.FAILED
                 WHERE t.RESOLVED_TS < DATEADD(minute, ROUND(v.DURATION_H * 60)::INT, v.ARRIVED_TS))
             || ', storm tickets closed before the repair ' || (SELECT COUNT(*) FROM W_TICKET t JOIN W_EVENT_CONTACT e ON e.CONTACT_N = t.TICKET_N
                 WHERE t.RESOLVED_TS < LEAST(e.DOWN_TO, DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM)))),
           'orders OK: ' || COUNT(*) || ' orders (' || COUNT_IF(ORDER_TYPE = 'ADESAO') || ' adesão, ' || COUNT_IF(ORDER_TYPE = 'ALTERACAO')
             || ' alteração, ' || COUNT_IF(ORDER_TYPE = 'ADICAO') || ' adição, ' || COUNT_IF(ORDER_TYPE = 'CESSACAO') || ' cessação), '
             || (SELECT COUNT(*) FROM W_ORDER_ITEM) || ' items; work orders ' || (SELECT COUNT(*) FROM W_WORK_ORDER) || ' ('
             || (SELECT COUNT_IF(WORK_TYPE = 'INSTALACAO') FROM W_WORK_ORDER) || ' installs), visits ' || (SELECT COUNT(*) FROM W_VISIT)
             || ' (first-visit success ' || (SELECT ROUND(100 * (1 - AVG(FIRST_FAILS::INT)), 1) FROM W_WORK_ORDER) || '%); shipments '
             || (SELECT COUNT(*) FROM W_SHIPMENT) || '; carts ' || (SELECT COUNT(*) FROM W_CART)
             || '; median install lead time ' || (SELECT MEDIAN(DATEDIFF(day, ORDER_DATE, COMPLETED_DATE)) FROM W_ORDER WHERE NEEDS_VISIT) || ' days')
FROM W_ORDER;
