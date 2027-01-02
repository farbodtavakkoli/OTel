-- =============================================================================
-- Semantic layer: incidents from outage to resolution (SV_ASSURANCE)
-- One row per service problem with what happened end to end: what took the service down
-- (the first alarm of a radio site, or the cables a storm or fire cut), the customers behind
-- it, the contacts and trouble tickets it raised with the minutes from detection, the
-- credits it cost, and how long the repair took. And one row per problem and customer.
--
-- The customers behind a fibre cut are traced on the plant: the termination boxes of its
-- distribution cables and of the street cabinets its feeder cables feed, then the routers
-- on those boxes when the cable was cut (RESOURCE_RELATIONSHIP 'Ligado à caixa de
-- terminação', valid at that moment). Since data release V5, SID also records the services
-- each problem hit (SERVICE_PROBLEM_HAS_AFFECTED_SERVICES): a radio site's mobile lines with
-- service while it was down, which it counts as ACCESSES_AFFECTED, and a fixed cut's accesses
-- with their TV and phone; their customers are behind the problem too, whether or not they
-- reported it or were credited. MEO's copper is the same.
-- A contact counts for a problem through its trouble ticket (FCT_CARE_CONTACT.TICKET_NUMBER).
-- CONTACTS_AFTER_15_MIN are the contacts that came 15 minutes or more after the problem was
-- raised: the ones a notice sent within 15 minutes of detection would have reached first.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_INCIDENT_CUSTOMER: one row per service problem and customer behind it: traced on the
-- fibre plant, known because they reported the problem or were credited for it, or a
-- customer of a service SID records the problem hitting.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_INCIDENT_CUSTOMER (
    PROBLEM_ID               NUMBER(38,0)  NOT NULL COMMENT 'Service problem (FCT_INCIDENT, FCT_NETWORK_PROBLEM)',
    CUSTOMER_ID              NUMBER(38,0)  NOT NULL COMMENT 'Customer behind it',
    NETWORK                  VARCHAR       NOT NULL COMMENT 'Network of the problem: Rede rádio, Fibra or Cobre',
    IMPACT_BASIS             VARCHAR       NOT NULL COMMENT 'How the customer is known: Rastreado na rede de fibra (behind a cut cable on the plant), Reportou (opened a trouble ticket), Creditado (credited for the outage) or Serviço afetado (only because SID records the problem hitting their service)',
    IS_TRACED                BOOLEAN       NOT NULL COMMENT 'TRUE when found behind a cut cable on the fibre plant',
    ACCESSES                 NUMBER(6,0)   COMMENT 'Fibre accesses of the customer behind the cut (traced customers)',
    IS_BUSINESS              BOOLEAN       NOT NULL COMMENT 'TRUE for a business customer',
    HAS_SLA                  BOOLEAN       NOT NULL COMMENT 'TRUE when the customer had a business SLA in force on the day the problem was raised',
    HAS_TICKET               BOOLEAN       NOT NULL COMMENT 'TRUE when the customer opened a trouble ticket about the problem',
    TICKETS                  NUMBER(6,0)   NOT NULL COMMENT 'Trouble tickets the customer opened about it',
    CONTACTS                 NUMBER(6,0)   NOT NULL COMMENT 'Contacts that opened those tickets, in any channel',
    FIRST_CONTACT_TS         TIMESTAMP_NTZ COMMENT 'The customer''s first contact about the problem, Lisbon time',
    MINUTES_TO_FIRST_CONTACT NUMBER(9,0)   COMMENT 'Minutes from the problem raised to that contact',
    FIRST_CONTACT_WINDOW     VARCHAR       COMMENT 'When that contact came after the problem was raised: Menos de 15 min, 15 a 60 min, 1 a 6 h, 6 a 24 h, 1 a 3 dias, Mais de 3 dias',
    FIRST_CONTACT_FROM_MIN   NUMBER(5,0)   COMMENT 'Start of that window in minutes after the problem was raised, to sort the windows: 0, 15, 60, 360, 1440 or 4320',
    FIRST_CONTACT_CHANNEL    VARCHAR       COMMENT 'Channel of that contact: Linha de apoio, App Snow, Loja, Chat, E-mail',
    IS_CREDITED              BOOLEAN       NOT NULL COMMENT 'TRUE when the customer was credited for more than 24 h without service (Lei 16/2022 art. 129.º)',
    CREDIT_EUR               NUMBER(12,2)  COMMENT 'Outage credits for this problem, EUR before VAT',
    CONSTRAINT PK_FCT_INCIDENT_CUSTOMER PRIMARY KEY (PROBLEM_ID, CUSTOMER_ID) RELY
) COMMENT = 'Customers behind each service problem: traced on the fibre plant, or known by their ticket or credit, with their contacts and credits'
AS
WITH box_down AS (
    -- The termination boxes a cut takes down: a distribution cable's box, or every box fed by a cut feeder's street cabinet.
    SELECT DISTINCT cc.PROBLEM_ID, IFF(cc.CABLE_KIND = 'Distribuição', fc.TERMINATION_BOX_CODE, d.TERMINATION_BOX_CODE) AS BOX_CODE, cc.CUT_TS
    FROM SID_ANALYTICS.SEMANTIC.FCT_CABLE_CUT cc
    JOIN SID_ANALYTICS.SEMANTIC.FCT_FIBRE_CABLE fc ON fc.CABLE_ID = cc.CABLE_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_FIBRE_CABLE d
      ON cc.CABLE_KIND = 'Alimentação' AND d.CABLE_KIND = 'Distribuição' AND d.CABINET_CODE = fc.CABINET_CODE
), traced AS (
    -- The routers on those boxes when the cable was cut, and their customers.
    SELECT b.PROBLEM_ID, dv.CUSTOMER_ID, COUNT(DISTINCT dv.ACCESS_ID) AS ACCESSES
    FROM box_down b
    JOIN SID_ANALYTICS.COMMON.ROOT_ENTITY re ON re.ID = b.BOX_CODE
    JOIN SID_CORE.RESOURCE.RESOURCE_RELATIONSHIP rr
      ON rr.TYPE = 'Ligado à caixa de terminação' AND rr.RESOURCE2_ID = re.ROOT_ENTITY_ID
     AND rr.VALID_FOR_START_DATE_TIME <= b.CUT_TS AND (rr.VALID_FOR_END_DATE_TIME IS NULL OR rr.VALID_FOR_END_DATE_TIME > b.CUT_TS)
    JOIN SID_ANALYTICS.SEMANTIC.FCT_DEVICE dv ON dv.DEVICE_ID = rr.RESOURCE_ID
    WHERE dv.CUSTOMER_ID IS NOT NULL
    GROUP BY 1, 2
), reported AS (
    SELECT t.NETWORK_PROBLEM_ID AS PROBLEM_ID, t.CUSTOMER_ID, COUNT(DISTINCT t.TICKET_ID) AS TICKETS, COUNT(c.CONTACT_ID) AS CONTACTS,
           MIN(c.START_TS) AS FIRST_CONTACT_TS, MIN_BY(c.CHANNEL, c.START_TS) AS FIRST_CHANNEL
    FROM SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET t
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT c ON c.TICKET_NUMBER = t.TICKET_NUMBER
    WHERE t.NETWORK_PROBLEM_ID IS NOT NULL AND t.CUSTOMER_ID IS NOT NULL
    GROUP BY 1, 2
), credited AS (
    SELECT PROBLEM_ID, CUSTOMER_ID, SUM(AMOUNT_EUR) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_SERVICE_CREDIT
    WHERE CREDIT_KIND = 'Indisponibilidade' AND PROBLEM_ID IS NOT NULL AND CUSTOMER_ID IS NOT NULL
    GROUP BY 1, 2
), served AS (
    -- The customers of the services SID records each problem hitting (data release V5 on).
    SELECT a.PROBLEM_ID, ap.CUSTOMER_ID
    FROM SID_CORE.SERVICE.SERVICE_PROBLEM_HAS_AFFECTED_SERVICES a
    JOIN SID_CORE.SERVICE.PRODUCT_REALIZED_AS_CF_SERVICE pc ON pc.CUSTOMER_FACING_SERVICE_ID = a.AFFECTED_SERVICES_ID
    JOIN SID_ANALYTICS.PRODUCT.ATOMIC_PRODUCT ap ON ap.ATOMIC_PRODUCT_ID = pc.PRODUCT_ID
    WHERE ap.CUSTOMER_ID IS NOT NULL
    GROUP BY 1, 2
), k AS (
    SELECT PROBLEM_ID, CUSTOMER_ID FROM traced
    UNION SELECT PROBLEM_ID, CUSTOMER_ID FROM reported
    UNION SELECT PROBLEM_ID, CUSTOMER_ID FROM credited
    UNION SELECT PROBLEM_ID, CUSTOMER_ID FROM served
), sla AS (
    SELECT CUSTOMER_ID, START_DATE, END_DATE FROM SID_ANALYTICS.SEMANTIC.DIM_SLA
), x AS (
    SELECT k.PROBLEM_ID, k.CUSTOMER_ID, p.NETWORK, p.RAISED_DATE,
           IFF(r.FIRST_CONTACT_TS IS NULL, NULL, GREATEST(DATEDIFF(minute, p.RAISED_TS, r.FIRST_CONTACT_TS), 0)) AS MINUTES
    FROM k JOIN SID_ANALYTICS.SEMANTIC.FCT_NETWORK_PROBLEM p ON p.PROBLEM_ID = k.PROBLEM_ID
    LEFT JOIN reported r ON r.PROBLEM_ID = k.PROBLEM_ID AND r.CUSTOMER_ID = k.CUSTOMER_ID
)
SELECT x.PROBLEM_ID, x.CUSTOMER_ID, x.NETWORK,
       CASE WHEN tr.CUSTOMER_ID IS NOT NULL THEN 'Rastreado na rede de fibra' WHEN r.CUSTOMER_ID IS NOT NULL THEN 'Reportou'
            WHEN cr.CUSTOMER_ID IS NOT NULL THEN 'Creditado' ELSE 'Serviço afetado' END,
       tr.CUSTOMER_ID IS NOT NULL, tr.ACCESSES, COALESCE(dc.IS_BUSINESS, FALSE),
       EXISTS (SELECT 1 FROM sla s WHERE s.CUSTOMER_ID = x.CUSTOMER_ID AND s.START_DATE <= x.RAISED_DATE AND (s.END_DATE IS NULL OR s.END_DATE >= x.RAISED_DATE)),
       r.CUSTOMER_ID IS NOT NULL, COALESCE(r.TICKETS, 0), COALESCE(r.CONTACTS, 0), r.FIRST_CONTACT_TS, x.MINUTES,
       CASE WHEN x.MINUTES IS NULL THEN NULL WHEN x.MINUTES < 15 THEN 'Menos de 15 min' WHEN x.MINUTES < 60 THEN '15 a 60 min'
            WHEN x.MINUTES < 360 THEN '1 a 6 h' WHEN x.MINUTES < 1440 THEN '6 a 24 h' WHEN x.MINUTES < 4320 THEN '1 a 3 dias' ELSE 'Mais de 3 dias' END,
       CASE WHEN x.MINUTES IS NULL THEN NULL WHEN x.MINUTES < 15 THEN 0 WHEN x.MINUTES < 60 THEN 15 WHEN x.MINUTES < 360 THEN 60
            WHEN x.MINUTES < 1440 THEN 360 WHEN x.MINUTES < 4320 THEN 1440 ELSE 4320 END,
       r.FIRST_CHANNEL, cr.CUSTOMER_ID IS NOT NULL, cr.EUR
FROM x
LEFT JOIN traced tr ON tr.PROBLEM_ID = x.PROBLEM_ID AND tr.CUSTOMER_ID = x.CUSTOMER_ID
LEFT JOIN reported r ON r.PROBLEM_ID = x.PROBLEM_ID AND r.CUSTOMER_ID = x.CUSTOMER_ID
LEFT JOIN credited cr ON cr.PROBLEM_ID = x.PROBLEM_ID AND cr.CUSTOMER_ID = x.CUSTOMER_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER dc ON dc.CUSTOMER_ID = x.CUSTOMER_ID;

-- -----------------------------------------------------------------------------
-- FCT_INCIDENT: one row per service problem, from outage to resolution: root cause, the
-- customers and accesses behind it, the contacts and tickets with the minutes from
-- detection, the credits and the repair.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_INCIDENT (
    PROBLEM_ID                NUMBER(38,0)  NOT NULL COMMENT 'SID ServiceProblem ID (FCT_NETWORK_PROBLEM)',
    PROBLEM_NUMBER            VARCHAR       NOT NULL COMMENT 'Problem identifier, e.g. SP-20260128-F2510',
    NETWORK                   VARCHAR       NOT NULL COMMENT 'Rede rádio, Fibra or Cobre (MEO''s wholesale ADSL)',
    PROBLEM_KIND              VARCHAR       NOT NULL COMMENT 'Indisponibilidade de site or Corte de rede fixa',
    SITE_CODE                 VARCHAR       COMMENT 'Radio site out of service',
    OLT_CODE                  VARCHAR       COMMENT 'OLT area of a fibre cut',
    MUNICIPALITY              VARCHAR,
    DISTRICT                  VARCHAR       NOT NULL,
    EVENT                     VARCHAR       COMMENT 'Real event behind it, e.g. Tempestade Kristin, Apagão ibérico de 28/04/2025; NULL for a fault of its own',
    EVENT_KIND                VARCHAR       COMMENT 'Apagão, Tempestade or Incêndio',
    ROOT_CAUSE                VARCHAR       NOT NULL COMMENT 'What took the service down: the first alarm''s specific problem at a radio site (e.g. Falha de alimentação da rede elétrica), Cabo de alimentação cortado, Cabo de distribuição cortado, or Rede de cobre da MEO',
    ROOT_CAUSE_GROUP          VARCHAR       NOT NULL COMMENT 'Energia, Transmissão, Equipamento, Temperatura, Cabo de alimentação, Cabo de distribuição, Cobre (MEO) or Sem alarme',
    ALARMS                    NUMBER(6,0)   NOT NULL COMMENT 'Alarms SID links to the problem (radio sites)',
    FIRST_ALARM_TS            TIMESTAMP_NTZ COMMENT 'First of those alarms, Lisbon time',
    RAISED_TS                 TIMESTAMP_NTZ NOT NULL COMMENT 'First cut or outage, Lisbon time',
    CLEARED_TS                TIMESTAMP_NTZ COMMENT 'Service back, Lisbon time; NULL while open',
    RAISED_DATE               DATE          NOT NULL,
    RAISED_MONTH              DATE          COMMENT 'Month raised; NULL before the reporting calendar starts',
    HOURS_TO_RESTORE          NUMBER(9,1)   COMMENT 'Hours from raised to cleared',
    IS_OPEN                   BOOLEAN       NOT NULL COMMENT 'TRUE when still open at the end of the data',
    IS_OVER_24H               BOOLEAN       NOT NULL COMMENT 'TRUE when the outage lasted more than 24 hours, the threshold of the legal credit (FALSE while still open)',
    CABLES_CUT                NUMBER(6,0)   NOT NULL COMMENT 'Fibre cables cut',
    FEEDER_CABLES_CUT         NUMBER(6,0)   NOT NULL COMMENT 'Of them, feeder cables (each takes a whole street cabinet down)',
    BOXES_DOWN                NUMBER(9,0)   NOT NULL COMMENT 'Termination boxes behind the cut cables',
    REPAIR_WORK_ORDERS        NUMBER(6,0)   NOT NULL COMMENT 'Cable repair work orders',
    ACCESSES_AFFECTED         NUMBER(9,0)   COMMENT 'As SID records it: fixed accesses cut, or the mobile lines homed on the site with service while it was down',
    CUSTOMERS_TRACED          NUMBER(9,0)   COMMENT 'Fibre: customers behind the cut on the plant; NULL for radio sites and copper, which SID does not trace',
    BUSINESS_CUSTOMERS_TRACED NUMBER(9,0)   COMMENT 'Of them, business customers',
    SLA_CUSTOMERS_TRACED      NUMBER(9,0)   COMMENT 'Of them, customers with a business SLA in force',
    CUSTOMERS_REPORTING       NUMBER(9,0)   NOT NULL COMMENT 'Customers who opened a trouble ticket about it',
    TICKETS                   NUMBER(9,0)   NOT NULL COMMENT 'Trouble tickets about it',
    CONTACTS                  NUMBER(9,0)   NOT NULL COMMENT 'Contacts that opened those tickets, in any channel',
    CONTACTS_FIRST_HOUR       NUMBER(9,0)   NOT NULL COMMENT 'Of them, in the first hour after the problem was raised',
    CONTACTS_AFTER_15_MIN     NUMBER(9,0)   NOT NULL COMMENT 'Of them, 15 minutes or more after it was raised: those a notice sent within 15 minutes would have reached first',
    MEDIAN_MINUTES_TO_CONTACT NUMBER(9,0)   COMMENT 'Median minutes from the problem raised to a contact about it',
    HELPLINE_CALLS            NUMBER(9,0)   NOT NULL COMMENT 'Of the contacts, calls to the helpline (Linha de apoio)',
    HELPLINE_HANDLE_HOURS     NUMBER(9,1)   NOT NULL COMMENT 'Agent hours those calls took (handle time)',
    CREDITED_CUSTOMERS        NUMBER(9,0)   NOT NULL COMMENT 'Customers credited for more than 24 h without service',
    CREDITS_EUR               NUMBER(12,2)  NOT NULL COMMENT 'Outage credits it cost, EUR before VAT',
    LATITUDE                  FLOAT         COMMENT 'Where the problem is mapped: the radio site, or the central office of the cut''s OLT',
    LONGITUDE                 FLOAT,
    H3_R7                     VARCHAR       COMMENT 'H3 cell of that place at resolution 7 (about 5 km2)',
    CONSTRAINT PK_FCT_INCIDENT PRIMARY KEY (PROBLEM_ID) RELY
) COMMENT = 'Incidents from outage to resolution: root cause, customers behind them, contacts and tickets with the minutes from detection, credits and repair'
AS
WITH alarm AS (
    SELECT u.PROBLEM_ID, COUNT(*) AS N, MIN(a.RAISED_TS) AS FIRST_TS,
           MIN_BY(a.SPECIFIC_PROBLEM, a.RAISED_TS) AS FIRST_PROBLEM, MIN_BY(a.PROBABLE_CAUSE, a.RAISED_TS) AS FIRST_CAUSE
    FROM SID_CORE.SERVICE.SERVICE_PROBLEM_HAS_UNDERLYING_ALARMS u
    JOIN SID_ANALYTICS.SEMANTIC.FCT_NETWORK_ALARM a ON a.ALARM_ID = u.UNDERLYING_ALARMS_ID
    GROUP BY 1
), cut AS (
    SELECT cc.PROBLEM_ID, COUNT(DISTINCT cc.REPAIR_WORK_ORDER) AS WORK_ORDERS,
           COUNT(DISTINCT IFF(cc.CABLE_KIND = 'Distribuição', fc.TERMINATION_BOX_CODE, d.TERMINATION_BOX_CODE)) AS BOXES
    FROM SID_ANALYTICS.SEMANTIC.FCT_CABLE_CUT cc
    JOIN SID_ANALYTICS.SEMANTIC.FCT_FIBRE_CABLE fc ON fc.CABLE_ID = cc.CABLE_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_FIBRE_CABLE d
      ON cc.CABLE_KIND = 'Alimentação' AND d.CABLE_KIND = 'Distribuição' AND d.CABINET_CODE = fc.CABINET_CODE
    GROUP BY 1
), contact AS (
    SELECT t.NETWORK_PROBLEM_ID AS PROBLEM_ID, COUNT(*) AS N,
           COUNT_IF(DATEDIFF(minute, p.RAISED_TS, c.START_TS) < 60) AS FIRST_HOUR,
           COUNT_IF(DATEDIFF(minute, p.RAISED_TS, c.START_TS) >= 15) AS AFTER_15,
           MEDIAN(GREATEST(DATEDIFF(minute, p.RAISED_TS, c.START_TS), 0)) AS MEDIAN_MIN,
           COUNT_IF(c.CHANNEL = 'Linha de apoio') AS CALLS,
           COALESCE(SUM(IFF(c.CHANNEL = 'Linha de apoio', c.CALL_HANDLE_SECONDS, 0)), 0) / 3600 AS HANDLE_HOURS
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT c
    JOIN SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET t ON t.TICKET_NUMBER = c.TICKET_NUMBER
    JOIN SID_ANALYTICS.SEMANTIC.FCT_NETWORK_PROBLEM p ON p.PROBLEM_ID = t.NETWORK_PROBLEM_ID
    GROUP BY 1
), cust AS (
    SELECT PROBLEM_ID, COUNT_IF(IS_TRACED) AS TRACED, COUNT_IF(IS_TRACED AND IS_BUSINESS) AS TRACED_BUSINESS,
           COUNT_IF(IS_TRACED AND HAS_SLA) AS TRACED_SLA, COUNT_IF(HAS_TICKET) AS REPORTING,
           COUNT_IF(IS_CREDITED) AS CREDITED, COALESCE(SUM(CREDIT_EUR), 0) AS CREDIT_EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_INCIDENT_CUSTOMER
    GROUP BY 1
)
SELECT p.PROBLEM_ID, p.PROBLEM_NUMBER, p.NETWORK, p.PROBLEM_KIND, p.SITE_CODE, p.OLT_CODE, p.MUNICIPALITY, p.DISTRICT, p.EVENT, p.EVENT_KIND,
       CASE WHEN p.NETWORK = 'Cobre' THEN 'Rede de cobre da MEO'
            WHEN p.NETWORK = 'Fibra' THEN IFF(p.FEEDER_CABLES_CUT > 0, 'Cabo de alimentação cortado', 'Cabo de distribuição cortado')
            ELSE COALESCE(a.FIRST_PROBLEM, 'Sem alarme associado') END,
       CASE WHEN p.NETWORK = 'Cobre' THEN 'Cobre (MEO)'
            WHEN p.NETWORK = 'Fibra' THEN IFF(p.FEEDER_CABLES_CUT > 0, 'Cabo de alimentação', 'Cabo de distribuição')
            WHEN a.FIRST_CAUSE = 'powerProblem' THEN 'Energia'
            WHEN a.FIRST_CAUSE = 'lossOfSignal' THEN 'Transmissão'
            WHEN a.FIRST_CAUSE IN ('equipmentMalfunction', 'unavailable') THEN 'Equipamento'
            WHEN a.FIRST_CAUSE = 'temperatureUnacceptable' THEN 'Temperatura'
            ELSE 'Sem alarme' END,
       COALESCE(a.N, 0), a.FIRST_TS, p.RAISED_TS, p.CLEARED_TS, p.RAISED_DATE, p.RAISED_MONTH, p.DURATION_HOURS, p.IS_OPEN,
       COALESCE(p.DURATION_HOURS > 24, FALSE),
       COALESCE(p.CABLES_CUT, 0), COALESCE(p.FEEDER_CABLES_CUT, 0), COALESCE(cu.BOXES, 0), COALESCE(cu.WORK_ORDERS, 0),
       p.ACCESSES_AFFECTED,
       IFF(p.NETWORK = 'Fibra', COALESCE(c.TRACED, 0), NULL), IFF(p.NETWORK = 'Fibra', COALESCE(c.TRACED_BUSINESS, 0), NULL),
       IFF(p.NETWORK = 'Fibra', COALESCE(c.TRACED_SLA, 0), NULL),
       COALESCE(c.REPORTING, 0), p.TICKETS_LINKED, COALESCE(ct.N, 0), COALESCE(ct.FIRST_HOUR, 0), COALESCE(ct.AFTER_15, 0), ct.MEDIAN_MIN,
       COALESCE(ct.CALLS, 0), ROUND(COALESCE(ct.HANDLE_HOURS, 0), 1), COALESCE(c.CREDITED, 0), COALESCE(c.CREDIT_EUR, 0),
       p.LATITUDE, p.LONGITUDE, p.H3_R7
FROM SID_ANALYTICS.SEMANTIC.FCT_NETWORK_PROBLEM p
LEFT JOIN alarm a ON a.PROBLEM_ID = p.PROBLEM_ID
LEFT JOIN cut cu ON cu.PROBLEM_ID = p.PROBLEM_ID
LEFT JOIN contact ct ON ct.PROBLEM_ID = p.PROBLEM_ID
LEFT JOIN cust c ON c.PROBLEM_ID = p.PROBLEM_ID;
