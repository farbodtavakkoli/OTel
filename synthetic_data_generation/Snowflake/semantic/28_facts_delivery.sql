-- =============================================================================
-- Semantic layer: service delivery facts (SV_DELIVERY)
-- From order to activation, rebuilt from SID: every customer product order (sign-ups, service
-- additions, plan changes and cancellations) with its sales channel and seller, the service order
-- that realises it (one item per customer-facing service), the orders in flight at each month
-- end with the stage they were in, and the installation and repair work orders with every
-- technician visit (appointment) and its outcome.
--
-- SID keeps only orders that completed by the end of the data (every order and work order is
-- 'Concluída'), so an order counts when it completes: an order placed in the last days that was
-- still open at the end is not in SID. The month-end pipeline is rebuilt from the order, service
-- order, work order and visit timestamps; it misses only orders that took longer than the time
-- left to the end of the data (sign-ups take at most 33 days), so the latest months can be short.
-- A work order is dated when its work was done, a visit by its slot. Times are Lisbon wall-clock
-- (a visit's slot is the address's local time, an hour earlier in the Azores).
-- Known generator defects, kept visible rather than repaired here: 2,304 visits are dated as
-- booked after their slot began (BOOKED_TS NULL), and 21,945 same-day sign-ups have a service
-- order opened between 18:00 and 21:00 but completed at 18:00, before it opened
-- (PROVISIONING_HOURS NULL).
-- Month keys are NULL outside the reporting calendar (DIM_MONTH starts in October 2024).
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_ORDER: one row per customer product order (CustomerProductOrder 'ENC-'), with the
-- customer, the sales channel and seller, the offering ordered, how long it took against the
-- date the customer asked for, and the service order and installation behind it.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_ORDER (
    ORDER_ID               NUMBER(38,0)  NOT NULL COMMENT 'SID CustomerProductOrder ID',
    ORDER_NUMBER           VARCHAR       NOT NULL COMMENT 'Order number, e.g. ENC-2026-000123456',
    ORDER_TYPE             VARCHAR       NOT NULL COMMENT 'Adesão (new subscription), Adição de serviço (add-on or extra line), Alteração de tarifário (plan change) or Cessação (cancellation)',
    CUSTOMER_ID            NUMBER(38,0)  NOT NULL COMMENT 'Customer who ordered',
    OFFERING_ID            NUMBER(38,0)  COMMENT 'Product offering ordered (the first subscription''s, for an order of several)',
    SALES_CHANNEL          VARCHAR       NOT NULL COMMENT 'Loja online e app, Televendas, Loja SnowTelco, Gestor de conta empresarial, Agentes e revendedores or Venda porta-a-porta',
    IS_DIGITAL_CHANNEL     BOOLEAN       NOT NULL COMMENT 'TRUE when ordered in the online shop or the app',
    SELLER_ID              NUMBER(38,0)  COMMENT 'Sales agent who sold it (an account manager or a salesperson), when SID names one',
    SELLER_POSITION        VARCHAR       COMMENT 'Sales agent''s position, e.g. Gestor de grandes contas - Norte or Vendedora - Agente SnowTelco Amadora 2',
    SELLER_ROLE            VARCHAR       COMMENT 'Gestor de grandes contas, Gestor de conta PME or Vendedor',
    IS_FROM_LEAD           BOOLEAN       NOT NULL COMMENT 'TRUE when the order came from a sales lead (a campaign response, an inbound request or a new customer''s first order)',
    PRIORITY               NUMBER(2,0)   COMMENT 'Assigned priority: 2 (business customers) or 4',
    SUBSCRIPTIONS          NUMBER(9,0)   NOT NULL COMMENT 'Subscriptions the order acts on (product offering order items)',
    LINES                  NUMBER(9,0)   NOT NULL COMMENT 'Lines (product order items)',
    ORDERED_TS             TIMESTAMP_NTZ NOT NULL COMMENT 'When the order was placed',
    ORDER_DATE             DATE          NOT NULL COMMENT 'Day the order was placed',
    REQUESTED_DATE         DATE          COMMENT 'Day the customer asked for (for a cancellation, the end of the notice period)',
    COMPLETED_DATE         DATE          NOT NULL COMMENT 'Day the order completed (services active, or ceased for a cancellation)',
    COMPLETED_MONTH        DATE          COMMENT 'Month the order completed; NULL before the reporting calendar starts',
    LEAD_DAYS              NUMBER(5,0)   NOT NULL COMMENT 'Days from order to completion',
    IS_LATE                BOOLEAN       NOT NULL COMMENT 'TRUE when it completed after the day the customer asked for',
    DAYS_LATE              NUMBER(5,0)   COMMENT 'Days after the requested day; NULL when on time',
    SERVICE_ORDER_ID       NUMBER(38,0)  COMMENT 'Service order that realises it (ServiceOrder)',
    SERVICE_ORDER_NUMBER   VARCHAR       COMMENT 'Service order number, e.g. OS-2026-000123456',
    SERVICE_START_TS       TIMESTAMP_NTZ COMMENT 'When provisioning started (the service order was created)',
    SERVICE_END_TS         TIMESTAMP_NTZ COMMENT 'When the service order completed',
    PROVISIONING_HOURS     NUMBER(9,1)   COMMENT 'Hours from the service order''s start to its end; NULL where SID ends it before it starts (same-day sign-ups whose service order opened after 18:00 and completed at 18:00, a known generator defect)',
    SERVICES               NUMBER(9,0)   COMMENT 'Customer-facing services in the service order',
    NEEDS_INSTALLATION     BOOLEAN       NOT NULL COMMENT 'TRUE when a technician installed it at the customer''s address (fibre or satellite TV)',
    INSTALL_WORK_ORDER_ID  NUMBER(38,0)  COMMENT 'Installation work order (WorkOrder ''OT-'')',
    INSTALL_VISITS         NUMBER(2,0)   COMMENT 'Technician visits the installation took (1 or 2)',
    STATUS                 VARCHAR       NOT NULL COMMENT 'Concluída (every order in SID)',
    CONSTRAINT PK_FCT_ORDER PRIMARY KEY (ORDER_ID) RELY
) COMMENT = 'Customer product orders (CustomerProductOrder): type, channel, seller, offering, lead time against the requested date, service order and installation'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), cust AS (
    -- The customer and, for orders a sales agent sold, the agent (PartyRoleInvolvedInCustomerProductOrder).
    SELECT p.CUSTOMER_PRODUCT_ORDER_ID AS ORDER_ID,
           MAX(c.CUSTOMER_ID) AS CUSTOMER_ID, MAX(a.SALES_AGENT_ID) AS SELLER_ID
    FROM SID_CORE.CUSTOMER.PARTY_ROLE_INVOLVED_IN_CUSTOMER_PRODUCT_ORDER p
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = p.PARTY_ROLE2_ID
    LEFT JOIN SID_CORE.MARKET_SALES.SALES_AGENT a ON a.SALES_AGENT_ID = p.PARTY_ROLE2_ID
    GROUP BY 1
), offer AS (
    SELECT oi.CUSTOMER_PRODUCT_ORDER_ID AS ORDER_ID, COUNT(*) AS SUBSCRIPTIONS,
           MIN_BY(oi.PRODUCT_OFFERING_SPECIFICATION_ID, oi.CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM_ID) AS OFFERING_ID
    FROM SID_ANALYTICS.CUSTOMER.CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM oi
    GROUP BY 1
), line AS (
    -- Lines, and the service order their items reference (one per order).
    SELECT oi.CUSTOMER_PRODUCT_ORDER_ID AS ORDER_ID, COUNT(*) AS LINES, MAX(sc.SERVICE_ORDER_ID) AS SERVICE_ORDER_ID
    FROM SID_ANALYTICS.CUSTOMER.CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM oi
    JOIN SID_CORE.CUSTOMER.CUSTOMER_PRODUCT_ORDER_ITEM pi ON pi.CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM_ID = oi.CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM_ID
    LEFT JOIN SID_CORE.CUSTOMER.CUST_PROD_ORDER_ITEM_REFERENCES_SERVICE_O_ITEM r ON r.CUSTOMER_PRODUCT_ORDER_ITEM_ID = pi.CUSTOMER_PRODUCT_ORDER_ITEM_ID
    LEFT JOIN SID_CORE.SERVICE.SERVICE_ORDER_COMPRISED_OF sc ON sc.SERVICE_ORDER_ITEM_ID = r.SERVICE_ORDER_ITEM_ID
    GROUP BY 1
), svc AS (
    SELECT so.SERVICE_ORDER_ID, so.ID AS SERVICE_ORDER_NUMBER, so.START_DATE, so.END_DATE, COUNT(sc.SERVICE_ORDER_ITEM_ID) AS SERVICES
    FROM SID_ANALYTICS.SERVICE.SERVICE_ORDER so
    LEFT JOIN SID_CORE.SERVICE.SERVICE_ORDER_COMPRISED_OF sc ON sc.SERVICE_ORDER_ID = so.SERVICE_ORDER_ID
    GROUP BY 1, 2, 3, 4
), install AS (
    -- An installation work order references the service order it installs.
    SELECT r.RELATED_BUSINESS_INTERACTION_ID AS SERVICE_ORDER_ID, MIN(w.WORK_ORDER_ID) AS WORK_ORDER_ID,
           MAX(IFF(w.DESCRIPTION LIKE '%| 2 visitas%', 2, 1)) AS VISITS
    FROM SID_CORE.COMMON.BUSINESS_INTERACTION_REFERENCES r
    JOIN SID_ANALYTICS.COMMON.WORK_ORDER w ON w.WORK_ORDER_ID = r.BUSINESS_INTERACTION_ID
    WHERE w.ID LIKE 'OT-%' AND w.DESCRIPTION LIKE 'Instalação%'
    GROUP BY 1
)
SELECT o.CUSTOMER_PRODUCT_ORDER_ID, o.ID, o.TYPE, cu.CUSTOMER_ID, ofr.OFFERING_ID,
       ch.NAME, ch.NAME = 'Loja online e app',
       cu.SELLER_ID, ag.NAME,
       CASE WHEN ag.NAME ILIKE 'Gestor% de grandes contas%' THEN 'Gestor de grandes contas'
            WHEN ag.NAME ILIKE 'Gestor% de conta PME%' THEN 'Gestor de conta PME'
            WHEN ag.NAME ILIKE 'Vendedor%' THEN 'Vendedor' END,
       o.SALES_LEAD_ID IS NOT NULL, TRY_TO_NUMBER(o.ASSIGNED_PRIORITY),
       COALESCE(ofr.SUBSCRIPTIONS, 0), COALESCE(li.LINES, 0),
       o.REQUESTED_START_DATE, o.REQUESTED_START_DATE::DATE, o.REQUESTED_COMPLETION_DATE::DATE,
       o.EXPECTED_COMPLETION_DATE::DATE,
       IFF(DATE_TRUNC(month, o.EXPECTED_COMPLETION_DATE) >= cal.FIRST_MONTH, DATE_TRUNC(month, o.EXPECTED_COMPLETION_DATE)::DATE, NULL),
       DATEDIFF(day, o.REQUESTED_START_DATE::DATE, o.EXPECTED_COMPLETION_DATE::DATE),
       COALESCE(o.EXPECTED_COMPLETION_DATE::DATE > o.REQUESTED_COMPLETION_DATE::DATE, FALSE),
       NULLIF(GREATEST(DATEDIFF(day, o.REQUESTED_COMPLETION_DATE::DATE, o.EXPECTED_COMPLETION_DATE::DATE), 0), 0),
       sv.SERVICE_ORDER_ID, sv.SERVICE_ORDER_NUMBER, sv.START_DATE, sv.END_DATE,
       IFF(sv.END_DATE >= sv.START_DATE, ROUND(DATEDIFF(minute, sv.START_DATE, sv.END_DATE) / 60, 1), NULL), sv.SERVICES,
       ins.WORK_ORDER_ID IS NOT NULL, ins.WORK_ORDER_ID, ins.VISITS, o.STATUS
FROM SID_ANALYTICS.CUSTOMER.CUSTOMER_PRODUCT_ORDER o
CROSS JOIN cal
JOIN cust cu ON cu.ORDER_ID = o.CUSTOMER_PRODUCT_ORDER_ID AND cu.CUSTOMER_ID IS NOT NULL
JOIN SID_ANALYTICS.MARKET_SALES.SALES_CHANNEL ch ON ch.SALES_CHANNEL_ID = o.SALES_CHANNEL_ID
LEFT JOIN SID_ANALYTICS.MARKET_SALES.SALES_AGENT ag ON ag.SALES_AGENT_ID = cu.SELLER_ID
LEFT JOIN offer ofr ON ofr.ORDER_ID = o.CUSTOMER_PRODUCT_ORDER_ID
LEFT JOIN line li ON li.ORDER_ID = o.CUSTOMER_PRODUCT_ORDER_ID
LEFT JOIN svc sv ON sv.SERVICE_ORDER_ID = li.SERVICE_ORDER_ID
LEFT JOIN install ins ON ins.SERVICE_ORDER_ID = li.SERVICE_ORDER_ID;

-- -----------------------------------------------------------------------------
-- FCT_ORDER_SERVICE: one row per service order item, the customer-facing service an order
-- adds, removes or changes (ServiceOrderItem), dated by its order's completion.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_ORDER_SERVICE (
    SERVICE_ITEM_ID   NUMBER(38,0)  NOT NULL COMMENT 'SID ServiceOrderItem ID',
    ORDER_ID          NUMBER(38,0)  NOT NULL COMMENT 'Customer product order the item realises',
    SERVICE_KIND      VARCHAR       NOT NULL COMMENT 'Customer-facing service specification: Serviço móvel (voz, SMS e dados), Acesso à internet fixa, Serviço de voz fixa, Serviço de televisão, Pacote de canais premium or Serviço de streaming',
    SERVICE_ACTION    VARCHAR       NOT NULL COMMENT 'Adicionar (activated), Remover (ceased), Alterar (changed) or Sem alteração',
    CONSTRAINT PK_FCT_ORDER_SERVICE PRIMARY KEY (SERVICE_ITEM_ID) RELY
) COMMENT = 'Service order items (ServiceOrderItem): each customer-facing service an order activates, ceases or changes'
AS
SELECT i.SERVICE_ORDER_ITEM_ID, o.ORDER_ID, spec.NAME, i.ACTION
FROM SID_ANALYTICS.SERVICE.SERVICE_ORDER_ITEM i
JOIN SID_CORE.SERVICE.SERVICE_ORDER_COMPRISED_OF sc ON sc.SERVICE_ORDER_ITEM_ID = i.SERVICE_ORDER_ITEM_ID
JOIN SID_ANALYTICS.SEMANTIC.FCT_ORDER o ON o.SERVICE_ORDER_ID = sc.SERVICE_ORDER_ID
JOIN SID_ANALYTICS.COMMON.ROOT_ENTITY spec ON spec.ROOT_ENTITY_ID = i.SERVICE_SPECIFICATION_ID;

-- -----------------------------------------------------------------------------
-- FCT_FIELD_WORK_ORDER: one row per installation or repair work order at a customer's address
-- (WorkOrder 'OT-'), with the contractor and technicians, the target date, how many visits it
-- took and why a first visit failed, and the order or trouble ticket behind it.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_FIELD_WORK_ORDER (
    WORK_ORDER_ID       NUMBER(38,0)  NOT NULL COMMENT 'SID WorkOrder ID',
    WORK_ORDER_NUMBER   VARCHAR       NOT NULL COMMENT 'Work order number, e.g. OT-2026-000285379',
    WORK_TYPE           VARCHAR       NOT NULL COMMENT 'Instalação, Reparação or Substituição de equipamento',
    WORK_KIND           VARCHAR       NOT NULL COMMENT 'Instalação de fibra ótica (FTTH), Instalação de TV por satélite, Reparação de avaria em fibra, Reparação de avaria em cobre (ADSL/voz) or Substituição de equipamento (router ou box)',
    IS_BUSINESS         BOOLEAN       NOT NULL COMMENT 'TRUE for a business customer',
    DISTRICT            VARCHAR       NOT NULL COMMENT 'District of the customer''s address',
    CUSTOMER_ID         NUMBER(38,0)  NOT NULL COMMENT 'Customer whose address was worked at',
    CONTRACTOR          VARCHAR       COMMENT 'Regional installation contractor, e.g. Lisboa Conecta - Instalações, S.A.',
    TECHNICIANS         NUMBER(3,0)   NOT NULL COMMENT 'Technicians who visited',
    ORDER_ID            NUMBER(38,0)  COMMENT 'Installations: the customer order installed',
    TICKET_NUMBER       VARCHAR       COMMENT 'Repairs and equipment swaps: the trouble ticket behind it',
    CREATED_TS          TIMESTAMP_NTZ NOT NULL COMMENT 'When the work order was opened (an installation with its service order; a repair once remote diagnosis was given up)',
    WANTED_DATE         DATE          COMMENT 'Day the customer wanted it',
    TARGET_DATE         DATE          COMMENT 'Day SnowTelco committed to',
    DONE_TS             TIMESTAMP_NTZ NOT NULL COMMENT 'When the work was finished',
    DONE_DATE           DATE          NOT NULL,
    DONE_MONTH          DATE          COMMENT 'Month the work was finished; NULL before the reporting calendar starts',
    DAYS_TO_DONE        NUMBER(5,0)   NOT NULL COMMENT 'Days from opening to the work finished',
    HOURS_TO_DONE       NUMBER(9,1)   NOT NULL COMMENT 'Hours from opening to the work finished',
    IS_ON_TARGET        BOOLEAN       NOT NULL COMMENT 'TRUE when finished by the target day',
    VISITS              NUMBER(2,0)   NOT NULL COMMENT 'Technician visits it took (1 or 2)',
    IS_FIRST_TIME_FIX   BOOLEAN       NOT NULL COMMENT 'TRUE when the first visit finished the work',
    FIRST_VISIT_FAILURE VARCHAR       COMMENT 'Why the first visit failed: Cliente ausente, Infraestrutura em falta (necessita obra), Sem acesso ao PT do edifício or Técnico sem material ou equipamento',
    STATUS              VARCHAR       NOT NULL COMMENT 'Concluída (every work order in SID)',
    CONSTRAINT PK_FCT_FIELD_WORK_ORDER PRIMARY KEY (WORK_ORDER_ID) RELY
) COMMENT = 'Installation and repair work orders at customers'' addresses (WorkOrder): contractor, technicians, target, visits, first-time fix'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), party AS (
    SELECT p.WORK_ORDER_ID, MAX(c.CUSTOMER_ID) AS CUSTOMER_ID, COUNT(t.TECHNICIAN_ID) AS TECHNICIANS,
           MAX(IFF(c.CUSTOMER_ID IS NULL AND t.TECHNICIAN_ID IS NULL, re.NAME, NULL)) AS CONTRACTOR
    FROM SID_CORE.COMMON.PARTY_ROLE_INVOLVED_IN_WORK_ORDER p
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = p.PARTY_ROLE_ID
    LEFT JOIN SID_CORE.RESOURCE.TECHNICIAN t ON t.TECHNICIAN_ID = p.PARTY_ROLE_ID
    LEFT JOIN SID_ANALYTICS.COMMON.ROOT_ENTITY re ON re.ROOT_ENTITY_ID = p.PARTY_ROLE_ID
    GROUP BY 1
), ref AS (
    -- What the work order references: an installation its service order, a repair its ticket.
    SELECT r.BUSINESS_INTERACTION_ID AS WORK_ORDER_ID, MAX(o.ORDER_ID) AS ORDER_ID, MAX(tt.ID) AS TICKET_NUMBER
    FROM SID_CORE.COMMON.BUSINESS_INTERACTION_REFERENCES r
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_ORDER o ON o.SERVICE_ORDER_ID = r.RELATED_BUSINESS_INTERACTION_ID
    LEFT JOIN SID_ANALYTICS.COMMON.TROUBLE_TICKET tt ON tt.TROUBLE_TICKET_ID = r.RELATED_BUSINESS_INTERACTION_ID
    GROUP BY 1
), w AS (
    SELECT w.*, SPLIT_PART(w.DESCRIPTION, ' | ', 1) AS KIND, w.DESCRIPTION LIKE '%| 2 visitas%' AS REVISIT
    FROM SID_ANALYTICS.COMMON.WORK_ORDER w
    WHERE w.ID LIKE 'OT-%'
)
SELECT w.WORK_ORDER_ID, w.ID,
       CASE WHEN w.KIND LIKE 'Instalação%' THEN 'Instalação' WHEN w.KIND LIKE 'Reparação%' THEN 'Reparação' ELSE 'Substituição de equipamento' END,
       w.KIND, SPLIT_PART(w.DESCRIPTION, ' | ', 2) = 'cliente empresarial', SPLIT_PART(w.DESCRIPTION, ' | ', 3),
       pa.CUSTOMER_ID, pa.CONTRACTOR, pa.TECHNICIANS, rf.ORDER_ID, rf.TICKET_NUMBER,
       w.START_DATE, w.REQUESTED_DELIVERY_DATE::DATE, w.POSSIBLE_DELIVERY_DATE::DATE, w.END_DATE, w.END_DATE::DATE,
       IFF(DATE_TRUNC(month, w.END_DATE) >= cal.FIRST_MONTH, DATE_TRUNC(month, w.END_DATE)::DATE, NULL),
       DATEDIFF(day, w.START_DATE::DATE, w.END_DATE::DATE), ROUND(DATEDIFF(minute, w.START_DATE, w.END_DATE) / 60, 1),
       w.END_DATE::DATE <= w.POSSIBLE_DELIVERY_DATE::DATE,
       IFF(w.REVISIT, 2, 1), NOT w.REVISIT,
       IFF(w.REVISIT, REGEXP_SUBSTR(w.DESCRIPTION, '1\\.ª sem sucesso: (.*)\\)$', 1, 1, 'e', 1), NULL), w.STATUS
FROM w
CROSS JOIN cal
JOIN party pa ON pa.WORK_ORDER_ID = w.WORK_ORDER_ID AND pa.CUSTOMER_ID IS NOT NULL
LEFT JOIN ref rf ON rf.WORK_ORDER_ID = w.WORK_ORDER_ID
WHERE w.END_DATE IS NOT NULL;

-- -----------------------------------------------------------------------------
-- FCT_VISIT: one row per technician visit (Appointment, with its 2-hour slot as a calendar
-- event in the contractor's work schedule): when it was booked, when the technician arrived,
-- and whether it finished the work or failed and was rebooked.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_VISIT (
    VISIT_ID            NUMBER(38,0)  NOT NULL COMMENT 'SID Appointment ID',
    VISIT_NUMBER        VARCHAR       NOT NULL COMMENT 'Appointment number, e.g. MAR-2026-000285379-1 (work order and visit)',
    WORK_ORDER_ID       NUMBER(38,0)  NOT NULL COMMENT 'Work order the visit is for',
    WORK_TYPE           VARCHAR       NOT NULL COMMENT 'Instalação, Reparação or Substituição de equipamento',
    WORK_KIND           VARCHAR       NOT NULL COMMENT 'Kind of work, as on the work order',
    IS_BUSINESS         BOOLEAN       NOT NULL COMMENT 'TRUE for a business customer',
    DISTRICT            VARCHAR       NOT NULL COMMENT 'District of the address visited',
    CUSTOMER_ID         NUMBER(38,0)  NOT NULL COMMENT 'Customer visited',
    CONTRACTOR          VARCHAR       COMMENT 'Regional contractor whose technician went',
    VISIT_SEQUENCE      NUMBER(2,0)   NOT NULL COMMENT '1 for the first visit, 2 for a rescheduled one',
    IS_RESCHEDULED      BOOLEAN       NOT NULL COMMENT 'TRUE for a second visit, booked after a failed first one',
    PRIORITY            NUMBER(2,0)   COMMENT 'Calendar priority (1 highest): business repairs 1, other repairs 3, business installs 4, other installs 5',
    BOOKED_TS           TIMESTAMP_NTZ COMMENT 'When the slot was booked; NULL where SID dates the booking after the slot began (0.5% of visits, a known generator defect)',
    SLOT_START          TIMESTAMP_NTZ NOT NULL COMMENT 'Start of the 2-hour slot, local time of the address',
    SLOT_END            TIMESTAMP_NTZ NOT NULL COMMENT 'End of the slot',
    SLOT_DATE           DATE          NOT NULL,
    SLOT_MONTH          DATE          COMMENT 'Month of the slot; NULL before the reporting calendar starts',
    HOURS_BOOKED_AHEAD  NUMBER(9,1)   COMMENT 'Hours from booking to the slot''s start',
    ARRIVED_TS          TIMESTAMP_NTZ COMMENT 'When the technician arrived',
    IS_ARRIVED_IN_SLOT  BOOLEAN       COMMENT 'TRUE when the technician arrived within the slot',
    DONE_TS             TIMESTAMP_NTZ COMMENT 'When the visit ended',
    OUTCOME             VARCHAR       NOT NULL COMMENT 'Concluída (the work was finished) or Sem sucesso (failed, a new visit booked)',
    FAILURE_REASON      VARCHAR       COMMENT 'Why it failed: Cliente ausente, Infraestrutura em falta (necessita obra), Sem acesso ao PT do edifício or Técnico sem material ou equipamento',
    H3_R7               VARCHAR       COMMENT 'H3 cell (resolution 7, about 5 km2) of the address visited (DIM_CUSTOMER.HOME_H3_R7), for maps',
    CONSTRAINT PK_FCT_VISIT PRIMARY KEY (VISIT_ID) RELY
) COMMENT = 'Technician visits (Appointment and its calendar event): slot, booking, arrival, outcome and the reason a visit failed'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), v AS (
    SELECT a.APPOINTMENT_ID, a.ID AS VISIT_NUMBER, ce.SUMMARY, ce.COMMENT, ce.PRIORITY, ce.CREATION_DATE, ce.LAST_MODIFIED_DATE,
           ce.VALID_FOR_START_DATE_TIME AS SLOT_START, ce.VALID_FOR_END_DATE_TIME AS SLOT_END,
           ANY_VALUE(wi.WORK_ORDER_ID) AS WORK_ORDER_ID,
           TRY_TO_TIME(REGEXP_SUBSTR(ce.COMMENT, 'técnico no local às ([0-9]{2}:[0-9]{2})', 1, 1, 'e', 1)) AS ARRIVED_AT
    FROM SID_ANALYTICS.COMMON.APPOINTMENT a
    JOIN SID_ANALYTICS.COMMON.CALENDAR_EVENT ce ON ce.CALENDAR_EVENT_ID = a.CALENDAR_ENTRY_ID
    JOIN SID_CORE.COMMON.WORKFORCE_EMPLOYEE_RESERVATION r ON r.CALENDAR_ENTRY_ID = a.CALENDAR_ENTRY_ID
    JOIN SID_CORE.COMMON.WORK_ORDER_ITEM wi ON wi.WORK_ID = r.WORK_ID
    GROUP BY 1, 2, 3, 4, 5, 6, 7, 8, 9, ce.COMMENT
)
SELECT v.APPOINTMENT_ID, v.VISIT_NUMBER, v.WORK_ORDER_ID, f.WORK_TYPE, f.WORK_KIND, f.IS_BUSINESS, f.DISTRICT, f.CUSTOMER_ID, f.CONTRACTOR,
       IFF(v.SUMMARY LIKE '%2.ª visita%', 2, 1), v.SUMMARY LIKE '%2.ª visita%', TRY_TO_NUMBER(v.PRIORITY),
       IFF(v.CREATION_DATE <= v.SLOT_START, v.CREATION_DATE, NULL),
       v.SLOT_START, v.SLOT_END, v.SLOT_START::DATE,
       IFF(DATE_TRUNC(month, v.SLOT_START) >= cal.FIRST_MONTH, DATE_TRUNC(month, v.SLOT_START)::DATE, NULL),
       IFF(v.CREATION_DATE <= v.SLOT_START, ROUND(DATEDIFF(minute, v.CREATION_DATE, v.SLOT_START) / 60, 1), NULL),
       TIMESTAMP_NTZ_FROM_PARTS(v.SLOT_START::DATE, v.ARRIVED_AT),
       TIMESTAMP_NTZ_FROM_PARTS(v.SLOT_START::DATE, v.ARRIVED_AT) BETWEEN v.SLOT_START AND v.SLOT_END,
       v.LAST_MODIFIED_DATE,
       IFF(v.COMMENT LIKE 'Visita sem sucesso%', 'Sem sucesso', 'Concluída'),
       REGEXP_SUBSTR(v.COMMENT, '^Visita sem sucesso \\([^)]*\\): (.*)\\. Nova visita', 1, 1, 'e', 1),
       dc.HOME_H3_R7
FROM v
CROSS JOIN cal
JOIN SID_ANALYTICS.SEMANTIC.FCT_FIELD_WORK_ORDER f ON f.WORK_ORDER_ID = v.WORK_ORDER_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER dc ON dc.CUSTOMER_ID = f.CUSTOMER_ID;

-- -----------------------------------------------------------------------------
-- FCT_ORDER_PIPELINE: one row per order in flight at a month end (the snapshot day's end), with
-- the stage it was in: Registada (placed, provisioning not started), Em aprovisionamento
-- (service order running), Instalação agendada (waiting for the technician's visit) or Nova
-- visita (the first visit failed, the second not yet done).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_ORDER_PIPELINE (
    MONTH_START     DATE          NOT NULL COMMENT 'Month whose end the snapshot is taken at',
    ORDER_ID        NUMBER(38,0)  NOT NULL COMMENT 'Order in flight',
    ORDER_NUMBER    VARCHAR       NOT NULL,
    ORDER_TYPE      VARCHAR       NOT NULL COMMENT 'Adesão, Adição de serviço, Alteração de tarifário or Cessação',
    SALES_CHANNEL   VARCHAR       NOT NULL COMMENT 'Sales channel of the order',
    STAGE           VARCHAR       NOT NULL COMMENT 'Registada, Em aprovisionamento, Instalação agendada or Nova visita',
    STAGE_ORDER     NUMBER(1,0)   NOT NULL COMMENT '1 to 4, the stages in order',
    DAYS_OPEN       NUMBER(5,0)   NOT NULL COMMENT 'Days since the order was placed',
    IS_OVERDUE      BOOLEAN       NOT NULL COMMENT 'TRUE when past the day the customer asked for',
    CONSTRAINT PK_FCT_ORDER_PIPELINE PRIMARY KEY (MONTH_START, ORDER_ID) RELY
) COMMENT = 'Orders in flight at each month end, with their stage (rebuilt from the order, service order, work order and visit times)'
AS
WITH snap AS (
    SELECT MONTH_START, DATEADD(day, 1, SNAPSHOT_DATE)::TIMESTAMP_NTZ AS AT_TS FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), visit AS (
    SELECT WORK_ORDER_ID, MIN_BY(DONE_TS, VISIT_SEQUENCE) AS FIRST_DONE_TS, MAX(VISIT_SEQUENCE) AS VISITS
    FROM SID_ANALYTICS.SEMANTIC.FCT_VISIT GROUP BY 1
), o AS (
    SELECT o.*, w.CREATED_TS AS WO_CREATED_TS, vi.FIRST_DONE_TS, vi.VISITS,
           DATEADD(day, 1, o.COMPLETED_DATE)::TIMESTAMP_NTZ AS COMPLETED_END_TS
    FROM SID_ANALYTICS.SEMANTIC.FCT_ORDER o
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_FIELD_WORK_ORDER w ON w.WORK_ORDER_ID = o.INSTALL_WORK_ORDER_ID
    LEFT JOIN visit vi ON vi.WORK_ORDER_ID = o.INSTALL_WORK_ORDER_ID
)
SELECT s.MONTH_START, o.ORDER_ID, o.ORDER_NUMBER, o.ORDER_TYPE, o.SALES_CHANNEL,
       CASE WHEN o.SERVICE_START_TS IS NULL OR s.AT_TS < o.SERVICE_START_TS THEN 'Registada'
            WHEN o.WO_CREATED_TS IS NULL OR s.AT_TS < o.WO_CREATED_TS THEN 'Em aprovisionamento'
            WHEN o.VISITS = 2 AND s.AT_TS >= o.FIRST_DONE_TS THEN 'Nova visita'
            ELSE 'Instalação agendada' END,
       CASE WHEN o.SERVICE_START_TS IS NULL OR s.AT_TS < o.SERVICE_START_TS THEN 1
            WHEN o.WO_CREATED_TS IS NULL OR s.AT_TS < o.WO_CREATED_TS THEN 2
            WHEN o.VISITS = 2 AND s.AT_TS >= o.FIRST_DONE_TS THEN 4
            ELSE 3 END,
       DATEDIFF(day, o.ORDERED_TS::DATE, s.AT_TS::DATE),
       COALESCE(s.AT_TS::DATE > DATEADD(day, 1, o.REQUESTED_DATE), FALSE)
FROM snap s
JOIN o ON o.ORDERED_TS < s.AT_TS AND o.COMPLETED_END_TS > s.AT_TS;
