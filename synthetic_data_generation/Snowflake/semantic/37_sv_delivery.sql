-- =============================================================================
-- SV_DELIVERY: SnowTelco's service delivery on the SID-compliant model for Cortex Analyst and BI.
-- Every customer product order from placement to completion (sign-ups, service additions, plan
-- changes and cancellations) with its sales channel, seller, offering, lead time against the day
-- the customer asked for, and the service order that provisioned it; the customer-facing services
-- each order activated or ceased; the orders in flight at every month end and the stage they
-- were in; the installation and repair work orders at customers' addresses with every
-- technician visit, its 2-hour slot and outcome; every failed first visit with what it cost and
-- how its reason is prevented (2i_first_time_right.sql); the month-end stock of every equipment
-- model at the warehouses and shops with the restock requests it raised; and the CTT Expresso
-- parcels that took SIM cards and handsets to customers.
--
-- Every table relates to months by one path: orders by the month they completed, services
-- through their order, the pipeline by its snapshot month, work orders by the month their work
-- was done, visits and failed first visits by their slot's month, stock levels by the month of
-- the count (read those one month at a time), restock requests by the month they were raised and
-- shipments by the month CTT accepted them. Work orders, visits, failed first visits, stock and
-- shipments carry their kind, district, contractor, item and location as attributes, so each
-- counts in its own month (a failed first visit relates to no work order or visit, which would
-- be a second path to months). The prevention scenarios are scenarios, not savings made.
-- CREATE OR REPLACE ... COPY GRANTS keeps the grants across runs (CREATE OR ALTER
-- cannot set the SID tags on the logical tables).
-- =============================================================================
CREATE OR REPLACE SEMANTIC VIEW SID_ANALYTICS.SEMANTIC.SV_DELIVERY
  TABLES (
    months AS SID_ANALYTICS.SEMANTIC.DIM_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('calendar', 'period', 'mês', 'período')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Reporting months (October 2024 onwards). Orders count in the month they completed, the pipeline at the month''s end, work orders when their work was done, visits and failed first visits in their slot''s month, stock at the month''s end, restock requests when raised, shipments when CTT accepted them.',
    customers AS SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER PRIMARY KEY (CUSTOMER_ID)
      WITH SYNONYMS ('clientes', 'customer accounts')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerPartyRoles, Party')
      COMMENT = 'SID Customer party roles with segment, market, party type (person or organisation), brand and address.',
    offerings AS SID_ANALYTICS.SEMANTIC.DIM_OFFERING PRIMARY KEY (OFFERING_ID)
      WITH SYNONYMS ('plans', 'tariffs', 'products', 'tarifários', 'ofertas')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'ProductOffering')
      COMMENT = 'Product offerings: plan, brand, market, family, play type and monthly price.',
    orders AS SID_ANALYTICS.SEMANTIC.FCT_ORDER PRIMARY KEY (ORDER_ID)
      WITH SYNONYMS ('customer orders', 'product orders', 'encomendas', 'pedidos')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerProductOrder')
      COMMENT = 'Customer product orders: sign-ups, service additions, plan changes and cancellations, with the channel, seller, offering, lead time, service order and installation.',
    order_services AS SID_ANALYTICS.SEMANTIC.FCT_ORDER_SERVICE PRIMARY KEY (SERVICE_ITEM_ID)
      WITH SYNONYMS ('service order items', 'services activated', 'serviços')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'SERVICE', SID_CORE.GOVERNANCE.SID_ABE = 'ServiceOrder')
      COMMENT = 'Each customer-facing service an order activated, ceased or changed (mobile, fixed internet, fixed voice, TV, premium channels, streaming).',
    pipeline AS SID_ANALYTICS.SEMANTIC.FCT_ORDER_PIPELINE PRIMARY KEY (MONTH_START, ORDER_ID)
      WITH SYNONYMS ('orders in flight', 'open orders', 'backlog', 'encomendas em curso')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerProductOrder')
      COMMENT = 'Orders in flight at each month end and the stage they were in: provisioning, installation booked or waiting for a second visit.',
    work_orders AS SID_ANALYTICS.SEMANTIC.FCT_FIELD_WORK_ORDER PRIMARY KEY (WORK_ORDER_ID)
      WITH SYNONYMS ('field work orders', 'installations and repairs', 'ordens de trabalho', 'intervenções')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'WorkOrder')
      COMMENT = 'Installation and repair work orders at customers'' addresses: contractor, technicians, target day, visits and first-time fix.',
    visits AS SID_ANALYTICS.SEMANTIC.FCT_VISIT PRIMARY KEY (VISIT_ID)
      WITH SYNONYMS ('appointments', 'technician visits', 'marcações', 'visitas')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Appointment')
      COMMENT = 'Technician visits: the 2-hour slot, when it was booked, when the technician arrived and whether the work was finished or the visit failed and was rebooked.',
    first_visit_failures AS SID_ANALYTICS.SEMANTIC.FCT_FAILED_FIRST_VISIT PRIMARY KEY (VISIT_ID)
      WITH SYNONYMS ('failed first visits', 'first-time right', 'repeat visits', 'visitas sem sucesso', 'primeiras visitas falhadas')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Appointment')
      COMMENT = 'Failed first technician visits, each with why it failed, how that reason is prevented (a stated rule), the days to the second visit, the technician''s hours on site, the complaints about it and, for installations, the revenue the wait put off. The prevention scenarios are scenarios, not measurements.',
    stock_levels AS SID_ANALYTICS.SEMANTIC.FCT_STOCK_LEVEL PRIMARY KEY (STOCK_LEVEL_ID)
      WITH SYNONYMS ('stock', 'inventory', 'stock counts', 'existências', 'stock em armazém')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'StockItem')
      COMMENT = 'Month-end stock count of every equipment model (SIM cards, handsets, routers, TV boxes) at the central and regional warehouses and the shops, against its reorder point. A month-end snapshot: read one month at a time.',
    stock_requests AS SID_ANALYTICS.SEMANTIC.FCT_STOCK_REQUEST PRIMARY KEY (REQUEST_ID)
      WITH SYNONYMS ('restock requests', 'replenishment', 'pedidos de reposição')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'StockItem')
      COMMENT = 'Restock requests raised when a month-end count fell below the reorder point: shops ask their regional warehouse, warehouses the central one, the central one the supplier.',
    shipments AS SID_ANALYTICS.SEMANTIC.FCT_SHIPMENT PRIMARY KEY (SHIPMENT_ID)
      WITH SYNONYMS ('parcels', 'deliveries', 'courier shipments', 'envios', 'encomendas CTT')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'StockItem')
      COMMENT = 'CTT Expresso parcels from the central warehouse to customers with the SIM cards and handsets of online and telesales orders: when accepted, the delivery promised, failed attempts and delivery.'
  )
  RELATIONSHIPS (
    orders_to_customers AS orders (CUSTOMER_ID) REFERENCES customers,
    orders_to_offerings AS orders (OFFERING_ID) REFERENCES offerings,
    orders_to_months AS orders (COMPLETED_MONTH) REFERENCES months,
    order_services_to_orders AS order_services (ORDER_ID) REFERENCES orders,
    pipeline_to_months AS pipeline (MONTH_START) REFERENCES months,
    work_orders_to_customers AS work_orders (CUSTOMER_ID) REFERENCES customers,
    work_orders_to_months AS work_orders (DONE_MONTH) REFERENCES months,
    visits_to_months AS visits (SLOT_MONTH) REFERENCES months,
    first_visit_failures_to_months AS first_visit_failures (VISIT_MONTH) REFERENCES months,
    first_visit_failures_to_customers AS first_visit_failures (CUSTOMER_ID) REFERENCES customers,
    first_visit_failures_to_offerings AS first_visit_failures (OFFERING_ID) REFERENCES offerings,
    stock_levels_to_months AS stock_levels (MONTH_START) REFERENCES months,
    stock_requests_to_months AS stock_requests (REQUESTED_MONTH) REFERENCES months,
    shipments_to_months AS shipments (SHIPPED_MONTH) REFERENCES months,
    shipments_to_customers AS shipments (CUSTOMER_ID) REFERENCES customers
  )
  FACTS (
    orders.order_lead_days AS orders.LEAD_DAYS COMMENT = 'Days from order to completion',
    orders.order_days_late AS orders.DAYS_LATE COMMENT = 'Days after the day the customer asked for',
    orders.order_provisioning_hours AS orders.PROVISIONING_HOURS COMMENT = 'Hours the service order ran',
    pipeline.pipeline_days_open AS pipeline.DAYS_OPEN COMMENT = 'Days the order had been open at the month end',
    work_orders.work_hours_to_done AS work_orders.HOURS_TO_DONE COMMENT = 'Hours from opening to the work finished',
    work_orders.work_days_to_done AS work_orders.DAYS_TO_DONE COMMENT = 'Days from opening to the work finished',
    visits.visit_hours_booked_ahead AS visits.HOURS_BOOKED_AHEAD COMMENT = 'Hours from booking to the slot',
    first_visit_failures.days_to_second_visit AS first_visit_failures.DELAY_DAYS COMMENT = 'Days from a failed first visit to the second one',
    first_visit_failures.failed_visit_hours AS first_visit_failures.HOURS_ON_SITE COMMENT = 'Hours the technician spent at the address on the failed visit',
    first_visit_failures.revenue_put_off_eur AS first_visit_failures.DEFERRED_REVENUE_EUR COMMENT = 'Installations: revenue the wait for the second visit put off, EUR',
    stock_requests.request_days_to_fulfil AS stock_requests.DAYS_TO_FULFIL COMMENT = 'Days from the request to the stock arriving',
    shipments.shipment_hours_to_deliver AS shipments.HOURS_TO_DELIVER COMMENT = 'Hours from CTT accepting the parcel to its delivery'
  )
  DIMENSIONS (
    months.month AS months.MONTH_START WITH SYNONYMS ('month start', 'mês') COMMENT = 'First day of the month',
    months.month_label AS months.MONTH_LABEL COMMENT = 'Month as YYYY-MM',
    months.quarter AS months.QUARTER WITH SYNONYMS ('trimestre') COMMENT = 'Quarter as YYYYQn, e.g. 2025Q1',
    months.year AS months.YEAR WITH SYNONYMS ('ano'),
    months.is_complete_month AS months.IS_COMPLETE COMMENT = 'FALSE for the current, partial month (November 2026, to the 23rd)',

    customers.customer_number AS customers.CUSTOMER_NUMBER COMMENT = 'Customer number',
    customers.segment AS customers.SEGMENT WITH SYNONYMS ('customer segment', 'segmento')
      COMMENT = 'Residencial - pacotes fixos, Residencial - móvel pós-pago, Residencial - pré-pago, Empresários em nome individual e micro empresas, Pequenas e médias empresas, Grandes empresas, Setor público',
    customers.segment_code AS customers.SEGMENT_CODE COMMENT = 'RES_BUNDLE, RES_MOBILE, RES_PREPAID, SOHO, SME, CORP or PUB',
    customers.market AS customers.MARKET WITH SYNONYMS ('mercado') COMMENT = 'Residencial or Empresarial',
    customers.customer_brand AS customers.BRAND WITH SYNONYMS ('brand', 'marca') COMMENT = 'SnowTelco or Floco',
    customers.customer_district AS customers.DISTRICT WITH SYNONYMS ('distrito do cliente') COMMENT = 'District of the customer''s address',
    customers.customer_region AS customers.REGION COMMENT = 'NUTS II region of the customer''s address',

    offerings.offering AS offerings.OFFERING WITH SYNONYMS ('plan', 'tariff', 'tarifário') COMMENT = 'Product offering ordered, e.g. Snow 5 Max',
    offerings.offering_brand AS offerings.BRAND COMMENT = 'Brand of the offering: SnowTelco or Floco',
    offerings.product_family AS offerings.PRODUCT_FAMILY COMMENT = 'Product family of the offering',
    offerings.play_type AS offerings.PLAY_TYPE COMMENT = 'Single, double, triple, quad or quintuple play',
    offerings.offer_type AS offerings.OFFER_TYPE COMMENT = 'Kind of offering, e.g. a plan or an add-on',

    orders.order_number AS orders.ORDER_NUMBER COMMENT = 'Order number, e.g. ENC-2026-000123456',
    orders.order_type AS orders.ORDER_TYPE WITH SYNONYMS ('order kind', 'tipo de encomenda')
      COMMENT = 'Adesão (new subscription), Adição de serviço (add-on or extra line), Alteração de tarifário (plan change) or Cessação (cancellation)',
    orders.sales_channel AS orders.SALES_CHANNEL WITH SYNONYMS ('channel', 'canal de venda')
      COMMENT = 'Loja online e app, Televendas, Loja SnowTelco, Gestor de conta empresarial, Agentes e revendedores or Venda porta-a-porta',
    orders.is_digital_channel AS orders.IS_DIGITAL_CHANNEL COMMENT = 'TRUE when ordered in the online shop or the app',
    orders.seller_role AS orders.SELLER_ROLE COMMENT = 'Who sold it, when SID names a seller: Gestor de grandes contas, Gestor de conta PME or Vendedor',
    orders.seller_position AS orders.SELLER_POSITION COMMENT = 'Seller''s position, e.g. Gestor de grandes contas - Norte',
    orders.is_from_lead AS orders.IS_FROM_LEAD COMMENT = 'TRUE when the order came from a sales lead',
    orders.order_date AS orders.ORDER_DATE WITH SYNONYMS ('placed on') COMMENT = 'Day the order was placed',
    orders.requested_date AS orders.REQUESTED_DATE COMMENT = 'Day the customer asked for (a cancellation: the end of its notice period)',
    orders.completed_date AS orders.COMPLETED_DATE WITH SYNONYMS ('activation date', 'data de conclusão') COMMENT = 'Day the order completed',
    orders.is_late AS orders.IS_LATE COMMENT = 'TRUE when it completed after the day the customer asked for',
    orders.needs_installation AS orders.NEEDS_INSTALLATION COMMENT = 'TRUE when a technician installed it at the customer''s address',
    orders.service_order_number AS orders.SERVICE_ORDER_NUMBER COMMENT = 'Service order that provisioned it, e.g. OS-2026-000123456',

    order_services.service_kind AS order_services.SERVICE_KIND WITH SYNONYMS ('service', 'serviço')
      COMMENT = 'Serviço móvel (voz, SMS e dados), Acesso à internet fixa, Serviço de voz fixa, Serviço de televisão, Pacote de canais premium or Serviço de streaming',
    order_services.service_action AS order_services.SERVICE_ACTION COMMENT = 'Adicionar (activated), Remover (ceased), Alterar (changed) or Sem alteração',

    pipeline.pipeline_order_type AS pipeline.ORDER_TYPE COMMENT = 'Type of the order in flight',
    pipeline.pipeline_channel AS pipeline.SALES_CHANNEL COMMENT = 'Sales channel of the order in flight',
    pipeline.stage AS pipeline.STAGE WITH SYNONYMS ('order stage', 'fase')
      COMMENT = 'Registada, Em aprovisionamento (service order running), Instalação agendada (waiting for the technician) or Nova visita (the first visit failed)',
    pipeline.stage_order AS pipeline.STAGE_ORDER COMMENT = '1 to 4, the stages in order',
    pipeline.is_overdue AS pipeline.IS_OVERDUE COMMENT = 'TRUE when past the day the customer asked for',

    work_orders.work_order_number AS work_orders.WORK_ORDER_NUMBER COMMENT = 'Work order number, e.g. OT-2026-000285379',
    work_orders.work_type AS work_orders.WORK_TYPE WITH SYNONYMS ('tipo de intervenção') COMMENT = 'Instalação, Reparação or Substituição de equipamento',
    work_orders.work_kind AS work_orders.WORK_KIND
      COMMENT = 'Instalação de fibra ótica (FTTH), Instalação de TV por satélite, Reparação de avaria em fibra, Reparação de avaria em cobre (ADSL/voz) or Substituição de equipamento (router ou box)',
    work_orders.is_business_work AS work_orders.IS_BUSINESS COMMENT = 'TRUE for a business customer',
    work_orders.work_district AS work_orders.DISTRICT WITH SYNONYMS ('district') COMMENT = 'District of the address worked at',
    work_orders.contractor AS work_orders.CONTRACTOR WITH SYNONYMS ('installer', 'empreiteiro') COMMENT = 'Regional installation contractor',
    work_orders.work_done_date AS work_orders.DONE_DATE COMMENT = 'Day the work was finished',
    work_orders.is_on_target AS work_orders.IS_ON_TARGET COMMENT = 'TRUE when finished by the day SnowTelco committed to',
    work_orders.is_first_time_fix AS work_orders.IS_FIRST_TIME_FIX COMMENT = 'TRUE when the first visit finished the work',
    work_orders.first_visit_failure AS work_orders.FIRST_VISIT_FAILURE
      COMMENT = 'Why the first visit failed: Cliente ausente, Infraestrutura em falta (necessita obra), Sem acesso ao PT do edifício or Técnico sem material ou equipamento',
    work_orders.ticket_number AS work_orders.TICKET_NUMBER COMMENT = 'Repairs and equipment swaps: the trouble ticket behind it',

    visits.visit_number AS visits.VISIT_NUMBER COMMENT = 'Appointment number, e.g. MAR-2026-000285379-1',
    visits.visit_work_type AS visits.WORK_TYPE COMMENT = 'Instalação, Reparação or Substituição de equipamento',
    visits.visit_work_kind AS visits.WORK_KIND COMMENT = 'Kind of work, as on the work order',
    visits.visit_district AS visits.DISTRICT COMMENT = 'District of the address visited',
    visits.visit_h3_r7 AS visits.H3_R7 COMMENT = 'H3 cell of the address visited, resolution 7 (about 5 km2), for maps',
    visits.visit_contractor AS visits.CONTRACTOR COMMENT = 'Regional contractor whose technician went',
    visits.is_rescheduled AS visits.IS_RESCHEDULED COMMENT = 'TRUE for a second visit, booked after a failed first one',
    visits.visit_sequence AS visits.VISIT_SEQUENCE COMMENT = '1 for the first visit, 2 for a rescheduled one',
    visits.slot_date AS visits.SLOT_DATE WITH SYNONYMS ('appointment date') COMMENT = 'Day of the slot',
    visits.slot_start_hour AS HOUR(visits.SLOT_START) COMMENT = 'Hour the 2-hour slot starts (local time)',
    visits.visit_outcome AS visits.OUTCOME WITH SYNONYMS ('resultado') COMMENT = 'Concluída (the work was finished) or Sem sucesso (failed, a new visit booked)',
    visits.failure_reason AS visits.FAILURE_REASON COMMENT = 'Why a visit failed: Cliente ausente, Infraestrutura em falta (necessita obra), Sem acesso ao PT do edifício or Técnico sem material ou equipamento',
    visits.is_arrived_in_slot AS visits.IS_ARRIVED_IN_SLOT COMMENT = 'TRUE when the technician arrived within the slot',

    first_visit_failures.failed_visit_number AS first_visit_failures.VISIT_NUMBER COMMENT = 'Appointment number of the failed first visit, e.g. MAR-2026-000285379-1',
    first_visit_failures.failed_work_order_number AS first_visit_failures.WORK_ORDER_NUMBER COMMENT = 'Work order number, e.g. OT-2026-000285379',
    first_visit_failures.failed_work_type AS first_visit_failures.WORK_TYPE COMMENT = 'Instalação, Reparação or Substituição de equipamento',
    first_visit_failures.failed_work_kind AS first_visit_failures.WORK_KIND COMMENT = 'Kind of work, as on the work order',
    first_visit_failures.failed_visit_is_business AS first_visit_failures.IS_BUSINESS COMMENT = 'TRUE for a business customer',
    first_visit_failures.failed_visit_district AS first_visit_failures.DISTRICT COMMENT = 'District of the address visited',
    first_visit_failures.failed_visit_contractor AS first_visit_failures.CONTRACTOR COMMENT = 'Regional contractor whose technician went',
    first_visit_failures.failed_visit_reason AS first_visit_failures.FAILURE_REASON WITH SYNONYMS ('why the first visit failed', 'motivo da falha')
      COMMENT = 'Cliente ausente (customer not at home), Infraestrutura em falta (necessita obra) (missing infrastructure that needs works), Sem acesso ao PT do edifício (no access to the building''s telecom room) or Técnico sem material ou equipamento (the contractor''s technician came without the material or equipment)',
    first_visit_failures.prevention AS first_visit_failures.PREVENTION WITH SYNONYMS ('how to prevent it', 'prevenção')
      COMMENT = 'How the reason is prevented, a stated rule rather than a measurement: Confirmar a visita na véspera e propor nova marcação (customer absent: confirm the day before and offer to rebook), Vistoriar a infraestrutura antes de marcar (missing infrastructure: survey the plant before booking) or Combinar o acesso ao PT do edifício ao marcar (no access: arrange it when booking)',
    first_visit_failures.failed_visit_date AS first_visit_failures.VISIT_DATE COMMENT = 'Day of the failed first visit',
    first_visit_failures.second_visit_date AS first_visit_failures.SECOND_VISIT_DATE COMMENT = 'Day of the second visit, which finished the work',
    first_visit_failures.has_visit_complaint AS first_visit_failures.COMPLAINTS > 0 COMMENT = 'TRUE when a written complaint was made about the visit',

    stock_levels.stock_item_type AS stock_levels.ITEM_TYPE WITH SYNONYMS ('equipment type', 'tipo de equipamento')
      COMMENT = 'Cartão SIM, Telemóvel, Router de fibra (ONT), Router ADSL or Box de televisão',
    stock_levels.stock_model AS stock_levels.MODEL WITH SYNONYMS ('model', 'modelo') COMMENT = 'Model with its manufacturer, e.g. Apple iPhone 16',
    stock_levels.stock_maker AS stock_levels.MAKER WITH SYNONYMS ('manufacturer', 'brand', 'fabricante') COMMENT = 'Manufacturer, e.g. Samsung; NULL for SIM cards',
    stock_levels.stock_location AS stock_levels.LOCATION_NAME WITH SYNONYMS ('warehouse', 'shop', 'armazém', 'loja') COMMENT = 'Location, e.g. Armazém regional Norte - Maia or Loja SnowTelco Matosinhos 1',
    stock_levels.stock_location_code AS stock_levels.LOCATION_CODE COMMENT = 'ARM01 (central warehouse), ARM02 to ARM06 (regional warehouses) or LOJ001 onwards (shops)',
    stock_levels.stock_location_type AS stock_levels.LOCATION_TYPE WITH SYNONYMS ('location type', 'tipo de local')
      COMMENT = 'Armazém central, Armazém regional or Loja',
    stock_levels.stock_district AS stock_levels.LOCATION_DISTRICT COMMENT = 'District of the location',
    stock_levels.stock_status AS stock_levels.STATUS COMMENT = 'Disponível, Abaixo do ponto de encomenda or Esgotado',
    stock_levels.is_out_of_stock AS stock_levels.IS_OUT_OF_STOCK COMMENT = 'TRUE when none was left at the count',
    stock_levels.is_below_reorder_level AS stock_levels.IS_BELOW_REORDER_LEVEL COMMENT = 'TRUE when the count was below the reorder point, out of stock included',
    stock_levels.inventory_date AS stock_levels.INVENTORY_DATE COMMENT = 'Day of the count: the last day of the month',

    stock_requests.request_type AS stock_requests.REQUEST_TYPE WITH SYNONYMS ('kind of request', 'tipo de pedido')
      COMMENT = 'Reposição de loja (from the regional warehouse), Reposição de armazém regional (from the central one) or Encomenda ao fornecedor',
    stock_requests.request_item_type AS stock_requests.ITEM_TYPE COMMENT = 'Cartão SIM, Telemóvel, Router de fibra (ONT), Router ADSL or Box de televisão',
    stock_requests.request_model AS stock_requests.MODEL COMMENT = 'Model requested',
    stock_requests.request_location AS stock_requests.LOCATION_NAME COMMENT = 'Location whose count raised the request',
    stock_requests.request_location_type AS stock_requests.LOCATION_TYPE COMMENT = 'Armazém central, Armazém regional or Loja',
    stock_requests.request_status AS stock_requests.STATUS COMMENT = 'Concluído or Em curso',
    stock_requests.requested_date AS stock_requests.REQUESTED_DATE COMMENT = 'Day of the request (the day of the count)',

    shipments.shipment_number AS shipments.SHIPMENT_NUMBER COMMENT = 'Shipment reference, e.g. EXP-2025-000012345',
    shipments.tracking_code AS shipments.TRACKING_CODE COMMENT = 'CTT Expresso tracking code',
    shipments.shipment_contents AS shipments.CONTENTS WITH SYNONYMS ('contents', 'conteúdo') COMMENT = 'What the parcel carried, e.g. Cartão SIM or Cartão SIM e Telemóvel',
    shipments.has_handset AS shipments.HAS_HANDSET COMMENT = 'TRUE when the parcel carried a handset',
    shipments.shipment_district AS shipments.DISTRICT WITH SYNONYMS ('delivery district') COMMENT = 'District of the delivery address',
    shipments.shipped_date AS shipments.SHIPPED_DATE COMMENT = 'Day CTT accepted the parcel',
    shipments.is_delivered_on_time AS shipments.IS_ON_TIME COMMENT = 'TRUE when delivered by the promised time (18:00 of the estimated day)',
    shipments.is_first_attempt_delivery AS shipments.IS_FIRST_ATTEMPT COMMENT = 'TRUE when delivered at the first attempt',
    shipments.days_to_deliver AS shipments.DAYS_TO_DELIVER COMMENT = 'Calendar days from acceptance to delivery (1 = the next day)',
    shipments.shipment_status AS shipments.STATUS COMMENT = 'Tracking status at the end of the data, e.g. Entregue'
  )
  METRICS (
    orders.order_count AS COUNT(orders.ORDER_ID) WITH SYNONYMS ('orders', 'encomendas') COMMENT = 'Orders completed',
    orders.sign_ups AS COUNT_IF(orders.ORDER_TYPE = 'Adesão') WITH SYNONYMS ('new subscriptions sold', 'adesões') COMMENT = 'Sign-ups completed: new subscriptions',
    orders.add_ons AS COUNT_IF(orders.ORDER_TYPE = 'Adição de serviço') COMMENT = 'Service additions completed: add-ons and extra lines',
    orders.plan_changes AS COUNT_IF(orders.ORDER_TYPE = 'Alteração de tarifário') COMMENT = 'Plan changes completed',
    orders.cancellations AS COUNT_IF(orders.ORDER_TYPE = 'Cessação') WITH SYNONYMS ('cessações') COMMENT = 'Cancellations completed (services ceased)',
    orders.sales AS COUNT_IF(orders.ORDER_TYPE IN ('Adesão', 'Adição de serviço')) WITH SYNONYMS ('gross sales', 'vendas')
      COMMENT = 'Sign-ups and service additions completed: what was sold',
    orders.subscriptions_ordered AS SUM(orders.SUBSCRIPTIONS) COMMENT = 'Subscriptions the completed orders acted on',
    orders.lines_ordered AS SUM(orders.LINES) COMMENT = 'Lines the completed orders acted on',
    orders.digital_orders AS COUNT_IF(orders.IS_DIGITAL_CHANNEL) COMMENT = 'Orders placed in the online shop or the app',
    orders.digital_share AS COUNT_IF(orders.IS_DIGITAL_CHANNEL) / NULLIF(COUNT(orders.ORDER_ID), 0)
      WITH SYNONYMS ('share of orders online') COMMENT = 'Orders placed online or in the app over all orders, as a decimal',
    orders.seller_orders AS COUNT(orders.SELLER_ID) COMMENT = 'Orders a named sales agent sold (an account manager or a salesperson)',
    orders.avg_lead_days AS AVG(orders.LEAD_DAYS) WITH SYNONYMS ('order lead time', 'tempo de conclusão') COMMENT = 'Mean days from order to completion',
    orders.late_orders AS COUNT_IF(orders.IS_LATE) COMMENT = 'Orders completed after the day the customer asked for',
    orders.on_time_rate AS 1 - COUNT_IF(orders.IS_LATE) / NULLIF(COUNT(orders.ORDER_ID), 0)
      WITH SYNONYMS ('on-time delivery') COMMENT = 'Orders completed by the day the customer asked for over all orders, as a decimal',
    orders.avg_days_late AS AVG(orders.DAYS_LATE) COMMENT = 'Late orders: mean days after the requested day',
    orders.service_orders AS COUNT(orders.SERVICE_ORDER_ID) WITH SYNONYMS ('ordens de serviço') COMMENT = 'Service orders completed (one per customer order)',
    orders.avg_provisioning_hours AS AVG(orders.PROVISIONING_HOURS) WITH SYNONYMS ('provisioning time', 'tempo de aprovisionamento')
      COMMENT = 'Mean hours a service order ran, from its creation to the services active',
    orders.installations AS COUNT_IF(orders.NEEDS_INSTALLATION) COMMENT = 'Orders a technician installed (fibre or satellite TV)',
    orders.installation_share AS COUNT_IF(orders.NEEDS_INSTALLATION) / NULLIF(COUNT_IF(orders.ORDER_TYPE = 'Adesão'), 0)
      COMMENT = 'Installations over sign-ups, as a decimal',
    orders.install_revisits AS COUNT_IF(orders.INSTALL_VISITS = 2) COMMENT = 'Installations that needed a second visit',

    order_services.services_activated AS COUNT_IF(order_services.SERVICE_ACTION = 'Adicionar') WITH SYNONYMS ('activations', 'ativações')
      COMMENT = 'Customer-facing services activated',
    order_services.services_ceased AS COUNT_IF(order_services.SERVICE_ACTION = 'Remover') COMMENT = 'Customer-facing services ceased',
    order_services.services_changed AS COUNT_IF(order_services.SERVICE_ACTION = 'Alterar') COMMENT = 'Customer-facing services changed',

    pipeline.orders_in_flight AS COUNT(pipeline.ORDER_ID) WITH SYNONYMS ('open orders', 'backlog', 'encomendas em curso')
      COMMENT = 'Orders in flight at the month end; read one month at a time',
    pipeline.overdue_orders AS COUNT_IF(pipeline.IS_OVERDUE) COMMENT = 'Orders in flight past the day the customer asked for',
    pipeline.awaiting_installation AS COUNT_IF(pipeline.STAGE IN ('Instalação agendada', 'Nova visita')) COMMENT = 'Orders in flight waiting for a technician',
    pipeline.avg_days_open AS AVG(pipeline.DAYS_OPEN) COMMENT = 'Mean days the orders in flight had been open',

    work_orders.work_order_count AS COUNT(work_orders.WORK_ORDER_ID) WITH SYNONYMS ('field jobs', 'intervenções') COMMENT = 'Work orders finished',
    work_orders.installs_done AS COUNT_IF(work_orders.WORK_TYPE = 'Instalação') COMMENT = 'Installations finished',
    work_orders.repairs_done AS COUNT_IF(work_orders.WORK_TYPE = 'Reparação') COMMENT = 'Repairs finished',
    work_orders.equipment_swaps AS COUNT_IF(work_orders.WORK_TYPE = 'Substituição de equipamento') COMMENT = 'Routers or TV boxes replaced at home',
    work_orders.first_time_fixes AS COUNT_IF(work_orders.IS_FIRST_TIME_FIX) COMMENT = 'Work orders the first visit finished',
    work_orders.first_time_fix_rate AS COUNT_IF(work_orders.IS_FIRST_TIME_FIX) / NULLIF(COUNT(work_orders.WORK_ORDER_ID), 0)
      WITH SYNONYMS ('first-time fix', 'FTF', 'resolução à primeira visita') COMMENT = 'Work orders finished at the first visit over all work orders, as a decimal',
    work_orders.on_target_rate AS COUNT_IF(work_orders.IS_ON_TARGET) / NULLIF(COUNT(work_orders.WORK_ORDER_ID), 0)
      COMMENT = 'Work orders finished by the committed day over all work orders, as a decimal',
    work_orders.avg_days_to_done AS AVG(work_orders.DAYS_TO_DONE) COMMENT = 'Mean days from opening to the work finished',
    work_orders.avg_hours_to_repair AS AVG(IFF(work_orders.WORK_TYPE = 'Reparação', work_orders.HOURS_TO_DONE, NULL))
      WITH SYNONYMS ('repair time', 'tempo de reparação') COMMENT = 'Repairs: mean hours from opening to the fault fixed',
    work_orders.avg_technicians AS AVG(work_orders.TECHNICIANS) COMMENT = 'Mean technicians per work order',

    visits.visit_count AS COUNT(visits.VISIT_ID) WITH SYNONYMS ('appointments', 'visitas') COMMENT = 'Technician visits',
    visits.failed_visits AS COUNT_IF(visits.OUTCOME = 'Sem sucesso') COMMENT = 'Visits that failed and were rebooked',
    visits.visit_success_rate AS COUNT_IF(visits.OUTCOME = 'Concluída') / NULLIF(COUNT(visits.VISIT_ID), 0)
      COMMENT = 'Visits that finished the work over all visits, as a decimal',
    visits.rescheduled_visits AS COUNT_IF(visits.IS_RESCHEDULED) COMMENT = 'Second visits booked after a failed one',
    visits.no_show_visits AS COUNT_IF(visits.FAILURE_REASON = 'Cliente ausente') WITH SYNONYMS ('customer not at home') COMMENT = 'Visits that failed because the customer was not there',
    visits.avg_hours_booked_ahead AS AVG(visits.HOURS_BOOKED_AHEAD) COMMENT = 'Mean hours from booking to the slot (visits with a valid booking time)',
    visits.in_slot_rate AS COUNT_IF(visits.IS_ARRIVED_IN_SLOT) / NULLIF(COUNT(visits.VISIT_ID), 0)
      COMMENT = 'Visits the technician reached within the slot over all visits, as a decimal',
    visits.first_visits AS COUNT_IF(visits.VISIT_SEQUENCE = 1) COMMENT = 'First visits to a work order (second visits left out)',
    visits.first_time_right_rate AS COUNT_IF(visits.VISIT_SEQUENCE = 1 AND visits.OUTCOME = 'Concluída') / NULLIF(COUNT_IF(visits.VISIT_SEQUENCE = 1), 0)
      WITH SYNONYMS ('first-time right', 'FTR', 'primeira visita com sucesso')
      COMMENT = 'First visits that finished the work over all first visits, by the month of the slot, as a decimal',

    first_visit_failures.failed_first_visits AS COUNT(first_visit_failures.VISIT_ID) WITH SYNONYMS ('repeat visits', 'visitas repetidas')
      COMMENT = 'First visits that failed: the technician could not do the work and a second visit did it',
    first_visit_failures.failure_delay_days AS SUM(first_visit_failures.DELAY_DAYS) WITH SYNONYMS ('days of waiting', 'delay days')
      COMMENT = 'Days from each failed first visit to its second visit, summed: how much later services were installed or faults fixed',
    first_visit_failures.avg_failure_delay_days AS AVG(first_visit_failures.DELAY_DAYS) WITH SYNONYMS ('days to the second visit')
      COMMENT = 'Mean days from a failed first visit to the second one',
    first_visit_failures.failure_hours_on_site AS SUM(first_visit_failures.HOURS_ON_SITE)
      COMMENT = 'Technician hours at the address on failed first visits (travel is not recorded)',
    first_visit_failures.failure_complaints AS SUM(first_visit_failures.COMPLAINTS) COMMENT = 'Written complaints about failed first visits',
    first_visit_failures.deferred_install_revenue_eur AS SUM(first_visit_failures.DEFERRED_REVENUE_EUR) WITH SYNONYMS ('revenue put off', 'revenue delayed')
      COMMENT = 'Installations: revenue the wait for the second visit put off, each day at a thirtieth of the ordered offering''s monthly list price before VAT, EUR',
    first_visit_failures.visits_saved_30pct AS 0.30 * COUNT(first_visit_failures.VISIT_ID)
      COMMENT = 'Scenario: visits saved if 30% of each reason''s failed first visits were prevented',
    first_visit_failures.visits_saved_45pct AS 0.45 * COUNT(first_visit_failures.VISIT_ID)
      COMMENT = 'Scenario: visits saved if 45% of each reason''s failed first visits were prevented',
    first_visit_failures.visits_saved_60pct AS 0.60 * COUNT(first_visit_failures.VISIT_ID)
      COMMENT = 'Scenario: visits saved if 60% of each reason''s failed first visits were prevented',
    first_visit_failures.delay_days_avoided_30pct AS 0.30 * SUM(first_visit_failures.DELAY_DAYS)
      COMMENT = 'Scenario: days of waiting avoided if 30% of each reason''s failed first visits were prevented',
    first_visit_failures.delay_days_avoided_45pct AS 0.45 * SUM(first_visit_failures.DELAY_DAYS)
      COMMENT = 'Scenario: days of waiting avoided if 45% of each reason''s failed first visits were prevented',
    first_visit_failures.delay_days_avoided_60pct AS 0.60 * SUM(first_visit_failures.DELAY_DAYS)
      COMMENT = 'Scenario: days of waiting avoided if 60% of each reason''s failed first visits were prevented',
    first_visit_failures.revenue_brought_forward_30pct_eur AS 0.30 * SUM(first_visit_failures.DEFERRED_REVENUE_EUR)
      COMMENT = 'Scenario: installation revenue brought forward if 30% of each reason''s failed first visits were prevented, EUR',
    first_visit_failures.revenue_brought_forward_45pct_eur AS 0.45 * SUM(first_visit_failures.DEFERRED_REVENUE_EUR)
      COMMENT = 'Scenario: installation revenue brought forward if 45% of each reason''s failed first visits were prevented, EUR',
    first_visit_failures.revenue_brought_forward_60pct_eur AS 0.60 * SUM(first_visit_failures.DEFERRED_REVENUE_EUR)
      COMMENT = 'Scenario: installation revenue brought forward if 60% of each reason''s failed first visits were prevented, EUR',
    first_visit_failures.complaints_avoided_30pct AS 0.30 * SUM(first_visit_failures.COMPLAINTS)
      COMMENT = 'Scenario: complaints avoided if 30% of each reason''s failed first visits were prevented',
    first_visit_failures.complaints_avoided_45pct AS 0.45 * SUM(first_visit_failures.COMPLAINTS)
      COMMENT = 'Scenario: complaints avoided if 45% of each reason''s failed first visits were prevented',
    first_visit_failures.complaints_avoided_60pct AS 0.60 * SUM(first_visit_failures.COMPLAINTS)
      COMMENT = 'Scenario: complaints avoided if 60% of each reason''s failed first visits were prevented',

    stock_levels.stock_units AS SUM(stock_levels.QUANTITY) WITH SYNONYMS ('units in stock', 'unidades em stock')
      COMMENT = 'Units counted at the month end; read one month at a time',
    stock_levels.booked_units AS SUM(stock_levels.BOOKED_QUANTITY) COMMENT = 'Units reserved for orders at the month end',
    stock_levels.stock_positions AS COUNT(stock_levels.STOCK_LEVEL_ID) COMMENT = 'Item-location positions counted at the month end',
    stock_levels.stockouts AS COUNT_IF(stock_levels.IS_OUT_OF_STOCK) WITH SYNONYMS ('out of stock', 'ruturas de stock', 'esgotados')
      COMMENT = 'Item-location positions with none left at the month end',
    stock_levels.positions_below_reorder AS COUNT_IF(stock_levels.IS_BELOW_REORDER_LEVEL) COMMENT = 'Item-location positions below their reorder point at the month end, out of stock included',
    stock_levels.stockout_rate AS COUNT_IF(stock_levels.IS_OUT_OF_STOCK) / NULLIF(COUNT(stock_levels.STOCK_LEVEL_ID), 0)
      WITH SYNONYMS ('out-of-stock rate', 'taxa de rutura') COMMENT = 'Positions out of stock over all positions counted, as a decimal',
    stock_levels.in_stock_rate AS COUNT_IF(stock_levels.QUANTITY >= stock_levels.REORDER_LEVEL) / NULLIF(COUNT(stock_levels.STOCK_LEVEL_ID), 0)
      COMMENT = 'Positions at or above their reorder point over all positions counted, as a decimal',

    stock_requests.restock_requests AS COUNT(stock_requests.REQUEST_ID) WITH SYNONYMS ('replenishments', 'pedidos de reposição') COMMENT = 'Restock requests raised',
    stock_requests.units_requested AS SUM(stock_requests.QUANTITY) COMMENT = 'Units the restock requests asked for',
    stock_requests.open_restock_requests AS COUNT_IF(stock_requests.IS_OPEN) COMMENT = 'Requests whose stock had not arrived by the end of the data',
    stock_requests.avg_days_to_fulfil AS AVG(stock_requests.DAYS_TO_FULFIL) WITH SYNONYMS ('replenishment lead time') COMMENT = 'Mean days from the request to the stock arriving, over fulfilled requests',

    shipments.shipment_count AS COUNT(shipments.SHIPMENT_ID) WITH SYNONYMS ('parcels', 'envios') COMMENT = 'Parcels CTT accepted',
    shipments.shipments_delivered AS COUNT_IF(shipments.IS_DELIVERED) COMMENT = 'Parcels delivered',
    shipments.on_time_delivery_rate AS COUNT_IF(shipments.IS_ON_TIME) / NULLIF(COUNT_IF(shipments.IS_DELIVERED), 0)
      WITH SYNONYMS ('on-time delivery', 'entregas no prazo') COMMENT = 'Parcels delivered by the promised time over parcels delivered, as a decimal',
    shipments.first_attempt_delivery_rate AS COUNT_IF(shipments.IS_FIRST_ATTEMPT) / NULLIF(COUNT_IF(shipments.IS_DELIVERED), 0)
      COMMENT = 'Parcels delivered at the first attempt over parcels delivered, as a decimal',
    shipments.failed_delivery_attempts AS SUM(shipments.FAILED_ATTEMPTS) WITH SYNONYMS ('failed deliveries', 'tentativas falhadas') COMMENT = 'Delivery attempts that failed (no one at the address)',
    shipments.avg_hours_to_deliver AS AVG(shipments.HOURS_TO_DELIVER) WITH SYNONYMS ('delivery time', 'tempo de entrega') COMMENT = 'Mean hours from CTT accepting a parcel to its delivery',
    shipments.handset_shipments AS COUNT_IF(shipments.HAS_HANDSET) COMMENT = 'Parcels that carried a handset'
  )
  COMMENT = 'SnowTelco service delivery on a SID-compliant model: customer orders (sign-ups, add-ons, plan changes, cancellations) with channel, seller, lead time and provisioning, the services they activate, the orders in flight at month end, the installation and repair work orders with every technician visit, the failed first visits with what they cost and how each reason is prevented, equipment stock at the warehouses and shops with its restock requests, and the CTT parcels to customers.'
  AI_SQL_GENERATION 'Text values are in Portuguese: order_type ''Adesão'', ''Adição de serviço'', ''Alteração de tarifário'', ''Cessação''; sales_channel ''Loja online e app'', ''Televendas'', ''Loja SnowTelco'', ''Gestor de conta empresarial'', ''Agentes e revendedores'', ''Venda porta-a-porta''; stage ''Em aprovisionamento'', ''Instalação agendada'', ''Nova visita''; work_type ''Instalação'', ''Reparação'', ''Substituição de equipamento''; visit_outcome ''Concluída'' or ''Sem sucesso''. SID holds only orders that completed by the end of the data, so orders, services, work orders and visits count when they complete (orders by completed_date, work orders by work_done_date, visits by slot_date), not when they were placed. orders_in_flight is a month-end snapshot: read one month at a time, never sum it over months. Stock: stock_item_type ''Cartão SIM'', ''Telemóvel'', ''Router de fibra (ONT)'', ''Router ADSL'' or ''Box de televisão''; stock_location_type ''Armazém central'', ''Armazém regional'' or ''Loja''; stock_status ''Disponível'', ''Abaixo do ponto de encomenda'' or ''Esgotado''; request_type ''Reposição de loja'', ''Reposição de armazém regional'' or ''Encomenda ao fornecedor''. stock_levels is a month-end count: read stock_units, stockouts and the stock rates one month at a time, never sum them over months. Shops sell SIM cards and handsets over the counter; the central warehouse ships them to online and telesales customers by CTT; routers and TV boxes go with the technicians. Shipments count in the month CTT accepted them. Failed first visits (first_visit_failures) have one row per first visit the technician could not finish, dated by its slot like visits, with what each measurably cost: failure_delay_days and avg_failure_delay_days (days to the second visit, which always finished the work: how much later the service was installed or the fault fixed), failure_hours_on_site (the technician''s time at the address; travel is not recorded), failure_complaints (written complaints about the visit; only failures other than ''Cliente ausente'' bring them) and, for installations only, deferred_install_revenue_eur (each day of waiting at a thirtieth of the ordered offering''s latest monthly list price before VAT; repairs and swaps have none). failed_visit_reason is ''Cliente ausente'', ''Infraestrutura em falta (necessita obra)'' or ''Sem acesso ao PT do edifício'' (PT: the building''s telecom room). prevention is a stated rule for each reason, not a measurement: ''Confirmar a visita na véspera e propor nova marcação'' (customer absent), ''Vistoriar a infraestrutura antes de marcar'' (missing infrastructure), ''Combinar o acesso ao PT do edifício ao marcar'' (no access). The visits_saved_*, delay_days_avoided_*, revenue_brought_forward_*_eur and complaints_avoided_* metrics prevent a fixed share (30%, 45% or 60%) of each reason''s failures: present them as scenarios, never as savings made. The contractors'' prices and invoices are in SV_PARTNER_PLAN (contractors): do not put a euro cost on a visit here. In this data about 12% of the first visits booked three days or more ahead fail at random for the common reasons, alike for every contractor, district and segment; a failure for want of material (Técnico sem material ou equipamento) is the contractor''s own, at its own rate (contractor_own_failure_rate in SV_PARTNER_PLAN), and nothing else known before a visit predicts a failure. A failed first visit is dated earlier than a successful one, so a short booking lead (hours_booked_ahead), Saturday slots and morning slots look riskier only because of how the visits are dated: never present booking lead time, slot hour or weekday as a cause or predictor of failure. first_time_right_rate counts first visits by their slot''s month, as failed_first_visits does; first_time_fix_rate counts work orders by the month their work was done. The partial month (November 2026) counts too few failed first visits, since a work order still waiting for its second visit at the end of the data is not in SID: read first-time right over complete months (months.is_complete_month). Return shares and rates as decimals.'
  AI_QUESTION_CATEGORIZATION 'This view covers customer orders (sign-ups, service additions, plan changes, cancellations) by sales channel, seller and offering, order lead times and on-time delivery, service orders and provisioning time, the services activated and ceased, the orders in flight at each month end by stage, and the installation and repair work orders with technician visits, first-time fix, failed visits and their reasons. It also covers first-time-right field visits: each failed first visit with why it failed, how that reason is prevented, the days to the second visit, the technician''s hours on site, the complaints about it and the installation revenue the wait put off, with prevention scenarios at 30%, 45% and 60%. It also covers equipment stock at the warehouses and shops (stock-outs, restock requests and their lead time) and the CTT parcels to customers (on-time and first-attempt delivery). The customer equipment in service (SIM cards, handsets, routers) is in SV_NETWORK. The customer base and churn rates are in SV_CUSTOMER_BASE; sales leads, opportunities and quotes in SV_SALES; network work orders (site and plant works) in SV_NETWORK; the contacts and trouble tickets that lead to a repair in SV_CARE; the commissions dealers earn on these orders, and the dealers themselves, in SV_PARTNERS.'
  AI_VERIFIED_QUERIES (
    vq_sales_by_channel_2025 AS (
      QUESTION 'How many sign-ups and service additions did each sales channel bring in 2025?'
      VERIFIED_AT 1796083200
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DELIVERY METRICS orders.sign_ups, orders.add_ons, orders.sales DIMENSIONS orders.sales_channel WHERE months.year = 2025) ORDER BY sales DESC'
    ),
    vq_lead_time_by_type AS (
      QUESTION 'How long do orders take to complete, by order type, and how many finish after the day the customer asked for?'
      VERIFIED_AT 1796083200
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DELIVERY METRICS orders.order_count, orders.avg_lead_days, orders.late_orders, orders.on_time_rate DIMENSIONS orders.order_type WHERE months.year = 2025) ORDER BY order_count DESC'
    ),
    vq_pipeline_by_stage AS (
      QUESTION 'How many orders were in flight at the end of September 2026, by stage?'
      VERIFIED_AT 1796083200
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DELIVERY METRICS pipeline.orders_in_flight, pipeline.overdue_orders, pipeline.avg_days_open DIMENSIONS pipeline.stage, pipeline.stage_order WHERE months.month = ''2026-09-01'') ORDER BY stage_order'
    ),
    vq_first_time_fix_by_kind AS (
      QUESTION 'What is the first-time fix rate of installations and repairs in 2025, by kind of work?'
      VERIFIED_AT 1796083200
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DELIVERY METRICS work_orders.work_order_count, work_orders.first_time_fix_rate, work_orders.on_target_rate, work_orders.avg_days_to_done DIMENSIONS work_orders.work_kind WHERE months.year = 2025) ORDER BY work_order_count DESC'
    ),
    vq_failed_visits_by_reason AS (
      QUESTION 'Why did technician visits fail in 2025?'
      VERIFIED_AT 1796083200
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DELIVERY METRICS visits.failed_visits DIMENSIONS visits.failure_reason, visits.visit_work_type WHERE months.year = 2025 AND visits.visit_outcome = ''Sem sucesso'') ORDER BY failed_visits DESC'
    ),
    vq_contractor_performance AS (
      QUESTION 'How do the installation contractors compare on first-time fix and finishing on time in 2025?'
      VERIFIED_AT 1796083200
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DELIVERY METRICS work_orders.work_order_count, work_orders.first_time_fix_rate, work_orders.on_target_rate DIMENSIONS work_orders.contractor WHERE months.year = 2025) ORDER BY work_order_count DESC'
    ),
    vq_failed_first_visit_cost_by_reason AS (
      QUESTION 'What did failed first visits cost in 2025, by reason, and how can each reason be prevented?'
      VERIFIED_AT 1796601600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DELIVERY METRICS first_visit_failures.failed_first_visits, first_visit_failures.avg_failure_delay_days, first_visit_failures.failure_delay_days, first_visit_failures.failure_hours_on_site, first_visit_failures.failure_complaints, first_visit_failures.deferred_install_revenue_eur DIMENSIONS first_visit_failures.failed_visit_reason, first_visit_failures.prevention WHERE months.year = 2025) ORDER BY failed_first_visits DESC'
    ),
    vq_first_visit_prevention_scenarios AS (
      QUESTION 'If we prevented 30%, 45% or 60% of each reason for failed first visits in 2025, how many visits, days of waiting, installation revenue and complaints would that save?'
      VERIFIED_AT 1796601600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DELIVERY METRICS first_visit_failures.visits_saved_30pct, first_visit_failures.visits_saved_45pct, first_visit_failures.visits_saved_60pct, first_visit_failures.delay_days_avoided_45pct, first_visit_failures.revenue_brought_forward_45pct_eur, first_visit_failures.complaints_avoided_45pct DIMENSIONS first_visit_failures.failed_visit_reason WHERE months.year = 2025) ORDER BY visits_saved_45pct DESC'
    ),
    vq_first_time_right_by_month AS (
      QUESTION 'What share of first technician visits finished the work each complete month of 2026, and how many failed?'
      VERIFIED_AT 1796601600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DELIVERY METRICS visits.first_visits, visits.first_time_right_rate, first_visit_failures.failed_first_visits DIMENSIONS months.month_label WHERE months.year = 2026 AND months.is_complete_month) ORDER BY month_label'
    ),
    vq_stockouts_by_location_type AS (
      QUESTION 'How many stock positions were out of stock at the end of October 2026, by type of location and equipment?'
      VERIFIED_AT 1796256000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DELIVERY METRICS stock_levels.stock_positions, stock_levels.stockouts, stock_levels.stockout_rate, stock_levels.stock_units DIMENSIONS stock_levels.stock_location_type, stock_levels.stock_item_type WHERE months.month = ''2026-10-01'') ORDER BY stockouts DESC'
    ),
    vq_restock_lead_time AS (
      QUESTION 'How many restock requests did we raise in 2025 by kind, and how long did the stock take to arrive?'
      VERIFIED_AT 1796256000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DELIVERY METRICS stock_requests.restock_requests, stock_requests.units_requested, stock_requests.avg_days_to_fulfil DIMENSIONS stock_requests.request_type WHERE months.year = 2025) ORDER BY restock_requests DESC'
    ),
    vq_parcel_delivery_by_month AS (
      QUESTION 'How many parcels did CTT deliver to our customers each month of 2026, and how many on time?'
      VERIFIED_AT 1796256000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DELIVERY METRICS shipments.shipment_count, shipments.on_time_delivery_rate, shipments.failed_delivery_attempts, shipments.avg_hours_to_deliver DIMENSIONS months.month_label WHERE months.year = 2026) ORDER BY month_label'
    ),
    vq_services_activated AS (
      QUESTION 'How many services of each kind were activated and ceased each quarter of 2025?'
      VERIFIED_AT 1796083200
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DELIVERY METRICS order_services.services_activated, order_services.services_ceased DIMENSIONS months.quarter, order_services.service_kind WHERE months.year = 2025) ORDER BY quarter, services_activated DESC'
    )
  )
  COPY GRANTS;
