-- =============================================================================
-- SV_NETWORK: SnowTelco's network on the SID-compliant model for Cortex Analyst and BI.
-- Radio sites and cells by band, the 5G footprint, daily cell KPIs (availability, busy-hour
-- PRB and congestion, throughput, traffic) and the hourly ones of the blackout, daily OLT
-- and backhaul KPIs, network alarms (planned works against faults, the blackout, storms and
-- fires), network work orders (capacity and backhaul upgrades with the alerts behind them
-- and the relief they brought, software and maintenance nights on sites and OLTs, plant
-- works and the notices sent before them, cable diversions and repairs), service problems
-- and the cables storms and fires cut, the passive fibre plant, fixed-access IP addressing
-- and dual stack, the mobile lines' data profiles (APN, IPv4v6) and monthly usage, and the
-- spectrum and microwave licences.
--
-- The counts in site_months, ip_months and mobile_ip_months are month-end snapshots: NON ADDITIVE BY
-- (months.month) makes a metric take the last month of each queried period, and ratios of
-- them are derived metrics (only derived metrics can use semi-additive ones). Radio tables
-- reach districts through sites; the others relate to districts directly, so every join
-- has one path. Licences relate to nothing.
-- CREATE OR REPLACE ... COPY GRANTS keeps the grants across runs (CREATE OR ALTER
-- cannot set the SID tags on the logical tables).
-- =============================================================================
CREATE OR REPLACE SEMANTIC VIEW SID_ANALYTICS.SEMANTIC.SV_NETWORK
  TABLES (
    months AS SID_ANALYTICS.SEMANTIC.DIM_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('calendar', 'period', 'mês', 'período')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Reporting months (October 2024 onwards). Snapshots are taken on the snapshot date; KPIs count in their day''s month, alarms, works and problems in the month they started.',
    districts AS SID_ANALYTICS.SEMANTIC.DIM_DISTRICT PRIMARY KEY (DISTRICT)
      WITH SYNONYMS ('distritos', 'regions', 'regiões')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Location')
      COMMENT = 'The 18 mainland districts and the autonomous regions of Madeira and the Azores, each served by one broadband network gateway.',
    sites AS SID_ANALYTICS.SEMANTIC.DIM_SITE PRIMARY KEY (SITE_ID)
      WITH SYNONYMS ('radio sites', 'cell sites', 'base stations', 'sites', 'estações base')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Location')
      COMMENT = 'Radio sites (GeographicSite) with district, municipality, coordinates, radio vendor and backhaul.',
    cells AS SID_ANALYTICS.SEMANTIC.DIM_CELL PRIMARY KEY (CELL_ID)
      WITH SYNONYMS ('radio cells', 'carriers', 'células', 'portadoras')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'PhysicalResource')
      COMMENT = 'LTE and NR cells (Equipment) with band, channel, antenna configuration and the day they went on air.',
    cell_days AS SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY PRIMARY KEY (CELL_ID, KPI_DATE)
      WITH SYNONYMS ('cell KPIs', 'radio KPIs', 'network performance', 'KPI de rádio', 'desempenho da rede')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'Performance')
      COMMENT = 'One row per cell and day: availability, call and session drops, throughput, busy-hour PRB occupation and traffic.',
    cell_hours AS SID_ANALYTICS.SEMANTIC.FCT_CELL_HOUR PRIMARY KEY (CELL_ID, KPI_HOUR)
      WITH SYNONYMS ('hourly cell KPIs', 'blackout hours', 'KPI horários')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'Performance')
      COMMENT = 'One row per cell and hour of 28-29 April 2025 only (the Iberian blackout and the day after): availability, drops and traffic.',
    backhaul_days AS SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_DAY PRIMARY KEY (SITE_ID, KPI_DATE)
      WITH SYNONYMS ('backhaul KPIs', 'transmission load', 'microwave utilisation', 'ocupação do backhaul')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'Performance')
      COMMENT = 'One row per radio site''s backhaul link and day: busy-hour utilisation and throughput, and the capacity the link had that day.',
    olts AS SID_ANALYTICS.SEMANTIC.DIM_OLT PRIMARY KEY (OLT_ID)
      WITH SYNONYMS ('OLT', 'fibre access nodes', 'centrais de fibra')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'PhysicalResource')
      COMMENT = 'Fibre OLTs (Equipment) with their central office, district and vendor.',
    olt_days AS SID_ANALYTICS.SEMANTIC.FCT_OLT_DAY PRIMARY KEY (OLT_ID, KPI_DATE)
      WITH SYNONYMS ('OLT KPIs', 'fibre network performance', 'KPI de OLT')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'Performance')
      COMMENT = 'One row per OLT and day: availability, PON peak load, latency to the gateway, ONTs online, and whether its software was upgraded that night.',
    site_months AS SID_ANALYTICS.SEMANTIC.FCT_SITE_MONTH PRIMARY KEY (SITE_ID, MONTH_START)
      WITH SYNONYMS ('5G coverage', '5G footprint', 'site technologies', 'cobertura 5G')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'PhysicalResource')
      COMMENT = 'One row per radio site and month: the technologies and bands on air on the snapshot date.',
    alarms AS SID_ANALYTICS.SEMANTIC.FCT_NETWORK_ALARM PRIMARY KEY (ALARM_ID)
      WITH SYNONYMS ('network alarms', 'alarmes', 'alarmes de rede')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'ResourceAlarm')
      COMMENT = 'Network alarms (ResourceAlarm, X.733) on the radio sites: planned works, cell faults, and the alarms of the blackout, storms and fires.',
    work_orders AS SID_ANALYTICS.SEMANTIC.FCT_NETWORK_WORK_ORDER PRIMARY KEY (WORK_ORDER_ID)
      WITH SYNONYMS ('network works', 'planned works', 'maintenance', 'ordens de trabalho', 'trabalhos programados')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'WorkOrder')
      COMMENT = 'Network work orders: capacity upgrades, software and maintenance nights on radio sites, street-cabinet and XGS-PON works on the fibre plant with the notices sent before them, and cable repairs after storms and fires.',
    problems AS SID_ANALYTICS.SEMANTIC.FCT_NETWORK_PROBLEM PRIMARY KEY (PROBLEM_ID)
      WITH SYNONYMS ('outages', 'network incidents', 'service problems', 'cortes', 'avarias de rede')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'SERVICE', SID_CORE.GOVERNANCE.SID_ABE = 'ServiceProblem')
      COMMENT = 'Service problems: radio sites out of service, and cuts of the fixed network (fibre per OLT area, MEO''s copper per municipality), with the tickets linked to them.',
    cable_cuts AS SID_ANALYTICS.SEMANTIC.FCT_CABLE_CUT PRIMARY KEY (CABLE_ID, PROBLEM_ID)
      WITH SYNONYMS ('fibre cuts', 'cables cut', 'cable damage', 'cabos cortados')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'PhysicalResource')
      COMMENT = 'Fibre cables storms and fires cut, with their medium, infrastructure owner and repair.',
    cables AS SID_ANALYTICS.SEMANTIC.FCT_FIBRE_CABLE PRIMARY KEY (CABLE_ID)
      WITH SYNONYMS ('fibre plant', 'passive network', 'outside plant', 'rede passiva', 'cabos de fibra')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'PhysicalResource')
      COMMENT = 'The passive fibre plant: feeder cables (one per street cabinet) and distribution cables (one per termination box), with medium, owner, length and district.',
    ip_months AS SID_ANALYTICS.SEMANTIC.FCT_FIXED_IP_MONTH PRIMARY KEY (MONTH_START, DISTRICT, ACCESS_TECHNOLOGY, IPV4_KIND)
      WITH SYNONYMS ('IP addressing', 'IPv6 adoption', 'dual stack', 'endereçamento IP')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'LogicalResource')
      COMMENT = 'Month-end snapshot of the fixed broadband lines with an IPv4 address in use (CGNAT, fixed or public) and of those with an IPv6 prefix too.',
    mobile_ip_months AS SID_ANALYTICS.SEMANTIC.FCT_MOBILE_IP_MONTH PRIMARY KEY (MONTH_START, DISTRICT, PACKET_GATEWAY, APN, PDN_TYPE)
      WITH SYNONYMS ('mobile IPv6', 'mobile dual stack', 'data profiles', 'APN', 'IPv6 móvel')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'SERVICE', SID_CORE.GOVERNANCE.SID_ABE = 'Service')
      COMMENT = 'Month-end snapshot of the active mobile lines by data profile: APN, PDN type (IPv4 or IPv4v6) and the packet gateway anchoring their sessions.',
    mobile_usage_months AS SID_ANALYTICS.SEMANTIC.FCT_MOBILE_USAGE_MONTH PRIMARY KEY (MONTH_START, DISTRICT, IS_M2M)
      WITH SYNONYMS ('mobile traffic', 'mobile data usage', 'consumo de dados móveis', 'tráfego móvel')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'SERVICE', SID_CORE.GOVERNANCE.SID_ABE = 'ServiceUsage')
      COMMENT = 'The customers'' monthly mobile usage by district: data, the part on 5G, voice and SMS, and the lines that used the network.',
    licences AS SID_ANALYTICS.SEMANTIC.FCT_LICENCE PRIMARY KEY (LICENCE_ITEM_ID)
      WITH SYNONYMS ('spectrum', 'frequencies', 'radio licences', 'espectro', 'licenças')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Agreement')
      COMMENT = 'SnowTelco''s licences from ANACOM: the rights of use of its spectrum and the microwave hops of its backhaul, with validity and annual fees.',
    devices AS SID_ANALYTICS.SEMANTIC.FCT_DEVICE PRIMARY KEY (DEVICE_ID)
      WITH SYNONYMS ('customer equipment', 'CPE', 'handsets', 'routers', 'equipamentos', 'terminais')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'PhysicalResource')
      COMMENT = 'Every piece of customer equipment (SIM card, handset, fibre or ADSL router, TV box) with the line it serves, its model and manufacturer, when it went into and out of service and whether it is in service at the end of the data.',
    device_months AS SID_ANALYTICS.SEMANTIC.FCT_DEVICE_MONTH PRIMARY KEY (MONTH_START, DEVICE_TYPE_CODE, MAKER, IS_5G_CAPABLE, IS_M2M, DISTRICT)
      WITH SYNONYMS ('equipment in service', 'installed base', 'parque de equipamentos')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'PhysicalResource')
      COMMENT = 'Customer equipment in service at each month end, installed and removed in the month, by type, manufacturer and district. The in-service counts are month-end snapshots: read them one month at a time.',
    number_months AS SID_ANALYTICS.SEMANTIC.FCT_NUMBER_MONTH PRIMARY KEY (MONTH_START, NUMBER_TYPE, NUMBER_ORIGIN, DISTRICT)
      WITH SYNONYMS ('phone numbers', 'numbering', 'MSISDN', 'numeração')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'LogicalResource')
      COMMENT = 'Phone numbers (mobile, fixed geographic, M2M) in use at each month end, brought into use, ported out and released in the month, by origin (SnowTelco''s own ranges or ported in) and district. The in-use counts are month-end snapshots: read them one month at a time.',
    fixed_usage_months AS SID_ANALYTICS.SEMANTIC.FCT_FIXED_USAGE_MONTH PRIMARY KEY (MONTH_START, DISTRICT, SERVICE_CODE, ACCESS_TECHNOLOGY, IS_BUSINESS)
      WITH SYNONYMS ('fixed internet usage', 'fixed voice usage', 'consumo fixo')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'SERVICE', SID_CORE.GOVERNANCE.SID_ABE = 'ServiceUsage')
      COMMENT = 'The customers'' monthly fixed internet data and fixed voice minutes by district, technology and market, with the lines active the whole month for per-line averages.',
    usage_days AS SID_ANALYTICS.SEMANTIC.FCT_USAGE_DAY PRIMARY KEY (USAGE_DATE, SERVICE_CODE, ROAMING_COUNTRY)
      WITH SYNONYMS ('daily traffic', 'daily usage', 'consumo diário')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'SERVICE', SID_CORE.GOVERNANCE.SID_ABE = 'ServiceUsage')
      COMMENT = 'The customers'' daily use of each service (mobile, fixed internet, fixed voice), with the country a mobile line was in that day. Only the last 90 days (26 August to 23 November 2026) and the storyline weeks are kept.',
    usage_hours AS SID_ANALYTICS.SEMANTIC.FCT_USAGE_HOUR PRIMARY KEY (USAGE_DATE, HOUR_OF_DAY, SERVICE_CODE)
      WITH SYNONYMS ('hourly traffic', 'time of day', 'busy hour', 'hora de ponta')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'SERVICE', SID_CORE.GOVERNANCE.SID_ABE = 'ServiceUsage')
      COMMENT = 'Calls made, SMS sent and mobile data by hour of day for 17 to 23 November 2026: a tenth of the lines'' events, scaled to each day''s totals of every line.',
    visitor_days AS SID_ANALYTICS.SEMANTIC.FCT_ROAMING_VISITOR_DAY PRIMARY KEY (VISIT_DATE, DISTRICT, HOME_COUNTRY)
      WITH SYNONYMS ('roaming visitors', 'inbound roamers', 'tourists', 'visitantes em roaming')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Usage')
      COMMENT = 'Foreign visitors on SnowTelco''s network by day, district and home country: visitor-site-days, data and minutes. Only the storyline weeks and the last 14 days (10 to 23 November 2026) are kept.',
    plan_months AS SID_ANALYTICS.SEMANTIC.FCT_PLAN_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('plan', 'budget', 'targets', 'objetivos', 'plano anual')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE', SID_CORE.GOVERNANCE.SID_ABE = 'Goal')
      COMMENT = 'The annual plan''s monthly targets for the company KPIs (SID Goals), from January 2025; months before have none.',
    site_priorities AS SID_ANALYTICS.SEMANTIC.FCT_SITE_PRIORITY PRIMARY KEY (QUARTER_START, SITE_ID)
      WITH SYNONYMS ('capex priorities', 'value-based capex', 'capacity plan by value', 'prioridades de investimento')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'PhysicalResource')
      COMMENT = 'Each complete quarter''s capacity plan ranked by value: every radio site''s congested days, the customers and revenue around it (its H3 hexagon), the revenue at risk, whether the plan upgraded it and what a value-based plan of the same size would do.',
    hex_anomaly_days AS SID_ANALYTICS.SEMANTIC.FCT_HEX_ANOMALY_DAY PRIMARY KEY (H3_R6, DAY)
      WITH SYNONYMS ('anomaly radar', 'traffic anomalies', 'network anomalies', 'anomalias de tráfego')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'Performance')
      COMMENT = 'The network anomaly radar: each H3 hexagon''s daily mobile traffic against its usual level, the anomaly model''s and a benchmark rule''s flags, and the answer key of crowds and outages they are graded against.',
    anomaly_events AS SID_ANALYTICS.SEMANTIC.FCT_ANOMALY_EVENT PRIMARY KEY (EVENT_KEY)
      WITH SYNONYMS ('public events', 'crowds and storms', 'eventos públicos')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Event')
      COMMENT = 'Public events that move mobile traffic (crowds, storms, wildfires, the blackout, a DDoS, the summer movement of residents) and how the anomaly radar did on each.',

    resilience_assets AS SID_ANALYTICS.SEMANTIC.FCT_RESILIENCE_ASSET PRIMARY KEY (ASSET_ID)
      WITH SYNONYMS ('resilience', 'hardening plan', 'network hardening', 'resiliência', 'enterrar cabos', 'baterias')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'PhysicalResource')
      COMMENT = 'Resilience by value: every fibre cable and radio site, with its failures, the customer-hours it is expected to lose a year, the hardening that would keep them (bury an aerial cable, four more hours of battery at a site), its cost and its value rank by euros per customer-hour kept.',
    resilience_backtest AS SID_ANALYTICS.SEMANTIC.FCT_RESILIENCE_BACKTEST PRIMARY KEY (RANKING, PCT_KM)
      WITH SYNONYMS ('resilience back-test')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'PhysicalResource')
      COMMENT = 'How well each ranking of the aerial cables, set before the latest year, found the customer-hours that year lost: by exposure, by the cuts before, or at random.',
    resilience_budget AS SID_ANALYTICS.SEMANTIC.FCT_RESILIENCE_CURVE PRIMARY KEY (BUDGET_EUR)
      WITH SYNONYMS ('hardening budget', 'resilience curve')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'PhysicalResource')
      COMMENT = 'What each budget buys, best value first: the cables and sites hardened, their cost, the customer-hours a year they keep and the outage credits they avoid.',
    battery_scenarios AS SID_ANALYTICS.SEMANTIC.FCT_BATTERY_SCENARIO PRIMARY KEY (EXTRA_HOURS, EVENT)
      WITH SYNONYMS ('battery scenarios', 'battery autonomy')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'PhysicalResource')
      COMMENT = 'For each blackout, storm and fire of the data, what one, two, four or eight more hours of battery at every site would have kept on air.'
  )
  RELATIONSHIPS (
    sites_to_districts AS sites (DISTRICT) REFERENCES districts,
    cells_to_sites AS cells (SITE_ID) REFERENCES sites,
    cell_days_to_cells AS cell_days (CELL_ID) REFERENCES cells,
    cell_days_to_months AS cell_days (MONTH_START) REFERENCES months,
    cell_hours_to_cells AS cell_hours (CELL_ID) REFERENCES cells,
    cell_hours_to_months AS cell_hours (MONTH_START) REFERENCES months,
    backhaul_days_to_sites AS backhaul_days (SITE_ID) REFERENCES sites,
    backhaul_days_to_months AS backhaul_days (MONTH_START) REFERENCES months,
    olts_to_districts AS olts (DISTRICT) REFERENCES districts,
    olt_days_to_olts AS olt_days (OLT_ID) REFERENCES olts,
    olt_days_to_months AS olt_days (MONTH_START) REFERENCES months,
    site_months_to_sites AS site_months (SITE_ID) REFERENCES sites,
    site_months_to_months AS site_months (MONTH_START) REFERENCES months,
    alarms_to_sites AS alarms (SITE_ID) REFERENCES sites,
    alarms_to_months AS alarms (RAISED_MONTH) REFERENCES months,
    work_orders_to_districts AS work_orders (DISTRICT) REFERENCES districts,
    work_orders_to_months AS work_orders (WORK_MONTH) REFERENCES months,
    problems_to_districts AS problems (DISTRICT) REFERENCES districts,
    problems_to_months AS problems (RAISED_MONTH) REFERENCES months,
    cable_cuts_to_districts AS cable_cuts (DISTRICT) REFERENCES districts,
    cable_cuts_to_months AS cable_cuts (CUT_MONTH) REFERENCES months,
    cables_to_districts AS cables (DISTRICT) REFERENCES districts,
    ip_months_to_districts AS ip_months (DISTRICT) REFERENCES districts,
    ip_months_to_months AS ip_months (MONTH_START) REFERENCES months,
    mobile_ip_months_to_districts AS mobile_ip_months (DISTRICT) REFERENCES districts,
    mobile_ip_months_to_months AS mobile_ip_months (MONTH_START) REFERENCES months,
    mobile_usage_months_to_districts AS mobile_usage_months (DISTRICT) REFERENCES districts,
    mobile_usage_months_to_months AS mobile_usage_months (MONTH_START) REFERENCES months,
    devices_to_districts AS devices (DISTRICT) REFERENCES districts,
    device_months_to_districts AS device_months (DISTRICT) REFERENCES districts,
    device_months_to_months AS device_months (MONTH_START) REFERENCES months,
    number_months_to_districts AS number_months (DISTRICT) REFERENCES districts,
    number_months_to_months AS number_months (MONTH_START) REFERENCES months,
    fixed_usage_months_to_districts AS fixed_usage_months (DISTRICT) REFERENCES districts,
    fixed_usage_months_to_months AS fixed_usage_months (MONTH_START) REFERENCES months,
    usage_days_to_months AS usage_days (MONTH_START) REFERENCES months,
    usage_hours_to_months AS usage_hours (MONTH_START) REFERENCES months,
    visitor_days_to_districts AS visitor_days (DISTRICT) REFERENCES districts,
    visitor_days_to_months AS visitor_days (MONTH_START) REFERENCES months,
    plan_months_to_months AS plan_months (MONTH_START) REFERENCES months,
    site_priorities_to_months AS site_priorities (QUARTER_START) REFERENCES months,
    hex_anomaly_days_to_districts AS hex_anomaly_days (DISTRICT) REFERENCES districts,
    hex_anomaly_days_to_months AS hex_anomaly_days (MONTH_START) REFERENCES months,
    anomaly_events_to_months AS anomaly_events (START_MONTH) REFERENCES months,

    resilience_assets_to_districts AS resilience_assets (DISTRICT) REFERENCES districts
  )
  FACTS (
    cell_days.prb_pct AS cell_days.PRB_PCT COMMENT = 'Busy-hour downlink PRB occupation of the cell that day (%)',
    cell_days.availability_pct AS cell_days.AVAILABILITY_PCT COMMENT = 'Availability of the cell that day (%), unplanned downtime only',
    cell_days.traffic_gb AS cell_days.TRAFFIC_GB COMMENT = 'Data the cell carried that day (GB)',
    alarms.alarm_minutes AS alarms.DURATION_MINUTES COMMENT = 'Minutes from raised to cleared',
    work_orders.work_minutes AS work_orders.DURATION_MINUTES COMMENT = 'Minutes from start to end of the work',
    problems.problem_hours AS problems.DURATION_HOURS COMMENT = 'Hours from raised to cleared',
    cable_cuts.repair_hours AS cable_cuts.REPAIR_HOURS COMMENT = 'Hours from the cut to the repair',
    cables.cable_length_m AS cables.LENGTH_M COMMENT = 'Cable length in metres',
    licences.licence_mhz AS licences.MHZ COMMENT = 'MHz of the right of use, or the hop''s channel width',
    licences.licence_fee_eur AS licences.ANNUAL_FEE_EUR COMMENT = 'Annual fee to ANACOM (EUR)',
    backhaul_days.backhaul_utilisation_pct AS backhaul_days.UTILISATION_PCT COMMENT = 'Busy-hour utilisation of the link that day (%)',
    backhaul_days.backhaul_throughput_mbps AS backhaul_days.THROUGHPUT_MBPS COMMENT = 'Busy-hour throughput of the link that day (Mbit/s)',
    olt_days.pon_peak_pct AS olt_days.PON_PEAK_PCT COMMENT = 'Busy-hour load of the OLT''s most loaded PON tree that day (%)',
    mobile_usage_months.mobile_data_gb AS mobile_usage_months.DATA_GB COMMENT = 'Mobile data used (GB)'
  )
  DIMENSIONS (
    months.month AS months.MONTH_START WITH SYNONYMS ('month start', 'mês') COMMENT = 'First day of the month',
    months.month_label AS months.MONTH_LABEL COMMENT = 'Month as YYYY-MM',
    months.quarter AS months.QUARTER WITH SYNONYMS ('trimestre') COMMENT = 'Quarter as YYYYQn, e.g. 2025Q3',
    months.year AS months.YEAR WITH SYNONYMS ('ano'),
    months.snapshot_date AS months.SNAPSHOT_DATE COMMENT = 'Day of the month-end snapshot: the last day of the month, or the latest data date for the current month',
    months.is_complete_month AS months.IS_COMPLETE COMMENT = 'FALSE for the current, partial month',

    districts.district AS districts.DISTRICT WITH SYNONYMS ('distrito')
      COMMENT = 'One of the 18 mainland districts (Lisboa, Porto, Braga ...) or Região Autónoma da Madeira / dos Açores',
    districts.region AS districts.REGION COMMENT = 'Continente, Madeira or Açores',
    districts.gateway AS districts.BNG_CODE WITH SYNONYMS ('BNG', 'broadband network gateway') COMMENT = 'Gateway serving the district''s fixed accesses, e.g. BNG04-BRAG',

    sites.site_code AS sites.SITE_CODE WITH SYNONYMS ('site', 'código do site') COMMENT = 'Site code, e.g. LIS091',
    sites.site_name AS sites.SITE_NAME COMMENT = 'Site code and locality',
    sites.site_municipality AS sites.MUNICIPALITY WITH SYNONYMS ('concelho') COMMENT = 'Municipality of the site',
    sites.ran_vendor AS sites.RAN_VENDOR WITH SYNONYMS ('vendor', 'fornecedor') COMMENT = 'Ericsson (from Aveiro and Viseu northwards, and the islands) or Nokia (the rest of the mainland: Lisbon, the south and most of the centre)',
    sites.is_central_office AS sites.IS_CENTRAL_OFFICE COMMENT = 'TRUE when the site is also its municipality''s central office',
    sites.backhaul AS sites.BACKHAUL WITH SYNONYMS ('transmission', 'transmissão') COMMENT = 'Fibra or Feixe hertziano (microwave) to the central office; NULL at a central office',
    sites.site_in_service_date AS sites.IN_SERVICE_DATE COMMENT = 'Day the site went into service',
    sites.backhaul_band AS sites.BACKHAUL_BAND COMMENT = 'Microwave band of the backhaul: 13, 18, 23 or 38 GHz, or 80 GHz (banda E); NULL for fibre',
    sites.backhaul_capacity_mbps AS sites.BACKHAUL_CAPACITY_MBPS WITH SYNONYMS ('backhaul capacity', 'capacidade do backhaul')
      COMMENT = 'Capacity of the site''s backhaul today (Mbit/s): 1000 or 10000 for fibre, 242 to 965 for microwave, 1519 for E-band',
    sites.backhaul_channel_mhz AS sites.BACKHAUL_CHANNEL_MHZ COMMENT = 'Microwave channel width today (MHz), after any widening',
    sites.site_latitude AS sites.LATITUDE COMMENT = 'Latitude of the site (WGS84)',
    sites.site_longitude AS sites.LONGITUDE COMMENT = 'Longitude of the site (WGS84)',
    sites.site_h3_r6 AS sites.H3_R6 WITH SYNONYMS ('hexagon', 'H3 cell') COMMENT = 'H3 cell of the site, resolution 6 (about 36 km2), for maps',
    sites.site_h3_r7 AS sites.H3_R7 COMMENT = 'H3 cell of the site, resolution 7 (about 5 km2), for maps',

    cells.cell_name AS cells.CELL_NAME COMMENT = 'Cell name, e.g. LIS091_2L: site, sector and layer (L 800/1800 MHz, U 2100 MHz, T 2600 MHz, C 700 MHz, N 3.6 GHz)',
    cells.technology AS cells.TECHNOLOGY WITH SYNONYMS ('4G or 5G', 'RAT', 'tecnologia') COMMENT = '4G (LTE) or 5G (NR)',
    cells.band AS cells.BAND WITH SYNONYMS ('3GPP band', 'banda') COMMENT = 'B20 (800 MHz), B3 (1800 MHz), B1 (2100 MHz), B7 (2600 MHz), n28 (700 MHz) or n78 (3.6 GHz)',
    cells.frequency_band AS cells.FREQUENCY_BAND WITH SYNONYMS ('frequency', 'faixa de frequências') COMMENT = '800 MHz, 1800 MHz, 2100 MHz, 2600 MHz, 700 MHz or 3,6 GHz',
    cells.channel_mhz AS cells.CHANNEL_MHZ COMMENT = 'Channel width in MHz',
    cells.antenna_config AS cells.ANTENNA_CONFIG WITH SYNONYMS ('MIMO') COMMENT = 'Transmit and receive chains, e.g. 2T2R, 4T4R, 64T64R (MIMO massivo)',
    cells.cell_on_air_date AS cells.ON_AIR_DATE COMMENT = 'Day the cell went on air',
    cells.is_capacity_upgrade_cell AS cells.IS_CAPACITY_UPGRADE COMMENT = 'TRUE for cells a capacity upgrade added (2100 MHz, 2600 MHz, or 3.6 GHz on a 700 MHz site)',

    cell_days.kpi_date AS cell_days.KPI_DATE WITH SYNONYMS ('day', 'dia') COMMENT = 'Day of the KPIs',
    cell_days.is_congested AS cell_days.IS_CONGESTED COMMENT = 'TRUE when the cell''s busy-hour PRB passed 80% that day (the planning threshold)',
    cell_days.is_down_all_day AS cell_days.IS_DOWN_ALL_DAY COMMENT = 'TRUE when the cell was unavailable the whole day',

    cell_hours.kpi_hour AS cell_hours.KPI_HOUR WITH SYNONYMS ('hour', 'hora') COMMENT = 'Start of the hour, Lisbon time (28-29 April 2025 only)',
    cell_hours.cell_hour_date AS cell_hours.KPI_DATE COMMENT = 'Day of the hour: 2025-04-28 or 2025-04-29',
    cell_hours.hour_of_day AS cell_hours.HOUR_OF_DAY COMMENT = 'Hour of the day (0 to 23)',
    cell_hours.is_down_hour AS cell_hours.IS_DOWN COMMENT = 'TRUE when the cell was unavailable the whole hour',

    backhaul_days.backhaul_date AS backhaul_days.KPI_DATE COMMENT = 'Day of the backhaul KPIs',
    backhaul_days.backhaul_day_capacity_mbps AS backhaul_days.CAPACITY_MBPS COMMENT = 'Capacity the link had that day (Mbit/s)',
    backhaul_days.is_backhaul_over_threshold AS backhaul_days.IS_OVER_THRESHOLD
      COMMENT = 'TRUE when the busy-hour utilisation passed 70% that day (the upgrade threshold: 10 such days in a quarter order the next step)',
    backhaul_days.is_backhaul_saturated AS backhaul_days.IS_SATURATED COMMENT = 'TRUE when the link ran full (100%) in the busy hour',

    olts.olt_code AS olts.OLT_CODE WITH SYNONYMS ('OLT') COMMENT = 'OLT code, e.g. OLT-BARC-11',
    olts.olt_model AS olts.MODEL COMMENT = 'Huawei MA5800-X17 or Nokia ISAM FX-16',
    olts.olt_vendor AS olts.VENDOR COMMENT = 'Huawei or Nokia',
    olts.olt_municipality AS olts.MUNICIPALITY COMMENT = 'Municipality of the OLT''s central office',

    olt_days.olt_kpi_date AS olt_days.KPI_DATE COMMENT = 'Day of the OLT KPIs',
    olt_days.is_degraded_olt_day AS olt_days.IS_DEGRADED COMMENT = 'TRUE when the OLT''s availability was under 99.9% that day',
    olt_days.had_software_night AS olt_days.HAD_SOFTWARE_NIGHT COMMENT = 'TRUE when the OLT''s software was upgraded that night (planned, excluded from availability)',

    alarms.alarm_number AS alarms.ALARM_NUMBER COMMENT = 'Alarm ID, e.g. ALM-20251022-115979',
    alarms.alarm_raised_ts AS alarms.RAISED_TS COMMENT = 'When the alarm was raised, Lisbon time',
    alarms.alarm_cleared_ts AS alarms.CLEARED_TS COMMENT = 'When the alarm cleared, Lisbon time',
    alarms.alarm_date AS alarms.RAISED_DATE COMMENT = 'Day the alarm was raised',
    alarms.alarm_hour AS alarms.RAISED_HOUR COMMENT = 'Hour of the day the alarm was raised (0 to 23)',
    alarms.alarm_cleared_hour AS DATE_TRUNC('hour', alarms.CLEARED_TS) COMMENT = 'Hour the alarm cleared, as a timestamp',
    alarms.is_planned_alarm AS alarms.IS_PLANNED WITH SYNONYMS ('planned outage', 'interrupção programada') COMMENT = 'TRUE for planned works (night window 00:00-06:00, announced, excluded from availability and SLAs)',
    alarms.severity AS alarms.SEVERITY COMMENT = 'critical, major, minor or warning',
    alarms.probable_cause AS alarms.PROBABLE_CAUSE COMMENT = 'X.733 probable cause: powerProblem, lossOfSignal, equipmentMalfunction, softwareError, timingProblem, unavailable ...',
    alarms.specific_problem AS alarms.SPECIFIC_PROBLEM COMMENT = 'The specific problem, e.g. Falha de alimentação AC, Perda de sincronismo, Trabalho programado: ...',
    alarms.alarm_event AS alarms.EVENT WITH SYNONYMS ('event', 'evento') COMMENT = 'Real event behind the alarm: Apagão ibérico de 28/04/2025, a storm (Tempestade Kristin, Depressão Martinho ...) or a fire (Incêndio de Arganil ...)',
    alarms.alarm_event_kind AS alarms.EVENT_KIND COMMENT = 'Apagão, Tempestade or Incêndio',
    alarms.is_power_failure AS alarms.IS_POWER_FAILURE COMMENT = 'TRUE for mains power failures (Falha de alimentação)',
    alarms.is_service_affecting AS alarms.IS_SERVICE_AFFECTING COMMENT = 'TRUE when the alarm affects service',
    alarms.detector_cell AS alarms.DETECTOR_CELL COMMENT = 'Cell that raised the alarm (the site''s first LTE cell for site-wide alarms)',
    alarms.detector_kind AS alarms.DETECTOR_KIND COMMENT = 'Célula, OLT (its software nights) or Ligação de backhaul (its upgrade nights)',
    alarms.detector_code AS alarms.DETECTOR_CODE COMMENT = 'Cell, OLT or backhaul link that raised the alarm',
    alarms.managed_object_class AS alarms.MANAGED_OBJECT_CLASS COMMENT = 'EUtranCellFDD, NRCellDU, PowerSystem, Cabinet, OLT or TransportLink',

    work_orders.work_order_number AS work_orders.WORK_ORDER_NUMBER COMMENT = 'Work order number, e.g. OTR-77966',
    work_orders.work_domain AS work_orders.WORK_DOMAIN COMMENT = 'Rede rádio or Rede de fibra',
    work_orders.work_kind AS work_orders.WORK_KIND WITH SYNONYMS ('type of work', 'tipo de trabalho')
      COMMENT = 'Radio: Ativação de capacidade, Ampliação do backhaul, Atualização de software, Manutenção preventiva; fibre: Intervenção no armário de rua, Instalação de placa XGS-PON, Atualização de software do OLT, Desvio de cabo por obras de terceiros, Reparação de cabo',
    work_orders.work_description AS work_orders.DESCRIPTION COMMENT = 'What was done, e.g. Ativação de portadora LTE 2100 MHz (B1), Atualização de software Nokia SRAN 25R1',
    work_orders.is_planned_work AS work_orders.IS_PLANNED COMMENT = 'TRUE for planned works (night window 00:00-06:00); FALSE for cable repairs after a cut',
    work_orders.capacity_band AS work_orders.CAPACITY_BAND COMMENT = 'Band a capacity upgrade added: B1 (2100 MHz), B7 (2600 MHz) or n78 (3.6 GHz)',
    work_orders.repair_event AS work_orders.REPAIR_EVENT COMMENT = 'Storm or fire a cable repair followed, e.g. Tempestade Kristin',
    work_orders.work_site_code AS work_orders.SITE_CODE COMMENT = 'Radio site of a radio work',
    work_orders.worked_on AS work_orders.RESOURCE_CODE COMMENT = 'What was worked on: a site cabinet, backhaul link, street cabinet, OLT card, OLT or cable',
    work_orders.alert_number AS work_orders.ALERT_NUMBER WITH SYNONYMS ('capacity alert', 'alerta de capacidade')
      COMMENT = 'Capacity alert of the quarterly review behind a capacity or backhaul upgrade, e.g. ALC-20250402-77',
    work_orders.alert_date AS work_orders.ALERT_DATE COMMENT = 'Day the capacity alert was raised (first office day after the quarter reviewed)',
    work_orders.crew AS work_orders.CREW WITH SYNONYMS ('contractor', 'equipa', 'empreiteiro') COMMENT = 'SnowTelco (network operations) or the regional contractor',
    work_orders.work_date AS work_orders.WORK_DATE COMMENT = 'Day the work started (the night of a planned work, the day of the cut for a repair)',
    work_orders.work_status AS work_orders.STATUS COMMENT = 'Concluída or Em curso',

    problems.problem_number AS problems.PROBLEM_NUMBER COMMENT = 'Problem identifier, e.g. SP-20260128-F2510',
    problems.problem_kind AS problems.PROBLEM_KIND COMMENT = 'Indisponibilidade de site (a radio site out of service) or Corte de rede fixa',
    problems.affected_network AS problems.NETWORK COMMENT = 'Rede rádio, Fibra or Cobre (MEO''s wholesale ADSL)',
    problems.problem_site_code AS problems.SITE_CODE COMMENT = 'Radio site out of service',
    problems.olt_area AS problems.OLT_CODE COMMENT = 'OLT area of a fibre cut, e.g. OLT-VILA-68',
    problems.problem_municipality AS problems.MUNICIPALITY COMMENT = 'Municipality of the problem',
    problems.problem_event AS problems.EVENT COMMENT = 'Real event behind the problem, e.g. Tempestade Kristin, Apagão ibérico de 28/04/2025',
    problems.problem_event_kind AS problems.EVENT_KIND COMMENT = 'Apagão, Tempestade or Incêndio',
    problems.problem_date AS problems.RAISED_DATE COMMENT = 'Day the problem started',
    problems.is_open_problem AS problems.IS_OPEN COMMENT = 'TRUE when still open at the end of the data',
    problems.problem_latitude AS problems.LATITUDE COMMENT = 'Where the problem is mapped: the radio site, or the central office of the cut''s OLT (MEO''s copper: of its municipality)',
    problems.problem_longitude AS problems.LONGITUDE COMMENT = 'Longitude of that place (WGS84)',
    problems.problem_h3_r7 AS problems.H3_R7 COMMENT = 'H3 cell of that place, resolution 7 (about 5 km2), for maps',

    cable_cuts.cut_cable_code AS cable_cuts.CABLE_CODE COMMENT = 'Cable cut, e.g. CB-ARM-1317-0258 (feeder of a street cabinet) or CB-CTO-1317-015741 (to a termination box)',
    cable_cuts.cut_cable_kind AS cable_cuts.CABLE_KIND COMMENT = 'Alimentação (feeder: a whole street cabinet down) or Distribuição (one termination box down)',
    cable_cuts.cut_medium AS cable_cuts.MEDIUM COMMENT = 'Aéreo (poles), Subterrâneo (ducts) or Fachada (building facades)',
    cable_cuts.cut_infrastructure_owner AS cable_cuts.INFRASTRUCTURE_OWNER COMMENT = 'MEO (ORAP) poles, MEO (ORAC) ducts, E-REDES poles, Própria or Proprietário do edifício',
    cable_cuts.cut_event AS cable_cuts.EVENT COMMENT = 'Storm or fire, e.g. Tempestade Kristin',
    cable_cuts.cut_event_kind AS cable_cuts.EVENT_KIND COMMENT = 'Tempestade or Incêndio',
    cable_cuts.cut_date AS cable_cuts.CUT_DATE COMMENT = 'Day the cable was cut',
    cable_cuts.is_rebuild AS cable_cuts.IS_REBUILD COMMENT = 'TRUE when the route had to be rebuilt (the long repairs)',
    cable_cuts.is_repaired AS cable_cuts.IS_REPAIRED COMMENT = 'TRUE when repaired by the end of the data',
    cable_cuts.repair_work_order AS cable_cuts.REPAIR_WORK_ORDER COMMENT = 'Repair work order, e.g. OTR-50814',
    cable_cuts.cut_problem_number AS cable_cuts.PROBLEM_NUMBER COMMENT = 'Fixed-network cut the cable caused',
    cable_cuts.cut_latitude AS cable_cuts.LATITUDE COMMENT = 'Latitude of the cut cable''s street cabinet (WGS84)',
    cable_cuts.cut_longitude AS cable_cuts.LONGITUDE COMMENT = 'Longitude of the cut cable''s street cabinet',
    cable_cuts.cut_h3_r7 AS cable_cuts.H3_R7 COMMENT = 'H3 cell of the cut cable''s street cabinet, resolution 7 (about 5 km2), for maps',

    cables.cable_code AS cables.CABLE_CODE COMMENT = 'Cable code, e.g. CB-ARM-1317-0258',
    cables.cable_kind AS cables.CABLE_KIND WITH SYNONYMS ('feeder or distribution') COMMENT = 'Alimentação (central office to street cabinet) or Distribuição (street cabinet to termination box)',
    cables.cabinet_code AS cables.CABINET_CODE WITH SYNONYMS ('street cabinet', 'armário') COMMENT = 'Street cabinet, e.g. ARM-1317-0258',
    cables.cable_medium AS cables.MEDIUM WITH SYNONYMS ('aerial or underground', 'meio') COMMENT = 'Aéreo (poles), Subterrâneo (ducts) or Fachada (building facades)',
    cables.infrastructure_owner AS cables.INFRASTRUCTURE_OWNER WITH SYNONYMS ('duct owner', 'pole owner')
      COMMENT = 'MEO (ORAP) poles and MEO (ORAC) ducts (MEO''s regulated offers), E-REDES poles, Própria (SnowTelco''s own) or Proprietário do edifício',
    cables.fibres AS cables.FIBRES COMMENT = 'Fibres in the cable',
    cables.cable_built_year AS cables.BUILT_YEAR COMMENT = 'Year the cable was installed',

    ip_months.access_technology AS ip_months.ACCESS_TECHNOLOGY COMMENT = 'Fibra or ADSL',
    ip_months.ipv4_kind AS ip_months.IPV4_KIND WITH SYNONYMS ('address type')
      COMMENT = 'CGNAT (a public address shared by 128 lines, a port block each), IP fixo (business fixed IP) or IP público a pedido',

    mobile_ip_months.packet_gateway AS mobile_ip_months.PACKET_GATEWAY WITH SYNONYMS ('PGW', 'gateway de pacotes')
      COMMENT = 'PGW01-LISB (Lisbon, south and the islands) or PGW02-PORT (north and centre)',
    mobile_ip_months.apn AS mobile_ip_months.APN COMMENT = 'internet, or iot for M2M lines',
    mobile_ip_months.pdn_type AS mobile_ip_months.PDN_TYPE WITH SYNONYMS ('IPv4 or IPv4v6', 'tipo de PDN')
      COMMENT = 'IPv4, or IPv4v6 (dual stack); M2M lines stay on IPv4',

    mobile_usage_months.is_m2m_usage AS mobile_usage_months.IS_M2M COMMENT = 'TRUE for the usage of M2M/IoT SIMs',

    devices.device_type AS devices.DEVICE_TYPE WITH SYNONYMS ('equipment type', 'tipo de equipamento')
      COMMENT = 'Cartão SIM, Telemóvel, Router de fibra (ONT), Router ADSL or Box de televisão',
    devices.device_model AS devices.MODEL WITH SYNONYMS ('model', 'modelo') COMMENT = 'Model with its manufacturer, e.g. Samsung Galaxy A55 or Huawei HG8245X6',
    devices.device_maker AS devices.MAKER WITH SYNONYMS ('manufacturer', 'brand', 'fabricante', 'marca') COMMENT = 'Manufacturer, e.g. Apple, Samsung, Huawei, ZTE; NULL for SIM cards',
    devices.is_5g_handset AS devices.IS_5G_CAPABLE COMMENT = 'Handsets: TRUE when the model supports 5G',
    devices.is_device_in_service AS devices.IS_IN_SERVICE COMMENT = 'TRUE when in service at the end of the data',
    devices.device_removal_reason AS devices.REMOVAL_REASON COMMENT = 'Desativado (replaced while the line continued, e.g. a SIM swap) or Fim da linha; NULL while in service',
    devices.device_in_service_from AS devices.IN_SERVICE_FROM COMMENT = 'Day it went into service',
    devices.is_business_device AS devices.IS_BUSINESS COMMENT = 'TRUE when the customer is a business',

    device_months.equipment_type AS device_months.DEVICE_TYPE COMMENT = 'Cartão SIM, Telemóvel, Router de fibra (ONT), Router ADSL or Box de televisão',
    device_months.equipment_maker AS device_months.MAKER COMMENT = 'Manufacturer; n/d for SIM cards',
    device_months.is_5g_capable AS device_months.IS_5G_CAPABLE COMMENT = 'Handsets: TRUE when the model supports 5G (FALSE for other equipment)',
    device_months.is_m2m_sim AS device_months.IS_M2M COMMENT = 'SIM cards: TRUE for M2M/IoT lines (FALSE for other equipment)',

    number_months.number_type AS number_months.NUMBER_TYPE WITH SYNONYMS ('kind of number', 'tipo de número') COMMENT = 'Número móvel, Número fixo geográfico or Número M2M',
    number_months.number_origin AS number_months.NUMBER_ORIGIN WITH SYNONYMS ('origin', 'origem')
      COMMENT = 'Numeração SnowTelco (its own ranges) or Portado de <operator>, e.g. Portado de MEO',
    number_months.is_ported_in AS number_months.IS_PORTED_IN COMMENT = 'TRUE for numbers ported in from another operator',

    fixed_usage_months.fixed_service AS fixed_usage_months.SERVICE WITH SYNONYMS ('fixed service') COMMENT = 'Internet fixa or Voz fixa',
    fixed_usage_months.fixed_access_technology AS fixed_usage_months.ACCESS_TECHNOLOGY COMMENT = 'Fixed internet: FTTH (GPON) or ADSL2+; n/d for fixed voice',
    fixed_usage_months.is_business_usage AS fixed_usage_months.IS_BUSINESS COMMENT = 'TRUE for the lines of business customers',

    usage_days.usage_date AS usage_days.USAGE_DATE WITH SYNONYMS ('day', 'dia') COMMENT = 'Day of use (the last 90 days and the storyline weeks)',
    usage_days.usage_service AS usage_days.SERVICE WITH SYNONYMS ('service', 'serviço') COMMENT = 'Móvel, Internet fixa or Voz fixa',
    usage_days.roaming_country AS usage_days.ROAMING_COUNTRY WITH SYNONYMS ('country abroad', 'destination', 'país')
      COMMENT = 'Country a mobile line was in that day, e.g. Espanha; Portugal when at home',
    usage_days.is_abroad AS usage_days.ROAMING_COUNTRY <> 'Portugal' COMMENT = 'TRUE for mobile line-days abroad',

    usage_hours.hour_date AS usage_hours.USAGE_DATE COMMENT = 'Day (17 to 23 November 2026)',
    usage_hours.hour_of_day AS usage_hours.HOUR_OF_DAY COMMENT = 'Hour the call, SMS or session started, 0 to 23 (Lisbon time)',
    usage_hours.hour_label AS usage_hours.HOUR_LABEL WITH SYNONYMS ('hour', 'hora') COMMENT = 'Hour as HH:00, e.g. 09:00',
    usage_hours.day_type AS usage_hours.DAY_TYPE COMMENT = 'Dia útil or Fim de semana',
    usage_hours.hourly_service AS usage_hours.SERVICE COMMENT = 'Chamadas de voz, SMS or Dados móveis',

    visitor_days.visit_date AS visitor_days.VISIT_DATE COMMENT = 'Day (the storyline weeks and the last 14 days)',
    visitor_days.visitor_home_country AS visitor_days.HOME_COUNTRY WITH SYNONYMS ('visitor country', 'nationality', 'país de origem')
      COMMENT = 'Country of the visitors'' operator, e.g. Reino Unido, Alemanha, Espanha',

    licences.licence_number AS licences.LICENCE_NUMBER COMMENT = 'TDUF-SNOWTELCO (spectrum rights of use) or LRSF-SNOWTELCO (fixed-service microwave licence)',
    licences.licence_kind AS licences.LICENCE_KIND COMMENT = 'Direitos de utilização de frequências or Feixes hertzianos (serviço fixo)',
    licences.licence_item AS licences.ITEM_CODE COMMENT = 'Right of use (SPEC-700, SPEC-3600 ...) or microwave hop (FH- and the site)',
    licences.licence_band AS licences.BAND WITH SYNONYMS ('spectrum band') COMMENT = 'e.g. 700 MHz, 3600 MHz, or 13 to 80 GHz for microwave',
    licences.band_code AS licences.BAND_CODE COMMENT = '3GPP band of a right of use, e.g. n78, B28/n28',
    licences.duplex AS licences.DUPLEX COMMENT = 'FDD or TDD; Bidirecional for microwave hops',
    licences.award AS licences.AWARD COMMENT = 'Concurso público UMTS (2000), Leilão multifaixa (2011) or Leilão 5G e outras faixas (2021)',
    licences.licence_valid_from AS licences.VALID_FROM COMMENT = 'Start of the right or of the hop',
    licences.licence_valid_to AS licences.VALID_TO COMMENT = 'End of the right of use',
    licences.renewal_proposed_to AS licences.RENEWAL_PROPOSED_TO COMMENT = 'End proposed in ANACOM''s draft renewal decision of 29.06.2026',
    licences.is_deployed AS licences.IS_DEPLOYED COMMENT = 'FALSE for spectrum held but not used (900 MHz)',
    licences.hop_site_code AS licences.SITE_CODE COMMENT = 'Radio site of a microwave hop',
    licences.channel_widened_on AS licences.CHANNEL_WIDENED_ON COMMENT = 'Day a microwave hop''s channel was widened by a backhaul upgrade (its MHz and fee are the new ones)',

    site_priorities.priority_quarter AS site_priorities.QUARTER_LABEL WITH SYNONYMS ('quarter reviewed') COMMENT = 'Quarter reviewed, e.g. 2026Q3',
    site_priorities.is_latest_quarter AS site_priorities.IS_LATEST_QUARTER COMMENT = 'TRUE for the latest complete quarter',
    site_priorities.priority_site_code AS site_priorities.SITE_CODE COMMENT = 'Radio site',
    site_priorities.priority_municipality AS site_priorities.MUNICIPALITY COMMENT = 'Municipality of the site',
    site_priorities.priority_district AS site_priorities.DISTRICT COMMENT = 'District of the site',
    site_priorities.priority_latitude AS site_priorities.LATITUDE COMMENT = 'Site latitude (WGS84)',
    site_priorities.priority_longitude AS site_priorities.LONGITUDE COMMENT = 'Site longitude (WGS84)',
    site_priorities.priority_h3_r7 AS site_priorities.H3_R7 COMMENT = 'H3 cell of the site at resolution 7 (about 5 km2)',
    site_priorities.site_hot_days AS site_priorities.HOT_DAYS COMMENT = 'Days of the quarter the site''s busiest 800/1800 MHz cell passed 80% busy-hour load',
    site_priorities.is_rule_candidate AS site_priorities.IS_RULE_CANDIDATE COMMENT = 'TRUE when the site met the plan''s rule: 10 or more congested days',
    site_priorities.is_value_candidate AS site_priorities.IS_VALUE_CANDIDATE COMMENT = 'TRUE when congested on 5 or more days, the candidates a value rank chooses from',
    site_priorities.is_in_plan AS site_priorities.IS_IN_PLAN WITH SYNONYMS ('planned upgrade') COMMENT = 'TRUE when the capacity review ordered an upgrade',
    site_priorities.is_value_pick AS site_priorities.IS_VALUE_PICK COMMENT = 'TRUE when a value-based plan of the same size would upgrade it',
    site_priorities.priority_decision AS site_priorities.DECISION WITH SYNONYMS ('decision', 'decisão')
      COMMENT = 'Manter (both plans upgrade it), Adiar (the plan upgrades it, a value rank would not yet), Antecipar (a value rank would, the plan does not) or Sem alteração (neither)',
    site_priorities.value_rank AS site_priorities.VALUE_RANK COMMENT = 'Rank by revenue at risk among the candidates, 1 the highest',
    site_priorities.priority_alert_number AS site_priorities.ALERT_NUMBER COMMENT = 'The capacity alert that ordered the upgrade',
    site_priorities.priority_work_order AS site_priorities.WORK_ORDER_NUMBER COMMENT = 'The upgrade work order; NULL while not yet done',
    hex_anomaly_days.anomaly_h3_r6 AS hex_anomaly_days.H3_R6 WITH SYNONYMS ('hexagon') COMMENT = 'H3 hexagon at resolution 6 (about 36 km2)',
    hex_anomaly_days.anomaly_day AS hex_anomaly_days.DAY COMMENT = 'Day',
    hex_anomaly_days.anomaly_municipality AS hex_anomaly_days.MUNICIPALITY COMMENT = 'Municipality of most of the hexagon''s sites',
    hex_anomaly_days.anomaly_latitude AS hex_anomaly_days.LATITUDE COMMENT = 'The hexagon''s centre (WGS84)',
    hex_anomaly_days.anomaly_longitude AS hex_anomaly_days.LONGITUDE COMMENT = 'The hexagon''s centre (WGS84)',
    hex_anomaly_days.anomaly_day_kind AS hex_anomaly_days.DAY_KIND COMMENT = 'Dia útil, Sábado, Domingo or Feriado',
    hex_anomaly_days.anomaly_model AS hex_anomaly_days.MODEL COMMENT = 'The model that checked the day: A (April to September 2025) or B (October 2025 on); NULL on the days only learned from',
    hex_anomaly_days.is_anomaly_checked AS hex_anomaly_days.IS_CHECKED COMMENT = 'TRUE on the days a model checked',
    hex_anomaly_days.is_anomaly_flagged AS hex_anomaly_days.IS_FLAGGED WITH SYNONYMS ('anomaly', 'flagged') COMMENT = 'TRUE when the anomaly model flagged the day',
    hex_anomaly_days.is_rule_flagged AS hex_anomaly_days.IS_RULE_FLAGGED COMMENT = 'TRUE when the benchmark rule flagged the day',
    hex_anomaly_days.anomaly_direction AS hex_anomaly_days.DIRECTION COMMENT = 'Acima do habitual (traffic above its usual level) or Abaixo do habitual (below it)',
    hex_anomaly_days.anomaly_deviation_pct AS hex_anomaly_days.DEVIATION_PCT COMMENT = 'How far traffic was from its usual level, %',
    hex_anomaly_days.anomaly_key_cause AS hex_anomaly_days.KEY_CAUSE WITH SYNONYMS ('cause') COMMENT = 'In the answer key: Multidão, Apagão, Tempestade, Incêndio or Avaria; NULL outside it',
    hex_anomaly_days.anomaly_key_event AS hex_anomaly_days.KEY_EVENT_KEY COMMENT = 'In the answer key: the public event behind it (anomaly_events.event_key)',
    hex_anomaly_days.anomaly_key_size AS hex_anomaly_days.KEY_SIZE COMMENT = 'In the answer key: how much of its usual traffic the event moved: 10 a 20%, 20 a 50% or 50% ou mais',
    hex_anomaly_days.is_in_answer_key AS hex_anomaly_days.IS_IN_KEY COMMENT = 'TRUE when a crowd or an outage moved at least a tenth of the day''s usual traffic',
    hex_anomaly_days.anomaly_near_event AS hex_anomaly_days.NEAR_EVENT_KEY COMMENT = 'A public event in the hexagon''s district from the day before to two days after',
    hex_anomaly_days.anomaly_model_result AS hex_anomaly_days.MODEL_RESULT COMMENT = 'A model flag: Acerto (in the answer key, the right way), Evento público (explained by a public event in the district), Indisponibilidade recente (after an outage its cells recorded in the 14 days before) or Sem explicação',
    hex_anomaly_days.anomaly_rule_result AS hex_anomaly_days.RULE_RESULT COMMENT = 'The same for the rule''s flags',
    anomaly_events.event_key AS anomaly_events.EVENT_KEY COMMENT = 'Event key, e.g. CROWD_FATIMA_MAY_2025',
    anomaly_events.event_name AS anomaly_events.NAME WITH SYNONYMS ('event') COMMENT = 'Name of the event, e.g. Tempestade Kristin, Web Summit 2025',
    anomaly_events.event_category AS anomaly_events.CATEGORY COMMENT = 'Multidão, Tempestade, Incêndio, Apagão, Ciberataque or Migração de verão',
    anomaly_events.event_start_date AS anomaly_events.START_DATE COMMENT = 'First day',
    anomaly_events.event_end_date AS anomaly_events.END_DATE COMMENT = 'Last day',
    anomaly_events.event_districts AS anomaly_events.DISTRICTS COMMENT = 'The districts it touched, separated by |',
    anomaly_events.event_attendance AS anomaly_events.ATTENDANCE COMMENT = 'Crowds: the published attendance',
    anomaly_events.event_model AS anomaly_events.MODEL COMMENT = 'The model that checked it (A or B); NULL in the days only learned from',
    anomaly_events.is_event_checked AS anomaly_events.IS_CHECKED COMMENT = 'TRUE when a model checked its days',
    anomaly_events.is_event_found AS anomaly_events.IS_FOUND COMMENT = 'TRUE when the model flagged at least one of its answer-key days; NULL when it put none in the key',
    anomaly_events.is_event_found_by_rule AS anomaly_events.IS_FOUND_BY_RULE COMMENT = 'The same for the rule',
    anomaly_events.event_peak_day AS anomaly_events.PEAK_DAY COMMENT = 'Day of its largest deviation',
    anomaly_events.event_peak_deviation_pct AS anomaly_events.PEAK_DEVIATION_PCT COMMENT = 'Its largest deviation from the usual level, %',

    resilience_assets.asset_kind AS resilience_assets.ASSET_KIND COMMENT = 'Cabo de distribuição, Cabo de alimentação or Site rádio',
    resilience_assets.asset_code AS resilience_assets.ASSET_CODE COMMENT = 'Cable or site code',
    resilience_assets.asset_municipality AS resilience_assets.MUNICIPALITY,
    resilience_assets.asset_medium AS resilience_assets.MEDIUM COMMENT = 'A cable''s medium: Aéreo, Subterrâneo or Fachada',
    resilience_assets.hardening AS resilience_assets.HARDENING WITH SYNONYMS ('hardening', 'reforço')
      COMMENT = 'Enterrar (bury an aerial cable), Reforçar baterias (four more hours of battery at a site) or Nenhuma',
    resilience_assets.value_rank AS resilience_assets.VALUE_RANK COMMENT = 'Rank by euros per customer-hour kept a year, 1 the best value',
    resilience_assets.asset_latitude AS resilience_assets.LATITUDE COMMENT = 'Latitude of the site, or of the street cabinet a cable runs from',
    resilience_assets.asset_longitude AS resilience_assets.LONGITUDE COMMENT = 'Longitude, as above',
    resilience_backtest.backtest_ranking AS resilience_backtest.RANKING COMMENT = 'Exposição (expected cuts times customers behind), Histórico (customer-hours lost before) or Ao acaso',
    resilience_backtest.backtest_pct_km AS resilience_backtest.PCT_KM COMMENT = 'Share of the aerial cables'' kilometres hardened first, in per cent',
    resilience_budget.hardening_budget AS resilience_budget.BUDGET_EUR COMMENT = 'Budget, EUR, in steps of 250,000',
    battery_scenarios.extra_battery_hours AS battery_scenarios.EXTRA_HOURS COMMENT = '1, 2, 4 or 8 more hours of battery',
    battery_scenarios.battery_event AS battery_scenarios.EVENT COMMENT = 'The blackout, storm or fire, e.g. Apagão ibérico de 28/04/2025 or Tempestade Kristin'
  )
  METRICS (
    site_months.sites_on_air NON ADDITIVE BY (months.month) AS COUNT_IF(site_months.IS_ON_AIR)
      WITH SYNONYMS ('radio sites', 'number of sites', 'sites em serviço')
      COMMENT = 'Radio sites in service at the end of the period (last month-end snapshot in it)',
    site_months.sites_with_5g NON ADDITIVE BY (months.month) AS COUNT_IF(site_months.IS_ON_AIR AND site_months.HAS_5G)
      WITH SYNONYMS ('5G sites', 'sites 5G') COMMENT = 'Sites with 5G NR (700 MHz or 3.6 GHz) on air at the end of the period',
    site_months.sites_with_n78 NON ADDITIVE BY (months.month) AS COUNT_IF(site_months.IS_ON_AIR AND site_months.HAS_N78)
      WITH SYNONYMS ('3.6 GHz sites', 'sites 3,6 GHz') COMMENT = 'Sites with 3.6 GHz NR on air at the end of the period',
    site_months.sites_with_n28 NON ADDITIVE BY (months.month) AS COUNT_IF(site_months.IS_ON_AIR AND site_months.HAS_N28)
      WITH SYNONYMS ('700 MHz sites') COMMENT = 'Sites with 700 MHz NR on air at the end of the period',
    site_months.sites_with_2100 NON ADDITIVE BY (months.month) AS COUNT_IF(site_months.IS_ON_AIR AND site_months.HAS_B1)
      COMMENT = 'Sites with a 2100 MHz LTE carrier (a capacity upgrade) at the end of the period',
    site_months.sites_with_2600 NON ADDITIVE BY (months.month) AS COUNT_IF(site_months.IS_ON_AIR AND site_months.HAS_B7)
      COMMENT = 'Sites with a 2600 MHz LTE carrier (a capacity upgrade) at the end of the period',
    site_months.cells_on_air_count NON ADDITIVE BY (months.month) AS SUM(site_months.CELLS_ON_AIR)
      WITH SYNONYMS ('number of cells') COMMENT = 'Cells on air at the end of the period',

    cell_days.cell_day_count AS COUNT(cell_days.CELL_ID) COMMENT = 'Cell-days measured',
    cell_days.congested_cell_days AS COUNT_IF(cell_days.IS_CONGESTED) WITH SYNONYMS ('congestion days', 'dias congestionados')
      COMMENT = 'Cell-days with the busy-hour PRB over 80%',
    cell_days.congested_cell_day_share AS COUNT_IF(cell_days.IS_CONGESTED) / NULLIF(COUNT(cell_days.CELL_ID), 0)
      COMMENT = 'Congested cell-days over cell-days measured, as a decimal',
    cell_days.congested_cells AS COUNT(DISTINCT IFF(cell_days.IS_CONGESTED, cell_days.CELL_ID, NULL))
      COMMENT = 'Cells congested on at least one day of the period',
    cell_days.avg_availability AS AVG(cell_days.AVAILABILITY_PCT) WITH SYNONYMS ('availability', 'disponibilidade')
      COMMENT = 'Average daily cell availability (%), unplanned downtime only',
    cell_days.avg_busy_hour_prb AS AVG(cell_days.PRB_PCT) WITH SYNONYMS ('PRB utilisation', 'radio load', 'ocupação de PRB')
      COMMENT = 'Average busy-hour downlink PRB occupation (%)',
    cell_days.avg_dl_throughput AS AVG(cell_days.DL_THROUGHPUT_MBPS) WITH SYNONYMS ('user throughput', 'débito')
      COMMENT = 'Average downlink throughput per active user (Mbit/s)',
    cell_days.avg_drop_rate AS AVG(cell_days.DROP_RATE_PCT) WITH SYNONYMS ('drop rate', 'taxa de quedas')
      COMMENT = 'Average VoLTE call drop (LTE) or session drop (NR) rate (%)',
    cell_days.data_traffic_tb AS SUM(cell_days.TRAFFIC_GB) / 1024 WITH SYNONYMS ('traffic', 'tráfego')
      COMMENT = 'Data the cells carried (TB): subscribers, roamers and crowds',

    cell_hours.cell_hour_count AS COUNT(cell_hours.CELL_ID) COMMENT = 'Cell-hours measured (28-29 April 2025)',
    cell_hours.cells_down AS COUNT(DISTINCT IFF(cell_hours.IS_DOWN, cell_hours.CELL_ID, NULL)) WITH SYNONYMS ('cells off air', 'células em baixo')
      COMMENT = 'Cells down for a whole hour (per hour: the cells off air in that hour)',
    cell_hours.avg_hourly_availability AS AVG(cell_hours.AVAILABILITY_PCT) COMMENT = 'Average hourly cell availability (%)',
    cell_hours.hourly_traffic_gb AS SUM(cell_hours.TRAFFIC_GB) COMMENT = 'Data the cells carried in the hours (GB)',

    backhaul_days.backhaul_link_days AS COUNT(backhaul_days.SITE_ID) COMMENT = 'Backhaul link-days measured',
    backhaul_days.backhaul_days_over_threshold AS COUNT_IF(backhaul_days.IS_OVER_THRESHOLD) WITH SYNONYMS ('hot backhaul days', 'dias acima do limiar')
      COMMENT = 'Link-days with the busy-hour utilisation over 70%',
    backhaul_days.saturated_backhaul_days AS COUNT_IF(backhaul_days.IS_SATURATED) COMMENT = 'Link-days with the link full (100%) in the busy hour',
    backhaul_days.links_over_threshold AS COUNT(DISTINCT IFF(backhaul_days.IS_OVER_THRESHOLD, backhaul_days.SITE_ID, NULL))
      COMMENT = 'Backhaul links over 70% on at least one day of the period',
    backhaul_days.avg_backhaul_utilisation AS AVG(backhaul_days.UTILISATION_PCT) WITH SYNONYMS ('backhaul load', 'ocupação do backhaul')
      COMMENT = 'Average busy-hour backhaul utilisation (%)',
    backhaul_days.avg_backhaul_throughput AS AVG(backhaul_days.THROUGHPUT_MBPS) COMMENT = 'Average busy-hour backhaul throughput (Mbit/s)',

    olt_days.olt_day_count AS COUNT(olt_days.OLT_ID) COMMENT = 'OLT-days measured',
    olt_days.avg_olt_availability AS AVG(olt_days.AVAILABILITY_PCT) WITH SYNONYMS ('OLT availability', 'disponibilidade das OLT')
      COMMENT = 'Average daily OLT availability (%), unplanned downtime only',
    olt_days.avg_pon_peak AS AVG(olt_days.PON_PEAK_PCT) WITH SYNONYMS ('PON load', 'ocupação PON') COMMENT = 'Average busy-hour load of the most loaded PON tree (%)',
    olt_days.avg_olt_latency AS AVG(olt_days.LATENCY_MS) COMMENT = 'Average OLT-to-gateway round trip (ms)',
    olt_days.degraded_olt_days AS COUNT_IF(olt_days.IS_DEGRADED) COMMENT = 'OLT-days with availability under 99.9%',
    olt_days.olt_software_nights AS COUNT_IF(olt_days.HAD_SOFTWARE_NIGHT) COMMENT = 'OLT-days with a software upgrade that night',

    alarms.alarm_count AS COUNT(alarms.ALARM_ID) WITH SYNONYMS ('number of alarms', 'número de alarmes') COMMENT = 'Alarms raised in the period',
    alarms.planned_alarms AS COUNT_IF(alarms.IS_PLANNED) COMMENT = 'Alarms of planned works',
    alarms.unplanned_alarms AS COUNT_IF(NOT alarms.IS_PLANNED) COMMENT = 'Alarms of faults and events (not planned works)',
    alarms.service_affecting_alarms AS COUNT_IF(alarms.IS_SERVICE_AFFECTING) COMMENT = 'Alarms that affected service',
    alarms.power_failure_alarms AS COUNT_IF(alarms.IS_POWER_FAILURE) COMMENT = 'Mains power failure alarms',
    alarms.avg_alarm_minutes AS AVG(alarms.DURATION_MINUTES) COMMENT = 'Average minutes from raised to cleared',

    work_orders.work_order_count AS COUNT(work_orders.WORK_ORDER_ID) WITH SYNONYMS ('number of works') COMMENT = 'Network work orders started in the period',
    work_orders.planned_work_orders AS COUNT_IF(work_orders.IS_PLANNED) COMMENT = 'Planned works (night window)',
    work_orders.capacity_upgrades AS COUNT_IF(work_orders.WORK_KIND = 'Ativação de capacidade') WITH SYNONYMS ('capacity upgrades', 'ampliações de capacidade')
      COMMENT = 'Capacity upgrades that went live (a 2100 or 2600 MHz carrier or 3.6 GHz NR added to a site)',
    work_orders.cable_repairs AS COUNT_IF(work_orders.WORK_KIND = 'Reparação de cabo') COMMENT = 'Cable repairs after storms and fires',
    work_orders.backhaul_upgrades AS COUNT_IF(work_orders.WORK_KIND = 'Ampliação do backhaul') WITH SYNONYMS ('backhaul upgrades', 'ampliações do backhaul')
      COMMENT = 'Backhaul upgrades that went live (a wider microwave channel or a faster fibre port)',
    work_orders.olt_software_works AS COUNT_IF(work_orders.WORK_KIND = 'Atualização de software do OLT') WITH SYNONYMS ('OLT firmware upgrades')
      COMMENT = 'OLT software upgrade nights (one per OLT and vendor release)',
    work_orders.cable_diversions AS COUNT_IF(work_orders.WORK_KIND = 'Desvio de cabo por obras de terceiros') WITH SYNONYMS ('cable diversions', 'desvios de cabo')
      COMMENT = 'Underground cables moved for third-party road and utility works',
    work_orders.upgrades_with_alert AS COUNT(work_orders.ALERT_NUMBER) COMMENT = 'Upgrades with the capacity alert behind them',
    work_orders.avg_days_alert_to_work AS AVG(work_orders.DAYS_ALERT_TO_WORK) COMMENT = 'Average days from the capacity alert to the upgrade night',
    work_orders.avg_alert_hot_days AS AVG(work_orders.ALERT_HOT_DAYS) COMMENT = 'Average days over the threshold in the quarter reviewed, as the alerts state',
    work_orders.avg_backhaul_util_before_upgrade AS AVG(work_orders.BH_UTIL_BEFORE_30D)
      COMMENT = 'Backhaul upgrades: average busy-hour utilisation of the link in the 30 days before (%)',
    work_orders.avg_backhaul_util_after_upgrade AS AVG(work_orders.BH_UTIL_AFTER_30D)
      COMMENT = 'Backhaul upgrades: the same in the 30 days from the go-live night (%)',
    work_orders.notices_sent AS SUM(work_orders.CUSTOMERS_NOTIFIED) WITH SYNONYMS ('customers notified', 'avisos enviados', 'clientes avisados')
      COMMENT = 'Notices of planned plant works sent to the customers affected (one per customer and work)',
    work_orders.sms_notices AS SUM(work_orders.NOTICES_BY_SMS) COMMENT = 'Notices sent by SMS (persons)',
    work_orders.email_notices AS SUM(work_orders.NOTICES_BY_EMAIL) COMMENT = 'Notices sent by e-mail (organisations)',
    work_orders.avg_days_of_notice AS SUM(work_orders.NOTICE_DAYS_TOTAL) / NULLIF(SUM(work_orders.CUSTOMERS_NOTIFIED), 0)
      COMMENT = 'Average days between a notice and the work',
    work_orders.avg_prb_before_upgrade AS AVG(work_orders.PRB_BEFORE_30D)
      COMMENT = 'Capacity upgrades: average busy-hour PRB of the site''s 800/1800 MHz cells in the 30 days before (%)',
    work_orders.avg_prb_after_upgrade AS AVG(work_orders.PRB_AFTER_30D)
      COMMENT = 'Capacity upgrades: the same in the 30 days from the go-live night (%)',
    work_orders.avg_work_minutes AS AVG(work_orders.DURATION_MINUTES) COMMENT = 'Average minutes from start to end of the work',

    problems.problem_count AS COUNT(problems.PROBLEM_ID) COMMENT = 'Service problems raised in the period',
    problems.site_outages AS COUNT_IF(problems.PROBLEM_KIND = 'Indisponibilidade de site') WITH SYNONYMS ('sites down', 'sites sem serviço')
      COMMENT = 'Radio sites out of service',
    problems.fixed_network_cuts AS COUNT_IF(problems.PROBLEM_KIND = 'Corte de rede fixa') COMMENT = 'Cuts of the fixed network (per OLT area for fibre, per municipality for copper)',
    problems.accesses_cut AS SUM(IFF(problems.PROBLEM_KIND = 'Corte de rede fixa', problems.ACCESSES_AFFECTED, 0))
      WITH SYNONYMS ('homes cut', 'acessos cortados') COMMENT = 'Fixed accesses cut',
    problems.avg_problem_hours AS AVG(problems.DURATION_HOURS) COMMENT = 'Average hours from raised to cleared',
    problems.tickets_on_problems AS SUM(problems.TICKETS_LINKED) COMMENT = 'Customer trouble tickets linked to the problems',

    cable_cuts.cut_cable_count AS COUNT(cable_cuts.CABLE_ID) WITH SYNONYMS ('cables cut', 'cabos cortados') COMMENT = 'Cables cut',
    cable_cuts.cut_feeder_count AS COUNT_IF(cable_cuts.CABLE_KIND = 'Alimentação') COMMENT = 'Feeder cables cut (each takes a whole street cabinet down)',
    cable_cuts.cut_cable_km AS SUM(cable_cuts.LENGTH_M) / 1000 COMMENT = 'Km of the cables cut',
    cable_cuts.median_repair_hours AS MEDIAN(cable_cuts.REPAIR_HOURS) COMMENT = 'Median hours from the cut to the repair',
    cable_cuts.avg_repair_hours AS AVG(cable_cuts.REPAIR_HOURS) COMMENT = 'Average hours from the cut to the repair',
    cable_cuts.rebuilt_cable_count AS COUNT_IF(cable_cuts.IS_REBUILD) COMMENT = 'Cables whose route had to be rebuilt',

    cables.cable_count AS COUNT(cables.CABLE_ID) COMMENT = 'Fibre cables',
    cables.cable_km AS SUM(cables.LENGTH_M) / 1000 WITH SYNONYMS ('km of fibre', 'km de cabo') COMMENT = 'Km of fibre cable',
    cables.street_cabinets AS COUNT_IF(cables.CABLE_KIND = 'Alimentação') WITH SYNONYMS ('armários de rua') COMMENT = 'Street cabinets (one feeder cable each)',
    cables.termination_boxes AS COUNT_IF(cables.CABLE_KIND = 'Distribuição') WITH SYNONYMS ('CTO', 'caixas de terminação') COMMENT = 'Optical termination boxes (one distribution cable each)',
    cables.aerial_km AS SUM(IFF(cables.MEDIUM = 'Aéreo', cables.LENGTH_M, 0)) / 1000 COMMENT = 'Km of cable on poles',
    cables.aerial_share AS SUM(IFF(cables.MEDIUM = 'Aéreo', cables.LENGTH_M, 0)) / NULLIF(SUM(cables.LENGTH_M), 0) COMMENT = 'Share of the km on poles, as a decimal',

    ip_months.fixed_lines_with_ipv4 NON ADDITIVE BY (months.month) AS SUM(ip_months.LINES_WITH_IPV4)
      WITH SYNONYMS ('fixed broadband lines', 'linhas com IPv4') COMMENT = 'Fixed broadband lines with an IPv4 address in use at the end of the period',
    ip_months.fixed_lines_with_ipv6 NON ADDITIVE BY (months.month) AS SUM(ip_months.LINES_WITH_IPV6)
      WITH SYNONYMS ('dual-stack lines', 'linhas com IPv6') COMMENT = 'Of them, lines with an IPv6 prefix too at the end of the period',

    mobile_ip_months.mobile_lines_with_profile NON ADDITIVE BY (months.month) AS SUM(mobile_ip_months.MOBILE_LINES)
      WITH SYNONYMS ('active mobile lines', 'linhas móveis ativas') COMMENT = 'Active mobile lines (each with one data profile) at the end of the period',
    mobile_ip_months.mobile_lines_ipv4v6 NON ADDITIVE BY (months.month) AS SUM(IFF(mobile_ip_months.PDN_TYPE = 'IPv4v6', mobile_ip_months.MOBILE_LINES, 0))
      WITH SYNONYMS ('mobile dual-stack lines', 'linhas móveis IPv6') COMMENT = 'Of them, lines on an IPv4v6 data profile at the end of the period',

    mobile_usage_months.mobile_data_tb AS SUM(mobile_usage_months.DATA_GB) / 1024 WITH SYNONYMS ('mobile data', 'mobile traffic', 'dados móveis')
      COMMENT = 'Mobile data the customers used (TB)',
    mobile_usage_months.mobile_5g_data_tb AS SUM(mobile_usage_months.DATA_5G_GB) / 1024 COMMENT = 'Of it, data on 5G (TB)',
    mobile_usage_months.mobile_5g_data_share AS SUM(mobile_usage_months.DATA_5G_GB) / NULLIF(SUM(mobile_usage_months.DATA_GB), 0)
      WITH SYNONYMS ('5G traffic share', 'quota de tráfego 5G') COMMENT = 'Share of the mobile data on 5G, as a decimal',
    mobile_usage_months.mobile_voice_minutes AS SUM(mobile_usage_months.VOICE_MINUTES) COMMENT = 'Mobile voice minutes',
    mobile_usage_months.mobile_sms AS SUM(mobile_usage_months.SMS_COUNT) COMMENT = 'SMS sent',
    mobile_usage_months.mobile_line_months AS SUM(mobile_usage_months.LINES_WITH_USAGE) COMMENT = 'Line-months with mobile usage',
    mobile_usage_months.avg_mobile_gb_per_line AS SUM(mobile_usage_months.DATA_GB) / NULLIF(SUM(mobile_usage_months.LINES_WITH_USAGE), 0)
      WITH SYNONYMS ('data per line', 'consumo médio por linha') COMMENT = 'Average mobile data per line and month (GB)',

    licences.licence_item_count AS COUNT(licences.LICENCE_ITEM_ID) COMMENT = 'Rights of use or microwave hops',
    licences.licensed_mhz AS SUM(licences.MHZ) WITH SYNONYMS ('spectrum held', 'MHz') COMMENT = 'MHz held (rights of use) or consigned (microwave channels)',
    licences.annual_fees_eur AS SUM(licences.ANNUAL_FEE_EUR) WITH SYNONYMS ('spectrum fees', 'taxas anuais') COMMENT = 'Annual fees to ANACOM (EUR)',
    licences.auction_price_total_eur AS SUM(licences.AUCTION_PRICE_EUR) COMMENT = 'Price paid at auction (EUR)',

    share_of_sites_with_5g AS site_months.sites_with_5g / NULLIF(site_months.sites_on_air, 0)
      WITH SYNONYMS ('5G site share', '5G coverage of sites', 'peso dos sites 5G')
      COMMENT = 'Sites with 5G over sites in service at the end of the period, as a decimal',
    n78_share_of_5g_sites AS site_months.sites_with_n78 / NULLIF(site_months.sites_with_5g, 0)
      WITH SYNONYMS ('3.6 GHz share of 5G sites') COMMENT = '5G sites with 3.6 GHz over 5G sites at the end of the period, as a decimal',
    dual_stack_share AS ip_months.fixed_lines_with_ipv6 / NULLIF(ip_months.fixed_lines_with_ipv4, 0)
      WITH SYNONYMS ('IPv6 adoption', 'IPv6 share', 'taxa de IPv6') COMMENT = 'Fixed broadband lines with IPv6 over lines with IPv4 at the end of the period, as a decimal',
    mobile_dual_stack_share AS mobile_ip_months.mobile_lines_ipv4v6 / NULLIF(mobile_ip_months.mobile_lines_with_profile, 0)
      WITH SYNONYMS ('mobile IPv6 share', 'IPv6 adoption on mobile', 'taxa de IPv6 móvel')
      COMMENT = 'Active mobile lines on IPv4v6 over active mobile lines at the end of the period, as a decimal',

    devices.devices_in_service AS COUNT_IF(devices.IS_IN_SERVICE) WITH SYNONYMS ('installed base', 'equipamentos em serviço')
      COMMENT = 'Customer equipment in service at the end of the data',
    devices.handsets_in_service AS COUNT_IF(devices.IS_IN_SERVICE AND devices.DEVICE_TYPE_CODE = 'HANDSET') COMMENT = 'Handsets sold by SnowTelco in service at the end of the data',
    devices.share_5g_handsets AS COUNT_IF(devices.IS_IN_SERVICE AND devices.IS_5G_CAPABLE) / NULLIF(COUNT_IF(devices.IS_IN_SERVICE AND devices.DEVICE_TYPE_CODE = 'HANDSET'), 0)
      WITH SYNONYMS ('5G handset share', 'terminais 5G') COMMENT = '5G-capable handsets over handsets in service at the end of the data, as a decimal',
    devices.avg_device_age_years AS AVG(IFF(devices.IS_IN_SERVICE, devices.AGE_YEARS, NULL)) WITH SYNONYMS ('equipment age', 'idade dos equipamentos')
      COMMENT = 'Mean years since manufacture of the equipment in service at the end of the data',

    device_months.equipment_in_service NON ADDITIVE BY (months.month) AS SUM(device_months.IN_SERVICE_AT_END)
      WITH SYNONYMS ('devices in service', 'equipment base') COMMENT = 'Customer equipment in service at the end of the period',
    device_months.sims_in_service NON ADDITIVE BY (months.month) AS SUM(IFF(device_months.DEVICE_TYPE_CODE = 'SIM', device_months.IN_SERVICE_AT_END, 0))
      COMMENT = 'SIM cards in service at the end of the period, M2M included',
    device_months.home_routers_in_service NON ADDITIVE BY (months.month)
      AS SUM(IFF(device_months.DEVICE_TYPE_CODE IN ('ONT_ROUTER', 'ROUTER_DSL'), device_months.IN_SERVICE_AT_END, 0))
      WITH SYNONYMS ('routers', 'ONTs') COMMENT = 'Fibre and ADSL routers at customers'' homes at the end of the period',
    device_months.tv_boxes_in_service NON ADDITIVE BY (months.month) AS SUM(IFF(device_months.DEVICE_TYPE_CODE = 'TV_BOX', device_months.IN_SERVICE_AT_END, 0))
      COMMENT = 'TV boxes at customers'' homes at the end of the period',
    device_months.handsets_in_use NON ADDITIVE BY (months.month) AS SUM(IFF(device_months.DEVICE_TYPE_CODE = 'HANDSET', device_months.IN_SERVICE_AT_END, 0))
      COMMENT = 'Handsets sold by SnowTelco in use at the end of the period',
    device_months.equipment_installed AS SUM(device_months.INSTALLED) COMMENT = 'Equipment that went into service in the period',
    device_months.equipment_removed AS SUM(device_months.REMOVED) COMMENT = 'Equipment that left service in the period',
    device_months.equipment_replaced AS SUM(device_months.REPLACED) COMMENT = 'Equipment deactivated while its line continued (replacement SIM cards)',

    number_months.numbers_in_use NON ADDITIVE BY (months.month) AS SUM(number_months.IN_USE_AT_END)
      WITH SYNONYMS ('numbers', 'números em uso') COMMENT = 'Phone numbers in use at the end of the period',
    number_months.ported_in_numbers_in_use NON ADDITIVE BY (months.month) AS SUM(IFF(number_months.IS_PORTED_IN, number_months.IN_USE_AT_END, 0))
      COMMENT = 'Numbers in use at the end of the period that were ported in from another operator',
    number_months.numbers_brought_into_use AS SUM(number_months.BROUGHT_INTO_USE) COMMENT = 'Numbers whose first line started in the period',
    number_months.numbers_ported_out AS SUM(number_months.PORTED_OUT) COMMENT = 'Numbers ported to another operator in the period',
    number_months.numbers_released AS SUM(number_months.RELEASED) WITH SYNONYMS ('quarantined numbers') COMMENT = 'Numbers released into quarantine in the period (their last line ended without a port-out)',
    ported_in_share_of_numbers AS number_months.ported_in_numbers_in_use / NULLIF(number_months.numbers_in_use, 0)
      COMMENT = 'Numbers in use that were ported in, over all numbers in use at the end of the period, as a decimal',

    fixed_usage_months.fixed_internet_tb AS SUM(IFF(fixed_usage_months.SERVICE_CODE = 'BROADBAND', fixed_usage_months.DATA_GB, 0)) / 1024
      WITH SYNONYMS ('fixed internet traffic', 'tráfego de internet fixa') COMMENT = 'Fixed internet data (TB)',
    fixed_usage_months.fixed_voice_minutes AS SUM(fixed_usage_months.VOICE_MINUTES) WITH SYNONYMS ('fixed voice traffic', 'minutos de voz fixa') COMMENT = 'Fixed voice minutes',
    fixed_usage_months.fixed_internet_line_months AS SUM(IFF(fixed_usage_months.SERVICE_CODE = 'BROADBAND', fixed_usage_months.LINES_WITH_USAGE, 0))
      COMMENT = 'Fixed internet line-months with usage',
    fixed_usage_months.avg_fixed_gb_per_line AS SUM(fixed_usage_months.FULL_MONTH_DATA_GB) / NULLIF(SUM(IFF(fixed_usage_months.SERVICE_CODE = 'BROADBAND', fixed_usage_months.FULL_MONTH_LINES, 0)), 0)
      WITH SYNONYMS ('GB per fixed access', 'consumo médio por acesso fixo') COMMENT = 'Mean monthly GB per fixed internet line active the whole month',
    fixed_usage_months.avg_fixed_voice_minutes_per_line AS SUM(fixed_usage_months.FULL_MONTH_VOICE_MINUTES) / NULLIF(SUM(IFF(fixed_usage_months.SERVICE_CODE = 'FIXED_VOICE', fixed_usage_months.FULL_MONTH_LINES, 0)), 0)
      COMMENT = 'Mean monthly minutes per fixed voice line active the whole month',

    usage_days.daily_lines_with_usage AS SUM(usage_days.LINES_WITH_USAGE) COMMENT = 'Line-days with usage; per day, the lines that used the service',
    usage_days.daily_data_tb AS SUM(usage_days.DATA_GB) / 1024 WITH SYNONYMS ('daily data', 'dados por dia') COMMENT = 'Data used (TB), mobile and fixed',
    usage_days.daily_mobile_data_tb AS SUM(IFF(usage_days.SERVICE_CODE = 'MOBILE', usage_days.DATA_GB, 0)) / 1024 COMMENT = 'Mobile data used (TB)',
    usage_days.daily_fixed_data_tb AS SUM(IFF(usage_days.SERVICE_CODE = 'BROADBAND', usage_days.DATA_GB, 0)) / 1024 COMMENT = 'Fixed internet data used (TB)',
    usage_days.daily_voice_minutes AS SUM(usage_days.VOICE_MINUTES) COMMENT = 'Voice minutes, mobile and fixed',
    usage_days.daily_sms AS SUM(usage_days.SMS_COUNT) COMMENT = 'SMS sent',
    usage_days.lines_abroad AS SUM(IFF(usage_days.ROAMING_COUNTRY <> 'Portugal', usage_days.LINES_WITH_USAGE, 0))
      WITH SYNONYMS ('customers abroad', 'roamers', 'clientes em roaming') COMMENT = 'Mobile line-days abroad; per day, the lines abroad',
    usage_days.roaming_data_gb AS SUM(IFF(usage_days.ROAMING_COUNTRY <> 'Portugal', usage_days.DATA_GB, 0)) COMMENT = 'Data the mobile lines abroad used (GB)',
    usage_days.lines_with_outage AS SUM(usage_days.LINES_WITH_OUTAGE) COMMENT = 'Line-days without service for part of the day',
    usage_days.outage_hours AS SUM(usage_days.OUTAGE_HOURS) COMMENT = 'Hours without service of those line-days',

    usage_hours.hourly_calls AS SUM(IFF(usage_hours.SERVICE_CODE = 'VOZ', usage_hours.SCALED_EVENTS, 0)) COMMENT = 'Calls made (every line, estimated from the sample)',
    usage_hours.hourly_voice_minutes AS SUM(IFF(usage_hours.SERVICE_CODE = 'VOZ', usage_hours.SCALED_VOLUME, 0)) COMMENT = 'Minutes of the calls made',
    usage_hours.hourly_sms AS SUM(IFF(usage_hours.SERVICE_CODE = 'SMS', usage_hours.SCALED_VOLUME, 0)) COMMENT = 'SMS sent',
    usage_hours.hourly_data_gb AS SUM(IFF(usage_hours.SERVICE_CODE = 'DADOS', usage_hours.SCALED_VOLUME, 0)) / 1024 COMMENT = 'Mobile data (GB)',
    usage_hours.hourly_data_sessions AS SUM(IFF(usage_hours.SERVICE_CODE = 'DADOS', usage_hours.SCALED_EVENTS, 0)) COMMENT = 'Data sessions started',

    visitor_days.visitor_site_days AS SUM(visitor_days.VISITOR_SITE_DAYS) WITH SYNONYMS ('roaming visitors', 'visitantes')
      COMMENT = 'Visitors counted at each site, summed over sites and days (one visitor at three sites counts three)',
    visitor_days.visitor_data_tb AS SUM(visitor_days.DATA_GB) / 1024 COMMENT = 'Data the foreign visitors used on the network (TB)',
    visitor_days.visitor_voice_minutes AS SUM(visitor_days.VOICE_MINUTES) COMMENT = 'Voice minutes the foreign visitors made',
    plan_months.avg_availability_plan AS AVG(plan_months.CELL_AVAILABILITY_TARGET)
      COMMENT = 'The annual plan''s target for the radio cells'' mean availability, per cent: compare with avg_availability',

    site_priorities.priority_site_count AS COUNT(site_priorities.SITE_ID) COMMENT = 'Radio sites reviewed (one per quarter)',
    site_priorities.rule_candidates AS COUNT_IF(site_priorities.IS_RULE_CANDIDATE) COMMENT = 'Sites that met the plan''s rule (10 or more congested days)',
    site_priorities.value_candidates AS COUNT_IF(site_priorities.IS_VALUE_CANDIDATE) COMMENT = 'Sites congested on 5 or more days',
    site_priorities.planned_site_upgrades AS COUNT_IF(site_priorities.IS_IN_PLAN) WITH SYNONYMS ('planned upgrades') COMMENT = 'Upgrades the capacity review ordered',
    site_priorities.value_picks AS COUNT_IF(site_priorities.IS_VALUE_PICK) COMMENT = 'Upgrades a value-based plan of the same size would order',
    site_priorities.upgrades_kept AS COUNT_IF(site_priorities.DECISION = 'Manter') COMMENT = 'Upgrades both plans order',
    site_priorities.upgrades_deferred AS COUNT_IF(site_priorities.DECISION = 'Adiar') COMMENT = 'Upgrades the plan orders that a value rank would defer',
    site_priorities.upgrades_brought_forward AS COUNT_IF(site_priorities.DECISION = 'Antecipar') COMMENT = 'Upgrades a value rank would bring forward that the plan does not order',
    site_priorities.reprioritised_share AS COUNT_IF(site_priorities.DECISION = 'Adiar') / NULLIF(COUNT_IF(site_priorities.IS_IN_PLAN), 0)
      WITH SYNONYMS ('share reprioritised') COMMENT = 'Share of the planned upgrades a value-based plan would swap for others, as a decimal',
    site_priorities.plan_revenue_at_risk_eur AS SUM(IFF(site_priorities.IS_IN_PLAN, site_priorities.REVENUE_AT_RISK_EUR, 0))
      COMMENT = 'Revenue at risk at the sites the plan upgrades, EUR',
    site_priorities.value_revenue_at_risk_eur AS SUM(IFF(site_priorities.IS_VALUE_PICK, site_priorities.REVENUE_AT_RISK_EUR, 0))
      COMMENT = 'Revenue at risk at the sites a value-based plan of the same size would upgrade, EUR',
    site_priorities.value_uplift_share AS (SUM(IFF(site_priorities.IS_VALUE_PICK, site_priorities.REVENUE_AT_RISK_EUR, 0)) - SUM(IFF(site_priorities.IS_IN_PLAN, site_priorities.REVENUE_AT_RISK_EUR, 0)))
      / NULLIF(SUM(IFF(site_priorities.IS_IN_PLAN, site_priorities.REVENUE_AT_RISK_EUR, 0)), 0)
      COMMENT = 'How much more revenue at risk a value-based plan of the same size would cover, as a decimal of the plan''s',
    site_priorities.site_revenue_at_risk AS SUM(site_priorities.REVENUE_AT_RISK_EUR) COMMENT = 'Revenue at risk: the revenue around the sites times the share of days they were congested, EUR',
    site_priorities.site_revenue_nearby AS SUM(site_priorities.REVENUE_NEARBY_EUR) COMMENT = 'Bills and top-ups of the customers around the sites in the quarter, EUR',
    site_priorities.site_customers_nearby AS SUM(site_priorities.CUSTOMERS_NEARBY) COMMENT = 'Active customers around the sites (each hexagon shared between its sites)',
    site_priorities.avg_site_hot_days AS AVG(site_priorities.HOT_DAYS) COMMENT = 'Mean congested days of the sites in the quarter',
    hex_anomaly_days.anomaly_hex_days AS COUNT(hex_anomaly_days.DAY) COMMENT = 'Hexagon-days',
    hex_anomaly_days.anomaly_checked_days AS COUNT_IF(hex_anomaly_days.IS_CHECKED) COMMENT = 'Hexagon-days a model checked',
    hex_anomaly_days.anomaly_flags AS COUNT_IF(hex_anomaly_days.IS_FLAGGED) WITH SYNONYMS ('anomalies') COMMENT = 'Hexagon-days the anomaly model flagged',
    hex_anomaly_days.anomaly_hits AS COUNT_IF(hex_anomaly_days.MODEL_RESULT = 'Acerto') COMMENT = 'Model flags in the answer key, the right way (a crowd above, an outage below)',
    hex_anomaly_days.anomaly_public_event_flags AS COUNT_IF(hex_anomaly_days.MODEL_RESULT = 'Evento público') COMMENT = 'Model flags outside the key, explained by a public event in the district',
    hex_anomaly_days.anomaly_recent_outage_flags AS COUNT_IF(hex_anomaly_days.MODEL_RESULT = 'Indisponibilidade recente')
      COMMENT = 'Model flags outside the key after an outage the hexagon''s cells recorded in the 14 days before (the forecast lags the recovery)',
    hex_anomaly_days.anomaly_unexplained_flags AS COUNT_IF(hex_anomaly_days.MODEL_RESULT = 'Sem explicação') COMMENT = 'Model flags nothing explains',
    hex_anomaly_days.rule_flags AS COUNT_IF(hex_anomaly_days.IS_RULE_FLAGGED) COMMENT = 'Hexagon-days the benchmark rule flagged',
    hex_anomaly_days.rule_hits AS COUNT_IF(hex_anomaly_days.RULE_RESULT = 'Acerto') COMMENT = 'Rule flags in the answer key, the right way',
    hex_anomaly_days.rule_public_event_flags AS COUNT_IF(hex_anomaly_days.RULE_RESULT = 'Evento público') COMMENT = 'Rule flags explained by a public event in the district',
    hex_anomaly_days.rule_unexplained_flags AS COUNT_IF(hex_anomaly_days.RULE_RESULT = 'Sem explicação') COMMENT = 'Rule flags nothing explains',
    hex_anomaly_days.answer_key_days AS COUNT_IF(hex_anomaly_days.IS_IN_KEY AND hex_anomaly_days.IS_CHECKED) COMMENT = 'Checked hexagon-days in the answer key',
    hex_anomaly_days.anomaly_precision AS COUNT_IF(hex_anomaly_days.MODEL_RESULT = 'Acerto') / NULLIF(COUNT_IF(hex_anomaly_days.IS_FLAGGED), 0)
      COMMENT = 'Share of the model''s flags in the answer key',
    hex_anomaly_days.anomaly_recall AS COUNT_IF(hex_anomaly_days.MODEL_RESULT = 'Acerto') / NULLIF(COUNT_IF(hex_anomaly_days.IS_IN_KEY AND hex_anomaly_days.IS_CHECKED), 0)
      COMMENT = 'Share of the checked answer-key days the model found',
    hex_anomaly_days.anomaly_explained_share AS COUNT_IF(hex_anomaly_days.MODEL_RESULT IN ('Acerto', 'Evento público', 'Indisponibilidade recente')) / NULLIF(COUNT_IF(hex_anomaly_days.IS_FLAGGED), 0)
      COMMENT = 'Share of the model''s flags in the key, or explained by a public event or a recent outage on the hexagon''s cells',
    hex_anomaly_days.rule_precision AS COUNT_IF(hex_anomaly_days.RULE_RESULT = 'Acerto') / NULLIF(COUNT_IF(hex_anomaly_days.IS_RULE_FLAGGED), 0)
      COMMENT = 'Share of the rule''s flags in the answer key',
    hex_anomaly_days.rule_recall AS COUNT_IF(hex_anomaly_days.RULE_RESULT = 'Acerto') / NULLIF(COUNT_IF(hex_anomaly_days.IS_IN_KEY AND hex_anomaly_days.IS_CHECKED), 0)
      COMMENT = 'Share of the checked answer-key days the rule found',
    hex_anomaly_days.rule_explained_share AS COUNT_IF(hex_anomaly_days.RULE_RESULT IN ('Acerto', 'Evento público', 'Indisponibilidade recente')) / NULLIF(COUNT_IF(hex_anomaly_days.IS_RULE_FLAGGED), 0)
      COMMENT = 'Share of the rule''s flags in the key, or explained by a public event or a recent outage on the hexagon''s cells',
    hex_anomaly_days.flagged_hexagons AS COUNT(DISTINCT IFF(hex_anomaly_days.IS_FLAGGED, hex_anomaly_days.H3_R6, NULL)) COMMENT = 'Hexagons the model flagged at least once',
    hex_anomaly_days.anomaly_traffic_tb AS SUM(hex_anomaly_days.TRAFFIC_GB) / 1024 COMMENT = 'Mobile data on the hexagons'' cells, TB',
    hex_anomaly_days.anomaly_usual_tb AS SUM(hex_anomaly_days.USUAL_GB) / 1024 COMMENT = 'Their usual level, TB',
    hex_anomaly_days.anomaly_max_deviation_pct AS MAX(ABS(hex_anomaly_days.DEVIATION_PCT)) COMMENT = 'Largest deviation from the usual level, % either way',
    anomaly_events.public_events AS COUNT(anomaly_events.EVENT_KEY) COMMENT = 'Public events',
    anomaly_events.events_checked AS COUNT_IF(anomaly_events.IS_CHECKED) COMMENT = 'Events a model checked',
    anomaly_events.events_with_key_days AS COUNT_IF(anomaly_events.IS_FOUND IS NOT NULL) COMMENT = 'Checked events that put days in the answer key',
    anomaly_events.events_found AS COUNT_IF(anomaly_events.IS_FOUND) COMMENT = 'Of those, the events the model found',
    anomaly_events.events_found_by_rule AS COUNT_IF(anomaly_events.IS_FOUND_BY_RULE) COMMENT = 'Of those, the events the rule found',
    anomaly_events.event_key_days AS SUM(anomaly_events.KEY_HEX_DAYS) COMMENT = 'Hexagon-days the events put in the answer key',
    anomaly_events.event_found_days AS SUM(anomaly_events.FOUND_HEX_DAYS) COMMENT = 'Of those, the ones the model found',
    anomaly_events.event_rule_found_days AS SUM(anomaly_events.RULE_FOUND_HEX_DAYS) COMMENT = 'Of those, the ones the rule found',
    anomaly_events.event_flags_nearby AS SUM(anomaly_events.FLAGS_NEARBY) COMMENT = 'Model flags outside the key the events explain',

    resilience_assets.hardening_assets AS COUNT_IF(resilience_assets.HARDENING <> 'Nenhuma') COMMENT = 'Cables and sites with a hardening proposed',
    resilience_assets.hardening_cost AS SUM(resilience_assets.HARDENING_COST_EUR) COMMENT = 'Its estimated cost, EUR',
    resilience_assets.at_risk_customer_hours_year AS SUM(resilience_assets.AT_RISK_CUSTOMER_HOURS_YEAR) COMMENT = 'Customer-hours without service to expect a year',
    resilience_assets.kept_customer_hours_year AS SUM(resilience_assets.KEPT_CUSTOMER_HOURS_YEAR) COMMENT = 'Customer-hours a year the hardening would keep in service',
    resilience_assets.kept_credits_year AS SUM(resilience_assets.KEPT_CREDITS_EUR_YEAR) COMMENT = 'Outage credits a year it would avoid, EUR',
    resilience_assets.median_eur_per_customer_hour AS MEDIAN(resilience_assets.EUR_PER_CUSTOMER_HOUR) COMMENT = 'Median cost per customer-hour kept a year, EUR',
    resilience_assets.asset_failures AS SUM(resilience_assets.FAILURES) COMMENT = 'Cuts (cables) or times dark (sites) in the data',
    resilience_backtest.backtest_pct_lost AS AVG(resilience_backtest.PCT_LOST) COMMENT = 'Share of the latest year''s customer-hours lost on aerial cables that the kilometres held, in per cent: query it for one backtest_pct_km',
    resilience_budget.budget_assets AS MAX(resilience_budget.ASSETS) COMMENT = 'Cables and sites the budget hardens',
    resilience_budget.budget_sites AS MAX(resilience_budget.SITES) COMMENT = 'Of them, sites',
    resilience_budget.budget_kept_customer_hours AS MAX(resilience_budget.KEPT_CUSTOMER_HOURS_YEAR) COMMENT = 'Customer-hours a year they keep',
    battery_scenarios.sites_dark AS SUM(battery_scenarios.SITES_DARK) COMMENT = 'Sites that went dark as it happened',
    battery_scenarios.sites_still_dark AS SUM(battery_scenarios.SITES_STILL_DARK) COMMENT = 'Sites that would still have gone dark with the extra hours',
    battery_scenarios.kept_site_hours AS SUM(battery_scenarios.KEPT_SITE_HOURS) COMMENT = 'Site-hours on air the extra battery would have kept'
  )
  COMMENT = 'SnowTelco''s network on a SID-compliant model: radio sites and cells by band, the 5G footprint, daily cell KPIs and congestion, the hourly KPIs of the blackout, daily OLT and backhaul KPIs, alarms, network work orders, capacity and backhaul upgrades with their alerts, OLT software nights, cable diversions and planned-work notices, outages and the cables storms cut, the passive fibre plant, fixed IP addressing and IPv6, the mobile lines'' data profiles and monthly usage, and the spectrum and microwave licences.'
  AI_SQL_GENERATION 'Resilience by value (resilience_assets, resilience_backtest, resilience_budget, battery_scenarios): resilience_assets ranks every fibre cable and radio site by euros per customer-hour kept in service a year. A cable''s risk is its exposure (its length times the plant''s cut rate for its kind and medium, times the customers behind it), not its past cuts: storms do not fall where they fell before, and resilience_backtest shows it (rank by Exposição against Histórico). A site''s battery autonomy is measured from its alarms; its customers are those around it, as site_priorities counts them, a proxy: say so. Costs and customer-hours are estimates and scenarios, not savings. resilience_budget is cumulative: read one hardening_budget at a time. backtest_pct_lost is in per cent. hex_anomaly_days is the network anomaly radar, one row per H3 hexagon (resolution 6) and day: traffic against its usual level (the month''s other days of the same kind on which its cells were up), whether SNOWFLAKE.ML.ANOMALY_DETECTION flagged it (is_anomaly_flagged) and whether a benchmark rule did (is_rule_flagged), graded against an answer key of the crowds and outages the data was built with (is_in_answer_key, anomaly_key_cause). Only checked days count for grading: filter is_anomaly_checked = TRUE (April 2025 to the end of the data; the months before are only learned from). Precision is anomaly_precision (or rule_precision), recall anomaly_recall (or rule_recall); a flag outside the key is ''Evento público'' when a public event was in the district, ''Indisponibilidade recente'' when the hexagon''s cells recorded an outage that day or in the 14 days before (a recovery the model''s lagging forecast reads as a surge), else ''Sem explicação''. The model forecasts each day from the days before, so an outage that lasts weeks (Kristin''s, February 2026) becomes its new normal after about two weeks while the rule keeps flagging it: say so when asked about long outages, and compare with rule_recall. anomaly_events lists the public events with how the radar did on each; it relates only to months. site_priorities ranks each complete quarter''s capacity plan by value, one row per quarter and radio site, related to the first month of its quarter: filter on site_priorities.priority_quarter (or is_latest_quarter), not on a month. The plan''s rule upgrades a site whose busiest 800/1800 MHz cell passed 80% load on 10 or more days; the value rank orders the sites congested on 5 or more days by revenue at risk (the revenue of the customers whose address is in the site''s H3 hexagon, shared between its sites, times the share of days congested) and picks as many as the plan ordered. The hexagon is a proxy for the customers a site serves (SID records the mobile lines a site''s outages took down, not every line it serves): say so, and present revenue at risk as a ranking weight, not revenue lost. The metrics of site_months and ip_months are month-end snapshots: they take the last month of each period, so never sum them over months; the shares share_of_sites_with_5g, n78_share_of_5g_sites and dual_stack_share are their ratios. Cell KPIs are daily: average them over cell-days (avg_availability, avg_busy_hour_prb) and count congestion with congested_cell_days (a cell-day with busy-hour PRB over 80%); for cells congested on many days, group by cells.cell_name and count their congested_cell_days. LTE and NR are cells.technology ''4G'' and ''5G''; bands are cells.band (B20, B3, B1, B7, n28, n78). Availability counts unplanned downtime only: planned works (alarms.is_planned_alarm, at night between 00:00 and 06:00, announced, excluded from SLAs) do not lower it. A capacity upgrade is a work order with work_kind ''Ativação de capacidade''; compare avg_prb_before_upgrade with avg_prb_after_upgrade to see the relief. Notices go to customers before plant works only (work_domain ''Rede de fibra''); radio works have none. Real events are named alarm_event, problem_event, cut_event and repair_event, e.g. ''Tempestade Kristin'' or ''Apagão ibérico de 28/04/2025'', with kinds ''Apagão'', ''Tempestade'' or ''Incêndio''. Backhaul: backhaul_days has one row per site''s link and day; a link-day is over the upgrade threshold when is_backhaul_over_threshold (busy-hour utilisation over 70%); a backhaul upgrade is a work order with work_kind ''Ampliação do backhaul'', compare avg_backhaul_util_before_upgrade with avg_backhaul_util_after_upgrade; the backhaul a site has today is sites.backhaul, backhaul_band and backhaul_capacity_mbps. Capacity and backhaul upgrades carry the capacity alert of the quarterly review behind them (alert_number, alert_date, avg_days_alert_to_work). OLT KPIs are in olt_days (OLTs have their own district); OLT software nights are work_kind ''Atualização de software do OLT'' and cable diversions for third-party road works ''Desvio de cabo por obras de terceiros'', both planned and announced to the customers behind them. cell_hours has only 28 and 29 April 2025, the Iberian blackout and the day after. mobile_ip_months is a month-end snapshot like ip_months: mobile_dual_stack_share is the share of active mobile lines on an IPv4v6 data profile. mobile_usage_months is the customers'' own mobile usage by their district (use it for mobile traffic growth); traffic in cell_days includes roamers and crowds, so it is not the subscribers'' usage. Radio tables reach districts through sites, OLT days through olts; work orders, problems, cable cuts, cables, IP addressing and mobile usage have their own district. Licences stand alone: query them on their own. Customer equipment: devices is one row per device with its state at the end of the data (devices_in_service, share_5g_handsets); device_months and number_months are month-end positions (equipment_in_service, numbers_in_use and the other in-service counts take the last month of each period, never sum them over months) with what was added and removed in the month. device_type ''Cartão SIM'', ''Telemóvel'', ''Router de fibra (ONT)'', ''Router ADSL'' or ''Box de televisão''; number_type ''Número móvel'', ''Número fixo geográfico'' or ''Número M2M''; number_origin ''Numeração SnowTelco'' or ''Portado de MEO'' (also NOS, Vodafone, DIGI, NOWO). Fixed usage by month is fixed_usage_months (avg_fixed_gb_per_line and avg_fixed_voice_minutes_per_line are over lines active the whole month). usage_days holds only the last 90 days (26 August to 23 November 2026) and the storyline weeks, with roaming_country ''Portugal'' for line-days at home; the synthetic data draws each trip abroad within one calendar month, so lines_abroad dips at every month end: compare whole months of it, not single days; usage_hours only 17 to 23 November 2026, scaled from a tenth of the lines to every line; visitor_days only the storyline weeks and 10 to 23 November 2026, in visitor-site-days (not people). Text values are in Portuguese. The latest month is partial when months.is_complete_month is FALSE. Return shares and rates as decimals. avg_availability_plan is the annual plan''s target for avg_availability, in per cent (from January 2025; earlier months have no plan).'
  AI_QUESTION_CATEGORIZATION 'This view also covers resilience by value: which cables to bury and which sites to give more battery, what each budget buys, and how the exposure ranking did on the latest year. This view covers the network anomaly radar (where and when mobile traffic broke from its usual level, by H3 hexagon and day, found by Snowflake''s anomaly detection and graded against the crowds and outages behind the data, with the public events it found), value-based capex (the quarterly capacity plan ranked by the revenue at risk around each site, what a value-based plan would keep, defer or bring forward), and the radio network (sites, cells by band and technology, the 5G footprint, daily availability, congestion, throughput, drops and traffic, and the hourly cell KPIs of the blackout), the backhaul (link capacity, busy-hour utilisation, upgrades), the fibre OLTs'' daily KPIs, network alarms, capacity and backhaul upgrades with the capacity alerts behind them, planned works (OLT software nights, cable diversions for road works and the other plant works) with the notices sent before them, site outages and fixed-network cuts with the cables storms and fires cut and their repairs, the passive fibre plant (km of cable by medium and owner, street cabinets, termination boxes), fixed IP addressing and IPv6 adoption, the mobile lines'' data profiles (APN, IPv4v6, packet gateway) and the customers'' monthly mobile usage (data, 5G data, voice, SMS), and the spectrum and microwave licences with their fees. It has no revenue or bills (use SV_REVENUE), no subscriptions, SIM or access counts (use SV_CUSTOMER_BASE), no digital channels (use SV_DIGITAL) and no sales (use SV_SALES); it also has the customer equipment in service (SIM cards, handsets, routers, TV boxes) and phone numbers, the customers'' fixed internet and fixed voice usage by month, their daily usage of every service with the countries visited, the hour-of-day profile of calls, SMS and data, and the foreign visitors on the network by home country. Customer contacts and complaints, including the calls about outages, are in SV_CARE, and so are the trouble tickets with their restore times and the storm or fire behind them. KPI threshold rules and crossings, NOC alerts, business SLAs and the intents of intent-based assurance (with the capacity remediations they track) are in SV_ASSURANCE. Installation and repair work orders at customers'' addresses, with the technician visits and first-time fix, are in SV_DELIVERY. Visitors'' roaming traffic on the network, SnowTelco customers'' traffic on partner networks and national interconnection, as settled with the partners, are in SV_PARTNERS.'
  AI_VERIFIED_QUERIES (
    vq_resilience_value AS (
      QUESTION 'Where does hardening the network keep the most customers in service per euro?'
      VERIFIED_AT 1797724800
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS resilience_assets.hardening_assets, resilience_assets.hardening_cost, resilience_assets.kept_customer_hours_year, resilience_assets.median_eur_per_customer_hour DIMENSIONS resilience_assets.asset_kind, resilience_assets.hardening WHERE resilience_assets.hardening <> ''Nenhuma'') ORDER BY median_eur_per_customer_hour'
    ),
    vq_resilience_backtest AS (
      QUESTION 'Would ranking cables by exposure have found the latest year''s outages better than ranking them by past cuts?'
      VERIFIED_AT 1797724800
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS resilience_backtest.backtest_pct_lost DIMENSIONS resilience_backtest.backtest_ranking WHERE resilience_backtest.backtest_pct_km = 10) ORDER BY backtest_pct_lost DESC'
    ),
    vq_anomaly_radar_grading AS (
      QUESTION 'How well did the anomaly radar find the crowds and outages, against the simple rule?'
      VERIFIED_AT 1796688000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS hex_anomaly_days.anomaly_flags, hex_anomaly_days.anomaly_hits, hex_anomaly_days.anomaly_precision, hex_anomaly_days.anomaly_recall, hex_anomaly_days.rule_flags, hex_anomaly_days.rule_hits, hex_anomaly_days.rule_precision, hex_anomaly_days.rule_recall, hex_anomaly_days.answer_key_days DIMENSIONS hex_anomaly_days.anomaly_model WHERE hex_anomaly_days.is_anomaly_checked = TRUE) ORDER BY anomaly_model'
    ),
    vq_anomaly_events_found AS (
      QUESTION 'Which crowds and storms did the anomaly radar find, and on how many of their hexagon-days?'
      VERIFIED_AT 1796688000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS anomaly_events.event_key_days, anomaly_events.event_found_days, anomaly_events.event_rule_found_days DIMENSIONS anomaly_events.event_name, anomaly_events.event_category, anomaly_events.event_start_date, anomaly_events.is_event_found WHERE anomaly_events.is_event_checked = TRUE AND anomaly_events.event_category IN (''Multidão'', ''Tempestade'')) ORDER BY event_start_date'
    ),
    vq_capex_by_value AS (
      QUESTION 'How would ranking the capacity upgrades by value have changed each quarter''s plan?'
      VERIFIED_AT 1796601600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS site_priorities.planned_site_upgrades, site_priorities.upgrades_kept, site_priorities.upgrades_deferred, site_priorities.upgrades_brought_forward, site_priorities.reprioritised_share, site_priorities.plan_revenue_at_risk_eur, site_priorities.value_revenue_at_risk_eur DIMENSIONS site_priorities.priority_quarter) ORDER BY priority_quarter'
    ),
    vq_capex_top_sites AS (
      QUESTION 'Which radio sites should we upgrade first next, by revenue at risk, and does the plan already include them?'
      VERIFIED_AT 1796601600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS site_priorities.site_revenue_at_risk, site_priorities.avg_site_hot_days DIMENSIONS site_priorities.priority_site_code, site_priorities.priority_municipality, site_priorities.priority_decision, site_priorities.value_rank WHERE site_priorities.is_latest_quarter = TRUE AND site_priorities.is_value_candidate = TRUE) ORDER BY value_rank LIMIT 20'
    ),
    vq_5g_sites_by_quarter AS (
      QUESTION 'What share of our radio sites had 5G at the end of each quarter, and how many of those had 3.6 GHz?'
      VERIFIED_AT 1795824000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS sites_on_air, sites_with_5g, share_of_sites_with_5g, sites_with_n78, n78_share_of_5g_sites DIMENSIONS months.quarter) ORDER BY quarter'
    ),
    vq_congested_lte_cells AS (
      QUESTION 'How many LTE cells were congested on 10 or more days in each quarter of 2026?'
      VERIFIED_AT 1795824000
      SQL 'SELECT quarter, COUNT_IF(congested_cell_days >= 10) AS congested_cells, COUNT(*) AS lte_cells, COUNT_IF(congested_cell_days >= 10) / COUNT(*) AS congested_share FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS congested_cell_days DIMENSIONS months.quarter, cells.cell_name WHERE cells.technology = ''4G'' AND months.year = 2026) GROUP BY quarter ORDER BY quarter'
    ),
    vq_upgrade_relief AS (
      QUESTION 'Did the capacity upgrades relieve congestion? Show the busy-hour PRB before and after, by band added.'
      VERIFIED_AT 1795824000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS capacity_upgrades, avg_prb_before_upgrade, avg_prb_after_upgrade DIMENSIONS work_orders.capacity_band WHERE work_orders.work_kind = ''Ativação de capacidade'') ORDER BY capacity_band'
    ),
    vq_alarms_planned_vs_unplanned AS (
      QUESTION 'How many planned and unplanned alarms were there each month in 2026?'
      VERIFIED_AT 1795824000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS alarm_count, planned_alarms, unplanned_alarms DIMENSIONS months.month_label WHERE months.year = 2026) ORDER BY month_label'
    ),
    vq_blackout_power AS (
      QUESTION 'How quickly did our sites get mains power back after the blackout of 28 April 2025?'
      VERIFIED_AT 1795824000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS power_failure_alarms DIMENSIONS alarms.alarm_cleared_hour WHERE alarms.alarm_event_kind = ''Apagão'' AND alarms.is_power_failure) ORDER BY alarm_cleared_hour'
    ),
    vq_kristin_cuts AS (
      QUESTION 'Which cables did storm Kristin cut, by medium and infrastructure owner, and how long did the repairs take?'
      VERIFIED_AT 1795824000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS cut_cable_count, cut_cable_km, median_repair_hours, rebuilt_cable_count DIMENSIONS cable_cuts.cut_medium, cable_cuts.cut_infrastructure_owner WHERE cable_cuts.cut_event = ''Tempestade Kristin'') ORDER BY cut_cable_count DESC'
    ),
    vq_notices_by_month AS (
      QUESTION 'How many customers were notified of planned works on the fibre network each month in 2026, and how far ahead?'
      VERIFIED_AT 1795824000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS planned_work_orders, notices_sent, sms_notices, email_notices, avg_days_of_notice DIMENSIONS months.month_label WHERE work_orders.work_domain = ''Rede de fibra'' AND work_orders.is_planned_work AND months.year = 2026) ORDER BY month_label'
    ),
    vq_ipv6_by_quarter AS (
      QUESTION 'What share of our fixed broadband lines had IPv6 at the end of each quarter?'
      VERIFIED_AT 1795824000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS fixed_lines_with_ipv4, fixed_lines_with_ipv6, dual_stack_share DIMENSIONS months.quarter) ORDER BY quarter'
    ),
    vq_plant_by_owner AS (
      QUESTION 'How many km of fibre cable do we have, by medium and infrastructure owner?'
      VERIFIED_AT 1795824000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS cable_count, cable_km DIMENSIONS cables.cable_kind, cables.cable_medium, cables.infrastructure_owner) ORDER BY cable_kind, cable_km DESC'
    ),
    vq_spectrum_fees AS (
      QUESTION 'What spectrum does SnowTelco hold, until when, and what does it pay ANACOM a year?'
      VERIFIED_AT 1795824000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS licensed_mhz, annual_fees_eur DIMENSIONS licences.licence_band, licences.band_code, licences.award, licences.licence_valid_to, licences.is_deployed WHERE licences.licence_kind = ''Direitos de utilização de frequências'') ORDER BY licence_band'
    ),
    vq_availability_by_district AS (
      QUESTION 'Which districts had the lowest cell availability in January 2026?'
      VERIFIED_AT 1795824000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS avg_availability, cell_day_count DIMENSIONS districts.district WHERE months.month_label = ''2026-01'') ORDER BY avg_availability LIMIT 5'
    ),
    vq_backhaul_hot_links AS (
      QUESTION 'Which sites'' backhaul links ran over 70% busy-hour utilisation on the most days in 2026, and what backhaul do they have now?'
      VERIFIED_AT 1795824000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS backhaul_days_over_threshold, avg_backhaul_utilisation DIMENSIONS sites.site_code, sites.backhaul, sites.backhaul_band, sites.backhaul_capacity_mbps WHERE months.year = 2026) ORDER BY backhaul_days_over_threshold DESC LIMIT 10'
    ),
    vq_backhaul_upgrades AS (
      QUESTION 'Did the backhaul upgrades relieve the links, and how long after the capacity alert did they go live?'
      VERIFIED_AT 1795824000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS backhaul_upgrades, avg_backhaul_util_before_upgrade, avg_backhaul_util_after_upgrade, avg_days_alert_to_work DIMENSIONS months.quarter WHERE work_orders.work_kind = ''Ampliação do backhaul'') ORDER BY quarter'
    ),
    vq_mobile_ipv6_by_quarter AS (
      QUESTION 'What share of our active mobile lines had an IPv4v6 data profile at the end of each quarter?'
      VERIFIED_AT 1795824000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS mobile_lines_with_profile, mobile_lines_ipv4v6, mobile_dual_stack_share DIMENSIONS months.quarter) ORDER BY quarter'
    ),
    vq_mobile_data_by_quarter AS (
      QUESTION 'How much mobile data did our customers use each quarter, and what share of it was on 5G?'
      VERIFIED_AT 1795824000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS mobile_data_tb, mobile_5g_data_share, avg_mobile_gb_per_line DIMENSIONS months.quarter) ORDER BY quarter'
    ),
    vq_plant_works_2026 AS (
      QUESTION 'How many OLT software nights and cable diversions were there each month of 2026, and how many customers were notified of plant works?'
      VERIFIED_AT 1795824000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS olt_software_works, cable_diversions, notices_sent DIMENSIONS months.month_label WHERE months.year = 2026) ORDER BY month_label'
    ),
    vq_equipment_in_service AS (
      QUESTION 'How much customer equipment of each type was in service at the end of each quarter of 2026?'
      VERIFIED_AT 1796256000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS device_months.equipment_in_service DIMENSIONS months.quarter, device_months.equipment_type WHERE months.year = 2026) ORDER BY quarter, equipment_in_service DESC'
    ),
    vq_handsets_by_maker AS (
      QUESTION 'Which handset makers lead among the handsets in service, and how many of them support 5G?'
      VERIFIED_AT 1796256000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS devices.handsets_in_service, devices.share_5g_handsets DIMENSIONS devices.device_maker WHERE devices.device_type = ''Telemóvel'') ORDER BY handsets_in_service DESC'
    ),
    vq_numbers_by_origin AS (
      QUESTION 'How many phone numbers were in use at the end of October 2026, by type and origin?'
      VERIFIED_AT 1796256000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS number_months.numbers_in_use DIMENSIONS number_months.number_type, number_months.number_origin WHERE months.month = ''2026-10-01'') ORDER BY numbers_in_use DESC'
    ),
    vq_fixed_usage_per_line AS (
      QUESTION 'How much did a fixed internet line use per month in 2025, by technology?'
      VERIFIED_AT 1796256000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS fixed_usage_months.avg_fixed_gb_per_line, fixed_usage_months.fixed_internet_tb DIMENSIONS fixed_usage_months.fixed_access_technology WHERE months.year = 2025 AND fixed_usage_months.fixed_service = ''Internet fixa'') ORDER BY fixed_internet_tb DESC'
    ),
    vq_daily_traffic AS (
      QUESTION 'How much mobile and fixed data did our customers use each day of November 2026?'
      VERIFIED_AT 1796256000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS usage_days.daily_mobile_data_tb, usage_days.daily_fixed_data_tb DIMENSIONS usage_days.usage_date WHERE months.month = ''2026-11-01'') ORDER BY usage_date'
    ),
    vq_hourly_profile AS (
      QUESTION 'At what time of day do our customers make the most calls and use the most data?'
      VERIFIED_AT 1796256000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS usage_hours.hourly_calls, usage_hours.hourly_voice_minutes, usage_hours.hourly_data_gb DIMENSIONS usage_hours.hour_of_day, usage_hours.hour_label) ORDER BY hour_of_day'
    ),
    vq_visitors_by_country AS (
      QUESTION 'Where did the foreign visitors on our network come from between 10 and 23 November 2026?'
      VERIFIED_AT 1796256000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS visitor_days.visitor_site_days, visitor_days.visitor_data_tb DIMENSIONS visitor_days.visitor_home_country WHERE visitor_days.visit_date BETWEEN ''2026-11-10'' AND ''2026-11-23'') ORDER BY visitor_site_days DESC LIMIT 10'
    ),
    vq_blackout_cells_down AS (
      QUESTION 'How many cells were down in each hour of the blackout on 28 April 2025?'
      VERIFIED_AT 1795824000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS cells_down, avg_hourly_availability DIMENSIONS cell_hours.kpi_hour WHERE cell_hours.cell_hour_date = ''2025-04-28'') ORDER BY kpi_hour'
    )
  )
  WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE')
  COPY GRANTS;
