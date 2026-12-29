-- =============================================================================
-- SV_NETWORK_PLAN: the network's plans, for Cortex Analyst and BI: the spectrum renewal (what each right
-- of use of frequencies costs and carries, and what renewing half of 2600 MHz or handing it back would do
-- to the cells, with the model tested on the days before the band went live), the backhaul capacity
-- plan (which links the quarter's review will widen, what that adds to the fees, and how well the nowcast
-- has done), the copper exit (which homes still on copper could move to 5G fixed wireless on the 3.6 GHz
-- sites, and the repairs and credits that would save), each radio site's energy against its peers, the
-- launch stock (the units each shop and warehouse should hold for the next iPhone or Galaxy S launch, and
-- what past launches left), and one capex plan (with one network budget, what comes first across the
-- spectrum renewal, resilience, the radio capacity plan, the backhaul widenings and the sites' energy,
-- over the value of a customer-hour kept in service). Built by 2ua_spectrum.sql, 2ub_backhaul.sql,
-- 2uc_copper_exit.sql, 2ud_launch_stock.sql, 2ue_energy.sql and 2ye_capex_plan.sql. The cells, sites,
-- traffic and alarms themselves are in SV_NETWORK; the capacity plan and resilience themselves in
-- SV_NETWORK too.
-- CREATE OR REPLACE ... COPY GRANTS keeps the grants across runs.
-- =============================================================================
CREATE OR REPLACE SEMANTIC VIEW SID_ANALYTICS.SEMANTIC.SV_NETWORK_PLAN
  TABLES (
    months AS SID_ANALYTICS.SEMANTIC.DIM_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('calendar', 'meses')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Calendar months of the data.',
    spectrum_bands AS SID_ANALYTICS.SEMANTIC.FCT_SPECTRUM_BAND PRIMARY KEY (LICENCE_ITEM_ID)
      WITH SYNONYMS ('spectrum', 'frequency rights', 'espectro')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'ResourceSpecification')
      COMMENT = 'Each right of use of frequencies: its fee, end and draft renewal, the cells on it, what it carried in the last 12 complete months, and what to do at renewal.',
    spectrum_handback AS SID_ANALYTICS.SEMANTIC.FCT_SPECTRUM_HANDBACK PRIMARY KEY (SITE_ID, SECTOR)
      WITH SYNONYMS ('2600 MHz sectors', 'hand-back')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'LogicalResource')
      COMMENT = 'Each sector with 2600 MHz since it went live: its 4G load as it is, with half of the band, with none, and with none but 3.6 GHz where it can go.',
    spectrum_scenarios AS SID_ANALYTICS.SEMANTIC.FCT_SPECTRUM_SCENARIO PRIMARY KEY (SCENARIO_CODE)
      WITH SYNONYMS ('2600 MHz renewal scenarios')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'ResourceSpecification')
      COMMENT = 'The 2600 MHz renewal''s four scenarios: the fee, the saving and the congestion each brings.',
    spectrum_backtest AS SID_ANALYTICS.SEMANTIC.FCT_SPECTRUM_BACKTEST PRIMARY KEY (SITE_ID, SECTOR)
      WITH SYNONYMS ('hand-back model test')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'LogicalResource')
      COMMENT = 'The hand-back model tested on the 28 days before 2600 MHz went live on each sector.',
    backhaul_quarters AS SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_QUARTER PRIMARY KEY (LINK_ID, QUARTER_START)
      WITH SYNONYMS ('backhaul reviews', 'backhaul by quarter')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'PhysicalResource')
      COMMENT = 'Each backhaul link and complete quarter: the days over 70% at its step, whether the review widened it, and the nowcast on day 54.',
    backhaul_nowcast AS SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_NOWCAST PRIMARY KEY (LINK_ID)
      WITH SYNONYMS ('backhaul to widen', 'backhaul capacity plan', 'feixes hertzianos')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'PhysicalResource')
      COMMENT = 'Each backhaul link in the quarter the data ends in: its hot days so far, what to do, and what widening it adds to the fee.',
    backhaul_backtest AS SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_BACKTEST PRIMARY KEY (QUARTER_START)
      WITH SYNONYMS ('backhaul nowcast test')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'PhysicalResource')
      COMMENT = 'By complete quarter, the nowcast on day 54 against the links the review widened.',

    copper_exit_info AS SID_ANALYTICS.SEMANTIC.COPPER_EXIT_INFO PRIMARY KEY (ASSUMPTION_CODE)
      WITH SYNONYMS ('copper exit assumptions')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE', SID_CORE.GOVERNANCE.SID_ABE = 'BusinessPlan')
      COMMENT = 'The copper exit''s assumptions, one a row, with their values, units and sources; the copper rent and the router price have none.',
    copper_sites AS SID_ANALYTICS.SEMANTIC.FCT_COPPER_SITE PRIMARY KEY (SITE_ID)
      WITH SYNONYMS ('3.6 GHz sites', 'n78 headroom')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'PhysicalResource')
      COMMENT = 'Each site with 3.6 GHz NR: the load of its n78 sectors on their busiest day, and the traffic it could take today and in a year.',
    copper_homes AS SID_ANALYTICS.SEMANTIC.FCT_COPPER_HOME PRIMARY KEY (ACCESS_ID)
      WITH SYNONYMS ('copper homes', 'ADSL homes', 'casas em cobre')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'ProductAndOfferingInstance')
      COMMENT = 'Each home on copper (ADSL) at the end of the data: its use, the 3.6 GHz site that would serve it, whether it fits, and its copper repairs and credits.',
    copper_scenarios AS SID_ANALYTICS.SEMANTIC.FCT_COPPER_SCENARIO PRIMARY KEY (SCENARIO_ORDER)
      WITH SYNONYMS ('copper exit', 'copper switch-off', '5G fixed wireless', 'FWA')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE', SID_CORE.GOVERNANCE.SID_ABE = 'BusinessPlan')
      COMMENT = 'The copper exit''s four scenarios, two reaches by two loads: the homes that could move to 5G fixed wireless, the load it leaves, the repairs and credits avoided, and the router break-even.',

    site_energy AS SID_ANALYTICS.SEMANTIC.FCT_SITE_ENERGY PRIMARY KEY (SITE_ID)
      WITH SYNONYMS ('site energy', 'energy efficiency', 'energia dos sites')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'PhysicalResource')
      COMMENT = 'Each radio site over the last 12 complete months: its energy, cost and kWh per GB against its peers'', the excess and what it costs a year, the hours on a generator and dark, and what to do.',
    site_energy_months AS SID_ANALYTICS.SEMANTIC.FCT_SITE_ENERGY_MONTH PRIMARY KEY (SITE_ID, MONTH_START)
      WITH SYNONYMS ('site energy by month', 'energy cost by month')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'Performance')
      COMMENT = 'Each radio site and month: energy drawn, grid and generator kWh, diesel, the grid and diesel cost, mains failures, and the hours on a generator and dark.',

    launch_stock_info AS SID_ANALYTICS.SEMANTIC.LAUNCH_STOCK_INFO PRIMARY KEY (ASSUMPTION_CODE)
      WITH SYNONYMS ('launch stock assumptions')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE', SID_CORE.GOVERNANCE.SID_ABE = 'BusinessPlan')
      COMMENT = 'The launch stock plan''s assumptions, one a row, with their values, units and sources; the service level is a policy choice.',
    launches AS SID_ANALYTICS.SEMANTIC.FCT_LAUNCH PRIMARY KEY (STOCK_ITEM_ID)
      WITH SYNONYMS ('phone launches', 'iPhone launches', 'Galaxy launches', 'lançamentos')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'StockItem')
      COMMENT = 'Each iPhone and Galaxy S launch: its first 60 days of sales, the shops out of stock at the month-end count nearest day 30, and the units left in shops.',
    launch_months AS SID_ANALYTICS.SEMANTIC.FCT_LAUNCH_MONTH PRIMARY KEY (STOCK_ITEM_ID, MONTH_START)
      WITH SYNONYMS ('launch stock by month')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'StockItemStockLevel')
      COMMENT = 'Each launch model and month from its launch: sales, the shops out at the month end, the stock in shops and warehouses, and the shops'' restocks.',
    launch_plan AS SID_ANALYTICS.SEMANTIC.FCT_LAUNCH_PLAN PRIMARY KEY (LOCATION_ID, TIER)
      WITH SYNONYMS ('launch stock plan', 'units to hold', 'stock de lançamento')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'StockLocation')
      COMMENT = 'For each shop and warehouse and each tier, the units the next launch should sell there in its first 30 days and the units to hold on launch day.',

    capex_plan_info AS SID_ANALYTICS.SEMANTIC.CAPEX_PLAN_INFO PRIMARY KEY (ASSUMPTION_CODE)
      WITH SYNONYMS ('capex plan assumptions')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE', SID_CORE.GOVERNANCE.SID_ABE = 'BusinessPlan')
      COMMENT = 'The capex plan''s assumptions, one a row, with their values, units and sources; a customer-hour kept, a capacity upgrade, the hardware to widen a link and an energy fix have no value in SID.',
    capex_plan_items AS SID_ANALYTICS.SEMANTIC.FCT_CAPEX_PLAN_ITEM PRIMARY KEY (ITEM_ID)
      WITH SYNONYMS ('capex plan items', 'network plan items', 'what comes first in each plan')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE', SID_CORE.GOVERNANCE.SID_ABE = 'BusinessPlan')
      COMMENT = 'Every item of five network plans (the spectrum decisions that change a fee, the hardenings, the latest review''s capacity upgrades still to do, the links to widen and the sites above their energy peers): what each costs once and a year, keeps in service and avoids in credits, its rank within its plan by the plan''s own measure, its break-even and what it needs from another plan.',
    capex_plan_curve AS SID_ANALYTICS.SEMANTIC.FCT_CAPEX_PLAN_CURVE PRIMARY KEY (BUDGET_EUR, VALUE_CASE)
      WITH SYNONYMS ('capex plan', 'one network budget', 'capex budget curve')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE', SID_CORE.GOVERNANCE.SID_ABE = 'BusinessPlan')
      COMMENT = 'For each budget and value of a customer-hour kept: the hardenings that pay back within the payback term (the value times the term decides what is funded), what they keep in service, and the most a capacity upgrade still to do, or a link''s widening hardware, could cost to fit in what is left, each as if it alone took it.'
  )
  RELATIONSHIPS (
    backhaul_quarters_to_months AS backhaul_quarters (QUARTER_START) REFERENCES months,
    backhaul_backtest_to_months AS backhaul_backtest (QUARTER_START) REFERENCES months,

    copper_homes_to_copper_sites AS copper_homes (SITE_ID) REFERENCES copper_sites,

    site_energy_months_to_months AS site_energy_months (MONTH_START) REFERENCES months,
    site_energy_months_to_site_energy AS site_energy_months (SITE_ID) REFERENCES site_energy,

    launch_months_to_launches AS launch_months (STOCK_ITEM_ID) REFERENCES launches,
    launch_months_to_months AS launch_months (MONTH_START) REFERENCES months
  )
  DIMENSIONS (
    months.month AS months.MONTH_START WITH SYNONYMS ('month start', 'mês') COMMENT = 'First day of the month (of the quarter, for the backhaul reviews)',
    months.month_label AS months.MONTH_LABEL COMMENT = 'Month as YYYY-MM',
    months.year AS months.YEAR WITH SYNONYMS ('ano'),
    months.is_complete_month AS months.IS_COMPLETE COMMENT = 'FALSE for the current, partial month',

    spectrum_bands.spectrum_band AS spectrum_bands.BAND WITH SYNONYMS ('band', 'faixa') COMMENT = 'The band, e.g. 2600 MHz, 3600 MHz',
    spectrum_bands.spectrum_band_code AS spectrum_bands.BAND_CODE COMMENT = '3GPP band, e.g. B7, n78',
    spectrum_bands.spectrum_item AS spectrum_bands.ITEM_CODE COMMENT = 'SPEC-700, SPEC-800, SPEC-900, SPEC-1800, SPEC-2100, SPEC-2600 or SPEC-3600',
    spectrum_bands.spectrum_layer AS spectrum_bands.LAYER COMMENT = 'The layer: Camada base 4G (800 + 1800 MHz), which needs both rights, or the band',
    spectrum_bands.spectrum_award AS spectrum_bands.AWARD COMMENT = 'How it was awarded',
    spectrum_bands.spectrum_valid_to AS spectrum_bands.VALID_TO COMMENT = 'When the right ends',
    spectrum_bands.spectrum_renewal_to AS spectrum_bands.RENEWAL_PROPOSED_TO COMMENT = 'Until when ANACOM''s draft would renew it',
    spectrum_bands.spectrum_ends_in_2027 AS spectrum_bands.ENDS_IN_2027 COMMENT = 'Ends on 9 March 2027, in this renewal',
    spectrum_bands.spectrum_is_deployed AS spectrum_bands.IS_DEPLOYED COMMENT = 'Any cell uses it',
    spectrum_bands.spectrum_decision AS spectrum_bands.DECISION COMMENT = 'Renovar, Devolver, Ver os cenários or Fora desta renovação',
    spectrum_bands.spectrum_decision_reason AS spectrum_bands.DECISION_REASON COMMENT = 'Why',

    spectrum_handback.handback_site AS spectrum_handback.SITE_CODE COMMENT = 'Site code',
    spectrum_handback.handback_district AS spectrum_handback.DISTRICT COMMENT = 'District',
    spectrum_handback.handback_municipality AS spectrum_handback.MUNICIPALITY COMMENT = 'Municipality',
    spectrum_handback.handback_sector AS spectrum_handback.SECTOR COMMENT = 'Sector of the site',
    spectrum_handback.handback_live_on AS spectrum_handback.LIVE_ON COMMENT = 'Day 2600 MHz went live on the sector',
    spectrum_handback.handback_can_take_3600 AS spectrum_handback.CAN_TAKE_3600 COMMENT = 'The site has 700 MHz NR and not 3.6 GHz yet, so 3.6 GHz could go there',

    spectrum_scenarios.scenario AS spectrum_scenarios.SCENARIO WITH SYNONYMS ('renewal scenario') COMMENT = 'Renovar os 40 MHz, Renovar 20 MHz, Devolver, or Devolver e ligar 3,6 GHz onde há 700 MHz NR',
    spectrum_scenarios.scenario_code AS spectrum_scenarios.SCENARIO_CODE COMMENT = 'RENOVAR_40, RENOVAR_20, DEVOLVER or DEVOLVER_N78',
    spectrum_scenarios.scenario_order AS spectrum_scenarios.SCENARIO_ORDER COMMENT = '1 to 4, from keeping everything to handing it all back',

    spectrum_backtest.backtest_live_on AS spectrum_backtest.LIVE_ON COMMENT = 'Day 2600 MHz went live on the sector tested',

    backhaul_quarters.bh_medium AS backhaul_quarters.MEDIUM COMMENT = 'Fibra or Feixe hertziano',
    backhaul_quarters.bh_district AS backhaul_quarters.DISTRICT COMMENT = 'District',
    backhaul_quarters.bh_site AS backhaul_quarters.SITE_CODE COMMENT = 'Site code',
    backhaul_quarters.bh_is_widened AS backhaul_quarters.IS_WIDENED COMMENT = 'The review after the quarter widened it',
    backhaul_quarters.bh_is_flagged AS backhaul_quarters.IS_FLAGGED COMMENT = 'The nowcast on day 54 expected 10 hot days or more',

    backhaul_nowcast.nowcast_status AS backhaul_nowcast.STATUS WITH SYNONYMS ('what to do') COMMENT = 'Já encomendado, Ampliar, Provável, Vigiar or Sem necessidade',
    backhaul_nowcast.nowcast_site AS backhaul_nowcast.SITE_CODE COMMENT = 'Site code',
    backhaul_nowcast.nowcast_district AS backhaul_nowcast.DISTRICT COMMENT = 'District',
    backhaul_nowcast.nowcast_municipality AS backhaul_nowcast.MUNICIPALITY COMMENT = 'Municipality',
    backhaul_nowcast.nowcast_medium AS backhaul_nowcast.MEDIUM COMMENT = 'Fibra or Feixe hertziano',
    backhaul_nowcast.nowcast_band AS backhaul_nowcast.MW_BAND COMMENT = 'Microwave band, e.g. 23 GHz, 80 GHz (banda E)',
    backhaul_nowcast.nowcast_channel_mhz AS backhaul_nowcast.CHANNEL_MHZ COMMENT = 'Channel the hop has now, MHz',
    backhaul_nowcast.nowcast_hot_days_so_far AS backhaul_nowcast.HOT_DAYS_SO_FAR COMMENT = 'Days over 70% so far this quarter',

    backhaul_backtest.bt_quarter AS backhaul_backtest.QUARTER_START COMMENT = 'The quarter reviewed',

    copper_exit_info.copper_assumption_order AS copper_exit_info.ASSUMPTION_ORDER COMMENT = 'Order to show the assumptions in',
    copper_exit_info.copper_assumption_code AS copper_exit_info.ASSUMPTION_CODE COMMENT = 'COPPER_RENT, ROUTER_PRICE, PAYBACK_MONTHS, PRB_LIMIT, HOME_GB_MONTH, N78_GROWTH, REACH, TRAFFIC_PROFILE or SECTOR_SPLIT',
    copper_exit_info.copper_assumption AS copper_exit_info.ASSUMPTION COMMENT = 'What is assumed, in Portuguese',
    copper_exit_info.copper_assumption_unit AS copper_exit_info.UNIT COMMENT = 'Unit of the value',
    copper_exit_info.copper_assumption_source AS copper_exit_info.SOURCE COMMENT = 'Where the value comes from, or why there is none',
    copper_exit_info.copper_assumption_is_estimate AS copper_exit_info.IS_ESTIMATE COMMENT = 'TRUE for a scenario or an assumption SID cannot confirm; NULL with no value',

    copper_sites.copper_site AS copper_sites.SITE_CODE COMMENT = 'Site code',
    copper_sites.copper_site_district AS copper_sites.DISTRICT COMMENT = 'District',
    copper_sites.copper_site_municipality AS copper_sites.MUNICIPALITY COMMENT = 'Municipality',

    copper_homes.copper_home_district AS copper_homes.DISTRICT COMMENT = 'District of the home',
    copper_homes.copper_home_locality AS copper_homes.LOCALITY COMMENT = 'Locality of the home',
    copper_homes.copper_home_offering AS copper_homes.OFFERING COMMENT = 'Its offer, e.g. Snow Casa Satélite',
    copper_homes.copper_home_reach AS copper_homes.REACH COMMENT = 'Mesma célula H3, Célula vizinha or Fora do alcance',
    copper_homes.copper_home_site AS copper_homes.SITE_CODE COMMENT = 'The 3.6 GHz site that would serve it',
    copper_homes.copper_home_fits_today AS copper_homes.FITS_TODAY COMMENT = 'It fits within its site''s headroom on today''s traffic',
    copper_homes.copper_home_fits_next_year AS copper_homes.FITS_NEXT_YEAR COMMENT = 'It still fits after a year''s growth',

    copper_scenarios.copper_scenario_order AS copper_scenarios.SCENARIO_ORDER COMMENT = '1 to 4: the narrower reach first, today''s load before next year''s',
    copper_scenarios.copper_scenario AS copper_scenarios.SCENARIO WITH SYNONYMS ('copper exit scenario') COMMENT = 'E.g. Mesma célula H3, tráfego de hoje',
    copper_scenarios.copper_reach AS copper_scenarios.REACH COMMENT = 'Mesma célula H3 or Até à célula vizinha',
    copper_scenarios.copper_load_case AS copper_scenarios.LOAD_CASE COMMENT = 'Tráfego de hoje or Daqui a um ano',

    site_energy.energy_site AS site_energy.SITE_CODE WITH SYNONYMS ('radio site', 'site code') COMMENT = 'Site code, e.g. LIS091',
    site_energy.energy_district AS site_energy.DISTRICT COMMENT = 'District',
    site_energy.energy_municipality AS site_energy.MUNICIPALITY COMMENT = 'Municipality',
    site_energy.energy_site_kind AS site_energy.SITE_KIND COMMENT = 'Torre or Rooftop',
    site_energy.energy_peer_group AS site_energy.PEER_GROUP WITH SYNONYMS ('peers', 'site configuration')
      COMMENT = 'Kind and bands on air in the latest complete month, e.g. Torre: 4G + n78 (n28 700 MHz NR, n78 3.6 GHz NR, B1/B7 2100/2600 MHz LTE); <kind>: outras combinações when under 30 sites',
    site_energy.energy_peer_sites AS site_energy.PEER_SITES COMMENT = 'Sites in its peer group',
    site_energy.energy_rank AS site_energy.ENERGY_RANK COMMENT = 'Rank by excess euros, 1 = the largest',
    site_energy.energy_action AS site_energy.ACTION WITH SYNONYMS ('energy action') COMMENT = 'Rever consumo (the largest excesses, the top 10% of sites), Vigiar (another excess) or Sem ação',
    site_energy.energy_grid_operator AS site_energy.GRID_OPERATOR COMMENT = 'E-REDES, or EDA in the Azores and EEM in Madeira',
    site_energy.energy_has_generator AS site_energy.HAS_GENERATOR COMMENT = 'The site has its own diesel generator',
    site_energy.energy_battery_hours AS site_energy.BATTERY_HOURS COMMENT = 'Battery autonomy at its average draw, hours',

    site_energy_months.energy_month_site AS site_energy_months.SITE_CODE COMMENT = 'Site code',
    site_energy_months.energy_month_district AS site_energy_months.DISTRICT COMMENT = 'District',
    site_energy_months.energy_month_site_kind AS site_energy_months.SITE_KIND COMMENT = 'Torre or Rooftop',
    site_energy_months.energy_month_bands AS site_energy_months.BANDS COMMENT = 'Bands on air at the month''s snapshot, e.g. 4G + n28 + n78',
    site_energy_months.energy_month_peer_group AS site_energy_months.PEER_GROUP COMMENT = 'Peer group that month',

    launch_stock_info.launch_assumption_order AS launch_stock_info.ASSUMPTION_ORDER COMMENT = 'Order to show the assumptions in',
    launch_stock_info.launch_assumption_code AS launch_stock_info.ASSUMPTION_CODE COMMENT = 'SHOP_SHARE, SERVICE_LEVEL, RESTOCK_DAYS, NEXT_IPHONE, NEXT_SPRING, TIER_BASIS, SHOP_SPLIT, WAREHOUSE_SPLIT or POISSON',
    launch_stock_info.launch_assumption AS launch_stock_info.ASSUMPTION COMMENT = 'What is assumed, in Portuguese',
    launch_stock_info.launch_assumption_unit AS launch_stock_info.UNIT COMMENT = 'Unit of the value',
    launch_stock_info.launch_assumption_source AS launch_stock_info.SOURCE COMMENT = 'Where the value comes from, or why it is a choice',
    launch_stock_info.launch_assumption_is_estimate AS launch_stock_info.IS_ESTIMATE COMMENT = 'TRUE for a policy choice or an assumption SID cannot confirm',

    launches.launch_model AS launches.MODEL WITH SYNONYMS ('phone model', 'modelo') COMMENT = 'Model, e.g. Apple iPhone 17 Pro',
    launches.launch_maker AS launches.MAKER COMMENT = 'Apple or Samsung',
    launches.launch_tier AS launches.TIER WITH SYNONYMS ('range', 'gama') COMMENT = 'iPhone, iPhone Pro, iPhone Pro Max, iPhone Air, iPhone e, iPhone Duo, Galaxy S or Galaxy S Ultra',
    launches.launch_date AS launches.LAUNCH_DATE COMMENT = 'Commercial launch',
    launches.launch_price_eur AS launches.LAUNCH_PRICE_EUR COMMENT = 'Recommended price at launch, VAT included, EUR',
    launches.launch_is_gradeable AS launches.IS_GRADEABLE COMMENT = 'Its first 30 days are all in the data; FALSE for the iPhone 16 range, launched before the data begins',
    launches.launch_first_count_date AS launches.FIRST_COUNT_DATE COMMENT = 'The month-end count nearest its 30th day',

    launch_months.launch_month_model AS launch_months.MODEL COMMENT = 'Model',
    launch_months.launch_month_tier AS launch_months.TIER COMMENT = 'Its tier',
    launch_months.launch_months_since AS launch_months.MONTHS_SINCE_LAUNCH COMMENT = 'Months since the launch month, 0 for the launch month',

    launch_plan.launch_plan_location_code AS launch_plan.LOCATION_CODE COMMENT = 'ARM01 (central warehouse), ARM02 to ARM06 (regional) or LOJ001 onwards (shops)',
    launch_plan.launch_plan_location AS launch_plan.LOCATION_NAME WITH SYNONYMS ('shop', 'warehouse', 'loja', 'armazém') COMMENT = 'e.g. Loja SnowTelco Braga',
    launch_plan.launch_plan_location_type AS launch_plan.LOCATION_TYPE COMMENT = 'Armazém central, Armazém regional or Loja',
    launch_plan.launch_plan_district AS launch_plan.DISTRICT COMMENT = 'District of the location',
    launch_plan.launch_plan_tier AS launch_plan.TIER COMMENT = 'The tier of the next launch, e.g. iPhone Pro, Galaxy S',
    launch_plan.launch_plan_maker AS launch_plan.MAKER COMMENT = 'Apple or Samsung',
    launch_plan.launch_plan_basis_model AS launch_plan.BASIS_MODEL COMMENT = 'The latest launch of the tier, whose first 30 days the plan expects again',

    capex_plan_info.capex_assumption_order AS capex_plan_info.ASSUMPTION_ORDER COMMENT = 'Order to show the assumptions in',
    capex_plan_info.capex_assumption_code AS capex_plan_info.ASSUMPTION_CODE
      COMMENT = 'CH_VALUE, CH_VALUE_CREDITS, CH_VALUE_HYPOTHETICAL_1 to _3, PAYBACK_YEARS, DISCOUNT_RATE, BATTERY_EUR_SITE, BURY_DISTRIBUTION_EUR_M, BURY_FEEDER_EUR_M, CAPACITY_UPGRADE_EUR, BACKHAUL_HARDWARE_EUR, ENERGY_FIX_EUR, CONGESTED_SECTOR_DAY_EUR, CAPACITY_UPGRADES_ORDERED (the review''s upgrades), CAPACITY_UPGRADES_LIVE (of them, already live and spent), CAPACITY_UPGRADES (still to do), BACKHAUL_WIDENINGS, BUDGET_STEP, BUDGET_MAX, CARRIER_RULE, REVENUE_AT_RISK_RULE, BACKUP_ONCE or OPEX_RULE',
    capex_plan_info.capex_assumption AS capex_plan_info.ASSUMPTION COMMENT = 'What is assumed, in Portuguese',
    capex_plan_info.capex_assumption_unit AS capex_plan_info.UNIT COMMENT = 'Unit of the value',
    capex_plan_info.capex_assumption_source AS capex_plan_info.SOURCE COMMENT = 'Where the value comes from, or why there is none',
    capex_plan_info.capex_assumption_is_estimate AS capex_plan_info.IS_ESTIMATE COMMENT = 'TRUE for an estimate, a scenario, a hypothetical value or a rule SID cannot confirm; NULL with no value',

    capex_plan_items.capex_item_id AS capex_plan_items.ITEM_ID COMMENT = 'The item, e.g. ESP-900, ESP-2600-20, RES-LIS091, CAP-LIS091, BH-LIS091, ENE-LIS091',
    capex_plan_items.capex_plan AS capex_plan_items.SOURCE_PLAN WITH SYNONYMS ('network plan', 'plano') COMMENT = 'Espectro, Resiliência, Capacidade rádio, Backhaul or Energia',
    capex_plan_items.capex_plan_order AS capex_plan_items.PLAN_ORDER COMMENT = '1 Espectro, 2 Resiliência, 3 Capacidade rádio, 4 Backhaul, 5 Energia',
    capex_plan_items.capex_action AS capex_plan_items.ACTION COMMENT = 'What it does, e.g. Devolver 900 MHz, Renovar só 20 MHz de 2600 MHz, Reforçar baterias, Enterrar cabo de distribuição, Ampliar capacidade, Ampliar feixe hertziano, Reduzir consumo',
    capex_plan_items.capex_item AS capex_plan_items.ITEM COMMENT = 'Its site or cable code, or its band',
    capex_plan_items.capex_item_district AS capex_plan_items.DISTRICT COMMENT = 'District',
    capex_plan_items.capex_item_status AS capex_plan_items.STATUS
      COMMENT = 'Its status in its own plan: Devolver or Ver os cenários (spectrum), Encomendada (a capacity upgrade still to do), Já encomendado, Ampliar or Provável (a link), Rever consumo or Vigiar (energy)',
    capex_plan_items.capex_plan_rank AS capex_plan_items.PLAN_RANK WITH SYNONYMS ('rank in its plan') COMMENT = 'Rank within its plan by the plan''s own measure, 1 first',
    capex_plan_items.capex_rank_measure_unit AS capex_plan_items.RANK_MEASURE_UNIT COMMENT = 'The measure its plan ranks by, and which comes first',
    capex_plan_items.capex_carrier AS capex_plan_items.CARRIER COMMENT = 'A capacity upgrade''s new carrier: 2100 MHz (B1) at a site without one, else 2600 MHz (B7)',
    capex_plan_items.capex_value_decision AS capex_plan_items.VALUE_DECISION COMMENT = 'A capacity upgrade: Manter (a value rank of the same size keeps it) or Adiar (it would wait)',
    capex_plan_items.capex_depends_on AS capex_plan_items.DEPENDS_ON COMMENT = 'What it needs from other items: an ITEM_ID it needs done, or sem <ITEM_ID> for one that must not be, separated by ;',

    capex_plan_curve.capex_budget AS capex_plan_curve.BUDGET_EUR WITH SYNONYMS ('network budget', 'orçamento') COMMENT = 'Budget, EUR: every 250,000 up to 25 million',
    capex_plan_curve.capex_value_case AS capex_plan_curve.VALUE_CASE WITH SYNONYMS ('value of a customer-hour case')
      COMMENT = 'Créditos (the value the outage credits imply, from the data), or Hipotético 0,50 €, Hipotético 2 € or Hipotético 10 € (hypothetical values)',
    capex_plan_curve.capex_value_case_order AS capex_plan_curve.VALUE_CASE_ORDER COMMENT = '1 Créditos, then the hypothetical values from the lowest',
    capex_plan_curve.capex_customer_hour_eur AS capex_plan_curve.CUSTOMER_HOUR_EUR COMMENT = 'The value of a customer-hour kept in service in the case, EUR',
    capex_plan_curve.capex_is_hypothetical AS capex_plan_curve.IS_HYPOTHETICAL COMMENT = 'TRUE for a hypothetical value of a customer-hour, FALSE for the credits''',
    capex_plan_curve.capex_is_budget_bound AS capex_plan_curve.IS_BUDGET_BOUND COMMENT = 'TRUE when the budget, not the payback, stops the hardenings'
  )
  METRICS (
    spectrum_bands.spectrum_fee_eur AS SUM(spectrum_bands.ANNUAL_FEE_EUR) WITH SYNONYMS ('spectrum fees') COMMENT = 'Fee a year, EUR',
    spectrum_bands.spectrum_mhz AS SUM(spectrum_bands.MHZ) COMMENT = 'MHz held',
    spectrum_bands.spectrum_cells AS SUM(spectrum_bands.CELLS) COMMENT = 'Cells on the band',
    spectrum_bands.spectrum_traffic_gb AS SUM(spectrum_bands.TRAFFIC_GB) COMMENT = 'Mobile data its cells carried in the last 12 complete months, GB',
    spectrum_bands.spectrum_traffic_share AS SUM(spectrum_bands.TRAFFIC_SHARE) COMMENT = 'Share of all the mobile data (a decimal)',
    spectrum_bands.spectrum_fee_per_gb AS SUM(spectrum_bands.ANNUAL_FEE_EUR) / NULLIF(SUM(spectrum_bands.TRAFFIC_GB), 0)
      COMMENT = 'Fee for a year over the data carried, EUR per GB; group by spectrum_layer for the base layer''s two rights together',
    spectrum_bands.spectrum_avg_prb AS AVG(spectrum_bands.AVG_PRB_PCT) COMMENT = 'Average load of its cells (PRB %); read one band at a time',
    spectrum_bands.spectrum_congested_cell_days AS SUM(spectrum_bands.CONGESTED_CELL_DAYS) COMMENT = 'Cell-days over 80% load',

    spectrum_handback.handback_sectors AS COUNT(spectrum_handback.SECTOR) COMMENT = 'Sectors with 2600 MHz',
    spectrum_handback.handback_sites AS COUNT(DISTINCT spectrum_handback.SITE_ID) COMMENT = 'Sites with 2600 MHz',
    spectrum_handback.handback_b7_share AS SUM(spectrum_handback.B7_SHARE * spectrum_handback.LTE_GB) / NULLIF(SUM(spectrum_handback.LTE_GB), 0)
      COMMENT = 'Share of the sectors'' 4G traffic on 2600 MHz (a decimal)',
    spectrum_handback.prb_now AS SUM(spectrum_handback.PRB_NOW_PCT * spectrum_handback.LTE_GB) / NULLIF(SUM(spectrum_handback.LTE_GB), 0) COMMENT = '4G load as it is, PRB %',
    spectrum_handback.prb_half AS SUM(spectrum_handback.PRB_HALF_PCT * spectrum_handback.LTE_GB) / NULLIF(SUM(spectrum_handback.LTE_GB), 0) COMMENT = 'With 20 MHz of 2600 MHz, PRB %',
    spectrum_handback.prb_none AS SUM(spectrum_handback.PRB_NONE_PCT * spectrum_handback.LTE_GB) / NULLIF(SUM(spectrum_handback.LTE_GB), 0) COMMENT = 'With 2600 MHz handed back, PRB %',
    spectrum_handback.prb_none_3600 AS SUM(spectrum_handback.PRB_NONE_N78_PCT * spectrum_handback.LTE_GB) / NULLIF(SUM(spectrum_handback.LTE_GB), 0)
      COMMENT = 'Handed back, with 3.6 GHz where it can go, PRB %',
    spectrum_handback.congested_days_now AS SUM(spectrum_handback.DAYS_OVER_80_NOW) COMMENT = 'Sector-days over 80% load as it is',
    spectrum_handback.congested_days_half AS SUM(spectrum_handback.DAYS_OVER_80_HALF) COMMENT = 'With 20 MHz',
    spectrum_handback.congested_days_none AS SUM(spectrum_handback.DAYS_OVER_80_NONE) COMMENT = 'Handed back',
    spectrum_handback.congested_days_none_3600 AS SUM(spectrum_handback.DAYS_OVER_80_NONE_N78) COMMENT = 'Handed back, with 3.6 GHz where it can go',

    spectrum_scenarios.scenario_fee_eur AS SUM(spectrum_scenarios.FEE_EUR) COMMENT = 'Fee a year for 2600 MHz in the scenario, EUR',
    spectrum_scenarios.scenario_saving_eur AS SUM(spectrum_scenarios.SAVING_EUR) COMMENT = 'Fee saved a year against renewing it all',
    spectrum_scenarios.scenario_avg_prb AS AVG(spectrum_scenarios.AVG_PRB_PCT) COMMENT = 'Average 4G load of the sectors with 2600 MHz, PRB %',
    spectrum_scenarios.scenario_congested_days AS SUM(spectrum_scenarios.DAYS_OVER_80) COMMENT = 'Sector-days over 80% load',
    spectrum_scenarios.scenario_extra_congested_days AS SUM(spectrum_scenarios.EXTRA_DAYS_OVER_80) COMMENT = 'Against renewing it all',

    spectrum_backtest.backtest_sectors AS COUNT(spectrum_backtest.SECTOR) COMMENT = 'Sectors tested',
    spectrum_backtest.backtest_prb_measured AS AVG(spectrum_backtest.PRB_BEFORE_PCT) COMMENT = '4G load measured in the 28 days before 2600 MHz went live, PRB %',
    spectrum_backtest.backtest_prb_model AS AVG(spectrum_backtest.PRB_MODEL_PCT) COMMENT = 'What the model gives for those days, PRB %',
    spectrum_backtest.backtest_mean_error AS AVG(spectrum_backtest.ABS_ERROR_PCT) COMMENT = 'Average gap between the model and the measured load, points',

    backhaul_quarters.link_quarters AS COUNT(backhaul_quarters.LINK_ID) COMMENT = 'Link-quarters',
    backhaul_quarters.links_widened AS COUNT_IF(backhaul_quarters.IS_WIDENED) COMMENT = 'Links the review widened',
    backhaul_quarters.links_flagged AS COUNT_IF(backhaul_quarters.IS_FLAGGED) COMMENT = 'Links the nowcast on day 54 flagged',
    backhaul_quarters.hot_link_days AS SUM(backhaul_quarters.HOT_DAYS) COMMENT = 'Days over 70% at the step',

    backhaul_nowcast.backhaul_links AS COUNT(backhaul_nowcast.LINK_ID) WITH SYNONYMS ('links', 'hops') COMMENT = 'Backhaul links',
    backhaul_nowcast.nowcast_projected_hot_days AS SUM(backhaul_nowcast.PROJECTED_HOT_DAYS) COMMENT = 'Hot days projected to the quarter''s end',
    backhaul_nowcast.backhaul_fee_eur AS SUM(backhaul_nowcast.FEE_EUR) COMMENT = 'ANACOM fees for the hops a year now, EUR',
    backhaul_nowcast.backhaul_fee_increase_eur AS SUM(backhaul_nowcast.FEE_INCREASE_EUR) COMMENT = 'What widening them adds to the fees a year, EUR',
    backhaul_nowcast.backhaul_peak_utilisation AS MAX(backhaul_nowcast.PEAK_UTILISATION_PCT) COMMENT = 'Highest daily utilisation this quarter, %',

    backhaul_backtest.bt_widened AS SUM(backhaul_backtest.WIDENED) COMMENT = 'Links the review widened',
    backhaul_backtest.bt_flagged AS SUM(backhaul_backtest.FLAGGED) COMMENT = 'Links the nowcast on day 54 flagged',
    backhaul_backtest.bt_caught AS SUM(backhaul_backtest.CAUGHT) COMMENT = 'Of them, widened',
    backhaul_backtest.bt_precision AS SUM(backhaul_backtest.CAUGHT) / NULLIF(SUM(backhaul_backtest.FLAGGED), 0) COMMENT = 'Share of the flagged that were widened (a decimal)',
    backhaul_backtest.bt_recall AS SUM(backhaul_backtest.CAUGHT) / NULLIF(SUM(backhaul_backtest.WIDENED), 0) COMMENT = 'Share of the widened that were flagged (a decimal)',

    copper_exit_info.copper_assumption_value AS SUM(copper_exit_info.VALUE) COMMENT = 'The assumption''s value, in its unit; NULL where no source was verified. Read one assumption at a time',

    copper_sites.copper_site_count AS COUNT(copper_sites.SITE_ID) COMMENT = 'Sites with 3.6 GHz NR',
    copper_sites.copper_site_avg_prb AS AVG(copper_sites.AVG_PRB_PCT) COMMENT = 'Average busy-hour PRB of their n78 sectors in the latest complete month, %',
    copper_sites.copper_site_headroom_gb_day AS SUM(copper_sites.HEADROOM_GB_DAY) COMMENT = 'Traffic they could take a day before a sector passed the PRB limit on its busiest day, GB',
    copper_sites.copper_site_headroom_next_year AS SUM(copper_sites.HEADROOM_GB_DAY_NEXT_YEAR) COMMENT = 'The same after a year''s growth, GB a day',

    copper_homes.copper_home_count AS COUNT(copper_homes.ACCESS_ID) COMMENT = 'Homes on copper',
    copper_homes.copper_homes_fitting_today AS COUNT_IF(copper_homes.FITS_TODAY) COMMENT = 'Of them, those that could move to 5G fixed wireless on today''s traffic (an n78 site in their cell or the next)',
    copper_homes.copper_home_avg_gb_month AS AVG(copper_homes.GB_MONTH) COMMENT = 'Average internet use, GB a month',
    copper_homes.copper_home_avg_km AS AVG(copper_homes.NEAREST_N78_KM) COMMENT = 'Average distance to the nearest 3.6 GHz site, km',
    copper_homes.copper_home_repair_count AS SUM(copper_homes.COPPER_REPAIRS) COMMENT = 'Copper repairs in the last 12 complete months',
    copper_homes.copper_home_repair_eur AS SUM(copper_homes.COPPER_REPAIR_EUR) COMMENT = 'Those repairs at the contractors'' prices, EUR before VAT',
    copper_homes.copper_home_credits_eur AS SUM(copper_homes.COPPER_CREDITS_EUR) COMMENT = 'Copper outage credits in those months, EUR',

    copper_scenarios.copper_scenario_homes AS SUM(copper_scenarios.COPPER_HOMES) COMMENT = 'Homes on copper',
    copper_scenarios.copper_scenario_in_reach AS SUM(copper_scenarios.HOMES_IN_REACH) COMMENT = 'Homes within the reach',
    copper_scenarios.copper_scenario_moved AS SUM(copper_scenarios.HOMES_MOVED) WITH SYNONYMS ('homes moved') COMMENT = 'Homes the 3.6 GHz sites could take',
    copper_scenarios.copper_scenario_share_moved AS SUM(copper_scenarios.HOMES_MOVED) / NULLIF(SUM(copper_scenarios.COPPER_HOMES), 0) COMMENT = 'Share of the copper homes moved (a decimal)',
    copper_scenarios.copper_scenario_sites_used AS SUM(copper_scenarios.SITES_USED) COMMENT = '3.6 GHz sites taking homes',
    copper_scenarios.copper_scenario_max_prb AS MAX(copper_scenarios.MAX_PRB_AFTER) COMMENT = 'Highest busy-hour PRB of a sector on its busiest day with the homes moved, %',
    copper_scenarios.copper_scenario_repairs_avoided AS SUM(copper_scenarios.REPAIRS_AVOIDED) COMMENT = 'Copper repairs a year at the homes moved',
    copper_scenarios.copper_scenario_saved_eur AS SUM(copper_scenarios.SAVED_EUR_YEAR) COMMENT = 'Repairs and credits avoided, EUR a year; the copper rent comes on top and has no value in SID',
    copper_scenarios.copper_scenario_router_break_even AS AVG(copper_scenarios.ROUTER_BREAK_EVEN_EUR)
      COMMENT = 'Router price the repairs and credits avoided pay back within the payback term, EUR; read one scenario at a time',

    site_energy.site_energy_sites AS COUNT(site_energy.SITE_ID) COMMENT = 'Radio sites',
    site_energy.site_energy_kwh AS SUM(site_energy.KWH) WITH SYNONYMS ('energy consumption', 'consumo de energia') COMMENT = 'Energy drawn in the last 12 complete months, kWh',
    site_energy.site_energy_eur AS SUM(site_energy.ENERGY_EUR) WITH SYNONYMS ('energy bill', 'electricity cost') COMMENT = 'Energy cost in those months, grid and diesel, EUR before VAT',
    site_energy.site_energy_traffic_gb AS SUM(site_energy.TRAFFIC_GB) COMMENT = 'Data the sites'' cells carried in those months, GB',
    site_energy.site_energy_kwh_per_gb AS SUM(site_energy.KWH) / NULLIF(SUM(site_energy.TRAFFIC_GB), 0) WITH SYNONYMS ('energy intensity')
      COMMENT = 'Energy per GB carried, kWh/GB',
    site_energy.site_energy_peer_kwh_per_gb AS SUM(site_energy.PEER_KWH_PER_GB * site_energy.TRAFFIC_GB) / NULLIF(SUM(site_energy.TRAFFIC_GB), 0)
      COMMENT = 'What their peers drew per GB for the same data, kWh/GB',
    site_energy.site_energy_excess_kwh AS SUM(site_energy.EXCESS_KWH) COMMENT = 'Energy above their peers'' kWh per GB for the data they carried, kWh a year',
    site_energy.site_energy_excess_eur AS SUM(site_energy.EXCESS_EUR) WITH SYNONYMS ('energy saving potential') COMMENT = 'That excess at the latest grid price, EUR a year',
    site_energy.site_energy_generator_hours AS SUM(site_energy.GENERATOR_HOURS) COMMENT = 'Hours on a generator in those months',
    site_energy.site_energy_diesel_l AS SUM(site_energy.DIESEL_L) COMMENT = 'Diesel burnt in those months, litres',
    site_energy.site_energy_dark_hours AS SUM(site_energy.DARK_HOURS) COMMENT = 'Hours off air after the batteries ran out, in those months',
    site_energy.site_energy_summer_uplift AS AVG(site_energy.SUMMER_UPLIFT) COMMENT = 'Average extra energy a day in July and August over December to February (a decimal)',
    site_energy.site_energy_battery_hours AS AVG(site_energy.BATTERY_HOURS) COMMENT = 'Average battery autonomy, hours',

    site_energy_months.energy_month_kwh AS SUM(site_energy_months.KWH) COMMENT = 'Energy drawn, kWh',
    site_energy_months.energy_month_grid_kwh AS SUM(site_energy_months.KWH_GRID) COMMENT = 'Grid electricity billed, kWh',
    site_energy_months.energy_month_generator_kwh AS SUM(site_energy_months.KWH_GENERATOR) COMMENT = 'Energy from generators, kWh',
    site_energy_months.energy_month_diesel_l AS SUM(site_energy_months.DIESEL_L) COMMENT = 'Diesel burnt, litres',
    site_energy_months.energy_month_traffic_gb AS SUM(site_energy_months.TRAFFIC_GB) COMMENT = 'Data carried, GB',
    site_energy_months.energy_month_kwh_per_gb AS SUM(site_energy_months.KWH) / NULLIF(SUM(site_energy_months.TRAFFIC_GB), 0) COMMENT = 'Energy per GB carried, kWh/GB',
    site_energy_months.energy_month_eur AS SUM(site_energy_months.ENERGY_EUR) COMMENT = 'Energy cost, grid and diesel, EUR before VAT',
    site_energy_months.energy_month_grid_eur AS SUM(site_energy_months.GRID_EUR) COMMENT = 'Grid electricity, EUR before VAT',
    site_energy_months.energy_month_diesel_eur AS SUM(site_energy_months.DIESEL_EUR) COMMENT = 'Diesel, EUR before VAT',
    site_energy_months.energy_month_tariff AS AVG(site_energy_months.TARIFF_EUR_KWH) COMMENT = 'Grid price, EUR/kWh before VAT (one price a month for every site)',
    site_energy_months.energy_month_mains_failures AS SUM(site_energy_months.MAINS_FAILURES) COMMENT = 'Mains failures',
    site_energy_months.energy_month_generator_hours AS SUM(site_energy_months.GENERATOR_HOURS) COMMENT = 'Hours on a generator',
    site_energy_months.energy_month_dark_hours AS SUM(site_energy_months.DARK_HOURS) COMMENT = 'Hours off air after the batteries ran out',

    launch_stock_info.launch_assumption_value AS SUM(launch_stock_info.VALUE) COMMENT = 'The assumption''s value, in its unit; NULL for one with no single number. Read one assumption at a time',

    launches.launch_count AS COUNT(launches.STOCK_ITEM_ID) COMMENT = 'Launches',
    launches.launch_units_30d AS SUM(launches.UNITS_FIRST_30_DAYS) WITH SYNONYMS ('first month sales') COMMENT = 'Handsets put in service in the first 30 days; NULL for the iPhone 16 range',
    launches.launch_units_31_60d AS SUM(launches.UNITS_DAYS_31_60) COMMENT = 'Handsets put in service on days 31 to 60',
    launches.launch_shop_units_30d AS SUM(launches.SHOP_UNITS_FIRST_30_DAYS) COMMENT = 'Of the first 30 days, those sold in shops, at the shop share',
    launches.launch_shops_stocked AS SUM(launches.SHOPS_STOCKED) COMMENT = 'Shops counting it at the month end nearest day 30',
    launches.launch_shops_out AS SUM(launches.SHOPS_OUT) WITH SYNONYMS ('stock-outs', 'shops sold out') COMMENT = 'Of them, those with none left',
    launches.launch_shop_stockout_rate AS SUM(launches.SHOPS_OUT) / NULLIF(SUM(launches.SHOPS_STOCKED), 0) COMMENT = 'Shops out over shops stocking it about day 30 (a decimal)',
    launches.launch_units_left_in_shops AS SUM(launches.UNITS_LEFT_IN_SHOPS) WITH SYNONYMS ('leftovers') COMMENT = 'Units counted in shops about day 30',
    launches.launch_weeks_of_cover AS AVG(launches.WEEKS_OF_COVER_LEFT) COMMENT = 'Weeks of shop sales those units would last; read one launch at a time',

    launch_months.launch_month_units AS SUM(launch_months.UNITS) COMMENT = 'Handsets put in service in the month',
    launch_months.launch_month_shops_stocked AS SUM(launch_months.SHOPS_STOCKED) COMMENT = 'Shops counting the model at the month end',
    launch_months.launch_month_shops_out AS SUM(launch_months.SHOPS_OUT) COMMENT = 'Of them, those with none left',
    launch_months.launch_month_shop_stock AS SUM(launch_months.SHOP_STOCK_UNITS) COMMENT = 'Units counted in shops at the month end',
    launch_months.launch_month_booked AS SUM(launch_months.BOOKED_UNITS) COMMENT = 'Units booked for orders in shops at the month end',
    launch_months.launch_month_warehouse_stock AS SUM(launch_months.WAREHOUSE_STOCK_UNITS) COMMENT = 'Units counted in the warehouses at the month end',
    launch_months.launch_month_restocks AS SUM(launch_months.RESTOCK_REQUESTS) COMMENT = 'Shop restock requests the month-end count raised',
    launch_months.launch_month_days_to_restock AS SUM(launch_months.AVG_DAYS_TO_RESTOCK * launch_months.RESTOCK_REQUESTS) / NULLIF(SUM(IFF(launch_months.AVG_DAYS_TO_RESTOCK IS NULL, 0, launch_months.RESTOCK_REQUESTS)), 0)
      COMMENT = 'Average days until a shop restock arrived',

    launch_plan.launch_plan_locations AS COUNT(DISTINCT launch_plan.LOCATION_ID) COMMENT = 'Shops and warehouses',
    launch_plan.launch_plan_expected_units AS SUM(launch_plan.EXPECTED_UNITS_30D) COMMENT = 'Units the next launch should sell or ship there in its first 30 days',
    launch_plan.launch_plan_units_to_hold AS SUM(launch_plan.UNITS_TO_HOLD) WITH SYNONYMS ('launch allocation', 'units to stock') COMMENT = 'Units to hold on launch day at the service level',
    launch_plan.launch_plan_share AS SUM(launch_plan.LOCATION_SHARE) COMMENT = 'Share of the national units the locations hand out (a decimal); read one tier at a time',
    launch_plan.launch_plan_service_level AS AVG(launch_plan.SERVICE_LEVEL) COMMENT = 'Chance of not running out in the first 30 days (a decimal): a policy choice',

    capex_plan_info.capex_assumption_value AS SUM(capex_plan_info.VALUE) COMMENT = 'The assumption''s value, in its unit; NULL where no source was verified. Read one assumption at a time',

    capex_plan_items.capex_item_count AS COUNT(capex_plan_items.ITEM_ID) COMMENT = 'Items',
    capex_plan_items.capex_item_capex AS SUM(capex_plan_items.CAPEX_EUR)
      COMMENT = 'What they cost once, EUR: the hardenings'' estimates, 0 for a spectrum decision; no value for a capacity upgrade, a link''s hardware or an energy fix (no cost in SID)',
    capex_plan_items.capex_item_opex_change AS SUM(capex_plan_items.OPEX_CHANGE_EUR_YEAR) COMMENT = 'What they change in the fees and energy SnowTelco pays, EUR a year: negative a saving',
    capex_plan_items.capex_item_customer_hours AS SUM(capex_plan_items.CUSTOMER_HOURS_KEPT_YEAR) COMMENT = 'Customer-hours a year they keep in service (hardenings only)',
    capex_plan_items.capex_item_credits_avoided AS SUM(capex_plan_items.CREDITS_AVOIDED_EUR_YEAR) COMMENT = 'Outage credits a year they avoid, EUR',
    capex_plan_items.capex_item_value_eur AS SUM(capex_plan_items.VALUE_EUR_YEAR)
      COMMENT = 'The euros a year SID can see: fees and energy saved less fees added, plus credits avoided; leaves out congestion, and has no value for capacity upgrades',
    capex_plan_items.capex_revenue_at_risk_weight AS SUM(capex_plan_items.REVENUE_AT_RISK_EUR) WITH SYNONYMS ('capacity revenue at risk')
      COMMENT = 'The revenue at risk in the quarter around the capacity upgrades still to do: a ranking weight, not revenue lost; never add it to euros',
    capex_plan_items.capex_congested_sector_days AS SUM(capex_plan_items.CONGESTED_SECTOR_DAYS_ADDED) COMMENT = 'Sector-days a year over 80% load that handing back 2600 MHz adds',
    capex_plan_items.capex_eur_per_customer_hour AS SUM(capex_plan_items.CAPEX_EUR) / NULLIF(SUM(capex_plan_items.CUSTOMER_HOURS_KEPT_YEAR), 0)
      COMMENT = 'Hardenings: capex per customer-hour kept a year, EUR',
    capex_plan_items.capex_break_even_customer_hour AS MAX(capex_plan_items.BREAK_EVEN_CUSTOMER_HOUR_EUR)
      COMMENT = 'Hardenings: the value of a customer-hour from which every one of them pays back within the payback term, EUR (the highest of their break-evens)',
    capex_plan_items.capex_break_even_sector_day AS SUM(IFF(capex_plan_items.CONGESTED_SECTOR_DAYS_ADDED > 0, -capex_plan_items.OPEX_CHANGE_EUR_YEAR, 0)) / NULLIF(SUM(capex_plan_items.CONGESTED_SECTOR_DAYS_ADDED), 0)
      COMMENT = 'Spectrum: the fee saved a year per congested sector-day added a year, EUR; handing back pays if a congested sector-day costs less',
    capex_plan_items.capex_break_even_fix AS SUM(capex_plan_items.BREAK_EVEN_FIX_EUR)
      COMMENT = 'Energy: the most the fixes could cost, together, and pay back from the energy above the peers within the payback term, EUR',

    capex_plan_curve.capex_curve_hardenings AS SUM(capex_plan_curve.HARDENINGS)
      COMMENT = 'Hardenings the budget funds: those that pay back within the payback term at the case''s value (the value times the term decides), best value first',
    capex_plan_curve.capex_curve_sites AS SUM(capex_plan_curve.SITES) COMMENT = 'Of which radio sites given four more hours of battery',
    capex_plan_curve.capex_curve_cables AS SUM(capex_plan_curve.CABLES) COMMENT = 'Of which aerial cables buried',
    capex_plan_curve.capex_curve_capex AS SUM(capex_plan_curve.CAPEX_EUR) COMMENT = 'What they cost, within the budget, EUR (estimates)',
    capex_plan_curve.capex_curve_customer_hours AS SUM(capex_plan_curve.CUSTOMER_HOURS_KEPT_YEAR) WITH SYNONYMS ('customer-hours kept', 'kept in service')
      COMMENT = 'Customer-hours a year they keep in service',
    capex_plan_curve.capex_curve_credits_avoided AS SUM(capex_plan_curve.CREDITS_AVOIDED_EUR_YEAR) COMMENT = 'Outage credits a year they avoid, EUR',
    capex_plan_curve.capex_curve_kept_value AS SUM(capex_plan_curve.KEPT_VALUE_EUR_YEAR) COMMENT = 'Those customer-hours at the case''s value, EUR a year',
    capex_plan_curve.capex_curve_payback_years AS SUM(capex_plan_curve.CAPEX_EUR) / NULLIF(SUM(capex_plan_curve.KEPT_VALUE_EUR_YEAR), 0)
      COMMENT = 'Their capex over that value, years (simple payback)',
    capex_plan_curve.capex_curve_budget_left AS SUM(capex_plan_curve.BUDGET_LEFT_EUR)
      COMMENT = 'What is left for the capacity upgrades still to do, the links'' widening hardware and the energy fixes, which SID cannot cost, EUR',
    capex_plan_curve.capex_curve_capacity_break_even AS AVG(capex_plan_curve.CAPACITY_BREAK_EVEN_EUR)
      COMMENT = 'The most a capacity upgrade could cost for the upgrades still to do to fit in what is left, as if they alone took it (the backhaul hardware and the energy fixes getting none), EUR; read one budget and case at a time',
    capex_plan_curve.capex_curve_backhaul_break_even AS AVG(capex_plan_curve.BACKHAUL_BREAK_EVEN_EUR)
      COMMENT = 'The most the hardware to widen a link could cost for the links to widen to fit in what is left, as if they alone took it (the capacity upgrades and the energy fixes getting none), EUR; read one budget and case at a time'
  )
  COMMENT = 'The network''s plans: the spectrum renewal and what handing a band back would do, the backhaul links the quarter''s review will widen, which homes on copper could move to 5G fixed wireless on the 3.6 GHz sites and what it would save, each radio site''s energy and cost against its peers, the units each shop and warehouse should hold for the next iPhone or Galaxy S launch, and one capex plan: what a network budget funds first across those plans, resilience and the radio capacity plan, over the value of a customer-hour kept in service.'
  AI_SQL_GENERATION 'spectrum_bands, spectrum_handback, spectrum_scenarios and spectrum_backtest describe the renewal of the rights that end on 9 March 2027 as of the end of the data: never filter them by month. The base 4G layer needs both the 800 and the 1800 MHz rights: group by spectrum_layer for its fee per GB. The scenarios are for 2600 MHz only; scenario_extra_congested_days is against renewing all 40 MHz. backhaul_nowcast is the quarter the data ends in; nowcast_status ''Ampliar'' or ''Provável'' are the links to widen. backhaul_quarters and backhaul_backtest are by complete quarter, labelled by the quarter''s first month (months.month_label). copper_scenarios has four rows, one a scenario; copper_homes is each home on copper at the end of the data, never filtered by month. The copper rent and the router price have no value in SID (copper_exit_info): never state a saving that includes the rent. copper_scenario_router_break_even is the router price the repairs and credits avoided alone pay back within the payback term; each euro of monthly copper rent saved adds the term''s months to it (copper_assumption_value of PAYBACK_MONTHS). site_energy is each radio site over the last 12 complete months as of the end of the data: never filter it by month; site_energy_months is by month. energy_action ''Rever consumo'' are the sites to review first: the excess is against the median kWh per GB of the sites with the same kind and bands, and falls on lightly used sites, where switching capacity layers off at quiet hours saves; it is not a fault. site_energy_summer_uplift is a decimal. launches has one row a launch: launch_units_30d is NULL for the iPhone 16 range, launched before the data begins (filter launch_is_gradeable = TRUE to rank launches); its shops out are read at the month-end count nearest day 30 (launch_first_count_date). launch_months is by model and month from the launch month. launch_plan is the next launch, per location and tier, never filtered by month: the central warehouse ships every courier order, the regional warehouses restock the shops, so sum launch_plan_units_to_hold over shops and the central warehouse for the national stock. The shop share and the service level are in launch_stock_info (launch_assumption_value of SHOP_SHARE and SERVICE_LEVEL); the service level is a policy choice, not a fact. Shares and rates are decimals. capex_plan_items holds every item of five plans as of the end of the data, never filtered by month; compare items only within one plan (capex_plan), ranked by capex_plan_rank by that plan''s own measure: their units do not compare. capex_revenue_at_risk_weight is the capacity plan''s ranking weight, not revenue lost: never add it to euros. The capacity items are the latest review''s upgrades still to do at the end of the data; those already live are spent and not items: capex_assumption_value of CAPACITY_UPGRADES_ORDERED and CAPACITY_UPGRADES_LIVE gives how many the review ordered and how many are live. A capacity upgrade, the hardware to widen a link and an energy fix have no cost in SID (capex_plan_info): never state a cost for them; capex_curve_capacity_break_even and capex_curve_backhaul_break_even are the most each could cost to fit in what a budget leaves, each as if it alone took it, and capex_break_even_fix what the energy fixes could cost and pay back. capex_plan_curve has one row per budget (capex_budget, every EUR 250,000 to 25 million) and value of a customer-hour (capex_value_case): always filter one budget or group by it, and read the break-evens one row at a time. Créditos is the value the outage credits imply; the other cases are hypothetical: say so. The hardenings funded are those that pay back within the payback term (capex_assumption_value of PAYBACK_YEARS, a choice of this analysis) at the case''s value: the value times the term decides. Handing back 900 MHz (capex_item_id ESP-900) needs no budget and loses nothing: it comes first at any budget. Fees and energy (capex_item_opex_change) are a year and never added to capex; customer-hours are kept only by hardenings, so a site''s backup counts once. Text values are in Portuguese, e.g. spectrum_decision ''Devolver'', nowcast_status ''Ampliar''. Return shares and rates as decimals.'
  AI_QUESTION_CATEGORIZATION 'This view covers the spectrum renewal (what each right of use of frequencies costs and carries, and what renewing half of 2600 MHz or handing it back would do to the cells) and the backhaul capacity plan (which links the review will widen, the fees it adds, and how well the nowcast did). It also covers the copper exit: which homes still on copper (ADSL) could move to 5G fixed wireless on the 3.6 GHz sites without overloading them, and the repairs and credits that would save. It also covers the radio sites'' energy: what they draw and cost, their kWh per GB against their peers, the excess, and the hours on generators and dark. It also covers the launch stock of new iPhones and Galaxy S phones: their first month''s sales, the shops that ran out, the units left, and how many units each shop and warehouse should hold for the next launch. It also covers one capex plan: with one network budget, what comes first across the spectrum renewal, resilience, the radio capacity plan, the backhaul widenings and the sites'' energy, as a function of what a customer-hour kept in service is worth, and the break-evens for what SID cannot cost.. The cells, sites, traffic and alarms, and the capacity plan and resilience themselves, are in SV_NETWORK.'
  AI_VERIFIED_QUERIES (
    vq_spectrum_bands AS (
      QUESTION 'What does each spectrum band cost us a year, and what does it carry?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK_PLAN METRICS spectrum_bands.spectrum_fee_eur, spectrum_bands.spectrum_traffic_share, spectrum_bands.spectrum_fee_per_gb DIMENSIONS spectrum_bands.spectrum_band, spectrum_bands.spectrum_valid_to, spectrum_bands.spectrum_decision) ORDER BY spectrum_fee_eur DESC'
    ),
    vq_spectrum_scenarios AS (
      QUESTION 'What would renewing only half of 2600 MHz, or handing it back, save and do to the cells?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK_PLAN METRICS spectrum_scenarios.scenario_fee_eur, spectrum_scenarios.scenario_saving_eur, spectrum_scenarios.scenario_avg_prb, spectrum_scenarios.scenario_congested_days, spectrum_scenarios.scenario_extra_congested_days DIMENSIONS spectrum_scenarios.scenario_order, spectrum_scenarios.scenario) ORDER BY scenario_order'
    ),
    vq_backhaul_to_widen AS (
      QUESTION 'Which backhaul links will need widening after this quarter, and what will it add to the fees?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK_PLAN METRICS backhaul_nowcast.backhaul_links, backhaul_nowcast.backhaul_fee_eur, backhaul_nowcast.backhaul_fee_increase_eur DIMENSIONS backhaul_nowcast.nowcast_status) ORDER BY backhaul_links'
    ),
    vq_backhaul_backtest AS (
      QUESTION 'How well does the backhaul nowcast predict the quarterly widenings?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK_PLAN METRICS backhaul_backtest.bt_widened, backhaul_backtest.bt_flagged, backhaul_backtest.bt_caught, backhaul_backtest.bt_precision, backhaul_backtest.bt_recall DIMENSIONS months.month_label) ORDER BY month_label'
    ),

    vq_copper_exit_scenarios AS (
      QUESTION 'How many copper homes could move to 5G fixed wireless on our 3.6 GHz sites, and what would it save?'
      VERIFIED_AT 1798243200
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK_PLAN METRICS copper_scenarios.copper_scenario_in_reach, copper_scenarios.copper_scenario_moved, copper_scenarios.copper_scenario_max_prb, copper_scenarios.copper_scenario_saved_eur, copper_scenarios.copper_scenario_router_break_even DIMENSIONS copper_scenarios.copper_scenario_order, copper_scenarios.copper_scenario) ORDER BY copper_scenario_order'
    ),
    vq_copper_exit_by_district AS (
      QUESTION 'Where are the copper homes that could move to 5G fixed wireless today?'
      VERIFIED_AT 1798243200
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK_PLAN METRICS copper_homes.copper_home_count, copper_homes.copper_homes_fitting_today, copper_homes.copper_home_repair_count, copper_homes.copper_home_credits_eur DIMENSIONS copper_homes.copper_home_district) ORDER BY copper_homes_fitting_today DESC'
    ),

    vq_energy_sites_to_review AS (
      QUESTION 'Which radio sites draw the most energy above their peers, and what does it cost us a year?'
      VERIFIED_AT 1798243200
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK_PLAN METRICS site_energy.site_energy_excess_eur, site_energy.site_energy_excess_kwh, site_energy.site_energy_kwh_per_gb, site_energy.site_energy_peer_kwh_per_gb DIMENSIONS site_energy.energy_rank, site_energy.energy_site, site_energy.energy_district, site_energy.energy_peer_group WHERE site_energy.energy_action = ''Rever consumo'') ORDER BY energy_rank LIMIT 20'
    ),
    vq_energy_by_month AS (
      QUESTION 'How much energy did the radio sites draw each month, what did it cost, and how much came from generators?'
      VERIFIED_AT 1798243200
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK_PLAN METRICS site_energy_months.energy_month_kwh, site_energy_months.energy_month_eur, site_energy_months.energy_month_kwh_per_gb, site_energy_months.energy_month_generator_kwh, site_energy_months.energy_month_diesel_l DIMENSIONS months.month_label) ORDER BY month_label'
    ),

    vq_launch_first_month AS (
      QUESTION 'How did the last iPhone and Galaxy launches sell in their first month, and how many shops ran out?'
      VERIFIED_AT 1798243200
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK_PLAN METRICS launches.launch_units_30d, launches.launch_units_31_60d, launches.launch_shops_stocked, launches.launch_shops_out, launches.launch_units_left_in_shops DIMENSIONS launches.launch_date, launches.launch_model WHERE launches.launch_is_gradeable = TRUE) ORDER BY launch_date DESC, launch_model'
    ),
    vq_launch_stock_plan AS (
      QUESTION 'How many units should each shop and warehouse hold for the next launch?'
      VERIFIED_AT 1798243200
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK_PLAN METRICS launch_plan.launch_plan_expected_units, launch_plan.launch_plan_units_to_hold DIMENSIONS launch_plan.launch_plan_location_type, launch_plan.launch_plan_location_code, launch_plan.launch_plan_location, launch_plan.launch_plan_tier) ORDER BY launch_plan_location_code, launch_plan_tier'
    ),

    vq_capex_plan_budget AS (
      QUESTION 'With a EUR 10M budget, what does the plan fund first, and what does each plan get?'
      VERIFIED_AT 1798243200
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK_PLAN METRICS capex_plan_curve.capex_curve_hardenings, capex_plan_curve.capex_curve_capex, capex_plan_curve.capex_curve_customer_hours, capex_plan_curve.capex_curve_payback_years, capex_plan_curve.capex_curve_budget_left, capex_plan_curve.capex_curve_capacity_break_even, capex_plan_curve.capex_curve_backhaul_break_even DIMENSIONS capex_plan_curve.capex_value_case_order, capex_plan_curve.capex_value_case, capex_plan_curve.capex_customer_hour_eur WHERE capex_plan_curve.capex_budget = 10000000) ORDER BY capex_value_case_order'
    ),
    vq_capex_plan_kept_by_budget AS (
      QUESTION 'How does what we keep in service grow with the budget?'
      VERIFIED_AT 1798243200
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK_PLAN METRICS capex_plan_curve.capex_curve_customer_hours, capex_plan_curve.capex_curve_hardenings, capex_plan_curve.capex_curve_capex DIMENSIONS capex_plan_curve.capex_budget, capex_plan_curve.capex_value_case_order, capex_plan_curve.capex_value_case) ORDER BY capex_budget, capex_value_case_order'
    )
  )
  WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE')
  COPY GRANTS;
