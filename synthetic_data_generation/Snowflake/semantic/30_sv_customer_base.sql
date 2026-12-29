-- =============================================================================
-- SV_CUSTOMER_BASE: the customer base of the SID-compliant model for Cortex Analyst and BI.
-- Customers, subscriptions and accesses as month-end snapshots, with acquisitions,
-- churn, gross adds, disconnects and number portability; and the contracts with their
-- commitment: signed by month, and in commitment at each month end with the commitment left.
--
-- Snapshot counts are semi-additive: NON ADDITIVE BY (months.month) makes a metric
-- take the last month of each queried period (the base at quarter or year end),
-- and NON ADDITIVE BY (months.month DESC) the first (the base at the start).
-- CREATE OR REPLACE ... COPY GRANTS keeps the grants across runs (CREATE OR ALTER
-- cannot set the SID tags on the logical tables).
-- =============================================================================
CREATE OR REPLACE SEMANTIC VIEW SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE
  TABLES (
    months AS SID_ANALYTICS.SEMANTIC.DIM_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('calendar', 'period', 'mês', 'período')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Reporting months, from the first monthly bill run to the latest data date. Quarters are labelled 2025Q1.',
    customers AS SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER PRIMARY KEY (CUSTOMER_ID)
      WITH SYNONYMS ('clientes', 'customer accounts', 'parties')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerPartyRoles, Party')
      COMMENT = 'SID Customer party roles with segment (PartyRoleSpecification), market (MarketSegment), brand, address and RGPD consent.',
    offerings AS SID_ANALYTICS.SEMANTIC.DIM_OFFERING PRIMARY KEY (OFFERING_ID)
      WITH SYNONYMS ('plans', 'tariffs', 'products', 'tarifários', 'ofertas', 'pacotes')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'ProductOfferingSpecification')
      COMMENT = 'SID ProductOfferingSpecifications: brand, market, offer type, ANACOM bundle class, minimum term and list price.',
    components AS SID_ANALYTICS.SEMANTIC.DIM_COMPONENT PRIMARY KEY (COMPONENT_ID)
      WITH SYNONYMS ('line types', 'access types', 'componentes')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'ProductSpecification')
      COMMENT = 'Access components (AtomicProductSpecification of a line): mobile SIM, fixed broadband, TV, fixed voice.',
    customer_months AS SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH PRIMARY KEY (CUSTOMER_ID, MONTH_START)
      WITH SYNONYMS ('customer base', 'parque de clientes')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerPartyRoles')
      COMMENT = 'One row per customer and month in which the customer was active: base at start and end, acquisitions, churn.',
    subscription_months AS SID_ANALYTICS.SEMANTIC.FCT_SUBSCRIPTION_MONTH PRIMARY KEY (SUBSCRIPTION_ID, MONTH_START)
      WITH SYNONYMS ('subscriptions', 'subscrições')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER')
      COMMENT = 'One row per subscription (ProductOfferingInstance) and month in which it was active.',
    access_months AS SID_ANALYTICS.SEMANTIC.FCT_ACCESS_MONTH PRIMARY KEY (ACCESS_ID, MONTH_START)
      WITH SYNONYMS ('lines', 'accesses', 'SIMs', 'linhas', 'acessos')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'ProductAndOfferingInstance')
      COMMENT = 'One row per access (line product: mobile SIM, fixed broadband, TV, fixed voice) and month in which it was active.',
    ports AS SID_ANALYTICS.SEMANTIC.FCT_PORT PRIMARY KEY (PORT_REQUEST_ID)
      WITH SYNONYMS ('number portability', 'porting', 'portabilidade')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'RESOURCE', SID_CORE.GOVERNANCE.SID_ABE = 'ResourceOrder')
      COMMENT = 'Mobile and fixed number portability requests: port-ins (numbers won from another operator) and port-outs (numbers lost).',
    contracts AS SID_ANALYTICS.SEMANTIC.FCT_CONTRACT PRIMARY KEY (CONTRACT_ID)
      WITH SYNONYMS ('contracts', 'agreements', 'contratos', 'fidelizações')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Agreement')
      COMMENT = 'Contracts by the month signed: sign-up contracts (Contrato de adesão) with their 24-month commitment, the renewals of that commitment (Refidelização, Renovação do contrato, Renovação do período de fidelização), and business service contracts (Contrato de prestação de serviços) with their term, lines and monthly fee.',
    contract_months AS SID_ANALYTICS.SEMANTIC.FCT_CONTRACT_MONTH PRIMARY KEY (CONTRACT_ID, MONTH_START)
      WITH SYNONYMS ('contracts in commitment', 'renewals', 'contratos em fidelização', 'renovações')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'Agreement')
      COMMENT = 'One row per contract and month in which it was in commitment: in commitment at start and end, commitments ended, early terminations, and the commitment left at the month end.',
    plan_months AS SID_ANALYTICS.SEMANTIC.FCT_PLAN_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('plan', 'budget', 'targets', 'objetivos', 'plano anual')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE', SID_CORE.GOVERNANCE.SID_ABE = 'Goal')
      COMMENT = 'The annual plan''s monthly targets for the company KPIs (SID Goals), from January 2025; months before have none.',

    golden_records AS SID_ANALYTICS.SEMANTIC.FCT_GOLDEN_RECORD PRIMARY KEY (CUSTOMER_ID)
      WITH SYNONYMS ('golden record', 'customer master data', 'data quality per customer', 'registo de ouro')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'Party')
      COMMENT = 'Golden record: each customer''s best name, e-mail and mobile, built from the data-quality findings, with the fixes a data steward approves and what only the customer can confirm.',
    reachable_audiences AS SID_ANALYTICS.SEMANTIC.FCT_REACHABLE_AUDIENCE PRIMARY KEY (CUSTOMER_ID, CHANNEL)
      WITH SYNONYMS ('reachable audience', 'marketing audience', 'audiência')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'ContactMedium, PartyPrivacyProfile')
      COMMENT = 'Who each marketing channel (e-mail, SMS, phone call) reaches in the latest month: consent for the channel and a contact that works, as recorded and once the stewards'' fixes are made.',
    audience_months AS SID_ANALYTICS.SEMANTIC.FCT_AUDIENCE_MONTH PRIMARY KEY (MONTH_START, CHANNEL, SEGMENT, BRAND)
      WITH SYNONYMS ('audience by month')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'ContactMedium, PartyPrivacyProfile')
      COMMENT = 'Audiences by month, channel, segment and brand: consenting, with a contact recorded, reached as recorded (a recycled mobile stops reaching them the month its number went to another customer) and reached once fixed.',

    rival_capture AS SID_ANALYTICS.SEMANTIC.FCT_RIVAL_CAPTURE PRIMARY KEY (MONTH_START, TELEPHONY_TYPE, SEGMENT_CODE, BRAND, RIVAL)
      WITH SYNONYMS ('rival capture', 'where leavers go', 'competitive churn', 'para onde vão os clientes')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES', SID_CORE.GOVERNANCE.SID_ABE = 'Competitor')
      COMMENT = 'Competitive churn: the numbers our leavers ported out, by month, segment, brand and the rival that took them.',
    digi_rule_check AS SID_ANALYTICS.SEMANTIC.FCT_DIGI_RULE_CHECK PRIMARY KEY (SEGMENT_CODE, BRAND)
      WITH SYNONYMS ('DIGI rule check')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES', SID_CORE.GOVERNANCE.SID_ABE = 'Competitor')
      COMMENT = 'DIGI''s measured share of our mobile leavers since its launch, by segment and brand, against the rule the data was built with (the answer key).',
    rival_exposure AS SID_ANALYTICS.SEMANTIC.FCT_RIVAL_EXPOSURE PRIMARY KEY (MONTH_START, CUSTOMER_ID)
      WITH SYNONYMS ('exposure to DIGI', 'DIGI risk', 'exposição à DIGI')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES', SID_CORE.GOVERNANCE.SID_ABE = 'Competitor')
      COMMENT = 'Each profiled active customer''s chance of leaving to DIGI, the revenue it puts at risk, DIGI''s comparable offer and the action proposed.',
    digi_match AS SID_ANALYTICS.SEMANTIC.FCT_DIGI_MATCH PRIMARY KEY (SCENARIO)
      WITH SYNONYMS ('matching DIGI', 'price match', 'cost of matching DIGI')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES', SID_CORE.GOVERNANCE.SID_ABE = 'Competitor')
      COMMENT = 'What matching DIGI''s price a year would cost, for everyone or the most exposed, against the most it could protect.'
  )
  RELATIONSHIPS (
    customer_months_to_customers AS customer_months (CUSTOMER_ID) REFERENCES customers,
    customer_months_to_months AS customer_months (MONTH_START) REFERENCES months,
    subscription_months_to_customers AS subscription_months (CUSTOMER_ID) REFERENCES customers,
    subscription_months_to_offerings AS subscription_months (OFFERING_ID) REFERENCES offerings,
    subscription_months_to_months AS subscription_months (MONTH_START) REFERENCES months,
    access_months_to_customers AS access_months (CUSTOMER_ID) REFERENCES customers,
    access_months_to_offerings AS access_months (OFFERING_ID) REFERENCES offerings,
    access_months_to_components AS access_months (COMPONENT_ID) REFERENCES components,
    access_months_to_months AS access_months (MONTH_START) REFERENCES months,
    ports_to_customers AS ports (CUSTOMER_ID) REFERENCES customers,
    ports_to_months AS ports (MONTH_START) REFERENCES months,
    contracts_to_customers AS contracts (CUSTOMER_ID) REFERENCES customers,
    contracts_to_offerings AS contracts (OFFERING_ID) REFERENCES offerings,
    contracts_to_months AS contracts (SIGNED_MONTH) REFERENCES months,
    contract_months_to_customers AS contract_months (CUSTOMER_ID) REFERENCES customers,
    contract_months_to_offerings AS contract_months (OFFERING_ID) REFERENCES offerings,
    contract_months_to_months AS contract_months (MONTH_START) REFERENCES months,
    plan_months_to_months AS plan_months (MONTH_START) REFERENCES months,

    golden_records_to_customers AS golden_records (CUSTOMER_ID) REFERENCES customers,
    reachable_audiences_to_customers AS reachable_audiences (CUSTOMER_ID) REFERENCES customers,
    reachable_audiences_to_months AS reachable_audiences (MONTH_START) REFERENCES months,
    audience_months_to_months AS audience_months (MONTH_START) REFERENCES months,

    rival_capture_to_months AS rival_capture (MONTH_START) REFERENCES months,
    rival_exposure_to_customers AS rival_exposure (CUSTOMER_ID) REFERENCES customers,
    rival_exposure_to_months AS rival_exposure (MONTH_START) REFERENCES months
  )
  DIMENSIONS (
    months.month AS months.MONTH_START WITH SYNONYMS ('month start', 'mês') COMMENT = 'First day of the month',
    months.month_label AS months.MONTH_LABEL COMMENT = 'Month as YYYY-MM',
    months.month_name AS months.MONTH_NAME COMMENT = 'Month name in Portuguese (janeiro ... dezembro)',
    months.month_of_year AS months.MONTH_OF_YEAR,
    months.quarter AS months.QUARTER WITH SYNONYMS ('trimestre') COMMENT = 'Quarter as YYYYQn, e.g. 2025Q1',
    months.year AS months.YEAR WITH SYNONYMS ('ano'),
    months.snapshot_date AS months.SNAPSHOT_DATE COMMENT = 'Day of the month-end snapshot: the last day of the month, or the latest data date for the current month',
    months.is_complete_month AS months.IS_COMPLETE COMMENT = 'FALSE for the current, partial month',

    customers.customer_number AS customers.CUSTOMER_NUMBER COMMENT = 'Customer number',
    customers.segment AS customers.SEGMENT WITH SYNONYMS ('customer segment', 'segmento')
      COMMENT = 'Residencial - pacotes fixos, Residencial - móvel pós-pago, Residencial - pré-pago, Empresários em nome individual e micro empresas, Pequenas e médias empresas, Grandes empresas, Setor público',
    customers.segment_code AS customers.SEGMENT_CODE COMMENT = 'RES_BUNDLE, RES_MOBILE, RES_PREPAID, SOHO, SME, CORP or PUB',
    customers.market AS customers.MARKET WITH SYNONYMS ('B2C or B2B', 'consumer or business', 'mercado')
      COMMENT = 'Residencial (consumer, B2C) or Empresarial (business, B2B)',
    customers.sub_segment AS customers.SUB_SEGMENT COMMENT = 'Pacotes convergentes, Móvel pós-pago, Pré-pago, SOHO, PME, Grandes contas or Administração pública',
    customers.is_business_customer AS customers.IS_BUSINESS COMMENT = 'TRUE for business (Empresarial) customers',
    customers.party_type AS customers.PARTY_TYPE COMMENT = 'Pessoa singular (individual) or Organização (company or public body)',
    customers.account_name AS customers.ACCOUNT_NAME WITH SYNONYMS ('company name', 'business account', 'organisation', 'denominação social', 'nome da empresa')
      COMMENT = 'Legal name of an organisation customer (SME, CORP, PUB), e.g. RGC - Cerâmica, Lda.; NULL for individuals, sole traders (SOHO) included',
    customers.brand AS customers.BRAND WITH SYNONYMS ('marca') COMMENT = 'SnowTelco or Floco (the digital brand without minimum terms)',
    customers.value_tier AS customers.VALUE_TIER COMMENT = 'Platina, Ouro, Prata or Bronze',
    customers.customer_status AS customers.STATUS COMMENT = 'Ativo or Cessado, today',
    customers.customer_since AS customers.CUSTOMER_SINCE WITH SYNONYMS ('acquisition date', 'cliente desde'),
    customers.customer_until AS customers.CUSTOMER_UNTIL COMMENT = 'Day the customer left; NULL while active',
    customers.churn_reason AS customers.CHURN_REASON WITH SYNONYMS ('motivo de saída')
      COMMENT = 'Mudança de operador, Inatividade do cartão pré-pago, Aumento de preço, Qualidade de serviço, Mudança de residência, Falecimento do titular or Cessação por incumprimento',
    customers.district AS customers.DISTRICT WITH SYNONYMS ('distrito', 'region of Portugal')
      COMMENT = 'One of the 18 mainland districts (Lisboa, Porto, Braga ...) or Região Autónoma da Madeira / dos Açores',
    customers.region AS customers.REGION COMMENT = 'Continente, Madeira or Açores',
    customers.locality AS customers.LOCALITY WITH SYNONYMS ('localidade', 'town'),
    customers.postal_code_prefix AS customers.POSTAL_CODE_PREFIX COMMENT = 'First four digits of the postal code (CP4)',
    customers.home_h3_r6 AS customers.HOME_H3_R6 WITH SYNONYMS ('hexagon', 'H3 cell')
      COMMENT = 'H3 cell of the customer''s address, resolution 6 (about 36 km2), for maps; no finer location is kept',
    customers.home_h3_r7 AS customers.HOME_H3_R7 COMMENT = 'H3 cell of the customer''s address, resolution 7 (about 5 km2), for maps',
    customers.consent_email_marketing AS customers.CONSENT_EMAIL_MARKETING COMMENT = 'Current RGPD consent to e-mail marketing',
    customers.consent_sms_marketing AS customers.CONSENT_SMS_MARKETING COMMENT = 'Current RGPD consent to SMS marketing',
    customers.consent_phone_marketing AS customers.CONSENT_PHONE_MARKETING COMMENT = 'Current RGPD consent to telephone marketing',
    customers.consent_profiling AS customers.CONSENT_PROFILING COMMENT = 'Current RGPD consent to profiling',

    offerings.offering AS offerings.OFFERING WITH SYNONYMS ('plan', 'tariff', 'tarifário', 'oferta') COMMENT = 'Commercial name, e.g. Snow 4 500, Snow Cartão, Floco 50 GB',
    offerings.offering_code AS offerings.OFFERING_CODE,
    offerings.offering_brand AS offerings.BRAND COMMENT = 'Brand of the offering: SnowTelco or Floco',
    offerings.offering_market AS offerings.MARKET COMMENT = 'Residencial or Empresarial',
    offerings.offer_type AS offerings.OFFER_TYPE COMMENT = '1P, 2P, 3P, 4P, 5P, MOBILE_POSTPAID, MOBILE_PREPAID, MOBILE_POOL, M2M or ADDON',
    offerings.product_family AS offerings.PRODUCT_FAMILY
      COMMENT = 'Pacote multiple play, Internet fixa, Móvel pós-pago, Móvel pré-pago, IoT / M2M or Complemento',
    offerings.play_type AS offerings.PLAY_TYPE COMMENT = '1P to 5P for fixed and bundled offers',
    offerings.bundle_class AS offerings.BUNDLE_CLASS WITH SYNONYMS ('bundle type', 'multiple play class')
      COMMENT = 'ANACOM bundle class: 2P, 3P or 4P/5P; NULL when not a bundle',
    offerings.is_bundle AS offerings.IS_BUNDLE COMMENT = 'TRUE for multiple-play bundles (2P to 5P)',
    offerings.is_convergent AS offerings.IS_CONVERGENT COMMENT = 'TRUE for bundles that include mobile',
    offerings.minimum_term_months AS offerings.MINIMUM_TERM_MONTHS WITH SYNONYMS ('fidelização', 'lock-in') COMMENT = '24 or 0',
    offerings.monthly_price_net_eur AS offerings.MONTHLY_PRICE_NET_EUR COMMENT = 'Latest monthly list price excluding VAT',
    offerings.offering_status AS offerings.STATUS COMMENT = 'Ativo or Descontinuado',

    components.component AS components.COMPONENT COMMENT = 'Component name, e.g. Cartão pré-pago, Internet Fibra 500 Mb',
    components.component_code AS components.COMPONENT_CODE COMMENT = 'e.g. MOBILE_PREPAID, M2M_1GB, FIBRE_500, TV_SAT_100',
    components.access_type AS components.ACCESS_TYPE WITH SYNONYMS ('service type', 'tipo de acesso')
      COMMENT = 'Móvel, Banda larga fixa, Voz fixa, Televisão, Pacote de televisão or Streaming',
    components.access_type_code AS components.ACCESS_TYPE_CODE COMMENT = 'MOBILE, BROADBAND, FIXED_VOICE, TV, TV_PACK or OTT',
    components.access_technology AS components.ACCESS_TECHNOLOGY WITH SYNONYMS ('tecnologia')
      COMMENT = 'FTTH (GPON), ADSL2+, Satélite (DTH), IPTV or Rede móvel',
    components.download_mbps AS components.DOWNLOAD_MBPS COMMENT = 'Contracted download speed of a fixed broadband access',
    components.data_allowance_gb AS components.DATA_ALLOWANCE_GB COMMENT = 'Monthly mobile data allowance; NULL when unlimited',
    components.is_m2m AS components.IS_M2M COMMENT = 'TRUE for IoT / M2M SIM cards',

    customer_months.tenure_band AS customer_months.TENURE_BAND WITH SYNONYMS ('antiguidade')
      COMMENT = 'Tenure on the snapshot date: < 1 ano, 1-2 anos, 2-5 anos, 5-10 anos or 10+ anos',
    subscription_months.disconnect_reason AS subscription_months.DISCONNECT_REASON WITH SYNONYMS ('motivo de cessação')
      COMMENT = 'Why a subscription ended in the month, e.g. Mudança de operador, Alteração de tarifário, Migração para Floco',
    access_months.is_additional_card AS access_months.IS_ADDITIONAL_CARD COMMENT = 'TRUE for extra SIM cards added to a family bundle',
    ports.port_direction AS ports.DIRECTION WITH SYNONYMS ('direction')
      COMMENT = 'Entrada (port-in: number won from another operator) or Saída (port-out: number lost)',
    ports.telephony_type AS ports.TELEPHONY_TYPE WITH SYNONYMS ('mobile or fixed', 'number type', 'tipo de número')
      COMMENT = 'Móvel (mobile number) or Fixo (geographic fixed number)',
    ports.other_operator AS ports.OTHER_OPERATOR WITH SYNONYMS ('donor operator', 'recipient operator', 'competitor', 'operador')
      COMMENT = 'Operator the number came from (port-in) or went to (port-out): MEO, NOS, Vodafone, DIGI, NOWO ...',
    ports.port_date AS ports.PORT_DATE COMMENT = 'Day the number moved',
    ports.port_request_date AS ports.REQUEST_DATE COMMENT = 'Day the portability request was made',
    contracts.contract_number AS contracts.CONTRACT_NUMBER COMMENT = 'CT-2025-25477150000 for a sign-up contract, CT-2026-25477150000-R1 for its first renewal, CTE-2025-055630 for a service contract',
    contracts.contract_kind AS contracts.CONTRACT_KIND WITH SYNONYMS ('contract type', 'tipo de contrato')
      COMMENT = 'Contrato de adesão (a sign-up committing one subscription for 24 months), Refidelização (a renewal for another 24 months accepted from a retention offer), Renovação do contrato (a large company''s or public body''s renewal for another 24 months, signed as a contract), Renovação do período de fidelização (a renewal for another 24 months) or Contrato de prestação de serviços (a business service contract covering a customer''s lines)',
    contracts.is_public_contract AS contracts.IS_PUBLIC_CONTRACT COMMENT = 'TRUE for a service contract SID labels a public contract (contrato público)',
    contracts.contract_status AS contracts.STATUS
      COMMENT = 'At the end of the data: Em vigor (in commitment), Fidelização terminada (commitment ended, the service may go on), Rescindido (ended early) or Terminado (service contract ended)',
    contracts.signed_date AS contracts.SIGNED_DATE WITH SYNONYMS ('contract date', 'data do contrato'),
    contracts.commitment_months AS contracts.COMMITMENT_MONTHS WITH SYNONYMS ('contract term', 'prazo de fidelização')
      COMMENT = 'Commitment or term in months: 24 for every sign-up and renewal; 12, 24 or 36 for service contracts',
    contracts.commitment_end_date AS contracts.COMMITMENT_END_DATE COMMENT = 'First day out of commitment: the start plus the term',
    contracts.contract_end_month AS contracts.COMMITMENT_END_MONTH COMMENT = 'Month the commitment ends; may lie after the end of the data',
    contracts.ended_early_date AS contracts.ENDED_EARLY_DATE COMMENT = 'Day an early-terminated contract (Rescindido) ended',
    contract_months.commitment_kind AS contract_months.CONTRACT_KIND COMMENT = 'Contrato de adesão, Refidelização, Renovação do contrato, Renovação do período de fidelização or Contrato de prestação de serviços, for contracts in commitment',
    contract_months.commitment_is_public AS contract_months.IS_PUBLIC_CONTRACT COMMENT = 'TRUE for public service contracts, for contracts in commitment',
    contract_months.commitment_term_months AS contract_months.COMMITMENT_MONTHS COMMENT = 'Term in months (12, 24 or 36), for contracts in commitment',
    contract_months.commitment_end_month AS contract_months.COMMITMENT_END_MONTH WITH SYNONYMS ('renewal month', 'mês de fim de fidelização')
      COMMENT = 'Month the commitment ends, often after the end of the data: with one month-end snapshot, the renewals coming up month by month',
    contract_months.commitment_end_label AS TO_VARCHAR(contract_months.COMMITMENT_END_MONTH, 'YYYY-MM')
      COMMENT = 'Month the commitment ends, as YYYY-MM',
    contract_months.renewal_band AS contract_months.RENEWAL_BAND WITH SYNONYMS ('commitment left', 'tempo de fidelização restante')
      COMMENT = 'Commitment left at the month end: Até 3 meses, 3 a 6 meses, 6 a 12 meses or Mais de 12 meses',

    golden_records.name_status AS golden_records.NAME_STATUS COMMENT = 'Certo or Corrigido (the record carries a fix to approve)',
    golden_records.email_status AS golden_records.EMAIL_STATUS COMMENT = 'Certo, Corrigido or Em falta',
    golden_records.mobile_status AS golden_records.MOBILE_STATUS COMMENT = 'Certo, A confirmar (recycled: own line proposed), Inválido or Em falta',
    golden_records.address_status AS golden_records.ADDRESS_STATUS COMMENT = 'Certo, Corrigido (from the CTT postcode file) or A confirmar',
    golden_records.tax_id_status AS golden_records.TAX_ID_STATUS COMMENT = 'Certo or A confirmar (check digit wrong)',
    golden_records.record_defects AS golden_records.DEFECTS COMMENT = 'What was found on the record, the rules'' names joined',
    golden_records.is_clean_record AS golden_records.IS_CLEAN COMMENT = 'No findings on the record (leftovers of the migration aside)',
    reachable_audiences.audience_channel AS reachable_audiences.CHANNEL WITH SYNONYMS ('channel', 'canal') COMMENT = 'E-mail, SMS or Chamada (phone call)',
    reachable_audiences.audience_contact_status AS reachable_audiences.CONTACT_STATUS COMMENT = 'The contact''s status in the golden record',
    audience_months.audience_month_channel AS audience_months.CHANNEL COMMENT = 'E-mail, SMS or Chamada',
    audience_months.audience_segment AS audience_months.SEGMENT COMMENT = 'Segment',
    audience_months.audience_brand AS audience_months.BRAND COMMENT = 'Brand',

    rival_capture.rival AS rival_capture.RIVAL WITH SYNONYMS ('rival', 'competitor', 'operador') COMMENT = 'Operator that took the number: MEO, NOS, Vodafone, DIGI, Lycamobile or NOWO',
    rival_capture.capture_telephony_type AS rival_capture.TELEPHONY_TYPE COMMENT = 'Móvel or Fixo',
    rival_capture.capture_segment_code AS rival_capture.SEGMENT_CODE COMMENT = 'Segment of the customer who left',
    rival_capture.capture_brand AS rival_capture.BRAND COMMENT = 'Brand of the customer who left',
    digi_rule_check.rule_segment_code AS digi_rule_check.SEGMENT_CODE,
    digi_rule_check.rule_brand AS digi_rule_check.BRAND,
    rival_exposure.exposure_decile AS rival_exposure.EXPOSURE_DECILE COMMENT = 'Decile of the chance of leaving to DIGI: 10 the most exposed',
    rival_exposure.rival_action AS rival_exposure.ACTION COMMENT = 'Oferta de retenção, Contacto de retenção or Nenhuma',
    rival_exposure.digi_offer AS rival_exposure.DIGI_OFFER COMMENT = 'DIGI''s cheapest offer comparable with the customer''s dearest subscription',
    digi_match.match_scenario AS digi_match.SCENARIO COMMENT = 'Todos, Os 10% mais expostos or Os 1% mais expostos',
    digi_match.match_scenario_order AS digi_match.SCENARIO_ORDER
  )
  METRICS (
    customer_months.active_customers NON ADDITIVE BY (months.month) AS COUNT_IF(customer_months.IS_ACTIVE_AT_END)
      WITH SYNONYMS ('customers', 'customer base', 'clientes ativos', 'número de clientes')
      COMMENT = 'Customers at the end of the period (last month-end snapshot in it)',
    customer_months.customers_at_start NON ADDITIVE BY (months.month DESC) AS COUNT_IF(customer_months.IS_ACTIVE_AT_START)
      WITH SYNONYMS ('opening customer base', 'clientes no início')
      COMMENT = 'Customers at the start of the period',
    customer_months.customers_acquired AS COUNT_IF(customer_months.IS_ACQUIRED)
      WITH SYNONYMS ('new customers', 'acquisitions', 'novos clientes', 'angariações')
      COMMENT = 'Customers who joined during the period',
    customer_months.customers_churned AS COUNT_IF(customer_months.IS_CHURNED)
      WITH SYNONYMS ('lost customers', 'churners', 'clientes perdidos')
      COMMENT = 'Customers who left during the period',

    subscription_months.active_subscriptions NON ADDITIVE BY (months.month) AS COUNT_IF(subscription_months.IS_ACTIVE_AT_END)
      WITH SYNONYMS ('subscription base', 'subscribers', 'subscrições ativas')
      COMMENT = 'Subscriptions at the end of the period',
    subscription_months.subscriptions_at_start NON ADDITIVE BY (months.month DESC) AS COUNT_IF(subscription_months.IS_ACTIVE_AT_START)
      COMMENT = 'Subscriptions at the start of the period',
    subscription_months.active_bundle_subscriptions NON ADDITIVE BY (months.month)
      AS COUNT_IF(subscription_months.IS_ACTIVE_AT_END AND subscription_months.IS_BUNDLE)
      WITH SYNONYMS ('bundle subscribers', 'multiple play subscribers', 'pacotes ativos')
      COMMENT = 'Multiple-play bundle subscriptions (2P to 5P) at the end of the period',
    subscription_months.subscription_gross_adds AS COUNT_IF(subscription_months.IS_GROSS_ADD)
      WITH SYNONYMS ('new subscriptions', 'gross additions', 'adesões')
      COMMENT = 'Subscriptions started during the period, including plan changes',
    subscription_months.subscription_disconnects AS COUNT_IF(subscription_months.IS_DISCONNECT)
      WITH SYNONYMS ('cancellations', 'deactivations', 'cessações')
      COMMENT = 'Subscriptions ended during the period, including plan changes and moves to Floco',
    subscription_months.subscription_migrations AS COUNT_IF(subscription_months.IS_MIGRATION)
      WITH SYNONYMS ('plan changes', 'tariff migrations', 'alterações de tarifário')
      COMMENT = 'Subscriptions ended by a plan change or a move to Floco (the customer stays)',

    access_months.active_accesses NON ADDITIVE BY (months.month) AS COUNT_IF(access_months.IS_ACTIVE_AT_END)
      WITH SYNONYMS ('lines', 'acessos', 'linhas ativas')
      COMMENT = 'Accesses of every type at the end of the period',
    access_months.active_mobile_sims NON ADDITIVE BY (months.month)
      AS COUNT_IF(access_months.IS_ACTIVE_AT_END AND access_months.ACCESS_TYPE_CODE = 'MOBILE' AND NOT access_months.IS_M2M)
      WITH SYNONYMS ('mobile lines', 'SIM cards', 'mobile subscribers', 'cartões SIM', 'acessos móveis')
      COMMENT = 'Mobile SIM cards at the end of the period, prepaid and postpaid, excluding M2M',
    access_months.active_prepaid_sims NON ADDITIVE BY (months.month)
      AS COUNT_IF(access_months.IS_ACTIVE_AT_END AND access_months.IS_PREPAID)
      WITH SYNONYMS ('prepaid lines', 'pré-pagos')
      COMMENT = 'Prepaid SIM cards at the end of the period',
    access_months.active_business_sims NON ADDITIVE BY (months.month)
      AS COUNT_IF(access_months.IS_ACTIVE_AT_END AND access_months.ACCESS_TYPE_CODE = 'MOBILE' AND NOT access_months.IS_M2M AND access_months.IS_BUSINESS)
      WITH SYNONYMS ('business SIMs', 'SIMs empresariais')
      COMMENT = 'Mobile SIM cards of business customers at the end of the period, excluding M2M',
    access_months.active_m2m_sims NON ADDITIVE BY (months.month)
      AS COUNT_IF(access_months.IS_ACTIVE_AT_END AND access_months.IS_M2M)
      WITH SYNONYMS ('IoT SIMs', 'M2M lines', 'cartões M2M')
      COMMENT = 'IoT / M2M SIM cards at the end of the period',
    access_months.active_fixed_broadband NON ADDITIVE BY (months.month)
      AS COUNT_IF(access_months.IS_ACTIVE_AT_END AND access_months.ACCESS_TYPE_CODE = 'BROADBAND')
      WITH SYNONYMS ('broadband homes', 'fixed internet', 'banda larga fixa')
      COMMENT = 'Fixed broadband accesses (fibre and ADSL) at the end of the period',
    access_months.active_pay_tv NON ADDITIVE BY (months.month)
      AS COUNT_IF(access_months.IS_ACTIVE_AT_END AND access_months.ACCESS_TYPE_CODE = 'TV')
      WITH SYNONYMS ('TV subscribers', 'televisão paga')
      COMMENT = 'Pay-TV services (IPTV and satellite) at the end of the period, excluding premium channel packs',
    access_months.active_fixed_voice NON ADDITIVE BY (months.month)
      AS COUNT_IF(access_months.IS_ACTIVE_AT_END AND access_months.ACCESS_TYPE_CODE = 'FIXED_VOICE')
      WITH SYNONYMS ('fixed telephone lines', 'telefone fixo')
      COMMENT = 'Fixed voice lines at the end of the period',
    access_months.access_gross_adds AS COUNT_IF(access_months.IS_GROSS_ADD)
      COMMENT = 'Accesses activated during the period',
    access_months.access_disconnects AS COUNT_IF(access_months.IS_DISCONNECT)
      COMMENT = 'Accesses deactivated during the period',

    ports.port_ins AS COUNT_IF(ports.DIRECTION = 'Entrada')
      WITH SYNONYMS ('ported in numbers', 'portabilidades de entrada', 'números ganhos')
      COMMENT = 'Numbers ported in from other operators during the period, mobile and fixed',
    ports.port_outs AS COUNT_IF(ports.DIRECTION = 'Saída')
      WITH SYNONYMS ('ported out numbers', 'portabilidades de saída', 'números perdidos')
      COMMENT = 'Numbers ported out to other operators during the period, mobile and fixed',
    ports.mobile_port_ins AS COUNT_IF(ports.DIRECTION = 'Entrada' AND ports.TELEPHONY_TYPE = 'Móvel')
      WITH SYNONYMS ('mobile numbers ported in') COMMENT = 'Mobile numbers ported in during the period',
    ports.mobile_port_outs AS COUNT_IF(ports.DIRECTION = 'Saída' AND ports.TELEPHONY_TYPE = 'Móvel')
      WITH SYNONYMS ('mobile numbers ported out') COMMENT = 'Mobile numbers ported out during the period',
    ports.fixed_port_ins AS COUNT_IF(ports.DIRECTION = 'Entrada' AND ports.TELEPHONY_TYPE = 'Fixo')
      WITH SYNONYMS ('fixed numbers ported in', 'geographic numbers ported in') COMMENT = 'Fixed (geographic) numbers ported in during the period',
    ports.fixed_port_outs AS COUNT_IF(ports.DIRECTION = 'Saída' AND ports.TELEPHONY_TYPE = 'Fixo')
      WITH SYNONYMS ('fixed numbers ported out', 'geographic numbers ported out') COMMENT = 'Fixed (geographic) numbers ported out during the period',

    contracts.contracts_signed AS COUNT(contracts.CONTRACT_ID)
      WITH SYNONYMS ('new contracts', 'contratos celebrados') COMMENT = 'Contracts signed in the period',
    contracts.service_contract_lines AS SUM(contracts.LINES) COMMENT = 'Lines covered by the service contracts signed in the period',
    contracts.service_contract_monthly_fees AS SUM(contracts.MONTHLY_FEE_EUR)
      COMMENT = 'Monthly fees of the service contracts signed in the period, EUR excluding VAT',
    contract_months.contracts_in_commitment NON ADDITIVE BY (months.month) AS COUNT_IF(contract_months.IS_IN_COMMITMENT_AT_END)
      WITH SYNONYMS ('contracts in force', 'contratos em vigor', 'contratos em fidelização') COMMENT = 'Contracts in commitment at the end of the period',
    contract_months.contracts_in_commitment_at_start NON ADDITIVE BY (months.month DESC) AS COUNT_IF(contract_months.IS_IN_COMMITMENT_AT_START)
      COMMENT = 'Contracts in commitment at the start of the period',
    contract_months.commitments_ending_3m NON ADDITIVE BY (months.month)
      AS COUNT_IF(contract_months.IS_IN_COMMITMENT_AT_END AND contract_months.RENEWAL_BAND = 'Até 3 meses')
      WITH SYNONYMS ('renewals due', 'renovações nos próximos 3 meses') COMMENT = 'Contracts in commitment at the end of the period whose commitment ends within 3 months',
    contract_months.commitments_ended AS COUNT_IF(contract_months.IS_COMMITMENT_ENDED)
      WITH SYNONYMS ('out of contract', 'fins de fidelização') COMMENT = 'Contracts that reached the end of their commitment in the period',
    contract_months.early_terminations AS COUNT_IF(contract_months.IS_ENDED_EARLY)
      WITH SYNONYMS ('contracts ended early', 'rescisões') COMMENT = 'Contracts ended before the end of their commitment in the period (Rescindido)',

    customer_churn_rate AS customer_months.customers_churned / NULLIF(customer_months.customers_at_start, 0)
      WITH SYNONYMS ('churn rate', 'taxa de churn', 'taxa de abandono')
      COMMENT = 'Customers who left in the period over customers at its start, as a decimal; group by month for monthly churn',
    customer_net_adds AS customer_months.customers_acquired - customer_months.customers_churned
      WITH SYNONYMS ('net additions', 'saldo de clientes')
      COMMENT = 'Customers acquired minus customers lost in the period',
    subscription_churn_rate AS (subscription_months.subscription_disconnects - subscription_months.subscription_migrations)
                               / NULLIF(subscription_months.subscriptions_at_start, 0)
      COMMENT = 'Subscriptions ended in the period, excluding plan changes and moves to Floco, over subscriptions at its start, as a decimal',
    subscription_net_adds AS subscription_months.subscription_gross_adds - subscription_months.subscription_disconnects
      COMMENT = 'Subscriptions started minus subscriptions ended in the period',
    prepaid_share_of_sims AS access_months.active_prepaid_sims / NULLIF(access_months.active_mobile_sims, 0)
      WITH SYNONYMS ('prepaid share', 'peso do pré-pago')
      COMMENT = 'Prepaid SIMs over mobile SIMs (excluding M2M) at the end of the period, as a decimal',
    business_share_of_sims AS access_months.active_business_sims / NULLIF(access_months.active_mobile_sims, 0)
      COMMENT = 'Business SIMs over mobile SIMs (excluding M2M) at the end of the period, as a decimal',
    m2m_share_of_mobile AS access_months.active_m2m_sims / NULLIF(access_months.active_mobile_sims + access_months.active_m2m_sims, 0)
      COMMENT = 'M2M SIMs over all mobile SIMs at the end of the period, as a decimal',
    net_port_ins AS ports.port_ins - ports.port_outs
      WITH SYNONYMS ('portability balance', 'saldo de portabilidade')
      COMMENT = 'Numbers ported in minus numbers ported out in the period, mobile and fixed (filter ports.telephony_type for one of them)',
    port_in_to_out_ratio AS ports.mobile_port_ins / NULLIF(ports.mobile_port_outs, 0)
      COMMENT = 'Mobile numbers ported in per mobile number ported out in the period',
    fixed_port_in_to_out_ratio AS ports.fixed_port_ins / NULLIF(ports.fixed_port_outs, 0)
      COMMENT = 'Fixed numbers ported in per fixed number ported out in the period',
    early_termination_rate AS contract_months.early_terminations / NULLIF(contract_months.contracts_in_commitment_at_start, 0)
      COMMENT = 'Contracts ended early in the period over contracts in commitment at its start, as a decimal',
    subscriptions_per_customer AS subscription_months.active_subscriptions / NULLIF(customer_months.active_customers, 0)
      WITH SYNONYMS ('products per household', 'produtos por cliente') COMMENT = 'Subscriptions per customer at the end of the period',
    accesses_per_customer AS access_months.active_accesses / NULLIF(customer_months.active_customers, 0)
      WITH SYNONYMS ('services per customer', 'serviços por cliente') COMMENT = 'Accesses (SIMs, broadband, TV, voice lines, TV packs) per customer at the end of the period',
    plan_months.active_customers_plan NON ADDITIVE BY (months.month) AS SUM(plan_months.ACTIVE_CUSTOMERS_TARGET)
      WITH SYNONYMS ('customer target') COMMENT = 'The annual plan''s target for customers at the end of the period: compare with active_customers',
    plan_months.customers_acquired_plan AS SUM(plan_months.CUSTOMERS_ACQUIRED_TARGET)
      COMMENT = 'The annual plan''s target for new customers in the period: compare with customers_acquired',
    plan_months.customers_churned_plan AS SUM(plan_months.CUSTOMERS_CHURNED_TARGET)
      COMMENT = 'The annual plan''s ceiling for customers lost in the period: compare with customers_churned',
    plan_months.active_mobile_sims_plan NON ADDITIVE BY (months.month) AS SUM(plan_months.MOBILE_SIMS_TARGET)
      COMMENT = 'The annual plan''s target for mobile SIM cards (excluding M2M) at the end of the period: compare with active_mobile_sims',
    plan_months.active_fixed_broadband_plan NON ADDITIVE BY (months.month) AS SUM(plan_months.FIXED_BROADBAND_TARGET)
      COMMENT = 'The annual plan''s target for fixed broadband accesses at the end of the period: compare with active_fixed_broadband',

    golden_records.golden_customers AS COUNT(golden_records.CUSTOMER_ID) COMMENT = 'Customers with a golden record (active and ceased: filter customers.customer_status)',
    golden_records.customers_with_findings AS COUNT_IF(NOT golden_records.IS_CLEAN) COMMENT = 'Customers with a data-quality finding on their record',
    golden_records.share_with_findings AS COUNT_IF(NOT golden_records.IS_CLEAN) / NULLIF(COUNT(golden_records.CUSTOMER_ID), 0) COMMENT = 'Their share (a decimal)',
    golden_records.fixes_to_approve AS SUM(golden_records.FIXES_TO_APPROVE) COMMENT = 'Findings with a fix a data steward approves',
    golden_records.fixes_to_confirm AS SUM(golden_records.TO_CONFIRM) COMMENT = 'Findings only the customer can resolve',
    golden_records.copies_to_merge AS SUM(golden_records.COPIES) COMMENT = 'Copies of customers to merge',
    reachable_audiences.audience_consented AS COUNT_IF(reachable_audiences.HAS_CONSENT) COMMENT = 'Customers consenting to marketing on the channel',
    reachable_audiences.audience_reached AS COUNT_IF(reachable_audiences.REACHES_AS_RECORDED) COMMENT = 'Consenting, and the contact as recorded reaches them',
    reachable_audiences.audience_reached_after_fix AS COUNT_IF(reachable_audiences.REACHES_AFTER_FIX) COMMENT = 'Consenting, and the golden record''s contact reaches them once fixed',
    audience_months.monthly_consented AS SUM(audience_months.CONSENTED) COMMENT = 'Consenting to marketing on the channel in the month',
    audience_months.monthly_reached AS SUM(audience_months.REACHED_AS_RECORDED) COMMENT = 'Reached as recorded in the month',
    audience_months.monthly_reached_after_fix AS SUM(audience_months.REACHED_AFTER_FIX) COMMENT = 'Reached once the stewards'' fixes are made',

    rival_capture.ports_out AS SUM(rival_capture.PORTS) COMMENT = 'Numbers ported out',
    rival_capture.digi_capture_share AS SUM(IFF(rival_capture.RIVAL = 'DIGI', rival_capture.PORTS, 0)) / NULLIF(SUM(rival_capture.PORTS), 0) COMMENT = 'DIGI''s share of them (a decimal)',
    digi_rule_check.digi_measured_share AS SUM(digi_rule_check.DIGI_PORTS) / NULLIF(SUM(digi_rule_check.PORTS), 0) COMMENT = 'DIGI''s measured share of the mobile numbers ported out since its launch',
    digi_rule_check.digi_rule_share AS SUM(digi_rule_check.RULE_SHARE * digi_rule_check.PORTS) / NULLIF(SUM(digi_rule_check.PORTS), 0) COMMENT = 'The share the generator''s rule gives the same lines',
    rival_exposure.exposed_customers AS COUNT(rival_exposure.CUSTOMER_ID) COMMENT = 'Profiled active customers',
    rival_exposure.expected_digi_leavers_year AS SUM(rival_exposure.DIGI_PROBABILITY_YEAR) COMMENT = 'Customers expected to leave to DIGI within a year',
    rival_exposure.digi_revenue_at_risk AS SUM(rival_exposure.REVENUE_AT_RISK_EUR_YEAR) COMMENT = 'Revenue a year expected to be lost to DIGI, EUR',
    rival_exposure.retention_targets AS COUNT_IF(rival_exposure.ACTION <> 'Nenhuma') COMMENT = 'Customers with a retention action proposed',
    digi_match.match_customers AS SUM(digi_match.CUSTOMERS) COMMENT = 'Customers the match is offered to',
    digi_match.match_cost_year AS SUM(digi_match.MATCH_COST_EUR_YEAR) COMMENT = 'What matching DIGI''s price takes off their bills a year, EUR',
    digi_match.match_revenue_at_risk AS SUM(digi_match.REVENUE_AT_RISK_EUR_YEAR) COMMENT = 'The most it could protect, EUR a year',
    digi_match.match_break_even_share AS SUM(digi_match.MATCH_COST_EUR_YEAR) / NULLIF(SUM(digi_match.REVENUE_AT_RISK_EUR_YEAR), 0) COMMENT = 'Share of the would-be leavers it would have to keep to pay for itself; above 1, it cannot'
  )
  COMMENT = 'SnowTelco customer base on a SID-compliant model: customers, subscriptions, accesses (mobile SIMs, fixed broadband, TV, fixed voice) and number portability, as month-end snapshots and monthly flows.'
  AI_SQL_GENERATION 'Competitive churn (rival_capture, digi_rule_check, rival_exposure, digi_match): rival_capture counts the numbers our leavers ported out by the rival that took them; DIGI launched on 4 November 2024 and takes residential leavers only. digi_rule_check compares DIGI''s measured share with the rule the data was built with: quote it as a check, not as a driver. rival_exposure and digi_match describe the end of the data (do not filter them by an earlier month); query digi_match one scenario at a time, ordered by match_scenario_order. Which leavers DIGI takes depends on the customer''s segment and brand, not on the price gap, so the data cannot say how many a price match would keep: say so, and quote match_break_even_share. Golden record and audiences (golden_records, reachable_audiences, audience_months): golden_records is one row per customer, active or ceased (filter customers.customer_status = ''Ativo'' for today''s base), built from the data-quality findings of SV_DATA_OFFICE. A fix is a proposal a data steward approves through a TMF701 process: SID is not changed. reachable_audiences holds the latest month only; audience counts are customers, never summed over channels. When masking is on, roles without SID_PII_READER see only the consenting rows of reachable_audiences. Customer, subscription and access counts are month-end snapshots. Use the active_* metrics: they already take the last month of each period, so never sum a snapshot over months. The *_at_start metrics give the base at the start of the period. Acquisitions, churn, gross adds, disconnects and ports are flows that add up over months. Group by months.quarter (2025Q1) or months.year for quarters and years. Mobile SIM metrics exclude M2M unless the question asks for M2M or IoT. Customer churn counts customers who left SnowTelco; subscription churn excludes plan changes and moves to Floco. Ports cover mobile and fixed (geographic) numbers: port_ins and port_outs count both, so use mobile_port_ins / mobile_port_outs (or fixed_*) or filter ports.telephony_type when the question is about one of them. Text values are in Portuguese, e.g. segment ''Residencial - pré-pago'', market ''Residencial'' or ''Empresarial'', port direction ''Entrada'' or ''Saída'', telephony type ''Móvel'' or ''Fixo''. The latest month is partial when months.is_complete_month is FALSE. Contracts: contracts_signed counts contracts by the month signed. contracts_in_commitment and commitments_ending_3m are month-end snapshots like active_*; for the renewals coming up, query contracts_in_commitment by contract_months.commitment_end_month for one month (e.g. WHERE months.month = the latest complete month). Every sign-up contract (Contrato de adesão) has a 24-month commitment and commits one subscription, and each renewal of that commitment (Refidelização when accepted from a retention offer, otherwise Renovação do período de fidelização) is a contract of its own for another 24 months; a service contract (Contrato de prestação de serviços) covers a business customer''s lines for 12, 24 or 36 months. customers.account_name is the legal name of an organisation customer; individuals and sole traders have none. Return shares and rates as decimals. The *_plan metrics are the annual plan''s targets (from January 2025; earlier months have no plan): active_customers_plan, active_mobile_sims_plan and active_fixed_broadband_plan are month-end positions like the counts they pair with, customers_acquired_plan and customers_churned_plan add up over months; compare each with its actual metric for the same period.'
  AI_QUESTION_CATEGORIZATION 'This view also covers competitive churn: which rival takes our leavers, each customer''s exposure to DIGI, and what matching DIGI''s price would cost against what it could protect. This view also covers the golden record (each customer''s best name, e-mail and mobile, the fixes to approve and what to confirm with the customer) and who each marketing channel reaches with consent and a working contact. The rules behind the findings and how they score are in SV_DATA_OFFICE. This view covers customers, subscriptions, accesses (mobile SIMs, fixed broadband, TV, fixed voice), mobile and fixed number portability, and contracts with their commitment and renewals. It has no revenue, ARPU, billing, usage, network or ticket data: say so for those questions, and point revenue and ARPU questions to SV_REVENUE. Orders (sign-ups, add-ons, plan changes, cancellations) by sales channel and seller, their lead times, and installations are in SV_DELIVERY. The customers'' consents at each past month end, every consent change and the fraud cases are in SV_RISK. Revenue per account, lifetime value, bill payments, dunning and write-offs are in SV_REVENUE; marketing campaigns and the Snow Pontos loyalty programme in SV_SALES; dealers, their commissions and the partner settlements in SV_PARTNERS.'
  AI_VERIFIED_QUERIES (
    vq_rival_capture AS (
      QUESTION 'Which rivals take our mobile leavers since DIGI launched?'
      VERIFIED_AT 1797724800
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE METRICS rival_capture.ports_out DIMENSIONS rival_capture.rival WHERE rival_capture.capture_telephony_type = ''Móvel'' AND months.month >= ''2024-11-01'') ORDER BY ports_out DESC'
    ),
    vq_digi_match AS (
      QUESTION 'Would matching DIGI''s prices pay for itself?'
      VERIFIED_AT 1797724800
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE METRICS digi_match.match_customers, digi_match.match_cost_year, digi_match.match_revenue_at_risk, digi_match.match_break_even_share DIMENSIONS digi_match.match_scenario, digi_match.match_scenario_order) ORDER BY match_scenario_order'
    ),
    vq_reachable_audience AS (
      QUESTION 'How many customers can each marketing channel reach today, and how many more once the data is fixed?'
      VERIFIED_AT 1797724800
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE METRICS reachable_audiences.audience_consented, reachable_audiences.audience_reached, reachable_audiences.audience_reached_after_fix DIMENSIONS reachable_audiences.audience_channel) ORDER BY audience_channel'
    ),
    vq_golden_record AS (
      QUESTION 'What share of our active customers has a data-quality problem on their record, by segment?'
      VERIFIED_AT 1797724800
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE METRICS golden_records.golden_customers, golden_records.customers_with_findings, golden_records.share_with_findings, golden_records.fixes_to_approve, golden_records.fixes_to_confirm DIMENSIONS customers.segment WHERE customers.customer_status = ''Ativo'') ORDER BY share_with_findings DESC'
    ),
    vq_mobile_base_by_quarter AS (
      QUESTION 'How many mobile, prepaid and M2M SIMs did we have at the end of each quarter, and what was the prepaid share?'
      VERIFIED_AT 1795651200
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE METRICS active_mobile_sims, active_prepaid_sims, active_m2m_sims, prepaid_share_of_sims DIMENSIONS months.quarter) ORDER BY quarter'
    ),
    vq_churn_by_segment AS (
      QUESTION 'What is the monthly customer churn rate by segment?'
      VERIFIED_AT 1795651200
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE METRICS customer_churn_rate, customers_churned, customers_at_start DIMENSIONS months.month_label, customers.segment) ORDER BY month_label, segment'
    ),
    vq_port_outs_by_operator AS (
      QUESTION 'Which operators do our ported-out numbers go to, month by month?'
      VERIFIED_AT 1795651200
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE METRICS port_outs DIMENSIONS months.month_label, ports.other_operator WHERE ports.port_direction = ''Saída'') ORDER BY month_label, port_outs DESC'
    ),
    vq_bundle_mix_by_quarter AS (
      QUESTION 'How many 2P, 3P and 4P/5P bundle subscriptions did we have at the end of each quarter?'
      VERIFIED_AT 1795651200
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE METRICS active_bundle_subscriptions DIMENSIONS months.quarter, offerings.bundle_class WHERE offerings.bundle_class IS NOT NULL) ORDER BY quarter, bundle_class'
    ),
    vq_customers_by_district AS (
      QUESTION 'How many customers do we have in each district today?'
      VERIFIED_AT 1795651200
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE METRICS active_customers DIMENSIONS customers.district) ORDER BY active_customers DESC'
    ),
    vq_floco_growth AS (
      QUESTION 'How is the Floco brand growing month by month?'
      VERIFIED_AT 1795651200
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE METRICS active_customers, customers_acquired, customers_churned, customer_net_adds DIMENSIONS months.month_label WHERE customers.brand = ''Floco'') ORDER BY month_label'
    ),
    vq_renewals_coming_up AS (
      QUESTION 'How many contracts come out of commitment in each of the twelve months after October 2026?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE METRICS contracts_in_commitment DIMENSIONS contract_months.commitment_end_month, contract_months.commitment_kind WHERE months.month = ''2026-10-01'' AND contract_months.commitment_end_month BETWEEN ''2026-11-01'' AND ''2027-10-01'') ORDER BY commitment_end_month, commitment_kind'
    ),
    vq_contracts_in_commitment_by_segment AS (
      QUESTION 'How many contracts were in commitment at the end of each quarter, by segment, and how many ended early?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE METRICS contracts_in_commitment, early_terminations DIMENSIONS months.quarter, customers.segment) ORDER BY quarter, segment'
    ),
    vq_products_per_customer AS (
      QUESTION 'How many subscriptions and services does a customer hold on average, by segment, at the end of October 2026?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE METRICS subscriptions_per_customer, accesses_per_customer, active_customers DIMENSIONS customers.segment WHERE months.month = ''2026-10-01'') ORDER BY segment'
    )
  )
  WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER')
  COPY GRANTS;
