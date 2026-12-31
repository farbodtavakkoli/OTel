-- =============================================================================
-- Semantic layer: conformed dimensions, shared by every semantic view
-- One row per SID entity. The names, codes and classifications that SID keeps on
-- related classes (specifications, market segments, party roles, addresses, privacy
-- profiles) are resolved into columns here, once.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- BUILD_INFO: when the layer was built and from which SID load. 90_checks.sql fails
-- the build when SID changed while it ran (a data load running at the same time).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.BUILD_INFO (
    STARTED_AT     TIMESTAMP_LTZ NOT NULL COMMENT 'When this build of the semantic layer started',
    SID_LOAD_BATCH VARCHAR       COMMENT 'Latest load batch (_LOAD_BATCH_ID) of the SID customers the layer was built from',
    SID_LOADED_AT  TIMESTAMP_NTZ COMMENT 'Latest _LOADED_AT across the SID classes the layer reads',
    SID_CUSTOMERS  NUMBER(38,0)  COMMENT 'SID customers when the build started'
) COMMENT = 'The SID load the semantic layer was built from'
AS
SELECT CURRENT_TIMESTAMP(),
       (SELECT MAX(_LOAD_BATCH_ID) FROM SID_CORE.CUSTOMER.CUSTOMER),
       GREATEST((SELECT MAX(_LOADED_AT) FROM SID_CORE.CUSTOMER.CUSTOMER), (SELECT MAX(_LOADED_AT) FROM SID_CORE.CUSTOMER.PRODUCT_OFFERING_INSTANCE),
                (SELECT MAX(_LOADED_AT) FROM SID_CORE.PRODUCT.PRODUCT), (SELECT MAX(_LOADED_AT) FROM SID_CORE.COMMON.APPLIED_CUSTOMER_BILLING_RATE),
                (SELECT MAX(_LOADED_AT) FROM SID_CORE.ENGAGED_PARTY.PARTY_PAYMENT)),
       (SELECT COUNT(*) FROM SID_CORE.CUSTOMER.CUSTOMER);

SELECT IFF(COALESCE(SID_CUSTOMERS, 0) = 0,
           'CHECK FAILED (semantic build): SID_CORE has no customers: load SID before building the semantic layer, or wait for the running load',
           'OK (semantic build): building from SID load ' || COALESCE(SID_LOAD_BATCH, 'n/a') || ', ' || SID_CUSTOMERS || ' customers')
FROM SID_ANALYTICS.SEMANTIC.BUILD_INFO;

-- -----------------------------------------------------------------------------
-- DIM_MONTH: the reporting calendar, from the first monthly bill run (where the
-- operational history in SID starts) to the month of the latest subscription event.
-- Month-end snapshots are taken on SNAPSHOT_DATE: the last day of the month, or the
-- latest data date for the current month.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DIM_MONTH (
    MONTH_START   DATE        NOT NULL COMMENT 'First day of the month',
    MONTH_END     DATE        NOT NULL COMMENT 'Last day of the month',
    SNAPSHOT_DATE DATE        NOT NULL COMMENT 'Day of the month-end snapshot: MONTH_END, or the latest data date for the current month',
    MONTH_LABEL   VARCHAR     NOT NULL COMMENT 'Month as YYYY-MM',
    MONTH_NAME    VARCHAR     NOT NULL COMMENT 'Month name in Portuguese',
    MONTH_OF_YEAR NUMBER(2,0) NOT NULL,
    QUARTER       VARCHAR     NOT NULL COMMENT 'Quarter as YYYYQn (2025Q1), the labels ANACOM statistics use',
    YEAR          NUMBER(4,0) NOT NULL,
    IS_COMPLETE   BOOLEAN     NOT NULL COMMENT 'TRUE when the data covers the whole month',
    CONSTRAINT PK_DIM_MONTH PRIMARY KEY (MONTH_START) RELY
) COMMENT = 'Reporting months of the SID semantic layer, with quarter and year'
AS
WITH bounds AS (
    SELECT (SELECT DATE_TRUNC(month, MIN(CHARGE_DATE))::DATE FROM SID_CORE.ENGAGED_PARTY.PARTY_BILLING_CYCLE) AS FIRST_MONTH,
           (SELECT MAX(GREATEST(VALID_FOR_START_DATE_TIME, COALESCE(VALID_FOR_END_DATE_TIME, VALID_FOR_START_DATE_TIME)))::DATE
            FROM SID_CORE.CUSTOMER.PRODUCT_OFFERING_INSTANCE) AS DATA_END
), m AS (
    SELECT DATEADD(month, g.N, b.FIRST_MONTH) AS MONTH_START, b.DATA_END
    FROM bounds b, (SELECT ROW_NUMBER() OVER (ORDER BY SEQ4()) - 1 AS N FROM TABLE(GENERATOR(ROWCOUNT => 600))) g
    WHERE DATEADD(month, g.N, b.FIRST_MONTH) <= b.DATA_END
)
SELECT MONTH_START, LAST_DAY(MONTH_START), LEAST(LAST_DAY(MONTH_START), DATA_END), TO_VARCHAR(MONTH_START, 'YYYY-MM'),
       DECODE(MONTH(MONTH_START), 1, 'janeiro', 2, 'fevereiro', 3, 'março', 4, 'abril', 5, 'maio', 6, 'junho', 7, 'julho',
              8, 'agosto', 9, 'setembro', 10, 'outubro', 11, 'novembro', 'dezembro'),
       MONTH(MONTH_START), YEAR(MONTH_START) || 'Q' || QUARTER(MONTH_START), YEAR(MONTH_START), LAST_DAY(MONTH_START) <= DATA_END
FROM m
ORDER BY MONTH_START;

-- -----------------------------------------------------------------------------
-- DIM_CUSTOMER: one row per Customer (a PartyRole). The segment is the customer
-- role's PartyRoleSpecification, the market and sub-segment its MarketSegment (same
-- segment code), the account name an organisation's legal name (OrganizationName
-- 'Denominação social'), the address the party's postal ContactMedium, and consent the open
-- PartyPrivacyProfile value for each RGPD purpose.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER (
    CUSTOMER_ID             NUMBER(38,0) NOT NULL COMMENT 'SID Customer ID (shared with its PartyRole)',
    CUSTOMER_NUMBER         VARCHAR      COMMENT 'Customer number (RootEntity.ID)',
    PARTY_ID                NUMBER(38,0) COMMENT 'Party (Individual or Organization) that plays the customer role',
    PARTY_TYPE              VARCHAR      COMMENT 'Pessoa singular or Organização',
    ACCOUNT_NAME            VARCHAR      WITH TAG (SID_CORE.GOVERNANCE.PII = 'NAME') COMMENT 'Legal name of an organisation customer (SME, CORP, PUB), e.g. RGC - Cerâmica, Lda.; NULL for individuals, sole traders (SOHO) included',
    SEGMENT_CODE            VARCHAR      COMMENT 'RES_BUNDLE, RES_MOBILE, RES_PREPAID, SOHO, SME, CORP or PUB',
    SEGMENT                 VARCHAR      COMMENT 'Customer segment: the PartyRoleSpecification of the customer role',
    MARKET                  VARCHAR      COMMENT 'Residencial or Empresarial (MarketSegment.category)',
    SUB_SEGMENT             VARCHAR      COMMENT 'MarketSegment.subCategory, e.g. Pré-pago, PME, Grandes contas',
    IS_BUSINESS             BOOLEAN      COMMENT 'TRUE for the Empresarial market (SOHO, SME, CORP, PUB)',
    BRAND                   VARCHAR      COMMENT 'SnowTelco or Floco (the digital brand)',
    VALUE_TIER              VARCHAR      COMMENT 'Customer.customerRank: Platina, Ouro, Prata or Bronze',
    STATUS                  VARCHAR      COMMENT 'PartyRole.status: Ativo or Cessado',
    CUSTOMER_SINCE          DATE         COMMENT 'PartyRole.validFor start',
    CUSTOMER_UNTIL          DATE         COMMENT 'PartyRole.validFor end: the day the customer left (the last active day is the day before); NULL while active',
    CHURN_REASON            VARCHAR      COMMENT 'Why the customer left, e.g. Mudança de operador',
    DISTRICT                VARCHAR      COMMENT 'District, or autonomous region for Madeira and the Azores (GeographicAddress.stateOrProvince)',
    REGION                  VARCHAR      COMMENT 'Continente, Madeira or Açores',
    LOCALITY                VARCHAR      COMMENT 'Postal locality (UrbanPropertyAddress.locality)',
    POSTAL_CODE_PREFIX      VARCHAR      COMMENT 'First four digits of the postal code (CP4)',
    HOME_H3_R6              VARCHAR      COMMENT 'H3 cell (resolution 6, about 36 km2) of the address point (the address''s GeographicLocation); the layer keeps no finer location',
    HOME_H3_R7              VARCHAR      COMMENT 'H3 cell (resolution 7, about 5 km2) of the address point',
    CONSENT_EMAIL_MARKETING BOOLEAN      COMMENT 'Current RGPD consent to e-mail marketing (RGPD-MKT_EMAIL)',
    CONSENT_SMS_MARKETING   BOOLEAN      COMMENT 'Current RGPD consent to SMS marketing (RGPD-MKT_SMS)',
    CONSENT_PHONE_MARKETING BOOLEAN      COMMENT 'Current RGPD consent to telephone marketing (RGPD-MKT_TELEFONE)',
    CONSENT_PROFILING       BOOLEAN      COMMENT 'Current RGPD consent to profiling (RGPD-PERFIS)',
    CONSTRAINT PK_DIM_CUSTOMER PRIMARY KEY (CUSTOMER_ID) RELY
) COMMENT = 'One row per SID Customer with segment, market, brand, geography and RGPD consent'
AS
WITH address AS (
    -- The postal contact's address and its point (GEOMETRY is 'POINT(longitude latitude)').
    SELECT cav.PARTY_ID, adr.STATE_OR_PROVINCE, adr.LOCALITY, adr.POST_CODE,
           TRY_TO_DOUBLE(SPLIT_PART(TRIM(REPLACE(REPLACE(gl.GEOMETRY, 'POINT(', ''), ')', '')), ' ', 2)) AS LAT,
           TRY_TO_DOUBLE(SPLIT_PART(TRIM(REPLACE(REPLACE(gl.GEOMETRY, 'POINT(', ''), ')', '')), ' ', 1)) AS LON
    FROM SID_CORE.ENGAGED_PARTY.PARTY_CONTACT_ABLE_VIA cav
    JOIN SID_CORE.COMMON.POSTAL_CONTACT pc ON pc.POSTAL_CONTACT_ID = cav.CONTACT_MEDIUM_ID
    JOIN SID_CORE.COMMON.ADDRESS_CONTACT_MEDIUM_ROLE acm ON acm.CONTACT_MEDIUM_ID = pc.POSTAL_CONTACT_ID
    LEFT JOIN SID_CORE.COMMON.GEOGRAPHIC_SUB_ADDRESS gsa ON gsa.GEOGRAPHIC_SUB_ADDRESS_ID = acm.ABSTRACT_GEOGRAPHIC_ADDRESS_ID
    JOIN SID_ANALYTICS.COMMON.URBAN_PROPERTY_ADDRESS adr
      ON adr.URBAN_PROPERTY_ADDRESS_ID = COALESCE(gsa.GEOGRAPHIC_ADDRESS_ID, acm.ABSTRACT_GEOGRAPHIC_ADDRESS_ID)
    LEFT JOIN SID_ANALYTICS.COMMON.GEOGRAPHIC_LOCATION gl ON gl.GEOGRAPHIC_ADDRESS_ID = adr.URBAN_PROPERTY_ADDRESS_ID
    QUALIFY ROW_NUMBER() OVER (PARTITION BY cav.PARTY_ID ORDER BY acm.ADDRESS_CONTACT_MEDIUM_ROLE_ID, gl.GEOGRAPHIC_LOCATION_ID) = 1
), consent AS (
    SELECT p.PARTY_ROLE2_ID AS CUSTOMER_ID,
           BOOLOR_AGG(ch.ID = 'RGPD-MKT_EMAIL' AND cv.VALUE = 'Consentimento dado') AS EMAIL,
           BOOLOR_AGG(ch.ID = 'RGPD-MKT_SMS' AND cv.VALUE = 'Consentimento dado') AS SMS,
           BOOLOR_AGG(ch.ID = 'RGPD-MKT_TELEFONE' AND cv.VALUE = 'Consentimento dado') AS PHONE,
           BOOLOR_AGG(ch.ID = 'RGPD-PERFIS' AND cv.VALUE = 'Consentimento dado') AS PROFILING
    FROM SID_CORE.COMMON.PARTY_PRIVACY_PROFILE p
    JOIN SID_CORE.COMMON.PARTY_PRIVACY_PROFILE_CHAR_VALUE cv
      ON cv.PRIVACY_PARTY_PROFILE_ID = p.PARTY_PRIVACY_PROFILE_ID AND cv.VALID_FOR_END_DATE_TIME IS NULL
    JOIN SID_CORE.COMMON.PARTY_PRIVACY_PROFILE_CHAR_VALUE_INSTANTIATES i ON i.PARTY_PRIVACY_PROFILE_CHAR_VALUE_ID = cv.PARTY_PRIVACY_PROFILE_CHAR_VALUE_ID
    JOIN SID_CORE.ENGAGED_PARTY.PARTY_PRIVACY_PROFILE_TYPE_CHAR_VALUE tv
      ON tv.PARTY_PRIVACY_PROFILE_TYPE_CHAR_VALUE_ID = i.PARTY_PRIVACY_PROFILE_TYPE_CHAR_VALUE_ID
    JOIN SID_CORE.ENGAGED_PARTY.PARTY_PRIVACY_PROFILE_TYPE_CHARACTERISTIC ch
      ON ch.PARTY_PRIVACY_PROFILE_TYPE_CHARACTERISTIC_ID = tv.PRIVACY_PARTY_PROFILE_TYPE_CHARACTERISTIC_ID
    GROUP BY 1
), org_name AS (
    SELECT ORGANIZATION_ID, MIN(TRADING_NAME) AS NAME
    FROM SID_CORE.ENGAGED_PARTY.ORGANIZATION_NAME WHERE NAME_TYPE = 'Denominação social' GROUP BY 1
)
SELECT c.CUSTOMER_ID, c.ID, c.PARTY_ID, IFF(c.ORGANIZATION_ID IS NULL, 'Pessoa singular', 'Organização'), o.NAME,
       REPLACE(spec.ID, 'CLI-'), REPLACE(spec.NAME, 'Cliente '), ms.CATEGORY, ms.SUB_CATEGORY, ms.CATEGORY = 'Empresarial',
       SPLIT_PART(c.DESCRIPTION, ' | ', 1), c.CUSTOMER_RANK, c.STATUS,
       c.VALID_FOR_START_DATE_TIME::DATE, c.VALID_FOR_END_DATE_TIME::DATE,
       REGEXP_SUBSTR(c.DESCRIPTION, 'Motivo de saída: (.+)$', 1, 1, 'e', 1),
       a.STATE_OR_PROVINCE,
       CASE WHEN a.STATE_OR_PROVINCE LIKE '%Madeira' THEN 'Madeira' WHEN a.STATE_OR_PROVINCE LIKE '%Açores' THEN 'Açores'
            WHEN a.STATE_OR_PROVINCE IS NOT NULL THEN 'Continente' END,
       a.LOCALITY, SPLIT_PART(a.POST_CODE, '-', 1),
       H3_LATLNG_TO_CELL_STRING(a.LAT, a.LON, 6), H3_LATLNG_TO_CELL_STRING(a.LAT, a.LON, 7),
       COALESCE(k.EMAIL, FALSE), COALESCE(k.SMS, FALSE), COALESCE(k.PHONE, FALSE), COALESCE(k.PROFILING, FALSE)
FROM SID_ANALYTICS.CUSTOMER.CUSTOMER c
LEFT JOIN SID_ANALYTICS.ENGAGED_PARTY.PARTY_ROLE_SPECIFICATION spec ON spec.PARTY_ROLE_SPECIFICATION_ID = c.PARTY_ROLE_SPECIFICATION_ID
LEFT JOIN SID_ANALYTICS.MARKET_SALES.MARKET_SEGMENT ms ON ms.SEGMENT__ID = REPLACE(spec.ID, 'CLI-')
LEFT JOIN address a ON a.PARTY_ID = c.PARTY_ID
LEFT JOIN consent k ON k.CUSTOMER_ID = c.CUSTOMER_ID
LEFT JOIN org_name o ON o.ORGANIZATION_ID = c.PARTY_ID;

-- -----------------------------------------------------------------------------
-- DIM_OFFERING: one row per ProductOfferingSpecification. Catalog offerings describe
-- themselves as 'brand | market | offer type | text'; the minimum term and monthly
-- price come from the latest RecurringProdOfferPriceCharge that values the offering,
-- and a bundle is convergent when one of its options is a mobile component offering.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DIM_OFFERING (
    OFFERING_ID             NUMBER(38,0) NOT NULL COMMENT 'SID ProductOfferingSpecification ID',
    OFFERING_CODE           VARCHAR      COMMENT 'Offering code (RootEntity.ID), e.g. SC_4_500',
    OFFERING                VARCHAR      COMMENT 'Commercial name, e.g. Snow 4 500',
    BRAND                   VARCHAR      COMMENT 'SnowTelco or Floco',
    MARKET                  VARCHAR      COMMENT 'Residencial or Empresarial',
    OFFER_TYPE              VARCHAR      COMMENT '1P, 2P, 3P, 4P, 5P, MOBILE_POSTPAID, MOBILE_PREPAID, MOBILE_POOL, M2M or ADDON',
    PRODUCT_FAMILY          VARCHAR      COMMENT 'Pacote multiple play, Internet fixa, Móvel pós-pago, Móvel pré-pago, IoT / M2M or Complemento',
    PLAY_TYPE               VARCHAR      COMMENT '1P to 5P for fixed and bundled offers',
    BUNDLE_CLASS            VARCHAR      COMMENT 'ANACOM bundle class: 2P, 3P or 4P/5P',
    IS_BUNDLE               BOOLEAN      COMMENT 'TRUE for multiple-play bundles (2P to 5P)',
    IS_CONVERGENT           BOOLEAN      COMMENT 'TRUE for bundles that include mobile',
    IS_PREPAID              BOOLEAN,
    MINIMUM_TERM_MONTHS     NUMBER(3,0)  COMMENT 'Minimum term (fidelização) in months; 0 without one',
    MONTHLY_PRICE_NET_EUR   NUMBER(12,4) COMMENT 'Latest monthly list price, excluding VAT',
    IS_SELLABLE_STAND_ALONE BOOLEAN,
    STATUS                  VARCHAR      COMMENT 'Ativo or Descontinuado',
    LAUNCH_DATE             DATE,
    WITHDRAW_DATE           DATE,
    DESCRIPTION             VARCHAR,
    CONSTRAINT PK_DIM_OFFERING PRIMARY KEY (OFFERING_ID) RELY
) COMMENT = 'One row per SID ProductOfferingSpecification with brand, market, play type, minimum term and price'
AS
WITH price AS (
    SELECT vb.PRODUCT_OFFERING_ID, pr.PRICE, pr.APPLICATION_DURATION
    FROM SID_CORE.COMMON.PRODUCT_OFFERING_SPECIFICATION_VALUED_BY vb
    JOIN SID_ANALYTICS.COMMON.RECURRING_PROD_OFFER_PRICE_CHARGE pr ON pr.RECURRING_PROD_OFFER_PRICE_CHARGE_ID = vb.PRODUCT_OFFERING_PRICE_ID
    QUALIFY ROW_NUMBER() OVER (PARTITION BY vb.PRODUCT_OFFERING_ID ORDER BY pr.VALID_FOR_START_DATE_TIME DESC) = 1
), mobile AS (
    SELECT DISTINCT opt.COMPOSITE_PRODUCT_OFFERING_SPECIFICATION_ID AS OFFERING_ID
    FROM SID_CORE.PRODUCT.COMPOSITE_PRODUCT_OFFERING_SPECIFICATION_OPTION opt
    JOIN SID_CORE.COMMON.ROOT_ENTITY cmp ON cmp.ROOT_ENTITY_ID = opt.PRODUCT_OFFERING_SPECIFICATION_ID
    WHERE cmp.ID LIKE 'CMP-MOBILE%'
), o AS (
    SELECT s.*, IFF(ARRAY_SIZE(SPLIT(s.DESCRIPTION, ' | ')) >= 4, SPLIT(s.DESCRIPTION, ' | '), NULL) AS PARTS
    FROM SID_ANALYTICS.PRODUCT.PRODUCT_OFFERING_SPECIFICATION s
), t AS (
    SELECT o.*, o.PARTS[2]::VARCHAR AS OFFER_TYPE FROM o
)
SELECT t.PRODUCT_OFFERING_SPECIFICATION_ID, t.ID, t.NAME, t.PARTS[0]::VARCHAR,
       DECODE(t.PARTS[1]::VARCHAR, 'RES', 'Residencial', 'BUS', 'Empresarial'),
       t.OFFER_TYPE,
       CASE WHEN t.OFFER_TYPE IN ('2P', '3P', '4P', '5P') THEN 'Pacote multiple play' WHEN t.OFFER_TYPE = '1P' THEN 'Internet fixa'
            WHEN t.OFFER_TYPE IN ('MOBILE_POSTPAID', 'MOBILE_POOL') THEN 'Móvel pós-pago' WHEN t.OFFER_TYPE = 'MOBILE_PREPAID' THEN 'Móvel pré-pago'
            WHEN t.OFFER_TYPE = 'M2M' THEN 'IoT / M2M' WHEN t.OFFER_TYPE = 'ADDON' THEN 'Complemento' END,
       IFF(t.OFFER_TYPE IN ('1P', '2P', '3P', '4P', '5P'), t.OFFER_TYPE, NULL),
       CASE WHEN t.OFFER_TYPE IN ('4P', '5P') THEN '4P/5P' WHEN t.OFFER_TYPE IN ('2P', '3P') THEN t.OFFER_TYPE END,
       COALESCE(t.OFFER_TYPE IN ('2P', '3P', '4P', '5P'), FALSE),
       COALESCE(t.OFFER_TYPE IN ('2P', '3P', '4P', '5P'), FALSE) AND m.OFFERING_ID IS NOT NULL,
       COALESCE(t.OFFER_TYPE = 'MOBILE_PREPAID', FALSE),
       IFF(p.PRODUCT_OFFERING_ID IS NULL, NULL, COALESCE(TRY_TO_NUMBER(REGEXP_SUBSTR(p.APPLICATION_DURATION, '([0-9]+) meses', 1, 1, 'e', 1)), 0)),
       p.PRICE, t.IS_SELLABLE_STAND_ALONE, t.STATUS, t.VALID_FOR_START_DATE_TIME::DATE, t.VALID_FOR_END_DATE_TIME::DATE,
       IFF(t.PARTS IS NULL, t.DESCRIPTION, ARRAY_TO_STRING(ARRAY_SLICE(t.PARTS, 3, ARRAY_SIZE(t.PARTS)), ' | '))
FROM t
LEFT JOIN price p ON p.PRODUCT_OFFERING_ID = t.PRODUCT_OFFERING_SPECIFICATION_ID
LEFT JOIN mobile m ON m.OFFERING_ID = t.PRODUCT_OFFERING_SPECIFICATION_ID;

-- -----------------------------------------------------------------------------
-- DIM_COMPONENT: one row per access component, the AtomicProductSpecification of a
-- line product (a mobile SIM, a fixed broadband access, a TV service, a fixed voice
-- line). Data allowances and loyalty products are atomic products too, but not accesses.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DIM_COMPONENT (
    COMPONENT_ID       NUMBER(38,0) NOT NULL COMMENT 'SID AtomicProductSpecification ID',
    COMPONENT_CODE     VARCHAR      COMMENT 'Component code, e.g. MOBILE_PREPAID, M2M_1GB, FIBRE_500, TV_SAT_100',
    COMPONENT          VARCHAR      COMMENT 'Component name, e.g. Cartão pré-pago',
    ACCESS_TYPE_CODE   VARCHAR      COMMENT 'MOBILE, BROADBAND, FIXED_VOICE, TV, TV_PACK or OTT',
    ACCESS_TYPE        VARCHAR      COMMENT 'Móvel, Banda larga fixa, Voz fixa, Televisão, Pacote de televisão or Streaming',
    ACCESS_TECHNOLOGY  VARCHAR      COMMENT 'FTTH (GPON), ADSL2+, Satélite (DTH), IPTV or Rede móvel',
    DOWNLOAD_MBPS      NUMBER(6,0)  COMMENT 'Contracted download speed of a fixed broadband access',
    DATA_ALLOWANCE_GB  NUMBER(6,0)  COMMENT 'Monthly mobile data allowance; NULL when unlimited or not mobile',
    IS_UNLIMITED_DATA  BOOLEAN,
    IS_PREPAID         BOOLEAN,
    IS_M2M             BOOLEAN      COMMENT 'TRUE for IoT / M2M SIM cards',
    CONSTRAINT PK_DIM_COMPONENT PRIMARY KEY (COMPONENT_ID) RELY
) COMMENT = 'One row per access component (AtomicProductSpecification of a line product)'
AS
SELECT s.ATOMIC_PRODUCT_SPECIFICATION_ID, s.ID, s.NAME, REPLACE(s.DESCRIPTION, 'Componente: '),
       DECODE(REPLACE(s.DESCRIPTION, 'Componente: '), 'MOBILE', 'Móvel', 'BROADBAND', 'Banda larga fixa', 'FIXED_VOICE', 'Voz fixa',
              'TV', 'Televisão', 'TV_PACK', 'Pacote de televisão', 'OTT', 'Streaming'),
       CASE WHEN s.ID LIKE 'FIBRE%' THEN 'FTTH (GPON)' WHEN s.ID LIKE 'DSL%' THEN 'ADSL2+' WHEN s.ID = 'TV_SAT_100' THEN 'Satélite (DTH)'
            WHEN s.DESCRIPTION = 'Componente: TV' THEN 'IPTV' WHEN s.DESCRIPTION = 'Componente: MOBILE' THEN 'Rede móvel' END,
       TRY_TO_NUMBER(REGEXP_SUBSTR(s.ID, '^(FIBRE|DSL)_([0-9]+)$', 1, 1, 'e', 2)),
       TRY_TO_NUMBER(REGEXP_SUBSTR(s.ID, '^(MOBILE|M2M)_([0-9]+)GB$', 1, 1, 'e', 2)),
       s.ID = 'MOBILE_UNL',
       s.ID = 'MOBILE_PREPAID',
       s.ID LIKE 'M2M%'
FROM SID_ANALYTICS.PRODUCT.ATOMIC_PRODUCT_SPECIFICATION s
WHERE s.DESCRIPTION LIKE 'Componente: %';

-- -----------------------------------------------------------------------------
-- DIM_THRESHOLD_RULE: one row per KPI threshold rule (MetricDefMeasureThresholdRule): the
-- KPI and period it judges, its severity, comparison and limit, how many crossings it allows
-- over its tolerance period, and the consequence a crossing has. The facts' flags (congested
-- cell-days, degraded OLT-days, backhaul days over the threshold) read their limits here.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DIM_THRESHOLD_RULE (
    THRESHOLD_RULE_ID   NUMBER(38,0) NOT NULL COMMENT 'SID MetricThresholdRuleDefinition ID',
    RULE_NAME           VARCHAR      COMMENT 'Rule, e.g. Ocupação de PRB na hora de ponta (DL) acima de 80%',
    KPI_CODE            VARCHAR      COMMENT 'KPI judged, e.g. KPI-RAN-PRB (MetricDefinition ID)',
    KPI_NAME            VARCHAR      COMMENT 'KPI name, e.g. Ocupação de PRB na hora de ponta (DL)',
    MEASURE_PERIOD      VARCHAR      COMMENT 'Period each value covers: P1D (day) or PT1H (hour, kept for 28-29 April 2025)',
    TECHNOLOGY          VARCHAR      COMMENT 'Radio layer a rule is limited to: LTE, NR 3,5 GHz or NR 700 MHz; NULL when it judges every member',
    SEVERITY            VARCHAR      COMMENT 'critical, major or minor',
    COMPARATOR          VARCHAR      COMMENT 'Conformance comparison: >= (value must stay at or above the limit) or <= (at or below)',
    LIMIT_VALUE         FLOAT        COMMENT 'Conformance limit; a value beyond it is a crossing',
    ALLOWED_CROSSINGS   NUMBER(6,0)  COMMENT 'Crossings allowed within the tolerance period before the consequence applies',
    TOLERANCE_PERIOD    VARCHAR      COMMENT 'Tolerance period: P1D, PT1H, or P3M for the quarterly capacity review',
    CONSEQUENCE_CODE    VARCHAR      COMMENT 'Consequence of a crossing: NOC-P1, NOC-P2, ENG-QOS, PLAN-CAP or CC-WFM',
    CONSEQUENCE         VARCHAR      COMMENT 'Consequence name, e.g. Planeamento de capacidade',
    IS_LEAST_SEVERE     BOOLEAN      NOT NULL COMMENT 'TRUE for the rule a value must meet to raise nothing (the least severe of its KPI, period and technology)',
    CONSTRAINT PK_DIM_THRESHOLD_RULE PRIMARY KEY (THRESHOLD_RULE_ID) RELY
) COMMENT = 'KPI threshold rules (MetricDefMeasureThresholdRule): limits, severities, tolerances and consequences'
AS
SELECT r.METRIC_THRESHOLD_RULE_DEFINITION_ID, p.NAME, k.ID, k.NAME, dm.CAPTURE_PERIOD,
       -- the layer is the rule name's last parenthesis: (LTE), (NR 3,5 GHz), (NR 700 MHz)
       REGEXP_SUBSTR(p.NAME, '\\((LTE|NR[^)]*)\\)$', 1, 1, 'e', 1), p.THRESHOLD_RULE_SEVERITY,
       COALESCE(r.CONFORMANCE_COMPARATOR_LOWER, r.CONFORMANCE_COMPARATOR_UPPER),
       COALESCE(r.CONFORMANCE_TARGET_LOWER, r.CONFORMANCE_TARGET_UPPER)::FLOAT, r.NUMBER_OF_ALLOWED_CROSSING, r.TOLERANCE_PERIOD,
       c.ID, c.NAME,
       ROW_NUMBER() OVER (PARTITION BY k.ID, dm.CAPTURE_PERIOD, REGEXP_SUBSTR(p.NAME, '\\((LTE|NR[^)]*)\\)$', 1, 1, 'e', 1)
                          ORDER BY DECODE(p.THRESHOLD_RULE_SEVERITY, 'minor', 1, 'major', 2, 3)) = 1
FROM SID_CORE.COMMON.METRIC_THRESHOLD_RULE_DEFINITION r
JOIN SID_CORE.COMMON.METRIC_DEF_MEASURE_THRESHOLD_RULE p ON p.METRIC_DEF_MEASURE_THRESHOLD_RULE_ID = r.METRIC_THRESHOLD_RULE_DEFINITION_ID
JOIN SID_CORE.COMMON.METRIC_DEF_MEASURE_EVALUATED_USING eu ON eu.METRIC_DEFINITION_THRESHOLD_SET_ID = p.METRIC_DEF_MEASURE_THRESHOLD_ID
JOIN SID_CORE.COMMON.METRIC_DEF_MEASURE dm ON dm.METRIC_DEF_MEASURE_ID = eu.METRIC_DEF_MEASUREMENT_ID
JOIN SID_CORE.COMMON.METRIC_DEFINITION k ON k.METRIC_DEFINITION_ID = dm.METRIC_DEFINITION_ID
LEFT JOIN SID_CORE.COMMON.METRIC_DEF_MEASURE_THRESHOLD_RESULTS_IN ri ON ri.METRIC_THRESHOLD_RULE_ID = r.METRIC_THRESHOLD_RULE_DEFINITION_ID
LEFT JOIN SID_CORE.COMMON.METRIC_DEF_MEASURE_CONSEQUENCE c ON c.METRIC_DEF_MEASURE_CONSEQUENCE_ID = ri.METRIC_DEF_MEASURE_CONSEQUENCE_ID;

-- -----------------------------------------------------------------------------
-- GEO_AREA: the outlines of the districts and autonomous regions and of the municipalities
-- (AdministrativeArea) and the points of the countries (Country), from their
-- GeographicLocation, for maps. Outlines are simplified again for display (about 120 m) and
-- kept as GeoJSON; a district's NAME is the one the semantic views use (DIM_DISTRICT,
-- DIM_CUSTOMER), a country's CODE the ISO2 code the usage and bill facts carry.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.GEO_AREA (
    LAYER       VARCHAR NOT NULL COMMENT 'district (the 18 districts and the autonomous regions of Madeira and the Azores), municipality or country',
    CODE        VARCHAR NOT NULL COMMENT 'ISO 3166-2:PT code of a district (PT-11), INE code of a municipality (DTMN-1106), ISO 3166-1 alpha-2 code of a country (GB)',
    NAME        VARCHAR NOT NULL COMMENT 'District as the semantic views name it (Lisboa, Região Autónoma dos Açores), municipality, or country (in Portuguese)',
    DISTRICT    VARCHAR COMMENT 'District or autonomous region of a municipality',
    LATITUDE    FLOAT   COMMENT 'Centroid of an outline, or the country''s label point (WGS84)',
    LONGITUDE   FLOAT   COMMENT 'Centroid of an outline, or the country''s label point (WGS84)',
    AREA_KM2    FLOAT   COMMENT 'Area of an outline in km2',
    GEOJSON     VARCHAR NOT NULL COMMENT 'GeoJSON geometry in WGS84: the outline simplified to about 120 m, or the country''s point',
    CONSTRAINT PK_GEO_AREA PRIMARY KEY (LAYER, CODE) RELY
) COMMENT = 'Outlines of the districts and municipalities and points of the countries (AdministrativeArea, Country), for maps'
AS
WITH area AS (
    SELECT aa.ADMINISTRATIVE_AREA_ID, aa.TYPE, aa.ID AS CODE, n.NAME, TO_GEOGRAPHY(aa.GEOMETRY) AS G
    FROM SID_ANALYTICS.COMMON.ADMINISTRATIVE_AREA aa
    JOIN SID_ANALYTICS.ENGAGED_PARTY.GEOGRAPHIC_LOCATION_NAME n
      ON n.GEOGRAPHIC_LOCATION_ID = aa.ADMINISTRATIVE_AREA_ID AND n.NAME_TYPE = 'Designação oficial'
    WHERE aa.GEOMETRY IS NOT NULL
), parent AS (
    -- A municipality's relationship names the district containing it and its code: 'Distrito de Lisboa (PT-11)'.
    SELECT GEOGRAPHIC_LOCATION_ID, REGEXP_SUBSTR(ROLE, '\\((PT-[0-9]{2})\\)$', 1, 1, 'e', 1) AS DISTRICT_CODE
    FROM SID_ANALYTICS.COMMON.GEOGRAPHIC_LOCATION_RELATIONSHIP
    WHERE INTERACTION_TYPE = 'contains' AND ROLE LIKE '%(PT-%)'
)
SELECT IFF(a.TYPE = 'Município', 'municipality', 'district'), a.CODE, a.NAME, d.NAME,
       ST_Y(ST_CENTROID(a.G)), ST_X(ST_CENTROID(a.G)), ROUND(ST_AREA(a.G) / 1e6, 2),
       ST_ASGEOJSON(ST_SIMPLIFY(a.G, 120))::VARCHAR
FROM area a
LEFT JOIN parent p ON p.GEOGRAPHIC_LOCATION_ID = a.ADMINISTRATIVE_AREA_ID
LEFT JOIN area d ON d.CODE = p.DISTRICT_CODE
UNION ALL
SELECT 'country', c.ISO2_CODE, c.NAME, NULL, ST_Y(TO_GEOGRAPHY(c.GEOMETRY)), ST_X(TO_GEOGRAPHY(c.GEOMETRY)), NULL,
       ST_ASGEOJSON(TO_GEOGRAPHY(c.GEOMETRY))::VARCHAR
FROM SID_ANALYTICS.COMMON.COUNTRY c
WHERE c.GEOMETRY IS NOT NULL;
