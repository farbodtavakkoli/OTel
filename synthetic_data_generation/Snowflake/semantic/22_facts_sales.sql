-- =============================================================================
-- Semantic layer: sales facts (SV_SALES)
-- Leads, B2B sales opportunities, quotes and competitor prices, rebuilt from SID.
--
-- SID keeps a lead's story on its prospect role (SalesLead.relatedSalesLead): the
-- PartyRole's validFor is the first contact and the close, its status the outcome, and
-- the party behind it a customer, a future customer or a prospect that never became one.
-- The lead's source and lost reason are in its own name and description (RootEntity),
-- its segment in SegmentClassifiesRootEntity, its offering in SalesLeadConcernsProduct-
-- Offering and its order in CustomerProductOrder.salesLead. An opportunity's parties
-- (prospect or customer, account manager, competitor) are PartyRoleInvolvedInSales-
-- Opportunity rows told apart by their PartyRole subclass; its type carries the public
-- procurement procedure. Each quote version is a SalesQuote and a CustomerQuote document
-- with the same ID; the document holds the lines and the discount. Competitor prices are
-- CompetitorIntelligence with its characteristic values, set against the SnowTelco
-- offering it pertains to at the list price in force on the day of the observation.
-- Month keys are NULL outside the reporting calendar (DIM_MONTH starts in October 2024).
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_LEAD: one row per SalesLead.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_LEAD (
    LEAD_ID          NUMBER(38,0) NOT NULL COMMENT 'SID SalesLead ID',
    LEAD_NUMBER      VARCHAR      COMMENT 'Lead number (RootEntity.ID), e.g. LD-2025-0112681',
    PROSPECT_ID      NUMBER(38,0) COMMENT 'Prospect party role of the lead (SalesLead.relatedSalesLead)',
    PARTY_ID         NUMBER(38,0) COMMENT 'Party that plays the prospect role',
    CUSTOMER_ID      NUMBER(38,0) COMMENT 'Customer role of the same party, when the party is or became a customer',
    IS_PROSPECT_ONLY BOOLEAN      NOT NULL COMMENT 'TRUE when the party never became a customer (a lost prospect)',
    LEAD_DATE        DATE         NOT NULL COMMENT 'Day of the first contact (prospect role validFor start)',
    LEAD_MONTH       DATE         COMMENT 'Month of the first contact; NULL before the reporting calendar starts',
    CLOSE_DATE       DATE         COMMENT 'Day the lead converted or was given up; NULL while open',
    OUTCOME          VARCHAR      NOT NULL COMMENT 'Convertida, Perdida or Em curso (prospect role status)',
    SOURCE           VARCHAR      NOT NULL COMMENT 'Loja, Formulário online, Televendas, Agente autorizado, Venda porta a porta, Pedido de empresa, Campanha por e-mail, Campanha por SMS or Campanha de telemarketing',
    SOURCE_GROUP     VARCHAR      NOT NULL COMMENT 'Aquisição (would-be new customers), Campanha (responses of customers to a campaign) or Pedido empresarial (business requests for an account manager)',
    LOST_REASON      VARCHAR      COMMENT 'Why a lost lead was lost, e.g. Preço, Sem cobertura de fibra na morada',
    SEGMENT_CODE     VARCHAR      COMMENT 'RES_BUNDLE, RES_MOBILE, SOHO, SME, CORP or PUB (MarketSegment of the lead)',
    SEGMENT          VARCHAR      COMMENT 'MarketSegment name, e.g. Residencial - pacotes fixos',
    MARKET           VARCHAR      COMMENT 'Residencial or Empresarial',
    OFFERING_ID      NUMBER(38,0) COMMENT 'ProductOfferingSpecification the lead showed interest in',
    OPPORTUNITY_ID   NUMBER(38,0) COMMENT 'Sales opportunity a business request led to',
    ORDER_ID         NUMBER(38,0) COMMENT 'First customer product order placed from the lead',
    ORDERS           NUMBER(9,0)  NOT NULL COMMENT 'Customer product orders that name the lead',
    DAYS_TO_CLOSE    NUMBER(9,0)  COMMENT 'Days from the first contact to the conversion or the close',
    CONSTRAINT PK_FCT_LEAD PRIMARY KEY (LEAD_ID) RELY
) COMMENT = 'Sales leads (SalesLead) with their prospect, source, segment, offering, outcome and the order they became'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), seg AS (
    SELECT sc.ROOT_ENTITY_ID, ms.SEGMENT__ID AS SEGMENT_CODE, ms.NAME AS SEGMENT, ms.CATEGORY AS MARKET
    FROM SID_CORE.MARKET_SALES.SEGMENT_CLASSIFIES_ROOT_ENTITY sc
    JOIN SID_ANALYTICS.MARKET_SALES.MARKET_SEGMENT ms ON ms.MARKET_SEGMENT_ID = sc.SEGMENT_ID
), cust AS (
    SELECT PARTY_ID, MIN(CUSTOMER_ID) AS CUSTOMER_ID FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER GROUP BY 1
), ord AS (
    SELECT cpo.SALES_LEAD_ID, MIN_BY(cpo.CUSTOMER_PRODUCT_ORDER_ID, po.VALID_FOR_START_DATE_TIME) AS ORDER_ID, COUNT(*) AS ORDERS
    FROM SID_CORE.CUSTOMER.CUSTOMER_PRODUCT_ORDER cpo
    JOIN SID_CORE.PRODUCT.PRODUCT_ORDER po ON po.PRODUCT_ORDER_ID = cpo.CUSTOMER_PRODUCT_ORDER_ID
    WHERE cpo.SALES_LEAD_ID IS NOT NULL
    GROUP BY 1
), l AS (
    SELECT sl.SALES_LEAD_ID, sl.ID, sl.NAME, sl.DESCRIPTION, p.PROSPECT_ID, p.PARTY_ID, p.STATUS,
           p.VALID_FOR_START_DATE_TIME::DATE AS LEAD_DATE, p.VALID_FOR_END_DATE_TIME::DATE AS CLOSE_DATE,
           REGEXP_SUBSTR(sl.NAME, '\\(([^()]+)\\)$', 1, 1, 'e', 1) AS SOURCE_RAW
    FROM SID_ANALYTICS.CUSTOMER.SALES_LEAD sl
    JOIN SID_ANALYTICS.MARKET_SALES.PROSPECT p ON p.PROSPECT_ID = sl.RELATED_SALES_LEAD_ID
)
SELECT l.SALES_LEAD_ID, l.ID, l.PROSPECT_ID, l.PARTY_ID, c.CUSTOMER_ID, c.CUSTOMER_ID IS NULL,
       l.LEAD_DATE, IFF(DATE_TRUNC(month, l.LEAD_DATE) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, l.LEAD_DATE)::DATE, NULL),
       l.CLOSE_DATE,
       DECODE(l.STATUS, 'Convertido', 'Convertida', 'Perdido', 'Perdida', 'Em curso', 'Em curso'),
       UPPER(LEFT(l.SOURCE_RAW, 1)) || SUBSTR(l.SOURCE_RAW, 2),
       CASE WHEN l.SOURCE_RAW LIKE 'campanha%' THEN 'Campanha' WHEN l.SOURCE_RAW = 'pedido de empresa' THEN 'Pedido empresarial' ELSE 'Aquisição' END,
       REGEXP_SUBSTR(l.DESCRIPTION, 'perdida em [0-9-]+ \\((.+)\\)$', 1, 1, 'e', 1),
       s.SEGMENT_CODE, s.SEGMENT, s.MARKET,
       co.PRODUCT_OFFERING_ID, lo.SALES_OPPORTUNITY_ID, o.ORDER_ID, COALESCE(o.ORDERS, 0),
       DATEDIFF(day, l.LEAD_DATE, l.CLOSE_DATE)
FROM l
CROSS JOIN cal
LEFT JOIN seg s ON s.ROOT_ENTITY_ID = l.SALES_LEAD_ID
LEFT JOIN cust c ON c.PARTY_ID = l.PARTY_ID
LEFT JOIN SID_CORE.CUSTOMER.SALES_LEAD_CONCERNS_PRODUCT_OFFERING co ON co.SALES_TRAIL_ID = l.SALES_LEAD_ID
LEFT JOIN SID_CORE.COMMON.SALES_LEAD_LEADS_TO_SALES_OPPORTUNITY lo ON lo.SALES_TRAIL_ID = l.SALES_LEAD_ID
LEFT JOIN ord o ON o.SALES_LEAD_ID = l.SALES_LEAD_ID
ORDER BY l.LEAD_DATE;

-- -----------------------------------------------------------------------------
-- FCT_OPPORTUNITY: one row per SalesOpportunity. The segment is the prospect role's
-- MarketSegment, or the customer's segment for deals with existing customers.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_OPPORTUNITY (
    OPPORTUNITY_ID       NUMBER(38,0)  NOT NULL COMMENT 'SID SalesOpportunity ID',
    OPPORTUNITY_NUMBER   VARCHAR       COMMENT 'Opportunity number (SalesOpportunity.ID), e.g. OP-2025-016805',
    DEAL_TYPE            VARCHAR       NOT NULL COMMENT 'Novo cliente, Renovação, Retenção or Expansão',
    PUBLIC_PROCEDURE     VARCHAR       COMMENT 'Public procurement procedure of a deal with a public body: Ajuste direto, Consulta prévia or Concurso público',
    STATUS               VARCHAR       NOT NULL COMMENT 'Ganha, Perdida or Em negociação',
    OPEN_DATE            DATE          NOT NULL COMMENT 'Day the opportunity was opened (validFor start)',
    CLOSE_DATE           DATE          COMMENT 'Day it was won or lost; NULL while in negotiation',
    CLOSE_MONTH          DATE          COMMENT 'Month it was decided; NULL while open or before the reporting calendar starts',
    CYCLE_DAYS           NUMBER(9,0)   COMMENT 'Days from opening to the decision',
    MRR_EUR              NUMBER(18,2)  NOT NULL COMMENT 'Monthly recurring value at list price, excluding VAT (SalesOpportunity.value, frequency Mensal)',
    SEGMENT_CODE         VARCHAR       COMMENT 'SOHO, SME, CORP or PUB',
    SEGMENT              VARCHAR       COMMENT 'MarketSegment name, e.g. Grandes empresas',
    PROSPECT_ID          NUMBER(38,0)  COMMENT 'Prospect role of a new-business deal',
    CUSTOMER_ID          NUMBER(38,0)  COMMENT 'Customer the deal is with: the existing customer, or the prospect once it became one',
    ACCOUNT_MANAGER_ID   NUMBER(38,0)  COMMENT 'Sales agent role of the SnowTelco account manager',
    ACCOUNT_MANAGER_CODE VARCHAR       COMMENT 'Account manager code, e.g. GC00097',
    ACCOUNT_MANAGER      VARCHAR       COMMENT 'Account manager name',
    ACCOUNT_BOOK         VARCHAR       COMMENT 'Grandes contas (corporate and public) or PME',
    SALES_REGION         VARCHAR       COMMENT 'NUTS II region of the account book, e.g. Norte',
    COMPETITOR           VARCHAR       COMMENT 'On a lost deal, the operator that won it; on a won new-business deal, the operator the customer left',
    QUOTES               NUMBER(9,0)   NOT NULL COMMENT 'Quote versions sent',
    LINES                NUMBER(9,0)   COMMENT 'Lines in the latest quote version',
    ACCEPTED_QUOTE_EUR   NUMBER(18,2)  COMMENT 'Monthly value of the accepted quote, excluding VAT',
    CONSTRAINT PK_FCT_OPPORTUNITY PRIMARY KEY (OPPORTUNITY_ID) RELY
) COMMENT = 'B2B sales opportunities (SalesOpportunity) with type, procedure, segment, account manager, competitor, outcome and quotes'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), inv AS (
    SELECT i.SALES_OPPORTUNITY_ID,
           MAX(IFF(p.PROSPECT_ID IS NOT NULL, i.PARTY_ROLE_ID, NULL)) AS PROSPECT_ID,
           MAX(IFF(c.CUSTOMER_ID IS NOT NULL, i.PARTY_ROLE_ID, NULL)) AS CUSTOMER_ID,
           MAX(IFF(a.SALES_AGENT_ID IS NOT NULL, i.PARTY_ROLE_ID, NULL)) AS ACCOUNT_MANAGER_ID,
           MAX(IFF(k.COMPETITOR_ID IS NOT NULL, i.PARTY_ROLE_ID, NULL)) AS COMPETITOR_ID
    FROM SID_CORE.COMMON.PARTY_ROLE_INVOLVED_IN_SALES_OPPORTUNITY i
    LEFT JOIN SID_CORE.MARKET_SALES.PROSPECT p ON p.PROSPECT_ID = i.PARTY_ROLE_ID
    LEFT JOIN SID_CORE.CUSTOMER.CUSTOMER c ON c.CUSTOMER_ID = i.PARTY_ROLE_ID
    LEFT JOIN SID_CORE.MARKET_SALES.SALES_AGENT a ON a.SALES_AGENT_ID = i.PARTY_ROLE_ID
    LEFT JOIN SID_CORE.MARKET_SALES.COMPETITOR k ON k.COMPETITOR_ID = i.PARTY_ROLE_ID
    GROUP BY 1
), seg AS (
    SELECT sc.ROOT_ENTITY_ID, ms.SEGMENT__ID AS SEGMENT_CODE
    FROM SID_CORE.MARKET_SALES.SEGMENT_CLASSIFIES_ROOT_ENTITY sc
    JOIN SID_ANALYTICS.MARKET_SALES.MARKET_SEGMENT ms ON ms.MARKET_SEGMENT_ID = sc.SEGMENT_ID
), segname AS (
    SELECT SEGMENT__ID AS SEGMENT_CODE, NAME AS SEGMENT FROM SID_ANALYTICS.MARKET_SALES.MARKET_SEGMENT
), cust AS (
    SELECT PARTY_ID, MIN(CUSTOMER_ID) AS CUSTOMER_ID FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER GROUP BY 1
), q AS (
    SELECT SALES_OPPORTUNITY_ID, COUNT(*) AS QUOTES, MAX(IFF(STATUS = 'Aceite', VALUE, NULL)) AS ACCEPTED_EUR,
           MAX_BY(ID, VALID_FOR_START_DATE_TIME) AS LAST_QUOTE_NUMBER
    FROM SID_CORE.CUSTOMER.SALES_QUOTE GROUP BY 1
), quote_lines AS (
    SELECT cq.ID AS QUOTE_NUMBER, SUM(TRY_TO_NUMBER(it.QUANTITY)) AS LINES
    FROM SID_ANALYTICS.CUSTOMER.CUSTOMER_QUOTE cq
    JOIN SID_CORE.COMMON.BUSINESS_INTERACTION_ITEM it ON it.BUSINESS_INTERACTION_ID = cq.CUSTOMER_QUOTE_ID
    GROUP BY 1
)
SELECT so.SALES_OPPORTUNITY_ID, so.ID, SPLIT_PART(so.TYPE, ' (', 1),
       IFF(REGEXP_SUBSTR(so.TYPE, '\\((.+)\\)$', 1, 1, 'e', 1) IS NULL, NULL,
           UPPER(LEFT(REGEXP_SUBSTR(so.TYPE, '\\((.+)\\)$', 1, 1, 'e', 1), 1)) || SUBSTR(REGEXP_SUBSTR(so.TYPE, '\\((.+)\\)$', 1, 1, 'e', 1), 2)),
       so.STATUS, so.VALID_FOR_START_DATE_TIME::DATE, so.VALID_FOR_END_DATE_TIME::DATE,
       IFF(DATE_TRUNC(month, so.VALID_FOR_END_DATE_TIME) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, so.VALID_FOR_END_DATE_TIME)::DATE, NULL),
       DATEDIFF(day, so.VALID_FOR_START_DATE_TIME, so.VALID_FOR_END_DATE_TIME), so.VALUE,
       COALESCE(sp.SEGMENT_CODE, dc.SEGMENT_CODE), sn.SEGMENT,
       inv.PROSPECT_ID, COALESCE(inv.CUSTOMER_ID, cp.CUSTOMER_ID),
       inv.ACCOUNT_MANAGER_ID, am.ID, amn.FORMATTED_NAME,
       IFF(am.NAME ILIKE '%grandes contas%', 'Grandes contas', 'PME'), NULLIF(SPLIT_PART(am.NAME, ' - ', 2), ''),
       comp.NAME, COALESCE(q.QUOTES, 0), ql.LINES, q.ACCEPTED_EUR
FROM SID_ANALYTICS.COMMON.SALES_OPPORTUNITY so
CROSS JOIN cal
LEFT JOIN inv ON inv.SALES_OPPORTUNITY_ID = so.SALES_OPPORTUNITY_ID
LEFT JOIN seg sp ON sp.ROOT_ENTITY_ID = inv.PROSPECT_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER dc ON dc.CUSTOMER_ID = inv.CUSTOMER_ID
LEFT JOIN segname sn ON sn.SEGMENT_CODE = COALESCE(sp.SEGMENT_CODE, dc.SEGMENT_CODE)
LEFT JOIN SID_ANALYTICS.MARKET_SALES.PROSPECT pr ON pr.PROSPECT_ID = inv.PROSPECT_ID
LEFT JOIN cust cp ON cp.PARTY_ID = pr.PARTY_ID AND so.STATUS = 'Ganha'
LEFT JOIN SID_ANALYTICS.MARKET_SALES.SALES_AGENT am ON am.SALES_AGENT_ID = inv.ACCOUNT_MANAGER_ID
LEFT JOIN SID_CORE.ENGAGED_PARTY.INDIVIDUAL_NAME amn ON amn.INDIVIDUAL_ID = am.PARTY_ID
LEFT JOIN SID_ANALYTICS.MARKET_SALES.COMPETITOR comp ON comp.COMPETITOR_ID = inv.COMPETITOR_ID
LEFT JOIN q ON q.SALES_OPPORTUNITY_ID = so.SALES_OPPORTUNITY_ID
LEFT JOIN quote_lines ql ON ql.QUOTE_NUMBER = q.LAST_QUOTE_NUMBER
ORDER BY so.VALID_FOR_START_DATE_TIME;

-- -----------------------------------------------------------------------------
-- FCT_QUOTE: one row per quote version (SalesQuote and its CustomerQuote document).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_QUOTE (
    QUOTE_ID          NUMBER(38,0) NOT NULL COMMENT 'SID SalesQuote ID',
    QUOTE_NUMBER      VARCHAR      COMMENT 'Quote number, shared by the SalesQuote and the CustomerQuote, e.g. PROP-2025-016805-v3',
    OPPORTUNITY_ID    NUMBER(38,0) NOT NULL COMMENT 'Sales opportunity the quote was made for',
    DEAL_TYPE         VARCHAR      COMMENT 'Deal type of the opportunity: Novo cliente, Renovação, Retenção or Expansão',
    SEGMENT_CODE      VARCHAR      COMMENT 'Segment of the opportunity: SOHO, SME, CORP or PUB',
    SEGMENT           VARCHAR      COMMENT 'MarketSegment name of the opportunity',
    VERSION           NUMBER(3,0)  COMMENT 'Version of the quote within its opportunity (1, 2, 3)',
    QUOTE_TYPE        VARCHAR      COMMENT 'SalesQuoteSpecification: Proposta comercial, or the public procedure the proposal answers',
    QUOTE_DATE        DATE         NOT NULL COMMENT 'Day the quote was sent',
    QUOTE_MONTH       DATE         COMMENT 'Month the quote was sent; NULL before the reporting calendar starts',
    VALID_TO          DATE         COMMENT 'Last day the quote is valid (30 days SOHO/SME, 60 corporate, 66 in public procedures)',
    STATUS            VARCHAR      NOT NULL COMMENT 'Aceite, Rejeitada, Substituída, Expirada or Em análise',
    QUOTED_MRR_EUR    NUMBER(18,2) NOT NULL COMMENT 'Monthly value quoted, excluding VAT',
    LINES             NUMBER(9,0)  COMMENT 'Lines quoted',
    DISCOUNT_PCT      NUMBER(5,2)  COMMENT 'Discount on the list price, in percent, when the quote gave one',
    HAS_SIGN_UP_OFFER BOOLEAN      NOT NULL COMMENT 'TRUE when the quote includes the standard 25% off the first 6 months',
    ORDERS            NUMBER(9,0)  NOT NULL COMMENT 'Customer product orders the quote proposed',
    CONSTRAINT PK_FCT_QUOTE PRIMARY KEY (QUOTE_ID) RELY
) COMMENT = 'Quote versions (SalesQuote and CustomerQuote) with value, lines, discount, status and the orders they proposed'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), lines AS (
    SELECT cq.ID AS QUOTE_NUMBER, cq.DESCRIPTION, SUM(TRY_TO_NUMBER(it.QUANTITY)) AS LINES
    FROM SID_ANALYTICS.CUSTOMER.CUSTOMER_QUOTE cq
    JOIN SID_CORE.COMMON.BUSINESS_INTERACTION_ITEM it ON it.BUSINESS_INTERACTION_ID = cq.CUSTOMER_QUOTE_ID
    GROUP BY 1, 2
), ord AS (
    SELECT SALES_QUOTE_ID, COUNT(*) AS ORDERS FROM SID_CORE.CUSTOMER.CUSTOMER_PRODUCT_ORDER_PROPOSED_BY_SALES_QUOTE GROUP BY 1
)
SELECT q.SALES_QUOTE_ID, q.ID, q.SALES_OPPORTUNITY_ID, fo.DEAL_TYPE, fo.SEGMENT_CODE, fo.SEGMENT,
       TRY_TO_NUMBER(REGEXP_SUBSTR(q.ID, '-v([0-9]+)$', 1, 1, 'e', 1)), spec.NAME,
       q.VALID_FOR_START_DATE_TIME::DATE,
       IFF(DATE_TRUNC(month, q.VALID_FOR_START_DATE_TIME) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, q.VALID_FOR_START_DATE_TIME)::DATE, NULL),
       q.VALID_FOR_END_DATE_TIME::DATE, q.STATUS, q.VALUE, l.LINES,
       TRY_TO_NUMBER(REGEXP_SUBSTR(l.DESCRIPTION, 'desconto de ([0-9]+)% sobre o preço de tabela', 1, 1, 'e', 1)),
       COALESCE(l.DESCRIPTION LIKE '%25\\% de desconto nos primeiros 6 meses%' ESCAPE '\\', FALSE),
       COALESCE(o.ORDERS, 0)
FROM SID_ANALYTICS.CUSTOMER.SALES_QUOTE q
CROSS JOIN cal
JOIN SID_ANALYTICS.SEMANTIC.FCT_OPPORTUNITY fo ON fo.OPPORTUNITY_ID = q.SALES_OPPORTUNITY_ID
LEFT JOIN SID_CORE.COMMON.ROOT_ENTITY spec ON spec.ROOT_ENTITY_ID = q.SALES_QUOTE_SPECIFICATION_ID
LEFT JOIN lines l ON l.QUOTE_NUMBER = q.ID
LEFT JOIN ord o ON o.SALES_QUOTE_ID = q.SALES_QUOTE_ID
ORDER BY q.VALID_FOR_START_DATE_TIME;

-- -----------------------------------------------------------------------------
-- FCT_COMPETITOR_PRICE: one row per observation of a competitor's retail offer
-- (CompetitorIntelligence), with its characteristics and SnowTelco's comparable offering
-- at the list price in force that day, VAT included (23%, mainland) like the
-- competitor's. Before Floco's launch (3 Feb 2025) its offerings have no price.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_COMPETITOR_PRICE (
    OBSERVATION_ID         NUMBER(38,0) NOT NULL COMMENT 'SID CompetitorIntelligence ID',
    OBSERVATION_NUMBER     VARCHAR      COMMENT 'CompetitorIntelligence.ID, e.g. CI-00042',
    COMPETITOR             VARCHAR      NOT NULL COMMENT 'MEO, NOS, Vodafone, DIGI or Lycamobile',
    BRAND                  VARCHAR      COMMENT 'Brand of the offer: MEO, Uzo, NOS, Woo, Vodafone, Amigo, DIGI, NOWO, Lycamobile',
    OFFER                  VARCHAR      NOT NULL COMMENT 'Brand and offer name, e.g. DIGI Fibra 1Gbps',
    OFFER_TYPE             VARCHAR      COMMENT 'Internet fixa, Móvel pós-pago, Móvel pré-pago, Pacote 2P, Pacote 3P or Pacote 4P',
    VALID_FROM             DATE         NOT NULL COMMENT 'Day the price was observed (barometer edition, launch or price change)',
    VALID_TO               DATE         COMMENT 'Last day before the next observation of the offer, or before it disappeared; NULL while current',
    OBSERVED_MONTH         DATE         COMMENT 'Month of the observation',
    PRICE_EUR              NUMBER(10,2) NOT NULL COMMENT 'Monthly price, VAT included (DECO PROteste average over the loyalty period)',
    DATA_GB                NUMBER(10,1) COMMENT 'Mobile data allowance in GB; NULL when unlimited or no mobile',
    DOWNLOAD_MBPS          NUMBER(10,0) COMMENT 'Fixed broadband download speed',
    LOYALTY_MONTHS         NUMBER(3,0)  COMMENT 'Lock-in (fidelização) in months; 0 without',
    COMPARABLE_OFFERING_ID NUMBER(38,0) COMMENT 'SnowTelco or Floco offering it is compared with (CompetitorIntelligencePertainsTo)',
    SNOWTELCO_PRICE_EUR    NUMBER(10,2) COMMENT 'List price of the comparable offering that day, VAT included at 23%; NULL before it was launched',
    SOURCE                 VARCHAR      COMMENT 'Where the price was published, e.g. Barómetro de preços CNN Portugal / DECO PROteste',
    CONSTRAINT PK_FCT_COMPETITOR_PRICE PRIMARY KEY (OBSERVATION_ID) RELY
) COMMENT = 'Competitor retail offers over time (CompetitorIntelligence) against SnowTelco''s comparable offering'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), v AS (
    SELECT d.COMPETITOR_INTELLIGENCE_ID, ch.NAME AS CHARACTERISTIC, x.VALUE
    FROM SID_CORE.MARKET_SALES.COMPETITOR_INTELLIGENCE_DESCRIBED_BY_COMPETITOR_INTEL_CHARACTERISTIC_VALUE d
    JOIN SID_CORE.MARKET_SALES.COMPETITOR_INTEL_CHARACTERISTIC_VALUE x ON x.COMPETITOR_INTEL_CHARACTERISTIC_VALUE_ID = d.COMPETITOR_INTEL_CHARACTERISTIC_VALUE_ID
    JOIN SID_CORE.MARKET_SALES.COMPETITOR_INTEL_CHARACTERISTIC ch ON ch.COMPETITOR_INTEL_CHARACTERISTIC_ID = x.COMPETITOR_INTEL_CHARACTERISTIC_ID
), c AS (
    SELECT COMPETITOR_INTELLIGENCE_ID,
           MAX(IFF(CHARACTERISTIC = 'Preço mensal', TRY_TO_DOUBLE(VALUE), NULL)) AS PRICE_EUR,
           MAX(IFF(CHARACTERISTIC = 'Dados móveis', TRY_TO_DOUBLE(VALUE), NULL)) AS DATA_GB,
           MAX(IFF(CHARACTERISTIC = 'Velocidade de download', TRY_TO_DOUBLE(VALUE), NULL)) AS DOWNLOAD_MBPS,
           MAX(IFF(CHARACTERISTIC = 'Período de fidelização', TRY_TO_DOUBLE(VALUE), NULL)) AS LOYALTY_MONTHS,
           MAX(IFF(CHARACTERISTIC = 'Marca', VALUE, NULL)) AS BRAND,
           MAX(IFF(CHARACTERISTIC = 'Tipo de oferta', VALUE, NULL)) AS OFFER_TYPE_CODE
    FROM v GROUP BY 1
), price AS (
    SELECT vb.PRODUCT_OFFERING_ID, pr.PRICE, pr.VALID_FOR_START_DATE_TIME::DATE AS F, pr.VALID_FOR_END_DATE_TIME::DATE AS T
    FROM SID_CORE.COMMON.PRODUCT_OFFERING_SPECIFICATION_VALUED_BY vb
    JOIN SID_ANALYTICS.COMMON.RECURRING_PROD_OFFER_PRICE_CHARGE pr ON pr.RECURRING_PROD_OFFER_PRICE_CHARGE_ID = vb.PRODUCT_OFFERING_PRICE_ID
)
SELECT ci.COMPETITOR_INTELLIGENCE_ID, ci.ID, comp.NAME, c.BRAND, SPLIT_PART(ci.DESCRIPTION, ':', 1),
       DECODE(c.OFFER_TYPE_CODE, 'fixed_internet', 'Internet fixa', 'mobile_postpaid', 'Móvel pós-pago', 'mobile_prepaid', 'Móvel pré-pago',
              'bundle_2p', 'Pacote 2P', 'bundle_3p', 'Pacote 3P', 'bundle_4p', 'Pacote 4P', c.OFFER_TYPE_CODE),
       ci.VALID_FOR_START_DATE_TIME::DATE, ci.VALID_FOR_END_DATE_TIME::DATE,
       IFF(DATE_TRUNC(month, ci.VALID_FOR_START_DATE_TIME) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, ci.VALID_FOR_START_DATE_TIME)::DATE, NULL),
       c.PRICE_EUR, c.DATA_GB, c.DOWNLOAD_MBPS, c.LOYALTY_MONTHS, pt.PRODUCT_OFFERING_ID,
       ROUND(p.PRICE * 1.23, 2), src.CI_SOURCE
FROM SID_ANALYTICS.MARKET_SALES.COMPETITOR_INTELLIGENCE ci
CROSS JOIN cal
JOIN SID_CORE.MARKET_SALES.COMPETITOR_ANALYZED_USING au ON au.COMPETITOR_INTELLIGENCE_ID = ci.COMPETITOR_INTELLIGENCE_ID
JOIN SID_ANALYTICS.MARKET_SALES.COMPETITOR comp ON comp.COMPETITOR_ID = au.COMPETITOR_ID
LEFT JOIN c ON c.COMPETITOR_INTELLIGENCE_ID = ci.COMPETITOR_INTELLIGENCE_ID
LEFT JOIN SID_CORE.MARKET_SALES.COMPETITOR_INTELLIGENCE_PERTAINS_TO pt ON pt.COMPETITOR_INTELLIGENCE_ID = ci.COMPETITOR_INTELLIGENCE_ID
LEFT JOIN price p ON p.PRODUCT_OFFERING_ID = pt.PRODUCT_OFFERING_ID
     AND ci.VALID_FOR_START_DATE_TIME::DATE BETWEEN p.F AND COALESCE(p.T, '9999-12-31')
LEFT JOIN SID_CORE.MARKET_SALES.COMPETITOR_INTELLIGENCE_PARTY_ROLE src ON src.COMPETITOR_INTELLIGENCE_ID = ci.COMPETITOR_INTELLIGENCE_ID
ORDER BY ci.VALID_FOR_START_DATE_TIME;
