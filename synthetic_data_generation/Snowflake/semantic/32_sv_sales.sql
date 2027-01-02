-- =============================================================================
-- SV_SALES: SnowTelco sales on the SID-compliant model for Cortex Analyst and BI.
-- Leads and prospects (B2C acquisition, campaign responses, business requests), B2B
-- sales opportunities with their account managers, competitors and public procurement
-- procedures, quote versions, and competitor retail prices against SnowTelco's.
-- B2B account plans: what each business account holds against its segment, its next offer,
-- and the renewal risk of its main plan, with the test of that rule against the one before it.
-- CREATE OR REPLACE ... COPY GRANTS keeps the grants across runs (CREATE OR ALTER
-- cannot set the SID tags on the logical tables).
-- =============================================================================
CREATE OR REPLACE SEMANTIC VIEW SID_ANALYTICS.SEMANTIC.SV_SALES
  TABLES (
    months AS SID_ANALYTICS.SEMANTIC.DIM_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('calendar', 'period', 'mês', 'período')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Reporting months (October 2024 onwards). Leads count in the month of the first contact, deals in the month decided, quotes in the month sent, competitor prices in the month observed.',
    offerings AS SID_ANALYTICS.SEMANTIC.DIM_OFFERING PRIMARY KEY (OFFERING_ID)
      WITH SYNONYMS ('plans', 'tariffs', 'products', 'tarifários', 'ofertas', 'pacotes')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'ProductOfferingSpecification')
      COMMENT = 'SnowTelco and Floco offerings: the one a lead was interested in, or the one a competitor offer is compared with.',
    leads AS SID_ANALYTICS.SEMANTIC.FCT_LEAD PRIMARY KEY (LEAD_ID)
      WITH SYNONYMS ('sales leads', 'prospects', 'contactos comerciais', 'leads de vendas', 'potenciais clientes')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'SalesLead, Prospect')
      COMMENT = 'Sales leads (SalesLead) with their prospect role, source, segment, offering of interest, outcome and the order they became.',
    opportunities AS SID_ANALYTICS.SEMANTIC.FCT_OPPORTUNITY PRIMARY KEY (OPPORTUNITY_ID)
      WITH SYNONYMS ('deals', 'B2B deals', 'sales opportunities', 'oportunidades', 'negócios', 'concursos')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'SalesOpportunity')
      COMMENT = 'Business sales opportunities (SalesOpportunity): new customers, renewals, retention and expansions, with account manager, competitor and public procedure.',
    quotes AS SID_ANALYTICS.SEMANTIC.FCT_QUOTE PRIMARY KEY (QUOTE_ID)
      WITH SYNONYMS ('proposals', 'quotations', 'propostas', 'cotações')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'SalesQuote, CustomerQuote')
      COMMENT = 'Quote versions sent for the opportunities (SalesQuote with its CustomerQuote document).',
    competitor_prices AS SID_ANALYTICS.SEMANTIC.FCT_COMPETITOR_PRICE PRIMARY KEY (OBSERVATION_ID)
      WITH SYNONYMS ('competitor offers', 'market prices', 'price benchmark', 'preços da concorrência', 'ofertas concorrentes')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES', SID_CORE.GOVERNANCE.SID_ABE = 'CompetitorIntelligence, Competitor')
      COMMENT = 'Competitor retail offers over time (DECO PROteste price barometer editions, launches, price changes) against SnowTelco''s comparable offering.',
    customers AS SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER PRIMARY KEY (CUSTOMER_ID)
      WITH SYNONYMS ('clientes', 'customer accounts')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerPartyRoles, Party')
      COMMENT = 'SID Customer party roles with segment, market, brand and address: who campaigns reached and who belongs to Snow Pontos.',
    campaign_contacts AS SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_CONTACT PRIMARY KEY (CONTACT_ID)
      WITH SYNONYMS ('campaigns', 'marketing campaigns', 'campanhas')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES', SID_CORE.GOVERNANCE.SID_ABE = 'CommunicationInteraction')
      COMMENT = 'Marketing campaign contacts (e-mail, SMS, telemarketing) with their campaign, wave, response and the lead a response became.',
    loyalty_months AS SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_MONTH PRIMARY KEY (LOYALTY_ACCOUNT_ID, MONTH_START)
      WITH SYNONYMS ('loyalty programme', 'Snow Pontos', 'programa de fidelização')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY')
      COMMENT = 'Snow Pontos members by month: tier, joins and exits, points earned, redeemed and cancelled, and the balance at the month end.',
    loyalty_movements AS SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_MOVEMENT PRIMARY KEY (MOVEMENT_ID)
      WITH SYNONYMS ('points', 'rewards', 'pontos', 'resgates')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY')
      COMMENT = 'Snow Pontos points movements: points earned by reason, redemptions by reward and value, and cancellations when a member leaves.',
    account_plans AS SID_ANALYTICS.SEMANTIC.FCT_ACCOUNT_PLAN PRIMARY KEY (CUSTOMER_ID)
      WITH SYNONYMS ('account plan', 'account planning', 'B2B whitespace', 'plano de conta')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES', SID_CORE.GOVERNANCE.SID_ABE = 'SalesOpportunity, CustomerPartyRoles')
      COMMENT = 'Each active business account at the end of the data: what it holds of mobile, fixed bundles and IoT / M2M against its segment, the next offer to propose and its list-price potential, what it bills, its renewals and the risk its main plan''s commitment gives it, its churn score, its service (SLA breaches, tickets, outages) and its open deals.',

    renewal_risk_test AS SID_ANALYTICS.SEMANTIC.FCT_RENEWAL_RISK_TEST PRIMARY KEY (SNAPSHOT_MONTH, RULE_CODE, RISK_BAND)
      WITH SYNONYMS ('renewal risk backtest', 'teste do risco de renovação')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES', SID_CORE.GOVERNANCE.SID_ABE = 'SalesOpportunity, CustomerPartyRoles')
      COMMENT = 'Both renewal risk rules, the main plan''s commitment and the rule before it, on seven month ends against the business accounts that left by their own choice in the six months after.'
  )
  RELATIONSHIPS (
    leads_to_months AS leads (LEAD_MONTH) REFERENCES months,
    leads_to_offerings AS leads (OFFERING_ID) REFERENCES offerings,
    opportunities_to_months AS opportunities (CLOSE_MONTH) REFERENCES months,
    quotes_to_months AS quotes (QUOTE_MONTH) REFERENCES months,
    competitor_prices_to_months AS competitor_prices (OBSERVED_MONTH) REFERENCES months,
    competitor_prices_to_offerings AS competitor_prices (COMPARABLE_OFFERING_ID) REFERENCES offerings,
    campaign_contacts_to_customers AS campaign_contacts (CUSTOMER_ID) REFERENCES customers,
    campaign_contacts_to_months AS campaign_contacts (CONTACT_MONTH) REFERENCES months,
    loyalty_months_to_customers AS loyalty_months (CUSTOMER_ID) REFERENCES customers,
    loyalty_months_to_months AS loyalty_months (MONTH_START) REFERENCES months,
    loyalty_movements_to_customers AS loyalty_movements (CUSTOMER_ID) REFERENCES customers,
    loyalty_movements_to_months AS loyalty_movements (MONTH_START) REFERENCES months,
    account_plans_to_months AS account_plans (SNAPSHOT_MONTH) REFERENCES months,

    renewal_risk_test_to_months AS renewal_risk_test (SNAPSHOT_MONTH) REFERENCES months
  )
  FACTS (
    leads.days_to_close AS leads.DAYS_TO_CLOSE COMMENT = 'Days from the first contact to the conversion or the close',
    opportunities.deal_mrr_eur AS opportunities.MRR_EUR COMMENT = 'Monthly recurring value of the deal at list price, EUR excluding VAT',
    opportunities.deal_cycle_days AS opportunities.CYCLE_DAYS COMMENT = 'Days from opening to the decision',
    quotes.quote_mrr_eur AS quotes.QUOTED_MRR_EUR COMMENT = 'Monthly value quoted, EUR excluding VAT',
    quotes.quote_lines AS quotes.LINES COMMENT = 'Lines quoted',
    competitor_prices.competitor_price_eur AS competitor_prices.PRICE_EUR COMMENT = 'Competitor monthly price, EUR VAT included',
    competitor_prices.snowtelco_price_eur AS competitor_prices.SNOWTELCO_PRICE_EUR COMMENT = 'Comparable SnowTelco or Floco list price that day, EUR VAT included'
  )
  DIMENSIONS (
    months.month AS months.MONTH_START WITH SYNONYMS ('month start', 'mês') COMMENT = 'First day of the month',
    months.month_label AS months.MONTH_LABEL COMMENT = 'Month as YYYY-MM',
    months.quarter AS months.QUARTER WITH SYNONYMS ('trimestre') COMMENT = 'Quarter as YYYYQn, e.g. 2025Q1',
    months.year AS months.YEAR WITH SYNONYMS ('ano'),
    months.is_complete_month AS months.IS_COMPLETE COMMENT = 'FALSE for the current, partial month',

    offerings.offering AS offerings.OFFERING WITH SYNONYMS ('plan', 'tariff', 'tarifário', 'oferta') COMMENT = 'Commercial name, e.g. Snow 4 500, Floco 50 GB',
    offerings.offering_code AS offerings.OFFERING_CODE,
    offerings.offering_brand AS offerings.BRAND COMMENT = 'SnowTelco or Floco',
    offerings.offer_type AS offerings.OFFER_TYPE COMMENT = '1P, 2P, 3P, 4P, 5P, MOBILE_POSTPAID, MOBILE_PREPAID',
    offerings.product_family AS offerings.PRODUCT_FAMILY COMMENT = 'Pacote multiple play, Internet fixa, Móvel pós-pago or Móvel pré-pago',

    leads.lead_number AS leads.LEAD_NUMBER COMMENT = 'Lead number, e.g. LD-2025-0112681',
    leads.lead_source AS leads.SOURCE WITH SYNONYMS ('lead channel', 'origem', 'canal de origem')
      COMMENT = 'Loja, Formulário online, Televendas, Agente autorizado, Venda porta a porta, Pedido de empresa, Campanha por e-mail, Campanha por SMS or Campanha de telemarketing',
    leads.lead_source_group AS leads.SOURCE_GROUP
      COMMENT = 'Aquisição (would-be new customers), Campanha (responses of existing customers to a campaign) or Pedido empresarial (business requests that became an opportunity)',
    leads.lead_outcome AS leads.OUTCOME WITH SYNONYMS ('lead status', 'resultado') COMMENT = 'Convertida, Perdida or Em curso',
    leads.lead_lost_reason AS leads.LOST_REASON WITH SYNONYMS ('why lost', 'motivo de perda')
      COMMENT = 'Why a lost lead was lost, e.g. Preço, Sem resposta aos contactos, Ficou no operador atual, Escolheu outro operador, Sem cobertura de fibra na morada',
    leads.lead_segment AS leads.SEGMENT WITH SYNONYMS ('lead segment', 'segmento do lead')
      COMMENT = 'Residencial - pacotes fixos, Residencial - móvel pós-pago, Empresários em nome individual e micro empresas, Pequenas e médias empresas, Grandes empresas, Setor público',
    leads.lead_segment_code AS leads.SEGMENT_CODE COMMENT = 'RES_BUNDLE, RES_MOBILE, SOHO, SME, CORP or PUB',
    leads.lead_market AS leads.MARKET COMMENT = 'Residencial or Empresarial',
    leads.lead_date AS leads.LEAD_DATE COMMENT = 'Day of the first contact',
    leads.is_prospect_only AS leads.IS_PROSPECT_ONLY COMMENT = 'TRUE when the party behind the lead never became a customer',

    opportunities.opportunity_number AS opportunities.OPPORTUNITY_NUMBER COMMENT = 'Opportunity number, e.g. OP-2025-016805',
    opportunities.deal_type AS opportunities.DEAL_TYPE WITH SYNONYMS ('opportunity type', 'tipo de negócio')
      COMMENT = 'Novo cliente (new business), Renovação (contract renewal), Retenção (a customer about to leave) or Expansão (more lines for a customer)',
    opportunities.public_procedure AS opportunities.PUBLIC_PROCEDURE WITH SYNONYMS ('procurement procedure', 'procedimento de contratação')
      COMMENT = 'Public procurement procedure of a deal with a public body: Ajuste direto, Consulta prévia or Concurso público (Código dos Contratos Públicos)',
    opportunities.deal_status AS opportunities.STATUS WITH SYNONYMS ('deal outcome', 'estado da oportunidade') COMMENT = 'Ganha, Perdida or Em negociação',
    opportunities.deal_segment AS opportunities.SEGMENT WITH SYNONYMS ('deal segment', 'segmento')
      COMMENT = 'Empresários em nome individual e micro empresas, Pequenas e médias empresas, Grandes empresas or Setor público',
    opportunities.deal_segment_code AS opportunities.SEGMENT_CODE COMMENT = 'SOHO, SME, CORP or PUB',
    opportunities.account_manager AS opportunities.ACCOUNT_MANAGER WITH SYNONYMS ('sales rep', 'gestor de conta', 'comercial') COMMENT = 'Name of the SnowTelco account manager',
    opportunities.account_manager_code AS opportunities.ACCOUNT_MANAGER_CODE COMMENT = 'Account manager code, e.g. GC00097',
    opportunities.account_book AS opportunities.ACCOUNT_BOOK COMMENT = 'Grandes contas (corporate and public customers) or PME (small and medium businesses)',
    opportunities.sales_region AS opportunities.SALES_REGION COMMENT = 'NUTS II region of the account manager''s book, e.g. Norte, Grande Lisboa',
    opportunities.competitor AS opportunities.COMPETITOR WITH SYNONYMS ('rival', 'winning operator', 'concorrente')
      COMMENT = 'On a lost deal, the operator that won it; on a won new-business deal, the operator the customer left (MEO, NOS or Vodafone)',
    opportunities.deal_open_date AS opportunities.OPEN_DATE COMMENT = 'Day the opportunity was opened',
    opportunities.deal_close_date AS opportunities.CLOSE_DATE COMMENT = 'Day it was won or lost; NULL while in negotiation',

    quotes.quote_number AS quotes.QUOTE_NUMBER COMMENT = 'Quote number, e.g. PROP-2025-016805-v3',
    quotes.quote_type AS quotes.QUOTE_TYPE
      COMMENT = 'Proposta comercial, or Proposta em ajuste direto / consulta prévia / concurso público for public bodies',
    quotes.quote_status AS quotes.STATUS WITH SYNONYMS ('proposal status', 'estado da proposta')
      COMMENT = 'Aceite, Rejeitada, Substituída (replaced by a later version), Expirada or Em análise',
    quotes.quote_version AS quotes.VERSION COMMENT = 'Version of the quote within its opportunity: 1, 2 or 3',
    quotes.quote_deal_type AS quotes.DEAL_TYPE COMMENT = 'Deal type of the quote''s opportunity: Novo cliente, Renovação, Retenção or Expansão',
    quotes.quote_segment AS quotes.SEGMENT COMMENT = 'Segment of the quote''s opportunity',
    quotes.quote_date AS quotes.QUOTE_DATE COMMENT = 'Day the quote was sent',
    quotes.has_sign_up_offer AS quotes.HAS_SIGN_UP_OFFER COMMENT = 'TRUE when the quote includes the standard 25% off the first 6 months',

    competitor_prices.competitor_operator AS competitor_prices.COMPETITOR WITH SYNONYMS ('operator', 'operador') COMMENT = 'MEO, NOS, Vodafone, DIGI or Lycamobile',
    competitor_prices.competitor_brand AS competitor_prices.BRAND COMMENT = 'Brand: MEO, Uzo, NOS, Woo, Vodafone, Amigo, DIGI, NOWO or Lycamobile (Uzo, Woo and Amigo are the incumbents'' low-cost brands)',
    competitor_prices.competitor_offer AS competitor_prices.OFFER WITH SYNONYMS ('competitor plan', 'oferta concorrente') COMMENT = 'Brand and offer name, e.g. DIGI Fibra 1Gbps, NOS 4 5G',
    competitor_prices.competitor_offer_type AS competitor_prices.OFFER_TYPE
      COMMENT = 'Internet fixa, Móvel pós-pago, Móvel pré-pago, Pacote 2P, Pacote 3P or Pacote 4P',
    competitor_prices.price_valid_from AS competitor_prices.VALID_FROM COMMENT = 'Day the price was observed',
    competitor_prices.price_valid_to AS competitor_prices.VALID_TO COMMENT = 'Last day the observation holds; NULL while current',
    competitor_prices.data_gb AS competitor_prices.DATA_GB COMMENT = 'Mobile data allowance in GB; NULL when unlimited or no mobile',
    competitor_prices.download_mbps AS competitor_prices.DOWNLOAD_MBPS COMMENT = 'Fixed broadband download speed in Mbps',
    competitor_prices.loyalty_months AS competitor_prices.LOYALTY_MONTHS COMMENT = 'Lock-in (fidelização) in months; 0 without',
    competitor_prices.price_source AS competitor_prices.SOURCE COMMENT = 'Where the price was published',
    customers.customer_segment AS customers.SEGMENT COMMENT = 'Segment of the customer a campaign reached or the member is, e.g. Residencial - pacotes fixos',
    customers.customer_segment_code AS customers.SEGMENT_CODE COMMENT = 'RES_BUNDLE, RES_MOBILE, RES_PREPAID, SOHO, SME, CORP or PUB',
    customers.customer_market AS customers.MARKET COMMENT = 'Residencial or Empresarial',
    customers.customer_brand AS customers.BRAND COMMENT = 'SnowTelco or Floco',
    customers.customer_district AS customers.DISTRICT COMMENT = 'District of the customer''s address',
    campaign_contacts.campaign_code AS campaign_contacts.CAMPAIGN_CODE COMMENT = 'Campaign code, e.g. CMP-2025-03',
    campaign_contacts.campaign AS campaign_contacts.CAMPAIGN WITH SYNONYMS ('campaign name', 'campanha')
      COMMENT = 'Campaign name, e.g. Lançamento Floco, Black Friday 2025 - Snow 5 Max, Retenção fim de fidelização 2026',
    campaign_contacts.campaign_type AS campaign_contacts.CAMPAIGN_TYPE WITH SYNONYMS ('campaign goal', 'tipo de campanha')
      COMMENT = 'Aquisição (acquisition), Retenção (retention), Upsell or Fidelização (loyalty)',
    campaign_contacts.campaign_target AS campaign_contacts.TARGET
      COMMENT = 'Who the campaign was designed for: a segment code (RES_MOBILE, RES_BUNDLE, SME), OUT_OF_TERM (customers out of commitment) or ALL',
    campaign_contacts.campaign_offer_code AS campaign_contacts.OFFER_CODE COMMENT = 'Offering the campaign promotes, e.g. SC_4_1G',
    campaign_contacts.campaign_start AS campaign_contacts.CAMPAIGN_START COMMENT = 'First day of the campaign',
    campaign_contacts.campaign_end AS campaign_contacts.CAMPAIGN_END COMMENT = 'Last day of the campaign',
    campaign_contacts.campaign_wave AS campaign_contacts.WAVE COMMENT = 'Wave code, e.g. CMP-03-V1: one wave per channel',
    campaign_contacts.campaign_channel AS campaign_contacts.CHANNEL WITH SYNONYMS ('channel', 'canal') COMMENT = 'E-mail, SMS or Telemarketing',
    campaign_contacts.contact_date AS campaign_contacts.CONTACT_DATE COMMENT = 'Day of the contact',
    loyalty_months.loyalty_tier AS loyalty_months.TIER WITH SYNONYMS ('tier', 'nível') COMMENT = 'Bronze, Prata or Ouro (a member keeps its tier)',
    loyalty_movements.movement_type AS loyalty_movements.MOVEMENT_TYPE
      COMMENT = 'Ganho (points earned), Resgate (redeemed for a reward) or Anulação (cancelled when the member left)',
    loyalty_movements.movement_reason AS loyalty_movements.REASON WITH SYNONYMS ('reward', 'earn reason', 'prémio', 'motivo')
      COMMENT = 'For points earned: Faturação: pontos da fatura, Faturação: pontos a dobrar, Carregamentos: pontos do carregamento, Adesão: bónus de adesão, Indicação: bónus por amigo indicado or Saldo transitado; for a redemption the reward, e.g. Desconto em acessórios na Loja SnowTelco; Saída do programa for a cancellation',
    loyalty_movements.movement_tier AS loyalty_movements.TIER COMMENT = 'Tier of the member: Bronze, Prata or Ouro',

    account_plans.plan_customer_number AS account_plans.CUSTOMER_NUMBER COMMENT = 'Customer number of the account',
    account_plans.plan_account_name AS account_plans.ACCOUNT_NAME COMMENT = 'Business name of the account',
    account_plans.plan_segment AS account_plans.SEGMENT COMMENT = 'Business segment of the account',
    account_plans.plan_segment_code AS account_plans.SEGMENT_CODE COMMENT = 'SOHO, SME, CORP or PUB',
    account_plans.plan_district AS account_plans.DISTRICT COMMENT = 'District of the account''s address',
    account_plans.plan_account_manager AS account_plans.ACCOUNT_MANAGER COMMENT = 'Account manager of its latest business deal',
    account_plans.families_held AS account_plans.FAMILIES_HELD COMMENT = 'Business product families it holds, of the three (mobile, fixed bundles, IoT / M2M)',
    account_plans.next_family AS account_plans.NEXT_FAMILY WITH SYNONYMS ('next best offer', 'whitespace')
      COMMENT = 'Family to propose next: Móvel pós-pago, Pacote multiple play or IoT / M2M; NULL when it holds every family its peers hold',
    account_plans.next_offering AS account_plans.NEXT_OFFERING COMMENT = 'Offering of that family most held in its segment',
    account_plans.next_offering_code AS account_plans.NEXT_OFFERING_CODE COMMENT = 'Its code, e.g. SB_FIB1G_VOZ',
    account_plans.renewal_risk AS account_plans.RENEWAL_RISK WITH SYNONYMS ('renewal risk', 'risco de renovação')
      COMMENT = 'Alto (the main plan is out of its minimum term), Médio (its term ends within 6 months) or Baixo (later); within a band, take the accounts by plan_churn_probability',
    account_plans.months_to_renewal AS account_plans.MONTHS_TO_RENEWAL COMMENT = 'Months to the earliest end of a commitment in force',
    account_plans.has_sla_plan AS account_plans.HAS_SLA COMMENT = 'TRUE with a business SLA in force',
    account_plans.plan_sla_tier AS account_plans.SLA_TIER COMMENT = 'Ouro or Prata',

    account_plans.plan_main_term_state AS account_plans.MAIN_TERM_STATE WITH SYNONYMS ('commitment state', 'fidelização')
      COMMENT = 'The main plan on the snapshot date: Fora de fidelização, Termina em 6 meses or Em fidelização',
    account_plans.plan_main_commitment_end AS account_plans.MAIN_COMMITMENT_END COMMENT = 'End of the main plan''s current minimum term, or of its last one',
    account_plans.plan_churn_probability AS account_plans.CHURN_PROBABILITY
      COMMENT = 'The churn model''s risk of the account leaving in two months, when scored (SOHO and SME with profiling consent): order a band''s accounts by it',
    account_plans.plan_churn_decile AS account_plans.CHURN_DECILE COMMENT = 'Decile of that score, 10 the riskiest; NULL when not scored',
    renewal_risk_test.rrt_rule AS renewal_risk_test.RULE COMMENT = 'Fidelização do plano principal (the rule now) or Regra anterior',
    renewal_risk_test.rrt_rule_code AS renewal_risk_test.RULE_CODE COMMENT = 'FIDELIZACAO or ANTERIOR',
    renewal_risk_test.rrt_band AS renewal_risk_test.RISK_BAND COMMENT = 'Alto, Médio or Baixo',
    renewal_risk_test.rrt_band_order AS renewal_risk_test.BAND_ORDER COMMENT = '1 Alto, 2 Médio, 3 Baixo'
  )
  METRICS (
    leads.lead_count AS COUNT(leads.LEAD_ID) WITH SYNONYMS ('number of leads', 'leads', 'número de leads'),
    leads.converted_leads AS SUM(IFF(leads.OUTCOME = 'Convertida', 1, 0)) WITH SYNONYMS ('converted leads', 'leads convertidas'),
    leads.lost_leads AS SUM(IFF(leads.OUTCOME = 'Perdida', 1, 0)) WITH SYNONYMS ('lost leads', 'leads perdidas'),
    leads.open_leads AS SUM(IFF(leads.OUTCOME = 'Em curso', 1, 0)) COMMENT = 'Leads still being worked',
    leads.lead_conversion_rate AS SUM(IFF(leads.OUTCOME = 'Convertida', 1, 0)) / NULLIF(SUM(IFF(leads.OUTCOME IN ('Convertida', 'Perdida'), 1, 0)), 0)
      WITH SYNONYMS ('conversion rate', 'taxa de conversão')
      COMMENT = 'Converted leads over converted plus lost leads (open leads excluded), as a decimal',
    leads.lost_leads_per_sale AS SUM(IFF(leads.SOURCE_GROUP = 'Aquisição' AND leads.OUTCOME <> 'Convertida', 1, 0))
                                 / NULLIF(SUM(IFF(leads.SOURCE_GROUP = 'Aquisição' AND leads.OUTCOME = 'Convertida', 1, 0)), 0)
      COMMENT = 'Acquisition leads lost or still open per acquisition lead converted into a new customer',
    leads.prospects_reached AS COUNT(DISTINCT leads.PARTY_ID) COMMENT = 'Parties (people and organisations) behind the leads',
    leads.prospects_never_customers AS COUNT(DISTINCT IFF(leads.IS_PROSPECT_ONLY, leads.PARTY_ID, NULL))
      COMMENT = 'Parties behind the leads that never became customers',
    leads.avg_days_to_convert AS AVG(IFF(leads.OUTCOME = 'Convertida', leads.DAYS_TO_CLOSE, NULL))
      COMMENT = 'Average days from the first contact to the order, for converted leads',

    opportunities.opportunity_count AS COUNT(opportunities.OPPORTUNITY_ID) WITH SYNONYMS ('number of deals', 'oportunidades'),
    opportunities.won_deals AS SUM(IFF(opportunities.STATUS = 'Ganha', 1, 0)) WITH SYNONYMS ('deals won', 'negócios ganhos'),
    opportunities.lost_deals AS SUM(IFF(opportunities.STATUS = 'Perdida', 1, 0)) WITH SYNONYMS ('deals lost', 'negócios perdidos'),
    opportunities.open_deals AS SUM(IFF(opportunities.STATUS = 'Em negociação', 1, 0)) WITH SYNONYMS ('pipeline deals', 'em negociação'),
    opportunities.win_rate AS SUM(IFF(opportunities.STATUS = 'Ganha', 1, 0)) / NULLIF(SUM(IFF(opportunities.STATUS IN ('Ganha', 'Perdida'), 1, 0)), 0)
      WITH SYNONYMS ('win ratio', 'success rate', 'taxa de sucesso', 'taxa de ganho')
      COMMENT = 'Won deals over won plus lost deals (deals in negotiation excluded), as a decimal',
    opportunities.won_mrr_eur AS SUM(IFF(opportunities.STATUS = 'Ganha', opportunities.MRR_EUR, 0))
      WITH SYNONYMS ('won value', 'valor ganho') COMMENT = 'Monthly recurring value of won deals, EUR excluding VAT',
    opportunities.lost_mrr_eur AS SUM(IFF(opportunities.STATUS = 'Perdida', opportunities.MRR_EUR, 0))
      COMMENT = 'Monthly recurring value of lost deals, EUR excluding VAT',
    opportunities.pipeline_mrr_eur AS SUM(IFF(opportunities.STATUS = 'Em negociação', opportunities.MRR_EUR, 0))
      WITH SYNONYMS ('open pipeline', 'pipeline value', 'valor em pipeline') COMMENT = 'Monthly recurring value of deals in negotiation, EUR excluding VAT',
    opportunities.avg_sales_cycle_days AS AVG(IFF(opportunities.STATUS IN ('Ganha', 'Perdida'), opportunities.CYCLE_DAYS, NULL))
      WITH SYNONYMS ('sales cycle', 'ciclo de venda') COMMENT = 'Average days from opening to the decision, decided deals only',
    opportunities.avg_quote_versions AS AVG(opportunities.QUOTES) COMMENT = 'Average quote versions per opportunity',

    quotes.quote_count AS COUNT(quotes.QUOTE_ID) WITH SYNONYMS ('number of quotes', 'propostas enviadas'),
    quotes.accepted_quotes AS SUM(IFF(quotes.STATUS = 'Aceite', 1, 0)) WITH SYNONYMS ('propostas aceites'),
    quotes.rejected_quotes AS SUM(IFF(quotes.STATUS = 'Rejeitada', 1, 0)) WITH SYNONYMS ('propostas rejeitadas'),
    quotes.quote_acceptance_rate AS SUM(IFF(quotes.STATUS = 'Aceite', 1, 0)) / NULLIF(SUM(IFF(quotes.STATUS IN ('Aceite', 'Rejeitada'), 1, 0)), 0)
      COMMENT = 'Accepted quotes over accepted plus rejected (superseded, expired and pending versions excluded), as a decimal',
    quotes.quoted_mrr_total_eur AS SUM(quotes.QUOTED_MRR_EUR) COMMENT = 'Monthly value quoted, EUR excluding VAT',
    quotes.avg_discount_pct AS AVG(quotes.DISCOUNT_PCT) COMMENT = 'Average discount on the list price, in percent, over the quotes that gave one',
    quotes.lines_quoted AS SUM(quotes.LINES) COMMENT = 'Lines quoted',

    competitor_prices.price_observations AS COUNT(competitor_prices.OBSERVATION_ID) COMMENT = 'Competitor price observations',
    competitor_prices.avg_competitor_price_eur AS AVG(competitor_prices.PRICE_EUR)
      WITH SYNONYMS ('competitor price', 'average market price', 'preço médio da concorrência') COMMENT = 'Average competitor monthly price, EUR VAT included',
    competitor_prices.min_competitor_price_eur AS MIN(competitor_prices.PRICE_EUR) COMMENT = 'Lowest competitor monthly price, EUR VAT included',
    competitor_prices.avg_snowtelco_price_eur AS AVG(competitor_prices.SNOWTELCO_PRICE_EUR)
      COMMENT = 'Average list price of the comparable SnowTelco or Floco offering, EUR VAT included',
    competitor_prices.avg_price_gap_eur AS AVG(competitor_prices.SNOWTELCO_PRICE_EUR - competitor_prices.PRICE_EUR)
      WITH SYNONYMS ('price gap', 'price difference', 'diferença de preço')
      COMMENT = 'Average of SnowTelco price minus competitor price, EUR: positive when SnowTelco is dearer',
    campaign_contacts.campaign_contact_count AS COUNT(campaign_contacts.CONTACT_ID)
      WITH SYNONYMS ('campaign contacts', 'messages sent', 'contactos de campanha') COMMENT = 'Campaign contacts: e-mails and SMS sent, telemarketing calls made',
    campaign_contacts.customers_contacted AS COUNT(DISTINCT campaign_contacts.CUSTOMER_ID) COMMENT = 'Customers a campaign reached',
    campaign_contacts.campaign_responses AS COUNT_IF(campaign_contacts.IS_RESPONDED)
      WITH SYNONYMS ('responses', 'respostas') COMMENT = 'Contacts the customer responded to',
    campaign_contacts.campaign_leads AS COUNT(campaign_contacts.LEAD_ID) COMMENT = 'Responses that became a sales lead (FCT_LEAD, source group Campanha)',
    loyalty_months.loyalty_members NON ADDITIVE BY (months.month) AS COUNT_IF(loyalty_months.IS_MEMBER_AT_END)
      WITH SYNONYMS ('members', 'membros Snow Pontos') COMMENT = 'Snow Pontos members at the end of the period',
    loyalty_months.members_joined AS COUNT_IF(loyalty_months.IS_JOINED) COMMENT = 'Members who joined in the period',
    loyalty_months.members_left AS COUNT_IF(loyalty_months.IS_LEFT) COMMENT = 'Members who left in the period (with the customer)',
    loyalty_months.loyalty_points_earned AS SUM(loyalty_months.POINTS_EARNED) WITH SYNONYMS ('pontos ganhos') COMMENT = 'Points earned in the period',
    loyalty_months.loyalty_points_redeemed AS SUM(loyalty_months.POINTS_REDEEMED) WITH SYNONYMS ('pontos resgatados') COMMENT = 'Points redeemed for rewards in the period',
    loyalty_months.loyalty_points_cancelled AS SUM(loyalty_months.POINTS_CANCELLED) COMMENT = 'Points cancelled when members left',
    loyalty_months.points_outstanding NON ADDITIVE BY (months.month) AS SUM(loyalty_months.BALANCE_AT_END)
      WITH SYNONYMS ('points balance', 'points liability', 'saldo de pontos') COMMENT = 'Points held by members at the end of the period (points never expire)',
    loyalty_months.redeeming_members AS COUNT(DISTINCT IFF(loyalty_months.POINTS_REDEEMED > 0, loyalty_months.CUSTOMER_ID, NULL))
      COMMENT = 'Members who redeemed points in the period',
    loyalty_movements.movement_points AS SUM(loyalty_movements.POINTS) COMMENT = 'Points moved: group by movement_type and movement_reason',
    loyalty_movements.redemptions AS COUNT_IF(loyalty_movements.MOVEMENT_TYPE = 'Resgate') WITH SYNONYMS ('rewards redeemed') COMMENT = 'Redemptions in the period',
    loyalty_movements.redemption_value_eur AS SUM(loyalty_movements.VALUE_EUR)
      WITH SYNONYMS ('value of rewards', 'valor dos resgates') COMMENT = 'Value of the rewards redeemed, EUR (200 points per euro)',
    campaign_response_rate AS campaign_contacts.campaign_responses / NULLIF(campaign_contacts.campaign_contact_count, 0)
      WITH SYNONYMS ('response rate', 'taxa de resposta') COMMENT = 'Responses over campaign contacts, as a decimal',
    campaign_lead_rate AS campaign_contacts.campaign_leads / NULLIF(campaign_contacts.campaign_contact_count, 0)
      COMMENT = 'Leads over campaign contacts, as a decimal',
    redeeming_member_share AS loyalty_months.redeeming_members / NULLIF(loyalty_months.loyalty_members, 0)
      WITH SYNONYMS ('active members', 'membros ativos') COMMENT = 'Members who redeemed in the period over members at its end, as a decimal',

    account_plans.planned_accounts AS COUNT(account_plans.CUSTOMER_ID) COMMENT = 'Active business accounts in the plan',
    account_plans.accounts_with_next_offer AS COUNT(account_plans.NEXT_FAMILY) COMMENT = 'Accounts with a next offer to propose',
    account_plans.next_offer_potential_mrr AS SUM(account_plans.POTENTIAL_MRR_EUR) WITH SYNONYMS ('whitespace potential')
      COMMENT = 'One subscription of each next offer at its list price, EUR a month: a floor, not a forecast',
    account_plans.account_mrr AS SUM(account_plans.MRR_EUR) COMMENT = 'What the accounts billed in the latest complete month, EUR',
    account_plans.account_revenue_12m AS SUM(account_plans.REVENUE_12M_EUR) COMMENT = 'What the accounts billed in the 12 complete months to it, EUR',
    account_plans.avg_families_held AS AVG(account_plans.FAMILIES_HELD) COMMENT = 'Mean business product families held per account',
    account_plans.renewals_within_6m AS COUNT_IF(account_plans.MONTHS_TO_RENEWAL <= 6) COMMENT = 'Accounts with a commitment ending within 6 months',
    account_plans.high_risk_renewals AS COUNT_IF(account_plans.RENEWAL_RISK = 'Alto') WITH SYNONYMS ('at-risk renewals')
      COMMENT = 'Accounts at high renewal risk: their main plan is out of its minimum term',
    account_plans.renewal_fees_6m AS SUM(account_plans.RENEWAL_FEE_EUR) COMMENT = 'Monthly fees of the contracts whose commitment ends within 6 months, EUR',
    account_plans.accounts_with_sla_breach AS COUNT_IF(account_plans.SLA_BREACHES_12M > 0) COMMENT = 'Accounts with an SLA breach in the last 12 months',
    account_plans.open_deal_mrr AS SUM(account_plans.OPEN_DEALS_MRR_EUR) COMMENT = 'Monthly recurring revenue of the deals in negotiation, EUR',

    account_plans.main_renewals_6m AS COUNT_IF(account_plans.MAIN_TERM_STATE = 'Termina em 6 meses')
      COMMENT = 'Accounts whose main plan''s minimum term ends within 6 months (the Médio band)',
    account_plans.scored_accounts AS COUNT(account_plans.CHURN_PROBABILITY) COMMENT = 'Accounts the churn model scores',
    account_plans.avg_churn_probability AS AVG(account_plans.CHURN_PROBABILITY) COMMENT = 'Mean churn probability of the scored accounts (a decimal)',
    renewal_risk_test.rrt_accounts AS SUM(renewal_risk_test.ACCOUNTS) COMMENT = 'Business accounts active at the month ends, in the band',
    renewal_risk_test.rrt_leavers AS SUM(renewal_risk_test.LEFT_6M) COMMENT = 'Of them, left by their own choice in the six months after',
    renewal_risk_test.rrt_leave_rate AS SUM(renewal_risk_test.LEFT_6M) / NULLIF(SUM(renewal_risk_test.ACCOUNTS), 0) COMMENT = 'Share that left (a decimal)',
    renewal_risk_test.rrt_leaver_share AS SUM(renewal_risk_test.LEFT_6M) / NULLIF(SUM(renewal_risk_test.SNAPSHOT_LEFT), 0)
      COMMENT = 'The band''s share of all the accounts that left (a decimal): read by rule and band',
    renewal_risk_test.rrt_lift AS (SUM(renewal_risk_test.LEFT_6M) / NULLIF(SUM(renewal_risk_test.ACCOUNTS), 0))
                                  / NULLIF(SUM(renewal_risk_test.SNAPSHOT_LEFT) / NULLIF(SUM(renewal_risk_test.SNAPSHOT_ACCOUNTS), 0), 0)
      COMMENT = 'Its leave rate over that of every account: read by rule and band'
  )
  COMMENT = 'SnowTelco sales and marketing on a SID-compliant model: leads and prospects, B2B opportunities and quotes, account managers, competitors and their prices, B2B account plans and their renewal risk, marketing campaigns and the Snow Pontos loyalty programme.'
  AI_SQL_GENERATION 'account_plans is a snapshot of every active business account at the end of the data, related to the latest month: do not filter it by an earlier month. next_family is the business product family it lacks that most of its segment holds; next_offer_potential_mrr is one subscription at list price, a floor rather than a forecast. renewal_risk follows the main plan''s minimum term on the snapshot date: Alto out of it, Médio ending within 6 months (main_renewals_6m), Baixo later; within a band, take the accounts by plan_churn_probability, which only SOHO and SME accounts with profiling consent have. renewals_within_6m counts any commitment ending within 6 months, so it is not a part of a band. SLA breaches, tickets and outages are context: in the test they did not tell which accounts leave. renewal_risk_test is by month end (months.month_label) for the rules now and before: read rrt_leaver_share and rrt_lift by rrt_rule and rrt_band. Amounts are monthly recurring EUR: deal and quote values exclude VAT; competitor and SnowTelco prices in competitor_prices include VAT. Rates are decimals. win_rate is won over won plus lost deals; lead_conversion_rate is converted over converted plus lost leads; quote_acceptance_rate is accepted over accepted plus rejected quotes. months.month means the month of the first contact for leads, the month the deal was decided for opportunities (deals in negotiation have no month), the month sent for quotes and the month observed for competitor prices. New-business win rates are deal_type = ''Novo cliente''; renewals are almost always won because business churn is low. A lost deal''s competitor is the operator that won it; on a won new-business deal it is the operator the customer left. DIGI and Lycamobile sell only to consumers, so they appear only in competitor_prices. public_procedure is set only for public-sector deals. For a competitor''s price history, group by competitor_offer and price_valid_from. lost_leads_per_sale counts acquisition leads only. Campaigns: campaign_contacts holds every e-mail, SMS and telemarketing contact of the 10 marketing campaigns by contact month, with campaign_type (Aquisição, Retenção, Upsell, Fidelização) and campaign_channel; responses that became leads count in campaign_leads (the same leads have lead_source_group ''Campanha''). The telemarketing contacts are the calls of FCT_TELEMARKETING_CALL in SV_CARE: do not add them twice. Loyalty: loyalty_members and points_outstanding are month-end snapshots, so never sum them over months; loyalty_points_earned, loyalty_points_redeemed and the movements add up over months. Points never expire; a member''s points are cancelled when the customer leaves. A redemption is worth 200 points per euro.'
  AI_QUESTION_CATEGORIZATION 'This view covers B2B account planning (what each business account holds against its segment, the next offer, renewals and their risk (on the main plan''s commitment, with the test of that rule against the one before it), service history and open deals), and sales leads and prospects, conversion, B2B opportunities (new business, renewals, retention, expansions), win rates, account managers, public procurement procedures, quotes and discounts, competitors'' retail prices against SnowTelco, marketing campaigns (contacts, responses, leads) and the Snow Pontos loyalty programme (members, points earned and redeemed, rewards). It has no revenue or billing (use SV_REVENUE) and no customer, subscription or SIM counts or porting (use SV_CUSTOMER_BASE): say so for those questions. Customer orders by sales channel and seller (what each channel and agent actually sold and how fast it was delivered) are in SV_DELIVERY. Dealer commissions and the partners'' monthly statements are in SV_PARTNERS; campaign opt-outs (consents withdrawn in reply to a campaign) in SV_RISK.'
  AI_VERIFIED_QUERIES (
    vq_account_whitespace AS (
      QUESTION 'Which business segments have the most whitespace, and what should we propose to them?'
      VERIFIED_AT 1796601600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SALES METRICS account_plans.planned_accounts, account_plans.accounts_with_next_offer, account_plans.next_offer_potential_mrr, account_plans.avg_families_held DIMENSIONS account_plans.plan_segment, account_plans.next_family, account_plans.next_offering) ORDER BY next_offer_potential_mrr DESC NULLS LAST'
    ),
    vq_renewal_risk AS (
      QUESTION 'How many business accounts are at each renewal risk, segment by segment, and what do they bill?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SALES METRICS account_plans.planned_accounts, account_plans.high_risk_renewals, account_plans.main_renewals_6m, account_plans.account_mrr, account_plans.renewal_fees_6m DIMENSIONS account_plans.plan_segment, account_plans.renewal_risk) ORDER BY plan_segment, renewal_risk'
    ),
    vq_win_rate_by_segment AS (
      QUESTION 'What was the new-business win rate by segment in 2025?'
      VERIFIED_AT 1795737600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SALES METRICS won_deals, lost_deals, win_rate DIMENSIONS opportunities.deal_segment WHERE opportunities.deal_type = ''Novo cliente'' AND months.year = 2025) ORDER BY win_rate DESC'
    ),
    vq_lead_conversion_by_source AS (
      QUESTION 'How did lead conversion vary by source in 2025?'
      VERIFIED_AT 1795737600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SALES METRICS lead_count, converted_leads, lead_conversion_rate DIMENSIONS leads.lead_source WHERE months.year = 2025) ORDER BY lead_count DESC'
    ),
    vq_lost_deals_by_competitor AS (
      QUESTION 'Who won the business deals we lost in 2025, and why did we lose them?'
      VERIFIED_AT 1795737600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SALES METRICS lost_deals, lost_mrr_eur DIMENSIONS opportunities.competitor WHERE opportunities.deal_status = ''Perdida'' AND months.year = 2025) ORDER BY lost_deals DESC'
    ),
    vq_public_procedures AS (
      QUESTION 'Through which public procurement procedures did we win public contracts in 2025?'
      VERIFIED_AT 1795737600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SALES METRICS won_deals, won_mrr_eur DIMENSIONS opportunities.public_procedure WHERE opportunities.public_procedure IS NOT NULL AND opportunities.deal_status = ''Ganha'' AND months.year = 2025) ORDER BY won_deals DESC'
    ),
    vq_pipeline_by_manager AS (
      QUESTION 'What is the open pipeline by account manager?'
      VERIFIED_AT 1795737600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SALES METRICS open_deals, pipeline_mrr_eur DIMENSIONS opportunities.account_manager, opportunities.account_book WHERE opportunities.deal_status = ''Em negociação'') ORDER BY pipeline_mrr_eur DESC'
    ),
    vq_digi_prices AS (
      QUESTION 'How have DIGI''s prices changed since its launch?'
      VERIFIED_AT 1795737600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SALES METRICS avg_competitor_price_eur DIMENSIONS competitor_prices.competitor_offer, competitor_prices.price_valid_from WHERE competitor_prices.competitor_operator = ''DIGI'') ORDER BY competitor_offer, price_valid_from'
    ),
    vq_price_gap AS (
      QUESTION 'How do our prices compare with the competition by offer type in November 2026?'
      VERIFIED_AT 1795737600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SALES METRICS avg_competitor_price_eur, avg_snowtelco_price_eur, avg_price_gap_eur DIMENSIONS competitor_prices.competitor_offer_type, competitor_prices.competitor_operator WHERE months.month_label = ''2026-11'') ORDER BY competitor_offer_type, competitor_operator'
    ),
    vq_campaign_results AS (
      QUESTION 'How did each marketing campaign perform: contacts, responses, response rate and leads?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SALES METRICS campaign_contact_count, campaign_responses, campaign_response_rate, campaign_leads DIMENSIONS campaign_contacts.campaign_code, campaign_contacts.campaign, campaign_contacts.campaign_type) ORDER BY campaign_code'
    ),
    vq_campaign_channels_2025 AS (
      QUESTION 'Which campaign channel brought the best response rate in 2025?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SALES METRICS campaign_contact_count, campaign_response_rate, campaign_lead_rate DIMENSIONS campaign_contacts.campaign_channel WHERE months.year = 2025) ORDER BY campaign_response_rate DESC'
    ),
    vq_loyalty_by_tier AS (
      QUESTION 'How many Snow Pontos members did we have in each tier at the end of each quarter, and how many points did they hold?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SALES METRICS loyalty_members, points_outstanding DIMENSIONS months.quarter, loyalty_months.loyalty_tier) ORDER BY quarter, loyalty_tier'
    ),
    vq_rewards_2025 AS (
      QUESTION 'Which rewards did members redeem their points for in 2025, and what were they worth?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SALES METRICS redemptions, movement_points, redemption_value_eur DIMENSIONS loyalty_movements.movement_reason WHERE months.year = 2025 AND loyalty_movements.movement_type = ''Resgate'') ORDER BY redemption_value_eur DESC'
    ),

    vq_high_risk_accounts AS (
      QUESTION 'Which business accounts at high renewal risk should we call first?'
      VERIFIED_AT 1797984000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SALES METRICS account_plans.account_mrr DIMENSIONS account_plans.plan_customer_number, account_plans.plan_account_name, account_plans.plan_segment, account_plans.plan_main_commitment_end, account_plans.plan_churn_decile, account_plans.plan_churn_probability WHERE account_plans.renewal_risk = ''Alto'') ORDER BY plan_churn_probability DESC NULLS LAST, account_mrr DESC NULLS LAST LIMIT 20'
    ),
    vq_renewal_risk_test AS (
      QUESTION 'Which renewal risk rule picks the business accounts that leave within six months?'
      VERIFIED_AT 1797984000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SALES METRICS renewal_risk_test.rrt_accounts, renewal_risk_test.rrt_leavers, renewal_risk_test.rrt_leave_rate, renewal_risk_test.rrt_leaver_share, renewal_risk_test.rrt_lift DIMENSIONS renewal_risk_test.rrt_rule, renewal_risk_test.rrt_band_order, renewal_risk_test.rrt_band) ORDER BY rrt_rule, rrt_band_order'
    )
  )
  WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES')
  COPY GRANTS;
