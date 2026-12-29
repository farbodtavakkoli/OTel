-- =============================================================================
-- SV_PARTNERS: SnowTelco's partners on the SID-compliant model for Cortex Analyst and BI.
-- The partners and suppliers (dealers: authorised agents and door-to-door firms; international
-- roaming partners; national operators; the contact-centre outsourcer; installers and other
-- suppliers); every commission a dealer earns on a completed order and every clawback when the
-- customer leaves within 180 days; and the monthly settlements with partners (international
-- roaming, national interconnection, the dealers' commission statements and the contact-centre
-- supplier's invoices) with their lines: traffic with its volume and rate, commissions, clawbacks
-- and VAT, and the payments.
--
-- Every table relates to months by one path: commissions by the month of the activation (a
-- clawback by the month the customer left), settlements and their lines by the month of service
-- settled. CREATE OR REPLACE ... COPY GRANTS keeps the grants across runs (CREATE OR ALTER cannot
-- set the SID tags on the logical tables).
-- =============================================================================
CREATE OR REPLACE SEMANTIC VIEW SID_ANALYTICS.SEMANTIC.SV_PARTNERS
  TABLES (
    months AS SID_ANALYTICS.SEMANTIC.DIM_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('calendar', 'period', 'mês', 'período')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Reporting months (October 2024 onwards). Commissions count in the month of the activation, clawbacks in the month the customer left, settlements in the month of service settled.',
    customers AS SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER PRIMARY KEY (CUSTOMER_ID)
      WITH SYNONYMS ('clientes', 'customer accounts')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerPartyRoles, Party')
      COMMENT = 'SID Customer party roles with segment, market and address: the customers dealers sold to.',
    partners AS SID_ANALYTICS.SEMANTIC.DIM_PARTNER PRIMARY KEY (PARTNER_ID)
      WITH SYNONYMS ('dealers', 'suppliers', 'agents', 'parceiros', 'fornecedores', 'agentes')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'BusinessPartnerPartyRoles')
      COMMENT = 'Partners (dealers, roaming partners, national operators) and suppliers (the contact-centre outsourcer, installers, manufacturers, logistics), with type, country and area.',
    commissions AS SID_ANALYTICS.SEMANTIC.FCT_COMMISSION PRIMARY KEY (COMMISSION_ID)
      WITH SYNONYMS ('dealer commissions', 'sales commissions', 'clawbacks', 'comissões', 'estornos')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'MARKET_SALES')
      COMMENT = 'Commissions dealers earn on completed orders, and their clawbacks when the customer leaves within 180 days, by dealer, sales agent and plan.',
    settlements AS SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT PRIMARY KEY (SETTLEMENT_ID)
      WITH SYNONYMS ('partner settlements', 'statements', 'partner bills', 'liquidações', 'extratos')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Monthly settlements with partners: international roaming, national interconnection, dealer commission statements and the invoices of the contact-centre supplier and the field contractors, with their balances and payments.',
    wholesale_days AS SID_ANALYTICS.SEMANTIC.FCT_WHOLESALE_DAY PRIMARY KEY (WHOLESALE_USAGE_ID)
      WITH SYNONYMS ('TAP records', 'daily wholesale traffic', 'tráfego grossista diário')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'ProductUsage')
      COMMENT = 'Daily wholesale traffic with each roaming partner (TAP records through the clearing house) and national operator (interconnection), by direction and service, valued at the wholesale rate, with the settlement line a receivable day went on.',
    settlement_lines AS SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT_LINE PRIMARY KEY (LINE_ID)
      WITH SYNONYMS ('wholesale traffic', 'roaming traffic', 'interconnect traffic', 'linhas de liquidação')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'AppliedBusinessPartnerBillingRate')
      COMMENT = 'Settlement lines: roaming and interconnection traffic with its volume and rate, dealer commissions and clawbacks, contact-centre services and VAT.'
  )
  RELATIONSHIPS (
    commissions_to_partners AS commissions (PARTNER_ID) REFERENCES partners,
    commissions_to_customers AS commissions (CUSTOMER_ID) REFERENCES customers,
    commissions_to_months AS commissions (COMMISSION_MONTH) REFERENCES months,
    settlements_to_partners AS settlements (PARTNER_ID) REFERENCES partners,
    settlements_to_months AS settlements (SERVICE_MONTH) REFERENCES months,
    settlement_lines_to_partners AS settlement_lines (PARTNER_ID) REFERENCES partners,
    settlement_lines_to_months AS settlement_lines (SERVICE_MONTH) REFERENCES months,
    wholesale_days_to_partners AS wholesale_days (PARTNER_ID) REFERENCES partners,
    wholesale_days_to_months AS wholesale_days (TRAFFIC_MONTH) REFERENCES months
  )
  DIMENSIONS (
    months.month AS months.MONTH_START WITH SYNONYMS ('month start', 'mês') COMMENT = 'First day of the month',
    months.month_label AS months.MONTH_LABEL COMMENT = 'Month as YYYY-MM',
    months.quarter AS months.QUARTER WITH SYNONYMS ('trimestre') COMMENT = 'Quarter as YYYYQn, e.g. 2025Q1',
    months.year AS months.YEAR WITH SYNONYMS ('ano'),
    months.is_complete_month AS months.IS_COMPLETE COMMENT = 'FALSE for the current, partial month',

    customers.customer_segment AS customers.SEGMENT COMMENT = 'Segment of the customer a dealer sold to, e.g. Residencial - pacotes fixos',
    customers.customer_market AS customers.MARKET COMMENT = 'Residencial or Empresarial',

    partners.partner AS partners.PARTNER WITH SYNONYMS ('partner name', 'dealer', 'supplier', 'parceiro')
      COMMENT = 'Partner or supplier name, e.g. Agente SnowTelco Cascais 4, Proximus, Atalaia Contact',
    partners.partner_code AS partners.PARTNER_CODE COMMENT = 'Partner code: AGE- (authorised agent), VDI- (door-to-door), ROA- (roaming), OPN- (national operator), CCT-, INS-, FAB-, FOR-, LOG-',
    partners.partner_type AS partners.PARTNER_TYPE WITH SYNONYMS ('partner type', 'dealer type', 'tipo de parceiro')
      COMMENT = 'Agente autorizado, Empresa de venda porta a porta, Parceiro de roaming internacional, Operador nacional interligado, Prestador de serviços de contact center, Prestador de serviços técnicos (installers), Fabricante de terminais, Fornecedor de equipamento de cliente, Fornecedor de equipamento de rede or Prestador de serviços logísticos',
    partners.partner_role AS partners.ROLE COMMENT = 'Parceiro (a Partner role) or Fornecedor (a Supplier role)',
    partners.partner_description AS partners.DESCRIPTION COMMENT = 'What the partner does for SnowTelco',
    partners.partner_country AS partners.COUNTRY WITH SYNONYMS ('country', 'país') COMMENT = 'Country of a roaming partner, e.g. Bélgica',
    partners.roaming_zone AS partners.ROAMING_ZONE WITH SYNONYMS ('EU or non-EU', 'zona') COMMENT = 'UE/EEE or Fora da UE/EEE, for a roaming partner',
    partners.partner_area AS partners.AREA COMMENT = 'District of an authorised agent''s shop, or region of a door-to-door firm (Norte, Centro, Lisboa, Sul)',

    commissions.commission_number AS commissions.COMMISSION_NUMBER COMMENT = 'COM000086032 for a commission, EST000040816 for its clawback',
    commissions.commission_plan AS commissions.PLAN WITH SYNONYMS ('commission plan', 'plano de comissões') COMMENT = 'Commission plan name, or Estorno de comissão for a clawback',
    commissions.commission_plan_code AS commissions.PLAN_CODE
      COMMENT = 'COM_CONV (bundles with TV: 3 x the monthly fee), COM_FIBRA (fibre, 2.5 x), COM_MOV (mobile postpaid, 2 x), COM_PRE (EUR 5 per prepaid card) or ESTORNO (clawback); door-to-door firms earn 10% more',
    commissions.is_clawback AS commissions.IS_CLAWBACK COMMENT = 'TRUE for a clawback: 100% of the commission when the customer leaves within 90 days, 50% from 91 to 180',
    commissions.sold_offering AS commissions.OFFERING COMMENT = 'Offering sold, e.g. Snow 4 1 Giga',
    commissions.commission_date AS commissions.COMMISSION_DATE COMMENT = 'Activation day for a commission; the day the customer left for a clawback',

    settlements.settlement_number AS settlements.SETTLEMENT_NUMBER COMMENT = 'Settlement or invoice number',
    settlements.settlement_type AS settlements.SETTLEMENT_TYPE WITH SYNONYMS ('settlement type', 'tipo de liquidação')
      COMMENT = 'Roaming internacional, Interligação nacional, Comissões de agência (dealer statements), Contact center (the outsourcer''s invoices) or Serviços técnicos (the field contractors'' invoices)',
    settlements.settlement_status AS settlements.STATUS
      COMMENT = 'At the end of the data: Liquidado (settled), Faturado (invoiced, not yet due or paid) or Em atraso (overdue)',
    settlements.invoice_date AS settlements.INVOICE_DATE COMMENT = 'Day the settlement was invoiced (roaming 25 days after the month, interconnection 15, dealer statements on the 10th)',
    settlements.settlement_due_date AS settlements.DUE_DATE COMMENT = 'Day the settlement falls due',
    settlements.settlement_paid_date AS settlements.PAID_DATE COMMENT = 'Day the net balance was paid or received',

    settlement_lines.line_kind AS settlement_lines.LINE_KIND
      COMMENT = 'A receber (traffic charged to the partner), A pagar (traffic, commissions or services the partner charges), Estorno (clawbacks charged back to a dealer) or IVA',
    settlement_lines.traffic_direction AS settlement_lines.DIRECTION
      COMMENT = 'Entrada (the partner''s customers on SnowTelco''s network, or calls ending on it) or Saída (SnowTelco''s customers on the partner''s network, or calls ending there)',
    settlement_lines.traffic_service AS settlement_lines.SERVICE
      COMMENT = 'Dados, Voz or SMS for roaming; Terminação fixa or Terminação móvel for interconnection',
    settlement_lines.traffic_unit AS settlement_lines.UNIT COMMENT = 'GB, min or SMS',
    settlement_lines.line_settlement_type AS settlement_lines.SETTLEMENT_TYPE COMMENT = 'Type of the settlement the line belongs to',

    wholesale_days.traffic_type AS wholesale_days.TRAFFIC_TYPE COMMENT = 'Roaming internacional or Interligação nacional',
    wholesale_days.wholesale_direction AS wholesale_days.DIRECTION COMMENT = 'A receber (the partner pays SnowTelco) or A pagar (SnowTelco pays the partner)',
    wholesale_days.wholesale_service AS wholesale_days.SERVICE COMMENT = 'Dados, Voz, SMS, Terminação fixa or Terminação móvel',
    wholesale_days.traffic_date AS wholesale_days.TRAFFIC_DATE COMMENT = 'Day of the traffic',
    wholesale_days.is_traffic_settled AS wholesale_days.IS_SETTLED COMMENT = 'Receivables: TRUE when the day is on a settlement line'
  )
  METRICS (
    commissions.commissions_earned AS SUM(IFF(commissions.IS_CLAWBACK, 0, commissions.AMOUNT_EUR))
      WITH SYNONYMS ('commissions paid', 'comissões pagas') COMMENT = 'Commissions earned on orders activated in the period, EUR excluding VAT',
    commissions.clawback_eur AS -SUM(IFF(commissions.IS_CLAWBACK, commissions.AMOUNT_EUR, 0))
      WITH SYNONYMS ('commissions clawed back', 'valor estornado') COMMENT = 'Commissions clawed back in the period, when customers left within 180 days of activation, EUR (positive)',
    commissions.net_commissions AS SUM(commissions.AMOUNT_EUR) COMMENT = 'Commissions earned minus clawbacks in the period, EUR excluding VAT',
    commissions.commissioned_sales AS COUNT_IF(NOT commissions.IS_CLAWBACK)
      WITH SYNONYMS ('dealer sales', 'vendas comissionadas') COMMENT = 'Orders activated in the period that earned a dealer commission',
    commissions.clawback_count AS COUNT_IF(commissions.IS_CLAWBACK) WITH SYNONYMS ('number of clawbacks', 'estornos de comissão') COMMENT = 'Clawbacks in the period',
    commissions.avg_commission_eur AS AVG(IFF(commissions.IS_CLAWBACK, NULL, commissions.AMOUNT_EUR)) COMMENT = 'Mean commission per sale, EUR excluding VAT',
    commissions.avg_days_to_clawback AS AVG(commissions.DAYS_TO_CLAWBACK) COMMENT = 'Mean days from the activation to the customer leaving, over clawbacks',
    commissions.dealers_selling AS COUNT(DISTINCT IFF(commissions.IS_CLAWBACK, NULL, commissions.PARTNER_ID)) COMMENT = 'Dealers with at least one commissioned sale',
    commissions.agents_selling AS COUNT(DISTINCT IFF(commissions.IS_CLAWBACK, NULL, commissions.SALES_AGENT_ID)) COMMENT = 'Dealers'' sales agents with at least one commissioned sale',

    settlements.settlement_count AS COUNT(settlements.SETTLEMENT_ID) COMMENT = 'Settlements for the months of service in the period',
    settlements.net_settlement_eur AS SUM(settlements.NET_EUR)
      WITH SYNONYMS ('net settlement', 'partner balance', 'saldo das liquidações')
      COMMENT = 'Net balance from SnowTelco''s side, VAT included: positive when partners owe SnowTelco, negative when SnowTelco pays',
    settlements.amount_receivable AS SUM(settlements.RECEIVABLE_EUR)
      COMMENT = 'What partners owe SnowTelco: traffic charged to them and clawbacks charged back, EUR',
    settlements.amount_payable AS -SUM(settlements.PAYABLE_EUR)
      COMMENT = 'What SnowTelco owes partners before VAT: their traffic, dealer commissions and contact-centre services, EUR (positive)',
    settlements.settlement_vat AS -SUM(settlements.VAT_EUR) COMMENT = 'VAT on dealer statements and contact-centre invoices, EUR (positive)',
    settlements.unpaid_settlements AS COUNT_IF(settlements.PAID_DATE IS NULL) COMMENT = 'Settlements not yet paid or received at the end of the data',
    settlements.overdue_settlements AS COUNT_IF(settlements.STATUS = 'Em atraso') COMMENT = 'Settlements past their due date and unpaid at the end of the data',
    settlements.settlements_paid_late AS COUNT_IF(settlements.DAYS_LATE > 0) COMMENT = 'Settlements paid after their due date',
    settlements.avg_days_paid_late AS AVG(IFF(settlements.DAYS_LATE > 0, settlements.DAYS_LATE, NULL)) COMMENT = 'Mean days late, over settlements paid late',
    settlements.statement_sales AS SUM(settlements.SALES) COMMENT = 'Sales commissioned on the dealers'' monthly statements',
    settlements.statement_clawbacks AS SUM(settlements.CLAWBACKS) COMMENT = 'Clawbacks on the dealers'' monthly statements',

    settlement_lines.line_amount AS SUM(settlement_lines.AMOUNT_EUR) COMMENT = 'Amount of the lines, signed from SnowTelco''s side (receivable positive, payable negative), EUR',
    settlement_lines.inbound_roaming_gb AS SUM(IFF(settlement_lines.SETTLEMENT_TYPE = 'Roaming internacional' AND settlement_lines.DIRECTION = 'Entrada' AND settlement_lines.UNIT = 'GB', settlement_lines.VOLUME, 0))
      WITH SYNONYMS ('visitor roaming data', 'roaming in data') COMMENT = 'GB used by partners'' customers on SnowTelco''s network',
    settlement_lines.outbound_roaming_gb AS SUM(IFF(settlement_lines.SETTLEMENT_TYPE = 'Roaming internacional' AND settlement_lines.DIRECTION = 'Saída' AND settlement_lines.UNIT = 'GB', settlement_lines.VOLUME, 0))
      WITH SYNONYMS ('roaming out data') COMMENT = 'GB used by SnowTelco''s customers on partners'' networks',
    settlement_lines.inbound_roaming_minutes AS SUM(IFF(settlement_lines.SETTLEMENT_TYPE = 'Roaming internacional' AND settlement_lines.DIRECTION = 'Entrada' AND settlement_lines.UNIT = 'min', settlement_lines.VOLUME, 0))
      COMMENT = 'Voice minutes of partners'' customers on SnowTelco''s network',
    settlement_lines.outbound_roaming_minutes AS SUM(IFF(settlement_lines.SETTLEMENT_TYPE = 'Roaming internacional' AND settlement_lines.DIRECTION = 'Saída' AND settlement_lines.UNIT = 'min', settlement_lines.VOLUME, 0))
      COMMENT = 'Voice minutes of SnowTelco''s customers on partners'' networks',
    settlement_lines.inbound_roaming_revenue AS SUM(IFF(settlement_lines.SETTLEMENT_TYPE = 'Roaming internacional' AND settlement_lines.LINE_KIND = 'A receber', settlement_lines.AMOUNT_EUR, 0))
      WITH SYNONYMS ('wholesale roaming revenue', 'receita de roaming de visitantes') COMMENT = 'What roaming partners are charged for their customers'' traffic on SnowTelco''s network, EUR',
    settlement_lines.outbound_roaming_cost AS -SUM(IFF(settlement_lines.SETTLEMENT_TYPE = 'Roaming internacional' AND settlement_lines.LINE_KIND = 'A pagar', settlement_lines.AMOUNT_EUR, 0))
      WITH SYNONYMS ('wholesale roaming cost', 'custo de roaming') COMMENT = 'What roaming partners charge for SnowTelco''s customers'' traffic on their networks, EUR (positive)',
    settlement_lines.interconnect_minutes_in AS SUM(IFF(settlement_lines.SETTLEMENT_TYPE = 'Interligação nacional' AND settlement_lines.DIRECTION = 'Entrada', settlement_lines.VOLUME, 0))
      COMMENT = 'Minutes of other operators'' calls ending on SnowTelco''s network',
    settlement_lines.interconnect_minutes_out AS SUM(IFF(settlement_lines.SETTLEMENT_TYPE = 'Interligação nacional' AND settlement_lines.DIRECTION = 'Saída', settlement_lines.VOLUME, 0))
      COMMENT = 'Minutes of SnowTelco''s calls ending on other operators'' networks',

    clawback_rate AS commissions.clawback_count / NULLIF(commissions.commissioned_sales, 0)
      WITH SYNONYMS ('taxa de estorno') COMMENT = 'Clawbacks over commissioned sales in the same period, as a decimal (a clawback follows its sale by up to 180 days)',
    roaming_in_to_out_data_ratio AS settlement_lines.inbound_roaming_gb / NULLIF(settlement_lines.outbound_roaming_gb, 0)
      COMMENT = 'Inbound over outbound roaming data (GB): above 1 when visitors use more on SnowTelco''s network than its customers abroad',
    roaming_in_to_out_voice_ratio AS settlement_lines.inbound_roaming_minutes / NULLIF(settlement_lines.outbound_roaming_minutes, 0)
      COMMENT = 'Inbound over outbound roaming voice minutes',

    wholesale_days.wholesale_traffic_days AS COUNT(wholesale_days.WHOLESALE_USAGE_ID) COMMENT = 'Partner-days of traffic (one per partner, day, direction and service)',
    wholesale_days.receivable_traffic_eur AS SUM(IFF(wholesale_days.DIRECTION = 'A receber', wholesale_days.AMOUNT_EUR, 0))
      COMMENT = 'Value of the traffic the partners pay SnowTelco for, at the wholesale rate, EUR',
    wholesale_days.payable_traffic_eur AS SUM(IFF(wholesale_days.DIRECTION = 'A pagar', wholesale_days.AMOUNT_EUR, 0))
      COMMENT = 'Value of the traffic SnowTelco pays the partners for, at the wholesale rate, EUR',
    wholesale_days.settled_receivable_eur AS SUM(IFF(wholesale_days.DIRECTION = 'A receber' AND wholesale_days.IS_SETTLED, wholesale_days.AMOUNT_EUR, 0))
      COMMENT = 'Receivable traffic on a settlement line, EUR',
    wholesale_days.unsettled_receivable_eur AS SUM(IFF(wholesale_days.DIRECTION = 'A receber' AND NOT wholesale_days.IS_SETTLED, wholesale_days.AMOUNT_EUR, 0))
      WITH SYNONYMS ('unbilled wholesale traffic') COMMENT = 'Receivable traffic on no settlement line, EUR',
    wholesale_days.settlement_coverage_rate AS SUM(IFF(wholesale_days.DIRECTION = 'A receber' AND wholesale_days.IS_SETTLED, wholesale_days.AMOUNT_EUR, 0))
      / NULLIF(SUM(IFF(wholesale_days.DIRECTION = 'A receber', wholesale_days.AMOUNT_EUR, 0)), 0)
      COMMENT = 'Receivable traffic on a settlement line over all receivable traffic, as a decimal'
  )
  COMMENT = 'SnowTelco partners on a SID-compliant model: dealers and their commissions and clawbacks, and the monthly settlements with roaming partners, national operators, dealers, the contact-centre supplier and the field contractors.'
  AI_SQL_GENERATION 'Amounts are in EUR. Commissions exclude VAT; settlement balances include it on dealer statements and contact-centre invoices (roaming and interconnection carry no VAT). net_settlement_eur is signed from SnowTelco''s side: positive when partners owe SnowTelco (roaming visitors), negative when SnowTelco pays (dealers, the outsourcer); amount_receivable and amount_payable split it. months.month is the month of the activation for a commission, the month the customer left for a clawback, and the month of service settled for settlements and their lines. Dealers are partners with partner_type ''Agente autorizado'' or ''Empresa de venda porta a porta''; a commission pays a multiple of the monthly fee by plan (commission_plan_code), and a clawback returns 100% of it when the customer leaves within 90 days of activation, 50% from 91 to 180. clawback_rate compares clawbacks and sales of the same period. Settlement lines carry the traffic: filter settlement_lines.line_settlement_type for roaming or interconnection, and traffic_direction ''Entrada'' (partners'' customers on SnowTelco''s network) or ''Saída''. Text values are in Portuguese, e.g. settlement_type ''Roaming internacional'', settlement_status ''Liquidado'', roaming_zone ''UE/EEE''. Return ratios as decimals. wholesale_days is the daily traffic behind the roaming and interconnection settlement lines (TAP roaming days to September 2026, interconnection to October 2026), valued at the wholesale rate and positive in both directions; compare receivable_traffic_eur with the receivable settlement lines of the same partners and months to check that every day was invoiced.'
  AI_QUESTION_CATEGORIZATION 'This view covers SnowTelco''s partners and suppliers, the dealers'' commissions and clawbacks, and the monthly settlements with roaming partners, national operators, dealers, the contact-centre supplier and the field contractors, with their wholesale traffic and payments. Retail revenue and customer bills are in SV_REVENUE; what each sales channel sold and how fast it was delivered, and the installers'' work orders and visits, are in SV_DELIVERY; the outsourcer''s staff, service level and invoiced hours are in SV_CARE. It also has the daily wholesale traffic with each roaming partner and national operator, and whether each receivable day was settled.'
  AI_VERIFIED_QUERIES (
    vq_commissions_by_dealer_type AS (
      QUESTION 'How much did each type of dealer earn in commissions in 2025, and how much was clawed back?'
      VERIFIED_AT 1796169600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNERS METRICS commissions_earned, clawback_eur, commissioned_sales, clawback_count DIMENSIONS partners.partner_type WHERE months.year = 2025) ORDER BY commissions_earned DESC'
    ),
    vq_top_dealers AS (
      QUESTION 'Which dealers sold the most in 2025, and how often were their commissions clawed back?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNERS METRICS commissioned_sales, commissions_earned, clawback_rate DIMENSIONS partners.partner, partners.partner_type WHERE months.year = 2025) ORDER BY commissioned_sales DESC LIMIT 15'
    ),
    vq_clawbacks_by_offering AS (
      QUESTION 'Which offerings sold by dealers were most often clawed back in 2025?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNERS METRICS clawback_count, clawback_eur, avg_days_to_clawback DIMENSIONS commissions.sold_offering WHERE months.year = 2025 AND commissions.is_clawback) ORDER BY clawback_count DESC'
    ),
    vq_roaming_balance_by_zone AS (
      QUESTION 'What was our net roaming settlement with EU and non-EU partners in 2025?'
      VERIFIED_AT 1796169600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNERS METRICS net_settlement_eur, amount_receivable, amount_payable, settlement_count DIMENSIONS partners.roaming_zone WHERE months.year = 2025 AND settlements.settlement_type = ''Roaming internacional'') ORDER BY roaming_zone'
    ),
    vq_roaming_traffic_by_quarter AS (
      QUESTION 'How did inbound and outbound roaming traffic compare each quarter?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNERS METRICS inbound_roaming_gb, outbound_roaming_gb, roaming_in_to_out_data_ratio, roaming_in_to_out_voice_ratio DIMENSIONS months.quarter) ORDER BY quarter'
    ),
    vq_wholesale_traffic_settled AS (
      QUESTION 'Was all the wholesale traffic our partners owe us in 2025 put on a settlement line, by kind of traffic?'
      VERIFIED_AT 1796256000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNERS METRICS wholesale_days.receivable_traffic_eur, wholesale_days.settled_receivable_eur, wholesale_days.settlement_coverage_rate, wholesale_days.payable_traffic_eur DIMENSIONS wholesale_days.traffic_type WHERE months.year = 2025) ORDER BY receivable_traffic_eur DESC'
    ),
    vq_unpaid_settlements AS (
      QUESTION 'Which partner settlements were still unpaid or overdue at the end of the data?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNERS METRICS settlement_count, net_settlement_eur DIMENSIONS settlements.settlement_type, settlements.settlement_status WHERE settlements.settlement_status <> ''Liquidado'') ORDER BY settlement_type, settlement_status'
    )
  )
  COPY GRANTS;
