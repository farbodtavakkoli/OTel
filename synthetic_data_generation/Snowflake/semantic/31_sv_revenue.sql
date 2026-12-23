-- =============================================================================
-- SV_REVENUE: SnowTelco retail revenue on the SID-compliant model for Cortex Analyst and BI.
-- Billed revenue by line type (fees, activation, roaming, data packs, discounts,
-- credits, VAT), attributed to subscriptions and offerings, prepaid top-ups, and ARPU
-- per billed subscription-month (the ANACOM measure of revenue per bundle subscriber).
-- CREATE OR REPLACE ... COPY GRANTS keeps the grants across runs (CREATE OR ALTER
-- cannot set the SID tags on the logical tables).
-- =============================================================================
CREATE OR REPLACE SEMANTIC VIEW SID_ANALYTICS.SEMANTIC.SV_REVENUE
  TABLES (
    months AS SID_ANALYTICS.SEMANTIC.DIM_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('calendar', 'period', 'mês', 'período')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Reporting months. For bills, the month of service billed. Quarters are labelled 2025Q1.',
    customers AS SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER PRIMARY KEY (CUSTOMER_ID)
      WITH SYNONYMS ('clientes', 'customer accounts')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerPartyRoles, Party')
      COMMENT = 'SID Customer party roles with segment, market, brand and address.',
    offerings AS SID_ANALYTICS.SEMANTIC.DIM_OFFERING PRIMARY KEY (OFFERING_ID)
      WITH SYNONYMS ('plans', 'tariffs', 'products', 'tarifários', 'ofertas', 'pacotes')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'PRODUCT', SID_CORE.GOVERNANCE.SID_ABE = 'ProductOfferingSpecification')
      COMMENT = 'SID ProductOfferingSpecifications: brand, market, offer type, ANACOM bundle class, minimum term and list price.',
    bill_lines AS SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE PRIMARY KEY (BILL_LINE_ID, ALLOCATION_N)
      WITH SYNONYMS ('invoice lines', 'charges', 'billing', 'faturação', 'linhas de fatura')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'AppliedCustomerBillingRate, CustomerBill')
      COMMENT = 'Bill lines (AppliedCustomerBillingRate) of the monthly bill runs, attributed to the subscription and offering they charge.',
    topups AS SID_ANALYTICS.SEMANTIC.FCT_TOPUP PRIMARY KEY (TOPUP_ID)
      WITH SYNONYMS ('prepaid top-ups', 'recharges', 'carregamentos')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'PartyPayment')
      COMMENT = 'Prepaid top-ups (CustomerPayment that settles no bill), gross and net of the regional VAT rate.',
    customer_revenue_months AS SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_REVENUE_MONTH PRIMARY KEY (CUSTOMER_ID, MONTH_START)
      WITH SYNONYMS ('revenue per customer', 'account revenue', 'receita por cliente')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerBill')
      COMMENT = 'Billed revenue and top-ups per customer and month, excluding VAT, with the customer''s base and churn: for revenue per account and lifetime value.',
    bill_collections AS SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION PRIMARY KEY (BILL_ID)
      WITH SYNONYMS ('collections', 'receivables', 'cobranças', 'faturas a cobrar')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerBill')
      COMMENT = 'Issued bills by the month they fell due: payment and method, on time or late, dunning, suspension, write-off, and the credit rating on the due date.',
    collection_events AS SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_EVENT PRIMARY KEY (EVENT_ID)
      WITH SYNONYMS ('payments received', 'dunning', 'write-offs', 'pagamentos', 'abates')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER')
      COMMENT = 'Collection steps by the day they happened: bill payments, dunning cases opened, suspensions and write-offs.',
    rated_charges AS SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE PRIMARY KEY (RATED_USAGE_ID)
      WITH SYNONYMS ('rated usage', 'rated charges', 'revenue assurance', 'consumos tarifados')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'ProductUsage')
      COMMENT = 'Every charge the rating system priced outside the plan (non-EU roaming days, extra data packs, EU roaming surcharges) in the month of use, with the bill line that charged it or why none did: still to bill, prescribed after six months, or lost when the account closed.',
    plan_months AS SID_ANALYTICS.SEMANTIC.FCT_PLAN_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('plan', 'budget', 'targets', 'objetivos', 'plano anual')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE', SID_CORE.GOVERNANCE.SID_ABE = 'Goal')
      COMMENT = 'The annual plan''s monthly targets for the company KPIs (SID Goals), from January 2025; months before have none.',
    ra_controls AS SID_ANALYTICS.SEMANTIC.FCT_RA_CONTROL PRIMARY KEY (CONTROL_CODE)
      WITH SYNONYMS ('revenue assurance controls', 'controls', 'controlos de garantia de receita')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerBill')
      COMMENT = 'Six revenue assurance controls on SID, scored against the answer key of known defects (precision and recall), and the kinds of known defect no control on SID can see, with why.',
    ra_findings AS SID_ANALYTICS.SEMANTIC.FCT_RA_FINDING PRIMARY KEY (CONTROL_CODE, ITEM_ID)
      WITH SYNONYMS ('revenue assurance findings', 'leakage findings', 'achados')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerBill, ProductUsage')
      COMMENT = 'What each revenue assurance control found, item by item: the usage, billing account or party, its charge, whether revenue is lost and whether it is a known defect.',
    ra_roaming_gap AS SID_ANALYTICS.SEMANTIC.FCT_RA_ROAMING_GAP PRIMARY KEY (USAGE_DATE, COUNTRY)
      WITH SYNONYMS ('roaming gap', 'unrated roaming')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'ProductUsage')
      COMMENT = 'Per day and country outside the EU, the mobile lines the network saw there and the lines with a rated roaming day: the gap holds the TAP records not yet received.',

    collection_risks AS SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_RISK PRIMARY KEY (BILL_ID)
      WITH SYNONYMS ('collections early warning', 'bills at risk', 'open bills at risk', 'faturas em risco', 'risco de cobrança')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerBill')
      COMMENT = 'Collections early warning: every bill not yet due at the end of the data, with the model''s probability that it goes to dunning, its risk decile, the amount it is expected to send to dunning, the treatment proposed and the main reason.',
    collection_risk_reasons AS SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_REASON PRIMARY KEY (BILL_ID, REASON_RANK)
      WITH SYNONYMS ('risk reasons', 'why a bill is at risk')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerBill')
      COMMENT = 'Why each open bill is at risk: the three features that move its odds of dunning most, as factors on the odds (Shapley values), and the rest together.',
    collection_model_gains AS SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_GAIN PRIMARY KEY (MODEL, PCT_CONTACTED)
      WITH SYNONYMS ('gains curve', 'lift curve', 'dunning capture')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerBill')
      COMMENT = 'How much of the test bills'' dunning each ranking finds at every share of bills contacted: the model, the credit-rating rule collections uses today, and the ceiling (the generator''s own probability).',
    collection_model_drivers AS SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_DRIVER PRIMARY KEY (DRIVER_RANK)
      WITH SYNONYMS ('risk drivers', 'collections drivers', 'feature importance')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerBill')
      COMMENT = 'What drives the collections model: each feature''s share of the Shapley values over the test bills.',
    collection_model AS SID_ANALYTICS.SEMANTIC.COLLECTIONS_RISK_INFO PRIMARY KEY (MODEL_NAME)
      WITH SYNONYMS ('collections model', 'collections model quality')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerBill')
      COMMENT = 'The collections risk model in the Model Registry: what it learned from and how it ranks the test bills (AUC, dunning captured in the riskiest tenth) against the credit-rating rule and the ceiling.'
  )
  RELATIONSHIPS (
    bill_lines_to_customers AS bill_lines (CUSTOMER_ID) REFERENCES customers,
    bill_lines_to_offerings AS bill_lines (OFFERING_ID) REFERENCES offerings,
    bill_lines_to_months AS bill_lines (BILL_MONTH) REFERENCES months,
    topups_to_customers AS topups (CUSTOMER_ID) REFERENCES customers,
    topups_to_months AS topups (TOPUP_MONTH) REFERENCES months,
    customer_revenue_months_to_customers AS customer_revenue_months (CUSTOMER_ID) REFERENCES customers,
    customer_revenue_months_to_months AS customer_revenue_months (MONTH_START) REFERENCES months,
    bill_collections_to_customers AS bill_collections (CUSTOMER_ID) REFERENCES customers,
    bill_collections_to_months AS bill_collections (DUE_MONTH) REFERENCES months,
    collection_events_to_customers AS collection_events (CUSTOMER_ID) REFERENCES customers,
    collection_events_to_months AS collection_events (EVENT_MONTH) REFERENCES months,
    rated_charges_to_customers AS rated_charges (CUSTOMER_ID) REFERENCES customers,
    rated_charges_to_months AS rated_charges (USAGE_MONTH) REFERENCES months,
    plan_months_to_months AS plan_months (MONTH_START) REFERENCES months,
    ra_controls_to_months AS ra_controls (FOUND_MONTH) REFERENCES months,
    ra_findings_to_controls AS ra_findings (CONTROL_CODE) REFERENCES ra_controls,
    ra_roaming_gap_to_months AS ra_roaming_gap (MONTH_START) REFERENCES months,

    collection_risks_to_customers AS collection_risks (CUSTOMER_ID) REFERENCES customers,
    collection_risks_to_months AS collection_risks (ISSUE_MONTH) REFERENCES months,
    collection_risk_reasons_to_risks AS collection_risk_reasons (BILL_ID) REFERENCES collection_risks
  )
  FACTS (
    bill_lines.amount_eur AS bill_lines.AMOUNT_EUR
      COMMENT = 'EUR amount of the line as billed: VAT lines carry VAT, discounts and credits are negative',
    bill_lines.net_amount_eur AS IFF(bill_lines.IS_VAT, 0, bill_lines.AMOUNT_EUR)
      COMMENT = 'EUR amount excluding VAT (0 on VAT lines)',
    topups.topup_gross_eur AS topups.AMOUNT_GROSS_EUR COMMENT = 'Amount topped up, VAT included',
    topups.topup_net_eur AS topups.AMOUNT_NET_EUR COMMENT = 'Amount topped up, excluding VAT'
  )
  DIMENSIONS (
    months.month AS months.MONTH_START WITH SYNONYMS ('month start', 'billing month', 'mês') COMMENT = 'First day of the month',
    months.month_label AS months.MONTH_LABEL COMMENT = 'Month as YYYY-MM',
    months.month_name AS months.MONTH_NAME COMMENT = 'Month name in Portuguese (janeiro ... dezembro)',
    months.quarter AS months.QUARTER WITH SYNONYMS ('trimestre') COMMENT = 'Quarter as YYYYQn, e.g. 2025Q1',
    months.year AS months.YEAR WITH SYNONYMS ('ano'),
    months.is_complete_month AS months.IS_COMPLETE COMMENT = 'FALSE for the current, partial month',

    customers.segment AS customers.SEGMENT WITH SYNONYMS ('customer segment', 'segmento')
      COMMENT = 'Residencial - pacotes fixos, Residencial - móvel pós-pago, Residencial - pré-pago, Empresários em nome individual e micro empresas, Pequenas e médias empresas, Grandes empresas, Setor público',
    customers.market AS customers.MARKET WITH SYNONYMS ('B2C or B2B', 'consumer or business', 'mercado')
      COMMENT = 'Residencial (consumer, B2C) or Empresarial (business, B2B)',
    customers.brand AS customers.BRAND WITH SYNONYMS ('marca') COMMENT = 'SnowTelco or Floco',
    customers.value_tier AS customers.VALUE_TIER COMMENT = 'Platina, Ouro, Prata or Bronze',
    customers.district AS customers.DISTRICT WITH SYNONYMS ('distrito')
      COMMENT = 'One of the 18 mainland districts or Região Autónoma da Madeira / dos Açores',
    customers.region AS customers.REGION COMMENT = 'Continente, Madeira or Açores',
    customers.customer_number AS customers.CUSTOMER_NUMBER WITH SYNONYMS ('account number', 'número de cliente')
      COMMENT = 'Customer number: group by it (or by customers.account_name) for revenue per account',
    customers.account_name AS customers.ACCOUNT_NAME WITH SYNONYMS ('company name', 'business account', 'organisation', 'denominação social', 'nome da empresa')
      COMMENT = 'Legal name of an organisation customer (SME, CORP, PUB), e.g. RGC - Cerâmica, Lda.; NULL for individuals, sole traders (SOHO) included',
    customers.segment_code AS customers.SEGMENT_CODE COMMENT = 'RES_BUNDLE, RES_MOBILE, RES_PREPAID, SOHO, SME, CORP or PUB',

    offerings.offering AS offerings.OFFERING WITH SYNONYMS ('plan', 'tariff', 'tarifário', 'oferta') COMMENT = 'Commercial name, e.g. Snow 4 500, Floco 50 GB',
    offerings.offering_code AS offerings.OFFERING_CODE,
    offerings.offering_brand AS offerings.BRAND COMMENT = 'Brand of the offering: SnowTelco or Floco',
    offerings.offer_type AS offerings.OFFER_TYPE COMMENT = '1P, 2P, 3P, 4P, 5P, MOBILE_POSTPAID, MOBILE_PREPAID, MOBILE_POOL, M2M or ADDON',
    offerings.product_family AS offerings.PRODUCT_FAMILY
      COMMENT = 'Pacote multiple play, Internet fixa, Móvel pós-pago, Móvel pré-pago, IoT / M2M or Complemento',
    offerings.play_type AS offerings.PLAY_TYPE COMMENT = '1P to 5P for fixed and bundled offers',
    offerings.bundle_class AS offerings.BUNDLE_CLASS WITH SYNONYMS ('bundle type', 'multiple play class')
      COMMENT = 'ANACOM bundle class: 2P, 3P or 4P/5P; NULL when not a bundle',
    offerings.is_bundle AS offerings.IS_BUNDLE COMMENT = 'TRUE for multiple-play bundles (2P to 5P)',
    offerings.is_convergent AS offerings.IS_CONVERGENT COMMENT = 'TRUE for bundles that include mobile',
    offerings.minimum_term_months AS offerings.MINIMUM_TERM_MONTHS WITH SYNONYMS ('fidelização', 'lock-in') COMMENT = '24 or 0',

    bill_lines.line_type AS bill_lines.LINE_TYPE WITH SYNONYMS ('charge type', 'revenue type', 'tipo de linha')
      COMMENT = 'Mensalidades de serviços, Taxas de ativação, Roaming Zonas 2-4 (fora do roam like at home), Pacotes de dados adicionais, Descontos comerciais, Créditos e compensações, Acertos de faturação, Bonificações comerciais, Encargos de cessação antecipada, Sobretaxas de roaming na UE/EEE, IVA liquidado',
    bill_lines.line_type_code AS bill_lines.LINE_TYPE_CODE
      COMMENT = 'RS-MENS monthly fees, RS-ATIV activation fees, RS-ROAM roaming outside roam like at home, RS-DADOS extra data packs, RS-DESC discounts, RS-CRED service credits, RS-ACERTO corrections of disputed charges, RS-BONIF goodwill rebates, RS-PENAL early-termination fees, RS-SOBRETAXA EU roaming surcharges (fair use, permanent roaming), RS-IVA VAT',
    bill_lines.revenue_code AS bill_lines.REVENUE_CODE COMMENT = 'Ledger account of the line type',
    bill_lines.line_description AS bill_lines.DESCRIPTION WITH SYNONYMS ('invoice text')
      COMMENT = 'Text on the invoice line, e.g. Desconto de fidelização (26%), Crédito por indisponibilidade do serviço ... tempestade Kristin',
    bill_lines.roaming_zone AS bill_lines.ROAMING_ZONE COMMENT = 'Roaming tariff zone of a roaming line: Zona 2, Zona 3 or Zona 4',
    bill_lines.roaming_country AS bill_lines.ROAMING_COUNTRY WITH SYNONYMS ('country visited', 'país')
      COMMENT = 'Country of a roaming line, in Portuguese (Brasil, Estados Unidos, Suíça ...)',
    bill_lines.attribution AS bill_lines.ATTRIBUTION
      COMMENT = 'Direta (SID links the line to its subscription), Repartida (spread over the bill''s subscriptions by monthly fee) or Fatura (kept at bill level: VAT)',
    bill_lines.bill_date AS bill_lines.BILL_DATE COMMENT = 'Issue date of the bill',
    bill_lines.is_credit_note AS bill_lines.IS_CREDIT_NOTE
      COMMENT = 'TRUE for lines of a credit note, an off-cycle bill that corrects an earlier bill (counted in the month it was issued)',
    bill_lines.usage_month AS bill_lines.USAGE_MONTH WITH SYNONYMS ('month of use', 'mês de utilização')
      COMMENT = 'Month the usage on a roaming, data-pack or EU-surcharge line was used; NULL for other lines',
    bill_lines.is_prior_period_usage AS bill_lines.IS_PRIOR_PERIOD_USAGE
      WITH SYNONYMS ('late usage', 'usage from an earlier month', 'consumos de períodos anteriores')
      COMMENT = 'TRUE for a usage line billed after its month: roaming records that reached SnowTelco after the bill run of their month',
    topups.topup_channel AS topups.CHANNEL WITH SYNONYMS ('top-up channel', 'canal de carregamento') COMMENT = 'MB WAY, Multibanco or Payshop',
    topups.topup_date AS topups.TOPUP_DATE COMMENT = 'Day of the top-up',
    customer_revenue_months.revenue_tenure_band AS customer_revenue_months.TENURE_BAND WITH SYNONYMS ('tenure', 'antiguidade')
      COMMENT = 'Tenure on the snapshot date: < 1 ano, 1-2 anos, 2-5 anos, 5-10 anos or 10+ anos',
    bill_collections.collected_bill_number AS bill_collections.BILL_NUMBER COMMENT = 'Invoice number, e.g. FT 2025/06402906',
    bill_collections.payment_method AS bill_collections.PAYMENT_METHOD WITH SYNONYMS ('meio de pagamento', 'how customers pay')
      COMMENT = 'Débito Direto SEPA, Referência Multibanco, MB WAY, Cartão bancário or Transferência bancária: the method that paid, or the customer''s method for a bill not paid',
    bill_collections.collection_outcome AS bill_collections.OUTCOME WITH SYNONYMS ('payment status', 'estado da fatura')
      COMMENT = 'At the end of the data: Paga no prazo (paid on time), Paga com atraso (paid late), Em dívida (overdue, unpaid), Por vencer (not yet due) or Abatida (written off)',
    bill_collections.dunning_scenario AS bill_collections.DUNNING_SCENARIO
      COMMENT = 'Particulares (SMS and e-mail pre-notice at 10 days, suspension at 50 days) or Empresas (account manager and registered letter at 15 days, suspension at 90 days); still unpaid after 30 days of suspension, the contract ends and the debt is written off; NULL without dunning',
    bill_collections.credit_rating AS bill_collections.CREDIT_RATING WITH SYNONYMS ('credit risk', 'risk rating', 'risco de crédito')
      COMMENT = 'Customer''s credit risk rating on the due date: 1 (score 800 or more, lowest risk) to 5 (under 500, highest)',
    bill_collections.due_date AS bill_collections.DUE_DATE COMMENT = 'Payment due date',
    bill_collections.paid_date AS bill_collections.PAID_DATE COMMENT = 'Day the bill was paid; NULL while unpaid',
    collection_events.collection_step AS collection_events.EVENT_TYPE
      COMMENT = 'Pagamento (bill payment), Processo de cobrança (dunning case opened), Suspensão (service suspended) or Abate (write-off)',
    collection_events.collection_date AS collection_events.EVENT_DATE COMMENT = 'Day of the payment or dunning step',
    collection_events.step_payment_method AS collection_events.PAYMENT_METHOD COMMENT = 'Method of a payment',
    collection_events.step_dunning_scenario AS collection_events.DUNNING_SCENARIO COMMENT = 'Particulares or Empresas, for a dunning step',

    rated_charges.charge_kind AS rated_charges.CHARGE_KIND WITH SYNONYMS ('kind of charge', 'tipo de consumo')
      COMMENT = 'Roaming fora da UE (dia), Pacote de dados 5 GB or Sobretaxa de roaming na UE',
    rated_charges.charge_kind_code AS rated_charges.CHARGE_KIND_CODE COMMENT = 'UP-ROAM-DIA, UP-PACOTE-5GB or UP-SOBRETAXA-UE',
    rated_charges.billing_outcome AS rated_charges.BILLING_OUTCOME WITH SYNONYMS ('billing status', 'resultado da faturação')
      COMMENT = 'Faturado no mês, Faturado mais tarde, Por faturar (next bill still to come), Prescrito (more than six months late), Conta encerrada (the final bill went without it), Sem valor (rated at EUR 0.00) or Pré-pago (taken from the credit)',
    rated_charges.is_charge_billed AS rated_charges.IS_BILLED COMMENT = 'TRUE when a bill line charged it',
    rated_charges.is_revenue_leakage AS rated_charges.IS_REVENUE_LEAKAGE COMMENT = 'TRUE for a postpaid charge that will never be billed: prescribed or its account closed',
    rated_charges.is_prepaid_charge AS rated_charges.IS_PREPAID COMMENT = 'TRUE for a charge on a prepaid line, taken from its credit',
    rated_charges.rated_country AS rated_charges.COUNTRY WITH SYNONYMS ('roaming country') COMMENT = 'Roaming: country visited, e.g. Estados Unidos',
    rated_charges.rated_zone AS rated_charges.ROAMING_ZONE COMMENT = 'Roaming: tariff zone, e.g. Z2',
    rated_charges.rated_usage_date AS rated_charges.USAGE_DATE COMMENT = 'Day of the use',
    rated_charges.charge_bill_month AS rated_charges.BILL_MONTH COMMENT = 'Service month of the bill that charged it',

    ra_controls.ra_control_code AS ra_controls.CONTROL_CODE COMMENT = 'RA-01 to RA-06 for the controls; RA-X1 and RA-X2 for the defects no control on SID can see',
    ra_controls.ra_control AS ra_controls.CONTROL WITH SYNONYMS ('control', 'controlo')
      COMMENT = 'Faturado mais tarde, Por faturar após fatura, Prescrito, Após a fatura final, Conta órfã, Cliente duplicado; Roaming ainda não recebido and Roaming pré-pago tardio for what no control can see',
    ra_controls.ra_checks AS ra_controls.CHECKS COMMENT = 'What the control checks, or why no control on SID can see it',
    ra_controls.ra_is_detectable AS ra_controls.IS_DETECTABLE COMMENT = 'FALSE for the kinds of known defect no control on SID can see',
    ra_controls.ra_target_types AS ra_controls.TARGET_DEFECT_TYPES COMMENT = 'Types of known defect the row targets, comma separated',
    ra_findings.ra_finding_month AS ra_findings.ITEM_MONTH COMMENT = 'Usage controls: the month of use',
    ra_findings.ra_item_table AS ra_findings.ITEM_TABLE COMMENT = 'SID table of the item found',
    ra_findings.ra_is_leakage AS ra_findings.IS_LEAKAGE COMMENT = 'TRUE when the revenue is lost (time-barred, or after the final bill)',
    ra_findings.ra_is_known_defect AS ra_findings.IS_IN_ANSWER_KEY COMMENT = 'TRUE when the item is a known defect of the answer key',
    ra_roaming_gap.gap_country AS ra_roaming_gap.COUNTRY COMMENT = 'Country outside the EU, as SID names it (Portuguese)',
    ra_roaming_gap.gap_date AS ra_roaming_gap.USAGE_DATE COMMENT = 'Day',

    collection_risks.risk_bill_number AS collection_risks.BILL_NUMBER COMMENT = 'Invoice number of an open bill',
    collection_risks.risk_due_date AS collection_risks.DUE_DATE COMMENT = 'Its due date, after the end of the data',
    collection_risks.risk_payment_method AS collection_risks.PAYMENT_METHOD COMMENT = 'Payment method of the open bill',
    collection_risks.risk_credit_rating AS collection_risks.CREDIT_RATING COMMENT = 'Credit rating on the day it was issued, 1 (lowest risk) to 5',
    collection_risks.risk_decile AS collection_risks.RISK_DECILE WITH SYNONYMS ('risk band', 'decil de risco')
      COMMENT = '1 (least likely to go to dunning) to 10 (most likely), by the test bills'' bands',
    collection_risks.risk_treatment AS collection_risks.TREATMENT WITH SYNONYMS ('treatment', 'next collections action', 'tratamento')
      COMMENT = 'Plano de pagamento (a payment plan, when the customer already has overdue bills), Débito direto (offer direct debit), Lembrete (a reminder before the due date) or Nenhuma; only the riskiest tenth gets one',
    collection_risks.risk_top_reason AS collection_risks.TOP_REASON COMMENT = 'The feature that raises the bill''s odds of dunning most',
    collection_risks.risk_overdue_bills AS collection_risks.OVERDUE_BILLS COMMENT = 'Other bills of the customer still unpaid past their due date when this one was issued',
    collection_risk_reasons.reason_rank AS collection_risk_reasons.REASON_RANK COMMENT = '1 to 3 by how much the feature moves the odds, 4 the rest together',
    collection_risk_reasons.reason_feature AS collection_risk_reasons.FEATURE COMMENT = 'Feature the model reads, or OTHER',
    collection_risk_reasons.reason_value AS collection_risk_reasons.VALUE_TEXT COMMENT = 'The value in words, for a text feature',
    collection_model_gains.gain_ranking AS collection_model_gains.MODEL COMMENT = 'Modelo (the model), Regra atual (the credit-rating rule) or Teto (the ceiling)',
    collection_model_gains.gain_pct_contacted AS collection_model_gains.PCT_CONTACTED COMMENT = 'Share of the test bills contacted, most at risk first, in per cent (1 to 100)',
    collection_model_drivers.driver_rank AS collection_model_drivers.DRIVER_RANK,
    collection_model_drivers.driver_feature AS collection_model_drivers.FEATURE COMMENT = 'Feature the model reads, e.g. AVG_DAYS_LATE_6M (mean days late over six months), PAYMENT_METHOD, LATE_SHARE_12M',
    collection_model.collections_model_name AS collection_model.MODEL_NAME COMMENT = 'Model in the Model Registry'
  )
  METRICS (
    bill_lines.net_billed_revenue AS SUM(bill_lines.net_amount_eur)
      WITH SYNONYMS ('billed revenue', 'postpaid revenue', 'receita faturada', 'faturação líquida')
      COMMENT = 'Billed revenue in EUR excluding VAT: fees + activation + roaming + data packs + early-termination fees + EU roaming surcharges + discounts + credits + corrections + rebates',
    bill_lines.gross_billed_amount AS SUM(bill_lines.amount_eur)
      WITH SYNONYMS ('billed amount incl. VAT', 'total invoiced', 'total faturado')
      COMMENT = 'Amount invoiced in EUR, VAT included',
    bill_lines.vat_billed AS SUM(IFF(bill_lines.IS_VAT, bill_lines.amount_eur, 0))
      WITH SYNONYMS ('VAT', 'IVA')
      COMMENT = 'VAT invoiced in EUR (23% mainland, 22% Madeira, 16% Azores)',
    bill_lines.recurring_revenue AS SUM(IFF(bill_lines.LINE_TYPE_CODE = 'RS-MENS', bill_lines.amount_eur, 0))
      WITH SYNONYMS ('monthly fees', 'subscription fees', 'mensalidades')
      COMMENT = 'Monthly fees in EUR excluding VAT, before discounts',
    bill_lines.activation_fee_revenue AS SUM(IFF(bill_lines.LINE_TYPE_CODE = 'RS-ATIV', bill_lines.amount_eur, 0))
      WITH SYNONYMS ('activation fees', 'taxas de ativação')
      COMMENT = 'Activation fees in EUR excluding VAT',
    bill_lines.roaming_revenue AS SUM(IFF(bill_lines.LINE_TYPE_CODE = 'RS-ROAM', bill_lines.amount_eur, 0))
      WITH SYNONYMS ('roaming charges', 'receita de roaming')
      COMMENT = 'Retail roaming charges in EUR excluding VAT for use outside roam like at home (zones 2 to 4)',
    bill_lines.data_pack_revenue AS SUM(IFF(bill_lines.LINE_TYPE_CODE = 'RS-DADOS', bill_lines.amount_eur, 0))
      WITH SYNONYMS ('extra data packs', 'pacotes de dados')
      COMMENT = 'Extra data packs in EUR excluding VAT',
    bill_lines.early_termination_fees AS SUM(IFF(bill_lines.LINE_TYPE_CODE = 'RS-PENAL', bill_lines.amount_eur, 0))
      WITH SYNONYMS ('exit fees', 'cancellation fees', 'encargos de cessação', 'penalizações')
      COMMENT = 'Early-termination fees in EUR excluding VAT, on the final bill of a contract ended during its lock-in (Lei 16/2022 art. 136.º)',
    bill_lines.prior_period_roaming AS SUM(IFF(bill_lines.IS_PRIOR_PERIOD_USAGE, bill_lines.amount_eur, 0))
      WITH SYNONYMS ('late roaming charges', 'roaming billed late', 'roaming de períodos anteriores')
      COMMENT = 'Roaming charges in EUR excluding VAT for usage of an earlier month than the bill (part of roaming_revenue)',
    bill_lines.eu_roaming_surcharges AS SUM(IFF(bill_lines.LINE_TYPE_CODE = 'RS-SOBRETAXA', bill_lines.amount_eur, 0))
      WITH SYNONYMS ('fair use surcharges', 'roaming surcharges', 'sobretaxas de roaming')
      COMMENT = 'EU/EEA roaming surcharges in EUR excluding VAT: data above the fair-use limit after the alert, or permanent roaming after the warning',
    bill_lines.discounts AS SUM(IFF(bill_lines.LINE_TYPE_CODE = 'RS-DESC', bill_lines.amount_eur, 0))
      WITH SYNONYMS ('discounts given', 'descontos')
      COMMENT = 'Discounts in EUR (negative): retention and sign-up discounts',
    bill_lines.credits AS SUM(IFF(bill_lines.LINE_TYPE_CODE = 'RS-CRED', bill_lines.amount_eur, 0))
      WITH SYNONYMS ('compensation', 'service credits', 'créditos', 'compensações')
      COMMENT = 'Credits in EUR (negative): service unavailability compensation (Lei 16/2022) and SLA credits',
    bill_lines.billing_corrections AS SUM(IFF(bill_lines.LINE_TYPE_CODE = 'RS-ACERTO', bill_lines.amount_eur, 0))
      WITH SYNONYMS ('dispute adjustments', 'bill corrections', 'acertos de faturação')
      COMMENT = 'Corrections in EUR (negative) of charges billed wrongly, after an upheld dispute, on the next bill or a credit note',
    bill_lines.goodwill_rebates AS SUM(IFF(bill_lines.LINE_TYPE_CODE = 'RS-BONIF', bill_lines.amount_eur, 0))
      WITH SYNONYMS ('goodwill credits', 'bonificações')
      COMMENT = 'Goodwill rebates in EUR (negative) given in reply to a dispute',
    bill_lines.bills_issued AS COUNT(DISTINCT IFF(bill_lines.IS_CREDIT_NOTE, NULL, bill_lines.CUSTOMER_BILL_ID))
      WITH SYNONYMS ('invoices', 'number of bills', 'faturas')
      COMMENT = 'Monthly customer bills issued, credit notes excluded',
    bill_lines.credit_notes_issued AS COUNT(DISTINCT IFF(bill_lines.IS_CREDIT_NOTE, bill_lines.CUSTOMER_BILL_ID, NULL))
      WITH SYNONYMS ('credit notes', 'notas de crédito')
      COMMENT = 'Credit notes issued to correct earlier bills',
    bill_lines.billed_subscription_months AS COUNT(DISTINCT IFF(bill_lines.IS_CREDIT_NOTE, NULL, bill_lines.SUBSCRIPTION_ID), bill_lines.BILL_MONTH)
      WITH SYNONYMS ('subscriber months', 'billed subscriptions')
      COMMENT = 'Subscription-months charged on a bill (credit notes charge none): the ARPU denominator',
    bill_lines.arpu_eur AS SUM(IFF(bill_lines.SUBSCRIPTION_ID IS NULL, 0, bill_lines.net_amount_eur))
                           / NULLIF(COUNT(DISTINCT IFF(bill_lines.IS_CREDIT_NOTE, NULL, bill_lines.SUBSCRIPTION_ID), bill_lines.BILL_MONTH), 0)
      WITH SYNONYMS ('ARPU', 'average revenue per user', 'receita média por cliente', 'receita média por subscritor')
      COMMENT = 'Net billed revenue (EUR, excl. VAT) per billed subscription-month: the ANACOM revenue per bundle subscriber when grouped by bundle class',
    bill_lines.average_bill_eur AS SUM(IFF(bill_lines.IS_CREDIT_NOTE, 0, bill_lines.amount_eur))
                                   / NULLIF(COUNT(DISTINCT IFF(bill_lines.IS_CREDIT_NOTE, NULL, bill_lines.CUSTOMER_BILL_ID)), 0)
      WITH SYNONYMS ('average invoice', 'fatura média')
      COMMENT = 'Average monthly bill in EUR, VAT included, credit notes excluded',

    topups.prepaid_revenue AS SUM(topups.topup_net_eur)
      WITH SYNONYMS ('prepaid revenue', 'receita pré-paga')
      COMMENT = 'Prepaid top-ups in EUR excluding VAT',
    topups.prepaid_topups_gross AS SUM(topups.topup_gross_eur)
      WITH SYNONYMS ('top-up value', 'valor carregado')
      COMMENT = 'Prepaid top-ups in EUR, VAT included',
    topups.topup_count AS COUNT(topups.TOPUP_ID)
      WITH SYNONYMS ('number of top-ups', 'número de carregamentos'),
    topups.customers_topping_up AS COUNT(DISTINCT topups.CUSTOMER_ID)
      COMMENT = 'Prepaid customers who topped up in the period',

    customer_revenue_months.account_revenue AS SUM(customer_revenue_months.BILLED_NET_EUR + customer_revenue_months.TOPUP_NET_EUR)
      WITH SYNONYMS ('revenue per account', 'revenue by customer', 'receita por cliente', 'receita por conta')
      COMMENT = 'Billed revenue plus prepaid top-ups, excluding VAT, from the per-customer table (equal to retail_revenue): group by customers.customer_number or customers.account_name for revenue per account',
    customer_revenue_months.revenue_customer_months AS COUNT_IF(customer_revenue_months.IS_ACTIVE_AT_END)
      COMMENT = 'Customer-months: customers active at each month end, added over the months of the period',
    customer_revenue_months.revenue_customers_at_start AS COUNT_IF(customer_revenue_months.IS_ACTIVE_AT_START)
      COMMENT = 'Customers active at the start of each month, added over the months of the period',
    customer_revenue_months.revenue_customers_churned AS COUNT_IF(customer_revenue_months.IS_CHURNED)
      COMMENT = 'Customers who left in the period',

    bill_collections.bills_due AS COUNT(bill_collections.BILL_ID)
      WITH SYNONYMS ('bills falling due', 'faturas vencidas') COMMENT = 'Bills that fell due in the period',
    bill_collections.amount_due AS SUM(bill_collections.AMOUNT_EUR) COMMENT = 'Amount of the bills that fell due, VAT included',
    bill_collections.bills_paid_on_time AS COUNT_IF(bill_collections.IS_PAID_ON_TIME)
      COMMENT = 'Bills paid by the due date (a direct debit: collected at its first presentation)',
    bill_collections.bills_paid_late AS COUNT_IF(bill_collections.OUTCOME = 'Paga com atraso') COMMENT = 'Bills paid after the due date',
    bill_collections.bills_overdue AS COUNT_IF(bill_collections.OUTCOME = 'Em dívida')
      WITH SYNONYMS ('unpaid bills', 'faturas em dívida') COMMENT = 'Bills past their due date and unpaid at the end of the data, not written off',
    bill_collections.amount_overdue AS SUM(IFF(bill_collections.OUTCOME = 'Em dívida', bill_collections.AMOUNT_EUR, 0))
      COMMENT = 'Amount of those bills, VAT included',
    bill_collections.direct_debit_bills AS COUNT_IF(bill_collections.PAYMENT_METHOD = 'Débito Direto SEPA') COMMENT = 'Bills collected by direct debit',
    bill_collections.failed_direct_debits AS COUNT_IF(bill_collections.PAYMENT_METHOD = 'Débito Direto SEPA'
                                                       AND (bill_collections.PAID_DATE IS NULL OR bill_collections.IS_DD_SECOND_PRESENTATION))
      COMMENT = 'Direct debits that failed at the first presentation: paid at the second, or not at all',
    bill_collections.bills_in_dunning AS COUNT_IF(bill_collections.HAS_DUNNING_CASE)
      WITH SYNONYMS ('dunning cases', 'processos de cobrança') COMMENT = 'Bills due in the period that went to dunning',
    bill_collections.bills_suspended AS COUNT_IF(bill_collections.SUSPENDED_DATE IS NOT NULL) COMMENT = 'Bills due in the period for which service was suspended',
    bill_collections.bills_written_off AS COUNT_IF(bill_collections.WRITTEN_OFF_DATE IS NOT NULL) COMMENT = 'Bills due in the period that were written off',
    bill_collections.amount_written_off AS SUM(COALESCE(bill_collections.WRITE_OFF_EUR, 0))
      COMMENT = 'Amount written off from the bills due in the period (by due month; written_off_eur dates it by the write-off)',
    bill_collections.avg_days_late AS AVG(IFF(bill_collections.OUTCOME = 'Paga com atraso', bill_collections.DAYS_LATE, NULL))
      COMMENT = 'Mean days from the due date to the payment, over bills paid late',

    collection_events.payments_received AS SUM(IFF(collection_events.EVENT_TYPE = 'Pagamento', collection_events.AMOUNT_EUR, 0))
      WITH SYNONYMS ('cash collected', 'recebimentos') COMMENT = 'Bill payments received in the period, VAT included',
    collection_events.bill_payments AS COUNT_IF(collection_events.EVENT_TYPE = 'Pagamento') COMMENT = 'Bill payments received in the period',
    collection_events.dunning_cases_opened AS COUNT_IF(collection_events.EVENT_TYPE = 'Processo de cobrança')
      COMMENT = 'Dunning cases opened in the period (10 days after an unpaid due date, 15 for business customers)',
    collection_events.service_suspensions AS COUNT_IF(collection_events.EVENT_TYPE = 'Suspensão') COMMENT = 'Services suspended for an unpaid bill in the period',
    collection_events.write_offs AS COUNT_IF(collection_events.EVENT_TYPE = 'Abate') COMMENT = 'Bills written off in the period',
    collection_events.written_off_eur AS SUM(IFF(collection_events.EVENT_TYPE = 'Abate', collection_events.AMOUNT_EUR, 0))
      WITH SYNONYMS ('bad debt', 'dívida abatida', 'incobráveis') COMMENT = 'Amount written off in the period, VAT included',

    revenue_per_customer_month AS customer_revenue_months.account_revenue / NULLIF(customer_revenue_months.revenue_customer_months, 0)
      WITH SYNONYMS ('average revenue per customer', 'ARPC', 'receita por cliente e mês')
      COMMENT = 'Revenue (billed and top-ups, excluding VAT) per customer and month: account_revenue over customer-months',
    monthly_churn_rate AS customer_revenue_months.revenue_customers_churned / NULLIF(customer_revenue_months.revenue_customers_at_start, 0)
      COMMENT = 'Customers who left per customer at the start of a month: the average monthly churn rate of the period, as a decimal',
    expected_lifetime_months AS customer_revenue_months.revenue_customers_at_start / NULLIF(customer_revenue_months.revenue_customers_churned, 0)
      WITH SYNONYMS ('customer lifetime', 'tempo de vida esperado') COMMENT = 'Months a customer is expected to stay: one over the monthly churn rate',
    revenue_lifetime_value AS (customer_revenue_months.account_revenue / NULLIF(customer_revenue_months.revenue_customer_months, 0))
                            * (customer_revenue_months.revenue_customers_at_start / NULLIF(customer_revenue_months.revenue_customers_churned, 0))
      WITH SYNONYMS ('lifetime value', 'LTV', 'CLV', 'valor do cliente')
      COMMENT = 'Revenue a customer brings over its expected lifetime: revenue per customer-month times expected lifetime months, in EUR excluding VAT. Revenue, not margin: SID holds no costs',
    on_time_payment_rate AS bill_collections.bills_paid_on_time / NULLIF(bill_collections.bills_due, 0)
      WITH SYNONYMS ('paid on time', 'pagamentos no prazo') COMMENT = 'Bills paid on time over bills due, as a decimal',
    direct_debit_failure_rate AS bill_collections.failed_direct_debits / NULLIF(bill_collections.direct_debit_bills, 0)
      WITH SYNONYMS ('failed direct debits', 'débitos diretos falhados') COMMENT = 'Direct debits that failed at the first presentation over direct-debit bills due, as a decimal',
    direct_debit_share AS bill_collections.direct_debit_bills / NULLIF(bill_collections.bills_due, 0)
      COMMENT = 'Bills collected by direct debit over bills due, as a decimal',
    dunning_rate AS bill_collections.bills_in_dunning / NULLIF(bill_collections.bills_due, 0)
      COMMENT = 'Bills that went to dunning over bills due, as a decimal',
    write_off_rate AS bill_collections.amount_written_off / NULLIF(bill_collections.amount_due, 0)
      WITH SYNONYMS ('bad debt ratio', 'taxa de incobráveis') COMMENT = 'Amount written off over the amount due, by due month, as a decimal',
    retail_revenue AS bill_lines.net_billed_revenue + topups.prepaid_revenue
      WITH SYNONYMS ('total revenue', 'service revenue', 'receita total', 'receitas retalhistas')
      COMMENT = 'Retail revenue in EUR excluding VAT: net billed revenue plus prepaid top-ups',

    rated_charges.rated_charge_count AS COUNT(rated_charges.RATED_USAGE_ID) COMMENT = 'Charges rated outside the plan',
    rated_charges.rated_amount AS SUM(rated_charges.AMOUNT_EUR) WITH SYNONYMS ('rated revenue', 'valor tarifado') COMMENT = 'Amount rated, EUR excluding VAT, prepaid included',
    rated_charges.postpaid_rated_amount AS SUM(IFF(rated_charges.IS_PREPAID, 0, rated_charges.AMOUNT_EUR)) COMMENT = 'Amount rated on postpaid lines, EUR excluding VAT',
    rated_charges.billed_rated_amount AS SUM(IFF(rated_charges.IS_BILLED, rated_charges.AMOUNT_EUR, 0)) COMMENT = 'Rated amount that a bill line charged',
    rated_charges.billed_late_amount AS SUM(IFF(rated_charges.BILLING_OUTCOME = 'Faturado mais tarde', rated_charges.AMOUNT_EUR, 0))
      COMMENT = 'Rated amount billed on a later bill than its month''s (TAP records that came after the bill run)',
    rated_charges.pending_rated_amount AS SUM(IFF(rated_charges.BILLING_OUTCOME = 'Por faturar', rated_charges.AMOUNT_EUR, 0))
      COMMENT = 'Rated postpaid amount whose bill is still to come at the end of the data',
    rated_charges.prescribed_amount AS SUM(IFF(rated_charges.BILLING_OUTCOME = 'Prescrito', rated_charges.AMOUNT_EUR, 0))
      COMMENT = 'Rated amount that can no longer be charged: the next bill came more than six months after the use (Lei 23/96)',
    rated_charges.closed_account_amount AS SUM(IFF(rated_charges.BILLING_OUTCOME = 'Conta encerrada', rated_charges.AMOUNT_EUR, 0))
      COMMENT = 'Rated amount lost because the customer left and the final bill went out without it',
    rated_charges.revenue_leakage_amount AS SUM(IFF(rated_charges.IS_REVENUE_LEAKAGE, rated_charges.AMOUNT_EUR, 0))
      WITH SYNONYMS ('leakage', 'fuga de receita') COMMENT = 'Rated postpaid amount that will never be billed: prescribed or lost with a closed account',
    rated_charges.leaked_charges AS COUNT_IF(rated_charges.IS_REVENUE_LEAKAGE) COMMENT = 'Rated postpaid charges that will never be billed',
    rated_charges.billing_completeness_rate AS SUM(IFF(rated_charges.IS_BILLED, rated_charges.AMOUNT_EUR, 0))
      / NULLIF(SUM(IFF(rated_charges.IS_BILLED OR rated_charges.IS_REVENUE_LEAKAGE, rated_charges.AMOUNT_EUR, 0)), 0)
      WITH SYNONYMS ('billing completeness', 'taxa de faturação') COMMENT = 'Rated postpaid amount billed over the amount billed or lost (charges still to bill left out), as a decimal',
    rated_charges.billing_completeness_pct AS 100 * SUM(IFF(rated_charges.IS_BILLED, rated_charges.AMOUNT_EUR, 0))
      / NULLIF(SUM(IFF(rated_charges.IS_BILLED OR rated_charges.IS_REVENUE_LEAKAGE, rated_charges.AMOUNT_EUR, 0)), 0)
      COMMENT = 'billing_completeness_rate in per cent, for showing to two decimals (leakage is a few hundredths of a per cent)',
    rated_charges.prepaid_rated_amount AS SUM(IFF(rated_charges.IS_PREPAID, rated_charges.AMOUNT_EUR, 0)) COMMENT = 'Rated amount taken from prepaid credit',
    plan_months.retail_revenue_plan AS SUM(plan_months.RETAIL_REVENUE_TARGET) WITH SYNONYMS ('revenue target', 'budgeted revenue', 'objetivo de receita')
      COMMENT = 'The annual plan''s retail revenue target for the period (billed revenue and prepaid top-ups, EUR excluding VAT): compare with retail_revenue',

    ra_controls.ra_controls_run AS COUNT_IF(ra_controls.IS_DETECTABLE) COMMENT = 'Revenue assurance controls run on SID',
    ra_controls.ra_findings_total AS SUM(ra_controls.FINDINGS) COMMENT = 'Items the controls found',
    ra_controls.ra_findings_known AS SUM(ra_controls.FINDINGS_IN_KEY) COMMENT = 'Of them, known defects',
    ra_controls.ra_known_defects AS SUM(ra_controls.KEY_DEFECTS) COMMENT = 'Known defects of the types the rows target',
    ra_controls.ra_known_defects_found AS SUM(ra_controls.KEY_DEFECTS_FOUND) COMMENT = 'Of them, found by the row''s control',
    ra_controls.ra_precision AS SUM(ra_controls.FINDINGS_IN_KEY) / NULLIF(SUM(ra_controls.FINDINGS), 0) WITH SYNONYMS ('precision')
      COMMENT = 'Findings that are known defects, over the findings, as a decimal',
    ra_controls.ra_recall AS SUM(ra_controls.KEY_DEFECTS_FOUND) / NULLIF(SUM(ra_controls.KEY_DEFECTS), 0) WITH SYNONYMS ('recall')
      COMMENT = 'Known defects of the targeted types found, over those known defects, as a decimal',
    ra_controls.ra_findings_eur AS SUM(ra_controls.FINDINGS_EUR) COMMENT = 'Charges the usage controls found, EUR',
    ra_controls.ra_leakage_eur AS SUM(ra_controls.LEAKAGE_EUR) COMMENT = 'Of them, revenue lost, EUR',
    ra_controls.ra_known_defects_eur AS SUM(ra_controls.KEY_DEFECTS_EUR) COMMENT = 'What the known usage defects of the rows'' types were worth, EUR',
    ra_controls.ra_unseen_defects AS SUM(IFF(ra_controls.IS_DETECTABLE, 0, ra_controls.KEY_DEFECTS)) COMMENT = 'Known defects no control on SID can see',
    ra_findings.ra_finding_count AS COUNT(ra_findings.ITEM_ID) COMMENT = 'Findings',
    ra_findings.ra_finding_amount AS SUM(ra_findings.AMOUNT_EUR) COMMENT = 'Charges of the usage findings, EUR',
    ra_findings.ra_finding_customers AS COUNT(DISTINCT ra_findings.CUSTOMER_ID) COMMENT = 'Customers with a finding',
    ra_roaming_gap.roaming_network_lines AS SUM(ra_roaming_gap.NETWORK_LINES) COMMENT = 'Line-days the network saw outside the EU',
    ra_roaming_gap.roaming_rated_lines AS SUM(ra_roaming_gap.RATED_LINES) COMMENT = 'Line-days with a rated roaming day there',
    ra_roaming_gap.roaming_gap_lines AS SUM(ra_roaming_gap.GAP_LINES) COMMENT = 'Line-days abroad with no rated roaming day yet: TAP records not yet received',
    ra_roaming_gap.roaming_rated_share AS SUM(ra_roaming_gap.RATED_LINES) / NULLIF(SUM(ra_roaming_gap.NETWORK_LINES), 0)
      COMMENT = 'Line-days abroad with a rated roaming day, over the line-days the network saw, as a decimal',

    collection_risks.open_bills_scored AS COUNT(collection_risks.BILL_ID) COMMENT = 'Open bills scored (not yet due at the end of the data)',
    collection_risks.open_bills_amount AS SUM(collection_risks.AMOUNT_EUR) COMMENT = 'What they amount to, EUR, VAT included',
    collection_risks.dunning_risk_amount AS SUM(collection_risks.RISK_EUR) WITH SYNONYMS ('amount at risk', 'expected dunning')
      COMMENT = 'Amount times probability: what the open bills are expected to send to dunning, EUR',
    collection_risks.avg_dunning_probability AS AVG(collection_risks.PROBABILITY) COMMENT = 'Mean probability of dunning (a decimal)',
    collection_risks.bills_to_treat AS COUNT_IF(collection_risks.TREATMENT <> 'Nenhuma') COMMENT = 'Open bills with a treatment proposed',
    collection_risks.customers_at_risk AS COUNT(DISTINCT IFF(collection_risks.TREATMENT <> 'Nenhuma', collection_risks.CUSTOMER_ID, NULL)) COMMENT = 'Customers with a treatment proposed',
    collection_risk_reasons.reason_factor AS AVG(collection_risk_reasons.FACTOR) COMMENT = 'Mean factor on the odds of dunning: above 1 raises the risk',
    collection_model_gains.dunning_captured_pct AS AVG(collection_model_gains.PCT_DUNNING) COMMENT = 'Share of the test bills'' dunning cases among the bills contacted, in per cent: query it for one gain_pct_contacted',
    collection_model_drivers.driver_share AS SUM(collection_model_drivers.SHARE) COMMENT = 'Share of the model''s Shapley values (the shares add up to 1)',
    collection_model.collections_model_auc AS MAX(collection_model.MODEL_AUC) COMMENT = 'The model''s area under the ROC curve on the test bills: 0.5 is chance, 1 a perfect ranking',
    collection_model.collections_rule_auc AS MAX(collection_model.RULE_AUC) COMMENT = 'The credit-rating rule''s AUC',
    collection_model.collections_ceiling_auc AS MAX(collection_model.CEILING_AUC) COMMENT = 'The ceiling''s AUC: the generator''s own probability, which no model on SID can beat',
    collection_model.collections_model_top_capture AS MAX(collection_model.MODEL_TOP_CAPTURE) COMMENT = 'Share of the test bills'' dunning cases in the model''s riskiest tenth (a decimal)',
    collection_model.collections_rule_top_capture AS MAX(collection_model.RULE_TOP_CAPTURE) COMMENT = 'In the rule''s riskiest tenth'
  )
  COMMENT = 'SnowTelco retail revenue on a SID-compliant model: billed revenue by line type, subscription and offering, prepaid top-ups, ARPU, revenue per account and lifetime value, and the collection of bills (payments, dunning, write-offs).'
  AI_SQL_GENERATION 'Collections early warning (collection_risks, collection_risk_reasons, collection_model_gains, collection_model_drivers, collection_model): an XGBoost model in the Model Registry, trained on a tenth of the bills due in 2025 with the payment history of the Feature Store, scores every bill not yet due at the end of the data. collection_risks relates to months by the month the bill was issued. dunning_risk_amount is amount times probability, an expectation, not a loss. risk_decile 10 is the riskiest tenth, the only bills with a treatment. collection_model compares the model with the credit-rating rule collections uses today and with a ceiling no model on SID can reach (the generator''s own probability): say so when quoting the ceiling. dunning_captured_pct is in per cent; query it for one gain_pct_contacted, e.g. 10. Revenue assurance (ra_controls, ra_findings, ra_roaming_gap): six controls run on SID as at the end of the data (ra_controls relate to the latest month, so do not filter them by an earlier month) and are scored against KNOWN_DEFECT, the published answer key of the defects put into SID; ra_precision and ra_recall are per control. Two rows (ra_is_detectable FALSE) are kinds of known defect no control on SID can see: say why from ra_checks. ra_roaming_gap compares the lines the network saw abroad outside the EU each day with the lines rated, in aggregate. Amounts are in EUR. Revenue means excluding VAT unless the question asks for gross or invoiced amounts. net_billed_revenue is monthly fees + activation fees + roaming + extra data packs + early-termination fees + EU roaming surcharges + discounts + service credits + dispute corrections + goodwill rebates, where discounts, credits, corrections and rebates are negative. Prepaid revenue comes from top-ups, not bills: retail_revenue adds both, and only billed revenue can be split by offering. months.month on a bill line is the month of service billed, or the month a credit note was issued. arpu_eur is net billed revenue per billed subscription-month, the measure ANACOM uses for revenue per bundle subscriber: group it by offerings.bundle_class for 2P, 3P and 4P/5P. Lines that carry no SID link to one subscription (discounts, service credits, some data packs, credit notes) are spread over the subscriptions on the same bill in proportion to their monthly fees (attribution Repartida): discounts over the subscriptions with a minimum term. Roaming records that reached SnowTelco after their month''s bill run are billed on a later bill (about 3% of rated roaming days): roaming_revenue by months.month counts them in the month billed; group by bill_lines.usage_month for the month of use, and prior_period_roaming is the part billed late. Revenue per account: account_revenue (equal to retail_revenue) grouped by customers.customer_number or customers.account_name; account names exist for organisation customers (SME, CORP, PUB) only. revenue_lifetime_value is revenue per customer-month times expected lifetime months (one over the monthly churn rate of the period): revenue, not margin, because SID holds no costs; compute it over a whole year, e.g. months.year = 2025. Collections: bill_collections counts the bills by the month they fell due (months.month is the due month there): on time means paid by the due date, and for direct debit collected at its first presentation (a direct debit due on a weekend or holiday is collected on the next banking day); direct_debit_failure_rate is direct debits paid at the second presentation or not at all. collection_events dates payments, dunning cases opened, suspensions and write-offs by the day they happened: use it for amounts received or written off in a month. Bills and payments include VAT. A dunning case opens 15 days after an unpaid due date; residential customers are suspended at 60 days, business customers at 90. credit_rating is 1 (lowest risk) to 5. Text values are in Portuguese, e.g. payment_method ''Débito Direto SEPA'', collection_outcome ''Paga no prazo'' or ''Abatida''. Return ratios as decimals. retail_revenue_plan is the annual plan''s target for retail_revenue (from January 2025; earlier months have no plan): compare the two for the same period. Revenue assurance: rated_charges counts every charge rated outside the plan in its month of use (rated_charges_to_months), not in its bill''s month; billing_outcome ''Faturado no mês'', ''Faturado mais tarde'', ''Por faturar'', ''Prescrito'', ''Conta encerrada'', ''Sem valor'' or ''Pré-pago''. Revenue leakage is revenue_leakage_amount (prescribed or lost with a closed account); billing_completeness_rate leaves out the charges still to bill, so recent months are not understated. Prepaid charges are taken from the credit and are never billed.'
  AI_QUESTION_CATEGORIZATION 'This view also covers the collections early warning: open bills at risk of dunning, why, the treatment proposed (payment plan, direct debit, reminder) and how the model ranks against the credit-rating rule. This view covers revenue assurance controls and how they score against the answer key of known defects (precision, recall, leakage), the roaming not yet rated, and This view covers billed revenue, VAT, discounts, credits, dispute corrections and rebates, credit notes, prepaid top-ups, ARPU, revenue per customer and account, lifetime value, and collections: bills due and how they were paid, direct debits, dunning, suspensions, write-offs and credit ratings. It has no costs, margins, usage volumes, or dispute and complaint cases: say so for those questions, and point customer, subscription and SIM counts to SV_CUSTOMER_BASE, and dealer commissions and partner settlements (roaming, interconnection) to SV_PARTNERS. Why an outage or SLA credit was paid (the storm or fire, the service problem, the SLA month missed) is in SV_ASSURANCE. It also covers revenue assurance on rated usage: the roaming days, data packs and EU surcharges rated outside the plan, whether and when they were billed, and the revenue that leaked (prescribed or lost with a closed account). Wholesale traffic against the partner settlements is in SV_PARTNERS.'
  AI_VERIFIED_QUERIES (
    vq_collections_early_warning AS (
      QUESTION 'Which open bills are most at risk of dunning, and what do we propose?'
      VERIFIED_AT 1797724800
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS collection_risks.open_bills_scored, collection_risks.open_bills_amount, collection_risks.dunning_risk_amount, collection_risks.customers_at_risk DIMENSIONS collection_risks.risk_treatment) ORDER BY dunning_risk_amount DESC'
    ),
    vq_collections_model_quality AS (
      QUESTION 'How much better than the credit rating does the collections model find the bills that go to dunning?'
      VERIFIED_AT 1797724800
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS collection_model.collections_model_auc, collection_model.collections_rule_auc, collection_model.collections_ceiling_auc, collection_model.collections_model_top_capture, collection_model.collections_rule_top_capture)'
    ),
    vq_ra_controls AS (
      QUESTION 'How well do our revenue assurance controls find the known defects, and what did they find?'
      VERIFIED_AT 1796601600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS ra_controls.ra_findings_total, ra_controls.ra_precision, ra_controls.ra_recall, ra_controls.ra_findings_eur, ra_controls.ra_leakage_eur DIMENSIONS ra_controls.ra_control_code, ra_controls.ra_control, ra_controls.ra_is_detectable) ORDER BY ra_control_code'
    ),
    vq_roaming_gap AS (
      QUESTION 'How many roaming days outside the EU has the network seen that are not rated yet, each month of 2026?'
      VERIFIED_AT 1796601600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS ra_roaming_gap.roaming_network_lines, ra_roaming_gap.roaming_rated_lines, ra_roaming_gap.roaming_gap_lines, ra_roaming_gap.roaming_rated_share DIMENSIONS months.month_label WHERE months.year = 2026) ORDER BY month_label'
    ),
    vq_bundle_arpu AS (
      QUESTION 'What was the ARPU of 2P, 3P and 4P/5P bundles in 2025?'
      VERIFIED_AT 1795651200
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS arpu_eur DIMENSIONS offerings.bundle_class WHERE months.year = 2025 AND offerings.bundle_class IS NOT NULL) ORDER BY bundle_class'
    ),
    vq_revenue_bridge AS (
      QUESTION 'Break monthly revenue down into fees, activation, roaming, data packs, discounts, credits and prepaid top-ups'
      VERIFIED_AT 1795651200
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS recurring_revenue, activation_fee_revenue, roaming_revenue, data_pack_revenue, discounts, credits, billing_corrections, goodwill_rebates, net_billed_revenue, prepaid_revenue, retail_revenue DIMENSIONS months.month_label) ORDER BY month_label'
    ),
    vq_revenue_by_offering AS (
      QUESTION 'What were net billed revenue and ARPU by offering in December 2025?'
      VERIFIED_AT 1795651200
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS net_billed_revenue, arpu_eur DIMENSIONS offerings.offering WHERE months.month_label = ''2025-12'' AND offerings.offering IS NOT NULL) ORDER BY net_billed_revenue DESC'
    ),
    vq_roaming_by_country AS (
      QUESTION 'Which countries brought the most roaming revenue in 2025?'
      VERIFIED_AT 1795651200
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS roaming_revenue DIMENSIONS bill_lines.roaming_country WHERE months.year = 2025 AND bill_lines.roaming_country IS NOT NULL) ORDER BY roaming_revenue DESC'
    ),
    vq_late_roaming AS (
      QUESTION 'How much roaming was billed after its month of use, by month billed in 2026?'
      VERIFIED_AT 1795651200
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS roaming_revenue, prior_period_roaming DIMENSIONS months.month_label WHERE months.year = 2026) ORDER BY month_label'
    ),
    vq_kristin_credits AS (
      QUESTION 'How much did we credit customers for the outages of storm Kristin, by month?'
      VERIFIED_AT 1795651200
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS credits DIMENSIONS months.month_label WHERE bill_lines.line_description ILIKE ''%Kristin%'') ORDER BY month_label'
    ),
    vq_topups_by_channel AS (
      QUESTION 'How much prepaid top-up revenue came through each channel per month?'
      VERIFIED_AT 1795651200
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS prepaid_revenue, topup_count DIMENSIONS months.month_label, topups.topup_channel) ORDER BY month_label, topup_channel'
    ),
    vq_bills_by_payment_method AS (
      QUESTION 'How were the bills that fell due in 2025 paid, by payment method, and what share was paid on time?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS bills_due, bills_paid_on_time, on_time_payment_rate, bills_overdue DIMENSIONS bill_collections.payment_method WHERE months.year = 2025) ORDER BY bills_due DESC'
    ),
    vq_dunning_by_month AS (
      QUESTION 'How many dunning cases opened, services were suspended and debts were written off each month of 2025?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS dunning_cases_opened, service_suspensions, write_offs, written_off_eur DIMENSIONS months.month_label WHERE months.year = 2025) ORDER BY month_label'
    ),
    vq_top_business_accounts AS (
      QUESTION 'Which business accounts brought the most revenue in 2025?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS account_revenue DIMENSIONS customers.account_name, customers.customer_number, customers.segment WHERE months.year = 2025 AND customers.account_name IS NOT NULL) ORDER BY account_revenue DESC LIMIT 20'
    ),
    vq_billing_completeness AS (
      QUESTION 'How much roaming and extra usage did we rate in 2025, how much was billed, and how much leaked?'
      VERIFIED_AT 1796256000
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS rated_charges.postpaid_rated_amount, rated_charges.billed_rated_amount, rated_charges.billed_late_amount, rated_charges.revenue_leakage_amount, rated_charges.billing_completeness_rate DIMENSIONS rated_charges.charge_kind WHERE months.year = 2025) ORDER BY postpaid_rated_amount DESC'
    ),
    vq_rated_by_outcome AS (
      QUESTION 'What happened to the charges we rated outside the plan in 2026, by billing outcome?'
      VERIFIED_AT 1796256000
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS rated_charges.rated_charge_count, rated_charges.rated_amount DIMENSIONS rated_charges.billing_outcome WHERE months.year = 2026) ORDER BY rated_amount DESC'
    ),
    vq_lifetime_value_by_segment AS (
      QUESTION 'What is the revenue lifetime value of a customer in each segment, based on 2025?'
      VERIFIED_AT 1796169600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS revenue_per_customer_month, monthly_churn_rate, expected_lifetime_months, revenue_lifetime_value DIMENSIONS customers.segment WHERE months.year = 2025) ORDER BY revenue_lifetime_value DESC'
    )
  )
  WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER')
  COPY GRANTS;
