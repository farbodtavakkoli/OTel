-- =============================================================================
-- SV_DIGITAL: SnowTelco's digital channels on the SID-compliant model for Cortex Analyst and BI.
-- Customer-area, App Snow and business-portal accounts and how many customers have one,
-- sessions by channel, device, sign-in method and activity, failed sign-ins and
-- lockouts, chats with the virtual assistant and the assistants, and how monthly
-- invoices reach customers (on paper or electronically).
--
-- The counts in digital_months are month-end snapshots: NON ADDITIVE BY (months.month)
-- makes a metric take the last month of each queried period, and ratios of them are
-- derived metrics (only derived metrics can use semi-additive ones).
-- CREATE OR REPLACE ... COPY GRANTS keeps the grants across runs (CREATE OR ALTER
-- cannot set the SID tags on the logical tables).
-- =============================================================================
CREATE OR REPLACE SEMANTIC VIEW SID_ANALYTICS.SEMANTIC.SV_DIGITAL
  TABLES (
    months AS SID_ANALYTICS.SEMANTIC.DIM_MONTH PRIMARY KEY (MONTH_START)
      WITH SYNONYMS ('calendar', 'period', 'mês', 'período')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Reporting months (October 2024 onwards). Snapshots are taken on the snapshot date; sessions and chats count in the month they started, accounts in the month registered, invoices in the month issued.',
    customers AS SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER PRIMARY KEY (CUSTOMER_ID)
      WITH SYNONYMS ('clientes', 'customer accounts')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerPartyRoles, Party')
      COMMENT = 'SID Customer party roles with segment, market, party type (person or organisation), brand and address.',
    digital_months AS SID_ANALYTICS.SEMANTIC.FCT_DIGITAL_CUSTOMER_MONTH PRIMARY KEY (CUSTOMER_ID, MONTH_START)
      WITH SYNONYMS ('digital adoption', 'adoção digital')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'DigitalIdentity, CustomerPartyRoles')
      COMMENT = 'One row per customer and month in which the customer was active: account open on the snapshot date, sessions in the month, invoice delivery and age.',
    accounts AS SID_ANALYTICS.SEMANTIC.FCT_DIGITAL_ACCOUNT PRIMARY KEY (ACCOUNT_ID)
      WITH SYNONYMS ('digital accounts', 'user accounts', 'registrations', 'contas', 'registos')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY', SID_CORE.GOVERNANCE.SID_ABE = 'DigitalIdentity')
      COMMENT = 'Customer-area, App Snow and business-portal accounts (PartyDigitalIdentity) with their sign-in name and credentials, as they are at the end of the data.',
    sessions AS SID_ANALYTICS.SEMANTIC.FCT_SESSION PRIMARY KEY (SESSION_ID)
      WITH SYNONYMS ('visits', 'logins', 'sign-ins', 'sessões', 'acessos')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'CommunicationInteraction')
      COMMENT = 'Signed-in sessions in the App Snow, the customer area and the online shop, with the failed sign-ins just before them.',
    chats AS SID_ANALYTICS.SEMANTIC.FCT_CHAT PRIMARY KEY (CHAT_ID)
      WITH SYNONYMS ('chat conversations', 'chatbot conversations', 'conversas', 'chats com o assistente virtual')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON', SID_CORE.GOVERNANCE.SID_ABE = 'CommunicationInteraction')
      COMMENT = 'Chats in the App Snow and the customer area: the virtual assistant answers first and hands over to an assistant from 09:00 to 21:00.',
    bill_deliveries AS SID_ANALYTICS.SEMANTIC.FCT_BILL_DELIVERY PRIMARY KEY (BILL_ID)
      WITH SYNONYMS ('invoices', 'bills', 'e-invoices', 'faturas', 'faturas eletrónicas')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'CUSTOMER', SID_CORE.GOVERNANCE.SID_ABE = 'CustomerBill, BusinessInteraction')
      COMMENT = 'Monthly invoices and how each was sent: on paper, by e-mail, in the customer area and App Snow, or as a structured CIUS-PT e-invoice.'
  )
  RELATIONSHIPS (
    digital_months_to_customers AS digital_months (CUSTOMER_ID) REFERENCES customers,
    digital_months_to_months AS digital_months (MONTH_START) REFERENCES months,
    accounts_to_customers AS accounts (CUSTOMER_ID) REFERENCES customers,
    accounts_to_months AS accounts (OPENED_MONTH) REFERENCES months,
    sessions_to_customers AS sessions (CUSTOMER_ID) REFERENCES customers,
    sessions_to_months AS sessions (SESSION_MONTH) REFERENCES months,
    chats_to_customers AS chats (CUSTOMER_ID) REFERENCES customers,
    chats_to_months AS chats (CHAT_MONTH) REFERENCES months,
    bill_deliveries_to_customers AS bill_deliveries (CUSTOMER_ID) REFERENCES customers,
    bill_deliveries_to_months AS bill_deliveries (ISSUE_MONTH) REFERENCES months
  )
  FACTS (
    digital_months.month_sessions AS digital_months.SESSIONS COMMENT = 'Sessions the customer started in the month',
    sessions.session_seconds AS sessions.DURATION_SECONDS COMMENT = 'Seconds from the start to the end of the session',
    sessions.failed_attempts AS sessions.FAILED_SIGN_INS COMMENT = 'Failed sign-in attempts just before the session',
    chats.chat_seconds AS chats.DURATION_SECONDS COMMENT = 'Seconds from the start to the end of the chat',
    chats.chat_messages AS chats.MESSAGES COMMENT = 'Messages in the conversation'
  )
  DIMENSIONS (
    months.month AS months.MONTH_START WITH SYNONYMS ('month start', 'mês') COMMENT = 'First day of the month',
    months.month_label AS months.MONTH_LABEL COMMENT = 'Month as YYYY-MM',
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
    customers.party_type AS customers.PARTY_TYPE WITH SYNONYMS ('person or company', 'tipo de cliente')
      COMMENT = 'Pessoa singular (a person, including sole traders) or Organização (a company or public body)',
    customers.brand AS customers.BRAND WITH SYNONYMS ('marca') COMMENT = 'SnowTelco or Floco (the digital brand without minimum terms)',
    customers.value_tier AS customers.VALUE_TIER COMMENT = 'Platina, Ouro, Prata or Bronze',
    customers.customer_status AS customers.STATUS COMMENT = 'Ativo or Cessado, today',
    customers.district AS customers.DISTRICT WITH SYNONYMS ('distrito')
      COMMENT = 'One of the 18 mainland districts (Lisboa, Porto, Braga ...) or Região Autónoma da Madeira / dos Açores',
    customers.region AS customers.REGION COMMENT = 'Continente, Madeira or Açores',

    digital_months.age_band AS digital_months.AGE_BAND WITH SYNONYMS ('age group', 'faixa etária', 'escalão etário')
      COMMENT = 'Age of a person on the snapshot date: 18-24, 25-34, 35-44, 45-54, 55-64, 65-74 or 75+ (INE bands); NULL for organisations',
    digital_months.customer_age AS digital_months.AGE WITH SYNONYMS ('idade') COMMENT = 'Age of a person on the snapshot date; NULL for organisations',
    digital_months.invoice_delivery AS digital_months.INVOICE_DELIVERY WITH SYNONYMS ('paper or electronic', 'envio da fatura')
      COMMENT = 'How invoices reach the customer on the snapshot date: Eletrónica or Papel; NULL for customers without bills (prepaid)',

    accounts.user_id AS accounts.USER_ID COMMENT = 'User ID shown in the customer area, e.g. UID-00000638',
    accounts.account_status AS accounts.STATUS COMMENT = 'Ativa, or Encerrada 90 days after the customer left',
    accounts.sign_in_name AS accounts.SIGN_IN_NAME WITH SYNONYMS ('login identifier', 'identificador')
      COMMENT = 'E-mail or Número de telemóvel: what the customer signs in with',
    accounts.linked_account AS accounts.LINKED_ACCOUNT WITH SYNONYMS ('social login', 'conta associada')
      COMMENT = 'Google or Apple when the account is linked to one for sign-in; NULL otherwise',
    accounts.has_biometrics AS accounts.HAS_BIOMETRICS COMMENT = 'TRUE when biometric sign-in (fingerprint or face) is set up in the App Snow',
    accounts.has_network_sign_in AS accounts.HAS_NETWORK_SIGN_IN COMMENT = 'TRUE when the App Snow signs in automatically through the SnowTelco mobile network',
    accounts.account_opened_date AS accounts.OPENED_DATE WITH SYNONYMS ('registration date', 'data de registo') COMMENT = 'Day the account was registered',
    accounts.account_closed_date AS accounts.CLOSED_DATE COMMENT = 'Day the account was closed; NULL while open',
    accounts.last_session_date AS accounts.LAST_SESSION_DATE COMMENT = 'Day of the customer''s latest session',

    sessions.session_number AS sessions.SESSION_NUMBER COMMENT = 'Session number, e.g. SES-20261019-500000',
    sessions.session_channel AS sessions.CHANNEL WITH SYNONYMS ('digital channel', 'canal digital')
      COMMENT = 'App Snow, Área de cliente (the customer area on the web) or Loja online (the online shop)',
    sessions.session_device AS sessions.DEVICE WITH SYNONYMS ('device', 'dispositivo')
      COMMENT = 'Android or iOS in the App Snow; Computador or Telemóvel on the web',
    sessions.sign_in_method AS sessions.SIGN_IN_METHOD WITH SYNONYMS ('authentication method', 'método de autenticação')
      COMMENT = 'Biometria, Rede móvel SnowTelco, Palavra-passe, Palavra-passe e código SMS, Sessão guardada, Conta Google or Conta Apple',
    sessions.session_activity AS sessions.ACTIVITY WITH SYNONYMS ('what the customer did', 'atividade')
      COMMENT = 'Utilização da conta (everyday use), Carregamento, Pagamento de fatura, Pedido de apoio na app, Chat, Encomenda online, Carrinho de compras, Resgate de pontos, Gestão de consentimentos or Registo de conta',
    sessions.session_action AS sessions.ACTION COMMENT = 'The action in detail, e.g. Consulta de consumos, Consulta da fatura, Carregamento de 15 EUR por MB WAY',
    sessions.session_date AS sessions.SESSION_DATE COMMENT = 'Day the session started',
    sessions.session_hour AS sessions.START_HOUR COMMENT = 'Hour of the day the session started (0 to 23)',
    sessions.had_lockout AS sessions.HAD_LOCKOUT COMMENT = 'TRUE when the account was locked after 5 failed attempts before the session',

    chats.chat_number AS chats.CHAT_NUMBER COMMENT = 'Contact number of the chat, e.g. INT-20250129-640030',
    chats.chat_channel AS chats.CHANNEL COMMENT = 'App Snow or Área de cliente: where the chat was opened',
    chats.chat_device AS chats.DEVICE COMMENT = 'Android, iOS, Computador or Telemóvel',
    chats.chat_sign_in_method AS chats.SIGN_IN_METHOD COMMENT = 'How the customer signed in to the session the chat was opened in',
    chats.chat_reason AS chats.REASON WITH SYNONYMS ('contact reason', 'motivo do contacto')
      COMMENT = 'Dúvida sobre fatura, Avaria técnica, Alteração de tarifário, Informações comerciais, Cobertura de rede, Reclamação de preço, Equipamento, Falha de serviço (apagão / intempérie / incêndio), Pedido de cancelamento, Contestação de fatura ...',
    chats.chat_outcome AS chats.OUTCOME WITH SYNONYMS ('chat result', 'resultado do chat')
      COMMENT = 'Resolvido pelo assistente virtual, Transferido para um assistente or Pedido de contacto (fora do horário dos assistentes)',
    chats.chat_date AS chats.CHAT_DATE COMMENT = 'Day of the chat',
    chats.chat_hour AS chats.START_HOUR COMMENT = 'Hour of the day the chat started (0 to 23)',
    chats.in_assistant_hours AS chats.IN_ASSISTANT_HOURS COMMENT = 'TRUE when the chat started between 09:00 and 21:00, when an assistant can take over',
    chats.ticket_number AS chats.TICKET_NUMBER COMMENT = 'Trouble ticket opened from the chat',
    chats.disputed_invoice AS chats.DISPUTED_INVOICE COMMENT = 'Invoice the customer disputed in the chat',

    bill_deliveries.invoice_number AS bill_deliveries.INVOICE_NUMBER COMMENT = 'Invoice number, e.g. FT 2025/15712099',
    bill_deliveries.invoice_medium AS bill_deliveries.MEDIUM WITH SYNONYMS ('delivery method', 'meio de envio')
      COMMENT = 'Papel (by post), E-mail (PDF), Área de cliente e app Snow, or CIUS-PT (structured e-invoice for public bodies)',
    bill_deliveries.is_electronic_invoice AS bill_deliveries.IS_ELECTRONIC COMMENT = 'TRUE when the invoice was sent electronically',
    bill_deliveries.delivery_status AS bill_deliveries.DELIVERY_STATUS COMMENT = 'Entregue or Não entregue (endereço inválido) for electronic invoices; NULL on paper',
    bill_deliveries.issue_date AS bill_deliveries.ISSUE_DATE COMMENT = 'Day the invoice was issued (bill runs on the 1st, 8th, 15th and 22nd)',
    bill_deliveries.service_month AS bill_deliveries.SERVICE_MONTH COMMENT = 'Month of service the invoice bills (the month before it was issued)'
  )
  METRICS (
    digital_months.active_customers NON ADDITIVE BY (months.month) AS COUNT_IF(digital_months.IS_ACTIVE_AT_END)
      WITH SYNONYMS ('customers', 'clientes ativos')
      COMMENT = 'Customers at the end of the period (last month-end snapshot in it)',
    digital_months.customers_with_account NON ADDITIVE BY (months.month) AS COUNT_IF(digital_months.IS_ACTIVE_AT_END AND digital_months.HAS_ACCOUNT)
      WITH SYNONYMS ('registered customers', 'digital customers', 'clientes registados', 'clientes com conta')
      COMMENT = 'Customers with a customer-area or App Snow account (a business-portal user for organisations) at the end of the period',
    digital_months.monthly_active_accounts NON ADDITIVE BY (months.month)
      AS COUNT_IF(digital_months.IS_ACTIVE_AT_END AND digital_months.HAS_ACCOUNT AND digital_months.SESSIONS > 0)
      WITH SYNONYMS ('MAU', 'monthly active users', 'utilizadores ativos mensais')
      COMMENT = 'Customers with an account and at least one session in the last month of the period (comparable from September 2026)',
    digital_months.monthly_active_app_users NON ADDITIVE BY (months.month)
      AS COUNT_IF(digital_months.IS_ACTIVE_AT_END AND digital_months.HAS_ACCOUNT AND digital_months.APP_SESSIONS > 0)
      WITH SYNONYMS ('app MAU', 'app monthly active users', 'utilizadores ativos da app')
      COMMENT = 'Customers with at least one App Snow session in the last month of the period (comparable from September 2026)',
    digital_months.einvoice_customers NON ADDITIVE BY (months.month) AS COUNT_IF(digital_months.IS_ACTIVE_AT_END AND digital_months.INVOICE_DELIVERY = 'Eletrónica')
      WITH SYNONYMS ('customers on e-invoices', 'clientes com fatura eletrónica')
      COMMENT = 'Customers who receive their invoices electronically at the end of the period',
    digital_months.paper_invoice_customers NON ADDITIVE BY (months.month) AS COUNT_IF(digital_months.IS_ACTIVE_AT_END AND digital_months.INVOICE_DELIVERY = 'Papel')
      WITH SYNONYMS ('customers on paper invoices', 'clientes com fatura em papel')
      COMMENT = 'Customers who receive their invoices on paper at the end of the period',

    accounts.accounts_opened AS COUNT(accounts.ACCOUNT_ID) WITH SYNONYMS ('new accounts', 'accounts registered', 'novos registos')
      COMMENT = 'Accounts registered in the period (accounts registered before October 2024 have no month)',
    accounts.open_accounts AS COUNT_IF(accounts.STATUS = 'Ativa') COMMENT = 'Of those accounts, the ones open at the end of the data',
    accounts.accounts_with_biometrics AS COUNT_IF(accounts.HAS_BIOMETRICS) COMMENT = 'Accounts with biometric sign-in set up in the App Snow at the end of the data',
    accounts.accounts_with_linked_account AS COUNT_IF(accounts.LINKED_ACCOUNT IS NOT NULL) COMMENT = 'Accounts that sign in with a linked Google or Apple account',
    accounts.biometric_share AS COUNT_IF(accounts.HAS_BIOMETRICS) / NULLIF(COUNT_IF(accounts.STATUS = 'Ativa'), 0)
      COMMENT = 'Open accounts with biometric sign-in over open accounts, as a decimal',

    sessions.session_count AS COUNT(sessions.SESSION_ID) WITH SYNONYMS ('number of sessions', 'número de sessões')
      COMMENT = 'Sessions started in the period (everyday use is recorded from 26 August 2026)',
    sessions.app_sessions AS COUNT_IF(sessions.CHANNEL = 'App Snow') WITH SYNONYMS ('sessões na app') COMMENT = 'Sessions in the App Snow',
    sessions.customers_with_sessions AS COUNT(DISTINCT sessions.CUSTOMER_ID)
      COMMENT = 'Customers with at least one session in the period, including those who left in the last 90 days; for monthly active accounts use monthly_active_accounts',
    sessions.avg_session_minutes AS AVG(sessions.DURATION_SECONDS) / 60 COMMENT = 'Average session length in minutes',
    sessions.failed_sign_in_attempts AS SUM(sessions.FAILED_SIGN_INS) WITH SYNONYMS ('failed sign-ins', 'failed logins', 'autenticações falhadas')
      COMMENT = 'Failed sign-in attempts (wrong password) before the sessions',
    sessions.lockouts AS COUNT_IF(sessions.HAD_LOCKOUT) WITH SYNONYMS ('locked accounts', 'contas bloqueadas')
      COMMENT = 'Accounts locked after 5 failed attempts, then unlocked by a password reset',
    sessions.failed_sign_ins_per_session AS SUM(sessions.FAILED_SIGN_INS) / NULLIF(COUNT(sessions.SESSION_ID), 0)
      COMMENT = 'Failed sign-in attempts per session',

    chats.chat_count AS COUNT(chats.CHAT_ID) WITH SYNONYMS ('number of chats', 'número de chats')
      COMMENT = 'Chats opened in the period',
    chats.chats_resolved_by_virtual_assistant AS COUNT_IF(chats.IS_RESOLVED_BY_VIRTUAL_ASSISTANT) WITH SYNONYMS ('chats resolvidos pelo assistente virtual')
      COMMENT = 'Chats the virtual assistant closed without an assistant',
    chats.chats_handed_over AS COUNT_IF(chats.IS_HANDED_OVER) WITH SYNONYMS ('escalated chats', 'chats transferidos')
      COMMENT = 'Chats passed to an assistant',
    chats.callback_requests AS COUNT_IF(chats.IS_CALLBACK_REQUEST) WITH SYNONYMS ('pedidos de contacto')
      COMMENT = 'Chats outside the assistants'' hours that ended in a call-back request',
    chats.virtual_assistant_resolution_rate AS COUNT_IF(chats.IS_RESOLVED_BY_VIRTUAL_ASSISTANT) / NULLIF(COUNT(chats.CHAT_ID), 0)
      WITH SYNONYMS ('containment rate', 'bot resolution rate', 'taxa de resolução do assistente virtual')
      COMMENT = 'Chats resolved by the virtual assistant over all chats, as a decimal',
    chats.handover_rate AS COUNT_IF(chats.IS_HANDED_OVER) / NULLIF(COUNT(chats.CHAT_ID), 0) WITH SYNONYMS ('escalation rate', 'taxa de transferência')
      COMMENT = 'Chats passed to an assistant over all chats, as a decimal',
    chats.avg_chat_minutes AS AVG(chats.DURATION_SECONDS) / 60 COMMENT = 'Average chat length in minutes',
    chats.avg_messages_per_chat AS AVG(chats.MESSAGES) COMMENT = 'Average messages per chat',
    chats.chat_tickets AS COUNT(chats.TICKET_NUMBER) COMMENT = 'Trouble tickets opened from chats',

    bill_deliveries.bill_count AS COUNT(bill_deliveries.BILL_ID) WITH SYNONYMS ('invoices issued', 'bills issued', 'faturas emitidas')
      COMMENT = 'Monthly invoices issued in the period',
    bill_deliveries.electronic_bills AS COUNT_IF(bill_deliveries.IS_ELECTRONIC) WITH SYNONYMS ('e-invoices sent', 'faturas eletrónicas enviadas')
      COMMENT = 'Invoices sent electronically (e-mail, customer area and App Snow, CIUS-PT)',
    bill_deliveries.paper_bills AS COUNT_IF(NOT bill_deliveries.IS_ELECTRONIC) WITH SYNONYMS ('paper invoices', 'faturas em papel')
      COMMENT = 'Invoices sent by post',
    bill_deliveries.einvoice_share_of_bills AS COUNT_IF(bill_deliveries.IS_ELECTRONIC) / NULLIF(COUNT(bill_deliveries.BILL_ID), 0)
      WITH SYNONYMS ('e-invoice adoption', 'paperless share', 'taxa de fatura eletrónica')
      COMMENT = 'Invoices sent electronically over invoices issued, as a decimal',
    bill_deliveries.undelivered_einvoices AS COUNT_IF(bill_deliveries.DELIVERY_STATUS = 'Não entregue (endereço inválido)')
      WITH SYNONYMS ('bounced e-invoices', 'faturas não entregues') COMMENT = 'E-mailed invoices that bounced (invalid address)',

    account_share AS digital_months.customers_with_account / NULLIF(digital_months.active_customers, 0)
      WITH SYNONYMS ('digital adoption rate', 'registration rate', 'taxa de registo', 'taxa de adoção digital')
      COMMENT = 'Customers with an account over active customers at the end of the period, as a decimal',
    monthly_active_share AS digital_months.monthly_active_accounts / NULLIF(digital_months.customers_with_account, 0)
      WITH SYNONYMS ('MAU rate', 'active account share', 'taxa de contas ativas')
      COMMENT = 'Customers with an account and a session in the month over customers with an account, as a decimal (comparable from September 2026)',
    app_active_share AS digital_months.monthly_active_app_users / NULLIF(digital_months.customers_with_account, 0)
      COMMENT = 'Customers with an App Snow session in the month over customers with an account, as a decimal (comparable from September 2026)',
    einvoice_customer_share AS digital_months.einvoice_customers / NULLIF(digital_months.einvoice_customers + digital_months.paper_invoice_customers, 0)
      WITH SYNONYMS ('customers on e-invoice share', 'peso da fatura eletrónica nos clientes')
      COMMENT = 'Customers receiving invoices electronically over customers receiving invoices (prepaid excluded) at the end of the period, as a decimal'
  )
  COMMENT = 'SnowTelco digital channels on a SID-compliant model: customer-area, App Snow and business-portal accounts, sessions and sign-ins, chats with the virtual assistant, and paper and electronic invoices.'
  AI_SQL_GENERATION 'The counts in digital_months are month-end snapshots: those metrics take the last month of each period, so never sum them over months. account_share is customers with an account over active customers; filter customers.party_type (''Pessoa singular'' or ''Organização'') to separate persons from organisations (an organisation''s account is its contact person''s business-portal user), and use digital_months.age_band, set for persons only, for age. Everyday use of the App Snow and the customer area is recorded from 26 August 2026; before then sessions exist only behind an order, a cart, a chat, an app request, a consent change, a points redemption, a top-up, a bill payment or a registration, so session counts, monthly_active_accounts and monthly_active_share are comparable only from 2026-09: say so when a question covers earlier months. The accounts table counts accounts in the month they were registered (accounts registered before October 2024 have no month) and describes them as they are at the end of the data; for how many customers had an account at a date, use customers_with_account. Chats start with the virtual assistant; an assistant can take over from 09:00 to 21:00, and outside those hours the virtual assistant takes a call-back request, so compare handover rates within chats.in_assistant_hours. Invoices count in the month they were issued and sent: the bills of a service month go out on the 1st, 8th, 15th and 22nd of the next month, and bill_deliveries.service_month is the month billed. Text values are in Portuguese, e.g. session_channel ''App Snow'', ''Área de cliente'' or ''Loja online''; invoice_medium ''Papel'', ''E-mail'', ''Área de cliente e app Snow'' or ''CIUS-PT''; chat_outcome ''Resolvido pelo assistente virtual'', ''Transferido para um assistente'' or ''Pedido de contacto (fora do horário dos assistentes)''. The latest month is partial when months.is_complete_month is FALSE. Return shares and rates as decimals.'
  AI_QUESTION_CATEGORIZATION 'This view covers customer-area, App Snow and online-shop accounts (how many customers have one, by segment, party type and age), sign-in methods and credentials, sessions by channel, device and activity, failed sign-ins and lockouts, chats with the virtual assistant and the assistants, and paper versus electronic invoices. It has no revenue or discounts (use SV_REVENUE: the EUR 1 e-invoice discount is the bill line ''Desconto fatura eletrónica''), no subscription or SIM counts or churn (use SV_CUSTOMER_BASE) and no leads or deals (use SV_SALES). Phone calls, store visits, complaints and every other customer contact, the contact centre and its callbacks are in SV_CARE (chats are there too, as contacts), and so are trouble tickets and written complaints. Fraud cases, such as the SIM swaps, and RGPD consent changes are in SV_RISK. Marketing campaigns and the Snow Pontos loyalty programme are in SV_SALES; bill payments, direct debits and dunning in SV_REVENUE.'
  AI_VERIFIED_QUERIES (
    vq_account_share_by_segment AS (
      QUESTION 'What share of our customers have a customer-area or App Snow account, by segment?'
      VERIFIED_AT 1795737600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DIGITAL METRICS active_customers, customers_with_account, account_share DIMENSIONS customers.segment WHERE months.month_label = ''2026-11'') ORDER BY account_share DESC'
    ),
    vq_account_share_by_age AS (
      QUESTION 'How does digital account adoption change with age?'
      VERIFIED_AT 1795737600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DIGITAL METRICS active_customers, customers_with_account, account_share DIMENSIONS digital_months.age_band WHERE customers.party_type = ''Pessoa singular'' AND months.month_label = ''2026-11'') ORDER BY age_band'
    ),
    vq_einvoice_share_by_month AS (
      QUESTION 'What share of our invoices were sent electronically each month in 2025?'
      VERIFIED_AT 1795737600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DIGITAL METRICS bill_count, electronic_bills, einvoice_share_of_bills DIMENSIONS months.month_label WHERE months.year = 2025) ORDER BY month_label'
    ),
    vq_monthly_active AS (
      QUESTION 'How many customers used their account each month since September 2026, overall and in the App Snow?'
      VERIFIED_AT 1795737600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DIGITAL METRICS customers_with_account, monthly_active_accounts, monthly_active_app_users, monthly_active_share DIMENSIONS months.month_label, months.is_complete_month WHERE months.month >= ''2026-09-01'') ORDER BY month_label'
    ),
    vq_sessions_by_channel AS (
      QUESTION 'How many sessions were there in October 2026 by channel and sign-in method?'
      VERIFIED_AT 1795737600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DIGITAL METRICS session_count DIMENSIONS sessions.session_channel, sessions.sign_in_method WHERE months.month_label = ''2026-10'') ORDER BY session_channel, session_count DESC'
    ),
    vq_chat_resolution_by_reason AS (
      QUESTION 'How often did the virtual assistant resolve chats in 2025, by contact reason?'
      VERIFIED_AT 1795737600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DIGITAL METRICS chat_count, chats_resolved_by_virtual_assistant, virtual_assistant_resolution_rate DIMENSIONS chats.chat_reason WHERE months.year = 2025) ORDER BY chat_count DESC'
    ),
    vq_failed_sign_ins AS (
      QUESTION 'How many failed sign-ins and lockouts were there in 2026, by channel?'
      VERIFIED_AT 1795737600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DIGITAL METRICS failed_sign_in_attempts, lockouts, failed_sign_ins_per_session DIMENSIONS sessions.session_channel WHERE months.year = 2026) ORDER BY failed_sign_in_attempts DESC'
    )
  )
  WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENGAGED_PARTY')
  COPY GRANTS;
