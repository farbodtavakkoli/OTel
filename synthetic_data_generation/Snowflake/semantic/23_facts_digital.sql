-- =============================================================================
-- Semantic layer: digital channel facts (SV_DIGITAL)
-- Customer-area, App Snow and business-portal accounts, their sessions and failed
-- sign-ins, chats with the virtual assistant, and how each monthly invoice reached the
-- customer, rebuilt from SID.
--
-- An account is a PartyDigitalIdentity, open from registration until 90 days after the
-- customer leaves, that identifies the customer role (PartyRoleIsIdentifiedBy). Its
-- sign-in name is the ContactMedium it uses (an EmailContact or a TelephoneNumber); its
-- credentials (biometrics in the app, the SnowTelco mobile network, a linked Google or
-- Apple account) authenticate it. A session is a CommunicationInteraction 'SES-...': its
-- means is the channel and device, its item what the customer did, and the
-- authenticationLevel of the signed-in customer's role the sign-in method. A failed
-- sign-in is an AuditRecordSecurityEvent that names the session that followed it. A chat
-- is the care contact 'INT-...' with its reason, messages and outcome items; the session
-- it was opened in (the customer's latest 'Chat' session before it) gives its channel.
-- An electronic invoice is a Notification of type 'Envio de fatura' named after the
-- invoice; a monthly invoice without one went by post.
-- Everyday use of the app and customer area is recorded from 26 August 2026; before that,
-- only the sessions behind an order, cart, chat, app request, consent change, points
-- redemption, top-up, bill payment or registration are.
-- Month keys are NULL outside the reporting calendar (DIM_MONTH starts in October 2024).
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_SESSION: one row per session, with the failed sign-ins just before it.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SESSION (
    SESSION_ID       NUMBER(38,0)  NOT NULL COMMENT 'SID CommunicationInteraction ID of the session',
    SESSION_NUMBER   VARCHAR       NOT NULL COMMENT 'Session number (CommunicationInteraction.ID), e.g. SES-20261019-500000',
    CUSTOMER_ID      NUMBER(38,0)  NOT NULL COMMENT 'Customer signed in (PartyRoleInvolvedInCommunicationInteraction)',
    START_TS         TIMESTAMP_NTZ NOT NULL COMMENT 'Start of the session, Lisbon time',
    END_TS           TIMESTAMP_NTZ COMMENT 'End of the session, Lisbon time',
    SESSION_DATE     DATE          NOT NULL COMMENT 'Day the session started',
    SESSION_MONTH    DATE          COMMENT 'Month the session started; NULL before the reporting calendar starts',
    START_HOUR       NUMBER(2,0)   NOT NULL COMMENT 'Hour of the day the session started (0 to 23)',
    DURATION_SECONDS NUMBER(9,0)   COMMENT 'Seconds from the start to the end of the session',
    CHANNEL          VARCHAR       COMMENT 'App Snow, Área de cliente (the customer area on the web) or Loja online (the online shop)',
    DEVICE           VARCHAR       COMMENT 'Android or iOS in the App Snow; Computador or Telemóvel on the web',
    SIGN_IN_METHOD   VARCHAR       COMMENT 'Biometria, Rede móvel SnowTelco, Palavra-passe, Palavra-passe e código SMS, Sessão guardada, Conta Google or Conta Apple (authenticationLevel)',
    ACTIVITY         VARCHAR       COMMENT 'What the customer did: Utilização da conta (everyday use), Carregamento, Pagamento de fatura, Pedido de apoio na app, Chat, Encomenda online, Carrinho de compras, Resgate de pontos, Gestão de consentimentos or Registo de conta',
    ACTION           VARCHAR       COMMENT 'The action in detail, e.g. Consulta de consumos, Carregamento de 15 EUR por MB WAY',
    ORDER_ID         NUMBER(38,0)  COMMENT 'Customer product order placed in the session',
    CART_ID          NUMBER(38,0)  COMMENT 'Shopping cart left in the session',
    FAILED_SIGN_INS  NUMBER(5,0)   NOT NULL COMMENT 'Failed sign-in attempts just before the session (AuditRecordSecurityEvent)',
    HAD_LOCKOUT      BOOLEAN       NOT NULL COMMENT 'TRUE when the account was locked after 5 failed attempts and the password reset before the session',
    CONSTRAINT PK_FCT_SESSION PRIMARY KEY (SESSION_ID) RELY
) COMMENT = 'Sessions in the App Snow, the customer area and the online shop (CommunicationInteraction) with channel, device, sign-in method, activity and failed sign-ins'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), fail AS (
    -- 'Antes da sessão SES-<n>': the number at the end is the session's (SES-YYYYMMDD-<n>).
    SELECT REGEXP_SUBSTR(DESCRIPTION, '([0-9]+)$', 1, 1, 'e', 1) AS SESSION_KEY, COUNT(*) AS FAILED,
           BOOLOR_AGG(NAME = 'Conta bloqueada') AS LOCKOUT
    FROM SID_ANALYTICS.COMMON.AUDIT_RECORD_SECURITY_EVENT
    WHERE NAME IN ('Autenticação falhada', 'Conta bloqueada') AND DESCRIPTION LIKE 'Antes da sessão SES-%'
    GROUP BY 1
), s AS (
    SELECT ci.COMMUNICATION_INTERACTION_ID AS SESSION_ID, ci.ID AS SESSION_NUMBER, p.PARTY_ROLE_ID AS CUSTOMER_ID,
           TO_TIMESTAMP_NTZ(LEFT(ci.PERIOD, 19)) AS START_TS, TO_TIMESTAMP_NTZ(SPLIT_PART(ci.PERIOD, '/', 2)) AS END_TS,
           SPLIT_PART(m.NAME, ' (', 1) AS CHANNEL, RTRIM(SPLIT_PART(m.NAME, ' (', 2), ')') AS DEVICE,
           r.AUTHENTICATION_LEVEL AS SIGN_IN_METHOD, it.TYPE AS ACTIVITY, it.DESCRIPTION AS ACTION,
           ci.CUSTOMER_PRODUCT_ORDER_ID, ci.SHOPPING_CART_ID
    FROM SID_ANALYTICS.COMMON.COMMUNICATION_INTERACTION ci
    JOIN SID_CORE.COMMON.PARTY_ROLE_INVOLVED_IN_COMMUNICATION_INTERACTION p ON p.COMMUNICATION_INTERACTION_ID = ci.COMMUNICATION_INTERACTION_ID
    JOIN SID_CORE.CUSTOMER.CUSTOMER c ON c.CUSTOMER_ID = p.PARTY_ROLE_ID
    LEFT JOIN SID_CORE.COMMON.COMMUNICATION_INTERACTION_MEANS m ON m.INTERACTION_ID = ci.COMMUNICATION_INTERACTION_ID
    LEFT JOIN SID_CORE.COMMON.COMMUNICATION_INTERACTION_ITEM it ON it.COMPOSITE_INTERACTION_ID = ci.COMMUNICATION_INTERACTION_ID AND it.SEQUENCE = 1
    LEFT JOIN SID_CORE.COMMON.COMMUNICATION_INTERACTION_ROLE_INVOLVED_IN ri ON ri.ATOMIC_INTERACTION_ID = it.COMMUNICATION_INTERACTION_ITEM_ID
    LEFT JOIN SID_CORE.COMMON.COMMUNICATION_INTERACTION_ROLE r ON r.COMMUNICATION_INTERACTION_ROLE_ID = ri.INTERACTION_ROLE_ID
    WHERE ci.ID LIKE 'SES-%'
)
SELECT s.SESSION_ID, s.SESSION_NUMBER, s.CUSTOMER_ID, s.START_TS, s.END_TS, s.START_TS::DATE,
       IFF(DATE_TRUNC(month, s.START_TS) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, s.START_TS)::DATE, NULL),
       HOUR(s.START_TS), DATEDIFF(second, s.START_TS, s.END_TS), s.CHANNEL, s.DEVICE, s.SIGN_IN_METHOD, s.ACTIVITY, s.ACTION,
       s.CUSTOMER_PRODUCT_ORDER_ID, s.SHOPPING_CART_ID, COALESCE(f.FAILED, 0), COALESCE(f.LOCKOUT, FALSE)
FROM s
CROSS JOIN cal
LEFT JOIN fail f ON f.SESSION_KEY = SPLIT_PART(s.SESSION_NUMBER, '-', 3)
ORDER BY s.START_TS;

-- -----------------------------------------------------------------------------
-- FCT_DIGITAL_ACCOUNT: one row per account (PartyDigitalIdentity), as it is at the end of
-- the data.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_DIGITAL_ACCOUNT (
    ACCOUNT_ID          NUMBER(38,0) NOT NULL COMMENT 'SID PartyDigitalIdentity ID',
    USER_ID             VARCHAR      COMMENT 'User ID shown in the customer area (DigitalIdentity.ID), e.g. UID-00000638',
    CUSTOMER_ID         NUMBER(38,0) COMMENT 'Customer role the account identifies (PartyRoleIsIdentifiedBy)',
    HOLDER_PARTY_ID     NUMBER(38,0) COMMENT 'Person who holds the account: the customer, or a company''s contact person (business portal)',
    STATUS              VARCHAR      NOT NULL COMMENT 'Ativa, or Encerrada 90 days after the customer left',
    OPENED_DATE         DATE         NOT NULL COMMENT 'Day the account was registered (validFor start)',
    OPENED_MONTH        DATE         COMMENT 'Month the account was registered; NULL before the reporting calendar starts',
    CLOSED_DATE         DATE         COMMENT 'Day the account was closed; NULL while open',
    SIGN_IN_NAME        VARCHAR      COMMENT 'E-mail or Número de telemóvel: what the customer signs in with (DigitalIdentityUses)',
    HAS_BIOMETRICS      BOOLEAN      NOT NULL COMMENT 'Biometric sign-in (fingerprint or face) set up in the App Snow and still active',
    BIOMETRICS_FROM     DATE         COMMENT 'Day biometric sign-in was set up',
    HAS_NETWORK_SIGN_IN BOOLEAN      NOT NULL COMMENT 'Automatic sign-in through the SnowTelco mobile network in the App Snow, still active',
    LINKED_ACCOUNT      VARCHAR      COMMENT 'Google or Apple when the account is linked to one for sign-in; NULL otherwise',
    LAST_SESSION_DATE   DATE         COMMENT 'Day of the customer''s latest session',
    CONSTRAINT PK_FCT_DIGITAL_ACCOUNT PRIMARY KEY (ACCOUNT_ID) RELY
) COMMENT = 'Customer-area, App Snow and business-portal accounts (PartyDigitalIdentity) with their customer, sign-in name and credentials'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), cust AS (
    -- The customer role; an organisation's account also identifies its contact person's role.
    SELECT ib.PARTY_DIGITAL_IDENTITY_ID AS ACCOUNT_ID, MIN(ib.PARTY_ROLE_ID) AS CUSTOMER_ID
    FROM SID_CORE.ENGAGED_PARTY.PARTY_ROLE_IS_IDENTIFIED_BY ib
    JOIN SID_CORE.CUSTOMER.CUSTOMER c ON c.CUSTOMER_ID = ib.PARTY_ROLE_ID
    GROUP BY 1
), login AS (
    SELECT u.DIGITAL_IDENTITY_ID AS ACCOUNT_ID,
           MAX(CASE WHEN e.EMAIL_CONTACT_ID IS NOT NULL THEN 'E-mail' WHEN t.TELEPHONE_NUMBER_ID IS NOT NULL THEN 'Número de telemóvel' END) AS SIGN_IN_NAME
    FROM SID_CORE.ENGAGED_PARTY.DIGITAL_IDENTITY_USES u
    LEFT JOIN SID_CORE.COMMON.EMAIL_CONTACT e ON e.EMAIL_CONTACT_ID = u.CONTACT_MEDIUM_ID
    LEFT JOIN SID_CORE.COMMON.TELEPHONE_NUMBER t ON t.TELEPHONE_NUMBER_ID = u.CONTACT_MEDIUM_ID
    GROUP BY 1
), cred AS (
    SELECT a.DIGITAL_IDENTITY_ID AS ACCOUNT_ID,
           BOOLOR_AGG(b.STATUS = 'Ativa') AS HAS_BIOMETRICS, MIN(b.VALID_FOR_START_DATE_TIME)::DATE AS BIOMETRICS_FROM,
           BOOLOR_AGG(n.STATUS = 'Ativa') AS HAS_NETWORK_SIGN_IN,
           MAX(REGEXP_SUBSTR(t.TRUST_LEVEL, 'conta ([A-Za-z]+) associada', 1, 1, 'e', 1)) AS LINKED_ACCOUNT
    FROM SID_CORE.ENGAGED_PARTY.DIGITAL_IDENTITY_IS_AUTHENTICATED_BY a
    LEFT JOIN SID_ANALYTICS.ENGAGED_PARTY.BIOMETRIC_CREDENTIAL b ON b.BIOMETRIC_CREDENTIAL_ID = a.CREDENTIAL_ID
    LEFT JOIN SID_ANALYTICS.ENGAGED_PARTY.NETWORK_CREDENTIAL n ON n.NETWORK_CREDENTIAL_ID = a.CREDENTIAL_ID
    LEFT JOIN SID_ANALYTICS.ENGAGED_PARTY.TOKEN_CREDENTIAL t ON t.TOKEN_CREDENTIAL_ID = a.CREDENTIAL_ID
    GROUP BY 1
), last_session AS (
    SELECT CUSTOMER_ID, MAX(SESSION_DATE) AS LAST_SESSION_DATE FROM SID_ANALYTICS.SEMANTIC.FCT_SESSION GROUP BY 1
)
SELECT de.PARTY_DIGITALD_ENTITY_ID, de.ID, cu.CUSTOMER_ID, de.PARTY_ID, de.STATUS, de.VALID_FOR_START_DATE_TIME::DATE,
       IFF(DATE_TRUNC(month, de.VALID_FOR_START_DATE_TIME) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, de.VALID_FOR_START_DATE_TIME)::DATE, NULL),
       de.VALID_FOR_END_DATE_TIME::DATE, l.SIGN_IN_NAME, COALESCE(cr.HAS_BIOMETRICS, FALSE), cr.BIOMETRICS_FROM,
       COALESCE(cr.HAS_NETWORK_SIGN_IN, FALSE), cr.LINKED_ACCOUNT, ls.LAST_SESSION_DATE
FROM SID_ANALYTICS.ENGAGED_PARTY.PARTY_DIGITALD_ENTITY de
CROSS JOIN cal
LEFT JOIN cust cu ON cu.ACCOUNT_ID = de.PARTY_DIGITALD_ENTITY_ID
LEFT JOIN login l ON l.ACCOUNT_ID = de.PARTY_DIGITALD_ENTITY_ID
LEFT JOIN cred cr ON cr.ACCOUNT_ID = de.PARTY_DIGITALD_ENTITY_ID
LEFT JOIN last_session ls ON ls.CUSTOMER_ID = cu.CUSTOMER_ID
ORDER BY de.VALID_FOR_START_DATE_TIME;

-- -----------------------------------------------------------------------------
-- FCT_CHAT: one row per chat, with the session it was opened in (the customer's latest
-- Chat session started up to 2 hours before it).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CHAT (
    CHAT_ID                          NUMBER(38,0)  NOT NULL COMMENT 'SID CommunicationInteraction ID of the chat (the care contact)',
    CHAT_NUMBER                      VARCHAR       NOT NULL COMMENT 'Contact number (CommunicationInteraction.ID), e.g. INT-20250129-640030',
    CUSTOMER_ID                      NUMBER(38,0)  NOT NULL COMMENT 'Customer who opened the chat',
    SESSION_ID                       NUMBER(38,0)  COMMENT 'Session the chat was opened in',
    START_TS                         TIMESTAMP_NTZ NOT NULL COMMENT 'Start of the chat, Lisbon time',
    END_TS                           TIMESTAMP_NTZ COMMENT 'End of the chat, Lisbon time',
    CHAT_DATE                        DATE          NOT NULL COMMENT 'Day of the chat',
    CHAT_MONTH                       DATE          COMMENT 'Month of the chat; NULL before the reporting calendar starts',
    START_HOUR                       NUMBER(2,0)   NOT NULL COMMENT 'Hour of the day the chat started (0 to 23)',
    IN_ASSISTANT_HOURS               BOOLEAN       NOT NULL COMMENT 'TRUE when the chat started between 09:00 and 21:00, when an assistant can take over',
    DURATION_SECONDS                 NUMBER(9,0)   COMMENT 'Seconds from the start to the end of the chat',
    CHANNEL                          VARCHAR       COMMENT 'App Snow or Área de cliente: where the chat was opened',
    DEVICE                           VARCHAR       COMMENT 'Android, iOS, Computador or Telemóvel',
    SIGN_IN_METHOD                   VARCHAR       COMMENT 'How the customer signed in to the session the chat was opened in',
    REASON                           VARCHAR       COMMENT 'Contact reason, e.g. Dúvida sobre fatura, Avaria técnica, Alteração de tarifário',
    OUTCOME                          VARCHAR       COMMENT 'Resolvido pelo assistente virtual, Transferido para um assistente or Pedido de contacto (fora do horário dos assistentes)',
    IS_RESOLVED_BY_VIRTUAL_ASSISTANT BOOLEAN       NOT NULL COMMENT 'TRUE when the virtual assistant closed the chat without an assistant',
    IS_HANDED_OVER                   BOOLEAN       NOT NULL COMMENT 'TRUE when the virtual assistant passed the chat to an assistant',
    IS_CALLBACK_REQUEST              BOOLEAN       NOT NULL COMMENT 'TRUE when, outside the assistants'' hours, the virtual assistant took a call-back request',
    MESSAGES                         NUMBER(5,0)   NOT NULL COMMENT 'Messages in the conversation: the customer''s, the virtual assistant''s, the assistant''s and notices',
    CUSTOMER_MESSAGES                NUMBER(5,0)   NOT NULL COMMENT 'Messages written by the customer',
    TICKET_NUMBER                    VARCHAR       COMMENT 'Trouble ticket opened from the chat, e.g. TT-20250129-640030',
    DISPUTED_INVOICE                 VARCHAR       COMMENT 'Invoice the customer disputed in the chat',
    CONSTRAINT PK_FCT_CHAT PRIMARY KEY (CHAT_ID) RELY
) COMMENT = 'Chats in the App Snow and the customer area with the virtual assistant and the assistants: reason, outcome, channel and messages'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), item AS (
    SELECT it.COMPOSITE_INTERACTION_ID AS CHAT_ID,
           MAX(IFF(it.TYPE = 'Resultado do chat', it.DESCRIPTION, NULL)) AS OUTCOME_TEXT,
           MAX(IFF(it.TYPE = 'Motivo do contacto', it.DESCRIPTION, NULL)) AS REASON,
           COUNT(DISTINCT IFF(it.TYPE LIKE 'Mensagem de chat%', it.COMMUNICATION_INTERACTION_ITEM_ID, NULL)) AS MESSAGES,
           COUNT(DISTINCT IFF(it.TYPE LIKE 'Mensagem de chat%' AND r.ROLE = 'Cliente', it.COMMUNICATION_INTERACTION_ITEM_ID, NULL)) AS CUSTOMER_MESSAGES
    FROM SID_CORE.COMMON.COMMUNICATION_INTERACTION_ITEM it
    LEFT JOIN SID_CORE.COMMON.COMMUNICATION_INTERACTION_ROLE_INVOLVED_IN ri ON ri.ATOMIC_INTERACTION_ID = it.COMMUNICATION_INTERACTION_ITEM_ID
    LEFT JOIN SID_CORE.COMMON.COMMUNICATION_INTERACTION_ROLE r ON r.COMMUNICATION_INTERACTION_ROLE_ID = ri.INTERACTION_ROLE_ID
    WHERE it.COMPOSITE_INTERACTION_ID IN (SELECT COMPOSITE_INTERACTION_ID FROM SID_CORE.COMMON.COMMUNICATION_INTERACTION_ITEM WHERE TYPE = 'Resultado do chat')
    GROUP BY 1
), chat AS (
    SELECT ci.COMMUNICATION_INTERACTION_ID AS CHAT_ID, ci.ID AS CHAT_NUMBER, p.PARTY_ROLE_ID AS CUSTOMER_ID,
           TO_TIMESTAMP_NTZ(LEFT(ci.PERIOD, 19)) AS START_TS, TO_TIMESTAMP_NTZ(SPLIT_PART(ci.PERIOD, '/', 2)) AS END_TS,
           i.REASON, i.OUTCOME_TEXT, SPLIT_PART(i.OUTCOME_TEXT, ' | ', 1) AS OUTCOME, i.MESSAGES, i.CUSTOMER_MESSAGES
    FROM item i
    JOIN SID_ANALYTICS.COMMON.COMMUNICATION_INTERACTION ci ON ci.COMMUNICATION_INTERACTION_ID = i.CHAT_ID
    JOIN SID_CORE.COMMON.PARTY_ROLE_INVOLVED_IN_COMMUNICATION_INTERACTION p ON p.COMMUNICATION_INTERACTION_ID = ci.COMMUNICATION_INTERACTION_ID
    JOIN SID_CORE.CUSTOMER.CUSTOMER c ON c.CUSTOMER_ID = p.PARTY_ROLE_ID
), opened_in AS (
    SELECT c.CHAT_ID, s.SESSION_ID, s.CHANNEL, s.DEVICE, s.SIGN_IN_METHOD
    FROM chat c
    JOIN SID_ANALYTICS.SEMANTIC.FCT_SESSION s ON s.CUSTOMER_ID = c.CUSTOMER_ID AND s.ACTIVITY = 'Chat'
     AND s.START_TS <= c.START_TS AND s.START_TS > DATEADD(hour, -2, c.START_TS)
    QUALIFY ROW_NUMBER() OVER (PARTITION BY c.CHAT_ID ORDER BY s.START_TS DESC) = 1
)
SELECT c.CHAT_ID, c.CHAT_NUMBER, c.CUSTOMER_ID, o.SESSION_ID, c.START_TS, c.END_TS, c.START_TS::DATE,
       IFF(DATE_TRUNC(month, c.START_TS) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, c.START_TS)::DATE, NULL),
       HOUR(c.START_TS), HOUR(c.START_TS) BETWEEN 9 AND 20, DATEDIFF(second, c.START_TS, c.END_TS),
       o.CHANNEL, o.DEVICE, o.SIGN_IN_METHOD, c.REASON, c.OUTCOME,
       COALESCE(c.OUTCOME = 'Resolvido pelo assistente virtual', FALSE), COALESCE(c.OUTCOME = 'Transferido para um assistente', FALSE),
       COALESCE(c.OUTCOME LIKE 'Pedido de contacto%', FALSE), c.MESSAGES, c.CUSTOMER_MESSAGES,
       REGEXP_SUBSTR(c.OUTCOME_TEXT, 'TT-[0-9]+-[0-9]+'), REGEXP_SUBSTR(c.OUTCOME_TEXT, ' fatura (.+)$', 1, 1, 'e', 1)
FROM chat c
CROSS JOIN cal
LEFT JOIN opened_in o ON o.CHAT_ID = c.CHAT_ID
ORDER BY c.START_TS;

-- -----------------------------------------------------------------------------
-- FCT_BILL_DELIVERY: one row per monthly invoice (OnCyclePartyBill) and how it was sent.
-- Credit notes are left out: they are sent with the next monthly invoice.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_BILL_DELIVERY (
    BILL_ID            NUMBER(38,0)  NOT NULL COMMENT 'SID OnCyclePartyBill ID (the monthly invoice document)',
    INVOICE_NUMBER     VARCHAR       NOT NULL COMMENT 'Invoice number (PartyBill.billNo), e.g. FT 2025/15712099',
    CUSTOMER_BILL_ID   NUMBER(38,0)  COMMENT 'SID CustomerBill the invoice presents',
    BILLING_ACCOUNT_ID NUMBER(38,0)  COMMENT 'SID CustomerBillingAccount billed',
    CUSTOMER_ID        NUMBER(38,0)  COMMENT 'Customer that possesses the billing account',
    ISSUE_DATE         DATE          NOT NULL COMMENT 'Day the invoice was issued: the bill run on the 1st, 8th, 15th or 22nd of the month after the service month',
    ISSUE_MONTH        DATE          COMMENT 'Month the invoice was issued and sent; NULL outside the reporting calendar',
    SERVICE_MONTH      DATE          NOT NULL COMMENT 'Month of service the invoice bills (PartyBillingCycle charge date)',
    MEDIUM             VARCHAR       COMMENT 'Papel (by post to the billing address), E-mail (PDF), Área de cliente e app Snow, or CIUS-PT (structured e-invoice through the public e-invoicing network)',
    IS_ELECTRONIC      BOOLEAN       NOT NULL COMMENT 'TRUE when the invoice was sent electronically (a Notification of type Envio de fatura)',
    SENT_AT            TIMESTAMP_NTZ COMMENT 'When the electronic invoice was sent; NULL on paper',
    DELIVERY_STATUS    VARCHAR       COMMENT 'Entregue or Não entregue (endereço inválido) for an electronic invoice; NULL on paper',
    CONSTRAINT PK_FCT_BILL_DELIVERY PRIMARY KEY (BILL_ID) RELY
) COMMENT = 'Monthly invoices and how each reached the customer: on paper or electronically (by e-mail, in the customer area and App Snow, or CIUS-PT)'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), sent AS (
    SELECT n.ID, n.STATUS, n.START_DATE, n.DESCRIPTION
    FROM SID_ANALYTICS.COMMON.NOTIFICATION n
    JOIN SID_ANALYTICS.COMMON.BUSINESS_INTERACTION_TYPE t ON t.BUSINESS_INTERACTION_TYPE_ID = n.BUSINESS_INTERACTION_TYPE_ID
    WHERE t.NAME = 'Envio de fatura'
)
SELECT oc.ON_CYCLE_PARTY_BILL_ID, oc.BILL_NO, oc.CUSTOMER_BILL_ID, cb.CUSTOMER_BILLING_ACCOUNT_ID, cp.CUSTOMER_ID, bc.BILLING_DATE::DATE,
       IFF(DATE_TRUNC(month, bc.BILLING_DATE) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, bc.BILLING_DATE)::DATE, NULL),
       DATE_TRUNC(month, bc.CHARGE_DATE)::DATE,
       CASE WHEN s.ID IS NULL THEN 'Papel' WHEN s.DESCRIPTION LIKE '%por e-mail%' THEN 'E-mail'
            WHEN s.DESCRIPTION LIKE '%área de cliente%' THEN 'Área de cliente e app Snow' WHEN s.DESCRIPTION LIKE '%CIUS-PT%' THEN 'CIUS-PT' END,
       s.ID IS NOT NULL, s.START_DATE, s.STATUS
FROM SID_ANALYTICS.ENGAGED_PARTY.ON_CYCLE_PARTY_BILL oc
CROSS JOIN cal
JOIN SID_CORE.ENGAGED_PARTY.PARTY_BILLING_CYCLE bc ON bc.PARTY_BILLING_CYCLE_ID = oc.PARTY_BILLING_CYCLE_ID
LEFT JOIN SID_CORE.CUSTOMER.CUSTOMER_BILL cb ON cb.CUSTOMER_BILL_ID = oc.CUSTOMER_BILL_ID
LEFT JOIN SID_CORE.CUSTOMER.CUSTOMER_POSSESES cp ON cp.CUSTOMER_BILLING_ACCOUNT_ID = cb.CUSTOMER_BILLING_ACCOUNT_ID
LEFT JOIN sent s ON s.ID = 'ENV-' || oc.BILL_NO
-- by month, then customer: the dashboards read whole months, the Customer 360 one customer
ORDER BY DATE_TRUNC(month, bc.BILLING_DATE), cp.CUSTOMER_ID;

-- -----------------------------------------------------------------------------
-- FCT_DIGITAL_CUSTOMER_MONTH: one row per customer and month in FCT_CUSTOMER_MONTH, with
-- the account and invoice delivery on the snapshot date and the sessions of the month.
-- Every active customer is here, with or without an account, so the account share has
-- its denominator. Age is the exact age on the snapshot date, in INE's age bands.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_DIGITAL_CUSTOMER_MONTH (
    MONTH_START      DATE         NOT NULL,
    CUSTOMER_ID      NUMBER(38,0) NOT NULL,
    IS_ACTIVE_AT_END BOOLEAN      NOT NULL COMMENT 'A customer on the snapshot date (DIM_MONTH.SNAPSHOT_DATE)',
    HAS_ACCOUNT      BOOLEAN      NOT NULL COMMENT 'Customer-area or App Snow account (for an organisation, a business-portal user) open on the snapshot date',
    SESSIONS         NUMBER(9,0)  NOT NULL COMMENT 'Sessions the customer started in the month (everyday use is recorded from 26 August 2026)',
    APP_SESSIONS     NUMBER(9,0)  NOT NULL COMMENT 'Sessions the customer started in the month in the App Snow',
    INVOICE_DELIVERY VARCHAR      COMMENT 'How invoices reach the customer on the snapshot date: Eletrónica or Papel; NULL without a billing account (prepaid)',
    AGE              NUMBER(3,0)  COMMENT 'Age of a person on the snapshot date; NULL for organisations',
    AGE_BAND         VARCHAR      COMMENT '18-24, 25-34, 35-44, 45-54, 55-64, 65-74 or 75+; NULL for organisations',
    CONSTRAINT PK_FCT_DIGITAL_CUSTOMER_MONTH PRIMARY KEY (CUSTOMER_ID, MONTH_START) RELY
) COMMENT = 'Customers by month with their digital account, sessions, invoice delivery and age (the keys of FCT_CUSTOMER_MONTH)'
AS
WITH acct AS (
    SELECT CUSTOMER_ID, MIN(OPENED_DATE) AS OPENED_DATE, MAX(COALESCE(CLOSED_DATE, '9999-12-31')) AS CLOSED_DATE
    FROM SID_ANALYTICS.SEMANTIC.FCT_DIGITAL_ACCOUNT WHERE CUSTOMER_ID IS NOT NULL GROUP BY 1
), sess AS (
    SELECT CUSTOMER_ID, DATE_TRUNC(month, SESSION_DATE)::DATE AS MONTH_START, COUNT(*) AS SESSIONS, COUNT_IF(CHANNEL = 'App Snow') AS APP_SESSIONS
    FROM SID_ANALYTICS.SEMANTIC.FCT_SESSION GROUP BY 1, 2
), inv AS (
    -- Paper until the customer accepted e-invoices, electronic from then on, for every
    -- billing account of the customer.
    SELECT PARTY_ROLE_ID AS CUSTOMER_ID,
           MIN(IFF(CONTACT_TYPE LIKE 'Fatura eletrónica%', VALID_FOR_START_DATE_TIME, NULL))::DATE AS E_FROM,
           MAX(IFF(CONTACT_TYPE LIKE 'Fatura eletrónica%', COALESCE(VALID_FOR_END_DATE_TIME, '9999-12-31'), NULL))::DATE AS E_TO,
           MIN(IFF(CONTACT_TYPE LIKE 'Fatura em papel%', VALID_FOR_START_DATE_TIME, NULL))::DATE AS P_FROM,
           MAX(IFF(CONTACT_TYPE LIKE 'Fatura em papel%', COALESCE(VALID_FOR_END_DATE_TIME, '9999-12-31'), NULL))::DATE AS P_TO
    FROM SID_ANALYTICS.COMMON.ACCOUNT_CONTACT
    WHERE CONTACT_TYPE LIKE 'Fatura%'
    GROUP BY 1
), born AS (
    SELECT c.CUSTOMER_ID, TRY_TO_DATE(SPLIT_PART(i.ALIVE_DURING, '/', 1)) AS BIRTH_DATE
    FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c
    JOIN SID_CORE.ENGAGED_PARTY.INDIVIDUAL i ON i.INDIVIDUAL_ID = c.PARTY_ID
), j AS (
    SELECT cm.MONTH_START, cm.CUSTOMER_ID, cm.IS_ACTIVE_AT_END,
           COALESCE(a.OPENED_DATE <= m.SNAPSHOT_DATE AND a.CLOSED_DATE > m.SNAPSHOT_DATE, FALSE) AS HAS_ACCOUNT,
           COALESCE(s.SESSIONS, 0) AS SESSIONS, COALESCE(s.APP_SESSIONS, 0) AS APP_SESSIONS,
           CASE WHEN inv.E_FROM <= m.SNAPSHOT_DATE AND inv.E_TO > m.SNAPSHOT_DATE THEN 'Eletrónica'
                WHEN inv.P_FROM <= m.SNAPSHOT_DATE AND inv.P_TO > m.SNAPSHOT_DATE THEN 'Papel' END AS INVOICE_DELIVERY,
           DATEDIFF(year, b.BIRTH_DATE, m.SNAPSHOT_DATE) - IFF(TO_CHAR(b.BIRTH_DATE, 'MMDD') > TO_CHAR(m.SNAPSHOT_DATE, 'MMDD'), 1, 0) AS AGE
    FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH cm
    JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH m ON m.MONTH_START = cm.MONTH_START
    LEFT JOIN acct a ON a.CUSTOMER_ID = cm.CUSTOMER_ID
    LEFT JOIN sess s ON s.CUSTOMER_ID = cm.CUSTOMER_ID AND s.MONTH_START = cm.MONTH_START
    LEFT JOIN inv ON inv.CUSTOMER_ID = cm.CUSTOMER_ID
    LEFT JOIN born b ON b.CUSTOMER_ID = cm.CUSTOMER_ID
)
SELECT MONTH_START, CUSTOMER_ID, IS_ACTIVE_AT_END, HAS_ACCOUNT, SESSIONS, APP_SESSIONS, INVOICE_DELIVERY, AGE,
       CASE WHEN AGE IS NULL THEN NULL WHEN AGE < 25 THEN '18-24' WHEN AGE < 35 THEN '25-34' WHEN AGE < 45 THEN '35-44'
            WHEN AGE < 55 THEN '45-54' WHEN AGE < 65 THEN '55-64' WHEN AGE < 75 THEN '65-74' ELSE '75+' END
FROM j
ORDER BY MONTH_START;
