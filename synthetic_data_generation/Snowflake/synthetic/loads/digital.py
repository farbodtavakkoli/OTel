"""Digital channels: the customer-area, App Snow and online-shop accounts (digital identities
with their sign-in name and credentials: password, biometrics, SnowTelco mobile network
sign-in, a linked Google or Apple account), SnowTelco as their identity provider, the
sessions behind every online order, cart, app and chat contact, consent change, app reward,
app top-up and payment and self-registration (and, from DAILY_FROM, everyday use), the
sign-in method of each, failed sign-ins and lockouts, chat conversations message by message
with the virtual assistant, the human assistant who takes over and the outcome, how each
billing account receives its invoices (paper, then e-mail, customer area or structured
CIUS-PT) and the delivery of each electronic invoice."""
from __future__ import annotations

from sidload import Entity, Link

from .ids import W, register, sid

register("digital", {
    "DIGITAL_ID": 480, "ID_SUPPLIER": 481, "CRED_PASSWORD": 482, "CRED_BIOMETRIC": 483, "CRED_NETWORK": 484,
    "CRED_TOKEN": 485, "CRED_CONTACT_ROLE": 486, "SESSION": 487, "SESSION_MEANS": 488, "SESSION_ITEM": 489,
    "SESSION_ROLE": 490, "CHAT_MESSAGE": 491, "CHAT_ROLE": 492, "CHAT_OUTCOME": 493, "ASSISTANT": 494,
    "ASSISTANT_ROLE": 495, "LOGIN_FAILURE": 496, "BILL_CONTACT": 497, "BILL_NOTICE": 498, "BILL_NOTICE_ROLE": 499,
})

END = "'<% end_date %>'"
# Accounts with their status at the end of the data; the sign-in name is the e-mail address,
# or the mobile number for holders without one.
IDENTS = f"""(SELECT d.*, IFF(d.WEB_TO <= {END}, d.WEB_TO, NULL) AS CLOSED_ON,
        IFF(d.APP_TO <= {END}, d.APP_TO, NULL) AS APP_CLOSED_ON,
        IFF(d.HAS_EMAIL, {sid("EMAIL", "d.PERSON_N")}, {sid("PHONE", "d.PERSON_N")}) AS LOGIN_MEDIUM
 FROM {W}.W_DIGITAL_ID d WHERE d.REG_DATE IS NOT NULL) d"""
SESSIONS = f"""(SELECT s.*, IFF(d.HAS_EMAIL, {sid("EMAIL", "d.PERSON_N")}, {sid("PHONE", "d.PERSON_N")}) AS LOGIN_MEDIUM
 FROM {W}.W_DIGITAL_SESSION s JOIN {W}.W_DIGITAL_ID d ON d.DIGITAL_N = s.DIGITAL_N) s"""
# Chats, with the contact-centre agent who took over a chat handed to a person (02_world_99).
CHATS = f"""(SELECT ch.*, s.AUTH_METHOD, IFF(d.HAS_EMAIL, {sid("EMAIL", "d.PERSON_N")}, {sid("PHONE", "d.PERSON_N")}) AS LOGIN_MEDIUM,
        h.AGENT_N
 FROM {W}.W_CHAT ch JOIN {W}.W_DIGITAL_ID d ON d.CUST_N = ch.CUST_N
 LEFT JOIN {W}.W_DIGITAL_SESSION s ON s.CONTACT_N = ch.CONTACT_N AND s.KIND = 4
 LEFT JOIN {W}.W_CONTACT_HANDLING h ON h.CONTACT_N = ch.CONTACT_N) ch"""
# Who wrote each message: 1 the customer, 2 the virtual assistant (and queue notices), 3 the assistant.
MESSAGES = f"""(SELECT m.*, CASE m.SPEAKER WHEN 'Cliente' THEN 1 WHEN 'Assistente' THEN 3 ELSE 2 END AS ROLE_K
 FROM {W}.W_CHAT_MESSAGE m) m"""
FAILURES = f"""(SELECT f.*, s.CHANNEL, s.DEVICE, d.LOGIN_KIND FROM {W}.W_LOGIN_FAILURE f
 JOIN {W}.W_DIGITAL_SESSION s ON s.SESSION_N = f.SESSION_N JOIN {W}.W_DIGITAL_ID d ON d.DIGITAL_N = f.DIGITAL_N) f"""
# Billing accounts with their invoice medium: paper until the customer accepted e-invoices
# (W_EINVOICE), electronic from then on. Bills keep coming for up to ~3 months after a
# customer leaves (the last usage, credits, bills run after leaving), so the delivery stays
# valid as long as the bills can still be downloaded (WEB_TO, 90 days after leaving).
ACCOUNTS = f"""(SELECT a.ACCOUNT_N, a.CUST_N, c.ACQ_DATE, d.WEB_TO AS CLOSES_ON, d.PERSON_N, d.HAS_EMAIL, e.EINV_FROM, e.MEDIUM
 FROM {W}.W_ACCOUNT a JOIN {W}.W_CUSTOMER c ON c.CUST_N = a.CUST_N
 JOIN {W}.W_DIGITAL_ID d ON d.CUST_N = a.CUST_N LEFT JOIN {W}.W_EINVOICE e ON e.CUST_N = a.CUST_N) a"""
NOTICES = f"""(SELECT b.*, c.IS_ORGANIZATION FROM {W}.W_BILL_DELIVERY b JOIN {W}.W_CUSTOMER c ON c.CUST_N = b.CUST_N
 WHERE b.MEDIUM <> 'PAPER') b"""


def period(start: str, end: str) -> str:
    return (f"TO_VARCHAR({start}, 'YYYY-MM-DD\"T\"HH24:MI:SS') || '/' || TO_VARCHAR({end}, 'YYYY-MM-DD\"T\"HH24:MI:SS')")


def uid(n: str) -> str:
    """The account's user ID, as shown in the customer area."""
    return f"'UID-' || LPAD({n}::VARCHAR, 8, '0')"


def party_sid(alias: str) -> str:
    return f"IFF({alias}.IS_ORGANIZATION, {sid('ORG', alias + '.CUST_N')}, {sid('PERSON', alias + '.CUST_N')})"


def specs() -> list:
    s: list = []
    one = "(SELECT 1 AS N) x"
    # --- SnowTelco as identity provider; the virtual assistant ---------------------------------
    s.append(Entity("DIGITALD_ENTITY_SUPPLIER", one, sid("ID_SUPPLIER", "1"),
                    {"PARTY_ID": sid("PROVIDER_PARTY", "1"), "ORGANIZATION_ID": sid("PROVIDER_PARTY", "1"),
                     "PARTY_ROLE.STATUS": "'Ativo'", "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "'2014-01-01'::TIMESTAMP_NTZ",
                     "ROOT_ENTITY.ID": "'SNOWTELCO-IDP'", "ROOT_ENTITY.NAME": "'SnowTelco - gestão de identidades digitais'",
                     "ROOT_ENTITY.DESCRIPTION": "'Contas da área de cliente, da App Snow e da loja online (autenticação e recuperação)'"},
                    label="SnowTelco as provider of the customers' digital identities"))
    s.append(Entity("SOFTWARE_RESOURCE", one, sid("ASSISTANT", "1"),
                    {"DATE": "'2024-03-01'::TIMESTAMP_NTZ", "IS_DISTRIBUTED_CURRENT": "TRUE", "TIME_VALUE": "'24 horas, 7 dias por semana'",
                     "IS_OPERATIONAL": "TRUE",
                     "ROOT_ENTITY.ID": "'ASSISTENTE-VIRTUAL'", "ROOT_ENTITY.NAME": "'Assistente virtual SnowTelco'",
                     "ROOT_ENTITY.DESCRIPTION": "'Assistente virtual (IA generativa) do chat na App Snow e na área de cliente; "
                                                "passa a conversa a um assistente das 9h às 21h (em produção desde 2024-03, est.)'"},
                    label="virtual assistant (chatbot)"))
    s.append(Entity("LOGICAL_RESOURCE_ROLE", one, sid("ASSISTANT_ROLE", "1"),
                    {"RESOURCE_ID": sid("ASSISTANT", "1"), "ENTITY_ID": sid("ASSISTANT", "1"),
                     "ROOT_ENTITY.ID": "'ASSISTENTE-VIRTUAL-CHAT'", "ROOT_ENTITY.NAME": "'Assistente virtual no chat'"},
                    label="virtual assistant's role in chats"))
    s.append(Link("LOGICAL_RESOURCE_ROLE_DESCRIBES", one,
                  {"LOGICAL_RESOURCE_ID": sid("ASSISTANT", "1"), "LOGICAL_RESOURCE_ROLE_ID": sid("ASSISTANT_ROLE", "1")},
                  label="virtual assistant -> its role"))

    # --- digital identities ----------------------------------------------------------------------
    s.append(Entity(
        "PARTY_DIGITALD_ENTITY", IDENTS, sid("DIGITAL_ID", "d.DIGITAL_N"),
        {"PARTY_ID": sid("PERSON", "d.PERSON_N"), "DIGITALD_ENTITY.ID": uid("d.DIGITAL_N"),
         "STATUS": "IFF(d.CLOSED_ON IS NULL, 'Ativa', 'Encerrada')",
         "VALID_FOR_START_DATE_TIME": "d.REG_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "d.CLOSED_ON::TIMESTAMP_NTZ",
         "SERVICE_PROVIDER_ID": sid("SERVICE_PROVIDER", "1"), "DIGITAL_IDENTITY_SUPPLIER_ID": sid("ID_SUPPLIER", "1")},
        label="customer-area and App Snow accounts (the holder, or a company's contact person)"))
    s.append(Link("PARTY_ROLE_IS_IDENTIFIED_BY", IDENTS,
                  {"PARTY_DIGITAL_IDENTITY_ID": sid("DIGITAL_ID", "d.DIGITAL_N"), "PARTY_ROLE_ID": sid("CUSTOMER", "d.CUST_N")},
                  label="customer role -> account"))
    s.append(Link("PARTY_ROLE_IS_IDENTIFIED_BY", IDENTS,
                  {"PARTY_DIGITAL_IDENTITY_ID": sid("DIGITAL_ID", "d.DIGITAL_N"), "PARTY_ROLE_ID": sid("CONTACT_ROLE", "d.CUST_N")},
                  where="d.IS_ORGANIZATION", label="company contact person's role -> business-portal account"))
    s.append(Link("DIGITAL_IDENTITY_USES", IDENTS,
                  {"CONTACT_MEDIUM_ID": "d.LOGIN_MEDIUM", "DIGITAL_IDENTITY_ID": sid("DIGITAL_ID", "d.DIGITAL_N")},
                  label="account -> sign-in name (e-mail address or mobile number)"))

    # --- credentials ------------------------------------------------------------------------------
    creds = [
        ("LOGIN_PASSWORD_CREDENTIAL", "CRED_PASSWORD", "'PW-'", "'Baixo (palavra-passe; código SMS num dispositivo novo)'",
         "d.REG_DATE", "d.CLOSED_ON", None, "passwords"),
        ("BIOMETRIC_CREDENTIAL", "CRED_BIOMETRIC", "'BIO-'", "'Substancial (impressão digital ou rosto no dispositivo, App Snow ' || d.APP_OS || ')'",
         "d.BIOMETRIC_FROM", "d.APP_CLOSED_ON", "d.BIOMETRIC_FROM IS NOT NULL", "biometric sign-in in the app"),
        ("NETWORK_CREDENTIAL", "CRED_NETWORK", "'NET-'", "'Baixo (autenticação automática pela rede móvel SnowTelco)'",
         "d.APP_FROM", "d.APP_CLOSED_ON", "d.NETWORK_LOGIN", "SnowTelco mobile network sign-in in the app"),
        ("TOKEN_CREDENTIAL", "CRED_TOKEN", "'SSO-'", "'Baixo (conta ' || d.SSO_PROVIDER || ' associada)'",
         "d.REG_DATE", "d.CLOSED_ON", "d.SSO_PROVIDER IS NOT NULL", "linked Google or Apple accounts"),
    ]
    for leaf, code, prefix, trust, start, end, where, label in creds:
        s.append(Entity(
            leaf, IDENTS, sid(code, "d.DIGITAL_N"),
            {"ID": f"{prefix} || d.DIGITAL_N", "STATUS": f"IFF({end} IS NULL, 'Ativa', 'Revogada')", "TRUST_LEVEL": trust,
             "VALID_FOR_START_DATE_TIME": f"{start}::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": f"{end}::TIMESTAMP_NTZ"},
            where=where, label=label))
        s.append(Link("DIGITAL_IDENTITY_IS_AUTHENTICATED_BY", IDENTS,
                      {"CREDENTIAL_ID": sid(code, "d.DIGITAL_N"), "DIGITAL_IDENTITY_ID": sid("DIGITAL_ID", "d.DIGITAL_N")},
                      where=where, label=f"account -> {label}"))
    valid = "TO_VARCHAR(d.REG_DATE, 'YYYY-MM-DD') || '/' || COALESCE(TO_VARCHAR(d.CLOSED_ON, 'YYYY-MM-DD'), '')"
    s.append(Link("CONTACT_MEDIUM_CREDENTIAL_ROLE", IDENTS,
                  {"CONTACT_MEDIUM_CREDENTIAL_ROLE_ID": sid("CRED_CONTACT_ROLE", "d.DIGITAL_N * 10 + 1"),
                   "ROLE": "IFF(d.HAS_EMAIL, 'Recuperação da palavra-passe (ligação por e-mail)', 'Recuperação da palavra-passe (código SMS)')",
                   "VALID_PERIOD": valid, "CREDENTIAL_ID": sid("CRED_PASSWORD", "d.DIGITAL_N"), "CONTACT_MEDIUM_ID": "d.LOGIN_MEDIUM"},
                  label="password -> recovery contact"))
    s.append(Link("CONTACT_MEDIUM_CREDENTIAL_ROLE", IDENTS,
                  {"CONTACT_MEDIUM_CREDENTIAL_ROLE_ID": sid("CRED_CONTACT_ROLE", "d.DIGITAL_N * 10 + 2"),
                   "ROLE": "'Código de verificação por SMS'", "VALID_PERIOD": valid,
                   "CREDENTIAL_ID": sid("CRED_PASSWORD", "d.DIGITAL_N"), "CONTACT_MEDIUM_ID": sid("PHONE", "d.PERSON_N")},
                  label="password -> mobile for verification codes"))
    s.append(Link("CREDENTIAL_USES_CONTACT_MEDIUM", IDENTS,
                  {"CONTACT_MEDIUM_ID": sid("PHONE", "d.PERSON_N"), "CREDENTIAL_ID": sid("CRED_NETWORK", "d.DIGITAL_N")},
                  where="d.NETWORK_LOGIN", label="network sign-in -> the SnowTelco mobile line"))

    # --- sessions ---------------------------------------------------------------------------------
    sess = sid("SESSION", "s.SESSION_N")
    s.append(Link(
        "COMMUNICATION_INTERACTION", SESSIONS,
        {"COMMUNICATION_INTERACTION_ID": sess, "ID": "'SES-' || TO_VARCHAR(s.START_TS, 'YYYYMMDD') || '-' || s.SESSION_N",
         "DESCRIPTION": "'Sessão na ' || s.CHANNEL || ': ' || s.ACTION", "PERIOD": period("s.START_TS", "s.END_TS"),
         "CUSTOMER_PRODUCT_ORDER_ID": sid("ORDER", "s.ORDER_N"), "SHOPPING_CART_ID": sid("CART", "s.CART_N")},
        label="sessions in the App Snow, the customer area and the online shop"))
    s.append(Link("COMMUNICATION_INTERACTION_MEANS", SESSIONS,
                  {"COMMUNICATION_INTERACTION_MEANS_ID": sid("SESSION_MEANS", "s.SESSION_N"),
                   "NAME": "s.CHANNEL || ' (' || s.DEVICE || ')'", "INTERACTION_ID": sess},
                  label="session channel and device"))
    s.append(Link(
        "COMMUNICATION_INTERACTION_ITEM", SESSIONS,
        {"COMMUNICATION_INTERACTION_ITEM_ID": sid("SESSION_ITEM", "s.SESSION_N"), "DESCRIPTION": "s.ACTION",
         "TYPE": "CASE s.KIND WHEN 1 THEN 'Encomenda online' WHEN 2 THEN 'Carrinho de compras' WHEN 3 THEN 'Pedido de apoio na app' "
                 "WHEN 4 THEN 'Chat' WHEN 5 THEN 'Gestão de consentimentos' WHEN 6 THEN 'Resgate de pontos' WHEN 7 THEN 'Carregamento' "
                 "WHEN 8 THEN 'Pagamento de fatura' WHEN 9 THEN 'Registo de conta' ELSE 'Utilização da conta' END",
         "SEQUENCE": "1", "PERIOD": period("s.START_TS", "s.END_TS"), "COMPOSITE_INTERACTION_ID": sess},
        label="what the customer did in the session"))
    s.append(Link("COMMUNICATION_INTERACTION_ROLE", SESSIONS,
                  {"COMMUNICATION_INTERACTION_ROLE_ID": sid("SESSION_ROLE", "s.SESSION_N"), "ROLE": "'Cliente autenticado'",
                   "AUTHENTICATION_LEVEL": "s.AUTH_METHOD", "CONTACT_MEDIUM_ID": "s.LOGIN_MEDIUM",
                   "PARTY_ROLE2_ID": sid("CUSTOMER", "s.CUST_N")},
                  label="signed-in customer and sign-in method"))
    s.append(Link("COMMUNICATION_INTERACTION_ROLE_INVOLVED_IN", SESSIONS,
                  {"ATOMIC_INTERACTION_ID": sid("SESSION_ITEM", "s.SESSION_N"), "INTERACTION_ROLE_ID": sid("SESSION_ROLE", "s.SESSION_N")},
                  label="session action -> signed-in customer"))
    s.append(Link("PARTY_ROLE_INVOLVED_IN_COMMUNICATION_INTERACTION", SESSIONS,
                  {"COMMUNICATION_INTERACTION_ID": sess, "PARTY_ROLE_ID": sid("CUSTOMER", "s.CUST_N")},
                  label="session -> customer"))

    # --- chats: roles, messages and outcome, on the care contact (engagement.py) ------------------
    s.append(Link("COMMUNICATION_INTERACTION_ROLE", CHATS,
                  {"COMMUNICATION_INTERACTION_ROLE_ID": sid("CHAT_ROLE", "ch.CONTACT_N * 10 + 1"), "ROLE": "'Cliente'",
                   "AUTHENTICATION_LEVEL": "ch.AUTH_METHOD", "CONTACT_MEDIUM_ID": "ch.LOGIN_MEDIUM",
                   "PARTY_ROLE2_ID": sid("CUSTOMER", "ch.CUST_N")},
                  label="chat: the customer"))
    s.append(Link("COMMUNICATION_INTERACTION_ROLE", CHATS,
                  {"COMMUNICATION_INTERACTION_ROLE_ID": sid("CHAT_ROLE", "ch.CONTACT_N * 10 + 2"), "ROLE": "'Assistente virtual'",
                   "RESOURCE_ROLE2_ID": sid("ASSISTANT_ROLE", "1")},
                  label="chat: the virtual assistant"))
    s.append(Link("COMMUNICATION_INTERACTION_ROLE", CHATS,
                  {"COMMUNICATION_INTERACTION_ROLE_ID": sid("CHAT_ROLE", "ch.CONTACT_N * 10 + 3"), "ROLE": "'Assistente (apoio ao cliente)'",
                   "PARTY_ROLE2_ID": sid("CC_REP", "ch.AGENT_N")},
                  where="ch.OUTCOME = 'ASSISTENTE'", label="chat: the contact-centre agent who took over (care.py)"))
    s.append(Link(
        "COMMUNICATION_INTERACTION_ITEM", MESSAGES,
        {"COMMUNICATION_INTERACTION_ITEM_ID": sid("CHAT_MESSAGE", "m.MESSAGE_N"), "DESCRIPTION": "m.TEXT",
         "TYPE": "'Mensagem de chat: ' || m.KIND", "SEQUENCE": "1 + m.SEQ", "PERIOD": period("m.SENT_TS", "m.SENT_TS"),
         "COMPOSITE_INTERACTION_ID": sid("INTERACTION", "m.CONTACT_N")},
        label="chat messages"))
    s.append(Link("COMMUNICATION_INTERACTION_ROLE_INVOLVED_IN", MESSAGES,
                  {"ATOMIC_INTERACTION_ID": sid("CHAT_MESSAGE", "m.MESSAGE_N"), "INTERACTION_ROLE_ID": sid("CHAT_ROLE", "m.CONTACT_N * 10 + m.ROLE_K")},
                  label="chat message -> who wrote it"))
    s.append(Link(
        "COMMUNICATION_INTERACTION_ITEM", CHATS,
        {"COMMUNICATION_INTERACTION_ITEM_ID": sid("CHAT_OUTCOME", "ch.CONTACT_N"),
         "DESCRIPTION": "CASE ch.OUTCOME WHEN 'ASSISTENTE_VIRTUAL' THEN 'Resolvido pelo assistente virtual' "
                        "WHEN 'ASSISTENTE' THEN 'Transferido para um assistente' ELSE 'Pedido de contacto (fora do horário dos assistentes)' END "
                        "|| COALESCE(' | ' || ch.TICKET_ID, '') || COALESCE(' | fatura ' || ch.DISPUTED_INVOICE, '')",
         "TYPE": "'Resultado do chat'", "SEQUENCE": "20", "PERIOD": period("ch.END_TS", "ch.END_TS"),
         "COMPOSITE_INTERACTION_ID": sid("INTERACTION", "ch.CONTACT_N")},
        label="chat outcome"))

    # --- failed sign-ins ------------------------------------------------------------------------------
    s.append(Entity(
        "AUDIT_RECORD_SECURITY_EVENT", FAILURES, sid("LOGIN_FAILURE", "f.FAILURE_N"),
        {"LOG_DATA": f"'utilizador=' || {uid('f.DIGITAL_N')} || '; identificador=' || f.LOGIN_KIND || '; canal=' || f.CHANNEL "
                     "|| '; dispositivo=' || f.DEVICE || '; resultado=' || f.OUTCOME",
         "COMMENTS": "f.OUTCOME", "SECURITY_EVENT.VALID_FOR_START_DATE_TIME": "f.FAILED_TS",
         "ROOT_ENTITY.ID": "'AUT-' || f.FAILURE_N",
         "ROOT_ENTITY.NAME": "IFF(f.OUTCOME LIKE 'Conta bloqueada%', 'Conta bloqueada', 'Autenticação falhada')",
         "ROOT_ENTITY.DESCRIPTION": "'Antes da sessão SES-' || f.SESSION_N"},
        label="failed sign-ins and lockouts"))

    # --- invoice delivery -----------------------------------------------------------------------------
    paper = "a.EINV_FROM IS NULL OR a.EINV_FROM > a.ACQ_DATE"
    s.append(Link(
        "ACCOUNT_CONTACT", ACCOUNTS,
        {"ACCOUNT_CONTACT_ID": sid("BILL_CONTACT", "a.ACCOUNT_N * 10 + 1"), "CONTACT_TYPE": "'Fatura em papel (morada de faturação)'",
         "VALID_FOR_START_DATE_TIME": "a.ACQ_DATE::TIMESTAMP_NTZ",
         "VALID_FOR_END_DATE_TIME": f"IFF(COALESCE(a.EINV_FROM, a.CLOSES_ON) <= {END}, COALESCE(a.EINV_FROM, a.CLOSES_ON), NULL)::TIMESTAMP_NTZ",
         "PARTY_ROLE_ID": sid("CUSTOMER", "a.CUST_N"), "ACCOUNT_ID": sid("BILLING_ACCOUNT", "a.ACCOUNT_N")},
        where=paper, label="invoices on paper (until the customer accepted e-invoices)"))
    s.append(Link(
        "ACCOUNT_CONTACT", ACCOUNTS,
        {"ACCOUNT_CONTACT_ID": sid("BILL_CONTACT", "a.ACCOUNT_N * 10 + 2"),
         "CONTACT_TYPE": "CASE a.MEDIUM WHEN 'EMAIL' THEN 'Fatura eletrónica (e-mail)' WHEN 'APP' THEN 'Fatura eletrónica (área de cliente e app Snow)' "
                         "ELSE 'Fatura eletrónica estruturada (CIUS-PT)' END",
         "VALID_FOR_START_DATE_TIME": "a.EINV_FROM::TIMESTAMP_NTZ",
         "VALID_FOR_END_DATE_TIME": f"IFF(a.CLOSES_ON <= {END}, a.CLOSES_ON, NULL)::TIMESTAMP_NTZ",
         "PARTY_ROLE_ID": sid("CUSTOMER", "a.CUST_N"), "ACCOUNT_ID": sid("BILLING_ACCOUNT", "a.ACCOUNT_N")},
        where="a.EINV_FROM IS NOT NULL", label="electronic invoices (accepted by the customer, CIVA art. 36.º n.º 10)"))
    for k, where in ((1, paper), (2, "a.EINV_FROM IS NOT NULL")):
        s.append(Link("CUSTOMER_BILLING_ACCOUNT_CONTACTED_VIA", ACCOUNTS,
                      {"CUSTOMER_BILLING_ACCOUNT_CONTACT_ID": sid("BILL_CONTACT", f"a.ACCOUNT_N * 10 + {k}"),
                       "CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "a.ACCOUNT_N")},
                      where=where, label="billing account -> invoice delivery"))
    s.append(Link("ACCT_CONTACT_ASSESSED_VIA", ACCOUNTS,
                  {"CONTACT_MEDIUM_ID": sid("POSTAL", "a.CUST_N"), "PARTY_ACCOUNT_CONTACT_ID": sid("BILL_CONTACT", "a.ACCOUNT_N * 10 + 1")},
                  where=paper, label="paper invoices -> billing address"))
    s.append(Link("ACCT_CONTACT_ASSESSED_VIA", ACCOUNTS,
                  {"CONTACT_MEDIUM_ID": sid("EMAIL", "a.PERSON_N"), "PARTY_ACCOUNT_CONTACT_ID": sid("BILL_CONTACT", "a.ACCOUNT_N * 10 + 2")},
                  where="a.EINV_FROM IS NOT NULL AND a.MEDIUM = 'EMAIL'", label="e-invoices -> e-mail address"))
    s.append(Entity(
        "COMMON.NOTIFICATION", NOTICES, sid("BILL_NOTICE", "b.BILL_N"),
        {"BUSINESS_INTERACTION.ID": "'ENV-' || b.INVOICE_NO", "START_DATE": "b.SENT_TS", "END_DATE": "b.SENT_TS",
         "BUSINESS_INTERACTION.STATUS": "b.STATUS",
         "BUSINESS_INTERACTION.DESCRIPTION": "'Fatura ' || b.INVOICE_NO || CASE b.MEDIUM WHEN 'EMAIL' THEN ' enviada por e-mail (PDF)' "
                                             "WHEN 'APP' THEN ' disponível na área de cliente e na app Snow (aviso na app)' "
                                             "ELSE ' enviada em formato estruturado CIUS-PT pela rede de faturação eletrónica pública' END",
         "BUSINESS_INTERACTION_TYPE_ID": sid("BI_TYPE", "10")},
        label="electronic invoice deliveries"))
    s.append(Entity(
        "PARTY_INTERACTION_ROLE", NOTICES, sid("BILL_NOTICE_ROLE", "b.BILL_N"),
        {"BUSINESS_INTERACTION_ROLE.NAME": "'Destinatário'", "BUSINESS_INTERACTION_ID": sid("BILL_NOTICE", "b.BILL_N"),
         "PARTY_ID": party_sid("b"), "PARTY_ROLE_ID": sid("CUSTOMER", "b.CUST_N")},
        label="invoice delivery -> customer"))
    return s
