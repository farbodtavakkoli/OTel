"""SID load module (data release V5): payments: payment agreements on bills in dunning, refunds of
credit notes on paid bills, handsets paid at checkout, the billing accounts' sub-ledger assignment,
the prepaid cards' accounts and credit, contestations the customer withdrew, and the municipal TMDP fee
(02_world_99f_payments; the TMDP rates and bill lines are 02_world_70's). The TMDP lines themselves
are bill lines, loaded with the other charges in billing.py.

Prepaid credit: in SID a card's credit is a CustomerBillingAccountBalance, an AccountBalance of a
CustomerBillingAccount, and the card's 'Saldo pré-pago' payment method (an AccountBalancePM,
parties.py) pays with it. The world bills no prepaid customer, so W_ACCOUNT holds no account for one
(02_world_30) and SID had none: this module writes each card's prepaid billing account, numbered as
W_ACCOUNT numbers a main account (CUST_N * 100, which no W_ACCOUNT row uses), its credit
(W_PREPAID_CREDIT, which never goes below zero) and, for every top-up (02_world_72), a payment item that
credits it. The top-up's payment item settles no bill, so it is not a collection step."""
from __future__ import annotations

from sidload import Entity, Link

from .catalog import vals
from .ids import W, register, sid

register("payments", {
    "PAYMENT_PLAN": 98,      # payment agreements: n = the account's oldest bill in dunning (W_PAYMENT_AGREEMENT.AGREEMENT_N)
    "PAYMENT_V5": 99,        # CUSTOMER_PAYMENT: refunds n = CN_N; checkout payments 1e12 + ORDER_N;
                             # CUSTOMER_PAYMENT_ITEM of a top-up: 2e12 + LINE_SEQ * 100 + month (billing.py's TOPUP n)
    "WD_DISPUTE": 333,       # COMMON.DISPUTED_AMOUNT of a withdrawn contestation: n = its contact (W_DISPUTE_WITHDRAWN.WITHDRAWN_N)
    "WD_ACTIVITY": 334,      # DAA_CREATED n = WITHDRAWN_N; DAA_CANCELLED 1e12 + WITHDRAWN_N
    "TMDP_DEF": 335,         # COMPLEX_TAX_DEFINITION: 1 (TMDP)
    "BA_ASSIGNMENT": 336,    # CUSTOMER_BILLING_ACCOUNT_ASSIGNMENT: n = ACCOUNT_N
    "TMDP_RULE": 337,        # TAX_RULE: n = YEAR * 10000 + DICOFRE
    "CHECKOUT_PM": 338,      # shared payment methods at checkout: 1 card, 2 cash
    "BALANCE_RULE": 339,     # BALANCE_USAGE_RULE: k; prepaid credit (ACCOUNT_BALANCE) 1e12 + ACCOUNT_N; its type 2e12 + 1
    "WD_ROLE": 340,          # PARTY_INTERACTION_ROLE of a withdrawn contestation: n = WITHDRAWN_N
})

E12 = "1000000000000"
# W3's sub-ledger account of a customer (accounts_links.py, code 189: n = CUST_N).
FINANCIAL_ACCOUNT = f"{W}.SYN_ID(189, a.CUST_N)"

# Prepaid cards, one row each with its credit (02_world_99f), and their top-ups numbered as billing.py
# numbers them (TOPUP: LINE_SEQ * 100 + the month). Codes shared with offsets: 339 holds the balance
# rules (1-3), the cards' credit balances (1e12 + ACCOUNT_N) and the prepaid balance type (2e12 + 1);
# 99 holds the top-ups' payment items at 2e12 + the top-up's number.
PREPAID = f"{W}.W_PREPAID_CREDIT p"
PREPAID_BALANCE = sid("BALANCE_RULE", f"{E12} + p.ACCOUNT_N")
PREPAID_BALANCE_TYPE = sid("BALANCE_RULE", "2000000000001")
TOPUPS = f"""(SELECT t.*, l.LINE_SEQ, DATEDIFF(month, '<% start_date %>', t.TOPUP_DATE) AS MONTH_IDX
 FROM {W}.W_TOPUP t JOIN {W}.W_LINE l ON l.LINE_N = t.LINE_N) t"""
TOPUP_ITEM = sid("PAYMENT_V5", "2000000000000 + t.LINE_SEQ * 100 + t.MONTH_IDX")

# Rules of the prepaid main credit (the Snow Cartão has no bonus credit). Premium-rate services barred by
# default (Decreto-Lei 177/99 as amended by Decreto-Lei 63/2009, as recalled, not checked); the EUR 50
# default cut-off of data roaming outside the EU (Regulamento (UE) 2022/612, as 02_world_68 applies it).
BALANCE_RULES = [
    (1, "BUR-SALDO-PRINCIPAL",
     "Saldo principal do Snow Cartão: paga a mensalidade do tarifário, as comunicações nacionais fora do plafond e o roaming "
     "(na UE/EEE ao preço nacional, fora da UE ao preço da zona); sem saldo de oferta"),
    (2, "BUR-VALOR-ACRESCENTADO",
     "Serviços de valor acrescentado (números 760, 761, 762 e SMS de valor acrescentado): barrados por defeito; o saldo só os paga "
     "depois de o cliente pedir o desbarramento"),
    (3, "BUR-ROAMING-FORA-UE",
     "Dados em roaming fora da UE: cortados quando o consumo do mês atinge 50 € sem IVA, salvo pedido do cliente para continuar"),
]

KIND_PT = ("CASE w.KIND WHEN 'ROAMING' THEN 'consumos de roaming fora da UE' WHEN 'PACOTES_DADOS' THEN 'pacotes de dados adicionais' "
           "ELSE 'atualização de preço' END")
EUR = "REPLACE(TO_VARCHAR({x}, 'FM9999990.00'), '.', ',') || ' €'"
CHANNEL_PT = "CASE s.SALES_CHANNEL WHEN 1 THEN 'loja SnowTelco' WHEN 2 THEN 'loja online' ELSE 'televendas' END"

AGREEMENTS = f"{W}.W_PAYMENT_AGREEMENT a"
WITHDRAWN = f"""(SELECT w.*, c.IS_ORGANIZATION FROM {W}.W_DISPUTE_WITHDRAWN w JOIN {W}.W_CUSTOMER c ON c.CUST_N = w.CUST_N) w"""
REFUNDS = f"{W}.W_REFUND r"
SALES = f"{W}.W_CHECKOUT_SALE s"


def specs() -> list:
    s: list = []
    # --- TMDP, the municipal rights-of-way fee: one levy, a rule per municipality and year ------------
    s.append(Entity(
        "COMPLEX_TAX_DEFINITION", "(SELECT 1 AS N) x", sid("TMDP_DEF", "1"),
        {"TAX_DEFINITION.ID": "'TMDP'", "NAME": "'Taxa Municipal de Direitos de Passagem (TMDP)'", "CATEGORY": "'Taxa municipal'",
         "TYPE": "'Percentual sobre a fatura de serviços em local fixo'", "DEFINES_EXEMPTION": "FALSE",
         # Lei 5/2004, de 10 de fevereiro (art. 106.º), in force from the day after.
         "VALID_FOR_START_DATE_TIME": "'2004-02-11'::TIMESTAMP_NTZ"},
        label="the TMDP levy (complex tax: a rate per municipality)"))
    s.append(Entity(
        "TAX_RULE", f"{W}.W_TMDP_RATE r", sid("TMDP_RULE", "r.YEAR * 10000 + r.DICOFRE::INT"),
        {"ROOT_ENTITY.ID": "'TMDP-' || r.YEAR || '-' || r.DICOFRE", "ROOT_ENTITY.NAME": "'TMDP ' || r.MUNICIPALITY || ' ' || r.YEAR",
         "ROOT_ENTITY.DESCRIPTION": "'Município de ' || r.MUNICIPALITY || ': ' || REPLACE(TO_VARCHAR(r.RATE * 100, 'FM0.00'), '.', ',') "
                                    "|| '% sobre cada fatura de serviços de comunicações eletrónicas em local fixo emitida a clientes do município, de ' "
                                    "|| TO_VARCHAR(r.VALID_FROM, 'DD/MM/YYYY') || ' a ' || TO_VARCHAR(r.VALID_TO, 'DD/MM/YYYY') "
                                    "|| ' (Lei 5/2004, art. 106.º; percentual aprovado pelo município até ao fim do ano anterior)' "
                                    "|| IFF(r.ON_CONSUMER_BILLS, '', '; não refletida nas faturas de consumidores (Lei 42/2016, art. 85.º)')",
         "KEY_WORDS": "'TMDP, taxa municipal de direitos de passagem, ' || r.MUNICIPALITY",
         "USAGE": "'Tributação da faturação'", "IS_MANDATORY_EVALUATION": "TRUE", "HAS_SUB_RULES": "FALSE", "IS_CNF": "TRUE",
         "COMPLEX_TAX_DEFINITION_ID": sid("TMDP_DEF", "1")},
        label="TMDP rules: each levying municipality's rate, year by year"))

    # --- the billing accounts' sub-ledger: every accounting event of an account posts to its customer's account ---
    s.append(Link(
        "CUSTOMER_BILLING_ACCOUNT_ASSIGNMENT", f"{W}.W_ACCOUNT a",
        {"CUSTOMER_BILLING_ACCOUNT_ASSIGNMENT_ID": sid("BA_ASSIGNMENT", "a.ACCOUNT_N"),
         "ASSIGNMENT_PURPOSE": "'Faturas, pagamentos, notas de crédito, reembolsos e abates da conta de faturação, na conta corrente "
                               "do cliente (SNC 211 Clientes c/c)'",
         "IS_DEFAULT": "TRUE", "CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "a.ACCOUNT_N"), "FINANCIAL_ACCOUNT_ID": FINANCIAL_ACCOUNT},
        label="billing account -> its customer's sub-ledger account"))

    # --- payment agreements on bills in dunning ------------------------------------------------------------
    s.append(Link(
        "PAYMENT_PLAN", AGREEMENTS,
        {"PAYMENT_PLAN_ID": sid("PAYMENT_PLAN", "a.AGREEMENT_N"), "ID": "a.AGREEMENT_ID",
         "TYPE": "IFF(a.INSTALMENTS > 1, 'Plano de prestações', 'Acordo de pagamento')",
         "TOTAL_AMOUNT": "a.TOTAL_AMOUNT", "TOTAL_AMOUNT_CURRENCY": "'EUR'", "MAX_AMOUNT": "a.MAX_AMOUNT", "MAX_AMOUNT_CURRENCY": "'EUR'",
         "MAX_TRIAL_TIMES": "IFF(a.PAYMENT_METHOD = 'DEBITO_DIRETO', 2, 1)", "PAYMENT_DAY": "DAY(a.FIRST_DUE)",
         "PAYMENT_PERIOD": "IFF(a.INSTALMENTS > 1, 'Mensal (' || a.INSTALMENTS || ' prestações)', 'Pagamento único')",
         "PRIORITY": "1", "STATUS": "a.STATUS",
         "VALID_FOR_START_DATE_TIME": "a.AGREED_TS", "VALID_FOR_END_DATE_TIME": "COALESCE(a.ENDED_ON, a.LAST_DUE)::TIMESTAMP_NTZ"},
        label="payment agreements (a date to pay, or instalments) on bills in dunning"))
    s.append(Link(
        "PAYMENT_PLAN_APPLIED_TO_CUSTOMER_BILLING_ACCOUNT", AGREEMENTS,
        {"CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "a.ACCOUNT_N"), "PAYMENT_PLAN_ID": sid("PAYMENT_PLAN", "a.AGREEMENT_N")},
        label="payment agreement -> the billing account in debt"))
    s.append(Link(
        "PAYMENT_PLAN_USE_PAYMENT_METHOD", AGREEMENTS,
        {"PAYMENT_METHOD_ID": sid("PAYMENT_METHOD", "a.CUST_N"), "PAYMENT_PLAN_ID": sid("PAYMENT_PLAN", "a.AGREEMENT_N")},
        label="payment agreement -> the customer's payment method"))

    # --- refunds of credit notes on paid bills --------------------------------------------------------------
    s.append(Entity(
        "CUSTOMER_PAYMENT", REFUNDS, sid("PAYMENT_V5", "r.REFUND_N"),
        {"CUSTOMER_PAYMENT.PAYMENT_METHOD_ID": sid("PAYMENT_METHOD", "r.CUST_N"),
         "PARTY_PAYMENT.PAYMENT_METHOD_ID": sid("PAYMENT_METHOD", "r.CUST_N"),
         "CUSTOMER_ID": sid("CUSTOMER", "r.CUST_N"),
         "AMOUNT": "r.AMOUNT", "AMOUNT_CURRENCY": "'EUR'", "REMAINING_AMOUNT": "0", "REMAINING_AMOUNT_CURRENCY": "'EUR'",
         "PARTY_PAYMENT.DATE": "r.REFUND_DATE::TIMESTAMP_NTZ",
         "PARTY_PAYMENT.DESCRIPTION": "'Reembolso da nota de crédito ' || r.NC_NO || ' (fatura ' || r.INVOICE_NO || ' paga): ' || r.REFUND_VIA",
         "DIRECTION": "'Pagamento'", "PARTY_PAYMENT.ID": "r.REFUND_NO", "PARTY_PAYMENT.STATUS": "'Confirmado'",
         "PARTY_ROLE_ID": sid("CUSTOMER", "r.CUST_N"), "PARTY_ROLE_ID_2": sid("SERVICE_PROVIDER", "1"),
         "BANK_ACCOUNT_ID": f"IFF(r.PAYMENT_METHOD IN ('DEBITO_DIRETO', 'CARTAO'), {sid('BANK_ACCOUNT', 'r.CUST_N')}, NULL)"},
        label="refunds of credit notes on bills already paid"))
    s.append(Link(
        "CUSTOMER_PAYMENT_MADE_TO_CUST_ACC", REFUNDS,
        {"CUSTOMER_BILLING_ACCOUNT2_ID": sid("BILLING_ACCOUNT", "r.ACCOUNT_N"), "CUSTOMER_PAYMENT_ID": sid("PAYMENT_V5", "r.REFUND_N")},
        label="refund -> the billing account it is paid to"))

    # --- handsets paid at checkout ---------------------------------------------------------------------------
    s.append(Entity("BANK_CARD_PM", "(SELECT 1 AS N) x", sid("CHECKOUT_PM", "1"),
                    {"NAME": "'Cartão bancário'", "ID": "'CANAL-CARTAO'",
                     "DESCRIPTION": "'Pagamentos com cartão na loja (TPA) e na loja online'",
                     "PAYMENT_METHOD_SPECIFICATION_ID": sid("PM_SPEC", "4")},
                    label="checkout channel: bank card"))
    s.append(Entity("CASH_PM", "(SELECT 1 AS N) x", sid("CHECKOUT_PM", "2"),
                    {"NAME": "'Numerário'", "ID": "'CANAL-NUMERARIO'", "DESCRIPTION": "'Pagamentos em numerário nas lojas SnowTelco'",
                     "CASHIER_INFO": "'Caixa da loja SnowTelco'"},
                    label="checkout channel: cash"))
    pm = (f"CASE s.PAYMENT_METHOD WHEN 'CARTAO' THEN {sid('CHECKOUT_PM', '1')} WHEN 'NUMERARIO' THEN {sid('CHECKOUT_PM', '2')} "
          f"WHEN 'MBWAY' THEN {sid('SHARED_PAYMENT_METHOD', '1')} ELSE {sid('SHARED_PAYMENT_METHOD', '2')} END")
    s.append(Entity(
        "CUSTOMER_PAYMENT", SALES, sid("PAYMENT_V5", f"{E12} + s.ORDER_N"),
        {"CUSTOMER_PAYMENT.PAYMENT_METHOD_ID": pm, "PARTY_PAYMENT.PAYMENT_METHOD_ID": pm,
         "CUSTOMER_ID": sid("CUSTOMER", "s.CUST_N"),
         "AMOUNT": "s.AMOUNT", "AMOUNT_CURRENCY": "'EUR'", "REMAINING_AMOUNT": "0", "REMAINING_AMOUNT_CURRENCY": "'EUR'",
         "PARTY_PAYMENT.DATE": "s.PAID_TS",
         "PARTY_PAYMENT.DESCRIPTION": "'Venda a pronto pagamento (' || " + CHANNEL_PT + " || '): ' || s.ITEMS || ' - encomenda ENC-' "
                                      "|| YEAR(s.ORDER_DATE) || '-' || LPAD(s.ORDER_N::VARCHAR, 9, '0') || ' (' || CASE s.PAYMENT_METHOD "
                                      "WHEN 'CARTAO' THEN 'cartão' WHEN 'NUMERARIO' THEN 'numerário' WHEN 'MBWAY' THEN 'MB WAY' "
                                      "ELSE 'referência Multibanco' END || ')'",
         "DIRECTION": "'Recebimento'", "PARTY_PAYMENT.ID": "s.FR_NO", "PARTY_PAYMENT.STATUS": "'Confirmado'",
         "PARTY_ROLE_ID": sid("CUSTOMER", "s.CUST_N"), "PARTY_ROLE_ID_2": sid("SERVICE_PROVIDER", "1")},
        label="handsets paid at checkout (invoice-receipt FR series)"))
    s.append(Link(
        "CUSTOMER_PRODUCT_ORDER_PAID_THROUGH", SALES,
        {"CUSTOMER_PRODUCT_ORDER_ID": sid("ORDER", "s.ORDER_N"), "CUSTOMER_PAYMENT_ID": sid("PAYMENT_V5", f"{E12} + s.ORDER_N")},
        label="order -> its checkout payment"))
    s.append(Link(
        "CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM_PAID_TRHROUGH", SALES,
        {"CUSTOMER_PAYMENT_ID": sid("PAYMENT_V5", f"{E12} + s.ORDER_N"),
         "CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM_ID": sid("OFFER_ORDER_ITEM", "s.OFFER_ITEM_N")},
        label="offering order item the handsets were sold with -> the checkout payment"))

    # --- the prepaid credit's usage rules ----------------------------------------------------------------------
    s.append(Link(
        "BALANCE_USAGE_RULE", vals(["N", "CODE", "DESCR"], BALANCE_RULES),
        {"BALANCE_USAGE_RULE_ID": sid("BALANCE_RULE", "v.N"), "ID": "v.CODE", "DESCRIPTION": "v.DESCR",
         "VALID_FOR_START_DATE_TIME": "'2010-01-01'::TIMESTAMP_NTZ"},
        label="what the prepaid main credit may pay for"))

    # --- prepaid cards: the card's account, its credit, and the top-ups that credit it ---------------------------
    # A prepaid account is never in debt: no dunning scenario, and no credit beyond what was topped up.
    s.append(Entity(
        "CUSTOMER_BILLING_ACCOUNT", PREPAID, sid("BILLING_ACCOUNT", "p.ACCOUNT_N"),
        {"ID": "'CF' || LPAD(p.ACCOUNT_N::VARCHAR, 10, '0')", "NAME": "'Conta pré-paga (Snow Cartão)'",
         "STATUS": "IFF(p.END_DATE IS NULL, 'Ativa', 'Encerrada')", "TYPE": "'Conta pré-paga'",
         "PAYMENT_METHOD_ID": sid("PAYMENT_METHOD", "p.CUST_N"), "CREDIT_LIMIT": "'0 EUR'",
         "PIN": "LPAD(MOD(ABS(HASH(p.ACCOUNT_N, 'pin')), 10000)::VARCHAR, 4, '0')"},
        label="prepaid billing accounts (one per Snow Cartão)"))
    s.append(Link(
        "CUSTOMER_POSSESES", PREPAID,
        {"CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "p.ACCOUNT_N"), "CUSTOMER_ID": sid("CUSTOMER", "p.CUST_N")},
        label="customer -> prepaid billing account"))
    s.append(Link(
        "ACCOUNT_BALANCE_TYPE", "(SELECT 1 AS N) x",
        {"ACCOUNT_BALANCE_TYPE_ID": PREPAID_BALANCE_TYPE, "ID": "'TSA-PRE-PAGO'", "NAME": "'Saldo pré-pago'",
         "DESCRIPTION": "'Crédito do cartão pré-pago: carregamentos menos as mensalidades e os consumos debitados; nunca negativo'",
         "BALANCE_CLASS": "'Monetário (pré-pago)'", "VALID_FOR_START_DATE_TIME": "'2005-01-01'::TIMESTAMP_NTZ"},
        label="balance type: prepaid credit"))
    # The card's credit on the last day of the data, or what was left on it when it ended.
    s.append(Entity(
        "CUSTOMER_BILLING_ACCOUNT_BALANCE", PREPAID, PREPAID_BALANCE,
        {"ID": "'SLD-CF' || LPAD(p.ACCOUNT_N::VARCHAR, 10, '0')", "REMAINING_AMOUNT": "TO_VARCHAR(p.CREDIT_EUR, 'FM9999999990.00') || ' EUR'",
         "VALID_FOR_START_DATE_TIME": "p.START_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "p.END_DATE::TIMESTAMP_NTZ",
         "ACCOUNT_ID": sid("BILLING_ACCOUNT", "p.ACCOUNT_N"), "CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "p.ACCOUNT_N")},
        label="prepaid credit of each card"))
    s.append(Link(
        "ACCOUNT_BALANCE_TYPE_DESCRIBES", PREPAID,
        {"ACCOUNT_BALANCE_ID": PREPAID_BALANCE, "ACCOUNT_BALANCE_TYPE_ID": PREPAID_BALANCE_TYPE},
        label="prepaid credit -> its type"))
    s.append(Link(
        "ACCOUNT_BALANCE_PM_PAYS_WITH", PREPAID,
        {"ACCOUNT_BALANCE_PM_ID": sid("PAYMENT_METHOD", "p.CUST_N"), "CUSTOMER_BILLING_ACCOUNT_BALANCE_ID": PREPAID_BALANCE},
        label="'Saldo pré-pago' payment method -> the card's credit it pays with"))
    s.append(Link(
        "CUSTOMER_BILLING_ACCOUNT_BALANCE_CONSTRAINED_BY", f"{PREPAID} CROSS JOIN {vals(['N', 'CODE', 'DESCR'], BALANCE_RULES)}",
        {"CUSTOMER_BILLING_ACCOUNT_BALANCE2_ID": PREPAID_BALANCE, "BALANCE_USAGE_RULE_ID": sid("BALANCE_RULE", "v.N")},
        label="prepaid credit -> the usage rules on it"))
    s.append(Link(
        "CUSTOMER_PAYMENT_ITEM", TOPUPS,
        {"CUSTOMER_PAYMENT_ITEM_ID": TOPUP_ITEM, "APPLIED_AMOUNT": "t.AMOUNT", "APPLIED_AMOUNT_CURRENCY": "'EUR'",
         "CUSTOMER_PAYMENT_ID": sid("TOPUP", "t.LINE_SEQ * 100 + t.MONTH_IDX")},
        label="top-up -> its application to the card's credit (no bill)"))
    s.append(Link(
        "CUSTOMER_BILLING_ACCOUNT_BALANCE_TAKEN_AS_PAYMENT_TARGET", TOPUPS,
        # the column is named after the payment method, but it holds the balance
        {"ACCOUNT_BALANCE_PM_ID": sid("BALANCE_RULE", f"{E12} + t.CUST_N * 100"), "CUSTOMER_PAYMENT_ITEM_ID": TOPUP_ITEM},
        label="prepaid credit taken as the target of each top-up"))

    # --- contestations the customer withdrew once the charge was explained ------------------------------------------
    s.append(Entity(
        "COMMON.DISPUTED_AMOUNT", WITHDRAWN, sid("WD_DISPUTE", "w.WITHDRAWN_N"),
        {"BUSINESS_INTERACTION.ID": "w.WITHDRAWN_ID", "START_DATE": "w.OPENED_TS", "END_DATE": "w.WITHDRAWN_TS",
         "BUSINESS_INTERACTION.STATUS": "'Desistência do cliente'",
         "BUSINESS_INTERACTION.DESCRIPTION": f"'Contestação da fatura ' || w.INVOICE_NO || ': ' || {KIND_PT} || ', ' || {EUR.format(x='w.CONTESTED_NET')} "
                                             "|| ' sem IVA (' || w.CHANNEL || '); retirada pelo cliente após esclarecimento (' || w.WITHDRAWN_VIA || ')'",
         "BUSINESS_INTERACTION_TYPE_ID": sid("BI_TYPE", "IFF(w.CHANNEL = 'E-mail', 6, 5)"),
         "DUE_DATE": "w.DUE_DATE::TIMESTAMP_NTZ"},
        label="withdrawn contestations (disputed amounts)"))
    s.append(Entity(
        "PARTY_INTERACTION_ROLE", WITHDRAWN, sid("WD_ROLE", "w.WITHDRAWN_N"),
        {"BUSINESS_INTERACTION_ROLE.NAME": "'Requerente'", "BUSINESS_INTERACTION_ID": sid("WD_DISPUTE", "w.WITHDRAWN_N"),
         "PARTY_ID": f"IFF(w.IS_ORGANIZATION, {sid('ORG', 'w.CUST_N')}, {sid('PERSON', 'w.CUST_N')})",
         "PARTY_ROLE_ID": sid("CUSTOMER", "w.CUST_N")},
        label="withdrawn contestation -> the customer"))
    s.append(Entity(
        "DAA_CREATED", WITHDRAWN, sid("WD_ACTIVITY", "w.WITHDRAWN_N"),
        {"ACTIVITY_DATE": "w.OPENED_TS", "DISPUTED_AMOUNT_ID": sid("WD_DISPUTE", "w.WITHDRAWN_N"),
         "DISPUTED_AMOUNT": "w.CONTESTED_NET", "DISPUTED_AMOUNT_CURRENCY": "'EUR'"},
        label="withdrawn contestations: opened, with the amount contested"))
    s.append(Entity(
        "DAA_CANCELLED", WITHDRAWN, sid("WD_ACTIVITY", f"{E12} + w.WITHDRAWN_N"),
        {"ACTIVITY_DATE": "w.WITHDRAWN_TS", "DISPUTED_AMOUNT_ID": sid("WD_DISPUTE", "w.WITHDRAWN_N")},
        label="withdrawn contestations: withdrawn by the customer"))
    return s
