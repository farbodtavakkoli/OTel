"""Loyalty and consents: the "Snow Pontos" loyalty programme (fictional) and GDPR (RGPD)
privacy choices.

Loyalty: the programme specification and the offering that packages it; its rules with
the events that trigger them, the conditions they check and the actions they result in;
one execution point per action. Each member is a party role (tier as role specification)
with a loyalty account, the programme product and a pay-with-points payment method.
SID's LoyaltyBalance carries no amount and LoyaltyEarn/LoyaltyBurn carry no date, so
each member has one balance per month (its validity is the month): credited by that
month's earns, each traced to the execution point that credited it, and debited by that
month's burns. The running balance (never negative) is the sum over the member's months.
Redemptions are customer payments made with points; the balance cancelled when a
customer leaves is a burn without a payment.

Privacy: the privacy profile type with one characteristic per purpose (e-mail, SMS and
phone marketing, profiling) and their allowed values. Per customer: a consent declaration
(privacy agreement), a privacy profile and the choice per purpose with its history; each
later change of mind or opt-out after a campaign contact has its own agreement.
"""
from __future__ import annotations

from sidload import Entity, Link

from .catalog import pm_spec_k, vals
from .engagement import party_sid
from .ids import W, register, sid

register("loyalty", {
    "PRIVACY_AGREEMENT_SPEC": 726, "PRIVACY_TYPE_CHAR": 727, "PRIVACY_TYPE_CHAR_VALUE": 728, "PRIVACY_PURPOSE": 729,
    "PRIVACY_CATEGORY": 730, "LOYALTY_MEMBER_SPEC": 731, "LOYALTY_EVENT": 732, "LOYALTY_CONDITION": 733,
    "LOYALTY_BURN_PM": 734, "LOYALTY_PAYMENT": 735, "LOYALTY_OFFER": 736,
})

PROGRAMME_START = "'2022-04-15'::TIMESTAMP_NTZ"   # the first members joined the next day
GDPR_START = "'2018-03-01'::TIMESTAMP_NTZ"        # re-permission campaign ahead of the GDPR (25 May 2018)

TIERS = [  # n, tier, who (tier rules of W_LOYALTY_MEMBER)
    (1, "Bronze", "Clientes há menos de 3 anos"),
    (2, "Prata", "Clientes há 3 a 7 anos e empresários em nome individual (SOHO)"),
    (3, "Ouro", "Clientes há 8 ou mais anos"),
]

# Rules: n, code, name, usage, description, key words, triggering event. Events: 1 bill paid,
# 2 prepaid top-up, 3 programme joined, 4 referred friend became a customer, 5 opening balance,
# 6 redemption request, 7 contract ended. Each rule checks one condition with its own number:
# bill amount above zero, bill of the anniversary month, prepaid line, first membership,
# referred customer active, member before October 2024, enough balance, balance left.
RULES = [
    (1, "SP-R01", "Pontos por fatura paga", "Acumulação de pontos",
     "10 pontos por cada euro pago (valor sem IVA), creditados na data de pagamento da fatura", "Snow Pontos; acumulação; fatura", 1),
    (2, "SP-R02", "Pontos a dobrar no mês de aniversário", "Acumulação de pontos",
     "Pontos da fatura a dobrar na fatura do mês de aniversário de cliente", "Snow Pontos; acumulação; aniversário", 1),
    (3, "SP-R03", "Pontos por carregamento", "Acumulação de pontos",
     "10 pontos por cada euro carregado nos tarifários pré-pagos", "Snow Pontos; acumulação; pré-pago", 2),
    (4, "SP-R04", "Bónus de adesão", "Acumulação de pontos", "1.000 pontos na adesão ao programa", "Snow Pontos; acumulação; adesão", 3),
    (5, "SP-R05", "Bónus por indicação de amigo", "Acumulação de pontos",
     "2.500 pontos por cada amigo indicado que se torne cliente", "Snow Pontos; acumulação; indicação", 4),
    (6, "SP-R06", "Saldo transitado", "Acumulação de pontos",
     "Pontos acumulados antes de outubro de 2024 e ainda por utilizar", "Snow Pontos; saldo transitado", 5),
    (7, "SP-R07", "Resgate de pontos", "Resgate de pontos",
     "Resgate em múltiplos de 1.000 pontos (1.000 pontos = 5 EUR) em vales de parceiros, descontos na Loja SnowTelco "
     "ou donativos, nunca acima do saldo disponível", "Snow Pontos; resgate", 6),
    (8, "SP-R08", "Anulação de pontos na cessação do contrato", "Anulação de pontos",
     "Os pontos não expiram enquanto o cliente se mantiver; o saldo remanescente é anulado na cessação do contrato",
     "Snow Pontos; anulação", 7),
]

# Actions, each applied at its own execution point: n, rule, code, name, description.
EXECUTION_POINTS = [
    (1, 1, "SP-EP01", "Faturação: pontos da fatura", "Crédito de 10 pontos por euro na data de pagamento de cada fatura (valor sem IVA)"),
    (2, 2, "SP-EP02", "Faturação: pontos a dobrar", "Crédito a dobrar na fatura do mês de aniversário de cliente"),
    (3, 3, "SP-EP03", "Carregamentos: pontos do carregamento", "Crédito de 10 pontos por euro carregado (MB WAY, Multibanco ou Payshop)"),
    (4, 4, "SP-EP04", "Adesão: bónus de adesão", "Crédito de 1.000 pontos na adesão ao programa (App Snow, loja ou linha de apoio)"),
    (5, 5, "SP-EP05", "Indicação: bónus por amigo indicado", "Crédito de 2.500 pontos quando o amigo indicado se torna cliente"),
    (6, 6, "SP-EP06", "Saldo transitado", "Abertura do saldo em 1 de outubro de 2024 com os pontos acumulados anteriormente"),
    (7, 7, "SP-EP07", "App Snow: vales de parceiros", "Emissão de vales de cinema e restauração"),
    (8, 7, "SP-EP08", "Loja SnowTelco: desconto em telemóvel", "Desconto na compra de telemóvel, a partir de 5.000 pontos"),
    (9, 7, "SP-EP09", "Loja SnowTelco: desconto em acessórios", "Desconto na compra de acessórios"),
    (10, 7, "SP-EP10", "App Snow: donativo", "Donativo a instituição de solidariedade social"),
    (11, 8, "SP-EP11", "Cessação do contrato: anulação de pontos", "Anulação do saldo remanescente quando o cliente cessa o contrato"),
]

# Members as of the last day of data: customers who join after it are not members yet.
MEMBERS = f"""(SELECT m.*, c.IS_ORGANIZATION, CASE m.TIER WHEN 'Bronze' THEN 1 WHEN 'Prata' THEN 2 WHEN 'Ouro' THEN 3 END AS TIER_N
 FROM {W}.W_LOYALTY_MEMBER m JOIN {W}.W_CUSTOMER c ON c.CUST_N = m.CUST_N
 WHERE m.JOIN_DATE <= '<% end_date %>') m"""

# Execution point that credited each earn.
EARN_POINT = ("CASE e.EARN_TYPE WHEN 'FATURA' THEN IFF(e.DESCRIPTION LIKE 'Pontos a dobrar%', 2, 1) WHEN 'CARREGAMENTO' THEN 3 "
              "WHEN 'ADESAO' THEN 4 WHEN 'INDICACAO' THEN 5 WHEN 'SALDO_INICIAL' THEN 6 END")


def month_balance(alias: str, date_col: str) -> str:
    """Balance of the member and month a movement falls in."""
    return sid("LOYALTY_BALANCE", f"{alias}.CUST_N * 100 + DATEDIFF(month, '<% start_date %>', {alias}.{date_col})")


PURPOSES = [  # W_CONSENT_PURPOSE.PURPOSE_K, code, usage purpose, privacy category, criticality
    (1, "MKT_EMAIL", 1, 1, "Média"), (2, "MKT_SMS", 1, 1, "Média"), (3, "MKT_TELEFONE", 1, 1, "Média"), (4, "PERFIS", 2, 2, "Alta"),
]
USAGE_PURPOSES = [(1, "Marketing direto"), (2, "Definição de perfis")]
# Privacy categories (GUI grouping): 1 marketing communications, 2 analysis of usage data.
CHOICES = [  # n, value, default (no consent unless given), validity
    (1, "Consentimento dado", False, "Sem prazo; até ser retirado pelo titular"),
    (2, "Consentimento recusado", True, None),
    (3, "Consentimento retirado", False, None),
]
PURPOSE_SRC = f"""{W}.W_CONSENT_PURPOSE p
JOIN (SELECT * FROM {vals(["K", "CODE", "USAGE_N", "CATEGORY_N", "CRITICALITY"], PURPOSES)}) k ON k.K = p.PURPOSE_K"""
CHOICE_SRC = f"""{W}.W_CONSENT_PURPOSE p CROSS JOIN (SELECT * FROM {vals(["V", "CHOICE", "IS_DEFAULT", "DURATION"], CHOICES)}) ch"""

# Each consent event (and the agreement of a later change) is CUST_N * 100 + purpose * 10
# + sequence (at most 3 events per purpose); the consent declaration is CUST_N * 100.
EVENT_N = "e.CUST_N * 100 + e.PURPOSE_K * 10 + e.SEQ"
CHOICE_N = ("CASE e.VALUE WHEN 'Consentimento dado' THEN 1 WHEN 'Consentimento recusado' THEN 2 "
            "WHEN 'Consentimento retirado' THEN 3 END")
CONSENT_HOLDERS = f"{W}.W_CONSENT_BASE b"   # one row per customer with PURPOSE_K = 1
CHANGES = f"{W}.W_CONSENT_EVENT e JOIN {W}.W_CONSENT_PURPOSE p ON p.PURPOSE_K = e.PURPOSE_K"


def declaration(alias: str) -> str:
    """The customer's consent declaration (privacy agreement)."""
    return sid("PRIVACY_AGREEMENT", f"{alias}.CUST_N * 100")


def specs() -> list:
    s: list = []
    one = "(SELECT 1 AS N) x"
    # --- programme: specification, offering, member tiers ----------------------------------------
    s.append(Entity(
        "LOYALTY_PROGRAM_PROD_SPEC", one, sid("LOYALTY_PROGRAM_SPEC", "1"),
        {"NEEDS_LOYALTY_ACCOUNT": "TRUE", "BRAND": "'SnowTelco'", "STATUS": "'Ativo'", "VALID_FOR_START_DATE_TIME": PROGRAMME_START,
         "ROOT_ENTITY.ID": "'SNOW_PONTOS'", "ROOT_ENTITY.NAME": "'Snow Pontos'",
         "ROOT_ENTITY.DESCRIPTION": "'Programa de fidelização SnowTelco: 10 pontos por euro pago ou carregado; "
                                    "resgate em múltiplos de 1.000 pontos (5 EUR)'"},
        label="loyalty programme specification"))
    s.append(Entity(
        "ATOMIC_PRODUCT_OFFERING_SPECIFICATION", one, sid("LOYALTY_OFFER", "1"),
        {"PRODUCT_SPECIFICATION2_ID": sid("LOYALTY_PROGRAM_SPEC", "1"), "IS_SELLABLE_STAND_ALONE": "FALSE", "IS_PROMOTION": "FALSE",
         "STATUS": "'Ativo'", "PARTY_ROLE_ID": sid("SERVICE_PROVIDER", "1"), "VALID_FOR_START_DATE_TIME": PROGRAMME_START,
         "ROOT_ENTITY.ID": "'SP_ADESAO'", "ROOT_ENTITY.NAME": "'Adesão ao Snow Pontos'",
         "ROOT_ENTITY.DESCRIPTION": "'Adesão gratuita para clientes particulares e empresários em nome individual'"},
        label="loyalty programme offering"))
    s.append(Link("PROD_OFFERING_TARGETED_TO", f"{W}.L_SEGMENT g",
                  {"PRODUCT_OFFERING_ID": sid("LOYALTY_OFFER", "1"), "MARKET_SEGMENT_ID": sid("MARKET_SEGMENT", "g.SEG_N")},
                  where="g.CUST_TYPE IN ('RES_BUNDLE', 'RES_MOBILE', 'RES_PREPAID', 'SOHO')", label="loyalty offering -> eligible segments"))
    s.append(Entity(
        "PARTY_ROLE_SPECIFICATION", vals(["N", "TIER", "WHO"], TIERS), sid("LOYALTY_MEMBER_SPEC", "v.N"),
        {"STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": PROGRAMME_START,
         "ROOT_ENTITY.ID": "'SP-' || UPPER(v.TIER)", "ROOT_ENTITY.NAME": "'Membro Snow Pontos - nível ' || v.TIER",
         "ROOT_ENTITY.DESCRIPTION": "v.WHO"},
        label="member tiers (party role specifications)"))

    # --- rules: event, condition, action; execution points -------------------------------------
    s.append(Entity(
        "LOYALTY_RULE", vals(["N", "CODE", "NAME", "RULE_USAGE", "DESCR", "KW", "EVENT_N"], RULES), sid("LOYALTY_RULE", "v.N"),
        {"LOYALTY_PROGRAM_PROD_SPEC_ID": sid("LOYALTY_PROGRAM_SPEC", "1"), "HAS_SUB_RULES": "FALSE", "IS_CNF": "TRUE",
         "IS_MANDATORY_EVALUATION": "TRUE", "USAGE": "v.RULE_USAGE", "KEY_WORDS": "v.KW",
         "ROOT_ENTITY.ID": "v.CODE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
        label="loyalty rules"))
    s.append(Link("LOYALTY_EVENT", vals(["N"], [(n,) for n in sorted({r[6] for r in RULES})]),
                  {"LOYALTY_EVENT_ID": sid("LOYALTY_EVENT", "v.N")}, label="loyalty events"))
    s.append(Link("LOYALTY_RULE_TRIGGERED_BY", vals(["N", "EVENT_N"], [(r[0], r[6]) for r in RULES]),
                  {"LOYALTY_RULE_ID": sid("LOYALTY_RULE", "v.N"), "LOYALTY_EVENT_ID": sid("LOYALTY_EVENT", "v.EVENT_N")},
                  label="rule -> triggering event"))
    s.append(Link("LOYALTY_CONDITION", vals(["N"], [(r[0],) for r in RULES]),
                  {"LOYALTY_CONDITION_ID": sid("LOYALTY_CONDITION", "v.N")}, label="loyalty conditions (one per rule)"))
    s.append(Link("LOYALTY_RULE_SHALL_BE_DETERMINED_BY", vals(["N"], [(r[0],) for r in RULES]),
                  {"LOYALTY_RULE_ID": sid("LOYALTY_RULE", "v.N"), "LOYALTY_CONDITION_ID": sid("LOYALTY_CONDITION", "v.N")},
                  label="rule -> condition"))
    s.append(Link("LOYALTY_ACTION", vals(["N"], [(p[0],) for p in EXECUTION_POINTS]),
                  {"LOYALTY_ACTION_ID": sid("LOYALTY_ACTION", "v.N")}, label="loyalty actions"))
    s.append(Link("LOYALTY_RULE_RESULTS_IN", vals(["N", "RULE_N"], [(p[0], p[1]) for p in EXECUTION_POINTS]),
                  {"LOYALTY_RULE_ID": sid("LOYALTY_RULE", "v.RULE_N"), "LOYALTY_ACTION_ID": sid("LOYALTY_ACTION", "v.N")},
                  label="rule -> action"))
    s.append(Entity(
        "LOYALTY_EXECUTION_POINT", vals(["N", "RULE_N", "CODE", "NAME", "DESCR"], EXECUTION_POINTS), sid("LOYALTY_EXEC_POINT", "v.N"),
        # The model names the reference to the rule applied LOYALTY_PROGRAM_PROD_SPEC_ID (its foreign key is to LOYALTY_RULE).
        {"LOYALTY_PROGRAM_PROD_SPEC_ID": sid("LOYALTY_RULE", "v.RULE_N"), "LOYALTY_ACTION_ID": sid("LOYALTY_ACTION", "v.N"),
         "ROOT_ENTITY.ID": "v.CODE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
        label="execution points (where each action is applied)"))

    # --- members, accounts, programme products, pay-with-points ----------------------------------
    s.append(Entity(
        "LOYALTY_PROGRAM_MEMBER", MEMBERS, sid("LOYALTY_MEMBER", "m.CUST_N"),
        {"PARTY_ID": party_sid("m"),
         "PARTY_ROLE_SPECIFICATION_ID": sid("LOYALTY_MEMBER_SPEC", "m.TIER_N"), "ENTITY_SPECIFICATION_ID": sid("LOYALTY_MEMBER_SPEC", "m.TIER_N"),
         "PARTY_ROLE.STATUS": "IFF(m.LEAVE_DATE IS NULL, 'Ativo', 'Cessado')",
         "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "m.JOIN_DATE::TIMESTAMP_NTZ", "PARTY_ROLE.VALID_FOR_END_DATE_TIME": "m.LEAVE_DATE::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'SP' || LPAD(m.CUST_N::VARCHAR, 9, '0')", "ROOT_ENTITY.NAME": "'Membro Snow Pontos'"},
        label="programme members"))
    s.append(Link("LOYALTY_ACCOUNT", MEMBERS, {"LOYALTY_ACCOUNT_ID": sid("LOYALTY_ACCOUNT", "m.CUST_N")},
                  label="loyalty accounts (one per member)"))
    s.append(Link("LOYALTY_PROGRAM_MEMBER_HAS_RIGHTS_ON", MEMBERS,
                  {"LOYALTY_ACCOUNT_ID": sid("LOYALTY_ACCOUNT", "m.CUST_N"), "LOYALTY_PROGRAM_MEMBER_ID": sid("LOYALTY_MEMBER", "m.CUST_N")},
                  label="member -> account"))
    s.append(Entity(
        "LOYALTY_PROGRAM_PRODUCT", MEMBERS, sid("LOYALTY_PRODUCT", "m.CUST_N"),
        {"LOYALTY_ACCOUNT_ID": sid("LOYALTY_ACCOUNT", "m.CUST_N"),
         "ATOMIC_PRODUCT_SPECIFICATION_ID": sid("LOYALTY_PROGRAM_SPEC", "1"), "PRODUCT_SPECIFICATION_ID": sid("LOYALTY_PROGRAM_SPEC", "1"),
         "PRODUCT.STATUS": "IFF(m.LEAVE_DATE IS NULL, 'Ativo', 'Cessado')",
         "PRODUCT.VALID_FOR_START_DATE_TIME": "m.JOIN_DATE::TIMESTAMP_NTZ", "PRODUCT.VALID_FOR_END_DATE_TIME": "m.LEAVE_DATE::TIMESTAMP_NTZ",
         "CUSTOMER_ID": sid("CUSTOMER", "m.CUST_N"),
         "ROOT_ENTITY.ID": "'SP-PRD-' || m.CUST_N", "ROOT_ENTITY.NAME": "'Snow Pontos'"},
        label="programme products (membership in the installed base)"))
    s.append(Link("LOYALTY_PROGRAM_PRODUCT_DESCRIBES", MEMBERS,
                  {"LOYALTY_PROGRAM_PRODUCT_ID": sid("LOYALTY_PRODUCT", "m.CUST_N"), "LOYALTY_PROGRAM_PROD_SPEC_ID": sid("LOYALTY_PROGRAM_SPEC", "1")},
                  label="programme product -> specification"))
    s.append(Entity(
        "LOYALTY_BURN_PM", MEMBERS, sid("LOYALTY_BURN_PM", "m.CUST_N"),
        {"LOYALTY_ACCOUNT_ID": sid("LOYALTY_ACCOUNT", "m.CUST_N"), "NAME": "'Pontos Snow Pontos'", "ID": "'MP-SP-' || m.CUST_N",
         "VALID_FOR_START_DATE_TIME": "m.JOIN_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "m.LEAVE_DATE::TIMESTAMP_NTZ",
         "PARTY_ROLE_ID": sid("LOYALTY_MEMBER", "m.CUST_N"), "PAYMENT_METHOD_SPECIFICATION_ID": sid("PM_SPEC", pm_spec_k("'PONTOS'"))},
        label="pay-with-points payment methods"))

    # --- balances and movements ---------------------------------------------------------------
    s.append(Link(
        "LOYALTY_BALANCE", f"{W}.W_LOYALTY_BALANCE b JOIN {W}.W_LOYALTY_MEMBER m ON m.CUST_N = b.CUST_N",
        {"LOYALTY_BALANCE_ID": sid("LOYALTY_BALANCE", "b.CUST_N * 100 + b.MONTH_IDX"), "UNIT": "'Pontos'",
         "VALID_FOR_START_DATE_TIME": "GREATEST(b.MONTH_START, m.JOIN_DATE)::TIMESTAMP_NTZ",
         "VALID_FOR_END_DATE_TIME": "LEAST(LAST_DAY(b.MONTH_START), COALESCE(m.LEAVE_DATE, '9999-12-31'))::TIMESTAMP_NTZ",
         "LOYALTY_ACCOUNT_ID": sid("LOYALTY_ACCOUNT", "b.CUST_N")},
        label="monthly balances (one per member and month)"))
    s.append(Link(
        "LOYALTY_EARN", f"{W}.W_LOYALTY_EARN e",
        {"LOYALTY_EARN_ID": sid("LOYALTY_EARN", "e.EARN_N"), "QUANTITY": "TO_VARCHAR(e.POINTS::INT)",
         "LOYALTY_BALANCE_ID": month_balance("e", "EARN_DATE"), "LOYALTY_EXECUTION_POINT_ID": sid("LOYALTY_EXEC_POINT", EARN_POINT)},
        label="points earned (paid bills, top-ups, joining and referral bonuses, carried-over balances)"))
    # A redemption buys the reward with points: 1,000 points = EUR 5.
    s.append(Entity(
        "CUSTOMER_PAYMENT", f"{W}.W_LOYALTY_BURN b", sid("LOYALTY_PAYMENT", "b.BURN_N"),
        {"CUSTOMER_PAYMENT.PAYMENT_METHOD_ID": sid("LOYALTY_BURN_PM", "b.CUST_N"),
         "PARTY_PAYMENT.PAYMENT_METHOD_ID": sid("LOYALTY_BURN_PM", "b.CUST_N"),
         "CUSTOMER_ID": sid("CUSTOMER", "b.CUST_N"),
         "AMOUNT": "ROUND(b.POINTS / 200, 2)", "AMOUNT_CURRENCY": "'EUR'", "REMAINING_AMOUNT": "0", "REMAINING_AMOUNT_CURRENCY": "'EUR'",
         "PARTY_PAYMENT.DATE": "b.BURN_DATE::TIMESTAMP_NTZ",
         "PARTY_PAYMENT.DESCRIPTION": "'Resgate de ' || b.POINTS::INT || ' pontos: ' || b.REWARD",
         "DIRECTION": "'Recebimento'", "PARTY_PAYMENT.ID": "'SP ' || YEAR(b.BURN_DATE) || '/' || LPAD(b.BURN_N::VARCHAR, 8, '0')",
         "PARTY_PAYMENT.STATUS": "'Confirmado'",
         "PARTY_ROLE_ID": sid("LOYALTY_MEMBER", "b.CUST_N"), "PARTY_ROLE_ID_2": sid("SERVICE_PROVIDER", "1")},
        where="b.BURN_TYPE = 'RESGATE'", label="rewards paid with points"))
    s.append(Link(
        "LOYALTY_BURN", f"{W}.W_LOYALTY_BURN b",
        {"LOYALTY_BURN_ID": sid("LOYALTY_BURN", "b.BURN_N"), "QUANTITY": "TO_VARCHAR(b.POINTS::INT)",
         "LOYALTY_BALANCE_ID": month_balance("b", "BURN_DATE"),
         "CUSTOMER_PAYMENT_ID": f"IFF(b.BURN_TYPE = 'RESGATE', {sid('LOYALTY_PAYMENT', 'b.BURN_N')}, NULL)"},
        label="points burned (redemptions; balance cancelled when the customer leaves)"))

    # --- privacy: profile type, characteristics (purposes) and allowed values ----------------------
    s.append(Link("PRIVACY_USAGE_PURPOSE", vals(["N", "NAME"], USAGE_PURPOSES),
                  {"PRIVACY_USAGE_PURPOSE_ID": sid("PRIVACY_PURPOSE", "v.N"), "NAME": "v.NAME"}, label="privacy usage purposes"))
    s.append(Link("PRIVACY_CATEGORY", vals(["N"], [(n,) for n in sorted({p[3] for p in PURPOSES})]),
                  {"PRIVACY_CATEGORY_ID": sid("PRIVACY_CATEGORY", "v.N")}, label="privacy categories"))
    s.append(Link(
        "PARTY_PRIVACY_PROFILE_TYPE", one,
        {"PARTY_PRIVACY_PROFILE_TYPE_ID": sid("PRIVACY_PROFILE_TYPE", "1"), "ID": "'RGPD-CLIENTE'",
         "NAME": "'Preferências de privacidade do cliente'", "CATEGORY": "'Consentimentos RGPD'",
         "DESCRIPTION": "'Consentimentos para marketing direto por e-mail, SMS e telefone e para definição de perfis "
                        "(Regulamento (UE) 2016/679 e Lei n.º 41/2004)'",
         "VALID_FOR_START_DATE_TIME": GDPR_START},
        label="privacy profile type"))
    s.append(Link("PARTY_PRIVACY_PROFILE_TYPE_APPLICABLE_FOR", f"{W}.L_SEGMENT g",
                  {"PARTY_PRIVACY_PROFILE_TYPE_ID": sid("PRIVACY_PROFILE_TYPE", "1"), "PARTY_ROLE_SPECIFICATION2_ID": sid("PARTY_ROLE_SPEC", "g.SEG_N")},
                  label="privacy profile type -> customer role specifications"))
    s.append(Link(
        "PARTY_PRIVACY_PROFILE_TYPE_CHARACTERISTIC", PURPOSE_SRC,
        {"PARTY_PRIVACY_PROFILE_TYPE_CHARACTERISTIC_ID": sid("PRIVACY_TYPE_CHAR", "p.PURPOSE_K"), "ID": "'RGPD-' || k.CODE",
         "NAME": "p.PURPOSE", "DESCRIPTION": "p.DESCRIPTION", "PRIVACY_TYPE": "'Finalidade interna'", "CRITICALITY_LEVEL": "k.CRITICALITY",
         "VALUE_TYPE": "'string'", "MIN_CARDINALITY": "1", "MAX_CARDINALITY": "1", "EXTENSIBLE": "FALSE",
         "UNIQUE_VALUE": "'Único enquanto em vigor'", "VALID_FOR_START_DATE_TIME": GDPR_START,
         "PRIVACY_USAGE_PURPOSE_ID": sid("PRIVACY_PURPOSE", "k.USAGE_N")},
        label="privacy characteristics (one per consent purpose)"))
    s.append(Link("PARTY_PRIVACY_PROFILE_TYPE_DESCRIBED_BY", f"{W}.W_CONSENT_PURPOSE p",
                  {"PRIVACY_PARTY_PROFILE_TYPE_ID": sid("PRIVACY_PROFILE_TYPE", "1"),
                   "PRIVACY_PARTY_PROFILE_TYPE_CHARACTERISTIC_ID": sid("PRIVACY_TYPE_CHAR", "p.PURPOSE_K")},
                  label="profile type -> characteristics"))
    s.append(Link("PARTY_PRIVACY_PROFILE_TYPE_CHARACTERISTIC_CATEGORIZED_BY", PURPOSE_SRC,
                  {"PRIVACY_CATEGORY_ID": sid("PRIVACY_CATEGORY", "k.CATEGORY_N"),
                   "PRIVACY_PARTY_PROFILE_TYPE_CHARACTERISTIC_ID": sid("PRIVACY_TYPE_CHAR", "p.PURPOSE_K")},
                  label="characteristic -> category"))
    s.append(Link(
        "PARTY_PRIVACY_PROFILE_TYPE_CHAR_VALUE", CHOICE_SRC,
        {"PARTY_PRIVACY_PROFILE_TYPE_CHAR_VALUE_ID": sid("PRIVACY_TYPE_CHAR_VALUE", "p.PURPOSE_K * 10 + ch.V"),
         "VALUE": "ch.CHOICE", "VALUE_TYPE": "'string'", "IS_DEFAULT": "ch.IS_DEFAULT", "VALIDITY_DURATION": "ch.DURATION",
         "VALID_FOR_START_DATE_TIME": GDPR_START, "PRIVACY_PARTY_PROFILE_TYPE_CHARACTERISTIC_ID": sid("PRIVACY_TYPE_CHAR", "p.PURPOSE_K")},
        label="allowed consent values per purpose"))
    s.append(Link("PARTY_PRIVACY_ROLE_PROFILE_TYPE_DESCRIBED_BY", CHOICE_SRC,
                  {"PRIVACY_PARTY_PROFILE_TYPE_ID": sid("PRIVACY_PROFILE_TYPE", "1"),
                   "PRIVACY_PARTY_PROFILE_TYPE_CHAR_VALUE_ID": sid("PRIVACY_TYPE_CHAR_VALUE", "p.PURPOSE_K * 10 + ch.V")},
                  label="profile type -> allowed values"))

    # --- privacy agreements: consent declaration per customer, then each change -------------------
    s.append(Entity(
        "LEGALY_BINDING_AGREEMENT_SPECIFICATION", one, sid("PRIVACY_AGREEMENT_SPEC", "1"),
        {"STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": GDPR_START,
         "ROOT_ENTITY.ID": "'CTR-RGPD'", "ROOT_ENTITY.NAME": "'Declaração de consentimentos (RGPD)'",
         "ROOT_ENTITY.DESCRIPTION": "'Recolhida na adesão (ou na renovação de consentimentos de 2018); alterável a qualquer momento "
                                    "na App Snow, nas lojas ou a partir das comunicações recebidas'"},
        label="privacy agreement specification"))
    agreement = {"LEGALY_BINDING_AGREEMENT_SPECIFICATION_ID": sid("PRIVACY_AGREEMENT_SPEC", "1"),
                 "AGREEMENT_SPECIFICATION_ID": sid("PRIVACY_AGREEMENT_SPEC", "1"), "BUSINESS_INTERACTION.STATUS": "'Concluído'"}
    s.append(Entity(
        "PARTY_PRIVACY_AGREEMENT", CONSENT_HOLDERS, declaration("b"),
        dict(agreement, **{
            "DOCUMENT_NUMBER": "'RGPD-' || YEAR(b.CONSENT_DATE) || '-' || LPAD(b.CUST_N::VARCHAR, 8, '0')",
            "AGREEMENT.STATUS": "'Em vigor'", "AGREEMENT.TYPE": "'Declaração de consentimentos'",
            "STATEMENT_OF_INTENT": "'Marketing direto por e-mail, SMS e telefone e definição de perfis'",
            "AGREEMENT.VALID_FOR_START_DATE_TIME": "b.CONSENT_DATE::TIMESTAMP_NTZ",
            "BUSINESS_INTERACTION.ID": "'RGPD-' || b.CUST_N", "BUSINESS_INTERACTION.START_DATE": "b.CONSENT_DATE::TIMESTAMP_NTZ",
            "BUSINESS_INTERACTION.END_DATE": "b.CONSENT_DATE::TIMESTAMP_NTZ", "BUSINESS_INTERACTION.DESCRIPTION": "b.CONSENT_SOURCE",
            "ROOT_ENTITY.NAME": "'Declaração de consentimentos RGPD'"}),
        where="b.PURPOSE_K = 1", label="consent declarations (one per customer)"))
    s.append(Entity(
        "PARTY_PRIVACY_AGREEMENT", CHANGES, sid("PRIVACY_AGREEMENT", EVENT_N),
        dict(agreement, **{
            "DOCUMENT_NUMBER": "'RGPD-' || YEAR(e.EVENT_DATE) || '-' || LPAD(e.CUST_N::VARCHAR, 8, '0') || '-' || e.PURPOSE_K || e.SEQ",
            "AGREEMENT.STATUS": "IFF(e.VALID_TO IS NULL, 'Em vigor', 'Substituído')",
            "AGREEMENT.TYPE": "IFF(e.GIVEN, 'Consentimento', 'Retirada de consentimento')",
            "STATEMENT_OF_INTENT": "p.PURPOSE || ': ' || LOWER(e.VALUE)",
            "AGREEMENT.VALID_FOR_START_DATE_TIME": "e.EVENT_DATE::TIMESTAMP_NTZ", "AGREEMENT.VALID_FOR_END_DATE_TIME": "e.VALID_TO::TIMESTAMP_NTZ",
            "BUSINESS_INTERACTION.ID": "'RGPD-' || e.CUST_N || '-' || e.PURPOSE_K || '-' || e.SEQ",
            "BUSINESS_INTERACTION.START_DATE": "e.EVENT_DATE::TIMESTAMP_NTZ", "BUSINESS_INTERACTION.END_DATE": "e.EVENT_DATE::TIMESTAMP_NTZ",
            "BUSINESS_INTERACTION.DESCRIPTION": "e.SOURCE", "ROOT_ENTITY.NAME": "'Alteração de consentimento RGPD'"}),
        where="e.SEQ > 1", label="consent changes and opt-outs after campaigns"))
    s.append(Link("AGREEMENT_INVOLVES", CONSENT_HOLDERS,
                  {"AGREEMENT_ID": declaration("b"), "AGREEMENT_ROLE_ID": sid("AGREEMENT_ROLE", "b.CUST_N")},
                  where="b.PURPOSE_K = 1", label="consent declaration -> contract holder"))
    s.append(Link("AGREEMENT_INVOLVES", f"{W}.W_CONSENT_EVENT e",
                  {"AGREEMENT_ID": sid("PRIVACY_AGREEMENT", EVENT_N), "AGREEMENT_ROLE_ID": sid("AGREEMENT_ROLE", "e.CUST_N")},
                  where="e.SEQ > 1", label="consent change -> contract holder"))

    # --- privacy profiles and the choice per purpose, with history --------------------------------
    s.append(Link(
        "PARTY_PRIVACY_PROFILE", CONSENT_HOLDERS,
        {"PARTY_PRIVACY_PROFILE_ID": sid("PRIVACY_PROFILE", "b.CUST_N"), "ID": "'PP-' || b.CUST_N",
         "NAME": "'Preferências de privacidade'", "DATE_CREATED": "b.CONSENT_DATE::TIMESTAMP_NTZ",
         "PARTY_PRIVACY_AGREEMENT_ID": declaration("b"), "PARTY_ROLE2_ID": sid("CUSTOMER", "b.CUST_N")},
        where="b.PURPOSE_K = 1", label="privacy profiles (one per customer)"))
    s.append(Link("PARTY_PRIVACY_PROFILE_TYPE_DESCRIBES", CONSENT_HOLDERS,
                  {"PRIVACY_PARTY_PROFILE_ID": sid("PRIVACY_PROFILE", "b.CUST_N"), "PRIVACY_PARTY_PROFILE_TYPE_ID": sid("PRIVACY_PROFILE_TYPE", "1")},
                  where="b.PURPOSE_K = 1", label="privacy profile -> type"))
    s.append(Link(
        "PARTY_PRIVACY_PROFILE_CHAR_VALUE", f"{W}.W_CONSENT_EVENT e",
        {"PARTY_PRIVACY_PROFILE_CHAR_VALUE_ID": sid("PRIVACY_CHAR_VALUE", EVENT_N), "VALUE": "e.VALUE",
         "VALID_FOR_START_DATE_TIME": "e.EVENT_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "e.VALID_TO::TIMESTAMP_NTZ",
         # The initial choice is approved by the declaration; each later one by its own agreement.
         "PARTY_PRIVACY_AGREEMENT_ID": f"IFF(e.SEQ = 1, {declaration('e')}, {sid('PRIVACY_AGREEMENT', EVENT_N)})",
         "PRIVACY_PARTY_PROFILE_ID": sid("PRIVACY_PROFILE", "e.CUST_N")},
        label="consent choices per customer and purpose (initial, changes, opt-outs)"))
    s.append(Link("PARTY_PRIVACY_PROFILE_CHAR_VALUE_INSTANTIATES", f"{W}.W_CONSENT_EVENT e",
                  {"PARTY_PRIVACY_PROFILE_CHAR_VALUE_ID": sid("PRIVACY_CHAR_VALUE", EVENT_N),
                   "PARTY_PRIVACY_PROFILE_TYPE_CHAR_VALUE_ID": sid("PRIVACY_TYPE_CHAR_VALUE", f"e.PURPOSE_K * 10 + {CHOICE_N}")},
                  label="consent choice -> allowed value"))
    return s
