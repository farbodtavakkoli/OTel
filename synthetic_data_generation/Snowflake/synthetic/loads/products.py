"""Customer products: billing accounts, offering instances (subscriptions),
products (lines and bundles), characteristics, contracts, services, numbers,
equipment, product prices and number portability."""
from __future__ import annotations

from sidload import Entity, Link

from .catalog import NETWORK_LINE_TYPES
from .catalog_links import AMENDMENT_SPEC_N, product_char_value, product_char_value_use, snowtelco_offering
from .ids import W, sid
from .usage import measure_rows

# Subscriptions with their offering, customer, account and status.
SUBS = f"""(SELECT s.*, o.OFFER_N, o.IS_BUNDLE, o.NAME AS OFFER_NAME, c.IS_ORGANIZATION,
        sa.ACCOUNT_N, IFF(s.END_DATE IS NULL, 'Ativo', 'Cessado') AS STATE
 FROM {W}.W_SUBSCRIPTION s
 JOIN {W}.L_OFFER o ON o.OFFER_CODE = s.OFFER_CODE
 JOIN {W}.W_CUSTOMER c ON c.CUST_N = s.CUST_N
 LEFT JOIN {W}.W_SUB_ACCOUNT sa ON sa.SUB_N = s.SUB_N)"""

# Lines with their component spec, subscription and service specs.
LINES = f"""(SELECT l.*, cn.COMP_N, cn.NAME AS COMP_NAME, cn.DOWNLOAD_MBPS, cn.DATA_GB, cn.TV_CHANNELS,
        o.IS_BUNDLE, o.OFFER_N, sa.ACCOUNT_N, cf.SPEC_N AS CFS_SPEC_N,
        CASE WHEN l.LINE_TYPE = 'MOBILE' THEN 1 WHEN l.COMPONENT LIKE 'FIBRE%' THEN 2 WHEN l.COMPONENT LIKE 'DSL%' THEN 3
             WHEN l.COMPONENT = 'TV_SAT_100' THEN 5 WHEN l.LINE_TYPE = 'TV' THEN 4 WHEN l.LINE_TYPE = 'FIXED_VOICE' THEN 6 ELSE 7 END AS RFS_SPEC_N,
        IFF(l.END_DATE IS NULL, 'Ativo', 'Cessado') AS STATE, ln.PHONE_NUMBER
 FROM {W}.W_LINE l
 JOIN {W}.L_COMPONENT_N cn ON cn.COMPONENT = l.COMPONENT
 JOIN {W}.L_OFFER o ON o.OFFER_CODE = l.OFFER_CODE
 JOIN {W}.L_CFS_SPEC cf ON cf.LINE_TYPE = l.LINE_TYPE
 LEFT JOIN {W}.W_SUB_ACCOUNT sa ON sa.SUB_N = l.SUB_N
 LEFT JOIN {W}.W_LINE_NUMBER ln ON ln.LINE_N = l.LINE_N)"""

# The product that a subscription is realized as: its bundle product, or its single line.
MAIN_PRODUCT = f"IFF(s.IS_BUNDLE, {sid('BUNDLE_PRODUCT', 's.SUB_N')}, {sid('PRODUCT', 'ml.LINE_SEQ')})"
SUBS_MAIN = SUBS + f""" s
LEFT JOIN (SELECT SUB_N, LINE_SEQ FROM {W}.W_LINE QUALIFY ROW_NUMBER() OVER (PARTITION BY SUB_N ORDER BY COMP_K) = 1) ml
       ON ml.SUB_N = s.SUB_N"""


# Every customer holds a contract role: minimum-term contracts, privacy agreements
# (loyalty.py) and service level agreements (performance.py) all involve it.
HOLDER_FOR_AGREEMENTS = f"""{W}.W_CUSTOMER c JOIN {W}.W_CUST_LIFE cl ON cl.CUST_N = c.CUST_N"""

# Renewals of a main contract's minimum term that began by the end of the data (02_world_30): the
# renewed blocks in term (a retention offer the customer accepted, or a large company's or public
# body's renewal by contract), with the subscription's offer and main product.
RENEWALS = f"""(SELECT t.*, 5000000000000 + t.CONTRACT_SUB_N * 100 + t.TERM_K AS AGR_N, o.OFFER_N, o.IS_BUNDLE, o.NAME AS OFFER_NAME,
        c.IS_BUSINESS, ml.LINE_SEQ
 FROM {W}.W_CONTRACT_TERM t
 JOIN {W}.W_SUBSCRIPTION s ON s.SUB_N = t.CONTRACT_SUB_N
 JOIN {W}.L_OFFER o ON o.OFFER_CODE = s.OFFER_CODE
 JOIN {W}.W_CUSTOMER c ON c.CUST_N = t.CUST_N
 JOIN (SELECT SUB_N, LINE_SEQ FROM {W}.W_LINE QUALIFY ROW_NUMBER() OVER (PARTITION BY SUB_N ORDER BY COMP_K) = 1) ml ON ml.SUB_N = s.SUB_N
 WHERE t.TERM_K >= 1 AND t.IS_IN_TERM AND t.STATUS IN ('CONCLUIDO', 'CESSADO', 'EM_CURSO')) r"""
RENEWAL_PRODUCT = f"IFF(r.IS_BUNDLE, {sid('BUNDLE_PRODUCT', 'r.CONTRACT_SUB_N')}, {sid('PRODUCT', 'r.LINE_SEQ')})"


def specs() -> list:
    s: list = []
    # --- billing accounts --------------------------------------------------------------------
    acc = f"""{W}.W_ACCOUNT a JOIN {W}.W_CUSTOMER c ON c.CUST_N = a.CUST_N JOIN {W}.W_CUST_LIFE cl ON cl.CUST_N = a.CUST_N"""
    s.append(Entity(
        "CUSTOMER_BILLING_ACCOUNT", acc, sid("BILLING_ACCOUNT", "a.ACCOUNT_N"),
        {"ID": "'CF' || LPAD(a.ACCOUNT_N::VARCHAR, 10, '0')", "NAME": "a.ACCOUNT_NAME",
         "STATUS": "IFF(cl.CHURN_DATE IS NULL, 'Ativa', 'Encerrada')",
         "TYPE": "IFF(c.IS_BUSINESS, 'Conta empresarial', 'Conta particular')",
         "PAYMENT_METHOD_ID": sid("PAYMENT_METHOD", "a.CUST_N"),
         "DUNNING_SCENARIO_ID": sid("DUNNING_SCENARIO", "IFF(c.IS_BUSINESS, 2, 1)"),
         "CREDIT_LIMIT": "CASE WHEN c.CUST_TYPE IN ('CORP', 'PUB') THEN '25000 EUR' WHEN c.IS_BUSINESS THEN '1500 EUR' ELSE '300 EUR' END",
         "PIN": "LPAD(MOD(ABS(HASH(a.ACCOUNT_N, 'pin')), 10000)::VARCHAR, 4, '0')"},
        label="customer billing accounts"))
    s.append(Link("CUSTOMER_POSSESES", f"{W}.W_ACCOUNT a",
                  {"CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "a.ACCOUNT_N"), "CUSTOMER_ID": sid("CUSTOMER", "a.CUST_N")},
                  label="customer -> billing account"))

    # --- products: bundles and lines ------------------------------------------------------------
    s.append(Entity(
        "COMPOSITE_PRODUCT", SUBS + " s", sid("BUNDLE_PRODUCT", "s.SUB_N"),
        {"COMPOSITE_PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", "100 + s.OFFER_N"),
         "PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", "100 + s.OFFER_N"),
         "PRODUCT.STATUS": "s.STATE",
         "PRODUCT.VALID_FOR_START_DATE_TIME": "s.START_DATE::TIMESTAMP_NTZ", "PRODUCT.VALID_FOR_END_DATE_TIME": "s.END_DATE::TIMESTAMP_NTZ",
         "CUSTOMER_ID": sid("CUSTOMER", "s.CUST_N"), "CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "s.ACCOUNT_N"),
         "ROOT_ENTITY.ID": "'PCT-' || s.SUB_N", "ROOT_ENTITY.NAME": "s.OFFER_NAME"},
        where="s.IS_BUNDLE", label="bundle products"))
    line_product = {
         "ATOMIC_PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", "l.COMP_N"),
         "PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", "l.COMP_N"),
         "PRODUCT.STATUS": "l.STATE",
         "PRODUCT.VALID_FOR_START_DATE_TIME": "l.START_DATE::TIMESTAMP_NTZ", "PRODUCT.VALID_FOR_END_DATE_TIME": "l.END_DATE::TIMESTAMP_NTZ",
         "CUSTOMER_ID": sid("CUSTOMER", "l.CUST_N"), "CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "l.ACCOUNT_N"),
         "PRODUCT_BUNDLE_ID": f"IFF(l.IS_BUNDLE, {sid('BUNDLE_PRODUCT', 'l.SUB_N')}, NULL)",
         "ROOT_ENTITY.ID": "'PRD-' || l.LINE_SEQ", "ROOT_ENTITY.NAME": "l.COMP_NAME",
         "ROOT_ENTITY.DESCRIPTION": "COALESCE(l.PHONE_NUMBER, l.LINE_TYPE) || IFF(l.IS_ADDON, ' | cartão adicional', '')"}
    # Lines of a service that generates usage (mobile, fixed broadband, fixed voice) are network products.
    s.append(Entity(
        "NETWORK_PRODUCT", LINES + " l", sid("PRODUCT", "l.LINE_SEQ"),
        dict(line_product, NETWORK_PRODUCT_SPEC_ID=sid("PRODUCT_SPEC", "l.COMP_N")),
        where=f"l.LINE_TYPE IN {NETWORK_LINE_TYPES}", label="line products (network: mobile, fixed broadband, fixed voice)"))
    s.append(Entity(
        "ATOMIC_PRODUCT", LINES + " l", sid("PRODUCT", "l.LINE_SEQ"), line_product,
        where=f"l.LINE_TYPE NOT IN {NETWORK_LINE_TYPES}", label="line products (TV, packs, streaming)"))
    chars = f"""{LINES} l,
{measure_rows([(1, "l.PHONE_NUMBER"), (2, "l.DOWNLOAD_MBPS"),
               (3, "IFF(l.LINE_TYPE = 'MOBILE', COALESCE(l.DATA_GB::VARCHAR, 'Ilimitado'), NULL)"),
               (4, "l.TV_CHANNELS"),
               (6, "CASE WHEN l.COMPONENT LIKE 'FIBRE%' THEN 'FTTH (GPON)' WHEN l.COMPONENT LIKE 'DSL%' THEN 'ADSL2+' "
                   "WHEN l.COMPONENT = 'TV_SAT_100' THEN 'Satélite (DTH)' WHEN l.LINE_TYPE = 'TV' THEN 'IPTV' END")])}"""
    s.append(Entity(
        "PRODUCT_CHARACTERISTIC_VALUE", chars, sid("PRODUCT_CHAR", "l.LINE_SEQ * 10 + x.VALUE:k::INT"),
        {"PRODUCT_ID": sid("PRODUCT", "l.LINE_SEQ"), "PRODUCT_SPEC_CHARACTERISTIC_ID": sid("PRODUCT_SPEC_CHAR", "x.VALUE:k::INT"),
         "CHARACTERISTIC_SPECIFICATION_ID": sid("PRODUCT_SPEC_CHAR", "x.VALUE:k::INT"), "VALUE": "x.VALUE:v::VARCHAR",
         "VALID_FOR_START_DATE_TIME": "l.START_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "l.END_DATE::TIMESTAMP_NTZ",
         # speed, allowance, channels and technology take one of their specification's values
         "PRODUCT_SPEC_CHARACTERISTIC_VALUE_ID": product_char_value("x.VALUE:k::INT", "x.VALUE:v::VARCHAR"),
         # ... as its component specification's use of that value
         "ENTITY_SPEC_CHAR_VALUE_USE_ID": product_char_value_use("l.COMP_N", "x.VALUE:k::INT", "x.VALUE:v::VARCHAR")},
        where="x.VALUE:v IS NOT NULL", label="line characteristics (number, speed, allowance, channels, technology)"))
    s.append(Entity(
        "PRODUCT_CHARACTERISTIC_VALUE", SUBS_MAIN, sid("PRODUCT_CHAR", "9000000000000 + s.SUB_N"),
        {"PRODUCT_ID": MAIN_PRODUCT, "PRODUCT_SPEC_CHARACTERISTIC_ID": sid("PRODUCT_SPEC_CHAR", "5"),
         "CHARACTERISTIC_SPECIFICATION_ID": sid("PRODUCT_SPEC_CHAR", "5"),
         "VALUE": "TO_VARCHAR(DATEADD(month, s.LOYALTY_MONTHS, s.START_DATE), 'YYYY-MM-DD')",
         "VALID_FOR_START_DATE_TIME": "s.START_DATE::TIMESTAMP_NTZ"},
        where="s.LOYALTY_MONTHS > 0 AND ml.LINE_SEQ IS NOT NULL", label="minimum-term end dates"))

    # --- offering instances (subscriptions) --------------------------------------------------------
    poi = {"PRODUCT_OFFERING_INSTANCE.STATUS": "s.STATE",
           "PRODUCT_OFFERING_INSTANCE.VALID_FOR_START_DATE_TIME": "s.START_DATE::TIMESTAMP_NTZ",
           "PRODUCT_OFFERING_INSTANCE.VALID_FOR_END_DATE_TIME": "s.END_DATE::TIMESTAMP_NTZ",
           "CUSTOMER_ID": sid("CUSTOMER", "s.CUST_N"), "SERVICE_PROVIDER_ID": sid("SERVICE_PROVIDER", "1"),
           "PRODUCT_OFFERING_SPECIFICATION_ID": sid("OFFER_SPEC", "s.OFFER_N"),
           "ROOT_ENTITY.ID": "'SUB-' || s.SUB_N", "ROOT_ENTITY.NAME": "s.OFFER_NAME",
           "ROOT_ENTITY.DESCRIPTION": "IFF(s.END_DATE IS NULL, 'Ativa desde ' || TO_VARCHAR(s.START_DATE, 'YYYY-MM-DD'), "
                                      "'Terminada em ' || TO_VARCHAR(s.END_DATE, 'YYYY-MM-DD') || COALESCE(': ' || s.END_REASON, ''))"}
    s.append(Entity("COMPOSITE_PRODUCT_OFFERING_INSTANCE", SUBS_MAIN, sid("OFFER_INSTANCE", "s.SUB_N"),
                    dict(poi, COMPOSITE_PRODUCT_OFFERING_SPECIFICATION_ID=sid("OFFER_SPEC", "s.OFFER_N")),
                    where="s.IS_BUNDLE", label="bundle subscriptions"))
    s.append(Entity("ATOMIC_PRODUCT_OFFERING_INSTANCE", SUBS_MAIN, sid("OFFER_INSTANCE", "s.SUB_N"),
                    dict(poi, ATOMIC_PRODUCT_OFFERING_SPECIFICATION_ID=sid("OFFER_SPEC", "s.OFFER_N"),
                         **{"ATOMIC_PRODUCT_OFFERING_INSTANCE.PRODUCT_ID": sid("PRODUCT", "ml.LINE_SEQ")}),
                    where="NOT s.IS_BUNDLE", label="single-product subscriptions"))
    s.append(Link("PRODUCT_OFFERING_INSTANCE_CONTAINS", f"{W}.W_LINE l",
                  {"PRODUCT_OFFERING_INSTANCE_ID": sid("OFFER_INSTANCE", "l.SUB_N"), "PRODUCT_ID": sid("PRODUCT", "l.LINE_SEQ")},
                  label="subscription -> line products"))
    s.append(Link("PRODUCT_OFFERING_INSTANCE_CONTAINS", SUBS + " s",
                  {"PRODUCT_OFFERING_INSTANCE_ID": sid("OFFER_INSTANCE", "s.SUB_N"), "PRODUCT_ID": sid("BUNDLE_PRODUCT", "s.SUB_N")},
                  where="s.IS_BUNDLE", label="subscription -> bundle product"))
    s.append(Link("PRODUCT_OFFERING_INSTANCE_CHARGED_TO_CBA", SUBS + " s",
                  {"CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "s.ACCOUNT_N"), "PRODUCT_OFFERING_INSTANCE_ID": sid("OFFER_INSTANCE", "s.SUB_N")},
                  where="s.ACCOUNT_N IS NOT NULL", label="subscription -> billing account"))

    # --- product prices: the catalog price applied to each subscription, period by period -----------
    pp = f"""{SUBS_MAIN}
JOIN {W}.L_PRICE p ON p.OFFER_CODE = s.OFFER_CODE AND p.VALID_FROM <= COALESCE(s.END_DATE, '9999-12-31')
     AND COALESCE(p.VALID_TO, '9999-12-31') >= s.START_DATE"""
    s.append(Entity(
        "RECURRING_PROD_PRICE_CHARGE", pp, sid("PRODUCT_PRICE", "s.SUB_N * 10 + MOD(p.PRICE_N, 10)"),
        {"PRICE": "p.MONTHLY_NET_EUR", "PRICE_CURRENCY": "'EUR'", "NAME": "'Mensalidade ' || s.OFFER_NAME",
         "DESCRIPTION": "p.NOTE",
         "VALID_FOR_START_DATE_TIME": "GREATEST(p.VALID_FROM, s.START_DATE)::TIMESTAMP_NTZ",
         "VALID_FOR_END_DATE_TIME": "LEAST(COALESCE(p.VALID_TO, '9999-12-31'), COALESCE(s.END_DATE, '9999-12-31'))::TIMESTAMP_NTZ",
         "PRODUCT_ID": sid("OFFER_INSTANCE", "s.SUB_N"), "PRODUCT_OFFERING_PRICE_ID": sid("OFFER_PRICE", "p.PRICE_N")},
        where="ml.LINE_SEQ IS NOT NULL AND s.ACCOUNT_N IS NOT NULL", label="subscription prices per price period"))
    addon_pp = f"""{W}.W_LINE l
JOIN {W}.W_SUB_ACCOUNT sa ON sa.SUB_N = l.SUB_N
JOIN {W}.L_PRICE p ON p.OFFER_CODE = 'SC_ADD_MOB' AND p.VALID_FROM <= COALESCE(l.END_DATE, '9999-12-31')
     AND COALESCE(p.VALID_TO, '9999-12-31') >= l.START_DATE"""
    s.append(Entity(
        "RECURRING_PROD_PRICE_CHARGE", addon_pp, sid("PRODUCT_PRICE", "9000000000000 + l.LINE_SEQ * 10 + MOD(p.PRICE_N, 10)"),
        {"PRICE": "p.MONTHLY_NET_EUR", "PRICE_CURRENCY": "'EUR'", "NAME": "'Cartão móvel adicional'", "DESCRIPTION": "p.NOTE",
         "VALID_FOR_START_DATE_TIME": "GREATEST(p.VALID_FROM, l.START_DATE)::TIMESTAMP_NTZ",
         "VALID_FOR_END_DATE_TIME": "LEAST(COALESCE(p.VALID_TO, '9999-12-31'), COALESCE(l.END_DATE, '9999-12-31'))::TIMESTAMP_NTZ",
         # PRODUCT_PRICE.PRODUCT_ID references the offering instance it values (the bundle subscription).
         "PRODUCT_ID": sid("OFFER_INSTANCE", "l.SUB_N"), "PRODUCT_OFFERING_PRICE_ID": sid("OFFER_PRICE", "p.PRICE_N")},
        where="l.IS_ADDON", label="extra SIM card prices"))
    s.append(Entity(
        "ONE_TIME_PROD_PRICE_CHARGE", SUBS_MAIN + f" JOIN {W}.W_CUSTOMER c ON c.CUST_N = s.CUST_N",
        sid("PRODUCT_PRICE", "8000000000000 + s.SUB_N"),
        {"PRICE": "ROUND(30 / 1.23, 4)", "PRICE_CURRENCY": "'EUR'", "NAME": "'Taxa de ativação'",
         "VALID_FOR_START_DATE_TIME": "s.START_DATE::TIMESTAMP_NTZ",
         "PRODUCT_ID": sid("OFFER_INSTANCE", "s.SUB_N"), "PRODUCT_OFFERING_PRICE_ID": sid("OFFER_PRICE", "1000 + s.OFFER_N")},
        where="c.IS_NEW AND s.BRAND = 'SnowTelco' AND s.OFFER_TYPE <> 'ADDON' AND ml.LINE_SEQ IS NOT NULL AND s.ACCOUNT_N IS NOT NULL "
              "AND s.START_DATE >= '<% start_date %>'",
        label="activation fees"))

    # --- contracts with a minimum term --------------------------------------------------------------
    # A main plan an existing customer had renewed before the data began (02_world_30 W_CONTRACT_TERM,
    # RENOVACAO_ANTERIOR) was signed as a renewal, with the loyalty discount of a renewed term.
    agr = SUBS_MAIN + f""" JOIN {W}.W_CUSTOMER c ON c.CUST_N = s.CUST_N
LEFT JOIN {W}.W_CONTRACT_TERM rn ON rn.CONTRACT_SUB_N = s.SUB_N AND rn.TERM_K = 0 AND rn.TERM_KIND = 'RENOVACAO_ANTERIOR'"""
    term_end = "DATEADD(month, s.LOYALTY_MONTHS, s.START_DATE)"
    # A service ended for non-payment was suspended: the contract is rescinded 30 days later
    # (DR-ABATE; SUSPENSION_PERIOD_DAYS in complaint_rules.csv) and is in force, suspended, until then.
    ended = ("IFF(IFF(s.END_REASON = 'Cessação por incumprimento', DATEADD(day, 30, s.END_DATE), s.END_DATE) <= '<% end_date %>', "
             "IFF(s.END_REASON = 'Cessação por incumprimento', DATEADD(day, 30, s.END_DATE), s.END_DATE), NULL)")
    s.append(Entity(
        "LEGALY_BINDING_AGREEMENT", agr, sid("AGREEMENT", "s.SUB_N"),
        {"LEGALY_BINDING_AGREEMENT_SPECIFICATION_ID": sid("AGREEMENT_SPEC", "IFF(c.IS_BUSINESS, 2, 1)"),
         "AGREEMENT_SPECIFICATION_ID": sid("AGREEMENT_SPEC", "IFF(c.IS_BUSINESS, 2, 1)"),
         "DOCUMENT_NUMBER": "'CT-' || YEAR(s.START_DATE) || '-' || LPAD(s.SUB_N::VARCHAR, 11, '0')",
         "AGREEMENT.STATUS": f"CASE WHEN {ended} IS NOT NULL AND {ended} < {term_end} THEN 'Rescindido' "
                             f"WHEN {term_end} <= '<% end_date %>' THEN 'Fidelização terminada' ELSE 'Em vigor' END",
         "AGREEMENT.TYPE": "IFF(rn.CUST_N IS NOT NULL, 'Renovação do período de fidelização', 'Contrato de adesão')",
         "STATEMENT_OF_INTENT": "'Período de fidelização de ' || s.LOYALTY_MONTHS || ' meses - ' || s.OFFER_NAME",
         "AGREEMENT.VALID_FOR_START_DATE_TIME": "s.START_DATE::TIMESTAMP_NTZ",
         "AGREEMENT.VALID_FOR_END_DATE_TIME": f"LEAST({term_end}, COALESCE({ended}, '9999-12-31'))::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.ID": "'CT-' || s.SUB_N", "BUSINESS_INTERACTION.START_DATE": "s.START_DATE::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.END_DATE": f"LEAST({term_end}, COALESCE({ended}, '9999-12-31'))::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.STATUS": f"IFF({ended} IS NULL, 'Ativo', 'Concluído')",
         "BUSINESS_INTERACTION.DESCRIPTION": "'Contrato ' || s.OFFER_NAME",
         "ROOT_ENTITY.NAME": "'Contrato ' || s.OFFER_NAME"},
        where="s.LOYALTY_MONTHS > 0 AND ml.LINE_SEQ IS NOT NULL", label="minimum-term contracts"))
    s.append(Entity(
        "LEGALY_BINDING_AGREEMENT_ITEM", SUBS_MAIN, sid("AGREEMENT_ITEM", "s.SUB_N"),
        {"AGREEMENT_ID": sid("AGREEMENT", "s.SUB_N"), "LEGALY_BINDING_AGREEMENT_ID": sid("AGREEMENT", "s.SUB_N"),
         "AGREEMENT_ITEM.PRODUCT_ID": MAIN_PRODUCT,
         "BUSINESS_INTERACTION_ID": sid("AGREEMENT", "s.SUB_N"), "BUSINESS_INTERACTION_ITEM.PRODUCT_ID": MAIN_PRODUCT,
         "PRODUCT_OFFERING_ID": sid("OFFER_SPEC", "s.OFFER_N"), "ACTION": "'Adesão'", "QUANTITY": "'1'",
         # the offering as SnowTelco sells it (catalog_links.py)
         "PARTY_ROLE_PRODUCT_OFFERING_ID": snowtelco_offering("s.OFFER_N"),
         "ROOT_ENTITY.NAME": "s.OFFER_NAME"},
        where="s.LOYALTY_MONTHS > 0 AND ml.LINE_SEQ IS NOT NULL", label="contract items"))
    s.append(Entity(
        "AGREEMENT_ROLE", HOLDER_FOR_AGREEMENTS, sid("AGREEMENT_ROLE", "c.CUST_N"),
        {"AGREEMENT_ROLE.NAME": "'Titular do contrato'",
         "INDIVIDUAL_ID": f"IFF(c.IS_ORGANIZATION, NULL, {sid('PERSON', 'c.CUST_N')})",
         "PARTY_ID": f"IFF(c.IS_ORGANIZATION, {sid('ORG', 'c.CUST_N')}, {sid('PERSON', 'c.CUST_N')})",
         "ORGANIZATION_ID": f"IFF(c.IS_ORGANIZATION, {sid('ORG', 'c.CUST_N')}, NULL)",
         "PARTY_ROLE.STATUS": "IFF(cl.CHURN_DATE IS NULL OR cl.CHURN_DATE > '<% end_date %>', 'Ativo', 'Inativo')",
         "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "c.ACQ_DATE::TIMESTAMP_NTZ",
         "PARTY_ROLE.VALID_FOR_END_DATE_TIME": "IFF(cl.CHURN_DATE <= '<% end_date %>', cl.CHURN_DATE::TIMESTAMP_NTZ, NULL)",
         "ROOT_ENTITY.NAME": "'Titular do contrato'"},
        label="contract holders (every customer)"))
    s.append(Link("AGREEMENT_INVOLVES", SUBS_MAIN,
                  {"AGREEMENT_ID": sid("AGREEMENT", "s.SUB_N"), "AGREEMENT_ROLE_ID": sid("AGREEMENT_ROLE", "s.CUST_N")},
                  where="s.LOYALTY_MONTHS > 0 AND ml.LINE_SEQ IS NOT NULL", label="contract -> holder"))

    # --- renewed minimum terms (02_world_30, W_CONTRACT_TERM): each renewal of the main contract's
    # lock-in in force by the end of the data is an agreement of its own from the block's start to its
    # end or the customer's exit, with the new term's end date on the product; local 5e12 + SUB_N * 100
    # + block. Since V5 a term renews only by a contract the customer signs: a retention offer it
    # accepted (Refidelização) or, for a large company or public body, the renewal its account manager
    # negotiated or a new public procurement awarded (Renovação do contrato, 02_world_92's renewal
    # deal); a term end without one leaves the contract without a minimum term (Lei 16/2022 art. 132.º
    # n.º 1). It amends the main contract (a new term and loyalty discount): an amendment agreement of
    # its kind (catalog_links.py), whose item is an item of the legally binding contract it amends.
    renewal_type = "IFF(r.TERM_KIND = 'REFIDELIZACAO', 'Refidelização', 'Renovação do contrato')"
    s.append(Entity(
        "AMENDMENT_AGREEMENT", RENEWALS, sid("AGREEMENT", "r.AGR_N"),
        {"AMENDMENT_AGREEMENT_SPECIFICATION_ID": sid("AGREEMENT_SPEC", f"IFF(r.TERM_KIND = 'REFIDELIZACAO', "
                                                     f"{AMENDMENT_SPEC_N['REFIDELIZACAO']}, {AMENDMENT_SPEC_N['RENOVACAO_CONTRATUAL']})"),
         "AGREEMENT_SPECIFICATION_ID": sid("AGREEMENT_SPEC", "IFF(r.IS_BUSINESS, 2, 1)"),
         "DOCUMENT_NUMBER": "'CT-' || YEAR(r.TERM_START) || '-' || LPAD(r.CONTRACT_SUB_N::VARCHAR, 11, '0') || '-R' || r.TERM_K",
         # ended with the customer's exit, or cut short by a plan change (a new contract replaced it); a term
         # that ran its course has ended once the day after its last day is in the data, as for a sign-up
         "AGREEMENT.STATUS": "CASE WHEN r.STATUS = 'CESSADO' OR (r.STATUS = 'CONCLUIDO' AND r.TERM_END < DATEADD(day, -1, DATEADD(month, 24, r.TERM_START))) "
                             "THEN 'Rescindido' WHEN r.STATUS = 'CONCLUIDO' AND DATEADD(day, 1, r.TERM_END) <= '<% end_date %>' "
                             "THEN 'Fidelização terminada' ELSE 'Em vigor' END",
         "AGREEMENT.TYPE": renewal_type,
         "STATEMENT_OF_INTENT": "'Novo período de fidelização de 24 meses - ' || r.OFFER_NAME || ' (desconto de fidelização de ' "
                                "|| ROUND(100 * r.DISCOUNT_PCT) || '%)'",
         "AGREEMENT.VALID_FOR_START_DATE_TIME": "r.TERM_START::TIMESTAMP_NTZ",
         "AGREEMENT.VALID_FOR_END_DATE_TIME": "COALESCE(r.END_DATE, r.TERM_END)::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.ID": "'CT-' || r.CONTRACT_SUB_N || '-R' || r.TERM_K",
         "BUSINESS_INTERACTION.START_DATE": "r.TERM_START::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.END_DATE": "COALESCE(r.END_DATE, r.TERM_END)::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.STATUS": "IFF(r.STATUS = 'EM_CURSO' OR (r.STATUS = 'CONCLUIDO' AND DATEADD(day, 1, r.TERM_END) > '<% end_date %>'), "
                                        "'Ativo', 'Concluído')",
         "BUSINESS_INTERACTION.DESCRIPTION": f"{renewal_type} || ' ' || r.OFFER_NAME",
         "ROOT_ENTITY.NAME": "'Contrato ' || r.OFFER_NAME || ' (renovação ' || r.TERM_K || ')'"},
        label="renewed minimum-term contracts"))
    s.append(Entity(
        "LEGALY_BINDING_AGREEMENT_ITEM", RENEWALS, sid("AGREEMENT_ITEM", "r.AGR_N"),
        {"AGREEMENT_ID": sid("AGREEMENT", "r.AGR_N"), "LEGALY_BINDING_AGREEMENT_ID": sid("AGREEMENT", "r.CONTRACT_SUB_N"),
         "AGREEMENT_ITEM.PRODUCT_ID": RENEWAL_PRODUCT,
         "BUSINESS_INTERACTION_ID": sid("AGREEMENT", "r.AGR_N"), "BUSINESS_INTERACTION_ITEM.PRODUCT_ID": RENEWAL_PRODUCT,
         "PRODUCT_OFFERING_ID": sid("OFFER_SPEC", "r.OFFER_N"), "ACTION": "'Renovação'", "QUANTITY": "'1'",
         "PARTY_ROLE_PRODUCT_OFFERING_ID": snowtelco_offering("r.OFFER_N"),
         "ROOT_ENTITY.NAME": "r.OFFER_NAME"},
        label="renewed contract items"))
    s.append(Link("AGREEMENT_INVOLVES", RENEWALS,
                  {"AGREEMENT_ID": sid("AGREEMENT", "r.AGR_N"), "AGREEMENT_ROLE_ID": sid("AGREEMENT_ROLE", "r.CUST_N")},
                  label="renewed contract -> holder"))
    s.append(Entity(
        "PRODUCT_CHARACTERISTIC_VALUE", RENEWALS, sid("PRODUCT_CHAR", "r.AGR_N"),
        {"PRODUCT_ID": RENEWAL_PRODUCT, "PRODUCT_SPEC_CHARACTERISTIC_ID": sid("PRODUCT_SPEC_CHAR", "5"),
         "CHARACTERISTIC_SPECIFICATION_ID": sid("PRODUCT_SPEC_CHAR", "5"),
         "VALUE": "TO_VARCHAR(DATEADD(day, 1, r.TERM_END), 'YYYY-MM-DD')",
         "VALID_FOR_START_DATE_TIME": "r.TERM_START::TIMESTAMP_NTZ"},
        label="minimum-term end dates of the renewals"))

    # --- services ---------------------------------------------------------------------------------
    svc = {"HAS_STARTED": "TRUE", "IS_MANDATORY": "TRUE", "IS_STATEFUL": "TRUE", "START_MODE": "1",
           "IS_SERVICE_ENABLED": "l.END_DATE IS NULL"}
    # Every customer-facing service stands alone (none is composite); those that generate usage
    # are network services of their network service specification.
    cfs = dict(svc, **{"CUSTOMER_FACING_SERVICE.STATUS": "IFF(l.END_DATE IS NULL, 1, 3)",
                       "SERVICE_SPECIFICATION_ID": sid("CFS_SPEC", "l.CFS_SPEC_N"),
                       "ENTITY_SPECIFICATION_ID": sid("CFS_SPEC", "l.CFS_SPEC_N"),
                       "ROOT_ENTITY.ID": "'CFS-' || l.LINE_SEQ", "ROOT_ENTITY.NAME": "l.COMP_NAME",
                       "ROOT_ENTITY.DESCRIPTION": "'Estado: 1 ativo, 3 cessado'"})
    s.append(Entity(
        "NETWORK_SERVICE", LINES + " l", sid("CFS", "l.LINE_SEQ"), dict(cfs, NETWORK_SERVICE_SPEC_ID=sid("CFS_SPEC", "l.CFS_SPEC_N")),
        where=f"l.LINE_TYPE IN {NETWORK_LINE_TYPES}", label="customer-facing services (network: mobile, fixed broadband, fixed voice)"))
    s.append(Entity(
        "CUSTOMER_FACING_SERVICE_ATOMIC", LINES + " l", sid("CFS", "l.LINE_SEQ"), cfs,
        where=f"l.LINE_TYPE NOT IN {NETWORK_LINE_TYPES}", label="customer-facing services (TV, packs, streaming)"))
    s.append(Link("PRODUCT_REALIZED_AS_CF_SERVICE", f"{W}.W_LINE l",
                  {"CUSTOMER_FACING_SERVICE_ID": sid("CFS", "l.LINE_SEQ"), "PRODUCT_ID": sid("PRODUCT", "l.LINE_SEQ")},
                  label="product -> customer-facing service"))
    s.append(Entity(
        "RESOURCE_FACING_SERVICE", LINES + " l", sid("RFS", "l.LINE_SEQ"),
        dict(svc, **{"RFS_STATUS": "IFF(l.END_DATE IS NULL, 1, 3)",
                     "RESOURCE_FACING_SERVICE_SPEC_ID": sid("RFS_SPEC", "l.RFS_SPEC_N"),
                     "SERVICE_SPECIFICATION_ID": sid("RFS_SPEC", "l.RFS_SPEC_N"),
                     "ENTITY_SPECIFICATION_ID": sid("RFS_SPEC", "l.RFS_SPEC_N"),
                     "ROOT_ENTITY.ID": "'RFS-' || l.LINE_SEQ"}),
        label="resource-facing services"))
    s.append(Link("CF_SERVICE_REQUIRES_RF_SERVICES", f"{W}.W_LINE l",
                  {"RESOURCE_FACING_SERVICE_ID": sid("RFS", "l.LINE_SEQ"), "CUSTOMER_FACING_SERVICE_ID": sid("CFS", "l.LINE_SEQ")},
                  label="customer-facing -> resource-facing service"))

    # --- numbers ------------------------------------------------------------------------------------
    nums = f"""(SELECT n.*, l.LINE_SEQ, l.START_DATE, l.COMPONENT, st.LAST_END, st.STILL_ACTIVE, po.PORT_DATE AS PORTED_OUT_ON
 FROM {W}.W_NUMBER n
 JOIN {W}.W_LINE l ON l.LINE_N = n.NUM_LINE_N
 JOIN (SELECT NUM_LINE_N, MAX(COALESCE(l2.END_DATE, '9999-12-31')) AS LAST_END, BOOLOR_AGG(l2.END_DATE IS NULL) AS STILL_ACTIVE
       FROM {W}.W_LINE_NUMBER ln JOIN {W}.W_LINE l2 ON l2.LINE_N = ln.LINE_N GROUP BY NUM_LINE_N) st ON st.NUM_LINE_N = n.NUM_LINE_N
 LEFT JOIN {W}.W_PORT po ON po.LINE_N = n.NUM_LINE_N AND po.DIRECTION = 'OUT') n"""
    s.append(Entity(
        "RESOURCE_NUMBER", nums, sid("NUMBER", "n.LINE_SEQ"),
        {"DIALED_NUMBER": "n.PHONE_NUMBER",
         "RESOURCE_NUMBER_SPECIFICATION_ID": sid("RESOURCE_SPEC", "CASE WHEN n.COMPONENT = 'M2M_1GB' THEN 13 WHEN n.LINE_TYPE = 'MOBILE' THEN 11 ELSE 12 END"),
         "LOGICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", "CASE WHEN n.COMPONENT = 'M2M_1GB' THEN 13 WHEN n.LINE_TYPE = 'MOBILE' THEN 11 ELSE 12 END"),
         "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "CASE WHEN n.COMPONENT = 'M2M_1GB' THEN 13 WHEN n.LINE_TYPE = 'MOBILE' THEN 11 ELSE 12 END"),
         "IS_OPERATIONAL": "n.STILL_ACTIVE",
         # Number states: 1 em uso, 2 portado para outro operador, 3 em quarentena.
         "LR_STATUS": "CASE WHEN n.STILL_ACTIVE THEN 1 WHEN n.PORTED_OUT_ON IS NOT NULL THEN 2 ELSE 3 END",
         "SERVICE_STATE": "IFF(n.STILL_ACTIVE, 1, 0)", "USAGE_STATE": "IFF(n.STILL_ACTIVE, 1, 0)",
         "ROOT_ENTITY.ID": "'+351' || n.PHONE_NUMBER",
         "ROOT_ENTITY.NAME": "IFF(n.LINE_TYPE = 'MOBILE', 'Número móvel', 'Número fixo')",
         "ROOT_ENTITY.DESCRIPTION": "IFF(n.IS_PORTED_IN, 'Portado de ' || COALESCE(n.DONOR_OPERATOR, 'outro operador'), 'Numeração SnowTelco')"
                                    " || IFF(n.PORTED_OUT_ON IS NOT NULL, ' | portado para outro operador em ' || TO_VARCHAR(n.PORTED_OUT_ON, 'YYYY-MM-DD'), '')"},
        label="phone numbers"))
    s.append(Link("PRODUCT_REALIZED_AS_RESOURCE",
                  f"{W}.W_LINE_NUMBER ln JOIN {W}.W_LINE l ON l.LINE_N = ln.LINE_N JOIN {W}.W_LINE o ON o.LINE_N = ln.NUM_LINE_N",
                  {"RESOURCE_ID": sid("NUMBER", "o.LINE_SEQ"), "PRODUCT_ID": sid("PRODUCT", "l.LINE_SEQ")},
                  label="product -> number"))

    # --- equipment: SIM cards, handsets, routers, TV boxes ------------------------------------------
    dev = f"""(SELECT d.*, l.LINE_SEQ, l.END_DATE AS LINE_END, l.CUST_N,
        CASE d.DEVICE_TYPE WHEN 'SIM' THEN 1 WHEN 'HANDSET' THEN 2 WHEN 'ONT_ROUTER' THEN 3 WHEN 'ROUTER_DSL' THEN 4 ELSE 5 END AS SPEC_N,
        MOD(d.DEVICE_N, 10) AS KIND
 FROM {W}.W_DEVICE d JOIN {W}.W_LINE l ON l.LINE_N = d.LINE_N) d"""
    s.append(Entity(
        "PHYSICAL_DEVICE", dev, sid("DEVICE", "d.LINE_SEQ * 10 + d.KIND"),
        {"SERIAL_NUMBER": "d.SERIAL", "OTHER_IDENTIFIER": "d.SECONDARY_ID",
         "MANUFACTURE_DATE": "DATEADD(day, -30 - MOD(ABS(HASH(d.DEVICE_N, 'mfg')), 300), d.INSTALL_DATE)::TIMESTAMP_NTZ",
         "VERSION_NUMBER": "d.MODEL", "PRODUCT_ID": sid("PRODUCT", "d.LINE_SEQ"),
         "PHYSICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", "d.SPEC_N"), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "d.SPEC_N"),
         "POWER_STATE": "IFF(d.REMOVED_DATE IS NULL AND d.LINE_END IS NULL, 1, 0)",
         "USAGE_STATE": "IFF(d.REMOVED_DATE IS NULL AND d.LINE_END IS NULL, 1, 0)",
         "IS_COMPOSITE": "FALSE",
         "ROOT_ENTITY.ID": "d.SERIAL",
         # Some model names already carry the brand (e.g. 'Xiaomi 13T'): do not repeat it.
         "ROOT_ENTITY.NAME": "IFF(STARTSWITH(LOWER(d.MODEL), LOWER(COALESCE(d.BRAND, ''))) AND d.BRAND IS NOT NULL, d.MODEL, "
                             "TRIM(COALESCE(d.BRAND || ' ', '') || d.MODEL))",
         "ROOT_ENTITY.DESCRIPTION": "CASE d.DEVICE_TYPE WHEN 'SIM' THEN 'Cartão SIM (ICCID; IMSI em OTHER_IDENTIFIER)' "
                                    "WHEN 'HANDSET' THEN 'Telemóvel (IMEI)' WHEN 'TV_BOX' THEN 'Box de televisão' ELSE 'Router' END"
                                    " || IFF(d.REMOVED_DATE IS NOT NULL, ' | desativado em ' || TO_VARCHAR(d.REMOVED_DATE, 'YYYY-MM-DD'), '')"},
        label="customer equipment"))
    s.append(Link("PRODUCT_REALIZED_AS_RESOURCE", dev,
                  {"RESOURCE_ID": sid("DEVICE", "d.LINE_SEQ * 10 + d.KIND"), "PRODUCT_ID": sid("PRODUCT", "d.LINE_SEQ")},
                  label="product -> equipment"))
    s.append(Link("PLACE_PHYSICAL_RESOURCE_ASSOC", dev,
                  {"PLACE_PHYSICAL_RESOURCE_ASSOC_ID": sid("HOME_RESOURCE_ASSOC", "d.LINE_SEQ * 10 + d.KIND"),
                   "PLACE_ID": sid("ADDRESS", "d.CUST_N"), "PHYSICAL_RESOURCE_ID": sid("DEVICE", "d.LINE_SEQ * 10 + d.KIND"),
                   "PLACE_ROLE": "'Instalado na morada do cliente'",
                   "VALID_FOR_START_DATE_TIME": "d.INSTALL_DATE::TIMESTAMP_NTZ",
                   "VALID_FOR_END_DATE_TIME": "COALESCE(d.REMOVED_DATE, d.LINE_END)::TIMESTAMP_NTZ"},
                  where="d.DEVICE_TYPE IN ('ONT_ROUTER', 'ROUTER_DSL', 'TV_BOX')", label="home equipment -> customer address"))

    # --- number portability ---------------------------------------------------------------------------
    # A request ends the day the number moved. Since data release V5 a late port (02_world_99i
    # W_PORT_DELAY) keeps the day agreed as its programDate and its own request date, and a fixed
    # port-in whose installation visit was rescheduled is a reprogrammed request (version 2).
    port = f"""(SELECT p.*, l.LINE_SEQ, IFF(p.DIRECTION = 'IN', 1, 2) AS DIR_K,
        d.REQUEST_DATE AS DELAY_REQUEST_DATE, d.PROGRAM_DATE AS DELAY_PROGRAM_DATE, d.VERSION AS DELAY_VERSION
 FROM {W}.W_PORT p JOIN {W}.W_LINE l ON l.LINE_N = p.LINE_N
 LEFT JOIN {W}.W_PORT_DELAY d ON d.LINE_N = p.LINE_N AND d.DIRECTION = p.DIRECTION) p"""
    for leaf, direction in (("NUMBER_PORT_IN_REQUEST", "IN"), ("NUMBER_PORT_OUT_REQUEST", "OUT")):
        s.append(Entity(
            leaf, port, sid("PORT_REQUEST", "p.LINE_SEQ * 10 + p.DIR_K"),
            {"NUMBER_PORTABILITY_REQUEST.NAME": ("'Portabilidade de entrada (doador: ' || COALESCE(p.OTHER_OPERATOR, 'n/d') || ')'" if direction == "IN"
                                                 else "'Portabilidade de saída (recetor: ' || p.OTHER_OPERATOR || ')'"),
             "PROGRAM_DATE": "COALESCE(p.DELAY_PROGRAM_DATE, p.PORT_DATE)::TIMESTAMP_NTZ",
             "SOURCE": "p.OTHER_OPERATOR", "TELEPHONY_TYPE": "IFF(p.LINE_TYPE = 'MOBILE', 'Móvel', 'Fixo')", "VERSION": "COALESCE(p.DELAY_VERSION, '1')",
             "RESOURCE_NUMBER_ID": sid("NUMBER", "p.LINE_SEQ"),
             "BUSINESS_INTERACTION.ID": "'PORT-' || TO_VARCHAR(p.PORT_DATE, 'YYYYMMDD') || '-' || p.LINE_SEQ",
             "BUSINESS_INTERACTION.START_DATE": "COALESCE(p.DELAY_REQUEST_DATE, DATEADD(day, -1 - MOD(ABS(HASH(p.LINE_N, 'portreq')), 3), p.PORT_DATE))::TIMESTAMP_NTZ",
             "BUSINESS_INTERACTION.END_DATE": "p.PORT_DATE::TIMESTAMP_NTZ",
             "BUSINESS_INTERACTION.STATUS": "'Concluído'",
             "BUSINESS_INTERACTION.DESCRIPTION": f"'{'Entrada' if direction == 'IN' else 'Saída'} do número ' || p.PHONE_NUMBER"},
            where=f"p.DIRECTION = '{direction}'", label=f"port-{direction.lower()} requests"))
    return s
