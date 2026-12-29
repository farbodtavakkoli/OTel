"""Orders: a customer product order for every sign-up, plan change, add-on and
cancellation in the window (order -> one offering item per subscription acted
on -> one product item per line), the service order that realises it (one item
per customer-facing service), abandoned online carts, and the product action
types with the actions each offering and component allows and the sales
channels each offering action is sold through."""
from __future__ import annotations

from sidload import Entity, Link

from . import sales  # noqa: F401  (registers LEAD, which orders refer to)
from .catalog import CHANNELS, vals
from .catalog_links import DSL_COMPONENT, MEO_PURCHASE_OFFERING, MEO_PURCHASE_SPEC, MIGRATION_SOURCES, commitment_clause, sales_spec
from .ids import W, q, register, sid

register("orders", {"ORDER_REL": 243})

# Product action types (TMF622 add / modify / delete / noChange).
ACTIONS = [(1, "Adicionar"), (2, "Alterar"), (3, "Remover"), (4, "Sem alteração")]


def action_name(k: str) -> str:
    return f"CASE {k} " + " ".join(f"WHEN {n} THEN {q(name)}" for n, name in ACTIONS[:-1]) + f" ELSE {q(ACTIONS[-1][1])} END"


def offer_action(offer_n: str, k: str) -> str:
    """Allowed action k on a product offering specification."""
    return sid("ALLOWED_ACTION", f"{offer_n} * 10 + {k}")


def component_action(comp_n: str, k: str) -> str:
    """Allowed action k on a component product specification."""
    return sid("ALLOWED_ACTION", f"10000 + {comp_n} * 10 + {k}")


# Channels each offering action is sold through, as the world assigns order channels: Floco is a
# digital-only brand, business offers go through account managers, shops and telesales, add-on
# packs are not sold by agents or door to door, plan changes of SMEs go through their account
# manager, and cancellations are taken by phone, online or in shops.
CHANNEL_POLICY = [(g, k, ch) for g, k, chs in [
    ("FLOCO", 1, (2, 3)), ("FLOCO", 2, (2, 3)), ("FLOCO", 3, (1, 2, 3)),
    ("BUS", 1, (1, 3, 5)), ("BUS", 2, (1, 3, 5)), ("BUS", 3, (1, 2, 3)),
    ("RES_ADDON", 1, (1, 2, 3)), ("RES_ADDON", 3, (1, 2, 3)),
    ("RES", 1, (1, 2, 3, 4, 6)), ("RES", 2, (1, 2, 3, 5)), ("RES", 3, (1, 2, 3))] for ch in chs]
OFFER_GROUP = ("CASE WHEN o.BRAND = 'Floco' THEN 'FLOCO' WHEN o.SEGMENT = 'BUS' THEN 'BUS' "
               "WHEN o.OFFER_TYPE = 'ADDON' THEN 'RES_ADDON' ELSE 'RES' END")
CHANNEL_NAME = "CASE o.SALES_CHANNEL " + " ".join(f"WHEN {n} THEN {q(name)}" for n, _, name in CHANNELS) + " END"

PRELUDE = f"""
-- Orders with the names, contract and contact their SID rows need.
CREATE OR REPLACE TABLE {W}.L_ORDERS_ORDER AS
SELECT o.*, o.COMPLETED_DATE > '<% end_date %>' AS IS_OPEN,
       'ENC-' || YEAR(o.ORDER_DATE) || '-' || LPAD(o.ORDER_N::VARCHAR, 9, '0') AS ORDER_REF,
       lo.NAME AS OFFER_NAME, po.NAME AS PREV_OFFER_NAME, bo.NAME AS BUNDLE_NAME, cl.CHURN_REASON, ni.N_ITEMS,
       -- The contract (with loyalty period) signed with the order, as products.py loads it.
       COALESCE(o.ORDER_TYPE <> 'CESSACAO' AND o.LINE_N IS NULL AND s.LOYALTY_MONTHS > 0, FALSE) AS HAS_AGREEMENT,
       IFF(c.IS_ORGANIZATION, 5000000 + o.CUST_N, o.CUST_N) AS CONTACT_PERSON_N, COALESCE(pi.HAS_EMAIL, FALSE) AS HAS_EMAIL,
       ol.LEAD_N
FROM {W}.W_ORDER o
JOIN {W}.W_CUSTOMER c ON c.CUST_N = o.CUST_N
JOIN (SELECT ORDER_N, COUNT(*) AS N_ITEMS FROM {W}.W_ORDER_ITEM GROUP BY ORDER_N) ni ON ni.ORDER_N = o.ORDER_N
LEFT JOIN {W}.W_ORDER_LEAD ol ON ol.ORDER_N = o.ORDER_N
LEFT JOIN {W}.W_PERSON_ID pi ON pi.PERSON_N = IFF(c.IS_ORGANIZATION, 5000000 + o.CUST_N, o.CUST_N)
LEFT JOIN {W}.L_OFFER lo ON lo.OFFER_CODE = o.OFFER_CODE
LEFT JOIN {W}.W_SUBSCRIPTION s ON s.SUB_N = o.SUB_N
LEFT JOIN {W}.L_OFFER bo ON bo.OFFER_CODE = s.OFFER_CODE AND o.LINE_N IS NOT NULL
LEFT JOIN {W}.W_SUBSCRIPTION ps ON ps.SUB_N = o.PREV_SUB_N
LEFT JOIN {W}.L_OFFER po ON po.OFFER_CODE = ps.OFFER_CODE
LEFT JOIN {W}.W_CUST_LIFE cl ON cl.CUST_N = o.CUST_N AND o.ORDER_TYPE = 'CESSACAO';

-- One offering order item per subscription the order acts on (a cancellation can end many).
-- An extra SIM modifies the bundle it joins; a plan change modifies the plan.
CREATE OR REPLACE TABLE {W}.L_ORDERS_OFFER_ITEM AS
SELECT i.ORDER_N * 10000 + DENSE_RANK() OVER (PARTITION BY i.ORDER_N ORDER BY i.SUB_N) AS OFFER_ITEM_N,
       i.ORDER_N, i.SUB_N, o.ORDER_TYPE, o.IS_OPEN, o.CUST_N, lo.OFFER_N, lo.IS_BUNDLE,
       CASE WHEN o.ORDER_TYPE = 'CESSACAO' THEN 3 WHEN o.ORDER_TYPE = 'ALTERACAO' OR o.LINE_N IS NOT NULL THEN 2 ELSE 1 END AS ACTION_K
FROM (SELECT DISTINCT ORDER_N, SUB_N FROM {W}.W_ORDER_ITEM) i
JOIN {W}.L_ORDERS_ORDER o ON o.ORDER_N = i.ORDER_N
JOIN {W}.W_SUBSCRIPTION s ON s.SUB_N = i.SUB_N
JOIN {W}.L_OFFER lo ON lo.OFFER_CODE = s.OFFER_CODE;

-- Product order items, one per line. In a plan change a line that continues with the same
-- component is unchanged, a changed component is modified and a line the new plan brings is added.
CREATE OR REPLACE TABLE {W}.L_ORDERS_ITEM AS
SELECT i.ORDER_ITEM_N, i.ORDER_N, i.LINE_SEQ, oi.OFFER_ITEM_N, oi.IS_OPEN, cn.COMP_N, cf.SPEC_N AS CFS_SPEC_N,
       CASE WHEN i.ORDER_TYPE = 'CESSACAO' THEN 3
            WHEN i.ORDER_TYPE <> 'ALTERACAO' OR k.OLD_LINE_N IS NULL THEN 1
            WHEN ol.COMPONENT = i.COMPONENT THEN 4 ELSE 2 END AS ACTION_K,
       -- The offering the line is sold under: the extra-SIM add-on, the bundle's component offering, or the plan.
       CASE WHEN l.IS_ADDON THEN (SELECT OFFER_N FROM {W}.L_OFFER WHERE OFFER_CODE = 'SC_ADD_MOB')
            WHEN oi.IS_BUNDLE THEN 500 + cn.COMP_N ELSE oi.OFFER_N END AS ITEM_OFFERING_N
FROM {W}.W_ORDER_ITEM i
JOIN {W}.L_ORDERS_OFFER_ITEM oi ON oi.ORDER_N = i.ORDER_N AND oi.SUB_N = i.SUB_N
JOIN {W}.W_LINE l ON l.LINE_N = i.LINE_N
JOIN {W}.L_COMPONENT_N cn ON cn.COMPONENT = i.COMPONENT
JOIN {W}.L_CFS_SPEC cf ON cf.LINE_TYPE = i.LINE_TYPE
LEFT JOIN {W}.W_LINE_CONTINUITY k ON k.NEW_LINE_N = i.LINE_N
LEFT JOIN {W}.W_LINE ol ON ol.LINE_N = k.OLD_LINE_N;
"""

OFFER_ACTIONS = f"""{W}.L_OFFER o JOIN {vals(["K", "NAME"], ACTIONS)}
  ON v.K IN (1, 3) OR (v.K = 2 AND o.OFFER_TYPE <> 'ADDON') OR (v.K = 4 AND o.IS_BUNDLE)"""
# The 'Alterar' action of an offering customers moved from is a migration (its destinations in
# catalog_links.py); data release V5.
IS_MIGRATION = f"(v.K = 2 AND o.OFFER_CODE IN (SELECT FROM_CODE FROM {MIGRATION_SOURCES}))"
DSL_COMP_N = f"(SELECT COMP_N FROM {W}.L_COMPONENT_N WHERE COMPONENT = {q(DSL_COMPONENT)})"
# A component can be ordered from the launch of the first offer that includes it.
COMPONENT_ACTIONS = f"""{W}.L_COMPONENT_N c CROSS JOIN {vals(["K", "NAME"], ACTIONS)}
LEFT JOIN (SELECT f.VALUE::VARCHAR AS COMPONENT, MIN(o.LAUNCH_DATE) AS FIRST_LAUNCH
           FROM {W}.L_OFFER o, LATERAL FLATTEN(INPUT => SPLIT(o.COMPONENTS, '|')) f GROUP BY 1) d ON d.COMPONENT = c.COMPONENT"""
CHANNEL_LIMITS = f"""{W}.L_OFFER o JOIN {vals(["GRP", "K", "CHANNEL"], CHANNEL_POLICY)} ON v.GRP = {OFFER_GROUP}"""

ORDERS = f"{W}.L_ORDERS_ORDER o"
OFFER_ITEMS = f"{W}.L_ORDERS_OFFER_ITEM i"
ITEMS = f"{W}.L_ORDERS_ITEM i"
SERVICE_ORDERS = f"{W}.W_SERVICE_ORDER so JOIN {W}.L_ORDERS_ORDER o ON o.ORDER_N = so.ORDER_N"
# Accounts the order is charged to: those of the subscriptions it acts on (prepaid has none).
CHARGES = f"(SELECT DISTINCT i.ORDER_N, sa.ACCOUNT_N FROM {W}.W_ORDER_ITEM i JOIN {W}.W_SUB_ACCOUNT sa ON sa.SUB_N = i.SUB_N) b"
# A plan change follows the sign-up of the plan it replaces, an extra SIM the sign-up of its bundle.
FOLLOW_UPS = f"""(SELECT o.ORDER_N, o.ORDER_REF, a.ORDER_N AS PRIOR_ORDER_N
 FROM {W}.L_ORDERS_ORDER o JOIN {W}.L_ORDERS_ORDER a
   ON a.ORDER_TYPE = 'ADESAO' AND a.SUB_N = IFF(o.ORDER_TYPE = 'ALTERACAO', o.PREV_SUB_N, o.SUB_N)
 WHERE o.ORDER_TYPE = 'ALTERACAO' OR o.LINE_N IS NOT NULL) r"""
CARTS = f"""(SELECT c.*, o.NAME AS OFFER_NAME, o.OFFER_N, cp.NAME AS CAMPAIGN_NAME, cp.CAMPAIGN_TYPE,
        c.EXPIRES_DATE <= '<% end_date %>' AS EXPIRED
 FROM {W}.W_CART c JOIN {W}.L_OFFER o ON o.OFFER_CODE = c.OFFER_CODE JOIN {W}.W_CAMPAIGN cp ON cp.CAMPAIGN_N = c.CAMPAIGN_N) c"""
# One cart item per component of the offering in the cart (a bundle with three SIMs has three).
CART_ITEMS = f"""(SELECT x.*, cn.COMP_N FROM (
   SELECT c.CART_N, o.OFFER_N, o.IS_BUNDLE, c.EXPIRES_DATE <= '<% end_date %>' AS EXPIRED, f.INDEX + 1 AS K, f.VALUE::VARCHAR AS COMPONENT
   FROM {W}.W_CART c JOIN {W}.L_OFFER o ON o.OFFER_CODE = c.OFFER_CODE, LATERAL FLATTEN(INPUT => SPLIT(o.COMPONENTS, '|')) f) x
 JOIN {W}.L_COMPONENT_N cn ON cn.COMPONENT = x.COMPONENT) i"""

ORDER_TYPE = ("CASE o.ORDER_TYPE WHEN 'ADESAO' THEN 'Adesão' WHEN 'ALTERACAO' THEN 'Alteração de tarifário' "
              "WHEN 'ADICAO' THEN 'Adição de serviço' ELSE 'Cessação' END")
ORDER_NAME = ("CASE o.ORDER_TYPE WHEN 'ADESAO' THEN 'Adesão - ' || o.OFFER_NAME "
              "WHEN 'ALTERACAO' THEN 'Alteração de tarifário - ' || o.OFFER_NAME "
              "WHEN 'ADICAO' THEN 'Adição - ' || o.OFFER_NAME ELSE 'Cessação de contrato' END")
ORDER_DESCR = ("CASE o.ORDER_TYPE WHEN 'ADESAO' THEN 'Adesão à oferta ' || o.OFFER_NAME "
               "WHEN 'ALTERACAO' THEN 'Alteração da oferta ' || o.PREV_OFFER_NAME || ' para ' || o.OFFER_NAME "
               "WHEN 'ADICAO' THEN 'Adição da oferta ' || o.OFFER_NAME || IFF(o.LINE_N IS NULL, '', ' ao pacote ' || o.BUNDLE_NAME) "
               "ELSE 'Cessação de ' || o.N_ITEMS || IFF(o.N_ITEMS = 1, ' serviço', ' serviços') || ' a pedido do cliente - ' "
               "|| COALESCE(o.CHURN_REASON, 'motivo não indicado') END"
               f" || ' | canal: ' || {CHANNEL_NAME}"
               " || CASE WHEN o.NEEDS_VISIT THEN ' | instalação por técnico'"
               " WHEN o.HAS_EQUIPMENT AND o.SALES_CHANNEL IN (2, 3) THEN ' | equipamento enviado por CTT Expresso'"
               " WHEN o.HAS_EQUIPMENT THEN ' | equipamento entregue na venda' ELSE '' END")
SERVICE_ORDER_DESCR = ("CASE so.ORDER_TYPE WHEN 'ADESAO' THEN 'Ativação dos serviços' WHEN 'ALTERACAO' THEN 'Alteração dos serviços' "
                       "WHEN 'ADICAO' THEN 'Ativação de serviço adicional' ELSE 'Desativação dos serviços' END"
                       " || ' da encomenda ' || o.ORDER_REF || IFF(so.NEEDS_VISIT, ' (com instalação técnica no local)', '')")
ITEM_STATUS = "IFF(i.IS_OPEN, 'Em curso', 'Concluído')"


def specs() -> list:
    s: list = [PRELUDE]
    # --- product actions and what each offering allows ----------------------------------------------
    s.append(Link("PRODUCT_ACTION_TYPE", vals(["K", "NAME"], ACTIONS),
                  {"PRODUCT_ACTION_TYPE_ID": sid("PRODUCT_ACTION_TYPE", "v.K"), "NAME": "v.NAME"},
                  label="product action types"))
    offer_actions = {"PRODUCT_OFFERING_ID": sid("OFFER_SPEC", "o.OFFER_N"), "PRODUCT_ACTION_TYPE_ID": sid("PRODUCT_ACTION_TYPE", "v.K"),
                     "VALID_FOR_START_DATE_TIME": "o.LAUNCH_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "o.WITHDRAW_DATE::TIMESTAMP_NTZ"}
    s.append(Link(
        "ALLOWED_PRODUCT_ACTION", OFFER_ACTIONS, dict(offer_actions, ALLOWED_PRODUCT_ACTION_ID=offer_action("o.OFFER_N", "v.K")),
        where=f"NOT {IS_MIGRATION}",
        label="allowed actions per offering (add-on packs cannot be modified; bundles can stay unchanged)"))
    s.append(Entity(
        "PRODUCT_OFFERING_SPECIFICATION_MIGRATION", OFFER_ACTIONS, offer_action("o.OFFER_N", "v.K"),
        dict(offer_actions, **{"PRODUCT_OFFERING_SPECIFICATION_MIGRATION.PRODUCT_OFFERING_SPECIFICATION_ID": sid("OFFER_SPEC", "o.OFFER_N")}),
        where=IS_MIGRATION, label="migrations: the change action of the offerings customers moved from"))
    s.append(Link(
        "ALLOWED_PRODUCT_ACTION", COMPONENT_ACTIONS,
        {"ALLOWED_PRODUCT_ACTION_ID": component_action("c.COMP_N", "v.K"),
         "PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", "c.COMP_N"), "PRODUCT_ACTION_TYPE_ID": sid("PRODUCT_ACTION_TYPE", "v.K"),
         "VALID_FOR_START_DATE_TIME": "d.FIRST_LAUNCH::TIMESTAMP_NTZ"},
        label="allowed actions per component product specification"))
    s.append(Link("ALLOWED_PRODUCT_ACTION_LIMITED_TO", CHANNEL_LIMITS,
                  {"ALLOWED_PRODUCT_ACTION_ID": offer_action("o.OFFER_N", "v.K"), "SALES_CHANNEL_ID": sid("SALES_CHANNEL", "v.CHANNEL")},
                  label="offering actions -> sales channels"))

    # --- customer product orders -------------------------------------------------------------------
    s.append(Entity(
        "CUSTOMER_PRODUCT_ORDER", ORDERS, sid("ORDER", "o.ORDER_N"),
        {"ROOT_ENTITY.ID": "o.ORDER_REF", "ROOT_ENTITY.NAME": ORDER_NAME, "ROOT_ENTITY.DESCRIPTION": ORDER_DESCR,
         "TYPE": ORDER_TYPE, "STATUS": "IFF(o.IS_OPEN, 'Em curso', 'Concluída')", "ASSIGNED_PRIORITY": "o.PRIORITY",
         # No order or completion date in the physical model: the order is placed (and its prices hold)
         # from the order date until it completes; the requested date is what the customer asked for.
         "REQUESTED_START_DATE": "o.ORDER_DATE::TIMESTAMP_NTZ",
         "REQUESTED_COMPLETION_DATE": "o.REQUESTED_DATE::TIMESTAMP_NTZ", "DUE_DATE": "o.REQUESTED_DATE::TIMESTAMP_NTZ",
         "EXPECTED_COMPLETION_DATE": "o.COMPLETED_DATE::TIMESTAMP_NTZ",
         "PRODUCT_ORDER.VALID_FOR_START_DATE_TIME": "o.ORDER_DATE::TIMESTAMP_NTZ",
         "PRODUCT_ORDER.VALID_FOR_END_DATE_TIME": "IFF(o.IS_OPEN, NULL, DATEADD(hour, 18, o.COMPLETED_DATE::TIMESTAMP_NTZ))",
         "AGREEMENT_ID": f"IFF(o.HAS_AGREEMENT, {sid('AGREEMENT', 'o.SUB_N')}, NULL)",
         "SALES_CHANNEL_ID": sid("SALES_CHANNEL", "o.SALES_CHANNEL"),
         # The lead the order came from (sales.py): a new customer's first order, an order
         # after a campaign response, or the orders of a deal that began as an inbound request.
         "SALES_LEAD_ID": f"IFF(o.LEAD_N IS NULL, NULL, {sid('LEAD', 'o.LEAD_N')})",
         # Corporates order against their own purchase orders (ERP style), public bodies against
         # a numbered requisition (requisição) of the year.
         "PURCHASE_ORDER_NUMBER": "CASE o.CUST_TYPE WHEN 'CORP' THEN '45' || LPAD(MOD(o.ORDER_N * 7919, 100000000)::VARCHAR, 8, '0') "
                                  "WHEN 'PUB' THEN 'Requisição ' || (1 + MOD(o.ORDER_N * 37, 1200)) || '/' || YEAR(o.ORDER_DATE) END",
         # Order confirmations go by e-mail, or by SMS to the contact's phone when there is no e-mail.
         "CONTACT_MEDIUM_ID": f"IFF(o.HAS_EMAIL, {sid('EMAIL', 'o.CONTACT_PERSON_N')}, {sid('PHONE', 'o.CONTACT_PERSON_N')})"},
        label="customer product orders"))
    s.append(Link("PARTY_ROLE_INVOLVED_IN_CUSTOMER_PRODUCT_ORDER", ORDERS,
                  {"CUSTOMER_PRODUCT_ORDER_ID": sid("ORDER", "o.ORDER_N"), "PARTY_ROLE2_ID": sid("CUSTOMER", "o.CUST_N")},
                  label="order -> customer"))
    s.append(Link("CUSTOMER_PRODUCT_ORDER_IS_CHARGED_TO", CHARGES,
                  {"CUSTOMER_PRODUCT_ORDER_ID": sid("ORDER", "b.ORDER_N"), "CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "b.ACCOUNT_N")},
                  label="order -> billing accounts charged"))
    s.append(Link("PRODUCT_ORDER_RELATIONSHIP", FOLLOW_UPS,
                  {"PRODUCT_ORDER_RELATIONSHIP_ID": sid("ORDER_REL", "r.ORDER_N"), "ID": "'REL-' || r.ORDER_REF", "TYPE": "'Sucede a'",
                   "PRODUCT_ORDER_ID": sid("ORDER", "r.ORDER_N"), "PRODUCT_ORDER2_ID": sid("ORDER", "r.PRIOR_ORDER_N")},
                  label="plan change / extra SIM -> sign-up order"))
    s.append(Entity(
        "CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM", OFFER_ITEMS, sid("OFFER_ORDER_ITEM", "i.OFFER_ITEM_N"),
        {"CUSTOMER_PRODUCT_ORDER_ID": sid("ORDER", "i.ORDER_N"), "PRODUCT_ORDER_ID": sid("ORDER", "i.ORDER_N"),
         "CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM.PRODUCT_OFFERING_INSTANCE_ID": sid("OFFER_INSTANCE", "i.SUB_N"),
         "PRODUCT_OFFERING_ORDER_ITEM.PRODUCT_OFFERING_INSTANCE_ID": sid("OFFER_INSTANCE", "i.SUB_N"),
         "PRODUCT_OFFERING_SPECIFICATION_ID": sid("OFFER_SPEC", "i.OFFER_N"),
         "CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM.ALLOWED_PRODUCT_ACTION_ID": offer_action("i.OFFER_N", "i.ACTION_K"),
         "PRODUCT_OFFERING_ORDER_ITEM.ALLOWED_PRODUCT_ACTION_ID": offer_action("i.OFFER_N", "i.ACTION_K"),
         "STATUS": ITEM_STATUS},
        label="offering order items (one per subscription in the order)"))
    s.append(Link("CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM_DELIVERED_TO", OFFER_ITEMS,
                  {"CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM_ID": sid("OFFER_ORDER_ITEM", "i.OFFER_ITEM_N"), "PLACE_ID": sid("ADDRESS", "i.CUST_N")},
                  where="i.ORDER_TYPE IN ('ADESAO', 'ADICAO')", label="new services -> installation / delivery address"))
    # Each line is sold under SnowTelco's sales specification of its component (catalog_links.py);
    # an order that signs a contract with a minimum term commits every line to its clause (W5's
    # interactions_links.py: one commitment clause per contract, n = the contract's local number).
    s.append(Entity(
        "CUSTOMER_PRODUCT_ORDER_ITEM", f"{ITEMS} JOIN {W}.L_ORDERS_ORDER o ON o.ORDER_N = i.ORDER_N", sid("ORDER_ITEM", "i.ORDER_ITEM_N"),
        {"CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM_ID": sid("OFFER_ORDER_ITEM", "i.OFFER_ITEM_N"),
         "PRODUCT2_ID": sid("PRODUCT", "i.LINE_SEQ"), "PRODUCT_ID": sid("PRODUCT", "i.LINE_SEQ"),
         "PRODUCT_SPECIFICATION2_ID": sid("PRODUCT_SPEC", "i.COMP_N"), "PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", "i.COMP_N"),
         "PRODUCT_OFFERING2_ID": sid("OFFER_SPEC", "i.ITEM_OFFERING_N"),
         "ALLOWED_PRODUCT_ACTION2_ID": component_action("i.COMP_N", "i.ACTION_K"),
         "ALLOWED_PRODUCT_ACTION_ID": component_action("i.COMP_N", "i.ACTION_K"),
         "SALES_PRODUCT_SPECIFICATION_ID": sales_spec(13, "i.COMP_N"),
         # an ADSL line is provided, and ceased, on the access SnowTelco buys from MEO (02_world_99e)
         "PURCHASE_PRODUCT_SPECIFICATION_ID": f"IFF(i.COMP_N = {DSL_COMP_N}, {MEO_PURCHASE_SPEC}, NULL)",
         "PURCHASE_PRODUCT_OFFERING_ID": f"IFF(i.COMP_N = {DSL_COMP_N}, {MEO_PURCHASE_OFFERING}, NULL)",
         "COMMITMENT_TERM_OR_CONDITION2_ID": f"IFF(o.HAS_AGREEMENT, {commitment_clause('o.SUB_N')}, NULL)",
         "STATUS": ITEM_STATUS},
        label="product order items (one per line)"))

    # --- service orders: the order decomposed into the customer-facing services ---------------------
    s.append(Entity(
        "SERVICE_ORDER", SERVICE_ORDERS, sid("SERVICE_ORDER", "so.SERVICE_ORDER_N"),
        {"BUSINESS_INTERACTION.ID": "'OS-' || YEAR(o.ORDER_DATE) || '-' || LPAD(so.SERVICE_ORDER_N::VARCHAR, 9, '0')",
         "START_DATE": "so.START_TS", "END_DATE": "IFF(o.IS_OPEN, NULL, so.END_TS)",
         "BUSINESS_INTERACTION.STATUS": "IFF(o.IS_OPEN, 'Em curso', 'Concluída')",
         "BUSINESS_INTERACTION.DESCRIPTION": SERVICE_ORDER_DESCR},
        label="service orders"))
    s.append(Entity(
        "SERVICE_ORDER_ITEM", ITEMS, sid("SERVICE_ORDER_ITEM", "i.ORDER_ITEM_N"),
        {"ACTION": action_name("i.ACTION_K"), "QUANTITY": "'1'",
         "BUSINESS_INTERACTION_ID": sid("SERVICE_ORDER", "i.ORDER_N"),
         "SERVICE_ID": sid("CFS", "i.LINE_SEQ"), "SERVICE_SPECIFICATION_ID": sid("CFS_SPEC", "i.CFS_SPEC_N")},
        label="service order items (one customer-facing service per line)"))
    s.append(Link("SERVICE_ORDER_COMPRISED_OF", ITEMS,
                  {"SERVICE_ORDER_ID": sid("SERVICE_ORDER", "i.ORDER_N"), "SERVICE_ORDER_ITEM_ID": sid("SERVICE_ORDER_ITEM", "i.ORDER_ITEM_N")},
                  label="service order -> items"))
    s.append(Link("CUST_PROD_ORDER_ITEM_REFERENCES_SERVICE_O_ITEM", ITEMS,
                  {"CUSTOMER_PRODUCT_ORDER_ITEM_ID": sid("ORDER_ITEM", "i.ORDER_ITEM_N"),
                   "SERVICE_ORDER_ITEM_ID": sid("SERVICE_ORDER_ITEM", "i.ORDER_ITEM_N")},
                  label="product order item -> service order item"))

    # --- abandoned online carts -------------------------------------------------------------------------
    s.append(Entity(
        "SHOPPING_CART", CARTS, sid("CART", "c.CART_N"),
        {"ROOT_ENTITY.ID": "'CAR-' || YEAR(c.CART_DATE) || '-' || LPAD(c.CART_N::VARCHAR, 9, '0')",
         "ROOT_ENTITY.NAME": "'Carrinho online - ' || c.OFFER_NAME",
         "ROOT_ENTITY.DESCRIPTION": "'Carrinho criado na loja online após a campanha ' || c.CAMPAIGN_NAME || ' (' || c.CAMPAIGN_TYPE || '); '"
                                    " || IFF(c.EXPIRED, 'expirou ao fim de 30 dias sem encomenda', 'reserva em vigor, sem encomenda')",
         "TYPE": "'Carrinho de compras online'", "STATUS": "IFF(c.EXPIRED, 'Abandonado', 'Ativo')",
         "PRODUCT_ORDER.VALID_FOR_START_DATE_TIME": "c.CART_DATE::TIMESTAMP_NTZ",
         "PRODUCT_ORDER.VALID_FOR_END_DATE_TIME": "c.EXPIRES_DATE::TIMESTAMP_NTZ"},
        label="abandoned online carts"))
    s.append(Link("PARTY_ROLE_INVOLVED_IN_SHOPPING_CART", CARTS,
                  {"SHOPPING_CART_ID": sid("CART", "c.CART_N"), "PARTY_ROLE_ID": sid("CUSTOMER", "c.CUST_N")},
                  label="cart -> customer"))
    s.append(Entity(
        "SHOPPING_CART_OFFERING_ITEM", CARTS, sid("CART_OFFER_ITEM", "c.CART_N"),
        {"SHOPPING_CART_ID": sid("CART", "c.CART_N"), "PRODUCT_ORDER_ID": sid("CART", "c.CART_N"),
         "ALLOWED_PRODUCT_ACTION_ID": offer_action("c.OFFER_N", "1"), "STATUS": "IFF(c.EXPIRED, 'Abandonado', 'Ativo')"},
        label="cart offering items (the campaign offer)"))
    s.append(Entity(
        "SHOPPING_CART_ITEM", CART_ITEMS, sid("CART_ITEM", "i.CART_N * 100 + i.K"),
        {"SHOPPING_CART_OFFERING_ITEM_ID": sid("CART_OFFER_ITEM", "i.CART_N"),
         "PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", "i.COMP_N"),
         "PRODUCT_OFFERING2_ID": sid("OFFER_SPEC", "IFF(i.IS_BUNDLE, 500 + i.COMP_N, i.OFFER_N)"),
         "ALLOWED_PRODUCT_ACTION_ID": component_action("i.COMP_N", "1"), "STATUS": "IFF(i.EXPIRED, 'Abandonado', 'Ativo')"},
        label="cart items (one per component of the offer)"))
    return s
