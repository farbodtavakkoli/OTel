"""SID load module (data release V5): wholesale and partners (02_world_99e_wholesale).

- MEO's wholesale broadband access offer (product and offering specifications, prices, allowed
  actions, the access contract) and one business partner product order to MEO per ADSL activation
  and cessation, with its offering and product items, the end customer and SnowTelco as buyer, the
  installation address, MEO's appointments and the charge to MEO's partner account;
- the reconciliation of every roaming and interconnect settlement with the partner's own figures:
  items compared, discrepancies, the partners' notices, correcting notes with the correcting rate;
- late-payment interest notes on partner settlements paid late (penalty charges; B2B only);
- the service level agreements with Atalaia Contact, the field contractors and CTT Expresso;
- each business partner account's settlement contact (e-mail and, for the Portuguese fictional
  partners, a postal address);
- SnowTelco's signalling point codes and the partner points they link to;
- the content suppliers, the content SnowTelco buys, and the fulfilled specifications it realises.
"""
from __future__ import annotations

from sidload import Entity, Link

from .catalog import vals
from .ids import W, q, register, sid

register("wholesale", {
    "WHS_ORDER": 90,         # BP product orders n; offering items 1e12; product items 2e12; the MEO access contract 3e12 + 1;
                             # allowed actions 4e12 + k (MEO's offering) and 4e12 + 10 + k (its product specification)
    "WHS_APPOINTMENT": 91,   # appointments n = MEO_ORDER_N; their calendar events 1e12
    "WHS_RECON": 92,         # reconciliations n = SETTLEMENT_N; items 1e12 + SETTLEMENT_N * 10 + k; discrepancies 2e12 + LINE_N;
                             # partner notices: communications 3e12 + LINE_N, notice items 4e12 + LINE_N
    "WHS_NOTE": 93,          # notes n (interest: SETTLEMENT_N; correcting: 1e6 + LINE_N); roles 1e12; characteristics 2e12;
                             # lines 3e12; payments 4e12; rate specs 5e12 + k; characteristic uses 6e12
    "WHS_SLA": 94,           # partner SLAs n = ORG_N; clauses 1e12 + ORG_N * 100 + k; SLA specifications 2e12 + k
    "WHS_CONTACT": 95,       # account contacts n = ORG_N; e-mails 1e12; postal contacts 2e12; addresses 3e12; address roles 4e12
    "WHS_SIGNAL": 96,        # point codes n = PC_N; address specifications 1e12 + k; signalling links 2e12 + LINK_N
    "WHS_CONTENT": 97,       # content suppliers n = SUPPLY_K; names 1e12 (+100 legal); supplier roles 2e12; purchase specs 3e12;
                             # the content supplier role specification 4e12 + 1
})


def at(k: int, n: str) -> str:
    """Local number n in block k (k * 10^12 + n)."""
    return f"{k * 10 ** 12} + {n}"


def action(k: str, on_spec: bool = False) -> str:
    """Allowed action k (1 provide, 2 change, 3 cease) on MEO's offering, or on its product specification.
    In this module's own code: ALLOWED_ACTION's live numbers (orders.py, up to 10000 + COMP_N * 10 + k)
    run past the 7,900 block."""
    return sid("WHS_ORDER", at(4, f"{10 if on_spec else 0} + {k}"))


# Base-code rows of this module (data release V5 block 7,900-7,999 for agent W9).
MEO_SPEC, MEO_OFFER = "7901", "7901"           # PRODUCT_SPEC and OFFER_SPEC of MEO's wholesale access
CONTENT_SPEC = "7910 + c.SUPPLY_K"             # PRODUCT_SPEC of each content product bought
INTEREST_SPEC, ADJUST_SPEC = "7901", "7902"    # SETTLEMENT_SPEC of the interest and correcting notes
# W1 (catalog_links): MEO's wholesale access as SnowTelco's purchase specification and offering, and
# SnowTelco's fulfilled sales specification of each product specification (161 / 13e6 + local n).
W1_PURCHASE_SPEC = f"{W}.SYN_ID(161, 1000000000001)"
W1_PURCHASE_OFFER = f"{W}.SYN_ID(161, 4000000000001)"


def w1_fulfilled(comp_n: str) -> str:
    return f"{W}.SYN_ID(161, 13000000 + {comp_n})"


# W5 (interactions_links): SnowTelco as buyer, the party behind every order to MEO.
BUYER = f"{W}.SYN_ID(283, 1)"
MEO = "2"   # W_EXT_ORG.ORG_N of MEO
ISO = "'YYYY-MM-DD\"T\"HH24:MI:SS'"


def eur(expr: str) -> str:
    return f"TO_VARCHAR(({expr})::NUMBER(18, 2), 'FM999999990.00')"


def vol(expr: str) -> str:
    return f"REGEXP_REPLACE(TO_VARCHAR(({expr})::NUMBER(18, 3)), '[.]?0+$', '')"


PRELUDE = f"""
-- Wholesale orders to MEO, with the texts their SID rows need.
CREATE OR REPLACE TABLE {W}.L_WHOLESALE_ORDER AS
SELECT m.*, IFF(m.ORDER_KIND = 'FORNECIMENTO', 1, 3) AS ACTION_K,
       'ENC-' || YEAR(o.ORDER_DATE) || '-' || LPAD(o.ORDER_N::VARCHAR, 9, '0') AS RETAIL_REF,
       IFF(m.ORDER_KIND = 'FORNECIMENTO', 'Fornecimento de acesso grossista ADSL', 'Cessação de acesso grossista ADSL') AS ORDER_NAME,
       'Pedido à MEO (ref. ' || m.MEO_REF || ') - '
         || IFF(m.ORDER_KIND = 'FORNECIMENTO',
                'adesão ' || 'ENC-' || YEAR(o.ORDER_DATE) || '-' || LPAD(o.ORDER_N::VARCHAR, 9, '0') || ': acesso pronto a '
                  || TO_VARCHAR(m.COMMITTED_DATE, 'YYYY-MM-DD') || IFF(m.NEEDS_VISIT, ', com visita de técnico da MEO', ', ativado na central')
                  || ' | mensalidade ' || {eur("m.MONTHLY_EUR")} || ' EUR, fornecimento ' || {eur("m.ONE_OFF_EUR")} || ' EUR',
                m.REASON || COALESCE(' (encomenda ' || 'ENC-' || YEAR(o.ORDER_DATE) || '-' || LPAD(o.ORDER_N::VARCHAR, 9, '0') || ')', '')
                  || ': acesso desativado a ' || TO_VARCHAR(m.EFFECTIVE_DATE, 'YYYY-MM-DD')) AS DESCRIPTION
FROM {W}.W_MEO_ORDER m LEFT JOIN {W}.W_ORDER o ON o.ORDER_N = m.RETAIL_ORDER_N;
-- Reconciliations, items and discrepancies, with the partner's name and the correcting notes.
CREATE OR REPLACE TABLE {W}.L_WHOLESALE_RECON AS
SELECT r.*, e.NAME AS PARTNER_NAME, (r.RECEIVABLE_EUR - r.PAYABLE_EUR) AS NET_EUR,
       IFF(r.KIND = 'ROAMING', 'roaming', 'interligação') AS KIND_PT,
       r.PAID_DATE IS NOT NULL AND ROUND(r.RECEIVABLE_EUR - r.PAYABLE_EUR, 2) <> 0 AS HAS_PAYMENT
FROM {W}.W_SETTLEMENT_RECON r JOIN {W}.W_EXT_ORG e ON e.ORG_N = r.ORG_N;
CREATE OR REPLACE TABLE {W}.L_WHOLESALE_DISC AS
SELECT d.*, e.NAME AS PARTNER_NAME, r.SETTLEMENT_NUMBER, r.HAS_PAYMENT, a.NUMBER AS ADJ_NUMBER, a.AMOUNT_EUR AS ADJ_EUR,
       CASE WHEN d.RESOLVED_DATE IS NULL AND d.IS_WITHHELD THEN 'Em análise com o parceiro; pagamento da liquidação suspenso até à conclusão'
            WHEN d.RESOLVED_DATE IS NULL THEN 'Em análise com o parceiro'
            WHEN d.PARTNER_RIGHT THEN 'Valores do parceiro confirmados: '
                 || COALESCE('corrigido na nota de acerto ' || a.NUMBER || ' de ' || {eur("-a.AMOUNT_EUR")} || ' EUR', 'nota de acerto a emitir')
            WHEN d.KIND = 'ROAMING' AND d.DIRECTION = 'A_RECEBER' THEN 'Registos TAP corrigidos e reapresentados ao parceiro; aceites na faturação do mês'
            WHEN d.KIND = 'ROAMING' THEN 'Ficheiro RAP enviado ao parceiro; registos anulados e fatura do parceiro corrigida'
            WHEN d.DIRECTION = 'A_RECEBER' THEN 'Enviados ao parceiro os CDR do comutador da SnowTelco; o parceiro aceitou os minutos faturados'
            ELSE 'O parceiro corrigiu o extrato para os minutos medidos pela SnowTelco' END AS ACTION_TAKEN
FROM {W}.W_SETTLEMENT_DISCREPANCY d
JOIN {W}.W_EXT_ORG e ON e.ORG_N = d.ORG_N
JOIN {W}.L_WHOLESALE_RECON r ON r.SETTLEMENT_N = d.SETTLEMENT_N
LEFT JOIN {W}.W_RECON_ADJUSTMENT a ON a.LINE_N = d.LINE_N;
-- Interest notes (n = the late settlement) and correcting notes (1e6 + the disputed line), in one numbering.
CREATE OR REPLACE TABLE {W}.L_WHOLESALE_NOTE AS
SELECT i.SETTLEMENT_N AS NOTE_N, 'JUROS' AS KIND, {INTEREST_SPEC} AS SPEC_N, i.ORG_N, i.SETTLEMENT_N, NULL::NUMBER AS LINE_N, i.MONTH_START,
       (IFF(i.CREDITOR = 'SNOWTELCO', 1, -1) * i.TOTAL_EUR)::NUMBER(18, 2) AS AMOUNT, i.ISSUE_DATE, i.NOTE_DUE_DATE AS DUE_DATE,
       i.NOTE_PAID_DATE AS PAID_DATE, i.NOTE_STATUS AS STATUS_CODE, i.NOTE_NUMBER AS NUMBER, i.SETTLEMENT_NUMBER AS ORIG_NUMBER, e.NAME AS PARTNER_NAME
FROM {W}.W_LATE_INTEREST i JOIN {W}.W_EXT_ORG e ON e.ORG_N = i.ORG_N
UNION ALL
SELECT 1000000 + a.LINE_N, 'ACERTO', {ADJUST_SPEC}, a.ORG_N, a.SETTLEMENT_N, a.LINE_N, a.MONTH_START, a.AMOUNT_EUR::NUMBER(18, 2), a.ISSUE_DATE,
       a.DUE_DATE, a.PAID_DATE, a.STATUS, a.NUMBER, r.SETTLEMENT_NUMBER, e.NAME
FROM {W}.W_RECON_ADJUSTMENT a JOIN {W}.W_EXT_ORG e ON e.ORG_N = a.ORG_N JOIN {W}.W_SETTLEMENT_RECON r ON r.SETTLEMENT_N = a.SETTLEMENT_N;
-- Note lines: interest and the EUR 40 recovery compensation (penalty charges), or the correction (a credit).
CREATE OR REPLACE TABLE {W}.L_WHOLESALE_NOTE_LINE AS
SELECT n.NOTE_N * 10 + k.K AS NL, n.NOTE_N, n.KIND, n.ISSUE_DATE, NULL::NUMBER AS LINE_N, NULL::NUMBER AS PARTNER_RATE_N,
       (IFF(i.CREDITOR = 'SNOWTELCO', 1, -1) * IFF(k.K = 1, i.INTEREST_EUR, i.COMPENSATION_EUR))::NUMBER(18, 2) AS QUANTITY,
       IFF(k.K = 1, i.RATE_K, 9) AS RATE_SPEC_K,
       IFF(k.K = 1, 'Juros de mora: ' || i.DAYS_LATE || ' dias de atraso a ' || TO_VARCHAR(i.RATE_PCT, 'FM90.00') || '% ao ano sobre '
                    || {eur("ABS(i.NET_EUR)")} || ' EUR (' || i.SETTLEMENT_NUMBER || ', vencida a ' || TO_VARCHAR(i.DUE_DATE, 'YYYY-MM-DD')
                    || ', paga a ' || TO_VARCHAR(i.PAID_DATE, 'YYYY-MM-DD') || ')',
           'Indemnização pelos custos de cobrança (Decreto-Lei 62/2013, art. 7.º) - ' || i.SETTLEMENT_NUMBER) AS DESCRIPTION
FROM {W}.L_WHOLESALE_NOTE n
JOIN {W}.W_LATE_INTEREST i ON i.SETTLEMENT_N = n.NOTE_N AND n.KIND = 'JUROS'
JOIN (SELECT 1 AS K UNION ALL SELECT 2) k ON k.K = 1 OR i.COMPENSATION_EUR > 0
UNION ALL
SELECT n.NOTE_N * 10 + 1, n.NOTE_N, n.KIND, n.ISSUE_DATE, d.LINE_N, pl.RATE_N, n.AMOUNT, NULL,
       'Acerto de reconciliação - ' || d.SETTLEMENT_NUMBER || ': ' || {vol("ABS(d.DIFF_VOLUME)")} || ' ' || d.UNIT || ' x '
         || REGEXP_REPLACE(TO_VARCHAR(d.RATE_EUR::NUMBER(12, 5)), '[.]?0+$', '') || ' EUR (' || d.CAUSE || ')'
FROM {W}.L_WHOLESALE_NOTE n
JOIN {W}.L_WHOLESALE_DISC d ON d.LINE_N = n.LINE_N AND n.KIND = 'ACERTO'
JOIN {W}.L_PARTNERS_LINE pl ON pl.LK = d.LINE_N;
-- Partner SLAs, with their clauses as one text.
CREATE OR REPLACE TABLE {W}.L_WHOLESALE_SLA_TERM AS
SELECT s.ORG_N, s.START_DATE, s.DOCUMENT_NUMBER, t.*,
       t.OBJECTIVE || IFF(t.TARGET IS NULL, '', ': ' || IFF(t.COMPARATOR = '>=', 'pelo menos ', 'no máximo ') || TO_VARCHAR(t.TARGET, 'FM990')
                                              || t.UNIT || ' por ' || LOWER(t.PERIOD))
         || COALESCE('. ' || t.CONSEQUENCE, '') AS TEXT
FROM {W}.W_PARTNER_SLA s JOIN {W}.W_PARTNER_SLA_TERM t ON t.ORG_KIND = s.ORG_KIND;
CREATE OR REPLACE TABLE {W}.L_WHOLESALE_SLA AS
SELECT s.*, DECODE(s.ORG_KIND, 'CONTACT_CENTER', 1, 'INSTALADOR', 2, 3) AS SPEC_K,
       s.SERVICE || ': ' || LISTAGG(t.NAME || IFF(t.TARGET IS NULL, '', ' ' || IFF(t.COMPARATOR = '>=', '>= ', '<= ') || TO_VARCHAR(t.TARGET, 'FM990') || t.UNIT), '; ')
                              WITHIN GROUP (ORDER BY t.K) AS INTENT
FROM {W}.W_PARTNER_SLA s JOIN {W}.W_PARTNER_SLA_TERM t ON t.ORG_KIND = s.ORG_KIND
GROUP BY ALL;
-- Signalling points, with their owner and the points each links to.
CREATE OR REPLACE TABLE {W}.L_WHOLESALE_PC AS
WITH n AS (
  SELECT x.PC_N, LISTAGG(b.NODE, ', ') WITHIN GROUP (ORDER BY b.PC_N) AS LINKED
  FROM (SELECT FROM_PC AS PC_N, TO_PC AS OTHER FROM {W}.W_POINT_CODE_LINK UNION ALL SELECT TO_PC, FROM_PC FROM {W}.W_POINT_CODE_LINK) x
  JOIN {W}.W_POINT_CODE b ON b.PC_N = x.OTHER
  GROUP BY 1
)
SELECT p.*, IFF(p.OWNER_KEY = 'SNOWTELCO', 'SnowTelco', e.NAME) AS OWNER_NAME, n.LINKED
FROM {W}.W_POINT_CODE p
LEFT JOIN {W}.W_EXT_ORG e ON e.REF_KEY = p.OWNER_KEY AND e.ORG_KIND = 'OPERADOR_NACIONAL'
LEFT JOIN n ON n.PC_N = p.PC_N;
-- Content supplies with the component each realises.
CREATE OR REPLACE TABLE {W}.L_WHOLESALE_CONTENT AS
SELECT c.*, cn.COMP_N, cn.NAME AS COMPONENT_NAME,
       IFF(c.LEGAL_NAME LIKE '%S.A.', 'Sociedade anónima', 'Entidade estrangeira') AS ORG_TYPE
FROM {W}.W_CONTENT_SUPPLY c JOIN {W}.L_COMPONENT_N cn ON cn.COMPONENT = c.COMPONENT;
"""

ORDERS = f"{W}.L_WHOLESALE_ORDER o"
PROVIDES = "o.ORDER_KIND = 'FORNECIMENTO'"
RECONS = f"{W}.L_WHOLESALE_RECON r"
DISCS = f"{W}.L_WHOLESALE_DISC d"
NOTES = f"{W}.L_WHOLESALE_NOTE n"
NOTE_LINES = f"{W}.L_WHOLESALE_NOTE_LINE l"
CONTACTS = f"{W}.W_PARTNER_CONTACT c"
CONTENT = f"{W}.L_WHOLESALE_CONTENT c"
STATUS_PT = "CASE n.STATUS_CODE WHEN 'LIQUIDADO' THEN 'Liquidado' WHEN 'EM_ATRASO' THEN 'Em atraso' ELSE 'Faturado' END"
ACCESS_SINCE = f"(SELECT MIN(VALID_FROM) FROM {W}.W_MEO_OFFER_PRICE)"
# The partner's role on its account: suppliers (contractors, the contact centre) or partners (operators, dealers).
PARTNER_ROLE = (f"IFF(c.ORG_KIND IN ('INSTALADOR', 'CONTACT_CENTER'), {sid('SUPPLIER_ROLE', 'c.ORG_N')}, "
                f"{sid('PARTNER_ROLE', 'c.ORG_N')})")

NOTE_SPECS = [  # n, name, type, description
    (int(INTEREST_SPEC), "Nota de débito de juros de mora", "Juros de mora",
     "Juros de mora à taxa supletiva das transações comerciais (BCE + 8 p.p., Decreto-Lei 62/2013 e Portaria 277/2013) e "
     "indemnização de 40 EUR pelos custos de cobrança, sobre liquidações pagas depois do vencimento; paga a 30 dias"),
    (int(ADJUST_SPEC), "Nota de acerto de reconciliação", "Acerto de reconciliação",
     "Correção de uma liquidação de roaming ou de interligação quando a reconciliação confirma os valores do parceiro; paga a 30 dias"),
]
SLA_SPECS = [  # k, partner kind, name, description
    (1, "CONTACT_CENTER", "Acordo de nível de serviço de contact center", "Atendimento telefónico: chamadas atendidas em 60 segundos e abandonadas, por ano civil"),
    (2, "INSTALADOR", "Acordo de nível de serviço de serviços técnicos", "Prazos de instalação e reparação e sucesso à primeira visita, por trimestre civil"),
    (3, "LOGISTICA", "Acordo de nível de serviço de entregas", "Entregas no prazo, por mês civil"),
]


def specs() -> list:
    s: list = [PRELUDE]
    s += meo_catalogue()
    s += meo_orders()
    s += reconciliations()
    s += notes()
    s += partner_slas()
    s += partner_contacts()
    s += point_codes()
    s += content_suppliers()
    return s


# --- MEO's wholesale access: product, offering, prices, actions and the access contract ------------
def meo_catalogue() -> list:
    s: list = []
    since = f"{ACCESS_SINCE}::TIMESTAMP_NTZ"
    s.append(Entity(
        "ATOMIC_PRODUCT_SPECIFICATION", "(SELECT 1 AS N) x", sid("PRODUCT_SPEC", MEO_SPEC),
        {"BRAND": "'MEO'", "STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": since,
         "ROOT_ENTITY.ID": "'GROS-MEO-ADSL'", "ROOT_ENTITY.NAME": "'Acesso grossista ADSL da MEO (até 30 Mbit/s)'",
         "ROOT_ENTITY.DESCRIPTION": "'Acesso em banda larga sobre o lacete de cobre da MEO, entregue no ponto de agregação da SnowTelco'"},
        label="MEO's wholesale ADSL access (product specification SnowTelco buys)"))
    s.append(Entity(
        "ATOMIC_PRODUCT_OFFERING_SPECIFICATION", "(SELECT 1 AS N) x", sid("OFFER_SPEC", MEO_OFFER),
        {"PRODUCT_SPECIFICATION2_ID": sid("PRODUCT_SPEC", MEO_SPEC), "IS_SELLABLE_STAND_ALONE": "TRUE", "IS_PROMOTION": "FALSE",
         "STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": since, "PARTY_ROLE_ID": sid("PARTNER_ROLE", MEO),
         "ROOT_ENTITY.ID": "'OF-GROS-MEO-ADSL'", "ROOT_ENTITY.NAME": "'Oferta grossista de acesso em banda larga da MEO'",
         "ROOT_ENTITY.DESCRIPTION": "'Oferta da MEO a operadores: acesso ADSL sobre o cobre da MEO; fornecimento em até 5 dias úteis, "
                                    "ou 10 com visita de técnico, e desativação no último dia de serviço'"},
        label="MEO's wholesale broadband access offering"))
    prices = f"{W}.W_MEO_OFFER_PRICE p"
    price = {"PRICE": "p.PRICE_EUR", "PRICE_CURRENCY": "'EUR'", "DERIVATION_FORMULA": "'Preço sem IVA, por acesso'",
             "NAME": "p.NAME", "DESCRIPTION": "'Oferta grossista de acesso em banda larga da MEO'", "ID": "'PR-GROS-MEO-' || p.CODE",
             "VALID_FOR_START_DATE_TIME": "p.VALID_FROM::TIMESTAMP_NTZ"}
    s.append(Entity("RECURRING_PROD_OFFER_PRICE_CHARGE", prices, sid("OFFER_PRICE", "7900 + p.PRICE_K"),
                    dict(price, PERIOD="'Mensal'", APPLICATION_DURATION="'Enquanto o acesso estiver ativo'"),
                    where="p.KIND = 'RECORRENTE'", label="MEO's monthly fee per access"))
    s.append(Entity("CUSTOMER.ONE_TIME_PROD_OFFER_PRICE_CHARGE", prices, sid("OFFER_PRICE", "7900 + p.PRICE_K"), price,
                    where="p.KIND = 'PONTUAL'", label="MEO's provide fees (with and without a visit)"))
    s.append(Link("PRODUCT_OFFERING_SPECIFICATION_VALUED_BY", prices,
                  {"PRODUCT_OFFERING_PRICE_ID": sid("OFFER_PRICE", "7900 + p.PRICE_K"), "PRODUCT_OFFERING_ID": sid("OFFER_SPEC", MEO_OFFER)},
                  label="MEO offering -> its prices"))
    actions = vals(["K"], [(1,), (2,), (3,)])
    s.append(Link("ALLOWED_PRODUCT_ACTION", actions,
                  {"ALLOWED_PRODUCT_ACTION_ID": action("v.K"), "PRODUCT_OFFERING_ID": sid("OFFER_SPEC", MEO_OFFER),
                   "PRODUCT_ACTION_TYPE_ID": sid("PRODUCT_ACTION_TYPE", "v.K"), "VALID_FOR_START_DATE_TIME": since},
                  label="actions allowed on MEO's offering (provide, change, cease)"))
    s.append(Link("ALLOWED_PRODUCT_ACTION", actions,
                  {"ALLOWED_PRODUCT_ACTION_ID": action("v.K", True), "PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", MEO_SPEC),
                   "PRODUCT_ACTION_TYPE_ID": sid("PRODUCT_ACTION_TYPE", "v.K"), "VALID_FOR_START_DATE_TIME": since},
                  label="actions allowed on MEO's access product specification"))
    contract = "'CAG-' || YEAR(x.D) || '/0002'"
    s.append(Entity(
        "FRAMEWORK_AGREEMENT", f"(SELECT {ACCESS_SINCE} AS D) x", sid("WHS_ORDER", at(3, "1")),
        {"DOCUMENT_NUMBER": contract, "AGREEMENT.STATUS": "'Em vigor'", "AGREEMENT.TYPE": "'Contrato de acesso grossista'",
         "STATEMENT_OF_INTENT": "'Acesso grossista ADSL da MEO para os clientes de cobre da SnowTelco: mensalidade de 12.90 EUR por acesso; "
                                "fornecimento 48.00 EUR com visita de técnico ou 22.00 EUR na central; desativação sem custo'",
         "AGREEMENT.VALID_FOR_START_DATE_TIME": "x.D::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.ID": contract, "BUSINESS_INTERACTION.START_DATE": "x.D::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.STATUS": "'Ativo'", "BUSINESS_INTERACTION.DESCRIPTION": "'Contrato de acesso grossista em banda larga com a MEO'",
         "ROOT_ENTITY.NAME": "'Contrato de acesso grossista em banda larga - MEO'",
         "ROOT_ENTITY.DESCRIPTION": "'Oferta grossista de acesso em banda larga da MEO (cobre)'"},
        label="SnowTelco's wholesale access contract with MEO"))
    for role, who in ((sid("PARTNER_AGR_ROLE", MEO), "MEO"), (sid("PARTNER_AGR_ROLE", "0"), "SnowTelco")):
        s.append(Link("AGREEMENT_INVOLVES", "(SELECT 1 AS N) x", {"AGREEMENT_ID": sid("WHS_ORDER", at(3, "1")), "AGREEMENT_ROLE_ID": role},
                      label=f"wholesale access contract -> {who}"))
    return s


# --- one business partner product order to MEO per ADSL activation and cessation -----------------
def meo_orders() -> list:
    s: list = []
    order = sid("WHS_ORDER", "o.MEO_ORDER_N")
    offer_item, item = sid("WHS_ORDER", at(1, "o.MEO_ORDER_N")), sid("WHS_ORDER", at(2, "o.MEO_ORDER_N"))
    status = "'Concluído'"
    s.append(Entity(
        "BUSINESS_PARTNER_PRODUCT_ORDER", ORDERS, order,
        {"ROOT_ENTITY.ID": "o.ORDER_REF", "ROOT_ENTITY.NAME": "o.ORDER_NAME", "ROOT_ENTITY.DESCRIPTION": "o.DESCRIPTION",
         "TYPE": "IFF(o.ACTION_K = 1, 'Fornecimento', 'Cessação')", "STATUS": "'Concluída'", "ASSIGNED_PRIORITY": "4",
         "REQUESTED_START_DATE": "o.SUBMITTED_TS", "REQUESTED_COMPLETION_DATE": "o.COMMITTED_DATE::TIMESTAMP_NTZ",
         "DUE_DATE": "o.COMMITTED_DATE::TIMESTAMP_NTZ", "EXPECTED_COMPLETION_DATE": "o.COMPLETED_TS",
         "PRODUCT_ORDER.VALID_FOR_START_DATE_TIME": "o.SUBMITTED_TS", "PRODUCT_ORDER.VALID_FOR_END_DATE_TIME": "o.COMPLETED_TS",
         "AGREEMENT_ID": sid("WHS_ORDER", at(3, "1"))},
        label="wholesale access orders to MEO (one per ADSL activation and cessation)"))
    s.append(Entity(
        "BUSINESS_PARTNER_PRODUCT_OFFERING_ORDER_ITEM", ORDERS, offer_item,
        {"BUSINESS_PARTNER_PRODUCT_ORDER_ID": order, "PRODUCT_ORDER_ID": order, "PRODUCT_ORDER_ITEM_ID": item,
         "PRODUCT_OFFERING_SPECIFICATION_ID": sid("OFFER_SPEC", MEO_OFFER),
         "BUSINESS_PARTNER_PRODUCT_OFFERING_ORDER_ITEM.ALLOWED_PRODUCT_ACTION_ID": action("o.ACTION_K"),
         "PRODUCT_OFFERING_ORDER_ITEM.ALLOWED_PRODUCT_ACTION_ID": action("o.ACTION_K"), "STATUS": status},
        label="offering order items (MEO's wholesale offering, provide or cease)"))
    s.append(Entity(
        "BUSINESS_PARTNER_PRODUCT_ORDER_ITEM", ORDERS, item,
        {"BUSINESS_PARTNER_PRODUCT_OFFERING_ORDER_ITEM_ID": offer_item,
         "PRODUCT_SPECIFICATION3_ID": sid("PRODUCT_SPEC", MEO_SPEC), "PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", MEO_SPEC),
         "PURCHASE_PRODUCT_SPECIFICATION_ID": W1_PURCHASE_SPEC, "PURCHASE_PRODUCT_OFFERING_ID": W1_PURCHASE_OFFER,
         "PRODUCT_OFFERING2_ID": sid("OFFER_SPEC", MEO_OFFER),
         # the customer's ADSL access the wholesale access carries (products.py: one product per line)
         "PRODUCT3_ID": sid("PRODUCT", "o.LINE_SEQ"), "PRODUCT_ID": sid("PRODUCT", "o.LINE_SEQ"),
         "B_PALLOWED_PRODUCT_ACTION_ID": action("o.ACTION_K", True),
         "ALLOWED_PRODUCT_ACTION_ID": action("o.ACTION_K", True), "STATUS": status},
        label="product order items (MEO's wholesale access for the customer's ADSL line)"))
    s.append(Link("BPP_ORDER_IS_CHARGED_TO", ORDERS, {"PARTY_ORDER_ID": order, "PARTY_ACCOUNT_ID": sid("BP_ACCOUNT", MEO)},
                  label="wholesale order -> MEO's partner account"))
    s.append(Link("BPP_ORDER_ITEM_DELIVERED_TO", ORDERS,
                  {"BUSINESS_PARTNER_PRODUCT_ORDER_ITEM_ID": item, "PLACE_ID": sid("ADDRESS", "o.CUST_N")},
                  where=PROVIDES, label="provided access -> the customer's installation address"))
    s.append(Link("BP_PRODUCT_OFFERING_ORDER_ITEM_DELIVERED_TO", ORDERS,
                  {"BUSINESS_PARTNER_PRODUCT_OFFERING_ORDER_ITEM_ID": offer_item, "PLACE_ID": sid("ADDRESS", "o.CUST_N")},
                  where=PROVIDES, label="provided offering item -> the customer's installation address"))
    for role, who in ((sid("CUSTOMER", "o.CUST_N"), "the end customer"), (BUYER, "SnowTelco as buyer (interactions_links)")):
        s.append(Link("PARTY_ROLE_INVOLVED_IN_BPP_ORDER_ITEM", ORDERS,
                      {"PARTY_ROLE3_ID": role, "BUSINESS_PARTNER_PRODUCT_ORDER_ITEM_ID": item}, label=f"order item -> {who}"))
        s.append(Link("PARTY_ROLE_INVOLVED_IN_BP_PRODUCT_OFFERING_ORDER_ITEM", ORDERS,
                      {"BUSINESS_PARTNER_PRODUCT_OFFERING_ORDER_ITEM_ID": offer_item, "PARTY_ROLE_ID": role},
                      label=f"offering order item -> {who}"))
    # MEO's technician visits: a calendar event for the slot and the appointment MEO books.
    visits = "o.NEEDS_VISIT"
    hm = "'HH24:MI'"
    s.append(Entity(
        "CALENDAR_EVENT", ORDERS, sid("WHS_APPOINTMENT", at(1, "o.MEO_ORDER_N")),
        {"CALENDAR_ENTRY.ID": "'AGM-' || o.MEO_REF", "SUMMARY": "'Instalação do acesso MEO'",
         "DESCRIPTION": f"'Técnico da MEO: ligação do par de cobre - janela ' || TO_VARCHAR(o.VISIT_FROM, {hm}) || '-' "
                        f"|| TO_VARCHAR(o.VISIT_TO, {hm}) || ' (' || o.ORDER_REF || ')'",
         "COMMENT": f"'Acesso ativado às ' || TO_VARCHAR(o.COMPLETED_TS, {hm})",
         "CALENDAR_ENTRY.STATUS": "'CONFIRMED'", "ACCESS_CLASSIFICATION": "'PRIVATE'", "IS_RVSP_REQUESTED": "FALSE",
         "CREATION_DATE": "o.SUBMITTED_TS", "LAST_MODIFIED_DATE": "o.COMPLETED_TS", "VERSION_NR": "'1'",
         "PRIORITY": "5", "RESOURCES": "'Técnico MEO'", "VALID_FOR_START_DATE_TIME": "o.VISIT_FROM", "VALID_FOR_END_DATE_TIME": "o.VISIT_TO",
         "PLACE_ID": sid("ADDRESS", "o.CUST_N"), "FREEBUSY_TYPE": "'BUSY'"},
        where=visits, label="MEO technician visit slots"))
    s.append(Link("APPOINTMENT", ORDERS,
                  {"APPOINTMENT_ID": sid("WHS_APPOINTMENT", "o.MEO_ORDER_N"), "ID": "'MEO-' || o.MEO_REF",
                   "AGREEMENT_ID": sid("WHS_ORDER", at(3, "1")), "CALENDAR_ENTRY_ID": sid("WHS_APPOINTMENT", at(1, "o.MEO_ORDER_N"))},
                  where=visits, label="appointments MEO books for its technician"))
    s.append(Link("BPP_ORDER_ITEM_REQUIRES_APPOINTMENT", ORDERS,
                  {"BUSINESS_PARTNER_PRODUCT_ORDER_ITEM_ID": item, "APPOINTMENT3_ID": sid("WHS_APPOINTMENT", "o.MEO_ORDER_N")},
                  where=visits, label="provide item -> MEO's appointment"))
    return s


# --- reconciliations of the roaming and interconnect settlements ------------------------------------
def reconciliations() -> list:
    s: list = []
    rid = sid("WHS_RECON", "r.SETTLEMENT_N")
    s.append(Link(
        "PARTY_REVENUE_SHARE_RECONCILIATION", RECONS,
        {"PARTY_REVENUE_SHARE_RECONCILIATION_ID": rid, "ID": "'RCN-' || r.SETTLEMENT_NUMBER",
         "DESCRIPTION": f"'Reconciliação de ' || r.KIND_PT || ' ' || TO_VARCHAR(r.MONTH_START, 'YYYY-MM') || ' com ' || r.PARTNER_NAME "
                        f"|| ': SnowTelco a receber ' || {eur('r.RECEIVABLE_EUR')} || ' EUR e a pagar ' || {eur('r.PAYABLE_EUR')} "
                        f"|| ' EUR; parceiro ' || {eur('r.PARTNER_RECEIVABLE_EUR')} || ' EUR e ' || {eur('r.PARTNER_PAYABLE_EUR')} || ' EUR. ' || r.OUTCOME",
         "RECONCILIATION_DATE": "r.RECON_DATE::TIMESTAMP_NTZ", "RECONCILIATION_DATE_COMPLETE": "r.COMPLETED_DATE::TIMESTAMP_NTZ",
         "STATUS": "r.STATUS"},
        label="reconciliation of each roaming and interconnect settlement with the partner's figures"))
    items = f"{RECONS} JOIN (SELECT 1 AS K UNION ALL SELECT 2 UNION ALL SELECT 3) k ON k.K < 3 OR r.HAS_PAYMENT"
    s.append(Link(
        "PARTY_REV_SHARE_RECONCILIATION_ITEM", items,
        {"PARTY_REV_SHARE_RECONCILIATION_ITEM_ID": sid("WHS_RECON", at(1, "r.SETTLEMENT_N * 10 + k.K")),
         "DESCRIPTION": f"CASE k.K WHEN 1 THEN IFF(r.KIND = 'ROAMING', 'Fatura e ficheiros RAP do parceiro', 'Extrato de minutos do parceiro') "
                        f"|| ' (' || r.PARTNER_NAME || '): a receber pela SnowTelco ' || {eur('r.PARTNER_RECEIVABLE_EUR')} "
                        f"|| ' EUR, a pagar pela SnowTelco ' || {eur('r.PARTNER_PAYABLE_EUR')} || ' EUR' "
                        f"WHEN 2 THEN 'Liquidação SnowTelco ' || r.SETTLEMENT_NUMBER || ': saldo líquido ' || {eur('r.NET_EUR')} || ' EUR' "
                        "ELSE 'Pagamento do saldo líquido a ' || TO_VARCHAR(r.PAID_DATE, 'YYYY-MM-DD') END",
         "PARTY_PAYMENT_ID": f"IFF(k.K = 3, {sid('PARTNER_PAYMENT', 'r.SETTLEMENT_N')}, NULL)",
         "PARTY_REVENUE_SHARE_RECONCILIATION_ID": rid},
        label="what each reconciliation compared: the partner's statement, SnowTelco's settlement, the payment"))
    disc = sid("WHS_RECON", at(2, "d.LINE_N"))
    s.append(Link(
        "PARTY_REV_SHARE_RECON_DISCREPANCY", DISCS,
        {"PARTY_REV_SHARE_RECON_DISCREPANCY_ID": disc, "ACTION_TAKEN": "d.ACTION_TAKEN", "AMOUNT": "ABS(d.DIFF_EUR)", "AMOUNT_CURRENCY": "'EUR'",
         "DATE_IDENTIFIED": "d.IDENTIFIED_DATE::TIMESTAMP_NTZ", "DATE_RESOLVED": "d.RESOLVED_DATE::TIMESTAMP_NTZ",
         "DESCRIPTION": f"d.CAUSE || ' - ' || d.SETTLEMENT_NUMBER || ': SnowTelco ' || {vol('d.VOLUME')} || ' ' || d.UNIT || ' (' "
                        f"|| {eur('d.AMOUNT_EUR')} || ' EUR), parceiro ' || {vol('d.PARTNER_VOLUME')} || ' ' || d.UNIT || ' (' "
                        f"|| {eur('d.PARTNER_AMOUNT_EUR')} || ' EUR)'",
         "APPLIED_PARTY_BILLING_RATE2_ID": sid("SETTLEMENT_RATE", "d.LINE_N"),
         "PARTY_PAYMENT_ID": f"IFF(d.HAS_PAYMENT, {sid('PARTNER_PAYMENT', 'd.SETTLEMENT_N')}, NULL)",
         "PARTY_REV_SHARE_RECONCILIATION_ITEM_ID": sid("WHS_RECON", at(1, "d.SETTLEMENT_N * 10 + 1"))},
        label="differences found: the disputed settlement line, cause, amount, action and resolution"))
    # The partner's notice: a RAP file or a contested statement, received the day before the comparison.
    notice = "d.BY_PARTNER"
    comm = sid("WHS_RECON", at(3, "d.LINE_N"))
    period = f"TO_VARCHAR(d.NOTICE_TS, {ISO}) || '/'"
    s.append(Link(
        "COMMUNICATION_INTERACTION", DISCS,
        {"COMMUNICATION_INTERACTION_ID": comm, "ID": "'NRC-' || TO_VARCHAR(d.NOTICE_TS, 'YYYYMMDD') || '-' || d.LINE_N",
         "DESCRIPTION": "d.NOTICE_TYPE || ' de ' || d.PARTNER_NAME || ' - ' || d.SETTLEMENT_NUMBER", "PERIOD": period},
        where=notice, label="partners' discrepancy notices (RAP files, contested interconnect statements)"))
    s.append(Entity(
        "REV_SHARE_RECON_DISCREP_NOTIFICATION", DISCS, sid("WHS_RECON", at(4, "d.LINE_N")),
        {"DESCRIPTION": f"'Montante contestado: ' || {eur('ABS(d.DIFF_EUR)')} || ' EUR (' || d.CAUSE || '). Resultado: ' || d.ACTION_TAKEN",
         "PERIOD": period, "SEQUENCE": "1", "TYPE": "d.NOTICE_TYPE", "COMPOSITE_INTERACTION_ID": comm,
         "PARTY_REV_SHARE_RECON_DISCREPANCY_ID": disc},
        where=notice, label="the notice, as the item of the partner's communication"))
    s.append(Link("PARTY_ROLE_INVOLVED_IN_COMMUNICATION_INTERACTION", DISCS,
                  {"COMMUNICATION_INTERACTION_ID": comm, "PARTY_ROLE_ID": sid("PARTNER_ROLE", "d.ORG_N")},
                  where=notice, label="notice -> the partner that sent it"))
    return s


# --- interest and correcting notes: settlements of their own, with their lines and payments ---------
def notes() -> list:
    s: list = []
    nid = sid("WHS_NOTE", "n.NOTE_N")
    s.append(Link(
        "PARTY_SETTLEMENT_SPECIFICATION", f"{vals(['N', 'NAME', 'SPEC_TYPE', 'DESCR'], NOTE_SPECS)}",
        {"PARTY_SETTLEMENT_SPECIFICATION_ID": sid("SETTLEMENT_SPEC", "v.N"), "NAME": "v.NAME", "DESCRIPTION": "v.DESCR",
         "SPEC_TYPE": "v.SPEC_TYPE", "VALID_FOR_START_DATE_TIME": "'2024-10-01'::TIMESTAMP_NTZ"},
        label="settlement specifications of the interest and correcting notes"))
    uses = f"{vals(['N'], [(int(INTEREST_SPEC),), (int(ADJUST_SPEC),)])} CROSS JOIN (SELECT column1 AS K, column2 AS NAME FROM VALUES (1, 'Período de referência'), (2, 'Data de vencimento'), (3, 'Estado da liquidação')) k"
    use_id = sid("WHS_NOTE", at(6, "v.N * 100 + k.K"))
    s.append(Link("ENTITY_SPEC_CHAR_USE", uses,
                  {"ENTITY_SPEC_CHAR_USE_ID": use_id, "MIN_CARDINALITY": "1", "MAX_CARDINALITY": "1", "CAN_BE_OVER_RIDDEN": "FALSE",
                   "EXTENSIBLE": "FALSE", "IS_PACKAGE": "FALSE", "NAME": "k.NAME", "CHARACTERISTIC_SPECIFICATION2_ID": sid("SETTLEMENT_CHAR_SPEC", "k.K")},
                  label="characteristics the note specifications use"))
    s.append(Link("PARTY_SETTLEMENT_SPECIFICATION_DECLARES", uses,
                  {"PARTY_SETTLEMENT_SPECIFICATION_ID": sid("SETTLEMENT_SPEC", "v.N"), "ENTITY_SPEC_CHAR_USE_ID": use_id},
                  label="note specification -> characteristic use"))
    rates = f"{W}.W_LATE_RATE r"
    spec = {"STATUS": "IFF(r.TO_DATE < '<% end_date %>', 'Expirado', 'Em vigor')",
            "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "r.FROM_DATE::TIMESTAMP_NTZ",
            "ENTITY_SPECIFICATION.VALID_FOR_END_DATE_TIME": "r.TO_DATE::TIMESTAMP_NTZ",
            "ROOT_ENTITY.ID": "'JUROS-' || TO_VARCHAR(r.FROM_DATE, 'YYYYMMDD')",
            "ROOT_ENTITY.NAME": "'Taxa supletiva de juros moratórios (transações comerciais): ' || TO_VARCHAR(r.RATE_PCT, 'FM90.00') || '% ao ano'",
            "ROOT_ENTITY.DESCRIPTION": "'Taxa do BCE (' || TO_VARCHAR(r.ECB_MRO_PCT, 'FM90.00') || '%) + 8 pontos percentuais, Decreto-Lei 62/2013 e Portaria 277/2013'"}
    s.append(Entity("APPLIED_PARTY_BILLING_RATE_SPEC", rates, sid("WHS_NOTE", at(5, "r.RATE_K")), spec,
                    label="statutory late-payment interest rate by half-year"))
    s.append(Entity("APPLIED_PARTY_BILLING_RATE_SPEC", "(SELECT 1 AS N) x", sid("WHS_NOTE", at(5, "9")),
                    {"STATUS": "'Em vigor'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "'2013-07-01'::TIMESTAMP_NTZ",
                     "ROOT_ENTITY.ID": "'INDEMNIZACAO-COBRANCA'", "ROOT_ENTITY.NAME": "'Indemnização pelos custos de cobrança: 40.00 EUR por fatura'",
                     "ROOT_ENTITY.DESCRIPTION": "'Decreto-Lei 62/2013, art. 7.º, e Diretiva 2011/7/UE, art. 6.º'"},
                    label="the EUR 40 recovery compensation"))
    s.append(Link(
        "PARTY_SETTLEMENT", NOTES,
        {"PARTY_SETTLEMENT_ID": nid, "AMOUNT": "n.AMOUNT", "AMOUNT_CURRENCY": "'EUR'", "SETTLEMENT_DATE": "n.ISSUE_DATE::TIMESTAMP_NTZ",
         "SETTLEMENT_NUMBER": "n.NUMBER", "PARTY_ACCOUNT_ID": sid("BP_ACCOUNT", "n.ORG_N"), "AGREEMENT_ID": sid("PARTNER_AGREEMENT", "n.ORG_N"),
         "PARTY_SETTLEMENT_SPECIFICATION_ID": sid("SETTLEMENT_SPEC", "n.SPEC_N")},
        label="interest notes on late settlements and correcting notes (SnowTelco's view: positive when the partner pays)"))
    s.append(Link(
        "PARTY_SETTLEMENT_ROLE", f"{NOTES} CROSS JOIN (SELECT 1 AS K UNION ALL SELECT 2) k",
        {"PARTY_SETTLEMENT_ROLE_ID": sid("WHS_NOTE", at(1, "n.NOTE_N * 10 + k.K")),
         "PARTY_SETTLEMENT_ROLE_TYPE": "IFF(k.K = 1, 'Responsável pelo pagamento', 'Beneficiário do pagamento')",
         "PARTY_ROLE_ID": f"IFF((k.K = 1) = (n.AMOUNT >= 0), {sid('PARTNER_ROLE', 'n.ORG_N')}, {sid('SERVICE_PROVIDER', '1')})",
         "PARTY_SETTLEMENT_ID": nid},
        label="who pays each note and who receives it"))
    s.append(Link(
        "CHARACTERISTIC_VALUE", f"{NOTES} CROSS JOIN (SELECT column1 AS K FROM VALUES (1), (2), (3)) k",
        {"CHARACTERISTIC_VALUE_ID": sid("WHS_NOTE", at(2, "n.NOTE_N * 10 + k.K")),
         "VALUE": f"CASE k.K WHEN 1 THEN TO_VARCHAR(n.MONTH_START, 'YYYY-MM') WHEN 2 THEN TO_VARCHAR(n.DUE_DATE, 'YYYY-MM-DD') ELSE {STATUS_PT} END",
         "VALID_FOR_START_DATE_TIME": "CASE WHEN k.K <> 3 THEN n.ISSUE_DATE WHEN n.PAID_DATE IS NOT NULL THEN n.PAID_DATE "
                                      "WHEN n.STATUS_CODE = 'EM_ATRASO' THEN DATEADD(day, 1, n.DUE_DATE) ELSE n.ISSUE_DATE END::TIMESTAMP_NTZ",
         "PARTY_SETTLEMENT_ID": nid, "CHARACTERISTIC_SPECIFICATION_ID": sid("SETTLEMENT_CHAR_SPEC", "k.K"),
         "ENTITY_SPEC_CHAR_USE_ID": sid("WHS_NOTE", at(6, "n.SPEC_N * 100 + k.K"))},
        label="note characteristics: period settled, due date, status"))
    line = {"APPLIED_PARTY_BILLING_RATE.DATE": "l.ISSUE_DATE::TIMESTAMP_NTZ", "APPLIED_PARTY_BILLING_RATE.DESCRIPTION": "l.DESCRIPTION",
            "QUANTITY": "l.QUANTITY", "QUANTITY_CURRENCY": "'EUR'", "PARTY_SETTLEMENT_ID": sid("WHS_NOTE", "l.NOTE_N")}
    s.append(Entity(
        "APPLIED_PARTY_PENALTY_CHARGE", NOTE_LINES, sid("WHS_NOTE", at(3, "l.NL")),
        dict(line, APPLIED_PARTY_BILLING_RATE_SPEC_ID=sid("WHS_NOTE", at(5, "l.RATE_SPEC_K"))),
        where="l.KIND = 'JUROS'", label="late-payment interest and recovery compensation (penalty charges)"))
    s.append(Entity(
        "APPLIED_PARTY_BILLING_CREDIT", NOTE_LINES, sid("WHS_NOTE", at(3, "l.NL")),
        dict(line, APPLIED_PARTY_BILLING_RATE_SPEC_ID=sid("PARTNER_RATE_SPEC", "l.PARTNER_RATE_N"),
             PARTY_REV_SHARE_RECON_DISCREPANCY_ID=sid("WHS_RECON", at(2, "l.LINE_N"))),
        where="l.KIND = 'ACERTO'", label="the correcting rate of each discrepancy the partner was right on (credit, at the line's rate)"))
    paid = "n.PAID_DATE IS NOT NULL"
    pay = sid("WHS_NOTE", at(4, "n.NOTE_N"))
    s.append(Entity(
        "BUSINESS_PARTNER_PAYMENT", NOTES, pay,
        {"BUSINESS_PARTNER_PAYMENT.PAYMENT_METHOD_ID": sid("PARTNER_PM", "1"), "PARTY_PAYMENT.PAYMENT_METHOD_ID": sid("PARTNER_PM", "1"),
         "AMOUNT": "ABS(n.AMOUNT)", "AMOUNT_CURRENCY": "'EUR'", "REMAINING_AMOUNT": "0", "REMAINING_AMOUNT_CURRENCY": "'EUR'",
         "PARTY_PAYMENT.DATE": "n.PAID_DATE::TIMESTAMP_NTZ",
         "PARTY_PAYMENT.DESCRIPTION": "IFF(n.AMOUNT > 0, 'Recebimento de ', 'Pagamento a ') || n.PARTNER_NAME || ' - ' || n.NUMBER",
         "DIRECTION": "IFF(n.AMOUNT > 0, 'Recebimento', 'Pagamento')",
         "PARTY_PAYMENT.ID": "'TRF-' || TO_VARCHAR(n.PAID_DATE, 'YYYYMMDD') || '-' || IFF(n.KIND = 'JUROS', 'J', 'A') || LPAD(n.NOTE_N::VARCHAR, 7, '0')",
         "PARTY_PAYMENT.STATUS": "'Confirmado'", "PARTY_ROLE_ID": sid("PARTNER_ROLE", "n.ORG_N"), "PARTY_ROLE_ID_2": sid("SERVICE_PROVIDER", "1")},
        where=paid, label="payments of the notes by bank transfer"))
    s.append(Link("PARTY_SETTLEMENT_PAYMENT", NOTES, {"PARTY_SETTLEMENT_PAYMENT_ID": pay, "PARTY_SETTLEMENT_ID": nid},
                  where=paid, label="payment -> the note it pays"))
    for table, sign, label in (("BP_PAYMENT_RECEIVED_FROM_BP_ACC", ">", "note payments received from partner accounts"),
                               ("BP_PAYMENT_MADE_TO_BP_ACC", "<", "note payments made to partner accounts")):
        s.append(Link(table, NOTES, {"PARTY_PAYMENT_ID": pay, "PARTY_ACCOUNT_ID": sid("BP_ACCOUNT", "n.ORG_N")},
                      where=f"{paid} AND n.AMOUNT {sign} 0", label=label))
    return s


# --- service level agreements with Atalaia, the field contractors and CTT ---------------------------
def partner_slas() -> list:
    s: list = []
    s.append(Entity(
        "LEGALY_BINDING_AGREEMENT_SPECIFICATION", vals(["K", "KIND", "NAME", "DESCR"], SLA_SPECS), sid("WHS_SLA", at(2, "v.K")),
        {"STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "'2010-01-01'::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'ANS-' || v.KIND", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
        label="partner SLA specifications (contact centre, field services, deliveries)"))
    slas = f"{W}.L_WHOLESALE_SLA a"
    spec = sid("WHS_SLA", at(2, "a.SPEC_K"))
    s.append(Entity(
        "PARTY_SERVICE_LEVEL_AGREEMENT", slas, sid("WHS_SLA", "a.ORG_N"),
        {"LEGALY_BINDING_AGREEMENT_SPECIFICATION_ID": spec, "AGREEMENT_SPECIFICATION_ID": spec, "ENTITY_SPECIFICATION_ID": spec,
         "DOCUMENT_NUMBER": "a.DOCUMENT_NUMBER", "AGREEMENT.STATUS": "'Em vigor'", "AGREEMENT.TYPE": "'Acordo de nível de serviço'",
         "STATEMENT_OF_INTENT": "a.INTENT", "AGREEMENT.VALID_FOR_START_DATE_TIME": "a.START_DATE::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.ID": "a.DOCUMENT_NUMBER", "BUSINESS_INTERACTION.START_DATE": "a.START_DATE::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.STATUS": "'Ativo'", "BUSINESS_INTERACTION.DESCRIPTION": "'Níveis de serviço de ' || a.SERVICE",
         "ROOT_ENTITY.ID": "a.DOCUMENT_NUMBER", "ROOT_ENTITY.NAME": "'Acordo de nível de serviço - ' || a.NAME",
         "ROOT_ENTITY.DESCRIPTION": "'Anexo ao contrato de prestação de serviços com ' || a.LEGAL_NAME"},
        label="service level agreements with Atalaia, the field contractors and CTT Expresso"))
    terms = f"{W}.L_WHOLESALE_SLA_TERM t"
    s.append(Entity(
        "AGREEMENT_TERM_OR_CONDITION", terms, sid("WHS_SLA", at(1, "t.ORG_N * 100 + t.K")),
        {"NUMBER": "t.K::VARCHAR", "AGREEMENT_TERM_OR_CONDITION.DESCRIPTION": "t.TEXT",
         "VALID_FOR_START_DATE_TIME": "t.START_DATE::TIMESTAMP_NTZ", "AGREEMENT_ID": sid("WHS_SLA", "t.ORG_N"),
         "LEGALY_BINDING_AGREEMENT_ID": sid("WHS_SLA", "t.ORG_N"), "ROOT_ENTITY.ID": "t.DOCUMENT_NUMBER || '-C' || t.K",
         "ROOT_ENTITY.NAME": "t.NAME"},
        label="SLA clauses: objectives, targets and deductions"))
    for role, who in ((sid("PARTNER_AGR_ROLE", "a.ORG_N"), "the partner"), (sid("PARTNER_AGR_ROLE", "0"), "SnowTelco")):
        s.append(Link("AGREEMENT_INVOLVES", slas, {"AGREEMENT_ID": sid("WHS_SLA", "a.ORG_N"), "AGREEMENT_ROLE_ID": role},
                      label=f"partner SLA -> {who}"))
    return s


# --- each partner account's settlement and invoice contact ------------------------------------------
def partner_contacts() -> list:
    s: list = []
    since = "c.VALID_FROM::TIMESTAMP_NTZ"
    email, postal = sid("WHS_CONTACT", at(1, "c.ORG_N")), sid("WHS_CONTACT", at(2, "c.ORG_N"))
    address = sid("WHS_CONTACT", at(3, "c.ORG_N"))
    s.append(Entity("EMAIL_CONTACT", CONTACTS, email,
                    {"EMAIL_ADDRESS": "c.EMAIL", "VALID_FOR_START_DATE_TIME": since, "ROOT_ENTITY.NAME": "'E-mail de faturação e liquidação'",
                     "CONTACT_MEDIUM_SPECIFICATION_ID": sid("CONTACT_MEDIUM_SPEC", "1")},
                    label="partners' settlement mailboxes"))
    s.append(Entity(
        "URBAN_PROPERTY_ADDRESS", CONTACTS, address,
        {"STREET_TYPE": "c.STREET_TYPE", "STREET_NAME": "c.STREET_NAME", "STREET_NR_FIRST": "c.DOOR_NUMBER::VARCHAR",
         "POST_CODE": "c.CP4 || '-' || c.CP3", "LOCALITY": "c.POSTAL_DESIGNATION", "COUNTRY": "'Portugal'",
         "STATE_OR_PROVINCE": "CASE c.REGION_TYPE WHEN 'madeira' THEN 'Região Autónoma da Madeira' "
                              "WHEN 'azores' THEN 'Região Autónoma dos Açores' ELSE c.DISTRICT END",
         "PLACE.ID": "'MOR-PARC-' || c.ORG_N", "PLACE.VALID_FOR_START_DATE_TIME": since},
        where="c.HAS_POSTAL", label="partners' postal addresses (fictional Portuguese partners)"))
    s.append(Entity("POSTAL_CONTACT", CONTACTS, postal,
                    {"VALID_FOR_START_DATE_TIME": since, "ROOT_ENTITY.NAME": "'Morada para correspondência'",
                     "CONTACT_MEDIUM_SPECIFICATION_ID": sid("CONTACT_MEDIUM_SPEC", "3")},
                    where="c.HAS_POSTAL", label="partners' postal contacts"))
    s.append(Link("ADDRESS_CONTACT_MEDIUM_ROLE", CONTACTS,
                  {"ADDRESS_CONTACT_MEDIUM_ROLE_ID": sid("WHS_CONTACT", at(4, "c.ORG_N")), "CONTACT_MEDIUM_ID": postal,
                   "ABSTRACT_GEOGRAPHIC_ADDRESS_ID": address, "TIME_PERIOD": "TO_VARCHAR(c.VALID_FROM, 'YYYY-MM-DD') || '/'"},
                  where="c.HAS_POSTAL", label="postal contact -> address"))
    contact = sid("WHS_CONTACT", "c.ORG_N")
    s.append(Link("ACCOUNT_CONTACT", CONTACTS,
                  {"ACCOUNT_CONTACT_ID": contact, "CONTACT_TYPE": "c.CONTACT_TYPE", "VALID_FOR_START_DATE_TIME": since,
                   "PARTY_ROLE_ID": PARTNER_ROLE, "ACCOUNT_ID": sid("BP_ACCOUNT", "c.ORG_N")},
                  label="settlement and invoice contact of each business partner account"))
    s.append(Link("BP_ACCOUNT_CONTACTED_VIA", CONTACTS,
                  {"PARTY_ACCOUNT_CONTACT_ID": contact, "PARTY_ACCOUNT_ID": sid("BP_ACCOUNT", "c.ORG_N")},
                  label="business partner account -> its contact"))
    for medium, where, what in ((email, None, "e-mail"), (postal, "c.HAS_POSTAL", "postal address")):
        s.append(Link("ACCT_CONTACT_ASSESSED_VIA", CONTACTS, {"CONTACT_MEDIUM_ID": medium, "PARTY_ACCOUNT_CONTACT_ID": contact},
                      where=where, label=f"account contact -> {what}"))
        s.append(Link("PARTY_CONTACT_ABLE_VIA", CONTACTS, {"CONTACT_MEDIUM_ID": medium, "PARTY_ID": sid("EXT_ORG", "c.ORG_N")},
                      where=where, label=f"partner -> {what}"))
    return s


# --- signalling point codes and the links between them ----------------------------------------------
def point_codes() -> list:
    s: list = []
    specs_ = vals(["K", "SCOPE", "NAME", "DESCR"], [
        (1, "NACIONAL", "Código de ponto de sinalização nacional", "14 bits, atribuído pela ANACOM (UIT-T Q.704)"),
        (2, "INTERNACIONAL", "Código de ponto de sinalização internacional", "3-8-3 bits: zona, área e ponto (UIT-T Q.708)")])
    s.append(Entity("NETWORK_ADDRESS_SPECIFICATION", specs_, sid("WHS_SIGNAL", at(1, "v.K")),
                    {"STATUS": "'Ativo'", "VALID_FOR_START_DATE_TIME": "'2007-06-01'::TIMESTAMP_NTZ",
                     "ROOT_ENTITY.ID": "'CPS-' || v.SCOPE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
                    label="point code specifications (national, international)"))
    pcs = f"{W}.L_WHOLESALE_PC p"
    s.append(Entity(
        "POINT_CODE", pcs, sid("WHS_SIGNAL", "p.PC_N"),
        {"TYPE": "IFF(p.SCOPE = 'NACIONAL', 'Nacional', 'Internacional')", "VALID_FOR_START_DATE_TIME": "p.VALID_FROM::TIMESTAMP_NTZ",
         "NETWORK_ADDRESS_SPECIFICATION_ID": sid("WHS_SIGNAL", at(1, "IFF(p.SCOPE = 'NACIONAL', 1, 2)")),
         "IS_OPERATIONAL": "TRUE", "LR_STATUS": "1", "SERVICE_STATE": "1", "USAGE_STATE": "1",
         "ROOT_ENTITY.ID": "IFF(p.SCOPE = 'NACIONAL', 'CPSN-', 'CPSI-') || p.CODE", "ROOT_ENTITY.NAME": "p.NODE",
         "ROOT_ENTITY.DESCRIPTION": "p.OWNER_NAME || ' | ' || p.NODE_KIND || ' | ligado a: ' || COALESCE(p.LINKED, '-')"},
        label="signalling point codes: SnowTelco's nodes and the partner points they link to"))
    s.append(Link("RESOURCE_RELATIONSHIP", f"{W}.W_POINT_CODE_LINK k",
                  {"RESOURCE_RELATIONSHIP_ID": sid("WHS_SIGNAL", at(2, "k.LINK_N")), "TYPE": "k.LINK_TYPE",
                   "VALID_FOR_START_DATE_TIME": "k.VALID_FROM::TIMESTAMP_NTZ",
                   "RESOURCE_ID": sid("WHS_SIGNAL", "k.FROM_PC"), "RESOURCE2_ID": sid("WHS_SIGNAL", "k.TO_PC")},
                  label="signalling links (A and C links, national interconnect, international transit)"))
    return s


# --- content suppliers, what SnowTelco buys from them, and the specifications it realises ----------
def content_suppliers() -> list:
    s: list = []
    since = "c.SINCE_DATE::TIMESTAMP_NTZ"
    role_spec = sid("WHS_CONTENT", at(4, "1"))
    s.append(Entity("PARTY_ROLE_SPECIFICATION", "(SELECT 1 AS N) x", role_spec,
                    {"STATUS": "'Ativo'", "ROOT_ENTITY.ID": "'PAP-FORNECEDOR_CONTEUDOS'", "ROOT_ENTITY.NAME": "'Fornecedor de conteúdos'",
                     "ROOT_ENTITY.DESCRIPTION": "'Canais de televisão e plataformas de streaming revendidos pela SnowTelco'"},
                    label="content supplier role specification"))
    org = sid("WHS_CONTENT", "c.SUPPLY_K")
    s.append(Entity("ATOMIC_ORGANIZATION", CONTENT, org,
                    {"PARTY.VALID_FOR_START_DATE_TIME": since, "IS_LEGAL_ENTITY": "TRUE", "TYPE": "c.ORG_TYPE"},
                    label="content suppliers (organisations)"))
    name = {"ORGANIZATION_ID": org, "PARTY_ID": org, "LANGUAGE_ID": f"IFF(c.COUNTRY_ISO2 = 'PT', {sid('LANGUAGE', '1')}, NULL)",
            "VALID_FOR_START_DATE_TIME": since}
    s.append(Entity("ORGANIZATION_NAME", CONTENT, sid("WHS_CONTENT", at(1, "c.SUPPLY_K")),
                    dict(name, TRADING_NAME="c.SUPPLIER", NAME_TYPE="'Nome comercial'"), label="content suppliers' trade names"))
    s.append(Entity("ORGANIZATION_NAME", CONTENT, sid("WHS_CONTENT", at(1, "100 + c.SUPPLY_K")),
                    dict(name, TRADING_NAME="c.LEGAL_NAME", NAME_TYPE="'Denominação social'"), label="content suppliers' legal names"))
    supplier = sid("WHS_CONTENT", at(2, "c.SUPPLY_K"))
    s.append(Entity("SUPPLIER", CONTENT, supplier,
                    {"PARTY_ID": org, "ORGANIZATION_ID": org, "PARTY_ROLE_SPECIFICATION_ID": role_spec, "ENTITY_SPECIFICATION_ID": role_spec,
                     "PARTY_ROLE.STATUS": "'Ativo'", "PARTY_ROLE.VALID_FOR_START_DATE_TIME": since,
                     "ROOT_ENTITY.ID": "'CNT-' || LPAD(c.SUPPLY_K::VARCHAR, 4, '0')", "ROOT_ENTITY.NAME": "c.SUPPLIER",
                     "ROOT_ENTITY.DESCRIPTION": "'Conteúdos - ' || c.PRODUCT_NAME"},
                    label="content suppliers (supplier role)"))
    s.append(Entity("ATOMIC_PRODUCT_SPECIFICATION", CONTENT, sid("PRODUCT_SPEC", CONTENT_SPEC),
                    {"BRAND": "c.SUPPLIER", "STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": since,
                     "ROOT_ENTITY.ID": "'GROS-CONT-' || c.COMPONENT", "ROOT_ENTITY.NAME": "c.PRODUCT_NAME",
                     "ROOT_ENTITY.DESCRIPTION": "'Produto grossista de conteúdos comprado a ' || c.LEGAL_NAME"},
                    label="the content products SnowTelco buys"))
    s.append(Entity(
        "PURCHASE_PRODUCT_SPECIFICATION", CONTENT, sid("WHS_CONTENT", at(3, "c.SUPPLY_K")),
        {"PURPOSE": f"'Revenda em ' || c.COMPONENT_NAME || ': ' || {eur('c.FEE_EUR')} || ' EUR por subscritor ativo no último dia do mês, "
                    "faturado mensalmente, sem IVA'",
         "STATUS": "'Ativo'", "PARTY_ROLE_PRODUCT_SPECIFICATION.VALID_FOR_START_DATE_TIME": since, "PARTY_ROLE_ID": supplier,
         "PURCHASE_PRODUCT_SPECIFICATION.PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", CONTENT_SPEC),
         "PARTY_ROLE_PRODUCT_SPECIFICATION.PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", CONTENT_SPEC)},
        label="SnowTelco's purchase of each content product, with the per-subscriber terms"))
    s.append(Link("FULFILLED_PROD_SPEC_REALIZED_AS_PP_SPEC", CONTENT,
                  {"PURCHASE_PRODUCT_SPECIFICATION_ID": sid("WHS_CONTENT", at(3, "c.SUPPLY_K")), "FULFILLED_SALES_PROD_SPEC_ID": w1_fulfilled("c.COMP_N")},
                  label="TV packs and streaming -> the content bought (fulfilled specs of catalog_links)"))
    s.append(Link("FULFILLED_PROD_SPEC_REALIZED_AS_PP_SPEC", f"{W}.L_COMPONENT_N c",
                  {"PURCHASE_PRODUCT_SPECIFICATION_ID": W1_PURCHASE_SPEC, "FULFILLED_SALES_PROD_SPEC_ID": w1_fulfilled("c.COMP_N")},
                  where="c.COMPONENT = 'DSL_30'", label="the ADSL access -> MEO's wholesale access (catalog_links' purchase specification)"))
    return s


def checks() -> str:
    """Storyline checks (V_RESULT, warn only), read from SID."""
    def row(name: str, value: str, ok: str, target: str) -> str:
        return (f"SELECT 'STORY', {q(name + ' = ')} || TO_VARCHAR({value}), IFF({ok}, 'OK', 'WARN'), {q(target)}, "
                "CURRENT_TIMESTAMP()::TIMESTAMP_NTZ FROM v")
    code = lambda c, col: f"FLOOR({col} / 1e13) = {c}"  # noqa: E731
    return f"""
-- Wholesale and partners (data release V5): orders to MEO, reconciliations, notes, contacts.
INSERT INTO {W}.V_RESULT
WITH o AS (
  SELECT po.TYPE, ch.PARTY_ACCOUNT_ID
  FROM SID_CORE.PRODUCT.PRODUCT_ORDER po
  JOIN SID_CORE.ENGAGED_PARTY.BUSINESS_PARTNER_PRODUCT_ORDER b ON b.BUSINESS_PARTNER_PRODUCT_ORDER_ID = po.PRODUCT_ORDER_ID
  LEFT JOIN SID_CORE.ENGAGED_PARTY.BPP_ORDER_IS_CHARGED_TO ch ON ch.PARTY_ORDER_ID = po.PRODUCT_ORDER_ID
  WHERE {code(90, 'po.PRODUCT_ORDER_ID')}
), st AS (
  SELECT ps.PARTY_SETTLEMENT_ID, ps.PARTY_SETTLEMENT_SPECIFICATION_ID AS SPEC, cv.VALUE AS STATUS
  FROM SID_CORE.COMMON.PARTY_SETTLEMENT ps
  LEFT JOIN SID_CORE.COMMON.CHARACTERISTIC_VALUE cv ON cv.PARTY_SETTLEMENT_ID = ps.PARTY_SETTLEMENT_ID
   AND cv.CHARACTERISTIC_SPECIFICATION_ID = {sid('SETTLEMENT_CHAR_SPEC', '3')}
  WHERE ps.PARTY_SETTLEMENT_SPECIFICATION_ID IN ({sid('SETTLEMENT_SPEC', '1')}, {sid('SETTLEMENT_SPEC', '2')})
), open_disc AS (
  SELECT DISTINCT r.PARTY_SETTLEMENT_ID
  FROM SID_CORE.ENGAGED_PARTY.PARTY_REV_SHARE_RECON_DISCREPANCY d
  JOIN SID_CORE.ENGAGED_PARTY.APPLIED_PARTY_BILLING_RATE r ON r.APPLIED_PARTY_BILLING_RATE_ID = d.APPLIED_PARTY_BILLING_RATE2_ID
  WHERE d.DATE_RESOLVED IS NULL
), v AS (
  SELECT (SELECT COUNT_IF(TYPE = 'Fornecimento') FROM o) AS PROVIDES, (SELECT COUNT_IF(TYPE = 'Cessação') FROM o) AS CEASES,
         (SELECT COUNT_IF(PARTY_ACCOUNT_ID IS DISTINCT FROM {sid('BP_ACCOUNT', MEO)}) FROM o) AS NOT_ON_MEO,
         (SELECT COUNT(*) FROM st) AS SETTLEMENTS,
         (SELECT COUNT(*) FROM SID_CORE.ENGAGED_PARTY.PARTY_REVENUE_SHARE_RECONCILIATION x WHERE {code(92, 'x.PARTY_REVENUE_SHARE_RECONCILIATION_ID')}) AS RECONS,
         (SELECT COUNT_IF(STATUS = 'Em atraso') FROM st) AS OVERDUE,
         (SELECT COUNT(*) FROM st JOIN open_disc d ON d.PARTY_SETTLEMENT_ID = st.PARTY_SETTLEMENT_ID WHERE st.STATUS = 'Em atraso') AS OVERDUE_DISPUTED,
         (SELECT COUNT(*) FROM SID_CORE.ENGAGED_PARTY.APPLIED_PARTY_PENALTY_CHARGE) AS PENALTIES,
         (SELECT COUNT(*) FROM SID_CORE.ENGAGED_PARTY.BUSINESS_PARTNER_ACCOUNT) AS ACCOUNTS,
         (SELECT COUNT(DISTINCT PARTY_ACCOUNT_ID) FROM SID_CORE.COMMON.BP_ACCOUNT_CONTACTED_VIA) AS ACCOUNTS_WITH_CONTACT
)
{row("Wholesale orders to MEO: provides, cessations (not charged to MEO's account)", "PROVIDES || ', ' || CEASES || ' (' || NOT_ON_MEO || ')'",
     "PROVIDES > 0 AND CEASES > 0 AND NOT_ON_MEO = 0", "one per ADSL activation and cessation, all on MEO's partner account")}
UNION ALL
{row("Roaming and interconnect settlements reconciled", "RECONS || ' of ' || SETTLEMENTS", "RECONS = SETTLEMENTS AND SETTLEMENTS > 0", "all")}
UNION ALL
{row("Overdue partner settlements with an open dispute", "OVERDUE_DISPUTED || ' of ' || OVERDUE", "OVERDUE_DISPUTED = OVERDUE",
     "all: payment held until the discrepancy is resolved")}
UNION ALL
{row("Late-payment penalty charges on partner notes", "PENALTIES", "PENALTIES > 0", "interest and EUR 40 compensation (Decreto-Lei 62/2013)")}
UNION ALL
{row("Business partner accounts with a settlement contact", "ACCOUNTS_WITH_CONTACT || ' of ' || ACCOUNTS", "ACCOUNTS_WITH_CONTACT = ACCOUNTS", "all")};
"""
