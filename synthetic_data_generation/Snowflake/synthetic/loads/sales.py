"""Sales: leads, prospects, B2B opportunities and quotes, account managers and competitors.
Every lead points to a prospect role (SID: a Party playing Prospect - an existing customer,
a party that later becomes one, or a prospect that never does). Opportunities carry their
items, the parties involved (customer or prospect, account manager, competitor) and their
quotes; each quote version is a SalesQuote in the pipeline and a CustomerQuote document with
items and prices (same business ID). Accepted quotes propose the orders of the deal; orders
carry the lead they came from (orders.py). Competitors are the national operators, with the
segments they sell to and their retail offers over time as competitor intelligence."""
from __future__ import annotations

from sidload import Entity, Link

from .catalog import vals
from .ids import W, register, sid

register("sales", {
    "PROSPECT": 450, "PROSPECT_PERSON": 451, "PROSPECT_PERSON_NAME": 452, "PROSPECT_EMAIL": 453, "PROSPECT_PHONE": 454,
    "PROSPECT_ORG": 455, "PROSPECT_ORG_NAME": 456, "PROSPECT_ORG_EMAIL": 457, "PROSPECT_ORG_PHONE": 458,
    "PUB_BODY": 459, "PUB_BODY_NAME": 460, "LEAD": 461, "OPPORTUNITY": 462, "OPP_ITEM": 463,
    "QUOTE": 464, "QUOTE_SPEC": 465, "CUSTOMER_QUOTE": 466, "QUOTE_ITEM": 467, "QUOTE_ITEM_PRICE": 468, "QUOTE_ROLE": 469,
    "SALES_ROLE_SPEC": 470, "COMPETITOR": 471, "COMPETITOR_SEGMENT": 472, "COMPETITOR_INTEL": 473,
    "CI_CHAR": 474, "CI_CHAR_VALUE": 475, "CI_SOURCE": 476, "DEAL_AGREEMENT": 477,
})

ROLE_SPECS = [  # n, code, name, description
    (1, "POTENCIAL_CLIENTE", "Potencial cliente", "Parte interessada nas ofertas SnowTelco, desde o primeiro contacto até se tornar cliente ou se perder"),
    (2, "CONCORRENTE", "Concorrente", "Operador que oferece serviços semelhantes aos da SnowTelco no mesmo segmento de mercado"),
    (3, "GESTOR_CONTA", "Gestor de conta", "Comercial SnowTelco responsável por uma carteira de clientes empresariais"),
]
QUOTE_SPECS = [  # n, code (W_QUOTE.SPEC), name, description
    (1, "COMERCIAL", "Proposta comercial", "Proposta de preço a um cliente empresarial ou potencial cliente"),
    (2, "AJUSTE_DIRETO", "Proposta em ajuste direto", "Proposta a convite de uma entidade pública (Código dos Contratos Públicos)"),
    (3, "CONSULTA_PREVIA", "Proposta em consulta prévia", "Proposta a uma consulta prévia de uma entidade pública a três ou mais operadores"),
    (4, "CONCURSO_PUBLICO", "Proposta em concurso público", "Proposta a um concurso público publicado no Diário da República e no portal BASE"),
]
CI_CHARS = [  # n, name, value type, unit
    (1, "Preço mensal", "number", "EUR/mês (IVA incluído)"), (2, "Dados móveis", "number", "GB"),
    (3, "Velocidade de download", "number", "Mbps"), (4, "Período de fidelização", "number", "meses"),
    (5, "Marca", "text", None), (6, "Tipo de oferta", "text", None),
]

SOURCE_PT = ("CASE l.SOURCE WHEN 'LOJA' THEN 'loja' WHEN 'ONLINE' THEN 'formulário online' WHEN 'TELEVENDAS' THEN 'televendas' "
             "WHEN 'AGENTE' THEN 'agente autorizado' WHEN 'PORTA_A_PORTA' THEN 'venda porta a porta' WHEN 'PEDIDO_EMPRESAS' THEN 'pedido de empresa' "
             "WHEN 'CAMPANHA_EMAIL' THEN 'campanha por e-mail' WHEN 'CAMPANHA_SMS' THEN 'campanha por SMS' ELSE 'campanha de telemarketing' END")
PROCEDURE_PT = ("CASE o.PROCEDURE WHEN 'AJUSTE_DIRETO' THEN 'ajuste direto' WHEN 'CONSULTA_PREVIA' THEN 'consulta prévia' "
                "WHEN 'CONCURSO_PUBLICO' THEN 'concurso público' END")
KIND_PT = ("CASE o.KIND WHEN 'NOVO_CLIENTE' THEN 'Novo cliente' WHEN 'RENOVACAO' THEN 'Renovação' "
           "WHEN 'RETENCAO' THEN 'Retenção' ELSE 'Expansão' END")
EUR_TXT = "REPLACE(TO_VARCHAR({x}, 'FM9999999990.00'), '.', ',') || ' €'"


def party_sid(kind: str, n: str) -> str:
    """The party a lead, deal or prospect role is about (W_LEAD/W_OPPORTUNITY.PARTY_KIND)."""
    return (f"CASE {kind} WHEN 'PERSON' THEN {sid('PERSON', n)} WHEN 'ORG' THEN {sid('ORG', n)} "
            f"WHEN 'PROSPECT_PERSON' THEN {sid('PROSPECT_PERSON', n)} WHEN 'PROSPECT_ORG' THEN {sid('PROSPECT_ORG', n)} "
            f"WHEN 'PUB_BODY' THEN {sid('PUB_BODY', n)} END")


def org_sid(kind: str, n: str) -> str:
    return (f"CASE {kind} WHEN 'ORG' THEN {sid('ORG', n)} WHEN 'PROSPECT_ORG' THEN {sid('PROSPECT_ORG', n)} "
            f"WHEN 'PUB_BODY' THEN {sid('PUB_BODY', n)} END")


PRELUDE = f"""
-- Load-time keys for the sales module.
CREATE OR REPLACE TABLE {W}.L_SALES_ROLE_SPEC AS SELECT * FROM {vals(["SPEC_N", "CODE", "NAME", "DESCRIPTION"], ROLE_SPECS)};
CREATE OR REPLACE TABLE {W}.L_SALES_QUOTE_SPEC AS SELECT * FROM {vals(["SPEC_N", "CODE", "NAME", "DESCRIPTION"], QUOTE_SPECS)};
CREATE OR REPLACE TABLE {W}.L_SALES_CI_CHAR AS SELECT * FROM {vals(["CHAR_N", "NAME", "VALUE_TYPE", "UNIT"], CI_CHARS)};

-- Leads with their business ID, offer, segment and the order they converted into.
CREATE OR REPLACE TABLE {W}.L_SALES_LEAD AS
SELECT l.*, 'LD-' || YEAR(l.LEAD_DATE) || '-' || LPAD(l.LEAD_N::VARCHAR, 7, '0') AS LEAD_REF,
       lo.OFFER_N, lo.NAME AS OFFER_NAME, g.SEG_N, ol.ORDER_REF
FROM {W}.W_LEAD l
LEFT JOIN {W}.L_OFFER lo ON lo.OFFER_CODE = l.OFFER_CODE
JOIN {W}.L_SEGMENT g ON g.CUST_TYPE = l.CUST_TYPE
LEFT JOIN (SELECT ORDER_N, 'ENC-' || YEAR(ORDER_DATE) || '-' || LPAD(ORDER_N::VARCHAR, 9, '0') AS ORDER_REF FROM {W}.W_ORDER) ol ON ol.ORDER_N = l.ORDER_N;

-- Deals with their business ID, party name and roles.
CREATE OR REPLACE TABLE {W}.L_SALES_OPP AS
SELECT o.*, 'OP-' || YEAR(o.OPEN_DATE) || '-' || LPAD(o.OPP_N::VARCHAR, 6, '0') AS OPP_REF,
       COALESCE(org.LEGAL_NAME, po.LEGAL_NAME, pb.LEGAL_NAME, pn.GIVEN1 || ' ' || pn.FAMILY_FATHER, pp.GIVEN1 || ' ' || pp.FAMILY_FATHER) AS PARTY_NAME
FROM {W}.W_OPPORTUNITY o
LEFT JOIN {W}.W_ORG org ON org.ORG_N = o.PARTY_N AND o.PARTY_KIND = 'ORG'
LEFT JOIN {W}.W_PROSPECT_ORG po ON po.PO_N = o.PARTY_N AND o.PARTY_KIND = 'PROSPECT_ORG'
LEFT JOIN {W}.W_PUB_PROSPECT_BODY pb ON pb.BODY_N = o.PARTY_N AND o.PARTY_KIND = 'PUB_BODY'
LEFT JOIN {W}.W_PERSON_NAME pn ON pn.PERSON_N = o.PARTY_N AND o.PARTY_KIND = 'PERSON'
LEFT JOIN {W}.W_PROSPECT_PERSON pp ON pp.PP_N = o.PARTY_N AND o.PARTY_KIND = 'PROSPECT_PERSON';

CREATE OR REPLACE TABLE {W}.L_SALES_QUOTE AS
SELECT q.*, o.OPP_REF, o.KIND, o.CUST_TYPE, o.CUST_N, o.PARTY_KIND, o.PARTY_N, o.PROSPECT_N, o.AM_N, o.PARTY_NAME, o.PROCEDURE, o.OUTCOME,
       'PROP-' || YEAR(q.QUOTE_DATE) || '-' || LPAD(q.OPP_N::VARCHAR, 6, '0') || '-v' || q.VERSION AS QUOTE_REF,
       s.SPEC_N, s.NAME AS SPEC_NAME, i.LINES
FROM {W}.W_QUOTE q
JOIN {W}.L_SALES_OPP o ON o.OPP_N = q.OPP_N
JOIN {W}.L_SALES_QUOTE_SPEC s ON s.CODE = q.SPEC
JOIN (SELECT QUOTE_N, SUM(QTY) AS LINES FROM {W}.W_QUOTE_ITEM GROUP BY 1) i ON i.QUOTE_N = q.QUOTE_N;

-- Competitor offers with their source and SnowTelco's comparable offering.
CREATE OR REPLACE TABLE {W}.L_SALES_CI AS
SELECT c.*, lo.OFFER_N AS COMPARABLE_OFFER_N,
       CASE WHEN c.SOURCE_URL ILIKE '%cnnportugal%' THEN 'Barómetro de preços CNN Portugal / DECO PROteste'
            ELSE REGEXP_SUBSTR(c.SOURCE_URL, 'https?://(www\\\\.)?([^/]+)', 1, 1, 'e', 2) END AS CI_SOURCE
FROM {W}.W_COMPETITOR_OFFER c JOIN {W}.L_OFFER lo ON lo.OFFER_CODE = c.COMPARABLE_OFFER;
CREATE OR REPLACE TABLE {W}.L_SALES_CI_VALUE AS
SELECT c.CI_N, k.CHAR_N, k.VALUE_TYPE, k.UNIT, c.VALID_FROM, c.VALID_TO,
       CASE k.CHAR_N WHEN 1 THEN TO_VARCHAR(c.MONTHLY_PRICE_EUR, 'FM99990.00') WHEN 2 THEN TO_VARCHAR(c.DATA_GB)
                     WHEN 3 THEN TO_VARCHAR(c.DOWNLOAD_MBPS) WHEN 4 THEN TO_VARCHAR(c.LOYALTY_MONTHS)
                     WHEN 5 THEN c.BRAND ELSE c.OFFER_TYPE END AS VALUE
FROM {W}.W_COMPETITOR_OFFER c CROSS JOIN {W}.L_SALES_CI_CHAR k;
DELETE FROM {W}.L_SALES_CI_VALUE WHERE VALUE IS NULL;
"""

LEADS = f"{W}.L_SALES_LEAD l"
OPPS = f"{W}.L_SALES_OPP o"
QUOTES = f"{W}.L_SALES_QUOTE q"
QUOTE_ITEMS = f"{W}.W_QUOTE_ITEM i JOIN {W}.L_SALES_QUOTE q ON q.QUOTE_N = i.QUOTE_N JOIN {W}.L_OFFER lo ON lo.OFFER_CODE = i.OFFER_CODE"
AMS = f"{W}.W_ACCOUNT_MANAGER a JOIN {W}.W_ACCOUNT_MANAGER_NAME n ON n.AM_N = a.AM_N"
PROSPECT_PERSONS = f"{W}.W_PROSPECT_PERSON p JOIN {W}.W_PROSPECT_CONTACT k ON k.PP_N = p.PP_N"
PROSPECT_ORGS = f"{W}.W_PROSPECT_ORG p"
PUB_BODIES = f"""(SELECT b.*, {W}.SYN_NIF('6' || LPAD({W}.SYN_SLOT(2 * b.BODY_N + 1, 10000000)::VARCHAR, 7, '0')) AS NIPC, x.FIRST_D
 FROM {W}.W_PUB_PROSPECT_BODY b
 JOIN (SELECT PARTY_N, MIN(OPEN_DATE) AS FIRST_D FROM {W}.W_OPPORTUNITY WHERE PARTY_KIND = 'PUB_BODY' GROUP BY 1) x ON x.PARTY_N = b.BODY_N) b"""
PROSPECTS = f"""(SELECT p.*, g.SEG_N, g.NAME AS SEG_NAME FROM {W}.W_PROSPECT p JOIN {W}.L_SEGMENT g ON g.CUST_TYPE = p.CUST_TYPE) p"""
AM_ROLE = sid("SALES_AGENT", "200000 + {n}")


def specs() -> list:
    s: list = [PRELUDE]

    # --- role and quote specifications ----------------------------------------------------------
    s.append(Entity(
        "PARTY_ROLE_SPECIFICATION", f"{W}.L_SALES_ROLE_SPEC r", sid("SALES_ROLE_SPEC", "r.SPEC_N"),
        {"STATUS": "'Ativo'", "ROOT_ENTITY.ID": "'PAP-' || r.CODE", "ROOT_ENTITY.NAME": "r.NAME", "ROOT_ENTITY.DESCRIPTION": "r.DESCRIPTION"},
        label="role specifications: prospect, competitor, account manager"))
    s.append(Entity(
        "SALES_QUOTE_SPECIFICATION", f"{W}.L_SALES_QUOTE_SPEC r", sid("QUOTE_SPEC", "r.SPEC_N"),
        {"STATUS": "'Ativo'", "ROOT_ENTITY.ID": "'PROP-' || r.CODE", "ROOT_ENTITY.NAME": "r.NAME", "ROOT_ENTITY.DESCRIPTION": "r.DESCRIPTION"},
        label="quote specifications (commercial proposal; public procurement procedures)"))

    # --- account managers (SnowTelco staff) ------------------------------------------------------
    person = sid("STAFF_PERSON", "200000 + a.AM_N")
    full = "n.GIVEN1 || ' ' || n.FAMILY_MOTHER || ' ' || n.FAMILY_FATHER"
    s.append(Entity(
        "INDIVIDUAL", AMS, person,
        {"PARTY.VALID_FOR_START_DATE_TIME": "a.START_DATE::TIMESTAMP_NTZ", "GENDER": "IFF(a.GENDER = 'F', 'Feminino', 'Masculino')",
         "ALIVE_DURING": "TO_VARCHAR(a.BIRTH_DATE, 'YYYY-MM-DD') || '/'"},
        label="account managers (people)"))
    s.append(Entity(
        "INDIVIDUAL_NAME", AMS, sid("STAFF_PERSON_NAME", "200000 + a.AM_N"),
        {"INDIVIDUAL_ID": person, "PARTY_ID": person, "LANGUAGE_ID": sid("LANGUAGE", "1"),
         "GIVEN_NAMES": "n.GIVEN1", "FAMILY_NAMES": "n.FAMILY_MOTHER || ' ' || n.FAMILY_FATHER", "PREFERRED_GIVEN_NAME": "n.GIVEN1",
         "FORMATTED_NAME": full, "LEGAL_NAME": full, "FORM_OF_ADDRESS": "IFF(a.GENDER = 'F', 'Sra.', 'Sr.')",
         "PARTY_NAME.VALID_FOR_START_DATE_TIME": "a.START_DATE::TIMESTAMP_NTZ"},
        label="account manager names"))
    s.append(Entity(
        "SALES_AGENT", AMS, AM_ROLE.format(n="a.AM_N"),
        {"PARTY_ID": person, "ORGANIZATION_ID": sid("PROVIDER_PARTY", "1"),
         "PARTY_ROLE_SPECIFICATION_ID": sid("SALES_ROLE_SPEC", "3"), "ENTITY_SPECIFICATION_ID": sid("SALES_ROLE_SPEC", "3"),
         "PARTY_ROLE.STATUS": "IFF(a.END_DATE IS NULL, 'Ativo', 'Cessado')",
         "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "a.START_DATE::TIMESTAMP_NTZ", "PARTY_ROLE.VALID_FOR_END_DATE_TIME": "a.END_DATE::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'GC' || LPAD(a.AM_N::VARCHAR, 5, '0')",
         "ROOT_ENTITY.NAME": "IFF(a.GENDER = 'F', 'Gestora', 'Gestor') || IFF(a.BOOK = 'GRANDES_CONTAS', ' de grandes contas', ' de conta PME') || ' - ' || a.REGION",
         "ROOT_ENTITY.DESCRIPTION": "IFF(a.BOOK = 'GRANDES_CONTAS', 'Carteira de clientes empresariais e públicos', 'Carteira de pequenas e médias empresas') || ', ' || a.REGION"},
        label="account managers (role; ORGANIZATION_ID = SnowTelco)"))
    s.append(Link(
        "PARTY_ROLE_INVOLVED_IN_CUSTOMER_PRODUCT_ORDER", f"{W}.W_ORDER_AM a",
        {"CUSTOMER_PRODUCT_ORDER_ID": sid("ORDER", "a.ORDER_N"), "PARTY_ROLE2_ID": AM_ROLE.format(n="a.AM_N")},
        label="account-managed order -> account manager"))

    # --- prospects that never became customers -----------------------------------------------------
    pp = sid("PROSPECT_PERSON", "p.PP_N")
    s.append(Entity(
        "INDIVIDUAL", PROSPECT_PERSONS, pp,
        {"PARTY.VALID_FOR_START_DATE_TIME": "p.D::TIMESTAMP_NTZ", "GENDER": "IFF(p.GENDER = 'F', 'Feminino', 'Masculino')",
         "ALIVE_DURING": "TO_VARCHAR(p.BIRTH_DATE, 'YYYY-MM-DD') || '/'"},
        label="prospect persons"))
    pfull = "p.GIVEN1 || COALESCE(' ' || p.GIVEN2, '') || COALESCE(' ' || p.FAMILY_MOTHER, '') || ' ' || p.FAMILY_FATHER"
    s.append(Entity(
        "INDIVIDUAL_NAME", PROSPECT_PERSONS, sid("PROSPECT_PERSON_NAME", "p.PP_N"),
        {"INDIVIDUAL_ID": pp, "PARTY_ID": pp, "LANGUAGE_ID": sid("LANGUAGE", "1"),
         "GIVEN_NAMES": "p.GIVEN1 || COALESCE(' ' || p.GIVEN2, '')", "FAMILY_NAMES": "COALESCE(p.FAMILY_MOTHER || ' ', '') || p.FAMILY_FATHER",
         "PREFERRED_GIVEN_NAME": "p.GIVEN1", "FORMATTED_NAME": pfull, "LEGAL_NAME": pfull,
         "FORM_OF_ADDRESS": "IFF(p.GENDER = 'F', 'Sra.', 'Sr.')", "PARTY_NAME.VALID_FOR_START_DATE_TIME": "p.D::TIMESTAMP_NTZ"},
        label="prospect person names"))
    s.append(Entity(
        "EMAIL_CONTACT", PROSPECT_PERSONS, sid("PROSPECT_EMAIL", "p.PP_N"),
        {"EMAIL_ADDRESS": "k.EMAIL", "VALID_FOR_START_DATE_TIME": "p.D::TIMESTAMP_NTZ",
         "ROOT_ENTITY.NAME": "'Email'", "CONTACT_MEDIUM_SPECIFICATION_ID": sid("CONTACT_MEDIUM_SPEC", "1")},
        where="k.EMAIL IS NOT NULL", label="prospect e-mail addresses"))
    s.append(Entity(
        "TELEPHONE_NUMBER", PROSPECT_PERSONS, sid("PROSPECT_PHONE", "p.PP_N"),
        {"NUMBER": "k.MOBILE", "TYPE": "'Telemóvel'", "VALID_FOR_START_DATE_TIME": "p.D::TIMESTAMP_NTZ",
         "ROOT_ENTITY.NAME": "'Telefone de contacto'", "CONTACT_MEDIUM_SPECIFICATION_ID": sid("CONTACT_MEDIUM_SPEC", "2")},
        label="prospect phone numbers"))
    s.append(Link("PARTY_CONTACT_ABLE_VIA", PROSPECT_PERSONS, {"CONTACT_MEDIUM_ID": sid("PROSPECT_EMAIL", "p.PP_N"), "PARTY_ID": pp},
                  where="k.EMAIL IS NOT NULL", label="prospect person -> e-mail"))
    s.append(Link("PARTY_CONTACT_ABLE_VIA", PROSPECT_PERSONS, {"CONTACT_MEDIUM_ID": sid("PROSPECT_PHONE", "p.PP_N"), "PARTY_ID": pp},
                  label="prospect person -> phone"))

    po = sid("PROSPECT_ORG", "p.PO_N")
    s.append(Entity(
        "ATOMIC_ORGANIZATION", PROSPECT_ORGS, po,
        {"PARTY.ID": "p.NIPC", "PARTY.VALID_FOR_START_DATE_TIME": "p.D::TIMESTAMP_NTZ", "IS_LEGAL_ENTITY": "TRUE",
         "TYPE": "CASE WHEN p.LEGAL_NAME LIKE '%S.A.' THEN 'Sociedade anónima' WHEN p.LEGAL_NAME LIKE '%Unipessoal%' "
                 "THEN 'Sociedade unipessoal por quotas' ELSE 'Sociedade por quotas' END"},
        label="prospect companies"))
    s.append(Entity(
        "ORGANIZATION_NAME", PROSPECT_ORGS, sid("PROSPECT_ORG_NAME", "p.PO_N"),
        {"TRADING_NAME": "p.LEGAL_NAME", "NAME_TYPE": "'Denominação social'", "ORGANIZATION_ID": po, "PARTY_ID": po,
         "LANGUAGE_ID": sid("LANGUAGE", "1"), "VALID_FOR_START_DATE_TIME": "p.D::TIMESTAMP_NTZ"},
        label="prospect company names"))
    s.append(Entity(
        "EMAIL_CONTACT", PROSPECT_ORGS, sid("PROSPECT_ORG_EMAIL", "p.PO_N"),
        {"EMAIL_ADDRESS": "p.EMAIL", "VALID_FOR_START_DATE_TIME": "p.D::TIMESTAMP_NTZ",
         "ROOT_ENTITY.NAME": "'Email comercial'", "CONTACT_MEDIUM_SPECIFICATION_ID": sid("CONTACT_MEDIUM_SPEC", "1")},
        label="prospect company e-mail addresses"))
    s.append(Entity(
        "TELEPHONE_NUMBER", PROSPECT_ORGS, sid("PROSPECT_ORG_PHONE", "p.PO_N"),
        {"NUMBER": "p.MOBILE", "TYPE": "'Telemóvel'", "VALID_FOR_START_DATE_TIME": "p.D::TIMESTAMP_NTZ",
         "ROOT_ENTITY.NAME": "'Telefone de contacto'", "CONTACT_MEDIUM_SPECIFICATION_ID": sid("CONTACT_MEDIUM_SPEC", "2")},
        label="prospect company phone numbers"))
    s.append(Link("PARTY_CONTACT_ABLE_VIA", PROSPECT_ORGS, {"CONTACT_MEDIUM_ID": sid("PROSPECT_ORG_EMAIL", "p.PO_N"), "PARTY_ID": po},
                  label="prospect company -> e-mail"))
    s.append(Link("PARTY_CONTACT_ABLE_VIA", PROSPECT_ORGS, {"CONTACT_MEDIUM_ID": sid("PROSPECT_ORG_PHONE", "p.PO_N"), "PARTY_ID": po},
                  label="prospect company -> phone"))

    pb = sid("PUB_BODY", "b.BODY_N")
    s.append(Entity(
        "ATOMIC_ORGANIZATION", PUB_BODIES, pb,
        {"PARTY.ID": "b.NIPC", "PARTY.VALID_FOR_START_DATE_TIME": "b.FIRST_D::TIMESTAMP_NTZ", "IS_LEGAL_ENTITY": "TRUE",
         "TYPE": "'Entidade pública'"},
        label="public bodies SnowTelco bid to and does not serve"))
    s.append(Entity(
        "ORGANIZATION_NAME", PUB_BODIES, sid("PUB_BODY_NAME", "b.BODY_N"),
        {"TRADING_NAME": "b.LEGAL_NAME", "NAME_TYPE": "'Designação oficial'", "ORGANIZATION_ID": pb, "PARTY_ID": pb,
         "LANGUAGE_ID": sid("LANGUAGE", "1"), "VALID_FOR_START_DATE_TIME": "b.FIRST_D::TIMESTAMP_NTZ"},
        label="public body names"))

    # --- prospect roles and leads -------------------------------------------------------------------
    s.append(Entity(
        "PROSPECT", PROSPECTS, sid("PROSPECT", "p.PROSPECT_N"),
        {"PARTY_ID": party_sid("p.PARTY_KIND", "p.PARTY_N"), "ORGANIZATION_ID": org_sid("p.PARTY_KIND", "p.PARTY_N"),
         "PARTY_ROLE_SPECIFICATION_ID": sid("SALES_ROLE_SPEC", "1"), "ENTITY_SPECIFICATION_ID": sid("SALES_ROLE_SPEC", "1"),
         "PARTY_ROLE.STATUS": "p.STATUS",
         "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "p.START_DATE::TIMESTAMP_NTZ", "PARTY_ROLE.VALID_FOR_END_DATE_TIME": "p.END_DATE::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'PC-' || YEAR(p.START_DATE) || '-' || LPAD(p.PROSPECT_N::VARCHAR, 7, '0')",
         "ROOT_ENTITY.NAME": "'Potencial cliente - ' || p.SEG_NAME"},
        label="prospect roles (one per lead or new-business deal)"))
    s.append(Link("SEGMENT_CLASSIFIES_ROOT_ENTITY", PROSPECTS,
                  {"ROOT_ENTITY_ID": sid("PROSPECT", "p.PROSPECT_N"), "SEGMENT_ID": sid("MARKET_SEGMENT", "p.SEG_N")},
                  label="prospect role -> market segment"))
    s.append(Entity(
        "SALES_LEAD", LEADS, sid("LEAD", "l.LEAD_N"),
        {"RELATED_SALES_LEAD_ID": sid("PROSPECT", "l.PROSPECT_N"),
         "ROOT_ENTITY.ID": "l.LEAD_REF",
         "ROOT_ENTITY.NAME": "COALESCE('Interesse em ' || l.OFFER_NAME, 'Pedido de proposta empresarial') || ' (' || " + SOURCE_PT + " || ')'",
         "ROOT_ENTITY.DESCRIPTION": "'Lead de ' || " + SOURCE_PT + " || ' em ' || TO_VARCHAR(l.LEAD_DATE, 'YYYY-MM-DD') || ': ' || "
                                    "CASE l.OUTCOME WHEN 'CONVERTIDA' THEN 'convertida' || COALESCE(' na encomenda ' || l.ORDER_REF, ' em proposta aceite') "
                                    "|| ' em ' || TO_VARCHAR(l.CLOSE_DATE, 'YYYY-MM-DD') "
                                    "WHEN 'PERDIDA' THEN 'perdida em ' || TO_VARCHAR(l.CLOSE_DATE, 'YYYY-MM-DD') || COALESCE(' (' || l.LOST_REASON || ')', '') "
                                    "ELSE 'em curso' END"},
        label="sales leads"))
    s.append(Link("SALES_LEAD_CONCERNS_PRODUCT_OFFERING", LEADS,
                  {"PRODUCT_OFFERING_ID": sid("OFFER_SPEC", "l.OFFER_N"), "SALES_TRAIL_ID": sid("LEAD", "l.LEAD_N")},
                  where="l.OFFER_N IS NOT NULL", label="lead -> offering of interest"))
    s.append(Link("SEGMENT_CLASSIFIES_ROOT_ENTITY", LEADS,
                  {"ROOT_ENTITY_ID": sid("LEAD", "l.LEAD_N"), "SEGMENT_ID": sid("MARKET_SEGMENT", "l.SEG_N")},
                  label="lead -> market segment"))
    s.append(Link("SALES_LEAD_LEADS_TO_SALES_OPPORTUNITY", LEADS,
                  {"SALES_OPPORTUNITY_ID": sid("OPPORTUNITY", "l.OPP_N"), "SALES_TRAIL_ID": sid("LEAD", "l.LEAD_N")},
                  where="l.OPP_N IS NOT NULL", label="inbound request -> the deal it became"))

    # --- opportunities -------------------------------------------------------------------------------
    s.append(Link(
        "SALES_OPPORTUNITY", OPPS,
        {"SALES_OPPORTUNITY_ID": sid("OPPORTUNITY", "o.OPP_N"), "ID": "o.OPP_REF",
         "STATUS": "CASE o.OUTCOME WHEN 'GANHA' THEN 'Ganha' WHEN 'PERDIDA' THEN 'Perdida' ELSE 'Em negociação' END",
         "TYPE": KIND_PT + " || COALESCE(' (' || " + PROCEDURE_PT + " || ')', '')",
         "FREQUENCY": "'Mensal'", "VALUE": "o.MRR", "VALUE_CURRENCY": "'EUR'",
         "VALID_FOR_START_DATE_TIME": "o.OPEN_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "o.CLOSE_DATE::TIMESTAMP_NTZ"},
        label="sales opportunities (value: monthly recurring, list prices, VAT excluded)"))
    s.append(Link(
        "SALES_OPPORTUNITY_ITEM", f"{W}.W_OPP_ITEM i JOIN {W}.L_SALES_OPP o ON o.OPP_N = i.OPP_N JOIN {W}.L_OFFER lo ON lo.OFFER_CODE = i.OFFER_CODE",
        {"SALES_OPPORTUNITY_ITEM_ID": sid("OPP_ITEM", "i.OPP_N * 100 + i.ITEM_K"), "ID": "o.OPP_REF || '/' || i.ITEM_K",
         "VALUE": "i.MRR", "VALUE_CURRENCY": "'EUR'", "SALES_OPPORTUNITY_ID": sid("OPPORTUNITY", "i.OPP_N"),
         "PRODUCT_OFFERING_ID": sid("OFFER_SPEC", "lo.OFFER_N")},
        label="opportunity items (offering x lines)"))
    involved = f"""(SELECT OPP_N, {sid('PROSPECT', 'PROSPECT_N')} AS ROLE_ID FROM {W}.W_OPPORTUNITY WHERE KIND = 'NOVO_CLIENTE'
 UNION ALL SELECT OPP_N, {sid('CUSTOMER', 'CUST_N')} FROM {W}.W_OPPORTUNITY WHERE KIND <> 'NOVO_CLIENTE'
 UNION ALL SELECT OPP_N, {AM_ROLE.format(n='AM_N')} FROM {W}.W_OPPORTUNITY
 UNION ALL SELECT o.OPP_N, {sid('COMPETITOR', 'c.ORG_N')} FROM {W}.W_OPPORTUNITY o JOIN {W}.W_COMPETITOR c ON c.OPERATOR = o.COMPETITOR) x"""
    s.append(Link("PARTY_ROLE_INVOLVED_IN_SALES_OPPORTUNITY", involved,
                  {"SALES_OPPORTUNITY_ID": sid("OPPORTUNITY", "x.OPP_N"), "PARTY_ROLE_ID": "x.ROLE_ID"},
                  label="opportunity -> prospect or customer, account manager, competitor (winner or incumbent)"))

    # --- quotes: the pipeline record and the document sent ----------------------------------------------
    s.append(Link(
        "SALES_QUOTE", QUOTES,
        {"SALES_QUOTE_ID": sid("QUOTE", "q.QUOTE_N"), "ID": "q.QUOTE_REF", "STATUS": "q.STATUS", "FREQUENCY": "'Mensal'",
         "VALUE": "q.VALUE", "VALUE_CURRENCY": "'EUR'",
         "VALID_FOR_START_DATE_TIME": "q.QUOTE_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "q.VALID_TO::TIMESTAMP_NTZ",
         "SALES_OPPORTUNITY_ID": sid("OPPORTUNITY", "q.OPP_N"), "SALES_QUOTE_SPECIFICATION_ID": sid("QUOTE_SPEC", "q.SPEC_N")},
        label="sales quotes (one per version)"))
    s.append(Link("SALES_QUOTE_MANAGED_BY", QUOTES,
                  {"PARTY_ROLE_ID": AM_ROLE.format(n="q.AM_N"), "SALES_QUOTE_ID": sid("QUOTE", "q.QUOTE_N")},
                  label="quote -> account manager"))
    s.append(Link("CUSTOMER_PRODUCT_ORDER_PROPOSED_BY_SALES_QUOTE", f"{W}.W_QUOTE_ORDER qo",
                  {"CUSTOMER_PRODUCT_ORDER_ID": sid("ORDER", "qo.ORDER_N"), "SALES_QUOTE_ID": sid("QUOTE", "qo.QUOTE_N")},
                  label="accepted quote -> the orders it proposed"))
    value = EUR_TXT.format(x="q.VALUE")
    s.append(Entity(
        "CUSTOMER_QUOTE", QUOTES, sid("CUSTOMER_QUOTE", "q.QUOTE_N"),
        {"BUSINESS_INTERACTION.ID": "q.QUOTE_REF", "START_DATE": "q.QUOTE_DATE::TIMESTAMP_NTZ", "END_DATE": "q.VALID_TO::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.STATUS": "q.STATUS", "BUSINESS_INTERACTION_TYPE_ID": sid("BI_TYPE", "9"),
         "BUSINESS_INTERACTION.DESCRIPTION": "q.SPEC_NAME || ' v' || q.VERSION || ' para ' || q.PARTY_NAME || ': ' || q.LINES || ' linhas, ' || "
                                             + value + " || ' por mês sem IVA'"
                                             " || IFF(q.DISCOUNT_PCT > 0, ', desconto de ' || ROUND(q.DISCOUNT_PCT * 100) || '% sobre o preço de tabela', '')"
                                             " || IFF(q.HAS_ADESAO_DISCOUNT, '; 25% de desconto nos primeiros 6 meses', '')"
                                             " || '; válida até ' || TO_VARCHAR(q.VALID_TO, 'YYYY-MM-DD')"},
        label="customer quotes (the proposal document; same ID as the sales quote)"))
    s.append(Link(
        "BUSINESS_INTERACTION_ITEM", QUOTE_ITEMS,
        {"BUSINESS_INTERACTION_ITEM_ID": sid("QUOTE_ITEM", "i.QUOTE_N * 100 + i.ITEM_K"), "BUSINESS_INTERACTION_ID": sid("CUSTOMER_QUOTE", "i.QUOTE_N"),
         "PRODUCT_OFFERING_ID": sid("OFFER_SPEC", "lo.OFFER_N"), "ACTION": "IFF(q.KIND IN ('RENOVACAO', 'RETENCAO'), 'Renovação', 'Adesão')",
         "QUANTITY": "i.QTY::VARCHAR"},
        label="quote items (offering and number of lines)"))
    s.append(Link(
        "BUSINESS_INTERACTION_ITEM_PRICE",
        QUOTE_ITEMS + f"\nJOIN {W}.L_PRICE lp ON lp.OFFER_CODE = i.OFFER_CODE AND q.QUOTE_DATE BETWEEN lp.VALID_FROM AND COALESCE(lp.VALID_TO, '9999-12-31')",
        {"BUSINESS_INTERACTION_ITEM_PRICE_ID": sid("QUOTE_ITEM_PRICE", "i.QUOTE_N * 100 + i.ITEM_K"),
         "BUSINESS_INTERACTION_ITEM_ID": sid("QUOTE_ITEM", "i.QUOTE_N * 100 + i.ITEM_K"),
         "PRICE": "i.UNIT_PRICE", "PRICE_CURRENCY": "'EUR'", "QUANTITY": "i.QTY::VARCHAR",
         "DESCRIPTION": "'Mensalidade por linha, sem IVA' || IFF(i.UNIT_PRICE < i.LIST_PRICE, ' (preço de tabela ' || "
                        + EUR_TXT.format(x="i.LIST_PRICE") + " || ')', '')",
         "PRODUCT_OFFERING_PRICE_ID": sid("OFFER_PRICE", "lp.PRICE_N")},
        label="quote item prices (monthly unit price per line)"))
    s.append(Entity(
        "PARTY_INTERACTION_ROLE", QUOTES, sid("QUOTE_ROLE", "q.QUOTE_N * 10 + 1"),
        {"BUSINESS_INTERACTION_ROLE.NAME": "'Destinatário da proposta'", "BUSINESS_INTERACTION_ID": sid("CUSTOMER_QUOTE", "q.QUOTE_N"),
         "PARTY_ID": party_sid("q.PARTY_KIND", "q.PARTY_N"),
         "PARTY_ROLE_ID": f"IFF(q.KIND = 'NOVO_CLIENTE', {sid('PROSPECT', 'q.PROSPECT_N')}, {sid('CUSTOMER', 'q.CUST_N')})"},
        label="customer quote -> addressee (prospect or customer)"))
    s.append(Entity(
        "PARTY_INTERACTION_ROLE", QUOTES, sid("QUOTE_ROLE", "q.QUOTE_N * 10 + 2"),
        {"BUSINESS_INTERACTION_ROLE.NAME": "'Gestor de conta'", "BUSINESS_INTERACTION_ID": sid("CUSTOMER_QUOTE", "q.QUOTE_N"),
         "PARTY_ID": sid("STAFF_PERSON", "200000 + q.AM_N"), "PARTY_ROLE_ID": AM_ROLE.format(n="q.AM_N")},
        label="customer quote -> account manager"))
    s.append(Link("CUSTOMER_REQUESTS", QUOTES,
                  {"CUSTOMER_QUOTE_ID": sid("CUSTOMER_QUOTE", "q.QUOTE_N"), "CUSTOMER_ID": sid("CUSTOMER", "q.CUST_N")},
                  where="q.KIND <> 'NOVO_CLIENTE'", label="customer quote -> existing customer"))

    # --- the contract a won deal signs (SID SalesQuoteAgreement: the accepted quote agreed
    # through a legally binding agreement that the opportunity leads to). It covers the
    # deal's term; each line keeps its own minimum-term contract (products.py).
    won = f"""{W}.L_SALES_QUOTE q
JOIN {W}.W_OPPORTUNITY o ON o.OPP_N = q.OPP_N"""
    term_end = "DATEADD(month, o.CONTRACT_MONTHS, o.CLOSE_DATE)"
    s.append(Entity(
        "SALES_QUOTE_AGREEMENT", won, sid("DEAL_AGREEMENT", "q.OPP_N"),
        {"SALES_QUOTE_ID": sid("QUOTE", "q.QUOTE_N"),
         "LEGALY_BINDING_AGREEMENT_SPECIFICATION_ID": sid("AGREEMENT_SPEC", "2"), "AGREEMENT_SPECIFICATION_ID": sid("AGREEMENT_SPEC", "2"),
         "SALES_OPPORTUNITY_ID": sid("OPPORTUNITY", "q.OPP_N"),
         "DOCUMENT_NUMBER": "'CTE-' || YEAR(o.CLOSE_DATE) || '-' || LPAD(q.OPP_N::VARCHAR, 6, '0')",
         "AGREEMENT.STATUS": f"IFF({term_end} <= '<% end_date %>', 'Terminado', 'Em vigor')",
         "AGREEMENT.TYPE": "'Contrato de prestação de serviços'" + " || IFF(o.PROCEDURE IS NULL, '', ' (contrato público)')",
         "STATEMENT_OF_INTENT": "'Prestação de serviços de comunicações eletrónicas por ' || o.CONTRACT_MONTHS || ' meses - ' || q.LINES || ' linhas, '"
                                f" || {EUR_TXT.format(x='q.VALUE')} || ' por mês sem IVA'",
         "AGREEMENT.VALID_FOR_START_DATE_TIME": "o.CLOSE_DATE::TIMESTAMP_NTZ", "AGREEMENT.VALID_FOR_END_DATE_TIME": f"{term_end}::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.ID": "'CTE-' || YEAR(o.CLOSE_DATE) || '-' || LPAD(q.OPP_N::VARCHAR, 6, '0')",
         "BUSINESS_INTERACTION.START_DATE": "o.CLOSE_DATE::TIMESTAMP_NTZ", "BUSINESS_INTERACTION.END_DATE": f"{term_end}::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.STATUS": f"IFF({term_end} <= '<% end_date %>', 'Concluído', 'Ativo')",
         "BUSINESS_INTERACTION.DESCRIPTION": "'Contrato ' || q.PARTY_NAME || ' - ' || q.QUOTE_REF",
         "ROOT_ENTITY.NAME": "'Contrato ' || q.PARTY_NAME"},
        where="q.STATUS = 'Aceite'", label="contracts signed for won deals (the accepted quote's agreement)"))
    s.append(Link("AGREEMENT_INVOLVES", won,
                  {"AGREEMENT_ID": sid("DEAL_AGREEMENT", "q.OPP_N"), "AGREEMENT_ROLE_ID": sid("AGREEMENT_ROLE", "o.CUST_N")},
                  where="q.STATUS = 'Aceite'", label="deal contract -> holder (the customer's contract role)"))

    # --- competitors ------------------------------------------------------------------------------------
    comps = f"{W}.W_COMPETITOR c"
    s.append(Entity(
        "COMPETITOR", comps, sid("COMPETITOR", "c.ORG_N"),
        {"PARTY_ID": sid("EXT_ORG", "c.ORG_N"), "ORGANIZATION_ID": sid("EXT_ORG", "c.ORG_N"),
         "PARTY_ROLE_SPECIFICATION_ID": sid("SALES_ROLE_SPEC", "2"), "ENTITY_SPECIFICATION_ID": sid("SALES_ROLE_SPEC", "2"),
         "PARTY_ROLE.STATUS": "'Ativo'", "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "c.SINCE_DATE::TIMESTAMP_NTZ",
         "DATE_CREATED": "c.SINCE_DATE::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'CONC-' || UPPER(c.OPERATOR)", "ROOT_ENTITY.NAME": "c.OPERATOR",
         "ROOT_ENTITY.DESCRIPTION": "'Operador concorrente: ' || c.LEGAL_NAME"},
        label="competitors (the national operators)"))
    s.append(Link(
        "COMPETITOR_MARKET_SEGMENT", f"{W}.W_COMPETITOR_SEGMENT c JOIN {W}.L_SEGMENT g ON g.CUST_TYPE = c.CUST_TYPE",
        {"COMPETITOR_MARKET_SEGMENT_ID": sid("COMPETITOR_SEGMENT", "c.ORG_N * 10 + g.SEG_N"), "RANK": "c.RANK",
         "PLANNED_MARKET_ENTRY_DATE": "c.ENTRY_DATE::TIMESTAMP_NTZ", "VALID_FOR_START_DATE_TIME": "COALESCE(c.ENTRY_DATE, '2005-01-02')::TIMESTAMP_NTZ",
         "MARKET_SEGMENT_ID": sid("MARKET_SEGMENT", "g.SEG_N"), "COMPETITOR_ID": sid("COMPETITOR", "c.ORG_N")},
        label="competitor -> market segments it sells to (rank by ANACOM share)"))
    cis = f"{W}.L_SALES_CI c"
    s.append(Link(
        "COMPETITOR_INTELLIGENCE", cis,
        {"COMPETITOR_INTELLIGENCE_ID": sid("COMPETITOR_INTEL", "c.CI_N"), "ID": "'CI-' || LPAD(c.CI_N::VARCHAR, 5, '0')",
         "DESCRIPTION": "IFF(STARTSWITH(LOWER(c.OFFER_NAME), LOWER(c.BRAND)), '', c.BRAND || ' ') || c.OFFER_NAME || ': ' || "
                        + EUR_TXT.format(x="c.MONTHLY_PRICE_EUR") + " || ' por mês'"
                        " || COALESCE(', ' || c.DATA_GB || ' GB', '') || COALESCE(', ' || c.DOWNLOAD_MBPS || ' Mbps', '')"
                        " || IFF(COALESCE(c.LOYALTY_MONTHS, 0) > 0, ', fidelização ' || c.LOYALTY_MONTHS || ' meses', ', sem fidelização')",
         "VALID_FOR_START_DATE_TIME": "c.VALID_FROM::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "c.VALID_TO::TIMESTAMP_NTZ"},
        label="competitor intelligence: retail offers over time"))
    s.append(Link("COMPETITOR_ANALYZED_USING", cis,
                  {"COMPETITOR_INTELLIGENCE_ID": sid("COMPETITOR_INTEL", "c.CI_N"), "COMPETITOR_ID": sid("COMPETITOR", "c.ORG_N")},
                  label="competitor -> its offers"))
    s.append(Link("COMPETITOR_INTELLIGENCE_PERTAINS_TO", cis,
                  {"PRODUCT_OFFERING_ID": sid("OFFER_SPEC", "c.COMPARABLE_OFFER_N"), "COMPETITOR_INTELLIGENCE_ID": sid("COMPETITOR_INTEL", "c.CI_N")},
                  label="competitor offer -> SnowTelco's comparable offering"))
    s.append(Link(
        "COMPETITOR_INTELLIGENCE_PARTY_ROLE", cis,
        {"COMPETITOR_INTELLIGENCE_PARTY_ROLE_ID": sid("CI_SOURCE", "c.CI_N"), "CI_SOURCE": "c.CI_SOURCE",
         "DATE_ACQUIRED": "c.VALID_FROM::TIMESTAMP_NTZ", "DESCRIPTION": "'Preço publicado: ' || c.SOURCE_URL",
         "PARTY_ROLE_ID": sid("SERVICE_PROVIDER", "1"), "COMPETITOR_INTELLIGENCE_ID": sid("COMPETITOR_INTEL", "c.CI_N")},
        label="competitor offer -> source (gathered by SnowTelco)"))
    s.append(Entity(
        "ATOMIC_COMP_INTEL_CHARACTERISTIC", f"{W}.L_SALES_CI_CHAR k", sid("CI_CHAR", "k.CHAR_N"),
        {"ID": "'CIC-' || k.CHAR_N", "NAME": "k.NAME", "VALUE_TYPE": "k.VALUE_TYPE", "DESCRIPTION": "k.NAME || COALESCE(' (' || k.UNIT || ')', '')",
         "MIN_CARDINALITY": "0", "MAX_CARDINALITY": "1", "EXTENSIBLE": "FALSE"},
        label="competitor offer characteristics"))
    vals_src = f"{W}.L_SALES_CI_VALUE v"
    s.append(Link(
        "COMPETITOR_INTEL_CHARACTERISTIC_VALUE", vals_src,
        {"COMPETITOR_INTEL_CHARACTERISTIC_VALUE_ID": sid("CI_CHAR_VALUE", "v.CI_N * 10 + v.CHAR_N"), "VALUE": "v.VALUE",
         "VALUE_TYPE": "v.VALUE_TYPE", "UNIT_OF_MEASURE": "v.UNIT", "IS_DEFAULT": "FALSE",
         "VALID_FOR_START_DATE_TIME": "v.VALID_FROM::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "v.VALID_TO::TIMESTAMP_NTZ",
         "COMPETITOR_INTEL_CHARACTERISTIC_ID": sid("CI_CHAR", "v.CHAR_N")},
        label="competitor offer characteristic values"))
    s.append(Link("COMPETITOR_INTELLIGENCE_DESCRIBED_BY_COMPETITOR_INTEL_CHARACTERISTIC", vals_src,
                  {"COMPETITOR_INTEL_CHARACTERISTIC_ID": sid("CI_CHAR", "v.CHAR_N"), "COMPETITOR_INTELLIGENCE_ID": sid("COMPETITOR_INTEL", "v.CI_N")},
                  label="competitor offer -> characteristics"))
    s.append(Link("COMPETITOR_INTELLIGENCE_DESCRIBED_BY_COMPETITOR_INTEL_CHARACTERISTIC_VALUE", vals_src,
                  {"COMPETITOR_INTEL_CHARACTERISTIC_VALUE_ID": sid("CI_CHAR_VALUE", "v.CI_N * 10 + v.CHAR_N"),
                   "COMPETITOR_INTELLIGENCE_ID": sid("COMPETITOR_INTEL", "v.CI_N")},
                  label="competitor offer -> characteristic values"))
    return s
