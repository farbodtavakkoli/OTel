"""SID load module (data release V5): the catalogue behind what SnowTelco sells and bills: catalogues and
their candidates, price alterations (the discounts the bills apply), specification characteristics, their
values and uses, specification types, composites and realisations, the roaming accumulators and the
financial charges of the bills. The links the bills, products, orders and usage carry to these rows are set
in billing.py, products.py, orders.py, rating.py and usage.py; the re-typings of their rows (network
products and services, amendments, legally binding items, migrations, fees) are made there too.

Nothing here is a new fact: every row follows from the world model or from what SID already holds,
by the rule stated next to it. This module imports no other load module at import time (they import
its helpers), only inside specs()."""
from __future__ import annotations

from sidload import Entity, Link

from .ids import CODES, W, q, register, sid, ucv

register("catalog_links", {
    "CL_CATALOG": 151, "CL_SERVICE_CANDIDATE": 152, "CL_CHAR_USE": 153, "CL_CHAR_VALUE": 154, "CL_CHAR_VALUE_USE": 155,
    "CL_SPEC_TYPE": 156, "CL_SPEC": 157, "CL_STAT_SPEC": 158, "CL_STAT": 159, "CL_STAT_BALANCE": 160,
    "CL_PARTY_ROLE_SPEC": 161, "CL_TEST": 162, "CL_OFFER_TERM": 163, "CL_SPEC_REL": 164, "CL_SERVICE_REL": 165,
    "CL_SEGMENT_CHAR": 166, "CL_FIN_CHARGE": 167, "CL_SMALL": 168,
})

T12 = 1000000000000   # 10^12: local-number offset between the classes that share a code
CORE = "SID_CORE"     # the SID database: rows other modules wrote earlier in the load are read from it
SYNTH = "_SOURCE_SYSTEM = 'SNOWTELCO_SYNTH'"


def ext(code: int, n: str) -> str:
    """ID in another V5 module's code, by its published scheme (discovery 'V5 IDs: <module>')."""
    return f"{W}.SYN_ID({code}, {n})"


# --- helpers the modules that insert the linked rows use --------------------------------------------
def segment_spec(segment_code, local: str) -> str:
    """Segment (party profile) specification of a segment: one per segment, n = 1e12 + the segment's
    type code * 1e6 + its local number (10 market segments, 709 wave lists, 750 campaign groups)."""
    return sid("CL_SPEC", f"{T12} + {segment_code} * 1000000 + {local}")


EINVOICE_DISCOUNT = "Desconto fatura eletrónica"
SIGNUP_DISCOUNT = "Desconto de adesão (6 meses)"
LOYALTY_DISCOUNT = "Desconto de fidelização"


def discount_alteration(c: str = "c", m: str = "m") -> str:
    """Product price alteration a billed discount line applies (c: the charge with SUB_N and DESCRIPTION;
    m: W_CHURN_MONTH of the bill's customer and month, joined for loyalty lines): the subscription's
    sign-up (1e12 + SUB_N) or e-invoice (2e12 + SUB_N) discount, or the loyalty discount of the renewed
    term (3e12 + SUB_N * 10 + TERM_K; (SUB_N, TERM_K) identifies the term of every loyalty line)."""
    return sid("PRODUCT_PRICE", f"CASE {c}.DESCRIPTION WHEN {q(EINVOICE_DISCOUNT)} THEN {2 * T12} + {c}.SUB_N "
                                f"WHEN {q(SIGNUP_DISCOUNT)} THEN {T12} + {c}.SUB_N ELSE {3 * T12} + {c}.SUB_N * 10 + {m}.TERM_K END")


def financial_charge(bill_n: str, k: str) -> str:
    """Financial charge of a bill and revenue code: one per bill and charge line type (rate spec k, 1-11)."""
    return sid("CL_FIN_CHARGE", f"{bill_n} * 12 + {k}")


def sales_spec(spec_code, local: str) -> str:
    """SnowTelco's sales (fulfilled) product specification of a product specification."""
    return sid("CL_PARTY_ROLE_SPEC", f"{spec_code} * 1000000 + {local}")


def usage_char_use(spec: str, k: str) -> str:
    """Use of usage characteristic k by usage specification spec (local numbers)."""
    return sid("CL_CHAR_USE", f"{T12} + ({spec}) * 100 + {k}")


def uv_service_spec(n: str) -> str:
    """Data bucket (usage volume service specification) of allowance n (rating.py ALLOWANCE_SPECS)."""
    return sid("CFS_SPEC", f"7100 + {n}")


def product_char_value(k: str, v: str) -> str:
    """Specification value a product characteristic value takes (NULL for number and term end)."""
    from .catalog import product_char_value_n  # catalog imports this module
    return sid("CL_CHAR_VALUE", product_char_value_n(k, v))


def commitment_clause(n: str) -> str:
    """W5's commitment clause of the minimum-term contract with local number n (interactions_links.py)."""
    return ext(285, n)


# Amendment specifications (AGREEMENT_SPEC local numbers) by W_CONTRACT_TERM.TERM_KIND. Since V5 a term
# is renewed only by a contract the customer signs (02_world_30): an accepted retention offer (7101) or a
# large company's or public body's renewal by contract (7102). V4's silent renewal (RENOVACAO_TACITA),
# which 7102 specified, no longer exists.
AMENDMENT_SPEC_N = {"REFIDELIZACAO": 7101, "RENOVACAO_CONTRATUAL": 7102}
# Offerings customers moved from, and to: the plan changes that happened (W_SUBSCRIPTION.PREV_SUB_N;
# W_SUB_CHANGE holds the planned ones), 14 pairs.
MIGRATION_SOURCES = f"""(SELECT p.OFFER_CODE AS FROM_CODE, s.OFFER_CODE AS TO_CODE, MIN(s.START_DATE) AS FIRST_MOVE, COUNT(*) AS MOVES
 FROM {W}.W_SUBSCRIPTION s JOIN {W}.W_SUBSCRIPTION p ON p.SUB_N = s.PREV_SUB_N
 WHERE p.OFFER_CODE <> s.OFFER_CODE GROUP BY 1, 2)"""



def snowtelco_offering(offer_n: str) -> str:
    """SnowTelco's role on one of its product offerings (PARTY_ROLE_PRODUCT_OFFERING): it markets, sells,
    bills and supports every offering of its catalogues (Floco is a SnowTelco brand)."""
    return sid("CL_PARTY_ROLE_SPEC", f"{2 * T12} + {offer_n}")


def product_char_value_use(comp_n: str, k: str, v: str) -> str:
    """Use, on the component's specification, of the value a product characteristic value (k, text v)
    takes (NULL for the free characteristics)."""
    from .catalog import product_char_value_n  # catalog imports this module
    return f"IFF(({product_char_value_n(k, v)}) IS NULL, NULL, {sid('CL_CHAR_VALUE_USE', f'({comp_n}) * 1000 + ({product_char_value_n(k, v)})')})"


# SnowTelco has no copper network: its ADSL lines (component DSL_30, sold only in Snow Casa Satélite)
# reach no OLT and run on MEO's wholesale bitstream access (02_world_99e). wholesale.py loads MEO's
# product specification and offering of that access (PRODUCT_SPEC and OFFER_SPEC 7901); SnowTelco
# buys them under a purchase specification and a purchase offering of its own.
MEO_ACCESS_N = 7901
MEO_PURCHASE_SPEC = sid("CL_PARTY_ROLE_SPEC", f"{T12} + 1")
MEO_PURCHASE_OFFERING = sid("CL_PARTY_ROLE_SPEC", f"{4 * T12} + 1")
MEO_ORG_N = 2   # W_ORG MEO (OPN-0002), partner role SYN_ID(120, 2)
DSL_COMPONENT = "DSL_30"


# --- specification types (ENTITY_SPECIFICATION_TYPE level; code 156) ---------------------------------
PRODUCT_CATEGORIES = [  # k, name, description
    (1, "Serviço móvel", "Tarifários móveis pós-pagos e pré-pagos, cartões de frota e cartões adicionais"),
    (2, "IoT / M2M", "Cartões de dados para equipamentos (máquina a máquina)"),
    (3, "Internet fixa", "Acessos de banda larga fixa em fibra (FTTH) e ADSL"),
    (4, "Televisão", "Serviço de televisão por IPTV ou satélite"),
    (5, "Voz fixa", "Telefone fixo com chamadas ilimitadas"),
    (6, "Pacotes de canais e streaming", "Pacotes premium de canais e plataforma de streaming"),
    (7, "Plafonds de dados", "Volume de dados móveis do ciclo mensal dos tarifários com plafond"),
    (8, "Pacotes convergentes", "Ofertas que juntam dois ou mais serviços numa só subscrição (2P a 5P)"),
    (9, "Telemóveis", "Equipamentos vendidos com os tarifários móveis"),
]
# The category of a component specification (alias c: L_COMPONENT_N).
COMPONENT_CATEGORY = ("CASE WHEN c.COMPONENT = 'M2M_1GB' THEN 2 WHEN c.LINE_TYPE = 'MOBILE' THEN 1 WHEN c.LINE_TYPE = 'BROADBAND' THEN 3 "
                      "WHEN c.LINE_TYPE = 'TV' THEN 4 WHEN c.LINE_TYPE = 'FIXED_VOICE' THEN 5 ELSE 6 END")
RESOURCE_TYPES = [  # k (156: 100 + k), name, description, ROOT_ENTITY.ID prefixes of its specifications
    (1, "Equipamento de cliente", "Cartões SIM, telemóveis, routers e boxes de televisão",
     ("RS-SIM", "RS-HANDSET", "RS-ONT", "RS-ROUTER", "RS-TV_BOX")),
    (2, "Células rádio", "Células LTE e NR das estações base", ("RS-CELL",)),
    (3, "Equipamento OLT", "OLT, subbastidores, slots, placas e portas da rede de acesso em fibra",
     ("RS-OLT", "RS-MA5800", "RS-ISAM", "RS-SLOT", "RS-H901", "RS-FGLT", "RS-FWLT", "RS-FANT", "RS-PORTA")),
    (4, "Rede ótica passiva", "Armários de rua, divisores, caixas de terminação e cabos de fibra",
     ("RS-ARM-ODN", "RS-DIV", "RS-CTO", "RS-CABO")),
    (5, "Backhaul", "Ligações de transmissão das estações base (fibra e feixe hertziano)", ("RS-BH",)),
    (6, "Armários e bastidores", "Armários outdoor dos sites e bastidores de central", ("RS-ARM-OUT", "RS-BAST")),
    (7, "Endereçamento IP", "Endereços IPv4 de gestão e de acesso e prefixos IPv6", ("RS-IPV",)),
    (8, "Numeração", "Números móveis, geográficos e M2M do Plano Nacional de Numeração", ("RS-NUM",)),
    (9, "Gateways de rede", "Gateways de banda larga (BNG) e de pacotes móveis (PGW)", ("RS-BNG", "RS-PGW")),
    (10, "Energia de site", "Sistemas de energia e geradores dos sites rádio", ("RS-ENERGIA", "RS-GERADOR")),
    (11, "Software de rede", "Versões de software da rede de acesso rádio e de firmware dos OLT", ("RS-SW",)),
]
SERVICE_TYPES = [(1, "Móvel", "Serviços sobre a rede móvel: voz, SMS e dados", "MOBILE"),
                 (2, "Internet fixa", "Acesso à internet em local fixo (FTTH ou ADSL)", "BROADBAND"),
                 (3, "Televisão", "Televisão por IPTV ou satélite, pacotes de canais e streaming", "TV"),
                 (4, "Voz fixa", "Telefone fixo sobre IP", "FIXED_VOICE")]
# Line type of each customer-facing service specification's type (TV packs and streaming are TV).
CFS_TYPE = "CASE cf.LINE_TYPE WHEN 'MOBILE' THEN 1 WHEN 'BROADBAND' THEN 2 WHEN 'FIXED_VOICE' THEN 4 ELSE 3 END"
# The resource-facing service specification a component's lines get (products.py LINES, alias c).
RFS_OF_COMPONENT = ("CASE WHEN c.LINE_TYPE = 'MOBILE' THEN 1 WHEN c.COMPONENT LIKE 'FIBRE%' THEN 2 WHEN c.COMPONENT LIKE 'DSL%' THEN 3 "
                    "WHEN c.COMPONENT = 'TV_SAT_100' THEN 5 WHEN c.LINE_TYPE = 'TV' THEN 4 WHEN c.LINE_TYPE = 'FIXED_VOICE' THEN 6 ELSE 7 END")
RFS_TYPE = {1: 1, 2: 2, 3: 2, 4: 3, 5: 3, 6: 4, 7: 3}
QUOTE_TYPES = [(1, "Proposta comercial privada", "Proposta de preço a uma empresa privada, negociada pelo gestor de conta", (1,)),
               (2, "Proposta em contratação pública", "Proposta a uma entidade pública num procedimento do Código dos Contratos "
                                                      "Públicos (ajuste direto, consulta prévia ou concurso público)", (2, 3, 4))]
CALENDAR_CATEGORIES = [  # n, name, condition on the entry's summary (fieldforce.py, care.py)
    (1, "Visita de instalação", "e.SUMMARY LIKE 'Instalação%'"), (2, "Visita de reparação", "e.SUMMARY LIKE 'Reparação%'"),
    (3, "Visita reagendada", "e.SUMMARY ILIKE '%reagendad%'"), (4, "Turno", "e.SUMMARY LIKE 'Turno%'"),
    (5, "Trabalho suplementar", "e.SUMMARY ILIKE '%suplementar%'"), (6, "Férias", "e.SUMMARY = 'Férias'"),
    (7, "Ausência", "e.SUMMARY LIKE 'Ausência%'"), (8, "Formação", "e.SUMMARY LIKE 'Formação%'"),
]
DOCUMENT_SPECS = [  # k (157: 100 + k), code, name, description (interactions_links.py's documents name them)
    (1, "ESP-DOC-CT-PART", "Contrato de adesão - particulares",
     "Contrato com período de fidelização e o resumo do contrato (Lei 16/2022, art. 120.º), em suporte duradouro"),
    (2, "ESP-DOC-CT-EMP", "Contrato de prestação de serviços - empresas", "Contrato de serviços de comunicações eletrónicas de um cliente empresarial"),
    (3, "ESP-DOC-ADIT", "Aditamento ao contrato (refidelização ou renovação)",
     "Novo período de fidelização de 24 meses, com o desconto de fidelização"),
    (4, "ESP-DOC-FATURA", "Fatura mensal", "Fatura eletrónica em PDF (e-mail, área de cliente, app) ou CIUS-PT, ou fatura em papel"),
    (5, "ESP-DOC-CARTA-2025", "Carta de atualização de preços de 2025",
     "Comunicação em suporte duradouro, com pelo menos 30 dias de antecedência, dos preços de fevereiro de 2025 (Lei 16/2022, art. 129.º)"),
    (6, "ESP-DOC-CARTA-2026", "Carta de atualização de preços de 2026",
     "Comunicação em suporte duradouro, com pelo menos 30 dias de antecedência, dos preços de fevereiro de 2026 (Lei 16/2022, art. 129.º)"),
    (7, "ESP-DOC-AVISO", "Aviso de pagamento em atraso", "Pré-aviso de fatura por pagar, com a referência Multibanco e o prazo para pagar"),
]
# Work contracts of SnowTelco's own staff (W4's agreements, Código do Trabalho, Lei 7/2009: contrato a
# termo, art. 139.º ss., sem termo, tempo parcial, art. 150.º): AGREEMENT_SPEC 7103-7106.
WORK_CONTRACT_SPECS = [(7103, "Contrato de trabalho a termo - tempo inteiro"), (7104, "Contrato de trabalho a termo - tempo parcial"),
                       (7105, "Contrato de trabalho sem termo - tempo inteiro"), (7106, "Contrato de trabalho sem termo - tempo parcial")]
# Market segment characteristics (code 166): k, code, name, description; values 100 + j: j, k, value,
# from, to, unit. Company sizes by staff, from the SME definition the sales rules use (REF_SALES_RULE
# SME_MICRO_MAX_STAFF 10 and SME_MEDIUM_MAX_STAFF 250, exclusive: Recomendação 2003/361/CE).
SEGMENT_CHARS = [(1, "CAR-SEG-TIPO", "Tipo de cliente", "Particular, empresa ou entidade pública"),
                 (2, "CAR-SEG-DIMENSAO", "Dimensão da empresa (trabalhadores)", "Número de pessoas ao serviço (Recomendação 2003/361/CE)"),
                 (3, "CAR-SEG-SERVICO", "Serviço contratado (particulares)", "Pacote fixo, móvel pós-pago ou pré-pago")]
SEGMENT_VALUES = [(1, 1, "Particular"), (2, 1, "Empresa"), (3, 1, "Entidade pública"),
                  (4, 2, "Micro"), (5, 2, "PME"), (6, 2, "Grande"),
                  (7, 3, "Pacote fixo (1P a 5P)"), (8, 3, "Móvel pós-pago"), (9, 3, "Pré-pago")]
SEGMENT_DESCRIPTION = {"RES_BUNDLE": (1, 7), "RES_MOBILE": (1, 8), "RES_PREPAID": (1, 9), "SOHO": (2, 4), "SME": (2, 5),
                       "CORP": (2, 6), "PUB": (3,)}
# Billing statistics (code 158): n, name, description, usage characteristic summed (None: a charge sum).
STATISTIC_SPECS = [
    (1, "Dados em roaming na UE/EEE no mês", "Dados usados na UE/EEE em roam like at home, contados contra o limite de utilização razoável "
     "do mês (Regulamento de Execução (UE) 2016/2286, art. 4.º)", 1),
    (2, "Presença em roaming na UE/EEE (4 meses)", "Percentagem dos dias ativos passados em roaming na UE/EEE numa janela de 4 meses "
     "(controlo do roaming permanente, Regulamento de Execução (UE) 2016/2286, art. 4.º, n.º 4)", 5),
    (3, "Consumo de dados em roaming na UE/EEE (4 meses)", "Percentagem dos dados usados na UE/EEE numa janela de 4 meses "
     "(controlo do roaming permanente)", 1),
    (4, "Encargos de dados em roaming fora da UE no mês", "Soma dos encargos de dados móveis fora da UE/EEE no mês, sem IVA, que corta "
     "os dados ao atingir 50 EUR (Regulamento (UE) 2022/612, art. 15.º)", None),
]
TERM_KINDS = [(1, "availability"), (2, "restore")]   # the SLA clauses an offering's tier promises (performance.py TERMS 1, 2)

# Usage records with characteristic values (usage.py, rating.py): source, usage specification
# (local n), date, and the measures recorded (k, SQL expression). Enumerated characteristics take
# one of a list of values; free ones (numbers, cells, sites) none; the rest are quantities.
RATED_SRC = (f"(SELECT r.* FROM {W}.W_RATED_USAGE r JOIN {W}.W_LINE l ON l.LINE_N = r.LINE_N "
             f"WHERE r.ARRIVAL_TS < DATEADD(day, 1, (SELECT END_DATE FROM {W}.W_PARAM))::TIMESTAMP_NTZ) r")
USAGE_SOURCES = [
    (f"{W}.W_USAGE_MONTH u", "CASE u.LINE_TYPE WHEN 'MOBILE' THEN 1 WHEN 'BROADBAND' THEN 2 ELSE 3 END", "u.MONTH_START",
     [(1, "u.DATA_MB"), (2, "u.VOICE_MIN"), (3, "u.SMS_COUNT"), (4, "IFF(u.LINE_TYPE = 'MOBILE', u.SHARE_5G, NULL)"), (5, "u.ROAM_COUNTRY")]),
    (f"{W}.W_USAGE_DAY d", "CASE d.LINE_TYPE WHEN 'MOBILE' THEN 4 WHEN 'BROADBAND' THEN 5 ELSE 6 END", "d.D",
     [(1, "d.DATA_MB"), (2, "d.VOICE_MIN"), (3, "d.SMS_COUNT"), (5, "d.ROAM_COUNTRY"), (6, "IFF(d.HOURS_DOWN > 0, d.HOURS_DOWN, NULL)")]),
    (f"{W}.W_EVENT e", "CASE WHEN e.EVENT_TYPE LIKE 'VOZ%' THEN 7 WHEN e.EVENT_TYPE LIKE 'SMS%' THEN 8 ELSE 9 END", "e.START_TS::DATE",
     [(13, "e.EVENT_TYPE"), (7, "COALESCE(e.DURATION_S, e.SESSION_S)"), (8, "e.OTHER_PARTY"), (9, "e.DESTINATION_TYPE"),
      (10, "e.CELL_N"), (11, "e.RAT"), (12, "e.VOLUME_MB"), (5, "e.ROAM_COUNTRY")]),
    (f"{W}.W_INBOUND_ROAMING r", "10", "r.D",
     [(14, "r.SITE_N"), (15, "r.COUNTRY_ISO2"), (16, "r.VISITORS"), (1, "r.DATA_MB"), (2, "r.VOICE_MIN")]),
    (RATED_SRC, "100 + CASE r.KIND WHEN 'PACOTE' THEN 2 WHEN 'ROAMING' THEN 1 ELSE 5 END", "r.D",
     [(5, "r.ISO2"), (17, "r.ZONE_CODE"), (1, "IFF(r.DATA_MB > 0, r.DATA_MB, NULL)"), (2, "IFF(r.VOICE_OUT_MIN > 0, r.VOICE_OUT_MIN, NULL)"),
      (18, "IFF(r.VOICE_IN_MIN > 0, r.VOICE_IN_MIN, NULL)"), (3, "IFF(r.SMS > 0, r.SMS, NULL)"), (19, "r.AMOUNT_NET")]),
    (f"{W}.W_WHOLESALE_DAY w", "100 + IFF(w.KIND = 'ROAMING', 3, 4)", "w.D",
     [(5, "IFF(w.KIND = 'ROAMING' AND w.DIRECTION = 'A_PAGAR', w.ISO2, NULL)"),
      (15, "IFF(w.KIND = 'ROAMING' AND w.DIRECTION = 'A_RECEBER', w.ISO2, NULL)"), (13, "w.DIRECTION || ' ' || w.SERVICE"),
      (12, "IFF(w.UNIT = 'GB', w.VOLUME, NULL)"), (2, "IFF(w.UNIT = 'min', w.VOLUME, NULL)"), (3, "IFF(w.UNIT = 'SMS', w.VOLUME, NULL)"),
      (19, "w.AMOUNT_EUR")]),
]
ENUMERATED_CHARS = (5, 9, 11, 13, 15, 17)
FREE_CHARS = (8, 10, 14)
USAGE_UNITS = {1: "MB", 2: "min", 3: "SMS", 4: "fração do tráfego", 6: "h", 7: "s", 12: "MB", 16: "visitantes", 18: "min", 19: "EUR"}


def _usage_use_sql() -> str:
    """One row per usage specification, characteristic and (for an enumerated one) value the usage
    records carry, with the first day it occurs: the measures exactly as usage.py and rating.py
    write them (a NULL measure writes no characteristic value)."""
    parts = []
    for src, spec, day, measures in USAGE_SOURCES:
        qty = [(k, e) for k, e in measures if k not in ENUMERATED_CHARS]
        if qty:
            firsts = ", ".join(f"MIN(IFF(({e}) IS NOT NULL, {day}, NULL)) AS F{k}" for k, e in qty)
            pick = " ".join(f"WHEN {k} THEN a.F{k}" for k, _ in qty)
            ks = ", ".join(f"({k})" for k, _ in qty)
            parts.append(f"SELECT SPEC_N, K, NULL::VARCHAR AS VALUE, FIRST_D FROM (\n"
                         f"  SELECT a.SPEC_N, v.column1 AS K, CASE v.column1 {pick} END AS FIRST_D\n"
                         f"  FROM (SELECT {spec} AS SPEC_N, {firsts} FROM {src} GROUP BY 1) a CROSS JOIN (VALUES {ks}) v)\n"
                         f"WHERE FIRST_D IS NOT NULL")
        for k, e in measures:
            if k in ENUMERATED_CHARS:
                parts.append(f"SELECT {spec} AS SPEC_N, {k} AS K, ({e})::VARCHAR AS VALUE, MIN({day}) AS FIRST_D\n"
                             f"FROM {src} WHERE ({e}) IS NOT NULL GROUP BY 1, 3")
    return "\nUNION ALL\n".join(parts)


def vals_as(alias: str, columns: list[str], rows: list[tuple]) -> str:
    """catalog.vals with another alias than v (to join two inline lists)."""
    from .catalog import vals  # catalog imports this module
    return vals(columns, rows).replace(f") AS v({', '.join(columns)})", f") AS {alias}({', '.join(columns)})")


def _service_rel_sql(on: str, dependent: str) -> str:
    """Pairs of overlapping lines (d depends on b) joined on one key, so the join stays an equi-join."""
    return (f"SELECT d.LINE_SEQ AS DEP_SEQ, b.LINE_SEQ AS BASE_SEQ, d.COMPONENT AS DEP_COMPONENT, b.COMPONENT AS BASE_COMPONENT,\n"
            f"             d.LINE_TYPE AS DEP_TYPE, b.LINE_TYPE AS BASE_TYPE, b.START_DATE AS BASE_START,\n"
            f"             GREATEST(d.START_DATE, b.START_DATE) AS VALID_FROM,\n"
            f"             NULLIF(LEAST(COALESCE(d.END_DATE, '9999-12-31'), COALESCE(b.END_DATE, '9999-12-31')), '9999-12-31'::DATE) AS VALID_TO\n"
            f"      FROM {W}.W_LINE d JOIN {W}.W_LINE b ON {on}\n"
            f"      WHERE {dependent} AND b.LINE_N <> d.LINE_N\n"
            f"        AND b.START_DATE <= COALESCE(d.END_DATE, '9999-12-31') AND COALESCE(b.END_DATE, '9999-12-31') >= d.START_DATE")


PRELUDE = f"""
-- Data release V5 (catalog_links.py). The discounts the bills apply (02_world_70), one row per product
-- price alteration and price period it altered: the subscription's sign-up (kind 1) or e-invoice (2)
-- discount, or the loyalty discount (3) of the renewed term its customer's main contract is in that
-- month (W_CHURN_MONTH, as the bills read it); the price period is the one in force on the first
-- day billed that month, as 02_world_70 prices it. CAT_N is the catalogue discount (OFFER_PRICE).
CREATE OR REPLACE TABLE {W}.L_CATALOG_LINKS_DISCOUNT_PRICE AS
SELECT d.KIND, d.SUB_N, d.CONTRACT_SEQ, d.TERM_K, d.PCT, p.PRICE_N, p.OFFER_N,
       CASE d.KIND WHEN 1 THEN {T12} + d.SUB_N WHEN 2 THEN {2 * T12} + d.SUB_N ELSE {3 * T12} + d.SUB_N * 10 + d.TERM_K END AS ALT_N,
       CASE d.KIND WHEN 1 THEN 7102 WHEN 2 THEN 7101 ELSE 7100 + d.PCT END AS CAT_N,
       MIN(d.MONTH_START) AS FIRST_MONTH, MAX(d.MONTH_START) AS LAST_MONTH, COUNT(*) AS N_LINES
FROM (SELECT c.SUB_N, b.MONTH_START, m.CONTRACT_SEQ, m.TERM_K,
             CASE c.DESCRIPTION WHEN {q(SIGNUP_DISCOUNT)} THEN 1 WHEN {q(EINVOICE_DISCOUNT)} THEN 2 ELSE 3 END AS KIND,
             TRY_TO_NUMBER(REGEXP_SUBSTR(c.DESCRIPTION, '([0-9]+)%', 1, 1, 'e', 1)) AS PCT
      FROM {W}.W_CHARGE c
      JOIN {W}.W_BILL b ON b.BILL_N = c.BILL_N
      LEFT JOIN {W}.W_CHURN_MONTH m ON c.DESCRIPTION LIKE 'Desconto de fideliza%' AND m.CUST_N = b.CUST_N AND m.MONTH_START = b.MONTH_START
      WHERE c.CHARGE_TYPE = 'DESCONTO') d
JOIN {W}.W_SUBSCRIPTION s ON s.SUB_N = d.SUB_N
JOIN {W}.L_PRICE p ON p.OFFER_CODE = s.OFFER_CODE AND GREATEST(s.START_DATE, d.MONTH_START) BETWEEN p.VALID_FROM AND COALESCE(p.VALID_TO, '9999-12-31')
GROUP BY 1, 2, 3, 4, 5, 6, 7;

-- One row per product price alteration, in force by its rule: the sign-up discount for the first six
-- months of the subscription; the e-invoice discount from the first month that starts on e-invoices
-- to the subscription's end; the loyalty discount from the plan's seventh month within the renewed
-- term to the term's end (or exit). A discount first billed after the data starts starts then.
CREATE OR REPLACE TABLE {W}.L_CATALOG_LINKS_DISCOUNT AS
SELECT d.ALT_N, d.KIND, d.SUB_N, d.TERM_K, d.PCT, d.CAT_N, s.CUST_N, s.OFFER_CODE, o.OFFER_N, o.NAME AS OFFER_NAME,
       CASE WHEN d.KIND = 1 THEN s.START_DATE
            WHEN d.FIRST_MONTH > pa.START_DATE THEN GREATEST(d.FIRST_MONTH, s.START_DATE)
            WHEN d.KIND = 2 THEN GREATEST(s.START_DATE, COALESCE(IFF(DAY(e.EINV_FROM) = 1, e.EINV_FROM, DATEADD(month, 1, DATE_TRUNC(month, e.EINV_FROM))), d.FIRST_MONTH))
            ELSE GREATEST(DATE_TRUNC(month, t.TERM_START), DATEADD(month, 6, DATE_TRUNC(month, s.START_DATE))) END AS VALID_FROM,
       NULLIF(CASE d.KIND WHEN 1 THEN LEAST(LAST_DAY(DATEADD(month, 5, s.START_DATE)), COALESCE(s.END_DATE, '9999-12-31'))
                          WHEN 2 THEN COALESCE(s.END_DATE, '9999-12-31')
                          ELSE LEAST(COALESCE(t.END_DATE, t.TERM_END, '9999-12-31'), COALESCE(s.END_DATE, '9999-12-31')) END, '9999-12-31'::DATE) AS VALID_TO,
       ct.VAT_RATE, d.FIRST_MONTH, d.LAST_MONTH, d.N_LINES
FROM (SELECT ALT_N, KIND, SUB_N, CONTRACT_SEQ, TERM_K, PCT, CAT_N, MIN(FIRST_MONTH) AS FIRST_MONTH, MAX(LAST_MONTH) AS LAST_MONTH,
             SUM(N_LINES) AS N_LINES
      FROM {W}.L_CATALOG_LINKS_DISCOUNT_PRICE GROUP BY 1, 2, 3, 4, 5, 6, 7) d
CROSS JOIN {W}.W_PARAM pa
JOIN {W}.W_SUBSCRIPTION s ON s.SUB_N = d.SUB_N
JOIN {W}.L_OFFER o ON o.OFFER_CODE = s.OFFER_CODE
JOIN {W}.W_CUST_TRAIT ct ON ct.CUST_N = s.CUST_N
LEFT JOIN (SELECT CUST_N, MIN(EINV_FROM) AS EINV_FROM FROM {W}.W_EINVOICE GROUP BY 1) e ON d.KIND = 2 AND e.CUST_N = s.CUST_N
LEFT JOIN {W}.W_CONTRACT_TERM t ON d.KIND = 3 AND t.CUST_N = s.CUST_N AND t.CONTRACT_SEQ = d.CONTRACT_SEQ AND t.TERM_K = d.TERM_K;

-- The network's software releases: the RAN upgrades of the radio sites (W_PLANNED_WORK SOFTWARE,
-- 'Atualização de software <vendor> <product> <release>') and the OLT firmware upgrades
-- (W_PLANT_WORK FIRMWARE_OLT, '<vendor> <release>' in brackets). RESOURCE_SPEC 7101-7114. Status:
-- 1 in production, 2 replaced (a later release of the family fully rolled out by the end of the
-- data), 3 planned (first work after it).
CREATE OR REPLACE TABLE {W}.L_CATALOG_LINKS_SOFTWARE AS
SELECT 7100 + ROW_NUMBER() OVER (ORDER BY g.DOMAIN DESC, g.VENDOR, g.RELEASE) AS SPEC_N, g.*,
       LEAD(g.FIRST_WORK) OVER (PARTITION BY g.DOMAIN, g.VENDOR ORDER BY g.RELEASE) AS NEXT_FIRST_WORK,
       LEAD(g.LAST_WORK) OVER (PARTITION BY g.DOMAIN, g.VENDOR ORDER BY g.RELEASE) AS NEXT_LAST_WORK,
       CASE WHEN g.FIRST_WORK > pa.END_DATE THEN 3 WHEN NEXT_LAST_WORK <= pa.END_DATE THEN 2 ELSE 1 END AS RELEASE_STATUS
FROM (SELECT DOMAIN, VENDOR, PRODUCT, RELEASE, MIN(WORK_DATE) AS FIRST_WORK, MAX(WORK_DATE) AS LAST_WORK, COUNT(*) AS N_WORKS
      FROM (SELECT 'RAN' AS DOMAIN, SPLIT_PART(t, ' ', 1) AS VENDOR, SPLIT_PART(t, ' ', 2) AS PRODUCT, SPLIT_PART(t, ' ', 3) AS RELEASE, WORK_DATE
            FROM (SELECT REPLACE(DESCRIPTION, 'Atualização de software ', '') AS t, WORK_DATE FROM {W}.W_PLANNED_WORK WHERE KIND = 'SOFTWARE')
            UNION ALL
            SELECT 'OLT', SPLIT_PART(t, ' ', 1), 'OLT', SPLIT_PART(t, ' ', 2), WORK_DATE
            FROM (SELECT REGEXP_SUBSTR(DESCRIPTION, '[(]([^)]+)[)]', 1, 1, 'e', 1) AS t, WORK_DATE FROM {W}.W_PLANT_WORK WHERE KIND = 'FIRMWARE_OLT'))
      GROUP BY 1, 2, 3, 4) g
CROSS JOIN {W}.W_PARAM pa;

-- Every usage specification x characteristic (x value, for an enumerated one) the usage records carry.
CREATE OR REPLACE TABLE {W}.L_CATALOG_LINKS_USAGE_USE AS
{_usage_use_sql()};

-- The values of the usage characteristics: each enumerated value (numbered within its
-- characteristic), and one value with the unit for each quantity.
CREATE OR REPLACE TABLE {W}.L_CATALOG_LINKS_USAGE_VALUE AS
SELECT K, DENSE_RANK() OVER (PARTITION BY K ORDER BY VALUE) AS J, VALUE, MIN(FIRST_D) AS FIRST_D
FROM {W}.L_CATALOG_LINKS_USAGE_USE WHERE VALUE IS NOT NULL GROUP BY K, VALUE
UNION ALL
SELECT K, 1, NULL, MIN(FIRST_D) FROM {W}.L_CATALOG_LINKS_USAGE_USE
WHERE VALUE IS NULL AND K NOT IN ({', '.join(str(k) for k in FREE_CHARS)}) GROUP BY K;

-- Services that depend on another service of the customer: IPTV and fixed voice run over the
-- subscription's broadband access; a premium TV pack or the streaming platform needs the
-- customer's TV (any TV line overlapping it). RK numbers the services a line depends on.
CREATE OR REPLACE TABLE {W}.L_CATALOG_LINKS_SERVICE_REL AS
SELECT x.DEP_SEQ, x.BASE_SEQ, dc.COMP_N AS DEP_COMP_N, bc.COMP_N AS BASE_COMP_N, df.SPEC_N AS DEP_CFS, bf.SPEC_N AS BASE_CFS,
       x.VALID_FROM, x.VALID_TO, ROW_NUMBER() OVER (PARTITION BY x.DEP_SEQ ORDER BY x.BASE_START, x.BASE_SEQ) AS RK
FROM ({_service_rel_sql("b.SUB_N = d.SUB_N AND b.LINE_TYPE = 'BROADBAND'", "d.LINE_TYPE IN ('TV', 'FIXED_VOICE') AND d.COMPONENT <> 'TV_SAT_100'")}
      UNION ALL
      {_service_rel_sql("b.CUST_N = d.CUST_N AND b.LINE_TYPE = 'TV'", "d.LINE_TYPE IN ('TV_PACK', 'OTT')")}) x
JOIN {W}.L_COMPONENT_N dc ON dc.COMPONENT = x.DEP_COMPONENT
JOIN {W}.L_COMPONENT_N bc ON bc.COMPONENT = x.BASE_COMPONENT
JOIN {W}.L_CFS_SPEC df ON df.LINE_TYPE = x.DEP_TYPE
JOIN {W}.L_CFS_SPEC bf ON bf.LINE_TYPE = x.BASE_TYPE;
"""


def specs() -> list:
    s: list = [PRELUDE]
    s += catalogues()
    s += discounts()
    s += offering_terms()
    s += order_links()
    s += party_offerings()
    s += specification_types()
    s += characteristics()
    s += segments()
    s += billing_statistics()
    s += realisations()
    s += software()
    s += references()
    return s


def catalogues() -> list:
    from .catalog import CFS_SPECS, RFS_SPECS, vals
    from .rating import ALLOWANCE_SPECS
    s: list = []
    # SnowTelco's three product catalogues (one per brand and market), its service catalogue and its
    # resource catalogue; a product catalogue's version is its price list (the last price change).
    prod = f"""(SELECT v.N, v.CODE, v.NAME, MIN(o.LAUNCH_DATE) AS SINCE, TO_VARCHAR(MAX(p.VALID_FROM), 'YYYY-MM') AS VERSION
 FROM {vals(["N", "CODE", "NAME", "BRAND", "SEGMENT"], [
        (1, "CAT-PROD-RES", "Catálogo SnowTelco - particulares", "SnowTelco", "RES"),
        (2, "CAT-PROD-EMP", "Catálogo SnowTelco - empresas", "SnowTelco", "BUS"),
        (3, "CAT-PROD-FLOCO", "Catálogo Floco", "Floco", "RES")])}
 JOIN {W}.L_OFFER o ON o.BRAND = v.BRAND AND o.SEGMENT = v.SEGMENT
 JOIN {W}.L_PRICE p ON p.OFFER_CODE = o.OFFER_CODE AND p.VALID_FROM <= (SELECT END_DATE FROM {W}.W_PARAM)
 GROUP BY 1, 2, 3) c"""
    cat = {"ID": "c.CODE", "NAME": "c.NAME", "LIFECYCLE_STATUS": "'Ativo'", "PARTY_ROLE_ID": sid("SERVICE_PROVIDER", "1")}
    s.append(Entity("PRODUCT_CATALOG", prod, sid("CL_CATALOG", "c.N"),
                    dict(cat, TYPE="'Catálogo de produtos'", VERSION="c.VERSION", VALID_FOR_START_DATE_TIME="c.SINCE::TIMESTAMP_NTZ"),
                    label="product catalogues (SnowTelco residential and business, Floco)"))
    one = "(SELECT 11 AS N, 'CAT-SERV' AS CODE, 'Catálogo de serviços SnowTelco' AS NAME UNION ALL SELECT 21, 'CAT-REC', 'Catálogo de recursos SnowTelco') c"
    s.append(Entity("SERVICE_CATALOG", one, sid("CL_CATALOG", "c.N"),
                    dict(cat, TYPE="'Catálogo de serviços'", VALID_FOR_START_DATE_TIME="'2008-01-01'::TIMESTAMP_NTZ"),
                    where="c.N = 11", label="service catalogue"))
    s.append(Entity("RESOURCE_CATALOG", one, sid("CL_CATALOG", "c.N"),
                    dict(cat, TYPE="'Catálogo de recursos'", VALID_FOR_START_DATE_TIME="'2008-01-01'::TIMESTAMP_NTZ"),
                    where="c.N = 21", label="resource catalogue"))
    s.append(Link("PROD_CAT_PROD_OFFER", f"{W}.L_OFFER o",
                  {"PROD_CAT_PROD_OFFER_ID": sid("CL_CATALOG", f"{T12} + o.OFFER_N"),
                   "PRODUCT_CATALOG_ID": sid("CL_CATALOG", "IFF(o.BRAND = 'Floco', 3, IFF(o.SEGMENT = 'BUS', 2, 1))"),
                   "PRODUCT_OFFERING_ID": sid("OFFER_SPEC", "o.OFFER_N"),
                   "VALID_FOR_START_DATE_TIME": "o.LAUNCH_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "o.WITHDRAW_DATE::TIMESTAMP_NTZ"},
                  label="offering -> its brand's and market's catalogue"))
    # A service candidate per service specification SnowTelco offers: the customer-facing ones, the
    # data buckets, and the resource-facing ones (local 1e12 + n).
    cands = ([(n, n, "CFS", name) for n, _, name in CFS_SPECS]
             + [(7100 + n, 7100 + n, "CFS", f"Volume de dados {gb} GB") for n, _, gb, _ in ALLOWANCE_SPECS]
             + [(T12 + n, n, "RFS", name) for n, name in RFS_SPECS])
    cv = vals(["N", "SPEC_N", "KIND", "NAME"], cands)
    s.append(Link("SERVICE_CANDIDATE", cv,
                  {"SERVICE_CANDIDATE_ID": sid("CL_SERVICE_CANDIDATE", "v.N"), "ID": "'CAND-' || v.KIND || '-' || v.SPEC_N",
                   "NAME": "v.NAME", "DESCRIPTION": "IFF(v.KIND = 'CFS', 'Serviço ao cliente: ', 'Serviço de rede: ') || v.NAME",
                   "STATUS": "'Disponível'", "VALID_FOR_START_DATE_TIME": "'2008-01-01'::TIMESTAMP_NTZ",
                   "SERVICE_SPECIFICATION_ID": f"IFF(v.KIND = 'CFS', {sid('CFS_SPEC', 'v.SPEC_N')}, {sid('RFS_SPEC', 'v.SPEC_N')})"},
                  label="service candidates (one per service specification)"))
    s.append(Link("SERV_CATALOG_SERV_CANDIDATE", cv,
                  {"SERV_CATALOG_SERV_CANDIDATE_ID": sid("CL_CATALOG", f"{2 * T12} + v.N"), "SERVICE_CATALOG_ID": sid("CL_CATALOG", "11"),
                   "SERVICE_CANDIDATE_ID": sid("CL_SERVICE_CANDIDATE", "v.N"), "VALID_FOR_START_DATE_TIME": "'2008-01-01'::TIMESTAMP_NTZ"},
                  label="service catalogue -> candidates"))
    # Every resource specification is a candidate of the resource catalogue (network_links.py writes
    # the candidates: SYN_ID(184, 22e9 + local n)).
    s.append(Link("RES_CATALOG_RES_CANDIDATE", RESOURCE_SPECS_ALL,
                  {"RES_CATALOG_RES_CANDIDATE_ID": sid("CL_CATALOG", f"{3 * T12} + r.N"), "RESOURCE_CATALOG_ID": sid("CL_CATALOG", "21"),
                   "RESOURCE_CANDIDATE_ID": sid("NL_CANDIDATE", "22000000000 + r.N"), "VALID_FOR_START_DATE_TIME": "r.SINCE::TIMESTAMP_NTZ"},
                  label="resource catalogue -> candidates (every resource specification)"))
    return s


# Every synthetic resource specification of SID (code 22, written by catalog, topology and the
# network modules before this one) and the software releases this module adds: local n, business ID.
RESOURCE_SPECS_ALL = f"""(SELECT MOD(r.RESOURCE_SPECIFICATION_ID, 10000000000000) AS N, e.ID AS CODE, es.VALID_FOR_START_DATE_TIME AS SINCE
 FROM {CORE}.RESOURCE.RESOURCE_SPECIFICATION r
 JOIN {CORE}.COMMON.ROOT_ENTITY e ON e.ROOT_ENTITY_ID = r.RESOURCE_SPECIFICATION_ID
 JOIN {CORE}.COMMON.ENTITY_SPECIFICATION es ON es.ENTITY_SPECIFICATION_ID = r.RESOURCE_SPECIFICATION_ID
 WHERE r.{SYNTH} AND FLOOR(r.RESOURCE_SPECIFICATION_ID / 10000000000000) = 22 AND MOD(r.RESOURCE_SPECIFICATION_ID, 10000000000000) < 7100
 UNION ALL
 SELECT SPEC_N, 'RS-SW-' || UPPER(VENDOR) || '-' || PRODUCT || '-' || RELEASE, FIRST_WORK::TIMESTAMP_NTZ FROM {W}.L_CATALOG_LINKS_SOFTWARE) r"""


def discounts() -> list:
    s: list = []
    einv = f"(SELECT V FROM {W}.W_DIGITAL_TARGET WHERE K = 'EINVOICE_DISCOUNT_EUR')"
    kind_name = ("CASE d.KIND WHEN 1 THEN 'Desconto de adesão (25% durante 6 meses)' WHEN 2 THEN 'Desconto fatura eletrónica' "
                 "ELSE 'Desconto de fidelização (' || d.PCT || '%)' END")
    # The catalogue discounts (02_world_70): 25% off the plan for the first six months of a new
    # minimum-term contract; EUR 1 a month (VAT included) off the main residential plan of a customer
    # on electronic invoices (W_DIGITAL_TARGET EINVOICE_DISCOUNT_EUR; net price at mainland VAT); and
    # p% off every minimum-term plan while the main contract is in a renewed term that carries it
    # (W_CONTRACT_TERM.DISCOUNT_PCT), from the plan's seventh month. One per rate the bills apply.
    cat = f"""(SELECT CAT_N, KIND, PCT, MIN(VALID_FROM) AS SINCE, COUNT(*) AS N_ALTERATIONS
 FROM {W}.L_CATALOG_LINKS_DISCOUNT GROUP BY 1, 2, 3) d"""
    s.append(Entity(
        "DISCOUNT_PROD_OFFER_PRICE_ALTERATION", cat, sid("OFFER_PRICE", "d.CAT_N"),
        {"ID": "'DESC-' || CASE d.KIND WHEN 1 THEN 'ADESAO' WHEN 2 THEN 'FATURA-ELETRONICA' ELSE 'FIDELIZACAO-' || d.PCT END",
         "NAME": kind_name,
         "DESCRIPTION": "CASE d.KIND WHEN 1 THEN 'Desconto de 25% na mensalidade nos primeiros 6 meses de um contrato com fidelização' "
                        f"WHEN 2 THEN 'Desconto de ' || {einv} || ' EUR por mês (IVA incluído) no tarifário principal de um cliente "
                        "particular com fatura eletrónica' ELSE 'Desconto de ' || d.PCT || '% nas mensalidades com fidelização durante o "
                        "período de fidelização renovado' END",
         "VALID_FOR_START_DATE_TIME": "d.SINCE::TIMESTAMP_NTZ",
         "PRICE": f"IFF(d.KIND = 2, -ROUND({einv} / (1 + (SELECT MAX(VAT_RATE) FROM {W}.L_VAT)), 4), NULL)",
         "PRICE_CURRENCY": "'EUR'",
         "DERIVATION_FORMULA": "CASE d.KIND WHEN 1 THEN '- 25% x mensalidade sem IVA x fração do mês faturada' "
                               f"WHEN 2 THEN '- ' || {einv} || ' EUR / (1 + taxa de IVA) x fração do mês faturada' "
                               "ELSE '- ' || d.PCT || '% x mensalidade sem IVA x fração do mês faturada' END",
         "PERCENTAGE": "IFF(d.KIND = 2, NULL, IFF(d.KIND = 1, 25, d.PCT)::VARCHAR)",
         "APPLICATION_DURATION": "CASE d.KIND WHEN 1 THEN '6 meses' WHEN 2 THEN 'Enquanto o cliente tiver fatura eletrónica' "
                                 "ELSE 'Período de fidelização renovado (24 meses), a partir do 7.º mês do tarifário' END"},
        label="catalogue discounts (sign-up, e-invoice, loyalty rates)"))
    s.append(Link("PROD_OFFER_PRICE_IMPACTED_BY", f"(SELECT DISTINCT CAT_N, PRICE_N FROM {W}.L_CATALOG_LINKS_DISCOUNT_PRICE) d",
                  {"PROD_OFFER_PRICE_ALTERATION_ID": sid("OFFER_PRICE", "d.CAT_N"), "PROD_OFFER_PRICE_CHARGE_ID": sid("OFFER_PRICE", "d.PRICE_N")},
                  label="catalogue discount -> monthly prices it alters"))
    # Each subscription's discounts, as billed: the alteration of its product price (PRICE: the
    # monthly e-invoice discount at the customer's VAT rate; the others are percentages).
    s.append(Entity(
        "DISCOUNT_PROD_PRICE_ALTERATION", f"{W}.L_CATALOG_LINKS_DISCOUNT d", sid("PRODUCT_PRICE", "d.ALT_N"),
        {"NAME": kind_name,
         "DESCRIPTION": "CASE d.KIND WHEN 3 THEN 'Desconto de fidelização de ' || d.PCT || '% em ' || d.OFFER_NAME || ' (renovação ' || d.TERM_K || ')' "
                        "ELSE " + kind_name + " || ' em ' || d.OFFER_NAME END",
         "VALID_FOR_START_DATE_TIME": "d.VALID_FROM::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "d.VALID_TO::TIMESTAMP_NTZ",
         "PRICE": f"IFF(d.KIND = 2, -ROUND({einv} / (1 + d.VAT_RATE), 2), NULL)", "PRICE_CURRENCY": "'EUR'",
         "PRODUCT_ID": sid("OFFER_INSTANCE", "d.SUB_N"), "PRODUCT_OFFERING_PRICE_ID": sid("OFFER_PRICE", "d.CAT_N")},
        label="discounts of each subscription (product price alterations the bills apply)"))
    s.append(Link("PROD_PRICE_IMPACTED_BY", f"(SELECT DISTINCT ALT_N, SUB_N, PRICE_N FROM {W}.L_CATALOG_LINKS_DISCOUNT_PRICE) d",
                  {"PROD_PRICE_ALTERATION_ID": sid("PRODUCT_PRICE", "d.ALT_N"),
                   "PROD_PRICE_CHARGE_ID": sid("PRODUCT_PRICE", "d.SUB_N * 10 + MOD(d.PRICE_N, 10)")},
                  label="subscription discount -> the monthly price periods it altered"))
    return s


def offering_terms() -> list:
    from .products import RENEWALS, SUBS_MAIN
    s: list = []
    tiers = f"{W}.L_PERFORMANCE_TIER t CROSS JOIN (SELECT column1 AS K FROM VALUES {', '.join(f'({k})' for k, _ in TERM_KINDS)}) k"
    # An offering's terms: the 24-month minimum term of the plans that carry one (local OFFER_N), and
    # each SLA tier's availability and restore-time promise (1000 + tier * 10 + k).
    s.append(Link("PRODUCT_OFFERING_TERM_OR_CONDITION", f"{W}.L_OFFER o",
                  {"PRODUCT_OFFERING_TERM_OR_CONDITION_ID": sid("CL_OFFER_TERM", "o.OFFER_N")},
                  where="o.LOYALTY_MONTHS > 0", label="offering minimum terms (24 months)"))
    s.append(Link("PRODUCT_OFFERING_TERM_OR_CONDITION", tiers,
                  {"PRODUCT_OFFERING_TERM_OR_CONDITION_ID": sid("CL_OFFER_TERM", "1000 + t.TIER_N * 10 + k.K")},
                  label="SLA tier terms (availability, restore time)"))
    s.append(Link("PROD_OFFER_AGREEMENT_REQUIREMENTS_REPRESENTED_AS", f"{W}.L_OFFER o",
                  {"PRODUCT_OFFERING_ID": sid("OFFER_SPEC", "o.OFFER_N"), "PRODUCT_OFFERING_TERM_ID": sid("CL_OFFER_TERM", "o.OFFER_N")},
                  where="o.LOYALTY_MONTHS > 0", label="offering -> its minimum term"))
    s.append(Link("PROD_OFFER_AGREEMENT_REQUIREMENTS_REPRESENTED_AS",
                  f"(SELECT DISTINCT OFFER_N, TIER_N FROM {W}.L_PERFORMANCE_SLA) o CROSS JOIN (SELECT column1 AS K FROM VALUES (1), (2)) k",
                  {"PRODUCT_OFFERING_ID": sid("OFFER_SPEC", "o.OFFER_N"), "PRODUCT_OFFERING_TERM_ID": sid("CL_OFFER_TERM", "1000 + o.TIER_N * 10 + k.K")},
                  label="business fibre offering -> its SLA tier's terms"))
    # The term appears in every agreement made under it: the SLA clauses of each SLA (performance.py
    # SYN_ID(617, SLA_N * 10 + k)) and the commitment clause of each minimum-term contract and
    # renewal (interactions_links.py SYN_ID(285, contract local n)). A negotiated SLA keeps the tier's
    # availability objective but sets its own restore time (02_world_67), so only its availability
    # clause is the tier's.
    s.append(Link("PRODUCT_TERM_APPEARS_AS", f"{W}.L_PERFORMANCE_SLA s CROSS JOIN (SELECT column1 AS K FROM VALUES (1), (2)) k",
                  {"PRODUCT_OFFERING_TERM_ID": sid("CL_OFFER_TERM", "1000 + s.TIER_N * 10 + k.K"),
                   "AGREEMENT_TERM_OR_CONDITION_ID": sid("SLA_TERM", "s.SLA_N * 10 + k.K")},
                  where="NOT (s.IS_NEGOTIATED AND k.K = 2)", label="SLA tier term -> the SLA clause"))
    s.append(Link("PRODUCT_TERM_APPEARS_AS", SUBS_MAIN,
                  {"PRODUCT_OFFERING_TERM_ID": sid("CL_OFFER_TERM", "s.OFFER_N"), "AGREEMENT_TERM_OR_CONDITION_ID": commitment_clause("s.SUB_N")},
                  where="s.LOYALTY_MONTHS > 0 AND ml.LINE_SEQ IS NOT NULL AND s.OFFER_N IN (SELECT OFFER_N FROM " + W + ".L_OFFER WHERE LOYALTY_MONTHS > 0)",
                  label="minimum term -> commitment clause of each contract"))
    s.append(Link("PRODUCT_TERM_APPEARS_AS", RENEWALS,
                  {"PRODUCT_OFFERING_TERM_ID": sid("CL_OFFER_TERM", "r.OFFER_N"), "AGREEMENT_TERM_OR_CONDITION_ID": commitment_clause("r.AGR_N")},
                  where="r.OFFER_N IN (SELECT OFFER_N FROM " + W + ".L_OFFER WHERE LOYALTY_MONTHS > 0)",
                  label="minimum term -> commitment clause of each renewal"))
    # The minimum term decides the sign-up and loyalty discounts of the offering's prices.
    s.append(Link("PRODUCT_OFFERING_TERM_INFLUENCES",
                  f"(SELECT DISTINCT d.OFFER_N, d.CAT_N FROM {W}.L_CATALOG_LINKS_DISCOUNT_PRICE d JOIN {W}.L_OFFER o ON o.OFFER_N = d.OFFER_N "
                  "WHERE d.KIND IN (1, 3) AND o.LOYALTY_MONTHS > 0) d",
                  {"PRODUCT_OFFERING_TERM_ID": sid("CL_OFFER_TERM", "d.OFFER_N"), "PRODUCT_OFFERING_PRICE_ID": sid("OFFER_PRICE", "d.CAT_N")},
                  label="minimum term -> the discounts it gives"))
    return s


def order_links() -> list:
    from .orders import offer_action
    s: list = []
    items = f"{W}.L_ORDERS_OFFER_ITEM i JOIN {W}.L_ORDERS_ORDER o ON o.ORDER_N = i.ORDER_N"
    s.append(Link("CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM_CHOOSES", items,
                  {"CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM_ID": sid("OFFER_ORDER_ITEM", "i.OFFER_ITEM_N"),
                   "COMMITMENT_TERM_OR_CONDITION_ID": commitment_clause("o.SUB_N")},
                  where="o.HAS_AGREEMENT AND i.SUB_N = o.SUB_N", label="offering order item -> the minimum term it signs"))
    s.append(Link("CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM_CHARGED_TO", f"{W}.L_ORDERS_OFFER_ITEM i JOIN {W}.W_SUB_ACCOUNT sa ON sa.SUB_N = i.SUB_N",
                  {"CUSTOMER_PRODUCT_OFFERING_ORDER_ITEM_ID": sid("OFFER_ORDER_ITEM", "i.OFFER_ITEM_N"),
                   "CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "sa.ACCOUNT_N")},
                  label="offering order item -> billing account of its subscription"))
    s.append(Link("CUSTOMER_PRODUCT_ORDER_ITEM_DELIVERED_TO",
                  f"{W}.L_ORDERS_ITEM i JOIN {W}.L_ORDERS_OFFER_ITEM oi ON oi.OFFER_ITEM_N = i.OFFER_ITEM_N",
                  {"CUSTOMER_PRODUCT_ORDER_ITEM_ID": sid("ORDER_ITEM", "i.ORDER_ITEM_N"), "PLACE2_ID": sid("ADDRESS", "oi.CUST_N")},
                  where="oi.ORDER_TYPE IN ('ADESAO', 'ADICAO')", label="new line -> installation / delivery address"))
    # An add-on bought with a residential bundle refers to the bundle's item of the same order.
    s.append(Link("PRODUCT_OFFERING_ORDER_ITEM_REFERENCES_REFERENCED_BY",
                  f"""{W}.L_ORDERS_OFFER_ITEM a JOIN {W}.L_OFFER ao ON ao.OFFER_N = a.OFFER_N AND ao.OFFER_TYPE = 'ADDON'
JOIN {W}.L_ORDERS_OFFER_ITEM b ON b.ORDER_N = a.ORDER_N AND b.OFFER_ITEM_N <> a.OFFER_ITEM_N
JOIN {W}.L_OFFER bo ON bo.OFFER_N = b.OFFER_N AND bo.OFFER_TYPE <> 'ADDON'""",
                  {"PRODUCT_OFFERING_ORDER_ITEM_ID": sid("OFFER_ORDER_ITEM", "a.OFFER_ITEM_N"),
                   "RELATED_PRODUCT_OFFERING_ORDER_ITEM_ID": sid("OFFER_ORDER_ITEM", "b.OFFER_ITEM_N")},
                  label="add-on item -> the offering item it complements"))
    s.append(Link("PROD_OFFERING_PROVIDED_BY",
                  f"(SELECT DISTINCT o.SALES_CHANNEL, i.OFFER_N FROM {items} WHERE o.ORDER_TYPE IN ('ADESAO', 'ADICAO') AND NOT o.IS_OPEN) x",
                  {"SALES_CHANNEL_ID": sid("SALES_CHANNEL", "x.SALES_CHANNEL"), "PRODUCT_OFFERING_ID": sid("OFFER_SPEC", "x.OFFER_N")},
                  label="offering -> the sales channels that sold it"))
    # Where each migration (the change action of an offering customers moved from, orders.py) leads.
    s.append(Link("PRODUCT_OFFERING_SPECIFICATION_MIGRATION_TO_PRODUCT_OFFERING_SPECIFICATION",
                  f"{MIGRATION_SOURCES} m JOIN {W}.L_OFFER f ON f.OFFER_CODE = m.FROM_CODE JOIN {W}.L_OFFER t ON t.OFFER_CODE = m.TO_CODE",
                  {"PRODUCT_OFFERING_SPECIFICATION_MIGRATION_ID": offer_action("f.OFFER_N", "2"),
                   "PRODUCT_OFFERING_SPECIFICATION_ID": sid("OFFER_SPEC", "t.OFFER_N")},
                  label="migration -> the offerings customers moved to"))
    return s


def party_offerings() -> list:
    from .rating import ALLOWANCE_SPECS
    from .catalog import vals
    s: list = []
    s.append(Link("PARTY_ROLE_PRODUCT_OFFERING", f"{W}.L_OFFER o",
                  {"PARTY_ROLE_PRODUCT_OFFERING_ID": snowtelco_offering("o.OFFER_N"),
                   "MARKETED_BY": "TRUE", "ORDER_TAKEN_BY": "TRUE", "BILLED_BY": "TRUE", "PAYMENT_ACCEPTED_BY": "TRUE", "PAYMENT_MADE_TO": "TRUE",
                   "AFTER_SALES_SERVICE_PROVIDED_BY": "TRUE", "POST_ORDER_FULFILLED_BY": "TRUE",
                   "PARTY_ROLE_PROD_OFFER_STATUS": "IFF(o.WITHDRAW_DATE IS NULL, 'Ativo', 'Descontinuado')",
                   "PURPOSE": "'Oferta da marca ' || o.BRAND || ', comercializada, faturada e assegurada pela SnowTelco'",
                   "VALID_FOR_START_DATE_TIME": "o.LAUNCH_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "o.WITHDRAW_DATE::TIMESTAMP_NTZ",
                   "PARTY_ROLE_ID": sid("SERVICE_PROVIDER", "1"), "PRODUCT_OFFERING_ID": sid("OFFER_SPEC", "o.OFFER_N"),
                   "PARTY_ROLE_PRODUCT_SPECIFICATION_ID": sales_spec(13, "100 + o.OFFER_N")},
                  label="SnowTelco's role on each of its offerings"))
    # Authorised dealers take orders for the offerings they earned commissions on (W_COMMISSION).
    s.append(Link("PARTY_ROLE_PRODUCT_OFFERING",
                  f"""(SELECT m.ORG_N, o.OFFER_N, MIN(m.ORDER_DATE) AS FIRST_SALE, MAX(m.ORDER_DATE) AS LAST_SALE
 FROM {W}.W_COMMISSION m JOIN {W}.L_OFFER o ON o.OFFER_CODE = m.OFFER_CODE GROUP BY 1, 2) d""",
                  {"PARTY_ROLE_PRODUCT_OFFERING_ID": sid("CL_PARTY_ROLE_SPEC", f"{3 * T12} + d.ORG_N * 100 + d.OFFER_N"),
                   "MARKETED_BY": "TRUE", "ORDER_TAKEN_BY": "TRUE", "BILLED_BY": "FALSE", "PAYMENT_ACCEPTED_BY": "FALSE",
                   "PAYMENT_MADE_TO": "FALSE", "AFTER_SALES_SERVICE_PROVIDED_BY": "FALSE", "POST_ORDER_FULFILLED_BY": "FALSE",
                   "PARTY_ROLE_PROD_OFFER_STATUS": "'Ativo'", "PURPOSE": "'Venda por agente autorizado, paga por comissão'",
                   "VALID_FOR_START_DATE_TIME": "d.FIRST_SALE::TIMESTAMP_NTZ",
                   "PARTY_ROLE_ID": sid("PARTNER_ROLE", "d.ORG_N"), "PRODUCT_OFFERING_ID": sid("OFFER_SPEC", "d.OFFER_N")},
                  label="dealers' role on the offerings they sell"))
    # SnowTelco sells every product specification of its catalogue (components, offer product
    # specifications, data allowances, handsets) under a sales specification of its own.
    specs_sold = f"""(SELECT c.COMP_N AS N, 'Ativo' AS STATUS, '2008-01-01'::DATE AS SINCE, NULL::DATE AS UNTIL FROM {W}.L_COMPONENT_N c
 UNION ALL SELECT 100 + o.OFFER_N, IFF(o.WITHDRAW_DATE IS NULL, 'Ativo', 'Descontinuado'), o.LAUNCH_DATE, o.WITHDRAW_DATE FROM {W}.L_OFFER o
 UNION ALL SELECT 500 + v.N, 'Ativo', '2020-01-01'::DATE, NULL FROM {vals(["N"], [(n,) for n, *_ in ALLOWANCE_SPECS])}
 UNION ALL SELECT 7100 + i.ITEM_N, 'Ativo', i.LAUNCH_DATE, NULL FROM {W}.W_STOCK_ITEM i WHERE i.DEVICE_TYPE = 'HANDSET') p"""
    s.append(Entity(
        "FULFILLED_SALES_PROD_SPEC", specs_sold, sales_spec(13, "p.N"),
        {"PURPOSE": "'Venda ao cliente final pela SnowTelco'", "STATUS": "p.STATUS",
         "VALID_FOR_START_DATE_TIME": "p.SINCE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "p.UNTIL::TIMESTAMP_NTZ",
         "PARTY_ROLE_ID": sid("SERVICE_PROVIDER", "1"), "PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", "p.N")},
        label="SnowTelco's sales specification of each product specification"))
    # Handsets sold with mobile plans: a goods product specification per stock model, realized as it.
    handsets = f"{W}.W_STOCK_ITEM i"
    s.append(Entity(
        "GOODS_PRODUCT_SPEC", handsets, sid("PRODUCT_SPEC", "7100 + i.ITEM_N"),
        {"BRAND": "i.BRAND", "STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "i.LAUNCH_DATE::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'PS-' || i.SKU", "ROOT_ENTITY.NAME": "i.BRAND || ' ' || i.MODEL",
         "ROOT_ENTITY.DESCRIPTION": "'Telemóvel ' || i.BRAND || ' ' || i.MODEL || ' (PVP de lançamento ' "
                                    "|| REPLACE(TO_VARCHAR(i.LAUNCH_PRICE_EUR, 'FM99990.00'), '.', ',') || ' €)'"},
        where="i.DEVICE_TYPE = 'HANDSET'", label="handset product specifications"))
    s.append(Link("GOODS_PRODUCT_SPEC_REALIZED_AS", handsets,
                  {"GOODS_PRODUCT_SPEC_ID": sid("PRODUCT_SPEC", "7100 + i.ITEM_N"), "STOCK_ITEM_ID": sid("STOCK_ITEM", "i.ITEM_N")},
                  where="i.DEVICE_TYPE = 'HANDSET'", label="handset specification -> stock item"))
    # MEO's wholesale ADSL access (wholesale.py's product specification and offering), which SnowTelco
    # buys for its ADSL lines since its access contract with MEO (W_MEO_OFFER_PRICE).
    meo_since = f"(SELECT MIN(VALID_FROM) FROM {W}.W_MEO_OFFER_PRICE)::TIMESTAMP_NTZ"
    s.append(Entity(
        "PURCHASE_PRODUCT_SPECIFICATION", "(SELECT 1 AS N) x", MEO_PURCHASE_SPEC,
        {"PURPOSE": "'Compra do acesso grossista ADSL à MEO para as linhas ADSL da SnowTelco'", "STATUS": "'Ativo'",
         "VALID_FOR_START_DATE_TIME": meo_since, "PARTY_ROLE_ID": sid("PARTNER_ROLE", str(MEO_ORG_N)),
         "PURCHASE_PRODUCT_SPECIFICATION.PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", str(MEO_ACCESS_N)),
         "PARTY_ROLE_PRODUCT_SPECIFICATION.PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", str(MEO_ACCESS_N))},
        label="SnowTelco's purchase of MEO's wholesale ADSL access"))
    s.append(Entity(
        "PURCHASE_PRODUCT_OFFERING", "(SELECT 1 AS N) x", MEO_PURCHASE_OFFERING,
        {"MARKETED_BY": "TRUE", "ORDER_TAKEN_BY": "TRUE", "BILLED_BY": "TRUE", "PAYMENT_MADE_TO": "TRUE", "PAYMENT_ACCEPTED_BY": "TRUE",
         "POST_ORDER_FULFILLED_BY": "TRUE", "AFTER_SALES_SERVICE_PROVIDED_BY": "TRUE", "PARTY_ROLE_PROD_OFFER_STATUS": "'Ativo'",
         "PURPOSE": "'Oferta grossista de acesso ADSL da MEO, comprada pela SnowTelco: a MEO fornece, fatura e repara o acesso'",
         "VALID_FOR_START_DATE_TIME": meo_since, "PARTY_ROLE_ID": sid("PARTNER_ROLE", str(MEO_ORG_N)),
         "PRODUCT_OFFERING_ID": sid("OFFER_SPEC", str(MEO_ACCESS_N)), "PARTY_ROLE_PRODUCT_SPECIFICATION_ID": MEO_PURCHASE_SPEC},
        label="MEO's role on the wholesale ADSL access offering SnowTelco buys"))
    s.append(Link("CFS_SPEC_REALIZED_AS", f"{W}.L_CFS_SPEC cf",
                  {"PURCHASE_PRODUCT_SPECIFICATION_ID": MEO_PURCHASE_SPEC, "CUSTOMER_FACING_SERVICE_SPEC_ID": sid("CFS_SPEC", "cf.SPEC_N")},
                  where="cf.LINE_TYPE = 'BROADBAND'", label="fixed internet service -> purchased wholesale access (ADSL)"))
    return s


def specification_types() -> list:
    from .catalog import vals
    from .sales import QUOTE_SPECS
    s: list = []
    cats = vals(["K", "NAME", "DESCR"], PRODUCT_CATEGORIES)
    s.append(Entity("PRODUCT_CATEGORY", cats, sid("CL_SPEC_TYPE", "v.K"), {"NAME": "v.NAME", "DESCRIPTION": "v.DESCR"},
                    label="product categories"))
    categorized = f"""(SELECT c.COMP_N AS N, {COMPONENT_CATEGORY} AS K FROM {W}.L_COMPONENT_N c
 UNION ALL SELECT 100 + o.OFFER_N, IFF(o.IS_BUNDLE, 8, MIN({COMPONENT_CATEGORY}))
 FROM {W}.L_OFFER o, LATERAL FLATTEN(INPUT => SPLIT(o.COMPONENTS, '|')) f JOIN {W}.L_COMPONENT_N c ON c.COMPONENT = f.VALUE::VARCHAR
 GROUP BY o.OFFER_N, o.IS_BUNDLE
 UNION ALL SELECT 500 + column1, 7 FROM VALUES (1), (2), (3), (4)
 UNION ALL SELECT 7100 + ITEM_N, 9 FROM {W}.W_STOCK_ITEM WHERE DEVICE_TYPE = 'HANDSET'
 UNION ALL SELECT {MEO_ACCESS_N}, 3) p"""
    s.append(Link("PRODUCT_SPECIFICATION_TYPE_CATERGORIZES", categorized,
                  {"PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", "p.N"), "PRODUCT_SPECIFICATION_TYPE_ID": sid("CL_SPEC_TYPE", "p.K")},
                  label="product specification -> category"))
    rtypes = vals(["K", "NAME", "DESCR"], [(k, n, d) for k, n, d, _ in RESOURCE_TYPES])
    s.append(Entity("RESOURCE_SPECIFICATION_TYPE", rtypes, sid("CL_SPEC_TYPE", "100 + v.K"), {"NAME": "v.NAME", "DESCRIPTION": "v.DESCR"},
                    label="resource specification types"))
    prefixes = vals(["K", "PREFIX"], [(k, p) for k, _, _, ps in RESOURCE_TYPES for p in ps])
    s.append(Link("RESOURCE_SPECIFICATION_TYPE_CATEGORIZES", f"{RESOURCE_SPECS_ALL} JOIN {prefixes} ON STARTSWITH(r.CODE, v.PREFIX)",
                  {"RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "r.N"), "RESOURCE_SPEC_TYPE_ID": sid("CL_SPEC_TYPE", "100 + v.K")},
                  label="resource specification -> type (by its code)"))
    stypes = vals(["K", "NAME", "DESCR"], [(k, n, d) for k, n, d, _ in SERVICE_TYPES])
    s.append(Entity("SERVICE_SPECIFICATION_TYPE", stypes, sid("CL_SPEC_TYPE", "200 + v.K"), {"NAME": "v.NAME", "DESCRIPTION": "v.DESCR"},
                    label="service specification types"))
    s.append(Link("SERVICE_SPECIFICATION_TYPE_CATEGORIZES", f"{W}.L_CFS_SPEC cf",
                  {"SERVICE_SPECIFICATION_ID": sid("CFS_SPEC", "cf.SPEC_N"), "SERVICE_SPECIFICATION_TYPE_ID": sid("CL_SPEC_TYPE", f"200 + {CFS_TYPE}")},
                  label="customer-facing service specification -> type"))
    s.append(Link("SERVICE_SPECIFICATION_TYPE_CATEGORIZES", "(SELECT column1 AS N FROM VALUES (1), (2), (3), (4)) v",
                  {"SERVICE_SPECIFICATION_ID": uv_service_spec("v.N"), "SERVICE_SPECIFICATION_TYPE_ID": sid("CL_SPEC_TYPE", "201")},
                  label="data bucket specifications -> mobile"))
    s.append(Link("SERVICE_SPECIFICATION_TYPE_CATEGORIZES", vals(["N", "K"], list(RFS_TYPE.items())),
                  {"SERVICE_SPECIFICATION_ID": sid("RFS_SPEC", "v.N"), "SERVICE_SPECIFICATION_TYPE_ID": sid("CL_SPEC_TYPE", "200 + v.K")},
                  label="resource-facing service specification -> type"))
    qtypes = vals(["K", "NAME", "DESCR"], [(k, n, d) for k, n, d, _ in QUOTE_TYPES])
    s.append(Entity("SALES_QUOTE_SPECIFICATION_TYPE", qtypes, sid("CL_SPEC_TYPE", "300 + v.K"), {"NAME": "v.NAME", "DESCRIPTION": "v.DESCR"},
                    label="sales quote specification types (private, public procurement)"))
    s.append(Link("SALES_QUOTE_SPECIFICATION_TYPE_CATEGORIZES",
                  vals(["N", "K"], [(n, k) for k, _, _, ns in QUOTE_TYPES for n in ns if n in {q_[0] for q_ in QUOTE_SPECS}]),
                  {"SALES_QUOTE_SPECIFICATION_ID": sid("QUOTE_SPEC", "v.N"), "SALES_QUOTE_SPECIFICATION_TYPE_ID": sid("CL_SPEC_TYPE", "300 + v.K")},
                  label="quote specification -> type"))
    return s


def characteristics() -> list:
    from .catalog import COMPONENT_CHARS, PRODUCT_CHAR_UNITS, PRODUCT_CHAR_VALUES, PRODUCT_CHARS, USAGE_CHARS, product_char_value_n, vals
    from .network_depth import PROFILE_SINCE, PROFILE_VALUES
    s: list = []
    names = vals(["K", "NAME", "VALUE_TYPE", "DESCR"], PRODUCT_CHARS)
    use = {"MIN_CARDINALITY": "1", "MAX_CARDINALITY": "1", "CAN_BE_OVER_RIDDEN": "FALSE", "EXTENSIBLE": "FALSE", "IS_PACKAGE": "FALSE"}
    # --- product characteristics: which characteristics each component specification uses, and the
    # value it takes (products.py writes the values on every line product).
    s.append(Entity(
        "PRODUCT_SPEC_CHAR_USE", f"{COMPONENT_CHARS} JOIN {names} ON v.K = k.N", sid("CL_CHAR_USE", "c.COMP_N * 10 + k.N"),
        dict(use, NAME="v.NAME", DESCRIPTION="v.DESCR || ' (' || c.NAME || ')'", VALID_FOR_START_DATE_TIME="'2008-01-01'::TIMESTAMP_NTZ",
             PRODUCT_SPECIFICATION_ID=sid("PRODUCT_SPEC", "c.COMP_N"), ENTITY_SPECIFICATION_ID=sid("PRODUCT_SPEC", "c.COMP_N"),
             PRODUCT_SPEC_CHARACTERISTIC_ID=sid("PRODUCT_SPEC_CHAR", "k.N"), CHARACTERISTIC_SPECIFICATION2_ID=sid("PRODUCT_SPEC_CHAR", "k.N")),
        label="characteristics each component specification uses"))
    # The end of the minimum term is carried by the products of the offerings with one (products.py).
    s.append(Entity(
        "PRODUCT_SPEC_CHAR_USE", f"{W}.L_OFFER o JOIN {names} ON v.K = 5", sid("CL_CHAR_USE", "(100 + o.OFFER_N) * 10 + 5"),
        dict(use, NAME="v.NAME", DESCRIPTION="v.DESCR || ' (' || o.NAME || ')'", VALID_FOR_START_DATE_TIME="o.LAUNCH_DATE::TIMESTAMP_NTZ",
             PRODUCT_SPECIFICATION_ID=sid("PRODUCT_SPEC", "100 + o.OFFER_N"), ENTITY_SPECIFICATION_ID=sid("PRODUCT_SPEC", "100 + o.OFFER_N"),
             PRODUCT_SPEC_CHARACTERISTIC_ID=sid("PRODUCT_SPEC_CHAR", "5"), CHARACTERISTIC_SPECIFICATION2_ID=sid("PRODUCT_SPEC_CHAR", "5")),
        where="o.LOYALTY_MONTHS > 0", label="end of the minimum term on the offerings with one"))
    pvals = vals(["K", "J", "VALUE", "UNIT"], [(k, j, v, PRODUCT_CHAR_UNITS[k]) for k, vs in PRODUCT_CHAR_VALUES.items() for j, v in enumerate(vs, 1)])
    s.append(Entity(
        "PRODUCT_SPEC_CHARACTERISTIC_VALUE", f"{pvals} JOIN {vals_as('t', ['N', 'TYPE'], [(n, t) for n, _, t, _ in PRODUCT_CHARS])} ON t.N = v.K",
        sid("CL_CHAR_VALUE", "v.K * 100 + v.J"),
        {"PRODUCT_SPEC_CHARACTERISTIC_ID": sid("PRODUCT_SPEC_CHAR", "v.K"), "CHARACTERISTIC_SPECIFICATION_ID": sid("PRODUCT_SPEC_CHAR", "v.K"),
         "VALUE": "v.VALUE", "VALUE_TYPE": "IFF(v.VALUE = 'Ilimitado', 'string', t.TYPE)", "UNIT_OF_MEASURE": "v.UNIT", "IS_DEFAULT": "FALSE",
         "VALID_FOR_START_DATE_TIME": "'2008-01-01'::TIMESTAMP_NTZ"},
        label="allowed product characteristic values (speeds, allowances, channels, technologies)"))
    comp_value = ("CASE k.N WHEN 2 THEN c.DOWNLOAD_MBPS::VARCHAR WHEN 3 THEN COALESCE(c.DATA_GB::VARCHAR, 'Ilimitado') "
                  "WHEN 4 THEN c.TV_CHANNELS::VARCHAR WHEN 6 THEN CASE WHEN c.COMPONENT LIKE 'FIBRE%' THEN 'FTTH (GPON)' "
                  "WHEN c.COMPONENT LIKE 'DSL%' THEN 'ADSL2+' WHEN c.COMPONENT = 'TV_SAT_100' THEN 'Satélite (DTH)' "
                  "WHEN c.LINE_TYPE = 'TV' THEN 'IPTV' END END")
    cvals = f"""(SELECT c.COMP_N, k.N AS K, {product_char_value_n('k.N', comp_value)} AS VN FROM {COMPONENT_CHARS}) x"""
    s.append(Entity(
        "PROD_SPEC_CHAR_VALUE_USE", cvals, sid("CL_CHAR_VALUE_USE", "x.COMP_N * 1000 + x.VN"),
        {"PRODUCT_SPEC_CHAR_USE_ID": sid("CL_CHAR_USE", "x.COMP_N * 10 + x.K"), "ENTITY_SPEC_CHAR_USE_ID": sid("CL_CHAR_USE", "x.COMP_N * 10 + x.K"),
         "PRODUCT_SPEC_CHARACTERISTIC_VALUE_ID": sid("CL_CHAR_VALUE", "x.VN"), "CHARACTERISTIC_SPEC_VALUE_ID": sid("CL_CHAR_VALUE", "x.VN"),
         "IS_DEFAULT": "TRUE", "VALID_FOR_START_DATE_TIME": "'2008-01-01'::TIMESTAMP_NTZ"},
        where="x.VN IS NOT NULL", label="the value each component specification takes"))
    # --- resource characteristics (topology.py): a value use for each allowed value a resource carries
    # on that use, and for each characteristic's default (single) value.
    rv = f"""(SELECT u.RESOURCE_SPEC_CHAR_USE_ID AS USE_ID, v.RESOURCE_SPEC_CHARACTERISTIC_VALUE_ID AS VALUE_ID, cv.IS_DEFAULT,
        eu.VALID_FOR_START_DATE_TIME AS SINCE
 FROM {CORE}.RESOURCE.RESOURCE_SPEC_CHAR_USE u
 JOIN {CORE}.COMMON.ENTITY_SPEC_CHAR_USE eu ON eu.ENTITY_SPEC_CHAR_USE_ID = u.RESOURCE_SPEC_CHAR_USE_ID
 JOIN {CORE}.RESOURCE.RESOURCE_SPEC_CHARACTERISTIC_VALUE v ON v.RESOURCE_SPEC_CHARACTERISTIC_ID = u.RESOURCE_SPEC_CHARACTERISTIC_ID
 JOIN {CORE}.COMMON.CHARACTERISTIC_SPEC_VALUE cv ON cv.CHARACTERISTIC_SPEC_VALUE_ID = v.RESOURCE_SPEC_CHARACTERISTIC_VALUE_ID
 WHERE u.{SYNTH} AND v.{SYNTH}
   AND FLOOR(u.RESOURCE_SPEC_CHAR_USE_ID / 10000000000000) = {CODES['TOPO_SPEC_CHAR_USE']}
   AND FLOOR(v.RESOURCE_SPEC_CHARACTERISTIC_VALUE_ID / 10000000000000) = {CODES['TOPO_SPEC_CHAR_VALUE']}
   AND (cv.IS_DEFAULT OR (u.RESOURCE_SPEC_CHAR_USE_ID, v.RESOURCE_SPEC_CHARACTERISTIC_VALUE_ID) IN
        (SELECT RESOURCE_SPEC_CHAR_USE_ID, RESOURCE_SPEC_CHARACTERISTIC_VALUE_ID FROM {CORE}.RESOURCE.RESOURCE_CHARACTERISTIC_VALUE))) x"""
    rv_id = sid("CL_CHAR_VALUE_USE", f"{T12} + MOD(x.USE_ID, 10000000000000) * 1000 + MOD(x.VALUE_ID, 10000000000000)")
    s.append(Entity(
        "RESOURCE_SPEC_CHAR_VALUE_USE", rv, rv_id,
        {"RESOURCE_SPEC_CHARACTERISTIC_VALUE_ID": "x.VALUE_ID", "CHARACTERISTIC_SPEC_VALUE_ID": "x.VALUE_ID",
         "ENTITY_SPEC_CHAR_USE_ID": "x.USE_ID", "IS_DEFAULT": "x.IS_DEFAULT", "VALID_FOR_START_DATE_TIME": "x.SINCE"},
        label="resource characteristic values each specification's use takes"))
    s.append(Link("RESOURCE_SPEC_CHAR_USE_ENUMERATED_BY", rv,
                  {"RESOURCE_SPEC_CHAR_VALUE_USE_ID": rv_id, "RESOURCE_SPEC_CHAR_USE_ID": "x.USE_ID"},
                  label="resource characteristic use -> the values it allows"))
    # --- usage characteristics: each usage specification's use of the characteristics its records
    # carry (usage.py, rating.py set USAGE_SPEC_CHAR_USE_ID), the values, and each use's values.
    unames = vals(["K", "NAME", "VALUE_TYPE"], USAGE_CHARS)
    s.append(Entity(
        "USAGE_SPEC_CHAR_USE",
        f"(SELECT SPEC_N, K, MIN(FIRST_D) AS SINCE FROM {W}.L_CATALOG_LINKS_USAGE_USE GROUP BY 1, 2) u JOIN {unames} ON v.K = u.K",
        usage_char_use("u.SPEC_N", "u.K"),
        {"NAME": "v.NAME", "DESCRIPTION": "'Característica registada no consumo'", "MIN_CARDINALITY": "0", "MAX_CARDINALITY": "1",
         "CAN_BE_OVER_RIDDEN": "FALSE", "EXTENSIBLE": "FALSE", "IS_PACKAGE": "FALSE", "VALID_FOR_START_DATE_TIME": "u.SINCE::TIMESTAMP_NTZ",
         "USAGE_SPECIFICATION_ID": sid("USAGE_SPEC", "u.SPEC_N"), "ENTITY_SPECIFICATION_ID": sid("USAGE_SPEC", "u.SPEC_N"),
         "USAGE_SPEC_CHARACTERISTIC_ID": sid("USAGE_SPEC_CHAR", "u.K"), "CHARACTERISTIC_SPECIFICATION2_ID": sid("USAGE_SPEC_CHAR", "u.K")},
        label="characteristics each usage specification records"))
    units = vals_as("un", ["K", "UNIT"], list(USAGE_UNITS.items()))
    s.append(Entity(
        "USAGE_SPEC_CHARACTERISTIC_VALUE",
        f"{W}.L_CATALOG_LINKS_USAGE_VALUE x JOIN {unames} ON v.K = x.K LEFT JOIN {units} ON un.K = x.K",
        sid("CL_CHAR_VALUE", f"{T12} + x.K * 1000 + x.J"),
        {"USAGE_SPEC_CHARACTERISTIC_ID": sid("USAGE_SPEC_CHAR", "x.K"), "CHARACTERISTIC_SPECIFICATION_ID": sid("USAGE_SPEC_CHAR", "x.K"),
         "VALUE": "x.VALUE", "VALUE_TYPE": "v.VALUE_TYPE", "UNIT_OF_MEASURE": "IFF(x.VALUE IS NULL, un.UNIT, NULL)",
         "VALUE_FROM": "IFF(x.VALUE IS NULL AND x.K <> 19, '0', NULL)", "VALUE_TO": "IFF(x.K = 4, '1', NULL)",
         "IS_DEFAULT": "FALSE", "VALID_FOR_START_DATE_TIME": "x.FIRST_D::TIMESTAMP_NTZ"},
        label="usage characteristic values (enumerations; units of the quantities)"))
    usage_value_use = f"""(SELECT u.SPEC_N, u.K, v.J, u.FIRST_D FROM {W}.L_CATALOG_LINKS_USAGE_USE u
 JOIN {W}.L_CATALOG_LINKS_USAGE_VALUE v ON v.K = u.K AND EQUAL_NULL(v.VALUE, u.VALUE)) x"""
    s.append(Link("ENTITY_SPEC_CHAR_VALUE_USE", usage_value_use,
                  {"ENTITY_SPEC_CHAR_VALUE_USE_ID": sid("CL_CHAR_VALUE_USE", f"{2 * T12} + x.SPEC_N * 100000 + x.K * 1000 + x.J"),
                   "IS_DEFAULT": "FALSE", "VALID_FOR_START_DATE_TIME": "x.FIRST_D::TIMESTAMP_NTZ",
                   "CHARACTERISTIC_SPEC_VALUE_ID": sid("CL_CHAR_VALUE", f"{T12} + x.K * 1000 + x.J"),
                   "ENTITY_SPEC_CHAR_USE_ID": usage_char_use("x.SPEC_N", "x.K")},
                  label="values each usage specification records"))
    # The mobile data profile values on the radio access service's characteristic uses (network_depth.py).
    s.append(Link("ENTITY_SPEC_CHAR_VALUE_USE", PROFILE_VALUES,
                  {"ENTITY_SPEC_CHAR_VALUE_USE_ID": sid("CL_CHAR_VALUE_USE", f"{3 * T12} + v.K * 1000 + v.K * 100 + v.J"),
                   "IS_DEFAULT": "v.J = 1 AND v.K < 3", "VALID_FOR_START_DATE_TIME": PROFILE_SINCE,
                   "CHARACTERISTIC_SPEC_VALUE_ID": sid("PROFILE_SPEC_CHAR_VALUE", "v.K * 100 + v.J"),
                   "ENTITY_SPEC_CHAR_USE_ID": sid("PROFILE_SPEC_CHAR_USE", "v.K")},
                  label="mobile data profile values of the radio access service"))
    # Roaming prices outside the EU depend on the zone of the country visited: each zone's voice and
    # SMS tariff (rating.py W_USAGE_TARIFF; data prices go by data zone, which is not recorded).
    tariffs = f"""(SELECT t.*, v.J FROM {W}.W_USAGE_TARIFF t JOIN {W}.L_CATALOG_LINKS_USAGE_VALUE v ON v.K = 17 AND v.VALUE = t.ZONE_CODE
 WHERE t.USAGE_SPEC_K = 1 AND t.SERVICE IN ('VOZ_ORIGINADA', 'VOZ_TERMINADA', 'SMS_ORIGINADO')
   AND EXISTS (SELECT 1 FROM {W}.L_CATALOG_LINKS_USAGE_USE u WHERE u.SPEC_N = 101 AND u.K = 17 AND u.VALUE = t.ZONE_CODE)) t"""
    s.append(Link("CHARACTERISTIC_PRICE_DEPENDENCY", tariffs,
                  {"CHARACTERISTIC_PRICE_DEPENDENCY_ID": sid("CL_SMALL", f"{T12} + t.TARIFF_N"),
                   "NAME": "t.NAME || ': preço da zona ' || t.ZONE_CODE",
                   "VALID_FOR_START_DATE_TIME": "t.VALID_FROM::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "t.VALID_TO::TIMESTAMP_NTZ",
                   "COMPONENT_PROD_OFFER_PRICE_ID": sid("OFFER_PRICE", "3000 + t.TARIFF_N")},
                  label="non-EU roaming prices that depend on the zone"))
    s.append(Link("CHAR_PRICE_DEP_MEMBER", tariffs,
                  {"CHAR_PRICE_DEP_MEMBER_ID": sid("CL_SMALL", f"{2 * T12} + t.TARIFF_N * 10 + 1"), "OPERATOR": "'='", "SEQUENCE": "1",
                   "CHARACTERISTIC_PRICE_DEPENDENCY_ID": sid("CL_SMALL", f"{T12} + t.TARIFF_N"),
                   "ENTITY_SPEC_CHAR_VALUE_USE_ID": sid("CL_CHAR_VALUE_USE", f"{2 * T12} + 101 * 100000 + 17 * 1000 + t.J")},
                  label="zone the price applies to"))
    return s


def segments() -> list:
    from .catalog import vals
    from .engagement import GROUPS, WAVES
    s: list = []
    chars = vals(["K", "CODE", "NAME", "DESCR"], SEGMENT_CHARS)
    s.append(Entity("ATOMIC_MARKET_SEGMENT_CHARACTERISTIC", chars, sid("CL_SEGMENT_CHAR", "v.K"),
                    {"ID": "v.CODE", "NAME": "v.NAME", "DESCRIPTION": "v.DESCR", "VALUE_TYPE": "'string'", "MIN_CARDINALITY": "1",
                     "MAX_CARDINALITY": "1", "EXTENSIBLE": "FALSE", "VALID_FOR_START_DATE_TIME": "'2005-01-01'::TIMESTAMP_NTZ"},
                    label="market segment characteristics"))
    rule = f"(SELECT VALUE FROM {W}.REF_SALES_RULE WHERE RULE_CODE = '{{}}')::INT"
    micro, medium = rule.format("SME_MICRO_MAX_STAFF"), rule.format("SME_MEDIUM_MAX_STAFF")
    values = vals(["J", "K", "VALUE"], SEGMENT_VALUES)
    s.append(Link("MARKET_SEGMENT_CHARACTERISTIC_VALUE", values,
                  {"MARKET_SEGMENT_CHARACTERISTIC_VALUE_ID": sid("CL_SEGMENT_CHAR", "100 + v.J"), "VALUE": "v.VALUE", "VALUE_TYPE": "'string'",
                   "FROM_VALUE": f"CASE v.J WHEN 4 THEN '0' WHEN 5 THEN {micro}::VARCHAR WHEN 6 THEN {medium}::VARCHAR END",
                   "TO_VALUE": f"CASE v.J WHEN 4 THEN ({micro} - 1)::VARCHAR WHEN 5 THEN ({medium} - 1)::VARCHAR END",
                   "UNIT_OF_MEASURE": "IFF(v.K = 2, 'pessoas ao serviço', NULL)", "IS_DEFAULT": "FALSE",
                   "VALID_FOR_START_DATE_TIME": "'2005-01-01'::TIMESTAMP_NTZ"},
                  label="market segment characteristic values"))
    s.append(Link("MARKET_SEGMENT_CHARACTERISTIC_ENUMERATED_USING", values,
                  {"MARKET_SEGMENT_CHARACTERISTIC_VALUE_ID": sid("CL_SEGMENT_CHAR", "100 + v.J"),
                   "MARKET_SEGMENT_CHARACTERISTIC_ID": sid("CL_SEGMENT_CHAR", "v.K")},
                  label="characteristic -> its values"))
    described = vals(["CUST_TYPE", "J"], [(t, j) for t, js in SEGMENT_DESCRIPTION.items() for j in js])
    seg = f"{described} JOIN {W}.L_SEGMENT g ON g.CUST_TYPE = v.CUST_TYPE JOIN {vals_as('x', ['J', 'K', 'VALUE'], SEGMENT_VALUES)} ON x.J = v.J"
    s.append(Link("MARKET_SEGMENT_DESCRIBED_BY_MARKET_SEGMENT_CHARACTERISTIC", seg,
                  {"MARKET_SEGMENT_ID": sid("MARKET_SEGMENT", "g.SEG_N"), "MARKET_SEGMENT_CHARACTERISTIC_ID": sid("CL_SEGMENT_CHAR", "x.K")},
                  label="market segment -> the characteristics that define it"))
    s.append(Link("MARKET_SEGMENT_DESCRIBED_BY_MARKET_SEGMENT_CHARACTERISTIC_VALUE", seg,
                  {"MARKET_SEGMENT_ID": sid("MARKET_SEGMENT", "g.SEG_N"), "MARKET_SEGMENT_CHARACTERISTIC_VALUE_ID": sid("CL_SEGMENT_CHAR", "100 + v.J")},
                  label="market segment -> its characteristic values"))
    # A profile (segment) specification per segment SnowTelco keeps: the market segments, each
    # campaign wave's target list and each campaign's target and control groups (engagement.py
    # points PARTY_PROFILE_SPEC_ID and SEGMENT_SPECIFICATION_ID at them).
    def profile(src, code, n, category, name, event, since, until=None, descr=None):
        return Entity("PARTY_PROFILE_SPEC", src, segment_spec(code, n),
                      {"CATEGORY": category, "SEGMENT_SPECIFICATION.ID": f"'ESP-' || {name[0]}", "SEGMENT_SPECIFICATION.NAME": name[1],
                       "TRIGGERING_EVENT": event, "STATUS": "'Ativo'", "VALID_FOR_START_DATE_TIME": f"({since})::TIMESTAMP_NTZ",
                       "VALID_FOR_END_DATE_TIME": f"({until})::TIMESTAMP_NTZ" if until else "NULL::TIMESTAMP_NTZ",
                       "ROOT_ENTITY.ID": f"'ESP-' || {name[0]}", "ROOT_ENTITY.NAME": name[1],
                       "ROOT_ENTITY.DESCRIPTION": descr or name[1]},
                      label=f"profile specifications: {category.strip(chr(39))}")
    s.append(profile(f"{W}.L_SEGMENT g", 10, "g.SEG_N", "'Segmento de mercado'", ("g.CUST_TYPE", "'Segmento ' || g.NAME"),
                     "'Classificação do cliente na adesão'", "'2005-01-01'",
                     descr="g.CATEGORY || ' - ' || g.SUB_CATEGORY"))
    s.append(profile(WAVES, CODES["WAVE_LIST"], "w.CAMPAIGN_N * 10 + w.K", "'Lista de campanha'",
                     ("'LST-' || w.CAMPAIGN_N || '-' || w.K", "'Lista de alvos - ' || w.NAME || ' (' || w.CHANNEL || ')'"),
                     "'Preparação da vaga da campanha (7 dias antes)'", "DATEADD(day, -7, w.START_DATE)", "w.END_DATE"))
    s.append(profile(GROUPS, CODES["CAMPAIGN_GROUP"], "g.CAMPAIGN_N * 10 + g.G", "'Grupo de campanha'",
                     ("IFF(g.G = 1, 'ALV-', 'CTL-') || g.CAMPAIGN_N", "IFF(g.G = 1, 'Grupo-alvo - ', 'Grupo de controlo - ') || g.NAME"),
                     "'Sorteio dos clientes elegíveis (14 dias antes da campanha)'", "DATEADD(day, -14, g.START_DATE)", "g.END_DATE"))
    # Segmentations: the market segments, and each campaign's groups and its channel lists.
    campaigns = f"{W}.W_CAMPAIGN cp"
    s.append(Link("SEGMENTATION_SPECIFICATION", "(SELECT 1 AS N) x",
                  {"SEGMENTATION_SPECIFICATION_ID": sid("CL_SEGMENT_CHAR", f"{T12} + 1"), "ID": "'SEGM-MERCADO'",
                   "NAME": "'Segmentação de clientes por tipo de cliente, dimensão e serviço'", "TRIGGERING_EVENT": "'Adesão do cliente'"},
                  label="market segmentation"))
    s.append(Link("SEGMENTATION_SPECIFICATION", campaigns,
                  {"SEGMENTATION_SPECIFICATION_ID": sid("CL_SEGMENT_CHAR", f"{T12} + 100 + cp.CAMPAIGN_N"), "ID": "'SEGM-GRP-' || cp.CAMPAIGN_N",
                   "NAME": "'Grupo-alvo e grupo de controlo - ' || cp.NAME", "TRIGGERING_EVENT": "'Sorteio dos clientes elegíveis'"},
                  where=f"cp.CAMPAIGN_N IN (SELECT CAMPAIGN_N FROM {GROUPS})", label="campaign group segmentations"))
    s.append(Link("SEGMENTATION_SPECIFICATION", campaigns,
                  {"SEGMENTATION_SPECIFICATION_ID": sid("CL_SEGMENT_CHAR", f"{T12} + 200 + cp.CAMPAIGN_N"), "ID": "'SEGM-LST-' || cp.CAMPAIGN_N",
                   "NAME": "'Listas de alvos por canal - ' || cp.NAME", "TRIGGERING_EVENT": "'Preparação das vagas da campanha'"},
                  where=f"cp.CAMPAIGN_N IN (SELECT CAMPAIGN_N FROM {WAVES})", label="campaign channel-list segmentations"))
    s.append(Link("SEGMEN_SPECIFICATION_IS_COMPOSED_OF", f"{W}.L_SEGMENT g",
                  {"SEGMENT_SPECIFICATION_ID": segment_spec(10, "g.SEG_N"), "SEGMENTATION_SPECIFICATION_ID": sid("CL_SEGMENT_CHAR", f"{T12} + 1")},
                  label="market segmentation -> segment specifications"))
    s.append(Link("SEGMEN_SPECIFICATION_IS_COMPOSED_OF", GROUPS,
                  {"SEGMENT_SPECIFICATION_ID": segment_spec(CODES["CAMPAIGN_GROUP"], "g.CAMPAIGN_N * 10 + g.G"),
                   "SEGMENTATION_SPECIFICATION_ID": sid("CL_SEGMENT_CHAR", f"{T12} + 100 + g.CAMPAIGN_N")},
                  label="campaign groups -> segment specifications"))
    s.append(Link("SEGMEN_SPECIFICATION_IS_COMPOSED_OF", WAVES,
                  {"SEGMENT_SPECIFICATION_ID": segment_spec(CODES["WAVE_LIST"], "w.CAMPAIGN_N * 10 + w.K"),
                   "SEGMENTATION_SPECIFICATION_ID": sid("CL_SEGMENT_CHAR", f"{T12} + 200 + w.CAMPAIGN_N")},
                  label="campaign channel lists -> segment specifications"))
    return s


def billing_statistics() -> list:
    from .billing import RATE_SPEC_K
    from .catalog import vals
    s: list = []
    usage_specs = vals(["N", "NAME", "DESCR", "K"], [x for x in STATISTIC_SPECS if x[3] is not None])
    stat_spec = {"NAME": "v.NAME", "DESCRIPTION": "v.DESCR", "STATUS": "'Ativo'", "VALID_FOR_START_DATE_TIME": "'2017-06-15'::TIMESTAMP_NTZ"}
    s.append(Entity("CUSTOMER_BILLING_STATISTIC_USAGE_CHARACTERISTIC_SUM_SPEC", usage_specs, sid("CL_STAT_SPEC", "v.N"),
                    dict(stat_spec, USAGE_SPEC_CHARACTERISTIC_ID=sid("USAGE_SPEC_CHAR", "v.K")),
                    label="roaming accumulators (EU fair use, permanent roaming)"))
    s.append(Entity("CUSTOMER_BILLING_PRODUCT_CHARGE_SUM_SPEC", vals(["N", "NAME", "DESCR"], [x[:3] for x in STATISTIC_SPECS if x[3] is None]),
                    sid("CL_STAT_SPEC", "v.N"), stat_spec, label="non-EU roaming data charge accumulator"))
    month = "TO_VARCHAR({a}.MONTH_START, 'YYYY-MM')"
    # EU fair use (02_world_60 W_FUP_MONTH): the EU data of each line-month that went over its limit,
    # the data used (EU_MB_BEFORE less what a customer who stopped did not use) against the limit.
    fup = f"{W}.W_FUP_MONTH f JOIN {W}.W_LINE l ON l.LINE_N = f.LINE_N"
    n1 = f"{T12} + l.LINE_SEQ * 100 + f.MONTH_IDX"
    s.append(Entity("CHARGE_ACCUMULATED_FOR_USAGE_CHARACTERISTIC_SUM", fup, sid("CL_STAT", n1),
                    {"STATISTIC_FOR_PERIOD": month.format(a="f"), "CUSTOMER_BILLING_STATISTIC_SPEC_ID": sid("CL_STAT_SPEC", "1"),
                     "USAGE_CHARACTERISTIC_VALUE_ID": ucv("MONTH", "1", "l.LINE_SEQ * 100 + f.MONTH_IDX")},
                    label="EU fair-use data accumulated per line and month"))
    s.append(Entity("CUSTOMER_BILLING_STATISTIC_USAGE_CHARACTERISTIC_SUM_BALANCE", fup, sid("CL_STAT_BALANCE", n1),
                    {"VALUE": "TO_VARCHAR(ROUND(f.EU_MB_BEFORE - f.CUT_MB, 1))", "CUSTOMER_BILLING_STATISTIC_ID": sid("CL_STAT", n1),
                     "VALID_FOR_START_DATE_TIME": "f.MONTH_START::TIMESTAMP_NTZ",
                     "VALID_FOR_END_DATE_TIME": "DATEADD(second, -1, DATEADD(month, 1, f.MONTH_START)::TIMESTAMP_NTZ)"},
                    label="EU fair-use data balance (MB used in the EU/EEA)"))
    # Permanent roaming (W_ROAM_PERM_MONTH): presence and consumption over the 4-month window.
    perm = f"""{W}.W_ROAM_PERM_MONTH p JOIN {W}.W_LINE l ON l.LINE_N = p.LINE_N
LEFT JOIN {W}.W_USAGE_MONTH u ON u.LINE_N = p.LINE_N AND u.MONTH_START = p.MONTH_START"""
    window = "TO_VARCHAR(DATEADD(month, -3, p.MONTH_START), 'YYYY-MM') || ' a ' || TO_VARCHAR(p.MONTH_START, 'YYYY-MM')"
    for k, spec, col, ucol, what in ((2, 2, "PRESENCE_PCT", "ROAM_COUNTRY", "presence"), (3, 3, "CONSUMPTION_PCT", "DATA_MB", "consumption")):
        n = f"{k * T12} + l.LINE_SEQ * 100 + p.MONTH_IDX"
        usage_k = "5" if ucol == "ROAM_COUNTRY" else "1"
        s.append(Entity("CHARGE_ACCUMULATED_FOR_USAGE_CHARACTERISTIC_SUM", perm, sid("CL_STAT", n),
                        {"STATISTIC_FOR_PERIOD": window, "CUSTOMER_BILLING_STATISTIC_SPEC_ID": sid("CL_STAT_SPEC", str(spec)),
                         "USAGE_CHARACTERISTIC_VALUE_ID": f"IFF(u.{ucol} IS NOT NULL, {ucv('MONTH', usage_k, 'l.LINE_SEQ * 100 + p.MONTH_IDX')}, NULL)"},
                        label=f"permanent-roaming {what} over 4 months per line"))
        s.append(Entity("CUSTOMER_BILLING_STATISTIC_USAGE_CHARACTERISTIC_SUM_BALANCE", perm, sid("CL_STAT_BALANCE", n),
                        {"VALUE": f"TO_VARCHAR(p.{col})", "CUSTOMER_BILLING_STATISTIC_ID": sid("CL_STAT", n),
                         "VALID_FOR_START_DATE_TIME": "DATEADD(month, -3, p.MONTH_START)::TIMESTAMP_NTZ",
                         "VALID_FOR_END_DATE_TIME": "DATEADD(second, -1, DATEADD(month, 1, p.MONTH_START)::TIMESTAMP_NTZ)"},
                        label=f"permanent-roaming {what} balance (% of the window)"))
    # Data charges outside the EU per line and month (rated days, rating.py), summed exactly.
    noneu = f"""(SELECT r.LINE_N, l.LINE_SEQ, r.MONTH_START, r.MONTH_IDX, SUM(r.AMOUNT_DATA::NUMBER(38, 12)) AS AMOUNT
 FROM {RATED_SRC} JOIN {W}.W_LINE l ON l.LINE_N = r.LINE_N
 WHERE r.KIND = 'ROAMING' AND r.AMOUNT_DATA > 0 GROUP BY 1, 2, 3, 4) r"""
    n4 = f"{4 * T12} + r.LINE_SEQ * 100 + r.MONTH_IDX"
    s.append(Entity("CUSTOMER_BILLING_PRODUCT_CHARGE_SUM", noneu, sid("CL_STAT", n4),
                    {"STATISTIC_FOR_PERIOD": month.format(a="r"), "CUSTOMER_BILLING_STATISTIC_SPEC_ID": sid("CL_STAT_SPEC", "4"),
                     "PRODUCT_ID": sid("PRODUCT", "r.LINE_SEQ")},
                    label="non-EU roaming data charges per line and month"))
    s.append(Entity("CUSTOMER_BILLING_PRODUCT_CHARGE_SUM_BALANCE", noneu, sid("CL_STAT_BALANCE", n4),
                    {"VALUE": "ROUND(r.AMOUNT, 2)", "VALUE_CURRENCY": "'EUR'", "CUSTOMER_BILLING_STATISTIC_ID": sid("CL_STAT", n4),
                     "VALID_FOR_START_DATE_TIME": "r.MONTH_START::TIMESTAMP_NTZ",
                     "VALID_FOR_END_DATE_TIME": "DATEADD(second, -1, DATEADD(month, 1, r.MONTH_START)::TIMESTAMP_NTZ)"},
                    label="non-EU roaming data charge balance (EUR, excl. VAT)"))
    # The financial charge of each bill and revenue code (the charge line types, VAT, and the TMDP
    # levy payments.py loads, rate spec 12): every charge line adds up into one (billing.py,
    # disputes.py, payments.py point FINANCIAL_CHARGE_ID at it).
    fin = f"""(SELECT x.BILL_N, x.K, b.ACCOUNT_N FROM (
   SELECT DISTINCT c.BILL_N, COALESCE({RATE_SPEC_K}, IFF(c.CHARGE_TYPE = 'TMDP', 12, NULL)) AS K FROM {W}.W_CHARGE c
   UNION SELECT BILL_N, 6 FROM {W}.W_BILL_TOTAL) x
 JOIN {W}.W_BILL b ON b.BILL_N = x.BILL_N WHERE x.K IS NOT NULL) f"""
    s.append(Link("FINANCIAL_CHARGE", fin,
                  {"FINANCIAL_CHARGE_ID": financial_charge("f.BILL_N", "f.K"), "CUSTOMER_BILL_ID": sid("BILL", "f.BILL_N"),
                   "CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "f.ACCOUNT_N")},
                  label="financial charges (one per bill and revenue code)"))
    # Extra data packs are billed from the allowance month's consumption (rating.py summary).
    s.append(Link("CONSUMPTION_SUMMARY_AGGREGATES_ACB_PROD_USAGE_RATE",
                  f"{W}.W_CHARGE c JOIN {W}.W_ALLOWANCE_MONTH a ON a.LINE_N = c.ADDON_LINE_N AND a.MONTH_START = c.USAGE_MONTH",
                  {"APPLIED_CUSTOMER_BILLING_PRODUCT_USAGE_RATE_ID": sid("CHARGE", "c.CHARGE_N"),
                   "CONSUMPTION_SUMMARY_ID": sid("CONSUMPTION_SUMMARY", "a.ALLOW_N")},
                  where="c.CHARGE_TYPE = 'USO_DADOS'", label="extra data pack charge -> the allowance month's consumption"))
    # Bill runs of each cycle produce the bills of the specifications its accounts use.
    s.append(Link("CYCLE_SPEC_SCHEDULES_CREATION_OF_BILL_DESCRIBED_BY",
                  f"(SELECT DISTINCT a.BILL_CYCLE, IFF(c.IS_BUSINESS, 2, 1) AS SPEC_N FROM {W}.W_ACCOUNT a JOIN {W}.W_CUSTOMER c ON c.CUST_N = a.CUST_N) x",
                  {"PARTY_BILLING_CYCLE_SPECIFICATION_ID": sid("BILL_CYCLE_SPEC", "x.BILL_CYCLE"), "PARTY_BILL_SPEC_ID": sid("BILL_SPEC", "x.SPEC_N")},
                  label="billing cycle specification -> bill specifications"))
    return s


def realisations() -> list:
    from .catalog import vals
    from .rating import ALLOWANCE_SPECS
    s: list = []
    bundles = f"{W}.L_OFFER o"
    s.append(Link("PROD_SPEC_MADE_AVAILABLE_AS", bundles,
                  {"PRODUCT_OFFERING_ID": sid("OFFER_SPEC", "o.OFFER_N"), "PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", "100 + o.OFFER_N")},
                  where="o.IS_BUNDLE", label="bundle product specification -> its offering"))
    s.append(Link("PROD_SPEC_COMPOSITE_COMPRISED_OF",
                  f"(SELECT DISTINCT o.OFFER_N, c.COMP_N FROM {W}.L_OFFER o, LATERAL FLATTEN(INPUT => SPLIT(o.COMPONENTS, '|')) f "
                  f"JOIN {W}.L_COMPONENT_N c ON c.COMPONENT = f.VALUE::VARCHAR WHERE o.IS_BUNDLE) b",
                  {"COMPOSITE_PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", "100 + b.OFFER_N"), "PRODUCT_SPECIFICATION2_ID": sid("PRODUCT_SPEC", "b.COMP_N")},
                  label="bundle product specification -> its components"))
    # The product usage each component's lines are rated for (rated usage, rating.py).
    s.append(Link("PROD_USAGE_SPEC_DESCRIBES_PRODUCT_SPEC",
                  f"""(SELECT DISTINCT 100 + CASE r.KIND WHEN 'PACOTE' THEN 2 WHEN 'ROAMING' THEN 1 ELSE 5 END AS SPEC_N, c.COMP_N
 FROM {RATED_SRC} JOIN {W}.W_LINE l ON l.LINE_N = r.LINE_N JOIN {W}.L_COMPONENT_N c ON c.COMPONENT = l.COMPONENT) x""",
                  {"PRODUCT_USAGE_SPEC_ID": sid("USAGE_SPEC", "x.SPEC_N"), "PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", "x.COMP_N")},
                  label="product usage specification -> component specifications rated"))
    # Resources each component's lines are realized as (products.py): SIM cards, routers and TV boxes
    # (handsets are sold apart, as goods) and numbers; a handset specification as the handset.
    realized = f"""(SELECT DISTINCT c.COMP_N AS N,
        CASE d.DEVICE_TYPE WHEN 'SIM' THEN 1 WHEN 'ONT_ROUTER' THEN 3 WHEN 'ROUTER_DSL' THEN 4 ELSE 5 END AS RS
 FROM {W}.W_DEVICE d JOIN {W}.W_LINE l ON l.LINE_N = d.LINE_N JOIN {W}.L_COMPONENT_N c ON c.COMPONENT = l.COMPONENT
 WHERE d.DEVICE_TYPE <> 'HANDSET'
 UNION SELECT DISTINCT c.COMP_N, CASE WHEN l.COMPONENT = 'M2M_1GB' THEN 13 WHEN l.LINE_TYPE = 'MOBILE' THEN 11 ELSE 12 END
 FROM {W}.W_NUMBER n JOIN {W}.W_LINE l ON l.LINE_N = n.NUM_LINE_N JOIN {W}.L_COMPONENT_N c ON c.COMPONENT = l.COMPONENT
 UNION SELECT 7100 + ITEM_N, 2 FROM {W}.W_STOCK_ITEM WHERE DEVICE_TYPE = 'HANDSET') x"""
    s.append(Link("PRODUCT_SPEC_REALIZED_AS", realized,
                  {"PRODUCT_SPECIFICATION2_ID": sid("PRODUCT_SPEC", "x.N"), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "x.RS")},
                  label="product specification -> resource specifications it is realized as"))
    s.append(Link("PROD_SPEC_REALIZED_AS_RESOURCE_SPEC", realized,
                  {"FULFILLED_SALES_PROD_SPEC_ID": sales_spec(13, "x.N"), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "x.RS")},
                  label="sales product specification -> resource specifications"))
    s.append(Link("PROD_SPEC_REALIZED_AS_CF_SERVICE_SPEC_PRODUCT_SPECIFICATION",
                  f"{W}.L_COMPONENT_N c JOIN {W}.L_CFS_SPEC cf ON cf.LINE_TYPE = c.LINE_TYPE",
                  {"PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", "c.COMP_N"), "CUSTOMER_FACING_SERVICE_SPEC2_ID": sid("CFS_SPEC", "cf.SPEC_N")},
                  label="component specification -> customer-facing service specification"))
    allowances = vals(["N", "COMPONENT", "GB", "NAME"], ALLOWANCE_SPECS)
    s.append(Link("PROD_SPEC_REALIZED_AS_CF_SERVICE_SPEC_PRODUCT_SPECIFICATION", allowances,
                  {"PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", "500 + v.N"), "CUSTOMER_FACING_SERVICE_SPEC2_ID": uv_service_spec("v.N")},
                  label="data allowance specification -> data bucket service specification"))
    s.append(Link("REQUIRES_RESOURCE_FACING_SERVICE_SPEC",
                  f"(SELECT DISTINCT cf.SPEC_N AS CFS_N, {RFS_OF_COMPONENT} AS RFS_N FROM {W}.L_COMPONENT_N c "
                  f"JOIN {W}.L_CFS_SPEC cf ON cf.LINE_TYPE = c.LINE_TYPE) x",
                  {"CUSTOMER_FACING_SERVICE_SPEC_ID": sid("CFS_SPEC", "x.CFS_N"), "RESOURCE_FACING_SERVICE_SPEC_ID": sid("RFS_SPEC", "x.RFS_N")},
                  label="customer-facing -> resource-facing service specifications"))
    # Resources each resource-facing service uses: the line's devices and numbers, and the access
    # network: LTE/NR cells for radio access, the OLT and its PON ports for GPON.
    rfs_res = f"""(SELECT DISTINCT {RFS_OF_COMPONENT} AS RFS_N, x.RS FROM {realized} JOIN {W}.L_COMPONENT_N c ON c.COMP_N = x.N
 UNION SELECT column1, column2 FROM VALUES (1, 6), (1, 7), (2, 8), (2, 33), (2, 34)) y"""
    s.append(Link("RF_SERVICE_SPEC_HAS_RESOURCE_SPECS", rfs_res,
                  {"RESOURCE_FACING_SERVICE_SPEC_ID": sid("RFS_SPEC", "y.RFS_N"), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "y.RS")},
                  label="resource-facing service specification -> resource specifications"))
    # Dependencies between the customer's services (prelude L_CATALOG_LINKS_SERVICE_REL), and the
    # specification-level relationships they follow.
    rel = f"{W}.L_CATALOG_LINKS_SERVICE_REL r"
    s.append(Link("SERVICE_RELATIONSHIP", rel,
                  {"SERVICE_RELATIONSHIP_ID": sid("CL_SERVICE_REL", "r.DEP_SEQ * 100 + r.RK"), "TYPE": "'Depende de'",
                   "VALID_FOR_START_DATE_TIME": "r.VALID_FROM::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "r.VALID_TO::TIMESTAMP_NTZ",
                   "SERVICE_ID": sid("CFS", "r.DEP_SEQ"), "SERVICE2_ID": sid("CFS", "r.BASE_SEQ")},
                  label="service -> the service it runs over (broadband, TV)"))
    srel = f"""(SELECT DEP_CFS, BASE_CFS, MIN(VALID_FROM) AS SINCE, ROW_NUMBER() OVER (ORDER BY DEP_CFS, BASE_CFS) AS K
 FROM {W}.L_CATALOG_LINKS_SERVICE_REL GROUP BY 1, 2) x"""
    s.append(Link("SERVICE_SPEC_RELATIONSHIP", srel,
                  {"SERVICE_SPEC_RELATIONSHIP_ID": sid("CL_SPEC_REL", f"{T12} + x.K"), "TYPE": "'Depende de'",
                   "VALID_FOR_START_DATE_TIME": "x.SINCE::TIMESTAMP_NTZ"},
                  label="service specification dependencies"))
    s.append(Link("SERVICE_SPECIFICATION_REFERENCED_BY", srel,
                  {"SERVICE_SPEC_RELATIONSHIP_ID": sid("CL_SPEC_REL", f"{T12} + x.K"), "SERVICE_SPECIFICATION_ID": sid("CFS_SPEC", "x.DEP_CFS")},
                  label="dependency -> the dependent specification"))
    s.append(Link("SERVICE_SPECIFICATION_REFERENCES", srel,
                  {"SERVICE_SPEC_RELATIONSHIP2_ID": sid("CL_SPEC_REL", f"{T12} + x.K"), "SERVICE_SPECIFICATION2_ID": sid("CFS_SPEC", "x.BASE_CFS")},
                  label="dependency -> the specification depended on"))
    # Product specification relationships: component dependencies (as the services'), and the plans
    # a line moved between keeping its number (W_LINE_CONTINUITY).
    prel = f"""(SELECT T, A, B, SINCE, ROW_NUMBER() OVER (ORDER BY T, A, B) AS K FROM (
   SELECT 'Depende de' AS T, DEP_COMP_N AS A, BASE_COMP_N AS B, MIN(VALID_FROM) AS SINCE FROM {W}.L_CATALOG_LINKS_SERVICE_REL GROUP BY 1, 2, 3
   UNION ALL
   SELECT 'Migração', oc.COMP_N, nc.COMP_N, MIN(n.START_DATE)
   FROM {W}.W_LINE_CONTINUITY k JOIN {W}.W_LINE o ON o.LINE_N = k.OLD_LINE_N JOIN {W}.W_LINE n ON n.LINE_N = k.NEW_LINE_N
   JOIN {W}.L_COMPONENT_N oc ON oc.COMPONENT = o.COMPONENT JOIN {W}.L_COMPONENT_N nc ON nc.COMPONENT = n.COMPONENT
   WHERE oc.COMP_N <> nc.COMP_N GROUP BY 1, 2, 3)) x"""
    s.append(Link("PRODUCT_SPECIFICATION_RELATIONSHIP", prel,
                  {"PRODUCT_SPECIFICATION_RELATIONSHIP_ID": sid("CL_SPEC_REL", "x.K"), "TYPE": "x.T",
                   "VALID_FOR_START_DATE_TIME": "x.SINCE::TIMESTAMP_NTZ",
                   "PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", "x.A"), "PRODUCT_SPECIFICATION2_ID": sid("PRODUCT_SPEC", "x.B")},
                  label="component specification dependencies and migrations"))
    # Data buckets: a usage volume service specification per allowance (the plafond of a capped
    # mobile plan), over the mobile network service, measured by the mobile usage specifications.
    s.append(Entity("USAGE_VOLUME_SERVICE_SPEC", allowances, uv_service_spec("v.N"),
                    {"IS_SHARED": "FALSE", "STATUS": "'Ativo'", "VALID_FOR_START_DATE_TIME": "'2020-01-01'::TIMESTAMP_NTZ",
                     "ROOT_ENTITY.ID": "'CFS-PLF-' || v.GB || 'GB'", "ROOT_ENTITY.NAME": "'Volume de dados ' || v.GB || ' GB'",
                     "ROOT_ENTITY.DESCRIPTION": "v.GB || ' GB de dados móveis por ciclo mensal (' || v.NAME || ')'"},
                    label="data bucket service specifications"))
    s.append(Link("UV_PROD_SPEC_REQUIRES", f"{allowances} JOIN {W}.L_COMPONENT_N c ON c.COMPONENT = v.COMPONENT",
                  {"USAGE_VOLUME_PRODUCT_SPEC_ID": sid("PRODUCT_SPEC", "500 + v.N"), "NETWORK_PRODUCT_SPEC_ID": sid("PRODUCT_SPEC", "c.COMP_N")},
                  label="data allowance -> the mobile component it comes with"))
    s.append(Link("UV_SERVICE_SPEC_REQUIRES", f"{allowances} CROSS JOIN {W}.L_CFS_SPEC cf",
                  {"USAGE_VOLUME_SERVICE_SPEC_ID": uv_service_spec("v.N"), "NETWORK_SERVICE_SPEC_ID": sid("CFS_SPEC", "cf.SPEC_N")},
                  where="cf.LINE_TYPE = 'MOBILE'", label="data bucket -> mobile network service"))
    s.append(Link("UV_SERVICE_SPEC_CONCERNS_SERVICE_USAGE_SPECIFICATION",
                  f"{allowances} CROSS JOIN {W}.L_USAGE_SPEC u",
                  {"USAGE_VOLUME_SERVICE_SPEC_ID": uv_service_spec("v.N"), "SERVICE_USAGE_SPECIFICATION_ID": sid("USAGE_SPEC", "u.SPEC_N")},
                  where="u.LINE_TYPE = 'MOBILE' AND u.GRAIN IN ('MONTH', 'DAY')", label="data bucket -> mobile monthly and daily usage"))
    # Rated usage comes from the service usage: roaming days from the daily usage (02_world_68), packs
    # and EU surcharges from the month's usage.
    s.append(Link("SERVICE_USAGE_SPEC_PARTICIPATES_IN_ATOMIC_PRODUCT_USAGE_SPEC", vals(["SU", "PU"], [(4, 101), (1, 102), (1, 105)]),
                  {"SERVICE_USAGE_SPEC_ID": sid("USAGE_SPEC", "v.SU"), "ATOMIC_PRODUCT_USAGE_SPEC_ID": sid("USAGE_SPEC", "v.PU")},
                  label="service usage -> the rated product usage it feeds"))
    # The monthly SLA performance (performance.py PS-SLA-MES) measures the fixed internet service.
    s.append(Link("SERVICE_SPEC_MEASURED_BY", f"{W}.L_CFS_SPEC cf",
                  {"SERVICE_PERFORMANCE_SPEC_ID": sid("PERF_SPEC", "4"), "SERVICE_SPECIFICATION_ID": sid("CFS_SPEC", "cf.SPEC_N")},
                  where="cf.LINE_TYPE = 'BROADBAND'", label="fixed internet service -> SLA performance specification"))
    return s


def software() -> list:
    s: list = []
    sw = f"{W}.L_CATALOG_LINKS_SOFTWARE w"
    status = "CASE w.RELEASE_STATUS WHEN 1 THEN 'Em produção' WHEN 2 THEN 'Substituída' ELSE 'Planeada' END"
    s.append(Entity(
        "ATOMIC_SOFTWARE_SPECIFICATION", sw, sid("RESOURCE_SPEC", "w.SPEC_N"),
        {"MAJOR_VERSION": "CASE WHEN w.PRODUCT = 'RAN' THEN SPLIT_PART(w.RELEASE, '.', 1) WHEN w.PRODUCT = 'SRAN' THEN LEFT(w.RELEASE, 2) "
                          "WHEN w.VENDOR = 'Huawei' THEN REGEXP_SUBSTR(w.RELEASE, 'V[0-9]+') ELSE SPLIT_PART(LTRIM(w.RELEASE, 'R'), '.', 1) END",
         "MINOR_VERSION": "CASE WHEN w.PRODUCT = 'RAN' THEN SPLIT_PART(w.RELEASE, '.', 2) WHEN w.PRODUCT = 'SRAN' THEN SUBSTR(w.RELEASE, 3) "
                          "WHEN w.VENDOR = 'Huawei' THEN REGEXP_SUBSTR(w.RELEASE, 'R[0-9]+') ELSE SPLIT_PART(w.RELEASE, '.', 2) END",
         "MAINTENANCE_VERSION": "IFF(w.VENDOR = 'Huawei', REGEXP_SUBSTR(w.RELEASE, 'C[0-9]+'), NULL)",
         "OTHER_DESIGNATOR": "w.RELEASE", "RELEASE_STATUS": "w.RELEASE_STATUS", "IS_EXPERIMENTAL": "FALSE", "IS_DISTRIBUTABLE": "FALSE",
         "STATUS": status, "VALID_FOR_START_DATE_TIME": "w.FIRST_WORK::TIMESTAMP_NTZ",
         "VALID_FOR_END_DATE_TIME": "IFF(w.RELEASE_STATUS = 2, w.NEXT_LAST_WORK, NULL)::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'RS-SW-' || UPPER(w.VENDOR) || '-' || w.PRODUCT || '-' || w.RELEASE",
         "ROOT_ENTITY.NAME": "w.VENDOR || ' ' || w.PRODUCT || ' ' || w.RELEASE",
         "ROOT_ENTITY.DESCRIPTION": "IFF(w.DOMAIN = 'RAN', 'Versão de software da rede de acesso rádio ', 'Versão de firmware dos OLT ') "
                                    "|| w.VENDOR || ': ' || w.N_WORKS || ' atualizações de ' || TO_VARCHAR(w.FIRST_WORK, 'YYYY-MM-DD') "
                                    "|| ' a ' || TO_VARCHAR(w.LAST_WORK, 'YYYY-MM-DD')"},
        label="network software releases (RAN, OLT firmware)"))
    # Radio releases run on the LTE and NR cells; an OLT release on the OLT and its vendor's chassis
    # (topology.py: 23 Huawei MA5800-X17, 24 Nokia ISAM FX-16).
    runs = f"""(SELECT w.*, x.RS FROM {sw} JOIN (SELECT column1 AS DOMAIN, column2 AS VENDOR, column3 AS RS
   FROM VALUES ('RAN', NULL, 6), ('RAN', NULL, 7), ('OLT', NULL, 8), ('OLT', 'Huawei', 23), ('OLT', 'Nokia', 24)) x
   ON x.DOMAIN = w.DOMAIN AND (x.VENDOR IS NULL OR x.VENDOR = w.VENDOR)) w"""
    s.append(Link("RESOURCE_SPEC_RUNS_SOFTWARE_SPEC", runs,
                  {"RESOURCE_SPEC_RUNS_SOFTWARE_SPEC_ID": sid("CL_SMALL", f"{4 * T12} + w.RS * 1000 + (w.SPEC_N - 7100)"),
                   "SOFTWARE_VERSION_MIN_REQ": "w.RELEASE", "STATUS": status,
                   "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "w.RS"), "SOFTWARE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "w.SPEC_N")},
                  label="resource specification -> the software releases it runs"))
    # Logical resources hosted by physical ones (management addresses on site cabinets and OLTs, ...).
    hosted = f"""(SELECT DISTINCT p.RESOURCE_SPECIFICATION_ID AS PHYS, l.RESOURCE_SPECIFICATION_ID AS LOGI
 FROM {CORE}.RESOURCE.LOGICAL_RESOURCE_REQUIRES_PHYSICAL_RESOURCE x
 JOIN {CORE}.RESOURCE.RESOURCE l ON l.RESOURCE_ID = x.LOGICAL_RESOURCE_ID
 JOIN {CORE}.RESOURCE.RESOURCE p ON p.RESOURCE_ID = x.PHYSICAL_RESOURCE_ID
 WHERE x.{SYNTH}
   AND l.RESOURCE_SPECIFICATION_ID IN (SELECT LOGICAL_RESOURCE_SPEC_ID FROM {CORE}.RESOURCE.LOGICAL_RESOURCE_SPEC)
   AND p.RESOURCE_SPECIFICATION_ID IN (SELECT PHYSICAL_RESOURCE_SPEC_ID FROM {CORE}.RESOURCE.PHYSICAL_RESOURCE_SPEC)) h"""
    s.append(Link("LR_SPEC_HOSTED_BY", hosted, {"PHYSICAL_RESOURCE_SPEC_ID": "h.PHYS", "LOGICAL_RESOURCE_SPEC_ID": "h.LOGI"},
                  label="logical resource specification -> physical specification hosting it"))
    # The TWAMP probes behind the OLT latency KPI (performance.py KPI-OLT-LAT, test measure 81).
    s.append(Link("TEST_SPECIFICATION", "(SELECT 1 AS N) x",
                  {"TEST_SPECIFICATION_ID": sid("CL_TEST", "1"), "NAME": "'Teste de latência OLT-BNG (TWAMP)'",
                   "DESCRIPTION": "'Sonda ativa TWAMP (RFC 5357) entre cada OLT e o seu BNG: tempo de ida e volta, agregado por dia'",
                   "VALID_FOR_START_DATE_TIME": f"(SELECT MIN(INSTALL_DATE) FROM {W}.W_OLT_CHASSIS)::TIMESTAMP_NTZ"},
                  label="OLT latency test specification"))
    s.append(Entity("RESOURCE_TEST_SPEC", "(SELECT 1 AS N) x", sid("CL_TEST", f"{T12} + 1"),
                    {"TEST_SPECIFICATION3_ID": sid("CL_TEST", "1"), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "8")},
                    label="OLT specification -> latency test"))
    s.append(Link("TEST_SPECIFICATION_TESTS", "(SELECT 1 AS N) x",
                  {"TEST_SPECIFICATION_ID": sid("CL_TEST", "1"), "TEST_MEASURE_DEFINITION_ID": sid("METRIC_DEF_MEASURE", "81")},
                  label="latency test -> the TWAMP round-trip measure"))
    return s


def references() -> list:
    from .catalog import vals
    from .performance import TERMS
    s: list = []
    # Calendar entries of the field force and the contact centre, by kind (their summary).
    cats = vals(["N", "NAME"], [(n, name) for n, name, _ in CALENDAR_CATEGORIES])
    s.append(Link("CALENDAR_ENTRY_CATEGORY", cats, {"CALENDAR_ENTRY_CATEGORY_ID": sid("CL_SMALL", "v.N"), "NAME": "v.NAME"},
                  label="calendar entry categories"))
    cond = " OR ".join(f"(v.N = {n} AND {c})" for n, _, c in CALENDAR_CATEGORIES)
    s.append(Link("CALENDAR_ENTRY_CATEGORY_CALENDAR_ENTRY", f"{CORE}.COMMON.CALENDAR_ENTRY e JOIN {cats} ON {cond}",
                  {"CALENDAR_ENTRY_ID": "e.CALENDAR_ENTRY_ID", "CALENDAR_ENTRY_CATEGORY_ID": sid("CL_SMALL", "v.N")},
                  where=f"e.{SYNTH}", label="calendar entry -> its categories"))
    # Agreement, document, cost and work-contract specifications.
    first_term = f"(SELECT MIN(TERM_START) FROM {W}.W_CONTRACT_TERM WHERE TERM_KIND = v.KIND)::TIMESTAMP_NTZ"
    s.append(Entity("AMENDMENT_AGREEMENT_SPECIFICATION",
                    vals(["N", "KIND", "CODE", "NAME", "DESCR"], [
                        (AMENDMENT_SPEC_N["REFIDELIZACAO"], "REFIDELIZACAO", "AD-REFID", "Refidelização (oferta de retenção)",
                         "Aditamento que aceita uma oferta de retenção: novo período de fidelização de 24 meses com desconto"),
                        (AMENDMENT_SPEC_N["RENOVACAO_CONTRATUAL"], "RENOVACAO_CONTRATUAL", "AD-RENOV-EMP",
                         "Renovação do contrato (empresas e entidades públicas)",
                         "Aditamento assinado pelo representante da empresa ou da entidade pública com a renovação negociada pelo gestor "
                         "de conta ou adjudicada em procedimento de contratação pública: novo período de fidelização de 24 meses com desconto")]),
                    sid("AGREEMENT_SPEC", "v.N"),
                    {"STATUS": "'Ativo'", "VALID_FOR_START_DATE_TIME": first_term, "ROOT_ENTITY.ID": "v.CODE", "ROOT_ENTITY.NAME": "v.NAME",
                     "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
                    label="amendment agreement specifications (renewals of the minimum term)"))
    s.append(Entity("WORK_CONTRACT_SPECIFICATION", vals(["N", "NAME"], WORK_CONTRACT_SPECS), sid("AGREEMENT_SPEC", "v.N"),
                    {"STATUS": "'Ativo'", "VALID_FOR_START_DATE_TIME": "'2009-02-17'::TIMESTAMP_NTZ",  # Código do Trabalho in force
                     "ROOT_ENTITY.ID": "'CTR-TRAB-' || v.N", "ROOT_ENTITY.NAME": "v.NAME",
                     "ROOT_ENTITY.DESCRIPTION": "v.NAME || ' (Código do Trabalho, Lei 7/2009)'"},
                    label="work contract specifications of SnowTelco's staff"))
    letters = f"(SELECT MIN(SENT_DATE) FROM {W}.W_PRICE_LETTER WHERE LETTER_K = v.K - 4)::TIMESTAMP_NTZ"
    s.append(Entity("DOCUMENT_SPECIFICATION", vals(["K", "CODE", "NAME", "DESCR"], DOCUMENT_SPECS), sid("CL_SPEC", "100 + v.K"),
                    {"STATUS": "'Ativo'", "VALID_FOR_START_DATE_TIME": f"IFF(v.K IN (5, 6), {letters}, '2005-01-01'::TIMESTAMP_NTZ)",
                     "ROOT_ENTITY.ID": "v.CODE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
                    label="document specifications (contracts, invoices, letters, notices)"))
    s.append(Entity("COST_SPECIFICATION", "(SELECT 1 AS N) x", sid("CL_SPEC", "1"),
                    {"STATUS": "'Ativo'", "VALID_FOR_START_DATE_TIME": f"(SELECT START_DATE FROM {W}.W_PARAM)::TIMESTAMP_NTZ",
                     "ROOT_ENTITY.ID": "'CS-ENERGIA-SITE'", "ROOT_ENTITY.NAME": "'Custo mensal de energia dos sites rádio'",
                     "ROOT_ENTITY.DESCRIPTION": "'Eletricidade da rede e gasóleo dos geradores de cada site, por mês (energy.py)'"},
                    label="site energy cost specification"))
    # The SLA clause specifications apply to the SLA item specification (performance.py).
    s.append(Link("AGREEMENT_TERM_OR_CONDITION_SPECIFICATION_CAN_BE_USED_FOR_AGREEMENT_ITEM_SPECIFICATION",
                  vals(["K"], [(k,) for k, _ in TERMS]),
                  {"AGREEMENT_ITEM_SPECIFICATION_ID": sid("SLA_ITEM_SPEC", "1"), "AGREEMENT_TERM_OR_CONDITION_SPECIFICATION_ID": sid("SLA_TERM_SPEC", "v.K")},
                  label="SLA clause specification -> SLA item specification"))
    # Night work (25% over the hourly base), holiday and Christmas subsidies (one month's base) are
    # computed from the base pay (care.py PAY_COMPONENTS), for agents (1) and supervisors (2).
    s.append(Link("PAY_COMPONENT_SPECIFICATION_BAESD_ON", "(SELECT column1 AS SPEC_N, column2 AS K FROM VALUES (1, 2), (1, 4), (1, 5), (2, 2), (2, 4), (2, 5)) v",
                  {"PAY_COMPONENT_SPECIFICATION_ID": sid("CC_PAY_COMPONENT_SPEC", "v.SPEC_N * 10 + v.K"),
                   "RELATED_PAY_COMPONENT_SPECIFICATION_ID": sid("CC_PAY_COMPONENT_SPEC", "v.SPEC_N * 10 + 1")},
                  label="pay component -> the base pay it is computed from"))
    # Measurement jobs (network_links.py) and the indicator groups they collect: the SLA job the
    # availability, restore and credit groups (performance.py 1-3), the OLT job group 11.
    s.append(Link("MEASUREMENT_JOB_SPECIFICES_INDICATOR_GROUP", "(SELECT column1 AS G, column2 AS J FROM VALUES (1, 1), (2, 1), (3, 1), (11, 2)) v",
                  {"PERFORMANCE_INDICATOR_GROUP_SPECIFICATION_ID": sid("PERF_INDICATOR_GROUP_SPEC", "v.G"), "MEASUREMENT_JOB_ID": sid("NL_PM", "v.J")},
                  label="measurement job -> indicator group specifications"))
    # Pricing policies (policy.py) that govern offerings: early-termination charge and exemption on
    # the minimum-term plans, the 24 h outage credit on every billed plan, the EU surcharges on the
    # mobile plans, the extra data pack on the capped mobile plans.
    from .rating import ALLOWANCE_SPECS
    capped = ", ".join(q(c) for _, c, _, _ in ALLOWANCE_SPECS)
    mobile = f"(SELECT COMPONENT FROM {W}.L_COMPONENT_N WHERE LINE_TYPE = 'MOBILE')"
    governed = f"""(SELECT DISTINCT o.OFFER_N, r.RULE_ID FROM {W}.L_OFFER o, LATERAL FLATTEN(INPUT => SPLIT(o.COMPONENTS, '|')) f,
 (SELECT {sid('POL_RULE', '21')} AS RULE_ID, 'TERM' AS K UNION ALL SELECT {sid('POL_RULE', '22')}, 'TERM'
       UNION ALL SELECT {sid('POL_RULE', '23')}, 'BILLED' UNION ALL SELECT {sid('POL_RULE', '18')}, 'MOBILE'
       UNION ALL SELECT {sid('POL_RULE', '20')}, 'MOBILE' UNION ALL SELECT {sid('CHARGING_RULE', '3')}, 'CAPPED') r
 WHERE (r.K = 'TERM' AND o.LOYALTY_MONTHS > 0) OR (r.K = 'BILLED' AND o.OFFER_TYPE <> 'MOBILE_PREPAID')
   OR (r.K = 'MOBILE' AND f.VALUE::VARCHAR IN {mobile}) OR (r.K = 'CAPPED' AND f.VALUE::VARCHAR IN ({capped}))) g"""
    s.append(Link("PRODUCT_OFFERING_PRICE_GOVERNED_BY", governed,
                  {"POLICY_SET_ID": "g.RULE_ID", "PRODUCT_OFFERING_ID": sid("OFFER_SPEC", "g.OFFER_N")},
                  label="offering -> pricing policy rules"))
    # Price actions and rule results (re-typed in policy.py): the extra data pack is billed at its
    # price (rule 15), the EU surcharges at the wholesale cap of the year (rules 18 and 20).
    prices = f"""(SELECT 2001 AS P, 152 AS ACT, 1552 AS VAL
 UNION ALL SELECT 3000 + TARIFF_N, 152, 1552 FROM {W}.W_USAGE_TARIFF WHERE RATE_CODE = 'PACOTE_DADOS_5GB'
 UNION ALL SELECT 3000 + t.TARIFF_N, a.ACT, a.VAL FROM {W}.W_USAGE_TARIFF t CROSS JOIN (SELECT 181 AS ACT, 1851 AS VAL UNION ALL SELECT 201, 2051) a
 WHERE t.RATE_CODE = 'SOBRETAXA_DADOS_UE') p"""
    s.append(Link("PROD_OFFER_PRICE_ACTION_RESULTS_IN_PROD_OFFER_PRICE", prices,
                  {"PROD_OFFER_PRICE_ACTION_ID": sid("POL_ACTION", "p.ACT"), "PRODUCT_OFFERING_PRICE_ID": sid("OFFER_PRICE", "p.P")},
                  label="price action -> the price it bills"))
    s.append(Link("PROD_OFFER_PRICE_RULE_SATISFACTION_RESULTS_IN_PROD_OFFER_PRICE", prices,
                  {"PROD_OFFER_PRICE_POLICY_VALUE_ID": sid("POL_VALUE", "p.VAL"), "PRODUCT_OFFERING_PRICE_ID": sid("OFFER_PRICE", "p.P")},
                  label="price value -> the price it results in"))
    return s
