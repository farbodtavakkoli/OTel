"""Catalog: segments, channels, product and offering specifications, prices,
usage/service/resource specifications and other reference classes."""
from __future__ import annotations

from sidload import Entity, Link

from .catalog_links import ext, segment_spec
from .ids import W, q, sid

COMPONENTS = [
    # component, name, line type, download Mbps, data GB, TV channels
    ("FIBRE_200", "Internet Fibra 200 Mb", "BROADBAND", 200, None, None),
    ("FIBRE_500", "Internet Fibra 500 Mb", "BROADBAND", 500, None, None),
    ("FIBRE_1000", "Internet Fibra 1 Gb", "BROADBAND", 1000, None, None),
    ("DSL_30", "Internet ADSL 30 Mb", "BROADBAND", 30, None, None),
    ("TV_140", "Televisão 140 canais", "TV", None, None, 140),
    ("TV_180", "Televisão 180 canais", "TV", None, None, 180),
    ("TV_SAT_100", "Televisão por satélite 100 canais", "TV", None, None, 100),
    ("TV_SPORTS", "Pacote Desporto Premium", "TV_PACK", None, None, 12),
    ("TV_MOVIES", "Pacote Cinema & Séries", "TV_PACK", None, None, 8),
    ("STREAMING", "Plataforma de streaming incluída", "OTT", None, None, None),
    ("VOICE_FIXED", "Telefone fixo com chamadas ilimitadas", "FIXED_VOICE", None, None, None),
    ("MOBILE_10GB", "Tarifário móvel 10 GB", "MOBILE", None, 10, None),
    ("MOBILE_20GB", "Tarifário móvel 20 GB", "MOBILE", None, 20, None),
    ("MOBILE_30GB", "Tarifário móvel 30 GB", "MOBILE", None, 30, None),
    ("MOBILE_50GB", "Tarifário móvel 50 GB", "MOBILE", None, 50, None),
    ("MOBILE_UNL", "Tarifário móvel dados ilimitados", "MOBILE", None, None, None),
    ("MOBILE_POOL", "Cartão de plafond partilhado (empresas)", "MOBILE", None, None, None),
    ("MOBILE_PREPAID", "Cartão pré-pago", "MOBILE", None, None, None),
    ("M2M_1GB", "Cartão IoT/M2M 1 GB", "MOBILE", None, 1, None),
]

SEGMENTS = [  # n, code, name, category, sub-category
    (1, "RES_BUNDLE", "Residencial - pacotes fixos", "Residencial", "Pacotes convergentes"),
    (2, "RES_MOBILE", "Residencial - móvel pós-pago", "Residencial", "Móvel pós-pago"),
    (3, "RES_PREPAID", "Residencial - pré-pago", "Residencial", "Pré-pago"),
    (4, "SOHO", "Empresários em nome individual e micro empresas", "Empresarial", "SOHO"),
    (5, "SME", "Pequenas e médias empresas", "Empresarial", "PME"),
    (6, "CORP", "Grandes empresas", "Empresarial", "Grandes contas"),
    (7, "PUB", "Setor público", "Empresarial", "Administração pública"),
]

PRODUCT_CHARS = [  # n, name, value type, description
    (1, "Número de telefone", "string", "MSISDN ou número geográfico associado ao produto"),
    (2, "Velocidade de download (Mbps)", "integer", "Velocidade máxima contratada"),
    (3, "Plafond de dados (GB)", "integer", "Dados móveis incluídos por mês; vazio = ilimitado"),
    (4, "Número de canais", "integer", "Canais de televisão incluídos"),
    (5, "Fim do período de fidelização", "date", "Data de fim do período de fidelização"),
    (6, "Tecnologia de acesso", "string", "FTTH, ADSL, satélite, rádio 4G/5G"),
]
# The values products carry for the enumerable characteristics (products.py writes them as text):
# the components' speeds, data allowances (a mobile line with none is 'Ilimitado') and channels,
# and the access technology of each kind of line. Value j of characteristic k is
# PRODUCT_SPEC_CHARACTERISTIC_VALUE SYN_ID(154, k * 100 + j) (data release V5, catalog_links.py).
PRODUCT_CHAR_VALUES = {
    2: [str(v) for v in sorted({c[3] for c in COMPONENTS if c[3] is not None})],
    3: [str(v) for v in sorted({c[4] for c in COMPONENTS if c[4] is not None})] + ["Ilimitado"],
    4: [str(v) for v in sorted({c[5] for c in COMPONENTS if c[5] is not None})],
    6: ["FTTH (GPON)", "ADSL2+", "IPTV", "Satélite (DTH)"],
}
PRODUCT_CHAR_UNITS = {2: "Mbps", 3: "GB", 4: "canais", 6: None}


def product_char_value_n(k: str, v: str) -> str:
    """Local number of the specification value a product characteristic value (k, text v) takes;
    NULL for the free characteristics (phone number, end of the minimum term)."""
    whens = " ".join(f"WHEN {k} = {ck} AND {v} = {q(val)} THEN {ck * 100 + j}"
                     for ck, vals_ in PRODUCT_CHAR_VALUES.items() for j, val in enumerate(vals_, 1))
    return f"CASE {whens} END"


USAGE_SPECS = [  # n, name, line type, granularity
    (1, "Consumo mensal - serviço móvel", "MOBILE", "MONTH"),
    (2, "Consumo mensal - internet fixa", "BROADBAND", "MONTH"),
    (3, "Consumo mensal - voz fixa", "FIXED_VOICE", "MONTH"),
    (4, "Consumo diário - serviço móvel", "MOBILE", "DAY"),
    (5, "Consumo diário - internet fixa", "BROADBAND", "DAY"),
    (6, "Consumo diário - voz fixa", "FIXED_VOICE", "DAY"),
    (7, "Chamada de voz", "MOBILE", "VOZ"),
    (8, "Mensagem SMS", "MOBILE", "SMS"),
    (9, "Sessão de dados", "MOBILE", "DADOS"),
    (10, "Tráfego de visitantes em roaming por site", "NETWORK", "ROAMING_IN"),
]

USAGE_CHARS = [  # n, name, value type
    (1, "Dados (MB)", "decimal"), (2, "Voz (minutos)", "decimal"), (3, "SMS (n.º)", "integer"),
    (4, "Quota de tráfego 5G", "decimal"), (5, "País de roaming", "string"), (6, "Horas sem serviço", "decimal"),
    (7, "Duração (segundos)", "integer"), (8, "Número do outro interveniente", "string"), (9, "Tipo de destino", "string"),
    (10, "Célula", "string"), (11, "Tecnologia rádio", "string"), (12, "Volume (MB)", "decimal"),
    (13, "Tipo de evento", "string"), (14, "Site", "string"), (15, "País de origem dos visitantes", "string"),
    (16, "Visitantes (n.º)", "integer"), (17, "Zona de roaming", "string"), (18, "Voz recebida (minutos)", "decimal"),
    (19, "Valor (EUR, sem IVA)", "decimal"),
]

CFS_SPECS = [  # n, line type, name
    (1, "MOBILE", "Serviço móvel (voz, SMS e dados)"), (2, "BROADBAND", "Acesso à internet fixa"),
    (3, "TV", "Serviço de televisão"), (4, "FIXED_VOICE", "Serviço de voz fixa"),
    (5, "TV_PACK", "Pacote de canais premium"), (6, "OTT", "Serviço de streaming"),
]
RFS_SPECS = [  # n, name
    (1, "Acesso rádio LTE/NR"), (2, "Acesso GPON (FTTH)"), (3, "Acesso ADSL"), (4, "IPTV multicast"),
    (5, "Difusão por satélite (DTH)"), (6, "Voz sobre IP (IMS)"), (7, "Entitlement de conteúdos"),
]
RESOURCE_SPECS = [  # n, kind, name, device type
    (1, "PHYSICAL", "Cartão SIM (USIM 5G)", "SIM"), (2, "PHYSICAL", "Telemóvel", "HANDSET"),
    (3, "PHYSICAL", "Router ONT GPON", "ONT_ROUTER"), (4, "PHYSICAL", "Router ADSL", "ROUTER_DSL"),
    (5, "PHYSICAL", "Box de televisão", "TV_BOX"), (6, "PHYSICAL", "Célula LTE (eNodeB)", "CELL_4G"),
    (7, "PHYSICAL", "Célula NR (gNodeB)", "CELL_5G"), (8, "PHYSICAL", "OLT GPON", "OLT"),
    (11, "NUMBER", "Número móvel", "MOBILE"), (12, "NUMBER", "Número fixo geográfico", "FIXED_VOICE"),
    (13, "NUMBER", "Número M2M", "M2M"),
]
CHANNELS = [(1, "LOJA", "Loja SnowTelco"), (2, "ONLINE", "Loja online e app"), (3, "TELEVENDAS", "Televendas"),
            (4, "AGENTE", "Agentes e revendedores"), (5, "EMPRESAS", "Gestor de conta empresarial"), (6, "PORTA", "Venda porta-a-porta")]
KNOWN_PROBLEMS = [(1, "Avaria técnica"), (2, "Cobertura de rede"), (3, "Falha de serviço (apagão)"), (4, "Equipamento"),
                  (5, "Fraude: SIM swap"), (6, "Fraude: tráfego IRSF"), (7, "Fraude: subscrição com identidade usurpada"),
                  (8, "Falha de serviço (intempérie)"), (9, "Falha de serviço (incêndio)"),
                  # Written complaints, by ANACOM's complaint subjects (assuntos reclamados).
                  (10, "Reclamação: faturação"), (11, "Reclamação: avarias"), (12, "Reclamação: contratação"),
                  (13, "Reclamação: assistência técnica"), (14, "Reclamação: cessação do contrato"),
                  (15, "Reclamação: portabilidade"), (16, "Reclamação: atendimento")]
# Business interaction types (n, name, description).
BI_TYPES = [(1, "Avaria reportada", "Avaria ou falha de serviço comunicada pelo cliente (trouble report)"),
            (2, "Problema do cliente", "Problema que afeta a experiência do cliente, aberto a partir de uma avaria reportada"),
            (3, "Reclamação escrita", "Reclamação no Livro de Reclamações (eletrónico ou em papel) ou no serviço de reclamações da ANACOM"),
            (4, "Pedido de informação sobre fatura", "Pedido de esclarecimento do cliente sobre uma fatura ou um valor cobrado"),
            (5, "Contestação de fatura", "Contestação de valores faturados apresentada por telefone, app, chat ou loja"),
            (6, "Contestação de fatura por escrito", "Contestação de valores faturados apresentada por escrito (e-mail ou Livro de Reclamações)"),
            (7, "Pedido de cessação de contrato", "Pedido do cliente para terminar o contrato"),
            (8, "Comunicação ao cliente", "Aviso enviado ao cliente (alteração de preços e condições)"),
            (9, "Proposta comercial", "Proposta de preço enviada a um cliente ou potencial cliente empresarial (cotação)"),
            (10, "Envio de fatura", "Fatura eletrónica enviada ao cliente: por e-mail, na área de cliente e na app Snow, "
                                    "ou em formato estruturado CIUS-PT pela rede de faturação eletrónica pública"),
            (11, "Aviso de trabalhos programados", "Aviso prévio ao cliente de uma interrupção programada da rede (trabalhos noturnos "
                                                   "na rede de fibra), por SMS ou e-mail"),
            (12, "Alerta de roaming", "SMS ao cliente em roaming na UE/EEE: limite de utilização razoável atingido ou aviso de roaming "
                                      "permanente (Regulamento (UE) 2022/612 e Regulamento de Execução (UE) 2016/2286)")]
# Payment method specifications (n, code as in W_CUSTOMER.PAYMENT_METHOD / top-up channel, name, description).
PM_SPECS = [(1, "DEBITO_DIRETO", "Débito Direto SEPA", "Cobrança por débito direto SEPA Core com autorização de débito (ADD)"),
            (2, "MULTIBANCO", "Referência Multibanco", "Pagamento por referência Multibanco (rede SIBS)"),
            (3, "MBWAY", "MB WAY", "Pagamento por MB WAY"),
            (4, "CARTAO", "Cartão bancário", "Pagamento recorrente com cartão Visa ou Mastercard"),
            (5, "TRANSFERENCIA", "Transferência bancária", "Transferência bancária (IBAN)"),
            (6, "SALDO", "Saldo pré-pago", "Consumos debitados no saldo do cartão pré-pago"),
            (7, "PAYSHOP", "Payshop", "Pagamento em agentes Payshop (CTT)"),
            (8, "PONTOS", "Pontos Snow", "Pagamento com pontos do programa de fidelização")]
CONTACT_MEDIUM_SPECS = [(1, "CM-EMAIL", "Endereço de e-mail"), (2, "CM-TELEFONE", "Número de telefone"), (3, "CM-POSTAL", "Morada postal")]


def pm_spec_k(code: str) -> str:
    """Payment method specification number for a payment method code (SQL expression)."""
    return "CASE " + code + " " + " ".join(f"WHEN '{c}' THEN {n}" for n, c, _, _ in PM_SPECS) + " END"


def vals(columns: list[str], rows: list[tuple]) -> str:
    """Inline VALUES source: (VALUES ...) AS v(col, ...)."""
    def lit(x):
        if x is None:
            return "NULL"
        if isinstance(x, bool):
            return "TRUE" if x else "FALSE"
        if isinstance(x, (int, float)):
            return repr(x)
        return q(str(x))
    body = ",\n    ".join("(" + ", ".join(lit(x) for x in r) + ")" for r in rows)
    return f"(VALUES\n    {body}) AS v({', '.join(columns)})"


PRELUDE = f"""
-- Load-time keys for catalog rows (stable numbering from the catalog CSVs).
CREATE OR REPLACE TABLE {W}.L_COMPONENT AS
SELECT * FROM {vals(["COMPONENT", "NAME", "LINE_TYPE", "DOWNLOAD_MBPS", "DATA_GB", "TV_CHANNELS"], COMPONENTS)};
CREATE OR REPLACE TABLE {W}.L_COMPONENT_N AS
SELECT ROW_NUMBER() OVER (ORDER BY COMPONENT) AS COMP_N, * FROM {W}.L_COMPONENT;
CREATE OR REPLACE TABLE {W}.L_OFFER AS
SELECT ROW_NUMBER() OVER (ORDER BY OFFER_CODE) AS OFFER_N, o.*, ARRAY_SIZE(SPLIT(o.COMPONENTS, '|')) AS N_COMPONENTS,
       ARRAY_SIZE(SPLIT(o.COMPONENTS, '|')) > 1 AS IS_BUNDLE
FROM {W}.CAT_OFFER o;
CREATE OR REPLACE TABLE {W}.L_PRICE AS
SELECT ROW_NUMBER() OVER (ORDER BY p.OFFER_CODE, p.VALID_FROM) AS PRICE_N, p.*, o.OFFER_N
FROM {W}.CAT_PRICE p JOIN {W}.L_OFFER o USING (OFFER_CODE);
CREATE OR REPLACE TABLE {W}.L_SEGMENT AS
SELECT * FROM {vals(["SEG_N", "CUST_TYPE", "NAME", "CATEGORY", "SUB_CATEGORY"], SEGMENTS)};
CREATE OR REPLACE TABLE {W}.L_USAGE_SPEC AS
SELECT * FROM {vals(["SPEC_N", "NAME", "LINE_TYPE", "GRAIN"], USAGE_SPECS)};
CREATE OR REPLACE TABLE {W}.L_CFS_SPEC AS
SELECT * FROM {vals(["SPEC_N", "LINE_TYPE", "NAME"], CFS_SPECS)};
CREATE OR REPLACE TABLE {W}.L_RESOURCE_SPEC AS
SELECT * FROM {vals(["SPEC_N", "KIND", "NAME", "DEVICE_TYPE"], RESOURCE_SPECS)};
CREATE OR REPLACE TABLE {W}.L_VAT AS
SELECT ROW_NUMBER() OVER (ORDER BY REGION_TYPE) AS TAX_N, REGION_TYPE, VAT_RATE
FROM (SELECT DISTINCT REGION_TYPE, VAT_RATE FROM {W}.W_MUNI);
"""

PROVIDER_NIPC = "509876543"  # synthetic NIPC (valid check digit computed at load)

# Line types whose services generate usage: their component, line product and customer-facing
# service are network product / network service (specifications) (data release V5).
NETWORK_LINE_TYPES = "('MOBILE', 'BROADBAND', 'FIXED_VOICE')"
# The characteristics each component carries (k: PRODUCT_CHARS), as products.py fills them.
COMPONENT_CHARS = f"""{W}.L_COMPONENT_N c JOIN (SELECT 1 AS N UNION ALL SELECT 2 UNION ALL SELECT 3 UNION ALL SELECT 4 UNION ALL SELECT 6) k
            ON (k.N = 1 AND c.LINE_TYPE IN ('MOBILE', 'FIXED_VOICE')) OR (k.N = 2 AND c.LINE_TYPE = 'BROADBAND')
            OR (k.N = 3 AND c.LINE_TYPE = 'MOBILE') OR (k.N = 4 AND c.LINE_TYPE IN ('TV', 'TV_PACK'))
            OR (k.N = 6 AND c.LINE_TYPE IN ('BROADBAND', 'TV'))"""


def specs() -> list:
    s: list = [PRELUDE]
    # --- market segments and customer-role specifications --------------------------
    # Each segment stands alone (none is composed of others) and is specified by its own segment
    # (party profile) specification (catalog_links.py).
    s.append(Entity(
        "ATOMIC_MARKET_SEGMENT", f"{W}.L_SEGMENT g", sid("MARKET_SEGMENT", "g.SEG_N"),
        {"CATEGORY": "g.CATEGORY", "SUB_CATEGORY": "g.SUB_CATEGORY",
         "PARTY_PROFILE.NAME": "g.NAME", "PARTY_PROFILE.ID": "g.CUST_TYPE", "PARTY_PROFILE.DESCRIPTION": "g.NAME",
         "DATE_CREATED": "'2005-01-01'::TIMESTAMP_NTZ", "SEGMENT.ID": "g.CUST_TYPE",
         "SEGMENT.VALID_FOR_START_DATE_TIME": "'2005-01-01'::TIMESTAMP_NTZ",
         "PARTY_PROFILE_SPEC_ID": segment_spec(10, "g.SEG_N"), "SEGMENT_SPECIFICATION_ID": segment_spec(10, "g.SEG_N"),
         "ENTITY_SPECIFICATION_ID": segment_spec(10, "g.SEG_N"),
         "ROOT_ENTITY.ID": "'SEG-' || g.CUST_TYPE", "ROOT_ENTITY.NAME": "g.NAME"},
        label="market segments"))
    s.append(Entity(
        "PARTY_ROLE_SPECIFICATION", f"{W}.L_SEGMENT g", sid("PARTY_ROLE_SPEC", "g.SEG_N"),
        {"STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "'2005-01-01'::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'CLI-' || g.CUST_TYPE", "ROOT_ENTITY.NAME": "'Cliente ' || g.NAME",
         "ROOT_ENTITY.DESCRIPTION": "'Perfil de cliente: ' || g.SUB_CATEGORY"},
        label="customer role specifications (one per segment)"))
    s.append(Entity(
        "PARTY_ROLE_SPECIFICATION", "(SELECT 1 AS N) x", sid("PARTY_ROLE_SPEC", "100"),
        {"STATUS": "'Ativo'", "ROOT_ENTITY.ID": "'INTERLOCUTOR'", "ROOT_ENTITY.NAME": "'Interlocutor da empresa'",
         "ROOT_ENTITY.DESCRIPTION": "'Pessoa de contacto de um cliente empresarial'"},
        label="contact-person role specification"))
    s.append(Link("SALES_CHANNEL", vals(["N", "CODE", "NAME"], CHANNELS),
                  {"SALES_CHANNEL_ID": sid("SALES_CHANNEL", "v.N"), "ID": "v.CODE", "NAME": "v.NAME"},
                  label="sales channels"))

    # --- product specifications: one per line component, one per sellable offer ------
    # A component whose lines realise a service that generates usage (mobile, fixed broadband,
    # fixed voice) is a network product specification, tied to that service's specification.
    comp = {"BRAND": "'SnowTelco'", "STATUS": "'Ativo'",
            "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "'2008-01-01'::TIMESTAMP_NTZ",
            "ROOT_ENTITY.ID": "c.COMPONENT", "ROOT_ENTITY.NAME": "c.NAME", "ROOT_ENTITY.DESCRIPTION": "'Componente: ' || c.LINE_TYPE"}
    s.append(Entity(
        "NETWORK_PRODUCT_SPEC", f"{W}.L_COMPONENT_N c JOIN {W}.L_CFS_SPEC cf ON cf.LINE_TYPE = c.LINE_TYPE", sid("PRODUCT_SPEC", "c.COMP_N"),
        dict(comp, IS_USAGE_MONITORING="c.LINE_TYPE = 'MOBILE'", NETWORK_SERVICE_SPEC_ID=sid("CFS_SPEC", "cf.SPEC_N")),
        where=f"c.LINE_TYPE IN {NETWORK_LINE_TYPES}", label="component product specifications (network products)"))
    s.append(Entity(
        "ATOMIC_PRODUCT_SPECIFICATION", f"{W}.L_COMPONENT_N c", sid("PRODUCT_SPEC", "c.COMP_N"), comp,
        where=f"c.LINE_TYPE NOT IN {NETWORK_LINE_TYPES}", label="component product specifications (TV, packs, streaming)"))
    for leaf, bundle in (("ATOMIC_PRODUCT_SPECIFICATION", False), ("COMPOSITE_PRODUCT_SPECIFICATION", True)):
        s.append(Entity(
            leaf, f"{W}.L_OFFER o", sid("PRODUCT_SPEC", "100 + o.OFFER_N"),
            {"BRAND": "o.BRAND", "STATUS": "IFF(o.WITHDRAW_DATE IS NULL, 'Ativo', 'Descontinuado')",
             "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "o.LAUNCH_DATE::TIMESTAMP_NTZ",
             "ENTITY_SPECIFICATION.VALID_FOR_END_DATE_TIME": "o.WITHDRAW_DATE::TIMESTAMP_NTZ",
             "ROOT_ENTITY.ID": "'PS-' || o.OFFER_CODE", "ROOT_ENTITY.NAME": "o.NAME", "ROOT_ENTITY.DESCRIPTION": "o.DESCRIPTION"},
            where=("" if bundle else "NOT ") + "o.IS_BUNDLE", label=f"offer product specifications ({'bundles' if bundle else 'single'})"))
    s.append(Entity(
        "PRODUCT_SPEC_CHARACTERISTIC", vals(["N", "NAME", "VALUE_TYPE", "DESCR"], PRODUCT_CHARS), sid("PRODUCT_SPEC_CHAR", "v.N"),
        {"NAME": "v.NAME", "VALUE_TYPE": "v.VALUE_TYPE", "DESCRIPTION": "v.DESCR", "ID": "'CAR-P' || v.N",
         "MIN_CARDINALITY": "0", "MAX_CARDINALITY": "1", "EXTENSIBLE": "FALSE",
         "VALID_FOR_START_DATE_TIME": "'2008-01-01'::TIMESTAMP_NTZ"},
        label="product characteristic specifications"))
    s.append(Link(
        "PRODUCT_SPECIFICATION_FURTHER_DEFINED_BY_PRODUCT_SPEC_CHARACTERISTIC", COMPONENT_CHARS,
        {"PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", "c.COMP_N"), "PRODUCT_SPEC_CHARACTERISTIC_ID": sid("PRODUCT_SPEC_CHAR", "k.N")},
        label="characteristics per component"))

    # --- product offerings ------------------------------------------------------------
    common_offer = {
        "IS_PROMOTION": "FALSE", "STATUS": "IFF(o.WITHDRAW_DATE IS NULL, 'Ativo', 'Descontinuado')",
        "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "o.LAUNCH_DATE::TIMESTAMP_NTZ",
        "ENTITY_SPECIFICATION.VALID_FOR_END_DATE_TIME": "o.WITHDRAW_DATE::TIMESTAMP_NTZ",
        "ROOT_ENTITY.ID": "o.OFFER_CODE", "ROOT_ENTITY.NAME": "o.NAME",
        "ROOT_ENTITY.DESCRIPTION": "o.BRAND || ' | ' || o.SEGMENT || ' | ' || o.OFFER_TYPE || ' | ' || o.DESCRIPTION",
        "PARTY_ROLE_ID": sid("SERVICE_PROVIDER", "1"),
    }
    s.append(Entity(
        "ATOMIC_PRODUCT_OFFERING_SPECIFICATION", f"{W}.L_OFFER o", sid("OFFER_SPEC", "o.OFFER_N"),
        dict(common_offer, PRODUCT_SPECIFICATION2_ID=sid("PRODUCT_SPEC", "100 + o.OFFER_N"), IS_SELLABLE_STAND_ALONE="o.OFFER_TYPE <> 'ADDON'"),
        where="NOT o.IS_BUNDLE", label="single product offerings"))
    s.append(Entity(
        "COMPOSITE_PRODUCT_OFFERING_SPECIFICATION", f"{W}.L_OFFER o", sid("OFFER_SPEC", "o.OFFER_N"),
        dict(common_offer, IS_SELLABLE_STAND_ALONE="TRUE", OFFER_LOWER_LIMIT="o.N_COMPONENTS", OFFER_UPPER_LIMIT="o.N_COMPONENTS + 3"),
        where="o.IS_BUNDLE", label="bundled product offerings"))
    # Bundle components are offered through component offerings that cannot be bought alone.
    s.append(Entity(
        "ATOMIC_PRODUCT_OFFERING_SPECIFICATION", f"{W}.L_COMPONENT_N c", sid("OFFER_SPEC", "500 + c.COMP_N"),
        {"PRODUCT_SPECIFICATION2_ID": sid("PRODUCT_SPEC", "c.COMP_N"), "IS_SELLABLE_STAND_ALONE": "FALSE", "IS_PROMOTION": "FALSE",
         "STATUS": "'Ativo'", "PARTY_ROLE_ID": sid("SERVICE_PROVIDER", "1"),
         "ROOT_ENTITY.ID": "'CMP-' || c.COMPONENT", "ROOT_ENTITY.NAME": "c.NAME || ' (componente de pacote)'"},
        label="component offerings for bundles"))
    s.append(Link(
        "COMPOSITE_PRODUCT_OFFERING_SPECIFICATION_OPTION",
        f"{W}.L_OFFER o, TABLE(FLATTEN(SPLIT(o.COMPONENTS, '|'))) f JOIN {W}.L_COMPONENT_N c ON c.COMPONENT = f.VALUE::VARCHAR",
        {"COMPOSITE_PRODUCT_OFFERING_SPECIFICATION_OPTION_ID": sid("OFFER_OPTION", "o.OFFER_N * 100 + f.INDEX"),
         "COMPOSITE_PRODUCT_OFFERING_SPECIFICATION_ID": sid("OFFER_SPEC", "o.OFFER_N"),
         "PRODUCT_OFFERING_SPECIFICATION_ID": sid("OFFER_SPEC", "500 + c.COMP_N"),
         "DEFAULT_REL_OFFER_NUMBER": "IFF(c.LINE_TYPE = 'MOBILE', o.MOBILE_LINES, 1)",
         "NUMBER_REL_OFFER_LOWER_LIMIT": "1",
         "NUMBER_REL_OFFER_UPPER_LIMIT": "IFF(c.LINE_TYPE = 'MOBILE', GREATEST(o.MOBILE_LINES, 1) + 3, 1)"},
        where="o.IS_BUNDLE", label="bundle composition"))
    # Add-on packs and extra SIM cards are offered on top of bundles.
    s.append(Link(
        "PRODUCT_OFFERING_RELATIONSHIP",
        f"{W}.L_OFFER b JOIN {W}.L_OFFER a ON a.OFFER_TYPE = 'ADDON' AND b.IS_BUNDLE AND b.BRAND = 'SnowTelco' AND b.SEGMENT = 'RES' "
        "AND ((a.OFFER_CODE = 'SC_ADD_MOB' AND b.MOBILE_LINES > 0) OR (a.OFFER_CODE <> 'SC_ADD_MOB' AND b.TV_CHANNELS > 0))",
        {"PRODUCT_OFFERING_RELATIONSHIP_ID": sid("OFFER_RELATIONSHIP", "b.OFFER_N * 100 + a.OFFER_N"),
         "TYPE": "'Complemento'", "VALID_FOR_START_DATE_TIME": "a.LAUNCH_DATE::TIMESTAMP_NTZ",
         "PRODUCT_OFFERING_ID": sid("OFFER_SPEC", "b.OFFER_N"), "PRODUCT_OFFERING2_ID": sid("OFFER_SPEC", "a.OFFER_N")},
        label="add-on offerings"))

    # --- prices (net of VAT, monthly) ----------------------------------------------------
    s.append(Entity(
        "RECURRING_PROD_OFFER_PRICE_CHARGE", f"{W}.L_PRICE p JOIN {W}.L_OFFER o USING (OFFER_CODE)", sid("OFFER_PRICE", "p.PRICE_N"),
        {"PERIOD": "'Mensal'", "APPLICATION_DURATION": "IFF(o.LOYALTY_MONTHS > 0, o.LOYALTY_MONTHS || ' meses de fidelização', 'Sem fidelização')",
         "PRICE": "p.MONTHLY_NET_EUR", "PRICE_CURRENCY": "'EUR'",
         "DERIVATION_FORMULA": "'Preço sem IVA; PVP Continente ' || TO_VARCHAR(p.MONTHLY_GROSS_MAINLAND_EUR, '990.00') || ' EUR'",
         "NAME": "'Mensalidade ' || o.NAME", "DESCRIPTION": "p.NOTE", "ID": "'PR-' || o.OFFER_CODE || '-' || TO_VARCHAR(p.VALID_FROM, 'YYYYMMDD')",
         "VALID_FOR_START_DATE_TIME": "GREATEST(p.VALID_FROM, o.LAUNCH_DATE)::TIMESTAMP_NTZ",
         "VALID_FOR_END_DATE_TIME": "p.VALID_TO::TIMESTAMP_NTZ"},
        label="monthly prices (one row per price period)"))
    s.append(Link("PRODUCT_OFFERING_SPECIFICATION_VALUED_BY", f"{W}.L_PRICE p",
                  {"PRODUCT_OFFERING_PRICE_ID": sid("OFFER_PRICE", "p.PRICE_N"), "PRODUCT_OFFERING_ID": sid("OFFER_SPEC", "p.OFFER_N")},
                  label="offer -> price"))
    # An activation fee is the fee of the offering's 'Adicionar' action (orders.py's allowed actions).
    s.append(Entity(
        "CUSTOMER.FEE_PROD_OFFERING_PRICE", f"{W}.L_OFFER o", sid("OFFER_PRICE", "1000 + o.OFFER_N"),
        {"PRICE": "ROUND(30 / 1.23, 4)", "PRICE_CURRENCY": "'EUR'", "NAME": "'Taxa de ativação'",
         "DESCRIPTION": "'Cobrada na primeira fatura; isenta na marca Floco'", "ID": "'AT-' || o.OFFER_CODE",
         "VALID_FOR_START_DATE_TIME": "o.LAUNCH_DATE::TIMESTAMP_NTZ",
         "ALLOWED_PRODUCT_ACTION_ID": sid("ALLOWED_ACTION", "o.OFFER_N * 10 + 1")},
        where="o.BRAND = 'SnowTelco' AND o.OFFER_TYPE <> 'ADDON'", label="activation fees"))
    s.append(Link("PRODUCT_OFFERING_SPECIFICATION_VALUED_BY", f"{W}.L_OFFER o",
                  {"PRODUCT_OFFERING_PRICE_ID": sid("OFFER_PRICE", "1000 + o.OFFER_N"), "PRODUCT_OFFERING_ID": sid("OFFER_SPEC", "o.OFFER_N")},
                  where="o.BRAND = 'SnowTelco' AND o.OFFER_TYPE <> 'ADDON'", label="offer -> activation fee"))
    s.append(Entity(
        "SIMPLE_USAGE_PROD_OFFER_PRICE_CHARGE", "(SELECT 1 AS N) x", sid("OFFER_PRICE", "2000"),
        {"PRICE_CURRENCY": "'EUR'", "NAME": "'Roaming Zonas 2-4 (tarifário por zonas)'",
         "DESCRIPTION": "'Soma do uso tarifado por dia fora do roam like at home: chamadas, SMS e dados ao preço da zona do país, ou Passe Diário Mundo'",
         "ID": "'ROAM-ZONAS'", "VALID_FOR_START_DATE_TIME": "'2017-06-15'::TIMESTAMP_NTZ"},
        label="non-EU roaming charge (sum of the rated days, prices by zone in the rating module)"))
    s.append(Entity(
        "SIMPLE_USAGE_PROD_OFFER_PRICE_CHARGE", "(SELECT 1 AS N) x", sid("OFFER_PRICE", "2001"),
        {"PRICE": "4.63", "PRICE_CURRENCY": "'EUR'", "NAME": "'Pacote de dados adicional 5 GB'",
         "DESCRIPTION": "'5 GB extra até ao fim do ciclo, quando o plafond do tarifário se esgota (5,69 EUR com IVA)'", "ID": "'DADOS-EXTRA-5GB'",
         "VALID_FOR_START_DATE_TIME": "'2020-02-01'::TIMESTAMP_NTZ"},
        label="extra data pack price"))

    # --- usage, service and resource specifications ------------------------------------------
    s.append(Entity(
        "SERVICE_USAGE_SPECIFICATION", f"{W}.L_USAGE_SPEC u LEFT JOIN {W}.L_CFS_SPEC c ON c.LINE_TYPE = u.LINE_TYPE", sid("USAGE_SPEC", "u.SPEC_N"),
        {"SERVICE_SPECIFICATION_ID": sid("CFS_SPEC", "c.SPEC_N"), "STATUS": "'Ativo'",
         "ROOT_ENTITY.ID": "'US-' || u.SPEC_N", "ROOT_ENTITY.NAME": "u.NAME", "ROOT_ENTITY.DESCRIPTION": "u.GRAIN"},
        label="usage specifications"))
    s.append(Entity(
        "USAGE_SPEC_CHARACTERISTIC", vals(["N", "NAME", "VALUE_TYPE"], USAGE_CHARS), sid("USAGE_SPEC_CHAR", "v.N"),
        {"NAME": "v.NAME", "VALUE_TYPE": "v.VALUE_TYPE", "ID": "'CAR-U' || v.N", "MIN_CARDINALITY": "0", "MAX_CARDINALITY": "1"},
        label="usage characteristic specifications"))
    # Every customer-facing service specification stands alone (none is composite). Those whose
    # services generate usage are network service specifications; mobile usage is monitored
    # (allowances debited, speed reduced at the cap: rating.py).
    cfs = {"STATUS": "'Ativo'", "ROOT_ENTITY.ID": "'CFSS-' || c.LINE_TYPE", "ROOT_ENTITY.NAME": "c.NAME"}
    s.append(Entity(
        "NETWORK_SERVICE_SPEC", f"{W}.L_CFS_SPEC c", sid("CFS_SPEC", "c.SPEC_N"),
        dict(cfs, IS_USAGE_MONITORING="c.LINE_TYPE = 'MOBILE'"),
        where=f"c.LINE_TYPE IN {NETWORK_LINE_TYPES}", label="customer-facing service specifications (network services)"))
    s.append(Entity(
        "CUSTOMER_FACING_SERVICE_SPEC_ATOMIC", f"{W}.L_CFS_SPEC c", sid("CFS_SPEC", "c.SPEC_N"), cfs,
        where=f"c.LINE_TYPE NOT IN {NETWORK_LINE_TYPES}", label="customer-facing service specifications (TV, packs, streaming)"))
    s.append(Entity(
        "RESOURCE_FACING_SERVICE_SPEC", vals(["N", "NAME"], RFS_SPECS), sid("RFS_SPEC", "v.N"),
        {"STATUS": "'Ativo'", "ROOT_ENTITY.ID": "'RFSS-' || v.N", "ROOT_ENTITY.NAME": "v.NAME"},
        label="resource-facing service specifications"))
    # Customer equipment (SIM, handset, ONT, ADSL router, TV box) are physical devices; cells and
    # OLTs stay physical resources.
    for leaf, devices in (("PHYSICAL_DEVICE_SPECIFICATION", True), ("PHYSICAL_RESOURCE_SPEC", False)):
        s.append(Entity(
            leaf, f"{W}.L_RESOURCE_SPEC r", sid("RESOURCE_SPEC", "r.SPEC_N"),
            {"STATUS": "'Ativo'", "ROOT_ENTITY.ID": "'RS-' || r.DEVICE_TYPE", "ROOT_ENTITY.NAME": "r.NAME"},
            where="r.KIND = 'PHYSICAL' AND " + ("" if devices else "NOT ") + "r.DEVICE_TYPE IN ('SIM', 'HANDSET', 'ONT_ROUTER', 'ROUTER_DSL', 'TV_BOX')",
            label="physical resource specifications" + (" (customer devices)" if devices else "")))
    s.append(Entity(
        "RESOURCE_NUMBER_SPECIFICATION", f"{W}.L_RESOURCE_SPEC r", sid("RESOURCE_SPEC", "r.SPEC_N"),
        {"STATUS": "'Ativo'", "ROOT_ENTITY.ID": "'RS-NUM-' || r.DEVICE_TYPE", "ROOT_ENTITY.NAME": "r.NAME",
         "ROOT_ENTITY.DESCRIPTION": "'Plano Nacional de Numeração (ANACOM)'"},
        where="r.KIND = 'NUMBER'", label="number specifications"))

    # --- billing, collections, tax, banks ------------------------------------------------------
    s.append(Link(
        "PARTY_BILLING_CYCLE_SPECIFICATION", "(SELECT SEQ4() + 1 AS C FROM TABLE(GENERATOR(ROWCOUNT => 4))) x",
        {"PARTY_BILLING_CYCLE_SPECIFICATION_ID": sid("BILL_CYCLE_SPEC", "x.C"),
         "NAME": "'Ciclo ' || x.C || ' (dia ' || (1 + (x.C - 1) * 7) || ')'", "DESCRIPTION": "'Faturação mensal do período anterior'",
         "BILLING_DATE_SHIFT": "(x.C - 1) * 7", "CHARGE_DATE_OFFSET": "0", "CREDIT_DATE_OFFSET": "0",
         "MAILING_DATE_OFFSET": "2", "PAYMENT_DUE_DATE_OFFSET": "20", "VALID_FOR_START_DATE_TIME": "'2005-01-01'::TIMESTAMP_NTZ",
         # every cycle bills the previous month: accounts_links.py's monthly billing period
         "BILLING_PERIOD_ID": ext(195, "1000000000001")},
        label="billing cycle specifications"))
    s.append(Link(
        "DUNNING_SCENARIO", vals(["N", "NAME", "DEF"], [(1, "Particulares - lembrete, aviso e suspensão aos 60 dias", True),
                                                        (2, "Empresas - gestor de conta e suspensão aos 90 dias", False)]),
        {"DUNNING_SCENARIO_ID": sid("DUNNING_SCENARIO", "v.N"), "ID": "'DS-' || v.N", "NAME": "v.NAME", "IS_DEFAULT": "v.DEF"},
        label="dunning scenarios"))
    s.append(Link(
        "PAYMENT_METHOD_SPECIFICATION", vals(["N", "CODE", "NAME", "DESCR"], PM_SPECS),
        {"PAYMENT_METHOD_SPECIFICATION_ID": sid("PM_SPEC", "v.N"), "ID": "'PM-' || v.CODE", "NAME": "v.NAME", "DESCRIPTION": "v.DESCR",
         "VALID_FOR_START_DATE_TIME": "'2005-01-01'::TIMESTAMP_NTZ"},
        label="payment method specifications"))
    s.append(Entity(
        "CONTACT_MEDIUM_SPECIFICATION", vals(["N", "CODE", "NAME"], CONTACT_MEDIUM_SPECS), sid("CONTACT_MEDIUM_SPEC", "v.N"),
        {"STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "'2005-01-01'::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "v.CODE", "ROOT_ENTITY.NAME": "v.NAME"},
        label="contact medium specifications"))
    # Each VAT definition is a simple rate tax of its region, levied in that region's tax
    # jurisdiction (accounts_links.py: one per L_VAT row).
    s.append(Entity(
        "SIMPLE_RATE_TAX_DEFINITION", f"{W}.L_VAT t", sid("TAX_DEFINITION", "t.TAX_N"),
        {"RATE": "ROUND(t.VAT_RATE * 100)::INT || '%'", "TAX_JURISDICTION_ID": ext(194, "t.TAX_N"), "ID": "'IVA-' || UPPER(t.REGION_TYPE)",
         "NAME": "'IVA taxa normal ' || CASE t.REGION_TYPE WHEN 'mainland' THEN 'Continente' WHEN 'madeira' THEN 'Região Autónoma da Madeira' "
                 "ELSE 'Região Autónoma dos Açores' END || ' (' || ROUND(t.VAT_RATE * 100) || '%)'",
         "CATEGORY": "'IVA'", "TYPE": "'Percentagem'", "DEFINES_EXEMPTION": "FALSE",
         "VALID_FOR_START_DATE_TIME": "'2011-01-01'::TIMESTAMP_NTZ"},
        label="VAT definitions"))
    s.append(Link(
        "BANK", f"(SELECT ROW_NUMBER() OVER (ORDER BY BANK_CODE) AS N, * FROM {W}.REF_BANK) b",
        {"BANK_ID": sid("BANK", "b.N"), "BANK_CODE": "b.BANK_CODE", "BANK_CODE_TYPE": "'Código de instituição (Banco de Portugal)'",
         "BANK_NAME": "b.BANK_NAME"},
        label="banks"))
    s.append(Link("LANGUAGE", "(SELECT 1 AS N) x",
                  {"LANGUAGE_ID": sid("LANGUAGE", "1"), "ALPHABET_NAME": "'Latino'", "DIALECT_NAMES": "'Português europeu (pt-PT)'"},
                  label="language"))
    s.append(Link("ORGANIZATION_DECOMPOSITION_TYPE", vals(["N", "NAME"], [(1, "Departamento"), (2, "Centro de custo")]),
                  {"ORGANIZATION_DECOMPOSITION_TYPE_ID": sid("ORG_DECOMP_TYPE", "v.N"), "NAME": "v.NAME",
                   "DESCRIPTION": "'Estrutura interna de clientes empresariais'"},
                  label="organization decomposition types"))
    s.append(Entity(
        "LEGALY_BINDING_AGREEMENT_SPECIFICATION", vals(["N", "NAME"], [(1, "Contrato de adesão - particulares"), (2, "Contrato de prestação de serviços - empresas")]),
        sid("AGREEMENT_SPEC", "v.N"),
        {"STATUS": "'Ativo'", "ROOT_ENTITY.ID": "'CTR-' || v.N", "ROOT_ENTITY.NAME": "v.NAME"},
        label="agreement specifications"))
    s.append(Link("KNOWN_PROBLEM_DESCRIPTION", vals(["N", "NAME"], KNOWN_PROBLEMS),
                  {"KNOWN_PROBLEM_DESCRIPTION_ID": sid("KNOWN_PROBLEM", "v.N"), "NAME": "v.NAME", "DESCRIPTION": "v.NAME"},
                  label="known problem descriptions"))
    s.append(Link("BUSINESS_INTERACTION_TYPE", vals(["N", "NAME", "DESCR"], BI_TYPES),
                  {"BUSINESS_INTERACTION_TYPE_ID": sid("BI_TYPE", "v.N"), "NAME": "v.NAME", "DESCRIPTION": "v.DESCR"},
                  label="business interaction types"))
    # Shared payment channels used for prepaid top-ups.
    s.append(Entity("DIGITAL_WALLET_PM", "(SELECT 1 AS N) x", sid("SHARED_PAYMENT_METHOD", "1"),
                    {"NAME": "'MB WAY'", "ID": "'CANAL-MBWAY'", "DESCRIPTION": "'Carregamentos por MB WAY'",
                     "PAYMENT_METHOD_SPECIFICATION_ID": sid("PM_SPEC", pm_spec_k("'MBWAY'"))}, label="top-up channel MB WAY"))
    s.append(Entity("THIRD_PARTY_COLLECTION_PM", vals(["N", "CODE", "NAME"], [(2, "MULTIBANCO", "Multibanco"), (3, "PAYSHOP", "Payshop")]),
                    sid("SHARED_PAYMENT_METHOD", "v.N"),
                    {"NAME": "v.NAME", "ID": "'CANAL-' || v.CODE", "THIRD_PARTY_TYPE": "'Rede de pagamentos'",
                     "ACCOUNT_NAME_IN_THIRD_PARTY": "IFF(v.CODE = 'MULTIBANCO', 'SIBS', 'Payshop (CTT)')",
                     "PAYMENT_METHOD_SPECIFICATION_ID": sid("PM_SPEC", pm_spec_k("v.CODE"))},
                    label="top-up channels Multibanco and Payshop"))

    # --- SnowTelco itself: the service provider -------------------------------------------------
    s.append(Entity("ATOMIC_ORGANIZATION", "(SELECT 1 AS N) x", sid("PROVIDER_PARTY", "1"),
                    {"PARTY.ID": f"{W}.SYN_NIF('{PROVIDER_NIPC[:8]}')", "IS_LEGAL_ENTITY": "TRUE", "TYPE": "'Sociedade anónima'",
                     "PARTY.VALID_FOR_START_DATE_TIME": "'2004-06-01'::TIMESTAMP_NTZ"},
                    label="SnowTelco legal entity"))
    s.append(Entity("ORGANIZATION_NAME", "(SELECT 1 AS N) x", sid("PROVIDER_NAME", "1"),
                    {"TRADING_NAME": "'SnowTelco - Comunicações, S.A.'", "NAME_TYPE": "'Denominação social'",
                     "ORGANIZATION_ID": sid("PROVIDER_PARTY", "1"), "PARTY_ID": sid("PROVIDER_PARTY", "1"), "LANGUAGE_ID": sid("LANGUAGE", "1")},
                    label="SnowTelco name"))
    s.append(Entity("SERVICE_PROVIDER", "(SELECT 1 AS N) x", sid("SERVICE_PROVIDER", "1"),
                    {"PARTY_ID": sid("PROVIDER_PARTY", "1"), "ORGANIZATION_ID": sid("PROVIDER_PARTY", "1"), "PARTY_ROLE.STATUS": "'Ativo'",
                     "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "'2004-06-01'::TIMESTAMP_NTZ",
                     "ROOT_ENTITY.ID": "'SNOWTELCO'", "ROOT_ENTITY.NAME": "'SnowTelco'",
                     "ROOT_ENTITY.DESCRIPTION": "'Operador convergente; marcas SnowTelco e Floco'"},
                    label="SnowTelco service provider role"))
    return s
