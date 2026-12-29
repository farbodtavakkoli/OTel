"""Network depth: SnowTelco's spectrum licence (its rights of use per band, with ANACOM), the
carrier every radio cell uses, the passive fibre plant (street cabinets with their primary
splitters, termination boxes, feeder and distribution cables, and how each fibre router and
PON port connects to it), the broadband network gateways and IP addressing of the fixed
accesses (address pools, every line's IPv4 address and IPv6 prefix), the mobile packet
gateways and every mobile line's data profile (APN and PDN type), the network work orders
(planned works on the radio sites, their backhaul, the OLTs and the fibre plant, cable
diversions and repairs), the notices fixed customers get before plant works, and the capacity
alerts of the quarterly reviews behind the upgrade orders."""
from __future__ import annotations

from sidload import Entity, Link

from . import performance  # noqa: F401  (registers the metric codes the capacity alerts use)
from .assurance import FIXED_PROBLEMS, FP_BASE
from .catalog import vals
from .ids import W, register, sid
from .topology import MW_BAND

register("network_depth", {
    "SPECTRUM_LICENCE": 350, "SPECTRUM_RIGHT": 351, "SPECTRUM_ROLE": 352, "CELL_SPEC_CHAR": 353, "CELL_SPEC_CHAR_USE": 354,
    "CELL_CHAR": 355, "CABINET": 356, "SPLITTER": 357, "CTO_BOX": 358, "FIBRE_CABLE": 359, "PLANT_REL": 360,
    "CABINET_PLACE": 361, "NET_PLACE_ASSOC": 362, "BNG": 363, "ADDR_POOL": 364, "LINE_IPV4": 365, "LINE_IPV6": 366,
    "NET_WO": 367, "NET_WO_ITEM": 368, "NET_WO_LOCATION": 369, "WORK_NOTICE": 370, "WORK_NOTICE_ROLE": 371,
    "PGW": 372, "PROFILE_SPEC_CHAR": 373, "PROFILE_SPEC_CHAR_USE": 374, "PROFILE_SPEC_CHAR_VALUE": 375, "PROFILE_CHAR": 376,
    "CAPACITY_ALERT": 377, "ALERT_LOCATION": 378,
})

END = "'<% end_date %>'"
SPECS = [  # n, class, code, name, description
    (40, "PHYSICAL", "ARM-ODN", "Armário de rua da rede ótica", "Armário exterior com divisores primários 1:8 e repartidor de fibra"),
    (41, "PHYSICAL", "DIV-1X8-P", "Divisor ótico primário 1:8", "Divisor PLC 1:8 no armário, ligado a uma porta PON do OLT"),
    (42, "PHYSICAL", "CTO-1X8", "Caixa de terminação ótica com divisor 1:8", "Caixa no edifício ou na fachada/poste, até 8 clientes"),
    (43, "PHYSICAL", "CABO-ALIM", "Cabo de fibra de alimentação", "Da central ao armário de rua, 48 ou 96 fibras monomodo G.652.D"),
    (44, "PHYSICAL", "CABO-DIST", "Cabo de fibra de distribuição", "Do armário de rua à caixa de terminação, 8 ou 12 fibras G.657.A"),
    (45, "PHYSICAL", "BNG", "Gateway de rede de banda larga (BNG)", "Termina as sessões dos acessos fixos, CGNAT e delegação de prefixos IPv6"),
    (46, "LOGICAL", "IPV4-ACESSO", "Endereço IPv4 de acesso", "Endereço do router do cliente: partilhado (CGNAT) ou público"),
    (47, "LOGICAL", "IPV6-PD", "Prefixo IPv6 delegado", "Prefixo /56 delegado ao router do cliente (DHCPv6-PD)"),
    (48, "PHYSICAL", "PGW", "Gateway de pacotes móvel (PGW)", "Termina as sessões de dados móveis (APN), com CGNAT móvel e prefixos IPv6 /64"),
]
CELL_CHARS = [  # n, name, description
    (1, "Banda de frequência", "Banda 3GPP da portadora da célula"),
    (2, "Largura do canal", "Largura de banda do canal da portadora"),
    (3, "ARFCN descendente", "Número de canal: EARFCN (LTE, TS 36.101) ou NR-ARFCN (NR, TS 38.104)"),
    (4, "Frequência central descendente", "Frequência central do canal descendente"),
    (5, "Configuração de antena", "Cadeias de transmissão e receção (MIMO) da portadora"),
]
# Microwave hops (topology.py W_BACKHAUL, band from the hop length): channel width per band as
# built (est.: 28 MHz up to 38 GHz, 250 MHz in the 80 GHz E-band; widened by the capacity
# upgrades of 02_world_69, with a new consignment) and the annual fee rule of its band
# (Portaria 1473-B/2008 Anexo IV 1.4.1: EUR per MHz x sqrt(km), with a minimum length for the
# formula and a minimum fee per link; the Anexo X parish halving is not modelled).
MW_FEES = [  # band, channel MHz as built, fee rule, minimum-length rule (NULL: none)
    ("13 GHz", 28, "MW_LINK_FEE_EUR_PER_MHZ_SQRT_KM_12_15GHZ", "MW_LINK_FEE_MIN_LENGTH_KM_12_15GHZ"),
    ("18 GHz", 28, "MW_LINK_FEE_EUR_PER_MHZ_SQRT_KM_18_24GHZ", "MW_LINK_FEE_MIN_LENGTH_KM_18_24GHZ"),
    ("23 GHz", 28, "MW_LINK_FEE_EUR_PER_MHZ_SQRT_KM_18_24GHZ", "MW_LINK_FEE_MIN_LENGTH_KM_18_24GHZ"),
    ("38 GHz", 28, "MW_LINK_FEE_EUR_PER_MHZ_SQRT_KM_25_39GHZ", None),
    ("80 GHz (banda E)", 250, "MW_LINK_FEE_EUR_PER_MHZ_SQRT_KM_ABOVE_71GHZ", None),
]
PRELUDE = f"""
-- Load-time keys: address pools numbered by code.
CREATE OR REPLACE TABLE {W}.L_NET_POOL AS
SELECT ROW_NUMBER() OVER (ORDER BY POOL_CODE) AS POOL_N, p.* FROM {W}.W_IP_POOL p;
"""
# Work orders with what they work on: a backhaul upgrade its link, an OLT's software the OLT
# at its central office, a plant work its card (planned plant works are numbered by
# W_PLANT_WORK, cable repairs by the cable).
WO = f"""(SELECT w.*, s.SITE_CODE, cb.CABINET_CODE, ch.CO_SITE_N AS OLT_SITE_N, bu.LINK_N,
        CASE w.KIND WHEN 'CAPACIDADE' THEN 'Ativação de capacidade' WHEN 'SOFTWARE' THEN 'Atualização de software'
             WHEN 'PREVENTIVA' THEN 'Manutenção preventiva' WHEN 'BACKHAUL' THEN 'Ampliação do backhaul'
             WHEN 'ARMARIO' THEN 'Intervenção no armário de rua' WHEN 'XGS_PON' THEN 'Instalação de placa XGS-PON'
             WHEN 'FIRMWARE_OLT' THEN 'Atualização de software do OLT' WHEN 'DESVIO_CABO' THEN 'Desvio de cabo por obras de terceiros'
             ELSE 'Reparação de cabo' END AS ACTION,
        pw.SLOT_NO,
        -- the project task the work carries out: the upgrade's installation night (projects' code 296, V5)
        CASE w.KIND WHEN 'CAPACIDADE' THEN rw.REF_N WHEN 'BACKHAUL' THEN 100000 + rw.REF_N END AS PROJECT_N
 FROM {W}.W_NETWORK_WORK_ORDER w
 LEFT JOIN {W}.W_SITE s ON s.SITE_N = w.SITE_N
 LEFT JOIN {W}.W_CABINET cb ON cb.CABINET_N = w.CABINET_N
 LEFT JOIN {W}.W_OLT_CHASSIS ch ON w.KIND = 'FIRMWARE_OLT' AND ch.OLT_N = w.OLT_N
 LEFT JOIN {W}.W_PLANNED_WORK rw ON w.DOMAIN = 'RADIO' AND w.KIND IN ('CAPACIDADE', 'BACKHAUL') AND rw.WORK_N = w.SRC_N
 LEFT JOIN {W}.W_BACKHAUL_UPGRADE bu ON w.KIND = 'BACKHAUL' AND bu.BH_UPGRADE_N = rw.REF_N
 LEFT JOIN {W}.W_PLANT_WORK pw ON w.DOMAIN = 'FIBRA' AND w.IS_PLANNED AND pw.PLANT_WORK_N = w.SRC_N) w"""
# An upgrade's work order and its item carry out its project's installation task (projects.py, W6:
# PROJECT_N * 10 + 5).
PROJECT_TASK = f"IFF(w.PROJECT_N IS NULL, NULL, {W}.SYN_ID(296, w.PROJECT_N * 10 + 5))"
NOTICES = f"""(SELECT n.*, c.IS_ORGANIZATION, w.NWO_N
 FROM {W}.W_WORK_NOTICE n
 JOIN {W}.W_CUSTOMER c ON c.CUST_N = n.CUST_N
 JOIN {W}.W_NETWORK_WORK_ORDER w ON w.DOMAIN = 'FIBRA' AND w.IS_PLANNED AND w.SRC_N = n.PLANT_WORK_N) n"""
# Every mobile line's data profile periods (02_world_57), one row per characteristic: the APN,
# the PDN type (IPv4, or dual-stack IPv4v6) and the packet gateway; J numbers the value among
# the characteristic's allowed ones.
PROFILES = f"""(SELECT p.PROFILE_N, p.VALID_FROM, p.VALID_TO, l.LINE_SEQ, k.K,
        CASE k.K WHEN 1 THEN p.APN WHEN 2 THEN p.PDP_TYPE ELSE g.PGW_CODE END AS VALUE,
        CASE k.K WHEN 1 THEN IFF(p.APN = 'internet', 1, 2) WHEN 2 THEN IFF(p.PDP_TYPE = 'IPv4', 1, 2) ELSE p.PGW_N END AS J
 FROM {W}.W_MOBILE_PROFILE p
 JOIN {W}.W_LINE l ON l.LINE_N = p.LINE_N
 JOIN {W}.W_PGW g ON g.PGW_N = p.PGW_N
 CROSS JOIN (SELECT column1 AS K FROM VALUES (1), (2), (3)) k) p"""
PROFILE_CHARS = [  # k, name, description
    (1, "APN", "Ponto de acesso (APN) do perfil de dados da linha: internet, ou iot para as linhas M2M"),
    (2, "Tipo de PDN", "Tipo de sessão de dados do perfil (PDN-Type, 3GPP TS 29.272): IPv4, ou dual-stack IPv4v6"),
    (3, "Gateway de pacotes", "PGW que ancora as sessões de dados da linha, pelo distrito do cliente"),
]
PROFILE_VALUES = f"""(SELECT column1 AS K, column2 AS J, column3 AS VALUE FROM VALUES (1, 1, 'internet'), (1, 2, 'iot'), (2, 1, 'IPv4'), (2, 2, 'IPv4v6')
 UNION ALL SELECT 3, PGW_N, PGW_CODE FROM {W}.W_PGW) v"""
PROFILE_SINCE = f"(SELECT MIN(IN_SERVICE_DATE) FROM {W}.W_PGW)::TIMESTAMP_NTZ"
# Capacity alerts (02_world_69) with the upgrade order they led to (none yet for upgrades
# after the data ends) and the last capacity-planning crossing of the quarter reviewed: the
# PRB of one of the site's cells (performance.py source 1) or the link's busy-hour
# utilisation (source 4).
ALERTS = f"""(SELECT a.*, s.SITE_CODE, w.NWO_N, x.CROSS_N
 FROM {W}.W_CAPACITY_ALERT a
 JOIN {W}.W_SITE s ON s.SITE_N = a.SITE_N
 LEFT JOIN {W}.W_PLANNED_WORK pw ON pw.KIND = IFF(a.KIND = 'CELULA', 'CAPACIDADE', 'BACKHAUL') AND pw.REF_N = a.REF_N
 LEFT JOIN {W}.W_NETWORK_WORK_ORDER w ON w.DOMAIN = 'RADIO' AND w.SRC_N = pw.WORK_N
 LEFT JOIN (SELECT a2.ALERT_N, c.CROSS_N
            FROM {W}.W_CAPACITY_ALERT a2
            JOIN {W}.L_PERFORMANCE_CROSSING c ON c.CONSEQ_N = 4 AND DATE_TRUNC(quarter, c.PERIOD_START)::DATE = a2.ORDER_Q
             AND IFF(a2.KIND = 'CELULA', c.SRC = 1 AND c.KPI_N = 4 AND FLOOR(c.OBJ_N / 100) = a2.SITE_N,
                     c.SRC = 4 AND c.KPI_N = 10 AND c.OBJ_N = a2.LINK_N)
            QUALIFY ROW_NUMBER() OVER (PARTITION BY a2.ALERT_N ORDER BY c.PERIOD_START DESC, c.SEV_RANK, c.OBJ_N) = 1) x ON x.ALERT_N = a.ALERT_N) a"""
# Every line's addresses, with the router they are configured on (the line's first one).
ADDRS = f"""(SELECT ip.*, p.POOL_N, p.PREFIX_LEN, p.BASE_INT, p.RANGE_TEXT, r.LINE_SEQ, r.KIND AS DEV_KIND
 FROM {W}.W_LINE_IP ip
 JOIN {W}.L_NET_POOL p ON p.POOL_CODE = ip.POOL_CODE
 JOIN (SELECT d.LINE_N, l.LINE_SEQ, MOD(d.DEVICE_N, 10) AS KIND FROM {W}.W_DEVICE d JOIN {W}.W_LINE l ON l.LINE_N = d.LINE_N
       WHERE d.DEVICE_TYPE IN ('ONT_ROUTER', 'ROUTER_DSL')
       QUALIFY ROW_NUMBER() OVER (PARTITION BY d.LINE_N ORDER BY d.INSTALL_DATE, d.DEVICE_N) = 1) r ON r.LINE_N = ip.LINE_N) a"""


def party_sid(alias: str) -> str:
    return f"IFF({alias}.IS_ORGANIZATION, {sid('ORG', f'{alias}.CUST_N')}, {sid('PERSON', f'{alias}.CUST_N')})"


def specs() -> list:
    s: list = [PRELUDE]
    # --- resource specifications of the plant, gateways and addresses --------------------------------
    spec_common = {"STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "'2019-01-01'::TIMESTAMP_NTZ",
                   "ROOT_ENTITY.ID": "'RS-' || v.CODE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"}
    spec_src = vals(["SPEC_N", "CLASS", "CODE", "NAME", "DESCR"], SPECS)
    s.append(Entity("PHYSICAL_RESOURCE_SPEC", spec_src, sid("RESOURCE_SPEC", "v.SPEC_N"), spec_common,
                    where="v.CLASS = 'PHYSICAL'", label="fibre plant and gateway specifications"))
    s.append(Entity("LOGICAL_RESOURCE_SPEC", spec_src, sid("RESOURCE_SPEC", "v.SPEC_N"), spec_common,
                    where="v.CLASS = 'LOGICAL'", label="access address specifications"))

    # --- spectrum: one unified licence with ANACOM, a right of use per band ----------------------------
    s.append(Entity(
        "LEGALY_BINDING_AGREEMENT_SPECIFICATION", "(SELECT 3 AS N) v", sid("AGREEMENT_SPEC", "v.N"),
        {"STATUS": "'Ativo'", "ROOT_ENTITY.ID": "'CTR-3'",
         "ROOT_ENTITY.NAME": "'Título de direitos de utilização de frequências (ANACOM)'"},
        label="spectrum licence specification"))
    lic = f"(SELECT MIN(GRANTED_ON) AS FROM_D, MAX(VALID_TO) AS TO_D, SUM(MHZ_TOTAL) AS MHZ FROM {W}.W_SPECTRUM_RIGHT) v"
    s.append(Entity(
        "LEGALY_BINDING_AGREEMENT", lic, sid("SPECTRUM_LICENCE", "1"),
        {"LEGALY_BINDING_AGREEMENT_SPECIFICATION_ID": sid("AGREEMENT_SPEC", "3"), "AGREEMENT_SPECIFICATION_ID": sid("AGREEMENT_SPEC", "3"),
         "DOCUMENT_NUMBER": "'ICP-ANACOM n.º 05/2012 (fictício)'",
         "AGREEMENT.STATUS": "'Em vigor'", "AGREEMENT.TYPE": "'Título unificado de direitos de utilização de frequências'",
         "STATEMENT_OF_INTENT": "'Direitos de utilização de frequências para redes e serviços de comunicações eletrónicas terrestres '"
                                " || '(Lei n.º 16/2022): ' || v.MHZ || ' MHz em 7 faixas; renovação das faixas de 800, 900, 1800 e 2600 MHz '"
                                " || 'pedida, sentido provável de decisão da ANACOM de 29.06.2026'",
         "AGREEMENT.VALID_FOR_START_DATE_TIME": "v.FROM_D::TIMESTAMP_NTZ", "AGREEMENT.VALID_FOR_END_DATE_TIME": "v.TO_D::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.ID": "'TDUF-SNOWTELCO'", "BUSINESS_INTERACTION.START_DATE": "v.FROM_D::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.END_DATE": "v.TO_D::TIMESTAMP_NTZ", "BUSINESS_INTERACTION.STATUS": "'Ativo'",
         "BUSINESS_INTERACTION.DESCRIPTION": "'Título de direitos de utilização de frequências da SnowTelco (ficcional)'",
         "ROOT_ENTITY.NAME": "'Título de direitos de utilização de frequências'"},
        label="spectrum licence"))
    # Each right (and each microwave hop below) is an item of the legally binding licence (V5).
    s.append(Entity(
        "LEGALY_BINDING_AGREEMENT_ITEM", f"{W}.W_SPECTRUM_RIGHT r", sid("SPECTRUM_RIGHT", "r.RIGHT_N"),
        {"AGREEMENT_ID": sid("SPECTRUM_LICENCE", "1"), "BUSINESS_INTERACTION_ID": sid("SPECTRUM_LICENCE", "1"),
         "LEGALY_BINDING_AGREEMENT_ID": sid("SPECTRUM_LICENCE", "1"),
         "ACTION": "'Atribuição'", "QUANTITY": "r.MHZ_TOTAL::INT || ' MHz'",
         "ROOT_ENTITY.ID": "r.BLOCK_CODE", "ROOT_ENTITY.NAME": "r.BAND || ' (' || r.BAND_CODE || ')'",
         "ROOT_ENTITY.DESCRIPTION": "r.DUPLEX || IFF(r.DUPLEX = 'TDD', ' ' || r.UPLINK_MHZ, ' UL ' || r.UPLINK_MHZ || ' / DL ' || r.DOWNLINK_MHZ) || ' MHz'"
                                    # The award, in Portuguese (REF_SPECTRUM_PORTFOLIO.ORIGIN holds the research notes).
                                    " || ' | ' || CASE WHEN YEAR(r.GRANTED_ON) >= 2021 THEN 'Leilão 5G e outras faixas (2021)'"
                                    " WHEN YEAR(r.GRANTED_ON) >= 2012 THEN 'Leilão multifaixa (2011)' ELSE 'Concurso público UMTS (2000)' END"
                                    " || ' | de ' || TO_VARCHAR(r.GRANTED_ON, 'YYYY-MM-DD') || ' a ' || TO_VARCHAR(r.VALID_TO, 'YYYY-MM-DD')"
                                    " || COALESCE(' (renovação proposta até ' || TO_VARCHAR(r.RENEWAL_DRAFT_TO, 'YYYY-MM-DD') || ', projeto de decisão)', '')"
                                    " || ' | taxa anual ' || REPLACE(TRIM(TO_VARCHAR(r.ANNUAL_FEE_EUR, '999,999,990')), ',', '.') || ' EUR'"
                                    " || COALESCE(' | preço no leilão ' || REPLACE(TRIM(TO_VARCHAR(r.PRICE_EUR, '999,999,990')), ',', '.') || ' EUR', '')"
                                    " || IFF(r.DEPLOYED, '', ' | detida, não utilizada na rede')"},
        label="spectrum rights of use (per band)"))
    roles = vals(["N", "NAME", "ORG"], [(1, "Entidade reguladora que atribui os direitos", "ANACOM"),
                                         (2, "Titular dos direitos de utilização", "SNOWTELCO")])
    s.append(Entity(
        "AGREEMENT_ROLE", roles, sid("SPECTRUM_ROLE", "v.N"),
        {"AGREEMENT_ROLE.NAME": "v.NAME",
         "PARTY_ID": f"IFF(v.ORG = 'ANACOM', {sid('EXT_ORG', '1')}, {sid('PROVIDER_PARTY', '1')})",
         "ORGANIZATION_ID": f"IFF(v.ORG = 'ANACOM', {sid('EXT_ORG', '1')}, {sid('PROVIDER_PARTY', '1')})",
         "PARTY_ROLE.STATUS": "'Ativo'", "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "'2001-01-11'::TIMESTAMP_NTZ",
         "ROOT_ENTITY.NAME": "v.NAME"},
        label="spectrum licence parties"))
    s.append(Link("AGREEMENT_INVOLVES", roles,
                  {"AGREEMENT_ID": sid("SPECTRUM_LICENCE", "1"), "AGREEMENT_ROLE_ID": sid("SPECTRUM_ROLE", "v.N")},
                  label="spectrum licence -> ANACOM and SnowTelco"))

    # --- the carrier of every radio cell --------------------------------------------------------------
    s.append(Entity(
        "RESOURCE_SPEC_CHARACTERISTIC", vals(["N", "NAME", "DESCR"], CELL_CHARS), sid("CELL_SPEC_CHAR", "v.N"),
        {"NAME": "v.NAME", "VALUE_TYPE": "'string'", "DESCRIPTION": "v.DESCR", "ID": "'CAR-C' || v.N", "MIN_CARDINALITY": "1",
         "MAX_CARDINALITY": "1", "EXTENSIBLE": "FALSE", "VALID_FOR_START_DATE_TIME": "'2012-03-09'::TIMESTAMP_NTZ"},
        label="cell carrier characteristic specifications"))
    uses = vals(["SPEC_N", "N", "NAME"], [(spec, n, name) for spec in (6, 7) for n, name, _ in CELL_CHARS])
    s.append(Entity(
        "RESOURCE_SPEC_CHAR_USE", uses, sid("CELL_SPEC_CHAR_USE", "v.SPEC_N * 10 + v.N"),
        {"RESOURCE_SPEC_CHARACTERISTIC_ID": sid("CELL_SPEC_CHAR", "v.N"), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "v.SPEC_N"),
         "NAME": "v.NAME", "MIN_CARDINALITY": "1", "MAX_CARDINALITY": "1", "CAN_BE_OVER_RIDDEN": "FALSE", "EXTENSIBLE": "FALSE",
         "VALID_FOR_START_DATE_TIME": "'2012-03-09'::TIMESTAMP_NTZ"},
        label="carrier characteristics of LTE and NR cells"))
    cell_chars = f"""(SELECT c.CELL_N, c.START_DATE, IFF(c.TECHNOLOGY = '5G', 7, 6) AS SPEC_N, k.N,
        CASE k.N WHEN 1 THEN c.BAND || ' (' || CASE c.BAND WHEN 'B20' THEN '800 MHz' WHEN 'B3' THEN '1800 MHz' WHEN 'B1' THEN '2100 MHz'
                                               WHEN 'B7' THEN '2600 MHz' WHEN 'n28' THEN '700 MHz' ELSE '3,6 GHz' END || ')'
                 WHEN 2 THEN TO_VARCHAR(w.CHANNEL_MHZ::INT) || ' MHz' WHEN 3 THEN TO_VARCHAR(w.ARFCN)
                 WHEN 4 THEN REPLACE(TO_VARCHAR(w.DL_CENTRE_MHZ), '.', ',') || ' MHz'
                 -- MIMO per band (est.): massive MIMO at 3.6 GHz (64T64R in towns), 4T4R on the
                 -- 1800-2600 MHz capacity bands, 2T2R on the low coverage bands.
                 ELSE CASE WHEN c.BAND = 'n78' THEN IFF(m.URBANITY >= 0.5, '64T64R (MIMO massivo)', '32T32R (MIMO massivo)')
                           WHEN c.BAND IN ('B3', 'B1', 'B7') THEN '4T4R' ELSE '2T2R' END END AS VALUE
 FROM {W}.W_CELL c JOIN {W}.W_CARRIER w ON w.BAND = c.BAND
 JOIN {W}.W_SITE s ON s.SITE_N = c.SITE_N JOIN {W}.W_MUNI m ON m.DICOFRE = s.DICOFRE
 CROSS JOIN (SELECT column1 AS N FROM VALUES (1), (2), (3), (4), (5)) k) x"""
    s.append(Entity(
        "RESOURCE_CHARACTERISTIC_VALUE", cell_chars, sid("CELL_CHAR", "x.CELL_N * 10 + x.N"),
        {"RESOURCE_ID": sid("CELL_EQUIPMENT", "x.CELL_N"), "RESOURCE_SPEC_CHARACTERISTIC_ID": sid("CELL_SPEC_CHAR", "x.N"),
         "CHARACTERISTIC_SPECIFICATION_ID": sid("CELL_SPEC_CHAR", "x.N"),
         "RESOURCE_SPEC_CHAR_USE_ID": sid("CELL_SPEC_CHAR_USE", "x.SPEC_N * 10 + x.N"),
         "VALUE": "x.VALUE", "VALID_FOR_START_DATE_TIME": "x.START_DATE::TIMESTAMP_NTZ"},
        label="cell carriers (band, channel width, ARFCN, centre frequency, antenna configuration)"))

    # --- microwave backhaul: one fixed-service network licence, each hop consigned with its fee -----
    # Each hop's channel today: as built, or as widened by its last upgrade live by the end.
    hops = f"""(SELECT b.LINK_N, b.SITE_CODE, b.IN_SERVICE_DATE, b.LENGTH_KM, cs.SITE_CODE AS CO_CODE, f.BAND,
        COALESCE(st.CHANNEL_MHZ, f.CHANNEL_MHZ) AS CHANNEL_MHZ, f.CHANNEL_MHZ AS BUILT_MHZ, u.LIVE_ON AS WIDENED_ON,
        GREATEST(mn.VALUE, ROUND(r.VALUE * COALESCE(st.CHANNEL_MHZ, f.CHANNEL_MHZ) * SQRT(GREATEST(b.LENGTH_KM, COALESCE(ml.VALUE, 0))), 2)) AS FEE_EUR
 FROM {W}.W_BACKHAUL b JOIN {W}.W_SITE cs ON cs.SITE_N = b.CO_SITE_N
 JOIN (SELECT * FROM {vals(["BAND", "CHANNEL_MHZ", "FEE_RULE", "MIN_LEN_RULE"], MW_FEES)}) f ON f.BAND = {MW_BAND}
 JOIN {W}.REF_NETWORK_RULE r ON r.RULE_CODE = f.FEE_RULE
 LEFT JOIN {W}.REF_NETWORK_RULE ml ON ml.RULE_CODE = f.MIN_LEN_RULE
 JOIN {W}.REF_NETWORK_RULE mn ON mn.RULE_CODE = 'MW_LINK_FEE_MIN_EUR'
 LEFT JOIN (SELECT LINK_N, STEP_KIND, MAX(STEP) AS STEP, MAX(LIVE_ON) AS LIVE_ON FROM {W}.W_BACKHAUL_UPGRADE
            WHERE LIVE_ON <= {END} GROUP BY 1, 2) u ON u.LINK_N = b.LINK_N
 LEFT JOIN {W}.W_BACKHAUL_STEP st ON st.KIND = u.STEP_KIND AND st.STEP = u.STEP
 WHERE b.MEDIA = 'MW') h"""
    s.append(Entity(
        "LEGALY_BINDING_AGREEMENT", f"(SELECT MIN(IN_SERVICE_DATE) AS FROM_D, COUNT(*) AS LINKS, SUM(FEE_EUR) AS FEES FROM {hops}) v",
        sid("SPECTRUM_LICENCE", "2"),
        {"LEGALY_BINDING_AGREEMENT_SPECIFICATION_ID": sid("AGREEMENT_SPEC", "3"), "AGREEMENT_SPECIFICATION_ID": sid("AGREEMENT_SPEC", "3"),
         "DOCUMENT_NUMBER": "'Licença de rede SF n.º 1/2012 (fictícia)'",
         "AGREEMENT.STATUS": "'Em vigor'", "AGREEMENT.TYPE": "'Licença radioelétrica de rede do serviço fixo (feixes hertzianos)'",
         "STATEMENT_OF_INTENT": "'Licença de rede do serviço fixo: ' || v.LINKS || ' ligações ponto-a-ponto consignadas uma a uma (Folha B), '"
                                " || 'taxas anuais de ' || REPLACE(TRIM(TO_VARCHAR(ROUND(v.FEES), '999,999,990')), ',', '.') || ' EUR (Portaria n.º 1473-B/2008)'",
         "AGREEMENT.VALID_FOR_START_DATE_TIME": "v.FROM_D::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.ID": "'LRSF-SNOWTELCO'", "BUSINESS_INTERACTION.START_DATE": "v.FROM_D::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.STATUS": "'Ativo'",
         "BUSINESS_INTERACTION.DESCRIPTION": "'Licença radioelétrica da rede de feixes hertzianos de backhaul da SnowTelco (ficcional)'",
         "ROOT_ENTITY.NAME": "'Licença de rede do serviço fixo (feixes hertzianos)'"},
        label="microwave network licence"))
    s.append(Entity(
        "LEGALY_BINDING_AGREEMENT_ITEM", hops, sid("SPECTRUM_RIGHT", "1000000 + h.LINK_N"),
        {"AGREEMENT_ID": sid("SPECTRUM_LICENCE", "2"), "BUSINESS_INTERACTION_ID": sid("SPECTRUM_LICENCE", "2"),
         "LEGALY_BINDING_AGREEMENT_ID": sid("SPECTRUM_LICENCE", "2"),
         "ACTION": "'Consignação'", "QUANTITY": "h.CHANNEL_MHZ || ' MHz'", "RESOURCE_ID": sid("PHYS_LINK", "h.LINK_N"),
         "ROOT_ENTITY.ID": "'FH-' || h.SITE_CODE", "ROOT_ENTITY.NAME": "'Feixe hertziano ' || h.SITE_CODE || ' - ' || h.CO_CODE || ' (' || h.BAND || ')'",
         "ROOT_ENTITY.DESCRIPTION": "'Canal de ' || h.CHANNEL_MHZ || ' MHz, bidirecional' "
                                    "|| COALESCE(' (alargado de ' || h.BUILT_MHZ || ' MHz em ' || TO_VARCHAR(h.WIDENED_ON, 'YYYY-MM-DD') || ')', '') "
                                    "|| ' | ' || TO_VARCHAR(h.LENGTH_KM::NUMBER(6, 1)) || ' km | de ' "
                                    "|| TO_VARCHAR(h.IN_SERVICE_DATE, 'YYYY-MM-DD') || ' | taxa anual ' "
                                    "|| REPLACE(TO_VARCHAR(h.FEE_EUR::NUMBER(10, 2)), '.', ',') || ' EUR'"},
        label="microwave hops consigned (one per link, with its annual fee)"))
    s.append(Link("AGREEMENT_INVOLVES", roles,
                  {"AGREEMENT_ID": sid("SPECTRUM_LICENCE", "2"), "AGREEMENT_ROLE_ID": sid("SPECTRUM_ROLE", "v.N")},
                  label="microwave licence -> ANACOM and SnowTelco"))

    # --- passive fibre plant ----------------------------------------------------------------------
    # Street cabinets as outdoor racks (rack type 3 = street cabinet of the ODN), with their place.
    cabs = f"""{W}.W_CABINET cb JOIN {W}.W_MUNI m ON m.DICOFRE = cb.DICOFRE"""
    # A cabinet's point is a simple location of type street cabinet (interactions_links' GEOGRAPHIC_LOCATION_TYPE
    # 3, code 281; V5).
    s.append(Entity(
        "SIMPLE_GEOGRAPHIC_LOCATION", cabs, sid("CABINET_PLACE", "cb.CABINET_N"),
        {"GEOMETRY": "'POINT(' || TO_VARCHAR(ROUND(cb.LONGITUDE, 6)) || ' ' || TO_VARCHAR(ROUND(cb.LATITUDE, 6)) || ')'",
         "ACCURACY": "'5 m (WGS84)'", "PLACE.ID": "'LOC-' || cb.CABINET_CODE",
         "GEOGRAPHIC_LOCATION_TYPE_ID": f"{W}.SYN_ID(281, 2000000000000 + 3)",
         "PLACE.VALID_FOR_START_DATE_TIME": "cb.BUILT_DATE::TIMESTAMP_NTZ"},
        label="street cabinet locations"))
    s.append(Entity(
        "RACK", cabs, sid("CABINET", "cb.CABINET_N"),
        {"COUNTRY": "'Portugal'", "TYPE_OF_RACK": "3", "LOCK_PRESENT": "TRUE",
         "CABLE_MANAGEMENT_STRATEGY": "'Entrada inferior do cabo de alimentação; saídas para os cabos de distribuição'",
         "SERVICE_APPROACH": "'Acesso frontal'", "ACCEPTABLE_EQUIPMENT_TYPE_LIST": "'Divisores óticos 1:8; repartidor de fibra'",
         "HOLDER_STATUS": "1", "IS_REPORTING_ALARMS": "FALSE", "STATE": "'Em serviço'", "TYPE": "'Armário de rua ODN'", "REMOVABLE": "FALSE",
         "ADDITIONAL_INFO": "cb.TREES || ' divisores primários | ' || cb.PREMISES || ' alojamentos ligados desde a construção'",
         "ADMINISTRATIVE_STATE": "1", "HARDWARE_PURPOSE": "2", "PHYSICAL_ALARM_REPORTING_ENABLED": "FALSE",
         "PHYSICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", "40"), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "40"),
         "USAGE_STATE": "1", "ROOT_ENTITY.ID": "cb.CABINET_CODE", "ROOT_ENTITY.NAME": "'Armário ' || cb.CABINET_CODE",
         "ROOT_ENTITY.DESCRIPTION": "'Armário de rua da rede de fibra (' || m.MUNICIPALITY || ', ' || cb.CP4 || ') | instalado em ' "
                                    "|| TO_VARCHAR(cb.BUILT_DATE, 'YYYY-MM-DD')"},
        label="street cabinets"))
    s.append(Link("PLACE_PHYSICAL_RESOURCE_ASSOC", f"{W}.W_CABINET cb",
                  {"PLACE_PHYSICAL_RESOURCE_ASSOC_ID": sid("NET_PLACE_ASSOC", "1000000 + cb.CABINET_N"),
                   "PLACE_ID": sid("CABINET_PLACE", "cb.CABINET_N"), "PHYSICAL_RESOURCE_ID": sid("CABINET", "cb.CABINET_N"),
                   "PLACE_ROLE": "'Instalado na via pública'", "VALID_FOR_START_DATE_TIME": "cb.BUILT_DATE::TIMESTAMP_NTZ"},
                  label="street cabinet -> location"))
    # Primary splitters (one per splitter tree) in their cabinet.
    trees = f"""(SELECT t.*, bp.CABINET_N, bp.TREE_CODE, bp.OLT_N
 FROM {W}.W_TREE t JOIN (SELECT DISTINCT TREE_N, CABINET_N, TREE_CODE, OLT_N FROM {W}.W_BOX_PLANT) bp ON bp.TREE_N = t.TREE_N) t"""
    s.append(Entity(
        "EQUIPMENT", trees, sid("SPLITTER", "t.TREE_N"),
        {"INSTALLED_EQUIPMENT_TYPE": "'Divisor PLC 1:8'", "EXPECTED_EQUIPMENT_TYPE": "'Divisor PLC 1:8'", "INSTALL_STATUS": "2",
         "IS_REPORTING_ALARMS": "FALSE", "RESOURCE_FULFILLMENT_STATE": "'Em serviço'", "HARDWARE_PURPOSE": "2",
         "ADDITIONAL_INFO": "t.BOXES || ' caixas de terminação | ' || t.PREMISES || ' alojamentos'", "ADMINISTRATIVE_STATE": "1",
         "EQUIPMENT_HOLDER2_ID": sid("CABINET", "t.CABINET_N"),
         "PHYSICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", "41"), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "41"),
         "USAGE_STATE": "1", "ROOT_ENTITY.ID": "t.TREE_CODE", "ROOT_ENTITY.NAME": "'Divisor ' || t.TREE_CODE",
         "ROOT_ENTITY.DESCRIPTION": "'Divisor primário 1:8 da árvore PON ' || t.TREE_CODE"},
        label="primary splitters"))
    boxes = f"""(SELECT bp.*, b.CP4 FROM {W}.W_BOX_PLANT bp JOIN {W}.W_BOX b ON b.BOX_N = bp.BOX_N) b"""
    s.append(Entity(
        "EQUIPMENT", boxes, sid("CTO_BOX", "b.BOX_N"),
        {"INSTALLED_EQUIPMENT_TYPE": "'CTO com divisor 1:8'", "EXPECTED_EQUIPMENT_TYPE": "'CTO com divisor 1:8'", "INSTALL_STATUS": "2",
         "IS_REPORTING_ALARMS": "FALSE", "RESOURCE_FULFILLMENT_STATE": "'Em serviço'", "HARDWARE_PURPOSE": "2",
         "ADDITIONAL_INFO": "IFF(b.IS_BUILDING, 'Edifício', 'Moradias') || ' | ' || b.PREMISES || ' alojamentos | cabo de distribuição ' "
                            "|| LOWER(b.DIST_MEDIA)",
         "ADMINISTRATIVE_STATE": "1",
         "PHYSICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", "42"), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "42"),
         "USAGE_STATE": "1", "ROOT_ENTITY.ID": "b.BOX_CODE", "ROOT_ENTITY.NAME": "'Caixa ' || b.BOX_CODE",
         "ROOT_ENTITY.DESCRIPTION": "'Caixa de terminação ótica (' || b.CP4 || ') ligada ao divisor ' || b.TREE_CODE || ' | instalada em ' "
                                    "|| TO_VARCHAR(b.BOX_BUILT, 'YYYY-MM-DD')"},
        label="optical termination boxes"))
    # Cables, with the hardware at both ends.
    cables = f"""(SELECT c.*, cb.CABINET_CODE FROM {W}.W_CABLE c JOIN {W}.W_CABINET cb ON cb.CABINET_N = c.CABINET_N) c"""
    s.append(Entity(
        "CABLE", cables, sid("FIBRE_CABLE", "c.CABLE_N"),
        {"CURRENT_LENGTH": "TO_VARCHAR(c.LENGTH_M) || ' m'", "IS_WIRELESS": "FALSE", "MEDIA_TYPE": "1",
         "PHYSICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", "IFF(c.KIND = 'FEEDER', 43, 44)"),
         "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "IFF(c.KIND = 'FEEDER', 43, 44)"), "USAGE_STATE": "1",
         "ROOT_ENTITY.ID": "'CB-' || c.UNIT_CODE",
         "ROOT_ENTITY.NAME": "IFF(c.KIND = 'FEEDER', 'Cabo de alimentação do ', 'Cabo de distribuição da ') || c.UNIT_CODE",
         "ROOT_ENTITY.DESCRIPTION": "c.FIBRES || ' fibras | ' || c.MEDIA || ' (' || c.INFRA_OWNER || ') | ' || c.LENGTH_M || ' m | instalado em ' "
                                    "|| TO_VARCHAR(c.BUILT_DATE, 'YYYY-MM-DD')"},
        label="feeder and distribution cables"))
    s.append(Link("LINK_HAS_HARDWARE", f"{W}.W_CABLE c",
                  {"PHYSICAL_LINK_ID": sid("FIBRE_CABLE", "c.CABLE_N"), "HARDWARE_ID": sid("CABINET", "c.CABINET_N")},
                  label="cable -> street cabinet"))
    s.append(Link("LINK_HAS_HARDWARE", f"{W}.W_CABLE c",
                  {"PHYSICAL_LINK_ID": sid("FIBRE_CABLE", "c.CABLE_N"), "HARDWARE_ID": sid("RACK", "100000 + c.OLT_N")},
                  where="c.KIND = 'FEEDER'", label="feeder cable -> central-office rack"))
    s.append(Link("LINK_HAS_HARDWARE", f"{W}.W_CABLE c",
                  {"PHYSICAL_LINK_ID": sid("FIBRE_CABLE", "c.CABLE_N"), "HARDWARE_ID": sid("CTO_BOX", "c.BOX_N")},
                  where="c.KIND = 'DISTRIBUTION'", label="distribution cable -> termination box"))
    # How the pieces connect: router -> box -> splitter -> PON ports (GPON, and XGS-PON alongside).
    s.append(Link("RESOURCE_RELATIONSHIP", f"{W}.W_ONT_PORT op JOIN {W}.W_PREMISE_BOX pb ON pb.CUST_N = op.CUST_N",
                  {"RESOURCE_RELATIONSHIP_ID": sid("PLANT_REL", "1000000000000 + op.LINE_SEQ * 10 + MOD(op.DEVICE_N, 10)"),
                   "TYPE": "'Ligado à caixa de terminação'",
                   "VALID_FOR_START_DATE_TIME": "op.START_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "op.END_DATE::TIMESTAMP_NTZ",
                   "RESOURCE_ID": sid("DEVICE", "op.LINE_SEQ * 10 + MOD(op.DEVICE_N, 10)"), "RESOURCE2_ID": sid("CTO_BOX", "pb.BOX_N")},
                  label="fibre router -> termination box"))
    s.append(Link("RESOURCE_RELATIONSHIP", f"{W}.W_BOX_PLANT b",
                  {"RESOURCE_RELATIONSHIP_ID": sid("PLANT_REL", "2000000000000 + b.BOX_N"), "TYPE": "'Alimentada pelo divisor primário'",
                   "VALID_FOR_START_DATE_TIME": "b.BOX_BUILT::TIMESTAMP_NTZ",
                   "RESOURCE_ID": sid("CTO_BOX", "b.BOX_N"), "RESOURCE2_ID": sid("SPLITTER", "b.TREE_N")},
                  label="termination box -> primary splitter"))
    s.append(Link("RESOURCE_RELATIONSHIP", f"{W}.W_PON_PORT p",
                  {"RESOURCE_RELATIONSHIP_ID": sid("PLANT_REL", "3000000000000 + p.TREE_N * 10 + IFF(p.TECH = 'GPON', 1, 2)"),
                   "TYPE": "IFF(p.TECH = 'GPON', 'Ligado à porta GPON', 'Ligado à porta XGS-PON (coexistência WDM)')",
                   "VALID_FOR_START_DATE_TIME": "p.FIRST_USE::TIMESTAMP_NTZ",
                   "RESOURCE_ID": sid("SPLITTER", "p.TREE_N"), "RESOURCE2_ID": sid("PORT", "p.OLT_N * 10000 + p.SLOT_NO * 100 + p.PORT_NO")},
                  label="primary splitter -> PON ports"))
    # The cables a storm or fire cut are the root cause of the fixed-network-cut problem of
    # their event and OLT area (assurance.py numbers those problems).
    s.append(Link("PROBLEM_HAS_ROOT_CAUSE_RESOURCES",
                  f"""(SELECT DISTINCT fp.FP_N, f.CABLE_N FROM {W}.W_FIXED_OUTAGE f
 JOIN {W}.W_LINE_SITE ls ON ls.LINE_N = f.LINE_N
 JOIN {FIXED_PROBLEMS} ON fp.EVENT_KEY = f.EVENT_KEY AND fp.AREA_KIND = 'FIBRA' AND fp.AREA_N = ls.OLT_N
 WHERE f.CABLE_N IS NOT NULL) x""",
                  {"ROOT_CAUSE_RESOURCES_ID": sid("FIBRE_CABLE", "x.CABLE_N"), "PROBLEM2_ID": sid("SERVICE_PROBLEM", f"{FP_BASE} + x.FP_N")},
                  label="fixed network cut -> the cables cut"))

    # --- broadband network gateways and the OLTs behind them ----------------------------------------------
    bngs = f"""{W}.W_BNG b JOIN {W}.W_SITE si ON si.SITE_N = b.CO_SITE_N"""
    s.append(Entity(
        "EQUIPMENT", bngs, sid("BNG", "b.BNG_N"),
        {"MANUFACTURER": "SPLIT_PART(b.MODEL, ' ', 1)", "INSTALLED_EQUIPMENT_TYPE": "b.MODEL", "EXPECTED_EQUIPMENT_TYPE": "b.MODEL",
         "INSTALLED_SERIAL_NUMBER": "'BNG' || LPAD(b.BNG_N::VARCHAR, 6, '0')", "INSTALL_STATUS": "2", "IS_REPORTING_ALARMS": "TRUE",
         "RESOURCE_FULFILLMENT_STATE": "'Em serviço'", "HARDWARE_PURPOSE": "2", "ADMINISTRATIVE_STATE": "1", "POWER_STATE": "1",
         "ADDITIONAL_INFO": "'Acessos fixos do distrito de ' || b.DISTRICT || ': CGNAT determinístico (RFC 7422) e delegação de prefixos IPv6'",
         "SERIAL_NUMBER": "'BNG' || LPAD(b.BNG_N::VARCHAR, 6, '0')",
         "PHYSICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", "45"), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "45"),
         "USAGE_STATE": "1", "ROOT_ENTITY.ID": "b.BNG_CODE", "ROOT_ENTITY.NAME": "b.BNG_CODE",
         "ROOT_ENTITY.DESCRIPTION": "b.MODEL || ' na central de ' || b.HUB_MUNICIPALITY || ' | em serviço desde ' || TO_VARCHAR(b.IN_SERVICE_DATE, 'YYYY-MM-DD')"},
        label="broadband network gateways"))
    s.append(Link("PLACE_PHYSICAL_RESOURCE_ASSOC", f"{W}.W_BNG b",
                  {"PLACE_PHYSICAL_RESOURCE_ASSOC_ID": sid("NET_PLACE_ASSOC", "b.BNG_N"), "PLACE_ID": sid("SITE", "b.CO_SITE_N"),
                   "PHYSICAL_RESOURCE_ID": sid("BNG", "b.BNG_N"), "PLACE_ROLE": "'Central de agregação'",
                   "VALID_FOR_START_DATE_TIME": "b.IN_SERVICE_DATE::TIMESTAMP_NTZ"},
                  label="gateway -> central office site"))
    s.append(Link("RESOURCE_RELATIONSHIP",
                  f"{W}.W_OLT_CHASSIS ch JOIN {W}.W_MUNI m ON m.DICOFRE = ch.DICOFRE JOIN {W}.W_BNG b ON b.DISTRICT = m.DISTRICT",
                  {"RESOURCE_RELATIONSHIP_ID": sid("PLANT_REL", "4000000000000 + ch.OLT_N"), "TYPE": "'Agregado no BNG (uplinks 2 x 10GE)'",
                   "VALID_FOR_START_DATE_TIME": "GREATEST(ch.INSTALL_DATE, b.IN_SERVICE_DATE)::TIMESTAMP_NTZ",
                   "RESOURCE_ID": sid("OLT_EQUIPMENT", "ch.OLT_N"), "RESOURCE2_ID": sid("BNG", "b.BNG_N")},
                  label="OLT -> gateway"))

    # --- IP addressing: pools, the IPv4 address and IPv6 prefix of every line ----------------------------
    pools = f"{W}.L_NET_POOL p"
    s.append(Entity(
        "NETWORK_ADDRESS_SPECIFICATION", pools, sid("ADDR_POOL", "p.POOL_N"),
        {"STATUS": "'Ativo'", "VALID_FOR_START_DATE_TIME": "p.IN_SERVICE_DATE::TIMESTAMP_NTZ", "ROOT_ENTITY.ID": "p.POOL_CODE",
         "ROOT_ENTITY.NAME": "p.RANGE_TEXT", "ROOT_ENTITY.DESCRIPTION": "p.PURPOSE || ' | ' || p.SIZE || ' endereços' "
                                                                    "|| IFF(p.FAMILY = 'IPv6', IFF(p.KIND = 'MOVEL_IPV6', ' (prefixos /64)', ' (prefixos /56)'), '')"},
        label="address pools"))
    v4 = "a.FAMILY = 'IPv4'"
    in_use = f"(a.VALID_TO IS NULL OR a.VALID_TO > {END})"
    # V4_FORMAT 1 = dotted decimal (RFC 791); prefix length as a dotted mask.
    s.append(Entity(
        "I_PV4_ADDRESS", ADDRS, sid("LINE_IPV4", "a.IP_N"),
        {"V4_FORMAT": "1", "HOST_NUMBER": "a.ADDRESS",
         "NETWORK_NUMBER": f"IFF(a.PREFIX_LEN IS NULL, a.ADDRESS, {W}.SYN_IPV4(a.BASE_INT))",
         "SUB_NET_MASK": f"IFF(a.PREFIX_LEN IS NULL, '255.255.255.255', {W}.SYN_IPV4(4294967296 - POWER(2, 32 - a.PREFIX_LEN)::NUMBER))",
         "NETWORK_ADDRESS_SPECIFICATION_ID": sid("ADDR_POOL", "a.POOL_N"),
         "IS_OPERATIONAL": in_use, "LR_STATUS": f"IFF({in_use}, 1, 0)", "SERVICE_STATE": f"IFF({in_use}, 1, 0)",
         "LOGICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", "46"), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "46"),
         "USAGE_STATE": f"IFF({in_use}, 1, 0)", "ROOT_ENTITY.ID": "'IPV4-' || a.IP_N", "ROOT_ENTITY.NAME": "a.ADDRESS",
         "ROOT_ENTITY.DESCRIPTION": "CASE a.KIND WHEN 'CGNAT' THEN 'CGNAT: endereço público ' || a.NAT_ADDRESS || ', portas ' || a.PORT_FROM || '-' || a.PORT_TO "
                                    "WHEN 'ESTATICO' THEN 'IP fixo' ELSE 'IP público a pedido do cliente' END "
                                    "|| ' | de ' || TO_VARCHAR(a.VALID_FROM, 'YYYY-MM-DD') || COALESCE(' a ' || TO_VARCHAR(a.VALID_TO, 'YYYY-MM-DD'), '')"},
        where=v4, label="IPv4 addresses of the fixed accesses"))
    s.append(Entity(
        "IP_ADDRESS", ADDRS, sid("LINE_IPV6", "a.IP_N"),
        {"HOST_NUMBER": "SPLIT_PART(a.ADDRESS, '/', 1)", "NETWORK_NUMBER": "SPLIT_PART(a.RANGE_TEXT, '/', 1)", "SUB_NET_MASK": "'/56'",
         "NETWORK_ADDRESS_SPECIFICATION_ID": sid("ADDR_POOL", "a.POOL_N"),
         "IS_OPERATIONAL": in_use, "LR_STATUS": f"IFF({in_use}, 1, 0)", "SERVICE_STATE": f"IFF({in_use}, 1, 0)",
         "LOGICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", "47"), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "47"),
         "USAGE_STATE": f"IFF({in_use}, 1, 0)", "ROOT_ENTITY.ID": "'IPV6-' || a.IP_N", "ROOT_ENTITY.NAME": "a.ADDRESS",
         "ROOT_ENTITY.DESCRIPTION": "'Prefixo IPv6 delegado (dual-stack) | de ' || TO_VARCHAR(a.VALID_FROM, 'YYYY-MM-DD') "
                                    "|| COALESCE(' a ' || TO_VARCHAR(a.VALID_TO, 'YYYY-MM-DD'), '')"},
        where="a.FAMILY = 'IPv6'", label="IPv6 prefixes of the fixed accesses"))
    s.append(Link("LOGICAL_RESOURCE_REQUIRES_PHYSICAL_RESOURCE", ADDRS,
                  {"LOGICAL_RESOURCE_ID": f"IFF({v4}, {sid('LINE_IPV4', 'a.IP_N')}, {sid('LINE_IPV6', 'a.IP_N')})",
                   "PHYSICAL_RESOURCE_ID": sid("DEVICE", "a.LINE_SEQ * 10 + a.DEV_KIND")},
                  label="access address -> customer router"))

    # --- mobile packet core: the gateways and every mobile line's data profile ------------------------
    pgws = f"""(SELECT g.*, d.DISTRICTS FROM {W}.W_PGW g
 JOIN (SELECT PGW_N, LISTAGG(DISTINCT DISTRICT, ', ') WITHIN GROUP (ORDER BY DISTRICT) AS DISTRICTS
       FROM {W}.W_MOBILE_LINE_IP GROUP BY 1) d ON d.PGW_N = g.PGW_N) g"""
    s.append(Entity(
        "EQUIPMENT", pgws, sid("PGW", "g.PGW_N"),
        {"MANUFACTURER": "SPLIT_PART(g.MODEL, ' ', 1)", "INSTALLED_EQUIPMENT_TYPE": "g.MODEL", "EXPECTED_EQUIPMENT_TYPE": "g.MODEL",
         "INSTALLED_SERIAL_NUMBER": "'PGW' || LPAD(g.PGW_N::VARCHAR, 6, '0')", "INSTALL_STATUS": "2", "IS_REPORTING_ALARMS": "TRUE",
         "RESOURCE_FULFILLMENT_STATE": "'Em serviço'", "HARDWARE_PURPOSE": "1", "ADMINISTRATIVE_STATE": "1", "POWER_STATE": "1",
         "ADDITIONAL_INFO": "'Sessões de dados móveis (APN internet e iot) dos distritos de ' || g.DISTRICTS "
                            "|| ': CGNAT móvel e prefixos IPv6 /64 para as sessões IPv4v6'",
         "SERIAL_NUMBER": "'PGW' || LPAD(g.PGW_N::VARCHAR, 6, '0')",
         "PHYSICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", "48"), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "48"),
         "USAGE_STATE": "1", "ROOT_ENTITY.ID": "g.PGW_CODE", "ROOT_ENTITY.NAME": "g.PGW_CODE",
         "ROOT_ENTITY.DESCRIPTION": "g.MODEL || ' na central de ' || g.HUB_MUNICIPALITY || ' | em serviço desde ' || TO_VARCHAR(g.IN_SERVICE_DATE, 'YYYY-MM-DD')"},
        label="mobile packet gateways"))
    s.append(Link("PLACE_PHYSICAL_RESOURCE_ASSOC", f"{W}.W_PGW g",
                  {"PLACE_PHYSICAL_RESOURCE_ASSOC_ID": sid("NET_PLACE_ASSOC", "2000000 + g.PGW_N"), "PLACE_ID": sid("SITE", "g.CO_SITE_N"),
                   "PHYSICAL_RESOURCE_ID": sid("PGW", "g.PGW_N"), "PLACE_ROLE": "'Central de núcleo de rede'",
                   "VALID_FOR_START_DATE_TIME": "g.IN_SERVICE_DATE::TIMESTAMP_NTZ"},
                  label="packet gateway -> central office site"))
    # The data profile is a set of characteristics of the line's radio access service (RFS
    # specification 1), one period per profile: a line moved to IPv4v6 gets a new period.
    s.append(Entity(
        "SERVICE_SPEC_CHARACTERISTIC", vals(["K", "NAME", "DESCR"], PROFILE_CHARS), sid("PROFILE_SPEC_CHAR", "v.K"),
        {"NAME": "v.NAME", "VALUE_TYPE": "'string'", "DESCRIPTION": "v.DESCR", "ID": "'CAR-S' || v.K", "MIN_CARDINALITY": "1",
         "MAX_CARDINALITY": "1", "EXTENSIBLE": "FALSE", "VALID_FOR_START_DATE_TIME": PROFILE_SINCE},
        label="mobile data profile characteristic specifications"))
    s.append(Entity(
        "SERVICE_SPEC_CHAR_USE", vals(["K", "NAME", "DESCR"], PROFILE_CHARS), sid("PROFILE_SPEC_CHAR_USE", "v.K"),
        {"SERVICE_SPEC_CHARACTERISTIC_ID": sid("PROFILE_SPEC_CHAR", "v.K"), "SERVICE_SPECIFICATION_ID": sid("RFS_SPEC", "1"),
         "NAME": "v.NAME", "MIN_CARDINALITY": "1", "MAX_CARDINALITY": "1", "CAN_BE_OVER_RIDDEN": "FALSE", "EXTENSIBLE": "FALSE",
         "VALID_FOR_START_DATE_TIME": PROFILE_SINCE},
        label="data profile characteristics of the radio access service"))
    s.append(Entity(
        "SERVICE_SPEC_CHARACTERISTIC_VALUE", PROFILE_VALUES, sid("PROFILE_SPEC_CHAR_VALUE", "v.K * 100 + v.J"),
        {"SERVICE_SPEC_CHARACTERISTIC_ID": sid("PROFILE_SPEC_CHAR", "v.K"), "CHARACTERISTIC_SPECIFICATION_ID": sid("PROFILE_SPEC_CHAR", "v.K"),
         "VALUE": "v.VALUE", "VALUE_TYPE": "'string'", "IS_DEFAULT": "v.J = 1 AND v.K < 3", "VALID_FOR_START_DATE_TIME": PROFILE_SINCE},
        label="allowed data profile values"))
    s.append(Entity(
        "SERVICE_CHARACTERISTIC_VALUE", PROFILES, sid("PROFILE_CHAR", "p.PROFILE_N * 10 + p.K"),
        {"SERVICE_SPEC_CHARACTERISTIC_ID": sid("PROFILE_SPEC_CHAR", "p.K"), "CHARACTERISTIC_SPECIFICATION_ID": sid("PROFILE_SPEC_CHAR", "p.K"),
         "SERVICE_SPEC_CHARACTERISTIC_VALUE_ID": sid("PROFILE_SPEC_CHAR_VALUE", "p.K * 100 + p.J"),
         "CHARACTERISTIC_SPEC_VALUE_ID": sid("PROFILE_SPEC_CHAR_VALUE", "p.K * 100 + p.J"),
         "SERVICE_SPEC_CHAR_USE_ID": sid("PROFILE_SPEC_CHAR_USE", "p.K"), "VALUE": "p.VALUE",
         "VALID_FOR_START_DATE_TIME": "p.VALID_FROM::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "p.VALID_TO::TIMESTAMP_NTZ"},
        label="mobile data profiles (APN, PDN type, gateway) per period"))
    s.append(Link("SERVICE_DESCRIBED_BY", PROFILES,
                  {"SERVICE_CHARACTERISTIC_VALUE_ID": sid("PROFILE_CHAR", "p.PROFILE_N * 10 + p.K"), "SERVICE_ID": sid("RFS", "p.LINE_SEQ")},
                  label="mobile data profile -> the line's radio access service"))

    # --- network work orders: planned works, diversions and cable repairs --------------------------------
    done = f"w.END_TS <= DATEADD(day, 1, {END}::DATE)"
    s.append(Entity(
        "WORK_ORDER", WO, sid("NET_WO", "w.NWO_N"),
        {"BUSINESS_INTERACTION.ID": "'OTR-' || w.NWO_N",
         "BUSINESS_INTERACTION.DESCRIPTION": "w.DESCRIPTION || ' | ' || w.DISTRICT || IFF(w.IS_PLANNED, ' | trabalho programado (janela 00h00-06h00)', "
                                             "' | reparação na sequência de corte')",
         "START_DATE": "w.START_TS", "END_DATE": f"IFF({done}, w.END_TS, NULL)",
         "BUSINESS_INTERACTION.STATUS": "w.STATUS",
         "REQUESTED_DELIVERY_DATE": "w.START_TS", "POSSIBLE_DELIVERY_DATE": "w.END_TS", "PROJECT_ELEMENT_ID": PROJECT_TASK},
        label="network work orders"))
    s.append(Entity(
        "WORK_ORDER_ITEM", WO, sid("NET_WO_ITEM", "w.NWO_N"),
        {"WORK_ORDER_ID": sid("NET_WO", "w.NWO_N"), "BUSINESS_INTERACTION_ID": sid("NET_WO", "w.NWO_N"),
         "ACTION": "w.ACTION", "QUANTITY": "'1'", "WORK_ORDER_ITEM.PROJECT_ELEMENT_ID": PROJECT_TASK,
         "RESOURCE_ID": f"CASE WHEN w.KIND = 'BACKHAUL' THEN {sid('PHYS_LINK', 'w.LINK_N')} WHEN w.DOMAIN = 'RADIO' THEN {sid('RACK', 'w.SITE_N')} "
                        f"WHEN w.KIND = 'ARMARIO' THEN {sid('CABINET', 'w.CABINET_N')} WHEN w.KIND = 'XGS_PON' THEN {sid('CARD', 'w.OLT_N * 100 + w.SLOT_NO')} "
                        f"WHEN w.KIND = 'FIRMWARE_OLT' THEN {sid('OLT_EQUIPMENT', 'w.OLT_N')} ELSE {sid('FIBRE_CABLE', 'w.CABLE_N')} END"},
        label="network work order items (site, backhaul link, cabinet, card, OLT or cable)"))
    # SnowTelco's own crews work on the radio sites and the OLTs' software, the contractors on the plant.
    s.append(Link("PARTY_ROLE_INVOLVED_IN_WORK_ORDER", WO,
                  {"WORK_ORDER_ID": sid("NET_WO", "w.NWO_N"),
                   "PARTY_ROLE_ID": f"IFF(w.CONTRACTOR_N IS NULL, {sid('SERVICE_PROVIDER', '1')}, {sid('WF_ORG_ROLE', 'w.CONTRACTOR_N')})"},
                  label="network work order -> crew (SnowTelco or the regional contractor)"))
    s.append(Link("BUSINESS_INTERACTION_LOCATION", WO,
                  {"BUSINESS_INTERACTION_LOCATION_ID": sid("NET_WO_LOCATION", "w.NWO_N"),
                   "LOCATION_ROLE": "CASE WHEN w.DOMAIN = 'RADIO' THEN 'Site da intervenção' WHEN w.KIND = 'FIRMWARE_OLT' THEN 'Central do OLT' "
                                    "ELSE 'Armário da área da intervenção' END",
                   "PLACE_ID": f"CASE WHEN w.DOMAIN = 'RADIO' THEN {sid('SITE', 'w.SITE_N')} WHEN w.KIND = 'FIRMWARE_OLT' THEN {sid('SITE', 'w.OLT_SITE_N')} "
                               f"ELSE {sid('CABINET_PLACE', 'w.CABINET_N')} END",
                   "BUSINESS_INTERACTION_ID": sid("NET_WO", "w.NWO_N")},
                  where="w.SITE_N IS NOT NULL OR w.CABINET_N IS NOT NULL OR w.OLT_SITE_N IS NOT NULL", label="network work order -> place"))

    # --- notices of plant works to the customers affected -------------------------------------------------
    s.append(Entity(
        "COMMON.NOTIFICATION", NOTICES, sid("WORK_NOTICE", "n.NOTICE_N"),
        {"BUSINESS_INTERACTION.ID": "'AVT-' || n.NOTICE_N", "START_DATE": "n.SENT_DATE::TIMESTAMP_NTZ", "END_DATE": "n.SENT_DATE::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.STATUS": "'Enviada'", "BUSINESS_INTERACTION.DESCRIPTION": "n.MESSAGE || ' (' || n.CHANNEL || ')'",
         "BUSINESS_INTERACTION_TYPE_ID": sid("BI_TYPE", "11")},
        label="planned-work notices"))
    s.append(Entity(
        "PARTY_INTERACTION_ROLE", NOTICES, sid("WORK_NOTICE_ROLE", "n.NOTICE_N"),
        {"BUSINESS_INTERACTION_ROLE.NAME": "'Destinatário'", "BUSINESS_INTERACTION_ID": sid("WORK_NOTICE", "n.NOTICE_N"),
         "PARTY_ID": party_sid("n"), "PARTY_ROLE_ID": sid("CUSTOMER", "n.CUST_N")},
        label="planned-work notice -> customer"))
    s.append(Link("BUSINESS_INTERACTION_REFERENCES", NOTICES,
                  {"BUSINESS_INTERACTION_ID": sid("WORK_NOTICE", "n.NOTICE_N"), "RELATED_BUSINESS_INTERACTION_ID": sid("NET_WO", "n.NWO_N")},
                  label="planned-work notice -> network work order"))

    # --- capacity alerts: the quarterly review's notice of each upgrade it decides ----------------------
    s.append(Entity(
        "CONSEQUENCE_METRIC_NOTIFICATION", ALERTS, sid("CAPACITY_ALERT", "a.ALERT_N"),
        {"METRIC_MEASURE_CONSEQUENCE_ID": sid("METRIC_CONSEQUENCE", "a.CROSS_N"),
         "ID": "'ALC-' || TO_VARCHAR(a.RAISED_ON, 'YYYYMMDD') || '-' || a.ALERT_N",
         "START_DATE": "a.RAISED_ON::TIMESTAMP_NTZ", "END_DATE": "a.RAISED_ON::TIMESTAMP_NTZ", "STATUS": "'Enviada'",
         "DESCRIPTION": "'Alerta de capacidade - ' || IFF(a.KIND = 'CELULA', 'site ', 'backhaul do site ') || a.SITE_CODE || ' (trimestre de ' "
                        "|| TO_VARCHAR(a.ORDER_Q, 'YYYY-MM') || '): ' || a.MESSAGE"},
        label="capacity alerts of the quarterly reviews (cells and backhaul)"))
    s.append(Link("BUSINESS_INTERACTION_LOCATION", ALERTS,
                  {"BUSINESS_INTERACTION_LOCATION_ID": sid("ALERT_LOCATION", "a.ALERT_N"), "LOCATION_ROLE": "'Site em análise'",
                   "PLACE_ID": sid("SITE", "a.SITE_N"), "BUSINESS_INTERACTION_ID": sid("CAPACITY_ALERT", "a.ALERT_N")},
                  label="capacity alert -> site"))
    s.append(Link("BUSINESS_INTERACTION_REFERENCES", ALERTS,
                  {"BUSINESS_INTERACTION_ID": sid("NET_WO", "a.NWO_N"), "RELATED_BUSINESS_INTERACTION_ID": sid("CAPACITY_ALERT", "a.ALERT_N")},
                  where="a.NWO_N IS NOT NULL", label="capacity upgrade work order -> its capacity alert"))
    return s
