"""Network topology: site cabinets and central-office racks, OLT chassis with their
slots, line and control cards and ports, every fibre router on its PON port, site
backhaul links (fibre or microwave), management IPv4 addresses, and the physical
resource specifications all of them follow."""
from __future__ import annotations

from sidload import Entity, Link

from .catalog import vals
from .ids import W, q, register, sid

register("topology", {"CHASSIS_POSITION": 315, "NET_ADDR_SPEC": 316, "RES_SPEC_ATTR": 317, "RES_SPEC_REL": 318,
                      "TOPO_SPEC_CHAR": 319, "TOPO_SPEC_CHAR_USE": 320, "TOPO_SPEC_CHAR_VALUE": 321, "TOPO_CHAR": 322})

SPECS = [  # n, class, code, name, vendor, model, description
    (20, "RACK", "ARM-OUT-24U", "Armário outdoor 24U", None, None, "Armário exterior de site em torre: banda base, router de site, retificador e baterias"),
    (21, "RACK", "ARM-OUT-32U", "Armário outdoor 32U", None, None, "Armário exterior de site em rooftop: banda base, router de site, retificador e baterias"),
    (22, "RACK", "BAST-42U", "Bastidor 42U de central", None, None, "Bastidor da sala de equipamentos: subbastidor OLT, repartidor ótico e distribuição -48 V"),
    (23, "CHASSIS", "MA5800-X17", "Subbastidor OLT Huawei SmartAX MA5800-X17", "Huawei", "MA5800-X17",
     "11U; 17 slots de serviço, 2 de controlo (MPLB), 2 de alimentação PILA (-48 V A/B) e 1 de interface"),
    (24, "CHASSIS", "ISAM-FX-16", "Subbastidor OLT Nokia 7360 ISAM FX-16", "Nokia", "7360 ISAM FX-16",
     "600 mm (14U); 16 slots LT e 2 slots NT; alimentação -48 V redundante (A/B)"),
    (25, "SLOT", "SLOT-SERV", "Slot de placa de serviço (PON)", None, None, "Aceita placas de linha GPON ou XGS-PON"),
    (26, "SLOT", "SLOT-CTRL", "Slot de placa de controlo e uplink", None, None, "Aceita placas de controlo redundantes (1+1)"),
    (27, "CARD", "H901GPHF", "Placa GPON 16 portas Huawei GPHF", "Huawei", "H901GPHF", "16 portas GPON (ITU-T G.984) com módulos óticos classe C+"),
    (28, "CARD", "H901XSHF", "Placa XGS-PON 16 portas Huawei XSHF", "Huawei", "H901XSHF",
     "16 portas XGS-PON 10G/10G (ITU-T G.9807.1), em coexistência com GPON na mesma árvore por filtro WDM"),
    (29, "CARD", "H901MPLB", "Placa de controlo Huawei MPLB", "Huawei", "H901MPLB", "Controlo e comutação com 4 portas uplink GE/10GE"),
    (30, "CARD", "FGLT-B", "Placa GPON 16 portas Nokia FGLT-B", "Nokia", "FGLT-B", "16 portas GPON (ITU-T G.984)"),
    (31, "CARD", "FWLT-C", "Placa Multi-PON 16 portas Nokia FWLT-C", "Nokia", "FWLT-C",
     "16 portas XGS-PON (ITU-T G.9807.1), em coexistência com GPON na mesma árvore por filtro WDM"),
    (32, "CARD", "FANT-F", "Placa de controlo Nokia FANT-F (NT)", "Nokia", "FANT-F", "Terminação de rede com 4 portas uplink 10GE SFP+"),
    (33, "PORT", "PORTA-GPON", "Porta GPON", None, None, "2,5 Gbit/s descendente e 1,25 Gbit/s ascendente, partilhada por divisores óticos"),
    (34, "PORT", "PORTA-XGSPON", "Porta XGS-PON", None, None, "10 Gbit/s simétrica, partilhada por divisores óticos"),
    (35, "PORT", "PORTA-10GE", "Porta uplink 10GE (SFP+)", None, None, "Ligação do OLT à rede de agregação IP/MPLS"),
    (36, "LINK", "BH-FIBRA", "Ligação de backhaul em fibra ótica", None, None, "Fibra monomodo entre o site e a central do concelho"),
    (37, "LINK", "BH-MW", "Ligação de backhaul por feixe hertziano", None, None, "Feixe hertziano ponto-a-ponto entre o site e a central do concelho"),
    (38, "IP", "IPV4-GESTAO", "Endereço IPv4 de gestão", None, None, "Rede de gestão (DCN) privada 10.0.0.0/8 em sub-redes /24"),
]


def rack_spec(r: str) -> str:
    return f"IFF({r}.KIND = 'SITE', IFF({r}.HEIGHT_U = 32, 21, 20), 22)"


def chassis_spec(ch: str) -> str:
    return f"IFF({ch}.MODEL LIKE 'Huawei%', 23, 24)"


def card_spec(card_type: str, ch: str) -> str:
    return f"(CASE {card_type} WHEN 'GPON' THEN 27 WHEN 'XGS-PON' THEN 28 ELSE 29 END + IFF({ch}.MODEL LIKE 'Huawei%', 0, 3))"


def port_spec(port_type: str) -> str:
    return f"CASE {port_type} WHEN 'GPON' THEN 33 WHEN 'XGS-PON' THEN 34 ELSE 35 END"


# Microwave band by hop length (usual planning practice: rain fade keeps the high bands on
# short hops). k numbers the allowed values of the band characteristic.
MW_BANDS = [(5, "80 GHz (banda E)", 3), (4, "38 GHz", 7), (3, "23 GHz", 12), (2, "18 GHz", 20), (1, "13 GHz", None)]
MW_BAND = "CASE " + " ".join(f"WHEN b.LENGTH_KM <= {km} THEN {q(n)}" for _, n, km in MW_BANDS if km) + " ELSE '13 GHz' END"
MW_BAND_K = "CASE " + " ".join(f"WHEN b.LENGTH_KM <= {km} THEN {k}" for k, _, km in MW_BANDS if km) + " ELSE 1 END"

RES_CHARS = [  # n, name, description, used by specs, allowed values (a single value is the default; none: from BH_STEPS)
    (1, "Banda de frequência", "Faixa de frequências do feixe hertziano", [37], [n for _, n, _ in sorted(MW_BANDS)]),
    (2, "Razão de divisão ótica máxima", "Maior divisão admitida na rede ótica passiva servida pela porta", [33, 34], ["1:64"]),
    (3, "Tipo de fibra", "Norma da fibra ótica do traçado", [36], ["Monomodo ITU-T G.652.D"]),
    (4, "Largura do canal", "Largura do canal consignado ao feixe hertziano (alargada nas ampliações de capacidade)", [37], []),
    (5, "Capacidade", "Débito máximo da ligação: porta de fibra, ou canal do feixe hertziano com modulação adaptativa", [36, 37], []),
]
# The capacity steps of the backhaul (02_world_69 W_BACKHAUL_STEP), numbered among the allowed
# channel widths (CH_K) and capacities (CAP_K), and each link's steps in service by the end.
CHANNEL_TXT = "IFF(s.CHANNEL_MHZ >= 1000, (s.CHANNEL_MHZ / 1000)::INT || ' GHz', s.CHANNEL_MHZ || ' MHz')"
CAPACITY_TXT = "IFF(MOD(s.CAPACITY_MBPS, 1000) = 0, (s.CAPACITY_MBPS / 1000)::INT || ' Gbit/s', s.CAPACITY_MBPS::INT || ' Mbit/s')"
STEPS = f"""(SELECT s.*, {CHANNEL_TXT} AS CHANNEL_TXT, {CAPACITY_TXT} AS CAPACITY_TXT,
        DENSE_RANK() OVER (ORDER BY s.CHANNEL_MHZ) AS CH_K, DENSE_RANK() OVER (ORDER BY s.CAPACITY_MBPS) AS CAP_K
 FROM {W}.W_BACKHAUL_STEP s)"""
BH_STEPS = f"""(SELECT b.LINK_N, b.MEDIA, s.STEP, s.CHANNEL_MHZ, s.CHANNEL_TXT, s.CAPACITY_TXT, s.CH_K, s.CAP_K,
        COALESCE(u.LIVE_ON, b.IN_SERVICE_DATE) AS FROM_D, LEAD(u.LIVE_ON) OVER (PARTITION BY b.LINK_N ORDER BY s.STEP) AS TO_D
 FROM {W}.W_BACKHAUL b
 JOIN {W}.W_BACKHAUL_LINK l ON l.LINK_N = b.LINK_N
 JOIN {STEPS} s ON s.KIND = l.STEP_KIND
 LEFT JOIN {W}.W_BACKHAUL_UPGRADE u ON u.LINK_N = b.LINK_N AND u.STEP = s.STEP AND u.LIVE_ON <= '<% end_date %>'
 WHERE s.STEP = 0 OR u.LINK_N IS NOT NULL) x"""
SPEC_RELS = [  # from spec, to spec, type
    (8, 23, "Realizado por"), (8, 24, "Realizado por"), (22, 23, "Pode conter"), (22, 24, "Pode conter"),
    (23, 25, "Contém"), (23, 26, "Contém"), (24, 25, "Contém"), (24, 26, "Contém"),
    (23, 27, "Placa suportada"), (23, 28, "Placa suportada"), (23, 29, "Placa suportada"),
    (24, 30, "Placa suportada"), (24, 31, "Placa suportada"), (24, 32, "Placa suportada"),
    (27, 33, "Contém"), (28, 34, "Contém"), (29, 35, "Contém"), (30, 33, "Contém"), (31, 34, "Contém"), (32, 35, "Contém"),
]


# Each specification is valid from its first deployment in the world model.
PRELUDE = f"""
CREATE OR REPLACE TABLE {W}.L_TOPOLOGY_SPEC AS
SELECT v.*, u.FIRST_USE
FROM {vals(["SPEC_N", "CLASS", "CODE", "NAME", "VENDOR", "MODEL", "DESCR"], SPECS)}
LEFT JOIN (
  SELECT {rack_spec('r')} AS SPEC_N, MIN(r.INSTALL_DATE) AS FIRST_USE FROM {W}.W_RACK r GROUP BY 1
  UNION ALL SELECT {chassis_spec('ch')}, MIN(ch.INSTALL_DATE) FROM {W}.W_OLT_CHASSIS ch GROUP BY 1
  UNION ALL SELECT 24 + k.K, MIN(ch.INSTALL_DATE) FROM {W}.W_OLT_CHASSIS ch, (SELECT 1 AS K UNION ALL SELECT 2) k GROUP BY 1
  UNION ALL SELECT {card_spec('c.CARD_TYPE', 'ch')}, MIN(c.INSTALL_DATE)
            FROM {W}.W_CARD c JOIN {W}.W_OLT_CHASSIS ch ON ch.OLT_N = c.OLT_N GROUP BY 1
  UNION ALL SELECT {port_spec('c.CARD_TYPE')}, MIN(c.INSTALL_DATE) FROM {W}.W_CARD c GROUP BY 1
  UNION ALL SELECT IFF(b.MEDIA = 'MW', 37, 36), MIN(b.IN_SERVICE_DATE) FROM {W}.W_BACKHAUL b GROUP BY 1
  UNION ALL SELECT 38, LEAST((SELECT MIN(IN_SERVICE_DATE) FROM {W}.W_SITE), (SELECT MIN(INSTALL_DATE) FROM {W}.W_OLT_CHASSIS))
) u ON u.SPEC_N = v.SPEC_N;
"""

RACKS = f"""{W}.W_RACK r JOIN {W}.W_SITE s ON s.SITE_N = r.SITE_N
LEFT JOIN {W}.W_OLT_CHASSIS ch ON ch.OLT_N = r.OLT_N"""


def specs() -> list:
    s: list = [PRELUDE]
    # --- physical and logical resource specifications ------------------------------------
    spec_common = {"STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "sp.FIRST_USE::TIMESTAMP_NTZ",
                   "ROOT_ENTITY.ID": "'RS-' || sp.CODE", "ROOT_ENTITY.NAME": "sp.NAME", "ROOT_ENTITY.DESCRIPTION": "sp.DESCR"}
    s.append(Entity("PHYSICAL_RESOURCE_SPEC", f"{W}.L_TOPOLOGY_SPEC sp", sid("RESOURCE_SPEC", "sp.SPEC_N"), spec_common,
                    where="sp.CLASS <> 'IP'", label="topology physical resource specifications"))
    s.append(Entity("LOGICAL_RESOURCE_SPEC", f"{W}.L_TOPOLOGY_SPEC sp", sid("RESOURCE_SPEC", "sp.SPEC_N"), spec_common,
                    where="sp.CLASS = 'IP'", label="management address specification"))
    s.append(Link("PHYSICAL_RESOURCE_SPEC_ATTRIBUTES", f"{W}.L_TOPOLOGY_SPEC sp",
                  {"PHYSICAL_RESOURCE_SPEC_ATTRIBUTES_ID": sid("RES_SPEC_ATTR", "sp.SPEC_N"), "VENDOR_NAME": "sp.VENDOR",
                   "MODEL_NUMBER": "sp.MODEL", "PHYSICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", "sp.SPEC_N")},
                  where="sp.VENDOR IS NOT NULL", label="vendor and model of chassis and card specifications"))
    s.append(Link("RESOURCE_SPECIFICATION_RELATIONSHIP", f"{vals(['A', 'B', 'T'], SPEC_RELS)} JOIN {W}.L_TOPOLOGY_SPEC sp ON sp.SPEC_N = v.B",
                  {"RESOURCE_SPECIFICATION_RELATIONSHIP_ID": sid("RES_SPEC_REL", "v.A * 100 + v.B"), "TYPE": "v.T",
                   "VALID_FOR_START_DATE_TIME": "sp.FIRST_USE::TIMESTAMP_NTZ",
                   "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "v.A"), "RESOURCE_SPECIFICATION2_ID": sid("RESOURCE_SPEC", "v.B")},
                  label="specification composition (rack -> chassis -> slots, cards -> ports)"))
    chars = [(n, name, descr) for n, name, descr, _, _ in RES_CHARS]
    uses = [(spec, n, name) for n, name, _, used, _ in RES_CHARS for spec in used]
    values = [(n, k, v, len(vs) == 1) for n, _, _, _, vs in RES_CHARS for k, v in enumerate(vs, 1)]
    s.append(Entity(
        "RESOURCE_SPEC_CHARACTERISTIC", vals(["N", "NAME", "DESCR"], chars), sid("TOPO_SPEC_CHAR", "v.N"),
        {"NAME": "v.NAME", "VALUE_TYPE": "'string'", "DESCRIPTION": "v.DESCR", "ID": "'CAR-R' || v.N", "MIN_CARDINALITY": "1",
         "MAX_CARDINALITY": "1", "EXTENSIBLE": "FALSE", "VALID_FOR_START_DATE_TIME": "'2008-01-01'::TIMESTAMP_NTZ"},
        label="resource characteristic specifications"))
    s.append(Entity(
        "RESOURCE_SPEC_CHAR_USE", f"{vals(['SPEC_N', 'N', 'NAME'], uses)} JOIN {W}.L_TOPOLOGY_SPEC sp ON sp.SPEC_N = v.SPEC_N",
        sid("TOPO_SPEC_CHAR_USE", "v.SPEC_N * 10 + v.N"),
        {"RESOURCE_SPEC_CHARACTERISTIC_ID": sid("TOPO_SPEC_CHAR", "v.N"), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "v.SPEC_N"),
         "NAME": "v.NAME", "MIN_CARDINALITY": "1", "MAX_CARDINALITY": "1", "CAN_BE_OVER_RIDDEN": "FALSE", "EXTENSIBLE": "FALSE",
         "VALID_FOR_START_DATE_TIME": "sp.FIRST_USE::TIMESTAMP_NTZ"},
        label="characteristics per resource specification"))
    s.append(Entity(
        "RESOURCE_SPEC_CHARACTERISTIC_VALUE", vals(["N", "K", "VALUE", "IS_DEF"], values), sid("TOPO_SPEC_CHAR_VALUE", "v.N * 100 + v.K"),
        {"RESOURCE_SPEC_CHARACTERISTIC_ID": sid("TOPO_SPEC_CHAR", "v.N"), "CHARACTERISTIC_SPECIFICATION_ID": sid("TOPO_SPEC_CHAR", "v.N"),
         "VALUE": "v.VALUE", "VALUE_TYPE": "'string'", "IS_DEFAULT": "v.IS_DEF",
         "VALID_FOR_START_DATE_TIME": "'2008-01-01'::TIMESTAMP_NTZ"},
        label="allowed resource characteristic values"))
    s.append(Entity(
        "RESOURCE_SPEC_CHARACTERISTIC_VALUE",
        f"""(SELECT DISTINCT 4 AS N, CH_K AS K, CHANNEL_TXT AS VALUE FROM {STEPS} WHERE CHANNEL_MHZ IS NOT NULL
 UNION ALL SELECT DISTINCT 5, CAP_K, CAPACITY_TXT FROM {STEPS}) v""",
        sid("TOPO_SPEC_CHAR_VALUE", "v.N * 100 + v.K"),
        {"RESOURCE_SPEC_CHARACTERISTIC_ID": sid("TOPO_SPEC_CHAR", "v.N"), "CHARACTERISTIC_SPECIFICATION_ID": sid("TOPO_SPEC_CHAR", "v.N"),
         "VALUE": "v.VALUE", "VALUE_TYPE": "'string'", "IS_DEFAULT": "FALSE", "VALID_FOR_START_DATE_TIME": "'2008-01-01'::TIMESTAMP_NTZ"},
        label="allowed backhaul channel widths and capacities"))

    # --- racks: an outdoor cabinet on every radio site, a 42U rack per OLT in the central office ---
    # Integer enums (ITU-T M.3100 / X.731 style): holder status 1 = occupied by an acceptable
    # equipment, 0 = empty; administrative state 1 = unlocked, 0 = locked; usage state 1 = active, 0 = idle;
    # hardware purpose 1 = radio access, 2 = fibre access; rack type 1 = outdoor cabinet, 2 = indoor rack.
    s.append(Entity(
        "RACK", RACKS, sid("RACK", "r.RACK_N"),
        {"COUNTRY": "'Portugal'", "HEIGHT_IN_US": "r.HEIGHT_U", "TYPE_OF_RACK": "r.TYPE_OF_RACK", "LOCK_PRESENT": "TRUE",
         "CABLE_MANAGEMENT_STRATEGY": "IFF(r.KIND = 'SITE', 'Entrada de cabos inferior', 'Esteira superior para fibra e energia')",
         "SERVICE_APPROACH": "IFF(r.KIND = 'SITE', 'Acesso frontal', 'Acesso frontal e traseiro')",
         "ACCEPTABLE_EQUIPMENT_TYPE_LIST": "IFF(r.KIND = 'SITE', 'Unidade de banda base; router de site; retificador e baterias; terminal de feixe hertziano', "
                                           "'Subbastidor OLT; repartidor ótico (ODF); distribuição de energia -48 V')",
         "EXPECTED_OR_INSTALLED_EQUIPMENT_REF": "ch.OLT_CODE", "HOLDER_STATUS": "1", "IS_REPORTING_ALARMS": "TRUE",
         "STATE": "'Em serviço'", "TYPE": "IFF(r.KIND = 'SITE', 'Armário outdoor', 'Bastidor interior')", "REMOVABLE": "FALSE",
         "ADDITIONAL_INFO": "IFF(r.KIND = 'SITE', s.SITE_KIND || IFF(s.HAS_GENERATOR, ' | gerador de emergência', '') "
                            "|| ' | autonomia das baterias ' || TO_VARCHAR(ROUND(s.BATTERY_HOURS, 1)) || ' h', "
                            "'Sala de equipamentos da central de ' || s.MUNICIPALITY)",
         "ADMINISTRATIVE_STATE": "1", "HARDWARE_PURPOSE": "IFF(r.KIND = 'SITE', 1, 2)",
         "COOLING_REQUIREMENTS": "IFF(r.KIND = 'SITE', 'Permutador de calor e ventilação forçada', 'Sala climatizada')",
         "PHYSICAL_ALARM_REPORTING_ENABLED": "TRUE", "HEIGHT": "r.HEIGHT_U || 'U'",
         "PHYSICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", rack_spec("r")), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", rack_spec("r")),
         "USAGE_STATE": "1", "ROOT_ENTITY.ID": "r.RACK_NAME",
         "ROOT_ENTITY.NAME": "IFF(r.KIND = 'SITE', 'Armário do site ' || s.SITE_CODE, 'Bastidor do ' || ch.OLT_CODE)",
         "ROOT_ENTITY.DESCRIPTION": "IFF(r.KIND = 'SITE', 'Armário outdoor ' || r.HEIGHT_U || 'U do site ' || s.SITE_CODE, "
                                    "'Bastidor 42U da central') || ' (' || s.MUNICIPALITY || ') | instalado em ' || TO_VARCHAR(r.INSTALL_DATE, 'YYYY-MM-DD')"},
        label="site cabinets and central-office racks"))
    s.append(Link("PLACE_PHYSICAL_RESOURCE_ASSOC", RACKS,
                  {"PLACE_PHYSICAL_RESOURCE_ASSOC_ID": sid("RACK_PLACE_ASSOC", "r.RACK_N"), "PLACE_ID": sid("SITE", "r.SITE_N"),
                   "PHYSICAL_RESOURCE_ID": sid("RACK", "r.RACK_N"),
                   "PLACE_ROLE": "IFF(r.KIND = 'SITE', 'Instalado no site', 'Sala de equipamentos da central')",
                   "VALID_FOR_START_DATE_TIME": "r.INSTALL_DATE::TIMESTAMP_NTZ"},
                  label="rack -> site"))

    # --- OLT chassis (the frame of each OLT network element) in its central-office rack -------
    # Containment uses the SID holder links: a holder sits in a composite holder (HOLDER_COMPOSITE_ID),
    # held hardware points at its holder (EQUIPMENT_HOLDER2_ID), cards sit in slots (EQUIPMENT_HOLDER_ID).
    huawei = "ch.MODEL LIKE 'Huawei%'"
    s.append(Entity(
        "CHASSIS", f"{W}.W_OLT_CHASSIS ch", sid("CHASSIS", "ch.OLT_N"),
        {"NUMBER_OF_CHASSIS_SLOTS": "ch.SERVICE_SLOTS + 2", "POWER_CORD_NUMBER": "2",
         "ACCEPTABLE_EQUIPMENT_LIST": f"IFF({huawei}, 'H901GPHF; H901TWED; H901MPLB', 'FGLT-B; FWLT-B; FANT-F')",
         "ACCEPTABLE_EQUIPMENT_TYPE_LIST": "'Placas GPON, XGS-PON e de controlo'",
         "HOLDER_STATUS": "1", "IS_REPORTING_ALARMS": "TRUE", "STATE": "'Em serviço'", "TYPE": "'Subbastidor OLT'",
         "MANUFACTURER": "SPLIT_PART(ch.MODEL, ' ', 1)", "HOLDER_COMPOSITE_ID": sid("RACK", "100000 + ch.OLT_N"),
         "HOT_SWAPPABLE": "FALSE",
         "ADDITIONAL_INFO": "ch.SERVICE_SLOTS || ' slots de serviço e 2 de controlo | XGS-PON disponível a partir de ' || TO_VARCHAR(ch.XGS_FROM, 'YYYY-MM-DD')",
         "ADMINISTRATIVE_STATE": "1", "HARDWARE_PURPOSE": "2",
         "COOLING_REQUIREMENTS": f"IFF({huawei}, 'Tabuleiro de ventiladores no topo do subbastidor', 'Unidade de ventilação do subbastidor')",
         "PHYSICAL_ALARM_REPORTING_ENABLED": "TRUE", "HEIGHT": f"IFF({huawei}, '11U', '600 mm (14U)')",
         "EQUIPMENT_HOLDER2_ID": sid("RACK", "100000 + ch.OLT_N"),
         "SERIAL_NUMBER": "'SB' || LPAD(ch.OLT_N::VARCHAR, 8, '0')",
         "MANUFACTURE_DATE": "DATEADD(day, -30 - MOD(ABS(HASH(ch.OLT_N, 'chmfg')), 150), ch.INSTALL_DATE)::TIMESTAMP_NTZ",
         "POWER_STATE": "1", "PHYSICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", chassis_spec("ch")),
         "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", chassis_spec("ch")), "USAGE_STATE": "1",
         "ROOT_ENTITY.ID": "ch.OLT_CODE || '/SB1'", "ROOT_ENTITY.NAME": "ch.MODEL",
         "ROOT_ENTITY.DESCRIPTION": "'Subbastidor do ' || ch.OLT_CODE || ' | instalado em ' || TO_VARCHAR(ch.INSTALL_DATE, 'YYYY-MM-DD')"},
        label="OLT chassis"))
    s.append(Entity(
        "CHASSIS_POSITION", f"{W}.W_OLT_CHASSIS ch", sid("CHASSIS_POSITION", "ch.OLT_N"),
        {"POSITION_IN_CHASSIS": "1", "LOCATION_IN_CHASSIS": f"IFF({huawei}, 'U3-U13', 'U3-U16')",
         "RACK_ID": sid("RACK", "100000 + ch.OLT_N"), "CHASSIS_ID": sid("CHASSIS", "ch.OLT_N"),
         "ROOT_ENTITY.ID": "ch.OLT_CODE || '-BAST01/U3'", "ROOT_ENTITY.NAME": "'Posição do subbastidor ' || ch.MODEL"},
        label="chassis position in its rack"))
    # The OLT network element (network.py) is realised by its chassis.
    s.append(Link("RESOURCE_RELATIONSHIP", f"{W}.W_OLT_CHASSIS ch",
                  {"RESOURCE_RELATIONSHIP_ID": sid("RES_REL", "1000000000000 + ch.OLT_N"), "TYPE": "'Composto por (subbastidor)'",
                   "VALID_FOR_START_DATE_TIME": "ch.INSTALL_DATE::TIMESTAMP_NTZ",
                   "RESOURCE_ID": sid("OLT_EQUIPMENT", "ch.OLT_N"), "RESOURCE2_ID": sid("CHASSIS", "ch.OLT_N")},
                  label="OLT -> chassis"))

    # --- slots: every slot of every chassis, used or empty ---------------------------------------
    # Slot purpose 1 = service (PON line card), 2 = control and uplink.
    ctrl = "sl.SLOT_NO > ch.SERVICE_SLOTS"
    slots = f"""{W}.W_SLOT sl JOIN {W}.W_OLT_CHASSIS ch ON ch.OLT_N = sl.OLT_N
LEFT JOIN {W}.L_TOPOLOGY_SPEC cs ON sl.CARD_TYPE IS NOT NULL AND cs.SPEC_N = {card_spec('sl.CARD_TYPE', 'ch')}"""
    s.append(Entity(
        "SLOT", slots, sid("SLOT", "sl.OLT_N * 100 + sl.SLOT_NO"),
        {"SLOT_NUMBER": "sl.SLOT_NO", "SLOT_PURPOSE": f"IFF({ctrl}, 2, 1)", "PURPOSE_DESCRIPTION": "sl.PURPOSE", "HAS_ADAPTER": "FALSE",
         "PHYSICAL_DESCRIPTION": f"IFF({ctrl}, 'Slot de controlo ' || IFF(sl.SLOT_NO = ch.SERVICE_SLOTS + 1, 'A', 'B'), 'Slot de serviço ' || sl.SLOT_NO)",
         "ACCEPTABLE_EQUIPMENT_LIST": f"IFF({ctrl}, IFF({huawei}, 'H901MPLB', 'FANT-F'), IFF({huawei}, 'H901GPHF; H901TWED', 'FGLT-B; FWLT-B'))",
         "ACCEPTABLE_EQUIPMENT_TYPE_LIST": f"IFF({ctrl}, 'Placa de controlo e uplink', 'Placa de linha GPON ou XGS-PON')",
         "EXPECTED_OR_INSTALLED_EQUIPMENT_REF": "cs.MODEL",
         "HOLDER_STATUS": "IFF(sl.CARD_TYPE IS NULL, 0, 1)", "STATE": "IFF(sl.CARD_TYPE IS NULL, 'Livre', 'Ocupado')",
         "TYPE": f"IFF({ctrl}, 'Slot de controlo', 'Slot de serviço')", "HOLDER_COMPOSITE_ID": sid("CHASSIS", "sl.OLT_N"),
         "ADMINISTRATIVE_STATE": "1", "HARDWARE_PURPOSE": "2",
         "PHYSICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", f"IFF({ctrl}, 26, 25)"),
         "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", f"IFF({ctrl}, 26, 25)"), "USAGE_STATE": "IFF(sl.CARD_TYPE IS NULL, 0, 1)",
         "ROOT_ENTITY.ID": "ch.OLT_CODE || '/SB1/SL' || LPAD(sl.SLOT_NO::VARCHAR, 2, '0')", "ROOT_ENTITY.NAME": "'Slot ' || sl.SLOT_NO",
         "ROOT_ENTITY.DESCRIPTION": "sl.PURPOSE || ' | ' || COALESCE('placa ' || cs.MODEL, 'livre')"},
        label="chassis slots"))

    # --- cards: PON line cards (installed shortly before their first router) and two control cards ---
    cards = f"""{W}.W_CARD c JOIN {W}.W_OLT_CHASSIS ch ON ch.OLT_N = c.OLT_N
JOIN {W}.L_TOPOLOGY_SPEC sp ON sp.SPEC_N = {card_spec('c.CARD_TYPE', 'ch')}"""
    serial = (f"IFF({huawei}, '2102', 'FH') || TO_VARCHAR(c.INSTALL_DATE, 'YYMM') || LPAD(c.OLT_N::VARCHAR, 4, '0') "
              "|| LPAD(c.SLOT_NO::VARCHAR, 2, '0')")
    control = "c.CARD_TYPE = 'CONTROL'"
    card = (
        {"SLOTS_REQUIRED": "1", "MANUFACTURER": "sp.VENDOR", "INSTALLED_EQUIPMENT_TYPE": "sp.MODEL", "EXPECTED_EQUIPMENT_TYPE": "sp.MODEL",
         "INSTALLED_SERIAL_NUMBER": serial, "INSTALL_STATUS": "2", "IS_REPORTING_ALARMS": "TRUE",
         "RESOURCE_FULFILLMENT_STATE": "'Em serviço'", "EQUIPMENT_HOLDER_ID": sid("SLOT", "c.OLT_N * 100 + c.SLOT_NO"),
         "PROTECTION_ROLE": f"IFF({control}, IFF(c.SLOT_NO = ch.SERVICE_SLOTS + 1, 'Ativa', 'Reserva'), NULL)",
         "PROTECTION_SCHEME_STATE": f"IFF({control}, 'Proteção 1+1 ativa/reserva', NULL)",
         "HOT_SWAPPABLE": "TRUE", "REMOVABLE": "TRUE", "REPLACEABLE": "TRUE",
         "ADDITIONAL_INFO": "sp.DESCR", "ADMINISTRATIVE_STATE": "1", "HARDWARE_PURPOSE": "2", "PHYSICAL_ALARM_REPORTING_ENABLED": "TRUE",
         "EQUIPMENT_HOLDER2_ID": sid("SLOT", "c.OLT_N * 100 + c.SLOT_NO"), "SERIAL_NUMBER": serial,
         "MANUFACTURE_DATE": "DATEADD(day, -30 - MOD(ABS(HASH(c.OLT_N, c.SLOT_NO, 'cardmfg')), 300), c.INSTALL_DATE)::TIMESTAMP_NTZ",
         "POWER_STATE": "1", "PHYSICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", "sp.SPEC_N"),
         "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "sp.SPEC_N"), "USAGE_STATE": "1",
         "ROOT_ENTITY.ID": "ch.OLT_CODE || '/SB1/SL' || LPAD(c.SLOT_NO::VARCHAR, 2, '0') || '/' || sp.CODE", "ROOT_ENTITY.NAME": "sp.MODEL",
         "ROOT_ENTITY.DESCRIPTION": "sp.NAME || ' | slot ' || c.SLOT_NO || ' | instalada em ' || TO_VARCHAR(c.INSTALL_DATE, 'YYYY-MM-DD')"})
    # The GPON, XGS-PON and Multi-PON line cards carry the network's ports: network cards (V5). The
    # control cards stay plain cards.
    s.append(Entity("NETWORK_CARD", cards, sid("CARD", "c.OLT_N * 100 + c.SLOT_NO"), card, where=f"NOT {control}",
                    label="PON line cards (network cards)"))
    s.append(Entity("CARD", cards, sid("CARD", "c.OLT_N * 100 + c.SLOT_NO"), card, where=control, label="control cards"))

    # --- ports: PON ports on line cards, four 10GE uplinks per control card ----------------------
    # Port type 1 = PON (optical point-to-multipoint), 2 = Ethernet uplink; IF_TYPE is the IANA
    # ifType (250 gpon, 6 ethernetCsmacd, 1 other: XGS-PON has no IANA value).
    # Vendor port names: Huawei frame/slot/port (port from 0), Nokia rack/shelf/slot/port.
    ports = f"""{W}.W_HW_PORT p JOIN {W}.W_OLT_CHASSIS ch ON ch.OLT_N = p.OLT_N
JOIN {W}.W_CARD c ON c.OLT_N = p.OLT_N AND c.SLOT_NO = p.SLOT_NO
JOIN {W}.L_TOPOLOGY_SPEC cs ON cs.SPEC_N = {card_spec('c.CARD_TYPE', 'ch')}
LEFT JOIN (SELECT OLT_N, SLOT_NO, PORT_NO, COUNT(*) AS EVER, COUNT_IF(END_DATE IS NULL) AS ACTIVE
           FROM {W}.W_ONT_PORT GROUP BY 1, 2, 3) u ON u.OLT_N = p.OLT_N AND u.SLOT_NO = p.SLOT_NO AND u.PORT_NO = p.PORT_NO"""
    pon = "p.PORT_TYPE <> '10GE uplink'"
    vpn = f"IFF({huawei}, '0/' || p.SLOT_NO || '/' || (p.PORT_NO - 1), '1/1/' || p.SLOT_NO || '/' || p.PORT_NO)"
    s.append(Entity(
        "PHYSICAL_PORT", ports, sid("PORT", "p.OLT_N * 10000 + p.SLOT_NO * 100 + p.PORT_NO"),
        {"PORT_NUMBER": "p.PORT_NO", "TYPE_OF_P_PORT": f"IFF({pon}, 1, 2)",
         "IF_TYPE": "CASE p.PORT_TYPE WHEN 'GPON' THEN 250 WHEN 'XGS-PON' THEN 1 ELSE 6 END",
         "VENDOR_PORT_NAME": vpn, "CARD_ID": sid("CARD", "p.OLT_N * 100 + p.SLOT_NO"),
         "ADDITIONAL_INFO": f"IFF({pon}, 'ONT ativos em <% end_date %>: ' || COALESCE(u.ACTIVE, 0) || ' | ONT ligados desde a instalação: ' "
                            "|| COALESCE(u.EVER, 0) || ' | divisão ótica até 1:64', 'Uplink 10GE da placa ' || cs.MODEL)",
         # Never-used PON ports stay administratively locked (0); usage 1 = has active routers, 0 = idle.
         "ADMINISTRATIVE_STATE": f"IFF({pon} AND u.EVER IS NULL, 0, 1)", "HARDWARE_PURPOSE": "2",
         "PHYSICAL_ALARM_REPORTING_ENABLED": "TRUE",
         "PHYSICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", port_spec("p.PORT_TYPE")),
         "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", port_spec("p.PORT_TYPE")),
         "USAGE_STATE": f"IFF({pon}, IFF(COALESCE(u.ACTIVE, 0) > 0, 1, 0), NULL)",
         "ROOT_ENTITY.ID": f"ch.OLT_CODE || ' ' || {vpn}", "ROOT_ENTITY.NAME": f"'Porta ' || p.PORT_TYPE || ' ' || {vpn}",
         "ROOT_ENTITY.DESCRIPTION": "'Placa ' || cs.MODEL || ' no slot ' || p.SLOT_NO || ' do ' || ch.OLT_CODE"},
        label="PON and uplink ports"))

    # --- every fibre router (products.py DEVICE) on one PON port, for the life of its line -------
    s.append(Link("RESOURCE_RELATIONSHIP", f"{W}.W_ONT_PORT op",
                  {"RESOURCE_RELATIONSHIP_ID": sid("RES_REL", "op.LINE_SEQ"), "TYPE": "'Ligado à porta PON'",
                   "VALID_FOR_START_DATE_TIME": "op.START_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "op.END_DATE::TIMESTAMP_NTZ",
                   "RESOURCE_ID": sid("DEVICE", "op.LINE_SEQ * 10 + MOD(op.DEVICE_N, 10)"),
                   "RESOURCE2_ID": sid("PORT", "op.OLT_N * 10000 + op.SLOT_NO * 100 + op.PORT_NO")},
                  label="fibre router -> PON port"))

    # --- backhaul: each radio site to its central office, fibre or microwave ----------------------
    # Media type 1 = single-mode fibre, 2 = microwave radio. The two ends are the site cabinet and
    # the central-office rack the link lands on.
    bh = f"""{W}.W_BACKHAUL b JOIN {W}.W_SITE cs ON cs.SITE_N = b.CO_SITE_N"""
    km = "TO_VARCHAR(b.LENGTH_KM::NUMBER(6, 1))"
    s.append(Entity(
        "PHYSICAL_LINK", bh, sid("PHYS_LINK", "b.LINK_N"),
        {"CURRENT_LENGTH": f"{km} || ' km'", "IS_WIRELESS": "b.MEDIA = 'MW'", "MEDIA_TYPE": "IFF(b.MEDIA = 'MW', 2, 1)",
         "PHYSICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", "IFF(b.MEDIA = 'MW', 37, 36)"),
         "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "IFF(b.MEDIA = 'MW', 37, 36)"), "USAGE_STATE": "1",
         "ROOT_ENTITY.ID": "'BH-' || b.SITE_CODE", "ROOT_ENTITY.NAME": "'Backhaul ' || b.SITE_CODE || ' - ' || cs.SITE_CODE",
         "ROOT_ENTITY.DESCRIPTION": f"IFF(b.MEDIA = 'MW', 'Feixe hertziano ' || {MW_BAND} || ', ' || {km} || ' km', "
                                    f"'Fibra ótica monomodo, ' || {km} || ' km de traçado') || ' até à central (' || cs.SITE_CODE || ')"
                                    " | em serviço desde ' || TO_VARCHAR(b.IN_SERVICE_DATE, 'YYYY-MM-DD')"},
        label="site backhaul links"))
    s.append(Link("LINK_HAS_HARDWARE", f"{W}.W_BACKHAUL b",
                  {"PHYSICAL_LINK_ID": sid("PHYS_LINK", "b.LINK_N"), "HARDWARE_ID": sid("RACK", "b.SITE_N")},
                  label="backhaul -> site cabinet"))
    s.append(Link("LINK_HAS_HARDWARE", f"{W}.W_BACKHAUL b",
                  {"PHYSICAL_LINK_ID": sid("PHYS_LINK", "b.LINK_N"), "HARDWARE_ID": sid("RACK", "b.CO_RACK_N")},
                  label="backhaul -> central-office rack"))
    # The baseband of every cell (network.py) sits in its site cabinet.
    s.append(Link("RESOURCE_RELATIONSHIP", f"{W}.W_CELL c JOIN {W}.W_SITE si ON si.SITE_N = c.SITE_N",
                  {"RESOURCE_RELATIONSHIP_ID": sid("RES_REL", "2000000000000 + c.CELL_N"), "TYPE": "'Banda base alojada no armário'",
                   "VALID_FOR_START_DATE_TIME": "si.IN_SERVICE_DATE::TIMESTAMP_NTZ",
                   "RESOURCE_ID": sid("CELL_EQUIPMENT", "c.CELL_N"), "RESOURCE2_ID": sid("RACK", "c.SITE_N")},
                  label="cell -> site cabinet"))

    # --- management IPv4 addresses: one per site cabinet and per OLT --------------------------------
    s.append(Entity(
        "NETWORK_ADDRESS_SPECIFICATION", f"{W}.L_TOPOLOGY_SPEC sp", sid("NET_ADDR_SPEC", "1"),
        {"STATUS": "'Ativo'", "VALID_FOR_START_DATE_TIME": "sp.FIRST_USE::TIMESTAMP_NTZ", "ROOT_ENTITY.ID": "'NAS-IPV4-DCN'",
         "ROOT_ENTITY.NAME": "'Plano de endereçamento IPv4 de gestão'",
         "ROOT_ENTITY.DESCRIPTION": "'Privado (RFC 1918): sites rádio em 10.32.0.0/16, OLT em 10.200.0.0/16, sub-redes /24'"},
        where="sp.SPEC_N = 38", label="management addressing plan"))
    mgmt = f"""{W}.W_MGMT_IP m
LEFT JOIN {W}.W_SITE si ON m.KIND = 'SITE' AND si.SITE_N = m.N
LEFT JOIN {W}.W_OLT_CHASSIS ch ON m.KIND = 'OLT' AND ch.OLT_N = m.N"""
    ip_id = sid("IP_ADDR", "IFF(m.KIND = 'SITE', m.N, 100000 + m.N)")
    s.append(Entity(
        "I_PV4_ADDRESS", mgmt, ip_id,
        {"HOST_NUMBER": "m.HOST", "NETWORK_NUMBER": "m.NETWORK", "SUB_NET_MASK": "'255.255.255.0'",
         "NETWORK_ADDRESS_SPECIFICATION_ID": sid("NET_ADDR_SPEC", "1"),
         "IS_OPERATIONAL": "TRUE", "LR_STATUS": "1", "SERVICE_STATE": "1",  # 1 = em uso
         "LOGICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", "38"), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "38"),
         "USAGE_STATE": "1", "ROOT_ENTITY.ID": "m.HOST",
         "ROOT_ENTITY.NAME": "'IP de gestão ' || COALESCE(si.SITE_CODE, ch.OLT_CODE)",
         "ROOT_ENTITY.DESCRIPTION": "IFF(m.KIND = 'SITE', 'Armário do site ', 'OLT ') || COALESCE(si.SITE_CODE, ch.OLT_CODE) "
                                    "|| ' | sub-rede ' || m.NETWORK || '/24'"},
        label="management IPv4 addresses"))
    s.append(Link("LOGICAL_RESOURCE_REQUIRES_PHYSICAL_RESOURCE", f"{W}.W_MGMT_IP m",
                  {"LOGICAL_RESOURCE_ID": ip_id,
                   "PHYSICAL_RESOURCE_ID": f"IFF(m.KIND = 'SITE', {sid('RACK', 'm.N')}, {sid('OLT_EQUIPMENT', 'm.N')})"},
                  label="management address -> site cabinet or OLT"))
    s.append(Link("RESOURCE_SPECIFICATION_IDENTIFIED_BY", vals(["N"], [(8,), (20,), (21,)]),
                  {"NETWORK_ADDRESS_SPECIFICATION_ID": sid("NET_ADDR_SPEC", "1"), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "v.N")},
                  label="OLT and site cabinet specifications -> management addressing"))
    # Frequency band of every microwave hop, from its length. Since V5 each value names its allowed
    # value's use on the specification (catalog_links' RESOURCE_SPEC_CHAR_VALUE_USE, code 155:
    # 1e12 + char use local n * 1000 + allowed value local n).
    def value_use(use: str, value: str) -> str:
        return f"{W}.SYN_ID(155, 1000000000000 + ({use}) * 1000 + {value})"
    s.append(Entity(
        "RESOURCE_CHARACTERISTIC_VALUE", f"{W}.W_BACKHAUL b", sid("TOPO_CHAR", "b.LINK_N * 10 + 1"),
        {"RESOURCE_ID": sid("PHYS_LINK", "b.LINK_N"), "RESOURCE_SPEC_CHARACTERISTIC_ID": sid("TOPO_SPEC_CHAR", "1"),
         "RESOURCE_SPEC_CHAR_USE_ID": sid("TOPO_SPEC_CHAR_USE", "37 * 10 + 1"),
         "RESOURCE_SPEC_CHARACTERISTIC_VALUE_ID": sid("TOPO_SPEC_CHAR_VALUE", f"100 + {MW_BAND_K}"),
         "RESOURCE_SPEC_CHAR_VALUE_USE_ID": value_use("37 * 10 + 1", f"100 + {MW_BAND_K}"),
         "CHARACTERISTIC_SPECIFICATION_ID": sid("TOPO_SPEC_CHAR", "1"),
         "CHARACTERISTIC_SPEC_VALUE_ID": sid("TOPO_SPEC_CHAR_VALUE", f"100 + {MW_BAND_K}"),
         "VALUE": MW_BAND, "VALID_FOR_START_DATE_TIME": "b.IN_SERVICE_DATE::TIMESTAMP_NTZ"},
        where="b.MEDIA = 'MW'", label="microwave link frequency bands"))
    # Channel width (microwave) and capacity (all links) of each step in service, from the day it went live.
    for n, value, k, where, what in ((4, "x.CHANNEL_TXT", "x.CH_K", "x.MEDIA = 'MW'", "microwave channel widths"),
                                     (5, "x.CAPACITY_TXT", "x.CAP_K", None, "backhaul capacities")):
        s.append(Entity(
            "RESOURCE_CHARACTERISTIC_VALUE", BH_STEPS, sid("TOPO_CHAR", f"100000000 + x.LINK_N * 100 + {n} * 10 + x.STEP"),
            {"RESOURCE_ID": sid("PHYS_LINK", "x.LINK_N"), "RESOURCE_SPEC_CHARACTERISTIC_ID": sid("TOPO_SPEC_CHAR", str(n)),
             "RESOURCE_SPEC_CHAR_USE_ID": sid("TOPO_SPEC_CHAR_USE", f"IFF(x.MEDIA = 'MW', 37, 36) * 10 + {n}"),
             "RESOURCE_SPEC_CHARACTERISTIC_VALUE_ID": sid("TOPO_SPEC_CHAR_VALUE", f"{n} * 100 + {k}"),
             "RESOURCE_SPEC_CHAR_VALUE_USE_ID": value_use(f"IFF(x.MEDIA = 'MW', 37, 36) * 10 + {n}", f"{n} * 100 + {k}"),
             "CHARACTERISTIC_SPECIFICATION_ID": sid("TOPO_SPEC_CHAR", str(n)),
             "CHARACTERISTIC_SPEC_VALUE_ID": sid("TOPO_SPEC_CHAR_VALUE", f"{n} * 100 + {k}"),
             "VALUE": value, "VALID_FOR_START_DATE_TIME": "x.FROM_D::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "x.TO_D::TIMESTAMP_NTZ"},
            where=where, label=what + " per step"))
    return s
