"""SID load module (data release V5): security detail behind the incidents: vulnerabilities, attack endpoints, threat actors, indicators and phishing (02_world_99c_security_detail).

Vulnerability management: each weakness the incidents' assessments record, and the findings of
vulnerability scans and vendor advisories on SnowTelco's network and IT (real CVEs from NVD, two
illustrative vendor findings), with their CVSS score, the assets exhibiting them (BNG, OLT, DSL
routers), the vulnerable release installed on each and its CPE name, and the fix action (patch,
firmware campaign, configuration change) that resolved them. Threat intelligence: the actors the
CSIRT attributed (groups, insiders, the subcontractor) and the incidents they were involved in,
their tools (booter service, botnets, phishing kits), and the indicators of compromise with the
technique each reveals. Events: the endpoints of the DDoS flows and of each CGNAT mapping, the
signature detections (edge IDS, mail gateway) and the phishing e-mails behind the e-mail
campaigns."""
from __future__ import annotations

from sidload import Entity, Link

from .catalog import vals
from .ids import W, register, sid
from .network_depth import ADDRS
from .network_links import TECHNIQUES, THREATS
from .security import OFFSET, PARTIES

register("security_detail", {"SD_VULN": 44, "SD_ENTITY": 45, "SD_SOFTWARE": 46, "SD_THREAT": 47, "SD_INDICATOR": 48,
                             "SD_ENDPOINT": 49, "SD_ADDRESS": 1, "SD_SIGNATURE": 2})

# Local numbers. SD_VULN: vulnerability VULN_K; score 1e12 + VULN_K; fix action 2e12 + FIX_K; patch
# 3e12 + FIX_K; CPE name 4e12 + its rank. SD_ENTITY / SD_SOFTWARE: kind * 1e10 + asset key (1 BNG_N,
# 2 OLT_N, 3 the router's DEVICE key LINE_SEQ * 10 + last digit of DEVICE_N, as sid("DEVICE") has it:
# DEVICE_N itself runs to 3e13). SD_THREAT: actor ACTOR_K, insider 1000 + SEC_N, subcontractor 2000 + ORG_N;
# tool 1e12 + TOOL_K; botnet 2e12 + BOTNET_K; indicator specification 3e12 + k; e-mail technique
# 4e12 + SEC_N; signature 5e12 + SIG_K. SD_INDICATOR: SEC_N * 1000 + IND_J. SD_ENDPOINT: CGNAT
# mapping IP_N * 10 + side (1 private, 2 public), flow 1e12 + SEC_N * 100 + EP_J. SD_ADDRESS: the
# address as an integer. SD_SIGNATURE: SEC_N * 10 + SIG_K.
T = 1000000000000
KIND_N = "CASE x.ASSET_KIND WHEN 'BNG' THEN 1 WHEN 'OLT' THEN 2 ELSE 3 END * 10000000000 + x.KEY_N"
INCIDENT = sid("SECURITY_INCIDENT", f"{OFFSET} + i.SEC_N")
EVENT = sid("SECURITY_EVENT", f"{OFFSET} + i.SEC_N")
ADDR_INT = ("(SPLIT_PART({a}, '.', 1)::NUMBER * 16777216 + SPLIT_PART({a}, '.', 2)::NUMBER * 65536 "
            "+ SPLIT_PART({a}, '.', 3)::NUMBER * 256 + SPLIT_PART({a}, '.', 4)::NUMBER)")

VULNS = f"{W}.W_SEC_VULN v"
# Each fix action with how far it got: assets fixed of those exposed, and the last day.
FIXES = f"""(SELECT v.*, a.N, a.FIXED, a.LAST_D FROM {W}.W_SEC_VULN v
 LEFT JOIN (SELECT VULN_K, COUNT(*) AS N, COUNT(FIXED_D) AS FIXED, MAX(FIXED_D) AS LAST_D FROM {W}.W_SEC_VULN_ASSET GROUP BY 1) a
   ON a.VULN_K = v.VULN_K
 WHERE v.FIX_KIND IS NOT NULL) v"""
CPES = f"(SELECT CPE, DENSE_RANK() OVER (ORDER BY CPE) AS CPE_K FROM {W}.W_SEC_VULN WHERE CPE IS NOT NULL GROUP BY CPE) c"
# The assets exhibiting a finding, with the resource each one is: BNG, OLT, the line's router.
ASSETS = f"""(SELECT x.*, v.FIX_K, v.FIX_KIND, v.PRODUCT, v.CPE,
        IFF(x.ASSET_KIND = 'ROUTER', l.LINE_SEQ * 10 + MOD(x.ASSET_N, 10), x.ASSET_N) AS KEY_N,
        CASE x.ASSET_KIND WHEN 'BNG' THEN {sid('BNG', 'x.ASSET_N')} WHEN 'OLT' THEN {sid('OLT_EQUIPMENT', 'x.ASSET_N')}
             ELSE {sid('DEVICE', 'l.LINE_SEQ * 10 + MOD(x.ASSET_N, 10)')} END AS RESOURCE_ID
 FROM {W}.W_SEC_VULN_ASSET x JOIN {W}.W_SEC_VULN v ON v.VULN_K = x.VULN_K
 LEFT JOIN {W}.W_LINE l ON l.LINE_N = x.LINE_N) x"""
# One vulnerable release per asset: the one its findings name, replaced by the upgrade that fixed it.
SOFTWARE = f"""(SELECT x.ASSET_KIND, x.KEY_N, ANY_VALUE(x.ASSET_NAME) AS ASSET_NAME, ANY_VALUE(x.RESOURCE_ID) AS RESOURCE_ID,
        MIN(x.PRODUCT) AS PRODUCT, MIN(x.CPE) AS CPE, MIN(x.EXPOSED_D) AS EXPOSED_D,
        MAX(IFF(x.FIX_KIND LIKE 'Atualização%', x.FIX_K, NULL)) AS UPGRADE_K,
        MAX(IFF(x.FIX_KIND LIKE 'Atualização%', x.FIXED_D, NULL)) AS REPLACED_D
 FROM {ASSETS} GROUP BY 1, 2) x"""
INCIDENTS = f"{W}.W_SEC_INCIDENT i"
TECH = f"(SELECT * FROM {vals(['K', 'VECTOR', 'TECH_TYPE', 'CWE', 'RESULT_KIND'], TECHNIQUES)})"
THREAT = f"(SELECT * FROM {vals(['K', 'CAUSE', 'THREAT_TYPE'], THREATS)})"
WEAK = f"(SELECT VULN_K, WEAKNESS FROM {W}.W_SEC_VULN WHERE WEAKNESS IS NOT NULL)"
REFLECTOR = "CASE i.ATTACK_VECTOR WHEN 'Inundação UDP por amplificação NTP' THEN 7 WHEN 'Inundação UDP por amplificação memcached' THEN 8 WHEN 'Inundação UDP por amplificação DNS' THEN 9 END"


def vuln_specs() -> list:
    s: list = []
    s.append(Link(
        "SECURITY_VULNERABILITY", VULNS,
        {"SECURITY_VULNERABILITY_ID": sid("SD_VULN", "v.VULN_K"), "CVE_NAME": "v.CVE", "DESCRIPTION": "v.TITLE",
         "TECHNICAL_DESCRIPTION": "CASE WHEN v.SOURCE = 'INCIDENTE' THEN 'Fraqueza registada na avaliação de ' || v.INCIDENTS || ' incidentes'"
                                  " || COALESCE('; ' || v.CWE, '') ELSE v.VENDOR || ' ' || v.PRODUCT || COALESCE('; ' || v.CWE, '')"
                                  " || COALESCE('; CVSS ' || v.CVSS || ' ' || v.CVSS_VECTOR, '') END",
         "PUBLISHED_DATE_TIME": "v.PUBLISHED_D::TIMESTAMP_NTZ", "DISCLOSURE_DATE_TIME": "v.PUBLISHED_D::TIMESTAMP_NTZ",
         "DISCOVERED_DATE_TIME": "v.DISCOVERED_D::TIMESTAMP_NTZ",
         "LAST_MODIFIED_DATE_TIME": "COALESCE(v.FIX_TO, v.DISCOVERED_D, v.PUBLISHED_D)::TIMESTAMP_NTZ",
         "REFERENCE": "CASE v.SOURCE WHEN 'NVD' THEN 'https://nvd.nist.gov/vuln/detail/' || v.CVE"
                      " WHEN 'ILUSTRATIVO' THEN 'Aviso de segurança ' || v.VENDOR || ' (constatação ilustrativa, sem CVE)'"
                      " ELSE 'Avaliação dos incidentes de segurança (CSIRT SnowTelco)' END"},
        label="vulnerabilities: CVE findings, vendor advisories and the incidents' weaknesses"))
    s.append(Link(
        "SECURITY_VULNERABILITY_SCORE", VULNS,
        {"SECURITY_VULNERABILITY_SCORE_ID": sid("SD_VULN", f"{T} + v.VULN_K"),
         "ID": "'CVSS-' || COALESCE(v.CVE, 'VUL-' || v.VULN_K)", "VULNERABILITY_SCORE": "v.CVSS",
         "DESCRIPTION": "IFF(v.CVSS_VECTOR LIKE 'CVSS:%', 'CVSS v' || SUBSTR(v.CVSS_VECTOR, 6, 3), 'CVSS v2') || ' pontuação base ' || v.CVSS"
                        " || ' (' || v.CVSS_VECTOR || '): ' || COALESCE(v.CVE, v.PRODUCT)"
                        " || IFF(v.SOURCE = 'NVD', ' (NVD)', ' (estimativa interna)')",
         "DATE": "COALESCE(IFF(v.SOURCE = 'NVD', v.PUBLISHED_D, v.DISCOVERED_D), v.PUBLISHED_D)::TIMESTAMP_NTZ"},
        where="v.CVSS IS NOT NULL", label="CVSS base scores (NVD's for real CVEs)"))
    s.append(Link("PATCH", VULNS, {"PATCH_ID": sid("SD_VULN", f"{3 * T} + v.FIX_K")},
                  where="v.PATCH IS NOT NULL AND v.FIX_KIND IS NOT NULL", label="vendor releases applied as patches"))
    s.append(Link(
        "SECURITY_VULNERABILITY_FIX_ACTION", FIXES,
        {"SECURITY_VULNERABILITY_FIX_ACTION_ID": sid("SD_VULN", f"{2 * T} + v.FIX_K"), "ID": "'COR-' || LPAD(v.FIX_K::VARCHAR, 3, '0')",
         "FIX_ACTION_TYPE": "v.FIX_KIND", "DESCRIPTION": "v.FIX_TEXT",
         "EFFECTIVENESS": "CASE WHEN v.N IS NULL THEN 'Eficaz: aplicada em ' || TO_VARCHAR(v.FIX_TO, 'YYYY-MM-DD')"
                          " WHEN v.FIXED = v.N THEN 'Eficaz: ' || v.N || ' de ' || v.N || ' equipamentos corrigidos até ' || TO_VARCHAR(v.LAST_D, 'YYYY-MM-DD')"
                          " ELSE 'Parcial: ' || v.FIXED || ' de ' || v.N || ' equipamentos corrigidos até ' || TO_VARCHAR(v.LAST_D, 'YYYY-MM-DD')"
                          " || '; os restantes foram retirados ou não estiveram ligados' END",
         "NOTES": "'Janela de ' || TO_VARCHAR(v.FIX_FROM, 'YYYY-MM-DD') || ' a ' || TO_VARCHAR(v.FIX_TO, 'YYYY-MM-DD') || COALESCE('; versão ' || v.PATCH, '')",
         "PATCH_ID": f"IFF(v.PATCH IS NULL, NULL, {sid('SD_VULN', f'{2 * T} + v.FIX_K + {T}')})"},
        label="fix actions: configuration changes, software and firmware updates"))
    s.append(Link("SECURITY_VULNERABILITY_RESOLVED_BY", VULNS,
                  {"SECURITY_VULNERABILITY_ID": sid("SD_VULN", "v.VULN_K"), "SECURITY_VULNERABILITY_FIX_ACTION_ID": sid("SD_VULN", f"{2 * T} + v.FIX_K")},
                  where="v.FIX_K IS NOT NULL", label="vulnerability -> the fix action that resolved it"))
    s.append(Link("COMMON_PLATFORM_ENUMERATION", CPES,
                  {"COMMON_PLATFORM_ENUMERATION_ID": sid("SD_VULN", f"{4 * T} + c.CPE_K"), "CPE_NAME": "c.CPE"},
                  label="CPE 2.3 names of the vulnerable products"))
    # The exposed assets as security entities (no incident), their vulnerable release, and the links.
    s.append(Entity("RESOURCE_SECURITY_ENTITY", SOFTWARE, sid("SD_ENTITY", KIND_N), {"RESOURCE_SECURITY_ENTITY.RESOURCE_ID": "x.RESOURCE_ID"},
                    label="assets exhibiting a finding (Nokia BNGs, OLTs, ZTE DSL routers)"))
    s.append(Link("SECURITY_ENTITY_EXHIBITS", ASSETS,
                  {"SECURITY_VULNERABILITY_ID": sid("SD_VULN", "x.VULN_K"), "SECURITY_ENTITY_ID": sid("SD_ENTITY", KIND_N)},
                  label="asset -> finding it exhibits"))
    s.append(Link("SECURITY_VULNERABILITY_FIX_ACTION_APPLIES_TO", ASSETS,
                  {"SECURITY_VULNERABILITY_FIX_ACTION_ID": sid("SD_VULN", f"{2 * T} + x.FIX_K"), "SECURITY_ENTITY_ID": sid("SD_ENTITY", KIND_N)},
                  where="x.FIXED_D IS NOT NULL AND x.FIX_K IS NOT NULL", label="fix action -> the assets it was applied to"))
    s.append(Entity(
        "SECURITY_VULNERABILITY_SOFTWARE", f"{SOFTWARE} JOIN {CPES} ON c.CPE = x.CPE", sid("SD_SOFTWARE", KIND_N),
        {"SECURITY_VULNERABILITY_SOFTWARE.SECURITY_VULNERABILITY_FIX_ACTION_ID": f"IFF(x.UPGRADE_K IS NULL, NULL, {sid('SD_VULN', f'{2 * T} + x.UPGRADE_K')})",
         "INSTALLED_SOFTWARE.RESOURCE2_ID": "x.RESOURCE_ID", "COMMON_PLATFORM_ENUMERATION_ID": sid("SD_VULN", f"{4 * T} + c.CPE_K"),
         "IS_OPERATIONAL": "x.REPLACED_D IS NULL", "ROOT_ENTITY.ID": "'SWV-' || x.ASSET_KIND || '-' || x.KEY_N", "ROOT_ENTITY.NAME": "x.PRODUCT",
         "ROOT_ENTITY.DESCRIPTION": "'Instalado em ' || x.ASSET_NAME || '; vulnerável desde a constatação de ' || TO_VARCHAR(x.EXPOSED_D, 'YYYY-MM-DD')"
                                    " || COALESCE('; substituído em ' || TO_VARCHAR(x.REPLACED_D, 'YYYY-MM-DD'), '')"},
        label="vulnerable releases installed on the exposed assets"))
    s.append(Link("SOFTWARE_VULNERABLE_TO_SECURITY_VULNERABILITY", ASSETS,
                  {"SECURITY_VULNERABILITY_SOFTWARE_ID": sid("SD_SOFTWARE", KIND_N), "SECURITY_VULNERABILITY_ID": sid("SD_VULN", "x.VULN_K")},
                  label="installed release -> finding it is vulnerable to"))
    return s


def incident_specs() -> list:
    """What each incident's event exposes and what each technique takes advantage of; who exhibits
    the incidents' weaknesses (W2's resource entities of network_links, the customers affected)."""
    s: list = []
    s.append(Link("SECURITY_EVENT_EXPOSES",
                  f"""(SELECT i.SEC_N, w.VULN_K FROM {INCIDENTS} JOIN {WEAK} w ON w.WEAKNESS = i.WEAKNESS
  UNION ALL SELECT i.SEC_N, {REFLECTOR} FROM {INCIDENTS} WHERE i.EVENT_KEY IS NULL AND {REFLECTOR} IS NOT NULL) i""",
                  {"SECURITY_EVENT_ID": EVENT, "SECURITY_VULNERABILITY_ID": sid("SD_VULN", "i.VULN_K")},
                  label="incident event -> the weakness (and the reflectors' CVE) it exposed"))
    s.append(Link("SECURITY_THREAT_TECHNIQUE_TAKES_ADVANTAGE_OF",
                  f"""(SELECT DISTINCT t.K, w.VULN_K FROM {INCIDENTS} JOIN {TECH} t ON t.VECTOR = i.ATTACK_VECTOR JOIN {WEAK} w ON w.WEAKNESS = i.WEAKNESS
  UNION SELECT DISTINCT t.K, {REFLECTOR} FROM {INCIDENTS} JOIN {TECH} t ON t.VECTOR = i.ATTACK_VECTOR WHERE {REFLECTOR} IS NOT NULL) x""",
                  {"SECURITY_THREAT_TECHNIQUE_ID": sid("NL_SECURITY", "x.K"), "SECURITY_VULNERABILITY_ID": sid("SD_VULN", "x.VULN_K")},
                  label="technique -> the weaknesses and CVEs it takes advantage of"))
    cells = f"""(SELECT {sid('NL_SECURITY', '3000000000000 + i.SEC_N * 100 + c.CELL_N - c.SITE_N * 100')} AS ENTITY_ID, w.VULN_K
  FROM {INCIDENTS} JOIN {W}.W_CELL c ON c.SITE_N = i.SITE_N AND c.START_DATE <= i.STARTED_TS::DATE JOIN {WEAK} w ON w.WEAKNESS = i.WEAKNESS
  UNION ALL SELECT {sid('NL_SECURITY', '3000000000000 + i.SEC_N * 100 + 99')}, w.VULN_K
  FROM {INCIDENTS} JOIN {W}.W_BACKHAUL b ON b.SITE_N = i.SITE_N JOIN {WEAK} w ON w.WEAKNESS = i.WEAKNESS WHERE i.CAUSE LIKE '%transmissão%'
  UNION SELECT {sid('NL_SECURITY', '4000000000000 + i.SEC_N * 1000 + 1')}, w.VULN_K
  FROM {INCIDENTS} JOIN {ADDRS} ON a.CUST_N = i.TARGET_CUST_N AND a.FAMILY = 'IPv4' AND a.VALID_FROM <= i.STARTED_TS::DATE
   AND COALESCE(a.VALID_TO, '9999-12-31') > i.STARTED_TS::DATE JOIN {WEAK} w ON w.WEAKNESS = i.WEAKNESS
  UNION ALL SELECT {sid('SECURITY_RELATED_PARTY', f'{OFFSET} + r.RP_N')}, w.VULN_K
  FROM {PARTIES} JOIN {INCIDENTS} ON i.SEC_N = r.SEC_N JOIN {WEAK} w ON w.WEAKNESS = i.WEAKNESS
  WHERE r.CUST_N IS NOT NULL AND i.CATEGORY = 'ACESSO_INDEVIDO') x"""
    s.append(Link("SECURITY_ENTITY_EXHIBITS", cells,
                  {"SECURITY_VULNERABILITY_ID": sid("SD_VULN", "x.VULN_K"), "SECURITY_ENTITY_ID": "x.ENTITY_ID"},
                  label="incident entities -> weakness: failed sites' cells and backhaul, DDoS targets' addresses, customers whose accounts were taken"))
    return s


def threat_specs() -> list:
    s: list = []
    actor = sid("SD_THREAT", "COALESCE(a.ACTOR_K, IFF(a.AGENT_N IS NOT NULL, 1000 + a.SEC_N, 2000 + a.ORG_N))")
    first = f"(SELECT ACTOR_K, MIN(SEC_N) AS SEC_N FROM {W}.W_SEC_ATTRIB WHERE ACTOR_K IS NOT NULL GROUP BY 1) f"
    s.append(Link(
        "SECURITY_THREAT_ACTOR", f"{W}.W_SEC_ACTOR t JOIN {first} ON f.ACTOR_K = t.ACTOR_K",
        {"SECURITY_THREAT_ACTOR_ID": sid("SD_THREAT", "t.ACTOR_K"), "MOTIVE": "t.MOTIVE", "REFERENCE": "t.NAME || ' | ' || t.REFERENCE",
         "SECURITY_INCIDENT_ASSESSMENT_ID": sid("SEC_ASSESSMENT", "f.SEC_N")},
        label="threat actors attributed by the CSIRT (groups)"))
    people = f"""(SELECT 1000 + a.SEC_N AS N, {sid('CC_REP', 'a.AGENT_N')} AS ROLE_ID, a.SEC_N,
        'Interesse pessoal: consultas a dados de clientes sem motivo de serviço' AS MOTIVE,
        'Colaborador do apoio ao cliente SnowTelco (n.º ' || g.STAFF_NO || '); processo disciplinar' AS REF
  FROM {W}.W_SEC_ATTRIB a JOIN {W}.W_CARE_AGENT g ON g.AGENT_N = a.AGENT_N
  UNION ALL
  SELECT 2000 + a.ORG_N, {sid('SUPPLIER_ROLE', 'a.ORG_N')}, MIN(a.SEC_N), 'Sem intenção maliciosa: erro humano no subcontratante',
         'Subcontratante ' || ANY_VALUE(o.NAME) || ': ' || COUNT(*) || ' violações de dados'
  FROM {W}.W_SEC_ATTRIB a JOIN {W}.W_EXT_ORG o ON o.ORG_N = a.ORG_N GROUP BY a.ORG_N) x"""
    s.append(Entity(
        "PARTY_ROLE_SECURITY_THREAT_ACTOR", people, sid("SD_THREAT", "x.N"),
        {"PARTY_ROLE_ID": "x.ROLE_ID", "MOTIVE": "x.MOTIVE", "REFERENCE": "x.REF", "SECURITY_INCIDENT_ASSESSMENT_ID": sid("SEC_ASSESSMENT", "x.SEC_N")},
        label="threat actors that are party roles: the employees misusing the CRM, the subcontractor"))
    s.append(Link("SECURITY_THREAT_ACTOR_INVOLVED_IN", f"{W}.W_SEC_ATTRIB a",
                  {"SECURITY_INCIDENT_ID": sid("SECURITY_INCIDENT", f"{OFFSET} + a.SEC_N"), "SECURITY_THREAT_ACTOR_ID": actor},
                  label="threat actor -> incidents it was involved in"))
    tools = f"""(SELECT t.*, ac.NAME AS ACTOR_NAME, f.IND_N FROM {W}.W_SEC_TOOL t JOIN {W}.W_SEC_ACTOR ac ON ac.ACTOR_K = t.ACTOR_K
  LEFT JOIN (SELECT a.ACTOR_K, MIN(d.SEC_N * 1000 + d.IND_J) AS IND_N FROM {W}.W_SEC_ATTRIB a JOIN {W}.W_SEC_INDICATOR d ON d.SEC_N = a.SEC_N
             GROUP BY 1) f ON f.ACTOR_K = t.ACTOR_K) t"""
    tool = {"SECURITY_THREAT_TOOL.UNAUTHORIZED_RESULTS": "t.RESULTS",
            "SECURITY_THREAT_TOOL.SECURITY_THREAT_ACTOR_ID": sid("SD_THREAT", "t.ACTOR_K"),
            "SECURITY_THREAT_TOOL.SECURITY_THREAT_INDICATOR_ID": sid("SD_INDICATOR", "t.IND_N"),
            "ROOT_ENTITY.ID": "'FER-' || LPAD(t.TOOL_K::VARCHAR, 2, '0')", "ROOT_ENTITY.NAME": "t.NAME",
            "ROOT_ENTITY.DESCRIPTION": "'Ferramenta atribuída a: ' || t.ACTOR_NAME"}
    s.append(Entity("SECURITY_THREAT_TOOL", tools, sid("SD_THREAT", f"{T} + t.TOOL_K"), tool,
                    where="t.BOTNET_K IS NULL", label="threat tools: booter service, phishing kits, credential-stuffing tool"))
    s.append(Entity("BOTNET_SECURITY_THREAT_TOOL", tools, sid("SD_THREAT", f"{T} + t.TOOL_K"),
                    dict(tool, BOTNET_ID=sid("SD_THREAT", f"{2 * T} + t.BOTNET_K")),
                    where="t.BOTNET_K IS NOT NULL", label="botnets as threat tools (IoT botnet, residential proxies)"))
    s.append(Link("BOTNET", f"{W}.W_SEC_TOOL t", {"BOTNET_ID": sid("SD_THREAT", f"{2 * T} + t.BOTNET_K")},
                  where="t.BOTNET_K IS NOT NULL", label="botnets"))
    return s


IND_SPECS = [  # k, W_SEC_INDICATOR.KIND, name, description
    (1, "DOMINIO", "Domínio semelhante", "Domínio registado para imitar a SnowTelco, retirado a pedido do CSIRT"),
    (2, "URL", "Ligação maliciosa", "Endereço da página falsa para onde as mensagens levavam"),
    (3, "EMAIL", "Endereço de remetente", "Remetente das mensagens de phishing por e-mail"),
    (4, "SMS_REMETENTE", "Remetente de SMS", "Identificador alfanumérico falsificado nas mensagens SMS"),
    (5, "IPV4", "Endereço IP de origem", "Um dos cinco endereços que mais tráfego enviaram no ataque (refletor, bot ou proxy residencial)"),
]
INDICATORS = f"""(SELECT d.*, sp.K AS SPEC_K, th.K AS THREAT_K, t.K AS TECH_K,
        'INC-SEG-' || TO_VARCHAR(i.DETECTED_TS, 'YYYY') || '-' || LPAD(i.SEC_N::VARCHAR, 4, '0') AS INCIDENT_NUMBER
 FROM {W}.W_SEC_INDICATOR d JOIN {W}.W_SEC_INCIDENT i ON i.SEC_N = d.SEC_N
 JOIN (SELECT * FROM {vals(['K', 'KIND', 'NAME', 'DESCR'], IND_SPECS)}) sp ON sp.KIND = d.KIND
 LEFT JOIN {THREAT} th ON th.CAUSE = i.CAUSE LEFT JOIN {TECH} t ON t.VECTOR = i.ATTACK_VECTOR) d"""
NAT = f"(SELECT ip.*, k.SIDE FROM {W}.W_LINE_IP ip CROSS JOIN (SELECT 1 AS SIDE UNION ALL SELECT 2) k WHERE ip.KIND = 'CGNAT') ip"
FLOW = f"{W}.W_SEC_ENDPOINT p"
# Addresses not yet in SID: the CGNAT's shared public addresses, and those the floods came from or hit.
ADDRESSES = f"""(SELECT ADDRESS, MIN(K) AS K, ANY_VALUE(ROLE) AS ROLE FROM (
   SELECT DISTINCT NAT_ADDRESS AS ADDRESS, 1 AS K, NULL AS ROLE FROM {W}.W_LINE_IP WHERE KIND = 'CGNAT'
   UNION ALL SELECT ADDRESS, IFF(ADDRESS LIKE '198.19.250.%', 2, 3), ROLE FROM {W}.W_SEC_ENDPOINT WHERE IP_N IS NULL OR IP_KIND = 'CGNAT')
 GROUP BY ADDRESS) x"""


def event_specs() -> list:
    s: list = []
    s.append(Entity(
        "SECURITY_THREAT_INDICATOR_SPECIFICATION", vals(["K", "KIND", "NAME", "DESCR"], IND_SPECS), sid("SD_THREAT", f"{3 * T} + v.K"),
        {"ENTITY_SPECIFICATION.STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "'<% start_date %>'::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'ESP-IOC-' || v.KIND", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
        label="kinds of indicator the CSIRT tracks"))
    s.append(Entity(
        "SECURITY_THREAT_INDICATOR", INDICATORS, sid("SD_INDICATOR", "d.SEC_N * 1000 + d.IND_J"),
        {"SECURITY_THREAT_ID": sid("NL_SECURITY", f"{T} + d.THREAT_K"),
         "SECURITY_THREAT_INDICATOR_SPECIFICATION_ID": sid("SD_THREAT", f"{3 * T} + d.SPEC_K"),
         "ROOT_ENTITY.ID": "'IOC-' || LPAD(d.SEC_N::VARCHAR, 4, '0') || '-' || LPAD(d.IND_J::VARCHAR, 3, '0')",
         "ROOT_ENTITY.NAME": "d.VALUE || COALESCE(':' || d.PORT, '')",
         "ROOT_ENTITY.DESCRIPTION": "d.INCIDENT_NUMBER || ': visto de ' || TO_VARCHAR(d.FIRST_SEEN_TS, 'YYYY-MM-DD HH24:MI') || ' a '"
                                    " || TO_VARCHAR(d.LAST_SEEN_TS, 'YYYY-MM-DD HH24:MI')"},
        label="indicators of compromise: look-alike domains, links, senders, top source addresses"))
    s.append(Link("SECURITY_THREAT_INDICATOR_DESCRIBES", INDICATORS,
                  {"SECURITY_THREAT_TECHNIQUE_ID": sid("NL_SECURITY", "d.TECH_K"), "SECURITY_THREAT_INDICATOR_ID": sid("SD_INDICATOR", "d.SEC_N * 1000 + d.IND_J")},
                  where="d.TECH_K IS NOT NULL", label="indicator -> the technique it reveals"))
    s.append(Entity(
        "EMAIL_SECURITY_THREAT_TECHNIQUE",
        f"{W}.W_SEC_PHISH_EMAIL e JOIN {W}.W_SEC_INCIDENT i ON i.SEC_N = e.SEC_N JOIN {W}.W_SEC_ATTRIB a ON a.SEC_N = e.SEC_N",
        sid("SD_THREAT", f"{4 * T} + e.SEC_N"),
        {"SECURITY_THREAT_TECHNIQUE.TYPE": "'Engenharia social'", "CWE_USED": "IFF(i.CATEGORY = 'PHISHING', NULL, 'CWE-308')",
         "UNAUTHORIZED_RESULTS": "IFF(i.CATEGORY = 'PHISHING', e.REPORTS || ' denúncias de clientes; ' || i.DOMAINS_REMOVED || ' domínios removidos',"
                                 " 'Caixa de correio de colaborador comprometida; ' || i.SUBJECTS_AFFECTED || ' titulares afetados')",
         "SECURITY_THREAT_ACTOR_ID": sid("SD_THREAT", "a.ACTOR_K"),
         "ROOT_ENTITY.ID": "'TEC-EML-' || LPAD(e.SEC_N::VARCHAR, 4, '0')", "ROOT_ENTITY.NAME": "e.SUBJECT",
         "ROOT_ENTITY.DESCRIPTION": "'De ' || e.SENDER || '; ligação ' || e.LINK || '; visto de ' || TO_VARCHAR(e.FIRST_SEEN_TS, 'YYYY-MM-DD HH24:MI')"
                                    " || ' a ' || TO_VARCHAR(e.LAST_SEEN_TS, 'YYYY-MM-DD HH24:MI')"},
        label="the phishing e-mails (customer refund lures, staff credential lures)"))
    # --- signature detections --------------------------------------------------------------------
    s.append(Link("SECURITY_SIGNATURE", f"{W}.W_SEC_SIGNATURE g", {"SECURITY_SIGNATURE_ID": sid("SD_THREAT", f"{5 * T} + g.SIG_K")},
                  label="detection signatures (edge IDS rules, mail gateway URL reputation)"))
    sig = sid("SD_SIGNATURE", "x.SEC_N * 10 + x.SIG_K")
    s.append(Entity(
        "SIGNATURE_SECURITY_EVENT",
        f"{W}.W_SEC_SIGNATURE_EVENT x JOIN {W}.W_SEC_SIGNATURE g ON g.SIG_K = x.SIG_K JOIN {W}.W_SEC_INCIDENT i ON i.SEC_N = x.SEC_N", sig,
        {"SECURITY_SIGNATURE_ID": sid("SD_THREAT", f"{5 * T} + x.SIG_K"), "DATA_FLOW_DIRECTION": "x.DIRECTION",
         "NUMBER_OF_BYTES": "x.BYTES", "NUMBER_OF_PACKETS": "x.PACKETS",
         "PACKET_CAPTURE_DATA": "IFF(x.SIG_K = 6, NULL, 'amostragem 1:1000 no IDS de fronteira')",
         "COMMENTS": "g.SENSOR || ': ' || g.NAME", "SECURITY_EVENT.VALID_FOR_START_DATE_TIME": "x.TS",
         "SECURITY_EVENT.VALID_FOR_END_DATE_TIME": "x.TS",
         "EVENT_SPECIFICATION_ID": sid("SEC_EVENT_SPEC", "IFF(i.CATEGORY = 'DDOS', 2, 5)"),
         "ROOT_ENTITY.ID": "'DET-' || LPAD(x.SEC_N::VARCHAR, 4, '0') || '-' || x.SIG_K", "ROOT_ENTITY.NAME": "g.NAME",
         "ROOT_ENTITY.DESCRIPTION": "g.SENSOR"},
        label="signature detections: reflected floods at the edge IDS, phishing at the mail gateway"))
    s.append(Link("SECURITY_EVENT_IS_PART_OF", f"{W}.W_SEC_SIGNATURE_EVENT x",
                  {"SECURITY_INCIDENT_ID": sid("SECURITY_INCIDENT", f"{OFFSET} + x.SEC_N"), "SECURITY_EVENT_ID": sig},
                  label="signature detection -> its incident"))
    # --- endpoints: CGNAT mappings and DDoS flows -------------------------------------------------
    s.append(Link("SECURITY_EVENT_END_POINT", NAT,
                  {"SECURITY_EVENT_END_POINT_ID": sid("SD_ENDPOINT", "ip.IP_N * 10 + ip.SIDE"),
                   "END_POINT_ROLE": "IFF(ip.SIDE = 1, 'Interno: endereço privado da linha', 'Externo: endereço público partilhado, portas ' || ip.PORT_FROM || '-' || ip.PORT_TO)",
                   "PORT": "IFF(ip.SIDE = 2, ip.PORT_FROM, NULL)", "NAT_SECURITY_EVENT_ID": sid("NL_NAT_EVENT", "ip.IP_N")},
                  label="CGNAT mapping endpoints (private and public side)"))
    flow_ep = sid("SD_ENDPOINT", f"{T} + p.SEC_N * 100 + p.EP_J")
    s.append(Link("SECURITY_EVENT_END_POINT", FLOW,
                  {"SECURITY_EVENT_END_POINT_ID": flow_ep, "END_POINT_ROLE": "p.ROLE", "PORT": "p.PORT"},
                  label="DDoS flow endpoints (target and top sources)"))
    s.append(Link("SECURITY_EVENT_END_POINTS_INVOLVED_IN_NET_FLOW_SECURITY_EVENT", FLOW,
                  {"SECURITY_EVENT_END_POINT_ID": flow_ep, "NET_FLOW_SECURITY_EVENT_ID": sid("SECURITY_EVENT", f"{OFFSET} + p.SEC_N")},
                  label="DDoS flow -> its endpoints"))
    s.append(Link("SECURITY_EVENT_END_POINT_INVOLVED_IN_SIGNATURE_EVENT",
                  f"{W}.W_SEC_SIGNATURE_EVENT x JOIN {FLOW} ON p.SEC_N = x.SEC_N AND p.EP_J IN (0, 1)",
                  {"SECURITY_EVENT_END_POINT_ID": flow_ep, "SIGNATURE_SECURITY_EVENT_ID": sig},
                  label="IDS detection -> the target and the top reflector"))
    addr = ADDR_INT.format(a="x.ADDRESS")
    s.append(Entity(
        "I_PV4_ADDRESS", ADDRESSES, sid("SD_ADDRESS", addr),
        {"V4_FORMAT": "1", "HOST_NUMBER": "x.ADDRESS", "NETWORK_NUMBER": "x.ADDRESS", "SUB_NET_MASK": "'255.255.255.255'",
         "IS_OPERATIONAL": "x.K < 3", "LR_STATUS": "IFF(x.K < 3, 1, 0)", "SERVICE_STATE": "IFF(x.K < 3, 1, 0)", "USAGE_STATE": "IFF(x.K < 3, 1, 0)",
         "LOGICAL_RESOURCE_SPEC_ID": f"IFF(x.K = 1, {sid('RESOURCE_SPEC', '46')}, NULL)", "RESOURCE_SPECIFICATION_ID": f"IFF(x.K = 1, {sid('RESOURCE_SPEC', '46')}, NULL)",
         "ROOT_ENTITY.ID": "CASE x.K WHEN 1 THEN 'IPV4-NAT-' WHEN 2 THEN 'IPV4-SRV-' ELSE 'IPV4-EXT-' END || " + addr, "ROOT_ENTITY.NAME": "x.ADDRESS",
         "ROOT_ENTITY.DESCRIPTION": "CASE x.K WHEN 1 THEN 'Endereço público do CGNAT dos BNG, partilhado por blocos de portas'"
                                    " WHEN 2 THEN IFF(x.ADDRESS LIKE '%.10', 'Portal Cliente e App Snow', 'Resolvedor DNS anycast da SnowTelco')"
                                    " ELSE 'Endereço externo observado em ataques DDoS (' || x.ROLE || '; intervalo de documentação RFC 5737)' END"},
        label="IPv4 addresses the endpoints need: CGNAT public, SnowTelco services, attack sources"))
    s.append(Link("IP_ADDRESS_ASSIGNED_TO_SECURITY_EVENT_END_POINT", NAT,
                  {"IP_ADDRESS_ID": f"IFF(ip.SIDE = 1, {sid('LINE_IPV4', 'ip.IP_N')}, {sid('SD_ADDRESS', ADDR_INT.format(a='ip.NAT_ADDRESS'))})",
                   "SECURITY_EVENT_END_POINT_ID": sid("SD_ENDPOINT", "ip.IP_N * 10 + ip.SIDE")},
                  label="CGNAT endpoint -> the line's private address or the shared public address"))
    s.append(Link("IP_ADDRESS_ASSIGNED_TO_SECURITY_EVENT_END_POINT", FLOW,
                  {"IP_ADDRESS_ID": f"IFF(p.IP_N IS NOT NULL AND p.IP_KIND <> 'CGNAT', {sid('LINE_IPV4', 'p.IP_N')}, {sid('SD_ADDRESS', ADDR_INT.format(a='p.ADDRESS'))})",
                   "SECURITY_EVENT_END_POINT_ID": flow_ep},
                  label="DDoS flow endpoint -> its address"))
    return s


def specs() -> list:
    return vuln_specs() + incident_specs() + threat_specs() + event_specs()
