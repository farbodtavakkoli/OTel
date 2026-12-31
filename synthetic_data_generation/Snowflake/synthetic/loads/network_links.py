"""SID load module (data release V5): network, inventory, assurance and security facts the data already
holds. Each alarm's managed object, and the mains failure under an event's later power alarms; the
planned and live capacity of the quarterly upgrades; the radio-site and aggregation roles of the
sites; the performance model's monthly jobs, the metric jobs' scopes and schedules and the TWAMP test
each OLT runs; the operands of the KPI formulas and the inputs of the SLA and agent indicators; where
each service problem happened and which resources and services it hit; a catalogue candidate per
resource specification; the software releases installed on the radio sites and OLTs; an item per
port request; the resources every resource-facing service is configured with; the CGNAT port blocks
of the fixed lines as NAT events; and the threats, techniques and detection methods of the security
incidents. The re-typings of rows other modules of mine write (line cards, the OLT latency test
measures, SLA months, SLA threshold rules) are in topology.py and performance.py."""
from __future__ import annotations

from sidload import SOURCE_SYSTEM, Entity, Link

from .assurance import ALARMS, FIXED_PROBLEMS, FP_BASE
from .catalog import vals
from .digital import FAILURES
from .ids import CODES, W, q, register, sid
from .network_depth import ADDRS
from .performance import JOBS, METHODS

register("network_links", {"NL_CAPACITY": 176, "NL_SITE_ROLE": 177, "NL_PM": 178, "NL_NAT_EVENT": 179, "NL_SECURITY": 180,
                           "NL_TEST": 181, "NL_RESOURCE_ORDER_ITEM": 182, "NL_SOFTWARE": 183, "NL_CANDIDATE": 184})

CORE = "SID_CORE"   # rows earlier modules wrote, read where the world has no key for them
END = "'<% end_date %>'::DATE"
# Codes of other V5 modules (their "V5 IDs" discoveries): interactions_links (W5) 289 holds the
# schedules (1e12 + metric job n), capacity periods (2e12 + ...) and the SLA class criteria
# (3e12 + tier), 290 the market statistics; catalog_links (W1) 162 the test specifications.
SMALL_REFS, MARKET_STATS, TEST_SPECS = 289, 290, 162


def ext(code: int, n: str) -> str:
    """ID in another module's code, by its published local numbers."""
    return f"{W}.SYN_ID({code}, {n})"


# --- performance model: the metric jobs' scopes ------------------------------------------------------
# The objects a metric job collects or produces KPIs for (MonitoredMetricClassCriterion), by the job's
# OSS and object kind (performance.py JOBS). The KPI threshold job evaluates every threshold set, each
# set on the objects of its source (performance.py RULES).
CELLS = "EQUIPMENT de especificação RS-CELL_4G ou RS-CELL_5G (células LTE e NR)"
OLTS = "EQUIPMENT de especificação RS-OLT (OLT GPON)"
SCOPES = [
    (1, f"{CELLS} com MANUFACTURER = 'Ericsson'"), (2, f"{CELLS} com MANUFACTURER = 'Nokia'"),
    (3, f"{OLTS} com MANUFACTURER = 'Huawei'"), (4, f"{OLTS} com MANUFACTURER = 'Nokia'"),
    (5, "PHYSICAL_LINK de especificação RS-BH-FIBRA ou RS-BH-MW (backhaul dos sites)"),
    (6, "Equipas das filas de atendimento telefónico da linha de apoio (FILA-*)"),
    (7, "POWER_SUPPLY de especificação RS-ENERGIA-SITE (sistemas de energia dos sites)"),
]
JOB_SCOPE = {1: 1, 5: 1, 7: 1, 2: 2, 6: 2, 8: 2, 3: 3, 9: 3, 4: 4, 10: 4, 12: 5, 13: 5, 14: 6, 15: 6, 16: 6, 17: 7, 18: 7}
assert sorted(JOB_SCOPE) == sorted(j[0] for j in JOBS if j[1] != "T"), "a metric job without a scope"
SOURCE_SCOPE = {1: f"{CELLS}, valores diários", 2: f"{CELLS}, valores horários", 3: f"{OLTS}, valores diários",
                4: "PHYSICAL_LINK de especificação RS-BH-FIBRA ou RS-BH-MW, valores diários",
                6: "Equipas das filas de atendimento telefónico (FILA-*), valores diários"}
THRESHOLD_JOB = [j[0] for j in JOBS if j[1] == "T"]

# --- performance model: the operands of the KPI formulas ----------------------------------------------
# One argument per operand of each METRIC_DEFINITION_DETERMINATION_METHOD's DERIVATION_FORMULA, in order:
# (name, scalar value of a constant, operator, delimiter, the KPI the operand is). OPERATOR joins the
# operand to what precedes it, or is the function applied from it on; DELIMITER opens '(' before or
# closes ')' after it, and ';' starts the NR form of a formula written per technology.
C100 = ("100", "100", None, None, None)


def availability(counter: str, scalar: int, what: str) -> list:
    return [C100, ("1", "1", "*", "(", None), (counter, None, "-", None, None), (what, str(scalar), "/", ")", None)]


DROPS = [C100, ("libertacoes_anormais", None, "*", None, None), ("libertacoes_normais", None, "/", "(", None),
         ("libertacoes_anormais", None, "+", ")", None)]
VOLUME = [("volume DL", None, "soma", "(", None), ("volume UL", None, "+", ")", None), ("1024^3", "1073741824", "/", None, None)]
ARGS = {
    11: availability("tempo_indisponivel_nao_programado_s", 86400, "segundos do dia"),
    21: DROPS, 22: DROPS, 51: VOLUME, 52: VOLUME,
    31: [("DRB.IPThpVolDl (LTE)", None, None, None, None), ("DRB.IPThpTimeDl (LTE)", None, "/", None, None),
         ("DRB.UEThpDl (NR)", None, None, ";", None)],
    41: [("RRU.PrbTotDl", None, "valor na hora de maior tráfego", None, None)],
    12: availability("tempo_indisponivel_s", 3600, "segundos da hora"),
    61: availability("minutos_fora_de_servico", 1440, "minutos do dia"),
    71: [("100", "100", "max por árvore", "(", None), ("pico_trafego_arvore", None, "*", None, None),
         ("débito GPON da porta (Mbit/s)", "2488", "/", "(", None),
         ("débito XGS-PON da porta, se a árvore o tiver (Mbit/s)", "9953", "+", "))", None)],
    81: [("RTT TWAMP OLT-BNG", None, "media", None, None)],
    91: [("ONT em estado operacional", None, "media", None, None)],
    # the busy-hour throughput is the backhaul's own KPI BH-DEBITO (11)
    101: [C100, ("debito_hora_ponta", None, "* min", "(", 11), ("capacidade", None, ",", ")", None), ("capacidade", None, "/", None, None)],
    111: [("octetos transmitidos", None, "max por hora", "(", None), ("8", "8", "x", None, None),
          ("segundos da hora", "3600", "/", ")", None), ("10^6", "1000000", "/", None, None)],
    201: [("energia ativa do contador do site (rede e gerador)", None, "soma", None, None)],
    # energy intensity: the site's ENE-KWH (20) over its cells' RAN-TRAFEGO (5)
    211: [("energia do dia (kWh)", None, None, None, 20), ("tráfego de dados das células do site no dia (GB)", None, "/", None, 5)],
    221: [("nível do depósito no início do dia", None, None, None, None), ("nível do depósito no fim do dia", None, "-", None, None),
          ("abastecimentos", None, "+", None, None)],
}
# Queue ratios over the queue's own counts: CC-OFERECIDAS (12), CC-ATENDIDAS (13), CC-AGENTES (19).
for d in (1, 3):
    ARGS[120 + d] = [("chamadas em espera na fila", None, "contagem", None, None)]
    ARGS[130 + d] = [("chamadas atendidas", None, "contagem", None, None)]
    ARGS[140 + d] = [C100, ("atendidas_ate_60s", None, "*", None, None), ("atendidas", None, "/", "(", 13), ("abandonadas", None, "+", ")", None)]
    ARGS[150 + d] = [("espera das atendidas", None, "soma", None, None), ("atendidas", None, "/", None, 13)]
    ARGS[160 + d] = [("conversa", None, "soma", "(", None), ("espera em linha", None, "+", None, None), ("pós-chamada", None, "+", ")", None),
                     ("atendidas", None, "/", "(", 13), ("chamadas de retorno", None, "+", ")", None)]
    ARGS[170 + d] = [C100, ("abandonadas", None, "*", "(", None), ("terminadas no fim do horário", None, "+", ")", None),
                     ("oferecidas", None, "/", None, 12)]
    ARGS[180 + d] = [C100, ("tempo de tratamento", None, "*", None, None), ("assistentes em turno", None, "/", "(", 19),
                     ("duração do período (s)", "1800" if d == 3 else None, "x", ")", None)]
ARGS[193] = [("assistentes em turno fora da pausa", None, "contagem", None, None)]
assert sorted(ARGS) == sorted(m[0] for m in METHODS), "every KPI formula needs its operands"
ARG_ROWS = [(n, k, name, scalar, op, delim, kpi) for n, args in sorted(ARGS.items()) for k, (name, scalar, op, delim, kpi) in enumerate(args, 1)]

# The plan's cell availability and 60-second service level (plan.py KPI-EMP-DISP 108, KPI-EMP-NS60
# 107) are the network's and the helpline's daily KPIs over the month (KPI-RAN-DISP 1, KPI-CC-NS60 14):
# member k, the higher metric, the lower one (performance.py sets the lower one's member).
HIERARCHY = [(1, 108, 1), (2, 107, 14)]

# --- SLA and agent indicators: the inputs their DERIVATION_ALGORITHM names ----------------------------
# Parameter n: (indicator specification code, local n). SLA specs (performance.py): 1 SLA-DISP,
# 3 SLA-MIN-IND, 4 SLA-MIN-FM, 5 SLA-INCID, 7 SLA-REP-MAX; agent spec (care.py) 2 CC-HORAS.
PARAMS = [(1, "PERF_INDICATOR_SPEC", 1), (3, "PERF_INDICATOR_SPEC", 3), (4, "PERF_INDICATOR_SPEC", 4), (5, "PERF_INDICATOR_SPEC", 5),
          (7, "PERF_INDICATOR_SPEC", 7), (102, "CC_PERF_IND_SPEC", 2)]
# Derived spec <- parameter: availability from the imputable minutes (and with força maior from both
# kinds of minutes), MTTR from the minutes and the incidents, the credit from the availability and the
# longest restore ("mais 10% se a reposição exceder o prazo"), occupancy from the shift hours.
DERIVED = [("PERF_INDICATOR_SPEC", 1, 3), ("PERF_INDICATOR_SPEC", 2, 3), ("PERF_INDICATOR_SPEC", 2, 4), ("PERF_INDICATOR_SPEC", 6, 3),
           ("PERF_INDICATOR_SPEC", 6, 5), ("PERF_INDICATOR_SPEC", 9, 1), ("PERF_INDICATOR_SPEC", 9, 7), ("CC_PERF_IND_SPEC", 6, 102)]

# --- security catalogues ---------------------------------------------------------------------------------
# One technique per attack vector the incidents record (W_SEC_INCIDENT.ATTACK_VECTOR): k, vector, type
# (SID's examples, plus authentication and privilege abuse), the CWE the technique exploits where one
# applies (MITRE CWE, cwe.mitre.org: 406 network amplification, 400 uncontrolled resource consumption,
# 308 single-factor authentication, 269 improper privilege management), and what the incidents say it
# obtained: their description, the peak flood ('DDOS') or the accounts accessed ('CONTAS').
DOS = "Negação de serviço lógica"
SOCIAL = "Engenharia social"
TECHNIQUES = [
    (1, "Inundação UDP por amplificação NTP", DOS, "CWE-406", "DDOS"),
    (2, "Inundação UDP por amplificação SSDP", DOS, "CWE-406", "DDOS"),
    (3, "Inundação UDP por amplificação DNS", DOS, "CWE-406", "DDOS"),
    (4, "Inundação UDP por amplificação memcached", DOS, "CWE-406", "DDOS"),
    (5, "Inundação UDP por amplificação CLDAP", DOS, "CWE-406", "DDOS"),
    (6, "Inundação TCP SYN", DOS, "CWE-400", "DDOS"),
    (7, "Carpet bombing UDP (todo o prefixo do cliente)", DOS, None, "DDOS"),
    (8, "Ataque DDoS em massa à rede internacional da MEO", DOS, None, "DESC"),
    (9, "Pedidos de autenticação automatizados a partir de uma botnet", "Abuso de autenticação", "CWE-308", "CONTAS"),
    (10, "E-mail com ligação para sítio falso", SOCIAL, None, "DESC"),
    (11, "SMS com ligação para sítio falso", SOCIAL, None, "DESC"),
    (12, "E-mail de phishing com falsa página de autenticação", SOCIAL, "CWE-308", "DESC"),
    (13, "Consultas ao CRM sem motivo de serviço", "Abuso de privilégios", "CWE-269", "DESC"),
]
# One threat per cause the assessments record (W_SEC_INCIDENT.CAUSE), malicious or not as SID's
# SecurityThreat allows, typed by its origin (ISO/IEC 27005, annex C: deliberate, accidental, environmental).
THREATS = [
    (1, "Ação maliciosa: ataque de negação de serviço distribuído (DDoS)", "Deliberada"),
    (2, "Ação maliciosa: utilização fraudulenta da marca SnowTelco", "Deliberada"),
    (3, "Ação maliciosa: credenciais divulgadas noutros serviços testadas em massa", "Deliberada"),
    (4, "Engenharia social (phishing)", "Deliberada"),
    (5, "Uso indevido de acessos por colaborador", "Deliberada"),
    (6, "Falha de terceiros: ataque DDoS à rede de outro operador", "Deliberada"),
    (7, "Erro humano", "Acidental"),
    (8, "Erro humano no subcontratante", "Acidental"),
    (9, "Falha de terceiros: corte geral do fornecimento de energia elétrica", "Acidental"),
    (10, "Falha de sistema: célula indisponível", "Acidental"),
    (11, "Falha de sistema: falha de unidade de rádio (rru)", "Acidental"),
    (12, "Falha de sistema: perda de sinal na ligação de transmissão", "Acidental"),
    (13, "Fenómeno natural: tempestade", "Ambiental"),
    (14, "Fenómeno natural: incêndio rural", "Ambiental"),
]
# Detection methods besides the incidents' own (SECURITY_INCIDENT.DETECTION_METHOD, numbered by text).
SIGN_IN_LOG, CGNAT_LOG = 101, 102
EXTRA_METHODS = [(SIGN_IN_LOG, "Registo de autenticação da área de cliente e da App Snow: tentativas falhadas e contas bloqueadas"),
                 (CGNAT_LOG, "Atribuição determinística de blocos de portas no CGNAT dos BNG (RFC 7422), conservada por linha e período")]
INCIDENT_METHODS = f"""(SELECT DENSE_RANK() OVER (ORDER BY DETECTION_METHOD) AS K, DETECTION_METHOD AS DESCR
 FROM (SELECT DISTINCT DETECTION_METHOD FROM {CORE}.COMMON.SECURITY_INCIDENT
       WHERE _SOURCE_SYSTEM = '{SOURCE_SYSTEM}' AND DETECTION_METHOD IS NOT NULL)) m"""

# --- sources ----------------------------------------------------------------------------------------------
# Capacity of the quarterly review's upgrades (02_world_66, 02_world_69): kind 1 the planned carrier of
# a cell upgrade, on the site cabinet whose baseband takes it (its cells do not exist yet); 2 the live
# carrier of each cell the upgrade created; 3 the planned step of a backhaul upgrade and 4 the step live
# on the link. A carrier's capacity is its channel in MHz (W_CARRIER), the same on every sector; a
# backhaul step's its Mbit/s. Periods: interactions_links' APPLICABLE_TIME_PERIOD of each upgrade.
CAPACITIES = f"""(SELECT 1::NUMBER(2, 0) AS KIND, u.UPGRADE_N::NUMBER(38, 0) AS K, 'Planeada'::VARCHAR AS PA, {sid('RACK', 'u.SITE_N')} AS RES,
        IFF(cr.TECHNOLOGY = '5G', 7, 6)::NUMBER(6, 0) AS SPEC_N, (cr.CHANNEL_MHZ::INT || ' MHz')::VARCHAR AS AMOUNT, 2000000000000 + u.UPGRADE_N AS PERIOD_N
 FROM {W}.W_CAPACITY_UPGRADE u JOIN {W}.W_CARRIER cr ON cr.BAND = u.BAND AND cr.LAYER = u.LAYER
 UNION ALL
 SELECT 2, c.CELL_N, 'Real', {sid('CELL_EQUIPMENT', 'c.CELL_N')}, IFF(c.TECHNOLOGY = '5G', 7, 6), cr.CHANNEL_MHZ::INT || ' MHz',
        2000000000000 + 1000000 + u.UPGRADE_N
 FROM {W}.W_CELL c JOIN {W}.W_CAPACITY_UPGRADE u ON u.UPGRADE_N = c.UPGRADE_N
 JOIN {W}.W_CARRIER cr ON cr.BAND = c.BAND AND cr.LAYER = c.LAYER
 WHERE u.LIVE_ON <= {END}
 UNION ALL
 SELECT 3, b.BH_UPGRADE_N, 'Planeada', {sid('PHYS_LINK', 'b.LINK_N')}, 37, b.TO_MBPS::INT || ' Mbit/s', 2000000000000 + 2000000 + b.BH_UPGRADE_N
 FROM {W}.W_BACKHAUL_UPGRADE b
 UNION ALL
 SELECT 4, b.BH_UPGRADE_N, 'Real', {sid('PHYS_LINK', 'b.LINK_N')}, 37, b.TO_MBPS::INT || ' Mbit/s', 2000000000000 + 3000000 + b.BH_UPGRADE_N
 FROM {W}.W_BACKHAUL_UPGRADE b WHERE b.LIVE_ON <= {END}) x"""
CAPACITY_N = "x.KIND * 1000000000 + x.K"
# Central offices (W_CO): the site of each municipality where its other sites' backhaul ends and its
# OLTs stand, aggregating since the first of them.
CENTRAL_OFFICES = f"""{W}.W_CO co JOIN {W}.W_SITE s ON s.SITE_N = co.CO_SITE_N
JOIN (SELECT CO_SITE_N, MIN(IN_SERVICE_DATE) AS SINCE FROM {W}.W_BACKHAUL GROUP BY 1) b ON b.CO_SITE_N = co.CO_SITE_N
LEFT JOIN (SELECT DICOFRE, MIN(INSTALL_DATE) AS SINCE FROM {W}.W_OLT_CHASSIS GROUP BY 1) o ON o.DICOFRE = co.DICOFRE"""
# Each OLT's TWAMP probe runs to the BNG of its district, as network_depth.py aggregates it.
OLT_BNG = f"""{W}.W_OLT o JOIN {W}.W_MUNI m ON m.DICOFRE = o.DICOFRE JOIN {W}.W_BNG b ON b.DISTRICT = m.DISTRICT"""
# The CGNAT port block each fixed line held (W_LINE_IP, 02_world_53), translated by its BNG.
NAT = f"""{W}.W_LINE_IP ip JOIN {W}.W_BNG b ON b.BNG_N = ip.BNG_N"""
# Port requests (products.py NUMBER_PORT_*_REQUEST), local n LINE_SEQ * 10 + 1 in / 2 out.
PORTS = f"""(SELECT p.*, l.LINE_SEQ, l.COMPONENT, IFF(p.DIRECTION = 'IN', 1, 2) AS DIR_K
 FROM {W}.W_PORT p JOIN {W}.W_LINE l ON l.LINE_N = p.LINE_N) p"""
# Software releases (W1's ATOMIC_SOFTWARE_SPECIFICATION, RESOURCE_SPEC 7101-7114): the RAN works name
# Ericsson RAN 24.Q4-26.Q4 (7101-7105) and Nokia SRAN 24R3-26R3 (7106-7110) as REF_N 1-5; the OLT
# firmware works name theirs in brackets. A release is in service from the end of its work's window
# until the next release's.
RAN_SOFTWARE = f"""(SELECT w.*, s.SITE_CODE, REPLACE(w.DESCRIPTION, 'Atualização de software ', '') AS RELEASE,
        IFF(s.RAN_VENDOR = 'Ericsson', 7100, 7105) + w.REF_N AS SPEC_N,
        LEAD(w.DOWN_TO) OVER (PARTITION BY w.SITE_N ORDER BY w.REF_N) AS REPLACED
 FROM {W}.W_PLANNED_WORK w JOIN {W}.W_SITE s ON s.SITE_N = w.SITE_N WHERE w.KIND = 'SOFTWARE') w"""
OLT_SOFTWARE = f"""(SELECT w.*, o.OLT_CODE, r.RELEASE,
        CASE r.RELEASE WHEN 'Huawei V100R025C10' THEN 7111 WHEN 'Huawei V100R026C10' THEN 7112
                       WHEN 'Nokia R25.06' THEN 7113 WHEN 'Nokia R26.06' THEN 7114 END AS SPEC_N,
        LEAD(w.DOWN_TO) OVER (PARTITION BY w.OLT_N ORDER BY w.WORK_DATE) AS REPLACED
 FROM {W}.W_PLANT_WORK w JOIN {W}.W_OLT o ON o.OLT_N = w.OLT_N,
 LATERAL (SELECT SPLIT_PART(SPLIT_PART(w.DESCRIPTION, '(', 2), ')', 1) AS RELEASE) r
 WHERE w.KIND = 'FIRMWARE_OLT') w"""
# Fixed accesses cut by a storm or fire, each with the network problem of its event and area (the
# OLT for fibre, the municipality for MEO's copper), as assurance.py numbers them.
FIXED_CUT_PRELUDE = f"""
CREATE OR REPLACE TABLE {W}.L_NETWORK_LINKS_FIXED_CUT AS
SELECT f.EVENT_KEY, f.LINE_N, f.DOWN_FROM, f.DOWN_TO, l.LINE_SEQ, l.SUB_N, fp.FP_N, fp.AREA_KIND
FROM {W}.W_FIXED_OUTAGE f
JOIN {W}.W_LINE l ON l.LINE_N = f.LINE_N
JOIN {W}.W_LINE_SITE ls ON ls.LINE_N = f.LINE_N
JOIN {FIXED_PROBLEMS} ON fp.EVENT_KEY = f.EVENT_KEY AND fp.AREA_KIND = IFF(ls.OLT_N IS NULL, 'COBRE', 'FIBRA')
 AND fp.AREA_N = COALESCE(ls.OLT_N, ls.DICOFRE::NUMBER);
"""
CUTS = f"{W}.L_NETWORK_LINKS_FIXED_CUT x"
FIXED_PROBLEM = sid("SERVICE_PROBLEM", f"{FP_BASE} + x.FP_N")
LIVE_DURING = "{t}.START_DATE <= {o}.DOWN_TO::DATE AND COALESCE({t}.END_DATE, '9999-12-31') > {o}.DOWN_FROM::DATE"


def specs() -> list:
    s: list = [FIXED_CUT_PRELUDE]
    # --- alarms -------------------------------------------------------------------------------------------
    # The managed object is the instance of the alarm's MANAGED_OBJECT_CLASS (assurance.py) on the element
    # that raised it: the OLT, the backhaul link, the site's power system (its own generator for
    # 'Gerador do site em funcionamento'), the site cabinet, or the cell (a site-level radio alarm is
    # raised on the site's first LTE cell, as its ALARM_DETECTOR_ID says).
    power = sid("POWER_SUPPLY", "a.SITE_N * 10 + IFF(a.SPECIFIC_PROBLEM = 'Gerador do site em funcionamento', 2, 1)")
    s.append(Link(
        "ALARM_HAS_MANAGED_OBJECT", ALARMS,
        {"ALARM1_ID": sid("ALARM", "a.ALARM_N"),
         "MANAGED_OBJECT_INSTANCE_ID": f"CASE WHEN a.OLT_N IS NOT NULL THEN {sid('OLT_EQUIPMENT', 'a.OLT_N')} "
                                       f"WHEN a.BH_LINK_N IS NOT NULL THEN {sid('PHYS_LINK', 'a.BH_LINK_N')} "
                                       f"WHEN a.PROBABLE_CAUSE = 'powerProblem' THEN {power} "
                                       f"WHEN a.ALARM_TYPE = 'environmentalAlarm' THEN {sid('RACK', 'a.SITE_N')} "
                                       f"ELSE {sid('CELL_EQUIPMENT', 'COALESCE(a.CELL_N, a.SITE_N * 100)')} END"},
        label="alarm -> managed object"))
    # An event's mains failure (POTENTIAL_ROOT_CAUSE_INDICATION) underlies the site's later power alarms
    # of the same event raised before the mains came back: the batteries running out (the site goes down)
    # and a generator starting. Transmission, antenna and cabinet-heat alarms come from the storm or fire
    # itself, not from the power cut (02_world_50 draws them apart), so they have none.
    s.append(Link(
        "ALARM_HAS_UNDERLYING_ALARMS",
        f"""{W}.W_ALARM d JOIN {W}.W_ALARM m ON m.SITE_N = d.SITE_N AND m.EVENT_KEY = d.EVENT_KEY AND m.ALARM_N <> d.ALARM_N
 AND m.PROBABLE_CAUSE = 'powerProblem' AND m.SPECIFIC_PROBLEM LIKE 'Falha de alimentação da rede elétrica%'
 AND d.RAISED BETWEEN m.RAISED AND m.CLEARED""",
        {"RESOURCE_ALARM_ID": sid("ALARM", "d.ALARM_N"), "RELATED_RESOURCE_ALARM_ID": sid("ALARM", "m.ALARM_N")},
        where="d.PROBABLE_CAUSE = 'powerProblem'", label="site-down and generator alarms -> the mains failure under them"))

    # --- capacity -------------------------------------------------------------------------------------------
    s.append(Entity(
        "RESOURCE_CAPACITY", CAPACITIES, sid("NL_CAPACITY", CAPACITY_N),
        {"PLANNED_OR_ACTUAL_CAPACITY": "x.PA", "CAPACITY_SCHEDULE_ID": ext(SMALL_REFS, "x.PERIOD_N"),
         "RESOURCE_CAPACITY.RESOURCE_ID": "x.RES", "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "x.SPEC_N")},
        label="planned and live capacity of the cell and backhaul upgrades"))
    s.append(Link(
        "CAPACITY_AMOUNT", CAPACITIES,
        {"CAPACITY_AMOUNT_ID": sid("NL_CAPACITY", f"1000000000000 + {CAPACITY_N}"), "CAPACITY_AMOUNT": "x.AMOUNT",
         "AVAILABLE_CAPACITY_ID": sid("NL_CAPACITY", CAPACITY_N)},
        label="capacity amounts (carrier MHz, backhaul Mbit/s)"))

    # --- site roles: a role is a GeographicSite row of its own (the model's inheritance) ---------------------
    s.append(Entity(
        "GEOGRAPHIC_SITE_ROLE", f"{W}.W_SITE s", sid("NL_SITE_ROLE", "s.SITE_N"),
        {"TYPE": "'Site rádio'", "GEOGRAPHIC_SITE_ROLE.GEOGRAPHIC_SITE_ID": sid("SITE", "s.SITE_N"),
         "CODE": "s.SITE_CODE || '/RADIO'", "GEOGRAPHIC_SITE.NAME": "'Site rádio ' || s.SITE_CODE", "STATUS": "'Ativo'",
         "PLACE.ID": "'PAPEL-RADIO-' || s.SITE_CODE", "PLACE.VALID_FOR_START_DATE_TIME": "s.IN_SERVICE_DATE::TIMESTAMP_NTZ"},
        label="radio-site role of every site"))
    s.append(Entity(
        "GEOGRAPHIC_SITE_ROLE", CENTRAL_OFFICES, sid("NL_SITE_ROLE", "1000000000000 + co.CO_SITE_N"),
        {"TYPE": "'Central de agregação'", "GEOGRAPHIC_SITE_ROLE.GEOGRAPHIC_SITE_ID": sid("SITE", "co.CO_SITE_N"),
         "CODE": "s.SITE_CODE || '/AGR'", "GEOGRAPHIC_SITE.NAME": "'Central de agregação de ' || s.MUNICIPALITY || ' (' || s.SITE_CODE || ')'",
         "STATUS": "'Ativo'", "PLACE.ID": "'PAPEL-AGR-' || s.SITE_CODE",
         "PLACE.VALID_FOR_START_DATE_TIME": "LEAST(b.SINCE, COALESCE(o.SINCE, b.SINCE))::TIMESTAMP_NTZ"},
        label="aggregation role of the central offices (backhaul and OLTs)"))

    # --- performance model: the monthly jobs ----------------------------------------------------------------
    prod = vals(["N", "CONS"], [(1, "Gestão de clientes empresariais (SLA e créditos)"),
                                (2, "Direção de Apoio ao Cliente (desempenho dos assistentes)")])
    s.append(Entity(
        "MEASUREMENT_PRODUCTION_JOB", prod, sid("NL_PM", "v.N"),
        {"GRANULARITY": "'P1M'", "PRODUCING_APPLICATION_ID": "'SnowTelco PMS'", "CONSUMING_APPLICATION_ID": "v.CONS"},
        label="monthly production of SLA months (1) and agent months (2)"))
    # One job per SLA threshold (its single PERFORMANCE_THRESHOLD_ID), at each calendar month's close.
    tiers = f"{W}.L_PERFORMANCE_TIER t CROSS JOIN (SELECT 1 AS K UNION ALL SELECT 2) o"
    s.append(Entity(
        "MEASUREMENT_THRESHOLD_JOB", tiers, sid("NL_PM", "100 + t.TIER_N * 10 + o.K"),
        {"GRANULARITY": "'P1M'", "PRODUCING_APPLICATION_ID": "'SnowTelco PMS'",
         "CONSUMING_APPLICATION_ID": "'Gestão de clientes empresariais (SLA e créditos)'",
         "PERFORMANCE_THRESHOLD_ID": sid("PERF_THRESHOLD", "t.TIER_N * 10 + o.K")},
        label="SLA threshold evaluation at each month's close"))
    s.append(Link(
        "PERFORMANCE_THRESHOLD_RULE_RESULTS_IN", tiers,
        {"PERFORMANCE_CONSEQUENCE_ID": sid("PERF_CONSEQUENCE", "t.TIER_N * 10 + o.K"),
         "PERFORMANCE_RULE_ID": sid("PERF_THRESHOLD_RULE", "t.TIER_N * 10 + o.K")},
        label="SLA threshold rule -> its credit"))

    # --- metric jobs: scopes, measure groups, schedules ------------------------------------------------------
    s.append(Entity(
        "MONITORED_METRIC_CLASS_CRITERION", vals(["K", "FILTER"], SCOPES), sid("NL_PM", "1000000000000 + v.K"),
        {"OBJECT_INSTANCE_FILTER": "v.FILTER"}, label="metric job scopes"))
    sets = f"(SELECT DISTINCT SET_N, SRC, KPI_NAME FROM {W}.L_PERFORMANCE_RULE) t"
    by_source = "CASE t.SRC " + " ".join(f"WHEN {k} THEN {q(v)}" for k, v in SOURCE_SCOPE.items()) + " END"
    s.append(Entity(
        "MONITORED_METRIC_CLASS_CRITERION", sets, sid("NL_PM", "1000000000000 + 1000 + t.SET_N"),
        {"OBJECT_INSTANCE_FILTER": f"{by_source} || ' | limiares de ' || t.KPI_NAME",
         "METRIC_DEF_MEASURE_THRESHOLD_ID": sid("METRIC_THRESHOLD_SET", "t.SET_N")},
        label="scope of each KPI threshold set"))
    s.append(Link(
        "MEASUREMENT_JOB_USES_MONITORED_OBJECTS_CRITERION", vals(["N", "K"], sorted(JOB_SCOPE.items())),
        {"METRIC_MEASUREMENT_JOB_ID": sid("METRIC_JOB", "v.N"), "MONITORED_METRIC_OBJECT_CRITERION_ID": sid("NL_PM", "1000000000000 + v.K")},
        label="collection and production jobs -> their scope"))
    s.append(Link(
        "MEASUREMENT_JOB_USES_MONITORED_OBJECTS_CRITERION", f"{sets} CROSS JOIN {vals(['N'], [(n,) for n in THRESHOLD_JOB])}",
        {"METRIC_MEASUREMENT_JOB_ID": sid("METRIC_JOB", "v.N"), "MONITORED_METRIC_OBJECT_CRITERION_ID": sid("NL_PM", "1000000000000 + 1000 + t.SET_N")},
        label="KPI threshold job -> each threshold set's scope"))
    jobs = vals(["N", "KIND", "JOB", "GRAN", "FMT", "PROD", "CONS", "CJOB", "GRP"], JOBS)
    s.append(Link(
        "METIRC_DEF_MEASURE_GROUP_MEASURED_BY", jobs,
        {"METRIC_DEF_MEASURE_GROUP_ID": sid("METRIC_DEF_MEASURE_GROUP", "v.GRP"), "METRIC_MEASUREMENT_JOB_ID": sid("METRIC_JOB", "v.N")},
        where="v.GRP IS NOT NULL", label="KPI measure group -> production jobs"))
    s.append(Link(
        "METRIC_MEASUREMENT_JOB_SCHEDULED_ACCORDING_TO", jobs,
        {"METRIC_MEASUREMENT_JOB_ID": sid("METRIC_JOB", "v.N"), "SCHEDULE_DEFINITION_ID": ext(SMALL_REFS, "1000000000000 + v.N")},
        label="metric job -> its recurring schedule"))

    # --- KPI formulas: operands, and the KPIs used as operands ------------------------------------------------
    args = vals(["N", "K", "NAME", "SCALAR", "OP", "DELIM", "KPI"], ARG_ROWS)
    arg_id = sid("NL_PM", "4000000000000 + v.N * 100 + v.K")
    s.append(Link(
        "METRIC_DEFINITION_METHOD_ARGUMENT", args,
        {"METRIC_DEFINITION_METHOD_ARGUMENT_ID": arg_id, "NAME": "v.NAME", "SCALAR_VALUE": "v.SCALAR", "OPERATOR": "v.OP",
         "DELIMITER": "v.DELIM", "SEQUENCE": "v.K"},
        label="operands of the KPI formulas"))
    s.append(Link(
        "METRIC_DEFINITION_DETERMINATION_METHOD_USES", args,
        {"METRIC_DEFINITION_METHOD_COMPONENT_ID": arg_id, "METRIC_DEFINITION_DETERMINATION_METHOD_ID": sid("METRIC_METHOD", "v.N")},
        label="KPI formula -> its operands"))
    s.append(Link(
        "METRIC_DEFINITION_USED_AS", args,
        {"METRIC_DEFINITION_METHOD_COMPONENT_ID": arg_id, "METRIC_DEFINITION_ID": sid("METRIC_DEF", "v.KPI")},
        where="v.KPI IS NOT NULL", label="KPIs used as operands of other KPIs"))
    s.append(Link(
        "METRIC_DEFINITION_HIERARCHY", "(SELECT 1 AS N) x",
        {"METRIC_DEFINITION_HIERARCHY_ID": sid("NL_PM", "2000000000000 + 1"),
         "NAME": "'Hierarquia de cálculo: objetivos do plano anual sobre os KPI diários'"},
        label="calculation hierarchy of the annual plan's KPIs"))
    s.append(Link(
        "METRIC_DEFINITION_HIERARCHY_MEMBER", vals(["K", "HIGHER", "LOWER"], HIERARCHY),
        {"METRIC_DEFINITION_HIERARCHY_MEMBER_ID": sid("NL_PM", "3000000000000 + v.K"), "METRIC_DEFINITION2_ID": sid("METRIC_DEF", "v.HIGHER"),
         "METRIC_DEFINITION_HIERARCHY_ID": sid("NL_PM", "2000000000000 + 1")},
        label="plan KPI -> the daily KPI it rolls up"))

    # --- SLA and agent indicators: inputs ----------------------------------------------------------------------
    s.append(Link(
        "PERFORMANCE_INDICATOR_DERIVATION_PARAMETER", vals(["N", "CODE", "K"], [(n, CODES[c], k) for n, c, k in PARAMS]),
        {"PERFORMANCE_INDICATOR_DERIVATION_PARAMETER_ID": sid("NL_PM", "5000000000000 + v.N"),
         "PERFORMANCE_INDICATOR_SPECIFICATION_ID": f"{W}.SYN_ID(v.CODE, v.K)"},
        label="indicators that are inputs of others"))
    s.append(Link(
        "PERFORMANCE_INDICATORY_VALUE_DERIVED_USING", vals(["CODE", "K", "P"], [(CODES[c], k, p) for c, k, p in DERIVED]),
        {"PERFORMANCE_INDICATOR_DERIVATION_PARAMETER1_ID": sid("NL_PM", "5000000000000 + v.P"),
         "PERFORMANCE_INDICATOR_SPECIFICATION1_ID": f"{W}.SYN_ID(v.CODE, v.K)"},
        label="derived indicator -> its inputs"))

    # --- TWAMP tests: one proactive test per OLT, collected by its vendor's OSS job ----------------------------
    s.append(Entity(
        "RESOURCE_TEST", OLT_BNG, sid("NL_TEST", "o.OLT_N"),
        {"TEST.NAME": "'TWAMP ' || o.OLT_CODE || ' - ' || b.BNG_CODE",
         "TEST.DESCRIPTION": "'Sonda TWAMP permanente (RFC 5357) da OLT ' || o.OLT_CODE || ' ao BNG ' || b.BNG_CODE "
                             "|| ': tempo de ida e volta diário (KPI-OLT-LAT)'",
         "MODE": "'Proativo'", "ADMIN_STATE": "'Desbloqueado'", "STATE": "'Em execução'",
         "TEST_SPECIFICATION_ID": ext(TEST_SPECS, "1"), "RESOURCE_TEST.RESOURCE_ID": sid("OLT_EQUIPMENT", "o.OLT_N")},
        label="TWAMP OLT-BNG test of every OLT"))
    s.append(Link(
        "METRIC_MEASUREMENT_JOB_EXECUTED_FOR", f"{W}.W_OLT o",
        {"TEST_ID": sid("NL_TEST", "o.OLT_N"), "METRIC_MEASUREMENT_JOB_ID": sid("METRIC_JOB", "IFF(o.MODEL LIKE 'Huawei%', 3, 4)")},
        label="OLT collection job -> the TWAMP tests it gathers"))

    # --- service problems: where, and which resources and services --------------------------------------------
    s.append(Link(
        "PROBLEM_HAS_AFFECTED_LOCATIONS", f"{W}.W_SITE_OUTAGE o",
        {"AFFECTED_LOCATIONS_ID": sid("SITE", "o.SITE_N"), "PROBLEM_ID": sid("SERVICE_PROBLEM", "o.OUTAGE_N")},
        label="site outage -> its radio site"))
    s.append(Link(
        "PROBLEM_HAS_AFFECTED_LOCATIONS", f"{FIXED_PROBLEMS} LEFT JOIN {W}.W_OLT olt ON fp.AREA_KIND = 'FIBRA' AND olt.OLT_N = fp.AREA_N",
        {"AFFECTED_LOCATIONS_ID": sid("FF_MUNICIPALITY", "IFF(fp.AREA_KIND = 'FIBRA', olt.DICOFRE::INT, fp.AREA_N)"),
         "PROBLEM_ID": sid("SERVICE_PROBLEM", f"{FP_BASE} + fp.FP_N")},
        label="fixed-network cut -> its municipality"))
    s.append(Link(
        "SERVICE_PROBLEM_HAS_AFFECTED_RESOURCES", f"{W}.W_SITE_OUTAGE o JOIN {W}.W_CELL c ON c.SITE_N = o.SITE_N",
        {"AFFECTED_RESOURCES_ID": sid("CELL_EQUIPMENT", "c.CELL_N"), "PROBLEM_ID": sid("SERVICE_PROBLEM", "o.OUTAGE_N")},
        where="c.START_DATE <= o.DOWN_TO::DATE", label="site outage -> the site's cells"))
    s.append(Link(
        "SERVICE_PROBLEM_HAS_AFFECTED_RESOURCES", f"{CUTS} JOIN {W}.W_ONT_PORT op ON op.LINE_N = x.LINE_N",
        {"AFFECTED_RESOURCES_ID": sid("DEVICE", "op.LINE_SEQ * 10 + MOD(op.DEVICE_N, 10)"), "PROBLEM_ID": FIXED_PROBLEM},
        label="fibre cut -> the fibre routers (ONT) behind it"))
    s.append(Link(
        "SERVICE_PROBLEM_HAS_AFFECTED_RESOURCES",
        f"(SELECT DISTINCT x.FP_N, op.OLT_N, op.SLOT_NO, op.PORT_NO FROM {CUTS} JOIN {W}.W_ONT_PORT op ON op.LINE_N = x.LINE_N) x",
        {"AFFECTED_RESOURCES_ID": sid("PORT", "x.OLT_N * 10000 + x.SLOT_NO * 100 + x.PORT_NO"), "PROBLEM_ID": FIXED_PROBLEM},
        label="fibre cut -> the PON ports of its routers"))
    s.append(Link(
        "SERVICE_PROBLEM_HAS_AFFECTED_RESOURCES", f"{CUTS} JOIN {W}.W_DEVICE d ON d.LINE_N = x.LINE_N AND d.DEVICE_TYPE = 'ROUTER_DSL'",
        {"AFFECTED_RESOURCES_ID": sid("DEVICE", "x.LINE_SEQ * 10 + MOD(d.DEVICE_N, 10)"), "PROBLEM_ID": FIXED_PROBLEM},
        where="x.AREA_KIND = 'COBRE'", label="MEO copper cut -> the ADSL routers behind it"))
    # A radio outage takes down the mobile service of the lines homed on the site (W_LINE_SITE) that had
    # service at the time. AFFECTED_SERVICE_NUMBER (assurance.py) counts the same lines.
    s.append(Link(
        "SERVICE_PROBLEM_HAS_AFFECTED_SERVICES",
        f"{W}.W_SITE_OUTAGE o JOIN {W}.W_LINE_SITE ls ON ls.SITE_N = o.SITE_N AND ls.LINE_TYPE = 'MOBILE' JOIN {W}.W_LINE l ON l.LINE_N = ls.LINE_N",
        {"AFFECTED_SERVICES_ID": sid("CFS", "l.LINE_SEQ"), "PROBLEM_ID": sid("SERVICE_PROBLEM", "o.OUTAGE_N")},
        where=LIVE_DURING.format(t="l", o="o"), label="site outage -> mobile services of the lines homed on the site"))
    # A fixed cut takes each access it cut (AFFECTED_SERVICE_NUMBER) and, on fibre, the subscription's IPTV
    # and phone (IMPACT_PATTERNS: 'Sem internet, TV e telefone fixo'); MEO's copper carries only internet.
    s.append(Link(
        "SERVICE_PROBLEM_HAS_AFFECTED_SERVICES", CUTS,
        {"AFFECTED_SERVICES_ID": sid("CFS", "x.LINE_SEQ"), "PROBLEM_ID": FIXED_PROBLEM},
        label="fixed cut -> each access it cut"))
    s.append(Link(
        "SERVICE_PROBLEM_HAS_AFFECTED_SERVICES",
        f"{CUTS} JOIN {W}.W_LINE t ON t.SUB_N = x.SUB_N AND t.LINE_TYPE IN ('TV', 'FIXED_VOICE') AND t.COMPONENT <> 'TV_SAT_100'",
        {"AFFECTED_SERVICES_ID": sid("CFS", "t.LINE_SEQ"), "PROBLEM_ID": FIXED_PROBLEM},
        where="x.AREA_KIND = 'FIBRA' AND " + LIVE_DURING.format(t="t", o="x"), label="fibre cut -> the IPTV and phone on the cut accesses"))

    # --- catalogue candidates: one per resource specification ---------------------------------------------------
    s.append(Link(
        "RESOURCE_CANDIDATE",
        f"""{CORE}.RESOURCE.RESOURCE_SPECIFICATION r
 JOIN {CORE}.COMMON.ENTITY_SPECIFICATION es ON es.ENTITY_SPECIFICATION_ID = r.RESOURCE_SPECIFICATION_ID
 JOIN {CORE}.COMMON.ROOT_ENTITY re ON re.ROOT_ENTITY_ID = r.RESOURCE_SPECIFICATION_ID""",
        {"RESOURCE_CANDIDATE_ID": sid("NL_CANDIDATE", "FLOOR(r.RESOURCE_SPECIFICATION_ID / 10000000000000) * 1000000000 "
                                                      "+ MOD(r.RESOURCE_SPECIFICATION_ID, 10000000000000)"),
         "ID": "'CAND-' || re.ID", "NAME": "re.NAME", "DESCRIPTION": "'Candidato do catálogo de recursos: ' || COALESCE(re.DESCRIPTION, re.NAME)",
         "STATUS": "es.STATUS", "VALID_FOR_START_DATE_TIME": "es.VALID_FOR_START_DATE_TIME", "VALID_FOR_END_DATE_TIME": "es.VALID_FOR_END_DATE_TIME",
         "RESOURCE_SPECIFICATION_ID": "r.RESOURCE_SPECIFICATION_ID"},
        where=f"r._SOURCE_SYSTEM = '{SOURCE_SYSTEM}'", label="resource catalogue candidates"))

    # --- software installed on the radio sites' basebands and on the OLTs ----------------------------------------
    sw = {"IS_UTC_TIME": "FALSE", "LAST_START_TIME": "w.DOWN_TO", "SOFTWARE_RESOURCE.DATE": "w.DOWN_TO", "IS_DISTRIBUTED_CURRENT": "FALSE",
          "IS_OPERATIONAL": "w.REPLACED IS NULL", "LR_STATUS": "IFF(w.REPLACED IS NULL, 1, 0)", "SERVICE_STATE": "IFF(w.REPLACED IS NULL, 1, 0)",
          "USAGE_STATE": "IFF(w.REPLACED IS NULL, 1, 0)", "SOFTWARE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "w.SPEC_N"),
          "LOGICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", "w.SPEC_N"), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "w.SPEC_N"),
          "ROOT_ENTITY.NAME": "w.RELEASE"}
    since = ("', instalado em ' || TO_VARCHAR(w.DOWN_TO, 'YYYY-MM-DD HH24:MI') "
             "|| COALESCE(' | substituído em ' || TO_VARCHAR(w.REPLACED, 'YYYY-MM-DD'), ' | em serviço')")
    s.append(Entity(
        "ATOMIC_INSTALLED_SOFTWARE", RAN_SOFTWARE, sid("NL_SOFTWARE", "w.WORK_N"),
        dict(sw, **{"INSTALLED_SOFTWARE.RESOURCE2_ID": sid("RACK", "w.SITE_N"),
                    "ROOT_ENTITY.ID": "'SW-' || w.SITE_CODE || '-' || REPLACE(w.RELEASE, ' ', '-')",
                    "ROOT_ENTITY.DESCRIPTION": f"'Software da banda base do site ' || w.SITE_CODE || {since}"}),
        label="RAN software releases on the site basebands"))
    s.append(Entity(
        "ATOMIC_INSTALLED_SOFTWARE", OLT_SOFTWARE, sid("NL_SOFTWARE", "1000000000000 + w.PLANT_WORK_N"),
        dict(sw, **{"INSTALLED_SOFTWARE.RESOURCE2_ID": sid("OLT_EQUIPMENT", "w.OLT_N"),
                    "ROOT_ENTITY.ID": "'SW-' || w.OLT_CODE || '-' || REPLACE(w.RELEASE, ' ', '-')",
                    "ROOT_ENTITY.DESCRIPTION": f"'Firmware da OLT ' || w.OLT_CODE || {since}"}),
        label="OLT firmware releases"))

    # --- number portability: one item per port request, and the sign-up item a port-in belongs to --------------
    s.append(Entity(
        "RESOURCE_ORDER_ITEM", PORTS, sid("NL_RESOURCE_ORDER_ITEM", "p.LINE_SEQ * 10 + p.DIR_K"),
        {"RESOURCE_ORDER_ITEM.RESOURCE_ORDER_ID": sid("PORT_REQUEST", "p.LINE_SEQ * 10 + p.DIR_K"),
         "BUSINESS_INTERACTION_ID": sid("PORT_REQUEST", "p.LINE_SEQ * 10 + p.DIR_K"),
         "ACTION": "IFF(p.DIRECTION = 'IN', 'Adicionar', 'Remover')", "QUANTITY": "'1'",
         "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "CASE WHEN p.COMPONENT = 'M2M_1GB' THEN 13 WHEN p.LINE_TYPE = 'MOBILE' THEN 11 ELSE 12 END"),
         "BUSINESS_INTERACTION_ITEM.RESOURCE_ID": sid("NUMBER", "p.LINE_SEQ")},
        label="port request items: the number ported in or out"))
    # A port-in arrives with the order that adds its line (a sign-up, an added line or a plan change).
    s.append(Link(
        "CUST_PROD_ORDER_ITEM_REFERENCES_RESOURCE_O_ITEM",
        f"""(SELECT p.LINE_SEQ, i.ORDER_ITEM_N FROM {PORTS}
 JOIN {W}.W_ORDER_ITEM i ON i.LINE_SEQ = p.LINE_SEQ AND i.ORDER_TYPE <> 'CESSACAO'
 WHERE p.DIRECTION = 'IN' QUALIFY ROW_NUMBER() OVER (PARTITION BY p.LINE_SEQ ORDER BY i.ORDER_ITEM_N) = 1) x""",
        {"CUSTOMER_PRODUCT_ORDER_ITEM_ID": sid("ORDER_ITEM", "x.ORDER_ITEM_N"), "RESOURCE_ORDER_ID": sid("NL_RESOURCE_ORDER_ITEM", "x.LINE_SEQ * 10 + 1")},
        label="order item adding a line -> its port-in item"))

    # --- resource-facing services -> the resources they are configured with -------------------------------------
    s.append(Link(
        "RF_SERVICE_CONFIGURED_USING", f"{W}.W_DEVICE d JOIN {W}.W_LINE l ON l.LINE_N = d.LINE_N",
        {"RESOURCE_ID": sid("DEVICE", "l.LINE_SEQ * 10 + MOD(d.DEVICE_N, 10)"), "RESOURCE_FACING_SERVICE_ID": sid("RFS", "l.LINE_SEQ")},
        where="d.DEVICE_TYPE IN ('SIM', 'ONT_ROUTER', 'ROUTER_DSL', 'TV_BOX')", label="RFS -> SIM card, router or TV box"))
    s.append(Link(
        "RF_SERVICE_CONFIGURED_USING",
        f"{W}.W_LINE_NUMBER ln JOIN {W}.W_LINE l ON l.LINE_N = ln.LINE_N JOIN {W}.W_LINE o ON o.LINE_N = ln.NUM_LINE_N",
        {"RESOURCE_ID": sid("NUMBER", "o.LINE_SEQ"), "RESOURCE_FACING_SERVICE_ID": sid("RFS", "l.LINE_SEQ")},
        label="mobile and voice RFS -> number"))
    s.append(Link(
        "RF_SERVICE_CONFIGURED_USING", f"{W}.W_ONT_PORT op",
        {"RESOURCE_ID": sid("PORT", "op.OLT_N * 10000 + op.SLOT_NO * 100 + op.PORT_NO"), "RESOURCE_FACING_SERVICE_ID": sid("RFS", "op.LINE_SEQ")},
        label="fibre RFS -> PON port"))
    s.append(Link(
        "RF_SERVICE_CONFIGURED_USING", ADDRS,
        {"RESOURCE_ID": f"IFF(a.FAMILY = 'IPv4', {sid('LINE_IPV4', 'a.IP_N')}, {sid('LINE_IPV6', 'a.IP_N')})",
         "RESOURCE_FACING_SERVICE_ID": sid("RFS", "a.LINE_SEQ")},
        label="broadband RFS -> IPv4 address and IPv6 prefix"))

    # --- security: NAT events, threats, techniques, collection methods, resources hit ---------------------------
    s.append(Entity(
        "SECURITY_EVENT_SPECIFICATION", f"(SELECT MIN(VALID_FROM) AS SINCE FROM {W}.W_LINE_IP WHERE KIND = 'CGNAT') v",
        sid("SEC_EVENT_SPEC", "7200"),
        {"ENTITY_SPECIFICATION.STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "v.SINCE::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'ESP-SEG-CGNAT'", "ROOT_ENTITY.NAME": "'Tradução de endereços no CGNAT'",
         "ROOT_ENTITY.DESCRIPTION": "'Endereço privado de um acesso fixo traduzido para um endereço público partilhado e um bloco de portas'"},
        label="NAT event specification"))
    s.append(Entity(
        "NAT_SECURITY_EVENT", NAT, sid("NL_NAT_EVENT", "ip.IP_N"),
        {"COMMENTS": "'Atribuição determinística do CGNAT (RFC 7422) no ' || b.BNG_CODE",
         "SECURITY_EVENT.VALID_FOR_START_DATE_TIME": "ip.VALID_FROM::TIMESTAMP_NTZ",
         "SECURITY_EVENT.VALID_FOR_END_DATE_TIME": "ip.VALID_TO::TIMESTAMP_NTZ",
         "EVENT_SPECIFICATION_ID": sid("SEC_EVENT_SPEC", "7200"),
         "ROOT_ENTITY.ID": "'NAT-' || ip.IP_N", "ROOT_ENTITY.NAME": "'CGNAT ' || ip.ADDRESS",
         "ROOT_ENTITY.DESCRIPTION": "ip.ADDRESS || ' -> ' || ip.NAT_ADDRESS || ', portas ' || ip.PORT_FROM || '-' || ip.PORT_TO"},
        where="ip.KIND = 'CGNAT'", label="CGNAT port blocks of the fixed lines (NAT events)"))
    s.append(Link(
        "SECURITY_EVENT_COLLECTION_METHOD", INCIDENT_METHODS,
        {"SECURITY_EVENT_COLLECTION_METHOD_ID": sid("NL_SECURITY", "2000000000000 + m.K"), "DESCRIPTION": "m.DESCR"},
        label="detection methods of the security and fraud incidents"))
    s.append(Link(
        "SECURITY_EVENT_COLLECTION_METHOD", vals(["K", "DESCR"], EXTRA_METHODS),
        {"SECURITY_EVENT_COLLECTION_METHOD_ID": sid("NL_SECURITY", "2000000000000 + v.K"), "DESCRIPTION": "v.DESCR"},
        label="sign-in log and CGNAT allocation log"))
    s.append(Link(
        "SECURITY_EVENT_SENSED_USING",
        f"""{CORE}.COMMON.SECURITY_EVENT_IS_PART_OF p
 JOIN {CORE}.COMMON.SECURITY_INCIDENT i ON i.SECURITY_INCIDENT_ID = p.SECURITY_INCIDENT_ID
 JOIN {INCIDENT_METHODS} ON m.DESCR = i.DETECTION_METHOD""",
        {"SECURITY_EVENT_COLLECTION_METHOD_ID": sid("NL_SECURITY", "2000000000000 + m.K"), "SECURITY_EVENT_ID": "p.SECURITY_EVENT_ID"},
        where=f"p._SOURCE_SYSTEM = '{SOURCE_SYSTEM}'", label="incident events -> their incident's detection method"))
    s.append(Link(
        "SECURITY_EVENT_SENSED_USING", FAILURES,
        {"SECURITY_EVENT_COLLECTION_METHOD_ID": sid("NL_SECURITY", f"2000000000000 + {SIGN_IN_LOG}"),
         "SECURITY_EVENT_ID": sid("LOGIN_FAILURE", "f.FAILURE_N")},
        label="failed sign-ins and lockouts -> the sign-in log"))
    s.append(Link(
        "SECURITY_EVENT_SENSED_USING", NAT,
        {"SECURITY_EVENT_COLLECTION_METHOD_ID": sid("NL_SECURITY", f"2000000000000 + {CGNAT_LOG}"),
         "SECURITY_EVENT_ID": sid("NL_NAT_EVENT", "ip.IP_N")},
        where="ip.KIND = 'CGNAT'", label="NAT events -> the CGNAT allocation log"))
    seen = f"""(SELECT ATTACK_VECTOR, CAUSE, COUNT(*) AS N, MIN(STARTED_TS)::DATE AS FIRST_D, MAX(STARTED_TS)::DATE AS LAST_D,
        MIN(ATTACK_DESCRIPTION) AS DESCR, MAX(ATTACK_GBPS) AS PEAK_GBPS, SUM(ACCOUNTS_ACCESSED) AS ACCOUNTS,
        COUNT_IF(ACCOUNTS_ACCESSED > 0) AS WITH_ACCOUNTS
 FROM {W}.W_SEC_INCIDENT GROUP BY GROUPING SETS ((ATTACK_VECTOR), (CAUSE))) i"""
    results = ("CASE v.RESULT_KIND WHEN 'DDOS' THEN 'Tráfego de pico até ' || REPLACE(TO_VARCHAR(i.PEAK_GBPS, 'FM9990.0'), '.', ',') "
               "|| ' Gbit/s contra o alvo, sem serviço até à mitigação' "
               "WHEN 'CONTAS' THEN i.ACCOUNTS || ' contas de clientes acedidas em ' || i.WITH_ACCOUNTS || ' ataques' ELSE i.DESCR END")
    seen_txt = "'Registada em ' || i.N || ' incidentes, de ' || TO_VARCHAR(i.FIRST_D, 'YYYY-MM-DD') || ' a ' || TO_VARCHAR(i.LAST_D, 'YYYY-MM-DD')"
    s.append(Entity(
        "SECURITY_THREAT_TECHNIQUE", f"{vals(['K', 'VECTOR', 'TECH_TYPE', 'CWE', 'RESULT_KIND'], TECHNIQUES)} JOIN {seen} ON i.ATTACK_VECTOR = v.VECTOR",
        sid("NL_SECURITY", "v.K"),
        {"SECURITY_THREAT_TECHNIQUE.TYPE": "v.TECH_TYPE", "CWE_USED": "v.CWE", "UNAUTHORIZED_RESULTS": results,
         "ROOT_ENTITY.ID": "'TEC-' || LPAD(v.K::VARCHAR, 2, '0')", "ROOT_ENTITY.NAME": "v.VECTOR", "ROOT_ENTITY.DESCRIPTION": seen_txt},
        label="attack techniques of the incidents"))
    s.append(Entity(
        "SECURITY_THREAT", f"{vals(['K', 'CAUSE', 'THREAT_TYPE'], THREATS)} JOIN {seen} ON i.CAUSE = v.CAUSE",
        sid("NL_SECURITY", "1000000000000 + v.K"),
        {"SECURITY_THREAT.TYPE": "v.THREAT_TYPE", "ROOT_ENTITY.ID": "'AME-' || LPAD(v.K::VARCHAR, 2, '0')", "ROOT_ENTITY.NAME": "v.CAUSE",
         "ROOT_ENTITY.DESCRIPTION": seen_txt},
        label="threat catalogue: the causes of the incidents"))
    # Resources hit: the cells of a failed site (and its backhaul when transmission was lost), and the
    # router and IPv4 address a DDoS target's access had when the attack began.
    impact = sid("SEC_IMPACT", "i.SEC_N")
    s.append(Entity(
        "RESOURCE_SECURITY_ENTITY", f"{W}.W_SEC_INCIDENT i JOIN {W}.W_CELL c ON c.SITE_N = i.SITE_N",
        sid("NL_SECURITY", "3000000000000 + i.SEC_N * 100 + c.CELL_N - c.SITE_N * 100"),
        {"RESOURCE_SECURITY_ENTITY.RESOURCE_ID": sid("CELL_EQUIPMENT", "c.CELL_N"), "SECURITY_INCIDENT_ASSESSMENT_ID": impact},
        where="c.START_DATE <= i.STARTED_TS::DATE", label="failed radio sites' cells (network integrity incidents)"))
    s.append(Entity(
        "RESOURCE_SECURITY_ENTITY", f"{W}.W_SEC_INCIDENT i JOIN {W}.W_BACKHAUL b ON b.SITE_N = i.SITE_N",
        sid("NL_SECURITY", "3000000000000 + i.SEC_N * 100 + 99"),
        {"RESOURCE_SECURITY_ENTITY.RESOURCE_ID": sid("PHYS_LINK", "b.LINK_N"), "SECURITY_INCIDENT_ASSESSMENT_ID": impact},
        where="i.CAUSE LIKE '%transmissão%'", label="failed sites' backhaul links (transmission lost)"))
    targets = (f"{W}.W_SEC_INCIDENT i JOIN {ADDRS} ON a.CUST_N = i.TARGET_CUST_N AND a.FAMILY = 'IPv4' "
               "AND a.VALID_FROM <= i.STARTED_TS::DATE AND COALESCE(a.VALID_TO, '9999-12-31') > i.STARTED_TS::DATE")
    for j, resource, what in ((1, sid("LINE_IPV4", "a.IP_N"), "IPv4 addresses"), (2, sid("DEVICE", "a.LINE_SEQ * 10 + a.DEV_KIND"), "routers")):
        s.append(Entity(
            "RESOURCE_SECURITY_ENTITY", targets, sid("NL_SECURITY", f"4000000000000 + i.SEC_N * 1000 + {j}"),
            {"RESOURCE_SECURITY_ENTITY.RESOURCE_ID": resource, "SECURITY_INCIDENT_ASSESSMENT_ID": impact},
            label=f"DDoS targets' {what}"))

    # --- market shares measure the competitors' performance -----------------------------------------------------
    s.append(Link(
        "MARKET_STATISTIC_MEASURES_PEFORMANCE_OF",
        f"""(SELECT ORG_N, 1::NUMBER(6, 0) AS K FROM {W}.W_COMPETITOR WHERE MOBILE_SHARE_4Q2025 IS NOT NULL
 UNION ALL SELECT ORG_N, 2 FROM {W}.W_COMPETITOR WHERE FIXED_BROADBAND_SHARE_4Q2025 IS NOT NULL
 UNION ALL SELECT c.ORG_N, 10 + g.SEG_N FROM {W}.W_COMPETITOR_SEGMENT c JOIN {W}.L_SEGMENT g ON g.CUST_TYPE = c.CUST_TYPE) x""",
        {"PARTY_ROLE_ID": sid("COMPETITOR", "x.ORG_N"), "MARKET_STATISTIC_ID": ext(MARKET_STATS, "x.ORG_N * 100 + x.K")},
        label="market share -> the competitor it measures"))
    return s


def checks() -> str:
    """Storyline checks (warn only): what the service problems hit against the counts they store, and
    the event alarms' root causes."""
    return f"""
-- A fixed cut's accesses are its AFFECTED_SERVICE_NUMBER; a site outage's mobile services can only be
-- fewer than its count of every line homed on the site; every event site-down alarm sits on a mains failure.
INSERT INTO {W}.V_RESULT
WITH a AS (
  SELECT p.SERVICE_PROBLEM_ID, p.AFFECTED_SERVICE_NUMBER AS STORED,
         COUNT_IF(cf.SERVICE_SPECIFICATION_ID = {sid('CFS_SPEC', '2')}) AS BROADBAND, COUNT(l.AFFECTED_SERVICES_ID) AS LINKS
  FROM SID_CORE.SERVICE.SERVICE_PROBLEM p
  LEFT JOIN SID_CORE.SERVICE.SERVICE_PROBLEM_HAS_AFFECTED_SERVICES l ON l.PROBLEM_ID = p.SERVICE_PROBLEM_ID
  LEFT JOIN SID_CORE.SERVICE.SERVICE cf ON cf.SERVICE_ID = l.AFFECTED_SERVICES_ID
  WHERE FLOOR(p.SERVICE_PROBLEM_ID / 1e13) = {CODES['SERVICE_PROBLEM']}
  GROUP BY 1, 2
), d AS (
  SELECT COUNT(*) AS DOWN, COUNT(u.RESOURCE_ALARM_ID) AS ON_MAINS
  FROM SID_CORE.COMMON.RESOURCE_ALARM r
  LEFT JOIN (SELECT DISTINCT RESOURCE_ALARM_ID FROM SID_CORE.COMMON.ALARM_HAS_UNDERLYING_ALARMS) u ON u.RESOURCE_ALARM_ID = r.RESOURCE_ALARM_ID
  WHERE r.SPECIFIC_PROBLEM = 'Site fora de serviço: baterias esgotadas'
)
SELECT 'STORY', 'Fixed cuts whose accesses differ from AFFECTED_SERVICE_NUMBER: ' || COUNT_IF(SERVICE_PROBLEM_ID >= {sid('SERVICE_PROBLEM', FP_BASE)} AND BROADBAND <> STORED),
       IFF(COUNT_IF(SERVICE_PROBLEM_ID >= {sid('SERVICE_PROBLEM', FP_BASE)} AND BROADBAND <> STORED) = 0, 'OK', 'WARN'), '0',
       CURRENT_TIMESTAMP()::TIMESTAMP_NTZ FROM a
UNION ALL
SELECT 'STORY', 'Site outages whose mobile services differ from AFFECTED_SERVICE_NUMBER: ' || COUNT_IF(SERVICE_PROBLEM_ID < {sid('SERVICE_PROBLEM', FP_BASE)} AND LINKS <> STORED)
       || '; services linked ' || SUM(IFF(SERVICE_PROBLEM_ID < {sid('SERVICE_PROBLEM', FP_BASE)}, LINKS, 0)) || ' of '
       || SUM(IFF(SERVICE_PROBLEM_ID < {sid('SERVICE_PROBLEM', FP_BASE)}, STORED, 0)) || ' lines counted',
       IFF(COUNT_IF(SERVICE_PROBLEM_ID < {sid('SERVICE_PROBLEM', FP_BASE)} AND LINKS <> STORED) = 0, 'OK', 'WARN'), '0',
       CURRENT_TIMESTAMP()::TIMESTAMP_NTZ FROM a
UNION ALL
SELECT 'STORY', 'Battery-exhausted site-down alarms on a mains failure: ' || ON_MAINS || ' of ' || DOWN, IFF(ON_MAINS = DOWN, 'OK', 'WARN'),
       'all', CURRENT_TIMESTAMP()::TIMESTAMP_NTZ FROM d;
"""
