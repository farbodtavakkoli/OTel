"""SID load module (data release V5): network operations detail, from 02_world_99g_network_ops: the NOC's
tracking records of every service problem, its operators' notes on the alarms they worked, and one master
problem per real event over the problems it caused; the configurations of OLTs, routers and radio cells with
their templates; the cable routes of the outside-plant GIS; the central offices' street addresses; the
cooling unit of every radio site and central office; who owns the customers' equipment; the shipments that
answered the stock requests; remote line tests; the revenue assurance team's objectives and reviews.
writeback_specs(): the revenue assurance cases on the controls' findings, which exist only after the
semantic phase (loads/__init__.py renders them into 95_sid_writeback.sql)."""
from __future__ import annotations

from sidload import Entity, Link

from . import interactions_links  # noqa: F401  (registers GEO_PLACE: the central offices' properties)
from .accounts_links import CONTROLS, RA_KPI, RA_PARAMETER
from .assurance import FIXED_PROBLEMS, FP_BASE, OUTAGES
from .catalog import vals
from .fulfilment import CTT_TRACKING
from .ids import CODES, W, register, sid
from .writeback import CORE, FINDINGS

register("network_ops", {
    "NOP_TRACK": 341,     # TRACKING_RECORD n = W_NETOPS_TRACK.TRACK_N
    "NOP_COMMENT": 342,   # COMMENT n = W_NETOPS_ALARM_NOTE.NOTE_N
    "NOP_MASTER": 343,    # master SERVICE_PROBLEM n = W_NETOPS_MASTER.MASTER_N
    "NOP_ROUTE": 344,     # NETWORK_ROUTE n = CABLE_N; NETWORK_ROUTE_SECTION 1e12 + CABLE_N * 100 + K; GEOGRAPHIC_LOCATION_TYPE 2e12 + k
    "NOP_CONFIG": 345,    # CONFIGURATION_SPECIFICATION level SPEC_K; CONFIGURATION level: OLT 1e12 + OLT_N * 10 + V, cell 2e12 + CELL_N,
                          # router 3e12 + its DEVICE number (LINE_SEQ * 10 + MOD(DEVICE_N, 10)) * 10 + CFG_K
    "NOP_COOLING": 346,   # COOLING_DEVICE n = COOLING_N; its PLACE_PHYSICAL_RESOURCE_ASSOC 1e12 + COOLING_N
    "NOP_OWNS": 347,      # OWNS_RESOURCE_DETAILS n = the device's DEVICE number, LINE_SEQ * 10 + MOD(DEVICE_N, 10)
    "NOP_TEST": 348,      # SERVICE_TEST (TEST level) n = TEST_N; TEST_SPECIFICATION 1e12 + k; SERVICE_TEST_SPEC 2e12 + k
    "NOP_RA": 349,        # RA ASSESSMENT n = REVIEW_N; ITEM 1e12 + REVIEW_N * 100 + ITEM_K; RESULT 2e12 + same (RECOMMENDATION + 50);
                          # OBJECTIVE 3e12 + OBJ_K
    "NOP_PLACE": 5,       # central offices' URBAN_PROPERTY_ADDRESS n = DICOFRE; PROPERTY_ADDRESS_ASSOCIATION 1e12 + DICOFRE
    "NOP_TRANSFER": 6,    # STOCK_ITEM_SHIPMENT n = REQUEST_N; its item 1e12 + n, tracking 2e12 + n, checkpoints 3e12 + n * 10 + K
})
# The revenue assurance cases come after the semantic phase, in the writeback's codes (753-756 are writeback.py's).
register("writeback", {"NOP_RA_CASE": 757, "NOP_RA_ACTION": 758, "NOP_RA_RESPONSE": 759})

E12 = "1000000000000"
END = "'<% end_date %>'"
STAFF = 8100   # the revenue assurance team among SnowTelco's staff persons and employee roles (base codes 125, 126, 128)


def num(x: str, fmt: str = "FM9999990.0") -> str:
    """A decimal as Portuguese text (comma decimal)."""
    return f"REPLACE(TO_VARCHAR({x}, '{fmt}'), '.', ',')"


# --- the NOC: master problems, tracking records, alarm notes --------------------------------------------
# A master's affected services are its children's (assurance.py's site outages and fixed-plant problems).
MASTERS = f"""(SELECT m.*, COALESCE(s.N, 0) + COALESCE(f.N, 0) AS AFFECTED, t.LAST_TS
 FROM {W}.W_NETOPS_MASTER m
 LEFT JOIN (SELECT o.EVENT_KEY, SUM(ROUND(o.LINES_SERVED / <% scale %>)) AS N FROM {OUTAGES} WHERE o.EVENT_KEY IS NOT NULL GROUP BY 1) s
        ON s.EVENT_KEY = m.EVENT_KEY
 LEFT JOIN (SELECT fp.EVENT_KEY, SUM(ROUND(fp.ACCESSES / <% scale %>)) AS N FROM {FIXED_PROBLEMS} GROUP BY 1) f ON f.EVENT_KEY = m.EVENT_KEY
 LEFT JOIN (SELECT EVENT_KEY, MAX(TS) AS LAST_TS FROM {W}.W_NETOPS_TRACK WHERE PROBLEM_KIND = 'MASTER' GROUP BY 1) t ON t.EVENT_KEY = m.EVENT_KEY) m"""
TRACKED = f"""{W}.W_NETOPS_TRACK t
LEFT JOIN {FIXED_PROBLEMS} ON t.PROBLEM_KIND = 'FIXED' AND fp.EVENT_KEY = t.EVENT_KEY AND fp.AREA_KIND = t.AREA_KIND AND fp.AREA_N = t.AREA_N
LEFT JOIN {W}.W_NETOPS_MASTER m ON t.PROBLEM_KIND = 'MASTER' AND m.EVENT_KEY = t.EVENT_KEY"""

# --- configurations -------------------------------------------------------------------------------------
OLT_CFG = f"{W}.W_NETOPS_OLT_FW f"
CELL_CFG = f"{W}.W_NETOPS_CELL_CONFIG c JOIN {W}.W_NETOPS_CONFIG_SPEC s ON s.KIND = 'CELULA' AND s.MATCH_KEY = c.TECHNOLOGY || '|' || c.BAND"
CPE_CFG = f"""{W}.W_NETOPS_CPE_CONFIG c
JOIN {W}.W_LINE l ON l.LINE_N = c.LINE_N
JOIN {W}.W_NETOPS_CONFIG_SPEC s ON s.KIND = 'ROUTER' AND s.MATCH_KEY = c.MODEL
LEFT JOIN {W}.W_NETOPS_CONFIG_SPEC lp ON lp.KIND = 'LINHA' AND lp.MATCH_KEY = c.TECH || '|' || c.COMPONENT"""

# --- cable routes -----------------------------------------------------------------------------------------
SECTION_KINDS = [  # k, world kind, location type, map symbol
    (1, "SAIDA_CENTRAL", "Troço de saída da central (tubagem própria)", "TRC-SAI-CT"),
    (2, "SAIDA_ARMARIO", "Troço de saída do armário de rua (tubagem própria)", "TRC-SAI-ARM"),
    (3, "CONDUTA_MEO", "Troço em conduta da MEO (oferta ORAC)", "TRC-ORAC"),
    (4, "CONDUTA_PROPRIA", "Troço em conduta própria", "TRC-CND"),
    (5, "POSTES_MEO", "Troço aéreo em postes da MEO (oferta ORAP)", "TRC-ORAP"),
    (6, "POSTES_EREDES", "Troço aéreo em apoios da E-REDES", "TRC-EREDES"),
    (7, "POSTES_PROPRIOS", "Troço aéreo em postes próprios", "TRC-POS"),
    (8, "FACHADA", "Troço em fachada de edifícios", "TRC-FACH"),
    (9, "ENTRADA_ARMARIO", "Troço de entrada no armário de rua", "TRC-ENT-ARM"),
    (10, "ENTRADA_EDIFICIO", "Troço de entrada no edifício (tubagem ITED)", "TRC-ITED"),
    (11, "LIGACAO_CAIXA", "Troço de ligação à caixa de terminação ótica", "TRC-CTO"),
    (12, "DESVIO", "Troço de desvio por obras de terceiros", "TRC-DESV"),
]
KINDS = vals(["K", "KIND", "NAME", "SYMBOL"], SECTION_KINDS)
SECTIONS = f"""{W}.W_NETOPS_ROUTE_SECTION r
JOIN {W}.W_CABLE c ON c.CABLE_N = r.CABLE_N
JOIN (SELECT * FROM {KINDS}) k ON k.KIND = r.SECTION_KIND"""
SECTION_ID = sid("NOP_ROUTE", f"{E12} + r.CABLE_N * 100 + r.K")

# --- central offices and cooling ------------------------------------------------------------------------------
CO_PROPERTY = "GEO_PLACE", f"3 * {E12} + a.DICOFRE::NUMBER"   # interactions_links.py's EXCHANGE_LOCATION of each central office
COOLING_SPECS = [  # resource specification n (base code RESOURCE_SPEC, W11's 8101-8199), world kind, code, name, description
    (8101, "AC_SHELTER", "AC-SHELTER", "Ar condicionado de shelter (split, N+1)",
     "Duas unidades split de expansão direta em redundância N+1 que climatizam o shelter de um site em cobertura"),
    (8102, "AC_ARMARIO", "AC-ARMARIO", "Ar condicionado DC de armário exterior",
     "Unidade de ar condicionado a -48 V DC montada na porta do armário exterior de um site em torre"),
    (8103, "PERMUTADOR", "PERMUTADOR-AR", "Permutador de calor ar-ar de armário exterior",
     "Permutador de calor ar-ar com ventiladores e sem compressor: arrefecimento passivo do armário exterior de um site em torre"),
    (8104, "AC_SALA", "AC-SALA-TECNICA", "Climatização de precisão de sala técnica (N+1)",
     "Duas unidades de climatização de precisão em redundância N+1 na sala técnica de uma central, que arrefecem os bastidores dos OLT"),
]
COOLING = f"""(SELECT c.*, k.SPEC_N, k.NAME AS SPEC_NAME, co.DICOFRE
 FROM {W}.W_NETOPS_COOLING c
 JOIN (SELECT * FROM {vals(["SPEC_N", "KIND", "CODE", "NAME", "DESCR"], COOLING_SPECS)}) k ON k.KIND = c.KIND
 LEFT JOIN {W}.W_CO co ON c.IS_CO AND co.CO_SITE_N = c.SITE_N) c"""

# --- equipment ownership: SnowTelco's lent routers and TV boxes, the handsets customers bought ----------------------
OWNED = f"""(SELECT d.DEVICE_N, d.DEVICE_TYPE, d.SERIAL, d.INSTALL_DATE, MOD(d.DEVICE_N, 10) AS KIND, l.LINE_SEQ, l.CUST_N,
        r.RETURN_KIND, r.RETURN_DATE, r.LINE_END
 FROM {W}.W_DEVICE d
 JOIN {W}.W_LINE l ON l.LINE_N = d.LINE_N
 LEFT JOIN {W}.W_NETOPS_CPE_RETURN r ON r.DEVICE_N = d.DEVICE_N
 WHERE d.DEVICE_TYPE IN ('ONT_ROUTER', 'ROUTER_DSL', 'TV_BOX', 'HANDSET')) o"""
OWNED_DESCR = (
    "IFF(o.DEVICE_TYPE = 'HANDSET', 'Vendido ao cliente em ' || TO_VARCHAR(o.INSTALL_DATE, 'DD/MM/YYYY') || ': propriedade do cliente desde a compra', "
    "'Propriedade da SnowTelco cedida ao cliente em comodato desde ' || TO_VARCHAR(o.INSTALL_DATE, 'DD/MM/YYYY')"
    " || CASE o.RETURN_KIND WHEN 'TROCA' THEN '; substituído pelo equipamento da nova linha e recolhido em ' || TO_VARCHAR(o.RETURN_DATE, 'DD/MM/YYYY')"
    "   WHEN 'LOJA' THEN '; devolvido numa loja em ' || TO_VARCHAR(o.RETURN_DATE, 'DD/MM/YYYY')"
    "   WHEN 'CTT' THEN '; devolvido pelos CTT em ' || TO_VARCHAR(o.RETURN_DATE, 'DD/MM/YYYY')"
    "   WHEN 'RECOLHA' THEN '; recolhido no domicílio em ' || TO_VARCHAR(o.RETURN_DATE, 'DD/MM/YYYY')"
    "   WHEN 'NAO_DEVOLVIDO' THEN '; não devolvido após a cessação de ' || TO_VARCHAR(o.LINE_END, 'DD/MM/YYYY')"
    "   WHEN 'PENDENTE' THEN '; devolução pendente após a cessação de ' || TO_VARCHAR(o.LINE_END, 'DD/MM/YYYY') ELSE '' END)")

# --- stock transfers -------------------------------------------------------------------------------------------------
TRANSFERS = f"{W}.W_NETOPS_TRANSFER t"
SHIP_REF = "IFF(t.KIND = 'ARMAZEM_CENTRAL', 'REC-', 'TRF-') || YEAR(t.REQUESTED_DATE) || '-' || LPAD(t.REQUEST_N::VARCHAR, 5, '0')"

# --- line tests ---------------------------------------------------------------------------------------------------------
TEST_SPECS = [  # k, name, CFS (TRUE) or RFS specification, its local n, what the test sets and measures
    (1, "Teste de linha ótica do ONT", False, 2,
     "Teste remoto ao acesso GPON ou XGS-PON a partir do OLT: registo do ONT, potência ótica recebida e transmitida no ONT, "
     "potência recebida no OLT e distância medida"),
    (2, "Teste de linha DSL no portal grossista da MEO", False, 3,
     "Teste ao lacete de cobre do acesso grossista: estado de sincronismo, débitos sincronizados, margem de ruído e atenuação"),
    (3, "Teste de velocidade (BBF TR-143)", True, 2,
     "Débito descendente e ascendente e latência medidos entre o BNG e o router do cliente"),
    (4, "Teste de registo e chamada VoIP", False, 6,
     "Registo SIP do telefone fixo no IMS e chamada de teste com medição da qualidade de voz (MOS)"),
    (5, "Verificação de registo e sessão de dados móvel", True, 1,
     "Consulta ao HSS e ao PGW: registo do cartão na rede, célula da última atividade e sessão de dados ativa"),
]
TSPECS = vals(["K", "NAME", "IS_CFS", "SPEC_N", "DESCR"], TEST_SPECS)
TESTS = f"""(SELECT t.*, l.LINE_SEQ, o.OLT_CODE, sp.NAME AS SPEC_NAME,
        'OT-' || YEAR(w.REQUESTED_ON) || '-' || LPAD(w.WORK_ORDER_N::VARCHAR, 9, '0') AS WO_REF,
        'TT-' || TO_VARCHAR(k.OPENED_TS, 'YYYYMMDD') || '-' || k.TICKET_N AS TT_REF
 FROM {W}.W_NETOPS_LINE_TEST t
 JOIN {W}.W_LINE l ON l.LINE_N = t.LINE_N
 JOIN (SELECT * FROM {TSPECS}) sp ON sp.K = t.SPEC_K
 LEFT JOIN {W}.W_OLT o ON o.OLT_N = t.OLT_N
 LEFT JOIN {W}.W_WORK_ORDER w ON w.WORK_ORDER_N = t.WORK_ORDER_N
 LEFT JOIN {W}.W_TICKET k ON k.TICKET_N = t.TICKET_N) t"""
TEST_WHY = ("CASE t.TRIGGER_KIND WHEN 'INSTALACAO' THEN 'na instalação (' || t.WO_REF || ')' "
            "WHEN 'AVARIA' THEN 'no pedido de avaria ' || t.TT_REF ELSE 'no fecho da reparação (' || t.WO_REF || ')' END")
TEST_MEASURES = (
    "CASE t.SPEC_K "
    f"WHEN 1 THEN IFF(t.RX_DBM IS NULL, '', 'potência recebida no ONT ' || {num('t.RX_DBM', 'FM990.00')} || ' dBm, transmitida '"
    f"  || {num('t.TX_DBM', 'FM990.00')} || ' dBm, recebida no OLT ' || {num('t.OLT_RX_DBM', 'FM990.00')} || ' dBm; distância ao OLT '"
    f"  || {num('t.DIST_KM', 'FM990.00')} || ' km. ') "
    "WHEN 2 THEN IFF(t.SYNC_DOWN_KBPS IS NULL, 'atenuação ' || " + num("t.ATTEN_DB") + " || ' dB. ', 'sincronismo a ' || t.SYNC_DOWN_KBPS || '/' "
    "  || t.SYNC_UP_KBPS || ' kbit/s, margem de ruído ' || " + num("t.SNR_DB") + " || ' dB, atenuação ' || " + num("t.ATTEN_DB") + " || ' dB. ') "
    "WHEN 3 THEN 'débito descendente ' || " + num("t.DOWN_MBPS") + " || ' Mbit/s, ascendente ' || " + num("t.UP_MBPS")
    + " || ' Mbit/s, latência ' || " + num("t.LATENCY_MS") + " || ' ms. ' "
    "WHEN 4 THEN 'registo SIP ativo no IMS; chamada de teste concluída (MOS ' || " + num("t.MOS", "FM0.00") + " || '). ' "
    "ELSE COALESCE('célula ' || t.CELL_NAME || IFF(t.LAST_SEEN_MIN IS NULL, '', ', última atividade há ' || t.LAST_SEEN_MIN || ' min') || '. ', '') END")
TEST_RESULT = (
    "CASE t.OUTCOME "
    "WHEN 'OK' THEN CASE t.SPEC_K WHEN 3 THEN 'Resultado: débito de acordo com o tarifário.' WHEN 4 THEN 'Resultado: serviço de voz ativo.' "
    "  WHEN 5 THEN 'Resultado: cartão registado e sessão de dados ativa; sem avaria na rede.' "
    "  ELSE IFF(t.TRIGGER_KIND = 'AVARIA', 'Resultado: sem avaria na linha; pedido resolvido remotamente.', 'Resultado: sem avaria na linha.') END "
    "WHEN 'LOS' THEN 'Resultado: sem sinal ótico no ONT (LOS): avaria na fibra; enviado técnico (' || t.WO_REF || ').' "
    "WHEN 'POTENCIA_BAIXA' THEN 'Resultado: potência ótica abaixo do limite de funcionamento (conector ou fibra danificados); enviado técnico (' || t.WO_REF || ').' "
    "WHEN 'ONT_SEM_RESPOSTA' THEN 'Resultado: ONT sem resposta no OLT (equipamento avariado ou sem alimentação); enviado técnico (' || t.WO_REF || ').' "
    "WHEN 'CORTE_REDE' THEN 'Resultado: sem sinal; acesso afetado por um corte de rede em curso.' "
    "WHEN 'SEM_SINCRONISMO' THEN 'Resultado: linha sem sincronismo; avaria na rede de cobre comunicada à MEO e enviado técnico (' || t.WO_REF || ').' "
    "WHEN 'RUIDO' THEN 'Resultado: margem de ruído baixa e erros na linha; enviado técnico (' || t.WO_REF || ').' "
    "WHEN 'SITE_EM_BAIXO' THEN 'Resultado: o site da célula está sem serviço; problema de rede em curso.' "
    "ELSE 'Resultado: telemóvel sem registo na rede há mais de duas horas; pedido ao cliente que reinicie o equipamento.' END")

# --- revenue assurance: the team, objectives and reviews ---------------------------------------------------------------
RA_STAFF = f"{W}.W_NETOPS_RA_STAFF r"
PERSON = sid("STAFF_PERSON", f"{STAFF} + r.K")
CONTROL_NAMES = vals(["K", "NAME"], [(k, f"{code} {name}") for k, code, name, *_ in CONTROLS])
ITEMS = f"""{W}.W_NETOPS_RA_REVIEW_ITEM i
LEFT JOIN (SELECT * FROM {CONTROL_NAMES}) c ON c.K = i.J"""
ITEM_ID = sid("NOP_RA", f"{E12} + i.REVIEW_N * 100 + i.ITEM_K")

# --- revenue assurance cases (writeback): one per control and month of use whose findings breach the objective, and one
# for each of the two controls run once (RA-05, RA-06). The controls ran on the last day of the data (writeback.py dates
# every finding then), so the cases open that morning, worked by the analyst of the control; the late roaming and the
# lost revenue close the same day, what can still be billed or cleaned up stays open.
CASES = f"""(SELECT x.*, cn.NAME AS CONTROL_NAME, o.TARGET, o.TOLERANCE_PCT, st.GIVEN_NAME || ' ' || st.FAMILY_NAMES AS ANALYST,
        x.K * 1000 + COALESCE(DATEDIFF(month, '<% start_date %>', x.ITEM_MONTH), 0) AS CASE_N,
        'CGR-RA0' || x.K || COALESCE('-' || TO_VARCHAR(x.ITEM_MONTH, 'YYYYMM'), '') AS REF,
        DATEADD(minute, 540 + 20 * (x.K - 1), {END}::TIMESTAMP_NTZ) AS OPENED_TS, x.K IN (1, 3, 4) AS IS_CLOSED,
        DATEADD(minute, 540 + 20 * (x.K - 1) + 240 + MOD(ABS(HASH(x.K, x.ITEM_MONTH, 'nop_case')), 180), {END}::TIMESTAMP_NTZ) AS CLOSED_TS
 FROM (SELECT f.K, f.ITEM_MONTH, COUNT(*) AS N, SUM(f.AMOUNT_EUR) AS EUR FROM {FINDINGS} GROUP BY 1, 2) x
 JOIN {W}.W_NETOPS_RA_OBJECTIVE o ON o.J = x.K
 JOIN {W}.W_NETOPS_RA_STAFF st ON st.K = 2 + MOD(x.K - 1, 3)
 JOIN (SELECT * FROM {CONTROL_NAMES}) cn ON cn.K = x.K
 WHERE x.N > o.TARGET * (1 + o.TOLERANCE_PCT / 100)) c"""
CASE_FINDINGS = f"""(SELECT f.K, f.RN, f.ITEM_MONTH, c.CASE_N
 FROM {FINDINGS} JOIN {CASES} ON c.K = f.K AND EQUAL_NULL(c.ITEM_MONTH, f.ITEM_MONTH)) x"""
CASE_DESCR = (
    "c.N || ' ocorrências' || COALESCE(' no mês de utilização ' || TO_VARCHAR(c.ITEM_MONTH, 'MM/YYYY'), '') "
    f"|| COALESCE(', ' || {num('c.EUR', 'FM9999990.00')} || ' € sem IVA', '') || ', acima do objetivo de ' || c.TARGET "
    "|| IFF(c.TOLERANCE_PCT > 0, ' com ' || c.TOLERANCE_PCT || '% de tolerância', '') || '. Analista: ' || c.ANALYST")
ACTION_STEPS = [  # control k, step, action, done, its output
    (1, 1, "Análise dos consumos de roaming faturados mais tarde", True, "Confirmado: todos foram faturados em faturas posteriores, sem perda de receita"),
    (2, 1, "Análise dos consumos por faturar", True, "Confirmado: consumos tarifados que falharam o seu ciclo de faturação"),
    (2, 2, "Faturação dos consumos na próxima fatura", False, None),
    (3, 1, "Análise dos consumos prescritos", True, "Confirmado: registos TAP recebidos mais de seis meses depois do consumo"),
    (3, 2, "Registo da receita perdida", True, "Receita perdida registada; sem recuperação possível (Lei 23/96, artigo 10.º)"),
    (4, 1, "Análise dos consumos tarifados após a fatura final", True, "Confirmado: consumos tarifados depois da fatura final da conta"),
    (4, 2, "Registo da receita perdida", True, "Receita perdida registada; cobrança ao antigo cliente não prosseguida pelo baixo valor"),
    (5, 1, "Análise das contas de faturação sem cliente", True, "Confirmado: contas deixadas pela migração do sistema de faturação anterior"),
    (5, 2, "Encerramento das contas de faturação sem cliente", False, None),
    (6, 1, "Análise dos indivíduos duplicados", True, "Confirmado: cópias do sistema de faturação e de um antigo sistema das lojas"),
    (6, 2, "Unificação dos indivíduos duplicados", False, None),
]
ACTIONS = f"""(SELECT c.*, s.STEP, s.NAME AS ACTION_NAME, s.DONE, s.OUTPUT, c.CASE_N * 10 + s.STEP AS ACTION_N
 FROM {CASES} JOIN (SELECT * FROM {vals(["K", "STEP", "NAME", "DONE", "OUTPUT"], ACTION_STEPS)}) s ON s.K = c.K) a"""
RESPONSES = (
    "CASE c.K WHEN 1 THEN 'Causa: registos TAP dos parceiros de roaming recebidos depois do ciclo de faturação. Correção: faturados nas faturas seguintes. "
    f"Valor faturado mais tarde: ' || {num('c.EUR', 'FM9999990.00')} || ' € sem IVA, sem perda.' "
    "WHEN 2 THEN 'Causa: consumos tarifados que falharam o seu ciclo de faturação. Correção: faturação na próxima fatura do cliente (em curso). "
    f"Valor a recuperar: ' || {num('c.EUR', 'FM9999990.00')} || ' € sem IVA.' "
    "WHEN 3 THEN 'Causa: registos TAP recebidos mais de seis meses depois do consumo. Correção: nenhuma, prescrito (Lei 23/96, artigo 10.º). "
    f"Receita perdida: ' || {num('c.EUR', 'FM9999990.00')} || ' € sem IVA.' "
    "WHEN 4 THEN 'Causa: consumos tarifados depois da fatura final da conta. Correção: nenhuma, cobrança não prosseguida. "
    f"Receita perdida: ' || {num('c.EUR', 'FM9999990.00')} || ' € sem IVA.' "
    "WHEN 5 THEN 'Causa: contas deixadas pela migração do sistema de faturação anterior. Correção: encerramento das contas sem cliente (planeado).' "
    "ELSE 'Causa: cópias de indivíduos criadas pelo sistema de faturação e por um antigo sistema das lojas. Correção: unificação dos duplicados (planeada).' END")
RA_TABLES = [  # the levels the cases, actions and responses write, with their key (their rows are in the codes 757-759)
    ("COMMON.REVENUE_ASSURANCE_TROUBLE_TICKET", "REVENUE_ASSURANCE_TROUBLE_TICKET_ID"), ("COMMON.TROUBLE_TICKET", "TROUBLE_TICKET_ID"),
    ("COMMON.REVENUE_ASSURANCE_RESPONSE", "REVENUE_ASSURANCE_RESPONSE_ID"), ("COMMON.RESPONSE", "RESPONSE_ID"),
    ("COMMON.BUSINESS_INTERACTION", "BUSINESS_INTERACTION_ID"),
    ("COMMON.REVENUE_ASSURANCE_ACTION", "REVENUE_ASSURANCE_ACTION_ID"), ("COMMON.ACTIVITY", "ACTIVITY_ID"),
    ("COMMON.PROJECT_ELEMENT", "PROJECT_ELEMENT_ID"), ("COMMON.ENTITY", "ENTITY_ID"), ("COMMON.ROOT_ENTITY", "ROOT_ENTITY_ID"),
    ("COMMON.REVENUE_ASSURANCE_VIOLATION_TRIGGERS", "REVENUE_ASSURANCE_TROUBLE_TICKET_ID"),
    ("COMMON.RA_PARM_VALUE_TRIGGERS_RA_VIOLATION", "REVENUE_ASSURANCE_VIOLATION_ID"),   # its rows are all this module's
]
UNDO = "\n".join(
    f"DELETE FROM {CORE}.{t} WHERE _SOURCE_SYSTEM = 'SNOWTELCO_SYNTH' AND {k} >= "
    + ("7530000000000000 AND {k} < 7540000000000000;" if t.endswith("RA_PARM_VALUE_TRIGGERS_RA_VIOLATION") else "7570000000000000 AND {k} < 7600000000000000;").format(k=k)
    for t, k in RA_TABLES)


def specs() -> list:
    s: list = []
    # --- master problems over the problems of each event ---------------------------------------------------------
    s.append(Entity(
        "SERVICE_PROBLEM", MASTERS, sid("NOP_MASTER", "m.MASTER_N"),
        {"AFFECTED_SERVICE_NUMBER": "m.AFFECTED", "PROBLEM_IDENTIFIER": "m.MASTER_REF", "CATEGORY": "'Incidente maior'",
         "PROBLEM.DESCRIPTION": "'Problema principal ' || m.EVENT_LABEL || ': ' || m.SITE_PROBLEMS || ' sites sem serviço e ' "
                                "|| m.FIXED_PROBLEMS || ' áreas da rede fixa cortadas'",
         "REASON": "CASE WHEN m.EVENT_KEY LIKE 'BLACKOUT%' THEN 'Falha geral da rede elétrica: ' || m.EVENT_LABEL "
                   "WHEN m.EVENT_KEY LIKE 'FIRE%' THEN 'Incêndio: ' || m.EVENT_LABEL ELSE 'Intempérie: ' || m.EVENT_LABEL END",
         "TIME_RAISED": "m.DECLARED_TS", "TIME_CHANGED": "m.LAST_TS", "PRIORITY": "1", "PROBLEM_ESCALATION": "4",
         "ACTIVITY_STATUS": "IFF(m.RESOLVED_TS IS NULL, 'Em curso', 'Resolvido')", "CLEAR_STATUS": "IFF(m.RESOLVED_TS IS NULL, 'Ativo', 'Limpo')",
         "ACK_STATUS": "'Reconhecido'", "ORIGINATING_SYSTEM": "'NOC - gestão de incidentes maiores'",
         "RESPONSIBLE_PARTY": "'NOC SnowTelco: gestor do incidente ' || m.MANAGER_ID",
         "IMPACT_PATTERNS": "'Serviços móveis e fixos nas áreas atingidas pelo evento'", "FIRST_ALERT": "'Problemas de vários sites e áreas no mesmo evento'"},
        label="master problems: one per real event over its site outages and plant cuts"))
    s.append(Link("PROBLEM_HAS_UNDERLYING_PROBLEMS", f"{W}.W_NETOPS_MASTER m JOIN {W}.W_SITE_OUTAGE o ON o.EVENT_KEY = m.EVENT_KEY",
                  {"PARENT_PROBLEMS_ID": sid("NOP_MASTER", "m.MASTER_N"), "UNDERLYING_PROBLEMS_ID": sid("SERVICE_PROBLEM", "o.OUTAGE_N")},
                  label="master problem -> site outages of its event"))
    s.append(Link("PROBLEM_HAS_UNDERLYING_PROBLEMS", f"{W}.W_NETOPS_MASTER m JOIN {FIXED_PROBLEMS} ON fp.EVENT_KEY = m.EVENT_KEY",
                  {"PARENT_PROBLEMS_ID": sid("NOP_MASTER", "m.MASTER_N"), "UNDERLYING_PROBLEMS_ID": sid("SERVICE_PROBLEM", f"{FP_BASE} + fp.FP_N")},
                  label="master problem -> fixed-plant problems of its event"))

    # --- the NOC's journal -------------------------------------------------------------------------------------------
    s.append(Link("TRACKING_RECORD", f"{W}.W_NETOPS_TRACK t",
                  {"TRACKING_RECORD_ID": sid("NOP_TRACK", "t.TRACK_N"), "DESCRIPTION": "t.DESCRIPTION", "SYSTEM_ID": "t.SYSTEM_ID",
                   "TIME": "t.TS", "USER_ID": "t.USER_ID"},
                  label="tracking records: who acknowledged, assigned, escalated, resolved and closed each problem"))
    s.append(Link("PROBLEM_HAS_TRACKING_RECORDS", TRACKED,
                  {"TRACKING_RECORDS_ID": sid("NOP_TRACK", "t.TRACK_N"),
                   "PROBLEM_ID": f"CASE t.PROBLEM_KIND WHEN 'SITE' THEN {sid('SERVICE_PROBLEM', 't.OUTAGE_N')} "
                                 f"WHEN 'FIXED' THEN {sid('SERVICE_PROBLEM', f'{FP_BASE} + fp.FP_N')} ELSE {sid('NOP_MASTER', 'm.MASTER_N')} END"},
                  label="service problem -> its tracking records"))
    s.append(Link("COMMENT", f"{W}.W_NETOPS_ALARM_NOTE n",
                  {"COMMENT_ID": sid("NOP_COMMENT", "n.NOTE_N"), "COMMENT": "n.NOTE", "SYSTEM_ID": "n.SYSTEM_ID", "TIME": "n.TS", "USER_ID": "n.USER_ID"},
                  label="operators' notes on the alarms they worked (TMF642 comments)"))
    s.append(Link("ALARM_HAS_COMMENT", f"{W}.W_NETOPS_ALARM_NOTE n",
                  {"COMMENTS_ID": sid("NOP_COMMENT", "n.NOTE_N"), "RESOURCE_ALARM_ID": sid("ALARM", "n.ALARM_N")},
                  label="alarm -> its notes"))

    # --- configuration templates and configurations ----------------------------------------------------------------------
    s.append(Entity(
        "RESOURCE_CONFIG_SPEC", f"{W}.W_NETOPS_CONFIG_SPEC c", sid("NOP_CONFIG", "c.SPEC_K"),
        {"ID": "c.CODE", "NAME": "c.NAME", "DESCRIPTION": "c.DESCRIPTION", "VERSION": "'1'",
         "VALID_FOR_START_DATE_TIME": "c.VALID_FROM::TIMESTAMP_NTZ", "RESOURCE_SPECIFICATION2_ID": sid("RESOURCE_SPEC", "c.RESOURCE_SPEC_N")},
        label="configuration templates: line and service profiles, router, OLT and cell baselines"))
    s.append(Entity(
        "RESOURCE_CONFIGURATION", OLT_CFG, sid("NOP_CONFIG", f"{E12} + f.OLT_N * 10 + f.V"),
        {"RESOURCE2_ID": sid("OLT_EQUIPMENT", "f.OLT_N"), "CONFIGURATION_SPECIFICATION_ID": sid("NOP_CONFIG", "IFF(f.MODEL LIKE 'Huawei%', 10, 11)"),
         "VERSION": "f.RELEASE", "DATE_CREATED": "f.VALID_FROM", "VALID_FOR_START_DATE_TIME": "f.VALID_FROM", "VALID_FOR_END_DATE_TIME": "f.VALID_TO",
         "DESCRIPTION": "f.OLT_CODE || ': software ' || f.RELEASE || IFF(f.PLANT_WORK_N IS NULL, ' (versão do ciclo anual anterior)', "
                        "' (atualização de ' || TO_VARCHAR(f.VALID_FROM, 'DD/MM/YYYY') || ')') || '; perfis de linha GPON 200 Mb, 500 Mb e 1 Gb' "
                        "|| IFF(f.XGS_FROM IS NOT NULL AND f.XGS_FROM < COALESCE(f.VALID_TO, '9999-12-31'), ' e XGS-PON 1 Gb (placas XGS-PON desde ' "
                        "|| TO_VARCHAR(f.XGS_FROM, 'DD/MM/YYYY') || ')', '') || '; perfil de serviço SP-FTTH-3P'"},
        label="OLT configurations: software release and PON profiles, by version"))
    s.append(Entity(
        "RESOURCE_CONFIGURATION", CELL_CFG, sid("NOP_CONFIG", f"2 * {E12} + c.CELL_N"),
        {"RESOURCE2_ID": sid("CELL_EQUIPMENT", "c.CELL_N"), "CONFIGURATION_SPECIFICATION_ID": sid("NOP_CONFIG", "s.SPEC_K"), "VERSION": "'1'",
         "DATE_CREATED": "c.START_DATE::TIMESTAMP_NTZ", "VALID_FOR_START_DATE_TIME": "c.START_DATE::TIMESTAMP_NTZ",
         "DESCRIPTION": f"c.CELL_NAME || ': PCI ' || c.PCI || ', inclinação elétrica ' || {num('c.TILT_DEG')} || ' graus, potência máxima ' "
                        "|| c.MAX_POWER_W || ' W, canal de ' || c.CHANNEL_MHZ || ' MHz (' || c.ANTENNAS || ')'"},
        label="cell configurations: PCI, tilt and power"))
    s.append(Entity(
        "RESOURCE_CONFIGURATION", CPE_CFG, sid("NOP_CONFIG", f"3 * {E12} + (l.LINE_SEQ * 10 + MOD(c.DEVICE_N, 10)) * 10 + c.CFG_K"),
        {"RESOURCE2_ID": sid("DEVICE", "l.LINE_SEQ * 10 + MOD(c.DEVICE_N, 10)"), "CONFIGURATION_SPECIFICATION_ID": sid("NOP_CONFIG", "s.SPEC_K"),
         "VERSION": "c.RELEASE", "DATE_CREATED": "c.VALID_FROM", "VALID_FOR_START_DATE_TIME": "c.VALID_FROM", "VALID_FOR_END_DATE_TIME": "c.VALID_TO",
         "DESCRIPTION": "'Firmware ' || c.RELEASE || IFF(c.CAUSE = 'CAMPANHA', ' (campanha de atualização remota)', ' (carregado na primeira ligação)') "
                        "|| COALESCE('; perfil de linha ' || lp.CODE || ' e perfil de serviço SP-FTTH-3P', '; acesso VDSL2/ADSL2+ grossista da MEO') "
                        "|| '; rede Wi-Fi ' || c.SSID"},
        label="router configurations: firmware by version, line and service profiles, Wi-Fi"))

    # --- cable routes -----------------------------------------------------------------------------------------------------
    s.append(Link("GEOGRAPHIC_LOCATION_TYPE", KINDS,
                  {"GEOGRAPHIC_LOCATION_TYPE_ID": sid("NOP_ROUTE", f"2 * {E12} + v.K"), "NAME": "v.NAME", "SYMBOL": "v.SYMBOL"},
                  label="kinds of cable route section"))
    s.append(Entity(
        "NETWORK_ROUTE", f"{W}.W_CABLE c", sid("NOP_ROUTE", "c.CABLE_N"),
        {"NAME": "IFF(c.KIND = 'FEEDER', 'Percurso do cabo de alimentação do ', 'Percurso do cabo de distribuição da ') || c.UNIT_CODE",
         "PLACE.ID": "'PRC-' || c.UNIT_CODE", "PLACE.VALID_FOR_START_DATE_TIME": "c.BUILT_DATE::TIMESTAMP_NTZ"},
        label="cable routes (one per feeder and distribution cable)"))
    s.append(Entity(
        "NETWORK_ROUTE_SECTION", SECTIONS, SECTION_ID,
        {"RELATIVE_ELEVATION": f"IFF(r.ELEVATION_M > 0, '+', '') || {num('r.ELEVATION_M', 'FM90.0')} || ' m'", "GEOMETRY": "r.GEOMETRY",
         "ACCURACY": "r.ACCURACY", "GEOGRAPHIC_LOCATION_TYPE_ID": sid("NOP_ROUTE", f"2 * {E12} + k.K"),
         "PLACE.ID": "'TRC-' || c.UNIT_CODE || '-' || LPAD(r.K::VARCHAR, 2, '0')",
         "PLACE.VALID_FOR_START_DATE_TIME": "r.VALID_FROM", "PLACE.VALID_FOR_END_DATE_TIME": "r.VALID_TO"},
        label="route sections: ducts, trenches, pole spans and façades, with their geometry and depth or height"))
    s.append(Link("NETWORK_ROUTE_IS_COMPOSED_OF", f"{W}.W_NETOPS_ROUTE_SECTION r",
                  {"NETWORK_ROUTE_SECTION_ID": SECTION_ID, "NETWORK_ROUTE_ID": sid("NOP_ROUTE", "r.CABLE_N")},
                  label="cable route -> its sections"))

    # --- central offices' addresses ------------------------------------------------------------------------------------------
    s.append(Entity(
        "URBAN_PROPERTY_ADDRESS", f"{W}.W_NETOPS_CO_ADDRESS a", sid("NOP_PLACE", "a.DICOFRE::NUMBER"),
        {"STREET_TYPE": "a.STREET_TYPE", "STREET_NAME": "a.STREET_NAME", "STREET_NR_FIRST": "a.DOOR_NUMBER::VARCHAR",
         "POST_CODE": "a.CP4 || '-' || a.CP3", "LOCALITY": "a.POSTAL_DESIGNATION", "COUNTRY": "'Portugal'", "STATE_OR_PROVINCE": "a.DISTRICT",
         "PLACE.ID": "'MOR-CT-' || a.DICOFRE", "PLACE.VALID_FOR_START_DATE_TIME": "a.SINCE::TIMESTAMP_NTZ"},
        label="central offices' street addresses"))
    s.append(Link("PROPERTY_ADDRESS_ASSOCIATION", f"{W}.W_NETOPS_CO_ADDRESS a",
                  {"PROPERTY_ADDRESS_ASSOCIATION_ID": sid("NOP_PLACE", f"{E12} + a.DICOFRE::NUMBER"),
                   "URBAN_PROPERTY_ADDRESS_ID": sid("NOP_PLACE", "a.DICOFRE::NUMBER"), "PROPERTY_ID": sid(*CO_PROPERTY),
                   "TYPE": "'Principal'", "RELATIVE_MODIFIER": "'Edifício da central de ' || a.MUNICIPALITY",
                   "VALID_FOR_START_DATE_TIME": "a.SINCE::TIMESTAMP_NTZ"},
                  label="central office -> its street address"))

    # --- cooling ----------------------------------------------------------------------------------------------------------
    s.append(Entity("PHYSICAL_RESOURCE_SPEC", vals(["SPEC_N", "KIND", "CODE", "NAME", "DESCR"], COOLING_SPECS), sid("RESOURCE_SPEC", "v.SPEC_N"),
                    {"STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "'2008-01-01'::TIMESTAMP_NTZ",
                     "ROOT_ENTITY.ID": "'RS-' || v.CODE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
                    label="cooling unit specifications"))
    spec = sid("RESOURCE_SPEC", "c.SPEC_N")
    s.append(Entity(
        "COOLING_DEVICE", COOLING, sid("NOP_COOLING", "c.COOLING_N"),
        {"HAS_ACTIVE_COOLING": "c.HAS_ACTIVE_COOLING", "EQUIPMENT_HOLDER2_ID": sid("RACK", "c.RACK_N"),
         "EQUIPMENT_ID": f"IFF(c.IS_CO, {sid('OLT_EQUIPMENT', 'c.RACK_N - 100000')}, NULL)",
         "HOT_SWAPPABLE": "FALSE", "REMOVABLE": "TRUE", "REPLACEABLE": "TRUE", "ADMINISTRATIVE_STATE": "1", "PHYSICAL_ALARM_REPORTING_ENABLED": "TRUE",
         "ADDITIONAL_INFO": f"c.UNITS || IFF(c.UNITS = 1, ' unidade de ', ' unidades de ') || {num('c.UNIT_KW')} || ' kW' "
                            "|| IFF(c.UNITS = 2, ' em redundância N+1', '')",
         "SERIAL_NUMBER": "c.SERIAL", "MANUFACTURE_DATE": "DATEADD(day, -30 - MOD(ABS(HASH(c.COOLING_N, 'nop_mfg')), 150), c.INSTALL_DATE)::TIMESTAMP_NTZ",
         "POWER_STATE": "1", "USAGE_STATE": "1", "PHYSICAL_RESOURCE_SPEC_ID": spec, "RESOURCE_SPECIFICATION_ID": spec,
         "ROOT_ENTITY.ID": "'CLM-' || IFF(c.IS_CO, 'CT-', '') || c.SITE_CODE", "ROOT_ENTITY.NAME": "c.SPEC_NAME || ' - ' || c.SITE_CODE",
         "ROOT_ENTITY.DESCRIPTION": "IFF(c.IS_CO, 'Sala técnica da central de ' || c.SITE_CODE, 'Armário do site ' || c.SITE_CODE) "
                                    "|| ' | instalado em ' || TO_VARCHAR(c.INSTALL_DATE, 'DD/MM/YYYY')"},
        label="cooling units of the radio sites and central offices"))
    s.append(Link("PLACE_PHYSICAL_RESOURCE_ASSOC", COOLING,
                  {"PLACE_PHYSICAL_RESOURCE_ASSOC_ID": sid("NOP_COOLING", f"{E12} + c.COOLING_N"),
                   "PLACE_ID": f"IFF(c.IS_CO, {sid('GEO_PLACE', f'3 * {E12} + c.DICOFRE::NUMBER')}, {sid('SITE', 'c.SITE_N')})",
                   "PHYSICAL_RESOURCE_ID": sid("NOP_COOLING", "c.COOLING_N"),
                   "PLACE_ROLE": "IFF(c.IS_CO, 'Instalado na sala técnica da central', 'Instalado no site')",
                   "VALID_FOR_START_DATE_TIME": "c.INSTALL_DATE::TIMESTAMP_NTZ"},
                  label="cooling unit -> its site or central office"))

    # --- who owns the customers' equipment ------------------------------------------------------------------------------------
    s.append(Entity(
        "OWNS_RESOURCE_DETAILS", OWNED, sid("NOP_OWNS", "o.LINE_SEQ * 10 + o.KIND"),
        {"PARTY_ROLE_ID": f"IFF(o.DEVICE_TYPE = 'HANDSET', {sid('CUSTOMER', 'o.CUST_N')}, {sid('SERVICE_PROVIDER', '1')})",
         "RESOURCE_ID": sid("DEVICE", "o.LINE_SEQ * 10 + o.KIND"), "ROOT_ENTITY.ID": "'PRP-' || o.SERIAL",
         "ROOT_ENTITY.NAME": "IFF(o.DEVICE_TYPE = 'HANDSET', 'Equipamento vendido ao cliente', 'Equipamento cedido em comodato')",
         "ROOT_ENTITY.DESCRIPTION": OWNED_DESCR},
        label="ownership of the customers' equipment: routers and TV boxes lent, handsets sold"))

    # --- transfers and supplier shipments that answered the stock requests -------------------------------------------------------
    s.append(Link(
        "STOCK_ITEM_SHIPMENT", TRANSFERS,
        {"STOCK_ITEM_SHIPMENT_ID": sid("NOP_TRANSFER", "t.REQUEST_N"), "ID": SHIP_REF, "ACTION_REQUESTED": "'Realizar'",
         "REQUEST_TYPE": "IFF(t.KIND = 'ARMAZEM_CENTRAL', 'Receção de encomenda ao fornecedor', 'Transferência entre locais de stock') || ' (' || t.CARRIER || ')'",
         "REQUESTED_DATE": "t.REQUESTED_DATE::TIMESTAMP_NTZ",
         "PARTY_ROLE_ID": sid("SUPPLIER_ROLE", "COALESCE(t.SUPPLIER_ORG_N, t.CARRIER_ORG_N)"), "PLACE_ID": sid("SHOP_ADDRESS", "t.TO_LOC_N"),
         "STOCK_LOCATION_ID": f"IFF(t.FROM_LOC_N IS NULL, NULL, {sid('STOCK_LOCATION', 't.FROM_LOC_N')})",
         "STOCK_LOCATION2_ID": sid("STOCK_LOCATION", "t.TO_LOC_N")},
        label="stock transfers and supplier shipments (origin -> requesting location)"))
    s.append(Link(
        "STOCK_ITEM_SHIPMENT_ITEM", TRANSFERS,
        {"STOCK_ITEM_SHIPMENT_ITEM_ID": sid("NOP_TRANSFER", f"{E12} + t.REQUEST_N"), "ID": SHIP_REF + " || '-01'", "QUANTITY": "t.QUANTITY",
         "STOCK_ITEM_ID": sid("STOCK_ITEM", "t.ITEM_N"), "STOCK_ITEM_SHIPMENT_ID": sid("NOP_TRANSFER", "t.REQUEST_N")},
        label="transfer items"))
    s.append(Link(
        "SHIPMENT_TRACKING", TRANSFERS,
        {"SHIPMENT_TRACKING_ID": sid("NOP_TRANSFER", f"2 * {E12} + t.REQUEST_N"), "ID": "'SEG-' || " + SHIP_REF,
         "CARRIER_SHIPMENT_ID": "t.TRACKING_CODE",
         "CARRIER_TRACKING_URL": f"IFF(t.CARRIER_ORG_N IS NULL, NULL, '{CTT_TRACKING}' || t.TRACKING_CODE || '&SearchInput=' || t.TRACKING_CODE)",
         "ESTIMATED_DELIVERY_DATE": "t.DELIVERED_TS", "STATUS": "'Entregue'", "PLACE_ID": sid("SHOP_ADDRESS", "t.TO_LOC_N"),
         "PLACE2_ID": f"IFF(t.FROM_LOC_N IS NULL, NULL, {sid('SHOP_ADDRESS', 't.FROM_LOC_N')})",
         "STOCK_ITEM_SHIPMENT_ID": sid("NOP_TRANSFER", "t.REQUEST_N")},
        label="transfer tracking"))
    s.append(Link(
        "SHIPMENT_CHECK_POINT", f"{W}.W_NETOPS_TRANSFER_STEP c",
        {"SHIPMENT_CHECK_POINT_ID": sid("NOP_TRANSFER", f"3 * {E12} + c.REQUEST_N * 10 + c.K"), "DATE": "c.TS", "MESSAGE": "c.MESSAGE",
         "SHIPMENT_TRACKING_ID": sid("NOP_TRANSFER", f"2 * {E12} + c.REQUEST_N")},
        label="transfer checkpoints"))
    s.append(Link("STOCK_ITEM_SHIPMENT_REALIZES_SI_REQUEST", TRANSFERS,
                  {"STOCK_ITEM_REQUEST_ID": sid("STOCK_REQUEST", "t.REQUEST_N"), "STOCK_ITEM_SHIPMENT_ID": sid("NOP_TRANSFER", "t.REQUEST_N")},
                  label="stock request -> the shipment that fulfilled it"))

    # --- remote line tests -----------------------------------------------------------------------------------------------------
    s.append(Link("TEST_SPECIFICATION", TSPECS,
                  {"TEST_SPECIFICATION_ID": sid("NOP_TEST", f"{E12} + v.K"), "NAME": "v.NAME", "DESCRIPTION": "v.DESCR",
                   "VALID_FOR_START_DATE_TIME": "'2018-03-01'::TIMESTAMP_NTZ"},
                  label="line test specifications"))
    s.append(Entity("SERVICE_TEST_SPEC", TSPECS, sid("NOP_TEST", f"2 * {E12} + v.K"),
                    {"TEST_SPECIFICATION3_ID": sid("NOP_TEST", f"{E12} + v.K"),
                     "SERVICE_SPECIFICATION_ID": f"IFF(v.IS_CFS, {sid('CFS_SPEC', 'v.SPEC_N')}, {sid('RFS_SPEC', 'v.SPEC_N')})"},
                    label="line tests per service specification"))
    s.append(Entity(
        "SERVICE_TEST", TESTS, sid("NOP_TEST", "t.TEST_N"),
        {"NAME": "t.SPEC_NAME", "MODE": "'ONDEMAND'", "ADMIN_STATE": "'UNLOCKED'", "STATE": "'Concluído'",
         "DESCRIPTION": f"'Teste remoto de ' || TO_VARCHAR(t.TS, 'DD/MM/YYYY HH24:MI') || ' ' || {TEST_WHY} || ': ' "
                        f"|| IFF(t.SPEC_K = 1 AND t.OLT_CODE IS NOT NULL, 'ONT no ' || t.OLT_CODE || '; ', '') || {TEST_MEASURES} || {TEST_RESULT}",
         "TEST_SPECIFICATION_ID": sid("NOP_TEST", f"{E12} + t.SPEC_K"),
         "SERVICE_ID": f"IFF(t.SPEC_K IN (3, 5), {sid('CFS', 't.LINE_SEQ')}, {sid('RFS', 't.LINE_SEQ')})"},
        label="remote line tests at installation, on fault tickets and after repairs"))

    # --- revenue assurance: the team, its objectives and its reviews --------------------------------------------------------------
    s.append(Entity("INDIVIDUAL", RA_STAFF, PERSON,
                    {"PARTY.ID": "r.STAFF_NO", "PARTY.VALID_FOR_START_DATE_TIME": "r.HIRE_DATE::TIMESTAMP_NTZ",
                     "GENDER": "IFF(r.GENDER = 'F', 'Feminino', 'Masculino')", "ALIVE_DURING": "TO_VARCHAR(r.BIRTH_DATE, 'YYYY-MM-DD') || '/'",
                     "SKILLS": "IFF(r.K = 5, 'Auditoria interna; garantia de receita', 'Garantia de receita: faturação, roaming e interligação')"},
                    label="the revenue assurance team and its internal auditor (individuals)"))
    s.append(Entity("INDIVIDUAL_NAME", RA_STAFF, sid("STAFF_PERSON_NAME", f"{STAFF} + r.K"),
                    {"INDIVIDUAL_ID": PERSON, "PARTY_ID": PERSON, "LANGUAGE_ID": sid("LANGUAGE", "1"),
                     "GIVEN_NAMES": "r.GIVEN_NAME", "FAMILY_NAMES": "r.FAMILY_NAMES", "PREFERRED_GIVEN_NAME": "r.GIVEN_NAME",
                     "FORMATTED_NAME": "r.GIVEN_NAME || ' ' || r.FAMILY_NAMES", "LEGAL_NAME": "r.GIVEN_NAME || ' ' || r.FAMILY_NAMES",
                     "FORM_OF_ADDRESS": "IFF(r.GENDER = 'F', 'Sra.', 'Sr.')", "PARTY_NAME.VALID_FOR_START_DATE_TIME": "r.HIRE_DATE::TIMESTAMP_NTZ"},
                    label="names of the revenue assurance team"))
    s.append(Entity("WORKFORCE_EMPLOYEE_ROLE", RA_STAFF, sid("WF_EMPLOYEE_ROLE", f"{STAFF} + r.K"),
                    {"PARTY_ID": PERSON, "ORGANIZATION_ID": sid("PROVIDER_PARTY", "1"), "PARTY_ROLE.STATUS": "'Ativo'",
                     "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "r.HIRE_DATE::TIMESTAMP_NTZ",
                     "SKILL_LEVEL": "CASE WHEN r.K IN (1, 5) THEN 'Sénior' WHEN r.K = 4 THEN 'Júnior' ELSE 'Pleno' END",
                     "ROOT_ENTITY.ID": "r.STAFF_NO", "ROOT_ENTITY.NAME": "r.ROLE", "ROOT_ENTITY.DESCRIPTION": "r.UNIT || ' | utilizador ' || r.USER_ID"},
                    label="the revenue assurance team as SnowTelco employees"))
    objective = sid("NOP_RA", f"3 * {E12} + o.OBJ_K")
    s.append(Link(
        "REVENUE_ASSURANCE_OBJECTIVE", f"{W}.W_NETOPS_RA_OBJECTIVE o",
        {"REVENUE_ASSURANCE_OBJECTIVE_ID": objective, "NAME": "o.NAME", "DESCRIPTION": "o.DESCRIPTION",
         "CONFORMANCE_TARGET": "o.TARGET::VARCHAR || IFF(o.IS_SHARE, '%', '')", "CONFORMANCE_COMPARATOR": "o.COMPARATOR",
         "CONFORMANCE_PERIOD": "o.CONFORMANCE_PERIOD", "THRESHOLD_TARGET": "o.THRESHOLD_PCT || '%'", "TOLERANCE_TARGET": "o.TOLERANCE_PCT || '%'",
         "TOLERANCE_PERIOD": "o.TOLERANCE_PERIOD", "GRACE_PERIODS": "o.GRACE_PERIODS", "VALID_FOR_START_DATE_TIME": "o.VALID_FROM::TIMESTAMP_NTZ"},
        label="revenue assurance objectives for the controls' measures and the roaming gap"))
    s.append(Link("REVENUE_ASSURANCE_PARMETER_MEASURED_BASED_UPON", f"{W}.W_NETOPS_RA_OBJECTIVE o",
                  {"REVENUE_ASSURANCE_OBJECTIVE_ID": objective, "REVENUE_ASSURANCE_PARAMETER_ID": sid("ACC_CATALOG", f"{RA_KPI} + o.J")},
                  label="objective -> the measure it sets a target for"))
    s.append(Link(
        "REVENUE_ASSURANCE_ASSESSMENT", f"{W}.W_NETOPS_RA_REVIEW r",
        {"REVENUE_ASSURANCE_ASSESSMENT_ID": sid("NOP_RA", "r.REVIEW_N"), "ID": "'AGR-' || YEAR(r.STARTED) || '-' || LPAD(r.REVIEW_N::VARCHAR, 2, '0')",
         "RA_ASSESSMENT_TYPE": "r.REVIEW_TYPE", "DESCRIPTION": "r.NAME || ': ' || r.DESCRIPTION",
         "DATE_CREATED": "r.CREATED::TIMESTAMP_NTZ", "DATE_STARTED": "r.STARTED::TIMESTAMP_NTZ", "DATE_COMPLETE": "r.COMPLETED::TIMESTAMP_NTZ"},
        label="revenue assurance reviews"))
    s.append(Link("PARTY_ROLE_INVOLVED_IN_RA_ASSESSMENT", f"{W}.W_NETOPS_RA_REVIEWER x",
                  {"REVENUE_ASSURANCE_ASSESSMENT_ID": sid("NOP_RA", "x.REVIEW_N"), "PARTY_ROLE_ID": sid("WF_EMPLOYEE_ROLE", f"{STAFF} + x.STAFF_K")},
                  label="review -> its reviewers"))
    s.append(Link(
        "REVENUE_ASSURANCE_ASSESSMENT_ITEM", ITEMS,
        {"REVENUE_ASSURANCE_ASSESSMENT_ITEM_ID": ITEM_ID, "REVENUE_ASSURANCE_ASSESSMENT_ID": sid("NOP_RA", "i.REVIEW_N"),
         "DATE_STARTED": "i.STARTED::TIMESTAMP_NTZ", "DATE_COMPLETE": "i.COMPLETED::TIMESTAMP_NTZ",
         "DESCRIPTION": "IFF(i.J = 21, 'Lacuna diária de roaming fora da UE', 'Controlo ' || c.NAME)"},
        label="review items: one per control or measure assessed"))
    s.append(Link("REVENUE_ASSURANCE_PARAMETER_EVALUATED_BY", ITEMS,
                  {"REVENUE_ASSURANCE_ASSESSMENT_ITEM_ID": ITEM_ID,
                   "REVENUE_ASSURANCE_PARAMETER_ID": f"IFF(i.J = 21, {sid('ACC_CATALOG', f'{RA_KPI} + 21')}, {sid('ACC_CATALOG', f'{RA_PARAMETER} + i.J')})"},
                  label="review item -> the control or measure it assesses"))
    s.append(Link("REVENUE_ASSURANCE_ASSESSMENT_RESULT", ITEMS,
                  {"REVENUE_ASSURANCE_ASSESSMENT_RESULT_ID": sid("NOP_RA", f"2 * {E12} + i.REVIEW_N * 100 + i.ITEM_K"),
                   "REVENUE_ASSURANCE_ASSESSMENT_ITEM_ID": ITEM_ID, "DATE_CREATED": "i.COMPLETED::TIMESTAMP_NTZ", "DESCRIPTION": "i.RESULT"},
                  label="review results"))
    s.append(Entity("REVENUE_ASSURANCE_RECOMMENDATION", ITEMS, sid("NOP_RA", f"2 * {E12} + 50 + i.REVIEW_N * 100 + i.ITEM_K"),
                    {"REVENUE_ASSURANCE_ASSESSMENT_ITEM_ID": ITEM_ID, "DATE_CREATED": "i.COMPLETED::TIMESTAMP_NTZ",
                     "DESCRIPTION": "i.RECOMMENDATION || ' (' || i.REC_STATUS || ')'"},
                    where="i.RECOMMENDATION IS NOT NULL", label="review recommendations and their outcome"))
    return s


def checks() -> str:
    """Storyline checks (V_RESULT, warn only), read from SID: every master problem groups problems of its
    event, and a router runs one firmware version at a time (each ends when the next starts)."""
    master, config = CODES["NOP_MASTER"], CODES["NOP_CONFIG"]
    childless = "COUNT(IFF(u.PARENT_PROBLEMS_ID IS NULL, 1, NULL))"   # COUNT_IF is NULL over no rows
    overlap = "COUNT(IFF(NEXT_START IS NOT NULL AND (END_TS IS NULL OR END_TS > NEXT_START), 1, NULL))"
    return f"""
-- Network operations detail (data release V5): master problems and router firmware versions.
INSERT INTO {W}.V_RESULT
SELECT 'STORY', 'Master problems grouping no problem = ' || {childless} || ' of ' || COUNT(*),
       IFF(COUNT(*) > 0 AND {childless} = 0, 'OK', 'WARN'), '0', CURRENT_TIMESTAMP()::TIMESTAMP_NTZ
FROM SID_CORE.COMMON.PROBLEM p
LEFT JOIN (SELECT DISTINCT PARENT_PROBLEMS_ID FROM SID_CORE.COMMON.PROBLEM_HAS_UNDERLYING_PROBLEMS) u ON u.PARENT_PROBLEMS_ID = p.PROBLEM_ID
WHERE p.PROBLEM_ID >= {master}e13 AND p.PROBLEM_ID < {master + 1}e13
UNION ALL
SELECT 'STORY', 'Router firmware versions overlapping the next one = ' || {overlap} || ' of ' || COUNT(*),
       IFF(COUNT(*) > 0 AND {overlap} = 0, 'OK', 'WARN'), '0', CURRENT_TIMESTAMP()::TIMESTAMP_NTZ
FROM (SELECT c.VALID_FOR_END_DATE_TIME AS END_TS,
             LEAD(c.VALID_FOR_START_DATE_TIME) OVER (PARTITION BY r.RESOURCE2_ID ORDER BY c.VALID_FOR_START_DATE_TIME, c.CONFIGURATION_ID) AS NEXT_START
      FROM SID_CORE.RESOURCE.RESOURCE_CONFIGURATION r
      JOIN SID_CORE.COMMON.CONFIGURATION c ON c.CONFIGURATION_ID = r.RESOURCE_CONFIGURATION_ID
      WHERE r.RESOURCE_CONFIGURATION_ID >= {config}e13 + 3e12 AND r.RESOURCE_CONFIGURATION_ID < {config}e13 + 4e12);
"""


def writeback_specs() -> list:
    """The revenue assurance cases on the controls' findings (writeback.py's violations and measure values), their
    actions and responses. This phase can run again on the same load, so it first removes its own rows."""
    s: list = [UNDO]
    case = sid("NOP_RA_CASE", "c.CASE_N")
    s.append(Entity(
        "REVENUE_ASSURANCE_TROUBLE_TICKET", CASES, case,
        {"TROUBLE_TICKET.NAME": "c.REF || ': ' || c.CONTROL_NAME || COALESCE(' - ' || TO_VARCHAR(c.ITEM_MONTH, 'MM/YYYY'), '')",
         "TROUBLE_TICKET.DESCRIPTION": CASE_DESCR,
         "SEVERITY": "CASE WHEN c.K IN (2, 3, 4) THEN 'Alta' WHEN c.K = 1 THEN 'Baixa' ELSE 'Média' END",
         "TICKET_TYPE": "'Garantia de receita'", "TROUBLE_DETECTION_DATE": f"{END}::TIMESTAMP_NTZ",
         "SERVICE_RESTORED_DATE": "IFF(c.IS_CLOSED, c.CLOSED_TS, NULL)",
         "TROUBLE_TICKET_STATE": "IFF(c.IS_CLOSED, 'Fechado', 'Em curso')", "TROUBLE_STATE": "IFF(c.IS_CLOSED, 4, 2)",
         "BUSINESS_INTERACTION.ID": "c.REF", "START_DATE": "c.OPENED_TS", "END_DATE": "IFF(c.IS_CLOSED, c.CLOSED_TS, NULL)",
         "BUSINESS_INTERACTION.STATUS": "IFF(c.IS_CLOSED, 'Fechado', 'Aberto')", "BUSINESS_INTERACTION.DESCRIPTION": "c.CONTROL_NAME || ': ' || " + CASE_DESCR},
        label="revenue assurance cases: one per control and month of use above its objective"))
    s.append(Link("REVENUE_ASSURANCE_VIOLATION_TRIGGERS", CASE_FINDINGS,
                  {"REVENUE_ASSURANCE_VIOLATION_ID": sid("WB_RA_VIOLATION", f"x.K * {E12} + x.RN"),
                   "REVENUE_ASSURANCE_TROUBLE_TICKET_ID": sid("NOP_RA_CASE", "x.CASE_N")},
                  label="revenue assurance case -> the findings it covers"))
    # writeback.py's measure values: findings of control k per month of use (k <= 4) or at the run (k = 5, 6)
    s.append(Link("RA_PARM_VALUE_TRIGGERS_RA_VIOLATION", CASE_FINDINGS,
                  {"REVENUE_ASSURANCE_VIOLATION_ID": sid("WB_RA_VIOLATION", f"x.K * {E12} + x.RN"),
                   "REVENUE_ASSURANCE_PARM_VALUE_ID": sid("WB_RA_VALUE", f"x.K * 10000000000 + DATEDIFF(day, '<% start_date %>', "
                                                                         f"COALESCE(x.ITEM_MONTH, {END}::DATE)) * 1000")},
                  label="measure value above its objective -> the findings it raised"))
    s.append(Entity(
        "REVENUE_ASSURANCE_ACTION", ACTIONS, sid("NOP_RA_ACTION", "a.ACTION_N"),
        {"REVENUE_ASSURANCE_TROUBLE_TICKET_ID": sid("NOP_RA_CASE", "a.CASE_N"), "ACTIVITY_NR": "a.REF || '-A' || a.STEP",
         "ACTIVITY.NAME": "a.ACTION_NAME", "ACTIVITY.STATUS": "IFF(a.DONE, 'Concluída', 'Planeada')", "PROJECT_ELEMENT.STATUS": "IFF(a.DONE, 'Concluída', 'Planeada')",
         "CREATION_DATE": "a.OPENED_TS", "INPUT": "a.N || ' ocorrências do caso ' || a.REF", "OUTPUT": "a.OUTPUT",
         "ACTIVITY.VALID_FOR_START_DATE_TIME": "IFF(a.DONE, DATEADD(minute, 60 * (a.STEP - 1), a.OPENED_TS), NULL)",
         "ACTIVITY.VALID_FOR_END_DATE_TIME": "IFF(a.DONE, IFF(a.IS_CLOSED AND a.STEP = 2 OR a.K = 1, a.CLOSED_TS, DATEADD(minute, 60 * a.STEP, a.OPENED_TS)), NULL)",
         "PLANNED_START": "IFF(a.DONE, NULL, CASE a.K WHEN 2 THEN '2026-12-01' WHEN 5 THEN '2026-12-14' ELSE '2027-01-11' END)",
         "PLANNED_END": "IFF(a.DONE, NULL, CASE a.K WHEN 2 THEN '2026-12-31' WHEN 5 THEN '2026-12-31' ELSE '2027-03-31' END)",
         "ROOT_ENTITY.ID": "a.REF || '-A' || a.STEP", "ROOT_ENTITY.NAME": "a.ACTION_NAME", "ROOT_ENTITY.DESCRIPTION": "'Analista: ' || a.ANALYST"},
        label="revenue assurance actions on each case"))
    s.append(Entity(
        "REVENUE_ASSURANCE_RESPONSE", CASES, sid("NOP_RA_RESPONSE", "c.CASE_N"),
        {"REVENUE_ASSURANCE_ACTION_ID": sid("NOP_RA_ACTION", "c.CASE_N * 10 + IFF(c.K = 1, 1, 2)"),
         "BUSINESS_INTERACTION.ID": "c.REF || '-R'", "START_DATE": "c.OPENED_TS", "END_DATE": "IFF(c.IS_CLOSED, c.CLOSED_TS, NULL)",
         "BUSINESS_INTERACTION.STATUS": "IFF(c.IS_CLOSED, 'Concluída', 'Em curso')", "BUSINESS_INTERACTION.DESCRIPTION": RESPONSES},
        label="revenue assurance responses: root cause, correction and amount of each case"))
    return s
