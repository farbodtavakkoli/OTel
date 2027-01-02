"""Performance and service levels: daily KPIs per radio cell, per OLT and per backhaul
link, hourly cell KPIs on 28-29 April 2025 (blackout), KPI threshold rules and the
crossings they raised, and the service level agreements of business customers with their
specifications, monthly performance, credits and notifications."""
from __future__ import annotations

from sidload import Entity, Link

from .catalog import vals
from .ids import W, register, sid
from .usage import measure_rows

register("performance", {
    "SLA_AGREEMENT_SPEC": 614, "SLA_ITEM_SPEC": 615, "SLA_TERM_SPEC": 616, "SLA_TERM": 617, "SLA_APPLICABILITY": 618,
    "SLA_EXPRESSION": 619, "METRIC_CATEGORY": 620, "METRIC_METHOD": 621, "METRIC_DEF_CONSEQUENCE": 622, "METRIC_JOB": 623,
    "METRIC_CONSEQUENCE": 624, "METRIC_NOTIFICATION": 625, "METRIC_NOTIFICATION_SPEC": 626, "PERF_INTERVAL": 627,
    "RESOURCE_SPEC_PERF_ROLE": 628, "PERF_INDICATOR_SPEC": 629, "PERF_INDICATOR_GROUP_SPEC": 630, "PERF_THRESHOLD": 631,
    "PERF_THRESHOLD_RULE": 632, "PERF_APPLICABILITY": 633, "PERF_THRESHOLD_APPLICABILITY": 634, "PERF_CONSEQUENCE": 635,
    "PERF_NOTIFICATION_SPEC": 636, "PERF_NOTIFICATION_ROLE": 637, "METRIC_MEASURE_BH": 638, "METRIC_MEASURE_CC": 639,
})

PM_SINCE = "'2016-01-01'::TIMESTAMP_NTZ"   # SnowTelco performance management platform in service (est.)

KPIS = [  # n, code, name, unit, managed object, category, collection type, description
    (1, "RAN-DISP", "Disponibilidade da célula", "%", "Célula", 1, "Contador cumulativo (tempo de indisponibilidade)",
     "Percentagem do período em que a célula esteve disponível para tráfego (3GPP TS 32.450 / TS 28.554)"),
    (2, "RAN-QUEDAS", "Taxa de quedas de chamadas e sessões", "%", "Célula", 2, "Contador cumulativo",
     "Quedas anormais de chamadas VoLTE (LTE) e de sessões de dados (NR) em percentagem das ligações terminadas"),
    (3, "RAN-DEBITO", "Débito médio por utilizador (DL)", "Mbit/s", "Célula", 3, "Contador cumulativo (volume e tempo)",
     "Débito IP descendente médio por utilizador ativo (3GPP TS 32.425 / TS 28.552)"),
    (4, "RAN-PRB", "Ocupação de PRB na hora de ponta (DL)", "%", "Célula", 4, "Medidor (gauge)",
     "Utilização dos blocos de recursos físicos descendentes na hora de maior tráfego do dia (RRU.PrbTotDl)"),
    (5, "RAN-TRAFEGO", "Tráfego de dados", "GB", "Célula", 5, "Contador cumulativo",
     "Volume de dados transportado pela célula no período (descendente e ascendente)"),
    (6, "OLT-DISP", "Disponibilidade da OLT", "%", "OLT", 1, "Inspeção de estado",
     "Percentagem do período em que a OLT esteve operacional e a servir as ONT ligadas"),
    (7, "OLT-PON", "Ocupação de pico das portas PON", "%", "OLT", 4, "Medidor (gauge)",
     "Pico de tráfego das portas GPON na hora de maior tráfego, face à capacidade de 2.488 Gbit/s (ITU-T G.984)"),
    (8, "OLT-LAT", "Latência média OLT-BNG", "ms", "OLT", 3, "Sonda ativa (TWAMP, RFC 5357)",
     "Tempo de ida e volta médio entre a OLT e o BNG, medido por sondas TWAMP"),
    (9, "OLT-ONT", "ONT em linha", "n.º", "OLT", 1, "Inspeção de estado", "Número médio de terminais ONT operacionais na OLT"),
    (10, "BH-OCUP", "Ocupação do backhaul na hora de ponta", "%", "Ligação de backhaul", 4, "Medidor (gauge)",
     "Débito da ligação de backhaul do site na hora de maior tráfego do dia face à sua capacidade (porta de fibra ou canal do feixe hertziano)"),
    (11, "BH-DEBITO", "Débito do backhaul na hora de ponta", "Mbit/s", "Ligação de backhaul", 5, "Contador cumulativo (octetos da interface)",
     "Débito médio transportado pela ligação de backhaul do site na hora de maior tráfego do dia"),
    # Contact-centre queues (02_world_99): the voice queues' ACD statistics and the WFM roster.
    (12, "CC-OFERECIDAS", "Chamadas oferecidas", "n.º", "Fila de atendimento", 6, "Contador cumulativo (ACD)",
     "Chamadas que entraram em espera na fila depois do IVR, incluindo novas tentativas do mesmo cliente"),
    (13, "CC-ATENDIDAS", "Chamadas atendidas", "n.º", "Fila de atendimento", 6, "Contador cumulativo (ACD)",
     "Chamadas da fila atendidas por um assistente"),
    (14, "CC-NS60", "Nível de serviço (60 s)", "%", "Fila de atendimento", 6, "Contador cumulativo (ACD)",
     "Chamadas atendidas até 60 s em percentagem das atendidas e abandonadas (DL 134/2009: espera máxima de 60 s)"),
    (15, "CC-TME", "Tempo médio de espera", "s", "Fila de atendimento", 6, "Contador cumulativo (ACD)",
     "Espera média das chamadas atendidas (ASA)"),
    (16, "CC-TMA", "Tempo médio de atendimento", "s", "Fila de atendimento", 6, "Contador cumulativo (ACD)",
     "Conversa, espera em linha e pós-chamada, em média por chamada atendida ou de retorno (AHT)"),
    (17, "CC-ABANDONO", "Taxa de abandono", "%", "Fila de atendimento", 6, "Contador cumulativo (ACD)",
     "Chamadas desligadas em espera ou terminadas pela mensagem de fim de horário, em percentagem das oferecidas"),
    (18, "CC-OCUPACAO", "Taxa de ocupação dos assistentes", "%", "Fila de atendimento", 6, "Contador cumulativo (ACD e WFM)",
     "Tempo a tratar chamadas a dividir pelo tempo dos assistentes em turno na fila"),
    (19, "CC-AGENTES", "Assistentes em turno", "n.º", "Fila de atendimento", 6, "Medidor (WFM)",
     "Assistentes em turno na fila no intervalo, fora da pausa para refeição"),
    # Site energy (02_world_95b_energy): the energy management system's daily meter readings.
    (20, "ENE-KWH", "Energia consumida pelo site", "kWh", "Sistema de energia", 7, "Contador cumulativo (contador de energia)",
     "Energia consumida pelo site no período, da rede elétrica e do gerador"),
    (21, "ENE-KWHGB", "Intensidade energética do site", "kWh/GB", "Sistema de energia", 7, "Calculado (energia e tráfego)",
     "Energia consumida pelo site a dividir pelo tráfego de dados das suas células (ITU-T L.1331)"),
    (22, "ENE-GASOLEO", "Gasóleo consumido pelo gerador", "l", "Sistema de energia", 7, "Medidor (nível do depósito)",
     "Gasóleo queimado pelo gerador do site, ou por um gerador móvel, quando falhou a rede elétrica"),
]
KPI = {k[0]: k for k in KPIS}
CATEGORIES = [  # n, name, description, reference
    (1, "Disponibilidade", "Capacidade de o recurso prestar serviço durante o período de medição", "3GPP TS 28.554 / TS 32.450"),
    (2, "Retenção", "Capacidade de manter as chamadas e sessões estabelecidas até ao fim", "3GPP TS 28.554 / TS 32.450"),
    (3, "Integridade", "Qualidade da transferência de dados: débito e latência", "3GPP TS 28.554 / TS 32.450"),
    (4, "Utilização", "Ocupação dos recursos face à capacidade instalada", "3GPP TS 28.554"),
    (5, "Tráfego", "Volume de tráfego transportado", "3GPP TS 32.425 / TS 28.552"),
    (6, "Atendimento", "Acessibilidade e eficiência do atendimento telefónico ao cliente", "DL 134/2009; EN 15838"),
    (7, "Energia", "Consumo e eficiência energética dos sites da rede", "ITU-T L.1331 / ETSI ES 203 228"),
]
# Measure group n is also performance specification n (4 is the SLAs', which have no KPI measures).
DEF_GROUPS = [(1, "KPI diários de célula rádio (LTE/NR)"), (2, "KPI horários de célula rádio (LTE/NR)"),
              (3, "KPI diários de OLT GPON"), (5, "KPI diários de backhaul"),
              (6, "KPI de meia hora das filas de atendimento"), (7, "KPI diários das filas de atendimento"),
              (8, "KPI diários de energia dos sites")]
CAPTURE = {1: "Agregação dos contadores PM de 15 min (ficheiros XML 3GPP TS 32.435) do Ericsson ENM e do Nokia NetAct",
           3: "Agregação dos contadores de 15 min do Huawei iMaster NCE e do Nokia Altiplano e das sondas TWAMP"}
CAPTURE[2] = CAPTURE[1]
CAPTURE[5] = "Agregação dos contadores de 15 min das interfaces de backhaul (rádios dos feixes hertzianos e portas de fibra), recolhidos por SNMP"
CAPTURE[6] = "Estatísticas de 30 min da plataforma de contact center (ACD/IVR) e escala do planeamento (WFM)"
CAPTURE[7] = CAPTURE[6]
CAPTURE[8] = "Leituras diárias dos contadores de energia dos sites e do nível de gasóleo dos geradores (sistema de gestão de energia)"
MEASURES = [  # def measure n (= KPI * 10 + 1 daily, 2 hourly), KPI, group, frequency, period, accuracy, value type
    (11, 1, 1, "Diária", "P1D", 0.001, "decimal"), (21, 2, 1, "Diária", "P1D", 0.001, "decimal"),
    (31, 3, 1, "Diária", "P1D", 0.1, "decimal"), (41, 4, 1, "Diária", "P1D", 0.1, "decimal"),
    (51, 5, 1, "Diária", "P1D", 0.01, "decimal"), (12, 1, 2, "Horária", "PT1H", 0.01, "decimal"),
    (22, 2, 2, "Horária", "PT1H", 0.001, "decimal"), (52, 5, 2, "Horária", "PT1H", 0.001, "decimal"),
    (61, 6, 3, "Diária", "P1D", 0.001, "decimal"), (71, 7, 3, "Diária", "P1D", 0.1, "decimal"),
    (81, 8, 3, "Diária", "P1D", 0.01, "decimal"), (91, 9, 3, "Diária", "P1D", 1, "integer"),
    (101, 10, 5, "Diária", "P1D", 0.1, "decimal"), (111, 11, 5, "Diária", "P1D", 0.1, "decimal"),
    # contact-centre queues: x 10 + 3 half-hourly, + 1 daily
    (123, 12, 6, "Meia hora", "PT30M", 1, "integer"), (133, 13, 6, "Meia hora", "PT30M", 1, "integer"),
    (143, 14, 6, "Meia hora", "PT30M", 0.1, "decimal"), (153, 15, 6, "Meia hora", "PT30M", 0.1, "decimal"),
    (163, 16, 6, "Meia hora", "PT30M", 1, "integer"), (173, 17, 6, "Meia hora", "PT30M", 0.1, "decimal"),
    (183, 18, 6, "Meia hora", "PT30M", 0.1, "decimal"), (193, 19, 6, "Meia hora", "PT30M", 1, "integer"),
    (121, 12, 7, "Diária", "P1D", 1, "integer"), (131, 13, 7, "Diária", "P1D", 1, "integer"),
    (141, 14, 7, "Diária", "P1D", 0.01, "decimal"), (151, 15, 7, "Diária", "P1D", 0.1, "decimal"),
    (161, 16, 7, "Diária", "P1D", 1, "integer"), (171, 17, 7, "Diária", "P1D", 0.01, "decimal"),
    (181, 18, 7, "Diária", "P1D", 0.01, "decimal"),
    # site energy: daily
    (201, 20, 8, "Diária", "P1D", 0.01, "decimal"), (211, 21, 8, "Diária", "P1D", 0.0001, "decimal"),
    (221, 22, 8, "Diária", "P1D", 0.1, "decimal"),
]
# Threshold rules (est., typical operator KPI targets), most severe first within each set.
# Sources: 1 cell-day, 2 cell-hour, 3 OLT-day, 4 backhaul link-day, 5 queue half-hour, 6 queue-day. Consequences: 1 NOC P1,
# 2 NOC P2, 3 quality review, 4 capacity planning, 5 contact-centre planning review. The backhaul's minor limit is the
# upgrade threshold of 02_world_69 (BH_UTIL_UPGRADE_THRESHOLD_PCT); a queue-day below 80% within 60 s or above 5%
# abandoned is reviewed (est., the common 80/20-style target at the DL 134/2009 60 s limit).
# Throughput is judged per radio layer: the 700 MHz NR layer (n28) is a coverage layer whose sector capacity is close to
# LTE's (02_world_66_kpis, layer 2), so it gets the LTE limit; the 50 Mbit/s target is for the 3.5 GHz capacity layer (n78).
RULES = [  # n, threshold set (= def measure), source, KPI, severity, operator, limit, technology, consequence
    (113, 11, 1, 1, "critical", "<", 90, None, 1), (112, 11, 1, 1, "major", "<", 98, None, 2),
    (111, 11, 1, 1, "minor", "<", 99.5, None, 3), (212, 21, 1, 2, "major", ">", 2, None, 2),
    (211, 21, 1, 2, "minor", ">", 1, None, 3), (311, 31, 1, 3, "minor", "<", 10, "4G", 3),
    (312, 31, 1, 3, "minor", "<", 50, "5G n78", 3), (313, 31, 1, 3, "minor", "<", 10, "5G n28", 3),
    (412, 41, 1, 4, "major", ">", 90, None, 4),
    (411, 41, 1, 4, "minor", ">", 80, None, 4), (122, 12, 2, 1, "critical", "<", 50, None, 1),
    (121, 12, 2, 1, "major", "<", 99.5, None, 2), (221, 22, 2, 2, "major", ">", 2, None, 2),
    (612, 61, 3, 6, "critical", "<", 95, None, 1), (611, 61, 3, 6, "major", "<", 99.9, None, 2),
    (712, 71, 3, 7, "major", ">", 85, None, 4), (711, 71, 3, 7, "minor", ">", 70, None, 4),
    (811, 81, 3, 8, "minor", ">", 5, None, 3),
    (1012, 101, 4, 10, "major", ">", 90, None, 4), (1011, 101, 4, 10, "minor", ">", 70, None, 4),
    (1412, 141, 6, 14, "major", "<", 60, None, 5), (1411, 141, 6, 14, "minor", "<", 80, None, 5),
    (1712, 171, 6, 17, "major", ">", 10, None, 5), (1711, 171, 6, 17, "minor", ">", 5, None, 5),
]
RANK = {"critical": 1, "major": 2, "minor": 3}
TECH = {None: "", "4G": " (LTE)", "5G n78": " (NR 3,5 GHz)", "5G n28": " (NR 700 MHz)"}
TECH_CELLS = {None: "", "4G": " (células LTE)", "5G n78": " (células NR n78, 3,5 GHz)", "5G n28": " (células NR n28, 700 MHz)"}
# The quarterly capacity review (02_world_66, 02_world_69) orders an upgrade once a cell sector or
# backhaul link spends CAPACITY_REVIEW_HOT_DAYS busy hours over these rules' limits in a quarter, so
# the rules allow one crossing fewer than that per quarter before their consequence applies.
CAPACITY_REVIEW_RULES = (411, 1011)
REVIEW_HOT_DAYS = f"(SELECT VALUE FROM {W}.REF_NETWORK_RULE WHERE RULE_CODE = 'CAPACITY_REVIEW_HOT_DAYS')"


def unit_txt(kpi: int) -> str:
    return "%" if KPI[kpi][3] == "%" else " " + KPI[kpi][3]


def rule_row(r: tuple) -> tuple:
    n, set_n, src, kpi, sev, op, limit, tech, cons = r
    word, comp = ("abaixo", "inferior") if op == "<" else ("acima", "superior")
    name = f"{KPI[kpi][2]}{' (horária)' if src == 2 else ''} {word} de {limit:g}{unit_txt(kpi)}{TECH[tech]}"
    descr = (f"Alerta {sev} quando o valor {'horário' if src == 2 else 'diário'} é {comp} a {limit:g}{unit_txt(kpi)}"
             + TECH_CELLS[tech])
    return (n, set_n, src, kpi, sev, RANK[sev], op, limit, f"{limit:g}", tech, cons, name, descr, unit_txt(kpi),
            "PT1H" if src == 2 else "P1D", KPI[kpi][2])


# The resource specifications of each kind of measured object (a queue is a team, not a resource).
MEASURED_SPECS = vals(["MO", "RS"], [("Célula", 6), ("Célula", 7), ("OLT", 8), ("Ligação de backhaul", 36), ("Ligação de backhaul", 37),
                                      ("Sistema de energia", 49)])

PRELUDE = f"""
-- Load-time threshold rules (also used to find the crossings in the measured KPIs).
CREATE OR REPLACE TABLE {W}.L_PERFORMANCE_RULE AS
SELECT * FROM {vals(["RULE_N", "SET_N", "SRC", "KPI_N", "SEVERITY", "SEV_RANK", "OP", "LIMIT_V", "LIMIT_TXT", "TECHNOLOGY",
                     "CONSEQ_N", "NAME", "DESCR", "UNIT_TXT", "PERIOD", "KPI_NAME"], [rule_row(r) for r in RULES])};
"""

RATIO_EXCEPTION = "Não calculado quando a célula esteve indisponível todo o período (sem tráfego)"
CC_EXCEPTION = "Rácios não calculados num período sem chamadas (fila fechada ou sem tráfego)"
SUSPECT = "Período com ficheiros PM em falta marcado como suspeito e recalculado na recolha seguinte"
HOURLY_NOTE = "; valores horários retidos 30 dias, 28-29/04/2025 arquivados para a análise pós-incidente do apagão"
METHODS = [  # def measure, derivation formula, prose formula, exception action
    (11, "100 * (1 - tempo_indisponivel_nao_programado_s / 86400)",
     "100 x (1 - segundos com a célula indisponível fora de trabalhos programados / segundos do dia)", SUSPECT),
    (21, "100 * libertacoes_anormais / (libertacoes_normais + libertacoes_anormais)",
     "Libertações anormais de E-RAB VoLTE (QCI 1) e de sessões NR ativas a dividir pelo total de libertações, x 100", RATIO_EXCEPTION),
    (31, "DRB.IPThpVolDl / DRB.IPThpTimeDl (LTE); DRB.UEThpDl (NR)",
     "Volume IP descendente a dividir pelo tempo de transferência, média do dia", RATIO_EXCEPTION),
    (41, "RRU.PrbTotDl na hora de maior tráfego", "Ocupação de PRB descendentes na hora de maior tráfego do dia", SUSPECT),
    (51, "soma(volume DL + volume UL) / 1024^3", "Volume de dados descendente e ascendente do dia, em GB", SUSPECT),
    (12, "100 * (1 - tempo_indisponivel_s / 3600)", "100 x (1 - segundos com a célula indisponível / segundos da hora)", SUSPECT),
    (22, "100 * libertacoes_anormais / (libertacoes_normais + libertacoes_anormais)",
     "Libertações anormais a dividir pelo total de libertações na hora, x 100", RATIO_EXCEPTION),
    (52, "soma(volume DL + volume UL) / 1024^3", "Volume de dados descendente e ascendente da hora, em GB", SUSPECT),
    (61, "100 * (1 - minutos_fora_de_servico / 1440)", "100 x (1 - minutos com a OLT fora de serviço / minutos do dia)", SUSPECT),
    (71, "max por árvore(100 * pico_trafego_arvore / (2488 + 9953 se XGS-PON) Mbit/s)",
     "Pico de tráfego da árvore PON mais carregada na hora de maior tráfego a dividir pelo débito GPON da porta "
     "(mais o XGS-PON, se a árvore o tiver), x 100", SUSPECT),
    (81, "media(RTT TWAMP OLT-BNG)", "Média dos tempos de ida e volta medidos pelas sondas TWAMP", SUSPECT),
    (91, "media(ONT em estado operacional)", "Média diária do número de ONT em estado operacional", SUSPECT),
    (101, "100 * min(debito_hora_ponta, capacidade) / capacidade",
     "Débito na hora de maior tráfego do dia a dividir pela capacidade da ligação (porta de fibra ou canal do feixe hertziano), "
     "x 100; uma ligação saturada regista 100", SUSPECT),
    (111, "max por hora(octetos transmitidos x 8 / 3600) / 10^6", "Débito médio transmitido na hora de maior tráfego do dia, em Mbit/s",
     SUSPECT),
    (201, "soma(energia ativa do contador do site, rede e gerador)", "Energia consumida pelo site no dia, da rede elétrica e do gerador, em kWh",
     SUSPECT),
    (211, "energia do dia (kWh) / tráfego de dados das células do site no dia (GB)",
     "Energia consumida pelo site a dividir pelo tráfego de dados das suas células, em kWh/GB", "Não calculado num dia sem tráfego"),
    (221, "nível do depósito no início do dia - nível no fim + abastecimentos", "Gasóleo consumido pelo gerador no dia, em litros", SUSPECT),
] + [(n + d, formula, prose, CC_EXCEPTION) for d in (1, 3) for n, formula, prose in (
    (120, "contagem(chamadas em espera na fila)", "Chamadas que entraram em espera na fila no período"),
    (130, "contagem(chamadas atendidas)", "Chamadas atendidas por um assistente no período"),
    (140, "100 * atendidas_ate_60s / (atendidas + abandonadas)",
     "Chamadas atendidas em 60 s ou menos a dividir pelas atendidas e abandonadas, x 100"),
    (150, "soma(espera das atendidas) / atendidas", "Soma das esperas das chamadas atendidas a dividir pelas atendidas, em segundos"),
    (160, "soma(conversa + espera em linha + pós-chamada) / (atendidas + chamadas de retorno)",
     "Tempo total de tratamento a dividir pelas chamadas atendidas e de retorno, em segundos"),
    (170, "100 * (abandonadas + terminadas no fim do horário) / oferecidas",
     "Chamadas desligadas em espera ou terminadas no fim do horário a dividir pelas oferecidas, x 100"),
    (180, "100 * tempo de tratamento / (assistentes em turno x duração do período)",
     "Tempo a tratar chamadas a dividir pelo tempo dos assistentes em turno na fila, x 100"),
    (190, "contagem(assistentes em turno fora da pausa)", "Assistentes em turno na fila, fora da pausa para refeição")) if n + d != 191]
CONSEQUENCES = [  # n, code, name, prescribed action, repeated while the threshold stays crossed
    (1, "NOC-P1", "Incidente crítico no NOC",
     "Abrir incidente P1 no NOC, avisar o piquete de operação e acionar a equipa de campo", False),
    (2, "NOC-P2", "Incidente no NOC", "Abrir incidente P2 no NOC e encaminhar para a equipa de operação regional", False),
    (3, "ENG-QOS", "Análise de qualidade", "Registar para a engenharia de otimização (relatório semanal de qualidade de rede)", True),
    (4, "PLAN-CAP", "Planeamento de capacidade",
     "Incluir no plano trimestral de capacidade: nova portadora ou setor, ampliação do backhaul, divisão de PON ou migração para XGS-PON",
     True),
    (5, "CC-WFM", "Revisão do planeamento do contact center",
     "Rever a previsão e a escala da fila: trabalho suplementar, apoio de outras filas ou novas contratações no prestador", True),
]
JOBS = [  # n, kind (collection/production/threshold), job id, granularity, output format, producer, consumer, collection job, measure group
    (1, "C", "PM-RAN-ENM", "PT15M", "XML 3GPP TS 32.435", "Ericsson ENM", "SnowTelco PMS", None, None),
    (2, "C", "PM-RAN-NETACT", "PT15M", "XML 3GPP TS 32.435", "Nokia NetAct", "SnowTelco PMS", None, None),
    (3, "C", "PM-OLT-NCE", "PT15M", "CSV", "Huawei iMaster NCE", "SnowTelco PMS", None, None),
    (4, "C", "PM-OLT-ALTIPLANO", "PT15M", "CSV", "Nokia Altiplano", "SnowTelco PMS", None, None),
    (5, "P", "KPI-RAN-DIA-ENM", "P1D", None, "SnowTelco PMS", "NOC e engenharia de rede", 1, 1),
    (6, "P", "KPI-RAN-DIA-NETACT", "P1D", None, "SnowTelco PMS", "NOC e engenharia de rede", 2, 1),
    (7, "P", "KPI-RAN-HORA-ENM", "PT1H", None, "SnowTelco PMS", "NOC e engenharia de rede", 1, 2),
    (8, "P", "KPI-RAN-HORA-NETACT", "PT1H", None, "SnowTelco PMS", "NOC e engenharia de rede", 2, 2),
    (9, "P", "KPI-OLT-DIA-NCE", "P1D", None, "SnowTelco PMS", "NOC e engenharia de rede", 3, 3),
    (10, "P", "KPI-OLT-DIA-ALTIPLANO", "P1D", None, "SnowTelco PMS", "NOC e engenharia de rede", 4, 3),
    (11, "T", "TCA-KPI", "PT1H", None, "SnowTelco PMS", "NOC SnowTelco", None, None),
    (12, "C", "PM-TX-SNMP", "PT15M", "SNMP (IF-MIB)", "Gestão de transmissão SnowTelco", "SnowTelco PMS", None, None),
    (13, "P", "KPI-BH-DIA", "P1D", None, "SnowTelco PMS", "Engenharia de transmissão", 12, 5),
    (14, "C", "PM-CC-ACD", "PT30M", "CSV", "Plataforma de contact center (ACD/IVR)", "SnowTelco PMS", None, None),
    (15, "P", "KPI-CC-30M", "PT30M", None, "SnowTelco PMS", "Planeamento do contact center (WFM)", 14, 6),
    (16, "P", "KPI-CC-DIA", "P1D", None, "SnowTelco PMS", "Direção de Apoio ao Cliente", 14, 7),
    (17, "C", "PM-ENE-EMS", "P1D", "CSV", "Sistema de gestão de energia (EMS)", "SnowTelco PMS", None, None),
    (18, "P", "KPI-ENE-DIA", "P1D", None, "SnowTelco PMS", "Engenharia de energia e ambiente", 17, 8),
]
PERF_SPECS = [  # n, code, name, description, interval
    (1, "PS-RAN-DIA", "Desempenho diário de célula rádio (LTE/NR)",
     "Disponibilidade, quedas, débito, ocupação de PRB e tráfego por célula e dia", 1),
    (2, "PS-RAN-HORA", "Desempenho horário de célula rádio (LTE/NR)", "Disponibilidade, quedas e tráfego por célula e hora", 2),
    (3, "PS-OLT-DIA", "Desempenho diário de OLT GPON", "Disponibilidade, ocupação PON, latência e ONT em linha por OLT e dia", 1),
    (4, "PS-SLA-MES", "Desempenho mensal de SLA empresarial", "Indicadores mensais dos acordos de nível de serviço Ouro e Prata", 3),
    (5, "PS-BH-DIA", "Desempenho diário de backhaul", "Ocupação e débito na hora de ponta por ligação de backhaul e dia", 1),
    (6, "PS-CC-30M", "Desempenho de meia hora das filas de atendimento",
     "Chamadas oferecidas e atendidas, nível de serviço, esperas, abandono, ocupação e assistentes em turno por fila e meia hora", 4),
    (7, "PS-CC-DIA", "Desempenho diário das filas de atendimento",
     "Chamadas oferecidas e atendidas, nível de serviço, esperas, abandono e ocupação por fila e dia", 1),
    # 8: agent months, measured as PERFORMANCE in care.py
    (8, "PS-CC-ASSIST-MES", "Desempenho mensal dos assistentes de contact center",
     "Turnos, horas, contactos tratados, tempo médio de atendimento, ocupação e ausências por assistente e mês", 3),
    (9, "PS-ENE-DIA", "Desempenho energético diário do site", "Energia consumida, intensidade energética e gasóleo por site e dia", 1),
]
NOT_RESOURCES = (4, 6, 7, 8)   # performance specifications whose measured object is not a resource
# Since V5 the SLA months' specification is a service performance specification, and those measured
# on a resource are resource performance specifications, naming the resource specification when it
# is one (the OLT, the site power system; cells and backhaul links have two each).
SERVICE_PERF_SPEC = 4
RESOURCE_PERF_SPEC = {1: None, 2: None, 3: 8, 5: None, 9: 49}
TWAMP_MEASURE = 81   # KPI-OLT-LAT daily: the TWAMP test measure (network_links.py)
INTERVALS = [(1, "DIA", "Diário", "P1D", "Período de 24 horas (00:00-24:00, hora legal de Portugal)"),
             (2, "HORA", "Horário", "PT1H", "Período de uma hora"), (3, "MES", "Mensal", "P1M", "Mês civil"),
             (4, "MEIA_HORA", "Meia hora", "PT30M", "Período de 30 minutos (intervalo de planeamento do contact center)")]
SLA_SINCE = f"DATE_TRUNC(month, (SELECT MIN(START_DATE) FROM {W}.W_SLA))::TIMESTAMP_NTZ"   # first SLA signed
NEG = "1000000000000"   # local numbers of a negotiated SLA's specification and terms: NEG + SLA_N (* 10 + k)

# Measured KPIs per source (1 cell-day, 2 cell-hour on 28-29 April 2025, 3 OLT-day, 4 backhaul
# link-day): the value stored and tested against the thresholds. Ratios are not computed for a
# period the cell was down from start to end (no traffic), as a PM system would flag them.
KPI_VALUES = {
    1: [(1, "ROUND(k.AVAILABILITY_PCT::FLOAT, 3)"), (2, "IFF(k.AVAILABILITY_PCT > 0, ROUND(k.DROP_RATE_PCT, 3), NULL)"),
        (3, "IFF(k.AVAILABILITY_PCT > 0, ROUND(k.DL_THROUGHPUT_MBPS, 1), NULL)"), (4, "ROUND(k.PRB_PCT, 1)"),
        (5, "ROUND(k.TRAFFIC_GB, 2)")],
    2: [(1, "ROUND(k.AVAILABILITY_PCT::FLOAT, 2)"), (2, "IFF(k.AVAILABILITY_PCT > 0, ROUND(k.DROP_RATE_PCT, 3), NULL)"),
        (5, "ROUND(k.TRAFFIC_GB, 3)")],
    3: [(6, "ROUND(k.AVAILABILITY_PCT::FLOAT, 3)"), (7, "ROUND(k.PON_PEAK_PCT, 1)"), (8, "ROUND(k.LATENCY_MS, 2)"),
        (9, "k.ONTS_ONLINE")],
    4: [(10, "k.UTIL_PCT"), (11, "k.CARRIED_MBPS")],
    5: [(12, "k.OFFERED"), (13, "k.ANSWERED"),
        (14, "IFF(k.ANSWERED + k.ABANDONED > 0, ROUND(100 * k.ANSWERED_IN_60S / (k.ANSWERED + k.ABANDONED), 1), NULL)"),
        (15, "IFF(k.ANSWERED > 0, ROUND(k.WAIT_S_SUM / k.ANSWERED, 1), NULL)"),
        (16, "IFF(k.ANSWERED + k.CALLBACKS_MADE > 0, ROUND(k.HANDLE_S_SUM / (k.ANSWERED + k.CALLBACKS_MADE)), NULL)"),
        (17, "IFF(k.OFFERED > 0, ROUND(100 * k.ABANDONED / k.OFFERED, 1), NULL)"),
        # calls are counted in the half-hour they were answered in, so the ratio is capped
        (18, "IFF(k.ON_SHIFT > 0, ROUND(LEAST(100, 100 * k.HANDLE_S_SUM / (k.ON_SHIFT * 1800)), 1), NULL)"), (19, "k.ON_SHIFT")],
    6: [(12, "k.OFFERED"), (13, "k.ANSWERED"), (14, "k.SERVICE_LEVEL_PCT"), (15, "k.ASA_S"), (16, "ROUND(k.AHT_S)"),
        (17, "k.ABANDON_PCT"), (18, "k.OCCUPANCY_PCT")],
    # site energy: diesel only on the days a generator ran
    7: [(20, "k.KWH"), (21, "k.KWH_PER_GB"), (22, "IFF(k.DIESEL_L > 0, k.DIESEL_L, NULL)")],
}
# Per source: FROM (alias k), measure ID code and local number (x 10 + KPI; x 100 for the
# backhaul and the queues, whose KPIs are 10 and above), measure group, measured object (a resource;
# a queue's team for the queues), object key and name, technology (the backhaul's: FIBRA, MW or
# EBAND), period index and period start, and the definition measure suffix (1 daily, 2 hourly,
# 3 half-hourly). Only the half-hours a queue was open or staffed are measured.
SOURCES = {
    1: {"from": f"{W}.W_CELL_KPI_DAY k", "code": "METRIC_MEASURE", "n": "(k.CELL_N * 1000 + k.DAY_IDX) * 10",
        "group": "1000000 + k.DAY_IDX", "res": sid("CELL_EQUIPMENT", "k.CELL_N"), "obj": "k.CELL_N",
        "join": f"JOIN {W}.W_CELL c ON c.CELL_N = k.CELL_N", "obj_name": "c.CELL_NAME",
        "tech": "IFF(k.TECHNOLOGY = '5G', '5G ' || c.BAND, k.TECHNOLOGY)",   # NR rules are per layer (RULES)
        "period": "k.DAY_IDX", "start": "k.D::TIMESTAMP_NTZ"},
    2: {"from": f"{W}.W_CELL_KPI_HOUR k JOIN {W}.W_DAY d ON d.D = k.D", "code": "METRIC_MEASURE_HOUR",
        "n": "((k.CELL_N * 1000 + d.DAY_IDX) * 100 + k.H) * 10", "group": "3000000 + d.DAY_IDX * 100 + k.H",
        "res": sid("CELL_EQUIPMENT", "k.CELL_N"), "obj": "k.CELL_N", "join": f"JOIN {W}.W_CELL c ON c.CELL_N = k.CELL_N",
        "obj_name": "c.CELL_NAME", "tech": "k.TECHNOLOGY", "period": "d.DAY_IDX * 24 + k.H", "start": "k.H_FROM"},
    3: {"from": f"{W}.W_OLT_KPI_DAY k", "code": "METRIC_MEASURE_OLT", "n": "(k.OLT_N * 1000 + k.DAY_IDX) * 10",
        "group": "2000000 + k.DAY_IDX", "res": sid("OLT_EQUIPMENT", "k.OLT_N"), "obj": "k.OLT_N",
        "join": f"JOIN {W}.W_OLT o ON o.OLT_N = k.OLT_N", "obj_name": "o.OLT_CODE", "tech": "'GPON'",
        "period": "k.DAY_IDX", "start": "k.D::TIMESTAMP_NTZ"},
    4: {"from": f"{W}.W_BACKHAUL_DAY k", "code": "METRIC_MEASURE_BH", "n": "(k.LINK_N * 1000 + k.DAY_IDX) * 100",
        "group": "4000000 + k.DAY_IDX", "res": sid("PHYS_LINK", "k.LINK_N"), "obj": "k.LINK_N",
        "join": f"JOIN {W}.W_BACKHAUL_LINK l ON l.LINK_N = k.LINK_N", "obj_name": "'BH-' || l.SITE_CODE", "tech": "l.STEP_KIND",
        "period": "k.DAY_IDX", "start": "k.D::TIMESTAMP_NTZ"},
    5: {"from": f"(SELECT * FROM {W}.W_CARE_QUEUE_INTERVAL WHERE OFFERED > 0 OR ON_SHIFT > 0) k JOIN {W}.W_DAY d ON d.D = k.D",
        "code": "METRIC_MEASURE_CC", "n": "((k.QUEUE_K * 1000 + d.DAY_IDX) * 100 + k.IV) * 100", "group": "5000000 + d.DAY_IDX * 100 + k.IV",
        "res": sid("WF_ORG_ROLE", "300 + k.QUEUE_K"), "obj": "k.QUEUE_K", "join": f"JOIN {W}.W_CARE_QUEUE q ON q.QUEUE_K = k.QUEUE_K",
        "obj_name": "'FILA-' || q.CODE", "tech": "'VOZ'", "period": "d.DAY_IDX * 48 + k.IV", "start": "k.INTERVAL_START", "suffix": 3},
    6: {"from": f"{W}.W_CARE_QUEUE_DAY k JOIN {W}.W_DAY d ON d.D = k.D",
        "code": "METRIC_MEASURE_CC", "n": "100000000000 + (k.QUEUE_K * 1000 + d.DAY_IDX) * 100", "group": "6000000 + d.DAY_IDX",
        "res": sid("WF_ORG_ROLE", "300 + k.QUEUE_K"), "obj": "k.QUEUE_K", "join": f"JOIN {W}.W_CARE_QUEUE q ON q.QUEUE_K = k.QUEUE_K",
        "obj_name": "'FILA-' || q.CODE", "tech": "'VOZ'", "period": "d.DAY_IDX", "start": "k.D::TIMESTAMP_NTZ", "suffix": 1},
    7: {"from": f"{W}.W_SITE_ENERGY_DAY k JOIN {W}.W_DAY d ON d.D = k.D", "code": "METRIC_MEASURE_ENE", "n": "(k.SITE_N * 1000 + d.DAY_IDX) * 100",
        "group": "7000000 + d.DAY_IDX", "res": sid("POWER_SUPPLY", "k.SITE_N * 10 + 1"), "obj": "k.SITE_N",
        "join": f"JOIN {W}.W_SITE si ON si.SITE_N = k.SITE_N", "obj_name": "'ENE-' || si.SITE_CODE", "tech": "si.SITE_KIND",
        "period": "d.DAY_IDX", "start": "k.D::TIMESTAMP_NTZ", "suffix": 1},
}
MEASURE_GROUPS = f"""(SELECT 1 AS DG, 1000000 + DAY_IDX AS GROUP_N, D::TIMESTAMP_NTZ AS T FROM (SELECT DISTINCT D, DAY_IDX FROM {W}.W_CELL_KPI_DAY)
 UNION ALL SELECT 3, 2000000 + DAY_IDX, D::TIMESTAMP_NTZ FROM (SELECT DISTINCT D, DAY_IDX FROM {W}.W_OLT_KPI_DAY)
 UNION ALL SELECT 2, 3000000 + d.DAY_IDX * 100 + h.H, h.H_FROM
           FROM (SELECT DISTINCT D, H, H_FROM FROM {W}.W_CELL_KPI_HOUR) h JOIN {W}.W_DAY d ON d.D = h.D
 UNION ALL SELECT 5, 4000000 + DAY_IDX, D::TIMESTAMP_NTZ FROM (SELECT DISTINCT D, DAY_IDX FROM {W}.W_BACKHAUL_DAY)
 UNION ALL SELECT 6, 5000000 + d.DAY_IDX * 100 + i.IV, i.INTERVAL_START
            FROM (SELECT DISTINCT D, IV, INTERVAL_START FROM {W}.W_CARE_QUEUE_INTERVAL WHERE OFFERED > 0 OR ON_SHIFT > 0) i
            JOIN {W}.W_DAY d ON d.D = i.D
 UNION ALL SELECT 7, 6000000 + d.DAY_IDX, d.D::TIMESTAMP_NTZ FROM (SELECT DISTINCT D FROM {W}.W_CARE_QUEUE_DAY) q JOIN {W}.W_DAY d ON d.D = q.D
 UNION ALL SELECT 8, 7000000 + d.DAY_IDX, d.D::TIMESTAMP_NTZ FROM (SELECT DISTINCT D FROM {W}.W_SITE_ENERGY_DAY) e JOIN {W}.W_DAY d ON d.D = e.D) g"""


def crossing_sql() -> str:
    """Load-time table of measured values that crossed a threshold (the most severe rule per
    value). The NOC is alerted when a KPI crosses or escalates, not again every period while
    it stays crossed."""
    parts = []
    for src, kpi in sorted({(r[2], r[3]) for r in RULES}):
        so, value = SOURCES[src], dict(KPI_VALUES[src])[kpi]
        cond = " OR ".join(f"({value} {op} {limit}" + (f" AND {so['tech']} = '{tech}'" if tech else "") + ")"
                           for _, _, r_src, r_kpi, _, op, limit, tech, _ in RULES if (r_src, r_kpi) == (src, kpi))
        parts.append(f"""  SELECT {src} AS SRC, {kpi} AS KPI_N, {so['obj']} AS OBJ_N, {so['obj_name']} AS OBJ_NAME, {so['tech']} AS TECHNOLOGY,
         {so['period']} AS PERIOD_IDX, {so['start']} AS PERIOD_START, {value} AS V, {so['n']} + {kpi} AS MEASURE_N
  FROM {so['from']} {so['join']}
  WHERE {cond}""")
    union = "\n  UNION ALL\n".join(parts)
    cons = vals(["N", "NAME"], [(c[0], c[2]) for c in CONSEQUENCES])
    return f"""
-- Threshold crossings in the measured KPIs (one row per crossing value).
CREATE OR REPLACE TABLE {W}.L_PERFORMANCE_CROSSING AS
WITH m AS (
{union}
), x AS (
  SELECT m.*, r.RULE_N, r.CONSEQ_N, r.SEVERITY, r.SEV_RANK, r.NAME AS RULE_NAME, r.UNIT_TXT, c.NAME AS CONSEQ_NAME
  FROM m
  JOIN {W}.L_PERFORMANCE_RULE r ON r.SRC = m.SRC AND r.KPI_N = m.KPI_N AND (r.TECHNOLOGY IS NULL OR r.TECHNOLOGY = m.TECHNOLOGY)
   AND IFF(r.OP = '<', m.V < r.LIMIT_V, m.V > r.LIMIT_V)
  JOIN (SELECT * FROM {cons}) c ON c.N = r.CONSEQ_N
  QUALIFY ROW_NUMBER() OVER (PARTITION BY m.SRC, m.MEASURE_N ORDER BY r.SEV_RANK) = 1
), noc AS (
  SELECT SRC, KPI_N, OBJ_N, PERIOD_IDX, SEV_RANK,
         LAG(PERIOD_IDX) OVER (PARTITION BY SRC, KPI_N, OBJ_N ORDER BY PERIOD_IDX) AS PREV_IDX,
         LAG(SEV_RANK) OVER (PARTITION BY SRC, KPI_N, OBJ_N ORDER BY PERIOD_IDX) AS PREV_RANK
  FROM x WHERE CONSEQ_N IN (1, 2)
)
-- The NOC is alerted when a run of major/critical crossings starts or escalates to critical.
SELECT x.*, x.SRC * 1000000000000 + x.MEASURE_N AS CROSS_N,
       IFF(x.SRC = 2, DATEADD(minute, 75, x.PERIOD_START), DATEADD(hour, 30, x.PERIOD_START)) AS NOTIFY_TS,
       noc.PERIOD_IDX IS NOT NULL AND (COALESCE(noc.PREV_IDX, -2) < x.PERIOD_IDX - 1 OR noc.PREV_RANK > noc.SEV_RANK) AS IS_ALERT
FROM x LEFT JOIN noc ON noc.SRC = x.SRC AND noc.KPI_N = x.KPI_N AND noc.OBJ_N = x.OBJ_N AND noc.PERIOD_IDX = x.PERIOD_IDX;
"""


# --- service level agreements ---------------------------------------------------------------------
# Credit rule of 02_world_67_sla.sql (the billing layer charges it on the next period's bill).
CREDIT_RULE = ("5% da mensalidade do serviço por cada 0.1 p.p. (ou fração) abaixo do objetivo de disponibilidade, "
               "mais 10% se a reposição exceder o prazo, até 30%, na fatura do período seguinte")
SLA_INDICATORS = [  # k, code, name, KQI/KPI, type, unit, perspective, indicator group, derivation algorithm
    (1, "SLA-DISP", "Disponibilidade mensal do serviço", "KQI", "Disponibilidade", "%", "Cliente", 1,
     "100 x (1 - minutos de indisponibilidade imputáveis / minutos do período); exclui força maior"),
    (2, "SLA-DISP-FM", "Disponibilidade mensal com força maior", "KPI", "Disponibilidade", "%", "Serviço", 1,
     "100 x (1 - minutos de indisponibilidade totais / minutos do período); informativo"),
    (3, "SLA-MIN-IND", "Minutos de indisponibilidade imputáveis", "KPI", "Disponibilidade", "min", "Serviço", 1,
     "Minutos com a OLT de acesso fora de serviço mais minutos de avaria do acesso do cliente, sem força maior"),
    (4, "SLA-MIN-FM", "Minutos de indisponibilidade por força maior", "KPI", "Disponibilidade", "min", "Serviço", 1,
     "Minutos com a OLT de acesso fora de serviço em dias de força maior; reportados ao cliente, sem crédito"),
    (5, "SLA-INCID", "Incidentes imputáveis", "KPI", "Reposição", "n.º", "Serviço", 2,
     "Dias com indisponibilidade imputável da OLT mais avarias do acesso do cliente"),
    (6, "SLA-MTTR", "Tempo médio de reposição (MTTR)", "KPI", "Reposição", "h", "Serviço", 2,
     "Minutos de indisponibilidade imputáveis / 60 / incidentes imputáveis"),
    (7, "SLA-REP-MAX", "Tempo máximo de reposição", "KQI", "Reposição", "h", "Cliente", 2,
     "Maior duração de um incidente imputável no mês"),
    (8, "SLA-DISP-MOVEL", "Disponibilidade móvel no site principal", "KPI", "Disponibilidade", "%", "Serviço", 1,
     "100 x (1 - minutos sem serviço do site que serve a maioria das linhas móveis / minutos do período); informativo"),
    (9, "SLA-CREDITO", "Crédito calculado", "KPI", "Compensação", "% da mensalidade", "Cliente", 3,
     CREDIT_RULE + " (SLA Ouro e Prata; nos SLA negociados, as condições do próprio acordo)"),
]
SLS_PARAMS = (1, 3, 5, 6, 7, 8)   # indicators that are parameters of the service level specification
IND_GROUPS = [(1, "Disponibilidade"), (2, "Reposição do serviço"), (3, "Compensação")]
SLA_VALUES = [(1, "ROUND(p.AVAILABILITY_PCT, 3)"), (2, "ROUND(p.RAW_AVAILABILITY_PCT, 3)"), (3, "ROUND(p.DOWN_MIN)"),
              (4, "p.FM_DOWN_MIN"), (5, "p.INCIDENTS"), (6, "IFF(p.INCIDENTS > 0, ROUND(p.MTTR_H, 2), NULL)"),
              (7, "ROUND(p.MAX_RESTORE_H, 2)"), (8, "ROUND(p.MOBILE_AVAILABILITY_PCT::FLOAT, 3)"), (9, "ROUND(100 * p.CREDIT_PCT)")]
TERMS = [(1, "Objetivo de disponibilidade"), (2, "Tempo de reposição"), (3, "Compensações por incumprimento"),
         (4, "Exclusões e força maior")]
TERM_TEXT = ("CASE v.K WHEN 1 THEN 'A SnowTelco garante uma disponibilidade mensal do acesso de fibra igual ou superior a ' "
             "|| TO_VARCHAR(s.TARGET_PCT) || '%, medida por mês civil.' "
             "WHEN 2 THEN 'Reposição do serviço até ' || s.RESTORE_TARGET_H || ' horas após a abertura do incidente, 24 horas por dia "
             "e 7 dias por semana.' "
             "WHEN 3 THEN 'Crédito de ' || s.CREDIT_RULE_TXT || '.' "
             "ELSE 'Os períodos de força maior, como uma falha geral da rede elétrica nacional, não contam para a disponibilidade "
             "e são reportados ao cliente.' END")

SLA_PRELUDE = f"""
-- Load-time SLA keys: tiers (from the world model), each SLA with the first fibre line it is
-- measured on, and each SLA-month with its notice date and the credit billed for it. A tier's
-- template terms are those of its SLAs that did not negotiate their own (02_world_67, V5).
CREATE OR REPLACE TABLE {W}.L_PERFORMANCE_TIER AS
SELECT t.TIER, IFF(t.TIER = 'OURO', 1, 2) AS TIER_N, INITCAP(t.TIER) AS TIER_NAME, t.TARGET_PCT, t.RESTORE_TARGET_H, a.SINCE
FROM (SELECT DISTINCT TIER, TARGET_PCT, RESTORE_TARGET_H FROM {W}.W_SLA WHERE NOT IS_NEGOTIATED) t
JOIN (SELECT TIER, DATE_TRUNC(month, MIN(START_DATE)) AS SINCE FROM {W}.W_SLA GROUP BY TIER) a ON a.TIER = t.TIER;
-- SLS_N: the SLA's service level specification (the tier's template, or its negotiated one);
-- THR_BASE + k: its thresholds and credits (k 1 availability, 2 restore).
CREATE OR REPLACE TABLE {W}.L_PERFORMANCE_SLA AS
SELECT s.*, t.TIER_N, t.TIER_NAME, c.IS_ORGANIZATION, mf.LINE_SEQ, cn.COMP_N, cn.NAME AS COMP_NAME, o.OFFER_N, o.NAME AS OFFER_NAME,
       cf.SPEC_N AS CFS_SPEC_N, org.LEGAL_NAME, olt.OLT_CODE, IFF(s.END_DATE <= '<% end_date %>', s.END_DATE, NULL) AS ENDED_ON,
       IFF(s.IS_NEGOTIATED, {NEG} + s.SLA_N, t.TIER_N) AS SLS_N, IFF(s.IS_NEGOTIATED, {NEG} + s.SLA_N * 10, t.TIER_N * 10) AS THR_BASE,
       IFF(s.IS_NEGOTIATED, ROUND(100 * s.CREDIT_STEP_PCT) || '% da mensalidade do serviço por cada 0.1 p.p. (ou fração) abaixo do objetivo '
                            || 'de disponibilidade, mais ' || ROUND(100 * s.RESTORE_CREDIT_PCT) || '% se a reposição exceder ' || s.RESTORE_TARGET_H
                            || ' h, até ' || ROUND(100 * s.CREDIT_CAP_PCT) || '%, na fatura do período seguinte', '{CREDIT_RULE}') AS CREDIT_RULE_TXT
FROM {W}.W_SLA s
JOIN {W}.L_PERFORMANCE_TIER t ON t.TIER = s.TIER
JOIN {W}.W_CUSTOMER c ON c.CUST_N = s.CUST_N
JOIN (SELECT l.CUST_N, l.LINE_SEQ, l.COMPONENT, l.OFFER_CODE
      FROM {W}.W_LINE l JOIN {W}.W_LINE_SITE ls ON ls.LINE_N = l.LINE_N
      WHERE l.LINE_TYPE = 'BROADBAND' AND ls.OLT_N IS NOT NULL AND l.CUST_N IN (SELECT CUST_N FROM {W}.W_SLA)
      QUALIFY ROW_NUMBER() OVER (PARTITION BY l.CUST_N ORDER BY l.START_DATE, l.LINE_N) = 1) mf ON mf.CUST_N = s.CUST_N
JOIN {W}.L_COMPONENT_N cn ON cn.COMPONENT = mf.COMPONENT
JOIN {W}.L_OFFER o ON o.OFFER_CODE = mf.OFFER_CODE
JOIN {W}.L_CFS_SPEC cf ON cf.LINE_TYPE = 'BROADBAND'
LEFT JOIN {W}.W_ORG org ON org.ORG_N = s.CUST_N
LEFT JOIN {W}.W_OLT olt ON olt.OLT_N = s.OLT_N;
CREATE OR REPLACE TABLE {W}.L_PERFORMANCE_SLA_MONTH AS
SELECT sm.*, s.TIER_N, s.TIER_NAME, s.OLT_N, s.IS_ORGANIZATION, m.IS_PARTIAL, sm.SLA_N * 100 + sm.MONTH_IDX AS PERF_N,
       nd.D AS NOTICE_DATE, cr.CREDIT_EUR, lb.LABEL AS FM_LABEL, s.IS_NEGOTIATED, s.THR_BASE
FROM {W}.W_SLA_MONTH sm
JOIN {W}.L_PERFORMANCE_SLA s ON s.SLA_N = sm.SLA_N
JOIN {W}.W_MONTH m ON m.MONTH_START = sm.MONTH_START
LEFT JOIN {W}.W_EVENT_LABEL lb ON lb.EVENT_KEY = sm.FM_EVENT_KEY
-- Monthly SLA reports and notices go out on the third working day of the next month.
LEFT JOIN (SELECT MONTH_START, D FROM {W}.W_DAY WHERE NOT IS_WEEKEND AND NOT COALESCE(IS_HOLIDAY, FALSE)
           QUALIFY ROW_NUMBER() OVER (PARTITION BY MONTH_START ORDER BY D) = 3) nd ON nd.MONTH_START = DATEADD(month, 1, sm.MONTH_START)
-- The SLA credit on the next period's bill (02_world_70_billing.sql); none yet for the last months.
LEFT JOIN (SELECT b.CUST_N, b.MONTH_START, -SUM(ch.AMOUNT_NET) AS CREDIT_EUR
           FROM {W}.W_CHARGE ch JOIN {W}.W_BILL b ON b.BILL_N = ch.BILL_N
           WHERE ch.CHARGE_TYPE = 'CREDITO' AND ch.DESCRIPTION LIKE 'Crédito SLA%' GROUP BY 1, 2) cr
       ON cr.CUST_N = sm.CUST_N AND cr.MONTH_START = DATEADD(month, 1, sm.MONTH_START);
-- Força maior periods: each real event that took SLA customers' service down, from its first
-- outage or cut to the last one repaired (02_world_67 excludes those minutes).
CREATE OR REPLACE TABLE {W}.L_PERFORMANCE_FM AS
WITH t AS (
  SELECT EVENT_KEY, DOWN_FROM, DOWN_TO FROM {W}.W_SITE_OUTAGE WHERE EVENT_KEY IS NOT NULL
  UNION ALL SELECT EVENT_KEY, DOWN_FROM, DOWN_TO FROM {W}.W_FIXED_OUTAGE
)
SELECT t.EVENT_KEY, DENSE_RANK() OVER (ORDER BY MIN(t.DOWN_FROM), t.EVENT_KEY) AS FM_N, lb.LABEL,
       DATE_TRUNC(day, MIN(t.DOWN_FROM)) AS FM_FROM,
       LEAST(DATEADD(day, 1, DATE_TRUNC(day, MAX(t.DOWN_TO))), DATEADD(day, 1, '<% end_date %>'::DATE)::TIMESTAMP_NTZ) AS FM_TO
FROM t JOIN {W}.W_EVENT_LABEL lb ON lb.EVENT_KEY = t.EVENT_KEY
WHERE t.EVENT_KEY IN (SELECT FM_EVENT_KEY FROM {W}.W_SLA_MONTH WHERE FM_EVENT_KEY IS NOT NULL)
GROUP BY t.EVENT_KEY, lb.LABEL;
"""


def specs() -> list:
    from .network_links import HIERARCHY  # also registers network_links' codes, which some links below name
    s: list = [PRELUDE]
    # --- KPI catalogue: metric definitions, categories, measures and thresholds ----------------
    s.append(Link("METRIC_DEFINITION_CATEGORY", vals(["N", "NAME", "DESCR", "REF"], CATEGORIES),
                  {"METRIC_DEFINITION_CATEGORY_ID": sid("METRIC_CATEGORY", "v.N"), "NAME": "v.NAME", "DESCRIPTION": "v.DESCR",
                   "LINKAGE_REFERENCE": "v.REF"},
                  label="KPI categories"))
    kpis = vals(["N", "CODE", "NAME", "UNIT", "MO", "CAT", "COLL", "DESCR"], KPIS)
    # A daily KPI the annual plan's target rolls up is a member of the plan's calculation hierarchy.
    member = "CASE v.N " + " ".join(f"WHEN {low} THEN {sid('NL_PM', f'3000000000000 + {k}')}" for k, _, low in HIERARCHY) + " END"
    s.append(Entity(
        "PERFORMANCE_METRIC_DEFINITION", kpis, sid("METRIC_DEF", "v.N"),
        {"ID": "'KPI-' || v.CODE", "NAME": "v.NAME", "DESCRIPTION": "v.DESCR || ' [' || v.UNIT || ']'", "COLLECTION_TYPE": "v.COLL",
         "METRIC_LEVEL": "v.MO", "PERSPECTIVE": "IFF(v.CAT = 6, 'Cliente', 'Rede')", "STATUS": "'Ativo'", "ENTRY_DATE": PM_SINCE,
         "LAST_USED": "'<% end_date %>'::TIMESTAMP_NTZ", "VALID_FOR_START_DATE_TIME": PM_SINCE, "METRIC_DEFINITION_HIERARCHY_MEMBER_ID": member},
        label="KPI definitions (network, contact-centre queues)"))
    s.append(Link("METRIC_DEFINITION_CATEGORIZED_BY", kpis,
                  {"MERTIC_DEFINITION_CATEGORY_ID": sid("METRIC_CATEGORY", "v.CAT"), "METRIC_DEFINITION_ID": sid("METRIC_DEF", "v.N")},
                  label="KPI -> category"))
    # Cell KPIs apply to LTE and NR cells (resource specs 6, 7), OLT KPIs to GPON OLTs (8),
    # backhaul KPIs to fibre and microwave links (36, 37).
    s.append(Link("METRIC_DEFINITION_DEFINED_FOR", f"{kpis} JOIN (SELECT * FROM {MEASURED_SPECS}) r ON r.MO = v.MO",
                  {"METRIC_DEFINITION_ID": sid("METRIC_DEF", "v.N"), "SPECIFICATION_ID": sid("RESOURCE_SPEC", "r.RS")},
                  label="KPI -> resource specification"))
    s.append(Link("METRIC_DEF_MEASURE_GROUP", vals(["N", "NAME"], DEF_GROUPS),
                  {"METRIC_DEF_MEASURE_GROUP_ID": sid("METRIC_DEF_MEASURE_GROUP", "v.N"), "NAME": "v.NAME"},
                  label="KPI measure groups"))
    measures = vals(["N", "KPI", "GRP", "FREQ", "PERIOD", "ACC", "VTYPE", "UNIT", "METHOD"],
                    [m + (KPI[m[1]][3], CAPTURE[m[2]]) for m in MEASURES])
    measure = {"ACCURACY": "v.ACC", "CAPTURE_FREQUENCY": "v.FREQ", "CAPTURE_METHOD": "v.METHOD", "CAPTURE_PERIOD": "v.PERIOD",
               "UNIT_OF_MEASURE": "v.UNIT", "VALUE_TYPE": "v.VTYPE", "VALID_FOR_START_DATE_TIME": PM_SINCE,
               "METRIC_DEFINITION_ID": sid("METRIC_DEF", "v.KPI"), "METRIC_DEF_MEASURE_GROUP_ID": sid("METRIC_DEF_MEASURE_GROUP", "v.GRP")}
    s.append(Link("METRIC_DEF_MEASURE", measures, dict(measure, METRIC_DEF_MEASURE_ID=sid("METRIC_DEF_MEASURE", "v.N")),
                  where=f"v.N <> {TWAMP_MEASURE}", label="KPI measures (daily, hourly, half-hourly)"))
    # The OLT-BNG latency is what each OLT's TWAMP test measures (network_links.py): a test measure definition.
    s.append(Entity("TEST_MEASURE_DEFINITION", measures, sid("METRIC_DEF_MEASURE", "v.N"), measure,
                    where=f"v.N = {TWAMP_MEASURE}", label="KPI-OLT-LAT daily measure (TWAMP test measure)"))
    rules = f"{W}.L_PERFORMANCE_RULE r"
    sets = f"(SELECT DISTINCT SET_N, SRC, KPI_NAME FROM {rules}) t"
    s.append(Link("METRIC_DEF_MEASURE_THRESHOLD_SET", sets,
                  {"METRIC_DEF_MEASURE_THRESHOLD_SET_ID": sid("METRIC_THRESHOLD_SET", "t.SET_N"), "ID": "'LIM-' || t.SET_N",
                   "NAME": "'Limiares - ' || t.KPI_NAME || CASE t.SRC WHEN 2 THEN ' (horária)' WHEN 5 THEN ' (meia hora)' ELSE ' (diária)' END",
                   "THRESHOLD_TYPE": "'Estático'",
                   "DESCRIPTION": "'Limiares de alerta avaliados no fecho de cada período de medição'"},
                  label="KPI threshold sets"))
    s.append(Link("METRIC_DEF_MEASURE_EVALUATED_USING", sets,
                  {"METRIC_DEFINITION_THRESHOLD_SET_ID": sid("METRIC_THRESHOLD_SET", "t.SET_N"),
                   "METRIC_DEF_MEASUREMENT_ID": sid("METRIC_DEF_MEASURE", "t.SET_N")},
                  label="KPI measure -> threshold set"))
    s.append(Entity(
        "METRIC_THRESHOLD_RULE_DEFINITION", rules, sid("METRIC_THRESHOLD_RULE", "r.RULE_N"),
        {"CONFORMANCE_COMPARATOR_LOWER": "IFF(r.OP = '<', '>=', NULL)", "CONFORMANCE_TARGET_LOWER": "IFF(r.OP = '<', r.LIMIT_TXT, NULL)",
         "CONFORMANCE_COMPARATOR_UPPER": "IFF(r.OP = '>', '<=', NULL)", "CONFORMANCE_TARGET_UPPER": "IFF(r.OP = '>', r.LIMIT_TXT, NULL)",
         "NUMBER_OF_ALLOWED_CROSSING": f"IFF(r.RULE_N IN {CAPACITY_REVIEW_RULES}, {REVIEW_HOT_DAYS} - 1, 0)",
         "TOLERANCE_PERIOD": f"IFF(r.RULE_N IN {CAPACITY_REVIEW_RULES}, 'P3M', r.PERIOD)",
         "NAME": "r.NAME", "DESCRIPTION": "r.DESCR", "THRESHOLD_RULE_SEVERITY": "r.SEVERITY",
         "METRIC_DEF_MEASURE_THRESHOLD_ID": sid("METRIC_THRESHOLD_SET", "r.SET_N")},
        label="KPI threshold rules"))
    mdef = {m[0]: m for m in MEASURES}
    methods = vals(["N", "FORMULA", "PROSE", "EXC", "DESCR"],
                   [(n, f, p, e, f"Cálculo do KPI {KPI[mdef[n][1]][2]} ({mdef[n][3].lower()})" + (HOURLY_NOTE if mdef[n][2] == 2 else ""))
                    for n, f, p, e in METHODS])
    s.append(Link("METRIC_DEFINITION_DETERMINATION_METHOD", methods,
                  {"METRIC_DEFINITION_DETERMINATION_METHOD_ID": sid("METRIC_METHOD", "v.N"), "TYPE": "'Fórmula'",
                   "DERIVATION_FORMULA": "v.FORMULA", "PROSE_FORMULA": "v.PROSE", "EXCEPTION_ACTION": "v.EXC", "DESCRIPTION": "v.DESCR",
                   "VALID_FOR_START_DATE_TIME": PM_SINCE, "METRIC_DEF_MEASURE_ID": sid("METRIC_DEF_MEASURE", "v.N")},
                  label="KPI formulas"))
    cons = vals(["N", "CODE", "NAME", "ACTION", "REP"], CONSEQUENCES)
    s.append(Link("METRIC_DEF_MEASURE_CONSEQUENCE", cons,
                  {"METRIC_DEF_MEASURE_CONSEQUENCE_ID": sid("METRIC_DEF_CONSEQUENCE", "v.N"), "ID": "v.CODE", "NAME": "v.NAME",
                   "DESCRIPTION": "'Consequência da ultrapassagem de um limiar: ' || v.NAME", "PRESCRIBED_ACTION": "v.ACTION",
                   "REPEAT_ACTION": "v.REP", "VALID_FOR_START_DATE_TIME": PM_SINCE},
                  label="threshold consequences"))
    s.append(Link("METRIC_DEF_MEASURE_THRESHOLD_RESULTS_IN", rules,
                  {"METRIC_THRESHOLD_RULE_ID": sid("METRIC_THRESHOLD_RULE", "r.RULE_N"),
                   "METRIC_DEF_MEASURE_CONSEQUENCE_ID": sid("METRIC_DEF_CONSEQUENCE", "r.CONSEQ_N")},
                  label="threshold rule -> consequence"))
    s.append(Link("METRIC_DEF_MEASURE_EXPRESSION", rules,
                  {"METRIC_DEF_MEASURE_EXPRESSION_ID": sid("METRIC_DEF_EXPRESSION", "r.RULE_N"),
                   "METRIC_DEF_MEASURE_APPLICABILITY": "FALSE", "METRIC_DEF_MEASURE_CONSEQUENCE": "TRUE",
                   "METRIC_DEF_MEASURE_THRESHOLD_RULE": "TRUE", "VALID_FOR_START_DATE_TIME": PM_SINCE,
                   "METRIC_DEF_MEASURE_ID": sid("METRIC_DEF_MEASURE", "r.SET_N"),
                   "METRIC_DEF_MEASURE_THRESHOLD_RULE1_ID": sid("METRIC_THRESHOLD_RULE", "r.RULE_N"),
                   "METRIC_DEF_MEASURE_CONSEQUENCE1_ID": sid("METRIC_DEF_CONSEQUENCE", "r.CONSEQ_N")},
                  label="KPI measure + threshold rule + consequence"))
    s.append(Link("CONSEQUENCE_METRIC_NOTIFICATION_SPEC", "(SELECT 1 AS N) x",
                  {"CONSEQUENCE_METRIC_NOTIFICATION_SPEC_ID": sid("METRIC_NOTIFICATION_SPEC", "1")},
                  label="NOC threshold alert specification"))
    s.append(Link("METRIC_DEF_MEASURE_CONSEQUENCE_RESULTS_IN", cons,
                  {"CONSEQUENCE_METRIC_NOTIFICATION_SPEC_ID": sid("METRIC_NOTIFICATION_SPEC", "1"),
                   "METRIC_DEF_MEASURE_CONSEQUENCE_ID": sid("METRIC_DEF_CONSEQUENCE", "v.N")},
                  where="v.N IN (1, 2)", label="NOC consequences -> alert specification"))

    # --- PM jobs: 15-minute collection from the vendor OSS, KPI production, threshold monitoring ---
    jobs = vals(["N", "KIND", "JOB", "GRAN", "FMT", "PROD", "CONS", "CJOB", "GRP"], JOBS)
    job = {"JOB_ID": "v.JOB", "GRANULARITY": "v.GRAN", "ADMIN_STATE": "'Desbloqueado'", "EXECUTION_STATE": "'Em execução'",
           "JOB_PRIORITY": "IFF(v.KIND = 'T', 'Alta', 'Normal')", "PRODUCING_APPLICATION_ID": "v.PROD",
           "CONSUMING_APPLICATION_ID": "v.CONS", "CREATION_TIME": PM_SINCE}
    s.append(Entity("METRIC_MEASUREMENT_COLLECTION_JOB", jobs, sid("METRIC_JOB", "v.N"),
                    dict(job, OUTPUT_FORMAT="v.FMT", REPORTING_PERIOD="v.GRAN"), where="v.KIND = 'C'",
                    label="PM collection jobs (vendor OSS)"))
    s.append(Entity("METRIC_MEASUREMENT_PRODUCTION_JOB", jobs, sid("METRIC_JOB", "v.N"),
                    dict(job, METRIC_MEASUREMENT_COLLECTION_JOB_ID=sid("METRIC_JOB", "v.CJOB")), where="v.KIND = 'P'",
                    label="KPI production jobs"))
    s.append(Entity("METRIC_MEASUREMENT_THRESHOLD_JOB", jobs, sid("METRIC_JOB", "v.N"), job, where="v.KIND = 'T'",
                    label="KPI threshold monitoring job"))
    s.append(Link("METIRC_DEF_MEASURE_MEASURED_BY", f"{jobs} JOIN (SELECT * FROM {measures}) m ON m.GRP = v.GRP",
                  {"METRIC_MEASUREMENT_JOB_ID": sid("METRIC_JOB", "v.N"), "METRIC_DEF_MEASURE_ID": sid("METRIC_DEF_MEASURE", "m.N")},
                  label="KPI measure -> production jobs"))
    s.append(Link("METRIC_MEASUREMENT_THRESHOLD_JOB_EVALUATES", f"{jobs} CROSS JOIN {sets}",
                  {"METRIC_MEASUREMENT_THRESHOLD_JOB_ID": sid("METRIC_JOB", "v.N"),
                   "METRIC_DEF_MEASURE_THRESHOLD_ID": sid("METRIC_THRESHOLD_SET", "t.SET_N")},
                  where="v.KIND = 'T'", label="threshold job -> threshold sets"))

    # --- performance specifications and measurement intervals ------------------------------------
    pspecs = vals(["N", "CODE", "NAME", "DESCR", "IV"], PERF_SPECS)
    pspec = {"ID": "v.CODE", "NAME": "v.NAME", "DESCRIPTION": "v.DESCR",
             "VALID_FOR_START_DATE_TIME": f"IFF(v.N = 4, {SLA_SINCE}, {PM_SINCE})"}
    on_resource = "CASE v.N " + " ".join(f"WHEN {n} THEN {sid('RESOURCE_SPEC', str(rs))}" for n, rs in RESOURCE_PERF_SPEC.items() if rs) + " END"
    s.append(Entity("SERVICE_PERFORMANCE_SPEC", pspecs, sid("PERF_SPEC", "v.N"), pspec,
                    where=f"v.N = {SERVICE_PERF_SPEC}", label="service performance specification (SLA months)"))
    s.append(Entity("RESOURCE_PERFORMANCE_SPEC", pspecs, sid("PERF_SPEC", "v.N"),
                    dict(pspec, RESOURCE_SPECIFICATION_ID=on_resource),
                    where=f"v.N IN {tuple(RESOURCE_PERF_SPEC)}", label="resource performance specifications"))
    s.append(Link("PERFORMANCE_SPECIFICATION", pspecs, dict(pspec, PERFORMANCE_SPECIFICATION_ID=sid("PERF_SPEC", "v.N")),
                  where=f"v.N NOT IN {tuple(RESOURCE_PERF_SPEC) + (SERVICE_PERF_SPEC,)}", label="performance specifications (queues, agents)"))
    s.append(Link("PERFORMANCE_SPECIFICATION_INTERVAL", vals(["N", "CODE", "NAME", "IV", "DESCR"], INTERVALS),
                  {"PERFORMANCE_SPECIFICATION_INTERVAL_ID": sid("PERF_INTERVAL", "v.N"), "ID": "v.CODE", "NAME": "v.NAME",
                   "INTERVAL": "v.IV", "DESCRIPTION": "v.DESCR", "VALID_FOR_START_DATE_TIME": PM_SINCE},
                  label="measurement intervals"))
    s.append(Link("PERFORMANCE_SPEC_MEASURED_DURING", pspecs,
                  {"PERFORMANCE_SPECIFICATION_INTERVAL_ID": sid("PERF_INTERVAL", "v.IV"),
                   "PERFORMANCE_SPECIFICATION_ID": sid("PERF_SPEC", "v.N")},
                  label="performance specification -> interval"))
    s.append(Link("RESOURCE_SPECIFICATION_PERF_ROLE",
                  f"{pspecs} JOIN (SELECT * FROM {MEASURED_SPECS}) r "
                  "ON r.MO = CASE v.N WHEN 3 THEN 'OLT' WHEN 5 THEN 'Ligação de backhaul' WHEN 1 THEN 'Célula' WHEN 2 THEN 'Célula' "
                  "WHEN 9 THEN 'Sistema de energia' END",
                  {"RESOURCE_SPECIFICATION_PERF_ROLE_ID": sid("RESOURCE_SPEC_PERF_ROLE", "v.N * 100 + r.RS"),
                   "ROLE_TYPE": "'Recurso medido'", "VALID_FOR_START_DATE_TIME": PM_SINCE,
                   "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "r.RS"), "PERFORMANCE_SPECIFICATION_ID": sid("PERF_SPEC", "v.N")},
                  where=f"v.N NOT IN {NOT_RESOURCES}", label="resource specification -> performance specification"))
    # Measure group n is also the performance specification n (1 cell-day, 2 cell-hour, 3 OLT-day, 5 backhaul-day,
    # 6 queue half-hour, 7 queue-day).
    s.append(Link("PERFORMANCE_METRIC_DEF_DEFINED_FOR", f"(SELECT DISTINCT KPI, GRP FROM {measures}) d",
                  {"PERFORMANCE_METRIC_DEFINITION_ID": sid("METRIC_DEF", "d.KPI"), "PERFORMANCE_SPECIFICATION_ID": sid("PERF_SPEC", "d.GRP")},
                  label="KPI -> performance specification"))

    # --- measured KPIs: one group per source and period, one measure per KPI and object ------------
    s.append(Link("METRIC_MEASURE_GROUP", MEASURE_GROUPS,
                  {"METRIC_MEASURE_GROUP_ID": sid("METRIC_MEASURE_GROUP", "g.GROUP_N"),
                   "MEASURE_DATE_TIME": "TO_VARCHAR(g.T, 'YYYY-MM-DD\"T\"HH24:MI:SS')",
                   "NAME": "CASE g.DG WHEN 1 THEN 'KPI diários de célula rádio - ' WHEN 2 THEN 'KPI horários de célula rádio - ' "
                           "WHEN 5 THEN 'KPI diários de backhaul - ' WHEN 6 THEN 'KPI de meia hora das filas de atendimento - ' "
                           "WHEN 7 THEN 'KPI diários das filas de atendimento - ' WHEN 8 THEN 'KPI diários de energia dos sites - ' "
                           "ELSE 'KPI diários de OLT GPON - ' END "
                           "|| IFF(g.DG IN (2, 6), TO_VARCHAR(g.T, 'YYYY-MM-DD HH24:MI'), TO_VARCHAR(g.T, 'YYYY-MM-DD'))"},
                  label="KPI measure groups (one per source and period)"))
    s.append(Link("METRIC_DEF_MEASURE_GROUP_DEFINES", MEASURE_GROUPS,
                  {"METRIC_MEASURE_GROUP_ID": sid("METRIC_MEASURE_GROUP", "g.GROUP_N"),
                   "METRIC_DEF_MEASURE_GROUP_ID": sid("METRIC_DEF_MEASURE_GROUP", "g.DG")},
                  label="measure group -> definition"))
    for src, label in ((1, "daily cell KPIs (availability, drops, throughput, PRB, traffic)"),
                       (3, "daily OLT KPIs (availability, PON peak, latency, ONTs online)"),
                       (4, "daily backhaul KPIs (busy-hour utilisation and throughput)"),
                       (2, "hourly cell KPIs on 28-29 April 2025 (availability, drops, traffic)"),
                       (5, "half-hourly contact-centre queue KPIs (calls, service level, waits, abandonment, occupancy, agents)"),
                       (6, "daily contact-centre queue KPIs"),
                       (7, "daily site energy KPIs (energy, energy per GB, generator diesel)")):
        so = SOURCES[src]
        suffix = so.get("suffix", 2 if src == 2 else 1)
        value = {"METRIC_MEASURE_ID": sid(so["code"], f"{so['n']} + x.VALUE:k::INT"), "VALUE": "x.VALUE:v::VARCHAR",
                 "ROOT_ENTITY_ID": so["res"],
                 "METRIC_DEF_MEASURE_ID": sid("METRIC_DEF_MEASURE", f"x.VALUE:k::INT * 10 + {suffix}"),
                 "METRIC_MEASURE_GROUP_ID": sid("METRIC_MEASURE_GROUP", so["group"])}
        kpis = [kv for kv in KPI_VALUES[src] if kv[0] * 10 + suffix != TWAMP_MEASURE]
        s.append(Link("METRIC_MEASURE", f"{so['from']},\n{measure_rows(kpis)}", value, where="x.VALUE:v IS NOT NULL", label=label))
        twamp = [kv for kv in KPI_VALUES[src] if kv[0] * 10 + suffix == TWAMP_MEASURE]
        if twamp:  # each OLT's daily round-trip time is the result of its TWAMP test (network_links.py)
            rest = {c: v for c, v in value.items() if c != "METRIC_MEASURE_ID"}
            s.append(Entity("TEST_MEASURE", f"{so['from']},\n{measure_rows(twamp)}", value["METRIC_MEASURE_ID"],
                            dict(rest, TEST_ID=sid("NL_TEST", "k.OLT_N")),
                            where="x.VALUE:v IS NOT NULL", label="daily OLT-BNG latency (TWAMP test measures)"))

    # --- threshold crossings: crossing -> consequence -> NOC alert (alert at onset only) ---------
    s.append(crossing_sql())
    cx = f"{W}.L_PERFORMANCE_CROSSING c"
    measure_id = (f"CASE c.SRC WHEN 1 THEN {sid('METRIC_MEASURE', 'c.MEASURE_N')} WHEN 2 THEN {sid('METRIC_MEASURE_HOUR', 'c.MEASURE_N')} "
                  f"WHEN 4 THEN {sid('METRIC_MEASURE_BH', 'c.MEASURE_N')} WHEN 3 THEN {sid('METRIC_MEASURE_OLT', 'c.MEASURE_N')} "
                  f"ELSE {sid('METRIC_MEASURE_CC', 'c.MEASURE_N')} END")
    s.append(Link("METRIC_MEASURE_THRESHOLD_RULE", cx,
                  {"METRIC_MEASURE_THRESHOLD_RULE_ID": sid("METRIC_CROSSING", "c.CROSS_N"), "METRIC_MEASURE_ID": measure_id},
                  label="threshold crossings (most severe rule per measured value)"))
    s.append(Link("METRIC_DEF_MEASURE_THRESHOLD_DESCRIBES", cx,
                  {"METRIC_MEASURE_THRESHOLD_ID": sid("METRIC_CROSSING", "c.CROSS_N"),
                   "METRIC_DEF_MEASURE_THRESHOLD_ID": sid("METRIC_THRESHOLD_RULE", "c.RULE_N")},
                  label="crossing -> threshold rule"))
    s.append(Link("METRIC_MEASURE_CONSEQUENCE", cx,
                  {"METRIC_MEASURE_CONSEQUENCE_ID": sid("METRIC_CONSEQUENCE", "c.CROSS_N"),
                   "METRIC_MEASURE_THRESHOLD_RULE_ID": sid("METRIC_CROSSING", "c.CROSS_N")},
                  label="crossing consequences"))
    s.append(Link("METRIC_DEF_MEASURE_CONSEQUENCE_DESCRIBES", cx,
                  {"METRIC_DEF_MEASURE_CONSEQUENCE_ID": sid("METRIC_DEF_CONSEQUENCE", "c.CONSEQ_N"),
                   "METRIC_MEASURE_CONSEQUENCE_ID": sid("METRIC_CONSEQUENCE", "c.CROSS_N")},
                  label="crossing consequence -> definition"))
    onset = "c.IS_ALERT AND c.NOTIFY_TS < DATEADD(day, 1, '<% end_date %>'::DATE)"
    s.append(Entity(
        "CONSEQUENCE_METRIC_NOTIFICATION", cx, sid("METRIC_NOTIFICATION", "c.CROSS_N"),
        {"METRIC_MEASURE_CONSEQUENCE_ID": sid("METRIC_CONSEQUENCE", "c.CROSS_N"),
         "ID": "'TCA-' || TO_VARCHAR(c.PERIOD_START, 'YYYYMMDDHH24') || '-' || c.OBJ_NAME || '-' || c.RULE_N",
         "START_DATE": "c.NOTIFY_TS", "END_DATE": "c.NOTIFY_TS", "STATUS": "'Enviada'",
         "DESCRIPTION": "'Alerta de limiar (' || c.SEVERITY || ') - ' || c.RULE_NAME || ': ' || c.OBJ_NAME || ' registou ' "
                        "|| c.V::VARCHAR || c.UNIT_TXT || ' em ' || IFF(c.SRC = 2, TO_VARCHAR(c.PERIOD_START, 'YYYY-MM-DD HH24:MI'), "
                        "TO_VARCHAR(c.PERIOD_START, 'YYYY-MM-DD')) || '. Ação: ' || c.CONSEQ_NAME"},
        where=onset, label="NOC threshold alerts (start or escalation of each run of major/critical crossings)"))
    s.append(Link("CONSEQUENCE_METRIC_NOTIFICATION_DESCRIBED_BY", cx,
                  {"CONSEQUENCE_METRIC_NOTIFICATION_ID": sid("METRIC_NOTIFICATION", "c.CROSS_N"),
                   "CONSEQUENCE_METRIC_NOTIFICATION_SPEC_ID": sid("METRIC_NOTIFICATION_SPEC", "1")},
                  where=onset, label="NOC alert -> specification"))

    # --- SLA catalogue: agreement, item and clause specifications; service level specifications ----
    s.append(SLA_PRELUDE)
    tiers = f"{W}.L_PERFORMANCE_TIER t"
    tier_since = "t.SINCE::TIMESTAMP_NTZ"
    s.append(Entity(
        "LEGALY_BINDING_AGREEMENT_SPECIFICATION", tiers, sid("SLA_AGREEMENT_SPEC", "t.TIER_N"),
        {"STATUS": "'Ativo'", "VALID_FOR_START_DATE_TIME": tier_since, "ROOT_ENTITY.ID": "'SLA-' || t.TIER",
         "ROOT_ENTITY.NAME": "'Acordo de nível de serviço ' || t.TIER_NAME",
         "ROOT_ENTITY.DESCRIPTION": "'Disponibilidade mensal mínima de ' || TO_VARCHAR(t.TARGET_PCT) || '% e reposição em ' "
                                    "|| t.RESTORE_TARGET_H || ' h no acesso de fibra empresarial'"},
        label="SLA agreement specifications (Ouro, Prata)"))
    s.append(Entity("AGREEMENT_ITEM_SPECIFICATION", "(SELECT 1 AS N) x", sid("SLA_ITEM_SPEC", "1"),
                    {"STATUS": "'Ativo'", "VALID_FOR_START_DATE_TIME": SLA_SINCE, "ROOT_ENTITY.ID": "'SLA-ITEM-FIBRA'",
                     "ROOT_ENTITY.NAME": "'Nível de serviço do acesso de fibra empresarial'"},
                    label="SLA item specification"))
    s.append(Link("AGREEMENT_SPECIFICATIONS_CONSISTS_OF", tiers,
                  {"AGREEMENT_SPECIFICATION_ID": sid("SLA_AGREEMENT_SPEC", "t.TIER_N"), "AGREEMENT_ITEM_SPECIFICATION_ID": sid("SLA_ITEM_SPEC", "1")},
                  label="SLA specification -> item specification"))
    terms = vals(["K", "NAME"], TERMS)
    s.append(Entity("AGREEMENT_TERM_OR_CONDITION_SPECIFICATION", terms, sid("SLA_TERM_SPEC", "v.K"),
                    {"STATUS": "'Ativo'", "VALID_FOR_START_DATE_TIME": SLA_SINCE, "ROOT_ENTITY.ID": "'CL-SLA-' || v.K",
                     "ROOT_ENTITY.NAME": "v.NAME"},
                    label="SLA clause specifications"))
    s.append(Link("AGREEMENT_TERM_OR_CONDITION_SPECIFICATION_CAN_BE_USED_FOR_AGREEMENT_SPECIFICATION", f"{terms} CROSS JOIN {tiers}",
                  {"AGREEMENT_SPECIFICATION_ID": sid("SLA_AGREEMENT_SPEC", "t.TIER_N"),
                   "AGREEMENT_TERM_OR_CONDITION_SPECIFICATION_ID": sid("SLA_TERM_SPEC", "v.K")},
                  label="SLA clause -> SLA specification"))
    s.append(Entity("TEMPLATE_SERVICE_LEVEL_SPEC", tiers, sid("SLA_SPEC", "t.TIER_N"), {"VALID_FOR_START_DATE_TIME": tier_since},
                    label="service level specification templates (Ouro, Prata)"))
    ind = vals(["K", "CODE", "NAME", "CAT", "TYPE", "UNIT", "PERSP", "GRP", "ALG"], SLA_INDICATORS)
    for leaf, cat in (("KEY_QUALITY_INDICATOR_SLS_PARM", "KQI"), ("KEY_PERFORMANCE_INDICATOR_SLS_PARM", "KPI")):
        param = {"CATEGORY": "v.NAME || ' (' || v.UNIT || ')'", "PERSPECTIVE": "v.PERSP", "VALID_FOR_START_DATE_TIME": tier_since,
                 "SERVICE_LEVEL_SPECIFICATION_ID": sid("SLA_SPEC", "t.TIER_N")}
        if cat == "KQI":
            param["TRANSFORMATION_ALGORITHM"] = "v.ALG"
        s.append(Entity(leaf, f"{ind} CROSS JOIN {tiers}", sid("SLA_SPEC_PARAM", "t.TIER_N * 10 + v.K"), param,
                        where=f"v.CAT = '{cat}' AND v.K IN {SLS_PARAMS}", label=f"service level parameters ({cat})"))
    # Objectives: 1 monthly availability (parameter 1), 2 maximum restore time (parameter 7).
    obj = f"{tiers} CROSS JOIN (SELECT 1 AS K, 1 AS PARAM UNION ALL SELECT 2, 7) o"
    s.append(Link("SERVICE_LEVEL_OBJECTIVE", obj,
                  {"SERVICE_LEVEL_OBJECTIVE_ID": sid("SLA_OBJECTIVE", "t.TIER_N * 10 + o.K"),
                   "CONFORMANCE_COMPARATOR": "IFF(o.K = 1, '>=', '<=')",
                   "CONFORMANCE_TARGET": "IFF(o.K = 1, TO_VARCHAR(t.TARGET_PCT), TO_VARCHAR(t.RESTORE_TARGET_H))",
                   "CONFORMANCE_PERIOD": "'Mês civil'", "GRACE_PERIODS": "0", "VALID_FOR_START_DATE_TIME": tier_since,
                   "SERVICE_LEVEL_SPECIFICATION_ID": sid("SLA_SPEC", "t.TIER_N"),
                   "SERVICE_LEVEL_SPEC_PARAMETER_ID": sid("SLA_SPEC_PARAM", "t.TIER_N * 10 + o.PARAM")},
                  label="service level objectives (availability, restore time)"))
    s.append(Link("SERVICE_LEVEL_SPEC_CONSEQUENCE", obj,
                  {"SERVICE_LEVEL_SPEC_CONSEQUENCE_ID": sid("SLA_CONSEQUENCE", "t.TIER_N * 10 + o.K"),
                   "PRESCRIBED_ACTION": "IFF(o.K = 1, 'Crédito de 5% da mensalidade por cada 0.1 p.p. (ou fração) abaixo de ' "
                                        "|| TO_VARCHAR(t.TARGET_PCT) || '%', 'Crédito adicional de 10% da mensalidade se a reposição exceder ' "
                                        "|| t.RESTORE_TARGET_H || ' h') || ' (máximo de 30%, na fatura do período seguinte)'",
                   "VALID_FOR_START_DATE_TIME": tier_since, "SERVICE_LEVEL_SPECIFICATION_ID": sid("SLA_SPEC", "t.TIER_N")},
                  label="service level consequences (credits)"))
    s.append(Link("SERVICE_LEVEL_OBJECTIVE_UNMET_RESULT_IN", obj,
                  {"SERVICE_LEVEL_OBJECTIVE_ID": sid("SLA_OBJECTIVE", "t.TIER_N * 10 + o.K"),
                   "SERVICE_LEVEL_SPEC_CONSEQUENCE_ID": sid("SLA_CONSEQUENCE", "t.TIER_N * 10 + o.K")},
                  label="unmet objective -> credit"))
    s.append(Link("SERVICE_LEVEL_SPEC_APPLICABILITY", tiers,
                  {"SERVICE_LEVEL_SPEC_APPLICABILITY_ID": sid("SLA_APPLICABILITY", "t.TIER_N"),
                   "UNAPPLICABLE_APPLICABLE_CODE": "'Não aplicável (força maior)'", "UNAPP_APP_DAYS": "'Dias declarados de força maior'",
                   "UNAPP_APP_DURATION": "'Duração do evento de força maior'", "SERVICE_LEVEL_SPECIFICATION_ID": sid("SLA_SPEC", "t.TIER_N")},
                  label="force majeure exclusion"))
    s.append(Link("SERVICE_LEVEL_OBJECTIVE_IMPACTED_BY", obj,
                  {"SERVICE_LEVEL_SPEC_APPLICABILITY_ID": sid("SLA_APPLICABILITY", "t.TIER_N"),
                   "SERVICE_LEVEL_OBJECTIVE_ID": sid("SLA_OBJECTIVE", "t.TIER_N * 10 + o.K")},
                  label="force majeure -> objectives"))
    s.append(Link("SERVICE_LEVEL_SPEC_CONSEQUENCE_IMPACTED_BY", obj,
                  {"SERVICE_LEVEL_SPEC_APPLICABILITY_ID": sid("SLA_APPLICABILITY", "t.TIER_N"),
                   "SERVICE_LEVEL_SPEC_CONSEQUENCE_ID": sid("SLA_CONSEQUENCE", "t.TIER_N * 10 + o.K")},
                  label="force majeure -> credits"))
    s.append(Link("SERVICE_LEVEL_SPEC_EXPRESSION", obj,
                  {"SERVICE_LEVEL_SPEC_EXPRESSION_ID": sid("SLA_EXPRESSION", "t.TIER_N * 10 + o.K"),
                   "SERVICE_LEVEL_OBJECTIVE": "TRUE", "SERVICE_LEVEL_SPEC_APPLICABILITY": "TRUE", "SERVICE_LEVEL_SPEC_CONSEQUENCE": "TRUE",
                   "SERVICE_LEVEL_SPEC_PARAMETER": "TRUE", "VALID_FOR_START_DATE_TIME": tier_since,
                   "SERVICE_LEVEL_OBJECTIVE1_ID": sid("SLA_OBJECTIVE", "t.TIER_N * 10 + o.K"),
                   "SERVICE_LEVEL_SPEC_APPLICABILITY1_ID": sid("SLA_APPLICABILITY", "t.TIER_N"),
                   "SERVICE_LEVEL_SPEC_CONSEQUENCE1_ID": sid("SLA_CONSEQUENCE", "t.TIER_N * 10 + o.K"),
                   "SERVICE_LEVEL_SPEC_PARAMETER1_ID": sid("SLA_SPEC_PARAM", "t.TIER_N * 10 + o.PARAM"),
                   "SERVICE_LEVEL_SPECIFICATION_ID": sid("SLA_SPEC", "t.TIER_N")},
                  label="parameter + objective + exclusion + credit"))
    s.append(Link("SERVICE_SPEC_QUALITY_MEASURED_BY", f"{tiers} JOIN {W}.L_CFS_SPEC cf ON cf.LINE_TYPE = 'BROADBAND'",
                  {"SERVICE_SPECIFICATION_ID": sid("CFS_SPEC", "cf.SPEC_N"), "SERVICE_LEVEL_SPECIFICATION_ID": sid("SLA_SPEC", "t.TIER_N")},
                  label="fixed internet service -> service level specifications"))
    s.append(Link("PRODUCT_OFFER_QUALITY_MEASURED_BY", f"(SELECT DISTINCT OFFER_N, TIER_N FROM {W}.L_PERFORMANCE_SLA) o",
                  {"SERVICE_LEVEL_SPECIFICATION_ID": sid("SLA_SPEC", "o.TIER_N"), "PRODUCT_OFFERING_ID": sid("OFFER_SPEC", "o.OFFER_N")},
                  label="business fibre offerings -> service level specifications"))

    # --- negotiated service level specifications (V5): one per SLA whose holder negotiated its own --
    # terms (02_world_67: companies with 250 lines or more, municipalities by tender), with the
    # template's parameters and its own objectives, credits and força maior exclusion.
    neg = f"(SELECT * FROM {W}.L_PERFORMANCE_SLA WHERE IS_NEGOTIATED) n"
    nobj = f"{neg} CROSS JOIN (SELECT 1 AS K, 1 AS PARAM UNION ALL SELECT 2, 7) o"
    nspec = sid("SLA_SPEC", "n.SLS_N")
    n_since, n_until = "n.START_DATE::TIMESTAMP_NTZ", "n.ENDED_ON::TIMESTAMP_NTZ"
    n_name = "'SLA ' || n.TIER_NAME || ' negociado - ' || COALESCE(n.LEGAL_NAME, 'cliente ' || n.CUST_N)"

    def nk(code: str, k: str) -> str:
        return sid(code, f"n.THR_BASE + {k}")
    s.append(Entity("NEGOTIATED_SERVICE_LEVEL_SPEC", neg, nspec,
                    {"VALID_FOR_START_DATE_TIME": n_since, "VALID_FOR_END_DATE_TIME": n_until},
                    label="negotiated service level specifications (largest accounts)"))
    for leaf, cat in (("KEY_QUALITY_INDICATOR_SLS_PARM", "KQI"), ("KEY_PERFORMANCE_INDICATOR_SLS_PARM", "KPI")):
        param = {"CATEGORY": "v.NAME || ' (' || v.UNIT || ')'", "PERSPECTIVE": "v.PERSP", "VALID_FOR_START_DATE_TIME": n_since,
                 "VALID_FOR_END_DATE_TIME": n_until, "SERVICE_LEVEL_SPECIFICATION_ID": nspec}
        if cat == "KQI":
            param["TRANSFORMATION_ALGORITHM"] = "v.ALG"
        s.append(Entity(leaf, f"{ind} CROSS JOIN {neg}", nk("SLA_SPEC_PARAM", "v.K"), param,
                        where=f"v.CAT = '{cat}' AND v.K IN {SLS_PARAMS}", label=f"negotiated service level parameters ({cat})"))
    s.append(Link("SERVICE_LEVEL_OBJECTIVE", nobj,
                  {"SERVICE_LEVEL_OBJECTIVE_ID": nk("SLA_OBJECTIVE", "o.K"),
                   "CONFORMANCE_COMPARATOR": "IFF(o.K = 1, '>=', '<=')",
                   "CONFORMANCE_TARGET": "IFF(o.K = 1, TO_VARCHAR(n.TARGET_PCT), TO_VARCHAR(n.RESTORE_TARGET_H))",
                   "CONFORMANCE_PERIOD": "'Mês civil'", "GRACE_PERIODS": "0", "VALID_FOR_START_DATE_TIME": n_since,
                   "VALID_FOR_END_DATE_TIME": n_until, "SERVICE_LEVEL_SPECIFICATION_ID": nspec,
                   "SERVICE_LEVEL_SPEC_PARAMETER_ID": nk("SLA_SPEC_PARAM", "o.PARAM")},
                  label="negotiated service level objectives (availability, restore time)"))
    s.append(Link("SERVICE_LEVEL_SPEC_CONSEQUENCE", nobj,
                  {"SERVICE_LEVEL_SPEC_CONSEQUENCE_ID": nk("SLA_CONSEQUENCE", "o.K"),
                   "PRESCRIBED_ACTION": "IFF(o.K = 1, 'Crédito de ' || ROUND(100 * n.CREDIT_STEP_PCT) || '% da mensalidade por cada 0.1 p.p. (ou fração) abaixo de ' "
                                        "|| TO_VARCHAR(n.TARGET_PCT) || '%', 'Crédito adicional de ' || ROUND(100 * n.RESTORE_CREDIT_PCT) "
                                        "|| '% da mensalidade se a reposição exceder ' || n.RESTORE_TARGET_H || ' h') || ' (máximo de ' "
                                        "|| ROUND(100 * n.CREDIT_CAP_PCT) || '%, na fatura do período seguinte)'",
                   "VALID_FOR_START_DATE_TIME": n_since, "VALID_FOR_END_DATE_TIME": n_until, "SERVICE_LEVEL_SPECIFICATION_ID": nspec},
                  label="negotiated service level consequences (credits)"))
    s.append(Link("SERVICE_LEVEL_OBJECTIVE_UNMET_RESULT_IN", nobj,
                  {"SERVICE_LEVEL_OBJECTIVE_ID": nk("SLA_OBJECTIVE", "o.K"), "SERVICE_LEVEL_SPEC_CONSEQUENCE_ID": nk("SLA_CONSEQUENCE", "o.K")},
                  label="negotiated: unmet objective -> credit"))
    s.append(Link("SERVICE_LEVEL_SPEC_APPLICABILITY", neg,
                  {"SERVICE_LEVEL_SPEC_APPLICABILITY_ID": sid("SLA_APPLICABILITY", "n.SLS_N"),
                   "UNAPPLICABLE_APPLICABLE_CODE": "'Não aplicável (força maior)'", "UNAPP_APP_DAYS": "'Dias declarados de força maior'",
                   "UNAPP_APP_DURATION": "'Duração do evento de força maior'", "SERVICE_LEVEL_SPECIFICATION_ID": nspec},
                  label="negotiated: force majeure exclusion"))
    s.append(Link("SERVICE_LEVEL_OBJECTIVE_IMPACTED_BY", nobj,
                  {"SERVICE_LEVEL_SPEC_APPLICABILITY_ID": sid("SLA_APPLICABILITY", "n.SLS_N"),
                   "SERVICE_LEVEL_OBJECTIVE_ID": nk("SLA_OBJECTIVE", "o.K")},
                  label="negotiated: force majeure -> objectives"))
    s.append(Link("SERVICE_LEVEL_SPEC_CONSEQUENCE_IMPACTED_BY", nobj,
                  {"SERVICE_LEVEL_SPEC_APPLICABILITY_ID": sid("SLA_APPLICABILITY", "n.SLS_N"),
                   "SERVICE_LEVEL_SPEC_CONSEQUENCE_ID": nk("SLA_CONSEQUENCE", "o.K")},
                  label="negotiated: force majeure -> credits"))
    s.append(Link("SERVICE_LEVEL_SPEC_EXPRESSION", nobj,
                  {"SERVICE_LEVEL_SPEC_EXPRESSION_ID": nk("SLA_EXPRESSION", "o.K"),
                   "SERVICE_LEVEL_OBJECTIVE": "TRUE", "SERVICE_LEVEL_SPEC_APPLICABILITY": "TRUE", "SERVICE_LEVEL_SPEC_CONSEQUENCE": "TRUE",
                   "SERVICE_LEVEL_SPEC_PARAMETER": "TRUE", "VALID_FOR_START_DATE_TIME": n_since, "VALID_FOR_END_DATE_TIME": n_until,
                   "SERVICE_LEVEL_OBJECTIVE1_ID": nk("SLA_OBJECTIVE", "o.K"),
                   "SERVICE_LEVEL_SPEC_APPLICABILITY1_ID": sid("SLA_APPLICABILITY", "n.SLS_N"),
                   "SERVICE_LEVEL_SPEC_CONSEQUENCE1_ID": nk("SLA_CONSEQUENCE", "o.K"),
                   "SERVICE_LEVEL_SPEC_PARAMETER1_ID": nk("SLA_SPEC_PARAM", "o.PARAM"),
                   "SERVICE_LEVEL_SPECIFICATION_ID": nspec},
                  label="negotiated: parameter + objective + exclusion + credit"))

    # --- SLA monthly performance catalogue: indicators, contractual thresholds, força maior, credits ---
    groups = vals(["N", "NAME"], IND_GROUPS)
    s.append(Link("PERFORMANCE_INDICATOR_GROUP_SPECIFICATION", groups,
                  {"PERFORMANCE_INDICATOR_GROUP_SPECIFICATION_ID": sid("PERF_INDICATOR_GROUP_SPEC", "v.N"), "NAME": "v.NAME"},
                  label="SLA indicator group specifications"))
    s.append(Link("PERFORMANCE_INDICATOR_GROUP", groups,
                  {"PERFORMANCE_INDICATOR_GROUP_ID": sid("PERF_INDICATOR_GROUP", "v.N"), "NAME": "v.NAME"},
                  label="SLA indicator groups"))
    s.append(Link("PERFORMANCE_INDICTOR_GROUP_SPECIFICATION_DEFINES", groups,
                  {"PERFORMANCE_INDICATOR_GROUP_ID": sid("PERF_INDICATOR_GROUP", "v.N"),
                   "PERFORMANCE_INDICATOR_GROUP_SPECIFICATION_ID": sid("PERF_INDICATOR_GROUP_SPEC", "v.N")},
                  label="indicator group -> specification"))
    s.append(Link("PERFORMANCE_INDICATOR_SPECIFICATION", ind,
                  {"PERFORMANCE_INDICATOR_SPECIFICATION_ID": sid("PERF_INDICATOR_SPEC", "v.K"), "ID": "v.CODE", "NAME": "v.NAME",
                   "DESCRIPTION": "v.NAME || ' (' || v.UNIT || ') do acesso de fibra com SLA'", "INDICATOR_CATEGORY": "v.CAT",
                   "INDICATOR_TYPE": "v.TYPE", "INDICATOR_UNIT": "v.UNIT", "PERSPECTIVE": "v.PERSP", "COLLECTION_TYPE": "'Cálculo mensal'",
                   "DERIVATION_METHOD": "'Agregação mensal dos KPI diários da OLT de acesso e do site móvel principal e das avarias do acesso'",
                   "DERIVATION_ALGORITHM": "v.ALG", "VALID_FOR_START_DATE_TIME": SLA_SINCE,
                   "PERFORMANCE_INDICATOR_GROUP_SPECIFICATION_ID": sid("PERF_INDICATOR_GROUP_SPEC", "v.GRP")},
                  label="SLA indicator specifications (KQI/KPI)"))
    s.append(Link("PERFORMANCE_SPECIFICATION_MEASURED_USING", ind,
                  {"PERFORMANCE_INDICATOR_SPECIFICATION_ID": sid("PERF_INDICATOR_SPEC", "v.K"),
                   "PERFORMANCE_SPECIFICATION_ID": sid("PERF_SPEC", "4")},
                  label="SLA performance specification -> indicators"))
    # Contractual thresholds per tier (n = tier * 10 + objective): availability and restore time.
    s.append(Link("PERFORMANCE_THRESHOLD", obj,
                  {"PERFORMANCE_THRESHOLD_ID": sid("PERF_THRESHOLD", "t.TIER_N * 10 + o.K"),
                   "ID": "'OBJ-SLA-' || t.TIER || IFF(o.K = 1, '-DISP', '-REP')",
                   "NAME": "'SLA ' || t.TIER_NAME || IFF(o.K = 1, ' - disponibilidade mensal mínima de ' || TO_VARCHAR(t.TARGET_PCT) || '%', "
                           "' - reposição em ' || t.RESTORE_TARGET_H || ' h')",
                   "DESCRIPTION": "'Objetivo contratual avaliado no fecho de cada mês civil'", "THRESHOLD_TYPE": "'Objetivo contratual'",
                   "VALID_FOR_START_DATE_TIME": tier_since,
                   # the fibre accesses under the tier's SLAs (interactions_links' class criteria, code 289)
                   "MONITORED_CLASS_CRITERIA_ID": f"{W}.SYN_ID(289, 3000000000000 + t.TIER_N)"},
                  label="SLA contractual thresholds"))
    # The rules are explicit comparisons: the conformance region is above the availability objective
    # and below the restore time, over the calendar month, with no grace period (V5: rule definitions).
    s.append(Entity("PERFORMANCE_THRESHOLD_RULE_DEFINITION", obj, sid("PERF_THRESHOLD_RULE", "t.TIER_N * 10 + o.K"),
                    {"THRESHOLD_RULE_CONDITION": "IFF(o.K = 1, 'Disponibilidade mensal < ' || TO_VARCHAR(t.TARGET_PCT) || '%', "
                                                 "'Tempo máximo de reposição > ' || t.RESTORE_TARGET_H || ' h')",
                     "THRESHOLD_RULE_SEVERITY": "'major'", "PERFORMANCE_THRESHOLD_ID": sid("PERF_THRESHOLD", "t.TIER_N * 10 + o.K"),
                     "CONFORMANCE_COMPARATOR_LOWER": "IFF(o.K = 1, '>=', NULL)", "CONFORMANCE_TARGET_LOWER": "IFF(o.K = 1, TO_VARCHAR(t.TARGET_PCT), NULL)",
                     "CONFORMANCE_COMPARATOR_UPPER": "IFF(o.K = 2, '<=', NULL)",
                     "CONFORMANCE_TARGET_UPPER": "IFF(o.K = 2, TO_VARCHAR(t.RESTORE_TARGET_H), NULL)",
                     "CONFORMANCE_PERIOD": "'P1M'", "GRACE_PERIODS": "0"},
                    label="SLA threshold rules (explicit comparisons)"))
    s.append(Link("PERFORMANCE_INDICATOR_SPEC_MEASURED_BY", obj,
                  {"PERFORMANCE_THRESHOLD_ID": sid("PERF_THRESHOLD", "t.TIER_N * 10 + o.K"),
                   "PERFORMANCE_INDICATOR_SPECIFICATION_ID": sid("PERF_INDICATOR_SPEC", "o.PARAM")},
                  label="SLA indicator -> thresholds"))
    # Força maior: the 28 April 2025 blackout and every storm or fire that took SLA customers'
    # service down (L_PERFORMANCE_FM), each its own period.
    fm_src = f"{W}.L_PERFORMANCE_FM f"
    s.append(Link("PERFORMANCE_APPLICABILITY", fm_src,
                  {"PERFORMANCE_APPLICABILITY_ID": sid("PERF_APPLICABILITY", "f.FM_N"),
                   "ID": "'FM-' || TO_VARCHAR(f.FM_FROM, 'YYYY-MM-DD')",
                   "NAME": "'Força maior - ' || f.LABEL",
                   "DESCRIPTION": "IFF(f.EVENT_KEY = 'BLACKOUT_2025_04_28', "
                                  "'Falha geral da rede elétrica: indisponibilidade reportada ao cliente, excluída do SLA e sem crédito', "
                                  "'Fenómeno natural extremo (' || f.LABEL || '): indisponibilidade reportada ao cliente e excluída do SLA')",
                   "UN_APPLICABLE_CODE": "'Não aplicável'",
                   "UN_APPLICABLE_DAYS": "TO_VARCHAR(f.FM_FROM, 'YYYY-MM-DD') || ' a ' || TO_VARCHAR(DATEADD(day, -1, f.FM_TO), 'YYYY-MM-DD')",
                   "UN_APPLICABLE_DURING": "TO_VARCHAR(f.FM_FROM, 'YYYY-MM-DD\"T\"HH24:MI:SS') || '/' || TO_VARCHAR(f.FM_TO, 'YYYY-MM-DD\"T\"HH24:MI:SS')",
                   "VALID_FOR_START_DATE_TIME": "f.FM_FROM", "VALID_FOR_END_DATE_TIME": "f.FM_TO"},
                  label="force majeure periods (blackout, storms, fires)"))
    s.append(Link("PERFORMANCE_THRESHOLD_APPLICABILITY", f"{obj} CROSS JOIN {fm_src}",
                  {"PERFORMANCE_THRESHOLD_APPLICABILITY_ID": sid("PERF_THRESHOLD_APPLICABILITY", "f.FM_N * 100 + t.TIER_N * 10 + o.K"),
                   "VALID_FOR_START_DATE_TIME": "f.FM_FROM", "VALID_FOR_END_DATE_TIME": "f.FM_TO",
                   "PERFORMANCE_THRESHOLD_ID": sid("PERF_THRESHOLD", "t.TIER_N * 10 + o.K"),
                   "PERFORMANCE_APPLICABILITY_ID": sid("PERF_APPLICABILITY", "f.FM_N")},
                  label="thresholds not applicable during force majeure"))
    s.append(Link("PERFORMANCE_INDICATOR_MEASURED_DURING", f"{ind} CROSS JOIN {fm_src}",
                  {"PERFORMANCE_APPLICABILITY_ID": sid("PERF_APPLICABILITY", "f.FM_N"),
                   "PERFORMANCE_INDICATOR_SPECIFICATION_ID": sid("PERF_INDICATOR_SPEC", "v.K")},
                  where="v.K IN (1, 3, 5, 6, 7)", label="imputable indicators -> force majeure exclusion"))
    s.append(Entity("CONSEQUENCE_PERFORMANCE_NOTIFICATION_SPEC", "(SELECT 1 AS N) x", sid("PERF_NOTIFICATION_SPEC", "1"),
                    {"ID": "'AV-SLA'", "NAME": "'Aviso de incumprimento de SLA'",
                     "DESCRIPTION": "'Aviso ao cliente com o incumprimento do mês e o crédito a aplicar'",
                     "VALID_FOR_START_DATE_TIME": SLA_SINCE},
                    label="SLA breach notice specification"))
    s.append(Link("PERFORMANCE_CONSEQUENCE", obj,
                  {"PERFORMANCE_CONSEQUENCE_ID": sid("PERF_CONSEQUENCE", "t.TIER_N * 10 + o.K"),
                   "ID": "'CRED-SLA-' || t.TIER || IFF(o.K = 1, '-DISP', '-REP')",
                   "NAME": "IFF(o.K = 1, 'Crédito por disponibilidade abaixo do objetivo', 'Crédito por reposição fora do prazo')",
                   "DESCRIPTION": "'SLA ' || t.TIER_NAME", "PRESCRIBED_ACTION": f"'Crédito de {CREDIT_RULE}'",
                   "VALID_FOR_START_DATE_TIME": tier_since,
                   "CONSEQUENCE_PERFORMANCE_NOTIFICATION_SPEC_ID": sid("PERF_NOTIFICATION_SPEC", "1")},
                  label="SLA credit consequences"))
    # The negotiated SLAs' own thresholds, rules and credits, evaluated like the tier's.
    s.append(Link("PERFORMANCE_THRESHOLD", nobj,
                  {"PERFORMANCE_THRESHOLD_ID": nk("PERF_THRESHOLD", "o.K"),
                   "ID": "'OBJ-SLA-N' || n.SLA_N || IFF(o.K = 1, '-DISP', '-REP')",
                   "NAME": f"{n_name} || IFF(o.K = 1, ' - disponibilidade mensal mínima de ' || TO_VARCHAR(n.TARGET_PCT) || '%', "
                           "' - reposição em ' || n.RESTORE_TARGET_H || ' h')",
                   "DESCRIPTION": "'Objetivo contratual negociado, avaliado no fecho de cada mês civil'", "THRESHOLD_TYPE": "'Objetivo contratual'",
                   "VALID_FOR_START_DATE_TIME": n_since, "VALID_FOR_END_DATE_TIME": n_until,
                   "MONITORED_CLASS_CRITERIA_ID": f"{W}.SYN_ID(289, 3000000000000 + n.TIER_N)"},
                  label="negotiated SLA contractual thresholds"))
    s.append(Entity("PERFORMANCE_THRESHOLD_RULE_DEFINITION", nobj, nk("PERF_THRESHOLD_RULE", "o.K"),
                    {"THRESHOLD_RULE_CONDITION": "IFF(o.K = 1, 'Disponibilidade mensal < ' || TO_VARCHAR(n.TARGET_PCT) || '%', "
                                                 "'Tempo máximo de reposição > ' || n.RESTORE_TARGET_H || ' h')",
                     "THRESHOLD_RULE_SEVERITY": "'major'", "PERFORMANCE_THRESHOLD_ID": nk("PERF_THRESHOLD", "o.K"),
                     "CONFORMANCE_COMPARATOR_LOWER": "IFF(o.K = 1, '>=', NULL)", "CONFORMANCE_TARGET_LOWER": "IFF(o.K = 1, TO_VARCHAR(n.TARGET_PCT), NULL)",
                     "CONFORMANCE_COMPARATOR_UPPER": "IFF(o.K = 2, '<=', NULL)",
                     "CONFORMANCE_TARGET_UPPER": "IFF(o.K = 2, TO_VARCHAR(n.RESTORE_TARGET_H), NULL)",
                     "CONFORMANCE_PERIOD": "'P1M'", "GRACE_PERIODS": "0"},
                    label="negotiated SLA threshold rules"))
    s.append(Link("PERFORMANCE_INDICATOR_SPEC_MEASURED_BY", nobj,
                  {"PERFORMANCE_THRESHOLD_ID": nk("PERF_THRESHOLD", "o.K"),
                   "PERFORMANCE_INDICATOR_SPECIFICATION_ID": sid("PERF_INDICATOR_SPEC", "o.PARAM")},
                  label="SLA indicator -> negotiated thresholds"))
    # Força maior periods while the negotiated SLA was in force (FM_N stays below 100).
    s.append(Link("PERFORMANCE_THRESHOLD_APPLICABILITY",
                  f"{nobj} JOIN {fm_src} ON f.FM_TO > n.START_DATE::TIMESTAMP_NTZ AND (n.ENDED_ON IS NULL OR f.FM_FROM <= n.ENDED_ON::TIMESTAMP_NTZ)",
                  {"PERFORMANCE_THRESHOLD_APPLICABILITY_ID": sid("PERF_THRESHOLD_APPLICABILITY", f"{NEG} + (n.SLA_N * 100 + f.FM_N) * 10 + o.K"),
                   "VALID_FOR_START_DATE_TIME": "f.FM_FROM", "VALID_FOR_END_DATE_TIME": "f.FM_TO",
                   "PERFORMANCE_THRESHOLD_ID": nk("PERF_THRESHOLD", "o.K"),
                   "PERFORMANCE_APPLICABILITY_ID": sid("PERF_APPLICABILITY", "f.FM_N")},
                  label="negotiated thresholds not applicable during force majeure"))
    s.append(Link("PERFORMANCE_CONSEQUENCE", nobj,
                  {"PERFORMANCE_CONSEQUENCE_ID": nk("PERF_CONSEQUENCE", "o.K"),
                   "ID": "'CRED-SLA-N' || n.SLA_N || IFF(o.K = 1, '-DISP', '-REP')",
                   "NAME": "IFF(o.K = 1, 'Crédito por disponibilidade abaixo do objetivo', 'Crédito por reposição fora do prazo')",
                   "DESCRIPTION": n_name, "PRESCRIBED_ACTION": "'Crédito de ' || n.CREDIT_RULE_TXT",
                   "VALID_FOR_START_DATE_TIME": n_since, "VALID_FOR_END_DATE_TIME": n_until,
                   "CONSEQUENCE_PERFORMANCE_NOTIFICATION_SPEC_ID": sid("PERF_NOTIFICATION_SPEC", "1")},
                  label="negotiated SLA credit consequences"))
    s.append(Link("PERFORMANCE_THRESHOLD_RULE_RESULTS_IN", nobj,
                  {"PERFORMANCE_CONSEQUENCE_ID": nk("PERF_CONSEQUENCE", "o.K"), "PERFORMANCE_RULE_ID": nk("PERF_THRESHOLD_RULE", "o.K")},
                  label="negotiated threshold rule -> its credit"))

    # --- SLAs of business customers: agreement, item (the fibre access it covers), clauses ----------
    slas = f"{W}.L_PERFORMANCE_SLA s"
    doc = "'SLA-' || YEAR(s.START_DATE) || '-' || LPAD(s.SLA_N::VARCHAR, 8, '0')"
    s.append(Entity(
        "CUSTOMER_SERVICE_LEVEL_AGREEMENT", slas, sid("SLA", "s.SLA_N"),
        {"LEGALY_BINDING_AGREEMENT_SPECIFICATION_ID": sid("SLA_AGREEMENT_SPEC", "s.TIER_N"),
         "AGREEMENT_SPECIFICATION_ID": sid("SLA_AGREEMENT_SPEC", "s.TIER_N"),
         "ENTITY_SPECIFICATION_ID": sid("SLA_AGREEMENT_SPEC", "s.TIER_N"),
         "DOCUMENT_NUMBER": doc, "AGREEMENT.STATUS": "IFF(s.ENDED_ON IS NULL, 'Em vigor', 'Cessado')",
         "AGREEMENT.TYPE": "'Acordo de nível de serviço'",
         "STATEMENT_OF_INTENT": "'SLA ' || s.TIER_NAME || ': disponibilidade mensal mínima de ' || TO_VARCHAR(s.TARGET_PCT) "
                                "|| '% e reposição em ' || s.RESTORE_TARGET_H || ' h do acesso de fibra (' || s.OFFER_NAME || ')'"
                                "|| IFF(s.IS_NEGOTIATED, ', em condições negociadas', '')",
         "AGREEMENT.VALID_FOR_START_DATE_TIME": "s.START_DATE::TIMESTAMP_NTZ",
         "AGREEMENT.VALID_FOR_END_DATE_TIME": "s.ENDED_ON::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.ID": "'SLA-' || s.SLA_N", "BUSINESS_INTERACTION.START_DATE": "s.START_DATE::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.END_DATE": "s.ENDED_ON::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.STATUS": "IFF(s.ENDED_ON IS NULL, 'Ativo', 'Concluído')",
         "BUSINESS_INTERACTION.DESCRIPTION": "'Acordo de nível de serviço ' || s.TIER_NAME || ' medido na ' || s.OLT_CODE",
         "ROOT_ENTITY.ID": doc, "ROOT_ENTITY.NAME": "'SLA ' || s.TIER_NAME || ' - ' || COALESCE(s.LEGAL_NAME, 'cliente ' || s.CUST_N)",
         "ROOT_ENTITY.DESCRIPTION": "'Anexo ao contrato de prestação de serviços - ' || s.OFFER_NAME"},
        label="customer service level agreements (Ouro, Prata)"))
    s.append(Entity(
        "SERVICE_LEVEL_AGREEMENT_ITEM", slas, sid("SLA_ITEM", "s.SLA_N"),
        {"AGREEMENT_ID": sid("SLA", "s.SLA_N"), "AGREEMENT_ITEM.PRODUCT_ID": sid("PRODUCT", "s.LINE_SEQ"),
         "AGREEMENT_ITEM_SPECIFICATION_ID": sid("SLA_ITEM_SPEC", "1"), "ENTITY_SPECIFICATION_ID": sid("SLA_ITEM_SPEC", "1"),
         "ACTION": "'Adesão'", "QUANTITY": "'1'", "BUSINESS_INTERACTION_ID": sid("SLA", "s.SLA_N"),
         "BUSINESS_INTERACTION_ITEM.PRODUCT_ID": sid("PRODUCT", "s.LINE_SEQ"),
         "PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", "s.COMP_N"), "PRODUCT_OFFERING_ID": sid("OFFER_SPEC", "s.OFFER_N"),
         "SERVICE_SPECIFICATION_ID": sid("CFS_SPEC", "s.CFS_SPEC_N"), "SERVICE_ID": sid("CFS", "s.LINE_SEQ"),
         "ROOT_ENTITY.NAME": "'Nível de serviço ' || s.TIER_NAME || ' - ' || s.COMP_NAME"},
        label="SLA items (the customer's fibre access product and service)"))
    s.append(Link("AGREEMENT_INVOLVES", slas,
                  {"AGREEMENT_ID": sid("SLA", "s.SLA_N"), "AGREEMENT_ROLE_ID": sid("AGREEMENT_ROLE", "s.CUST_N")},
                  label="SLA -> contract holder"))
    s.append(Link("SERV_LEVEL_AGREEMENT_ITEM_QUALITY_MEASURED_USING", slas,
                  {"SERVICE_LEVEL_SPECIFICATION_ID": sid("SLA_SPEC", "s.SLS_N"), "SERVICE_LEVEL_AGREEMENT_ITEM_ID": sid("SLA_ITEM", "s.SLA_N")},
                  label="SLA item -> service level specification (the tier's template or its negotiated one)"))
    clauses = f"{slas} CROSS JOIN {terms}"
    s.append(Entity(
        "AGREEMENT_TERM_OR_CONDITION", clauses, sid("SLA_TERM", "s.SLA_N * 10 + v.K"),
        {"NUMBER": "v.K::VARCHAR", "AGREEMENT_TERM_OR_CONDITION.DESCRIPTION": TERM_TEXT,
         "VALID_FOR_START_DATE_TIME": "s.START_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "s.ENDED_ON::TIMESTAMP_NTZ",
         "AGREEMENT_ID": sid("SLA", "s.SLA_N"), "AGREEMENT_TERM_OR_CONDITION_SPECIFICATION_ID": sid("SLA_TERM_SPEC", "v.K"),
         "ENTITY_SPECIFICATION_ID": sid("SLA_TERM_SPEC", "v.K"), "ROOT_ENTITY.ID": "'SLA-' || s.SLA_N || '-C' || v.K",
         "ROOT_ENTITY.NAME": "v.NAME"},
        label="SLA clauses"))
    s.append(Link("AGREEMENT_ITEM_GOVERNED_BY", clauses,
                  {"AGREEMENT_ITEM_ID": sid("SLA_ITEM", "s.SLA_N"), "AGREEMENT_TERM_OR_CONDITION_ID": sid("SLA_TERM", "s.SLA_N * 10 + v.K")},
                  label="SLA item -> clauses"))

    # --- monthly SLA performance: one PERFORMANCE per SLA-month with its KQI/KPI values -------------
    perf = f"{W}.L_PERFORMANCE_SLA_MONTH p"
    pid = sid("PERFORMANCE", "p.PERF_N")
    # Each SLA month measures the fibre service its SLA item names (V5: a service performance).
    s.append(Entity("SERVICE_PERFORMANCE", f"{perf} JOIN {W}.L_PERFORMANCE_SLA sl ON sl.SLA_N = p.SLA_N", pid,
                    {"INTERVAL_TIME": "p.MONTH_START::TIMESTAMP_NTZ", "PARTY_ROLE_ID": sid("CUSTOMER", "p.CUST_N"),
                     "SERVICE_ID": sid("CFS", "sl.LINE_SEQ")},
                    label="monthly SLA performance of the fibre service (the last month is provisional)"))
    s.append(Link("PERFORMANCE_SPECIFICATION_DEFINES", perf,
                  {"PERFORMANCE_ID": pid, "PERFORMANCE_SPECIFICATION_ID": sid("PERF_SPEC", "4")},
                  label="performance -> specification"))
    s.append(Link("PERFORMANCE_MEASURED_DURING", perf,
                  {"PERFORMANCE_SPECIFICATION_INTERVAL_ID": sid("PERF_INTERVAL", "3"), "PERFORMANCE_ID": pid},
                  label="performance -> monthly interval"))
    s.append(Link("RESOURCE_PERFORMANCE_MEASURED_BY", perf,
                  {"PERFORMANCE2_ID": pid, "RESOURCE_ID": sid("OLT_EQUIPMENT", "p.OLT_N")},
                  label="performance -> access OLT it is measured on"))
    indicators = f"{perf},\n{measure_rows(SLA_VALUES)}"
    ind_id = sid("PERF_INDICATOR", "p.PERF_N * 10 + x.VALUE:k::INT")
    group_of = "CASE x.VALUE:k::INT " + " ".join(f"WHEN {i[0]} THEN {i[7]}" for i in SLA_INDICATORS) + " END"
    s.append(Link("PERFORMANCE_INDICATOR", indicators,
                  {"PERFORMANCE_INDICATOR_ID": ind_id, "VALUE": "x.VALUE:v::VARCHAR", "PERFORMANCE_ID": pid,
                   "GROUP_ID": sid("PERF_INDICATOR_GROUP", group_of)},
                  where="x.VALUE:v IS NOT NULL", label="monthly SLA indicator values"))
    s.append(Link("PERFORMANCE_INDICATOR_SPEC_DEFINES", indicators,
                  {"PERFORMANCE_INDICATOR_ID": ind_id, "PERFORMANCE_INDICATOR_SPECIFICATION_ID": sid("PERF_INDICATOR_SPEC", "x.VALUE:k::INT")},
                  where="x.VALUE:v IS NOT NULL", label="indicator value -> specification"))
    checked = f"{perf} CROSS JOIN (SELECT 1 AS K, 1 AS IND UNION ALL SELECT 2, 7) o"
    s.append(Link("PERFORMANCE_INDICATOR_MEASURED_USING", checked,
                  {"PERFORMANCE_INDICATOR_ID": sid("PERF_INDICATOR", "p.PERF_N * 10 + o.IND"),
                   "PERFORMANCE_THRESHOLD_ID": sid("PERF_THRESHOLD", "p.THR_BASE + o.K")},
                  label="availability and restore indicators -> contractual thresholds (the tier's or the negotiated ones)"))
    s.append(Link("PERFORMANCE_INDICATOR_RESULTS_IN", checked,
                  {"PERFORMANCE_CONSEQUENCE_ID": sid("PERF_CONSEQUENCE", "p.THR_BASE + o.K"),
                   "PERFORMANCE_INDICATOR_ID": sid("PERF_INDICATOR", "p.PERF_N * 10 + o.IND")},
                  where="NOT p.IS_PARTIAL AND IFF(o.K = 1, p.AVAILABILITY_BREACH, p.RESTORE_BREACH)",
                  label="breached indicators -> credits (força maior already excluded)"))

    # --- notices to the customer: breaches with their credit, and April 2025 força maior ------------
    breach = "NOT p.IS_PARTIAL AND p.CREDIT_PCT > 0 AND p.NOTICE_DATE IS NOT NULL"
    fm = "p.FM_DOWN_MIN > 0 AND p.NOTICE_DATE IS NOT NULL"
    sent = "DATEADD(hour, 10, p.NOTICE_DATE::TIMESTAMP_NTZ)"
    month = "TO_VARCHAR(p.MONTH_START, 'MM/YYYY')"
    s.append(Entity(
        "CONSEQUENCE_PERFORMANCE_NOTIFICATION", perf, sid("PERF_NOTIFICATION", "p.PERF_N"),
        {"PERFORMANCE_CONSEQUENCE_ID": sid("PERF_CONSEQUENCE", "p.THR_BASE + IFF(p.AVAILABILITY_BREACH, 1, 2)"),
         "PERFORMANCE_INDICATOR_ID": sid("PERF_INDICATOR", "p.PERF_N * 10 + IFF(p.AVAILABILITY_BREACH, 1, 7)"),
         "ID": "'AV-SLA-' || TO_VARCHAR(p.MONTH_START, 'YYYYMM') || '-' || p.SLA_N",
         "START_DATE": sent, "END_DATE": sent, "STATUS": "'Enviada'",
         "DESCRIPTION": f"'Incumprimento do SLA ' || p.TIER_NAME || ' em ' || {month} || ': disponibilidade ' "
                        "|| TO_VARCHAR(p.AVAILABILITY_PCT, 'FM990.000') || '% (objetivo ' || TO_VARCHAR(p.TARGET_PCT) || '%)' "
                        "|| IFF(p.RESTORE_BREACH, ', reposição em ' || TO_VARCHAR(p.MAX_RESTORE_H, 'FM990.0') || ' h (objetivo ' "
                        "|| p.RESTORE_TARGET_H || ' h)', '') || '. Crédito de ' || ROUND(100 * p.CREDIT_PCT) || '% da mensalidade' "
                        "|| COALESCE(' (' || TO_VARCHAR(p.CREDIT_EUR, 'FM9990.00') || ' EUR)', '') || ' na fatura do período ' "
                        "|| TO_VARCHAR(DATEADD(month, 1, p.MONTH_START), 'MM/YYYY') || '.'"},
        where=breach, label="SLA breach notices (credit on the next bill)"))
    s.append(Link("PERFORMANCE_NOTIFICATION_BASED_UPON", perf,
                  {"CONSEQUENCE_PERFORMANCE_NOTIFICATION_SPEC_ID": sid("PERF_NOTIFICATION_SPEC", "1"),
                   "CONSEQUENCE_PERFORMANCE_NOTIFICATION_ID": sid("PERF_NOTIFICATION", "p.PERF_N")},
                  where=breach, label="breach notice -> specification"))
    s.append(Entity(
        "PERFORMANCE_NOTIFICATION", perf, sid("PERF_NOTIFICATION", "1000000000000 + p.PERF_N"),
        {"PERFORMANCE_INDICATOR_ID": sid("PERF_INDICATOR", "p.PERF_N * 10 + 4"),
         "ID": "'FM-SLA-' || TO_VARCHAR(p.MONTH_START, 'YYYYMM') || '-' || p.SLA_N",
         "START_DATE": sent, "END_DATE": sent, "STATUS": "'Enviada'",
         "DESCRIPTION": f"'Força maior no SLA ' || p.TIER_NAME || ' de ' || {month} || ': ' || COALESCE(p.FM_LABEL, 'evento externo') || ' causou ' "
                        "|| p.FM_DOWN_MIN || ' min de indisponibilidade, excluídos do cálculo (disponibilidade com força maior ' "
                        "|| TO_VARCHAR(p.RAW_AVAILABILITY_PCT, 'FM990.000') || '%, sem força maior ' "
                        "|| TO_VARCHAR(p.AVAILABILITY_PCT, 'FM990.000') || '%). Sem direito a crédito por este motivo.'"},
        where=fm, label="force majeure notices (event minutes excluded from the SLA)"))
    for n, cond, what in (("p.PERF_N", breach, "breach notice"), ("1000000000000 + p.PERF_N", fm, "force majeure notice")):
        s.append(Entity(
            "PARTY_INTERACTION_ROLE", perf, sid("PERF_NOTIFICATION_ROLE", n),
            {"BUSINESS_INTERACTION_ROLE.NAME": "'Destinatário'", "BUSINESS_INTERACTION_ID": sid("PERF_NOTIFICATION", n),
             "PARTY_ID": f"IFF(p.IS_ORGANIZATION, {sid('ORG', 'p.CUST_N')}, {sid('PERSON', 'p.CUST_N')})",
             "PARTY_ROLE_ID": sid("CUSTOMER", "p.CUST_N")},
            where=cond, label=f"SLA {what} -> customer"))
    return s
