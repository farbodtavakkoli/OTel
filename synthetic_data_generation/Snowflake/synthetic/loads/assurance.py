"""Assurance: network alarms (X.733), site outages as service problems,
trouble tickets and customer-reported problems, and the links between them."""
from __future__ import annotations

from sidload import Entity, Link

from .ids import W, sid

# Alarms with the element that raised them: a cell or its site, an OLT at its central office
# (software works, 02_world_97) or the site's backhaul link (its upgrade nights, 02_world_69).
ALARMS = f"""(SELECT a.*, s.SITE_CODE, lb.LABEL AS EVENT_LABEL, o.OLT_CODE,
        IFF(a.ORIGIN = 'PLANNED' AND a.SPECIFIC_PROBLEM LIKE 'Trabalho programado: Ampliação do backhaul%', bh.LINK_N, NULL) AS BH_LINK_N
 FROM {W}.W_ALARM a JOIN {W}.W_SITE s ON s.SITE_N = a.SITE_N
 LEFT JOIN {W}.W_OLT o ON o.OLT_N = a.OLT_N
 LEFT JOIN {W}.W_BACKHAUL bh ON bh.SITE_N = a.SITE_N
 LEFT JOIN {W}.W_EVENT_LABEL lb ON lb.EVENT_KEY = a.EVENT_KEY) a"""
# A site outage's lines served are the mobile lines homed on the site with service while it was down,
# the services network_links.py links to the problem (data release V5; V4 counted every line ever
# homed there, of every kind).
OUTAGES = f"""(SELECT o.*, s.SITE_CODE, s.MUNICIPALITY, COALESCE(ls.N, 0) AS LINES_SERVED, lb.LABEL AS EVENT_LABEL
 FROM {W}.W_SITE_OUTAGE o
 JOIN {W}.W_SITE s ON s.SITE_N = o.SITE_N
 LEFT JOIN (SELECT o2.OUTAGE_N, COUNT(*) AS N FROM {W}.W_SITE_OUTAGE o2
            JOIN {W}.W_LINE_SITE ls ON ls.SITE_N = o2.SITE_N AND ls.LINE_TYPE = 'MOBILE'
            JOIN {W}.W_LINE l ON l.LINE_N = ls.LINE_N
            WHERE l.START_DATE <= o2.DOWN_TO::DATE AND COALESCE(l.END_DATE, '9999-12-31') > o2.DOWN_FROM::DATE
            GROUP BY 1) ls ON ls.OUTAGE_N = o.OUTAGE_N
 LEFT JOIN {W}.W_EVENT_LABEL lb ON lb.EVENT_KEY = o.EVENT_KEY) o"""
# Fixed plant cut by a storm or fire: one network service problem per event and area, from the
# first cut to the last access back (numbered after the site outages). The area is the OLT
# for fibre (the cables cut on its plant, 02_world_52) and the municipality for ADSL, which
# runs on MEO's rented copper.
FIXED_PROBLEMS = f"""(SELECT x.*, DENSE_RANK() OVER (ORDER BY x.EVENT_KEY, x.AREA_KIND, x.AREA_N) AS FP_N FROM (
  SELECT f.EVENT_KEY, lb.LABEL AS EVENT_LABEL, IFF(ls.OLT_N IS NULL, 'COBRE', 'FIBRA') AS AREA_KIND,
         COALESCE(ls.OLT_N, ls.DICOFRE::NUMBER) AS AREA_N, ANY_VALUE(olt.OLT_CODE) AS OLT_CODE, ANY_VALUE(m.MUNICIPALITY) AS MUNICIPALITY,
         MIN(f.DOWN_FROM) AS DOWN_FROM, MAX(f.DOWN_TO) AS DOWN_TO, COUNT(*) AS ACCESSES, COUNT(DISTINCT f.CABLE_N) AS CABLES,
         COUNT(DISTINCT IFF(c.KIND = 'FEEDER', f.CABLE_N, NULL)) AS FEEDERS
  FROM {W}.W_FIXED_OUTAGE f
  JOIN {W}.W_LINE_SITE ls ON ls.LINE_N = f.LINE_N
  JOIN {W}.W_MUNI m ON m.DICOFRE = ls.DICOFRE
  LEFT JOIN {W}.W_OLT olt ON olt.OLT_N = ls.OLT_N
  LEFT JOIN {W}.W_CABLE c ON c.CABLE_N = f.CABLE_N
  LEFT JOIN {W}.W_EVENT_LABEL lb ON lb.EVENT_KEY = f.EVENT_KEY
  GROUP BY 1, 2, 3, 4) x) fp"""
FP_BASE = "1000000000"  # SERVICE_PROBLEM numbers above every site outage
TICKETS = f"""(SELECT t.*, IFF(c.IS_ORGANIZATION, {sid("ORG", "t.CUST_N")}, {sid("PERSON", "t.CUST_N")}) AS PARTY_SID,
        CASE WHEN t.REASON = 'Avaria técnica' THEN 1 WHEN t.REASON = 'Cobertura de rede' THEN 2
             WHEN t.REASON = 'Falha de serviço (apagão)' THEN 3 WHEN t.REASON = 'Equipamento' THEN 4
             WHEN t.REASON = 'Fraude: SIM swap' THEN 5 WHEN t.REASON = 'Fraude: tráfego IRSF' THEN 6
             WHEN t.REASON = 'Falha de serviço (intempérie)' THEN 8 WHEN t.REASON = 'Falha de serviço (incêndio)' THEN 9 ELSE 7 END AS PROBLEM_K,
        t.REASON LIKE 'Fraude%' AS IS_FRAUD, lb.LABEL AS EVENT_LABEL
 FROM {W}.W_TICKET t JOIN {W}.W_CUSTOMER c ON c.CUST_N = t.CUST_N
 LEFT JOIN {W}.W_EVENT_LABEL lb ON lb.EVENT_KEY = t.EVENT_KEY) t"""


def specs() -> list:
    s: list = []
    s.append(Link(
        "RESOURCE_ALARM", ALARMS,
        {"RESOURCE_ALARM_ID": sid("ALARM", "a.ALARM_N"),
         "ALARM_ID": "'ALM-' || TO_VARCHAR(a.RAISED, 'YYYYMMDD') || '-' || a.ALARM_N",
         "ALARM_TYPE": "a.ALARM_TYPE", "PERCEIVED_SEVERITY": "a.SEVERITY", "PROBABLE_CAUSE": "a.PROBABLE_CAUSE",
         "SPECIFIC_PROBLEM": "a.SPECIFIC_PROBLEM",
         "ALARM_RAISED_TIME": "a.RAISED", "ALARM_REPORTING_TIME": "DATEADD(second, 2 + MOD(a.ALARM_N, 20), a.RAISED)",
         "ALARM_CHANGED_TIME": "a.CLEARED", "ALARM_CLEARED_TIME": "a.CLEARED",
         "ACK_STATE": "IFF(a.SEVERITY IN ('critical', 'major'), 'acknowledged', 'unacknowledged')",
         "ACK_TIME": "IFF(a.SEVERITY IN ('critical', 'major'), DATEADD(minute, 3 + MOD(a.ALARM_N, 25), a.RAISED), NULL)",
         "ACK_USER_ID": "IFF(a.SEVERITY IN ('critical', 'major'), 'noc.operador' || LPAD(MOD(a.ALARM_N, 24)::VARCHAR, 2, '0'), NULL)",
         "ACK_SYSTEM_ID": "'NOC-FM'", "CLEAR_SYSTEM_ID": "'NOC-FM'",
         "SERVICE_AFFECTING": "IFF(a.SERVICE_AFFECTING, 'Sim', 'Não')",
         "PLANNED_OUTAGE_INDICATION": "IFF(a.IS_PLANNED, 'Sim', 'Não')",
         "MANAGED_OBJECT_CLASS": "CASE WHEN a.OLT_N IS NOT NULL THEN 'OLT' WHEN a.BH_LINK_N IS NOT NULL THEN 'TransportLink' "
                                 "WHEN a.PROBABLE_CAUSE = 'powerProblem' THEN 'PowerSystem' WHEN a.ALARM_TYPE = 'environmentalAlarm' "
                                 "THEN 'Cabinet' WHEN a.CELL_N IS NOT NULL AND MOD(FLOOR(a.CELL_N / 10), 10) IN (1, 2) THEN 'NRCellDU' "
                                 "ELSE 'EUtranCellFDD' END",
         "SYSTEMD_N": "IFF(a.OLT_N IS NOT NULL, 'SubNetwork=SnowTelco-FTTH,ManagedElement=' || a.OLT_CODE, 'SubNetwork=SnowTelco,MeContext=' || a.SITE_CODE)",
         # Alarms a real event caused name it (blackout, storm or fire, REF_EVENT).
         "ADDITIONAL_TEXT": "CASE WHEN a.ORIGIN = 'BLACKOUT' THEN 'Apagão ibérico de 28/04/2025 - falha da rede elétrica nacional' "
                            "WHEN a.ORIGIN = 'STORM' THEN INITCAP(LEFT(a.EVENT_LABEL, 1)) || SUBSTR(a.EVENT_LABEL, 2) || ' - danos de vento e chuva na rede' "
                            "WHEN a.ORIGIN = 'WILDFIRE' THEN INITCAP(LEFT(a.EVENT_LABEL, 1)) || SUBSTR(a.EVENT_LABEL, 2) || ' - fogo na área do site' "
                            "WHEN a.IS_PLANNED THEN 'Interrupção programada na janela de manutenção (00h00-06h00); excluída da disponibilidade e dos SLA' END",
         "POTENTIAL_ROOT_CAUSE_INDICATION": "a.EVENT_KEY IS NOT NULL AND a.PROBABLE_CAUSE = 'powerProblem' AND NOT a.SERVICE_AFFECTING",
         # X.733 extras: the NOC's standard repair action per cause; during the blackout power
         # alarms grew worse as batteries ran down; batteries were the backup that kept a site
         # up; critical alarms open over 2 h escalate (level 1), blackout ones to level 2.
         "PROPOSED_REPAIR_ACTIONS": "CASE WHEN a.IS_PLANNED THEN 'Nenhuma: trabalho programado em curso; confirmar o restabelecimento no fim da janela' "
                                    "ELSE CASE a.PROBABLE_CAUSE "
                                    "WHEN 'powerProblem' THEN 'Verificar alimentação AC e baterias; enviar gerador se a falha se prolongar' "
                                    "WHEN 'lossOfSignal' THEN 'Verificar a transmissão (fibra ou feixe hertziano) até ao site' "
                                    "WHEN 'antennaFailure' THEN 'Verificar VSWR e cablagem da antena; deslocar equipa ao site' "
                                    "WHEN 'equipmentMalfunction' THEN 'Reiniciar a unidade remotamente; substituir a carta se persistir' "
                                    "WHEN 'softwareError' THEN 'Reiniciar o processo; abrir pedido ao fornecedor se repetir' "
                                    "WHEN 'temperatureUnacceptable' THEN 'Verificar ar condicionado e ventilação do armário' "
                                    "WHEN 'timingProblem' THEN 'Verificar a referência de sincronismo (GNSS ou PTP) do nó' "
                                    "WHEN 'unavailable' THEN 'Verificar o estado da célula e do nó; reinício remoto' "
                                    "ELSE 'Analisar interferência e indicadores da célula' END END",
         "TREND_INDICATION": "IFF(a.EVENT_KEY IS NOT NULL AND a.PROBABLE_CAUSE = 'powerProblem', 'moreSevere', 'noChange')",
         "BACKED_UP_STATUS": "a.PROBABLE_CAUSE = 'powerProblem' AND NOT a.SERVICE_AFFECTING",
         "ALARM_ESCALATION": "CASE WHEN a.EVENT_KEY IS NOT NULL THEN 2 WHEN a.SEVERITY = 'critical' AND DATEDIFF(minute, a.RAISED, a.CLEARED) > 120 THEN 1 ELSE 0 END",
         "CLEAR_USER_ID": "IFF(a.SEVERITY IN ('critical', 'major') AND MOD(a.ALARM_N, 3) = 0, 'noc.operador' || LPAD(MOD(a.ALARM_N * 7, 24)::VARCHAR, 2, '0'), NULL)",
         "ALARM_DETECTOR_ID": f"CASE WHEN a.OLT_N IS NOT NULL THEN {sid('OLT_EQUIPMENT', 'a.OLT_N')} "
                              f"WHEN a.BH_LINK_N IS NOT NULL THEN {sid('PHYS_LINK', 'a.BH_LINK_N')} "
                              f"ELSE {sid('CELL_EQUIPMENT', 'COALESCE(a.CELL_N, a.SITE_N * 100)')} END"},
        label="network alarms"))
    s.append(Entity(
        "SERVICE_PROBLEM", OUTAGES, sid("SERVICE_PROBLEM", "o.OUTAGE_N"),
        {"AFFECTED_SERVICE_NUMBER": "ROUND(o.LINES_SERVED / <% scale %>)",
         "PROBLEM_IDENTIFIER": "'SP-' || TO_VARCHAR(o.DOWN_FROM, 'YYYYMMDD') || '-' || o.OUTAGE_N",
         "CATEGORY": "'Indisponibilidade de site'",
         "PROBLEM.DESCRIPTION": "'Site ' || o.SITE_CODE || ' (' || o.MUNICIPALITY || ') sem serviço durante ' || ROUND(o.HOURS_DOWN, 1) || ' h'",
         "REASON": "CASE WHEN o.ORIGIN = 'BLACKOUT' THEN 'Falha de energia (apagão ibérico) e esgotamento das baterias' "
                   "WHEN o.ORIGIN IN ('STORM', 'WILDFIRE') THEN 'Danos na rede (energia, transmissão ou antenas): ' || o.EVENT_LABEL "
                   "ELSE 'Avaria de equipamento ou transmissão' END",
         "TIME_RAISED": "o.DOWN_FROM", "TIME_CHANGED": "o.DOWN_TO",
         "PRIORITY": "IFF(o.EVENT_KEY IS NOT NULL, 1, 2)", "PROBLEM_ESCALATION": "IFF(o.EVENT_KEY IS NOT NULL, 3, 1)",
         "ACTIVITY_STATUS": "'Resolvido'", "CLEAR_STATUS": "'Limpo'", "ACK_STATUS": "'Reconhecido'",
         "ORIGINATING_SYSTEM": "'NOC - gestão de falhas'", "RESPONSIBLE_PARTY": "'NOC SnowTelco'",
         "IMPACT_PATTERNS": "'Sem serviço de voz e dados na área do site'", "FIRST_ALERT": "'Alarme de rede'"},
        label="site outages (service problems)"))
    s.append(Link(
        "SERVICE_PROBLEM_HAS_UNDERLYING_ALARMS",
        f"{W}.W_SITE_OUTAGE o JOIN {W}.W_ALARM a ON a.SITE_N = o.SITE_N AND a.ORIGIN = o.ORIGIN "
        "AND EQUAL_NULL(a.EVENT_KEY, o.EVENT_KEY) "
        "AND a.RAISED <= o.DOWN_TO AND a.CLEARED >= o.DOWN_FROM AND (a.SERVICE_AFFECTING OR a.EVENT_KEY IS NOT NULL)",
        {"UNDERLYING_ALARMS_ID": sid("ALARM", "a.ALARM_N"), "PROBLEM_ID": sid("SERVICE_PROBLEM", "o.OUTAGE_N")},
        label="service problem -> alarms"))

    s.append(Entity(
        "TROUBLE_TICKET", TICKETS, sid("TICKET", "t.TICKET_N"),
        {"TROUBLE_TICKET.NAME": "t.REASON",
         "TROUBLE_TICKET.DESCRIPTION": "'Reportado pelo cliente: ' || t.REASON || COALESCE(' - ' || t.EVENT_LABEL || IFF(t.IMPACT_KIND = 'FIXED', "
                                       "', acesso fixo cortado', ', site móvel sem serviço'), '')",
         "SEVERITY": "t.SEVERITY",
         "TICKET_TYPE": "CASE WHEN t.IS_FRAUD THEN 'Fraude' WHEN t.REASON = 'Equipamento' THEN 'Equipamento' ELSE 'Avaria' END",
         "TROUBLE_DETECTION_DATE": "t.OPENED_TS", "SERVICE_RESTORED_DATE": "t.RESOLVED_TS",
         "TROUBLE_TICKET_STATE": "IFF(t.RESOLVED_TS IS NULL, 'Em curso', 'Fechado')",
         "TROUBLE_STATE": "IFF(t.RESOLVED_TS IS NULL, 2, 4)",
         "BUSINESS_INTERACTION.ID": "'TT-' || TO_VARCHAR(t.OPENED_TS, 'YYYYMMDD') || '-' || t.TICKET_N",
         "START_DATE": "t.OPENED_TS", "END_DATE": "t.RESOLVED_TS",
         "BUSINESS_INTERACTION.STATUS": "IFF(t.RESOLVED_TS IS NULL, 'Aberto', 'Fechado')",
         "BUSINESS_INTERACTION.DESCRIPTION": "t.REASON",
         "BUSINESS_INTERACTION_TYPE_ID": f"IFF(t.IS_FRAUD, NULL, {sid('BI_TYPE', '1')})"},
        label="trouble tickets"))
    s.append(Entity(
        "CUSTOMER_PROBLEM", TICKETS, sid("CUSTOMER_PROBLEM", "t.TICKET_N"),
        {"CUSTOMER_PROBLEM.SEVERITY": "t.SEVERITY", "CUSTOMER_PROBLEM_DESCRIPTION_ID": sid("KNOWN_PROBLEM", "t.PROBLEM_K"),
         "BUSINESS_INTERACTION.ID": "'RC-' || t.TICKET_N", "START_DATE": "t.OPENED_TS", "END_DATE": "t.RESOLVED_TS",
         "BUSINESS_INTERACTION.STATUS": "IFF(t.RESOLVED_TS IS NULL, 'Aberto', 'Resolvido')",
         "BUSINESS_INTERACTION.DESCRIPTION": "t.REASON || ' | ticket TT-' || TO_VARCHAR(t.OPENED_TS, 'YYYYMMDD') || '-' || t.TICKET_N",
         "BUSINESS_INTERACTION_TYPE_ID": sid("BI_TYPE", "2")},
        label="customer-reported problems"))
    for code, n_code, what in (("TICKET_ROLE", "TICKET", "ticket"), ("CUSTOMER_PROBLEM_ROLE", "CUSTOMER_PROBLEM", "customer problem")):
        s.append(Entity(
            "PARTY_INTERACTION_ROLE", TICKETS, sid(code, "t.TICKET_N"),
            {"BUSINESS_INTERACTION_ROLE.NAME": "'Cliente'", "BUSINESS_INTERACTION_ID": sid(n_code, "t.TICKET_N"),
             "PARTY_ID": "t.PARTY_SID", "PARTY_ROLE_ID": sid("CUSTOMER", "t.CUST_N")},
            label=f"{what} -> customer"))
    # Blackout complaints are tied to the outage of the customer's serving site.
    s.append(Link(
        "PROBLEM_HAS_ASSOCIATED_TROUBLE_TICKET",
        f"""{W}.W_TICKET t
JOIN (SELECT l.CUST_N, ls.SITE_N FROM {W}.W_LINE l JOIN {W}.W_LINE_SITE ls ON ls.LINE_N = l.LINE_N
      QUALIFY ROW_NUMBER() OVER (PARTITION BY l.CUST_N ORDER BY IFF(l.LINE_TYPE = 'MOBILE', 0, 1), l.LINE_N) = 1) hs ON hs.CUST_N = t.CUST_N
JOIN {W}.W_SITE_OUTAGE o ON o.SITE_N = hs.SITE_N AND o.ORIGIN = 'BLACKOUT'""",
        {"ASSOCIATED_TROUBLE_TICKETS_ID": sid("TICKET", "t.TICKET_N"), "PROBLEM_ID": sid("SERVICE_PROBLEM", "o.OUTAGE_N")},
        where="t.REASON = 'Falha de serviço (apagão)'", label="blackout tickets -> site outage"))

    # Storms and fires: the plant cut in an OLT area (or MEO's copper in a municipality) is one
    # network problem, and every customer ticket about it (or about the serving radio site that
    # went down) points to it.
    s.append(Entity(
        "SERVICE_PROBLEM", FIXED_PROBLEMS, sid("SERVICE_PROBLEM", f"{FP_BASE} + fp.FP_N"),
        {"AFFECTED_SERVICE_NUMBER": "ROUND(fp.ACCESSES / <% scale %>)",
         "PROBLEM_IDENTIFIER": "'SP-' || TO_VARCHAR(fp.DOWN_FROM, 'YYYYMMDD') || '-F' || fp.FP_N",
         "CATEGORY": "'Corte de rede fixa'",
         "PROBLEM.DESCRIPTION": "IFF(fp.AREA_KIND = 'FIBRA', 'Rede de fibra da área ' || fp.OLT_CODE || ' (' || fp.MUNICIPALITY || '): ' "
                                "|| ROUND(fp.ACCESSES / <% scale %>) || ' acessos cortados em ' || fp.CABLES || ' cabos (' || fp.FEEDERS "
                                "|| ' de alimentação de armário)', "
                                "'Rede de cobre da MEO em ' || fp.MUNICIPALITY || ' (acesso grossista ADSL): ' || ROUND(fp.ACCESSES / <% scale %>) "
                                "|| ' acessos cortados')",
         "REASON": "IFF(fp.AREA_KIND = 'FIBRA', 'Cabos aéreos, postes ou condutas danificados: ', "
                   "'Avaria na rede de cobre do operador grossista: ') || fp.EVENT_LABEL",
         "TIME_RAISED": "fp.DOWN_FROM", "TIME_CHANGED": "fp.DOWN_TO",
         "PRIORITY": "1", "PROBLEM_ESCALATION": "3",
         "ACTIVITY_STATUS": "IFF(fp.DOWN_TO > DATEADD(day, 1, '<% end_date %>'::DATE), 'Em curso', 'Resolvido')",
         "CLEAR_STATUS": "IFF(fp.DOWN_TO > DATEADD(day, 1, '<% end_date %>'::DATE), 'Ativo', 'Limpo')", "ACK_STATUS": "'Reconhecido'",
         "ORIGINATING_SYSTEM": "'NOC - gestão de falhas'",
         "RESPONSIBLE_PARTY": "IFF(fp.AREA_KIND = 'FIBRA', 'Equipas de rede externa SnowTelco', 'MEO (oferta grossista de acesso)')",
         "IMPACT_PATTERNS": "IFF(fp.AREA_KIND = 'FIBRA', 'Sem internet, TV e telefone fixo nos acessos afetados', 'Sem internet ADSL nos acessos afetados')",
         "FIRST_ALERT": "IFF(fp.AREA_KIND = 'FIBRA', 'Perda de sinal nos ONT', 'Sessões PPP do acesso grossista em baixo')"},
        label="storm and fire cuts of the fixed network (service problems)"))
    s.append(Link(
        "PROBLEM_HAS_ASSOCIATED_TROUBLE_TICKET",
        f"""(SELECT DISTINCT t.TICKET_N, fp.FP_N
 FROM {W}.W_TICKET t
 JOIN {W}.W_FIXED_OUTAGE f ON f.CUST_N = t.CUST_N AND f.EVENT_KEY = t.EVENT_KEY
 JOIN {W}.W_LINE_SITE ls ON ls.LINE_N = f.LINE_N
 JOIN {FIXED_PROBLEMS} ON fp.EVENT_KEY = f.EVENT_KEY AND fp.AREA_KIND = IFF(ls.OLT_N IS NULL, 'COBRE', 'FIBRA')
  AND fp.AREA_N = COALESCE(ls.OLT_N, ls.DICOFRE::NUMBER)
 WHERE t.IMPACT_KIND = 'FIXED') x""",
        {"ASSOCIATED_TROUBLE_TICKETS_ID": sid("TICKET", "x.TICKET_N"), "PROBLEM_ID": sid("SERVICE_PROBLEM", f"{FP_BASE} + x.FP_N")},
        label="storm and fire tickets -> fixed network cut"))
    s.append(Link(
        "PROBLEM_HAS_ASSOCIATED_TROUBLE_TICKET",
        f"""{W}.W_TICKET t
JOIN (SELECT l.CUST_N, ls.SITE_N, o.OUTAGE_N, o.EVENT_KEY
      FROM {W}.W_LINE l JOIN {W}.W_LINE_SITE ls ON ls.LINE_N = l.LINE_N AND ls.LINE_TYPE = 'MOBILE'
      JOIN {W}.W_SITE_OUTAGE o ON o.SITE_N = ls.SITE_N AND o.EVENT_KEY IS NOT NULL
      QUALIFY ROW_NUMBER() OVER (PARTITION BY l.CUST_N, o.EVENT_KEY ORDER BY o.HOURS_DOWN DESC, o.OUTAGE_N) = 1) hs
  ON hs.CUST_N = t.CUST_N AND hs.EVENT_KEY = t.EVENT_KEY""",
        {"ASSOCIATED_TROUBLE_TICKETS_ID": sid("TICKET", "t.TICKET_N"), "PROBLEM_ID": sid("SERVICE_PROBLEM", "hs.OUTAGE_N")},
        where="t.IMPACT_KIND = 'MOBILE'", label="storm and fire tickets -> site outage"))
    return s
