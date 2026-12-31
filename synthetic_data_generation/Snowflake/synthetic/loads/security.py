"""Security incidents (02_world_99_security.sql) as SID SecurityIncidents, besides the fraud
cases of engagement.py: losses of network integrity notified to ANACOM, DDoS attacks, phishing
campaigns using the SnowTelco brand, credential stuffing and personal data breaches notified to
CNPD. Each incident has the security event that raised it (an anomaly event for the network and
credential stuffing, a NetFlow event for a DDoS flood, an audit-record event for staff looking
up customers, a plain security event otherwise) with the specification of its kind; an assessment
(cause and weakness) with its impact (access gained, financial impact, resources affected) and
impact level (availability, confidentiality, integrity); the attack method of attacks; its
timeline (SecurityIncidentHistory: detection, notifications, containment, closure); and its
related parties: the authority notified, the customers whose data or access were affected, and
the subcontractor or operator involved."""
from __future__ import annotations

from sidload import Entity, Link

from .catalog import vals
from .engagement import party_sid
from .ids import W, register, sid

register("security", {"SEC_ASSESSMENT": 60, "SEC_IMPACT": 61, "SEC_IMPACT_LEVEL": 62, "SEC_ATTACK_METHOD": 63,
                      "SEC_HISTORY": 64, "SEC_EVENT_SPEC": 65})

# Incidents, their events and related parties share engagement.py's codes, numbered after the fraud cases.
OFFSET = 1000000
INC = f"{OFFSET} + i.SEC_N"

SPECS = [  # n, W_SEC_INCIDENT.CATEGORY, name, description
    (1, "REDE", "Perda de integridade da rede",
     "Falha de sites ou cortes de cabos com impacto significativo nos acessos (Regulamento 303/2019)"),
    (2, "DDOS", "Ataque de negação de serviço distribuído (DDoS)",
     "Tráfego volumétrico contra um cliente, contra a infraestrutura da SnowTelco ou contra a rede de outro operador"),
    (3, "PHISHING", "Campanha de phishing com a marca SnowTelco",
     "Mensagens falsas por SMS ou e-mail com ligação para sítios que imitam a SnowTelco"),
    (4, "ACESSO_INDEVIDO", "Ataque de credential stuffing",
     "Tentativas de autenticação em massa com credenciais divulgadas noutros serviços"),
    (5, "DADOS_PESSOAIS", "Violação de dados pessoais",
     "Divulgação, acesso ou perda de dados pessoais de clientes ou de colaboradores"),
]
INCIDENTS = f"""(SELECT i.*, sp.SPEC_N, t.ROMAN, h.LAST_TS,
        'INC-SEG-' || TO_VARCHAR(i.DETECTED_TS, 'YYYY') || '-' || LPAD(i.SEC_N::VARCHAR, 4, '0') AS INCIDENT_NUMBER
 FROM {W}.W_SEC_INCIDENT i
 JOIN (SELECT * FROM {vals(["SPEC_N", "CATEGORY", "NAME", "DESCR"], SPECS)}) sp ON sp.CATEGORY = i.CATEGORY
 JOIN (SELECT SEC_N, MAX(TS) AS LAST_TS FROM {W}.W_SEC_HISTORY GROUP BY 1) h ON h.SEC_N = i.SEC_N
 LEFT JOIN {W}.W_SEC_TIER t ON t.TIER = i.TIER) i"""
# The authority notified, the organisation involved, and the customers affected or targeted.
PARTIES = f"""(SELECT ROW_NUMBER() OVER (ORDER BY x.SEC_N, x.K, x.ORG_N, x.CUST_N) AS RP_N, x.* FROM (
   SELECT i.SEC_N, 1 AS K, o.ORG_N, NULL::NUMBER(38,0) AS CUST_N, TRUE AS IS_ORGANIZATION,
          IFF(i.NOTIFIED_TO = 'ANACOM', 'Regulador notificado (Regulamento 303/2019)', 'Autoridade de controlo notificada') AS ROLE
   FROM {W}.W_SEC_INCIDENT i
   JOIN (SELECT MIN(ORG_N) AS ORG_N, 'ANACOM' AS TO_ FROM {W}.W_EXT_ORG WHERE ORG_KIND = 'REGULADOR'
         UNION ALL SELECT MIN(ORG_N), 'CNPD' FROM {W}.W_EXT_ORG WHERE ORG_KIND = 'AUTORIDADE_CONTROLO') o ON o.TO_ = i.NOTIFIED_TO
   WHERE i.NOTIFY_TS IS NOT NULL
   UNION ALL
   SELECT i.SEC_N, 2, i.ORG_N, NULL, TRUE,
          IFF(i.CATEGORY = 'DDOS', 'Operador cuja rede foi atacada', 'Subcontratante onde ocorreu a violação')
   FROM {W}.W_SEC_INCIDENT i WHERE i.ORG_N IS NOT NULL
   UNION ALL
   SELECT s.SEC_N, 3, NULL, s.CUST_N, c.IS_ORGANIZATION, s.ROLE
   FROM {W}.W_SEC_SUBJECT s JOIN {W}.W_CUSTOMER c ON c.CUST_N = s.CUST_N) x) r"""
HISTORY = f"{W}.W_SEC_HISTORY h"


def specs() -> list:
    s: list = []
    # --- the kinds of security event ---------------------------------------------------------
    s.append(Entity(
        "SECURITY_EVENT_SPECIFICATION", vals(["N", "CATEGORY", "NAME", "DESCR"], SPECS), sid("SEC_EVENT_SPEC", "v.N"),
        {"ENTITY_SPECIFICATION.STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "'<% start_date %>'::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'ESP-SEG-' || v.CATEGORY", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
        label="security event specifications (one per incident category)"))

    # --- the incidents -------------------------------------------------------------------------
    s.append(Link(
        "SECURITY_INCIDENT", INCIDENTS,
        {"SECURITY_INCIDENT_ID": sid("SECURITY_INCIDENT", INC),
         "DETECTION_METHOD": "i.DETECTION", "INITIAL_DETECTION_DATE_TIME": "i.DETECTED_TS",
         # First reported outside the team that found it: to the authority when notified.
         "IN_TIALLY_REPORTED_DATE_TIME": "COALESCE(i.NOTIFY_TS, i.DETECTED_TS)",
         "IS_EXERCISE": "FALSE", "IS_FALSE_POSITIVE": "FALSE", "LAST_UPDATE_DATE_TIME": "i.LAST_TS",
         "STATUS": "i.STATUS", "SYNOPSIS": "i.SYNOPSIS", "TARGET_USED_AS": "i.TARGET",
         "VALID_FOR_START_DATE_TIME": "i.STARTED_TS", "VALID_FOR_END_DATE_TIME": "i.CLOSED_TS"},
        label="security incidents (network integrity, DDoS, phishing, credential stuffing, personal data breaches)"))

    # --- the event that raised each incident ---------------------------------------------------
    ev = {"COMMENTS": "i.DETECTION", "SECURITY_EVENT.VALID_FOR_START_DATE_TIME": "i.STARTED_TS",
          "SECURITY_EVENT.VALID_FOR_END_DATE_TIME": "COALESCE(i.ENDED_TS, i.CONTAINED_TS)",
          "EVENT_SPECIFICATION_ID": sid("SEC_EVENT_SPEC", "i.SPEC_N"),
          "ROOT_ENTITY.ID": "i.INCIDENT_NUMBER", "ROOT_ENTITY.NAME": "i.SUBTYPE", "ROOT_ENTITY.DESCRIPTION": "i.CATEGORY"}
    event = sid("SECURITY_EVENT", INC)
    s.append(Entity(
        "ANOMALY_SECURITY_EVENT", INCIDENTS, event,
        dict(ev, LOG_DATA="CASE i.CATEGORY "
             "WHEN 'REDE' THEN 'patamar=' || i.ROMAN || '; acessos=' || i.ACCESSES_AFFECTED || '; moveis=' || i.MOBILE_ACCESSES "
             "|| '; fixos=' || i.FIXED_ACCESSES || '; sites=' || i.SITES_AFFECTED || '; horas_acesso=' || i.ACCESS_HOURS "
             "WHEN 'ACESSO_INDEVIDO' THEN 'tentativas=' || i.LOGIN_ATTEMPTS || '; enderecos_ip=' || i.SOURCE_IPS || '; contas_acedidas=' || i.ACCOUNTS_ACCESSED "
             "ELSE 'origem=rede de outro operador; evento=' || i.EVENT_KEY END"),
        where="i.CATEGORY IN ('REDE', 'ACESSO_INDEVIDO') OR (i.CATEGORY = 'DDOS' AND i.EVENT_KEY IS NOT NULL)",
        label="anomaly events: network alarms, bot sign-ins, the other operator's outage"))
    s.append(Entity(
        "NET_FLOW_SECURITY_EVENT", INCIDENTS, event,
        dict(ev, FLAGS="IFF(i.PROTOCOL = 6, 'SYN', NULL)", NUMBER_OF_BYTES="i.ATTACK_BYTES",
             NUMBER_OF_PACKETS="i.ATTACK_PACKETS", PROTOCOL="i.PROTOCOL"),
        where="i.CATEGORY = 'DDOS' AND i.EVENT_KEY IS NULL", label="NetFlow events of the DDoS floods"))
    s.append(Entity(
        "AUDIT_RECORD_SECURITY_EVENT", INCIDENTS, event,
        dict(ev, LOG_DATA="'sistema=CRM; clientes_consultados=' || i.SUBJECTS_AFFECTED || '; motivo_de_servico=nenhum'"),
        where="i.SUBTYPE = 'Acesso indevido de colaborador a dados de clientes'",
        label="audit-record events of staff looking up customers without cause"))
    s.append(Entity(
        "SECURITY_EVENT", INCIDENTS, event, ev,
        where="i.CATEGORY = 'PHISHING' OR (i.CATEGORY = 'DADOS_PESSOAIS' AND i.SUBTYPE <> 'Acesso indevido de colaborador a dados de clientes')",
        label="other security events: phishing reports, breaches"))
    s.append(Link("SECURITY_EVENT_IS_PART_OF", INCIDENTS,
                  {"SECURITY_INCIDENT_ID": sid("SECURITY_INCIDENT", INC), "SECURITY_EVENT_ID": event},
                  label="security event -> incident"))

    # --- assessment, impact and impact level --------------------------------------------------
    s.append(Link(
        "SECURITY_INCIDENT_ASSESSMENT", INCIDENTS,
        {"SECURITY_INCIDENT_ASSESSMENT_ID": sid("SEC_ASSESSMENT", "i.SEC_N"), "INCIDENT_CAUSE": "i.CAUSE",
         "WEAKNESS_ALLOWING_INCIDENT_TO_OCCUR": "i.WEAKNESS", "SECURITY_INCIDENT_ID": sid("SECURITY_INCIDENT", INC)},
        label="incident assessments (cause and weakness)"))
    s.append(Link(
        "SECURITY_INCIDENT_IMPACT", INCIDENTS,
        {"SECURITY_INCIDENT_IMPACT_ID": sid("SEC_IMPACT", "i.SEC_N"), "ACCESS_LEVEL": "i.ACCESS_LEVEL",
         "ENCOMPASSING_FINANCIAL_IMPACT": "i.FIN_IMPACT_EUR",
         "ENCOMPASSING_FINANCIAL_IMPACT_CURRENCY": "IFF(i.FIN_IMPACT_EUR IS NULL, NULL, 'EUR')",
         # Accesses affected for the network and DDoS, people affected for breaches.
         "TOTAL_RESOURCES_AFFECTED": "COALESCE(i.ACCESSES_AFFECTED, i.SUBJECTS_AFFECTED)",
         "SECURITY_INCIDENT_ASSESSMENT_ID": sid("SEC_ASSESSMENT", "i.SEC_N")},
        label="incident impacts (art. 129.º credits for network incidents)"))
    level = {"AVAILABILITY": "i.IMPACT_A", "CONFIDENTIALITY": "i.IMPACT_C", "INTEGRITY": "i.IMPACT_I", "OVERALL": "i.IMPACT_OVERALL",
             "SECURITY_INCIDENT_ASSESSMENT_IMPACT_ID": sid("SEC_IMPACT", "i.SEC_N")}
    s.append(Entity("SECURITY_INCIDENT_OPERATIONAL_IMPACT_LEVEL", INCIDENTS, sid("SEC_IMPACT_LEVEL", "i.SEC_N"), level,
                    where="i.CATEGORY = 'REDE'", label="operational impact levels (network incidents)"))
    s.append(Entity("SECURITY_INCIDENT_TECHNICAL_IMPACT_LEVEL", INCIDENTS, sid("SEC_IMPACT_LEVEL", "i.SEC_N"), level,
                    where="i.CATEGORY <> 'REDE'", label="technical impact levels (attacks and breaches)"))

    # --- attack method and timeline ------------------------------------------------------------
    s.append(Link(
        "SECURITY_INCIDENT_ATTACK_METHOD", INCIDENTS,
        {"SECURITY_INCIDENT_ATTACK_METHOD_ID": sid("SEC_ATTACK_METHOD", "i.SEC_N"), "ATTACK_VECTOR": "i.ATTACK_VECTOR",
         "DESCRIPTION": "i.ATTACK_DESCRIPTION", "ROOT_CAUSE": "i.ROOT_CAUSE", "SECURITY_INCIDENT_ID": sid("SECURITY_INCIDENT", INC)},
        where="i.ATTACK_VECTOR IS NOT NULL", label="attack methods (DDoS, phishing, credential stuffing, staff phishing and misuse)"))
    s.append(Link(
        "SECURITY_INCIDENT_HISTORY", HISTORY,
        {"SECURITY_INCIDENT_HISTORY_ID": sid("SEC_HISTORY", "h.SEC_N * 100 + h.STEP_N"), "DATE_TIME": "h.TS",
         "DESCRIPTION": "h.DESCRIPTION", "SECURITY_INCIDENT_ID": sid("SECURITY_INCIDENT", f"{OFFSET} + h.SEC_N")},
        label="incident timelines (detection, notifications, containment, closure)"))

    # --- related parties -----------------------------------------------------------------------
    s.append(Entity(
        "SECURITY_INCIDENT_RELATED_PARTY", PARTIES, sid("SECURITY_RELATED_PARTY", f"{OFFSET} + r.RP_N"),
        {"ROLE": "r.ROLE", "SECURITY_INCIDENT_ID": sid("SECURITY_INCIDENT", f"{OFFSET} + r.SEC_N"),
         "PARTY_ID": f"IFF(r.ORG_N IS NOT NULL, {sid('EXT_ORG', 'r.ORG_N')}, {party_sid('r')})",
         # The customers affected are security entities of the incident's impact.
         "SECURITY_ENTITY.SECURITY_INCIDENT_ASSESSMENT_ID": f"IFF(r.CUST_N IS NOT NULL, {sid('SEC_IMPACT', 'r.SEC_N')}, NULL)"},
        label="incident parties: the authority notified, the organisation involved, the customers affected"))
    return s
