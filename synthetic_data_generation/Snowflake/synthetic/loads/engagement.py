"""Engagement: care contacts, price-rise letters, cancellation requests,
marketing campaigns with waves and target lists, campaign contacts, and fraud
incidents with the parties, events and tickets involved."""
from __future__ import annotations

from sidload import Entity, Link

from .ids import W, sid

# Each contact ends when the contact centre finished handling it (02_world_99): the call or chat
# closed, the e-mail answered (open while unanswered), the IVR message played.
CONTACTS = f"""(SELECT k.*, IFF(c.IS_ORGANIZATION, 5000000 + k.CUST_N, k.CUST_N) AS CONTACT_PERSON_N, h.END_TS
 FROM {W}.W_CONTACT k JOIN {W}.W_CUSTOMER c ON c.CUST_N = k.CUST_N
 LEFT JOIN {W}.W_CONTACT_HANDLING h ON h.CONTACT_N = k.CONTACT_N) k"""
PARTY_OF = "IFF(c.IS_ORGANIZATION, {org}, {person})"


def party_sid(alias: str) -> str:
    return f"IFF({alias}.IS_ORGANIZATION, {sid('ORG', alias + '.CUST_N')}, {sid('PERSON', alias + '.CUST_N')})"


NOTIFS = f"""(SELECT n.*, c.IS_ORGANIZATION FROM {W}.W_NOTIFICATION n JOIN {W}.W_CUSTOMER c ON c.CUST_N = n.CUST_N) n"""
REQUESTS = f"""(SELECT cl.*, c.IS_ORGANIZATION, c.CUST_TYPE
 FROM {W}.W_CUST_LIFE cl JOIN {W}.W_CUSTOMER c ON c.CUST_N = cl.CUST_N
 WHERE cl.CHURN_DATE IS NOT NULL AND cl.CHURN_REASON NOT IN ('Inatividade do cartão pré-pago', 'Cessação por incumprimento')) r"""
CHANNELS = "(SELECT 1 AS K, 'E-mail' AS CHANNEL, 2 AS SALES_CHANNEL UNION ALL SELECT 2, 'SMS', 2 UNION ALL SELECT 3, 'Telemarketing', 3)"
WAVES = f"""(SELECT cp.*, ch.K, ch.CHANNEL, ch.SALES_CHANNEL, o.OFFER_N
 FROM {W}.W_CAMPAIGN cp CROSS JOIN {CHANNELS} ch JOIN {W}.L_OFFER o ON o.OFFER_CODE = cp.OFFER_CODE
 WHERE cp.START_DATE <= '<% end_date %>') w"""
# Campaign contacts; a telemarketing call with the time the outsourcer's agent made it (02_world_99).
TARGETS = f"""(SELECT t.*, ch.K, cp.NAME AS CAMPAIGN_NAME, ta.START_TS AS CALL_FROM, ta.END_TS AS CALL_TO FROM {W}.W_CAMPAIGN_TARGET t
 JOIN {CHANNELS} ch ON ch.CHANNEL = t.CHANNEL JOIN {W}.W_CAMPAIGN cp ON cp.CAMPAIGN_N = t.CAMPAIGN_N
 LEFT JOIN {W}.W_CARE_TASK_AGENT ta ON ta.TASK_KIND = 'TELEVENDA' AND ta.REF_N = t.CUST_N * 100 + t.CAMPAIGN_N) t"""
FRAUD = f"""(SELECT f.*, c.IS_ORGANIZATION,
        CASE f.FRAUD_TYPE WHEN 'SIM_SWAP' THEN 'Reclamação do cliente (perda de serviço)'
                          WHEN 'IRSF' THEN 'Sistema de gestão de fraude (regra de destinos premium)'
                          ELSE 'Análise de cobranças (faturas por pagar)' END AS DETECTION,
        CASE f.FRAUD_TYPE WHEN 'SIM_SWAP' THEN 'Cartão SIM' WHEN 'IRSF' THEN 'Linha móvel empresarial' ELSE 'Identidade do titular' END AS TARGET,
        CASE f.FRAUD_TYPE WHEN 'SIM_SWAP' THEN 'Pedido de 2.ª via de cartão SIM com documento falsificado'
                          WHEN 'IRSF' THEN 'Pico de chamadas para gamas internacionais de tarifação premium'
                          ELSE 'Três faturas consecutivas por pagar e equipamentos não devolvidos' END AS EVENT_NAME,
        DATEADD(day, IFF(f.FRAUD_TYPE = 'SUBSCRIPTION', 45, 5), f.EVENT_TS) AS CLOSED_TS
 FROM {W}.W_FRAUD f JOIN {W}.W_CUSTOMER c ON c.CUST_N = f.CUST_N) f"""


def specs() -> list:
    s: list = []
    # --- care contacts ------------------------------------------------------------------------
    s.append(Link(
        "COMMUNICATION_INTERACTION", CONTACTS,
        {"COMMUNICATION_INTERACTION_ID": sid("INTERACTION", "k.CONTACT_N"),
         "ID": "'INT-' || TO_VARCHAR(k.CONTACT_TS, 'YYYYMMDD') || '-' || k.CONTACT_N",
         "DESCRIPTION": "k.REASON",
         "PERIOD": "TO_VARCHAR(k.CONTACT_TS, 'YYYY-MM-DD\"T\"HH24:MI:SS') || '/' || COALESCE(TO_VARCHAR(k.END_TS, 'YYYY-MM-DD\"T\"HH24:MI:SS'), '')"},
        label="customer care contacts"))
    s.append(Link(
        "COMMUNICATION_INTERACTION_MEANS", CONTACTS,
        {"COMMUNICATION_INTERACTION_MEANS_ID": sid("INTERACTION_MEANS", "k.CONTACT_N"), "NAME": "k.CHANNEL",
         "INTERACTION_ID": sid("INTERACTION", "k.CONTACT_N")},
        label="contact channel"))
    s.append(Link(
        "COMMUNICATION_INTERACTION_ITEM", CONTACTS,
        {"COMMUNICATION_INTERACTION_ITEM_ID": sid("INTERACTION_ITEM", "k.CONTACT_N"), "DESCRIPTION": "k.REASON",
         "TYPE": "'Motivo do contacto'", "SEQUENCE": "1",
         "PERIOD": "TO_VARCHAR(k.CONTACT_TS, 'YYYY-MM-DD\"T\"HH24:MI:SS') || '/' || COALESCE(TO_VARCHAR(k.END_TS, 'YYYY-MM-DD\"T\"HH24:MI:SS'), '')",
         "COMPOSITE_INTERACTION_ID": sid("INTERACTION", "k.CONTACT_N")},
        label="contact reason"))
    s.append(Link("PARTY_ROLE_INVOLVED_IN_COMMUNICATION_INTERACTION", CONTACTS,
                  {"COMMUNICATION_INTERACTION_ID": sid("INTERACTION", "k.CONTACT_N"), "PARTY_ROLE_ID": sid("CUSTOMER", "k.CUST_N")},
                  label="contact -> customer"))
    s.append(Link("CONTACT_MEDIUM_USED_TO_RECEIVE", CONTACTS,
                  {"COMMUNICATION_INTERACTION_ID": sid("INTERACTION", "k.CONTACT_N"), "CONTACT_MEDIUM_ID": sid("PHONE", "k.CONTACT_PERSON_N")},
                  where="k.CHANNEL = 'Linha de apoio'", label="phone contacts -> calling number"))

    # --- price-rise letters and cancellation requests -----------------------------------------
    s.append(Entity(
        "COMMON.NOTIFICATION", NOTIFS, sid("NOTIFICATION", "n.NOTIF_N"),
        {"BUSINESS_INTERACTION.ID": "'NOT-' || TO_VARCHAR(n.SENT_DATE, 'YYYYMMDD') || '-' || n.CUST_N",
         "START_DATE": "n.SENT_DATE::TIMESTAMP_NTZ", "END_DATE": "n.SENT_DATE::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.STATUS": "'Enviada'",
         "BUSINESS_INTERACTION.DESCRIPTION": "n.SUBJECT || ' (aviso com 30 dias de antecedência; direito de rescisão sem penalização)'",
         "BUSINESS_INTERACTION_TYPE_ID": sid("BI_TYPE", "8")},
        label="price-rise letters"))
    s.append(Entity(
        "PARTY_INTERACTION_ROLE", NOTIFS, sid("NOTIFICATION_ROLE", "n.NOTIF_N"),
        {"BUSINESS_INTERACTION_ROLE.NAME": "'Destinatário'", "BUSINESS_INTERACTION_ID": sid("NOTIFICATION", "n.NOTIF_N"),
         "PARTY_ID": party_sid("n"), "PARTY_ROLE_ID": sid("CUSTOMER", "n.CUST_N")},
        label="letter -> customer"))
    s.append(Entity(
        "COMMON.REQUEST", REQUESTS, sid("REQUEST", "r.CUST_N"),
        {"BUSINESS_INTERACTION.ID": "'PED-' || TO_VARCHAR(r.CHURN_DATE, 'YYYYMMDD') || '-' || r.CUST_N",
         "START_DATE": "DATEADD(day, -1 - MOD(ABS(HASH(r.CUST_N, 'reqd')), 20), r.CHURN_DATE)::TIMESTAMP_NTZ",
         "END_DATE": "r.CHURN_DATE::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.STATUS": "'Concluído'",
         "BUSINESS_INTERACTION.DESCRIPTION": "'Pedido de cessação de contrato - ' || r.CHURN_REASON",
         "BUSINESS_INTERACTION_TYPE_ID": sid("BI_TYPE", "7")},
        label="cancellation requests"))
    s.append(Entity(
        "PARTY_INTERACTION_ROLE", REQUESTS, sid("REQUEST_ROLE", "r.CUST_N"),
        {"BUSINESS_INTERACTION_ROLE.NAME": "'Requerente'", "BUSINESS_INTERACTION_ID": sid("REQUEST", "r.CUST_N"),
         "PARTY_ID": party_sid("r"), "PARTY_ROLE_ID": sid("CUSTOMER", "r.CUST_N")},
        label="cancellation -> customer"))

    # --- marketing ------------------------------------------------------------------------------
    s.append(Link(
        "MARKETING_CAMPAIGN", f"{W}.W_CAMPAIGN cp",
        {"MARKETING_CAMPAIGN_ID": sid("CAMPAIGN", "cp.CAMPAIGN_N"),
         "ID": "'CMP-' || YEAR(cp.START_DATE) || '-' || LPAD(cp.CAMPAIGN_N::VARCHAR, 2, '0')",
         "NAME": "cp.NAME", "DESCRIPTION": "cp.CAMPAIGN_TYPE || ' | alvo: ' || cp.TARGET || ' | oferta: ' || cp.OFFER_CODE",
         "MC_TYPE": "cp.CAMPAIGN_TYPE",
         "EXCUTI_ON_PERIOD": "TO_VARCHAR(cp.START_DATE, 'YYYY-MM-DD') || '/' || TO_VARCHAR(cp.END_DATE, 'YYYY-MM-DD')",
         "VALID_FOR_START_DATE_TIME": "cp.START_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "cp.END_DATE::TIMESTAMP_NTZ"},
        where="cp.START_DATE <= '<% end_date %>'", label="marketing campaigns"))
    s.append(Link(
        "MARKETING_CAMPAIGN_LAUNCHED_ACROSS_MARKET_SEGMENT",
        f"{W}.W_CAMPAIGN cp JOIN {W}.L_SEGMENT g ON cp.TARGET = 'ALL' AND g.CUST_TYPE LIKE 'RES_%' OR cp.TARGET = g.CUST_TYPE "
        "OR (cp.TARGET = 'OUT_OF_TERM' AND g.CUST_TYPE IN ('RES_BUNDLE', 'RES_MOBILE'))",
        {"MARKETING_CAMPAIGN_ID": sid("CAMPAIGN", "cp.CAMPAIGN_N"), "MARKET_SEGMENT_ID": sid("MARKET_SEGMENT", "g.SEG_N")},
        where="cp.START_DATE <= '<% end_date %>'", label="campaign -> segments"))
    s.append(Link(
        "MKT_CAMPAIGN_WAVE", WAVES,
        {"MKT_CAMPAIGN_WAVE_ID": sid("CAMPAIGN_WAVE", "w.CAMPAIGN_N * 10 + w.K"),
         "ID": "'CMP-' || LPAD(w.CAMPAIGN_N::VARCHAR, 2, '0') || '-V' || w.K", "TYPE": "w.CHANNEL",
         "VALID_FOR_START_DATE_TIME": "w.START_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "w.END_DATE::TIMESTAMP_NTZ",
         "PARTY_PROFILE_ID": sid("WAVE_LIST", "w.CAMPAIGN_N * 10 + w.K"),
         "SALES_CHANNEL_ID": sid("SALES_CHANNEL", "w.SALES_CHANNEL")},
        label="campaign waves (one per channel)"))
    s.append(Link("MKT_CAMPAIGN_SPLIT_INTO_MKT_CAMPAIGN_WAVE", WAVES,
                  {"MKT_CAMPAIGN_WAVE_ID": sid("CAMPAIGN_WAVE", "w.CAMPAIGN_N * 10 + w.K"), "MARKETING_CAMPAIGN_ID": sid("CAMPAIGN", "w.CAMPAIGN_N")},
                  label="campaign -> waves"))
    s.append(Link("MKT_CAMPAIGN_WAVE_AIMS_TO_PLACE_PO", WAVES,
                  {"MKT_CAMPAIGN_WAVE_ID": sid("CAMPAIGN_WAVE", "w.CAMPAIGN_N * 10 + w.K"), "PRODUCT_OFFERING_SPECIFICATION_ID": sid("OFFER_SPEC", "w.OFFER_N")},
                  label="wave -> promoted offering"))
    s.append(Entity(
        "WAVE_LIST", WAVES, sid("WAVE_LIST", "w.CAMPAIGN_N * 10 + w.K"),
        {"MKT_CAMPAIGN_WAVE_ID": sid("CAMPAIGN_WAVE", "w.CAMPAIGN_N * 10 + w.K"),
         "PARTY_PROFILE.NAME": "'Lista de alvos - ' || w.NAME || ' (' || w.CHANNEL || ')'",
         "PARTY_PROFILE.ID": "'LST-' || w.CAMPAIGN_N || '-' || w.K", "DATE_CREATED": "DATEADD(day, -7, w.START_DATE)::TIMESTAMP_NTZ",
         "SEGMENT.ID": "'LST-' || w.CAMPAIGN_N || '-' || w.K",
         "SEGMENT.VALID_FOR_START_DATE_TIME": "w.START_DATE::TIMESTAMP_NTZ", "SEGMENT.VALID_FOR_END_DATE_TIME": "w.END_DATE::TIMESTAMP_NTZ",
         "ROOT_ENTITY.NAME": "'Lista de alvos - ' || w.NAME"},
        label="wave target lists"))
    s.append(Link(
        "COMMUNICATION_INTERACTION", TARGETS,
        {"COMMUNICATION_INTERACTION_ID": sid("CAMPAIGN_CONTACT", "t.CUST_N * 100 + t.CAMPAIGN_N"),
         "ID": "'CMPC-' || t.CAMPAIGN_N || '-' || t.CUST_N",
         "DESCRIPTION": "t.CAMPAIGN_NAME || IFF(t.RESPONDED, ' | respondeu', ' | sem resposta')",
         "PERIOD": "IFF(t.CALL_FROM IS NULL, TO_VARCHAR(t.CONTACT_DATE, 'YYYY-MM-DD') || '/' || TO_VARCHAR(t.CONTACT_DATE, 'YYYY-MM-DD'), "
                   "TO_VARCHAR(t.CALL_FROM, 'YYYY-MM-DD\"T\"HH24:MI:SS') || '/' || TO_VARCHAR(t.CALL_TO, 'YYYY-MM-DD\"T\"HH24:MI:SS'))",
         "WAVE_LIST_ID": sid("WAVE_LIST", "t.CAMPAIGN_N * 10 + t.K")},
        label="campaign contacts"))
    s.append(Link("COMMUNICATION_INTERACTION_MEANS", TARGETS,
                  {"COMMUNICATION_INTERACTION_MEANS_ID": sid("CAMPAIGN_CONTACT_MEANS", "t.CUST_N * 100 + t.CAMPAIGN_N"), "NAME": "t.CHANNEL",
                   "INTERACTION_ID": sid("CAMPAIGN_CONTACT", "t.CUST_N * 100 + t.CAMPAIGN_N")},
                  label="campaign contact channel"))
    s.append(Link("PARTY_ROLE_INVOLVED_IN_COMMUNICATION_INTERACTION", TARGETS,
                  {"COMMUNICATION_INTERACTION_ID": sid("CAMPAIGN_CONTACT", "t.CUST_N * 100 + t.CAMPAIGN_N"), "PARTY_ROLE_ID": sid("CUSTOMER", "t.CUST_N")},
                  label="campaign contact -> customer"))

    # --- fraud --------------------------------------------------------------------------------
    s.append(Link(
        "SECURITY_INCIDENT", FRAUD,
        {"SECURITY_INCIDENT_ID": sid("SECURITY_INCIDENT", "f.FRAUD_N"),
         "DETECTION_METHOD": "f.DETECTION", "INITIAL_DETECTION_DATE_TIME": "f.EVENT_TS",
         "IN_TIALLY_REPORTED_DATE_TIME": "DATEADD(minute, 140, f.EVENT_TS)",
         "IS_EXERCISE": "FALSE", "IS_FALSE_POSITIVE": "FALSE",
         "LAST_UPDATE_DATE_TIME": "LEAST(f.CLOSED_TS, '<% end_date %>'::TIMESTAMP_NTZ)",
         "STATUS": "IFF(f.CLOSED_TS <= '<% end_date %>', 'Fechado', 'Em investigação')",
         "SYNOPSIS": "f.SYNOPSIS", "TARGET_USED_AS": "f.TARGET",
         "VALID_FOR_START_DATE_TIME": "f.EVENT_TS",
         "VALID_FOR_END_DATE_TIME": "IFF(f.CLOSED_TS <= '<% end_date %>', f.CLOSED_TS, NULL)"},
        label="fraud incidents"))
    s.append(Entity(
        "SECURITY_INCIDENT_RELATED_PARTY", FRAUD, sid("SECURITY_RELATED_PARTY", "f.FRAUD_N"),
        {"ROLE": "IFF(f.FRAUD_TYPE = 'SUBSCRIPTION', 'Titular suspeito (identidade usurpada)', 'Vítima')",
         "SECURITY_INCIDENT_ID": sid("SECURITY_INCIDENT", "f.FRAUD_N"), "PARTY_ID": party_sid("f")},
        label="fraud incident -> party"))
    s.append(Entity(
        "SECURITY_EVENT", FRAUD, sid("SECURITY_EVENT", "f.FRAUD_N"),
        {"COMMENTS": "f.EVENT_NAME", "SECURITY_EVENT.VALID_FOR_START_DATE_TIME": "f.EVENT_TS",
         "ROOT_ENTITY.ID": "'SE-' || f.FRAUD_N", "ROOT_ENTITY.NAME": "f.EVENT_NAME", "ROOT_ENTITY.DESCRIPTION": "f.FRAUD_TYPE"},
        label="fraud security events"))
    s.append(Link("SECURITY_EVENT_IS_PART_OF", FRAUD,
                  {"SECURITY_INCIDENT_ID": sid("SECURITY_INCIDENT", "f.FRAUD_N"), "SECURITY_EVENT_ID": sid("SECURITY_EVENT", "f.FRAUD_N")},
                  label="security event -> incident"))
    s.append(Link("SECURITY_INCIDENT_REFERENCES", FRAUD,
                  {"SECURITY_INCIDENT_ID": sid("SECURITY_INCIDENT", "f.FRAUD_N"), "TROUBLE_TICKET_ID": sid("TICKET", "f.CUST_N * 10000 + 9998")},
                  label="fraud incident -> fraud ticket"))
    return s
