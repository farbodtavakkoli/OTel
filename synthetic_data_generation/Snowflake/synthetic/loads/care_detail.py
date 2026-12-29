"""SID load module (data release V5): care and customer detail (02_world_99h_care): what each trouble
ticket concerns (its line, service and device), the post-contact surveys and what they scored, the
workarounds applied to customer problems, the named users of business lines and additional cards, the
bureau reports behind companies' credit profiles, the NISS of SnowTelco's own staff, and number
portability: ANACOM's rules, the requests refused or withdrawn before a number was ported, and every
request's steps with the rules that governed it; since V5 also the ports that came late and the
installations rescheduled (02_world_99i), with the compensations SnowTelco paid for them.

Negotiated service levels (NEGOTIATED_SERVICE_LEVEL_SPEC) are performance.py's, with the SLAs."""
from __future__ import annotations

from sidload import Entity, Link

from .ids import W, register, sid

register("care_detail", {
    "CD_TICKET_ITEM": 504, "CD_SURVEY": 505, "CD_SURVEY_GROUP": 506, "CD_WORKAROUND": 507, "CD_CREDIT_REF": 508,
    "CD_ORG": 509, "CD_NISS": 510, "CD_PORT_RULE": 511, "CD_PORT_REQUEST": 512, "CD_PORT_ROLE": 513,
    "CD_PORT_REQ_RULE": 514, "CD_USER_PERSON": 515, "CD_USER_NAME": 516, "CD_PRODUCT_USER": 517,
    "CD_PORT_COMP": 518,   # compensation payments, n = W_PORT_COMPENSATION.COMP_N
})

E12 = "1000000000000"
# Local numbers. CD_ORG: organisations ORG_K (1 the credit bureau, 2 the Segurança Social), their names
# 1e12 + ORG_K, the bureau's supplier role 2e12 + 1, role specifications 3e12 + k (1 line user, 2 credit
# bureau). CD_WORKAROUND: the catalogue WORKAROUND_K, applied ones 1e12 + TICKET_N. The survey metric
# definitions, measures and measure group take 8,201-8,206 in METRIC_DEF, METRIC_DEF_MEASURE and
# METRIC_DEF_MEASURE_GROUP (agent 12's block of the shared codes).
ORG_NAME, SUPPLIER_ROLE, ROLE_SPEC = "1000000000000", "2000000000000", "3000000000000"
BUREAU_ROLE = sid("CD_ORG", f"{SUPPLIER_ROLE} + 1")
SINCE = "'2024-10-01'::TIMESTAMP_NTZ"   # the survey programme as the data sees it

# --- trouble ticket items ----------------------------------------------------------------------------
# The line product (and its customer-facing service) each ticket concerns, and the device when the
# ticket is about equipment, the Wi-Fi at home or a fraudulent SIM; specifications as products.py
# and catalog.py load them.
ITEMS = f"""(SELECT i.*, l.LINE_SEQ, cn.COMP_N, o.OFFER_N, cf.SPEC_N AS CFS_SPEC_N, d.DEVICE_N AS DEV_N,
        CASE d.DEVICE_TYPE WHEN 'SIM' THEN 1 WHEN 'HANDSET' THEN 2 WHEN 'ONT_ROUTER' THEN 3 WHEN 'ROUTER_DSL' THEN 4 ELSE 5 END AS RES_SPEC_N
 FROM {W}.W_TICKET_ITEM i
 JOIN {W}.W_LINE l ON l.LINE_N = i.LINE_N
 JOIN {W}.L_COMPONENT_N cn ON cn.COMPONENT = l.COMPONENT
 JOIN {W}.L_OFFER o ON o.OFFER_CODE = l.OFFER_CODE
 JOIN {W}.L_CFS_SPEC cf ON cf.LINE_TYPE = l.LINE_TYPE
 LEFT JOIN {W}.W_DEVICE d ON d.DEVICE_N = i.DEVICE_N) i"""
ITEM_ID = sid("CD_TICKET_ITEM", "i.TICKET_N * 100 + i.ITEM_K")

# --- post-contact surveys -----------------------------------------------------------------------------
SURVEY_DEFS = [  # n, code, name, description
    (1, "CSAT-CONTACTO", "Satisfação com o contacto",
     "Avaliação do contacto pelo cliente, de 1 (muito insatisfeito) a 5 (muito satisfeito), no fim do chat ou na App Snow"),
    (2, "NPS-CONTACTO", "Recomendação após o contacto",
     "Probabilidade de recomendar a SnowTelco, de 0 a 10, no inquérito enviado por SMS ou e-mail depois do contacto (NPS transacional)"),
    (3, "RESOLUCAO-DECLARADA", "Assunto resolvido segundo o cliente",
     "Resposta do cliente (Sim ou Não) à pergunta se o assunto do contacto ficou resolvido"),
]
SURVEY_MEASURES = [  # n, definition, capture method, unit, value type
    (1, 1, "Pergunta no fim da conversa de chat: Avalie esta conversa de 1 a 5", "1 a 5", "integer"),
    (2, 1, "Avaliação de 1 a 5 estrelas na App Snow depois do pedido", "1 a 5", "integer"),
    (3, 2, "Inquérito por SMS depois da chamada para a linha de apoio ou da visita à loja", "0 a 10", "integer"),
    (4, 2, "Inquérito por e-mail no dia seguinte à resposta da SnowTelco", "0 a 10", "integer"),
    (5, 3, "Inquérito por SMS depois da chamada para a linha de apoio ou da visita à loja", "Sim/Não", "string"),
    (6, 3, "Inquérito por e-mail no dia seguinte à resposta da SnowTelco", "Sim/Não", "string"),
]
SURVEY_BLOCK = 8200
# One answer per question: the 1-5 rating of a chat or app request, or the 0-10 score and "resolved" of
# an SMS or e-mail survey.
ANSWERS = f"""(SELECT s.*, q.Q,
        CASE q.Q WHEN 1 THEN s.CSAT::VARCHAR WHEN 2 THEN s.NPS::VARCHAR ELSE s.SAYS_RESOLVED END AS VALUE,
        CASE q.Q WHEN 1 THEN IFF(s.SURVEY = 'CHAT', 1, 2) WHEN 2 THEN IFF(s.SURVEY = 'SMS', 3, 4) ELSE IFF(s.SURVEY = 'SMS', 5, 6) END AS MEASURE_K
 FROM {W}.W_SURVEY_RESPONSE s
 JOIN (SELECT 1 AS Q UNION ALL SELECT 2 UNION ALL SELECT 3) q ON IFF(s.SURVEY IN ('CHAT', 'APP'), q.Q = 1, q.Q IN (2, 3))) a"""
SURVEYS = f"""(SELECT s.*, k.CONTACT_TS FROM {W}.W_SURVEY_RESPONSE s JOIN {W}.W_CONTACT k ON k.CONTACT_N = s.CONTACT_N) s"""
ANSWER_ID = sid("CD_SURVEY", "a.CONTACT_N * 10 + a.Q")

# --- number portability -------------------------------------------------------------------------------
# Every request's steps: the completed requests are products.py's (PORT_REQUEST, LINE_SEQ * 10 + 1 in,
# + 2 out), the earlier refused or withdrawn ones this module's; the actor is SnowTelco or the operator
# on the other side (partners.py's roles; NOWO, gone into DIGI, has none). A request ported late or
# rescheduled (02_world_99i) has its own steps instead, with the delay, the compensation and the
# reimbursement between operators.
PORT_STEPS = f"""(SELECT s.LINE_N, s.LINE_SEQ, s.DIR_K, s.ATTEMPT, s.STEP_K, s.STATUS, s.STEP_TS, s.ACTOR, s.RULE_CODE, NULL::VARCHAR AS DETAIL
  FROM {W}.W_PORT_STEP s
  LEFT JOIN (SELECT DISTINCT LINE_N, DIR_K FROM {W}.W_PORT_DELAY) d ON d.LINE_N = s.LINE_N AND d.DIR_K = s.DIR_K AND s.ATTEMPT = 0
  WHERE d.LINE_N IS NULL
  UNION ALL
  SELECT LINE_N, LINE_SEQ, DIR_K, ATTEMPT, STEP_K, STATUS, STEP_TS, ACTOR, RULE_CODE, DETAIL FROM {W}.W_PORT_DELAY_STEP)"""
STEPS = f"""(SELECT s.*, s.LINE_SEQ * 10 + s.DIR_K AS REQ_N, IFF(s.DIR_K = 1, 'IN', 'OUT') AS DIRECTION, o.ORG_N AS ACTOR_ORG_N,
        r.NAME AS RULE_NAME, r.BASIS AS RULE_BASIS
 FROM {PORT_STEPS} s
 LEFT JOIN {W}.W_EXT_ORG o ON o.ORG_KIND = 'OPERADOR_NACIONAL' AND o.NAME = s.ACTOR
 LEFT JOIN {W}.W_PORT_RULE r ON r.CODE = s.RULE_CODE) s"""
STEP_NAMES = ("CASE s.STATUS "
              "WHEN 'Submetido' THEN IFF(s.DIRECTION = 'IN', 'Pedido de portabilidade registado na SnowTelco (prestador recetor)', "
              "'Pedido eletrónico de portabilidade recebido do prestador recetor') "
              "WHEN 'Validado' THEN IFF(s.DIRECTION = 'IN', 'Identidade do titular validada e pedido eletrónico enviado ao prestador doador', "
              "'Pedido validado pela SnowTelco (prestador doador)') "
              "WHEN 'Agendado' THEN 'Janela de portabilidade aceite pelo prestador doador' "
              "WHEN 'Concluído' THEN 'Número portado na janela de portabilidade' "
              "WHEN 'Recusado' THEN 'Pedido recusado pelo prestador doador' "
              "WHEN 'Atrasado' THEN 'Portabilidade não concluída no prazo' "
              "WHEN 'Reagendado' THEN 'Intervenção nas instalações do titular não realizada e remarcada' "
              "WHEN 'Compensado' THEN 'Compensação paga ao titular pela SnowTelco (prestador recetor)' "
              "WHEN 'Ressarcido' THEN IFF(s.ACTOR = 'SNOWTELCO', 'Prestador recetor ressarcido pela SnowTelco (prestador doador)', "
              "'SnowTelco ressarcida pelo prestador doador') "
              "ELSE 'Pedido cancelado por desistência do titular' END")
# The rules each request followed: the porting deadline of its regime (from 9 November 2025, for a fixed
# number, the one after a physical intervention in the network), from 9 November 2025 the CVP validation,
# and the refusal ground or the withdrawal of a request that did not go through, or the compensation a
# late or rescheduled one gave rise to.
REQUEST_RULES = f"""(SELECT x.*, r.RULE_K FROM (
   SELECT s.LINE_SEQ * 10 + s.DIR_K AS REQ_N, s.ATTEMPT, 1 AS J,
          CASE WHEN s.STEP_TS < '2025-11-09' THEN 'PORT-58-PRAZO' WHEN l.LINE_TYPE = 'FIXED_VOICE' THEN 'PORT-38-INTERVENCAO'
               ELSE 'PORT-38-PRAZO' END AS CODE
   FROM {PORT_STEPS} s JOIN {W}.W_LINE l ON l.LINE_N = s.LINE_N WHERE s.STEP_K = 1
   UNION ALL
   SELECT s.LINE_SEQ * 10 + s.DIR_K, s.ATTEMPT, 2, 'PORT-38-CVP' FROM {PORT_STEPS} s WHERE s.STEP_K = 1 AND s.STEP_TS >= '2025-11-09'
   UNION ALL
   SELECT s.LINE_SEQ * 10 + s.DIR_K, s.ATTEMPT, 3, s.RULE_CODE FROM {PORT_STEPS} s WHERE s.RULE_CODE IS NOT NULL) x
 JOIN {W}.W_PORT_RULE r ON r.CODE = x.CODE) x"""
# The compensations SnowTelco paid its holders (02_world_99i), with the request they settle.
COMPENSATIONS = f"""(SELECT c.*, 'PORT-' || TO_VARCHAR(c.PORT_DATE, 'YYYYMMDD') || '-' || c.FIRST_SEQ AS REQUEST_REF, r.BASIS
 FROM {W}.W_PORT_COMPENSATION c JOIN {W}.W_PORT_RULE r ON r.CODE = c.RULE_CODE
 WHERE c.IS_PAID) c"""


def request_id(attempt: str, req_n: str) -> str:
    """The SID ID of a portability request: products.py's completed one, or this module's earlier attempt."""
    return f"IFF({attempt} = 0, {sid('PORT_REQUEST', req_n)}, {sid('CD_PORT_REQUEST', req_n)})"


# --- named users ------------------------------------------------------------------------------------------
# One person per named user (a user who changes line is a new record: fleet portals name users per line),
# and one user per cost centre for the IoT cards it uses.
USERS = f"""(SELECT u.*, n.PHONE_NUMBER, cc.LEGAL_NAME AS CC_NAME, c.IS_ORGANIZATION,
        u.GIVEN1 || ' ' || u.FAMILY_MOTHER || ' ' || u.FAMILY_FATHER AS FULL_NAME
 FROM {W}.W_LINE_USER u
 JOIN {W}.W_CUSTOMER c ON c.CUST_N = u.CUST_N
 LEFT JOIN {W}.W_LINE_NUMBER n ON n.LINE_N = u.LINE_N
 LEFT JOIN {W}.W_ORG cc ON cc.ORG_N = u.CC_ORG_N) u"""
PERSON_USERS = f"(SELECT * FROM {USERS} WHERE u.KIND <> 'CENTRO_CUSTO') u"
CC_USERS = f"""(SELECT u.USER_N, ANY_VALUE(u.CUST_N) AS CUST_N, ANY_VALUE(u.CC_ORG_N) AS CC_ORG_N, ANY_VALUE(u.CC_NAME) AS CC_NAME,
        MIN(u.VALID_FROM) AS VALID_FROM, IFF(COUNT(u.VALID_TO) = COUNT(*), MAX(u.VALID_TO), NULL) AS VALID_TO, COUNT(*) AS CARDS
 FROM {USERS} WHERE u.KIND = 'CENTRO_CUSTO' GROUP BY u.USER_N) u"""
USER_PERSON = sid("CD_USER_PERSON", "u.USER_N")
USER_SPEC = sid("CD_ORG", f"{ROLE_SPEC} + 1")


def specs() -> list:
    s: list = []
    # --- what each ticket concerns ----------------------------------------------------------------------
    s.append(Entity(
        "COMMON.TROUBLE_TICKET_ITEM", ITEMS, ITEM_ID,
        {"ACTION": "i.ACTION", "QUANTITY": "'1'", "BUSINESS_INTERACTION_ID": sid("TICKET", "i.TICKET_N"),
         "PRODUCT_ID": sid("PRODUCT", "i.LINE_SEQ"), "PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", "i.COMP_N"),
         "PRODUCT_OFFERING_ID": sid("OFFER_SPEC", "i.OFFER_N"),
         "SERVICE_ID": sid("CFS", "i.LINE_SEQ"), "SERVICE_SPECIFICATION_ID": sid("CFS_SPEC", "i.CFS_SPEC_N"),
         "RESOURCE_ID": f"IFF(i.DEV_N IS NULL, NULL, {sid('DEVICE', 'i.LINE_SEQ * 10 + MOD(i.DEV_N, 10)')})",
         "RESOURCE_SPECIFICATION_ID": f"IFF(i.DEV_N IS NULL, NULL, {sid('RESOURCE_SPEC', 'i.RES_SPEC_N')})"},
        label="trouble ticket items: the line, service or device each ticket concerns"))
    s.append(Link(
        "COMMON.TROUBLE_TICKET_COMPRISED_OF", ITEMS,
        {"TROUBLE_TICKET_ITEM_ID": ITEM_ID, "TROUBLE_TICKET_ID": sid("TICKET", "i.TICKET_N")},
        label="trouble ticket -> its items"))

    # --- post-contact surveys: definitions, one group per answered survey, one measure per answer ---------
    defs = f"(SELECT column1 AS N, column2 AS CODE, column3 AS NAME, column4 AS DESCR FROM VALUES {_values(SURVEY_DEFS)}) v"
    s.append(Link(
        "COMMON.METRIC_DEFINITION", defs,
        {"METRIC_DEFINITION_ID": sid("METRIC_DEF", f"{SURVEY_BLOCK} + v.N"), "ID": "'KPI-CLI-' || v.CODE", "NAME": "v.NAME",
         "DESCRIPTION": "v.DESCR", "COLLECTION_TYPE": "'Inquérito ao cliente depois do contacto'", "METRIC_LEVEL": "'Contacto'",
         "PERSPECTIVE": "'Cliente'", "STATUS": "'Ativo'", "ENTRY_DATE": SINCE, "LAST_USED": "'<% end_date %>'::TIMESTAMP_NTZ",
         "VALID_FOR_START_DATE_TIME": SINCE},
        label="post-contact survey metrics (satisfaction 1-5, recommendation 0-10, resolved)"))
    s.append(Link(
        "METRIC_DEF_MEASURE_GROUP", "(SELECT 1 AS N) x",
        {"METRIC_DEF_MEASURE_GROUP_ID": sid("METRIC_DEF_MEASURE_GROUP", f"{SURVEY_BLOCK + 1}"), "NAME": "'Inquéritos pós-contacto'"},
        label="post-contact survey measure group"))
    measures = (f"(SELECT column1 AS N, column2 AS DEF_N, column3 AS METHOD, column4 AS UNIT, column5 AS VTYPE "
                f"FROM VALUES {_values(SURVEY_MEASURES)}) v")
    s.append(Link(
        "METRIC_DEF_MEASURE", measures,
        {"METRIC_DEF_MEASURE_ID": sid("METRIC_DEF_MEASURE", f"{SURVEY_BLOCK} + v.N"), "ACCURACY": "0",
         "CAPTURE_FREQUENCY": "'Por contacto respondido'", "CAPTURE_METHOD": "v.METHOD", "CAPTURE_PERIOD": "'Contacto'",
         "UNIT_OF_MEASURE": "v.UNIT", "VALUE_TYPE": "v.VTYPE", "VALID_FOR_START_DATE_TIME": SINCE,
         "METRIC_DEFINITION_ID": sid("METRIC_DEF", f"{SURVEY_BLOCK} + v.DEF_N"),
         "METRIC_DEF_MEASURE_GROUP_ID": sid("METRIC_DEF_MEASURE_GROUP", f"{SURVEY_BLOCK + 1}")},
        label="post-contact survey measures (chat, app, SMS and e-mail questions)"))
    s.append(Link(
        "METRIC_MEASURE_GROUP", SURVEYS,
        {"METRIC_MEASURE_GROUP_ID": sid("CD_SURVEY_GROUP", "s.CONTACT_N"),
         "MEASURE_DATE_TIME": "TO_VARCHAR(s.ANSWER_TS, 'YYYY-MM-DD\"T\"HH24:MI:SS')",
         "NAME": "CASE s.SURVEY WHEN 'CHAT' THEN 'Avaliação do chat' WHEN 'APP' THEN 'Avaliação na App Snow' "
                 "WHEN 'SMS' THEN 'Inquérito por SMS' ELSE 'Inquérito por e-mail' END "
                 "|| ' - contacto INT-' || TO_VARCHAR(s.CONTACT_TS, 'YYYYMMDD') || '-' || s.CONTACT_N || ' (' || s.CHANNEL || ')'"},
        label="answered post-contact surveys (one measure group each, with the contact it is about)"))
    s.append(Entity(
        "COMMON.CUSTOMER_METRIC", ANSWERS, ANSWER_ID,
        {"VALUE": "a.VALUE", "ROOT_ENTITY_ID": sid("CUSTOMER", "a.CUST_N"),
         "METRIC_DEF_MEASURE_ID": sid("METRIC_DEF_MEASURE", f"{SURVEY_BLOCK} + a.MEASURE_K"),
         "METRIC_MEASURE_GROUP_ID": sid("CD_SURVEY_GROUP", "a.CONTACT_N")},
        label="post-contact survey answers (customer metrics)"))
    s.append(Link(
        "CUSTOMER.CUSTOMER_METRIC_COLLECTED_FOR", ANSWERS,
        {"CUSTOMER_ID": sid("CUSTOMER", "a.CUST_N"), "CUSTOMER_METRIC_ID": ANSWER_ID},
        label="survey answer -> the customer who gave it"))

    # --- workarounds -------------------------------------------------------------------------------------
    s.append(Link(
        "CUSTOMER.CUSTOMER_PROBLEM_WORKAROUND", f"{W}.W_PROBLEM_WORKAROUND w",
        {"CUSTOMER_PROBLEM_WORKAROUND_ID": sid("CD_WORKAROUND", "w.WORKAROUND_K"), "NAME": "w.NAME", "DESCRIPTION": "w.DESCRIPTION",
         "COMMON_PROBLEM_DESCRIPTION_ID": sid("KNOWN_PROBLEM", "w.PROBLEM_K")},
        label="workarounds of the known problems"))
    s.append(Link(
        "CUSTOMER.CUSTOMER_PROBLEM_WORKAROUND",
        f"{W}.W_WORKAROUND_APPLIED a JOIN {W}.W_PROBLEM_WORKAROUND w ON w.WORKAROUND_K = a.WORKAROUND_K",
        {"CUSTOMER_PROBLEM_WORKAROUND_ID": sid("CD_WORKAROUND", f"{E12} + a.TICKET_N"), "NAME": "w.NAME", "DESCRIPTION": "w.DESCRIPTION",
         "CUSTOMER_PROBLEM_ID": sid("CUSTOMER_PROBLEM", "a.TICKET_N"), "COMMON_PROBLEM_DESCRIPTION_ID": sid("KNOWN_PROBLEM", "a.PROBLEM_K")},
        label="workarounds applied to customer problems"))

    # --- the credit bureau and the Segurança Social --------------------------------------------------------
    orgs = f"{W}.W_CARE_DETAIL_ORG o"
    s.append(Entity(
        "ATOMIC_ORGANIZATION", orgs, sid("CD_ORG", "o.ORG_K"),
        {"IS_LEGAL_ENTITY": "TRUE", "TYPE": "o.ORG_TYPE"},
        label="organisations: the credit bureau and the Instituto da Segurança Social"))
    s.append(Entity(
        "ORGANIZATION_NAME", orgs, sid("CD_ORG", f"{ORG_NAME} + o.ORG_K"),
        {"TRADING_NAME": "o.LEGAL_NAME", "NAME_TYPE": "'Denominação social'", "ORGANIZATION_ID": sid("CD_ORG", "o.ORG_K"),
         "PARTY_ID": sid("CD_ORG", "o.ORG_K"), "LANGUAGE_ID": sid("LANGUAGE", "1")},
        label="their names"))
    role_specs = [(1, "UTILIZADOR-LINHA", "Utilizador de linha",
                   "Pessoa ou centro de custo que usa uma linha do cliente, indicado pelo gestor de frota da empresa ou pelo titular"),
                  (2, "AGENCIA-CREDITO", "Agência de informação de crédito",
                   "Empresa que fornece relatórios de informação comercial e de risco de crédito de empresas")]
    s.append(Entity(
        "PARTY_ROLE_SPECIFICATION", f"(SELECT column1 AS N, column2 AS CODE, column3 AS NAME, column4 AS DESCR FROM VALUES {_values(role_specs)}) v",
        sid("CD_ORG", f"{ROLE_SPEC} + v.N"),
        {"STATUS": "'Ativo'", "ROOT_ENTITY.ID": "v.CODE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
        label="role specifications: line user, credit bureau"))
    s.append(Entity(
        "SUPPLIER", orgs, BUREAU_ROLE,
        {"PARTY_ID": sid("CD_ORG", "o.ORG_K"), "ORGANIZATION_ID": sid("CD_ORG", "o.ORG_K"),
         "PARTY_ROLE_SPECIFICATION_ID": sid("CD_ORG", f"{ROLE_SPEC} + 2"), "ENTITY_SPECIFICATION_ID": sid("CD_ORG", f"{ROLE_SPEC} + 2"),
         "PARTY_ROLE.STATUS": "'Ativo'", "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "o.SINCE_DATE::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'FORN-IDB'", "ROOT_ENTITY.NAME": "o.NAME", "ROOT_ENTITY.DESCRIPTION": "o.SUPPLIES"},
        where="o.ROLE = 'AGENCIA_INFORMACAO_CREDITO'", label="the credit bureau as SnowTelco's supplier"))

    # --- credit references behind companies' credit profiles -----------------------------------------------
    refs = f"{W}.W_CREDIT_REFERENCE r JOIN {W}.W_CARE_DETAIL_ORG o ON o.ORG_K = r.ORG_K"
    ref_id = sid("CD_CREDIT_REF", "r.CUST_N * 10 + r.K")
    s.append(Link(
        "ENGAGED_PARTY.PARTY_CREDIT_PROFILE_REFERENCE", refs,
        {"PARTY_CREDIT_PROFILE_REFERENCE_ID": ref_id, "FINANCIAL_INSTITUTION_ACCOUNT_TYPE": "r.REPORT_TYPE",
         "FINANCIAL_INSTITUTION_ACC_OUT_NUMBER": "r.REPORT_REF", "FINANCIAL_INSTITUTION_NAME": "o.NAME",
         "PARTY_CREDIT_PROFILE_ID": sid("CREDIT_PROFILE", "r.CUST_N * 10 + r.K")},
        label="bureau reports behind companies' credit profiles (at sign-up and each January)"))
    s.append(Link(
        "ENGAGED_PARTY.CREDIT_REFERENCE_SUPPLIED_BY", refs,
        {"PARTY_CREDIT_PROFILE_REFERENCE_ID": ref_id, "PARTY_ROLE_ID": BUREAU_ROLE},
        label="credit reference -> the bureau that supplied it"))

    # --- NISS of SnowTelco's own employees -------------------------------------------------------------
    s.append(Entity(
        "ENGAGED_PARTY.SOCIAL_SECURITY_NR_IDENTIFICATION", f"{W}.W_STAFF_NISS n", sid("CD_NISS", "n.PERSON_LOCAL_N"),
        {"SOCIAL_SECURITY_NR": "n.NISS", "INDIVIDUAL_ID": sid("STAFF_PERSON", "n.PERSON_LOCAL_N"),
         "ISSUE_DATE": "n.ISSUE_DATE::TIMESTAMP_NTZ", "VALID_FOR_START_DATE_TIME": "n.ISSUE_DATE::TIMESTAMP_NTZ",
         "ISSUER_ID": sid("CD_ORG", "2")},
        label="social security numbers (NISS) of SnowTelco's care staff and account managers"))

    # --- number portability: ANACOM's rules ------------------------------------------------------------
    s.append(Entity(
        "MARKET_SALES.NUMBER_PORTABILITY_POLICY_RULE", f"{W}.W_PORT_RULE r", sid("CD_PORT_RULE", "r.RULE_K"),
        {"RANGE_INTERVAL": "r.RANGE_INTERVAL", "VALUE_TO": "r.VALUE_TO", "VERSION": "'Regulamento n.º ' || r.REGIME",
         "NUMBER_PORTABILITY_POLICY_RULE.STATUS": "IFF(r.VALID_TO <= '<% end_date %>'::DATE, 'Revogada', 'Em vigor')",
         "NUMBER_PORTABILITY_POLICY_RULE.VALID_FOR_START_DATE_TIME": "r.VALID_FROM::TIMESTAMP_NTZ",
         "NUMBER_PORTABILITY_POLICY_RULE.VALID_FOR_END_DATE_TIME": "r.VALID_TO::TIMESTAMP_NTZ",
         "POLICY_RULE_SPEC_ID": sid("POL_RULE_SPEC", "1"), "POLICY_SET_SPEC_ID": sid("POL_RULE_SPEC", "1"),
         "HAS_SUB_RULES": "FALSE", "IS_CNF": "TRUE", "IS_MANDATORY_EVALUATION": "TRUE", "USAGE": "'Portabilidade de números'",
         "KEY_WORDS": "r.BASIS", "ROOT_ENTITY.ID": "r.CODE", "ROOT_ENTITY.NAME": "r.NAME",
         "ROOT_ENTITY.DESCRIPTION": "r.DESCRIPTION || ' (' || r.BASIS || ')'"},
        label="number portability rules (Regulamento 58/2005 until 8 Nov 2025, Regulamento 38/2025 from 9 Nov 2025)"))

    # --- the requests that did not go through -----------------------------------------------------------
    att = f"""(SELECT a.*, r.NAME AS GROUND, COALESCE(d.REQUEST_DATE, a.REQ_DATE) AS NEXT_REQ_DATE FROM {W}.W_PORT_ATTEMPT a
 LEFT JOIN {W}.W_PORT_RULE r ON r.CODE = CASE a.OUTCOME WHEN 'RECUSA_DADOS' THEN 'PORT-58-RECUSA-DADOS' WHEN 'RECUSA_CVP' THEN 'PORT-38-RECUSA-D'
                                        WHEN 'RECUSA_ALTERACAO' THEN 'PORT-38-RECUSA-B' WHEN 'RECUSA_MSN_DDI' THEN 'PORT-38-RECUSA-E' END
 LEFT JOIN {W}.W_PORT_DELAY d ON d.LINE_N = a.LINE_N AND d.DIR_K = a.DIR_K) a"""
    for leaf, direction in (("NUMBER_PORT_IN_REQUEST", "IN"), ("NUMBER_PORT_OUT_REQUEST", "OUT")):
        s.append(Entity(
            leaf, att, sid("CD_PORT_REQUEST", "a.LINE_SEQ * 10 + a.DIR_K"),
            {"NUMBER_PORTABILITY_REQUEST.NAME": ("'Portabilidade de entrada (doador: ' || a.OTHER_OPERATOR || ')'" if direction == "IN"
                                                 else "'Portabilidade de saída (recetor: ' || a.OTHER_OPERATOR || ')'"),
             # never scheduled to completion: no programme date (the semantic layer's ports are the requests with one)
             "SOURCE": "a.OTHER_OPERATOR", "TELEPHONY_TYPE": "IFF(a.LINE_TYPE = 'MOBILE', 'Móvel', 'Fixo')", "VERSION": "'1'",
             "RESOURCE_NUMBER_ID": sid("NUMBER", "a.LINE_SEQ"),
             "BUSINESS_INTERACTION.ID": "'PORT-' || TO_VARCHAR(a.SUBMIT_TS, 'YYYYMMDD') || '-' || a.LINE_SEQ || '-A1'",
             "BUSINESS_INTERACTION.START_DATE": "a.SUBMIT_TS", "BUSINESS_INTERACTION.END_DATE": "COALESCE(a.CANCELLED_TS, a.ANSWER_TS)",
             "BUSINESS_INTERACTION.STATUS": "IFF(a.OUTCOME = 'DESISTENCIA', 'Cancelado', 'Recusado')",
             "BUSINESS_INTERACTION.DESCRIPTION": (f"'{'Entrada' if direction == 'IN' else 'Saída'} do número ' || a.PHONE_NUMBER || ' - ' || "
                                                  "IFF(a.OUTCOME = 'DESISTENCIA', 'cancelado por desistência do titular', 'recusado: ' || a.GROUND) "
                                                  "|| '; novo pedido em ' || TO_VARCHAR(a.NEXT_REQ_DATE, 'YYYY-MM-DD')")},
            where=f"a.DIRECTION = '{direction}'", label=f"refused or withdrawn port-{direction.lower()} requests"))

    # --- every request's steps, and the rules it followed -----------------------------------------------
    s.append(Entity(
        "RESOURCE.NUMBER_PORTABILITY_ROLE", STEPS, sid("CD_PORT_ROLE", "s.REQ_N * 100 + s.ATTEMPT * 10 + s.STEP_K"),
        {"PORTABILITY_STATUS": "s.STATUS", "NUMBER_PORTABILITY_REQUEST_ID": request_id("s.ATTEMPT", "s.REQ_N"),
         "RESOURCE_ID": sid("NUMBER", "s.LINE_SEQ"),
         "ENTITY_ID": f"IFF(s.ACTOR = 'SNOWTELCO', {sid('SERVICE_PROVIDER', '1')}, {sid('PARTNER_ROLE', 's.ACTOR_ORG_N')})",
         "ROOT_ENTITY.ID": "'NPR-' || s.REQ_N || '-' || s.ATTEMPT || s.STEP_K", "ROOT_ENTITY.NAME": STEP_NAMES,
         "ROOT_ENTITY.DESCRIPTION": "TO_VARCHAR(s.STEP_TS, 'YYYY-MM-DD HH24:MI') || ' | ' || IFF(s.ACTOR = 'SNOWTELCO', 'SnowTelco', s.ACTOR) "
                                    "|| COALESCE(' | ' || s.RULE_NAME || ' (' || s.RULE_BASIS || ')', '') || COALESCE(' | ' || s.DETAIL, '')"},
        label="portability request steps (submitted, validated, scheduled, completed, refused, cancelled, late, rescheduled, "
              "compensated, reimbursed)"))
    s.append(Link(
        "RESOURCE.PORTABILITY_REQUEST_POLICY_RULE", REQUEST_RULES,
        {"PORTABILITY_REQUEST_POLICY_RULE_ID": sid("CD_PORT_REQ_RULE", "x.REQ_N * 100 + x.ATTEMPT * 10 + x.J"),
         "NUMBER_PORTABILITY_REQUEST_ID": request_id("x.ATTEMPT", "x.REQ_N"),
         "NUMBER_PORTABILITY_POLICY_RULE_ID": sid("CD_PORT_RULE", "x.RULE_K")},
        label="portability request -> the rules it followed (deadline, CVP, refusal ground, withdrawal or compensation)"))

    # --- compensations SnowTelco paid its holders: late ports and failed installation visits ------------
    s.append(Entity(
        "CUSTOMER_PAYMENT", COMPENSATIONS, sid("CD_PORT_COMP", "c.COMP_N"),
        {"CUSTOMER_PAYMENT.PAYMENT_METHOD_ID": sid("PAYMENT_METHOD", "c.CUST_N"),
         "PARTY_PAYMENT.PAYMENT_METHOD_ID": sid("PAYMENT_METHOD", "c.CUST_N"),
         "CUSTOMER_ID": sid("CUSTOMER", "c.CUST_N"),
         "AMOUNT": "c.AMOUNT", "AMOUNT_CURRENCY": "'EUR'", "REMAINING_AMOUNT": "0", "REMAINING_AMOUNT_CURRENCY": "'EUR'",
         "PARTY_PAYMENT.DATE": "c.PAY_DATE::TIMESTAMP_NTZ",
         "PARTY_PAYMENT.DESCRIPTION": "IFF(c.KIND = 'ATRASO', 'Compensação por atraso na portabilidade (' || IFF(c.NUMBERS = 1, '1 número', c.NUMBERS || ' números') "
                                      "|| ' x ' || IFF(c.DAYS_LATE = 1, '1 dia', c.DAYS_LATE || ' dias') || ')', "
                                      "'Compensação por intervenção agendada não cumprida') || ', pedido ' || c.REQUEST_REF || ' (' || c.BASIS || '): ' || c.PAY_VIA",
         "DIRECTION": "'Pagamento'", "PARTY_PAYMENT.ID": "c.PAYMENT_NO", "PARTY_PAYMENT.STATUS": "'Confirmado'",
         "PARTY_ROLE_ID": sid("CUSTOMER", "c.CUST_N"), "PARTY_ROLE_ID_2": sid("SERVICE_PROVIDER", "1"),
         "BANK_ACCOUNT_ID": f"IFF(c.PAYMENT_METHOD = 'DEBITO_DIRETO', {sid('BANK_ACCOUNT', 'c.CUST_N')}, NULL)"},
        label="compensations paid to holders (late ports, failed installation visits)"))
    s.append(Link(
        "CUSTOMER_PAYMENT_MADE_TO_CUST_ACC", COMPENSATIONS,
        {"CUSTOMER_BILLING_ACCOUNT2_ID": sid("BILLING_ACCOUNT", "c.ACCOUNT_N"), "CUSTOMER_PAYMENT_ID": sid("CD_PORT_COMP", "c.COMP_N")},
        where="c.ACCOUNT_N IS NOT NULL", label="compensation -> the holder's billing account"))

    # --- named users of mobile lines -------------------------------------------------------------------
    s.append(Entity(
        "INDIVIDUAL", PERSON_USERS, USER_PERSON,
        {"PARTY.ID": "'UTL-' || u.USER_N", "PARTY.VALID_FOR_START_DATE_TIME": "u.VALID_FROM::TIMESTAMP_NTZ",
         "GENDER": "IFF(u.GENDER = 'F', 'Feminino', 'Masculino')"},
        label="named users of mobile lines (people)"))
    s.append(Entity(
        "INDIVIDUAL_NAME", PERSON_USERS, sid("CD_USER_NAME", "u.USER_N"),
        {"INDIVIDUAL_ID": USER_PERSON, "PARTY_ID": USER_PERSON, "LANGUAGE_ID": sid("LANGUAGE", "1"),
         "GIVEN_NAMES": "u.GIVEN1", "FAMILY_NAMES": "u.FAMILY_MOTHER || ' ' || u.FAMILY_FATHER", "PREFERRED_GIVEN_NAME": "u.GIVEN1",
         "FORMATTED_NAME": "u.FULL_NAME", "FORM_OF_ADDRESS": "IFF(u.GENDER = 'F', 'Sra.', 'Sr.')",
         "PARTY_NAME.VALID_FOR_START_DATE_TIME": "u.VALID_FROM::TIMESTAMP_NTZ"},
        label="named users' names"))
    user_role = {"PARTY_ROLE_SPECIFICATION_ID": USER_SPEC, "ENTITY_SPECIFICATION_ID": USER_SPEC,
                 "PARTY_ROLE.STATUS": "IFF(u.VALID_TO IS NULL, 'Ativo', 'Cessado')",
                 "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "u.VALID_FROM::TIMESTAMP_NTZ",
                 "PARTY_ROLE.VALID_FOR_END_DATE_TIME": "u.VALID_TO::TIMESTAMP_NTZ", "ROOT_ENTITY.ID": "'UTL-' || u.USER_N"}
    s.append(Entity(
        "PRODUCT.PRODUCT_USER", PERSON_USERS, sid("CD_PRODUCT_USER", "u.USER_N"),
        dict(user_role, **{
            "PARTY_ID": USER_PERSON,
            # the employee's cost centre (corporate and public accounts), else the company; none on a family card
            "ORGANIZATION_ID": f"CASE WHEN u.CC_ORG_N IS NOT NULL THEN {sid('ORG', 'u.CC_ORG_N')} "
                               f"WHEN u.KIND = 'COLABORADOR' AND u.IS_ORGANIZATION THEN {sid('ORG', 'u.CUST_N')} END",
            "ROOT_ENTITY.NAME": "u.FULL_NAME",
            "ROOT_ENTITY.DESCRIPTION": "IFF(u.KIND = 'FAMILIAR', 'Utilizador do cartão adicional ', 'Utilizador da linha ') || COALESCE(u.PHONE_NUMBER, '') "
                                       "|| COALESCE(' | ' || u.CC_NAME, '')"}),
        label="named users of business lines and additional cards (product users)"))
    s.append(Entity(
        "PRODUCT.PRODUCT_USER", CC_USERS, sid("CD_PRODUCT_USER", "u.USER_N"),
        dict(user_role, **{
            "PARTY_ID": sid("ORG", "u.CC_ORG_N"), "ORGANIZATION_ID": sid("ORG", "u.CC_ORG_N"),
            "ROOT_ENTITY.NAME": "u.CC_NAME",
            "ROOT_ENTITY.DESCRIPTION": "'Centro de custo que usa ' || u.CARDS || ' cartões IoT'"}),
        label="cost centres using IoT cards (product users)"))
    s.append(Link(
        "PRODUCT.NETWORK_PRODUCT_USED_BY", f"{W}.W_LINE_USER u",
        {"NETWORK_PRODUCT_ID": sid("PRODUCT", "u.LINE_SEQ"), "PRODUCT_USER_ID": sid("CD_PRODUCT_USER", "u.USER_N")},
        label="mobile line -> its named users"))
    return s


def _values(rows: list) -> str:
    """Rows as a VALUES list (text quoted, numbers as they are)."""
    def lit(v) -> str:
        return str(v) if isinstance(v, (int, float)) else "'" + str(v).replace("'", "''") + "'"
    return ", ".join("(" + ", ".join(lit(v) for v in r) + ")" for r in rows)


def checks() -> str:
    """Warn-only storyline checks (V_RESULT) on what this module loaded, read from SID."""
    return f"""
-- Every trouble ticket names what it concerns; surveys of contacts resolved first time score higher.
INSERT INTO {W}.V_RESULT
WITH t AS (
  SELECT COUNT(*) AS TICKETS, COUNT(c.TROUBLE_TICKET_ID) AS WITH_ITEM
  FROM SID_CORE.COMMON.TROUBLE_TICKET t
  LEFT JOIN (SELECT DISTINCT TROUBLE_TICKET_ID FROM SID_CORE.COMMON.TROUBLE_TICKET_COMPRISED_OF) c ON c.TROUBLE_TICKET_ID = t.TROUBLE_TICKET_ID
  WHERE t._SOURCE_SYSTEM = 'SNOWTELCO_SYNTH'
)
SELECT 'STORY', 'Trouble tickets with an item = ' || WITH_ITEM || ' of ' || TICKETS, IFF(WITH_ITEM = TICKETS, 'OK', 'WARN'),
       'every ticket names its line, service or device', CURRENT_TIMESTAMP()::TIMESTAMP_NTZ
FROM t;

INSERT INTO {W}.V_RESULT
WITH a AS (
  SELECT m.VALUE::INT AS CSAT, s.RESOLVED_FIRST_CONTACT
  FROM SID_CORE.COMMON.METRIC_MEASURE m
  JOIN {W}.W_SURVEY_RESPONSE s ON {sid('CD_SURVEY', 's.CONTACT_N * 10 + 1')} = m.METRIC_MEASURE_ID
  WHERE m.METRIC_DEF_MEASURE_ID = {sid('METRIC_DEF_MEASURE', f'{SURVEY_BLOCK} + 1')}
)
SELECT 'STORY', 'Chat rating: ' || ROUND(AVG(IFF(RESOLVED_FIRST_CONTACT, CSAT, NULL)), 2) || ' resolved first time, '
       || ROUND(AVG(IFF(NOT RESOLVED_FIRST_CONTACT, CSAT, NULL)), 2) || ' not',
       IFF(AVG(IFF(RESOLVED_FIRST_CONTACT, CSAT, NULL)) > AVG(IFF(NOT RESOLVED_FIRST_CONTACT, CSAT, NULL)) + 0.5, 'OK', 'WARN'),
       'resolved contacts score at least half a point higher', CURRENT_TIMESTAMP()::TIMESTAMP_NTZ
FROM a;

-- Every compensation SnowTelco paid for a late port or a failed installation visit is a payment, and the
-- requests that gave rise to one follow its rule.
INSERT INTO {W}.V_RESULT
WITH w AS (
  SELECT COUNT(*) AS N, SUM(AMOUNT) AS EUR FROM {W}.W_PORT_COMPENSATION WHERE IS_PAID
), p AS (
  SELECT COUNT(*) AS N, SUM(pp.AMOUNT) AS EUR
  FROM SID_CORE.ENGAGED_PARTY.PARTY_PAYMENT pp
  JOIN {W}.W_PORT_COMPENSATION c ON {sid('CD_PORT_COMP', 'c.COMP_N')} = pp.PARTY_PAYMENT_ID
), r AS (
  SELECT COUNT(DISTINCT d.GROUP_N) AS OWED, COUNT(DISTINCT IFF(x.NUMBER_PORTABILITY_REQUEST_ID IS NOT NULL, d.GROUP_N, NULL)) AS LINKED
  FROM {W}.W_PORT_DELAY d
  JOIN {W}.W_PORT_RULE pr ON pr.CODE = d.COMP_RULE_CODE
  LEFT JOIN SID_CORE.RESOURCE.PORTABILITY_REQUEST_POLICY_RULE x
    ON x.NUMBER_PORTABILITY_REQUEST_ID = {sid('PORT_REQUEST', 'd.REQ_N')} AND x.NUMBER_PORTABILITY_POLICY_RULE_ID = {sid('CD_PORT_RULE', 'pr.RULE_K')}
)
SELECT 'STORY', 'Port compensations paid = ' || p.N || ' of ' || w.N || ' (EUR ' || COALESCE(p.EUR, 0) || ' of ' || COALESCE(w.EUR, 0)
       || '); late or rescheduled requests owing one linked to its rule = ' || r.LINKED || ' of ' || r.OWED,
       IFF(p.N = w.N AND COALESCE(p.EUR, 0) = COALESCE(w.EUR, 0) AND r.LINKED = r.OWED, 'OK', 'WARN'),
       'every compensation is paid as a customer payment and its request follows the compensation rule', CURRENT_TIMESTAMP()::TIMESTAMP_NTZ
FROM w, p, r;
"""
