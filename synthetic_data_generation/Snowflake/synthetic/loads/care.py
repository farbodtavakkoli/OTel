"""Customer care: SnowTelco's contact centre and its outsourcer, Atalaia Contact. The queue
teams (workforce organisation roles of SnowTelco or of the outsourcer) with their opening
hours; the agents and supervisors (people, names, staff badges, customer service
representative and workforce employee roles, SnowTelco staff as service provider employees),
their skills and team pools; every shift, training day, leave and absence as a calendar entry
in the team's schedule, with the agent's reservation for each shift; SnowTelco staff pay by
month and component; the outsourcer's monthly invoices and their payment; the agent who
handled each call, chat, e-mail and telemarketing call, the attempts of each call and the
callbacks; who decided each contested bill and approved its goodwill credit, and who answered
each written complaint; and each agent's month as performance indicators."""
from __future__ import annotations

from sidload import Entity, Link

from .catalog import vals
from .engagement import party_sid
from .fulfilment import summer_time
from .ids import W, q, register, sid
from .usage import measure_rows

register("care", {
    "CC_ROLE_SPEC": 650, "CC_REP": 651, "CC_SP_EMPLOYEE": 652, "CC_BADGE": 653, "CC_POOL": 654, "CC_POOL_MEMBER": 655,
    "CC_SCHEDULE": 656, "CC_SHIFT": 657, "CC_ENTRY": 658, "CC_TEMPORAL": 659, "CC_PARTICIPATION": 660,
    "CC_PAY_GROUP": 661, "CC_PAY_RANGE": 662, "CC_PAY_SPEC": 663, "CC_PAY_COMPONENT_SPEC": 664, "CC_PAY": 665,
    "CC_PAY_COMPONENT": 666, "CC_CALLBACK": 667, "CC_CALLBACK_MEANS": 668, "CC_CALLBACK_ITEM": 669, "CC_ATTEMPT": 670,
    "CC_CI_ROLE": 671, "CC_BI_ROLE": 672, "CC_PERF": 673, "CC_PERF_IND": 674, "CC_PERF_IND_SPEC": 675,
    "CC_PERF_IND_GROUP": 676,
})

STAFF = 300000            # local numbers of care staff among the staff persons and employee roles
BPO_ORG = 300             # the outsourcer among the external organisations (02_world_98)
TEAM = "300 + {k}"        # queue teams among the workforce organisation roles (300 is the outsourcer itself)

ROLE_SPECS = [  # n, code, name, description
    (1, "ASSIST-CC", "Assistente de apoio ao cliente", "Atende chamadas, chats, e-mails ou reclamações de uma fila do contact center"),
    (2, "SUPERV-CC", "Supervisor de contact center",
     "Coordena uma equipa de assistentes (cerca de 11), aprova bonificações até 30 EUR e acompanha os indicadores da fila"),
    (3, "EQUIPA-CC", "Equipa de atendimento", "Fila de atendimento com o seu horário, competências e assistentes"),
    (4, "PRESTADOR-CC", "Prestador de serviços de contact center", "Empresa subcontratada que atende clientes por conta da SnowTelco"),
    (5, "COLAB-SNOWTELCO", "Colaborador SnowTelco", "Trabalhador da SnowTelco com contrato de trabalho"),
    (6, "COLAB-PRESTADOR-CC", "Colaborador de prestador de contact center", "Trabalhador da empresa subcontratada de contact center"),
]
# Queue skills: skill specification 10 + QUEUE_K (catalog 2), and 20 for service in English.
QUEUE_SKILLS = [  # queue k, name
    (1, "Atendimento - faturação e pagamentos"), (2, "Atendimento - apoio técnico e avarias"),
    (3, "Atendimento - comercial e tarifários"), (4, "Atendimento - retenção de clientes"), (5, "Atendimento - clientes empresariais"),
    (6, "Atendimento - chat e e-mail"), (7, "Tratamento de reclamações escritas"), (8, "Back office de faturação e contestações"),
    (9, "Televendas"),
]
PAY_COMPONENTS = [  # k, name, frequency, description
    (1, "Vencimento base", "Mensal", "Retribuição base mensal (a tempo parcial, proporcional às horas do contrato)"),
    (2, "Trabalho noturno", "Mensal", "Acréscimo de 25% sobre a retribuição horária nas horas entre as 22:00 e as 07:00"),
    (3, "Subsídio de refeição", "Mensal", "Valor diário por dia de trabalho ou de formação"),
    (4, "Subsídio de férias", "Anual", "Um mês de retribuição base, pago em junho"),
    (5, "Subsídio de Natal", "Anual", "Um mês de retribuição base, pago em novembro"),
]
AGENT_INDICATORS = [  # k, code, name, unit, derivation
    (1, "CC-TURNOS", "Turnos trabalhados", "n.º", "Turnos de atendimento no mês, incluindo trabalho suplementar"),
    (2, "CC-HORAS", "Horas em turno", "h", "Horas dos turnos, sem a pausa para refeição"),
    (3, "CC-CONTACTOS", "Chamadas atendidas", "n.º", "Chamadas atendidas e chamadas de retorno feitas"),
    (4, "CC-TAREFAS", "Outros contactos tratados", "n.º", "Chats, e-mails, reclamações, decisões e chamadas de televendas"),
    (5, "CC-TMO", "Tempo médio de atendimento", "s", "Duração média das chamadas atendidas (conversa, espera e pós-chamada)"),
    (6, "CC-OCUPACAO", "Taxa de ocupação", "%", "Tempo a tratar contactos a dividir pelas horas em turno, x 100"),
    (7, "CC-AUSENCIA", "Dias de ausência", "n.º", "Dias de ausência (doença ou outra) no mês"),
    (8, "CC-EXTRA", "Turnos em trabalho suplementar", "n.º", "Turnos feitos num dia de folga"),
]
AGENT_VALUES = [(1, "p.SHIFTS"), (2, "ROUND(p.SHIFT_H, 1)"), (3, "p.CALLS"), (4, "p.TASKS"),
                (5, "IFF(p.CALLS > 0, ROUND(p.AHT_S), NULL)"), (6, "IFF(p.SHIFT_H > 0, ROUND(p.OCCUPANCY_PCT, 1), NULL)"),
                (7, "p.ABSENCE_DAYS"), (8, "p.OVERTIME_SHIFTS")]

ISO = "'YYYY-MM-DD\"T\"HH24:MI:SS'"
HM = "'HH24:MI'"
END = "'<% end_date %>'"

PRELUDE = f"""
-- Load-time keys for customer care. Agents and supervisors hired by the last day of data, with
-- their name, team, site and seniority (years of service at the end of the data or when they left).
CREATE OR REPLACE TABLE {W}.L_CARE_AGENT AS
SELECT a.*, n.GIVEN1, COALESCE(NULLIF(n.FAMILY_MOTHER, n.FAMILY_FATHER) || ' ', '') || n.FAMILY_FATHER AS FAMILY_NAMES,
       qu.CODE AS QUEUE_CODE_, qu.NAME AS QUEUE_NAME, st.NAME AS SITE_NAME, LEFT(st.DICOFRE, 2)::INT AS AREA_N, m.MUNICIPALITY,
       DATEDIFF(month, a.HIRE_DATE, LEAST(COALESCE(a.LEAVE_DATE, {END}::DATE), {END}::DATE)) AS TENURE_M,
       CASE WHEN a.ROLE = 'SUPERVISOR' OR TENURE_M >= 48 THEN 'Sénior' WHEN TENURE_M < 12 THEN 'Júnior' ELSE 'Intermédio' END AS SKILL_LEVEL,
       IFF(a.LEAVE_DATE <= {END}::DATE, a.LEAVE_DATE, NULL) AS LEFT_ON,
       -- service in English: a quarter of agents, most supervisors (est.)
       {W}.SYN_U(a.AGENT_N, 'ccen') < IFF(a.ROLE = 'SUPERVISOR', 0.6, 0.25) AS SPEAKS_EN
FROM {W}.W_CARE_AGENT a
JOIN {W}.W_CARE_AGENT_NAME n ON n.AGENT_N = a.AGENT_N
JOIN {W}.W_CARE_QUEUE qu ON qu.QUEUE_K = a.QUEUE_K
JOIN {W}.W_CARE_SITE st ON st.SITE_K = a.SITE_K
JOIN {W}.W_MUNI m ON m.DICOFRE = st.DICOFRE
WHERE a.HIRE_DATE <= {END};
-- Team pools: one per queue and site.
CREATE OR REPLACE TABLE {W}.L_CARE_POOL AS
SELECT QUEUE_K * 10 + SITE_K AS POOL_N, QUEUE_K, SITE_K, ANY_VALUE(QUEUE_NAME) AS QUEUE_NAME, ANY_VALUE(SITE_NAME) AS SITE_NAME,
       ANY_VALUE(AREA_N) AS AREA_N, ANY_VALUE(EMPLOYER) AS EMPLOYER, COUNT(*) AS N_STAFF
FROM {W}.L_CARE_AGENT GROUP BY QUEUE_K, SITE_K;
-- Calendar entries: shifts, training days, leave and absences (days off are not entries).
CREATE OR REPLACE TABLE {W}.L_CARE_DAY AS
SELECT s.AGENT_N * 1000 + s.DAY_IDX AS ENTRY_N, s.*, a.STAFF_NO, a.QUEUE_NAME, a.QUEUE_K * 10 + a.SITE_K AS POOL_N,
       COALESCE(s.SHIFT_FROM, s.D::TIMESTAMP_NTZ) AS T_FROM, COALESCE(s.SHIFT_TO, DATEADD(day, 1, s.D)::TIMESTAMP_NTZ) AS T_TO,
       IFF({summer_time("s.D")}, '+01:00', '+00:00') AS UTC_OFFSET
FROM {W}.W_CARE_SHIFT s JOIN {W}.L_CARE_AGENT a ON a.AGENT_N = s.AGENT_N
WHERE s.STATUS <> 'FOLGA' AND s.D <= {END};
-- Pay slips of SnowTelco staff, with the latest monthly base pay as the current salary.
CREATE OR REPLACE TABLE {W}.L_CARE_PAY AS
SELECT p.*, p.AGENT_N * 100 + DATEDIFF(month, '2024-01-01', p.MONTH_START) AS PAY_N, a.STAFF_NO, IFF(a.ROLE = 'SUPERVISOR', 2, 1) AS SPEC_N,
       p.BASE_PAY + p.NIGHT_PAY + p.MEAL_PAY + p.SUBSIDY_PAY AS TOTAL
FROM {W}.W_CARE_PAY p JOIN {W}.L_CARE_AGENT a ON a.AGENT_N = p.AGENT_N;
-- The outsourcer's monthly invoice: issued on the fifth working day of the next month (est.),
-- VAT at 23%, paid by transfer at 30 days; the lines are hours by site and role.
CREATE OR REPLACE TABLE {W}.L_CARE_BPO_BILL AS
WITH m AS (
  SELECT MONTH_START, SUM(AMOUNT_NET) AS NET, SUM(HOURS) AS HOURS FROM {W}.W_CARE_BPO_INVOICE GROUP BY 1
), d AS (
  SELECT MONTH_START, D FROM {W}.W_CAL c JOIN (SELECT DISTINCT DATEADD(month, 1, MONTH_START) AS MONTH_START FROM m) x
    ON DATE_TRUNC(month, c.D) = x.MONTH_START AND c.IS_OFFICE_DAY
  QUALIFY ROW_NUMBER() OVER (PARTITION BY x.MONTH_START ORDER BY c.D) = 5
)
SELECT 2000000 + DATEDIFF(month, '2024-01-01', m.MONTH_START) AS SK, m.MONTH_START, m.NET::NUMBER(18, 2) AS NET,
       ROUND(m.NET * 0.23, 2)::NUMBER(18, 2) AS VAT, m.HOURS, d.D AS INVOICE_DATE, DATEADD(day, 30, d.D) AS DUE_DATE,
       IFF(DATEADD(day, 30, d.D) <= {END}::DATE, DATEADD(day, 30, d.D), NULL) AS PAID_DATE,
       'ATC FT ' || YEAR(d.D) || '/' || LPAD(MONTH(m.MONTH_START)::VARCHAR, 3, '0') AS NUMBER
FROM m JOIN d ON d.MONTH_START = DATEADD(month, 1, m.MONTH_START)
WHERE d.D <= {END}::DATE;
"""

AGENTS = f"{W}.L_CARE_AGENT a"
PERSON = sid("STAFF_PERSON", f"{STAFF} + a.AGENT_N")
EMPLOYER = f"IFF(a.EMPLOYER = 'SNOWTELCO', {sid('PROVIDER_PARTY', '1')}, {sid('EXT_ORG', str(BPO_ORG))})"
REP = "CC_REP"
QUEUES = f"{W}.W_CARE_QUEUE q"
HOURS_PT = ("CASE q.CODE WHEN 'TECNICO' THEN 'Todos os dias, 24 horas' "
            "WHEN 'EMPRESAS' THEN 'Dias úteis, ' || TO_VARCHAR(q.OPEN_MIN / 60, 'FM00') || ':00-' || TO_VARCHAR(q.CLOSE_MIN / 60, 'FM00') || ':00' "
            "WHEN 'RECLAMACOES' THEN 'Dias úteis, 09:00-18:00' WHEN 'BACKOFFICE' THEN 'Dias úteis, 09:00-18:00' "
            "ELSE 'Todos os dias, ' || TO_VARCHAR(q.OPEN_MIN / 60, 'FM00') || ':00-' || IFF(q.CLOSE_MIN = 1440, '24', TO_VARCHAR(q.CLOSE_MIN / 60, 'FM00')) "
            "|| ':00' END")
DAYS = f"{W}.L_CARE_DAY d"
WORKED = "d.STATUS IN ('TURNO', 'FORMACAO')"


def team(k: str) -> str:
    return sid("WF_ORG_ROLE", TEAM.format(k=k))


def specs() -> list:
    s: list = [PRELUDE]
    # --- people: names and staff badges ----------------------------------------------------------
    s.append(Entity(
        "INDIVIDUAL", AGENTS, PERSON,
        {"PARTY.ID": "a.STAFF_NO", "PARTY.VALID_FOR_START_DATE_TIME": "a.HIRE_DATE::TIMESTAMP_NTZ",
         "GENDER": "IFF(a.GENDER = 'F', 'Feminino', 'Masculino')",
         "ALIVE_DURING": "TO_VARCHAR(a.BIRTH_DATE, 'YYYY-MM-DD') || '/'",
         "SKILLS": "a.QUEUE_NAME || IFF(a.SPEAKS_EN, '; atendimento em inglês', '')"},
        label="contact-centre agents and supervisors (individuals)"))
    s.append(Entity(
        "INDIVIDUAL_NAME", AGENTS, sid("STAFF_PERSON_NAME", f"{STAFF} + a.AGENT_N"),
        {"INDIVIDUAL_ID": PERSON, "PARTY_ID": PERSON, "LANGUAGE_ID": sid("LANGUAGE", "1"),
         "GIVEN_NAMES": "a.GIVEN1", "FAMILY_NAMES": "a.FAMILY_NAMES", "PREFERRED_GIVEN_NAME": "a.GIVEN1",
         "FORMATTED_NAME": "a.GIVEN1 || ' ' || a.FAMILY_NAMES", "LEGAL_NAME": "a.GIVEN1 || ' ' || a.FAMILY_NAMES",
         "FORM_OF_ADDRESS": "IFF(a.GENDER = 'F', 'Sra.', 'Sr.')",
         "PARTY_NAME.VALID_FOR_START_DATE_TIME": "a.HIRE_DATE::TIMESTAMP_NTZ"},
        label="contact-centre staff names"))
    badge = {"INDIVIDUAL_ID": PERSON, "ISSUER_ID": EMPLOYER,
             "ISSUE_DATE": "a.HIRE_DATE::TIMESTAMP_NTZ", "VALID_FOR_START_DATE_TIME": "a.HIRE_DATE::TIMESTAMP_NTZ",
             "VALID_FOR_END_DATE_TIME": "a.LEFT_ON::TIMESTAMP_NTZ"}
    s.append(Entity(
        "EMPLOYEE_IDENTIFICATION", AGENTS, sid("CC_BADGE", "a.AGENT_N"), dict(badge, EMPLOYEE_NR="a.STAFF_NO"),
        where="a.EMPLOYER = 'SNOWTELCO'", label="SnowTelco staff badges"))
    # The outsourcer's agents are its staff, not SnowTelco's: contractor identifications (EMPLOYEE_IDENTIFICATION until V5).
    s.append(Entity(
        "CONTRACTOR_IDENTIFICATION", AGENTS, sid("CC_BADGE", "a.AGENT_N"), dict(badge, CONTRACTOR_NR="a.STAFF_NO"),
        where="a.EMPLOYER = 'BPO'", label="badges of the outsourcer's staff, issued by the outsourcer"))

    # --- roles: role specifications, the outsourcer, the queue teams, the staff ------------------------
    s.append(Entity(
        "PARTY_ROLE_SPECIFICATION", vals(["N", "CODE", "NAME", "DESCR"], ROLE_SPECS), sid("CC_ROLE_SPEC", "v.N"),
        {"STATUS": "'Ativo'", "ROOT_ENTITY.ID": "v.CODE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
        label="contact-centre role specifications"))
    s.append(Entity(
        "WORKFORCE_ORGANIZATION_ROLE", f"{W}.W_EXT_ORG o", sid("WF_ORG_ROLE", str(BPO_ORG)),
        {"ORGANIZATION_ROLE_NAME": q(ROLE_SPECS[3][2]), "PARTY_ID": sid("EXT_ORG", "o.ORG_N"), "ORGANIZATION_ID": sid("EXT_ORG", "o.ORG_N"),
         "PARTY_ROLE_SPECIFICATION_ID": sid("CC_ROLE_SPEC", "4"), "ENTITY_SPECIFICATION_ID": sid("CC_ROLE_SPEC", "4"),
         "PARTY_ROLE.STATUS": "'Ativo'", "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "o.SINCE_DATE::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'PST-CC-' || o.ORG_N", "ROOT_ENTITY.NAME": "o.LEGAL_NAME", "ROOT_ENTITY.DESCRIPTION": "o.SUPPLIES"},
        where=f"o.ORG_N = {BPO_ORG}", label="the contact-centre outsourcer (workforce organization role)"))
    s.append(Entity(
        "WORKFORCE_ORGANIZATION_ROLE", f"{QUEUES} CROSS JOIN (SELECT SINCE_DATE FROM {W}.W_EXT_ORG WHERE ORG_N = {BPO_ORG}) o",
        team("q.QUEUE_K"),
        {"ORGANIZATION_ROLE_NAME": "'Equipa de atendimento - ' || q.NAME",
         "PARTY_ID": f"IFF(q.EMPLOYER = 'SNOWTELCO', {sid('PROVIDER_PARTY', '1')}, {sid('EXT_ORG', str(BPO_ORG))})",
         "ORGANIZATION_ID": f"IFF(q.EMPLOYER = 'SNOWTELCO', {sid('PROVIDER_PARTY', '1')}, {sid('EXT_ORG', str(BPO_ORG))})",
         "PARTY_ROLE_SPECIFICATION_ID": sid("CC_ROLE_SPEC", "3"), "ENTITY_SPECIFICATION_ID": sid("CC_ROLE_SPEC", "3"),
         "PARTY_ROLE.STATUS": "'Ativo'", "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "o.SINCE_DATE::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'FILA-' || q.CODE", "ROOT_ENTITY.NAME": "q.NAME",
         "ROOT_ENTITY.DESCRIPTION": f"{HOURS_PT} || IFF(q.EMPLOYER = 'SNOWTELCO', ' | equipa SnowTelco (Lisboa)', ' | Atalaia Contact (Porto e Covilhã)')"},
        label="queue teams (workforce organization roles of SnowTelco or the outsourcer)"))
    role = {"PARTY_ID": PERSON, "ORGANIZATION_ID": EMPLOYER, "PARTY_ROLE.STATUS": "IFF(a.LEFT_ON IS NULL, 'Ativo', 'Cessado')",
            "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "a.HIRE_DATE::TIMESTAMP_NTZ", "PARTY_ROLE.VALID_FOR_END_DATE_TIME": "a.LEFT_ON::TIMESTAMP_NTZ",
            "ROOT_ENTITY.ID": "a.STAFF_NO"}
    s.append(Entity(
        "CUSTOMER_SERVICE_REPRESENTATIVE", AGENTS, sid(REP, "a.AGENT_N"),
        dict(role, PARTY_ROLE_SPECIFICATION_ID=sid("CC_ROLE_SPEC", "IFF(a.ROLE = 'SUPERVISOR', 2, 1)"),
             ENTITY_SPECIFICATION_ID=sid("CC_ROLE_SPEC", "IFF(a.ROLE = 'SUPERVISOR', 2, 1)"),
             **{"ROOT_ENTITY.NAME": "IFF(a.ROLE = 'SUPERVISOR', 'Supervisor', 'Assistente') || ' - ' || a.QUEUE_NAME",
                "ROOT_ENTITY.DESCRIPTION": "a.SITE_NAME || ' | contrato ' || LOWER(a.CONTRACT) || IFF(a.IS_PART_TIME, ' a tempo parcial (25 h)', ' a tempo inteiro (40 h)')"}),
        label="customer service representatives (agents and supervisors; ORGANIZATION_ID = the employer)"))
    s.append(Entity(
        "WORKFORCE_EMPLOYEE_ROLE", AGENTS, sid("WF_EMPLOYEE_ROLE", f"{STAFF} + a.AGENT_N"),
        dict(role, SKILL_LEVEL="a.SKILL_LEVEL",
             PARTY_ROLE_SPECIFICATION_ID=sid("CC_ROLE_SPEC", "IFF(a.EMPLOYER = 'SNOWTELCO', 5, 6)"),
             ENTITY_SPECIFICATION_ID=sid("CC_ROLE_SPEC", "IFF(a.EMPLOYER = 'SNOWTELCO', 5, 6)"),
             **{"ROOT_ENTITY.NAME": "IFF(a.EMPLOYER = 'SNOWTELCO', " + q(ROLE_SPECS[4][2]) + ", " + q(ROLE_SPECS[5][2]) + ")",
                "ROOT_ENTITY.DESCRIPTION": "a.QUEUE_NAME || ' | ' || a.SITE_NAME"}),
        label="contact-centre staff as employees (workforce employee roles)"))
    s.append(Entity(
        "SERVICE_PROVIDER_EMPLOYEE", f"{AGENTS} LEFT JOIN (SELECT AGENT_N, MAX_BY(BASE_PAY, MONTH_START) AS SALARY FROM {W}.L_CARE_PAY "
                                     "WHERE SUBSIDY_PAY = 0 GROUP BY 1) p ON p.AGENT_N = a.AGENT_N",
        sid("CC_SP_EMPLOYEE", "a.AGENT_N"),
        dict(role, EMPLOYEE_NR="a.STAFF_NO", CURRENT_SALARY="p.SALARY", CURRENT_SALARY_CURRENCY="'EUR'",
             PARTY_ROLE_SPECIFICATION_ID=sid("CC_ROLE_SPEC", "5"), ENTITY_SPECIFICATION_ID=sid("CC_ROLE_SPEC", "5"),
             **{"ROOT_ENTITY.NAME": q(ROLE_SPECS[4][2]) + " || ' - ' || a.QUEUE_NAME", "ROOT_ENTITY.DESCRIPTION": "a.SITE_NAME"}),
        where="a.EMPLOYER = 'SNOWTELCO'", label="SnowTelco's own contact-centre staff (service provider employees, current base pay)"))

    # --- skills -----------------------------------------------------------------------------------------
    s.append(Link("SKILL_CATALOG", "(SELECT 1 AS N) x", {"SKILL_CATALOG_ID": sid("SKILL_CATALOG", "2")},
                  label="contact-centre skill catalog"))
    skills = vals(["K", "NAME"], QUEUE_SKILLS + [(10, "Atendimento em inglês")])
    s.append(Link("SKILL_SPECIFICATION", skills,
                  {"SKILL_SPECIFICATION_ID": sid("SKILL_SPEC", "10 + v.K"), "SKILL_CATALOG_ID": sid("SKILL_CATALOG", "2")},
                  label="contact-centre skill specifications (one per queue, and English)"))
    held = f"""(SELECT a.AGENT_N, a.QUEUE_K AS K, TRUE AS REQUIRED FROM {AGENTS}
 UNION ALL SELECT a.AGENT_N, 10, FALSE FROM {AGENTS} WHERE a.SPEAKS_EN) k"""
    s.append(Link("SKILL", held,
                  {"SKILL_ID": sid("SKILL", f"{STAFF * 10} + k.AGENT_N * 100 + k.K"), "PARTY_ID": sid("STAFF_PERSON", f"{STAFF} + k.AGENT_N"),
                   "SKILL_SPEC_ID": sid("SKILL_SPEC", "10 + k.K")},
                  label="skills held by each agent (the queue's, English)"))
    s.append(Link("PARTY_ROLE_IMPLIES_SKILL", held,
                  {"PARTY_ROLE_ID": sid(REP, "k.AGENT_N"), "SKILL_ID": sid("SKILL", f"{STAFF * 10} + k.AGENT_N * 100 + k.K")},
                  label="representative -> skills"))
    s.append(Link("PARTY_ROLE_REQUIRES_SKILL", held,
                  {"SKILL_SPEC_ID": sid("SKILL_SPEC", "10 + k.K"), "PARTY_ROLE_ID": sid("WF_EMPLOYEE_ROLE", f"{STAFF} + k.AGENT_N")},
                  where="k.REQUIRED", label="the skill each agent's queue requires"))

    # --- schedules: each queue's opening hours, the calendar its shifts are entries of ----------------
    s.append(Entity(
        "WORK_SCHEDULE", QUEUES, sid("CC_SCHEDULE", "q.QUEUE_K"),
        {"GRANULARITY": "30", "WORKFORCE_ORGANIZATION_ROLE_ID": team("q.QUEUE_K"), "CALENDRICAL_SYSTEM": "'Gregoriano'",
         "DESCRIPTION": f"'Escala de ' || q.NAME || ': ' || {HOURS_PT} || '; turnos de 8 h com 1 h de pausa para refeição (5 h a tempo parcial)'",
         "ID": "'ESCALA-' || q.CODE", "CALENDAR_OWNER_ID": team("q.QUEUE_K")},
        label="queue schedules (opening hours; 30-minute planning intervals)"))
    s.append(Link("CALENDAR_TIME_ZONE", QUEUES,
                  {"CALENDAR_ID": sid("CC_SCHEDULE", "q.QUEUE_K"), "TIME_ZONE_ID": sid("FUL_TIME_ZONE", "1")},
                  label="queue schedule -> time zone (Europe/Lisbon)"))

    # --- team pools ------------------------------------------------------------------------------------------
    pools = f"{W}.L_CARE_POOL p"
    s.append(Entity("WORKFORCE_EMPLOYEE_POOL", pools, sid("CC_POOL", "p.POOL_N"),
                    {"IS_WF_SUPPLIER_EMPLOYEE_POOL": "IFF(p.EMPLOYER = 'BPO', 'Sim', 'Não')"},
                    label="team pools (queue x site)"))
    s.append(Link("WF_ORGANIZATION_DEFINES_WF_EMPLOYEE_POOLS", pools,
                  {"WORKFORCE_EMPLOYEE_POOL_ID": sid("CC_POOL", "p.POOL_N"), "WORKFORCE_ORGANIZATION_ROLE_ID": team("p.QUEUE_K")},
                  label="queue team -> its pools"))
    s.append(Link("PROJECT_RESOURCE_POOL_INVOLVES", pools,
                  {"PLACE_ID": sid("FF_AREA", "p.AREA_N"), "PROJECT_RESOURCE_POOL_ID": sid("CC_POOL", "p.POOL_N")},
                  label="team pool -> district of its site"))
    s.append(Entity(
        "WORKFORCE_EMPLOYEE_POOL_ASSIGNMENT", AGENTS, sid("CC_POOL_MEMBER", "a.AGENT_N"),
        {"WORKFORCE_EMPLOYEE_POOL_ID": sid("CC_POOL", "a.QUEUE_K * 10 + a.SITE_K"),
         "WORKFORCE_EMPLOYEE_ROLE_ID": sid("WF_EMPLOYEE_ROLE", f"{STAFF} + a.AGENT_N"),
         "POOL_ASSIGNMENT_RESTRICTION": "a.QUEUE_NAME || ' - ' || a.SITE_NAME",
         "VALID_FOR_START_DATE_TIME": "a.HIRE_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "a.LEFT_ON::TIMESTAMP_NTZ"},
        label="agent -> team pool"))

    # --- the roster: shifts and training as calendar events, leave and absence as special work periods ---
    s.append(Entity(
        "SIMPLE_TEMPORAL_EXPRESSION", DAYS, sid("CC_TEMPORAL", "d.ENTRY_N"),
        {"TIME_PERIOD": f"TO_VARCHAR(d.T_FROM, {ISO}) || d.UTC_OFFSET || '/' || TO_VARCHAR(d.T_TO, {ISO}) || d.UTC_OFFSET",
         "CALENDRICAL_SYSTEM": "'Gregoriano'", "TIME_ZONE_ID": sid("FUL_TIME_ZONE", "1")},
        label="roster entry periods"))
    entry = {"CALENDAR_ENTRY.STATUS": "'CONFIRMED'", "ACCESS_CLASSIFICATION": "'PRIVATE'", "IS_RVSP_REQUESTED": "FALSE", "VERSION_NR": "'1'",
             "CALENDAR_ID": sid("CC_SCHEDULE", "d.QUEUE_K"), "TEMPORAL_EXPRESSION_ID": sid("CC_TEMPORAL", "d.ENTRY_N"),
             "SIMPLE_TEMPORAL_EXPRESSION_ID": sid("CC_TEMPORAL", "d.ENTRY_N"),
             "VALID_FOR_START_DATE_TIME": "d.T_FROM", "VALID_FOR_END_DATE_TIME": "d.T_TO",
             # the roster is published two weeks ahead (est.); absences are recorded on the day
             "CREATION_DATE": "IFF(d.STATUS = 'AUSENCIA', d.D::TIMESTAMP_NTZ, DATEADD(day, -14, d.D)::TIMESTAMP_NTZ)"}
    s.append(Entity(
        "CALENDAR_EVENT", DAYS, sid("CC_ENTRY", "d.ENTRY_N"),
        dict(entry, **{"CALENDAR_ENTRY.ID": "IFF(d.STATUS = 'TURNO', 'TRN-', 'FOR-') || d.STAFF_NO || '-' || TO_VARCHAR(d.D, 'YYYYMMDD')",
                       "SUMMARY": f"IFF(d.STATUS = 'TURNO', 'Turno ' || TO_VARCHAR(d.SHIFT_FROM, {HM}) || '-' || TO_VARCHAR(d.SHIFT_TO, {HM}), "
                                  "'Formação inicial') || IFF(d.OVERTIME, ' (trabalho suplementar)', '')",
                       "DESCRIPTION": f"d.QUEUE_NAME || COALESCE(' | pausa ' || TO_VARCHAR(d.BREAK_FROM, {HM}) || '-' || TO_VARCHAR(d.BREAK_TO, {HM}), '')",
                       "FREEBUSY_TYPE": "'BUSY'"}),
        where=WORKED, label="shifts and training days (calendar events in the queue's schedule)"))
    s.append(Entity(
        "SPECIAL_WORK_PERIOD", DAYS, sid("CC_ENTRY", "d.ENTRY_N"),
        dict(entry, **{"IS_WORKING_PERIOD": "FALSE", "PERIOD": "TO_VARCHAR(d.D, 'YYYY-MM-DD') || '/' || TO_VARCHAR(DATEADD(day, 1, d.D), 'YYYY-MM-DD')",
                       "CALENDAR_ENTRY.ID": "IFF(d.STATUS = 'FERIAS', 'FER-', 'AUS-') || d.STAFF_NO || '-' || TO_VARCHAR(d.D, 'YYYYMMDD')",
                       "SUMMARY": "IFF(d.STATUS = 'FERIAS', 'Férias', 'Ausência (doença ou outro motivo)')",
                       "DESCRIPTION": "d.QUEUE_NAME", "FREEBUSY_TYPE": "'BUSY-UNAVAILABLE'"}),
        where="NOT " + WORKED, label="leave and absence days (special work periods)"))
    s.append(Link("CALENDAR_ENTRY_PARTICIPATION", DAYS,
                  {"CALENDAR_ENTRY_PARTICIPATION_ID": sid("CC_PARTICIPATION", "d.ENTRY_N"),
                   "PARTICIPATION_TYPE": "'ATTENDEE'", "REQUESTED_PARTICIPATION": "'REQ-PARTICIPANT'",
                   "RESPONDED_PARTICIPATION": "'ACCEPTED'",
                   "CALENDAR_ENTRY_ID": sid("CC_ENTRY", "d.ENTRY_N"), "PARTY_ROLE_ID": sid(REP, "d.AGENT_N"),
                   "SENDER_ID": team("d.QUEUE_K")},
                  label="roster entry -> the agent (set by the queue team)"))
    s.append(Link(
        "WORKFORCE_EMPLOYEE_RESERVATION", DAYS,
        {"WORKFORCE_EMPLOYEE_RESERVATION_ID": sid("CC_SHIFT", "d.ENTRY_N"),
         "VALID_FOR_START_DATE_TIME": "d.T_FROM", "VALID_FOR_END_DATE_TIME": "d.T_TO",
         "CALENDAR_ENTRY_ID": sid("CC_ENTRY", "d.ENTRY_N"), "WORKFORCE_EMPLOYEE_ROLE_ID": sid("WF_EMPLOYEE_ROLE", f"{STAFF} + d.AGENT_N"),
         "WORKFORCE_EMPLOYEE_POOL_ID": sid("CC_POOL", "d.POOL_N")},
        where="d.STATUS = 'TURNO'", label="agent time reserved for each shift"))

    # --- pay of SnowTelco's own staff ------------------------------------------------------------------------
    s.append(Link("PAY_GROUP", "(SELECT 1 AS N) x",
                  {"PAY_GROUP_ID": sid("CC_PAY_GROUP", "1"), "ID": "'PROC-MENSAL'", "FREQUENCY": "'Mensal'",
                   "DESCRIPTION": "'Processamento salarial mensal da SnowTelco (14 pagamentos por ano)'"},
                  label="payroll group"))
    ranges = f"""(SELECT IFF(a.ROLE = 'SUPERVISOR', 2, 1) AS SPEC_N, MIN(p.BASE_PAY) AS MIN_PAY, AVG(p.BASE_PAY) AS AVG_PAY, MAX(p.BASE_PAY) AS MAX_PAY,
        MIN(p.MONTH_START) AS SINCE
 FROM {W}.L_CARE_PAY p JOIN {AGENTS} ON a.AGENT_N = p.AGENT_N
 WHERE NOT a.IS_PART_TIME AND p.SUBSIDY_PAY = 0 AND p.BASE_PAY > 0 AND p.MONTH_START > DATE_TRUNC(month, a.HIRE_DATE)
   AND (a.LEAVE_DATE IS NULL OR p.MONTH_START < DATE_TRUNC(month, a.LEAVE_DATE))
 GROUP BY 1) r"""
    s.append(Link("PAY_RANGE", ranges,
                  {"PAY_RANGE_ID": sid("CC_PAY_RANGE", "r.SPEC_N"), "ID": "IFF(r.SPEC_N = 2, 'ESC-SUPERV-CC', 'ESC-ASSIST-CC')",
                   "NAME": "IFF(r.SPEC_N = 2, 'Supervisores de contact center', 'Assistentes de apoio ao cliente') || ' (tempo inteiro)'",
                   "AMOUNT_PERIOD": "'Mês'", "MINIMUM_PAY": "ROUND(r.MIN_PAY, 2)", "MINIMUM_PAY_CURRENCY": "'EUR'",
                   "AVERAGE_PAY": "ROUND(r.AVG_PAY, 2)", "AVERAGE_PAY_CURRENCY": "'EUR'",
                   "MAXIMUM_PAY": "ROUND(r.MAX_PAY, 2)", "MAXIMUM_PAY_CURRENCY": "'EUR'"},
                  label="pay ranges (full-time base pay over the window)"))
    s.append(Link("PAY_SPECIFICATION", ranges,
                  {"PAY_SPECIFICATION_ID": sid("CC_PAY_SPEC", "r.SPEC_N"), "ID": "IFF(r.SPEC_N = 2, 'REM-SUPERV-CC', 'REM-ASSIST-CC')",
                   "NAME": "'Remuneração - ' || IFF(r.SPEC_N = 2, 'supervisor de contact center', 'assistente de apoio ao cliente')",
                   "VALID_FOR_START_DATE_TIME": "r.SINCE::TIMESTAMP_NTZ",
                   "PAY_GROUP_ID": sid("CC_PAY_GROUP", "1"), "PAY_RANGE_ID": sid("CC_PAY_RANGE", "r.SPEC_N")},
                  label="pay specifications (agents, supervisors)"))
    comps = vals(["K", "NAME", "FREQ", "DESCR"], PAY_COMPONENTS)
    s.append(Link("PAY_COMPONENT_SPECIFICATION", f"{comps} CROSS JOIN {ranges}",
                  {"PAY_COMPONENT_SPECIFICATION_ID": sid("CC_PAY_COMPONENT_SPEC", "r.SPEC_N * 10 + v.K"),
                   "ID": "IFF(r.SPEC_N = 2, 'SUP-', 'AST-') || v.K", "NAME": "v.NAME", "PAYMENT_FREQUENCY": "v.FREQ",
                   "AMOUNT_PERIOD": "IFF(v.K = 3, 'Dia', 'Mês')", "VALID_FOR_START_DATE_TIME": "r.SINCE::TIMESTAMP_NTZ",
                   "PAY_SPECIFICATION_ID": sid("CC_PAY_SPEC", "r.SPEC_N")},
                  label="pay component specifications (base, night work, meal allowance, holiday and Christmas subsidies)"))
    pay = f"{W}.L_CARE_PAY p"
    s.append(Link("EMPLOYEE_PAY", pay,
                  {"EMPLOYEE_PAY_ID": sid("CC_PAY", "p.PAY_N"), "AMOUNT": "ROUND(p.TOTAL, 2)", "AMOUNT_CURRENCY": "'EUR'",
                   "AM_OUT_PERIOD": "'Mês'", "ID": "'RV-' || p.STAFF_NO || '-' || TO_VARCHAR(p.MONTH_START, 'YYYYMM')",
                   "NAME": "'Recibo de vencimento ' || TO_VARCHAR(p.MONTH_START, 'YYYY-MM')",
                   "VALID_FOR_START_DATE_TIME": "p.MONTH_START::TIMESTAMP_NTZ",
                   "VALID_FOR_END_DATE_TIME": "DATEADD(second, -1, DATEADD(month, 1, p.MONTH_START)::TIMESTAMP_NTZ)",
                   "WORKFORCE_EMPLOYEE_ROLE_ID": sid("WF_EMPLOYEE_ROLE", f"{STAFF} + p.AGENT_N"),
                   "PAY_SPECIFICATION_ID": sid("CC_PAY_SPEC", "p.SPEC_N")},
                  where="p.TOTAL > 0", label="monthly pay slips of SnowTelco's contact-centre staff"))
    parts = f"""(SELECT p.*, c.K, c.NAME, CASE c.K WHEN 1 THEN p.BASE_PAY WHEN 2 THEN p.NIGHT_PAY WHEN 3 THEN p.MEAL_PAY
                                        WHEN 4 THEN IFF(MONTH(p.MONTH_START) = 6, p.SUBSIDY_PAY, 0)
                                        ELSE IFF(MONTH(p.MONTH_START) = 11, p.SUBSIDY_PAY, 0) END AS AMOUNT
 FROM {pay} CROSS JOIN (SELECT * FROM {comps}) c) p"""
    s.append(Link("EMPLOYEE_PAY_COMPONENT", parts,
                  {"EMPLOYEE_PAY_COMPONENT_ID": sid("CC_PAY_COMPONENT", "p.PAY_N * 10 + p.K"), "AMOUNT": "ROUND(p.AMOUNT, 2)",
                   "AMOUNT_CURRENCY": "'EUR'", "NAME": "p.NAME", "ID": "'RV-' || p.STAFF_NO || '-' || TO_VARCHAR(p.MONTH_START, 'YYYYMM') || '-' || p.K",
                   "VALID_FOR_START_DATE_TIME": "p.MONTH_START::TIMESTAMP_NTZ",
                   "EMPLOYEE_PAY_ID": sid("CC_PAY", "p.PAY_N"), "PAY_COMPONENT_SPECIFICATION_ID": sid("CC_PAY_COMPONENT_SPEC", "p.SPEC_N * 10 + p.K")},
                  where="p.AMOUNT > 0 AND p.TOTAL > 0", label="pay slip components"))

    # --- the outsourcer's monthly invoices, as settlements with SnowTelco paying ----------------------------
    s.append(Link("PARTY_SETTLEMENT_SPECIFICATION", f"(SELECT SINCE_DATE FROM {W}.W_EXT_ORG WHERE ORG_N = {BPO_ORG}) o",
                  {"PARTY_SETTLEMENT_SPECIFICATION_ID": sid("SETTLEMENT_SPEC", "4"),
                   "NAME": "'Fatura mensal de prestação de serviços de contact center'",
                   "DESCRIPTION": "'Horas de atendimento faturadas por site e perfil (assistente, supervisor), acrescidas de IVA e pagas a 30 dias'",
                   "SPEC_TYPE": "'Fatura de fornecedor'", "VALID_FOR_START_DATE_TIME": "o.SINCE_DATE::TIMESTAMP_NTZ"},
                  label="settlement specification of the outsourcer's invoices"))
    rates = f"""(SELECT DISTINCT YEAR(i.MONTH_START) AS Y, i.ROLE, i.EUR_HOUR, IFF(i.ROLE = 'SUPERVISOR', 2, 1) AS K,
        300 + (YEAR(i.MONTH_START) - 2024) * 10 + IFF(i.ROLE = 'SUPERVISOR', 2, 1) AS RATE_N
 FROM {W}.W_CARE_BPO_INVOICE i) r"""
    s.append(Entity(
        "APPLIED_PARTY_BILLING_RATE_SPEC", rates, sid("PARTNER_RATE_SPEC", "r.RATE_N"),
        {"STATUS": f"IFF(r.Y < YEAR({END}::DATE), 'Expirado', 'Em vigor')",
         "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "DATE_FROM_PARTS(r.Y, 1, 1)::TIMESTAMP_NTZ",
         "ENTITY_SPECIFICATION.VALID_FOR_END_DATE_TIME": "DATE_FROM_PARTS(r.Y, 12, 31)::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'HORA-CC-' || IFF(r.K = 2, 'SUP', 'AST') || '-' || r.Y",
         "ROOT_ENTITY.NAME": "'Hora de ' || IFF(r.K = 2, 'supervisor', 'assistente') || ' de contact center ' || r.Y || ': ' "
                             "|| TO_VARCHAR(r.EUR_HOUR, 'FM990.00') || ' EUR/h'",
         "ROOT_ENTITY.DESCRIPTION": "'Custo carregado do prestador (vencimento em 14 meses, subsídio de refeição e TSU) com a margem do contrato'"},
        label="hourly rates of the outsourcer's agents and supervisors, by year"))
    bills = f"{W}.L_CARE_BPO_BILL b"
    s.append(Entity(
        "BUSINESS_PARTNER_ACCOUNT", f"{W}.W_EXT_ORG o", sid("BP_ACCOUNT", str(BPO_ORG)),
        {"ACCOUNT.ID": "'CP' || LPAD(o.ORG_N::VARCHAR, 8, '0')", "ACCOUNT.NAME": "o.NAME", "ACCOUNT.STATUS": "'Ativa'",
         "ACCOUNT.TYPE": "'Conta de fornecedor'", "PAYMENT_METHOD_ID": sid("PARTNER_PM", "1"), "SERVICE_PROVIDER_ID": sid("SERVICE_PROVIDER", "1")},
        where=f"o.ORG_N = {BPO_ORG}", label="supplier account of the outsourcer"))
    s.append(Link("PARTY_ROLE_POSSESES_BP_ACCOUNT", "(SELECT 1 AS N) x",
                  {"PARTY_ROLE_ID": sid("SUPPLIER_ROLE", str(BPO_ORG)), "PARTY_ACCOUNT_ID": sid("BP_ACCOUNT", str(BPO_ORG))},
                  label="outsourcer (supplier role) -> its account"))
    s.append(Link(
        "PARTY_SETTLEMENT", bills,
        {"PARTY_SETTLEMENT_ID": sid("SETTLEMENT", "b.SK"), "AMOUNT": "-(b.NET + b.VAT)", "AMOUNT_CURRENCY": "'EUR'",
         "SETTLEMENT_DATE": "b.INVOICE_DATE::TIMESTAMP_NTZ", "SETTLEMENT_NUMBER": "b.NUMBER",
         "PARTY_ACCOUNT_ID": sid("BP_ACCOUNT", str(BPO_ORG)), "AGREEMENT_ID": sid("PARTNER_AGREEMENT", str(BPO_ORG)),
         "PARTY_SETTLEMENT_SPECIFICATION_ID": sid("SETTLEMENT_SPEC", "4")},
        label="the outsourcer's monthly invoices (SnowTelco's view: negative, SnowTelco pays)"))
    s.append(Link(
        "PARTY_SETTLEMENT_ROLE", f"{bills} CROSS JOIN (SELECT 1 AS K UNION ALL SELECT 2) k",
        {"PARTY_SETTLEMENT_ROLE_ID": sid("SETTLEMENT_ROLE", "b.SK * 10 + k.K"),
         "PARTY_SETTLEMENT_ROLE_TYPE": "IFF(k.K = 1, 'Responsável pelo pagamento', 'Beneficiário do pagamento')",
         "PARTY_ROLE_ID": f"IFF(k.K = 1, {sid('SERVICE_PROVIDER', '1')}, {sid('SUPPLIER_ROLE', str(BPO_ORG))})",
         "PARTY_SETTLEMENT_ID": sid("SETTLEMENT", "b.SK")},
        label="who pays the invoice (SnowTelco) and who is paid (the outsourcer)"))
    lines = f"""(SELECT i.*, b.SK, b.INVOICE_DATE, s.NAME AS SITE_NAME,
        300 + (YEAR(i.MONTH_START) - 2024) * 10 + IFF(i.ROLE = 'SUPERVISOR', 2, 1) AS RATE_N
 FROM {W}.W_CARE_BPO_INVOICE i
 JOIN {bills} ON b.MONTH_START = i.MONTH_START
 JOIN {W}.W_CARE_SITE s ON s.SITE_K = i.SITE_K) l"""
    s.append(Entity(
        "APPLIED_PARTY_BILLING_CREDIT", lines, sid("SETTLEMENT_RATE", "30000000 + l.INVOICE_LINE_N"),
        {"APPLIED_PARTY_BILLING_RATE.DATE": "l.INVOICE_DATE::TIMESTAMP_NTZ",
         "APPLIED_PARTY_BILLING_RATE.DESCRIPTION": "IFF(l.ROLE = 'SUPERVISOR', 'Horas de supervisão', 'Horas de atendimento') || ' - ' || l.SITE_NAME "
                                                   "|| ' - ' || TO_VARCHAR(l.MONTH_START, 'YYYY-MM') || ' (' || TO_VARCHAR(l.HOURS, 'FM999990.0') "
                                                   "|| ' h x ' || TO_VARCHAR(l.EUR_HOUR, 'FM990.00') || ' EUR)'",
         "QUANTITY": "-l.AMOUNT_NET", "QUANTITY_CURRENCY": "'EUR'", "PARTY_SETTLEMENT_ID": sid("SETTLEMENT", "l.SK"),
         "APPLIED_PARTY_BILLING_RATE_SPEC_ID": sid("PARTNER_RATE_SPEC", "l.RATE_N")},
        label="invoice lines: hours worked by site and role (payable, negative)"))
    s.append(Entity(
        "APPLIED_PARTY_BILLING_TAX_RATE", f"{bills} JOIN {W}.L_VAT v ON v.REGION_TYPE = 'mainland' AND v.VAT_RATE = 0.23",
        sid("SETTLEMENT_RATE", "31000000 + b.SK"),
        {"APPLIED_PARTY_BILLING_RATE.DATE": "b.INVOICE_DATE::TIMESTAMP_NTZ",
         "APPLIED_PARTY_BILLING_RATE.DESCRIPTION": "'IVA 23% - ' || b.NUMBER", "QUANTITY": "-b.VAT", "QUANTITY_CURRENCY": "'EUR'",
         "PARTY_SETTLEMENT_ID": sid("SETTLEMENT", "b.SK"), "TAX_DEFINITION_ID": sid("TAX_DEFINITION", "v.TAX_N")},
        label="VAT on the outsourcer's invoices"))
    paid = "b.PAID_DATE IS NOT NULL"
    s.append(Entity(
        "BUSINESS_PARTNER_PAYMENT", bills, sid("PARTNER_PAYMENT", "b.SK"),
        {"BUSINESS_PARTNER_PAYMENT.PAYMENT_METHOD_ID": sid("PARTNER_PM", "1"), "PARTY_PAYMENT.PAYMENT_METHOD_ID": sid("PARTNER_PM", "1"),
         "AMOUNT": "b.NET + b.VAT", "AMOUNT_CURRENCY": "'EUR'", "REMAINING_AMOUNT": "0", "REMAINING_AMOUNT_CURRENCY": "'EUR'",
         "PARTY_PAYMENT.DATE": "b.PAID_DATE::TIMESTAMP_NTZ",
         "PARTY_PAYMENT.DESCRIPTION": "'Pagamento a Atalaia Contact - fatura ' || b.NUMBER",
         "DIRECTION": "'Pagamento'", "PARTY_PAYMENT.ID": "'TRF-' || TO_VARCHAR(b.PAID_DATE, 'YYYYMMDD') || '-' || LPAD(b.SK::VARCHAR, 7, '0')",
         "PARTY_PAYMENT.STATUS": "'Confirmado'",
         "PARTY_ROLE_ID": sid("SUPPLIER_ROLE", str(BPO_ORG)), "PARTY_ROLE_ID_2": sid("SERVICE_PROVIDER", "1")},
        where=paid, label="payments of the outsourcer's invoices (bank transfer at 30 days)"))
    s.append(Link("PARTY_SETTLEMENT_PAYMENT", bills,
                  {"PARTY_SETTLEMENT_PAYMENT_ID": sid("PARTNER_PAYMENT", "b.SK"), "PARTY_SETTLEMENT_ID": sid("SETTLEMENT", "b.SK")},
                  where=paid, label="payment -> invoice it pays"))
    s.append(Link("BP_PAYMENT_MADE_TO_BP_ACC", bills,
                  {"PARTY_PAYMENT_ID": sid("PARTNER_PAYMENT", "b.SK"), "PARTY_ACCOUNT_ID": sid("BP_ACCOUNT", str(BPO_ORG))},
                  where=paid, label="payment -> the outsourcer's account"))

    # --- contacts: the agent who handled each call, chat and e-mail -----------------------------------------
    handled = f"{W}.W_CONTACT_HANDLING h"
    with_agent = "h.AGENT_N IS NOT NULL AND h.CHANNEL IN ('Linha de apoio', 'E-mail')"
    s.append(Link("COMMUNICATION_INTERACTION_ROLE", handled,
                  {"COMMUNICATION_INTERACTION_ROLE_ID": sid("CC_CI_ROLE", "h.CONTACT_N"),
                   "ROLE": "IFF(h.CHANNEL = 'E-mail', 'Assistente que respondeu ao e-mail', 'Assistente que atendeu a chamada')",
                   "PARTY_ROLE2_ID": sid(REP, "h.AGENT_N")},
                  where=with_agent, label="call or e-mail: the agent who handled it"))
    s.append(Link("COMMUNICATION_INTERACTION_ROLE_INVOLVED_IN", handled,
                  {"ATOMIC_INTERACTION_ID": sid("INTERACTION_ITEM", "h.CONTACT_N"), "INTERACTION_ROLE_ID": sid("CC_CI_ROLE", "h.CONTACT_N")},
                  where=with_agent, label="contact reason -> the agent who handled it"))
    s.append(Link("PARTY_ROLE_INVOLVED_IN_COMMUNICATION_INTERACTION", handled,
                  {"COMMUNICATION_INTERACTION_ID": sid("INTERACTION", "h.CONTACT_N"), "PARTY_ROLE_ID": sid(REP, "h.AGENT_N")},
                  where="h.AGENT_N IS NOT NULL", label="contact -> agent (calls, chats taken over, e-mails)"))

    # --- the attempts of each call: hang-ups, the answer, a callback request, the IVR ---------------------
    # attempts 1-3 of a call; 0 is a chat's callback request out of the assistants' hours
    attempts = f"""(SELECT a.*, q.NAME AS QUEUE_NAME FROM {W}.W_CARE_ATTEMPT a JOIN {W}.W_CARE_QUEUE q ON q.QUEUE_K = a.QUEUE_K
 WHERE a.ATTEMPT_K BETWEEN 0 AND 3 AND a.ARRIVE_TS::DATE <= {END}::DATE) a"""
    s.append(Link(
        "COMMUNICATION_INTERACTION_ITEM", attempts,
        # The period of an answered attempt is the conversation (answer to end); of the others,
        # the wait until the caller hung up or the queue answered with a message.
        {"COMMUNICATION_INTERACTION_ITEM_ID": sid("CC_ATTEMPT", "a.CONTACT_N * 10 + a.ATTEMPT_K"),
         "DESCRIPTION": f"CASE a.OUTCOME WHEN 'ATENDIDA' THEN 'Atendida após ' || a.WAIT_S || ' s em espera (chamada às ' "
                        f"|| TO_VARCHAR(a.ARRIVE_TS, {HM}) || ')'"
                        " WHEN 'ABANDONADA' THEN 'O cliente desligou após ' || a.WAIT_S || ' s em espera'"
                        " WHEN 'DESISTIU' THEN 'O cliente desligou após ' || a.WAIT_S || ' s em espera e não voltou a ligar'"
                        " WHEN 'ENCERRADA' THEN 'Mensagem de fim do horário de atendimento'"
                        " ELSE IFF(a.ATTEMPT_K = 0, 'Pedido de chamada de retorno no chat (fora do horário dos assistentes)',"
                        " 'Pedido de chamada de retorno (espera prevista acima de 60 s)') END || ' - fila ' || a.QUEUE_NAME",
         "TYPE": "IFF(a.ATTEMPT_K = 0, 'Pedido de chamada de retorno', 'Tentativa de chamada ' || a.ATTEMPT_K)",
         "SEQUENCE": "100 + a.ATTEMPT_K",   # after the reason (1) and any chat messages (2 on)
         "PERIOD": f"TO_VARCHAR(IFF(a.OUTCOME = 'ATENDIDA', a.START_TS, a.ARRIVE_TS), {ISO}) || '/' "
                   f"|| TO_VARCHAR(COALESCE(a.END_TS, a.ARRIVE_TS), {ISO})",
         "COMPOSITE_INTERACTION_ID": sid("INTERACTION", "a.CONTACT_N")},
        label="call attempts (waits, hang-ups, answers, callback requests) and chats' callback requests"))
    s.append(Link(
        "COMMUNICATION_INTERACTION_ITEM", handled,
        {"COMMUNICATION_INTERACTION_ITEM_ID": sid("CC_ATTEMPT", "h.CONTACT_N * 10 + 1"),
         "DESCRIPTION": "IFF(h.REASON LIKE 'Falha de serviço%', 'Mensagem do IVR sobre a avaria geral na zona do cliente', "
                        "'Informação da fatura no IVR (valor e referência de pagamento)')",
         "TYPE": "'Atendimento automático (IVR)'", "SEQUENCE": "101",
         "PERIOD": f"TO_VARCHAR(h.START_TS, {ISO}) || '/' || TO_VARCHAR(h.END_TS, {ISO})",
         "COMPOSITE_INTERACTION_ID": sid("INTERACTION", "h.CONTACT_N")},
        where="h.OUTCOME = 'IVR'", label="calls answered by the IVR"))

    # --- callbacks: outbound calls to customers who asked for one (IVR or chat) -------------------------------
    callbacks = f"""(SELECT a.*, c.CUST_N, c.REASON, c.CHANNEL AS ASKED_IN, k.IS_ORGANIZATION
 FROM {W}.W_CARE_ATTEMPT a JOIN {W}.W_CONTACT c ON c.CONTACT_N = a.CONTACT_N JOIN {W}.W_CUSTOMER k ON k.CUST_N = c.CUST_N
 WHERE a.OUTCOME = 'RETORNO' AND a.START_TS::DATE <= {END}::DATE) r"""
    period = f"TO_VARCHAR(r.START_TS, {ISO}) || '/' || TO_VARCHAR(r.END_TS, {ISO})"
    s.append(Link(
        "COMMUNICATION_INTERACTION", callbacks,
        {"COMMUNICATION_INTERACTION_ID": sid("CC_CALLBACK", "r.CONTACT_N"),
         "ID": "'RET-' || TO_VARCHAR(r.START_TS, 'YYYYMMDD') || '-' || r.CONTACT_N",
         "DESCRIPTION": "'Chamada de retorno pedida ' || IFF(r.ASKED_IN = 'Chat', 'no chat', 'na linha de apoio') || ' (INT-' "
                        "|| r.CONTACT_N || '): ' || r.REASON",
         "PERIOD": period},
        label="callbacks (DL 134/2009: within two working days, 09:00-22:00)"))
    s.append(Entity("PHONE_CALL", callbacks, sid("CC_CALLBACK_MEANS", "r.CONTACT_N"),
                    {"NAME": "'Chamada de retorno'", "INTERACTION_ID": sid("CC_CALLBACK", "r.CONTACT_N")},
                    label="callback channel (a phone call to the customer)"))
    s.append(Link("COMMUNICATION_INTERACTION_ITEM", callbacks,
                  {"COMMUNICATION_INTERACTION_ITEM_ID": sid("CC_CALLBACK_ITEM", "r.CONTACT_N"), "DESCRIPTION": "r.REASON",
                   "TYPE": "'Motivo do contacto'", "SEQUENCE": "1", "PERIOD": period,
                   "COMPOSITE_INTERACTION_ID": sid("CC_CALLBACK", "r.CONTACT_N")},
                  label="callback reason"))
    s.append(Link("COMMUNICATION_INTERACTION_ROLE", callbacks,
                  {"COMMUNICATION_INTERACTION_ROLE_ID": sid("CC_CI_ROLE", "100000000000 + r.CONTACT_N"),
                   "ROLE": "'Assistente que fez a chamada de retorno'", "PARTY_ROLE2_ID": sid(REP, "r.AGENT_N")},
                  label="callback: the agent who made it"))
    s.append(Link("COMMUNICATION_INTERACTION_ROLE_INVOLVED_IN", callbacks,
                  {"ATOMIC_INTERACTION_ID": sid("CC_CALLBACK_ITEM", "r.CONTACT_N"),
                   "INTERACTION_ROLE_ID": sid("CC_CI_ROLE", "100000000000 + r.CONTACT_N")},
                  label="callback reason -> the agent"))
    for who, label in ((sid("CUSTOMER", "r.CUST_N"), "callback -> customer"), (sid(REP, "r.AGENT_N"), "callback -> agent")):
        s.append(Link("PARTY_ROLE_INVOLVED_IN_COMMUNICATION_INTERACTION", callbacks,
                      {"COMMUNICATION_INTERACTION_ID": sid("CC_CALLBACK", "r.CONTACT_N"), "PARTY_ROLE_ID": who}, label=label))

    # --- telemarketing calls: the outsourcer's agent who made each one ---------------------------------------
    s.append(Link("PARTY_ROLE_INVOLVED_IN_COMMUNICATION_INTERACTION",
                  f"{W}.W_CARE_TASK_AGENT t",
                  {"COMMUNICATION_INTERACTION_ID": sid("CAMPAIGN_CONTACT", "t.REF_N"), "PARTY_ROLE_ID": sid(REP, "t.AGENT_N")},
                  where="t.TASK_KIND = 'TELEVENDA' AND t.AGENT_N IS NOT NULL", label="telemarketing call -> the agent who made it"))

    # --- back office: who decided each contestation and approved its goodwill credit; complaint replies -------
    decisions = f"""(SELECT d.*, w.CONTACT_N FROM {W}.W_CARE_DECISION d JOIN {W}.W_DISPUTE w ON w.DISPUTE_N = d.DISPUTE_N
 WHERE w.CONTACT_N IS NOT NULL AND d.DECIDED_TS <= DATEADD(day, 1, {END}::DATE)) d"""
    s.append(Entity(
        "PARTY_INTERACTION_ROLE", decisions, sid("CC_BI_ROLE", "d.DISPUTE_N * 10 + 1"),
        {"BUSINESS_INTERACTION_ROLE.NAME": "'Decisão da contestação'", "BUSINESS_INTERACTION_ID": sid("BILL_INQUIRY", "d.CONTACT_N"),
         "PARTY_ID": sid("STAFF_PERSON", f"{STAFF} + d.DECIDED_BY"), "PARTY_ROLE_ID": sid(REP, "d.DECIDED_BY")},
        where="d.DECIDED_BY IS NOT NULL", label="contestation -> back-office agent who decided it"))
    s.append(Entity(
        "PARTY_INTERACTION_ROLE", decisions, sid("CC_BI_ROLE", "d.DISPUTE_N * 10 + 2"),
        {"BUSINESS_INTERACTION_ROLE.NAME": "'Aprovação da bonificação (' || IFF(d.APPROVER_LEVEL = 'AGENTE', 'assistente, até 10 EUR', "
                                           "'supervisor, até 30 EUR') || ')'",
         "BUSINESS_INTERACTION_ID": sid("BILL_INQUIRY", "d.CONTACT_N"),
         "PARTY_ID": sid("STAFF_PERSON", f"{STAFF} + d.APPROVED_BY"), "PARTY_ROLE_ID": sid(REP, "d.APPROVED_BY")},
        where="d.GOODWILL AND d.APPROVED_BY IS NOT NULL", label="goodwill credit -> who approved it (within their authority)"))
    s.append(Entity(
        "PARTY_INTERACTION_ROLE", f"{W}.W_CARE_TASK_AGENT t",
        sid("CC_BI_ROLE", "900000000000 + t.REF_N"),
        {"BUSINESS_INTERACTION_ROLE.NAME": "'Resposta à reclamação'", "BUSINESS_INTERACTION_ID": sid("COMPLAINT", "t.REF_N"),
         "PARTY_ID": sid("STAFF_PERSON", f"{STAFF} + t.AGENT_N"), "PARTY_ROLE_ID": sid(REP, "t.AGENT_N")},
        where=f"t.TASK_KIND = 'RECLAMACAO' AND t.AGENT_N IS NOT NULL AND t.START_TS <= DATEADD(day, 1, {END}::DATE)",
        label="written complaint -> the agent who answered it"))

    # --- each agent's month: shifts, hours, contacts, handling time, occupancy, absence ------------------------
    groups = "(SELECT 1 AS N, 'Desempenho mensal dos assistentes' AS NAME) v"
    s.append(Link("PERFORMANCE_INDICATOR_GROUP_SPECIFICATION", groups,
                  {"PERFORMANCE_INDICATOR_GROUP_SPECIFICATION_ID": sid("PERF_INDICATOR_GROUP_SPEC", "10 + v.N"), "NAME": "v.NAME"},
                  label="agent indicator group specification"))
    s.append(Link("PERFORMANCE_INDICATOR_GROUP", groups,
                  {"PERFORMANCE_INDICATOR_GROUP_ID": sid("CC_PERF_IND_GROUP", "v.N"), "NAME": "v.NAME"},
                  label="agent indicator group"))
    s.append(Link("PERFORMANCE_INDICTOR_GROUP_SPECIFICATION_DEFINES", groups,
                  {"PERFORMANCE_INDICATOR_GROUP_ID": sid("CC_PERF_IND_GROUP", "v.N"),
                   "PERFORMANCE_INDICATOR_GROUP_SPECIFICATION_ID": sid("PERF_INDICATOR_GROUP_SPEC", "10 + v.N")},
                  label="agent indicator group -> specification"))
    ind = vals(["K", "CODE", "NAME", "UNIT", "ALG"], AGENT_INDICATORS)
    s.append(Link("PERFORMANCE_INDICATOR_SPECIFICATION", ind,
                  {"PERFORMANCE_INDICATOR_SPECIFICATION_ID": sid("CC_PERF_IND_SPEC", "v.K"), "ID": "v.CODE", "NAME": "v.NAME",
                   "DESCRIPTION": "v.NAME || ' (' || v.UNIT || ') do assistente no mês'", "INDICATOR_CATEGORY": "'Atendimento'",
                   "INDICATOR_TYPE": "'KPI'", "INDICATOR_UNIT": "v.UNIT", "PERSPECTIVE": "'Operação'", "COLLECTION_TYPE": "'Cálculo mensal'",
                   "DERIVATION_METHOD": "'Agregação mensal da escala (WFM) e das estatísticas da plataforma de contact center (ACD)'",
                   "DERIVATION_ALGORITHM": "v.ALG", "VALID_FOR_START_DATE_TIME": "'2024-10-01'::TIMESTAMP_NTZ",
                   "PERFORMANCE_INDICATOR_GROUP_SPECIFICATION_ID": sid("PERF_INDICATOR_GROUP_SPEC", "11")},
                  label="agent indicator specifications"))
    s.append(Link("PERFORMANCE_SPECIFICATION_MEASURED_USING", ind,
                  {"PERFORMANCE_INDICATOR_SPECIFICATION_ID": sid("CC_PERF_IND_SPEC", "v.K"), "PERFORMANCE_SPECIFICATION_ID": sid("PERF_SPEC", "8")},
                  label="agent performance specification -> indicators"))
    months = f"""(SELECT m.*, m.AGENT_N * 100 + DATEDIFF(month, '2024-01-01', m.MONTH_START) AS PERF_N
 FROM {W}.W_CARE_AGENT_MONTH m JOIN {W}.L_CARE_AGENT a ON a.AGENT_N = m.AGENT_N
 WHERE m.MONTH_START <= {END}::DATE AND (m.SHIFTS > 0 OR m.ABSENCE_DAYS > 0 OR m.LEAVE_DAYS > 0)) p"""
    pid = sid("CC_PERF", "p.PERF_N")
    s.append(Link("PERFORMANCE", months,
                  {"PERFORMANCE_ID": pid, "INTERVAL_TIME": "p.MONTH_START::TIMESTAMP_NTZ", "PARTY_ROLE_ID": sid(REP, "p.AGENT_N")},
                  label="monthly performance of each agent (the last month is provisional)"))
    s.append(Link("PERFORMANCE_SPECIFICATION_DEFINES", months,
                  {"PERFORMANCE_ID": pid, "PERFORMANCE_SPECIFICATION_ID": sid("PERF_SPEC", "8")},
                  label="agent performance -> specification"))
    s.append(Link("PERFORMANCE_MEASURED_DURING", months,
                  {"PERFORMANCE_SPECIFICATION_INTERVAL_ID": sid("PERF_INTERVAL", "3"), "PERFORMANCE_ID": pid},
                  label="agent performance -> monthly interval"))
    values = f"{months},\n{measure_rows(AGENT_VALUES)}"
    ind_id = sid("CC_PERF_IND", "p.PERF_N * 10 + x.VALUE:k::INT")
    s.append(Link("PERFORMANCE_INDICATOR", values,
                  {"PERFORMANCE_INDICATOR_ID": ind_id, "VALUE": "x.VALUE:v::VARCHAR", "PERFORMANCE_ID": pid,
                   "GROUP_ID": sid("CC_PERF_IND_GROUP", "1")},
                  where="x.VALUE:v IS NOT NULL", label="agent indicator values"))
    s.append(Link("PERFORMANCE_INDICATOR_SPEC_DEFINES", values,
                  {"PERFORMANCE_INDICATOR_ID": ind_id, "PERFORMANCE_INDICATOR_SPECIFICATION_ID": sid("CC_PERF_IND_SPEC", "x.VALUE:k::INT")},
                  where="x.VALUE:v IS NOT NULL", label="agent indicator value -> specification"))
    return s
