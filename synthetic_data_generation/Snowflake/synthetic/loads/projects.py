"""SID load module (data release V5): network projects and programmes, and the steps behind each
installation and repair work order (02_world_99b_projects).

Projects: every cell or backhaul upgrade a quarterly capacity review ordered is a simple project
at its site, with its tasks and milestones (approval, design, the network work order, equipment,
the works night, in service, acceptance), its earned value at the end of the data and its
deliverable (the cell or link specification it delivers). Each review's projects form that
quarter's capacity programme, a compound project with its works programme and budget. The
network director sponsors the programmes and the head of network planning manages them; the
regional radio and transmission engineers manage the projects, their hours on each a party
resource, and the night crew of network operations is allocated to each works night. The radio
vendor of the site is involved in each cell project. The directorate's twelve people are new
staff (W_NET_STAFF): the world had no network staff.

Work orders: each one runs its work specification's process, a workflow whose workflow
activities are the steps it went through (remote diagnosis, feasibility, CTO port reservation,
booking, visit, rebooking, activation, closure of the work order and of the ticket), built from a
catalogue of step specifications with their dependencies. Each contractor's daily capacity for each
work specification in each district it serves is a fulfilment rate, from the dispatch rule. SID wants
an activity group for every activity specification and a workflow type for every process: the steps
a system runs, those a person does and the project task templates are three groups; installations
and repairs the two types.

The plan's goal target role (plan.py) gets its entity type: the company as an organisation.
"""
from __future__ import annotations

from sidload import Entity, Link

from . import network_depth  # noqa: F401  (registers NET_WO_ITEM, the network work order items)
from .catalog import vals
from .fulfilment import SPEC_WORK
from .ids import CODES, W, q, register, sid

register("projects", {"PRJ_PROJECT": 295, "PRJ_TASK": 296, "WO_STEP": 297, "WO_PROCESS": 298, "PRJ_SPEC": 299,
                      "PRJ_ROLE": 39, "PRJ_RESOURCE": 40, "PRJ_ALLOCATION": 41, "PRJ_SMALL": 42, "WORK_RATE": 43})

# Local-number offsets within the shared codes.
PROGRAMME = "1000000000000"      # PRJ_PROJECT: programmes after the projects
STEP_SPEC = "1000000000000"      # PRJ_SPEC: workflow specifications 1-6, step specifications, task templates
TASK_SPEC = "2000000000000"
GOAL_TYPE = "9000000000001"
SPONSOR = "1000000000000"        # PRJ_ROLE: project managers per project, then sponsors and programme managers
PROG_MANAGER = "2000000000000"
WORKS = "1000000000000"          # PRJ_SMALL: deliverables per project, works programmes, project events,
EVENT = "2000000000000"          # activity groups and workflow types
GROUP = "3000000000000"
WF_TYPE = "4000000000000"
STAFF = "7600"                   # STAFF_PERSON (125) local numbers of the network staff (agent W6's block)

ISO = "'YYYY-MM-DD\"T\"HH24:MI:SS'"
SNOWTELCO = sid("PROVIDER_PARTY", "1")

# Templates of the project tasks and milestones (k as in 02_world_99b): expected durations as
# the world plans them (design until the work order on the 6th day of the quarter, the vendor's
# two weeks, the 6-hour maintenance window, a week of acceptance).
TASK_SPECS = [  # k, code, name, kind, expected duration
    (1, "TAREFA-APROVACAO", "Aprovação na revisão trimestral de capacidade", "Marco", "PT0S"),
    (2, "TAREFA-PROJETO", "Projeto técnico rádio ou de transmissão", "Tarefa", "P5D"),
    (3, "TAREFA-ORDEM", "Emissão da ordem de trabalho de rede", "Marco", "PT0S"),
    (4, "TAREFA-EQUIPAMENTO", "Fornecimento de equipamento ao abrigo do contrato-quadro", "Tarefa", "P14D"),
    (5, "TAREFA-INSTALACAO", "Instalação e ativação em janela de manutenção", "Tarefa", "PT6H"),
    (6, "TAREFA-SERVICO", "Entrada em serviço", "Marco", "PT0S"),
    (7, "TAREFA-ACEITACAO", "Aceitação e otimização", "Tarefa", "P7D"),
]

# SID requires every activity specification to sit in an activity group and every workflow
# specification to have a workflow type. The groups: the process steps a system runs and those a
# person does (the step catalogue's MODE), and the network projects' task templates. The types:
# the processes an order opens (installations) and those a fault opens (repairs), each process's
# INPUT_SOURCE in 02_world_99b.
GROUPS = [  # k, code, name, description
    (1, "GRUPO-PASSOS-AUTO", "Passos automáticos dos processos da força de campo",
     "Passos que um sistema executa sem intervenção humana: viabilidade, reserva de porta, pedido grossista e ativação"),
    (2, "GRUPO-PASSOS-MANUAIS", "Passos manuais dos processos da força de campo",
     "Passos que uma pessoa executa: diagnóstico remoto, marcação, visitas do técnico e fecho"),
    (3, "GRUPO-TAREFAS-PROJETO", "Tarefas e marcos dos projetos de rede",
     "Modelos das tarefas e marcos dos projetos de ampliação de capacidade da rede"),
]
STEP_GROUP = "IFF(k.MODE = 'Automática', 1, 2)"
WF_TYPES = [  # k, code, name, description, sub-type, the processes' input source
    (1, "TIPO-PROC-INSTALACAO", "Processo de instalação",
     "Processos da força de campo abertos por uma ordem de serviço com instalação (fibra, satélite, ADSL e voz fixa)",
     "Acionado por evento: ordem de serviço com instalação", "Gestão de encomendas (ordem de serviço)"),
    (2, "TIPO-PROC-REPARACAO", "Processo de reparação",
     "Processos da força de campo abertos por uma avaria sem resolução à distância (fibra, cobre, substituição de equipamento)",
     "Acionado por evento: avaria sem resolução à distância", "Gestão de avarias (pedido de assistência)"),
]
WF_TYPE_K = "CASE f.INPUT_SOURCE " + " ".join(f"WHEN {q(src)} THEN {k}" for k, *_, src in WF_TYPES) + " END"


def minutes(m: str) -> str:
    """ISO 8601 duration of m minutes (P1DT2H30M, PT45M, PT0S); NULL for NULL."""
    m = f"({m})"
    return (f"CASE WHEN {m} IS NULL THEN NULL WHEN {m} <= 0 THEN 'PT0S' ELSE 'P' "
            f"|| IFF({m} >= 1440, FLOOR({m} / 1440)::VARCHAR || 'D', '') "
            f"|| IFF(MOD({m}, 1440) > 0, 'T' || IFF(MOD({m}, 1440) >= 60, FLOOR(MOD({m}, 1440) / 60)::VARCHAR || 'H', '') "
            f"|| IFF(MOD({m}, 60) > 0, MOD({m}, 60)::VARCHAR || 'M', ''), '') END")


def duration(a: str, b: str) -> str:
    return minutes(f"DATEDIFF(minute, {a}, {b})")


def iso(ts: str) -> str:
    return f"TO_VARCHAR({ts}, {ISO})"


def eur(x: str) -> str:
    """Currency of an amount, where there is one."""
    return f"IFF({x} IS NULL, NULL, 'EUR')"


PRELUDE = f"""
-- Work orders with their process's readable references (loads/fulfilment.py's 'OT-' numbers) and
-- the calendar priority of their visits (repairs before installs, business customers first).
CREATE OR REPLACE TABLE {W}.L_PROJECTS_WO AS
SELECT p.*, 'OT-' || YEAR(p.REQUESTED_ON) || '-' || LPAD(p.WORK_ORDER_N::VARCHAR, 9, '0') AS WO_REF,
       'PROC-' || YEAR(p.REQUESTED_ON) || '-' || LPAD(p.WORK_ORDER_N::VARCHAR, 9, '0') AS PROC_REF,
       IFF(p.WORK_TYPE = 'REPARACAO', IFF(p.IS_BUSINESS, 1, 3), IFF(p.IS_BUSINESS, 4, 5)) AS PRIORITY
FROM {W}.W_WO_PROCESS p;
-- Projects with their manager, earned value and quarter's deadline for going live (9 weeks
-- into the quarter, 02_world_66).
CREATE OR REPLACE TABLE {W}.L_PROJECTS_PROJECT AS
SELECT p.*, e.BCWS_EUR, e.BCWP_EUR, e.ACWP_EUR, DATEADD(day, 63, p.WORKS_Q)::TIMESTAMP_NTZ AS LIVE_BY_TS,
       s.GIVEN1 || ' ' || COALESCE(NULLIF(s.FAMILY_MOTHER, s.FAMILY_FATHER) || ' ', '') || s.FAMILY_FATHER AS PM_NAME, s.SKILLS AS PM_SKILLS
FROM {W}.W_PROJECT p
JOIN {W}.W_PROJECT_EV e ON e.PROJECT_N = p.PROJECT_N
JOIN {W}.W_NET_STAFF s ON s.STAFF_K = p.PM_STAFF_K;
"""

STAFF_FAMILY = "COALESCE(NULLIF(s.FAMILY_MOTHER, s.FAMILY_FATHER) || ' ', '') || s.FAMILY_FATHER"
STAFF_NAME = f"s.GIVEN1 || ' ' || {STAFF_FAMILY}"
PERSON = sid("STAFF_PERSON", f"{STAFF} + s.STAFF_K")

PROJECTS = f"{W}.L_PROJECTS_PROJECT p"
PROJECT_ID = sid("PRJ_PROJECT", "p.PROJECT_N")
PROGRAMME_ID = sid("PRJ_PROJECT", f"{PROGRAMME} + g.PROG_N")
TASKS = f"{W}.W_PROJECT_TASK t JOIN {W}.L_PROJECTS_PROJECT p ON p.PROJECT_N = t.PROJECT_N"
TASK_ID = sid("PRJ_TASK", "t.PROJECT_N * 10 + t.TASK_K")
TASK_NR = "p.PROJECT_NR || '-' || LPAD(t.TASK_K::VARCHAR, 2, '0')"
PROGRAMMES = f"{W}.W_PROGRAMME g"

STEPS = (f"{W}.W_WO_STEP s JOIN {W}.L_PROJECTS_WO p ON p.WORK_ORDER_N = s.WORK_ORDER_N\n"
         f"JOIN {W}.W_WF_STEP_SPEC k ON k.STEP_SPEC_K = s.STEP_SPEC_K\n"
         f"LEFT JOIN {vals(['SPEC_K', 'ACTION', 'RESOURCES'], SPEC_WORK)} ON v.SPEC_K = k.WORK_SPEC_K")
STEP_ID = sid("WO_STEP", "s.WORK_ORDER_N * 100 + s.STEP_K")
STEP_NR = "p.PROC_REF || '-' || LPAD(s.SEQ::VARCHAR, 2, '0')"
STEP_SPEC_ID = sid("PRJ_SPEC", f"{STEP_SPEC} + s.STEP_SPEC_K")
VISIT = "s.STEP_K BETWEEN 21 AND 29"


def task_values(milestone: bool) -> dict:
    """Columns of a project task or milestone (W_PROJECT_TASK t of project p)."""
    kind = "Marco" if milestone else "Tarefa"
    v = {
        "IS_ON_CRITICAL_PATH": "TRUE",   # every task is on the project's one chain of work
        "PERCENT_COMPLETE": "t.PCT_COMPLETE",
        "ACTIVITY_NR": TASK_NR, "ACTIVITY.NAME": "t.NAME", "ACTIVITY.STATUS": "t.STATUS", "CREATION_DATE": "p.APPROVED_TS",
        "PLANNED_START": iso("t.PLANNED_FROM"), "PLANNED_END": iso("t.PLANNED_TO"),
        "ACTIVITY.VALID_FOR_START_DATE_TIME": "t.ACTUAL_FROM", "ACTIVITY.VALID_FOR_END_DATE_TIME": "t.ACTUAL_TO",
        "ACTIVITY_SPEC_ID": sid("PRJ_SPEC", f"{TASK_SPEC} + t.TASK_K"),
        "PLANNED_DURATION": duration("t.PLANNED_FROM", "t.PLANNED_TO"),
        "ACTUAL_DURATION": duration("t.ACTUAL_FROM", "t.ACTUAL_TO"),
        "CURRENT_DURATION": duration("COALESCE(t.ACTUAL_FROM, t.PLANNED_FROM)", "COALESCE(t.ACTUAL_TO, t.PLANNED_TO)"),
        "PROJECT_ELEMENT.STATUS": "t.STATUS", "PRIORITY": "IFF(p.KIND = '5G', 2, 1)",
        # The works night must start in its window; going live must happen by the quarter's deadline.
        "TIMING_CONSTRAINT": "CASE t.TASK_K WHEN 5 THEN 'Iniciar em' WHEN 6 THEN 'Terminar até' END",
        "TIMING_CONSTRAINT_DATE": "CASE t.TASK_K WHEN 5 THEN p.LIVE_ON::TIMESTAMP_NTZ WHEN 6 THEN p.LIVE_BY_TS END",
        "ENTITY_SPECIFICATION_ID": sid("PRJ_SPEC", f"{TASK_SPEC} + t.TASK_K"),
        "ROOT_ENTITY.ID": TASK_NR, "ROOT_ENTITY.NAME": "t.NAME",
        "ROOT_ENTITY.DESCRIPTION": f"'{kind} do projeto ' || p.PROJECT_NR || ' (' || p.TITLE || ')'",
    }
    if not milestone:
        v.update({
            "PLANNED_TENURE": f"IFF(t.TASK_K = 5, {iso('t.PLANNED_FROM')} || '/' || {iso('t.PLANNED_TO')}, NULL)",
            "ACTUAL_COST": "t.ACTUAL_EUR", "ACTUAL_COST_CURRENCY": eur("t.ACTUAL_EUR"),
            # Earned value at the end of the data on the 0/100 rule (02_world_99b).
            "BCWS": "IFF(t.PLANNED_TO < t.SNAP, t.PLANNED_EUR, 0)", "BCWS_CURRENCY": "'EUR'",
            "BCWP": "IFF(t.STATUS = 'Concluída', t.PLANNED_EUR, 0)", "BCWP_CURRENCY": "'EUR'",
            "ACWP": "IFF(t.STATUS = 'Concluída', t.ACTUAL_EUR, 0)", "ACWP_CURRENCY": "'EUR'",
        })
    return v


def role_values(person_k: str, since: str, until: str, done: str, code: str, name: str, descr: str) -> dict:
    return {"PARTY_ID": sid("STAFF_PERSON", f"{STAFF} + {person_k}"), "ORGANIZATION_ID": SNOWTELCO,
            "PARTY_ROLE.STATUS": f"IFF({done}, 'Cessado', 'Ativo')",
            "PARTY_ROLE.VALID_FOR_START_DATE_TIME": since, "PARTY_ROLE.VALID_FOR_END_DATE_TIME": until,
            "ROOT_ENTITY.ID": code, "ROOT_ENTITY.NAME": name, "ROOT_ENTITY.DESCRIPTION": descr}


def specs() -> list:
    s: list = [PRELUDE]
    since = f"(SELECT MIN(SINCE) FROM {W}.W_WF_SPEC)::TIMESTAMP_NTZ"

    # --- process definitions: the step catalogue, the six processes and their steps -----------------
    projects_since = f"(SELECT MIN(APPROVED_TS) FROM {W}.W_PROGRAMME)"
    s.append(Entity(
        "COMMON.ACTIVITY_GROUP", vals(["K", "CODE", "NAME", "DESCR"], GROUPS), sid("PRJ_SMALL", f"{GROUP} + v.K"),
        {"CREATION_DATE": f"IFF(v.K = 3, {projects_since}, {since})",
         "ACTIVITY_GROUP.VALID_FOR_START_DATE_TIME": f"IFF(v.K = 3, {projects_since}, {since})",
         "ROOT_ENTITY.ID": "v.CODE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
        label="activity groups (automatic and manual process steps, project task templates)"))
    s.append(Entity(
        "COMMON.WORKFLOW_TYPE", vals(["K", "CODE", "NAME", "DESCR", "SUB_TYPE", "SRC"], WF_TYPES), sid("PRJ_SMALL", f"{WF_TYPE} + v.K"),
        {"CREATION_DATE": since, "SUB_TYPE": "v.SUB_TYPE", "WORKFLOW_TYPE.VALID_FOR_START_DATE_TIME": since,
         "ROOT_ENTITY.ID": "v.CODE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
        label="workflow types (installation and repair processes)"))
    s.append(Entity(
        "COMMON.WORKFLOW_ACTIVITY_SPECIFICATION", f"{W}.W_WF_STEP_SPEC k", sid("PRJ_SPEC", f"{STEP_SPEC} + k.STEP_SPEC_K"),
        {"ACTIVITY_SPEC.ID": "k.CODE", "SPEC_VERSION_NR": "'1'", "ACTIVITY_GROUP_ID": sid("PRJ_SMALL", f"{GROUP} + {STEP_GROUP}"),
         "WORK_SPECIFICATION_ID": f"IFF(k.WORK_SPEC_K IS NULL, NULL, {sid('WORK_SPEC', 'k.WORK_SPEC_K')})",
         "EXPECTED_DURATION": minutes("k.EXPECTED_MIN"), "PROJECT_ELEMENT_SPEC.TYPE": "k.MODE",
         "ENTITY_SPECIFICATION.STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": since,
         "ROOT_ENTITY.ID": "k.CODE", "ROOT_ENTITY.NAME": "k.NAME",
         "ROOT_ENTITY.DESCRIPTION": "'Passo ' || LOWER(k.MODE) || ' | sistema: ' || k.SYSTEM || ' | entrada: ' || k.INPUT || ' | resultado: ' || k.OUTPUT"},
        label="field-service step catalogue (workflow activity specifications)"))
    s.append(Entity(
        "COMMON.WORKFLOW_SPECIFICATION", f"{W}.W_WF_SPEC f", sid("PRJ_SPEC", "f.WF_K"),
        {"CREATION_DATE": "TO_VARCHAR(f.SINCE, 'YYYY-MM-DD')", "VERSION": "'1.0'", "WORKFLOW_TYPE_ID": sid("PRJ_SMALL", f"{WF_TYPE} + {WF_TYPE_K}"),
         "START_EVENT": "f.START_EVENT", "END_EVENT": "f.END_EVENT", "EXCEPTION_EVENT": "f.EXCEPTION_EVENT",
         "EXIT_CONDITION": "f.EXIT_CONDITION", "START_ACTIVTY": "f.START_STEP", "END_ACT_IITY": "f.END_STEP",
         "HAND_OF_ACTIVITY": "f.HANDOFF_STEP", "INPUT_SOURCE": "f.INPUT_SOURCE", "OUTPUT_DESTINATION": "f.OUTPUT_DESTINATION",
         "ENTITY_SPECIFICATION.STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "f.SINCE::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "f.CODE", "ROOT_ENTITY.NAME": "f.NAME",
         "ROOT_ENTITY.DESCRIPTION": "'Processo da especificação de trabalho TRAB-' || LPAD(f.SPEC_K::VARCHAR, 2, '0') || ' (' || f.WORK_NAME "
                                    "|| '): ' || f.N_STEPS || ' passos, o reagendamento só depois de uma visita sem sucesso'"},
        label="field-service processes (one per work specification)"))
    s.append(Link("IDENTIFIES_WORKFLOW_ATIVITY_SPECS_IN_WORKFLOW_SPEC", f"{W}.W_WF_SPEC_STEP x",
                  {"WORKFLOW_SPECIFICATION_ID": sid("PRJ_SPEC", "x.WF_K"),
                   "WORKFLOW_ACTIVITY_SPECIFICATION_ID": sid("PRJ_SPEC", f"{STEP_SPEC} + x.STEP_SPEC_K")},
                  label="process -> the steps it runs"))
    s.append(Link("ACTIVITY_SPEC_REFERENCES", f"{W}.W_WF_STEP_DEP d",
                  {"ACTIVITY_SPEC_ID": sid("PRJ_SPEC", f"{STEP_SPEC} + d.STEP_SPEC_K"),
                   "RELATED_ACTIVITY_SPEC_ID": sid("PRJ_SPEC", f"{STEP_SPEC} + d.DEPENDS_ON_K")},
                  label="step -> the step it depends on"))
    s.append(Entity(
        "COMMON.ACTIVITY_SPEC", vals(["K", "CODE", "NAME", "KIND", "EXPECTED"], TASK_SPECS), sid("PRJ_SPEC", f"{TASK_SPEC} + v.K"),
        {"ACTIVITY_SPEC.ID": "v.CODE", "SPEC_VERSION_NR": "'1'", "EXPECTED_DURATION": "v.EXPECTED", "PROJECT_ELEMENT_SPEC.TYPE": "v.KIND",
         "ACTIVITY_GROUP_ID": sid("PRJ_SMALL", f"{GROUP} + 3"),
         "ENTITY_SPECIFICATION.STATUS": "'Ativo'",
         "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": f"(SELECT MIN(APPROVED_TS) FROM {W}.W_PROGRAMME)",
         "ROOT_ENTITY.ID": "v.CODE", "ROOT_ENTITY.NAME": "v.NAME",
         "ROOT_ENTITY.DESCRIPTION": "v.KIND || ' dos projetos de ampliação de capacidade da rede'"},
        label="templates of the network projects' tasks and milestones"))
    # What each contractor can do of each work specification in each district it serves, by the dispatch
    # rule of 02_world_86: the work's pool (fibre and equipment, satellite or copper) and the district's
    # reinforcement crew, which takes any work beyond the pool's, at most 7 visits a technician a day.
    # Capacity in technician-days a working day; the world has no driving times.
    s.append(Link(
        "WORK_SPEC_FULFILLMENT_RATE",
        f"""{W}.W_WORK_SPEC w
JOIN {W}.L_FIELDFORCE_POOL p ON p.POOL_K = CASE w.SKILL_POOL WHEN 'ALL' THEN 1 WHEN 'SAT' THEN 2 ELSE 3 END
LEFT JOIN {W}.L_FIELDFORCE_POOL r ON r.AREA_N = p.AREA_N AND r.POOL_K = 4""",
        {"WORK_SPEC_FULFILLMENT_RATE_ID": sid("WORK_RATE", "p.AREA_N * 10 + w.SPEC_K"),
         "CONSUMPTION_CAPACITY": "p.N_TECHNICIANS + COALESCE(r.N_TECHNICIANS, 0)",
         "QUANTITY": "TO_VARCHAR(7 * (p.N_TECHNICIANS + COALESCE(r.N_TECHNICIANS, 0)))",
         "PLACE_ID": sid("FF_AREA", "p.AREA_N"), "WORKFORCE_ORGANIZATION_ROLE_ID": sid("WF_ORG_ROLE", "p.CONTRACTOR_N"),
         "WORK_SPECIFICATION_ID": sid("WORK_SPEC", "w.SPEC_K")},
        label="each contractor's daily capacity for each work specification in each district"))

    # --- the process each work order ran, and its steps -------------------------------------------------------
    s.append(Entity(
        "COMMON.WORKFLOW", f"{W}.L_PROJECTS_WO p JOIN {W}.W_WF_SPEC f ON f.WF_K = p.SPEC_K", sid("WO_PROCESS", "p.WORK_ORDER_N"),
        {"CREATION_DATE": "p.START_TS",
         "STATE": "IFF(p.END_TS < DATEADD(day, 1, '<% end_date %>'::DATE), 'Concluído', 'Em curso')",
         "WORKFLOW.VALID_FOR_START_DATE_TIME": "p.START_TS", "WORKFLOW.VALID_FOR_END_DATE_TIME": "p.END_TS",
         "WORKFLOW_SPECIFICATION_ID": sid("PRJ_SPEC", "p.SPEC_K"), "ENTITY_SPECIFICATION_ID": sid("PRJ_SPEC", "p.SPEC_K"),
         "ROOT_ENTITY.ID": "p.PROC_REF", "ROOT_ENTITY.NAME": "f.NAME",
         "ROOT_ENTITY.DESCRIPTION": "'Ordem de trabalho ' || p.WO_REF || ': ' || p.N_STEPS || ' passos, ' || p.N_VISITS "
                                    "|| IFF(p.N_VISITS = 1, ' visita', ' visitas') || ', EUR ' || TO_VARCHAR(p.COST_EUR, 'FM999990.00') "
                                    "|| ' pagos ao prestador'"},
        label="work-order processes (one per installation or repair work order)"))
    s.append(Entity(
        "COMMON.WORKFLOW_ACTIVTY", STEPS, STEP_ID,
        {"WORKFLOW_ACTIVITY_SPECIFICATION_ID": STEP_SPEC_ID, "ACTIVITY_SPEC_ID": STEP_SPEC_ID, "ENTITY_SPECIFICATION_ID": STEP_SPEC_ID,
         "ACTIVITY_NR": STEP_NR,
         "ACTIVITY.NAME": f"k.NAME || IFF({VISIT} AND s.VISIT_K = 2, ' (2.ª visita)', '')",
         "ACTIVITY.STATUS": "s.STATUS", "CREATION_DATE": "s.CREATED_TS",
         "INPUT": f"IFF({VISIT}, 'Ordem de trabalho ' || p.WO_REF || '; material: ' || v.RESOURCES, k.INPUT)",
         "OUTPUT": "s.OUTCOME",
         "PLANNED_START": iso("s.PLANNED_FROM"), "PLANNED_END": iso("s.PLANNED_TO"),
         "PLANNED_TENURE": f"IFF({VISIT}, {iso('s.SLOT_FROM')} || '/' || {iso('s.SLOT_TO')}, NULL)",
         "ACTIVITY.VALID_FOR_START_DATE_TIME": "s.ACTUAL_FROM", "ACTIVITY.VALID_FOR_END_DATE_TIME": "s.ACTUAL_TO",
         "ACTUAL_COST": "s.COST_EUR", "ACTUAL_COST_CURRENCY": eur("s.COST_EUR"),
         "PLANNED_DURATION": minutes("k.EXPECTED_MIN"), "ACTUAL_DURATION": duration("s.ACTUAL_FROM", "s.ACTUAL_TO"),
         "PROJECT_ELEMENT.STATUS": "s.STATUS", "PRIORITY": "p.PRIORITY",
         "TIMING_CONSTRAINT": f"IFF({VISIT}, 'Iniciar na janela marcada', NULL)",
         "TIMING_CONSTRAINT_DATE": f"IFF({VISIT}, s.SLOT_FROM, NULL)",
         # A visit's value: the contractor's price for the job done; a failed visit earns nothing.
         "BCWS": "s.PLANNED_EUR", "BCWS_CURRENCY": eur("s.PLANNED_EUR"),
         "BCWP": "IFF(s.PLANNED_EUR IS NULL, NULL, IFF(s.STATUS = 'Concluída', s.PLANNED_EUR, 0))", "BCWP_CURRENCY": eur("s.PLANNED_EUR"),
         "ACWP": "s.COST_EUR", "ACWP_CURRENCY": eur("s.COST_EUR"),
         "ROOT_ENTITY.ID": STEP_NR, "ROOT_ENTITY.NAME": f"k.NAME || IFF({VISIT} AND s.VISIT_K = 2, ' (2.ª visita)', '')",
         "ROOT_ENTITY.DESCRIPTION": "'Passo ' || s.SEQ || ' de ' || p.N_STEPS || ' da ordem de trabalho ' || p.WO_REF"},
        label="work-order steps (workflow activities)"))
    steps = f"{W}.W_WO_STEP s"
    s.append(Link("IDENTIFIES_ACTIVITIES_IN_W_ORKFLOW", steps,
                  {"WORKFLOW_ACTIVTY_ID": STEP_ID, "WORKFLOW_ID": sid("WO_PROCESS", "s.WORK_ORDER_N")},
                  label="work-order process -> its steps"))
    s.append(Link("AGGREGATES_ACTIVITY", steps,
                  {"WORKFLOW_ID": sid("WO_PROCESS", "s.WORK_ORDER_N"), "ACTIVITY_ID": STEP_ID},
                  label="work-order process -> the activities it aggregates (its steps)"))

    # --- the network directorate's people ----------------------------------------------------------------------
    staff = f"{W}.W_NET_STAFF s"
    s.append(Entity(
        "INDIVIDUAL", staff, PERSON,
        {"PARTY.ID": "s.STAFF_NO", "PARTY.VALID_FOR_START_DATE_TIME": "s.SINCE_DATE::TIMESTAMP_NTZ",
         "GENDER": "IFF(s.GENDER = 'F', 'Feminino', 'Masculino')",
         "ALIVE_DURING": "TO_VARCHAR(s.BIRTH_DATE, 'YYYY-MM-DD') || '/'", "SKILLS": "s.SKILLS"},
        label="network directorate staff (individuals)"))
    s.append(Entity(
        "INDIVIDUAL_NAME", staff, sid("STAFF_PERSON_NAME", f"{STAFF} + s.STAFF_K"),
        {"INDIVIDUAL_ID": PERSON, "PARTY_ID": PERSON, "LANGUAGE_ID": sid("LANGUAGE", "1"),
         "GIVEN_NAMES": "s.GIVEN1", "FAMILY_NAMES": STAFF_FAMILY, "PREFERRED_GIVEN_NAME": "s.GIVEN1",
         "FORMATTED_NAME": STAFF_NAME, "LEGAL_NAME": STAFF_NAME, "FORM_OF_ADDRESS": "IFF(s.GENDER = 'F', 'Eng.ª', 'Eng.')",
         "PARTY_NAME.VALID_FOR_START_DATE_TIME": "s.SINCE_DATE::TIMESTAMP_NTZ"},
        label="network directorate staff names"))

    # --- programmes and projects ----------------------------------------------------------------------------------
    s.append(Entity(
        "COMMON.COMPOUND_PROJECT", PROGRAMMES, PROGRAMME_ID,
        {"PROJECT_NR": "g.PROGRAMME_NR", "TITLE": "g.TITLE", "PROJECT.TYPE": "'Programa trimestral de capacidade da rede'",
         "VERSION_NR": "'1'",
         "ASSUMPTIONS": "'Ampliações decididas na revisão de capacidade do trimestre anterior; equipamento aos preços dos contratos-quadro; "
                        "trabalhos em janelas de manutenção (00h00-06h00, de segunda a quinta, fora de feriados)'",
         "CONSTRAINTS": "'Cada ampliação entra em serviço entre 3 e 9 semanas depois do início do trimestre, até ' "
                        "|| TO_VARCHAR(DATEADD(day, 63, g.WORKS_Q), 'YYYY-MM-DD')",
         "INCLUSIONS": "g.N_CELL || ' portadoras LTE em sites congestionados, ' || g.N_5G || ' sites 5G NR 3,6 GHz do plano 5G e ' "
                       "|| g.N_BACKHAUL || ' ligações de backhaul'",
         "PLANNED_DURATION": duration("g.APPROVED_TS", "g.PLANNED_END_TS"), "ACTUAL_DURATION": duration("g.APPROVED_TS", "g.ACTUAL_END_TS"),
         "CURRENT_DURATION": duration("g.APPROVED_TS", "COALESCE(g.ACTUAL_END_TS, g.PLANNED_END_TS)"),
         "BCWS": "g.BCWS_EUR", "BCWS_CURRENCY": "'EUR'", "BCWP": "g.BCWP_EUR", "BCWP_CURRENCY": "'EUR'",
         "ACWP": "g.ACWP_EUR", "ACWP_CURRENCY": "'EUR'", "PROJECT_ELEMENT.STATUS": "g.STATUS",
         "ROOT_ENTITY.ID": "g.PROGRAMME_NR", "ROOT_ENTITY.NAME": "g.TITLE",
         "ROOT_ENTITY.DESCRIPTION": "'Revisão de capacidade de ' || TO_VARCHAR(g.REVIEW_ON, 'YYYY-MM-DD') || ': ' || g.N_PROJECTS "
                                    "|| ' projetos, ' || g.N_DONE || ' concluídos; orçamento EUR ' || TO_VARCHAR(g.BUDGET_EUR, 'FM99999990.00')"},
        label="quarterly capacity programmes (compound projects)"))
    s.append(Link(
        "WORKS_PROGRAM", PROGRAMMES,
        {"WORKS_PROGRAM_ID": sid("PRJ_SMALL", f"{WORKS} + g.PROG_N"),
         "NAME": "'Obras do programa de capacidade ' || YEAR(g.WORKS_Q) || '-T' || QUARTER(g.WORKS_Q)",
         "DESCRIPTION": "'Investimento das ampliações aprovadas na revisão de ' || TO_VARCHAR(g.REVIEW_ON, 'YYYY-MM-DD') || ' (' || g.TITLE || ')'",
         "BUDGET": "g.BUDGET_EUR", "BUDGET_CURRENCY": "'EUR'", "DURATION": duration("g.APPROVED_TS", "g.PLANNED_END_TS"),
         "PROJECT_ID": PROGRAMME_ID},
        label="works programmes (budget of each quarterly programme)"))
    kind_type = ("CASE p.KIND WHEN 'BACKHAUL' THEN 'Ampliação de backhaul' WHEN '5G' THEN 'Expansão 5G NR 3,6 GHz (plano 5G)' "
                 "ELSE 'Ampliação de capacidade rádio' END")
    s.append(Entity(
        "COMMON.SIMPLE_PROJECT", PROJECTS, PROJECT_ID,
        {"PROJECT_NR": "p.PROJECT_NR", "TITLE": "p.TITLE", "PROJECT.TYPE": kind_type, "VERSION_NR": "'1'",
         "ASSUMPTIONS": "'Equipamento ao preço do contrato-quadro' || COALESCE(' com a ' || p.VENDOR, '') "
                        "|| '; trabalhos numa janela de manutenção (00h00-06h00)'",
         "CONSTRAINTS": "'Entrada em serviço até ' || TO_VARCHAR(p.LIVE_BY_TS, 'YYYY-MM-DD') || ', 9 semanas depois do início do trimestre'",
         "INCLUSIONS": "CASE WHEN p.KIND = 'BACKHAUL' THEN 'Equipamento e licença de capacidade da ligação, projeto de transmissão e ativação' "
                       "WHEN p.STEP = 3 THEN 'Antenas ativas e banda base 3,6 GHz nos 3 setores, projeto rádio, ativação e otimização' "
                       "ELSE 'Unidades rádio e licença da portadora nos 3 setores, projeto rádio, ativação e otimização' END",
         "EXCLUSIONS": "IFF(p.KIND = 'BACKHAUL', 'As células do site', 'O backhaul do site, ampliado em projeto próprio quando a revisão o decide')",
         "PLACE2_ID": sid("SITE", "p.SITE_N"), "PARENT_PROJECT_ID": sid("PRJ_PROJECT", f"{PROGRAMME} + p.PROG_N"),
         "PLANNED_DURATION": duration("p.APPROVED_TS", "p.PLANNED_ACCEPT_TS"), "ACTUAL_DURATION": duration("p.APPROVED_TS", "p.ACCEPTED_TS"),
         "CURRENT_DURATION": duration("p.APPROVED_TS", "COALESCE(p.ACCEPTED_TS, p.PLANNED_ACCEPT_TS)"),
         "BCWS": "p.BCWS_EUR", "BCWS_CURRENCY": "'EUR'", "BCWP": "p.BCWP_EUR", "BCWP_CURRENCY": "'EUR'",
         "ACWP": "p.ACWP_EUR", "ACWP_CURRENCY": "'EUR'",
         "PROJECT_ELEMENT.STATUS": "p.STATUS", "PRIORITY": "IFF(p.KIND = '5G', 2, 1)",
         "ROOT_ENTITY.ID": "p.PROJECT_NR", "ROOT_ENTITY.NAME": "p.TITLE",
         "ROOT_ENTITY.DESCRIPTION": "IFF(p.HOT_DAYS IS NULL, 'Plano 5G do trimestre', 'Revisão de capacidade: ' || p.HOT_DAYS "
                                    "|| IFF(p.KIND = 'BACKHAUL', ' dias com o backhaul', ' setores-dia') || ' acima do limite de planeamento') "
                                    "|| ' | ' || p.DISTRICT || ' | gestor do projeto: ' || p.PM_NAME || ' | orçamento EUR ' "
                                    "|| TO_VARCHAR(p.BUDGET_EUR, 'FM9999990.00')"},
        label="network upgrade projects (simple projects)"))
    s.append(Entity("COMMON.MILESTONE", TASKS, TASK_ID, task_values(True), where="t.IS_MILESTONE",
                    label="project milestones (approval, work order, in service)"))
    s.append(Entity("COMMON.SIMPLE_ACTIVITY", TASKS, TASK_ID, task_values(False), where="NOT t.IS_MILESTONE",
                    label="project tasks (design, equipment, works night, acceptance)"))
    reached = "t.IS_MILESTONE AND t.STATUS = 'Concluída'"
    s.append(Link("PROJECT_EVENT", TASKS, {"PROJECT_EVENT_ID": sid("PRJ_SMALL", f"{EVENT} + t.PROJECT_N * 10 + t.TASK_K")},
                  where=reached, label="project events (a milestone reached)"))
    s.append(Link("MILESTONE_GENERATES_EVENT", TASKS,
                  {"MILESTONE_ID": TASK_ID, "EVENT_ID": sid("PRJ_SMALL", f"{EVENT} + t.PROJECT_N * 10 + t.TASK_K")},
                  where=reached, label="milestone -> the event it raised"))

    # --- deliverables: the cell or backhaul link specification each project delivers --------------------------------
    s.append(Entity(
        "COMMON.ATOMIC_PROJECT_DELIVERABLE", PROJECTS, sid("PRJ_SMALL", "p.PROJECT_N"),
        # Resource specifications of catalog.py and topology.py: 6 LTE cell, 7 NR cell, 36 fibre and 37 microwave backhaul.
        {"RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "CASE WHEN p.KIND = 'BACKHAUL' THEN IFF(p.BH_KIND = 'FIBRA', 36, 37) "
                                                           "WHEN p.STEP = 3 THEN 7 ELSE 6 END")},
        label="project deliverables (the cell or link specification delivered)"))
    s.append(Link("PROJECT_ELEMENT_DELIVERS", PROJECTS,
                  {"PROJECT_DELIVERABLE_ID": sid("PRJ_SMALL", "p.PROJECT_N"), "PROJECT_ID": PROJECT_ID},
                  label="project -> its deliverable"))
    s.append(Link("PROJECT_ELEMENT_DELIVERS", PROJECTS,
                  {"PROJECT_DELIVERABLE_ID": sid("PRJ_SMALL", "p.PROJECT_N"), "PROJECT_ID": sid("PRJ_TASK", "p.PROJECT_N * 10 + 5")},
                  label="works night (task) -> the deliverable it puts in place"))

    # --- who: sponsors, managers, their hours, the vendor and the night crew -----------------------------------------
    prog_staff = f"{PROGRAMMES} JOIN {W}.W_NET_STAFF s ON s.STAFF_K = g.{{k}}"
    prog_done = "g.STATUS = 'Concluído'"
    s.append(Entity(
        "ENGAGED_PARTY.PROJECT_SPONSOR", prog_staff.format(k="SPONSOR_K"), sid("PRJ_ROLE", f"{SPONSOR} + g.PROG_N"),
        role_values("s.STAFF_K", "g.APPROVED_TS", "g.ACTUAL_END_TS", prog_done, "'PATROCINADOR-' || g.PROGRAMME_NR",
                    "'Patrocinador do programa'", f"s.TITLE || ', ' || {STAFF_NAME} || ': ' || g.TITLE"),
        label="programme sponsors (the network director)"))
    s.append(Entity(
        "ENGAGED_PARTY.PROJECT_MANAGER", prog_staff.format(k="MANAGER_K"), sid("PRJ_ROLE", f"{PROG_MANAGER} + g.PROG_N"),
        role_values("s.STAFF_K", "g.APPROVED_TS", "g.ACTUAL_END_TS", prog_done, "'GESTOR-' || g.PROGRAMME_NR",
                    "'Gestor do programa'", f"s.TITLE || ', ' || {STAFF_NAME} || ': ' || g.TITLE"),
        label="programme managers (the head of network planning)"))
    s.append(Entity(
        "ENGAGED_PARTY.PROJECT_MANAGER", PROJECTS, sid("PRJ_ROLE", "p.PROJECT_N"),
        dict(role_values("p.PM_STAFF_K", "p.APPROVED_TS", "p.ACCEPTED_TS", "p.STATUS = 'Concluído'", "'GESTOR-' || p.PROJECT_NR",
                         "'Gestor do projeto'", "p.PM_NAME || ': ' || p.TITLE"),
             PARTY_RESOURCE_ID=sid("PRJ_RESOURCE", "p.PROJECT_N")),
        label="project managers (the regional radio or transmission engineer)"))
    s.append(Link("PARTY_ROLE_INVOLVED_WITH", PROGRAMMES,
                  {"PROJECT_ELEMENT_ID": PROGRAMME_ID, "PARTY_ROLE_ID": sid("PRJ_ROLE", f"{SPONSOR} + g.PROG_N")},
                  label="programme -> sponsor"))
    s.append(Link("PARTY_ROLE_INVOLVED_WITH", PROGRAMMES,
                  {"PROJECT_ELEMENT_ID": PROGRAMME_ID, "PARTY_ROLE_ID": sid("PRJ_ROLE", f"{PROG_MANAGER} + g.PROG_N")},
                  label="programme -> programme manager"))
    s.append(Link("PARTY_ROLE_INVOLVED_WITH", PROJECTS,
                  {"PROJECT_ELEMENT_ID": PROJECT_ID, "PARTY_ROLE_ID": sid("PRJ_ROLE", "p.PROJECT_N")},
                  label="project -> project manager"))
    # The radio vendor of the site supplies a cell project's equipment (partners.py's vendor roles).
    s.append(Link("PARTY_ROLE_INVOLVED_WITH",
                  f"{PROJECTS} JOIN {W}.W_EXT_ORG e ON e.ORG_KIND = 'FORNECEDOR_REDE' AND e.NAME = p.VENDOR",
                  {"PROJECT_ELEMENT_ID": PROJECT_ID, "PARTY_ROLE_ID": sid("VENDOR_ROLE", "e.ORG_N")},
                  label="cell project -> radio vendor"))
    s.append(Entity(
        "COMMON.PARTY_RESOURCE", PROJECTS, sid("PRJ_RESOURCE", "p.PROJECT_N"),
        {"COST": "((p.DESIGN_H + p.ACCEPT_H) * p.RATE_EUR_H)::NUMBER(12, 2)", "COST_CURRENCY": "'EUR'", "SKILLS": "p.PM_SKILLS",
         "ALLOCATED_PROJECT_RESOURCE.ID": "'REC-' || p.PROJECT_NR",
         "QTY": "(p.DESIGN_H + p.ACCEPT_H)::INT || ' h'",
         "ACTUAL_COST": "((p.DESIGN_ACTUAL_H + COALESCE(p.ACCEPT_ACTUAL_H, 0)) * p.RATE_EUR_H)::NUMBER(12, 2)", "ACTUAL_COST_CURRENCY": "'EUR'"},
        label="project managers' hours on their projects (party resources)"))
    s.append(Entity(
        "COMMON.GENERAL_PROJECT_RESOURCE_ALLOCATION", PROJECTS, sid("PRJ_ALLOCATION", "p.PROJECT_N * 10 + 5"),
        {"ALLOCATION_DATE": "p.ORDERED_TS",
         "RESERVED_FOR": "'Operações de rede ' || p.REGION || ', noite de ' || TO_VARCHAR(p.LIVE_ON, 'YYYY-MM-DD')",
         "WORK_ORDER_ITEM_ID": f"IFF(p.NWO_N IS NULL, NULL, {sid('NET_WO_ITEM', 'p.NWO_N')})",
         "ACTIVITY_ID": sid("PRJ_TASK", "p.PROJECT_N * 10 + 5")},
        label="night crew of network operations allocated to each works night"))

    # --- the plan's goal target: SnowTelco as an organisation -------------------------------------------------------
    s.append(Entity(
        "ENTERPRISE.GOAL_TARGET_ENTITY_TYPE", f"(SELECT MIN(APPROVED_DATE)::TIMESTAMP_NTZ AS SINCE FROM {W}.W_PLAN) x", sid("PRJ_SPEC", GOAL_TYPE),
        {"CREATION_DATE": "x.SINCE", "VALID_FOR_START_DATE_TIME": "x.SINCE",
         "ROOT_ENTITY.ID": "'TIPO-ALVO-EMPRESA'", "ROOT_ENTITY.NAME": "'Empresa (organização)'",
         "ROOT_ENTITY.DESCRIPTION": "'Tipo das entidades a que se aplicam os objetivos do plano anual: a SnowTelco como organização "
                                    "(papel ALVO-OBJETIVOS-SNOWTELCO)'"},
        label="goal target entity type (the company)"))
    return s


def checks() -> str:
    """Storyline rows (V_RESULT, warn only): processes, visit costs and projects, read from SID."""
    def row(name: str, value: str, ok: str, target: str) -> str:
        return (f"SELECT 'STORY', '{name} = ' || TO_VARCHAR({value}), IFF({ok}, 'OK', 'WARN'), '{target}', "
                "CURRENT_TIMESTAMP()::TIMESTAMP_NTZ FROM v")

    def of(table: str, key: str, code: str) -> str:
        return f"SID_CORE.{table} WHERE FLOOR({key} / 1e13) = {CODES[code]}"
    return f"""
-- Work-order processes and network projects (02_world_99b): one process per work order, the
-- visits costing what the contractors invoiced, one project per upgrade, and the links other
-- modules set to them (the work done to its visit, an upgrade's work order to its works night,
-- the plan's goal target role to its type).
INSERT INTO {W}.V_RESULT
WITH v AS (
  SELECT (SELECT COUNT(*) FROM {of('COMMON.WORKFLOW', 'WORKFLOW_ID', 'WO_PROCESS')}) AS PROCESSES,
         (SELECT COUNT(*) FROM {of('COMMON.WORK_ORDER', 'WORK_ORDER_ID', 'WORK_ORDER')}) AS WORK_ORDERS,
         (SELECT COALESCE(SUM(ACTUAL_COST), 0) FROM {of('COMMON.ACTIVITY', 'ACTIVITY_ID', 'WO_STEP')}) AS VISIT_EUR,
         (SELECT SUM(AMOUNT_NET::NUMBER(38, 2)) FROM {W}.W_CONTRACTOR_INVOICE) AS INVOICED_EUR,
         (SELECT COUNT(*) FROM {of('COMMON.SIMPLE_PROJECT', 'SIMPLE_PROJECT_ID', 'PRJ_PROJECT')}) AS PROJECTS,
         (SELECT COUNT(*) FROM {W}.W_PROJECT) AS UPGRADES,
         (SELECT COUNT_IF(ACTIVITY_ID IS NULL) FROM {of('COMMON.WORK', 'WORK_ID', 'WORK')}) AS WORK_NO_STEP,
         (SELECT COUNT(*) FROM SID_CORE.COMMON.WORK_ORDER o JOIN {W}.W_NETWORK_WORK_ORDER w ON o.WORK_ORDER_ID = {sid('NET_WO', 'w.NWO_N')}
          WHERE w.KIND IN ('CAPACIDADE', 'BACKHAUL') AND o.PROJECT_ELEMENT_ID IS NULL) AS UPGRADE_WO_NO_TASK,
         (SELECT COUNT_IF(GOAL_TARGET_ENTITY_TYPE_ID IS NULL) FROM SID_CORE.ENTERPRISE.GOAL_TARGET_PART_ROLE) AS TARGET_NO_TYPE
)
{row("Work orders with a process (processes of work orders)", "PROCESSES || ' of ' || WORK_ORDERS",
     "PROCESSES = WORK_ORDERS AND PROCESSES > 0", "every installation and repair work order")}
UNION ALL
{row("Cost of the visit steps against the contractor invoices (EUR, before VAT)", "VISIT_EUR || ' vs ' || INVOICED_EUR",
     "VISIT_EUR = INVOICED_EUR", "equal")}
UNION ALL
{row("Upgrade projects (upgrades the capacity reviews ordered)", "PROJECTS || ' of ' || UPGRADES", "PROJECTS = UPGRADES", "one each")}
UNION ALL
{row("Work done without the visit step that did it (WORK.ACTIVITY_ID)", "WORK_NO_STEP", "WORK_NO_STEP = 0", "0 (fulfilment.py)")}
UNION ALL
{row("Upgrade work orders without their works-night task (PROJECT_ELEMENT_ID)", "UPGRADE_WO_NO_TASK", "UPGRADE_WO_NO_TASK = 0",
     "0 (network_depth.py)")}
UNION ALL
{row("Goal target roles without their entity type", "TARGET_NO_TYPE", "TARGET_NO_TYPE = 0", "0 (plan.py)")};
"""
