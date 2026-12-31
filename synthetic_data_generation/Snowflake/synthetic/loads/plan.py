"""The annual plan (02_world_94_plan.sql) as SID Goals. Each company KPI of the business
scorecard is a MetricDefinition (KPI-EMP-*) with a monthly target measure (MetricDefMeasure,
P1M). Each plan year has one Goal per KPI ("Plano 2026: receita de retalho"), approved by the
executive committee in the December before, owned by SnowTelco (PartyRoleOwns) and measured
in the KPI's unit (DefinesGoalUnitOfMeasure). The goal specifications belong to one goal model,
the business scorecard, and target SnowTelco as a company (GoalTargetPartRole); the goals are
set by the executive committee (GoalPartyRole), both roles of SnowTelco's organisation. The
goal's monthly targets are MetricMeasures of it, one measure group per plan month."""
from __future__ import annotations

from sidload import Entity, Link

from .ids import W, register, sid

register("plan", {"PLAN_GOAL_TYPE": 50, "PLAN_GOAL_SPEC": 51, "PLAN_GOAL": 52, "PLAN_MEASURE_GROUP": 53, "PLAN_TARGET": 54,
                  "PLAN_GOAL_MODEL": 55, "PLAN_TARGET_ROLE": 56, "PLAN_OWNER_ROLE": 57})

# The company KPIs take the metric definition numbers after the operational KPIs of performance.py.
KPI_DEF = "100 + k.KPI_N"
KPI_MEASURE = "(100 + k.KPI_N) * 10 + 1"
KPI_DEF_GROUP = "100"
KPIS = f"""(SELECT k.*, (SELECT MIN(APPROVED_DATE) FROM {W}.W_PLAN)::TIMESTAMP_NTZ AS SINCE,
        CASE k.KPI_N WHEN 1 THEN 1 WHEN 7 THEN 3 WHEN 8 THEN 3 WHEN 9 THEN 3 ELSE 2 END AS GOAL_TYPE_N
 FROM {W}.W_PLAN_KPI k) k"""
GOAL_TYPES = """(SELECT column1 AS N, column2 AS NAME, column3 AS DESCR FROM VALUES
  (1, 'Financeiro', 'Objetivos de receita do plano anual'),
  (2, 'Comercial', 'Objetivos de clientes, entradas, saídas e acessos do plano anual'),
  (3, 'Qualidade de serviço', 'Objetivos de atendimento, rede e reclamações do plano anual')) v"""
GOALS = f"""(SELECT p.PLAN_YEAR, p.APPROVED_DATE, k.* FROM {W}.W_PLAN p CROSS JOIN {KPIS}) k"""
GOAL_N = "k.PLAN_YEAR * 100 + k.KPI_N"
SHORT = "REPLACE(k.KPI_CODE, 'KPI-EMP-', '')"
MONTHS = f"(SELECT DISTINCT PLAN_YEAR, MONTH_START FROM {W}.W_PLAN_TARGET) m"
GROUP_N = "m.PLAN_YEAR * 100 + MONTH(m.MONTH_START)"
TARGETS = f"(SELECT t.*, t.PLAN_YEAR AS PY FROM {W}.W_PLAN_TARGET t) t"


def specs() -> list:
    s: list = []
    # --- the company KPIs and their monthly target measure ---------------------------------------
    s.append(Link(
        "COMMON.METRIC_DEFINITION", KPIS,
        {"METRIC_DEFINITION_ID": sid("METRIC_DEF", KPI_DEF), "ID": "k.KPI_CODE", "NAME": "k.NAME",
         "DESCRIPTION": "k.DESCRIPTION || ' [' || k.UNIT || ']'", "COLLECTION_TYPE": "'Indicador de gestão (mensal)'",
         "METRIC_LEVEL": "'Empresa'", "PERSPECTIVE": "k.PERSPECTIVE", "STATUS": "'Ativo'", "ENTRY_DATE": "k.SINCE",
         "LAST_USED": "'<% end_date %>'::TIMESTAMP_NTZ", "VALID_FOR_START_DATE_TIME": "k.SINCE"},
        label="company KPIs of the business scorecard"))
    s.append(Link(
        "METRIC_DEF_MEASURE_GROUP", "(SELECT 1 AS N) x",
        {"METRIC_DEF_MEASURE_GROUP_ID": sid("METRIC_DEF_MEASURE_GROUP", KPI_DEF_GROUP), "NAME": "'Objetivos mensais do plano anual'"},
        label="plan target measure group"))
    s.append(Link(
        "METRIC_DEF_MEASURE", KPIS,
        {"METRIC_DEF_MEASURE_ID": sid("METRIC_DEF_MEASURE", KPI_MEASURE), "ACCURACY": "IFF(k.UNIT = 'n.º', 0, 2)",
         "CAPTURE_FREQUENCY": "'Mensal'", "CAPTURE_METHOD": "'Plano anual aprovado pela Comissão Executiva'",
         "CAPTURE_PERIOD": "'P1M'", "UNIT_OF_MEASURE": "k.UNIT", "VALUE_TYPE": "IFF(k.UNIT = 'n.º', 'integer', 'decimal')",
         "VALID_FOR_START_DATE_TIME": "k.SINCE", "METRIC_DEFINITION_ID": sid("METRIC_DEF", KPI_DEF),
         "METRIC_DEF_MEASURE_GROUP_ID": sid("METRIC_DEF_MEASURE_GROUP", KPI_DEF_GROUP)},
        label="company KPIs -> monthly target measure"))

    # --- the goals: one per plan year and KPI --------------------------------------------------
    since = f"(SELECT MIN(APPROVED_DATE) FROM {W}.W_PLAN)::TIMESTAMP_NTZ"
    s.append(Entity(
        "GOAL_MODEL", "(SELECT 1 AS N) x", sid("PLAN_GOAL_MODEL", "1"),
        {"CREATION_DATE": since, "VALID_FOR_START_DATE_TIME": since,
         "ROOT_ENTITY.ID": "'MODELO-OBJETIVOS-EMPRESA'", "ROOT_ENTITY.NAME": "'Scorecard de gestão da SnowTelco'",
         "ROOT_ENTITY.DESCRIPTION": "'Objetivos anuais da empresa, com metas mensais por indicador de gestão (KPI-EMP)'"},
        label="goal model (the business scorecard)"))
    s.append(Entity(
        "GOAL_TARGET_PART_ROLE", "(SELECT 1 AS N) x", sid("PLAN_TARGET_ROLE", "1"),
        {"CREATION_DATE": since, "GOAL_TARGET_PART_ROLE.VALID_FOR_START_DATE_TIME": since,
         "GOAL_TARGET_ENTITY_TYPE_ID": sid("PRJ_SPEC", "9000000000001"),  # the company as an organisation (projects.py, data release V5)
         "PARTY_ID": sid("PROVIDER_PARTY", "1"), "ORGANIZATION_ID": sid("PROVIDER_PARTY", "1"),
         "PARTY_ROLE.STATUS": "'Ativo'", "PARTY_ROLE.VALID_FOR_START_DATE_TIME": since,
         "ROOT_ENTITY.ID": "'ALVO-OBJETIVOS-SNOWTELCO'", "ROOT_ENTITY.NAME": "'SnowTelco (empresa)'",
         "ROOT_ENTITY.DESCRIPTION": "'Entidade a que se aplicam os objetivos do plano anual'"},
        label="goal target role (SnowTelco as a company)"))
    s.append(Entity(
        "GOAL_PARTY_ROLE", "(SELECT 1 AS N) x", sid("PLAN_OWNER_ROLE", "1"),
        {"CREATION_DATE": since, "PARTY_ID": sid("PROVIDER_PARTY", "1"), "ORGANIZATION_ID": sid("PROVIDER_PARTY", "1"),
         "PARTY_ROLE.STATUS": "'Ativo'", "PARTY_ROLE.VALID_FOR_START_DATE_TIME": since,
         "ROOT_ENTITY.ID": "'COMISSAO-EXECUTIVA'", "ROOT_ENTITY.NAME": "'Comissão Executiva'",
         "ROOT_ENTITY.DESCRIPTION": "'Aprova o plano anual e os seus objetivos em dezembro do ano anterior'"},
        label="goal owner role (the executive committee)"))
    s.append(Entity(
        "GOAL_TYPE", GOAL_TYPES, sid("PLAN_GOAL_TYPE", "v.N"),
        {"CREATION_DATE": f"(SELECT MIN(APPROVED_DATE) FROM {W}.W_PLAN)::TIMESTAMP_NTZ",
         "VALID_FOR_START_DATE_TIME": f"(SELECT MIN(APPROVED_DATE) FROM {W}.W_PLAN)::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'TIPO-OBJETIVO-' || v.N", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
        label="goal types (financial, commercial, quality of service)"))
    s.append(Entity(
        "GOAL_SPECIFICATION", KPIS, sid("PLAN_GOAL_SPEC", "k.KPI_N"),
        {"GOAL_TYPE_ID": sid("PLAN_GOAL_TYPE", "k.GOAL_TYPE_N"), "GOAL_MODEL_ID": sid("PLAN_GOAL_MODEL", "1"),
         "GOAL_TARGET_PART_ROLE_ID": sid("PLAN_TARGET_ROLE", "1"), "ENTITY_SPECIFICATION.STATUS": "'Ativo'",
         "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "k.SINCE",
         "ROOT_ENTITY.ID": f"'OBJ-' || {SHORT}", "ROOT_ENTITY.NAME": "'Objetivo anual: ' || LOWER(k.NAME)",
         "ROOT_ENTITY.DESCRIPTION": "k.DESCRIPTION"},
        label="goal specifications (one per company KPI)"))
    s.append(Entity(
        "GOAL", GOALS, sid("PLAN_GOAL", GOAL_N),
        {"CREATION_DATE": "k.APPROVED_DATE::TIMESTAMP_NTZ", "STATE": "'Aprovado'",
         "VALID_FOR_START_DATE_TIME": "DATE_FROM_PARTS(k.PLAN_YEAR, 1, 1)::TIMESTAMP_NTZ",
         "VALID_FOR_END_DATE_TIME": "DATE_FROM_PARTS(k.PLAN_YEAR, 12, 31)::TIMESTAMP_NTZ",
         "GOAL_SPECIFICATION_ID": sid("PLAN_GOAL_SPEC", "k.KPI_N"), "ENTITY_SPECIFICATION_ID": sid("PLAN_GOAL_SPEC", "k.KPI_N"),
         "GOAL_PARTY_ROLE_ID": sid("PLAN_OWNER_ROLE", "1"),
         "ROOT_ENTITY.ID": f"'PLANO-' || k.PLAN_YEAR || '-' || {SHORT}",
         "ROOT_ENTITY.NAME": "'Plano ' || k.PLAN_YEAR || ': ' || LOWER(k.NAME)",
         "ROOT_ENTITY.DESCRIPTION": "'Plano anual ' || k.PLAN_YEAR || ', aprovado pela Comissão Executiva em ' "
                                    "|| TO_VARCHAR(k.APPROVED_DATE, 'DD/MM/YYYY') || '; objetivos mensais em ' || k.UNIT"},
        label="annual plan goals (one per plan year and KPI)"))
    s.append(Link(
        "DEFINES_GOAL_UNIT_OF_MEASURE", GOALS,
        {"GOAL_ID": sid("PLAN_GOAL", GOAL_N), "METRIC_DEFINITION_ID": sid("METRIC_DEF", KPI_DEF)},
        label="goal -> its KPI"))
    s.append(Link(
        "PARTY_ROLE_OWNS", GOALS,
        {"PARTY_ROLE_ID": sid("SERVICE_PROVIDER", "1"), "GOAL_ID": sid("PLAN_GOAL", GOAL_N)},
        label="goal -> owner (SnowTelco)"))

    # --- the monthly targets ---------------------------------------------------------------------
    s.append(Link(
        "METRIC_MEASURE_GROUP", MONTHS,
        {"METRIC_MEASURE_GROUP_ID": sid("PLAN_MEASURE_GROUP", GROUP_N),
         "MEASURE_DATE_TIME": "TO_VARCHAR(m.MONTH_START, 'YYYY-MM-DD\"T\"HH24:MI:SS')",
         "NAME": "'Plano ' || m.PLAN_YEAR || ' - objetivos de ' || TO_VARCHAR(m.MONTH_START, 'YYYY-MM')"},
        label="plan months (one measure group per plan month)"))
    s.append(Link(
        "METRIC_DEF_MEASURE_GROUP_DEFINES", MONTHS,
        {"METRIC_MEASURE_GROUP_ID": sid("PLAN_MEASURE_GROUP", GROUP_N),
         "METRIC_DEF_MEASURE_GROUP_ID": sid("METRIC_DEF_MEASURE_GROUP", KPI_DEF_GROUP)},
        label="plan month -> target measure group"))
    s.append(Link(
        "METRIC_MEASURE", TARGETS,
        {"METRIC_MEASURE_ID": sid("PLAN_TARGET", "t.PY * 10000 + t.KPI_N * 100 + MONTH(t.MONTH_START)"), "VALUE": "TO_VARCHAR(t.TARGET)",
         "ROOT_ENTITY_ID": sid("PLAN_GOAL", "t.PY * 100 + t.KPI_N"),
         "METRIC_DEF_MEASURE_ID": sid("METRIC_DEF_MEASURE", "(100 + t.KPI_N) * 10 + 1"),
         "METRIC_MEASURE_GROUP_ID": sid("PLAN_MEASURE_GROUP", "t.PY * 100 + MONTH(t.MONTH_START)")},
        label="monthly plan targets"))
    return s
