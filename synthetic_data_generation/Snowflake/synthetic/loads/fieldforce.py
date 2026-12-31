"""Field force and stock: the contractor field-service firms and their
technicians (people, names, badges, roles, skills, dispatch pools, service
areas and work schedules), the work specifications of installation and repair
visits and the technician assigned to each visit; stock items (SIM cards,
routers, TV boxes and handsets) with their characteristics and the resource and
product specifications they realize, the warehouses and shops at their street
addresses, month-end stock levels and restock requests."""
from __future__ import annotations

from sidload import Entity, Link

from .catalog import vals
from .ids import W, q, register, sid

register("fieldforce", {
    "FF_ROLE_SPEC": 133, "FF_WORK_TYPE": 134, "FF_BADGE": 135, "FF_AREA": 136, "FF_AREA_NAME": 137,
    "FF_POOL": 138, "FF_POOL_MEMBER": 139, "FF_SCHEDULE": 140, "FF_RESERVATION": 141,
    "FF_ITEM_CHAR": 142, "FF_ITEM_CHAR_USE": 143, "FF_ITEM_CHAR_VALUE": 144, "FF_ITEM_CHAR_VALUE_USE": 145,
    "FF_ITEM_RES_CHOICE": 146, "FF_MUNICIPALITY": 147, "FF_MUNICIPALITY_NAME": 148, "FF_MUNICIPALITY_IN": 149,
})

OUTLINE_ACCURACY = "50 m (limites da CAOP simplificados, WGS84)"

SKILLS = [  # n, dispatch pool (W_WORK_SPEC.SKILL_POOL) whose jobs need it, name
    (1, "ALL", "Fibra ótica (FTTH/GPON)"),
    (2, "SAT", "Televisão por satélite (DTH)"),
    (3, "COPPER", "Cobre (ADSL e voz fixa)"),
]
ROLE_SPECS = [  # n, code, name, description; 1-4 = technicians by dispatch pool (POOL_K)
    (1, "TEC-FIBRA", "Técnico de campo - fibra e equipamento",
     "Instalação e reparação de fibra ótica (FTTH) e substituição de routers e boxes"),
    (2, "TEC-SATELITE", "Técnico de campo - especialista em satélite", "Instalação de televisão por satélite (DTH)"),
    (3, "TEC-COBRE", "Técnico de campo - especialista em cobre", "Instalação e reparação de ADSL e voz fixa"),
    (4, "TEC-REFORCO", "Técnico de campo - equipa de reforço",
     "Técnico multiespecialista que faz as visitas acima da capacidade diária das equipas do distrito"),
    (5, "COLAB-PRESTADOR", "Colaborador de prestador de serviços técnicos",
     "Técnico ao serviço de uma empresa subcontratada de instalação e reparação"),
    (6, "PRESTADOR-TECNICO", "Prestador de serviços técnicos",
     "Empresa subcontratada para instalações e reparações em casa do cliente"),
]
POOL_SCOPES = [  # pool k, jobs the pool takes (02_world_86: at most 7 visits a technician-day, then reinforcement)
    (1, "Instalação e reparação de fibra (FTTH) e substituição de equipamento"),
    (2, "Instalação de televisão por satélite"),
    (3, "Instalação e reparação em cobre (ADSL e voz fixa)"),
    (4, "Reforço: visitas acima de 7 por técnico e dia, em todas as especialidades"),
]
WORK_TYPES = [(1, "Instalação"), (2, "Reparação")]
ITEM_CHARS = [  # n, name, value type, unit, description
    (1, "Fabricante", "string", None, "Marca do equipamento"),
    (2, "Sistema operativo", "string", None, "Sistema operativo do telemóvel"),
    (3, "Tecnologia móvel", "string", None, "Geração de rede móvel mais recente que o telemóvel suporta"),
    (4, "TAC (Type Allocation Code)", "string", None, "Primeiros 8 dígitos do IMEI, atribuídos pela GSMA ao modelo"),
    (5, "Data de lançamento", "date", None, "Data de lançamento comercial do modelo"),
    (6, "Preço de lançamento", "decimal", "EUR", "Preço de venda recomendado na UE no lançamento (versão base, IVA incluído)"),
]
# Appointment slots of the visits (02_world_85_orders: W_VISIT).
SCHEDULE = ("Marcações em janelas de 2 horas: de segunda a sexta 09:00-11:00, 11:00-13:00, 14:00-16:00 e 16:00-18:00; "
            "ao sábado 09:00-11:00 e 11:00-13:00; sem marcações ao domingo")

PRELUDE = f"""
-- Districts and autonomous regions the contractors serve, numbered as ISO 3166-2:PT
-- (01-18 mainland districts, 20 Azores, 30 Madeira).
CREATE OR REPLACE TABLE {W}.L_FIELDFORCE_AREA AS
SELECT DISTINCT CASE REGION_TYPE WHEN 'azores' THEN 20 WHEN 'madeira' THEN 30 ELSE LEFT(DICOFRE, 2)::INT END AS AREA_N,
       DISTRICT, REGION_TYPE
FROM {W}.W_MUNI;
-- Technicians with their name, contractor, area, dispatch pool (k: 1 fibre and equipment,
-- 2 satellite, 3 copper, 4 reinforcement) and badge number at their contractor (hiring order).
CREATE OR REPLACE TABLE {W}.L_FIELDFORCE_TECH AS
SELECT t.*, n.GIVEN1, COALESCE(NULLIF(n.FAMILY_MOTHER, n.FAMILY_FATHER) || ' ', '') || n.FAMILY_FATHER AS FAMILY_NAMES,
       c.NAME AS CONTRACTOR_NAME, a.AREA_N,
       CASE t.DISPATCH_POOL WHEN 'ALL' THEN 1 WHEN 'SAT' THEN 2 WHEN 'COPPER' THEN 3 ELSE 4 END AS POOL_K,
       UPPER(LEFT({W}.SYN_ASCII(c.NAME), 3)) || '-'
         || LPAD(ROW_NUMBER() OVER (PARTITION BY t.CONTRACTOR_N ORDER BY t.HIRE_DATE, t.TECH_N)::VARCHAR, 4, '0') AS EMPLOYEE_NR
FROM {W}.W_TECHNICIAN t
JOIN {W}.W_TECHNICIAN_NAME n ON n.TECH_N = t.TECH_N
JOIN {W}.W_CONTRACTOR c ON c.CONTRACTOR_N = t.CONTRACTOR_N
JOIN {W}.L_FIELDFORCE_AREA a ON a.DISTRICT = t.DISTRICT;
-- Skills each technician holds (k as in SKILLS; everyone has fibre) and those their pool requires.
CREATE OR REPLACE TABLE {W}.L_FIELDFORCE_TECH_SKILL AS
SELECT t.TECH_N, k.SKILL_K,
       k.SKILL_K = 1 OR (k.SKILL_K = 2 AND t.DISPATCH_POOL IN ('SAT', 'REFORCO'))
         OR (k.SKILL_K = 3 AND t.DISPATCH_POOL IN ('COPPER', 'REFORCO')) AS IS_REQUIRED
FROM {W}.L_FIELDFORCE_TECH t
JOIN (SELECT 1 AS SKILL_K UNION ALL SELECT 2 UNION ALL SELECT 3) k
  ON k.SKILL_K = 1 OR (k.SKILL_K = 2 AND t.HAS_SAT) OR (k.SKILL_K = 3 AND t.HAS_COPPER);
-- Dispatch pools: one per district and pool.
CREATE OR REPLACE TABLE {W}.L_FIELDFORCE_POOL AS
SELECT AREA_N * 10 + POOL_K AS POOL_N, AREA_N, POOL_K, DISTRICT, CONTRACTOR_N, COUNT(*) AS N_TECHNICIANS
FROM {W}.L_FIELDFORCE_TECH GROUP BY AREA_N, POOL_K, DISTRICT, CONTRACTOR_N;
-- Stock items with their resource specification (catalog.py: 1 SIM, 2 handset, 3 fibre router,
-- 4 DSL router, 5 TV box) and handset data. Routers and TV boxes get a category prefix on the
-- SKU, because fibre and DSL routers share model names in the world model. Some model names
-- already start with the brand (Xiaomi 13T).
CREATE OR REPLACE TABLE {W}.L_FIELDFORCE_ITEM AS
SELECT i.ITEM_N, i.DEVICE_TYPE, i.BRAND, i.MODEL, i.LAUNCH_DATE, i.LAUNCH_PRICE_EUR, h.OS, h.IS_5G, h.TAC,
       CASE i.DEVICE_TYPE WHEN 'SIM' THEN 1 WHEN 'HANDSET' THEN 2 WHEN 'ONT_ROUTER' THEN 3 WHEN 'ROUTER_DSL' THEN 4 ELSE 5 END AS RES_SPEC_N,
       CASE i.DEVICE_TYPE WHEN 'ONT_ROUTER' THEN 'ONT-' WHEN 'ROUTER_DSL' THEN 'RDSL-' WHEN 'TV_BOX' THEN 'BOX-' ELSE '' END || i.SKU AS SKU,
       IFF(i.BRAND IS NULL OR STARTSWITH(i.MODEL, i.BRAND), i.MODEL, i.BRAND || ' ' || i.MODEL) AS CODE_MODEL
FROM {W}.W_STOCK_ITEM i
LEFT JOIN {W}.REF_HANDSET h ON i.DEVICE_TYPE = 'HANDSET' AND h.BRAND = i.BRAND AND h.MODEL = i.MODEL;
-- Characteristic values of each stock item (k as in ITEM_CHARS), where the item has one.
CREATE OR REPLACE TABLE {W}.L_FIELDFORCE_ITEM_CHAR AS
SELECT * FROM (
  SELECT i.ITEM_N, v.CHAR_K, v.VALUE_TYPE, v.UNIT,
         CASE v.CHAR_K WHEN 1 THEN i.BRAND WHEN 2 THEN i.OS
                       WHEN 3 THEN CASE WHEN i.IS_5G THEN '5G' WHEN NOT i.IS_5G THEN '4G (LTE)' END
                       WHEN 4 THEN i.TAC WHEN 5 THEN TO_VARCHAR(i.LAUNCH_DATE, 'YYYY-MM-DD')
                       ELSE TO_VARCHAR(i.LAUNCH_PRICE_EUR::NUMBER(10, 2)) END AS VALUE
  FROM {W}.L_FIELDFORCE_ITEM i
  CROSS JOIN {vals(["CHAR_K", "VALUE_TYPE", "UNIT"], [(n, t, u) for n, _, t, u, _ in ITEM_CHARS])}
) WHERE VALUE IS NOT NULL;
"""

TECH = f"{W}.L_FIELDFORCE_TECH t"
PERSON = sid("STAFF_PERSON", "t.TECH_N")
CONTRACTOR_ORG = sid("EXT_ORG", "200 + t.CONTRACTOR_N")      # partners.py (W_EXT_ORG.ORG_N = 200 + CONTRACTOR_N)
TECH_CODE = "'TEC-' || LPAD(t.TECH_N::VARCHAR, 5, '0')"
# Contractors with their external organisation (partners.py loads one per contractor with technicians).
CONTRACTORS = f"{W}.W_CONTRACTOR c JOIN {W}.W_EXT_ORG e ON e.ORG_N = 200 + c.CONTRACTOR_N"
SKILL_TEXT = (f"{q(SKILLS[0][2])} || IFF(t.HAS_SAT, {q('; ' + SKILLS[1][2])}, '')"
              f" || IFF(t.HAS_COPPER, {q('; ' + SKILLS[2][2])}, '')")

# Visits with the technician who made them and the pool he was drawn from.
VISITS = f"""(SELECT vt.VISIT_N, vt.WORK_ORDER_N, vt.TECH_N, v.FAILED, v.FAIL_REASON, v.SLOT_FROM, v.SLOT_TO,
        t.AREA_N * 10 + t.POOL_K AS POOL_N
 FROM {W}.W_VISIT_TECH vt
 JOIN {W}.W_VISIT v ON v.VISIT_N = vt.VISIT_N
 JOIN {W}.L_FIELDFORCE_TECH t ON t.TECH_N = vt.TECH_N) v"""

WORK_SPECS = f"""{W}.W_WORK_SPEC w
JOIN {vals(["N", "POOL", "NAME"], SKILLS)} ON v.POOL = w.SKILL_POOL
CROSS JOIN (SELECT MIN(SINCE_DATE) AS SINCE FROM {W}.W_EXT_ORG WHERE ORG_KIND = 'INSTALADOR') f"""

ITEMS = f"{W}.L_FIELDFORCE_ITEM i"
ITEM_CHAR_VALUES = f"{W}.L_FIELDFORCE_ITEM_CHAR c"
LOC_CODE = "IFF(l.KIND = 'LOJA', 'LOJ' || LPAD((l.LOC_N - 100)::VARCHAR, 3, '0'), 'ARM' || LPAD(l.LOC_N::VARCHAR, 2, '0'))"


def level_id(a: str, month: str) -> str:
    """Month-end stock level of item a.ITEM_N at location a.LOC_N in the month of `month`."""
    return sid("STOCK_LEVEL", f"({a}.LOC_N * 1000 + {a}.ITEM_N) * 1000 + DATEDIFF(month, '2020-01-01', {month})")


def specs() -> list:
    s: list = [PRELUDE]
    # --- technicians: people, names and badges --------------------------------------------
    s.append(Entity(
        "INDIVIDUAL", TECH, PERSON,
        {"PARTY.ID": TECH_CODE, "PARTY.VALID_FOR_START_DATE_TIME": "t.HIRE_DATE::TIMESTAMP_NTZ",
         "GENDER": "IFF(t.GENDER = 'F', 'Feminino', 'Masculino')",
         "ALIVE_DURING": "TO_VARCHAR(t.BIRTH_DATE, 'YYYY-MM-DD') || '/'",
         "SKILLS": SKILL_TEXT},
        label="field technicians (individuals)"))
    s.append(Entity(
        "INDIVIDUAL_NAME", TECH, sid("STAFF_PERSON_NAME", "t.TECH_N"),
        {"INDIVIDUAL_ID": PERSON, "PARTY_ID": PERSON, "LANGUAGE_ID": sid("LANGUAGE", "1"),
         "GIVEN_NAMES": "t.GIVEN1", "FAMILY_NAMES": "t.FAMILY_NAMES", "PREFERRED_GIVEN_NAME": "t.GIVEN1",
         "FORMATTED_NAME": "t.GIVEN1 || ' ' || t.FAMILY_NAMES", "LEGAL_NAME": "t.GIVEN1 || ' ' || t.FAMILY_NAMES",
         "FORM_OF_ADDRESS": "IFF(t.GENDER = 'F', 'Sra.', 'Sr.')",
         "PARTY_NAME.VALID_FOR_START_DATE_TIME": "t.HIRE_DATE::TIMESTAMP_NTZ"},
        label="technician names"))
    # The technicians are the contractors' staff, not SnowTelco's: their badges are contractor
    # identifications (EMPLOYEE_IDENTIFICATION until V5).
    s.append(Entity(
        "CONTRACTOR_IDENTIFICATION", TECH, sid("FF_BADGE", "t.TECH_N"),
        {"CONTRACTOR_NR": "t.EMPLOYEE_NR", "INDIVIDUAL_ID": PERSON, "ISSUER_ID": CONTRACTOR_ORG,
         "ISSUE_DATE": "t.HIRE_DATE::TIMESTAMP_NTZ", "VALID_FOR_START_DATE_TIME": "t.HIRE_DATE::TIMESTAMP_NTZ"},
        label="technician badges issued by their contractor"))

    # --- roles: role specifications, contractors, technicians, employees ----------------------
    s.append(Entity(
        "PARTY_ROLE_SPECIFICATION", vals(["N", "CODE", "NAME", "DESCR"], ROLE_SPECS), sid("FF_ROLE_SPEC", "v.N"),
        {"STATUS": "'Ativo'", "ROOT_ENTITY.ID": "v.CODE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
        label="field-force role specifications"))
    s.append(Entity(
        "WORKFORCE_ORGANIZATION_ROLE", CONTRACTORS, sid("WF_ORG_ROLE", "c.CONTRACTOR_N"),
        {"ORGANIZATION_ROLE_NAME": "'Prestador de serviços técnicos de instalação e reparação'",
         "PARTY_ID": sid("EXT_ORG", "200 + c.CONTRACTOR_N"), "ORGANIZATION_ID": sid("EXT_ORG", "200 + c.CONTRACTOR_N"),
         "PARTY_ROLE_SPECIFICATION_ID": sid("FF_ROLE_SPEC", "6"), "ENTITY_SPECIFICATION_ID": sid("FF_ROLE_SPEC", "6"),
         "PARTY_ROLE.STATUS": "'Ativo'", "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "e.SINCE_DATE::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'PST-' || LPAD(c.CONTRACTOR_N::VARCHAR, 2, '0')", "ROOT_ENTITY.NAME": "c.NAME",
         "ROOT_ENTITY.DESCRIPTION": "'Área de intervenção: ' || REPLACE(c.DISTRICTS, '|', ', ')"},
        label="contractor field-service firms (workforce organization roles)"))
    s.append(Entity(
        "TELECOM_TECHNICIAN", TECH + f"\nJOIN {vals(['N', 'CODE', 'NAME', 'DESCR'], ROLE_SPECS)} ON v.N = t.POOL_K",
        sid("TECHNICIAN", "t.TECH_N"),
        {"PARTY_ID": PERSON, "ORGANIZATION_ID": CONTRACTOR_ORG,
         "PARTY_ROLE_SPECIFICATION_ID": sid("FF_ROLE_SPEC", "t.POOL_K"), "ENTITY_SPECIFICATION_ID": sid("FF_ROLE_SPEC", "t.POOL_K"),
         "PARTY_ROLE.STATUS": "'Ativo'", "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "t.HIRE_DATE::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": TECH_CODE, "ROOT_ENTITY.NAME": "v.NAME",
         "ROOT_ENTITY.DESCRIPTION": "t.CONTRACTOR_NAME || ' | ' || t.DISTRICT || ' | nível ' || t.SKILL_LEVEL"},
        label="field technicians (technician roles)"))
    s.append(Entity(
        "WORKFORCE_EMPLOYEE_ROLE", TECH, sid("WF_EMPLOYEE_ROLE", "t.TECH_N"),
        {"SKILL_LEVEL": "t.SKILL_LEVEL", "PARTY_ID": PERSON, "ORGANIZATION_ID": CONTRACTOR_ORG,
         "PARTY_ROLE_SPECIFICATION_ID": sid("FF_ROLE_SPEC", "5"), "ENTITY_SPECIFICATION_ID": sid("FF_ROLE_SPEC", "5"),
         "PARTY_ROLE.STATUS": "'Ativo'", "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "t.HIRE_DATE::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "t.EMPLOYEE_NR", "ROOT_ENTITY.NAME": q(ROLE_SPECS[4][2]),
         "ROOT_ENTITY.DESCRIPTION": "t.CONTRACTOR_NAME"},
        label="technicians as contractor employees (workforce employee roles)"))

    # --- skills ----------------------------------------------------------------------------------
    s.append(Link("SKILL_CATALOG", "(SELECT 1 AS N) x", {"SKILL_CATALOG_ID": sid("SKILL_CATALOG", "1")},
                  label="field-force skill catalog"))
    s.append(Link("SKILL_SPECIFICATION", vals(["N", "POOL", "NAME"], SKILLS),
                  {"SKILL_SPECIFICATION_ID": sid("SKILL_SPEC", "v.N"), "SKILL_CATALOG_ID": sid("SKILL_CATALOG", "1")},
                  label="skill specifications (1 fibre, 2 satellite, 3 copper)"))
    tech_skills = f"{W}.L_FIELDFORCE_TECH_SKILL k"
    s.append(Link("SKILL", tech_skills,
                  {"SKILL_ID": sid("SKILL", "k.TECH_N * 10 + k.SKILL_K"), "PARTY_ID": sid("STAFF_PERSON", "k.TECH_N"),
                   "SKILL_SPEC_ID": sid("SKILL_SPEC", "k.SKILL_K")},
                  label="skills held by each technician"))
    s.append(Link("PARTY_ROLE_IMPLIES_SKILL", tech_skills,
                  {"PARTY_ROLE_ID": sid("TECHNICIAN", "k.TECH_N"), "SKILL_ID": sid("SKILL", "k.TECH_N * 10 + k.SKILL_K")},
                  label="technician role -> skills"))
    s.append(Link("PARTY_ROLE_REQUIRES_SKILL", tech_skills,
                  {"SKILL_SPEC_ID": sid("SKILL_SPEC", "k.SKILL_K"), "PARTY_ROLE_ID": sid("WF_EMPLOYEE_ROLE", "k.TECH_N")},
                  where="k.IS_REQUIRED", label="skills each technician's dispatch pool requires"))

    # --- work specifications -----------------------------------------------------------------------
    s.append(Link("WORK_SPECIFICATION_TYPE", vals(["N", "TYPE"], WORK_TYPES),
                  {"WORK_SPECIFICATION_TYPE_ID": sid("FF_WORK_TYPE", "v.N"), "TYPE": "v.TYPE"},
                  label="work specification types"))
    s.append(Entity(
        "ATOMIC_WORK_SPECIFICATION", WORK_SPECS, sid("WORK_SPEC", "w.SPEC_K"),
        {"IS_APPOINTMENT_REQUIRED": "TRUE", "STANDARD_CAPACITY_REQUIRED": "1",
         # ISO 8601 duration of the standard time on site, e.g. PT2H30M.
         "STANDARD_DURATION": "'PT' || FLOOR(w.STD_HOURS) || 'H' || IFF(MOD(w.STD_HOURS * 60, 60) > 0, MOD(w.STD_HOURS * 60, 60)::INT || 'M', '')",
         "WORK_SPECIFICATION.STATUS": "'Ativo'",
         # Specs 1-3 install (installation work orders), 4-6 repair (incl. equipment replacement).
         "WORK_SPECIFICATION_TYPE_ID": sid("FF_WORK_TYPE", "IFF(w.SPEC_K IN (1, 2, 3), 1, 2)"),
         "ENTITY_SPECIFICATION.STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "f.SINCE::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'TRAB-' || LPAD(w.SPEC_K::VARCHAR, 2, '0')", "ROOT_ENTITY.NAME": "w.NAME",
         "ROOT_ENTITY.DESCRIPTION": "'Competência: ' || v.NAME || ' | duração padrão ' || (w.STD_HOURS * 60)::INT || ' min | 1 técnico'"},
        label="work specifications of installation and repair visits"))
    s.append(Link("WORK_REQUIRES_SKILL", WORK_SPECS,
                  {"WORK_SPECIFICATION_ID": sid("WORK_SPEC", "w.SPEC_K"), "SKILL_SPECIFICATION_ID": sid("SKILL_SPEC", "v.N")},
                  label="work specification -> required skill"))

    # --- service areas: districts and autonomous regions, with their outlines ------------------------
    # Outlines are CAOP's (reference/district_areas.csv, municipality_areas.csv), simplified to about
    # 50 m, as MULTIPOLYGON WKT in WGS84.
    areas = f"{W}.L_FIELDFORCE_AREA a"
    # Location types are interactions_links' (W5): 4 municipality, 5 district or autonomous region.
    s.append(Entity(
        "ADMINISTRATIVE_AREA", f"{areas} JOIN {W}.REF_DISTRICT_AREA d ON d.DISTRICT = a.DISTRICT", sid("FF_AREA", "a.AREA_N"),
        {"TYPE": "IFF(a.REGION_TYPE = 'mainland', 'Distrito', 'Região autónoma')",
         "GEOMETRY": "d.WKT", "ACCURACY": q(OUTLINE_ACCURACY), "GEOGRAPHIC_LOCATION_TYPE_ID": sid("GEO_LINK", str(2 * 10**12 + 5)),
         "PLACE.ID": "'PT-' || LPAD(a.AREA_N::VARCHAR, 2, '0')"},
        label="districts and autonomous regions (ISO 3166-2:PT) with their outlines"))
    s.append(Link("GEOGRAPHIC_LOCATION_NAME", areas,
                  {"GEOGRAPHIC_LOCATION_NAME_ID": sid("FF_AREA_NAME", "a.AREA_N"), "NAME": "a.DISTRICT",
                   "NAME_TYPE": "'Designação oficial'", "GEOGRAPHIC_LOCATION_ID": sid("FF_AREA", "a.AREA_N")},
                  label="district names"))
    s.append(Link("GEO_LOCATION_NAME_SPECIFIED_USING_LANGUAGE", areas,
                  {"LANGUAGE_ID": sid("LANGUAGE", "1"), "GEOGRAPHIC_LOCATION_NAME_ID": sid("FF_AREA_NAME", "a.AREA_N")},
                  label="district name -> language"))
    # Municipalities (INE DTMN code), each inside its district: the model keeps one end of a
    # location relationship, so the municipality is the location and the role names the
    # district (with its ISO 3166-2:PT code) that contains it.
    munis = f"{W}.REF_MUNICIPALITY_AREA m JOIN {areas} ON a.DISTRICT = m.DISTRICT"
    s.append(Entity(
        "ADMINISTRATIVE_AREA", munis, sid("FF_MUNICIPALITY", "m.DICOFRE::INT"),
        {"TYPE": "'Município'", "GEOMETRY": "m.WKT", "ACCURACY": q(OUTLINE_ACCURACY),
         "GEOGRAPHIC_LOCATION_TYPE_ID": sid("GEO_LINK", str(2 * 10**12 + 4)), "PLACE.ID": "'DTMN-' || m.DICOFRE"},
        label="municipalities (INE DTMN codes) with their outlines"))
    s.append(Link("GEOGRAPHIC_LOCATION_NAME", munis,
                  {"GEOGRAPHIC_LOCATION_NAME_ID": sid("FF_MUNICIPALITY_NAME", "m.DICOFRE::INT"), "NAME": "m.MUNICIPALITY",
                   "NAME_TYPE": "'Designação oficial'", "GEOGRAPHIC_LOCATION_ID": sid("FF_MUNICIPALITY", "m.DICOFRE::INT")},
                  label="municipality names"))
    s.append(Link("GEO_LOCATION_NAME_SPECIFIED_USING_LANGUAGE", munis,
                  {"LANGUAGE_ID": sid("LANGUAGE", "1"), "GEOGRAPHIC_LOCATION_NAME_ID": sid("FF_MUNICIPALITY_NAME", "m.DICOFRE::INT")},
                  label="municipality name -> language"))
    s.append(Entity(
        "GEOGRAPHIC_LOCATION_RELATIONSHIP", munis, sid("FF_MUNICIPALITY_IN", "m.DICOFRE::INT"),
        {"GEOGRAPHIC_LOCATION_ID": sid("FF_MUNICIPALITY", "m.DICOFRE::INT"), "INTERACTION_TYPE": "'contains'",
         "ROLE": "IFF(a.REGION_TYPE = 'mainland', 'Distrito de ', '') || a.DISTRICT || ' (PT-' || LPAD(a.AREA_N::VARCHAR, 2, '0') || ')'"},
        label="municipality -> the district or autonomous region containing it"))
    s.append(Link("WORKFORCE_ORGANIZATION_SERVES",
                  f"{W}.W_CONTRACTOR_DISTRICT cd JOIN {W}.L_FIELDFORCE_AREA a ON a.DISTRICT = cd.DISTRICT",
                  {"PLACE2_ID": sid("FF_AREA", "a.AREA_N"), "WORKFORCE_ORGANIZATION_ROLE_ID": sid("WF_ORG_ROLE", "cd.CONTRACTOR_N")},
                  label="contractor -> districts served"))
    s.append(Entity(
        "WORK_SCHEDULE", CONTRACTORS, sid("FF_SCHEDULE", "c.CONTRACTOR_N"),
        {"GRANULARITY": "120", "WORKFORCE_ORGANIZATION_ROLE_ID": sid("WF_ORG_ROLE", "c.CONTRACTOR_N"),
         "CALENDRICAL_SYSTEM": "'Gregoriano'", "DESCRIPTION": q(SCHEDULE),
         "ID": "'AGENDA-PST-' || LPAD(c.CONTRACTOR_N::VARCHAR, 2, '0')", "CALENDAR_OWNER_ID": sid("WF_ORG_ROLE", "c.CONTRACTOR_N")},
        label="contractor work schedules (2-hour appointment slots)"))

    # --- dispatch pools ---------------------------------------------------------------------------------
    pools = f"{W}.L_FIELDFORCE_POOL p"
    s.append(Entity("WORKFORCE_EMPLOYEE_POOL", pools, sid("FF_POOL", "p.POOL_N"), {"IS_WF_SUPPLIER_EMPLOYEE_POOL": "'Sim'"},
                    label="dispatch pools (district x specialty)"))
    s.append(Link("WF_ORGANIZATION_DEFINES_WF_EMPLOYEE_POOLS", pools,
                  {"WORKFORCE_EMPLOYEE_POOL_ID": sid("FF_POOL", "p.POOL_N"), "WORKFORCE_ORGANIZATION_ROLE_ID": sid("WF_ORG_ROLE", "p.CONTRACTOR_N")},
                  label="contractor -> its dispatch pools"))
    s.append(Link("PROJECT_RESOURCE_POOL_INVOLVES", pools,
                  {"PLACE_ID": sid("FF_AREA", "p.AREA_N"), "PROJECT_RESOURCE_POOL_ID": sid("FF_POOL", "p.POOL_N")},
                  label="dispatch pool -> district"))
    s.append(Entity(
        "WORKFORCE_EMPLOYEE_POOL_ASSIGNMENT", TECH + f"\nJOIN {vals(['K', 'SCOPE'], POOL_SCOPES)} ON v.K = t.POOL_K",
        sid("FF_POOL_MEMBER", "t.TECH_N"),
        {"WORKFORCE_EMPLOYEE_POOL_ID": sid("FF_POOL", "t.AREA_N * 10 + t.POOL_K"),
         "WORKFORCE_EMPLOYEE_ROLE_ID": sid("WF_EMPLOYEE_ROLE", "t.TECH_N"),
         "POOL_ASSIGNMENT_RESTRICTION": "v.SCOPE || ' - ' || t.DISTRICT",
         "VALID_FOR_START_DATE_TIME": "t.HIRE_DATE::TIMESTAMP_NTZ"},
        label="technician -> dispatch pool"))

    # --- visits: reservation and assignment of a technician ----------------------------------------------
    s.append(Link(
        "WORKFORCE_EMPLOYEE_ASSIGNMENT", VISITS,
        {"WORKFORCE_EMPLOYEE_ASSIGNMENT_ID": sid("WF_ASSIGNMENT", "v.VISIT_N"),
         "STATUS": "IFF(v.FAILED, 'Sem sucesso - ' || v.FAIL_REASON, 'Concluído')",
         "CALENDAR_ENTRY_ID": sid("CALENDAR_ENTRY", "v.VISIT_N"), "WORK_ID": sid("WORK", "v.WORK_ORDER_N")},
        label="technician assignments (one per visit)"))
    s.append(Link("WF_EMPLOYEE_ASSIGNED", VISITS,
                  {"WORKFORCE_EMPLOYEE_ROLE_ID": sid("WF_EMPLOYEE_ROLE", "v.TECH_N"),
                   "WORKFORCE_EMPLOYEE_ASSIGNMENT_ID": sid("WF_ASSIGNMENT", "v.VISIT_N")},
                  label="assignment -> technician"))
    s.append(Link(
        "WORKFORCE_EMPLOYEE_RESERVATION", VISITS,
        {"WORKFORCE_EMPLOYEE_RESERVATION_ID": sid("FF_RESERVATION", "v.VISIT_N"),
         "VALID_FOR_START_DATE_TIME": "v.SLOT_FROM::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "v.SLOT_TO::TIMESTAMP_NTZ",
         "CALENDAR_ENTRY_ID": sid("CALENDAR_ENTRY", "v.VISIT_N"), "WORKFORCE_EMPLOYEE_ASSIGNMENT_ID": sid("WF_ASSIGNMENT", "v.VISIT_N"),
         "WORKFORCE_EMPLOYEE_ROLE_ID": sid("WF_EMPLOYEE_ROLE", "v.TECH_N"), "WORKFORCE_EMPLOYEE_POOL_ID": sid("FF_POOL", "v.POOL_N"),
         "WORK_ID": sid("WORK", "v.WORK_ORDER_N")},
        label="technician time reserved for the appointment slot"))
    s.append(Link("PARTY_ROLE_INVOLVED_IN_WORK_ORDER", f"(SELECT DISTINCT WORK_ORDER_N, TECH_N FROM {W}.W_VISIT_TECH) x",
                  {"WORK_ORDER_ID": sid("WORK_ORDER", "x.WORK_ORDER_N"), "PARTY_ROLE_ID": sid("TECHNICIAN", "x.TECH_N")},
                  label="work order -> technicians"))
    s.append(Link("PARTY_ROLE_INVOLVED_IN_WORK_ORDER",
                  f"""(SELECT DISTINCT vt.WORK_ORDER_N, t.CONTRACTOR_N
 FROM {W}.W_VISIT_TECH vt JOIN {W}.W_TECHNICIAN t ON t.TECH_N = vt.TECH_N) x""",
                  {"WORK_ORDER_ID": sid("WORK_ORDER", "x.WORK_ORDER_N"), "PARTY_ROLE_ID": sid("WF_ORG_ROLE", "x.CONTRACTOR_N")},
                  label="work order -> contractor"))

    # --- stock items ---------------------------------------------------------------------------------------
    s.append(Link(
        "STOCK_ITEM", ITEMS,
        {"STOCK_ITEM_ID": sid("STOCK_ITEM", "i.ITEM_N"), "ID": "i.SKU", "CODE_MODEL": "i.CODE_MODEL",
         "DESCRIPTION": "CASE i.DEVICE_TYPE WHEN 'SIM' THEN 'Cartão SIM ' WHEN 'HANDSET' THEN 'Telemóvel ' "
                        "WHEN 'ONT_ROUTER' THEN 'Router de fibra (ONT GPON) ' WHEN 'ROUTER_DSL' THEN 'Router ADSL ' "
                        "ELSE 'Box de televisão ' END || i.CODE_MODEL"},
        label="stock items (one per equipment model)"))
    s.append(Link("RESOURCE_FROM_STOCK_ITEM_CHOICE", ITEMS,
                  {"RESOURCE_FROM_STOCK_ITEM_CHOICE_ID": sid("FF_ITEM_RES_CHOICE", "i.ITEM_N"),
                   "STOCK_ITEM_ID": sid("STOCK_ITEM", "i.ITEM_N"), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "i.RES_SPEC_N")},
                  label="resource specification -> stock items it is taken from"))
    s.append(Link(
        "PROD_SPEC_STOCK_ITEM_CHOICE",
        f"""(SELECT DISTINCT si.ITEM_N, cn.COMP_N
 FROM {W}.W_DEVICE d
 JOIN {W}.W_STOCK_ITEM si ON si.DEVICE_TYPE = d.DEVICE_TYPE AND COALESCE(si.BRAND, '') = COALESCE(d.BRAND, '') AND si.MODEL = d.MODEL
 JOIN {W}.W_LINE l ON l.LINE_N = d.LINE_N
 JOIN {W}.L_COMPONENT_N cn ON cn.COMPONENT = l.COMPONENT) x""",
        {"STOCK_ITEM_ID": sid("STOCK_ITEM", "x.ITEM_N"), "PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", "x.COMP_N")},
        label="component product specification -> stock items supplied with it"))
    s.append(Entity(
        "STOCK_ITEM_CHARACTERISTIC", vals(["N", "NAME", "VALUE_TYPE", "UNIT", "DESCR"], ITEM_CHARS), sid("FF_ITEM_CHAR", "v.N"),
        {"NAME": "v.NAME", "VALUE_TYPE": "v.VALUE_TYPE", "DESCRIPTION": "v.DESCR", "ID": "'CAR-S' || v.N",
         "MIN_CARDINALITY": "0", "MAX_CARDINALITY": "1", "EXTENSIBLE": "FALSE"},
        label="stock item characteristic specifications"))
    s.append(Link("STOCK_ITEM_CHAR_USE", ITEM_CHAR_VALUES,
                  {"STOCK_ITEM_CHAR_USE_ID": sid("FF_ITEM_CHAR_USE", "c.ITEM_N * 10 + c.CHAR_K"),
                   "STOCK_ITEM_ID": sid("STOCK_ITEM", "c.ITEM_N"), "STOCK_ITEM_CHARACTERISTIC_ID": sid("FF_ITEM_CHAR", "c.CHAR_K")},
                  label="stock item -> characteristics"))
    s.append(Entity(
        "STOCK_ITEM_CHAR_VALUE", ITEM_CHAR_VALUES, sid("FF_ITEM_CHAR_VALUE", "c.ITEM_N * 10 + c.CHAR_K"),
        {"VALUE": "c.VALUE", "VALUE_TYPE": "c.VALUE_TYPE", "UNIT_OF_MEASURE": "c.UNIT",
         "CHARACTERISTIC_SPECIFICATION_ID": sid("FF_ITEM_CHAR", "c.CHAR_K")},
        label="stock item characteristic values (brand, OS, 5G, TAC, launch date and price)"))
    s.append(Link("STOCK_ITEM_CHAR_VALUE_USE", ITEM_CHAR_VALUES,
                  {"STOCK_ITEM_CHAR_VALUE_USE_ID": sid("FF_ITEM_CHAR_VALUE_USE", "c.ITEM_N * 10 + c.CHAR_K"),
                   "STOCK_ITEM_ID": sid("STOCK_ITEM", "c.ITEM_N"), "STOCK_ITEM_CHAR_VALUE_ID": sid("FF_ITEM_CHAR_VALUE", "c.ITEM_N * 10 + c.CHAR_K")},
                  label="stock item -> characteristic values"))

    # --- stock locations: warehouses and shops at real CTT streets ------------------------------------------
    s.append(Entity(
        "URBAN_PROPERTY_ADDRESS", f"{W}.W_STOCK_LOCATION l JOIN {W}.W_STOCK_LOCATION_ADDRESS a ON a.LOC_N = l.LOC_N",
        sid("SHOP_ADDRESS", "l.LOC_N"),
        {"STREET_TYPE": "a.STREET_TYPE", "STREET_NAME": "a.STREET_NAME", "STREET_NR_FIRST": "a.DOOR_NUMBER::VARCHAR",
         "POST_CODE": "a.CP4 || '-' || a.CP3", "LOCALITY": "a.POSTAL_DESIGNATION", "COUNTRY": "'Portugal'",
         "STATE_OR_PROVINCE": "a.DISTRICT", "PLACE.ID": "'MOR-' || " + LOC_CODE},
        label="warehouse and shop addresses"))
    s.append(Link(
        "STOCK_LOCATION", f"{W}.W_STOCK_LOCATION l LEFT JOIN {W}.W_STOCK_LOCATION_ADDRESS a ON a.LOC_N = l.LOC_N",
        {"STOCK_LOCATION_ID": sid("STOCK_LOCATION", "l.LOC_N"), "ID": LOC_CODE, "NAME": "l.NAME",
         "PLACE_ID": f"IFF(a.LOC_N IS NULL, NULL, {sid('SHOP_ADDRESS', 'l.LOC_N')})"},
        label="stock locations (central and regional warehouses, shops)"))

    # --- month-end stock levels (counts after the last day of data are not taken yet) ------------------------
    s.append(Link(
        "STOCK_ITEM_STOCK_LEVEL", f"{W}.W_STOCK_LEVEL s",
        {"STOCK_ITEM_STOCK_LEVEL_ID": level_id("s", "s.MONTH_START"),
         "QUANTITY": "s.QUANTITY", "BOOKED_QUANTITY": "s.BOOKED_QUANTITY",
         "REORDER_LEVEL": "s.REORDER_LEVEL", "REORDER_QUANTITY": "s.REORDER_QUANTITY",
         "INVENTORY_DATE": "s.INVENTORY_DATE::TIMESTAMP_NTZ",
         "STATUS": "CASE WHEN s.QUANTITY = 0 THEN 'Esgotado' WHEN s.QUANTITY < s.REORDER_LEVEL THEN 'Abaixo do ponto de encomenda' "
                   "ELSE 'Disponível' END",
         "TYPE": "'Inventário de fim de mês'",
         "STOCK_ITEM_ID": sid("STOCK_ITEM", "s.ITEM_N"), "STOCK_LOCATION_ID": sid("STOCK_LOCATION", "s.LOC_N")},
        where="s.INVENTORY_DATE <= '<% end_date %>'", label="month-end stock levels"))
    # Shops sell SIM cards and handsets over the counter; warehouse stock of them serves the
    # courier deliveries of online and telesales orders. Routers and TV boxes go with the technicians.
    s.append(Link(
        "STOCK_ITEM_STOCK_LEVEL_AVAILABLE_FOR",
        f"{W}.W_STOCK_LEVEL s\nJOIN {vals(['CH', 'LOC'], [(1, 'LOJA'), (2, 'ARMAZEM'), (3, 'ARMAZEM')])} "
        "ON v.LOC = IFF(s.KIND = 'LOJA', 'LOJA', 'ARMAZEM')",
        {"SALES_CHANNEL_ID": sid("SALES_CHANNEL", "v.CH"), "STOCK_ITEM_STOCK_LEVEL_ID": level_id("s", "s.MONTH_START")},
        where="s.DEVICE_TYPE IN ('SIM', 'HANDSET') AND s.INVENTORY_DATE <= '<% end_date %>'",
        label="stock level -> sales channels it serves"))

    # --- restock requests ------------------------------------------------------------------------------------------
    reqs = f"{W}.W_STOCK_REQUEST r"
    s.append(Link(
        "STOCK_ITEM_REQUEST", reqs,
        {"STOCK_ITEM_REQUEST_ID": sid("STOCK_REQUEST", "r.REQUEST_N"), "QUANTITY": "r.QUANTITY", "REQUEST_TYPE": "r.REQUEST_TYPE",
         "STATUS": "IFF(r.FULFILLED_DATE <= '<% end_date %>', 'Concluído', 'Em curso')",
         "VALID_FOR_START_DATE_TIME": "r.REQUESTED_DATE::TIMESTAMP_NTZ",
         "VALID_FOR_END_DATE_TIME": "IFF(r.FULFILLED_DATE <= '<% end_date %>', r.FULFILLED_DATE, NULL)::TIMESTAMP_NTZ"},
        label="restock requests (month-end stock below the reorder level)"))
    s.append(Link("STOCK_ITEM_REQUEST_CONCERNS", reqs,
                  {"STOCK_ITEM_ID": sid("STOCK_ITEM", "r.ITEM_N"), "STOCK_ITEM_REQUEST_ID": sid("STOCK_REQUEST", "r.REQUEST_N")},
                  label="restock request -> stock item"))
    s.append(Link("STOCK_ITEM_REQUEST_SPECIFIED_FOR", reqs,
                  {"STOCK_ITEM_STOCK_LEVEL_ID": level_id("r", "r.REQUESTED_DATE"), "STOCK_ITEM_REQUEST_ID": sid("STOCK_REQUEST", "r.REQUEST_N")},
                  label="restock request -> the stock level that triggered it"))
    return s
