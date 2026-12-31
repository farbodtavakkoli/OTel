"""SID load module: the radio sites' power (02_world_95b_energy). Each site has a power system, a
-48 V rectifier fed by the grid with its batteries, and some a generator; both are power supplies
installed at the site. Each site-month's energy cost is a cost of the power system, with the grid
electricity and the diesel as its items. The daily energy KPIs are measured in performance.py."""
from __future__ import annotations

from sidload import Entity, Link

from .catalog import vals
from .ids import W, sid

SPECS = [  # n, code, name, description
    (49, "ENERGIA-SITE", "Sistema de energia de site",
     "Retificador -48 V (módulos N+1) alimentado pela rede elétrica em baixa tensão, com baterias de reserva"),
    (50, "GERADOR-SITE", "Gerador do site", "Gerador a gasóleo que alimenta o site quando falha a rede elétrica"),
]
# Local numbers: the power system SITE_N * 10 + 1, the generator SITE_N * 10 + 2.
POWER = f"""(SELECT p.*, s.SITE_CODE AS CODE, s.IN_SERVICE_DATE AS SINCE, k.K FROM {W}.W_SITE_POWER p
 JOIN {W}.W_SITE s ON s.SITE_N = p.SITE_N
 JOIN (SELECT 1 AS K UNION ALL SELECT 2) k ON k.K = 1 OR p.HAS_GENERATOR) p"""
# Three-phase 400 V: a contracted kVA draws kVA * 1000 / (sqrt(3) * 400) amperes.
AMPS = "ROUND(p.CONTRACTED_KVA * 1000 / (SQRT(3) * 400))"
COSTS = f"""(SELECT m.*, p.PEAK_KW, s.SITE_CODE, 'CE-' || s.SITE_CODE || '-' || TO_VARCHAR(m.MONTH_START, 'YYYYMM') AS CODE,
        m.SITE_N * 1000 + DATEDIFF(month, '2024-01-01', m.MONTH_START) AS COST_N
 FROM {W}.W_SITE_ENERGY_MONTH m JOIN {W}.W_SITE_POWER p ON p.SITE_N = m.SITE_N JOIN {W}.W_SITE s ON s.SITE_N = m.SITE_N) c"""


def specs() -> list:
    s: list = []
    spec_src = vals(["SPEC_N", "CODE", "NAME", "DESCR"], SPECS)
    s.append(Entity("PHYSICAL_RESOURCE_SPEC", spec_src, sid("RESOURCE_SPEC", "v.SPEC_N"),
                    {"STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "'2012-01-01'::TIMESTAMP_NTZ",
                     "ROOT_ENTITY.ID": "'RS-' || v.CODE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
                    label="site power specifications"))
    s.append(Entity(
        "POWER_SUPPLY", POWER, sid("POWER_SUPPLY", "p.SITE_N * 10 + p.K"),
        {"IS_AC": "p.K = 2", "IS_REDUNDANT": "p.K = 1", "IS_SWITCHING": "p.K = 1",
         "AC_FREQUENCY_LOW": "'49.5 Hz'", "AC_FREQUENCY_HIGH": "'50.5 Hz'",
         "INPUT_VOLTAGE_LOW": "IFF(p.K = 1, '360 V', NULL)", "INPUT_VOLTAGE_HIGH": "IFF(p.K = 1, '440 V', NULL)",
         "INPUT_CURRENT_MAX": f"IFF(p.K = 1, {AMPS} || ' A', NULL)",
         "DC_OUTPUT_POWER": "IFF(p.K = 1, TO_VARCHAR(CEIL(p.PEAK_KW * 1.2)) || ' kW (-48 V)', NULL)",
         "PHYSICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", "48 + p.K"), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "48 + p.K"),
         "ROOT_ENTITY.ID": "IFF(p.K = 1, 'ENE-', 'GER-') || p.CODE",
         "ROOT_ENTITY.NAME": "IFF(p.K = 1, 'Sistema de energia ', 'Gerador ') || p.CODE",
         "ROOT_ENTITY.DESCRIPTION": "IFF(p.K = 1, p.GRID_OPERATOR || ' | ' || p.VOLTAGE_LEVEL || ' ' || TO_VARCHAR(p.CONTRACTED_KVA) || ' kVA | baterias '"
                                    " || TO_VARCHAR(p.BATTERY_HOURS, 'FM90.0') || ' h (' || TO_VARCHAR(p.BATTERY_KWH, 'FM990.0') || ' kWh)', "
                                    "'Gerador a gasóleo ' || TO_VARCHAR(p.GENERATOR_KVA) || ' kVA')"},
        label="site power systems and generators"))
    s.append(Link("PLACE_PHYSICAL_RESOURCE_ASSOC", POWER,
                  {"PLACE_PHYSICAL_RESOURCE_ASSOC_ID": sid("SITE_RESOURCE_ASSOC", "8000000 + p.SITE_N * 10 + p.K"),
                   "PLACE_ID": sid("SITE", "p.SITE_N"), "PHYSICAL_RESOURCE_ID": sid("POWER_SUPPLY", "p.SITE_N * 10 + p.K"),
                   "PLACE_ROLE": "'Instalado no site'", "VALID_FOR_START_DATE_TIME": "p.SINCE::TIMESTAMP_NTZ"},
                  label="power system or generator -> site"))
    # a cost is an entity (COST -> ENTITY -> ROOT_ENTITY), written at every level
    s.append(Entity(
        "COMMON.COST", COSTS, sid("ENERGY_COST", "c.COST_N"),
        {"CATEGORY": "'Energia'", "NATURE": "'Custo operacional'", "CONTROLLED": "TRUE",
         "CREATION_DATE": "LAST_DAY(c.MONTH_START)::TIMESTAMP_NTZ", "VERSION": "'1'",
         "COST.ENTITY_ID": sid("POWER_SUPPLY", "c.SITE_N * 10 + 1"), "COST.ENTITY_SPECIFICATION_ID": sid("RESOURCE_SPEC", "49"),
         # the site energy cost specification (catalog_links' COST_SPECIFICATION 1, code 157)
         "COST_SPECIFICATION_ID": f"{W}.SYN_ID(157, 1)",
         "DIRECT_COST": "ROUND(c.GRID_EUR + c.DIESEL_EUR, 2)", "DIRECT_COST_CURRENCY": "'EUR'",
         "DIRECT_COST_RATE": "TO_VARCHAR(c.TARIFF_EUR_KWH, 'FM0.0000') || ' EUR/kWh'",
         "ROOT_ENTITY.ID": "c.CODE",
         "ROOT_ENTITY.NAME": "'Energia ' || c.SITE_CODE || ' ' || TO_VARCHAR(c.MONTH_START, 'YYYY-MM')",
         "ROOT_ENTITY.DESCRIPTION": "TO_VARCHAR(c.KWH_GRID, 'FM9999990') || ' kWh da rede' "
                                    "|| IFF(c.DIESEL_L > 0, ', ' || TO_VARCHAR(c.DIESEL_L, 'FM99990.0') || ' l de gasóleo', '')"},
        label="monthly energy cost of each site"))
    items = f"""{COSTS} JOIN (SELECT 1 AS K UNION ALL SELECT 2) k ON k.K = 1 OR c.DIESEL_L > 0"""
    s.append(Link(
        "COST_ITEM", items,
        {"COST_ITEM_ID": sid("ENERGY_COST", "5000000000000 + c.COST_N * 10 + k.K"), "COST_ID": sid("ENERGY_COST", "c.COST_N"),
         "ID": "c.CODE || '-' || k.K", "NAME": "IFF(k.K = 1, 'Eletricidade da rede', 'Gasóleo do gerador')",
         "DESCRIPTION": "IFF(k.K = 1, TO_VARCHAR(c.KWH_GRID, 'FM9999990.0') || ' kWh x ' || TO_VARCHAR(c.TARIFF_EUR_KWH, 'FM0.0000') || ' EUR = ' "
                        "|| TO_VARCHAR(c.GRID_EUR, 'FM999990.00') || ' EUR', TO_VARCHAR(c.DIESEL_L, 'FM99990.0') || ' l = ' "
                        "|| TO_VARCHAR(c.DIESEL_EUR, 'FM999990.00') || ' EUR')",
         "IS_TAX_INCLUDED": "FALSE", "CREATION_DATE": "LAST_DAY(c.MONTH_START)::TIMESTAMP_NTZ", "VERSION": "'1'"},
        label="energy cost items: grid electricity and generator diesel"))
    return s
