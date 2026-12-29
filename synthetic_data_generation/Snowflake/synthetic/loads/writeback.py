"""SID load module (data release V5): what the semantic layer finds, written back into SID after the
semantic phase (95_sid_writeback.sql, synth.py's writeback phase): each finding of the six revenue
assurance controls (semantic/2e_revenue_assurance.sql) as a revenue assurance violation, the values of
their measures (findings and euros per month, the daily roaming gap per partner), and each hexagon-day
the network anomaly radar flags (semantic/2j_network_anomalies.sql, its model or its rule) as a service
anomaly, typed a surge or a drop.

Only what the controls and the radar find on SID is copied, never how they score against the answer
keys: not FCT_RA_FINDING.IS_IN_ANSWER_KEY, nor FCT_HEX_ANOMALY_DAY's key columns (CROWD_GB, OUTAGE_GB,
KEY_CAUSE, KEY_EVENT_KEY, KEY_SIZE, IS_IN_KEY) or the results graded against them (MODEL_RESULT,
RULE_RESULT), which read KNOWN_DEFECT, W_CROWD_SITE_DAY and W_SITE_DOWN_DAY. The places, partners and
public events named come from SID's own records and the reference data (W_MUNI, W_COUNTRY, W_EXT_ORG,
DIM_PUBLIC_EVENT from reference/events.csv)."""
from __future__ import annotations

from sidload import Entity, Link

from .accounts_links import RA_KPI, RA_SPEC
from .ids import W, register, sid

register("writeback", {"WB_RA_VIOLATION": 753, "WB_ANOMALY": 754, "WB_RA_VALUE": 755})

SEM = "SID_ANALYTICS.SEMANTIC"
CORE = "SID_CORE"
E10, E12 = "10000000000", "1000000000000"


def num(x: str, fmt: str = "FM999999990.0") -> str:
    """A decimal as Portuguese text (comma decimal)."""
    return f"REPLACE(TO_VARCHAR({x}, '{fmt}'), '.', ',')"


# This phase can run again on the same SID load (after a semantic rebuild): it first removes the rows
# its last run wrote, every one in its codes 753-759 (the cleanup of a SID reload removes them too).
OWN_KEYS = [  # table, key column: the levels the specs below write
    ("COMMON.BUSINESS_INTERACTION", "BUSINESS_INTERACTION_ID"), ("COMMON.NOTIFICATION", "NOTIFICATION_ID"),
    ("COMMON.REVENUE_ASSURANCE_VIOLATION", "REVENUE_ASSURANCE_VIOLATION_ID"),
    ("COMMON.REVENUE_ASSURANCE_PARM_VALUE", "REVENUE_ASSURANCE_PARM_VALUE_ID"),
    ("COMMON.ROOT_ENTITY", "ROOT_ENTITY_ID"), ("COMMON.ENTITY_SPECIFICATION", "ENTITY_SPECIFICATION_ID"),
    ("COMMON.ANOMALY_SPECIFICATION", "ANOMALY_SPECIFICATION_ID"), ("COMMON.SERVICE_ANOMALY_SPECIFICATION", "SERVICE_ANOMALY_SPECIFICATION_ID"),
    ("COMMON.ENTITY", "ENTITY_ID"), ("COMMON.ANOMALY", "ANOMALY_ID"), ("COMMON.SERVICE_ANOMALY", "SERVICE_ANOMALY_ID"),
    ("COMMON.SPECIFIES_SERVICE_ANOMALY", "SERVICE_ANOMALY_ID"),
]
UNDO = "\n".join(f"DELETE FROM {CORE}.{t} WHERE _SOURCE_SYSTEM = 'SNOWTELCO_SYNTH' AND {k} >= 7530000000000000 AND {k} < 7600000000000000;"
                 for t, k in OWN_KEYS)

# --- revenue assurance: one violation per finding --------------------------------------------------
# Local numbers: control k (RA-0k) * 1e12 + the finding's rank in its control by item ID.
FINDINGS = f"""(SELECT f.CONTROL_CODE, f.CONTROL, f.ITEM_ID, f.ITEM_MONTH, f.AMOUNT_EUR, RIGHT(f.CONTROL_CODE, 1)::INT AS K,
        ROW_NUMBER() OVER (PARTITION BY f.CONTROL_CODE ORDER BY f.ITEM_ID) AS RN,
        r.CHARGE_KIND, r.COUNTRY, r.USAGE_DATE, r.BILL_DATE, c.CUSTOMER_NUMBER, a.ID AS ACCOUNT_NO
 FROM {SEM}.FCT_RA_FINDING f
 LEFT JOIN {SEM}.FCT_RATED_USAGE r ON r.RATED_USAGE_ID = f.ITEM_ID AND f.ITEM_TABLE = 'COMMON.PRODUCT_USAGE'
 LEFT JOIN {SEM}.DIM_CUSTOMER c ON c.CUSTOMER_ID = f.CUSTOMER_ID
 LEFT JOIN {CORE}.COMMON.ACCOUNT a ON a.ACCOUNT_ID = f.ITEM_ID AND f.ITEM_TABLE = 'CUSTOMER.CUSTOMER_BILLING_ACCOUNT') f"""
FINDING_DESCR = (
    "f.CONTROL || ': ' || CASE WHEN f.K <= 4 THEN "
    "  f.CHARGE_KIND || COALESCE(', ' || f.COUNTRY, '') || ', ' || TO_VARCHAR(f.USAGE_DATE, 'DD/MM/YYYY') || ': '"
    f" || {num('f.AMOUNT_EUR', 'FM9999990.00')} || ' € sem IVA, cliente ' || f.CUSTOMER_NUMBER"
    "  || CASE f.K WHEN 1 THEN '; faturado na fatura de ' || TO_VARCHAR(f.BILL_DATE, 'DD/MM/YYYY') WHEN 2 THEN '; ainda por faturar' "
    "            WHEN 3 THEN '; já não pode ser faturado' ELSE '; tarifado depois da fatura final' END "
    "WHEN f.K = 5 THEN 'conta de faturação ' || f.ACCOUNT_NO || ' sem cliente que a detenha' "
    "ELSE 'indivíduo com o NIF de outro, duplicado do cliente ' || f.CUSTOMER_NUMBER END")

# --- revenue assurance: the measures' values ------------------------------------------------------------
# KPI j (accounts_links.py): j = k findings per month of use (RA-01 to RA-04) or at the run (RA-05,
# RA-06), 10 + k their euros, 21 the daily roaming gap of each country outside the EU, the value of the
# roaming partner whose TAP records are missing. Local numbers j * 1e10 + day of the period * 1000 + country.
FOUND = f"(SELECT RIGHT(CONTROL_CODE, 1)::INT AS K, ITEM_MONTH, AMOUNT_EUR FROM {SEM}.FCT_RA_FINDING)"
PARTNERS = f"""(SELECT COUNTRY_ISO2, ORG_N FROM {W}.W_EXT_ORG WHERE ORG_KIND = 'OPERADOR_ROAMING'
 QUALIFY ROW_NUMBER() OVER (PARTITION BY COUNTRY_ISO2 ORDER BY ORG_N) = 1)"""
VALUES_ = f"""(SELECT K::NUMBER(4, 0) AS J, ITEM_MONTH AS P_FROM, LAST_DAY(ITEM_MONTH) AS P_TO, 0::NUMBER(4, 0) AS COUNTRY_N,
        NULL::NUMBER AS ORG_N, COUNT(*)::VARCHAR AS VALUE
 FROM {FOUND} WHERE K <= 4 GROUP BY 1, 2
 UNION ALL SELECT K, '<% end_date %>'::DATE, '<% end_date %>'::DATE, 0, NULL, COUNT(*)::VARCHAR FROM {FOUND} WHERE K >= 5 GROUP BY 1
 UNION ALL SELECT 10 + K, ITEM_MONTH, LAST_DAY(ITEM_MONTH), 0, NULL, TO_VARCHAR(SUM(AMOUNT_EUR), 'FM9999999990.00')
 FROM {FOUND} WHERE K <= 4 GROUP BY 1, 2
 UNION ALL SELECT 21, g.USAGE_DATE, g.USAGE_DATE, c.COUNTRY_N, p.ORG_N, g.GAP_LINES::VARCHAR
 FROM {SEM}.FCT_RA_ROAMING_GAP g
 JOIN {W}.W_COUNTRY c ON c.NAME_PT = g.COUNTRY
 LEFT JOIN {PARTNERS} p ON p.COUNTRY_ISO2 = c.ISO2) v"""

# --- the anomaly radar's flags ------------------------------------------------------------------------------
# One service anomaly per hexagon-day its model or its rule flagged. The hexagons have no SID place: each
# names the municipality of most of its sites (the radar's own label, FCT_HEX_ANOMALY_DAY.MUNICIPALITY),
# as SID's municipality place DTMN-<DICOFRE>; the hexagon itself is in its ID and description. Local
# numbers: day of the data * 10000 + the hexagon's rank; the two specifications 1e12 + 1 (a surge), + 2 (a drop).
HEXES = f"(SELECT DISTINCT H3_R6, MUNICIPALITY, DISTRICT FROM {SEM}.FCT_HEX_ANOMALY_DAY)"
FLAGS = f"""(SELECT d.H3_R6, d.DAY, d.DISTRICT, d.MUNICIPALITY, d.SITES, d.DAY_KIND, d.TRAFFIC_GB, d.USUAL_GB, d.DEVIATION_PCT, d.MODEL,
        d.IS_FLAGGED, d.IS_RULE_FLAGGED, d.DIRECTION = 'Acima do habitual' AS IS_UP, d.RECENT_OUTAGE, e.NAME AS NEAR_EVENT,
        mu.DICOFRE, hx.HEX_N, ROW_NUMBER() OVER (PARTITION BY d.MODEL ORDER BY d.DAY, d.H3_R6) AS SEQ
 FROM {SEM}.FCT_HEX_ANOMALY_DAY d
 JOIN (SELECT H3_R6, ROW_NUMBER() OVER (ORDER BY H3_R6) AS HEX_N FROM {HEXES}) hx ON hx.H3_R6 = d.H3_R6
 LEFT JOIN (SELECT h.H3_R6, m.DICOFRE FROM {HEXES} h JOIN {W}.W_MUNI m ON m.MUNICIPALITY = h.MUNICIPALITY
            QUALIFY ROW_NUMBER() OVER (PARTITION BY h.H3_R6 ORDER BY IFF(m.DISTRICT = h.DISTRICT, 0, 1), m.DICOFRE) = 1) mu
   ON mu.H3_R6 = d.H3_R6
 LEFT JOIN {SEM}.DIM_PUBLIC_EVENT e ON e.EVENT_KEY = d.NEAR_EVENT_KEY
 WHERE d.IS_FLAGGED OR d.IS_RULE_FLAGGED) a"""
FLAG_DESCR = (
    "'Hexágono H3 ' || a.H3_R6 || ' (resolução 6; ' || a.SITES || IFF(a.SITES = 1, ' site', ' sites') || ', município de ' || a.MUNICIPALITY"
    " || ', ' || a.DISTRICT || '): ' || " + num("a.TRAFFIC_GB") + " || ' GB de dados móveis num ' || LOWER(a.DAY_KIND) || ' contra '"
    " || " + num("a.USUAL_GB") + " || ' GB habituais (' || IFF(a.DEVIATION_PCT >= 0, '+', '') || " + num("a.DEVIATION_PCT", "FM99990.0") +
    " || '%). Assinalado ' || CASE WHEN a.IS_FLAGGED AND a.IS_RULE_FLAGGED THEN 'pelo modelo ' || a.MODEL || ' e pela regra'"
    " WHEN a.IS_FLAGGED THEN 'pelo modelo ' || a.MODEL ELSE 'pela regra' END"
    " || IFF(a.RECENT_OUTAGE, '; células indisponíveis nesse dia ou nos 14 dias anteriores', '')"
    " || COALESCE('; evento público no distrito: ' || a.NEAR_EVENT, '') || '.'")
SPECS = f"""(SELECT k.K, MIN(r.CHECK_FROM) AS SINCE, MIN(r.CUT_OFF) AS CUT_OFF, MIN(r.RULE_SIGMAS) AS SIGMAS
 FROM {SEM}.ANOMALY_MODEL_RUN r CROSS JOIN (SELECT 1 AS K UNION ALL SELECT 2) k GROUP BY 1) k"""


def specs() -> list:
    s: list = [UNDO]
    s.append(Entity(
        "REVENUE_ASSURANCE_VIOLATION", FINDINGS, sid("WB_RA_VIOLATION", f"f.K * {E12} + f.RN"),
        {"BUSINESS_INTERACTION.ID": "'VRA-' || REPLACE(f.CONTROL_CODE, '-', '') || '-' || LPAD(f.RN::VARCHAR, 7, '0')",
         # the controls ran at the end of the data (FCT_RA_FINDING.FOUND_MONTH, its latest month); no case works them yet
         "START_DATE": "'<% end_date %>'::TIMESTAMP_NTZ", "BUSINESS_INTERACTION.STATUS": "'Aberta'",
         "BUSINESS_INTERACTION.DESCRIPTION": FINDING_DESCR,
         "REVENUE_ASSURANCE_VIOLATION_SPEC_ID": sid("ACC_CATALOG", f"{RA_SPEC} + f.K")},
        label="revenue assurance violations (the controls' findings)"))
    s.append(Link(
        "REVENUE_ASSURANCE_PARM_VALUE", VALUES_,
        {"REVENUE_ASSURANCE_PARM_VALUE_ID": sid("WB_RA_VALUE", f"v.J * {E10} + DATEDIFF(day, '<% start_date %>', v.P_FROM) * 1000 + v.COUNTRY_N"),
         "REVENUE_ASSURANCE_PARAMETER_ID": sid("ACC_CATALOG", f"{RA_KPI} + v.J"), "VALUE": "v.VALUE",
         "DATE_CREATED": "'<% end_date %>'::TIMESTAMP_NTZ",
         "VALID_FOR_START_DATE_TIME": "v.P_FROM::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "v.P_TO::TIMESTAMP_NTZ",
         "ROOT_ENTITY_ID": f"IFF(v.ORG_N IS NULL, NULL, {sid('PARTNER_ROLE', 'v.ORG_N')})"},
        label="revenue assurance measure values"))
    s.append(Entity(
        "SERVICE_ANOMALY_SPECIFICATION", SPECS, sid("WB_ANOMALY", f"{E12} + k.K"),
        {"ROOT_ENTITY.ID": "'ESP-ANR-' || IFF(k.K = 1, 'ACIMA', 'ABAIXO')",
         "ROOT_ENTITY.NAME": "IFF(k.K = 1, 'Tráfego móvel acima do habitual', 'Tráfego móvel abaixo do habitual')",
         "ROOT_ENTITY.DESCRIPTION": "'Dados móveis de um hexágono H3 de resolução 6 num dia ' || IFF(k.K = 1, 'acima', 'abaixo') || ' do seu nível "
                                    "habitual (a mediana dos outros dias do mesmo tipo no mês em que as células estiveram disponíveis): fora do "
                                    "intervalo do modelo de deteção de anomalias, com probabilidade de 1 em ' || TO_VARCHAR(ROUND(1 / k.CUT_OFF)) "
                                    "|| ' ou menos, ou a mais de ' || REPLACE(TO_VARCHAR(k.SIGMAS), '.', ',') "
                                    "|| ' desvios-padrão robustos do nível habitual (regra de referência)'",
         "STATUS": "'Ativa'", "VALID_FOR_START_DATE_TIME": "k.SINCE::TIMESTAMP_NTZ"},
        label="kinds of anomaly the radar looks for: a surge or a drop in mobile traffic"))
    spec = sid("WB_ANOMALY", f"{E12} + IFF(a.IS_UP, 1, 2)")
    anomaly = sid("WB_ANOMALY", "DATEDIFF(day, '<% start_date %>', a.DAY) * 10000 + a.HEX_N")
    s.append(Entity(
        "SERVICE_ANOMALY", FLAGS, anomaly,
        {"ROOT_ENTITY.ID": "'ANR-' || TO_VARCHAR(a.DAY, 'YYYYMMDD') || '-' || a.H3_R6",
         "ROOT_ENTITY.NAME": "IFF(a.IS_UP, 'Tráfego móvel acima do habitual', 'Tráfego móvel abaixo do habitual') || ' - ' || a.MUNICIPALITY "
                             "|| ', ' || TO_VARCHAR(a.DAY, 'DD/MM/YYYY')",
         "ROOT_ENTITY.DESCRIPTION": FLAG_DESCR,
         "RELATED_ENTITY": "'DTMN-' || a.DICOFRE",
         # the radar's run is the model's check of its window (A or B): numbered in it by day and hexagon
         "SEQUENCE_NUM": "a.MODEL || '-' || LPAD(a.SEQ::VARCHAR, 5, '0')",
         "ANOMALY.STATUS": "'Inativa'",   # the day has passed
         "ANOMALY_SPECIFICATION_ID": spec, "ENTITY_SPECIFICATION_ID": spec},
        label="service anomalies: the hexagon-days the radar flagged"))
    s.append(Link("SPECIFIES_SERVICE_ANOMALY", FLAGS, {"SERVICE_ANOMALY_ID": anomaly, "SERVICE_ANOMALY_SPECIFICATION_ID": spec},
                  label="service anomaly -> surge or drop"))
    return s
