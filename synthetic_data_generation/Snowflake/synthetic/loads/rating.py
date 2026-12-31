"""Rating: what the charging system adds to raw usage. Countries, currencies and the
ECB rates for the partners' currencies; SnowTelco's roaming zones and the countries in
them; the usage tariff (roaming prices by zone, extra data packs); rated usage outside
the plan (non-EU roaming per line and day, extra data packs) tied to the network usage
it rates, the country it happened in and the bill line that charges it; the data
allowance of capped plans as a balance (cycle credits and packs, daily debits on the
sample lines in the open cycle, monthly consumption); and the daily wholesale traffic
per partner behind each monthly settlement line."""
from __future__ import annotations

from sidload import Entity, Link

from .catalog import vals
from .catalog_links import ext, usage_char_use, uv_service_spec
from .engagement import party_sid
from .ids import W, register, sid, ucv
from .usage import measure_rows

register("rating", {
    "ALLOWANCE_PRODUCT": 880, "ALLOWANCE_BALANCE": 881, "ALLOWANCE_CREDIT": 882, "ALLOWANCE_DEBIT": 883,
    "CONSUMPTION_SUMMARY": 884, "RATED_USAGE": 885, "WHOLESALE_USAGE": 886, "COUNTRY": 887, "CURRENCY": 888,
    "FX_RATE": 889, "ZONE_MEMBER": 890, "ALLOWANCE_REL": 891, "CHARGING_RULE": 892, "ROAM_ALERT": 893, "ROAM_ALERT_ROLE": 894,
})

PRODUCT_USAGE_SPECS = [  # n (USAGE_SPEC 100 + n), id, name, description
    (1, "UP-ROAM-DIA", "Roaming Zonas 2-4 (tarifado por dia)",
     "Consumo de um cliente fora da UE/EEE num dia, tarifado pela zona do país visitado"),
    (2, "UP-PACOTE-5GB", "Pacote de dados adicional 5 GB",
     "Compra de um pacote de 5 GB quando o plafond do tarifário se esgota, válido até ao fim do ciclo"),
    (3, "UP-TAP-DIA", "Tráfego de roaming com o parceiro (diário)",
     "Registos TAP trocados com o operador parceiro através da clearing house, somados por dia, sentido e serviço"),
    (4, "UP-ITX-DIA", "Tráfego de interligação (diário)",
     "Minutos de interligação com o operador nacional, somados por dia, sentido e serviço"),
    (5, "UP-SOBRETAXA-UE", "Sobretaxa de roaming na UE/EEE",
     "Dados usados na UE/EEE acima do limite de utilização razoável depois do aviso, ou em roaming permanente depois do aviso "
     "e de 14 dias, ao limite grossista por MB (Regulamento de Execução (UE) 2016/2286)"),
]
ALLOWANCE_SPECS = [  # n (PRODUCT_SPEC 500 + n), component, GB, name
    (1, "MOBILE_10GB", 10, "Plafond de dados 10 GB"), (2, "MOBILE_20GB", 20, "Plafond de dados 20 GB"),
    (3, "MOBILE_30GB", 30, "Plafond de dados 30 GB"), (4, "MOBILE_50GB", 50, "Plafond de dados 50 GB"),
]
CHARGING_RULES = [  # n, id, name, description, key words
    (1, "RC-DEBITO", "Débito do plafond pelo consumo de dados",
     "O tráfego de dados em Portugal e em roaming na UE/EEA (roam like at home) desconta no plafond do ciclo; fora da UE é tarifado à parte",
     "plafond, débito, roam like at home"),
    (2, "RC-128KBPS", "Velocidade reduzida a 128 kbps ao esgotar o plafond",
     "Esgotado o plafond, a navegação continua a 128 kbps até ao fim do ciclo, sem custos, salvo compra de pacote adicional",
     "plafond esgotado, redução de velocidade"),
    (3, "RC-PACOTE", "Pacote adicional de 5 GB",
     "Cada pacote acrescenta 5 GB ao saldo até ao fim do ciclo (4,63 EUR sem IVA, 5,69 EUR com IVA)", "pacote adicional"),
    (4, "RC-RENOVACAO", "Renovação mensal do plafond",
     "No início de cada ciclo mensal o saldo é reposto no valor do plafond do tarifário; o saldo não usado não transita", "renovação, ciclo"),
]
PRODUCTS = f"""(SELECT a.LINE_N, a.LINE_SEQ, a.CUST_N, a.SUB_N, a.ACCOUNT_N, a.CAP_GB,
        CASE a.COMPONENT WHEN 'MOBILE_10GB' THEN 1 WHEN 'MOBILE_20GB' THEN 2 WHEN 'MOBILE_30GB' THEN 3 ELSE 4 END AS SPEC_N,
        o.IS_BUNDLE, l.START_DATE, l.END_DATE, ln.PHONE_NUMBER
 FROM (SELECT DISTINCT LINE_N, LINE_SEQ, CUST_N, SUB_N, ACCOUNT_N, COMPONENT, CAP_GB FROM {W}.W_ALLOWANCE_MONTH) a
 JOIN {W}.W_LINE l ON l.LINE_N = a.LINE_N
 JOIN {W}.L_OFFER o ON o.OFFER_CODE = l.OFFER_CODE
 LEFT JOIN {W}.W_LINE_NUMBER ln ON ln.LINE_N = a.LINE_N) p"""
# Rated usage received by the end of the data (a late TAP record still to come is not in SID),
# with the charge line it went on: its bill (W_RATED_BILLING, 02_world_70) and month of use.
RATED = f"""(SELECT r.*, l.LINE_SEQ AS LSEQ, c.CHARGE_N
 FROM {W}.W_RATED_USAGE r
 JOIN {W}.W_LINE l ON l.LINE_N = r.LINE_N
 LEFT JOIN {W}.W_RATED_BILLING rb ON rb.RATED_N = r.RATED_N
 LEFT JOIN {W}.W_CHARGE c ON c.BILL_N = rb.BILL_N AND c.ADDON_LINE_N = r.LINE_N AND c.USAGE_MONTH = r.MONTH_START
      AND c.CHARGE_TYPE = CASE r.KIND WHEN 'PACOTE' THEN 'USO_DADOS' WHEN 'ROAMING' THEN 'USO_ROAMING' ELSE 'USO_ROAMING_UE' END
 WHERE r.ARRIVAL_TS < DATEADD(day, 1, (SELECT END_DATE FROM {W}.W_PARAM))::TIMESTAMP_NTZ) r"""
# Usage specification of each kind of rated usage (PRODUCT_USAGE_SPECS).
SPEC_OF_KIND = "CASE r.KIND WHEN 'PACOTE' THEN 2 WHEN 'ROAMING' THEN 1 ELSE 5 END"
WHOLESALE = f"""(SELECT w.*, pl.LK IS NOT NULL AS IS_RECEIVABLE, IFF(w.KIND = 'ROAMING', 3, 4) AS SPEC_K
 FROM {W}.W_WHOLESALE_DAY w
 LEFT JOIN {W}.L_PARTNERS_LINE pl ON pl.LK = w.LINE_N AND pl.LINE_CLASS = 'USO') w"""


def specs() -> list:
    s: list = []
    # --- countries, currencies and exchange rates --------------------------------------------
    # Each country's location is its label point (Natural Earth, reference/country_points.csv),
    # where a map draws it.
    s.append(Entity(
        "COUNTRY", f"{W}.W_COUNTRY c LEFT JOIN {W}.REF_COUNTRY_POINT p ON p.ISO2 = c.ISO2", sid("COUNTRY", "c.COUNTRY_N"),
        {"ISO2_CODE": "c.ISO2", "ISO3_CODE": "c.ISO3", "NAME": "c.NAME_PT", "TYPE": "'País'", "PLACE.ID": "c.ISO2",
         "GEOMETRY": "'POINT(' || TO_VARCHAR(p.LABEL_LONGITUDE) || ' ' || TO_VARCHAR(p.LABEL_LATITUDE) || ')'",
         "ACCURACY": "IFF(p.ISO2 IS NOT NULL, 'Ponto de rótulo do país (Natural Earth 1:50m, WGS84)', NULL)",
         # interactions_links.py's location types: 6 country, 7 roaming zone
         "GEOGRAPHIC_LOCATION_TYPE_ID": ext(281, "2000000000006")},
        label="countries (Portugal and every roaming partner country) with their label points"))
    s.append(Entity(
        "CURRENCY", f"{W}.W_CURRENCY c", sid("CURRENCY", "c.CURRENCY_N"), {"CODE": "c.CODE", "SYMBOL": "c.SYMBOL"},
        label="currencies of the partner countries"))
    s.append(Link("CURRENCY_USED_IN", f"{W}.W_COUNTRY c JOIN {W}.W_CURRENCY u ON u.CODE = c.CURRENCY_CODE",
                  {"COUNTRY_ID": sid("COUNTRY", "c.COUNTRY_N"), "CURRENCY_ID": sid("CURRENCY", "u.CURRENCY_N")},
                  label="country -> currency"))
    s.append(Entity(
        "CURRENCY_EXCHANGE_RATE", f"{W}.W_FX_RATE f JOIN {W}.W_CURRENCY u ON u.CODE = f.CURRENCY_CODE "
                                  f"JOIN {W}.W_CURRENCY e ON e.CODE = 'EUR'",
        sid("FX_RATE", "f.FX_N"),
        {"CURRENCY_ID": sid("CURRENCY", "u.CURRENCY_N"), "CURRENCY2_ID": sid("CURRENCY", "e.CURRENCY_N"),
         "VALUE": "f.RATE_PER_EUR::VARCHAR", "ID": "'FX-' || f.CURRENCY_CODE || '-' || TO_VARCHAR(f.MONTH_START, 'YYYYMM')",
         "DESCRIPTION": "'1 EUR = ' || f.RATE_PER_EUR || ' ' || f.CURRENCY_CODE || ' (' || f.BASIS || ')'",
         "STATUS": "'Publicada'", "VALID_FOR_START_DATE_TIME": "f.MONTH_START::TIMESTAMP_NTZ",
         "VALID_FOR_END_DATE_TIME": "DATEADD(second, -1, DATEADD(month, 1, f.MONTH_START)::TIMESTAMP_NTZ)"},
        label="monthly exchange rates (units of currency per euro)"))

    # --- roaming zones and the countries in them ----------------------------------------------
    s.append(Entity(
        "GEOGRAPHIC_AREA", f"{W}.W_ROAM_ZONE z", sid("GEO_AREA", "z.ZONE_N"),
        {"CODE": "z.ZONE_CODE", "NAME": "z.ZONE_NAME", "TYPE": "'Zona de roaming'", "PLACE.ID": "'ZR-' || z.ZONE_CODE",
         "PLACE.VALID_FOR_START_DATE_TIME": "z.VALID_FROM::TIMESTAMP_NTZ", "PLACE.VALID_FOR_END_DATE_TIME": "z.VALID_TO::TIMESTAMP_NTZ",
         "GEOGRAPHIC_LOCATION_TYPE_ID": ext(281, "2000000000007")},
        label="SnowTelco roaming zones"))
    # The model keeps one end of a location relationship: the country is the location and the
    # role names the zone that contains it.
    s.append(Entity(
        "GEOGRAPHIC_LOCATION_RELATIONSHIP", f"{W}.W_ZONE_COUNTRY m JOIN {W}.W_ROAM_ZONE z ON z.ZONE_N = m.ZONE_N "
                                            f"JOIN {W}.W_COUNTRY c ON c.ISO2 = m.ISO2",
        sid("ZONE_MEMBER", "m.MEMBER_N"),
        {"GEOGRAPHIC_LOCATION_ID": sid("COUNTRY", "c.COUNTRY_N"), "INTERACTION_TYPE": "'contains'",
         "ROLE": "'Zona de roaming ' || z.ZONE_CODE || ' - ' || z.ZONE_NAME",
         "VALID_FOR_START_DATE_TIME": "m.VALID_FROM::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "m.VALID_TO::TIMESTAMP_NTZ"},
        label="countries in each roaming zone"))

    # --- usage tariff -------------------------------------------------------------------------
    s.append(Entity(
        "ATOMIC_PRODUCT_USAGE_SPEC", vals(["N", "CODE", "NAME", "DESCR"], PRODUCT_USAGE_SPECS), sid("USAGE_SPEC", "100 + v.N"),
        {"STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "'2017-06-15'::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "v.CODE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
        label="rated product usage specifications"))
    s.append(Entity(
        "SIMPLE_USAGE_PROD_OFFER_PRICE_CHARGE", f"{W}.W_USAGE_TARIFF t", sid("OFFER_PRICE", "3000 + t.TARIFF_N"),
        {"PRICE": "t.PRICE_NET", "PRICE_CURRENCY": "'EUR'", "NAME": "t.NAME", "DESCRIPTION": "t.DESCRIPTION", "ID": "t.RATE_ID",
         "DERIVATION_FORMULA": "'Preço sem IVA por ' || t.UNIT || '; PVP Continente ' || TO_VARCHAR(t.PRICE_GROSS, 'FM990.0000') || ' EUR'",
         "VALID_FOR_START_DATE_TIME": "t.VALID_FROM::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "t.VALID_TO::TIMESTAMP_NTZ"},
        label="usage prices (roaming outside the EU by zone and service)"))
    s.append(Link("PROD_OFFER_PRICE_AVAILABLE_IN", f"{W}.W_USAGE_TARIFF t",
                  {"GEOGRAPHIC_AREA_ID": sid("GEO_AREA", "t.ZONE_N"), "PRODUCT_OFFERING_PRICE_ID": sid("OFFER_PRICE", "3000 + t.TARIFF_N")},
                  where="t.ZONE_N IS NOT NULL", label="usage price -> roaming zone it applies in"))
    s.append(Link("PRODUCT_USAGE_SPEC_VALUED_BY", f"{W}.W_USAGE_TARIFF t",
                  {"USAGE_PROD_OFFER_PRICE_CHARGE_ID": sid("OFFER_PRICE", "3000 + t.TARIFF_N"), "PRODUCT_USAGE_SPEC_ID": sid("USAGE_SPEC", "100 + t.USAGE_SPEC_K")},
                  label="usage price -> usage it rates"))
    s.append(Link("PRODUCT_USAGE_SPEC_VALUED_BY", "(SELECT 1 AS N) x",
                  {"USAGE_PROD_OFFER_PRICE_CHARGE_ID": sid("OFFER_PRICE", "2001"), "PRODUCT_USAGE_SPEC_ID": sid("USAGE_SPEC", "102")},
                  label="extra data pack price -> pack purchases"))

    # --- rated usage: non-EU roaming per line and day, extra data packs ------------------------
    # Rated usage is usage of one atomic product, the mobile line (a network product: products.py).
    s.append(Entity(
        "PRODUCT_COMPONENT_USAGE", RATED, sid("RATED_USAGE", "r.RATED_N"),
        {"USAGE_DATE": "r.D::TIMESTAMP_NTZ", "USAGE_STATUS": "IFF(r.CHARGE_N IS NOT NULL, 3, 2)",  # 2 valorizado, 3 faturado
         "USAGE_SPECIFICATION_ID": sid("USAGE_SPEC", f"100 + {SPEC_OF_KIND}"),
         "PRODUCT_USAGE_SPEC_ID": sid("USAGE_SPEC", f"100 + {SPEC_OF_KIND}"),
         "PRODUCT_ID": sid("PRODUCT", "r.LSEQ"), "PRODUCT_COMPONENT_ID": sid("PRODUCT", "r.LSEQ"),
         "NETWORK_PRODUCT_ID": sid("PRODUCT", "r.LSEQ"),
         "USAGE_VOLUME_PRODUCT_ID": f"IFF(r.KIND = 'PACOTE', {sid('ALLOWANCE_PRODUCT', 'r.LSEQ')}, NULL)"},
        label="rated usage outside the plan (non-EU roaming days, extra data packs, EU roaming surcharges)"))
    s.append(Entity(
        "USAGE_CHARACTERISTIC_VALUE",
        f"""{RATED},
{measure_rows([(5, "r.ISO2"), (17, "r.ZONE_CODE"), (1, "IFF(r.DATA_MB > 0, ROUND(r.DATA_MB, 1), NULL)"),
               (2, "IFF(r.VOICE_OUT_MIN > 0, ROUND(r.VOICE_OUT_MIN, 1), NULL)"), (18, "IFF(r.VOICE_IN_MIN > 0, ROUND(r.VOICE_IN_MIN, 1), NULL)"),
               (3, "IFF(r.SMS > 0, r.SMS, NULL)"), (19, "ROUND(r.AMOUNT_NET, 2)")])}""",
        ucv("RATED", "x.VALUE:k::INT", "r.RATED_N"),
        {"USAGE_ID": sid("RATED_USAGE", "r.RATED_N"), "USAGE_SPEC_CHARACTERISTIC_ID": sid("USAGE_SPEC_CHAR", "x.VALUE:k::INT"),
         "CHARACTERISTIC_SPECIFICATION_ID": sid("USAGE_SPEC_CHAR", "x.VALUE:k::INT"),
         "USAGE_SPEC_CHAR_USE_ID": usage_char_use(f"100 + {SPEC_OF_KIND}", "x.VALUE:k::INT"),
         "VALUE": "x.VALUE:v::VARCHAR", "VALID_FOR_START_DATE_TIME": "r.D::TIMESTAMP_NTZ"},
        where="x.VALUE:v IS NOT NULL", label="rated usage measures (country, zone, volumes, amount)"))
    s.append(Link("APPLIED_USAGE_RATE_REPRESENTS_RATED_APPLIED_CUSTOMER_BILLING_PRODUCT_USAGE_RATE", RATED,
                  {"APPLIED_CUSTOMER_BILLING_PRODUCT_USAGE_RATE_ID": sid("CHARGE", "r.CHARGE_N"), "PRODUCT_USAGE_ID": sid("RATED_USAGE", "r.RATED_N")},
                  where="r.CHARGE_N IS NOT NULL", label="bill line -> rated usage it charges"))
    s.append(Link("SERVICE_USAGE_GUIDE_TO", RATED,
                  {"PRODUCT_USAGE_ID": sid("RATED_USAGE", "r.RATED_N"),
                   "SERVICE_USAGE_ID": f"IFF(r.HAS_DAILY, {sid('USAGE_DAY', 'r.LSEQ * 1000 + r.DAY_IDX')}, {sid('USAGE_MONTH', 'r.LSEQ * 100 + r.MONTH_IDX')})"},
                  where="r.KIND = 'ROAMING'", label="rated roaming day -> network usage record it rates"))
    s.append(Link("USAGE_OCCURRED_AT", f"{RATED} JOIN {W}.W_COUNTRY c ON c.ISO2 = r.ISO2",
                  {"PLACE_ID": sid("COUNTRY", "c.COUNTRY_N"), "USAGE_ID": sid("RATED_USAGE", "r.RATED_N")},
                  where="r.KIND = 'ROAMING'", label="rated roaming day -> country visited"))

    # --- roaming alerts: the EU fair-use limit reached and the permanent-roaming warning ---------
    alerts = f"""(SELECT a.*, c.IS_ORGANIZATION FROM {W}.W_ROAM_ALERT a JOIN {W}.W_CUSTOMER c ON c.CUST_N = a.CUST_N) a"""
    s.append(Entity(
        "COMMON.NOTIFICATION", alerts, sid("ROAM_ALERT", "a.ALERT_N"),
        {"BUSINESS_INTERACTION.ID": "IFF(a.KIND = 'LIMITE_UE', 'ALR-UE-', 'ALR-RP-') || TO_VARCHAR(a.D, 'YYYYMMDD') || '-' || a.ALERT_N",
         "START_DATE": "a.D::TIMESTAMP_NTZ", "END_DATE": "a.D::TIMESTAMP_NTZ", "BUSINESS_INTERACTION.STATUS": "'Enviada'",
         "BUSINESS_INTERACTION.DESCRIPTION": "a.TEXT || ' (SMS)'", "BUSINESS_INTERACTION_TYPE_ID": sid("BI_TYPE", "12")},
        label="roaming alerts (EU fair-use limit, permanent-roaming warning)"))
    s.append(Entity(
        "PARTY_INTERACTION_ROLE", alerts, sid("ROAM_ALERT_ROLE", "a.ALERT_N"),
        {"BUSINESS_INTERACTION_ROLE.NAME": "'Destinatário'", "BUSINESS_INTERACTION_ID": sid("ROAM_ALERT", "a.ALERT_N"),
         "PARTY_ID": party_sid("a"), "PARTY_ROLE_ID": sid("CUSTOMER", "a.CUST_N")},
        label="roaming alert -> customer"))

    # --- data allowances of capped plans --------------------------------------------------------
    s.append(Entity(
        "USAGE_VOLUME_PRODUCT_SPEC", vals(["N", "COMPONENT", "GB", "NAME"], ALLOWANCE_SPECS), sid("PRODUCT_SPEC", "500 + v.N"),
        {"IS_SHARED": "'false'", "BRAND": "'SnowTelco'", "ENTITY_SPECIFICATION.STATUS": "'Ativo'",
         # the line's own data bucket (catalog_links.py), not shared with other lines
         "USAGE_VOLUME_SERVICE_SPEC_ID": uv_service_spec("v.N"),
         "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "'2020-01-01'::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'PLF-' || v.GB || 'GB'", "ROOT_ENTITY.NAME": "v.NAME",
         "ROOT_ENTITY.DESCRIPTION": "v.GB || ' GB por ciclo mensal, renovados no início do ciclo; valores em MB'"},
        label="data allowance specifications"))
    s.append(Entity(
        "USAGE_VOLUME_CHARGING_RULE", vals(["N", "CODE", "NAME", "DESCR", "KW"], CHARGING_RULES), sid("CHARGING_RULE", "v.N"),
        {"KEY_WORDS": "v.KW", "IS_MANDATORY_EVALUATION": "TRUE", "HAS_SUB_RULES": "FALSE", "IS_CNF": "TRUE",
         "ROOT_ENTITY.ID": "v.CODE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
        label="allowance charging rules"))
    s.append(Link("USAGE_VOLUME_CHARGING_RULE_DESCRIBES",
                  f"{vals(['N'], [(n,) for n, *_ in ALLOWANCE_SPECS])} CROSS JOIN (SELECT column1 AS R FROM VALUES (1), (2), (3), (4)) r",
                  {"USAGE_VOLUME_PRODUCT_SPEC_ID": sid("PRODUCT_SPEC", "500 + v.N"), "USAGE_VOLUME_CHARGING_RULE_ID": sid("CHARGING_RULE", "r.R")},
                  label="allowance specification -> charging rules"))
    s.append(Entity(
        "USAGE_VOLUME_PRODUCT", PRODUCTS, sid("ALLOWANCE_PRODUCT", "p.LINE_SEQ"),
        {"USAGE_VOLUME_PRODUCT_SPEC_ID": sid("PRODUCT_SPEC", "500 + p.SPEC_N"),
         "ATOMIC_PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", "500 + p.SPEC_N"),
         "PRODUCT_SPECIFICATION_ID": sid("PRODUCT_SPEC", "500 + p.SPEC_N"),
         "PRODUCT.STATUS": "IFF(p.END_DATE IS NULL, 'Ativo', 'Terminado')",
         "PRODUCT.VALID_FOR_START_DATE_TIME": "p.START_DATE::TIMESTAMP_NTZ", "PRODUCT.VALID_FOR_END_DATE_TIME": "p.END_DATE::TIMESTAMP_NTZ",
         "CUSTOMER_ID": sid("CUSTOMER", "p.CUST_N"), "CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "p.ACCOUNT_N"),
         "PRODUCT_BUNDLE_ID": f"IFF(p.IS_BUNDLE, {sid('BUNDLE_PRODUCT', 'p.SUB_N')}, NULL)",
         "ROOT_ENTITY.ID": "'PLF-' || p.LINE_SEQ", "ROOT_ENTITY.NAME": "'Plafond de dados ' || p.CAP_GB || ' GB'",
         "ROOT_ENTITY.DESCRIPTION": "p.PHONE_NUMBER"},
        label="data allowance of each capped mobile line"))
    s.append(Entity(
        "PRODUCT_RELATIONSHIP", PRODUCTS, sid("ALLOWANCE_REL", "p.LINE_SEQ"),
        {"PRODUCT_ID": sid("PRODUCT", "p.LINE_SEQ"), "PRODUCT2_ID": sid("ALLOWANCE_PRODUCT", "p.LINE_SEQ"),
         "TYPE": "'Plafond de dados'", "VALID_FOR_START_DATE_TIME": "p.START_DATE::TIMESTAMP_NTZ",
         "VALID_FOR_END_DATE_TIME": "p.END_DATE::TIMESTAMP_NTZ"},
        label="mobile line -> its data allowance"))
    s.append(Entity(
        "USAGE_VOLUME_BALANCE", f"{W}.W_ALLOWANCE_MONTH a", sid("ALLOWANCE_BALANCE", "a.ALLOW_N"),
        {"USAGE_VOLUME_PRODUCT_ID": sid("ALLOWANCE_PRODUCT", "a.LINE_SEQ"), "REMAINING_VALUE": "ROUND(a.REMAINING_MB, 1)::VARCHAR",
         "VALID_FOR_START_DATE_TIME": "a.CYCLE_FROM::TIMESTAMP_NTZ",
         "VALID_FOR_END_DATE_TIME": "DATEADD(second, -1, DATEADD(day, 1, a.CYCLE_TO)::TIMESTAMP_NTZ)"},
        label="allowance balance per cycle (remaining MB; the open cycle at the end of the data)"))
    s.append(Entity(
        "USAGE_VOLUME_BALANCE_CREDIT", f"{W}.W_ALLOWANCE_CREDIT c", sid("ALLOWANCE_CREDIT", "c.CREDIT_N"),
        {"USAGE_VOLUME_BALANCE_ID": sid("ALLOWANCE_BALANCE", "c.ALLOW_N"), "DATE": "c.D::TIMESTAMP_NTZ",
         "VALUE": "ROUND(c.MB, 1)::VARCHAR", "USAGE_VOLUME_CHARGING_RULE_ID": sid("CHARGING_RULE", "IFF(c.KIND = 'PACOTE', 3, 4)"),
         "DESCRIPTION": "IFF(c.KIND = 'PACOTE', 'Pacote de dados adicional 5 GB (' || c.K || '.º do ciclo)', 'Plafond do ciclo ' || TO_VARCHAR(c.MONTH_START, 'MM/YYYY'))"},
        label="allowance credits (cycle grant, extra packs)"))
    s.append(Entity(
        "USAGE_VOLUME_BALANCE_DEBIT", f"{W}.W_ALLOWANCE_DEBIT_DAY d", sid("ALLOWANCE_DEBIT", "d.DEBIT_N"),
        {"DATE": "d.D::TIMESTAMP_NTZ", "VALUE": "ROUND(d.MB, 1)::VARCHAR",
         "USAGE_VOLUME_CHARGING_RULE_ID": sid("CHARGING_RULE", "IFF(d.EMPTIES, 2, 1)"),
         "DESCRIPTION": "'Consumo de dados de ' || TO_VARCHAR(d.D, 'DD/MM/YYYY') || '; saldo ' || TO_VARCHAR(ROUND(d.BALANCE_AFTER_MB, 1), 'FM9999990.0') || ' MB'"
                        " || IFF(d.EMPTIES, ' (plafond esgotado: 128 kbps até ao fim do ciclo)', '')"},
        label="daily allowance debits (sample lines, open cycle)"))
    s.append(Link("USAGE_VOLUME_BALANCE_DEBIT_DECREMENTS", f"{W}.W_ALLOWANCE_DEBIT_DAY d",
                  {"USAGE_VOLUME_BALANCE_DEBIT_ID": sid("ALLOWANCE_DEBIT", "d.DEBIT_N"), "USAGE_VOLUME_BALANCE_ID": sid("ALLOWANCE_BALANCE", "d.ALLOW_N")},
                  label="debit -> balance it decrements"))
    s.append(Entity(
        "CONSUMPTION_SUMMARY", f"{W}.W_ALLOWANCE_MONTH a", sid("CONSUMPTION_SUMMARY", "a.ALLOW_N"),
        {"USAGE_VOLUME_BALANCE_ID": sid("ALLOWANCE_BALANCE", "a.ALLOW_N"), "CONSUMPTION_PERIOD": "TO_VARCHAR(a.MONTH_START, 'YYYY-MM')",
         "EFFECTIVE_DATE": "LEAST(a.CYCLE_TO, (SELECT END_DATE FROM " + W + ".W_PARAM))::TIMESTAMP_NTZ",
         "VALUE": "ROUND(a.COUNTED_MB, 1)::VARCHAR"},
        label="consumption per cycle (MB counted against the allowance)"))
    s.append(Link("CONSUMPTION_SUMMARY_CONCERNS_USAGE_VOLUME_PRODUCT", f"{W}.W_ALLOWANCE_MONTH a",
                  {"USAGE_VOLUME_PRODUCT_ID": sid("ALLOWANCE_PRODUCT", "a.LINE_SEQ"), "CONSUMPTION_SUMMARY_ID": sid("CONSUMPTION_SUMMARY", "a.ALLOW_N")},
                  label="consumption summary -> allowance"))
    s.append(Link("CONSUMPTION_SUMMARY_AGGREGATES_USAGE_VOLUME_BALANCE_DEBIT", f"{W}.W_ALLOWANCE_DEBIT_DAY d",
                  {"USAGE_VOLUME_BALANCE_DEBIT_ID": sid("ALLOWANCE_DEBIT", "d.DEBIT_N"), "CONSUMPTION_SUMMARY_ID": sid("CONSUMPTION_SUMMARY", "d.ALLOW_N")},
                  label="consumption summary -> debits it adds up"))
    s.append(Link("CONSUMPTION_SUMMARY_AGGREGATES_USAGE_VOLUME_BALANCE_CREDIT", f"{W}.W_ALLOWANCE_CREDIT c",
                  {"USAGE_VOLUME_BALANCE_CREDIT_ID": sid("ALLOWANCE_CREDIT", "c.CREDIT_N"), "CONSUMPTION_SUMMARY_ID": sid("CONSUMPTION_SUMMARY", "c.ALLOW_N")},
                  label="consumption summary -> credits of the cycle"))

    # --- wholesale traffic per partner and day ----------------------------------------------------
    s.append(Entity(
        "PRODUCT_USAGE", WHOLESALE, sid("WHOLESALE_USAGE", "w.WDAY_N"),
        {"USAGE_DATE": "w.D::TIMESTAMP_NTZ", "USAGE_STATUS": "3",
         "USAGE_SPECIFICATION_ID": sid("USAGE_SPEC", "100 + w.SPEC_K"), "PRODUCT_USAGE_SPEC_ID": sid("USAGE_SPEC", "100 + w.SPEC_K")},
        label="daily wholesale traffic per partner, direction and service"))
    s.append(Entity(
        "USAGE_CHARACTERISTIC_VALUE",
        f"""{WHOLESALE},
{measure_rows([(5, "IFF(w.KIND = 'ROAMING' AND w.DIRECTION = 'A_PAGAR', w.ISO2, NULL)"),
               (15, "IFF(w.KIND = 'ROAMING' AND w.DIRECTION = 'A_RECEBER', w.ISO2, NULL)"),
               (13, "w.DIRECTION || ' ' || w.SERVICE"),
               (12, "IFF(w.UNIT = 'GB', ROUND(w.VOLUME * 1024, 1), NULL)"), (2, "IFF(w.UNIT = 'min', ROUND(w.VOLUME, 1), NULL)"),
               (3, "IFF(w.UNIT = 'SMS', ROUND(w.VOLUME), NULL)"), (19, "ROUND(w.AMOUNT_EUR, 2)")])}""",
        ucv("WHOLESALE", "x.VALUE:k::INT", "w.WDAY_N"),
        {"USAGE_ID": sid("WHOLESALE_USAGE", "w.WDAY_N"), "USAGE_SPEC_CHARACTERISTIC_ID": sid("USAGE_SPEC_CHAR", "x.VALUE:k::INT"),
         "CHARACTERISTIC_SPECIFICATION_ID": sid("USAGE_SPEC_CHAR", "x.VALUE:k::INT"),
         "USAGE_SPEC_CHAR_USE_ID": usage_char_use("100 + w.SPEC_K", "x.VALUE:k::INT"),
         "VALUE": "x.VALUE:v::VARCHAR", "VALID_FOR_START_DATE_TIME": "w.D::TIMESTAMP_NTZ"},
        where="x.VALUE:v IS NOT NULL", label="wholesale traffic measures (country, direction and service, volume, amount)"))
    s.append(Link("USAGE_INVOLVES", WHOLESALE,
                  {"USAGE_ID": sid("WHOLESALE_USAGE", "w.WDAY_N"), "PARTY_ROLE_ID": sid("PARTNER_ROLE", "w.ORG_N")},
                  label="wholesale traffic -> partner"))
    s.append(Link("APPLIED_USAGE_RATE_REPRESENTS_RATED_APPLIED_PARTY_BILLING_PRODUCT_USAGE_RATE", WHOLESALE,
                  {"APPLIED_PARTY_BILLING_PRODUCT_USAGE_RATE_ID": sid("SETTLEMENT_RATE", "w.LINE_N"), "PRODUCT_USAGE_ID": sid("WHOLESALE_USAGE", "w.WDAY_N")},
                  where="w.IS_RECEIVABLE", label="settlement line SnowTelco charges -> the days of traffic behind it"))
    s.append(Link("USAGE_OCCURRED_AT", f"{WHOLESALE} JOIN {W}.W_COUNTRY c ON c.ISO2 = IFF(w.DIRECTION = 'A_PAGAR', w.ISO2, 'PT')",
                  {"PLACE_ID": sid("COUNTRY", "c.COUNTRY_N"), "USAGE_ID": sid("WHOLESALE_USAGE", "w.WDAY_N")},
                  where="w.KIND = 'ROAMING'", label="wholesale roaming day -> country where the traffic was carried"))
    return s
