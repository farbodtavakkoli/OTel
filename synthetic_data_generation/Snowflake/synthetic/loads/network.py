"""Network: radio sites with coordinates, LTE/NR cells and GPON OLTs as
equipment, and where each piece of equipment is installed."""
from __future__ import annotations

from sidload import Entity, Link

from .ids import W, sid

SITES = f"""{W}.W_SITE s"""
CELLS = f"""{W}.W_CELL c JOIN {W}.W_SITE s ON s.SITE_N = c.SITE_N"""
# OLTs sit in the central office co-located with the first site of their municipality.
OLTS = f"""{W}.W_OLT o
JOIN (SELECT DICOFRE, MIN(SITE_N) AS SITE_N FROM {W}.W_SITE GROUP BY DICOFRE) hs ON hs.DICOFRE = o.DICOFRE"""

# Vendor by region (est.; W_SITE.RAN_VENDOR): Ericsson from Aveiro and Viseu northwards and on the islands, Nokia elsewhere.
VENDOR = "s.RAN_VENDOR"


def specs() -> list:
    s: list = []
    s.append(Entity(
        "GEOGRAPHIC_SITE", SITES, sid("SITE", "s.SITE_N"),
        {"CODE": "s.SITE_CODE",
         "GEOGRAPHIC_SITE.NAME": "s.SITE_CODE || ' ' || COALESCE(INITCAP(s.SITE_LOCALITY), s.MUNICIPALITY)",
         "STATUS": "'Em serviço'",
         "PLACE.ID": "s.SITE_CODE",
         "PLACE.VALID_FOR_START_DATE_TIME": "s.IN_SERVICE_DATE::TIMESTAMP_NTZ"},
        label="radio sites"))
    # A site's point is a simple location of type radio site (interactions_links' GEOGRAPHIC_LOCATION_TYPE 2,
    # code 281; V5).
    s.append(Entity(
        "SIMPLE_GEOGRAPHIC_LOCATION", SITES, sid("SITE_LOCATION", "s.SITE_N"),
        {"GEOMETRY": "'POINT(' || TO_VARCHAR(ROUND(s.LONGITUDE, 6)) || ' ' || TO_VARCHAR(ROUND(s.LATITUDE, 6)) || ')'",
         "ACCURACY": "'10 m (WGS84)'", "GEOGRAPHIC_LOCATION_TYPE_ID": f"{W}.SYN_ID(281, 2000000000000 + 2)",
         "GEOGRAPHIC_SITE1_ID": sid("SITE", "s.SITE_N"),
         "PLACE.ID": "'LOC-' || s.SITE_CODE",
         "PLACE.VALID_FOR_START_DATE_TIME": "s.IN_SERVICE_DATE::TIMESTAMP_NTZ"},
        label="site coordinates"))
    s.append(Entity(
        "EQUIPMENT", CELLS, sid("CELL_EQUIPMENT", "c.CELL_N"),
        {"MANUFACTURER": VENDOR,
         "INSTALLED_EQUIPMENT_TYPE": "IFF(c.TECHNOLOGY = '5G', 'gNodeB NR ' || c.BAND, 'eNodeB LTE ' || c.BAND)",
         "EXPECTED_EQUIPMENT_TYPE": "IFF(c.TECHNOLOGY = '5G', 'gNodeB NR ' || c.BAND, 'eNodeB LTE ' || c.BAND)",
         "INSTALLED_SERIAL_NUMBER": "UPPER(LEFT(" + VENDOR + ", 3)) || LPAD(c.CELL_N::VARCHAR, 9, '0')",
         # Integer enums (ITU-T X.731 style): install status 2 = installed, administrative state
         # 1 = unlocked, hardware purpose 1 = radio access, 2 = fibre access.
         "INSTALL_STATUS": "2", "IS_REPORTING_ALARMS": "TRUE",
         "RESOURCE_FULFILLMENT_STATE": "'Em serviço'",
         "HARDWARE_PURPOSE": "1", "ADDITIONAL_INFO": "IFF(c.TECHNOLOGY = '5G', 'Célula 5G NR', 'Célula 4G LTE')",
         "ADMINISTRATIVE_STATE": "1", "PHYSICAL_ALARM_REPORTING_ENABLED": "TRUE",
         "SERIAL_NUMBER": "UPPER(LEFT(" + VENDOR + ", 3)) || LPAD(c.CELL_N::VARCHAR, 9, '0')",
         "OTHER_IDENTIFIER": "'ECGI ' || c.MCC || '-' || LPAD(c.MNC::VARCHAR, 2, '0') || '-' || c.CELL_IDENTITY || ' | TAC ' || c.TAC",
         "PHYSICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", "IFF(c.TECHNOLOGY = '5G', 7, 6)"),
         "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "IFF(c.TECHNOLOGY = '5G', 7, 6)"),
         "USAGE_STATE": "1", "POWER_STATE": "1",
         "ROOT_ENTITY.ID": "c.CELL_NAME", "ROOT_ENTITY.NAME": "c.CELL_NAME",
         "ROOT_ENTITY.DESCRIPTION": "c.TECHNOLOGY || ' ' || c.BAND || ' | setor ' || c.SECTOR"},
        label="radio cells"))
    s.append(Entity(
        "EQUIPMENT", OLTS, sid("OLT_EQUIPMENT", "o.OLT_N"),
        {"MANUFACTURER": "SPLIT_PART(o.MODEL, ' ', 1)",
         "INSTALLED_EQUIPMENT_TYPE": "o.MODEL", "EXPECTED_EQUIPMENT_TYPE": "o.MODEL",
         "INSTALLED_SERIAL_NUMBER": "'OLT' || LPAD(o.OLT_N::VARCHAR, 7, '0')",
         "INSTALL_STATUS": "2", "IS_REPORTING_ALARMS": "TRUE", "RESOURCE_FULFILLMENT_STATE": "'Em serviço'",
         "HARDWARE_PURPOSE": "2", "ADDITIONAL_INFO": "'OLT GPON (acesso fibra)'", "ADMINISTRATIVE_STATE": "1",
         "SERIAL_NUMBER": "'OLT' || LPAD(o.OLT_N::VARCHAR, 7, '0')",
         "PHYSICAL_RESOURCE_SPEC_ID": sid("RESOURCE_SPEC", "8"), "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "8"),
         "USAGE_STATE": "1", "POWER_STATE": "1",
         "ROOT_ENTITY.ID": "o.OLT_CODE", "ROOT_ENTITY.NAME": "o.OLT_CODE", "ROOT_ENTITY.DESCRIPTION": "o.MODEL"},
        label="fibre OLTs"))
    s.append(Link("PLACE_PHYSICAL_RESOURCE_ASSOC", CELLS,
                  {"PLACE_PHYSICAL_RESOURCE_ASSOC_ID": sid("SITE_RESOURCE_ASSOC", "c.CELL_N"),
                   "PLACE_ID": sid("SITE", "c.SITE_N"), "PHYSICAL_RESOURCE_ID": sid("CELL_EQUIPMENT", "c.CELL_N"),
                   "PLACE_ROLE": "'Instalado no site'", "VALID_FOR_START_DATE_TIME": "c.START_DATE::TIMESTAMP_NTZ"},
                  label="cell -> site"))
    s.append(Link("PLACE_PHYSICAL_RESOURCE_ASSOC", OLTS,
                  {"PLACE_PHYSICAL_RESOURCE_ASSOC_ID": sid("SITE_RESOURCE_ASSOC", "9000000 + o.OLT_N"),
                   "PLACE_ID": sid("SITE", "hs.SITE_N"), "PHYSICAL_RESOURCE_ID": sid("OLT_EQUIPMENT", "o.OLT_N"),
                   "PLACE_ROLE": "'Central co-localizada'", "VALID_FOR_START_DATE_TIME": "'2012-01-01'::TIMESTAMP_NTZ"},
                  label="OLT -> central office site"))
    return s
