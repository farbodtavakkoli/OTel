"""Fulfilment: installation and repair work orders with the work they record,
their 2-hour appointment slots as calendar events in the contractors' work
schedules (time period, time zone, customer invited, address), and courier
shipments of SIM cards and handsets with CTT tracking and checkpoints."""
from __future__ import annotations

from sidload import Entity, Link

from .catalog import vals
from .fieldforce import level_id
from .ids import W, register, sid

register("fulfilment", {"FUL_TIME_ZONE": 260, "FUL_WO_LOCATION": 261})

# Snapshot at the end of the last day: courier events after it have not happened yet.
SNAP = "DATEADD(day, 1, '<% end_date %>'::DATE)::TIMESTAMP_NTZ"
ISO = "'YYYY-MM-DD\"T\"HH24:MI:SS'"

# IANA time zones of the visit addresses; standard offset in minutes (summer time adds 60).
TIME_ZONES = [
    (1, "Europe/Lisbon", "Lisboa", 0, "Portugal continental: UTC+0 (WET), hora de verão UTC+1 (WEST)"),
    (2, "Atlantic/Madeira", "Funchal", 0, "Região Autónoma da Madeira: UTC+0 (WET), hora de verão UTC+1 (WEST)"),
    (3, "Atlantic/Azores", "Ponta Delgada", -60, "Região Autónoma dos Açores: UTC-1, hora de verão UTC+0"),
]
# Per work specification (W_WORK_SPEC.SPEC_K): the item's action and what the technician takes along.
SPEC_WORK = [
    (1, "Instalar", "ONT/router GPON, cabo de fibra ótica pré-conectorizado, roseta ótica, medidor de potência ótica"),
    (2, "Instalar", "Antena parabólica com LNB, cabo coaxial, recetor de satélite, medidor de sinal"),
    (3, "Instalar", "Router ADSL, filtro ADSL, testador de linha de cobre"),
    (4, "Reparar", "Medidor de potência ótica, OTDR portátil, kit de limpeza de conectores, cabo de fibra pré-conectorizado"),
    (5, "Reparar", "Testador de linha de cobre, filtro ADSL"),
    (6, "Substituir", "Router GPON ou box de TV de substituição"),
]
CTT_TRACKING = "https://appserver.ctt.pt/CustomerArea/PublicArea_Detail?IsFromPublicArea=true&ObjectCodeInput="


def tz_of(district: str) -> str:
    return (f"CASE {district} WHEN 'Região Autónoma da Madeira' THEN 2 "
            f"WHEN 'Região Autónoma dos Açores' THEN 3 ELSE 1 END")


def _last_sunday(d: str, month: int) -> str:
    end = f"DATE_FROM_PARTS(YEAR({d}), {month}, 31)"
    return f"DATEADD(day, -MOD(DAYOFWEEKISO({end}), 7), {end})"


def summer_time(d: str) -> str:
    """EU summer time on date d: last Sunday of March to last Sunday of October (slots are daytime)."""
    return f"({d} >= {_last_sunday(d, 3)} AND {d} < {_last_sunday(d, 10)})"


PRELUDE = f"""
-- Load-time tables for fulfilment.
CREATE OR REPLACE TABLE {W}.L_FULFILMENT_TZ AS
SELECT * FROM {vals(["TZ_N", "NAME", "PRINCIPAL_LOCATION", "STD_OFFSET_MIN", "TZ_COMMENT"], TIME_ZONES)};
CREATE OR REPLACE TABLE {W}.L_FULFILMENT_SPEC AS
SELECT v.*, ws.NAME AS SPEC_NAME
FROM {vals(["SPEC_K", "ACTION", "RESOURCES"], SPEC_WORK)} JOIN {W}.W_WORK_SPEC ws ON ws.SPEC_K = v.SPEC_K;
-- One row per work order: work spec, contractor and time zone of the district, readable reference, visits.
CREATE OR REPLACE TABLE {W}.L_FULFILMENT_WORK_ORDER AS
WITH v AS (
  SELECT WORK_ORDER_N, COUNT(*) AS N_VISITS, MAX_BY(VISIT_N, VISIT_K) AS LAST_VISIT_N, MIN(SLOT_FROM) AS FIRST_SLOT_FROM,
         MAX_BY(ARRIVED_TS, VISIT_K) AS LAST_ARRIVED_TS,
         MAX_BY(DATEADD(minute, ROUND(DURATION_H * 60)::INT, ARRIVED_TS), VISIT_K) AS DONE_TS
  FROM {W}.W_VISIT GROUP BY WORK_ORDER_N
)
SELECT w.WORK_ORDER_N, w.WORK_TYPE, w.ORDER_N, w.TICKET_N, w.CUST_N, w.IS_BUSINESS, w.REQUESTED_ON, w.TARGET_DATE, w.FAIL_REASON,
       s.SPEC_K, sp.SPEC_NAME, sp.ACTION, s.DISTRICT, cd.CONTRACTOR_N, {tz_of("s.DISTRICT")} AS TZ_N,
       'OT-' || YEAR(w.REQUESTED_ON) || '-' || LPAD(w.WORK_ORDER_N::VARCHAR, 9, '0') AS WO_REF,
       -- An install is opened with its service order, a repair once remote diagnosis is given up
       -- (est.: up to 4 hours after the ticket and always before the first slot).
       IFF(w.WORK_TYPE = 'INSTALACAO', DATEADD(minute, 3, so.START_TS),
           DATEADD(minute, LEAST(240, FLOOR(DATEDIFF(minute, t.OPENED_TS, v.FIRST_SLOT_FROM) / 2))::INT, t.OPENED_TS)) AS CREATED_TS,
       COALESCE(o.REQUESTED_DATE, v.FIRST_SLOT_FROM::DATE) AS WANTED_DATE,
       v.N_VISITS, v.LAST_VISIT_N, v.LAST_ARRIVED_TS, v.DONE_TS
FROM {W}.W_WORK_ORDER w
JOIN {W}.W_WORK_ORDER_SPEC s ON s.WORK_ORDER_N = w.WORK_ORDER_N
JOIN {W}.L_FULFILMENT_SPEC sp ON sp.SPEC_K = s.SPEC_K
JOIN {W}.W_CONTRACTOR_DISTRICT cd ON cd.DISTRICT = s.DISTRICT
JOIN v ON v.WORK_ORDER_N = w.WORK_ORDER_N
LEFT JOIN {W}.W_SERVICE_ORDER so ON so.ORDER_N = w.ORDER_N
LEFT JOIN {W}.W_ORDER o ON o.ORDER_N = w.ORDER_N
LEFT JOIN {W}.W_TICKET t ON t.TICKET_N = w.TICKET_N;
-- One row per visit, with booking time, the rescheduled slot after a failure and the UTC offset of the slot.
CREATE OR REPLACE TABLE {W}.L_FULFILMENT_VISIT AS
WITH v AS (
  SELECT v.*, DATEADD(minute, ROUND(v.DURATION_H * 60)::INT, v.ARRIVED_TS) AS DONE_TS FROM {W}.W_VISIT v
)
SELECT v.VISIT_N, v.WORK_ORDER_N, v.VISIT_K, v.WORK_TYPE, v.CUST_N, v.FAILED, v.FAIL_REASON, v.IS_BUSINESS,
       v.SLOT_DATE, v.SLOT_FROM, v.SLOT_TO, v.ARRIVED_TS, v.DONE_TS,
       -- The first visit is booked with the work order, a rescheduled one 30 minutes after the failed visit.
       IFF(v.VISIT_K = 1, w.CREATED_TS,
           DATEADD(minute, 30, LAG(v.DONE_TS) OVER (PARTITION BY v.WORK_ORDER_N ORDER BY v.VISIT_K))) AS BOOKED_TS,
       LEAD(v.SLOT_FROM) OVER (PARTITION BY v.WORK_ORDER_N ORDER BY v.VISIT_K) AS NEXT_SLOT_FROM,
       LEAD(v.SLOT_TO) OVER (PARTITION BY v.WORK_ORDER_N ORDER BY v.VISIT_K) AS NEXT_SLOT_TO,
       w.SPEC_NAME, sp.RESOURCES, w.CONTRACTOR_N, w.TZ_N, w.WO_REF,
       CASE z.STD_OFFSET_MIN + IFF({summer_time("v.SLOT_DATE")}, 60, 0)
            WHEN 60 THEN '+01:00' WHEN 0 THEN '+00:00' ELSE '-01:00' END AS UTC_OFFSET
FROM v
JOIN {W}.L_FULFILMENT_WORK_ORDER w ON w.WORK_ORDER_N = v.WORK_ORDER_N
JOIN {W}.L_FULFILMENT_SPEC sp ON sp.SPEC_K = w.SPEC_K
JOIN {W}.L_FULFILMENT_TZ z ON z.TZ_N = w.TZ_N;
-- Work order items: installs get one per line the visit puts in service (fibre or ADSL access, TV),
-- repairs the broadband line of the ticket (same rule as the world model), each with its home equipment
-- (ONT or DSL router = device kind 3, TV box = 4).
CREATE OR REPLACE TABLE {W}.L_FULFILMENT_WO_ITEM AS
WITH x AS (
  SELECT w.WORK_ORDER_N, ROW_NUMBER() OVER (PARTITION BY w.WORK_ORDER_N ORDER BY i.ORDER_ITEM_N) AS K,
         i.ORDER_ITEM_N, i.LINE_N, i.LINE_SEQ
  FROM {W}.W_WORK_ORDER w JOIN {W}.W_ORDER_ITEM i ON i.ORDER_N = w.ORDER_N AND i.NEEDS_VISIT
  WHERE w.WORK_TYPE = 'INSTALACAO'
  UNION ALL
  SELECT w.WORK_ORDER_N, 1, NULL, l.LINE_N, l.LINE_SEQ
  FROM {W}.W_WORK_ORDER w
  JOIN {W}.W_TICKET t ON t.TICKET_N = w.TICKET_N
  JOIN {W}.W_LINE l ON l.CUST_N = w.CUST_N AND l.LINE_TYPE = 'BROADBAND'
       AND t.OPENED_TS::DATE BETWEEN l.START_DATE AND COALESCE(l.END_DATE, '9999-12-31')
  WHERE w.WORK_TYPE = 'REPARACAO'
  QUALIFY ROW_NUMBER() OVER (PARTITION BY w.WORK_ORDER_N ORDER BY l.LINE_N) = 1
)
SELECT x.*, d.KIND AS DEVICE_KIND
FROM x
LEFT JOIN (SELECT LINE_N, MIN(MOD(DEVICE_N, 10)) AS KIND FROM {W}.W_DEVICE WHERE MOD(DEVICE_N, 10) IN (3, 4) GROUP BY LINE_N) d
  ON d.LINE_N = x.LINE_N;
-- Shipments with their single order item, a unique CTT code and the tracking status at the snapshot.
CREATE OR REPLACE TABLE {W}.L_FULFILMENT_SHIPMENT AS
WITH c AS (
  SELECT SHIPMENT_N, MAX_BY(K, CHECKPOINT_TS) AS LAST_K
  FROM {W}.W_SHIPMENT_CHECKPOINT WHERE CHECKPOINT_TS < {SNAP} GROUP BY SHIPMENT_N
)
SELECT sh.SHIPMENT_N, sh.ORDER_N, sh.CUST_N, sh.SHIPPED_DATE, sh.ESTIMATED_DATE, sh.DELIVERED_DATE, i.ORDER_ITEM_N,
       'EXP-' || YEAR(sh.SHIPPED_DATE) || '-' || LPAD(sh.SHIPMENT_N::VARCHAR, 9, '0') AS SHIP_REF,
       -- A few world tracking codes repeat: later parcels get a code of the next series.
       IFF(ROW_NUMBER() OVER (PARTITION BY sh.TRACKING_ID ORDER BY sh.SHIPMENT_N) = 1, sh.TRACKING_ID,
           'DB' || LPAD(sh.SHIPMENT_N::VARCHAR, 9, '0') || 'PT') AS TRACKING_CODE,
       CASE c.LAST_K WHEN 5 THEN 'Entregue' WHEN 4 THEN 'Em distribuição'
                     WHEN 6 THEN 'Entrega sem sucesso - nova tentativa agendada' WHEN 1 THEN 'Aceite'
                     ELSE 'Em trânsito' END AS STATUS
FROM {W}.W_SHIPMENT sh
JOIN {W}.W_ORDER_ITEM i ON i.ORDER_N = sh.ORDER_N
LEFT JOIN c ON c.SHIPMENT_N = sh.SHIPMENT_N;
-- What each parcel carries (the devices of the ordered line, as in W_SUB_FULFILMENT), as stock items
-- destocked from the central warehouse level of the month (month-ends up to end_date, as fieldforce loads them).
CREATE OR REPLACE TABLE {W}.L_FULFILMENT_SHIPMENT_ITEM AS
SELECT s.SHIPMENT_N, MOD(d.DEVICE_N, 10) AS KIND, s.ORDER_ITEM_N, s.SHIP_REF, si.ITEM_N, 1 AS LOC_N, sl.MONTH_START AS LEVEL_MONTH
FROM {W}.L_FULFILMENT_SHIPMENT s
JOIN {W}.W_ORDER_ITEM i ON i.ORDER_ITEM_N = s.ORDER_ITEM_N
JOIN {W}.W_DEVICE d ON d.LINE_N = i.LINE_N AND MOD(d.DEVICE_N, 10) IN (1, 2, 3, 4)
JOIN {W}.W_STOCK_ITEM si ON si.DEVICE_TYPE = d.DEVICE_TYPE AND COALESCE(si.BRAND, '') = COALESCE(d.BRAND, '') AND si.MODEL = d.MODEL
LEFT JOIN {W}.W_STOCK_LEVEL sl ON sl.LOC_N = 1 AND sl.ITEM_N = si.ITEM_N AND sl.MONTH_START = DATE_TRUNC(month, s.SHIPPED_DATE)
     AND sl.INVENTORY_DATE <= '<% end_date %>';
"""

WORK_ORDERS = f"{W}.L_FULFILMENT_WORK_ORDER w"
VISITS = f"{W}.L_FULFILMENT_VISIT v"
WO_ITEMS = f"{W}.L_FULFILMENT_WO_ITEM x JOIN {W}.L_FULFILMENT_WORK_ORDER w ON w.WORK_ORDER_N = x.WORK_ORDER_N"
SHIPMENTS = f"{W}.L_FULFILMENT_SHIPMENT s"
DONE = f"w.DONE_TS < {SNAP}"
HM = "'HH24:MI'"


def specs() -> list:
    s: list = [PRELUDE]
    # --- time zones of the appointment slots --------------------------------------------------------
    s.append(Link("TIME_ZONE", f"{W}.L_FULFILMENT_TZ z",
                  {"TIME_ZONE_ID": sid("FUL_TIME_ZONE", "z.TZ_N"), "NAME": "z.NAME",
                   "PRINCIPAL_LOCATION": "z.PRINCIPAL_LOCATION", "COMMENT": "z.TZ_COMMENT"},
                  label="time zones (IANA)"))
    s.append(Link("CALENDAR_TIME_ZONE",
                  f"(SELECT DISTINCT CONTRACTOR_N, {tz_of('DISTRICT')} AS TZ_N FROM {W}.W_CONTRACTOR_DISTRICT) c",
                  {"CALENDAR_ID": sid("FF_SCHEDULE", "c.CONTRACTOR_N"), "TIME_ZONE_ID": sid("FUL_TIME_ZONE", "c.TZ_N")},
                  label="contractor work schedule -> time zones"))

    # --- work orders, the work they record and their items -------------------------------------------
    s.append(Entity(
        "WORK_ORDER", WORK_ORDERS, sid("WORK_ORDER", "w.WORK_ORDER_N"),
        {"BUSINESS_INTERACTION.ID": "w.WO_REF",
         "BUSINESS_INTERACTION.DESCRIPTION": "w.SPEC_NAME || ' | cliente ' || IFF(w.IS_BUSINESS, 'empresarial', 'residencial') "
                                             "|| ' | ' || w.DISTRICT || ' | ' || IFF(w.N_VISITS > 1, '2 visitas (1.ª sem sucesso: ' "
                                             "|| w.FAIL_REASON || ')', 'concluída na 1.ª visita')",
         "START_DATE": "w.CREATED_TS",
         "END_DATE": f"IFF({DONE}, w.DONE_TS, NULL)",
         "BUSINESS_INTERACTION.STATUS": f"IFF({DONE}, 'Concluída', 'Em curso')",
         "REQUESTED_DELIVERY_DATE": "w.WANTED_DATE::TIMESTAMP_NTZ",
         "POSSIBLE_DELIVERY_DATE": "w.TARGET_DATE::TIMESTAMP_NTZ"},
        label="installation and repair work orders"))
    s.append(Entity(
        "ATOMIC_WORK", WORK_ORDERS, sid("WORK", "w.WORK_ORDER_N"),
        {"QUANTITY": "'1'", "APPOINTMENT_ID": sid("APPOINTMENT", "w.LAST_VISIT_N"),
         "WORK_SPECIFICATION_ID": sid("WORK_SPEC", "w.SPEC_K"),
         # the visit step of the work order's process that did the work (projects.py, data release V5)
         "ACTIVITY_ID": sid("WO_STEP", "w.WORK_ORDER_N * 100 + 20 + w.N_VISITS"),
         "ROOT_ENTITY.ID": "'TRB-' || SUBSTR(w.WO_REF, 4)", "ROOT_ENTITY.NAME": "w.SPEC_NAME",
         "ROOT_ENTITY.DESCRIPTION": f"'Executado em ' || TO_VARCHAR(w.LAST_ARRIVED_TS, 'YYYY-MM-DD') || ', das ' "
                                    f"|| TO_VARCHAR(w.LAST_ARRIVED_TS, {HM}) || ' às ' || TO_VARCHAR(w.DONE_TS, {HM}) "
                                    "|| IFF(w.N_VISITS > 1, ' (2.ª visita)', '')"},
        label="work done (at the visit that completed the work order)"))
    s.append(Entity(
        "WORK_ORDER_ITEM", WO_ITEMS, sid("WORK_ORDER_ITEM", "x.WORK_ORDER_N * 100 + x.K"),
        {"WORK_ORDER_ID": sid("WORK_ORDER", "x.WORK_ORDER_N"), "WORK_ID": sid("WORK", "x.WORK_ORDER_N"),
         "WORK_SPECIFICATION_ID": sid("WORK_SPEC", "w.SPEC_K"),
         "BUSINESS_INTERACTION_ID": sid("WORK_ORDER", "x.WORK_ORDER_N"),
         "ACTION": "w.ACTION", "QUANTITY": "'1'", "PRODUCT_ID": sid("PRODUCT", "x.LINE_SEQ"),
         "RESOURCE_ID": f"IFF(x.DEVICE_KIND IS NULL, NULL, {sid('DEVICE', 'x.LINE_SEQ * 10 + x.DEVICE_KIND')})"},
        label="work order items (line installed or repaired, home equipment)"))
    s.append(Link("PARTY_ROLE_INVOLVED_IN_WORK_ORDER", WORK_ORDERS,
                  {"WORK_ORDER_ID": sid("WORK_ORDER", "w.WORK_ORDER_N"), "PARTY_ROLE_ID": sid("CUSTOMER", "w.CUST_N")},
                  label="work order -> customer"))
    s.append(Link("BUSINESS_INTERACTION_LOCATION", WORK_ORDERS,
                  {"BUSINESS_INTERACTION_LOCATION_ID": sid("FUL_WO_LOCATION", "w.WORK_ORDER_N"),
                   "LOCATION_ROLE": "IFF(w.WORK_TYPE = 'INSTALACAO', 'Local de instalação', 'Local da intervenção')",
                   "PLACE_ID": sid("ADDRESS", "w.CUST_N"), "BUSINESS_INTERACTION_ID": sid("WORK_ORDER", "w.WORK_ORDER_N")},
                  label="work order -> customer address"))
    s.append(Link("BUSINESS_INTERACTION_REFERENCES", WORK_ORDERS,
                  {"BUSINESS_INTERACTION_ID": sid("WORK_ORDER", "w.WORK_ORDER_N"),
                   "RELATED_BUSINESS_INTERACTION_ID": sid("SERVICE_ORDER", "w.ORDER_N")},
                  where="w.WORK_TYPE = 'INSTALACAO'", label="installation work order -> service order"))
    s.append(Link("BUSINESS_INTERACTION_REFERENCES", WORK_ORDERS,
                  {"BUSINESS_INTERACTION_ID": sid("WORK_ORDER", "w.WORK_ORDER_N"),
                   "RELATED_BUSINESS_INTERACTION_ID": sid("TICKET", "w.TICKET_N")},
                  where="w.WORK_TYPE = 'REPARACAO'", label="repair work order -> trouble ticket"))

    # --- appointments: one 2-hour slot per visit -------------------------------------------------------
    s.append(Entity(
        "SIMPLE_TEMPORAL_EXPRESSION", VISITS, sid("TEMPORAL_EXPR", "v.VISIT_N"),
        {"TIME_PERIOD": f"TO_VARCHAR(v.SLOT_FROM, {ISO}) || v.UTC_OFFSET || '/' || TO_VARCHAR(v.SLOT_TO, {ISO}) || v.UTC_OFFSET",
         "CALENDRICAL_SYSTEM": "'Gregoriano'", "TIME_ZONE_ID": sid("FUL_TIME_ZONE", "v.TZ_N")},
        label="appointment slot periods"))
    s.append(Entity(
        "CALENDAR_EVENT", VISITS, sid("CALENDAR_ENTRY", "v.VISIT_N"),
        {"CALENDAR_ENTRY.ID": "'AGD-' || SUBSTR(v.WO_REF, 4) || '-' || v.VISIT_K",
         "SUMMARY": "IFF(v.WORK_TYPE = 'INSTALACAO', 'Instalação', 'Reparação') || ' - ' || v.VISIT_K || '.ª visita' "
                    "|| IFF(v.VISIT_K > 1, ' (reagendada)', '')",
         "DESCRIPTION": f"v.SPEC_NAME || ' - janela ' || TO_VARCHAR(v.SLOT_FROM, {HM}) || '-' || TO_VARCHAR(v.SLOT_TO, {HM}) "
                        "|| ' (' || v.WO_REF || ')'",
         "COMMENT": f"IFF(v.FAILED, 'Visita sem sucesso (técnico no local às ' || TO_VARCHAR(v.ARRIVED_TS, {HM}) || '): ' "
                    f"|| v.FAIL_REASON || '. Nova visita marcada para ' || TO_VARCHAR(v.NEXT_SLOT_FROM, 'YYYY-MM-DD HH24:MI') "
                    f"|| '-' || TO_VARCHAR(v.NEXT_SLOT_TO, {HM}) || '.', 'Visita concluída: técnico no local às ' "
                    f"|| TO_VARCHAR(v.ARRIVED_TS, {HM}) || ', trabalho terminado às ' || TO_VARCHAR(v.DONE_TS, {HM}) || '.')",
         # iCalendar values, as the SID attributes prescribe.
         "CALENDAR_ENTRY.STATUS": "'CONFIRMED'", "ACCESS_CLASSIFICATION": "'PRIVATE'", "IS_RVSP_REQUESTED": "TRUE",
         "CREATION_DATE": "v.BOOKED_TS", "LAST_MODIFIED_DATE": "v.DONE_TS", "VERSION_NR": "'1'",
         "CALENDAR_ID": sid("FF_SCHEDULE", "v.CONTRACTOR_N"),
         "TEMPORAL_EXPRESSION_ID": sid("TEMPORAL_EXPR", "v.VISIT_N"),
         "SIMPLE_TEMPORAL_EXPRESSION_ID": sid("TEMPORAL_EXPR", "v.VISIT_N"),
         # iCalendar PRIORITY (1 highest): repairs before installs, business customers first.
         "PRIORITY": "IFF(v.WORK_TYPE = 'REPARACAO', IFF(v.IS_BUSINESS, 1, 3), IFF(v.IS_BUSINESS, 4, 5))",
         "RESOURCES": "v.RESOURCES",
         "VALID_FOR_START_DATE_TIME": "v.SLOT_FROM", "VALID_FOR_END_DATE_TIME": "v.SLOT_TO",
         "PLACE_ID": sid("ADDRESS", "v.CUST_N"), "FREEBUSY_TYPE": "'BUSY'"},
        label="appointment slots (calendar events in the contractor work schedule)"))
    s.append(Link("APPOINTMENT", VISITS,
                  {"APPOINTMENT_ID": sid("APPOINTMENT", "v.VISIT_N"),
                   "ID": "'MAR-' || SUBSTR(v.WO_REF, 4) || '-' || v.VISIT_K",
                   "CALENDAR_ENTRY_ID": sid("CALENDAR_ENTRY", "v.VISIT_N")},
                  label="appointments"))
    s.append(Link("CALENDAR_ENTRY_PARTICIPATION", VISITS,
                  {"CALENDAR_ENTRY_PARTICIPATION_ID": sid("CE_PARTICIPATION", "v.VISIT_N"),
                   "PARTICIPATION_TYPE": "'ATTENDEE'", "REQUESTED_PARTICIPATION": "'REQ-PARTICIPANT'",
                   "RESPONDED_PARTICIPATION": "'ACCEPTED'",
                   "CALENDAR_ENTRY_ID": sid("CALENDAR_ENTRY", "v.VISIT_N"), "PARTY_ROLE_ID": sid("CUSTOMER", "v.CUST_N"),
                   "SENDER_ID": sid("SERVICE_PROVIDER", "1")},
                  label="appointment -> customer (invited by SnowTelco)"))
    s.append(Link("CUSTOMER_PRODUCT_ORDER_ITEM_REQUIRES_APPOINTMENT",
                  f"{W}.L_FULFILMENT_WO_ITEM x JOIN {W}.W_VISIT v ON v.WORK_ORDER_N = x.WORK_ORDER_N",
                  {"CUSTOMER_PRODUCT_ORDER_ITEM_ID": sid("ORDER_ITEM", "x.ORDER_ITEM_N"),
                   "APPOINTMENT2_ID": sid("APPOINTMENT", "v.VISIT_N")},
                  where="x.ORDER_ITEM_N IS NOT NULL", label="order item -> installation appointments (incl. rescheduled)"))

    # --- courier shipments ------------------------------------------------------------------------
    s.append(Link(
        "STOCK_ITEM_SHIPMENT", SHIPMENTS,
        {"STOCK_ITEM_SHIPMENT_ID": sid("SHIPMENT", "s.SHIPMENT_N"), "ID": "s.SHIP_REF",
         "ACTION_REQUESTED": "'Realizar'", "REQUEST_TYPE": "'Envio por transportadora'",
         "REQUESTED_DATE": "DATEADD(hour, 18, s.ESTIMATED_DATE::TIMESTAMP_NTZ)",
         "PARTY_ROLE_ID": sid("CUSTOMER", "s.CUST_N"), "PLACE_ID": sid("ADDRESS", "s.CUST_N"),
         "CUSTOMER_PRODUCT_ORDER_ITEM_ID": sid("ORDER_ITEM", "s.ORDER_ITEM_N"),
         "STOCK_LOCATION_ID": sid("STOCK_LOCATION", "1")},
        label="courier shipments (central warehouse -> customer address)"))
    s.append(Link(
        "STOCK_ITEM_SHIPMENT_ITEM", f"{W}.L_FULFILMENT_SHIPMENT_ITEM i",
        {"STOCK_ITEM_SHIPMENT_ITEM_ID": sid("SHIPMENT_ITEM", "i.SHIPMENT_N * 10 + i.KIND"),
         "ID": "i.SHIP_REF || '-' || LPAD(i.KIND::VARCHAR, 2, '0')", "QUANTITY": "1",
         "CUSTOMER_PRODUCT_ORDER_ITEM_ID": sid("ORDER_ITEM", "i.ORDER_ITEM_N"),
         "STOCK_ITEM_ID": sid("STOCK_ITEM", "i.ITEM_N"), "STOCK_ITEM_SHIPMENT_ID": sid("SHIPMENT", "i.SHIPMENT_N"),
         "STOCK_ITEM_STOCK_LEVEL_ID": f"IFF(i.LEVEL_MONTH IS NULL, NULL, {level_id('i', 'i.LEVEL_MONTH')})"},
        label="shipment items (SIM card, handset)"))
    s.append(Link(
        "SHIPMENT_TRACKING", SHIPMENTS,
        {"SHIPMENT_TRACKING_ID": sid("TRACKING", "s.SHIPMENT_N"), "ID": "'SEG-' || SUBSTR(s.SHIP_REF, 5)",
         "CARRIER_SHIPMENT_ID": "s.TRACKING_CODE",
         "CARRIER_TRACKING_URL": f"'{CTT_TRACKING}' || s.TRACKING_CODE || '&SearchInput=' || s.TRACKING_CODE",
         "ESTIMATED_DELIVERY_DATE": "DATEADD(hour, 18, s.ESTIMATED_DATE::TIMESTAMP_NTZ)", "STATUS": "s.STATUS",
         # place = delivery address (as on the shipment), place2 = where the parcel leaves from.
         "PLACE_ID": sid("ADDRESS", "s.CUST_N"), "PLACE2_ID": sid("SHOP_ADDRESS", "1"),
         "STOCK_ITEM_SHIPMENT_ID": sid("SHIPMENT", "s.SHIPMENT_N")},
        label="CTT Expresso tracking"))
    s.append(Link(
        "SHIPMENT_CHECK_POINT", f"{W}.W_SHIPMENT_CHECKPOINT c",
        {"SHIPMENT_CHECK_POINT_ID": sid("CHECKPOINT", "c.CHECKPOINT_N"), "DATE": "c.CHECKPOINT_TS",
         "EXPECTED_DATE": "c.EXPECTED_TS", "MESSAGE": "c.MESSAGE", "SHIPMENT_TRACKING_ID": sid("TRACKING", "c.SHIPMENT_N")},
        where=f"c.CHECKPOINT_TS < {SNAP}", label="tracking checkpoints"))
    return s
