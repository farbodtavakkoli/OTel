"""SID load module (data release V5): interactions, marketing, geography and reference classes from
facts the data already holds: inquiries, rival offers, calendars, postcodes, streets, central offices
and time zones.

Everything here is derived, by a rule stated beside it, from the world model or from SID rows the
earlier modules load; nothing is a new fact. Geography follows the CTT street list the addresses
were drawn from (W_STREET, from REF_POSTAL_STREET): its streets and street-and-postcode stretches,
and the true postcodes of the customers' addresses (W_ADDRESS; the quality pass changes 18,224
recorded ones in URBAN_PROPERTY_ADDRESS afterwards, so that column is never read here). None of the
new locations carries a customer address (the Geography check wants one point per address).
Documents are the records SnowTelco must keep: each signed contract, invoice, price-update letter,
dunning notice and written complaint, with the templates the letters and contracts come from.
Calendars, time-zone rules, the measurement jobs' schedules and the capacity periods follow from
the world's calendar, the EU summer-time rule and the jobs' granularity. Marketing adds what the
ten campaigns already imply: their objectives, channels and offering, the rules that govern them
(loaded by policy.py), the agents who called for them, and their monthly results."""
from __future__ import annotations

import datetime as dt

from sidload import Entity, Link

from . import billing, care, engagement, fieldforce, fulfilment, loyalty, performance, policy, products, rating  # noqa: F401 (codes)
from .catalog import vals
from .engagement import party_sid
from .ids import CODES, W, q, register, sid

register("interactions_links", {
    "GEO_PLACE": 280,        # post codes n; streets 1e12; street segments 2e12; central offices 3e12; their areas 4e12
    "GEO_LINK": 281,         # street names n; address -> street segment 1e12; location types 2e12
    "IL_DOCUMENT": 282,      # templates n; contracts 1e12; bills 2e12; price letters 3e12; dunning notices 4e12; complaints 5e12
    "IL_PARTY_ROLE": 283,    # SnowTelco as buyer 1; marketing operators 1e12
    "IL_POLICY": 284,        # PDP -> execution point n; PEP -> execution point 1e12; scoped policy details 2e12
    "COMMITMENT": 285,       # minimum-term clause n = its contract's AGREEMENT local number
    "IL_REQUEST": 286,       # customer inquiries n = CONTACT_N; number returns 1e12 + the number's LINE_SEQ
    "IL_REQUEST_ROLE": 287,  # inquiry -> customer n = CONTACT_N
    "WORK_CALENDAR": 288,    # working-day calendars n; work periods 1e12
    "IL_REF": 289,           # time-zone rules n; schedules 1e12; capacity periods 2e12; monitored criteria 3e12;
                             # file types 4e12; natures 5e12; competitive tiers 7e12; competitor tiers 8e12; service places 9e12
    "MARKET_STAT": 290,      # market shares n = ORG_N * 100 + k
    "MKT_METRIC": 291,       # objectives n; indicator definitions 1e12; indicators 2e12; result months 3e12
})

E12 = 1_000_000_000_000


def at(block: int, expr: str) -> str:
    """Local number `expr` in block `block` of a shared code (block x 10^12 + expr)."""
    return f"{block * E12} + {expr}" if block else expr


# Other V5 agents' IDs (their discoveries "V5 IDs: ..."): SIBS and Payshop as third-party payment
# agencies (accounts_links, code 194).
def agency(k: int) -> str:
    return f"{W}.SYN_ID(194, {E12} + {k})"


CTT_LIST = "'2020-02-16'::TIMESTAMP_NTZ"   # the CTT postcode file snapshot REF_POSTAL_STREET comes from
START = "'<% start_date %>'::TIMESTAMP_NTZ"
END = "'<% end_date %>'"


def point(lon: str, lat: str) -> str:
    return f"'POINT(' || TO_VARCHAR({lon}) || ' ' || TO_VARCHAR({lat}) || ')'"


MONTHS_PT = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro", "novembro",
             "dezembro"]


def month_pt(day: str) -> str:
    """The month of a date, in Portuguese (SQL expression)."""
    return f"DECODE(MONTH({day}), " + ", ".join(f"{k}, '{m}'" for k, m in enumerate(MONTHS_PT, start=1)) + ")"


# --- geography ----------------------------------------------------------------------------------------
# One type per kind of location SID holds (code of its rows): address points (150), radio sites (301),
# street cabinets (361), municipalities (147), districts and autonomous regions (136), countries (887),
# roaming zones (876), and the four kinds this module adds.
LOCATION_TYPES = [  # k, symbol, name
    (1, "MOR", "Ponto de morada"), (2, "SIT", "Sítio de rádio"), (3, "ARM", "Armário de rua"), (4, "MUN", "Município"),
    (5, "DIS", "Distrito ou região autónoma"), (6, "PAI", "País"), (7, "ZON", "Zona geográfica de tarifação"),
    (8, "CP", "Código postal"), (9, "TRC", "Troço de rua"), (10, "CEN", "Central de telecomunicações"),
    (11, "ASC", "Área servida por uma central"),
]


def loc_type(k: int) -> str:
    return sid("GEO_LINK", at(2, str(k)))


# The true postcodes of the customers' addresses, each at the centre of its addresses' points
# (exact decimals, so the centre does not depend on the order the rows are added in).
POSTCODES = f"""(SELECT a.CP4, a.CP3,
        ROUND(AVG(ROUND(a.LONGITUDE, 6)::NUMBER(12, 6)), 6) AS LON, ROUND(AVG(ROUND(a.LATITUDE, 6)::NUMBER(12, 6)), 6) AS LAT
 FROM {W}.W_ADDRESS a GROUP BY 1, 2) p"""
# A street: one name in one locality of a municipality, numbered within the municipality (at most
# 400 rows of the CTT list per municipality, so three digits).
STREETS = f"""(SELECT DICOFRE, LOCALITY, STREET_FULL, MIN(STREET_TYPE) AS STREET_TYPE,
        ROW_NUMBER() OVER (PARTITION BY DICOFRE ORDER BY LOCALITY, STREET_FULL) AS STREET_K
 FROM {W}.W_STREET GROUP BY 1, 2, 3)"""
STREET_ID = sid("GEO_PLACE", at(1, "st.DICOFRE::INT * 1000 + st.STREET_K"))
# A stretch of a street with its own seven-digit postcode (a row of the CTT list), at the street's
# point in its postcode area (02_world_20 W_STREET_POINT).
SEGMENTS = f"""(SELECT s.*, st.STREET_K, sp.LATITUDE AS S_LAT, sp.LONGITUDE AS S_LON
 FROM {W}.W_STREET s
 JOIN {STREETS} st ON st.DICOFRE = s.DICOFRE AND st.LOCALITY = s.LOCALITY AND st.STREET_FULL = s.STREET_FULL
 LEFT JOIN {W}.W_STREET_POINT sp ON sp.DICOFRE = s.DICOFRE AND sp.CP4 = s.CP4 AND sp.STREET_FULL = s.STREET_FULL) st"""
# The central office of each municipality: its lowest-numbered radio site, where its OLTs stand
# (02_world_55 W_CO); the area it serves is the municipality whose fibre plant its OLTs feed.
EXCHANGES = f"""(SELECT co.DICOFRE, co.CO_SITE_N, si.LATITUDE, si.LONGITUDE, si.IN_SERVICE_DATE, m.MUNICIPALITY, m.WKT,
        o.N_OLT, o.FIRST_OLT
 FROM {W}.W_CO co
 JOIN {W}.W_SITE si ON si.SITE_N = co.CO_SITE_N
 JOIN {W}.REF_MUNICIPALITY_AREA m ON m.DICOFRE = co.DICOFRE
 LEFT JOIN (SELECT DICOFRE, COUNT(*) AS N_OLT, MIN(INSTALL_DATE) AS FIRST_OLT FROM {W}.W_OLT_CHASSIS GROUP BY 1) o
        ON o.DICOFRE = co.DICOFRE) x"""


def geography() -> list:
    s: list = []
    s.append(Link("GEOGRAPHIC_LOCATION_TYPE", vals(["K", "SYMBOL", "NAME"], LOCATION_TYPES),
                  {"GEOGRAPHIC_LOCATION_TYPE_ID": loc_type_v("v.K"), "NAME": "v.NAME", "SYMBOL": "v.SYMBOL"},
                  label="kinds of geographic location"))
    s.append(Entity(
        "GEOGRAPHIC_POST_CODE", POSTCODES, sid("GEO_PLACE", "p.CP4::INT * 1000 + p.CP3::INT"),
        {"CODE": "p.CP4 || '-' || p.CP3", "GEOMETRY": point("p.LON", "p.LAT"),
         "ACCURACY": "'Centro dos pontos das moradas do código postal (WGS84)'", "GEOGRAPHIC_LOCATION_TYPE_ID": loc_type(8),
         "PLACE.ID": "'CP-' || p.CP4 || '-' || p.CP3", "PLACE.VALID_FOR_START_DATE_TIME": CTT_LIST},
        label="postcodes of the customers' addresses (CTT, true values)"))
    s.append(Entity(
        "COMMON.STREET", f"{STREETS} st", STREET_ID,
        {"PLACE.ID": "'RUA-' || st.DICOFRE || '-' || LPAD(st.STREET_K::VARCHAR, 3, '0')", "PLACE.VALID_FOR_START_DATE_TIME": CTT_LIST},
        label="streets (CTT list: one name in one locality of a municipality)"))
    s.append(Link(
        "STREET_NAME", f"{STREETS} st",
        {"STREET_NAME_ID": sid("GEO_LINK", "st.DICOFRE::INT * 1000 + st.STREET_K"), "NAME": "st.STREET_FULL",
         "NAME_TYPE": "'Designação oficial (CTT)'", "STREET_TYPE": "st.STREET_TYPE", "STREET_ID": STREET_ID},
        label="street names as CTT writes them (type and title in full)"))
    s.append(Entity(
        "STREET_SEGMENT", SEGMENTS, sid("GEO_PLACE", at(2, "st.DICOFRE::INT * 1000 + st.IDX")),
        {"SUBURB": "st.LOCALITY", "STREET_ID": STREET_ID, "GEOMETRY": point("ROUND(st.S_LON, 6)", "ROUND(st.S_LAT, 6)"),
         "ACCURACY": "'Ponto da rua no código postal (WGS84)'", "GEOGRAPHIC_LOCATION_TYPE_ID": loc_type(9),
         "PLACE.ID": "'TRC-' || st.CP4 || '-' || st.CP3 || '-' || st.DICOFRE || '-' || LPAD(st.IDX::VARCHAR, 3, '0')",
         "PLACE.VALID_FOR_START_DATE_TIME": CTT_LIST},
        label="street segments (one per street and seven-digit postcode)"))
    # Each customer address lies on the CTT row it was drawn from: municipality, postcode, street and
    # locality (unique in the list; the person is the customer, or a company's contact 5,000,000 + n).
    s.append(Link(
        "STREET_SEGMENT_GEO_ADDRESS_RELATIONSHIP",
        f"""{W}.W_CUSTOMER c
JOIN {W}.W_ADDRESS a ON a.PERSON_N = IFF(c.IS_ORGANIZATION, 5000000 + c.CUST_N, c.CUST_N)
JOIN {W}.W_STREET st ON st.DICOFRE = a.DICOFRE AND st.CP4 = a.CP4 AND st.CP3 = a.CP3 AND st.STREET_FULL = a.STREET_FULL
     AND st.LOCALITY = a.LOCALITY""",
        {"STREET_SEGMENT_GEO_ADDRESS_RELATIONSHIP_ID": sid("GEO_LINK", at(1, "c.CUST_N")), "RELATIONSHIP_TYPE": "'Situada no troço'",
         "STREET_SEGMENT_ID": sid("GEO_PLACE", at(2, "st.DICOFRE::INT * 1000 + st.IDX")), "GEOGRAPHIC_ADDRESS_ID": sid("ADDRESS", "c.CUST_N")},
        label="customer address -> its street segment"))
    s.append(Entity(
        "EXCHANGE_SERVICE_AREA", EXCHANGES, sid("GEO_PLACE", at(4, "x.DICOFRE::INT")),
        {"CODE": "x.DICOFRE", "EXCHANGE_SERVICE_AREA.NAME": "'Área da central de ' || x.MUNICIPALITY", "GEOMETRY": "x.WKT",
         "ACCURACY": q(fieldforce.OUTLINE_ACCURACY), "GEOGRAPHIC_LOCATION_TYPE_ID": loc_type(11),
         "PLACE.ID": "'ASC-' || x.DICOFRE", "PLACE.VALID_FOR_START_DATE_TIME": "x.FIRST_OLT::TIMESTAMP_NTZ"},
        label="areas the central offices serve (their municipality)"))
    s.append(Entity(
        "EXCHANGE_LOCATION", EXCHANGES, sid("GEO_PLACE", at(3, "x.DICOFRE::INT")),
        {"DATUM": "'WGS84'", "EXCHANGE_SERVICE_AREA_ID": sid("GEO_PLACE", at(4, "x.DICOFRE::INT")),
         "PROPERTY.NAME": "'Central de ' || x.MUNICIPALITY",
         "LAND_USE": "'Infraestrutura de telecomunicações: central de fibra (' || x.N_OLT || ' OLT) num sítio de rádio'",
         "GEOMETRY": point("ROUND(x.LONGITUDE, 6)", "ROUND(x.LATITUDE, 6)"), "ACCURACY": "'10 m (WGS84)'",
         "GEOGRAPHIC_SITE1_ID": sid("SITE", "x.CO_SITE_N"), "GEOGRAPHIC_LOCATION_TYPE_ID": loc_type(10),
         "PLACE.ID": "'CEN-' || x.DICOFRE", "PLACE.VALID_FOR_START_DATE_TIME": "x.IN_SERVICE_DATE::TIMESTAMP_NTZ"},
        label="central offices (one per municipality, at its lowest-numbered radio site)"))
    return s


def loc_type_v(expr: str) -> str:
    return sid("GEO_LINK", at(2, expr))


# --- calendars, time zones, schedules ------------------------------------------------------------------
DAYS = vals(["DOW", "DAY_NAME"], [(1, "Segunda-feira"), (2, "Terça-feira"), (3, "Quarta-feira"), (4, "Quinta-feira"),
                                   (5, "Sexta-feira"), (6, "Sábado"), (7, "Domingo")])
# SnowTelco's working days (the world's calendar, W_CAL: weekdays less the mandatory national
# holidays; Carnival, an optional holiday, is a working day), and the variants of the two
# municipalities whose municipal holiday the holiday list holds (REF_HOLIDAY: Lisboa, Porto).
WORK_CALENDARS = f"""(SELECT 1 AS K, NULL::VARCHAR AS DICOFRE, NULL::VARCHAR AS MUNICIPALITY, NULL::VARCHAR AS HOLIDAY, NULL::DATE AS HOLIDAY_DAY
 UNION ALL
 SELECT 1 + ROW_NUMBER() OVER (ORDER BY h.DICOFRE), h.DICOFRE, m.MUNICIPALITY, MIN(h.NAME), MIN(h.DATE)
 FROM {W}.REF_HOLIDAY h JOIN {W}.REF_MUNICIPALITY_AREA m ON m.DICOFRE = h.DICOFRE
 WHERE h.SCOPE = 'municipal' GROUP BY h.DICOFRE, m.MUNICIPALITY) k"""
WORKING_DAYS = ("Dias úteis: de segunda a sexta-feira, exceto os feriados obrigatórios (Código do Trabalho, art. 234.º); "
                "a terça-feira de Carnaval, feriado facultativo (art. 235.º), é dia útil")
# The 17 calendars SID holds: the installers' appointment agendas (fieldforce.py) and the contact
# centre queues' rosters (care.py).
CALENDARS = f"""(SELECT {sid("FF_SCHEDULE", "c.CONTRACTOR_N")} AS CAL_ID FROM {W}.W_CONTRACTOR c
 UNION ALL SELECT {sid("CC_SCHEDULE", "q.QUEUE_K")} FROM {W}.W_CARE_QUEUE q
 UNION ALL SELECT {sid("WORK_CALENDAR", "k.K")} FROM {WORK_CALENDARS}) c"""
# Each schedule's working period on each day it works: the agendas' appointment windows
# (fieldforce.SCHEDULE: weekdays 09:00-13:00 and 14:00-18:00, Saturday mornings) and each queue's
# opening hours (care.py HOURS_PT: the complaints and billing back offices on working days 09:00-18:00,
# the business line on working days, the technical line 24 hours, the others every day).
OFFICE_QUEUES = "('EMPRESAS', 'RECLAMACOES', 'BACKOFFICE')"
QUEUE_PERIOD = ("CASE q.CODE WHEN 'TECNICO' THEN '00:00-24:00' WHEN 'RECLAMACOES' THEN '09:00-18:00' WHEN 'BACKOFFICE' THEN '09:00-18:00' "
                "ELSE TO_VARCHAR(q.OPEN_MIN / 60, 'FM00') || ':00-' || IFF(q.CLOSE_MIN = 1440, '24', TO_VARCHAR(q.CLOSE_MIN / 60, 'FM00')) || ':00' END")
WORK_PERIODS = f"""(SELECT 1 AS KIND, c.CONTRACTOR_N AS KEY_N, d.DOW, d.DAY_NAME,
        IFF(d.DOW <= 5, '09:00-13:00 e 14:00-18:00', '09:00-13:00')::VARCHAR AS PERIOD,
        'AGENDA-PST-' || LPAD(c.CONTRACTOR_N::VARCHAR, 2, '0') AS CAL_CODE, {sid("FF_SCHEDULE", "c.CONTRACTOR_N")} AS CAL_ID
 FROM {W}.W_CONTRACTOR c CROSS JOIN (SELECT * FROM {DAYS}) d WHERE d.DOW <= 6
 UNION ALL
 SELECT 2, q.QUEUE_K, d.DOW, d.DAY_NAME, {QUEUE_PERIOD}, 'ESCALA-' || q.CODE, {sid("CC_SCHEDULE", "q.QUEUE_K")}
 FROM {W}.W_CARE_QUEUE q CROSS JOIN (SELECT * FROM {DAYS}) d WHERE q.CODE NOT IN {OFFICE_QUEUES} OR d.DOW <= 5) p"""


def _last_sunday(year: int, month: int) -> dt.date:
    d = dt.date(year, month + 1, 1) - dt.timedelta(days=1)
    return d - dt.timedelta(days=(d.weekday() + 1) % 7)


def _tz_rules() -> list[tuple]:
    """Standard and summer time of each time zone between the EU changes (01:00 UTC on the last
    Sunday of March and of October; Directive 2000/84/EC, Decreto-Lei 17/96) that touch the data."""
    zones = [(1, "WET", "WEST", 0), (2, "WET", "WEST", 0), (3, "AZOT", "AZOST", -60)]  # L_FULFILMENT_TZ
    changes = []
    for y in (2024, 2025, 2026):
        changes += [(_last_sunday(y, 3), True), (_last_sunday(y, 10), False)]
    changes.append((_last_sunday(2027, 3), True))
    rows = []
    for (start, summer), (end, _) in zip(changes, changes[1:]):
        for tz, std, dst, off in zones:
            m = off + (60 if summer else 0)
            rows.append((tz * 100 + len(rows) // 3 + 1, tz, dst if summer else std, f"{'+' if m >= 0 else '-'}{abs(m) // 60:02d}:{abs(m) % 60:02d}",
                         f"{start} 01:00:00", f"{end} 01:00:00", "Hora de verão" if summer else "Hora legal (inverno)", start.year))
    return rows


def calendars() -> list:
    s: list = []
    s.append(Entity(
        "STANDARD_WORK_CALENDAR", WORK_CALENDARS, sid("WORK_CALENDAR", "k.K"),
        {"CALENDAR.ID": "'CAL-UTEIS-' || COALESCE(UPPER(k.MUNICIPALITY), 'PT')", "CALENDRICAL_SYSTEM": "'Gregoriano'",
         "CALENDAR.DESCRIPTION": f"{q(WORKING_DAYS)} || IFF(k.DICOFRE IS NULL, '', '; também o feriado municipal de ' || k.MUNICIPALITY "
                                 f"|| ': ' || k.HOLIDAY || ', ' || DAY(k.HOLIDAY_DAY) || ' de ' || {month_pt('k.HOLIDAY_DAY')})",
         "CALENDAR_OWNER_ID": sid("SERVICE_PROVIDER", "1")},
        label="SnowTelco working-day calendars (national, and the Lisboa and Porto variants)"))
    s.append(Link(
        "STANDARD_WORK_CALENDAR_USED_FOR", f"{WORK_CALENDARS} JOIN {W}.W_COUNTRY pt ON pt.ISO2 = 'PT'",
        {"GEOGRAPHIC_LOCATION_ID": f"IFF(k.DICOFRE IS NULL, {sid('COUNTRY', 'pt.COUNTRY_N')}, {sid('FF_MUNICIPALITY', 'k.DICOFRE::INT')})",
         "STANDARD_WORK_CALENDAR_ID": sid("WORK_CALENDAR", "k.K")},
        label="working-day calendar -> where it applies (Portugal; Lisboa, Porto)"))
    s.append(Link("CALENDAR_LANGUAGE", CALENDARS, {"LANGUAGE_ID": sid("LANGUAGE", "1"), "CALENDAR_ID": "c.CAL_ID"},
                  label="calendars -> European Portuguese"))
    s.append(Entity(
        "STANDARD_WORK_PERIOD", WORK_PERIODS, sid("WORK_CALENDAR", at(1, "p.KIND * 1000 + p.KEY_N * 10 + p.DOW")),
        {"DAY_OF_WEEK": "p.DAY_NAME", "PERIOD": "p.PERIOD", "FREEBUSY_TYPE": "'Disponível'",
         "CALENDAR_ACTION_ENTRY.VALID_FOR_START_DATE_TIME": START,
         "CALENDAR_ENTRY.ID": "p.CAL_CODE || '-' || p.DOW", "SUMMARY": "'Horário de trabalho: ' || p.DAY_NAME || ', ' || p.PERIOD",
         "CALENDAR_ENTRY.DESCRIPTION": "IFF(p.KIND = 1, 'Janelas de marcação de visitas', 'Horário de abertura da fila') || ' à ' "
                                       "|| LOWER(p.DAY_NAME) || ' (' || p.PERIOD || ')'",
         "CALENDAR_ENTRY.STATUS": "'Confirmado'", "CALENDAR_ID": "p.CAL_ID"},
        label="working periods of the agendas and rosters, one per day they work"))
    # --- time zones: standard and summer offsets, each valid between two EU changes
    tz = vals(["K", "TZ", "ABBR", "OFFSET", "FROM_TS", "TO_TS", "KIND", "YR"], _tz_rules())
    s.append(Link(
        "TIME_ZONE_RULE", tz,
        {"TIME_ZONE_RULE_ID": sid("IL_REF", "v.K"), "ID": "'TZR-' || v.TZ || '-' || v.YR || IFF(v.KIND = 'Hora de verão', 'V', 'I')",
         "ABBREVIATION": "v.ABBR", "UTC_OFFSET": "v.OFFSET",
         "COMMENT": "v.KIND || ' (UTC' || v.OFFSET || '); muda às 01:00 UTC do último domingo de março e de outubro "
                    "(Diretiva 2000/84/CE; Decreto-Lei n.º 17/96)'",
         "VALID_FOR_START_DATE_TIME": "v.FROM_TS::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "v.TO_TS::TIMESTAMP_NTZ",
         "TIME_ZONE_ID": sid("FUL_TIME_ZONE", "v.TZ")},
        label="time-zone rules (WET/WEST; Azores UTC-1/UTC+0), between the EU summer-time changes"))
    # --- the 18 measurement jobs run on a recurring schedule of their granularity, since their creation
    jobs = vals(["N", "KIND", "JOB", "GRAN", "FMT", "PROD", "CONS", "CJOB", "GRP"], performance.JOBS)
    s.append(Entity(
        "RECURRING_SCHEDULE_DEFINITION", jobs, sid("IL_REF", at(1, "v.N")),
        {"RECURRING_FREQUENCY": "v.GRAN", "SCHEDULE_DEFINITION_START_TIME": performance.PM_SINCE,
         "SCHEDULE_DEFINITION_HOURS_RANGE": "'00:00-24:00'"},
        label="measurement job schedules (every 15 or 30 minutes, hourly or daily)"))
    return s


# --- capacity periods, monitored criteria ---------------------------------------------------------------
# The period each planned or actual capacity of an upgrade applies (W2's CAPACITY points to it): the
# plan from the quarter the review ordered the upgrade to its go-live, the actual capacity from the
# go-live on (an added carrier or a backhaul step stays; the next upgrade adds to it).
CAPACITY_PERIODS = f"""(SELECT 0 AS K, UPGRADE_N AS N, 'Capacidade planeada' AS KIND, 'célula' AS WHAT, ORDER_Q AS FROM_D, LIVE_ON AS TO_D
 FROM {W}.W_CAPACITY_UPGRADE
 UNION ALL SELECT 1, UPGRADE_N, 'Capacidade efetiva', 'célula', LIVE_ON, NULL FROM {W}.W_CAPACITY_UPGRADE WHERE LIVE_ON <= {END}
 UNION ALL SELECT 2, BH_UPGRADE_N, 'Capacidade planeada', 'ligação de backhaul', ORDER_Q, LIVE_ON FROM {W}.W_BACKHAUL_UPGRADE
 UNION ALL SELECT 3, BH_UPGRADE_N, 'Capacidade efetiva', 'ligação de backhaul', LIVE_ON, NULL FROM {W}.W_BACKHAUL_UPGRADE WHERE LIVE_ON <= {END}) c"""
# The SLA thresholds and their monthly evaluation monitor the fibre accesses on each SLA tier.
SLA_CLASSES = vals(["K", "TIER"], [(1, "Ouro"), (2, "Prata")])
SLA_MONTH_JOB = f"{W}.SYN_ID(178, 1)"   # network_links.py: the monthly SLA production job


def periods() -> list:
    s: list = []
    s.append(Link(
        "APPLICABLE_TIME_PERIOD", CAPACITY_PERIODS,
        {"APPLICABLE_TIME_PERIOD_ID": sid("IL_REF", at(2, "c.K * 1000000 + c.N")), "DAYS_OF_WEEK": "'1, 2, 3, 4, 5, 6, 7'",
         "FROM_TO_DATE_TIME": "TO_VARCHAR(c.FROM_D, 'YYYY-MM-DD') || '/' || COALESCE(TO_VARCHAR(c.TO_D, 'YYYY-MM-DD'), '..')",
         "RANGE_INTERVAL": "'closedBottom'",
         "VALID_FOR_START_DATE_TIME": "c.FROM_D::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "c.TO_D::TIMESTAMP_NTZ"},
        label="when each planned or actual upgrade capacity applies"))
    s.append(Entity(
        "MONITORED_CLASS_CRITERIA", SLA_CLASSES, sid("IL_REF", at(3, "v.K")),
        {"MONITORED_OBJECT_CLASS": "'CustomerFacingService (acesso de fibra FTTH de cliente empresarial)'",
         "OBJECT_INSTANCE_FILTER": "'Serviços de acesso de fibra abrangidos por um acordo de nível de serviço SLA ' || v.TIER",
         "MEASUREMENT_JOB_ID": SLA_MONTH_JOB},
        label="fibre accesses on SLA Ouro and on SLA Prata (what the SLA thresholds monitor)"))
    return s


# --- documents --------------------------------------------------------------------------------------------
FILE_TYPES = [  # k, code, MIME type, name
    (1, "PDF", "application/pdf", "Documento PDF"),
    (2, "PAPEL", None, "Documento impresso em papel"),
    (3, "CIUS-PT", "application/xml", "Fatura eletrónica XML UBL 2.1 (CIUS-PT)"),
    (4, "EMAIL", "message/rfc822", "Mensagem de correio eletrónico"),
]
NATURES = [(1, "Contrato"), (2, "Fatura"), (3, "Carta de alteração de preços"), (4, "Aviso de pagamento em atraso"),
           (5, "Reclamação escrita")]
# The templates SnowTelco's letters and contracts are produced from: one per contract kind and
# customer kind (the agreement types products.py writes), one per price-update letter, one per
# dunning notice (registered letter to businesses, SMS and e-mail to residential customers).
PATTERNS = [  # k, ID, name, nature
    (1, "MOD-CT-ADESAO-PART", "Contrato de adesão - particulares", 1),
    (2, "MOD-CT-ADESAO-EMP", "Contrato de adesão - empresas", 1),
    (3, "MOD-CT-RENOV-PART", "Renovação do período de fidelização - particulares", 1),
    (4, "MOD-CT-RENOV-EMP", "Renovação do período de fidelização - empresas", 1),
    (5, "MOD-CT-REFID-PART", "Refidelização (oferta de retenção) - particulares", 1),
    (6, "MOD-CT-REFID-EMP", "Refidelização (oferta de retenção) - empresas", 1),
    (7, "MOD-CARTA-PRECOS-2025", "Carta de atualização de preços a partir de 1 de fevereiro de 2025", 3),
    (8, "MOD-CARTA-PRECOS-2026", "Carta de atualização de preços a partir de 1 de fevereiro de 2026", 3),
    (9, "MOD-AVISO-COB-PART", "Aviso de pagamento em atraso por SMS e e-mail - particulares", 4),
    (10, "MOD-AVISO-COB-EMP", "Aviso de pagamento em atraso por carta registada - empresas", 4),
    # Since data release V5 a minimum term renews only by a retention offer accepted (5, 6) or, for
    # a large company or public body, a contract renewal it signs (11); 3 and 4 are the renewals of
    # the minimum term the contracts made before the data began carry.
    (11, "MOD-CT-RENOV-CONTR", "Renovação do contrato - empresas e entidades públicas", 1),
]


# The document specifications (catalog_links.py, SYN_ID(157, 100 + k)): 1 sign-up contract (residential),
# 2 service contract (business), 3 renewal, 4 invoice, 5 and 6 the 2025 and 2026 price letters, 7 dunning notice.
def doc_spec(k: str) -> str:
    return f"{W}.SYN_ID(157, 100 + {k})"


PATTERN_SPEC = {1: 1, 2: 2, 3: 3, 4: 3, 5: 3, 6: 3, 7: 5, 8: 6, 9: 7, 10: 7, 11: 3}


def file_type(k) -> str:
    return sid("IL_REF", at(4, str(k)))


def nature(k) -> str:
    return sid("IL_REF", at(5, str(k)))


# Contracts with a minimum term, exactly as products.py writes them (sign-ups local SUB_N, renewals
# 5e12 + SUB_N * 100 + block).
SIGNUPS = products.SUBS_MAIN + f""" JOIN {W}.W_CUSTOMER c ON c.CUST_N = s.CUST_N
LEFT JOIN {W}.W_CONTRACT_TERM rn ON rn.CONTRACT_SUB_N = s.SUB_N AND rn.TERM_K = 0 AND rn.TERM_KIND = 'RENOVACAO_ANTERIOR'"""
SIGNED = "s.LOYALTY_MONTHS > 0 AND ml.LINE_SEQ IS NOT NULL"
BILL_DOCS = f"{W}.W_BILL_DELIVERY b"
PRICE_LETTERS = f"{W}.W_PRICE_LETTER l"
COMPLAINT_DOCS = f"{W}.W_COMPLAINT k"
DOC_TEXT = {"BILL": "CASE b.MEDIUM WHEN 'PAPER' THEN 'Fatura em papel' WHEN 'CIUS_PT' THEN 'Fatura eletrónica CIUS-PT' "
                    "ELSE 'Fatura eletrónica (PDF)' END"}


def documents() -> list:
    s: list = []
    s.append(Link("DOCUMENT_FILE_TYPE", vals(["K", "CODE", "MIME", "NAME"], FILE_TYPES),
                  {"DOCUMENT_FILE_TYPE_ID": sid("IL_REF", at(4, "v.K")), "DESCRIPTOR_CODE": "v.CODE", "MIME_TYPE": "v.MIME", "NAME": "v.NAME"},
                  label="document formats SnowTelco issues and keeps"))
    s.append(Link("DOCUMENT_NATURE", vals(["K", "NAME"], NATURES),
                  {"DOCUMENT_NATURE_ID": sid("IL_REF", at(5, "v.K")), "NATURE_NAME": "v.NAME"}, label="document natures"))
    pats = vals(["K", "CODE", "NAME", "NAT"], PATTERNS)
    s.append(Entity(
        "PATTERN_DOCUMENT", pats, sid("IL_DOCUMENT", "v.K"),
        {"DOCUMENT.TYPE": "'Modelo'", "DOCUMENT_FILE_TYPE_ID": file_type(1),
         "DOCUMENT_SPECIFICATION_ID": doc_spec("CASE v.K " + " ".join(f"WHEN {k} THEN {n}" for k, n in PATTERN_SPEC.items()) + " END"),
         "ROOT_ENTITY.ID": "v.CODE", "ROOT_ENTITY.NAME": "v.NAME",
         "ROOT_ENTITY.DESCRIPTION": "'Modelo de documento: ' || v.NAME"},
        label="document templates (contracts, price-update letters, dunning notices)"))
    # A signed contract is kept as a PDF, from its template (agreement type, residential or business).
    s.append(Entity(
        "GENERATED_DOCUMENT", SIGNUPS, sid("IL_DOCUMENT", at(1, "s.SUB_N")),
        {"DOCUMENT.TYPE": "'Contrato assinado'", "CREATION_DATE": "s.START_DATE::TIMESTAMP_NTZ",
         "DOCUMENT.VALID_FOR_START_DATE_TIME": "s.START_DATE::TIMESTAMP_NTZ", "DOCUMENT.AGREEMENT_ID": sid("AGREEMENT", "s.SUB_N"),
         "DOCUMENT_FILE_TYPE_ID": file_type(1),
         "DOCUMENT_SPECIFICATION_ID": doc_spec("CASE WHEN rn.CUST_N IS NOT NULL THEN 3 WHEN c.IS_BUSINESS THEN 2 ELSE 1 END"),
         "ROOT_ENTITY.ID": "'DOC-CT-' || YEAR(s.START_DATE) || '-' || LPAD(s.SUB_N::VARCHAR, 11, '0')",
         "ROOT_ENTITY.NAME": "'Contrato ' || s.OFFER_NAME",
         "ROOT_ENTITY.DESCRIPTION": "IFF(rn.CUST_N IS NOT NULL, 'Renovação do período de fidelização', 'Contrato de adesão') || ' - ' "
                                    "|| IFF(c.IS_BUSINESS, 'empresas', 'particulares') || ' (modelo ' || IFF(rn.CUST_N IS NOT NULL, "
                                    "IFF(c.IS_BUSINESS, 'MOD-CT-RENOV-EMP', 'MOD-CT-RENOV-PART'), IFF(c.IS_BUSINESS, 'MOD-CT-ADESAO-EMP', "
                                    "'MOD-CT-ADESAO-PART')) || ')'"},
        where=SIGNED, label="signed minimum-term contracts (PDF)"))
    s.append(Entity(
        "GENERATED_DOCUMENT", products.RENEWALS, sid("IL_DOCUMENT", at(1, "r.AGR_N")),
        {"DOCUMENT.TYPE": "'Contrato assinado'", "CREATION_DATE": "r.TERM_START::TIMESTAMP_NTZ",
         "DOCUMENT.VALID_FOR_START_DATE_TIME": "r.TERM_START::TIMESTAMP_NTZ", "DOCUMENT.AGREEMENT_ID": sid("AGREEMENT", "r.AGR_N"),
         "DOCUMENT_FILE_TYPE_ID": file_type(1), "DOCUMENT_SPECIFICATION_ID": doc_spec("3"),
         "ROOT_ENTITY.ID": "'DOC-CT-' || YEAR(r.TERM_START) || '-' || LPAD(r.CONTRACT_SUB_N::VARCHAR, 11, '0') || '-R' || r.TERM_K",
         "ROOT_ENTITY.NAME": "'Contrato ' || r.OFFER_NAME || ' (renovação ' || r.TERM_K || ')'",
         "ROOT_ENTITY.DESCRIPTION": "IFF(r.TERM_KIND = 'REFIDELIZACAO', 'Refidelização', 'Renovação do contrato') || ' - ' "
                                    "|| IFF(r.IS_BUSINESS, 'empresas', 'particulares') || ' (modelo ' || IFF(r.TERM_KIND = 'REFIDELIZACAO', "
                                    "IFF(r.IS_BUSINESS, 'MOD-CT-REFID-EMP', 'MOD-CT-REFID-PART'), 'MOD-CT-RENOV-CONTR') || ')'"},
        label="signed renewals of the minimum term (PDF)"))
    # Every issued invoice: the PDF sent by e-mail or shown in the app, the printed paper invoice,
    # or the CIUS-PT XML sent to public bodies (W_BILL_DELIVERY); electronic ones with their delivery.
    s.append(Entity(
        "COMMON.DOCUMENT", BILL_DOCS, sid("IL_DOCUMENT", at(2, "b.BILL_N")),
        {"DOCUMENT.TYPE": DOC_TEXT["BILL"], "CREATION_DATE": "b.BILL_DATE::TIMESTAMP_NTZ",
         "DOCUMENT.VALID_FOR_START_DATE_TIME": "b.BILL_DATE::TIMESTAMP_NTZ",
         "DOCUMENT.BUSINESS_INTERACTION_ID": f"IFF(b.MEDIUM = 'PAPER', NULL, {sid('BILL_NOTICE', 'b.BILL_N')})",
         "DOCUMENT_FILE_TYPE_ID": "CASE b.MEDIUM WHEN 'PAPER' THEN " + file_type(2) + " WHEN 'CIUS_PT' THEN " + file_type(3)
                                  + " ELSE " + file_type(1) + " END",
         "DOCUMENT_SPECIFICATION_ID": doc_spec("4"),
         "ROOT_ENTITY.ID": "'DOC-' || b.INVOICE_NO", "ROOT_ENTITY.NAME": "'Fatura ' || b.INVOICE_NO"},
        label="invoices as issued (PDF, paper or CIUS-PT XML)"))
    s.append(Entity(
        "GENERATED_DOCUMENT", PRICE_LETTERS, sid("IL_DOCUMENT", at(3, "l.NOTIF_N")),
        {"DOCUMENT.TYPE": "'Carta de alteração de preços'", "CREATION_DATE": "l.SENT_DATE::TIMESTAMP_NTZ",
         "DOCUMENT.VALID_FOR_START_DATE_TIME": "l.SENT_DATE::TIMESTAMP_NTZ",
         "DOCUMENT.BUSINESS_INTERACTION_ID": sid("NOTIFICATION", "l.NOTIF_N"), "DOCUMENT_FILE_TYPE_ID": file_type(1),
         "DOCUMENT_SPECIFICATION_ID": doc_spec("4 + l.LETTER_K"),
         "ROOT_ENTITY.ID": "'DOC-NOT-' || TO_VARCHAR(l.SENT_DATE, 'YYYYMMDD') || '-' || l.CUST_N", "ROOT_ENTITY.NAME": "l.SUBJECT",
         "ROOT_ENTITY.DESCRIPTION": "'Carta em suporte duradouro (modelo MOD-CARTA-PRECOS-' || YEAR(l.EFFECTIVE_DATE) || ')'"},
        label="price-update letters (PDF in durable medium)"))
    s.append(Entity(
        "GENERATED_DOCUMENT", billing.DUNNING, sid("IL_DOCUMENT", at(4, "d.BILL_N")),
        {"DOCUMENT.TYPE": "IFF(d.IS_BUSINESS, 'Carta registada', 'Aviso por SMS e e-mail')", "CREATION_DATE": "d.CASE_START::TIMESTAMP_NTZ",
         "DOCUMENT.VALID_FOR_START_DATE_TIME": "d.CASE_START::TIMESTAMP_NTZ",
         "DOCUMENT.BUSINESS_INTERACTION_ID": sid("DUNNING_NOTICE", "d.BILL_N"),
         "DOCUMENT_FILE_TYPE_ID": f"IFF(d.IS_BUSINESS, {file_type(2)}, {file_type(4)})", "DOCUMENT_SPECIFICATION_ID": doc_spec("7"),
         "ROOT_ENTITY.ID": "'DOC-AV-' || d.BILL_N", "ROOT_ENTITY.NAME": "'Aviso de pagamento em atraso - fatura ' || d.INVOICE_NO",
         "ROOT_ENTITY.DESCRIPTION": "'Modelo ' || IFF(d.IS_BUSINESS, 'MOD-AVISO-COB-EMP', 'MOD-AVISO-COB-PART')"},
        label="dunning notices (registered letter to businesses, e-mail to residential customers)"))
    # A written complaint arrives as a document: the e-complaints book's form, the paper book's sheet
    # (DL 156/2005), or the complaint ANACOM forwards; the files stay in the document archive.
    s.append(Entity(
        "SIMPLE_DOCUMENT", COMPLAINT_DOCS, sid("IL_DOCUMENT", at(5, "k.COMPLAINT_N")),
        {"DOCUMENT.TYPE": "CASE k.CHANNEL WHEN 'LIVRO_PAPEL' THEN 'Folha do Livro de Reclamações' WHEN 'LIVRO_ELETRONICO' "
                          "THEN 'Reclamação do Livro de Reclamações Eletrónico' ELSE 'Reclamação encaminhada pela ANACOM' END",
         "CREATION_DATE": "k.FILED_TS", "DOCUMENT.VALID_FOR_START_DATE_TIME": "k.FILED_TS",
         "DOCUMENT.BUSINESS_INTERACTION_ID": sid("COMPLAINT", "k.COMPLAINT_N"),
         "DOCUMENT_FILE_TYPE_ID": f"IFF(k.CHANNEL = 'LIVRO_PAPEL', {file_type(2)}, {file_type(1)})",
         "ROOT_ENTITY.ID": "'DOC-REC-' || k.COMPLAINT_N", "ROOT_ENTITY.NAME": "'Reclamação escrita ' || k.COMPLAINT_N"},
        label="written complaints as received"))
    # Each document's nature follows from the record it documents.
    for src, doc, k, where in ((pats, sid("IL_DOCUMENT", "v.K"), "v.NAT", None),
                               (SIGNUPS, sid("IL_DOCUMENT", at(1, "s.SUB_N")), "1", SIGNED),
                               (products.RENEWALS, sid("IL_DOCUMENT", at(1, "r.AGR_N")), "1", None),
                               (BILL_DOCS, sid("IL_DOCUMENT", at(2, "b.BILL_N")), "2", None),
                               (PRICE_LETTERS, sid("IL_DOCUMENT", at(3, "l.NOTIF_N")), "3", None),
                               (billing.DUNNING, sid("IL_DOCUMENT", at(4, "d.BILL_N")), "4", None),
                               (COMPLAINT_DOCS, sid("IL_DOCUMENT", at(5, "k.COMPLAINT_N")), "5", None)):
        s.append(Link("DOCUMENT_HAS_DOCUMENT_NATURE", src, {"DOCUMENT_NATURE_ID": nature(k), "DOCUMENT_ID": doc}, where=where,
                      label="document -> nature"))
    return s


# --- the minimum-term clause of each contract ----------------------------------------------------------
EXIT_TERMS = (f"; a cessação antecipada por iniciativa do cliente dá lugar a um encargo: {policy.EXIT_FEE} "
              f"({policy.basis('EXIT_FEE_CAP_YEAR1_PCT')}; regra CESS-ENCARGO)")


def commitments() -> list:
    s: list = []
    s.append(Entity(
        "COMMITMENT_TERM_OR_CONDITION", SIGNUPS, sid("COMMITMENT", "s.SUB_N"),
        {"DURATION": "'P' || s.LOYALTY_MONTHS || 'M'",
         "AGREEMENT_TERM_OR_CONDITION.DESCRIPTION": f"'Período de fidelização de ' || s.LOYALTY_MONTHS || ' meses' || {q(EXIT_TERMS)}",
         "AGREEMENT_TERM_OR_CONDITION.VALID_FOR_START_DATE_TIME": "s.START_DATE::TIMESTAMP_NTZ",
         "AGREEMENT_TERM_OR_CONDITION.VALID_FOR_END_DATE_TIME": "DATEADD(month, s.LOYALTY_MONTHS, s.START_DATE)::TIMESTAMP_NTZ",
         "AGREEMENT_TERM_OR_CONDITION.AGREEMENT_ID": sid("AGREEMENT", "s.SUB_N"),
         "LEGALY_BINDING_AGREEMENT_ID": sid("AGREEMENT", "s.SUB_N"),
         "ROOT_ENTITY.ID": "'FID-' || s.SUB_N", "ROOT_ENTITY.NAME": "'Período de fidelização (' || s.LOYALTY_MONTHS || ' meses)'"},
        where=SIGNED, label="minimum-term clause of each sign-up contract"))
    # A renewal's term end is its last day (products.py): the clause ends the day after.
    s.append(Entity(
        "COMMITMENT_TERM_OR_CONDITION", products.RENEWALS, sid("COMMITMENT", "r.AGR_N"),
        {"DURATION": "'P24M'",
         "AGREEMENT_TERM_OR_CONDITION.DESCRIPTION": "'Novo período de fidelização de 24 meses (' || IFF(r.TERM_KIND = 'REFIDELIZACAO', "
                                                    f"'refidelização por oferta de retenção', 'renovação do contrato') || ')' || {q(EXIT_TERMS)}",
         "AGREEMENT_TERM_OR_CONDITION.VALID_FOR_START_DATE_TIME": "r.TERM_START::TIMESTAMP_NTZ",
         "AGREEMENT_TERM_OR_CONDITION.VALID_FOR_END_DATE_TIME": "DATEADD(day, 1, r.TERM_END)::TIMESTAMP_NTZ",
         "AGREEMENT_TERM_OR_CONDITION.AGREEMENT_ID": sid("AGREEMENT", "r.AGR_N"),
         "ROOT_ENTITY.ID": "'FID-' || r.CONTRACT_SUB_N || '-R' || r.TERM_K", "ROOT_ENTITY.NAME": "'Período de fidelização (24 meses)'"},
        label="minimum-term clause of each renewal (refidelização, renovação)"))
    return s


# --- interactions ------------------------------------------------------------------------------------------
# A contact about SnowTelco's offers (reason 'Informações comerciais') is a request for information,
# as a bill query is a billing inquiry (disputes.py): one inquiry per contact, ending with it.
INQUIRIES = f"""(SELECT k.CONTACT_N, k.CUST_N, k.CONTACT_TS, k.CHANNEL, c.IS_ORGANIZATION, h.END_TS
 FROM {W}.W_CONTACT k JOIN {W}.W_CUSTOMER c ON c.CUST_N = k.CUST_N
 LEFT JOIN {W}.W_CONTACT_HANDLING h ON h.CONTACT_N = k.CONTACT_N
 WHERE k.REASON = 'Informações comerciais') d"""
INQUIRY_TYPE = sid("BI_TYPE", "7500")   # a new interaction type (W5's local numbers 7,500-7,599)
# The interaction types SID already links (BUSINESS_INTERACTION_REFERENCES of complaints.py,
# fulfilment.py and network_depth.py, loaded before this file): the pairs of their types.
TYPE_PAIRS = """(SELECT DISTINCT a.BUSINESS_INTERACTION_TYPE_ID AS T1, b.BUSINESS_INTERACTION_TYPE_ID AS T2
 FROM SID_CORE.COMMON.BUSINESS_INTERACTION_REFERENCES r
 JOIN SID_CORE.COMMON.BUSINESS_INTERACTION a ON a.BUSINESS_INTERACTION_ID = r.BUSINESS_INTERACTION_ID
 JOIN SID_CORE.COMMON.BUSINESS_INTERACTION b ON b.BUSINESS_INTERACTION_ID = r.RELATED_BUSINESS_INTERACTION_ID
 WHERE r._SOURCE_SYSTEM = 'SNOWTELCO_SYNTH' AND a.BUSINESS_INTERACTION_TYPE_ID IS NOT NULL AND b.BUSINESS_INTERACTION_TYPE_ID IS NOT NULL) p"""
# A ported-in number goes back to the operator holding its range once its contract has ended other
# than by porting out and the 3-month quarantine is over (ANACOM Regulamento n.º 38/2025, art. 2.º ff;
# reference/dq_rules.csv DQ_PHONE_GUARD_MONTHS); returns that fall inside the data.
QUARANTINE_MONTHS = 3
RETURNS = f"""(SELECT n.NUM_LINE_N, n.LINE_TYPE, n.DONOR_OPERATOR, n.PHONE_NUMBER, l.LINE_SEQ, st.LAST_END,
        DATEADD(month, {QUARANTINE_MONTHS}, st.LAST_END) AS RETURN_DATE
 FROM {W}.W_NUMBER n
 JOIN {W}.W_LINE l ON l.LINE_N = n.NUM_LINE_N
 JOIN (SELECT ln.NUM_LINE_N, MAX(COALESCE(l2.END_DATE, '9999-12-31')) AS LAST_END
       FROM {W}.W_LINE_NUMBER ln JOIN {W}.W_LINE l2 ON l2.LINE_N = ln.LINE_N GROUP BY 1) st ON st.NUM_LINE_N = n.NUM_LINE_N
 LEFT JOIN {W}.W_PORT po ON po.LINE_N = n.NUM_LINE_N AND po.DIRECTION = 'OUT'
 WHERE n.IS_PORTED_IN AND po.LINE_N IS NULL AND st.LAST_END < '9999-12-31'
   AND DATEADD(month, {QUARANTINE_MONTHS}, st.LAST_END) BETWEEN '<% start_date %>' AND {END}) n"""


def interactions() -> list:
    s: list = []
    s.append(Link("BUSINESS_INTERACTION_TYPE", "(SELECT 1 AS N) x",
                  {"BUSINESS_INTERACTION_TYPE_ID": INQUIRY_TYPE, "NAME": "'Pedido de informação comercial'",
                   "DESCRIPTION": "'Pedido de informação do cliente sobre ofertas, tarifários, equipamentos ou serviços (não sobre uma fatura)'"},
                  label="interaction type: commercial information request"))
    s.append(Entity(
        "CUSTOMER_INQUIRY", INQUIRIES, sid("IL_REQUEST", "d.CONTACT_N"),
        {"BUSINESS_INTERACTION.ID": "'PIC-' || TO_VARCHAR(d.CONTACT_TS, 'YYYYMMDD') || '-' || d.CONTACT_N",
         "START_DATE": "d.CONTACT_TS", "END_DATE": "d.END_TS",
         "BUSINESS_INTERACTION.STATUS": "IFF(d.END_TS IS NULL, 'Em resposta', 'Esclarecido')",
         "BUSINESS_INTERACTION.DESCRIPTION": "'Pedido de informações comerciais (' || d.CHANNEL || ')'",
         "BUSINESS_INTERACTION_TYPE_ID": INQUIRY_TYPE},
        label="customer inquiries (commercial information requests)"))
    s.append(Entity(
        "PARTY_INTERACTION_ROLE", INQUIRIES, sid("IL_REQUEST_ROLE", "d.CONTACT_N"),
        {"BUSINESS_INTERACTION_ROLE.NAME": "'Requerente'", "BUSINESS_INTERACTION_ID": sid("IL_REQUEST", "d.CONTACT_N"),
         "PARTY_ID": party_sid("d"), "PARTY_ROLE_ID": sid("CUSTOMER", "d.CUST_N")},
        label="inquiry -> customer"))
    s.append(Link("BUSINESS_INTERACTION_TYPE_ALLOWS_ASSOCIATION_BETWEEN", TYPE_PAIRS,
                  {"BUSINESS_INTERACTION_TYPE_ID": "p.T1", "BUSINESS_INTERACTION_TYPE1_ID": "p.T2"},
                  label="interaction type pairs SID links (complaints -> what they are about)"))
    s.append(Entity(
        "NUMBER_RETIREMENT_REQUEST", RETURNS, sid("IL_REQUEST", at(1, "n.LINE_SEQ")),
        {"NUMBER_PORTABILITY_REQUEST.NAME": "'Devolução do número ao operador detentor (' || n.DONOR_OPERATOR || ')'",
         "PROGRAM_DATE": "n.RETURN_DATE::TIMESTAMP_NTZ", "SOURCE": "n.DONOR_OPERATOR",
         "TELEPHONY_TYPE": "IFF(n.LINE_TYPE = 'MOBILE', 'Móvel', 'Fixo')", "VERSION": "'1'", "RESOURCE_NUMBER_ID": sid("NUMBER", "n.LINE_SEQ"),
         "BUSINESS_INTERACTION.ID": "'DEV-' || TO_VARCHAR(n.RETURN_DATE, 'YYYYMMDD') || '-' || n.LINE_SEQ",
         "BUSINESS_INTERACTION.START_DATE": "n.RETURN_DATE::TIMESTAMP_NTZ", "BUSINESS_INTERACTION.END_DATE": "n.RETURN_DATE::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.STATUS": "'Concluído'",
         "BUSINESS_INTERACTION.DESCRIPTION": f"'Devolução do número portado ' || n.PHONE_NUMBER || ' ao ' || n.DONOR_OPERATOR || "
                                             f"', {QUARANTINE_MONTHS} meses depois do fim do contrato (' || TO_VARCHAR(n.LAST_END, 'DD/MM/YYYY') || ')'"},
        label="ported-in numbers returned to the range holder after the quarantine"))
    return s


# --- party roles ---------------------------------------------------------------------------------------------
# SnowTelco buys under framework agreements from its suppliers (partners.py's supplier roles).
SUPPLIER_KINDS = "('FORNECEDOR_REDE', 'FORNECEDOR_EQUIPAMENTO', 'FABRICANTE_TERMINAIS', 'LOGISTICA', 'INSTALADOR', 'CONTACT_CENTER')"
BUYS = f"(SELECT COUNT(*) AS N, MIN(SINCE_DATE) AS SINCE FROM {W}.W_EXT_ORG WHERE ORG_KIND IN {SUPPLIER_KINDS}) b"
# The agents who made the telemarketing campaign calls (02_world_99 W_CARE_TASK_AGENT, task kind
# TELEVENDA, reference CUST_N * 100 + CAMPAIGN_N) and the campaigns each called for.
CAMPAIGN_CALLS = f"""(SELECT t.CAMPAIGN_N, ta.AGENT_N, ta.START_TS
 FROM {W}.W_CARE_TASK_AGENT ta
 JOIN {W}.W_CAMPAIGN_TARGET t ON t.CUST_N * 100 + t.CAMPAIGN_N = ta.REF_N AND t.CHANNEL = 'Telemarketing'
 WHERE ta.TASK_KIND = 'TELEVENDA')"""
OPERATORS = f"""(SELECT a.*, x.FIRST_CALL, x.N_CALLS
 FROM {W}.W_CARE_AGENT a JOIN (SELECT AGENT_N, MIN(START_TS) AS FIRST_CALL, COUNT(*) AS N_CALLS FROM {CAMPAIGN_CALLS} GROUP BY 1) x
   ON x.AGENT_N = a.AGENT_N) a"""


def party_roles() -> list:
    s: list = []
    s.append(Entity(
        "BUYER", BUYS, sid("IL_PARTY_ROLE", "1"),
        {"PARTY_ID": sid("PROVIDER_PARTY", "1"), "ORGANIZATION_ID": sid("PROVIDER_PARTY", "1"), "PARTY_ROLE.STATUS": "'Ativo'",
         "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "b.SINCE::TIMESTAMP_NTZ", "ROOT_ENTITY.ID": "'COMPRADOR-SNOWTELCO'",
         "ROOT_ENTITY.NAME": "'SnowTelco (comprador)'",
         "ROOT_ENTITY.DESCRIPTION": "'Compra ao abrigo de acordos-quadro a ' || b.N || ' fornecedores: rede, equipamentos, cartões SIM, "
                                    "terminais, instalação, contact center e logística'"},
        label="SnowTelco as buyer"))
    s.append(Entity(
        "MARKETING_OPERATOR", OPERATORS, sid("IL_PARTY_ROLE", at(1, "a.AGENT_N")),
        {"PARTY_ID": sid("STAFF_PERSON", f"{care.STAFF} + a.AGENT_N"),
         "ORGANIZATION_ID": f"IFF(a.EMPLOYER = 'SNOWTELCO', {sid('PROVIDER_PARTY', '1')}, {sid('EXT_ORG', str(care.BPO_ORG))})",
         "PARTY_ROLE.STATUS": f"IFF(a.LEAVE_DATE IS NULL OR a.LEAVE_DATE > {END}, 'Ativo', 'Cessado')",
         "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "a.FIRST_CALL::DATE::TIMESTAMP_NTZ",
         "PARTY_ROLE.VALID_FOR_END_DATE_TIME": f"IFF(a.LEAVE_DATE <= {END}, a.LEAVE_DATE::TIMESTAMP_NTZ, NULL)",
         "ROOT_ENTITY.ID": "a.STAFF_NO || '-MKT'", "ROOT_ENTITY.NAME": "'Operador de campanhas de televendas'",
         "ROOT_ENTITY.DESCRIPTION": "a.N_CALLS || ' chamadas de campanha'"},
        label="marketing operators (the agents who made the telemarketing campaign calls)"))
    s.append(Link("MKT_OPERATOR_DESIGNS", f"(SELECT DISTINCT CAMPAIGN_N, AGENT_N FROM {CAMPAIGN_CALLS}) x",
                  {"MARKETING_CAMPAIGN_ID": sid("CAMPAIGN", "x.CAMPAIGN_N"), "MARKETING_OPERATOR_ID": sid("IL_PARTY_ROLE", at(1, "x.AGENT_N"))},
                  label="campaign -> the agents who called for it"))
    return s


# --- policy: execution points, scopes -------------------------------------------------------------------------
def _policy_rows() -> tuple[list, list]:
    """The loyalty execution points with the event of their Snow Pontos rule (policy.RULES), and each
    policy application's domains: a decision or enforcement point lies in the domains of the rules it
    uses; the loyalty execution points in Fidelização."""
    ev = {e[0]: e for e in policy.EVENTS}
    by_loyalty_rule = {r["ref"][1]: r for r in policy.RULES if r["ref"] and r["ref"][0] == "LOYALTY_RULE"}
    lep = []
    for n, rule_n, code, name, _descr in loyalty.EXECUTION_POINTS:
        e = ev[by_loyalty_rule[rule_n]["ev"]]
        realtime = e[3] == "Em tempo real"
        lep.append((n, code, name, 3 if realtime else 1, f"{e[3]} ({e[1].lower()})"))
    scopes = sorted({(1, r["pdp"], r["dom"]) for r in policy.RULES} | {(2, r["pep"], r["dom"]) for r in policy.RULES}
                    | {(3, n, 3) for n, *_ in loyalty.EXECUTION_POINTS})
    return lep, scopes


def policies() -> list:
    lep, scopes = _policy_rows()
    leps = vals(["K", "CODE", "NAME", "METHOD", "PERIOD"], lep)
    s: list = []
    s.append(Entity(
        "PXP_DIRECTION_DETAILS", leps, sid("IL_POLICY", "v.K"),
        {"PXP_COM_M_METHOD": "v.METHOD", "PXP_REQUEST_TIME_PERIOD": "v.PERIOD",
         "POLICY_DECISION_POINT_ID": sid("POL_DECISION_POINT", "4"), "POLICY_EXECUTION_POINT_ID": sid("LOYALTY_EXEC_POINT", "v.K"),
         "ROOT_ENTITY.ID": "'PDP-SP-' || v.CODE", "ROOT_ENTITY.NAME": "'Programa Snow Pontos -> ' || v.NAME"},
        label="Snow Pontos decision point -> each loyalty execution point"))
    s.append(Entity(
        "PXP_ENFORCEMENT_DETAILS", leps, sid("IL_POLICY", at(1, "v.K")),
        {"PXP_ENFORCEMENT_COM_M_METHOD": "v.METHOD", "PXP_ENFORCEMENT_REQUEST_TIME_PERIOD": "v.PERIOD",
         "POLICY_ENFORCEMENT_POINT_ID": sid("POL_ENFORCEMENT_POINT", "5"), "POLICY_EXECUTION_POINT_ID": sid("LOYALTY_EXEC_POINT", "v.K"),
         "ROOT_ENTITY.ID": "'PEP-SALDO-SP-' || v.CODE", "ROOT_ENTITY.NAME": "v.NAME || ' -> Saldo Snow Pontos'"},
        label="each loyalty execution point -> the Snow Pontos balance"))
    apps = vals(["KIND", "K", "DOM"], scopes)
    app_id = (f"CASE v.KIND WHEN 1 THEN {sid('POL_DECISION_POINT', 'v.K')} WHEN 2 THEN {sid('POL_ENFORCEMENT_POINT', 'v.K')} "
              f"ELSE {sid('LOYALTY_EXEC_POINT', 'v.K')} END")
    code = ("CASE v.KIND WHEN 1 THEN 'PDP' WHEN 2 THEN 'PEP' ELSE 'SP-EP' END || LPAD(v.K::VARCHAR, 2, '0') || '-' "
            "|| CASE v.DOM " + " ".join(f"WHEN {k} THEN '{c}'" for k, c, _, _ in policy.DOMAINS) + " END")
    s.append(Entity(
        "SCOPED_POLICY_DETAILS", apps, sid("IL_POLICY", at(2, "v.KIND * 10000 + v.K * 100 + v.DOM")),
        {"POLICY_DOMAIN_ID": sid("POL_DOMAIN", "v.DOM"), "POLICY_APPLICATION_ID": app_id, "ROOT_ENTITY.ID": "'ESC-' || " + code},
        label="policy application -> the domain it works in"))
    # Every campaign follows the target draw, consent and opt-out rules; those with telemarketing
    # calls also the outbound-call window (policy.py CAMPAIGN_RULES, as MKT_CAMPAIGN_RULE).
    rules = vals(["N", "CODE"], [(r["n"], r["code"]) for r in policy.RULES if r["code"] in policy.CAMPAIGN_RULES])
    phoned = f"(SELECT DISTINCT CAMPAIGN_N FROM {W}.W_CAMPAIGN_TARGET WHERE CHANNEL = 'Telemarketing')"
    s.append(Link(
        "MKT_CAMPAIGN_GOVERNED_BY",
        f"{W}.W_CAMPAIGN cp CROSS JOIN {rules} LEFT JOIN {phoned} t ON t.CAMPAIGN_N = cp.CAMPAIGN_N",
        {"MKT_CAMPAIGN_RULE_ID": sid("POL_RULE", "v.N"), "MARKETING_CAMPAIGN_ID": sid("CAMPAIGN", "cp.CAMPAIGN_N")},
        where=f"cp.START_DATE <= {END} AND (v.CODE <> 'CC-SAIDA' OR t.CAMPAIGN_N IS NOT NULL)",
        label="campaign -> the rules that govern it"))
    return s


# --- market ------------------------------------------------------------------------------------------------
# The operator shares the world holds (W_COMPETITOR, REF_COMPETITOR: ANACOM, 4.º trimestre de 2025):
# each operator's share of mobile and of fixed broadband, and the share each holds in a customer
# segment (W_COMPETITOR_SEGMENT: residential bundles take the fixed broadband share, residential
# mobile and prepaid the mobile share, the business segments the non-residential fixed-voice share).
SHARE_QUARTER = ("'2025-10-01'::TIMESTAMP_NTZ", "'2025-12-31'::TIMESTAMP_NTZ")
SEGMENT_BASIS = ("CASE WHEN g.CUST_TYPE = 'RES_BUNDLE' THEN 'quota de banda larga fixa' WHEN g.CUST_TYPE LIKE 'RES_%' "
                 "THEN 'quota do serviço móvel' ELSE 'quota não residencial no serviço fixo de voz' END")
SHARES = f"""(SELECT c.ORG_N, c.OPERATOR, 1 AS K, 'Serviço móvel' AS WHAT, c.MOBILE_SHARE_4Q2025 AS SHARE, 'Nacional' AS LVL,
        NULL::VARCHAR AS BASIS, NULL::NUMBER AS SEG_N
 FROM {W}.W_COMPETITOR c WHERE c.MOBILE_SHARE_4Q2025 IS NOT NULL
 UNION ALL
 SELECT c.ORG_N, c.OPERATOR, 2, 'Banda larga fixa', c.FIXED_BROADBAND_SHARE_4Q2025, 'Nacional', NULL, NULL
 FROM {W}.W_COMPETITOR c WHERE c.FIXED_BROADBAND_SHARE_4Q2025 IS NOT NULL
 UNION ALL
 SELECT c.ORG_N, c.OPERATOR, 10 + g.SEG_N, 'Segmento ' || g.NAME, c.SHARE, 'Segmento de clientes', {SEGMENT_BASIS}, g.SEG_N
 FROM {W}.W_COMPETITOR_SEGMENT c JOIN {W}.L_SEGMENT g ON g.CUST_TYPE = c.CUST_TYPE) m"""
# Competitive tiers by size and product lines, by a rule on the shares held: large when the operator
# holds a fifth of mobile or more, convergent when it also sells fixed broadband; an operator in
# the market only since the data began (DIGI, 4 Nov 2024) is an entrant.
TIERS = [  # k, perspective characteristic, size, tier description
    (1, "Serviços convergentes (fixo e móvel)", "Grande", "Operadores convergentes de referência, com mais de 20% do serviço móvel"),
    (2, "Serviços convergentes (fixo e móvel)", "Pequeno", "Novo operador convergente, no mercado desde novembro de 2024"),
    (3, "Só serviço móvel", "Pequeno", "Operador móvel sem rede fixa nem banda larga fixa (MVNO)"),
]
TIER_OF = ("CASE WHEN c.MOBILE_SHARE_4Q2025 >= 20 THEN 1 WHEN c.FIXED_BROADBAND_SHARE_4Q2025 IS NOT NULL THEN 2 ELSE 3 END")


def market() -> list:
    s: list = []
    s.append(Entity(
        "ATOMIC_MARKET_STATISTIC", SHARES, sid("MARKET_STAT", "m.ORG_N * 100 + m.K"),
        {"ID": "'QM-' || UPPER(m.OPERATOR) || '-' || m.K || '-4T2025'", "TYPE": "'Quota de mercado'", "CLASSIFICATION": "m.WHAT",
         "LEVEL": "m.LVL", "AMOUNT": "REPLACE(TO_VARCHAR(m.SHARE, 'FM990.0'), '.', ',') || '%'",
         "DESCRIPTION": "'Quota de ' || m.OPERATOR || ' - ' || LOWER(m.WHAT) || COALESCE(' (' || m.BASIS || ')', '') "
                        "|| ', 4.º trimestre de 2025 (ANACOM)'",
         "VALID_FOR_START_DATE_TIME": SHARE_QUARTER[0], "VALID_FOR_END_DATE_TIME": SHARE_QUARTER[1]},
        label="operator market shares (ANACOM, 4Q2025): mobile, fixed broadband, by customer segment"))
    s.append(Link("MARKET_STATISTIC_GATHERED_FOR_MARKET_SEGMENT", SHARES,
                  {"MARKET_STATISTIC_ID": sid("MARKET_STAT", "m.ORG_N * 100 + m.K"), "MARKET_SEGMENT_ID": sid("MARKET_SEGMENT", "m.SEG_N")},
                  where="m.SEG_N IS NOT NULL", label="segment share -> its market segment"))
    tiers = vals(["K", "CHARACTERISTIC", "SIZE", "DESCR"], TIERS)
    s.append(Link("COMPETITIVE_TIER", tiers,
                  {"COMPETITIVE_TIER_ID": sid("IL_REF", at(7, "v.K")), "PERSPECTIVE": "'Horizontal (mercado nacional)'",
                   "PERSPECTIVE_CHARACTERISTIC": "v.CHARACTERISTIC", "SIZE": "v.SIZE"},
                  label="competitive tiers (size, product lines)"))
    s.append(Link("COMPETITOR_TIER", tiers,
                  {"COMPETITOR_TIER_ID": sid("IL_REF", at(8, "v.K")), "DESCRIPTION": "v.DESCR",
                   "COMPETITIVE_TIER_ID": sid("IL_REF", at(7, "v.K"))},
                  label="tier levels the competitors sit in"))
    s.append(Link("COMPETITOR_OPERATES_WITHIN", f"{W}.W_COMPETITOR c",
                  {"COMPETITOR_TIER_ID": sid("IL_REF", at(8, TIER_OF)), "COMPETITOR_ID": sid("COMPETITOR", "c.ORG_N")},
                  label="competitor -> its tier"))
    # Each segment is served by the channels its completed sign-ups came through (W_ORDER).
    s.append(Link(
        "MARKET_SEGMENT_SERVED_BY",
        f"(SELECT DISTINCT g.SEG_N, o.SALES_CHANNEL FROM {W}.W_ORDER o JOIN {W}.L_SEGMENT g ON g.CUST_TYPE = o.CUST_TYPE "
        f"WHERE o.ORDER_TYPE = 'ADESAO' AND o.COMPLETED_DATE <= {END}) x",
        {"SALES_CHANNEL_ID": sid("SALES_CHANNEL", "x.SALES_CHANNEL"), "MARKET_SEGMENT_ID": sid("MARKET_SEGMENT", "x.SEG_N")},
        label="market segment -> the channels its sign-ups came through"))
    # Each segment is a party profile whose type is its customer-segment specification
    # (catalog_links.py: SYN_ID(157, 1e12 + segment code * 1e6 + local n)).
    s.append(Link("MARKET_SEGMENT_PROFILED_BY", f"{W}.L_SEGMENT g",
                  {"MARKET_SEGMENT_ID": sid("MARKET_SEGMENT", "g.SEG_N"),
                   "PARTY_PROFILE_SPEC_ID": f"{W}.SYN_ID(157, {E12} + 10 * 1000000 + g.SEG_N)"},
                  label="market segment -> its profile type"))
    return s


# --- marketing: objectives, channels, offerings, results --------------------------------------------------
# One objective per campaign type (W_CAMPAIGN.CAMPAIGN_TYPE).
OBJECTIVES = [  # k, campaign type, name, description
    (1, "Aquisição", "Conquistar clientes", "Novas adesões e novos serviços para os clientes do segmento visado"),
    (2, "Retenção", "Manter os clientes fora do período de fidelização",
     "Reduzir as saídas dos clientes sem fidelização, medidas contra o grupo de controlo"),
    (3, "Upsell", "Passar clientes para tarifários superiores", "Mudanças para o tarifário da campanha"),
    (4, "Fidelização", "Recompensar a utilização", "Mais utilização e satisfação dos clientes do programa"),
]
OBJECTIVE_OF = "CASE cp.CAMPAIGN_TYPE " + " ".join(f"WHEN '{t}' THEN {k}" for k, t, *_ in OBJECTIVES) + " END"
# The measures read for every campaign (one definition per objective) and how each is computed.
MEASURES = [  # m, name, unit, value type, how
    (1, "Clientes contactados", "clientes", "integer", "Contactos realizados no mês, por vaga (canal)"),
    (2, "Taxa de resposta", "%", "decimal", "Clientes que responderam / clientes contactados no mês, por vaga (canal)"),
    (3, "Taxa de oposição", "%", "decimal", "Clientes que se opuseram ao canal / clientes contactados no mês, por vaga (canal)"),
    (4, "Taxa de saída mensal", "%", "decimal",
     "Clientes do grupo que saíram no mês / clientes do grupo ainda clientes no início do mês; grupo alvo e grupo de controlo"),
]
INDICATOR_DEF = "{e12} + {obj} * 10 + {m}"
MONTH0 = "'2024-10-01'"
# Contacts, responses and opt-outs of each wave by month (W_CAMPAIGN_TARGET), and the monthly
# churn of each campaign's target and control groups (W_CAMPAIGN_PLAN, W_CUST_LIFE) from the
# campaign's first month for 12 months after its end, within the data.
WAVE_MONTHS = f"""(SELECT t.CAMPAIGN_N, ch.K, DATE_TRUNC(month, t.CONTACT_DATE) AS MONTH_START, COUNT(*) AS CONTACTED,
        COUNT_IF(t.RESPONDED) AS RESPONDED, COUNT_IF(t.OPTED_OUT) AS OPTED_OUT
 FROM {W}.W_CAMPAIGN_TARGET t
 JOIN (SELECT 1 AS K, 'E-mail' AS CHANNEL UNION ALL SELECT 2, 'SMS' UNION ALL SELECT 3, 'Telemarketing') ch ON ch.CHANNEL = t.CHANNEL
 WHERE t.CONTACT_DATE <= {END}
 GROUP BY 1, 2, 3)"""
GROUP_MONTHS = f"""(WITH g AS (
   SELECT p.CAMPAIGN_N, IFF(p.ARM = 'ALVO', 1, 2) AS G, DATE_TRUNC(month, cl.CHURN_DATE) AS LEFT_MONTH, COUNT(*) AS N
   FROM {W}.W_CAMPAIGN_PLAN p JOIN {W}.W_CUST_LIFE cl ON cl.CUST_N = p.CUST_N
   GROUP BY 1, 2, 3
 ), m AS (
   SELECT cp.CAMPAIGN_N, k.G, DATEADD(month, d.INDEX, DATE_TRUNC(month, cp.START_DATE)) AS MONTH_START
   FROM {W}.W_CAMPAIGN cp CROSS JOIN (SELECT 1 AS G UNION ALL SELECT 2) k,
        TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, 40))) d
   WHERE DATEADD(month, d.INDEX, DATE_TRUNC(month, cp.START_DATE)) <= LEAST(DATE_TRUNC(month, {END}::DATE),
                                                                            DATEADD(month, 12, DATE_TRUNC(month, cp.END_DATE)))
     AND cp.CAMPAIGN_N IN (SELECT CAMPAIGN_N FROM {W}.W_CAMPAIGN_PLAN)
 )
 SELECT m.CAMPAIGN_N, m.G, m.MONTH_START,
        SUM(IFF(g.LEFT_MONTH IS NULL OR g.LEFT_MONTH >= m.MONTH_START, g.N, 0)) AS AT_START,
        SUM(IFF(g.LEFT_MONTH = m.MONTH_START, g.N, 0)) AS LEFT_N
 FROM m JOIN g ON g.CAMPAIGN_N = m.CAMPAIGN_N AND g.G = m.G
 GROUP BY 1, 2, 3)"""


def marketing() -> list:
    s: list = []
    s.append(Link(
        "MARKETING_CAMPAIGN_LAUCHED_ACROSS_SALES_CHANNEL",
        f"(SELECT DISTINCT w.CAMPAIGN_N, w.SALES_CHANNEL FROM {engagement.WAVES}) x",
        {"MARKETING_CAMPAIGN_ID": sid("CAMPAIGN", "x.CAMPAIGN_N"), "SALES_CHANNEL_ID": sid("SALES_CHANNEL", "x.SALES_CHANNEL")},
        label="campaign -> sales channels of its waves (e-mail and SMS online, telemarketing telesales)"))
    s.append(Link(
        "MKT_CAMPAIGN_AIMS_TO_PLACE_PO", f"{W}.W_CAMPAIGN cp JOIN {W}.L_OFFER o ON o.OFFER_CODE = cp.OFFER_CODE",
        {"MARKETING_CAMPAIGN_ID": sid("CAMPAIGN", "cp.CAMPAIGN_N"), "PRODUCT_OFFERING_SPECIFICATION_ID": sid("OFFER_SPEC", "o.OFFER_N")},
        where=f"cp.START_DATE <= {END}", label="campaign -> the offering it promotes"))
    objs = f"""(SELECT v.*, x.SINCE, x.UNTIL FROM {vals(["K", "TYPE", "NAME", "DESCR"], OBJECTIVES)}
 JOIN (SELECT CAMPAIGN_TYPE, MIN(START_DATE) AS SINCE, MAX(END_DATE) AS UNTIL FROM {W}.W_CAMPAIGN GROUP BY 1) x ON x.CAMPAIGN_TYPE = v.TYPE) v"""
    s.append(Entity(
        "MARKETING_OBJECTIVE_DEFINITION", objs, sid("MKT_METRIC", "v.K"),
        {"MARKETING_OBJECTIVE_DEFINITION.TYPE": "v.TYPE", "ID": "'OBJ-MKT-' || v.K", "NAME": "v.NAME", "DESCRIPTION": "v.DESCR",
         "COLLECTION_TYPE": "'Resultados das campanhas'", "METRIC_LEVEL": "'Campanha'", "PERSPECTIVE": "'Marketing'", "STATUS": "'Ativo'",
         "ENTRY_DATE": "v.SINCE::TIMESTAMP_NTZ", "LAST_USED": "v.UNTIL::TIMESTAMP_NTZ",
         "METRIC_DEFINITION.VALID_FOR_START_DATE_TIME": "v.SINCE::TIMESTAMP_NTZ"},
        label="marketing objectives (one per campaign type)"))
    s.append(Link("MKT_CAMPAIGN_AIMS_TO_ACHEIVE_MKT_OBJECTIVE", f"{W}.W_CAMPAIGN cp",
                  {"MARKETING_OBJECTIVE_ID": sid("MKT_METRIC", OBJECTIVE_OF), "MARKETING_CAMPAIGN_ID": sid("CAMPAIGN", "cp.CAMPAIGN_N")},
                  where=f"cp.START_DATE <= {END}", label="campaign -> the objective of its type"))
    defs = (f"(SELECT o.OBJ, m.* FROM (SELECT * FROM {vals(['OBJ', 'OTYPE'], [(k, t) for k, t, *_ in OBJECTIVES])}) o "
            f"CROSS JOIN (SELECT * FROM {vals(['M', 'MNAME', 'UNIT', 'VTYPE', 'HOW'], MEASURES)}) m) d")
    s.append(Entity(
        "MARKETING_INDICATOR_DEFINITION", defs, sid("MKT_METRIC", INDICATOR_DEF.format(e12=E12, obj="d.OBJ", m="d.M")),
        {"MARKETING_INDICATOR_DEFINITION.METRIC_DEFINITION_ID": sid("MKT_METRIC", "d.OBJ"),
         "METRIC_DEF_MEASURE.METRIC_DEFINITION_ID": sid("MKT_METRIC", "d.OBJ"), "MARKETING_OBJECTIVE_ID": sid("MKT_METRIC", "d.OBJ"),
         "ACCURACY": "IFF(d.VTYPE = 'integer', 0, 2)", "CAPTURE_FREQUENCY": "'Mensal'", "CAPTURE_METHOD": "d.HOW",
         "CAPTURE_PERIOD": "'P1M'", "UNIT_OF_MEASURE": "d.UNIT", "VALUE_TYPE": "d.VTYPE",
         "METRIC_DEF_MEASURE.VALID_FOR_START_DATE_TIME": START},
        label="campaign result measures (contacts, response, opt-outs, monthly churn of target and control)"))
    months = f"(SELECT DATEADD(month, d.INDEX, {MONTH0}::DATE) AS MONTH_START, d.INDEX AS MI FROM TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, 26))) d " \
             f"WHERE DATEADD(month, d.INDEX, {MONTH0}::DATE) <= {END}) m"
    s.append(Link("METRIC_MEASURE_GROUP", months,
                  {"METRIC_MEASURE_GROUP_ID": sid("MKT_METRIC", at(3, "m.MI")),
                   "MEASURE_DATE_TIME": "TO_VARCHAR(m.MONTH_START, 'YYYY-MM-DD\"T\"HH24:MI:SS')",
                   "NAME": "'Campanhas - resultados de ' || TO_VARCHAR(m.MONTH_START, 'YYYY-MM')"},
                  label="campaign result months"))
    mi = f"DATEDIFF(month, {MONTH0}::DATE, x.MONTH_START)"
    waves = f"{WAVE_MONTHS} x JOIN {W}.W_CAMPAIGN cp ON cp.CAMPAIGN_N = x.CAMPAIGN_N CROSS JOIN (SELECT 1 AS M UNION ALL SELECT 2 UNION ALL SELECT 3) k"
    defn = sid("MKT_METRIC", INDICATOR_DEF.format(e12=E12, obj=f"({OBJECTIVE_OF})", m="k.M"))
    s.append(Entity(
        "MARKETING_INDICATOR", waves, sid("MKT_METRIC", at(2, f"x.CAMPAIGN_N * 100000 + x.K * 10000 + {mi} * 10 + k.M")),
        {"VALUE": "CASE k.M WHEN 1 THEN x.CONTACTED::VARCHAR WHEN 2 THEN TO_VARCHAR(ROUND(100 * x.RESPONDED / x.CONTACTED, 2)) "
                  "ELSE TO_VARCHAR(ROUND(100 * x.OPTED_OUT / x.CONTACTED, 2)) END",
         "ROOT_ENTITY_ID": sid("WAVE_LIST", "x.CAMPAIGN_N * 10 + x.K"), "METRIC_DEF_MEASURE_ID": defn,
         "MARKETING_INDICATOR_SPECIFICATION_ID": defn, "METRIC_MEASURE_GROUP_ID": sid("MKT_METRIC", at(3, mi))},
        label="campaign results by wave and month (contacts, response rate, opt-out rate)"))
    groups = f"{GROUP_MONTHS} x JOIN {W}.W_CAMPAIGN cp ON cp.CAMPAIGN_N = x.CAMPAIGN_N"
    gdef = sid("MKT_METRIC", INDICATOR_DEF.format(e12=E12, obj=f"({OBJECTIVE_OF})", m="4"))
    s.append(Entity(
        "MARKETING_INDICATOR", groups, sid("MKT_METRIC", at(2, f"x.CAMPAIGN_N * 100000 + (4 + x.G) * 10000 + {mi} * 10 + 4")),
        {"VALUE": "TO_VARCHAR(ROUND(100 * x.LEFT_N / NULLIF(x.AT_START, 0), 3))",
         "ROOT_ENTITY_ID": sid("CAMPAIGN_GROUP", "x.CAMPAIGN_N * 10 + x.G"), "METRIC_DEF_MEASURE_ID": gdef,
         "MARKETING_INDICATOR_SPECIFICATION_ID": gdef, "METRIC_MEASURE_GROUP_ID": sid("MKT_METRIC", at(3, mi))},
        label="monthly churn of each campaign's target and control groups"))
    return s


# --- other links -------------------------------------------------------------------------------------------
# A Multibanco reference belongs to SIBS, which runs the network; the Payshop network to Payshop.
MB_REFERENCES = f"{W}.W_CUSTOMER c"


def others() -> list:
    s: list = []
    s.append(Link("TPPA_OWNS_TPCPM", MB_REFERENCES,
                  {"THIRD_PARTY_COLLECTION_PM_ID": sid("PAYMENT_METHOD", "c.CUST_N"), "THIRD_PARTY_PAYMENT_AGENCY_ID": agency(1)},
                  where="c.PAYMENT_METHOD = 'MULTIBANCO'", label="Multibanco references -> SIBS"))
    s.append(Link("TPPA_OWNS_TPCPM", vals(["N", "AGENCY"], [(2, 1), (3, 2)]),
                  {"THIRD_PARTY_COLLECTION_PM_ID": sid("SHARED_PAYMENT_METHOD", "v.N"),
                   "THIRD_PARTY_PAYMENT_AGENCY_ID": f"{W}.SYN_ID(194, {E12} + v.AGENCY)"},
                  label="Multibanco and Payshop networks -> SIBS and Payshop"))
    # The old BSS customer number recognises the customers of every segment whose customers carry one
    # (the quality pass writes the specification and the numbers: W_DQ_LEGACY_ID).
    s.append(Link(
        "ENTITIES_RECOGNIZED_BY",
        f"(SELECT DISTINCT g.SEG_N FROM {W}.W_DQ_LEGACY_ID l JOIN {W}.W_CUSTOMER c ON c.CUST_N = l.CUST_N "
        f"JOIN {W}.L_SEGMENT g ON g.CUST_TYPE = c.CUST_TYPE) x",
        {"ENTITY_IDENTIFICATION_SPECIFICATION_ID": sid("DQ_LEGACY_ID_SPEC", "1"), "ENTITY_SPECIFICATION_ID": sid("PARTY_ROLE_SPEC", "x.SEG_N")},
        label="old BSS customer number -> the customer role specifications it recognises"))
    # What each dunning scenario contains: the rules its cases applied (billing.py).
    s.append(Link(
        "DUNNING_SCENARIO_CONTAINS",
        f"(SELECT DISTINCT IFF(d.IS_BUSINESS, 2, 1) AS SCENARIO, r.K FROM {billing.DUNNING} "
        "JOIN (SELECT 1 AS K UNION ALL SELECT 2 UNION ALL SELECT 3) r ON r.K <= d.LAST_RULE_K) x",
        {"DUNNING_CASE_RULE_ID": sid("DUNNING_RULE", "x.K"), "DUNNING_SCENARIO_ID": sid("DUNNING_SCENARIO", "x.SCENARIO")},
        label="dunning scenario -> the rules it contains"))
    # Each fixed service (broadband, TV, fixed voice) is at the customer's address, where its line's
    # equipment stands (products.py PLACE_PHYSICAL_RESOURCE_ASSOC), installed when the service order
    # that added it completed (a sign-up's or a plan change's: the line starts that day; a cessation's
    # items name the line it ends), or when the line started for lines older than the data.
    places = f"""(SELECT l.LINE_SEQ, l.CUST_N, l.START_DATE, l.END_DATE, so.DONE_TS
 FROM {W}.W_LINE l
 LEFT JOIN (SELECT i.LINE_SEQ, MIN(so.END_TS) AS DONE_TS FROM {W}.W_ORDER_ITEM i JOIN {W}.W_SERVICE_ORDER so ON so.ORDER_N = i.ORDER_N
            WHERE i.ACTION <> 'Remover' AND so.END_TS <= {END} GROUP BY 1) so ON so.LINE_SEQ = l.LINE_SEQ
 WHERE l.LINE_TYPE IN ('BROADBAND', 'TV', 'FIXED_VOICE') AND l.START_DATE <= {END}) l"""
    s.append(Link(
        "SERVICE_PLACE_DETAILS", places,
        {"SERVICE_PLACE_DETAILS_ID": sid("IL_REF", at(9, "l.LINE_SEQ")),
         "INSTALLED_TIMESTAMP": "COALESCE(l.DONE_TS, l.START_DATE::TIMESTAMP_NTZ)",
         "IS_LOCATED_AT": f"COALESCE(l.END_DATE > {END}, TRUE)", "TO_BE_LOCATED_AT": "FALSE",
         "SERVICE_ID": sid("CFS", "l.LINE_SEQ"), "PLACE_ID": sid("ADDRESS", "l.CUST_N")},
        label="fixed services -> the customer address where they are installed"))
    return s


def specs() -> list:
    return (geography() + calendars() + periods() + documents() + commitments() + interactions() + party_roles()
            + policies() + market() + marketing() + others())


def checks() -> str:
    """Storyline checks (they warn): every customer address on one street segment, one postcode per true
    CP7, one document per issued invoice, one inquiry per commercial-information contact, and no
    returned number still on a line."""
    def code_range(col: str, code: str) -> str:
        return f"{col} >= {W}.SYN_ID({CODES[code]}, 0) AND {col} < {W}.SYN_ID({CODES[code]} + 1, 0)"
    return f"""
INSERT INTO {W}.V_RESULT
WITH v AS (
  SELECT (SELECT COUNT(*) FROM SID_CORE.COMMON.STREET_SEGMENT_GEO_ADDRESS_RELATIONSHIP WHERE _SOURCE_SYSTEM = 'SNOWTELCO_SYNTH') AS ON_SEGMENT,
         (SELECT COUNT(DISTINCT GEOGRAPHIC_ADDRESS_ID) FROM SID_CORE.COMMON.STREET_SEGMENT_GEO_ADDRESS_RELATIONSHIP
          WHERE _SOURCE_SYSTEM = 'SNOWTELCO_SYNTH') AS ADDRESSES_ON,
         (SELECT COUNT(*) FROM {W}.W_ADDRESS) AS ADDRESSES,
         (SELECT COUNT(*) FROM SID_CORE.COMMON.GEOGRAPHIC_POST_CODE WHERE _SOURCE_SYSTEM = 'SNOWTELCO_SYNTH') AS POSTCODES,
         (SELECT COUNT(*) FROM (SELECT DISTINCT CP4, CP3 FROM {W}.W_ADDRESS)) AS TRUE_CP7,
         (SELECT COUNT(*) FROM SID_CORE.COMMON.DOCUMENT
          WHERE DOCUMENT_ID >= {W}.SYN_ID({CODES["IL_DOCUMENT"]}, {2 * E12}) AND DOCUMENT_ID < {W}.SYN_ID({CODES["IL_DOCUMENT"]}, {3 * E12})) AS BILL_DOCS,
         (SELECT COUNT(*) FROM {W}.W_BILL_DELIVERY) AS INVOICES,
         (SELECT COUNT(*) FROM SID_CORE.CUSTOMER.CUSTOMER_INQUIRY WHERE {code_range("CUSTOMER_INQUIRY_ID", "IL_REQUEST")}) AS INQUIRIES,
         (SELECT COUNT(*) FROM {W}.W_CONTACT WHERE REASON = 'Informações comerciais') AS INFO_CONTACTS,
         (SELECT COUNT(*) FROM SID_CORE.RESOURCE.NUMBER_RETIREMENT_REQUEST r
          JOIN SID_CORE.RESOURCE.NUMBER_PORTABILITY_REQUEST p ON p.NUMBER_PORTABILITY_REQUEST_ID = r.NUMBER_RETIREMENT_REQUEST_ID
          JOIN SID_CORE.RESOURCE.LOGICAL_RESOURCE n ON n.LOGICAL_RESOURCE_ID = p.RESOURCE_NUMBER_ID
          WHERE {code_range("r.NUMBER_RETIREMENT_REQUEST_ID", "IL_REQUEST")} AND n.IS_OPERATIONAL) AS RETURNED_IN_USE
)
SELECT 'STORY', 'Customer addresses on one street segment = ' || ADDRESSES_ON || ' of ' || ADDRESSES,
       IFF(ON_SEGMENT = ADDRESSES AND ADDRESSES_ON = ADDRESSES, 'OK', 'WARN'), 'every address on exactly one CTT segment',
       CURRENT_TIMESTAMP()::TIMESTAMP_NTZ FROM v
UNION ALL
SELECT 'STORY', 'Postcodes = ' || POSTCODES || ' (true CP7s ' || TRUE_CP7 || ')', IFF(POSTCODES = TRUE_CP7, 'OK', 'WARN'),
       'one postcode per true CP7 of the addresses', CURRENT_TIMESTAMP()::TIMESTAMP_NTZ FROM v
UNION ALL
SELECT 'STORY', 'Invoice documents = ' || BILL_DOCS || ' (issued ' || INVOICES || ')', IFF(BILL_DOCS = INVOICES, 'OK', 'WARN'),
       'one document per issued invoice', CURRENT_TIMESTAMP()::TIMESTAMP_NTZ FROM v
UNION ALL
SELECT 'STORY', 'Customer inquiries = ' || INQUIRIES || ' (contacts ' || INFO_CONTACTS || ')', IFF(INQUIRIES = INFO_CONTACTS, 'OK', 'WARN'),
       'one inquiry per commercial-information contact', CURRENT_TIMESTAMP()::TIMESTAMP_NTZ FROM v
UNION ALL
SELECT 'STORY', 'Returned numbers still operational = ' || RETURNED_IN_USE, IFF(RETURNED_IN_USE = 0, 'OK', 'WARN'),
       'a number returned to its range holder is on no line', CURRENT_TIMESTAMP()::TIMESTAMP_NTZ FROM v;
"""
