"""Usage: monthly usage per line for the whole window, daily usage for the last
90 days and the storyline weeks, every call/SMS/data session for the last 7 days
on the event sample, and inbound-roaming visitor traffic per site. Measures are
USAGE_CHARACTERISTIC_VALUE rows typed by USAGE_SPEC_CHARACTERISTIC."""
from __future__ import annotations

from sidload import Entity

from .catalog_links import usage_char_use
from .ids import W, sid, ucv

MONTH = f"""(SELECT u.*, l.LINE_SEQ, CASE u.LINE_TYPE WHEN 'MOBILE' THEN 1 WHEN 'BROADBAND' THEN 2 ELSE 3 END AS SPEC_N
 FROM {W}.W_USAGE_MONTH u JOIN {W}.W_LINE l ON l.LINE_N = u.LINE_N) u"""
DAY = f"""(SELECT d.*, l.LINE_SEQ, CASE d.LINE_TYPE WHEN 'MOBILE' THEN 4 WHEN 'BROADBAND' THEN 5 ELSE 6 END AS SPEC_N
 FROM {W}.W_USAGE_DAY d JOIN {W}.W_LINE l ON l.LINE_N = d.LINE_N) d"""
EVENT = f"""(SELECT e.*, c.CELL_NAME,
        CASE WHEN e.EVENT_TYPE LIKE 'VOZ%' THEN 7 WHEN e.EVENT_TYPE LIKE 'SMS%' THEN 8 ELSE 9 END AS SPEC_N
 FROM {W}.W_EVENT e LEFT JOIN {W}.W_CELL c ON c.CELL_N = e.CELL_N) e"""
ROAM = f"""(SELECT r.*, s.SITE_CODE, (r.SITE_N * 1000 + r.DAY_IDX) * 10 + r.K AS USAGE_N
 FROM {W}.W_INBOUND_ROAMING r JOIN {W}.W_SITE s ON s.SITE_N = r.SITE_N) r"""


def usage(leaf: str, src: str, code: str, n: str, when: str, spec: str, service: str | None, label: str) -> Entity:
    values = {"USAGE_DATE": f"({when})::TIMESTAMP_NTZ",
              "USAGE_STATUS": "3",   # 1 recebido, 2 valorizado, 3 faturado
              "USAGE_SPECIFICATION_ID": sid("USAGE_SPEC", spec)}
    if service:
        # the lines with usage are mobile, fixed broadband and fixed voice: network services (products.py)
        values.update(SERVICE_ID=service, NETWORK_SERVICE_ID=service, SERVICE_USAGE_SPEC_ID=sid("USAGE_SPEC", spec))
    return Entity(leaf, src, sid(code, n), values, label=label)


def chars(family: str, src: str, alias: str, n: str, when: str, measures: list[tuple[int, str]], label: str,
          spec: str) -> Entity:
    """One characteristic value per non-null measure (k, SQL expression), each a value of its usage
    specification's use of the characteristic (spec: SQL expression of the usage specification)."""
    return Entity(
        "USAGE_CHARACTERISTIC_VALUE", f"{src},\n{measure_rows(measures)}", ucv(family, "x.VALUE:k::INT", n),
        {"USAGE_ID": sid({"MONTH": "USAGE_MONTH", "DAY": "USAGE_DAY", "EVENT": "USAGE_EVENT", "ROAMING_IN": "USAGE_ROAMING_IN"}[family], n),
         "USAGE_SPEC_CHARACTERISTIC_ID": sid("USAGE_SPEC_CHAR", "x.VALUE:k::INT"),
         "CHARACTERISTIC_SPECIFICATION_ID": sid("USAGE_SPEC_CHAR", "x.VALUE:k::INT"),
         "USAGE_SPEC_CHAR_USE_ID": usage_char_use(spec, "x.VALUE:k::INT"),
         "VALUE": "x.VALUE:v::VARCHAR", "VALID_FOR_START_DATE_TIME": f"({when})::TIMESTAMP_NTZ"},
        where="x.VALUE:v IS NOT NULL", label=label)


def measure_rows(measures: list[tuple[int, str]]) -> str:
    """Unpivot measures into FLATTEN rows (VALUE:k, VALUE:v); OBJECT_CONSTRUCT drops NULL
    values, so a NULL measure yields an object without 'v' and is filtered out."""
    objs = ", ".join(f"OBJECT_CONSTRUCT('k', {k}, 'v', ({expr})::VARCHAR)" for k, expr in measures)
    return f"LATERAL FLATTEN(INPUT => ARRAY_CONSTRUCT_COMPACT({objs})) x"


def specs() -> list:
    s: list = []
    m_n, d_n = "u.LINE_SEQ * 100 + u.MONTH_IDX", "d.LINE_SEQ * 1000 + d.DAY_IDX"
    s.append(usage("SERVICE_USAGE", MONTH, "USAGE_MONTH", m_n, "u.MONTH_START", "u.SPEC_N", sid("CFS", "u.LINE_SEQ"),
                   "monthly usage per line"))
    s.append(chars("MONTH", MONTH, "u", m_n, "u.MONTH_START",
                   [(1, "ROUND(u.DATA_MB, 1)"), (2, "ROUND(u.VOICE_MIN, 1)"), (3, "u.SMS_COUNT"),
                    (4, "IFF(u.LINE_TYPE = 'MOBILE', ROUND(u.SHARE_5G, 3), NULL)"), (5, "u.ROAM_COUNTRY")],
                   "monthly usage measures", "u.SPEC_N"))
    s.append(usage("SERVICE_USAGE", DAY, "USAGE_DAY", d_n, "d.D", "d.SPEC_N", sid("CFS", "d.LINE_SEQ"),
                   "daily usage per line"))
    s.append(chars("DAY", DAY, "d", d_n, "d.D",
                   [(1, "ROUND(d.DATA_MB, 1)"), (2, "ROUND(d.VOICE_MIN, 1)"), (3, "d.SMS_COUNT"),
                    (5, "d.ROAM_COUNTRY"), (6, "IFF(d.HOURS_DOWN > 0, ROUND(d.HOURS_DOWN, 2), NULL)")],
                   "daily usage measures", "d.SPEC_N"))
    s.append(usage("SERVICE_USAGE", EVENT, "USAGE_EVENT", "e.EVENT_N", "e.START_TS", "e.SPEC_N", sid("CFS", "e.LINE_SEQ"),
                   "calls, SMS and data sessions (7-day sample)"))
    s.append(chars("EVENT", EVENT, "e", "e.EVENT_N", "e.START_TS",
                   [(13, "e.EVENT_TYPE"), (7, "COALESCE(e.DURATION_S, e.SESSION_S)"), (8, "e.OTHER_PARTY"),
                    (9, "e.DESTINATION_TYPE"), (10, "e.CELL_NAME"), (11, "e.RAT"), (12, "e.VOLUME_MB"), (5, "e.ROAM_COUNTRY")],
                   "event measures", "e.SPEC_N"))
    s.append(usage("USAGE", ROAM, "USAGE_ROAMING_IN", "r.USAGE_N", "r.D", "10", None, "inbound roaming per site and day"))
    s.append(chars("ROAMING_IN", ROAM, "r", "r.USAGE_N", "r.D",
                   [(14, "r.SITE_CODE"), (15, "r.COUNTRY_ISO2"), (16, "r.VISITORS"), (1, "r.DATA_MB"), (2, "r.VOICE_MIN")],
                   "inbound roaming measures", "10"))
    return s
