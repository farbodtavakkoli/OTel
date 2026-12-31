"""Type codes for synthetic SID IDs.

ID = code * 10^13 + local number (see SYN_ID in 02_world_00_base.sql). Every SID
table that shares a parent level (ROOT_ENTITY, ENTITY, PLACE, PARTY, PARTY_ROLE,
BUSINESS_INTERACTION, CHARACTERISTIC_VALUE, ...) gets distinct codes, so IDs
never collide across classes, and a rebuild reproduces the same IDs.
"""
from __future__ import annotations

W = "SID_RAW.SYNTH"   # world-model schema

CODES = {
    # catalog (10-49)
    "MARKET_SEGMENT": 10, "SALES_CHANNEL": 11, "PARTY_ROLE_SPEC": 12, "PRODUCT_SPEC": 13, "PRODUCT_SPEC_CHAR": 14,
    "OFFER_SPEC": 15, "OFFER_OPTION": 16, "OFFER_PRICE": 17, "USAGE_SPEC": 18, "USAGE_SPEC_CHAR": 19,
    "CFS_SPEC": 20, "RFS_SPEC": 21, "RESOURCE_SPEC": 22, "RESOURCE_SPEC_CHAR": 23, "BILL_CYCLE_SPEC": 24,
    "DUNNING_SCENARIO": 25, "TAX_DEFINITION": 26, "BANK": 27, "LANGUAGE": 28, "ORG_DECOMP_TYPE": 29,
    "AGREEMENT_SPEC": 30, "SHARED_PAYMENT_METHOD": 31, "SERVICE_PROVIDER": 32, "PROVIDER_PARTY": 33,
    "PROVIDER_NAME": 34, "KNOWN_PROBLEM": 35, "OFFER_RELATIONSHIP": 36, "CONTACT_MEDIUM_SPEC": 37, "BI_TYPE": 38,
    # parties (100-149)
    "PERSON": 100, "ORG": 101, "PERSON_NAME": 102, "ORG_NAME": 103, "PERSON_ID_DOC": 104,
    "CUSTOMER": 105, "EMAIL": 106, "PHONE": 107, "POSTAL": 108, "ADDRESS": 109, "SUB_ADDRESS": 110,
    "ADDRESS_ROLE": 111, "CREDIT_PROFILE": 112, "ORG_DECOMP": 113, "BANK_ACCOUNT": 114, "PAYMENT_METHOD": 115,
    "ORG_ID_DOC": 116, "CONTACT_ROLE": 117,
    # geography (150-159)
    "HOME_LOCATION": 150,
    # products, services, resources (200-249)
    "BILLING_ACCOUNT": 200, "OFFER_INSTANCE": 201, "PRODUCT": 202, "BUNDLE_PRODUCT": 203, "PRODUCT_CHAR": 204,
    "AGREEMENT": 205, "AGREEMENT_ITEM": 206, "AGREEMENT_ROLE": 207, "CFS": 208, "RFS": 209, "NUMBER": 210,
    "DEVICE": 211, "PORT_REQUEST": 212, "PRODUCT_PRICE": 213, "RESOURCE_CHAR": 214,
    # network (300-349)
    "SITE": 300, "SITE_LOCATION": 301, "CELL_EQUIPMENT": 302, "OLT_EQUIPMENT": 303, "SITE_RESOURCE_ASSOC": 304,
    "HOME_RESOURCE_ASSOC": 305,
    # billing (400-449)
    "BILL_CYCLE": 400, "BILL": 401, "CHARGE": 402, "PAYMENT": 403, "PAYMENT_ITEM": 404, "DUNNING_CASE": 405,
    "WRITE_OFF": 406, "TOPUP": 407, "TAX_CHARGE": 408,
    # usage (500-509); characteristic values use the families in UCV_BASE below
    "USAGE_MONTH": 500, "USAGE_DAY": 501, "USAGE_EVENT": 502, "USAGE_ROAMING_IN": 503,
    # assurance (600-649)
    "ALARM": 600, "SERVICE_PROBLEM": 601, "TICKET": 602, "CUSTOMER_PROBLEM": 603,
    # engagement (700-749)
    "INTERACTION": 700, "INTERACTION_MEANS": 701, "INTERACTION_ITEM": 702, "NOTIFICATION": 703,
    "NOTIFICATION_ROLE": 704, "REQUEST": 705, "REQUEST_ROLE": 706, "CAMPAIGN": 707, "CAMPAIGN_WAVE": 708,
    "WAVE_LIST": 709, "CAMPAIGN_CONTACT": 710, "CAMPAIGN_CONTACT_MEANS": 711, "SECURITY_INCIDENT": 712,
    "SECURITY_RELATED_PARTY": 713, "SECURITY_EVENT": 714, "TICKET_ROLE": 715, "CUSTOMER_PROBLEM_ROLE": 716,
    # campaign target and control groups, retention offers at a term's end (750-759)
    "CAMPAIGN_GROUP": 750, "RETENTION_OFFER": 751, "RETENTION_OFFER_MEANS": 752,
    # site power and energy (330-339)
    "POWER_SUPPLY": 330, "ENERGY_COST": 331, "METRIC_MEASURE_ENE": 332,
    # billing extras
    "DUNNING_NOTICE": 409, "PARTY_BILL": 410, "BILL_SPEC": 411, "BILL_FORMAT": 412, "BILL_MEDIA": 413, "RATE_SPEC": 414,
    "PM_SPEC": 415, "DUNNING_RULE": 416, "DUNNING_CASE_RULE": 417,
    # data quality (800-819): Phase 4's documented defects (02_world_93_data_quality.sql)
    "DQ_PERSON": 800, "DQ_PERSON_NAME": 801, "DQ_PHONE": 802,
    "DQ_BILL_PERSON": 803, "DQ_BILL_PERSON_NAME": 804, "DQ_BILL_ROLE": 805,
    "DQ_LEGACY_ID": 806, "DQ_LEGACY_ID_SPEC": 807, "DQ_ORPHAN_ACCOUNT": 808, "DQ_LEGACY_OFFER": 809,
    # --- extension areas ---------------------------------------------------------------
    # specifications and reference classes (850-879)
    "PRODUCT_ACTION_TYPE": 850, "ALLOWED_ACTION": 851, "WORK_SPEC": 852, "SKILL_CATALOG": 853, "SKILL_SPEC": 854,
    "SLA_SPEC": 855, "SLA_SPEC_PARAM": 856, "SLA_OBJECTIVE": 857, "SLA_CONSEQUENCE": 858,
    "METRIC_DEF": 859, "METRIC_DEF_MEASURE": 860, "METRIC_DEF_MEASURE_GROUP": 861, "METRIC_THRESHOLD_SET": 862,
    "METRIC_THRESHOLD_RULE": 863, "METRIC_DEF_EXPRESSION": 864, "PERF_INDICATOR_GROUP": 865, "PERF_SPEC": 866,
    "PRIVACY_PROFILE_TYPE": 867, "LOYALTY_PROGRAM_SPEC": 868, "LOYALTY_RULE": 869, "LOYALTY_ACTION": 870,
    "LOYALTY_EXEC_POINT": 871, "SETTLEMENT_SPEC": 872, "COMMISSION_SPEC": 873, "STOCK_ITEM": 874, "CALENDAR": 875,
    "GEO_AREA": 876,
    # partners, suppliers, staff (118-149)
    "EXT_ORG": 118, "EXT_ORG_NAME": 119, "PARTNER_ROLE": 120, "SUPPLIER_ROLE": 121, "VENDOR_ROLE": 122,
    "REGULATOR_ROLE": 123, "WF_ORG_ROLE": 124, "STAFF_PERSON": 125, "STAFF_PERSON_NAME": 126, "TECHNICIAN": 127,
    "WF_EMPLOYEE_ROLE": 128, "SALES_AGENT": 129, "SKILL": 130, "BP_ACCOUNT": 131, "SHOP_ADDRESS": 132,
    # orders, fulfilment, stock (220-249)
    "ORDER": 220, "OFFER_ORDER_ITEM": 221, "ORDER_ITEM": 222, "SERVICE_ORDER": 223, "SERVICE_ORDER_ITEM": 224,
    "WORK_ORDER": 225, "WORK_ORDER_ITEM": 226, "WORK": 227, "APPOINTMENT": 228, "CALENDAR_ENTRY": 229,
    "TEMPORAL_EXPR": 230, "WF_ASSIGNMENT": 231, "CART": 232, "CART_OFFER_ITEM": 233, "CART_ITEM": 234,
    "SHIPMENT": 235, "SHIPMENT_ITEM": 236, "TRACKING": 237, "CHECKPOINT": 238, "STOCK_LOCATION": 239,
    "STOCK_LEVEL": 240, "STOCK_REQUEST": 241, "CE_PARTICIPATION": 242,
    # network topology (306-349)
    "RACK": 306, "CHASSIS": 307, "SLOT": 308, "CARD": 309, "PORT": 310, "PHYS_LINK": 311, "RES_REL": 312,
    "IP_ADDR": 313, "RACK_PLACE_ASSOC": 314,
    # performance and service levels (604-629)
    "METRIC_MEASURE": 604, "METRIC_MEASURE_GROUP": 605, "METRIC_CROSSING": 606, "SLA": 607, "SLA_ITEM": 608,
    "PERFORMANCE": 609, "PERF_INDICATOR": 610, "PERF_NOTIFICATION": 611, "METRIC_MEASURE_OLT": 612,
    "METRIC_MEASURE_HOUR": 613,
    # consents and loyalty (717-749)
    "PRIVACY_AGREEMENT": 717, "PRIVACY_PROFILE": 718, "PRIVACY_CHAR_VALUE": 719, "LOYALTY_MEMBER": 720,
    "LOYALTY_ACCOUNT": 721, "LOYALTY_PRODUCT": 722, "LOYALTY_BALANCE": 723, "LOYALTY_EARN": 724, "LOYALTY_BURN": 725,
    # settlement and commissions (430-449)
    "PARTNER_AGREEMENT": 430, "SETTLEMENT": 431, "SETTLEMENT_RATE": 432, "PARTNER_PAYMENT": 433, "COMMISSION": 434,
}
# Usage characteristic values: one code per characteristic (base + characteristic number 1-19),
# so the local number is the usage record's own number and never overflows. RATED and
# WHOLESALE are the rated product usage of customers and of partners (rating module).
UCV_BASE = {"MONTH": 520, "DAY": 540, "EVENT": 560, "ROAMING_IN": 580, "RATED": 760, "WHOLESALE": 780}

assert len(set(CODES.values())) == len(CODES), "duplicate type codes"
_families = {b + k for b in UCV_BASE.values() for k in range(1, 20)}
assert not _families & set(CODES.values()), "usage characteristic codes overlap type codes"

def _blocks(*ranges: range) -> set[int]:
    return {c for r in ranges for c in r}


# Free code ranges reserved for the extension modules' own extra codes (see register()).
RESERVED = {
    "topology": range(315, 330), "performance": range(614, 640), "orders": range(243, 260),
    "fieldforce": range(133, 150), "loyalty": range(726, 750), "partners": range(435, 450),
    "fulfilment": range(260, 280), "rating": range(880, 900), "disputes": range(418, 430),
    "complaints": range(640, 650), "sales": range(450, 480), "digital": range(480, 500),
    "network_depth": range(350, 400), "care": range(650, 680), "policy": range(680, 700),
    "intent": range(820, 850), "plan": range(50, 60), "security": range(60, 80),
    # Data release V5: the tables an operator like SnowTelco holds that V4 left empty. Facts the
    # data already holds (39-43), new world facts (44-50) and what the semantic layer finds (95).
    "catalog_links": range(151, 176), "network_links": range(176, 186), "accounts_links": range(186, 196),
    "parties_links": _blocks(range(196, 200), range(215, 220)), "interactions_links": range(280, 295),
    "projects": _blocks(range(295, 300), range(39, 44)), "security_detail": _blocks(range(44, 50), range(1, 5)),
    "marketing_plans": range(80, 90), "wholesale": range(90, 98), "payments": _blocks(range(98, 100), range(333, 341)),
    "network_ops": _blocks(range(341, 350), range(5, 10)), "care_detail": range(504, 520),
    "writeback": range(753, 760),
}
# SYN_ID (02_world_00_base.sql) takes codes 1 to 899 only, which keeps every ID below 2^53: a
# code outside that gives NULL IDs.
assert all(1 <= min(r) and max(r) < 900 for r in RESERVED.values()), "a reserved range is outside SYN_ID's codes 1-899"
_reserved = [c for r in RESERVED.values() for c in r]
assert len(_reserved) == len(set(_reserved)), "two modules reserve the same code"
assert not set(_reserved) & (set(CODES.values()) | _families), "a reserved code is a base code or a usage family's"


def register(module: str, extra: dict[str, int]) -> None:
    """Add a module's own type codes, from its reserved range, checked against all others."""
    allowed = RESERVED[module]
    for name, code in extra.items():
        if CODES.get(name) == code:
            continue
        if name in CODES:
            raise ValueError(f"{module}: code name {name} already used ({CODES[name]})")
        if code not in allowed:
            raise ValueError(f"{module}: code {code} for {name} is outside its reserved range {allowed}")
        if code in CODES.values() or code in _families:
            raise ValueError(f"{module}: code {code} for {name} is already taken")
        CODES[name] = code


def sid(code: str, n: str) -> str:
    """SQL expression for a synthetic SID ID."""
    return f"{W}.SYN_ID({CODES[code]}, {n})"


def ucv(family: str, k: str, n: str) -> str:
    """ID of usage characteristic value k (SQL expression, 1-19) of usage record n."""
    return f"{W}.SYN_ID({UCV_BASE[family]} + {k}, {n})"


def ts(expr: str) -> str:
    return f"({expr})::TIMESTAMP_NTZ"


def q(text: str) -> str:
    """SQL string literal."""
    return "'" + text.replace("'", "''") + "'"
