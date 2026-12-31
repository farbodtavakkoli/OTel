"""Assign every kept table to one of the eight SID domain schemas."""
from __future__ import annotations

from collections import Counter, defaultdict

from .repair import LogicalModel

DOMAINS = ["COMMON", "ENGAGED_PARTY", "CUSTOMER", "PRODUCT", "SERVICE", "RESOURCE", "MARKET_SALES", "ENTERPRISE"]

# ABE name prefix -> domain, checked in order (names lower-cased, X_comp prefix removed).
_ABE_RULES = [
    ("CUSTOMER", ("customer", "xcustomer")),
    ("PRODUCT", ("product", "strategicproduct", "stockitem")),
    ("SERVICE", ("service", "tipservice")),
    ("RESOURCE", ("resource",)),
    ("MARKET_SALES", ("market", "sale", "competitor", "segmentation", "loyalty",
                      "listofelementsinpackagemarket", "shoppingcart")),
    ("ENGAGED_PARTY", ("party", "businesspartner", "appliedbusinesspartner", "community",
                       "currencyandtax", "digitalidentity", "permission")),
    ("ENTERPRISE", ("enterprise", "finance", "workforce", "goal", "maturitymodel")),
]
_KEYWORDS = [("CUSTOMER", "customer"), ("PRODUCT", "product"), ("SERVICE", "service"),
             ("RESOURCE", "resource"), ("MARKET_SALES", "market"), ("MARKET_SALES", "sales"),
             ("ENGAGED_PARTY", "party"), ("ENGAGED_PARTY", "partner"), ("ENTERPRISE", "enterprise")]
HUB_THRESHOLD = 25  # tables referenced this often (Rootentity, Partyrole...) don't vote


def abe_domain(abe: str, overrides: dict[str, str]) -> str:
    if abe in overrides:
        return overrides[abe]
    raw = abe[:-3]
    if raw.startswith("Y_"):
        return "ENTERPRISE"  # Y_capex, Y_opex, Y_revenue... finance packages
    name = raw.replace("X_comp_", "").replace("X_comp", "").lower()
    for domain, prefixes in _ABE_RULES:
        if name.startswith(prefixes):
            return domain
    return "COMMON"


def assign_domains(lm: LogicalModel, overrides: dict[str, str]) -> dict[str, tuple[str, str]]:
    """Returns table key -> (domain, method). overrides: EA name (table or ABE) -> domain."""
    kept = sorted(k for k, t in lm.tables.items() if t.kept)
    result: dict[str, tuple[str, str]] = {}

    for key in kept:
        ea = lm.tables[key].ea_name
        if ea in overrides:
            result[key] = (overrides[ea], "override")
            continue
        abes = lm.abe_members.get(key, [])
        if abes:
            votes = Counter(abe_domain(a, overrides) for a in abes)
            result[key] = (votes.most_common(1)[0][0], "abe")

    live = [fk for fk in lm.foreign_keys if not fk.dropped_reason]
    inbound = Counter(fk.ref_table for fk in live)
    hubs = {t for t, n in inbound.items() if n >= HUB_THRESHOLD}
    neighbours: dict[str, Counter] = defaultdict(Counter)
    parents: dict[str, set] = defaultdict(set)
    for fk in live:
        inherit = fk.columns == lm.tables[fk.table].pk and fk.table != fk.ref_table
        if inherit:
            parents[fk.table].add(fk.ref_table)
        weight = 3 if inherit else 1  # a subclass usually lives with its parent
        neighbours[fk.table][fk.ref_table] += weight
        neighbours[fk.ref_table][fk.table] += 1

    def can_vote(key: str, other: str) -> bool:
        if other not in result:
            return False
        if other not in hubs:
            return True
        # Hubs vote only for their own subclasses, and generic COMMON roots
        # (Rootentity, Entity...) never do: they parent every domain.
        return other in parents[key] and result[other][0] != "COMMON"

    while True:
        new = {}
        for key in kept:
            if key in result:
                continue
            votes: Counter = Counter()
            for other, weight in sorted(neighbours[key].items()):
                if can_vote(key, other):
                    votes[result[other][0]] += weight
            if votes:
                top = max(votes.values())
                new[key] = (min(d for d, v in votes.items() if v == top), "graph")
        if not new:
            break
        result.update(new)

    for key in kept:
        if key in result:
            continue
        name = lm.tables[key].ea_name.lower()
        for domain, word in _KEYWORDS:
            if word in name:
                result[key] = (domain, "keyword")
                break
        else:
            result[key] = ("COMMON", "default")
    return result
