"""Map the repaired logical model onto Snowflake physical objects."""
from __future__ import annotations

import re
from collections import defaultdict, deque
from dataclasses import dataclass, field

from .naming import RESERVED, Namer
from .repair import ABE, DERIVED, LogicalModel

AUDIT_COLUMNS = [
    ("_SOURCE_SYSTEM", "VARCHAR", None, "Source system that supplied the row"),
    ("_LOADED_AT", "TIMESTAMP_LTZ", "CURRENT_TIMESTAMP()", "When the row was loaded into Snowflake"),
    ("_LOAD_BATCH_ID", "VARCHAR", None, "Identifier of the load batch that wrote the row"),
]
_TYPES = {
    "integer": "NUMBER(38,0)", "bigint": "NUMBER(38,0)", "boolean": "BOOLEAN", "real": "FLOAT",
    "timestamp without time zone": "TIMESTAMP_NTZ", "money": "NUMBER(38,4)",
}
_IDENT = re.compile(r"^[A-Z_][A-Z0-9_]*$")


@dataclass
class PColumn:
    name: str
    data_type: str
    nullable: bool
    default: str | None
    comment: str | None
    role: str  # pk | reference | attribute | audit
    ea_name: str | None = None
    note: str | None = None


@dataclass
class PTable:
    key: str
    ea_name: str
    original_name: str
    kind: str
    schema: str
    name: str
    columns: list[PColumn]
    pk: list[str]
    comment: str | None
    abes: list[str]
    domain_method: str
    notes: list[str]
    parents: list[str] = field(default_factory=list)  # table keys (class inheritance)
    is_root: bool = False

    def column(self, name: str) -> PColumn:
        return next(c for c in self.columns if c.name == name)


@dataclass
class PForeignKey:
    name: str
    table: str  # table key
    columns: list[str]
    ref_table: str
    ref_columns: list[str]
    inheritance: bool
    ea_name: str
    synthesized: bool


@dataclass
class PhysicalModel:
    tables: dict[str, PTable]
    foreign_keys: list[PForeignKey]
    column_map: dict[tuple[str, str], list[str]]  # (table key, EA column) -> physical names
    renames: list[dict]
    excluded: list[dict]


def _safe(name: str, suffix: str) -> str:
    return f"{name}_{suffix}" if name in RESERVED else name


class _Builder:
    def __init__(self, lm: LogicalModel, domains, namer: Namer, name_overrides: dict[str, str]):
        self.lm, self.domains, self.namer, self.overrides = lm, domains, namer, name_overrides
        self.by_lower = {t.ea_name.lower(): t.ea_name for t in lm.tables.values()}
        self.renames: list[dict] = []

    def snake(self, ea_ident: str) -> str:
        if ea_ident in self.overrides:
            return self.overrides[ea_ident]
        return self.namer.snake(ea_ident)

    def entity_words(self, piece: str) -> str:
        """Name for a piece that may be an EA table name, e.g. 'Productofferingorderitem'."""
        table = self.by_lower.get(piece.lower())
        return self.snake(table) if table else self.snake(piece)

    def column_name(self, col_name: str, table_ea: str, is_ref: bool) -> str:
        if col_name in self.overrides:
            name = self.overrides[col_name]
            return name + "_ID" if is_ref and not name.endswith("_ID") else name
        base = col_name.lstrip("_")
        if col_name.lower() == table_ea.lstrip("/ ").lower() + "id" or (
                base.endswith("ID") and base[:-2].lower() in self.by_lower):
            return self.entity_words(base[:-2]) + "_ID"
        if base.endswith("ID") and "_" in base:  # related_ProductofferingorderitemID
            head, tail = base[:-2].split("_", 1)
            return self.snake(head) + "_" + self.entity_words(tail) + "_ID"
        name = self.snake(base)
        if is_ref and not name.endswith("_ID"):
            name += "_ID"
        return name

    def build(self) -> PhysicalModel:
        tables: dict[str, PTable] = {}
        excluded: list[dict] = []
        column_map: dict[tuple[str, str], list[str]] = {}
        used_names: dict[str, str] = {}
        live = [fk for fk in self.lm.foreign_keys if not fk.dropped_reason]
        ref_cols = defaultdict(set)
        for fk in live:
            ref_cols[fk.table].update(fk.columns)

        for key in sorted(self.lm.tables):
            lt = self.lm.tables[key]
            original = self.namer.recovered.get(lt.ea_name, lt.ea_name)
            if not lt.kept:
                excluded.append({"ea_name": lt.ea_name, "kind": lt.kind, "reason": lt.excluded_reason,
                                 "original_name": original,
                                 "abe_domain_members": len([1 for k, v in self.lm.abe_members.items()
                                                            if lt.ea_name in v]) if lt.kind == ABE else None})
                continue
            domain, method = self.domains[key]
            base = lt.ea_name.lstrip("/ ").strip()
            name = self.snake(base)
            if "#" in key:
                name = f"{name}_{self.snake(lt.variant_hint[0])}" if lt.variant_hint else f"{name}_{key.split('#')[1]}"
            name = _safe(name, "ENTITY")
            if name in used_names and lt.kind == DERIVED:
                name += "_DERIVED"
            stem, n = name, 2
            while name in used_names:
                name, n = f"{stem}_{n}", n + 1
            used_names[name] = key

            cols: list[PColumn] = []
            seen: dict[str, PColumn] = {}
            merged_class = any(n.startswith("merged ") for n in lt.notes)

            def add(col: PColumn, ea_col: str | None):
                existing = seen.get(col.name)
                if existing is not None and merged_class and existing.role == col.role == "reference":
                    # Same link declared in both definitions of a merged class: one column.
                    column_map.setdefault((key, ea_col), []).append(existing.name)
                    return
                if existing is not None:  # e.g. 'Problemid' attribute vs 'ProblemID' key
                    if col.role == "reference" and existing.role == "pk":
                        new_name = "RELATED_" + col.name  # self-reference to the same class
                    else:
                        k = 2
                        while f"{col.name}_{k}" in seen:
                            k += 1
                        new_name = f"{col.name}_{k}"
                    col.note = f"renamed from {col.name}: name taken by another column"
                    self.renames.append({"table": name, "column": new_name, "was": col.name,
                                         "ea_column": ea_col, "reason": "duplicate name"})
                    col.name = new_name
                seen[col.name] = col
                cols.append(col)
                if ea_col is not None:
                    column_map.setdefault((key, ea_col), []).append(col.name)

            # Key columns first: they win name clashes ('ProblemID' key vs 'Problemid' attribute).
            for c in sorted(lt.columns, key=lambda col: col.name not in lt.pk):
                comment = self.lm.column_comments.get((lt.ea_name, c.name)) or c.inline_comment
                is_pk = c.name in lt.pk
                is_ref = (c.name in ref_cols[key] or c.name[:1] == "_" or c.name[:1].islower()) and \
                    c.type.lower() in ("integer", "bigint")
                if is_pk and lt.kind == "CLASS":
                    role = "pk"
                else:
                    role = "reference" if is_ref or is_pk else "attribute"
                pname = self.column_name(c.name, lt.ea_name, is_ref or (is_pk and c.name.endswith("ID")))
                if role == "attribute":
                    pname = _safe(pname, "VALUE") if c.type.lower() != "boolean" else (
                        pname if pname not in RESERVED else "IS_" + pname)
                ctype = c.type.lower()
                nullable = not is_pk and c.nullable is not False
                default = c.default
                if default is not None and not re.fullmatch(r"-?\d+(\.\d+)?|true|false", default, re.I):
                    default = "'" + default.replace("'", "''") + "'"
                if c.name.lower() == "validfor" and ctype.startswith("varchar"):
                    base_c = comment or "The period for which the entity is valid."
                    add(PColumn("VALID_FOR_START_DATE_TIME", "TIMESTAMP_NTZ", True, None,
                                f"{base_c} (start of the TimePeriod)", "attribute", c.name), c.name)
                    add(PColumn("VALID_FOR_END_DATE_TIME", "TIMESTAMP_NTZ", True, None,
                                f"{base_c} (end of the TimePeriod)", "attribute", c.name), c.name)
                    continue
                if ctype == "money":
                    add(PColumn(pname, "NUMBER(38,4)", nullable, default, comment, role, c.name), c.name)
                    add(PColumn(f"{pname}_CURRENCY", "VARCHAR", True, None,
                                f"ISO 4217 currency code of {pname} (SID Money.units)", "attribute", c.name), c.name)
                    continue
                dtype = "VARCHAR" if ctype.startswith("varchar") else _TYPES[ctype]
                add(PColumn(pname, dtype, nullable, default, comment, role, c.name), c.name)
            for aname, atype, adefault, acomment in AUDIT_COLUMNS:
                add(PColumn(aname, atype, True, adefault, acomment, "audit"), None)

            pk = [column_map[(key, c)][0] for c in lt.pk]
            for p in pk:
                col = next(x for x in cols if x.name == p)
                col.nullable = False
            definition = (lt.comment or "").strip()
            abes = self.lm.abe_members.get(key, [])
            provenance = f"SID {'association' if lt.kind != 'CLASS' else 'class'}: {original}"
            if abes:
                provenance += " | ABE: " + ", ".join(a[:-3] for a in abes)
            comment = f"{definition}\n\n{provenance}" if definition else provenance
            tables[key] = PTable(key, lt.ea_name, original, lt.kind, domain, name, cols, pk, comment,
                                 abes, method, list(lt.notes))

        fks: list[PForeignKey] = []
        used_fk, seen_sig = set(), set()
        for fk in live:
            child, parent = tables[fk.table], tables[fk.ref_table]
            ccols = [column_map[(fk.table, c)][0] for c in fk.columns]
            sig = (fk.table, tuple(ccols), fk.ref_table)
            if sig in seen_sig:  # both definitions of a merged class declared it
                continue
            seen_sig.add(sig)
            pcols = parent.pk
            inherit = fk.columns == self.lm.tables[fk.table].pk and fk.table != fk.ref_table and child.kind == "CLASS"
            fname = f"FK_{child.name}__{ccols[0]}"
            if inherit or fname in used_fk:
                fname = f"FK_{child.name}__{ccols[0]}__{parent.name}"
            used_fk.add(fname)
            fks.append(PForeignKey(fname, fk.table, ccols, fk.ref_table, pcols, inherit, fk.ea_name, fk.synthesized))
            if inherit:
                child.parents.append(fk.ref_table)
        for t in tables.values():
            t.is_root = t.kind == "CLASS" and not t.parents
        return PhysicalModel(tables, fks, column_map, self.renames, excluded)


def build_physical_model(lm: LogicalModel, domains, namer: Namer, name_overrides: dict[str, str]) -> PhysicalModel:
    return _Builder(lm, domains, namer, name_overrides).build()


def ancestors(pm: PhysicalModel, key: str) -> list[str]:
    """Breadth-first ancestors along inheritance links, cycle-safe."""
    out, seen, queue = [], {key}, deque(pm.tables[key].parents)
    while queue:
        p = queue.popleft()
        if p in seen:
            continue
        seen.add(p)
        out.append(p)
        queue.extend(pm.tables[p].parents)
    return out


def check_identifier(name: str) -> str | None:
    if not _IDENT.match(name):
        return "not a plain upper-case identifier"
    if name in RESERVED:
        return "reserved keyword"
    return None
