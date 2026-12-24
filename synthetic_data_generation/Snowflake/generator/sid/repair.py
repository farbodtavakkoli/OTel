"""Repair the EA export into a clean logical SID model.

Every decision (merge, split, exclusion, dropped FK, repair) is recorded so the
generation report can account for each source object.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .ea_parser import Column, EAModel

CLASS = "CLASS"
ASSOCIATION = "ASSOCIATION"
DERIVED = "DERIVED_ASSOCIATION"
ABE = "ABE"
NOISE = "NOISE"
EMPTY = "EMPTY_CLASS"
KEPT_KINDS = (CLASS, ASSOCIATION, DERIVED)


@dataclass
class LTable:
    key: str  # unique logical key: EA name, or EA name + '#n' for split variants
    ea_name: str
    columns: list[Column]
    pk: list[str]
    kind: str
    comment: str | None
    excluded_reason: str | None = None
    variant_hint: list[str] = field(default_factory=list)  # tables that distinguish a split variant
    notes: list[str] = field(default_factory=list)

    @property
    def kept(self) -> bool:
        return self.kind in KEPT_KINDS


@dataclass
class LForeignKey:
    table: str  # LTable.key
    columns: list[str]
    ref_table: str | None
    ref_columns: list[str]
    ea_name: str
    dropped_reason: str | None = None
    synthesized: bool = False


@dataclass
class LogicalModel:
    tables: dict[str, LTable]
    foreign_keys: list[LForeignKey]
    abe_members: dict[str, list[str]]  # table key -> ABE EA names
    column_comments: dict[tuple[str, str], str]
    log: dict[str, list] = field(default_factory=lambda: defaultdict(list))


_NOISE_RULES = [
    (lambda n: n.startswith("$diagram"), "EA diagram link"),
    (lambda n: ":" in n, "UML instance specification (object : Class)"),
    (lambda n: re.search(r"\(e?x?ample\)|example", n, re.I), "example from a SID figure"),
    (lambda n: n.startswith(("Figure", "Illustration")) or n.endswith("_collaboration") or ".png" in n,
     "SID figure or collaboration artifact"),
    (lambda n: "." in n, "sample instance or versioned example"),
    (lambda n: n[:1] in "[{" or n[:1].isdigit(), "numeric or bracketed diagram id"),
    (lambda n: re.fullmatch(r"[A-Z][a-z]{0,2}\d+", n), "code-named diagram object"),
]


def _union_columns(defs: list[list[Column]]) -> tuple[list[Column], list[str]]:
    seen: dict[str, Column] = {}
    notes = []
    for cols in defs:
        for col in cols:
            if col.name not in seen:
                seen[col.name] = col
            elif seen[col.name].type.lower() != col.type.lower():
                notes.append(f"column {col.name}: kept type {seen[col.name].type}, ignored {col.type}")
    return list(seen.values()), notes


def build_logical_model(ea: EAModel, keep_names: set[str]) -> LogicalModel:
    """keep_names: EA names listed in overrides, never treated as noise by name."""
    pk_by_table: dict[str, list[str]] = {}
    for pk in ea.primary_keys:
        pk_by_table.setdefault(pk.table, pk.columns)

    defs: dict[str, list] = defaultdict(list)
    for tdef in ea.tables:
        defs[tdef.name].append(tdef)

    tables: dict[str, LTable] = {}
    split_variants: dict[str, list[str]] = {}
    log: dict[str, list] = defaultdict(list)
    for name, tdefs in defs.items():
        comment = ea.table_comments.get(name)
        distinct = []
        for t in tdefs:
            sig = tuple(sorted(c.name for c in t.columns))
            if sig not in [d[0] for d in distinct]:
                distinct.append((sig, t))
        if len(tdefs) > 1 and len(distinct) == 1:
            log["deduplicated_identical"].append(name)
        if len(distinct) > 1 and name in pk_by_table:
            cols, notes = _union_columns([t.columns for t in tdefs])
            tables[name] = LTable(name, name, cols, pk_by_table[name], CLASS, comment,
                                  notes=["merged {} definitions of this class".format(len(distinct))] + notes)
            log["merged_class_definitions"].append(name)
        elif len(distinct) > 1:
            keys = []
            for i, (_, t) in enumerate(distinct, 1):
                key = f"{name}#{i}"
                tables[key] = LTable(key, name, list(t.columns), [], ASSOCIATION, comment,
                                     notes=[f"split from conflicting definition {i} of {len(distinct)}"])
                keys.append(key)
            split_variants[name] = keys
            log["split_association_definitions"].append(name)
        else:
            t = distinct[0][1]
            kind = CLASS if name in pk_by_table else ASSOCIATION
            tables[name] = LTable(name, name, list(t.columns), pk_by_table.get(name, []), kind, comment)

    # ---- foreign keys: assign to variants, then drop invalid ones ----------
    fks: list[LForeignKey] = []
    for fk in ea.foreign_keys:
        targets = split_variants.get(fk.table)
        if targets:
            homes = [k for k in targets if set(fk.columns) <= {c.name for c in tables[k].columns}]
            if not homes:
                fks.append(LForeignKey(fk.table, fk.columns, fk.ref_table, fk.ref_columns, fk.name,
                                       "child column missing from every definition"))
            for k in homes:
                fks.append(LForeignKey(k, fk.columns, fk.ref_table, fk.ref_columns, fk.name))
        else:
            fks.append(LForeignKey(fk.table, fk.columns, fk.ref_table, fk.ref_columns, fk.name))

    # ABE membership comes from the ABE package tables' FKs, before ABEs are excluded.
    abe_members: dict[str, list[str]] = defaultdict(list)
    for fk in fks:
        if fk.table.endswith("Abe") and fk.ref_table and not fk.ref_table.endswith("Abe"):
            if fk.table not in abe_members[fk.ref_table]:
                abe_members[fk.ref_table].append(fk.table)

    # ---- exclusions by name -------------------------------------------------
    for t in tables.values():
        if t.ea_name.endswith("Abe"):
            t.kind, t.excluded_reason = ABE, "SID ABE package, kept as metadata only"
        elif t.ea_name not in keep_names:
            for rule, reason in _NOISE_RULES:
                if rule(t.ea_name):
                    t.kind, t.excluded_reason = NOISE, reason
                    break
        if t.kept and t.ea_name.startswith("/"):
            t.kind = DERIVED
            t.notes.append("UML derived association; populate from the associations it is derived from")

    seen_fk = set()
    for fk in fks:
        if fk.dropped_reason:
            continue
        child = tables.get(fk.table)
        if fk.ref_table is None:
            fk.dropped_reason = "empty REFERENCES () in source"
        elif fk.ref_table not in tables:
            fk.dropped_reason = "references unknown table"
        elif not child.kept:
            fk.dropped_reason = f"child table excluded ({child.kind})"
        elif not tables[fk.ref_table].kept:
            fk.dropped_reason = f"references excluded table ({tables[fk.ref_table].kind})"
        elif fk.table == fk.ref_table and fk.columns == child.pk:
            fk.dropped_reason = "FK from a primary key to itself"
        elif not set(fk.columns) <= {c.name for c in child.columns}:
            fk.dropped_reason = "child column missing"
        elif fk.ref_columns != tables[fk.ref_table].pk:
            fk.dropped_reason = "does not reference the parent's primary key"
        else:
            sig = (fk.table, tuple(fk.columns), fk.ref_table)
            if sig in seen_fk:
                fk.dropped_reason = "duplicate of another FK"
            seen_fk.add(sig)

    # ---- empty isolated classes ----------------------------------------------
    live = [fk for fk in fks if not fk.dropped_reason]
    touched = {fk.table for fk in live} | {fk.ref_table for fk in live}
    for t in tables.values():
        attrs = [c for c in t.columns if c.name not in t.pk]
        if t.kept and t.kind == CLASS and not attrs and t.key not in touched and t.key not in abe_members:
            t.kind, t.excluded_reason = EMPTY, "no attributes, no relationships and no ABE membership"

    # ---- associations: repair self-associations and add composite keys -------
    by_child = defaultdict(list)
    for fk in fks:
        if not fk.dropped_reason:
            by_child[fk.table].append(fk)
    for t in tables.values():
        if t.kind not in (ASSOCIATION, DERIVED):
            continue
        child_fks = by_child[t.key]
        if len(t.columns) == 1 and len(child_fks) == 1:
            src = t.columns[0]
            related = Column("related_" + src.name, src.type, False, None,
                             "Other end of the self-association (missing from the source export)")
            t.columns.append(related)
            fk0 = child_fks[0]
            new_fk = LForeignKey(t.key, [related.name], fk0.ref_table, fk0.ref_columns, fk0.ea_name, synthesized=True)
            fks.append(new_fk)
            child_fks.append(new_fk)
            t.notes.append("repaired self-association: added the missing second end")
            log["repaired_self_associations"].append(t.key)
        fk_cols = [c.name for c in t.columns if any(c.name in fk.columns for fk in child_fks)]
        t.pk = fk_cols or [c.name for c in t.columns]
        log["composite_keys_added"].append(t.key)

    # ---- naming hints for split variants: the tables only that variant references
    for name, keys in split_variants.items():
        refs = {k: [fk.ref_table for fk in fks if fk.table == k and not fk.dropped_reason] for k in keys}
        for k in keys:
            others = set().union(*(set(refs[o]) for o in keys if o != k)) if len(keys) > 1 else set()
            hint = [r for r in dict.fromkeys(refs[k]) if r not in others]
            tables[k].variant_hint = hint or [c.name for c in tables[k].columns][:1]

    log["dropped_fk_reasons"] = sorted(Counter(fk.dropped_reason for fk in fks if fk.dropped_reason).items())
    return LogicalModel(tables, fks, dict(abe_members), ea.column_comments, log)
