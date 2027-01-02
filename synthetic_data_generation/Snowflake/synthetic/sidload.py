"""Render compact load specs into SID inserts.

A SID entity spans its whole class hierarchy (class-table inheritance): a
CUSTOMER is one row in ROOT_ENTITY, ENTITY, PARTY_ROLE and CUSTOMER, all with
the same ID. An `Entity` spec describes one logical entity per source row and
renders to a single INSERT ALL that writes every level, so a hierarchy can
never be left half-written. Column names are checked against the physical
model at render time, so a typo fails the build instead of the run.
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "generator"))

from generate_sid import build_model  # noqa: E402
from sid.physical import PTable, ancestors  # noqa: E402

SOURCE_SYSTEM = "SNOWTELCO_SYNTH"
AUDIT = {"_SOURCE_SYSTEM", "_LOADED_AT", "_LOAD_BATCH_ID"}


class SidModel:
    """Lookup helpers over the physical model the DDL was generated from."""

    def __init__(self, core_db: str = "SID_CORE"):
        _, _, _, self.pm = build_model(os.path.join(ROOT, "Snowflake DLL.sql"))
        self.core = core_db
        self.by_fq = {f"{t.schema}.{t.name}": t for t in self.pm.tables.values()}
        names: dict[str, list[PTable]] = {}
        for t in self.pm.tables.values():
            names.setdefault(t.name, []).append(t)
        self.by_name = names

    def table(self, name: str) -> PTable:
        if name in self.by_fq:
            return self.by_fq[name]
        found = self.by_name.get(name, [])
        if len(found) != 1:
            raise KeyError(f"SID class {name!r}: {'not found' if not found else 'ambiguous, qualify with schema'}")
        return found[0]

    def chain(self, name: str) -> list[PTable]:
        leaf = self.table(name)
        return [leaf] + [self.pm.tables[k] for k in ancestors(self.pm, leaf.key)]

    def fq(self, t: PTable) -> str:
        return f"{self.core}.{t.schema}.{t.name}"

    def columns(self, t: PTable) -> list[str]:
        return [c.name for c in t.columns if c.name not in AUDIT]


@dataclass
class Entity:
    """One SID entity per row of `source`, written to every level of its hierarchy."""
    leaf: str                     # SID class, e.g. "CUSTOMER" or "CUSTOMER.CUSTOMER"
    source: str                   # FROM clause body, e.g. "SID_RAW.SYNTH.W_CUSTOMER c"
    id: str                       # SQL expression for the shared ID
    values: dict[str, str] = field(default_factory=dict)  # column (or TABLE.COLUMN) -> SQL expression
    where: str | None = None
    label: str = ""


@dataclass
class Link:
    """Rows for a single table that has no class hierarchy (associations, link classes)."""
    table: str
    source: str
    values: dict[str, str]
    where: str | None = None
    label: str = ""


_LITERAL = re.compile(r"^'(?:[^']|'')*'$")


def _check_type(t: PTable, col: str, expr: str) -> None:
    """A bare string literal can only go into a text column (catches enum columns typed NUMBER)."""
    dtype = next(c.data_type for c in t.columns if c.name == col)
    if _LITERAL.match(expr.strip()) and not dtype.startswith("VARCHAR"):
        raise TypeError(f"{t.name}.{col} is {dtype}; got text literal {expr}")


def _resolve(model: SidModel, chain: list[PTable], key: str) -> tuple[PTable, str]:
    if "." in key:
        tname, col = key.rsplit(".", 1)
        matches = [t for t in chain if t.name == tname or f"{t.schema}.{t.name}" == tname]
        if not matches:
            raise KeyError(f"{key}: {tname} is not in the hierarchy {[t.name for t in chain]}")
        t = matches[0]
        if col not in model.columns(t):
            raise KeyError(f"{key}: no column {col} in {t.name}; has {model.columns(t)}")
        return t, col
    owners = [t for t in chain if key in model.columns(t) and key not in t.pk]
    if len(owners) != 1:
        where = [t.name for t in owners] or "none"
        raise KeyError(f"{key}: must match exactly one column in {[t.name for t in chain]} (matches: {where})")
    return owners[0], key


def render_entity(model: SidModel, spec: Entity) -> str:
    chain = model.chain(spec.leaf)
    per_table: dict[str, list[tuple[str, str]]] = {t.key: [] for t in chain}
    select = [f"{spec.id} AS SID_ID"]
    for i, (key, expr) in enumerate(spec.values.items()):
        t, col = _resolve(model, chain, key)
        if col in t.pk:
            raise KeyError(f"{key}: primary keys are set from `id`, not from values")
        _check_type(t, col, expr)
        select.append(f"{expr} AS V{i}")
        per_table[t.key].append((col, f"V{i}"))
    intos = []
    for t in reversed(chain):  # root first, for readability
        if len(t.pk) != 1:
            raise ValueError(f"{t.name}: entity loads need a single-column primary key")
        cols = [t.pk[0]] + [c for c, _ in per_table[t.key]] + ["_SOURCE_SYSTEM", "_LOAD_BATCH_ID"]
        vals = ["SID_ID"] + [a for _, a in per_table[t.key]] + [f"'{SOURCE_SYSTEM}'", "'<% batch %>'"]
        intos.append(f"  INTO {model.fq(t)} ({', '.join(cols)})\n    VALUES ({', '.join(vals)})")
    where = f"\nWHERE {spec.where}" if spec.where else ""
    return (f"-- {spec.label or spec.leaf}: {' -> '.join(t.name for t in chain)}\n"
            "INSERT ALL\n" + "\n".join(intos) +
            "\nSELECT " + ",\n       ".join(select) + f"\nFROM {spec.source}{where};\n")


def render_link(model: SidModel, spec: Link) -> str:
    t = model.table(spec.table)
    parents = ancestors(model.pm, t.key)
    if parents:  # a Link writes one table: the levels above would be left without the row
        raise TypeError(f"{t.name} inherits from {[model.pm.tables[k].name for k in parents]}: load it with Entity")
    valid = set(model.columns(t))
    bad = [c for c in spec.values if c not in valid]
    if bad:
        raise KeyError(f"{t.name}: unknown columns {bad}; has {sorted(valid)}")
    for col, expr in spec.values.items():
        _check_type(t, col, expr)
    missing_pk = [c for c in t.pk if c not in spec.values]
    if missing_pk:
        raise KeyError(f"{t.name}: primary key columns {missing_pk} need values")
    cols = list(spec.values) + ["_SOURCE_SYSTEM", "_LOAD_BATCH_ID"]
    exprs = list(spec.values.values()) + [f"'{SOURCE_SYSTEM}'", "'<% batch %>'"]
    where = f"\nWHERE {spec.where}" if spec.where else ""
    return (f"-- {spec.label or t.name}\n"
            f"INSERT INTO {model.fq(t)} ({', '.join(cols)})\n"
            "SELECT " + ",\n       ".join(exprs) + f"\nFROM {spec.source}{where};\n")


def render(model: SidModel, spec) -> str:
    return render_entity(model, spec) if isinstance(spec, Entity) else render_link(model, spec)


def targets(model: SidModel, spec) -> list[str]:
    """Fully qualified tables a spec writes to (for cleanup and validation)."""
    tables = model.chain(spec.leaf) if isinstance(spec, Entity) else [model.table(spec.table)]
    return [model.fq(t) for t in tables]
