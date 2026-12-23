#!/usr/bin/env python3
"""Generate the SID-compliant data model for Snowflake from TM Forum's SID export (Enterprise Architect).

Usage:
    python3 generator/generate_sid.py [--source "Snowflake DLL.sql"] [--out build]
                                      [--core-db SID_CORE] [--analytics-db SID_ANALYTICS]

Inputs: the Enterprise Architect PostgreSQL DDL export, plus the reviewable
override files in overrides/ (names.csv, domains.csv, keep.csv).
Outputs: ordered SQL scripts in build/ and build/generation_report.json.
Exits non-zero if any self-check fails, so a broken build is never deployed.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sid.classify import DOMAINS, assign_domains  # noqa: E402
from sid.ea_parser import parse_ea_ddl  # noqa: E402
from sid.emit import HEADER, Emitter  # noqa: E402
from sid.naming import Namer, Segmenter, build_vocabulary, recover_camel_case  # noqa: E402
from sid.physical import build_physical_model, check_identifier  # noqa: E402
from sid.repair import build_logical_model  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_csv(name: str, key: str, value: str) -> dict[str, str]:
    path = os.path.join(ROOT, "overrides", name)
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return {row[key].strip(): row[value].strip() for row in csv.DictReader(fh) if row.get(key)}


def self_checks(ea, lm, pm) -> list[str]:
    errors = []
    tables = pm.tables
    names = Counter(t.name for t in tables.values())
    errors += [f"duplicate table name {n}" for n, c in names.items() if c > 1]
    for t in tables.values():
        if problem := check_identifier(t.name):
            errors.append(f"table {t.name}: {problem}")
        cols = Counter(c.name for c in t.columns)
        errors += [f"{t.name}.{n}: duplicate column" for n, c in cols.items() if c > 1]
        for c in t.columns:
            if problem := check_identifier(c.name.lstrip("_")):
                errors.append(f"{t.name}.{c.name}: {problem}")
        if not t.pk:
            errors.append(f"{t.name}: no primary key")
        for p in t.pk:
            if p not in cols:
                errors.append(f"{t.name}: PK column {p} missing")
            elif t.column(p).nullable:
                errors.append(f"{t.name}: PK column {p} nullable")
    fk_names = Counter(fk.name for fk in pm.foreign_keys)
    errors += [f"duplicate FK name {n}" for n, c in fk_names.items() if c > 1]
    for fk in pm.foreign_keys:
        child, parent = tables.get(fk.table), tables.get(fk.ref_table)
        if child is None or parent is None:
            errors.append(f"{fk.name}: dangling table")
            continue
        if fk.ref_columns != parent.pk:
            errors.append(f"{fk.name}: does not reference {parent.name} primary key")
        child_cols = {c.name: c for c in child.columns}
        for c, p in zip(fk.columns, fk.ref_columns):
            if c not in child_cols:
                errors.append(f"{fk.name}: child column {c} missing")
            elif child_cols[c].data_type != parent.column(p).data_type:
                errors.append(f"{fk.name}: type mismatch {c}")
        if len(fk.name) > 255:
            errors.append(f"{fk.name}: name too long")
    accounted = {t.ea_name for t in tables.values()} | {e["ea_name"] for e in pm.excluded}
    missing = {t.name for t in ea.tables} - accounted
    errors += [f"source table not accounted for: {n}" for n in sorted(missing)]
    if len(lm.foreign_keys) - sum(1 for f in lm.foreign_keys if f.dropped_reason) < len(pm.foreign_keys):
        errors.append("more physical FKs than live logical FKs")
    return errors


def build_model(source: str):
    """Parse the EA export and build the logical and physical SID models.

    Returns (ea, lm, domains, pm). Raises ValueError on unusable input. Shared
    with synthetic/ so data generation uses exactly the deployed physical model.
    """
    ea = parse_ea_ddl(source)
    if ea.unparsed:
        raise ValueError(f"{len(ea.unparsed)} statements could not be parsed, e.g. {ea.unparsed[0]}")
    lm = build_logical_model(ea, set(read_csv("keep.csv", "ea_name", "reason")))
    domain_overrides = read_csv("domains.csv", "ea_name", "domain")
    bad_domains = sorted(set(domain_overrides.values()) - set(DOMAINS))
    if bad_domains:
        raise ValueError(f"unknown domains in overrides/domains.csv: {bad_domains}")
    domains = assign_domains(lm, domain_overrides)

    source_names = {t.name for t in ea.tables}
    recovered = recover_camel_case(source_names, ea.foreign_keys)
    identifiers = list(recovered.values()) + [fk.name for fk in ea.foreign_keys] + \
        [c.name for t in ea.tables for c in t.columns] + list(source_names)
    prose = list(ea.table_comments.values()) + list(ea.column_comments.values())
    namer = Namer(Segmenter(build_vocabulary(identifiers, prose)), recovered)
    pm = build_physical_model(lm, domains, namer, read_csv("names.csv", "ea_name", "snowflake_name"))
    apply_nullable_overrides(pm)
    return ea, lm, domains, pm


def apply_nullable_overrides(pm) -> None:
    """Relax NOT NULL on association columns the EA export marks mandatory but the
    SID model defines as optional (overrides/nullable.csv: table, column, reason)."""
    path = os.path.join(ROOT, "overrides", "nullable.csv")
    if not os.path.exists(path):
        return
    by_name = {t.name: t for t in pm.tables.values()}
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            table = by_name.get(row["table"].strip())
            col = next((c for c in table.columns if c.name == row["column"].strip()), None) if table else None
            if col is None:
                raise ValueError(f"overrides/nullable.csv: unknown column {row['table']}.{row['column']}")
            if col.name in table.pk:
                raise ValueError(f"overrides/nullable.csv: {row['table']}.{row['column']} is a primary key column")
            col.nullable = True
            col.note = f"nullable override: {row['reason'].strip()}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=os.path.join(ROOT, "Snowflake DLL.sql"))
    ap.add_argument("--out", default=os.path.join(ROOT, "build"))
    ap.add_argument("--core-db", default="SID_CORE")
    ap.add_argument("--analytics-db", default="SID_ANALYTICS")
    args = ap.parse_args()

    try:
        ea, lm, domains, pm = build_model(args.source)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    source_names = {t.name for t in ea.tables}

    errors = self_checks(ea, lm, pm)

    os.makedirs(args.out, exist_ok=True)
    for stale in os.listdir(args.out):
        if stale.endswith(".sql"):
            os.remove(os.path.join(args.out, stale))
    files = Emitter(pm, args.core_db, args.analytics_db).files()
    for name, statements in files.items():
        with open(os.path.join(args.out, name), "w", encoding="utf-8") as fh:
            fh.write(HEADER + "\n".join(statements))

    tables = list(pm.tables.values())
    report = {
        "source": {"statements": ea.statement_count, "create_table": len(ea.tables),
                   "distinct_tables": len(source_names), "primary_keys": len(ea.primary_keys),
                   "foreign_keys": len(ea.foreign_keys), "table_comments": len(ea.table_comments),
                   "column_comments": len(ea.column_comments)},
        "target": {
            "tables": len(tables),
            "tables_by_schema": dict(sorted(Counter(t.schema for t in tables).items())),
            "tables_by_kind": dict(Counter(t.kind for t in tables)),
            "columns": sum(len(t.columns) for t in tables),
            "foreign_keys": len(pm.foreign_keys),
            "inheritance_foreign_keys": sum(fk.inheritance for fk in pm.foreign_keys),
            "hierarchy_roots_with_sequence_default": sum(t.is_root for t in tables),
            "views": len(tables),
            "tables_with_definition": sum(1 for t in tables if t.comment and not t.comment.startswith("SID ")),
            "columns_with_definition": sum(1 for t in tables for c in t.columns
                                           if c.comment and c.role != "audit"),
        },
        "domain_assignment_methods": dict(Counter(m for _, m in domains.values())),
        "tables_on_default_domain": sorted(f"{t.schema}.{t.name}" for t in tables if t.domain_method == "default"),
        "excluded": {"by_kind": dict(Counter(e["kind"] for e in pm.excluded)),
                     "by_reason": dict(Counter(e["reason"] for e in pm.excluded)),
                     "objects": pm.excluded},
        "repairs": {k: v for k, v in lm.log.items() if k != "dropped_fk_reasons"},
        "dropped_foreign_keys": dict(lm.log["dropped_fk_reasons"]),
        "column_renames": pm.renames,
        "files": {name: len(statements) for name, statements in files.items()},
        "self_check_errors": errors,
    }
    with open(os.path.join(args.out, "generation_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)

    t = report["target"]
    print(f"tables={t['tables']} columns={t['columns']} fks={t['foreign_keys']} views={t['views']} "
          f"excluded={len(pm.excluded)} self_check_errors={len(errors)}")
    print("by schema:", t["tables_by_schema"])
    for e in errors[:20]:
        print("  CHECK FAILED:", e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
