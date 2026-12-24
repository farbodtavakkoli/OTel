#!/usr/bin/env python3
"""Run every verified query of the semantic views and report what each returns.

Usage:
    python3 semantic/check_verified_queries.py [--connection <name>] [--database SID_ANALYTICS]

Reads the AI_VERIFIED_QUERIES of semantic/3*_sv_*.sql and runs each query against the
semantic views as built in Snowflake. `--database <name>` runs them against a clone of
SID_ANALYTICS instead (the queries name SID_ANALYTICS, which is swapped for it). A query
that fails or returns no rows is reported, and the exit status is 1 if any did.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time

import snowflake.connector

HERE = os.path.dirname(os.path.abspath(__file__))
VQ = re.compile(r"^\s*(vq_\w+)\s+AS\s+\(\s*\n\s*QUESTION\s+'((?:[^']|'')*)'.*?\n\s*SQL\s+'((?:[^']|'')*)'", re.M | re.S)


def verified_queries() -> list[tuple[str, str, str, str]]:
    """(view file, query name, question, SQL) for every verified query."""
    found = []
    for path in sorted(glob.glob(os.path.join(HERE, "3*_sv_*.sql"))):
        text = open(path, encoding="utf-8").read()
        for name, question, sql in VQ.findall(text):
            found.append((os.path.basename(path), name, question.replace("''", "'"), sql.replace("''", "'")))
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--connection", default=os.environ.get("SNOWFLAKE_DEFAULT_CONNECTION_NAME", "default"))
    ap.add_argument("--database", default="SID_ANALYTICS", help="analytics database to query, e.g. a clone of SID_ANALYTICS")
    ap.add_argument("--role", default="SID_ADMIN")
    ap.add_argument("--warehouse", default="SID_TRANSFORM_WH")
    args = ap.parse_args()
    queries = verified_queries()
    conn = snowflake.connector.connect(connection_name=args.connection)
    cur = conn.cursor()
    cur.execute(f"USE ROLE {args.role}")
    cur.execute(f"USE WAREHOUSE {args.warehouse}")
    bad = 0
    for view, name, question, sql in queries:
        sql = sql.replace("SID_ANALYTICS.", f"{args.database}.")
        started = time.time()
        try:
            cur.execute(sql)
            rows = cur.fetchall()
            status = "OK" if rows else "EMPTY"
            detail = f"{len(rows)} rows"
        except snowflake.connector.errors.ProgrammingError as exc:
            status, detail = "ERROR", str(exc.msg)[:200]
        bad += status != "OK"
        print(f"{status:<5} {view:<22} {name:<34} {detail:<12} {time.time() - started:5.1f}s  {question[:70]}")
    conn.close()
    print(f"{len(queries) - bad} of {len(queries)} verified queries returned rows ({args.database})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
