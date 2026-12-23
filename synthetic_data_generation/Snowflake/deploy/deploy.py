#!/usr/bin/env python3
"""Deploy the SID-compliant data platform to Snowflake, phase by phase.

Usage:
    python3 deploy/deploy.py --connection <name> [--phases all|setup|core|analytics|<phase,...>]
                             [--files <glob,...>] [--var NAME=VALUE ...] [--workers 8] [--dry-run]
                             [--continue-on-error]

Phases (in order):
    account     setup/01_account_objects.sql   roles, warehouses, resource monitor
    platform    setup/02_databases.sql         databases, schemas, access roles, catalog, tags
    tables      build/10_core_tables_*.sql     SID_CORE tables (parallel)
    keys        build/20_core_foreign_keys.sql RELY foreign keys (parallel, grouped per table)
    tags        build/30_core_tags.sql         governance tags (parallel)
    catalog     build/40_meta_catalog.sql      SID_CORE.META catalog rows
    views       build/50_analytics_views_*.sql SID_ANALYTICS flattened views (parallel)
    governance  setup/03_governance.sql        personal-data tag and masking policies (not set on the
                                               tag, so masking stays off), data metric functions,
                                               classification
    semantic    semantic/*.sql                 SID_ANALYTICS.SEMANTIC dimensions, facts, semantic
                                               views and checks; rerun after every data load

--files keeps only the files of the chosen phases that match one of its patterns, relative to
the folder that holds deploy/ (e.g. --phases semantic --files 'semantic/2l_*.sql,semantic/90_checks.sql').
--var sets a template variable, <% NAME %> in the SQL, to a value of letters, digits, dots,
underscores and hyphens. A variable left unset fails the phase.

Re-runnable: tables use IF NOT EXISTS, views OR REPLACE, the catalog is reloaded,
and foreign keys that already exist are skipped. Every statement is logged to
deploy/logs/<timestamp>.jsonl. Exits non-zero if any statement failed.
The connection comes from ~/.snowflake/connections.toml (same names as the
Snowflake CLI); its user must be able to use USERADMIN, SYSADMIN and ACCOUNTADMIN
for the 'account' and 'governance' phases.
"""
from __future__ import annotations

import argparse
import fnmatch
import glob
import io
import json
import os
import random
import re
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import snowflake.connector
from snowflake.connector.errors import DatabaseError, ProgrammingError
from snowflake.connector.util_text import split_statements

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADMIN_ROLE, ADMIN_WH = "SID_ADMIN", "SID_ADMIN_WH"


@dataclass
class Phase:
    name: str
    files: list[str]
    parallel: bool
    role: str | None  # None: the script switches roles itself
    tolerate: tuple[str, ...] = ()
    warehouse: str = ADMIN_WH
    check_results: bool = False  # a statement returning 'CHECK FAILED...' counts as an error


PHASES = [
    Phase("account", ["setup/01_account_objects.sql"], False, None),
    Phase("platform", ["setup/02_databases.sql"], False, ADMIN_ROLE),
    Phase("tables", ["build/10_core_tables_*.sql"], True, ADMIN_ROLE),
    Phase("keys", ["build/20_core_foreign_keys.sql"], True, ADMIN_ROLE, ("already exists",)),
    Phase("tags", ["build/30_core_tags.sql"], True, ADMIN_ROLE),
    Phase("catalog", ["build/40_meta_catalog.sql"], False, ADMIN_ROLE),
    Phase("views", ["build/50_analytics_views_*.sql"], True, ADMIN_ROLE),
    # Both switch roles themselves: SID_ADMIN owns the tag, policies and DMFs, ACCOUNTADMIN grants and attaches.
    Phase("governance", ["setup/03_governance.sql"], False, None, check_results=True),
    # The facts are rebuilt from SID_CORE, so this phase also runs on its own after a data load.
    Phase("semantic", ["semantic/*.sql"], False, ADMIN_ROLE, warehouse="SID_TRANSFORM_WH", check_results=True),
]
GROUPS = {"all": [p.name for p in PHASES], "setup": ["account", "platform"],
          "core": ["tables", "keys", "tags", "catalog"], "analytics": ["views", "semantic"]}
RETRYABLE = ("modified concurrently", "was locked", "timed out", "Connection aborted", "502", "503")
_TARGET = re.compile(r"^\s*(?:ALTER\s+TABLE|CREATE\s+(?:OR\s+REPLACE\s+)?(?:TABLE|VIEW)(?:\s+IF\s+NOT\s+EXISTS)?)\s+([\w.$]+)",
                     re.I)


@dataclass
class Statement:
    file: str
    index: int
    sql: str

    @property
    def target(self) -> str:
        m = _TARGET.match(self.sql)
        return m.group(1).upper() if m else f"{self.file}#{self.index}"

    @property
    def summary(self) -> str:
        return " ".join(self.sql.split())[:140]


def load_statements(phase: Phase, variables: dict[str, str], only: list[str] | None = None) -> list[Statement]:
    statements = []
    for pattern in phase.files:
        paths = sorted(glob.glob(os.path.join(ROOT, pattern)))
        if not paths:
            raise SystemExit(f"no files match {pattern}; run generator/generate_sid.py first")
        for path in paths:
            rel = os.path.relpath(path, ROOT)
            if only and not any(fnmatch.fnmatch(rel, p) for p in only):
                continue
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
            for key, value in variables.items():
                text = text.replace(f"<% {key} %>", value)
            if "<%" in text:
                raise SystemExit(f"{path}: unresolved template variable")
            for i, (sql, _) in enumerate(split_statements(io.StringIO(text), remove_comments=True)):
                if sql.strip().rstrip(";").strip():
                    statements.append(Statement(rel, i, sql))
    return statements


class Deployer:
    def __init__(self, connection_name: str, workers: int, log_path: str):
        self.connection_name, self.workers = connection_name, workers
        self.local = threading.local()
        self.connections: list = []
        self.lock = threading.Lock()
        self.log = open(log_path, "a", encoding="utf-8")

    def connect(self):
        conn = snowflake.connector.connect(connection_name=self.connection_name,
                                           session_parameters={"QUERY_TAG": "sid_deploy"})
        with self.lock:
            self.connections.append(conn)
        return conn

    def worker_connection(self, phase: Phase):
        conn = getattr(self.local, "conn", None)
        if conn is None:
            conn = self.local.conn = self.connect()
            self.local.context = None
        if phase.role and self.local.context != phase.name:
            cur = conn.cursor()
            cur.execute(f"USE ROLE {phase.role}")
            cur.execute(f"USE WAREHOUSE {phase.warehouse}")
            cur.execute(f"ALTER SESSION SET QUERY_TAG = 'sid_deploy:{phase.name}'")
            self.local.context = phase.name
        return conn

    def record(self, **entry):
        with self.lock:
            self.log.write(json.dumps(entry, default=str) + "\n")
            self.log.flush()

    def run_one(self, phase: Phase, conn, stmt: Statement) -> dict:
        attempts = 6
        for attempt in range(1, attempts + 1):
            started = time.time()
            try:
                cur = conn.cursor()
                cur.execute(stmt.sql)
                result = {"status": "ok", "query_id": cur.sfqid}
                if phase.check_results:
                    row = cur.fetchone() if cur.description else None
                    if row and isinstance(row[0], str) and row[0].startswith("CHECK FAILED"):
                        result = {"status": "error", "error": row[0], "query_id": cur.sfqid}
                break
            except (ProgrammingError, DatabaseError) as exc:  # DatabaseError covers IntegrityError (e.g. NOT NULL)
                message = str(exc.msg or exc)
                if any(t in message for t in phase.tolerate):
                    result = {"status": "skipped", "error": message}
                    break
                if attempt < attempts and any(r in message for r in RETRYABLE):
                    # hub tables such as PARTY_ROLE receive many FKs at once
                    time.sleep(1.5 * attempt + random.random())
                    continue
                result = {"status": "error", "error": message, "errno": exc.errno, "sqlstate": exc.sqlstate,
                          "query_id": exc.sfqid}
                break
        result.update(phase=phase.name, file=stmt.file, index=stmt.index, sql=stmt.summary,
                      seconds=round(time.time() - started, 3), attempts=attempt)
        self.record(**result)
        return result

    def run_group(self, phase: Phase, group: list[Statement]) -> list[dict]:
        conn = self.worker_connection(phase)
        return [self.run_one(phase, conn, s) for s in group]

    def run_phase(self, phase: Phase, statements: list[Statement]) -> list[dict]:
        if not phase.parallel:
            conn = self.connect()
            try:
                cur = conn.cursor()
                if phase.role:
                    cur.execute(f"USE ROLE {phase.role}")
                    cur.execute(f"USE WAREHOUSE {phase.warehouse}")
                cur.execute(f"ALTER SESSION SET QUERY_TAG = 'sid_deploy:{phase.name}'")
                return [self.run_one(phase, conn, s) for s in statements]
            finally:
                conn.close()
        groups: dict[str, list[Statement]] = defaultdict(list)
        for s in statements:  # one worker per target table: no concurrent ALTERs on the same object
            groups[s.target].append(s)
        results: list[dict] = []
        done, total = 0, len(statements)
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = [pool.submit(self.run_group, phase, g) for g in groups.values()]
            for future in as_completed(futures):
                batch = future.result()
                results.extend(batch)
                done += len(batch)
                if done % 500 < len(batch) or done == total:
                    errors = sum(r["status"] == "error" for r in results)
                    print(f"    {phase.name}: {done}/{total} statements, {errors} errors", flush=True)
        return results

    def close(self):
        for conn in self.connections:
            try:
                conn.close()
            except Exception:  # noqa: BLE001 - best effort on shutdown
                pass
        self.log.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--connection", default=os.environ.get("SNOWFLAKE_DEFAULT_CONNECTION_NAME", "default"))
    ap.add_argument("--phases", default="all", help="all, setup, core, analytics or a comma list of phase names")
    ap.add_argument("--files", help="comma list of file patterns (relative to the folder that holds deploy/) to keep in those phases")
    ap.add_argument("--var", action="append", default=[], metavar="NAME=VALUE", help="template variable <%% NAME %%> (repeatable)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="parse and count statements without connecting")
    ap.add_argument("--continue-on-error", action="store_true", help="run later phases even if a phase failed")
    args = ap.parse_args()

    wanted = []
    for item in args.phases.split(","):
        wanted += GROUPS.get(item.strip(), [item.strip()])
    unknown = set(wanted) - {p.name for p in PHASES}
    if unknown:
        raise SystemExit(f"unknown phases: {sorted(unknown)}")
    phases = [p for p in PHASES if p.name in wanted]
    only = [p.strip() for p in args.files.split(",") if p.strip()] if args.files else None
    if only:
        for pattern in only:
            if not glob.glob(os.path.join(ROOT, pattern)):
                raise SystemExit(f"--files: no file matches {pattern}")

    deployer = None
    variables = {"deploy_user": '"DRY_RUN"'}
    for item in args.var:
        name, _, value = item.partition("=")
        # the value goes into SQL as it is, so it may only be an identifier-like word
        if not re.fullmatch(r"[a-z_][a-z0-9_]*", name) or not re.fullmatch(r"[A-Za-z0-9_.-]+", value) or name == "deploy_user":
            raise SystemExit(f"--var {item}: expected NAME=VALUE, the value made of letters, digits, dots, underscores and hyphens")
        variables[name] = value
    if not args.dry_run:
        os.makedirs(os.path.join(ROOT, "deploy", "logs"), exist_ok=True)
        log_path = os.path.join(ROOT, "deploy", "logs", time.strftime("deploy_%Y%m%d_%H%M%S.jsonl"))
        deployer = Deployer(args.connection, args.workers, log_path)
        probe = deployer.connect().cursor()
        user = probe.execute("SELECT CURRENT_USER()").fetchone()[0]
        variables["deploy_user"] = '"' + user.replace('"', '""') + '"'
        print(f"connected as {user} via '{args.connection}'; log: {os.path.relpath(log_path, ROOT)}")

    failed = False
    try:
        for phase in phases:
            statements = load_statements(phase, variables, only)
            if only and not statements:
                continue
            print(f"[{phase.name}] {len(statements)} statements from {', '.join(only or phase.files)}", flush=True)
            if args.dry_run:
                continue
            started = time.time()
            results = deployer.run_phase(phase, statements)
            counts = defaultdict(int)
            for r in results:
                counts[r["status"]] += 1
            print(f"[{phase.name}] done in {time.time() - started:.0f}s: {dict(counts)}", flush=True)
            for r in [r for r in results if r["status"] == "error"][:10]:
                print(f"    ERROR {r['file']}#{r['index']}: {r['error'][:200]}\n          {r['sql']}")
            if counts["error"]:
                failed = True
                if not args.continue_on_error:
                    print("stopping: fix the errors above (or pass --continue-on-error)")
                    break
    finally:
        if deployer:
            deployer.close()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
