#!/usr/bin/env python3
"""Generate SnowTelco synthetic data into the SID-compliant tables.

Usage:
    python3 synthetic/synth.py build                 # render SID load specs to build/synth/*.sql
    python3 synthetic/synth.py run --connection <name> --scale 1 [--phases ...]
    python3 synthetic/synth.py run ... --dry-run     # parse and count statements only

Phases (in order): setup, reference, world, sid, quality, validate, governance, semantic, writeback, reconcile.
`--scale` is required: `--scale 1` is the full 2M-customer SnowTelco, `--scale 0.01` a 20k-customer
pilot (a run once took the old default of 0.01 and rebuilt the world at 1%).
Every value is derived from IDs and the seed, so a run with the same scale and
seed reproduces the same data. `sid` first removes earlier synthetic rows (by
_SOURCE_SYSTEM) from every SID table it writes to. `quality` applies the documented
defects that 02_world_93_data_quality.sql plans and writes their answer key
SID_RAW.SYNTH.KNOWN_DEFECT; it can run again on the same load, undoing its last run first.
`governance` (deploy.py's phase) tags SID's personal data, adds the data metric functions and
classifies the tables that hold data, and creates the tag the semantic layer's tables carry, so it
comes before `semantic`; masking stays off, since the policies are not set on the tag.
`semantic` rebuilds the SID semantic layer (deploy.py's phase) from the new load, `writeback`
writes what it finds back into SID (the revenue-assurance findings and the anomaly radar's flags,
never the answer key) and checks its own keys, and `reconcile` rebuilds the realism scorecard and
checks the semantic views against it.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "deploy"))

import deploy  # noqa: E402
from deploy import Deployer, Phase, load_statements  # noqa: E402

BUILD = os.path.join(ROOT, "build", "synth")
GEN_WH = "SID_GEN_WH"
DEFAULTS = {
    "seed": "20261124",
    "start_date": "2024-10-01",   # one month before DIGI's launch on 2024-11-04
    "end_date": "2026-11-23",     # last full day of data
    "daily_from": "2026-08-26",   # daily usage: last 90 days ...
    "events_from": "2026-11-17",  # ... and every call/SMS/session for the last 7 days
    "event_sample_pct": "10",
}


def phases() -> list[Phase]:
    gen = dict(warehouse=GEN_WH, check_results=True)
    return [
        Phase("setup", ["synthetic/sql/00_setup.sql"], False, None),
        Phase("reference", ["synthetic/sql/01_reference.sql"], False, deploy.ADMIN_ROLE, **gen),
        Phase("world", ["synthetic/sql/02_world_*.sql"], False, deploy.ADMIN_ROLE, **gen),
        Phase("sid", ["build/synth/[1-5]*_sid_*.sql"], False, deploy.ADMIN_ROLE, **gen),
        Phase("quality", ["build/synth/30_data_quality.sql"], False, deploy.ADMIN_ROLE, **gen),
        Phase("validate", ["build/synth/90_validate.sql"], False, deploy.ADMIN_ROLE, **gen),
        next(p for p in deploy.PHASES if p.name == "governance"),
        next(p for p in deploy.PHASES if p.name == "semantic"),
        Phase("writeback", ["build/synth/95_sid_writeback.sql"], False, deploy.ADMIN_ROLE, **gen),
        Phase("reconcile", ["synthetic/sql/92_realism_scorecard.sql", "synthetic/sql/93_semantic_reconciliation.sql"],
              False, deploy.ADMIN_ROLE, **gen),
    ]


def build() -> int:
    from loads import render_all  # imported lazily: it builds the SID model
    os.makedirs(BUILD, exist_ok=True)
    for stale in glob.glob(os.path.join(BUILD, "*.sql")):
        os.remove(stale)
    files = render_all()
    for name, sql in files.items():
        with open(os.path.join(BUILD, name), "w", encoding="utf-8") as fh:
            fh.write(sql)
    print(f"rendered {len(files)} files into {os.path.relpath(BUILD, ROOT)}")
    return 0


def upload_reference(deployer: Deployer) -> None:
    conn = deployer.connect()
    cur = conn.cursor()
    cur.execute(f"USE ROLE {deploy.ADMIN_ROLE}")
    files = sorted(glob.glob(os.path.join(HERE, "reference", "*.csv")) + glob.glob(os.path.join(HERE, "catalog", "*.csv")))
    if not files:
        raise SystemExit("synthetic/reference and synthetic/catalog have no CSV files")
    for path in files:
        cur.execute(f"PUT 'file://{path}' @SID_RAW.SYNTH.REF_STAGE AUTO_COMPRESS = TRUE OVERWRITE = TRUE")
    print(f"uploaded {len(files)} reference files")
    conn.close()


def run(args) -> int:
    variables = dict(DEFAULTS)
    variables.update(scale=str(args.scale), batch=args.batch or time.strftime("synth_%Y%m%d_%H%M%S"))
    wanted = [p.strip() for p in args.phases.split(",")] if args.phases != "all" else [p.name for p in phases()]
    selected = [p for p in phases() if p.name in wanted]
    unknown = set(wanted) - {p.name for p in phases()}
    if unknown:
        raise SystemExit(f"unknown phases {sorted(unknown)}")
    if any(p.name in ("sid", "validate", "writeback") for p in selected) and not glob.glob(os.path.join(BUILD, "*.sql")):
        raise SystemExit("run `synthetic/synth.py build` first")

    deployer = None
    if not args.dry_run:
        os.makedirs(os.path.join(ROOT, "deploy", "logs"), exist_ok=True)
        log = os.path.join(ROOT, "deploy", "logs", time.strftime("synth_%Y%m%d_%H%M%S.jsonl"))
        deployer = Deployer(args.connection, args.workers, log)
        print(f"log: {os.path.relpath(log, ROOT)} | scale={variables['scale']} batch={variables['batch']}")
    failed = False
    try:
        for phase in selected:
            if phase.name == "reference" and deployer:
                upload_reference(deployer)
            statements = load_statements(phase, variables)
            print(f"[{phase.name}] {len(statements)} statements", flush=True)
            if not deployer:
                continue
            started = time.time()
            results = deployer.run_phase(phase, statements)
            errors = [r for r in results if r["status"] == "error"]
            print(f"[{phase.name}] done in {time.time() - started:.0f}s, {len(errors)} errors", flush=True)
            for r in errors[:10]:
                print(f"    ERROR {r['file']}#{r['index']}: {r['error'][:300]}\n          {r['sql']}")
            if errors:
                failed = True
                break
    finally:
        if deployer:
            deployer.close()
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
    r = sub.add_parser("run")
    r.add_argument("--connection", default=os.environ.get("SNOWFLAKE_DEFAULT_CONNECTION_NAME", "default"))
    r.add_argument("--scale", type=float, required=True, help="1 for the full SnowTelco, 0.01 for a pilot")
    r.add_argument("--phases", default="all")
    r.add_argument("--batch")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    return build() if args.command == "build" else run(args)


if __name__ == "__main__":
    sys.exit(main())
