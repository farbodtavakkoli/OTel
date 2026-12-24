#!/usr/bin/env python3
"""Report the checks the generator stored on a SnowTelco install, read-only.

Usage:
    python check_data.py --connection <name> [--role SID_ADMIN] [--allowed-off 1] [--json report.json]

Reads, without changing anything:
- the build: which data load the semantic layer was built from (SID_ANALYTICS.SEMANTIC.BUILD_INFO);
- consistency: every check of the generator's validate phase (SID_RAW.SYNTH.V_RESULT): keys,
  realism and the storyline, each OK or FAIL;
- realism: the scorecard of public benchmarks (SID_RAW.SYNTH.V_SCORECARD), each OK, OFF (outside
  its band) or N/A (not measurable);
- reconciliation: the scorecard's measures recomputed from the semantic views
  (SID_RAW.SYNTH.V_SEMANTIC_RECONCILIATION), each within its tolerance or not;
- the defect answer key (SID_ANALYTICS.SEMANTIC.KNOWN_DEFECT), by defect class.

Exits with 1 if a consistency check failed, a measure did not reconcile, or more benchmarks are
off than --allowed-off: one is documented, the 2P bundle ARPU (synthetic/DATA_GUIDE.md, "How
realistic it is"). The generator keeps its results in SID_RAW.SYNTH, which only SID_ADMIN can
read, and the deploy grants SID_ADMIN to the person who installed it. The queries here are fixed,
so no SQL from elsewhere runs with that role.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

QUERIES = {
    "build": "SELECT SID_LOAD_BATCH, SID_LOADED_AT, SID_CUSTOMERS, STARTED_AT FROM SID_ANALYTICS.SEMANTIC.BUILD_INFO",
    "consistency": "SELECT CHECK_KIND, STATUS, COUNT(*), MAX(CHECKED_AT) FROM SID_RAW.SYNTH.V_RESULT GROUP BY 1, 2 ORDER BY 1, 2",
    "consistency_failures": "SELECT CHECK_KIND, NAME, DETAIL FROM SID_RAW.SYNTH.V_RESULT WHERE STATUS <> 'OK' ORDER BY 1, 2",
    "realism": "SELECT STATUS, COUNT(*) FROM SID_RAW.SYNTH.V_SCORECARD GROUP BY 1 ORDER BY 1",
    "realism_off": "SELECT AREA, METRIC, PERIOD, SNOWTELCO, LOW, HIGH, NOTE FROM SID_RAW.SYNTH.V_SCORECARD "
                   "WHERE STATUS NOT IN ('OK', 'N/A') ORDER BY 1, 2, 3",
    "reconciliation": "SELECT RECONCILED, COUNT(*) FROM SID_RAW.SYNTH.V_SEMANTIC_RECONCILIATION GROUP BY 1 ORDER BY 1",
    "reconciliation_failures": "SELECT AREA, METRIC, PERIOD, SEMANTIC_VIEWS, SCORECARD, DIFF, TOLERANCE "
                               "FROM SID_RAW.SYNTH.V_SEMANTIC_RECONCILIATION WHERE NOT RECONCILED ORDER BY 1, 2, 3",
    "defects": "SELECT DEFECT_CLASS, COUNT(*) FROM SID_ANALYTICS.SEMANTIC.KNOWN_DEFECT GROUP BY 1 ORDER BY 2 DESC",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--connection", default=os.environ.get("SNOWFLAKE_DEFAULT_CONNECTION_NAME", "default"))
    ap.add_argument("--role", default="SID_ADMIN")
    ap.add_argument("--warehouse", default="SID_BI_WH")
    ap.add_argument("--allowed-off", type=int, default=1, help="benchmarks allowed outside their band")
    ap.add_argument("--json", help="also write the report to this file")
    args = ap.parse_args()

    import snowflake.connector
    from snowflake.connector.errors import DatabaseError

    # the role and warehouse override the connection's own, so nothing runs with the user's default role
    try:
        conn = snowflake.connector.connect(connection_name=args.connection, role=args.role, warehouse=args.warehouse,
                                           session_parameters={"QUERY_TAG": "snowtelco-harness-check-data"})
    except DatabaseError as exc:
        raise SystemExit(f"could not connect as {args.role}: is it granted to you? ({getattr(exc, 'errno', '')})")
    cur = conn.cursor()
    cur.execute("USE SECONDARY ROLES NONE")
    role, warehouse = cur.execute("SELECT CURRENT_ROLE(), CURRENT_WAREHOUSE()").fetchone()
    if role != args.role.upper() or warehouse != args.warehouse.upper():
        conn.close()
        raise SystemExit(f"expected {args.role} on {args.warehouse}, got {role} on {warehouse}: "
                         f"is {args.role} granted to you?")
    got = {k: cur.execute(q).fetchall() for k, q in QUERIES.items()}
    conn.close()

    build = got["build"][0] if got["build"] else None
    consistency = {f"{kind} {status}": n for kind, status, n, _ in got["consistency"]}
    checked_at = max((c[3] for c in got["consistency"]), default=None)
    n_checks = sum(consistency.values())
    n_failed = sum(n for kind, status, n, _ in got["consistency"] if status != "OK")
    realism = dict(got["realism"])
    n_off = sum(n for status, n in got["realism"] if status not in ("OK", "N/A"))
    reconciled = {bool(r): n for r, n in got["reconciliation"]}
    defects = dict(got["defects"])

    print(f"build:          load {build[0]} of {build[1]}, {build[2]:,} customers; semantic layer built {build[3]}"
          if build else "build:          no BUILD_INFO: the semantic layer has not been built")
    print(f"consistency:    {n_checks - n_failed} of {n_checks} checks OK (run {checked_at}): "
          + ", ".join(f"{k} {v}" for k, v in consistency.items()))
    for kind, name, detail in got["consistency_failures"][:20]:
        print(f"    FAIL {kind} {name}: {str(detail)[:150]}")
    print(f"realism:        {realism.get('OK', 0)} of {sum(realism.values())} benchmarks within their band: "
          + ", ".join(f"{k} {v}" for k, v in realism.items()))
    for area, metric, period, value, low, high, note in got["realism_off"]:
        print(f"    OFF  {area} {metric} {period}: {value:.4g} outside {low:.4g} to {high:.4g}")
    print(f"reconciliation: {reconciled.get(True, 0)} of {sum(reconciled.values())} measures within tolerance")
    for area, metric, period, sv, sc, diff, tol in got["reconciliation_failures"][:20]:
        print(f"    DIFF {area} {metric} {period}: views {sv}, scorecard {sc}, diff {diff} (tolerance {tol})")
    print(f"defect key:     {sum(defects.values()):,} defects: " + ", ".join(f"{k} {v:,}" for k, v in defects.items()))

    problems = []
    if n_failed:
        problems.append(f"{n_failed} consistency checks failed")
    if reconciled.get(False):
        problems.append(f"{reconciled[False]} measures did not reconcile")
    if n_off > args.allowed_off:
        problems.append(f"{n_off} benchmarks off, {args.allowed_off} allowed")
    if not build:
        problems.append("no BUILD_INFO")

    if args.json:
        report = {
            "build": dict(zip(["load", "loaded_at", "customers", "built_at"], [str(x) for x in build])) if build else None,
            "consistency": {"checks": n_checks, "failed": n_failed, "by_kind": consistency, "run_at": str(checked_at)},
            "realism": realism,
            "reconciliation": {"within_tolerance": reconciled.get(True, 0), "outside": reconciled.get(False, 0)},
            "defects": defects,
            "problems": problems,
        }
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")
    print("result:         " + ("; ".join(problems) if problems else "all checks pass"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
