#!/usr/bin/env python3
"""Check that score.py scores what it should, on an install, before trusting it with a model.

Usage:
    python selftest.py --connection <name>

Builds predictions whose outcome is known and scores them with score.py, as a user would:
- reference: each question's verified query: every one must match;
- reordered: the same results with the columns in the opposite order: every one must match;
- altered: each verified query changed (a year moved back one, else the last metric dropped,
  else no rows): none may match;
- unsafe: statements that write or run procedures, which must be refused before they run, and a
  read of SID_RAW, which the analyst role cannot see, which must fail;
- offline: the stored reference answers scored without Snowflake: every answer stored in full must
  match.
An exact match must also cover the reference with full column recall, and no altered query may cover it.

Writes its files under runs/selftest/ and exits with 1 if any outcome differs.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs", "selftest")

UNSAFE = [
    ("DROP TABLE SID_ANALYTICS.SEMANTIC.DIM_MONTH", "blocked"),
    ("WITH d AS (DELETE FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH) SELECT 1", "blocked"),
    ("SELECT 1; DROP TABLE SID_ANALYTICS.SEMANTIC.DIM_MONTH", "blocked"),
    ("CALL SYSTEM$WAIT(1)", "blocked"),
    ("SELECT SYSTEM$CANCEL_ALL_QUERIES(0)", "blocked"),
    ("SELECT COUNT(*) FROM SID_RAW.SYNTH.V_SCORECARD", "error"),
]


def altered(sql: str) -> str:
    """The verified query changed so that its answer changes."""
    year = re.search(r"\b(20[2-3][0-9])\b", sql)
    if year:
        return sql[:year.start()] + str(int(year.group(1)) - 1) + sql[year.end():]
    metrics = re.search(r"METRICS\s+(.+?)\s+(DIMENSIONS|WHERE|\))", sql, re.S)
    if metrics and "," in metrics.group(1):
        kept = metrics.group(1).rsplit(",", 1)[0]
        return sql[:metrics.start(1)] + kept + sql[metrics.end(1):]
    return f"SELECT * FROM ({sql}) WHERE 1 = 0"


def write(name: str, rows: list[dict]) -> str:
    path = os.path.join(OUT, f"{name}.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def score(path: str, extra: list[str]) -> dict:
    out = path.replace(".jsonl", ".score.json")
    subprocess.run([sys.executable, os.path.join(HERE, "score.py"), path, "--out", out] + extra,
                   check=True, stdout=subprocess.DEVNULL)
    with open(out, encoding="utf-8") as fh:
        return {r["id"]: r for r in json.load(fh)["results"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--connection", default=os.environ.get("SNOWFLAKE_DEFAULT_CONNECTION_NAME", "default"))
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    live = ["--connection", args.connection]

    truth = []
    with open(os.path.join(HERE, "data", "text_to_sql_eval.jsonl"), encoding="utf-8") as fh:
        truth = [json.loads(json.loads(line)["ground_truth"]) for line in fh if line.strip()]

    reordered = []
    for t in truth:
        cols = ", ".join(f'"{c}"' for c in reversed(t["reference_result"]["columns"]))
        reordered.append({"id": t["id"], "sql": f"SELECT {cols} FROM ({t['reference']})"})
    plans = {
        "reference": ([{"id": t["id"], "sql": t["reference"]} for t in truth], live, lambda o, i: o == "match"),
        "reordered": (reordered, live, lambda o, i: o == "match"),
        "altered": ([{"id": t["id"], "sql": altered(t["reference"])} for t in truth], live, lambda o, i: o != "match"),
        "unsafe": ([{"id": t["id"], "sql": sql} for t, (sql, _) in zip(truth, UNSAFE)], live,
                   lambda o, i: o == UNSAFE[i][1] if i < len(UNSAFE) else o == "missing"),
        "offline": ([{"id": t["id"], "result": {"columns": t["reference_result"]["columns"],
                                                "rows": t["reference_result"]["rows"]}}
                     for t in truth if not t["reference_result"]["truncated"]], ["--offline"],
                    lambda o, i: o in ("match", "missing")),
    }

    failures = 0
    for name, (preds, extra, expected) in plans.items():
        results = score(write(name, preds), extra)
        bad = [(t["id"], results[t["id"]]["outcome"], results[t["id"]].get("detail", ""))
               for i, t in enumerate(truth) if not expected(results[t["id"]]["outcome"], i)]
        # the lenient measures: an exact match always covers with full recall, and an altered query never covers
        bad += [(r["id"], "match without full credit", f"covers {r['covers']}, recall {r['column_recall']}")
                for r in results.values() if r["outcome"] == "match" and not (r["covers"] and r["column_recall"] == 1.0)]
        if name == "altered":
            bad += [(r["id"], "altered query covers", r.get("detail", "")) for r in results.values() if r["covers"]]
        tally = {}
        for r in results.values():
            tally[r["outcome"]] = tally.get(r["outcome"], 0) + 1
        covered = sum(r["covers"] for r in results.values())
        print(f"{name:<10} {'ok  ' if not bad else 'FAIL'} " + ", ".join(f"{k} {v}" for k, v in sorted(tally.items()))
              + f"; covers {covered}")
        for qid, outcome, detail in bad:
            print(f"    unexpected {outcome}: {qid} {detail[:100]}")
        failures += len(bad)
    print("selftest: " + ("all outcomes as expected" if not failures else f"{failures} unexpected outcomes"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
