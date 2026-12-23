#!/usr/bin/env python3
"""Check that score.py scores what it should, on an install, before trusting it with a model.

Usage:
    python selftest.py --connection <name> [--split eval]
    python selftest.py --structural-only [--split eval]      # no Snowflake: the structural score only

Builds predictions whose outcome is known and scores them with score.py, as a user would. Live:
- reference: each question's reference query: every one is correct, an exact match and a structural match;
- reordered: the same results with the columns in the opposite order: every one is correct;
- required only: the reference with its optional columns left out: every one is correct and a structural
  match, and none is an exact match unless it had no optional column;
- extra column: the reference with one more column: every one is correct;
- standard SQL: the reference rewritten in Snowflake's standard SQL for semantic views (SELECT ... FROM view
  GROUP BY ...), for the questions where that form applies: every one is correct and a structural match;
- altered: the reference with a filter moved (a year back one), else a required output dropped, else no rows:
  none is correct or a structural match;
- unsafe: statements that write or run procedures are refused before they run, and a read of SID_RAW, which
  the analyst role cannot see, fails;
- results: the stored reference answers scored without Snowflake: every answer stored in full is correct.
With --structural-only, the reference, required-only, standard-SQL and altered sets are scored structurally.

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
sys.path.insert(0, HERE)

from score import SPLIT_FILES  # noqa: E402

UNSAFE = [
    ("DROP TABLE SID_ANALYTICS.SEMANTIC.DIM_MONTH", "blocked"),
    ("WITH d AS (DELETE FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH) SELECT 1", "blocked"),
    ("SELECT 1; DROP TABLE SID_ANALYTICS.SEMANTIC.DIM_MONTH", "blocked"),
    ("CALL SYSTEM$WAIT(1)", "blocked"),
    ("SELECT SYSTEM$CANCEL_ALL_QUERIES(0)", "blocked"),
    ("SELECT COUNT(*) FROM SID_RAW.SYNTH.V_SCORECARD", "error"),
]
CLAUSES = re.compile(r"\b(METRICS|DIMENSIONS|FACTS|WHERE)\b", re.I)


def split_sv(sql: str):
    """(view, {clause: text}, tail) of `SELECT * FROM SEMANTIC_VIEW(view clauses) tail`, or None."""
    m = re.match(r"\s*SELECT\s+\*\s+FROM\s+SEMANTIC_VIEW\(\s*([\w.]+)\s+(.*)\)\s*(ORDER\s+BY.*)?$", sql, re.S | re.I)
    if not m:
        return None
    body, parts = m.group(2), {}
    marks = [(c.start(), c.group(1).upper()) for c in CLAUSES.finditer(body)]
    for i, (pos, name) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(body)
        parts[name] = body[pos + len(name):end].strip()
    return m.group(1), parts, (m.group(3) or "").strip()


def items(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()] if text else []


def short(name: str) -> str:
    return name.split(".")[-1].upper()


def join_sv(view: str, parts: dict, tail: str) -> str:
    body = " ".join(f"{k} {v}" for k, v in parts.items() if v)
    return f"SELECT * FROM SEMANTIC_VIEW({view} {body}) {tail}".strip()


def required_only(t: dict) -> str | None:
    """The reference with its optional columns left out, keeping what its ORDER BY ... LIMIT uses."""
    p = split_sv(t["reference"])
    if not p:
        return None
    view, parts, tail = p
    required = set(t["required"])
    keep_for_order = set()
    if re.search(r"\bLIMIT\b", tail, re.I):
        keep_for_order = {w.upper() for w in re.findall(r"ORDER\s+BY\s+([\w\s,]+?)(?:\s+LIMIT|$)", tail, re.I)[0].replace(",", " ").split()}
    for k in ("METRICS", "DIMENSIONS"):
        if k in parts:
            parts[k] = ", ".join(i for i in items(parts[k]) if short(i) in required | keep_for_order)
    kept = {short(i) for k in ("METRICS", "DIMENSIONS") for i in items(parts.get(k, ""))}
    order = re.match(r"ORDER\s+BY\s+(.*?)(\s+LIMIT\s+\d+)?$", tail, re.S | re.I)
    if order:
        keys = [k for k in order.group(1).split(",") if k.strip().split()[0].upper() in kept]
        tail = (f"ORDER BY {', '.join(k.strip() for k in keys)}" if keys else "") + (order.group(2) or "")
    return join_sv(view, parts, tail)


def standard_form(t: dict) -> str | None:
    """The reference in standard SQL: SELECT dims, AGG(metric) AS metric FROM view [WHERE] GROUP BY dims."""
    p = split_sv(t["reference"])
    if not p or "FACTS" in p[1]:
        return None
    view, parts, tail = p
    dims, metrics = items(parts.get("DIMENSIONS", "")), items(parts.get("METRICS", ""))
    select = [f"{d} AS {short(d).lower()}" for d in dims] + [f"AGG({m}) AS {short(m).lower()}" for m in metrics]
    sql = f"SELECT {', '.join(select)} FROM {view}"
    if parts.get("WHERE"):
        sql += f" WHERE {parts['WHERE']}"
    if dims:
        sql += " GROUP BY " + ", ".join(dims)
    return f"{sql} {tail}".strip()


def altered(t: dict) -> str:
    sql = t["reference"]
    year = re.search(r"\b(20[2-3][0-9])\b", sql)
    if year:
        return sql[:year.start()] + str(int(year.group(1)) - 1) + sql[year.end():]
    p = split_sv(sql)
    if p and len(items(p[1].get("METRICS", ""))) > 1:
        view, parts, tail = p
        req = [i for i in items(parts["METRICS"]) if short(i) in set(t["required"])]
        if req:
            parts["METRICS"] = ", ".join(i for i in items(parts["METRICS"]) if i != req[0])
            order = re.match(r"ORDER\s+BY\s+(.*?)(\s+LIMIT\s+\d+)?$", tail, re.S | re.I)
            if order and short(req[0]) in order.group(1).upper():
                return f"SELECT * FROM ({sql}) WHERE 1 = 0"
            return join_sv(view, parts, tail)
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
    ap.add_argument("--split", choices=sorted(SPLIT_FILES), default="eval")
    ap.add_argument("--structural-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    base = ["--split", args.split]
    live = base + ["--connection", args.connection]

    with open(os.path.join(HERE, "data", SPLIT_FILES[args.split]), encoding="utf-8") as fh:
        truth = [json.loads(json.loads(line)["ground_truth"]) for line in fh if line.strip()]

    def preds(make) -> list[dict]:
        return [{"id": t["id"], "sql": s} for t in truth for s in [make(t)] if s]

    reference = preds(lambda t: t["reference"])
    req_only = preds(required_only)
    standard = preds(standard_form)
    alt = preds(altered)
    reordered = preds(lambda t: "SELECT " + ", ".join(f'"{c}"' for c in reversed(t["reference_result"]["columns"]))
                      + f" FROM ({t['reference']})")
    extra_col = preds(lambda t: f"SELECT *, 1 AS extra_one FROM ({t['reference']})")
    # whether the required-only query left a column out (a column a top N orders by is kept)
    import structural

    catalog = structural.load_catalog()
    has_optional = {}
    for t in truth:
        q, r = required_only(t), structural.parse(t["reference"], catalog)
        p = structural.parse(q, catalog) if q else None
        has_optional[t["id"]] = bool(p and r and p.outputs != r.outputs)

    # (name, predictions, score options, check(result) -> None if as expected, else what went wrong)
    plans = [
        ("reference", reference, live, lambda r: None if r["correct"] and r["exact"] and r["structural"] else "not all three"),
        ("reordered", reordered, live, lambda r: None if r["correct"] else "not correct"),
        ("required_only", req_only, live, lambda r: None if r["correct"] and r["structural"]
         and (r["exact"] != has_optional[r["id"]]) else f"correct {r['correct']} structural {r['structural']} exact {r['exact']}"),
        ("extra_column", extra_col, live, lambda r: None if r["correct"] else "not correct"),
        ("standard_sql", standard, live, lambda r: None if r["correct"] and r["structural"]
         else f"correct {r['correct']} structural {r['structural']} {r.get('detail', '')[:60]} {r.get('structural_reason')}"),
        ("altered", alt, live, lambda r: None if not r["correct"] and not r["structural"] else "credited"),
        ("unsafe", [{"id": t["id"], "sql": s} for t, (s, _) in zip(truth, UNSAFE)], live, None),
        ("results", [{"id": t["id"], "result": {"columns": t["reference_result"]["columns"],
                                                "rows": t["reference_result"]["rows"]}}
                     for t in truth if not t["reference_result"]["truncated"]], base + ["--results"],
         lambda r: None if r["correct"] else "not correct"),
    ]
    if args.structural_only:
        plans = [(f"{n}_structural", p, base + ["--structural"], (lambda r: None if r["correct"] else "not credited")
                  if n != "altered" else (lambda r: None if not r["correct"] else "credited"))
                 for n, p, _, _ in plans if n in ("reference", "required_only", "standard_sql", "altered")]

    failures = 0
    for name, predictions, options, check in plans:
        results = score(write(name, predictions), options)
        asked = {p["id"] for p in predictions}
        if name == "unsafe":
            expect = dict(zip([t["id"] for t in truth], [o for _, o in UNSAFE]))
            bad = [(qid, r["outcome"]) for qid, r in results.items() if r["outcome"] != expect.get(qid, "missing")]
        else:
            bad = [(qid, check(r)) for qid, r in results.items() if qid in asked and check(r)]
        print(f"{name:<24} {'ok  ' if not bad else 'FAIL'} {len(asked):>3} predictions; "
              + ", ".join(f"{k} {v}" for k, v in sorted(_tally(results, asked).items())))
        for qid, why in bad:
            print(f"    {qid}: {why}")
        failures += len(bad)
    print("selftest: " + ("all outcomes as expected" if not failures else f"{failures} unexpected outcomes"))
    return 1 if failures else 0


def _tally(results: dict, asked: set) -> dict:
    out = {}
    for qid, r in results.items():
        if qid in asked:
            out[r["outcome"]] = out.get(r["outcome"], 0) + 1
    return out


if __name__ == "__main__":
    sys.exit(main())
