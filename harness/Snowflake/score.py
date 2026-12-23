#!/usr/bin/env python3
"""Score a model's SQL against the benchmark's verified queries.

Usage:
    python score.py runs/<name>/predictions.jsonl --connection <name> [--split eval]
    python score.py runs/<name>/predictions.jsonl --offline [--split eval]

Live (default): every predicted query is first checked to be a single SELECT or WITH statement, then
run on the install as the read-only SID_ANALYST role with no secondary roles and a timeout, beside
the question's verified query. A prediction is correct when the two return the same rows, compared
as multisets with the order of rows and columns and the column names ignored, and numbers matched
to 6 significant digits. Both run on the same install, so the score does not depend on whose load
the reference answers came from.

Offline (--offline): each prediction carries its own result, as {"columns": [...], "rows": [[...]]}
in a "result" field, from a system that ran its SQL elsewhere. It is compared with the reference
answer stored in the benchmark, by the fingerprint of the full result. No Snowflake connection is
needed, but the reference answers come from one load, so scores are comparable only on a load built
the same way.

Three measures, from strict to lenient:
- accuracy: the share of questions whose result matches the reference exactly, the headline score;
- covers: the share whose result holds every reference column with the same values row for row,
  extra columns allowed: right numbers, wrong shape;
- column recall: per question, the share of the reference columns whose values appear in the
  result, when the row counts agree; the mean is partial credit.
Offline, a reference answer stored truncated is credited only on an exact match.

Writes score.json next to the predictions, with every question's outcome: match, mismatch, error
(the SQL failed, or the model call did), blocked (refused before running) or missing (no prediction).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from snowtelco_sql import (  # noqa: E402
    analyst_session, canonical_rows, check_select, column_recall, covers, fingerprint)

MAX_FETCH = 100_000


def load_truth(split: str) -> dict[str, dict]:
    truth = {}
    with open(os.path.join(HERE, "data", f"text_to_sql_{split}.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                t = json.loads(json.loads(line)["ground_truth"])
                truth[t["id"]] = t
    return truth


def run(cur, sql: str) -> tuple[list | None, str | None]:
    from snowflake.connector.errors import DatabaseError

    try:
        cur.execute(sql)
        rows = cur.fetchmany(MAX_FETCH + 1)
    except DatabaseError as exc:
        return None, str(getattr(exc, "msg", exc)).strip()[:300]
    if len(rows) > MAX_FETCH:
        return None, f"more than {MAX_FETCH} rows"
    return rows, None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions")
    ap.add_argument("--split", choices=["eval", "train"], default="eval")
    ap.add_argument("--connection", default=os.environ.get("SNOWFLAKE_DEFAULT_CONNECTION_NAME", "default"))
    ap.add_argument("--offline", action="store_true", help="compare stored results, without Snowflake")
    ap.add_argument("--out", help="where to write the score (default: score.json next to the predictions)")
    args = ap.parse_args()

    truth = load_truth(args.split)
    preds = {}
    with open(args.predictions, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                p = json.loads(line)
                preds[p["id"]] = p  # a later line for the same question wins
    unknown = sorted(set(preds) - set(truth))
    if unknown:
        raise SystemExit(f"predictions for questions not in the {args.split} split: {unknown[:5]}")

    cur = session = None
    if not args.offline:
        session = analyst_session(args.connection)
        cur = session.cursor()

    outcomes, started = [], time.time()
    for i, (qid, t) in enumerate(sorted(truth.items(), key=lambda kv: (kv[1]["source"], kv[0])), 1):
        p = preds.get(qid)
        o = {"id": qid, "source": t["source"], "question": t["question"], "covers": False, "column_recall": 0.0}
        if p is None:
            o["outcome"] = "missing"
        elif args.offline:
            ref = t.get("reference_result")
            result = p.get("result")
            if ref is None:
                raise SystemExit("the benchmark has no reference answers: rebuild it with a connection")
            if not result:
                o["outcome"], o["detail"] = "error", p.get("error") or "no result in the prediction"
            else:
                same = fingerprint(result["rows"]) == ref["fingerprint"]
                o["outcome"] = "match" if same else "mismatch"
                if same:
                    o["covers"], o["column_recall"] = True, 1.0
                elif not ref["truncated"]:
                    o["covers"] = covers(result["rows"], ref["rows"])
                    o["column_recall"] = round(column_recall(result["rows"], ref["rows"]), 4)
                o["detail"] = f"{len(result['rows'])} rows, reference {ref['row_count']}"
        else:
            sql = p.get("sql") or ""
            why = check_select(sql) if sql else "empty answer"
            if p.get("error") and not sql:
                o["outcome"], o["detail"] = "error", f"the model call failed: {p['error']}"
            elif why:
                o["outcome"], o["detail"] = "blocked", why
            else:
                gold, gold_err = run(cur, t["reference"])
                if gold_err:
                    raise SystemExit(f"{qid}: the verified query failed on this install: {gold_err}")
                got, err = run(cur, sql)
                if err:
                    o["outcome"], o["detail"] = "error", err
                else:
                    same = canonical_rows(got) == canonical_rows(gold)
                    o["outcome"] = "match" if same else "mismatch"
                    # an exact match always covers, so each measure credits at least what the stricter one does
                    o["covers"] = same or covers(got, gold)
                    o["column_recall"] = 1.0 if same else round(column_recall(got, gold), 4)
                    o["detail"] = f"{len(got)} rows, reference {len(gold)}"
        outcomes.append(o)
        print(f"[{i:>3}/{len(truth)}] {o['outcome']:<8} {'covers' if o['covers'] else '':<6} "
              f"recall {o['column_recall']:.2f} {t['source']:<20} {qid:<40} {o.get('detail', '')[:60]}", flush=True)
    if session:
        session.close()

    by_view = collections.defaultdict(list)
    for o in outcomes:
        by_view[o["source"]].append(o)
    total = collections.Counter(o["outcome"] for o in outcomes)
    n = len(outcomes)
    covered = sum(o["covers"] for o in outcomes)
    recall = sum(o["column_recall"] for o in outcomes) / n if n else None
    score = {
        "predictions": os.path.relpath(os.path.abspath(args.predictions), HERE),
        "split": args.split,
        "mode": "offline" if args.offline else "live",
        "questions": n,
        "accuracy": round(total["match"] / n, 4) if n else None,
        "covers": round(covered / n, 4) if n else None,
        "mean_column_recall": round(recall, 4) if n else None,
        "outcomes": dict(total),
        "by_view": {v: {"questions": len(os_), "match": sum(o["outcome"] == "match" for o in os_),
                        "covers": sum(o["covers"] for o in os_),
                        "mean_column_recall": round(sum(o["column_recall"] for o in os_) / len(os_), 4)}
                    for v, os_ in sorted(by_view.items())},
        "seconds": round(time.time() - started),
        "results": outcomes,
    }
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.predictions)), "score.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(score, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(f"{total['match']} of {n} correct ({score['accuracy']:.1%}); covers the answer {covered} ({score['covers']:.1%}); "
          f"mean column recall {score['mean_column_recall']:.2f}; "
          + ", ".join(f"{k} {v}" for k, v in sorted(total.items())) + f"; written to {os.path.relpath(out, HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
