#!/usr/bin/env python3
"""Score a model's SQL against the benchmark's reference queries.

Usage:
    python score.py runs/<name>/predictions.jsonl --connection <name> [--split eval]
    python score.py runs/<name>/predictions.jsonl --structural [--split eval]
    python score.py runs/<name>/predictions.jsonl --results [--split eval]

Splits: eval (seen views), unseen (views no training file holds), train, and, when the synthetic files exist,
synthetic_eval and synthetic_unseen.

Live (default): every predicted query is first checked to be a single SELECT or WITH statement, then run on
the install as the read-only SID_ANALYST role, beside the question's reference query. A prediction is
correct when it returns the reference's number of rows and every column the question requires, with the same
values row for row; extra columns are allowed, and the reference's optional columns may be left out. Rows and
columns are compared in any order, numbers to 6 significant digits. Both queries run on the same install, so
the score holds on any load.

Structural (--structural): no Snowflake. The predicted SQL's structure is compared with the reference's by
structural.py: the same view, every required column, no other grouping, the same filters and the same top N.
It agrees with execution in most but not all cases (see the README).

Results (--results): each prediction carries its own result, {"columns": [...], "rows": [[...]]}, and is
compared with the reference answer stored in the benchmark, which comes from the full-scale load.

Every mode also reports the structural score. Live mode also reports exact match: the result is the
reference's, every column, no more. Each measure comes with a 95% Wilson interval. Writes score.json next to
the predictions (score_structural.json with --structural), with every question's outcome: match, mismatch,
error (the SQL or the model call failed), blocked (refused before running) or missing (no prediction).
compare.py compares score files.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from snowtelco_sql import canonical_rows, column_recall, covers, fingerprint  # noqa: E402

MAX_FETCH = 100_000
SPLIT_FILES = {
    "train": "text_to_sql_train.jsonl", "eval": "text_to_sql_eval.jsonl", "unseen": "text_to_sql_unseen.jsonl",
    "synthetic_train": "synthetic_train.jsonl", "synthetic_eval": "synthetic_eval.jsonl",
    "synthetic_unseen": "synthetic_unseen.jsonl",
}


def load_truth(split: str) -> dict[str, dict]:
    path = os.path.join(HERE, "data", SPLIT_FILES[split])
    if not os.path.exists(path):
        raise SystemExit(f"no {split} split: {os.path.relpath(path, HERE)} does not exist")
    truth = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                t = json.loads(json.loads(line)["ground_truth"])
                truth[t["id"]] = t
    return truth


def run(cur, sql: str) -> tuple[list | None, list | None, str | None]:
    from snowflake.connector.errors import DatabaseError

    try:
        cur.execute(sql)
        rows = cur.fetchmany(MAX_FETCH + 1)
    except DatabaseError as exc:
        return None, None, str(getattr(exc, "msg", exc)).strip()[:300]
    if len(rows) > MAX_FETCH:
        return None, None, f"more than {MAX_FETCH} rows"
    return rows, [c[0] for c in cur.description], None


def required_part(rows: list, columns: list[str], required: list[str]) -> list:
    idx = [columns.index(c) for c in required]
    return [[r[i] for i in idx] for r in rows]


def judge(got: list, gold: list, gold_columns: list[str], required: list[str]) -> dict:
    """Correct (required columns, row for row, same row count), exact, and the required-column recall."""
    gold_req = required_part(gold, gold_columns, required)
    exact = canonical_rows(got) == canonical_rows(gold)
    correct = exact or (len(got) == len(gold) and covers(got, gold_req))
    return {"correct": correct, "exact": exact,
            "recall": 1.0 if correct else round(column_recall(got, gold_req), 4)}


def interval(flags: list) -> dict:
    from stats import wilson

    scored = [f for f in flags if f is not None]
    k, n = sum(bool(f) for f in scored), len(scored)
    lo, hi = wilson(k, n)
    return {"value": round(k / n, 4) if n else None, "ci95": [round(lo, 4), round(hi, 4)], "k": k, "n": n}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions")
    ap.add_argument("--split", choices=sorted(SPLIT_FILES),
                    help="the split the predictions answer (default: the one they record, else eval)")
    ap.add_argument("--connection", default=os.environ.get("SNOWFLAKE_DEFAULT_CONNECTION_NAME", "default"))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--structural", action="store_true", help="compare SQL structure, without Snowflake")
    mode.add_argument("--results", action="store_true", help="compare results carried by the predictions")
    ap.add_argument("--out", help="where to write the score (default: next to the predictions, score.json, "
                                  "or score_structural.json with --structural)")
    ap.add_argument("--threads", type=int, default=4, help="live mode: questions scored at once")
    args = ap.parse_args()
    run_mode = "structural" if args.structural else "results" if args.results else "live"

    import structural

    catalog = structural.load_catalog()
    preds, model, recorded = {}, None, set()
    with open(args.predictions, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                p = json.loads(line)
                preds[p["id"]] = p  # a later line for the same question wins
                model = model or p.get("model")
                if p.get("split"):
                    recorded.add(p["split"])
    # the split the predictions record (run_model.py does), unless --split says otherwise
    if args.split is None:
        if len(recorded) > 1:
            raise SystemExit(f"the predictions are from several splits ({sorted(recorded)}): give --split")
        args.split = recorded.pop() if recorded else "eval"
    truth = load_truth(args.split)
    unknown = sorted(set(preds) - set(truth))
    if unknown:
        raise SystemExit(f"predictions for questions not in the {args.split} split: {unknown[:5]}")

    session = None
    if run_mode == "live":
        from snowtelco_sql import Sessions, check_select

        session = Sessions(args.connection)
        session.cursor()  # fails here, before any question, if the role or connection is wrong

    def one(item: tuple[str, dict]) -> dict:
        qid, t = item
        p = preds.get(qid)
        required = t.get("required") or t["reference_result"]["columns"]
        o = {"id": qid, "source": t["source"], "question": t["question"],
             "correct": False, "exact": None if run_mode == "structural" else False, "structural": False,
             "structural_reason": None, "recall": 0.0}
        sql = (p or {}).get("sql") or ""
        if p is not None and sql:
            s = structural.compare(sql, t["reference"], required, catalog)
            o["structural"], o["structural_reason"] = s["match"], s["reason"]
        elif p is not None:
            o["structural_reason"] = "no SQL"
        if p is None:
            o["outcome"] = "missing"
        elif run_mode == "structural":
            o["outcome"] = "match" if o["structural"] else "mismatch"
            o["correct"] = o["structural"]
        elif run_mode == "results":
            ref, result = t.get("reference_result"), p.get("result")
            if ref is None:
                raise SystemExit("the benchmark has no reference answers: rebuild it with a connection")
            if not result:
                o["outcome"], o["detail"] = "error", p.get("error") or "no result in the prediction"
            elif ref["truncated"]:
                # only the first rows are stored: credited by an exact match of the full result's fingerprint
                o["exact"] = o["correct"] = fingerprint(result["rows"]) == ref["fingerprint"]
                o["recall"] = 1.0 if o["correct"] else 0.0
                o["outcome"] = "match" if o["correct"] else "mismatch"
            else:
                o.update(judge(result["rows"], ref["rows"], ref["columns"], required))
                o["outcome"] = "match" if o["correct"] else "mismatch"
            if result:
                o["detail"] = f"{len(result['rows'])} rows, reference {ref['row_count']}"
        else:
            why = check_select(sql) if sql else None
            if p.get("error") and not sql:
                o["outcome"], o["detail"] = "error", f"the model call failed: {p['error']}"
            elif not sql:
                o["outcome"], o["detail"] = "blocked", "empty answer"
            elif why:
                o["outcome"], o["detail"] = "blocked", why
            else:
                cur = session.cursor()
                gold, gold_columns, gold_err = run(cur, t["reference"])
                if gold_err:
                    raise SystemExit(f"{qid}: the reference query failed on this install: {gold_err}")
                got, _, err = run(cur, sql)
                if err:
                    o["outcome"], o["detail"] = "error", err
                else:
                    o.update(judge(got, gold, gold_columns, required))
                    o["outcome"] = "match" if o["correct"] else "mismatch"
                    o["detail"] = f"{len(got)} rows, reference {len(gold)}"
        return o

    started = time.time()
    items = sorted(truth.items(), key=lambda kv: (kv[1]["source"], kv[0]))
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.threads if run_mode == "live" else 1) as pool:
        outcomes = list(pool.map(one, items))
    if session:
        session.close()
    for i, o in enumerate(outcomes, 1):
        print(f"[{i:>3}/{len(truth)}] {o['outcome']:<8} {'exact' if o['exact'] else '':<5} "
              f"{'struct' if o['structural'] else '':<6} {o['id']:<58} {o.get('detail', '')[:50]}")

    by_view = collections.defaultdict(list)
    for o in outcomes:
        by_view[o["source"]].append(o)
    score = {
        "predictions": os.path.relpath(os.path.abspath(args.predictions), HERE),
        "model": model,
        "split": args.split,
        "mode": run_mode,
        "questions": len(outcomes),
        "accuracy": interval([o["correct"] for o in outcomes]),
        "exact_match": None if run_mode == "structural" else interval([o["exact"] for o in outcomes]),
        "structural": interval([o["structural"] for o in outcomes]),
        "outcomes": dict(collections.Counter(o["outcome"] for o in outcomes)),
        "by_view": {v: {"questions": len(os_), "correct": sum(bool(o["correct"]) for o in os_),
                        "structural": sum(bool(o["structural"]) for o in os_)}
                    for v, os_ in sorted(by_view.items())},
        "seconds": round(time.time() - started),
        "results": outcomes,
    }
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.predictions)),
                                   "score_structural.json" if args.structural else "score.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(score, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    def show(name: str, m: dict | None) -> str:
        if not m or m["value"] is None:
            return ""
        return f"{name} {m['k']}/{m['n']} = {m['value']:.1%} (95% CI {m['ci95'][0]:.1%} to {m['ci95'][1]:.1%})"

    head = "structural accuracy" if run_mode == "structural" else "accuracy"
    print("; ".join(x for x in (show(head, score["accuracy"]), show("exact", score["exact_match"]),
                                show("structural", score["structural"]) if run_mode != "structural" else "") if x)
          + f"; {', '.join(f'{k} {v}' for k, v in sorted(score['outcomes'].items()))}; written to {os.path.relpath(out, HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
