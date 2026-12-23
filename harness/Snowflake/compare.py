#!/usr/bin/env python3
"""Compare models on the same benchmark questions.

Usage:
    python compare.py runs/a/score.json runs/b/score.json [more score.json ...]
                      [--baseline <index or path>] [--measure correct|structural|exact] [--by-view] [--markdown]

Each score.json comes from score.py. For each run: the measure over the questions all runs share, with its
95% Wilson interval. For each run against the baseline (the first file unless --baseline says otherwise):
the questions both got right, those only one did, McNemar's exact p-value on those, and the difference in
the measure with its 95% paired-bootstrap interval. A difference whose interval includes 0, or whose p-value
is above 0.05, is not evidence that one model is better.

--measure correct (the default) compares each run's headline: execution accuracy for live scores,
structural accuracy for structural scores; it refuses runs scored in different modes. --measure structural
compares the structural score, which every mode records. --by-view adds a row per view.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from stats import mcnemar_exact, paired_bootstrap, wilson  # noqa: E402


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        s = json.load(fh)
    pred = s.get("predictions") or path
    s["name"] = s.get("model") or os.path.basename(os.path.dirname(os.path.abspath(pred)))
    s["by_id"] = {r["id"]: r for r in s["results"]}
    s["_path"] = os.path.abspath(path)
    return s


def flag(r: dict, measure: str) -> bool:
    return bool(r.get(measure))


def table(rows: list[list], markdown: bool) -> str:
    rows = [[str(c) for c in r] for r in rows]
    if markdown:
        head, body = rows[0], rows[1:]
        return "\n".join(["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
                         + ["| " + " | ".join(r) + " |" for r in body])
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scores", nargs="+")
    ap.add_argument("--baseline", default="0", help="index (from 0) or path of the baseline score")
    ap.add_argument("--measure", choices=["correct", "structural", "exact"], default="correct")
    ap.add_argument("--by-view", action="store_true")
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()

    runs = [load(p) for p in args.scores]
    splits = {r["split"] for r in runs}
    if len(splits) > 1:
        raise SystemExit(f"the runs are on different splits: {sorted(splits)}")
    modes = {r["mode"] for r in runs}
    if args.measure == "correct" and len(modes) > 1:
        raise SystemExit(f"the runs were scored in different modes ({sorted(modes)}): compare --measure structural")
    if args.measure == "exact" and "structural" in modes:
        raise SystemExit("structural scores have no exact match: use --measure correct or structural")
    shared = set.intersection(*(set(r["by_id"]) for r in runs))
    for r in runs:
        dropped = len(r["by_id"]) - len(shared)
        if dropped:
            print(f"note: {r['name']}: {dropped} questions not in every run are left out", file=sys.stderr)
    ids = sorted(shared)
    if not ids:
        raise SystemExit("the runs share no question")
    if args.baseline.isdigit() and int(args.baseline) < len(runs):
        base = runs[int(args.baseline)]
    else:
        base = next((r for r in runs if r["_path"] == os.path.abspath(args.baseline)), None)
        if base is None:
            raise SystemExit(f"--baseline {args.baseline} is neither an index nor one of the score files")

    label = {"correct": "accuracy" if modes != {"structural"} else "structural accuracy",
             "structural": "structural", "exact": "exact match"}[args.measure]
    print(f"{runs[0]['split']} split, {len(ids)} questions, {label}"
          + (f" ({next(iter(modes))} scores)" if len(modes) == 1 else ""))
    rows = [["model", label, "95% CI"]]
    for r in runs:
        k = sum(flag(r["by_id"][i], args.measure) for i in ids)
        lo, hi = wilson(k, len(ids))
        rows.append([r["name"], f"{k}/{len(ids)} = {k / len(ids):.1%}", f"{lo:.1%} to {hi:.1%}"])
    print(table(rows, args.markdown))

    others = [r for r in runs if r is not base]
    if others:
        print(f"\nagainst {base['name']}:")
        rows = [["model", "both right", f"only {base['name']}", "only this one", "McNemar p", "difference", "95% CI"]]
        a = [flag(base["by_id"][i], args.measure) for i in ids]
        for r in others:
            b = [flag(r["by_id"][i], args.measure) for i in ids]
            only_a = sum(x and not y for x, y in zip(a, b))
            only_b = sum(y and not x for x, y in zip(a, b))
            diff, lo, hi = paired_bootstrap(a, b)
            rows.append([r["name"], sum(x and y for x, y in zip(a, b)), only_a, only_b,
                         f"{mcnemar_exact(only_a, only_b):.3f}", f"{diff:+.1%}", f"{lo:+.1%} to {hi:+.1%}"])
        print(table(rows, args.markdown))

    if args.by_view:
        views = collections.defaultdict(list)
        for i in ids:
            views[base["by_id"][i]["source"]].append(i)
        rows = [["view", "questions"] + [r["name"] for r in runs]]
        for v in sorted(views):
            rows.append([v, len(views[v])] + [sum(flag(r["by_id"][i], args.measure) for i in views[v]) for r in runs])
        print("\nby view (questions right):")
        print(table(rows, args.markdown))
    return 0


if __name__ == "__main__":
    sys.exit(main())
