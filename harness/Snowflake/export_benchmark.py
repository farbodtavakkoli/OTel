#!/usr/bin/env python3
"""Build the SnowTelco text-to-SQL benchmark from the verified queries of the semantic views.

Usage:
    python export_benchmark.py --connection <name>     # build the files and record the reference answers
    python export_benchmark.py --no-answers            # build the files without connecting
    python export_benchmark.py --prompt full --out data_full --connection <name>   # whole-view prompts

Each verified query of the semantic views in views/ (release V3.1's view files, pinned; see prompts.SEMANTIC)
is one question, and its SQL the answer. The question asked is the benchmark's, from spec/<view>.json: the view's
question made precise, so that it states every filter and grouping its answer applies and the outputs it
must return (the spec's "required" columns; the answer's other columns are optional context). When the
SQL keeps only its first N rows, the question ends "Show the first N.". prompts.py builds the prompt:
compact by default, to fit OTel's training recipes, or the whole view with --prompt full. No prompt holds
any verified query, and the export stops if one does.

Splits, with OTel's training/llm/grpo_common/split_eval.py convention for the seen views:
- unseen: every question of SV_DIGITAL, SV_PARTNERS and SV_RISK, schemas no training file holds;
- eval: 20% of each other view's questions, seed 7, at least one, never the whole view;
- train: the rest. The questions the structural score cannot judge (composed of two SEMANTIC_VIEW calls,
  or computed over one) are always in train, so every evaluation question can be scored without Snowflake.
SV_AI_COST is left out: it reads the usage history of the account it runs in, not SnowTelco's data. So are
the questions in AMBIGUOUS, whose answer depends on how rows tied at their LIMIT are broken.

With a connection, each verified query is run on that install as the read-only SID_ANALYST role, and its
answer is recorded (the first 200 rows, the row count and a fingerprint of the full result). A question
with rows tied at its LIMIT that is not in AMBIGUOUS stops the export, as a failing query does, and
nothing is written. Writes, in data/ (or --out): text_to_sql_train.jsonl, text_to_sql_eval.jsonl,
text_to_sql_unseen.jsonl, grpo_train.jsonl (prompts only, interleaved by view, as OTel's GRPO recipes
expect), views.json (each view's items, for the structural score) and summary.json.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import re
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(HERE, "data")
SPEC = os.path.join(HERE, "spec")
sys.path.insert(0, HERE)

import prompts  # noqa: E402
from prompts import clause_blocks, split_items, unquote  # noqa: E402,F401 - kept importable from here
from snowtelco_sql import ANALYST_ROLE, ANALYST_WH, analyst_session, normalise_result  # noqa: E402

EXCLUDED_VIEWS = {"SV_AI_COST"}  # the account's own usage history, not SnowTelco's data
UNSEEN_VIEWS = ("SV_DIGITAL", "SV_PARTNERS", "SV_RISK")  # held out whole: schemas no training file holds
# Questions whose answer depends on how the engine breaks a tie at their LIMIT: rows tied at the
# cut-off may be in or out of it from one run to the next. The export checks for others.
AMBIGUOUS = {("SV_NETWORK", "vq_backhaul_hot_links")}  # sites tied at 78 days around the tenth place
EVAL_FRAC, SEED = 0.2, 7
MAX_ROWS = 200
TOP_N = re.compile(r"\bORDER\s+BY\s+(.+?)\s+LIMIT\s+(\d+)\s*$", re.I | re.S)
SPLITS = ("train", "eval", "unseen")


def load_spec() -> dict[str, dict]:
    spec = {}
    for path in sorted(glob.glob(os.path.join(SPEC, "*.json"))):
        with open(path, encoding="utf-8") as fh:
            spec.update(json.load(fh))
    return spec


def split_view(items: list, rng: random.Random) -> tuple[list, list]:
    """Hold out a share of one view, as split_eval.py does for one source."""
    items = items[:]
    rng.shuffle(items)
    n_eval = max(1, min(len(items) - 1, round(len(items) * EVAL_FRAC))) if len(items) > 1 else 0
    return items[:n_eval], items[n_eval:]


def benchmark_question(question: str, sql: str) -> str:
    top = TOP_N.search(sql)
    # the verified query keeps the first N rows, which the question alone does not say
    return f"{question} Show the first {top.group(2)}." if top else question


def record(e: dict, prompt: str) -> dict:
    """One example in the format of OTel's training data."""
    truth = {"question": e["asked"], "reference": e["sql"], "source": e["view"], "id": e["id"],
             "required": e["required"], "original_question": e["question"]}
    if "reference_result" in e:
        truth["reference_result"] = e["reference_result"]
    return {
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": e["sql"]}],
        "unmask": True,
        "flow": "text_to_sql",
        "source_id": f"snowtelco__{e['view']}__{e['name']}",
        "source_repo": "snowtelco",
        "source_spec_id": None,
        "source_version": None,
        "ground_truth": json.dumps(truth, ensure_ascii=False),
    }


def write_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_grpo(out_dir: str) -> int:
    """grpo_train.jsonl: the training prompts without their answers, interleaved by view, as OTel's GRPO
    recipes need (grouped rows give every completion of a step the same score). Includes the synthetic
    training examples when synthetic_train.jsonl exists."""
    rows = read_jsonl(os.path.join(out_dir, "text_to_sql_train.jsonl"))
    rows += read_jsonl(os.path.join(out_dir, "synthetic_train.jsonl"))
    by_view = collections.defaultdict(list)
    for r in rows:
        by_view[json.loads(r["ground_truth"])["source"]].append(
            {"messages": [r["messages"][0]], "ground_truth": r["ground_truth"]})
    rng = random.Random(SEED)
    queues = []
    for view in sorted(by_view):
        rng.shuffle(by_view[view])
        queues.append(by_view[view])
    interleaved = []
    while any(queues):
        for q in queues:
            if q:
                interleaved.append(q.pop())
    write_jsonl(os.path.join(out_dir, "grpo_train.jsonl"), interleaved)
    return len(interleaved)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--connection", default=os.environ.get("SNOWFLAKE_DEFAULT_CONNECTION_NAME", "default"))
    ap.add_argument("--no-answers", action="store_true", help="build the files without running the queries")
    ap.add_argument("--prompt", choices=["compact", "full"], default="compact")
    ap.add_argument("--out", default=DATA, help="folder to write to (default: data/)")
    args = ap.parse_args()

    import structural  # the catalog and the structural check of each reference against itself

    views = prompts.load_views()
    catalog = structural.build_catalog(prompts.SEMANTIC)
    spec = load_spec()
    examples, problems = [], []
    for vname, view in views.items():
        if vname in EXCLUDED_VIEWS:
            continue
        for name, question, sql in view["verified"]:
            if (vname, name) in AMBIGUOUS:
                continue
            qid = f"{vname}.{name}"  # a verified query's name is unique only within its view
            s = spec.get(qid)
            if s is None:
                problems.append(f"{qid}: no entry in spec/{vname}.json")
                continue
            if s["original"] != question:
                problems.append(f"{qid}: the view's question changed; review its spec entry")
            # a question in plain words: no item, view or schema name the model could copy
            names = [n for n in {i.split(".")[-1] for i in views[vname]["items"]} if "_" in n
                     and re.search(rf"\b{re.escape(n)}\b", s["question"], re.I)]
            if names or re.search(r"\b(SV|SID)_\w+|SEMANTIC_VIEW", s["question"]):
                problems.append(f"{qid}: the question names {names or 'a view or schema'}")
            examples.append({"view": vname, "name": name, "id": qid, "question": question, "sql": sql,
                             "asked": benchmark_question(s["question"], sql), "required": s["required"],
                             "composed": not structural.scorable(sql, catalog)})
    if problems:
        raise SystemExit("the spec does not match the views:\n  " + "\n  ".join(problems))
    ids = collections.Counter(e["id"] for e in examples)
    if max(ids.values()) > 1:
        raise SystemExit(f"verified queries named twice in one view: {[k for k, n in ids.items() if n > 1]}")

    rng = random.Random(SEED)
    split = {}
    for vname in sorted({e["view"] for e in examples}):
        in_view = [e for e in examples if e["view"] == vname]
        if vname in UNSEEN_VIEWS:
            split.update({e["id"]: "unseen" for e in in_view})
            continue
        ev, tr = split_view([e for e in in_view if not e["composed"]], rng)
        split.update({e["id"]: "eval" for e in ev})
        split.update({e["id"]: "train" for e in tr + [e for e in in_view if e["composed"]]})

    for e in examples:
        view = views[e["view"]]
        e["prompt"] = (prompts.compact_prompt(view, e["asked"], e["sql"], e["id"]) if args.prompt == "compact"
                       else prompts.full_prompt(view, e["asked"]))
        leaked = [x["id"] for x in examples if x["sql"] in e["prompt"]]
        if leaked:
            raise SystemExit(f"{e['id']}: the prompt contains the SQL of {leaked}")
        if not e["composed"]:
            check = structural.compare(e["sql"], e["sql"], e["required"], catalog)
            if not check["match"]:
                raise SystemExit(f"{e['id']}: the reference does not match itself structurally: {check['reason']}")

    if not args.no_answers:
        from snowflake.connector.errors import DatabaseError

        session = analyst_session(args.connection)
        cur = session.cursor()
        started, failed = time.time(), []
        for i, e in enumerate(examples, 1):
            try:
                cur.execute(e["sql"])
            except DatabaseError as exc:
                failed.append((e["id"], str(getattr(exc, "msg", exc))[:200]))
                print(f"[{i:>3}/{len(examples)}] {e['id']:<60} ERROR", flush=True)
                continue
            columns = [c[0] for c in cur.description]
            rows = cur.fetchall()
            e["reference_result"] = normalise_result(columns, rows, MAX_ROWS)
            missing = [c for c in e["required"] if c not in columns]
            if missing:
                failed.append((e["id"], f"required columns not in the answer: {missing}"))
            else:
                # the required columns must tell the rows apart, or an answer could not say which row is which
                idx = [columns.index(c) for c in e["required"]]
                if len({tuple(r[i] for i in idx) for r in rows}) != len(rows):
                    failed.append((e["id"], f"the required columns {e['required']} do not tell its rows apart"))
            top = TOP_N.search(e["sql"])
            if top:
                # a row tied with the last one kept would make the answer depend on the engine's tie-break
                n = int(top.group(2))
                keys = [columns.index(k.split()[0].strip('"').upper()) for k in top.group(1).split(",")]
                cur.execute(e["sql"][:top.start(2)] + str(n + 1) + e["sql"][top.end(2):])
                rows = cur.fetchall()
                if len(rows) > n and all(rows[n - 1][k] == rows[n][k] for k in keys):
                    failed.append((e["id"], f"rows tied at its LIMIT {n}: add it to AMBIGUOUS"))
            print(f"[{i:>3}/{len(examples)}] {e['id']:<60} {e['reference_result']['row_count']:>6} rows", flush=True)
        session.close()
        print(f"ran {len(examples)} verified queries as {ANALYST_ROLE} on {ANALYST_WH} in {time.time() - started:.0f}s")
        if failed:
            for qid, msg in failed:
                print(f"    FAILED {qid}: {msg}")
            raise SystemExit(f"{len(failed)} verified queries failed; no files written")

    os.makedirs(args.out, exist_ok=True)
    for s in SPLITS:
        write_jsonl(os.path.join(args.out, f"text_to_sql_{s}.jsonl"), [record(e, e["prompt"]) for e in examples
                                                                     if split[e["id"]] == s])
    n_grpo = write_grpo(args.out)
    with open(os.path.join(args.out, "views.json"), "w", encoding="utf-8") as fh:
        json.dump(catalog, fh, indent=1, sort_keys=True)
        fh.write("\n")

    tokens = [prompts.estimate_tokens(e["prompt"]) for e in examples]
    counts = collections.Counter(split.values())
    summary = {
        "views": {v: {s: sum(1 for e in examples if e["view"] == v and split[e["id"]] == s) for s in SPLITS}
                  for v in sorted({e["view"] for e in examples})},
        "unseen_views": list(UNSEEN_VIEWS),
        "excluded_views": sorted(EXCLUDED_VIEWS),
        "excluded_questions": {f"{v}.{n}": "rows tied at its LIMIT" for v, n in sorted(AMBIGUOUS)},
        "always_train": sorted(e["id"] for e in examples if e["composed"]),
        "split": {"eval_fraction": EVAL_FRAC, "seed": SEED},
        "prompt": {"kind": args.prompt, "budget_tokens": prompts.COMPACT_TOKENS if args.prompt == "compact" else None,
                   "estimated_tokens": {"min": min(tokens), "median": int(statistics.median(tokens)),
                                        "max": max(tokens)}},
        "reference_answers": not args.no_answers,
        "examples": {s: counts[s] for s in SPLITS},
        "grpo_rows": n_grpo,
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    print(f"wrote {counts['train']} training, {counts['eval']} evaluation and {counts['unseen']} unseen-view "
          f"examples ({args.prompt} prompts, {min(tokens)} to {max(tokens)} tokens estimated) and {n_grpo} GRPO "
          f"rows to {os.path.relpath(args.out, REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
