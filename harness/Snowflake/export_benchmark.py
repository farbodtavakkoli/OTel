#!/usr/bin/env python3
"""Build the SnowTelco text-to-SQL benchmark from the verified queries of the semantic views.

Usage:
    python export_benchmark.py --connection <name>     # build the files and record the reference answers
    python export_benchmark.py --no-answers            # build the files without connecting

Reads the semantic views in ../../synthetic_data_generation/Snowflake/semantic/3*_sv_*.sql. Each
verified query becomes one example: its question, and its SQL as the answer. The prompt carries a
summary of the view the question is about (its tables, relationships, dimensions and metrics with
their descriptions, and its SQL-writing rules), built from the same file without the verified
queries, so no prompt holds an answer. When the SQL keeps only its first N rows (ORDER BY ...
LIMIT N), the prompt's question ends "Show the top N.", which the question alone does not say.
An example's id is its view and name, such as SV_REVENUE.vq_late_roaming.

Every view is split the way OTel's training/llm/grpo_common/split_eval.py splits its sources: 20%
held out for evaluation with seed 7, at least one question, never the whole view. SV_AI_COST is
left out: it reads the usage history of the account it runs in, not SnowTelco's data. So are the
questions in AMBIGUOUS, whose answer depends on how rows tied at their LIMIT are broken.

With a connection, each verified query is run on that install, as the read-only SID_ANALYST role,
and its answer is recorded (the first 200 rows, the row count and a fingerprint of the full
result), so a system's answers can be scored offline. A question with rows tied at its LIMIT that
is not in AMBIGUOUS stops the export, as a failing query does, and nothing is written. Writes
data/text_to_sql_train.jsonl, data/text_to_sql_eval.jsonl and data/summary.json.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SEMANTIC = os.path.join(REPO, "synthetic_data_generation", "Snowflake", "semantic")
DATA = os.path.join(HERE, "data")
sys.path.insert(0, HERE)

from snowtelco_sql import ANALYST_ROLE, ANALYST_WH, analyst_session, normalise_result  # noqa: E402

EXCLUDED_VIEWS = {"SV_AI_COST"}  # the account's own usage history, not SnowTelco's data
# Questions whose answer depends on how the engine breaks a tie at their LIMIT: rows tied at the
# cut-off may be in or out of it from one run to the next. The export checks for others.
AMBIGUOUS = {("SV_NETWORK", "vq_backhaul_hot_links")}  # sites tied at 78 days around the tenth place
EVAL_FRAC, SEED = 0.2, 7
MAX_ROWS = 200
TOP_N = re.compile(r"\bORDER\s+BY\s+(.+?)\s+LIMIT\s+(\d+)\s*$", re.I | re.S)

VQ = re.compile(r"^\s*(vq_\w+)\s+AS\s+\(\s*\n\s*QUESTION\s+'((?:[^']|'')*)'.*?\n\s*SQL\s+'((?:[^']|'')*)'", re.M | re.S)
CLAUSE = re.compile(r"^  (TABLES|RELATIONSHIPS|FACTS|DIMENSIONS|METRICS) \($", re.M)
COMMENT = re.compile(r"COMMENT\s*=\s*'((?:[^']|'')*)'", re.S)
STRING = re.compile(r"\s+'((?:[^']|'')*)'", re.S)

INSTRUCTIONS = """You write one Snowflake SQL query that answers a question about SnowTelco, a fictional telecom operator in Portugal, from the semantic view {fqn}.

Write it in this form, with names from the view below:

SELECT * FROM SEMANTIC_VIEW({fqn}
  METRICS <metric>, <metric>
  DIMENSIONS <table>.<dimension>, <table>.<dimension>
  WHERE <condition on dimensions only>)
ORDER BY <output column>

- METRICS and DIMENSIONS take the names listed below. The WHERE inside SEMANTIC_VIEW may use dimensions only, never metrics.
- Output columns are named after the metric or dimension without its table, so ORDER BY and an outer WHERE use those names.
- Text values are in Portuguese, exactly as the descriptions list them.
- Answer with the SQL only: no explanation and no code fence."""


def unquote(s: str) -> str:
    return s.replace("''", "'")


def split_items(block: str) -> list[str]:
    """The comma-separated items of a clause, ignoring commas inside quotes and parentheses."""
    items, depth, quoted, start, i = [], 0, False, 0, 0
    while i < len(block):
        c = block[i]
        if c == "'":
            if quoted and block[i + 1:i + 2] == "'":
                i += 2
                continue
            quoted = not quoted
        elif not quoted and c in "([":
            depth += 1
        elif not quoted and c in ")]":
            depth -= 1
        elif not quoted and depth == 0 and c == ",":
            items.append(block[start:i])
            start = i + 1
        i += 1
    items.append(block[start:])
    return [" ".join(x.split()) for x in items if x.strip()]


def clause_blocks(text: str) -> dict[str, str]:
    """Each clause of a CREATE SEMANTIC VIEW, as the text between its parentheses."""
    blocks = {}
    for m in CLAUSE.finditer(text):
        depth, quoted, i = 1, False, m.end()
        while depth:
            c = text[i]
            if c == "'":
                quoted = not quoted
            elif not quoted and c == "(":
                depth += 1
            elif not quoted and c == ")":
                depth -= 1
            i += 1
        blocks[m.group(1)] = text[m.end():i - 1]
    return blocks


def describe(item: str, kind: str) -> str:
    """One line of the summary: the name, and its description and allowed values when it has them."""
    name = item.split()[0]
    comment = COMMENT.search(item)
    note = unquote(comment.group(1)) if comment else ""
    if kind == "TABLES":
        return f"- {name}: {note}" if note else f"- {name}"
    if kind == "RELATIONSHIPS":
        m = re.match(r"(\w+)\s+AS\s+(\w+)\s*\(([^)]*)\)\s+REFERENCES\s+(\w+)", item)
        return f"- {m.group(2)} ({m.group(3).strip()}) references {m.group(4)}" if m else f"- {item}"
    return f"- {name}: {note}" if note else f"- {name}"


def view_summary(text: str) -> tuple[str, str]:
    """(fully qualified name, summary) of one semantic view, without its verified queries."""
    fqn = re.search(r"CREATE OR REPLACE SEMANTIC VIEW\s+([\w.]+)", text).group(1)
    body = text[:text.find("AI_VERIFIED_QUERIES")]
    blocks = clause_blocks(body)
    tail = body[body.rfind("\n  )"):]
    view_comment = COMMENT.search(tail)
    rules = re.search(r"AI_SQL_GENERATION" + STRING.pattern, tail, re.S)
    scope = re.search(r"AI_QUESTION_CATEGORIZATION" + STRING.pattern, tail, re.S)
    out = [f"Semantic view {fqn}"]
    if view_comment:
        out.append(unquote(view_comment.group(1)))
    for kind, title in (("TABLES", "Tables"), ("RELATIONSHIPS", "Relationships"),
                        ("DIMENSIONS", "Dimensions (use as <table>.<dimension>)"), ("METRICS", "Metrics")):
        if kind in blocks:
            out += ["", f"{title}:"] + [describe(item, kind) for item in split_items(blocks[kind])]
    if rules:
        out += ["", "Rules for writing SQL on this view:", unquote(rules.group(1))]
    if scope:
        out += ["", "What this view covers:", unquote(scope.group(1))]
    return fqn, "\n".join(out)


def split_view(items: list, rng: random.Random) -> tuple[list, list]:
    """Hold out a share of one view, as split_eval.py does for one source."""
    items = items[:]
    rng.shuffle(items)
    n_eval = max(1, min(len(items) - 1, round(len(items) * EVAL_FRAC))) if len(items) > 1 else 0
    return items[:n_eval], items[n_eval:]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--connection", default=os.environ.get("SNOWFLAKE_DEFAULT_CONNECTION_NAME", "default"))
    ap.add_argument("--no-answers", action="store_true", help="build the files without running the queries")
    args = ap.parse_args()

    examples, summaries = [], {}
    for path in sorted(glob.glob(os.path.join(SEMANTIC, "3*_sv_*.sql"))):
        text = open(path, encoding="utf-8").read()
        fqn, summary = view_summary(text)
        view = fqn.split(".")[-1]
        if view in EXCLUDED_VIEWS:
            continue
        summaries[view] = summary
        for name, question, sql in VQ.findall(text):
            if (view, name) not in AMBIGUOUS:
                examples.append({"view": view, "fqn": fqn, "name": name, "question": unquote(question),
                                 "sql": unquote(sql)})
    if not examples:
        raise SystemExit(f"no verified queries found in {SEMANTIC}")
    seen = collections.Counter((e["view"], e["name"]) for e in examples)
    if max(seen.values()) > 1:
        raise SystemExit(f"verified queries named twice in one view: {[k for k, n in seen.items() if n > 1]}")

    rng = random.Random(SEED)
    split = {}
    for view in sorted({e["view"] for e in examples}):
        ev, tr = split_view([e for e in examples if e["view"] == view], rng)
        split.update({(e["view"], e["name"]): "eval" for e in ev})
        split.update({(e["view"], e["name"]): "train" for e in tr})

    for e in examples:
        question = e["question"]
        top = TOP_N.search(e["sql"])
        if top:
            # the verified query keeps the first N rows, which the question alone does not say
            question += f" Show the top {top.group(2)}."
        prompt = INSTRUCTIONS.format(fqn=e["fqn"]) + "\n\n" + summaries[e["view"]] + "\n\nQuestion: " + question
        leaked = [x["name"] for x in examples if x["sql"] in prompt]
        if leaked:
            raise SystemExit(f"{e['name']}: the prompt contains the SQL of {leaked}")
        e["prompt"] = prompt

    if not args.no_answers:
        from snowflake.connector.errors import DatabaseError

        session = analyst_session(args.connection)
        cur = session.cursor()
        started, failed = time.time(), []
        for i, e in enumerate(examples, 1):
            try:
                cur.execute(e["sql"])
            except DatabaseError as exc:
                failed.append((e["view"], e["name"], str(getattr(exc, "msg", exc))[:200]))
                print(f"[{i:>3}/{len(examples)}] {e['view']:<20} {e['name']:<40} ERROR", flush=True)
                continue
            columns = [c[0] for c in cur.description]
            e["reference_result"] = normalise_result(columns, cur.fetchall(), MAX_ROWS)
            top = TOP_N.search(e["sql"])
            if top:
                # a row tied with the last one kept would make the answer depend on the engine's tie-break
                n = int(top.group(2))
                keys = [columns.index(k.split()[0].strip('"').upper()) for k in top.group(1).split(",")]
                cur.execute(e["sql"][:top.start(2)] + str(n + 1) + e["sql"][top.end(2):])
                rows = cur.fetchall()
                if len(rows) > n and all(rows[n - 1][k] == rows[n][k] for k in keys):
                    failed.append((e["view"], e["name"], f"rows tied at its LIMIT {n}: add it to AMBIGUOUS"))
            print(f"[{i:>3}/{len(examples)}] {e['view']:<20} {e['name']:<40} {e['reference_result']['row_count']:>6} rows",
                  flush=True)
        session.close()
        print(f"ran {len(examples)} verified queries as {ANALYST_ROLE} on {ANALYST_WH} in {time.time() - started:.0f}s")
        if failed:
            for view, name, msg in failed:
                print(f"    FAILED {view} {name}: {msg}")
            raise SystemExit(f"{len(failed)} verified queries failed; no files written")

    os.makedirs(DATA, exist_ok=True)
    counts = {"train": 0, "eval": 0}
    files = {s: open(os.path.join(DATA, f"text_to_sql_{s}.jsonl"), "w", encoding="utf-8") for s in counts}
    for e in examples:
        s = split[(e["view"], e["name"])]
        # a verified query's name is unique only within its view, so the id carries the view
        truth = {"question": e["question"], "reference": e["sql"], "source": e["view"], "id": f"{e['view']}.{e['name']}"}
        if "reference_result" in e:
            truth["reference_result"] = e["reference_result"]
        record = {
            "messages": [{"role": "user", "content": e["prompt"]}, {"role": "assistant", "content": e["sql"]}],
            "unmask": True,
            "flow": "text_to_sql",
            "source_id": f"snowtelco__{e['view']}__{e['name']}",
            "source_repo": "snowtelco",
            "source_spec_id": None,
            "source_version": None,
            "ground_truth": json.dumps(truth, ensure_ascii=False),
        }
        files[s].write(json.dumps(record, ensure_ascii=False) + "\n")
        counts[s] += 1
    for f in files.values():
        f.close()

    summary = {
        "views": {v: {"train": sum(1 for e in examples if e["view"] == v and split[(v, e["name"])] == "train"),
                      "eval": sum(1 for e in examples if e["view"] == v and split[(v, e["name"])] == "eval")}
                  for v in sorted(summaries)},
        "excluded_views": sorted(EXCLUDED_VIEWS),
        "excluded_questions": {f"{v}.{n}": "rows tied at its LIMIT" for v, n in sorted(AMBIGUOUS)},
        "split": {"eval_fraction": EVAL_FRAC, "seed": SEED},
        "reference_answers": not args.no_answers,
        "examples": counts,
    }
    with open(os.path.join(DATA, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    print(f"wrote {counts['train']} training and {counts['eval']} evaluation examples to {os.path.relpath(DATA, REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
