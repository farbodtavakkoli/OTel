#!/usr/bin/env python3
"""Generate synthetic text-to-SQL training and evaluation data from the SnowTelco semantic views.

Usage:
    python generate_synthetic.py --connection <name> [--train-per-view 220] [--unseen-per-view 50]
                                 [--writer gemma-4-31b] [--judge gemma-4-26b-a4b]
                                 [--eval-judge gemma-4-31b] [--threads 8]

For each view it samples queries the way analysts ask them: a breakdown, a trend, a two-way table, a
top N, a one-row total or a filtered breakdown, built from one table's metrics and the dimensions that
table reaches through the view's relationships, with filter values taken from the data. Each query runs on
the install as the read-only SID_ANALYST role and is kept when it returns 1 to 60 rows with at least one
non-zero metric and, for a top N, no tie at its cut-off. A model (--writer) writes the question each query
answers, stating every output, filter, period and grouping; a second model (--judge) checks that the
question asks for exactly what the query returns, and an evaluation question must satisfy a third check
(--eval-judge) too. A question a judge rejects is dropped. A query that would count as a correct answer to
a curated evaluation question is dropped too, so no synthetic training example is an evaluation question in
disguise.

The defaults are Gemma models, the family OTel's 31B model is built on: data written by a model is subject
to that model's terms, and some providers' terms forbid using their outputs to train other models.

Splits: a combination of metrics and dimensions is in one split only, so no evaluation question shares
one with a training question. From the seen views, 15% of the combinations go to synthetic_eval and the
rest to synthetic_train; the unseen views (SV_DIGITAL, SV_PARTNERS, SV_RISK) give synthetic_unseen only.
Every answer requires all of its columns, since each question asks for them.

Every query, question and verdict is cached in runs/synthetic/cache.jsonl, so a run that stops resumes
without paying twice, and a run with the same settings rebuilds the same files. Writes
data/synthetic_train.jsonl, synthetic_eval.jsonl and synthetic_unseen.jsonl, adds the training examples to
data/grpo_train.jsonl and records the run in data/summary.json. AI_COMPLETE bills AI credits per token.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import random
import re
import sys
import threading
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import export_benchmark as ex  # noqa: E402
import prompts  # noqa: E402
from snowtelco_sql import Sessions, normalise_result, normalise_value  # noqa: E402

CACHE = os.path.join(HERE, "runs", "synthetic", "cache.jsonl")
EVAL_SHARE = 15                 # per cent of the seen views' combinations held out
MAX_ROWS_KEPT, MAX_GROUPS = 60, 40
YEARS = (2025, 2026)
MONTHS = ("2025-06", "2025-12", "2026-03", "2026-10")
TEMPLATES = {"breakdown": 3, "trend": 3, "two_way": 2, "top_n": 1.5, "total": 1, "filtered": 2}
ID_LIKE = re.compile(r"(_id|_number|_date|_day|_hour|_time|_at|_from|_to|_start|_end|_text|_description)$")

WRITER_SQL = ("SELECT AI_COMPLETE(model => %s, prompt => %s, model_parameters => PARSE_JSON(%s), "
              "response_format => TYPE OBJECT(question STRING), show_details => TRUE)")
JUDGE_SQL = ("SELECT AI_COMPLETE(model => %s, prompt => %s, model_parameters => PARSE_JSON(%s), "
             "response_format => TYPE OBJECT(outputs_not_asked ARRAY(STRING), filters_not_stated ARRAY(STRING), "
             "asked_but_not_returned ARRAY(STRING), faithful BOOLEAN), show_details => TRUE)")

WRITER_PROMPT = """You write questions for a text-to-SQL benchmark about SnowTelco, a fictional telecom operator in Portugal. {period}

This query, on the semantic view {view}, answers one question:

{sql}

What it returns, one row {per_row}:
{outputs}
{filters}
Write that question, in English, as a business user would ask it, so that someone who reads only the question would write this query. The question must:
- ask for every output listed, in plain words, never with the names in the query;
- state every filter and period, in plain words (Portuguese values may be quoted as they are);
- say what each row is for, such as "by segment" or "each month of 2025";
- ask for nothing the query does not return, and not mention SQL, views, tables or columns;
- not say how the rows are ordered, unless the query keeps only its first rows.
{top_n}
Some questions of the benchmark, for the style:
{examples}"""

JUDGE_PROMPT = """You check questions for a text-to-SQL benchmark about SnowTelco, a fictional telecom operator in Portugal. {period}

The query, on the semantic view {view}:

{sql}

What it returns, one row {per_row}:
{outputs}
{filters}
The question written for it: {question}

Check the question against the query, item by item:
- outputs_not_asked: each output listed above that the question does not ask for, in its words or in other words;
- filters_not_stated: each filter or period of the query that the question does not state, and the grouping if the question does not say how the rows are split;
- asked_but_not_returned: anything the question asks for that the query does not return, or a meaning that differs from the output's description (a count asked as an amount, a share as a number);
- when the query keeps only its first rows, the question must ask for the highest or lowest as the query orders them and say how many: if not, add that to filters_not_stated.
Paraphrased names and values are fine. faithful is true only when all three lists are empty."""


class Cache:
    def __init__(self, path: str):
        self.path, self.lock, self.data = path, threading.Lock(), collections.defaultdict(dict)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        r = json.loads(line)
                        self.data[r["kind"]][r["key"]] = r["value"]

    def get(self, kind: str, key: str):
        return self.data[kind].get(key)

    def put(self, kind: str, key: str, value) -> None:
        with self.lock:
            self.data[kind][key] = value
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"kind": kind, "key": key, "value": value}, ensure_ascii=False, default=str) + "\n")


def literal(v) -> str:
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, (int, float)):
        return str(v)
    return "'" + str(v).replace("'", "''") + "'"


def short(name: str) -> str:
    return name.split(".")[-1]


def build_sql(fqn: str, metrics: list, dims: list, filters: list, order: str | None, limit: int | None) -> str:
    sql = f"SELECT * FROM SEMANTIC_VIEW({fqn}"
    if metrics:
        sql += " METRICS " + ", ".join(metrics)
    if dims:
        sql += " DIMENSIONS " + ", ".join(dims)
    if filters:
        sql += " WHERE " + " AND ".join(f"{d} = {literal(v)}" for d, v in filters)
    sql += ")"
    if order:
        sql += f" ORDER BY {order}"
    if limit:
        sql += f" LIMIT {limit}"
    return sql


class ViewSampler:
    def __init__(self, view: dict, values: dict):
        self.view, self.values = view, values  # values: dimension -> distinct values (None when too many)
        items = view["items"]
        self.metrics_of = collections.defaultdict(list)
        for n, i in items.items():
            if i["kind"] == "METRICS":
                self.metrics_of[i["table"]].append(n)  # table None: the view's derived metrics
        refs = collections.defaultdict(set)
        for a, _, b in view["relationships"]:
            refs[a].add(b)
        self.reach = {}
        for t in {i["table"] for i in items.values()}:
            seen, todo = {t}, [t]
            while todo:
                for b in refs.get(todo.pop(), ()):
                    if b not in seen:
                        seen.add(b)
                        todo.append(b)
            self.reach[t] = seen
        # the view's derived metrics have no table: any dimension may suit them, and the query tells
        self.reach[None] = {i["table"] for i in items.values()}
        self.dims = [n for n, i in items.items() if i["kind"] == "DIMENSIONS"]

    def groupable(self, table, low: int, high: int) -> list[str]:
        """Dimensions the table reaches with between low and high distinct values, outside the time tables."""
        tables = self.reach[table]
        return [d for d in self.dims if self.view["items"][d]["table"] in tables
                and self.view["items"][d]["table"] not in prompts.TIME_TABLES and not ID_LIKE.search(short(d))
                and self.values.get(d) is not None and low <= len(self.values[d]) <= high]

    def has_months(self, table) -> bool:
        return "months" in self.reach[table] and "months.month_label" in self.view["items"]

    def sample(self, rng: random.Random) -> dict | None:
        tables = [t for t in self.metrics_of if self.metrics_of[t]]
        table = rng.choices(tables, weights=[len(self.metrics_of[t]) * (0.3 if t is None else 1) for t in tables])[0]
        pool = self.metrics_of[table]
        kind = rng.choices(list(TEMPLATES), weights=list(TEMPLATES.values()))[0]
        metrics = rng.sample(pool, min(len(pool), rng.choice((1, 1, 2, 2, 3))))
        months = self.has_months(table)
        dims, filters, order, limit = [], [], None, None
        year = (("months.year", rng.choice(YEARS)),) if months and "months.year" in self.view["items"] else ()
        if kind == "breakdown" or kind == "filtered":
            cats = self.groupable(table, 2, 30)
            if not cats:
                return None
            dims = [rng.choice(cats)]
            if kind == "filtered":
                others = [d for d in self.groupable(table, 2, MAX_GROUPS) if d != dims[0]]
                if not others:
                    return None
                f = rng.choice(others)
                value = rng.choice([v for v in self.values[f] if v is not None and len(str(v)) <= 60] or [None])
                if value is None:
                    return None
                filters.append((f, value))
            if year and rng.random() < 0.6:
                filters.append(year[0])
            order = f"{short(metrics[0])} DESC"
        elif kind == "trend":
            if not months:
                return None
            if rng.random() < 0.5 and "months.quarter" in self.view["items"]:
                dims = ["months.quarter"]
            else:
                dims = ["months.month_label"]
                if year:
                    filters.append(year[0])
            order = short(dims[0])
        elif kind == "two_way":
            cats = self.groupable(table, 2, 6)
            if not cats or not months or "months.quarter" not in self.view["items"]:
                return None
            dims = ["months.quarter", rng.choice(cats)]
            if year:
                filters.append(year[0])
            order = f"quarter, {short(dims[1])}"
        elif kind == "top_n":
            cats = self.groupable(table, 12, 10_000) + [d for d in self.dims if self.values.get(d) is None
                                                        and self.view["items"][d]["table"] in self.reach[table]
                                                        and not ID_LIKE.search(short(d))]
            if not cats:
                return None
            dims, limit = [rng.choice(cats)], rng.choice((5, 10))
            order = f"{short(metrics[0])} DESC"
            if year and rng.random() < 0.6:
                filters.append(year[0])
        else:  # total
            if not months:
                return None
            filters.append(("months.month_label", rng.choice(MONTHS)) if rng.random() < 0.5 else year[0] if year
                           else ("months.month_label", rng.choice(MONTHS)))
        return {"metrics": metrics, "dims": dims, "filters": filters, "order": order, "limit": limit, "kind": kind,
                "sql": build_sql(self.view["fqn"], metrics, dims, filters, order, limit)}


def describe(view: dict, cand: dict, n_rows: int) -> dict:
    items = view["items"]
    outputs = [f"- {short(n).upper()}: {items[n]['note'] or short(n).replace('_', ' ')}"
               for n in cand["metrics"] + cand["dims"]]
    filters = [f"- {d} = {literal(v)}: {items[d]['note'] or short(d).replace('_', ' ')}" for d, v in cand["filters"]]
    per_row = ("for each " + " and ".join(short(d).replace("_", " ") for d in cand["dims"])) if cand["dims"] else "in all"
    return {"outputs": "\n".join(outputs),
            "filters": ("Filters:\n" + "\n".join(filters) + "\n") if filters else "No filters.\n",
            "per_row": per_row, "rows": n_rows}


def faithful(answer: dict) -> bool:
    """A judge's verdict counts only when it lists no problem, whatever its faithful flag says."""
    return bool(answer.get("faithful")) and not any(
        answer.get(k) for k in ("outputs_not_asked", "filters_not_stated", "asked_but_not_returned"))


def null_group(cand: dict) -> bool:
    """Whether the answer has a row for no value of a dimension it groups by.

    The writer names a dimension's values, "each roaming zone ('UE/EEE' or 'Fora da UE/EEE')", and the
    answer also has a row for the dealers with no zone, so a model that keeps only the named values is
    marked wrong for following the question. Such questions are left out."""
    dims = {short(d).upper() for d in cand["dims"]}
    idx = [i for i, c in enumerate(cand["columns"]) if c in dims]
    return any(row[i] is None for row in cand["result"]["rows"] for i in idx)


STOCK = re.compile(r"at the month end|in the month\b", re.I)
SAYS_SO = re.compile(r"added over the months|one month at a time|over .* as a decimal|share|rate", re.I)
ONE_MONTH = ("months.month", "months.month_label")


def summed_stock(cand: dict, view: dict) -> bool:
    """Whether the answer adds up a month-end count over several months.

    Some counts are of a monthly table, such as the customers consenting at each month end, and the view
    sums them over the months it reads: over a quarter, that is customer-months, not customers. A question
    asks for the customers, so the reference would be wrong for most readers. Such a count is kept only
    when the query reads one month at a time, by its grouping or its filter."""
    items = view["items"]
    stock = [m for m in cand["metrics"] if (items[m]["table"] or "").endswith("_months")
             and STOCK.search(items[m]["note"] or "") and not SAYS_SO.search(items[m]["note"] or "")]
    one_month = any(d in ONE_MONTH for d in cand["dims"]) or any(d in ONE_MONTH for d, _ in cand["filters"])
    return bool(stock) and not one_month


def cortex_json(cur, sql: str, model: str, prompt: str) -> dict:
    raw = cur.execute(sql, (model, prompt, json.dumps({"temperature": 0, "max_tokens": 300}))).fetchone()[0]
    out = json.loads(raw) if isinstance(raw, str) else raw
    message = out["structured_output"][0]["raw_message"]
    usage = out.get("usage") or {}
    return {"answer": json.loads(message) if isinstance(message, str) else message,
            "tokens": [usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--connection", default=os.environ.get("SNOWFLAKE_DEFAULT_CONNECTION_NAME", "default"))
    ap.add_argument("--train-per-view", type=int, default=220)
    ap.add_argument("--unseen-per-view", type=int, default=50)
    ap.add_argument("--writer", default="gemma-4-31b")
    ap.add_argument("--judge", default="gemma-4-26b-a4b")
    ap.add_argument("--eval-judge", default="gemma-4-31b", help="second judge for evaluation questions")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=ex.SEED)
    args = ap.parse_args()

    import structural

    views = {n: v for n, v in prompts.load_views().items() if n not in ex.EXCLUDED_VIEWS}
    catalog = structural.load_catalog()
    cache, sessions = Cache(CACHE), Sessions(args.connection)
    curated = {}
    for split in ("eval", "unseen", "train"):
        for r in ex.read_jsonl(os.path.join(ex.DATA, f"text_to_sql_{split}.jsonl")):
            t = json.loads(r["ground_truth"])
            curated.setdefault(t["source"], []).append((split, t))
    if not curated:
        raise SystemExit("run export_benchmark.py first: the curated files are the writer's examples and the dedup set")
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.threads)
    tokens, token_lock = collections.Counter(), threading.Lock()
    started = time.time()

    def distinct(dim: str, fqn: str):
        hit = cache.get("dim", f"{fqn}|{dim}")
        if hit is not None:
            return hit["values"]
        try:
            rows = sessions.cursor().execute(f"SELECT * FROM SEMANTIC_VIEW({fqn} DIMENSIONS {dim}) LIMIT 61").fetchall()
            values = [normalise_value(r[0]) for r in rows] if len(rows) <= 60 else None
        except Exception:  # noqa: BLE001 - a dimension that cannot be listed alone is simply not used
            values = None
        cache.put("dim", f"{fqn}|{dim}", {"values": values})
        return values

    def execute(sql: str) -> dict:
        hit = cache.get("exec", sql)
        if hit is not None:
            return hit
        from snowflake.connector.errors import DatabaseError

        cur = sessions.cursor()
        try:
            cur.execute(sql)
            rows = cur.fetchmany(MAX_ROWS_KEPT + 1)
            columns = [c[0] for c in cur.description]
            value = {"ok": True, "columns": columns, "result": normalise_result(columns, rows, 200)}
            top = re.search(r"\bLIMIT\s+(\d+)\s*$", sql)
            if top and len(rows) == int(top.group(1)):
                n = int(top.group(1))
                more = cur.execute(sql[:top.start(1)] + str(n + 1)).fetchall()
                key = columns.index(re.search(r"ORDER BY (\w+)", sql).group(1).upper())
                value["tie"] = len(more) > n and more[n - 1][key] == more[n][key]
        except DatabaseError as exc:
            value = {"ok": False, "error": str(getattr(exc, "msg", exc))[:200]}
        cache.put("exec", sql, value)
        return value

    def ask(kind: str, key: str, sql: str, model: str, prompt: str) -> dict:
        hit = cache.get(kind, key)
        if hit is not None:
            return hit
        try:
            value = cortex_json(sessions.cursor(), sql, model, prompt)
        except Exception as exc:  # noqa: BLE001 - recorded, and the candidate is dropped
            value = {"error": str(getattr(exc, "msg", exc))[:200]}
        cache.put(kind, key, value)
        return value

    accepted = {"synthetic_train": [], "synthetic_eval": [], "synthetic_unseen": []}
    stats = collections.Counter()
    for vname, view in views.items():
        unseen = vname in ex.UNSEEN_VIEWS
        target = args.unseen_per_view if unseen else round(args.train_per_view / (1 - EVAL_SHARE / 100))
        dims = [n for n, i in view["items"].items() if i["kind"] == "DIMENSIONS"]
        values = dict(zip(dims, pool.map(lambda d: distinct(d, view["fqn"]), dims)))
        sampler = ViewSampler(view, values)
        rng = random.Random(zlib.crc32(f"{args.seed}|{vname}".encode()))
        refs = [(t["reference"], t.get("required")) for split, t in curated.get(vname, []) if split in ("eval", "unseen")]
        candidates, seen, attempts = [], set(), 0
        while len(candidates) < target * 2 and attempts < target * 12:
            attempts += 1
            cand = sampler.sample(rng)
            if cand is None or cand["sql"] in seen:
                continue
            seen.add(cand["sql"])
            candidates.append(cand)
        results = list(pool.map(lambda c: execute(c["sql"]), candidates))
        valid = []
        for cand, res in zip(candidates, results):
            stats["candidates"] += 1
            if not res["ok"]:
                stats["query failed"] += 1
                continue
            r = res["result"]
            metric_idx = [i for i, c in enumerate(res["columns"]) if c in {short(m).upper() for m in cand["metrics"]}]
            nonzero = any(row[i] not in (None, 0) for row in r["rows"] for i in metric_idx)
            if not 1 <= r["row_count"] <= MAX_ROWS_KEPT or not nonzero or res.get("tie"):
                stats["rows out of range, all zero or tied"] += 1
                continue
            if cand["dims"] and r["row_count"] == 1:
                stats["a grouping with one row"] += 1  # a filter fixes the grouping: not a real breakdown
                continue
            if any(structural.compare(cand["sql"], ref, req, catalog)["match"] for ref, req in refs):
                stats["same as a curated evaluation question"] += 1
                continue
            cand["result"], cand["columns"] = r, res["columns"]
            valid.append(cand)
        # one split per combination of metrics and dimensions
        for cand in valid:
            combo = f"{vname}|{sorted(cand['metrics'])}|{sorted(cand['dims'])}"
            cand["split"] = ("synthetic_unseen" if unseen else
                             "synthetic_eval" if zlib.crc32(combo.encode()) % 100 < EVAL_SHARE else "synthetic_train")
        rng.shuffle(valid)
        quota = {"synthetic_unseen": args.unseen_per_view, "synthetic_train": args.train_per_view,
                 "synthetic_eval": target - args.train_per_view}
        # style examples: the view's curated training questions; a held-out view shows none of its own
        examples = ([t["question"] for split, t in curated.get(vname, []) if split == "train"]
                    or [t["question"] for v in sorted(curated) for split, t in curated[v] if split == "train"])

        def write_and_judge(cand: dict) -> dict:
            d = describe(view, cand, cand["result"]["row_count"])
            ex_rng = random.Random(zlib.crc32(cand["sql"].encode()))
            shown = "\n".join(f"- {q}" for q in ex_rng.sample(examples, min(3, len(examples))))
            top_n = ("The query keeps only the rows with the highest values of its first output: ask for those, "
                     "without saying how many rows (the benchmark adds that).") if cand["limit"] else ""
            w = ask("write", f"{args.writer}|{cand['sql']}", WRITER_SQL, args.writer, WRITER_PROMPT.format(
                period=prompts.DATA_PERIOD, view=vname, sql=cand["sql"], top_n=top_n, examples=shown, **d))
            if "answer" not in w or not str(w["answer"].get("question", "")).strip():
                return {"cand": cand, "status": "writer failed"}
            question = " ".join(str(w["answer"]["question"]).split())
            asked = ex.benchmark_question(question, cand["sql"])
            # every question is judged; an evaluation question must also satisfy a second judge
            judges = [args.judge] + ([args.eval_judge] if cand["split"] != "synthetic_train" else [])
            verdicts = []
            for judge in judges:
                j = ask("judge", f"{judge}|{cand['sql']}|{asked}", JUDGE_SQL, judge, JUDGE_PROMPT.format(
                    period=prompts.DATA_PERIOD, view=vname, sql=cand["sql"], question=asked, **d))
                if "answer" not in j:
                    return {"cand": cand, "status": "judge failed"}
                verdicts.append(j)
                if not faithful(j["answer"]):
                    break
            with token_lock:
                for k, v in [("writer_tokens", w["tokens"])] + [("judge_tokens", j["tokens"]) for j in verdicts]:
                    tokens[f"{k}_in"] += v[0]
                    tokens[f"{k}_out"] += v[1]
            ok = len(verdicts) == len(judges) and all(faithful(j["answer"]) for j in verdicts)
            last = verdicts[-1]["answer"]
            problem = "; ".join(f"{k}: {', '.join(map(str, last.get(k) or []))}" for k in
                                ("outputs_not_asked", "filters_not_stated", "asked_but_not_returned") if last.get(k))
            return {"cand": cand, "question": question, "asked": asked, "judge": "+".join(judges),
                    "problem": problem, "status": "accepted" if ok else "rejected by the judge"}

        taken = collections.Counter()
        for split in ("synthetic_eval", "synthetic_unseen", "synthetic_train"):
            todo = [c for c in valid if c["split"] == split]
            # judge in batches until the split's quota is met, so no more calls are made than needed
            i = 0
            while taken[split] < quota[split] and i < len(todo):
                batch = todo[i:i + max(8, quota[split] - taken[split])]
                i += len(batch)
                for out in pool.map(write_and_judge, batch):
                    stats[out["status"]] += 1
                    if out["status"] == "accepted" and taken[split] < quota[split]:
                        taken[split] += 1
                        accepted[split].append((vname, out))
        print(f"{vname:<20} candidates {len(candidates):>4} valid {len(valid):>4} accepted "
              + ", ".join(f"{s[10:]} {taken[s]}" for s in ("synthetic_train", "synthetic_eval", "synthetic_unseen")
                          if taken[s]) + f" ({time.time() - started:.0f}s)", flush=True)
    pool.shutdown()
    sessions.close()

    counts = {}
    for split, rows in accepted.items():
        records, number = [], collections.Counter()
        for vname, out in sorted(rows, key=lambda x: (x[0], x[1]["cand"]["sql"])):
            number[vname] += 1  # before the check below, so every other question keeps its id
            cand = out["cand"]
            if null_group(cand):
                stats["a group with no value"] += 1
                continue
            if summed_stock(cand, views[vname]):
                stats["a month-end count added over months"] += 1
                continue
            e = {"view": vname, "name": f"syn_{number[vname]:05d}", "id": f"{vname}.syn_{number[vname]:05d}",
                 "question": out["question"], "sql": cand["sql"], "asked": out["asked"], "required": cand["columns"],
                 "reference_result": cand["result"]}
            rec = ex.record(e, prompts.compact_prompt(views[vname], e["asked"], e["sql"], e["id"]))
            truth = json.loads(rec["ground_truth"])
            truth["synthetic"] = {"template": cand["kind"], "writer": args.writer, "judge": out["judge"]}
            rec["ground_truth"] = json.dumps(truth, ensure_ascii=False)
            rec["flow"] = "text_to_sql_synthetic"
            records.append(rec)
        ex.write_jsonl(os.path.join(ex.DATA, f"{split}.jsonl"), records)
        counts[split] = len(records)
    n_grpo = ex.write_grpo(ex.DATA)

    path = os.path.join(ex.DATA, "summary.json")
    with open(path, encoding="utf-8") as fh:
        summary = json.load(fh)
    summary["synthetic"] = {"examples": counts, "writer": args.writer, "judge": args.judge,
                            "eval_judge": args.eval_judge, "seed": args.seed, "eval_share_pct": EVAL_SHARE,
                            "funnel": dict(stats), "tokens": dict(tokens)}
    summary["grpo_rows"] = n_grpo
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")
    print(f"wrote {counts} and {n_grpo} GRPO rows in {time.time() - started:.0f}s; funnel {dict(stats)}; tokens {dict(tokens)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
