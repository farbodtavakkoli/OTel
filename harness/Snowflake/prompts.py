"""Prompts for the SnowTelco benchmark: the instructions, the semantic view a question is about, and the question.

Two forms share the instructions and the question:
- full: the whole view, with every table, relationship, dimension and metric and its description, the view's
  rules for writing SQL and what it covers. The largest view's prompt is about 15,600 tokens.
- compact: a prompt that fits OTel's training recipes (a 4,096-token sequence) and an 8,192-token server.
  It lists the tables and relationships of the items it shows, the view's time dimensions, every dimension
  and metric the reference query uses, and as many of the view's other items as the budget allows,
  chosen the same way each time, most alike first. It also keeps the sentences of the view's rules that
  name a listed item. What the answer needs is always listed, so a compact prompt tests choosing among
  the listed items, not finding them in the whole view.

Neither holds a verified query: the views' verified queries are the benchmark's answers.
"""
from __future__ import annotations

import glob
import os
import random
import re
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
# The semantic view files the benchmark was built from: those of release V3.1, pinned in views/ so that a later
# release of synthetic_data_generation/Snowflake does not change its prompts or its catalog. To build a benchmark
# for your own install, point this at ../../synthetic_data_generation/Snowflake/semantic and run export_benchmark.py.
SEMANTIC = os.path.join(HERE, "views")

CLAUSE = re.compile(r"^  (TABLES|RELATIONSHIPS|FACTS|DIMENSIONS|METRICS) \($", re.M)
COMMENT = re.compile(r"COMMENT\s*=\s*'((?:[^']|'')*)'", re.S)
STRING = re.compile(r"\s+'((?:[^']|'')*)'", re.S)
VQ = re.compile(r"^\s*(vq_\w+)\s+AS\s+\(\s*\n\s*QUESTION\s+'((?:[^']|'')*)'.*?\n\s*SQL\s+'((?:[^']|'')*)'", re.M | re.S)
RELATIONSHIP = re.compile(r"(\w+)\s+AS\s+(\w+)\s*\(([^)]*)\)\s+REFERENCES\s+(\w+)")
SENTENCE = re.compile(r"(?<=[.;])\s+(?=[A-Z(])")
TIME_TABLES = ("months", "days")

COMPACT_TOKENS = 3300   # leaves room in a 4,096-token sequence for the answer and the chat template
CHARS_PER_TOKEN = 3.3   # measured 3.5 on these prompts with Gemma's tokenizer; rounded down to be safe
NOTE_CHARS = 160        # descriptions in a compact prompt are cut to this length, the same for every item

DATA_PERIOD = ("The data covers 1 October 2024 to 23 November 2026. November 2026 is the latest month and is "
               "partial; October 2026 is the latest complete month. \"Now\", \"today\" and \"the end of the "
               "data\" mean 23 November 2026.")

INSTRUCTIONS = """You write one Snowflake SQL query that answers a question about SnowTelco, a fictional telecom operator in Portugal, from the semantic view {fqn}.

Write it in this form, with names from the view below:

SELECT * FROM SEMANTIC_VIEW({fqn}
  METRICS <metric>, <metric>
  DIMENSIONS <table>.<dimension>, <table>.<dimension>
  WHERE <condition on dimensions only>)
ORDER BY <output column>

- METRICS and DIMENSIONS take the names listed below. The WHERE inside SEMANTIC_VIEW may use dimensions only, never metrics.
- Output columns are named after the metric or dimension without its table, so ORDER BY and an outer WHERE use those names.
- When the question asks for the first N rows, order them as it says and end with LIMIT N.
- Text values are in Portuguese, exactly as the descriptions list them.
- {period}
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


def note_of(item: str) -> str:
    comment = COMMENT.search(item)
    return " ".join(unquote(comment.group(1)).split()) if comment else ""


def parse_view(text: str) -> dict:
    """A semantic view's definition: its tables, relationships, items, rules and verified queries."""
    fqn = re.search(r"CREATE OR REPLACE SEMANTIC VIEW\s+([\w.]+)", text).group(1)
    body = text[:text.find("AI_VERIFIED_QUERIES")]
    blocks = clause_blocks(body)
    tail = body[body.rfind("\n  )"):]
    view_comment = COMMENT.search(tail)
    rules = re.search(r"AI_SQL_GENERATION" + STRING.pattern, tail, re.S)
    scope = re.search(r"AI_QUESTION_CATEGORIZATION" + STRING.pattern, tail, re.S)
    view = {
        "fqn": fqn, "name": fqn.split(".")[-1],
        "comment": " ".join(unquote(view_comment.group(1)).split()) if view_comment else "",
        "tables": [], "relationships": [], "items": {},
        "rules": unquote(rules.group(1)) if rules else "",
        "scope": unquote(scope.group(1)) if scope else "",
        "verified": [(n, unquote(q), unquote(s)) for n, q, s in VQ.findall(text)],
    }
    for item in split_items(blocks.get("TABLES", "")):
        view["tables"].append((item.split()[0], note_of(item)))
    for item in split_items(blocks.get("RELATIONSHIPS", "")):
        m = RELATIONSHIP.match(item)
        if m:
            view["relationships"].append((m.group(2), m.group(3).strip(), m.group(4)))
    for kind in ("FACTS", "DIMENSIONS", "METRICS"):
        for item in split_items(blocks.get(kind, "")):
            name = item.split()[0]
            view["items"][name] = {"kind": kind, "table": name.split(".")[0] if "." in name else None,
                                   "note": note_of(item)}
    return view


def load_views(semantic_dir: str = SEMANTIC) -> dict[str, dict]:
    views = {}
    for path in sorted(glob.glob(os.path.join(semantic_dir, "3*_sv_*.sql"))):
        with open(path, encoding="utf-8") as fh:
            view = parse_view(fh.read())
        views[view["name"]] = view
    return views


def estimate_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN) + 1


def used_items(view: dict, sql: str) -> set[str]:
    """The view's items a query names, qualified or not; an ambiguous short name counts every match."""
    code = re.sub(r"'(?:[^']|'')*'", "''", sql.lower())
    short = {}
    for name in view["items"]:
        short.setdefault(name.split(".")[-1], []).append(name)
    found = set()
    for m in re.finditer(r"\b([a-z_][a-z0-9_]*)(?:\.([a-z_][a-z0-9_]*))?\b", code):
        if m.group(2) and f"{m.group(1)}.{m.group(2)}" in view["items"]:
            found.add(f"{m.group(1)}.{m.group(2)}")
        elif not m.group(2) and m.group(1) in short:
            found.update(short[m.group(1)])
        elif m.group(2) and m.group(2) in short:
            found.update(n for n in short[m.group(2)] if n.split(".")[0] == m.group(1) or "." not in n)
    return found


def instructions(view: dict) -> str:
    return INSTRUCTIONS.format(fqn=view["fqn"], period=DATA_PERIOD)


def full_prompt(view: dict, question: str) -> str:
    out = [instructions(view), "", f"Semantic view {view['fqn']}"]
    if view["comment"]:
        out.append(view["comment"])
    out += ["", "Tables:"] + [f"- {t}: {n}" if n else f"- {t}" for t, n in view["tables"]]
    if view["relationships"]:
        out += ["", "Relationships:"] + [f"- {a} ({c}) references {b}" for a, c, b in view["relationships"]]
    for kind, title in (("DIMENSIONS", "Dimensions (use as <table>.<dimension>)"), ("METRICS", "Metrics")):
        rows = [f"- {n}: {i['note']}" if i["note"] else f"- {n}" for n, i in view["items"].items() if i["kind"] == kind]
        if rows:
            out += ["", f"{title}:"] + rows
    if view["rules"]:
        out += ["", "Rules for writing SQL on this view:", view["rules"]]
    if view["scope"]:
        out += ["", "What this view covers:", view["scope"]]
    return "\n".join(out + ["", f"Question: {question}"])


def _cut(note: str) -> str:
    return note if len(note) <= NOTE_CHARS else note[:NOTE_CHARS - 1].rstrip() + "…"


def _render_compact(view: dict, question: str, names: list[str], sentences: list[str]) -> str:
    listed = set(names)
    tables = {view["items"][n]["table"] for n in names if view["items"][n]["table"]}
    out = [instructions(view), "", f"Semantic view {view['fqn']} (only part of the view is shown)"]
    if view["comment"]:
        out.append(_cut(view["comment"]))
    rows = [f"- {t}: {_cut(n)}" if n else f"- {t}" for t, n in view["tables"] if t in tables]
    out += ["", "Tables:"] + rows
    rels = [f"- {a} ({c}) references {b}" for a, c, b in view["relationships"] if a in tables and b in tables]
    if rels:
        out += ["", "Relationships:"] + rels
    for kind, title in (("DIMENSIONS", "Dimensions (use as <table>.<dimension>)"), ("METRICS", "Metrics")):
        lines = [f"- {n}: {_cut(i['note'])}" if i["note"] else f"- {n}"
                 for n, i in sorted(view["items"].items()) if i["kind"] == kind and n in listed]
        if lines:
            out += ["", f"{title}:"] + lines
    if sentences:
        out += ["", "Rules for writing SQL on this view (the parts about the items above):", " ".join(sentences)]
    return "\n".join(out + ["", f"Question: {question}"])


def _rule_sentences(view: dict, names: set[str]) -> list[str]:
    """The rule sentences that name one of the items or tables, and the short ones that name none."""
    words = {n.split(".")[-1] for n in names} | {view["items"][n]["table"] for n in names if view["items"][n]["table"]}
    keep = []
    for s in SENTENCE.split(view["rules"]):
        named = set(re.findall(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", s))
        if named & words or (not named and len(s) < 200):
            keep.append(s)
    return keep


def compact_prompt(view: dict, question: str, sql: str, key: str, budget: int = COMPACT_TOKENS) -> str:
    """The compact prompt for one question: what its answer uses, the time dimensions, the rule sentences
    about them, and as many of the view's other items as fit, the same ones each time for the same key."""
    needed = used_items(view, sql)
    time_dims = {n for n, i in view["items"].items() if i["table"] in TIME_TABLES and i["kind"] == "DIMENSIONS"}
    base = sorted(needed | time_dims)
    tables = {view["items"][n]["table"] for n in needed}
    related = ({b for a, _, b in view["relationships"] if a in tables}
               | {a for a, _, b in view["relationships"] if b in tables}) - tables
    rng = random.Random(zlib.crc32(key.encode()))
    others = []
    for in_tier in (lambda t: t in tables, lambda t: t in related, lambda t: t not in tables and t not in related):
        tier = [n for n, i in sorted(view["items"].items())
                if n not in base and i["kind"] != "FACTS" and in_tier(i["table"])]
        rng.shuffle(tier)
        others += tier

    sentences = _rule_sentences(view, needed)
    while sentences and estimate_tokens(_render_compact(view, question, base, sentences)) > budget:
        sentences.pop()
    if estimate_tokens(_render_compact(view, question, base, sentences)) > budget:
        raise ValueError(f"{key}: the items its answer needs do not fit {budget} tokens")
    lo, hi = 0, len(others)
    while lo < hi:  # the most distractors that still fit
        mid = (lo + hi + 1) // 2
        if estimate_tokens(_render_compact(view, question, base + others[:mid], sentences)) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return _render_compact(view, question, base + others[:lo], sentences)
