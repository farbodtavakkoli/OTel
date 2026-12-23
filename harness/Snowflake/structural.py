"""Score a query's structure against the reference query's, with no Snowflake.

Anyone without a SnowTelco install can score a model this way. It mirrors the execution rule of score.py:
an answer is right when it has the reference's rows and every column the question requires, extra columns
allowed. Structurally that means, after both queries are parsed and their names resolved through the view's
catalog (data/views.json):
- the same semantic view;
- every required output among the prediction's outputs (names are compared without their table);
- no grouping the reference does not have, apart from dimensions a filter fixes to one value;
- the same filters, once normalised (see normalise_atom), and the same LIMIT and first ORDER BY key when
  the reference keeps only its first rows; a LIMIT the reference does not have is wrong.

Two query forms are read: SELECT * FROM SEMANTIC_VIEW(view METRICS ... DIMENSIONS ... FACTS ... WHERE ...),
its clauses in any order, with ORDER BY and LIMIT after it, or a SELECT of plain columns instead of *; and
Snowflake's standard SQL for semantic views, SELECT dim, AGG(metric) FROM view WHERE ... GROUP BY ...
Anything else (two semantic views, joins, expressions over the result, an outer WHERE) is marked complex:
the structural rule cannot judge it, and a complex prediction counts as wrong.

The structural score is a proxy: it misses answers that are right by other means, such as a filter on a
different but equivalent dimension, or an ORDER BY on another key that keeps the same first rows.
"""
from __future__ import annotations

import dataclasses
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
CATALOG = os.path.join(HERE, "data", "views.json")

TOKEN = re.compile(r"""\s*(?:(?P<str>'(?:[^']|'')*')|(?P<qid>"(?:[^"]|"")*")|(?P<num>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)
                     |(?P<op><>|!=|<=|>=|::|\|\||=|<|>|\(|\)|,|\.|\*|\+|-|/|%|;|\[|\]|:)|(?P<word>[A-Za-z_][A-Za-z0-9_$]*))""", re.X)
COMMENTS = re.compile(r"'(?:[^']|'')*'|--[^\n]*|/\*.*?\*/", re.S)
COMPLEX_WORDS = {"JOIN", "UNION", "INTERSECT", "EXCEPT", "QUALIFY", "HAVING", "OFFSET", "FETCH", "OVER", "PIVOT"}
CLAUSES = ("METRICS", "DIMENSIONS", "FACTS", "WHERE")
FIRST_OF_MONTH = re.compile(r"^(\d{4}-\d{2})-01$")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MONTH_FIELDS = ("months.year", "months.quarter", "months.month", "months.month_label", "months.is_complete_month")


@dataclasses.dataclass(frozen=True)
class Query:
    view: str
    metrics: frozenset = frozenset()
    dimensions: frozenset = frozenset()
    facts: frozenset = frozenset()
    outputs: frozenset = frozenset()      # short names of the columns it returns
    filters: frozenset = frozenset()      # normalised filter atoms
    fixed: frozenset = frozenset()        # dimensions a filter fixes to one value
    limit: int | None = None
    order: tuple = ()                     # ((SHORT_NAME, "ASC" | "DESC"), ...)
    form: str = "semantic_view"
    complex: bool = False
    unresolved: tuple = ()
    error: str | None = None              # why Snowflake would refuse it, when the structure shows it


def short(name: str) -> str:
    return name.split(".")[-1]


def build_catalog(semantic_dir: str) -> dict:
    """Each view's tables, relationships and items, from the semantic view files: data/views.json."""
    import prompts

    out = {}
    for name, v in prompts.load_views(semantic_dir).items():
        items = v["items"]
        out[name] = {"fqn": v["fqn"], "tables": [t for t, _ in v["tables"]],
                     "relationships": [[a, b] for a, _, b in v["relationships"]],
                     "metrics": sorted(n for n, i in items.items() if i["kind"] == "METRICS"),
                     "dimensions": sorted(n for n, i in items.items() if i["kind"] == "DIMENSIONS"),
                     "facts": sorted(n for n, i in items.items() if i["kind"] == "FACTS")}
    return out


def load_catalog(path: str | None = None) -> dict:
    path = path or CATALOG
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    import prompts

    return build_catalog(prompts.SEMANTIC)


def tokenize(sql: str) -> list[tuple[str, str]]:
    sql = COMMENTS.sub(lambda m: m.group(0) if m.group(0).startswith("'") else " ", sql)
    tokens, pos = [], 0
    while pos < len(sql):
        if sql[pos:].strip() == "":
            break
        m = TOKEN.match(sql, pos)
        if not m or m.end() == pos:
            raise ValueError(f"cannot read {sql[pos:pos + 20]!r}")
        kind = m.lastgroup
        tokens.append((kind, m.group(kind)))
        pos = m.end()
    return tokens


def is_word(tok, *words) -> bool:
    return tok[0] == "word" and tok[1].upper() in words


def closing(toks: list, i: int) -> int | None:
    """Index of the parenthesis that closes the one at i."""
    depth = 0
    for j in range(i, len(toks)):
        if toks[j] == ("op", "("):
            depth += 1
        elif toks[j] == ("op", ")"):
            depth -= 1
            if depth == 0:
                return j
    return None


def top_level(toks: list):
    """(index, token) of the tokens outside any parentheses."""
    depth = 0
    for i, t in enumerate(toks):
        if t == ("op", "("):
            depth += 1
        elif t == ("op", ")"):
            depth -= 1
        elif depth == 0:
            yield i, t


def split_on(toks: list, sep) -> list[list]:
    parts, start = [], 0
    for i, t in top_level(toks):
        if t == sep:
            parts.append(toks[start:i])
            start = i + 1
    parts.append(toks[start:])
    return [p for p in parts if p]


def ident(toks: list, i: int) -> tuple[str, int] | None:
    """A dotted identifier at i, lower-cased and unquoted, and the index after it."""
    parts = []
    while i < len(toks) and toks[i][0] in ("word", "qid"):
        parts.append(toks[i][1].strip('"').replace('""', '"').lower())
        if i + 2 < len(toks) and toks[i + 1] == ("op", ".") and toks[i + 2][0] in ("word", "qid"):
            i += 2
        else:
            i += 1
            break
    return (".".join(parts), i) if parts else None


class Resolver:
    def __init__(self, view: dict):
        self.kind = {}
        for kind in ("metrics", "dimensions", "facts"):
            for n in view.get(kind, []):
                self.kind[n] = kind
        self.by_short = {}
        for n in self.kind:
            self.by_short.setdefault(short(n), []).append(n)
        self.unresolved = []

    def __call__(self, name: str) -> str:
        """The item a name refers to; '?.name' when its short name is ambiguous; the name itself if unknown."""
        found = self.peek(name)
        if found == name and name not in self.kind:
            self.unresolved.append(name)
        return found

    def peek(self, name: str) -> str:
        """As calling the resolver, without recording an unknown name.

        An unqualified name resolves to the one item with that name, as Snowflake resolves it; a name under
        the wrong table does not resolve, because Snowflake rejects it."""
        parts = name.split(".")
        if len(parts) >= 2:
            qualified = ".".join(parts[-2:])
            return qualified if qualified in self.kind else name
        found = self.by_short.get(parts[-1], [])
        if len(found) == 1:
            return found[0]
        if found:
            return "?." + parts[-1]
        return name


def value(toks: list, i: int) -> tuple[str, int] | None:
    """A literal at i, normalised: numbers (and numeric strings) as numbers, dates as 'YYYY-MM-DD'."""
    if i >= len(toks):
        return None
    t = toks[i]
    if t == ("op", "-") and i + 1 < len(toks) and toks[i + 1][0] == "num":
        return number("-" + toks[i + 1][1]), i + 2
    if t[0] == "num":
        return number(t[1]), i + 1
    if is_word(t, "TRUE", "FALSE", "NULL"):
        return t[1].upper(), i + 1
    if is_word(t, "DATE", "TIMESTAMP") and i + 1 < len(toks) and toks[i + 1][0] == "str":
        return string(toks[i + 1][1]), i + 2
    if is_word(t, "TO_DATE", "TO_TIMESTAMP") and i + 1 < len(toks) and toks[i + 1] == ("op", "("):
        end = closing(toks, i + 1)
        if end is not None and toks[i + 2][0] == "str":
            return string(toks[i + 2][1]), end + 1
    if t[0] == "str":
        if i + 2 < len(toks) and toks[i + 1] == ("op", "::") and toks[i + 2][0] == "word":
            return string(t[1]), i + 3
        return string(t[1]), i + 1
    return None


def number(text: str) -> str:
    x = float(text)
    return str(int(x)) if x.is_integer() else repr(x)


def string(literal: str) -> str:
    s = literal[1:-1].replace("''", "'")
    if re.fullmatch(r"-?\d+(\.\d+)?", s):
        return number(s)
    return "'" + s.replace("'", "''") + "'"


def month_label(v: str) -> str | None:
    m = FIRST_OF_MONTH.match(v.strip("'"))
    return f"'{m.group(1)}'" if m and v.startswith("'") else None


def normalise_atom(toks: list, resolve: Resolver) -> tuple[str, str | None]:
    """(normal form, dimension it fixes to one value or None) of one condition of an AND."""
    while toks and toks[0] == ("op", "(") and closing(toks, 0) == len(toks) - 1:
        toks = toks[1:-1]
    ors, start = [], 0
    for i, t in top_level(toks):
        if is_word(t, "OR"):
            ors.append(toks[start:i])
            start = i + 1
    if ors:
        # an OR of equalities on one dimension is that dimension IN (...); any other OR is kept in a set order
        parts = sorted(normalise_atom(p, resolve)[0] for p in ors + [toks[start:]])
        eq = [re.fullmatch(r"(\S+) = (.+)", p) for p in parts]
        if all(eq) and len({m.group(1) for m in eq}) == 1:
            vals = sorted({m.group(2) for m in eq})
            name = eq[0].group(1)
            return (f"{name} = {vals[0]}", name) if len(vals) == 1 else (f"{name} IN ({', '.join(vals)})", None)
        return "(" + " OR ".join(parts) + ")", None
    if toks and is_word(toks[0], "NOT"):
        inner, _ = normalise_atom(toks[1:], resolve)
        return (inner[:-len("= TRUE")] + "= FALSE", None) if inner.endswith(" = TRUE") else (f"NOT ({inner})", None)
    got = ident(toks, 0) if toks and toks[0][0] in ("word", "qid") and not is_word(toks[0], "TRUE", "FALSE", "NULL") else None
    if got and got[1] < len(toks) and toks[got[1]] == ("op", "("):
        got = None  # a function call: kept in its generic form below
    if got:
        name, j = resolve(got[0]), got[1]
        rest = toks[j:]
        if not rest:
            return f"{name} = TRUE", name
        if is_word(rest[0], "IS"):
            words = " ".join(t[1].upper() for t in rest[1:])
            if words in ("TRUE", "FALSE"):
                return f"{name} = {words}", name
            return f"{name} IS {words}", None
        negate = is_word(rest[0], "NOT")
        r = rest[1:] if negate else rest
        if r and is_word(r[0], "IN") and len(r) > 2 and r[1] == ("op", "(") and closing(r, 1) == len(r) - 1:
            vals = []
            for part in split_on(r[2:-1], ("op", ",")):
                v = value(part, 0)
                if v is None or v[1] != len(part):
                    break
                vals.append(v[0])
            else:
                if name == "months.month" and all(month_label(v) for v in vals):
                    name, vals = "months.month_label", [month_label(v) for v in vals]
                if len(vals) == 1:
                    return f"{name} {'<>' if negate else '='} {vals[0]}", None if negate else name
                return f"{name} {'NOT IN' if negate else 'IN'} ({', '.join(sorted(set(vals)))})", None
        if r and is_word(r[0], "BETWEEN"):
            a = value(r, 1)
            if a and a[1] < len(r) and is_word(r[a[1]], "AND"):
                b = value(r, a[1] + 1)
                if b and b[1] == len(r):
                    lo, hi = a[0], b[0]
                    if name == "months.month" and month_label(lo) and month_label(hi):
                        name, lo, hi = "months.month_label", month_label(lo), month_label(hi)
                    return f"{name} {'NOT BETWEEN' if negate else 'BETWEEN'} {lo} AND {hi}", None
        if r and is_word(r[0], "LIKE", "ILIKE"):
            v = value(r, 1)
            if v and v[1] == len(r):
                return f"{name} {'NOT ' if negate else ''}{r[0][1].upper()} {v[0]}", None
        if not negate and r and r[0][0] == "op" and r[0][1] in ("=", "!=", "<>", "<", "<=", ">", ">="):
            op = "<>" if r[0][1] == "!=" else r[0][1]
            v = value(r, 1)
            if v and v[1] == len(r):
                val = v[0]
                if name == "months.month" and month_label(val):
                    name, val = "months.month_label", month_label(val)
                return f"{name} {op} {val}", name if op == "=" and val != "NULL" else None
    text, n = [], 0
    while n < len(toks):
        t = toks[n]
        if t[0] in ("word", "qid") and not is_word(t, *KEYWORD_TEXT):
            if n + 1 < len(toks) and toks[n + 1] == ("op", "("):
                text.append(t[1].upper())
                n += 1
                continue
            name, n = ident(toks, n)
            text.append(resolve.peek(name))
            continue
        text.append(t[1].upper() if t[0] == "word" else t[1])
        n += 1
    return " ".join(text), None


KEYWORD_TEXT = ("AND", "OR", "NOT", "IN", "IS", "NULL", "TRUE", "FALSE", "LIKE", "ILIKE", "BETWEEN", "DATE",
                "CASE", "WHEN", "THEN", "ELSE", "END")


def filters_of(toks: list, resolve: Resolver) -> tuple[frozenset, frozenset]:
    """The normalised atoms of a WHERE, split on its top-level ANDs (not the AND of a BETWEEN)."""
    atoms, start, between = [], 0, False
    for i, t in top_level(toks):
        if is_word(t, "BETWEEN"):
            between = True
        elif is_word(t, "AND"):
            if between:
                between = False
                continue
            atoms.append(toks[start:i])
            start = i + 1
    atoms.append(toks[start:])
    norm, fixed = set(), set()
    for a in atoms:
        if a:
            text, dim = normalise_atom(a, resolve)
            norm.add(text)
            if dim:
                fixed.add(dim)
    if fixed & {"months.month_label", "months.month"}:
        fixed |= set(MONTH_FIELDS)
    return frozenset(norm), frozenset(fixed)


def order_of(toks: list, resolve: Resolver, aliases: dict) -> tuple | None:
    out = []
    for part in split_on(toks, ("op", ",")):
        got = ident(part, 0)
        if not got:
            return None
        name, j = got
        direction = "ASC"
        if j < len(part) and is_word(part[j], "ASC", "DESC"):
            direction = part[j][1].upper()
            j += 1
        if j < len(part) and is_word(part[j], "NULLS") and j + 1 < len(part) and is_word(part[j + 1], "FIRST", "LAST"):
            j += 2
        if j != len(part):
            return None
        item = aliases.get(name) or resolve(name)
        out.append((short(item).upper(), direction))
    return tuple(out)


def parse(sql: str, catalog: dict) -> Query | None:
    """The structure of a query, or None when it cannot be read as a query."""
    try:
        toks = tokenize(sql or "")
    except ValueError:
        return None
    while toks and toks[-1] == ("op", ";"):
        toks = toks[:-1]
    if not toks or ("op", ";") in toks:
        return None
    if is_word(toks[0], "WITH"):
        return Query(view="", complex=True)
    if not is_word(toks[0], "SELECT"):
        return None
    i_from = next((i for i, t in top_level(toks) if is_word(t, "FROM")), None)
    if i_from is None:
        return None
    select, j = toks[1:i_from], i_from + 1
    if any(is_word(t, *COMPLEX_WORDS) for _, t in top_level(toks)) or \
            sum(1 for t in toks if is_word(t, "SEMANTIC_VIEW")) > 1:
        return Query(view="", complex=True)
    if j + 1 < len(toks) and is_word(toks[j], "SEMANTIC_VIEW") and toks[j + 1] == ("op", "("):
        end = closing(toks, j + 1)
        if end is None:
            return None
        inner, tail, form = toks[j + 2:end], toks[end + 1:], "semantic_view"
        got = ident(inner, 0)
        if not got:
            return None
        view_name, k = got
    elif j < len(toks) and toks[j][0] in ("word", "qid"):
        got = ident(toks, j)
        view_name, k = got
        inner, tail, form = [], toks[k:], "standard"
    else:
        return Query(view="", complex=True)
    view = short(view_name).upper()
    resolve = Resolver(catalog.get(view, {}))
    items = {"METRICS": [], "DIMENSIONS": [], "FACTS": []}
    where = []
    if form == "semantic_view":
        marks = [(i, t[1].upper()) for i, t in top_level(inner) if i >= k and is_word(t, *CLAUSES)]
        if not marks or marks[0][0] != k:
            return None
        for n, (i, clause) in enumerate(marks):
            body = inner[i + 1:marks[n + 1][0] if n + 1 < len(marks) else len(inner)]
            if clause == "WHERE":
                where = body
                continue
            for part in split_on(body, ("op", ",")):
                got = ident(part, 0)
                if not got or got[1] != len(part):
                    return Query(view=view, complex=True)
                items[clause].append(resolve(got[0]))
    # the clauses after FROM: ORDER BY and LIMIT for both forms; WHERE and GROUP BY for standard SQL only
    marks = [(i, t[1].upper()) for i, t in top_level(tail) if is_word(t, "WHERE", "GROUP", "ORDER", "LIMIT")]
    if (marks and marks[0][0] != 0) or (not marks and tail):
        return Query(view=view, complex=True)
    order, limit, aliases, projection, error = (), None, {}, None, None
    for n, (i, clause) in enumerate(marks):
        body = tail[i + 1:marks[n + 1][0] if n + 1 < len(marks) else len(tail)]
        if clause in ("GROUP", "ORDER"):
            if not body or not is_word(body[0], "BY"):
                return None
            body = body[1:]
        if clause == "WHERE":
            if form == "semantic_view":
                return Query(view=view, complex=True)
            where = body
        elif clause == "GROUP":
            if form == "semantic_view":
                return Query(view=view, complex=True)
        elif clause == "LIMIT":
            if len(body) != 1 or body[0][0] != "num":
                return Query(view=view, complex=True)
            limit = int(float(body[0][1]))
    # the SELECT list: * or plain columns over SEMANTIC_VIEW; dimensions and AGG(metric) in standard SQL
    if select == [("op", "*")]:
        if form == "standard":
            return Query(view=view, complex=True)
    else:
        projection = []
        for part in split_on(select, ("op", ",")):
            agg = is_word(part[0], "AGG") and len(part) > 2 and part[1] == ("op", "(")
            if agg:
                end = closing(part, 1)
                got = ident(part, 2) if end else None
                if not got or got[1] != end:
                    return Query(view=view, complex=True)
                name, rest = got[0], part[end + 1:]
            else:
                got = ident(part, 0)
                if not got:
                    return Query(view=view, complex=True)
                name, rest = got[0], part[got[1]:]
            if rest and is_word(rest[0], "AS"):
                rest = rest[1:]
            if len(rest) > 1 or (rest and rest[0][0] not in ("word", "qid")):
                return Query(view=view, complex=True)
            item = resolve(name)
            if rest:
                aliases[rest[0][1].strip('"').lower()] = item
            projection.append(item)
            if form == "standard":
                kind = resolve.kind.get(item, "metrics" if agg else "dimensions")
                items["METRICS" if agg or kind == "metrics" else "FACTS" if kind == "facts" else "DIMENSIONS"].append(item)
    for n, (i, clause) in enumerate(marks):
        if clause == "ORDER":
            body = tail[i + 2:marks[n + 1][0] if n + 1 < len(marks) else len(tail)]
            order = order_of(body, resolve, aliases)
            if order is None:
                return Query(view=view, complex=True)
            if form == "semantic_view" and any(ident(p, 0) and "." in ident(p, 0)[0]
                                               for p in split_on(body, ("op", ","))):
                error = "a table name in ORDER BY: outside SEMANTIC_VIEW the output columns have none"
    if form == "semantic_view" and projection is not None and any(
            "." in got[0] for got in (ident(p[2:] if is_word(p[0], "AGG") else p, 0)
                                      for p in split_on(select, ("op", ","))) if got):
        error = "a table name in the outer SELECT: outside SEMANTIC_VIEW the output columns have none"
    filters, fixed = filters_of(where, resolve) if where else (frozenset(), frozenset())
    metrics, dims, facts = frozenset(items["METRICS"]), frozenset(items["DIMENSIONS"]), frozenset(items["FACTS"])
    outputs = frozenset(short(x) for x in (projection if projection is not None and form == "semantic_view"
                                           else metrics | dims | facts))
    return Query(view=view, metrics=metrics, dimensions=dims, facts=facts, outputs=outputs, filters=filters,
                 fixed=fixed, limit=limit, order=order, form=form, complex=False,
                 unresolved=tuple(dict.fromkeys(resolve.unresolved)), error=error)


def scorable(ref_sql: str, catalog: dict) -> bool:
    q = parse(ref_sql, catalog)
    return q is not None and not q.complex and not q.unresolved


def compare(pred_sql: str, ref_sql: str, required: list | None, catalog: dict) -> dict:
    """{"match": True, False or None when the reference cannot be judged, "reason", "f1", "parsed"}."""
    ref = parse(ref_sql, catalog)
    if ref is None or ref.complex or ref.unresolved:
        return {"match": None, "reason": "the reference is not structurally scorable", "f1": 0.0, "parsed": False}
    pred = parse(pred_sql, catalog)
    if pred is None:
        return {"match": False, "reason": "unparsed", "f1": 0.0, "parsed": False}
    if pred.complex:
        return {"match": False, "reason": "not a form the structural score reads", "f1": 0.0, "parsed": True}
    if pred.view != ref.view:
        return {"match": False, "reason": f"view {pred.view or '?'}, not {ref.view}", "f1": 0.0, "parsed": True}

    def same(name: str) -> str:
        """A month's first day and its label say the same thing: either answers for the other."""
        return "month_label" if name.lower() == "month" else name.lower()

    def first_key(order: tuple) -> tuple:
        return tuple((same(k).upper(), d) for k, d in order[:1])

    req = {same(c) for c in (required or [x.upper() for x in ref.outputs])}
    ref_items = {same(short(x)) for x in ref.metrics | ref.dimensions | ref.facts}
    optional = ref_items - req
    pred_items = {same(short(x)) for x in pred.metrics | pred.dimensions | pred.facts}
    pred_outputs = {same(x) for x in pred.outputs}
    constant = {same(short(d)) for d in pred.dimensions if d in pred.fixed}
    limit_tok = {f"LIMIT {ref.limit} {first_key(ref.order)}"} if ref.limit else set()
    gold = req | set(ref.filters) | limit_tok
    pred_side = (pred_items - optional - constant) | set(pred.filters) | (
        {f"LIMIT {pred.limit} {first_key(pred.order)}"} if pred.limit else set())
    hit = len(gold & pred_side)
    f1 = 2 * hit / (len(gold) + len(pred_side)) if gold and pred_side else 0.0

    def result(ok: bool, reason: str | None) -> dict:
        return {"match": ok, "reason": reason, "f1": 1.0 if ok else round(f1, 4), "parsed": True}

    if pred.unresolved:
        return result(False, f"unknown names {list(pred.unresolved)[:3]}")
    if pred.error:
        return result(False, pred.error)
    missing = sorted(c for c in req if c not in pred_outputs)
    if missing:
        return result(False, f"missing {missing}")
    # a month's other fields add no rows to a grouping by month
    same_rows = set(MONTH_FIELDS) if ref.dimensions & {"months.month", "months.month_label"} else set()
    extra = sorted(short(d) for d in pred.dimensions - pred.fixed - same_rows
                   if short(d) not in {short(x) for x in ref.dimensions})
    if extra:
        return result(False, f"extra grouping by {extra}")
    if pred.filters != ref.filters:
        return result(False, f"filters: missing {sorted(ref.filters - pred.filters)}, extra {sorted(pred.filters - ref.filters)}")
    if ref.limit is not None:
        if pred.limit != ref.limit:
            return result(False, f"LIMIT {pred.limit}, not {ref.limit}")
        if first_key(pred.order) != first_key(ref.order):
            return result(False, f"top {ref.limit} ordered by {pred.order[:1]}, not {ref.order[:1]}")
    elif pred.limit is not None:
        return result(False, f"LIMIT {pred.limit}: the question asks for every row")
    return result(True, None)
