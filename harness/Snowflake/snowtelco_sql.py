"""Shared pieces of the SnowTelco harness: a read-only session, the SQL guard, and result comparison.

A session for running SQL that a model wrote uses the role SID_ANALYST, which can only read the
analytics layer, with secondary roles off, so the user's other roles never apply, and a statement
timeout. check_select refuses anything but a single SELECT or WITH before it reaches Snowflake.

Results are compared as multisets of rows, ignoring the order of rows and columns and the column
names: numbers to 6 significant digits (an integral number equals the same integer), dates and
timestamps as ISO text. A result's fingerprint is a hash of that form. covers and column_recall
give credit for answers with extra or missing columns.
"""
from __future__ import annotations

import collections
import datetime as dt
import decimal
import hashlib
import io
import json
import re

ANALYST_ROLE, ANALYST_WH = "SID_ANALYST", "SID_BI_WH"
QUERY_TAG = "snowtelco-harness"
FORBIDDEN = re.compile(r"\b(INSERT|UPDATE|DELETE|MERGE|CREATE|ALTER|DROP|UNDROP|TRUNCATE|GRANT|REVOKE|CALL|EXECUTE|"
                       r"COPY|PUT|REMOVE|USE|BEGIN|COMMIT|ROLLBACK)\b|\bSYSTEM\$", re.I)
QUOTED = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|\$\$.*?\$\$", re.S)
THINKING = re.compile(r"<think>.*?</think>", re.S | re.I)
FENCES = re.compile(r"```[a-zA-Z]*[ \t]*\n(.*?)\n?[ \t]*```", re.S)


def analyst_session(connection_name: str, timeout_seconds: int = 120):
    """A connection that can only read SnowTelco's analytics layer.

    It opens as SID_ANALYST on SID_BI_WH, overriding the connection's own role and warehouse, so no
    statement runs with the user's default role."""
    import snowflake.connector
    from snowflake.connector.errors import DatabaseError

    try:
        conn = snowflake.connector.connect(
            connection_name=connection_name, role=ANALYST_ROLE, warehouse=ANALYST_WH,
            session_parameters={"QUERY_TAG": QUERY_TAG, "STATEMENT_TIMEOUT_IN_SECONDS": timeout_seconds},
        )
    except DatabaseError as exc:
        raise SystemExit(f"could not connect as {ANALYST_ROLE}: is it granted to you? ({getattr(exc, 'errno', '')})")
    cur = conn.cursor()
    cur.execute("USE SECONDARY ROLES NONE")
    role, warehouse, secondary = cur.execute(
        "SELECT CURRENT_ROLE(), CURRENT_WAREHOUSE(), CURRENT_SECONDARY_ROLES()").fetchone()
    if role != ANALYST_ROLE or warehouse != ANALYST_WH or json.loads(secondary).get("roles"):
        conn.close()
        raise SystemExit(f"expected {ANALYST_ROLE} on {ANALYST_WH} with no secondary roles, "
                         f"got {role} on {warehouse} with {secondary}: is {ANALYST_ROLE} granted to you?")
    return conn


class Sessions:
    """A read-only analyst session for each thread that asks for one: a connection does not run queries
    from several threads at once."""

    def __init__(self, connection_name: str, timeout_seconds: int = 120):
        import threading

        self.connection_name, self.timeout_seconds = connection_name, timeout_seconds
        self.local, self.lock, self.opened = threading.local(), threading.Lock(), []

    def cursor(self):
        if not hasattr(self.local, "cur"):
            conn = analyst_session(self.connection_name, self.timeout_seconds)
            with self.lock:
                self.opened.append(conn)
            self.local.cur = conn.cursor()
        return self.local.cur

    def close(self) -> None:
        for conn in self.opened:
            conn.close()


def extract_sql(text: str) -> str:
    """The SQL in a model's answer, without a final semicolon.

    Reasoning in <think> tags is dropped; an answer cut off inside one has no SQL. Of the code fences
    holding a query, the last is taken; without one, the answer from its first line that starts a query."""
    text = THINKING.sub("", text or "")
    if re.search(r"<think>", text, re.I):
        return ""
    fenced = [b for b in FENCES.findall(text) if re.search(r"\b(SELECT|WITH)\b", b, re.I)]
    if fenced:
        text = fenced[-1]
    else:
        start = re.search(r"^\s*(SELECT|WITH)\b", text, re.I | re.M)
        if start:
            text = text[start.start():]
    return text.strip().rstrip(";").strip()


def check_select(sql: str) -> str | None:
    """None if sql is one SELECT or WITH statement with nothing that writes or changes the session; else why not."""
    from snowflake.connector.util_text import split_statements

    statements = [s for s, _ in split_statements(io.StringIO(sql), remove_comments=True) if s.strip().rstrip(";").strip()]
    if len(statements) != 1:
        return f"{len(statements)} statements, expected one"
    body = QUOTED.sub("''", statements[0])
    if not re.match(r"\s*(SELECT|WITH)\b", body, re.I):
        return "not a SELECT or WITH statement"
    bad = FORBIDDEN.search(body)
    if bad:
        return f"contains {bad.group(0).upper()}"
    return None


def normalise_value(v):
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, (int, float, decimal.Decimal)):
        # ints, floats and decimals alike, so 5, 5.0 and Decimal('5.00') compare equal
        x = float(v)
        if x != x or x in (float("inf"), float("-inf")):
            return str(x)
        rounded = float(f"{x:.6g}")
        # an integral result is an int, so normalising a stored value again gives the same value
        return int(rounded) if rounded.is_integer() and abs(rounded) < 1e15 else rounded
    if isinstance(v, (dt.datetime, dt.date, dt.time)):
        return v.isoformat()
    if isinstance(v, (bytes, bytearray)):
        return v.hex()
    if isinstance(v, (dict, list)):
        return json.dumps(v, sort_keys=True, default=str)
    return str(v)


def canonical_rows(rows: list) -> list[str]:
    """Each row as the sorted list of its values, sorted: independent of row and column order."""
    return sorted(json.dumps(sorted(json.dumps(normalise_value(v), default=str) for v in row)) for row in rows)


def fingerprint(rows: list) -> str:
    return hashlib.sha256(json.dumps(canonical_rows(rows)).encode()).hexdigest()


MONTH_VALUE = re.compile(r'^"(\d{4}-\d{2})(?:-01(?:T00:00:00(?:\.0+)?)?)?"$')


def month_columns(rows: list) -> list:
    """Rows of normalised JSON values in which a column of months reads the same in either form.

    A month can be returned as its label, 2025-03, or as its first day, 2025-03-01: both say which month a
    row is for, and the questions do not say which to return. A column whose every value is one of these
    forms (or null) is read as the labels, so either form matches the other."""
    if not rows:
        return rows
    out = [list(r) for r in rows]
    for j in range(len(out[0])):
        values = [r[j] for r in out if r[j] != "null"]
        matches = [MONTH_VALUE.match(v) for v in values]
        if values and all(matches):
            for r in out:
                if r[j] != "null":
                    r[j] = '"' + MONTH_VALUE.match(r[j]).group(1) + '"'
    return out


def covers(got: list, gold: list) -> bool:
    """True when every column of gold appears among got's columns with the same values, row for row.

    Rows are matched as multisets, so the order of rows does not matter, and got may carry extra
    columns. Each gold column is paired with a distinct got column whose values match it, and each
    partial pairing must keep the rows aligned. A month matches in either of its forms (month_columns).
    The search gives up, without credit, after a bounded number of pairings, which only results with
    many interchangeable columns could reach."""
    if len(got) != len(gold):
        return False
    if not gold:
        return True
    n_gold, n_got = len(gold[0]), len(got[0]) if got else 0
    if n_got < n_gold:
        return False
    g = month_columns([[json.dumps(normalise_value(v), default=str) for v in row] for row in gold])
    p = month_columns([[json.dumps(normalise_value(v), default=str) for v in row] for row in got])

    def projection(rows, cols):
        return sorted(json.dumps([r[k] for k in cols]) for r in rows)

    gold_cols = [projection(g, [j]) for j in range(n_gold)]
    candidates = [[k for k in range(n_got) if projection(p, [k]) == gold_cols[j]] for j in range(n_gold)]
    if any(not c for c in candidates):
        return False
    budget = [max(100, 1_000_000 // len(gold))]

    def assign(chosen: list) -> bool:
        j = len(chosen)
        if j == n_gold:
            return True
        for k in candidates[j]:
            if k in chosen:
                continue
            budget[0] -= 1
            if budget[0] < 0:
                return False
            if projection(p, chosen + [k]) == projection(g, list(range(j + 1))) and assign(chosen + [k]):
                return True
        return False

    return assign([])


def column_recall(got: list, gold: list) -> float:
    """Share of gold's columns whose values appear in a column of got, when the row counts agree.

    Each column is compared as a multiset of values, so rows are not aligned across columns: a
    partial-credit measure, beside the exact match and covers, not instead of them."""
    if len(got) != len(gold):
        return 0.0
    if not gold:
        return 1.0
    g = month_columns([[json.dumps(normalise_value(v), default=str) for v in row] for row in gold])
    p = month_columns([[json.dumps(normalise_value(v), default=str) for v in row] for row in got])
    sig = lambda rows, j: json.dumps(sorted(r[j] for r in rows))  # noqa: E731
    remaining = collections.Counter(sig(p, k) for k in range(len(p[0])))
    found = 0
    for j in range(len(g[0])):
        s = sig(g, j)
        if remaining[s]:
            remaining[s] -= 1
            found += 1
    return found / len(g[0])


def normalise_result(columns: list[str], rows: list, max_rows: int) -> dict:
    """A result as it is stored: the column names, the first max_rows rows, the row count and the fingerprint."""
    return {
        "columns": columns,
        "rows": [[normalise_value(v) for v in row] for row in rows[:max_rows]],
        "row_count": len(rows),
        "truncated": len(rows) > max_rows,
        "fingerprint": fingerprint(rows),
    }
