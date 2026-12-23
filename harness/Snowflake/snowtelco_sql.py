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
FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n(.*?)\n\s*```\s*$", re.S)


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


def extract_sql(text: str) -> str:
    """The SQL in a model's answer: the content of a code fence if there is one, without a final semicolon."""
    text = (text or "").strip()
    m = FENCE.match(text)
    if m:
        text = m.group(1).strip()
    return text.rstrip().rstrip(";").strip()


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


def covers(got: list, gold: list) -> bool:
    """True when every column of gold appears among got's columns with the same values, row for row.

    Rows are matched as multisets, so the order of rows does not matter, and got may carry extra
    columns. Each gold column is paired with a distinct got column whose values match it, and each
    partial pairing must keep the rows aligned. The search gives up, without credit, after a bounded
    number of pairings, which only results with many interchangeable columns could reach."""
    if len(got) != len(gold):
        return False
    if not gold:
        return True
    n_gold, n_got = len(gold[0]), len(got[0]) if got else 0
    if n_got < n_gold:
        return False
    g = [[json.dumps(normalise_value(v), default=str) for v in row] for row in gold]
    p = [[json.dumps(normalise_value(v), default=str) for v in row] for row in got]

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
    sig = lambda rows, j: json.dumps(sorted(json.dumps(normalise_value(r[j]), default=str) for r in rows))  # noqa: E731
    remaining = collections.Counter(sig(got, k) for k in range(len(got[0])))
    found = 0
    for j in range(len(gold[0])):
        s = sig(gold, j)
        if remaining[s]:
            remaining[s] -= 1
            found += 1
    return found / len(gold[0])


def normalise_result(columns: list[str], rows: list, max_rows: int) -> dict:
    """A result as it is stored: the column names, the first max_rows rows, the row count and the fingerprint."""
    return {
        "columns": columns,
        "rows": [[normalise_value(v) for v in row] for row in rows[:max_rows]],
        "row_count": len(rows),
        "truncated": len(rows) > max_rows,
        "fingerprint": fingerprint(rows),
    }
