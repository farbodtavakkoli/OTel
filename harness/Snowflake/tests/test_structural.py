"""Tests of structural.py: every reference matches itself, equivalent forms match, changed queries do not.

Run with `python -m pytest harness/Snowflake/tests`, or without pytest: `python harness/Snowflake/tests/test_structural.py`.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

HARNESS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HARNESS)

import structural  # noqa: E402

CATALOG = structural.load_catalog()
LATE_ROAMING = ("SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS roaming_revenue, "
                "prior_period_roaming DIMENSIONS months.month_label WHERE months.year = 2026) ORDER BY month_label")
TOP_DEALERS = ("SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNERS METRICS commissioned_sales, "
               "commissions_earned, clawback_rate DIMENSIONS partners.partner, partners.partner_type "
               "WHERE months.year = 2025) ORDER BY commissioned_sales DESC LIMIT 15")
PIPELINE = ("SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DELIVERY METRICS pipeline.orders_in_flight, "
            "pipeline.overdue_orders, pipeline.avg_days_open DIMENSIONS pipeline.stage, pipeline.stage_order "
            "WHERE months.month = '2026-09-01') ORDER BY stage_order")
CLAWBACKS = ("SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNERS METRICS clawback_count, clawback_eur, "
             "avg_days_to_clawback DIMENSIONS commissions.sold_offering WHERE months.year = 2025 AND "
             "commissions.is_clawback) ORDER BY clawback_count DESC")


def references() -> list[dict]:
    out = []
    for path in sorted(glob.glob(os.path.join(HARNESS, "data", "text_to_sql_*.jsonl"))):
        with open(path, encoding="utf-8") as fh:
            out += [json.loads(json.loads(line)["ground_truth"]) for line in fh if line.strip()]
    return out


def match(pred: str, ref: str, required=None) -> bool:
    return structural.compare(pred, ref, required, CATALOG)["match"]


def test_every_reference_matches_itself():
    unscorable = []
    for t in references():
        if not structural.scorable(t["reference"], CATALOG):
            unscorable.append(t["id"])
            continue
        required = t.get("required") or t["reference_result"]["columns"]
        r = structural.compare(t["reference"], t["reference"], required, CATALOG)
        assert r["match"], (t["id"], r["reason"])
        assert r["f1"] == 1.0
    assert len(unscorable) <= 3, unscorable


def test_changed_queries_do_not_match():
    required = ["PRIOR_PERIOD_ROAMING", "MONTH_LABEL"]
    assert not match(LATE_ROAMING.replace("2026", "2025"), LATE_ROAMING, required)
    assert not match(LATE_ROAMING.replace(", prior_period_roaming", ""), LATE_ROAMING, required)
    assert not match(LATE_ROAMING.replace("months.month_label", "months.month_label, customers.segment"),
                     LATE_ROAMING, required)
    assert not match(LATE_ROAMING + " LIMIT 5", LATE_ROAMING, required)
    assert not match(LATE_ROAMING.replace("SV_REVENUE", "SV_SALES"), LATE_ROAMING, required)
    assert not match(TOP_DEALERS.replace("LIMIT 15", "LIMIT 10"), TOP_DEALERS)
    assert not match(TOP_DEALERS.replace("DESC LIMIT", "ASC LIMIT"), TOP_DEALERS)
    assert not match(TOP_DEALERS.replace("ORDER BY commissioned_sales", "ORDER BY clawback_rate"), TOP_DEALERS)
    assert not match(CLAWBACKS.replace(" AND commissions.is_clawback", ""), CLAWBACKS)
    assert not match("DROP TABLE x", LATE_ROAMING)
    assert not match("not sql at all", LATE_ROAMING)
    # Snowflake rejects an item under the wrong table, and a view-level metric under any table
    assert not match(TOP_DEALERS.replace("commissioned_sales,", "partners.commissioned_sales,"), TOP_DEALERS)
    assert not match(TOP_DEALERS.replace("clawback_rate DIMENSIONS", "commissions.clawback_rate DIMENSIONS"), TOP_DEALERS)
    assert match(TOP_DEALERS.replace("METRICS commissioned_sales", "METRICS commissions.commissioned_sales"), TOP_DEALERS)


def test_required_and_optional_columns():
    required = ["PRIOR_PERIOD_ROAMING", "MONTH_LABEL"]
    only_required = LATE_ROAMING.replace("roaming_revenue, ", "")
    assert match(only_required, LATE_ROAMING, required)
    assert not match(only_required, LATE_ROAMING, None)  # without a spec every column is required
    extra = LATE_ROAMING.replace("prior_period_roaming", "prior_period_roaming, recurring_revenue")
    assert match(extra, LATE_ROAMING, required)
    assert match(PIPELINE.replace(", pipeline.stage_order", "").replace("ORDER BY stage_order", "ORDER BY stage"),
                 PIPELINE, ["ORDERS_IN_FLIGHT", "STAGE"])


def test_equivalent_forms_match():
    required = ["PRIOR_PERIOD_ROAMING", "MONTH_LABEL"]
    swapped = ("SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE DIMENSIONS months.month_label "
               "METRICS bill_lines.prior_period_roaming WHERE months.year = '2026')")
    assert match(swapped, LATE_ROAMING, required)
    assert match(LATE_ROAMING.replace("SID_ANALYTICS.SEMANTIC.SV_REVENUE", "sv_revenue").lower(), LATE_ROAMING, required)
    assert match(LATE_ROAMING.replace("months.year = 2026", "months.year IN (2026)"), LATE_ROAMING, required)
    constant = LATE_ROAMING.replace("DIMENSIONS months.month_label", "DIMENSIONS months.month_label, months.year")
    assert match(constant, LATE_ROAMING, required)
    for form in ("months.month_label = '2026-09'", "months.month = DATE '2026-09-01'",
                 "months.month = '2026-09-01'::DATE", "months.month = TO_DATE('2026-09-01')"):
        assert match(PIPELINE.replace("months.month = '2026-09-01'", form), PIPELINE, ["ORDERS_IN_FLIGHT", "STAGE"]), form
    for form in ("commissions.is_clawback = TRUE", "commissions.is_clawback IS TRUE"):
        assert match(CLAWBACKS.replace("commissions.is_clawback)", form + ")"), CLAWBACKS), form
    unequal = CLAWBACKS.replace("commissions.is_clawback)", "commissions.is_clawback) ")
    assert match(unequal, CLAWBACKS)
    ne = LATE_ROAMING.replace("months.year = 2026", "months.year != 2025")
    assert match(ne, LATE_ROAMING.replace("months.year = 2026", "months.year <> 2025"), required)
    assert match(LATE_ROAMING + ";", LATE_ROAMING, required)
    assert match("SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS prior_period_roaming "
                 "DIMENSIONS months.month_label WHERE months.year = 2026 AND months.year = 2026) -- comment",
                 LATE_ROAMING, required)
    two_types = TOP_DEALERS.replace("months.year = 2025", "months.year = 2025 AND partners.partner_type IN "
                                    "('Agente autorizado', 'Empresa de venda porta a porta')")
    as_or = TOP_DEALERS.replace("months.year = 2025", "months.year = 2025 AND (partners.partner_type = "
                                "'Empresa de venda porta a porta' OR partners.partner_type = 'Agente autorizado')")
    assert match(as_or, two_types)
    assert not match(as_or, TOP_DEALERS)
    # a month's other fields beside a grouping by month add no rows
    by_month = LATE_ROAMING.replace("months.month_label", "months.month_label, months.month, months.quarter")
    assert match(by_month, LATE_ROAMING, required)
    # a month's first day answers for its label
    first_day = LATE_ROAMING.replace("DIMENSIONS months.month_label", "DIMENSIONS months.month").replace(
        "ORDER BY month_label", "ORDER BY month")
    assert match(first_day, LATE_ROAMING, required)
    assert not match(first_day.replace("DIMENSIONS months.month", "DIMENSIONS months.quarter"), LATE_ROAMING, required)


def test_or_and_function_conditions():
    q = structural.parse(TOP_DEALERS.replace("months.year = 2025", "(months.year = 2025 OR months.year = 2026) "
                                             "AND UPPER(partners.partner) LIKE 'A%'"), CATALOG)
    assert "months.year IN (2025, 2026)" in q.filters, q.filters
    assert "UPPER ( partners.partner ) LIKE 'A%'" in q.filters, q.filters
    assert not q.unresolved
    mixed = structural.parse(TOP_DEALERS.replace("months.year = 2025", "(months.year = 2025 OR "
                                                 "partners.partner_type = 'Agente autorizado')"), CATALOG)
    assert mixed.filters == {"(months.year = 2025 OR partners.partner_type = 'Agente autorizado')"}, mixed.filters


def standard_form(sql: str) -> str | None:
    m = re.match(r"SELECT \* FROM SEMANTIC_VIEW\(([\w.]+) METRICS (.*?)(?: DIMENSIONS (.*?))?(?: WHERE (.*?))?\)"
                 r"(?: (ORDER BY .*))?$", sql)
    if not m:
        return None
    view, metrics, dims, where, tail = m.groups()
    dims = [d.strip() for d in (dims or "").split(",") if d.strip()]
    select = [f"{d} AS {d.split('.')[-1]}" for d in dims] + [f"AGG({x.strip()}) AS {x.strip().split('.')[-1]}"
                                                             for x in metrics.split(",")]
    out = f"SELECT {', '.join(select)} FROM {view}" + (f" WHERE {where}" if where else "")
    return out + (f" GROUP BY {', '.join(dims)}" if dims else "") + (f" {tail}" if tail else "")


def test_standard_sql_form_matches():
    converted = 0
    for t in references():
        std = standard_form(" ".join(t["reference"].split()))
        if std is None or not structural.scorable(t["reference"], CATALOG):
            continue
        required = t.get("required") or t["reference_result"]["columns"]
        r = structural.compare(std, t["reference"], required, CATALOG)
        assert r["match"], (t["id"], r["reason"], std)
        converted += 1
    assert converted >= 5, converted


def test_composed_references_are_not_judged():
    for t in references():
        if not structural.scorable(t["reference"], CATALOG):
            r = structural.compare(t["reference"], t["reference"], None, CATALOG)
            assert r["match"] is None


def test_partial_credit():
    required = ["PRIOR_PERIOD_ROAMING", "MONTH_LABEL"]
    wrong_year = structural.compare(LATE_ROAMING.replace("2026", "2025"), LATE_ROAMING, required, CATALOG)
    assert 0 < wrong_year["f1"] < 1
    other_view = structural.compare(LATE_ROAMING.replace("SV_REVENUE", "SV_SALES"), LATE_ROAMING, required, CATALOG)
    assert other_view["f1"] == 0


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok    {name}")
            except AssertionError as exc:
                failed += 1
                print(f"FAIL  {name}: {exc}")
    sys.exit(1 if failed else 0)
