"""Tests of stats.py, compare.py and reward.py.

Run with `python -m pytest harness/Snowflake/tests`, or without pytest: `python harness/Snowflake/tests/test_compare_reward.py`.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile

HARNESS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HARNESS)

import reward  # noqa: E402
from stats import mcnemar_exact, paired_bootstrap, wilson  # noqa: E402

LATE_ROAMING = ("SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS roaming_revenue, "
                "prior_period_roaming DIMENSIONS months.month_label WHERE months.year = 2026) ORDER BY month_label")
TRUTH = json.dumps({"reference": LATE_ROAMING, "required": ["PRIOR_PERIOD_ROAMING", "MONTH_LABEL"],
                    "source": "SV_REVENUE", "id": "SV_REVENUE.vq_late_roaming"})


def test_wilson():
    lo, hi = wilson(6, 31)
    assert abs(lo - 0.092) < 0.001 and abs(hi - 0.363) < 0.001
    assert wilson(0, 0) == (0.0, 1.0)
    assert wilson(10, 10)[1] == 1.0


def test_mcnemar():
    assert mcnemar_exact(0, 0) == 1.0
    assert abs(mcnemar_exact(0, 6) - 0.03125) < 1e-12  # 2 * 0.5^6
    assert mcnemar_exact(3, 3) == 1.0


def test_paired_bootstrap():
    a = [True, False, False, True, False] * 6
    b = [True, True, False, True, True] * 6
    first = paired_bootstrap(a, b)
    assert first == paired_bootstrap(a, b)  # the seed makes it repeatable
    diff, lo, hi = first
    assert abs(diff - 0.4) < 1e-9 and lo <= diff <= hi


def score_file(folder: str, name: str, mode: str, flags: list) -> str:
    path = os.path.join(folder, f"{name}.json")
    results = [{"id": f"SV_X.q{i}", "source": "SV_X", "correct": f, "structural": f, "exact": f}
               for i, f in enumerate(flags)]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"predictions": f"runs/{name}/predictions.jsonl", "model": name, "split": "eval", "mode": mode,
                   "questions": len(flags), "results": results}, fh)
    return path


def test_compare_cli():
    with tempfile.TemporaryDirectory() as folder:
        a = score_file(folder, "model-a", "live", [True, False, False, True] * 5)
        b = score_file(folder, "model-b", "live", [True, True, False, True] * 5)
        c = score_file(folder, "model-c", "structural", [True, True, True, True] * 5)
        out = subprocess.run([sys.executable, os.path.join(HARNESS, "compare.py"), a, b, "--markdown", "--by-view"],
                             capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        assert "| model-b | 15/20 = 75.0% |" in out.stdout and "McNemar p" in out.stdout
        refused = subprocess.run([sys.executable, os.path.join(HARNESS, "compare.py"), a, c],
                                 capture_output=True, text=True)
        assert refused.returncode != 0 and "different modes" in (refused.stderr + refused.stdout)
        structural = subprocess.run([sys.executable, os.path.join(HARNESS, "compare.py"), a, c, "--measure", "structural"],
                                    capture_output=True, text=True)
        assert structural.returncode == 0, structural.stderr


def test_sql_reward():
    right = LATE_ROAMING.replace("roaming_revenue, ", "")
    values = reward.sql_reward(["q"] * 5, [right, [{"role": "assistant", "content": f"```sql\n{right};\n```"}],
                                           LATE_ROAMING.replace("2026", "2025"), "I cannot answer that", right],
                               ground_truth=[TRUTH] * 5, finish_reasons=[None, None, None, None, "length"])
    assert values[0] == 1.0 and values[1] == 1.0
    assert 0 < values[2] < 0.5
    assert values[3] == 0.0
    assert abs(values[4] - 0.8) < 1e-9


def test_score_batch():
    out = reward.score_batch(["q"], [LATE_ROAMING], [LATE_ROAMING])
    assert out["reward"] == [1.0] and out["match"] == [True] and out["rubric"] == reward.RUBRIC
    assert out["judge"] == [10.0]  # OTel's Axolotl GRPO recipe counts a None judge as a failed call
    assert set(out) >= {"reward", "judge", "timing_s", "rubric"}
    cut = reward.score_batch(["q"], [[{"role": "assistant", "content": LATE_ROAMING}]], [LATE_ROAMING],
                             finish_reasons=["length"])
    assert abs(cut["reward"][0] - 0.8) < 1e-9 and cut["judge"] == [10.0]
    assert reward.question_text([{"role": "system", "content": "s"}, {"role": "user", "content": "the question"}]) \
        == "the question"


def test_months_in_either_form():
    """A month returned as its first day matches the reference's month label, and nothing else loosens."""
    import datetime as dt

    from snowtelco_sql import column_recall, covers

    gold = [["2025-01", 10.5], ["2025-02", 7.25]]
    as_dates = [[7.25, dt.date(2025, 2, 1)], [10.5, dt.date(2025, 1, 1)]]
    assert covers(as_dates, gold) and column_recall(as_dates, gold) == 1.0
    assert covers([[dt.date(2025, 1, 1), 10.5], [dt.date(2025, 2, 1), 7.25]], [[dt.date(2025, 1, 1), 10.5],
                                                                                  [dt.date(2025, 2, 1), 7.25]])
    assert not covers([[dt.date(2025, 1, 15), 10.5], [dt.date(2025, 2, 1), 7.25]], gold)  # not a first day
    assert not covers([[dt.date(2025, 2, 1), 10.5], [dt.date(2025, 1, 1), 7.25]], gold)  # rows swapped
    assert not covers([["2025-01", 10.5], ["2025-03", 7.25]], gold)


def test_otel_recipe_interface():
    """What training/llm/axolotl/grpo/utils.py needs from the module it imports as judge_reward."""
    spec = importlib.util.spec_from_file_location("judge_reward", os.path.join(HARNESS, "grpo", "judge_reward.py"))
    shim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shim)
    assert shim.RUBRIC_VERSION == reward.RUBRIC
    out = shim.score_batch(["q"], [[{"role": "assistant", "content": LATE_ROAMING}]], [LATE_ROAMING],
                           ["SV_REVENUE"], ["stop"])
    assert out["reward"] == [1.0] and None not in out["judge"] and "timing_s" in out
    assert shim.question_text([{"role": "user", "content": "q"}]) == "q"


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
