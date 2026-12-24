"""A GRPO reward for OTel's training recipes, with no Snowflake: the structural score of the model's SQL.

Two ways in, both returning rewards between -0.2 and 1:
- sql_reward(prompts, completions, ground_truth=..., **kwargs): a TRL reward function. The dataset's
  ground_truth column (a JSON string, as in data/grpo_train.jsonl) arrives as a keyword argument. In an
  Axolotl GRPO config: reward_funcs: [reward.sql_reward], with this folder on PYTHONPATH.
- score_batch(questions, completions, references, sources=None, finish_reasons=None): the interface of
  OTel's training/llm/grpo_common judges, which OTel's Axolotl GRPO recipe calls through
  training/llm/axolotl/grpo/utils.py. grpo/judge_reward.py gives it the module name that recipe imports: point
  GRPO_COMMON_DIR at harness/Snowflake/grpo and the recipe scores SQL instead of asking its judge. The
  references are the reference SQL strings; the required columns of each are looked up in this folder's
  data files.

The reward is 1 when the SQL matches the reference structurally (structural.py), 0.5 times the partial
credit (the F1 of its outputs, filters and top N against the reference's) when it parses but does not
match, and 0 when it does not parse. A completion cut off by the length limit loses 0.2, as in OTel's
judges. Completions may be strings or chat messages; reasoning in <think> tags and code fences are
removed first.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)

import structural  # noqa: E402
from snowtelco_sql import extract_sql  # noqa: E402

RUBRIC = RUBRIC_VERSION = "snowtelco-sql-structural-v1"   # OTel's recipes log RUBRIC_VERSION with each run
TRUNCATION_PENALTY = -0.2
PARTIAL_WEIGHT = 0.5
_catalog = None
_required = None


def catalog() -> dict:
    global _catalog
    if _catalog is None:
        _catalog = structural.load_catalog()
    return _catalog


def required_by_reference() -> dict[str, list]:
    """Reference SQL to its required columns, from every benchmark file in data/."""
    global _required
    if _required is None:
        _required = {}
        for path in glob.glob(os.path.join(HERE, "data", "*.jsonl")):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        t = json.loads(json.loads(line)["ground_truth"])
                        if t.get("required"):
                            _required[t["reference"]] = t["required"]
    return _required


def text_of(completion) -> str:
    if isinstance(completion, list):
        parts = [m.get("content", "") for m in completion if isinstance(m, dict)]
        return "\n".join(p if isinstance(p, str) else " ".join(x.get("text", "") for x in p) for p in parts)
    return completion or ""


def reward_one(completion, reference: str, required: list | None, truncated: bool = False) -> tuple[float, dict]:
    sql = extract_sql(text_of(completion))
    r = structural.compare(sql, reference, required, catalog()) if sql else \
        {"match": False, "reason": "no SQL", "f1": 0.0, "parsed": False}
    base = 1.0 if r["match"] else PARTIAL_WEIGHT * r["f1"] if r["parsed"] else 0.0
    return base + (TRUNCATION_PENALTY if truncated else 0.0), r


def sql_reward(prompts, completions, ground_truth=None, completion_ids=None, finish_reasons=None, **kwargs) -> list:
    if ground_truth is None:
        raise ValueError("the dataset column 'ground_truth' did not reach the reward function")
    finish = finish_reasons or [None] * len(completions)
    out = []
    for completion, gt, reason in zip(completions, ground_truth, finish):
        t = json.loads(gt) if isinstance(gt, str) else dict(gt)
        out.append(reward_one(completion, t["reference"], t.get("required"), reason == "length")[0])
    return out


def question_text(prompt) -> str:
    """The last user turn of a prompt, as OTel's judges read it."""
    if isinstance(prompt, list):
        users = [m.get("content", "") for m in prompt if isinstance(m, dict) and m.get("role") == "user"]
        return text_of([{"content": users[-1]}]) if users else ""
    return prompt or ""


def score_batch(prompts, completions, references, sources=None, finish_reasons=None) -> dict:
    """OTel's grpo_common interface. judge is the reward before the truncation penalty, from 0 to 10, as
    OTel's judges score; it is never None, because no judge call can fail."""
    started = time.time()
    finish = finish_reasons or [None] * len(completions)
    req = required_by_reference()
    rewards, judges, matches, f1s = [], [], [], []
    for completion, ref, reason in zip(completions, references, finish):
        value, r = reward_one(completion, ref, req.get(ref), reason == "length")
        rewards.append(value)
        judges.append(round(10 * (value - (TRUNCATION_PENALTY if reason == "length" else 0.0)), 4))
        matches.append(r["match"])
        f1s.append(r["f1"])
    return {"reward": rewards, "judge": judges, "match": matches, "f1": f1s, "timing_s": time.time() - started,
            "rubric": RUBRIC}
