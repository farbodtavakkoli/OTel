"""The SQL reward under the name OTel's GRPO recipes import, judge_reward: see reward.py.

OTel's Axolotl GRPO recipe imports judge_reward from GRPO_COMMON_DIR (training/llm/axolotl/grpo/utils.py), so
pointing GRPO_COMMON_DIR at this folder makes the recipe score SQL structurally instead of asking its judge:

    GRPO_COMMON_DIR=$PWD/harness/Snowflake/grpo python training/llm/axolotl/grpo/train_llm_grpo_axolotl.py \
        --config <grpo yaml> --data harness/Snowflake/data/grpo_train.jsonl
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from reward import RUBRIC_VERSION, question_text, score_batch, sql_reward  # noqa: E402,F401
