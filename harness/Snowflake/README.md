# SnowTelco harness: a text-to-SQL benchmark and data checks, compatible with Snowflake

> [!IMPORTANT]
> **A personal project, not a Snowflake project.** It is made and shared in a personal capacity. It is not a Snowflake product, solution, service or reference architecture. Snowflake does not endorse or support it, so please do not open Snowflake Support cases about it, and nothing in it is a commitment or an offer by Snowflake. It is compatible with Snowflake, which you need to score against a live install. It is not affiliated with, endorsed by or certified by TM Forum. It is shared "as is", without warranty of any kind: see [Licence and disclaimer](#licence-and-disclaimer).

This folder tests models and data against SnowTelco, the SID-compliant telecom data model and its synthetic data in [`synthetic_data_generation/Snowflake`](../../synthetic_data_generation/Snowflake). It has three parts:
- **a text-to-SQL benchmark**: 156 questions about SnowTelco's business, each with the SQL that answers it from one of the semantic views, split into 125 for training and 31 for evaluation, in the format of OTel's training data;
- **a scorer** that runs a model's SQL on an install, safely, and compares its result with the reference answer;
- **a data check** that reports, read-only, the checks the generator stored when it built the data.

No one needs access to anyone else's account. The training data and the reference answers are in [`data/`](data/), and each user scores against their own install.

## Contents

- [What is in the data](#what-is-in-the-data)
- [Before you start](#before-you-start)
- [Check an install](#check-an-install)
- [Score a model](#score-a-model)
- [Train on the data](#train-on-the-data)
- [Rebuild the benchmark](#rebuild-the-benchmark)
- [Baseline](#baseline)
- [How the scoring works](#how-the-scoring-works)
- [Costs](#costs)
- [Layout](#layout)
- [Licence and disclaimer](#licence-and-disclaimer)

## What is in the data

The questions are the verified queries of twelve of the thirteen semantic views. The thirteenth, `SV_AI_COST`, is left out, because it reads the usage history of the account it runs in, not SnowTelco's data. So is one question, `SV_NETWORK.vq_backhaul_hot_links`: it asks for a top 10 with sites tied at the tenth place, so which of them its answer holds changes from one run to the next. The export checks every top-N question for such a tie, and stops if it finds one it does not know. Each view is split the way OTel's [`training/llm/grpo_common/split_eval.py`](../../training/llm/grpo_common/split_eval.py) splits its sources: 20% held out for evaluation with seed 7, at least one question per view, never the whole view.

| File | Rows | What it is |
| --- | --- | --- |
| `data/text_to_sql_train.jsonl` | 125 | training examples |
| `data/text_to_sql_eval.jsonl` | 31 | evaluation examples, never used for training |
| `data/summary.json` | | the questions per view and split, the split's settings and what is left out |

Each line is one example in the format of OTel's training data, so Axolotl reads it as it is:

```json
{
  "messages": [
    {"role": "user", "content": "You write one Snowflake SQL query ... Question: What is the monthly customer churn rate by segment?"},
    {"role": "assistant", "content": "SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE METRICS customer_churn_rate, ...)"}
  ],
  "unmask": true,
  "flow": "text_to_sql",
  "source_id": "snowtelco__SV_CUSTOMER_BASE__vq_churn_by_segment",
  "source_repo": "snowtelco",
  "source_spec_id": null,
  "source_version": null,
  "ground_truth": "{\"question\": ..., \"reference\": ..., \"source\": \"SV_CUSTOMER_BASE\", \"id\": \"SV_CUSTOMER_BASE.vq_churn_by_segment\", \"reference_result\": {...}}"
}
```

- **The prompt** has the instructions, a summary of the semantic view the question is about and the question. The summary lists the view's tables, relationships, dimensions and metrics, with their descriptions and the view's SQL-writing rules. It is built from the same file as the view, without the verified queries, so no prompt holds any question's answer: the export checks this and stops if one does. When the answer keeps only its first N rows, the prompt's question ends "Show the top N.", because the question alone does not say how many.
- **The answer** is the verified query's SQL, a query on `SEMANTIC_VIEW(...)`.
- **`ground_truth`**, as in OTel's GRPO data, is a JSON string with the question as the view states it, the reference SQL, the view (`source`), the question's `id` (its view and name, unique in the benchmark) and the reference answer. The reference answer is the result of the reference SQL on the full-scale load: its columns, its first 200 rows, its row count and a fingerprint of the full result.

Every customer, person and company in the answers is fictional, but identifiers such as tax numbers are realistic and may coincide with real ones: never use them to contact anyone (see the data folder's [Synthetic personal data](../../synthetic_data_generation/Snowflake/README.md#synthetic-personal-data)).

## Before you start

- **Python 3.8 or later**, tested on 3.8 to 3.11, and the Snowflake connector. The version you installed SnowTelco with does:

  ```bash
  cd harness/Snowflake
  python -m venv .venv && . .venv/bin/activate
  pip install -r requirements.txt
  ```

- **To train on the data**, nothing else: it is all in `data/`.
- **To check an install or score a model on it**, a SnowTelco install, built by the steps in [`synthetic_data_generation/Snowflake`](../../synthetic_data_generation/Snowflake/README.md#install-step-by-step), and a connection to it in `~/.snowflake/connections.toml`, as in the install steps. The scripts take the connection's name with `--connection`, or use `SNOWFLAKE_DEFAULT_CONNECTION_NAME`, then `default`. They open their sessions with their own role and warehouse, whatever the connection's defaults are: `SID_ANALYST` to score and run models, and `SID_ADMIN` to check the data. The deploy grants both to the person who installs it.
- **To ask a model through Cortex**, the role `SID_ANALYST` needs to be able to call `AI_COMPLETE`, which it can on an account with Snowflake's defaults, where the `PUBLIC` role has it (see [Cortex AI Functions privileges](https://docs.snowflake.com/en/user-guide/snowflake-cortex/aisql-privileges-and-access)), and the model must be available in your region or through cross-region inference.

## Check an install

```bash
python check_data.py --connection <name>
```

The check reads what the generator stored when it built the data, without changing anything:
- **build**: which data load the semantic layer was built from;
- **consistency**: every check of the generator's validate phase, such as keys, realism and the storyline;
- **realism**: the scorecard of public benchmarks, such as market shares, ARPU and churn, each within its band or off;
- **reconciliation**: the scorecard's measures recomputed from the semantic views, each within its tolerance;
- **defects**: the answer key of the documented data defects, by class.

It exits with 1 if a consistency check failed, if a measure did not reconcile, or if more benchmarks are off than `--allowed-off` allows. The default is 1: the 2P bundle ARPU is documented as off (see the data guide's "How realistic it is"). `--json report.json` also writes the report to a file. On the full-scale load:

```text
build:          load synth_20261205_171448 of 2026-12-05 10:04:24.685000, 2,969,769 customers; semantic layer built 2026-12-05 15:25:44.829000-08:00
consistency:    772 of 772 checks OK (run 2026-12-05 10:21:27.763000): KEYS OK 655, REALISM OK 37, STORY OK 80
realism:        210 of 212 benchmarks within their band: N/A 1, OFF 1, OK 210
    OFF  Receita bundle_arpu_2p_eur_month 2025: 29.06 outside 16.97 to 22.97
reconciliation: 174 of 174 measures within tolerance
defect key:     1,662,899 defects: Migration leftover 980,519, Late usage 435,184, Address 79,954, Contact 72,923, Name 56,040, Duplicate 29,338, Identifier 8,941
result:         all checks pass
```

## Score a model

**1. Check the scorer on your install**, once:

```bash
python selftest.py --connection <name>
```

This scores answers whose outcome is known, and fails if any outcome differs. Each verified query must match its reference, also with its columns reordered. A changed query must not match. Statements that write or call procedures must be refused before they run, and a read of `SID_RAW`, which the scoring role cannot see, must fail. It takes one to two minutes.

**2. Ask the model the evaluation questions.** Through any server with the OpenAI chat completions API, such as the vLLM, SGLang, llama.cpp or Ollama servers of OTel's [`inference`](../../inference) recipes:

```bash
python run_model.py --backend openai --base-url http://localhost:8000/v1 --model <model> [--api-key-env VAR]
```

If the server needs a key, `--api-key-env` names the environment variable that holds it: the key is never on the command line. Or through Snowflake's Cortex `AI_COMPLETE`, as the read-only role `SID_ANALYST`:

```bash
python run_model.py --backend cortex --connection <name> --model gemma-4-31b
```

Each prompt goes to the model unchanged, at temperature 0, and the answers go to `runs/<backend>_<model>_eval/predictions.jsonl` with their token counts. `--name` sets the run's folder. A run that stops resumes with the same `--name`: it keeps the answers it has and asks again the questions whose call failed. `--limit N` asks only the first N questions, and `--split train` asks the training questions.

**3. Score the answers on your install:**

```bash
python score.py runs/<run>/predictions.jsonl --connection <name>
```

The scorer prints each question's outcome and writes `score.json` next to the predictions. See [How the scoring works](#how-the-scoring-works).

**Without Snowflake**, a system that runs its SQL elsewhere can add each result to its predictions, as `{"id": ..., "result": {"columns": [...], "rows": [[...]]}}`, and score them against the stored reference answers:

```bash
python score.py predictions.jsonl --offline
```

The reference answers come from the full-scale load, so offline scores hold only on a load built the same way, with the same seed and scale. One reference answer, `SV_SALES.vq_digi_prices`, has more than 200 rows: offline, it is credited only by an exact match of its fingerprint.

## Train on the data

The files are OTel's training format, so they go to OTel's recipes as they are:
- **supervised fine-tuning**: point a recipe in [`training/llm`](../../training/llm), such as Axolotl's, at `data/text_to_sql_train.jsonl`. Axolotl reads `messages` and trains on the assistant's turn, the SQL;
- **reinforcement learning**: the `ground_truth` field holds what a reward needs. A reward that runs the SQL can use `snowtelco_sql.py`, the scorer's guard and comparison, and one that judges the SQL can use the reference.

Keep `data/text_to_sql_eval.jsonl` out of training, and score on it.

## Rebuild the benchmark

After you change the semantic views' verified queries, rebuild the files:

```bash
python export_benchmark.py --connection <name>
```

This runs every verified query on the install as `SID_ANALYST`, and stops without writing anything if one fails, or if a top-N question not left out has rows tied at its cut-off. It takes one to three minutes on the full-scale load, less when the answers are in Snowflake's result cache. `--no-answers` builds the files without connecting, without the reference answers that offline scoring needs, so it overwrites `data/` with files that cannot be scored offline.

The split shuffles each view's questions in the order of its verified queries, with one random generator for all views, as `split_eval.py` does. While the views and their verified queries stay as they are, every question keeps its split. Adding, removing or reordering verified queries can move questions between the splits, so a model trained on the old training split may then have seen a new evaluation question: retrain after you rebuild, or score only the questions that stayed in the evaluation split.

## Baseline

`gemma-4-31b` on Cortex, an open model of the Gemma 4 family that OTel 2.0 builds on, without fine-tuning, on the 31 evaluation questions:

| Measure | Score |
| --- | --- |
| Exact match (accuracy) | 6 of 31 (19.4%) |
| Covers the answer | 6 of 31 (19.4%) |
| Mean column recall | 0.56 |
| Outcomes | 6 match, 24 mismatch, 1 error |
| Tokens | 258,209 in, 2,418 out |

The model writes SQL on the right view for every question, and 30 of its 31 queries run, but it often leaves out supporting measures and filters: 25 of its answers hold some of the reference columns, and 6 all of them. For "How much roaming was billed after its month of use?", it returns the late roaming but not the month's total roaming beside it. It is a starting point for fine-tuning on the training split.

## How the scoring works

**Safety.** The SQL comes from a model, so the scorer treats it as untrusted:
- it accepts only a single `SELECT` or `WITH` statement, and refuses anything that writes, changes or calls, before it reaches Snowflake;
- it opens its session as `SID_ANALYST` on `SID_BI_WH`, whatever the connection's default role, and turns secondary roles off, so none of the user's other roles applies. `SID_ANALYST` can only read the analytics layer;
- it sets a statement timeout and a query tag, `snowtelco-harness`, and stops reading a result after 100,000 rows.

**Comparison.** The scorer runs the reference SQL and the model's SQL on the same install. It compares the results as multisets of rows, ignoring the order of rows and columns and the column names, with numbers to 6 significant digits and dates as ISO text. Because both run on the same install, the score holds on any load.

**Measures**, from strict to lenient:
- **exact match**, the accuracy: the result is the reference answer;
- **covers the answer**: the result holds every column of the reference with the same values row for row, perhaps with extra columns. Every exact match covers its answer;
- **column recall**, per question: the share of the reference columns whose values appear in a column of the result, when the row counts agree. Its mean is partial credit.

`score.json` has the three measures overall and by view, each question's outcome and measures, and what went wrong: the error or the row counts.

## Costs

- **Scoring** runs the reference and the model's SQL on `SID_BI_WH`, a Small warehouse: the evaluation split takes under a minute, and repeated queries are served from Snowflake's result cache without the warehouse.
- **Cortex models** bill AI credits per token: the baseline run cost about 0.022 AI credits at `gemma-4-31b`'s rates, in Snowflake's Service Consumption Table. Resource monitors do not cap AI credits, so check a model's rates before a large run.
- **The data check** reads stored results, in seconds.

## Layout

```text
harness/Snowflake/
├── data/                   the benchmark: training and evaluation examples, with reference answers
├── check_data.py           report the checks stored on an install, read-only
├── export_benchmark.py     build data/ from the semantic views' verified queries
├── run_model.py            ask a model the questions: OpenAI-compatible server or Cortex
├── score.py                score a model's SQL, live on an install or offline
├── selftest.py             check the scorer on an install
├── snowtelco_sql.py        the read-only session, the SQL guard and the comparison
└── requirements.txt
```

`runs/`, where the runs' predictions and scores go, is not tracked.

## Licence and disclaimer

This folder's code is licensed under the Apache License, Version 2.0, like the rest of this repository: see [`NOTICE`](NOTICE). The benchmark is built from the semantic views and data of [`synthetic_data_generation/Snowflake`](../../synthetic_data_generation/Snowflake), whose [`NOTICE`](../../synthetic_data_generation/Snowflake/NOTICE) lists the third-party content they draw on and its terms.

It is shared "as is", without warranty of any kind. It is a personal project: not a Snowflake product, solution or service, not endorsed or supported by Snowflake, and not affiliated with, endorsed by or certified by TM Forum.
