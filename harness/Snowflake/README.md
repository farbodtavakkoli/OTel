# SnowTelco harness: a text-to-SQL benchmark and data checks, compatible with Snowflake

> [!IMPORTANT]
> **A personal project, not a Snowflake project.** It is made and shared in a personal capacity. It is not a Snowflake product, solution, service or reference architecture. Snowflake does not endorse or support it, so please do not open Snowflake Support cases about it, and nothing in it is a commitment or an offer by Snowflake. It is compatible with Snowflake, which you need to score against a live install. It is not affiliated with, endorsed by or certified by TM Forum. It is shared "as is", without warranty of any kind: see [Licence and disclaimer](#licence-and-disclaimer).

This folder tests models and data against SnowTelco, the SID-compliant telecom data model and its synthetic data in [`synthetic_data_generation/Snowflake`](../../synthetic_data_generation/Snowflake). It has:
- **a text-to-SQL benchmark** on twelve of SnowTelco's semantic views: 156 curated questions, each stating exactly what to return, with the SQL that answers it. 106 are for training, 27 are held out on the same views, and 23 are on three views that no training file holds. There are also 2,088 synthetic questions, written by Gemma models for queries this folder generated and ran. All are in the format of OTel's training data;
- **three ways to score** a model's SQL: by running it on an install, which is the headline; by its structure, with no Snowflake at all; or from results you ran elsewhere;
- **a comparison tool** with confidence intervals and paired tests, and **a reward** for OTel's GRPO recipe that needs no Snowflake, GPU or judge;
- **a data check** that reports, read-only, the checks the generator stored when it built the data.

No one needs access to anyone else's account. The training data, the reference answers and the baselines' answers are in this folder, and each user scores against their own install, or with no install.

**Which data.** The benchmark's reference answers come from SnowTelco's release V3.1, the load of 5 December 2026, and its prompts from that release's semantic views, kept in [`views/`](views). The data folder now builds release V5 (29 December 2026), whose figures differ, so a model scored live on a new install is marked down wherever V5's data differs. On such an install, score structurally, or [rebuild the benchmark](#rebuild-the-benchmark) from it.

## Contents

- [Test your own model](#test-your-own-model)
- [What is in the data](#what-is-in-the-data)
- [Before you start](#before-you-start)
- [Check an install](#check-an-install)
- [Score a model](#score-a-model)
- [Compare models](#compare-models)
- [Train on the data](#train-on-the-data)
- [Fine-tune and evaluate](#fine-tune-and-evaluate)
- [Rebuild the benchmark](#rebuild-the-benchmark)
- [Baselines](#baselines)
- [How the scoring works](#how-the-scoring-works)
- [Costs](#costs)
- [Layout](#layout)
- [Licence and disclaimer](#licence-and-disclaimer)

## Test your own model

The first three steps need no Snowflake.

**1. Serve the model** on any server with the OpenAI chat completions API, such as the vLLM, SGLang, llama.cpp or Ollama recipes in [`inference`](../../inference). The prompts are at most 3,160 tokens with Gemma's tokenizer and 4,421 with Claude's (see [The prompts](#the-prompts)), so an 8,192-token context holds a prompt and its answer:

```bash
vllm serve <checkpoint> --max-model-len 8192 --served-model-name my-model
```

**2. Ask it the questions** of both evaluation splits, on the views it trained on and on views it never saw:

```bash
cd harness/Snowflake
python run_model.py --backend openai --base-url http://localhost:8000/v1 --model my-model --split eval --concurrency 8
python run_model.py --backend openai --base-url http://localhost:8000/v1 --model my-model --split unseen --concurrency 8
```

Reasoning in `<think>` tags is dropped from the answers. For a reasoning model, either raise `--max-tokens`, or turn thinking off, as OTel's recipes do for Qwen3 and Gemma 4, with `--extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'`. The synthetic splits, `--split synthetic_eval` and `--split synthetic_unseen`, add 419 questions for tighter intervals.

**3. Score the answers** by the structure of their SQL, with no Snowflake:

```bash
python score.py runs/openai_my-model_eval/predictions.jsonl --structural
```

On a SnowTelco install, score them by running the SQL instead, which is the headline measure (see [Score a model](#score-a-model)):

```bash
python score.py runs/openai_my-model_eval/predictions.jsonl --connection <name>
```

**4. Compare the model** with the baselines in [`results/`](results), on the same split and the same measure:

```bash
python compare.py results/cortex_gemma-4-31b_eval/score_structural.json runs/openai_my-model_eval/score_structural.json
```

The structural score is a lower bound on the execution score. On 2,964 baseline answers it never credited a wrong one, but it missed 15% of the right ones (see [The structural score](#the-structural-score)). So compare structural scores with structural scores and execution scores with execution scores. `compare.py` refuses to mix them. To measure a fine-tuned model, compare it with the model it started from: see [Fine-tune and evaluate](#fine-tune-and-evaluate).

## What is in the data

| Split | File | Questions | Views | For |
| --- | --- | --- | --- | --- |
| `train` | `data/text_to_sql_train.jsonl` | 106 | 9 | training |
| `eval` | `data/text_to_sql_eval.jsonl` | 27 | 9 | evaluation on the views a model trained on |
| `unseen` | `data/text_to_sql_unseen.jsonl` | 23 | 3 | evaluation on views no training file holds |
| `synthetic_train` | `data/synthetic_train.jsonl` | 1,669 | 9 | more training |
| `synthetic_eval` | `data/synthetic_eval.jsonl` | 300 | 9 | more evaluation on the seen views |
| `synthetic_unseen` | `data/synthetic_unseen.jsonl` | 119 | 3 | more evaluation on the unseen views |
| GRPO | `data/grpo_train.jsonl` | 1,775 | 9 | both training splits without their answers, for reinforcement learning |

`data/views.json` holds each view's items, which the structural score reads. `data/summary.json` holds the questions per view and split, the settings, and what is left out.

- **The curated questions** are the verified queries of twelve of the thirteen semantic views:
  - `SV_AI_COST` is left out, because it reads the usage history of the account it runs in, not SnowTelco's data.
  - One question is left out too: `SV_NETWORK.vq_backhaul_hot_links` has sites tied at the tenth place of its top 10, so which of them its answer holds changes from one run to the next. The export checks every top-N question for such a tie.
- **The unseen views** are `SV_DIGITAL`, `SV_PARTNERS` and `SV_RISK`. All their questions are in `unseen` and `synthetic_unseen`. They test whether a model learned to read a semantic view or only learned the views it trained on.
- **The seen views**, the other nine, are each split the way OTel's [`split_eval.py`](../../training/llm/grpo_common/split_eval.py) splits its sources: 20% held out with seed 7, at least one question per view. Three questions that compose queries (a join of two semantic view queries, or an aggregate over one) always go to training, because the structural score cannot judge them.
- **No overlap**: a model trained on `train` and `synthetic_train` has seen no evaluation question and no view of the two unseen splits. The generator drops any synthetic query that matches a curated evaluation question.

### The questions

Every question states what to return. The views' own questions are written for people, and they leave a model to guess which supporting columns to return. With them, 11 of the first baseline's 24 wrong answers were right but returned fewer columns. So [`spec/`](spec) rewords the questions, one file per view, and names the columns each question requires:

```json
"SV_PARTNERS.vq_top_dealers": {
  "original": "Which dealers sold the most in 2025, and how often were their commissions clawed back?",
  "question": "Which dealers had the most commissioned sales in 2025, and what share of their commissions were clawed back?",
  "required": ["COMMISSIONED_SALES", "CLAWBACK_RATE", "PARTNER"]
}
```

- **Rewording**: 133 of the 156 questions are reworded. The queries are unchanged.
- **Required and optional columns**: the required columns are the ones the question asks for. The reference query's other columns, such as a sort key or a code beside a name, are optional: an answer may return them or leave them out. 20 of the 27 `eval` questions have some.
- **Top N**: when the answer keeps only its first N rows, the question ends "Show the first N.".
- **Checks**: the export checks that every required column is in the reference answer, that the required columns tell its rows apart, and that no question names a column or a table.

The spec was frozen before the baselines ran. Any later change to it means running every model again.

### The prompts

Each prompt has the instructions, the period the data covers (1 October 2024 to 23 November 2026), a summary of the question's semantic view, and the question. No prompt holds a verified query. There are two forms:
- **compact**, the default, is the prompt in the data files. Its budget is 3,300 tokens, estimated at 3.3 characters a token. It lists:
  - every item the reference query uses, and the view's time dimensions;
  - as many of the view's other items as the budget allows, 38 to 79 of them, chosen the same way each time, with their descriptions cut to 160 characters;
  - the sentences of the view's rules that name a listed item.
- **full** is the whole view: every table, relationship, dimension, metric, description and rule. `run_model.py --prompt full` builds it from the semantic view files.

The prompt lengths, in each model's own tokens. For Qwen3, the base model of OTel's fine-tuning configs, the count is of the prompt text, measured with its tokenizer. The others are the counts the models reported in the baselines, with their chat templates:

| Prompt | Qwen3 | Gemma 4 | Llama 3.1 | Claude |
| --- | --- | --- | --- | --- |
| compact | 2,053 to 2,933 | 2,337 to 3,160 | 2,043 to 2,749 | 3,251 to 4,421 |
| full | 2,556 to 14,174 | 2,886 to 15,723 | not run | 4,010 to 22,255 |

**Fitting OTel's recipes.** With the Qwen3, Gemma and Llama tokenizers, a compact prompt and its answer fit the 4,096-token sequence of OTel's supervised fine-tuning configs; with Qwen3's they take 3,022 tokens at most. Other tokenizers count differently: Claude's counts about 45% more than Gemma's. So check the lengths before you train with another one, because Axolotl drops or truncates longer rows. Full prompts need a 16,384-token context with the Qwen3 or Gemma tokenizers, and more with Claude's.

**What the compact prompt measures.** It always lists what the answer needs, among other items, so it tests choosing and combining the right items, not finding them in a whole view. In the baselines, the full prompt changed accuracy by at most two questions per split (see [Baselines](#baselines)).

### Synthetic questions

`generate_synthetic.py` adds questions that the views do not have, in four steps:
1. **Sample and run queries.** It samples queries on each view from six templates, each with real dimension values read from the install:
   - a metric by a dimension;
   - a monthly trend;
   - a two-way breakdown;
   - a top N;
   - a total;
   - a filtered breakdown.

   It runs them read-only, and keeps a query only if:
   - it returns 1 to 60 rows, at least one metric is non-zero, and no rows tie at its LIMIT;
   - a filter does not fix its grouping to one row;
   - it has no row for a missing value of a dimension it groups by. A question that names a dimension's values, as the writer often does, would mark a model wrong for leaving that row out. 12% of the accepted questions had one;
   - it does not add up a month-end count over several months, such as the customers consenting at each month end over a quarter. The view sums those into customer-months, but a question asks for customers. 1% of the accepted questions did;
   - it does not match a curated evaluation question.
2. **Write a question.** `gemma-4-31b` writes a question for each query, from the query and its items' descriptions.
3. **Judge the question.** `gemma-4-26b-a4b` checks the question against the query. It lists the outputs the question does not ask for, the filters it does not state, and anything it asks for that the query does not return. The question is kept only when all three lists are empty. An evaluation question must also pass `gemma-4-31b`.
4. **Assign a split.** Each combination of metrics and dimensions goes to `synthetic_eval` or `synthetic_train` by a hash, 15% to evaluation, so no evaluation question shares its combination with a training one. The unseen views' queries all go to `synthetic_unseen`.

**Audit.** 40 synthetic questions were checked one at a time against their queries and the items' definitions. They were drawn with seed 7 across the three splits (20 training, 12 evaluation, 8 unseen), the views and the templates, before the last two checks. 37 of the 40 are faithful (92.5%, 95% interval 80% to 97%). The three that are not:
- `SV_REVENUE.syn_00048` asks for the value of credit notes, but its metric counts them. The check for missing values removed it later;
- `SV_DELIVERY.syn_00096` asks "for each customer segment", but its query groups by the segment's code, not its name;
- `SV_DIGITAL.syn_00006` asks how many of the accounts with biometric sign-in are open, but its metric counts all open accounts.

So a model that answers every question as asked could still miss a few percent of the synthetic questions.

**Biases.** The synthetic questions are simpler than the curated ones:
- **Shape**: one or two dimensions, equality filters, no composed query, and wording shaped by the templates.
- **Judge misses**: the judges miss subtle errors. In calibration, both accepted a count asked as an amount, where the metric's own description is ambiguous.
- **Gemma-written**: a Gemma model wrote every question, and Gemma models may find its wording easier than other models do.

So report curated and synthetic scores separately, and treat the synthetic splits as a larger, noisier sample that gives tighter intervals.

### The format

Each line is one example in the format of OTel's training data, so Axolotl reads it as it is:

```json
{
  "messages": [
    {"role": "user", "content": "You write one Snowflake SQL query ... Question: What was the customer churn rate in each month of the data, by segment?"},
    {"role": "assistant", "content": "SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE METRICS customer_churn_rate, ...)"}
  ],
  "unmask": true,
  "flow": "text_to_sql",
  "source_id": "snowtelco__SV_CUSTOMER_BASE__vq_churn_by_segment",
  "source_repo": "snowtelco",
  "source_spec_id": null,
  "source_version": null,
  "ground_truth": "{\"question\": ..., \"reference\": ..., \"source\": \"SV_CUSTOMER_BASE\", \"id\": ..., \"required\": [...], \"original_question\": ..., \"reference_result\": {...}}"
}
```

- **`ground_truth`**, as in OTel's GRPO data, is a JSON string. It holds:
  - the question as asked, with the reference SQL;
  - the view (`source`) and the question's `id`, its view and name, unique in the benchmark;
  - the required columns and the view's original question;
  - the reference answer: the result of the reference SQL on the full-scale load, with its columns, its first 200 rows, its row count and a fingerprint of the full result.
- **Synthetic examples** have the flow `text_to_sql_synthetic`. Their `ground_truth` also records the template, the writer and the judges.
- **The GRPO file** has the same `ground_truth`, but its `messages` hold only the question, with no answer, as OTel's GRPO recipes expect. Its rows alternate between views.

Every customer, person and company in the answers is fictional, but identifiers such as tax numbers are realistic and may coincide with real ones: never use them to contact anyone (see the data folder's [Synthetic personal data](../../synthetic_data_generation/Snowflake/README.md#synthetic-personal-data)).

## Before you start

- **Python 3.8 or later.** The tests pass on 3.8, 3.11 and 3.15, and the scripts that use Snowflake ran on 3.11.
- **To train, or to score structurally**, nothing else. The data is all in `data/`, and the structural score and the GRPO reward use the standard library only. The tests, which need no Snowflake, check this: `python tests/test_structural.py` and `python tests/test_compare_reward.py`, or `python -m pytest tests`.
- **To ask a model on a server**, only the server. `run_model.py --backend openai` uses the standard library.
- **To check an install, score live or ask a model through Cortex**, you need three things:
  - **The Snowflake connector.** The version you installed SnowTelco with works:

    ```bash
    cd harness/Snowflake
    python -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    ```

  - **A SnowTelco install and a connection to it.** Build the install by the steps in [`synthetic_data_generation/Snowflake`](../../synthetic_data_generation/Snowflake/README.md#install-step-by-step), and add a connection to it in `~/.snowflake/connections.toml`, as in the install steps.
    - The scripts take the connection's name with `--connection`, or else use `SNOWFLAKE_DEFAULT_CONNECTION_NAME`, then `default`.
    - They open their sessions with their own role and warehouse, whatever the connection's defaults are: `SID_ANALYST` to score and to run models, and `SID_ADMIN` to check the data. The deploy grants both to the person who installs it.
  - **For Cortex: access to `AI_COMPLETE` and the model.** The role `SID_ANALYST` needs to be able to call `AI_COMPLETE`. It can on an account with Snowflake's defaults, where the `PUBLIC` role has it (see [Cortex AI Functions privileges](https://docs.snowflake.com/en/user-guide/snowflake-cortex/aisql-privileges-and-access)). The model must also be available in your region or through cross-region inference.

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
python selftest.py --connection <name> [--split unseen]
```

This scores answers whose outcome is known, and fails if any outcome differs. Each check is a different kind of answer to every question:

| Answer | Expected outcome |
| --- | --- |
| the reference query | correct, exact and structural |
| the reference with its columns reordered | correct |
| the reference with only its required columns | correct and structural |
| the reference with an extra column | correct |
| the reference rewritten in standard SQL (`SELECT dim, AGG(metric) FROM view ... GROUP BY`) | correct and structural |
| the reference with a filter or a top N changed | wrong |
| a statement that writes or calls a procedure | refused before it runs |
| a read of `SID_RAW`, which the scoring role cannot see | an error |
| the reference answer carried in the prediction, for `--results` | correct |

It takes one to two minutes. `--structural-only` checks the structural score alone, with no Snowflake.

**2. Ask the model the questions.** Through a server with the OpenAI chat completions API, as in [Test your own model](#test-your-own-model):

```bash
python run_model.py --backend openai --base-url http://localhost:8000/v1 --model <model> [--api-key-env VAR]
```

If the server needs a key, `--api-key-env` names the environment variable that holds it, so the key is never on the command line. Or through Snowflake's Cortex `AI_COMPLETE`, as the read-only role `SID_ANALYST`:

```bash
python run_model.py --backend cortex --connection <name> --model gemma-4-31b
```

Each prompt goes to the model unchanged, at temperature 0. The answers go to `runs/<backend>_<model>_<split>/predictions.jsonl`, with their token counts and their split. The options:

| Option | What it does |
| --- | --- |
| `--split` | the questions to ask (default `eval`) |
| `--prompt full` | use the whole-view prompt, from the semantic view files |
| `--concurrency N` | ask N questions at once (default 1) |
| `--max-tokens N` | the answer's limit (default 1024) |
| `--extra-body JSON` | JSON added to each request to a server |
| `--limit N` | ask only the first N questions |
| `--name` | the run's folder |

A run that stops resumes with the same `--name`. It keeps the answers it has, and asks again the questions whose call failed, including a server's answers that held only reasoning.

**3. Score the answers:**

```bash
python score.py runs/<run>/predictions.jsonl --connection <name>    # live: run the SQL on the install
python score.py runs/<run>/predictions.jsonl --structural           # no Snowflake: compare the SQL's structure
python score.py predictions.jsonl --results                          # no Snowflake: compare results you ran elsewhere
```

The split is the one the predictions record, unless `--split` says otherwise. The scorer prints each question's outcome, the measures with their 95% intervals, and writes `score.json` next to the predictions, or `score_structural.json` with `--structural`. See [How the scoring works](#how-the-scoring-works).

**Results run elsewhere**: a system that runs its SQL on its own copy can add each result to its predictions, as `{"id": ..., "result": {"columns": [...], "rows": [[...]]}}`, and score them against the stored reference answers with `--results`. The reference answers come from the full-scale load, so these scores hold only on a load built the same way, with the same seed and scale. One reference answer, `SV_SALES.vq_digi_prices`, has more than 200 rows, so with `--results` it is credited only by an exact match of its fingerprint.

## Compare models

```bash
python compare.py results/cortex_gemma-4-31b_eval/score.json results/cortex_claude-haiku-5-5_eval/score.json runs/<run>/score.json [--measure correct|structural|exact] [--baseline N] [--by-view] [--markdown]
```

For each run, `compare.py` prints the measure on the questions all runs share, with its 95% Wilson interval. For each run against the baseline, the first file unless `--baseline` says otherwise, it prints:
- the questions both got right, and those only one of them got right;
- McNemar's exact p-value on the questions only one got right;
- the difference in the measure, with its 95% interval from 10,000 paired bootstrap resamples of the questions.

`--by-view` adds a row per view. It refuses runs on different splits, and runs scored in different modes, unless `--measure structural` compares the structural score that every mode records.

**Reading the result.** A difference whose interval includes 0, or whose p-value is above 0.05, is not evidence that one model is better. For McNemar's test to call a difference significant, the questions only one model got right must split at least 6 to 0, 8 to 1 or 10 to 2. On a split of 27 questions, that is a gap of six questions or more. The synthetic splits, with 419 questions, narrow the intervals.

## Train on the data

The files are in OTel's training format, so they go to OTel's recipes as they are.

**Supervised fine-tuning.** Point a recipe in [`training/llm`](../../training/llm), such as Axolotl's, at the two training files. Axolotl's `chat_template` type reads `messages` and trains on the assistant's turn, the SQL:

```yaml
datasets:
  - path: harness/Snowflake/data/text_to_sql_train.jsonl
    ds_type: json
    type: chat_template
    field_messages: messages
    roles_to_train: ["assistant"]
  - path: harness/Snowflake/data/synthetic_train.jsonl
    ds_type: json
    type: chat_template
    field_messages: messages
    roles_to_train: ["assistant"]
```

The curated examples are few: 106 of them. The synthetic ones are many but simpler (see [Synthetic questions](#synthetic-questions)). Score the model on the curated and the synthetic evaluation splits separately.

**Reinforcement learning (GRPO).** `data/grpo_train.jsonl` holds both training splits without their answers, as OTel's GRPO recipes expect. The reward, [`reward.py`](reward.py), scores the SQL structurally, so it needs no Snowflake, no GPU and no judge model. A completion gets:
- 1 when its SQL matches the reference structurally;
- 0.5 times its partial credit when it parses but does not match: the F1 of its outputs, filters and top N against the reference's;
- 0 when it does not parse;
- minus 0.2 when the length limit cut it off, as in OTel's judges.

There are two ways to use it:
- **OTel's Axolotl GRPO recipe** imports its reward as `judge_reward` from `GRPO_COMMON_DIR`. [`grpo/judge_reward.py`](grpo/judge_reward.py) gives the reward that name, so pointing `GRPO_COMMON_DIR` at that folder makes the recipe score SQL instead of calling its judge:

  ```bash
  GRPO_COMMON_DIR=$PWD/harness/Snowflake/grpo python training/llm/axolotl/grpo/train_llm_grpo_axolotl.py \
      --config training/llm/axolotl/grpo/grpo_bench.yaml --data harness/Snowflake/data/grpo_train.jsonl
  ```

  The tests check the interface the recipe calls: `score_batch`, `question_text` and `RUBRIC_VERSION`. A GRPO run itself has not been tried.
- **Any TRL trainer**: `reward.sql_reward(prompts, completions, ground_truth=...)` is a TRL reward function.

A structural reward has a cost: it does not credit SQL that is right in another form (see [The structural score](#the-structural-score)), so it can steer a model toward the reference's style. Keep the evaluation splits out of training, and score them by execution when you can: see [Fine-tune and evaluate](#fine-tune-and-evaluate).

## Fine-tune and evaluate

A fine-tuned model is measured against the model it started from, on questions it did not train on. Only scoring by execution needs Snowflake.

**1. Score the base model first**, untuned, on the four evaluation splits. The baselines in [`results/`](results) were served by Cortex. OTel's GRPO recipes start from Gemma 4 31B and Llama 3.1 8B, which have Cortex baselines, but the same model served another way may not score the same, and its SFT recipes' Qwen3-8B has none. So serve the checkpoint you will train, the way you will serve the tuned one:

```bash
vllm serve <checkpoint> --max-model-len 8192 --served-model-name base
```

```bash
cd harness/Snowflake
for split in eval unseen synthetic_eval synthetic_unseen; do
  python run_model.py --backend openai --base-url http://localhost:8000/v1 --model base --split $split --concurrency 8
  python score.py runs/openai_base_$split/predictions.jsonl --structural
done
```

Add the `--extra-body` a reasoning model needs (see [Test your own model](#test-your-own-model)), and keep every option the same for the tuned model.

**2. Train on the training files only**, as in [Train on the data](#train-on-the-data): `text_to_sql_train.jsonl` and `synthetic_train.jsonl` for supervised fine-tuning, or `grpo_train.jsonl`, the same 1,775 questions without their answers, for GRPO.
- No question or reference query of an evaluation split is in them.
- Each training prompt holds only its own view, so the three unseen views' schemas are in none. One metric's description in `SV_CARE` names `SV_RISK`.
- Choose checkpoints and settings on training questions you hold back, not on an evaluation split: a split used to choose is no longer held out.
- The baselines' answers in `results/` are for comparison, not for training (see [`NOTICE`](NOTICE)).

**3. Ask the tuned model the same questions, the same way**: the same splits, with the same `--prompt`, `--max-tokens` and `--extra-body`. The default prompts are the training files' user turns, so the model sees the format it learned. Serve it under another name, or give its runs a `--name`: a run whose folder exists resumes, and would keep the base model's answers. A LoRA adapter can be served on its base, so one server answers as both `base` and `tuned`:

```bash
vllm serve <checkpoint> --max-model-len 8192 --served-model-name base \
    --enable-lora --max-lora-rank 64 --lora-modules tuned=<adapter>
```

`--max-lora-rank` must be at least the adapter's rank: 64 in OTel's LoRA SFT configs, 16 in its GRPO ones. Or merge the adapter into the checkpoint and serve that. Then run the loop of step 1 with `--model tuned`.

**4. Compare after with before**, split by split, on the same measure. The first file is the baseline, so the difference is the tuned model's gain:

```bash
python compare.py runs/openai_base_unseen/score_structural.json runs/openai_tuned_unseen/score_structural.json
```

Read `unseen` and `synthetic_unseen` first. A gain there is a gain at reading a semantic view the model never saw. A gain on `eval` and `synthetic_eval` alone may be the model learning the nine views it trained on, which does not carry over to a new view. The curated splits are small, 27 and 23 questions, so a gain must be about six questions to be significant on them (see [Compare models](#compare-models)). The synthetic splits, 300 and 119, detect smaller gains.

**5. Score by execution when you can**, with `score.py --connection`. The structural score misses right answers written in another form. A model trained on the references, by supervised fine-tuning or the structural reward, learns their form, so the structural score misses fewer of its right answers, and its structural gain can overstate its execution gain.

**Choosing a GRPO reward.** The structural reward, [`reward.py`](reward.py), costs nothing and needs no install. A reward that ran each completion and compared its result would match the headline measure, but each completion would be a query. [`grpo_bench.yaml`](../../training/llm/axolotl/grpo/grpo_bench.yaml) samples 8 completions per prompt, so one pass over the 1,775 prompts runs 14,200 queries, billed as warehouse time, and each step waits for its batch. None ships with this folder. Its parts are here:
- `snowtelco_sql.check_select` refuses SQL that is not one query;
- `snowtelco_sql.analyst_session` runs it as the read-only role;
- `score.judge` compares its result with the reference's;
- each training row holds its reference result.

**What has not been tried.** No fine-tuning or GRPO run has used these files, so there are no recommended settings and no expected gains. The curated training split is small, 106 questions. The synthetic one adds 1,669, simpler and written by Gemma models; whoever trains on them is responsible for those models' terms (see [Synthetic questions](#synthetic-questions) and [`NOTICE`](NOTICE)).

## Rebuild the benchmark

After you change the semantic views' verified queries or the spec, or to score live on an install of a later release, rebuild the curated files. For a later release, first point `SEMANTIC` in [`prompts.py`](prompts.py) at `../../synthetic_data_generation/Snowflake/semantic`; the spec covers the thirteen views of release V3.1, so the export stops on any new verified query until the spec has an entry for it:

```bash
python export_benchmark.py --connection <name> [--prompt compact|full] [--out <folder>]
```

This runs every verified query on the install as `SID_ANALYST`. It stops without writing anything in any of these cases:
- a query fails;
- a top-N question has rows tied at its cut-off;
- a required column is not in its answer, or does not tell its rows apart;
- a question has no spec entry, or its spec entry's original question no longer matches the view's.

It takes about a minute on the full-scale load. `--no-answers` builds the files without connecting, and without the reference answers that `--results` needs.

Then rebuild the synthetic files, which reads the curated evaluation questions to avoid them:

```bash
python generate_synthetic.py --connection <name> [--train-per-view 220] [--unseen-per-view 50] [--threads 8]
```

It caches every query and every model call in `runs/synthetic/cache.jsonl`, so a run that stops starts again where it stopped, and a second run makes no new calls. It took 38 minutes and 0.37 AI credits.

**Splits after a rebuild.** The split shuffles each view's questions in the order of its verified queries, with one random generator for all views, as `split_eval.py` does. While the views and their verified queries stay as they are, every question keeps its split. Adding, removing or reordering verified queries can move questions between the splits, so a model trained on the old training split may then have seen a new evaluation question. Retrain after you rebuild, or score only the questions that stayed in the evaluation split.

## Baselines

Six models on Cortex, none of them fine-tuned, ran with the compact prompts at temperature 0, with an answer limit of 1,024 tokens:
- `gemma-4-31b` and `gemma-4-26b-a4b`, of the Gemma 4 family that OTel 2.0 builds on;
- `llama3.1-8b`, the base model of OTel's `grpo_bench_llama31_8b.yaml`;
- Claude Haiku, Sonnet and Opus 5.5, for reference. Opus ran on the curated splits only, for its cost.

Their answers and scores are in [`results/`](results), one folder per model and split, so a new model can be compared with them without asking them again.

Execution accuracy, with 95% intervals:

| Model | eval (27) | unseen (23) | synthetic_eval (300) | synthetic_unseen (119) |
| --- | --- | --- | --- | --- |
| `gemma-4-31b` | 85% (68% to 94%) | 96% (79% to 99%) | 91% (88% to 94%) | 97% (93% to 99%) |
| `gemma-4-26b-a4b` | 37% (22% to 56%) | 43% (26% to 63%) | 55% (49% to 60%) | 61% (52% to 70%) |
| `llama3.1-8b` | 4% (1% to 18%) | 9% (2% to 27%) | 7% (4% to 10%) | 13% (8% to 20%) |
| `claude-haiku-5-5` | 89% (72% to 96%) | 83% (63% to 93%) | 81% (76% to 85%) | 92% (85% to 95%) |
| `claude-haiku-5-5`, 4,096 tokens | 89% (72% to 96%) | 91% (73% to 98%) | 85% (81% to 89%) | 95% (89% to 98%) |
| `claude-sonnet-5-5` | 96% (82% to 99%) | 96% (79% to 99%) | 88% (84% to 91%) | 96% (91% to 98%) |
| `claude-opus-5-5` | 100% (88% to 100%) | 96% (79% to 99%) | not run | not run |

Structural score, with no Snowflake, with 95% intervals:

| Model | eval (27) | unseen (23) | synthetic_eval (300) | synthetic_unseen (119) |
| --- | --- | --- | --- | --- |
| `gemma-4-31b` | 74% (55% to 87%) | 70% (49% to 84%) | 87% (83% to 90%) | 96% (91% to 98%) |
| `gemma-4-26b-a4b` | 33% (19% to 52%) | 30% (16% to 51%) | 41% (35% to 46%) | 50% (41% to 58%) |
| `llama3.1-8b` | 0% (0% to 12%) | 0% (0% to 14%) | 2% (1% to 5%) | 1% (0% to 5%) |
| `claude-haiku-5-5` | 74% (55% to 87%) | 78% (58% to 90%) | 69% (64% to 74%) | 80% (72% to 86%) |
| `claude-haiku-5-5`, 4,096 tokens | 74% (55% to 87%) | 65% (45% to 81%) | 71% (65% to 76%) | 82% (75% to 88%) |
| `claude-sonnet-5-5` | 89% (72% to 96%) | 65% (45% to 81%) | 77% (72% to 81%) | 88% (81% to 93%) |
| `claude-opus-5-5` | 85% (68% to 94%) | 78% (58% to 90%) | not run | not run |

What the baselines show:
- **The small models fail on syntax, which training can fix.** `llama3.1-8b` gets 1 of 27 `eval` questions right, and 22 of its 26 wrong answers do not compile: they name an item that does not exist, or put it under the wrong table. `gemma-4-26b-a4b` fails the same way on 12 of its 17. These are the forms that the training splits teach.
- **The curated splits cannot rank the strong models.** On 27 and 23 questions, `gemma-4-31b`, Haiku, Sonnet and Opus are all within each other's intervals. Even Opus against `gemma-4-31b` on `eval`, 27 against 23 questions, gives McNemar p = 0.125.
- **The synthetic splits narrow the intervals**, to about 3 to 6 points either way with 300 and 119 questions. On them, `gemma-4-31b` and Sonnet are level: 91% against 88% on `synthetic_eval` (p = 0.15), and 97% against 96% on `synthetic_unseen` (p = 0.63). Haiku, even with 4,096 tokens, is behind `gemma-4-31b` on `synthetic_eval` (p = 0.003). `gemma-4-31b` wrote the synthetic questions, so it may find their wording easier. When a Gemma model is compared with another family, check the comparison on the curated splits too.
- **Claude Haiku 5.5 needs a larger answer limit.** It reported about 1,000 output tokens for an answer of about 100, presumably reasoning that its response does not include. At 1,024 tokens it returned no SQL for 25 of the questions. The row "4,096 tokens" is the same model with `--max-tokens 4096`. Set the limit to fit the model.
- **The full prompt is no better.** With the whole view instead of the compact prompt:

  | Model | eval, compact | eval, full | unseen, compact | unseen, full |
  | --- | --- | --- | --- | --- |
  | `gemma-4-31b` | 23 of 27 | 22 of 27 | 22 of 23 | 20 of 23 |
  | `claude-sonnet-5-5` | 26 of 27 | 26 of 27 | 22 of 23 | 22 of 23 |

- **Exact match is low for every model**, at most 7 of 27 on `eval`. The models return the required columns but not always the reference's optional ones, which is why accuracy is the headline.
- **The unseen views are not harder for these models**, because none of them trained on any view. The split is there for a model fine-tuned on the training splits.

## How the scoring works

**Safety.** The SQL comes from a model, so the scorer treats it as untrusted:
- it accepts only a single `SELECT` or `WITH` statement, and refuses anything that writes, changes or calls, before it reaches Snowflake;
- it opens its sessions as `SID_ANALYST` on `SID_BI_WH`, whatever the connection's default role, and turns secondary roles off, so none of the user's other roles applies. `SID_ANALYST` can only read the analytics layer;
- it sets a statement timeout and a query tag, `snowtelco-harness`, and stops reading a result after 100,000 rows.

### The measures

| Measure | An answer counts when | Needs |
| --- | --- | --- |
| **accuracy**, the headline | it returns the reference's number of rows, and every required column with the same values row for row. It may add columns and leave out optional ones, and it may return a month as its label (2025-03) or its first day (2025-03-01) | an install |
| **exact match** | its result is the reference's, every column and no more | an install |
| **structural** | its SQL has the reference's structure, as below | nothing |

- **How results are compared**: as multisets of rows, in any order of rows and columns and whatever the columns' names, with numbers to 6 significant digits and dates as ISO text.
- **Where the queries run**: on the same install, so the score holds on any load.
- **Intervals**: each measure comes with its 95% Wilson interval.
- **What `score.json` holds**: the measures overall and by view, and each question's outcome (match, mismatch, error, blocked or missing) with its measures and what went wrong. It also has a column recall per question: when the row counts agree, the share of the required columns whose values appear in a column of the result.

### The structural score

`structural.py` parses the predicted SQL and the reference, resolves their names through the view's items in `data/views.json`, and compares them. It reads `SEMANTIC_VIEW(...)` queries, with their clauses in any order, and Snowflake's standard SQL for semantic views (`SELECT dim, AGG(metric) FROM view ... GROUP BY`). An answer matches when it has all of the following:
- the same semantic view;
- every required column among its outputs, with or without the table name. A month's first day and its label count as the same output;
- no grouping that the reference does not have, except a dimension that a filter fixes to one value, or a month's other fields beside a grouping by month;
- the same filters, after normalising equivalent forms:
  - `'2026-09-01'`, `DATE '2026-09-01'`, `'2026-09-01'::DATE` and `TO_DATE(...)` for a month, which also match the month's label;
  - `IN` with one value against `=`, and an `OR` of equalities on one dimension against `IN`;
  - `!=` against `<>`;
  - a bare boolean against `= TRUE`, and `NOT` a boolean against `= FALSE`;
  - numbers written as strings;
- when the reference keeps only its first N rows, the same N and the same first sort key. A LIMIT that the reference does not have is wrong.

**What it does not credit.** Snowflake rejects some forms, so the structural score rejects them too:
- a table name in an outer `ORDER BY` or `SELECT` over `SEMANTIC_VIEW(...)`;
- an item under the wrong table, or a view-level metric under any table.

It also marks as unreadable any query with a join, a `WITH`, a subquery, or an expression or filter over the semantic view's result, and counts such a prediction as wrong.

**How well it agrees with execution.** On the baselines' 2,964 answers that both scores judged, the structural score agreed with execution on 89.5% (Cohen's kappa 0.77): 90% on `eval`, 81% on `unseen` and 90% on the synthetic splits. It credited no wrong answer, but missed 312 of the 2,104 right ones (15%). Each miss is right only because of the data, which SQL alone cannot show:

| Miss | Share | Example |
| --- | --- | --- |
| an extra filter that keeps every row anyway | 54% | every value tier listed, or the latest month on a metric that reads the latest month |
| an equivalent filter in another form, or on another item | 19% | a year as its months, or a category's code instead of its name |
| an extra grouping that adds no rows | 11% | a model's label beside its name |
| the same output from another item | 8% | the same quarter from another table, or a metric that counts what a filter selects |
| a form it does not read | 8% | an outer `WHERE`, a `WITH` or an expression over the result |
| a different sort key that keeps the same first rows | 1% | a rank instead of the importance it ranks |

So the structural score is a lower bound on accuracy, sometimes well under it: `claude-sonnet-5-5` scores 65% structurally on `unseen` against 96% by execution. It is best for comparing models with each other, and as a reward. Report execution accuracy when you can.

## Costs

- **The structural score, the tests and the reward** run locally, at no cost.
- **Live scoring** runs the reference and the model's SQL on `SID_BI_WH`, a Small warehouse. A curated split takes under a minute, and repeated reference queries come from Snowflake's result cache without the warehouse.
- **Cortex models** bill AI credits per token, at the rates in Snowflake's Service Consumption Table. A curated split cost these amounts, by the token counts in `results/` and those rates:
  - 0.006 to 0.01 AI credits with the Gemma models, Llama 3.1 8B and Claude Haiku;
  - about 0.15 with Claude Sonnet;
  - about 0.3 with Claude Opus.

  A synthetic evaluation split of 300 questions costs about 0.08 AI credits with `gemma-4-31b`, 0.14 with Claude Haiku and 1.8 with Claude Sonnet. Resource monitors do not cap AI credits, so check a model's rates before a large run.
- **The synthetic data** took 0.37 AI credits to generate.
- **All of the baselines** cost 5.9 AI credits, with the generation. This covers 30 runs, plus the answers to the 326 questions dropped afterwards. They also took about 7.5 warehouse credits, most of them in three full live re-scores while the scorers were being fixed.
  - `SID_BI_WH` scales out to three clusters, and `score.py --threads 8` is enough to start them.
  - To cap the cost, keep the default of 4 threads, or set the warehouse's `MAX_CLUSTER_COUNT` to 1.
- **The data check** reads stored results, in seconds.

## Layout

```text
harness/Snowflake/
├── data/                   the benchmark: training, evaluation and GRPO files, the views' items, the summary
├── spec/                   the questions as asked and their required columns, one file per view
├── results/                the baselines' answers and scores, one folder per model and split
├── grpo/judge_reward.py    the reward under the name OTel's GRPO recipe imports
├── tests/                  tests of the structural score, the statistics, the comparison and the reward
├── views/                  release V3.1's semantic view files, which the prompts and the catalog are built from
├── check_data.py           report the checks stored on an install, read-only
├── compare.py              compare models on the same questions, with intervals and paired tests
├── export_benchmark.py     build data/ from the semantic views' verified queries and spec/
├── generate_synthetic.py   generate, run and question synthetic queries, checked by a judge
├── prompts.py              the compact and full prompts
├── reward.py               the GRPO reward: the structural score with partial credit
├── run_model.py            ask a model the questions: OpenAI-compatible server or Cortex
├── score.py                score a model's SQL: live, structural or from results
├── selftest.py             check the scorer on an install
├── snowtelco_sql.py        the read-only session, the SQL guard and the comparison of results
├── stats.py                Wilson intervals, McNemar's exact test and the paired bootstrap
├── structural.py           the structural score: parse and compare SQL, with no Snowflake
└── requirements.txt
```

`runs/`, where new runs' predictions and scores go, is not tracked.

## Licence and disclaimer

This folder's code is licensed under the Apache License, Version 2.0, like the rest of this repository: see [`NOTICE`](NOTICE). The benchmark is built from the semantic views and data of [`synthetic_data_generation/Snowflake`](../../synthetic_data_generation/Snowflake), whose [`NOTICE`](../../synthetic_data_generation/Snowflake/NOTICE) lists the third-party content they draw on and its terms.

It is shared "as is", without warranty of any kind. It is a personal project: not a Snowflake product, solution or service, not endorsed or supported by Snowflake, and not affiliated with, endorsed by or certified by TM Forum.
