# SnowTelco: a SID-compliant telecom data model and its synthetic data, compatible with Snowflake

> [!IMPORTANT]
> **A personal project, not a Snowflake project.** It is made and shared in a personal capacity. It is not a Snowflake product, solution, service or reference architecture. Snowflake does not endorse or support it, so please do not open Snowflake Support cases about it, and nothing in it is a commitment or an offer by Snowflake. It is compatible with Snowflake, which you need to run it. It is not affiliated with, endorsed by or certified by TM Forum. It is shared "as is", without warranty of any kind: see [Licence and disclaimer](#licence-and-disclaimer).

This folder builds a telecom data model that complies with the TM Forum Information Framework (SID), as a data platform compatible with Snowflake, and fills it with SnowTelco, a fictional converged operator in Portugal: mobile, fixed broadband, TV and fixed voice, for homes and businesses. The data is synthetic but calibrated to public Portuguese sources, and it carries the real events of its period, such as storms, the Iberian blackout of April 2025 and a new operator's launch.

SID-compliant here means the model is generated from TM Forum's own SID model: 2,726 tables, one per SID class it implements, with SID's attributes and 4,518 of its relationships as foreign keys. It is a description, not a TM Forum certification.

At full scale, the data holds:
- 3.01 million customers from 1 October 2024 to 23 November 2026;
- 12.49 billion rows in 1,132 of the model's 2,726 tables, and for every table whether SnowTelco uses it and why not (`SID_CORE.META.SID_ENTITY_USE`);
- 1.67 million documented data defects, with their answer key;
- nineteen semantic views for Cortex Analyst, with 234 verified queries.

This is SnowTelco's data release V5 (29 December 2026). [`synthetic/DATA_GUIDE.md`](synthetic/DATA_GUIDE.md) says what V4 and V5 changed from the releases before them, such as outages that record the lines they took down, minimum terms that renew only by a signed contract, and prepaid cards that live on their credit.

[`synthetic/DATA_GUIDE.md`](synthetic/DATA_GUIDE.md) describes the data for the people who use it: what is in it, how realistic it is, the semantic views and the defects.

## Contents

- [What it builds](#what-it-builds)
- [Before you start](#before-you-start)
- [Install, step by step](#install-step-by-step)
- [Use the data](#use-the-data)
- [If a run stops](#if-a-run-stops)
- [Regenerate the generated SQL](#regenerate-the-generated-sql)
- [Costs, pausing and removal](#costs-pausing-and-removal)
- [Synthetic personal data](#synthetic-personal-data)
- [What is not here](#what-is-not-here)
- [Layout](#layout)
- [Licence and disclaimer](#licence-and-disclaimer)

## What it builds

| Database | What it holds |
|---|---|
| `SID_CORE` | 2,726 tables, one per SID class, in eight domain schemas, with 4,518 foreign keys, governance tags and the `META` catalog of the model |
| `SID_ANALYTICS` | 2,726 flattened views, one per SID entity, and the `SEMANTIC` schema: dimensions, facts, the semantic views, the defect answer key `KNOWN_DEFECT` and two models in the Model Registry |
| `SID_RAW` | The generator's world model, its reference data and the realism scorecard, in `SYNTH` |
| `SID_PRODUCTS` | A tourism and mobility data product, ready to share |

It also creates:
- the roles `SID_ADMIN`, `SID_ENGINEER`, `SID_ANALYST` and `SID_PII_READER`;
- five warehouses that suspend after 60 seconds: `SID_ADMIN_WH` (X-Small), `SID_LOAD_WH` and `SID_BI_WH` (Small), `SID_TRANSFORM_WH` (Medium) and `SID_GEN_WH` (X-Large), the last used only for generation;
- the resource monitors `SID_MONTHLY_RM` and `SID_GEN_RM`.

## Before you start

**A Snowflake account:**
- **Non-production, with these names free.** The scripts use fixed names with no prefix, such as `SID_CORE` and `SID_ADMIN`, and a second install in the same account would overwrite the first.
- **Enterprise Edition or higher.** The platform applies object tags, an Enterprise Edition feature.
- **Features available in your account's region:** semantic views, the ML functions (forecasting, anomaly detection and classification) and the Model Registry.
- **Anaconda's packages enabled.** An ORGADMIN accepts the External Offerings Terms once, under Admin » Terms. The churn and collections models are trained in Python stored procedures with `xgboost` and `snowflake-ml-python` from Snowflake's Anaconda channel, so the semantic phase needs them.
- **A user who can use `ACCOUNTADMIN`.** The scripts switch to `SYSADMIN` and `USERADMIN` as they need them.
- **A budget:** about 40 credits and 114 GB of storage for the data. See [Costs, pausing and removal](#costs-pausing-and-removal).

**On your machine:** Python 3.11 or 3.12, and Git.

It was built and tested on one AWS account in eu-west-3 (Paris).

## Install, step by step

**1. Get the code.** Clone the repository that holds this folder, then work from this folder: every command below runs from here.

```bash
git clone <URL of this repository>
cd <your clone>/synthetic_data_generation/Snowflake
```

**2. Set up Python.** The scripts need only the Snowflake connector.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

**3. Add a Snowflake connection.** The scripts connect by connection name, from `~/.snowflake/connections.toml`, the file the Snowflake CLI uses. Use a [programmatic access token](https://docs.snowflake.com/en/user-guide/programmatic-access-tokens): a connection that signs in through the browser makes an unattended run wait for an approval, then fail after 120 seconds. Replace every value in angle brackets with your own:

```toml
# ~/.snowflake/connections.toml: keep this file private (chmod 600) and never commit it
[my_snowtelco]
account = "<orgname>-<account_name>"
user = "<your user>"
authenticator = "PROGRAMMATIC_ACCESS_TOKEN"
token = "<your programmatic access token>"
role = "ACCOUNTADMIN"
```

Then name the connection for the commands below:

```bash
export SF_CONN=my_snowtelco
```

Without `--connection`, the scripts use `$SNOWFLAKE_DEFAULT_CONNECTION_NAME`, or else the connection named `default`.

**4. Check everything without connecting (optional, free).** A dry run reads and parses every SQL statement, and connects to nothing:

```bash
python deploy/deploy.py --dry-run --phases setup,core,views
python synthetic/synth.py run --dry-run --scale 1
```

**5. Deploy the data platform** (about 10 minutes):

```bash
python deploy/deploy.py --connection "$SF_CONN" --phases setup,core,views
```

It creates:
- the roles, the warehouses other than `SID_GEN_WH`, and `SID_MONTHLY_RM`, whose 100 credits a month are a placeholder: set your budget in `setup/01_account_objects.sql` before this step;
- the databases, with their schemas, reader and writer database roles and governance tags;
- the 2,726 tables with their foreign keys, the `META` catalog, and the flattened views.

Each statement is logged to `deploy/logs/`, and the script exits with an error if any statement failed.

**6. Generate the data** (about 2.5 hours and 40 credits):

```bash
python synthetic/synth.py run --connection "$SF_CONN" --scale 1
```

- **What it does:** it runs ten phases in order: setup, reference, world, sid, quality, validate, governance, semantic, writeback and reconcile.
  - It loads the reference data and builds SnowTelco's world, then writes the world into the tables.
  - It adds the documented defects with their answer key, and checks the result.
  - It tags the personal data and adds the data metric functions.
  - It builds the semantic layer and its models, writes what the semantic layer finds back into the model (the revenue-assurance findings, cases and actions, and the anomaly radar's flags, never the answer key), and checks them against the realism scorecard.
- **What it creates:** the X-Large warehouse `SID_GEN_WH` and its resource monitor `SID_GEN_RM`, whose 850-credit quota never resets.
- **How long and how much:** the recorded run of release V5 took 2 hours 35 minutes: 5,454 seconds from reference to validation, 3,771 for governance and the semantic layer, and 105 for the writeback and the reconciliation, not counting the statements it ran again after faults this code fixes. It used 36 credits on `SID_GEN_WH`, those statements included, and about 4 more on `SID_TRANSFORM_WH` for governance and the semantic layer. The result is about 114 GB: 51 GB in `SID_CORE`, 34 GB in `SID_RAW` and 29 GB in `SID_ANALYTICS`.
- **`--scale` is required:** `1` builds the full SnowTelco. The realism checks are calibrated for the full scale, so a smaller world (`0.01`) is not a tested path.
- **Reproducible:** every value is derived from IDs and a fixed seed, so another run at the same scale gives the same data.

**7. Check the result:**

```sql
SELECT * FROM SID_ANALYTICS.SEMANTIC.BUILD_INFO;          -- the load the semantic layer was built from
SHOW SEMANTIC VIEWS IN SCHEMA SID_ANALYTICS.SEMANTIC;     -- 19 semantic views
SELECT * FROM SID_RAW.SYNTH.V_SCORECARD;                  -- 212 public benchmarks and how the data compares
```

Then run the 234 verified queries of the semantic views. The script reports any that fail or return no rows:

```bash
python semantic/check_verified_queries.py --connection "$SF_CONN"
```

## Use the data

**Give people access.** `SID_ANALYST` reads the flattened views and the semantic layer in `SID_ANALYTICS`, the data product in `SID_PRODUCTS` and the model's catalog, on the warehouse `SID_BI_WH`. As `ACCOUNTADMIN`:

```sql
GRANT ROLE SID_ANALYST TO USER <user>;
```

Masking is off, so everyone with access sees the synthetic personal data in clear (see [Synthetic personal data](#synthetic-personal-data)).

**Ask questions in plain language.** The semantic views in `SID_ANALYTICS.SEMANTIC` are made for Cortex Analyst: point it at a view, such as `SV_REVENUE` or `SV_NETWORK`, and ask. Each view's verified queries show the kind of question it answers. [`synthetic/DATA_GUIDE.md`](synthetic/DATA_GUIDE.md) lists the nineteen views with examples.

**Query them in SQL.** For example, the ARPU of each bundle type in 2025:

```sql
SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE
  METRICS arpu_eur DIMENSIONS offerings.bundle_class
  WHERE months.year = 2025 AND offerings.bundle_class IS NOT NULL);
```

**Work with the model itself.** `SID_ANALYTICS` has one flattened view per SID entity, with its inherited attributes in one place. `SID_CORE` has the tables themselves, and `SID_CORE.META` describes the model: its entities, attributes and relationships, and in `SID_ENTITY_USE` whether SnowTelco uses each table (1,132 tables), does not (1,587), or would but the data holds none of it (7), each with its reason.

**Test data-quality tools.** `SID_ANALYTICS.SEMANTIC.KNOWN_DEFECT` lists every defect the generator put in the data, with its true and recorded value, so a tool's findings can be scored against it. The data guide's "Documented imperfections" describes them.

**Train and score models.** [`harness/Snowflake`](../../harness/Snowflake) is a text-to-SQL benchmark on the semantic views: training data, an evaluation split on the views it trains on and one on views it never sees, a scorer that runs a model's SQL on your install, a structural score that needs no Snowflake, and a check of the data an install holds. Its reference answers come from release V3.1 of this data, so on an install of this folder, which builds V5, score structurally or rebuild the benchmark from the install (see its README).

## If a run stops

`synthetic/synth.py` stops at the first phase with errors. Fix the cause, then run that phase and the ones after it under the same batch, which the run names on its first line (`log: ... | scale=1 batch=synth_...`), for example:

```bash
python synthetic/synth.py run --connection "$SF_CONN" --scale 1 --batch <batch> --phases semantic,writeback,reconcile
```

- A stopped `sid` phase leaves the tables half-loaded until the next full `sid` phase.
- Two runs at once wipe each other's load, so run one at a time.
- `deploy/deploy.py` can be run again too: tables are created only if missing, views are replaced, and foreign keys that exist are skipped.

## Regenerate the generated SQL

The generated SQL is committed, so there is nothing to compile before an install. Regenerate it only after you change the model, the overrides or the generator's loads:

```bash
python generator/generate_sid.py    # Snowflake DLL.sql and overrides/*.csv -> build/*.sql
python synthetic/synth.py build     # synthetic/loads/ -> build/synth/*.sql
```

The generator splits run-together names into words with the help of `/usr/share/dict/words` when the machine has it (`generator/sid/naming.py`), so regenerate where that file exists to keep the committed names.

## Costs, pausing and removal

**What costs money:**
- **Only when used:** the warehouses, which suspend after 60 seconds idle.
- **On a schedule, every day:**
  - the Feature Store's feature view, a dynamic table on `SID_TRANSFORM_WH`;
  - the data product's three dynamic tables on `SID_ADMIN_WH` (a refresh with nothing new upstream costs almost nothing);
  - the two model monitors, on `SID_ADMIN_WH`;
  - the data metric functions on six `SID_CORE` tables, at 06:00 Lisbon time on serverless compute, which the resource monitors do not cover.
- **Storage:** about 114 GB.

See Snowflake's [Service Consumption Table](https://www.snowflake.com/legal-files/CreditConsumptionTable.pdf) for credit rates.

**Pause** what runs on a schedule, as `ACCOUNTADMIN`:

```sql
ALTER DYNAMIC TABLE SID_ANALYTICS.FEATURE_STORE.CUSTOMER_PAYMENT_HISTORY$V1 SUSPEND;
ALTER DYNAMIC TABLE SID_PRODUCTS.MOBILITY.VISITOR_MONTH SUSPEND;      -- and EVENT_FOOTPRINT and VISITOR_DAY
ALTER MODEL MONITOR SID_ANALYTICS.SEMANTIC.COLLECTIONS_RISK_MONITOR SUSPEND;
ALTER MODEL MONITOR SID_ANALYTICS.SEMANTIC.CHURN_EXPLAINED_MONITOR SUSPEND;
ALTER TABLE SID_CORE.ENGAGED_PARTY.PARTY SET DATA_METRIC_SCHEDULE = '';   -- and the other five tables with data metric functions
```

The tables with data metric functions are listed in `setup/03_governance.sql`. Resume them with `SET DATA_METRIC_SCHEDULE = 'USING CRON 0 6 * * * Europe/Lisbon'`, and the rest with `RESUME`.

<details>
<summary><b>Remove everything</b> (permanent)</summary>

<br>

This drops every object the install created, data included, and **cannot be undone**. It has not been run end to end, so read it before you run it, statement by statement, as `ACCOUNTADMIN`.

```sql
USE ROLE ACCOUNTADMIN;
DROP DATABASE SID_PRODUCTS;
DROP DATABASE SID_CORE;
DROP DATABASE SID_ANALYTICS;
DROP DATABASE SID_RAW;
DROP WAREHOUSE SID_ADMIN_WH;
DROP WAREHOUSE SID_LOAD_WH;
DROP WAREHOUSE SID_TRANSFORM_WH;
DROP WAREHOUSE SID_BI_WH;
DROP WAREHOUSE SID_GEN_WH;
DROP RESOURCE MONITOR SID_MONTHLY_RM;
DROP RESOURCE MONITOR SID_GEN_RM;
DROP ROLE SID_PII_READER;
DROP ROLE SID_ANALYST;
DROP ROLE SID_ENGINEER;
DROP ROLE SID_ADMIN;
```

</details>

## Synthetic personal data

Every person, customer and company in the data is fictional, but the identifiers are realistic:
- tax numbers (NIF and NIPC) and IBANs pass their check digits, apart from the documented defects, and the IBANs use real Portuguese bank codes;
- contact mobiles are in the live 91, 93 and 96 ranges;
- e-mail addresses are at real webmail domains, and public bodies' at real municipal domains.

Some may coincide with real ones, so never use them to contact anyone, and do not load real personal data into this project.

The personal-data columns carry the tag `SID_CORE.GOVERNANCE.PII`, and masking policies for them are defined in `setup/03_governance.sql`. They are not set on the tag, so masking is off and every role with access reads the data in clear.

## What is not here

This folder holds the data platform and the generator only. These are not included:
- the TM Forum Open API engine and the SnowTelco app that run on the same data, so `SV_AI_COST`, which costs the app's AI, has nothing to cost in a new account;
- the step that switches masking on;
- the share and listing of the mobility data product;
- the Business Ontology;
- the research files behind some of the reference values: the rules files and `sources.csv` still name a few of them as where a figure came from.

## Layout

```
Snowflake DLL.sql   TM Forum's SID model, as exported from Enterprise Architect: the model's source
generator/          generate_sid.py: the export and overrides/*.csv -> build/*.sql
overrides/          reviewable renames, domain assignments, nullability fixes
build/              generated SQL; build/synth/ holds the rendered synthetic data loads
setup/              account objects, databases, and the governance of personal data and data quality
deploy/             deploy.py: deploys the data platform phase by phase
synthetic/          synth.py and its world model (sql/), table loads (loads/, with entity_use.csv: the tables
                    SnowTelco uses and why not), reference/ and catalog/ data,
                    fetch_geography.py (rebuilds the map files), and DATA_GUIDE.md
semantic/           SID_ANALYTICS.SEMANTIC: dimensions, facts, the semantic views, their checks and
                    check_verified_queries.py
```

## Licence and disclaimer

- **A personal project, not a Snowflake project.** It is made and shared in a personal capacity, in the hope it is useful. It is not a Snowflake product, solution, service or reference architecture. Snowflake does not endorse or support it, so please do not open Snowflake Support cases about it, and nothing in it is a commitment or an offer by Snowflake. Its choices and opinions are its author's own.
- **Compatible with Snowflake.** It runs on Snowflake and uses features some accounts or regions may not have, and Snowflake's features can change after it was built: check Snowflake's documentation for your account.
- **Not TM Forum.** It is not affiliated with, endorsed by or certified by TM Forum. "SID-compliant" describes how the model was built; it is not a TM Forum conformance certification.
- **As is.** It is provided "as is", without warranty of any kind, and its authors accept no liability for its use, including the Snowflake credits and storage it consumes. Sections 7 and 8 of the licence say this in legal terms.
- **Your responsibility.** Review the code, the grants and the costs before you install it, and install it only in an account where you are allowed to. You are responsible for its use and for complying with the terms of the third-party content it includes.
- **Licence.** The code in this folder is licensed under the Apache License 2.0, copyright 2026 the SnowTelco authors. TM Forum's SID model and the third-party reference data keep their own terms, which the licence does not cover: [`NOTICE`](NOTICE) lists them, file by file.
- **Trademarks.** Snowflake is a trademark of Snowflake Inc. TM Forum, SID and the names of TM Forum's standards belong to TM Forum. Other names may be trademarks of their owners.
