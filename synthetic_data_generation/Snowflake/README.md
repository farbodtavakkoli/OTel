# SnowTelco: a SID-compliant telecom data model and its synthetic data, compatible with Snowflake

This folder builds a telecom data model that complies with the TM Forum Information Framework (SID), as a data platform compatible with Snowflake, and fills it with SnowTelco, a fictional converged operator in Portugal: mobile, fixed broadband, TV and fixed voice, for homes and businesses. The data is synthetic but calibrated to public Portuguese sources, and it carries the real events of its period, such as storms, the Iberian blackout of April 2025 and a new operator's launch.

SID-compliant here means the model is generated from TM Forum's own SID model: 2,726 tables, one per SID class it implements, with SID's attributes and 4,518 of its relationships as foreign keys. TM Forum has not certified it.

At full scale, the data holds:
- 2.97 million customers from 1 October 2024 to 23 November 2026;
- 11.57 billion rows in 647 of the model's tables;
- 1.66 million documented data defects, with their answer key;
- thirteen semantic views for Cortex Analyst, with 160 verified queries.

[`synthetic/DATA_GUIDE.md`](synthetic/DATA_GUIDE.md) describes the data for the people who use it: what is in it, how realistic it is, the semantic views and the defects.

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
- **Non-production, with these names free.** The scripts use fixed names with no prefix, such as `SID_CORE` and `SID_ADMIN`.
- **Enterprise Edition or higher.** The platform applies object tags, an Enterprise Edition feature.
- **Features available in your account's region:** semantic views, the ML functions (forecasting, anomaly detection and classification) and the Model Registry.
- **Anaconda's packages enabled.** An ORGADMIN accepts the External Offerings Terms once, under Admin » Terms. The churn and collections models are trained in Python stored procedures with `xgboost` and `snowflake-ml-python` from Snowflake's Anaconda channel, so the semantic phase needs them.
- **A user who can use `ACCOUNTADMIN`.** The scripts switch to `SYSADMIN` and `USERADMIN` as they need them.
- **Tested region:** it was built and tested on one AWS account in eu-west-3 (Paris).

**On your machine:** Python 3.11 or 3.12.

**A connection with a programmatic access token.** The scripts connect by connection name, from `~/.snowflake/connections.toml`, the file the Snowflake CLI uses. Use a [programmatic access token](https://docs.snowflake.com/en/user-guide/programmatic-access-tokens): a connection that signs in through the browser makes an unattended run wait for an approval, then fail after 120 seconds.

```toml
# ~/.snowflake/connections.toml: keep this file private (chmod 600) and never commit it
[my_snowtelco]
account = "<orgname>-<account_name>"
user = "<your user>"
authenticator = "PROGRAMMATIC_ACCESS_TOKEN"
token = "<your programmatic access token>"
role = "ACCOUNTADMIN"
```

## Install

Run everything from this folder:

```bash
cd synthetic_data_generation/Snowflake
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
export SF_CONN=my_snowtelco

python deploy/deploy.py --connection "$SF_CONN" --phases setup,core,views    # the data platform, about 10 minutes
python synthetic/synth.py run --connection "$SF_CONN" --scale 1              # the data, about 1.5 hours and 28 credits
```

**The platform.** `deploy/deploy.py` creates:
- the roles, the warehouses other than `SID_GEN_WH`, and `SID_MONTHLY_RM`, whose 100 credits a month are a placeholder: set your budget in `setup/01_account_objects.sql`;
- the databases, with their schemas, reader and writer database roles and governance tags;
- the SID tables with their foreign keys, the `META` catalog, and the flattened views.

Each statement is logged to `deploy/logs/`, and the script exits with an error if any statement failed.

**The data.** `synthetic/synth.py run` runs nine phases in order: setup, reference, world, sid, quality, validate, governance, semantic and reconcile.
- **Phases:**
  - load the reference data and build SnowTelco's world;
  - write the world into the SID tables;
  - add the documented defects with their answer key, then check the result;
  - tag the personal data and add the data metric functions;
  - build the semantic layer and its models, and check them against the realism scorecard.
- **What it creates:** the X-Large warehouse `SID_GEN_WH` and its resource monitor `SID_GEN_RM`, whose 750-credit quota never resets.
- **How long and how much:** the recorded full runs took 73 to 90 minutes. They used about 25 credits on `SID_GEN_WH` and about 3 more on `SID_TRANSFORM_WH` for the semantic layer, and the models about 1 more. The result is about 90 GB: 37 GB in `SID_CORE`, 28 GB in `SID_RAW` and 24 GB in `SID_ANALYTICS`.
- **Always pass `--scale 1`:** the default is a 1% world (`0.01`), and the realism checks are calibrated for the full scale, so a smaller world is not a tested path.
- **When it stops:** it stops at the first phase with errors. Fix the cause, then run that phase and the ones after it, for example `--phases semantic,reconcile`. A stopped `sid` phase leaves SID half-loaded until the next full `sid` phase, and two runs at once wipe each other's load, so run one at a time.
- **Reproducible:** every value is derived from IDs and a fixed seed, so another run at the same scale gives the same data.

**Check the result:**

```sql
SELECT * FROM SID_ANALYTICS.SEMANTIC.BUILD_INFO;          -- the load the semantic layer was built from
SHOW SEMANTIC VIEWS IN SCHEMA SID_ANALYTICS.SEMANTIC;     -- 13 semantic views
SELECT * FROM SID_RAW.SYNTH.V_SCORECARD;                  -- the realism scorecard against public benchmarks
```

`python semantic/check_verified_queries.py --connection "$SF_CONN"` runs the 160 verified queries and reports any that fail or return no rows.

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
- **Storage:** about 90 GB.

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

## Personal data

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
build/              generated SID SQL; build/synth/ holds the rendered synthetic data loads
setup/              account objects, databases, and the governance of personal data and data quality
deploy/             deploy.py: deploys the data platform phase by phase
synthetic/          synth.py and its world model (sql/), SID loads (loads/), reference/ and catalog/ data,
                    fetch_geography.py (rebuilds the map files), and DATA_GUIDE.md
semantic/           SID_ANALYTICS.SEMANTIC: dimensions, facts, the semantic views, their checks and
                    check_verified_queries.py
```

## Licence and disclaimer

The code in this folder is licensed under the Apache License 2.0, copyright 2026 Snowflake Inc. TM Forum's SID model and the third-party reference data keep their own terms, which the licence does not cover: [`NOTICE`](NOTICE) lists them, file by file.

It is provided "as is", without warranty of any kind. It is a showcase, not a Snowflake product, and Snowflake does not support it. It is not affiliated with, endorsed by or certified by TM Forum. Review the code, the grants and the costs before you install it, and install it only in an account where you are allowed to.
