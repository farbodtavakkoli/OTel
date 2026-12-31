-- =============================================================================
-- SnowTelco synthetic data: generation infrastructure
--   SID_GEN_WH   X-Large warehouse used only for data generation
--   SID_GEN_RM   one-off cap on SID_GEN_WH (never resets): 850 credits, where data release
--                V5's full run used about 36. IF NOT EXISTS keeps an existing monitor's quota
--                on re-runs: raise it with ALTER RESOURCE MONITOR when it runs low.
--   SID_RAW.SYNTH  generator state: reference data and the hidden "world"
--                  tables that every SID insert is derived from. Not SID data;
--                  safe to drop once generation is complete.
-- Safe to re-run.
-- =============================================================================
USE ROLE SYSADMIN;
CREATE WAREHOUSE IF NOT EXISTS SID_GEN_WH
  WAREHOUSE_SIZE = XLARGE AUTO_SUSPEND = 60 AUTO_RESUME = TRUE INITIALLY_SUSPENDED = TRUE
  STATEMENT_TIMEOUT_IN_SECONDS = 14400
  COMMENT = 'SnowTelco synthetic data generation only. Capped by SID_GEN_RM; suspend or drop after generation.';
GRANT OWNERSHIP ON WAREHOUSE SID_GEN_WH TO ROLE SID_ADMIN COPY CURRENT GRANTS;

USE ROLE ACCOUNTADMIN;
CREATE RESOURCE MONITOR IF NOT EXISTS SID_GEN_RM WITH
  CREDIT_QUOTA = 850
  FREQUENCY = NEVER
  START_TIMESTAMP = IMMEDIATELY
  TRIGGERS ON 50 PERCENT DO NOTIFY
           ON 75 PERCENT DO NOTIFY
           ON 90 PERCENT DO NOTIFY
           ON 100 PERCENT DO SUSPEND
           ON 105 PERCENT DO SUSPEND_IMMEDIATE;
ALTER WAREHOUSE SID_GEN_WH SET RESOURCE_MONITOR = SID_GEN_RM;

USE ROLE SID_ADMIN;
CREATE SCHEMA IF NOT EXISTS SID_RAW.SYNTH WITH MANAGED ACCESS
  COMMENT = 'SnowTelco synthetic data generator state (reference data and hidden world tables). Not SID data; drop after generation.';
CREATE FILE FORMAT IF NOT EXISTS SID_RAW.SYNTH.FF_REF_CSV
  TYPE = CSV PARSE_HEADER = TRUE FIELD_OPTIONALLY_ENCLOSED_BY = '"' EMPTY_FIELD_AS_NULL = TRUE ENCODING = 'UTF8'
  COMMENT = 'Reference CSVs with a header row';
CREATE STAGE IF NOT EXISTS SID_RAW.SYNTH.REF_STAGE
  ENCRYPTION = (TYPE = 'SNOWFLAKE_SSE')
  COMMENT = 'Reference CSVs uploaded from synthetic/reference';
