-- =============================================================================
-- SID-compliant data platform, compatible with Snowflake: account-level objects
--   roles, warehouses, resource monitor
-- Safe to re-run (IF NOT EXISTS / idempotent grants).
-- Each section switches to the least-privileged role that owns the object type:
--   USERADMIN creates roles, SYSADMIN creates warehouses, ACCOUNTADMIN creates
--   the resource monitor and grants account-level privileges.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1. Functional roles
--    SID_ADMIN    owns every SID object and runs deployments
--    SID_ENGINEER loads and transforms data (writes RAW and CORE)
--    SID_ANALYST  reads the flattened ANALYTICS layer
-- Hierarchy: SID_ANALYST -> SID_ENGINEER -> SID_ADMIN -> SYSADMIN
-- -----------------------------------------------------------------------------
USE ROLE USERADMIN;

CREATE ROLE IF NOT EXISTS SID_ADMIN    COMMENT = 'SID-compliant data platform: owns all SID databases, schemas, warehouses and objects; runs deployments';
CREATE ROLE IF NOT EXISTS SID_ENGINEER COMMENT = 'SID-compliant data platform: loads and transforms data in SID_RAW and SID_CORE, builds SID_ANALYTICS';
CREATE ROLE IF NOT EXISTS SID_ANALYST  COMMENT = 'SID-compliant data platform: read-only access to SID_ANALYTICS and the SID_CORE.META catalog';

GRANT ROLE SID_ANALYST  TO ROLE SID_ENGINEER;
GRANT ROLE SID_ENGINEER TO ROLE SID_ADMIN;
GRANT ROLE SID_ADMIN    TO ROLE SYSADMIN;

-- -----------------------------------------------------------------------------
-- 2. Warehouses (one per workload so cost and concurrency are isolated)
-- -----------------------------------------------------------------------------
USE ROLE SYSADMIN;

CREATE WAREHOUSE IF NOT EXISTS SID_ADMIN_WH
  WAREHOUSE_SIZE = XSMALL AUTO_SUSPEND = 60 AUTO_RESUME = TRUE INITIALLY_SUSPENDED = TRUE
  STATEMENT_TIMEOUT_IN_SECONDS = 3600
  COMMENT = 'SID-compliant data platform: deployments, DDL and administration';

CREATE WAREHOUSE IF NOT EXISTS SID_LOAD_WH
  WAREHOUSE_SIZE = SMALL AUTO_SUSPEND = 60 AUTO_RESUME = TRUE INITIALLY_SUSPENDED = TRUE
  STATEMENT_TIMEOUT_IN_SECONDS = 3600
  COMMENT = 'SID-compliant data platform: ingestion into SID_RAW (COPY INTO, file loads)';

CREATE WAREHOUSE IF NOT EXISTS SID_TRANSFORM_WH
  WAREHOUSE_SIZE = MEDIUM AUTO_SUSPEND = 60 AUTO_RESUME = TRUE INITIALLY_SUSPENDED = TRUE
  STATEMENT_TIMEOUT_IN_SECONDS = 3600
  COMMENT = 'SID-compliant data platform: ELT from SID_RAW into the SID_CORE model';

CREATE WAREHOUSE IF NOT EXISTS SID_BI_WH
  WAREHOUSE_SIZE = SMALL AUTO_SUSPEND = 60 AUTO_RESUME = TRUE INITIALLY_SUSPENDED = TRUE
  MIN_CLUSTER_COUNT = 1 MAX_CLUSTER_COUNT = 3 SCALING_POLICY = STANDARD
  STATEMENT_TIMEOUT_IN_SECONDS = 3600
  COMMENT = 'SID-compliant data platform: BI and analyst queries on SID_ANALYTICS (scales out to 3 clusters under concurrency)';

GRANT OWNERSHIP ON WAREHOUSE SID_ADMIN_WH     TO ROLE SID_ADMIN COPY CURRENT GRANTS;
GRANT OWNERSHIP ON WAREHOUSE SID_LOAD_WH      TO ROLE SID_ADMIN COPY CURRENT GRANTS;
GRANT OWNERSHIP ON WAREHOUSE SID_TRANSFORM_WH TO ROLE SID_ADMIN COPY CURRENT GRANTS;
GRANT OWNERSHIP ON WAREHOUSE SID_BI_WH        TO ROLE SID_ADMIN COPY CURRENT GRANTS;

-- -----------------------------------------------------------------------------
-- 3. Account-level privileges, resource monitor and warehouse access
-- -----------------------------------------------------------------------------
USE ROLE ACCOUNTADMIN;

GRANT CREATE DATABASE ON ACCOUNT TO ROLE SID_ADMIN;
-- semantic/2h_ai_cost.sql reads Snowflake's usage history (SNOWFLAKE.ACCOUNT_USAGE).
GRANT DATABASE ROLE SNOWFLAKE.USAGE_VIEWER TO ROLE SID_ADMIN;

-- 100 credits/month is a placeholder: adjust CREDIT_QUOTA to the agreed budget.
CREATE RESOURCE MONITOR IF NOT EXISTS SID_MONTHLY_RM WITH
  CREDIT_QUOTA = 100
  FREQUENCY = MONTHLY
  START_TIMESTAMP = IMMEDIATELY
  TRIGGERS ON 75 PERCENT DO NOTIFY
           ON 90 PERCENT DO NOTIFY
           ON 100 PERCENT DO SUSPEND
           ON 110 PERCENT DO SUSPEND_IMMEDIATE;

ALTER WAREHOUSE SID_ADMIN_WH     SET RESOURCE_MONITOR = SID_MONTHLY_RM;
ALTER WAREHOUSE SID_LOAD_WH      SET RESOURCE_MONITOR = SID_MONTHLY_RM;
ALTER WAREHOUSE SID_TRANSFORM_WH SET RESOURCE_MONITOR = SID_MONTHLY_RM;
ALTER WAREHOUSE SID_BI_WH        SET RESOURCE_MONITOR = SID_MONTHLY_RM;

GRANT USAGE, OPERATE ON WAREHOUSE SID_LOAD_WH      TO ROLE SID_ENGINEER;
GRANT USAGE, OPERATE ON WAREHOUSE SID_TRANSFORM_WH TO ROLE SID_ENGINEER;
GRANT USAGE          ON WAREHOUSE SID_BI_WH        TO ROLE SID_ANALYST;

-- Make the roles usable by the person deploying the platform.
GRANT ROLE SID_ADMIN    TO USER <% deploy_user %>;
GRANT ROLE SID_ENGINEER TO USER <% deploy_user %>;
GRANT ROLE SID_ANALYST  TO USER <% deploy_user %>;
