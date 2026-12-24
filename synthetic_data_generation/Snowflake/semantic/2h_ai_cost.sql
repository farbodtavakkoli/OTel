-- =============================================================================
-- Semantic layer: the cost of AI (SV_AI_COST)
-- What SnowTelco AI and the portal's AI briefs cost to run, read from Snowflake's own usage
-- history (SNOWFLAKE.ACCOUNT_USAGE), and what the same money buys of an agent's time.
--   Answers   each SnowTelco AI request (CORTEX_AGENT_USAGE_HISTORY): the model's tokens and
--             credits, plus the warehouse credits of the SQL its tools ran for it (the portal
--             tags those statements snowtelco-portal-sid:tool; QUERY_ATTRIBUTION_HISTORY, same
--             user, during the answer);
--   Briefs    each AI_COMPLETE call of the portal's AI briefs (CORTEX_AI_FUNCTIONS_USAGE_HISTORY):
--             the hosted app's own calls and those tagged snowtelco-portal*;
--   Portal    the warehouse credits of every statement the portal tagged, by what ran it
--             (SnowTelco AI tools, AI briefs, Insights, the SQL workbench, the rest);
--   Hosting   the portal's compute pool and warehouse by day: a fixed cost, used or not.
-- The account is shared with other projects' agents, so each view keeps only SnowTelco's
-- usage, and none shows who asked. These are views, not copies: they show usage up to the
-- latest Snowflake has recorded, which runs a few hours behind. Credits are priced at
-- AI_COST_ASSUMPTION.EUR_PER_CREDIT, an assumption to replace with the contract's price.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- AI_COST_ASSUMPTION: the price of a credit and what an agent's time costs, to compare with.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.AI_COST_ASSUMPTION (
    EUR_PER_CREDIT            NUMBER(6,2)  NOT NULL COMMENT 'Price of a Snowflake credit, EUR: 3.00, an assumption (the account''s rate sheet is not readable here); replace with the contract''s price',
    AGENT_EUR_PER_HOUR        NUMBER(8,2)  COMMENT 'What an hour of an outsourced agent''s work costs: Atalaia Contact''s invoices over its worked hours, the latest three invoiced months (FCT_CARE_COST_MONTH)',
    AGENT_EUR_PER_CONTACT     NUMBER(8,2)  COMMENT 'What a contact an agent handles costs, both employers, every invoiced month (FCT_CARE_COST_MONTH)',
    AGENT_COST_MONTHS         VARCHAR      COMMENT 'Months the agent''s hour is measured over, e.g. 2026-08 to 2026-10',
    LIVE_FROM_TS              TIMESTAMP_LTZ NOT NULL COMMENT 'When SnowTelco AI first answered (today when it has not yet): the views read usage from then on',
    LIVE_FROM                 DATE         NOT NULL COMMENT 'That day, Lisbon time'
) COMMENT = 'The cost of AI: the price per credit (an assumption), the agent costs to compare with, and when SnowTelco AI went live'
AS
WITH bpo AS (
    SELECT MONTH_START, COST_EUR, WORKED_HOURS FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_COST_MONTH
    WHERE EMPLOYER = 'Atalaia Contact' AND IS_INVOICED
    QUALIFY ROW_NUMBER() OVER (ORDER BY MONTH_START DESC) <= 3
), all_months AS (
    SELECT SUM(COST_EUR) / NULLIF(SUM(AGENT_CONTACTS), 0) AS PER_CONTACT
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_COST_MONTH
    WHERE MONTH_START IN (SELECT MONTH_START FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_COST_MONTH GROUP BY 1 HAVING BOOLAND_AGG(IS_INVOICED))
), live AS (
    SELECT COALESCE(MIN(START_TIME), CURRENT_TIMESTAMP()) AS FROM_TS
    FROM SNOWFLAKE.ACCOUNT_USAGE.CORTEX_AGENT_USAGE_HISTORY WHERE AGENT_SCHEMA_NAME = 'APP_AGENTS' AND AGENT_NAME = 'SNOWTELCO_ASSISTANT'
)
SELECT 3.00, ROUND(SUM(bpo.COST_EUR) / NULLIF(SUM(bpo.WORKED_HOURS), 0), 2), ROUND(ANY_VALUE(all_months.PER_CONTACT), 2),
       TO_VARCHAR(MIN(bpo.MONTH_START), 'YYYY-MM') || ' to ' || TO_VARCHAR(MAX(bpo.MONTH_START), 'YYYY-MM'),
       ANY_VALUE(live.FROM_TS), CONVERT_TIMEZONE('Europe/Lisbon', ANY_VALUE(live.FROM_TS))::DATE
FROM bpo CROSS JOIN all_months CROSS JOIN live;

-- -----------------------------------------------------------------------------
-- FCT_AI_ANSWER: one row per SnowTelco AI answer.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW SID_ANALYTICS.SEMANTIC.FCT_AI_ANSWER (
    REQUEST_ID            COMMENT 'Request id of the answer (the one the chat sends feedback with)',
    ANSWER_TS             COMMENT 'When the question was asked, Lisbon time',
    ANSWER_DAY            COMMENT 'Day the question was asked',
    MODEL                 COMMENT 'Model that answered, e.g. claude-opus-5-5',
    SECONDS               COMMENT 'Seconds from the question to the end of the answer',
    INPUT_TOKENS          COMMENT 'Input tokens read fresh',
    CACHE_READ_TOKENS     COMMENT 'Input tokens read from the prompt cache (the instructions and tools, charged at a fraction)',
    CACHE_WRITE_TOKENS    COMMENT 'Input tokens written to the prompt cache',
    OUTPUT_TOKENS         COMMENT 'Tokens the model wrote, its reasoning and tool calls included',
    TOKENS                COMMENT 'All tokens of the answer',
    TOKEN_CREDITS         COMMENT 'Credits of the tokens',
    TOOL_QUERIES          COMMENT 'SQL statements SnowTelco AI''s tools ran for the answer',
    TOOL_CREDITS          COMMENT 'Warehouse credits attributed to them',
    CREDITS               COMMENT 'Credits of the answer: tokens and tool SQL',
    COST_EUR              COMMENT 'Its cost at the assumed price per credit, EUR',
    AGENT_EUR_PER_MINUTE  COMMENT 'What a minute of an outsourced agent''s work costs, EUR (AI_COST_ASSUMPTION), to compare with'
) COMMENT = 'The cost of AI: each SnowTelco AI answer, its tokens and credits and the SQL its tools ran, from Snowflake''s usage history'
AS
WITH a AS (
    SELECT REQUEST_ID, USER_NAME, START_TIME, END_TIME, TOKEN_CREDITS, TOKENS, TOKENS_GRANULAR
    FROM SNOWFLAKE.ACCOUNT_USAGE.CORTEX_AGENT_USAGE_HISTORY
    WHERE AGENT_SCHEMA_NAME = 'APP_AGENTS' AND AGENT_NAME = 'SNOWTELCO_ASSISTANT'
), t AS (
    -- TOKENS_GRANULAR: [{"<request id>": {"cortex_agents": {"<model>": {"input": n, "cache_read_input": n, ...}}, "start_time": ...}}]
    SELECT a.REQUEST_ID, LISTAGG(DISTINCT m.KEY, ', ') WITHIN GROUP (ORDER BY m.KEY) AS MODEL,
           SUM(m.VALUE:input::NUMBER) AS INPUT_TOKENS, SUM(m.VALUE:cache_read_input::NUMBER) AS CACHE_READ_TOKENS,
           SUM(m.VALUE:cache_write_input::NUMBER) AS CACHE_WRITE_TOKENS, SUM(m.VALUE:output::NUMBER) AS OUTPUT_TOKENS
    FROM a, LATERAL FLATTEN(INPUT => a.TOKENS_GRANULAR) g, LATERAL FLATTEN(INPUT => g.VALUE) r, LATERAL FLATTEN(INPUT => r.VALUE:cortex_agents) m
    WHERE r.KEY <> 'start_time'
    GROUP BY 1
), q AS (
    SELECT a.REQUEST_ID, COUNT(*) AS N, SUM(h.CREDITS_ATTRIBUTED_COMPUTE) AS CREDITS
    FROM a
    JOIN SNOWFLAKE.ACCOUNT_USAGE.QUERY_ATTRIBUTION_HISTORY h
      ON h.USER_NAME = a.USER_NAME AND h.QUERY_TAG = 'snowtelco-portal-sid:tool' AND h.START_TIME BETWEEN a.START_TIME AND a.END_TIME
    WHERE h.START_TIME >= (SELECT LIVE_FROM_TS FROM SID_ANALYTICS.SEMANTIC.AI_COST_ASSUMPTION)
    GROUP BY 1
)
SELECT a.REQUEST_ID, CONVERT_TIMEZONE('Europe/Lisbon', a.START_TIME)::TIMESTAMP_NTZ, CONVERT_TIMEZONE('Europe/Lisbon', a.START_TIME)::DATE,
       t.MODEL, ROUND(DATEDIFF(millisecond, a.START_TIME, a.END_TIME) / 1000, 1),
       t.INPUT_TOKENS, t.CACHE_READ_TOKENS, t.CACHE_WRITE_TOKENS, t.OUTPUT_TOKENS, a.TOKENS, a.TOKEN_CREDITS,
       COALESCE(q.N, 0), COALESCE(q.CREDITS, 0), a.TOKEN_CREDITS + COALESCE(q.CREDITS, 0),
       ROUND((a.TOKEN_CREDITS + COALESCE(q.CREDITS, 0)) * p.EUR_PER_CREDIT, 4), ROUND(p.AGENT_EUR_PER_HOUR / 60, 4)
FROM a
LEFT JOIN t ON t.REQUEST_ID = a.REQUEST_ID
LEFT JOIN q ON q.REQUEST_ID = a.REQUEST_ID
CROSS JOIN SID_ANALYTICS.SEMANTIC.AI_COST_ASSUMPTION p;

-- -----------------------------------------------------------------------------
-- FCT_AI_BRIEF: one row per AI_COMPLETE call of the portal's AI briefs (an hour's usage of a
-- statement: Snowflake records these by the hour).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW SID_ANALYTICS.SEMANTIC.FCT_AI_BRIEF (
    QUERY_ID        COMMENT 'Statement that called the function',
    CALL_HOUR       COMMENT 'Hour of the call, Lisbon time',
    CALL_DAY        COMMENT 'Day of the call',
    FUNCTION_NAME   COMMENT 'AI function, e.g. AI_COMPLETE',
    MODEL           COMMENT 'Model, e.g. claude-sonnet-4-5',
    INPUT_TOKENS    COMMENT 'Input tokens: the figure''s facts and the instructions',
    OUTPUT_TOKENS   COMMENT 'Tokens of the brief written',
    CREDITS         COMMENT 'Credits of the call',
    COST_EUR        COMMENT 'Its cost at the assumed price per credit, EUR',
    IS_HOSTED       COMMENT 'TRUE for the portal in Snowflake (the app''s own session), FALSE for local development'
) COMMENT = 'The cost of AI: each AI_COMPLETE call of the portal''s AI briefs, from Snowflake''s usage history'
AS
WITH f AS (
    SELECT QUERY_ID, START_TIME, FUNCTION_NAME, MODEL_NAME, METRICS, CREDITS, ROLE_NAMES
    FROM SNOWFLAKE.ACCOUNT_USAGE.CORTEX_AI_FUNCTIONS_USAGE_HISTORY
    WHERE ARRAY_CONTAINS('SNOWTELCO_TMF_APP'::VARIANT, ROLE_NAMES) OR QUERY_TAG LIKE 'snowtelco-portal%'
), tok AS (
    -- METRICS: [{"key": {"metric": "input", "unit": "tokens"}, "value": n}, {"key": {"metric": "output", ...}, ...}]
    SELECT f.QUERY_ID, f.START_TIME,
           SUM(IFF(m.VALUE:key:metric::VARCHAR = 'input', m.VALUE:value::NUMBER, 0)) AS INPUT_TOKENS,
           SUM(IFF(m.VALUE:key:metric::VARCHAR = 'output', m.VALUE:value::NUMBER, 0)) AS OUTPUT_TOKENS
    FROM f, LATERAL FLATTEN(INPUT => f.METRICS) m
    GROUP BY 1, 2
)
SELECT f.QUERY_ID, CONVERT_TIMEZONE('Europe/Lisbon', f.START_TIME)::TIMESTAMP_NTZ, CONVERT_TIMEZONE('Europe/Lisbon', f.START_TIME)::DATE,
       f.FUNCTION_NAME, f.MODEL_NAME, tok.INPUT_TOKENS, tok.OUTPUT_TOKENS,
       f.CREDITS, ROUND(f.CREDITS * p.EUR_PER_CREDIT, 4), ARRAY_CONTAINS('SNOWTELCO_TMF_APP'::VARIANT, f.ROLE_NAMES)
FROM f
LEFT JOIN tok ON tok.QUERY_ID = f.QUERY_ID AND tok.START_TIME = f.START_TIME
CROSS JOIN SID_ANALYTICS.SEMANTIC.AI_COST_ASSUMPTION p;

-- -----------------------------------------------------------------------------
-- FCT_AI_PORTAL_QUERY: one row per SQL statement the portal tagged since SnowTelco AI first
-- answered, with its warehouse credits.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW SID_ANALYTICS.SEMANTIC.FCT_AI_PORTAL_QUERY (
    QUERY_ID      COMMENT 'Statement',
    QUERY_TS      COMMENT 'When it started, Lisbon time',
    QUERY_DAY     COMMENT 'Day it started',
    QUERY_SOURCE  COMMENT 'What ran it: SnowTelco AI tools, AI briefs, Insights dashboards, SQL workbench, Customer 360, Other portal pages (and statements before the portal tagged them by source), or Local development',
    WAREHOUSE     COMMENT 'Warehouse it ran on',
    SECONDS       COMMENT 'Seconds it ran',
    CREDITS       COMMENT 'Warehouse credits attributed to it (idle time is not)',
    COST_EUR      COMMENT 'Its cost at the assumed price per credit, EUR'
) COMMENT = 'The cost of AI: every SQL statement the portal tagged since SnowTelco AI first answered, by what ran it, with its warehouse credits'
AS
SELECT h.QUERY_ID, CONVERT_TIMEZONE('Europe/Lisbon', h.START_TIME)::TIMESTAMP_NTZ, CONVERT_TIMEZONE('Europe/Lisbon', h.START_TIME)::DATE,
       CASE WHEN h.QUERY_TAG LIKE '%-dev%' THEN 'Local development'
            WHEN h.QUERY_TAG = 'snowtelco-portal-sid:tool' THEN 'SnowTelco AI tools'
            WHEN h.QUERY_TAG = 'snowtelco-portal-sid:brief' THEN 'AI briefs'
            WHEN h.QUERY_TAG = 'snowtelco-portal-sid:insights' THEN 'Insights dashboards'
            WHEN h.QUERY_TAG = 'snowtelco-portal-sid:workbench' THEN 'SQL workbench'
            WHEN h.QUERY_TAG = 'snowtelco-portal-sid:c360' THEN 'Customer 360'
            ELSE 'Other portal pages' END,
       h.WAREHOUSE_NAME, ROUND(DATEDIFF(millisecond, h.START_TIME, h.END_TIME) / 1000, 1), h.CREDITS_ATTRIBUTED_COMPUTE,
       ROUND(h.CREDITS_ATTRIBUTED_COMPUTE * p.EUR_PER_CREDIT, 6)
FROM SNOWFLAKE.ACCOUNT_USAGE.QUERY_ATTRIBUTION_HISTORY h
CROSS JOIN SID_ANALYTICS.SEMANTIC.AI_COST_ASSUMPTION p
WHERE h.QUERY_TAG LIKE 'snowtelco-portal%' AND h.START_TIME >= p.LIVE_FROM_TS;

-- -----------------------------------------------------------------------------
-- FCT_AI_HOSTING_DAY: one row per day since SnowTelco AI first answered: what the portal's
-- compute pool and its own warehouse cost, used or not.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW SID_ANALYTICS.SEMANTIC.FCT_AI_HOSTING_DAY (
    DAY               COMMENT 'Day, Lisbon time',
    POOL_CREDITS      COMMENT 'Credits of the portal''s compute pool (the container that serves it, running all day)',
    WAREHOUSE_CREDITS COMMENT 'Credits of the app''s own warehouse (the AI briefs and the app''s statements)',
    CREDITS           COMMENT 'Both',
    COST_EUR          COMMENT 'Their cost at the assumed price per credit, EUR',
    IS_TODAY          COMMENT 'TRUE for today, only partly recorded'
) COMMENT = 'The cost of AI: what hosting the portal costs each day, used or not'
AS
WITH live AS (
    SELECT LIVE_FROM AS FROM_DAY, DATEADD(day, -1, LIVE_FROM_TS) AS FROM_TS FROM SID_ANALYTICS.SEMANTIC.AI_COST_ASSUMPTION
), pool AS (
    SELECT CONVERT_TIMEZONE('Europe/Lisbon', h.START_TIME)::DATE AS DAY, SUM(h.CREDITS_USED) AS CREDITS
    FROM SNOWFLAKE.ACCOUNT_USAGE.SNOWPARK_CONTAINER_SERVICES_HISTORY h JOIN live ON h.START_TIME >= live.FROM_TS
    WHERE h.COMPUTE_POOL_NAME LIKE 'SNOWTELCO_PORTAL_POOL_%' GROUP BY 1
), wh AS (
    SELECT CONVERT_TIMEZONE('Europe/Lisbon', h.START_TIME)::DATE AS DAY, SUM(h.CREDITS_USED) AS CREDITS
    FROM SNOWFLAKE.ACCOUNT_USAGE.WAREHOUSE_METERING_HISTORY h JOIN live ON h.START_TIME >= live.FROM_TS
    WHERE h.WAREHOUSE_NAME LIKE 'SNOWTELCO_PORTAL_WH_%' GROUP BY 1
)
SELECT COALESCE(pool.DAY, wh.DAY), COALESCE(pool.CREDITS, 0), COALESCE(wh.CREDITS, 0), COALESCE(pool.CREDITS, 0) + COALESCE(wh.CREDITS, 0),
       ROUND((COALESCE(pool.CREDITS, 0) + COALESCE(wh.CREDITS, 0)) * p.EUR_PER_CREDIT, 2),
       COALESCE(pool.DAY, wh.DAY) = CONVERT_TIMEZONE('Europe/Lisbon', CURRENT_TIMESTAMP())::DATE
FROM pool
FULL JOIN wh ON wh.DAY = pool.DAY
CROSS JOIN live
CROSS JOIN SID_ANALYTICS.SEMANTIC.AI_COST_ASSUMPTION p
WHERE COALESCE(pool.DAY, wh.DAY) >= live.FROM_DAY;

-- -----------------------------------------------------------------------------
-- DIM_AI_DAY: every day from the first SnowTelco AI answer to today, Lisbon time.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW SID_ANALYTICS.SEMANTIC.DIM_AI_DAY (
    DAY        COMMENT 'Day, Lisbon time',
    DAY_LABEL  COMMENT 'Day as YYYY-MM-DD',
    IS_TODAY   COMMENT 'TRUE for today, which Snowflake''s usage history has only partly recorded'
) COMMENT = 'The cost of AI: the days since SnowTelco AI first answered'
AS
WITH live AS (
    SELECT LIVE_FROM AS FROM_DAY, CONVERT_TIMEZONE('Europe/Lisbon', CURRENT_TIMESTAMP())::DATE AS TODAY FROM SID_ANALYTICS.SEMANTIC.AI_COST_ASSUMPTION
)
SELECT DATEADD(day, g.N, live.FROM_DAY)::DATE, TO_VARCHAR(DATEADD(day, g.N, live.FROM_DAY), 'YYYY-MM-DD'), DATEADD(day, g.N, live.FROM_DAY) = live.TODAY
FROM (SELECT ROW_NUMBER() OVER (ORDER BY SEQ4()) - 1 AS N FROM TABLE(GENERATOR(ROWCOUNT => 3660))) g
CROSS JOIN live
WHERE DATEADD(day, g.N, live.FROM_DAY) <= live.TODAY;
