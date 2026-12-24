-- =============================================================================
-- SV_AI_COST: what SnowTelco AI and the portal's AI briefs cost to run, for Cortex Analyst
-- and BI: each answer with its tokens, credits and the SQL its tools ran; each AI brief; the
-- portal's tagged SQL by what ran it; and the portal's hosting by day. The tables are views of
-- Snowflake's own usage history (2h_ai_cost.sql), so the view runs a few hours behind real time
-- and has no calendar of months: everything relates to the days since SnowTelco AI first
-- answered. Credits are priced at an assumed EUR 3.00 (AI_COST_ASSUMPTION).
-- CREATE OR REPLACE ... COPY GRANTS keeps the grants across runs.
-- =============================================================================
CREATE OR REPLACE SEMANTIC VIEW SID_ANALYTICS.SEMANTIC.SV_AI_COST
  TABLES (
    days AS SID_ANALYTICS.SEMANTIC.DIM_AI_DAY PRIMARY KEY (DAY)
      WITH SYNONYMS ('dates', 'dias')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'COMMON')
      COMMENT = 'Days since SnowTelco AI first answered, to today (Lisbon time). Today is only partly recorded.',
    answers AS SID_ANALYTICS.SEMANTIC.FCT_AI_ANSWER PRIMARY KEY (REQUEST_ID)
      WITH SYNONYMS ('SnowTelco AI answers', 'agent requests', 'chat answers', 'respostas')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE')
      COMMENT = 'Each SnowTelco AI answer: its model, seconds, tokens (fresh, cached, written), credits of the tokens and of the SQL its tools ran, and its cost.',
    briefs AS SID_ANALYTICS.SEMANTIC.FCT_AI_BRIEF PRIMARY KEY (QUERY_ID, CALL_HOUR)
      WITH SYNONYMS ('AI briefs', 'AI_COMPLETE calls', 'figure briefs')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE')
      COMMENT = 'Each AI_COMPLETE call of the portal''s AI briefs (the summaries of an Insights figure): model, tokens, credits and cost, hosted or local development.',
    portal_queries AS SID_ANALYTICS.SEMANTIC.FCT_AI_PORTAL_QUERY PRIMARY KEY (QUERY_ID)
      WITH SYNONYMS ('portal SQL', 'portal statements', 'warehouse queries')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE')
      COMMENT = 'Every SQL statement the portal tagged, by what ran it (SnowTelco AI tools, AI briefs, Insights dashboards, the SQL workbench, other pages, local development), with its warehouse credits.',
    hosting AS SID_ANALYTICS.SEMANTIC.FCT_AI_HOSTING_DAY PRIMARY KEY (DAY)
      WITH SYNONYMS ('hosting', 'compute pool', 'fixed cost')
      WITH TAG (SID_CORE.GOVERNANCE.SID_DOMAIN = 'ENTERPRISE')
      COMMENT = 'What hosting the portal costs each day, used or not: its compute pool and its own warehouse.'
  )
  RELATIONSHIPS (
    answers_to_days AS answers (ANSWER_DAY) REFERENCES days,
    briefs_to_days AS briefs (CALL_DAY) REFERENCES days,
    portal_queries_to_days AS portal_queries (QUERY_DAY) REFERENCES days,
    hosting_to_days AS hosting (DAY) REFERENCES days
  )
  DIMENSIONS (
    days.calendar_day AS days.DAY WITH SYNONYMS ('date', 'day', 'data', 'dia') COMMENT = 'Day, Lisbon time',
    days.day_label AS days.DAY_LABEL COMMENT = 'Day as YYYY-MM-DD',
    days.is_today AS days.IS_TODAY COMMENT = 'TRUE for today, which Snowflake''s usage history has only partly recorded',

    answers.answer_model AS answers.MODEL WITH SYNONYMS ('model', 'LLM') COMMENT = 'Model that answered, e.g. claude-opus-5-5',
    answers.answer_hour AS HOUR(answers.ANSWER_TS) COMMENT = 'Hour of the day the question was asked (0 to 23), Lisbon time',

    briefs.brief_model AS briefs.MODEL COMMENT = 'Model that wrote the brief, e.g. claude-sonnet-4-5',
    briefs.brief_function AS briefs.FUNCTION_NAME COMMENT = 'AI function, e.g. AI_COMPLETE',
    briefs.is_hosted_brief AS briefs.IS_HOSTED COMMENT = 'TRUE for briefs of the portal in Snowflake, FALSE for local development',

    portal_queries.query_source AS portal_queries.QUERY_SOURCE WITH SYNONYMS ('source', 'what ran it')
      COMMENT = 'SnowTelco AI tools, AI briefs, Insights dashboards, SQL workbench, Customer 360, Other portal pages (and statements from before the portal tagged them by source) or Local development',
    portal_queries.query_warehouse AS portal_queries.WAREHOUSE COMMENT = 'Warehouse the statement ran on'
  )
  METRICS (
    answers.answer_count AS COUNT(answers.REQUEST_ID) WITH SYNONYMS ('answers', 'questions answered', 'requests') COMMENT = 'SnowTelco AI answers',
    answers.answer_cost_eur AS SUM(answers.COST_EUR) WITH SYNONYMS ('cost of the answers') COMMENT = 'What the answers cost: tokens and tool SQL, at the assumed price per credit, EUR',
    answers.cost_per_answer_eur AS SUM(answers.COST_EUR) / NULLIF(COUNT(answers.REQUEST_ID), 0) WITH SYNONYMS ('cost per answer', 'cost per question')
      COMMENT = 'What an answer costs on average, EUR',
    answers.answer_credits AS SUM(answers.CREDITS) COMMENT = 'Credits of the answers: tokens and tool SQL',
    answers.answer_token_credits AS SUM(answers.TOKEN_CREDITS) COMMENT = 'Credits of the answers'' tokens',
    answers.answer_tool_credits AS SUM(answers.TOOL_CREDITS) COMMENT = 'Warehouse credits of the SQL the answers'' tools ran',
    answers.avg_answer_seconds AS AVG(answers.SECONDS) COMMENT = 'Seconds an answer takes on average, from the question to its end',
    answers.avg_answer_tokens AS AVG(answers.TOKENS) COMMENT = 'Tokens an answer uses on average',
    answers.avg_answer_output_tokens AS AVG(answers.OUTPUT_TOKENS) COMMENT = 'Tokens the model writes per answer on average, its reasoning and tool calls included',
    answers.cached_input_share AS SUM(answers.CACHE_READ_TOKENS) / NULLIF(SUM(answers.INPUT_TOKENS + answers.CACHE_READ_TOKENS + answers.CACHE_WRITE_TOKENS), 0)
      COMMENT = 'Share of the input tokens read from the prompt cache (charged at a fraction), as a decimal',
    answers.avg_tool_statements AS AVG(answers.TOOL_QUERIES) COMMENT = 'SQL statements the tools ran per answer on average',
    answers.agent_minutes_per_answer AS (SUM(answers.COST_EUR) / NULLIF(COUNT(answers.REQUEST_ID), 0)) / NULLIF(MAX(answers.AGENT_EUR_PER_MINUTE), 0)
      WITH SYNONYMS ('break-even minutes', 'agent minutes an answer costs')
      COMMENT = 'Minutes of an outsourced agent''s work that cost what an answer does: an answer pays for itself if it saves an agent this much time',

    briefs.brief_count AS COUNT(briefs.QUERY_ID) WITH SYNONYMS ('briefs', 'AI briefs written') COMMENT = 'AI briefs written',
    briefs.brief_cost_eur AS SUM(briefs.COST_EUR) COMMENT = 'What the AI briefs cost, at the assumed price per credit, EUR',
    briefs.cost_per_brief_eur AS SUM(briefs.COST_EUR) / NULLIF(COUNT(briefs.QUERY_ID), 0) WITH SYNONYMS ('cost per brief') COMMENT = 'What a brief costs on average, EUR',
    briefs.brief_credits AS SUM(briefs.CREDITS) COMMENT = 'Credits of the AI briefs',
    briefs.avg_brief_tokens AS AVG(briefs.INPUT_TOKENS + briefs.OUTPUT_TOKENS) COMMENT = 'Tokens a brief uses on average',

    portal_queries.portal_statements AS COUNT(portal_queries.QUERY_ID) COMMENT = 'SQL statements the portal ran',
    portal_queries.portal_sql_cost_eur AS SUM(portal_queries.COST_EUR) COMMENT = 'What the portal''s SQL cost in warehouse time, at the assumed price per credit, EUR',
    portal_queries.portal_sql_credits AS SUM(portal_queries.CREDITS) COMMENT = 'Warehouse credits of the portal''s SQL',

    hosting.hosting_cost_eur AS SUM(hosting.COST_EUR) WITH SYNONYMS ('fixed cost', 'hosting cost') COMMENT = 'What hosting the portal cost, used or not, at the assumed price per credit, EUR',
    hosting.hosting_credits AS SUM(hosting.CREDITS) COMMENT = 'Credits of the compute pool and the app''s warehouse',
    hosting.hosting_days AS COUNT(hosting.DAY) COMMENT = 'Days of hosting recorded, today included',
    hosting.hosting_cost_per_day_eur AS SUM(IFF(hosting.IS_TODAY, 0, hosting.COST_EUR)) / NULLIF(SUM(IFF(hosting.IS_TODAY, 0, 1)), 0)
      COMMENT = 'What hosting costs a day on average over the complete days (today is only partly recorded), EUR'
  )
  COMMENT = 'What SnowTelco AI and the portal''s AI briefs cost to run, from Snowflake''s own usage history: answers, briefs, the portal''s SQL by source and its hosting, by day.'
  AI_SQL_GENERATION 'Everything comes from Snowflake''s usage history (SNOWFLAKE.ACCOUNT_USAGE), which runs a few hours behind: today (days.is_today) is only partly recorded, so leave it out of averages per day and say so. There is no calendar of months: filter and group by days.calendar_day or days.day_label. Costs in EUR are credits at an assumed EUR 3.00 a credit (AI_COST_ASSUMPTION), not an invoice: say so when you give one. An answer''s cost is its tokens plus the warehouse credits of the SQL its tools ran (answer_tool_credits); statements from before the portal tagged them by source count under Other portal pages, not under the answers. agent_minutes_per_answer compares an answer''s cost with an outsourced agent''s minute (Atalaia Contact''s invoices over its worked hours, the latest three invoiced months): an answer pays for itself if it saves an agent that many minutes; it is a comparison, not a measured saving. Hosting is a fixed daily cost (the compute pool runs all day, used or not): present it apart from the cost per answer, never spread over the answers as if each one caused it. Text values are in English: query_source ''SnowTelco AI tools'', ''AI briefs'', ''Insights dashboards'', ''SQL workbench'', ''Customer 360'', ''Other portal pages'', ''Local development''.'
  AI_QUESTION_CATEGORIZATION 'This view covers what running SnowTelco AI and the portal costs: each SnowTelco AI answer (model, seconds, tokens, credits, the SQL its tools ran, the cost per answer and its equivalent in an agent''s minutes), the AI briefs of Insights figures, the portal''s SQL by what ran it, and the portal''s hosting by day. It has no contact-centre costs (use SV_CARE: care_costs and care_automation) and none of SnowTelco''s business data.'
  AI_VERIFIED_QUERIES (
    vq_cost_per_answer AS (
      QUESTION 'What does a SnowTelco AI answer cost, and how many minutes of an agent''s time is that?'
      VERIFIED_AT 1796601600
      ONBOARDING_QUESTION TRUE
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_AI_COST METRICS answers.answer_count, answers.cost_per_answer_eur, answers.agent_minutes_per_answer, answers.avg_answer_seconds, answers.avg_answer_tokens DIMENSIONS answers.answer_model)'
    ),
    vq_ai_cost_by_day AS (
      QUESTION 'What did SnowTelco AI''s answers and the AI briefs cost each day, next to hosting the portal?'
      VERIFIED_AT 1796601600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_AI_COST METRICS answers.answer_cost_eur, briefs.brief_cost_eur, hosting.hosting_cost_eur DIMENSIONS days.day_label) ORDER BY day_label'
    ),
    vq_portal_sql_by_source AS (
      QUESTION 'What does the portal''s SQL cost by what ran it?'
      VERIFIED_AT 1796601600
      SQL 'SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_AI_COST METRICS portal_queries.portal_statements, portal_queries.portal_sql_cost_eur DIMENSIONS portal_queries.query_source) ORDER BY portal_sql_cost_eur DESC'
    )
  )
  COPY GRANTS;
