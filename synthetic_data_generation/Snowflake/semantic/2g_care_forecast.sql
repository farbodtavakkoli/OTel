-- =============================================================================
-- Semantic layer: contact-centre forecasting and staffing (SV_CARE)
-- How many new calls each helpline queue will get per half-hour, and the agents it then needs
-- to answer 80% of them within the legal 60 seconds, against the agents it had on shift.
--   Demand    new calls: the first attempt of each call that reached a queue. A redial depends
--             on how fast calls were answered, and a call the IVR closed never reached an agent,
--             so neither counts. The calls about an event (a storm, a fire, the blackout,
--             service still not restored after one, a suspected SIM swap) are kept apart: no
--             calendar foresees them, so the forecast is of the routine calls, and an incident
--             adds its calls as a what-if (CARE_INCIDENT_CALL_RATE).
--   Forecast  as workforce planners do it: each queue's calls per day, then spread over the day
--             by the queue's usual half-hour profile for that kind of day. The day is forecast by
--             SNOWFLAKE.ML.FORECAST, one series per queue, learning only from drivers known in
--             advance: the kind of day (working day, Saturday, Sunday, national holiday), whether the
--             queue opens, the price-update letters SID holds and the bill-run days. There are too few
--             holidays (about 13 a year) for the models to learn, so a holiday takes the forecast of the
--             queue's nearest Sunday, as planners staff it: in this data a holiday is as quiet as a
--             Sunday (a model that learned holidays on their own, or with a factor, did worse). They
--             learn from complete months only: the data's last, partial month holds a whole
--             month's contacts in its days (the generator draws each customer's contacts for
--             the month, then places them in the days the data has), so its days run about 30%
--             busier than any real month. The test model learns to the start of the last two
--             complete months and forecasts them, against a simple baseline (the same queue and
--             kind of day over the 28 days before, spread by the same profile); the live model
--             learns every complete month and forecasts on to the 14 days after the data, which
--             are kept. (A model of every half-hour took 10 to 16 minutes of a medium warehouse
--             to train; a model of days takes a minute and a half.)
--   Staffing  Erlang C: the fewest agents that answer 80% of the calls within 60 s at the
--             queue's handle time, over the 85% of their shift agents are available (15%
--             in-shift shrinkage: pauses, coaching). The 60 s is SID's rule CARE_MAX_WAIT_S; the
--             80% target and the shrinkage are SnowTelco's planning assumptions, stated in
--             CARE_FORECAST_RUN.
-- The models are trained when the layer is built and their results stored: nothing calls them
-- while the portal is used. The algorithm cannot be seeded, so a rebuild can move the forecasts
-- slightly.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- REF_PUBLIC_HOLIDAY: Portugal's national public holidays, which the forecasts need beyond the
-- end of the data (SID knows working days only from the rosters, and there are none ahead).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.REF_PUBLIC_HOLIDAY (
    DAY   DATE    NOT NULL COMMENT 'Day of the holiday',
    NAME  VARCHAR NOT NULL COMMENT 'Holiday, e.g. Natal, Dia de Portugal',
    CONSTRAINT PK_REF_PUBLIC_HOLIDAY PRIMARY KEY (DAY) RELY
) COMMENT = 'Portugal''s national public holidays (Código do Trabalho, art. 234.º), October 2024 to 2027'
AS
SELECT $1::DATE, $2 FROM VALUES
    ('2024-10-05', 'Implantação da República'), ('2024-11-01', 'Dia de Todos-os-Santos'), ('2024-12-01', 'Restauração da Independência'),
    ('2024-12-08', 'Imaculada Conceição'), ('2024-12-25', 'Natal'),
    ('2025-01-01', 'Ano Novo'), ('2025-04-18', 'Sexta-feira Santa'), ('2025-04-20', 'Domingo de Páscoa'), ('2025-04-25', 'Dia da Liberdade'),
    ('2025-05-01', 'Dia do Trabalhador'), ('2025-06-10', 'Dia de Portugal'), ('2025-06-19', 'Corpo de Deus'), ('2025-08-15', 'Assunção de Nossa Senhora'),
    ('2025-10-05', 'Implantação da República'), ('2025-11-01', 'Dia de Todos-os-Santos'), ('2025-12-01', 'Restauração da Independência'),
    ('2025-12-08', 'Imaculada Conceição'), ('2025-12-25', 'Natal'),
    ('2026-01-01', 'Ano Novo'), ('2026-04-03', 'Sexta-feira Santa'), ('2026-04-05', 'Domingo de Páscoa'), ('2026-04-25', 'Dia da Liberdade'),
    ('2026-05-01', 'Dia do Trabalhador'), ('2026-06-04', 'Corpo de Deus'), ('2026-06-10', 'Dia de Portugal'), ('2026-08-15', 'Assunção de Nossa Senhora'),
    ('2026-10-05', 'Implantação da República'), ('2026-11-01', 'Dia de Todos-os-Santos'), ('2026-12-01', 'Restauração da Independência'),
    ('2026-12-08', 'Imaculada Conceição'), ('2026-12-25', 'Natal'),
    ('2027-01-01', 'Ano Novo'), ('2027-03-26', 'Sexta-feira Santa'), ('2027-03-28', 'Domingo de Páscoa'), ('2027-04-25', 'Dia da Liberdade'),
    ('2027-05-01', 'Dia do Trabalhador'), ('2027-05-27', 'Corpo de Deus'), ('2027-06-10', 'Dia de Portugal'), ('2027-08-15', 'Assunção de Nossa Senhora'),
    ('2027-10-05', 'Implantação da República'), ('2027-11-01', 'Dia de Todos-os-Santos'), ('2027-12-01', 'Restauração da Independência'),
    ('2027-12-08', 'Imaculada Conceição'), ('2027-12-25', 'Natal')
ORDER BY 1;

-- -----------------------------------------------------------------------------
-- CARE_FORECAST_RUN: the two forecasts, what each learned from and covers, and the staffing
-- rule they are planned to.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.CARE_FORECAST_RUN (
    FORECAST_RUN         VARCHAR      NOT NULL COMMENT 'Teste (the backtest, against what happened) or Previsão (the live forecast, after the data)',
    TRAIN_FROM           DATE         NOT NULL COMMENT 'First day the model learned from',
    TRAIN_TO             DATE         NOT NULL COMMENT 'Last day the model learned from: the end of a complete month',
    FORECAST_FROM        DATE         NOT NULL COMMENT 'First day kept: the test''s first day, or the first day after the data (the live model forecasts from TRAIN_TO on)',
    FORECAST_TO          DATE         NOT NULL COMMENT 'Last day kept',
    SERVICE_LEVEL_TARGET NUMBER(4,2)  NOT NULL COMMENT 'Share of calls to answer within the wait limit: 0.80 (SnowTelco''s planning target)',
    MAX_WAIT_SECONDS     NUMBER(4,0)  NOT NULL COMMENT 'The wait limit, from SID''s rule CARE_MAX_WAIT_S (DL 134/2009: 60 s)',
    SHRINKAGE            NUMBER(4,2)  NOT NULL COMMENT 'Share of shift time agents are not available for calls: 0.15 (pauses, coaching; SnowTelco''s planning assumption)',
    CONSTRAINT PK_CARE_FORECAST_RUN PRIMARY KEY (FORECAST_RUN) RELY
) COMMENT = 'Contact-centre forecasts: the test and the live run, their dates and the staffing rule they are planned to'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_DAY, MAX(SNAPSHOT_DATE) AS LAST_DAY, LAST_DAY(MAX(IFF(IS_COMPLETE, MONTH_START, NULL))) AS LAST_COMPLETE_DAY,
           DATEADD(month, -1, MAX(IFF(IS_COMPLETE, MONTH_START, NULL)))::DATE AS TEST_FROM
    FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), lim AS (
    SELECT ANY_VALUE(re.NAME)::NUMBER AS WAIT_S
    FROM SID_CORE.COMMON.POLICY p JOIN SID_CORE.COMMON.ROOT_ENTITY re ON re.ROOT_ENTITY_ID = p.POLICY_ID
    WHERE p.KEY_WORDS = 'CARE_MAX_WAIT_S' AND re.ID LIKE 'VAL-%'
)
SELECT 'Teste', cal.FIRST_DAY, DATEADD(day, -1, cal.TEST_FROM), cal.TEST_FROM, cal.LAST_COMPLETE_DAY, 0.80, lim.WAIT_S, 0.15 FROM cal, lim
UNION ALL
SELECT 'Previsão', cal.FIRST_DAY, cal.LAST_COMPLETE_DAY, DATEADD(day, 1, cal.LAST_DAY), DATEADD(day, 14, cal.LAST_DAY), 0.80, lim.WAIT_S, 0.15 FROM cal, lim;

-- -----------------------------------------------------------------------------
-- CARE_ERLANG_AGENTS: the fewest agents that answer the share SL of the calls within T_S
-- seconds, for CALLS arriving in PERIOD_S seconds at AHT_S seconds each (Erlang C).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION SID_ANALYTICS.SEMANTIC.CARE_ERLANG_AGENTS(CALLS FLOAT, AHT_S FLOAT, PERIOD_S FLOAT, SL FLOAT, T_S FLOAT)
RETURNS FLOAT
LANGUAGE JAVASCRIPT
COMMENT = 'Erlang C: the fewest agents that answer the share SL of CALLS within T_S seconds, at AHT_S seconds a call, over PERIOD_S seconds'
AS $$
  var load = CALLS * AHT_S / PERIOD_S;               // offered load, in erlangs
  if (!(load > 0)) { return 0; }
  var blocking = 1.0;
  for (var agents = 1; agents <= 5000; agents++) {
    blocking = load * blocking / (agents + load * blocking);   // Erlang B, one agent at a time
    if (agents > load) {
      var waits = agents * blocking / (agents - load * (1 - blocking));   // Erlang C: chance a call waits
      if (1 - waits * Math.exp(-(agents - load) * T_S / AHT_S) >= SL) { return agents; }
    }
  }
  return 5000;
$$;

-- -----------------------------------------------------------------------------
-- CARE_DEMAND: one row per helpline queue and half-hour, from the start of the calendar to 14
-- days after the data: the drivers known in advance and, up to the end of the data, the new
-- calls (what the models learn from and the forecasts are tested against).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.CARE_DEMAND (
    QUEUE_ID         NUMBER(38,0)  NOT NULL COMMENT 'Helpline queue (DIM_CARE_QUEUE)',
    QUEUE_CODE       VARCHAR       NOT NULL COMMENT 'TECNICO, FATURACAO, COMERCIAL, RETENCAO or EMPRESAS: one series of the models each',
    INTERVAL_START   TIMESTAMP_NTZ NOT NULL COMMENT 'Start of the half-hour, Lisbon time',
    INTERVAL_DAY     DATE          NOT NULL COMMENT 'Day of the half-hour',
    HALF_HOUR        VARCHAR       NOT NULL COMMENT 'Time of day the half-hour starts, e.g. 09:30',
    DAY_KIND         VARCHAR       NOT NULL COMMENT 'Dia útil, Sábado, Domingo or Feriado (a national public holiday)',
    IS_OPEN          BOOLEAN       NOT NULL COMMENT 'TRUE when the queue is open in the half-hour, by its opening hours (working-day queues close on weekends and holidays)',
    IS_PRICE_UPDATE  BOOLEAN       NOT NULL COMMENT 'TRUE from the day a price-update letter went out to the end of the first month at the new prices',
    IS_BILL_RUN_DAY  BOOLEAN       NOT NULL COMMENT 'TRUE on the days of the month bills are issued',
    IS_AFTER_DATA    BOOLEAN       NOT NULL COMMENT 'TRUE for the 14 days after the data, which the live model forecasts',
    NEW_CALLS        NUMBER(9,0)   COMMENT 'Calls that reached the queue, each at its first attempt (redials and calls the IVR closed are not counted); NULL after the data',
    EVENT_CALLS      NUMBER(9,0)   COMMENT 'Of them, about a storm, a fire, the blackout, service still not restored after one, or a suspected SIM swap',
    ROUTINE_CALLS    NUMBER(9,0)   COMMENT 'The other new calls: what the models forecast',
    CONSTRAINT PK_CARE_DEMAND PRIMARY KEY (QUEUE_ID, INTERVAL_START) RELY
) COMMENT = 'Helpline demand per queue and half-hour: new calls (routine and about events) with the drivers known in advance, and the 14 days after the data to forecast'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_DAY, MAX(SNAPSHOT_DATE) AS LAST_DAY FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), d AS (
    SELECT DATEADD(day, g.N, cal.FIRST_DAY)::DATE AS DAY, DATEADD(day, g.N, cal.FIRST_DAY) > cal.LAST_DAY AS IS_AFTER_DATA
    FROM (SELECT ROW_NUMBER() OVER (ORDER BY SEQ4()) - 1 AS N FROM TABLE(GENERATOR(ROWCOUNT => 4000))) g
    CROSS JOIN cal
    WHERE DATEADD(day, g.N, cal.FIRST_DAY) <= DATEADD(day, 14, cal.LAST_DAY)
), q AS (
    -- opening hours as SID states them: 'Todos os dias, 24 horas', 'Todos os dias, 08:00-24:00', 'Dias úteis, 09:00-20:00'
    SELECT QUEUE_ID, QUEUE_CODE, IS_WORKING_DAYS_ONLY,
           IFF(OPENING_HOURS LIKE '%24 horas', 0,
               REGEXP_SUBSTR(OPENING_HOURS, '([0-9]{2}):([0-9]{2})-', 1, 1, 'e', 1)::INT * 60 + REGEXP_SUBSTR(OPENING_HOURS, '([0-9]{2}):([0-9]{2})-', 1, 1, 'e', 2)::INT) AS OPEN_MIN,
           IFF(OPENING_HOURS LIKE '%24 horas', 1440,
               REGEXP_SUBSTR(OPENING_HOURS, '-([0-9]{2}):([0-9]{2})', 1, 1, 'e', 1)::INT * 60 + REGEXP_SUBSTR(OPENING_HOURS, '-([0-9]{2}):([0-9]{2})', 1, 1, 'e', 2)::INT) AS CLOSE_MIN
    FROM SID_ANALYTICS.SEMANTIC.DIM_CARE_QUEUE
    WHERE IS_VOICE_QUEUE
), letters AS (
    -- the yearly letters, e.g. 'Atualização de preços a partir de 1 de fevereiro de 2026 (...)'
    SELECT TO_DATE(START_DATE) AS LETTER_DAY, ANY_VALUE(DESCRIPTION) AS TXT
    FROM SID_CORE.COMMON.BUSINESS_INTERACTION
    WHERE DESCRIPTION LIKE 'Atualização de preços a partir de %'
    GROUP BY 1 HAVING COUNT(*) > 1000
), price AS (
    SELECT LETTER_DAY,
           LAST_DAY(DATE_FROM_PARTS(REGEXP_SUBSTR(TXT, 'a partir de [0-9]+ de [^ ]+ de ([0-9]{4})', 1, 1, 'e', 1)::INT,
                                    ARRAY_POSITION(REGEXP_SUBSTR(TXT, 'a partir de [0-9]+ de ([^ ]+) de', 1, 1, 'e', 1)::VARIANT,
                                                   ['janeiro', 'fevereiro', 'março', 'abril', 'maio', 'junho', 'julho', 'agosto', 'setembro', 'outubro', 'novembro', 'dezembro']) + 1,
                                    1)) AS UNTIL_DAY
    FROM letters
), bill AS (
    -- the days of the month the latest three months' bills were issued on
    SELECT DAY(c.BILL_DATE) AS DAY_OF_MONTH
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION c, cal
    WHERE c.BILL_DATE > DATEADD(month, -3, cal.LAST_DAY)
    GROUP BY 1 HAVING COUNT(*) > 10000
), calls AS (
    SELECT a.QUEUE_ID, a.INTERVAL_START, COUNT(*) AS NEW_CALLS,
           COUNT_IF(c.REASON IN ('Falha de serviço (intempérie)', 'Falha de serviço (incêndio)', 'Falha de serviço (apagão)',
                                 'Reclamação: serviço ainda não reposto', 'Perda de serviço móvel - suspeita de SIM swap')) AS EVENT_CALLS
    FROM SID_ANALYTICS.SEMANTIC.FCT_CALL_ATTEMPT a
    JOIN SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT c ON c.CONTACT_ID = a.CONTACT_ID
    WHERE a.ATTEMPT_NUMBER = 1 AND a.IS_OFFERED
    GROUP BY 1, 2
), slots AS (
    SELECT q.QUEUE_ID, q.QUEUE_CODE, DATEADD(minute, 30 * k.INDEX, d.DAY::TIMESTAMP_NTZ) AS T, d.DAY, d.IS_AFTER_DATA,
           CASE WHEN h.DAY IS NOT NULL THEN 'Feriado' WHEN DAYOFWEEKISO(d.DAY) = 7 THEN 'Domingo' WHEN DAYOFWEEKISO(d.DAY) = 6 THEN 'Sábado' ELSE 'Dia útil' END AS DAY_KIND,
           30 * k.INDEX >= q.OPEN_MIN AND 30 * k.INDEX < q.CLOSE_MIN AND NOT (q.IS_WORKING_DAYS_ONLY AND (h.DAY IS NOT NULL OR DAYOFWEEKISO(d.DAY) >= 6)) AS IS_OPEN
    FROM q
    CROSS JOIN d
    CROSS JOIN TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, 48))) k
    LEFT JOIN SID_ANALYTICS.SEMANTIC.REF_PUBLIC_HOLIDAY h ON h.DAY = d.DAY
)
SELECT s.QUEUE_ID, s.QUEUE_CODE, s.T, s.DAY, TO_VARCHAR(s.T, 'HH24:MI'), s.DAY_KIND, s.IS_OPEN,
       EXISTS (SELECT 1 FROM price p WHERE s.DAY BETWEEN p.LETTER_DAY AND p.UNTIL_DAY),
       DAY(s.DAY) IN (SELECT DAY_OF_MONTH FROM bill), s.IS_AFTER_DATA,
       IFF(s.IS_AFTER_DATA, NULL, COALESCE(c.NEW_CALLS, 0)), IFF(s.IS_AFTER_DATA, NULL, COALESCE(c.EVENT_CALLS, 0)),
       IFF(s.IS_AFTER_DATA, NULL, COALESCE(c.NEW_CALLS, 0) - COALESCE(c.EVENT_CALLS, 0))
FROM slots s
LEFT JOIN calls c ON c.QUEUE_ID = s.QUEUE_ID AND c.INTERVAL_START = s.T
ORDER BY s.T, s.QUEUE_ID;

-- -----------------------------------------------------------------------------
-- CARE_DEMAND_DAY: the same by queue and day: what the models learn from and forecast.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.CARE_DEMAND_DAY (
    QUEUE_ID         NUMBER(38,0)  NOT NULL COMMENT 'Helpline queue (DIM_CARE_QUEUE)',
    QUEUE_CODE       VARCHAR       NOT NULL COMMENT 'TECNICO, FATURACAO, COMERCIAL, RETENCAO or EMPRESAS: one series of the models each',
    DAY              DATE          NOT NULL COMMENT 'Day',
    DAY_TS           TIMESTAMP_NTZ NOT NULL COMMENT 'The day as a timestamp, the models'' time axis',
    DAY_KIND         VARCHAR       NOT NULL COMMENT 'Dia útil, Sábado, Domingo or Feriado (a national public holiday)',
    IS_OPEN          BOOLEAN       NOT NULL COMMENT 'TRUE when the queue opens that day (working-day queues close on weekends and holidays)',
    IS_PRICE_UPDATE  BOOLEAN       NOT NULL COMMENT 'TRUE from the day a price-update letter went out to the end of the first month at the new prices',
    IS_BILL_RUN_DAY  BOOLEAN       NOT NULL COMMENT 'TRUE on the days of the month bills are issued',
    IS_AFTER_DATA    BOOLEAN       NOT NULL COMMENT 'TRUE for the 14 days after the data, which the live model forecasts',
    NEW_CALLS        NUMBER(9,0)   COMMENT 'Calls that reached the queue, each at its first attempt; NULL after the data',
    EVENT_CALLS      NUMBER(9,0)   COMMENT 'Of them, about a storm, a fire, the blackout, service still not restored after one, or a suspected SIM swap',
    ROUTINE_CALLS    NUMBER(9,0)   COMMENT 'The other new calls: what the models forecast',
    CONSTRAINT PK_CARE_DEMAND_DAY PRIMARY KEY (QUEUE_ID, DAY) RELY
) COMMENT = 'Helpline demand per queue and day: new calls (routine and about events) with the drivers known in advance, and the 14 days after the data to forecast'
AS
SELECT QUEUE_ID, QUEUE_CODE, INTERVAL_DAY, INTERVAL_DAY::TIMESTAMP_NTZ, ANY_VALUE(DAY_KIND), BOOLOR_AGG(IS_OPEN), ANY_VALUE(IS_PRICE_UPDATE),
       ANY_VALUE(IS_BILL_RUN_DAY), ANY_VALUE(IS_AFTER_DATA), SUM(NEW_CALLS), SUM(EVENT_CALLS), SUM(ROUTINE_CALLS)
FROM SID_ANALYTICS.SEMANTIC.CARE_DEMAND
GROUP BY 1, 2, 3
ORDER BY 3, 1;

-- -----------------------------------------------------------------------------
-- CARE_CALL_PROFILE: how each queue's routine calls spread over the day, by kind of day (Sundays
-- and holidays together), over the 8 weeks each model learned last: the share of the day's calls
-- each half-hour gets.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.CARE_CALL_PROFILE (
    FORECAST_RUN  VARCHAR      NOT NULL COMMENT 'Teste or Previsão (CARE_FORECAST_RUN)',
    QUEUE_ID      NUMBER(38,0) NOT NULL COMMENT 'Helpline queue',
    DAY_GROUP     VARCHAR      NOT NULL COMMENT 'Dia útil, Sábado, or Domingo e feriado',
    HALF_HOUR     VARCHAR      NOT NULL COMMENT 'Time of day the half-hour starts, e.g. 09:30',
    SHARE         FLOAT        NOT NULL COMMENT 'Share of the day''s routine calls the half-hour gets',
    CONSTRAINT PK_CARE_CALL_PROFILE PRIMARY KEY (FORECAST_RUN, QUEUE_ID, DAY_GROUP, HALF_HOUR) RELY
) COMMENT = 'Each helpline queue''s half-hour profile of routine calls by kind of day, over the 8 weeks each forecast learned last'
AS
WITH h AS (
    SELECT r.FORECAST_RUN, d.QUEUE_ID, IFF(d.DAY_KIND IN ('Domingo', 'Feriado'), 'Domingo e feriado', d.DAY_KIND) AS DAY_GROUP, d.HALF_HOUR,
           SUM(d.ROUTINE_CALLS) AS CALLS
    FROM SID_ANALYTICS.SEMANTIC.CARE_DEMAND d
    JOIN SID_ANALYTICS.SEMANTIC.CARE_FORECAST_RUN r ON d.INTERVAL_DAY BETWEEN DATEADD(day, -55, r.TRAIN_TO) AND r.TRAIN_TO
    GROUP BY 1, 2, 3, 4
)
SELECT FORECAST_RUN, QUEUE_ID, DAY_GROUP, HALF_HOUR, COALESCE(CALLS / NULLIF(SUM(CALLS) OVER (PARTITION BY FORECAST_RUN, QUEUE_ID, DAY_GROUP), 0), 0)
FROM h
ORDER BY 1, 2, 3, 4;

-- -----------------------------------------------------------------------------
-- The models: gradient boosting (SNOWFLAKE.ML.FORECAST) on the routine calls per day, one series
-- per queue. The test model learns up to the test; the live model from every complete month. Their
-- own evaluation is off: FCT_CARE_FORECAST_DAY measures the test against what happened.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE SNOWFLAKE.ML.FORECAST SID_ANALYTICS.SEMANTIC.CARE_FORECAST_TEST_MODEL(
    INPUT_DATA => SYSTEM$QUERY_REFERENCE('SELECT d.QUEUE_CODE, d.DAY_TS, d.ROUTINE_CALLS, d.DAY_KIND, d.IS_OPEN::INT AS IS_OPEN, d.IS_PRICE_UPDATE::INT AS IS_PRICE_UPDATE, d.IS_BILL_RUN_DAY::INT AS IS_BILL_RUN_DAY FROM SID_ANALYTICS.SEMANTIC.CARE_DEMAND_DAY d JOIN SID_ANALYTICS.SEMANTIC.CARE_FORECAST_RUN r ON r.FORECAST_RUN = ''Teste'' AND d.DAY <= r.TRAIN_TO'),
    SERIES_COLNAME => 'QUEUE_CODE',
    TIMESTAMP_COLNAME => 'DAY_TS',
    TARGET_COLNAME => 'ROUTINE_CALLS',
    CONFIG_OBJECT => {'evaluate': FALSE}
);

CREATE OR REPLACE SNOWFLAKE.ML.FORECAST SID_ANALYTICS.SEMANTIC.CARE_FORECAST_MODEL(
    INPUT_DATA => SYSTEM$QUERY_REFERENCE('SELECT d.QUEUE_CODE, d.DAY_TS, d.ROUTINE_CALLS, d.DAY_KIND, d.IS_OPEN::INT AS IS_OPEN, d.IS_PRICE_UPDATE::INT AS IS_PRICE_UPDATE, d.IS_BILL_RUN_DAY::INT AS IS_BILL_RUN_DAY FROM SID_ANALYTICS.SEMANTIC.CARE_DEMAND_DAY d JOIN SID_ANALYTICS.SEMANTIC.CARE_FORECAST_RUN r ON r.FORECAST_RUN = ''Previsão'' AND d.DAY <= r.TRAIN_TO'),
    SERIES_COLNAME => 'QUEUE_CODE',
    TIMESTAMP_COLNAME => 'DAY_TS',
    TARGET_COLNAME => 'ROUTINE_CALLS',
    CONFIG_OBJECT => {'evaluate': FALSE}
);

-- CARE_FORECAST_OUTPUT: both models' daily forecasts as they returned them, with their 90%
-- intervals (an intermediate of FCT_CARE_FORECAST_DAY), saved from each method's result on this
-- connection.
EXECUTE IMMEDIATE $$
BEGIN
    CALL SID_ANALYTICS.SEMANTIC.CARE_FORECAST_TEST_MODEL!FORECAST(
        INPUT_DATA => SYSTEM$QUERY_REFERENCE('SELECT d.QUEUE_CODE, d.DAY_TS, d.DAY_KIND, d.IS_OPEN::INT AS IS_OPEN, d.IS_PRICE_UPDATE::INT AS IS_PRICE_UPDATE, d.IS_BILL_RUN_DAY::INT AS IS_BILL_RUN_DAY FROM SID_ANALYTICS.SEMANTIC.CARE_DEMAND_DAY d JOIN SID_ANALYTICS.SEMANTIC.CARE_FORECAST_RUN r ON r.FORECAST_RUN = ''Teste'' AND d.DAY > r.TRAIN_TO AND d.DAY <= r.FORECAST_TO'),
        SERIES_COLNAME => 'QUEUE_CODE',
        TIMESTAMP_COLNAME => 'DAY_TS',
        CONFIG_OBJECT => {'prediction_interval': 0.9});
    CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.CARE_FORECAST_OUTPUT (
        FORECAST_RUN  VARCHAR NOT NULL COMMENT 'Teste or Previsão',
        QUEUE_CODE    VARCHAR NOT NULL COMMENT 'Queue (the series)',
        DAY           DATE    NOT NULL COMMENT 'Day forecast',
        FORECAST      FLOAT   COMMENT 'Routine new calls forecast for the day',
        LOWER_BOUND   FLOAT   COMMENT 'Lower end of the 90% prediction interval',
        UPPER_BOUND   FLOAT   COMMENT 'Upper end of the 90% prediction interval',
        CONSTRAINT PK_CARE_FORECAST_OUTPUT PRIMARY KEY (FORECAST_RUN, QUEUE_CODE, DAY) RELY
    ) COMMENT = 'Contact-centre daily forecasts as the models returned them (intermediate of FCT_CARE_FORECAST_DAY)'
    AS SELECT 'Teste', SERIES::VARCHAR, TS::DATE, FORECAST, LOWER_BOUND, UPPER_BOUND FROM TABLE(RESULT_SCAN(LAST_QUERY_ID()));
    CALL SID_ANALYTICS.SEMANTIC.CARE_FORECAST_MODEL!FORECAST(
        INPUT_DATA => SYSTEM$QUERY_REFERENCE('SELECT d.QUEUE_CODE, d.DAY_TS, d.DAY_KIND, d.IS_OPEN::INT AS IS_OPEN, d.IS_PRICE_UPDATE::INT AS IS_PRICE_UPDATE, d.IS_BILL_RUN_DAY::INT AS IS_BILL_RUN_DAY FROM SID_ANALYTICS.SEMANTIC.CARE_DEMAND_DAY d JOIN SID_ANALYTICS.SEMANTIC.CARE_FORECAST_RUN r ON r.FORECAST_RUN = ''Previsão'' AND d.DAY > r.TRAIN_TO AND d.DAY <= r.FORECAST_TO'),
        SERIES_COLNAME => 'QUEUE_CODE',
        TIMESTAMP_COLNAME => 'DAY_TS',
        CONFIG_OBJECT => {'prediction_interval': 0.9});
    INSERT INTO SID_ANALYTICS.SEMANTIC.CARE_FORECAST_OUTPUT
        SELECT 'Previsão', SERIES::VARCHAR, TS::DATE, FORECAST, LOWER_BOUND, UPPER_BOUND FROM TABLE(RESULT_SCAN(LAST_QUERY_ID()));
    RETURN 'care forecasts: ' || (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.CARE_FORECAST_OUTPUT) || ' queue days';
END;
$$;

-- -----------------------------------------------------------------------------
-- FCT_CARE_FORECAST_DAY: one row per helpline queue and day of the test (the last two complete
-- months) and of the 14 days after the data: the forecast with its 90% interval, the baseline, and
-- in the test the calls that came.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CARE_FORECAST_DAY (
    QUEUE_ID        NUMBER(38,0) NOT NULL COMMENT 'Helpline queue (DIM_CARE_QUEUE)',
    DAY             DATE         NOT NULL COMMENT 'Day forecast',
    DAY_KIND        VARCHAR      NOT NULL COMMENT 'Dia útil, Sábado, Domingo or Feriado',
    FORECAST_RUN    VARCHAR      NOT NULL COMMENT 'Teste (the backtest over the last two complete months) or Previsão (the 14 days after the data)',
    IS_OPEN         BOOLEAN      NOT NULL COMMENT 'TRUE when the queue opens that day',
    FORECAST_CALLS  NUMBER(9,1)  NOT NULL COMMENT 'Routine new calls the model forecast; on a national holiday, its forecast for the queue''s nearest Sunday (0 when the queue is closed)',
    FORECAST_LOW    NUMBER(9,1)  NOT NULL COMMENT 'Lower end of its 90% prediction interval',
    FORECAST_HIGH   NUMBER(9,1)  NOT NULL COMMENT 'Upper end of its 90% prediction interval',
    BASELINE_CALLS  NUMBER(9,1)  NOT NULL COMMENT 'The baseline: the average routine new calls of the same queue and kind of day over the 28 days the model learned last (Sundays stand for holidays)',
    ROUTINE_CALLS   NUMBER(9,0)  COMMENT 'Routine new calls that came; NULL after the data',
    EVENT_CALLS     NUMBER(9,0)  COMMENT 'New calls about an event that came; NULL after the data',
    CONSTRAINT PK_FCT_CARE_FORECAST_DAY PRIMARY KEY (QUEUE_ID, DAY) RELY
) COMMENT = 'Helpline forecasts per queue and day: the test against what happened and the 14 days after the data, with 90% intervals and a baseline'
AS
WITH base AS (
    SELECT r.FORECAST_RUN, d.QUEUE_ID, IFF(d.DAY_KIND = 'Feriado', 'Domingo', d.DAY_KIND) AS KIND, AVG(d.ROUTINE_CALLS) AS CALLS
    FROM SID_ANALYTICS.SEMANTIC.CARE_DEMAND_DAY d
    JOIN SID_ANALYTICS.SEMANTIC.CARE_FORECAST_RUN r ON d.DAY BETWEEN DATEADD(day, -27, r.TRAIN_TO) AND r.TRAIN_TO
    WHERE d.IS_OPEN
    GROUP BY 1, 2, 3
)
, sunday AS (
    -- a holiday's forecast: the queue's nearest Sunday the model forecast (the earlier one when two are as near)
    SELECT o.FORECAST_RUN, o.QUEUE_CODE, h.DAY, o.FORECAST, o.LOWER_BOUND, o.UPPER_BOUND
    FROM SID_ANALYTICS.SEMANTIC.CARE_DEMAND_DAY h
    JOIN SID_ANALYTICS.SEMANTIC.CARE_FORECAST_OUTPUT o ON o.QUEUE_CODE = h.QUEUE_CODE AND DAYOFWEEKISO(o.DAY) = 7 AND ABS(DATEDIFF(day, o.DAY, h.DAY)) <= 6
    WHERE h.DAY_KIND = 'Feriado'
    QUALIFY ROW_NUMBER() OVER (PARTITION BY o.FORECAST_RUN, o.QUEUE_CODE, h.DAY ORDER BY ABS(DATEDIFF(day, o.DAY, h.DAY)), o.DAY) = 1
)
SELECT d.QUEUE_ID, d.DAY, d.DAY_KIND, o.FORECAST_RUN, d.IS_OPEN,
       ROUND(IFF(d.IS_OPEN, GREATEST(COALESCE(su.FORECAST, o.FORECAST), 0), 0), 1), ROUND(IFF(d.IS_OPEN, GREATEST(COALESCE(su.LOWER_BOUND, o.LOWER_BOUND), 0), 0), 1),
       ROUND(IFF(d.IS_OPEN, GREATEST(COALESCE(su.UPPER_BOUND, o.UPPER_BOUND), 0), 0), 1), ROUND(IFF(d.IS_OPEN, COALESCE(b.CALLS, 0), 0), 1),
       d.ROUTINE_CALLS, d.EVENT_CALLS
FROM SID_ANALYTICS.SEMANTIC.CARE_FORECAST_OUTPUT o
JOIN SID_ANALYTICS.SEMANTIC.CARE_DEMAND_DAY d ON d.QUEUE_CODE = o.QUEUE_CODE AND d.DAY = o.DAY
JOIN SID_ANALYTICS.SEMANTIC.CARE_FORECAST_RUN r ON r.FORECAST_RUN = o.FORECAST_RUN AND o.DAY BETWEEN r.FORECAST_FROM AND r.FORECAST_TO
LEFT JOIN sunday su ON su.FORECAST_RUN = o.FORECAST_RUN AND su.QUEUE_CODE = o.QUEUE_CODE AND su.DAY = o.DAY
LEFT JOIN base b ON b.FORECAST_RUN = o.FORECAST_RUN AND b.QUEUE_ID = d.QUEUE_ID AND b.KIND = IFF(d.DAY_KIND = 'Feriado', 'Domingo', d.DAY_KIND)
ORDER BY d.DAY, d.QUEUE_ID;

-- -----------------------------------------------------------------------------
-- FCT_CARE_FORECAST: one row per helpline queue and half-hour of the same days: the day's
-- forecast and baseline spread by the queue's profile (CARE_CALL_PROFILE), the agents each needs
-- by Erlang C and, in the test, the calls that came, the agents on shift and how the half-hour
-- went. AGENTS_SHORT is what a planner with the forecast would have seen missing before the day.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CARE_FORECAST (
    QUEUE_ID              NUMBER(38,0)  NOT NULL COMMENT 'Helpline queue (DIM_CARE_QUEUE)',
    INTERVAL_START        TIMESTAMP_NTZ NOT NULL COMMENT 'Start of the half-hour, Lisbon time',
    INTERVAL_DAY          DATE          NOT NULL COMMENT 'Day of the half-hour',
    HALF_HOUR             VARCHAR       NOT NULL COMMENT 'Time of day the half-hour starts, e.g. 09:30',
    INTERVAL_HOUR         NUMBER(2,0)   NOT NULL COMMENT 'Hour of the day the half-hour is in (0 to 23)',
    DAY_KIND              VARCHAR       NOT NULL COMMENT 'Dia útil, Sábado, Domingo or Feriado',
    FORECAST_RUN          VARCHAR       NOT NULL COMMENT 'Teste (the backtest) or Previsão (the 14 days after the data)',
    IS_OPEN               BOOLEAN       NOT NULL COMMENT 'TRUE when the queue is open in the half-hour',
    FORECAST_CALLS        NUMBER(9,2)   NOT NULL COMMENT 'Routine new calls forecast for the half-hour: the day''s forecast times the half-hour''s share of the day (0 when closed)',
    BASELINE_CALLS        NUMBER(9,2)   NOT NULL COMMENT 'The baseline''s, spread the same way',
    ROUTINE_CALLS         NUMBER(9,0)   COMMENT 'Routine new calls that came; NULL after the data',
    EVENT_CALLS           NUMBER(9,0)   COMMENT 'New calls about an event that came; NULL after the data',
    HANDLE_SECONDS        NUMBER(6,0)   NOT NULL COMMENT 'Handle time planned to: the queue''s average over the 8 weeks the model learned last (talk, hold and after-call work)',
    AGENTS_NEEDED         NUMBER(5,0)   NOT NULL COMMENT 'Agents the forecast needs on shift: Erlang C for 80% within 60 s, over the 85% of their shift agents are available; at least one while open',
    BASELINE_AGENTS_NEEDED NUMBER(5,0)  NOT NULL COMMENT 'Agents the baseline needs on shift, by the same rule',
    AGENTS_NEEDED_IN_HINDSIGHT NUMBER(5,0) COMMENT 'Agents the new calls that came (routine and about events) needed, by the same rule; NULL after the data',
    AGENTS_ON_SHIFT       NUMBER(5,0)   COMMENT 'Agents on shift and off their meal break at the start of the half-hour (KPI-CC-AGENTES); NULL after the data',
    AGENTS_SHORT          NUMBER(5,0)   COMMENT 'Agents the forecast needed beyond those on shift (0 when there were enough); NULL after the data',
    CALLS_ANSWERED        NUMBER(9,0)   COMMENT 'Call attempts answered (redials included, as the queue KPIs count them); NULL after the data',
    ANSWERED_WITHIN_60S   NUMBER(9,0)   COMMENT 'Of them, answered within 60 seconds',
    CALLS_ABANDONED       NUMBER(9,0)   COMMENT 'Call attempts abandoned or closed by the end-of-hours message',
    CONSTRAINT PK_FCT_CARE_FORECAST PRIMARY KEY (QUEUE_ID, INTERVAL_START) RELY
) COMMENT = 'Helpline forecasts per queue and half-hour: the test against what happened and the 14 days after the data, with the agents each needs by Erlang C and the agents on shift'
AS
WITH run AS (
    SELECT * FROM SID_ANALYTICS.SEMANTIC.CARE_FORECAST_RUN
), aht AS (
    SELECT r.FORECAST_RUN, a.QUEUE_ID, AVG(a.HANDLE_SECONDS) AS S
    FROM SID_ANALYTICS.SEMANTIC.FCT_CALL_ATTEMPT a
    JOIN run r ON a.INTERVAL_START::DATE BETWEEN DATEADD(day, -55, r.TRAIN_TO) AND r.TRAIN_TO
    WHERE a.OUTCOME = 'Atendida'
    GROUP BY 1, 2
), f AS (
    SELECT fd.FORECAST_RUN, d.QUEUE_ID, d.INTERVAL_START, d.INTERVAL_DAY, d.HALF_HOUR, d.DAY_KIND, d.IS_OPEN, d.IS_AFTER_DATA,
           d.NEW_CALLS, d.ROUTINE_CALLS, d.EVENT_CALLS, r.SERVICE_LEVEL_TARGET, r.MAX_WAIT_SECONDS, r.SHRINKAGE, ROUND(aht.S) AS AHT_S,
           IFF(d.IS_OPEN, fd.FORECAST_CALLS * COALESCE(p.SHARE, 0), 0) AS FC, IFF(d.IS_OPEN, fd.BASELINE_CALLS * COALESCE(p.SHARE, 0), 0) AS BL
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_FORECAST_DAY fd
    JOIN SID_ANALYTICS.SEMANTIC.CARE_DEMAND d ON d.QUEUE_ID = fd.QUEUE_ID AND d.INTERVAL_DAY = fd.DAY
    JOIN run r ON r.FORECAST_RUN = fd.FORECAST_RUN
    JOIN aht ON aht.FORECAST_RUN = fd.FORECAST_RUN AND aht.QUEUE_ID = d.QUEUE_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.CARE_CALL_PROFILE p ON p.FORECAST_RUN = fd.FORECAST_RUN AND p.QUEUE_ID = d.QUEUE_ID AND p.HALF_HOUR = d.HALF_HOUR
     AND p.DAY_GROUP = IFF(d.DAY_KIND IN ('Domingo', 'Feriado'), 'Domingo e feriado', d.DAY_KIND)
), n AS (
    SELECT f.*,
           IFF(f.IS_OPEN, GREATEST(1, CEIL(SID_ANALYTICS.SEMANTIC.CARE_ERLANG_AGENTS(f.FC, f.AHT_S, 1800, f.SERVICE_LEVEL_TARGET, f.MAX_WAIT_SECONDS) / (1 - f.SHRINKAGE))), 0) AS NEED,
           IFF(f.IS_OPEN, GREATEST(1, CEIL(SID_ANALYTICS.SEMANTIC.CARE_ERLANG_AGENTS(f.BL, f.AHT_S, 1800, f.SERVICE_LEVEL_TARGET, f.MAX_WAIT_SECONDS) / (1 - f.SHRINKAGE))), 0) AS BASE_NEED,
           IFF(f.IS_AFTER_DATA, NULL,
               IFF(f.IS_OPEN, GREATEST(1, CEIL(SID_ANALYTICS.SEMANTIC.CARE_ERLANG_AGENTS(f.NEW_CALLS, f.AHT_S, 1800, f.SERVICE_LEVEL_TARGET, f.MAX_WAIT_SECONDS) / (1 - f.SHRINKAGE))), 0)) AS HINDSIGHT
    FROM f
)
SELECT n.QUEUE_ID, n.INTERVAL_START, n.INTERVAL_DAY, n.HALF_HOUR, HOUR(n.INTERVAL_START), n.DAY_KIND, n.FORECAST_RUN, n.IS_OPEN,
       ROUND(n.FC, 2), ROUND(n.BL, 2), n.ROUTINE_CALLS, n.EVENT_CALLS, n.AHT_S, n.NEED, n.BASE_NEED, n.HINDSIGHT, qi.AGENTS_ON_SHIFT,
       IFF(n.IS_AFTER_DATA, NULL, GREATEST(n.NEED - COALESCE(qi.AGENTS_ON_SHIFT, 0), 0)),
       IFF(n.IS_AFTER_DATA, NULL, COALESCE(qi.CALLS_ANSWERED, 0)), IFF(n.IS_AFTER_DATA, NULL, COALESCE(qi.ANSWERED_WITHIN_60S, 0)),
       IFF(n.IS_AFTER_DATA, NULL, COALESCE(qi.CALLS_ABANDONED, 0))
FROM n
LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_QUEUE_INTERVAL qi ON qi.QUEUE_ID = n.QUEUE_ID AND qi.INTERVAL_START = n.INTERVAL_START
ORDER BY n.INTERVAL_START, n.QUEUE_ID;

-- -----------------------------------------------------------------------------
-- CARE_INCIDENT_CALL_RATE: what a storm, a fire or a blackout brings to the helpline, from every
-- such incident so far (FCT_INCIDENT): calls per 1,000 lines affected, when the affected customers
-- first got in touch, and the share a notice sent within 15 minutes would have reached first. The
-- staffing what-ifs (staffing_plan) add these calls to the forecast. A fault of its own brings
-- calls too, but SID counts them as routine faults, which the forecast already holds.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.CARE_INCIDENT_CALL_RATE (
    EVENT_KIND              VARCHAR      NOT NULL COMMENT 'Tempestade, Incêndio or Apagão',
    INCIDENTS               NUMBER(9,0)  NOT NULL COMMENT 'Incidents (service problems) of the kind',
    ACCESSES_AFFECTED       NUMBER(12,0) NOT NULL COMMENT 'Lines and accesses they affected',
    HELPLINE_CALLS          NUMBER(12,0) NOT NULL COMMENT 'Helpline calls about them',
    CALLS_PER_1000_ACCESSES NUMBER(9,1)  COMMENT 'Helpline calls per 1,000 lines affected',
    CONTACTS                NUMBER(12,0) NOT NULL COMMENT 'Contacts about them in any channel',
    SHARE_AFTER_15_MIN      NUMBER(5,4)  COMMENT 'Share of the contacts that came 15 minutes or more after the incident was raised: those a notice sent by then would have reached first',
    SHARE_FIRST_HOUR        NUMBER(5,4)  COMMENT 'Share of the affected customers who first got in touch within an hour',
    SHARE_1_TO_6_H          NUMBER(5,4)  COMMENT 'Share who first got in touch 1 to 6 hours after',
    SHARE_6_TO_24_H         NUMBER(5,4)  COMMENT 'Share who first got in touch 6 to 24 hours after',
    SHARE_AFTER_24_H        NUMBER(5,4)  COMMENT 'Share who first got in touch a day or more after',
    CONSTRAINT PK_CARE_INCIDENT_CALL_RATE PRIMARY KEY (EVENT_KIND) RELY
) COMMENT = 'What a storm, a fire or a blackout brings to the helpline: calls per 1,000 lines affected, when customers first get in touch, and the share a 15-minute notice would reach first'
AS
WITH i AS (
    SELECT PROBLEM_ID, EVENT_KIND, ACCESSES_AFFECTED, HELPLINE_CALLS, CONTACTS, CONTACTS_AFTER_15_MIN
    FROM SID_ANALYTICS.SEMANTIC.FCT_INCIDENT
    WHERE EVENT_KIND IS NOT NULL
), w AS (
    SELECT i.EVENT_KIND, COUNT(*) AS N,
           COUNT_IF(c.FIRST_CONTACT_FROM_MIN < 60) AS H1, COUNT_IF(c.FIRST_CONTACT_FROM_MIN = 60) AS H6,
           COUNT_IF(c.FIRST_CONTACT_FROM_MIN = 360) AS H24, COUNT_IF(c.FIRST_CONTACT_FROM_MIN >= 1440) AS LATER
    FROM SID_ANALYTICS.SEMANTIC.FCT_INCIDENT_CUSTOMER c JOIN i ON i.PROBLEM_ID = c.PROBLEM_ID
    WHERE c.FIRST_CONTACT_TS IS NOT NULL
    GROUP BY 1
)
SELECT i.EVENT_KIND, COUNT(*), COALESCE(SUM(i.ACCESSES_AFFECTED), 0), COALESCE(SUM(i.HELPLINE_CALLS), 0),
       ROUND(1000 * SUM(i.HELPLINE_CALLS) / NULLIF(SUM(i.ACCESSES_AFFECTED), 0), 1), COALESCE(SUM(i.CONTACTS), 0),
       ROUND(SUM(i.CONTACTS_AFTER_15_MIN) / NULLIF(SUM(i.CONTACTS), 0), 4),
       ROUND(ANY_VALUE(w.H1) / NULLIF(ANY_VALUE(w.N), 0), 4), ROUND(ANY_VALUE(w.H6) / NULLIF(ANY_VALUE(w.N), 0), 4),
       ROUND(ANY_VALUE(w.H24) / NULLIF(ANY_VALUE(w.N), 0), 4), ROUND(ANY_VALUE(w.LATER) / NULLIF(ANY_VALUE(w.N), 0), 4)
FROM i LEFT JOIN w ON w.EVENT_KIND = i.EVENT_KIND
GROUP BY 1
ORDER BY 1;

-- The planning rule reproduces the plan SnowTelco's workforce planners staffed to: Erlang C on
-- the calls they expected gives the agents they required in every open half-hour (SID_RAW.SYNTH
-- keeps their plan; its forecast is not in SID).
SELECT IFF(COUNT_IF(r.REQ <> GREATEST(1, CEIL(SID_ANALYTICS.SEMANTIC.CARE_ERLANG_AGENTS(r.EXPECTED_CALLS, q.AHT_S, 1800, p.SL_TARGET, p.MAX_WAIT_S) / (1 - p.SHRINKAGE)))) = 0,
           'ok: Erlang C matches the planners'' requirement in ' || COUNT(*) || ' half-hours',
           'CHECK FAILED: Erlang C differs from the planners'' requirement in ' || COUNT_IF(r.REQ <> GREATEST(1, CEIL(SID_ANALYTICS.SEMANTIC.CARE_ERLANG_AGENTS(r.EXPECTED_CALLS, q.AHT_S, 1800, p.SL_TARGET, p.MAX_WAIT_S) / (1 - p.SHRINKAGE)))) || ' half-hours')
FROM SID_RAW.SYNTH.W_CARE_REQ r
JOIN SID_RAW.SYNTH.W_CARE_QUEUE q ON q.CODE = r.QUEUE_CODE
CROSS JOIN SID_RAW.SYNTH.W_CARE_PARAM p
WHERE r.KIND = 'VOZ' AND r.IS_OPEN;
