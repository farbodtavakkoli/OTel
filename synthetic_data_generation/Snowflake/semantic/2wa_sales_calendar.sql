-- =============================================================================
-- Semantic layer: sales calendar forecast (SV_MARKET_PLAN)
-- How many new customers will sign up each day of the next 60 days, so the shops, the telesales and the
-- couriers can be staffed for them. A new customer's first order lands by the kind of day (a weekday, a
-- Saturday, a Sunday, a holiday, or one of the two days the shops close) times what the calendar adds:
-- the seasons (December before Christmas, Christmas Eve, the week after, back to school, August, January)
-- and the events (Black Friday with the week before it and the weekend after, a new iPhone or Galaxy S
-- with the fortnight after it). The model learns each of those from SID's own history, and the level the
-- last eight weeks of its training stood at against that base, so that growth carries into the forecast. It
-- is tested on November and December 2025 against the model trained up to October 2025 and against the usual
-- same-weekday average of the last four weeks.
--   FCT_SALES_FACTOR    one row per run and factor: the base by kind of day, each season's and each
--                       event's multiplier, and the level, with the days it was learned on. Runs: Teste (trained on
--                       October 2024 to October 2025, tested on November and December 2025) and Previsão
--                       (trained up to 13 November 2026, for the 60 days after the data).
--   FCT_SALES_DAY       one row per day from October 2024 to 60 days after the data: its kind, season and
--                       event, new customers' first orders, the test forecast, the same-weekday baseline,
--                       and the forecast.
-- The orders of the last ten days of the data are incomplete (a sign-up whose service goes live after the
-- data ends is not in it yet), so training stops ten days before the end. Launch days are the days SID's
-- stock gives an iPhone or a Galaxy S model (not the FE) its launch; Black Friday is the Friday after the
-- fourth Thursday of November.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_SALES_FACTOR: what each part of the calendar does to sign-ups, run by run.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SALES_FACTOR (
    RUN                 VARCHAR      NOT NULL COMMENT 'Teste (trained to October 2025) or Previsão (trained to ten days before the end of the data)',
    FACTOR_KIND         VARCHAR      NOT NULL COMMENT 'Base (sign-ups a day by kind of day), Época (season), Evento or Nível (the level of the last eight weeks of training)',
    FACTOR              VARCHAR      NOT NULL COMMENT 'The kind of day, season or event, e.g. Sábado, Dezembro (1 a 23), Black Friday; Últimas 8 semanas for the level',
    VALUE               NUMBER(10,4) NOT NULL COMMENT 'Base: new customers'' first orders a day; season or event: the multiplier on the base; level: the multiplier on the days after training',
    DAYS_LEARNED        NUMBER(5,0)  NOT NULL COMMENT 'Days of the training window it was learned on',
    CONSTRAINT PK_FCT_SALES_FACTOR PRIMARY KEY (RUN, FACTOR_KIND, FACTOR) RELY
) COMMENT = 'Sales calendar forecast: the base sign-ups by kind of day, what each season and event multiplies them by, and the level of the last eight weeks of training, learned from SID'
AS
WITH runs AS (
    SELECT 'Teste' AS RUN, '2024-10-01'::DATE AS T0, '2025-10-31'::DATE AS T1
    UNION ALL
    SELECT 'Previsão', '2024-10-01'::DATE, DATEADD(day, -10, MAX(SNAPSHOT_DATE)) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), first_order AS (
    SELECT o.CUSTOMER_ID, MIN(o.ORDERED_TS)::DATE AS DAY
    FROM SID_ANALYTICS.SEMANTIC.FCT_ORDER o
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = o.CUSTOMER_ID AND c.CUSTOMER_SINCE >= '2024-10-01'
    WHERE o.ORDER_TYPE = 'Adesão'
    GROUP BY 1
), n AS (
    SELECT DAY, COUNT(*) AS N FROM first_order GROUP BY 1
), launch AS (
    SELECT DISTINCT LAUNCH_DATE AS DAY FROM SID_ANALYTICS.SEMANTIC.DIM_STOCK_ITEM
    WHERE LAUNCH_DATE IS NOT NULL AND (MODEL LIKE 'Apple iPhone%' OR (MODEL LIKE 'Samsung Galaxy S%' AND MODEL NOT LIKE '% FE'))
), cal AS (
    SELECT DATEADD(day, SEQ4(), '2024-10-01'::DATE) AS DAY FROM TABLE(GENERATOR(ROWCOUNT => 900))
), bf AS (
    -- the Friday after the fourth Thursday of November
    SELECT DISTINCT DATEADD(day, 1, DATEADD(day, 21 + MOD(4 - DAYOFWEEKISO(DATE_FROM_PARTS(YEAR(DAY), 11, 1)) + 7, 7), DATE_FROM_PARTS(YEAR(DAY), 11, 1))) AS DAY
    FROM cal
), d AS (
    SELECT c.DAY,
           CASE WHEN TO_CHAR(c.DAY, 'MM-DD') IN ('12-25', '01-01') THEN 'Lojas fechadas' WHEN h.DAY IS NOT NULL THEN 'Feriado'
                WHEN DAYOFWEEKISO(c.DAY) = 7 THEN 'Domingo' WHEN DAYOFWEEKISO(c.DAY) = 6 THEN 'Sábado' ELSE 'Dia útil' END AS KIND,
           CASE WHEN TO_CHAR(c.DAY, 'MM-DD') IN ('12-25', '01-01') THEN 'Normal'
                WHEN TO_CHAR(c.DAY, 'MM-DD') BETWEEN '12-01' AND '12-23' THEN 'Dezembro (1 a 23)'
                WHEN TO_CHAR(c.DAY, 'MM-DD') = '12-24' THEN 'Véspera de Natal'
                WHEN TO_CHAR(c.DAY, 'MM-DD') BETWEEN '12-26' AND '12-31' THEN 'Natal a Ano Novo'
                WHEN TO_CHAR(c.DAY, 'MM-DD') BETWEEN '09-01' AND '09-20' THEN 'Regresso às aulas (1 a 20 de setembro)'
                WHEN MONTH(c.DAY) = 8 THEN 'Agosto' WHEN MONTH(c.DAY) = 1 THEN 'Janeiro' ELSE 'Normal' END AS SEASON,
           CASE WHEN b.DAY = c.DAY THEN 'Black Friday'
                WHEN c.DAY BETWEEN DATEADD(day, -6, b.DAY) AND DATEADD(day, -1, b.DAY) THEN 'Semana antes da Black Friday'
                WHEN c.DAY BETWEEN DATEADD(day, 1, b.DAY) AND DATEADD(day, 3, b.DAY) THEN 'Fim de semana da Black Friday'
                WHEN l.DAY = c.DAY THEN 'Lançamento de telemóvel'
                WHEN l2.DAY IS NOT NULL THEN 'Quinzena do lançamento' ELSE 'Nenhum' END AS EVENT,
           n.N
    FROM cal c
    LEFT JOIN SID_ANALYTICS.SEMANTIC.REF_PUBLIC_HOLIDAY h ON h.DAY = c.DAY
    LEFT JOIN bf b ON YEAR(b.DAY) = YEAR(c.DAY)
    LEFT JOIN launch l ON l.DAY = c.DAY
    LEFT JOIN (SELECT DISTINCT c2.DAY FROM cal c2 JOIN launch l ON c2.DAY BETWEEN DATEADD(day, 1, l.DAY) AND DATEADD(day, 13, l.DAY)) l2 ON l2.DAY = c.DAY
    LEFT JOIN n ON n.DAY = c.DAY
), t AS (
    SELECT r.RUN, d.* FROM runs r JOIN d ON d.DAY BETWEEN r.T0 AND r.T1
), base AS (
    SELECT RUN, KIND, AVG(N) AS V, COUNT(*) AS DAYS FROM t WHERE EVENT = 'Nenhum' AND SEASON = 'Normal' GROUP BY 1, 2
), season AS (
    SELECT t.RUN, t.SEASON, SUM(t.N) / NULLIF(SUM(b.V), 0) AS V, COUNT(*) AS DAYS
    FROM t JOIN base b ON b.RUN = t.RUN AND b.KIND = t.KIND
    WHERE t.EVENT = 'Nenhum' AND t.SEASON <> 'Normal'
    GROUP BY 1, 2
), event AS (
    SELECT t.RUN, t.EVENT, SUM(t.N) / NULLIF(SUM(b.V * COALESCE(s.V, 1)), 0) AS V, COUNT(*) AS DAYS
    FROM t JOIN base b ON b.RUN = t.RUN AND b.KIND = t.KIND
    LEFT JOIN season s ON s.RUN = t.RUN AND s.SEASON = t.SEASON
    WHERE t.EVENT <> 'Nenhum'
    GROUP BY 1, 2
), lvl AS (
    -- where sign-ups stood at the end of the training: its last eight weeks of ordinary days against the base
    SELECT t.RUN, SUM(t.N) / NULLIF(SUM(b.V), 0) AS V, COUNT(*) AS DAYS
    FROM t JOIN base b ON b.RUN = t.RUN AND b.KIND = t.KIND
    JOIN runs r ON r.RUN = t.RUN
    WHERE t.EVENT = 'Nenhum' AND t.SEASON = 'Normal' AND t.DAY > DATEADD(day, -56, r.T1)
    GROUP BY 1
)
SELECT RUN, 'Base', KIND, ROUND(V, 4), DAYS FROM base
UNION ALL SELECT RUN, 'Época', SEASON, ROUND(V, 4), DAYS FROM season
UNION ALL SELECT RUN, 'Evento', EVENT, ROUND(V, 4), DAYS FROM event
UNION ALL SELECT RUN, 'Nível', 'Últimas 8 semanas', ROUND(V, 4), DAYS FROM lvl;

-- -----------------------------------------------------------------------------
-- FCT_SALES_DAY: one row per day, with its sign-ups, the test forecast, the baseline and the forecast.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SALES_DAY (
    DAY                 DATE         NOT NULL COMMENT 'Day',
    MONTH_START         DATE         NOT NULL COMMENT 'Its month',
    KIND_OF_DAY         VARCHAR      NOT NULL COMMENT 'Dia útil, Sábado, Domingo, Feriado or Lojas fechadas (25 December, 1 January)',
    SEASON              VARCHAR      NOT NULL COMMENT 'Normal, Dezembro (1 a 23), Véspera de Natal, Natal a Ano Novo, Regresso às aulas (1 a 20 de setembro), Agosto or Janeiro',
    EVENT               VARCHAR      NOT NULL COMMENT 'Nenhum, Black Friday, Semana antes da Black Friday, Fim de semana da Black Friday, Lançamento de telemóvel or Quinzena do lançamento',
    PART                VARCHAR      NOT NULL COMMENT 'Histórico (data used to learn), Teste (November and December 2025, forecast by the test run), Dados incompletos (the last ten days of the data) or Previsão (after the data)',
    FIRST_ORDERS        NUMBER(9,0)  COMMENT 'New customers'' first orders that day; NULL after the data',
    TEST_FORECAST       NUMBER(10,1) COMMENT 'The test run''s forecast, for November and December 2025',
    BASELINE            NUMBER(10,1) COMMENT 'The same weekday''s average over the four weeks before, the usual rule, for November and December 2025',
    FORECAST            NUMBER(10,1) COMMENT 'The forecast run''s forecast, for the 60 days after the data and for the days of its training',
    CONSTRAINT PK_FCT_SALES_DAY PRIMARY KEY (DAY) RELY
) COMMENT = 'Sales calendar forecast: each day''s kind, season and event, the new customers'' first orders, and the forecasts'
AS
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), first_order AS (
    SELECT o.CUSTOMER_ID, MIN(o.ORDERED_TS)::DATE AS DAY
    FROM SID_ANALYTICS.SEMANTIC.FCT_ORDER o
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = o.CUSTOMER_ID AND c.CUSTOMER_SINCE >= '2024-10-01'
    WHERE o.ORDER_TYPE = 'Adesão'
    GROUP BY 1
), n AS (
    SELECT DAY, COUNT(*) AS N FROM first_order GROUP BY 1
), launch AS (
    SELECT DISTINCT LAUNCH_DATE AS DAY FROM SID_ANALYTICS.SEMANTIC.DIM_STOCK_ITEM
    WHERE LAUNCH_DATE IS NOT NULL AND (MODEL LIKE 'Apple iPhone%' OR (MODEL LIKE 'Samsung Galaxy S%' AND MODEL NOT LIKE '% FE'))
), days AS (
    SELECT DATEADD(day, SEQ4(), '2024-10-01'::DATE) AS DAY FROM TABLE(GENERATOR(ROWCOUNT => 900))
), bf AS (
    SELECT DISTINCT DATEADD(day, 1, DATEADD(day, 21 + MOD(4 - DAYOFWEEKISO(DATE_FROM_PARTS(YEAR(DAY), 11, 1)) + 7, 7), DATE_FROM_PARTS(YEAR(DAY), 11, 1))) AS DAY
    FROM days
), d AS (
    SELECT c.DAY,
           CASE WHEN TO_CHAR(c.DAY, 'MM-DD') IN ('12-25', '01-01') THEN 'Lojas fechadas' WHEN h.DAY IS NOT NULL THEN 'Feriado'
                WHEN DAYOFWEEKISO(c.DAY) = 7 THEN 'Domingo' WHEN DAYOFWEEKISO(c.DAY) = 6 THEN 'Sábado' ELSE 'Dia útil' END AS KIND,
           CASE WHEN TO_CHAR(c.DAY, 'MM-DD') IN ('12-25', '01-01') THEN 'Normal'
                WHEN TO_CHAR(c.DAY, 'MM-DD') BETWEEN '12-01' AND '12-23' THEN 'Dezembro (1 a 23)'
                WHEN TO_CHAR(c.DAY, 'MM-DD') = '12-24' THEN 'Véspera de Natal'
                WHEN TO_CHAR(c.DAY, 'MM-DD') BETWEEN '12-26' AND '12-31' THEN 'Natal a Ano Novo'
                WHEN TO_CHAR(c.DAY, 'MM-DD') BETWEEN '09-01' AND '09-20' THEN 'Regresso às aulas (1 a 20 de setembro)'
                WHEN MONTH(c.DAY) = 8 THEN 'Agosto' WHEN MONTH(c.DAY) = 1 THEN 'Janeiro' ELSE 'Normal' END AS SEASON,
           CASE WHEN b.DAY = c.DAY THEN 'Black Friday'
                WHEN c.DAY BETWEEN DATEADD(day, -6, b.DAY) AND DATEADD(day, -1, b.DAY) THEN 'Semana antes da Black Friday'
                WHEN c.DAY BETWEEN DATEADD(day, 1, b.DAY) AND DATEADD(day, 3, b.DAY) THEN 'Fim de semana da Black Friday'
                WHEN l.DAY = c.DAY THEN 'Lançamento de telemóvel'
                WHEN l2.DAY IS NOT NULL THEN 'Quinzena do lançamento' ELSE 'Nenhum' END AS EVENT
    FROM days c
    LEFT JOIN SID_ANALYTICS.SEMANTIC.REF_PUBLIC_HOLIDAY h ON h.DAY = c.DAY
    LEFT JOIN bf b ON YEAR(b.DAY) = YEAR(c.DAY)
    LEFT JOIN launch l ON l.DAY = c.DAY
    LEFT JOIN (SELECT DISTINCT c2.DAY FROM days c2 JOIN launch l ON c2.DAY BETWEEN DATEADD(day, 1, l.DAY) AND DATEADD(day, 13, l.DAY)) l2 ON l2.DAY = c.DAY
    CROSS JOIN cal
    WHERE c.DAY <= DATEADD(day, 60, cal.DATA_END)
), f AS (
    -- a run's level carries into the days after its training (Teste: from November 2025; Previsão: the
    -- last ten days of the data and after), not into the days it was learned on
    SELECT d.DAY, d.KIND, d.SEASON, d.EVENT, r.RUN,
           b.VALUE * COALESCE(s.VALUE, 1) * COALESCE(e.VALUE, 1) * IFF(d.DAY > r.T1, COALESCE(lv.VALUE, 1), 1) AS F
    FROM d
    CROSS JOIN (SELECT 'Teste' AS RUN, '2025-10-31'::DATE AS T1 UNION ALL SELECT 'Previsão', DATEADD(day, -10, DATA_END) FROM cal) r
    JOIN SID_ANALYTICS.SEMANTIC.FCT_SALES_FACTOR b ON b.RUN = r.RUN AND b.FACTOR_KIND = 'Base' AND b.FACTOR = d.KIND
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_SALES_FACTOR s ON s.RUN = r.RUN AND s.FACTOR_KIND = 'Época' AND s.FACTOR = d.SEASON
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_SALES_FACTOR e ON e.RUN = r.RUN AND e.FACTOR_KIND = 'Evento' AND e.FACTOR = d.EVENT
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_SALES_FACTOR lv ON lv.RUN = r.RUN AND lv.FACTOR_KIND = 'Nível'
)
SELECT d.DAY, DATE_TRUNC(month, d.DAY), d.KIND, d.SEASON, d.EVENT,
       CASE WHEN d.DAY > cal.DATA_END THEN 'Previsão' WHEN d.DAY > DATEADD(day, -10, cal.DATA_END) THEN 'Dados incompletos'
            WHEN d.DAY BETWEEN '2025-11-01' AND '2025-12-31' THEN 'Teste' ELSE 'Histórico' END,
       IFF(d.DAY <= cal.DATA_END, COALESCE(n.N, 0), NULL),
       IFF(d.DAY BETWEEN '2025-11-01' AND '2025-12-31', ROUND(ft.F, 1), NULL),
       IFF(d.DAY BETWEEN '2025-11-01' AND '2025-12-31', ROUND((COALESCE(w1.N, 0) + COALESCE(w2.N, 0) + COALESCE(w3.N, 0) + COALESCE(w4.N, 0)) / 4, 1), NULL),
       ROUND(fp.F, 1)
FROM d CROSS JOIN cal
LEFT JOIN n ON n.DAY = d.DAY
LEFT JOIN n w1 ON w1.DAY = DATEADD(day, -7, d.DAY)
LEFT JOIN n w2 ON w2.DAY = DATEADD(day, -14, d.DAY)
LEFT JOIN n w3 ON w3.DAY = DATEADD(day, -21, d.DAY)
LEFT JOIN n w4 ON w4.DAY = DATEADD(day, -28, d.DAY)
LEFT JOIN f ft ON ft.DAY = d.DAY AND ft.RUN = 'Teste'
LEFT JOIN f fp ON fp.DAY = d.DAY AND fp.RUN = 'Previsão';
