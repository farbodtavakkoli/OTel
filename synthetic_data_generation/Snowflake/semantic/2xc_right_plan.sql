-- =============================================================================
-- Semantic layer: the right plan for repeat data-pack buyers (SV_PRICING)
-- A line on a capped plan that runs out of data buys extra packs of 5 GB (Pacote de dados adicional). Some
-- buy them most months. Should we offer those lines the next plan up? On it they stop buying packs and pay
-- the step instead: more for most, less for some. Telling a customer of a cheaper way to pay is not free
-- either: in a published field experiment, customers encouraged to switch to a cost-minimising plan left
-- more often than those left alone (RIGHT_PLAN_INFO).
--   RIGHT_PLAN_INFO          the assumptions, one per row: the year read, the pack, how SID shows which line
--                            bought it, the share that said yes to our upsell campaigns on each channel, and
--                            the published experiment.
--   FCT_PACK_CUSTOMER_MONTH  each customer and month with packs on the bill: how many and what they cost.
--   FCT_PACK_LINE_MONTH      each line and month with packs. From September 2026 SID rates each pack on its
--                            line (Tarifado); before, the bill carries the account's packs. Then a capped line
--                            whose data went further past its allowance than a line without a pack ever goes
--                            gets one pack per 5 GB past it (Consumo), and any packs left over go to the line
--                            furthest past (Atribuído).
--   FCT_PACK_LINE            each line with packs in the year: its plan at the end of it, its pack months and
--                            spend, the next plan up (the right-size step of the next best action, 29_nba.sql)
--                            and what the line would pay more or less over a year on it.
--   FCT_RIGHT_PLAN           by step and channel, for the lines that bought packs in three months or more and
--                            that a campaign can reach: the revenue change if they all moved, at the share
--                            that said yes on that channel (and with those who save saying yes first), and
--                            the extra churn among those contacted that would cancel the gain, beside the
--                            published one.
-- The take-up is the share of upsell contacts that said yes (FCT_CAMPAIGN_CONTACT.IS_RESPONDED), not orders.
-- The check grades each line's packs against the packs the data was built with (SID_RAW.SYNTH.W_USAGE_MONTH)
-- and the take-up against the response chance it was drawn with; nothing here reads them.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- RIGHT_PLAN_INFO: the assumptions of the right plan, one per row: the year, the pack, how SID shows
-- which line bought it, the take-up and the published experiment.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.RIGHT_PLAN_INFO (
    ASSUMPTION_ORDER NUMBER(2,0)  NOT NULL COMMENT 'Order to show them in',
    ASSUMPTION_CODE  VARCHAR      NOT NULL COMMENT 'Code, e.g. TAKE_UP_SMS',
    ASSUMPTION       VARCHAR      NOT NULL COMMENT 'What is assumed',
    VALUE            NUMBER(14,6) COMMENT 'Its value; NULL for a rule with no number',
    UNIT             VARCHAR      COMMENT 'Unit of the value',
    SOURCE           VARCHAR      NOT NULL COMMENT 'Where the value comes from (SID, or the study cited), or the choice it is',
    IS_ESTIMATE      BOOLEAN      NOT NULL COMMENT 'TRUE for a choice of this analysis or a value from outside SID, FALSE for a value measured in SID',
    CONSTRAINT PK_RIGHT_PLAN_INFO PRIMARY KEY (ASSUMPTION_CODE) RELY
) COMMENT = 'The right plan for repeat pack buyers: its assumptions, one a row: the year read, the pack, how SID shows which line bought it, the measured take-up by channel, and the published experiment on plan recommendations'
AS
WITH cal AS (
    SELECT MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_COMPLETE FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), pack AS (
    SELECT CHARGE_KIND_CODE AS CODE, ANY_VALUE(CHARGE_KIND) AS NAME, MEDIAN(AMOUNT_EUR) AS PRICE, MIN(USAGE_MONTH) AS RATED_FROM,
           TRY_TO_NUMBER(REGEXP_SUBSTR(ANY_VALUE(CHARGE_KIND), '([0-9]+) ?GB', 1, 1, 'e', 1)) AS GB
    FROM SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE WHERE CHARGE_KIND_CODE = 'UP-PACOTE-5GB' GROUP BY 1
), rated AS (
    SELECT r.USAGE_MONTH, r.ACCESS_ID, COUNT(*) AS PACKS
    FROM SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE r JOIN pack ON pack.CODE = r.CHARGE_KIND_CODE CROSS JOIN cal
    WHERE r.USAGE_MONTH <= cal.LAST_COMPLETE
    GROUP BY 1, 2
), rule AS (
    -- the capped postpaid lines of the complete months SID rates packs in, full months only
    SELECT MAX(IFF(r.ACCESS_ID IS NULL, u.DATA_MB - k.DATA_ALLOWANCE_GB * 1024, NULL)) AS SLOW_MARGIN_MB, MAX(r.PACKS) AS MAX_PACKS
    FROM SID_ANALYTICS.SEMANTIC.FCT_LINE_USAGE_MONTH u
    JOIN SID_ANALYTICS.SEMANTIC.DIM_COMPONENT k ON k.COMPONENT_ID = u.COMPONENT_ID
    CROSS JOIN pack CROSS JOIN cal
    LEFT JOIN rated r ON r.ACCESS_ID = u.ACCESS_ID AND r.USAGE_MONTH = u.MONTH_START
    WHERE u.MONTH_START BETWEEN pack.RATED_FROM AND cal.LAST_COMPLETE AND u.IS_FULL_MONTH
      AND k.ACCESS_TYPE_CODE = 'MOBILE' AND NOT k.IS_PREPAID AND NOT k.IS_M2M AND NOT k.IS_UNLIMITED_DATA AND k.DATA_ALLOWANCE_GB > 0
), up AS (
    SELECT COUNT(*) AS CONTACTS,
           COUNT_IF(CHANNEL = 'E-mail' AND IS_RESPONDED)::FLOAT / NULLIF(COUNT_IF(CHANNEL = 'E-mail'), 0) AS EMAIL,
           COUNT_IF(CHANNEL = 'SMS' AND IS_RESPONDED)::FLOAT / NULLIF(COUNT_IF(CHANNEL = 'SMS'), 0) AS SMS,
           COUNT_IF(CHANNEL = 'Telemarketing' AND IS_RESPONDED)::FLOAT / NULLIF(COUNT_IF(CHANNEL = 'Telemarketing'), 0) AS PHONE
    FROM SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_CONTACT WHERE CAMPAIGN_TYPE = 'Upsell'
)
SELECT 1, 'YEAR_READ', 'Ano lido: os 12 meses completos até ao último', 12, 'meses',
       'De ' || TO_VARCHAR(DATEADD(month, -11, cal.LAST_COMPLETE), 'YYYY-MM') || ' a ' || TO_VARCHAR(cal.LAST_COMPLETE, 'YYYY-MM'), FALSE
FROM cal
UNION ALL
SELECT 2, 'REPEAT_MIN_MONTHS', 'Meses com pacotes no ano que fazem de uma linha uma compradora repetida', 3, 'meses', 'Escolha desta análise', TRUE
UNION ALL
SELECT 3, 'PACK_GB', 'Tamanho do pacote: ' || pack.NAME || ' (' || pack.CODE || ')', pack.GB, 'GB', 'O nome do pacote, como o SID o tarifa (FCT_RATED_USAGE)', FALSE
FROM pack
UNION ALL
SELECT 4, 'PACK_PRICE', 'Preço do pacote, sem IVA', ROUND(pack.PRICE, 2), 'EUR', 'Mediana do valor tarifado (FCT_RATED_USAGE)', FALSE
FROM pack
UNION ALL
SELECT 5, 'RATED_FROM', 'O SID tarifa cada pacote na linha que o comprou desde ' || TO_VARCHAR(pack.RATED_FROM, 'YYYY-MM')
         || '; antes, a fatura reparte os pacotes da conta pelas suas linhas, e a linha lê-se pelos dados acima do plafond', NULL, NULL,
       'FCT_RATED_USAGE e as linhas Repartida de FCT_BILL_LINE', FALSE
FROM pack
UNION ALL
SELECT 6, 'SLOW_MARGIN_MB', 'Dados acima do plafond que nenhuma linha sem pacote ultrapassou num mês completo: para lá deles, a linha comprou pacotes',
       ROUND(rule.SLOW_MARGIN_MB, 1), 'MB', 'Linhas pós-pagas com plafond nos meses completos desde ' || TO_VARCHAR(pack.RATED_FROM, 'YYYY-MM') || ' (FCT_LINE_USAGE_MONTH)', FALSE
FROM rule CROSS JOIN pack
UNION ALL
SELECT 7, 'MAX_PACKS_MONTH', 'Máximo de pacotes que uma linha comprou num mês', rule.MAX_PACKS, 'pacotes',
       'FCT_RATED_USAGE, desde ' || TO_VARCHAR(pack.RATED_FROM, 'YYYY-MM'), FALSE
FROM rule CROSS JOIN pack
UNION ALL
SELECT 8, 'UPSELL_CONTACTS', 'Contactos das nossas campanhas de upsell', up.CONTACTS, 'contactos', 'FCT_CAMPAIGN_CONTACT (Upsell)', FALSE
FROM up
UNION ALL
SELECT 8 + c.N, 'TAKE_UP_' || c.CODE, 'Parte dos contactos de upsell por ' || c.CHANNEL || ' que disseram sim: uma resposta, não uma encomenda',
       ROUND(DECODE(c.N, 1, up.EMAIL, 2, up.SMS, up.PHONE), 5), 'parte (decimal)', 'FCT_CAMPAIGN_CONTACT.IS_RESPONDED (Upsell)', FALSE
FROM up CROSS JOIN (SELECT 1 AS N, 'EMAIL' AS CODE, 'e-mail' AS CHANNEL UNION ALL SELECT 2, 'SMS', 'SMS' UNION ALL SELECT 3, 'TELEMARKETING', 'telemarketing') c
UNION ALL
SELECT 12, 'STUDY_CONTROL_CHURN', 'Saídas em três meses no grupo de controlo do estudo publicado', 0.06, 'parte (decimal)',
       'Ascarza, E., Iyengar, R. and Schleicher, M. (2016), The Perils of Proactive Churn Prevention Using Plan Recommendations: Evidence from a '
         || 'Field Experiment, Journal of Marketing Research 53(1), 46-60, DOI 10.1509/jmr.13.0483: from the published abstract, measured on another firm''s customers', TRUE
UNION ALL
SELECT 13, 'STUDY_TREATED_CHURN', 'Saídas nesses três meses entre os clientes incentivados a mudar para o plano de custo mínimo', 0.10, 'parte (decimal)',
       'Ascarza, E., Iyengar, R. and Schleicher, M. (2016), The Perils of Proactive Churn Prevention Using Plan Recommendations: Evidence from a '
         || 'Field Experiment, Journal of Marketing Research 53(1), 46-60, DOI 10.1509/jmr.13.0483: from the published abstract, measured on another firm''s customers', TRUE
UNION ALL
SELECT 14, 'STUDY_EXTRA_CHURN', 'Saídas a mais nos três meses depois de uma recomendação de plano: uma estimativa para os nossos clientes', 0.04, 'parte (decimal)',
       'Ascarza, E., Iyengar, R. and Schleicher, M. (2016), The Perils of Proactive Churn Prevention Using Plan Recommendations: Evidence from a '
         || 'Field Experiment, Journal of Marketing Research 53(1), 46-60, DOI 10.1509/jmr.13.0483: from the published abstract, measured on another firm''s customers', TRUE;

-- -----------------------------------------------------------------------------
-- FCT_PACK_CUSTOMER_MONTH: each customer and month, the packs on the bill.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_PACK_CUSTOMER_MONTH (
    MONTH_START         DATE         NOT NULL COMMENT 'Month the packs were bought (the bill''s usage month)',
    CUSTOMER_ID         NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    SEGMENT_CODE        VARCHAR      NOT NULL COMMENT 'Segment code, e.g. RES_BUNDLE, SME',
    PACKS               NUMBER(5,0)  NOT NULL COMMENT 'Packs billed: their amount at the pack''s price',
    PACK_EUR            NUMBER(10,2) NOT NULL COMMENT 'What they cost, EUR before VAT',
    IS_RATED_ON_LINE    BOOLEAN      NOT NULL COMMENT 'A month SID rates each pack on its line',
    CONSTRAINT PK_FCT_PACK_CUSTOMER_MONTH PRIMARY KEY (CUSTOMER_ID, MONTH_START) RELY
) COMMENT = 'The right plan: each customer and month with data packs on the bill, how many and what they cost'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_COMPLETE FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), b AS (
    -- a pack billed for the account is spread over its subscriptions (Repartida): the shares add up to the pack
    SELECT b.USAGE_MONTH AS MONTH_START, b.CUSTOMER_ID, SUM(b.AMOUNT_EUR) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE b CROSS JOIN cal
    WHERE b.BILL_MONTH BETWEEN cal.FIRST_MONTH AND cal.LAST_COMPLETE AND b.LINE_TYPE_CODE = 'RS-DADOS'
      AND b.DESCRIPTION LIKE 'Pacote de dados adicional%' AND NOT b.IS_CREDIT_NOTE
    GROUP BY 1, 2
)
SELECT b.MONTH_START, b.CUSTOMER_ID, c.SEGMENT_CODE, ROUND(b.EUR / i.PACK_PRICE_EUR), ROUND(b.EUR, 2), b.MONTH_START >= i.RATED_FROM_MONTH
FROM b
CROSS JOIN (
    -- the year read (the 12 complete months to the latest), the month SID began rating packs on their lines, and RIGHT_PLAN_INFO's values
    SELECT DATEADD(month, -11, c.LAST_COMPLETE) AS WINDOW_FROM, c.LAST_COMPLETE AS WINDOW_TO, c.FIRST_MONTH, 'UP-PACOTE-5GB' AS PACK_CODE, r.RATED_FROM_MONTH,
           MAX(IFF(a.ASSUMPTION_CODE = 'REPEAT_MIN_MONTHS', a.VALUE, NULL))::NUMBER(2,0) AS REPEAT_MIN_MONTHS,
           MAX(IFF(a.ASSUMPTION_CODE = 'PACK_GB', a.VALUE, NULL))::NUMBER(4,0) AS PACK_GB,
           MAX(IFF(a.ASSUMPTION_CODE = 'PACK_PRICE', a.VALUE, NULL))::NUMBER(6,2) AS PACK_PRICE_EUR,
           MAX(IFF(a.ASSUMPTION_CODE = 'SLOW_MARGIN_MB', a.VALUE, NULL))::NUMBER(8,1) AS SLOW_MARGIN_MB,
           MAX(IFF(a.ASSUMPTION_CODE = 'MAX_PACKS_MONTH', a.VALUE, NULL))::NUMBER(3,0) AS MAX_PACKS_MONTH,
           MAX(IFF(a.ASSUMPTION_CODE = 'TAKE_UP_EMAIL', a.VALUE, NULL))::NUMBER(7,5) AS TAKE_UP_EMAIL,
           MAX(IFF(a.ASSUMPTION_CODE = 'TAKE_UP_SMS', a.VALUE, NULL))::NUMBER(7,5) AS TAKE_UP_SMS,
           MAX(IFF(a.ASSUMPTION_CODE = 'TAKE_UP_TELEMARKETING', a.VALUE, NULL))::NUMBER(7,5) AS TAKE_UP_TELEMARKETING,
           MAX(IFF(a.ASSUMPTION_CODE = 'STUDY_EXTRA_CHURN', a.VALUE, NULL))::NUMBER(5,3) AS STUDY_EXTRA_CHURN
    FROM SID_ANALYTICS.SEMANTIC.RIGHT_PLAN_INFO a
    CROSS JOIN (SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_COMPLETE FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH) c
    CROSS JOIN (SELECT MIN(USAGE_MONTH) AS RATED_FROM_MONTH FROM SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE WHERE CHARGE_KIND_CODE = 'UP-PACOTE-5GB') r
    GROUP BY c.LAST_COMPLETE, c.FIRST_MONTH, r.RATED_FROM_MONTH
) i
JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = b.CUSTOMER_ID
WHERE b.EUR > 0;

-- -----------------------------------------------------------------------------
-- FCT_PACK_LINE_MONTH: each line and month with packs.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_PACK_LINE_MONTH (
    MONTH_START         DATE         NOT NULL COMMENT 'Month',
    ACCESS_ID           NUMBER(38,0) NOT NULL COMMENT 'Mobile line (access)',
    CUSTOMER_ID         NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    OFFERING_ID         NUMBER(38,0) COMMENT 'The line''s plan that month (DIM_OFFERING)',
    OFFERING_CODE       VARCHAR      COMMENT 'Its code, e.g. SC_MOV10',
    IS_ADDITIONAL_CARD  BOOLEAN      COMMENT 'An additional card of a bundle, not its main line',
    DATA_ALLOWANCE_GB   NUMBER(6,0)  COMMENT 'The line''s data allowance, GB',
    DATA_GB             NUMBER(10,3) COMMENT 'Data it used, GB',
    PACKS               NUMBER(5,0)  NOT NULL COMMENT 'Packs it bought',
    PACKS_LEFT_OVER     NUMBER(5,0)  NOT NULL COMMENT 'Of them, the account''s packs left over once each line had those its data shows, given to this line as the furthest past its allowance',
    PACK_EUR            NUMBER(10,2) NOT NULL COMMENT 'What they cost, EUR before VAT',
    PACK_SOURCE         VARCHAR      NOT NULL COMMENT 'Tarifado (SID rates the pack on the line), Consumo (its data shows them) or Atribuído (it got packs left over)',
    CONSTRAINT PK_FCT_PACK_LINE_MONTH PRIMARY KEY (ACCESS_ID, MONTH_START) RELY
) COMMENT = 'The right plan: each mobile line and month with data packs, how many, and how SID shows the line bought them'
AS
WITH i AS (
    -- the year read (the 12 complete months to the latest), the month SID began rating packs on their lines, and RIGHT_PLAN_INFO's values
    SELECT DATEADD(month, -11, c.LAST_COMPLETE) AS WINDOW_FROM, c.LAST_COMPLETE AS WINDOW_TO, c.FIRST_MONTH, 'UP-PACOTE-5GB' AS PACK_CODE, r.RATED_FROM_MONTH,
           MAX(IFF(a.ASSUMPTION_CODE = 'REPEAT_MIN_MONTHS', a.VALUE, NULL))::NUMBER(2,0) AS REPEAT_MIN_MONTHS,
           MAX(IFF(a.ASSUMPTION_CODE = 'PACK_GB', a.VALUE, NULL))::NUMBER(4,0) AS PACK_GB,
           MAX(IFF(a.ASSUMPTION_CODE = 'PACK_PRICE', a.VALUE, NULL))::NUMBER(6,2) AS PACK_PRICE_EUR,
           MAX(IFF(a.ASSUMPTION_CODE = 'SLOW_MARGIN_MB', a.VALUE, NULL))::NUMBER(8,1) AS SLOW_MARGIN_MB,
           MAX(IFF(a.ASSUMPTION_CODE = 'MAX_PACKS_MONTH', a.VALUE, NULL))::NUMBER(3,0) AS MAX_PACKS_MONTH,
           MAX(IFF(a.ASSUMPTION_CODE = 'TAKE_UP_EMAIL', a.VALUE, NULL))::NUMBER(7,5) AS TAKE_UP_EMAIL,
           MAX(IFF(a.ASSUMPTION_CODE = 'TAKE_UP_SMS', a.VALUE, NULL))::NUMBER(7,5) AS TAKE_UP_SMS,
           MAX(IFF(a.ASSUMPTION_CODE = 'TAKE_UP_TELEMARKETING', a.VALUE, NULL))::NUMBER(7,5) AS TAKE_UP_TELEMARKETING,
           MAX(IFF(a.ASSUMPTION_CODE = 'STUDY_EXTRA_CHURN', a.VALUE, NULL))::NUMBER(5,3) AS STUDY_EXTRA_CHURN
    FROM SID_ANALYTICS.SEMANTIC.RIGHT_PLAN_INFO a
    CROSS JOIN (SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_COMPLETE FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH) c
    CROSS JOIN (SELECT MIN(USAGE_MONTH) AS RATED_FROM_MONTH FROM SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE WHERE CHARGE_KIND_CODE = 'UP-PACOTE-5GB') r
    GROUP BY c.LAST_COMPLETE, c.FIRST_MONTH, r.RATED_FROM_MONTH
), cap AS (
    -- the capped postpaid mobile lines of the customers with packs, with their data past the allowance
    SELECT u.MONTH_START, u.ACCESS_ID, u.CUSTOMER_ID, u.IS_FULL_MONTH, u.DATA_MB, k.DATA_ALLOWANCE_GB, u.DATA_MB - k.DATA_ALLOWANCE_GB * 1024 AS OVER_MB,
           p.PACKS AS BILLED, p.IS_RATED_ON_LINE
    FROM SID_ANALYTICS.SEMANTIC.FCT_LINE_USAGE_MONTH u
    JOIN SID_ANALYTICS.SEMANTIC.FCT_PACK_CUSTOMER_MONTH p ON p.CUSTOMER_ID = u.CUSTOMER_ID AND p.MONTH_START = u.MONTH_START
    JOIN SID_ANALYTICS.SEMANTIC.DIM_COMPONENT k ON k.COMPONENT_ID = u.COMPONENT_ID
    CROSS JOIN i
    WHERE u.MONTH_START BETWEEN i.FIRST_MONTH AND i.WINDOW_TO
      AND k.ACCESS_TYPE_CODE = 'MOBILE' AND NOT k.IS_PREPAID AND NOT k.IS_M2M AND NOT k.IS_UNLIMITED_DATA AND k.DATA_ALLOWANCE_GB > 0
), implied AS (
    -- before SID rates packs on the line: one pack per pack size past the allowance, for a full month past the slow-down margin
    SELECT cap.*,
           IFF(cap.IS_FULL_MONTH AND cap.OVER_MB > i.SLOW_MARGIN_MB, LEAST(i.MAX_PACKS_MONTH, CEIL(cap.OVER_MB / (i.PACK_GB * 1024))), 0) AS IMPLIED
    FROM cap CROSS JOIN i
    WHERE NOT cap.IS_RATED_ON_LINE
), ranked AS (
    SELECT implied.*,
           SUM(IMPLIED) OVER (PARTITION BY CUSTOMER_ID, MONTH_START) AS IMPLIED_SUM,
           SUM(IMPLIED) OVER (PARTITION BY CUSTOMER_ID, MONTH_START ORDER BY OVER_MB DESC, ACCESS_ID ROWS UNBOUNDED PRECEDING) AS CUM,
           ROW_NUMBER() OVER (PARTITION BY CUSTOMER_ID, MONTH_START ORDER BY OVER_MB DESC, ACCESS_ID) AS RNK
    FROM implied
), placed AS (
    -- the lines take the packs their data shows, furthest past first, up to the packs billed; any left go to the line furthest past
    SELECT MONTH_START, ACCESS_ID, CUSTOMER_ID, DATA_MB, DATA_ALLOWANCE_GB,
           GREATEST(0, LEAST(IMPLIED, BILLED - (CUM - IMPLIED))) AS FROM_DATA,
           IFF(RNK = 1, GREATEST(0, BILLED - IMPLIED_SUM), 0) AS LEFT_OVER
    FROM ranked
), rated AS (
    SELECT r.USAGE_MONTH AS MONTH_START, r.ACCESS_ID, ANY_VALUE(r.CUSTOMER_ID) AS CUSTOMER_ID, COUNT(*) AS PACKS, SUM(r.AMOUNT_EUR) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE r CROSS JOIN i
    WHERE r.CHARGE_KIND_CODE = i.PACK_CODE AND r.USAGE_MONTH BETWEEN i.RATED_FROM_MONTH AND i.WINDOW_TO
    GROUP BY 1, 2
), lm AS (
    SELECT p.MONTH_START, p.ACCESS_ID, p.CUSTOMER_ID, p.DATA_MB, p.DATA_ALLOWANCE_GB, p.FROM_DATA + p.LEFT_OVER AS PACKS, p.LEFT_OVER,
           (p.FROM_DATA + p.LEFT_OVER) * i.PACK_PRICE_EUR AS EUR, IFF(p.LEFT_OVER > 0, 'Atribuído', 'Consumo') AS SOURCE
    FROM placed p CROSS JOIN i
    WHERE p.FROM_DATA + p.LEFT_OVER > 0
    UNION ALL
    SELECT r.MONTH_START, r.ACCESS_ID, r.CUSTOMER_ID, c.DATA_MB, c.DATA_ALLOWANCE_GB, r.PACKS, 0, r.EUR, 'Tarifado'
    FROM rated r LEFT JOIN cap c ON c.ACCESS_ID = r.ACCESS_ID AND c.MONTH_START = r.MONTH_START
)
SELECT lm.MONTH_START, lm.ACCESS_ID, lm.CUSTOMER_ID, a.OFFERING_ID, o.OFFERING_CODE, a.IS_ADDITIONAL_CARD, lm.DATA_ALLOWANCE_GB,
       ROUND(lm.DATA_MB / 1024, 3), lm.PACKS, lm.LEFT_OVER, ROUND(lm.EUR, 2), lm.SOURCE
FROM lm
LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_ACCESS_MONTH a ON a.ACCESS_ID = lm.ACCESS_ID AND a.MONTH_START = lm.MONTH_START
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING o ON o.OFFERING_ID = a.OFFERING_ID;

-- -----------------------------------------------------------------------------
-- FCT_PACK_LINE: each line with packs in the year, and the next plan up.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_PACK_LINE (
    ACCESS_ID             NUMBER(38,0) NOT NULL COMMENT 'Mobile line (access)',
    CUSTOMER_ID           NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    SEGMENT_CODE          VARCHAR      COMMENT 'Segment code, e.g. RES_BUNDLE, SME',
    IS_ACCOUNT_MANAGED    BOOLEAN      NOT NULL COMMENT 'A large company or the public sector: their account managers, not campaigns, offer plans',
    IS_ACTIVE_AT_END      BOOLEAN      NOT NULL COMMENT 'The line was with us at the end of the year',
    OFFERING_ID           NUMBER(38,0) COMMENT 'Its plan at the end of the year (DIM_OFFERING)',
    OFFERING_CODE         VARCHAR      COMMENT 'Its code, e.g. SC_MOV10',
    OFFERING              VARCHAR      COMMENT 'Its name',
    IS_ADDITIONAL_CARD    BOOLEAN      COMMENT 'An additional card of a bundle: the bundle''s plan is not the card''s to change',
    PLAN_PRICE_EUR        NUMBER(8,4)  COMMENT 'The plan''s latest monthly list price, EUR before VAT',
    PACK_MONTHS           NUMBER(2,0)  NOT NULL COMMENT 'Months of the year with packs',
    PACKS                 NUMBER(5,0)  NOT NULL COMMENT 'Packs bought in the year',
    PACK_EUR              NUMBER(10,2) NOT NULL COMMENT 'What they cost, EUR before VAT',
    IS_REPEAT_BUYER       BOOLEAN      NOT NULL COMMENT 'Packs in three months of the year or more',
    STEP_OFFERING_ID      NUMBER(38,0) COMMENT 'The next plan up (DIM_OFFERING): the next best action''s right-size step',
    STEP_OFFERING_CODE    VARCHAR      COMMENT 'Its code',
    STEP_OFFERING         VARCHAR      COMMENT 'Its name',
    STEP_EUR_MONTH        NUMBER(8,4)  COMMENT 'What the step adds to the monthly list price, EUR before VAT',
    PACKS_AFTER_STEP      NUMBER(5,0)  COMMENT 'Packs the line would still have bought on it, the same months (none on an unlimited plan)',
    YEAR_CHANGE_EUR       NUMBER(10,2) COMMENT 'What the line would have paid more (or, below zero, less) over the year on the next plan: twelve steps plus the packs still needed, less the packs bought',
    WOULD_SAVE            BOOLEAN      COMMENT 'The next plan would have cost the line less',
    CONSTRAINT PK_FCT_PACK_LINE PRIMARY KEY (ACCESS_ID) RELY
) COMMENT = 'The right plan: each mobile line with data packs in the last 12 complete months, its plan, its packs, and what the next plan up would cost or save it'
AS
WITH i AS (
    -- the year read (the 12 complete months to the latest), the month SID began rating packs on their lines, and RIGHT_PLAN_INFO's values
    SELECT DATEADD(month, -11, c.LAST_COMPLETE) AS WINDOW_FROM, c.LAST_COMPLETE AS WINDOW_TO, c.FIRST_MONTH, 'UP-PACOTE-5GB' AS PACK_CODE, r.RATED_FROM_MONTH,
           MAX(IFF(a.ASSUMPTION_CODE = 'REPEAT_MIN_MONTHS', a.VALUE, NULL))::NUMBER(2,0) AS REPEAT_MIN_MONTHS,
           MAX(IFF(a.ASSUMPTION_CODE = 'PACK_GB', a.VALUE, NULL))::NUMBER(4,0) AS PACK_GB,
           MAX(IFF(a.ASSUMPTION_CODE = 'PACK_PRICE', a.VALUE, NULL))::NUMBER(6,2) AS PACK_PRICE_EUR,
           MAX(IFF(a.ASSUMPTION_CODE = 'SLOW_MARGIN_MB', a.VALUE, NULL))::NUMBER(8,1) AS SLOW_MARGIN_MB,
           MAX(IFF(a.ASSUMPTION_CODE = 'MAX_PACKS_MONTH', a.VALUE, NULL))::NUMBER(3,0) AS MAX_PACKS_MONTH,
           MAX(IFF(a.ASSUMPTION_CODE = 'TAKE_UP_EMAIL', a.VALUE, NULL))::NUMBER(7,5) AS TAKE_UP_EMAIL,
           MAX(IFF(a.ASSUMPTION_CODE = 'TAKE_UP_SMS', a.VALUE, NULL))::NUMBER(7,5) AS TAKE_UP_SMS,
           MAX(IFF(a.ASSUMPTION_CODE = 'TAKE_UP_TELEMARKETING', a.VALUE, NULL))::NUMBER(7,5) AS TAKE_UP_TELEMARKETING,
           MAX(IFF(a.ASSUMPTION_CODE = 'STUDY_EXTRA_CHURN', a.VALUE, NULL))::NUMBER(5,3) AS STUDY_EXTRA_CHURN
    FROM SID_ANALYTICS.SEMANTIC.RIGHT_PLAN_INFO a
    CROSS JOIN (SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_COMPLETE FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH) c
    CROSS JOIN (SELECT MIN(USAGE_MONTH) AS RATED_FROM_MONTH FROM SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE WHERE CHARGE_KIND_CODE = 'UP-PACOTE-5GB') r
    GROUP BY c.LAST_COMPLETE, c.FIRST_MONTH, r.RATED_FROM_MONTH
), step AS (
    -- the next plan up for a capped line over its allowance, as the next best action offers it (29_nba.sql)
    SELECT column1 AS FROM_CODE, column2 AS TO_CODE FROM VALUES
        ('SC_MOV10', 'SC_MOV30'), ('SC_MOV30', 'SC_MOVUNL'), ('FL_MOV50', 'FL_MOVUNL'), ('SB_MOV20', 'SB_MOVUNL'),
        ('SC_4_500', 'SC_5_MAX'), ('SC_4_1G', 'SC_5_MAX')
), pl AS (
    SELECT m.ACCESS_ID, ANY_VALUE(m.CUSTOMER_ID) AS CUSTOMER_ID, COUNT(*) AS PACK_MONTHS, SUM(m.PACKS) AS PACKS, SUM(m.PACK_EUR) AS PACK_EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_PACK_LINE_MONTH m CROSS JOIN i
    WHERE m.MONTH_START BETWEEN i.WINDOW_FROM AND i.WINDOW_TO
    GROUP BY 1
), endm AS (
    SELECT a.ACCESS_ID, a.OFFERING_ID, a.IS_ADDITIONAL_CARD, a.IS_ACTIVE_AT_END
    FROM SID_ANALYTICS.SEMANTIC.FCT_ACCESS_MONTH a CROSS JOIN i
    WHERE a.MONTH_START = i.WINDOW_TO AND a.ACCESS_ID IN (SELECT ACCESS_ID FROM pl)
), alw AS (
    -- the data allowance of a main mobile line on each plan the steps lead to: NULL when unlimited
    SELECT a.OFFERING_ID, ANY_VALUE(IFF(k.IS_UNLIMITED_DATA, NULL, k.DATA_ALLOWANCE_GB)) AS ALLOWANCE_GB
    FROM SID_ANALYTICS.SEMANTIC.FCT_ACCESS_MONTH a
    JOIN SID_ANALYTICS.SEMANTIC.DIM_COMPONENT k ON k.COMPONENT_ID = a.COMPONENT_ID
    JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING o ON o.OFFERING_ID = a.OFFERING_ID
    CROSS JOIN i
    WHERE a.MONTH_START = i.WINDOW_TO AND k.ACCESS_TYPE_CODE = 'MOBILE' AND NOT a.IS_ADDITIONAL_CARD AND o.OFFERING_CODE IN (SELECT TO_CODE FROM step)
    GROUP BY 1
    HAVING COUNT(DISTINCT k.COMPONENT_ID) = 1
), ln AS (
    SELECT pl.*, c.SEGMENT_CODE, COALESCE(c.SEGMENT_CODE IN ('CORP', 'PUB'), FALSE) AS IS_ACCOUNT_MANAGED,
           COALESCE(e.IS_ACTIVE_AT_END, FALSE) AS IS_ACTIVE_AT_END, e.OFFERING_ID, o.OFFERING_CODE, o.OFFERING, e.IS_ADDITIONAL_CARD,
           o.MONTHLY_PRICE_NET_EUR AS PLAN_PRICE, pl.PACK_MONTHS >= i.REPEAT_MIN_MONTHS AS IS_REPEAT_BUYER,
           IFF(e.IS_ADDITIONAL_CARD, NULL, n.OFFERING_ID) AS STEP_ID, IFF(e.IS_ADDITIONAL_CARD, NULL, n.OFFERING_CODE) AS STEP_CODE,
           IFF(e.IS_ADDITIONAL_CARD, NULL, n.OFFERING) AS STEP_NAME,
           IFF(e.IS_ADDITIONAL_CARD, NULL, n.MONTHLY_PRICE_NET_EUR - o.MONTHLY_PRICE_NET_EUR) AS STEP_EUR,
           al.ALLOWANCE_GB AS STEP_ALLOWANCE_GB
    FROM pl
    CROSS JOIN i
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = pl.CUSTOMER_ID
    LEFT JOIN endm e ON e.ACCESS_ID = pl.ACCESS_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING o ON o.OFFERING_ID = e.OFFERING_ID
    LEFT JOIN step s ON s.FROM_CODE = o.OFFERING_CODE AND e.IS_ACTIVE_AT_END
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING n ON n.OFFERING_CODE = s.TO_CODE
    LEFT JOIN alw al ON al.OFFERING_ID = n.OFFERING_ID
), after AS (
    -- packs still needed on a capped next plan, month by month
    SELECT m.ACCESS_ID,
           SUM(IFF(ln.STEP_ALLOWANCE_GB IS NOT NULL AND m.DATA_GB * 1024 - ln.STEP_ALLOWANCE_GB * 1024 > i.SLOW_MARGIN_MB,
                   LEAST(i.MAX_PACKS_MONTH, CEIL((m.DATA_GB * 1024 - ln.STEP_ALLOWANCE_GB * 1024) / (i.PACK_GB * 1024))), 0)) AS PACKS
    FROM SID_ANALYTICS.SEMANTIC.FCT_PACK_LINE_MONTH m
    JOIN ln ON ln.ACCESS_ID = m.ACCESS_ID AND ln.STEP_ID IS NOT NULL
    CROSS JOIN i
    WHERE m.MONTH_START BETWEEN i.WINDOW_FROM AND i.WINDOW_TO
    GROUP BY 1
)
SELECT ln.ACCESS_ID, ln.CUSTOMER_ID, ln.SEGMENT_CODE, ln.IS_ACCOUNT_MANAGED, ln.IS_ACTIVE_AT_END, ln.OFFERING_ID, ln.OFFERING_CODE, ln.OFFERING,
       ln.IS_ADDITIONAL_CARD, ln.PLAN_PRICE, ln.PACK_MONTHS, ln.PACKS, ln.PACK_EUR, ln.IS_REPEAT_BUYER,
       ln.STEP_ID, ln.STEP_CODE, ln.STEP_NAME, ln.STEP_EUR,
       IFF(ln.STEP_ID IS NULL, NULL, COALESCE(a.PACKS, 0)),
       IFF(ln.STEP_ID IS NULL, NULL, ROUND(12 * ln.STEP_EUR + COALESCE(a.PACKS, 0) * i.PACK_PRICE_EUR - ln.PACK_EUR, 2)),
       IFF(ln.STEP_ID IS NULL, NULL, 12 * ln.STEP_EUR + COALESCE(a.PACKS, 0) * i.PACK_PRICE_EUR - ln.PACK_EUR < 0)
FROM ln
CROSS JOIN i
LEFT JOIN after a ON a.ACCESS_ID = ln.ACCESS_ID;

-- -----------------------------------------------------------------------------
-- FCT_RIGHT_PLAN: by step and channel, what offering the next plan up to the repeat buyers would earn.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_RIGHT_PLAN (
    FROM_OFFERING_CODE      VARCHAR      NOT NULL COMMENT 'The plan the lines are on, e.g. SC_MOV10',
    FROM_OFFERING           VARCHAR      NOT NULL COMMENT 'Its name',
    TO_OFFERING_CODE        VARCHAR      NOT NULL COMMENT 'The next plan up',
    TO_OFFERING             VARCHAR      NOT NULL COMMENT 'Its name',
    CHANNEL_ORDER           NUMBER(1,0)  NOT NULL COMMENT '1 to 3',
    CHANNEL                 VARCHAR      NOT NULL COMMENT 'E-mail, SMS or Telemarketing',
    LINES                   NUMBER(9,0)  NOT NULL COMMENT 'Repeat buyers on the plan a campaign can reach: main lines with us at the end of the year, not account-managed',
    LINES_SAVING            NUMBER(9,0)  NOT NULL COMMENT 'Of them, those the next plan would have cost less',
    PACK_EUR                NUMBER(12,2) NOT NULL COMMENT 'Their packs over the year, EUR before VAT',
    PLAN_EUR                NUMBER(12,2) NOT NULL COMMENT 'Their plans over a year at the latest list price: with the packs, what a line that leaves takes with it',
    STEP_EUR_MONTH          NUMBER(8,4)  NOT NULL COMMENT 'What the step adds to the monthly list price, EUR before VAT',
    CHANGE_IF_ALL_EUR       NUMBER(12,2) NOT NULL COMMENT 'The revenue change over a year if they all moved, EUR before VAT',
    CHANGE_IF_SAVERS_EUR    NUMBER(12,2) NOT NULL COMMENT 'The same if only those who save moved: what the offer gives away',
    TAKE_UP                 NUMBER(7,5)  NOT NULL COMMENT 'Share of our upsell contacts on the channel that said yes (RIGHT_PLAN_INFO): a response, not an order',
    MOVERS                  NUMBER(9,0)  NOT NULL COMMENT 'Lines that would say yes at that share',
    CHANGE_AT_TAKE_UP_EUR   NUMBER(12,2) NOT NULL COMMENT 'The revenue change over a year if that share said yes, alike across the lines, EUR before VAT',
    CHANGE_SAVERS_FIRST_EUR NUMBER(12,2) NOT NULL COMMENT 'The same if those who save most said yes first: the worse case',
    BREAK_EVEN_EXTRA_CHURN  NUMBER(9,6)  COMMENT 'Share of the lines contacted whose leaving, with a year of their plan and packs, would cancel the change at the take-up; NULL when the change is not a gain',
    STUDY_EXTRA_CHURN       NUMBER(5,3)  NOT NULL COMMENT 'The extra churn the published experiment found in the three months after a plan recommendation (RIGHT_PLAN_INFO): an estimate for our customers',
    CONSTRAINT PK_FCT_RIGHT_PLAN PRIMARY KEY (FROM_OFFERING_CODE, CHANNEL) RELY
) COMMENT = 'The right plan: by step and channel, the revenue change of offering the next plan up to repeat pack buyers, at full and measured take-up, and the extra churn that would cancel it'
AS
WITH i AS (
    -- the year read (the 12 complete months to the latest), the month SID began rating packs on their lines, and RIGHT_PLAN_INFO's values
    SELECT DATEADD(month, -11, c.LAST_COMPLETE) AS WINDOW_FROM, c.LAST_COMPLETE AS WINDOW_TO, c.FIRST_MONTH, 'UP-PACOTE-5GB' AS PACK_CODE, r.RATED_FROM_MONTH,
           MAX(IFF(a.ASSUMPTION_CODE = 'REPEAT_MIN_MONTHS', a.VALUE, NULL))::NUMBER(2,0) AS REPEAT_MIN_MONTHS,
           MAX(IFF(a.ASSUMPTION_CODE = 'PACK_GB', a.VALUE, NULL))::NUMBER(4,0) AS PACK_GB,
           MAX(IFF(a.ASSUMPTION_CODE = 'PACK_PRICE', a.VALUE, NULL))::NUMBER(6,2) AS PACK_PRICE_EUR,
           MAX(IFF(a.ASSUMPTION_CODE = 'SLOW_MARGIN_MB', a.VALUE, NULL))::NUMBER(8,1) AS SLOW_MARGIN_MB,
           MAX(IFF(a.ASSUMPTION_CODE = 'MAX_PACKS_MONTH', a.VALUE, NULL))::NUMBER(3,0) AS MAX_PACKS_MONTH,
           MAX(IFF(a.ASSUMPTION_CODE = 'TAKE_UP_EMAIL', a.VALUE, NULL))::NUMBER(7,5) AS TAKE_UP_EMAIL,
           MAX(IFF(a.ASSUMPTION_CODE = 'TAKE_UP_SMS', a.VALUE, NULL))::NUMBER(7,5) AS TAKE_UP_SMS,
           MAX(IFF(a.ASSUMPTION_CODE = 'TAKE_UP_TELEMARKETING', a.VALUE, NULL))::NUMBER(7,5) AS TAKE_UP_TELEMARKETING,
           MAX(IFF(a.ASSUMPTION_CODE = 'STUDY_EXTRA_CHURN', a.VALUE, NULL))::NUMBER(5,3) AS STUDY_EXTRA_CHURN
    FROM SID_ANALYTICS.SEMANTIC.RIGHT_PLAN_INFO a
    CROSS JOIN (SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_COMPLETE FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH) c
    CROSS JOIN (SELECT MIN(USAGE_MONTH) AS RATED_FROM_MONTH FROM SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE WHERE CHARGE_KIND_CODE = 'UP-PACOTE-5GB') r
    GROUP BY c.LAST_COMPLETE, c.FIRST_MONTH, r.RATED_FROM_MONTH
), c AS (
    SELECT * FROM SID_ANALYTICS.SEMANTIC.FCT_PACK_LINE
    WHERE IS_REPEAT_BUYER AND IS_ACTIVE_AT_END AND NOT IS_ACCOUNT_MANAGED AND STEP_OFFERING_ID IS NOT NULL
), ch AS (
    SELECT 1 AS CHANNEL_ORDER, 'E-mail' AS CHANNEL, TAKE_UP_EMAIL AS TAKE_UP FROM i
    UNION ALL SELECT 2, 'SMS', TAKE_UP_SMS FROM i
    UNION ALL SELECT 3, 'Telemarketing', TAKE_UP_TELEMARKETING FROM i
), s AS (
    SELECT OFFERING_CODE, ANY_VALUE(OFFERING) AS OFFERING, ANY_VALUE(STEP_OFFERING_CODE) AS STEP_CODE, ANY_VALUE(STEP_OFFERING) AS STEP_NAME,
           COUNT(*) AS LINES, COUNT_IF(WOULD_SAVE) AS LINES_SAVING, SUM(PACK_EUR) AS PACK_EUR, SUM(12 * PLAN_PRICE_EUR) AS PLAN_EUR,
           AVG(STEP_EUR_MONTH) AS STEP_EUR, SUM(YEAR_CHANGE_EUR) AS CHANGE_ALL, SUM(IFF(WOULD_SAVE, YEAR_CHANGE_EUR, 0)) AS CHANGE_SAVERS
    FROM c GROUP BY 1
), ranked AS (
    -- the lines from the one that would save most
    SELECT OFFERING_CODE, ROW_NUMBER() OVER (PARTITION BY OFFERING_CODE ORDER BY YEAR_CHANGE_EUR, ACCESS_ID) AS RNK,
           SUM(YEAR_CHANGE_EUR) OVER (PARTITION BY OFFERING_CODE ORDER BY YEAR_CHANGE_EUR, ACCESS_ID ROWS UNBOUNDED PRECEDING) AS CUM
    FROM c
)
SELECT s.OFFERING_CODE, s.OFFERING, s.STEP_CODE, s.STEP_NAME, ch.CHANNEL_ORDER, ch.CHANNEL,
       s.LINES, s.LINES_SAVING, s.PACK_EUR, s.PLAN_EUR, s.STEP_EUR, s.CHANGE_ALL, s.CHANGE_SAVERS,
       ch.TAKE_UP, ROUND(s.LINES * ch.TAKE_UP), ROUND(ch.TAKE_UP * s.CHANGE_ALL, 2), COALESCE(r.CUM, 0),
       IFF(ch.TAKE_UP * s.CHANGE_ALL > 0, ROUND(ch.TAKE_UP * s.CHANGE_ALL / NULLIF(s.PLAN_EUR + s.PACK_EUR, 0), 6), NULL),
       i.STUDY_EXTRA_CHURN
FROM s
CROSS JOIN ch
CROSS JOIN i
LEFT JOIN ranked r ON r.OFFERING_CODE = s.OFFERING_CODE AND r.RNK = ROUND(s.LINES * ch.TAKE_UP);
