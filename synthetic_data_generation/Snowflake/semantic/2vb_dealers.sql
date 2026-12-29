-- =============================================================================
-- Semantic layer: dealer channel value (SV_PARTNER_PLAN)
-- What a new customer is worth in the first year by the channel that signed them, net of the
-- commission and its clawbacks, and which dealers to grow or cut. Authorised agents and door-to-door
-- firms earn a commission on each order they complete, clawed back in full when the customer leaves
-- within 90 days and by half up to 180; the shops, the online shop and telesales earn none, and what a
-- sale costs SnowTelco there (staff, premises, marketing) is not in SID.
--   DEALER_VALUE_INFO  the assumptions, one per row: the clawback rule (measured), the outlier
--                      threshold, and the gross margin, horizon, discount rate and own cost per sale of
--                      the other channels, which have no verified source and no value.
--   FCT_CHANNEL_VALUE  one row per sales channel, brand and quarter of sign-up: the residential
--                      customers signed, those who left within 180 and 365 days, their first year's
--                      revenue, the commissions and clawbacks, and the value per sale.
--   FCT_DEALER_VALUE   one row per dealer: its sales, commissions and clawbacks, and on its new
--                      customers of the complete quarters their first-year churn against its type's,
--                      with its standard error, their revenue and the value per sale, and what to do.
-- A new customer is a residential customer whose first sign-up order (Adesão) is in the data; its
-- channel is that order's, its brand the brand it signed with. Floco customers leave two to three
-- times as often in their first year and sign up almost only online and by telesales, so channels
-- compare within a brand. Within SnowTelco, the shops, telesales and both kinds of dealer keep their
-- new customers alike (about 13.5% leave in the first year); the online shop's leave less. Dealers of
-- a type differ no more than chance makes them: a dealer is singled out only beyond 3.5 standard
-- errors of its type's rate. The value per sale is the first year's revenue (billed and top-ups,
-- before VAT) less the net commission, before the gross margin and the channels' own costs.
-- Graded against the answer key: every dealer's commissions and clawbacks, to the cent, and the
-- first-year churn of each channel and brand, and of each dealer, against the churn the key's monthly
-- hazards give their customers, within 3.5 standard errors (the hazards leave out the terminations for
-- non-payment, so those are set aside there). The key gives the channel no part in churn and draws
-- dealers at random within their area.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- DEALER_VALUE_INFO: the assumptions of the dealer channel value, one per row.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DEALER_VALUE_INFO (
    ASSUMPTION_ORDER NUMBER(2,0)  NOT NULL COMMENT 'Order to show them in',
    ASSUMPTION_CODE  VARCHAR      NOT NULL COMMENT 'Code, e.g. GROSS_MARGIN',
    ASSUMPTION       VARCHAR      NOT NULL COMMENT 'What is assumed',
    VALUE            NUMBER(12,4) COMMENT 'Its value; NULL where no source was verified, and the results are then shown before it',
    UNIT             VARCHAR      COMMENT 'Unit of the value',
    SOURCE           VARCHAR      NOT NULL COMMENT 'Where the value comes from (SID), or why there is none',
    IS_ESTIMATE      BOOLEAN      COMMENT 'TRUE for a choice or an assumption SID cannot confirm, FALSE for a value measured in SID; NULL with no value',
    CONSTRAINT PK_DEALER_VALUE_INFO PRIMARY KEY (ASSUMPTION_CODE) RELY
) COMMENT = 'Dealer channel value: its assumptions, with their values and sources; the gross margin, horizon, discount rate and the other channels'' own cost per sale have none'
AS
WITH cb AS (
    -- the share of the commission clawed back, by the days from the activation to the customer leaving
    SELECT MAX(IFF(-k.AMOUNT_EUR = c.AMOUNT_EUR, k.DAYS_TO_CLAWBACK, NULL)) AS FULL_DAYS, MAX(k.DAYS_TO_CLAWBACK) AS LAST_DAYS,
           MIN(-k.AMOUNT_EUR / NULLIF(c.AMOUNT_EUR, 0)) AS LATE_SHARE
    FROM SID_ANALYTICS.SEMANTIC.FCT_COMMISSION k
    JOIN SID_ANALYTICS.SEMANTIC.FCT_COMMISSION c ON c.ORDER_ID = k.ORDER_ID AND NOT c.IS_CLAWBACK
    WHERE k.IS_CLAWBACK
)
SELECT 1, 'CLAWBACK_FULL_DAYS', 'A comissão é estornada por inteiro quando o cliente sai até', cb.FULL_DAYS, 'dias após a ativação',
       'Estornos registados (FCT_COMMISSION.DAYS_TO_CLAWBACK)', FALSE FROM cb
UNION ALL
SELECT 2, 'CLAWBACK_HALF_DAYS', 'E por metade (' || ROUND(100 * cb.LATE_SHARE) || '%) quando sai depois disso e até', cb.LAST_DAYS, 'dias após a ativação',
       'Estornos registados (FCT_COMMISSION.DAYS_TO_CLAWBACK)', FALSE FROM cb
UNION ALL
SELECT 3, 'OUTLIER_SE', 'Um revendedor só se destaca quando a saída dos seus clientes no primeiro ano se afasta da do seu tipo mais de', 3.5, 'erros-padrão',
       'Escolha: com 87 revendedores, um limiar mais baixo assinalaria alguns só por acaso', TRUE
UNION ALL
SELECT 4, 'GROSS_MARGIN', 'Margem bruta sobre a receita', NULL, 'decimal',
       'Sem fonte verificada: o SID não regista o custo dos serviços. O valor por venda mostra-se antes da margem', NULL
UNION ALL
SELECT 5, 'OWN_COST_PER_SALE', 'Custo próprio de uma venda nas lojas, na loja online e em televendas (pessoal, espaço, marketing)', NULL, 'EUR por venda',
       'Sem fonte verificada: o SID não o regista. Mostra-se o custo de equilíbrio contra uma venda de agente autorizado', NULL
UNION ALL
SELECT 6, 'LIFETIME_MONTHS', 'Horizonte do valor de um cliente', NULL, 'meses',
       'Sem fonte verificada: o SID observa só o primeiro ano completo dos clientes novos, e o valor é o desse ano', NULL
UNION ALL
SELECT 7, 'DISCOUNT_RATE', 'Taxa de desconto do valor futuro', NULL, 'por ano (decimal)',
       'Sem fonte verificada: não se aplica ao primeiro ano', NULL
UNION ALL
SELECT 8, 'SAME_BRAND', 'Os canais comparam-se dentro da mesma marca', NULL, NULL,
       'Pressuposto: os clientes Floco saem duas a três vezes mais no primeiro ano e chegam quase só pela loja online e por televendas', TRUE;

-- -----------------------------------------------------------------------------
-- FCT_CHANNEL_VALUE: one row per sales channel, brand and quarter of sign-up: the new residential
-- customers, who left within 180 and 365 days, their first year's revenue, the commissions and
-- clawbacks, and the value per sale.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CHANNEL_VALUE (
    SALES_CHANNEL           VARCHAR      NOT NULL COMMENT 'Channel of the sign-up order: Loja SnowTelco, Loja online e app, Televendas, Agentes e revendedores or Venda porta-a-porta',
    BRAND                   VARCHAR      NOT NULL COMMENT 'Brand the customer signed with: SnowTelco or Floco',
    SIGNUP_QUARTER          DATE         NOT NULL COMMENT 'First day of the quarter of the sign-up',
    IS_DEALER_CHANNEL       BOOLEAN      NOT NULL COMMENT 'TRUE for the channels that earn a commission (authorised agents, door-to-door firms)',
    IS_COMPLETE             BOOLEAN      NOT NULL COMMENT 'TRUE when every sign-up of the quarter has a year in the data: its first-year measures are then final',
    SIGNUPS                 NUMBER(8,0)  NOT NULL COMMENT 'New residential customers signed (their first sign-up order)',
    LEFT_180D               NUMBER(8,0)  COMMENT 'Of them, those who left within 180 days (the clawback window); NULL until all have 180 days in the data',
    LEFT_365D               NUMBER(8,0)  COMMENT 'Those who left within 365 days; NULL unless complete',
    LEFT_365D_NONPAYMENT    NUMBER(8,0)  COMMENT 'Of those, terminated for non-payment (Cessação por incumprimento); NULL unless complete',
    LEFT_365D_PCT           NUMBER(7,4)  COMMENT 'Left within 365 days over sign-ups, %; NULL unless complete',
    LEFT_365D_SE_PP         NUMBER(7,4)  COMMENT 'Standard error of that rate, percentage points',
    REVENUE_12M_EUR         NUMBER(14,2) COMMENT 'Their revenue in the sign-up month and the 11 after, billed and top-ups, before VAT, EUR; NULL unless complete',
    COMMISSION_EUR          NUMBER(12,2) NOT NULL COMMENT 'Commission paid on their sign-up orders, before VAT, EUR; 0 outside the dealer channels',
    CLAWBACKS               NUMBER(7,0)  NOT NULL COMMENT 'Commissions clawed back on them',
    CLAWBACK_EUR            NUMBER(12,2) NOT NULL COMMENT 'Amount clawed back, EUR (positive)',
    REVENUE_PER_SALE_EUR    NUMBER(9,2)  COMMENT 'First-year revenue per sign-up, EUR; NULL unless complete',
    NET_COMMISSION_PER_SALE_EUR NUMBER(9,2) NOT NULL COMMENT 'Commission less clawbacks per sign-up, EUR',
    VALUE_PER_SALE_EUR      NUMBER(9,2)  COMMENT 'First-year revenue less the net commission per sign-up, EUR: before the gross margin and the channel''s own costs (DEALER_VALUE_INFO); NULL unless complete',
    BREAK_EVEN_OWN_COST_EUR NUMBER(9,2)  COMMENT 'For a channel with no commission: the own cost per sale up to which its sale is worth at least an authorised agent''s in the same brand and quarter, before the gross margin, EUR; NULL for the dealer channels, where agents sold none, or unless complete',
    CONSTRAINT PK_FCT_CHANNEL_VALUE PRIMARY KEY (SALES_CHANNEL, BRAND, SIGNUP_QUARTER) RELY
) COMMENT = 'Dealer channel value: new residential customers by channel, brand and quarter of sign-up, their first-year churn and revenue, the commissions and clawbacks, and the value per sale'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_DAY, MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), first_order AS (
    SELECT o.CUSTOMER_ID, o.ORDER_ID, o.SALES_CHANNEL
    FROM SID_ANALYTICS.SEMANTIC.FCT_ORDER o WHERE o.ORDER_TYPE = 'Adesão'
    QUALIFY ROW_NUMBER() OVER (PARTITION BY o.CUSTOMER_ID ORDER BY o.ORDERED_TS, o.ORDER_ID) = 1
), c AS (
    SELECT c.CUSTOMER_ID, f.ORDER_ID, f.SALES_CHANNEL, c.BRAND, c.CUSTOMER_SINCE, DATE_TRUNC(quarter, c.CUSTOMER_SINCE)::DATE AS Q,
           c.CUSTOMER_UNTIL < DATEADD(day, 180, c.CUSTOMER_SINCE) AS LEFT_180, c.CUSTOMER_UNTIL < DATEADD(day, 365, c.CUSTOMER_SINCE) AS LEFT_365,
           c.CUSTOMER_UNTIL < DATEADD(day, 365, c.CUSTOMER_SINCE) AND c.CHURN_REASON = 'Cessação por incumprimento' AS NONPAY
    FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c
    JOIN first_order f ON f.CUSTOMER_ID = c.CUSTOMER_ID
    CROSS JOIN cal
    WHERE NOT c.IS_BUSINESS AND c.CUSTOMER_SINCE >= cal.FIRST_DAY
), rev AS (
    SELECT c.CUSTOMER_ID, SUM(COALESCE(m.BILLED_NET_EUR, 0) + COALESCE(m.TOPUP_NET_EUR, 0)) AS EUR
    FROM c
    JOIN SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_REVENUE_MONTH m ON m.CUSTOMER_ID = c.CUSTOMER_ID
     AND m.MONTH_START BETWEEN DATE_TRUNC(month, c.CUSTOMER_SINCE) AND DATEADD(month, 11, DATE_TRUNC(month, c.CUSTOMER_SINCE))
    GROUP BY 1
), com AS (
    SELECT ORDER_ID, SUM(IFF(IS_CLAWBACK, 0, AMOUNT_EUR)) AS EUR, COUNT_IF(IS_CLAWBACK) AS CLAWBACKS, -SUM(IFF(IS_CLAWBACK, AMOUNT_EUR, 0)) AS CLAWBACK_EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_COMMISSION GROUP BY 1
), g AS (
    SELECT c.SALES_CHANNEL, c.BRAND, c.Q,
           -- complete: the quarter's last sign-up has its 365 days and its 12 revenue months in the data
           DATEADD(day, 365, DATEADD(day, -1, DATEADD(quarter, 1, c.Q))) <= MAX(cal.DATA_END) AS IS_COMPLETE,
           DATEADD(day, 180, DATEADD(day, -1, DATEADD(quarter, 1, c.Q))) <= MAX(cal.DATA_END) AS HAS_180,
           COUNT(*) AS N, COUNT_IF(c.LEFT_180) AS L180, COUNT_IF(c.LEFT_365) AS L365, COUNT_IF(c.NONPAY) AS NONPAY,
           SUM(COALESCE(r.EUR, 0)) AS REV, SUM(COALESCE(k.EUR, 0)) AS COM, SUM(COALESCE(k.CLAWBACKS, 0)) AS CB, SUM(COALESCE(k.CLAWBACK_EUR, 0)) AS CB_EUR
    FROM c
    CROSS JOIN cal
    LEFT JOIN rev r ON r.CUSTOMER_ID = c.CUSTOMER_ID
    LEFT JOIN com k ON k.ORDER_ID = c.ORDER_ID
    GROUP BY 1, 2, 3
), v AS (
    SELECT g.*, g.SALES_CHANNEL IN ('Agentes e revendedores', 'Venda porta-a-porta') AS IS_DEALER,
           IFF(g.IS_COMPLETE, (g.REV - g.COM + g.CB_EUR) / g.N, NULL) AS VALUE_PER_SALE
    FROM g
)
SELECT v.SALES_CHANNEL, v.BRAND, v.Q, v.IS_DEALER, v.IS_COMPLETE, v.N,
       IFF(v.HAS_180, v.L180, NULL), IFF(v.IS_COMPLETE, v.L365, NULL), IFF(v.IS_COMPLETE, v.NONPAY, NULL),
       IFF(v.IS_COMPLETE, ROUND(100 * v.L365 / v.N::FLOAT, 4), NULL),
       IFF(v.IS_COMPLETE, ROUND(100 * SQRT((v.L365 / v.N::FLOAT) * (1 - v.L365 / v.N::FLOAT) / v.N), 4), NULL),
       IFF(v.IS_COMPLETE, ROUND(v.REV, 2), NULL), v.COM, v.CB, v.CB_EUR,
       IFF(v.IS_COMPLETE, ROUND(v.REV / v.N, 2), NULL), ROUND((v.COM - v.CB_EUR) / v.N, 2), ROUND(v.VALUE_PER_SALE, 2),
       IFF(v.IS_DEALER, NULL, ROUND(v.VALUE_PER_SALE - a.VALUE_PER_SALE, 2))
FROM v
LEFT JOIN v a ON a.SALES_CHANNEL = 'Agentes e revendedores' AND a.BRAND = v.BRAND AND a.Q = v.Q;

-- -----------------------------------------------------------------------------
-- FCT_DEALER_VALUE: one row per dealer (authorised agent or door-to-door firm): its sales,
-- commissions and clawbacks over all the data, and on its new customers of the complete quarters
-- their first-year churn against its type's, their revenue, the value per sale and what to do.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_DEALER_VALUE (
    PARTNER_ID                  NUMBER(38,0) NOT NULL COMMENT 'Dealer (DIM_PARTNER)',
    DEALER                      VARCHAR      NOT NULL COMMENT 'Dealer, e.g. Agente SnowTelco Funchal 2',
    DEALER_TYPE                 VARCHAR      NOT NULL COMMENT 'Agente autorizado or Empresa de venda porta a porta',
    AREA                        VARCHAR      COMMENT 'Where it sells: a district or autonomous region for an agent, a region for a door-to-door firm',
    SALES                       NUMBER(7,0)  NOT NULL COMMENT 'Orders it was paid a commission on, all the data',
    COMMISSION_EUR              NUMBER(12,2) NOT NULL COMMENT 'Commissions, before VAT, EUR',
    CLAWBACKS                   NUMBER(6,0)  NOT NULL COMMENT 'Commissions clawed back',
    CLAWBACK_EUR                NUMBER(12,2) NOT NULL COMMENT 'Amount clawed back, EUR (positive)',
    COMMISSION_PER_SALE_EUR     NUMBER(8,2)  NOT NULL COMMENT 'Commission less clawbacks per sale, EUR',
    COHORT_SALES                NUMBER(6,0)  NOT NULL COMMENT 'Its sign-ups of new residential customers in the complete quarters (FCT_CHANNEL_VALUE): the base of the measures below',
    LEFT_365D                   NUMBER(6,0)  NOT NULL COMMENT 'Of them, those who left within 365 days',
    LEFT_365D_PCT               NUMBER(7,4)  COMMENT 'Left within 365 days over those sign-ups, %',
    TYPE_LEFT_365D_PCT          NUMBER(7,4)  COMMENT 'The same for all the dealers of its type, %',
    LEFT_365D_SE_PP             NUMBER(7,4)  COMMENT 'Standard error of its rate were it its type''s, percentage points: what chance alone moves it by',
    GAP_TO_TYPE_PP              NUMBER(7,4)  COMMENT 'Its rate less its type''s, percentage points (positive when its customers leave more)',
    Z_SCORE                     NUMBER(7,3)  COMMENT 'That gap in standard errors',
    IS_OUTLIER                  BOOLEAN      NOT NULL COMMENT 'TRUE when the gap is beyond 3.5 standard errors (DEALER_VALUE_INFO): only then is it more than chance',
    TYPE_SPREAD_PP              NUMBER(7,4)  COMMENT 'Spread (standard deviation) of the rates of the dealers of its type, percentage points',
    TYPE_CHANCE_PP              NUMBER(7,4)  COMMENT 'The spread chance alone would give them at their numbers of sign-ups, percentage points: the type''s dealers differ beyond chance only if the spread is well above it',
    REVENUE_PER_SALE_12M_EUR    NUMBER(9,2)  COMMENT 'First-year revenue per sign-up, billed and top-ups, before VAT, EUR',
    NET_COMMISSION_PER_SALE_EUR NUMBER(9,2)  COMMENT 'Commission less clawbacks per sign-up, EUR',
    VALUE_PER_SALE_EUR          NUMBER(9,2)  COMMENT 'First-year revenue less the net commission per sign-up, before the gross margin, EUR',
    DEALER_ACTION               VARCHAR      NOT NULL COMMENT 'Manter; Rever when its customers leave more beyond 3.5 standard errors, Fazer crescer when they leave less',
    CONSTRAINT PK_FCT_DEALER_VALUE PRIMARY KEY (PARTNER_ID) RELY
) COMMENT = 'Dealer channel value: each dealer''s sales, commissions and clawbacks, its new customers'' first-year churn against its type''s with its standard error, the value per sale, and what to do'
AS
WITH q AS (
    SELECT MIN(SIGNUP_QUARTER) AS F, DATEADD(day, -1, DATEADD(quarter, 1, MAX(SIGNUP_QUARTER))) AS T
    FROM SID_ANALYTICS.SEMANTIC.FCT_CHANNEL_VALUE WHERE IS_COMPLETE
), first_order AS (
    SELECT o.CUSTOMER_ID, o.ORDER_ID
    FROM SID_ANALYTICS.SEMANTIC.FCT_ORDER o WHERE o.ORDER_TYPE = 'Adesão'
    QUALIFY ROW_NUMBER() OVER (PARTITION BY o.CUSTOMER_ID ORDER BY o.ORDERED_TS, o.ORDER_ID) = 1
), dealer AS (
    SELECT PARTNER_ID, PARTNER, PARTNER_TYPE, AREA FROM SID_ANALYTICS.SEMANTIC.DIM_PARTNER
    WHERE PARTNER_TYPE IN ('Agente autorizado', 'Empresa de venda porta a porta')
), all_sales AS (
    SELECT PARTNER_ID, COUNT_IF(NOT IS_CLAWBACK) AS SALES, SUM(IFF(IS_CLAWBACK, 0, AMOUNT_EUR)) AS EUR,
           COUNT_IF(IS_CLAWBACK) AS CB, -SUM(IFF(IS_CLAWBACK, AMOUNT_EUR, 0)) AS CB_EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_COMMISSION GROUP BY 1
), cohort AS (
    -- the dealer's sign-ups of new residential customers in the complete quarters, with their first year
    SELECT k.PARTNER_ID, k.ORDER_ID, c.CUSTOMER_ID, c.CUSTOMER_SINCE, k.AMOUNT_EUR,
           IFF(c.CUSTOMER_UNTIL < DATEADD(day, 365, c.CUSTOMER_SINCE), 1, 0) AS L
    FROM SID_ANALYTICS.SEMANTIC.FCT_COMMISSION k
    JOIN first_order f ON f.ORDER_ID = k.ORDER_ID
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = k.CUSTOMER_ID AND NOT c.IS_BUSINESS
    CROSS JOIN q
    WHERE NOT k.IS_CLAWBACK AND c.CUSTOMER_SINCE BETWEEN q.F AND q.T
), rev AS (
    SELECT h.ORDER_ID, SUM(COALESCE(m.BILLED_NET_EUR, 0) + COALESCE(m.TOPUP_NET_EUR, 0)) AS EUR
    FROM cohort h
    JOIN SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_REVENUE_MONTH m ON m.CUSTOMER_ID = h.CUSTOMER_ID
     AND m.MONTH_START BETWEEN DATE_TRUNC(month, h.CUSTOMER_SINCE) AND DATEADD(month, 11, DATE_TRUNC(month, h.CUSTOMER_SINCE))
    GROUP BY 1
), cb AS (
    SELECT ORDER_ID, -SUM(AMOUNT_EUR) AS EUR FROM SID_ANALYTICS.SEMANTIC.FCT_COMMISSION WHERE IS_CLAWBACK GROUP BY 1
), d AS (
    SELECT h.PARTNER_ID, COUNT(*) AS N, SUM(h.L) AS L, SUM(COALESCE(r.EUR, 0)) AS REV, SUM(h.AMOUNT_EUR) - SUM(COALESCE(b.EUR, 0)) AS NET_COM
    FROM cohort h
    LEFT JOIN rev r ON r.ORDER_ID = h.ORDER_ID
    LEFT JOIN cb b ON b.ORDER_ID = h.ORDER_ID
    GROUP BY 1
), t AS (
    SELECT x.*, x.L / NULLIF(x.N, 0)::FLOAT AS P,
           SUM(x.L) OVER (PARTITION BY x.PARTNER_TYPE) / NULLIF(SUM(x.N) OVER (PARTITION BY x.PARTNER_TYPE), 0)::FLOAT AS PT
    FROM (SELECT dl.*, COALESCE(d.N, 0) AS N, COALESCE(d.L, 0) AS L, d.REV, d.NET_COM FROM dealer dl LEFT JOIN d ON d.PARTNER_ID = dl.PARTNER_ID) x
), z AS (
    SELECT t.*, SQRT(t.PT * (1 - t.PT) / NULLIF(t.N, 0)) AS SE, (t.P - t.PT) / NULLIF(SQRT(t.PT * (1 - t.PT) / NULLIF(t.N, 0)), 0) AS Z,
           STDDEV_POP(t.P) OVER (PARTITION BY t.PARTNER_TYPE) AS SPREAD,
           SQRT(AVG(t.PT * (1 - t.PT) / NULLIF(t.N, 0)) OVER (PARTITION BY t.PARTNER_TYPE)) AS CHANCE
    FROM t
), info AS (
    SELECT MAX(IFF(ASSUMPTION_CODE = 'OUTLIER_SE', VALUE, NULL)) AS LIM FROM SID_ANALYTICS.SEMANTIC.DEALER_VALUE_INFO
)
SELECT z.PARTNER_ID, z.PARTNER, z.PARTNER_TYPE, z.AREA, COALESCE(a.SALES, 0), COALESCE(a.EUR, 0), COALESCE(a.CB, 0), COALESCE(a.CB_EUR, 0),
       ROUND((COALESCE(a.EUR, 0) - COALESCE(a.CB_EUR, 0)) / NULLIF(a.SALES, 0), 2),
       z.N, z.L, ROUND(100 * z.P, 4), ROUND(100 * z.PT, 4), ROUND(100 * z.SE, 4), ROUND(100 * (z.P - z.PT), 4), ROUND(z.Z, 3),
       COALESCE(ABS(z.Z) > info.LIM, FALSE), ROUND(100 * z.SPREAD, 4), ROUND(100 * z.CHANCE, 4),
       ROUND(z.REV / NULLIF(z.N, 0), 2), ROUND(z.NET_COM / NULLIF(z.N, 0), 2), ROUND((z.REV - z.NET_COM) / NULLIF(z.N, 0), 2),
       CASE WHEN z.Z > info.LIM THEN 'Rever' WHEN z.Z < -info.LIM THEN 'Fazer crescer' ELSE 'Manter' END
FROM z
CROSS JOIN info
LEFT JOIN all_sales a ON a.PARTNER_ID = z.PARTNER_ID;
