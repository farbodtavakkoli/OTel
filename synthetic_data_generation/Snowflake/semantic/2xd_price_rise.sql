-- =============================================================================
-- Semantic layer: the yearly price rise (SV_PRICING)
-- Each year SnowTelco raises its list prices on 1 February and writes to each customer whose plan rises
-- (Atualização de preços), a month or more before, as the law requires; a customer may leave without a
-- fee in the months after. What does the rise earn once the customers it drives away are counted?
--   FCT_PRICE_RISE_OFFERING  each rise and offering held on the day the letters went: the list price
--                            before and after, the rise, and the subscriptions it reached.
--   FCT_PRICE_RISE_CUSTOMER  each rise and customer with us on that day: the letter or why none (Pré-pago,
--                            Floco, whose prices did not rise, or Outros sem carta), the rise a month,
--                            revenue before, whether they left in the two months the letter bites (the
--                            month the rise takes effect and the next), the months of the rise kept and
--                            the disputes of it.
--   FCT_PRICE_RISE_MONTH     each rise, group and month from the month before the rise: customers,
--                            leavers, the reason they gave, and care contacts.
--   FCT_PRICE_RISE           each rise: the leavers it caused, the rise kept and the loyalty discounts it
--                            raised, the revenue the leavers took, and what is left.
-- The leavers it caused are read from churn, not from the reason customers give (which counts many who
-- would have left anyway): the months the letter bites against the month before and the month after,
-- with the customers who got no letter (Pré-pago, Floco and Outros sem carta) showing how those months
-- differ without a letter. The check grades the letters and rises against those the data was built with
-- (SID_RAW.SYNTH.W_PRICE_LETTER) and the leavers against the churn it caused (W_CHURN_KEY); nothing here
-- reads them.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_PRICE_RISE_OFFERING: each rise and offering, the list price before and after.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_PRICE_RISE_OFFERING (
    RISE_YEAR          NUMBER(4,0)  NOT NULL COMMENT 'Year the rise takes effect',
    SENT_DATE          DATE         NOT NULL COMMENT 'Day the letters went',
    EFFECTIVE_DATE     DATE         NOT NULL COMMENT 'Day the new prices apply, from the letters',
    OFFERING_ID        NUMBER(38,0) NOT NULL COMMENT 'Offering (DIM_OFFERING)',
    OFFERING_CODE      VARCHAR      COMMENT 'Its code, e.g. SC_4_500',
    OFFERING           VARCHAR      COMMENT 'Its name',
    BRAND              VARCHAR      COMMENT 'SnowTelco or Floco',
    PRICE_BEFORE_EUR   NUMBER(10,4) NOT NULL COMMENT 'Monthly list price the day before the rise, EUR before VAT',
    PRICE_AFTER_EUR    NUMBER(10,4) NOT NULL COMMENT 'Monthly list price on the day of the rise',
    RISE_EUR           NUMBER(10,4) NOT NULL COMMENT 'The difference: 0 for a price that did not rise',
    RISE_PCT           NUMBER(9,6)  COMMENT 'The rise over the price before, as a decimal',
    SUBSCRIPTIONS      NUMBER(9,0)  NOT NULL COMMENT 'Subscriptions to it on the day the letters went, of customers who joined before',
    RISE_EUR_MONTH     NUMBER(12,2) NOT NULL COMMENT 'The rise over those subscriptions, EUR a month before VAT',
    CONSTRAINT PK_FCT_PRICE_RISE_OFFERING PRIMARY KEY (RISE_YEAR, OFFERING_ID) RELY
) COMMENT = 'The yearly price rise: each rise and offering held on the day the letters went, the list price before and after, and the subscriptions it reached'
AS
WITH letters AS (
    -- the yearly letters, e.g. 'Atualização de preços a partir de 1 de fevereiro de 2026 (...)'
    SELECT TO_DATE(START_DATE) AS SENT_DATE, ANY_VALUE(DESCRIPTION) AS TXT
    FROM SID_CORE.COMMON.BUSINESS_INTERACTION
    WHERE DESCRIPTION LIKE 'Atualização de preços a partir de %'
    GROUP BY 1 HAVING COUNT(*) > 1000
), rs AS (
    SELECT SENT_DATE,
           DATE_FROM_PARTS(REGEXP_SUBSTR(TXT, 'a partir de [0-9]+ de [^ ]+ de ([0-9]{4})', 1, 1, 'e', 1)::INT,
                           ARRAY_POSITION(REGEXP_SUBSTR(TXT, 'a partir de [0-9]+ de ([^ ]+) de', 1, 1, 'e', 1)::VARIANT,
                                          ['janeiro', 'fevereiro', 'março', 'abril', 'maio', 'junho', 'julho', 'agosto', 'setembro', 'outubro', 'novembro', 'dezembro']) + 1,
                           REGEXP_SUBSTR(TXT, 'a partir de ([0-9]+) de', 1, 1, 'e', 1)::INT) AS EFFECTIVE_DATE
    FROM letters
), pr AS (
    -- the list prices of each offering over time (PR-<offering>-<from>)
    SELECT v.PRODUCT_OFFERING_ID AS OFFERING_ID, p.VALID_FOR_START_DATE_TIME::DATE AS P_FROM,
           COALESCE(p.VALID_FOR_END_DATE_TIME::DATE, '9999-12-31') AS P_TO, c.PRICE
    FROM SID_CORE.COMMON.PRODUCT_OFFERING_PRICE p
    JOIN SID_CORE.COMMON.COMPONENT_PROD_OFFER_PRICE c ON c.COMPONENT_PROD_OFFER_PRICE_ID = p.PRODUCT_OFFERING_PRICE_ID
    JOIN SID_CORE.COMMON.PRODUCT_OFFERING_SPECIFICATION_VALUED_BY v ON v.PRODUCT_OFFERING_PRICE_ID = p.PRODUCT_OFFERING_PRICE_ID
    WHERE p.ID LIKE 'PR-%'
), held AS (
    SELECT rs.SENT_DATE, rs.EFFECTIVE_DATE, poi.PRODUCT_OFFERING_SPECIFICATION_ID AS OFFERING_ID, COUNT(*) AS SUBS
    FROM rs
    JOIN SID_CORE.CUSTOMER.PRODUCT_OFFERING_INSTANCE poi
      ON poi.VALID_FOR_START_DATE_TIME::DATE <= rs.SENT_DATE AND COALESCE(poi.VALID_FOR_END_DATE_TIME::DATE, '9999-12-31') > rs.SENT_DATE
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER d ON d.CUSTOMER_ID = poi.CUSTOMER_ID AND d.CUSTOMER_SINCE < rs.SENT_DATE
    GROUP BY 1, 2, 3
)
SELECT YEAR(h.EFFECTIVE_DATE), h.SENT_DATE, h.EFFECTIVE_DATE, h.OFFERING_ID, o.OFFERING_CODE, o.OFFERING, o.BRAND,
       b.PRICE, a.PRICE, GREATEST(0, a.PRICE - b.PRICE), ROUND(GREATEST(0, a.PRICE - b.PRICE) / NULLIF(b.PRICE, 0), 6),
       h.SUBS, ROUND(h.SUBS * GREATEST(0, a.PRICE - b.PRICE), 2)
FROM held h
JOIN pr b ON b.OFFERING_ID = h.OFFERING_ID AND DATEADD(day, -1, h.EFFECTIVE_DATE) BETWEEN b.P_FROM AND b.P_TO
JOIN pr a ON a.OFFERING_ID = h.OFFERING_ID AND h.EFFECTIVE_DATE BETWEEN a.P_FROM AND a.P_TO
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING o ON o.OFFERING_ID = h.OFFERING_ID;

-- -----------------------------------------------------------------------------
-- FCT_PRICE_RISE_CUSTOMER: each rise and customer with us on the day the letters went.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_PRICE_RISE_CUSTOMER (
    RISE_YEAR             NUMBER(4,0)  NOT NULL COMMENT 'Year the rise takes effect',
    CUSTOMER_ID           NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER), with us on the day the letters went and who joined before',
    SEGMENT_CODE          VARCHAR      NOT NULL COMMENT 'Segment code, e.g. RES_BUNDLE, RES_PREPAID',
    PRICE_GROUP_ORDER     NUMBER(1,0)  NOT NULL COMMENT '1 to 4',
    PRICE_GROUP           VARCHAR      NOT NULL COMMENT 'Com carta (got the letter), Pré-pago (prepaid), Floco (a Floco plan, whose prices did not rise) or Outros sem carta',
    LETTER_ID             NUMBER(38,0) COMMENT 'SID BusinessInteraction ID of the letter',
    SENT_DATE             DATE         NOT NULL COMMENT 'Day the letters went',
    EFFECTIVE_DATE        DATE         NOT NULL COMMENT 'Day the new prices apply',
    RISING_SUBSCRIPTIONS  NUMBER(4,0)  NOT NULL COMMENT 'Subscriptions held that day whose list price rose',
    PRICE_BEFORE_EUR      NUMBER(10,2) NOT NULL COMMENT 'Their list prices before the rise, EUR a month before VAT',
    RISE_EUR              NUMBER(10,2) NOT NULL COMMENT 'The rise of their list prices, EUR a month before VAT',
    REVENUE_BEFORE_EUR    NUMBER(10,2) COMMENT 'What the customer was billed for the month before the letters went, EUR before VAT',
    CUSTOMER_UNTIL        DATE         COMMENT 'Day the customer left, if they did',
    CHURN_REASON          VARCHAR      COMMENT 'Why they left (DIM_CUSTOMER)',
    LEFT_IN_LETTER_MONTHS BOOLEAN      NOT NULL COMMENT 'Left for a reason other than non-payment in the month the rise took effect or the next',
    HORIZON_MONTHS        NUMBER(2,0)  NOT NULL COMMENT 'Complete months of the data from the rise on, up to 12',
    MONTHS_KEPT           NUMBER(2,0)  NOT NULL COMMENT 'Of them, the months the customer was with us at the start',
    RISE_KEPT_EUR         NUMBER(12,2) NOT NULL COMMENT 'The rise over those months: what the rise billed the customer, at list price',
    PRICE_DISPUTES        NUMBER(3,0)  NOT NULL COMMENT 'Disputes of the price update on the bills of the month of the rise and the next (FCT_DISPUTE)',
    CONSTRAINT PK_FCT_PRICE_RISE_CUSTOMER PRIMARY KEY (RISE_YEAR, CUSTOMER_ID) RELY
) COMMENT = 'The yearly price rise: each rise and customer with us on the day the letters went, the letter or why none, the rise, and whether they left'
AS
WITH cal AS (
    SELECT MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_COMPLETE FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), rs AS (
    SELECT DISTINCT RISE_YEAR, SENT_DATE, EFFECTIVE_DATE FROM SID_ANALYTICS.SEMANTIC.FCT_PRICE_RISE_OFFERING
), lt AS (
    SELECT TO_DATE(bi.START_DATE) AS SENT_DATE, pir.PARTY_ROLE_ID AS CUSTOMER_ID, MIN(bi.BUSINESS_INTERACTION_ID) AS LETTER_ID
    FROM SID_CORE.COMMON.BUSINESS_INTERACTION bi
    JOIN SID_CORE.COMMON.NOTIFICATION n ON n.NOTIFICATION_ID = bi.BUSINESS_INTERACTION_ID
    JOIN SID_CORE.COMMON.BUSINESS_INTERACTION_ROLE r ON r.BUSINESS_INTERACTION_ID = bi.BUSINESS_INTERACTION_ID AND r.NAME = 'Destinatário'
    JOIN SID_CORE.COMMON.PARTY_INTERACTION_ROLE pir ON pir.PARTY_INTERACTION_ROLE_ID = r.BUSINESS_INTERACTION_ROLE_ID
    WHERE bi.DESCRIPTION LIKE 'Atualização de preços a partir de %'
    GROUP BY 1, 2
), pop AS (
    SELECT rs.*, d.CUSTOMER_ID, d.SEGMENT_CODE, d.CUSTOMER_UNTIL, d.CHURN_REASON,
           LEAST(12, DATEDIFF(month, rs.EFFECTIVE_DATE, cal.LAST_COMPLETE) + 1) AS HORIZON
    FROM rs CROSS JOIN cal
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER d ON d.CUSTOMER_SINCE < rs.SENT_DATE AND COALESCE(d.CUSTOMER_UNTIL, '9999-12-31') > rs.SENT_DATE
), subs AS (
    -- the subscriptions held on the day the letters went
    SELECT rs.RISE_YEAR, poi.CUSTOMER_ID, COUNT_IF(o.RISE_EUR > 0) AS RISING, SUM(IFF(o.RISE_EUR > 0, o.PRICE_BEFORE_EUR, 0)) AS PRICE_BEFORE,
           SUM(COALESCE(o.RISE_EUR, 0)) AS RISE, BOOLOR_AGG(f.BRAND = 'Floco') AS HAS_FLOCO
    FROM rs
    JOIN SID_CORE.CUSTOMER.PRODUCT_OFFERING_INSTANCE poi
      ON poi.VALID_FOR_START_DATE_TIME::DATE <= rs.SENT_DATE AND COALESCE(poi.VALID_FOR_END_DATE_TIME::DATE, '9999-12-31') > rs.SENT_DATE
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_PRICE_RISE_OFFERING o ON o.RISE_YEAR = rs.RISE_YEAR AND o.OFFERING_ID = poi.PRODUCT_OFFERING_SPECIFICATION_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING f ON f.OFFERING_ID = poi.PRODUCT_OFFERING_SPECIFICATION_ID
    GROUP BY 1, 2
), kept AS (
    SELECT p.RISE_YEAR, p.CUSTOMER_ID, COUNT_IF(m.IS_ACTIVE_AT_START) AS MONTHS
    FROM pop p
    JOIN SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH m ON m.CUSTOMER_ID = p.CUSTOMER_ID
     AND m.MONTH_START BETWEEN DATE_TRUNC(month, p.EFFECTIVE_DATE) AND DATEADD(month, p.HORIZON - 1, DATE_TRUNC(month, p.EFFECTIVE_DATE))
    GROUP BY 1, 2
), disp AS (
    SELECT rs.RISE_YEAR, x.CUSTOMER_ID, COUNT(*) AS N
    FROM SID_ANALYTICS.SEMANTIC.FCT_DISPUTE x
    JOIN rs ON x.BILL_MONTH BETWEEN DATE_TRUNC(month, rs.EFFECTIVE_DATE) AND DATEADD(month, 1, DATE_TRUNC(month, rs.EFFECTIVE_DATE))
    WHERE x.KIND_CODE = 'ATUALIZACAO_PRECO'
    GROUP BY 1, 2
)
SELECT p.RISE_YEAR, p.CUSTOMER_ID, p.SEGMENT_CODE,
       CASE WHEN l.LETTER_ID IS NOT NULL THEN 1 WHEN p.SEGMENT_CODE = 'RES_PREPAID' THEN 2 WHEN s.HAS_FLOCO THEN 3 ELSE 4 END,
       CASE WHEN l.LETTER_ID IS NOT NULL THEN 'Com carta' WHEN p.SEGMENT_CODE = 'RES_PREPAID' THEN 'Pré-pago' WHEN s.HAS_FLOCO THEN 'Floco' ELSE 'Outros sem carta' END,
       l.LETTER_ID, p.SENT_DATE, p.EFFECTIVE_DATE,
       IFF(l.LETTER_ID IS NULL, 0, COALESCE(s.RISING, 0)), IFF(l.LETTER_ID IS NULL, 0, ROUND(COALESCE(s.PRICE_BEFORE, 0), 2)),
       IFF(l.LETTER_ID IS NULL, 0, ROUND(COALESCE(s.RISE, 0), 2)),
       ROUND(rv.BILLED_NET_EUR, 2), p.CUSTOMER_UNTIL, p.CHURN_REASON,
       COALESCE(DATE_TRUNC(month, p.CUSTOMER_UNTIL) BETWEEN DATE_TRUNC(month, p.EFFECTIVE_DATE) AND DATEADD(month, 1, DATE_TRUNC(month, p.EFFECTIVE_DATE))
                AND p.CHURN_REASON <> 'Cessação por incumprimento', FALSE),
       p.HORIZON, COALESCE(k.MONTHS, 0),
       IFF(l.LETTER_ID IS NULL, 0, ROUND(COALESCE(s.RISE, 0) * COALESCE(k.MONTHS, 0), 2)),
       COALESCE(x.N, 0)
FROM pop p
LEFT JOIN lt l ON l.CUSTOMER_ID = p.CUSTOMER_ID AND l.SENT_DATE = p.SENT_DATE
LEFT JOIN subs s ON s.RISE_YEAR = p.RISE_YEAR AND s.CUSTOMER_ID = p.CUSTOMER_ID
LEFT JOIN kept k ON k.RISE_YEAR = p.RISE_YEAR AND k.CUSTOMER_ID = p.CUSTOMER_ID
LEFT JOIN disp x ON x.RISE_YEAR = p.RISE_YEAR AND x.CUSTOMER_ID = p.CUSTOMER_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_REVENUE_MONTH rv ON rv.CUSTOMER_ID = p.CUSTOMER_ID
 AND rv.MONTH_START = DATEADD(month, -1, DATE_TRUNC(month, p.SENT_DATE));

-- -----------------------------------------------------------------------------
-- FCT_PRICE_RISE_MONTH: each rise, group and month around the rise.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_PRICE_RISE_MONTH (
    RISE_YEAR              NUMBER(4,0)  NOT NULL COMMENT 'Year the rise takes effect',
    PRICE_GROUP_ORDER      NUMBER(1,0)  NOT NULL COMMENT '1 to 4',
    PRICE_GROUP            VARCHAR      NOT NULL COMMENT 'Com carta, Pré-pago, Floco or Outros sem carta',
    MONTH_START            DATE         NOT NULL COMMENT 'Month',
    MONTHS_FROM_RISE       NUMBER(2,0)  NOT NULL COMMENT 'Months from the month of the rise: -1 for the month before, 0 for its month',
    MONTH_ROLE             VARCHAR      NOT NULL COMMENT 'Antes (the month before), Carta (the month of the rise and the next, when the letter bites), Depois (the month after those) or Mais tarde',
    CUSTOMERS              NUMBER(9,0)  NOT NULL COMMENT 'Customers of the group with us at the start of the month',
    VOLUNTARY_LEAVERS      NUMBER(9,0)  NOT NULL COMMENT 'Of them, left in the month for a reason other than non-payment',
    PRICE_REASON_LEAVERS   NUMBER(9,0)  NOT NULL COMMENT 'Of those, the ones who gave the price rise as their reason (Aumento de preço)',
    CHURN_RATE             NUMBER(9,6)  COMMENT 'Voluntary leavers over customers',
    CARE_CONTACTS          NUMBER(9,0)  NOT NULL COMMENT 'Their contacts with customer care in the month',
    PRICE_COMPLAINTS       NUMBER(9,0)  NOT NULL COMMENT 'Of them, complaints about price (Reclamação de preço)',
    CONSTRAINT PK_FCT_PRICE_RISE_MONTH PRIMARY KEY (RISE_YEAR, PRICE_GROUP, MONTH_START) RELY
) COMMENT = 'The yearly price rise: each rise, group and month from the month before the rise, customers, leavers, the reason they gave, and care contacts'
AS
WITH cal AS (
    SELECT MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_COMPLETE FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), c AS (
    SELECT p.*, m.MONTH_START, DATEDIFF(month, DATE_TRUNC(month, p.EFFECTIVE_DATE), m.MONTH_START) AS K, m.IS_CHURNED
    FROM SID_ANALYTICS.SEMANTIC.FCT_PRICE_RISE_CUSTOMER p
    CROSS JOIN cal
    JOIN SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH m ON m.CUSTOMER_ID = p.CUSTOMER_ID AND m.IS_ACTIVE_AT_START
     AND m.MONTH_START BETWEEN DATEADD(month, -1, DATE_TRUNC(month, p.EFFECTIVE_DATE))
                           AND LEAST(cal.LAST_COMPLETE, DATEADD(month, 4, DATE_TRUNC(month, p.EFFECTIVE_DATE)))
), care AS (
    SELECT k.CUSTOMER_ID, k.CONTACT_MONTH, COUNT(*) AS N, COUNT_IF(k.REASON = 'Reclamação de preço') AS PRICE_N
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT k
    WHERE k.CONTACT_MONTH IN (SELECT DISTINCT MONTH_START FROM c)
    GROUP BY 1, 2
)
SELECT c.RISE_YEAR, c.PRICE_GROUP_ORDER, c.PRICE_GROUP, c.MONTH_START, c.K,
       CASE WHEN c.K = -1 THEN 'Antes' WHEN c.K IN (0, 1) THEN 'Carta' WHEN c.K = 2 THEN 'Depois' ELSE 'Mais tarde' END,
       COUNT(*),
       COUNT_IF(c.IS_CHURNED AND COALESCE(c.CHURN_REASON, '') <> 'Cessação por incumprimento'),
       COUNT_IF(c.IS_CHURNED AND c.CHURN_REASON = 'Aumento de preço'),
       ROUND(COUNT_IF(c.IS_CHURNED AND COALESCE(c.CHURN_REASON, '') <> 'Cessação por incumprimento')::FLOAT / COUNT(*), 6),
       COALESCE(SUM(k.N), 0), COALESCE(SUM(k.PRICE_N), 0)
FROM c
LEFT JOIN care k ON k.CUSTOMER_ID = c.CUSTOMER_ID AND k.CONTACT_MONTH = c.MONTH_START
GROUP BY c.RISE_YEAR, c.PRICE_GROUP_ORDER, c.PRICE_GROUP, c.MONTH_START, c.K;

-- -----------------------------------------------------------------------------
-- FCT_PRICE_RISE: each rise, the leavers it caused and what it earned.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_PRICE_RISE (
    RISE_YEAR                NUMBER(4,0)  NOT NULL COMMENT 'Year the rise takes effect',
    SENT_DATE                DATE         NOT NULL COMMENT 'Day the letters went',
    EFFECTIVE_DATE           DATE         NOT NULL COMMENT 'Day the new prices apply',
    HORIZON_MONTHS           NUMBER(2,0)  NOT NULL COMMENT 'Complete months of the data from the rise on, up to 12: what the revenue figures cover',
    LETTERS                  NUMBER(9,0)  NOT NULL COMMENT 'Customers who got the letter',
    LIST_RISE_EUR_MONTH      NUMBER(12,2) NOT NULL COMMENT 'The rise of their list prices on the day the letters went, EUR a month before VAT',
    RISE_PCT                 NUMBER(9,6)  NOT NULL COMMENT 'That rise over the list prices that rose, as a decimal',
    LETTER_CUSTOMER_MONTHS   NUMBER(9,0)  NOT NULL COMMENT 'Customers with the letter with us at the start of the month of the rise and of the next, counted once a month',
    LETTER_LEAVERS           NUMBER(9,0)  NOT NULL COMMENT 'Of them, left in those months for a reason other than non-payment',
    BASE_RATE                NUMBER(9,6)  NOT NULL COMMENT 'Their monthly churn rate in the month before the rise and the month after the two',
    CONTROL_RATIO            NUMBER(9,6)  NOT NULL COMMENT 'For the customers without a letter, the churn rate of those two months over the months around them: how those months differ without a letter',
    EXPECTED_LEAVERS         NUMBER(9,0)  NOT NULL COMMENT 'Leavers with the letter had it not been sent: customer-months times the base rate times the control ratio',
    EXTRA_LEAVERS            NUMBER(9,0)  NOT NULL COMMENT 'Letter leavers minus expected: the customers the rise drove away',
    EXTRA_LEAVERS_SE         NUMBER(9,1)  NOT NULL COMMENT 'Its standard error (each month''s leavers a Poisson count)',
    EXTRA_LEAVERS_LOW        NUMBER(9,0)  NOT NULL COMMENT 'Extra leavers less 1.96 standard errors: the low end of a 95% range',
    EXTRA_LEAVERS_HIGH       NUMBER(9,0)  NOT NULL COMMENT 'Plus 1.96 standard errors: the high end',
    PRICE_REASON_LEAVERS     NUMBER(9,0)  NOT NULL COMMENT 'Letter leavers who gave the price rise as their reason: more than it drove away, since many would have left anyway',
    PRICE_DISPUTES           NUMBER(9,0)  NOT NULL COMMENT 'Disputes of the price update by customers with the letter, on the bills of the month of the rise and the next',
    RISE_KEPT_EUR            NUMBER(14,2) NOT NULL COMMENT 'The rise billed over the horizon to those who stayed, month by month, at list price, EUR before VAT',
    STABLE_CUSTOMERS         NUMBER(9,0)  NOT NULL COMMENT 'Customers with the letter with us through the month of the rise with the same loyalty discounts the month before: those the discount give-back is measured on',
    GIVE_BACK_SHARE          NUMBER(9,6)  NOT NULL COMMENT 'For them, how much more their loyalty discounts took off the bill of the month of the rise than the month before, over their rise: a percentage discount grows with the price',
    GIVE_BACK_EUR            NUMBER(14,2) NOT NULL COMMENT 'The rise kept times that share, EUR before VAT',
    LEAVER_EUR_MONTH         NUMBER(10,2) NOT NULL COMMENT 'What a customer with the letter who left in the two months was billed a month before the letter, plus their rise, EUR before VAT',
    LEAVER_MONTHS_LOST       NUMBER(6,2)  NOT NULL COMMENT 'Months of the horizon such a leaver would have stayed, at the base rate of leaving',
    REVENUE_LOST_EUR         NUMBER(14,2) NOT NULL COMMENT 'Extra leavers times both: what the customers it drove away would have paid over the horizon, EUR before VAT',
    NET_EUR                  NUMBER(14,2) NOT NULL COMMENT 'The rise kept less the give-back and the revenue lost, EUR before VAT',
    REVENUE_LOST_LOW_EUR     NUMBER(14,2) NOT NULL COMMENT 'The revenue lost at the low end of the extra leavers',
    REVENUE_LOST_HIGH_EUR    NUMBER(14,2) NOT NULL COMMENT 'At the high end',
    CONSTRAINT PK_FCT_PRICE_RISE PRIMARY KEY (RISE_YEAR) RELY
) COMMENT = 'The yearly price rise: the leavers it caused, measured from churn, the rise kept, the loyalty discounts it raised, the revenue lost and what is left'
AS
WITH rs AS (
    SELECT RISE_YEAR, ANY_VALUE(SENT_DATE) AS SENT_DATE, ANY_VALUE(EFFECTIVE_DATE) AS EFFECTIVE_DATE,
           DATEADD(month, -1, DATE_TRUNC(month, ANY_VALUE(EFFECTIVE_DATE))) AS M0, DATE_TRUNC(month, ANY_VALUE(EFFECTIVE_DATE)) AS M1,
           SUM(RISE_EUR_MONTH) / NULLIF(SUM(IFF(RISE_EUR > 0, SUBSCRIPTIONS * PRICE_BEFORE_EUR, 0)), 0) AS RISE_PCT
    FROM SID_ANALYTICS.SEMANTIC.FCT_PRICE_RISE_OFFERING GROUP BY 1
), g AS (
    -- the months the letter bites (Carta) against the months either side (Antes, Depois)
    SELECT RISE_YEAR, PRICE_GROUP = 'Com carta' AS HAS_LETTER,
           SUM(IFF(MONTH_ROLE = 'Carta', CUSTOMERS, 0)) AS N_L, SUM(IFF(MONTH_ROLE = 'Carta', VOLUNTARY_LEAVERS, 0)) AS X_L,
           SUM(IFF(MONTH_ROLE IN ('Antes', 'Depois'), CUSTOMERS, 0)) AS N_B, SUM(IFF(MONTH_ROLE IN ('Antes', 'Depois'), VOLUNTARY_LEAVERS, 0)) AS X_B,
           SUM(IFF(MONTH_ROLE = 'Carta', PRICE_REASON_LEAVERS, 0)) AS STATED
    FROM SID_ANALYTICS.SEMANTIC.FCT_PRICE_RISE_MONTH GROUP BY 1, 2
), est AS (
    SELECT t.RISE_YEAR, t.N_L, t.X_L, t.STATED, t.X_B::FLOAT / t.N_B AS R_B,
           (c.X_L::FLOAT / c.N_L) / NULLIF(c.X_B::FLOAT / c.N_B, 0) AS RATIO,
           t.N_L * (t.X_B::FLOAT / t.N_B) * ((c.X_L::FLOAT / c.N_L) / NULLIF(c.X_B::FLOAT / c.N_B, 0)) AS EXPECTED,
           t.X_B AS T_XB, c.X_L AS C_XL, c.X_B AS C_XB
    FROM g t JOIN g c ON c.RISE_YEAR = t.RISE_YEAR AND NOT c.HAS_LETTER
    WHERE t.HAS_LETTER
), est2 AS (
    SELECT est.*, X_L - EXPECTED AS EXTRA, SQRT(X_L + POWER(EXPECTED, 2) * (1 / T_XB + 1 / C_XL + 1 / C_XB)) AS SE FROM est
), cust AS (
    SELECT RISE_YEAR, COUNT(*) AS LETTERS, SUM(RISE_EUR) AS RISE, SUM(RISE_KEPT_EUR) AS KEPT, SUM(PRICE_DISPUTES) AS DISPUTES, MAX(HORIZON_MONTHS) AS HORIZON
    FROM SID_ANALYTICS.SEMANTIC.FCT_PRICE_RISE_CUSTOMER WHERE PRICE_GROUP = 'Com carta' GROUP BY 1
), disc AS (
    -- loyalty discounts on the bills of the month before the rise and of its month: 'Desconto de fidelização (13%)'
    SELECT b.CUSTOMER_ID, b.BILL_MONTH, SUM(b.AMOUNT_EUR) AS EUR, COUNT_IF(b.ALLOCATION_N = 1) AS LINES,
           MIN(TRY_TO_NUMBER(REGEXP_SUBSTR(b.DESCRIPTION, '\\(([0-9]+)%\\)', 1, 1, 'e', 1))) AS MIN_PCT,
           MAX(TRY_TO_NUMBER(REGEXP_SUBSTR(b.DESCRIPTION, '\\(([0-9]+)%\\)', 1, 1, 'e', 1))) AS MAX_PCT
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE b
    WHERE b.BILL_MONTH IN (SELECT M0 FROM rs UNION SELECT M1 FROM rs) AND b.LINE_TYPE_CODE = 'RS-DESC'
      AND b.DESCRIPTION LIKE 'Desconto de fidelização%' AND NOT b.IS_CREDIT_NOTE
    GROUP BY 1, 2
), st AS (
    -- customers with the letter with us through the month of the rise whose loyalty discounts did not change otherwise
    SELECT p.RISE_YEAR, COUNT(*) AS N, SUM(p.RISE_EUR) AS RISE, -SUM(COALESCE(d1.EUR, 0) - COALESCE(d0.EUR, 0)) AS GIVE_BACK
    FROM SID_ANALYTICS.SEMANTIC.FCT_PRICE_RISE_CUSTOMER p
    JOIN rs ON rs.RISE_YEAR = p.RISE_YEAR
    LEFT JOIN disc d0 ON d0.CUSTOMER_ID = p.CUSTOMER_ID AND d0.BILL_MONTH = rs.M0
    LEFT JOIN disc d1 ON d1.CUSTOMER_ID = p.CUSTOMER_ID AND d1.BILL_MONTH = rs.M1
    WHERE p.PRICE_GROUP = 'Com carta' AND p.MONTHS_KEPT >= 2
      AND EQUAL_NULL(d0.MIN_PCT, d1.MIN_PCT) AND EQUAL_NULL(d0.MAX_PCT, d1.MAX_PCT) AND EQUAL_NULL(d0.LINES, d1.LINES)
    GROUP BY 1
), lv AS (
    -- the customers with the letter who left in the two months: what they paid, and the months of the horizon left, a
    -- month stayed counting at the chance of not having left by then at the base rate
    SELECT p.RISE_YEAR, AVG(COALESCE(p.REVENUE_BEFORE_EUR, 0) + p.RISE_EUR) AS EUR_MONTH,
           AVG((1 - e.R_B) * (1 - POWER(1 - e.R_B, p.HORIZON_MONTHS - p.MONTHS_KEPT)) / e.R_B) AS MONTHS_LOST
    FROM SID_ANALYTICS.SEMANTIC.FCT_PRICE_RISE_CUSTOMER p JOIN est2 e ON e.RISE_YEAR = p.RISE_YEAR
    WHERE p.PRICE_GROUP = 'Com carta' AND p.LEFT_IN_LETTER_MONTHS
    GROUP BY 1
)
SELECT rs.RISE_YEAR, rs.SENT_DATE, rs.EFFECTIVE_DATE, cust.HORIZON, cust.LETTERS, cust.RISE, ROUND(rs.RISE_PCT, 6),
       e.N_L, e.X_L, ROUND(e.R_B, 6), ROUND(e.RATIO, 6), ROUND(e.EXPECTED), ROUND(e.EXTRA), ROUND(e.SE, 1),
       ROUND(e.EXTRA - 1.96 * e.SE), ROUND(e.EXTRA + 1.96 * e.SE), e.STATED, cust.DISPUTES,
       cust.KEPT, st.N, ROUND(st.GIVE_BACK / NULLIF(st.RISE, 0), 6), ROUND(cust.KEPT * st.GIVE_BACK / NULLIF(st.RISE, 0), 2),
       ROUND(lv.EUR_MONTH, 2), ROUND(lv.MONTHS_LOST, 2), ROUND(e.EXTRA * lv.EUR_MONTH * lv.MONTHS_LOST, 2),
       ROUND(cust.KEPT * (1 - st.GIVE_BACK / NULLIF(st.RISE, 0)) - e.EXTRA * lv.EUR_MONTH * lv.MONTHS_LOST, 2),
       ROUND((e.EXTRA - 1.96 * e.SE) * lv.EUR_MONTH * lv.MONTHS_LOST, 2), ROUND((e.EXTRA + 1.96 * e.SE) * lv.EUR_MONTH * lv.MONTHS_LOST, 2)
FROM rs
JOIN est2 e ON e.RISE_YEAR = rs.RISE_YEAR
JOIN cust ON cust.RISE_YEAR = rs.RISE_YEAR
JOIN st ON st.RISE_YEAR = rs.RISE_YEAR
JOIN lv ON lv.RISE_YEAR = rs.RISE_YEAR;
