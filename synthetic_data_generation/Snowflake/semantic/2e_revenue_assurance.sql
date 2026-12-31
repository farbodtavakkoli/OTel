-- =============================================================================
-- Semantic layer: revenue assurance controls, scored against the answer key (SV_REVENUE)
-- Six controls run on SID alone and list what they find, item by item:
--   RA-01 Faturado mais tarde      rated roaming billed on a later bill than its month's (timing);
--   RA-02 Por faturar após fatura  rated usage still unbilled although a later bill already went
--                                  out to the customer (it missed its bill run);
--   RA-03 Prescrito                rated too late to bill: more than six months after use (Lei
--                                  23/96), revenue lost;
--   RA-04 Após a fatura final      rated after the account's final bill, revenue lost;
--   RA-05 Conta órfã               billing accounts no customer holds (CUSTOMER_POSSESES);
--   RA-06 Cliente duplicado        individuals with the tax number (NIF) of another one, all but
--                                  the one that is a customer with the most roles. NIFs are
--                                  compared on their first eight digits: the ninth is a check
--                                  digit computed from them, so a NIF typed with a wrong check
--                                  digit still matches its owner's.
-- FCT_RA_CONTROL then scores each control against KNOWN_DEFECT, the published answer key of
-- the defects the generator put into SID: precision (findings that are known defects) and
-- recall (the known defects of the types it targets that it found). No control reads the
-- answer key. Two kinds of known defect no control on SID can see get a row too, with why:
-- roaming days whose TAP record has not arrived (SID holds no record of them yet) and late
-- prepaid roaming (SID records no arrival time, and prepaid has no bill to be late for).
-- FCT_RA_ROAMING_GAP shows the first in aggregate: per day and country outside the EU, the
-- lines the network saw there and the lines with a rated roaming day.
-- Findings and scores are as at the end of the data (FOUND_MONTH, the latest month).
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_RA_FINDING: one row per control and item it found.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_RA_FINDING (
    CONTROL_CODE       VARCHAR      NOT NULL COMMENT 'RA-01 to RA-06',
    CONTROL            VARCHAR      NOT NULL COMMENT 'Faturado mais tarde, Por faturar após fatura, Prescrito, Após a fatura final, Conta órfã or Cliente duplicado',
    ITEM_TABLE         VARCHAR      NOT NULL COMMENT 'SID table of the item found, e.g. COMMON.PRODUCT_USAGE',
    ITEM_ID            NUMBER(38,0) NOT NULL COMMENT 'SID ID of the item found',
    CUSTOMER_ID        NUMBER(38,0) COMMENT 'Customer concerned (for a duplicate, the customer it duplicates); NULL for an orphan account',
    ITEM_MONTH         DATE         COMMENT 'Usage controls: the month of use',
    AMOUNT_EUR         NUMBER(12,2) COMMENT 'Usage controls: the charge, EUR before VAT',
    IS_LEAKAGE         BOOLEAN      NOT NULL COMMENT 'TRUE when the revenue is lost (RA-03, RA-04); the other usage controls are late or at risk',
    IS_IN_ANSWER_KEY   BOOLEAN      NOT NULL COMMENT 'TRUE when the item is a known defect (KNOWN_DEFECT): set after the control ran, to score it',
    FOUND_MONTH        DATE         NOT NULL COMMENT 'The latest month of the data, when the controls ran',
    CONSTRAINT PK_FCT_RA_FINDING PRIMARY KEY (CONTROL_CODE, ITEM_ID) RELY
) COMMENT = 'Revenue assurance findings: what six controls on SID found, item by item, and whether each is a known defect'
AS
WITH found_month AS (
    SELECT MAX(MONTH_START) AS M FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), last_bill AS (
    SELECT CUSTOMER_ID, MAX(BILL_DATE) AS LAST_BILL_DATE FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION GROUP BY 1
), usage_found AS (
    SELECT CASE r.BILLING_OUTCOME WHEN 'Faturado mais tarde' THEN 'RA-01' WHEN 'Prescrito' THEN 'RA-03' WHEN 'Conta encerrada' THEN 'RA-04' ELSE 'RA-02' END AS CODE,
           r.RATED_USAGE_ID AS ITEM_ID, r.CUSTOMER_ID, r.USAGE_MONTH AS ITEM_MONTH, r.AMOUNT_EUR, r.BILLING_OUTCOME IN ('Prescrito', 'Conta encerrada') AS LEAK
    FROM SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE r
    LEFT JOIN last_bill lb ON lb.CUSTOMER_ID = r.CUSTOMER_ID
    WHERE r.BILLING_OUTCOME IN ('Faturado mais tarde', 'Prescrito', 'Conta encerrada')
       OR (r.BILLING_OUTCOME = 'Por faturar' AND lb.LAST_BILL_DATE > LAST_DAY(r.USAGE_MONTH))
), orphan AS (
    SELECT a.CUSTOMER_BILLING_ACCOUNT_ID AS ITEM_ID
    FROM SID_ANALYTICS.CUSTOMER.CUSTOMER_BILLING_ACCOUNT a
    WHERE NOT EXISTS (SELECT 1 FROM SID_CORE.CUSTOMER.CUSTOMER_POSSESES cp WHERE cp.CUSTOMER_BILLING_ACCOUNT_ID = a.CUSTOMER_BILLING_ACCOUNT_ID)
), ind AS (
    SELECT i.INDIVIDUAL_ID, LEFT(p.ID, 8) AS NIF
    FROM SID_ANALYTICS.ENGAGED_PARTY.INDIVIDUAL i JOIN SID_ANALYTICS.ENGAGED_PARTY.PARTY p ON p.PARTY_ID = i.INDIVIDUAL_ID
    WHERE REGEXP_LIKE(p.ID, '[0-9]{9}')
), roles AS (
    SELECT PARTY_ID, COUNT(*) AS N FROM SID_ANALYTICS.ENGAGED_PARTY.PARTY_ROLE GROUP BY 1
), cust AS (
    SELECT PARTY_ID, MIN(CUSTOMER_ID) AS CUSTOMER_ID FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER GROUP BY 1
), nif_group AS (
    -- in each tax number, the one kept is a customer with the most roles; the others are duplicates of it
    SELECT ind.INDIVIDUAL_ID, ind.NIF, c.CUSTOMER_ID, COUNT(*) OVER (PARTITION BY ind.NIF) AS SAME_NIF,
           ROW_NUMBER() OVER (PARTITION BY ind.NIF ORDER BY IFF(c.PARTY_ID IS NOT NULL, 0, 1), COALESCE(r.N, 0) DESC, ind.INDIVIDUAL_ID) AS RK
    FROM ind LEFT JOIN roles r ON r.PARTY_ID = ind.INDIVIDUAL_ID LEFT JOIN cust c ON c.PARTY_ID = ind.INDIVIDUAL_ID
), duplicate AS (
    SELECT g.INDIVIDUAL_ID AS ITEM_ID, k.CUSTOMER_ID
    FROM nif_group g JOIN nif_group k ON k.NIF = g.NIF AND k.RK = 1
    WHERE g.SAME_NIF > 1 AND g.RK > 1
), f AS (
    SELECT CODE, 'COMMON.PRODUCT_USAGE' AS ITEM_TABLE, ITEM_ID, CUSTOMER_ID, ITEM_MONTH, AMOUNT_EUR, LEAK FROM usage_found
    UNION ALL SELECT 'RA-05', 'CUSTOMER.CUSTOMER_BILLING_ACCOUNT', ITEM_ID, NULL, NULL, NULL, FALSE FROM orphan
    UNION ALL SELECT 'RA-06', 'ENGAGED_PARTY.INDIVIDUAL', ITEM_ID, CUSTOMER_ID, NULL, NULL, FALSE FROM duplicate
), key AS (
    SELECT DISTINCT SID_TABLE, SID_ID FROM SID_ANALYTICS.SEMANTIC.KNOWN_DEFECT
)
SELECT f.CODE,
       DECODE(f.CODE, 'RA-01', 'Faturado mais tarde', 'RA-02', 'Por faturar após fatura', 'RA-03', 'Prescrito', 'RA-04', 'Após a fatura final',
              'RA-05', 'Conta órfã', 'Cliente duplicado'),
       f.ITEM_TABLE, f.ITEM_ID, f.CUSTOMER_ID, f.ITEM_MONTH, f.AMOUNT_EUR, f.LEAK, k.SID_ID IS NOT NULL, fm.M
FROM f
CROSS JOIN found_month fm
LEFT JOIN key k ON k.SID_TABLE = f.ITEM_TABLE AND k.SID_ID = f.ITEM_ID;

-- -----------------------------------------------------------------------------
-- FCT_RA_CONTROL: one row per control, and per kind of known defect no control can see:
-- what it checks, what it found, and its precision and recall against the answer key.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_RA_CONTROL (
    CONTROL_CODE        VARCHAR      NOT NULL COMMENT 'RA-01 to RA-06 for the controls; RA-X1 and RA-X2 for the defects no control on SID can see',
    CONTROL             VARCHAR      NOT NULL COMMENT 'The control, or the kind of defect it cannot see',
    CHECKS              VARCHAR      NOT NULL COMMENT 'What the control checks, or why no control on SID can see it',
    IS_DETECTABLE       BOOLEAN      NOT NULL COMMENT 'FALSE for the rows of defects no control on SID can see',
    TARGET_DEFECT_TYPES VARCHAR      NOT NULL COMMENT 'Types of known defect it targets (KNOWN_DEFECT.DEFECT_TYPE), comma separated',
    FINDINGS            NUMBER(9,0)  NOT NULL COMMENT 'Items found',
    FINDINGS_IN_KEY     NUMBER(9,0)  NOT NULL COMMENT 'Of them, known defects',
    KEY_DEFECTS         NUMBER(9,0)  NOT NULL COMMENT 'Known defects of the types it targets',
    KEY_DEFECTS_FOUND   NUMBER(9,0)  NOT NULL COMMENT 'Of them, found',
    FINDINGS_EUR        NUMBER(14,2) COMMENT 'Usage controls: the charges found, EUR before VAT',
    LEAKAGE_EUR         NUMBER(14,2) COMMENT 'Of them, revenue lost',
    KEY_DEFECTS_EUR     NUMBER(14,2) COMMENT 'Usage defects: what the known defects of its types were worth, as the answer key records it, EUR',
    FOUND_MONTH         DATE         NOT NULL COMMENT 'The latest month of the data, when the controls ran',
    CONSTRAINT PK_FCT_RA_CONTROL PRIMARY KEY (CONTROL_CODE) RELY
) COMMENT = 'Revenue assurance controls scored against the answer key: findings, precision and recall, and what no control on SID can see'
AS
WITH c AS (
    SELECT * FROM VALUES
      ('RA-01', 'Faturado mais tarde', 'Rated roaming billed on a later bill than its month''s, because its TAP record arrived after the bill run', TRUE, 'ROAMING_BILLED_LATE'),
      ('RA-02', 'Por faturar após fatura', 'Rated usage still unbilled although a later bill already went out to the customer: it missed its bill run', TRUE, 'ROAMING_PENDING'),
      ('RA-03', 'Prescrito', 'Rated more than six months after use, when it may no longer be billed (Lei 23/96): revenue lost', TRUE, 'ROAMING_PRESCRIBED'),
      ('RA-04', 'Após a fatura final', 'Rated after the account''s final bill went out: revenue lost', TRUE, 'ROAMING_NOT_BILLED'),
      ('RA-05', 'Conta órfã', 'Billing accounts no customer holds, left by the migration from the old BSS', TRUE, 'ORPHAN_ACCOUNT'),
      ('RA-06', 'Cliente duplicado', 'Individuals with the tax number of another one (on its first eight digits, so a wrong check digit still matches): copies made by the billing system or an old shop system', TRUE, 'DUPLICATE_BILLING,DUPLICATE_SHOP'),
      ('RA-X1', 'Roaming ainda não recebido', 'Roaming days whose TAP record has not arrived or is in transit: SID holds no record of them until it does, so only the daily gap between lines abroad and lines rated shows them', FALSE, 'ROAMING_NOT_RECEIVED,ROAMING_IN_TRANSIT'),
      ('RA-X2', 'Roaming pré-pago tardio', 'Prepaid roaming whose TAP record arrived after its month: SID records no arrival time, and prepaid usage has no bill to be late for', FALSE, 'ROAMING_LATE_PREPAID')
      AS t (CODE, CONTROL, CHECKS, DETECTABLE, TYPES)
), types AS (
    SELECT c.CODE, TRIM(s.VALUE) AS DEFECT_TYPE FROM c, LATERAL SPLIT_TO_TABLE(c.TYPES, ',') s
), key AS (
    SELECT t.CODE, k.SID_TABLE, k.SID_ID, TRY_TO_NUMBER(REGEXP_SUBSTR(k.DESCRIPTION, '[(]EUR ([0-9.]+) net[)]', 1, 1, 'e', 1), 12, 2) AS EUR
    FROM types t JOIN SID_ANALYTICS.SEMANTIC.KNOWN_DEFECT k ON k.DEFECT_TYPE = t.DEFECT_TYPE
), f AS (
    SELECT CONTROL_CODE, COUNT(*) AS N, COUNT_IF(IS_IN_ANSWER_KEY) AS IN_KEY, SUM(AMOUNT_EUR) AS EUR, SUM(IFF(IS_LEAKAGE, AMOUNT_EUR, 0)) AS LEAK
    FROM SID_ANALYTICS.SEMANTIC.FCT_RA_FINDING GROUP BY 1
), kf AS (
    SELECT key.CODE, COUNT(*) AS N, COUNT(fi.ITEM_ID) AS FOUND, SUM(key.EUR) AS EUR
    FROM key LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_RA_FINDING fi
      ON fi.CONTROL_CODE = key.CODE AND fi.ITEM_TABLE = key.SID_TABLE AND fi.ITEM_ID = key.SID_ID
    GROUP BY 1
)
SELECT c.CODE, c.CONTROL, c.CHECKS, c.DETECTABLE, c.TYPES, COALESCE(f.N, 0), COALESCE(f.IN_KEY, 0), COALESCE(kf.N, 0), COALESCE(kf.FOUND, 0),
       f.EUR, f.LEAK, kf.EUR, (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)
FROM c
LEFT JOIN f ON f.CONTROL_CODE = c.CODE
LEFT JOIN kf ON kf.CODE = c.CODE;

-- -----------------------------------------------------------------------------
-- FCT_RA_ROAMING_GAP: one row per day and country outside the EU with a daily roaming charge:
-- the mobile lines the network saw there, and the lines with a rated roaming day.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_RA_ROAMING_GAP (
    USAGE_DATE    DATE        NOT NULL COMMENT 'Day',
    MONTH_START   DATE        NOT NULL COMMENT 'Month of the day',
    COUNTRY       VARCHAR     NOT NULL COMMENT 'Country outside the EU, as SID names it (Portuguese)',
    NETWORK_LINES NUMBER(9,0) NOT NULL COMMENT 'Mobile lines with usage in the country that day (FCT_USAGE_DAY)',
    RATED_LINES   NUMBER(9,0) NOT NULL COMMENT 'Lines with a rated roaming day there that day (FCT_RATED_USAGE), prepaid and postpaid',
    GAP_LINES     NUMBER(9,0) NOT NULL COMMENT 'Lines the network saw that have no rated day yet (never negative)',
    CONSTRAINT PK_FCT_RA_ROAMING_GAP PRIMARY KEY (USAGE_DATE, COUNTRY) RELY
) COMMENT = 'Lines abroad outside the EU each day against the roaming days rated: the gap holds the TAP records not yet received'
AS
WITH outside AS (
    SELECT DISTINCT COUNTRY FROM SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE WHERE CHARGE_KIND = 'Roaming fora da UE (dia)'
), rated AS (
    SELECT USAGE_DATE, COUNTRY, COUNT(DISTINCT ACCESS_ID) AS LINES
    FROM SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE WHERE CHARGE_KIND = 'Roaming fora da UE (dia)' GROUP BY 1, 2
)
SELECT u.USAGE_DATE, u.MONTH_START, u.ROAMING_COUNTRY, u.LINES_WITH_USAGE, COALESCE(r.LINES, 0), GREATEST(u.LINES_WITH_USAGE - COALESCE(r.LINES, 0), 0)
FROM SID_ANALYTICS.SEMANTIC.FCT_USAGE_DAY u
JOIN outside o ON o.COUNTRY = u.ROAMING_COUNTRY
LEFT JOIN rated r ON r.USAGE_DATE = u.USAGE_DATE AND r.COUNTRY = u.ROAMING_COUNTRY
WHERE u.SERVICE_CODE = 'MOBILE' AND u.MONTH_START IS NOT NULL;
