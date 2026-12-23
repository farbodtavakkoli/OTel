-- =============================================================================
-- SnowTelco world model, part 4b: digital profile. Who has a SnowTelco account (the
-- customer area on the web and the App Snow) and since when, how they sign in, and who
-- takes electronic invoices instead of paper.
-- Every later layer that puts an event on a digital channel reads this profile: disputes
-- (71), consent changes (75), care contacts (80), orders and carts (85) and loyalty
-- rewards (88) use the app, chat, the web or e-mail only for customers who have adopted
-- them by that date (an online order by a customer without an account opens one that
-- day: 85). The activity itself (sessions, chats, e-invoice e-mails) is built after the
-- calendar fix-ups, in 02_world_96_digital.
-- Adoption follows age as in INE's ICT survey: internet banking by age group, 2025
-- (REF_USAGE_BENCHMARK internet_banking_pct_age_*), the closest published measure of
-- managing a service account online, scaled to SnowTelco's targets (W_DIGITAL_TARGET).
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Targets (decisions of 2026-11-27): 60% of persons with an account at the end of the
-- window; e-invoices on 80% of 2025 bills, like MEO (80.04% in 2025, Sustainability Report
-- 2025; NOS 83% in 2023); the virtual assistant resolves 45% of chats without an agent.
CREATE OR REPLACE TABLE W_DIGITAL_TARGET AS
SELECT column1::VARCHAR AS K, column2::FLOAT AS V FROM VALUES
  ('ACCOUNT_SHARE_RES', 0.60),     -- active residential customers and sole traders with an account
  ('ACCOUNT_SHARE_ORG', 0.88),     -- active companies and public bodies with a business-portal user (est.)
  ('PRE_WINDOW_SHARE', 0.85),      -- existing customers' accounts already open in Oct 2024 (est.)
  ('ONLINE_SIGNUP_RES', 0.26),     -- SnowTelco residential sign-ups made online (as in the orders layer before)
  ('ONLINE_SIGNUP_FLOCO', 0.90),   -- Floco sign-ups made online, the rest by telesales (as before)
  ('EINVOICE_SHARE', 0.80),        -- postpaid customers on electronic invoices among those active on 31 Dec 2025
  ('ASSISTANT_RESOLVED', 0.45),    -- chats the virtual assistant resolves without an agent (02_world_96)
  ('EINVOICE_DISCOUNT_EUR', 1.00), -- monthly discount incl. VAT while on e-invoice, as MEO, NOS and Vodafone give
  -- Routine care contacts by channel (02_world_80), as before this layer (est.); the support
  -- line takes the rest. Each channel goes only to customers who can use it that day.
  ('CARE_APP', 0.22), ('CARE_SHOP', 0.14), ('CARE_CHAT', 0.08), ('CARE_EMAIL', 0.04),
  -- Orders placed online, by order type (02_world_85), as before this layer: plan changes,
  -- add-ons and cancellations of residential customers who are not on Floco.
  ('ONLINE_ALTERACAO', 0.45), ('ONLINE_ADICAO', 0.50), ('ONLINE_CESSACAO', 0.30), ('ONLINE_ADESAO_EXISTING', 0.26),
  ('CART_SHARE', 0.06);            -- non-responding campaign contacts who build an online cart (as before)

-- One row per customer (DIGITAL_N = CUST_N); REG_DATE is NULL for customers who never
-- opened an account. The account belongs to the holder, or for a company or public body to
-- its contact person, who acts for the organisation's customer role.
CREATE OR REPLACE TABLE W_DIGITAL_ID AS
WITH eb AS (
  SELECT REPLACE(METRIC, 'internet_banking_pct_age_', '') AS BAND, VALUE / 100 AS EBANK
  FROM REF_USAGE_BENCHMARK WHERE METRIC LIKE 'internet_banking_pct_age_%' AND PERIOD = '2025'
), ebw AS (
  SELECT MAX(IFF(BAND = '25_34', EBANK, NULL)) AS E25, MAX(IFF(BAND = '35_44', EBANK, NULL)) AS E35,
         MAX(IFF(BAND = '45_54', EBANK, NULL)) AS E45, MAX(IFF(BAND = '55_64', EBANK, NULL)) AS E55,
         MAX(IFF(BAND = '65_74', EBANK, NULL)) AS E65
  FROM eb
), floco AS (
  -- Floco customers from sign-up; SnowTelco customers who moved to a Floco plan, from the day
  -- the Floco subscription started (a planned move after the customer left never happened).
  SELECT CUST_N, MIN(FLOCO_FROM) AS FLOCO_FROM, BOOLOR_AGG(IS_BRAND) AS FLOCO_BRAND FROM (
    SELECT c.CUST_N, c.SALE_DATE AS FLOCO_FROM, TRUE AS IS_BRAND FROM W_CUSTOMER c WHERE c.BRAND = 'Floco'
    UNION ALL
    SELECT s.CUST_N, s.START_DATE, FALSE FROM W_SUBSCRIPTION s JOIN W_CUSTOMER c ON c.CUST_N = s.CUST_N
    WHERE s.OFFER_CODE LIKE 'FL_%' AND c.BRAND <> 'Floco')
  GROUP BY 1
), os AS (
  -- The operating system of the customer's handset, where SnowTelco sold one.
  SELECT l.CUST_N, MIN(r.OS) AS OS
  FROM W_DEVICE d JOIN W_LINE l ON l.LINE_N = d.LINE_N JOIN REF_HANDSET r ON r.BRAND = d.BRAND AND r.MODEL = d.MODEL
  WHERE d.DEVICE_TYPE = 'HANDSET' GROUP BY 1
), c AS (
  SELECT c.CUST_N, c.IS_NEW, c.CUST_TYPE, c.IS_BUSINESS, c.IS_ORGANIZATION, c.ACQ_DATE, c.SALE_DATE,
         pe.PERSON_N, i.HAS_EMAIL, i.CONTACT_MOBILE, sn.PHONE_NUMBER IS NOT NULL AS OWN_MOBILE, t.URBANITY, cl.CHURN_DATE,
         f.FLOCO_FROM, COALESCE(f.FLOCO_BRAND, FALSE) AS FLOCO_BRAND, o.OS AS HANDSET_OS,
         FLOOR(DATEDIFF(day, pe.BIRTH_DATE, (SELECT END_DATE FROM W_PARAM)) / 365.25) AS AGE_END,
         COALESCE(cl.CHURN_DATE, '9999-12-31') > (SELECT END_DATE FROM W_PARAM) AS ACTIVE_AT_END
  FROM W_CUSTOMER c
  JOIN W_CUST_LIFE cl ON cl.CUST_N = c.CUST_N
  JOIN W_CUST_TRAIT t ON t.CUST_N = c.CUST_N
  JOIN W_PERSON pe ON pe.PERSON_N = IFF(c.IS_ORGANIZATION, 5000000 + c.CUST_N, c.CUST_N)
  JOIN W_PERSON_ID i ON i.PERSON_N = pe.PERSON_N
  LEFT JOIN W_NUMBER sn ON sn.PHONE_NUMBER = i.CONTACT_MOBILE   -- the sign-in mobile is a SnowTelco number
  LEFT JOIN floco f ON f.CUST_N = c.CUST_N
  LEFT JOIN os o ON o.CUST_N = c.CUST_N
), a AS (
  -- Affinity before calibration: INE's internet-banking share for the holder's age group;
  -- holders under 25 manage their contract like 25-34s, and over-75s are put at 35% of the
  -- 65-74 rate, as INE does not survey them (est.). Prepaid cards register less (0.65),
  -- mobile-only plans a little more (1.05), towns more than the countryside (0.9-1.1), and
  -- a holder without an e-mail address half as often (est.).
  SELECT c.*,
         CASE WHEN c.FLOCO_FROM IS NOT NULL THEN 1
              WHEN c.IS_ORGANIZATION THEN IFF(c.CUST_TYPE = 'SME', 0.85, 0.95)
              ELSE COALESCE(CASE WHEN c.AGE_END < 35 THEN w.E25 WHEN c.AGE_END < 45 THEN w.E35 WHEN c.AGE_END < 55 THEN w.E45
                                 WHEN c.AGE_END < 65 THEN w.E55 WHEN c.AGE_END < 75 THEN w.E65 ELSE 0.35 * w.E65 END, 0)
                   * CASE c.CUST_TYPE WHEN 'RES_PREPAID' THEN 0.65 WHEN 'RES_MOBILE' THEN 1.05 ELSE 1.0 END
                   * (0.9 + 0.2 * c.URBANITY) * IFF(c.HAS_EMAIL, 1.0, 0.5)
         END AS AFFINITY
  FROM c CROSS JOIN ebw w
), k AS (
  -- Scale factors so the active base meets the targets (Floco customers always have an account).
  SELECT ((SELECT V FROM W_DIGITAL_TARGET WHERE K = 'ACCOUNT_SHARE_RES') * COUNT_IF(NOT IS_ORGANIZATION)
            - COUNT_IF(NOT IS_ORGANIZATION AND FLOCO_FROM IS NOT NULL))
           / NULLIF(SUM((IFF(NOT IS_ORGANIZATION AND FLOCO_FROM IS NULL, AFFINITY, 0))::NUMBER(38,12))::FLOAT, 0) AS K_RES,
         (SELECT V FROM W_DIGITAL_TARGET WHERE K = 'ACCOUNT_SHARE_ORG') * COUNT_IF(IS_ORGANIZATION)
           / NULLIF(SUM((IFF(IS_ORGANIZATION, AFFINITY, 0))::NUMBER(38,12))::FLOAT, 0) AS K_ORG
  FROM a WHERE ACTIVE_AT_END
), e AS (
  SELECT a.*,
         a.FLOCO_FROM IS NOT NULL OR SYN_U(a.CUST_N, 'dreg') < LEAST(0.97, a.AFFINITY * IFF(a.IS_ORGANIZATION, k.K_ORG, k.K_RES)) AS ADOPTER
  FROM a CROSS JOIN k
), os_k AS (
  -- Online sign-ups go to adopters, more to those with higher affinity, keeping the share of
  -- SnowTelco residential sign-ups made online where the orders layer had it (26%).
  SELECT (SELECT V FROM W_DIGITAL_TARGET WHERE K = 'ONLINE_SIGNUP_RES') * COUNT(*) / NULLIF(SUM((IFF(ADOPTER, AFFINITY, 0))::NUMBER(38,12))::FLOAT, 0) AS K_OS
  FROM e WHERE IS_NEW AND NOT IS_BUSINESS AND NOT FLOCO_BRAND
), s AS (
  SELECT e.*,
         e.IS_NEW AND NOT e.IS_BUSINESS AND IFF(e.FLOCO_BRAND,
             SYN_U(e.CUST_N, 'osign') < (SELECT V FROM W_DIGITAL_TARGET WHERE K = 'ONLINE_SIGNUP_FLOCO'),
             e.ADOPTER AND SYN_U(e.CUST_N, 'osign') < LEAST(0.95, e.AFFINITY * os_k.K_OS)) AS ONLINE_SIGNUP
  FROM e CROSS JOIN os_k
), r AS (
  SELECT s.*,
         CASE
           WHEN NOT s.ADOPTER THEN NULL
           -- Floco customers and online sign-ups open the account while signing up.
           WHEN s.FLOCO_BRAND OR s.ONLINE_SIGNUP THEN s.SALE_DATE
           -- Other new customers: in the shop or on the phone at sign-up (35%), or later on their own (est.).
           WHEN s.IS_NEW THEN IFF(SYN_U(s.CUST_N, 'regnow') < 0.35, s.SALE_DATE,
                                  DATEADD(day, CEIL(-LN(1 - SYN_U(s.CUST_N, 'regd')) * 40)::INT, s.SALE_DATE))
           -- Existing customers: most accounts already open before the window, the rest during it.
           WHEN SYN_U(s.CUST_N, 'regpre') < (SELECT V FROM W_DIGITAL_TARGET WHERE K = 'PRE_WINDOW_SHARE')
             THEN DATEADD(day, FLOOR(SYN_U(s.CUST_N, 'regpd') * DATEDIFF(day, GREATEST(s.ACQ_DATE, '2014-01-01'), (SELECT START_DATE FROM W_PARAM)))::INT,
                          GREATEST(s.ACQ_DATE, '2014-01-01'))
           ELSE DATEADD(day, FLOOR(SYN_U(s.CUST_N, 'regwd') * DATEDIFF(day, (SELECT START_DATE FROM W_PARAM), (SELECT END_DATE FROM W_PARAM)))::INT,
                        (SELECT START_DATE FROM W_PARAM))
         END AS REG_DRAW
  FROM s
), v AS (
  -- A move to Floco (a digital-only brand) comes with an account at the latest that day;
  -- no account opens after the customer left or after the last day of data.
  SELECT r.*,
         IFF(r.FLOCO_FROM IS NOT NULL, LEAST(COALESCE(r.REG_DRAW, r.FLOCO_FROM), r.FLOCO_FROM), r.REG_DRAW) AS REG_DATE0
  FROM r
), app AS (
  -- The App Snow (est.): 92% of account holders under 35, 85% at 35-54, 72% at 55-64, 55% from
  -- 65; Floco is an app brand; business users mostly work in the web portal (45%).
  SELECT v.*,
         IFF(v.REG_DATE0 < COALESCE(v.CHURN_DATE, '9999-12-31') AND v.REG_DATE0 <= (SELECT END_DATE FROM W_PARAM), v.REG_DATE0, NULL) AS REG_DATE,
         v.FLOCO_FROM IS NOT NULL OR SYN_U(v.CUST_N, 'app') <
           CASE WHEN v.IS_ORGANIZATION THEN 0.45 WHEN v.AGE_END < 35 THEN 0.92 WHEN v.AGE_END < 55 THEN 0.85
                WHEN v.AGE_END < 65 THEN 0.72 ELSE 0.55 END AS WANTS_APP
  FROM v
)
SELECT app.CUST_N AS DIGITAL_N, app.CUST_N, app.PERSON_N, app.CUST_TYPE, app.IS_ORGANIZATION, app.AFFINITY,
       app.FLOCO_FROM, app.ONLINE_SIGNUP, app.REG_DATE,
       CASE WHEN app.REG_DATE IS NULL THEN NULL
            WHEN app.ONLINE_SIGNUP THEN 'Adesão online'
            WHEN app.FLOCO_FROM IS NOT NULL AND NOT app.FLOCO_BRAND AND app.REG_DATE = app.FLOCO_FROM THEN 'Mudança para Floco'
            WHEN app.IS_NEW AND app.REG_DATE = app.SALE_DATE THEN 'Registo no ato da adesão'
            WHEN app.WANTS_APP AND SYN_U(app.CUST_N, 'regrt') < 0.6 THEN 'Registo na App Snow'   -- app users who registered in the app, not on the web (est.)
            ELSE 'Registo na área de cliente' END::VARCHAR AS REG_ROUTE,
       -- Sign-in name: the e-mail address, or the mobile number for holders without one.
       IFF(app.HAS_EMAIL, 'E-mail', 'Telemóvel')::VARCHAR AS LOGIN_KIND,
       -- The app from registration (60%, always when the account was opened in it) or installed
       -- some months later (est.); Floco from day one.
       IFF(app.REG_DATE IS NOT NULL AND app.WANTS_APP,
           IFF(app.FLOCO_FROM IS NOT NULL OR REG_ROUTE = 'Registo na App Snow' OR SYN_U(app.CUST_N, 'appd') < 0.6, app.REG_DATE,
               DATEADD(day, CEIL(-LN(1 - SYN_U(app.CUST_N, 'appd2')) * 120)::INT, app.REG_DATE)), NULL) AS APP_FROM0,
       COALESCE(app.HANDSET_OS, IFF(SYN_U(app.CUST_N, 'aos') < 0.70, 'Android', 'iOS'))::VARCHAR AS APP_OS,   -- Android 70% otherwise (est.)
       app.HAS_EMAIL, app.CONTACT_MOBILE, app.OWN_MOBILE,
       app.CHURN_DATE AS APP_TO,
       DATEADD(day, 90, app.CHURN_DATE) AS WEB_TO   -- bills stay downloadable 90 days after leaving (est.)
FROM app;

-- The app within the customer's time with SnowTelco and the data; biometrics (fingerprint
-- or face) for 60% of app users, a few weeks after installing, from 2017 (est.); automatic
-- sign-in over SnowTelco's mobile network when the sign-in mobile is a SnowTelco line;
-- sign-in with a Google or Apple account for 6% of account holders (est.).
ALTER TABLE W_DIGITAL_ID ADD COLUMN APP_FROM DATE, BIOMETRIC_FROM DATE, NETWORK_LOGIN BOOLEAN, SSO_PROVIDER VARCHAR;
UPDATE W_DIGITAL_ID SET
  APP_FROM = IFF(APP_FROM0 < COALESCE(APP_TO, '9999-12-31') AND APP_FROM0 <= (SELECT END_DATE FROM W_PARAM), APP_FROM0, NULL);
UPDATE W_DIGITAL_ID SET
  BIOMETRIC_FROM = IFF(APP_FROM IS NOT NULL AND SYN_U(DIGITAL_N, 'bio') < 0.60,
                       DATEADD(day, CEIL(-LN(1 - SYN_U(DIGITAL_N, 'biod')) * 30)::INT, GREATEST(APP_FROM, '2017-01-01')), NULL),
  NETWORK_LOGIN = APP_FROM IS NOT NULL AND OWN_MOBILE,
  SSO_PROVIDER = IFF(REG_DATE IS NOT NULL AND SYN_U(DIGITAL_N, 'sso') < 0.06,
                     IFF(APP_OS = 'iOS' AND SYN_U(DIGITAL_N, 'ssop') < 0.6, 'Apple', 'Google'), NULL);
UPDATE W_DIGITAL_ID SET BIOMETRIC_FROM = NULL
WHERE BIOMETRIC_FROM >= COALESCE(APP_TO, '9999-12-31') OR BIOMETRIC_FROM > (SELECT END_DATE FROM W_PARAM);

-- Electronic invoices, for postpaid customers (prepaid cards have no bills). The customer
-- must accept them (CIVA art. 36.º n.º 10; REF_DIGITAL_RULE EINVOICE_REQUIRES_ACCEPTANCE),
-- so EINV_FROM is the day they did; paper stays free (PAPER_BILL_FREE_OF_CHARGE), so the
-- others keep it. Public bodies receive structured invoices (CIUS-PT) from the day large
-- suppliers had to send them (PUBLIC_EINVOICE_MANDATORY_LARGE_FROM); Floco bills are
-- electronic from the start. Customers with an account take them 95% of the time (est.);
-- for customers without one the chance follows their digital affinity (the INE age curve
-- above), scaled so that 80% of the bills at the end of 2025 are electronic, the adoption
-- MEO had reached in 2025 (each customer weighted by their billing accounts, as cost
-- centres bill apart; fixed-point steps for the 95% cap). New customers choose at sign-up,
-- as the contract asks; existing customers mostly switched before the window, 15% during
-- it (est.). The medium is the e-mail address, or the customer area and app for account
-- holders without one.
CREATE OR REPLACE TABLE W_EINVOICE AS
WITH cc AS (SELECT CUST_N, COUNT(*) AS N FROM W_ORG WHERE ORG_UNIT_TYPE = 'COST_CENTRE' GROUP BY 1),
c AS (
  SELECT d.*, cu.IS_NEW, cu.ACQ_DATE, cu.SALE_DATE, 1 + COALESCE(cc.N, 0) AS W,
         cu.ACQ_DATE <= '2025-12-31' AND COALESCE(d.APP_TO, '9999-12-31') > '2025-12-31' AS ACTIVE_END_2025,
         d.CUST_TYPE = 'PUB' OR d.FLOCO_FROM IS NOT NULL AS ALWAYS,
         d.HAS_EMAIL OR d.APP_FROM IS NOT NULL AS CAN,
         -- Chance that an adopter's switch date falls by 31 Dec 2025: new customers at sign-up;
         -- existing ones 85% before the window plus 15% spread over it (456 of 783 days).
         IFF(cu.IS_NEW, 1, 0.85 + 0.15 * 456 / 783) AS F_BY
  FROM W_DIGITAL_ID d JOIN W_CUSTOMER cu ON cu.CUST_N = d.CUST_N LEFT JOIN cc ON cc.CUST_N = d.CUST_N
  WHERE d.CUST_TYPE <> 'RES_PREPAID'
), need AS (
  -- Weighted e-invoices still needed from customers without an account, end of 2025.
  SELECT (SELECT V FROM W_DIGITAL_TARGET WHERE K = 'EINVOICE_SHARE') * SUM(W)
           - SUM(IFF(ALWAYS AND (CUST_TYPE = 'PUB' OR FLOCO_FROM <= '2025-12-31'), W, 0))
           - 0.95 * SUM(IFF(NOT ALWAYS AND CAN AND REG_DATE IS NOT NULL, W * F_BY, 0)) AS NEED
  FROM c WHERE ACTIVE_END_2025
), grp AS (
  SELECT ROUND(AFFINITY, 3) AS AFF, SUM(W * F_BY) AS WS FROM c
  WHERE ACTIVE_END_2025 AND NOT ALWAYS AND CAN AND REG_DATE IS NULL GROUP BY 1
), k0 AS (
  SELECT MAX(n.NEED) AS NEED, GREATEST(0, MAX(n.NEED)) / NULLIF(SUM((g.WS * g.AFF)::NUMBER(38,12))::FLOAT, 0) AS K FROM need n CROSS JOIN grp g
-- Fixed-point steps K <- K * NEED / S(K), S(K) = sum of W * min(0.95, K * affinity): S is
-- concave, so the steps rise to the solution without overshooting it.
), k1 AS (SELECT k.NEED, k.K * k.NEED / NULLIF(SUM((g.WS * LEAST(0.95, k.K * g.AFF))::NUMBER(38,12))::FLOAT, 0) AS K FROM k0 k CROSS JOIN grp g GROUP BY 1, k.K),
   k2 AS (SELECT k.NEED, k.K * k.NEED / NULLIF(SUM((g.WS * LEAST(0.95, k.K * g.AFF))::NUMBER(38,12))::FLOAT, 0) AS K FROM k1 k CROSS JOIN grp g GROUP BY 1, k.K),
   k3 AS (SELECT k.NEED, k.K * k.NEED / NULLIF(SUM((g.WS * LEAST(0.95, k.K * g.AFF))::NUMBER(38,12))::FLOAT, 0) AS K FROM k2 k CROSS JOIN grp g GROUP BY 1, k.K),
   k4 AS (SELECT k.NEED, k.K * k.NEED / NULLIF(SUM((g.WS * LEAST(0.95, k.K * g.AFF))::NUMBER(38,12))::FLOAT, 0) AS K FROM k3 k CROSS JOIN grp g GROUP BY 1, k.K),
   k AS (SELECT k.K * k.NEED / NULLIF(SUM((g.WS * LEAST(0.95, k.K * g.AFF))::NUMBER(38,12))::FLOAT, 0) AS K FROM k4 k CROSS JOIN grp g GROUP BY k.NEED, k.K
), x AS (
  SELECT c.*,
         CASE WHEN c.CUST_TYPE = 'PUB'
                THEN GREATEST(c.ACQ_DATE, (SELECT TO_DATE(MAX(VALUE)::INT::VARCHAR, 'YYYYMMDD') FROM REF_DIGITAL_RULE
                                           WHERE RULE_CODE = 'PUBLIC_EINVOICE_MANDATORY_LARGE_FROM'))
              WHEN c.FLOCO_FROM IS NOT NULL THEN c.FLOCO_FROM
              WHEN NOT c.CAN OR SYN_U(c.DIGITAL_N, 'einv') >= IFF(c.REG_DATE IS NOT NULL, 0.95, LEAST(0.95, k.K * c.AFFINITY)) THEN NULL
              WHEN c.IS_NEW THEN c.SALE_DATE
              WHEN SYN_U(c.DIGITAL_N, 'einvw') < 0.85   -- 85% switched before the window, 15% during it (est.)
                THEN DATEADD(day, FLOOR(SYN_U(c.DIGITAL_N, 'einvpd') * DATEDIFF(day, GREATEST(c.ACQ_DATE, '2014-01-01'), (SELECT START_DATE FROM W_PARAM)))::INT,
                             GREATEST(c.ACQ_DATE, '2014-01-01'))
              ELSE DATEADD(day, FLOOR(SYN_U(c.DIGITAL_N, 'einvwd') * DATEDIFF(day, (SELECT START_DATE FROM W_PARAM), (SELECT END_DATE FROM W_PARAM)))::INT,
                           (SELECT START_DATE FROM W_PARAM))
         END AS EINV_DRAW
  FROM c CROSS JOIN k
)
SELECT x.CUST_N, x.DIGITAL_N,
       IFF(x.EINV_DRAW < COALESCE(x.APP_TO, '9999-12-31') AND x.EINV_DRAW <= (SELECT END_DATE FROM W_PARAM), x.EINV_DRAW, NULL) AS EINV_FROM,
       CASE WHEN x.CUST_TYPE = 'PUB' THEN 'CIUS_PT' WHEN x.HAS_EMAIL THEN 'EMAIL' ELSE 'APP' END::VARCHAR AS MEDIUM
FROM x;
-- The app medium needs the app on the day the customer accepted.
UPDATE W_EINVOICE e SET EINV_FROM = GREATEST(e.EINV_FROM, d.APP_FROM)
FROM W_DIGITAL_ID d WHERE d.DIGITAL_N = e.DIGITAL_N AND e.MEDIUM = 'APP' AND e.EINV_FROM IS NOT NULL;
UPDATE W_EINVOICE SET EINV_FROM = NULL WHERE EINV_FROM > (SELECT END_DATE FROM W_PARAM);

SELECT CASE
         WHEN (SELECT COUNT(*) FROM W_DIGITAL_ID) <> (SELECT COUNT(*) FROM W_CUSTOMER)
           THEN 'CHECK FAILED (digital profile): ' || (SELECT COUNT(*) FROM W_DIGITAL_ID) || ' profiles for ' || (SELECT COUNT(*) FROM W_CUSTOMER) || ' customers'
         WHEN (SELECT COUNT(*) FROM REF_USAGE_BENCHMARK WHERE METRIC LIKE 'internet_banking_pct_age_%' AND PERIOD = '2025') < 5
           THEN 'CHECK FAILED (digital profile): INE internet-banking shares by age missing from REF_USAGE_BENCHMARK'
         WHEN COUNT_IF(FLOCO_FROM < COALESCE(APP_TO, '9999-12-31') AND FLOCO_FROM <= (SELECT END_DATE FROM W_PARAM)
                       AND (REG_DATE IS NULL OR REG_DATE > FLOCO_FROM)) > 0
           THEN 'CHECK FAILED (digital profile): Floco customers without an account'
         WHEN COUNT_IF(APP_FROM < REG_DATE OR (APP_FROM IS NOT NULL AND REG_DATE IS NULL) OR BIOMETRIC_FROM < APP_FROM
                       OR (BIOMETRIC_FROM IS NOT NULL AND APP_FROM IS NULL)) > 0
           THEN 'CHECK FAILED (digital profile): app or biometrics before the account'
         WHEN (SELECT COUNT(*) FROM W_DIGITAL_ID d JOIN W_CUSTOMER c ON c.CUST_N = d.CUST_N WHERE d.REG_DATE < COALESCE(c.SALE_DATE, c.ACQ_DATE)) > 0
           THEN 'CHECK FAILED (digital profile): accounts opened before the customer signed up'
         WHEN (SELECT COUNT(*) FROM W_EINVOICE e JOIN W_DIGITAL_ID d ON d.DIGITAL_N = e.DIGITAL_N
               WHERE e.EINV_FROM IS NOT NULL AND (e.MEDIUM = 'EMAIL' AND NOT d.HAS_EMAIL OR e.MEDIUM = 'APP' AND (d.APP_FROM IS NULL OR d.APP_FROM > e.EINV_FROM))) > 0
           THEN 'CHECK FAILED (digital profile): e-invoices without an e-mail address or the app'
         ELSE 'digital profile OK: ' || COUNT_IF(REG_DATE IS NOT NULL) || ' accounts (' || COUNT_IF(APP_FROM IS NOT NULL) || ' with the app); active at the end: '
              || ROUND(100 * COUNT_IF(REG_DATE IS NOT NULL AND COALESCE(APP_TO, '9999-12-31') > (SELECT END_DATE FROM W_PARAM) AND NOT IS_ORGANIZATION)
                   / NULLIF(COUNT_IF(COALESCE(APP_TO, '9999-12-31') > (SELECT END_DATE FROM W_PARAM) AND NOT IS_ORGANIZATION), 0), 1) || '% of persons, '
              || ROUND(100 * COUNT_IF(REG_DATE IS NOT NULL AND COALESCE(APP_TO, '9999-12-31') > (SELECT END_DATE FROM W_PARAM) AND IS_ORGANIZATION)
                   / NULLIF(COUNT_IF(COALESCE(APP_TO, '9999-12-31') > (SELECT END_DATE FROM W_PARAM) AND IS_ORGANIZATION), 0), 1) || '% of organisations; '
              || COUNT_IF(ONLINE_SIGNUP) || ' online sign-ups; e-invoice: '
              || (SELECT ROUND(100 * COUNT_IF(e.EINV_FROM IS NOT NULL) / NULLIF(COUNT(*), 0), 1) FROM W_EINVOICE e JOIN W_DIGITAL_ID d ON d.DIGITAL_N = e.DIGITAL_N
                  WHERE COALESCE(d.APP_TO, '9999-12-31') > (SELECT END_DATE FROM W_PARAM)) || '% of active postpaid customers'
       END
FROM W_DIGITAL_ID;
