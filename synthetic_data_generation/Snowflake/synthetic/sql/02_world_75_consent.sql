-- =============================================================================
-- SnowTelco world model, part 7b: GDPR (RGPD) consents. Four purposes per customer:
-- e-mail, SMS and phone marketing, and profiling (usage analysis for offers).
-- The choice is recorded at sign-up (customers older than the GDPR re-confirmed in
-- spring 2018); ~4% change their mind during the window (in the app, the customer area,
-- a shop or by phone, by digital profile: 02_world_45). Opt-outs that
-- follow a campaign contact are added by the engagement layer, which only contacts
-- customers through a channel they consented to.
-- Consent rates (est., in line with European telco opt-in levels): e-mail ~50% of
-- customers with an address, SMS ~42%, phone ~27%, profiling ~38%.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

CREATE OR REPLACE TABLE W_CONSENT_PURPOSE AS
SELECT column1 AS PURPOSE_K, column2 AS PURPOSE, column3 AS CHANNEL, column4 AS DESCRIPTION
FROM VALUES
  (1, 'Marketing por e-mail', 'E-mail', 'Envio de ofertas e novidades por e-mail'),
  (2, 'Marketing por SMS', 'SMS', 'Envio de ofertas e novidades por SMS'),
  (3, 'Marketing por telefone', 'Telemarketing', 'Contacto telefónico com ofertas comerciais'),
  (4, 'Definição de perfis', NULL, 'Análise de consumos e utilização para personalizar ofertas');

CREATE OR REPLACE TABLE W_CONSENT_BASE AS
WITH c AS (
  SELECT c.CUST_N, c.ACQ_DATE, c.IS_ORGANIZATION, c.AGE_AT_START, cl.CHURN_DATE, i.HAS_EMAIL,
         -- Customers from before the GDPR confirmed their choices in the spring 2018 re-permission campaign.
         IFF(c.ACQ_DATE < '2018-05-25', GREATEST(c.ACQ_DATE, DATEADD(day, -FLOOR(SYN_U(c.CUST_N, 'gdpr') * 80)::INT, '2018-05-25'::DATE)),
             c.ACQ_DATE) AS CONSENT_DATE,
         IFF(c.ACQ_DATE < '2018-03-01', 'Renovação de consentimentos RGPD (2018)', 'Contrato de adesão')::VARCHAR AS CONSENT_SOURCE
  FROM W_CUSTOMER c
  JOIN W_CUST_LIFE cl ON cl.CUST_N = c.CUST_N
  JOIN W_PERSON_ID i ON i.PERSON_N = IFF(c.IS_ORGANIZATION, 5000000 + c.CUST_N, c.CUST_N)
), x AS (
  SELECT c.*, p.PURPOSE_K, p.CHANNEL,
         CASE p.PURPOSE_K
           WHEN 1 THEN c.HAS_EMAIL AND SYN_U2(c.CUST_N, 1, 'consent') < IFF(c.IS_ORGANIZATION, 0.62, 0.50 + IFF(c.AGE_AT_START < 40, 0.06, 0))
           WHEN 2 THEN SYN_U2(c.CUST_N, 2, 'consent') < IFF(c.IS_ORGANIZATION, 0.30, 0.42 + IFF(c.AGE_AT_START < 40, 0.05, 0))
           WHEN 3 THEN SYN_U2(c.CUST_N, 3, 'consent') < IFF(c.IS_ORGANIZATION, 0.45, 0.25 + IFF(c.AGE_AT_START > 60, 0.06, 0))
           ELSE SYN_U2(c.CUST_N, 4, 'consent') < IFF(c.IS_ORGANIZATION, 0.30, 0.38)
         END AS INITIAL_GIVEN,
         -- A later change of mind during the window for ~4% of customer-purposes (where: below).
         GREATEST(DATEADD(day, 1, c.CONSENT_DATE), (SELECT START_DATE FROM W_PARAM)) AS CHANGE_FROM,
         LEAST(COALESCE(c.CHURN_DATE, '9999-12-31'), (SELECT END_DATE FROM W_PARAM)) AS CHANGE_TO
  FROM c CROSS JOIN W_CONSENT_PURPOSE p
)
SELECT x.CUST_N, x.PURPOSE_K, x.CHANNEL, x.CONSENT_DATE, x.CONSENT_SOURCE, x.INITIAL_GIVEN,
       IFF(SYN_U2(x.CUST_N, x.PURPOSE_K, 'cchg') < 0.04 AND x.CHANGE_FROM < x.CHANGE_TO
             AND (x.PURPOSE_K <> 1 OR x.HAS_EMAIL),
           DATEADD(day, FLOOR(SYN_U2(x.CUST_N, x.PURPOSE_K, 'cchgd') * DATEDIFF(day, x.CHANGE_FROM, x.CHANGE_TO))::INT, x.CHANGE_FROM),
           NULL) AS CHANGE_DATE,
       NOT x.INITIAL_GIVEN AS CHANGE_TO_GIVEN,
       NULL::VARCHAR AS CHANGE_SOURCE
FROM x;

-- Where the change was made (est.): Floco customers in the App Snow (a digital-only brand),
-- other app users there too (85%, else a shop), other account holders in the customer area
-- (75%, else a shop), customers without an account in a shop (70%) or on the support line
-- (02_world_45).
UPDATE W_CONSENT_BASE b
SET CHANGE_SOURCE = CASE
      WHEN d.FLOCO_FROM <= b.CHANGE_DATE THEN 'App Snow'
      WHEN d.APP_FROM <= b.CHANGE_DATE THEN IFF(SYN_U2(b.CUST_N, b.PURPOSE_K, 'cchgs') < 0.85, 'App Snow', 'Loja')
      WHEN d.REG_DATE <= b.CHANGE_DATE THEN IFF(SYN_U2(b.CUST_N, b.PURPOSE_K, 'cchgs') < 0.75, 'Área de cliente', 'Loja')
      ELSE IFF(SYN_U2(b.CUST_N, b.PURPOSE_K, 'cchgs') < 0.70, 'Loja', 'Linha de apoio') END
FROM W_DIGITAL_ID d
WHERE d.CUST_N = b.CUST_N AND b.CHANGE_DATE IS NOT NULL;

SELECT 'consent OK: ' || COUNT(DISTINCT CUST_N) || ' customers; given at sign-up: e-mail ' || ROUND(100 * AVG(IFF(PURPOSE_K = 1, INITIAL_GIVEN::INT, NULL)), 1)
       || '%, SMS ' || ROUND(100 * AVG(IFF(PURPOSE_K = 2, INITIAL_GIVEN::INT, NULL)), 1) || '%, phone '
       || ROUND(100 * AVG(IFF(PURPOSE_K = 3, INITIAL_GIVEN::INT, NULL)), 1) || '%, profiling '
       || ROUND(100 * AVG(IFF(PURPOSE_K = 4, INITIAL_GIVEN::INT, NULL)), 1) || '%; later changes ' || COUNT(CHANGE_DATE)
FROM W_CONSENT_BASE;
