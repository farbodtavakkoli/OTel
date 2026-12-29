-- =============================================================================
-- SnowTelco world model, part 7b: GDPR (RGPD) consents. Four purposes per customer:
-- e-mail, SMS and phone marketing, and profiling (usage analysis for offers).
-- The choices and the ~4% later changes of mind are drawn before churn
-- (02_world_30_subscriptions.sql, W_CONSENT_BASE), because the campaign plan reaches
-- customers only through a channel they consented to. Here a change dated on or after
-- the day the customer left is removed (it never happened), and each remaining change
-- gets where it was made (in the app, the customer area, a shop or by phone, by digital
-- profile: 02_world_45). Opt-outs that follow a campaign contact are added by the
-- engagement layer (02_world_80).
-- Consent rates (est., in line with European telco opt-in levels): e-mail ~50% of
-- customers with an address, SMS ~42%, phone ~27%, profiling ~38%.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

UPDATE W_CONSENT_BASE b SET CHANGE_DATE = NULL
FROM W_CUST_LIFE l
WHERE l.CUST_N = b.CUST_N AND b.CHANGE_DATE >= l.CHURN_DATE;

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

SELECT IFF(COUNT_IF(b.CHANGE_DATE >= l.CHURN_DATE) > 0,
           'CHECK FAILED (consent): ' || COUNT_IF(b.CHANGE_DATE >= l.CHURN_DATE) || ' consent changes after the customer left',
           'consent OK: ' || COUNT(DISTINCT b.CUST_N) || ' customers; given at sign-up: e-mail ' || ROUND(100 * AVG(IFF(b.PURPOSE_K = 1, b.INITIAL_GIVEN::INT, NULL)), 1)
           || '%, SMS ' || ROUND(100 * AVG(IFF(b.PURPOSE_K = 2, b.INITIAL_GIVEN::INT, NULL)), 1) || '%, phone '
           || ROUND(100 * AVG(IFF(b.PURPOSE_K = 3, b.INITIAL_GIVEN::INT, NULL)), 1) || '%, profiling '
           || ROUND(100 * AVG(IFF(b.PURPOSE_K = 4, b.INITIAL_GIVEN::INT, NULL)), 1) || '%; later changes ' || COUNT(b.CHANGE_DATE))
FROM W_CONSENT_BASE b JOIN W_CUST_LIFE l ON l.CUST_N = b.CUST_N;
