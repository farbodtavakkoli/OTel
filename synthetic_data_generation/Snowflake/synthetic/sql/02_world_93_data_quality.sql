-- =============================================================================
-- SnowTelco world model, part 9.3: documented data-quality defects (Phase 4).
-- Everything before this file is the truth. This plan says what SnowTelco's systems
-- record wrongly, the way an operator's data goes wrong over twenty years and a BSS
-- migration: names and addresses keyed badly, contacts gone stale, people copied by a
-- shop system and by billing, leftovers of the 2019 migration, and roaming records billed
-- late (02_world_68/70). Each defect is one row of W_DQ_PLAN with its true and its recorded
-- value. The quality phase (build/synth/30_data_quality.sql, from loads/__init__.py)
-- applies them to SID and writes the answer key SID_RAW.SYNTH.KNOWN_DEFECT. Rates come from
-- dq_rules.csv (REF_DQ_RULE); a rate given for all records but possible only on some (a
-- name without accents cannot lose them) is drawn among those that can carry it.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

CREATE OR REPLACE TABLE W_DQ_RULE AS
SELECT MAX(IFF(RULE_CODE = 'DQ_NAME_UPPERCASE', VALUE, NULL)) / 100 AS NAME_UPPER,
       MAX(IFF(RULE_CODE = 'DQ_NAME_NO_ACCENTS', VALUE, NULL)) / 100 AS NAME_ACCENTS,
       MAX(IFF(RULE_CODE = 'DQ_NAME_TYPO', VALUE, NULL)) / 100 AS NAME_TYPO,
       MAX(IFF(RULE_CODE = 'DQ_NAME_SWAPPED', VALUE, NULL)) / 100 AS NAME_SWAP,
       MAX(IFF(RULE_CODE = 'DQ_STREET_ABBREVIATED', VALUE, NULL)) / 100 AS STREET_ABBR,
       MAX(IFF(RULE_CODE = 'DQ_DOOR_MISSING', VALUE, NULL)) / 100 AS DOOR_MISSING,
       MAX(IFF(RULE_CODE = 'DQ_POSTCODE_NO_SUFFIX', VALUE, NULL)) / 100 AS CP_NO_SUFFIX,
       MAX(IFF(RULE_CODE = 'DQ_POSTCODE_TRANSPOSED', VALUE, NULL)) / 100 AS CP_SWAP,
       MAX(IFF(RULE_CODE = 'DQ_LOCALITY_VARIANT', VALUE, NULL)) / 100 AS LOCALITY,
       MAX(IFF(RULE_CODE = 'DQ_LEGACY_UPPER_ASCII', VALUE, NULL)) / 100 AS LEGACY_UPPER,
       MAX(IFF(RULE_CODE = 'DQ_PLACEHOLDER_DOOR', VALUE, NULL)) / 100 AS PLACEHOLDER_DOOR,
       MAX(IFF(RULE_CODE = 'DQ_EMAIL_TYPO', VALUE, NULL)) / 100 AS EMAIL_TYPO,
       MAX(IFF(RULE_CODE = 'DQ_PHONE_RECYCLED', VALUE, NULL)) / 100 AS PHONE_RECYCLED,
       MAX(IFF(RULE_CODE = 'DQ_PHONE_GUARD_MONTHS', VALUE, NULL)) AS PHONE_GUARD_MONTHS,
       MAX(IFF(RULE_CODE = 'DQ_NIF_CHECK_DIGIT', VALUE, NULL)) / 100 AS NIF_DIGIT,
       MAX(IFF(RULE_CODE = 'DQ_DUPLICATE_SHOP', VALUE, NULL)) / 100 AS DUP_SHOP,
       MAX(IFF(RULE_CODE = 'DQ_DUPLICATE_BILLING', VALUE, NULL)) / 100 AS DUP_BILLING,
       MAX(IFF(RULE_CODE = 'DQ_DUPLICATE_TARGET', VALUE, NULL)) AS DUP_TARGET,
       TO_DATE(MAX(IFF(RULE_CODE = 'DQ_MIGRATION_DATE', VALUE, NULL))::INT::VARCHAR, 'YYYYMMDD') AS MIGRATION_DATE,
       MAX(IFF(RULE_CODE = 'DQ_LEGACY_ID_MALFORMED', VALUE, NULL)) / 100 AS LEGACY_ID_BAD,
       MAX(IFF(RULE_CODE = 'DQ_ORPHAN_ACCOUNTS', VALUE, NULL)) / 100 AS ORPHANS,
       MAX(IFF(RULE_CODE = 'DQ_LEGACY_TARIFFS', VALUE, NULL)) AS LEGACY_TARIFFS,
       MAX(IFF(RULE_CODE = 'DQ_PLACEHOLDER_BIRTH', VALUE, NULL)) / 100 AS PLACEHOLDER_BIRTH,
       MAX(IFF(RULE_CODE = 'DQ_LEGACY_STATUS', VALUE, NULL)) / 100 AS LEGACY_STATUS,
       MAX(IFF(RULE_CODE = 'DQ_NAME_ADDRESS_TARGET_LOW', VALUE, NULL)) AS TARGET_LOW,
       MAX(IFF(RULE_CODE = 'DQ_NAME_ADDRESS_TARGET_HIGH', VALUE, NULL)) AS TARGET_HIGH
FROM REF_DQ_RULE;

-- People with the name, tax number, mobile and e-mail SID holds for them (as loads/parties.py
-- writes them), and the customer they belong to.
CREATE OR REPLACE TABLE W_DQ_PERSON AS
SELECT p.PERSON_N, p.CUST_N, p.IS_CONTACT_PERSON, p.BIRTH_DATE, c.ACQ_DATE, c.IS_ORGANIZATION,
       c.ACQ_DATE < r.MIGRATION_DATE AS IS_MIGRATED,
       n.GIVEN1, n.FAMILY_FATHER,
       n.GIVEN1 || COALESCE(' ' || n.GIVEN2, '') || COALESCE(' ' || n.FAMILY_MOTHER, '') || ' ' || n.FAMILY_FATHER AS FULL_NAME,
       n.GIVEN1 || COALESCE(' ' || n.GIVEN2, '') AS GIVEN_NAMES,
       COALESCE(n.FAMILY_MOTHER || ' ', '') || n.FAMILY_FATHER AS FAMILY_NAMES,
       i.NIF, i.CONTACT_MOBILE, IFF(i.HAS_EMAIL, e.EMAIL_ADDRESS, NULL) AS EMAIL_ADDRESS
FROM W_PERSON p
JOIN W_PERSON_NAME n ON n.PERSON_N = p.PERSON_N
JOIN W_PERSON_ID i ON i.PERSON_N = p.PERSON_N
JOIN W_CUSTOMER c ON c.CUST_N = p.CUST_N
LEFT JOIN W_PERSON_EMAIL e ON e.PERSON_N = p.PERSON_N
CROSS JOIN W_DQ_RULE r;

-- Names, at most one defect per person: keyed in capitals by an old shop front-end, accents
-- lost in a charset conversion (names that have them), two adjacent letters swapped in the
-- father's family name (where they differ), or given and family names in each other's fields.
CREATE OR REPLACE TABLE W_DQ_NAME AS
WITH e AS (
  SELECT p.*, TRANSLATE(p.FULL_NAME, 'áàãâäéèêëíìîïóòõôöúùûüçñÁÀÃÂÉÊÍÓÕÔÚÇ', 'aaaaaeeeeiiiiooooouuuucnAAAAEEIOOOUC') AS PLAIN,
         2 + MOD(ABS(HASH(p.PERSON_N, 'dq_typo_at')), GREATEST(LENGTH(p.FAMILY_FATHER) - 2, 1)) AS K,
         SYN_U(p.PERSON_N, 'dq_name') AS U
  FROM W_DQ_PERSON p
), f AS (
  SELECT e.*, e.PLAIN <> e.FULL_NAME AS HAS_ACCENTS,
         LENGTH(e.FAMILY_FATHER) >= 4 AND SUBSTR(e.FAMILY_FATHER, e.K, 1) <> SUBSTR(e.FAMILY_FATHER, e.K + 1, 1) AS CAN_TYPO
  FROM e
), s AS (
  SELECT AVG(IFF(HAS_ACCENTS, 1, 0)) AS SH_ACC, AVG(IFF(CAN_TYPO, 1, 0)) AS SH_TYPO FROM f
), d AS (
  SELECT f.*,
         CASE WHEN f.U < r.NAME_UPPER THEN 'NAME_UPPERCASE'
              WHEN f.U < r.NAME_UPPER + r.NAME_ACCENTS / s.SH_ACC THEN IFF(f.HAS_ACCENTS, 'NAME_NO_ACCENTS', NULL)
              WHEN f.U < r.NAME_UPPER + r.NAME_ACCENTS / s.SH_ACC + r.NAME_TYPO / s.SH_TYPO THEN IFF(f.CAN_TYPO, 'NAME_TYPO', NULL)
              WHEN f.U < r.NAME_UPPER + r.NAME_ACCENTS / s.SH_ACC + r.NAME_TYPO / s.SH_TYPO + r.NAME_SWAP THEN 'NAME_SWAPPED' END AS DEFECT_TYPE
  FROM f CROSS JOIN s CROSS JOIN W_DQ_RULE r
)
SELECT d.PERSON_N, d.CUST_N, d.ACQ_DATE, d.DEFECT_TYPE, d.FULL_NAME, d.GIVEN_NAMES, d.FAMILY_NAMES,
       CASE d.DEFECT_TYPE
         WHEN 'NAME_UPPERCASE' THEN UPPER(d.FULL_NAME)
         WHEN 'NAME_NO_ACCENTS' THEN d.PLAIN
         WHEN 'NAME_TYPO' THEN LEFT(d.FULL_NAME, LENGTH(d.FULL_NAME) - LENGTH(d.FAMILY_FATHER)) || SUBSTR(d.FAMILY_FATHER, 1, d.K - 1)
                                || SUBSTR(d.FAMILY_FATHER, d.K + 1, 1) || SUBSTR(d.FAMILY_FATHER, d.K, 1) || SUBSTR(d.FAMILY_FATHER, d.K + 2)
         ELSE d.FAMILY_NAMES || ' ' || d.GIVEN_NAMES END AS RECORDED_NAME
FROM d WHERE d.DEFECT_TYPE IS NOT NULL;

-- Addresses, at most one defect per customer address (the holder's, or the company contact's,
-- as SID holds it): the street type abbreviated (streets starting Rua, Avenida, Travessa), the
-- door missing, the postcode without its suffix or with two adjacent digits of the CP4 swapped
-- (where they differ), an informal locality (localities that have one); and, on customers who
-- came from the old BSS only, the street in its capitals-without-accents mailing form or 'S/N'
-- typed in the door field.
CREATE OR REPLACE TABLE W_DQ_ADDRESS AS
WITH a AS (
  SELECT c.CUST_N, c.ACQ_DATE, c.ACQ_DATE < r.MIGRATION_DATE AS IS_MIGRATED, a.STREET_NAME, a.DOOR_NUMBER::VARCHAR AS DOOR,
         a.CP4, a.CP3, a.CP4 || '-' || a.CP3 AS POST_CODE, a.POSTAL_DESIGNATION AS LOCALITY, SYN_U(c.CUST_N, 'dq_addr') AS V
  FROM W_CUSTOMER c
  JOIN W_ADDRESS a ON a.PERSON_N = IFF(c.IS_ORGANIZATION, 5000000 + c.CUST_N, c.CUST_N)
  CROSS JOIN W_DQ_RULE r
), b AS (
  SELECT a.*,
         REGEXP_REPLACE(REGEXP_REPLACE(REGEXP_REPLACE(a.STREET_NAME, '^Rua ', 'R. '), '^Avenida ', 'Av. '), '^Travessa ', 'Tv. ') AS ABBR,
         SUBSTR(a.CP4, 3, 1) <> SUBSTR(a.CP4, 4, 1) AS CAN_SWAP,
         CASE WHEN a.LOCALITY = 'LISBOA' THEN 'Lx'
              WHEN a.LOCALITY LIKE 'VILA NOVA DE %' THEN 'V. N. DE ' || SUBSTR(a.LOCALITY, 14)
              WHEN a.LOCALITY LIKE 'SANTA %' THEN 'STA. ' || SUBSTR(a.LOCALITY, 7)
              WHEN a.LOCALITY LIKE 'SANTO %' THEN 'STO. ' || SUBSTR(a.LOCALITY, 7)
              WHEN a.LOCALITY LIKE 'SÃO %' THEN 'S. ' || SUBSTR(a.LOCALITY, 5) END AS LOC_VARIANT
  FROM a
), s AS (
  SELECT AVG(IFF(ABBR <> STREET_NAME, 1, 0)) AS SH_ABBR, AVG(IFF(CAN_SWAP, 1, 0)) AS SH_SWAP,
         AVG(IFF(LOC_VARIANT IS NOT NULL, 1, 0)) AS SH_LOC
  FROM b
), w AS (
  SELECT b.*, r.STREET_ABBR / s.SH_ABBR AS W1, r.DOOR_MISSING AS W2, r.CP_NO_SUFFIX AS W3, r.CP_SWAP / s.SH_SWAP AS W4,
         r.LOCALITY / s.SH_LOC AS W5, r.LEGACY_UPPER AS W6, r.PLACEHOLDER_DOOR AS W7
  FROM b CROSS JOIN s CROSS JOIN W_DQ_RULE r
), d AS (
  SELECT w.*,
         CASE WHEN V < W1 THEN IFF(ABBR <> STREET_NAME, 'STREET_ABBREVIATED', NULL)
              WHEN V < W1 + W2 THEN 'DOOR_MISSING'
              WHEN V < W1 + W2 + W3 THEN 'POSTCODE_NO_SUFFIX'
              WHEN V < W1 + W2 + W3 + W4 THEN IFF(CAN_SWAP, 'POSTCODE_TRANSPOSED', NULL)
              WHEN V < W1 + W2 + W3 + W4 + W5 THEN IFF(LOC_VARIANT IS NOT NULL, 'LOCALITY_VARIANT', NULL)
              WHEN V < W1 + W2 + W3 + W4 + W5 + W6 THEN IFF(IS_MIGRATED, 'LEGACY_UPPER_ASCII', NULL)
              WHEN V < W1 + W2 + W3 + W4 + W5 + W6 + W7 THEN IFF(IS_MIGRATED, 'PLACEHOLDER_DOOR', NULL) END AS DEFECT_TYPE
  FROM w
)
SELECT d.CUST_N, d.ACQ_DATE, d.DEFECT_TYPE,
       CASE WHEN d.DEFECT_TYPE IN ('STREET_ABBREVIATED', 'LEGACY_UPPER_ASCII') THEN 'STREET_NAME'
            WHEN d.DEFECT_TYPE IN ('DOOR_MISSING', 'PLACEHOLDER_DOOR') THEN 'STREET_NR_FIRST'
            WHEN d.DEFECT_TYPE LIKE 'POSTCODE%' THEN 'POST_CODE' ELSE 'LOCALITY' END AS SID_COLUMN,
       CASE WHEN d.DEFECT_TYPE IN ('STREET_ABBREVIATED', 'LEGACY_UPPER_ASCII') THEN d.STREET_NAME
            WHEN d.DEFECT_TYPE IN ('DOOR_MISSING', 'PLACEHOLDER_DOOR') THEN d.DOOR
            WHEN d.DEFECT_TYPE LIKE 'POSTCODE%' THEN d.POST_CODE ELSE d.LOCALITY END AS TRUE_VALUE,
       CASE d.DEFECT_TYPE
         WHEN 'STREET_ABBREVIATED' THEN d.ABBR
         WHEN 'LEGACY_UPPER_ASCII' THEN UPPER(TRANSLATE(d.STREET_NAME, 'áàãâäéèêëíìîïóòõôöúùûüçñÁÀÃÂÉÊÍÓÕÔÚÇ', 'aaaaaeeeeiiiiooooouuuucnAAAAEEIOOOUC'))
         WHEN 'DOOR_MISSING' THEN NULL
         WHEN 'PLACEHOLDER_DOOR' THEN 'S/N'
         WHEN 'POSTCODE_NO_SUFFIX' THEN d.CP4
         WHEN 'POSTCODE_TRANSPOSED' THEN SUBSTR(d.CP4, 1, 2) || SUBSTR(d.CP4, 4, 1) || SUBSTR(d.CP4, 3, 1) || '-' || d.CP3
         ELSE d.LOC_VARIANT END AS RECORDED_VALUE
FROM d WHERE d.DEFECT_TYPE IS NOT NULL;

-- Contacts. E-mail typos in the domain, among the domains with a common typo (one that would
-- give an address someone already has is left out, so addresses stay unique). Mobiles since
-- given to someone else: holders who joined before the data window, paired one to one with
-- residential customers who joined at least the guard period into it, so the number lapsed,
-- waited DQ_PHONE_GUARD_MONTHS and went to the new customer, whose number SID now shows on
-- both. Tax numbers keyed with a wrong check digit (always caught by the mod-11 test).
CREATE OR REPLACE TABLE W_DQ_EMAIL AS
WITH e AS (
  SELECT p.PERSON_N, p.CUST_N, p.ACQ_DATE, p.EMAIL_ADDRESS,
         SPLIT_PART(p.EMAIL_ADDRESS, '@', 1) || '@'
           || CASE SPLIT_PART(p.EMAIL_ADDRESS, '@', 2) WHEN 'gmail.com' THEN 'gmial.com' WHEN 'hotmail.com' THEN 'hotmal.com'
                                                       WHEN 'sapo.pt' THEN 'sapo.com' END AS TYPO
  FROM W_DQ_PERSON p WHERE p.EMAIL_ADDRESS IS NOT NULL
), s AS (SELECT AVG(IFF(TYPO IS NOT NULL, 1, 0)) AS SH FROM e)
SELECT e.PERSON_N, e.CUST_N, e.ACQ_DATE, e.EMAIL_ADDRESS, e.TYPO
FROM e CROSS JOIN s CROSS JOIN W_DQ_RULE r
WHERE e.TYPO IS NOT NULL AND SYN_U(e.PERSON_N, 'dq_mail') < r.EMAIL_TYPO / s.SH
  AND NOT EXISTS (SELECT 1 FROM W_PERSON_EMAIL x WHERE LOWER(x.EMAIL_ADDRESS) = LOWER(e.TYPO));

CREATE OR REPLACE TABLE W_DQ_PHONE AS
WITH w AS (SELECT p.START_DATE, r.PHONE_RECYCLED, r.PHONE_GUARD_MONTHS FROM W_PARAM p CROSS JOIN W_DQ_RULE r),
s AS (SELECT COUNT(*) AS N, COUNT_IF(NOT q.IS_CONTACT_PERSON AND q.ACQ_DATE < w.START_DATE) AS N_OLD FROM W_DQ_PERSON q CROSS JOIN w),
o AS (
  SELECT p.PERSON_N, p.CUST_N, p.ACQ_DATE, p.CONTACT_MOBILE, ROW_NUMBER() OVER (ORDER BY HASH(p.PERSON_N, 'dq_ph_o')) AS RK
  FROM W_DQ_PERSON p CROSS JOIN w CROSS JOIN s
  WHERE NOT p.IS_CONTACT_PERSON AND p.ACQ_DATE < w.START_DATE AND SYN_U(p.PERSON_N, 'dq_phone') < w.PHONE_RECYCLED * s.N / s.N_OLD
), n AS (
  SELECT p.PERSON_N, p.ACQ_DATE, p.CONTACT_MOBILE, ROW_NUMBER() OVER (ORDER BY HASH(p.PERSON_N, 'dq_ph_n')) AS RK
  FROM W_DQ_PERSON p CROSS JOIN w
  WHERE NOT p.IS_CONTACT_PERSON AND NOT p.IS_ORGANIZATION AND p.ACQ_DATE >= DATEADD(month, w.PHONE_GUARD_MONTHS, w.START_DATE)
)
SELECT o.PERSON_N, o.CUST_N, o.ACQ_DATE, o.CONTACT_MOBILE AS TRUE_NUMBER, n.CONTACT_MOBILE AS RECORDED_NUMBER,
       n.PERSON_N AS NEW_HOLDER_N, n.ACQ_DATE AS REASSIGNED_ON
FROM o JOIN n ON n.RK = o.RK;

CREATE OR REPLACE TABLE W_DQ_NIF AS
SELECT p.PERSON_N, p.CUST_N, p.ACQ_DATE, p.NIF,
       LEFT(p.NIF, 8) || MOD(RIGHT(p.NIF, 1)::INT + 1 + MOD(ABS(HASH(p.PERSON_N, 'dq_nif_d')), 9), 10)::VARCHAR AS RECORDED
FROM W_DQ_PERSON p CROSS JOIN W_DQ_RULE r
WHERE SYN_U(p.PERSON_N, 'dq_nif') < r.NIF_DIGIT;

-- People copied by two systems, residential customers' account holders, one copy at most:
-- an old shop system keyed the person again 1 to 6.5 years before they joined (est.; a shorter name without
-- accents, the same NIF and mobile, no role and no product), or billing made its own party
-- when the billing account was opened (the same name and NIF, a role on that account only).
-- Billing copies need a billing account, so they are drawn among customers with one.
CREATE OR REPLACE TABLE W_DQ_DUPLICATE AS
WITH s AS (
  SELECT COUNT(*) AS N, COUNT_IF(NOT c.IS_ORGANIZATION) AS N_RES, COUNT_IF(NOT c.IS_ORGANIZATION AND a.ACCOUNT_N IS NOT NULL) AS N_RES_ACCT
  FROM W_CUSTOMER c LEFT JOIN W_ACCOUNT a ON a.ACCOUNT_N = c.CUST_N * 100
), d AS (
  SELECT p.*, a.ACCOUNT_N, cl.CHURN_DATE, SYN_U(p.CUST_N, 'dq_dup') AS U,
         r.DUP_SHOP * s.N / s.N_RES AS P_SHOP, r.DUP_BILLING * s.N / s.N_RES_ACCT AS P_BILL
  FROM W_DQ_PERSON p
  JOIN W_CUST_LIFE cl ON cl.CUST_N = p.CUST_N
  LEFT JOIN W_ACCOUNT a ON a.ACCOUNT_N = p.CUST_N * 100
  CROSS JOIN s CROSS JOIN W_DQ_RULE r
  WHERE NOT p.IS_CONTACT_PERSON AND NOT p.IS_ORGANIZATION
)
SELECT d.PERSON_N, d.CUST_N, d.ACQ_DATE, d.NIF, d.CONTACT_MOBILE, d.FULL_NAME, d.GIVEN_NAMES, d.FAMILY_NAMES, d.ACCOUNT_N, d.CHURN_DATE,
       IFF(d.U < d.P_SHOP, 'DUPLICATE_SHOP', 'DUPLICATE_BILLING') AS DEFECT_TYPE,
       INITCAP(SYN_ASCII(d.GIVEN1)) AS COPY_GIVEN, INITCAP(SYN_ASCII(d.FAMILY_FATHER)) AS COPY_FAMILY,
       INITCAP(SYN_ASCII(d.GIVEN1 || ' ' || d.FAMILY_FATHER)) AS COPY_NAME,
       IFF(d.U < d.P_SHOP, DATEADD(day, -400 - MOD(ABS(HASH(d.PERSON_N, 'dqd')), 2000), d.ACQ_DATE), d.ACQ_DATE) AS COPIED_ON
FROM d
WHERE d.U < d.P_SHOP OR (d.U < d.P_SHOP + d.P_BILL AND d.ACCOUNT_N IS NOT NULL);

-- Leftovers of the BSS migration (DQ_MIGRATION_DATE). Customers who came from the old BSS
-- keep their old customer number as a second identifier, some malformed in the export (a
-- digit lost or added, a space or hyphen inside, a lower-case prefix).
CREATE OR REPLACE TABLE W_DQ_LEGACY_ID AS
WITH c AS (
  SELECT c.CUST_N, c.ACQ_DATE, LPAD(MOD(c.CUST_N * 7919, 100000000)::VARCHAR, 8, '0') AS D8,
         SYN_U(c.CUST_N, 'dq_legid') < r.LEGACY_ID_BAD AS IS_MALFORMED, MOD(ABS(HASH(c.CUST_N, 'dq_legid_k')), 5) AS KIND
  FROM W_CUSTOMER c CROSS JOIN W_DQ_RULE r
  WHERE c.ACQ_DATE < r.MIGRATION_DATE
)
SELECT c.CUST_N, c.ACQ_DATE, c.IS_MALFORMED, 'C' || c.D8 AS LEGACY_ID,
       IFF(NOT c.IS_MALFORMED, 'C' || c.D8,
           CASE c.KIND WHEN 0 THEN 'C' || IFF(LEFT(c.D8, 1) = '0', LTRIM(c.D8, '0'), LEFT(c.D8, 7))
                       WHEN 1 THEN 'C ' || c.D8
                       WHEN 2 THEN 'C-' || c.D8
                       WHEN 3 THEN 'c' || c.D8
                       ELSE 'C' || c.D8 || MOD(ABS(HASH(c.CUST_N, 'dq_legid_x')), 10)::VARCHAR END) AS RECORDED_ID
FROM c;

-- Closed billing accounts of the old BSS whose customer was no longer there at the cutover
-- (deleted or merged): migrated with no customer and no bill. A share of the leftovers keep an
-- old BSS status code (DQ_LEGACY_STATUS: CANC for Encerrada). 93% were residential, closed from
-- a month to eleven years before the cutover (est.).
CREATE OR REPLACE TABLE W_DQ_ORPHAN_ACCOUNT AS
SELECT g.N AS ORPHAN_N,
       'CT' || LPAD(MOD((3000000 + g.N) * 7919, 100000000)::VARCHAR, 8, '0') AS LEGACY_ACCOUNT_ID,
       IFF(SYN_U(g.N, 'dq_orph_t') < 0.93, 'Conta particular', 'Conta empresarial') AS ACCOUNT_TYPE,
       IFF(SYN_U(g.N, 'dq_orph_s') < r.LEGACY_STATUS, 'CANC', 'Encerrada') AS STATUS,
       DATEADD(day, -ROUND(30 + SYN_U(g.N, 'dq_orph_d') * 4000), r.MIGRATION_DATE) AS CLOSED_ON
FROM (SELECT ROW_NUMBER() OVER (ORDER BY SEQ4()) AS N FROM TABLE(GENERATOR(ROWCOUNT => 100000))) g
CROSS JOIN W_DQ_RULE r
WHERE g.N <= ROUND(r.ORPHANS * (SELECT COUNT(*) FROM W_ACCOUNT));

-- Retired tariffs of the old BSS catalogue that nobody holds, about two generations a year from
-- the first customers (2005) to the cutover (DQ_LEGACY_TARIFFS); some keep the old status INATIVO.
CREATE OR REPLACE TABLE W_DQ_LEGACY_OFFER AS
SELECT v.column1 AS OFFER_N, v.column2 AS OFFER_ID, v.column3 AS NAME, v.column4 AS SEGMENT, v.column5 AS OFFER_TYPE,
       v.column6::DATE AS LAUNCH_DATE, v.column7::DATE AS WITHDRAW_DATE,
       IFF(SYN_U(v.column1, 'dq_tariff_s') < r.LEGACY_STATUS, 'INATIVO', 'Descontinuado') AS STATUS
FROM VALUES
  (1, 'ANT-CARTAO-2005', 'Snow Cartão 2005', 'RES', 'MOBILE_PREPAID', '2005-01-02', '2009-06-30'),
  (2, 'ANT-CONTRATO-100', 'Snow Contrato 100', 'RES', 'MOBILE_POSTPAID', '2005-01-02', '2009-03-31'),
  (3, 'ANT-NET-ADSL-4', 'Snow Net ADSL 4 Mb', 'RES', '1P', '2005-03-01', '2008-12-31'),
  (4, 'ANT-EMP-VOZ-300', 'Snow Empresas Voz 300', 'BUS', 'MOBILE_POSTPAID', '2006-01-02', '2011-12-31'),
  (5, 'ANT-NET-ADSL-8', 'Snow Net ADSL 8 Mb', 'RES', '1P', '2006-06-01', '2011-06-30'),
  (6, 'ANT-CASA-ADSL-2P', 'Snow Casa ADSL + Telefone', 'RES', '2P', '2006-06-01', '2012-03-31'),
  (7, 'ANT-JOVEM', 'Snow Jovem', 'RES', 'MOBILE_PREPAID', '2006-09-01', '2012-08-31'),
  (8, 'ANT-EMP-NET-ADSL', 'Snow Empresas Net ADSL', 'BUS', '1P', '2007-01-02', '2013-03-31'),
  (9, 'ANT-BLM-3G', 'Snow Banda Larga Móvel 3G', 'RES', 'MOBILE_POSTPAID', '2007-04-01', '2013-06-30'),
  (10, 'ANT-CASA-TV-ADSL-3P', 'Snow Casa TV ADSL', 'RES', '3P', '2008-05-01', '2013-12-31'),
  (11, 'ANT-TV-PREMIUM', 'Snow TV Premium (pacote antigo)', 'RES', 'ADDON', '2009-01-02', '2016-03-31'),
  (12, 'ANT-CARTAO-2009', 'Snow Cartão 2009', 'RES', 'MOBILE_PREPAID', '2009-07-01', '2014-02-28'),
  (13, 'ANT-EMP-FROTA', 'Snow Empresas Frota', 'BUS', 'MOBILE_POOL', '2010-01-04', '2017-01-31'),
  (14, 'ANT-FIBRA-100-3P', 'Snow Fibra 100', 'RES', '3P', '2010-10-01', '2015-09-30'),
  (15, 'ANT-TV-SATELITE', 'Snow TV Satélite', 'RES', '3P', '2011-01-03', '2017-06-30'),
  (16, 'ANT-SMART-1GB', 'Snow Smart 1 GB', 'RES', 'MOBILE_POSTPAID', '2011-03-01', '2015-06-30'),
  (17, 'ANT-FIBRA-200-4P', 'Snow Fibra 200 Total', 'RES', '4P', '2012-04-01', '2016-10-31'),
  (18, 'ANT-EMP-ESCRITORIO-4P', 'Snow Empresas Escritório', 'BUS', '4P', '2013-09-01', '2018-06-30'),
  (19, 'ANT-CASA-ADSL-2P-2014', 'Snow Casa ADSL 2014', 'RES', '2P', '2014-01-02', '2018-09-30'),
  (20, 'ANT-CARTAO-2014', 'Snow Cartão 2014', 'RES', 'MOBILE_PREPAID', '2014-03-01', '2017-12-31'),
  (21, 'ANT-SMART-3GB', 'Snow Smart 3 GB', 'RES', 'MOBILE_POSTPAID', '2014-06-01', '2018-03-31'),
  (22, 'ANT-M2M-2015', 'Snow M2M 2015', 'BUS', 'M2M', '2015-01-05', '2018-12-31'),
  (23, 'ANT-FIBRA-500-4P', 'Snow Fibra 500 Total', 'RES', '4P', '2015-05-01', '2018-11-30'),
  (24, 'ANT-EMP-VOZ-ILIM', 'Snow Empresas Voz Ilimitada', 'BUS', 'MOBILE_POSTPAID', '2016-01-04', '2019-03-23'),
  (25, 'ANT-SMART-5GB', 'Snow Smart 5 GB', 'RES', 'MOBILE_POSTPAID', '2016-04-01', '2019-02-28'),
  (26, 'ANT-FAMILIA-5P', 'Snow Família 5P', 'RES', '5P', '2016-09-01', '2019-03-23'),
  (27, 'ANT-CARTAO-2017', 'Snow Cartão 2017', 'RES', 'MOBILE_PREPAID', '2017-02-01', '2019-03-23'),
  (28, 'ANT-FIBRA-1G-4P', 'Snow Fibra 1 Gbps Total (2018)', 'RES', '4P', '2018-03-01', '2019-03-23') v
CROSS JOIN W_DQ_RULE r;

-- Company contact persons whose birth date was unknown when the old BSS required one: the
-- placeholder 1900-01-01 (SQL Server's default date), drawn among the contacts it migrated.
CREATE OR REPLACE TABLE W_DQ_BIRTH AS
WITH s AS (SELECT COUNT_IF(IS_CONTACT_PERSON) AS N, COUNT_IF(IS_CONTACT_PERSON AND IS_MIGRATED) AS N_MIG FROM W_DQ_PERSON)
SELECT p.PERSON_N, p.CUST_N, p.ACQ_DATE, TO_VARCHAR(p.BIRTH_DATE, 'YYYY-MM-DD') || '/' AS TRUE_VALUE
FROM W_DQ_PERSON p CROSS JOIN s CROSS JOIN W_DQ_RULE r
WHERE p.IS_CONTACT_PERSON AND p.IS_MIGRATED AND SYN_U(p.PERSON_N, 'dq_birth') < r.PLACEHOLDER_BIRTH * s.N / s.N_MIG;

-- -----------------------------------------------------------------------------
-- The plan: one row per defect. ACTION says how it reaches SID: UPDATE (the quality phase
-- changes a value SID was loaded with from TRUE_VALUE to RECORDED_VALUE), INSERT (it adds a
-- record that should not exist; TRUE_VALUE is NULL, or the value it should have had) or LOAD
-- (SID was loaded so: a roaming record on a later bill, or not yet there). SID_CODE and KEY_N
-- give the SID key (SYN_ID of the code in loads/ids.py and the number).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_DQ_PLAN AS
WITH r AS (SELECT * FROM W_DQ_RULE),
lu AS (
  SELECT u.*, rb.OWN_BILL_N, rb.OWN_BILL_DATE, lb.MONTH_START AS LATER_MONTH, lb.BILL_DATE AS LATER_BILL_DATE,
         CASE WHEN u.ARRIVAL_TS >= DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM))::TIMESTAMP_NTZ THEN IFF(u.IS_LATE, 'NOT_RECEIVED', 'IN_TRANSIT')
              WHEN rb.RATED_N IS NULL THEN 'LATE_PREPAID' ELSE rb.STATUS END AS STATUS
  FROM W_RATED_USAGE u
  LEFT JOIN W_RATED_BILLING rb ON rb.RATED_N = u.RATED_N
  LEFT JOIN W_BILL lb ON lb.BILL_N = rb.BILL_N
), d AS (
  -- names
  SELECT 'Name' AS DEFECT_CLASS, n.DEFECT_TYPE, 'UPDATE' AS ACTION, n.CUST_N, 'ENGAGED_PARTY.INDIVIDUAL_NAME' AS SID_TABLE,
         'FORMATTED_NAME' AS SID_COLUMN, 'PERSON_NAME' AS SID_CODE, n.PERSON_N AS KEY_N, n.FULL_NAME AS TRUE_VALUE, n.RECORDED_NAME AS RECORDED_VALUE,
         CASE n.DEFECT_TYPE WHEN 'NAME_UPPERCASE' THEN 'Name keyed in capitals by an old shop front-end'
                            WHEN 'NAME_NO_ACCENTS' THEN 'Accents lost in a character-set conversion'
                            WHEN 'NAME_TYPO' THEN 'Two adjacent letters swapped in the family name'
                            ELSE 'Given and family names keyed in each other''s fields' END AS DESCRIPTION,
         n.ACQ_DATE AS INTRODUCED_ON
  FROM W_DQ_NAME n
  UNION ALL
  SELECT 'Name', 'NAME_SWAPPED', 'UPDATE', n.CUST_N, 'ENGAGED_PARTY.INDIVIDUAL_NAME', c.COL, 'PERSON_NAME', n.PERSON_N,
         IFF(c.COL = 'GIVEN_NAMES', n.GIVEN_NAMES, n.FAMILY_NAMES), IFF(c.COL = 'GIVEN_NAMES', n.FAMILY_NAMES, n.GIVEN_NAMES),
         'Given and family names keyed in each other''s fields', n.ACQ_DATE
  FROM W_DQ_NAME n CROSS JOIN (SELECT 'GIVEN_NAMES' AS COL UNION ALL SELECT 'FAMILY_NAMES') c
  WHERE n.DEFECT_TYPE = 'NAME_SWAPPED'
  UNION ALL
  -- addresses
  SELECT 'Address', a.DEFECT_TYPE, 'UPDATE', a.CUST_N, 'COMMON.URBAN_PROPERTY_ADDRESS', a.SID_COLUMN, 'ADDRESS', a.CUST_N,
         a.TRUE_VALUE, a.RECORDED_VALUE,
         CASE a.DEFECT_TYPE WHEN 'STREET_ABBREVIATED' THEN 'Street type abbreviated'
                            WHEN 'DOOR_MISSING' THEN 'Door number missing although the building has one'
                            WHEN 'POSTCODE_NO_SUFFIX' THEN 'Postcode without its 3-digit suffix'
                            WHEN 'POSTCODE_TRANSPOSED' THEN 'Two adjacent digits of the postcode swapped'
                            WHEN 'LOCALITY_VARIANT' THEN 'Locality keyed in an informal or abbreviated form'
                            WHEN 'LEGACY_UPPER_ASCII' THEN 'Street still in the old BSS mailing form (capitals, no accents)'
                            ELSE 'S/N typed in the door field, which the old BSS required' END,
         IFF(a.DEFECT_TYPE IN ('LEGACY_UPPER_ASCII', 'PLACEHOLDER_DOOR'), r.MIGRATION_DATE, a.ACQ_DATE)
  FROM W_DQ_ADDRESS a CROSS JOIN r
  UNION ALL
  -- contacts and tax numbers
  SELECT 'Contact', 'EMAIL_TYPO', 'UPDATE', e.CUST_N, 'COMMON.EMAIL_CONTACT', 'EMAIL_ADDRESS', 'EMAIL', e.PERSON_N, e.EMAIL_ADDRESS, e.TYPO,
         'Typo in the e-mail domain', e.ACQ_DATE
  FROM W_DQ_EMAIL e
  UNION ALL
  SELECT 'Contact', 'PHONE_RECYCLED', 'UPDATE', ph.CUST_N, 'COMMON.TELEPHONE_NUMBER', 'NUMBER', 'PHONE', ph.PERSON_N, ph.TRUE_NUMBER, ph.RECORDED_NUMBER,
         'Old mobile number, given on ' || TO_VARCHAR(ph.REASSIGNED_ON, 'YYYY-MM-DD') || ' to another customer (person ' || ph.NEW_HOLDER_N || ')',
         ph.REASSIGNED_ON
  FROM W_DQ_PHONE ph
  UNION ALL
  SELECT 'Identifier', 'NIF_CHECK_DIGIT', 'UPDATE', x.CUST_N, 'ENGAGED_PARTY.PARTY', 'ID', 'PERSON', x.PERSON_N, x.NIF, x.RECORDED,
         'Tax number keyed with a wrong check digit', x.ACQ_DATE
  FROM W_DQ_NIF x
  UNION ALL
  -- duplicates
  SELECT 'Duplicate', u.DEFECT_TYPE, 'INSERT', u.CUST_N, 'ENGAGED_PARTY.INDIVIDUAL', 'INDIVIDUAL_ID',
         IFF(u.DEFECT_TYPE = 'DUPLICATE_SHOP', 'DQ_PERSON', 'DQ_BILL_PERSON'), u.PERSON_N, NULL,
         IFF(u.DEFECT_TYPE = 'DUPLICATE_SHOP', u.COPY_NAME, u.FULL_NAME) || ' (NIF ' || u.NIF || ')',
         IFF(u.DEFECT_TYPE = 'DUPLICATE_SHOP', 'Copy of the person left by an old shop system (same NIF and mobile, no role, no product)',
             'Copy of the account holder made by the billing system (same name and NIF, a role on billing account '
               || 'CF' || LPAD(u.ACCOUNT_N::VARCHAR, 10, '0') || ' only)'),
         u.COPIED_ON
  FROM W_DQ_DUPLICATE u
  UNION ALL
  -- migration leftovers
  SELECT 'Migration leftover', IFF(l.IS_MALFORMED, 'LEGACY_ID_MALFORMED', 'LEGACY_ID'), 'INSERT', l.CUST_N, 'COMMON.ENTITY_IDENTIFICATION', 'VALUE',
         'DQ_LEGACY_ID', l.CUST_N, IFF(l.IS_MALFORMED, l.LEGACY_ID, NULL), l.RECORDED_ID,
         IFF(l.IS_MALFORMED, 'Old BSS customer number stored malformed', 'Customer number of the old BSS, kept after the migration'), r.MIGRATION_DATE
  FROM W_DQ_LEGACY_ID l CROSS JOIN r
  UNION ALL
  SELECT 'Migration leftover', 'ORPHAN_ACCOUNT', 'INSERT', NULL, 'CUSTOMER.CUSTOMER_BILLING_ACCOUNT', 'CUSTOMER_BILLING_ACCOUNT_ID', 'DQ_ORPHAN_ACCOUNT',
         o.ORPHAN_N, NULL, o.LEGACY_ACCOUNT_ID,
         'Billing account of the old BSS closed on ' || TO_VARCHAR(o.CLOSED_ON, 'YYYY-MM-DD') || ', migrated without its customer', r.MIGRATION_DATE
  FROM W_DQ_ORPHAN_ACCOUNT o CROSS JOIN r
  UNION ALL
  SELECT 'Migration leftover', 'LEGACY_STATUS', 'INSERT', NULL, 'COMMON.ACCOUNT', 'STATUS', 'DQ_ORPHAN_ACCOUNT', o.ORPHAN_N, 'Encerrada', o.STATUS,
         'Old BSS status code not mapped at the migration', r.MIGRATION_DATE
  FROM W_DQ_ORPHAN_ACCOUNT o CROSS JOIN r WHERE o.STATUS = 'CANC'
  UNION ALL
  SELECT 'Migration leftover', 'LEGACY_TARIFF', 'INSERT', NULL, 'PRODUCT.ATOMIC_PRODUCT_OFFERING_SPECIFICATION', 'ATOMIC_PRODUCT_OFFERING_SPECIFICATION_ID',
         'DQ_LEGACY_OFFER', t.OFFER_N, NULL, t.NAME,
         'Tariff of the old BSS withdrawn on ' || TO_VARCHAR(t.WITHDRAW_DATE, 'YYYY-MM-DD') || ', carried over, held by nobody', r.MIGRATION_DATE
  FROM W_DQ_LEGACY_OFFER t CROSS JOIN r
  UNION ALL
  SELECT 'Migration leftover', 'LEGACY_STATUS', 'INSERT', NULL, 'COMMON.ENTITY_SPECIFICATION', 'STATUS', 'DQ_LEGACY_OFFER', t.OFFER_N, 'Descontinuado', t.STATUS,
         'Old BSS status code not mapped at the migration', r.MIGRATION_DATE
  FROM W_DQ_LEGACY_OFFER t CROSS JOIN r WHERE t.STATUS = 'INATIVO'
  UNION ALL
  SELECT 'Migration leftover', 'PLACEHOLDER_BIRTH', 'UPDATE', b.CUST_N, 'ENGAGED_PARTY.INDIVIDUAL', 'ALIVE_DURING', 'PERSON', b.PERSON_N,
         b.TRUE_VALUE, '1900-01-01/', 'Placeholder birth date of the old BSS for a company contact', r.MIGRATION_DATE
  FROM W_DQ_BIRTH b CROSS JOIN r
  UNION ALL
  -- every roaming record that came after its month's bill run (02_world_68/70): on a later bill,
  -- prescribed, not billed, pending, or rated late on a prepaid line; and those SnowTelco has not
  -- received by the end of the data (delayed, or the last day's files still in transit), not in SID
  SELECT 'Late usage', 'ROAMING_' || u.STATUS, 'LOAD', u.CUST_N, 'COMMON.PRODUCT_USAGE', 'USAGE_ID', 'RATED_USAGE', u.RATED_N,
         IFF(u.OWN_BILL_N IS NULL, 'Rated in ' || TO_VARCHAR(u.MONTH_START, 'YYYY-MM'),
             'Bill of ' || TO_VARCHAR(u.MONTH_START, 'YYYY-MM') || ' (dated ' || TO_VARCHAR(u.OWN_BILL_DATE, 'YYYY-MM-DD') || ')'),
         CASE u.STATUS WHEN 'BILLED_LATE' THEN 'Bill of ' || TO_VARCHAR(u.LATER_MONTH, 'YYYY-MM') || ' (dated ' || TO_VARCHAR(u.LATER_BILL_DATE, 'YYYY-MM-DD') || ')'
                       WHEN 'PRESCRIBED' THEN 'Not billed (prescribed)'
                       WHEN 'NOT_BILLED' THEN 'Not billed (account closed)'
                       WHEN 'PENDING' THEN 'Not billed yet'
                       WHEN 'LATE_PREPAID' THEN 'Rated on arrival (prepaid, no bill)'
                       ELSE 'Not in SID' END,
         'Roaming day ' || TO_VARCHAR(u.D, 'YYYY-MM-DD') || ' (EUR ' || TO_VARCHAR(ROUND(u.AMOUNT_NET, 2), 'FM9990.00') || ' net): TAP record '
           || CASE u.STATUS WHEN 'NOT_RECEIVED' THEN 'delayed, due ' || TO_VARCHAR(u.ARRIVAL_TS, 'YYYY-MM-DD') || ', after the end of the data'
                            WHEN 'IN_TRANSIT' THEN 'on time but due ' || TO_VARCHAR(u.ARRIVAL_TS, 'YYYY-MM-DD HH24:MI') || ', after the end of the data'
                            WHEN 'LATE_PREPAID' THEN 'arrived ' || TO_VARCHAR(u.ARRIVAL_TS, 'YYYY-MM-DD') || ', after the bill run of its month'
                            ELSE 'arrived ' || TO_VARCHAR(u.ARRIVAL_TS, 'YYYY-MM-DD') || ', after the bill of its month' END
           || CASE u.STATUS WHEN 'BILLED_LATE' THEN '; billed ' || DATEDIFF(month, u.MONTH_START, u.LATER_MONTH) || ' bill(s) later'
                            WHEN 'PRESCRIBED' THEN '; next bill more than 6 months after use, so not billed (Lei 23/96 art. 10.º)'
                            WHEN 'NOT_BILLED' THEN '; the final bill was already issued'
                            WHEN 'PENDING' THEN '; its bill run falls after the end of the data'
                            ELSE '' END,
         IFF(u.STATUS IN ('NOT_RECEIVED', 'IN_TRANSIT'), NULL, u.ARRIVAL_TS::DATE)
  FROM lu u
  WHERE u.STATUS IN ('NOT_RECEIVED', 'IN_TRANSIT') OR (u.IS_LATE AND u.STATUS IN ('BILLED_LATE', 'PRESCRIBED', 'NOT_BILLED', 'PENDING', 'LATE_PREPAID'))
)
SELECT ROW_NUMBER() OVER (ORDER BY d.DEFECT_CLASS, d.DEFECT_TYPE, d.SID_TABLE, d.SID_COLUMN, d.KEY_N) AS DEFECT_N, d.*,
       'DQ_' || CASE WHEN d.DEFECT_TYPE LIKE 'ROAMING_%' THEN 'ROAMING_LATE_PCT'
                     WHEN d.DEFECT_TYPE = 'ORPHAN_ACCOUNT' THEN 'ORPHAN_ACCOUNTS'
                     WHEN d.DEFECT_TYPE = 'LEGACY_TARIFF' THEN 'LEGACY_TARIFFS'
                     WHEN d.DEFECT_TYPE = 'LEGACY_ID' THEN 'MIGRATION_DATE'
                     WHEN d.DEFECT_TYPE = 'LEGACY_ID_MALFORMED' THEN 'LEGACY_ID_MALFORMED'
                     ELSE d.DEFECT_TYPE END AS RULE_CODE
FROM d;

-- The plan holds the levels set: customers with a name or address defect within the band,
-- duplicates near DQ_DUPLICATE_TARGET, every legacy tariff; one defect per SID field; a
-- changed value differs from the true one; each recycled number on exactly one other person.
SELECT IFF(ROUND(100 * (SELECT COUNT(DISTINCT CUST_N) FROM W_DQ_PLAN WHERE DEFECT_CLASS IN ('Name', 'Address')) / (SELECT COUNT(*) FROM W_CUSTOMER), 2)
             NOT BETWEEN (SELECT TARGET_LOW FROM W_DQ_RULE) AND (SELECT TARGET_HIGH FROM W_DQ_RULE)
           OR ABS(100 * COUNT_IF(DEFECT_CLASS = 'Duplicate') / (SELECT COUNT(*) FROM W_CUSTOMER) - (SELECT DUP_TARGET FROM W_DQ_RULE)) > 0.2
           OR COUNT_IF(DEFECT_TYPE = 'LEGACY_TARIFF') <> (SELECT LEGACY_TARIFFS FROM W_DQ_RULE)
           OR (SELECT COUNT(*) FROM (SELECT SID_TABLE, SID_COLUMN, SID_CODE, KEY_N FROM W_DQ_PLAN WHERE ACTION = 'UPDATE' GROUP BY 1, 2, 3, 4 HAVING COUNT(*) > 1)) > 0
           OR COUNT_IF(ACTION = 'UPDATE' AND RECORDED_VALUE IS NOT DISTINCT FROM TRUE_VALUE) > 0
           OR (SELECT COUNT(*) - COUNT(DISTINCT RECORDED_NUMBER) FROM W_DQ_PHONE) > 0
           OR (SELECT COUNT(*) FROM W_DQ_PHONE ph JOIN W_DQ_PERSON q ON q.CONTACT_MOBILE = ph.RECORDED_NUMBER AND q.PERSON_N <> ph.NEW_HOLDER_N) > 0
           OR (SELECT COUNT(*) FROM W_DQ_PHONE ph JOIN W_DQ_PERSON q ON q.PERSON_N = ph.PERSON_N
               WHERE ph.REASSIGNED_ON < DATEADD(month, (SELECT PHONE_GUARD_MONTHS FROM W_DQ_RULE), (SELECT START_DATE FROM W_PARAM))) > 0,
           'CHECK FAILED (data quality plan): name and address defects outside the target band, duplicates off target, legacy tariffs missing, two defects on one field, a defect that changes nothing, or a recycled number not reaching exactly one other person',
           'data quality plan OK: ' || COUNT(*) || ' defects; customers with a name or address defect '
             || ROUND(100 * (SELECT COUNT(DISTINCT CUST_N) FROM W_DQ_PLAN WHERE DEFECT_CLASS IN ('Name', 'Address')) / (SELECT COUNT(*) FROM W_CUSTOMER), 2)
             || '%; names ' || COUNT_IF(DEFECT_CLASS = 'Name' AND SID_COLUMN = 'FORMATTED_NAME')
             || ', addresses ' || COUNT_IF(DEFECT_CLASS = 'Address') || ', contacts ' || COUNT_IF(DEFECT_CLASS = 'Contact')
             || ', tax numbers ' || COUNT_IF(DEFECT_CLASS = 'Identifier') || '; duplicates ' || COUNT_IF(DEFECT_CLASS = 'Duplicate') || ' ('
             || ROUND(100 * COUNT_IF(DEFECT_CLASS = 'Duplicate') / (SELECT COUNT(*) FROM W_CUSTOMER), 2) || '% of customers); migration leftovers '
             || COUNT_IF(DEFECT_CLASS = 'Migration leftover') || ' (' || COUNT_IF(DEFECT_TYPE = 'LEGACY_ID_MALFORMED') || ' malformed legacy numbers, '
             || COUNT_IF(DEFECT_TYPE = 'ORPHAN_ACCOUNT') || ' orphan accounts, ' || COUNT_IF(DEFECT_TYPE = 'LEGACY_TARIFF') || ' legacy tariffs, '
             || COUNT_IF(DEFECT_TYPE = 'PLACEHOLDER_BIRTH') || ' placeholder birth dates); late roaming '
             || COUNT_IF(DEFECT_CLASS = 'Late usage' AND DEFECT_TYPE <> 'ROAMING_IN_TRANSIT') || ', in transit at the end ' || COUNT_IF(DEFECT_TYPE = 'ROAMING_IN_TRANSIT'))
FROM W_DQ_PLAN;
