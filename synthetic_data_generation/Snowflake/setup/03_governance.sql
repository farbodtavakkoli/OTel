-- =============================================================================
-- Governance of SID's personal data and data quality (deploy phase 'governance').
--
-- Personal data: one tag, SID_CORE.GOVERNANCE.PII, whose value says what a column holds (a name,
-- a tax number, an e-mail...). Each tagged column gets masked by the policies defined here for any
-- role without SID_PII_READER, once they are set on the tag: until then masking is off.
-- The list of columns is ours (PII_COLUMN); Snowflake's classifier (SYSTEM$CLASSIFY) is run on the
-- same tables and kept beside it, so the two can be compared (FCT_PII_COLUMN, SV_DATA_OFFICE).
--   - SID_CORE tables are never recreated (a reload deletes and inserts rows), so their tags stay.
--   - The frozen releases (SID_CORE_V1...) are tagged too: they are clones, and a clone made before
--     a tag was set does not get it.
--   - The semantic layer copies a few of these values (DIM_CUSTOMER.ACCOUNT_NAME, KNOWN_DEFECT's
--     values). Its CREATE OR REPLACE TABLE statements tag them inline, since each rebuild drops tags.
-- Who sees what: SID_PII_READER goes to SID_ADMIN, which builds the semantic layer and runs the
-- data metric functions. SYSADMIN and ACCOUNTADMIN inherit it from SID_ADMIN. SID_ANALYST and
-- SID_ENGINEER do not hold it.
--
-- Data quality: data metric functions (DMFs) on the SID_CORE tables, one per rule of the answer key
-- that a single table can check, run every morning on serverless compute. semantic/2n_data_quality.sql
-- grades the same rules against KNOWN_DEFECT and checks that each DMF agrees with its detector.
--
-- Re-runnable: the tag, policies and DMFs are created if missing (a policy's body is set again each
-- time), tags and DMF associations already in place are kept, and only tables never classified are
-- classified (about 10 seconds each).
-- =============================================================================

USE ROLE ACCOUNTADMIN;
CREATE ROLE IF NOT EXISTS SID_PII_READER
    COMMENT = 'Sees SID''s personal data in clear: every column tagged SID_CORE.GOVERNANCE.PII is masked for the other roles';
GRANT ROLE SID_PII_READER TO ROLE SID_ADMIN;
-- DMFs run as the owner of the table (SID_ADMIN); the system DMFs need DATA_METRIC_USER.
GRANT DATABASE ROLE SNOWFLAKE.DATA_METRIC_USER TO ROLE SID_ADMIN;
GRANT EXECUTE DATA METRIC FUNCTION ON ACCOUNT TO ROLE SID_ADMIN;
GRANT APPLICATION ROLE SNOWFLAKE.DATA_QUALITY_MONITORING_VIEWER TO ROLE SID_ADMIN;

USE ROLE SID_ADMIN;
USE WAREHOUSE SID_ADMIN_WH;

-- -----------------------------------------------------------------------------
-- The tag and the masking policies
-- -----------------------------------------------------------------------------
CREATE TAG IF NOT EXISTS SID_CORE.GOVERNANCE.PII
    ALLOWED_VALUES 'NAME', 'TAX_ID', 'ID_DOCUMENT', 'EMAIL', 'PHONE', 'ADDRESS', 'POSTCODE', 'LOCATION', 'BIRTH_DATE',
                   'PAYMENT', 'SECRET', 'NETWORK_ID', 'DEFECT_VALUE'
    COMMENT = 'Personal data, and what kind: the masking policies on this tag mask each kind its own way for roles without SID_PII_READER';

-- Text: what stays visible depends on the kind, so a masked value is still useful for analysis
-- (an e-mail's domain, a postcode's area, a point to about a kilometre, a birth date's year).
CREATE MASKING POLICY IF NOT EXISTS SID_CORE.GOVERNANCE.PII_TEXT AS (VAL VARCHAR) RETURNS VARCHAR -> VAL
    COMMENT = 'Masks personal data in text columns tagged SID_CORE.GOVERNANCE.PII, by kind, for roles without SID_PII_READER';
ALTER MASKING POLICY SID_CORE.GOVERNANCE.PII_TEXT SET BODY ->
    CASE
        WHEN VAL IS NULL OR IS_ROLE_IN_SESSION('SID_PII_READER') THEN VAL
        ELSE CASE SYSTEM$GET_TAG_ON_CURRENT_COLUMN('SID_CORE.GOVERNANCE.PII')
            WHEN 'EMAIL' THEN IFF(CONTAINS(VAL, '@'), '*****' || SUBSTR(VAL, POSITION('@', VAL)), '*****')
            WHEN 'PHONE' THEN REPEAT('*', GREATEST(LENGTH(VAL) - 3, 0)) || RIGHT(VAL, 3)
            -- a nine-digit tax number; the codes of partners and suppliers are not personal data
            WHEN 'TAX_ID' THEN IFF(RLIKE(VAL, '[0-9]{9}'), '******' || RIGHT(VAL, 3), VAL)
            WHEN 'POSTCODE' THEN LEFT(VAL, 4) || IFF(LENGTH(VAL) > 4, '-***', '')
            WHEN 'BIRTH_DATE' THEN LEFT(VAL, 4) || '-**-**/'
            WHEN 'LOCATION' THEN IFF(STARTSWITH(VAL, 'POINT('),
                'POINT(' || ROUND(TRY_TO_DOUBLE(REGEXP_SUBSTR(VAL, '-?[0-9]+(\\.[0-9]+)?', 1, 1)), 2) || ' '
                         || ROUND(TRY_TO_DOUBLE(REGEXP_SUBSTR(VAL, '-?[0-9]+(\\.[0-9]+)?', 1, 2)), 2) || ')', '*****')
            WHEN 'PAYMENT' THEN REPEAT('*', GREATEST(LENGTH(VAL) - 4, 0)) || RIGHT(VAL, 4)
            ELSE '*****'
        END
    END;

CREATE MASKING POLICY IF NOT EXISTS SID_CORE.GOVERNANCE.PII_TIMESTAMP AS (VAL TIMESTAMP_NTZ) RETURNS TIMESTAMP_NTZ -> VAL
    COMMENT = 'Masks personal data in timestamp columns tagged SID_CORE.GOVERNANCE.PII (a card''s expiry) for roles without SID_PII_READER';
ALTER MASKING POLICY SID_CORE.GOVERNANCE.PII_TIMESTAMP SET BODY ->
    IFF(VAL IS NULL OR IS_ROLE_IN_SESSION('SID_PII_READER'), VAL, NULL);

-- Consent as a policy: the semantic layer's audience table (semantic/2o_golden_record.sql) attaches it,
-- so a role without SID_PII_READER sees only the customers who consented to that channel.
CREATE ROW ACCESS POLICY IF NOT EXISTS SID_CORE.GOVERNANCE.CONSENTED_ONLY AS (HAS_CONSENT BOOLEAN) RETURNS BOOLEAN -> TRUE
    COMMENT = 'Rows of customers who did not consent to the channel are visible to SID_PII_READER only';
ALTER ROW ACCESS POLICY SID_CORE.GOVERNANCE.CONSENTED_ONLY SET BODY ->
    COALESCE(HAS_CONSENT, FALSE) OR IS_ROLE_IN_SESSION('SID_PII_READER');

-- -----------------------------------------------------------------------------
-- PII_COLUMN: the personal data in SID, one row per column. DATABASE_KIND SID_CORE also covers the
-- releases (SID_CORE_V1...); SID_ANALYTICS covers the semantic copies, live and released.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_CORE.GOVERNANCE.PII_COLUMN (
    DATABASE_KIND VARCHAR NOT NULL COMMENT 'SID_CORE or SID_ANALYTICS: the live database, and its releases',
    TABLE_SCHEMA  VARCHAR NOT NULL,
    TABLE_NAME    VARCHAR NOT NULL,
    COLUMN_NAME   VARCHAR NOT NULL,
    CATEGORY      VARCHAR NOT NULL COMMENT 'Value of the PII tag: what the column holds, and so how it is masked',
    MASKED_AS     VARCHAR NOT NULL COMMENT 'What a role without SID_PII_READER sees',
    CONSTRAINT PK_PII_COLUMN PRIMARY KEY (DATABASE_KIND, TABLE_SCHEMA, TABLE_NAME, COLUMN_NAME) RELY
) COMMENT = 'The personal data in SID, one row per column, tagged SID_CORE.GOVERNANCE.PII by setup/03_governance.sql'
AS SELECT * FROM VALUES
    ('SID_CORE', 'ENGAGED_PARTY', 'PARTY', 'ID', 'TAX_ID', 'Tax number: the last 3 digits (partner and supplier codes stay)'),
    ('SID_CORE', 'ENGAGED_PARTY', 'INDIVIDUAL_NAME', 'FORMATTED_NAME', 'NAME', 'Hidden'),
    ('SID_CORE', 'ENGAGED_PARTY', 'INDIVIDUAL_NAME', 'GIVEN_NAMES', 'NAME', 'Hidden'),
    ('SID_CORE', 'ENGAGED_PARTY', 'INDIVIDUAL_NAME', 'FAMILY_NAMES', 'NAME', 'Hidden'),
    ('SID_CORE', 'ENGAGED_PARTY', 'INDIVIDUAL_NAME', 'LEGAL_NAME', 'NAME', 'Hidden'),
    ('SID_CORE', 'ENGAGED_PARTY', 'INDIVIDUAL_NAME', 'MIDDLE_NAMES', 'NAME', 'Hidden'),
    ('SID_CORE', 'ENGAGED_PARTY', 'INDIVIDUAL_NAME', 'PREFERRED_GIVEN_NAME', 'NAME', 'Hidden'),
    ('SID_CORE', 'ENGAGED_PARTY', 'INDIVIDUAL', 'ALIVE_DURING', 'BIRTH_DATE', 'The year of birth'),
    ('SID_CORE', 'ENGAGED_PARTY', 'ORGANIZATION_NAME', 'TRADING_NAME', 'NAME', 'Hidden: a sole trader trades under their own name'),
    ('SID_CORE', 'ENGAGED_PARTY', 'NATIONAL_IDENTITY_CARD_IDENTIFICATION', 'CARD_NR', 'ID_DOCUMENT', 'Hidden'),
    ('SID_CORE', 'ENGAGED_PARTY', 'PASSPORT_IDENTIFICATION', 'PASSPORT_NR', 'ID_DOCUMENT', 'Hidden'),
    ('SID_CORE', 'ENGAGED_PARTY', 'DRIVERS_LICENSE_IDENTIFICATION', 'LICENSE_NR', 'ID_DOCUMENT', 'Hidden (empty today)'),
    ('SID_CORE', 'ENGAGED_PARTY', 'SOCIAL_SECURITY_NR_IDENTIFICATION', 'SOCIAL_SECURITY_NR', 'ID_DOCUMENT', 'Hidden (empty today)'),
    ('SID_CORE', 'ENGAGED_PARTY', 'BANK_ACCOUNT', 'BANK_ACCOUNT_NUMBER', 'PAYMENT', 'The last 4 characters of the IBAN'),
    ('SID_CORE', 'ENGAGED_PARTY', 'BANK_CARD_PM', 'CARD_NUMBER', 'PAYMENT', 'The last 4 digits'),
    ('SID_CORE', 'ENGAGED_PARTY', 'BANK_CARD_PM', 'NAME_ON_CARD', 'NAME', 'Hidden'),
    ('SID_CORE', 'ENGAGED_PARTY', 'BANK_CARD_PM', 'EXPIRATION_DATE', 'PAYMENT', 'Empty'),
    ('SID_CORE', 'CUSTOMER', 'CUSTOMER_BILLING_ACCOUNT', 'PIN', 'SECRET', 'Hidden'),
    ('SID_CORE', 'COMMON', 'EMAIL_CONTACT', 'EMAIL_ADDRESS', 'EMAIL', 'The domain'),
    ('SID_CORE', 'COMMON', 'TELEPHONE_NUMBER', 'NUMBER', 'PHONE', 'The last 3 digits'),
    ('SID_CORE', 'RESOURCE', 'RESOURCE_NUMBER', 'DIALED_NUMBER', 'PHONE', 'The last 3 digits'),
    ('SID_CORE', 'COMMON', 'URBAN_PROPERTY_ADDRESS', 'STREET_NAME', 'ADDRESS', 'Hidden'),
    ('SID_CORE', 'COMMON', 'URBAN_PROPERTY_ADDRESS', 'STREET_NR_FIRST', 'ADDRESS', 'Hidden'),
    ('SID_CORE', 'COMMON', 'URBAN_PROPERTY_ADDRESS', 'STREET_NR_LAST', 'ADDRESS', 'Hidden'),
    ('SID_CORE', 'COMMON', 'URBAN_PROPERTY_ADDRESS', 'POST_CODE', 'POSTCODE', 'The 4-digit area, not the street'),
    ('SID_CORE', 'COMMON', 'URBAN_PROPERTY_SUB_ADDRESS', 'LEVEL_NR', 'ADDRESS', 'Hidden'),
    ('SID_CORE', 'COMMON', 'URBAN_PROPERTY_SUB_ADDRESS', 'SUB_UNIT_NR', 'ADDRESS', 'Hidden'),
    ('SID_CORE', 'COMMON', 'GEOGRAPHIC_LOCATION', 'GEOMETRY', 'LOCATION', 'The point to 2 decimals, about a kilometre'),
    ('SID_CORE', 'COMMON', 'IP_ADDRESS', 'HOST_NUMBER', 'NETWORK_ID', 'Hidden'),
    ('SID_CORE', 'COMMON', 'IP_ADDRESS', 'NETWORK_NUMBER', 'NETWORK_ID', 'Hidden'),
    ('SID_CORE', 'COMMON', 'NAC_SECURITY_EVENT_SUBJECT', 'MAC_ADDRESS', 'NETWORK_ID', 'Hidden (empty today)'),
    ('SID_ANALYTICS', 'SEMANTIC', 'DIM_CUSTOMER', 'ACCOUNT_NAME', 'NAME', 'Hidden'),
    ('SID_ANALYTICS', 'SEMANTIC', 'FCT_ACCOUNT_PLAN', 'ACCOUNT_NAME', 'NAME', 'Hidden'),
    ('SID_ANALYTICS', 'SEMANTIC', 'KNOWN_DEFECT', 'TRUE_VALUE', 'DEFECT_VALUE', 'Hidden'),
    ('SID_ANALYTICS', 'SEMANTIC', 'KNOWN_DEFECT', 'RECORDED_VALUE', 'DEFECT_VALUE', 'Hidden'),
    ('SID_ANALYTICS', 'SEMANTIC', 'FCT_DQ_FINDING', 'RECORDED_VALUE', 'DEFECT_VALUE', 'Hidden'),
    ('SID_ANALYTICS', 'SEMANTIC', 'FCT_DQ_FINDING', 'PROPOSED_VALUE', 'DEFECT_VALUE', 'Hidden'),
    ('SID_ANALYTICS', 'SEMANTIC', 'FCT_GOLDEN_RECORD', 'GOLDEN_NAME', 'NAME', 'Hidden'),
    ('SID_ANALYTICS', 'SEMANTIC', 'FCT_GOLDEN_RECORD', 'GOLDEN_EMAIL', 'EMAIL', 'The domain'),
    ('SID_ANALYTICS', 'SEMANTIC', 'FCT_GOLDEN_RECORD', 'GOLDEN_MOBILE', 'PHONE', 'The last 3 digits');

-- Tag every listed column in the live databases and their releases. A release or a rebuild in
-- progress may not have the table yet: that column is skipped, and only a live SID_CORE column
-- that cannot be tagged fails the phase.
EXECUTE IMMEDIATE $$
DECLARE
    tagged INTEGER DEFAULT 0;
    skipped INTEGER DEFAULT 0;
    missing VARCHAR DEFAULT '';
    stmt VARCHAR;
    c CURSOR FOR
        SELECT d.DATABASE_NAME, p.DATABASE_KIND, p.TABLE_SCHEMA, p.TABLE_NAME, p.COLUMN_NAME, p.CATEGORY
        FROM SID_CORE.GOVERNANCE.PII_COLUMN p
        JOIN SNOWFLAKE.INFORMATION_SCHEMA.DATABASES d
          ON d.DATABASE_NAME = p.DATABASE_KIND OR RLIKE(d.DATABASE_NAME, p.DATABASE_KIND || '_V[0-9]+')
        ORDER BY 1, 3, 4, 5;
BEGIN
    FOR r IN c DO
        stmt := 'ALTER TABLE ' || r.DATABASE_NAME || '.' || r.TABLE_SCHEMA || '.' || r.TABLE_NAME || ' MODIFY COLUMN '
             || r.COLUMN_NAME || ' SET TAG SID_CORE.GOVERNANCE.PII = ''' || r.CATEGORY || '''';
        BEGIN
            EXECUTE IMMEDIATE :stmt;
            tagged := tagged + 1;
        EXCEPTION
            WHEN OTHER THEN
                skipped := skipped + 1;
                IF (r.DATABASE_NAME = 'SID_CORE') THEN
                    missing := missing || r.TABLE_SCHEMA || '.' || r.TABLE_NAME || '.' || r.COLUMN_NAME || ' ';
                END IF;
        END;
    END FOR;
    IF (missing <> '') THEN
        RETURN 'CHECK FAILED (pii tags): could not tag ' || missing;
    END IF;
    RETURN 'OK (pii tags): ' || tagged || ' columns tagged in SID and its releases, ' || skipped || ' not there yet';
END;
$$;

-- -----------------------------------------------------------------------------
-- Classification: what Snowflake's classifier finds in the same tables, kept beside our list.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS SID_CORE.GOVERNANCE.PII_CLASSIFICATION (
    TABLE_SCHEMA      VARCHAR NOT NULL,
    TABLE_NAME        VARCHAR NOT NULL,
    COLUMN_NAME       VARCHAR NOT NULL,
    SEMANTIC_CATEGORY VARCHAR COMMENT 'What the classifier thinks the column holds (NAME, EMAIL...), or NULL',
    PRIVACY_CATEGORY  VARCHAR COMMENT 'IDENTIFIER, QUASI_IDENTIFIER or SENSITIVE, or NULL',
    CONFIDENCE        VARCHAR,
    COVERAGE          FLOAT COMMENT 'Share of the sampled values that match the category',
    CLASSIFIED_AT     TIMESTAMP_LTZ NOT NULL,
    CONSTRAINT PK_PII_CLASSIFICATION PRIMARY KEY (TABLE_SCHEMA, TABLE_NAME, COLUMN_NAME) RELY
) COMMENT = 'SYSTEM$CLASSIFY on the SID_CORE tables that hold personal data, one row per column (10,000 sampled rows, no tags applied)';

EXECUTE IMMEDIATE $$
DECLARE
    n INTEGER DEFAULT 0;
    total INTEGER DEFAULT 0;
    fq VARCHAR;
    sch VARCHAR;
    tbl VARCHAR;
    c CURSOR FOR
        SELECT DISTINCT p.TABLE_SCHEMA, p.TABLE_NAME
        FROM SID_CORE.GOVERNANCE.PII_COLUMN p
        JOIN SID_CORE.INFORMATION_SCHEMA.TABLES t ON t.TABLE_SCHEMA = p.TABLE_SCHEMA AND t.TABLE_NAME = p.TABLE_NAME AND t.ROW_COUNT > 0
        WHERE p.DATABASE_KIND = 'SID_CORE'
          AND NOT EXISTS (SELECT 1 FROM SID_CORE.GOVERNANCE.PII_CLASSIFICATION k WHERE k.TABLE_SCHEMA = p.TABLE_SCHEMA AND k.TABLE_NAME = p.TABLE_NAME);
BEGIN
    FOR r IN c DO
        sch := r.TABLE_SCHEMA;
        tbl := r.TABLE_NAME;
        fq := 'SID_CORE.' || sch || '.' || tbl;
        CALL SYSTEM$CLASSIFY(:fq, {'sample_count': 10000});
        INSERT INTO SID_CORE.GOVERNANCE.PII_CLASSIFICATION
        SELECT :sch, :tbl, f.KEY,
               f.VALUE:recommendation:semantic_category::VARCHAR, f.VALUE:recommendation:privacy_category::VARCHAR,
               f.VALUE:recommendation:confidence::VARCHAR, f.VALUE:recommendation:coverage::FLOAT, CURRENT_TIMESTAMP()
        FROM TABLE(RESULT_SCAN(LAST_QUERY_ID())) s,
             LATERAL FLATTEN(INPUT => PARSE_JSON(s.$1::VARCHAR):classification_result) f
        WHERE NOT STARTSWITH(f.KEY, '_');
        n := n + 1;
    END FOR;
    SELECT COUNT(DISTINCT TABLE_NAME) INTO :total FROM SID_CORE.GOVERNANCE.PII_CLASSIFICATION;
    RETURN 'OK (pii classification): ' || n || ' tables classified now, ' || total || ' in all';
END;
$$;

-- -----------------------------------------------------------------------------
-- Data metric functions: the rules of the answer key that one table can check. Each returns the
-- number of rows breaking the rule; the system DMFs cover duplicates and accepted values.
-- A DMF cannot be replaced while a table uses it: to change one, drop its associations first.
-- -----------------------------------------------------------------------------
CREATE DATA METRIC FUNCTION IF NOT EXISTS SID_CORE.GOVERNANCE.DQ_NIF_CHECK_DIGIT(ARG_T TABLE(ARG_C1 VARCHAR))
RETURNS NUMBER COMMENT = 'Nine-digit tax numbers (NIF) whose check digit is wrong (modulo 11)' AS
$$
SELECT COUNT_IF(RLIKE(ARG_C1, '[0-9]{9}')
    AND MOD(11 - MOD(9 * TRY_TO_NUMBER(SUBSTR(ARG_C1, 1, 1)) + 8 * TRY_TO_NUMBER(SUBSTR(ARG_C1, 2, 1)) + 7 * TRY_TO_NUMBER(SUBSTR(ARG_C1, 3, 1))
                   + 6 * TRY_TO_NUMBER(SUBSTR(ARG_C1, 4, 1)) + 5 * TRY_TO_NUMBER(SUBSTR(ARG_C1, 5, 1)) + 4 * TRY_TO_NUMBER(SUBSTR(ARG_C1, 6, 1))
                   + 3 * TRY_TO_NUMBER(SUBSTR(ARG_C1, 7, 1)) + 2 * TRY_TO_NUMBER(SUBSTR(ARG_C1, 8, 1)), 11), 11) % 10
        <> TRY_TO_NUMBER(SUBSTR(ARG_C1, 9, 1)))
FROM ARG_T
$$;

CREATE DATA METRIC FUNCTION IF NOT EXISTS SID_CORE.GOVERNANCE.DQ_ALL_CAPITALS(ARG_T TABLE(ARG_C1 VARCHAR))
RETURNS NUMBER COMMENT = 'Values keyed all in capitals (names from an old shop front-end, streets in the old billing system''s mailing form)' AS
$$
SELECT COUNT_IF(ARG_C1 = UPPER(ARG_C1) AND RLIKE(ARG_C1, '.*[A-Z]{3,}.*') AND NOT RLIKE(ARG_C1, '[A-Za-z]{1,3}\\. .*')) FROM ARG_T
$$;

CREATE DATA METRIC FUNCTION IF NOT EXISTS SID_CORE.GOVERNANCE.DQ_EMAIL_DOMAIN_TYPO(ARG_T TABLE(ARG_C1 VARCHAR))
RETURNS NUMBER COMMENT = 'E-mails whose domain is a misspelling of a common one (gmial.com) or its brand with the wrong ending (sapo.com)' AS
$$
SELECT COUNT_IF(LOWER(SPLIT_PART(ARG_C1, '@', 2)) NOT IN ('gmail.com', 'hotmail.com', 'sapo.pt', 'outlook.pt', 'live.com.pt', 'outlook.com')
    AND (EDITDISTANCE(LOWER(SPLIT_PART(ARG_C1, '@', 2)), 'gmail.com') <= 2 OR EDITDISTANCE(LOWER(SPLIT_PART(ARG_C1, '@', 2)), 'hotmail.com') <= 2
         OR EDITDISTANCE(LOWER(SPLIT_PART(ARG_C1, '@', 2)), 'outlook.com') <= 2
         OR SPLIT_PART(LOWER(SPLIT_PART(ARG_C1, '@', 2)), '.', 1) IN ('gmail', 'hotmail', 'sapo', 'outlook', 'live')))
FROM ARG_T
$$;

CREATE DATA METRIC FUNCTION IF NOT EXISTS SID_CORE.GOVERNANCE.DQ_POSTCODE_FORMAT(ARG_T TABLE(ARG_C1 VARCHAR))
RETURNS NUMBER COMMENT = 'Postcodes not in the CTT form 0000-000 (most often without their 3-digit suffix)' AS
$$
SELECT COUNT_IF(NOT RLIKE(ARG_C1, '[0-9]{4}-[0-9]{3}')) FROM ARG_T
$$;

CREATE DATA METRIC FUNCTION IF NOT EXISTS SID_CORE.GOVERNANCE.DQ_ABBREVIATED(ARG_T TABLE(ARG_C1 VARCHAR))
RETURNS NUMBER COMMENT = 'Values that begin with an abbreviation (R., Av., Tv. for a street; S., V. N. for a place) or are an informal short form (Lx for Lisboa)' AS
$$
SELECT COUNT_IF(RLIKE(ARG_C1, '[A-Za-z]{1,3}\\. .*') OR UPPER(TRIM(ARG_C1)) IN ('LX', 'LX.')) FROM ARG_T
$$;

CREATE DATA METRIC FUNCTION IF NOT EXISTS SID_CORE.GOVERNANCE.DQ_PLACEHOLDER(ARG_T TABLE(ARG_C1 VARCHAR))
RETURNS NUMBER COMMENT = 'Placeholders the old billing system required: S/N for a door number, 1900-01-01 for a birth date' AS
$$
SELECT COUNT_IF(UPPER(TRIM(ARG_C1)) IN ('S/N', 'SN', 'S.N.') OR STARTSWITH(ARG_C1, '1900-01-01')) FROM ARG_T
$$;

-- Associations: each table runs its DMFs every morning, Lisbon time.
EXECUTE IMMEDIATE $$
DECLARE
    added INTEGER DEFAULT 0;
    kept INTEGER DEFAULT 0;
    stmt VARCHAR;
    c CURSOR FOR SELECT * FROM VALUES
        ('SID_CORE.ENGAGED_PARTY.PARTY', 'SID_CORE.GOVERNANCE.DQ_NIF_CHECK_DIGIT ON (ID)'),
        ('SID_CORE.ENGAGED_PARTY.PARTY', 'SNOWFLAKE.CORE.DUPLICATE_COUNT ON (ID)'),
        ('SID_CORE.ENGAGED_PARTY.INDIVIDUAL_NAME', 'SID_CORE.GOVERNANCE.DQ_ALL_CAPITALS ON (FORMATTED_NAME)'),
        ('SID_CORE.ENGAGED_PARTY.INDIVIDUAL', 'SID_CORE.GOVERNANCE.DQ_PLACEHOLDER ON (ALIVE_DURING)'),
        ('SID_CORE.COMMON.EMAIL_CONTACT', 'SID_CORE.GOVERNANCE.DQ_EMAIL_DOMAIN_TYPO ON (EMAIL_ADDRESS)'),
        ('SID_CORE.COMMON.URBAN_PROPERTY_ADDRESS', 'SID_CORE.GOVERNANCE.DQ_POSTCODE_FORMAT ON (POST_CODE)'),
        ('SID_CORE.COMMON.URBAN_PROPERTY_ADDRESS', 'SID_CORE.GOVERNANCE.DQ_ABBREVIATED ON (STREET_NAME)'),
        ('SID_CORE.COMMON.URBAN_PROPERTY_ADDRESS', 'SID_CORE.GOVERNANCE.DQ_ALL_CAPITALS ON (STREET_NAME)'),
        ('SID_CORE.COMMON.URBAN_PROPERTY_ADDRESS', 'SID_CORE.GOVERNANCE.DQ_ABBREVIATED ON (LOCALITY)'),
        ('SID_CORE.COMMON.URBAN_PROPERTY_ADDRESS', 'SID_CORE.GOVERNANCE.DQ_PLACEHOLDER ON (STREET_NR_FIRST)'),
        ('SID_CORE.COMMON.ACCOUNT', 'SNOWFLAKE.CORE.ACCEPTED_VALUES ON (STATUS, STATUS -> STATUS IN (''Ativa'', ''Encerrada''))') AS v (TBL, DMF);
BEGIN
    FOR r IN c DO
        stmt := 'ALTER TABLE ' || r.TBL || ' SET DATA_METRIC_SCHEDULE = ''USING CRON 0 6 * * * Europe/Lisbon''';
        EXECUTE IMMEDIATE :stmt;
        stmt := 'ALTER TABLE ' || r.TBL || ' ADD DATA METRIC FUNCTION ' || r.DMF;
        BEGIN
            EXECUTE IMMEDIATE :stmt;
            added := added + 1;
        EXCEPTION
            WHEN OTHER THEN
                IF (NOT CONTAINS(LOWER(SQLERRM), 'already')) THEN
                    RETURN 'CHECK FAILED (data metric functions): ' || r.TBL || ' ' || r.DMF || ': ' || SQLERRM;
                END IF;
                kept := kept + 1;
        END;
    END FOR;
    RETURN 'OK (data metric functions): ' || added || ' added, ' || kept || ' already in place';
END;
$$;
