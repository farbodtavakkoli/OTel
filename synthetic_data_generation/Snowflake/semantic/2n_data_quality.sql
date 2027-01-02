-- =============================================================================
-- Semantic layer: data quality, graded (SV_DATA_OFFICE)
-- What is wrong in SID's customer data and how to fix it, found from SID itself and the public
-- reference data an operator would license (the CTT postal street file, the most common Portuguese
-- given names and surnames), and graded against the answer key of the defects the data was built
-- with (KNOWN_DEFECT), as revenue assurance is (2e_revenue_assurance.sql). One detector per kind of
-- defect; each finding proposes the value to record instead where the data says what it should be.
--   Rules     the 23 data-quality rules of KNOWN_DEFECT other than late roaming usage, which revenue
--             assurance grades. Each detector reads only SID (never the answer key): a tax number
--             whose check digit is wrong, a name in capitals, a street abbreviated or in the old
--             billing system's capitals, a postcode without its suffix or whose digits disagree with
--             the street's CTT postcode, an e-mail domain misspelt, a contact mobile that is now
--             another customer's line, a person copied by the billing system or a shop system, and
--             what the migration left behind (old customer numbers, statuses, accounts, tariffs).
--   Grading   precision (how many findings are real defects) and recall (how many real defects are
--             found), rule by rule. The data metric functions that run every morning on SID_CORE
--             (setup/03_governance.sql) count the same rules; FCT_DQ_RULE shows each count beside
--             its detector's.
--   Personal  FCT_PII_COLUMN lists the personal data in SID (setup/03_governance.sql PII_COLUMN) with
--             what Snowflake's classifier found in the same columns.
-- A finding is a proposal: SID's parties are read-only through the TM Forum APIs, so a data steward
-- fixes them through a TMF701 process (SnowTelco AI's steward_record), never by writing to SID.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_DQ_FINDING: one row per value a detector finds wrong, with the customer, what is recorded,
-- what it proposes and whether the answer key holds that defect.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_DQ_FINDING (
    RULE_CODE       VARCHAR      NOT NULL COMMENT 'Data-quality rule (KNOWN_DEFECT.RULE_CODE), e.g. DQ_NIF_CHECK_DIGIT',
    DEFECT_TYPE     VARCHAR      NOT NULL COMMENT 'Kind of defect the detector looks for, e.g. NIF_CHECK_DIGIT',
    DEFECT_CLASS    VARCHAR      NOT NULL COMMENT 'Identifier, Name, Address, Contact, Duplicate or Migration leftover',
    SID_TABLE       VARCHAR      NOT NULL COMMENT 'SID_CORE table of the value, schema.table',
    SID_COLUMN      VARCHAR      NOT NULL COMMENT 'Its column',
    SID_ID          NUMBER(38,0) NOT NULL COMMENT 'ID of the row in that table',
    CUSTOMER_ID     NUMBER(38,0) COMMENT 'Customer the value belongs to, when there is one',
    RECORDED_VALUE  VARCHAR      WITH TAG (SID_CORE.GOVERNANCE.PII = 'DEFECT_VALUE') COMMENT 'What SID holds (personal data: masked for roles without SID_PII_READER)',
    PROPOSED_VALUE  VARCHAR      WITH TAG (SID_CORE.GOVERNANCE.PII = 'DEFECT_VALUE') COMMENT 'What to record instead, when the data says; NULL when only the customer can tell (masked as above)',
    FIX             VARCHAR      NOT NULL COMMENT 'Corrigir (correct the value), Confirmar com o cliente (ask the customer), Fundir (merge the copy into the customer) or Remover (retire the leftover)',
    IS_KNOWN_DEFECT BOOLEAN      NOT NULL COMMENT 'The answer key holds this defect: a true finding',
    PROPOSAL_IS_RIGHT BOOLEAN    COMMENT 'The proposed value is the answer key''s true value; NULL when nothing is proposed or the finding is not a defect',
    CONSTRAINT PK_FCT_DQ_FINDING PRIMARY KEY (DEFECT_TYPE, SID_TABLE, SID_COLUMN, SID_ID) RELY
) COMMENT = 'Data quality: every value a detector finds wrong in SID, with the fix it proposes, graded against the answer key'
AS
WITH cust AS (
    SELECT PARTY_ID, MIN(CUSTOMER_ID) AS CUSTOMER_ID FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER GROUP BY 1
), names AS (
    -- the people's names, with the customer they belong to
    SELECT n.INDIVIDUAL_NAME_ID, n.INDIVIDUAL_ID, n.FORMATTED_NAME, n.GIVEN_NAMES, n.FAMILY_NAMES, c.CUSTOMER_ID
    FROM SID_CORE.ENGAGED_PARTY.INDIVIDUAL_NAME n LEFT JOIN cust c ON c.PARTY_ID = n.INDIVIDUAL_ID
), shop_copy AS (
    -- a person who is no customer, has no role and shares a customer's tax number: a copy the duplicate rule merges,
    -- keyed again by a shop (often without accents), so the name rules leave it alone
    SELECT i.INDIVIDUAL_ID
    FROM SID_CORE.ENGAGED_PARTY.INDIVIDUAL i
    JOIN SID_CORE.ENGAGED_PARTY.PARTY p ON p.PARTY_ID = i.INDIVIDUAL_ID
    LEFT JOIN cust c ON c.PARTY_ID = i.INDIVIDUAL_ID
    WHERE RLIKE(p.ID, '[0-9]{9}') AND c.PARTY_ID IS NULL
      AND NOT EXISTS (SELECT 1 FROM SID_ANALYTICS.ENGAGED_PARTY.PARTY_ROLE r WHERE r.PARTY_ID = i.INDIVIDUAL_ID)
      AND EXISTS (SELECT 1 FROM SID_CORE.ENGAGED_PARTY.PARTY q JOIN cust k ON k.PARTY_ID = q.PARTY_ID WHERE q.ID = p.ID)
), family_word AS (
    SELECT n.INDIVIDUAL_NAME_ID, UPPER(w.VALUE::VARCHAR) AS U FROM names n, LATERAL SPLIT_TO_TABLE(n.FAMILY_NAMES, ' ') w
), portuguese AS (
    -- a name whose family names are all in the list of Portuguese surnames: foreign names keep their own spelling
    SELECT w.INDIVIDUAL_NAME_ID
    FROM family_word w
    LEFT JOIN (SELECT DISTINCT TRANSLATE(UPPER(SURNAME), 'ÁÀÂÃÉÊÍÓÔÕÚÇ', 'AAAAEEIOOOUC') AS PLAIN FROM SID_RAW.SYNTH.REF_SURNAME) f
      ON f.PLAIN = TRANSLATE(w.U, 'ÁÀÂÃÉÊÍÓÔÕÚÇ', 'AAAAEEIOOOUC')
    GROUP BY 1
    HAVING COUNT_IF(f.PLAIN IS NULL AND w.U NOT IN ('DA', 'DE', 'DO', 'DAS', 'DOS', 'E')) = 0
), given_ref AS (
    SELECT DISTINCT UPPER(NAME) AS U, NAME FROM SID_RAW.SYNTH.REF_FIRST_NAME
), family_ref AS (
    SELECT DISTINCT UPPER(SURNAME) AS U, SURNAME AS NAME FROM SID_RAW.SYNTH.REF_SURNAME
), known AS (
    -- every word a name may hold as written: the lists' names and the particles between them
    SELECT U FROM given_ref UNION SELECT U FROM family_ref
    UNION SELECT * FROM VALUES ('DA'), ('DE'), ('DO'), ('DAS'), ('DOS'), ('E') AS v (U)
), accented AS (
    -- a list name with accents, by its spelling without them
    SELECT TRANSLATE(U, 'ÁÀÂÃÉÊÍÓÔÕÚÇ', 'AAAAEEIOOOUC') AS PLAIN, MIN(NAME) AS NAME
    FROM (SELECT U, NAME FROM given_ref UNION SELECT U, NAME FROM family_ref)
    WHERE TRANSLATE(U, 'ÁÀÂÃÉÊÍÓÔÕÚÇ', 'AAAAEEIOOOUC') <> U GROUP BY 1
), proper AS (
    SELECT U, MIN(NAME) AS NAME FROM (SELECT U, NAME FROM given_ref UNION SELECT U, NAME FROM family_ref) GROUP BY 1
), name_word AS (
    SELECT n.INDIVIDUAL_NAME_ID, w.INDEX AS POS, w.VALUE::VARCHAR AS WORD, UPPER(w.VALUE::VARCHAR) AS U
    FROM names n, LATERAL SPLIT_TO_TABLE(n.FORMATTED_NAME, ' ') w
), pos AS (
    SELECT ROW_NUMBER() OVER (ORDER BY SEQ4()) - 1 AS P FROM TABLE(GENERATOR(ROWCOUNT => 24))
), unknown_word AS (
    SELECT w.* FROM name_word w LEFT JOIN known k ON k.U = w.U WHERE k.U IS NULL
), upper_fix AS (
    -- a name in capitals, each word as the lists spell it, the particles in lower case
    SELECT w.INDIVIDUAL_NAME_ID,
           LISTAGG(CASE WHEN w.U IN ('DA', 'DE', 'DO', 'DAS', 'DOS', 'E') THEN LOWER(w.WORD) ELSE COALESCE(p.NAME, INITCAP(w.WORD)) END, ' ')
               WITHIN GROUP (ORDER BY w.POS) AS PROPOSED
    FROM name_word w
    JOIN names n ON n.INDIVIDUAL_NAME_ID = w.INDIVIDUAL_NAME_ID AND n.FORMATTED_NAME = UPPER(n.FORMATTED_NAME)
    LEFT JOIN proper p ON p.U = w.U
    GROUP BY 1
), accent_fix AS (
    -- a name with a word that matches a list name only once its accents are taken away
    SELECT w.INDIVIDUAL_NAME_ID, LISTAGG(COALESCE(IFF(k.U IS NULL, a.NAME, NULL), w.WORD), ' ') WITHIN GROUP (ORDER BY w.POS) AS PROPOSED,
           COUNT_IF(k.U IS NULL AND a.NAME IS NOT NULL) AS FIXED
    FROM name_word w
    LEFT JOIN known k ON k.U = w.U
    LEFT JOIN accented a ON a.PLAIN = w.U
    GROUP BY 1
), typo_fix AS (
    -- a word after the first in no list that becomes a list surname with two adjacent letters swapped, or one letter changed
    SELECT INDIVIDUAL_NAME_ID, MIN(WORD) AS WORD, MIN_BY(FIXED, WORD) AS FIXED
    FROM (
        SELECT w.INDIVIDUAL_NAME_ID, w.WORD, f.NAME AS FIXED
        FROM unknown_word w JOIN pos ON pos.P < LENGTH(w.WORD) - 1
        JOIN family_ref f ON f.U = UPPER(SUBSTR(w.WORD, 1, pos.P) || SUBSTR(w.WORD, pos.P + 2, 1) || SUBSTR(w.WORD, pos.P + 1, 1) || SUBSTR(w.WORD, pos.P + 3))
        WHERE w.POS > 1
        UNION
        -- one letter changed, unless the change only restores an accent (the accent detector's)
        SELECT w.INDIVIDUAL_NAME_ID, w.WORD, f.NAME
        FROM unknown_word w JOIN family_ref f ON EDITDISTANCE(w.U, f.U) = 1 AND LENGTH(w.U) = LENGTH(f.U)
        WHERE w.POS > 1 AND TRANSLATE(f.U, 'ÁÀÂÃÉÊÍÓÔÕÚÇ', 'AAAAEEIOOOUC') <> w.U
    )
    GROUP BY 1
), field_word AS (
    SELECT n.INDIVIDUAL_NAME_ID, 'G' AS FIELD, UPPER(w.VALUE::VARCHAR) AS U FROM names n, LATERAL SPLIT_TO_TABLE(n.GIVEN_NAMES, ' ') w
    UNION ALL
    SELECT n.INDIVIDUAL_NAME_ID, 'F', UPPER(w.VALUE::VARCHAR) FROM names n, LATERAL SPLIT_TO_TABLE(n.FAMILY_NAMES, ' ') w
), swap AS (
    -- the given field holds surnames and no given name, the family field given names and no surname
    SELECT x.INDIVIDUAL_NAME_ID
    FROM (
        SELECT fw.INDIVIDUAL_NAME_ID, fw.FIELD, COUNT_IF(f.U IS NOT NULL AND g.U IS NULL) AS ONLY_SURNAME, COUNT_IF(g.U IS NOT NULL AND f.U IS NULL) AS ONLY_GIVEN
        FROM field_word fw LEFT JOIN family_ref f ON f.U = fw.U LEFT JOIN given_ref g ON g.U = fw.U
        GROUP BY 1, 2
    ) x
    GROUP BY 1
    HAVING MAX(IFF(x.FIELD = 'G', x.ONLY_SURNAME, 0)) > 0 AND MAX(IFF(x.FIELD = 'G', x.ONLY_GIVEN, 0)) = 0
       AND MAX(IFF(x.FIELD = 'F', x.ONLY_GIVEN, 0)) > 0 AND MAX(IFF(x.FIELD = 'F', x.ONLY_SURNAME, 0)) = 0
), lines AS (
    -- every working SnowTelco line and the customer it belongs to
    SELECT DISTINCT r.DIALED_NUMBER, l.CUSTOMER_ID
    FROM SID_ANALYTICS.RESOURCE.RESOURCE_NUMBER r
    JOIN SID_ANALYTICS.PRODUCT.PRODUCT_REALIZED_AS_RESOURCE pr ON pr.RESOURCE_ID = r.RESOURCE_NUMBER_ID
    JOIN SID_ANALYTICS.PRODUCT.ATOMIC_PRODUCT l ON l.ATOMIC_PRODUCT_ID = pr.PRODUCT_ID
    WHERE r.IS_OPERATIONAL AND l.STATUS = 'Ativo' AND l.CUSTOMER_ID IS NOT NULL
), own_mobile AS (
    SELECT CUSTOMER_ID, MIN(DIALED_NUMBER) AS NUMBER FROM lines WHERE STARTSWITH(DIALED_NUMBER, '9') GROUP BY 1
), recycled AS (
    SELECT t.TELEPHONE_NUMBER_ID, MIN(t.NUMBER) AS NUMBER, MIN(c.CUSTOMER_ID) AS CUSTOMER_ID
    FROM SID_CORE.COMMON.TELEPHONE_NUMBER t
    JOIN SID_ANALYTICS.ENGAGED_PARTY.PARTY_CONTACT_ABLE_VIA v ON v.CONTACT_MEDIUM_ID = t.TELEPHONE_NUMBER_ID
    JOIN cust c ON c.PARTY_ID = v.PARTY_ID
    JOIN lines o ON o.DIALED_NUMBER = t.NUMBER AND o.CUSTOMER_ID <> c.CUSTOMER_ID
    GROUP BY 1
), addr AS (
    -- each address with its customer (through the party it is a contact medium of) and its street without accents
    SELECT a.URBAN_PROPERTY_ADDRESS_ID, a.STREET_NAME, a.STREET_NR_FIRST, a.POST_CODE, a.LOCALITY, MIN(c.CUSTOMER_ID) AS CUSTOMER_ID,
           UPPER(TRANSLATE(a.STREET_NAME, 'áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ', 'aaaaeeioooucAAAAEEIOOOUC')) AS PLAIN,
           DECODE(SPLIT_PART(a.STREET_NAME, ' ', 1), 'R.', 'Rua', 'Av.', 'Avenida', 'Tv.', 'Travessa', SPLIT_PART(a.STREET_NAME, ' ', 1))
               || SUBSTR(a.STREET_NAME, POSITION(' ', a.STREET_NAME)) AS EXPANDED
    FROM SID_CORE.COMMON.URBAN_PROPERTY_ADDRESS a
    LEFT JOIN SID_ANALYTICS.COMMON.URBAN_PROPERTY_SUB_ADDRESS s ON s.GEOGRAPHIC_ADDRESS_ID = a.URBAN_PROPERTY_ADDRESS_ID
    LEFT JOIN SID_ANALYTICS.COMMON.ADDRESS_CONTACT_MEDIUM_ROLE r
      ON r.ABSTRACT_GEOGRAPHIC_ADDRESS_ID = COALESCE(s.URBAN_PROPERTY_SUB_ADDRESS_ID, a.URBAN_PROPERTY_ADDRESS_ID)
    LEFT JOIN SID_ANALYTICS.ENGAGED_PARTY.PARTY_CONTACT_ABLE_VIA v ON v.CONTACT_MEDIUM_ID = r.CONTACT_MEDIUM_ID
    LEFT JOIN cust c ON c.PARTY_ID = v.PARTY_ID
    GROUP BY 1, 2, 3, 4, 5
), street_one AS (
    -- the CTT street file: one spelling and one postcode per street name without accents and 4-digit area
    SELECT UPPER(TRANSLATE(STREET_NAME, 'áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ', 'aaaaeeioooucAAAAEEIOOOUC')) AS PLAIN, CP4,
           MIN(STREET_NAME) AS STREET_NAME, MIN(CP4 || '-' || CP3) AS POST_CODE, COUNT(DISTINCT CP3) AS SUFFIXES
    FROM SID_RAW.SYNTH.REF_POSTAL_STREET GROUP BY 1, 2
), roles AS (
    SELECT PARTY_ID, COUNT(*) AS N FROM SID_ANALYTICS.ENGAGED_PARTY.PARTY_ROLE GROUP BY 1
), shared_nif AS (
    -- people who share a nine-digit tax number with another party, and the customer among them
    SELECT i.INDIVIDUAL_ID, p.ID AS NIF, n.FORMATTED_NAME AS NAME, COALESCE(r.N, 0) AS ROLES, c.CUSTOMER_ID AS OWN,
           MAX(c.CUSTOMER_ID) OVER (PARTITION BY p.ID) AS NIF_CUSTOMER
    FROM SID_CORE.ENGAGED_PARTY.INDIVIDUAL i
    JOIN SID_CORE.ENGAGED_PARTY.PARTY p ON p.PARTY_ID = i.INDIVIDUAL_ID
    LEFT JOIN SID_CORE.ENGAGED_PARTY.INDIVIDUAL_NAME n ON n.INDIVIDUAL_ID = i.INDIVIDUAL_ID
    LEFT JOIN cust c ON c.PARTY_ID = i.INDIVIDUAL_ID
    LEFT JOIN roles r ON r.PARTY_ID = i.INDIVIDUAL_ID
    WHERE RLIKE(p.ID, '[0-9]{9}')
    QUALIFY COUNT(*) OVER (PARTITION BY p.ID) > 1
), legacy_spec AS (
    SELECT ENTITY_IDENTIFICATION_SPECIFICATION_ID AS SPEC FROM SID_CORE.COMMON.ENTITY_IDENTIFICATION
    WHERE RLIKE(VALUE, 'C[0-9]{8}') GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 1
), held AS (
    SELECT DISTINCT OFFERING_ID FROM SID_ANALYTICS.SEMANTIC.FCT_SUBSCRIPTION_MONTH
), d AS (
    -- Identifier: a nine-digit tax number whose check digit (modulo 11) is wrong. Only the customer can tell the right one.
    SELECT 'DQ_NIF_CHECK_DIGIT' AS RULE_CODE, 'NIF_CHECK_DIGIT' AS DEFECT_TYPE, 'Identifier' AS DEFECT_CLASS, 'ENGAGED_PARTY.PARTY' AS SID_TABLE,
           'ID' AS SID_COLUMN, p.PARTY_ID AS SID_ID, c.CUSTOMER_ID, p.ID AS RECORDED, NULL::VARCHAR AS PROPOSED, 'Confirmar com o cliente' AS FIX
    FROM SID_CORE.ENGAGED_PARTY.PARTY p LEFT JOIN cust c ON c.PARTY_ID = p.PARTY_ID
    WHERE RLIKE(p.ID, '[0-9]{9}')
      AND MOD(11 - MOD(9 * TRY_TO_NUMBER(SUBSTR(p.ID, 1, 1)) + 8 * TRY_TO_NUMBER(SUBSTR(p.ID, 2, 1)) + 7 * TRY_TO_NUMBER(SUBSTR(p.ID, 3, 1))
                     + 6 * TRY_TO_NUMBER(SUBSTR(p.ID, 4, 1)) + 5 * TRY_TO_NUMBER(SUBSTR(p.ID, 5, 1)) + 4 * TRY_TO_NUMBER(SUBSTR(p.ID, 6, 1))
                     + 3 * TRY_TO_NUMBER(SUBSTR(p.ID, 7, 1)) + 2 * TRY_TO_NUMBER(SUBSTR(p.ID, 8, 1)), 11), 11) % 10
          <> TRY_TO_NUMBER(SUBSTR(p.ID, 9, 1))
    UNION ALL
    -- Name: keyed in capitals.
    SELECT 'DQ_NAME_UPPERCASE', 'NAME_UPPERCASE', 'Name', 'ENGAGED_PARTY.INDIVIDUAL_NAME', 'FORMATTED_NAME', n.INDIVIDUAL_NAME_ID, n.CUSTOMER_ID,
           n.FORMATTED_NAME, u.PROPOSED, 'Corrigir'
    FROM names n JOIN upper_fix u ON u.INDIVIDUAL_NAME_ID = n.INDIVIDUAL_NAME_ID
    WHERE RLIKE(n.FORMATTED_NAME, '.*[A-Z]{3,}.*')
    UNION ALL
    -- Name: accents lost.
    SELECT 'DQ_NAME_NO_ACCENTS', 'NAME_NO_ACCENTS', 'Name', 'ENGAGED_PARTY.INDIVIDUAL_NAME', 'FORMATTED_NAME', n.INDIVIDUAL_NAME_ID, n.CUSTOMER_ID,
           n.FORMATTED_NAME, a.PROPOSED, 'Corrigir'
    FROM names n JOIN accent_fix a ON a.INDIVIDUAL_NAME_ID = n.INDIVIDUAL_NAME_ID AND a.FIXED > 0
    JOIN portuguese pt ON pt.INDIVIDUAL_NAME_ID = n.INDIVIDUAL_NAME_ID
    LEFT JOIN shop_copy sc ON sc.INDIVIDUAL_ID = n.INDIVIDUAL_ID
    WHERE n.FORMATTED_NAME <> UPPER(n.FORMATTED_NAME) AND sc.INDIVIDUAL_ID IS NULL
    UNION ALL
    -- Name: a surname misspelt.
    SELECT 'DQ_NAME_TYPO', 'NAME_TYPO', 'Name', 'ENGAGED_PARTY.INDIVIDUAL_NAME', 'FORMATTED_NAME', n.INDIVIDUAL_NAME_ID, n.CUSTOMER_ID,
           n.FORMATTED_NAME, REPLACE(n.FORMATTED_NAME, t.WORD, t.FIXED), 'Corrigir'
    FROM names n JOIN typo_fix t ON t.INDIVIDUAL_NAME_ID = n.INDIVIDUAL_NAME_ID
    LEFT JOIN shop_copy sc ON sc.INDIVIDUAL_ID = n.INDIVIDUAL_ID
    WHERE n.FORMATTED_NAME <> UPPER(n.FORMATTED_NAME) AND sc.INDIVIDUAL_ID IS NULL
    UNION ALL
    -- Name: given and family names keyed in each other's fields.
    SELECT 'DQ_NAME_SWAPPED', 'NAME_SWAPPED', 'Name', 'ENGAGED_PARTY.INDIVIDUAL_NAME', 'FORMATTED_NAME', n.INDIVIDUAL_NAME_ID, n.CUSTOMER_ID,
           n.FORMATTED_NAME, n.FAMILY_NAMES || ' ' || n.GIVEN_NAMES, 'Corrigir'
    FROM names n JOIN swap w ON w.INDIVIDUAL_NAME_ID = n.INDIVIDUAL_NAME_ID
    UNION ALL
    -- Contact: an e-mail domain that is a misspelling of a common one, or its brand with the wrong ending.
    SELECT 'DQ_EMAIL_TYPO', 'EMAIL_TYPO', 'Contact', 'COMMON.EMAIL_CONTACT', 'EMAIL_ADDRESS', e.EMAIL_CONTACT_ID, MIN(c.CUSTOMER_ID),
           e.EMAIL_ADDRESS,
           SPLIT_PART(e.EMAIL_ADDRESS, '@', 1) || '@' || CASE
               WHEN EDITDISTANCE(LOWER(SPLIT_PART(e.EMAIL_ADDRESS, '@', 2)), 'gmail.com') <= 2 THEN 'gmail.com'
               WHEN EDITDISTANCE(LOWER(SPLIT_PART(e.EMAIL_ADDRESS, '@', 2)), 'hotmail.com') <= 2 THEN 'hotmail.com'
               WHEN EDITDISTANCE(LOWER(SPLIT_PART(e.EMAIL_ADDRESS, '@', 2)), 'outlook.com') <= 2 THEN 'outlook.com'
               WHEN SPLIT_PART(LOWER(SPLIT_PART(e.EMAIL_ADDRESS, '@', 2)), '.', 1) = 'sapo' THEN 'sapo.pt'
               WHEN SPLIT_PART(LOWER(SPLIT_PART(e.EMAIL_ADDRESS, '@', 2)), '.', 1) = 'live' THEN 'live.com.pt'
               ELSE LOWER(SPLIT_PART(e.EMAIL_ADDRESS, '@', 2)) END,
           'Corrigir'
    FROM SID_CORE.COMMON.EMAIL_CONTACT e
    LEFT JOIN SID_ANALYTICS.ENGAGED_PARTY.PARTY_CONTACT_ABLE_VIA v ON v.CONTACT_MEDIUM_ID = e.EMAIL_CONTACT_ID
    LEFT JOIN cust c ON c.PARTY_ID = v.PARTY_ID
    WHERE LOWER(SPLIT_PART(e.EMAIL_ADDRESS, '@', 2)) NOT IN ('gmail.com', 'hotmail.com', 'sapo.pt', 'outlook.pt', 'live.com.pt', 'outlook.com')
      AND (EDITDISTANCE(LOWER(SPLIT_PART(e.EMAIL_ADDRESS, '@', 2)), 'gmail.com') <= 2 OR EDITDISTANCE(LOWER(SPLIT_PART(e.EMAIL_ADDRESS, '@', 2)), 'hotmail.com') <= 2
           OR EDITDISTANCE(LOWER(SPLIT_PART(e.EMAIL_ADDRESS, '@', 2)), 'outlook.com') <= 2
           OR SPLIT_PART(LOWER(SPLIT_PART(e.EMAIL_ADDRESS, '@', 2)), '.', 1) IN ('gmail', 'hotmail', 'sapo', 'outlook', 'live'))
    GROUP BY e.EMAIL_CONTACT_ID, e.EMAIL_ADDRESS
    UNION ALL
    -- Contact: a contact mobile that is now a line of another customer; proposed: the customer's own SnowTelco mobile, to confirm.
    SELECT 'DQ_PHONE_RECYCLED', 'PHONE_RECYCLED', 'Contact', 'COMMON.TELEPHONE_NUMBER', 'NUMBER', k.TELEPHONE_NUMBER_ID, k.CUSTOMER_ID, k.NUMBER,
           m.NUMBER, 'Confirmar com o cliente'
    FROM recycled k LEFT JOIN own_mobile m ON m.CUSTOMER_ID = k.CUSTOMER_ID
    UNION ALL
    -- Address: street type abbreviated (R., Av., Tv.); proposed as the CTT file spells the street in that postcode area.
    SELECT 'DQ_STREET_ABBREVIATED', 'STREET_ABBREVIATED', 'Address', 'COMMON.URBAN_PROPERTY_ADDRESS', 'STREET_NAME', a.URBAN_PROPERTY_ADDRESS_ID, a.CUSTOMER_ID,
           a.STREET_NAME, COALESCE(s.STREET_NAME, a.EXPANDED), 'Corrigir'
    FROM addr a
    LEFT JOIN street_one s ON s.CP4 = LEFT(a.POST_CODE, 4) AND s.PLAIN = UPPER(TRANSLATE(a.EXPANDED, 'áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ', 'aaaaeeioooucAAAAEEIOOOUC'))
    WHERE RLIKE(a.STREET_NAME, '[A-Za-z]{1,3}\\. .*')
    UNION ALL
    -- Address: a street still in the old billing system's mailing form (capitals, no accents); proposed from the CTT file.
    SELECT 'DQ_LEGACY_UPPER_ASCII', 'LEGACY_UPPER_ASCII', 'Address', 'COMMON.URBAN_PROPERTY_ADDRESS', 'STREET_NAME', a.URBAN_PROPERTY_ADDRESS_ID, a.CUSTOMER_ID,
           a.STREET_NAME, s.STREET_NAME, IFF(s.STREET_NAME IS NULL, 'Confirmar com o cliente', 'Corrigir')
    FROM addr a
    LEFT JOIN street_one s ON s.CP4 = LEFT(a.POST_CODE, 4) AND s.PLAIN = a.STREET_NAME
    WHERE a.STREET_NAME = UPPER(a.STREET_NAME) AND RLIKE(a.STREET_NAME, '.*[A-Z]{3,}.*') AND NOT RLIKE(a.STREET_NAME, '[A-Za-z]{1,3}\\. .*')
    UNION ALL
    -- Address: a locality keyed in an abbreviated or informal form (S. Pedro, V. N. de Famalicão, Lx).
    SELECT 'DQ_LOCALITY_VARIANT', 'LOCALITY_VARIANT', 'Address', 'COMMON.URBAN_PROPERTY_ADDRESS', 'LOCALITY', a.URBAN_PROPERTY_ADDRESS_ID, a.CUSTOMER_ID,
           a.LOCALITY, IFF(UPPER(TRIM(a.LOCALITY)) IN ('LX', 'LX.'), 'LISBOA',
                           REPLACE(REPLACE(REPLACE(UPPER(a.LOCALITY), 'V. N. ', 'VILA NOVA '), 'STA. ', 'SANTA '), 'S. ', 'SÃO ')),
           'Corrigir'
    FROM addr a
    WHERE RLIKE(a.LOCALITY, '[A-Za-z]{1,3}\\. .*') OR UPPER(TRIM(a.LOCALITY)) IN ('LX', 'LX.')
    UNION ALL
    -- Address: a postcode without its 3-digit suffix; proposed when the street has one postcode in the CTT file.
    SELECT 'DQ_POSTCODE_NO_SUFFIX', 'POSTCODE_NO_SUFFIX', 'Address', 'COMMON.URBAN_PROPERTY_ADDRESS', 'POST_CODE', a.URBAN_PROPERTY_ADDRESS_ID, a.CUSTOMER_ID,
           a.POST_CODE, IFF(s.SUFFIXES = 1, s.POST_CODE, NULL), IFF(s.SUFFIXES = 1, 'Corrigir', 'Confirmar com o cliente')
    FROM addr a
    LEFT JOIN street_one s ON s.CP4 = a.POST_CODE AND s.PLAIN = a.PLAIN
    WHERE RLIKE(a.POST_CODE, '[0-9]{4}')
    UNION ALL
    -- Address: two adjacent digits of the postcode swapped: the street is not in its postcode area, but is in the area a swap gives.
    SELECT 'DQ_POSTCODE_TRANSPOSED', 'POSTCODE_TRANSPOSED', 'Address', 'COMMON.URBAN_PROPERTY_ADDRESS', 'POST_CODE', a.URBAN_PROPERTY_ADDRESS_ID, a.CUSTOMER_ID,
           a.POST_CODE, MIN(sw.CP4 || SUBSTR(a.POST_CODE, 5)), 'Corrigir'
    FROM addr a
    JOIN pos ON pos.P <= 2 AND SUBSTR(a.POST_CODE, pos.P + 1, 1) <> SUBSTR(a.POST_CODE, pos.P + 2, 1)
    JOIN street_one sw ON sw.PLAIN = a.PLAIN
     AND sw.CP4 = SUBSTR(a.POST_CODE, 1, pos.P) || SUBSTR(a.POST_CODE, pos.P + 2, 1) || SUBSTR(a.POST_CODE, pos.P + 1, 1) || SUBSTR(a.POST_CODE, pos.P + 3, 2 - pos.P)
    LEFT JOIN street_one s ON s.CP4 = LEFT(a.POST_CODE, 4) AND s.PLAIN = a.PLAIN
    WHERE RLIKE(a.POST_CODE, '[0-9]{4}-[0-9]{3}') AND s.PLAIN IS NULL
    GROUP BY a.URBAN_PROPERTY_ADDRESS_ID, a.CUSTOMER_ID, a.POST_CODE
    UNION ALL
    -- Address: S/N typed in the door field, which the old billing system required.
    SELECT 'DQ_PLACEHOLDER_DOOR', 'PLACEHOLDER_DOOR', 'Address', 'COMMON.URBAN_PROPERTY_ADDRESS', 'STREET_NR_FIRST', a.URBAN_PROPERTY_ADDRESS_ID, a.CUSTOMER_ID,
           a.STREET_NR_FIRST, NULL, 'Confirmar com o cliente'
    FROM addr a WHERE UPPER(TRIM(a.STREET_NR_FIRST)) IN ('S/N', 'SN', 'S.N.')
    UNION ALL
    -- Address: no door number at all.
    SELECT 'DQ_DOOR_MISSING', 'DOOR_MISSING', 'Address', 'COMMON.URBAN_PROPERTY_ADDRESS', 'STREET_NR_FIRST', a.URBAN_PROPERTY_ADDRESS_ID, a.CUSTOMER_ID,
           NULL, NULL, 'Confirmar com o cliente'
    FROM addr a WHERE a.STREET_NR_FIRST IS NULL
    UNION ALL
    -- Migration leftover: the old billing system's placeholder birth date.
    SELECT 'DQ_PLACEHOLDER_BIRTH', 'PLACEHOLDER_BIRTH', 'Migration leftover', 'ENGAGED_PARTY.INDIVIDUAL', 'ALIVE_DURING', i.INDIVIDUAL_ID, c.CUSTOMER_ID,
           i.ALIVE_DURING, NULL, 'Confirmar com o cliente'
    FROM SID_CORE.ENGAGED_PARTY.INDIVIDUAL i LEFT JOIN cust c ON c.PARTY_ID = i.INDIVIDUAL_ID
    WHERE STARTSWITH(i.ALIVE_DURING, '1900-01-01')
    UNION ALL
    -- Duplicate: a person who is not a customer but has a customer's tax number: a copy made by the billing system
    -- (it holds a role) or left by an old shop system (no role). Merged into the customer.
    SELECT IFF(x.ROLES > 0, 'DQ_DUPLICATE_BILLING', 'DQ_DUPLICATE_SHOP'), IFF(x.ROLES > 0, 'DUPLICATE_BILLING', 'DUPLICATE_SHOP'), 'Duplicate',
           'ENGAGED_PARTY.INDIVIDUAL', 'INDIVIDUAL_ID', x.INDIVIDUAL_ID, x.NIF_CUSTOMER, x.NAME || ' (NIF ' || x.NIF || ')', NULL, 'Fundir'
    FROM shared_nif x
    WHERE x.OWN IS NULL AND x.NIF_CUSTOMER IS NOT NULL
    UNION ALL
    -- Migration leftover: old billing-system customer numbers kept as identifications, well formed or not.
    SELECT IFF(RLIKE(ei.VALUE, 'C[0-9]{8}'), 'DQ_MIGRATION_DATE', 'DQ_LEGACY_ID_MALFORMED'), IFF(RLIKE(ei.VALUE, 'C[0-9]{8}'), 'LEGACY_ID', 'LEGACY_ID_MALFORMED'),
           'Migration leftover', 'COMMON.ENTITY_IDENTIFICATION', 'VALUE', ei.ENTITY_IDENTIFICATION_ID, COALESCE(c.CUSTOMER_ID, dc.CUSTOMER_ID), ei.VALUE,
           IFF(RLIKE(ei.VALUE, 'C[0-9]{8}'), NULL, 'C' || LPAD(LEFT(REGEXP_REPLACE(ei.VALUE, '[^0-9]', ''), 8), 8, '0')),
           IFF(RLIKE(ei.VALUE, 'C[0-9]{8}'), 'Remover', 'Corrigir')
    FROM SID_CORE.COMMON.ENTITY_IDENTIFICATION ei
    JOIN legacy_spec ls ON ls.SPEC = ei.ENTITY_IDENTIFICATION_SPECIFICATION_ID
    LEFT JOIN cust c ON c.PARTY_ID = ei.ENTITY_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER dc ON dc.CUSTOMER_ID = ei.ENTITY_ID
    UNION ALL
    -- Migration leftover: statuses of the old billing system that the migration did not map.
    SELECT 'DQ_LEGACY_STATUS', 'LEGACY_STATUS', 'Migration leftover', 'COMMON.ACCOUNT', 'STATUS', a.ACCOUNT_ID, NULL, a.STATUS,
           IFF(a.STATUS = 'CANC', 'Encerrada', NULL), IFF(a.STATUS = 'CANC', 'Corrigir', 'Confirmar com o cliente')
    FROM SID_CORE.COMMON.ACCOUNT a WHERE a.STATUS NOT IN ('Ativa', 'Encerrada')
    UNION ALL
    SELECT 'DQ_LEGACY_STATUS', 'LEGACY_STATUS', 'Migration leftover', 'COMMON.ENTITY_SPECIFICATION', 'STATUS', s.ENTITY_SPECIFICATION_ID, NULL, s.STATUS,
           IFF(s.STATUS = 'INATIVO', 'Descontinuado', NULL), 'Corrigir'
    FROM SID_CORE.COMMON.ENTITY_SPECIFICATION s WHERE s.STATUS = UPPER(s.STATUS) AND RLIKE(s.STATUS, '[A-Z]{3,}')
    UNION ALL
    -- Migration leftover: billing accounts no customer holds.
    SELECT 'DQ_ORPHAN_ACCOUNTS', 'ORPHAN_ACCOUNT', 'Migration leftover', 'CUSTOMER.CUSTOMER_BILLING_ACCOUNT', 'CUSTOMER_BILLING_ACCOUNT_ID',
           a.CUSTOMER_BILLING_ACCOUNT_ID, NULL, a.CUSTOMER_BILLING_ACCOUNT_ID::VARCHAR, NULL, 'Remover'
    FROM SID_CORE.CUSTOMER.CUSTOMER_BILLING_ACCOUNT a
    LEFT JOIN (SELECT DISTINCT CUSTOMER_BILLING_ACCOUNT_ID FROM SID_CORE.CUSTOMER.CUSTOMER_POSSESES) p ON p.CUSTOMER_BILLING_ACCOUNT_ID = a.CUSTOMER_BILLING_ACCOUNT_ID
    WHERE p.CUSTOMER_BILLING_ACCOUNT_ID IS NULL
    UNION ALL
    -- Migration leftover: tariffs withdrawn before the data begins that nobody holds.
    SELECT 'DQ_LEGACY_TARIFFS', 'LEGACY_TARIFF', 'Migration leftover', 'PRODUCT.ATOMIC_PRODUCT_OFFERING_SPECIFICATION', 'ATOMIC_PRODUCT_OFFERING_SPECIFICATION_ID',
           o.ATOMIC_PRODUCT_OFFERING_SPECIFICATION_ID, NULL, o.NAME, NULL, 'Remover'
    FROM SID_ANALYTICS.PRODUCT.ATOMIC_PRODUCT_OFFERING_SPECIFICATION o
    LEFT JOIN held h ON h.OFFERING_ID = o.ATOMIC_PRODUCT_OFFERING_SPECIFICATION_ID
    WHERE h.OFFERING_ID IS NULL AND o.VALID_FOR_END_DATE_TIME < (SELECT MIN(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)
)
SELECT d.RULE_CODE, d.DEFECT_TYPE, d.DEFECT_CLASS, d.SID_TABLE, d.SID_COLUMN, d.SID_ID, d.CUSTOMER_ID, d.RECORDED, d.PROPOSED, d.FIX,
       k.SID_ID IS NOT NULL, IFF(k.SID_ID IS NULL OR d.PROPOSED IS NULL OR k.TRUE_VALUE IS NULL, NULL, d.PROPOSED = k.TRUE_VALUE)
FROM d
LEFT JOIN (SELECT DISTINCT DEFECT_TYPE, SID_TABLE, SID_COLUMN, SID_ID, TRUE_VALUE FROM SID_ANALYTICS.SEMANTIC.KNOWN_DEFECT) k
  ON k.DEFECT_TYPE = d.DEFECT_TYPE AND k.SID_TABLE = d.SID_TABLE AND k.SID_COLUMN = d.SID_COLUMN AND k.SID_ID = d.SID_ID
QUALIFY ROW_NUMBER() OVER (PARTITION BY d.DEFECT_TYPE, d.SID_TABLE, d.SID_COLUMN, d.SID_ID ORDER BY d.PROPOSED NULLS LAST) = 1;

-- -----------------------------------------------------------------------------
-- FCT_DQ_RULE: each rule, graded: what its detector found, how many of those are real defects
-- (precision), how many of the real ones it found (recall), how often its proposed value is right,
-- and the count of the data metric function that checks it every morning, where one does.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_DQ_RULE (
    RULE_CODE          VARCHAR      NOT NULL COMMENT 'Data-quality rule',
    DEFECT_TYPE        VARCHAR      NOT NULL COMMENT 'Kind of defect',
    DEFECT_CLASS       VARCHAR      NOT NULL COMMENT 'Identifier, Name, Address, Contact, Duplicate or Migration leftover',
    SID_TABLE          VARCHAR      NOT NULL COMMENT 'SID_CORE table it reads',
    RULE_NAME          VARCHAR      NOT NULL COMMENT 'What it checks, in words',
    KNOWN_DEFECTS      NUMBER(9,0)  NOT NULL COMMENT 'Defects of the kind in the answer key',
    FINDINGS           NUMBER(9,0)  NOT NULL COMMENT 'Values the detector found',
    TRUE_FINDINGS      NUMBER(9,0)  NOT NULL COMMENT 'Of those, defects of the answer key',
    PROPOSALS          NUMBER(9,0)  NOT NULL COMMENT 'True findings with a proposed value',
    RIGHT_PROPOSALS    NUMBER(9,0)  NOT NULL COMMENT 'Of those, the answer key''s true value',
    CUSTOMERS          NUMBER(9,0)  NOT NULL COMMENT 'Customers with a finding',
    DMF_NAME           VARCHAR      COMMENT 'Data metric function that counts the rule on SID_CORE every morning, if any',
    DMF_COUNT          NUMBER(9,0)  COMMENT 'Its count now (called once when the layer is built)',
    CONSTRAINT PK_FCT_DQ_RULE PRIMARY KEY (DEFECT_TYPE, SID_TABLE) RELY
) COMMENT = 'Data quality: each rule''s detector graded against the answer key, with its data metric function''s count'
AS
WITH dmf AS (
    -- the data metric functions on SID_CORE, called once: the same counts their schedule records every morning
    SELECT 'NIF_CHECK_DIGIT' AS DEFECT_TYPE, 'SID_CORE.GOVERNANCE.DQ_NIF_CHECK_DIGIT' AS DMF_NAME,
           SID_CORE.GOVERNANCE.DQ_NIF_CHECK_DIGIT(SELECT ID FROM SID_CORE.ENGAGED_PARTY.PARTY) AS N
    UNION ALL SELECT 'NAME_UPPERCASE', 'SID_CORE.GOVERNANCE.DQ_ALL_CAPITALS (FORMATTED_NAME)',
           SID_CORE.GOVERNANCE.DQ_ALL_CAPITALS(SELECT FORMATTED_NAME FROM SID_CORE.ENGAGED_PARTY.INDIVIDUAL_NAME)
    UNION ALL SELECT 'EMAIL_TYPO', 'SID_CORE.GOVERNANCE.DQ_EMAIL_DOMAIN_TYPO',
           SID_CORE.GOVERNANCE.DQ_EMAIL_DOMAIN_TYPO(SELECT EMAIL_ADDRESS FROM SID_CORE.COMMON.EMAIL_CONTACT)
    UNION ALL SELECT 'POSTCODE_NO_SUFFIX', 'SID_CORE.GOVERNANCE.DQ_POSTCODE_FORMAT',
           SID_CORE.GOVERNANCE.DQ_POSTCODE_FORMAT(SELECT POST_CODE FROM SID_CORE.COMMON.URBAN_PROPERTY_ADDRESS)
    UNION ALL SELECT 'STREET_ABBREVIATED', 'SID_CORE.GOVERNANCE.DQ_ABBREVIATED (STREET_NAME)',
           SID_CORE.GOVERNANCE.DQ_ABBREVIATED(SELECT STREET_NAME FROM SID_CORE.COMMON.URBAN_PROPERTY_ADDRESS)
    UNION ALL SELECT 'LEGACY_UPPER_ASCII', 'SID_CORE.GOVERNANCE.DQ_ALL_CAPITALS (STREET_NAME)',
           SID_CORE.GOVERNANCE.DQ_ALL_CAPITALS(SELECT STREET_NAME FROM SID_CORE.COMMON.URBAN_PROPERTY_ADDRESS)
    UNION ALL SELECT 'LOCALITY_VARIANT', 'SID_CORE.GOVERNANCE.DQ_ABBREVIATED (LOCALITY)',
           SID_CORE.GOVERNANCE.DQ_ABBREVIATED(SELECT LOCALITY FROM SID_CORE.COMMON.URBAN_PROPERTY_ADDRESS)
    UNION ALL SELECT 'PLACEHOLDER_DOOR', 'SID_CORE.GOVERNANCE.DQ_PLACEHOLDER (STREET_NR_FIRST)',
           SID_CORE.GOVERNANCE.DQ_PLACEHOLDER(SELECT STREET_NR_FIRST FROM SID_CORE.COMMON.URBAN_PROPERTY_ADDRESS)
    UNION ALL SELECT 'PLACEHOLDER_BIRTH', 'SID_CORE.GOVERNANCE.DQ_PLACEHOLDER (ALIVE_DURING)',
           SID_CORE.GOVERNANCE.DQ_PLACEHOLDER(SELECT ALIVE_DURING FROM SID_CORE.ENGAGED_PARTY.INDIVIDUAL)
    UNION ALL SELECT 'DUPLICATE_BILLING', 'SNOWFLAKE.CORE.DUPLICATE_COUNT (PARTY.ID): both kinds of copy',
           SNOWFLAKE.CORE.DUPLICATE_COUNT(SELECT ID FROM SID_CORE.ENGAGED_PARTY.PARTY)
    UNION ALL SELECT 'DUPLICATE_SHOP', 'SNOWFLAKE.CORE.DUPLICATE_COUNT (PARTY.ID): both kinds of copy',
           SNOWFLAKE.CORE.DUPLICATE_COUNT(SELECT ID FROM SID_CORE.ENGAGED_PARTY.PARTY)
    -- a system DMF with a lambda cannot be called by hand: the same condition, counted directly
    UNION ALL SELECT 'LEGACY_STATUS', 'SNOWFLAKE.CORE.ACCEPTED_VALUES (ACCOUNT.STATUS)',
           (SELECT COUNT_IF(STATUS NOT IN ('Ativa', 'Encerrada')) FROM SID_CORE.COMMON.ACCOUNT)
), names AS (
    SELECT * FROM VALUES
        ('NIF_CHECK_DIGIT', 'Tax number with a wrong check digit'), ('NAME_UPPERCASE', 'Name keyed in capitals'),
        ('NAME_NO_ACCENTS', 'Name that lost its accents'), ('NAME_TYPO', 'Surname misspelt'),
        ('NAME_SWAPPED', 'Given and family names in each other''s fields'), ('EMAIL_TYPO', 'Misspelt e-mail domain'),
        ('PHONE_RECYCLED', 'Contact mobile since given to another customer'), ('STREET_ABBREVIATED', 'Street type abbreviated'),
        ('LEGACY_UPPER_ASCII', 'Street in the old billing system''s capitals'), ('LOCALITY_VARIANT', 'Locality abbreviated or informal'),
        ('POSTCODE_NO_SUFFIX', 'Postcode without its suffix'), ('POSTCODE_TRANSPOSED', 'Two digits of a postcode swapped'),
        ('PLACEHOLDER_DOOR', 'S/N in the door field'), ('DOOR_MISSING', 'Door number missing'),
        ('PLACEHOLDER_BIRTH', 'Placeholder birth date (1900-01-01)'), ('DUPLICATE_BILLING', 'Copy of a customer made by the billing system'),
        ('DUPLICATE_SHOP', 'Copy of a customer left by an old shop system'), ('LEGACY_ID', 'Old billing-system customer number kept'),
        ('LEGACY_ID_MALFORMED', 'Old customer number stored malformed'), ('LEGACY_STATUS', 'Status code of the old billing system'),
        ('ORPHAN_ACCOUNT', 'Billing account with no customer'), ('LEGACY_TARIFF', 'Withdrawn tariff nobody holds') AS v (DEFECT_TYPE, RULE_NAME)
), k AS (
    SELECT DEFECT_TYPE, SID_TABLE, MIN(DEFECT_CLASS) AS DEFECT_CLASS, MIN(RULE_CODE) AS RULE_CODE, COUNT(DISTINCT SID_ID) AS N
    FROM SID_ANALYTICS.SEMANTIC.KNOWN_DEFECT WHERE DEFECT_CLASS <> 'Late usage' GROUP BY 1, 2
), f AS (
    SELECT DEFECT_TYPE, SID_TABLE, COUNT(*) AS N, COUNT_IF(IS_KNOWN_DEFECT) AS TP, COUNT_IF(IS_KNOWN_DEFECT AND PROPOSED_VALUE IS NOT NULL) AS PROPOSED,
           COUNT_IF(PROPOSAL_IS_RIGHT) AS RIGHT_, COUNT(DISTINCT CUSTOMER_ID) AS CUSTOMERS
    FROM SID_ANALYTICS.SEMANTIC.FCT_DQ_FINDING GROUP BY 1, 2
)
SELECT k.RULE_CODE, k.DEFECT_TYPE, k.DEFECT_CLASS, k.SID_TABLE, nm.RULE_NAME, k.N, COALESCE(f.N, 0), COALESCE(f.TP, 0), COALESCE(f.PROPOSED, 0),
       COALESCE(f.RIGHT_, 0), COALESCE(f.CUSTOMERS, 0), dmf.DMF_NAME, dmf.N
FROM k
LEFT JOIN f ON f.DEFECT_TYPE = k.DEFECT_TYPE AND f.SID_TABLE = k.SID_TABLE
LEFT JOIN dmf ON dmf.DEFECT_TYPE = k.DEFECT_TYPE AND (k.DEFECT_TYPE <> 'LEGACY_STATUS' OR k.SID_TABLE = 'COMMON.ACCOUNT')
JOIN names nm ON nm.DEFECT_TYPE = k.DEFECT_TYPE;

-- -----------------------------------------------------------------------------
-- FCT_PII_COLUMN: the personal data in SID, one row per column (PII_COLUMN), with the rows it holds
-- and what Snowflake's classifier made of it; and the columns the classifier calls personal that the
-- list leaves out, with why.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_PII_COLUMN (
    DATABASE_KIND     VARCHAR      NOT NULL COMMENT 'SID_CORE (the model, and its releases) or SID_ANALYTICS (the semantic layer''s copies)',
    SID_TABLE         VARCHAR      NOT NULL COMMENT 'Schema and table',
    COLUMN_NAME       VARCHAR      NOT NULL,
    CATEGORY          VARCHAR      COMMENT 'What it holds, the PII tag''s value (NAME, TAX_ID, EMAIL...); NULL when not tagged',
    MASKED_AS         VARCHAR      COMMENT 'What a role without SID_PII_READER sees',
    IS_TAGGED         BOOLEAN      NOT NULL COMMENT 'Tagged SID_CORE.GOVERNANCE.PII, so masked',
    ROWS_HELD         NUMBER(12,0) COMMENT 'Rows of the table',
    CLASSIFIER_CATEGORY VARCHAR    COMMENT 'Semantic category Snowflake''s classifier found (SYSTEM$CLASSIFY), if any',
    CLASSIFIER_PRIVACY VARCHAR     COMMENT 'IDENTIFIER, QUASI_IDENTIFIER or SENSITIVE',
    AGREEMENT         VARCHAR      NOT NULL COMMENT 'Ambos (both), Só a lista (only our list), Só o classificador (only the classifier) or Nenhum',
    WHY               VARCHAR      COMMENT 'Why the list and the classifier differ',
    CONSTRAINT PK_FCT_PII_COLUMN PRIMARY KEY (DATABASE_KIND, SID_TABLE, COLUMN_NAME) RELY
) COMMENT = 'Data quality: the personal data in SID, column by column, masked by role, against Snowflake''s classifier'
AS
WITH rows_ AS (
    SELECT TABLE_SCHEMA || '.' || TABLE_NAME AS T, ROW_COUNT FROM SID_CORE.INFORMATION_SCHEMA.TABLES
    UNION ALL SELECT TABLE_SCHEMA || '.' || TABLE_NAME, ROW_COUNT FROM SID_ANALYTICS.INFORMATION_SCHEMA.TABLES WHERE TABLE_SCHEMA = 'SEMANTIC'
), l AS (
    SELECT DATABASE_KIND, TABLE_SCHEMA || '.' || TABLE_NAME AS T, COLUMN_NAME, CATEGORY, MASKED_AS FROM SID_CORE.GOVERNANCE.PII_COLUMN
), k AS (
    SELECT 'SID_CORE' AS DATABASE_KIND, TABLE_SCHEMA || '.' || TABLE_NAME AS T, COLUMN_NAME, SEMANTIC_CATEGORY, PRIVACY_CATEGORY
    FROM SID_CORE.GOVERNANCE.PII_CLASSIFICATION
), j AS (
    SELECT COALESCE(l.DATABASE_KIND, k.DATABASE_KIND) AS DATABASE_KIND, COALESCE(l.T, k.T) AS T, COALESCE(l.COLUMN_NAME, k.COLUMN_NAME) AS COLUMN_NAME,
           l.CATEGORY, l.MASKED_AS, k.SEMANTIC_CATEGORY, k.PRIVACY_CATEGORY,
           l.CATEGORY IS NOT NULL AS IN_LIST, k.PRIVACY_CATEGORY IS NOT NULL AS IN_CLASSIFIER, k.T IS NOT NULL AS CLASSIFIED
    FROM l FULL OUTER JOIN k ON k.DATABASE_KIND = l.DATABASE_KIND AND k.T = l.T AND k.COLUMN_NAME = l.COLUMN_NAME
)
SELECT j.DATABASE_KIND, j.T, j.COLUMN_NAME, j.CATEGORY, j.MASKED_AS, j.IN_LIST, r.ROW_COUNT, j.SEMANTIC_CATEGORY, j.PRIVACY_CATEGORY,
       CASE WHEN j.IN_LIST AND j.IN_CLASSIFIER THEN 'Ambos' WHEN j.IN_LIST THEN 'Só a lista' WHEN j.IN_CLASSIFIER THEN 'Só o classificador' ELSE 'Nenhum' END,
       CASE WHEN j.IN_LIST AND j.IN_CLASSIFIER THEN NULL
            WHEN j.IN_CLASSIFIER AND ENDSWITH(j.COLUMN_NAME, '_ID') THEN 'A surrogate key of SID: it identifies a row, not a person'
            WHEN j.IN_LIST AND j.DATABASE_KIND = 'SID_ANALYTICS' THEN 'A copy in the semantic layer, which the classifier was not run on'
            WHEN j.IN_LIST AND NOT j.CLASSIFIED THEN 'The table holds no rows yet: tagged so that what is loaded later is masked'
            WHEN j.IN_LIST AND j.CATEGORY IN ('PHONE') THEN 'Portuguese numbers without the +351 prefix, which the classifier does not recognise'
            WHEN j.IN_LIST AND j.CATEGORY IN ('ADDRESS', 'POSTCODE') THEN 'Part of a Portuguese address, which the classifier does not recognise on its own'
            WHEN j.IN_LIST AND j.CATEGORY = 'BIRTH_DATE' THEN 'Held as a SID time period (1968-01-26/), not as a date'
            WHEN j.IN_LIST AND j.CATEGORY = 'LOCATION' THEN 'A point as text (POINT(lon lat)), not as coordinates'
            WHEN j.IN_LIST AND j.CATEGORY IN ('SECRET', 'PAYMENT', 'ID_DOCUMENT') THEN 'A secret or document number of a Portuguese form the classifier does not recognise'
            WHEN j.IN_LIST THEN 'Not recognised by the classifier in the 10,000 rows it sampled'
            ELSE NULL END
FROM j LEFT JOIN rows_ r ON r.T = j.T
WHERE j.IN_LIST OR j.IN_CLASSIFIER;
