-- =============================================================================
-- Semantic layer: the golden record and the audiences we can reach (SV_CUSTOMER_BASE)
-- One record per customer with the best name, e-mail and mobile SID holds, built from the data-quality
-- findings (2n_data_quality.sql): a value a detector proposes a fix for is replaced by the fix, a
-- value only the customer can confirm is marked so, and a contact that no longer reaches them (a
-- mobile since given to another customer) is not used. An organisation is reached through its
-- contact person (PartyRole 'Interlocutor da empresa'), as Customer 360 shows it.
--   Audience  who each channel reaches: consent for the channel (FCT_CONSENT_MONTH) and a contact that
--             works. FCT_REACHABLE_AUDIENCE holds it customer by customer for the latest month, with
--             the consent row access policy attached once masking is on (the PII tag has its masking
--             policies): roles without SID_PII_READER then see only the customers who consented.
--             FCT_AUDIENCE_MONTH counts it by month, channel and segment, with the contacts as
--             recorded and once the stewards' fixes are made.
-- The records are proposals: SID is fixed through a TMF701 data-stewardship process, not here.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_GOLDEN_RECORD: one row per customer, active or ceased.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_GOLDEN_RECORD (
    CUSTOMER_ID     NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    CUSTOMER_NUMBER VARCHAR      COMMENT 'Customer number',
    PARTY_ID        NUMBER(38,0) COMMENT 'Person or organisation that is the customer',
    PARTY_TYPE      VARCHAR      COMMENT 'Pessoa singular or Organização',
    IS_BUSINESS     BOOLEAN      COMMENT 'Business customer',
    STATUS          VARCHAR      COMMENT 'Ativo or Cessado',
    SEGMENT         VARCHAR      COMMENT 'Segment',
    BRAND           VARCHAR      COMMENT 'Brand',
    DISTRICT        VARCHAR      COMMENT 'District of the customer''s address',
    GOLDEN_NAME     VARCHAR      WITH TAG (SID_CORE.GOVERNANCE.PII = 'NAME') COMMENT 'Best name: as recorded, or as a detector corrects it (personal data: masked for roles without SID_PII_READER)',
    NAME_STATUS     VARCHAR      NOT NULL COMMENT 'Certo (as recorded), Corrigido (the record carries a fix to approve)',
    GOLDEN_EMAIL    VARCHAR      WITH TAG (SID_CORE.GOVERNANCE.PII = 'EMAIL') COMMENT 'Best e-mail: as recorded, or with its domain corrected; of the contact person for an organisation (masked as above)',
    EMAIL_STATUS    VARCHAR      NOT NULL COMMENT 'Certo, Corrigido or Em falta (none recorded)',
    GOLDEN_MOBILE   VARCHAR      WITH TAG (SID_CORE.GOVERNANCE.PII = 'PHONE') COMMENT 'Best mobile: as recorded; for a recycled number, the customer''s own SnowTelco mobile to confirm, if any (masked as above)',
    MOBILE_STATUS   VARCHAR      NOT NULL COMMENT 'Certo, A confirmar (recycled: own line proposed), Inválido (recycled, nothing to propose) or Em falta',
    MOBILE_LOST_DATE DATE        COMMENT 'For a recycled mobile, when its number started as another customer''s line',
    ADDRESS_STATUS  VARCHAR      NOT NULL COMMENT 'Certo, Corrigido (fixes from the CTT file) or A confirmar (door or postcode only the customer can tell)',
    TAX_ID_STATUS   VARCHAR      NOT NULL COMMENT 'Certo or A confirmar (check digit wrong)',
    COPIES          NUMBER(4,0)  NOT NULL COMMENT 'Copies of the customer to merge (billing or shop duplicates)',
    FINDINGS        NUMBER(4,0)  NOT NULL COMMENT 'Data-quality findings on the customer''s record: identifier, name, address, contact or a copy',
    FIXES_TO_APPROVE NUMBER(4,0) NOT NULL COMMENT 'Of those, findings with a fix a steward approves',
    TO_CONFIRM      NUMBER(4,0)  NOT NULL COMMENT 'Of those, findings only the customer can resolve',
    LEFTOVERS       NUMBER(4,0)  NOT NULL COMMENT 'Leftovers of the migration on the customer (old billing-system customer numbers, malformed or not), retired in bulk',
    DEFECTS         VARCHAR      COMMENT 'What was found on the record, the rules'' names joined',
    IS_CLEAN        BOOLEAN      NOT NULL COMMENT 'No findings on the record (leftovers of the migration aside)',
    CONSTRAINT PK_FCT_GOLDEN_RECORD PRIMARY KEY (CUSTOMER_ID) RELY
) COMMENT = 'Golden record: each customer''s best name, e-mail and mobile, with what the stewards approve and what only the customer can confirm'
AS
WITH c AS (
    SELECT CUSTOMER_ID, CUSTOMER_NUMBER, PARTY_ID, PARTY_TYPE, IS_BUSINESS, STATUS, SEGMENT, BRAND, DISTRICT FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER
), contact_party AS (
    -- who is reached: the person, or an organisation's first contact person
    SELECT c.CUSTOMER_ID, c.PARTY_ID AS REACH_PARTY_ID FROM c WHERE c.PARTY_TYPE <> 'Organização'
    UNION ALL
    SELECT c.CUSTOMER_ID, MIN(r.PARTY_ID)
    FROM c JOIN SID_ANALYTICS.ENGAGED_PARTY.PARTY_ROLE r ON r.ORGANIZATION_ID = c.PARTY_ID AND r.NAME = 'Interlocutor da empresa' AND r.PARTY_ID <> c.PARTY_ID
    WHERE c.PARTY_TYPE = 'Organização'
    GROUP BY 1
), name_ AS (
    SELECT c.CUSTOMER_ID, COALESCE(n.FORMATTED_NAME, o.NAME) AS NAME, n.INDIVIDUAL_NAME_ID
    FROM c
    LEFT JOIN SID_ANALYTICS.ENGAGED_PARTY.INDIVIDUAL_NAME n ON n.INDIVIDUAL_ID = c.PARTY_ID
    LEFT JOIN (
        SELECT ORGANIZATION_ID, TRADING_NAME AS NAME FROM SID_ANALYTICS.ENGAGED_PARTY.ORGANIZATION_NAME
        QUALIFY ROW_NUMBER() OVER (PARTITION BY ORGANIZATION_ID ORDER BY IFF(NAME_TYPE = 'Denominação social', 0, 1), ORGANIZATION_NAME_ID) = 1
    ) o ON o.ORGANIZATION_ID = c.PARTY_ID
    QUALIFY ROW_NUMBER() OVER (PARTITION BY c.CUSTOMER_ID ORDER BY n.INDIVIDUAL_NAME_ID) = 1
), email AS (
    SELECT p.CUSTOMER_ID, MIN_BY(e.EMAIL_ADDRESS, e.EMAIL_CONTACT_ID) AS EMAIL, MIN(e.EMAIL_CONTACT_ID) AS EMAIL_CONTACT_ID
    FROM contact_party p
    JOIN SID_ANALYTICS.ENGAGED_PARTY.PARTY_CONTACT_ABLE_VIA v ON v.PARTY_ID = p.REACH_PARTY_ID
    JOIN SID_ANALYTICS.COMMON.EMAIL_CONTACT e ON e.EMAIL_CONTACT_ID = v.CONTACT_MEDIUM_ID
    GROUP BY 1
), mobile AS (
    SELECT p.CUSTOMER_ID, MIN_BY(t.NUMBER, t.TELEPHONE_NUMBER_ID) AS MOBILE, MIN(t.TELEPHONE_NUMBER_ID) AS TELEPHONE_NUMBER_ID
    FROM contact_party p
    JOIN SID_ANALYTICS.ENGAGED_PARTY.PARTY_CONTACT_ABLE_VIA v ON v.PARTY_ID = p.REACH_PARTY_ID
    JOIN SID_ANALYTICS.COMMON.TELEPHONE_NUMBER t ON t.TELEPHONE_NUMBER_ID = v.CONTACT_MEDIUM_ID
    GROUP BY 1
), lost AS (
    -- when a recycled number started as another customer's line: from then on it reaches someone else
    SELECT r.DIALED_NUMBER, MIN(l.VALID_FOR_START_DATE_TIME)::DATE AS SINCE, l.CUSTOMER_ID
    FROM SID_ANALYTICS.RESOURCE.RESOURCE_NUMBER r
    JOIN SID_ANALYTICS.PRODUCT.PRODUCT_REALIZED_AS_RESOURCE pr ON pr.RESOURCE_ID = r.RESOURCE_NUMBER_ID
    JOIN SID_ANALYTICS.PRODUCT.ATOMIC_PRODUCT l ON l.ATOMIC_PRODUCT_ID = pr.PRODUCT_ID
    WHERE r.IS_OPERATIONAL AND l.STATUS = 'Ativo'
    GROUP BY r.DIALED_NUMBER, l.CUSTOMER_ID
), lost_for AS (
    SELECT m.CUSTOMER_ID, MIN(x.SINCE) AS SINCE
    FROM mobile m JOIN lost x ON x.DIALED_NUMBER = m.MOBILE AND x.CUSTOMER_ID <> m.CUSTOMER_ID
    GROUP BY 1
), f AS (
    SELECT * FROM SID_ANALYTICS.SEMANTIC.FCT_DQ_FINDING WHERE CUSTOMER_ID IS NOT NULL
), per AS (
    SELECT f.CUSTOMER_ID,
           COUNT_IF(f.DEFECT_CLASS <> 'Migration leftover') AS FINDINGS,
           COUNT_IF(f.DEFECT_CLASS <> 'Migration leftover' AND f.FIX = 'Corrigir' AND f.PROPOSED_VALUE IS NOT NULL) AS FIXES,
           COUNT_IF(f.DEFECT_CLASS <> 'Migration leftover' AND (f.FIX = 'Confirmar com o cliente' OR (f.FIX = 'Corrigir' AND f.PROPOSED_VALUE IS NULL))) AS TO_CONFIRM,
           COUNT_IF(f.DEFECT_CLASS = 'Migration leftover') AS LEFTOVERS,
           COUNT_IF(f.DEFECT_CLASS = 'Duplicate') AS COPIES,
           COUNT_IF(f.DEFECT_TYPE = 'NIF_CHECK_DIGIT') AS NIF_BAD,
           COUNT_IF(f.DEFECT_CLASS = 'Address' AND f.FIX = 'Confirmar com o cliente') AS ADDRESS_CONFIRM,
           COUNT_IF(f.DEFECT_CLASS = 'Address' AND f.FIX = 'Corrigir') AS ADDRESS_FIX,
           LISTAGG(DISTINCT IFF(f.DEFECT_CLASS = 'Migration leftover', NULL, r.RULE_NAME), '; ') WITHIN GROUP (ORDER BY IFF(f.DEFECT_CLASS = 'Migration leftover', NULL, r.RULE_NAME)) AS DEFECTS
    FROM f LEFT JOIN (SELECT DISTINCT DEFECT_TYPE, RULE_NAME FROM SID_ANALYTICS.SEMANTIC.FCT_DQ_RULE) r ON r.DEFECT_TYPE = f.DEFECT_TYPE
    GROUP BY 1
)
SELECT c.CUSTOMER_ID, c.CUSTOMER_NUMBER, c.PARTY_ID, c.PARTY_TYPE, c.IS_BUSINESS, c.STATUS, c.SEGMENT, c.BRAND, c.DISTRICT,
       COALESCE(nf.PROPOSED_VALUE, n.NAME), IFF(nf.PROPOSED_VALUE IS NOT NULL, 'Corrigido', 'Certo'),
       COALESCE(ef.PROPOSED_VALUE, e.EMAIL), CASE WHEN e.EMAIL IS NULL THEN 'Em falta' WHEN ef.PROPOSED_VALUE IS NOT NULL THEN 'Corrigido' ELSE 'Certo' END,
       IFF(mf.SID_ID IS NOT NULL, mf.PROPOSED_VALUE, m.MOBILE),
       CASE WHEN m.MOBILE IS NULL THEN 'Em falta' WHEN mf.SID_ID IS NULL THEN 'Certo' WHEN mf.PROPOSED_VALUE IS NOT NULL THEN 'A confirmar' ELSE 'Inválido' END,
       IFF(mf.SID_ID IS NOT NULL, lf.SINCE, NULL),
       CASE WHEN COALESCE(p.ADDRESS_CONFIRM, 0) > 0 THEN 'A confirmar' WHEN COALESCE(p.ADDRESS_FIX, 0) > 0 THEN 'Corrigido' ELSE 'Certo' END,
       IFF(COALESCE(p.NIF_BAD, 0) > 0, 'A confirmar', 'Certo'),
       COALESCE(p.COPIES, 0), COALESCE(p.FINDINGS, 0), COALESCE(p.FIXES, 0), COALESCE(p.TO_CONFIRM, 0), COALESCE(p.LEFTOVERS, 0),
       NULLIF(p.DEFECTS, ''), COALESCE(p.FINDINGS, 0) = 0
FROM c
LEFT JOIN name_ n ON n.CUSTOMER_ID = c.CUSTOMER_ID
LEFT JOIN email e ON e.CUSTOMER_ID = c.CUSTOMER_ID
LEFT JOIN mobile m ON m.CUSTOMER_ID = c.CUSTOMER_ID
LEFT JOIN per p ON p.CUSTOMER_ID = c.CUSTOMER_ID
LEFT JOIN lost_for lf ON lf.CUSTOMER_ID = c.CUSTOMER_ID
-- the name fix: the last proposal of the name rules, in the order they apply (capitals, then accents, then the letters)
LEFT JOIN (
    SELECT SID_ID, MAX_BY(PROPOSED_VALUE, DECODE(DEFECT_TYPE, 'NAME_UPPERCASE', 1, 'NAME_NO_ACCENTS', 2, 'NAME_TYPO', 3, 'NAME_SWAPPED', 4)) AS PROPOSED_VALUE
    FROM f WHERE DEFECT_CLASS = 'Name' AND PROPOSED_VALUE IS NOT NULL GROUP BY 1
) nf ON nf.SID_ID = n.INDIVIDUAL_NAME_ID
LEFT JOIN f ef ON ef.DEFECT_TYPE = 'EMAIL_TYPO' AND ef.SID_ID = e.EMAIL_CONTACT_ID
LEFT JOIN f mf ON mf.DEFECT_TYPE = 'PHONE_RECYCLED' AND mf.SID_ID = m.TELEPHONE_NUMBER_ID;

-- -----------------------------------------------------------------------------
-- FCT_REACHABLE_AUDIENCE: each customer and channel in the latest month: the consent, the contact as
-- recorded and as the golden record has it, and whether the channel reaches them.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_REACHABLE_AUDIENCE (
    MONTH_START     DATE         NOT NULL COMMENT 'Month of the consents (the latest)',
    CUSTOMER_ID     NUMBER(38,0) NOT NULL COMMENT 'Active customer',
    CHANNEL         VARCHAR      NOT NULL COMMENT 'E-mail, SMS or Chamada (phone call)',
    SEGMENT         VARCHAR      COMMENT 'Segment',
    BRAND           VARCHAR      COMMENT 'Brand',
    DISTRICT        VARCHAR      COMMENT 'District',
    IS_BUSINESS     BOOLEAN      COMMENT 'Business customer (reached through its contact person)',
    HAS_CONSENT     BOOLEAN      NOT NULL COMMENT 'The customer consents to marketing on the channel',
    CONTACT_STATUS  VARCHAR      NOT NULL COMMENT 'The contact''s status in the golden record (Certo, Corrigido, A confirmar, Inválido, Em falta)',
    HAS_RECORDED_CONTACT BOOLEAN NOT NULL COMMENT 'SID holds a contact for the channel, right or wrong',
    REACHES_AS_RECORDED BOOLEAN  NOT NULL COMMENT 'Consent, and the contact as recorded reaches the customer',
    REACHES_AFTER_FIX BOOLEAN    NOT NULL COMMENT 'Consent, and the golden record''s contact reaches them once the stewards'' fixes are made',
    CONSTRAINT PK_FCT_REACHABLE_AUDIENCE PRIMARY KEY (CUSTOMER_ID, CHANNEL) RELY
) COMMENT = 'Audiences: who each marketing channel reaches in the latest month, with consent and a contact that works'
AS
WITH m AS (SELECT MAX(MONTH_START) AS MONTH_START FROM SID_ANALYTICS.SEMANTIC.FCT_CONSENT_MONTH),
k AS (SELECT k.* FROM SID_ANALYTICS.SEMANTIC.FCT_CONSENT_MONTH k JOIN m ON m.MONTH_START = k.MONTH_START),
ch AS (SELECT * FROM VALUES ('E-mail'), ('SMS'), ('Chamada') AS v (CHANNEL))
SELECT m.MONTH_START, g.CUSTOMER_ID, ch.CHANNEL, g.SEGMENT, g.BRAND, g.DISTRICT, g.IS_BUSINESS,
       COALESCE(DECODE(ch.CHANNEL, 'E-mail', k.HAS_EMAIL_CONSENT, 'SMS', k.HAS_SMS_CONSENT, k.HAS_PHONE_CONSENT), FALSE),
       IFF(ch.CHANNEL = 'E-mail', g.EMAIL_STATUS, g.MOBILE_STATUS),
       IFF(ch.CHANNEL = 'E-mail', g.EMAIL_STATUS, g.MOBILE_STATUS) <> 'Em falta',
       COALESCE(DECODE(ch.CHANNEL, 'E-mail', k.HAS_EMAIL_CONSENT, 'SMS', k.HAS_SMS_CONSENT, k.HAS_PHONE_CONSENT), FALSE)
           AND IFF(ch.CHANNEL = 'E-mail', g.EMAIL_STATUS, g.MOBILE_STATUS) = 'Certo',
       COALESCE(DECODE(ch.CHANNEL, 'E-mail', k.HAS_EMAIL_CONSENT, 'SMS', k.HAS_SMS_CONSENT, k.HAS_PHONE_CONSENT), FALSE)
           AND IFF(ch.CHANNEL = 'E-mail', g.EMAIL_STATUS, g.MOBILE_STATUS) IN ('Certo', 'Corrigido', 'A confirmar')
FROM SID_ANALYTICS.SEMANTIC.FCT_GOLDEN_RECORD g
CROSS JOIN m CROSS JOIN ch
LEFT JOIN k ON k.CUSTOMER_ID = g.CUSTOMER_ID
WHERE g.STATUS = 'Ativo';

-- Consent decides who an analyst sees, once masking is on (the PII tag has its masking policies):
-- the table is rebuilt above, so the row access policy is attached again when it is.
EXECUTE IMMEDIATE $$
DECLARE
    masking_on INTEGER DEFAULT 0;
BEGIN
    SELECT COUNT(*) INTO :masking_on
    FROM TABLE(SID_CORE.INFORMATION_SCHEMA.POLICY_REFERENCES(REF_ENTITY_NAME => 'SID_CORE.GOVERNANCE.PII', REF_ENTITY_DOMAIN => 'TAG'));
    IF (masking_on > 0) THEN
        ALTER TABLE SID_ANALYTICS.SEMANTIC.FCT_REACHABLE_AUDIENCE ADD ROW ACCESS POLICY SID_CORE.GOVERNANCE.CONSENTED_ONLY ON (HAS_CONSENT);
        RETURN 'consent policy attached';
    END IF;
    RETURN 'masking off: consent policy not attached';
END;
$$;

-- -----------------------------------------------------------------------------
-- FCT_AUDIENCE_MONTH: the audience of each channel by month and segment: who consented, who has a
-- contact for it, who it reaches as recorded (a recycled mobile stops reaching them the month its
-- number went to another customer) and who it would reach with the stewards' fixes.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_AUDIENCE_MONTH (
    MONTH_START       DATE        NOT NULL COMMENT 'Month',
    CHANNEL           VARCHAR     NOT NULL COMMENT 'E-mail, SMS or Chamada',
    SEGMENT           VARCHAR     NOT NULL COMMENT 'Segment',
    BRAND             VARCHAR     NOT NULL COMMENT 'Brand',
    CUSTOMERS         NUMBER(9,0) NOT NULL COMMENT 'Active customers in the month',
    CONSENTED         NUMBER(9,0) NOT NULL COMMENT 'Of those, consenting to marketing on the channel',
    WITH_CONTACT      NUMBER(9,0) NOT NULL COMMENT 'Consenting, with a contact for the channel recorded',
    REACHED_AS_RECORDED NUMBER(9,0) NOT NULL COMMENT 'Consenting, and the contact as recorded reaches them that month',
    REACHED_AFTER_FIX NUMBER(9,0) NOT NULL COMMENT 'Consenting, and the golden record''s contact would reach them',
    CONSTRAINT PK_FCT_AUDIENCE_MONTH PRIMARY KEY (MONTH_START, CHANNEL, SEGMENT, BRAND) RELY
) COMMENT = 'Audiences by month: consent, a contact recorded, reached as recorded and once fixed, by channel and segment'
AS
WITH ch AS (SELECT * FROM VALUES ('E-mail'), ('SMS'), ('Chamada') AS v (CHANNEL)),
x AS (
    SELECT k.MONTH_START, ch.CHANNEL, g.SEGMENT, g.BRAND,
           COALESCE(DECODE(ch.CHANNEL, 'E-mail', k.HAS_EMAIL_CONSENT, 'SMS', k.HAS_SMS_CONSENT, k.HAS_PHONE_CONSENT), FALSE) AS CONSENT,
           IFF(ch.CHANNEL = 'E-mail', g.EMAIL_STATUS, g.MOBILE_STATUS) AS STATUS_,
           g.MOBILE_LOST_DATE
    FROM SID_ANALYTICS.SEMANTIC.FCT_CONSENT_MONTH k
    JOIN SID_ANALYTICS.SEMANTIC.FCT_GOLDEN_RECORD g ON g.CUSTOMER_ID = k.CUSTOMER_ID
    CROSS JOIN ch
)
SELECT MONTH_START, CHANNEL, COALESCE(SEGMENT, '(sem segmento)'), COALESCE(BRAND, '(sem marca)'),
       COUNT(*),
       COUNT_IF(CONSENT),
       COUNT_IF(CONSENT AND STATUS_ <> 'Em falta'),
       COUNT_IF(CONSENT AND REACHED),
       -- the fixes win back a corrected e-mail and a recycled mobile replaced by the customer's own line
       COUNT_IF(CONSENT AND (REACHED OR STATUS_ IN ('Corrigido', 'A confirmar')))
FROM (
    SELECT x.*, STATUS_ = 'Certo'
           OR (CHANNEL <> 'E-mail' AND STATUS_ IN ('A confirmar', 'Inválido') AND (MOBILE_LOST_DATE IS NULL OR MOBILE_LOST_DATE >= DATEADD(MONTH, 1, MONTH_START))) AS REACHED
    FROM x
)
GROUP BY 1, 2, 3, 4;
