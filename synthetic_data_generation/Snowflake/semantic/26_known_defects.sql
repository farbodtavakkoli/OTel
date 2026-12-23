-- =============================================================================
-- KNOWN_DEFECT: the answer key of SnowTelco's documented data-quality defects (Phase 4),
-- published for the analytics readers. SID holds the defects as an operator's systems
-- would: names and addresses keyed badly, stale contacts, people copied by a shop system
-- and by billing, leftovers of the 2019 BSS migration, and roaming records billed late.
-- The quality phase applies them and logs each in SID_RAW.SYNTH.KNOWN_DEFECT with its true
-- and its recorded value; this copy is rebuilt with the semantic layer, so it always
-- matches the SID load the layer was built from (90_checks.sql fails if it does not).
-- Use it to check what a data-quality tool finds against what is known to be wrong.
-- =============================================================================

CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.KNOWN_DEFECT (
    DEFECT_N        NUMBER(38,0)  NOT NULL COMMENT 'Number of the defect',
    DEFECT_CLASS    VARCHAR       NOT NULL COMMENT 'Name, Address, Contact, Identifier, Duplicate, Migration leftover or Late usage',
    DEFECT_TYPE     VARCHAR       NOT NULL COMMENT 'Kind of defect, e.g. NAME_UPPERCASE, POSTCODE_NO_SUFFIX, PHONE_RECYCLED, DUPLICATE_SHOP, LEGACY_ID, ROAMING_BILLED_LATE',
    RULE_CODE       VARCHAR       NOT NULL COMMENT 'Rule in synthetic/reference/dq_rules.csv that sets its rate',
    ACTION          VARCHAR       NOT NULL COMMENT 'UPDATE: a SID value changed from TRUE_VALUE to RECORDED_VALUE; INSERT: a SID record that should not exist; LOAD: a roaming record SID holds on a later bill, on no bill, or not at all',
    CUSTOMER_ID     NUMBER(38,0)  COMMENT 'SID Customer concerned (DIM_CUSTOMER.CUSTOMER_ID); NULL for orphan accounts and old tariffs',
    SID_TABLE       VARCHAR       NOT NULL COMMENT 'SID_CORE schema and table of the record, e.g. ENGAGED_PARTY.INDIVIDUAL_NAME',
    SID_COLUMN      VARCHAR       NOT NULL COMMENT 'Column that holds the defect',
    SID_ID          NUMBER(38,0)  NOT NULL COMMENT 'Primary key of the SID record (for a roaming record not received, the key it will have)',
    TRUE_VALUE      VARCHAR       WITH TAG (SID_CORE.GOVERNANCE.PII = 'DEFECT_VALUE') COMMENT 'What the value should be; NULL for a record that should not exist (personal data: masked for roles without SID_PII_READER)',
    RECORDED_VALUE  VARCHAR       WITH TAG (SID_CORE.GOVERNANCE.PII = 'DEFECT_VALUE') COMMENT 'What SID holds (masked as above)',
    DESCRIPTION     VARCHAR       COMMENT 'How the defect came about',
    INTRODUCED_ON   DATE          COMMENT 'When it came about: the day keyed, the migration, the day a TAP record arrived',
    CONSTRAINT PK_KNOWN_DEFECT PRIMARY KEY (DEFECT_N) RELY
) COMMENT = 'Answer key of the documented data-quality defects in SID (Phase 4): one row per defect, with its true and recorded value'
AS
SELECT DEFECT_N, DEFECT_CLASS, DEFECT_TYPE, RULE_CODE, ACTION, CUSTOMER_ID, SID_TABLE, SID_COLUMN, SID_ID,
       TRUE_VALUE, RECORDED_VALUE, DESCRIPTION, INTRODUCED_ON
FROM SID_RAW.SYNTH.KNOWN_DEFECT
ORDER BY DEFECT_N;
