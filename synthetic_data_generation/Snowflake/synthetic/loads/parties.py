"""Parties: people, organizations, names, identity documents, contact media,
addresses, customers, organization structures, credit profiles, bank accounts
and payment methods."""
from __future__ import annotations

from sidload import Entity, Link

from .catalog import pm_spec_k
from .ids import W, sid

# Account holder (or, for organizations, the head office) of each customer.
HOLDER = f"""(SELECT c.*, cl.CHURN_DATE, cl.CHURN_REASON,
        IFF(c.IS_ORGANIZATION, {sid("ORG", "c.CUST_N")}, {sid("PERSON", "c.CUST_N")}) AS PARTY_SID,
        IFF(c.IS_ORGANIZATION, 5000000 + c.CUST_N, c.CUST_N) AS CONTACT_PERSON_N
 FROM {W}.W_CUSTOMER c JOIN {W}.W_CUST_LIFE cl USING (CUST_N))"""

FULL_NAME = ("n.GIVEN1 || COALESCE(' ' || n.GIVEN2, '') || COALESCE(' ' || n.FAMILY_MOTHER, '') || ' ' || n.FAMILY_FATHER")

PERSON = f"""{W}.W_PERSON p
JOIN {W}.W_PERSON_NAME n ON n.PERSON_N = p.PERSON_N
JOIN {W}.W_PERSON_ID i ON i.PERSON_N = p.PERSON_N
JOIN {W}.W_CUSTOMER c ON c.CUST_N = p.CUST_N
JOIN {W}.W_CUST_LIFE cl ON cl.CUST_N = p.CUST_N"""

# An account holder whose contract ended on their death ('Falecimento do titular') died
# 1-8 weeks before the family cancelled it (est.); company contacts do not.
DEATH_DATE = ("IFF(NOT p.IS_CONTACT_PERSON AND cl.CHURN_REASON = 'Falecimento do titular', "
              "GREATEST(c.ACQ_DATE, DATEADD(day, -(7 + MOD(ABS(HASH(p.PERSON_N, 'death')), 50)), cl.CHURN_DATE)), NULL)")

# Payment methods end when the customer leaves and the last bill is settled.
PM_SOURCE = f"""{W}.W_CUSTOMER c
JOIN {W}.W_CUST_LIFE cl ON cl.CUST_N = c.CUST_N
LEFT JOIN (SELECT CUST_N, MAX(PAID_DATE) AS LAST_PAID FROM {W}.W_PAYMENT GROUP BY CUST_N) lp ON lp.CUST_N = c.CUST_N"""
PM_END = "IFF(cl.CHURN_DATE IS NULL, NULL, GREATEST(cl.CHURN_DATE, COALESCE(lp.LAST_PAID, cl.CHURN_DATE))::TIMESTAMP_NTZ)"

# Organization units with their place in the hierarchy (UNIT_IDX numbers a company's
# departments and cost centres 1, 2, 3 ...; the head office is 0).
ORG = f"""(SELECT o.*, c.ACQ_DATE, cl.CHURN_DATE, ch.PARENT_ORG_N IS NOT NULL AS HAS_CHILDREN,
        ROW_NUMBER() OVER (PARTITION BY o.CUST_N ORDER BY IFF(o.ORG_UNIT_TYPE = 'HEAD', 0, 1), o.ORG_N) - 1 AS UNIT_IDX
 FROM {W}.W_ORG o
 JOIN {W}.W_CUSTOMER c ON c.CUST_N = o.CUST_N
 JOIN {W}.W_CUST_LIFE cl ON cl.CUST_N = o.CUST_N
 LEFT JOIN (SELECT DISTINCT PARENT_ORG_N FROM {W}.W_ORG WHERE PARENT_ORG_N IS NOT NULL) ch ON ch.PARENT_ORG_N = o.ORG_N)"""


def specs() -> list:
    s: list = []
    # --- people -----------------------------------------------------------------------
    s.append(Entity(
        "INDIVIDUAL", PERSON, sid("PERSON", "p.PERSON_N"),
        {"PARTY.ID": "i.NIF",
         "PARTY.VALID_FOR_START_DATE_TIME": "c.ACQ_DATE::TIMESTAMP_NTZ",
         "PARTY.VALID_FOR_END_DATE_TIME": f"({DEATH_DATE})::TIMESTAMP_NTZ",
         "GENDER": "IFF(p.GENDER = 'F', 'Feminino', 'Masculino')",
         "NATIONALITY": "p.NATIONALITY",
         "ALIVE_DURING": f"TO_VARCHAR(p.BIRTH_DATE, 'YYYY-MM-DD') || '/' || COALESCE(TO_VARCHAR({DEATH_DATE}, 'YYYY-MM-DD'), '')"},
        label="individuals (account holders and company contacts)"))
    s.append(Entity(
        "INDIVIDUAL_NAME", PERSON, sid("PERSON_NAME", "p.PERSON_N"),
        {"INDIVIDUAL_ID": sid("PERSON", "p.PERSON_N"), "PARTY_ID": sid("PERSON", "p.PERSON_N"), "LANGUAGE_ID": sid("LANGUAGE", "1"),
         "GIVEN_NAMES": "n.GIVEN1 || COALESCE(' ' || n.GIVEN2, '')",
         "FAMILY_NAMES": "COALESCE(n.FAMILY_MOTHER || ' ', '') || n.FAMILY_FATHER",
         "PREFERRED_GIVEN_NAME": "n.GIVEN1",
         "FORMATTED_NAME": FULL_NAME,   # names keyed in capitals are a logged defect (02_world_93)
         "LEGAL_NAME": FULL_NAME,
         "FORM_OF_ADDRESS": "IFF(p.GENDER = 'F', 'Sra.', 'Sr.')",
         "PARTY_NAME.VALID_FOR_START_DATE_TIME": "c.ACQ_DATE::TIMESTAMP_NTZ"},
        label="individual names"))
    s.append(Entity(
        "NATIONAL_IDENTITY_CARD_IDENTIFICATION", PERSON, sid("PERSON_ID_DOC", "p.PERSON_N"),
        {"CARD_NR": "i.CITIZEN_CARD_NR", "INDIVIDUAL_ID": sid("PERSON", "p.PERSON_N"),
         "ISSUE_DATE": "i.ID_ISSUE_DATE::TIMESTAMP_NTZ",
         "VALID_FOR_START_DATE_TIME": "i.ID_ISSUE_DATE::TIMESTAMP_NTZ",
         "VALID_FOR_END_DATE_TIME": "DATEADD(year, 10, i.ID_ISSUE_DATE)::TIMESTAMP_NTZ"},
        where="i.CITIZEN_CARD_NR IS NOT NULL", label="citizen cards (Cartão de Cidadão)"))
    s.append(Entity(
        "PASSPORT_IDENTIFICATION", PERSON, sid("PERSON_ID_DOC", "p.PERSON_N"),
        {"PASSPORT_NR": "i.PASSPORT_NR", "PASSPORT_TYPE": "'Ordinário'",
         "ISSUING_COUNTRY": "CASE p.NATIONALITY WHEN 'Brasileira' THEN 'Brasil' WHEN 'Britânica' THEN 'Reino Unido' "
                            "WHEN 'Cabo-verdiana' THEN 'Cabo Verde' WHEN 'Ucraniana' THEN 'Ucrânia' WHEN 'Indiana' THEN 'Índia' "
                            "WHEN 'Francesa' THEN 'França' WHEN 'Romena' THEN 'Roménia' ELSE 'Itália' END",
         "INDIVIDUAL_ID": sid("PERSON", "p.PERSON_N"),
         "ISSUE_DATE": "i.ID_ISSUE_DATE::TIMESTAMP_NTZ",
         "VALID_FOR_START_DATE_TIME": "i.ID_ISSUE_DATE::TIMESTAMP_NTZ",
         "VALID_FOR_END_DATE_TIME": "DATEADD(year, 10, i.ID_ISSUE_DATE)::TIMESTAMP_NTZ"},
        where="i.PASSPORT_NR IS NOT NULL", label="passports (foreign residents)"))

    # --- organizations: head offices, departments, cost centres ----------------------------
    org_values = {
        "PARTY.ID": "IFF(o.ORG_UNIT_TYPE = 'HEAD', o.NIPC, o.NIPC || '-' || LPAD(o.UNIT_IDX::VARCHAR, 3, '0'))",
        "PARTY.VALID_FOR_START_DATE_TIME": "o.ACQ_DATE::TIMESTAMP_NTZ",
        "IS_LEGAL_ENTITY": "o.ORG_UNIT_TYPE = 'HEAD'",
        "TYPE": "CASE WHEN o.ORG_UNIT_TYPE = 'DEPARTMENT' THEN 'Departamento' WHEN o.ORG_UNIT_TYPE = 'COST_CENTRE' THEN 'Centro de custo' "
                "WHEN o.CUST_TYPE = 'PUB' THEN 'Entidade pública' WHEN o.LEGAL_NAME LIKE '%S.A.' THEN 'Sociedade anónima' "
                "WHEN o.LEGAL_NAME LIKE '%Unipessoal%' THEN 'Sociedade unipessoal por quotas' ELSE 'Sociedade por quotas' END",
    }
    s.append(Entity("COMPOSITE_ORGANIZATION", ORG + " o", sid("ORG", "o.ORG_N"), org_values,
                    where="o.HAS_CHILDREN", label="organizations with internal structure"))
    s.append(Entity("ATOMIC_ORGANIZATION", ORG + " o", sid("ORG", "o.ORG_N"), org_values,
                    where="NOT o.HAS_CHILDREN", label="organizations without internal structure"))
    s.append(Entity(
        "ORGANIZATION_NAME", ORG + " o", sid("ORG_NAME", "o.ORG_N"),
        {"TRADING_NAME": "o.LEGAL_NAME", "NAME_TYPE": "IFF(o.ORG_UNIT_TYPE = 'HEAD', 'Denominação social', 'Designação interna')",
         "ORGANIZATION_ID": sid("ORG", "o.ORG_N"), "PARTY_ID": sid("ORG", "o.ORG_N"), "LANGUAGE_ID": sid("LANGUAGE", "1"),
         "VALID_FOR_START_DATE_TIME": "o.ACQ_DATE::TIMESTAMP_NTZ"},
        label="organization names"))
    s.append(Link(
        "ORGANIZATION_DECOMPOSITION_COMPONENT", ORG + " o",
        {"ORGANIZATION_DECOMPOSITION_COMPONENT_ID": sid("ORG_DECOMP", "o.ORG_N"),
         "COMPOSITE_ORGANIZATION_ID": sid("ORG", "o.PARENT_ORG_N"), "ORGANIZATION_ID": sid("ORG", "o.ORG_N"),
         "ORGANIZATION_DECOMPOSITION_TYPE_ID": sid("ORG_DECOMP_TYPE", "IFF(o.ORG_UNIT_TYPE = 'DEPARTMENT', 1, 2)"),
         "VALID_FOR_START_DATE_TIME": "o.ACQ_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "o.CHURN_DATE::TIMESTAMP_NTZ"},
        where="o.PARENT_ORG_N IS NOT NULL", label="head office -> department -> cost centre"))

    # --- customers (party role) -------------------------------------------------------------
    s.append(Entity(
        "CUSTOMER", HOLDER + f" c JOIN {W}.L_SEGMENT g ON g.CUST_TYPE = c.CUST_TYPE", sid("CUSTOMER", "c.CUST_N"),
        {"PARTY_ID": "c.PARTY_SID",
         "ORGANIZATION_ID": f"IFF(c.IS_ORGANIZATION, {sid('ORG', 'c.CUST_N')}, NULL)",
         "PARTY_ROLE_SPECIFICATION_ID": sid("PARTY_ROLE_SPEC", "g.SEG_N"),
         "ENTITY_SPECIFICATION_ID": sid("PARTY_ROLE_SPEC", "g.SEG_N"),
         "PARTY_ROLE.STATUS": "IFF(c.CHURN_DATE IS NULL, 'Ativo', 'Cessado')",
         "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "c.ACQ_DATE::TIMESTAMP_NTZ",
         "PARTY_ROLE.VALID_FOR_END_DATE_TIME": "c.CHURN_DATE::TIMESTAMP_NTZ",
         "CUSTOMER_RANK": "CASE WHEN c.CUST_TYPE IN ('CORP', 'PUB') THEN 'Platina' "
                          "WHEN DATEDIFF(year, c.ACQ_DATE, '<% end_date %>') >= 10 THEN 'Ouro' "
                          "WHEN DATEDIFF(year, c.ACQ_DATE, '<% end_date %>') >= 4 THEN 'Prata' ELSE 'Bronze' END",
         "ROOT_ENTITY.ID": "LPAD((100000000 + c.CUST_N)::VARCHAR, 9, '0')",
         "ROOT_ENTITY.NAME": "g.NAME",
         "ROOT_ENTITY.DESCRIPTION": "c.BRAND || IFF(c.CHURN_REASON IS NOT NULL, ' | Motivo de saída: ' || c.CHURN_REASON, '')"},
        label="customers"))
    # Each organization customer names a contact person.
    s.append(Entity(
        "PARTY_ROLE", HOLDER + " c", sid("CONTACT_ROLE", "c.CUST_N"),
        {"PARTY_ID": sid("PERSON", "c.CONTACT_PERSON_N"), "ORGANIZATION_ID": sid("ORG", "c.CUST_N"),
         "PARTY_ROLE_SPECIFICATION_ID": sid("PARTY_ROLE_SPEC", "100"), "ENTITY_SPECIFICATION_ID": sid("PARTY_ROLE_SPEC", "100"),
         "PARTY_ROLE.STATUS": "IFF(c.CHURN_DATE IS NULL, 'Ativo', 'Cessado')",
         "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "c.ACQ_DATE::TIMESTAMP_NTZ",
         "ROOT_ENTITY.NAME": "'Interlocutor da empresa'"},
        where="c.IS_ORGANIZATION", label="company contact persons"))

    # --- contact media ----------------------------------------------------------------------
    s.append(Entity(
        "EMAIL_CONTACT", PERSON + f"\nJOIN {W}.W_PERSON_EMAIL e ON e.PERSON_N = p.PERSON_N", sid("EMAIL", "p.PERSON_N"),
        {"EMAIL_ADDRESS": "e.EMAIL_ADDRESS",
         "VALID_FOR_START_DATE_TIME": "c.ACQ_DATE::TIMESTAMP_NTZ",
         "ROOT_ENTITY.NAME": "'Email'", "CONTACT_MEDIUM_SPECIFICATION_ID": sid("CONTACT_MEDIUM_SPEC", "1")},
        where="i.HAS_EMAIL", label="email addresses"))
    s.append(Entity(
        "TELEPHONE_NUMBER", PERSON, sid("PHONE", "p.PERSON_N"),
        {"NUMBER": "i.CONTACT_MOBILE", "TYPE": "'Telemóvel'",
         "VALID_FOR_START_DATE_TIME": "c.ACQ_DATE::TIMESTAMP_NTZ",
         "ROOT_ENTITY.NAME": "'Telefone de contacto'", "CONTACT_MEDIUM_SPECIFICATION_ID": sid("CONTACT_MEDIUM_SPEC", "2")},
        label="contact phone numbers"))
    s.append(Entity(
        "POSTAL_CONTACT", HOLDER + " c", sid("POSTAL", "c.CUST_N"),
        {"VALID_FOR_START_DATE_TIME": "c.ACQ_DATE::TIMESTAMP_NTZ",
         "ROOT_ENTITY.NAME": "IFF(c.IS_ORGANIZATION, 'Morada da sede', 'Morada de faturação e instalação')",
         "CONTACT_MEDIUM_SPECIFICATION_ID": sid("CONTACT_MEDIUM_SPEC", "3")},
        label="postal contacts"))
    s.append(Link("PARTY_CONTACT_ABLE_VIA", PERSON,
                  {"CONTACT_MEDIUM_ID": sid("EMAIL", "p.PERSON_N"), "PARTY_ID": sid("PERSON", "p.PERSON_N")},
                  where="i.HAS_EMAIL", label="party -> email"))
    s.append(Link("PARTY_CONTACT_ABLE_VIA", PERSON,
                  {"CONTACT_MEDIUM_ID": sid("PHONE", "p.PERSON_N"), "PARTY_ID": sid("PERSON", "p.PERSON_N")},
                  label="party -> phone"))
    s.append(Link("PARTY_CONTACT_ABLE_VIA", HOLDER + " c",
                  {"CONTACT_MEDIUM_ID": sid("POSTAL", "c.CUST_N"), "PARTY_ID": "c.PARTY_SID"},
                  label="party -> postal contact"))

    # --- addresses (real CTT streets) ---------------------------------------------------------
    addr = HOLDER + f""" c
JOIN {W}.W_ADDRESS a ON a.PERSON_N = c.CONTACT_PERSON_N
JOIN {W}.W_MUNI m ON m.DICOFRE = a.DICOFRE"""
    s.append(Entity(
        "URBAN_PROPERTY_ADDRESS", addr, sid("ADDRESS", "c.CUST_N"),
        {"STREET_TYPE": "a.STREET_TYPE", "STREET_NAME": "a.STREET_NAME", "STREET_NR_FIRST": "a.DOOR_NUMBER::VARCHAR",
         "POST_CODE": "a.CP4 || '-' || a.CP3", "LOCALITY": "a.POSTAL_DESIGNATION",
         "COUNTRY": "'Portugal'",
         "STATE_OR_PROVINCE": "CASE m.REGION_TYPE WHEN 'madeira' THEN 'Região Autónoma da Madeira' "
                              "WHEN 'azores' THEN 'Região Autónoma dos Açores' ELSE m.DISTRICT END",
         "PLACE.ID": "'MOR-' || c.CUST_N", "PLACE.VALID_FOR_START_DATE_TIME": "c.ACQ_DATE::TIMESTAMP_NTZ"},
        label="postal addresses"))
    # Where the address is: its point on the street (02_world_20, inside its municipality), as an
    # operator geocodes addresses for coverage, serviceability and field visits. A single point: SID's
    # simple geographic location (until V5 a plain GEOGRAPHIC_LOCATION row), of interactions_links'
    # location type 1, address point.
    s.append(Entity(
        "SIMPLE_GEOGRAPHIC_LOCATION", addr, sid("HOME_LOCATION", "c.CUST_N"),
        {"GEOMETRY": "'POINT(' || TO_VARCHAR(ROUND(a.LONGITUDE, 6)) || ' ' || TO_VARCHAR(ROUND(a.LATITUDE, 6)) || ')'",
         "ACCURACY": "'10 m (WGS84, geocodificação da morada)'", "GEOGRAPHIC_ADDRESS_ID": sid("ADDRESS", "c.CUST_N"),
         "GEOGRAPHIC_LOCATION_TYPE_ID": sid("GEO_LINK", str(2 * 10**12 + 1)),
         "PLACE.ID": "'LOC-MOR-' || c.CUST_N", "PLACE.VALID_FOR_START_DATE_TIME": "c.ACQ_DATE::TIMESTAMP_NTZ"},
        label="address points"))
    s.append(Entity(
        "URBAN_PROPERTY_SUB_ADDRESS", addr, sid("SUB_ADDRESS", "c.CUST_N"),
        {"GEOGRAPHIC_ADDRESS_ID": sid("ADDRESS", "c.CUST_N"),
         "LEVEL_TYPE": "'Andar'", "LEVEL_NR": "SPLIT_PART(a.FLOOR_SIDE, ' ', 1)",
         "SUB_UNIT_TYPE": "'Fração'", "SUB_UNIT_NR": "SPLIT_PART(a.FLOOR_SIDE, ' ', 2)",
         "PLACE.ID": "'MOR-' || c.CUST_N || '-F'", "PLACE.VALID_FOR_START_DATE_TIME": "c.ACQ_DATE::TIMESTAMP_NTZ"},
        where="a.FLOOR_SIDE IS NOT NULL", label="floor and flat (sub-addresses)"))
    s.append(Link(
        "ADDRESS_CONTACT_MEDIUM_ROLE", HOLDER + f" c LEFT JOIN {W}.W_ADDRESS a ON a.PERSON_N = c.CONTACT_PERSON_N",
        {"ADDRESS_CONTACT_MEDIUM_ROLE_ID": sid("ADDRESS_ROLE", "c.CUST_N"), "CONTACT_MEDIUM_ID": sid("POSTAL", "c.CUST_N"),
         "ABSTRACT_GEOGRAPHIC_ADDRESS_ID": f"IFF(a.FLOOR_SIDE IS NULL, {sid('ADDRESS', 'c.CUST_N')}, {sid('SUB_ADDRESS', 'c.CUST_N')})",
         "TIME_PERIOD": "TO_VARCHAR(c.ACQ_DATE, 'YYYY-MM-DD') || '/'"},
        label="postal contact -> address"))

    # --- credit, bank accounts, payment methods -----------------------------------------------
    s.append(Link(
        "PARTY_CREDIT_PROFILE", f"{W}.W_CREDIT r",
        {"PARTY_CREDIT_PROFILE_ID": sid("CREDIT_PROFILE", "r.CUST_N * 10 + r.K"),
         "CREDIT_SCORE": "r.CREDIT_SCORE",
         "CREDIT_RISK_RATING": "CASE WHEN r.CREDIT_SCORE >= 800 THEN 1 WHEN r.CREDIT_SCORE >= 700 THEN 2 WHEN r.CREDIT_SCORE >= 600 THEN 3 "
                               "WHEN r.CREDIT_SCORE >= 500 THEN 4 ELSE 5 END",
         "EFFECTIVE_DATE": "r.EFFECTIVE_DATE::TIMESTAMP_NTZ", "ID": "'SC-' || r.CUST_N || '-' || r.K",
         "VALID_FOR_START_DATE_TIME": "r.EFFECTIVE_DATE::TIMESTAMP_NTZ",
         "VALID_FOR_END_DATE_TIME": "LEAD(r.EFFECTIVE_DATE) OVER (PARTITION BY r.CUST_N ORDER BY r.K)::TIMESTAMP_NTZ",
         "CUSTOMER_ID": sid("CUSTOMER", "r.CUST_N"), "PARTY_ROLE_ID": sid("CUSTOMER", "r.CUST_N")},
        label="credit profiles (at acquisition and each January)"))
    bank = f"""{W}.W_CUSTOMER c
JOIN {W}.W_PICK bk ON bk.LIST = 'BANK' AND bk.B = {W}.SYN_B(c.CUST_N, 'bank')
JOIN (SELECT ROW_NUMBER() OVER (ORDER BY BANK_CODE) AS BANK_N, BANK_CODE FROM {W}.REF_BANK) rb ON rb.BANK_CODE = bk.ITEM"""
    s.append(Link(
        "BANK_ACCOUNT", bank,
        {"BANK_ACCOUNT_ID": sid("BANK_ACCOUNT", "c.CUST_N"),
         "BANK_ACCOUNT_NUMBER": f"{W}.SYN_IBAN(LPAD(rb.BANK_CODE, 4, '0'), LPAD(MOD(ABS(HASH(c.CUST_N, 'agency')), 10000)::VARCHAR, 4, '0'), "
                                "LPAD(MOD(ABS(HASH(c.CUST_N, 'acct')), 100000000000)::VARCHAR, 11, '0'))",
         "TYPE": "IFF(c.IS_ORGANIZATION, 'Conta empresa', 'Conta à ordem')", "BANK_ID": sid("BANK", "rb.BANK_N"),
         "VALID_FOR_START_DATE_TIME": "c.ACQ_DATE::TIMESTAMP_NTZ"},
        where="c.PAYMENT_METHOD IN ('DEBITO_DIRETO', 'CARTAO')", label="bank accounts (IBAN)"))
    pm_common = {"PARTY_ROLE_ID": sid("CUSTOMER", "c.CUST_N"), "VALID_FOR_START_DATE_TIME": "c.ACQ_DATE::TIMESTAMP_NTZ",
                 "VALID_FOR_END_DATE_TIME": PM_END,
                 "ID": "'MP-' || c.CUST_N", "PAYMENT_METHOD_SPECIFICATION_ID": sid("PM_SPEC", pm_spec_k("c.PAYMENT_METHOD"))}
    pm_bank = PM_SOURCE + bank.removeprefix(f"{W}.W_CUSTOMER c")
    s.append(Entity("PAYMENT_METHOD", PM_SOURCE, sid("PAYMENT_METHOD", "c.CUST_N"),
                    dict(pm_common, NAME="IFF(c.PAYMENT_METHOD = 'DEBITO_DIRETO', 'Débito Direto SEPA', 'Transferência bancária')",
                         DESCRIPTION="IFF(c.PAYMENT_METHOD = 'DEBITO_DIRETO', 'Autorização de débito direto (ADD) SEPA Core', 'Transferência para IBAN SnowTelco')"),
                    where="c.PAYMENT_METHOD IN ('DEBITO_DIRETO', 'TRANSFERENCIA')", label="direct debit and bank transfer"))
    s.append(Entity("DIGITAL_WALLET_PM", PM_SOURCE, sid("PAYMENT_METHOD", "c.CUST_N"),
                    dict(pm_common, NAME="'MB WAY'", DESCRIPTION="'Pagamento de faturas por MB WAY'"),
                    where="c.PAYMENT_METHOD = 'MBWAY'", label="MB WAY wallets"))
    s.append(Entity("THIRD_PARTY_COLLECTION_PM", PM_SOURCE, sid("PAYMENT_METHOD", "c.CUST_N"),
                    dict(pm_common, NAME="'Referência Multibanco'", THIRD_PARTY_TYPE="'Referência Multibanco'",
                         ACCOUNT_NAME_IN_THIRD_PARTY="'Entidade 21345 (SIBS)'"),
                    where="c.PAYMENT_METHOD = 'MULTIBANCO'", label="Multibanco references"))
    s.append(Entity("BANK_CARD_PM", pm_bank, sid("PAYMENT_METHOD", "c.CUST_N"),
                    dict(pm_common, NAME="'Cartão bancário'",
                         BANK_CARD_TYPE="IFF(MOD(ABS(HASH(c.CUST_N, 'card')), 3) = 0, 'Mastercard', 'Visa')",
                         CARD_NUMBER="'**** **** **** ' || LPAD(MOD(ABS(HASH(c.CUST_N, 'pan')), 10000)::VARCHAR, 4, '0')",
                         EXPIRATION_DATE="LAST_DAY(DATEADD(month, 6 + MOD(ABS(HASH(c.CUST_N, 'exp')), 54), '<% end_date %>'::DATE))::TIMESTAMP_NTZ",
                         BANK_ID=sid("BANK", "rb.BANK_N"), BANK_ACCOUNT_ID=sid("BANK_ACCOUNT", "c.CUST_N")),
                    where="c.PAYMENT_METHOD = 'CARTAO'", label="bank cards (masked)"))
    s.append(Entity("ACCOUNT_BALANCE_PM", PM_SOURCE, sid("PAYMENT_METHOD", "c.CUST_N"),
                    dict(pm_common, NAME="'Saldo pré-pago'", DESCRIPTION="'Consumos debitados no saldo do cartão'"),
                    where="c.PAYMENT_METHOD = 'SALDO'", label="prepaid balances"))
    return s
