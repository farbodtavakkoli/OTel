"""SID load module (data release V5): parties, roles, agreements and staff from facts the data already
holds. Organisations' registration (NIPC) as their identification; each customer's citizenship, with
India, the one nationality that had no country; the account manager looking after each business
customer, seat by seat; the places dealers, contact-centre staff and the tax jurisdictions work from;
the employment contracts of SnowTelco's own contact-centre staff, with their approval and the two
signatures, and the pay components computed on
base pay; the renewals of a minimum term as amendments of the main contract; the installation place
of fixed contracts and products, the roaming partners' countries, the spectrum title's territory and
the two ends of each microwave hop; what each purchasing framework covers, and the settlement terms
governing each partner-agreement item; the techniques each security threat employs; and the share of
each campaign's target and control groups who left within 12 months."""
from __future__ import annotations

from sidload import Entity, Link

from .accounts_links import AGR_ITEMS
from .care import BPO_ORG, STAFF
from .catalog import vals
from .engagement import ELIGIBLE_SEGMENTS, PROFILE_SPEC
from .ids import CODES, W, q, register, sid
from .network_links import TECHNIQUES, THREATS
from .parties import ORG, PERSON
from .partners import AGREEMENTS, ORGS, SUPPLIED
from .products import RENEWALS, SUBS_MAIN
from .sales import PUB_BODIES

register("parties_links", {
    "PL_SMALL": 196, "PL_ORG_IDENT": 197, "PL_ROLE_ASSOC": 198, "PL_PRODUCT_PLACE": 199, "PL_AGR_LOCATION": 215,
})

END = "'<% end_date %>'"
# Local-number blocks within a shared code (loads/ids.py: code x 10^13 + n).
B1, B2, B3, B4, B5, B6, B9 = (k * 10**12 for k in (1, 2, 3, 4, 5, 6, 9))

# The threat catalogue is network_links' (W2, code NL_SECURITY): technique k per incident attack vector
# (TECHNIQUES), threat 1e12 + k per cause (THREATS). Each cause and vector pair the incidents record.
THREAT_TECHNIQUES = f"""(SELECT DISTINCT tc.K AS TECHNIQUE_K, th.K AS THREAT_K
 FROM {W}.W_SEC_INCIDENT i
 JOIN (SELECT * FROM {vals(["K", "VECTOR"], [(k, vector) for k, vector, *_ in TECHNIQUES])}) tc ON tc.VECTOR = i.ATTACK_VECTOR
 JOIN (SELECT * FROM {vals(["K", "CAUSE"], [(k, cause) for k, cause, _ in THREATS])}) th ON th.CAUSE = i.CAUSE) t"""

# India is the one nationality the data holds whose country SID lacked (the 38 of rating.py are
# Portugal and the roaming partners' countries). A new row of COUNTRY, so W4's local numbers
# (7400-7499) keep the others' IDs. Its point is Natural Earth's label point, as for the others
# (1:50m admin-0 countries, LABEL_Y 22.686852, LABEL_X 79.358105, rounded as fetch_geography.py does).
INDIA_N = "7400"
INDIA_POINT = "POINT(79.3581 22.68685)"

# INDIVIDUAL.NATIONALITY (W_PERSON.NATIONALITY) and the country it names (ISO 3166-1 alpha-2).
NATIONALITIES = [("Portuguesa", "PT"), ("Brasileira", "BR"), ("Britânica", "GB"), ("Cabo-verdiana", "CV"),
                 ("Ucraniana", "UA"), ("Francesa", "FR"), ("Indiana", "IN"), ("Italiana", "IT"), ("Romena", "RO")]

# Fixed services sit at the customer's premises: broadband (fibre or ADSL), fixed voice and TV
# (IPTV or satellite). TV packs and streaming are content add-ons with no place of their own.
FIXED = "('BROADBAND', 'FIXED_VOICE', 'TV')"
PREMISES = f"""JOIN {W}.W_CUSTOMER c ON c.CUST_N = {{cust}}
JOIN {W}.W_ADDRESS a ON a.PERSON_N = IFF(c.IS_ORGANIZATION, 5000000 + c.CUST_N, c.CUST_N)"""

# Pay components (care.py PAY_COMPONENTS) computed on base pay: night work (25% on the hourly base,
# Código do Trabalho art. 266.º), the holiday and the Christmas subsidies (a month's base pay,
# arts. 264.º and 263.º). The meal allowance is a daily amount, on no other component.
BASE_PAY_K = 1
ON_BASE_PAY = {2: "p.NIGHT_PAY", 4: "IFF(MONTH(p.MONTH_START) = 6, p.SUBSIDY_PAY, 0)", 5: "IFF(MONTH(p.MONTH_START) = 11, p.SUBSIDY_PAY, 0)"}


def place(alias: str = "c") -> str:
    """The installation place at the customer's address: the flat (sub-address) where there is one."""
    return f"IFF(a.FLOOR_SIDE IS NULL, {sid('ADDRESS', alias + '.CUST_N')}, {sid('SUB_ADDRESS', alias + '.CUST_N')})"


def specs() -> list:
    s: list = []
    india = sid("COUNTRY", INDIA_N)

    # --- India and every customer's citizenship ------------------------------------------------
    s.append(Entity(
        "COUNTRY", "(SELECT 1 AS N) x", india,
        {"ISO2_CODE": "'IN'", "ISO3_CODE": "'IND'", "NAME": "'Índia'", "TYPE": "'País'", "PLACE.ID": "'IN'",
         "GEOMETRY": q(INDIA_POINT), "ACCURACY": "'Ponto de rótulo do país (Natural Earth 1:50m, WGS84)'",
         "GEOGRAPHIC_LOCATION_TYPE_ID": sid("GEO_LINK", str(2 * 10**12 + 6))},  # interactions_links' type 6, country
        label="India, the country of the customers of Indian nationality"))
    citizens = f"""{PERSON}
JOIN (SELECT * FROM {vals(["NATIONALITY", "ISO2"], NATIONALITIES)}) nat ON nat.NATIONALITY = p.NATIONALITY
LEFT JOIN {W}.W_COUNTRY wc ON wc.ISO2 = nat.ISO2"""
    s.append(Link(
        "INDIVIDUAL_IS_CITIZEN_OF", citizens,
        {"COUNTRY_ID": f"IFF(nat.ISO2 = 'IN', {india}, {sid('COUNTRY', 'wc.COUNTRY_N')})", "INDIVIDUAL1_ID": sid("PERSON", "p.PERSON_N")},
        label="individual -> country of their nationality"))

    # --- organisations' identification: the NIPC recorded when SnowTelco registered them ----------
    # The number is the party's ID (PARTY.ID), as Portuguese law makes the NIPC the identifier of a
    # legal person (Decreto-Lei 129/98, RNPC); the identification dates from SnowTelco's record of it.
    # Departments and cost centres (NIPC-001 ...) and the real organisations, which carry no NIPC
    # in SID (regulators, operators, manufacturers), have none.
    registered = f"""(SELECT {sid("ORG", "o.ORG_N")} AS ORG_ID, o.ORG_N::NUMBER(38, 0) AS N, o.ACQ_DATE::DATE AS SINCE
 FROM {ORG} o WHERE o.ORG_UNIT_TYPE = 'HEAD'
 UNION ALL SELECT {sid("EXT_ORG", "o.ORG_N")}, {B1} + o.ORG_N, o.SINCE_DATE FROM {ORGS} WHERE o.NIPC IS NOT NULL
 UNION ALL SELECT {sid("PROVIDER_PARTY", "1")}, {B2} + 1, '2004-06-01'::DATE
 UNION ALL SELECT {sid("PROSPECT_ORG", "p.PO_N")}, {B3} + p.PO_N, p.D FROM {W}.W_PROSPECT_ORG p
 UNION ALL SELECT {sid("PUB_BODY", "b.BODY_N")}, {B4} + b.BODY_N, b.FIRST_D FROM {PUB_BODIES}) x"""
    s.append(Entity(
        "ORGANIZATION_IDENTIFICATION", registered, sid("PL_ORG_IDENT", "x.N"),
        {"ORGANIZATION_ID": "x.ORG_ID", "VALID_FOR_START_DATE_TIME": "x.SINCE::TIMESTAMP_NTZ"},
        label="organisations' NIPC (customers' head offices, dealers, contractors, SnowTelco, B2B prospects)"))

    # --- account managers and the business customers of their seat ---------------------------------
    # A customer stays in its seat (W_CUST_SEAT); the seat's managers follow one another, the next
    # taking over the day after one leaves (02_world_92). So each manager looks after the seat's
    # customers over the overlap of their tenure and the customer's.
    seats = f"""(SELECT cs.CUST_N, m.AM_N, cs.BOOK, GREATEST(m.START_DATE, c.ACQ_DATE) AS FROM_D,
        NULLIF(LEAST(COALESCE(m.END_DATE, '9999-12-31'), COALESCE(cl.CHURN_DATE, '9999-12-31')), '9999-12-31'::DATE) AS TO_D
 FROM {W}.W_CUST_SEAT cs
 JOIN {W}.W_CUSTOMER c ON c.CUST_N = cs.CUST_N
 JOIN {W}.W_CUST_LIFE cl ON cl.CUST_N = cs.CUST_N
 JOIN {W}.W_ACCOUNT_MANAGER m ON m.BOOK = cs.BOOK AND m.REGION = cs.REGION AND m.SEAT = cs.SEAT
 WHERE GREATEST(m.START_DATE, c.ACQ_DATE) <= LEAST(COALESCE(m.END_DATE, '9999-12-31'), COALESCE(cl.CHURN_DATE, '9999-12-31'))) m"""
    s.append(Link(
        "PARTY_ROLE_ASSOCIATION", seats,
        {"PARTY_ROLE_ASSOCIATION_ID": sid("PL_ROLE_ASSOC", "m.CUST_N * 1000 + m.AM_N"),
         "ASSOCIATION_TYPE": "IFF(m.BOOK = 'GRANDES_CONTAS', 'Gestão de conta (grandes contas)', 'Gestão de conta (PME)')",
         "STATUS": "IFF(m.TO_D IS NULL, 'Ativa', 'Terminada')",
         "VALID_FOR_START_DATE_TIME": "m.FROM_D::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "m.TO_D::TIMESTAMP_NTZ",
         "PARTY_ROLE_ID": sid("SALES_AGENT", "200000 + m.AM_N"), "PARTY_ROLE2_ID": sid("CUSTOMER", "m.CUST_N")},
        label="account manager -> business customer (over the overlap of both tenures)"))

    # --- the places roles work from ----------------------------------------------------------------------
    s.append(Link("PLACE_PARTY_ROLE_ASSOC", f"{W}.W_DEALER d",
                  {"PLACE_ID": sid("FF_MUNICIPALITY", "d.DICOFRE::INT"), "PARTY_ROLE_ID": sid("PARTNER_ROLE", "d.ORG_N")},
                  label="dealer -> municipality of its shop or head office"))
    s.append(Link("PLACE_PARTY_ROLE_ASSOC", f"{W}.L_CARE_AGENT a JOIN {W}.W_CARE_SITE st ON st.SITE_K = a.SITE_K",
                  {"PLACE_ID": sid("FF_MUNICIPALITY", "st.DICOFRE::INT"), "PARTY_ROLE_ID": sid("CC_REP", "a.AGENT_N")},
                  label="contact-centre agent or supervisor -> municipality of their site"))
    s.append(Link("PLACE_PARTY_ROLE_ASSOC", f"{W}.L_VAT v JOIN {W}.L_FIELDFORCE_AREA a ON a.REGION_TYPE = v.REGION_TYPE",
                  {"PLACE_ID": sid("FF_AREA", "a.AREA_N"), "PARTY_ROLE_ID": sid("ACC_ROLE", "v.TAX_N")},
                  label="VAT jurisdiction -> its districts (mainland) or autonomous region"))

    # --- pay components computed on base pay (SnowTelco staff, care.py) ---------------------------------
    dependent = " UNION ALL ".join(
        f"SELECT p.PAY_N, {k} AS K FROM {W}.L_CARE_PAY p WHERE p.TOTAL > 0 AND p.BASE_PAY > 0 AND {amount} > 0"
        for k, amount in ON_BASE_PAY.items())
    s.append(Link("EMPLOYEE_PAY_COMPONENT_BASED_ON", f"({dependent}) p",
                  {"EMPLOYEE_PAY_COMPONENT_ID": sid("CC_PAY_COMPONENT", "p.PAY_N * 10 + p.K"),
                   "RELATED_EMPLOYEE_PAY_COMPONENT_ID": sid("CC_PAY_COMPONENT", f"p.PAY_N * 10 + {BASE_PAY_K}")},
                  label="night work, holiday and Christmas subsidies -> the pay slip's base pay"))

    # --- employment contracts of SnowTelco's own contact-centre staff (W_CARE_AGENT) --------------------
    # The outsourcer's agents are employed by Atalaia Contact, which SnowTelco holds no contract with
    # but the service one. A fixed-term contract covers the months a queue needs more agents than its
    # permanent seats (02_world_98), from 30 days before the first to the end of the last: a contract
    # "a termo certo" for an exceptional rise in activity (Código do Trabalho art. 140.º, n.º 2, f);
    # at most two years, art. 148.º: the longest here runs 478 days). A permanent seat's occupant
    # holds a contract without term. Specifications: catalog_links (W1), AGREEMENT_SPEC 7103-7106.
    staff = f"{W}.L_CARE_AGENT a"
    fixed_term = "a.CONTRACT = 'A termo'"
    work = sid("PL_SMALL", "a.AGENT_N")
    approval = sid("PL_SMALL", f"{B5} + a.AGENT_N")
    spec = sid("AGREEMENT_SPEC", "7103 + IFF(a.CONTRACT = 'Sem termo', 2, 0) + IFF(a.IS_PART_TIME, 1, 0)")
    contract = {
        "WORK_CONTRACT_SPECIFICATION_ID": spec, "LEGALY_BINDING_AGREEMENT_SPECIFICATION_ID": spec, "AGREEMENT_SPECIFICATION_ID": spec,
        "AGREEMENT_APPROVAL_ID": approval,
        "DOCUMENT_NUMBER": "'CTRAB-' || YEAR(a.HIRE_DATE) || '/' || a.STAFF_NO",
        "AGREEMENT.STATUS": f"CASE WHEN a.LEFT_ON IS NULL THEN 'Em vigor' WHEN {fixed_term} THEN 'Caducado' ELSE 'Cessado' END",
        "AGREEMENT.TYPE": f"IFF({fixed_term}, 'Contrato de trabalho a termo certo', 'Contrato de trabalho sem termo')",
        "STATEMENT_OF_INTENT": "IFF(a.ROLE = 'SUPERVISOR', 'Supervisor de contact center', 'Assistente de apoio ao cliente') || ' - ' "
                               "|| a.QUEUE_NAME || ' (' || a.SITE_NAME || '), a tempo ' "
                               "|| IFF(a.IS_PART_TIME, 'parcial: 25 horas por semana', 'inteiro: 40 horas por semana') "
                               f"|| IFF({fixed_term}, '; a termo certo, por acréscimo excecional de atividade (Código do Trabalho, art. 140.º)', '')",
        "AGREEMENT.VALID_FOR_START_DATE_TIME": "a.HIRE_DATE::TIMESTAMP_NTZ", "AGREEMENT.VALID_FOR_END_DATE_TIME": "a.LEFT_ON::TIMESTAMP_NTZ",
        "BUSINESS_INTERACTION.ID": "'CTRAB-' || a.STAFF_NO", "BUSINESS_INTERACTION.START_DATE": "a.HIRE_DATE::TIMESTAMP_NTZ",
        "BUSINESS_INTERACTION.END_DATE": "a.LEFT_ON::TIMESTAMP_NTZ", "BUSINESS_INTERACTION.STATUS": "IFF(a.LEFT_ON IS NULL, 'Ativo', 'Concluído')",
        "BUSINESS_INTERACTION.DESCRIPTION": "'Contrato de trabalho - ' || a.STAFF_NO",
        "ROOT_ENTITY.NAME": f"'Contrato de trabalho ' || IFF({fixed_term}, 'a termo', 'sem termo') || ' - ' "
                            "|| IFF(a.ROLE = 'SUPERVISOR', 'supervisor', 'assistente')",
        "ROOT_ENTITY.DESCRIPTION": "a.QUEUE_NAME || ' | ' || a.SITE_NAME"}
    own = "a.EMPLOYER = 'SNOWTELCO'"
    s.append(Entity("FIXED_TIME_WORK_CONTRACT", staff, work, contract, where=f"{own} AND {fixed_term}",
                    label="fixed-term employment contracts of SnowTelco's contact-centre staff"))
    s.append(Entity("PERMANENT_WORK_CONTRACT", staff, work, contract, where=f"{own} AND a.CONTRACT = 'Sem termo'",
                    label="permanent employment contracts of SnowTelco's contact-centre staff"))
    # Its parties: the employee and SnowTelco as employer.
    person = sid("STAFF_PERSON", f"{STAFF} + a.AGENT_N")
    snowtelco = sid("PROVIDER_PARTY", "1")
    s.append(Entity(
        "AGREEMENT_ROLE", staff, sid("PL_SMALL", f"{B1} + a.AGENT_N"),
        {"AGREEMENT_ROLE.NAME": "'Trabalhador'", "INDIVIDUAL_ID": person, "PARTY_ID": person, "ORGANIZATION_ID": snowtelco,
         "PARTY_ROLE.STATUS": "IFF(a.LEFT_ON IS NULL, 'Ativo', 'Cessado')", "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "a.HIRE_DATE::TIMESTAMP_NTZ",
         "PARTY_ROLE.VALID_FOR_END_DATE_TIME": "a.LEFT_ON::TIMESTAMP_NTZ", "ROOT_ENTITY.NAME": "'Trabalhador - ' || a.STAFF_NO"},
        where=own, label="employees as parties to their work contract"))
    s.append(Entity(
        "AGREEMENT_ROLE", f"(SELECT MIN(HIRE_DATE) AS D FROM {W}.L_CARE_AGENT WHERE EMPLOYER = 'SNOWTELCO') x", sid("PL_SMALL", f"{B1}"),
        {"AGREEMENT_ROLE.NAME": "'Entidade empregadora'", "PARTY_ID": snowtelco, "ORGANIZATION_ID": snowtelco,
         "PARTY_ROLE.STATUS": "'Ativo'", "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "x.D::TIMESTAMP_NTZ",
         "ROOT_ENTITY.NAME": "'Entidade empregadora - SnowTelco'"},
        label="SnowTelco as employer in its work contracts"))
    for role, who in ((f"{B1} + a.AGENT_N", "employee"), (f"{B1}", "SnowTelco")):
        s.append(Link("AGREEMENT_INVOLVES", staff, {"AGREEMENT_ID": work, "AGREEMENT_ROLE_ID": sid("PL_SMALL", role)},
                      where=own, label=f"work contract -> {who}"))
    # Its approval, which SID requires of every work contract: the employee and SnowTelco sign it on the
    # first day of work, by hand (est.: the data keeps no signing dates or method). The Labour Code wants
    # a fixed-term contract in writing, signed by both (art. 141.º); a permanent one is written too.
    s.append(Entity(
        "AGREEMENT_APPROVAL", staff, approval,
        {"AGREEMENT_ID": work, "BUSINESS_INTERACTION.ID": "'APTRAB-' || a.STAFF_NO",
         "START_DATE": "a.HIRE_DATE::TIMESTAMP_NTZ", "END_DATE": "a.HIRE_DATE::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.STATUS": "'Aprovado'",
         "BUSINESS_INTERACTION.DESCRIPTION": "'Contrato de trabalho assinado pelo trabalhador e pela SnowTelco (entidade empregadora)'"},
        where=own, label="work contract approvals (signed by both parties)"))
    for k, (role, who) in enumerate(((f"{B1} + a.AGENT_N", "employee"), (f"{B1}", "SnowTelco"))):
        signature = sid("PL_SMALL", f"{B6} + a.AGENT_N * 2 + {k}")
        s.append(Link("AGREEMENT_AUTHORIZATION", staff,
                      {"AGREEMENT_AUTHORIZATION_ID": signature, "SIGNATURE_REPRESENTATION": "'Assinatura manuscrita'",
                       "STATUS": "'Aprovada'", "STATUS_EFFECTIVE_DATE": "a.HIRE_DATE::TIMESTAMP_NTZ", "AGREEMENT_APPROVAL_ID": approval},
                      where=own, label=f"work contract signature ({who})"))
        s.append(Link("AGREEMENT_APPROVAL_REPRESENTED_BY", staff,
                      {"AGREEMENT_AUTHORIZATION_ID": signature, "AGREEMENT_ROLE_ID": sid("PL_SMALL", role)},
                      where=own, label=f"work contract signature -> {who}"))

    # --- renewals as amendments of the main contract ---------------------------------------------------------
    # Each renewed minimum term (a Refidelização or a renewal) changes the term and the price of the
    # subscription's main contract: an amendment of it (products.py loads the renewals as
    # AMENDMENT_AGREEMENT since V5, catalog_links' re-type).
    s.append(Link(
        "AMMENDMENT_AGREEMENT_AMMENDS", RENEWALS,
        {"AGREEMENT_ID": sid("AGREEMENT", "r.CONTRACT_SUB_N"), "AMENDMENT_AGREEMENT_ID": sid("AGREEMENT", "r.AGR_N")},
        label="renewal (amendment) -> the main contract it amends"))

    # --- where agreements apply ------------------------------------------------------------------------------
    # A fixed contract is installed at the customer's premises, for the contract's period as products.py
    # gives it: a sign-up from its start to the end of its minimum term or the earlier end of the
    # contract (a service ended for non-payment is rescinded 30 days later), a renewal over its block.
    ended = ("IFF(s.END_REASON = 'Cessação por incumprimento', DATEADD(day, 30, s.END_DATE), s.END_DATE)")
    fixed_subs = f"(SELECT DISTINCT SUB_N FROM {W}.W_LINE WHERE LINE_TYPE IN {FIXED}) fx"
    contracts = f"""(SELECT s.SUB_N AS AGR_N, s.CUST_N, s.START_DATE AS FROM_D,
        LEAST(DATEADD(month, s.LOYALTY_MONTHS, s.START_DATE), COALESCE(IFF({ended} <= {END}, {ended}, NULL), '9999-12-31')) AS TO_D
 FROM {SUBS_MAIN} JOIN {fixed_subs} ON fx.SUB_N = s.SUB_N
 WHERE s.LOYALTY_MONTHS > 0 AND ml.LINE_SEQ IS NOT NULL
 UNION ALL
 SELECT r.AGR_N, r.CUST_N, r.TERM_START, COALESCE(r.END_DATE, r.TERM_END)
 FROM {RENEWALS} JOIN {fixed_subs} ON fx.SUB_N = r.CONTRACT_SUB_N) k
{PREMISES.format(cust="k.CUST_N")}"""
    s.append(Link(
        "AGREEMENT_LOCATION_ROLE", contracts,
        {"AGREEMENT_LOCATION_ROLE_ID": sid("PL_AGR_LOCATION", "k.AGR_N"), "TYPE": "'Local de instalação'",
         "VALID_FOR_START_DATE_TIME": "k.FROM_D::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "k.TO_D::TIMESTAMP_NTZ",
         "PLACE_ID": place(), "AGREEMENT_ID": sid("AGREEMENT", "k.AGR_N"), "AGREEMENT_ITEM_ID": sid("AGREEMENT_ITEM", "k.AGR_N")},
        label="fixed contract (sign-up or renewal) -> installation address"))
    s.append(Link(
        "AGREEMENT_LOCATION_ROLE", f"{AGREEMENTS} JOIN {W}.W_COUNTRY wc ON wc.ISO2 = o.COUNTRY_ISO2",
        {"AGREEMENT_LOCATION_ROLE_ID": sid("PL_AGR_LOCATION", f"{B9} + o.ORG_N"), "TYPE": "'País da rede do parceiro'",
         "VALID_FOR_START_DATE_TIME": "o.SINCE_DATE::TIMESTAMP_NTZ",
         "PLACE_ID": sid("COUNTRY", "wc.COUNTRY_N"), "AGREEMENT_ID": sid("PARTNER_AGREEMENT", "o.ORG_N")},
        where="g.SPEC_N = 1", label="roaming agreement -> the partner's country"))
    s.append(Link(
        "AGREEMENT_LOCATION_ROLE",
        f"(SELECT MIN(GRANTED_ON) AS FROM_D, MAX(VALID_TO) AS TO_D FROM {W}.W_SPECTRUM_RIGHT) v JOIN {W}.W_COUNTRY wc ON wc.ISO2 = 'PT'",
        {"AGREEMENT_LOCATION_ROLE_ID": sid("PL_AGR_LOCATION", f"{B9 + 10**6 + 1}"), "TYPE": "'Território dos direitos de utilização'",
         "VALID_FOR_START_DATE_TIME": "v.FROM_D::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "v.TO_D::TIMESTAMP_NTZ",
         "PLACE_ID": sid("COUNTRY", "wc.COUNTRY_N"), "AGREEMENT_ID": sid("SPECTRUM_LICENCE", "1")},
        label="spectrum title -> Portugal"))
    # Each microwave hop is consigned between two stations: the radio site and the central office's
    # site it backhauls to (network_depth.py: an item of the fixed-service licence per hop).
    s.append(Link(
        "AGREEMENT_LOCATION_ROLE", f"{W}.W_BACKHAUL b CROSS JOIN (SELECT 1 AS K UNION ALL SELECT 2) e",
        {"AGREEMENT_LOCATION_ROLE_ID": sid("PL_AGR_LOCATION", f"{B9 + 2 * 10**6} + b.LINK_N * 10 + e.K"),
         "TYPE": "IFF(e.K = 1, 'Estação do feixe hertziano (site rádio)', 'Estação do feixe hertziano (central)')",
         "VALID_FOR_START_DATE_TIME": "b.IN_SERVICE_DATE::TIMESTAMP_NTZ",
         "PLACE_ID": f"IFF(e.K = 1, {sid('SITE', 'b.SITE_N')}, {sid('SITE', 'b.CO_SITE_N')})",
         "AGREEMENT_ID": sid("SPECTRUM_LICENCE", "2"), "AGREEMENT_ITEM_ID": sid("SPECTRUM_RIGHT", "1000000 + b.LINK_N")},
        where="b.MEDIA = 'MW'", label="microwave hop -> its two stations"))

    # --- what each purchasing framework covers -----------------------------------------------------------------
    # Supply frameworks: the resource specifications the supplier provides (SUPPLIER_PROVIDES). Service
    # contracts: the priced services, at the prices SID settles them at (contractors per visit, the
    # outsourcer per hour and year); the courier's deliveries, which no settlement prices.
    covered = f"""(SELECT x.ORG_N, x.SPEC_N AS K, x.SPEC_N, 'Fornecimento' AS ACTION, sp.NAME,
        'Fornecimento de ' || sp.NAME || ' por ' || o.NAME AS DESCR
 FROM {SUPPLIED} JOIN {ORGS} ON o.ORG_N = x.ORG_N
 JOIN (SELECT SPEC_N, NAME FROM {W}.L_RESOURCE_SPEC UNION ALL SELECT SPEC_N, NAME FROM {W}.L_TOPOLOGY_SPEC) sp ON sp.SPEC_N = x.SPEC_N
 UNION ALL
 SELECT 200 + r.CONTRACTOR_N, r.K, NULL, 'Prestação de serviços', r.NAME || ': ' || TO_VARCHAR(r.EUR_VISIT, 'FM990.00') || ' EUR por visita',
        'Preço por visita do contrato com ' || r.CONTRACTOR_NAME || ', acrescido de IVA'
 FROM {W}.L_PARTNERS_CONTRACTOR_RATE r
 UNION ALL
 SELECT {BPO_ORG}, (r.Y - 2024) * 10 + r.K, NULL, 'Prestação de serviços',
        'Hora de ' || IFF(r.K = 2, 'supervisor', 'assistente') || ' de contact center ' || r.Y || ': ' || TO_VARCHAR(r.EUR_HOUR, 'FM990.00') || ' EUR/h',
        'Preço por hora de atendimento faturada em ' || r.Y || ', acrescido de IVA'
 FROM (SELECT DISTINCT YEAR(MONTH_START) AS Y, IFF(ROLE = 'SUPERVISOR', 2, 1) AS K, EUR_HOUR FROM {W}.W_CARE_BPO_INVOICE) r
 UNION ALL
 SELECT o.ORG_N, 1, NULL, 'Prestação de serviços', o.SUPPLIES,
        'Entrega ao domicílio, em dias úteis, dos equipamentos e cartões SIM encomendados online ou por telefone'
 FROM {ORGS} WHERE o.ORG_KIND = 'LOGISTICA') i
JOIN {AGREEMENTS} ON o.ORG_N = i.ORG_N AND g.SPEC_N >= 4"""
    framework = sid("PARTNER_AGREEMENT", "i.ORG_N")
    s.append(Entity(
        "FRAMEWORK_AGREEMENT_ITEM", covered, sid("PL_SMALL", f"{B2} + i.ORG_N * 1000 + i.K"),
        {"FRAMEWORK_AGREEMENT_ID": framework, "AGREEMENT_ID": framework, "BUSINESS_INTERACTION_ID": framework,
         "RESOURCE_SPECIFICATION_ID": sid("RESOURCE_SPEC", "i.SPEC_N"), "ACTION": "i.ACTION",
         "ROOT_ENTITY.ID": "g.PREFIX || '-' || YEAR(o.SINCE_DATE) || '/' || LPAD(o.ORG_N::VARCHAR, 4, '0') || '-' || LPAD(i.K::VARCHAR, 2, '0')",
         "ROOT_ENTITY.NAME": "i.NAME", "ROOT_ENTITY.DESCRIPTION": "i.DESCR"},
        label="framework items: resource specifications supplied, services and their prices"))
    # Each revenue-sharing agreement has one set of settlement terms (partners.py), which governs every
    # rate and commission plan it prices (accounts_links' items, W3).
    s.append(Link("REV_SHARING_AGREEMENT_ITEM_GOVERNED_BY", AGR_ITEMS,
                  {"PARTY_REVENUE_SHARING_AGREEMENT_ITEM_ID": sid("ACC_ROLE", f"{B2} + i.ORG_N * 100 + i.K"),
                   "PARTY_REV_SHARE_TERM_OR_CONDITION_ID": sid("PARTNER_AGR_TERM", "i.ORG_N")},
                  label="partner agreement item -> its agreement's settlement terms"))

    # --- the threats behind the security incidents and the techniques they employ ----------------------------
    # A threat (the incident's cause) employs the techniques recorded as its incidents' attack vectors:
    # the DDoS attacks seven floods, the misuse of the SnowTelco brand its e-mail and SMS phishing.
    s.append(Link("SECURITY_THREAT_EMPLOYS", THREAT_TECHNIQUES,
                  {"SECURITY_THREAT_ID": sid("NL_SECURITY", f"{B1} + t.THREAT_K"),
                   "SECURITY_THREAT_TECHNIQUE_ID": sid("NL_SECURITY", "t.TECHNIQUE_K")},
                  label="security threat (cause) -> the attack techniques of its incidents"))

    # --- each campaign's churn: its target and control groups (engagement.py, ALV- and CTL-) -------------------
    # The share of each group's customers who left from the campaign's first day to 12 months later, or
    # to the end of the data if sooner: SID's only home for what a campaign did (MarketingCampaign
    # affects PartyChurnRetentionStatistic). Both groups were drawn at random from the eligible.
    churn = f"""(SELECT p.CAMPAIGN_N, IFF(p.ARM = 'ALVO', 1, 2) AS G, c.NAME, c.START_DATE,
        LEAST(DATEADD(month, 12, c.START_DATE), DATEADD(day, 1, {END}::DATE)) AS UNTIL_D, COUNT(*) AS MEMBERS,
        COUNT_IF(cl.CHURN_DATE >= c.START_DATE AND cl.CHURN_DATE < LEAST(DATEADD(month, 12, c.START_DATE), DATEADD(day, 1, {END}::DATE))) AS LEFT_N
 FROM {W}.W_CAMPAIGN_PLAN p
 JOIN {W}.W_CAMPAIGN c ON c.CAMPAIGN_N = p.CAMPAIGN_N
 JOIN {W}.W_CUST_LIFE cl ON cl.CUST_N = p.CUST_N
 WHERE c.START_DATE <= {END}
 GROUP BY 1, 2, 3, 4) g"""
    stat = sid("PL_SMALL", f"{B3} + g.CAMPAIGN_N * 10 + g.G")
    s.append(Entity(
        "PARTY_CHURN_RETENTION_STATISTIC", churn, stat,
        {"ROOT_ENTITY.ID": "'SAI12-' || IFF(g.G = 1, 'ALV-', 'CTL-') || g.CAMPAIGN_N",
         "ROOT_ENTITY.NAME": "'Saídas em 12 meses - ' || IFF(g.G = 1, 'grupo-alvo', 'grupo de controlo') || ' - ' || g.NAME",
         "ROOT_ENTITY.DESCRIPTION": "REPLACE(TO_VARCHAR(ROUND(100 * g.LEFT_N / g.MEMBERS, 2), 'FM990.00'), '.', ',') || '%: ' || g.LEFT_N "
                                    "|| ' de ' || g.MEMBERS || ' clientes saíram de ' || TO_VARCHAR(g.START_DATE, 'DD/MM/YYYY') || ' a ' "
                                    "|| TO_VARCHAR(DATEADD(day, -1, g.UNTIL_D), 'DD/MM/YYYY') "
                                    f"|| IFF(g.UNTIL_D < DATEADD(month, 12, g.START_DATE), ' (fim dos dados)', '')"},
        label="campaign groups' churn within 12 months (targets and control group)"))
    s.append(Link("MARKETING_CAMPAIGN_AFFECTS_PARTY_CHURN_RETENTION_STATISTIC", churn,
                  {"MARKETING_CAMPAIGN_ID": sid("CAMPAIGN", "g.CAMPAIGN_N"), "PARTY_CHURN_RETENTION_STATISTIC_ID": stat},
                  label="campaign -> churn of its target and control groups"))
    # The profile types a campaign targets: those of the market segments its eligibility rule covers
    # (the segments' own profile specifications, catalog_links).
    s.append(Link("MARKETING_CAMPAIGN_TARGETS_PARTY_PROFILE_TYPE", ELIGIBLE_SEGMENTS,
                  {"MARKETING_CAMPAIGN_ID": sid("CAMPAIGN", "cp.CAMPAIGN_N"),
                   "PARTY_PROFILE_TYPE_ID": PROFILE_SPEC.format(code=CODES["MARKET_SEGMENT"], n="g.SEG_N")},
                  where=f"cp.START_DATE <= {END}", label="campaign -> profile types of the segments it was open to"))

    # --- fixed products at their premises ---------------------------------------------------------------------------
    s.append(Link(
        "PRODUCT_PLACE_ROLE", f"{W}.W_LINE l\n{PREMISES.format(cust='l.CUST_N')}",
        {"PRODUCT_PLACE_ROLE_ID": sid("PL_PRODUCT_PLACE", "l.LINE_SEQ"), "PLACE_ROLE": "'Morada de instalação'",
         "VALID_FOR_START_DATE_TIME": "l.START_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "l.END_DATE::TIMESTAMP_NTZ",
         "PLACE_ID": place(), "PRODUCT_ID": sid("PRODUCT", "l.LINE_SEQ")},
        where=f"l.LINE_TYPE IN {FIXED}", label="fixed line (broadband, fixed voice, TV) -> installation address"))
    return s


def checks() -> str:
    """Storyline checks (V_RESULT, warn only), read from SID: one means per interaction (phone call, e-mail,
    SMS, face to face or other), one citizenship per customer, fixed-term work contracts within the legal
    two years, and a churn statistic for the target and the control group of every campaign."""
    def row(name: str, value: str, ok: str, target: str) -> str:
        return (f"SELECT 'STORY', '{name} = ' || TO_VARCHAR({value}), IFF({ok}, 'OK', 'WARN'), '{target}', "
                "CURRENT_TIMESTAMP()::TIMESTAMP_NTZ FROM v")
    churn = "SID_CORE.ENGAGED_PARTY.MARKETING_CAMPAIGN_AFFECTS_PARTY_CHURN_RETENTION_STATISTIC"
    return f"""
-- Parties, agreements and staff (data release V5, parties_links.py).
INSERT INTO {W}.V_RESULT
WITH v AS (
  SELECT (SELECT COUNT(*) FROM (SELECT INTERACTION_ID FROM SID_CORE.COMMON.COMMUNICATION_INTERACTION_MEANS
                                WHERE INTERACTION_ID >= 1e13 GROUP BY 1 HAVING COUNT(*) > 1)) AS MULTI_MEANS,
         (SELECT COUNT(*) FROM SID_CORE.ENGAGED_PARTY.INDIVIDUAL i
            LEFT JOIN (SELECT INDIVIDUAL1_ID, COUNT(*) AS N FROM SID_CORE.ENGAGED_PARTY.INDIVIDUAL_IS_CITIZEN_OF GROUP BY 1) c
              ON c.INDIVIDUAL1_ID = i.INDIVIDUAL_ID
           WHERE FLOOR(i.INDIVIDUAL_ID / 1e13) = {CODES["PERSON"]} AND i.NATIONALITY IS NOT NULL AND COALESCE(c.N, 0) <> 1) AS NOT_ONE_COUNTRY,
         (SELECT COUNT(*) FROM SID_CORE.COMMON.FIXED_TIME_WORK_CONTRACT) AS FIXED_TERM,
         (SELECT COALESCE(MAX(DATEDIFF(day, a.VALID_FOR_START_DATE_TIME, a.VALID_FOR_END_DATE_TIME)), 0)
            FROM SID_CORE.COMMON.FIXED_TIME_WORK_CONTRACT f
            JOIN SID_CORE.COMMON.AGREEMENT a ON a.AGREEMENT_ID = f.FIXED_TIME_WORK_CONTRACT_ID) AS LONGEST_DAYS,
         (SELECT COUNT(*) FROM SID_CORE.MARKET_SALES.MARKETING_CAMPAIGN) AS CAMPAIGNS,
         (SELECT COUNT(DISTINCT MARKETING_CAMPAIGN_ID) FROM {churn}) AS MEASURED, (SELECT COUNT(*) FROM {churn}) AS STATISTICS
)
{row("Interactions with more than one means", "MULTI_MEANS", "MULTI_MEANS = 0", "0")}
UNION ALL
{row("Customer individuals without exactly one country of citizenship", "NOT_ONE_COUNTRY", "NOT_ONE_COUNTRY = 0", "0")}
UNION ALL
{row("Longest ended fixed-term work contract (days)", "LONGEST_DAYS || ' (' || FIXED_TERM || ' fixed-term contracts)'",
     "FIXED_TERM > 0 AND LONGEST_DAYS <= 730", "at most 2 years (Código do Trabalho, art. 148.º)")}
UNION ALL
{row("Campaigns with churn statistics / statistics", "MEASURED || ' of ' || CAMPAIGNS || ' / ' || STATISTICS",
     "CAMPAIGNS > 0 AND MEASURED = CAMPAIGNS AND STATISTICS = 2 * CAMPAIGNS", "every campaign, its target and control groups")};
"""
