"""SID load module (data release V5): marketing plans, budgets, media and the people behind campaigns; permissions, signatures and attached documents (02_world_99d_marketing).

Marketing: each year's marketing plan holds a programme per kind of campaign and the plan of
each campaign (OperationalMarketingPlan), with its objectives, channels, segments, target
groups and offering; budgets per campaign, programme and year (Budget), held by the people of
the marketing department (MarketingManager, MarketingDesigner); the mass media the campaigns
used (Media); each wave's creative and the sign-up discount it promotes; and the strategy
behind each goal of the annual plan (GoalStrategy).
Contracts and documents: how and when each contract was signed (AgreementAuthorization) and
approved (AgreementApproval); signed contracts attached to their orders, proposals to their
quotes, complaint sheets and port-in requests to their interactions, and the files of each
security incident (Attachment).
Permissions: the access profile of each staff role (PermissionSpecSet of ImplicitPermissionSpecs)
applied to every care agent, seller, account manager, technician and marketer, and the
delegations each business customer gives its interlocutor (ExplicitPermission).
"""
from __future__ import annotations

from sidload import Entity, Link

from .ids import W, register, sid

register("marketing_plans", {
    "MKT_SMALL": 80, "CONTRACT_APPROVAL": 81, "CONTRACT_SIGNATURE": 82, "DOC_ATTACHMENT": 83, "ATTACHED_DOCUMENT": 84,
    "ACCESS_PERMISSION": 85, "ACCESS_PERMISSION_SET": 86, "ACCESS_PERMISSION_SPEC": 87,
})

# MKT_SMALL (80) holds the small marketing classes, one block of local numbers each.
PLAN = "{n}"                          # OPERATIONAL_MARKETING_PLAN: W_MKT_PLAN.PLAN_N
BUDGET = "1000000000000 + {n}"        # BUDGET: W_MKT_BUDGET.BUDGET_N
MEDIA = "2000000000000 + {n}"         # COMMON.MEDIA: W_MKT_MEDIA.MEDIA_K
STRATEGY = "3000000000000 + {n}"      # GOAL_STRATEGY: PLAN_YEAR * 100 + KPI_N
STAFF = "4000000000000 + {n}"         # marketing staff (INDIVIDUAL, INDIVIDUAL_NAME): STAFF_K
ROLE = "5000000000000 + {n}"          # MARKETING_MANAGER / MARKETING_DESIGNER: STAFF_K
ROLE_SPEC = "6000000000000 + {n}"     # PARTY_ROLE_SPECIFICATION: 1 manager, 2 designer
PROVIDER_ROLE = "7000000000001"       # AGREEMENT_ROLE: SnowTelco, provider in business contracts


def mkt(block: str, n: str) -> str:
    return sid("MKT_SMALL", block.format(n=n))


# Other V5 modules' rows these specs point at, as their owners publish them (V5 IDs discoveries).
def w1_profile_spec(n: str) -> str:
    """catalog_links (W1): PARTY_PROFILE_SPEC of a party profile, 1e12 + profile code * 1e6 + its local n."""
    return f"{W}.SYN_ID(157, 1000000000000 + {n})"


def w5_document(n: str) -> str:
    """interactions_links (W5): DOCUMENT 282; contracts 1e12 + AGREEMENT local n, complaints 5e12 + COMPLAINT_N."""
    return f"{W}.SYN_ID(282, {n})"


def w5_objective(k: str) -> str:
    """interactions_links (W5): MARKETING_OBJECTIVE_DEFINITION 291 k (1 Aquisição, 2 Retenção, 3 Upsell, 4 Fidelização)."""
    return f"{W}.SYN_ID(291, {k})"


SIGNUP_DISCOUNT = "7102"   # catalog_links (W1): the 25% sign-up discount for 6 months, an OFFER_PRICE (17) alteration

# Each plan with the campaigns under it, at every level (a campaign plan, its programme, its year).
PLAN_CAMPAIGNS = f"""(SELECT p.PLAN_N, p.CAMPAIGN_N FROM {W}.W_MKT_PLAN p WHERE p.LEVEL = 'CAMPANHA'
 UNION ALL SELECT p.PARENT_PLAN_N, p.CAMPAIGN_N FROM {W}.W_MKT_PLAN p WHERE p.LEVEL = 'CAMPANHA'
 UNION ALL SELECT g.PARENT_PLAN_N, p.CAMPAIGN_N FROM {W}.W_MKT_PLAN p JOIN {W}.W_MKT_PLAN g ON g.PLAN_N = p.PARENT_PLAN_N
           WHERE p.LEVEL = 'CAMPANHA')"""
# The waves' channels (loads/engagement.py): e-mail and SMS are online (sales channel 2), telemarketing is televendas (3).
CHANNELS = "(SELECT 1 AS K, 'E-mail' AS CHANNEL, 2 AS SALES_CHANNEL UNION ALL SELECT 2, 'SMS', 2 UNION ALL SELECT 3, 'Telemarketing', 3)"
CAMPAIGNS = f"(SELECT * FROM {W}.W_CAMPAIGN WHERE START_DATE <= '<% end_date %>')"
WAVE_DOCS = f"""(SELECT c.CAMPAIGN_N, c.NAME, c.START_DATE, c.END_DATE, ch.K, ch.CHANNEL, k.EMAIL_SUBJECT, k.SMS_TEXT, k.CALL_SCRIPT,
        'CMP-' || YEAR(c.START_DATE) || '-' || LPAD(c.CAMPAIGN_N::VARCHAR, 2, '0') AS CAMPAIGN_ID
 FROM {CAMPAIGNS} c CROSS JOIN {CHANNELS} ch JOIN {W}.W_MKT_CREATIVE k ON k.CAMPAIGN_N = c.CAMPAIGN_N) w"""
SIGNED = f"{W}.W_CONTRACT_SIGNATURE s"
APPROVAL_N = "IFF(s.AGR_KIND = 'EMPRESARIAL', 9000000000000 + s.AGR_N, s.AGR_N)"
TS = "TO_VARCHAR({x}, 'YYYY-MM-DD')"
EUR = "TO_VARCHAR({x}, 'FM999999990.00')"


def staff_holders() -> str:
    """Every staff role with its access profile and tenure: care agents and supervisors (loads/care.py), dealers'
    sellers (partners.py), account managers (sales.py), field technicians (fieldforce.py) and marketers."""
    return f"""(SELECT 1 AS KIND, a.AGENT_N AS HOLDER_N, IFF(a.ROLE = 'SUPERVISOR', 2, 1) AS PROFILE_K, {sid('CC_REP', 'a.AGENT_N')} AS ROLE_ID,
        a.HIRE_DATE AS ROLE_FROM, a.LEFT_ON AS ROLE_TO FROM {W}.L_CARE_AGENT a
 UNION ALL SELECT 2, s.AGENT_N, 3, {sid('SALES_AGENT', 's.AGENT_N')}, s.START_DATE, s.END_DATE FROM {W}.W_SALES_AGENT s
 UNION ALL SELECT 3, m.AM_N, 4, {sid('SALES_AGENT', '200000 + m.AM_N')}, m.START_DATE, m.END_DATE FROM {W}.W_ACCOUNT_MANAGER m
 UNION ALL SELECT 4, t.TECH_N, 5, {sid('TECHNICIAN', 't.TECH_N')}, t.HIRE_DATE, NULL FROM {W}.W_TECHNICIAN t
 UNION ALL SELECT 5, k.STAFF_K, IFF(k.ROLE = 'GESTOR', 6, 7), {mkt(ROLE, 'k.STAFF_K')}, k.START_DATE, k.END_DATE FROM {W}.W_MKT_STAFF k) h"""


def specs() -> list:
    s: list = []
    # --- marketing plans: the year's plan, its programmes and the plan of each campaign ----------------------
    plan_values = {"ID": "p.CODE", "NAME": "p.NAME", "TYPE": "p.PLAN_TYPE",
                   "VALID_FOR_START_DATE_TIME": "p.VALID_FROM::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "p.VALID_TO::TIMESTAMP_NTZ"}
    s.append(Entity("COMPOSITE_OPERATIONAL_MKT_PLAN", f"{W}.W_MKT_PLAN p", mkt(PLAN, "p.PLAN_N"), plan_values,
                    where="p.LEVEL IN ('PLANO', 'PROGRAMA')", label="marketing plans and programmes"))
    s.append(Entity("ATOMIC_OPERATIONAL_MKT_PLAN", f"{W}.W_MKT_PLAN p", mkt(PLAN, "p.PLAN_N"), plan_values,
                    where="p.LEVEL = 'CAMPANHA'", label="campaign plans"))
    s.append(Link("COMPOSITE_OM_PLAN_CONTAINS_OM_PLAN", f"{W}.W_MKT_PLAN p",
                  {"OPERATIONAL_MARKETING_PLAN_ID": mkt(PLAN, "p.PLAN_N"), "COMPOSITE_OPERATIONAL_MKT_PLAN_ID": mkt(PLAN, "p.PARENT_PLAN_N")},
                  where="p.PARENT_PLAN_N IS NOT NULL", label="plan -> its programmes, programme -> its campaign plans"))
    s.append(Link("ATOMIC_OPERATIONAL_PLAN_LEADS_TO_MARKETING_CAMPAIGN", f"{W}.W_MKT_PLAN p",
                  {"MARKETING_CAMPAIGN_ID": sid("CAMPAIGN", "p.CAMPAIGN_N"), "ATOMIC_OPERATIONAL_MKT_PLAN_ID": mkt(PLAN, "p.PLAN_N")},
                  where="p.LEVEL = 'CAMPANHA'", label="campaign plan -> its campaign"))
    s.append(Link("ATOMIC_OMP_AIMS_TO_PLACE_PROD_OFFERING",
                  f"{W}.W_MKT_PLAN p JOIN {W}.W_CAMPAIGN c ON c.CAMPAIGN_N = p.CAMPAIGN_N JOIN {W}.L_OFFER o ON o.OFFER_CODE = c.OFFER_CODE",
                  {"ATOMIC_OPERATIONAL_MKT_PLAN_ID": mkt(PLAN, "p.PLAN_N"), "PRODUCT_OFFERING_SPECIFICATION_ID": sid("OFFER_SPEC", "o.OFFER_N")},
                  where="p.LEVEL = 'CAMPANHA'", label="campaign plan -> the offering it promotes"))
    # What follows from the campaigns holds at every level: a programme and a year reach what their campaigns reach.
    s.append(Link("OPERATIONAL_MKT_PLAN_CONCERNS_SALES_CHANNEL",
                  f"(SELECT DISTINCT pc.PLAN_N, ch.SALES_CHANNEL FROM {PLAN_CAMPAIGNS} pc CROSS JOIN {CHANNELS} ch) x",
                  {"SALES_CHANNEL_ID": sid("SALES_CHANNEL", "x.SALES_CHANNEL"), "OPERATIONAL_MARKETING_PLAN_ID": mkt(PLAN, "x.PLAN_N")},
                  label="plan -> the sales channels of its campaigns' waves"))
    s.append(Link("MARKETING_OBJECTIVE_DEFINED_FOR_OM_PLAN",
                  f"(SELECT DISTINCT pc.PLAN_N, p.TYPE_K FROM {PLAN_CAMPAIGNS} pc JOIN {W}.W_MKT_PLAN p ON p.CAMPAIGN_N = pc.CAMPAIGN_N "
                  "AND p.LEVEL = 'CAMPANHA') x",
                  {"MARKETING_OBJECTIVE_ID": w5_objective("x.TYPE_K"), "OPERATIONAL_MARKETING_PLAN_ID": mkt(PLAN, "x.PLAN_N")},
                  label="plan -> the objectives of its campaigns (acquisition, retention, upsell, loyalty)"))
    # The segments each campaign is for, as loads/engagement.py launches it across them, and its target group.
    segments = (f"(SELECT DISTINCT pc.PLAN_N, g.SEG_N FROM {PLAN_CAMPAIGNS} pc JOIN {W}.W_CAMPAIGN cp ON cp.CAMPAIGN_N = pc.CAMPAIGN_N "
                f"JOIN {W}.L_SEGMENT g ON cp.TARGET = 'ALL' AND g.CUST_TYPE LIKE 'RES_%' OR cp.TARGET = g.CUST_TYPE "
                "OR (cp.TARGET = 'OUT_OF_TERM' AND g.CUST_TYPE IN ('RES_BUNDLE', 'RES_MOBILE'))) x")
    s.append(Link("OPERATIONAL_MKT_PLAN_TARGETS_PARTY_PROFILE_TYPE", segments,
                  {"PARTY_PROFILE_TYPE_ID": w1_profile_spec(f"{10 * 1000000} + x.SEG_N"), "OPERATIONAL_MARKETING_PLAN_ID": mkt(PLAN, "x.PLAN_N")},
                  label="plan -> the profile types of the segments its campaigns are for"))
    s.append(Link("OM_PLAN_LAUNCHED_ACCROSS_PARTY_PROFILE", f"(SELECT DISTINCT PLAN_N, CAMPAIGN_N FROM {PLAN_CAMPAIGNS}) x",
                  {"PARTY_PROFILE_ID": sid("CAMPAIGN_GROUP", "x.CAMPAIGN_N * 10 + 1"), "OPERATIONAL_MARKETING_PLAN_ID": mkt(PLAN, "x.PLAN_N")},
                  label="plan -> its campaigns' target groups"))

    # --- budgets: a campaign's (atomic), its programme's and its year's (composite), the year's brand budget -----
    budget_values = {"ALLOCATED_BUDGET": EUR.format(x="b.ALLOCATED_EUR"), "FORECAST_BUDGET": EUR.format(x="b.FORECAST_EUR"),
                     "ACHIEVED_BUDGET": EUR.format(x="b.ACHIEVED_EUR"), "UNIT": "'EUR'",
                     "OPERATIONAL_MARKETING_PLAN_ID": mkt(PLAN, "b.PLAN_N"),
                     "MARKETING_CAMPAIGN_ID": f"IFF(b.CAMPAIGN_N IS NULL, NULL, {sid('CAMPAIGN', 'b.CAMPAIGN_N')})",
                     "BUDGET.COMPOSITE_BUDGET_ID": f"IFF(b.PARENT_BUDGET_N IS NULL, NULL, {mkt(BUDGET, 'b.PARENT_BUDGET_N')})"}
    s.append(Entity("COMPOSITE_BUDGET", f"{W}.W_MKT_BUDGET b", mkt(BUDGET, "b.BUDGET_N"), budget_values,
                    where="b.KIND = 'COMPOSTO'", label="marketing budgets of each year and programme (EUR, VAT excluded)"))
    s.append(Entity("ATOMIC_BUDGET", f"{W}.W_MKT_BUDGET b", mkt(BUDGET, "b.BUDGET_N"), budget_values,
                    where="b.KIND = 'ATOMICO'", label="campaign budgets and the year's brand budget (EUR, VAT excluded)"))
    holders = (f"(SELECT b.BUDGET_N, {mkt(STAFF, 'b.HOLDER_STAFF_K')} AS PARTY_ID FROM {W}.W_MKT_BUDGET b "
               f"UNION ALL SELECT b.BUDGET_N, {sid('PROVIDER_PARTY', '1')} FROM {W}.W_MKT_BUDGET b WHERE b.PARENT_BUDGET_N IS NULL) x")
    s.append(Link("BUDGET_ALLOCATED_TO_PARTY", holders,
                  {"PARTY_ID": "x.PARTY_ID", "BUDGET_ID": mkt(BUDGET, "x.BUDGET_N")},
                  label="budget -> who holds it (its plan's owner; SnowTelco for the year's budget)"))

    # --- mass media -----------------------------------------------------------------------------------------------
    s.append(Link("COMMON.MEDIA", f"{W}.W_MKT_MEDIA m",
                  {"MEDIA_ID": mkt(MEDIA, "m.MEDIA_K"), "ID": "'MEIO-' || m.CODE", "NAME": "m.NAME", "DESCRIPTION": "m.DESCRIPTION",
                   "VALID_FOR_START_DATE_TIME": "m.VALID_FROM::TIMESTAMP_NTZ"},
                  label="advertising media"))
    s.append(Link("MEDIA_ADVERTISES", f"{W}.W_MKT_CAMPAIGN_MEDIA m",
                  {"MARKETING_CAMPAIGN_ID": sid("CAMPAIGN", "m.CAMPAIGN_N"), "MEDIA_ID": mkt(MEDIA, "m.MEDIA_K")},
                  label="campaign -> the media it was advertised in"))

    # --- the marketing department ---------------------------------------------------------------------------------
    staff = f"{W}.W_MKT_STAFF k"
    person = mkt(STAFF, "k.STAFF_K")
    full = "k.GIVEN1 || ' ' || k.FAMILY_MOTHER || ' ' || k.FAMILY_FATHER"
    s.append(Entity("INDIVIDUAL", staff, person,
                    {"PARTY.ID": "k.STAFF_NO", "PARTY.VALID_FOR_START_DATE_TIME": "k.START_DATE::TIMESTAMP_NTZ",
                     "GENDER": "IFF(k.GENDER = 'F', 'Feminino', 'Masculino')",
                     "ALIVE_DURING": "TO_VARCHAR(k.BIRTH_DATE, 'YYYY-MM-DD') || '/'", "SKILLS": "'Marketing: ' || k.AREA"},
                    label="marketing staff (individuals)"))
    s.append(Entity("INDIVIDUAL_NAME", staff, mkt(STAFF, "k.STAFF_K"),
                    {"INDIVIDUAL_ID": person, "PARTY_ID": person, "LANGUAGE_ID": sid("LANGUAGE", "1"),
                     "GIVEN_NAMES": "k.GIVEN1", "FAMILY_NAMES": "k.FAMILY_MOTHER || ' ' || k.FAMILY_FATHER", "PREFERRED_GIVEN_NAME": "k.GIVEN1",
                     "FORMATTED_NAME": full, "LEGAL_NAME": full, "FORM_OF_ADDRESS": "IFF(k.GENDER = 'F', 'Sra.', 'Sr.')",
                     "PARTY_NAME.VALID_FOR_START_DATE_TIME": "k.START_DATE::TIMESTAMP_NTZ"},
                    label="marketing staff names"))
    role_specs = ("(SELECT 1 AS K, 'GESTOR-MKT' AS CODE, 'Gestor de marketing' AS NAME, "
                  "'Define, planeia e orçamenta os planos e as campanhas de marketing, valida o seu desenho e acompanha os resultados' AS DESCR "
                  "UNION ALL SELECT 2, 'DESIGNER-MKT', 'Designer de campanhas', "
                  "'Prepara cada campanha: listas de alvos e grupos de controlo, criativos por canal e relatórios de resultados') v")
    s.append(Entity("PARTY_ROLE_SPECIFICATION", role_specs, mkt(ROLE_SPEC, "v.K"),
                    {"STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "'2019-03-24'::TIMESTAMP_NTZ",
                     "ROOT_ENTITY.ID": "v.CODE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
                    label="marketing role specifications"))
    for leaf, k, role in (("MARKETING_MANAGER", 1, "GESTOR"), ("MARKETING_DESIGNER", 2, "DESIGNER")):
        s.append(Entity(leaf, staff, mkt(ROLE, "k.STAFF_K"),
                        {"PARTY_ID": person, "ORGANIZATION_ID": sid("PROVIDER_PARTY", "1"),
                         "PARTY_ROLE_SPECIFICATION_ID": mkt(ROLE_SPEC, str(k)), "ENTITY_SPECIFICATION_ID": mkt(ROLE_SPEC, str(k)),
                         "PARTY_ROLE.STATUS": "IFF(k.END_DATE IS NULL OR k.END_DATE > '<% end_date %>', 'Ativo', 'Cessado')",
                         "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "k.START_DATE::TIMESTAMP_NTZ",
                         "PARTY_ROLE.VALID_FOR_END_DATE_TIME": "k.END_DATE::TIMESTAMP_NTZ",
                         "ROOT_ENTITY.ID": "k.STAFF_NO", "ROOT_ENTITY.NAME": "k.TITLE", "ROOT_ENTITY.DESCRIPTION": "k.UNIT"},
                        where=f"k.ROLE = '{role}'", label=f"{leaf.lower().replace('_', ' ')}s (ORGANIZATION_ID = SnowTelco)"))
    s.append(Link("MKT_DESIGNER_DESIGNS", f"{W}.W_MKT_CAMPAIGN_STAFF x JOIN {CAMPAIGNS} c ON c.CAMPAIGN_N = x.CAMPAIGN_N",
                  {"MARKETING_CAMPAIGN_ID": sid("CAMPAIGN", "x.CAMPAIGN_N"), "MARKETING_DESIGNER_ID": mkt(ROLE, "x.DESIGNER_K")},
                  label="campaign -> the designer who set it up"))

    # --- how each goal of the annual plan was to be met --------------------------------------------------------------
    s.append(Entity("GOAL_STRATEGY", f"{W}.W_GOAL_STRATEGY g JOIN {W}.W_PLAN_KPI k ON k.KPI_N = g.KPI_N",
                    mkt(STRATEGY, "g.PLAN_YEAR * 100 + g.KPI_N"),
                    {"CREATION_DATE": "g.APPROVED_DATE::TIMESTAMP_NTZ", "MANNER": "g.MANNER",
                     "VALID_FOR_START_DATE_TIME": "DATE_FROM_PARTS(g.PLAN_YEAR, 1, 1)::TIMESTAMP_NTZ",
                     "VALID_FOR_END_DATE_TIME": "DATE_FROM_PARTS(g.PLAN_YEAR, 12, 31)::TIMESTAMP_NTZ",
                     "GOAL_SPECIFICATION_ID": sid("PLAN_GOAL_SPEC", "g.KPI_N"),
                     "ROOT_ENTITY.ID": "'ESTRATEGIA-' || g.PLAN_YEAR || '-' || REPLACE(k.KPI_CODE, 'KPI-EMP-', '')",
                     "ROOT_ENTITY.NAME": "'Plano ' || g.PLAN_YEAR || ': ' || g.NAME",
                     "ROOT_ENTITY.DESCRIPTION": "'Como atingir o objetivo de ' || LOWER(k.NAME) || ' do plano ' || g.PLAN_YEAR"},
                    label="strategies of the annual plan's goals (one per plan year and KPI)"))

    # --- each wave's creative and the price alteration it promotes ---------------------------------------------------
    s.append(Entity("PATTERN_DOCUMENT", WAVE_DOCS, sid("ATTACHED_DOCUMENT", "1000000000000 + w.CAMPAIGN_N * 10 + w.K"),
                    {"DOCUMENT.TYPE": "CASE w.K WHEN 1 THEN 'Modelo de e-mail' WHEN 2 THEN 'Texto de SMS' ELSE 'Guião de chamada' END",
                     "CREATION_DATE": "DATEADD(day, -14, w.START_DATE)::TIMESTAMP_NTZ",
                     "LINK": "'dam://marketing/campanhas/' || w.CAMPAIGN_ID || '/' || CASE w.K WHEN 1 THEN 'email.html' WHEN 2 THEN 'sms.txt' ELSE 'guiao.pdf' END",
                     # an SMS is its text; an e-mail template and a call script are 30-60 kB and 80-160 kB (est.)
                     "SIZE": "CASE w.K WHEN 2 THEN LENGTH(w.SMS_TEXT) WHEN 1 THEN 30000 + MOD(ABS(HASH(w.CAMPAIGN_N, 'emailsize')), 30000) "
                             "ELSE 80000 + MOD(ABS(HASH(w.CAMPAIGN_N, 'scriptsize')), 80000) END",
                     "DOCUMENT.VALID_FOR_START_DATE_TIME": "w.START_DATE::TIMESTAMP_NTZ",
                     "DOCUMENT.VALID_FOR_END_DATE_TIME": "w.END_DATE::TIMESTAMP_NTZ",
                     "ROOT_ENTITY.ID": "'DOC-CRIA-' || w.CAMPAIGN_ID || '-V' || w.K",
                     "ROOT_ENTITY.NAME": "CASE w.K WHEN 1 THEN 'E-mail' WHEN 2 THEN 'SMS' ELSE 'Guião de televendas' END || ' - ' || w.NAME",
                     "ROOT_ENTITY.DESCRIPTION": "CASE w.K WHEN 1 THEN 'Assunto: ' || w.EMAIL_SUBJECT WHEN 2 THEN w.SMS_TEXT ELSE w.CALL_SCRIPT END"},
                    label="wave creatives (e-mail template, SMS text, call script)"))
    s.append(Link("ATTACHMENT", WAVE_DOCS,
                  {"ATTACHMENT_ID": sid("DOC_ATTACHMENT", "4000000000000 + w.CAMPAIGN_N * 10 + w.K"),
                   "ATTACHED_ON_DATE_TIME": "DATEADD(day, -7, w.START_DATE)::TIMESTAMP_NTZ",
                   "VALID_FOR_START_DATE_TIME": "w.START_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "w.END_DATE::TIMESTAMP_NTZ",
                   "DOCUMENT_ID": sid("ATTACHED_DOCUMENT", "1000000000000 + w.CAMPAIGN_N * 10 + w.K")},
                  label="wave creatives attached when the lists are fixed"))
    s.append(Link("MKT_CAMPAIGN_WAVE_COMMUNICATES_USING", WAVE_DOCS,
                  {"ATTACHMENT_ID": sid("DOC_ATTACHMENT", "4000000000000 + w.CAMPAIGN_N * 10 + w.K"),
                   "MKT_CAMPAIGN_WAVE_ID": sid("CAMPAIGN_WAVE", "w.CAMPAIGN_N * 10 + w.K")},
                  label="wave -> its creative"))
    # A wave promoting a plan with a minimum term promotes the 25% sign-up discount for six months every new
    # minimum-term contract gets on its bills (02_world_70); no campaign has a price of its own.
    s.append(Link("MKT_CAMPAIGN_WAVE_AIMS_TO_PLACE_POPA",
                  f"{CAMPAIGNS} c CROSS JOIN {CHANNELS} ch JOIN {W}.CAT_OFFER o ON o.OFFER_CODE = c.OFFER_CODE",
                  {"MKT_CAMPAIGN_WAVE_ID": sid("CAMPAIGN_WAVE", "c.CAMPAIGN_N * 10 + ch.K"),
                   "PROD_OFFER_PRICE_ALTERATION_ID": sid("OFFER_PRICE", SIGNUP_DISCOUNT)},
                  where="o.LOYALTY_MONTHS > 0", label="wave -> the sign-up discount of the minimum-term plan it promotes"))

    # --- contract signatures ------------------------------------------------------------------------------------------
    s.append(Entity(
        "AGREEMENT_APPROVAL", SIGNED, sid("CONTRACT_APPROVAL", APPROVAL_N),
        {"AGREEMENT_ID": f"IFF(s.AGR_KIND = 'EMPRESARIAL', {sid('DEAL_AGREEMENT', 's.AGR_N')}, {sid('AGREEMENT', 's.AGR_N')})",
         "BUSINESS_INTERACTION.ID": "'APC-' || s.DOC_NUMBER", "START_DATE": "s.FIRST_TS", "END_DATE": "s.APPROVED_TS",
         "BUSINESS_INTERACTION.STATUS": "'Aprovado'",
         "BUSINESS_INTERACTION.DESCRIPTION": "IFF(s.N_SIGNATURES > 1, 'Contrato assinado pelas duas partes; cliente: ', 'Contrato aceite pelo cliente: ') "
                                             "|| s.METHOD"},
        where="s.SIGNER_K = 1", label="contract approvals (signatures complete)"))
    s.append(Link(
        "AGREEMENT_AUTHORIZATION", SIGNED,
        {"AGREEMENT_AUTHORIZATION_ID": sid("CONTRACT_SIGNATURE", f"IFF(s.SIGNER_K = 2, 8000000000000 + s.AGR_N, {APPROVAL_N})"),
         "SIGNATURE_REPRESENTATION": "s.METHOD", "STATUS": "'Aprovada'", "STATUS_EFFECTIVE_DATE": "s.SIGNED_TS",
         "AGREEMENT_APPROVAL_ID": sid("CONTRACT_APPROVAL", APPROVAL_N)},
        label="contract signatures (customer; SnowTelco too on business deals)"))
    s.append(Link(
        "AGREEMENT_APPROVAL_REPRESENTED_BY", SIGNED,
        {"AGREEMENT_AUTHORIZATION_ID": sid("CONTRACT_SIGNATURE", f"IFF(s.SIGNER_K = 2, 8000000000000 + s.AGR_N, {APPROVAL_N})"),
         "AGREEMENT_ROLE_ID": f"IFF(s.SIGNER_K = 2, {sid('MKT_SMALL', PROVIDER_ROLE)}, {sid('AGREEMENT_ROLE', 's.CUST_N')})"},
        label="signature -> the signer's contract role"))
    s.append(Entity(
        "AGREEMENT_ROLE", "(SELECT 1 AS N) x", sid("MKT_SMALL", PROVIDER_ROLE),
        {"AGREEMENT_ROLE.NAME": "'Prestador do serviço'", "PARTY_ID": sid("PROVIDER_PARTY", "1"), "ORGANIZATION_ID": sid("PROVIDER_PARTY", "1"),
         "PARTY_ROLE.STATUS": "'Ativo'", "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "'2019-03-24'::TIMESTAMP_NTZ",
         "ROOT_ENTITY.NAME": "'Prestador do serviço (SnowTelco)'",
         "ROOT_ENTITY.DESCRIPTION": "'A SnowTelco nos contratos empresariais, assinados pelo seu procurador'"},
        label="SnowTelco's contract role in business contracts"))

    # --- documents attached to orders, quotes and interactions ---------------------------------------------------------
    s.append(Link(
        "ATTACHMENT", SIGNED,
        {"ATTACHMENT_ID": sid("DOC_ATTACHMENT", "s.ORDER_N"), "ATTACHED_ON_DATE_TIME": "s.APPROVED_TS",
         "VALID_FOR_START_DATE_TIME": "s.APPROVED_TS", "PRODUCT_ORDER_ID": sid("ORDER", "s.ORDER_N"),
         "DOCUMENT_ID": w5_document("1000000000000 + s.AGR_N")},
        where="s.AGR_KIND = 'ADESAO' AND s.ORDER_N IS NOT NULL", label="signed contract -> the order that signed it"))
    quotes = f"{W}.L_SALES_QUOTE q"
    s.append(Entity(
        "GENERATED_DOCUMENT", quotes, sid("ATTACHED_DOCUMENT", "4000000000000 + q.QUOTE_N"),
        {"DOCUMENT.TYPE": "'Proposta comercial (PDF)'", "CREATION_DATE": "q.QUOTE_DATE::TIMESTAMP_NTZ",
         "LINK": "'crm://propostas/' || q.QUOTE_REF || '.pdf'",
         "SIZE": "250000 + MOD(ABS(HASH(q.QUOTE_N, 'propsize')), 200000)",   # 250-450 kB (est.)
         "DOCUMENT.VALID_FOR_START_DATE_TIME": "q.QUOTE_DATE::TIMESTAMP_NTZ", "DOCUMENT.VALID_FOR_END_DATE_TIME": "q.VALID_TO::TIMESTAMP_NTZ",
         "DOCUMENT.BUSINESS_INTERACTION_ID": sid("CUSTOMER_QUOTE", "q.QUOTE_N"),
         "ROOT_ENTITY.ID": "'DOC-' || q.QUOTE_REF", "ROOT_ENTITY.NAME": "'Proposta ' || q.QUOTE_REF || ' - ' || q.PARTY_NAME"},
        label="quote proposals sent (PDF)"))
    s.append(Link(
        "ATTACHMENT", quotes,
        {"ATTACHMENT_ID": sid("DOC_ATTACHMENT", "6000000000000 + q.QUOTE_N"), "ATTACHED_ON_DATE_TIME": "q.QUOTE_DATE::TIMESTAMP_NTZ",
         "VALID_FOR_START_DATE_TIME": "q.QUOTE_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "q.VALID_TO::TIMESTAMP_NTZ",
         "SALES_QUOTE_ID": sid("QUOTE", "q.QUOTE_N"), "DOCUMENT_ID": sid("ATTACHED_DOCUMENT", "4000000000000 + q.QUOTE_N")},
        label="proposal -> its quote, while the quote is valid"))
    complaints = f"{W}.W_COMPLAINT k"
    s.append(Link(
        "ATTACHMENT", complaints,
        {"ATTACHMENT_ID": sid("DOC_ATTACHMENT", "2000000000000 + k.COMPLAINT_N"), "ATTACHED_ON_DATE_TIME": "k.FILED_TS",
         "VALID_FOR_START_DATE_TIME": "k.FILED_TS", "DOCUMENT_ID": w5_document("5000000000000 + k.COMPLAINT_N")},
        label="complaint sheets (complaints book, ANACOM) attached"))
    s.append(Link("BI_ADDITIONAL_INFORMATION_PROVIDED_BY", complaints,
                  {"ATTACHMENT_ID": sid("DOC_ATTACHMENT", "2000000000000 + k.COMPLAINT_N"),
                   "BUSINESS_INTERACTION_ID": sid("COMPLAINT", "k.COMPLAINT_N")},
                  label="written complaint -> its complaint sheet"))
    # A late port's request was made earlier than the usual one to three days (02_world_99i
    # W_PORT_DELAY.REQUEST_SHIFT_DAYS), and the holder signed it that day, as products.py dates it.
    ports = f"""(SELECT f.LINE_N, f.LINE_SEQ, f.OTHER_OPERATOR, DATEADD(day, COALESCE(d.REQUEST_SHIFT_DAYS, 0), f.SIGNED_TS) AS SIGNED_TS
 FROM {W}.W_PORT_FORM f LEFT JOIN {W}.W_PORT_DELAY d ON d.LINE_N = f.LINE_N AND d.DIRECTION = 'IN') p"""
    s.append(Entity(
        "GENERATED_DOCUMENT", ports, sid("ATTACHED_DOCUMENT", "2000000000000 + p.LINE_SEQ"),
        {"DOCUMENT.TYPE": "'Pedido de portabilidade assinado'", "CREATION_DATE": "p.SIGNED_TS",
         "LINK": "'crm://portabilidade/' || p.LINE_SEQ || '.pdf'", "SIZE": "120000 + MOD(ABS(HASH(p.LINE_N, 'portsize')), 60000)",  # (est.)
         "DOCUMENT.VALID_FOR_START_DATE_TIME": "p.SIGNED_TS", "DOCUMENT.BUSINESS_INTERACTION_ID": sid("PORT_REQUEST", "p.LINE_SEQ * 10 + 1"),
         "ROOT_ENTITY.ID": "'DOC-PORT-' || p.LINE_SEQ",
         "ROOT_ENTITY.NAME": "'Pedido de portabilidade e denúncia do contrato com ' || COALESCE(p.OTHER_OPERATOR, 'o prestador doador')"},
        label="port-in requests signed by the holder"))
    s.append(Link(
        "ATTACHMENT", ports,
        {"ATTACHMENT_ID": sid("DOC_ATTACHMENT", "3000000000000 + p.LINE_SEQ"), "ATTACHED_ON_DATE_TIME": "p.SIGNED_TS",
         "VALID_FOR_START_DATE_TIME": "p.SIGNED_TS", "DOCUMENT_ID": sid("ATTACHED_DOCUMENT", "2000000000000 + p.LINE_SEQ")},
        label="port-in requests attached"))
    s.append(Link("BI_ADDITIONAL_INFORMATION_PROVIDED_BY", ports,
                  {"ATTACHMENT_ID": sid("DOC_ATTACHMENT", "3000000000000 + p.LINE_SEQ"),
                   "BUSINESS_INTERACTION_ID": sid("PORT_REQUEST", "p.LINE_SEQ * 10 + 1")},
                  label="port-in request -> its signed request"))

    # --- the files of each security incident ----------------------------------------------------------------------------
    sec = f"{W}.W_SEC_DOCUMENT d"
    sec_doc = {"DOCUMENT.TYPE": "d.DOC_TYPE", "CREATION_DATE": "d.DOC_TS", "SIZE": "d.SIZE_BYTES",
               "LINK": "'seg://incidentes/' || d.INCIDENT_NUMBER || '/' || d.DOC_K", "DOCUMENT.VALID_FOR_START_DATE_TIME": "d.DOC_TS",
               "ROOT_ENTITY.ID": "'DOC-SEG-' || d.SEC_N || '-' || d.DOC_K", "ROOT_ENTITY.NAME": "d.NAME || ' - ' || d.INCIDENT_NUMBER",
               "ROOT_ENTITY.DESCRIPTION": "d.SUBTYPE"}
    for leaf, kind in (("GENERATED_DOCUMENT", "GERADO"), ("SIMPLE_DOCUMENT", "SIMPLES")):
        s.append(Entity(leaf, sec, sid("ATTACHED_DOCUMENT", "3000000000000 + d.SEC_N * 100 + d.DOC_K"), sec_doc,
                        where=f"d.KIND = '{kind}'", label=f"security incident files ({kind.lower()})"))
    s.append(Entity(
        "SECURITY_INCIDENT_ATTACHMENT", sec, sid("DOC_ATTACHMENT", "5000000000000 + d.SEC_N * 100 + d.DOC_K"),
        {"SECURITY_INCIDENT_ID": sid("SECURITY_INCIDENT", "1000000 + d.SEC_N"), "ATTACHED_ON_DATE_TIME": "d.DOC_TS",
         "VALID_FOR_START_DATE_TIME": "d.DOC_TS", "DOCUMENT_ID": sid("ATTACHED_DOCUMENT", "3000000000000 + d.SEC_N * 100 + d.DOC_K")},
        label="security incident -> its files"))

    # --- access profiles of the staff roles --------------------------------------------------------------------------------
    rights = f"{W}.W_ACCESS_RIGHT r"
    s.append(Entity(
        "IMPLICIT_PERMISSION_SPEC", rights, sid("ACCESS_PERMISSION_SPEC", "r.RIGHT_K"),
        {"STATUS": "IFF(r.VALID_TO IS NULL OR r.VALID_TO > '<% end_date %>', 'Ativo', 'Inativo')",
         "VALID_FOR_START_DATE_TIME": "r.VALID_FROM::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "r.VALID_TO::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "r.CODE", "ROOT_ENTITY.NAME": "r.NAME", "ROOT_ENTITY.DESCRIPTION": "'Ação sobre: ' || r.ENTITY_TYPE"},
        label="permission specifications (actions on an entity type)"))
    s.append(Entity(
        "PERMISSION_SPEC_SET", f"{W}.W_ACCESS_PROFILE p", sid("ACCESS_PERMISSION_SPEC", "1000000000000 + p.PROFILE_K"),
        {"STATUS": "'Ativo'", "VALID_FOR_START_DATE_TIME": "'2019-03-24'::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "p.CODE", "ROOT_ENTITY.NAME": "p.NAME", "ROOT_ENTITY.DESCRIPTION": "p.DESCRIPTION"},
        label="access profiles"))
    s.append(Link("PERMISSION_SPEC_SET_CONTAINS", f"{W}.W_ACCESS_PROFILE_RIGHT x",
                  {"IMPLICIT_PERMISSION_SPEC_ID": sid("ACCESS_PERMISSION_SPEC", "x.RIGHT_K"),
                   "PERMISSION_SPEC_SET_ID": sid("ACCESS_PERMISSION_SPEC", "1000000000000 + x.PROFILE_K")},
                  label="access profile -> its permission specifications"))
    managed = (f"(SELECT 1 AS PROFILE_K, {sid('CC_ROLE_SPEC', '1')} AS SPEC_ID UNION ALL SELECT 2, {sid('CC_ROLE_SPEC', '2')} "
               f"UNION ALL SELECT 3, {sid('PARTNER_ROLE_SPEC', '11')} UNION ALL SELECT 4, {sid('SALES_ROLE_SPEC', '3')} "
               + " ".join(f"UNION ALL SELECT 5, {sid('FF_ROLE_SPEC', str(k))}" for k in range(1, 5))
               + f" UNION ALL SELECT 6, {mkt(ROLE_SPEC, '1')} UNION ALL SELECT 7, {mkt(ROLE_SPEC, '2')} "
               f"UNION ALL SELECT 8, {sid('PARTY_ROLE_SPEC', '100')}) x")
    s.append(Link("PARTY_ROLE_SPEC_MANAGED_BY", managed,
                  {"PERMISSION_SPEC_SET_ID": sid("ACCESS_PERMISSION_SPEC", "1000000000000 + x.PROFILE_K"), "PARTY_ROLE_SPECIFICATION_ID": "x.SPEC_ID"},
                  label="role specification -> its standard access profile"))
    holders = staff_holders()
    pset = sid("ACCESS_PERMISSION_SET", "1000000000000 + h.KIND * 1000000000 + h.HOLDER_N")
    s.append(Entity(
        "PERMISSION_SET", f"{holders} JOIN {W}.W_ACCESS_PROFILE p ON p.PROFILE_K = h.PROFILE_K", pset,
        {"PERMISSION_SPEC_SET_ID": sid("ACCESS_PERMISSION_SPEC", "1000000000000 + h.PROFILE_K"),
         "ROOT_ENTITY.ID": "'PERFIL-' || h.KIND || '-' || h.HOLDER_N", "ROOT_ENTITY.NAME": "p.NAME"},
        label="staff permission sets (their role's profile)"))
    s.append(Link("PARTY_ROLE_MANAGED_BY_PERMISSION_SET", holders, {"PERMISSION_SET_ID": pset, "PARTY_ROLE_ID": "h.ROLE_ID"},
                  label="staff role -> its permission set"))
    # Each right of the profile, while both the role and the right are in force (a right replaced after an incident
    # ends; its successor starts).
    grants = (f"(SELECT h.*, r.RIGHT_K, r.CODE, r.NAME, GREATEST(h.ROLE_FROM, r.VALID_FROM) AS G_FROM,"
              f" LEAST(COALESCE(h.ROLE_TO, '9999-12-31'), COALESCE(r.VALID_TO, '9999-12-31')) AS G_TO"
              f" FROM {holders} JOIN {W}.W_ACCESS_PROFILE_RIGHT x ON x.PROFILE_K = h.PROFILE_K"
              f" JOIN {W}.W_ACCESS_RIGHT r ON r.RIGHT_K = x.RIGHT_K) g")
    s.append(Entity(
        "IMPLICIT_PERMISSION", grants, sid("ACCESS_PERMISSION", "1000000000000 + g.KIND * 1000000000 + g.HOLDER_N * 100 + g.RIGHT_K"),
        {"IMPLICIT_PERMISSION_SPEC_ID": sid("ACCESS_PERMISSION_SPEC", "g.RIGHT_K"),
         "PERMISSION.PERMISSION_SET_ID": sid("ACCESS_PERMISSION_SET", "1000000000000 + g.KIND * 1000000000 + g.HOLDER_N"),
         "PERMISSION.VALID_FOR_START_DATE_TIME": "g.G_FROM::TIMESTAMP_NTZ",
         "PERMISSION.VALID_FOR_END_DATE_TIME": "IFF(g.G_TO = '9999-12-31', NULL, g.G_TO)::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'PERM-' || g.KIND || '-' || g.HOLDER_N || '-' || g.CODE", "ROOT_ENTITY.NAME": "g.NAME"},
        where="g.G_FROM <= g.G_TO AND g.G_FROM <= '<% end_date %>'", label="staff permissions (role-based)"))

    # --- delegations of business customers to their interlocutors ------------------------------------------------------------
    deleg = f"{W}.W_DELEGATION d JOIN {W}.W_ACCESS_RIGHT r ON r.RIGHT_K = d.RIGHT_K"
    dset = sid("ACCESS_PERMISSION_SET", "d.CUST_N")
    s.append(Entity(
        "PERMISSION_SET", f"{W}.W_DELEGATION d", dset,
        {"ROOT_ENTITY.ID": "'DELEG-' || d.CUST_N", "ROOT_ENTITY.NAME": "'Permissões delegadas pela empresa no seu interlocutor'"},
        where="d.DELEG_K = 1", label="interlocutor permission sets (granted by the company, no profile)"))
    s.append(Link("PARTY_ROLE_MANAGED_BY_PERMISSION_SET", f"{W}.W_DELEGATION d",
                  {"PERMISSION_SET_ID": dset, "PARTY_ROLE_ID": sid("CONTACT_ROLE", "d.CUST_N")},
                  where="d.DELEG_K = 1", label="interlocutor -> its delegated permission set"))
    perm = sid("ACCESS_PERMISSION", "d.CUST_N * 10 + d.DELEG_K")
    s.append(Entity(
        "EXPLICIT_PERMISSION", deleg, perm,
        {"PERMISSION.PERMISSION_SET_ID": dset, "PERMISSION.VALID_FOR_START_DATE_TIME": "d.VALID_FROM::TIMESTAMP_NTZ",
         "PERMISSION.VALID_FOR_END_DATE_TIME": "d.VALID_TO::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "'DELEG-' || d.CUST_N || '-' || r.CODE", "ROOT_ENTITY.NAME": "r.NAME",
         "ROOT_ENTITY.DESCRIPTION": "'Delegada pela empresa no seu interlocutor'"},
        label="delegations to business interlocutors"))
    s.append(Link("EXPLICIT_PERMISSION_GRANTED_BY", deleg,
                  {"PARTY_ROLE_ID": sid("CUSTOMER", "d.CUST_N"), "PARTY_ROLE_EXPLICIT_PERMISSION_ID": perm},
                  label="delegation -> the business customer that granted it"))
    # Billing accounts are not ROOT_ENTITY rows in this model (ACCOUNT is a root of its own), so a delegation covers
    # the customer: every account and line it holds.
    s.append(Link("EXPLICIT_PERMISSION_GRANTS_PRIVILEGE_ON", deleg,
                  {"ROOT_ENTITY_ID": sid("CUSTOMER", "d.CUST_N"), "EXPLICIT_PERMISSION_ID": perm},
                  label="delegation -> the customer it covers"))
    return s
