"""Billing and collections: bill runs, bills (with the issued invoice document: number,
total, specification, format and presentation media), charge lines (recurring, one-time,
usage, discounts, credits, VAT) typed by revenue code, payments with their receipts and
Multibanco references, prepaid top-ups, dunning cases with the dunning rules applied,
write-offs and dunning notices."""
from __future__ import annotations

from sidload import Entity, Link

from .catalog import vals
from .catalog_links import discount_alteration, ext, financial_charge
from .ids import W, sid

# SnowTelco's Multibanco entity (as on the customers' payment methods, parties.py).
MB_ENTITY = "21345"


def mb_ref(invoice_no: str, amount: str) -> str:
    """Multibanco reference of a bill: the invoice sequence (last 7 digits) and the amount."""
    return (f"{W}.SYN_MB_REF('{MB_ENTITY}', LPAD(MOD(SPLIT_PART({invoice_no}, '/', 2)::NUMBER, 10000000)::VARCHAR, 7, '0'), "
            f"{amount})")


BILLS = f"""(SELECT b.*, a.BILL_CYCLE
 FROM {W}.W_BILL b JOIN {W}.W_ACCOUNT a ON a.ACCOUNT_N = b.ACCOUNT_N
 WHERE EXISTS (SELECT 1 FROM {W}.W_CHARGE ch WHERE ch.BILL_N = b.BILL_N)) b"""

# Issued bills (with an invoice number): the bill document.
ISSUED = f"""(SELECT t.BILL_N, t.ACCOUNT_N, t.INVOICE_NO, t.TOTAL_GROSS, b.MONTH_IDX, a.BILL_CYCLE, c.IS_BUSINESS
 FROM {W}.W_BILL_TOTAL t
 JOIN {W}.W_BILL b ON b.BILL_N = t.BILL_N
 JOIN {W}.W_ACCOUNT a ON a.ACCOUNT_N = t.ACCOUNT_N
 JOIN {W}.W_CUSTOMER c ON c.CUST_N = t.CUST_N) t"""

# Bill specifications, formats and presentation media (n, spec, name, description).
BILL_SPECS = [(1, "Fatura mensal - particulares", "Fatura mensal de serviços: resumo por serviço, com detalhe de comunicações a pedido"),
              (2, "Fatura mensal - empresas", "Fatura mensal empresarial com detalhe por linha e por centro de custo")]
BILL_FORMATS = [(1, 1, "Fatura resumida", "Totais por serviço, descontos, créditos e IVA"),
                (2, 1, "Fatura detalhada", "Inclui o detalhe de comunicações (chamadas, SMS e dados)"),
                (3, 2, "Fatura empresarial por centro de custo", "Totais e detalhe por linha, agrupados por centro de custo")]
BILL_MEDIA = [(1, "Fatura eletrónica (e-mail)", "PDF enviado por e-mail e disponível na área de cliente"),
              (2, "Área de cliente e app Snow", "Consulta e descarga na área de cliente e na app Snow"),
              (3, "Papel (correio CTT)", "Fatura impressa enviada por correio")]
FORMAT_MEDIA = [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3)]

# Charge line types and their revenue codes (internal ledger accounts under the SNC chart:
# 72 services revenue, 728 discounts and rebates, 2433 VAT charged; account numbers est.).
RATE_SPECS = [(1, "RS-MENS", "Mensalidades de serviços", "7211000", "Mensalidades de serviços de comunicações eletrónicas"),
              (2, "RS-ATIV", "Taxas de ativação", "7212000", "Taxas de ativação e instalação"),
              (3, "RS-ROAM", "Roaming Zonas 2-4 (fora do roam like at home)", "7213000", "Utilização em roaming fora do espaço 'roam like at home'"),
              (4, "RS-DESC", "Descontos comerciais", "7280000", "Descontos de adesão e de fidelização"),
              (5, "RS-CRED", "Créditos e compensações", "7280100", "Créditos de compensação (indisponibilidade superior a 24 h, níveis de serviço)"),
              (6, "RS-IVA", "IVA liquidado", "2433000", "IVA liquidado sobre os serviços faturados"),
              (7, "RS-DADOS", "Pacotes de dados adicionais", "7214000", "Pacotes de dados comprados quando o plafond se esgota"),
              (8, "RS-ACERTO", "Acertos de faturação", "7280200", "Correção de valores faturados indevidamente (contestação procedente)"),
              (9, "RS-BONIF", "Bonificações comerciais", "7280300", "Créditos de boa vontade concedidos na resposta a uma contestação"),
              (10, "RS-PENAL", "Encargos de cessação antecipada", "7215000",
               "Encargos pela cessação do contrato durante o período de fidelização, dentro dos limites da Lei 16/2022 (art. 136.º)"),
              (11, "RS-SOBRETAXA", "Sobretaxas de roaming na UE/EEE", "7213100",
               "Sobretaxas de utilização razoável e de roaming permanente na UE/EEE (Regulamento de Execução (UE) 2016/2286)"),
              # the municipal rights-of-way fee, collected for the municipality (02_world_70; account est.)
              (12, "RS-TMDP", "Taxa Municipal de Direitos de Passagem", "2438000",
               "TMDP cobrada nas faturas de serviços em local fixo e entregue ao município (Lei 5/2004, art. 106.º)")]
RATE_SPEC_K = ("CASE c.CHARGE_TYPE WHEN 'RECORRENTE' THEN 1 WHEN 'ATIVACAO' THEN 2 WHEN 'USO_ROAMING' THEN 3 "
               "WHEN 'DESCONTO' THEN 4 WHEN 'CREDITO' THEN 5 WHEN 'USO_DADOS' THEN 7 WHEN 'AJUSTE' THEN 8 WHEN 'BONIFICACAO' THEN 9 "
               "WHEN 'PENALIZACAO' THEN 10 WHEN 'USO_ROAMING_UE' THEN 11 WHEN 'TMDP' THEN 12 END")

# Dunning rules (policy rules) applied to a case: reminder, suspension, write-off.
DUNNING_RULES = [(1, "DR-LEMBRETE", "Lembrete de pagamento",
                  "Fatura por pagar 10 dias após o vencimento (15 dias para empresas): pré-aviso por SMS e e-mail (carta registada "
                  "a empresas) com referência Multibanco e mais 30 dias para pagar",
                  "lembrete, pré-aviso, aviso de pagamento, referência Multibanco"),
                 (2, "DR-SUSPENSAO", "Suspensão do serviço",
                  "Dívida por regularizar 50 dias após o vencimento (90 dias para empresas): serviços suspensos, e não faturados, "
                  "até ao pagamento",
                  "suspensão, dívida"),
                 (3, "DR-ABATE", "Rescisão e abate ao ativo",
                  "Dívida por regularizar ao fim de 30 dias de suspensão (80 dias após o vencimento; 120 para empresas): contrato "
                  "resolvido e dívida abatida ao ativo",
                  "rescisão, abate, incobrável")]

# Charge lines with their bill, cycle and the product price they were rated from (an EU roaming
# surcharge: the surcharge tariff of the month of use).
CHARGES = f"""(SELECT ch.*, b.ACCOUNT_N, b.CUST_N, b.MONTH_START, b.MONTH_IDX, b.BILL_DATE, b.INVOICE_NO, a.BILL_CYCLE,
        s.OFFER_CODE, pr.PRICE_N, l.LINE_SEQ AS ADDON_LINE_SEQ, ut.TARIFF_N AS SURCHARGE_TARIFF_N
 FROM {W}.W_CHARGE ch
 JOIN {W}.W_BILL b ON b.BILL_N = ch.BILL_N
 JOIN {W}.W_ACCOUNT a ON a.ACCOUNT_N = b.ACCOUNT_N
 LEFT JOIN {W}.W_SUBSCRIPTION s ON s.SUB_N = ch.SUB_N
 LEFT JOIN {W}.L_PRICE pr ON pr.OFFER_CODE = IFF(ch.ADDON_LINE_N IS NOT NULL, 'SC_ADD_MOB', s.OFFER_CODE) AND pr.VALID_FROM = ch.PRICE_FROM
 LEFT JOIN {W}.W_LINE l ON l.LINE_N = ch.ADDON_LINE_N
 LEFT JOIN {W}.W_USAGE_TARIFF ut ON ch.CHARGE_TYPE = 'USO_ROAMING_UE' AND ut.RATE_CODE = 'SOBRETAXA_DADOS_UE'
      AND ch.USAGE_MONTH BETWEEN ut.VALID_FROM AND COALESCE(ut.VALID_TO, '9999-12-31')) c"""

RATE = {  # APPLIED_CUSTOMER_BILLING_RATE level, shared by every charge type
    "DATE": "c.BILL_DATE::TIMESTAMP_NTZ",
    "APPLIED_CUSTOMER_BILLING_RATE.DESCRIPTION": "c.DESCRIPTION",
    "APPLIED_CUSTOMER_BILLING_RATE.ID": "c.INVOICE_NO || '/' || c.INVOICE_LINE",
    "QUANTITY": "c.AMOUNT_NET", "QUANTITY_CURRENCY": "'EUR'",
    "PARTY_BILLING_CYCLE_ID": sid("BILL_CYCLE", "c.BILL_CYCLE * 100 + c.MONTH_IDX"),
    "APPLIED_CUSTOMER_BILLING_RATE.CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "c.ACCOUNT_N"),
    "CUSTOMER_BILL_ID": sid("BILL", "c.BILL_N"),
    "APPLIED_CUSTOMER_BILLING_RATE_SPEC_ID": sid("RATE_SPEC", RATE_SPEC_K),
    # every charge line adds up into the financial charge of its bill and revenue code
    "ATOMIC_APPLIED_CUSTOMER_BILLING_RATE.FINANCIAL_CHARGE_ID": financial_charge("c.BILL_N", f"({RATE_SPEC_K})"),
}

PAYMENTS = f"""(SELECT p.*, b.INVOICE_NO, b.MONTH_IDX, b.BILL_DATE
 FROM {W}.W_PAYMENT p JOIN {W}.W_BILL b ON b.BILL_N = p.BILL_N WHERE p.PAID_DATE IS NOT NULL) p"""

# Dunning cases with the last rule applied: 1 reminder, 2 suspension (also when the debt was
# paid only after the suspension date), 3 write-off. A bill contested in writing before the
# suspension date is not suspended while the contestation is open (W_DUNNING.SUSPEND_FROM).
DUNNING = f"""(SELECT d.*, b.INVOICE_NO, b.DUE_DATE, c.IS_BUSINESS,
        d.STATUS IN ('Serviço suspenso', 'Abatido ao ativo') AS IS_HARD,
        CASE WHEN d.STATUS = 'Abatido ao ativo' THEN 3
             WHEN d.STATUS = 'Serviço suspenso' OR d.PAID_DATE > d.SUSPEND_FROM THEN 2
             ELSE 1 END AS LAST_RULE_K
 FROM {W}.W_DUNNING d JOIN {W}.W_BILL b ON b.BILL_N = d.BILL_N JOIN {W}.W_CUSTOMER c ON c.CUST_N = d.CUST_N) d"""
# One row per rule applied to a case, on the day it was applied.
CASE_RULES = f"""(SELECT d.BILL_N, r.K,
        CASE r.K WHEN 1 THEN d.CASE_START WHEN 2 THEN d.SUSPEND_FROM ELSE d.WRITE_OFF_FROM END AS OUTBREAK_DATE
 FROM {DUNNING} JOIN (SELECT 1 AS K UNION ALL SELECT 2 UNION ALL SELECT 3) r ON r.K <= d.LAST_RULE_K) r"""


def specs() -> list:
    s: list = []
    s.append(Link(
        "PARTY_BILLING_CYCLE",
        f"(SELECT DISTINCT a.BILL_CYCLE, b.MONTH_IDX, b.MONTH_START, b.BILL_DATE, b.DUE_DATE FROM {W}.W_BILL b "
        f"JOIN {W}.W_ACCOUNT a ON a.ACCOUNT_N = b.ACCOUNT_N) x",
        {"PARTY_BILLING_CYCLE_ID": sid("BILL_CYCLE", "x.BILL_CYCLE * 100 + x.MONTH_IDX"),
         "BILLING_DATE": "x.BILL_DATE::TIMESTAMP_NTZ", "CHARGE_DATE": "LAST_DAY(x.MONTH_START)::TIMESTAMP_NTZ",
         "MAILING_DATE": "DATEADD(day, 2, x.BILL_DATE)::TIMESTAMP_NTZ", "PAYMENT_DUE_DATE": "x.DUE_DATE::TIMESTAMP_NTZ",
         "PRODUCTION_REASON": "'Faturação mensal ' || TO_VARCHAR(x.MONTH_START, 'YYYY-MM')",
         "PARTY_BILLING_CYCLE_SPECIFICATION_ID": sid("BILL_CYCLE_SPEC", "x.BILL_CYCLE")},
        label="bill runs (cycle x month)"))
    s.append(Link(
        "CUSTOMER_BILL", BILLS,
        {"CUSTOMER_BILL_ID": sid("BILL", "b.BILL_N"),
         "PARTY_BILLING_CYCLE_ID": sid("BILL_CYCLE", "b.BILL_CYCLE * 100 + b.MONTH_IDX"),
         "CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "b.ACCOUNT_N")},
        label="customer bills"))

    # --- the bill document: specification, format, media, and one invoice per issued bill ----------
    s.append(Link("PARTY_BILL_SPEC", vals(["N", "NAME", "DESCR"], BILL_SPECS),
                  {"PARTY_BILL_SPEC_ID": sid("BILL_SPEC", "v.N"), "NAME": "v.NAME", "DESCRIPTION": "v.DESCR",
                   "VALID_FOR_START_DATE_TIME": "'2005-01-01'::TIMESTAMP_NTZ"},
                  label="bill specifications (residential, business)"))
    s.append(Link("PARTY_BILL_FORMAT", vals(["N", "SPEC_N", "NAME", "DESCR"], BILL_FORMATS),
                  {"PARTY_BILL_FORMAT_ID": sid("BILL_FORMAT", "v.N"), "NAME": "v.NAME", "DESCRIPTION": "v.DESCR",
                   "PARTY_BILL_SPEC_ID": sid("BILL_SPEC", "v.SPEC_N")},
                  label="bill formats"))
    s.append(Link("PARTY_BILL_PRESENTATION_MEDIA", vals(["N", "NAME", "DESCR"], BILL_MEDIA),
                  {"PARTY_BILL_PRESENTATION_MEDIA_ID": sid("BILL_MEDIA", "v.N"), "NAME": "v.NAME", "DESCRIPTION": "v.DESCR"},
                  label="bill presentation media"))
    s.append(Link("PARTY_BILL_FORMAT_APPEARS_BASED_UPON", vals(["FORMAT_N", "MEDIA_N"], FORMAT_MEDIA),
                  {"PARTY_BILL_FORMAT_ID": sid("BILL_FORMAT", "v.FORMAT_N"), "PARTY_BILL_PRESENTATION_MEDIA_ID": sid("BILL_MEDIA", "v.MEDIA_N")},
                  label="bill format -> media it is presented on"))
    s.append(Link("CUSTOMER_BILL_SPECIFIED_BY", f"{W}.W_ACCOUNT a JOIN {W}.W_CUSTOMER c ON c.CUST_N = a.CUST_N",
                  {"PARTY_BILL_SPEC2_ID": sid("BILL_SPEC", "IFF(c.IS_BUSINESS, 2, 1)"),
                   "CUSTOMER_BILLING_ACCOUNT2_ID": sid("BILLING_ACCOUNT", "a.ACCOUNT_N")},
                  label="billing account -> bill specification"))
    s.append(Entity(
        "ON_CYCLE_PARTY_BILL", ISSUED, sid("PARTY_BILL", "t.BILL_N"),
        {"PARTY_BILLING_CYCLE_ID": sid("BILL_CYCLE", "t.BILL_CYCLE * 100 + t.MONTH_IDX"),
         "BILL_NO": "t.INVOICE_NO", "AMOUNT": "t.TOTAL_GROSS", "AMOUNT_CURRENCY": "'EUR'",
         "CUSTOMER_BILL_ID": sid("BILL", "t.BILL_N"),
         "PARTY_BILL_SPEC_ID": sid("BILL_SPEC", "IFF(t.IS_BUSINESS, 2, 1)")},
        label="issued invoices (number, total incl. VAT) of the monthly bill runs"))

    # --- charge lines --------------------------------------------------------------------------
    s.append(Entity(
        "APPLIED_CUSTOMER_BILLING_RATE_SPEC", vals(["N", "CODE", "NAME", "REVENUE_CODE", "DESCR"], RATE_SPECS), sid("RATE_SPEC", "v.N"),
        {"REVENUE_CODE": "v.REVENUE_CODE", "STATUS": "'Ativo'", "ENTITY_SPECIFICATION.VALID_FOR_START_DATE_TIME": "'2005-01-01'::TIMESTAMP_NTZ",
         "ROOT_ENTITY.ID": "v.CODE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
        label="charge line types with revenue codes"))
    s.append(Entity(
        "APPLIED_CUSTOMER_BILLING_PRODUCT_RECURRING_CHARGE", CHARGES, sid("CHARGE", "c.CHARGE_N"),
        dict(RATE, PERIOD_COVERAGE="TO_VARCHAR(c.MONTH_START, 'YYYY-MM')",
             RECURRING_PROD_PRICE_CHARGE_ID=f"IFF(c.ADDON_LINE_SEQ IS NOT NULL, "
                                            f"{sid('PRODUCT_PRICE', '9000000000000 + c.ADDON_LINE_SEQ * 10 + MOD(c.PRICE_N, 10)')}, "
                                            f"{sid('PRODUCT_PRICE', 'c.SUB_N * 10 + MOD(c.PRICE_N, 10)')})"),
        where="c.CHARGE_TYPE = 'RECORRENTE'", label="recurring charges"))
    s.append(Entity(
        "APPLIED_CUSTOMER_BILLING_PRODUCT_ONE_TIME_CHARGE", CHARGES, sid("CHARGE", "c.CHARGE_N"),
        dict(RATE, N_1_ID=sid("PRODUCT_PRICE", "8000000000000 + c.SUB_N")),
        where="c.CHARGE_TYPE = 'ATIVACAO'", label="activation fees"))
    s.append(Entity(
        "APPLIED_CUSTOMER_BILLING_PRODUCT_USAGE_RATE", CHARGES, sid("CHARGE", "c.CHARGE_N"),
        dict(RATE, PERIOD_COVERAGE="TO_VARCHAR(c.USAGE_MONTH, 'YYYY-MM')",   # a late roaming day: the month it was used
             SIMPLE_USAGE_PROD_OFFER_PRICE_CHARGE_ID=sid("OFFER_PRICE", "IFF(c.CHARGE_TYPE = 'USO_DADOS', 2001, 2000)")),
        where="c.CHARGE_TYPE IN ('USO_ROAMING', 'USO_DADOS')", label="usage charges (non-EU roaming, extra data packs)"))
    s.append(Entity(
        "APPLIED_CUSTOMER_BILLING_PRODUCT_USAGE_RATE", CHARGES, sid("CHARGE", "c.CHARGE_N"),
        dict(RATE, PERIOD_COVERAGE="TO_VARCHAR(c.USAGE_MONTH, 'YYYY-MM')",
             SIMPLE_USAGE_PROD_OFFER_PRICE_CHARGE_ID=sid("OFFER_PRICE", "3000 + c.SURCHARGE_TARIFF_N")),
        where="c.CHARGE_TYPE = 'USO_ROAMING_UE'", label="EU roaming surcharges (fair-use limit, permanent roaming)"))
    # The early-termination charge is a one-time charge on the final bill, computed from the
    # contract (02_world_70): the subscription's own one-time price, with no catalogue price.
    s.append(Entity(
        "ONE_TIME_PROD_PRICE_CHARGE", CHARGES, sid("PRODUCT_PRICE", "7000000000000 + c.SUB_N"),
        {"PRICE": "c.AMOUNT_NET", "PRICE_CURRENCY": "'EUR'", "NAME": "'Encargos de cessação antecipada'", "DESCRIPTION": "c.DESCRIPTION",
         "VALID_FOR_START_DATE_TIME": "c.BILL_DATE::TIMESTAMP_NTZ", "PRODUCT_ID": sid("OFFER_INSTANCE", "c.SUB_N")},
        where="c.CHARGE_TYPE = 'PENALIZACAO'", label="early-termination prices of the subscriptions that owe one"))
    s.append(Entity(
        "APPLIED_CUSTOMER_BILLING_PRODUCT_ONE_TIME_CHARGE", CHARGES, sid("CHARGE", "c.CHARGE_N"),
        dict(RATE, N_1_ID=sid("PRODUCT_PRICE", "7000000000000 + c.SUB_N")),
        where="c.CHARGE_TYPE = 'PENALIZACAO'", label="early-termination charges (Lei 16/2022 art. 136.º)"))
    # A discount line applies the product's price alteration in force (catalog_links.py): the
    # e-invoice or sign-up discount of the subscription, or the loyalty discount of the renewed
    # term its customer's main contract is in that month (W_CHURN_MONTH, as 02_world_70 bills it).
    disc = (f"{CHARGES} LEFT JOIN {W}.W_CHURN_MONTH m ON c.DESCRIPTION LIKE 'Desconto de fideliza%' "
            "AND m.CUST_N = c.CUST_N AND m.MONTH_START = c.MONTH_START")
    s.append(Entity(
        "APPLIED_CUSTOMER_BILLING_DISCOUNT", disc, sid("CHARGE", "c.CHARGE_N"),
        dict(RATE, DISCOUNT_PROD_PRICE_ALTERATION_ID=discount_alteration("c", "m"),
             PROD_PRICE_ALTERATION_ID=discount_alteration("c", "m")),
        where="c.CHARGE_TYPE = 'DESCONTO'", label="discounts (negative amounts)"))
    s.append(Entity(
        "APPLIED_CUSTOMER_BILLING_CREDIT", CHARGES, sid("CHARGE", "c.CHARGE_N"), dict(RATE),
        where="c.CHARGE_TYPE = 'CREDITO'", label="goodwill credits (negative amounts)"))
    vat = f"""(SELECT t.*, b.MONTH_IDX, a.BILL_CYCLE, v.TAX_N, ct.REGION_TYPE
 FROM {W}.W_BILL_TOTAL t
 JOIN {W}.W_BILL b ON b.BILL_N = t.BILL_N
 JOIN {W}.W_ACCOUNT a ON a.ACCOUNT_N = t.ACCOUNT_N
 JOIN {W}.W_CUST_TRAIT ct ON ct.CUST_N = t.CUST_N
 JOIN {W}.L_VAT v ON v.REGION_TYPE = ct.REGION_TYPE AND v.VAT_RATE = t.VAT_RATE) t"""
    s.append(Entity(
        "APPLIED_CUSTOMER_BILLING_TAX_RATE", vat, sid("TAX_CHARGE", "t.BILL_N"),
        {"TAX_DEFINITION_ID": sid("TAX_DEFINITION", "t.TAX_N"),
         "DATE": "t.BILL_DATE::TIMESTAMP_NTZ",
         "APPLIED_CUSTOMER_BILLING_RATE.DESCRIPTION": "'IVA ' || ROUND(t.VAT_RATE * 100) || '% sobre ' || REPLACE(TO_VARCHAR(t.TOTAL_NET, 'FM999990.00'), '.', ',') || ' €'",
         "APPLIED_CUSTOMER_BILLING_RATE.ID": "t.INVOICE_NO || '/IVA'",
         "QUANTITY": "t.VAT_AMOUNT", "QUANTITY_CURRENCY": "'EUR'",
         "PARTY_BILLING_CYCLE_ID": sid("BILL_CYCLE", "t.BILL_CYCLE * 100 + t.MONTH_IDX"),
         "APPLIED_CUSTOMER_BILLING_RATE.CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "t.ACCOUNT_N"),
         "CUSTOMER_BILL_ID": sid("BILL", "t.BILL_N"),
         "APPLIED_CUSTOMER_BILLING_RATE_SPEC_ID": sid("RATE_SPEC", "6"),
         "ATOMIC_APPLIED_CUSTOMER_BILLING_RATE.FINANCIAL_CHARGE_ID": financial_charge("t.BILL_N", "6")},
        label="VAT lines (one per bill)"))
    # TMDP lines (02_world_70: CHARGE_N = -BILL_N, one per bill that carries it, no invoice line of
    # their own): a tax rate of the municipal levy (payments.py's TMDP_DEF), next to the VAT line.
    s.append(Entity(
        "APPLIED_CUSTOMER_BILLING_TAX_RATE", CHARGES, sid("TAX_CHARGE", "1000000000000 + c.BILL_N"),
        dict(RATE, **{"APPLIED_CUSTOMER_BILLING_RATE.ID": "c.INVOICE_NO || '/TMDP'", "TAX_DEFINITION_ID": sid("TMDP_DEF", "1")}),
        where="c.CHARGE_TYPE = 'TMDP'", label="TMDP lines (the municipal rights-of-way fee, one per bill that carries it)"))

    # --- payments ---------------------------------------------------------------------------------
    # One receipt per payment (gap-free per year, W_PAYMENT.RECEIPT_NO); a Multibanco payment
    # quotes the bill's reference; a direct debit collected after a failed first attempt is
    # the second presentation.
    s.append(Entity(
        "CUSTOMER_PAYMENT", PAYMENTS, sid("PAYMENT", "p.BILL_N"),
        {"CUSTOMER_PAYMENT.PAYMENT_METHOD_ID": sid("PAYMENT_METHOD", "p.CUST_N"),
         "PARTY_PAYMENT.PAYMENT_METHOD_ID": sid("PAYMENT_METHOD", "p.CUST_N"),
         "CUSTOMER_ID": sid("CUSTOMER", "p.CUST_N"),
         "AMOUNT": "p.AMOUNT", "AMOUNT_CURRENCY": "'EUR'", "REMAINING_AMOUNT": "0", "REMAINING_AMOUNT_CURRENCY": "'EUR'",
         "PARTY_PAYMENT.DATE": "p.PAID_DATE::TIMESTAMP_NTZ",
         "PARTY_PAYMENT.DESCRIPTION": "'Pagamento da fatura ' || p.INVOICE_NO || ' (' || CASE p.PAYMENT_METHOD "
                                      "WHEN 'DEBITO_DIRETO' THEN IFF(p.PAID_DATE > p.COLLECTION_DATE, 'débito direto, 2.ª apresentação', 'débito direto') "
                                      f"WHEN 'MULTIBANCO' THEN 'Multibanco: entidade {MB_ENTITY}, referência ' || {mb_ref('p.INVOICE_NO', 'p.AMOUNT')} "
                                      "WHEN 'MBWAY' THEN 'MB WAY' WHEN 'CARTAO' THEN 'cartão' ELSE 'transferência' END || ')'",
         "DIRECTION": "'Recebimento'", "PARTY_PAYMENT.ID": "p.RECEIPT_NO",
         "PARTY_PAYMENT.STATUS": "'Confirmado'",
         "PARTY_ROLE_ID": sid("CUSTOMER", "p.CUST_N"), "PARTY_ROLE_ID_2": sid("SERVICE_PROVIDER", "1"),
         "BANK_ACCOUNT_ID": f"IFF(p.PAYMENT_METHOD = 'DEBITO_DIRETO', {sid('BANK_ACCOUNT', 'p.CUST_N')}, NULL)",
         # SIBS (accounts_links.py) runs the Multibanco network and MB WAY
         "THIRD_PARTY_PAYMENT_AGENCY_ID": f"IFF(p.PAYMENT_METHOD IN ('MULTIBANCO', 'MBWAY'), {ext(194, '1000000000001')}, NULL)"},
        label="bill payments"))
    s.append(Link(
        "CUSTOMER_PAYMENT_ITEM", PAYMENTS,
        {"CUSTOMER_PAYMENT_ITEM_ID": sid("PAYMENT_ITEM", "p.BILL_N"), "APPLIED_AMOUNT": "p.AMOUNT", "APPLIED_AMOUNT_CURRENCY": "'EUR'",
         "CUSTOMER_PAYMENT_ID": sid("PAYMENT", "p.BILL_N"), "CUSTOMER_BILL_ID": sid("BILL", "p.BILL_N")},
        label="payment -> bill"))
    topups = f"""(SELECT t.*, l.LINE_SEQ, DATEDIFF(month, '<% start_date %>', t.TOPUP_DATE) AS MONTH_IDX
 FROM {W}.W_TOPUP t JOIN {W}.W_LINE l ON l.LINE_N = t.LINE_N) t"""
    s.append(Entity(
        "CUSTOMER_PAYMENT", topups, sid("TOPUP", "t.LINE_SEQ * 100 + t.MONTH_IDX"),
        {"CUSTOMER_PAYMENT.PAYMENT_METHOD_ID": sid("SHARED_PAYMENT_METHOD", "CASE t.CHANNEL WHEN 'MBWAY' THEN 1 WHEN 'MULTIBANCO' THEN 2 ELSE 3 END"),
         "PARTY_PAYMENT.PAYMENT_METHOD_ID": sid("SHARED_PAYMENT_METHOD", "CASE t.CHANNEL WHEN 'MBWAY' THEN 1 WHEN 'MULTIBANCO' THEN 2 ELSE 3 END"),
         "CUSTOMER_ID": sid("CUSTOMER", "t.CUST_N"),
         "AMOUNT": "t.AMOUNT", "AMOUNT_CURRENCY": "'EUR'", "REMAINING_AMOUNT": "0", "REMAINING_AMOUNT_CURRENCY": "'EUR'",
         "PARTY_PAYMENT.DATE": "t.TOPUP_DATE::TIMESTAMP_NTZ",
         "PARTY_PAYMENT.DESCRIPTION": "'Carregamento de saldo pré-pago'", "DIRECTION": "'Recebimento'",
         "PARTY_PAYMENT.ID": "'CAR-' || TO_VARCHAR(t.TOPUP_DATE, 'YYYYMMDD') || '-' || t.LINE_SEQ",
         "PARTY_PAYMENT.STATUS": "'Confirmado'",
         "PARTY_ROLE_ID": sid("CUSTOMER", "t.CUST_N"), "PARTY_ROLE_ID_2": sid("SERVICE_PROVIDER", "1"),
         # SIBS for Multibanco and MB WAY, Payshop (CTT) for its agents
         "THIRD_PARTY_PAYMENT_AGENCY_ID": f"IFF(t.CHANNEL IN ('MULTIBANCO', 'MBWAY'), {ext(194, '1000000000001')}, {ext(194, '1000000000002')})"},
        label="prepaid top-ups"))

    # --- collections ---------------------------------------------------------------------------------
    s.append(Entity(
        "DUNNING_RULE", vals(["N", "CODE", "NAME", "DESCR", "KW"], DUNNING_RULES), sid("DUNNING_RULE", "v.N"),
        {"HAS_SUB_RULES": "FALSE", "IS_CNF": "TRUE", "IS_MANDATORY_EVALUATION": "TRUE", "USAGE": "'Cobrança de dívidas'",
         "KEY_WORDS": "v.KW", "ROOT_ENTITY.ID": "v.CODE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"},
        label="dunning rules (reminder, suspension, write-off)"))
    dun = {"DUNNING_CASE.ID": "'COB-' || d.BILL_N", "STARTING_DATE": "d.CASE_START::TIMESTAMP_NTZ",
           "CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "d.ACCOUNT_N"),
           "DUNNING_SCENARIO_ID": sid("DUNNING_SCENARIO", "IFF(d.IS_BUSINESS, 2, 1)"),
           "DUNNING_CASE.DUNNING_CASE_RULE_ID": sid("DUNNING_CASE_RULE", "d.BILL_N * 10 + d.LAST_RULE_K")}
    s.append(Entity("SOFT_DUNNING", DUNNING, sid("DUNNING_CASE", "d.BILL_N"), dun, where="NOT d.IS_HARD",
                    label="dunning: reminders (paid or in collection)"))
    s.append(Entity("HARD_DUNNING", DUNNING, sid("DUNNING_CASE", "d.BILL_N"), dun, where="d.IS_HARD",
                    label="dunning: service suspended or written off"))
    s.append(Link("DUNNING_CASE_APPLIES", DUNNING,
                  {"DUNNING_CASE_ID": sid("DUNNING_CASE", "d.BILL_N"), "DUNNING_SCENARIO_ID": sid("DUNNING_SCENARIO", "IFF(d.IS_BUSINESS, 2, 1)")},
                  label="dunning case -> scenario"))
    s.append(Link("DUNNING_WRITE_OFF", DUNNING,
                  {"DUNNING_WRITE_OFF_ID": sid("WRITE_OFF", "d.BILL_N"), "AMOUNT": "d.AMOUNT", "AMOUNT_CURRENCY": "'EUR'",
                   "DUNNING_CASE_RULE_ID": sid("DUNNING_CASE_RULE", "d.BILL_N * 10 + 3")},
                  where="d.STATUS = 'Abatido ao ativo'", label="write-offs"))
    s.append(Link("DUNNING_CASE_RULE", CASE_RULES,
                  {"DUNNING_CASE_RULE_ID": sid("DUNNING_CASE_RULE", "r.BILL_N * 10 + r.K"), "ID": "'COB-' || r.BILL_N || '-R' || r.K",
                   "OUTBREAK_DATE": "r.OUTBREAK_DATE::TIMESTAMP_NTZ", "DUNNING_CASE_ID": sid("DUNNING_CASE", "r.BILL_N"),
                   "DUNNING_RULE_ID": sid("DUNNING_RULE", "r.K"), "CUSTOMER_BILL_ID": sid("BILL", "r.BILL_N"),
                   "WRITE_OFF_ID": f"IFF(r.K = 3, {sid('WRITE_OFF', 'r.BILL_N')}, NULL)"},
                  label="dunning rules applied to each case (bill, date)"))
    s.append(Entity(
        "DUNNING_NOTIFICATION", DUNNING, sid("DUNNING_NOTICE", "d.BILL_N"),
        {"DUNNING_NOTIFICATION.DATE": "d.CASE_START::TIMESTAMP_NTZ",
         "COMMUNICATION_INTERACTION_ITEM.DESCRIPTION": "'Aviso de pagamento em atraso - fatura ' || d.INVOICE_NO",
         "TYPE": "IFF(d.IS_BUSINESS, 'Carta registada', 'SMS e email')", "SEQUENCE": "1",
         "BUSINESS_INTERACTION.ID": "'AV-' || d.BILL_N", "START_DATE": "d.CASE_START::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.STATUS": "'Enviado'",
         "BUSINESS_INTERACTION.DESCRIPTION": "'Valor em dívida: ' || REPLACE(TO_VARCHAR(d.AMOUNT, 'FM999990.00'), '.', ',') || ' € | Pagamento por Multibanco: entidade "
                                             f"{MB_ENTITY}, referência ' || {mb_ref('d.INVOICE_NO', 'd.AMOUNT')}",
         "DUNNING_NOTIFICATION.DUNNING_CASE_RULE_ID": sid("DUNNING_CASE_RULE", "d.BILL_N * 10 + 1")},
        label="dunning notices"))
    return s
