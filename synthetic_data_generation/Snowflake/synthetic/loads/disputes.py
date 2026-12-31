"""Billing inquiries and disputes: every bill query as a customer billing inquiry, and each
contested bill as a customer billing dispute (the inquiry that raised it, the contact it
came from, the bill and charge line it contests), with its outcome: an adjustment of the
contested charge or a goodwill rebate on the next bill, or a credit note (an off-cycle
bill with a bill adjustment and its VAT) when the customer has left."""
from __future__ import annotations

from sidload import Entity, Link

from .billing import RATE, RATE_SPEC_K
from .ids import W, register, sid

register("disputes", {
    "BILL_INQUIRY": 418, "INQUIRY_ROLE": 419, "DISPUTE": 420, "CN_BILL": 421, "CREDIT_NOTE": 422,
    "CN_LINE": 423, "CN_TAX": 424,
})

KIND_PT = ("CASE d.KIND WHEN 'POS_CESSACAO' THEN 'fatura emitida após a cessação do contrato' "
           "WHEN 'MENSALIDADE_DUPLICADA' THEN 'mensalidade cobrada em duplicado' "
           "WHEN 'DESCONTO_EM_FALTA' THEN 'desconto não aplicado' "
           "WHEN 'ROAMING' THEN 'consumos de roaming fora da UE' "
           "WHEN 'PACOTES_DADOS' THEN 'pacotes de dados adicionais' "
           "WHEN 'ATUALIZACAO_PRECO' THEN 'atualização de preço' "
           "ELSE 'falta de crédito por indisponibilidade do serviço' END")
OUTCOME_PT = ("CASE WHEN d.OUTCOME IS NULL THEN 'em análise' WHEN d.OUTCOME = 'PROCEDENTE' THEN 'procedente' "
              "WHEN d.OUTCOME = 'PARCIAL' THEN 'parcialmente procedente' "
              "WHEN d.GOODWILL THEN 'improcedente, com bonificação comercial' ELSE 'improcedente' END")

# Bill queries (care contacts about a bill) and the contacts that opened a contestation.
INQUIRIES = f"""(SELECT k.CONTACT_N, k.CUST_N, k.CONTACT_TS, k.CHANNEL, c.IS_ORGANIZATION, h.END_TS,
        d.DISPUTE_N, d.DECIDED_TS, d.WRITTEN_TS, d.OUTCOME, d.GOODWILL, d.KIND, b.INVOICE_NO
 FROM {W}.W_CONTACT k
 JOIN {W}.W_CUSTOMER c ON c.CUST_N = k.CUST_N
 LEFT JOIN {W}.W_CONTACT_HANDLING h ON h.CONTACT_N = k.CONTACT_N
 LEFT JOIN {W}.W_DISPUTE d ON d.CONTACT_N = k.CONTACT_N
 LEFT JOIN {W}.W_BILL b ON b.BILL_N = d.BILL_N
 WHERE k.REASON IN ('Dúvida sobre fatura', 'Contestação de fatura')) d"""
DISPUTES = f"""(SELECT d.*, b.INVOICE_NO, cb.INVOICE_NO AS CREDIT_INVOICE_NO, n.NC_NO
 FROM {W}.W_DISPUTE d
 JOIN {W}.W_BILL b ON b.BILL_N = d.BILL_N
 LEFT JOIN {W}.W_BILL cb ON cb.BILL_N = d.CREDIT_BILL_N
 LEFT JOIN {W}.W_CREDIT_NOTE n ON n.CN_N = d.CN_N) d"""
# Credit lines on the next bill, with the dispute they answer and the line they adjust.
CREDITS = f"""(SELECT ch.*, b.ACCOUNT_N, b.CUST_N, b.MONTH_START, b.MONTH_IDX, b.BILL_DATE, b.INVOICE_NO, a.BILL_CYCLE,
        d.DISPUTE_N, d.CHARGE_N AS ADJUSTED_CHARGE_N, d.BILL_N AS CONTESTED_BILL_N
 FROM {W}.W_CHARGE ch
 JOIN {W}.W_DISPUTE d ON d.CREDIT_CHARGE_N = ch.CHARGE_N
 JOIN {W}.W_BILL b ON b.BILL_N = ch.BILL_N
 JOIN {W}.W_ACCOUNT a ON a.ACCOUNT_N = b.ACCOUNT_N
 WHERE ch.CHARGE_TYPE IN ('AJUSTE', 'BONIFICACAO')) c"""
NOTES = f"""(SELECT n.*, b.INVOICE_NO, c.IS_BUSINESS, ct.REGION_TYPE, v.TAX_N
 FROM {W}.W_CREDIT_NOTE n
 JOIN {W}.W_BILL b ON b.BILL_N = n.BILL_N
 JOIN {W}.W_CUSTOMER c ON c.CUST_N = n.CUST_N
 JOIN {W}.W_CUST_TRAIT ct ON ct.CUST_N = n.CUST_N
 JOIN {W}.L_VAT v ON v.REGION_TYPE = ct.REGION_TYPE AND v.VAT_RATE = n.VAT_RATE) n"""


def party_sid(alias: str) -> str:
    return f"IFF({alias}.IS_ORGANIZATION, {sid('ORG', alias + '.CUST_N')}, {sid('PERSON', alias + '.CUST_N')})"


def specs() -> list:
    s: list = []
    # --- inquiries ----------------------------------------------------------------------------
    s.append(Entity(
        "CUSTOMER_BILLING_INQUIRY", INQUIRIES, sid("BILL_INQUIRY", "d.CONTACT_N"),
        {"CUSTOMER_BILLING_DISPUTE_ID": f"IFF(d.DISPUTE_N IS NULL, NULL, {sid('DISPUTE', 'd.DISPUTE_N')})",
         "BUSINESS_INTERACTION.ID": "IFF(d.DISPUTE_N IS NULL, 'PIF-', 'CNT-') || TO_VARCHAR(d.CONTACT_TS, 'YYYYMMDD') || '-' || d.CONTACT_N",
         "START_DATE": "d.CONTACT_TS",
         # A bill query ends with the contact (its handling in 02_world_99, as in engagement.py).
         "END_DATE": "IFF(d.DISPUTE_N IS NULL, d.END_TS, d.DECIDED_TS)",
         "BUSINESS_INTERACTION.STATUS": "CASE WHEN d.DISPUTE_N IS NULL THEN 'Esclarecido' WHEN d.DECIDED_TS IS NULL THEN 'Em análise' "
                                        "ELSE 'Respondido' END",
         "BUSINESS_INTERACTION.DESCRIPTION": f"IFF(d.DISPUTE_N IS NULL, 'Pedido de esclarecimento sobre a fatura (' || d.CHANNEL || ')', "
                                             f"'Contestação da fatura ' || d.INVOICE_NO || ': ' || {KIND_PT} || ' (' || d.CHANNEL || '); ' || {OUTCOME_PT})",
         "BUSINESS_INTERACTION_TYPE_ID": sid("BI_TYPE", "CASE WHEN d.DISPUTE_N IS NULL THEN 4 WHEN d.WRITTEN_TS IS NOT NULL THEN 6 ELSE 5 END")},
        label="billing inquiries (bill queries and the contacts that contested a bill)"))
    s.append(Entity(
        "PARTY_INTERACTION_ROLE", INQUIRIES, sid("INQUIRY_ROLE", "d.CONTACT_N"),
        {"BUSINESS_INTERACTION_ROLE.NAME": "'Requerente'", "BUSINESS_INTERACTION_ID": sid("BILL_INQUIRY", "d.CONTACT_N"),
         "PARTY_ID": party_sid("d"), "PARTY_ROLE_ID": sid("CUSTOMER", "d.CUST_N")},
        label="billing inquiry -> customer"))

    # --- disputes -----------------------------------------------------------------------------
    eur = "REPLACE(TO_VARCHAR({x}, 'FM999990.00'), '.', ',') || ' €'"
    s.append(Entity(
        "CUSTOMER_BILLING_DISPUTE", DISPUTES, sid("DISPUTE", "d.DISPUTE_N"),
        {"ROOT_ENTITY.ID": "'CF-' || YEAR(d.OPENED_TS) || '-' || LPAD(d.DISPUTE_N::VARCHAR, 7, '0')",
         "ROOT_ENTITY.NAME": "'Contestação da fatura ' || d.INVOICE_NO",
         "ROOT_ENTITY.DESCRIPTION": f"'Contestado: ' || {KIND_PT} || ', ' || {eur.format(x='d.CONTESTED_NET')} || ' sem IVA. Decisão: ' "
                                    f"|| {OUTCOME_PT} || CASE d.CREDIT_VIA "
                                    f"WHEN 'FATURA' THEN '; crédito de ' || {eur.format(x='d.CREDIT_NET')} || ' na fatura ' || d.CREDIT_INVOICE_NO "
                                    f"WHEN 'NOTA_CREDITO' THEN '; nota de crédito ' || d.NC_NO "
                                    f"WHEN 'PENDENTE' THEN '; crédito de ' || {eur.format(x='d.CREDIT_NET')} || ' a emitir' ELSE '' END",
         "CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "d.ACCOUNT_N")},
        label="contested bills (customer billing disputes)"))
    s.append(Link("CUSTOMER_BILL_DISPUTED_BY", DISPUTES,
                  {"CUSTOMER_BILL_ID": sid("BILL", "d.BILL_N"), "CUSTOMER_DISPUTED_AMOUNT_ID": sid("DISPUTE", "d.DISPUTE_N")},
                  label="dispute -> contested bill"))
    s.append(Link("CHARGE_DISPUTED_BY", DISPUTES,
                  {"APPLIED_CUSTOMER_BILLING_CHARGE_ID": sid("CHARGE", "d.CHARGE_N"), "CUSTOMER_DISPUTED_AMOUNT_ID": sid("DISPUTE", "d.DISPUTE_N")},
                  where="d.CHARGE_N IS NOT NULL", label="dispute -> contested charge line"))
    s.append(Link("COMMUNICATION_INTERATION_RESULTS_IN", DISPUTES,
                  {"COMMUNICATION_INTERACTION_ID": sid("INTERACTION", "d.CONTACT_N"), "ROOT_ENTITY_ID": sid("DISPUTE", "d.DISPUTE_N")},
                  label="contact -> the dispute it opened"))

    # --- credits on the next bill ---------------------------------------------------------------
    # Each credit line belongs to its bill's financial charge for its line type (catalog_links.py, code
    # 167: local BILL_N * 12 + the rate specification's local number, 8 adjustments and 9 rebates):
    # billing.py's RATE sets it for every charge line, these too.
    s.append(Entity(
        "APPLIED_CUSTOMER_BILLING_CHARGE_ADJUSTMENT", CREDITS, sid("CHARGE", "c.CHARGE_N"),
        dict(RATE, APPLIED_CUSTOMER_BILLING_RATE_ID=sid("CHARGE", "c.ADJUSTED_CHARGE_N")),
        where="c.CHARGE_TYPE = 'AJUSTE'", label="adjustments of wrongly billed charges (upheld disputes)"))
    s.append(Link("APPLIED_CUSTOMER_BILLING_CHARGE_ADJUSTMENT_ADJUSTS_APPLIED_CUSTOMER_BILLING_CHARGE", CREDITS,
                  {"APPLIED_CUSTOMER_BILLING_CHARGE_ID": sid("CHARGE", "c.ADJUSTED_CHARGE_N"),
                   "APPLIED_CUSTOMER_BILLING_CHARGE_ADJUSTMENT_ID": sid("CHARGE", "c.CHARGE_N")},
                  where="c.CHARGE_TYPE = 'AJUSTE'", label="adjustment -> the charge it corrects"))
    s.append(Link("APPLIED_CUSTOMER_BILLING_CHARGE_ADJUSTMENT_CUSTOMER_BILLING_DISPUTE", CREDITS,
                  {"CUSTOMER_BILLING_DISPUTE_ID": sid("DISPUTE", "c.DISPUTE_N"),
                   "APPLIED_CUSTOMER_BILLING_CHARGE_ADJUSTMENT_ID": sid("CHARGE", "c.CHARGE_N")},
                  where="c.CHARGE_TYPE = 'AJUSTE'", label="adjustment -> dispute"))
    rebate = {k: v for k, v in RATE.items() if k != "CUSTOMER_BILL_ID"}
    rebate.update({"APPLIED_CUSTOMER_BILLING_RATE.CUSTOMER_BILL_ID": sid("BILL", "c.BILL_N"),
                   "APPLIED_CUSTOMER_BILLING_REBATE.CUSTOMER_BILL_ID": sid("BILL", "c.BILL_N"),
                   "CUSTOMER_BILLING_ACCOUNT2_ID": sid("BILLING_ACCOUNT", "c.ACCOUNT_N"),
                   "CUSTOMER_DISPUTED_AMOUNT_ID": sid("DISPUTE", "c.DISPUTE_N"),
                   "APPLIED_CUSTOMER_BILLING_RATE_ID": f"IFF(c.ADJUSTED_CHARGE_N IS NULL, NULL, {sid('CHARGE', 'c.ADJUSTED_CHARGE_N')})"})
    s.append(Entity("APPLIED_CUSTOMER_BILLING_REBATE", CREDITS, sid("CHARGE", "c.CHARGE_N"), rebate,
                    where="c.CHARGE_TYPE = 'BONIFICACAO'", label="goodwill rebates (rejected disputes)"))

    # --- credit notes ---------------------------------------------------------------------------
    s.append(Link("CUSTOMER_BILL", NOTES,
                  {"CUSTOMER_BILL_ID": sid("CN_BILL", "n.CN_N"), "CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "n.ACCOUNT_N")},
                  label="credit notes (customer bill)"))
    s.append(Entity(
        "OFF_CYCLE_PARTY_BILL", NOTES, sid("CREDIT_NOTE", "n.CN_N"),
        {"BILL_NO": "n.NC_NO", "AMOUNT": "n.GROSS", "AMOUNT_CURRENCY": "'EUR'", "CUSTOMER_BILL_ID": sid("CN_BILL", "n.CN_N"),
         "PARTY_BILL_SPEC_ID": sid("BILL_SPEC", "IFF(n.IS_BUSINESS, 2, 1)"),
         "BILL_DATE": "n.ISSUE_DATE::TIMESTAMP_NTZ", "CREDIT_DATE": "n.ISSUE_DATE::TIMESTAMP_NTZ",
         "MAILING_DATE": "DATEADD(day, 1, n.ISSUE_DATE)::TIMESTAMP_NTZ",
         "OFF_CYCLE_PRODUCTION_REASON": "'Nota de crédito que retifica a fatura ' || n.INVOICE_NO || CASE n.KIND "
                                        "WHEN 'POS_CESSACAO' THEN ' (emitida após a cessação do contrato)' ELSE ' (contestação)' END"},
        label="credit notes (off-cycle bill, NC series)"))
    s.append(Entity(
        "APPLIED_CUSTOMER_BILL_ADJUSTMENT", NOTES, sid("CN_LINE", "n.CN_N"),
        {"DATE": "n.ISSUE_DATE::TIMESTAMP_NTZ",
         "APPLIED_CUSTOMER_BILLING_RATE.DESCRIPTION": "CASE WHEN n.KIND = 'POS_CESSACAO' THEN 'Anulação da fatura ' || n.INVOICE_NO "
                                                       "|| ' - serviço faturado após a cessação do contrato' "
                                                       "ELSE 'Crédito relativo à fatura ' || n.INVOICE_NO END",
         "APPLIED_CUSTOMER_BILLING_RATE.ID": "n.NC_NO || '/1'", "QUANTITY": "n.NET", "QUANTITY_CURRENCY": "'EUR'",
         "APPLIED_CUSTOMER_BILLING_RATE.CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "n.ACCOUNT_N"),
         "APPLIED_CUSTOMER_BILL_ADJUSTMENT.CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "n.ACCOUNT_N"),
         "CUSTOMER_BILL_ID": sid("CN_BILL", "n.CN_N"),
         "APPLIED_CUSTOMER_BILLING_RATE_SPEC_ID": sid("RATE_SPEC", "IFF(n.KIND IN ('POS_CESSACAO', 'MENSALIDADE_DUPLICADA', 'DESCONTO_EM_FALTA'), 8, 9)")},
        label="credit note lines (bill adjustments)"))
    s.append(Link("APPLIED_CUSTOMER_BILL_ADJUSTMENT_ADJUSTS_CUSTOMER_BILL", NOTES,
                  {"CUSTOMER_BILL_ID": sid("BILL", "n.BILL_N"), "APPLIED_CUSTOMER_BILL_ADJUSTMENT_ID": sid("CN_LINE", "n.CN_N")},
                  label="credit note line -> the bill it corrects"))
    s.append(Link("APPLIED_CUSTOMER_BILL_ADJUSTMENT_CUSTOMER_BILLING_DISPUTE", NOTES,
                  {"CUSTOMER_BILLING_DISPUTE_ID": sid("DISPUTE", "n.DISPUTE_N"), "APPLIED_CUSTOMER_BILL_ADJUSTMENT_ID": sid("CN_LINE", "n.CN_N")},
                  label="credit note line -> dispute"))
    s.append(Entity(
        "APPLIED_CUSTOMER_BILLING_TAX_RATE", NOTES, sid("CN_TAX", "n.CN_N"),
        {"TAX_DEFINITION_ID": sid("TAX_DEFINITION", "n.TAX_N"), "DATE": "n.ISSUE_DATE::TIMESTAMP_NTZ",
         "APPLIED_CUSTOMER_BILLING_RATE.DESCRIPTION": "'IVA ' || ROUND(n.VAT_RATE * 100) || '% sobre ' || REPLACE(TO_VARCHAR(n.NET, 'FM999990.00'), '.', ',') || ' €'",
         "APPLIED_CUSTOMER_BILLING_RATE.ID": "n.NC_NO || '/IVA'", "QUANTITY": "n.VAT", "QUANTITY_CURRENCY": "'EUR'",
         "APPLIED_CUSTOMER_BILLING_RATE.CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "n.ACCOUNT_N"),
         "CUSTOMER_BILL_ID": sid("CN_BILL", "n.CN_N"), "APPLIED_CUSTOMER_BILLING_RATE_SPEC_ID": sid("RATE_SPEC", "6")},
        label="credit note VAT lines"))
    return s
