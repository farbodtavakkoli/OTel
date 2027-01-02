"""SID load module (data release V5): accounts, balances and disputes from facts the data already holds:
each postpaid billing account's balance at every bill it was issued, the cost-centre accounts under their
customer's main account, the currency of every account, a sub-ledger account per customer and per
partner, the account manager of each managed business account, the payments each account made, the
agencies that collect payments and the tax jurisdictions of VAT, the VAT on the radio sites' energy,
the dispute lifecycle (opened, accepted or rejected, completed), what each partner contract prices, and
the six revenue-assurance controls of the semantic layer with their measures (what they find is written
back after the semantic phase, in writeback.py)."""
from __future__ import annotations

from sidload import Entity, Link

from .catalog import vals
from .disputes import KIND_PT
from .ids import CODES, W, register, sid
from .partners import AGR_COLS, AGR_SPECS, PLAN_COLS, PLANS

register("accounts_links", {
    "ACC_BALANCE": 186, "ACC_CURRENCY": 187, "ACC_RELATIONSHIP": 188, "FIN_ACCOUNT": 189, "DISPUTED_AMOUNT": 190,
    "DISPUTE_ACTIVITY": 191, "COST_TAX": 192, "ACC_ORG": 193, "ACC_ROLE": 194, "ACC_CATALOG": 195,
})

CORE = "SID_CORE"        # the SID database: partner accounts are read as partners.py and care.py wrote them
E12, E13 = "1000000000000", "10000000000000"
# Local numbers inside the shared codes. ACC_CATALOG: balance types n, the billing period 1e12 + n,
# revenue-assurance parameters 2e12 + n (controls 1-6, KPIs 100 + j), violation specifications 3e12 + n,
# partner account assignments 4e12 + ORG_N. ACC_ROLE: tax jurisdictions L_VAT.TAX_N, payment agencies
# 1e12 + n, partner agreement items 2e12 + ORG_N * 100 + k. ACC_ORG: organisations n, their names 1e12 + n.
RA_PARAMETER = "2000000000000"
RA_KPI = "2000000000100"
RA_SPEC = "3000000000000"


def eur(x: str) -> str:
    """An amount as Portuguese text: 1234.5 -> '1234,50 €'."""
    return f"REPLACE(TO_VARCHAR({x}, 'FM9999990.00'), '.', ',') || ' €'"


# --- balances ------------------------------------------------------------------------------------
# What each billing account owes at the end of each day it was billed: the bills issued (with VAT)
# less the payments received, the credit notes issued (negative totals) and the debts written off, up
# to that day. Only issued bills count: one with a net of zero or below is never issued (02_world_70).
# Prepaid credit is not tracked (DATA_GUIDE), so prepaid lines, which get no bills, have no balance.
PRELUDE = f"""
CREATE OR REPLACE TABLE {W}.L_ACCOUNTS_LINKS_BALANCE AS
WITH ev AS (
  SELECT ACCOUNT_N, BILL_DATE AS D, 4 AS ORD, BILL_N, INVOICE_NO, ROUND(TOTAL_GROSS, 2)::NUMBER(14, 2) AS AMOUNT
  FROM {W}.W_BILL_TOTAL
  UNION ALL SELECT ACCOUNT_N, PAID_DATE, 1, NULL, NULL, -ROUND(AMOUNT, 2)::NUMBER(14, 2) FROM {W}.W_PAYMENT WHERE PAID_DATE IS NOT NULL
  UNION ALL SELECT ACCOUNT_N, ISSUE_DATE, 2, NULL, NULL, ROUND(GROSS, 2)::NUMBER(14, 2) FROM {W}.W_CREDIT_NOTE
  UNION ALL SELECT ACCOUNT_N, WRITE_OFF_FROM, 3, NULL, NULL, -ROUND(AMOUNT, 2)::NUMBER(14, 2) FROM {W}.W_DUNNING
  WHERE STATUS = 'Abatido ao ativo'
), run AS (
  -- a bill sorts after the payments, credit notes and write-offs of its own day
  SELECT ev.*, SUM(AMOUNT) OVER (PARTITION BY ACCOUNT_N ORDER BY D, ORD, BILL_N ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS BALANCE
  FROM ev
)
SELECT BILL_N, ACCOUNT_N, D AS BILL_DATE, INVOICE_NO, BALANCE::NUMBER(14, 2) AS BALANCE,
       LEAD(D) OVER (PARTITION BY ACCOUNT_N ORDER BY D) AS NEXT_BILL_DATE
FROM run WHERE ORD = 4;
"""
BALANCES = f"{W}.L_ACCOUNTS_LINKS_BALANCE b"
BALANCE_TYPES = [  # n, code, name, description
    (1, "TSA-DIVIDA", "Saldo em dívida",
     "O que o cliente deve à SnowTelco na data de cada fatura: faturas emitidas menos pagamentos, notas de crédito e dívidas abatidas ao ativo"),
    (2, "TSA-CREDOR", "Saldo a favor do cliente",
     "Notas de crédito emitidas sobre faturas já pagas excedem o que o cliente deve: a SnowTelco deve-lhe a diferença"),
]

# --- partner accounts (138: roaming partners, interconnected operators, dealers and suppliers) ----------
BP_ACCOUNTS = f"""(SELECT b.BUSINESS_PARTNER_ACCOUNT_ID AS ID, MOD(b.BUSINESS_PARTNER_ACCOUNT_ID, {E13}) AS ORG_N, a.NAME, a.TYPE
 FROM {CORE}.ENGAGED_PARTY.BUSINESS_PARTNER_ACCOUNT b JOIN {CORE}.COMMON.ACCOUNT a ON a.ACCOUNT_ID = b.BUSINESS_PARTNER_ACCOUNT_ID
 WHERE b._SOURCE_SYSTEM = 'SNOWTELCO_SYNTH') p"""
EURO = f"(SELECT CURRENCY_N FROM {W}.W_CURRENCY WHERE CODE = 'EUR') e"

# --- payment agencies and the tax authority ----------------------------------------------------------
# The collection methods name the two agencies ('Entidade 21345 (SIBS)', 'Payshop (CTT)'); the VAT
# definitions name the tax administration (AT, whose Portal das Finanças REF_VAT cites).
ORGS = [  # n, name, organisation type, name type, since (the SID records they belong to)
    (1, "SIBS", "Rede de pagamentos", "Nome comercial", "2005-01-01"),          # payment method specifications
    (2, "Payshop", "Rede de pagamentos", "Nome comercial", "2005-01-01"),
    (3, "Autoridade Tributária e Aduaneira", "Administração tributária do Estado", "Designação oficial", "2011-01-01"),  # VAT definitions
]
AGENCIES = [  # n, organisation, code, what it collects for SnowTelco
    (1, 1, "AGC-SIBS", "Agente de cobrança - SIBS",
     "Recebe por conta da SnowTelco os pagamentos de faturas por referência Multibanco (entidade 21345) e os carregamentos "
     "pré-pagos na rede Multibanco"),
    (2, 2, "AGC-PAYSHOP", "Agente de cobrança - Payshop",
     "Recebe por conta da SnowTelco os carregamentos pré-pagos nos agentes da rede Payshop (CTT)"),
]
# One VAT jurisdiction per tax region of the three VAT definitions (L_VAT.TAX_N, as catalog.py
# numbers them); every one is declared and paid to AT. Legal bases as REF_VAT gives them.
JURISDICTIONS = [  # L_VAT region, code, name, level, legal basis of the standard rate
    ("mainland", "CONTINENTE", "IVA - Continente", "Nacional (continente)",
     "Taxa normal do Código do IVA, artigo 18.º, n.º 1, alínea c) (redação da Lei n.º 55-A/2010)"),
    ("madeira", "MADEIRA", "IVA - Região Autónoma da Madeira", "Regional (região autónoma)",
     "Taxa normal regional do Código do IVA, artigo 18.º, n.º 3, alínea b) (redação da Lei n.º 14-A/2012)"),
    ("azores", "ACORES", "IVA - Região Autónoma dos Açores", "Regional (região autónoma)",
     "Taxa normal regional do Decreto Legislativo Regional n.º 15-A/2021/A"),
]

# --- disputes --------------------------------------------------------------------------------------
# Each contested bill is a disputed amount, due for an answer 15 working days after it was opened (the
# wait after which customers take it to the complaints book, 02_world_71). Its lifecycle: opened with
# the amount contested; accepted with the amount credited (upheld or partly upheld) or rejected; and
# completed when the credit reached a bill or a credit note, or when the rejection was sent (the
# decision; a goodwill credit completes it when it reaches the bill). Credits still to issue and the
# disputes under analysis are not completed.
DISPUTES = f"""(SELECT d.*, b.INVOICE_NO, k1.D AS ANSWER_DUE,
        CASE d.CREDIT_VIA WHEN 'FATURA' THEN cb.BILL_DATE::TIMESTAMP_NTZ WHEN 'NOTA_CREDITO' THEN n.ISSUE_DATE::TIMESTAMP_NTZ
             WHEN 'PENDENTE' THEN NULL ELSE d.DECIDED_TS END AS COMPLETED_TS
 FROM {W}.W_DISPUTE d
 JOIN {W}.W_BILL b ON b.BILL_N = d.BILL_N
 LEFT JOIN {W}.W_BILL cb ON cb.BILL_N = d.CREDIT_BILL_N
 LEFT JOIN {W}.W_CREDIT_NOTE n ON n.CN_N = d.CN_N
 JOIN {W}.W_CAL k0 ON k0.D = d.OPENED_TS::DATE
 JOIN {W}.W_CAL k1 ON k1.OFFICE_IDX = k0.OFFICE_IDX + 15 AND k1.IS_OFFICE_DAY) d"""
# What SnowTelco answers when it rejects a contestation: the charge was right for its kind.
REJECTION = ("CASE d.KIND WHEN 'ROAMING' THEN 'Consumos de roaming fora da UE faturados de acordo com o tarifário em vigor' "
             "WHEN 'PACOTES_DADOS' THEN 'Pacotes de dados adicionais ativados e faturados de acordo com o tarifário' "
             "WHEN 'ATUALIZACAO_PRECO' THEN 'Atualização de preço comunicada com a antecedência devida e faturada corretamente' "
             "WHEN 'CREDITO_AVARIA' THEN 'Indisponibilidade do serviço inferior a 24 horas, que não dá direito a crédito' "
             "WHEN 'POS_CESSACAO' THEN 'Serviço faturado até à data efetiva de cessação do contrato' "
             "WHEN 'MENSALIDADE_DUPLICADA' THEN 'Mensalidades faturadas confirmadas após análise' "
             "ELSE 'Desconto não aplicável ao período faturado' END")

# --- revenue assurance: the six controls of semantic/2e_revenue_assurance.sql --------------------------
CONTROLS = [  # k, code, name, category, what each finding is, the rule (on SID alone)
    (1, "RA-01", "Faturado mais tarde", "Faturação de consumos",
     "Consumo tarifado faturado numa fatura posterior à do seu mês, porque o registo TAP chegou depois do ciclo de faturação",
     "Consumos tarifados (PRODUCT_USAGE) cuja linha de fatura está numa fatura de um mês posterior ao mês de utilização"),
    (2, "RA-02", "Por faturar após fatura", "Faturação de consumos",
     "Consumo tarifado ainda por faturar, embora já tenha saído para o cliente uma fatura posterior ao seu mês: falhou o seu ciclo de faturação",
     "Consumos tarifados sem linha de fatura, nem prescritos nem de conta encerrada, de clientes cuja última fatura é posterior ao fim "
     "do mês de utilização"),
    (3, "RA-03", "Prescrito", "Faturação de consumos",
     "Consumo tarifado mais de seis meses após a utilização, quando já não pode ser faturado (Lei 23/96, artigo 10.º): receita perdida",
     "Consumos tarifados sem linha de fatura cuja última fatura do cliente saiu mais de seis meses depois da utilização"),
    (4, "RA-04", "Após a fatura final", "Faturação de consumos",
     "Consumo tarifado depois de emitida a fatura final da conta: receita perdida",
     "Consumos tarifados sem linha de fatura de clientes que saíram e cuja fatura do mês de saída já foi emitida"),
    (5, "RA-05", "Conta órfã", "Integridade de contas",
     "Conta de faturação que nenhum cliente detém, deixada pela migração do sistema de faturação anterior",
     "Contas de faturação (CUSTOMER_BILLING_ACCOUNT) sem cliente que as detenha (CUSTOMER_POSSESES)"),
    (6, "RA-06", "Cliente duplicado", "Integridade de clientes",
     "Indivíduo com o NIF de outro (comparado nos oito primeiros dígitos, pelo que um dígito de controlo errado ainda coincide): "
     "cópia feita pelo sistema de faturação ou por um antigo sistema das lojas",
     "Indivíduos com NIF de nove dígitos agrupados pelos oito primeiros; em cada grupo de mais de um mantém-se o que é cliente com mais "
     "papéis e os restantes são duplicados dele"),
]
CONTROL_COLS = ["K", "CODE", "NAME", "CATEGORY", "CHECKS", "RULE"]
# Measures of the controls (REVENUE_ASSURANCE_KPI, local 2e12 + 100 + j); writeback.py writes their values.
KPIS = (
    [(k, k, f"{code} {name} - ocorrências", cat, "Mensal", f"Ocorrências que o controlo {code} encontrou",
      "Número de ocorrências do controlo por mês de utilização" if k <= 4 else "Número de ocorrências do controlo em cada execução")
     for k, code, name, cat, _, _ in CONTROLS]
    + [(10 + k, k, f"{code} {name} - valor (EUR)", cat, "Mensal", f"Valor dos consumos tarifados que o controlo {code} encontrou",
        "Soma, em euros sem IVA, dos consumos tarifados que o controlo encontrou, por mês de utilização")
       for k, code, name, cat, _, _ in CONTROLS if k <= 4]
    + [(21, None, "Lacuna diária de roaming fora da UE", "Faturação de consumos", "Diária",
        "Linhas em roaming fora da UE que a rede viu e que ainda não têm consumo tarifado: registos TAP por receber do parceiro",
        "Por dia e país fora da UE: linhas móveis com tráfego nesse país menos as linhas com um dia de roaming tarifado nesse país "
        "(nunca negativo)")]
)
KPI_COLS = ["J", "K", "NAME", "CATEGORY", "FREQUENCY", "DESCR", "RULE"]

# --- what each partner contract prices -----------------------------------------------------------------
# One item per rate a roaming or interconnect agreement settles (W_SETTLEMENT_LINE) and per commission plan
# an agency agreement paid (W_COMMISSION), plus the clawback where one was made: k 1-3 EU roaming at a share
# of the EU caps, 4-6 negotiated IOTs outside the EU, 7-8 termination at the Eurorates, 10 + plan.
AGR_ITEMS = f"""(SELECT x.ORG_N, x.K, o.NAME AS PARTNER, o.DATA_CAP_FACTOR, o.VOICE_SMS_CAP_FACTOR, o.NON_EU_DATA_EUR_GB,
        o.NON_EU_VOICE_EUR_MIN, o.NON_EU_SMS_EUR, p.NAME AS PLAN_NAME, p.FORMULA,
        g.PREFIX || '-' || YEAR(o.SINCE_DATE) || '/' || LPAD(o.ORG_N::VARCHAR, 4, '0') AS DOC
 FROM (SELECT DISTINCT l.ORG_N,
              CASE l.RATE_CODE WHEN 'EU_ROAM_DATA' THEN 1 WHEN 'EU_ROAM_VOICE' THEN 2 WHEN 'EU_ROAM_SMS' THEN 3
                   WHEN 'EU_MTR' THEN 7 WHEN 'EU_FTR' THEN 8
                   ELSE CASE l.SERVICE WHEN 'DADOS' THEN 4 WHEN 'VOZ' THEN 5 ELSE 6 END END AS K
       FROM {W}.W_SETTLEMENT_LINE l
       UNION SELECT c.ORG_N, 10 + p.SPEC_N FROM {W}.W_COMMISSION c JOIN (SELECT * FROM {vals(PLAN_COLS, PLANS)}) p ON p.PLAN_CODE = c.PLAN_CODE
       UNION SELECT c.ORG_N, 16 FROM {W}.W_COMMISSION c WHERE c.CLAWBACK_AMOUNT > 0) x
 JOIN {W}.L_PARTNERS_ORG o ON o.ORG_N = x.ORG_N
 JOIN (SELECT * FROM {vals(AGR_COLS, AGR_SPECS)}) g ON g.CODE = o.AGREEMENT_TYPE AND g.SPEC_N <= 3
 LEFT JOIN (SELECT * FROM {vals(PLAN_COLS, PLANS)}) p ON 10 + p.SPEC_N = x.K) i"""
CAP = "(i.{f} * 100)::NUMBER(5, 1) || '% do limite grossista de {what} do Regulamento (UE) 2022/612 ({art})'"
ITEM_NAME = ("CASE i.K WHEN 1 THEN 'Roaming na UE/EEE - dados' WHEN 2 THEN 'Roaming na UE/EEE - voz' WHEN 3 THEN 'Roaming na UE/EEE - SMS' "
             "WHEN 4 THEN 'Roaming fora da UE/EEE - dados' WHEN 5 THEN 'Roaming fora da UE/EEE - voz' WHEN 6 THEN 'Roaming fora da UE/EEE - SMS' "
             "WHEN 7 THEN 'Terminação de chamadas na rede móvel' WHEN 8 THEN 'Terminação de chamadas na rede fixa' ELSE i.PLAN_NAME END")
ITEM_DESCR = (
    "CASE i.K "
    f"WHEN 1 THEN 'Tarifa interoperadores (IOT) a ' || {CAP.format(f='DATA_CAP_FACTOR', what='dados', art='artigo 11.º, n.º 1')} "
    f"WHEN 2 THEN 'Tarifa interoperadores (IOT) a ' || {CAP.format(f='VOICE_SMS_CAP_FACTOR', what='chamadas', art='artigo 9.º, n.º 1')} "
    f"WHEN 3 THEN 'Tarifa interoperadores (IOT) a ' || {CAP.format(f='VOICE_SMS_CAP_FACTOR', what='SMS', art='artigo 10.º, n.º 1')} "
    "WHEN 4 THEN 'IOT negociado de ' || TO_VARCHAR(i.NON_EU_DATA_EUR_GB, 'FM990.00') || ' EUR/GB (acordo bilateral de roaming)' "
    "WHEN 5 THEN 'IOT negociado de ' || TO_VARCHAR(i.NON_EU_VOICE_EUR_MIN, 'FM990.00') || ' EUR/min (acordo bilateral de roaming)' "
    "WHEN 6 THEN 'IOT negociado de ' || TO_VARCHAR(i.NON_EU_SMS_EUR, 'FM990.00') || ' EUR/SMS (acordo bilateral de roaming)' "
    "WHEN 7 THEN 'Terminação recíproca à Eurotarifa de terminação móvel (Regulamento Delegado (UE) 2021/654 da Comissão, artigo 4.º, n.º 1)' "
    "WHEN 8 THEN 'Terminação recíproca à Eurotarifa de terminação fixa (Regulamento Delegado (UE) 2021/654 da Comissão, artigo 5.º, n.º 1)' "
    "ELSE i.FORMULA END")


def specs() -> list:
    s: list = [PRELUDE]
    # --- balances at each bill --------------------------------------------------------------------
    s.append(Link("ACCOUNT_BALANCE_TYPE", vals(["N", "CODE", "NAME", "DESCR"], BALANCE_TYPES),
                  {"ACCOUNT_BALANCE_TYPE_ID": sid("ACC_CATALOG", "v.N"), "ID": "v.CODE", "NAME": "v.NAME", "DESCRIPTION": "v.DESCR",
                   "BALANCE_CLASS": "'Monetário (pós-pago)'", "VALID_FOR_START_DATE_TIME": "'2005-01-01'::TIMESTAMP_NTZ"},
                  label="balance types: owed, in the customer's favour"))
    s.append(Entity(
        "CUSTOMER_BILLING_ACCOUNT_BALANCE", BALANCES, sid("ACC_BALANCE", "b.BILL_N"),
        {"ID": "'SLD-' || b.INVOICE_NO", "REMAINING_AMOUNT": "TO_VARCHAR(b.BALANCE, 'FM9999999990.00') || ' EUR'",
         # it holds until the next bill replaces it
         "VALID_FOR_START_DATE_TIME": "b.BILL_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "b.NEXT_BILL_DATE::TIMESTAMP_NTZ",
         "ACCOUNT_ID": sid("BILLING_ACCOUNT", "b.ACCOUNT_N"), "CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "b.ACCOUNT_N")},
        label="billing account balance after each issued bill"))
    s.append(Link("ACCOUNT_BALANCE_TYPE_DESCRIBES", BALANCES,
                  {"ACCOUNT_BALANCE_ID": sid("ACC_BALANCE", "b.BILL_N"), "ACCOUNT_BALANCE_TYPE_ID": sid("ACC_CATALOG", "IFF(b.BALANCE < 0, 2, 1)")},
                  label="balance -> its type"))

    # --- account structure, currency and sub-ledger -------------------------------------------------
    cost_centres = f"""{W}.W_ACCOUNT a
JOIN {W}.W_ACCOUNT m ON m.CUST_N = a.CUST_N AND m.ORG_N IS NULL
JOIN {W}.W_CUSTOMER c ON c.CUST_N = a.CUST_N
JOIN {W}.W_CUST_LIFE cl ON cl.CUST_N = a.CUST_N"""
    s.append(Link("ACCOUNT_RELATIONSHIP", cost_centres,
                  {"ACCOUNT_RELATIONSHIP_ID": sid("ACC_RELATIONSHIP", "a.ACCOUNT_N"), "TYPE": "'Centro de custo de'",
                   "CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "a.ACCOUNT_N"),
                   "CUSTOMER_BILLING_ACCOUNT2_ID": sid("BILLING_ACCOUNT", "m.ACCOUNT_N"),
                   "VALID_FOR_START_DATE_TIME": "c.ACQ_DATE::TIMESTAMP_NTZ", "VALID_FOR_END_DATE_TIME": "cl.CHURN_DATE::TIMESTAMP_NTZ"},
                  where="a.ORG_N IS NOT NULL", label="cost-centre account -> its customer's main account"))
    # Every bill, billing rate and settlement is in euros.
    s.append(Link("ACCOUNT_CURRENCY", f"{W}.W_ACCOUNT a CROSS JOIN {EURO}",
                  {"ACCOUNT_CURRENCY_ID": sid("ACC_CURRENCY", "a.ACCOUNT_N"), "ACCOUNT_ID": sid("BILLING_ACCOUNT", "a.ACCOUNT_N"),
                   "CURRENCY_ID": sid("CURRENCY", "e.CURRENCY_N"), "IS_DEFAULT": "TRUE", "PRECISION": "2"},
                  label="billing account -> euro"))
    s.append(Link("ACCOUNT_CURRENCY", f"{BP_ACCOUNTS} CROSS JOIN {EURO}",
                  {"ACCOUNT_CURRENCY_ID": sid("ACC_CURRENCY", f"{E12} + p.ORG_N"), "ACCOUNT_ID": "p.ID", "PARTY_ACCOUNT_ID": "p.ID",
                   "CURRENCY_ID": sid("CURRENCY", "e.CURRENCY_N"), "IS_DEFAULT": "TRUE", "PRECISION": "2"},
                  label="business partner account -> euro"))
    # A sub-ledger account per party with accounts: each customer over its billing accounts, each
    # partner or supplier over its business partner account (every such party holds one, same number).
    customers = f"""(SELECT a.CUST_N, MAX(cl.CHURN_DATE) AS CHURN_DATE FROM {W}.W_ACCOUNT a
 JOIN {W}.W_CUST_LIFE cl ON cl.CUST_N = a.CUST_N GROUP BY 1) f"""
    s.append(Entity("FINANCIAL_ACCOUNT", customers, sid("FIN_ACCOUNT", "f.CUST_N"),
                    {"ID": "'CCC' || LPAD(f.CUST_N::VARCHAR, 9, '0')",
                     "NAME": "'Conta corrente do cliente ' || LPAD((100000000 + f.CUST_N)::VARCHAR, 9, '0')",
                     "STATUS": "IFF(f.CHURN_DATE IS NULL, 'Ativa', 'Encerrada')", "TYPE": "'Conta corrente de cliente'"},
                    label="customer sub-ledger accounts"))
    s.append(Entity("FINANCIAL_ACCOUNT", BP_ACCOUNTS, sid("FIN_ACCOUNT", f"{E12} + p.ORG_N"),
                    {"ID": "'CCP' || LPAD(p.ORG_N::VARCHAR, 6, '0')", "NAME": "'Conta corrente - ' || p.NAME", "STATUS": "'Ativa'",
                     "TYPE": "IFF(p.TYPE = 'Conta de fornecedor', 'Conta corrente de fornecedor', 'Conta corrente de parceiro')"},
                    label="partner and supplier sub-ledger accounts"))
    s.append(Link("BUSINESS_PARTNER_ACCOUNT_ASSIGNMENT", BP_ACCOUNTS,
                  {"BUSINESS_PARTNER_ACCOUNT_ASSIGNMENT_ID": sid("ACC_CATALOG", "4000000000000 + p.ORG_N"),
                   "PARTY_ACCOUNT_ID": "p.ID", "FINANCIAL_ACCOUNT_ID": sid("FIN_ACCOUNT", f"{E12} + p.ORG_N"), "IS_DEFAULT": "TRUE",
                   "ASSIGNMENT_PURPOSE": "CASE p.TYPE WHEN 'Conta de parceiro de roaming' THEN 'Liquidações de roaming, a receber e a pagar, e os seus pagamentos' "
                                         "WHEN 'Conta de interligação' THEN 'Liquidações de interligação, a receber e a pagar, e os seus pagamentos' "
                                         "WHEN 'Conta de comissões de agência' THEN 'Extratos de comissões e estornos, e os seus pagamentos' "
                                         "ELSE 'Faturas do fornecedor e os seus pagamentos' END"},
                  label="business partner account -> its party's sub-ledger account"))
    # The account manager responsible for each managed business account: the one holding its
    # customer's seat on the account's last day in the data (W_CUST_SEAT, W_ACCOUNT_MANAGER).
    managed = f"""(SELECT a.ACCOUNT_N, m.AM_N
 FROM {W}.W_CUST_SEAT cs
 JOIN {W}.W_ACCOUNT a ON a.CUST_N = cs.CUST_N
 JOIN {W}.W_CUST_LIFE cl ON cl.CUST_N = cs.CUST_N
 JOIN {W}.W_ACCOUNT_MANAGER m ON m.BOOK = cs.BOOK AND m.REGION = cs.REGION AND m.SEAT = cs.SEAT
 QUALIFY ROW_NUMBER() OVER (PARTITION BY a.ACCOUNT_N ORDER BY
   IFF(m.START_DATE <= LEAST(COALESCE(cl.CHURN_DATE, '<% end_date %>'::DATE), '<% end_date %>'::DATE)
       AND COALESCE(m.END_DATE, '9999-12-31'::DATE) >= LEAST(COALESCE(cl.CHURN_DATE, '<% end_date %>'::DATE), '<% end_date %>'::DATE), 0, 1),
   m.START_DATE, m.AM_N) = 1) x"""
    s.append(Link("PARTY_ROLE_INVOLVED_IN_ACCOUNT", managed,
                  {"ACCOUNT_ID": sid("BILLING_ACCOUNT", "x.ACCOUNT_N"), "PARTY_ROLE_ID": sid("SALES_AGENT", "200000 + x.AM_N")},
                  label="managed business account -> its account manager"))
    # Each bill payment comes from the billing account of the bill it pays (top-ups have no account).
    s.append(Link("CUSTOMER_PAYMENT_RECEIVED_FROM_CUST_ACC", f"{W}.W_PAYMENT p",
                  {"CUSTOMER_BILLING_ACCOUNT_ID": sid("BILLING_ACCOUNT", "p.ACCOUNT_N"), "CUSTOMER_PAYMENT_ID": sid("PAYMENT", "p.BILL_N")},
                  where="p.PAID_DATE IS NOT NULL", label="bill payment -> billing account it came from"))

    # --- bill runs ---------------------------------------------------------------------------------
    # The four cycle specifications bill the previous calendar month (catalog.py).
    s.append(Link("BILLING_PERIOD", "(SELECT 1 AS N) x",
                  {"BILLING_PERIOD_ID": sid("ACC_CATALOG", f"{E12} + x.N"), "NAME": "'Mês'", "FREQUENCY": "'Mensal'",
                   "DESCRIPTION": "'Mês civil: cada ciclo fatura o mês anterior à sua data de faturação'"},
                  label="billing period (calendar month)"))
    runs = f"""(SELECT DISTINCT a.BILL_CYCLE, t.MONTH_IDX, IFF(c.IS_BUSINESS, 2, 1) AS SPEC_N
 FROM {W}.W_BILL t JOIN {W}.W_ACCOUNT a ON a.ACCOUNT_N = t.ACCOUNT_N JOIN {W}.W_CUSTOMER c ON c.CUST_N = a.CUST_N
 WHERE t.INVOICE_NO IS NOT NULL) r"""
    s.append(Link("CYCLE_TRIGGERS_CREATION_OF_BILL_DESCRIBED_BY", runs,
                  {"PARTY_BILLING_CYCLE_ID": sid("BILL_CYCLE", "r.BILL_CYCLE * 100 + r.MONTH_IDX"), "PARTY_BILL_SPEC_ID": sid("BILL_SPEC", "r.SPEC_N")},
                  label="bill run -> the bill specifications of the bills it issued"))

    # --- payment agencies and tax jurisdictions ---------------------------------------------------------
    orgs = vals(["N", "NAME", "ORG_TYPE", "NAME_TYPE", "SINCE"], ORGS)
    s.append(Entity("ATOMIC_ORGANIZATION", orgs, sid("ACC_ORG", "v.N"),
                    {"PARTY.VALID_FOR_START_DATE_TIME": "v.SINCE::TIMESTAMP_NTZ", "IS_LEGAL_ENTITY": "TRUE", "TYPE": "v.ORG_TYPE"},
                    label="payment agencies (SIBS, Payshop) and the tax authority"))
    s.append(Entity("ORGANIZATION_NAME", orgs, sid("ACC_ORG", f"{E12} + v.N"),
                    {"ORGANIZATION_ID": sid("ACC_ORG", "v.N"), "PARTY_ID": sid("ACC_ORG", "v.N"), "LANGUAGE_ID": sid("LANGUAGE", "1"),
                     "TRADING_NAME": "v.NAME", "NAME_TYPE": "v.NAME_TYPE", "VALID_FOR_START_DATE_TIME": "v.SINCE::TIMESTAMP_NTZ"},
                    label="their names"))
    role = {"PARTY_ROLE.STATUS": "'Ativo'", "ROOT_ENTITY.ID": "v.CODE", "ROOT_ENTITY.NAME": "v.NAME", "ROOT_ENTITY.DESCRIPTION": "v.DESCR"}
    s.append(Entity("THIRD_PARTY_PAYMENT_AGENCY", vals(["N", "ORG_N", "CODE", "NAME", "DESCR"], AGENCIES), sid("ACC_ROLE", f"{E12} + v.N"),
                    dict(role, PARTY_ID=sid("ACC_ORG", "v.ORG_N"), ORGANIZATION_ID=sid("ACC_ORG", "v.ORG_N"),
                         **{"PARTY_ROLE.VALID_FOR_START_DATE_TIME": "'2005-01-01'::TIMESTAMP_NTZ"}),
                    label="third-party payment agencies"))
    jurisdictions = f"""(SELECT t.TAX_N, v.CODE, v.NAME, v.LEVEL,
        v.BASIS || ': ' || ROUND(t.VAT_RATE * 100) || '%; liquidado nas faturas e entregue à Autoridade Tributária e Aduaneira' AS DESCR
 FROM {W}.L_VAT t JOIN (SELECT * FROM {vals(["REGION_TYPE", "CODE", "NAME", "LEVEL", "BASIS"], JURISDICTIONS)}) v
   ON v.REGION_TYPE = t.REGION_TYPE) v"""
    s.append(Entity("TAX_JURISDICTION", jurisdictions, sid("ACC_ROLE", "v.TAX_N"),
                    dict(role, PARTY_ID=sid("ACC_ORG", "3"), ORGANIZATION_ID=sid("ACC_ORG", "3"), LEVEL="v.LEVEL",
                         **{"ROOT_ENTITY.ID": "'JUR-IVA-' || v.CODE", "PARTY_ROLE.VALID_FOR_START_DATE_TIME": "'2011-01-01'::TIMESTAMP_NTZ"}),
                    label="VAT jurisdictions (mainland, Madeira, Azores), all administered by AT"))

    # --- VAT on the sites' energy ------------------------------------------------------------------------
    # Each energy cost item (energy.py: grid electricity, generator diesel) is net of VAT; its VAT is the
    # standard rate of the site's tax region on the net amount.
    energy = f"""{W}.W_SITE_ENERGY_MONTH m
JOIN {W}.W_SITE_POWER p ON p.SITE_N = m.SITE_N
JOIN {W}.W_SITE st ON st.SITE_N = m.SITE_N
JOIN {W}.L_VAT v ON v.REGION_TYPE = st.REGION_TYPE
JOIN (SELECT 1 AS K UNION ALL SELECT 2) k ON k.K = 1 OR m.DIESEL_L > 0"""
    cost_n = "(m.SITE_N * 1000 + DATEDIFF(month, '2024-01-01', m.MONTH_START)) * 10 + k.K"   # energy.py's COST_N
    net = "ROUND(IFF(k.K = 1, m.GRID_EUR, m.DIESEL_EUR), 2)"
    s.append(Link("TAX_ITEM", energy,
                  {"TAX_ITEM_ID": sid("COST_TAX", cost_n), "COST_ITEM_ID": sid("ENERGY_COST", f"5000000000000 + {cost_n}"),
                   "TAX_CATEGORY": "'IVA'", "TAX_RATE": "v.VAT_RATE", "TAX_AMOUNT": f"ROUND({net} * v.VAT_RATE, 2)",
                   "TAX_AMOUNT_CURRENCY": "'EUR'"},
                  label="VAT on the energy cost items"))

    # --- dispute lifecycle -------------------------------------------------------------------------------
    dispute_id = "'CF-' || YEAR(d.OPENED_TS) || '-' || LPAD(d.DISPUTE_N::VARCHAR, 7, '0')"   # disputes.py
    s.append(Entity(
        "DISPUTED_AMOUNT", DISPUTES, sid("DISPUTED_AMOUNT", "d.DISPUTE_N"),
        {"BUSINESS_INTERACTION.ID": "'MC-' || YEAR(d.OPENED_TS) || '-' || LPAD(d.DISPUTE_N::VARCHAR, 7, '0')",
         "START_DATE": "d.OPENED_TS", "END_DATE": "d.COMPLETED_TS", "DUE_DATE": "d.ANSWER_DUE::TIMESTAMP_NTZ",
         "BUSINESS_INTERACTION.STATUS": "CASE WHEN d.DECIDED_TS IS NULL THEN 'Em análise' WHEN d.COMPLETED_TS IS NULL "
                                        "THEN 'Decidido, crédito por emitir' ELSE 'Concluído' END",
         "BUSINESS_INTERACTION.DESCRIPTION": f"'Valor contestado na fatura ' || d.INVOICE_NO || ': ' || {eur('d.CONTESTED_NET')} || ' sem IVA ('"
                                             f" || {KIND_PT} || '); contestação ' || {dispute_id}",
         "BUSINESS_INTERACTION_TYPE_ID": sid("BI_TYPE", "IFF(d.WRITTEN_TS IS NOT NULL, 6, 5)")},
        label="disputed amounts (one per contested bill)"))
    activity = {"DISPUTED_AMOUNT_ID": sid("DISPUTED_AMOUNT", "d.DISPUTE_N")}
    s.append(Entity("DAA_CREATED", DISPUTES, sid("DISPUTE_ACTIVITY", f"{E12} + d.DISPUTE_N"),
                    dict(activity, ACTIVITY_DATE="d.OPENED_TS", DISPUTED_AMOUNT="ROUND(d.CONTESTED_NET, 2)", DISPUTED_AMOUNT_CURRENCY="'EUR'"),
                    label="disputes opened, with the amount contested"))
    s.append(Entity("DAA_ACCEPTED", DISPUTES, sid("DISPUTE_ACTIVITY", f"2 * {E12} + d.DISPUTE_N"),
                    dict(activity, ACTIVITY_DATE="d.DECIDED_TS", ACCEPTED_AMOUNT="ROUND(d.CREDIT_NET, 2)", ACCEPTED_AMOUNT_CURRENCY="'EUR'"),
                    where="d.OUTCOME IN ('PROCEDENTE', 'PARCIAL')", label="disputes upheld or partly upheld, with the amount credited"))
    s.append(Entity("DAA_REJECTED", DISPUTES, sid("DISPUTE_ACTIVITY", f"3 * {E12} + d.DISPUTE_N"),
                    dict(activity, ACTIVITY_DATE="d.DECIDED_TS",
                         REASON=f"{REJECTION} || IFF(d.GOODWILL, '; atribuída bonificação comercial de ' || {eur('d.CREDIT_NET')}, '')"),
                    where="d.OUTCOME = 'IMPROCEDENTE'", label="disputes rejected, with the reason"))
    s.append(Entity("DAA_COMPLETED", DISPUTES, sid("DISPUTE_ACTIVITY", f"4 * {E12} + d.DISPUTE_N"),
                    dict(activity, ACTIVITY_DATE="d.COMPLETED_TS"),
                    where="d.COMPLETED_TS IS NOT NULL", label="disputes completed: credit on a bill or credit note, or rejection sent"))

    # --- what the partner contracts price ---------------------------------------------------------------
    agreement = sid("PARTNER_AGREEMENT", "i.ORG_N")
    s.append(Entity(
        "PARTY_REVENUE_SHARING_AGREEMENT_ITEM", AGR_ITEMS, sid("ACC_ROLE", f"2 * {E12} + i.ORG_N * 100 + i.K"),
        {"PARTY_REVENUE_SHARING_AGREEMENT_ID": agreement, "AGREEMENT_ID": agreement, "BUSINESS_INTERACTION_ID": agreement,
         "ROOT_ENTITY.ID": "i.DOC || '/' || i.K", "ROOT_ENTITY.NAME": ITEM_NAME, "ROOT_ENTITY.DESCRIPTION": ITEM_DESCR},
        label="partner agreement items: roaming and termination rates, commission plans"))

    # --- revenue assurance catalogue ----------------------------------------------------------------------
    controls = vals(CONTROL_COLS, CONTROLS)
    parameter = {"CATEGORY": "v.CATEGORY", "VALID_FOR_START_DATE_TIME": "'<% start_date %>'::TIMESTAMP_NTZ"}
    s.append(Entity("REVENUE_ASSURANCE_CONTROL", controls, sid("ACC_CATALOG", f"{RA_PARAMETER} + v.K"),
                    dict(parameter, NAME="v.CODE || ' ' || v.NAME", DESCRIPTION="v.CHECKS", DERIVATION_ALGORITHM="v.RULE",
                         CALCULATION_FREQUENCY="'Mensal'", PERSPECTIVE="'Registo individual'"),
                    label="revenue assurance controls RA-01 to RA-06"))
    s.append(Entity("REVENUE_ASSURANCE_KPI", vals(KPI_COLS, KPIS), sid("ACC_CATALOG", f"{RA_KPI} + v.J"),
                    dict(parameter, NAME="v.NAME", DESCRIPTION="v.DESCR", DERIVATION_ALGORITHM="v.RULE", CALCULATION_FREQUENCY="v.FREQUENCY",
                         PERSPECTIVE="IFF(v.J = 21, 'Parceiro de roaming e dia', 'Agregado')",
                         REVENUE_ASSURANCE_CONTROL_ID=f"IFF(v.K IS NULL, NULL, {sid('ACC_CATALOG', f'{RA_PARAMETER} + v.K')})"),
                    label="revenue assurance measures: findings and euros per control, the daily roaming gap"))
    s.append(Link("REVENUE_ASSURANCE_VIOLATION_SPEC", controls,
                  {"REVENUE_ASSURANCE_VIOLATION_SPEC_ID": sid("ACC_CATALOG", f"{RA_SPEC} + v.K"), "NAME": "v.CODE || ' ' || v.NAME",
                   "DESCRIPTION": "v.CHECKS", "VALID_FOR_START_DATE_TIME": "'<% start_date %>'::TIMESTAMP_NTZ"},
                  label="revenue assurance violation specifications (one per control)"))
    return s


def checks() -> str:
    """Storyline checks (V_RESULT, warn only), read from SID: a balance per issued invoice, credit balances
    only where a credit note was issued, every cost-centre account under its main account, and every
    contested bill opened once as a disputed amount and decided at most once."""
    def row(name: str, value: str, ok: str, target: str) -> str:
        return (f"SELECT 'STORY', '{name} = ' || TO_VARCHAR({value}), IFF({ok}, 'OK', 'WARN'), '{target}', "
                "CURRENT_TIMESTAMP()::TIMESTAMP_NTZ FROM v")
    code = lambda col, name: f"FLOOR({col} / 1e13) = {CODES[name]}"  # noqa: E731
    return f"""
-- Accounts and disputes (data release V5, accounts_links.py).
INSERT INTO {W}.V_RESULT
WITH credit_note AS (
  SELECT DISTINCT CUSTOMER_BILLING_ACCOUNT_ID FROM {CORE}.CUSTOMER.CUSTOMER_BILL WHERE {code("CUSTOMER_BILL_ID", "CN_BILL")}
), v AS (
  SELECT (SELECT COUNT(*) FROM {CORE}.COMMON.ACCOUNT_BALANCE WHERE {code("ACCOUNT_BALANCE_ID", "ACC_BALANCE")}) AS BALANCES,
         (SELECT COUNT(*) FROM {CORE}.ENGAGED_PARTY.ON_CYCLE_PARTY_BILL) AS INVOICES,
         (SELECT COUNT(*) FROM {CORE}.COMMON.ACCOUNT_BALANCE_TYPE_DESCRIBES d
            JOIN {CORE}.COMMON.ACCOUNT_BALANCE b ON b.ACCOUNT_BALANCE_ID = d.ACCOUNT_BALANCE_ID
            LEFT JOIN credit_note n ON n.CUSTOMER_BILLING_ACCOUNT_ID = b.CUSTOMER_BILLING_ACCOUNT_ID
          WHERE d.ACCOUNT_BALANCE_TYPE_ID = {sid("ACC_CATALOG", "2")} AND n.CUSTOMER_BILLING_ACCOUNT_ID IS NULL) AS CREDIT_NO_NOTE,
         (SELECT COUNT(*) FROM {CORE}.COMMON.ACCOUNT a
            LEFT JOIN {CORE}.COMMON.ACCOUNT_RELATIONSHIP r ON r.CUSTOMER_BILLING_ACCOUNT_ID = a.ACCOUNT_ID
          WHERE {code("a.ACCOUNT_ID", "BILLING_ACCOUNT")} AND a.NAME LIKE 'Conta Centro de Custo%'
            AND r.CUSTOMER_BILLING_ACCOUNT2_ID IS NULL) AS LOOSE_COST_CENTRES,
         (SELECT COUNT(*) FROM {CORE}.CUSTOMER.CUSTOMER_BILLING_DISPUTE) AS DISPUTES,
         (SELECT COUNT(*) FROM {CORE}.COMMON.DAA_CREATED WHERE {code("DAA_CREATED_ID", "DISPUTE_ACTIVITY")}) AS OPENED,
         (SELECT COUNT(*) FROM {CORE}.COMMON.DAA_ACCEPTED WHERE {code("DAA_ACCEPTED_ID", "DISPUTE_ACTIVITY")}) AS ACCEPTED,
         (SELECT COUNT(*) FROM {CORE}.COMMON.DAA_REJECTED WHERE {code("DAA_REJECTED_ID", "DISPUTE_ACTIVITY")}) AS REJECTED,
         (SELECT COUNT(*) FROM {CORE}.COMMON.DISPUTED_AMOUNT da JOIN {CORE}.COMMON.BUSINESS_INTERACTION bi
            ON bi.BUSINESS_INTERACTION_ID = da.DISPUTED_AMOUNT_ID WHERE bi.STATUS = 'Em análise') AS UNDER_ANALYSIS
)
{row("Account balances against issued invoices", "BALANCES || ' / ' || INVOICES", "BALANCES = INVOICES AND BALANCES > 0", "one balance per issued invoice")}
UNION ALL
{row("Balances in favour of the customer on accounts with no credit note", "CREDIT_NO_NOTE", "CREDIT_NO_NOTE = 0", "0")}
UNION ALL
{row("Cost-centre accounts not under their main account", "LOOSE_COST_CENTRES", "LOOSE_COST_CENTRES = 0", "0")}
UNION ALL
{row("Disputes opened / accepted + rejected + under analysis", "OPENED || ' / ' || (ACCEPTED + REJECTED + UNDER_ANALYSIS) || ' of ' || DISPUTES",
     "OPENED = DISPUTES AND ACCEPTED + REJECTED + UNDER_ANALYSIS = DISPUTES AND DISPUTES > 0", "every dispute, decided once or still open")};
"""
