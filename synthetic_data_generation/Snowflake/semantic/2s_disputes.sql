-- =============================================================================
-- Semantic layer: contested bills (SV_SERVICE_QUALITY)
-- One row per contested bill (CustomerBillingDispute), for the Customer use cases that rest on
-- them: bills right first time (2sa), goodwill that pays (2sb) and complaints back to plan (2sc).
--   What     SID holds what was contested, the amount and the decision only as text, in the
--            dispute's description: 'Contestado: <kind>, <amount> sem IVA. Decisão: <decision>;
--            <credit>'. The kinds are the three billing errors (a monthly fee billed twice, a
--            discount left off, a bill after the contract ended) and the correct charges customers
--            query most (roaming outside the EU, extra data packs, the first bill after a price
--            update, no credit for an outage under 24 hours).
--   How      the billing inquiry that opened it: when, its channel (in its description) and
--            whether it was made or later put in writing (its type).
--   Answer   when the inquiry was answered (Respondido), in working days (DIM_CARE_DAY). We hold
--            ourselves to 15 working days, the time a written complaint has to be answered in
--            (DL 156/2005).
--   Credit   the adjustment of the contested line or the goodwill rebate on the next bill (in the
--            description), or the credit note (its line, linked to the dispute).
--   Escalation  a written complaint (the complaints book or ANACOM) refers to the contestation's
--            billing inquiry; a contestation made in the complaints book is a complaint from the start.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_DISPUTE: one row per contested bill.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_DISPUTE (
    DISPUTE_ID             NUMBER(38,0)  NOT NULL COMMENT 'SID CustomerBillingDispute ID',
    DISPUTE_NUMBER         VARCHAR       NOT NULL COMMENT 'Dispute reference, CF-<year>-<number>',
    CUSTOMER_ID            NUMBER(38,0)  COMMENT 'Customer that holds the billing account',
    BILLING_ACCOUNT_ID     NUMBER(38,0)  NOT NULL COMMENT 'SID CustomerBillingAccount ID',
    CUSTOMER_BILL_ID       NUMBER(38,0)  COMMENT 'SID CustomerBill ID of the contested bill',
    INVOICE_NO             VARCHAR       COMMENT 'Invoice number of the contested bill, e.g. FT 2026/03256557',
    BILL_MONTH             DATE          COMMENT 'Month of service of the contested bill',
    BILL_DATE              DATE          COMMENT 'Day the contested bill was issued',
    KIND_CODE              VARCHAR       NOT NULL COMMENT 'What was contested: MENSALIDADE_DUPLICADA, DESCONTO_EM_FALTA or POS_CESSACAO (billing errors); ROAMING, PACOTES_DADOS, ATUALIZACAO_PRECO or CREDITO_AVARIA (correct charges)',
    KIND                   VARCHAR       NOT NULL COMMENT 'The same in words, e.g. Mensalidade cobrada em duplicado, Consumos de roaming fora da UE',
    IS_BILLING_ERROR_KIND  BOOLEAN       NOT NULL COMMENT 'TRUE when what was contested is a billing error (a fee billed twice, a discount left off, a bill after the contract ended); FALSE for correct charges the customer queried',
    CONTESTED_EUR          NUMBER(12,2)  NOT NULL COMMENT 'Amount contested, EUR before VAT',
    CHANNEL                VARCHAR       COMMENT 'How it was contested: Linha de apoio, App Snow, Loja, Chat, E-mail or Livro de Reclamações',
    IS_WRITTEN             BOOLEAN       NOT NULL COMMENT 'Made in writing, or put in writing later (Contestação de fatura por escrito)',
    OPENED_TS              TIMESTAMP_NTZ NOT NULL COMMENT 'When the bill was contested',
    OPENED_DATE            DATE          NOT NULL COMMENT 'Day it was contested',
    OPENED_MONTH           DATE          NOT NULL COMMENT 'Month it was contested',
    DECIDED_TS             TIMESTAMP_NTZ COMMENT 'When it was answered; NULL while under analysis',
    WORKING_DAYS_TO_DECIDE NUMBER(4,0)   COMMENT 'Working days after the day it was contested up to the day it was answered, or up to the end of the data while it is open',
    IS_DECIDED             BOOLEAN       NOT NULL COMMENT 'TRUE once answered',
    IS_DECIDED_ON_TIME     BOOLEAN       NOT NULL COMMENT 'Answered within 15 working days',
    IS_OVERDUE             BOOLEAN       NOT NULL COMMENT 'Still unanswered after 15 working days at the end of the data',
    OUTCOME                VARCHAR       NOT NULL COMMENT 'Procedente (upheld), Parcialmente procedente, Improcedente (rejected) or Em análise',
    HAS_GOODWILL           BOOLEAN       NOT NULL COMMENT 'Rejected, with a goodwill credit (bonificação comercial)',
    CREDIT_EUR             NUMBER(12,2)  NOT NULL COMMENT 'Credit given, EUR before VAT: an adjustment of the contested line, a goodwill rebate or a credit note; 0 without one',
    CREDIT_VIA             VARCHAR       COMMENT 'Where the credit went: Fatura seguinte, Nota de crédito or A emitir (not yet issued at the end of the data); NULL without a credit',
    COMPLAINT_ID           NUMBER(38,0)  COMMENT 'Written complaint about the contestation (FCT_COMPLAINT), if any',
    COMPLAINT_FILED_TS     TIMESTAMP_NTZ COMMENT 'When that complaint was filed',
    IS_ESCALATED           BOOLEAN       NOT NULL COMMENT 'Taken to the complaints book or ANACOM after being contested another way',
    CONSTRAINT PK_FCT_DISPUTE PRIMARY KEY (DISPUTE_ID) RELY
) COMMENT = 'Contested bills (CustomerBillingDispute): what was contested and how, the answer and when, the credit, and whether it became a written complaint'
AS
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), d AS (
    SELECT d.CUSTOMER_BILLING_DISPUTE_ID AS DISPUTE_ID, d.ID AS DISPUTE_NUMBER, d.CUSTOMER_BILLING_ACCOUNT_ID AS BILLING_ACCOUNT_ID,
           REGEXP_SUBSTR(d.NAME, '^Contestação da fatura (.+)$', 1, 1, 'e', 1) AS INVOICE_NO,
           REGEXP_SUBSTR(d.DESCRIPTION, '^Contestado: (.+), [0-9]+,[0-9]{2} € sem IVA', 1, 1, 'e', 1) AS KIND_PT,
           TO_NUMBER(REPLACE(REGEXP_SUBSTR(d.DESCRIPTION, ', ([0-9]+,[0-9]{2}) € sem IVA', 1, 1, 'e', 1), ',', '.'), 12, 2) AS CONTESTED,
           REGEXP_SUBSTR(d.DESCRIPTION, 'Decisão: ([^;]+)', 1, 1, 'e', 1) AS DECISION_PT,
           TO_NUMBER(REPLACE(REGEXP_SUBSTR(d.DESCRIPTION, '; crédito de ([0-9]+,[0-9]{2}) €', 1, 1, 'e', 1), ',', '.'), 12, 2) AS CREDIT_IN_TEXT,
           CASE WHEN d.DESCRIPTION LIKE '%; nota de crédito %' THEN 'Nota de crédito'
                WHEN d.DESCRIPTION LIKE '%; crédito de % a emitir' THEN 'A emitir'
                WHEN d.DESCRIPTION LIKE '%; crédito de % na fatura %' THEN 'Fatura seguinte' END AS CREDIT_VIA
    FROM SID_ANALYTICS.CUSTOMER.CUSTOMER_BILLING_DISPUTE d
), q AS (
    -- The billing inquiry that opened it; its description reads
    -- 'Contestação da fatura <invoice>: <kind> (<channel>); <decision>'.
    SELECT q.CUSTOMER_BILLING_DISPUTE_ID AS DISPUTE_ID, q.CUSTOMER_BILLING_INQUIRY_ID AS INQUIRY_ID, b.START_DATE AS OPENED_TS,
           IFF(b.STATUS = 'Respondido', b.END_DATE, NULL) AS DECIDED_TS, t.NAME = 'Contestação de fatura por escrito' AS IS_WRITTEN,
           REGEXP_SUBSTR(b.DESCRIPTION, ' \\(([^)]+)\\); ', 1, 1, 'e', 1) AS CHANNEL
    FROM SID_CORE.CUSTOMER.CUSTOMER_BILLING_INQUIRY q
    JOIN SID_CORE.COMMON.BUSINESS_INTERACTION b ON b.BUSINESS_INTERACTION_ID = q.CUSTOMER_BILLING_INQUIRY_ID
    JOIN SID_CORE.COMMON.BUSINESS_INTERACTION_TYPE t ON t.BUSINESS_INTERACTION_TYPE_ID = b.BUSINESS_INTERACTION_TYPE_ID
    WHERE q.CUSTOMER_BILLING_DISPUTE_ID IS NOT NULL
), bill AS (
    SELECT CUSTOMER_DISPUTED_AMOUNT_ID AS DISPUTE_ID, MIN(CUSTOMER_BILL_ID) AS CUSTOMER_BILL_ID
    FROM SID_CORE.CUSTOMER.CUSTOMER_BILL_DISPUTED_BY
    GROUP BY 1
), bm AS (
    SELECT CUSTOMER_BILL_ID, MIN(BILL_MONTH) AS BILL_MONTH, MIN(BILL_DATE) AS BILL_DATE
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE
    WHERE CUSTOMER_BILL_ID IN (SELECT CUSTOMER_BILL_ID FROM bill)
    GROUP BY 1
), cn AS (
    -- a credit note's credit is its line's amount, which is negative
    SELECT l.CUSTOMER_BILLING_DISPUTE_ID AS DISPUTE_ID, -SUM(r.QUANTITY) AS CREDIT
    FROM SID_CORE.CUSTOMER.APPLIED_CUSTOMER_BILL_ADJUSTMENT_CUSTOMER_BILLING_DISPUTE l
    JOIN SID_CORE.COMMON.APPLIED_CUSTOMER_BILLING_RATE r ON r.APPLIED_CUSTOMER_BILLING_RATE_ID = l.APPLIED_CUSTOMER_BILL_ADJUSTMENT_ID
    GROUP BY 1
), cp AS (
    -- the written complaint that refers to the contestation's billing inquiry
    SELECT r.RELATED_BUSINESS_INTERACTION_ID AS INQUIRY_ID, MIN(c.COMPLAINT_ID) AS COMPLAINT_ID, MIN(c.FILED_TS) AS FILED_TS
    FROM SID_CORE.COMMON.BUSINESS_INTERACTION_REFERENCES r
    JOIN SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT c ON c.COMPLAINT_ID = r.BUSINESS_INTERACTION_ID
    WHERE FLOOR(r.RELATED_BUSINESS_INTERACTION_ID / 1e13) = 418
    GROUP BY 1
), wd AS (
    SELECT DAY, SUM(IS_WORKING_DAY::INT) OVER (ORDER BY DAY) AS N FROM SID_ANALYTICS.SEMANTIC.DIM_CARE_DAY
), k AS (
    SELECT d.*, q.INQUIRY_ID, q.OPENED_TS, q.DECIDED_TS, q.IS_WRITTEN, q.CHANNEL,
           CASE d.KIND_PT WHEN 'mensalidade cobrada em duplicado' THEN 'MENSALIDADE_DUPLICADA'
                          WHEN 'desconto não aplicado' THEN 'DESCONTO_EM_FALTA'
                          WHEN 'fatura emitida após a cessação do contrato' THEN 'POS_CESSACAO'
                          WHEN 'consumos de roaming fora da UE' THEN 'ROAMING'
                          WHEN 'pacotes de dados adicionais' THEN 'PACOTES_DADOS'
                          WHEN 'atualização de preço' THEN 'ATUALIZACAO_PRECO'
                          WHEN 'falta de crédito por indisponibilidade do serviço' THEN 'CREDITO_AVARIA' END AS KIND_CODE,
           CASE WHEN d.DECISION_PT = 'em análise' THEN 'Em análise'
                WHEN d.DECISION_PT = 'procedente' THEN 'Procedente'
                WHEN d.DECISION_PT = 'parcialmente procedente' THEN 'Parcialmente procedente'
                WHEN d.DECISION_PT LIKE 'improcedente%' THEN 'Improcedente' END AS OUTCOME
    FROM d
    JOIN q ON q.DISPUTE_ID = d.DISPUTE_ID
)
SELECT k.DISPUTE_ID, k.DISPUTE_NUMBER, cu.CUSTOMER_ID, k.BILLING_ACCOUNT_ID, b.CUSTOMER_BILL_ID, k.INVOICE_NO, bm.BILL_MONTH, bm.BILL_DATE,
       k.KIND_CODE, UPPER(LEFT(k.KIND_PT, 1)) || SUBSTR(k.KIND_PT, 2), k.KIND_CODE IN ('MENSALIDADE_DUPLICADA', 'DESCONTO_EM_FALTA', 'POS_CESSACAO'),
       k.CONTESTED, k.CHANNEL, k.IS_WRITTEN, k.OPENED_TS, k.OPENED_TS::DATE, DATE_TRUNC(month, k.OPENED_TS)::DATE, k.DECIDED_TS,
       COALESCE(w1.N, we.N) - w0.N, k.DECIDED_TS IS NOT NULL,
       k.DECIDED_TS IS NOT NULL AND w1.N - w0.N <= 15,
       k.DECIDED_TS IS NULL AND we.N - w0.N > 15,
       k.OUTCOME, k.DECISION_PT = 'improcedente, com bonificação comercial',
       COALESCE(k.CREDIT_IN_TEXT, cn.CREDIT, 0), k.CREDIT_VIA,
       cp.COMPLAINT_ID, cp.FILED_TS, cp.COMPLAINT_ID IS NOT NULL AND COALESCE(k.CHANNEL, '') <> 'Livro de Reclamações'
FROM k
CROSS JOIN cal
LEFT JOIN SID_CORE.CUSTOMER.CUSTOMER_POSSESES cu ON cu.CUSTOMER_BILLING_ACCOUNT_ID = k.BILLING_ACCOUNT_ID
LEFT JOIN bill b ON b.DISPUTE_ID = k.DISPUTE_ID
LEFT JOIN bm ON bm.CUSTOMER_BILL_ID = b.CUSTOMER_BILL_ID
LEFT JOIN cn ON cn.DISPUTE_ID = k.DISPUTE_ID
LEFT JOIN cp ON cp.INQUIRY_ID = k.INQUIRY_ID
LEFT JOIN wd w0 ON w0.DAY = k.OPENED_TS::DATE
LEFT JOIN wd w1 ON w1.DAY = k.DECIDED_TS::DATE
LEFT JOIN wd we ON we.DAY = cal.DATA_END
ORDER BY k.OPENED_TS;
