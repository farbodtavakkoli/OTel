-- =============================================================================
-- SnowTelco semantic layer: contracts, revenue per customer, collections, campaigns, loyalty and partners.
-- Contracts (Agreement): the sign-up contracts with their 24-month commitment and the business
-- service contracts, and the contracts in commitment at each month end; billed revenue and top-ups
-- per customer and month with the customer's churn, for revenue per account and lifetime value;
-- every issued bill with its payment, dunning case, suspension and write-off, and those steps by
-- date; marketing campaign contacts and their responses; the Snow Pontos loyalty programme by
-- member and month, and its points movements; and the partners, with the dealers' commissions and
-- clawbacks and the monthly settlements (roaming, interconnection, dealer statements, the
-- contact-centre supplier and the field contractors) with their lines.
--
-- A validFor end is exclusive: a contract is in commitment up to the day before its commitment
-- end. Amounts are EUR; revenue excludes VAT, bills and payments include it. Month keys are NULL
-- outside the reporting calendar (DIM_MONTH starts in October 2024).
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_CONTRACT: one row per contract. A sign-up contract (Contrato de adesão) commits one
-- subscription for 24 months, and each renewal of that commitment for another 24 months is a
-- contract of its own (Refidelização, accepted from a retention offer, or Renovação do contrato, a
-- large company's or public body's renewal by contract; Renovação do período de fidelização is a
-- plan renewed before the data); a service contract (Contrato de prestação de serviços) covers a
-- business customer's lines for 12, 24 or 36 months. The term is in the contract's text. An early
-- termination (Rescindido) keeps its termination day as its end, so the commitment end is the
-- start plus the term.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CONTRACT (
    CONTRACT_ID          NUMBER(38,0)  NOT NULL COMMENT 'SID Agreement ID',
    CONTRACT_NUMBER      VARCHAR       NOT NULL COMMENT 'Contract number: CT-2025-25477150000 (sign-up), CT-2026-25477150000-R1 (its first renewal) or CTE-2025-055630 (service contract)',
    CONTRACT_KIND        VARCHAR       NOT NULL COMMENT 'Contrato de adesão (a sign-up with its commitment), Refidelização (a renewal accepted from a retention offer), Renovação do contrato (a large company''s or public body''s renewal by contract), Renovação do período de fidelização (a plan renewed before the data) or Contrato de prestação de serviços (a business service contract)',
    IS_PUBLIC_CONTRACT   BOOLEAN       NOT NULL COMMENT 'TRUE for a service contract SID labels a public contract (contrato público)',
    CUSTOMER_ID          NUMBER(38,0)  NOT NULL COMMENT 'Customer who holds the contract (Titular do contrato)',
    SUBSCRIPTION_ID      NUMBER(38,0)  COMMENT 'Subscription (ProductOfferingInstance) a sign-up contract or a renewal commits; NULL for service contracts',
    OFFERING_ID          NUMBER(38,0)  COMMENT 'Offering of that subscription',
    STATUS               VARCHAR       NOT NULL COMMENT 'At the end of the data: Em vigor (in force), Fidelização terminada (commitment ended), Rescindido (ended early) or Terminado (service contract ended)',
    SIGNED_DATE          DATE          NOT NULL COMMENT 'Day the contract started',
    SIGNED_MONTH         DATE          COMMENT 'Month it started; NULL before the reporting calendar starts',
    COMMITMENT_MONTHS    NUMBER(3,0)   NOT NULL COMMENT 'Commitment (fidelização) or term in months: 24 for sign-ups and renewals; 12, 24 or 36 for service contracts',
    COMMITMENT_END_DATE  DATE          NOT NULL COMMENT 'First day out of commitment: the start plus the term',
    COMMITMENT_END_MONTH DATE          NOT NULL COMMENT 'Month the commitment ends; may lie after the end of the data',
    ENDED_EARLY_DATE     DATE          COMMENT 'Day an early-terminated contract (Rescindido) ended',
    LINES                NUMBER(6,0)   COMMENT 'Lines a service contract covers',
    MONTHLY_FEE_EUR      NUMBER(12,2)  COMMENT 'Monthly fee of a service contract, excluding VAT',
    IS_IN_FORCE          BOOLEAN       NOT NULL COMMENT 'TRUE when the contract was in force (in commitment) at the end of the data',
    CONSTRAINT PK_FCT_CONTRACT PRIMARY KEY (CONTRACT_ID) RELY
) COMMENT = 'Contracts (Agreement): sign-up contracts with their commitment, and business service contracts with their term, lines and monthly fee'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), holder AS (
    SELECT ai.AGREEMENT_ID, MIN(c.CUSTOMER_ID) AS CUSTOMER_ID
    FROM SID_CORE.COMMON.AGREEMENT_INVOLVES ai
    JOIN SID_CORE.ENGAGED_PARTY.AGREEMENT_ROLE ar ON ar.AGREEMENT_ROLE_ID = ai.AGREEMENT_ROLE_ID AND ar.NAME = 'Titular do contrato'
    JOIN SID_CORE.ENGAGED_PARTY.PARTY_ROLE pr ON pr.PARTY_ROLE_ID = ar.AGREEMENT_ROLE_ID
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.PARTY_ID = pr.PARTY_ID
    GROUP BY 1
), sub AS (
    SELECT it.AGREEMENT_ID, MIN(poc.PRODUCT_OFFERING_INSTANCE_ID) AS SUBSCRIPTION_ID
    FROM SID_CORE.COMMON.AGREEMENT_ITEM it
    JOIN SID_CORE.CUSTOMER.PRODUCT_OFFERING_INSTANCE_CONTAINS poc ON poc.PRODUCT_ID = it.PRODUCT_ID
    GROUP BY 1
), a AS (
    SELECT AGREEMENT_ID, DOCUMENT_NUMBER, TYPE, STATUS, STATEMENT_OF_INTENT,
           VALID_FOR_START_DATE_TIME::DATE AS SIGNED_DATE, VALID_FOR_END_DATE_TIME::DATE AS END_DATE,
           TRY_TO_NUMBER(REGEXP_SUBSTR(STATEMENT_OF_INTENT, '(de|por) (\\d+) meses', 1, 1, 'e', 2)) AS MONTHS
    FROM SID_CORE.COMMON.AGREEMENT
    WHERE FLOOR(AGREEMENT_ID / 1e13) IN (205, 477)
)
SELECT a.AGREEMENT_ID, a.DOCUMENT_NUMBER, REPLACE(a.TYPE, ' (contrato público)'), a.TYPE LIKE '%(contrato público)',
       h.CUSTOMER_ID, s.SUBSCRIPTION_ID, poi.PRODUCT_OFFERING_SPECIFICATION_ID, a.STATUS,
       a.SIGNED_DATE, IFF(DATE_TRUNC(month, a.SIGNED_DATE) >= cal.FIRST_MONTH, DATE_TRUNC(month, a.SIGNED_DATE), NULL),
       a.MONTHS, DATEADD(month, a.MONTHS, a.SIGNED_DATE), DATE_TRUNC(month, DATEADD(month, a.MONTHS, a.SIGNED_DATE)),
       IFF(a.STATUS = 'Rescindido', a.END_DATE, NULL),
       TRY_TO_NUMBER(REGEXP_SUBSTR(a.STATEMENT_OF_INTENT, '- (\\d+) linhas', 1, 1, 'e', 1)),
       TRY_TO_NUMBER(REPLACE(REGEXP_SUBSTR(a.STATEMENT_OF_INTENT, '([0-9]+,[0-9]{2}) € por mês', 1, 1, 'e', 1), ',', '.'), 12, 2),
       a.STATUS = 'Em vigor'
FROM a
CROSS JOIN cal
JOIN holder h ON h.AGREEMENT_ID = a.AGREEMENT_ID
LEFT JOIN sub s ON s.AGREEMENT_ID = a.AGREEMENT_ID
LEFT JOIN SID_CORE.CUSTOMER.PRODUCT_OFFERING_INSTANCE poi ON poi.PRODUCT_OFFERING_INSTANCE_ID = s.SUBSCRIPTION_ID;

-- -----------------------------------------------------------------------------
-- FCT_CONTRACT_MONTH: contracts in commitment, month by month: one row per contract and month in
-- which it was in commitment on at least one day, as FCT_CUSTOMER_MONTH holds customers. A
-- contract leaves commitment at its commitment end or when it ends early.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CONTRACT_MONTH (
    MONTH_START              DATE          NOT NULL,
    CONTRACT_ID              NUMBER(38,0)  NOT NULL,
    CUSTOMER_ID              NUMBER(38,0)  NOT NULL,
    OFFERING_ID              NUMBER(38,0)  COMMENT 'Offering of a sign-up contract''s subscription',
    CONTRACT_KIND            VARCHAR       NOT NULL COMMENT 'Contrato de adesão, Refidelização, Renovação do contrato, Renovação do período de fidelização or Contrato de prestação de serviços',
    IS_PUBLIC_CONTRACT       BOOLEAN       NOT NULL,
    COMMITMENT_MONTHS        NUMBER(3,0)   NOT NULL,
    IS_IN_COMMITMENT_AT_START BOOLEAN      NOT NULL COMMENT 'In commitment on the last day of the previous month',
    IS_IN_COMMITMENT_AT_END  BOOLEAN       NOT NULL COMMENT 'In commitment on the snapshot date (DIM_MONTH.SNAPSHOT_DATE)',
    IS_SIGNED                BOOLEAN       NOT NULL COMMENT 'Signed during the month',
    IS_COMMITMENT_ENDED      BOOLEAN       NOT NULL COMMENT 'Reached the end of its commitment during the month',
    IS_ENDED_EARLY           BOOLEAN       NOT NULL COMMENT 'Ended early (Rescindido) during the month',
    COMMITMENT_END_DATE      DATE          NOT NULL,
    COMMITMENT_END_MONTH     DATE          NOT NULL COMMENT 'Month the commitment ends; may lie after the end of the data',
    MONTHS_TO_COMMITMENT_END NUMBER(9,2)   COMMENT 'Months from the snapshot date to the commitment end, for contracts in commitment at the month end',
    RENEWAL_BAND             VARCHAR       COMMENT 'Commitment left at the month end: Até 3 meses, 3 a 6 meses, 6 a 12 meses or Mais de 12 meses',
    CONSTRAINT PK_FCT_CONTRACT_MONTH PRIMARY KEY (CONTRACT_ID, MONTH_START) RELY
) COMMENT = 'Contracts in commitment by month: at start and end, signed, commitments ended, early terminations, and the commitment left at the month end'
AS
WITH c AS (
    SELECT c.*, COALESCE(c.ENDED_EARLY_DATE, c.COMMITMENT_END_DATE) AS STOP_DATE FROM SID_ANALYTICS.SEMANTIC.FCT_CONTRACT c
)
SELECT m.MONTH_START, c.CONTRACT_ID, c.CUSTOMER_ID, c.OFFERING_ID, c.CONTRACT_KIND, c.IS_PUBLIC_CONTRACT, c.COMMITMENT_MONTHS,
       c.SIGNED_DATE < m.MONTH_START,
       c.STOP_DATE > m.SNAPSHOT_DATE,
       c.SIGNED_DATE >= m.MONTH_START,
       c.ENDED_EARLY_DATE IS NULL AND c.COMMITMENT_END_DATE <= m.SNAPSHOT_DATE,
       c.ENDED_EARLY_DATE IS NOT NULL AND c.ENDED_EARLY_DATE <= m.SNAPSHOT_DATE,
       c.COMMITMENT_END_DATE, c.COMMITMENT_END_MONTH,
       IFF(c.STOP_DATE > m.SNAPSHOT_DATE, MONTHS_BETWEEN(c.COMMITMENT_END_DATE, m.SNAPSHOT_DATE), NULL),
       CASE WHEN c.STOP_DATE <= m.SNAPSHOT_DATE THEN NULL
            WHEN MONTHS_BETWEEN(c.COMMITMENT_END_DATE, m.SNAPSHOT_DATE) <= 3 THEN 'Até 3 meses'
            WHEN MONTHS_BETWEEN(c.COMMITMENT_END_DATE, m.SNAPSHOT_DATE) <= 6 THEN '3 a 6 meses'
            WHEN MONTHS_BETWEEN(c.COMMITMENT_END_DATE, m.SNAPSHOT_DATE) <= 12 THEN '6 a 12 meses'
            ELSE 'Mais de 12 meses' END
FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH m
JOIN c ON c.SIGNED_DATE <= m.SNAPSHOT_DATE AND c.STOP_DATE >= m.MONTH_START
ORDER BY m.MONTH_START;

-- -----------------------------------------------------------------------------
-- FCT_CUSTOMER_REVENUE_MONTH: billed revenue and top-ups per customer and month, excluding VAT,
-- next to the customer's base and churn flags (FCT_CUSTOMER_MONTH). Billed revenue counts as in
-- SV_REVENUE: in the month of service billed, a credit note in the month it was issued. Revenue
-- in a month the customer was not active (a credit note after leaving) keeps its row, with every
-- flag FALSE, so the totals equal the bill lines' and the top-ups'.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_REVENUE_MONTH (
    MONTH_START        DATE          NOT NULL,
    CUSTOMER_ID        NUMBER(38,0)  NOT NULL,
    BILLED_NET_EUR     NUMBER(38,12) NOT NULL COMMENT 'Billed revenue of the month, excluding VAT',
    TOPUP_NET_EUR      NUMBER(38,6)  NOT NULL COMMENT 'Prepaid top-ups of the month, excluding VAT',
    IS_ACTIVE_AT_START BOOLEAN       NOT NULL COMMENT 'A customer on the last day of the previous month',
    IS_ACTIVE_AT_END   BOOLEAN       NOT NULL COMMENT 'A customer on the snapshot date',
    IS_CHURNED         BOOLEAN       NOT NULL COMMENT 'Stopped being a customer during the month',
    TENURE_BAND        VARCHAR       COMMENT '< 1 ano, 1-2 anos, 2-5 anos, 5-10 anos or 10+ anos on the snapshot date',
    CONSTRAINT PK_FCT_CUSTOMER_REVENUE_MONTH PRIMARY KEY (CUSTOMER_ID, MONTH_START) RELY
) COMMENT = 'Revenue per customer and month (billed and prepaid, excluding VAT) with the customer''s base and churn: for revenue per account and lifetime value'
AS
WITH b AS (
    SELECT CUSTOMER_ID, BILL_MONTH AS MONTH_START, SUM(IFF(IS_VAT, 0, AMOUNT_EUR)) AS BILLED
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE WHERE CUSTOMER_ID IS NOT NULL GROUP BY 1, 2
), t AS (
    SELECT CUSTOMER_ID, TOPUP_MONTH AS MONTH_START, SUM(AMOUNT_NET_EUR) AS TOPUPS
    FROM SID_ANALYTICS.SEMANTIC.FCT_TOPUP WHERE CUSTOMER_ID IS NOT NULL GROUP BY 1, 2
), r AS (
    SELECT COALESCE(b.CUSTOMER_ID, t.CUSTOMER_ID) AS CUSTOMER_ID, COALESCE(b.MONTH_START, t.MONTH_START) AS MONTH_START,
           COALESCE(b.BILLED, 0) AS BILLED, COALESCE(t.TOPUPS, 0) AS TOPUPS
    FROM b FULL OUTER JOIN t ON t.CUSTOMER_ID = b.CUSTOMER_ID AND t.MONTH_START = b.MONTH_START
)
SELECT COALESCE(cm.MONTH_START, r.MONTH_START), COALESCE(cm.CUSTOMER_ID, r.CUSTOMER_ID), COALESCE(r.BILLED, 0), COALESCE(r.TOPUPS, 0),
       COALESCE(cm.IS_ACTIVE_AT_START, FALSE), COALESCE(cm.IS_ACTIVE_AT_END, FALSE), COALESCE(cm.IS_CHURNED, FALSE), cm.TENURE_BAND
FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH cm
FULL OUTER JOIN r ON r.CUSTOMER_ID = cm.CUSTOMER_ID AND r.MONTH_START = cm.MONTH_START
ORDER BY 1;

-- -----------------------------------------------------------------------------
-- FCT_BILL_COLLECTION: one row per issued bill (OnCyclePartyBill) with how it was collected: the
-- payment that settled it (CustomerPaymentItem), a direct debit's second presentation (from the
-- payment's text), and its dunning case (DunningCase, opened 10 days after the due date, 15 for
-- business customers) with the suspension and write-off rules applied (DunningCaseRule
-- DR-SUSPENSAO, DR-ABATE). A direct debit is on time when it was collected at its first
-- presentation (it settles on the next banking day when the due date is a weekend or holiday);
-- any other payment when it was made by the due date. The credit rating is the customer's
-- PartyCreditProfile valid on the due date.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION (
    BILL_ID                   NUMBER(38,0)  NOT NULL COMMENT 'SID CustomerBill ID',
    BILL_NUMBER               VARCHAR       NOT NULL COMMENT 'Invoice number, e.g. FT 2025/06402906',
    CUSTOMER_ID               NUMBER(38,0)  NOT NULL,
    BILL_DATE                 DATE          NOT NULL COMMENT 'Day the bill was issued',
    DUE_DATE                  DATE          NOT NULL COMMENT 'Payment due date',
    DUE_MONTH                 DATE          COMMENT 'Month the bill fell due; NULL outside the reporting calendar',
    AMOUNT_EUR                NUMBER(18,2)  NOT NULL COMMENT 'Amount due, VAT included',
    PAYMENT_METHOD            VARCHAR       NOT NULL COMMENT 'Débito Direto SEPA, Referência Multibanco, MB WAY, Cartão bancário or Transferência bancária: the method that paid, or the customer''s method for a bill not paid',
    PAID_DATE                 DATE          COMMENT 'Day the bill was paid; NULL while unpaid',
    DAYS_LATE                 NUMBER(6,0)   COMMENT 'Days from the due date to the payment (0 or less when paid by the due date)',
    IS_DD_SECOND_PRESENTATION BOOLEAN       NOT NULL COMMENT 'A direct debit that failed at its first presentation and was paid at the second',
    IS_PAID_ON_TIME           BOOLEAN       NOT NULL COMMENT 'Paid by the due date; for direct debit, collected at the first presentation',
    OUTCOME                   VARCHAR       NOT NULL COMMENT 'At the end of the data: Paga no prazo (paid on time), Paga com atraso (paid late), Em dívida (overdue, unpaid), Por vencer (not yet due) or Abatida (written off)',
    HAS_DUNNING_CASE          BOOLEAN       NOT NULL COMMENT 'A dunning case was opened for the bill',
    DUNNING_OPENED_DATE       DATE          COMMENT 'Day the dunning case opened',
    DUNNING_SCENARIO          VARCHAR       COMMENT 'Dunning scenario: Particulares (pre-notice at 10 days, suspension at 50 days) or Empresas (account manager, suspension at 90 days); still unpaid after 30 days of suspension, the contract ends and the debt is written off',
    SUSPENDED_DATE            DATE          COMMENT 'Day service was suspended for the bill',
    WRITTEN_OFF_DATE          DATE          COMMENT 'Day the bill was written off',
    WRITE_OFF_EUR             NUMBER(18,2)  COMMENT 'Amount written off',
    CREDIT_SCORE              NUMBER(4,0)   COMMENT 'Credit score valid on the due date (150 to 999)',
    CREDIT_RATING             NUMBER(1,0)   COMMENT 'Credit risk rating valid on the due date: 1 (score 800 or more, lowest risk) to 5 (under 500, highest)',
    CONSTRAINT PK_FCT_BILL_COLLECTION PRIMARY KEY (BILL_ID) RELY
) COMMENT = 'Issued bills and how they were collected: payment and method, on time or late, dunning, suspension, write-off and the credit rating on the due date'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH, MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), method AS (
    SELECT pm.PAYMENT_METHOD_ID, s.ID AS METHOD_CODE, s.NAME AS METHOD
    FROM SID_ANALYTICS.ENGAGED_PARTY.PAYMENT_METHOD pm
    JOIN SID_ANALYTICS.COMMON.PAYMENT_METHOD_SPECIFICATION s ON s.PAYMENT_METHOD_SPECIFICATION_ID = pm.PAYMENT_METHOD_SPECIFICATION_ID
), pay AS (
    SELECT pi.CUSTOMER_BILL_ID, MIN(cp.DATE)::DATE AS PAID_DATE, MIN(m.METHOD) AS METHOD,
           BOOLOR_AGG(cp.DESCRIPTION LIKE '%2.ª apresentação%') AS IS_RETRY
    FROM SID_CORE.COMMON.CUSTOMER_PAYMENT_ITEM pi
    JOIN SID_ANALYTICS.ENGAGED_PARTY.CUSTOMER_PAYMENT cp ON cp.CUSTOMER_PAYMENT_ID = pi.CUSTOMER_PAYMENT_ID
    JOIN method m ON m.PAYMENT_METHOD_ID = cp.PAYMENT_METHOD_ID
    GROUP BY 1
), bill_method AS (
    -- a postpaid customer's one bill-payment method (top-up balance and points are not)
    SELECT pm.PARTY_ROLE_ID AS CUSTOMER_ID, MIN(m.METHOD) AS METHOD
    FROM SID_ANALYTICS.ENGAGED_PARTY.PAYMENT_METHOD pm JOIN method m ON m.PAYMENT_METHOD_ID = pm.PAYMENT_METHOD_ID
    WHERE m.METHOD_CODE NOT IN ('PM-PONTOS', 'PM-SALDO')
    GROUP BY 1
), dunning AS (
    SELECT rl.CUSTOMER_BILL_ID, MIN(dc.STARTING_DATE)::DATE AS OPENED_DATE, MIN(ds.NAME) AS SCENARIO,
           MIN(IFF(dr.ID = 'DR-SUSPENSAO', rl.OUTBREAK_DATE, NULL))::DATE AS SUSPENDED_DATE,
           MIN(IFF(dr.ID = 'DR-ABATE', rl.OUTBREAK_DATE, NULL))::DATE AS WRITTEN_OFF_DATE,
           SUM(wo.AMOUNT) AS WRITE_OFF_EUR
    FROM SID_ANALYTICS.CUSTOMER.DUNNING_CASE_RULE rl
    JOIN SID_ANALYTICS.MARKET_SALES.DUNNING_RULE dr ON dr.DUNNING_RULE_ID = rl.DUNNING_RULE_ID
    JOIN SID_ANALYTICS.CUSTOMER.DUNNING_CASE dc ON dc.DUNNING_CASE_ID = rl.DUNNING_CASE_ID
    JOIN SID_ANALYTICS.ENGAGED_PARTY.DUNNING_SCENARIO ds ON ds.DUNNING_SCENARIO_ID = dc.DUNNING_SCENARIO_ID
    LEFT JOIN SID_ANALYTICS.CUSTOMER.DUNNING_WRITE_OFF wo ON wo.DUNNING_WRITE_OFF_ID = rl.WRITE_OFF_ID
    GROUP BY 1
), b AS (
    SELECT ob.CUSTOMER_BILL_ID, ob.BILL_NO, cpos.CUSTOMER_ID, bc.BILLING_DATE::DATE AS BILL_DATE, bc.PAYMENT_DUE_DATE::DATE AS DUE_DATE,
           ob.AMOUNT, COALESCE(p.METHOD, k.METHOD) AS METHOD, p.PAID_DATE, COALESCE(p.IS_RETRY, FALSE) AS IS_RETRY
    FROM SID_ANALYTICS.ENGAGED_PARTY.ON_CYCLE_PARTY_BILL ob
    JOIN SID_CORE.CUSTOMER.CUSTOMER_BILL cb ON cb.CUSTOMER_BILL_ID = ob.CUSTOMER_BILL_ID
    JOIN SID_CORE.ENGAGED_PARTY.PARTY_BILLING_CYCLE bc ON bc.PARTY_BILLING_CYCLE_ID = ob.PARTY_BILLING_CYCLE_ID
    JOIN SID_CORE.CUSTOMER.CUSTOMER_POSSESES cpos ON cpos.CUSTOMER_BILLING_ACCOUNT_ID = cb.CUSTOMER_BILLING_ACCOUNT_ID
    LEFT JOIN pay p ON p.CUSTOMER_BILL_ID = ob.CUSTOMER_BILL_ID
    LEFT JOIN bill_method k ON k.CUSTOMER_ID = cpos.CUSTOMER_ID
), x AS (
    SELECT b.*, d.OPENED_DATE, d.SCENARIO, d.SUSPENDED_DATE, d.WRITTEN_OFF_DATE, d.WRITE_OFF_EUR,
           b.PAID_DATE IS NOT NULL AND IFF(b.METHOD = 'Débito Direto SEPA', NOT b.IS_RETRY, b.PAID_DATE <= b.DUE_DATE) AS ON_TIME
    FROM b LEFT JOIN dunning d ON d.CUSTOMER_BILL_ID = b.CUSTOMER_BILL_ID
)
SELECT x.CUSTOMER_BILL_ID, x.BILL_NO, x.CUSTOMER_ID, x.BILL_DATE, x.DUE_DATE,
       IFF(DATE_TRUNC(month, x.DUE_DATE) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, x.DUE_DATE), NULL),
       x.AMOUNT, x.METHOD, x.PAID_DATE, DATEDIFF(day, x.DUE_DATE, x.PAID_DATE), x.IS_RETRY, x.ON_TIME,
       CASE WHEN x.WRITTEN_OFF_DATE IS NOT NULL THEN 'Abatida'
            WHEN x.ON_TIME THEN 'Paga no prazo'
            WHEN x.PAID_DATE IS NOT NULL THEN 'Paga com atraso'
            WHEN x.DUE_DATE < cal.DATA_END THEN 'Em dívida'
            ELSE 'Por vencer' END,
       x.OPENED_DATE IS NOT NULL, x.OPENED_DATE, SPLIT_PART(x.SCENARIO, ' - ', 1), x.SUSPENDED_DATE, x.WRITTEN_OFF_DATE, x.WRITE_OFF_EUR,
       cp.CREDIT_SCORE, cp.CREDIT_RISK_RATING
FROM x
CROSS JOIN cal
LEFT JOIN SID_ANALYTICS.ENGAGED_PARTY.PARTY_CREDIT_PROFILE cp
  ON cp.CUSTOMER_ID = x.CUSTOMER_ID AND cp.VALID_FOR_START_DATE_TIME::DATE <= x.DUE_DATE
 AND COALESCE(cp.VALID_FOR_END_DATE_TIME::DATE > x.DUE_DATE, TRUE)
-- by month, then customer: the dashboards read whole months, the Customer 360 one customer
ORDER BY DATE_TRUNC(month, x.DUE_DATE), x.CUSTOMER_ID;

-- -----------------------------------------------------------------------------
-- FCT_COLLECTION_EVENT: the collection steps by the day they happened: bill payments
-- (CustomerPayment against a bill), dunning cases opened, suspensions and write-offs. A payment
-- carries what was paid, a dunning step the bill's amount, and a write-off the amount written off.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_EVENT (
    EVENT_ID          NUMBER(38,0)  NOT NULL COMMENT 'SID ID of the payment, dunning case, suspension rule applied or write-off',
    EVENT_TYPE        VARCHAR       NOT NULL COMMENT 'Pagamento (bill payment), Processo de cobrança (dunning case opened), Suspensão (service suspended) or Abate (write-off)',
    EVENT_DATE        DATE          NOT NULL,
    EVENT_MONTH       DATE          COMMENT 'NULL outside the reporting calendar',
    CUSTOMER_ID       NUMBER(38,0)  NOT NULL,
    BILL_ID           NUMBER(38,0)  NOT NULL COMMENT 'Bill concerned (FCT_BILL_COLLECTION)',
    AMOUNT_EUR        NUMBER(18,2)  NOT NULL COMMENT 'Paid, owed or written off, VAT included',
    PAYMENT_METHOD    VARCHAR       COMMENT 'Method of a payment',
    DUNNING_SCENARIO  VARCHAR       COMMENT 'Particulares or Empresas, for a dunning step',
    CONSTRAINT PK_FCT_COLLECTION_EVENT PRIMARY KEY (EVENT_ID) RELY
) COMMENT = 'Collection steps by date: bill payments, dunning cases opened, suspensions and write-offs'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), e AS (
    SELECT cp.CUSTOMER_PAYMENT_ID AS EVENT_ID, 'Pagamento' AS EVENT_TYPE, cp.DATE::DATE AS EVENT_DATE, b.CUSTOMER_ID, b.BILL_ID,
           cp.AMOUNT, b.PAYMENT_METHOD, NULL AS SCENARIO
    FROM SID_CORE.COMMON.CUSTOMER_PAYMENT_ITEM pi
    JOIN SID_ANALYTICS.ENGAGED_PARTY.CUSTOMER_PAYMENT cp ON cp.CUSTOMER_PAYMENT_ID = pi.CUSTOMER_PAYMENT_ID
    JOIN SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION b ON b.BILL_ID = pi.CUSTOMER_BILL_ID
    UNION ALL
    SELECT dc.DUNNING_CASE_ID, 'Processo de cobrança', dc.STARTING_DATE::DATE, b.CUSTOMER_ID, b.BILL_ID, b.AMOUNT_EUR, NULL, b.DUNNING_SCENARIO
    FROM SID_ANALYTICS.CUSTOMER.DUNNING_CASE dc
    JOIN (SELECT DUNNING_CASE_ID, MIN(CUSTOMER_BILL_ID) AS CUSTOMER_BILL_ID FROM SID_ANALYTICS.CUSTOMER.DUNNING_CASE_RULE GROUP BY 1) r
      ON r.DUNNING_CASE_ID = dc.DUNNING_CASE_ID
    JOIN SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION b ON b.BILL_ID = r.CUSTOMER_BILL_ID
    UNION ALL
    SELECT rl.DUNNING_CASE_RULE_ID, 'Suspensão', rl.OUTBREAK_DATE::DATE, b.CUSTOMER_ID, b.BILL_ID, b.AMOUNT_EUR, NULL, b.DUNNING_SCENARIO
    FROM SID_ANALYTICS.CUSTOMER.DUNNING_CASE_RULE rl
    JOIN SID_ANALYTICS.MARKET_SALES.DUNNING_RULE dr ON dr.DUNNING_RULE_ID = rl.DUNNING_RULE_ID AND dr.ID = 'DR-SUSPENSAO'
    JOIN SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION b ON b.BILL_ID = rl.CUSTOMER_BILL_ID
    UNION ALL
    SELECT wo.DUNNING_WRITE_OFF_ID, 'Abate', rl.OUTBREAK_DATE::DATE, b.CUSTOMER_ID, b.BILL_ID, wo.AMOUNT, NULL, b.DUNNING_SCENARIO
    FROM SID_ANALYTICS.CUSTOMER.DUNNING_WRITE_OFF wo
    JOIN SID_ANALYTICS.CUSTOMER.DUNNING_CASE_RULE rl ON rl.DUNNING_CASE_RULE_ID = wo.DUNNING_CASE_RULE_ID
    JOIN SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION b ON b.BILL_ID = rl.CUSTOMER_BILL_ID
)
SELECT e.EVENT_ID, e.EVENT_TYPE, e.EVENT_DATE,
       IFF(DATE_TRUNC(month, e.EVENT_DATE) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, e.EVENT_DATE), NULL),
       e.CUSTOMER_ID, e.BILL_ID, e.AMOUNT, e.PAYMENT_METHOD, e.SCENARIO
FROM e CROSS JOIN cal
-- by month, then customer: the dashboards read whole months, the Customer 360 one customer
ORDER BY DATE_TRUNC(month, e.EVENT_DATE), e.CUSTOMER_ID;

-- -----------------------------------------------------------------------------
-- FCT_CAMPAIGN_CONTACT: one row per marketing campaign contact (CommunicationInteraction 'CMPC-')
-- with its campaign (MarketingCampaign) and wave, the channel and whether the customer responded.
-- A response that became a lead (FCT_LEAD source group Campanha) carries it: the campaign lead of
-- the same customer and channel up to two days after the contact. The telemarketing contacts are
-- the calls of FCT_TELEMARKETING_CALL (SV_CARE), seen from the campaign.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_CONTACT (
    CONTACT_ID     NUMBER(38,0)  NOT NULL COMMENT 'SID CommunicationInteraction ID',
    CONTACT_NUMBER VARCHAR       NOT NULL COMMENT 'Contact number (CMPC-)',
    CAMPAIGN_CODE  VARCHAR       NOT NULL COMMENT 'Campaign code, e.g. CMP-2025-03',
    CAMPAIGN       VARCHAR       NOT NULL COMMENT 'Campaign name, e.g. Lançamento Floco',
    CAMPAIGN_TYPE  VARCHAR       NOT NULL COMMENT 'Aquisição, Retenção, Upsell or Fidelização',
    TARGET         VARCHAR       COMMENT 'Who the campaign was designed for: a segment code (RES_MOBILE, RES_BUNDLE, SME), OUT_OF_TERM (customers out of commitment) or ALL',
    OFFER_CODE     VARCHAR       COMMENT 'Offering the campaign promotes, e.g. SC_4_1G',
    CAMPAIGN_START DATE          COMMENT 'First day of the campaign',
    CAMPAIGN_END   DATE          COMMENT 'Last day of the campaign',
    WAVE           VARCHAR       NOT NULL COMMENT 'Wave code, e.g. CMP-03-V1 (one wave per channel)',
    CHANNEL        VARCHAR       NOT NULL COMMENT 'E-mail, SMS or Telemarketing',
    CUSTOMER_ID    NUMBER(38,0)  NOT NULL,
    CONTACT_DATE   DATE          NOT NULL,
    CONTACT_MONTH  DATE          COMMENT 'NULL outside the reporting calendar',
    IS_RESPONDED   BOOLEAN       NOT NULL COMMENT 'TRUE when the customer responded',
    LEAD_ID        NUMBER(38,0)  COMMENT 'Lead (FCT_LEAD) the response became',
    CONSTRAINT PK_FCT_CAMPAIGN_CONTACT PRIMARY KEY (CONTACT_ID) RELY
) COMMENT = 'Marketing campaign contacts (e-mail, SMS, telemarketing) with their campaign, wave, response and the lead a response became'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), k AS (
    SELECT ci.COMMUNICATION_INTERACTION_ID AS CONTACT_ID, ci.ID AS CONTACT_NUMBER, TRY_TO_DATE(LEFT(ci.PERIOD, 10)) AS CONTACT_DATE,
           ci.DESCRIPTION LIKE '%| respondeu' AS IS_RESPONDED, mn.NAME AS CHANNEL, w.ID AS WAVE,
           mc.ID AS CAMPAIGN_CODE, mc.NAME AS CAMPAIGN, mc.MC_TYPE AS CAMPAIGN_TYPE,
           REGEXP_SUBSTR(mc.DESCRIPTION, 'alvo: ([A-Z_]+)', 1, 1, 'e', 1) AS TARGET,
           REGEXP_SUBSTR(mc.DESCRIPTION, 'oferta: ([A-Z0-9_]+)', 1, 1, 'e', 1) AS OFFER_CODE,
           mc.VALID_FOR_START_DATE_TIME::DATE AS CAMPAIGN_START, mc.VALID_FOR_END_DATE_TIME::DATE AS CAMPAIGN_END, c.CUSTOMER_ID
    FROM SID_CORE.COMMON.COMMUNICATION_INTERACTION ci
    JOIN SID_CORE.COMMON.COMMUNICATION_INTERACTION_MEANS mn ON mn.INTERACTION_ID = ci.COMMUNICATION_INTERACTION_ID
    JOIN SID_CORE.MARKET_SALES.WAVE_LIST wl ON wl.WAVE_LIST_ID = ci.WAVE_LIST_ID
    JOIN SID_CORE.MARKET_SALES.MKT_CAMPAIGN_WAVE w ON w.MKT_CAMPAIGN_WAVE_ID = wl.MKT_CAMPAIGN_WAVE_ID
    JOIN SID_CORE.MARKET_SALES.MKT_CAMPAIGN_SPLIT_INTO_MKT_CAMPAIGN_WAVE sw ON sw.MKT_CAMPAIGN_WAVE_ID = w.MKT_CAMPAIGN_WAVE_ID
    JOIN SID_CORE.MARKET_SALES.MARKETING_CAMPAIGN mc ON mc.MARKETING_CAMPAIGN_ID = sw.MARKETING_CAMPAIGN_ID
    JOIN SID_CORE.COMMON.PARTY_ROLE_INVOLVED_IN_COMMUNICATION_INTERACTION p ON p.COMMUNICATION_INTERACTION_ID = ci.COMMUNICATION_INTERACTION_ID
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = p.PARTY_ROLE_ID
    WHERE FLOOR(ci.COMMUNICATION_INTERACTION_ID / 1e13) = 710
), lead AS (
    SELECT k.CONTACT_ID, l.LEAD_ID
    FROM k
    JOIN SID_ANALYTICS.SEMANTIC.FCT_LEAD l
      ON l.CUSTOMER_ID = k.CUSTOMER_ID AND l.SOURCE_GROUP = 'Campanha'
     AND l.SOURCE = DECODE(k.CHANNEL, 'E-mail', 'Campanha por e-mail', 'SMS', 'Campanha por SMS', 'Telemarketing', 'Campanha de telemarketing')
     AND l.LEAD_DATE BETWEEN k.CONTACT_DATE AND DATEADD(day, 2, k.CONTACT_DATE)
    WHERE k.IS_RESPONDED
    QUALIFY ROW_NUMBER() OVER (PARTITION BY l.LEAD_ID ORDER BY k.CONTACT_DATE DESC, k.CONTACT_ID) = 1
)
SELECT k.CONTACT_ID, k.CONTACT_NUMBER, k.CAMPAIGN_CODE, k.CAMPAIGN, k.CAMPAIGN_TYPE, k.TARGET, k.OFFER_CODE, k.CAMPAIGN_START, k.CAMPAIGN_END,
       k.WAVE, k.CHANNEL, k.CUSTOMER_ID, k.CONTACT_DATE,
       IFF(DATE_TRUNC(month, k.CONTACT_DATE) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, k.CONTACT_DATE), NULL),
       k.IS_RESPONDED, ld.LEAD_ID
FROM k CROSS JOIN cal
LEFT JOIN (SELECT CONTACT_ID, MIN(LEAD_ID) AS LEAD_ID FROM lead GROUP BY 1) ld ON ld.CONTACT_ID = k.CONTACT_ID
ORDER BY k.CONTACT_DATE;

-- -----------------------------------------------------------------------------
-- FCT_LOYALTY_MONTH: the Snow Pontos programme by member and month: one row per loyalty account
-- and month it was open (LoyaltyBalance), with the member's tier, the points earned (LoyaltyEarn),
-- redeemed and cancelled (LoyaltyBurn: a redemption is paid with points, a cancellation clears
-- the balance when the customer leaves) and the balance at the month end, which SID does not
-- store: the running sum of the movements. Points never expire.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_MONTH (
    MONTH_START       DATE          NOT NULL,
    CUSTOMER_ID       NUMBER(38,0)  NOT NULL COMMENT 'Customer the member is',
    LOYALTY_ACCOUNT_ID NUMBER(38,0) NOT NULL COMMENT 'SID LoyaltyAccount ID',
    TIER              VARCHAR       NOT NULL COMMENT 'Bronze, Prata or Ouro (a member keeps its tier)',
    IS_MEMBER_AT_END  BOOLEAN       NOT NULL COMMENT 'A member on the snapshot date',
    IS_JOINED         BOOLEAN       NOT NULL COMMENT 'Joined the programme during the month',
    IS_LEFT           BOOLEAN       NOT NULL COMMENT 'Left the programme during the month (with the customer)',
    POINTS_EARNED     NUMBER(18,0)  NOT NULL COMMENT 'Points earned in the month, every reason',
    POINTS_REDEEMED   NUMBER(18,0)  NOT NULL COMMENT 'Points redeemed for rewards',
    POINTS_CANCELLED  NUMBER(18,0)  NOT NULL COMMENT 'Points cancelled when the member left',
    BALANCE_AT_END    NUMBER(18,0)  NOT NULL COMMENT 'Points held at the month end',
    CONSTRAINT PK_FCT_LOYALTY_MONTH PRIMARY KEY (LOYALTY_ACCOUNT_ID, MONTH_START) RELY
) COMMENT = 'Snow Pontos loyalty members by month: tier, joins and exits, points earned, redeemed and cancelled, and the balance at the month end'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), member AS (
    SELECT h.LOYALTY_ACCOUNT_ID, c.CUSTOMER_ID, REPLACE(t.NAME, 'Membro Snow Pontos - nível ') AS TIER,
           r.VALID_FOR_START_DATE_TIME::DATE AS JOINED, r.VALID_FOR_END_DATE_TIME::DATE AS LEFT_ON
    FROM SID_CORE.ENGAGED_PARTY.LOYALTY_PROGRAM_MEMBER_HAS_RIGHTS_ON h
    JOIN SID_CORE.ENGAGED_PARTY.PARTY_ROLE r ON r.PARTY_ROLE_ID = h.LOYALTY_PROGRAM_MEMBER_ID
    JOIN SID_CORE.COMMON.ROOT_ENTITY t ON t.ROOT_ENTITY_ID = r.PARTY_ROLE_SPECIFICATION_ID
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.PARTY_ID = r.PARTY_ID
), earn AS (
    SELECT LOYALTY_BALANCE_ID, SUM(TRY_TO_NUMBER(QUANTITY)) AS EARNED FROM SID_CORE.COMMON.LOYALTY_EARN GROUP BY 1
), burn AS (
    SELECT LOYALTY_BALANCE_ID, SUM(IFF(CUSTOMER_PAYMENT_ID IS NOT NULL, TRY_TO_NUMBER(QUANTITY), 0)) AS REDEEMED,
           SUM(IFF(CUSTOMER_PAYMENT_ID IS NULL, TRY_TO_NUMBER(QUANTITY), 0)) AS CANCELLED
    FROM SID_CORE.ENGAGED_PARTY.LOYALTY_BURN GROUP BY 1
), b AS (
    SELECT DATE_TRUNC(month, bl.VALID_FOR_START_DATE_TIME)::DATE AS MONTH_START, bl.LOYALTY_ACCOUNT_ID,
           COALESCE(e.EARNED, 0) AS EARNED, COALESCE(u.REDEEMED, 0) AS REDEEMED, COALESCE(u.CANCELLED, 0) AS CANCELLED
    FROM SID_CORE.COMMON.LOYALTY_BALANCE bl
    LEFT JOIN earn e ON e.LOYALTY_BALANCE_ID = bl.LOYALTY_BALANCE_ID
    LEFT JOIN burn u ON u.LOYALTY_BALANCE_ID = bl.LOYALTY_BALANCE_ID
)
SELECT b.MONTH_START, mb.CUSTOMER_ID, b.LOYALTY_ACCOUNT_ID, mb.TIER,
       mb.JOINED <= m.SNAPSHOT_DATE AND COALESCE(mb.LEFT_ON > m.SNAPSHOT_DATE, TRUE),
       mb.JOINED >= m.MONTH_START AND mb.JOINED <= m.SNAPSHOT_DATE,
       COALESCE(mb.LEFT_ON BETWEEN m.MONTH_START AND m.SNAPSHOT_DATE, FALSE),
       b.EARNED, b.REDEEMED, b.CANCELLED,
       SUM(b.EARNED - b.REDEEMED - b.CANCELLED) OVER (PARTITION BY b.LOYALTY_ACCOUNT_ID ORDER BY b.MONTH_START)
FROM b
JOIN member mb ON mb.LOYALTY_ACCOUNT_ID = b.LOYALTY_ACCOUNT_ID
JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH m ON m.MONTH_START = b.MONTH_START
ORDER BY b.MONTH_START;

-- -----------------------------------------------------------------------------
-- FCT_LOYALTY_MOVEMENT: one row per points movement: an earn with its reason (the loyalty
-- execution point), a redemption with its reward and value (the CustomerPayment it paid, at 200
-- points per euro), or a cancellation when the member left. A movement is dated by its balance
-- month; earns carry no day.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_MOVEMENT (
    MOVEMENT_ID       NUMBER(38,0)  NOT NULL COMMENT 'SID LoyaltyEarn or LoyaltyBurn ID',
    MOVEMENT_TYPE     VARCHAR       NOT NULL COMMENT 'Ganho (earned), Resgate (redeemed) or Anulação (cancelled when the member left)',
    REASON            VARCHAR       NOT NULL COMMENT 'Why: for an earn Faturação: pontos da fatura, Faturação: pontos a dobrar (anniversary month), Carregamentos: pontos do carregamento, Adesão: bónus de adesão, Indicação: bónus por amigo indicado or Saldo transitado (the opening balance of October 2024); for a redemption the reward, e.g. Desconto em acessórios na Loja SnowTelco; Saída do programa for a cancellation',
    CUSTOMER_ID       NUMBER(38,0)  NOT NULL,
    TIER              VARCHAR       NOT NULL COMMENT 'Bronze, Prata or Ouro',
    MONTH_START       DATE          NOT NULL COMMENT 'Month of the movement',
    MOVEMENT_DATE     DATE          COMMENT 'Day of a redemption',
    POINTS            NUMBER(18,0)  NOT NULL COMMENT 'Points moved (positive)',
    VALUE_EUR         NUMBER(12,2)  COMMENT 'Value of a redemption',
    CONSTRAINT PK_FCT_LOYALTY_MOVEMENT PRIMARY KEY (MOVEMENT_ID) RELY
) COMMENT = 'Snow Pontos points movements: points earned by reason, redemptions by reward and value, and cancellations'
AS
WITH member AS (
    SELECT h.LOYALTY_ACCOUNT_ID, c.CUSTOMER_ID, REPLACE(t.NAME, 'Membro Snow Pontos - nível ') AS TIER
    FROM SID_CORE.ENGAGED_PARTY.LOYALTY_PROGRAM_MEMBER_HAS_RIGHTS_ON h
    JOIN SID_CORE.ENGAGED_PARTY.PARTY_ROLE r ON r.PARTY_ROLE_ID = h.LOYALTY_PROGRAM_MEMBER_ID
    JOIN SID_CORE.COMMON.ROOT_ENTITY t ON t.ROOT_ENTITY_ID = r.PARTY_ROLE_SPECIFICATION_ID
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.PARTY_ID = r.PARTY_ID
), bal AS (
    SELECT bl.LOYALTY_BALANCE_ID, DATE_TRUNC(month, bl.VALID_FOR_START_DATE_TIME)::DATE AS MONTH_START, mb.CUSTOMER_ID, mb.TIER
    FROM SID_CORE.COMMON.LOYALTY_BALANCE bl JOIN member mb ON mb.LOYALTY_ACCOUNT_ID = bl.LOYALTY_ACCOUNT_ID
)
SELECT e.LOYALTY_EARN_ID, 'Ganho', x.NAME, b.CUSTOMER_ID, b.TIER, b.MONTH_START, NULL, TRY_TO_NUMBER(e.QUANTITY), NULL
FROM SID_CORE.COMMON.LOYALTY_EARN e
JOIN bal b ON b.LOYALTY_BALANCE_ID = e.LOYALTY_BALANCE_ID
JOIN SID_CORE.COMMON.ROOT_ENTITY x ON x.ROOT_ENTITY_ID = e.LOYALTY_EXECUTION_POINT_ID
UNION ALL
SELECT u.LOYALTY_BURN_ID, IFF(u.CUSTOMER_PAYMENT_ID IS NULL, 'Anulação', 'Resgate'),
       IFF(u.CUSTOMER_PAYMENT_ID IS NULL, 'Saída do programa', REGEXP_SUBSTR(pp.DESCRIPTION, 'Resgate de [0-9]+ pontos: (.+)$', 1, 1, 'e', 1)),
       b.CUSTOMER_ID, b.TIER, b.MONTH_START, pp.DATE::DATE, TRY_TO_NUMBER(u.QUANTITY), pp.AMOUNT
FROM SID_CORE.ENGAGED_PARTY.LOYALTY_BURN u
JOIN bal b ON b.LOYALTY_BALANCE_ID = u.LOYALTY_BALANCE_ID
LEFT JOIN SID_CORE.ENGAGED_PARTY.PARTY_PAYMENT pp ON pp.PARTY_PAYMENT_ID = u.CUSTOMER_PAYMENT_ID;

-- -----------------------------------------------------------------------------
-- DIM_PARTNER: one row per partner (PartyRole Partner: dealers, roaming partners, national
-- operators) or supplier (Supplier: the contact-centre outsourcer, installers, manufacturers,
-- logistics). A roaming partner's country and zone, and a dealer's area, come from its description.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DIM_PARTNER (
    PARTNER_ID    NUMBER(38,0)  NOT NULL COMMENT 'SID PartyRole ID (Partner or Supplier)',
    PARTNER_CODE  VARCHAR       COMMENT 'Partner code, e.g. AGE-1038, ROA-0104',
    PARTNER       VARCHAR       COMMENT 'Name, e.g. Proximus or Atalaia Contact',
    PARTNER_TYPE  VARCHAR       COMMENT 'Agente autorizado, Empresa de venda porta a porta, Parceiro de roaming internacional, Operador nacional interligado, Prestador de serviços de contact center, Prestador de serviços técnicos, Fabricante de terminais, Fornecedor de equipamento de cliente, Fornecedor de equipamento de rede or Prestador de serviços logísticos',
    ROLE          VARCHAR       COMMENT 'Parceiro (a Partner role) or Fornecedor (a Supplier role)',
    DESCRIPTION   VARCHAR       COMMENT 'What the partner does for SnowTelco',
    COUNTRY       VARCHAR       COMMENT 'Country of a roaming partner, e.g. Bélgica',
    ROAMING_ZONE  VARCHAR       COMMENT 'UE/EEE or Fora da UE/EEE, for a roaming partner',
    AREA          VARCHAR       COMMENT 'District of an authorised agent''s shop, or region of a door-to-door firm',
    STATUS        VARCHAR,
    CONSTRAINT PK_DIM_PARTNER PRIMARY KEY (PARTNER_ID) RELY
) COMMENT = 'Partners and suppliers: dealers, roaming partners, national operators, the contact-centre outsourcer, installers and other suppliers'
AS
WITH r AS (
    SELECT PARTNER_ID AS ROLE_ID, 'Parceiro' AS ROLE, ID, NAME, DESCRIPTION, PARTY_ROLE_SPECIFICATION_ID, STATUS FROM SID_ANALYTICS.ENGAGED_PARTY.PARTNER
    UNION ALL
    SELECT SUPPLIER_ID, 'Fornecedor', ID, NAME, DESCRIPTION, PARTY_ROLE_SPECIFICATION_ID, STATUS FROM SID_ANALYTICS.ENGAGED_PARTY.SUPPLIER
)
SELECT r.ROLE_ID, r.ID, r.NAME, s.NAME, r.ROLE, r.DESCRIPTION,
       REGEXP_SUBSTR(r.DESCRIPTION, '^Roaming internacional - (.+) \\((UE/EEE|fora da UE/EEE)\\)$', 1, 1, 'e', 1),
       CASE WHEN r.DESCRIPTION LIKE 'Roaming internacional - %(fora da UE/EEE)' THEN 'Fora da UE/EEE'
            WHEN r.DESCRIPTION LIKE 'Roaming internacional - %(UE/EEE)' THEN 'UE/EEE' END,
       COALESCE(REGEXP_SUBSTR(r.DESCRIPTION, '^Agente autorizado - .+ \\((.+)\\)$', 1, 1, 'e', 1),
                REGEXP_SUBSTR(r.DESCRIPTION, '^Venda porta a porta - ([^(]+?) \\(', 1, 1, 'e', 1)),
       r.STATUS
FROM r LEFT JOIN SID_ANALYTICS.ENGAGED_PARTY.PARTY_ROLE_SPECIFICATION s ON s.PARTY_ROLE_SPECIFICATION_ID = r.PARTY_ROLE_SPECIFICATION_ID;

-- -----------------------------------------------------------------------------
-- FCT_COMMISSION: one row per dealer commission (SalesCommission): what an authorised agent or a
-- door-to-door firm earns for a completed order, and the clawback when the customer leaves within
-- 180 days (100% up to 90 days, 50% after). A commission is dated by the activation (the order's
-- completion), a clawback by the day the customer left. Values exclude VAT.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_COMMISSION (
    COMMISSION_ID     NUMBER(38,0)  NOT NULL COMMENT 'SID SalesCommission ID',
    COMMISSION_NUMBER VARCHAR       NOT NULL COMMENT 'COM000086032 for a commission, EST000040816 for its clawback',
    PLAN_CODE         VARCHAR       NOT NULL COMMENT 'COM_CONV (bundles with TV), COM_FIBRA (fibre, 1P/2P), COM_MOV (mobile postpaid), COM_PRE (prepaid activation) or ESTORNO (clawback)',
    PLAN              VARCHAR       NOT NULL COMMENT 'Commission plan name',
    IS_CLAWBACK       BOOLEAN       NOT NULL,
    PARTNER_ID        NUMBER(38,0)  NOT NULL COMMENT 'Dealer paid (DIM_PARTNER)',
    SALES_AGENT_ID    NUMBER(38,0)  COMMENT 'Sales agent who sold (SalesAgent)',
    ORDER_ID          NUMBER(38,0)  NOT NULL COMMENT 'Customer order paid for (FCT_ORDER)',
    CUSTOMER_ID       NUMBER(38,0)  COMMENT 'Customer of the order',
    OFFERING          VARCHAR       COMMENT 'Offering sold, e.g. Snow 4 1 Giga',
    COMMISSION_DATE   DATE          NOT NULL COMMENT 'Activation day for a commission; the day the customer left for a clawback',
    COMMISSION_MONTH  DATE          COMMENT 'NULL outside the reporting calendar',
    AMOUNT_EUR        NUMBER(12,2)  NOT NULL COMMENT 'Excluding VAT; negative for a clawback',
    DAYS_TO_CLAWBACK  NUMBER(4,0)   COMMENT 'Days from the activation to the customer leaving, for a clawback',
    CONSTRAINT PK_FCT_COMMISSION PRIMARY KEY (COMMISSION_ID) RELY
) COMMENT = 'Dealer commissions on completed orders and their clawbacks, by dealer, sales agent and plan'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), applied AS (
    SELECT SALES_COMMISSION_ID, MIN(IFF(FLOOR(PARTY_ROLE_ID / 1e13) = 120, PARTY_ROLE_ID, NULL)) AS PARTNER_ID,
           MIN(IFF(FLOOR(PARTY_ROLE_ID / 1e13) = 129, PARTY_ROLE_ID, NULL)) AS AGENT_ID
    FROM SID_CORE.MARKET_SALES.SALES_COMMISSION_APPLIED_TO GROUP BY 1
), k AS (
    SELECT sc.SALES_COMMISSION_ID, sc.ID, sp.ID AS PLAN_CODE, sp.NAME AS PLAN, sp.ID = 'ESTORNO' AS IS_CLAWBACK,
           a.PARTNER_ID, a.AGENT_ID, o.ORDER_ID, o.CUSTOMER_ID,
           IFF(sp.ID = 'ESTORNO', REGEXP_SUBSTR(sc.DESCRIPTION, '\\(([^)]+)\\): cliente saiu', 1, 1, 'e', 1), SPLIT_PART(sc.DESCRIPTION, ' | ', 1)) AS OFFERING,
           IFF(sp.ID = 'ESTORNO', TRY_TO_DATE(REGEXP_SUBSTR(sc.DESCRIPTION, 'em ([0-9]{4}-[0-9]{2}-[0-9]{2})$', 1, 1, 'e', 1)), o.COMPLETED_DATE) AS COMMISSION_DATE,
           TRY_TO_NUMBER(SPLIT_PART(sc.VALUE, ' ', 1), 12, 2) AS AMOUNT,
           TRY_TO_NUMBER(REGEXP_SUBSTR(sc.DESCRIPTION, 'saiu ([0-9]+) dias', 1, 1, 'e', 1)) AS DAYS_TO_CLAWBACK
    FROM SID_ANALYTICS.MARKET_SALES.SALES_COMMISSION sc
    JOIN SID_CORE.COMMON.ROOT_ENTITY sp ON sp.ROOT_ENTITY_ID = sc.SALES_COMMISSION_SPECIFICATION_ID
    JOIN applied a ON a.SALES_COMMISSION_ID = sc.SALES_COMMISSION_ID
    JOIN SID_CORE.CUSTOMER.SALES_COM_APPLIED_ACCORDING_TO_CPO x ON x.SALES_COMMISSION_ID = sc.SALES_COMMISSION_ID
    JOIN SID_ANALYTICS.SEMANTIC.FCT_ORDER o ON o.ORDER_ID = x.CUSTOMER_PRODUCT_ORDER_ID
)
SELECT k.SALES_COMMISSION_ID, k.ID, k.PLAN_CODE, k.PLAN, k.IS_CLAWBACK, k.PARTNER_ID, k.AGENT_ID, k.ORDER_ID, k.CUSTOMER_ID, k.OFFERING,
       k.COMMISSION_DATE,
       IFF(DATE_TRUNC(month, k.COMMISSION_DATE) BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, DATE_TRUNC(month, k.COMMISSION_DATE), NULL),
       k.AMOUNT, k.DAYS_TO_CLAWBACK
FROM k CROSS JOIN cal
ORDER BY k.COMMISSION_DATE;

-- -----------------------------------------------------------------------------
-- FCT_SETTLEMENT: one row per monthly settlement with a partner (PartySettlement): international
-- roaming, national interconnection, the dealers' commission statements and the contact-centre
-- supplier's invoices. The net is SnowTelco's balance: positive when the partner owes SnowTelco,
-- negative when SnowTelco pays. The period, due date and status are characteristics; the contact
-- centre's invoices have none, so their month and payment come from FCT_OUTSOURCER_INVOICE.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT (
    SETTLEMENT_ID     NUMBER(38,0)  NOT NULL COMMENT 'SID PartySettlement ID',
    SETTLEMENT_NUMBER VARCHAR       NOT NULL COMMENT 'Settlement or invoice number',
    SETTLEMENT_TYPE   VARCHAR       NOT NULL COMMENT 'Roaming internacional, Interligação nacional, Comissões de agência, Contact center or Serviços técnicos (the field contractors'' invoices)',
    PARTNER_ID        NUMBER(38,0)  NOT NULL COMMENT 'Partner or supplier settled with (DIM_PARTNER)',
    SERVICE_MONTH     DATE          COMMENT 'Month of service settled; NULL outside the reporting calendar',
    INVOICE_DATE      DATE          NOT NULL COMMENT 'Day the settlement was invoiced',
    DUE_DATE          DATE          COMMENT 'Day it falls due',
    STATUS            VARCHAR       NOT NULL COMMENT 'At the end of the data: Liquidado (settled), Faturado (invoiced, not yet due or paid) or Em atraso (overdue)',
    NET_EUR           NUMBER(18,2)  NOT NULL COMMENT 'Net balance from SnowTelco''s side: positive when the partner owes SnowTelco, negative when SnowTelco pays',
    RECEIVABLE_EUR    NUMBER(18,2)  NOT NULL COMMENT 'What the partner owes SnowTelco: traffic it is charged, clawbacks charged back (positive)',
    PAYABLE_EUR       NUMBER(18,2)  NOT NULL COMMENT 'What SnowTelco owes the partner before VAT: traffic, commissions, services (negative)',
    VAT_EUR           NUMBER(18,2)  NOT NULL COMMENT 'VAT on a dealer statement or a contact-centre invoice (negative); roaming and interconnection carry none',
    SALES             NUMBER(9,0)   COMMENT 'Sales commissioned on a dealer statement',
    CLAWBACKS         NUMBER(9,0)   COMMENT 'Clawbacks on a dealer statement',
    PAID_DATE         DATE          COMMENT 'Day the net balance was paid or received',
    DAYS_LATE         NUMBER(6,0)   COMMENT 'Days from the due date to the payment',
    CONSTRAINT PK_FCT_SETTLEMENT PRIMARY KEY (SETTLEMENT_ID) RELY
) COMMENT = 'Monthly settlements with partners: roaming, interconnection, dealer commission statements, the contact-centre supplier and the field contractors, with their balances and payments'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(MONTH_START) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), ch AS (
    SELECT PARTY_SETTLEMENT_ID,
           MAX(IFF(CHARACTERISTIC_SPECIFICATION_ID = 4410000000000001, VALUE, NULL)) AS PERIOD,
           MAX(IFF(CHARACTERISTIC_SPECIFICATION_ID = 4410000000000002, VALUE, NULL)) AS DUE_DATE,
           MAX(IFF(CHARACTERISTIC_SPECIFICATION_ID = 4410000000000003, VALUE, NULL)) AS STATUS,
           MAX(IFF(CHARACTERISTIC_SPECIFICATION_ID = 4410000000000004, VALUE, NULL)) AS SALES,
           MAX(IFF(CHARACTERISTIC_SPECIFICATION_ID = 4410000000000005, VALUE, NULL)) AS CLAWBACKS
    FROM SID_ANALYTICS.COMMON.CHARACTERISTIC_VALUE WHERE PARTY_SETTLEMENT_ID IS NOT NULL GROUP BY 1
), lines AS (
    SELECT PARTY_SETTLEMENT_ID, SUM(IFF(LINE_KIND IN ('USO', 'DEBITO'), AMOUNT_EUR, 0)) AS RECEIVABLE,
           SUM(IFF(LINE_KIND = 'CREDITO', AMOUNT_EUR, 0)) AS PAYABLE, SUM(IFF(LINE_KIND = 'IVA', AMOUNT_EUR, 0)) AS VAT
    FROM (SELECT r.PARTY_SETTLEMENT_ID, r.QUANTITY AS AMOUNT_EUR,
                 CASE WHEN u.APPLIED_PARTY_BILLING_PRODUCT_USAGE_RATE_ID IS NOT NULL THEN 'USO'
                      WHEN t.APPLIED_PARTY_BILLING_TAX_RATE_ID IS NOT NULL THEN 'IVA'
                      WHEN h.APPLIED_PARTY_BILLING_CHARGE_ID IS NOT NULL THEN 'DEBITO' ELSE 'CREDITO' END AS LINE_KIND
          FROM SID_ANALYTICS.ENGAGED_PARTY.APPLIED_PARTY_BILLING_RATE r
          LEFT JOIN SID_CORE.ENGAGED_PARTY.APPLIED_PARTY_BILLING_PRODUCT_USAGE_RATE u ON u.APPLIED_PARTY_BILLING_PRODUCT_USAGE_RATE_ID = r.APPLIED_PARTY_BILLING_RATE_ID
          LEFT JOIN SID_CORE.ENGAGED_PARTY.APPLIED_PARTY_BILLING_TAX_RATE t ON t.APPLIED_PARTY_BILLING_TAX_RATE_ID = r.APPLIED_PARTY_BILLING_RATE_ID
          LEFT JOIN SID_CORE.ENGAGED_PARTY.APPLIED_PARTY_BILLING_CHARGE h ON h.APPLIED_PARTY_BILLING_CHARGE_ID = r.APPLIED_PARTY_BILLING_RATE_ID)
    GROUP BY 1
), partner AS (
    SELECT PARTY_SETTLEMENT_ID, MIN(PARTY_ROLE_ID) AS PARTNER_ID
    FROM SID_CORE.COMMON.PARTY_SETTLEMENT_ROLE WHERE FLOOR(PARTY_ROLE_ID / 1e13) IN (120, 121) GROUP BY 1
), paid AS (
    SELECT sp.PARTY_SETTLEMENT_ID, MIN(bp.DATE)::DATE AS PAID_DATE
    FROM SID_CORE.COMMON.PARTY_SETTLEMENT_PAYMENT sp
    JOIN SID_ANALYTICS.ENGAGED_PARTY.BUSINESS_PARTNER_PAYMENT bp ON bp.BUSINESS_PARTNER_PAYMENT_ID = sp.PARTY_SETTLEMENT_PAYMENT_ID
    GROUP BY 1
), s AS (
    SELECT ps.PARTY_SETTLEMENT_ID, ps.SETTLEMENT_NUMBER, ps.AMOUNT, ps.SETTLEMENT_DATE::DATE AS INVOICE_DATE,
           CASE spec.NAME WHEN 'Liquidação mensal de roaming internacional' THEN 'Roaming internacional'
                          WHEN 'Liquidação mensal de interligação nacional' THEN 'Interligação nacional'
                          WHEN 'Extrato mensal de comissões de agência' THEN 'Comissões de agência'
                          WHEN 'Fatura mensal de serviços técnicos de instalação e reparação' THEN 'Serviços técnicos'
                          -- since data release V5: partners' late-payment interest and the reconciliations' corrections
                          WHEN 'Nota de débito de juros de mora' THEN 'Juros de mora'
                          WHEN 'Nota de acerto de reconciliação' THEN 'Acerto de reconciliação'
                          ELSE 'Contact center' END AS SETTLEMENT_TYPE,
           -- a field contractor invoices the month before, on the fifth working day, payable at 30 days
           p.PARTNER_ID,
           COALESCE(TRY_TO_DATE(ch.PERIOD || '-01'), oi.SERVICE_MONTH,
                    IFF(SETTLEMENT_TYPE = 'Serviços técnicos', DATE_TRUNC(month, DATEADD(month, -1, ps.SETTLEMENT_DATE::DATE)), NULL)) AS SERVICE_MONTH,
           COALESCE(TRY_TO_DATE(ch.DUE_DATE), IFF(SETTLEMENT_TYPE = 'Serviços técnicos', DATEADD(day, 30, ps.SETTLEMENT_DATE::DATE), NULL)) AS DUE_DATE,
           COALESCE(ch.STATUS, IFF(COALESCE(pd.PAID_DATE, oi.PAID_DATE) IS NOT NULL, 'Liquidado', 'Faturado')) AS STATUS,
           COALESCE(l.RECEIVABLE, 0) AS RECEIVABLE, COALESCE(l.PAYABLE, 0) AS PAYABLE, COALESCE(l.VAT, 0) AS VAT,
           TRY_TO_NUMBER(ch.SALES) AS SALES, TRY_TO_NUMBER(ch.CLAWBACKS) AS CLAWBACKS, COALESCE(pd.PAID_DATE, oi.PAID_DATE) AS PAID_DATE
    FROM SID_ANALYTICS.COMMON.PARTY_SETTLEMENT ps
    JOIN SID_ANALYTICS.COMMON.PARTY_SETTLEMENT_SPECIFICATION spec ON spec.PARTY_SETTLEMENT_SPECIFICATION_ID = ps.PARTY_SETTLEMENT_SPECIFICATION_ID
    JOIN partner p ON p.PARTY_SETTLEMENT_ID = ps.PARTY_SETTLEMENT_ID
    LEFT JOIN ch ON ch.PARTY_SETTLEMENT_ID = ps.PARTY_SETTLEMENT_ID
    LEFT JOIN lines l ON l.PARTY_SETTLEMENT_ID = ps.PARTY_SETTLEMENT_ID
    LEFT JOIN paid pd ON pd.PARTY_SETTLEMENT_ID = ps.PARTY_SETTLEMENT_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_OUTSOURCER_INVOICE oi ON oi.INVOICE_NUMBER = ps.SETTLEMENT_NUMBER
)
SELECT s.PARTY_SETTLEMENT_ID, s.SETTLEMENT_NUMBER, s.SETTLEMENT_TYPE, s.PARTNER_ID,
       IFF(s.SERVICE_MONTH BETWEEN cal.FIRST_MONTH AND cal.LAST_MONTH, s.SERVICE_MONTH, NULL),
       s.INVOICE_DATE, s.DUE_DATE, s.STATUS, s.AMOUNT, s.RECEIVABLE, s.PAYABLE, s.VAT, s.SALES, s.CLAWBACKS, s.PAID_DATE,
       DATEDIFF(day, s.DUE_DATE, s.PAID_DATE)
FROM s CROSS JOIN cal;

-- -----------------------------------------------------------------------------
-- FCT_SETTLEMENT_LINE: one row per settlement line (AppliedPartyBillingRate): traffic charged to
-- the partner (receivable), traffic, commissions or services the partner charges (payable),
-- clawbacks and VAT, with the volume, unit and rate of traffic lines. For roaming, receivable
-- traffic is the partner's customers on SnowTelco's network (inbound) and payable traffic
-- SnowTelco's customers on the partner's (outbound); for interconnection, calls ending on either
-- network.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT_LINE (
    LINE_ID           NUMBER(38,0)  NOT NULL COMMENT 'SID AppliedPartyBillingRate ID',
    SETTLEMENT_ID     NUMBER(38,0)  NOT NULL,
    SETTLEMENT_TYPE   VARCHAR       NOT NULL COMMENT 'Roaming internacional, Interligação nacional, Comissões de agência, Contact center or Serviços técnicos (the field contractors'' invoices)',
    PARTNER_ID        NUMBER(38,0)  NOT NULL,
    SERVICE_MONTH     DATE          COMMENT 'Month of service settled; NULL outside the reporting calendar',
    LINE_KIND         VARCHAR       NOT NULL COMMENT 'A receber (receivable traffic), A pagar (payable), Estorno (clawback charged back) or IVA',
    DIRECTION         VARCHAR       COMMENT 'For traffic: Entrada (the partner''s customers on SnowTelco''s network, or calls ending on it) or Saída (SnowTelco''s customers on the partner''s network, or calls ending on it)',
    SERVICE           VARCHAR       COMMENT 'Traffic: Dados, Voz or SMS for roaming; Terminação fixa or Terminação móvel for interconnection',
    VOLUME            NUMBER(38,3)  COMMENT 'Traffic volume in UNIT',
    UNIT              VARCHAR       COMMENT 'GB, min or SMS',
    RATE_EUR          NUMBER(18,6)  COMMENT 'Unit rate',
    AMOUNT_EUR        NUMBER(18,2)  NOT NULL COMMENT 'Signed from SnowTelco''s side: receivable positive, payable negative',
    DESCRIPTION       VARCHAR,
    CONSTRAINT PK_FCT_SETTLEMENT_LINE PRIMARY KEY (LINE_ID) RELY
) COMMENT = 'Settlement lines: roaming and interconnection traffic with its volume and rate, dealer commissions and clawbacks, contact-centre services and VAT'
AS
WITH lch AS (
    SELECT APPLIED_PARTY_BILLING_RATE_ID,
           MAX(IFF(CHARACTERISTIC_SPECIFICATION_ID = 4410000000000006, VALUE, NULL)) AS VOLUME,
           MAX(IFF(CHARACTERISTIC_SPECIFICATION_ID = 4410000000000007, VALUE, NULL)) AS UNIT,
           MAX(IFF(CHARACTERISTIC_SPECIFICATION_ID = 4410000000000008, VALUE, NULL)) AS RATE
    FROM SID_ANALYTICS.COMMON.CHARACTERISTIC_VALUE WHERE APPLIED_PARTY_BILLING_RATE_ID IS NOT NULL GROUP BY 1
), l AS (
    SELECT r.APPLIED_PARTY_BILLING_RATE_ID, r.PARTY_SETTLEMENT_ID, r.QUANTITY, r.DESCRIPTION,
           CASE WHEN u.APPLIED_PARTY_BILLING_PRODUCT_USAGE_RATE_ID IS NOT NULL THEN 'A receber'
                WHEN t.APPLIED_PARTY_BILLING_TAX_RATE_ID IS NOT NULL THEN 'IVA'
                WHEN h.APPLIED_PARTY_BILLING_CHARGE_ID IS NOT NULL THEN 'Estorno' ELSE 'A pagar' END AS LINE_KIND,
           TRY_TO_NUMBER(lch.VOLUME, 38, 3) AS VOLUME, lch.UNIT, TRY_TO_NUMBER(lch.RATE, 18, 6) AS RATE
    FROM SID_ANALYTICS.ENGAGED_PARTY.APPLIED_PARTY_BILLING_RATE r
    LEFT JOIN SID_CORE.ENGAGED_PARTY.APPLIED_PARTY_BILLING_PRODUCT_USAGE_RATE u ON u.APPLIED_PARTY_BILLING_PRODUCT_USAGE_RATE_ID = r.APPLIED_PARTY_BILLING_RATE_ID
    LEFT JOIN SID_CORE.ENGAGED_PARTY.APPLIED_PARTY_BILLING_TAX_RATE t ON t.APPLIED_PARTY_BILLING_TAX_RATE_ID = r.APPLIED_PARTY_BILLING_RATE_ID
    LEFT JOIN SID_CORE.ENGAGED_PARTY.APPLIED_PARTY_BILLING_CHARGE h ON h.APPLIED_PARTY_BILLING_CHARGE_ID = r.APPLIED_PARTY_BILLING_RATE_ID
    LEFT JOIN lch ON lch.APPLIED_PARTY_BILLING_RATE_ID = r.APPLIED_PARTY_BILLING_RATE_ID
)
SELECT l.APPLIED_PARTY_BILLING_RATE_ID, l.PARTY_SETTLEMENT_ID, s.SETTLEMENT_TYPE, s.PARTNER_ID, s.SERVICE_MONTH, l.LINE_KIND,
       CASE WHEN l.VOLUME IS NULL THEN NULL
            WHEN l.DESCRIPTION LIKE 'Roaming de visitantes%' OR l.DESCRIPTION LIKE '%na rede SnowTelco de chamadas%' THEN 'Entrada'
            ELSE 'Saída' END,
       CASE WHEN l.VOLUME IS NULL THEN NULL
            WHEN l.DESCRIPTION LIKE '%terminação fixa%' THEN 'Terminação fixa'
            WHEN l.DESCRIPTION LIKE '%terminação móvel%' THEN 'Terminação móvel'
            WHEN l.DESCRIPTION LIKE '% - dados%' THEN 'Dados'
            WHEN l.DESCRIPTION LIKE '% - SMS%' THEN 'SMS'
            WHEN l.DESCRIPTION LIKE '% - voz%' THEN 'Voz' END,
       l.VOLUME, l.UNIT, l.RATE, l.QUANTITY, l.DESCRIPTION
FROM l JOIN SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT s ON s.SETTLEMENT_ID = l.PARTY_SETTLEMENT_ID;
