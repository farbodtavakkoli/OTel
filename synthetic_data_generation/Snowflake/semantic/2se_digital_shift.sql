-- =============================================================================
-- Semantic layer: paper bills to electronic invoices (SV_FINANCE)
-- Which customers still get their bills on paper, what those bills cost in postage against the
-- e-invoice discount a residential customer gets once it moves, and how many move within a year as
-- things stand: does moving them to electronic invoices save money, and whom should we ask first?
--   DIGITAL_SHIFT_INFO       the assumptions, one per row: the bills counted, CTT's 2026 postage for bulk
--                            letters (cited, with the postcodes of its Zona A an estimate), the e-invoice
--                            discount per bill by region, measured on the latest complete month's bills,
--                            and printing, which has no value.
--   FCT_PAPER_SWITCH_TEST    the share of the customers on paper who were on electronic invoices a
--                            year on, by readiness: learned on October 2024 to October 2025, tested on
--                            October 2025 to October 2026.
--   FCT_PAPER_BILL_CUSTOMER  one row per customer on paper at the end of the data: its paper bills in
--                            the 12 complete months to it, whether it can take electronic invoices,
--                            the postage against the discount, the chance it moves within a year as
--                            things stand, and what to do.
-- A customer takes electronic invoices by e-mail or in the customer area and App Snow, so it needs an
-- e-mail or the app: SID holds the e-mail on the golden record (2o) and sees the app in the customer's
-- app sessions, biometrics and network sign-in, both as they stand at the end of the data. Business
-- bills carry no e-invoice discount, so moving a business customer saves its postage whole. A
-- residential customer gets a discount on every electronic bill that is larger than the postage, so
-- moving it pays only when printing and the envelope cost more than the difference
-- (BREAK_EVEN_PRINT_EUR). Printing is not costed: there is no public price for it. The postage is
-- CTT's for a normalised letter up to 20 g among 10,000 or more a month sorted by postcode; the weight,
-- and the address a bill goes to (taken as the customer's), are estimates. Switching sped up from the
-- learning year to the test year, so the learned rates under-predict: the customers carry the test
-- year's rates as the pace to expect.
-- The check grades the readiness against the rule the data was built with (an e-mail or the app on the
-- day), the paper population and its bills against the deliveries the data holds, and that the learned
-- rates were tested on the next year.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- DIGITAL_SHIFT_INFO: the assumptions of the move to electronic invoices, one per row.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.DIGITAL_SHIFT_INFO (
    ASSUMPTION_ORDER NUMBER(2,0)  NOT NULL COMMENT 'Order to show them in',
    ASSUMPTION_CODE  VARCHAR      NOT NULL COMMENT 'Code, e.g. POSTAGE_ZONE_A',
    ASSUMPTION       VARCHAR      NOT NULL COMMENT 'What is assumed',
    VALUE            NUMBER(14,6) COMMENT 'Its value; NULL for a rule with no number, or where no source was verified and the results are break-evens',
    UNIT             VARCHAR      COMMENT 'Unit of the value',
    SOURCE           VARCHAR      NOT NULL COMMENT 'Where the value comes from (SID, or the price list cited), or why there is none',
    IS_ESTIMATE      BOOLEAN      COMMENT 'TRUE for a value from outside SID or an assumption SID cannot confirm, FALSE for a value measured in SID; NULL with no value',
    CONSTRAINT PK_DIGITAL_SHIFT_INFO PRIMARY KEY (ASSUMPTION_CODE) RELY
) COMMENT = 'Paper bills to electronic invoices: its assumptions, one a row: the bills counted, CTT''s 2026 postage (Zona A''s postcodes estimated), the e-invoice discount measured on the bills; printing has no value'
AS
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE) AS SNAP, MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_COMPLETE FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), d AS (
    -- the discount line of each residential electronic bill of the month (one per bill), before VAT
    SELECT c.REGION, -SUM(b.AMOUNT_EUR) / NULLIF(COUNT_IF(b.ALLOCATION_N = 1), 0) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE b
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = b.CUSTOMER_ID
    WHERE b.BILL_MONTH = (SELECT LAST_COMPLETE FROM cal) AND NOT b.IS_VAT AND b.LINE_TYPE_CODE = 'RS-DESC'
      AND b.DESCRIPTION = 'Desconto fatura eletrónica' AND NOT c.IS_BUSINESS
    GROUP BY 1
), biz AS (
    -- the discount lines on the business bills of the month: there are none
    SELECT COALESCE(-SUM(b.AMOUNT_EUR) / NULLIF(COUNT_IF(b.ALLOCATION_N = 1), 0), 0) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE b
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = b.CUSTOMER_ID
    WHERE b.BILL_MONTH = (SELECT LAST_COMPLETE FROM cal) AND NOT b.IS_VAT AND b.LINE_TYPE_CODE = 'RS-DESC'
      AND b.DESCRIPTION = 'Desconto fatura eletrónica' AND c.IS_BUSINESS
)
SELECT 1, 'BILL_MONTHS', 'Faturas em papel contadas: as emitidas nos 12 meses completos até ao fim dos dados', 12, 'meses',
       'De ' || TO_VARCHAR(DATEADD(month, -11, cal.LAST_COMPLETE), 'YYYY-MM') || ' a ' || TO_VARCHAR(cal.LAST_COMPLETE, 'YYYY-MM')
         || ', pelo mês de emissão (FCT_BILL_DELIVERY); quem está em papel lê-se a ' || TO_VARCHAR(cal.SNAP, 'YYYY-MM-DD'), FALSE
FROM cal
UNION ALL
SELECT 2, 'POSTAGE_ZONE_A', 'Porte de uma fatura em papel para a Zona A (Grande Lisboa e Grande Porto)', 0.431, 'EUR por fatura',
       'CTT Correios de Portugal, Preçário CTT 2026, Preços de quantidade especiais, Serviço nacional, Correio Normal, carta normalizada até 20 g (p. 4): '
         || 'https://www.ctt.pt/application/themes/pdfs/tarifario_2026_MSV4_16_01.pdf', TRUE
UNION ALL
SELECT 3, 'POSTAGE_ZONE_B', 'Porte de uma fatura em papel para a Zona B (o resto do país)', 0.550, 'EUR por fatura',
       'CTT Correios de Portugal, Preçário CTT 2026, Preços de quantidade especiais, Serviço nacional, Correio Normal, carta normalizada até 20 g (p. 4): '
         || 'https://www.ctt.pt/application/themes/pdfs/tarifario_2026_MSV4_16_01.pdf', TRUE
UNION ALL
SELECT 4, 'ZONE_A_POSTCODES', 'Códigos postais tomados como Zona A: 1000-1990, 2600-2950 e 4000-4475', NULL, 'CP4',
       'Estimativa: os CTT detalham a Zona A num anexo que o preçário não inclui; tomam-se a Grande Lisboa e o Grande Porto como o mesmo '
         || 'preçário os dá para o correio publicitário (Zona 1, p. 34)', TRUE
UNION ALL
SELECT 5, 'LETTER', 'Cada fatura é uma carta normalizada até 20 g, enviada para a morada do cliente, entre 10 000 ou mais cartas por mês '
         || 'separadas por zona e código postal, aos preços de 2026 em todos os meses', NULL, NULL,
       'Pressuposto: o SID não regista o peso de uma fatura nem a morada para onde vai, e o preço exige esse volume e essa separação', TRUE
UNION ALL
SELECT 5 + o.N, 'DISCOUNT_' || o.CODE, 'Desconto fatura eletrónica numa fatura residencial ' || o.WHERE_ || ', sem IVA', ROUND(MAX(d.EUR), 4), 'EUR por fatura',
       'Linhas Desconto fatura eletrónica das faturas residenciais de ' || TO_VARCHAR(ANY_VALUE(cal.LAST_COMPLETE), 'YYYY-MM') || ' (FCT_BILL_LINE)', FALSE
FROM (SELECT 1 AS N, 'CONTINENTE' AS CODE, 'do Continente' AS WHERE_, 'Continente' AS REGION UNION ALL SELECT 2, 'MADEIRA', 'da Madeira', 'Madeira'
      UNION ALL SELECT 3, 'ACORES', 'dos Açores', 'Açores') o
LEFT JOIN d ON d.REGION = o.REGION
CROSS JOIN cal
GROUP BY o.N, o.CODE, o.WHERE_
UNION ALL
SELECT 9, 'DISCOUNT_BUSINESS', 'Desconto fatura eletrónica numa fatura empresarial: mudar um cliente empresarial poupa o porte por inteiro', ROUND(biz.EUR, 4), 'EUR por fatura',
       'Linhas Desconto fatura eletrónica das faturas empresariais de ' || TO_VARCHAR(cal.LAST_COMPLETE, 'YYYY-MM') || ' (FCT_BILL_LINE)', FALSE
FROM biz CROSS JOIN cal
UNION ALL
SELECT 10, 'PRINT_COST', 'Custo de impressão e envelope de uma fatura em papel', NULL, 'EUR por fatura',
       'Sem fonte verificada: não há preço público. Cada cliente mostra o seu ponto de equilíbrio (BREAK_EVEN_PRINT_EUR): o custo acima do qual mudá-lo poupa', NULL
UNION ALL
SELECT 11, 'SWITCH_PACE', 'Os clientes em papel mudam sozinhos ao ritmo do ano de teste, por prontidão', NULL, NULL,
       'FCT_PAPER_SWITCH_TEST (Teste): a mudança acelerou do ano de aprendizagem para o de teste, por isso as taxas aprendidas ficam aquém', TRUE;

-- -----------------------------------------------------------------------------
-- FCT_PAPER_SWITCH_TEST: who moved within a year, by readiness, learned on the first year of the data
-- and tested on the next.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_PAPER_SWITCH_TEST (
    COHORT               VARCHAR      NOT NULL COMMENT 'Aprendizagem (on paper at the end of October 2024, read at the end of October 2025) or Teste (October 2025 to October 2026)',
    COHORT_MONTH         DATE         NOT NULL COMMENT 'Month whose snapshot the customers were on paper on',
    OUTCOME_MONTH        DATE         NOT NULL COMMENT 'Month whose snapshot, a year on, tells whether they moved',
    READINESS            VARCHAR      NOT NULL COMMENT 'E-mail e app, Só e-mail, Só app or Sem e-mail nem app, as SID knows them at the end of the data',
    ON_PAPER             NUMBER(9,0)  NOT NULL COMMENT 'Customers on paper bills on the cohort''s snapshot',
    STILL_ACTIVE         NUMBER(9,0)  NOT NULL COMMENT 'Of them, still customers a year on',
    SWITCHED             NUMBER(9,0)  NOT NULL COMMENT 'Of those, on electronic invoices a year on',
    SWITCH_RATE          NUMBER(7,6)  COMMENT 'Switched over still active',
    LEARNED_RATE         NUMBER(7,6)  COMMENT 'For the test: the same band''s rate in the learning year',
    PREDICTED_SWITCHES   NUMBER(10,1) COMMENT 'For the test: the still active at the learned rate',
    PREDICTION_ERROR_PCT NUMBER(8,4)  COMMENT 'For the test: predicted over switched, minus one (a decimal)',
    CONSTRAINT PK_FCT_PAPER_SWITCH_TEST PRIMARY KEY (COHORT, READINESS) RELY
) COMMENT = 'Paper bills to electronic invoices: the share of customers on paper who moved within a year, by readiness, learned on 2024-25 and tested on 2025-26'
AS
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), cohorts AS (
    SELECT 'Aprendizagem' AS COHORT, FIRST_MONTH AS COHORT_MONTH FROM cal
    UNION ALL
    SELECT 'Teste', DATEADD(month, 12, FIRST_MONTH) FROM cal
), app AS (
    SELECT CUSTOMER_ID FROM SID_ANALYTICS.SEMANTIC.FCT_DIGITAL_CUSTOMER_MONTH WHERE APP_SESSIONS > 0
    UNION
    SELECT CUSTOMER_ID FROM SID_ANALYTICS.SEMANTIC.FCT_DIGITAL_ACCOUNT
    WHERE CUSTOMER_ID IS NOT NULL AND (COALESCE(HAS_BIOMETRICS, FALSE) OR COALESCE(HAS_NETWORK_SIGN_IN, FALSE))
), c AS (
    SELECT k.COHORT, k.COHORT_MONTH, n.IS_ACTIVE_AT_END AS ACTIVE_ON, n.INVOICE_DELIVERY AS DELIVERY_ON,
           COALESCE(g.EMAIL_STATUS, 'Em falta') <> 'Em falta' AS HAS_EMAIL, a.CUSTOMER_ID IS NOT NULL AS HAS_APP
    FROM cohorts k
    JOIN SID_ANALYTICS.SEMANTIC.FCT_DIGITAL_CUSTOMER_MONTH d
      ON d.MONTH_START = k.COHORT_MONTH AND d.IS_ACTIVE_AT_END AND d.INVOICE_DELIVERY = 'Papel'
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_DIGITAL_CUSTOMER_MONTH n ON n.CUSTOMER_ID = d.CUSTOMER_ID AND n.MONTH_START = DATEADD(month, 12, k.COHORT_MONTH)
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_GOLDEN_RECORD g ON g.CUSTOMER_ID = d.CUSTOMER_ID
    LEFT JOIN app a ON a.CUSTOMER_ID = d.CUSTOMER_ID
), b AS (
    SELECT COHORT, COHORT_MONTH,
           CASE WHEN HAS_EMAIL AND HAS_APP THEN 'E-mail e app' WHEN HAS_EMAIL THEN 'Só e-mail' WHEN HAS_APP THEN 'Só app' ELSE 'Sem e-mail nem app' END AS READINESS,
           COUNT(*) AS ON_PAPER, COUNT_IF(ACTIVE_ON) AS STILL_ACTIVE, COUNT_IF(ACTIVE_ON AND DELIVERY_ON = 'Eletrónica') AS SWITCHED
    FROM c GROUP BY 1, 2, 3
)
SELECT b.COHORT, b.COHORT_MONTH, DATEADD(month, 12, b.COHORT_MONTH), b.READINESS, b.ON_PAPER, b.STILL_ACTIVE, b.SWITCHED,
       b.SWITCHED / NULLIF(b.STILL_ACTIVE, 0),
       IFF(b.COHORT = 'Teste', l.SWITCHED / NULLIF(l.STILL_ACTIVE, 0), NULL),
       IFF(b.COHORT = 'Teste', ROUND(b.STILL_ACTIVE * l.SWITCHED / NULLIF(l.STILL_ACTIVE, 0), 1), NULL),
       IFF(b.COHORT = 'Teste', b.STILL_ACTIVE * l.SWITCHED / NULLIF(l.STILL_ACTIVE, 0) / NULLIF(b.SWITCHED, 0) - 1, NULL)
FROM b
LEFT JOIN b l ON l.COHORT = 'Aprendizagem' AND l.READINESS = b.READINESS;

-- -----------------------------------------------------------------------------
-- FCT_PAPER_BILL_CUSTOMER: each customer on paper at the end of the data, what its paper bills cost
-- and what to do.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_PAPER_BILL_CUSTOMER (
    CUSTOMER_ID          NUMBER(38,0) NOT NULL COMMENT 'Customer on paper bills at the end of the data (DIM_CUSTOMER)',
    CUSTOMER_NUMBER      VARCHAR      NOT NULL COMMENT 'Customer number',
    SEGMENT_CODE         VARCHAR      NOT NULL COMMENT 'Segment code, e.g. RES_BUNDLE, SME',
    SEGMENT              VARCHAR      NOT NULL COMMENT 'Segment, e.g. Residencial - pacotes fixos',
    IS_BUSINESS          BOOLEAN      NOT NULL COMMENT 'A business customer: its bills carry no e-invoice discount',
    REGION               VARCHAR      COMMENT 'Continente, Madeira or Açores',
    DISTRICT             VARCHAR      COMMENT 'District of its address',
    AGE_BAND             VARCHAR      COMMENT 'Age of a person at the end of the data: 18-24, 25-34, 35-44, 45-54, 55-64, 65-74 or 75+; NULL for an organisation',
    PAPER_BILLS_12M      NUMBER(6,0)  NOT NULL COMMENT 'Paper bills issued to it in the 12 complete months to the end of the data',
    HAS_EMAIL            BOOLEAN      NOT NULL COMMENT 'SID holds an e-mail for it (golden record, not Em falta)',
    HAS_APP              BOOLEAN      NOT NULL COMMENT 'SID has seen it in the App Snow: app sessions, biometrics or network sign-in',
    HAS_ACCOUNT          BOOLEAN      NOT NULL COMMENT 'A customer-area or App Snow account open at the end of the data (not enough by itself: it needs the app or an e-mail)',
    READINESS            VARCHAR      NOT NULL COMMENT 'E-mail e app, Só e-mail, Só app or Sem e-mail nem app',
    CAN_SWITCH           BOOLEAN      NOT NULL COMMENT 'It can take electronic invoices now: by e-mail, or in the app',
    SWITCH_RATE_12M      NUMBER(7,6)  NOT NULL COMMENT 'Chance it moves within a year as things stand: its readiness band''s rate in the latest year (FCT_PAPER_SWITCH_TEST, Teste)',
    POSTAGE_ZONE         VARCHAR      NOT NULL COMMENT 'Zona A (Lisbon and Porto, from the postcode: an estimate) or Zona B',
    POSTAGE_EUR_BILL     NUMBER(6,3)  NOT NULL COMMENT 'CTT postage for one bill (DIGITAL_SHIFT_INFO), EUR',
    POSTAGE_12M_EUR      NUMBER(10,2) NOT NULL COMMENT 'Postage of its paper bills in the 12 months, at 2026 prices, EUR',
    DISCOUNT_EUR_BILL    NUMBER(6,4)  NOT NULL COMMENT 'E-invoice discount it would get on each bill, before VAT: its region''s, as measured on the bills; 0 for business',
    DISCOUNT_12M_EUR     NUMBER(10,2) NOT NULL COMMENT 'That discount on as many bills, EUR',
    NET_SAVING_12M_EUR   NUMBER(10,2) NOT NULL COMMENT 'Postage saved less discount given, a year, before printing, EUR: negative when the discount costs more',
    BREAK_EVEN_PRINT_EUR NUMBER(6,4)  NOT NULL COMMENT 'Printing and envelope cost per bill above which moving it saves money, EUR; 0 when the postage alone pays',
    ACTION               VARCHAR      NOT NULL COMMENT 'Convidar (it can move, and the postage alone pays), Depende do custo de impressão (it pays only if printing costs more than BREAK_EVEN_PRINT_EUR) or Pedir e-mail ou app (it cannot move yet)',
    CONSTRAINT PK_FCT_PAPER_BILL_CUSTOMER PRIMARY KEY (CUSTOMER_ID) RELY
) COMMENT = 'Paper bills to electronic invoices: each customer on paper at the end of the data, its paper bills, whether it can move, the postage against the e-invoice discount, and what to do'
AS
WITH info AS (
    -- the 12 complete months of bills, and the postage and discounts of DIGITAL_SHIFT_INFO
    SELECT DATEADD(month, -11, ANY_VALUE(m.LAST_COMPLETE)) AS BILLS_FROM, ANY_VALUE(m.LAST_COMPLETE) AS BILLS_TO,
           MAX(IFF(i.ASSUMPTION_CODE = 'POSTAGE_ZONE_A', i.VALUE, NULL)) AS POSTAGE_ZONE_A_EUR, MAX(IFF(i.ASSUMPTION_CODE = 'POSTAGE_ZONE_B', i.VALUE, NULL)) AS POSTAGE_ZONE_B_EUR,
           MAX(IFF(i.ASSUMPTION_CODE = 'DISCOUNT_CONTINENTE', i.VALUE, NULL)) AS DISCOUNT_CONTINENTE_EUR,
           MAX(IFF(i.ASSUMPTION_CODE = 'DISCOUNT_MADEIRA', i.VALUE, NULL)) AS DISCOUNT_MADEIRA_EUR,
           MAX(IFF(i.ASSUMPTION_CODE = 'DISCOUNT_ACORES', i.VALUE, NULL)) AS DISCOUNT_ACORES_EUR
    FROM SID_ANALYTICS.SEMANTIC.DIGITAL_SHIFT_INFO i
    CROSS JOIN (SELECT MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_COMPLETE FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH) m
), last_month AS (
    SELECT MAX(MONTH_START) AS M FROM SID_ANALYTICS.SEMANTIC.FCT_DIGITAL_CUSTOMER_MONTH
), paper AS (
    SELECT d.CUSTOMER_ID, d.HAS_ACCOUNT, d.AGE_BAND
    FROM SID_ANALYTICS.SEMANTIC.FCT_DIGITAL_CUSTOMER_MONTH d JOIN last_month l ON l.M = d.MONTH_START
    WHERE d.IS_ACTIVE_AT_END AND d.INVOICE_DELIVERY = 'Papel'
), app AS (
    SELECT CUSTOMER_ID FROM SID_ANALYTICS.SEMANTIC.FCT_DIGITAL_CUSTOMER_MONTH WHERE APP_SESSIONS > 0
    UNION
    SELECT CUSTOMER_ID FROM SID_ANALYTICS.SEMANTIC.FCT_DIGITAL_ACCOUNT
    WHERE CUSTOMER_ID IS NOT NULL AND (COALESCE(HAS_BIOMETRICS, FALSE) OR COALESCE(HAS_NETWORK_SIGN_IN, FALSE))
), bills AS (
    SELECT b.CUSTOMER_ID, COUNT(*) AS N
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_DELIVERY b CROSS JOIN info
    WHERE b.MEDIUM = 'Papel' AND b.ISSUE_MONTH BETWEEN info.BILLS_FROM AND info.BILLS_TO
    GROUP BY 1
), rate AS (
    SELECT READINESS, SWITCH_RATE FROM SID_ANALYTICS.SEMANTIC.FCT_PAPER_SWITCH_TEST WHERE COHORT = 'Teste'
), x AS (
    SELECT p.CUSTOMER_ID, c.CUSTOMER_NUMBER, c.SEGMENT_CODE, c.SEGMENT, c.IS_BUSINESS, c.REGION, c.DISTRICT, p.AGE_BAND, p.HAS_ACCOUNT,
           COALESCE(b.N, 0) AS BILLS, COALESCE(g.EMAIL_STATUS, 'Em falta') <> 'Em falta' AS HAS_EMAIL, a.CUSTOMER_ID IS NOT NULL AS HAS_APP,
           TRY_TO_NUMBER(LEFT(c.POSTAL_CODE_PREFIX, 4)) AS CP4,
           IFF(CP4 BETWEEN 1000 AND 1990 OR CP4 BETWEEN 2600 AND 2950 OR CP4 BETWEEN 4000 AND 4475, 'Zona A', 'Zona B') AS ZONE,
           IFF(ZONE = 'Zona A', info.POSTAGE_ZONE_A_EUR, info.POSTAGE_ZONE_B_EUR) AS POSTAGE,
           IFF(c.IS_BUSINESS, 0, DECODE(c.REGION, 'Madeira', info.DISCOUNT_MADEIRA_EUR, 'Açores', info.DISCOUNT_ACORES_EUR, info.DISCOUNT_CONTINENTE_EUR)) AS DISCOUNT
    FROM paper p
    CROSS JOIN info
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = p.CUSTOMER_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_GOLDEN_RECORD g ON g.CUSTOMER_ID = p.CUSTOMER_ID
    LEFT JOIN app a ON a.CUSTOMER_ID = p.CUSTOMER_ID
    LEFT JOIN bills b ON b.CUSTOMER_ID = p.CUSTOMER_ID
), y AS (
    SELECT x.*, CASE WHEN HAS_EMAIL AND HAS_APP THEN 'E-mail e app' WHEN HAS_EMAIL THEN 'Só e-mail' WHEN HAS_APP THEN 'Só app' ELSE 'Sem e-mail nem app' END AS READINESS
    FROM x
)
SELECT y.CUSTOMER_ID, y.CUSTOMER_NUMBER, y.SEGMENT_CODE, y.SEGMENT, y.IS_BUSINESS, y.REGION, y.DISTRICT, y.AGE_BAND, y.BILLS,
       y.HAS_EMAIL, y.HAS_APP, y.HAS_ACCOUNT, y.READINESS, y.HAS_EMAIL OR y.HAS_APP, COALESCE(r.SWITCH_RATE, 0),
       y.ZONE, y.POSTAGE, ROUND(y.BILLS * y.POSTAGE, 2), y.DISCOUNT, ROUND(y.BILLS * y.DISCOUNT, 2),
       ROUND(y.BILLS * y.POSTAGE, 2) - ROUND(y.BILLS * y.DISCOUNT, 2), GREATEST(y.DISCOUNT - y.POSTAGE, 0),
       CASE WHEN NOT (y.HAS_EMAIL OR y.HAS_APP) THEN 'Pedir e-mail ou app'
            WHEN y.DISCOUNT <= y.POSTAGE THEN 'Convidar'
            ELSE 'Depende do custo de impressão' END
FROM y
LEFT JOIN rate r ON r.READINESS = y.READINESS;
