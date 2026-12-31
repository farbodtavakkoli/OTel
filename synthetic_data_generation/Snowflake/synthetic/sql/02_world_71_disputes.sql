-- =============================================================================
-- SnowTelco world model, part 7b: billing errors and contested bills.
-- A small share of bills carry a genuine error (one more month billed after the contract
-- ended, a discount left off, a monthly fee billed twice: about 0.08% of bills, est.), and
-- customers also contest correct charges (roaming outside the EU, extra data packs, the
-- first bill after a price update, no credit for an outage under 24 h). Each contestation
-- is answered in working days (W_CAL.OFFICE_IDX): upheld, partly upheld or rejected. The
-- credit goes on the next bill as an adjustment of the contested line, or on a credit note
-- (NC series, numbered without gaps per year) when the customer has left. Some are made in
-- writing (e-mail or the complaints book), directly or after the answer; a written
-- contestation before the suspension date holds collections (Lei 16/2022, art. 128.º,
-- 02_world_72_collections). The complaints themselves are built in 02_world_91.
-- Runs right after 02_world_70, which rebuilds W_BILL and W_CHARGE.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- -----------------------------------------------------------------------------
-- Billing errors (W_BILLING_ERROR: the ledger of what went wrong on which bill).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_BILLING_ERROR AS
WITH pos AS (
  -- The bill run after the leaving month still charges the main subscription's fee, at its
  -- last price (2.5% of postpaid contract ends, est.).
  SELECT 'POS_CESSACAO'::VARCHAR AS KIND, a.ACCOUNT_N * 1000 + m.MONTH_IDX AS BILL_N, a.ACCOUNT_N, s.CUST_N, s.SUB_N,
         m.MONTH_START, m.MONTH_IDX, DATEADD(day, (a.BILL_CYCLE - 1) * 7, DATEADD(month, 1, m.MONTH_START)) AS BILL_DATE,
         o.NAME::VARCHAR AS DESCRIPTION, ROUND(p.MONTHLY_NET_EUR, 2)::FLOAT AS WRONG_NET, p.VALID_FROM AS PRICE_FROM,
         NULL::NUMBER AS SOURCE_CHARGE_N
  FROM W_SUBSCRIPTION s
  JOIN W_CUST_LIFE cl ON cl.CUST_N = s.CUST_N AND cl.CHURN_DATE = s.END_DATE
  JOIN W_CUSTOMER c ON c.CUST_N = s.CUST_N
  JOIN W_SUB_ACCOUNT sa ON sa.SUB_N = s.SUB_N
  JOIN W_ACCOUNT a ON a.ACCOUNT_N = sa.ACCOUNT_N
  JOIN W_MONTH m ON m.MONTH_START = DATEADD(month, 1, DATE_TRUNC(month, s.END_DATE))
  JOIN CAT_OFFER o ON o.OFFER_CODE = s.OFFER_CODE
  JOIN CAT_PRICE p ON p.OFFER_CODE = s.OFFER_CODE AND s.END_DATE BETWEEN p.VALID_FROM AND COALESCE(p.VALID_TO, '9999-12-31')
  LEFT JOIN W_BILL b ON b.BILL_N = a.ACCOUNT_N * 1000 + m.MONTH_IDX
  WHERE s.LINE_K = 0 AND c.CUST_TYPE <> 'RES_PREPAID' AND NOT c.IS_SUBSCRIPTION_FRAUD
    AND cl.CHURN_REASON IN ('Mudança de operador', 'Aumento de preço', 'Mudança de residência', 'Qualidade de serviço')
    AND SYN_U(s.SUB_N, 'erpos') < 0.025 AND b.BILL_N IS NULL
    AND DATEADD(day, (a.BILL_CYCLE - 1) * 7, DATEADD(month, 1, m.MONTH_START)) <= (SELECT END_DATE FROM W_PARAM)
  QUALIFY ROW_NUMBER() OVER (PARTITION BY a.ACCOUNT_N, m.MONTH_IDX ORDER BY s.SUB_N) = 1
), issued AS (
  -- Errors only show on bills the customer receives (net above zero, so they are issued).
  SELECT BILL_N FROM W_CHARGE
  WHERE BILL_N IN (SELECT BILL_N FROM W_CHARGE
                   WHERE (CHARGE_TYPE = 'DESCONTO' AND DESCRIPTION <> 'Desconto fatura eletrónica' AND SYN_U(CHARGE_N, 'erdesc') < 0.0005)
                      OR (CHARGE_TYPE = 'RECORRENTE' AND SYN_U(CHARGE_N, 'erdup') < 0.0003))
  GROUP BY 1 HAVING SUM((AMOUNT_NET)::NUMBER(38,12))::FLOAT > 0.5
), dsc AS (
  -- A loyalty or retention discount the bill run left off (0.05% of discount lines, est.; the
  -- e-invoice discount comes from the billing account's flag and is never left off).
  SELECT 'DESCONTO_EM_FALTA', ch.BILL_N, b.ACCOUNT_N, b.CUST_N, ch.SUB_N, b.MONTH_START, b.MONTH_IDX, b.BILL_DATE,
         ch.DESCRIPTION, -ch.AMOUNT_NET, NULL::DATE, ch.CHARGE_N
  FROM W_CHARGE ch JOIN W_BILL b ON b.BILL_N = ch.BILL_N JOIN W_CUSTOMER c ON c.CUST_N = b.CUST_N
  WHERE ch.CHARGE_TYPE = 'DESCONTO' AND ch.DESCRIPTION <> 'Desconto fatura eletrónica' AND ch.AMOUNT_NET < 0
    AND NOT c.IS_SUBSCRIPTION_FRAUD AND SYN_U(ch.CHARGE_N, 'erdesc') < 0.0005
    AND ch.BILL_N IN (SELECT BILL_N FROM issued)
  QUALIFY ROW_NUMBER() OVER (PARTITION BY ch.BILL_N ORDER BY ch.CHARGE_N) = 1
), dup AS (
  -- The main monthly fee billed twice on the same bill (0.03% of main fee lines, est.).
  SELECT 'MENSALIDADE_DUPLICADA', ch.BILL_N, b.ACCOUNT_N, b.CUST_N, ch.SUB_N, b.MONTH_START, b.MONTH_IDX, b.BILL_DATE,
         ch.DESCRIPTION, ch.AMOUNT_NET, ch.PRICE_FROM, ch.CHARGE_N
  FROM W_CHARGE ch JOIN W_BILL b ON b.BILL_N = ch.BILL_N JOIN W_CUSTOMER c ON c.CUST_N = b.CUST_N
  WHERE ch.CHARGE_TYPE = 'RECORRENTE' AND ch.ADDON_LINE_N IS NULL AND ch.AMOUNT_NET > 0 AND NOT c.IS_SUBSCRIPTION_FRAUD
    AND SYN_U(ch.CHARGE_N, 'erdup') < 0.0003 AND ch.BILL_N IN (SELECT BILL_N FROM issued)
  QUALIFY ROW_NUMBER() OVER (PARTITION BY ch.BILL_N ORDER BY ch.CHARGE_N) = 1
)
SELECT ROW_NUMBER() OVER (ORDER BY x.KIND, x.BILL_N) AS ERROR_N, x.*, NULL::NUMBER AS CHARGE_N
FROM (SELECT * FROM pos
      UNION ALL SELECT * FROM dsc
      UNION ALL SELECT * FROM dup WHERE BILL_N NOT IN (SELECT BILL_N FROM dsc)) x;

-- The wrong line on each bill: the extra fee line the error adds (a new key after the
-- existing lines), or the fee billed at full price because its discount is missing.
UPDATE W_BILLING_ERROR e SET CHARGE_N = x.N
FROM (SELECT ERROR_N, (SELECT MAX(CHARGE_N) FROM W_CHARGE) + ROW_NUMBER() OVER (ORDER BY ERROR_N) AS N
      FROM W_BILLING_ERROR WHERE KIND IN ('POS_CESSACAO', 'MENSALIDADE_DUPLICADA')) x
WHERE x.ERROR_N = e.ERROR_N;

UPDATE W_BILLING_ERROR e SET CHARGE_N = r.CHARGE_N
FROM (SELECT ch.BILL_N, ch.SUB_N, MIN(ch.CHARGE_N) AS CHARGE_N
      FROM W_CHARGE ch
      WHERE ch.CHARGE_TYPE = 'RECORRENTE' AND ch.ADDON_LINE_N IS NULL
        AND ch.BILL_N IN (SELECT BILL_N FROM W_BILLING_ERROR WHERE KIND = 'DESCONTO_EM_FALTA')
      GROUP BY 1, 2) r
WHERE e.KIND = 'DESCONTO_EM_FALTA' AND r.BILL_N = e.BILL_N AND r.SUB_N = e.SUB_N;

-- Apply them: the bill runs that should not have happened, the extra fee lines, and the
-- discount lines that were never written (the invoice lines after them move up).
INSERT INTO W_BILL (BILL_N, ACCOUNT_N, CUST_N, MONTH_START, MONTH_IDX, BILL_DATE, DUE_DATE, INVOICE_NO)
SELECT BILL_N, ACCOUNT_N, CUST_N, MONTH_START, MONTH_IDX, BILL_DATE, DATEADD(day, 20, BILL_DATE), NULL
FROM W_BILLING_ERROR WHERE KIND = 'POS_CESSACAO';

INSERT INTO W_CHARGE (CHARGE_N, INVOICE_LINE, BILL_N, SUB_N, CHARGE_TYPE, DESCRIPTION, AMOUNT_NET, PRICE_FROM, ADDON_LINE_N)
SELECT e.CHARGE_N, COALESCE(l.LAST_LINE, 0) + 1, e.BILL_N, e.SUB_N, 'RECORRENTE', e.DESCRIPTION, e.WRONG_NET, e.PRICE_FROM, NULL
FROM W_BILLING_ERROR e
LEFT JOIN (SELECT BILL_N, MAX(INVOICE_LINE) AS LAST_LINE FROM W_CHARGE
           WHERE BILL_N IN (SELECT BILL_N FROM W_BILLING_ERROR) GROUP BY 1) l ON l.BILL_N = e.BILL_N
WHERE e.KIND IN ('POS_CESSACAO', 'MENSALIDADE_DUPLICADA');

DELETE FROM W_CHARGE WHERE CHARGE_N IN (SELECT SOURCE_CHARGE_N FROM W_BILLING_ERROR WHERE KIND = 'DESCONTO_EM_FALTA');

UPDATE W_CHARGE c SET INVOICE_LINE = r.LN
FROM (SELECT CHARGE_N, ROW_NUMBER() OVER (PARTITION BY BILL_N ORDER BY INVOICE_LINE) AS LN
      FROM W_CHARGE WHERE BILL_N IN (SELECT BILL_N FROM W_BILLING_ERROR WHERE KIND = 'DESCONTO_EM_FALTA')) r
WHERE r.CHARGE_N = c.CHARGE_N AND c.INVOICE_LINE <> r.LN;

-- -----------------------------------------------------------------------------
-- Written complaints SnowTelco gets in 2025, the calibration target here and in
-- 02_world_91: the NOS rate (ANACOM 2025: 6.2 written complaints per 1,000 customers)
-- times the average number of customers at the 2025 month ends, split by subject in
-- proportion to ANACOM's 2025 subject counts (ANACOM counts every subject a complaint
-- cites; here each complaint has one), keeping 3% each for portability and customer
-- service (est.).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_COMPLAINT_TARGET AS
WITH cust AS (
  SELECT AVG(N) AS AVG_CUSTOMERS FROM (
    SELECT m.MONTH_START, COUNT(*) AS N
    FROM W_MONTH m JOIN W_CUSTOMER c ON c.ACQ_DATE <= m.MONTH_END JOIN W_CUST_LIFE cl ON cl.CUST_N = c.CUST_N
    WHERE YEAR(m.MONTH_START) = 2025 AND COALESCE(cl.CHURN_DATE, '9999-12-31') > m.MONTH_END
    GROUP BY 1)
), rate AS (
  SELECT COALESCE(MAX(VALUE), 6.2) AS PER_1000 FROM REF_USAGE_BENCHMARK WHERE METRIC = 'complaints_per_1000_customers_nos' AND PERIOD = '2025'
), t AS (
  SELECT column1 AS TOPIC_K, column2::VARCHAR AS TOPIC, column3::VARCHAR AS METRIC, column4::FLOAT AS FIXED_SHARE FROM VALUES
    (10, 'Faturação', 'complaints_topic_billing', NULL), (11, 'Avarias', 'complaints_topic_service_faults', NULL),
    (12, 'Contratação', 'complaints_topic_contracting', NULL), (13, 'Assistência técnica', 'complaints_topic_technical_assistance', NULL),
    (14, 'Cessação do contrato', 'complaints_topic_cancellation', NULL), (15, 'Portabilidade', NULL, 0.03), (16, 'Atendimento', NULL, 0.03)
), b AS (
  SELECT t.*, bm.VALUE AS MENTIONS, (SUM((bm.VALUE)::NUMBER(38,12)) OVER ())::FLOAT AS ALL_MENTIONS
  FROM t LEFT JOIN REF_USAGE_BENCHMARK bm ON bm.METRIC = t.METRIC AND bm.PERIOD = '2025'
)
SELECT b.TOPIC_K, b.TOPIC, COALESCE(b.FIXED_SHARE, 0.94 * b.MENTIONS / b.ALL_MENTIONS) AS SHARE, rate.PER_1000, cust.AVG_CUSTOMERS,
       rate.PER_1000 * cust.AVG_CUSTOMERS / 1000 * COALESCE(b.FIXED_SHARE, 0.94 * b.MENTIONS / b.ALL_MENTIONS) AS TARGET_2025
FROM b, rate, cust;

-- -----------------------------------------------------------------------------
-- Contested bills. Candidates: every billing error, and the correct charges customers
-- query most: roaming outside the EU of EUR 15+, three or more extra data packs, the first
-- bill after a price update (the increase), and a storm or blackout month with 12-24 h
-- without service, hence no art. 129.º credit on the next bill. The share that contests
-- (est.): 85% of bills after leaving, 45-90% of other errors (more for bigger amounts),
-- 2-8% of roaming lines, 3% of pack lines, 0.15% of price-update bills, 5% of those
-- outage months. One contestation per bill; it comes when the bill is read (2-17 days) or,
-- with direct debit, when the debit shows (18-27 days), between 09:00 and 21:00.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_DISPUTE AS
WITH cand AS (
  SELECT e.KIND, e.ERROR_N, e.BILL_N, e.CHARGE_N, e.SUB_N, e.WRONG_NET AS CONTESTED_NET,
         IFF(e.KIND = 'POS_CESSACAO', 0.85, 0.45 + 0.45 * LEAST(1, e.WRONG_NET / 25)) AS P
  FROM W_BILLING_ERROR e
  UNION ALL
  SELECT 'ROAMING', NULL, ch.BILL_N, ch.CHARGE_N, ch.SUB_N, ch.AMOUNT_NET, 0.02 + 0.06 * LEAST(1, ch.AMOUNT_NET / 60)
  FROM W_CHARGE ch WHERE ch.CHARGE_TYPE = 'USO_ROAMING' AND ch.AMOUNT_NET >= 15
  UNION ALL
  SELECT 'PACOTES_DADOS', NULL, ch.BILL_N, ch.CHARGE_N, ch.SUB_N, ch.AMOUNT_NET, 0.03
  FROM W_CHARGE ch WHERE ch.CHARGE_TYPE = 'USO_DADOS' AND ch.AMOUNT_NET >= 13.88
  UNION ALL
  SELECT 'ATUALIZACAO_PRECO', NULL, ch.BILL_N, ch.CHARGE_N, ch.SUB_N, ROUND(p.MONTHLY_NET_EUR - pp.MONTHLY_NET_EUR, 2), 0.0015
  FROM W_CHARGE ch
  JOIN W_BILL b ON b.BILL_N = ch.BILL_N
  JOIN W_SUBSCRIPTION s ON s.SUB_N = ch.SUB_N
  JOIN CAT_PRICE p ON p.OFFER_CODE = s.OFFER_CODE AND p.VALID_FROM = ch.PRICE_FROM AND p.VALID_FROM = b.MONTH_START
  JOIN CAT_PRICE pp ON pp.OFFER_CODE = p.OFFER_CODE AND pp.VALID_TO = DATEADD(day, -1, p.VALID_FROM)
  WHERE ch.CHARGE_TYPE = 'RECORRENTE' AND ch.ADDON_LINE_N IS NULL AND p.VALID_FROM IN ('2025-02-01', '2026-02-01')
    AND p.MONTHLY_NET_EUR > pp.MONTHLY_NET_EUR
  UNION ALL
  SELECT 'CREDITO_AVARIA', NULL, nb.BILL_N, NULL, s.SUB_N,
         ROUND(pr.MONTHLY_NET_EUR * dn.DOWN_MIN / (1440 * DAY(LAST_DAY(dn.MONTH_START))), 2), 0.05
  FROM W_SERVICE_DOWN_MONTH dn
  JOIN W_SUBSCRIPTION s ON s.CUST_N = dn.CUST_N AND s.LINE_K = 0
       AND s.START_DATE <= LAST_DAY(dn.MONTH_START) AND COALESCE(s.END_DATE, '9999-12-31') >= DATEADD(month, 1, dn.MONTH_START)
  JOIN W_SUB_ACCOUNT sa ON sa.SUB_N = s.SUB_N
  JOIN W_BILL nb ON nb.ACCOUNT_N = sa.ACCOUNT_N AND nb.MONTH_START = DATEADD(month, 1, dn.MONTH_START)
  JOIN CAT_PRICE pr ON pr.OFFER_CODE = s.OFFER_CODE
   AND GREATEST(s.START_DATE, dn.MONTH_START) BETWEEN pr.VALID_FROM AND COALESCE(pr.VALID_TO, '9999-12-31')
  WHERE dn.DOWN_MIN BETWEEN 720 AND 1440 AND dn.EVENT_KEY IS NOT NULL
  QUALIFY ROW_NUMBER() OVER (PARTITION BY dn.CUST_N, dn.MONTH_START ORDER BY s.START_DATE DESC, s.SUB_N) = 1
), bn AS (
  -- Only bills the customer received (net above zero) are contested, and none from the month a
  -- customer stopped paying (W_DEFAULT): they no longer deal with us.
  SELECT ch.BILL_N FROM W_CHARGE ch
  JOIN W_BILL b ON b.BILL_N = ch.BILL_N
  LEFT JOIN W_DEFAULT df ON df.CUST_N = b.CUST_N AND b.MONTH_START >= df.DEFAULT_MONTH
  WHERE ch.BILL_N IN (SELECT BILL_N FROM cand) AND df.CUST_N IS NULL
  GROUP BY 1 HAVING SUM((ch.AMOUNT_NET)::NUMBER(38,12))::FLOAT > 0
), pick AS (
  SELECT cand.*, COALESCE(cand.CHARGE_N, cand.BILL_N) AS K FROM cand
  WHERE SYN_U(COALESCE(cand.CHARGE_N, cand.BILL_N), 'dsp' || cand.KIND) < cand.P AND cand.BILL_N IN (SELECT BILL_N FROM bn)
  QUALIFY ROW_NUMBER() OVER (PARTITION BY cand.BILL_N ORDER BY IFF(cand.ERROR_N IS NULL, 1, 0), cand.CONTESTED_NET DESC, cand.KIND,
                                                            cand.CHARGE_N, cand.SUB_N, cand.ERROR_N) = 1
), o AS (
  SELECT pk.*, b.ACCOUNT_N, b.CUST_N, b.MONTH_START, b.BILL_DATE,
         DATEADD(minute, 540 + FLOOR(720 * SYN_U(pk.K, 'dspmin'))::INT,
                 DATEADD(day, IFF(c.PAYMENT_METHOD = 'DEBITO_DIRETO', 18 + FLOOR(10 * SYN_U(pk.K, 'dspday')),
                                  2 + FLOOR(16 * SYN_U(pk.K, 'dspday')))::INT, b.BILL_DATE)::TIMESTAMP_NTZ) AS OPENED_TS,
         -- Working days to the answer: median ~4, about 4% over 15 (est.).
         GREATEST(1, ROUND(EXP(1.4 + 0.75 * SYN_N(pk.K, 'dspwd'))))::INT AS DECISION_WD,
         SYN_U(pk.K, 'dspch') AS U_CH, SYN_U(pk.K, 'dspout') AS U_OUT,
         dg.APP_FROM, dg.APP_TO, dg.REG_DATE, dg.HAS_EMAIL, dg.FLOCO_FROM
  FROM pick pk JOIN W_BILL b ON b.BILL_N = pk.BILL_N JOIN W_CUSTOMER c ON c.CUST_N = b.CUST_N
  JOIN W_DIGITAL_ID dg ON dg.CUST_N = b.CUST_N
), oe AS (
  -- Who can contest how that day (02_world_45): the app, chat in the app or the customer
  -- area, an e-mail address, a shop (not Floco customers).
  SELECT o.*,
         COALESCE(o.APP_FROM <= o.OPENED_TS::DATE AND o.OPENED_TS::DATE < COALESCE(o.APP_TO, '9999-12-31'), FALSE) AS EL_APP,
         COALESCE(o.REG_DATE <= o.OPENED_TS::DATE AND o.OPENED_TS::DATE < COALESCE(o.APP_TO, '9999-12-31'), FALSE) AS EL_ACC,
         o.HAS_EMAIL AS EL_MAIL,
         NOT COALESCE(o.FLOCO_FROM <= o.OPENED_TS::DATE, FALSE) AS EL_SHOP
  FROM o
), sh AS (
  -- Share of contestations whose customer could use each channel, so the mix stays as it was.
  SELECT AVG(IFF(KIND <> 'POS_CESSACAO', EL_APP::INT, NULL)) AS S_APP, AVG(IFF(KIND <> 'POS_CESSACAO', EL_ACC::INT, NULL)) AS S_ACC,
         AVG(IFF(KIND <> 'POS_CESSACAO', EL_MAIL::INT, NULL)) AS S_MAIL, AVG(IFF(KIND <> 'POS_CESSACAO', EL_SHOP::INT, NULL)) AS S_SHOP,
         AVG(IFF(KIND = 'POS_CESSACAO', EL_MAIL::INT, NULL)) AS S_MAIL_POS, AVG(IFF(KIND = 'POS_CESSACAO', EL_SHOP::INT, NULL)) AS S_SHOP_POS
  FROM oe
), ot AS (
  -- Cumulative thresholds on U_CH: each channel only for customers who can use it, scaled by
  -- the share who can (est. mix: phone 46%, app 20%, shop 12%, e-mail 12%, chat 6%, book 4%;
  -- after leaving: phone 55%, e-mail 25%, shop 10%, book 10%, as the app has gone).
  SELECT oe.*,
         IFF(oe.KIND = 'POS_CESSACAO', 0, IFF(oe.EL_APP, 0.20 / sh.S_APP, 0)) AS T_APP,
         T_APP + IFF(oe.KIND = 'POS_CESSACAO', 0, IFF(oe.EL_ACC, 0.06 / sh.S_ACC, 0)) AS T_CHAT,
         T_CHAT + IFF(oe.EL_MAIL, IFF(oe.KIND = 'POS_CESSACAO', 0.25 / sh.S_MAIL_POS, 0.12 / sh.S_MAIL), 0) AS T_MAIL,
         T_MAIL + IFF(oe.EL_SHOP, IFF(oe.KIND = 'POS_CESSACAO', 0.10 / sh.S_SHOP_POS, 0.12 / sh.S_SHOP), 0) AS T_SHOP
  FROM oe CROSS JOIN sh
), d AS (
  SELECT o.*, k0.OFFICE_IDX AS OPEN_IDX,
         -- How the customer contests (thresholds above); a customer who has left no longer has the app.
         CASE WHEN o.U_CH >= IFF(o.KIND = 'POS_CESSACAO', 0.90, 0.96) THEN 'Livro de Reclamações'
              WHEN o.U_CH < o.T_APP THEN 'App Snow'
              WHEN o.U_CH < o.T_CHAT THEN 'Chat'
              WHEN o.U_CH < o.T_MAIL THEN 'E-mail'
              WHEN o.U_CH < o.T_SHOP THEN IFF(k0.IS_SHOP_CLOSED, 'Linha de apoio', 'Loja')
              ELSE 'Linha de apoio' END::VARCHAR AS CHANNEL,
         IFF(DATEADD(minute, 600 + FLOOR(480 * SYN_U(o.K, 'dspdm'))::INT, k1.D::TIMESTAMP_NTZ) < DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM)),
             DATEADD(minute, 600 + FLOOR(480 * SYN_U(o.K, 'dspdm'))::INT, k1.D::TIMESTAMP_NTZ), NULL) AS DECIDED_TS
  FROM ot o
  JOIN W_CAL k0 ON k0.D = o.OPENED_TS::DATE
  JOIN W_CAL k1 ON k1.OFFICE_IDX = k0.OFFICE_IDX + o.DECISION_WD AND k1.IS_OFFICE_DAY
  WHERE o.OPENED_TS < DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM))
), r AS (
  -- The answer (est.): errors are upheld (94%), partly upheld (3%, half credited) or wrongly
  -- rejected (3%); correct charges are rejected, sometimes with a goodwill credit (roaming 18%,
  -- half the line up to EUR 30; packs 25%, one pack; price update 8%, the month's increase;
  -- short outage 20%, its pro-rata fee).
  SELECT d.*,
         CASE WHEN d.DECIDED_TS IS NULL THEN NULL
              WHEN d.ERROR_N IS NOT NULL THEN CASE WHEN d.U_OUT < 0.94 THEN 'PROCEDENTE' WHEN d.U_OUT < 0.97 THEN 'PARCIAL' ELSE 'IMPROCEDENTE' END
              ELSE 'IMPROCEDENTE' END::VARCHAR AS OUTCOME,
         d.DECIDED_TS IS NOT NULL AND d.ERROR_N IS NULL
           AND d.U_OUT < CASE d.KIND WHEN 'ROAMING' THEN 0.18 WHEN 'PACOTES_DADOS' THEN 0.25 WHEN 'ATUALIZACAO_PRECO' THEN 0.08 ELSE 0.20 END AS GOODWILL
  FROM d
), c AS (
  SELECT r.*,
         CASE WHEN r.OUTCOME = 'PROCEDENTE' THEN r.CONTESTED_NET WHEN r.OUTCOME = 'PARCIAL' THEN ROUND(r.CONTESTED_NET / 2, 2)
              WHEN r.GOODWILL THEN CASE r.KIND WHEN 'ROAMING' THEN LEAST(30, ROUND(r.CONTESTED_NET / 2, 2)) WHEN 'PACOTES_DADOS' THEN 4.63
                                               ELSE r.CONTESTED_NET END
              ELSE 0 END AS CREDIT_NET,
         -- Going to the complaints book (base propensity, est., calibrated below): no answer
         -- after 15 working days 0.30; rejected 0.20 (0.06 with a goodwill credit); partly
         -- upheld 0.10; upheld 0.02; twice as likely for a customer billed after leaving.
         -- Waiting customers write 10-15 working days after contesting, others 1-20 days after the answer.
         IFF(r.CHANNEL = 'Livro de Reclamações', 0,
             (IFF(r.DECIDED_TS IS NULL OR r.DECISION_WD > 15, 0.30, 0)
              + CASE WHEN r.OUTCOME = 'IMPROCEDENTE' AND NOT r.GOODWILL THEN 0.20 WHEN r.OUTCOME = 'IMPROCEDENTE' THEN 0.06
                     WHEN r.OUTCOME = 'PARCIAL' THEN 0.10 WHEN r.OUTCOME = 'PROCEDENTE' THEN 0.02 ELSE 0 END)
             * IFF(r.KIND = 'POS_CESSACAO', 2, 1)) AS P_ESC0,
         IFF(r.DECIDED_TS IS NULL OR r.DECISION_WD > 15, ke.D, DATEADD(day, 1 + FLOOR(20 * SYN_U(r.K, 'dspescd'))::INT, r.DECIDED_TS::DATE)) AS ESC_DATE
  FROM r
  LEFT JOIN W_CAL ke ON ke.OFFICE_IDX = r.OPEN_IDX + 10 + FLOOR(6 * SYN_U(r.K, 'dspescw'))::INT AND ke.IS_OFFICE_DAY
), kf AS (
  -- Scale the propensities so that 2025 has the billing share of the complaint target.
  SELECT GREATEST(0, ((SELECT TARGET_2025 FROM W_COMPLAINT_TARGET WHERE TOPIC_K = 10)
                      - COUNT_IF(CHANNEL = 'Livro de Reclamações' AND KIND <> 'POS_CESSACAO' AND YEAR(OPENED_TS) = 2025))
                     / NULLIF(SUM(IFF(KIND <> 'POS_CESSACAO' AND YEAR(ESC_DATE) = 2025, P_ESC0, 0)), 0)) AS F
  FROM c
)
SELECT ROW_NUMBER() OVER (ORDER BY c.OPENED_TS, c.BILL_N) AS DISPUTE_N, c.KIND::VARCHAR AS KIND, c.ERROR_N, c.CUST_N, c.ACCOUNT_N,
       c.BILL_N, c.MONTH_START, c.CHARGE_N, c.SUB_N, c.CONTESTED_NET, c.OPENED_TS, c.CHANNEL, c.DECISION_WD, c.DECIDED_TS, c.OUTCOME,
       c.GOODWILL, c.CREDIT_NET,
       IFF(c.CREDIT_NET > 0, IFF(c.ERROR_N IS NOT NULL, 'AJUSTE', 'BONIFICACAO'), NULL)::VARCHAR AS CREDIT_KIND,
       IFF(SYN_U(c.K, 'dspesc') < LEAST(0.9, kf.F * c.P_ESC0) AND c.ESC_DATE <= (SELECT END_DATE FROM W_PARAM),
           DATEADD(minute, 480 + FLOOR(900 * SYN_U(c.K, 'dspescm'))::INT, c.ESC_DATE::TIMESTAMP_NTZ), NULL) AS ESCALATED_TS,
       IFF(c.CHANNEL IN ('E-mail', 'Livro de Reclamações'), c.OPENED_TS, ESCALATED_TS) AS WRITTEN_TS,
       c.CUST_N * 10000 + 9500 + ROW_NUMBER() OVER (PARTITION BY c.CUST_N ORDER BY c.OPENED_TS, c.BILL_N) - 1 AS CONTACT_N,
       kf.F AS ESC_FACTOR,
       NULL::VARCHAR AS CREDIT_VIA, NULL::NUMBER AS CREDIT_BILL_N, NULL::NUMBER AS CREDIT_CHARGE_N, NULL::NUMBER AS CN_N
FROM c, kf;

-- -----------------------------------------------------------------------------
-- Where each credit goes: on the account's next bill issued at least 2 days after the
-- answer (the bill run closes two days before the bill date, est.), if that bill stays
-- above EUR 0.50; else, and for every bill run after the customer left, on a credit note
-- 1-3 working days after the answer (refunded by transfer if the bill was paid). Credits
-- whose next bill or credit note falls after the end of the data are still pending.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_DISPUTE_CREDIT AS
WITH d AS (
  SELECT d.DISPUTE_N, d.KIND, d.CUST_N, d.ACCOUNT_N, d.BILL_N, d.MONTH_START, d.SUB_N, d.CHARGE_N, d.CREDIT_KIND, d.CREDIT_NET,
         d.DECIDED_TS, cl.CHURN_DATE
  FROM W_DISPUTE d JOIN W_CUST_LIFE cl ON cl.CUST_N = d.CUST_N
  WHERE d.CREDIT_NET > 0
), nb AS (
  SELECT d.DISPUTE_N, b.BILL_N AS NEXT_BILL_N
  FROM d JOIN W_BILL b ON b.ACCOUNT_N = d.ACCOUNT_N AND b.BILL_DATE >= DATEADD(day, 2, d.DECIDED_TS::DATE)
  WHERE d.KIND <> 'POS_CESSACAO'
    AND b.BILL_N NOT IN (SELECT BILL_N FROM W_BILLING_ERROR WHERE KIND = 'POS_CESSACAO')
  QUALIFY ROW_NUMBER() OVER (PARTITION BY d.DISPUTE_N ORDER BY b.BILL_DATE, b.BILL_N) = 1
), net AS (
  SELECT ch.BILL_N, SUM((ch.AMOUNT_NET)::NUMBER(38,12))::FLOAT AS NET FROM W_CHARGE ch WHERE ch.BILL_N IN (SELECT NEXT_BILL_N FROM nb) GROUP BY 1
), x AS (
  SELECT d.*, nb.NEXT_BILL_N, net.NET, (SUM((d.CREDIT_NET)::NUMBER(38,12)) OVER (PARTITION BY nb.NEXT_BILL_N))::FLOAT AS ALL_CREDITS
  FROM d LEFT JOIN nb ON nb.DISPUTE_N = d.DISPUTE_N LEFT JOIN net ON net.BILL_N = nb.NEXT_BILL_N
)
SELECT x.*,
       CASE WHEN x.KIND = 'POS_CESSACAO' THEN 'NOTA_CREDITO'
            WHEN x.NEXT_BILL_N IS NOT NULL AND x.NET - x.ALL_CREDITS >= 0.5 THEN 'FATURA'
            WHEN x.NEXT_BILL_N IS NOT NULL OR x.CHURN_DATE IS NOT NULL THEN 'NOTA_CREDITO'
            ELSE 'PENDENTE' END::VARCHAR AS VIA,
       NULL::NUMBER AS CREDIT_CHARGE_N, NULL::NUMBER AS CREDIT_LINE
FROM x;

UPDATE W_DISPUTE_CREDIT x SET CREDIT_CHARGE_N = n.CN, CREDIT_LINE = n.LN
FROM (SELECT x.DISPUTE_N,
             (SELECT MAX(CHARGE_N) FROM W_CHARGE) + ROW_NUMBER() OVER (ORDER BY x.NEXT_BILL_N, x.DISPUTE_N) AS CN,
             l.LAST_LINE + ROW_NUMBER() OVER (PARTITION BY x.NEXT_BILL_N ORDER BY x.DISPUTE_N) AS LN
      FROM W_DISPUTE_CREDIT x
      JOIN (SELECT BILL_N, MAX(INVOICE_LINE) AS LAST_LINE FROM W_CHARGE
            WHERE BILL_N IN (SELECT NEXT_BILL_N FROM W_DISPUTE_CREDIT WHERE VIA = 'FATURA') GROUP BY 1) l ON l.BILL_N = x.NEXT_BILL_N
      WHERE x.VIA = 'FATURA') n
WHERE n.DISPUTE_N = x.DISPUTE_N;

INSERT INTO W_CHARGE (CHARGE_N, INVOICE_LINE, BILL_N, SUB_N, CHARGE_TYPE, DESCRIPTION, AMOUNT_NET, PRICE_FROM, ADDON_LINE_N)
SELECT x.CREDIT_CHARGE_N, x.CREDIT_LINE, x.NEXT_BILL_N, x.SUB_N, x.CREDIT_KIND,
       CASE x.KIND WHEN 'MENSALIDADE_DUPLICADA' THEN 'Acerto de faturação: mensalidade cobrada em duplicado na fatura de '
                   WHEN 'DESCONTO_EM_FALTA' THEN 'Acerto de faturação: desconto não aplicado na fatura de '
                   WHEN 'ROAMING' THEN 'Bonificação: roaming fora da UE na fatura de '
                   WHEN 'PACOTES_DADOS' THEN 'Bonificação: pacote de dados adicional na fatura de '
                   WHEN 'ATUALIZACAO_PRECO' THEN 'Bonificação: atualização de preço na fatura de '
                   ELSE 'Bonificação: indisponibilidade do serviço inferior a 24 h, fatura de ' END
         || TO_VARCHAR(x.MONTH_START, 'MM/YYYY'),
       -x.CREDIT_NET, NULL, NULL
FROM W_DISPUTE_CREDIT x WHERE x.VIA = 'FATURA';

-- Credit notes (notas de crédito): own series, numbered without gaps per year in issue
-- order; they name the invoice they correct (Código do IVA, arts. 29.º and 36.º).
CREATE OR REPLACE TABLE W_CREDIT_NOTE AS
WITH c AS (
  SELECT x.DISPUTE_N, x.KIND, x.CUST_N, x.ACCOUNT_N, x.BILL_N, x.CREDIT_NET, t.VAT_RATE, k1.D AS ISSUE_DATE
  FROM W_DISPUTE_CREDIT x
  JOIN W_CUST_TRAIT t ON t.CUST_N = x.CUST_N
  JOIN W_CAL k0 ON k0.D = x.DECIDED_TS::DATE
  JOIN W_CAL k1 ON k1.OFFICE_IDX = k0.OFFICE_IDX + 1 + FLOOR(3 * SYN_U(x.DISPUTE_N, 'ncd'))::INT AND k1.IS_OFFICE_DAY
  WHERE x.VIA = 'NOTA_CREDITO'
)
SELECT ROW_NUMBER() OVER (ORDER BY c.ISSUE_DATE, c.DISPUTE_N) AS CN_N, c.*,
       -c.CREDIT_NET AS NET, ROUND(-c.CREDIT_NET * c.VAT_RATE, 2) AS VAT, ROUND(-c.CREDIT_NET * (1 + c.VAT_RATE), 2) AS GROSS,
       'NC ' || YEAR(c.ISSUE_DATE) || '/' || LPAD(ROW_NUMBER() OVER (PARTITION BY YEAR(c.ISSUE_DATE) ORDER BY c.ISSUE_DATE, c.DISPUTE_N)::VARCHAR, 8, '0') AS NC_NO
FROM c WHERE c.ISSUE_DATE <= (SELECT END_DATE FROM W_PARAM);

UPDATE W_DISPUTE d
SET CREDIT_VIA = IFF(x.VIA = 'NOTA_CREDITO' AND n.CN_N IS NULL, 'PENDENTE', x.VIA),
    CREDIT_BILL_N = x.NEXT_BILL_N, CREDIT_CHARGE_N = x.CREDIT_CHARGE_N, CN_N = n.CN_N
FROM W_DISPUTE_CREDIT x LEFT JOIN W_CREDIT_NOTE n ON n.DISPUTE_N = x.DISPUTE_N
WHERE x.DISPUTE_N = d.DISPUTE_N;
UPDATE W_DISPUTE SET CREDIT_BILL_N = NULL WHERE CREDIT_VIA <> 'FATURA';

SELECT CASE WHEN COUNT(*) <> COUNT(DISTINCT DISPUTE_N) OR COUNT(*) <> COUNT(DISTINCT BILL_N) OR COUNT(*) <> COUNT(DISTINCT CONTACT_N)
              THEN 'CHECK FAILED (disputes): dispute, bill or contact keys repeat'
            WHEN MAX(MOD(CONTACT_N, 10000)) > 9599 THEN 'CHECK FAILED (disputes): more than 100 contestations for one customer'
            WHEN (SELECT COUNT(*) FROM W_DISPUTE d LEFT JOIN W_BILL b ON b.BILL_N = d.BILL_N WHERE b.BILL_N IS NULL) > 0
              THEN 'CHECK FAILED (disputes): contested bill missing'
            WHEN (SELECT COUNT(*) FROM W_DISPUTE d WHERE d.CHARGE_N IS NOT NULL
                    AND NOT EXISTS (SELECT 1 FROM W_CHARGE ch WHERE ch.CHARGE_N = d.CHARGE_N AND ch.BILL_N = d.BILL_N)) > 0
              THEN 'CHECK FAILED (disputes): contested line not on the contested bill'
            WHEN (SELECT COUNT(*) FROM W_BILLING_ERROR e WHERE NOT EXISTS (SELECT 1 FROM W_CHARGE ch WHERE ch.CHARGE_N = e.CHARGE_N AND ch.BILL_N = e.BILL_N)) > 0
              THEN 'CHECK FAILED (disputes): billing error without its wrong line'
            WHEN COUNT_IF(CREDIT_NET > CONTESTED_NET + 0.01 AND NOT GOODWILL) > 0 THEN 'CHECK FAILED (disputes): credit above the contested amount'
            WHEN (SELECT COUNT(*) FROM W_DISPUTE d JOIN W_BILL b ON b.BILL_N = d.BILL_N WHERE d.OPENED_TS < b.BILL_DATE) > 0
              THEN 'CHECK FAILED (disputes): contestation before the bill'
            WHEN (SELECT COUNT(*) FROM W_DISPUTE d JOIN W_BILL b ON b.BILL_N = d.CREDIT_BILL_N WHERE b.BILL_DATE < DATEADD(day, 2, d.DECIDED_TS::DATE)) > 0
              THEN 'CHECK FAILED (disputes): credit on a bill issued before the answer'
            WHEN (SELECT COUNT(*) FROM W_CREDIT_NOTE n JOIN W_DISPUTE d ON d.DISPUTE_N = n.DISPUTE_N WHERE n.ISSUE_DATE < d.DECIDED_TS::DATE) > 0
              THEN 'CHECK FAILED (disputes): credit note before the answer'
            WHEN (SELECT COUNT(*) - COUNT(DISTINCT NC_NO) FROM W_CREDIT_NOTE) <> 0
                 OR (SELECT COUNT(*) FROM (SELECT YEAR(ISSUE_DATE) AS Y, COUNT(*) AS N, MAX(SPLIT_PART(NC_NO, '/', 2)::INT) AS M FROM W_CREDIT_NOTE GROUP BY 1) WHERE N <> M) > 0
              THEN 'CHECK FAILED (disputes): credit note numbers repeat or have gaps'
            WHEN COUNT_IF(ESCALATED_TS < OPENED_TS) > 0 THEN 'CHECK FAILED (disputes): complaint before the contestation'
            ELSE 'disputes OK: ' || (SELECT COUNT(*) FROM W_BILLING_ERROR) || ' billing errors ('
                 || (SELECT LISTAGG(KIND || ' ' || N, ', ') FROM (SELECT KIND, COUNT(*) AS N FROM W_BILLING_ERROR GROUP BY 1)) || '); '
                 || COUNT(*) || ' contestations (' || COUNT_IF(ERROR_N IS NOT NULL) || ' of real errors; '
                 || COUNT_IF(OUTCOME = 'PROCEDENTE') || ' upheld, ' || COUNT_IF(OUTCOME = 'PARCIAL') || ' partly, '
                 || COUNT_IF(OUTCOME = 'IMPROCEDENTE') || ' rejected (' || COUNT_IF(GOODWILL) || ' with goodwill), '
                 || COUNT_IF(DECIDED_TS IS NULL) || ' open); credited EUR ' || ROUND(SUM(IFF(CREDIT_VIA IN ('FATURA', 'NOTA_CREDITO'), CREDIT_NET, 0)))
                 || ' net on bills ' || COUNT_IF(CREDIT_VIA = 'FATURA') || ' and credit notes ' || COUNT_IF(CREDIT_VIA = 'NOTA_CREDITO')
                 || ', pending ' || COUNT_IF(CREDIT_VIA = 'PENDENTE') || '; written ' || COUNT_IF(WRITTEN_TS IS NOT NULL)
                 || ', to the complaints book ' || COUNT_IF(CHANNEL = 'Livro de Reclamações' OR ESCALATED_TS IS NOT NULL)
                 || ' (2025: ' || COUNT_IF((CHANNEL = 'Livro de Reclamações' AND YEAR(OPENED_TS) = 2025) OR YEAR(ESCALATED_TS) = 2025)
                 || '; factor ' || ROUND(MAX(ESC_FACTOR), 2) || ')' END
FROM W_DISPUTE;
