-- =============================================================================
-- SnowTelco world model, part 99e (data release V5): wholesale and partners.
--   * MEO's wholesale broadband access offer, and one wholesale order to MEO per ADSL activation
--     and cessation, dated from the retail orders (W_MEO_OFFER_PRICE, W_MEO_ORDER);
--   * each partner's own figures for the roaming and interconnect settlements, their monthly
--     reconciliation, the differences found, the partners' notices and the correcting notes
--     (W_SETTLEMENT_RECON_LINE, W_SETTLEMENT_DISCREPANCY, W_RECON_ADJUSTMENT, W_SETTLEMENT_RECON);
--   * late-payment interest on the partner settlements paid late (W_LATE_RATE, W_LATE_INTEREST;
--     business to business only: customer bills do not change);
--   * the service levels agreed with Atalaia Contact, the field contractors and CTT Expresso
--     (W_PARTNER_SLA, W_PARTNER_SLA_TERM);
--   * each partner account's settlement contact (W_PARTNER_CONTACT);
--   * SnowTelco's signalling point codes and the partner points they link to (W_POINT_CODE,
--     W_POINT_CODE_LINK);
--   * the content suppliers behind the TV packs and the streaming platform (W_CONTENT_SUPPLY).
-- New organisations (the content suppliers) are kept here with their own keys, not in W_EXT_ORG.
-- Every label starts with 99e_, so these draws are independent of every earlier one.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- ----------------------------------------------------------------------------
-- MEO's wholesale broadband access offer. SnowTelco has no copper: its ADSL lines (W_LINE
-- COMPONENT DSL_30, sold only in Snow Casa Satélite, whose TV comes by satellite) reach no OLT
-- (W_LINE_SITE.OLT_N IS NULL) and run on MEO's bitstream access over its copper network, the
-- offer that followed PT Comunicações' "Rede ADSL PT" reference offer. MEO does not publish the
-- prices of its commercial wholesale offers, so every price is an estimate. The agreement dates
-- from a quarter before Snow Casa Satélite's launch on 1 January 2016 (catalog_offers.csv).
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_MEO_OFFER_PRICE AS
SELECT column1::NUMBER(4, 0) AS PRICE_K, column2::VARCHAR AS CODE, column3::VARCHAR AS NAME, column4::VARCHAR AS KIND,
       column5::NUMBER(10, 2) AS PRICE_EUR, column6::DATE AS VALID_FROM
FROM VALUES
  -- monthly fee per access, aggregation capacity included: EUR 12.90 (est.)
  (1, 'MENSALIDADE', 'Mensalidade do acesso grossista ADSL (até 30 Mbit/s, com a capacidade de agregação)', 'RECORRENTE', 12.90, '2015-10-01'),
  -- provide with a MEO technician at the customer's home: EUR 48.00 (est.)
  (2, 'FORNECIMENTO_VISITA', 'Fornecimento do acesso com deslocação de técnico da MEO à morada do cliente', 'PONTUAL', 48.00, '2015-10-01'),
  -- provide at the exchange, with no visit: EUR 22.00 (est.)
  (3, 'FORNECIMENTO_REMOTO', 'Fornecimento do acesso sem deslocação (ativação na central)', 'PONTUAL', 22.00, '2015-10-01');

-- ----------------------------------------------------------------------------
-- One wholesale order to MEO per ADSL activation and cessation, dated from the retail order.
--   * Provide: each sign-up with an ADSL line. The B2B interface sends it 3-30 minutes after the
--     service order opens (est.). MEO has the line ready on the last office day before the
--     installation visit (or the first office day after the order, when that is later; never
--     after the visit, W_ORDER COMPLETED_DATE = the line's start). 35% of provides need a MEO
--     technician at the home to connect the copper pair (est.), in a 4-hour window MEO books on
--     that day (09:00-13:00 or 14:00-18:00, est.); the rest are activated at the exchange.
--   * Cessation: the customer's cancellation (sent when the retail order is taken), the
--     termination for non-payment (no retail order: sent that morning) and the move to
--     SnowTelco or Floco fibre (the plan change: sent that evening, once the fibre is live). MEO
--     deactivates the access at 23:00 on the last day of service (est.).
-- No ADSL line changes plan and stays on copper (every successor of a DSL line in
-- W_LINE_CONTINUITY is fibre), so there are no change orders.
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_MEO_ORDER AS
WITH prov AS (
  SELECT 'FORNECIMENTO'::VARCHAR AS ORDER_KIND, 1 AS KIND_K, l.LINE_N, l.LINE_SEQ, l.SUB_N, l.CUST_N, i.ORDER_N AS RETAIL_ORDER_N,
         i.ORDER_ITEM_N AS RETAIL_ITEM_N, 'Adesão'::VARCHAR AS REASON, so.START_TS AS EVENT_TS, l.START_DATE AS INSTALL_DATE,
         l.START_DATE AS EFFECTIVE_DATE
  FROM W_ORDER_ITEM i
  JOIN W_SERVICE_ORDER so ON so.ORDER_N = i.ORDER_N
  JOIN W_LINE l ON l.LINE_N = i.LINE_N
  WHERE i.COMPONENT = 'DSL_30' AND i.ORDER_TYPE = 'ADESAO'
), cancel AS (
  SELECT 'CESSACAO'::VARCHAR, 2, l.LINE_N, l.LINE_SEQ, l.SUB_N, l.CUST_N, i.ORDER_N, i.ORDER_ITEM_N,
         ('Cessação a pedido do cliente: ' || l.END_REASON)::VARCHAR, so.START_TS, NULL::DATE, l.END_DATE
  FROM W_ORDER_ITEM i
  JOIN W_SERVICE_ORDER so ON so.ORDER_N = i.ORDER_N
  JOIN W_LINE l ON l.LINE_N = i.LINE_N
  WHERE i.COMPONENT = 'DSL_30' AND i.ORDER_TYPE = 'CESSACAO'
  QUALIFY ROW_NUMBER() OVER (PARTITION BY l.LINE_N ORDER BY i.ORDER_N, i.ORDER_ITEM_N) = 1
), migrate AS (
  SELECT 'CESSACAO'::VARCHAR, 2, l.LINE_N, l.LINE_SEQ, l.SUB_N, l.CUST_N, i.ORDER_N, i.ORDER_ITEM_N,
         IFF(n.BRAND = 'Floco', 'Migração para fibra Floco', 'Migração para fibra SnowTelco')::VARCHAR,
         DATEADD(minute, 1200, l.END_DATE::TIMESTAMP_NTZ), NULL::DATE, l.END_DATE
  FROM W_LINE l
  JOIN W_LINE_CONTINUITY k ON k.OLD_LINE_N = l.LINE_N
  JOIN W_LINE n ON n.LINE_N = k.NEW_LINE_N
  JOIN W_ORDER_ITEM i ON i.LINE_N = n.LINE_N AND i.ORDER_TYPE = 'ALTERACAO'
  WHERE l.COMPONENT = 'DSL_30'
  QUALIFY ROW_NUMBER() OVER (PARTITION BY l.LINE_N ORDER BY i.ORDER_N, i.ORDER_ITEM_N) = 1
), unpaid AS (
  SELECT 'CESSACAO'::VARCHAR, 2, l.LINE_N, l.LINE_SEQ, l.SUB_N, l.CUST_N, NULL::NUMBER, NULL::NUMBER, l.END_REASON::VARCHAR,
         DATEADD(minute, 540, l.END_DATE::TIMESTAMP_NTZ), NULL::DATE, l.END_DATE
  FROM W_LINE l
  LEFT JOIN W_LINE_CONTINUITY k ON k.OLD_LINE_N = l.LINE_N
  LEFT JOIN (SELECT DISTINCT LINE_N FROM W_ORDER_ITEM WHERE ORDER_TYPE = 'CESSACAO' AND COMPONENT = 'DSL_30') c ON c.LINE_N = l.LINE_N
  WHERE l.COMPONENT = 'DSL_30' AND l.END_DATE IS NOT NULL AND k.OLD_LINE_N IS NULL AND c.LINE_N IS NULL
), e AS (
  SELECT * FROM prov UNION ALL SELECT * FROM cancel UNION ALL SELECT * FROM migrate UNION ALL SELECT * FROM unpaid
), s AS (
  SELECT e.*, DATEADD(minute, 3 + FLOOR(27 * SYN_U2(e.LINE_N, e.KIND_K, '99e_sub'))::INT, e.EVENT_TS) AS SUBMITTED_TS FROM e
), r AS (
  SELECT s.*, IFF(s.KIND_K = 1, LEAST(s.INSTALL_DATE, GREATEST(ka.NEXT_OFFICE_DAY, kb.PREV_OFFICE_DAY)), s.EFFECTIVE_DATE) AS READY_DATE
  FROM s
  LEFT JOIN W_CAL ka ON ka.D = DATEADD(day, 1, s.SUBMITTED_TS::DATE)
  LEFT JOIN W_CAL kb ON kb.D = DATEADD(day, -1, s.INSTALL_DATE)
), v AS (
  -- A MEO visit only when the line is ready before the installation day.
  SELECT r.*, r.KIND_K = 1 AND r.READY_DATE < r.INSTALL_DATE AND SYN_U(r.LINE_N, '99e_visit') < 0.35 AS NEEDS_VISIT,
         ROW_NUMBER() OVER (ORDER BY r.SUBMITTED_TS, r.KIND_K, r.LINE_N) AS MEO_ORDER_N
  FROM r
)
SELECT v.MEO_ORDER_N, v.ORDER_KIND, v.LINE_N, v.LINE_SEQ, v.SUB_N, v.CUST_N, v.RETAIL_ORDER_N, v.RETAIL_ITEM_N, v.REASON, v.SUBMITTED_TS,
       v.INSTALL_DATE, v.READY_DATE AS COMMITTED_DATE, v.EFFECTIVE_DATE, v.NEEDS_VISIT,
       IFF(v.NEEDS_VISIT, DATEADD(hour, IFF(SYN_U(v.LINE_N, '99e_slot') < 0.5, 9, 14), v.READY_DATE::TIMESTAMP_NTZ), NULL) AS VISIT_FROM,
       DATEADD(hour, 4, VISIT_FROM) AS VISIT_TO,
       CASE WHEN v.NEEDS_VISIT THEN DATEADD(minute, 45 + FLOOR(150 * SYN_U(v.LINE_N, '99e_done'))::INT, VISIT_FROM)
            -- ready on the installation day itself: activated before 09:00, ahead of the first visit slot
            WHEN v.KIND_K = 1 AND v.READY_DATE = v.INSTALL_DATE THEN DATEADD(minute, 420 + FLOOR(100 * SYN_U(v.LINE_N, '99e_done'))::INT, v.READY_DATE::TIMESTAMP_NTZ)
            WHEN v.KIND_K = 1 THEN DATEADD(minute, 600 + FLOOR(420 * SYN_U(v.LINE_N, '99e_done'))::INT, v.READY_DATE::TIMESTAMP_NTZ)
            ELSE DATEADD(hour, 23, v.EFFECTIVE_DATE::TIMESTAMP_NTZ) END AS COMPLETED_TS,
       IFF(v.KIND_K = 1, (SELECT PRICE_EUR FROM W_MEO_OFFER_PRICE WHERE PRICE_K = 1), NULL) AS MONTHLY_EUR,
       CASE WHEN v.KIND_K = 2 THEN NULL WHEN v.NEEDS_VISIT THEN (SELECT PRICE_EUR FROM W_MEO_OFFER_PRICE WHERE PRICE_K = 2)
            ELSE (SELECT PRICE_EUR FROM W_MEO_OFFER_PRICE WHERE PRICE_K = 3) END AS ONE_OFF_EUR,
       IFF(v.NEEDS_VISIT, 2, IFF(v.KIND_K = 1, 3, NULL)) AS ONE_OFF_PRICE_K,
       -- SnowTelco's wholesale order number, and MEO's acknowledgement reference (scattered, collision-free)
       'EGR-' || YEAR(v.SUBMITTED_TS) || '-' || LPAD(v.MEO_ORDER_N::VARCHAR, 7, '0') AS ORDER_REF,
       'GA' || LPAD(SYN_SLOT(v.MEO_ORDER_N, 10000000)::VARCHAR, 7, '0') AS MEO_REF
FROM v;

-- ----------------------------------------------------------------------------
-- Each partner's own figures for every line of the roaming and interconnect settlements.
-- Interconnect: both operators exchange the month's minutes 8-10 days after it ends, before
-- invoicing (est.); roaming: the clearing house delivers the partner's invoice and its RAP files
-- (TAP records returned) with the invoices, and the comparison runs 2-6 days later (est.).
-- Most lines agree within tolerance: the two switches' minute counts differ by up to 0.4%
-- (est.), and a few TAP records come back in RAP files or are rejected by SnowTelco (0.1-0.5% on
-- 15% and 10% of roaming lines, est.). A material difference (1.5% of lines, est.) is 1.5-8% of
-- the line (est.) and at least EUR 50 (est.), against SnowTelco: the partner owes less (it
-- rejected TAP records or counted fewer minutes) or claims more. An overdue settlement's largest
-- line is in dispute: payment is held until it is resolved.
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_SETTLEMENT_RECON_LINE AS
WITH s AS (
  SELECT s.*,
         IFF(s.KIND = 'INTERLIGACAO', DATEADD(day, 8 + FLOOR(3 * SYN_U(s.SETTLEMENT_N, '99e_rdate'))::INT, LAST_DAY(s.MONTH_START)),
             DATEADD(day, 2 + FLOOR(5 * SYN_U(s.SETTLEMENT_N, '99e_rdate'))::INT, s.INVOICE_DATE)) AS RECON_DATE
  FROM W_SETTLEMENT s
), l AS (
  SELECT l.LINE_N, l.SETTLEMENT_N, l.ORG_N, l.KIND, l.MONTH_START, l.DIRECTION, l.SERVICE, l.UNIT, l.VOLUME, l.RATE_EUR, l.AMOUNT_EUR,
         s.STATUS AS SETTLEMENT_STATUS, s.INVOICE_DATE, s.DUE_DATE, s.PAID_DATE, s.RECON_DATE,
         s.STATUS = 'EM_ATRASO' AND ROW_NUMBER() OVER (PARTITION BY l.SETTLEMENT_N ORDER BY l.AMOUNT_EUR DESC, l.LINE_N) = 1 AS IS_WITHHELD,
         0.015 + 0.065 * SYN_U(l.LINE_N, '99e_matd') AS MAT_SHARE
  FROM W_SETTLEMENT_LINE l JOIN s ON s.SETTLEMENT_N = l.SETTLEMENT_N
), d AS (
  SELECT l.*,
         l.IS_WITHHELD OR (SYN_U(l.LINE_N, '99e_mat') < 0.015 AND l.AMOUNT_EUR * l.MAT_SHARE >= 50) AS IS_MATERIAL,
         CASE WHEN IS_MATERIAL THEN l.MAT_SHARE * IFF(l.DIRECTION = 'A_RECEBER', -1, 1)
              WHEN l.KIND = 'INTERLIGACAO' THEN 0.004 * (2 * SYN_U(l.LINE_N, '99e_small') - 1)
              WHEN l.DIRECTION = 'A_RECEBER' AND SYN_U(l.LINE_N, '99e_small') < 0.15 THEN -(0.001 + 0.004 * SYN_U(l.LINE_N, '99e_smalld'))
              WHEN l.DIRECTION = 'A_PAGAR' AND SYN_U(l.LINE_N, '99e_small') < 0.10 THEN 0.001 + 0.004 * SYN_U(l.LINE_N, '99e_smalld')
              ELSE 0 END AS DIFF_SHARE
  FROM l
)
SELECT d.*, ROUND(d.VOLUME * (1 + d.DIFF_SHARE), IFF(d.UNIT = 'GB', 3, 0)) AS PARTNER_VOLUME,
       ROUND(ROUND(d.VOLUME * (1 + d.DIFF_SHARE), IFF(d.UNIT = 'GB', 3, 0)) * d.RATE_EUR, 2) AS PARTNER_AMOUNT_EUR
FROM d;

-- ----------------------------------------------------------------------------
-- The material differences. The partner's notice opens the ones against what SnowTelco
-- invoiced (a RAP file for roaming, a contested statement for interconnect), the day before the
-- comparison; SnowTelco raises the ones against the partner's invoice. Each is resolved 4-25
-- days after it is found (est.), before the settlement is paid: a settlement is paid in full,
-- once its differences are settled. The four overdue settlements stay in dispute at the end of
-- the data. The partner is right in a quarter of the cases (est.): SnowTelco's own figure was
-- wrong, and a correcting note follows (W_RECON_ADJUSTMENT); otherwise the partner corrects its
-- figure to SnowTelco's, which is what was invoiced and paid.
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_SETTLEMENT_DISCREPANCY AS
WITH m AS (
  SELECT r.*, (r.PARTNER_AMOUNT_EUR - r.AMOUNT_EUR)::NUMBER(18, 2) AS DIFF_EUR, r.PARTNER_VOLUME - r.VOLUME AS DIFF_VOLUME,
         DATEADD(day, 4 + FLOOR(22 * SYN_U(r.LINE_N, '99e_res'))::INT, r.RECON_DATE) AS RESOLVE_RAW,
         FLOOR(3 * SYN_U(r.LINE_N, '99e_cause'))::INT AS CAUSE_K
  FROM W_SETTLEMENT_RECON_LINE r WHERE r.IS_MATERIAL
), t AS (
  SELECT m.*,
         CASE WHEN m.IS_WITHHELD THEN NULL
              WHEN m.PAID_DATE IS NOT NULL THEN GREATEST(DATEADD(day, 1, m.RECON_DATE), LEAST(m.RESOLVE_RAW, DATEADD(day, -1, m.PAID_DATE)))
              WHEN m.RESOLVE_RAW <= (SELECT END_DATE FROM W_PARAM) THEN m.RESOLVE_RAW END AS RESOLVED_DATE
  FROM m
)
SELECT ROW_NUMBER() OVER (ORDER BY t.RECON_DATE, t.LINE_N) AS DISC_N, t.LINE_N, t.SETTLEMENT_N, t.ORG_N, t.KIND, t.MONTH_START, t.DIRECTION,
       t.SERVICE, t.UNIT, t.VOLUME, t.PARTNER_VOLUME, t.DIFF_VOLUME, t.RATE_EUR, t.AMOUNT_EUR, t.PARTNER_AMOUNT_EUR, t.DIFF_EUR,
       t.SETTLEMENT_STATUS, t.INVOICE_DATE, t.DUE_DATE, t.PAID_DATE, t.IS_WITHHELD,
       t.RECON_DATE AS IDENTIFIED_DATE, t.RESOLVED_DATE,
       t.RESOLVED_DATE IS NOT NULL AND SYN_U(t.LINE_N, '99e_right') < 0.25 AS PARTNER_RIGHT,
       t.DIRECTION = 'A_RECEBER' AS BY_PARTNER,
       CASE t.KIND || '/' || t.DIRECTION
         WHEN 'ROAMING/A_RECEBER' THEN 'Registos TAP devolvidos pelo parceiro em ficheiro RAP: '
              || DECODE(t.CAUSE_K, 0, 'apresentados fora do prazo acordado', 1, 'IMSI não reconhecido na rede do parceiro', 'tarifa diferente do IOT acordado')
         WHEN 'ROAMING/A_PAGAR' THEN DECODE(t.CAUSE_K, 0, 'Registos TAP do parceiro em duplicado', 1, 'Registos TAP do parceiro com tarifa acima do IOT acordado',
              'Registos TAP do parceiro de cartões que não são da SnowTelco')
         WHEN 'INTERLIGACAO/A_RECEBER' THEN DECODE(t.CAUSE_K, 0, 'O parceiro mediu menos minutos de terminação do que os CDR da SnowTelco',
              1, 'Ficheiro de CDR em falta no comutador do parceiro', 'Chamadas da passagem de mês contadas pelo parceiro no mês seguinte')
         ELSE DECODE(t.CAUSE_K, 0, 'O parceiro faturou mais minutos de terminação do que os CDR da SnowTelco',
              1, 'Chamadas de teste e de trânsito faturadas como terminação', 'Chamadas da passagem de mês faturadas em duplicado') END AS CAUSE,
       IFF(t.DIRECTION = 'A_RECEBER', IFF(t.KIND = 'ROAMING', 'Ficheiro RAP', 'Contestação do extrato de interligação'), NULL) AS NOTICE_TYPE,
       IFF(t.DIRECTION = 'A_RECEBER', DATEADD(minute, 540 + FLOOR(480 * SYN_U(t.LINE_N, '99e_notice'))::INT, DATEADD(day, -1, t.RECON_DATE)::TIMESTAMP_NTZ),
           NULL) AS NOTICE_TS
FROM t;

-- Correcting notes where the partner was right, issued the first office day after the
-- difference is resolved, due at 30 days and paid on time (est.): a credit note for what
-- SnowTelco over-invoiced, or the partner's note for what SnowTelco under-counted. Either way
-- SnowTelco pays: the amount is negative from its side.
CREATE OR REPLACE TABLE W_RECON_ADJUSTMENT AS
WITH a AS (
  SELECT d.DISC_N, d.LINE_N, d.SETTLEMENT_N, d.ORG_N, d.KIND, d.DIRECTION, d.MONTH_START, d.RESOLVED_DATE,
         -ABS(d.DIFF_EUR) AS AMOUNT_EUR, k.NEXT_OFFICE_DAY AS ISSUE_DATE, DATEADD(day, 30, k.NEXT_OFFICE_DAY) AS DUE_DATE,
         DATEADD(day, -FLOOR(3 * SYN_U(d.LINE_N, '99e_adjpay'))::INT, DATEADD(day, 30, k.NEXT_OFFICE_DAY)) AS PAY_RAW
  FROM W_SETTLEMENT_DISCREPANCY d JOIN W_CAL k ON k.D = DATEADD(day, 1, d.RESOLVED_DATE)
  WHERE d.PARTNER_RIGHT
)
SELECT a.*, IFF(a.PAY_RAW <= p.END_DATE, a.PAY_RAW, NULL) AS PAID_DATE,
       CASE WHEN a.PAY_RAW <= p.END_DATE THEN 'LIQUIDADO' WHEN a.DUE_DATE < p.END_DATE THEN 'EM_ATRASO' ELSE 'FATURADO' END::VARCHAR AS STATUS,
       'ACR-' || TO_VARCHAR(a.MONTH_START, 'YYYYMM') || '-' || LPAD(a.ORG_N::VARCHAR, 4, '0') || '-' || LPAD(a.DISC_N::VARCHAR, 4, '0') AS NUMBER
FROM a CROSS JOIN W_PARAM p
WHERE a.ISSUE_DATE <= p.END_DATE;

-- One reconciliation per settlement: the partner's totals each way, when it was compared and
-- agreed, and how it ended.
CREATE OR REPLACE TABLE W_SETTLEMENT_RECON AS
WITH a AS (
  SELECT SETTLEMENT_N, MAX(RECON_DATE) AS RECON_DATE, COUNT(*) AS N_LINES, COUNT_IF(PARTNER_AMOUNT_EUR <> AMOUNT_EUR) AS N_LINES_DIFFERENT,
         SUM(IFF(DIRECTION = 'A_RECEBER', PARTNER_AMOUNT_EUR, 0)::NUMBER(18, 2)) AS PARTNER_RECEIVABLE_EUR,
         SUM(IFF(DIRECTION = 'A_PAGAR', PARTNER_AMOUNT_EUR, 0)::NUMBER(18, 2)) AS PARTNER_PAYABLE_EUR
  FROM W_SETTLEMENT_RECON_LINE GROUP BY 1
), d AS (
  SELECT SETTLEMENT_N, COUNT(*) AS N_DISCREPANCIES, COUNT_IF(RESOLVED_DATE IS NULL) AS N_OPEN, COUNT_IF(PARTNER_RIGHT) AS N_PARTNER_RIGHT,
         MAX(RESOLVED_DATE) AS LAST_RESOLVED
  FROM W_SETTLEMENT_DISCREPANCY GROUP BY 1
)
SELECT s.SETTLEMENT_N, s.ORG_N, s.KIND, s.MONTH_START,
       IFF(s.KIND = 'ROAMING', 'LQR-', 'LQI-') || TO_VARCHAR(s.MONTH_START, 'YYYYMM') || '-' || LPAD(s.ORG_N::VARCHAR, 4, '0') AS SETTLEMENT_NUMBER,
       s.INVOICE_DATE, s.DUE_DATE, s.PAID_DATE, s.STATUS AS SETTLEMENT_STATUS, s.RECEIVABLE_EUR, s.PAYABLE_EUR,
       a.PARTNER_RECEIVABLE_EUR, a.PARTNER_PAYABLE_EUR, a.N_LINES, a.N_LINES_DIFFERENT, a.RECON_DATE,
       COALESCE(d.N_DISCREPANCIES, 0) AS N_DISCREPANCIES, COALESCE(d.N_OPEN, 0) AS N_OPEN, COALESCE(d.N_PARTNER_RIGHT, 0) AS N_PARTNER_RIGHT,
       CASE WHEN COALESCE(d.N_OPEN, 0) > 0 THEN NULL WHEN d.SETTLEMENT_N IS NULL THEN a.RECON_DATE ELSE d.LAST_RESOLVED END AS COMPLETED_DATE,
       IFF(COALESCE(d.N_OPEN, 0) > 0, 'Em curso', 'Concluída')::VARCHAR AS STATUS,
       CASE WHEN COALESCE(d.N_OPEN, 0) > 0 THEN 'Diferenças em análise com o parceiro'
            WHEN d.SETTLEMENT_N IS NULL AND a.N_LINES_DIFFERENT = 0 THEN 'Valores coincidentes'
            WHEN d.SETTLEMENT_N IS NULL THEN 'Diferenças dentro da tolerância: liquidado pelos valores faturados'
            WHEN d.N_PARTNER_RIGHT > 0 THEN 'Diferenças resolvidas: valores do parceiro confirmados em ' || d.N_PARTNER_RIGHT
                 || IFF(d.N_PARTNER_RIGHT = 1, ' linha, corrigida por nota de acerto', ' linhas, corrigidas por notas de acerto')
            ELSE 'Diferenças resolvidas: o parceiro aceitou os valores da SnowTelco' END::VARCHAR AS OUTCOME
FROM W_SETTLEMENT s
JOIN a ON a.SETTLEMENT_N = s.SETTLEMENT_N
LEFT JOIN d ON d.SETTLEMENT_N = s.SETTLEMENT_N;

-- ----------------------------------------------------------------------------
-- Late-payment interest on the partner settlements paid after their due date. The rate is
-- Portugal's statutory rate for commercial transactions (Decreto-Lei 62/2013, art. 4.º, and
-- Portaria 277/2013): the ECB's main refinancing rate of its latest operation before 1 January
-- or 1 July, plus 8 points, for the half-year. ECB rates:
-- https://www.ecb.europa.eu/stats/policy_and_exchange_rates/key_ecb_interest_rates/html/index.en.html
-- (4.25% from 12 June 2024, 3.15% from 18 December 2024, 2.15% from 11 June 2025, 2.40% from 17
-- June 2026). The rate of the first day of delay applies to the whole delay (est.: no delay here
-- is longer than 45 days). A late invoice also owes EUR 40 for recovery costs (Decreto-Lei
-- 62/2013, art. 7.º; Directive 2011/7/EU, art. 6), applied to the Portuguese and EU/EEA partners
-- only (est.: the other roaming agreements set late payment by bilateral terms). The creditor
-- issues a debit note on the fifth office day after the late payment (est.), due at 30 days
-- (Decreto-Lei 62/2013, art. 4.º, n.º 3) and paid on time (est.); a note under EUR 10 is not
-- issued (est.). Customer bills do not change: SnowTelco charges customers no late fee.
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_LATE_RATE AS
SELECT column1::NUMBER(2, 0) AS RATE_K, column2::DATE AS FROM_DATE, column3::DATE AS TO_DATE, column4::NUMBER(6, 3) AS ECB_MRO_PCT,
       column5::NUMBER(6, 3) AS RATE_PCT
FROM VALUES
  (1, '2024-07-01', '2024-12-31', 4.25, 12.25),
  (2, '2025-01-01', '2025-06-30', 3.15, 11.15),
  (3, '2025-07-01', '2025-12-31', 2.15, 10.15),
  (4, '2026-01-01', '2026-06-30', 2.15, 10.15),
  (5, '2026-07-01', '2026-12-31', 2.40, 10.40);

CREATE OR REPLACE TABLE W_LATE_INTEREST AS
WITH s AS (
  SELECT s.SETTLEMENT_N, s.ORG_N, s.KIND, s.MONTH_START, s.NET_EUR, s.DUE_DATE, s.PAID_DATE,
         IFF(s.KIND = 'ROAMING', 'LQR-', 'LQI-') || TO_VARCHAR(s.MONTH_START, 'YYYYMM') || '-' || LPAD(s.ORG_N::VARCHAR, 4, '0') AS SETTLEMENT_NUMBER,
         DATEDIFF(day, s.DUE_DATE, s.PAID_DATE) AS DAYS_LATE,
         -- national operators are Portuguese; roaming partners by their country (EU/EEA)
         COALESCE(p.IS_EU, TRUE) AS IN_EU
  FROM W_SETTLEMENT s LEFT JOIN W_ROAM_PARTNER p ON p.ORG_N = s.ORG_N
  WHERE s.PAID_DATE > s.DUE_DATE
), i AS (
  SELECT s.*, r.RATE_K, r.RATE_PCT, r.ECB_MRO_PCT,
         ROUND(ABS(s.NET_EUR) * r.RATE_PCT / 100 * s.DAYS_LATE / 365, 2) AS INTEREST_EUR,
         IFF(s.IN_EU, 40, 0)::NUMBER(10, 2) AS COMPENSATION_EUR,
         IFF(s.NET_EUR > 0, 'SNOWTELCO', 'PARCEIRO')::VARCHAR AS CREDITOR
  FROM s JOIN W_LATE_RATE r ON DATEADD(day, 1, s.DUE_DATE) BETWEEN r.FROM_DATE AND r.TO_DATE
), n AS (
  SELECT i.*, k.D AS ISSUE_DATE, DATEADD(day, 30, k.D) AS NOTE_DUE_DATE,
         DATEADD(day, -FLOOR(3 * SYN_U(i.SETTLEMENT_N, '99e_intpay'))::INT, DATEADD(day, 30, k.D)) AS PAY_RAW
  FROM i
  JOIN W_CAL kp ON kp.D = i.PAID_DATE
  JOIN W_CAL k ON k.IS_OFFICE_DAY AND k.OFFICE_IDX = kp.OFFICE_IDX + 5
  WHERE i.INTEREST_EUR + i.COMPENSATION_EUR >= 10
)
SELECT n.*, (n.INTEREST_EUR + n.COMPENSATION_EUR)::NUMBER(18, 2) AS TOTAL_EUR,
       IFF(n.PAY_RAW <= p.END_DATE, n.PAY_RAW, NULL) AS NOTE_PAID_DATE,
       CASE WHEN n.PAY_RAW <= p.END_DATE THEN 'LIQUIDADO' WHEN n.NOTE_DUE_DATE < p.END_DATE THEN 'EM_ATRASO' ELSE 'FATURADO' END::VARCHAR AS NOTE_STATUS,
       'NDJ-' || n.SETTLEMENT_NUMBER AS NOTE_NUMBER
FROM n CROSS JOIN W_PARAM p
WHERE n.ISSUE_DATE <= p.END_DATE;

-- ----------------------------------------------------------------------------
-- Service levels agreed with the contact-centre outsourcer, the eight field contractors and the
-- courier, as an annex to each service contract (from the contract's start). Targets and
-- deductions are estimates of market practice (est.), set so that what the data records meets
-- them: no deduction appears on these partners' invoices. Measured on 2024-2026: Atalaia
-- answered 92.6%, 86.4% and 90.6% of calls in 60 s each year (2024 from October, 2026 to 23
-- November) and abandoned 2.0%, 6.0% and 1.9%, leaving out the days of storms, fires and the
-- blackout; the contractors finished 90%+ of installs within 10 days, 87.9%+ of repairs within 2
-- office days outside force majeure, and 86.7%+ of first visits, in every quarter; CTT delivered
-- 96.7%+ on time every month. The 60-second limit is the waiting rule of SnowTelco's own lines.
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_PARTNER_SLA_TERM AS
SELECT column1::VARCHAR AS ORG_KIND, column2::NUMBER(2, 0) AS K, column3::VARCHAR AS NAME, column4::VARCHAR AS OBJECTIVE,
       column5::VARCHAR AS COMPARATOR, column6::NUMBER(6, 2) AS TARGET, column7::VARCHAR AS UNIT, column8::VARCHAR AS PERIOD,
       column9::VARCHAR AS CONSEQUENCE
FROM VALUES
  -- 80% within 60 s per calendar year (est.); deduction 1% of the year's invoices per point short, at most 5% (est.)
  ('CONTACT_CENTER', 1, 'Nível de serviço telefónico', 'Chamadas atendidas em 60 segundos', '>=', 80, '%', 'Ano civil',
   'Dedução de 1% da faturação do ano por cada ponto percentual abaixo do objetivo, até 5%, na fatura de dezembro'),
  -- at most 8% abandoned per year (est.); deduction 0.5% per point over, at most 2.5% (est.)
  ('CONTACT_CENTER', 2, 'Chamadas abandonadas', 'Chamadas abandonadas antes do atendimento', '<=', 8, '%', 'Ano civil',
   'Dedução de 0,5% da faturação do ano por cada ponto percentual acima do objetivo, até 2,5%, na fatura de dezembro'),
  ('CONTACT_CENTER', 3, 'Força maior', 'Não contam os dias de força maior declarados pela SnowTelco: tempestades, incêndios e falhas gerais de energia',
   NULL, NULL, NULL, 'Ano civil', NULL),
  -- 90% of installations within 10 days (est.); deduction 3% of the quarter's invoices (est.)
  ('INSTALADOR', 1, 'Prazo de instalação', 'Instalações concluídas até 10 dias após o pedido', '>=', 90, '%', 'Trimestre civil',
   'Dedução de 3% da faturação do trimestre'),
  -- 85% of repairs within 2 office days (est.); deduction 3% (est.)
  ('INSTALADOR', 2, 'Prazo de reparação', 'Reparações concluídas até 2 dias úteis após o pedido', '>=', 85, '%', 'Trimestre civil',
   'Dedução de 3% da faturação do trimestre'),
  -- 85% of first visits completed (est.); deduction 2% (est.)
  ('INSTALADOR', 3, 'Sucesso à primeira visita', 'Visitas concluídas à primeira deslocação', '>=', 85, '%', 'Trimestre civil',
   'Dedução de 2% da faturação do trimestre'),
  ('INSTALADOR', 4, 'Visitas sem sucesso por falta de material', 'Visita que falha por falta de material ou equipamento do técnico',
   NULL, NULL, NULL, 'Por visita', 'A visita não é faturada'),
  ('INSTALADOR', 5, 'Força maior', 'As avarias causadas por tempestades, incêndios e falhas gerais de energia não contam para o prazo de reparação',
   NULL, NULL, NULL, 'Trimestre civil', NULL),
  -- 95% delivered by the date given (est.); credit 2% of the month's shipments per point short (est.)
  ('LOGISTICA', 1, 'Entrega no prazo', 'Encomendas entregues até à data prevista', '>=', 95, '%', 'Mês civil',
   'Crédito de 2% do valor das expedições do mês por cada ponto percentual abaixo do objetivo'),
  ('LOGISTICA', 2, 'Segunda tentativa de entrega', 'Nova tentativa no dia útil seguinte quando o destinatário está ausente',
   NULL, NULL, NULL, 'Por encomenda', 'Sem custo adicional');

CREATE OR REPLACE TABLE W_PARTNER_SLA AS
SELECT e.ORG_N, e.ORG_KIND, e.NAME, e.LEGAL_NAME, e.SINCE_DATE AS START_DATE,
       'ANS-' || YEAR(e.SINCE_DATE) || '/' || LPAD(e.ORG_N::VARCHAR, 4, '0') AS DOCUMENT_NUMBER,
       CASE e.ORG_KIND WHEN 'CONTACT_CENTER' THEN 'Atendimento telefónico a clientes'
                       WHEN 'INSTALADOR' THEN 'Instalação e reparação no terreno' ELSE 'Entrega ao domicílio' END::VARCHAR AS SERVICE
FROM W_EXT_ORG e
WHERE e.ORG_KIND IN ('CONTACT_CENTER', 'INSTALADOR', 'LOGISTICA');

-- ----------------------------------------------------------------------------
-- The settlement and invoice contact of each business partner account (loads/partners.py and
-- care.py open one for every roaming partner, national operator, dealer, field contractor and
-- the contact-centre outsourcer). A functional mailbox: at the operators' public web domains for
-- the real operators (the mailbox names are fictional, the domains public knowledge), and at a
-- domain from the legal name for the fictional partners, as 02_world_20 does for business
-- customers. The fictional Portuguese partners also get a postal address on a real CTT street:
-- the dealer's municipality, Atalaia's, and for a contractor the most populous municipality of
-- the districts it serves (est.). Operators invoice each other electronically, through the
-- roaming clearing house or by e-mail, so they have no postal contact here.
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_PARTNER_CONTACT AS
WITH dom AS (
  SELECT column1::VARCHAR AS REF_KEY, column2::VARCHAR AS DOMAIN FROM VALUES
    ('MEO', 'meo.pt'), ('NOS', 'nos.pt'), ('Vodafone', 'vodafone.pt'), ('DIGI', 'digi.pt'), ('Lycamobile', 'lycamobile.pt'),
    ('AO', 'unitel.ao'), ('AT', 'a1.net'), ('AU', 'telstra.com.au'), ('BE', 'proximus.com'), ('BR', 'vivo.com.br'), ('CA', 'rogers.com'),
    ('CH', 'swisscom.com'), ('CN', 'chinamobile.com'), ('CV', 'cvmovel.cv'), ('CZ', 'o2.cz'), ('DE', 'telekom.de'), ('DK', 'tdc.dk'),
    ('ES', 'telefonica.com'), ('FI', 'elisa.fi'), ('FR', 'orange.fr'), ('GB', 'ee.co.uk'), ('GR', 'cosmote.gr'), ('HR', 't.ht.hr'),
    ('HU', 'telekom.hu'), ('IE', 'vodafone.ie'), ('IS', 'siminn.is'), ('IT', 'telecomitalia.it'), ('JP', 'nttdocomo.com'), ('KR', 'sktelecom.com'),
    ('LU', 'post.lu'), ('MA', 'iam.ma'), ('MT', 'go.com.mt'), ('MZ', 'vm.co.mz'), ('NL', 'kpn.com'), ('NO', 'telenor.no'), ('PL', 'orange.pl'),
    ('RO', 'orange.ro'), ('SE', 'telia.se'), ('TR', 'turkcell.com.tr'), ('UA', 'kyivstar.net'), ('US', 't-mobile.com'), ('ZA', 'vodacom.co.za')
), o AS (
  SELECT e.*,
         -- the fictional partners' domain: the legal name before its company form or a dash
         LOWER(REGEXP_REPLACE(SYN_ASCII(REPLACE(TRIM(REGEXP_REPLACE(SPLIT_PART(e.LEGAL_NAME, ' - ', 1),
               ',? *(S\\.A\\.|Unipessoal Lda\\.|Lda\\.)$', '')), '&', 'e')), '[^a-z0-9]', '')) || '.pt' AS OWN_DOMAIN
  FROM W_EXT_ORG e
  WHERE e.ORG_KIND IN ('OPERADOR_ROAMING', 'OPERADOR_NACIONAL', 'AGENTE_AUTORIZADO', 'VENDA_DIRETA', 'INSTALADOR', 'CONTACT_CENTER')
), seat AS (
  -- where each fictional Portuguese partner has its seat
  SELECT o.ORG_N, o.DICOFRE FROM o WHERE o.DICOFRE IS NOT NULL
  UNION ALL
  SELECT o.ORG_N, m.DICOFRE
  FROM o JOIN W_CONTRACTOR_DISTRICT cd ON cd.CONTRACTOR_N = o.ORG_N - 200 JOIN W_MUNI m ON m.DISTRICT = cd.DISTRICT
  WHERE o.ORG_KIND = 'INSTALADOR'
  QUALIFY ROW_NUMBER() OVER (PARTITION BY o.ORG_N ORDER BY m.POPULATION_2021 DESC, m.DICOFRE) = 1
), addr AS (
  SELECT s.ORG_N, st.STREET_TYPE, st.STREET_NAME, 1 + FLOOR(EXP(2.2 + 0.9 * SYN_N(s.ORG_N, '99e_door')))::INT AS DOOR_NUMBER,
         st.CP4, st.CP3, st.POSTAL_DESIGNATION, m.DISTRICT, m.REGION_TYPE, m.DICOFRE
  FROM seat s
  JOIN W_MUNI m ON m.DICOFRE = s.DICOFRE
  JOIN W_STREET st ON st.DICOFRE = s.DICOFRE AND st.IDX = 1 + FLOOR(SYN_U(s.ORG_N, '99e_street') * m.N_STREETS)
)
SELECT o.ORG_N, o.ORG_KIND, o.NAME, o.LEGAL_NAME, o.SINCE_DATE AS VALID_FROM,
       CASE o.ORG_KIND WHEN 'OPERADOR_ROAMING' THEN 'Faturação e liquidação de roaming'
                       WHEN 'OPERADOR_NACIONAL' THEN 'Faturação e liquidação de interligação'
                       WHEN 'INSTALADOR' THEN 'Faturação de serviços técnicos'
                       WHEN 'CONTACT_CENTER' THEN 'Faturação de serviços de contact center'
                       ELSE 'Extratos de comissões e faturação' END::VARCHAR AS CONTACT_TYPE,
       CASE WHEN o.ORG_KIND = 'OPERADOR_ROAMING' THEN 'roaming.settlements@' || d.DOMAIN
            WHEN o.ORG_KIND = 'OPERADOR_NACIONAL' THEN 'faturacao.interligacao@' || d.DOMAIN
            ELSE IFF(o.ORG_KIND IN ('AGENTE_AUTORIZADO', 'VENDA_DIRETA'), 'contabilidade@', 'faturacao@') || o.OWN_DOMAIN END::VARCHAR AS EMAIL,
       a.ORG_N IS NOT NULL AS HAS_POSTAL, a.STREET_TYPE, a.STREET_NAME, a.DOOR_NUMBER, a.CP4, a.CP3, a.POSTAL_DESIGNATION, a.DISTRICT,
       a.REGION_TYPE, a.DICOFRE
FROM o
LEFT JOIN dom d ON d.REF_KEY = o.REF_KEY AND o.ORG_KIND IN ('OPERADOR_ROAMING', 'OPERADOR_NACIONAL')
LEFT JOIN addr a ON a.ORG_N = o.ORG_N;

-- ----------------------------------------------------------------------------
-- Signalling. SnowTelco's voice and SMS core still runs SS7 (ISUP for national and international
-- calls, MAP and CAMEL for roaming and prepaid), carried over SIGTRAN (M3UA). Its nodes take
-- national signalling point codes from ANACOM (14 bits, ITU-T Q.704) and its international
-- gateway and one STP international ones in Portugal's area of zone 2 (ITU-T Q.708: 3-8-3 bits).
-- The topology is an estimate of a mid-sized mobile core (est.): a mated pair of STPs in Lisboa
-- and Porto, three MSC servers, two HLR/HSS, an SMSC, the prepaid SCP and two interconnect
-- gateways. Every code is illustrative (est.): ANACOM's register of national point codes and
-- ITU's list of signalling area codes (2-068 taken as Portugal's, est.) were not retrieved.
-- The partner points are the interconnect gateways SnowTelco links to directly (Lycamobile is
-- reached through MEO's transit), and MEO's international gateway carries SnowTelco's
-- international calls and roaming signalling (est.).
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_POINT_CODE AS
SELECT column1::NUMBER(4, 0) AS PC_N, column2::VARCHAR AS OWNER_KEY, column3::VARCHAR AS SCOPE, column4::VARCHAR AS CODE,
       column5::VARCHAR AS NODE, column6::VARCHAR AS NODE_KIND, column7::DATE AS VALID_FROM
FROM VALUES
  (1, 'SNOWTELCO', 'NACIONAL', '9001', 'STP Lisboa (A)', 'STP', '2007-06-01'),
  (2, 'SNOWTELCO', 'NACIONAL', '9002', 'STP Porto (B)', 'STP', '2007-06-01'),
  (3, 'SNOWTELCO', 'NACIONAL', '9011', 'MSC-S Lisboa 1', 'MSC', '2007-06-01'),
  (4, 'SNOWTELCO', 'NACIONAL', '9012', 'MSC-S Lisboa 2', 'MSC', '2012-03-01'),
  (5, 'SNOWTELCO', 'NACIONAL', '9013', 'MSC-S Porto', 'MSC', '2007-06-01'),
  (6, 'SNOWTELCO', 'NACIONAL', '9021', 'HLR/HSS Lisboa', 'HLR', '2007-06-01'),
  (7, 'SNOWTELCO', 'NACIONAL', '9022', 'HLR/HSS Porto', 'HLR', '2007-06-01'),
  (8, 'SNOWTELCO', 'NACIONAL', '9031', 'SMSC Lisboa', 'SMSC', '2007-06-01'),
  (9, 'SNOWTELCO', 'NACIONAL', '9041', 'SCP de pré-pago (CAMEL) Lisboa', 'SCP', '2007-06-01'),
  (10, 'SNOWTELCO', 'NACIONAL', '9051', 'Gateway de interligação Lisboa (MGCF)', 'GATEWAY', '2007-06-01'),
  (11, 'SNOWTELCO', 'NACIONAL', '9052', 'Gateway de interligação Porto (MGCF)', 'GATEWAY', '2007-06-01'),
  (12, 'SNOWTELCO', 'INTERNACIONAL', '2-068-3', 'Gateway internacional Lisboa', 'GATEWAY', '2007-06-01'),
  (13, 'SNOWTELCO', 'INTERNACIONAL', '2-068-4', 'STP Lisboa (A) - sinalização internacional', 'STP', '2007-06-01'),
  (21, 'MEO', 'NACIONAL', '8011', 'Gateway de interligação MEO Lisboa', 'GATEWAY', '2007-06-01'),
  (22, 'MEO', 'NACIONAL', '8012', 'Gateway de interligação MEO Porto', 'GATEWAY', '2007-06-01'),
  (23, 'MEO', 'INTERNACIONAL', '2-068-0', 'Gateway internacional MEO', 'GATEWAY', '2007-06-01'),
  (24, 'NOS', 'NACIONAL', '8211', 'Gateway de interligação NOS Lisboa', 'GATEWAY', '2007-06-01'),
  (25, 'NOS', 'NACIONAL', '8212', 'Gateway de interligação NOS Porto', 'GATEWAY', '2007-06-01'),
  (26, 'Vodafone', 'NACIONAL', '8411', 'Gateway de interligação Vodafone Lisboa', 'GATEWAY', '2007-06-01'),
  (27, 'Vodafone', 'NACIONAL', '8412', 'Gateway de interligação Vodafone Porto', 'GATEWAY', '2007-06-01'),
  (28, 'DIGI', 'NACIONAL', '8611', 'Gateway de interligação DIGI Lisboa', 'GATEWAY', '2024-11-04');

CREATE OR REPLACE TABLE W_POINT_CODE_LINK AS
WITH l AS (
  SELECT column1::NUMBER(4, 0) AS FROM_PC, column2::NUMBER(4, 0) AS TO_PC, column3::VARCHAR AS LINK_KIND FROM VALUES
    -- the mated STPs, and each core node homed on both (A-links)
    (1, 2, 'C'), (3, 1, 'A'), (3, 2, 'A'), (4, 1, 'A'), (4, 2, 'A'), (5, 1, 'A'), (5, 2, 'A'), (6, 1, 'A'), (6, 2, 'A'),
    (7, 1, 'A'), (7, 2, 'A'), (8, 1, 'A'), (8, 2, 'A'), (9, 1, 'A'), (9, 2, 'A'), (10, 1, 'A'), (10, 2, 'A'), (11, 1, 'A'), (11, 2, 'A'),
    -- national interconnect (ISUP over SIGTRAN) and international transit through MEO
    (10, 21, 'IC'), (11, 22, 'IC'), (10, 24, 'IC'), (11, 25, 'IC'), (10, 26, 'IC'), (11, 27, 'IC'), (10, 28, 'IC'), (12, 23, 'INT'), (13, 23, 'INT')
)
SELECT ROW_NUMBER() OVER (ORDER BY l.FROM_PC, l.TO_PC) AS LINK_N, l.FROM_PC, l.TO_PC, l.LINK_KIND,
       CASE l.LINK_KIND WHEN 'C' THEN 'Par de STP (ligação C)' WHEN 'A' THEN 'Ligação de sinalização ao STP (ligação A, M3UA)'
                        WHEN 'IC' THEN 'Interligação nacional: ISUP sobre SIGTRAN (M3UA)'
                        ELSE 'Trânsito internacional: ISUP internacional e SCCP (MAP de roaming)' END::VARCHAR AS LINK_TYPE,
       GREATEST(a.VALID_FROM, b.VALID_FROM) AS VALID_FROM
FROM l JOIN W_POINT_CODE a ON a.PC_N = l.FROM_PC JOIN W_POINT_CODE b ON b.PC_N = l.TO_PC;

-- ----------------------------------------------------------------------------
-- Content suppliers. The premium packs and the streaming platform in Snow 5 Max are content
-- SnowTelco buys wholesale and resells: Sport TV's sports channels (Sport TV Portugal), the
-- TVCine cinema and series channels (Dreamia, the NOS and AMC Networks joint venture), and
-- Netflix. SnowTelco pays each a monthly fee per subscriber active on the month's last day. The
-- fees are not published: estimates (est.), below SnowTelco's own net prices of EUR 22.76-23.28
-- (sports) and EUR 8.12-8.31 (cinema) a month (catalog_prices.csv). The agreements date from a
-- month before the packs' launch (1 August 2018) and Snow 5 Max's (1 October 2022).
-- ----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_CONTENT_SUPPLY AS
SELECT column1::NUMBER(2, 0) AS SUPPLY_K, column2::VARCHAR AS SUPPLIER, column3::VARCHAR AS LEGAL_NAME, column4::VARCHAR AS COUNTRY_ISO2,
       column5::VARCHAR AS COMPONENT, column6::VARCHAR AS PRODUCT_NAME, column7::NUMBER(10, 2) AS FEE_EUR, column8::DATE AS SINCE_DATE
FROM VALUES
  -- EUR 16.50 per subscriber a month (est.)
  (1, 'Sport TV', 'Sport TV Portugal, S.A.', 'PT', 'TV_SPORTS', 'Distribuição dos canais desportivos Sport TV', 16.50, '2018-07-01'),
  -- EUR 4.20 per subscriber a month (est.)
  (2, 'Dreamia', 'Dreamia - Serviços de Televisão, S.A.', 'PT', 'TV_MOVIES', 'Distribuição dos canais TVCine de cinema e séries', 4.20, '2018-07-01'),
  -- EUR 8.40 per subscriber a month (est.)
  (3, 'Netflix', 'Netflix International B.V.', 'NL', 'STREAMING', 'Revenda do plano Netflix Padrão incluído no Snow 5 Max', 8.40, '2022-09-01');

-- ----------------------------------------------------------------------------
-- Check (fails closed). Every count is relative to the world, so it holds at any scale.
-- ----------------------------------------------------------------------------
WITH dsl AS (
  SELECT COUNT_IF(i.ORDER_TYPE = 'ADESAO') AS PROVIDES FROM W_ORDER_ITEM i WHERE i.COMPONENT = 'DSL_30'
), ended AS (
  SELECT COUNT(*) AS N FROM W_LINE WHERE COMPONENT = 'DSL_30' AND END_DATE IS NOT NULL
), chk AS (
  SELECT
    (SELECT COUNT(*) - COUNT(DISTINCT MEO_ORDER_N) FROM W_MEO_ORDER) + (SELECT COUNT(*) - COUNT(DISTINCT ORDER_KIND || LINE_N) FROM W_MEO_ORDER) AS DUP_ORDERS,
    (SELECT COUNT_IF(ORDER_KIND = 'FORNECIMENTO') FROM W_MEO_ORDER) - (SELECT PROVIDES FROM dsl) AS PROVIDE_GAP,
    (SELECT COUNT_IF(ORDER_KIND = 'CESSACAO') FROM W_MEO_ORDER) - (SELECT N FROM ended) AS CEASE_GAP,
    (SELECT COUNT_IF(COMMITTED_DATE IS NULL OR COMPLETED_TS IS NULL OR SUBMITTED_TS::DATE > COMMITTED_DATE OR COMPLETED_TS > DATEADD(day, 1, p.END_DATE)
                     OR (ORDER_KIND = 'FORNECIMENTO' AND (COMMITTED_DATE > INSTALL_DATE OR COMPLETED_TS >= DATEADD(hour, 9, INSTALL_DATE::TIMESTAMP_NTZ)))
                     OR (NEEDS_VISIT AND VISIT_FROM IS NULL))
     FROM W_MEO_ORDER CROSS JOIN W_PARAM p) AS BAD_ORDER_DATES,
    (SELECT COUNT(*) FROM W_SETTLEMENT) - (SELECT COUNT(*) FROM W_SETTLEMENT_RECON) AS RECON_GAP,
    (SELECT COUNT(*) FROM W_SETTLEMENT_LINE) - (SELECT COUNT(*) FROM W_SETTLEMENT_RECON_LINE) AS RECON_LINE_GAP,
    (SELECT COUNT_IF(PARTNER_AMOUNT_EUR IS NULL OR RECON_DATE IS NULL OR RECON_DATE > p.END_DATE) FROM W_SETTLEMENT_RECON_LINE CROSS JOIN W_PARAM p) AS BAD_RECON_LINES,
    (SELECT COUNT_IF(RESOLVED_DATE < IDENTIFIED_DATE OR (PAID_DATE IS NOT NULL AND (RESOLVED_DATE IS NULL OR RESOLVED_DATE >= PAID_DATE))
                     OR (IS_WITHHELD AND (SETTLEMENT_STATUS <> 'EM_ATRASO' OR RESOLVED_DATE IS NOT NULL)) OR (BY_PARTNER AND NOTICE_TS IS NULL))
     FROM W_SETTLEMENT_DISCREPANCY) AS BAD_DISCREPANCIES,
    (SELECT COUNT(*) FROM W_SETTLEMENT s LEFT JOIN W_SETTLEMENT_DISCREPANCY d ON d.SETTLEMENT_N = s.SETTLEMENT_N AND d.RESOLVED_DATE IS NULL
      WHERE s.STATUS = 'EM_ATRASO' AND d.DISC_N IS NULL) AS OVERDUE_WITHOUT_DISPUTE,
    (SELECT COUNT_IF(AMOUNT_EUR >= 0 OR ISSUE_DATE <= RESOLVED_DATE) FROM W_RECON_ADJUSTMENT) AS BAD_ADJUSTMENTS,
    (SELECT COUNT_IF(DAYS_LATE <= 0 OR RATE_PCT IS NULL OR INTEREST_EUR < 0 OR ISSUE_DATE <= PAID_DATE) FROM W_LATE_INTEREST) AS BAD_INTEREST,
    (SELECT COUNT(*) - COUNT(DISTINCT NOTE_NUMBER) FROM W_LATE_INTEREST) + (SELECT COUNT(*) - COUNT(DISTINCT NUMBER) FROM W_RECON_ADJUSTMENT) AS DUP_NOTES,
    (SELECT COUNT_IF(EMAIL IS NULL OR NOT RLIKE(EMAIL, '[a-z0-9.]+@[a-z0-9.-]+[.][a-z]{2,}')) FROM W_PARTNER_CONTACT) AS BAD_EMAILS,
    (SELECT COUNT(*) - COUNT(DISTINCT EMAIL) FROM W_PARTNER_CONTACT) AS DUP_EMAILS,
    (SELECT COUNT_IF(HAS_POSTAL AND CP4 IS NULL) + COUNT_IF(NOT HAS_POSTAL AND ORG_KIND NOT IN ('OPERADOR_ROAMING', 'OPERADOR_NACIONAL')) FROM W_PARTNER_CONTACT) AS BAD_POSTAL,
    (SELECT COUNT(*) FROM W_PARTNER_SLA s LEFT JOIN (SELECT DISTINCT ORG_KIND FROM W_PARTNER_SLA_TERM) t ON t.ORG_KIND = s.ORG_KIND WHERE t.ORG_KIND IS NULL) AS SLA_WITHOUT_TERMS,
    (SELECT COUNT(*) - COUNT(DISTINCT SCOPE || CODE) FROM W_POINT_CODE) AS DUP_POINT_CODES,
    (SELECT COUNT(*) FROM W_POINT_CODE p LEFT JOIN W_EXT_ORG e ON e.REF_KEY = p.OWNER_KEY AND e.ORG_KIND = 'OPERADOR_NACIONAL'
      WHERE p.OWNER_KEY <> 'SNOWTELCO' AND e.ORG_N IS NULL) AS UNKNOWN_PC_OWNERS,
    (SELECT COUNT(*) FROM W_CONTENT_SUPPLY c LEFT JOIN (SELECT DISTINCT COMPONENT FROM W_LINE) l ON l.COMPONENT = c.COMPONENT WHERE l.COMPONENT IS NULL) AS UNKNOWN_COMPONENTS
)
SELECT IFF(DUP_ORDERS + ABS(PROVIDE_GAP) + ABS(CEASE_GAP) + BAD_ORDER_DATES + ABS(RECON_GAP) + ABS(RECON_LINE_GAP) + BAD_RECON_LINES + BAD_DISCREPANCIES
           + OVERDUE_WITHOUT_DISPUTE + BAD_ADJUSTMENTS + BAD_INTEREST + DUP_NOTES + BAD_EMAILS + DUP_EMAILS + BAD_POSTAL + SLA_WITHOUT_TERMS
           + DUP_POINT_CODES + UNKNOWN_PC_OWNERS + UNKNOWN_COMPONENTS > 0,
           'CHECK FAILED (wholesale): duplicate orders ' || DUP_ORDERS || ', provides vs ADSL sign-ups ' || PROVIDE_GAP || ', cessations vs ADSL lines ended '
             || CEASE_GAP || ', order dates out of order ' || BAD_ORDER_DATES || ', settlements without reconciliation ' || RECON_GAP
             || ', lines without partner figures ' || RECON_LINE_GAP || ', bad reconciliation lines ' || BAD_RECON_LINES || ', bad discrepancies '
             || BAD_DISCREPANCIES || ', overdue without a dispute ' || OVERDUE_WITHOUT_DISPUTE || ', bad correcting notes ' || BAD_ADJUSTMENTS
             || ', bad interest notes ' || BAD_INTEREST || ', duplicate note numbers ' || DUP_NOTES || ', bad e-mails ' || BAD_EMAILS || ', duplicate e-mails '
             || DUP_EMAILS || ', bad postal contacts ' || BAD_POSTAL || ', SLAs without terms ' || SLA_WITHOUT_TERMS || ', duplicate point codes '
             || DUP_POINT_CODES || ', unknown point code owners ' || UNKNOWN_PC_OWNERS || ', unknown content components ' || UNKNOWN_COMPONENTS,
           'wholesale OK: ' || (SELECT COUNT_IF(ORDER_KIND = 'FORNECIMENTO') FROM W_MEO_ORDER) || ' provides (' || (SELECT COUNT_IF(NEEDS_VISIT) FROM W_MEO_ORDER)
             || ' with a MEO visit) and ' || (SELECT COUNT_IF(ORDER_KIND = 'CESSACAO') FROM W_MEO_ORDER) || ' cessations to MEO; '
             || (SELECT COUNT(*) FROM W_SETTLEMENT_RECON) || ' reconciliations, ' || (SELECT COUNT(*) FROM W_SETTLEMENT_DISCREPANCY) || ' discrepancies ('
             || (SELECT COUNT_IF(BY_PARTNER) FROM W_SETTLEMENT_DISCREPANCY) || ' from partner notices, ' || (SELECT COUNT_IF(RESOLVED_DATE IS NULL) FROM W_SETTLEMENT_DISCREPANCY)
             || ' open), ' || (SELECT COUNT(*) FROM W_RECON_ADJUSTMENT) || ' correcting notes (EUR ' || (SELECT COALESCE(SUM(AMOUNT_EUR), 0) FROM W_RECON_ADJUSTMENT)
             || '); ' || (SELECT COUNT(*) FROM W_LATE_INTEREST) || ' interest notes (EUR ' || (SELECT COALESCE(SUM(TOTAL_EUR), 0) FROM W_LATE_INTEREST) || ', '
             || (SELECT COUNT_IF(CREDITOR = 'SNOWTELCO') FROM W_LATE_INTEREST) || ' by SnowTelco); ' || (SELECT COUNT(*) FROM W_PARTNER_SLA) || ' partner SLAs; '
             || (SELECT COUNT(*) FROM W_PARTNER_CONTACT) || ' partner contacts (' || (SELECT COUNT_IF(HAS_POSTAL) FROM W_PARTNER_CONTACT) || ' with a postal address); '
             || (SELECT COUNT(*) FROM W_POINT_CODE) || ' point codes, ' || (SELECT COUNT(*) FROM W_POINT_CODE_LINK) || ' signalling links; '
             || (SELECT COUNT(*) FROM W_CONTENT_SUPPLY) || ' content supplies')
FROM chk;
