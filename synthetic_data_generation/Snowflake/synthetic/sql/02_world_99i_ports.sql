-- =============================================================================
-- SnowTelco world model, part 9i (data release V5): late number ports and their compensation.
-- Built after every other layer, it only creates its own tables:
-- * W_PORT_DELAY: the ports (W_PORT) whose number moved after the deadline, and the fixed
--   port-ins whose installation visit failed and was rescheduled, with the request's dates,
--   the regime that governed it, who was at fault and the compensation owed.
-- * W_PORT_COMPENSATION: the compensations SnowTelco owes its own customers (one per request)
--   and the payments that settled them.
-- * W_PORT_DELAY_STEP: those requests' steps, in place of W_PORT_STEP's (02_world_99h).
-- Until V5 every port fell on the agreed day (loads/products.py dates the request 1 to 3 days
-- before it), so none of ANACOM's compensation rules ever applied. Labels start with 99i_.
-- Rates and rules marked (est.) are estimates.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- -----------------------------------------------------------------------------
-- Late ports. Regulamento n.º 38/2025 (from 9 November 2025): the number moves on the day agreed
-- with the holder and at the latest one working day after it (art. 11.º, n.º 7; with a physical
-- intervention, one working day after it, n.º 8); the recipient sends the electronic request at
-- least 24 working hours before the window (n.º 5). For each complete day late the recipient
-- pays the holder 3 euros per number (art. 29.º, n.º 2, a)), and a donor at fault reimburses the
-- recipient (n.º 5). Under Regulamento n.º 58/2005 the number moved on the day asked for, and the
-- recipient paid 2.5 euros a day (W_PORT_RULE, est.). The regime is the one in force on the day of
-- the request. Neither regulation's compensation is excluded for business holders here: their
-- contracts with SnowTelco set no other one for porting (art. 29.º, n.º 4; est.).
-- A coherent request (art. 28.º: a holder's numbers of one kind, to or from one operator on one
-- day) is late as a whole. No Portuguese source counts late ports, so the shares are estimates:
-- 0.5% of mobile requests, 2% of fixed port-outs (the recipient installs its access first), none
-- of the fixed port-ins, which move with SnowTelco's installation (n.º 8: their failed visits are
-- below). Days late (est.): 1 (55%), 2 (25%), 3 (10%), 4-7 (8%), 8-15 (2%). From the port day P
-- back: the deadline D is the last working day at least that many complete days before P; the
-- agreed day A is the working day before D (38/2025) or D itself (58/2005); the request 2-3
-- working days before A (38/2025, for the 24 hours' notice) or 1-3 (58/2005). A request falls on
-- or after the sales order (port-in) or the line's start (port-out), within the data and after
-- the other operator launched, and after any earlier refused or withdrawn attempt ended
-- (W_PORT_ATTEMPT); the share is drawn among the requests of its kind that allow that, so late
-- ports are those with a longer wait, as late ports have. At fault (est.): the recipient 55% (a
-- wrong electronic request sent again, a failed activation; for a fixed port-out its
-- intervention after the window), the donor 45% (a late answer, a failed deactivation).
-- Rescheduled installations. A fixed port-in moves the day SnowTelco's technician installs the
-- access (02_world_85). When the first visit failed, the request was agreed for that visit's day
-- (A, from the sales order) and moved to the second one (P): a reprogrammed request (version 2).
-- From 9 November 2025, when the reason was not the holder's (anything but 'Cliente ausente'),
-- SnowTelco pays 10 euros (art. 29.º, n.º 3).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_PORT_DELAY AS
WITH par AS (
  SELECT START_DATE AS D0, END_DATE AS D1 FROM W_PARAM
), od AS (
  SELECT OFFICE_IDX, D FROM W_CAL WHERE IS_OFFICE_DAY
), rate AS (
  -- share of requests ported late (est.)
  SELECT column1::VARCHAR AS DIRECTION, column2::VARCHAR AS LINE_TYPE, column3::FLOAT AS LATE_SHARE
  FROM VALUES ('IN', 'MOBILE', 0.005), ('OUT', 'MOBILE', 0.005), ('OUT', 'FIXED_VOICE', 0.02), ('IN', 'FIXED_VOICE', 0)
), att AS (
  SELECT LINE_N, DIR_K, MAX(COALESCE(CANCELLED_TS, ANSWER_TS)) AS ENDED_TS FROM W_PORT_ATTEMPT GROUP BY 1, 2
), ord AS (
  SELECT i.LINE_N, o.ORDER_N, o.ORDER_DATE FROM W_ORDER_ITEM i JOIN W_ORDER o ON o.ORDER_N = i.ORDER_N
  WHERE i.ORDER_TYPE <> 'CESSACAO'
  QUALIFY ROW_NUMBER() OVER (PARTITION BY i.LINE_N ORDER BY o.ORDER_DATE, o.ORDER_N) = 1
), p AS (
  SELECT p.DIRECTION, IFF(p.DIRECTION = 'IN', 1, 2) AS DIR_K, p.LINE_N, l.LINE_SEQ, l.LINE_SEQ * 10 + IFF(p.DIRECTION = 'IN', 1, 2) AS REQ_N,
         p.CUST_N, p.PHONE_NUMBER, p.PORT_DATE, p.OTHER_OPERATOR, p.LINE_TYPE, c.PAYMENT_METHOD = 'SALDO' AS IS_PREPAID,
         -- the request day loads/products.py gives a port that was on time
         DATEADD(day, -1 - MOD(ABS(HASH(p.LINE_N, 'portreq')), 3), p.PORT_DATE) AS REQ0,
         IFF(p.DIRECTION = 'IN', o.ORDER_DATE, l.START_DATE) AS NOT_BEFORE, o.ORDER_N, att.ENDED_TS AS ATTEMPT_ENDED_TS
  FROM W_PORT p
  JOIN W_LINE l ON l.LINE_N = p.LINE_N
  JOIN W_CUSTOMER c ON c.CUST_N = p.CUST_N
  LEFT JOIN ord o ON o.LINE_N = p.LINE_N AND p.DIRECTION = 'IN'
  LEFT JOIN att ON att.LINE_N = p.LINE_N AND att.DIR_K = IFF(p.DIRECTION = 'IN', 1, 2)
), g AS (
  -- coherent requests, numbered by their first number's request (products.py's PORT_REQUEST n)
  SELECT DIRECTION, DIR_K, CUST_N, LINE_TYPE, OTHER_OPERATOR, PORT_DATE, BOOLOR_AGG(IS_PREPAID) AS IS_PREPAID, MIN(REQ_N) AS GROUP_N,
         COUNT(*) AS NUMBERS, MAX(NOT_BEFORE) AS NOT_BEFORE, MAX(ATTEMPT_ENDED_TS) AS ATTEMPT_ENDED_TS
  FROM p GROUP BY DIRECTION, DIR_K, CUST_N, LINE_TYPE, OTHER_OPERATOR, PORT_DATE
), k AS (
  SELECT g.*,
         CASE WHEN SYN_U(g.GROUP_N, '99i_days') < 0.55 THEN 1 WHEN SYN_U(g.GROUP_N, '99i_days') < 0.80 THEN 2
              WHEN SYN_U(g.GROUP_N, '99i_days') < 0.90 THEN 3
              WHEN SYN_U(g.GROUP_N, '99i_days') < 0.98 THEN 4 + FLOOR(4 * SYN_U(g.GROUP_N, '99i_days2'))
              ELSE 8 + FLOOR(8 * SYN_U(g.GROUP_N, '99i_days2')) END::INT AS K
  FROM g
), dd AS (
  SELECT k.*, c.PREV_OFFICE_DAY AS DUE_DATE, cd.OFFICE_IDX AS DUE_IDX
  FROM k JOIN W_CAL c ON c.D = DATEADD(day, -1 - k.K, k.PORT_DATE) JOIN W_CAL cd ON cd.D = c.PREV_OFFICE_DAY
), v AS (
  SELECT dd.*, a38.D AS A38, r38.D AS R38, r58.D AS R58
  FROM dd
  JOIN od a38 ON a38.OFFICE_IDX = dd.DUE_IDX - 1
  JOIN od r38 ON r38.OFFICE_IDX = dd.DUE_IDX - 1 - (2 + FLOOR(2 * SYN_U(dd.GROUP_N, '99i_lead')))::INT
  JOIN od r58 ON r58.OFFICE_IDX = dd.DUE_IDX - (1 + FLOOR(3 * SYN_U(dd.GROUP_N, '99i_lead')))::INT
), c AS (
  -- a request whose regime would differ under the two readings (around 9 November 2025) is never late
  SELECT v.*, CASE WHEN v.R38 >= '2025-11-09' THEN '38/2025' WHEN v.R58 < '2025-11-09' THEN '58/2005' END AS REGIME,
         IFF(v.R38 >= '2025-11-09', v.R38, v.R58) AS REQUEST_DATE, IFF(v.R38 >= '2025-11-09', v.A38, v.DUE_DATE) AS AGREED_DATE
  FROM v
), f AS (
  SELECT c.*, r.LATE_SHARE,
         COALESCE(c.REGIME IS NOT NULL AND r.LATE_SHARE > 0 AND c.REQUEST_DATE >= par.D0 AND c.REQUEST_DATE >= c.NOT_BEFORE
                  AND c.REQUEST_DATE >= COALESCE(rc.COMMERCIAL_LAUNCH_DATE, '1990-01-01')
                  AND COALESCE(c.ATTEMPT_ENDED_TS < c.REQUEST_DATE::TIMESTAMP_NTZ, TRUE), FALSE) AS FEASIBLE
  FROM c CROSS JOIN par
  JOIN rate r ON r.DIRECTION = c.DIRECTION AND r.LINE_TYPE = c.LINE_TYPE
  LEFT JOIN REF_COMPETITOR rc ON rc.OPERATOR = c.OTHER_OPERATOR
), s AS (
  SELECT f.*, LEAST(1, f.LATE_SHARE * COUNT(*) OVER (PARTITION BY f.DIRECTION, f.LINE_TYPE, f.IS_PREPAID)
                       / NULLIF(COUNT_IF(f.FEASIBLE) OVER (PARTITION BY f.DIRECTION, f.LINE_TYPE, f.IS_PREPAID), 0)) AS P_LATE
  FROM f
), late AS (
  SELECT s.*, IFF(SYN_U(s.GROUP_N, '99i_fault') < 0.55, 'RECETOR', 'DOADOR') AS FAULT_SIDE, SYN_U(s.GROUP_N, '99i_cause') AS U_CAUSE
  FROM s WHERE s.FEASIBLE AND SYN_U(s.GROUP_N, '99i_late') < s.P_LATE
), atr AS (
  SELECT p.LINE_N, p.LINE_SEQ, p.DIR_K, p.REQ_N, p.DIRECTION, p.CUST_N, p.PHONE_NUMBER, p.LINE_TYPE, p.OTHER_OPERATOR, p.PORT_DATE, p.REQ0,
         p.ORDER_N, l.GROUP_N, l.NUMBERS, 'ATRASO' AS KIND, l.REGIME, l.REQUEST_DATE, l.AGREED_DATE, l.DUE_DATE,
         l.AGREED_DATE AS PROGRAM_DATE, '1' AS VERSION, DATEDIFF(day, l.DUE_DATE, p.PORT_DATE) - 1 AS DAYS_LATE, l.FAULT_SIDE,
         CASE WHEN l.FAULT_SIDE = 'RECETOR' THEN IFF(p.DIRECTION = 'IN', 'SNOWTELCO', p.OTHER_OPERATOR)
              ELSE IFF(p.DIRECTION = 'IN', p.OTHER_OPERATOR, 'SNOWTELCO') END AS AT_FAULT,
         CASE WHEN l.FAULT_SIDE = 'RECETOR' AND p.LINE_TYPE = 'FIXED_VOICE' THEN 'Intervenção do prestador recetor concluída depois da janela acordada'
              WHEN l.FAULT_SIDE = 'RECETOR' THEN IFF(l.U_CAUSE < 0.5, 'Pedido eletrónico com dados incorretos, corrigido e reenviado pelo prestador recetor',
                                                     'Falha na ativação do número na rede do prestador recetor')
              ELSE IFF(l.U_CAUSE < 0.5, 'Resposta do prestador doador fora de prazo', 'Falha na desativação do número na rede do prestador doador')
         END AS CAUSE,
         NULL::NUMBER AS VISIT_N, NULL::VARCHAR AS VISIT_FAIL_REASON, NULL::TIMESTAMP_NTZ AS VISIT_END_TS,
         IFF(l.REGIME = '38/2025', 'PORT-38-COMP-ATRASO', 'PORT-58-COMP-ATRASO') AS COMP_RULE_CODE, p.PORT_DATE AS FACT_DATE
  FROM late l
  JOIN p ON p.DIRECTION = l.DIRECTION AND p.CUST_N = l.CUST_N AND p.LINE_TYPE = l.LINE_TYPE AND p.OTHER_OPERATOR = l.OTHER_OPERATOR
        AND p.PORT_DATE = l.PORT_DATE
), rs AS (
  SELECT p.*, w.WORK_ORDER_N, w.REQUESTED_ON, v1.VISIT_N, v1.SLOT_DATE AS V1_DATE, v1.FAIL_REASON,
         DATEADD(minute, ROUND(60 * v1.DURATION_H)::INT, v1.ARRIVED_TS) AS V1_END_TS
  FROM p
  JOIN W_WORK_ORDER w ON w.ORDER_N = p.ORDER_N AND w.WORK_TYPE = 'INSTALACAO' AND w.FIRST_FAILS
  JOIN W_VISIT v1 ON v1.WORK_ORDER_N = w.WORK_ORDER_N AND v1.VISIT_K = 1
  JOIN W_VISIT v2 ON v2.WORK_ORDER_N = w.WORK_ORDER_N AND v2.VISIT_K = 2 AND v2.SLOT_DATE = p.PORT_DATE
  WHERE p.DIRECTION = 'IN' AND p.LINE_TYPE = 'FIXED_VOICE' AND w.REQUESTED_ON < v1.SLOT_DATE
), rg AS (
  -- one intervention per work order, whatever numbers it ports
  SELECT rs.*, MIN(rs.REQ_N) OVER (PARTITION BY rs.WORK_ORDER_N) AS GROUP_N, COUNT(*) OVER (PARTITION BY rs.WORK_ORDER_N) AS NUMBERS,
         MAX(rs.ATTEMPT_ENDED_TS) OVER (PARTITION BY rs.WORK_ORDER_N) AS GROUP_ATTEMPT_ENDED_TS
  FROM rs
), rea AS (
  SELECT rg.LINE_N, rg.LINE_SEQ, rg.DIR_K, rg.REQ_N, rg.DIRECTION, rg.CUST_N, rg.PHONE_NUMBER, rg.LINE_TYPE, rg.OTHER_OPERATOR, rg.PORT_DATE,
         rg.REQ0, rg.ORDER_N, rg.GROUP_N, rg.NUMBERS, 'REAGENDAMENTO' AS KIND,
         IFF(rg.REQUESTED_ON >= '2025-11-09', '38/2025', '58/2005') AS REGIME, rg.REQUESTED_ON AS REQUEST_DATE, rg.V1_DATE AS AGREED_DATE,
         NULL::DATE AS DUE_DATE, rg.PORT_DATE AS PROGRAM_DATE, '2' AS VERSION, NULL::INT AS DAYS_LATE,
         IFF(rg.FAIL_REASON = 'Cliente ausente', 'CLIENTE', 'RECETOR') AS FAULT_SIDE,
         IFF(rg.FAIL_REASON = 'Cliente ausente', 'CLIENTE', 'SNOWTELCO') AS AT_FAULT, rg.FAIL_REASON AS CAUSE,
         rg.VISIT_N, rg.FAIL_REASON AS VISIT_FAIL_REASON, rg.V1_END_TS AS VISIT_END_TS,
         IFF(rg.REQUESTED_ON >= '2025-11-09' AND rg.FAIL_REASON <> 'Cliente ausente', 'PORT-38-COMP-AGENDAMENTO', NULL) AS COMP_RULE_CODE,
         rg.V1_DATE AS FACT_DATE
  FROM rg CROSS JOIN par
  LEFT JOIN REF_COMPETITOR rc ON rc.OPERATOR = rg.OTHER_OPERATOR
  WHERE rg.REQUESTED_ON >= par.D0 AND rg.REQUESTED_ON >= COALESCE(rc.COMMERCIAL_LAUNCH_DATE, '1990-01-01')
    AND COALESCE(rg.GROUP_ATTEMPT_ENDED_TS < rg.REQUESTED_ON::TIMESTAMP_NTZ, TRUE)
), x AS (
  SELECT * FROM atr UNION ALL SELECT * FROM rea
), m AS (
  -- money: per number for a delay (the rule's euros a day), per intervention for a failed visit
  SELECT x.*, IFF(x.KIND = 'ATRASO', x.DAYS_LATE * r.VALUE_TO::NUMBER(6, 2), NULL)::NUMBER(10, 2) AS COMP_EUR,
         IFF(x.KIND = 'ATRASO', SUM(x.DAYS_LATE * r.VALUE_TO::NUMBER(6, 2)) OVER (PARTITION BY x.GROUP_N), r.VALUE_TO::NUMBER(6, 2))::NUMBER(10, 2) AS GROUP_COMP_EUR,
         IFF(x.COMP_RULE_CODE IS NULL, NULL, IFF(x.DIRECTION = 'IN', 'SNOWTELCO', x.OTHER_OPERATOR)) AS COMP_PAYER
  FROM x LEFT JOIN W_PORT_RULE r ON r.CODE = x.COMP_RULE_CODE
), pd AS (
  -- SnowTelco pays its holders 3 to 15 working days after the fact (est.; the rule allows 30 days)
  SELECT m.*, IFF(m.COMP_PAYER = 'SNOWTELCO', pay.D, NULL) AS PAY_DATE
  FROM m JOIN W_CAL cf ON cf.D = m.FACT_DATE
  JOIN od pay ON pay.OFFICE_IDX = cf.OFFICE_IDX + (3 + FLOOR(13 * SYN_U(m.GROUP_N, '99i_pay')))::INT
)
-- A donor at fault reimburses the recipient (est. for 58/2005): SnowTelco, as recipient, asks for it
-- after paying and is paid 10 to 40 working days later; as donor it pays the recipient 20 to 60
-- working days after the port (est.; the rule allows 60 days from the recipient's request).
SELECT pd.LINE_N, pd.LINE_SEQ, pd.DIR_K, pd.REQ_N, pd.DIRECTION, pd.CUST_N, pd.PHONE_NUMBER, pd.LINE_TYPE, pd.OTHER_OPERATOR, pd.PORT_DATE,
       pd.GROUP_N, pd.NUMBERS::NUMBER(6, 0) AS GROUP_NUMBERS, pd.KIND::VARCHAR AS KIND, pd.REGIME::VARCHAR AS REGIME, pd.REQUEST_DATE,
       DATEDIFF(day, pd.REQ0, pd.REQUEST_DATE)::NUMBER(4, 0) AS REQUEST_SHIFT_DAYS, pd.AGREED_DATE, pd.DUE_DATE, pd.PROGRAM_DATE,
       pd.VERSION::VARCHAR AS VERSION, pd.DAYS_LATE::NUMBER(4, 0) AS DAYS_LATE, pd.FAULT_SIDE::VARCHAR AS FAULT_SIDE,
       pd.AT_FAULT::VARCHAR AS AT_FAULT, pd.CAUSE::VARCHAR AS CAUSE, pd.ORDER_N, pd.VISIT_N, pd.VISIT_FAIL_REASON, pd.VISIT_END_TS,
       pd.COMP_RULE_CODE::VARCHAR AS COMP_RULE_CODE, pd.COMP_EUR, pd.GROUP_COMP_EUR, pd.COMP_PAYER::VARCHAR AS COMP_PAYER, pd.FACT_DATE,
       pd.PAY_DATE,
       IFF(pd.KIND = 'ATRASO' AND pd.FAULT_SIDE = 'DOADOR', IFF(pd.DIRECTION = 'IN', pd.OTHER_OPERATOR, 'SNOWTELCO'), NULL)::VARCHAR AS REIMB_BY,
       IFF(pd.KIND = 'ATRASO' AND pd.FAULT_SIDE = 'DOADOR', IFF(pd.DIRECTION = 'IN', 'SNOWTELCO', pd.OTHER_OPERATOR), NULL)::VARCHAR AS REIMB_TO,
       IFF(pd.KIND = 'ATRASO' AND pd.FAULT_SIDE = 'DOADOR', rb.D, NULL) AS REIMB_DATE
FROM pd
LEFT JOIN W_CAL cb ON cb.D = IFF(pd.DIRECTION = 'IN', pd.PAY_DATE, pd.PORT_DATE)
LEFT JOIN od rb ON rb.OFFICE_IDX = cb.OFFICE_IDX + IFF(pd.DIRECTION = 'IN', 10 + FLOOR(31 * SYN_U(pd.GROUP_N, '99i_reimb')),
                                                         20 + FLOOR(41 * SYN_U(pd.GROUP_N, '99i_reimb')))::INT;

-- -----------------------------------------------------------------------------
-- SnowTelco's compensations to its holders (port-ins), one per request (a failed visit: per
-- intervention). Regulamento 38/2025, art. 29.º, n.º 7 has them paid unasked, by a credit on the
-- recipient's next bill or, with no contract that allows it, by any means within 30 days. A
-- credit on the next bill is what an operator would do for a postpaid holder, but the bills are
-- built first (02_world_70) and a new bill line would renumber every charge, so here SnowTelco
-- pays them all as it pays refunds (02_world_99f): to the IBAN of the direct-debit mandate, by
-- MB WAY, by transfer to the IBAN a Multibanco, card or bank-transfer payer gives, and a
-- prepaid holder by MB WAY to the ported number (est.; not as prepaid credit, whose balance
-- 02_world_99f follows). Payments due after the end of the data are still to be made. Each
-- payment is numbered without gaps per year (CMP series).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_PORT_COMPENSATION AS
WITH c AS (
  SELECT d.GROUP_N AS COMP_N, d.GROUP_N, d.KIND, d.CUST_N, d.REGIME, d.COMP_RULE_CODE AS RULE_CODE, d.GROUP_NUMBERS AS NUMBERS,
         d.DAYS_LATE, d.GROUP_COMP_EUR AS AMOUNT, d.FACT_DATE, DATEADD(day, 30, d.FACT_DATE) AS DUE_BY, d.PAY_DATE, d.PORT_DATE,
         d.LINE_SEQ AS FIRST_SEQ, d.LINE_N AS FIRST_LINE_N, cu.PAYMENT_METHOD, sa.ACCOUNT_N, d.PAY_DATE <= par.END_DATE AS IS_PAID
  FROM W_PORT_DELAY d
  CROSS JOIN W_PARAM par
  JOIN W_CUSTOMER cu ON cu.CUST_N = d.CUST_N
  JOIN W_LINE l ON l.LINE_N = d.LINE_N
  LEFT JOIN W_SUB_ACCOUNT sa ON sa.SUB_N = l.SUB_N
  WHERE d.COMP_PAYER = 'SNOWTELCO' AND d.REQ_N = d.GROUP_N
)
SELECT c.*,
       CASE c.PAYMENT_METHOD WHEN 'DEBITO_DIRETO' THEN 'Transferência para o IBAN da autorização de débito' WHEN 'MBWAY' THEN 'MB WAY'
                             WHEN 'SALDO' THEN 'MB WAY para o número portado'
                             ELSE 'Transferência para o IBAN indicado pelo cliente' END::VARCHAR AS PAY_VIA,
       IFF(c.IS_PAID, 'CMP ' || YEAR(c.PAY_DATE) || '/'
                      || LPAD(ROW_NUMBER() OVER (PARTITION BY YEAR(c.PAY_DATE), c.IS_PAID ORDER BY c.PAY_DATE, c.COMP_N)::VARCHAR, 6, '0'),
           NULL)::VARCHAR AS PAYMENT_NO
FROM c;

-- -----------------------------------------------------------------------------
-- The steps of those requests, in place of W_PORT_STEP's attempt 0 (care_detail.py loads these
-- for them): submitted on the request day (the time of day W_PORT_STEP drew, not before the sales
-- order), validated and scheduled as long after as there, before the agreed day; completed on the
-- port day; then late (when the deadline passed) or rescheduled (when the visit failed), with
-- the compensation rule; compensated (SnowTelco's payment) and reimbursed (between operators),
-- when that happened within the data.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_PORT_DELAY_STEP AS
WITH o AS (
  SELECT d.*, s1.STEP_TS AS S1O, s2.STEP_TS AS S2O, s3.STEP_TS AS S3O, ord.ORDER_DATE, so.START_TS AS ORDER_TS,
         c.AMOUNT AS PAID_EUR, c.PAYMENT_NO, c.PAY_VIA
  FROM W_PORT_DELAY d
  JOIN W_PORT_STEP s1 ON s1.LINE_N = d.LINE_N AND s1.DIR_K = d.DIR_K AND s1.ATTEMPT = 0 AND s1.STEP_K = 1
  JOIN W_PORT_STEP s2 ON s2.LINE_N = d.LINE_N AND s2.DIR_K = d.DIR_K AND s2.ATTEMPT = 0 AND s2.STEP_K = 2
  JOIN W_PORT_STEP s3 ON s3.LINE_N = d.LINE_N AND s3.DIR_K = d.DIR_K AND s3.ATTEMPT = 0 AND s3.STEP_K = 3
  LEFT JOIN W_ORDER ord ON ord.ORDER_N = d.ORDER_N
  LEFT JOIN W_SERVICE_ORDER so ON so.ORDER_N = d.ORDER_N
  LEFT JOIN W_PORT_COMPENSATION c ON c.GROUP_N = d.GROUP_N AND c.IS_PAID
), t1 AS (
  -- at least three hours before the agreed day, so the answer still comes before the window
  SELECT o.*,
         LEAST(DATEADD(minute, 1439, o.REQUEST_DATE::TIMESTAMP_NTZ), DATEADD(hour, -3, o.AGREED_DATE::TIMESTAMP_NTZ),
               IFF(o.ORDER_DATE = o.REQUEST_DATE, GREATEST(DATEADD(day, o.REQUEST_SHIFT_DAYS, o.S1O), DATEADD(minute, 5, o.ORDER_TS)),
                   DATEADD(day, o.REQUEST_SHIFT_DAYS, o.S1O))) AS S1
  FROM o
), t AS (
  SELECT t1.*, DATEADD(second, DATEDIFF(second, t1.S1O, t1.S2O), t1.S1) AS S2,
         GREATEST(DATEADD(second, DATEDIFF(second, t1.S1O, t1.S2O), t1.S1),
                  LEAST(DATEADD(second, DATEDIFF(second, t1.S2O, t1.S3O), DATEADD(second, DATEDIFF(second, t1.S1O, t1.S2O), t1.S1)),
                        DATEADD(minute, -30, t1.AGREED_DATE::TIMESTAMP_NTZ))) AS S3
  FROM t1
), steps AS (
  SELECT LINE_N, LINE_SEQ, DIR_K, 1 AS STEP_K, 'Submetido' AS STATUS, S1 AS STEP_TS, IFF(DIRECTION = 'IN', 'SNOWTELCO', OTHER_OPERATOR) AS ACTOR,
         NULL AS RULE_CODE, NULL AS DETAIL FROM t
  UNION ALL SELECT LINE_N, LINE_SEQ, DIR_K, 2, 'Validado', S2, 'SNOWTELCO', NULL, NULL FROM t
  UNION ALL SELECT LINE_N, LINE_SEQ, DIR_K, 3, 'Agendado', S3, IFF(DIRECTION = 'IN', OTHER_OPERATOR, 'SNOWTELCO'), NULL,
                   'Janela de portabilidade em ' || TO_VARCHAR(AGREED_DATE, 'DD-MM-YYYY') FROM t
  UNION ALL SELECT LINE_N, LINE_SEQ, DIR_K, 4, 'Concluído', PORT_DATE::TIMESTAMP_NTZ, IFF(DIRECTION = 'IN', 'SNOWTELCO', OTHER_OPERATOR), NULL,
                   IFF(KIND = 'REAGENDAMENTO', 'Portado na nova data acordada (' || TO_VARCHAR(PORT_DATE, 'DD-MM-YYYY') || ')', NULL) FROM t
  UNION ALL SELECT LINE_N, LINE_SEQ, DIR_K, 5, 'Atrasado', DATEADD(day, 1, DUE_DATE)::TIMESTAMP_NTZ, AT_FAULT, COMP_RULE_CODE,
                   'Janela acordada para ' || TO_VARCHAR(AGREED_DATE, 'DD-MM-YYYY') || ', prazo até ' || TO_VARCHAR(DUE_DATE, 'DD-MM-YYYY') || '; '
                   || DAYS_LATE || IFF(DAYS_LATE = 1, ' dia completo', ' dias completos') || ' de atraso: ' || CAUSE
  FROM t WHERE KIND = 'ATRASO'
  UNION ALL SELECT LINE_N, LINE_SEQ, DIR_K, 5, 'Reagendado', VISIT_END_TS, 'SNOWTELCO', COMP_RULE_CODE,
                   'Intervenção de ' || TO_VARCHAR(AGREED_DATE, 'DD-MM-YYYY') || ' não realizada (' || VISIT_FAIL_REASON || '); remarcada para '
                   || TO_VARCHAR(PORT_DATE, 'DD-MM-YYYY')
  FROM t WHERE KIND = 'REAGENDAMENTO'
  UNION ALL SELECT LINE_N, LINE_SEQ, DIR_K, 6, 'Compensado', DATEADD(hour, 10, PAY_DATE::TIMESTAMP_NTZ), 'SNOWTELCO', NULL,
                   'Compensação de ' || TO_VARCHAR(PAID_EUR, 'FM9990.00') || ' EUR paga ao titular (' || PAYMENT_NO || ', ' || PAY_VIA || ')'
  FROM t WHERE PAYMENT_NO IS NOT NULL
  UNION ALL SELECT LINE_N, LINE_SEQ, DIR_K, 7, 'Ressarcido', DATEADD(hour, 11, REIMB_DATE::TIMESTAMP_NTZ), REIMB_BY, NULL,
                   IFF(REIMB_BY = 'SNOWTELCO', 'A SnowTelco (prestador doador) ressarciu a ' || REIMB_TO, REIMB_BY || ' (prestador doador) ressarciu a SnowTelco')
                   || ' dos ' || TO_VARCHAR(GROUP_COMP_EUR, 'FM9990.00') || ' EUR de compensação ao titular ('
                   || IFF(REGIME = '38/2025', 'Regulamento n.º 38/2025, art. 29.º, n.º 5', 'Regulamento n.º 58/2005') || ')'
  FROM t WHERE REIMB_DATE <= (SELECT END_DATE FROM W_PARAM)
)
SELECT LINE_N, LINE_SEQ, DIR_K, 0::NUMBER(2, 0) AS ATTEMPT, STEP_K::NUMBER(2, 0) AS STEP_K, STATUS::VARCHAR AS STATUS, STEP_TS,
       ACTOR::VARCHAR AS ACTOR, RULE_CODE::VARCHAR AS RULE_CODE, DETAIL::VARCHAR AS DETAIL
FROM steps;

-- Checks: dates in order and within bounds, compensation by the rule, payments within 30 days and
-- summing to what is owed, every request's steps; and, at full scale, the late shares.
SELECT CASE
         WHEN (SELECT COUNT_IF(KIND = 'ATRASO' AND NOT (REQUEST_DATE < AGREED_DATE AND AGREED_DATE <= DUE_DATE AND DATEADD(day, 1, DUE_DATE) < PORT_DATE
                                                         AND DAYS_LATE = DATEDIFF(day, DUE_DATE, PORT_DATE) - 1 AND DAYS_LATE >= 1 AND PROGRAM_DATE = AGREED_DATE))
                       + COUNT_IF(KIND = 'REAGENDAMENTO' AND NOT (REQUEST_DATE < AGREED_DATE AND AGREED_DATE < PORT_DATE AND PROGRAM_DATE = PORT_DATE))
               FROM W_PORT_DELAY) > 0
           THEN 'CHECK FAILED (ports): late or rescheduled requests with dates out of order'
         WHEN (SELECT COUNT(*) FROM W_PORT_DELAY d JOIN W_LINE l ON l.LINE_N = d.LINE_N LEFT JOIN W_ORDER o ON o.ORDER_N = d.ORDER_N
               LEFT JOIN REF_COMPETITOR rc ON rc.OPERATOR = d.OTHER_OPERATOR
               WHERE d.REQUEST_DATE < (SELECT START_DATE FROM W_PARAM) OR d.REQUEST_DATE < COALESCE(rc.COMMERCIAL_LAUNCH_DATE, '1990-01-01')
                  OR (d.DIRECTION = 'IN' AND (o.ORDER_DATE IS NULL OR d.REQUEST_DATE < o.ORDER_DATE))
                  OR (d.DIRECTION = 'OUT' AND d.REQUEST_DATE < l.START_DATE)) > 0
           THEN 'CHECK FAILED (ports): requests before the data, the other operator''s launch, the sales order or the line'
         WHEN (SELECT COUNT(*) FROM W_PORT_DELAY d JOIN W_PORT_ATTEMPT a ON a.LINE_N = d.LINE_N AND a.DIR_K = d.DIR_K
               WHERE COALESCE(a.CANCELLED_TS, a.ANSWER_TS) >= d.REQUEST_DATE::TIMESTAMP_NTZ) > 0
           THEN 'CHECK FAILED (ports): an earlier attempt ends after the late request was made'
         WHEN (SELECT COUNT(*) FROM W_PORT_DELAY d LEFT JOIN W_PORT_RULE r ON r.CODE = d.COMP_RULE_CODE
               WHERE (d.KIND = 'ATRASO' AND (r.CODE IS NULL OR d.COMP_EUR <> d.DAYS_LATE * r.VALUE_TO::NUMBER(6, 2)))
                  OR (d.KIND = 'REAGENDAMENTO' AND d.COMP_RULE_CODE IS NOT NULL AND d.GROUP_COMP_EUR <> r.VALUE_TO::NUMBER(6, 2))
                  OR (d.COMP_RULE_CODE IS NOT NULL AND d.COMP_RULE_CODE NOT LIKE IFF(d.REGIME = '38/2025', 'PORT-38-%', 'PORT-58-%'))) > 0
           THEN 'CHECK FAILED (ports): compensation not as the rule sets it'
         WHEN (SELECT COUNT(*) FROM W_PORT_COMPENSATION c
               LEFT JOIN (SELECT GROUP_N, SUM(COMP_EUR) AS S, ANY_VALUE(KIND) AS KIND FROM W_PORT_DELAY GROUP BY 1) d ON d.GROUP_N = c.GROUP_N
               WHERE (c.KIND = 'ATRASO' AND COALESCE(c.AMOUNT <> d.S, TRUE)) OR c.PAY_DATE > c.DUE_BY OR c.PAY_DATE < c.FACT_DATE
                  OR (c.IS_PAID <> (c.PAYMENT_NO IS NOT NULL))) > 0
           THEN 'CHECK FAILED (ports): compensation payments that do not add up or come more than 30 days after the fact'
         WHEN (SELECT COUNT(*) FROM (SELECT d.LINE_N, d.DIR_K, d.KIND, d.REQUEST_DATE, d.AGREED_DATE, d.PORT_DATE,
                                            COUNT_IF(s.STEP_K BETWEEN 1 AND 5) AS CORE, MIN(IFF(s.STEP_K = 1, s.STEP_TS, NULL)) AS T1,
                                            MIN(IFF(s.STEP_K = 2, s.STEP_TS, NULL)) AS T2, MIN(IFF(s.STEP_K = 3, s.STEP_TS, NULL)) AS T3,
                                            MIN(IFF(s.STEP_K = 5, s.STEP_TS, NULL)) AS T5
                                     FROM W_PORT_DELAY d LEFT JOIN W_PORT_DELAY_STEP s ON s.LINE_N = d.LINE_N AND s.DIR_K = d.DIR_K
                                     GROUP BY 1, 2, 3, 4, 5, 6) q
               WHERE q.CORE <> 5 OR q.T1::DATE <> q.REQUEST_DATE OR NOT (q.T1 < q.T2 AND q.T2 <= q.T3 AND q.T3 < q.AGREED_DATE::TIMESTAMP_NTZ)
                  OR q.T5 >= q.PORT_DATE::TIMESTAMP_NTZ AND q.KIND = 'ATRASO') > 0
           THEN 'CHECK FAILED (ports): late or rescheduled requests whose steps are missing or out of order'
         WHEN (SELECT SCALE FROM W_PARAM) >= 0.5 AND (
               (SELECT COUNT(DISTINCT IFF(d.LINE_TYPE = 'MOBILE' AND d.KIND = 'ATRASO', d.GROUP_N, NULL))
                       / NULLIF(COUNT(DISTINCT IFF(p.LINE_TYPE = 'MOBILE', p.CUST_N || '|' || p.DIRECTION || '|' || p.OTHER_OPERATOR || '|' || p.PORT_DATE, NULL)), 0)
                FROM W_PORT p LEFT JOIN W_PORT_DELAY d ON d.LINE_N = p.LINE_N AND d.DIRECTION = p.DIRECTION) NOT BETWEEN 0.004 AND 0.006
               OR (SELECT COUNT(DISTINCT IFF(d.KIND = 'ATRASO', d.GROUP_N, NULL))
                          / NULLIF(COUNT(DISTINCT p.CUST_N || '|' || p.OTHER_OPERATOR || '|' || p.PORT_DATE), 0)
                   FROM W_PORT p LEFT JOIN W_PORT_DELAY d ON d.LINE_N = p.LINE_N AND d.DIRECTION = p.DIRECTION
                   WHERE p.LINE_TYPE = 'FIXED_VOICE' AND p.DIRECTION = 'OUT') NOT BETWEEN 0.015 AND 0.025
               OR (SELECT COUNT_IF(KIND = 'REAGENDAMENTO') FROM W_PORT_DELAY) = 0)
           THEN 'CHECK FAILED (ports): late shares off their estimates (mobile 0.5%, fixed port-outs 2%) or no rescheduled installation'
         ELSE 'ports OK: ' || (SELECT COUNT_IF(KIND = 'ATRASO') || ' numbers ported late in ' || COUNT(DISTINCT IFF(KIND = 'ATRASO', GROUP_N, NULL))
                                      || ' requests (' || COUNT(DISTINCT IFF(KIND = 'ATRASO' AND LINE_TYPE = 'MOBILE', GROUP_N, NULL)) || ' mobile, '
                                      || COUNT(DISTINCT IFF(KIND = 'ATRASO' AND LINE_TYPE = 'FIXED_VOICE', GROUP_N, NULL)) || ' fixed; median '
                                      || COALESCE(MEDIAN(IFF(KIND = 'ATRASO', DAYS_LATE, NULL))::VARCHAR, 'n/a') || ' days, '
                                      || COUNT(DISTINCT IFF(KIND = 'ATRASO' AND REGIME = '38/2025', GROUP_N, NULL)) || ' under 38/2025), '
                                      || COUNT(DISTINCT IFF(KIND = 'REAGENDAMENTO', GROUP_N, NULL)) || ' rescheduled installations; '
                                      || COUNT(DISTINCT IFF(KIND = 'ATRASO' AND FAULT_SIDE = 'DOADOR', GROUP_N, NULL)) || ' requests late through the donor'
                               FROM W_PORT_DELAY)
              || '; SnowTelco owes ' || (SELECT COUNT(*) || ' compensations, EUR ' || TO_VARCHAR(COALESCE(SUM(AMOUNT), 0), 'FM9999990.00') || ' ('
                                                || COUNT_IF(KIND = 'REAGENDAMENTO') || ' for failed visits), ' || COUNT_IF(IS_PAID) || ' paid (EUR '
                                                || TO_VARCHAR(COALESCE(SUM(IFF(IS_PAID, AMOUNT, 0)), 0), 'FM9999990.00') || ')'
                                         FROM W_PORT_COMPENSATION)
              || '; ' || (SELECT COUNT(*) FROM W_PORT_DELAY_STEP) || ' steps'
       END;
