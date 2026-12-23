-- =============================================================================
-- SnowTelco world model, part 9c: written complaints (reclamações escritas), the ones
-- ANACOM counts: the complaints book, electronic or paper (in shops), and ANACOM's own
-- complaint service. Phone, app and shop complaints are care contacts (02_world_80).
-- Every written complaint comes from something that happened to the customer:
--   billing              contested bills taken to the book (02_world_71, calibrated there)
--   faults               a second fault within 30 days; the blackout; storm customers still
--                        waiting for rebuilt plant (02_world_80, kept as they are)
--   technical assistance a fault unresolved after 3 days; a failed technician visit
--   contracting          a slow first connection (installed 10+ days after the order);
--                        door-to-door sales; the price-update letters
--   cancellation         leaving (termination, charges); bills run after leaving (02_world_71)
--   portability          numbers ported in or out
--   customer service     having to contact care again within 3 days
-- Base propensities are relative weights (est.); each subject is scaled so that 2025 meets
-- its share of the target (W_COMPLAINT_TARGET: NOS's 6.2 per 1,000 customers, ANACOM's 2025
-- subject mix), and the same scale applies to 2024 and 2026. The reply is due within 15
-- working days and the paper original goes to ANACOM within 15 working days (DL 156/2005,
-- arts. 3.º, 5.º and 5.º-B; complaint_rules.csv).
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Contacts this layer adds (slots CUST_N * 10000 + 9600 + n) go first, so a re-run sees the
-- same care contacts as the first run.
DELETE FROM W_CONTACT WHERE MOD(CONTACT_N, 10000) BETWEEN 9600 AND 9699;

CREATE OR REPLACE TABLE W_COMPLAINT AS
WITH src AS (
  SELECT d.CUST_N, IFF(d.CHANNEL = 'Livro de Reclamações', d.OPENED_TS, d.ESCALATED_TS) AS FILED_TS, TRUE AS HAS_TIME,
         IFF(d.KIND = 'POS_CESSACAO', 14, 10) AS TOPIC_K, 'CONTESTACAO'::VARCHAR AS SOURCE_KIND, d.DISPUTE_N AS SOURCE_N,
         'INQUIRY'::VARCHAR AS REF_KIND, d.CONTACT_N AS REF_N, IFF(d.CHANNEL = 'Livro de Reclamações', d.CONTACT_N, NULL) AS CONTACT_N,
         1.0::FLOAT AS P, FALSE AS CALIBRATED
  FROM W_DISPUTE d WHERE d.CHANNEL = 'Livro de Reclamações' OR d.ESCALATED_TS IS NOT NULL
  UNION ALL
  -- The storm customer's repeat contact refers to the ticket of the first one (slot - 50).
  SELECT c.CUST_N, c.CONTACT_TS, TRUE, 11, 'TEMPESTADE', c.CONTACT_N, 'TICKET', c.CONTACT_N - 50, c.CONTACT_N, 1.0, FALSE
  FROM W_CONTACT c WHERE c.CHANNEL = 'Livro de Reclamações' AND c.REASON = 'Reclamação: serviço ainda não reposto'
  UNION ALL
  SELECT t.CUST_N, DATEADD(day, 1 + FLOOR(10 * SYN_U(t.TICKET_N, 'cprep'))::INT, t.OPENED_TS::DATE)::TIMESTAMP_NTZ, FALSE,
         11, 'AVARIA_REPETIDA', t.TICKET_N, 'TICKET', t.TICKET_N, NULL, 1.0, TRUE
  FROM (SELECT t.*, LAG(t.OPENED_TS) OVER (PARTITION BY t.CUST_N ORDER BY t.OPENED_TS, t.TICKET_N) AS PREV_TS
        FROM W_TICKET t WHERE t.REASON IN ('Avaria técnica', 'Cobertura de rede', 'Equipamento')) t
  WHERE DATEDIFF(day, t.PREV_TS, t.OPENED_TS) <= 30
  UNION ALL
  -- The blackout (restored within the day) brings few written complaints: 0.1% of its tickets
  -- (est.; ANACOM: Q2 2025 repair complaints +1.8k market-wide, "partly" the blackout).
  SELECT t.CUST_N, DATEADD(day, 2 + FLOOR(5 * SYN_U(t.TICKET_N, 'cpbo'))::INT, t.OPENED_TS::DATE)::TIMESTAMP_NTZ, FALSE,
         11, 'APAGAO', t.TICKET_N, 'TICKET', t.TICKET_N, NULL, 0.001, FALSE
  FROM W_TICKET t WHERE t.REASON = 'Falha de serviço (apagão)'
  UNION ALL
  SELECT t.CUST_N, DATEADD(day, 3 + FLOOR(4 * SYN_U(t.TICKET_N, 'cplong'))::INT, t.OPENED_TS::DATE)::TIMESTAMP_NTZ, FALSE,
         13, 'AVARIA_LONGA', t.TICKET_N, 'TICKET', t.TICKET_N, NULL, 1.0, TRUE
  FROM W_TICKET t
  WHERE t.EVENT_KEY IS NULL AND t.REASON IN ('Avaria técnica', 'Cobertura de rede', 'Equipamento')
    AND DATEDIFF(hour, t.OPENED_TS, COALESCE(t.RESOLVED_TS, '9999-12-31'::TIMESTAMP_NTZ)) > 72
  UNION ALL
  -- A technician visit that failed for SnowTelco's reasons (not when the customer was absent).
  SELECT v.CUST_N, DATEADD(day, FLOOR(5 * SYN_U(v.VISIT_N, 'cpvis'))::INT, v.SLOT_DATE)::TIMESTAMP_NTZ, FALSE,
         13, 'VISITA_FALHADA', v.VISIT_N, 'WORK_ORDER', v.WORK_ORDER_N, NULL, IFF(v.WORK_TYPE = 'REPARACAO', 2.0, 1.0), TRUE
  FROM W_VISIT v WHERE v.FAILED AND v.FAIL_REASON <> 'Cliente ausente'
  UNION ALL
  SELECT o.CUST_N, DATEADD(day, 8 + FLOOR(12 * SYN_U(o.ORDER_N, 'cpinst'))::INT, o.ORDER_DATE)::TIMESTAMP_NTZ, FALSE,
         12, 'INSTALACAO_LENTA', o.ORDER_N, NULL, NULL, NULL, 1.0, TRUE
  FROM W_ORDER o WHERE o.ORDER_TYPE = 'ADESAO' AND o.NEEDS_VISIT AND DATEDIFF(day, o.ORDER_DATE, o.COMPLETED_DATE) > 10
  UNION ALL
  SELECT o.CUST_N, DATEADD(day, 14 + FLOOR(46 * SYN_U(o.ORDER_N, 'cpd2d'))::INT, o.ORDER_DATE)::TIMESTAMP_NTZ, FALSE,
         12, 'VENDA_PORTA_A_PORTA', o.ORDER_N, NULL, NULL, NULL, 0.08, TRUE
  FROM W_ORDER o WHERE o.ORDER_TYPE = 'ADESAO' AND o.SALES_CHANNEL = 6
  UNION ALL
  SELECT n.CUST_N, DATEADD(day, 3 + FLOOR(50 * SYN_U(n.NOTIF_N, 'cpprice'))::INT, n.SENT_DATE)::TIMESTAMP_NTZ, FALSE,
         12, 'ATUALIZACAO_PRECO', n.NOTIF_N, 'NOTIFICATION', n.NOTIF_N, NULL, 0.0012, TRUE
  FROM W_NOTIFICATION n
  UNION ALL
  SELECT cl.CUST_N, DATEADD(day, -10 + FLOOR(40 * SYN_U(cl.CUST_N, 'cpcess'))::INT, cl.CHURN_DATE)::TIMESTAMP_NTZ, FALSE,
         14, 'CESSACAO', cl.CUST_N, 'REQUEST', cl.CUST_N, NULL, 1.0, TRUE
  FROM W_CUST_LIFE cl
  WHERE cl.CHURN_REASON IN ('Mudança de operador', 'Aumento de preço', 'Mudança de residência', 'Qualidade de serviço')
  UNION ALL
  SELECT p.CUST_N, DATEADD(day, FLOOR(10 * SYN_U(p.LINE_N, 'cpport' || p.DIRECTION))::INT, p.PORT_DATE)::TIMESTAMP_NTZ, FALSE,
         15, 'PORTABILIDADE_' || p.DIRECTION, p.LINE_N, NULL, NULL, NULL, IFF(p.DIRECTION = 'IN', 1.0, 0.7), TRUE
  FROM W_PORT p
  UNION ALL
  -- Customer service: having to contact care again within 3 days (twice as likely after 3+
  -- contacts that month).
  SELECT x.CUST_N, DATEADD(day, 1 + FLOOR(7 * SYN_U(x.CONTACT_N, 'cpcare'))::INT, x.CONTACT_TS::DATE)::TIMESTAMP_NTZ, FALSE,
         16, 'ATENDIMENTO', x.CONTACT_N, NULL, NULL, NULL, IFF(x.N_MONTH >= 3, 2.0, 1.0), TRUE
  FROM (SELECT c.CUST_N, c.CONTACT_N, c.CONTACT_TS,
               LAG(c.CONTACT_TS) OVER (PARTITION BY c.CUST_N ORDER BY c.CONTACT_TS, c.CONTACT_N) AS PREV_TS,
               COUNT(*) OVER (PARTITION BY c.CUST_N, DATE_TRUNC(month, c.CONTACT_TS)) AS N_MONTH
        FROM W_CONTACT c WHERE c.CHANNEL IN ('Linha de apoio', 'App Snow', 'Loja', 'Chat', 'E-mail')) x
  WHERE DATEDIFF(day, x.PREV_TS, x.CONTACT_TS) <= 3
), ok AS (
  -- Customers complain while they are customers; about a bill, leaving or a port, up to 6
  -- months after leaving. Sources outside the calibration are kept at their own rate.
  SELECT s.*, NOT s.CALIBRATED AND SYN_U(s.SOURCE_N, 'cp' || s.SOURCE_KIND) < s.P AS KEEP_FIXED
  FROM src s
  JOIN W_CUSTOMER c ON c.CUST_N = s.CUST_N
  JOIN W_CUST_LIFE cl ON cl.CUST_N = s.CUST_N
  WHERE s.FILED_TS < DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM)) AND s.FILED_TS::DATE >= (SELECT START_DATE FROM W_PARAM)
    AND s.FILED_TS::DATE >= c.ACQ_DATE
    AND s.FILED_TS::DATE <= COALESCE(DATEADD(day, IFF(s.TOPIC_K IN (10, 14, 15), 180, 0), cl.CHURN_DATE), '9999-12-31'::DATE)
), fx AS (
  SELECT TOPIC_K, COUNT(*) AS N FROM ok WHERE KEEP_FIXED AND YEAR(FILED_TS) = 2025 GROUP BY 1
), cs AS (
  SELECT TOPIC_K, SUM((P)::NUMBER(38,12))::FLOAT AS SP FROM ok WHERE CALIBRATED AND YEAR(FILED_TS) = 2025 GROUP BY 1
), f AS (
  -- Scale per subject: (2025 target - complaints fixed upstream in 2025) / 2025 propensity sum.
  SELECT t.TOPIC_K, t.TOPIC, GREATEST(0, t.TARGET_2025 - COALESCE(fx.N, 0)) / NULLIF(cs.SP, 0) AS F
  FROM W_COMPLAINT_TARGET t LEFT JOIN fx ON fx.TOPIC_K = t.TOPIC_K LEFT JOIN cs ON cs.TOPIC_K = t.TOPIC_K
), a AS (
  SELECT ok.*, f.TOPIC, SYN_U(ok.SOURCE_N, 'cpch' || ok.SOURCE_KIND) AS U_CH
  FROM ok JOIN f ON f.TOPIC_K = ok.TOPIC_K
  WHERE ok.KEEP_FIXED OR (ok.CALIBRATED AND SYN_U(ok.SOURCE_N, 'cp' || ok.SOURCE_KIND) < LEAST(0.95, f.F * ok.P))
), ch AS (
  -- Channel by year (ANACOM electronic-comms complaints: electronic book 57/63/~70%, paper book
  -- 40/33/~25%, ANACOM's own service 3/4/~4.5% in 2024/2025/H1 2026); the paper book is in
  -- the shops (closed on 25 Dec and 1 Jan) and filled in between 10:00 and 20:00.
  SELECT a.*,
         CASE WHEN a.U_CH < CASE YEAR(a.FILED_TS) WHEN 2024 THEN 0.03 WHEN 2025 THEN 0.04 ELSE 0.045 END THEN 'ANACOM'
              WHEN a.U_CH < CASE YEAR(a.FILED_TS) WHEN 2024 THEN 0.43 WHEN 2025 THEN 0.37 ELSE 0.295 END AND NOT kc.IS_SHOP_CLOSED THEN 'LIVRO_PAPEL'
              ELSE 'LIVRO_ELETRONICO' END::VARCHAR AS CHANNEL
  FROM a JOIN W_CAL kc ON kc.D = a.FILED_TS::DATE
), t AS (
  SELECT ch.*,
         IFF(ch.HAS_TIME, ch.FILED_TS,
             DATEADD(minute, IFF(ch.CHANNEL = 'LIVRO_PAPEL', 600 + FLOOR(600 * SYN_U(ch.SOURCE_N, 'cpmin' || ch.SOURCE_KIND)),
                                 480 + FLOOR(900 * SYN_U(ch.SOURCE_N, 'cpmin' || ch.SOURCE_KIND)))::INT, ch.FILED_TS)) AS FILED_AT,
         -- Working days to the reply: median ~6, about 5% over 15 (est.); the paper original is
         -- sent to ANACOM 3-14 working days later, 2% late (16-20, est.).
         GREATEST(1, ROUND(EXP(1.8 + 0.55 * SYN_N(ch.SOURCE_N, 'cprep' || ch.SOURCE_KIND))))::INT AS REPLY_WD,
         IFF(SYN_U(ch.SOURCE_N, 'cpfwl' || ch.SOURCE_KIND) < 0.02, 16 + FLOOR(5 * SYN_U(ch.SOURCE_N, 'cpfw' || ch.SOURCE_KIND)),
             3 + FLOOR(12 * SYN_U(ch.SOURCE_N, 'cpfw' || ch.SOURCE_KIND)))::INT AS FORWARD_WD
  FROM ch
), rl AS (
  SELECT COALESCE(MAX(IFF(RULE_CODE = 'REPLY_DEADLINE_WORKING_DAYS', VALUE, NULL)), 15)::INT AS REPLY_DAYS,
         COALESCE(MAX(IFF(RULE_CODE = 'FORWARD_ORIGINAL_WORKING_DAYS', VALUE, NULL)), 15)::INT AS FORWARD_DAYS
  FROM REF_COMPLAINT_RULE
), r AS (
  -- A contested bill is answered with the decision on it (ANACOM 2018: no "under analysis" replies).
  SELECT t.*, kd.D AS REPLY_DUE, kfd.D AS FORWARD_DUE_D, kf.D AS FORWARD_D, d.OUTCOME AS DISPUTE_OUTCOME, d.CREDIT_NET AS DISPUTE_CREDIT,
         d.GOODWILL AS DISPUTE_GOODWILL,
         GREATEST(DATEADD(minute, 600 + FLOOR(480 * SYN_U(t.SOURCE_N, 'cprm' || t.SOURCE_KIND))::INT, kr.D::TIMESTAMP_NTZ),
                  IFF(t.SOURCE_KIND = 'CONTESTACAO', COALESCE(d.DECIDED_TS, '9999-12-31'::TIMESTAMP_NTZ), t.FILED_AT)) AS REPLY_AT
  FROM t
  CROSS JOIN rl
  JOIN W_CAL k0 ON k0.D = t.FILED_AT::DATE
  JOIN W_CAL kd ON kd.OFFICE_IDX = k0.OFFICE_IDX + rl.REPLY_DAYS AND kd.IS_OFFICE_DAY
  JOIN W_CAL kfd ON kfd.OFFICE_IDX = k0.OFFICE_IDX + rl.FORWARD_DAYS AND kfd.IS_OFFICE_DAY
  JOIN W_CAL kr ON kr.OFFICE_IDX = k0.OFFICE_IDX + t.REPLY_WD AND kr.IS_OFFICE_DAY
  JOIN W_CAL kf ON kf.OFFICE_IDX = k0.OFFICE_IDX + t.FORWARD_WD AND kf.IS_OFFICE_DAY
  LEFT JOIN W_DISPUTE d ON t.SOURCE_KIND = 'CONTESTACAO' AND d.DISPUTE_N = t.SOURCE_N
)
SELECT ROW_NUMBER() OVER (ORDER BY r.FILED_AT, r.CUST_N, r.SOURCE_KIND, r.SOURCE_N) AS COMPLAINT_N,
       r.CUST_N, r.FILED_AT AS FILED_TS, r.CHANNEL, r.TOPIC_K, r.TOPIC, r.SOURCE_KIND, r.SOURCE_N, r.REF_KIND, r.REF_N,
       COALESCE(r.CONTACT_N, r.CUST_N * 10000 + 9600
                + ROW_NUMBER() OVER (PARTITION BY r.CUST_N, r.CONTACT_N IS NULL ORDER BY r.FILED_AT, r.SOURCE_KIND, r.SOURCE_N) - 1) AS CONTACT_N,
       r.CONTACT_N IS NULL AS NEW_CONTACT, r.CALIBRATED, r.REPLY_DUE,
       IFF(r.REPLY_AT < DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM)), r.REPLY_AT, NULL) AS REPLIED_TS,
       IFF(r.CHANNEL = 'LIVRO_PAPEL', r.FORWARD_DUE_D, NULL) AS FORWARD_DUE,
       IFF(r.CHANNEL = 'LIVRO_PAPEL' AND r.FORWARD_D <= (SELECT END_DATE FROM W_PARAM), r.FORWARD_D, NULL) AS FORWARDED_DATE,
       r.DISPUTE_OUTCOME, r.DISPUTE_CREDIT, r.DISPUTE_GOODWILL
FROM r;

-- The written complaint is also a contact with SnowTelco (the book's sheet or ANACOM's
-- notification). Contested bills filed straight in the book and the storm complaints already are.
INSERT INTO W_CONTACT
SELECT CONTACT_N, CUST_N, FILED_TS, IFF(CHANNEL = 'ANACOM', 'ANACOM', 'Livro de Reclamações'), 'Reclamação escrita: ' || LOWER(TOPIC)
FROM W_COMPLAINT WHERE NEW_CONTACT;

SELECT CASE WHEN COUNT(*) <> COUNT(DISTINCT COMPLAINT_N) OR COUNT(*) <> COUNT(DISTINCT CONTACT_N)
              THEN 'CHECK FAILED (complaints): complaint or contact keys repeat'
            WHEN MAX(IFF(NEW_CONTACT, MOD(CONTACT_N, 10000), 0)) > 9699 THEN 'CHECK FAILED (complaints): more than 100 complaints for one customer'
            WHEN (SELECT COUNT(*) FROM W_CONTACT) <> (SELECT COUNT(DISTINCT CONTACT_N) FROM W_CONTACT)
              THEN 'CHECK FAILED (complaints): contact IDs repeat'
            WHEN COUNT_IF(REPLIED_TS < FILED_TS) > 0 THEN 'CHECK FAILED (complaints): reply before the complaint'
            WHEN COUNT_IF(FORWARDED_DATE < FILED_TS::DATE) > 0 THEN 'CHECK FAILED (complaints): original sent before the complaint'
            WHEN (SELECT COUNT(*) FROM W_COMPLAINT c JOIN W_DISPUTE d ON c.SOURCE_KIND = 'CONTESTACAO' AND d.DISPUTE_N = c.SOURCE_N
                  WHERE c.FILED_TS < d.OPENED_TS) > 0 THEN 'CHECK FAILED (complaints): complaint before the contestation'
            WHEN (SELECT COUNT(*) FROM W_COMPLAINT c JOIN W_TICKET t ON c.REF_KIND = 'TICKET' AND t.TICKET_N = c.REF_N
                  WHERE c.FILED_TS < t.OPENED_TS) > 0 THEN 'CHECK FAILED (complaints): complaint before the fault it is about'
            WHEN (SELECT COUNT(*) FROM W_COMPLAINT c LEFT JOIN W_TICKET t ON t.TICKET_N = c.REF_N
                  WHERE c.REF_KIND = 'TICKET' AND t.TICKET_N IS NULL) > 0 THEN 'CHECK FAILED (complaints): fault ticket missing'
            ELSE 'complaints OK: ' || COUNT(*) || ' written complaints; 2025: ' || COUNT_IF(YEAR(FILED_TS) = 2025) || ' = '
                 || ROUND(1000 * COUNT_IF(YEAR(FILED_TS) = 2025) / MAX(tg.AVG_CUSTOMERS), 2) || ' per 1,000 customers (target '
                 || MAX(tg.PER_1000) || '); 2025 by subject '
                 || (SELECT LISTAGG(TOPIC || ' ' || N, ', ') WITHIN GROUP (ORDER BY TOPIC_K)
                     FROM (SELECT TOPIC_K, TOPIC, COUNT(*) AS N FROM W_COMPLAINT WHERE YEAR(FILED_TS) = 2025 GROUP BY 1, 2))
                 || '; channels ' || ROUND(100 * COUNT_IF(CHANNEL = 'LIVRO_ELETRONICO') / COUNT(*)) || '% electronic, '
                 || ROUND(100 * COUNT_IF(CHANNEL = 'LIVRO_PAPEL') / COUNT(*)) || '% paper, ' || ROUND(100 * COUNT_IF(CHANNEL = 'ANACOM') / COUNT(*))
                 || '% ANACOM; replied in 15 working days ' || ROUND(100 * COUNT_IF(REPLIED_TS::DATE <= REPLY_DUE) / NULLIF(COUNT_IF(REPLIED_TS IS NOT NULL), 0), 1)
                 || '%; storm complaints to 15 Jul 2026 ' || COUNT_IF(SOURCE_KIND = 'TEMPESTADE' AND FILED_TS < '2026-07-16') END
FROM W_COMPLAINT, (SELECT MAX(AVG_CUSTOMERS) AS AVG_CUSTOMERS, MAX(PER_1000) AS PER_1000 FROM W_COMPLAINT_TARGET) tg;
