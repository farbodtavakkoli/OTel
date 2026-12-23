-- =============================================================================
-- SnowTelco world model, part 9b: digital activity, built after the calendar fix-ups
-- so every time sits next to the events it explains (02_world_95 has already moved
-- those out of the skipped summer-time hour).
-- * Sessions in the App Snow, the customer area and the online shop: one behind every
--   existing digital event over the whole window (online orders, carts, app and chat
--   contacts, consent changes, app rewards, app top-ups and payments, registrations), and
--   from DAILY_FROM (26 Aug 2026, as usage keeps daily detail) every other session too,
--   calibrated to active users (est.).
-- * Failed sign-ins, lockouts and password resets of those sessions.
-- * Chat conversations: the virtual assistant answers first and resolves 45% of chats
--   (W_DIGITAL_TARGET ASSISTANT_RESOLVED); the rest go to an assistant (09:00-21:00) or,
--   out of hours, become a call-back request. Messages fit the contact's period, which
--   loads/engagement.py computes as start + 120 s + exp(5.9 + 0.6 N) s.
-- * The delivery of every issued bill: e-mail, customer area and app, structured
--   invoice (CIUS-PT) to public bodies, or paper (02_world_45 W_EINVOICE).
-- Times in the skipped summer-time hour are moved as 02_world_95 does (end of file).
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- App and chat contacts with their end time (the same formula as loads/engagement.py).
CREATE OR REPLACE TABLE W_CONTACT_SPAN AS
SELECT k.CONTACT_N, k.CUST_N, k.CONTACT_TS, k.CHANNEL, k.REASON,
       DATEADD(second, 120 + FLOOR(EXP(5.9 + 0.6 * SYN_N(k.CONTACT_N, 'aht')))::INT, k.CONTACT_TS) AS END_TS
FROM W_CONTACT k WHERE k.CHANNEL IN ('App Snow', 'Chat');

-- Session anchors: the event each session explains, its time and where it happens.
-- KIND: 1 online order, 2 cart, 3 app contact, 4 chat, 5 consent change, 6 app reward,
-- 7 app top-up, 8 app bill payment, 9 registration, 10 everyday use (from DAILY_FROM).
-- Self-initiated use is spread over the day (est.): 15% 07:00-09:00, 45% 09:00-19:00,
-- 40% 19:00-24:00.
CREATE OR REPLACE TABLE W_SESSION_ANCHOR AS
WITH d AS (SELECT * FROM W_DIGITAL_ID WHERE REG_DATE IS NOT NULL)
SELECT 1::NUMBER(4, 0) AS KIND, o.ORDER_N::NUMBER(38, 0) AS REF_N, o.CUST_N,
       DATEADD(minute, -3 - FLOOR(22 * SYN_U(o.ORDER_N, 'sesb'))::INT, so.START_TS) AS START_TS,
       DATEADD(second, 60 + FLOOR(150 * SYN_U(o.ORDER_N, 'sese'))::INT, so.START_TS) AS END_TS,
       -- In the app for app users (45%, Floco 70%, est.), otherwise the online shop on the web.
       IFF(d.APP_FROM <= o.ORDER_DATE AND SYN_U(o.ORDER_N, 'sesapp') < IFF(COALESCE(d.FLOCO_FROM <= o.ORDER_DATE, FALSE), 0.70, 0.45),
           'App Snow', 'Loja online') AS CHANNEL,
       CASE o.ORDER_TYPE WHEN 'ADESAO' THEN 'Adesão online' WHEN 'ALTERACAO' THEN 'Alteração de tarifário' WHEN 'ADICAO' THEN 'Compra de serviço adicional'
                         ELSE 'Pedido de cessação do contrato' END || ' (' || o.OFFER_CODE || ')' AS ACTION,
       NULL::NUMBER(38, 0) AS BILL_N
FROM W_ORDER o JOIN W_SERVICE_ORDER so ON so.ORDER_N = o.ORDER_N JOIN d ON d.CUST_N = o.CUST_N
WHERE o.SALES_CHANNEL = 2
UNION ALL
SELECT 2, c.CART_N, c.CUST_N, c.TS, DATEADD(minute, 4 + FLOOR(16 * SYN_U(c.CART_N, 'cse'))::INT, c.TS),
       IFF(d.APP_FROM <= c.CART_DATE AND SYN_U(c.CART_N, 'csapp') < 0.40, 'App Snow', 'Loja online'),
       'Carrinho de compras: ' || c.OFFER_CODE || ' (campanha ' || c.CAMPAIGN_N || ')', NULL
FROM (SELECT c.*, DATEADD(minute, CASE WHEN SYN_U(c.CART_N, 'cst') < 0.15 THEN 420 + FLOOR(120 * SYN_U(c.CART_N, 'csm'))
                                       WHEN SYN_U(c.CART_N, 'cst') < 0.60 THEN 540 + FLOOR(600 * SYN_U(c.CART_N, 'csm'))   -- time of day: 15% 07-09h, 45% 09-19h, 40% 19-24h (est.)
                                       ELSE 1140 + FLOOR(299 * SYN_U(c.CART_N, 'csm')) END::INT, c.CART_DATE::TIMESTAMP_NTZ) AS TS
      FROM W_CART c) c
JOIN d ON d.CUST_N = c.CUST_N
UNION ALL
SELECT 3, k.CONTACT_N, k.CUST_N, DATEADD(second, -30 - FLOOR(270 * SYN_U(k.CONTACT_N, 'aps'))::INT, k.CONTACT_TS),
       DATEADD(second, 10 + FLOOR(50 * SYN_U(k.CONTACT_N, 'ape'))::INT, k.END_TS), 'App Snow', 'Pedido de apoio: ' || k.REASON, NULL
FROM W_CONTACT_SPAN k WHERE k.CHANNEL = 'App Snow'
UNION ALL
SELECT 4, k.CONTACT_N, k.CUST_N, DATEADD(second, -20 - FLOOR(160 * SYN_U(k.CONTACT_N, 'chs'))::INT, k.CONTACT_TS),
       DATEADD(second, 10 + FLOOR(50 * SYN_U(k.CONTACT_N, 'che'))::INT, k.END_TS),
       -- Chat in the app for app users (65%, est.), else in the customer area.
       IFF(d.APP_FROM <= k.CONTACT_TS::DATE AND SYN_U(k.CONTACT_N, 'chapp') < 0.65, 'App Snow', 'Área de cliente'),
       'Chat: ' || k.REASON, NULL
FROM W_CONTACT_SPAN k JOIN d ON d.CUST_N = k.CUST_N WHERE k.CHANNEL = 'Chat'
UNION ALL
SELECT 5, b.CUST_N * 10 + b.PURPOSE_K, b.CUST_N, b.TS, DATEADD(minute, 2 + FLOOR(4 * SYN_U2(b.CUST_N, b.PURPOSE_K, 'cnse'))::INT, b.TS),
       IFF(b.CHANGE_SOURCE = 'App Snow', 'App Snow', 'Área de cliente'),
       IFF(b.CHANGE_TO_GIVEN, 'Consentimento dado: ', 'Consentimento retirado: ') || p.PURPOSE, NULL
FROM (SELECT b.*, DATEADD(minute, CASE WHEN SYN_U2(b.CUST_N, b.PURPOSE_K, 'cnst') < 0.15 THEN 420 + FLOOR(120 * SYN_U2(b.CUST_N, b.PURPOSE_K, 'cnsm'))
                                       WHEN SYN_U2(b.CUST_N, b.PURPOSE_K, 'cnst') < 0.60 THEN 540 + FLOOR(600 * SYN_U2(b.CUST_N, b.PURPOSE_K, 'cnsm'))
                                       ELSE 1140 + FLOOR(299 * SYN_U2(b.CUST_N, b.PURPOSE_K, 'cnsm')) END::INT, b.CHANGE_DATE::TIMESTAMP_NTZ) AS TS
      FROM W_CONSENT_BASE b WHERE b.CHANGE_SOURCE IN ('App Snow', 'Área de cliente')) b
JOIN W_CONSENT_PURPOSE p ON p.PURPOSE_K = b.PURPOSE_K
UNION ALL
SELECT 6, r.BURN_N, r.CUST_N, r.TS, DATEADD(minute, 3 + FLOOR(5 * SYN_U(r.BURN_N, 'lse'))::INT, r.TS), 'App Snow',
       'Resgate de ' || r.POINTS::INT || ' pontos: ' || r.REWARD, NULL
FROM (SELECT r.*, DATEADD(minute, CASE WHEN SYN_U(r.BURN_N, 'lst') < 0.15 THEN 420 + FLOOR(120 * SYN_U(r.BURN_N, 'lsm'))   -- time of day: 15% 07-09h, 45% 09-19h, 40% 19-24h (est.)
                                       WHEN SYN_U(r.BURN_N, 'lst') < 0.60 THEN 540 + FLOOR(600 * SYN_U(r.BURN_N, 'lsm'))   -- (time of day, as above)
                                       ELSE 1140 + FLOOR(299 * SYN_U(r.BURN_N, 'lsm')) END::INT, r.BURN_DATE::TIMESTAMP_NTZ) AS TS
      FROM W_LOYALTY_BURN r
      WHERE r.BURN_TYPE = 'RESGATE' AND r.REWARD IN ('Vale de parceiro (cinema e restauração)', 'Donativo a instituição de solidariedade social')) r
UNION ALL
-- Prepaid top-ups paid by MB WAY from the App Snow (60% of app users' MB WAY top-ups, est.);
-- one top-up per line and month.
SELECT 7, t.LINE_N * 100 + t.M, t.CUST_N, t.TS, DATEADD(second, 60 + FLOOR(120 * SYN_U2(t.LINE_N, t.M, 'tse'))::INT, t.TS), 'App Snow',
       'Carregamento de ' || t.AMOUNT || ' EUR por MB WAY', NULL
FROM (SELECT t.*, DATEDIFF(month, '2024-01-01', t.TOPUP_DATE) AS M,
             DATEADD(minute, 480 + FLOOR(959 * SYN_U2(t.LINE_N, DATEDIFF(month, '2024-01-01', t.TOPUP_DATE), 'tst'))::INT, t.TOPUP_DATE::TIMESTAMP_NTZ) AS TS
      FROM W_TOPUP t WHERE t.CHANNEL = 'MBWAY') t
JOIN d ON d.CUST_N = t.CUST_N
WHERE d.APP_FROM <= t.TOPUP_DATE AND t.TOPUP_DATE < COALESCE(d.APP_TO, '9999-12-31') AND SYN_U2(t.LINE_N, t.M, 'tsin') < 0.60
UNION ALL
-- Bills paid by MB WAY or card from the App Snow (50% of app users' payments, est.).
SELECT 8, p.BILL_N, p.CUST_N, p.TS, DATEADD(second, 60 + FLOOR(120 * SYN_U(p.BILL_N, 'pse'))::INT, p.TS), 'App Snow',
       'Pagamento da fatura ' || bt.INVOICE_NO || ' (' || IFF(p.PAYMENT_METHOD = 'MBWAY', 'MB WAY', 'cartão') || ')', p.BILL_N
FROM (SELECT p.*, DATEADD(minute, 480 + FLOOR(959 * SYN_U(p.BILL_N, 'pst'))::INT, p.PAID_DATE::TIMESTAMP_NTZ) AS TS
      FROM W_PAYMENT p WHERE p.PAYMENT_METHOD IN ('MBWAY', 'CARTAO') AND p.PAID_DATE IS NOT NULL) p
JOIN W_BILL_TOTAL bt ON bt.BILL_N = p.BILL_N JOIN d ON d.CUST_N = p.CUST_N
WHERE d.APP_FROM <= p.PAID_DATE AND p.PAID_DATE < COALESCE(d.APP_TO, '9999-12-31') AND SYN_U(p.BILL_N, 'psin') < 0.50
UNION ALL
-- Registrations the customer made on their own during the window (the others were assisted
-- in a shop or on the phone, or happened while ordering online).
SELECT 9, d.DIGITAL_N, d.CUST_N, d.TS, DATEADD(minute, 3 + FLOOR(7 * SYN_U(d.DIGITAL_N, 'rse'))::INT, d.TS),
       IFF(d.REG_ROUTE = 'Registo na App Snow', 'App Snow', 'Área de cliente'), 'Registo de conta', NULL
FROM (SELECT d.*, DATEADD(minute, CASE WHEN SYN_U(d.DIGITAL_N, 'rst') < 0.15 THEN 420 + FLOOR(120 * SYN_U(d.DIGITAL_N, 'rsm'))
                                       WHEN SYN_U(d.DIGITAL_N, 'rst') < 0.60 THEN 540 + FLOOR(600 * SYN_U(d.DIGITAL_N, 'rsm'))
                                       ELSE 1140 + FLOOR(299 * SYN_U(d.DIGITAL_N, 'rsm')) END::INT, d.REG_DATE::TIMESTAMP_NTZ) AS TS
      FROM d WHERE d.REG_ROUTE IN ('Registo na App Snow', 'Registo na área de cliente') AND d.REG_DATE >= (SELECT START_DATE FROM W_PARAM)) d;

-- Everyday use from DAILY_FROM: each account holder has a latent rate of sessions a month
-- (est., lognormal: app users median 0.8, web only 0.16; x1.5 Floco, x1.3 prepaid, x0.6 from
-- 65), so that with the sessions behind events about 60% are active in a month (est.); at
-- most one such session a day, more likely in the six days after their bill (cycles
-- 01/08/15/22), when it is mostly a look at the bill.
-- After leaving, a customer only downloads old bills, a fifth as often (est.).
INSERT INTO W_SESSION_ANCHOR
WITH r AS (
  SELECT d.*, a.BILL_CYCLE, a.ACCOUNT_N,
         EXP(LN(IFF(d.APP_FROM IS NOT NULL, 0.8, 0.16)) + 1.2 * SYN_N(d.DIGITAL_N, 'actrate'))
           * IFF(d.FLOCO_FROM IS NOT NULL, 1.5, 1.0) * IFF(d.CUST_TYPE = 'RES_PREPAID', 1.3, 1.0)
           * IFF(DATEDIFF(year, p.BIRTH_DATE, (SELECT END_DATE FROM W_PARAM)) >= 65, 0.6, 1.0) AS RATE
  FROM W_DIGITAL_ID d JOIN W_PERSON p ON p.PERSON_N = d.PERSON_N
  LEFT JOIN W_ACCOUNT a ON a.ACCOUNT_N = d.CUST_N * 100
  WHERE d.REG_DATE IS NOT NULL
), c AS (
  SELECT r.DIGITAL_N, r.CUST_N, r.CUST_TYPE, r.ACCOUNT_N, w.D, w.DAY_IDX, m.MONTH_IDX,
         r.BILL_CYCLE IS NOT NULL AND DAY(w.D) BETWEEN 1 + (r.BILL_CYCLE - 1) * 7 AND 6 + (r.BILL_CYCLE - 1) * 7 AS AFTER_BILL,
         COALESCE(r.APP_FROM <= w.D AND w.D < COALESCE(r.APP_TO, '9999-12-31'), FALSE) AS HAS_APP,
         w.D >= COALESCE(r.APP_TO, '9999-12-31') AS GONE,
         r.RATE * IFF(w.D >= COALESCE(r.APP_TO, '9999-12-31'), 0.2, 1.0) AS RATE
  FROM r
  JOIN W_DAY w ON w.D >= (SELECT DAILY_FROM FROM W_PARAM) AND w.D >= r.REG_DATE AND w.D < COALESCE(r.WEB_TO, '9999-12-31')
  JOIN W_MONTH m ON m.MONTH_START = w.MONTH_START
), s AS (
  SELECT c.*, SYN_U2(c.DIGITAL_N, c.DAY_IDX, 'bgact') AS U_ACT,
         DATEADD(minute, CASE WHEN SYN_U2(c.DIGITAL_N, c.DAY_IDX, 'bgt') < 0.15 THEN 420 + FLOOR(120 * SYN_U2(c.DIGITAL_N, c.DAY_IDX, 'bgm'))   -- time of day: 15% 07-09h, 45% 09-19h, 40% 19-24h (est.)
                              WHEN SYN_U2(c.DIGITAL_N, c.DAY_IDX, 'bgt') < 0.60 THEN 540 + FLOOR(600 * SYN_U2(c.DIGITAL_N, c.DAY_IDX, 'bgm'))   -- (time of day, as above)
                              ELSE 1140 + FLOOR(299 * SYN_U2(c.DIGITAL_N, c.DAY_IDX, 'bgm')) END::INT, c.D::TIMESTAMP_NTZ) AS TS
  FROM c
  WHERE SYN_U2(c.DIGITAL_N, c.DAY_IDX, 'bgday') < 1 - EXP(-c.RATE / 30 * IFF(c.AFTER_BILL, 2.5, 0.75))   -- Poisson day: rate x2.5 in the 6 days after the bill, x0.75 otherwise (est.)
)
SELECT 10, s.DIGITAL_N * 1000 + s.DAY_IDX, s.CUST_N, s.TS,
       DATEADD(second, 40 + FLOOR(EXP(4.6 + 0.8 * SYN_N2(s.DIGITAL_N, s.DAY_IDX, 'bgdur')))::INT, s.TS),
       IFF(s.HAS_APP AND SYN_U2(s.DIGITAL_N, s.DAY_IDX, 'bgapp') < 0.85, 'App Snow', 'Área de cliente'),   -- app users use the app for 85% of everyday sessions (est.)
       CASE WHEN s.AFTER_BILL AND bt.BILL_N IS NOT NULL AND s.U_ACT < 0.70 THEN 'Consulta da fatura ' || bt.INVOICE_NO
            WHEN s.GONE THEN 'Consulta de faturas'
            WHEN s.CUST_TYPE = 'RES_PREPAID' THEN IFF(s.U_ACT < 0.70, 'Consulta de saldo e consumos', 'Consulta de ofertas e pacotes')
            WHEN s.U_ACT < 0.50 THEN 'Consulta de consumos'
            WHEN s.U_ACT < 0.75 THEN 'Consulta de faturas'
            WHEN s.U_ACT < 0.90 THEN 'Gestão de serviços'
            ELSE 'Consulta de ofertas e pacotes' END,
       IFF(s.AFTER_BILL AND bt.BILL_N IS NOT NULL AND s.U_ACT < 0.70, bt.BILL_N, NULL)
FROM s LEFT JOIN W_BILL_TOTAL bt ON bt.BILL_N = s.ACCOUNT_N * 1000 + s.MONTH_IDX - 1;

-- Sessions: device and sign-in method. App: the phone's system; biometrics when enabled
-- (75%), else SnowTelco mobile network sign-in, a saved session or the password (est.).
-- Web: computer 55% / phone 45% (est.); the Google or Apple account for those who linked one
-- (60%); otherwise the password, with an SMS code on a new device (15%, est.).
CREATE OR REPLACE TABLE W_DIGITAL_SESSION AS
SELECT ROW_NUMBER() OVER (ORDER BY a.CUST_N, a.START_TS, a.KIND, a.REF_N) AS SESSION_N, d.DIGITAL_N, a.CUST_N, a.KIND, a.REF_N,
       a.CHANNEL::VARCHAR AS CHANNEL,
       IFF(a.CHANNEL = 'App Snow', d.APP_OS, IFF(SYN_U2(a.KIND, a.REF_N, 'dev') < 0.55, 'Computador', 'Telemóvel'))::VARCHAR AS DEVICE,
       CASE WHEN a.CHANNEL = 'App Snow' THEN
              CASE WHEN d.BIOMETRIC_FROM <= a.START_TS::DATE AND SYN_U2(a.KIND, a.REF_N, 'auth') < 0.75 THEN 'Biometria'
                   WHEN d.NETWORK_LOGIN AND SYN_U2(a.KIND, a.REF_N, 'auth') < 0.85 THEN 'Rede móvel SnowTelco'
                   WHEN SYN_U2(a.KIND, a.REF_N, 'auth') < 0.90 THEN 'Sessão guardada' ELSE 'Palavra-passe' END
            WHEN d.SSO_PROVIDER IS NOT NULL AND SYN_U2(a.KIND, a.REF_N, 'auth') < 0.60 THEN 'Conta ' || d.SSO_PROVIDER
            WHEN SYN_U2(a.KIND, a.REF_N, 'auth') < 0.15 THEN 'Palavra-passe e código SMS'
            ELSE 'Palavra-passe' END::VARCHAR AS AUTH_METHOD,
       a.START_TS, a.END_TS, a.ACTION::VARCHAR AS ACTION,
       IFF(a.KIND = 1, a.REF_N, NULL) AS ORDER_N, IFF(a.KIND = 2, a.REF_N, NULL) AS CART_N,
       IFF(a.KIND IN (3, 4), a.REF_N, NULL) AS CONTACT_N, a.BILL_N
FROM W_SESSION_ANCHOR a JOIN W_DIGITAL_ID d ON d.CUST_N = a.CUST_N;

-- Failed sign-ins before a password session (est.): one wrong password in 7.6%, two in 2%;
-- 0.4% get five wrong, the account locks and the password is reset by SMS code or e-mail link.
CREATE OR REPLACE TABLE W_LOGIN_FAILURE AS
WITH p AS (
  SELECT s.*, SYN_U(s.SESSION_N, 'lf') AS U,
         IFF(SYN_U(s.SESSION_N, 'lf') < 0.004, 6, IFF(SYN_U(s.SESSION_N, 'lf') < 0.024, 2, IFF(SYN_U(s.SESSION_N, 'lf') < 0.10, 1, 0))) AS N_FAIL
  FROM W_DIGITAL_SESSION s WHERE s.AUTH_METHOD LIKE 'Palavra-passe%'
)
SELECT p.SESSION_N * 10 + f.INDEX AS FAILURE_N, p.SESSION_N, p.DIGITAL_N, p.CUST_N,
       DATEADD(second, -30 * (p.N_FAIL - f.INDEX) - FLOOR(20 * SYN_U2(p.SESSION_N, f.INDEX, 'lfs'))::INT, p.START_TS) AS FAILED_TS,
       CASE WHEN p.N_FAIL = 6 AND f.INDEX = 5
              THEN 'Conta bloqueada após 5 tentativas; palavra-passe reposta por ' || IFF(SYN_U(p.SESSION_N, 'lfr') < 0.6, 'código SMS', 'ligação por e-mail')
            ELSE 'Palavra-passe incorreta' END::VARCHAR AS OUTCOME
FROM p, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, p.N_FAIL))) f
WHERE p.N_FAIL > 0;

-- Chats: who resolves them. Base chance that the virtual assistant settles the matter on its
-- own, by reason (est.), scaled to the target; cancellations always go to an assistant.
CREATE OR REPLACE TABLE W_CHAT AS
WITH c AS (
  SELECT k.*, HOUR(k.CONTACT_TS) BETWEEN 9 AND 20 AS AGENTS_ON,
         CASE WHEN k.REASON = 'Pedido de cancelamento' THEN 0
              WHEN k.REASON IN ('Dúvida sobre fatura', 'Informações comerciais') THEN 0.65
              WHEN k.REASON LIKE 'Falha de serviço%' THEN 0.55
              WHEN k.REASON IN ('Alteração de tarifário', 'Cobertura de rede') THEN 0.45
              WHEN k.REASON IN ('Equipamento', 'Avaria técnica') THEN 0.35
              WHEN k.REASON = 'Reclamação de preço' THEN 0.30
              ELSE 0.20 END AS W
  FROM W_CONTACT_SPAN k WHERE k.CHANNEL = 'Chat'
), k AS (SELECT (SELECT V FROM W_DIGITAL_TARGET WHERE K = 'ASSISTANT_RESOLVED') / AVG(W) AS K FROM c)
SELECT c.CONTACT_N, c.CUST_N, c.CONTACT_TS, c.END_TS, c.REASON, c.AGENTS_ON,
       CASE WHEN SYN_U(c.CONTACT_N, 'botres') < LEAST(0.90, c.W * k.K) THEN 'ASSISTENTE_VIRTUAL'
            WHEN c.AGENTS_ON THEN 'ASSISTENTE' ELSE 'PEDIDO_DE_CONTACTO' END::VARCHAR AS OUTCOME,
       t.TICKET_N, IFF(t.TICKET_N IS NULL, NULL, 'TT-' || TO_VARCHAR(t.OPENED_TS, 'YYYYMMDD') || '-' || t.TICKET_N) AS TICKET_ID,
       bt.INVOICE_NO AS DISPUTED_INVOICE
FROM c CROSS JOIN k
LEFT JOIN W_TICKET t ON t.TICKET_N = c.CONTACT_N
LEFT JOIN W_DISPUTE dp ON dp.CONTACT_N = c.CONTACT_N
LEFT JOIN W_BILL_TOTAL bt ON bt.BILL_N = dp.BILL_N;

-- The conversation, step by step: each step has a speaker, a kind and its point in the chat
-- (resolved by the virtual assistant: 5 steps; handed to an assistant: 9; out of hours: 5).
-- Texts by reason; the closing names the fault ticket or the contested invoice.
CREATE OR REPLACE TABLE W_CHAT_MESSAGE AS
WITH script AS (
  SELECT column1::VARCHAR AS OUTCOME, column2 AS SEQ, column3::VARCHAR AS SPEAKER, column4::VARCHAR AS KIND, column5::FLOAT AS AT, column6::VARCHAR AS PART
  FROM VALUES
    ('ASSISTENTE_VIRTUAL', 1, 'Cliente', 'Pedido', 0.00, 'ABRE'), ('ASSISTENTE_VIRTUAL', 2, 'Assistente virtual', 'Resposta', 0.15, 'RESPOSTA'),
    ('ASSISTENTE_VIRTUAL', 3, 'Cliente', 'Pedido', 0.45, 'CONFIRMA'), ('ASSISTENTE_VIRTUAL', 4, 'Assistente virtual', 'Resposta', 0.80, 'FECHO'),
    ('ASSISTENTE_VIRTUAL', 5, 'Assistente virtual', 'Notificação', 1.00, 'INQUERITO'),
    ('ASSISTENTE', 1, 'Cliente', 'Pedido', 0.00, 'ABRE'), ('ASSISTENTE', 2, 'Assistente virtual', 'Resposta', 0.08, 'RESPOSTA'),
    ('ASSISTENTE', 3, 'Cliente', 'Pedido', 0.18, 'PEDE_PESSOA'), ('ASSISTENTE', 4, 'Assistente virtual', 'Notificação', 0.22, 'TRANSFERE'),
    ('ASSISTENTE', 5, 'Sistema', 'Em espera', 0.26, 'ESPERA'), ('ASSISTENTE', 6, 'Assistente', 'Resposta', 0.50, 'AGENTE'),
    ('ASSISTENTE', 7, 'Cliente', 'Pedido', 0.68, 'CONFIRMA'), ('ASSISTENTE', 8, 'Assistente', 'Resposta', 0.92, 'FECHO_AGENTE'),
    ('ASSISTENTE', 9, 'Assistente virtual', 'Notificação', 1.00, 'INQUERITO'),
    ('PEDIDO_DE_CONTACTO', 1, 'Cliente', 'Pedido', 0.00, 'ABRE'), ('PEDIDO_DE_CONTACTO', 2, 'Assistente virtual', 'Resposta', 0.20, 'RESPOSTA'),
    ('PEDIDO_DE_CONTACTO', 3, 'Cliente', 'Pedido', 0.50, 'PEDE_PESSOA'), ('PEDIDO_DE_CONTACTO', 4, 'Assistente virtual', 'Resposta', 0.85, 'FORA_DE_HORAS'),
    ('PEDIDO_DE_CONTACTO', 5, 'Assistente virtual', 'Notificação', 1.00, 'INQUERITO')
), txt AS (
  -- What the customer writes and what the virtual assistant answers, by reason. Faults the
  -- contact opened a ticket for close with the repair request and its reference.
  SELECT column1::VARCHAR AS REASON, column2::VARCHAR AS ABRE, column3::VARCHAR AS RESPOSTA, column4::VARCHAR AS FECHO
  FROM VALUES
    ('Dúvida sobre fatura', 'Olá, a minha última fatura veio mais alta do que o costume. Porquê?',
     'Olá! Sou a assistente virtual da SnowTelco. Posso mostrar-lhe o detalhe da última fatura por serviço e o que mudou face ao mês anterior.',
     'A diferença vem dos consumos e serviços indicados no detalhe da fatura, que pode consultar na área de cliente e na App Snow.'),
    ('Informações comerciais', 'Que tarifários têm com mais dados móveis?',
     'Olá! Sou a assistente virtual da SnowTelco. Temos tarifários com dados ilimitados e pacotes para juntar ao seu.',
     'Pode ver e aderir às ofertas na App Snow, em Ofertas; a alteração fica ativa no dia seguinte.'),
    ('Alteração de tarifário', 'Quero mudar de tarifário. Como faço?',
     'Olá! Sou a assistente virtual da SnowTelco. Pode mudar de tarifário na App Snow ou aqui comigo: mostro-lhe as opções compatíveis com o seu contrato.',
     'Indiquei-lhe as opções disponíveis; a mudança faz-se em Ofertas e fica confirmada por e-mail.'),
    ('Cobertura de rede', 'Tenho pouca rede em casa. É normal?',
     'Olá! Sou a assistente virtual da SnowTelco. Vou verificar a cobertura e o estado da rede na sua zona.',
     'Registei a sua situação para análise da equipa de rede; entretanto, pode ativar as chamadas por Wi-Fi nas definições do telemóvel.'),
    ('Equipamento', 'O meu router está sempre a desligar-se.',
     'Olá! Sou a assistente virtual da SnowTelco. Vou fazer um teste remoto ao seu equipamento.',
     'O teste remoto detetou uma falha no equipamento; registei um pedido de reparação e avisamos por SMS.'),
    ('Avaria técnica', 'Estou sem internet desde hoje de manhã.',
     'Olá! Sou a assistente virtual da SnowTelco. Vou testar a sua linha e o seu equipamento.',
     'O teste à linha detetou uma avaria; registei um pedido de reparação e avisamos por SMS quando estiver resolvida.'),
    ('Reclamação de preço', 'Porque é que o preço do meu tarifário aumentou?',
     'Olá! Sou a assistente virtual da SnowTelco. A atualização de preços foi comunicada por carta com 30 dias de antecedência.',
     'Pode consultar as novas condições na área de cliente; tem o direito de rescindir sem penalização no prazo indicado na comunicação.'),
    ('Pedido de cancelamento', 'Quero cancelar o meu contrato.',
     'Olá! Sou a assistente virtual da SnowTelco. Para tratar de um pedido de cessação, vou passá-lo a um assistente.', NULL),
    ('Contestação de fatura', 'Não concordo com um valor cobrado na minha fatura.',
     'Olá! Sou a assistente virtual da SnowTelco. Posso registar a sua contestação: indique-me o valor que quer contestar.',
     'Registei a sua contestação; vai receber uma resposta por escrito.'),
    ('Falha de serviço', 'Fiquei sem serviço. Há alguma avaria na minha zona?',
     'Olá! Sou a assistente virtual da SnowTelco. Há uma falha conhecida na sua zona e as equipas estão no terreno.',
     'Registei a sua situação; avisamos por SMS quando o serviço for reposto.'),
    ('Reclamação: serviço ainda não reposto', 'Continuo sem serviço desde a tempestade.',
     'Olá! Sou a assistente virtual da SnowTelco. A reposição na sua zona depende da reconstrução da rede.',
     'Registei a sua reclamação; vamos dar-lhe uma previsão de reposição por SMS.')
), c AS (
  SELECT ch.*, COALESCE(t1.ABRE, t2.ABRE) AS ABRE, COALESCE(t1.RESPOSTA, t2.RESPOSTA) AS RESPOSTA, COALESCE(t1.FECHO, t2.FECHO) AS FECHO,
         DATEDIFF(second, ch.CONTACT_TS, ch.END_TS) AS DUR
  FROM W_CHAT ch
  LEFT JOIN txt t1 ON t1.REASON = ch.REASON
  LEFT JOIN txt t2 ON t2.REASON = 'Falha de serviço' AND ch.REASON LIKE 'Falha de serviço%'
)
SELECT c.CONTACT_N * 100 + s.SEQ AS MESSAGE_N, c.CONTACT_N, c.CUST_N, s.SEQ, s.SPEAKER, s.KIND,
       DATEADD(second, FLOOR(c.DUR * s.AT)::INT, c.CONTACT_TS) AS SENT_TS,
       CASE s.PART
         WHEN 'ABRE' THEN c.ABRE
         WHEN 'RESPOSTA' THEN c.RESPOSTA
         WHEN 'CONFIRMA' THEN IFF(c.OUTCOME = 'ASSISTENTE_VIRTUAL', 'Obrigado, era isso.', 'Está bem, obrigado.')
         WHEN 'PEDE_PESSOA' THEN 'Preciso de falar com um assistente.'
         WHEN 'TRANSFERE' THEN 'Vou transferir a conversa para um assistente. Por favor, aguarde.'
         WHEN 'ESPERA' THEN 'Em espera: ' || (1 + FLOOR(6 * SYN_U(c.CONTACT_N, 'queue')))::INT || ' pessoas à sua frente.'
         WHEN 'AGENTE' THEN 'Olá, sou assistente da SnowTelco e vou ajudar. Já vi o histórico da conversa.'
         WHEN 'FECHO' THEN COALESCE(c.FECHO, 'Questão resolvida.')
                          || COALESCE(' Referência: ' || c.TICKET_ID || '.', '')
                          || COALESCE(' Fatura ' || c.DISPUTED_INVOICE || '.', '')
         WHEN 'FECHO_AGENTE' THEN CASE WHEN c.REASON = 'Pedido de cancelamento' THEN 'Registei o seu pedido de cessação; recebe a confirmação por e-mail.'
                                       WHEN c.TICKET_ID IS NOT NULL THEN 'Registei um pedido de reparação; avisamos por SMS quando estiver resolvido.'
                                       WHEN c.DISPUTED_INVOICE IS NOT NULL THEN 'Registei a sua contestação; tem resposta por escrito em até 15 dias úteis.'
                                       ELSE 'Está resolvido do nosso lado.' END
                                  || COALESCE(' Referência: ' || c.TICKET_ID || '.', '')
                                  || COALESCE(' Fatura ' || c.DISPUTED_INVOICE || '.', '')
         WHEN 'FORA_DE_HORAS' THEN 'O chat com assistentes funciona das 9h às 21h. Registei o seu pedido e vamos contactá-lo no próximo dia útil.'
                                   || COALESCE(' Referência: ' || c.TICKET_ID || '.', '')
         WHEN 'INQUERITO' THEN 'Obrigado pelo contacto. Avalie esta conversa de 1 a 5.'
       END::VARCHAR AS TEXT
FROM c JOIN script s ON s.OUTCOME = c.OUTCOME;

-- Bill delivery: the medium the account had on the bill date (02_world_45). E-mails go out
-- the morning after the overnight bill run, app notices an hour later, structured invoices
-- to public bodies go to the public e-invoicing network at dawn, paper to the post two days
-- later (est.). 0.3% of e-mails bounce; the bill stays in the customer area (est.).
CREATE OR REPLACE TABLE W_BILL_DELIVERY AS
WITH b AS (
  SELECT bt.BILL_N, bt.CUST_N, bt.ACCOUNT_N, bt.INVOICE_NO, bt.BILL_DATE,
         IFF(e.EINV_FROM <= bt.BILL_DATE, e.MEDIUM, 'PAPER')::VARCHAR AS MEDIUM
  FROM W_BILL_TOTAL bt LEFT JOIN W_EINVOICE e ON e.CUST_N = bt.CUST_N
)
SELECT b.*,
       CASE b.MEDIUM
         WHEN 'EMAIL' THEN DATEADD(minute, 420 + FLOOR(120 * SYN_U(b.BILL_N, 'dlv'))::INT, b.BILL_DATE::TIMESTAMP_NTZ)
         WHEN 'APP' THEN DATEADD(minute, 480 + FLOOR(120 * SYN_U(b.BILL_N, 'dlv'))::INT, b.BILL_DATE::TIMESTAMP_NTZ)
         WHEN 'CIUS_PT' THEN DATEADD(minute, 360 + FLOOR(60 * SYN_U(b.BILL_N, 'dlv'))::INT, b.BILL_DATE::TIMESTAMP_NTZ)
         ELSE DATEADD(day, 2, b.BILL_DATE)::TIMESTAMP_NTZ END AS SENT_TS,
       IFF(b.MEDIUM = 'EMAIL' AND SYN_U(b.BILL_N, 'bounce') < 0.003, 'Não entregue (endereço inválido)', 'Entregue')::VARCHAR AS STATUS   -- 0.3% of e-mails bounce (est.)
FROM b;

-- Summer time: a time in the skipped hour (W_DST_GAP, 02_world_95) moves back an hour when
-- it leads to the event it explains (a session start, a failed sign-in), and on an hour
-- otherwise, as a Lisbon clock shows it.
UPDATE W_DIGITAL_SESSION s SET START_TS = DATEADD(hour, -1, s.START_TS) FROM W_DST_GAP g WHERE s.START_TS >= g.G0 AND s.START_TS < g.G1;
UPDATE W_DIGITAL_SESSION s SET END_TS = DATEADD(hour, 1, s.END_TS) FROM W_DST_GAP g WHERE s.END_TS >= g.G0 AND s.END_TS < g.G1;
UPDATE W_LOGIN_FAILURE f SET FAILED_TS = DATEADD(hour, -1, f.FAILED_TS) FROM W_DST_GAP g WHERE f.FAILED_TS >= g.G0 AND f.FAILED_TS < g.G1;
UPDATE W_CHAT_MESSAGE m SET SENT_TS = DATEADD(hour, 1, m.SENT_TS) FROM W_DST_GAP g WHERE m.SENT_TS >= g.G0 AND m.SENT_TS < g.G1;

SELECT CASE
         WHEN (SELECT COUNT(*) - COUNT(DISTINCT SESSION_N) FROM W_DIGITAL_SESSION) > 0
           THEN 'CHECK FAILED (digital): session keys repeat'
         -- Every digital event has its session.
         WHEN (SELECT COUNT(*) FROM W_ORDER o LEFT JOIN W_DIGITAL_SESSION s ON s.ORDER_N = o.ORDER_N WHERE o.SALES_CHANNEL = 2 AND s.SESSION_N IS NULL)
            + (SELECT COUNT(*) FROM W_CART c LEFT JOIN W_DIGITAL_SESSION s ON s.CART_N = c.CART_N WHERE s.SESSION_N IS NULL)
            + (SELECT COUNT(*) FROM W_CONTACT k LEFT JOIN W_DIGITAL_SESSION s ON s.CONTACT_N = k.CONTACT_N
               WHERE k.CHANNEL IN ('App Snow', 'Chat') AND s.SESSION_N IS NULL) > 0
           THEN 'CHECK FAILED (digital): online orders, carts or app and chat contacts without a session'
         -- ... by an account open that day (the app and biometrics only once in use).
         WHEN (SELECT COUNT(*) FROM W_DIGITAL_SESSION s JOIN W_DIGITAL_ID d ON d.DIGITAL_N = s.DIGITAL_N
               WHERE s.START_TS::DATE < d.REG_DATE OR s.START_TS::DATE >= COALESCE(d.WEB_TO, '9999-12-31')
                  OR (s.CHANNEL = 'App Snow' AND (d.APP_FROM IS NULL OR s.START_TS::DATE < d.APP_FROM OR s.START_TS::DATE >= COALESCE(d.APP_TO, '9999-12-31')))
                  OR (s.AUTH_METHOD = 'Biometria' AND (d.BIOMETRIC_FROM IS NULL OR s.START_TS::DATE < d.BIOMETRIC_FROM))) > 0
           THEN 'CHECK FAILED (digital): sessions before the account, the app or biometrics, or after the account closed'
         WHEN (SELECT COUNT(*) FROM W_DIGITAL_SESSION WHERE END_TS < START_TS) > 0
           THEN 'CHECK FAILED (digital): sessions ending before they start'
         WHEN (SELECT COUNT(*) FROM W_DIGITAL_SESSION s JOIN W_SERVICE_ORDER so ON so.ORDER_N = s.ORDER_N
               WHERE so.START_TS NOT BETWEEN s.START_TS AND s.END_TS) > 0
           THEN 'CHECK FAILED (digital): order sessions that do not contain the order'
         -- Chats: one conversation per chat contact, opened by the customer, inside the contact.
         WHEN (SELECT COUNT(*) FROM W_CONTACT k LEFT JOIN W_CHAT c ON c.CONTACT_N = k.CONTACT_N WHERE k.CHANNEL = 'Chat' AND c.CONTACT_N IS NULL) > 0
           THEN 'CHECK FAILED (digital): chat contacts without a conversation'
         WHEN (SELECT COUNT(*) FROM W_CHAT_MESSAGE m JOIN W_CHAT c ON c.CONTACT_N = m.CONTACT_N
               WHERE m.SENT_TS < c.CONTACT_TS OR m.SENT_TS > DATEADD(hour, 1, c.END_TS) OR m.TEXT IS NULL OR (m.SEQ = 1 AND m.SPEAKER <> 'Cliente')) > 0
           THEN 'CHECK FAILED (digital): chat messages outside the chat, empty or not opened by the customer'
         WHEN (SELECT COUNT(*) FROM W_CHAT WHERE OUTCOME = 'ASSISTENTE' AND NOT AGENTS_ON) > 0
           THEN 'CHECK FAILED (digital): chats handed to an assistant out of hours'
         -- Bills: one delivery per issued bill; Floco and public bodies never on paper.
         WHEN (SELECT COUNT(*) FROM W_BILL_TOTAL) <> (SELECT COUNT(DISTINCT BILL_N) FROM W_BILL_DELIVERY)
           OR (SELECT COUNT(*) FROM W_BILL_DELIVERY) <> (SELECT COUNT(DISTINCT BILL_N) FROM W_BILL_DELIVERY)
           THEN 'CHECK FAILED (digital): issued bills without exactly one delivery'
         WHEN (SELECT COUNT(*) FROM W_BILL_DELIVERY b JOIN W_DIGITAL_ID d ON d.CUST_N = b.CUST_N
               WHERE b.MEDIUM = 'PAPER' AND (d.FLOCO_FROM <= b.BILL_DATE OR d.CUST_TYPE = 'PUB')) > 0
           THEN 'CHECK FAILED (digital): Floco or public-body bills on paper'
         WHEN (SELECT COUNT(*) FROM W_DIGITAL_SESSION s, W_DST_GAP g WHERE s.START_TS >= g.G0 AND s.START_TS < g.G1 OR s.END_TS >= g.G0 AND s.END_TS < g.G1)
            + (SELECT COUNT(*) FROM W_CHAT_MESSAGE m, W_DST_GAP g WHERE m.SENT_TS >= g.G0 AND m.SENT_TS < g.G1)
            + (SELECT COUNT(*) FROM W_LOGIN_FAILURE f, W_DST_GAP g WHERE f.FAILED_TS >= g.G0 AND f.FAILED_TS < g.G1) > 0
           THEN 'CHECK FAILED (digital): timestamps in the skipped DST hour'
         ELSE 'digital OK: ' || (SELECT COUNT(*) FROM W_DIGITAL_SESSION) || ' sessions ('
              || (SELECT COUNT_IF(KIND < 10) FROM W_DIGITAL_SESSION) || ' behind events, '
              || (SELECT COUNT_IF(KIND = 10) FROM W_DIGITAL_SESSION) || ' everyday from ' || (SELECT DAILY_FROM FROM W_PARAM) || '; '
              || (SELECT ROUND(100 * COUNT_IF(CHANNEL = 'App Snow') / COUNT(*)) FROM W_DIGITAL_SESSION) || '% in the app); failed sign-ins '
              || (SELECT COUNT(*) FROM W_LOGIN_FAILURE) || '; chats ' || (SELECT COUNT(*) FROM W_CHAT) || ' ('
              || (SELECT ROUND(100 * COUNT_IF(OUTCOME = 'ASSISTENTE_VIRTUAL') / COUNT(*), 1) FROM W_CHAT) || '% resolved by the virtual assistant), messages '
              || (SELECT COUNT(*) FROM W_CHAT_MESSAGE) || '; bill deliveries ' || (SELECT COUNT(*) FROM W_BILL_DELIVERY) || ' ('
              || (SELECT ROUND(100 * COUNT_IF(MEDIUM <> 'PAPER') / COUNT(*), 1) FROM W_BILL_DELIVERY) || '% electronic)'
       END;
