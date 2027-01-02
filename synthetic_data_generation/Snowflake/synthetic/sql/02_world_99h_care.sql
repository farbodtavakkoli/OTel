-- =============================================================================
-- SnowTelco world model, part 9h (data release V5): care and customer detail. Built after
-- every other layer, it only creates its own tables:
-- * W_TICKET_ITEM: the line, service or device each trouble ticket concerns, among what the
--   customer held that day and as the ticket's reason, repair visit and chat imply.
-- * W_SURVEY_RESPONSE: post-contact surveys (the chat's 1-to-5 rating, the app's, the SMS and
--   e-mail surveys with a 0-to-10 recommendation score), answered at realistic rates and scored
--   from what happened in the contact (resolved first time or not, wait, escalation).
-- * W_PROBLEM_WORKAROUND, W_WORKAROUND_APPLIED: the temporary fixes for the known problems and
--   the tickets they were applied to.
-- * W_CARE_DETAIL_ORG, W_CREDIT_REFERENCE: the credit bureau consulted for companies' credit
--   profiles, and the Segurança Social as the issuer of the staff's NISS.
-- * W_STAFF_NISS: the social security number of each of SnowTelco's own employees in the data.
-- * W_PORT_RULE, W_PORT_ATTEMPT, W_PORT_STEP: ANACOM's portability rules, the requests refused
--   or withdrawn before a number was ported, and every request's steps.
-- * W_LINE_USER: the named users of business mobile lines and of additional cards.
-- Labels start with 99h_. Rates and rules marked (est.) are estimates.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- -----------------------------------------------------------------------------
-- What each ticket concerns. The world draws a ticket per customer and reason (02_world_80),
-- so the item is drawn among the lines in force on the ticket's day:
-- * a fault or equipment ticket that got a repair visit concerns the broadband line the visit
--   was booked for (02_world_85: the first in force) and, for equipment, its router;
-- * a chat about a fault concerns the fixed internet line ("Estou sem internet", 02_world_96),
--   a chat about equipment the router ("O meu router está sempre a desligar-se");
-- * a coverage ticket concerns a mobile line (IoT cards if there is none); a customer with no
--   mobile line means the Wi-Fi at home, so the item is the router of the broadband line;
-- * otherwise faults split by service (est.: fixed internet 50%, TV 22%, mobile 18%, IoT cards
--   10%, fixed phone 6%, streaming 4%) and equipment faults by device (est.: routers 55%,
--   TV boxes 28%, handsets 14%, SIM cards 3%), shared among the customer's lines or devices;
-- * blackout tickets concern the line whose serving site went down (mobile first, as the
--   assurance load links them), storm and fire tickets the access that was cut (W_FIXED_OUTAGE)
--   or the mobile line on the site that was down longest;
-- * fraud tickets concern the swapped line with its fraudulent SIM, every line of the IRSF
--   victim, or every line taken with the usurped identity (several items per ticket).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_TICKET_ITEM AS
WITH t AS (
  SELECT t.TICKET_N, t.CUST_N, t.OPENED_TS::DATE AS D, t.REASON, t.EVENT_KEY, t.IMPACT_KIND,
         COALESCE(c.CHANNEL, 'Linha de apoio') AS CHANNEL, r.TICKET_N IS NOT NULL AS HAS_REPAIR
  FROM W_TICKET t
  LEFT JOIN W_CONTACT c ON c.CONTACT_N = t.CONTACT_N
  LEFT JOIN (SELECT DISTINCT TICKET_N FROM W_WORK_ORDER WHERE WORK_TYPE = 'REPARACAO' AND TICKET_N IS NOT NULL) r ON r.TICKET_N = t.TICKET_N
), lf AS (
  -- lines in force on the ticket's day (TV packs are options of the TV line, not lines)
  SELECT t.TICKET_N, t.REASON, t.CHANNEL, t.HAS_REPAIR, l.LINE_N,
         CASE WHEN l.LINE_TYPE = 'BROADBAND' THEN 'BB' WHEN l.COMPONENT = 'M2M_1GB' THEN 'M2M' WHEN l.LINE_TYPE = 'MOBILE' THEN 'MOB'
              WHEN l.LINE_TYPE = 'TV' THEN 'TV' WHEN l.LINE_TYPE = 'FIXED_VOICE' THEN 'FV' ELSE 'OTT' END AS GRP
  FROM t JOIN W_LINE l ON l.CUST_N = t.CUST_N AND t.D BETWEEN l.START_DATE AND COALESCE(l.END_DATE, '9999-12-31')
  WHERE t.REASON IN ('Avaria técnica', 'Cobertura de rede', 'Equipamento') AND l.LINE_TYPE <> 'TV_PACK'
), g AS (
  SELECT lf.*, COUNT(*) OVER (PARTITION BY lf.TICKET_N, lf.GRP) AS N_GRP,
         COUNT_IF(lf.GRP = 'BB') OVER (PARTITION BY lf.TICKET_N) AS N_BB,
         COUNT_IF(lf.GRP = 'MOB') OVER (PARTITION BY lf.TICKET_N) AS N_MOB,
         COUNT_IF(lf.GRP = 'M2M') OVER (PARTITION BY lf.TICKET_N) AS N_M2M,
         MIN(IFF(lf.GRP = 'BB', lf.LINE_N, NULL)) OVER (PARTITION BY lf.TICKET_N) AS FIRST_BB
  FROM lf
), lw AS (
  SELECT g.*,
         (CASE WHEN g.REASON = 'Cobertura de rede' AND g.N_MOB > 0 THEN IFF(g.GRP = 'MOB', 1, 0)
               WHEN g.REASON = 'Cobertura de rede' AND g.N_M2M > 0 THEN IFF(g.GRP = 'M2M', 1, 0)
               WHEN g.REASON = 'Cobertura de rede' AND g.N_BB > 0 THEN IFF(g.LINE_N = g.FIRST_BB, 1, 0)
               WHEN g.HAS_REPAIR AND g.N_BB > 0 THEN IFF(g.LINE_N = g.FIRST_BB, 1, 0)
               WHEN g.CHANNEL = 'Chat' AND g.N_BB > 0 THEN IFF(g.GRP = 'BB', 1, 0)
               -- shares of technical faults by service (est.)
               ELSE CASE g.GRP WHEN 'BB' THEN 0.50 WHEN 'TV' THEN 0.22 WHEN 'MOB' THEN 0.18 WHEN 'M2M' THEN 0.10
                               WHEN 'FV' THEN 0.06 ELSE 0.04 END END / g.N_GRP)::NUMBER(38, 12) AS W,
         CASE WHEN g.REASON = 'Cobertura de rede' AND g.N_MOB = 0 AND g.N_M2M = 0 AND g.N_BB > 0 THEN 'WIFI'
              WHEN g.REASON = 'Cobertura de rede' THEN 'MOVEL'
              WHEN g.HAS_REPAIR AND g.N_BB > 0 THEN 'REPARACAO'
              WHEN g.CHANNEL = 'Chat' AND g.N_BB > 0 THEN 'CHAT' ELSE 'PESO' END AS RULE
  FROM g
), lp AS (
  SELECT lw.*, SUM(lw.W) OVER (PARTITION BY lw.TICKET_N ORDER BY lw.GRP, lw.LINE_N ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS CUM,
         SUM(lw.W) OVER (PARTITION BY lw.TICKET_N) AS TOT
  FROM lw
), line_pick AS (
  SELECT lp.TICKET_N, lp.REASON, lp.LINE_N, lp.GRP, lp.RULE
  FROM lp
  WHERE lp.W > 0 AND lp.CUM > SYN_U(lp.TICKET_N, '99h_item') * lp.TOT
  QUALIFY ROW_NUMBER() OVER (PARTITION BY lp.TICKET_N ORDER BY lp.CUM, lp.LINE_N) = 1
), dv AS (
  -- devices in force on lines in force, for equipment tickets
  SELECT t.TICKET_N, t.CHANNEL, t.HAS_REPAIR, d.DEVICE_N, d.LINE_N,
         IFF(d.DEVICE_TYPE IN ('ONT_ROUTER', 'ROUTER_DSL'), 'ROUTER', d.DEVICE_TYPE) AS DGRP,
         fb.FIRST_BB
  FROM t
  JOIN W_LINE l ON l.CUST_N = t.CUST_N AND t.D BETWEEN l.START_DATE AND COALESCE(l.END_DATE, '9999-12-31')
  JOIN W_DEVICE d ON d.LINE_N = l.LINE_N AND d.INSTALL_DATE <= t.D AND COALESCE(d.REMOVED_DATE, '9999-12-31') > t.D
  LEFT JOIN (SELECT TICKET_N, MIN(IFF(GRP = 'BB', LINE_N, NULL)) AS FIRST_BB FROM lf GROUP BY 1) fb ON fb.TICKET_N = t.TICKET_N
  WHERE t.REASON = 'Equipamento'
), dg AS (
  SELECT dv.*, COUNT(*) OVER (PARTITION BY dv.TICKET_N, dv.DGRP) AS N_GRP,
         COUNT_IF(dv.DGRP = 'ROUTER') OVER (PARTITION BY dv.TICKET_N) AS N_ROUTER,
         COUNT_IF(dv.DGRP <> 'SIM') OVER (PARTITION BY dv.TICKET_N) AS N_NOT_SIM,
         COUNT_IF(dv.DGRP = 'ROUTER' AND dv.LINE_N = dv.FIRST_BB) OVER (PARTITION BY dv.TICKET_N) AS N_VISIT_ROUTER
  FROM dv
), dw AS (
  -- a customer with only SIM cards from SnowTelco calls about a SIM in 15% of cases (est.); otherwise
  -- about a phone of their own, and the ticket concerns the mobile line (line_pick)
  SELECT dg.*,
         (CASE WHEN dg.HAS_REPAIR AND dg.N_VISIT_ROUTER > 0 THEN IFF(dg.DGRP = 'ROUTER' AND dg.LINE_N = dg.FIRST_BB, 1, 0)
               WHEN dg.CHANNEL = 'Chat' AND dg.N_ROUTER > 0 THEN IFF(dg.DGRP = 'ROUTER', 1, 0)
               WHEN dg.N_NOT_SIM = 0 THEN IFF(SYN_U(dg.TICKET_N, '99h_sim') < 0.15, 1, 0)
               -- shares of equipment faults by device (est.)
               ELSE CASE dg.DGRP WHEN 'ROUTER' THEN 0.55 WHEN 'TV_BOX' THEN 0.28 WHEN 'HANDSET' THEN 0.14 ELSE 0.03 END END
          / dg.N_GRP)::NUMBER(38, 12) AS W,
         CASE WHEN dg.HAS_REPAIR AND dg.N_VISIT_ROUTER > 0 THEN 'REPARACAO' WHEN dg.CHANNEL = 'Chat' AND dg.N_ROUTER > 0 THEN 'CHAT' ELSE 'PESO' END AS RULE
  FROM dg
), dp AS (
  SELECT dw.*, SUM(dw.W) OVER (PARTITION BY dw.TICKET_N ORDER BY dw.DGRP, dw.DEVICE_N ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS CUM,
         SUM(dw.W) OVER (PARTITION BY dw.TICKET_N) AS TOT
  FROM dw
), device_pick AS (
  SELECT dp.TICKET_N, dp.LINE_N, dp.DEVICE_N, dp.RULE
  FROM dp
  WHERE dp.W > 0 AND dp.CUM > SYN_U(dp.TICKET_N, '99h_dev') * dp.TOT
  QUALIFY ROW_NUMBER() OVER (PARTITION BY dp.TICKET_N ORDER BY dp.CUM, dp.DEVICE_N) = 1
), wifi AS (
  -- the router of the broadband line a coverage ticket without a mobile line concerns
  SELECT lp.TICKET_N, d.DEVICE_N
  FROM line_pick lp
  JOIN t ON t.TICKET_N = lp.TICKET_N
  JOIN W_DEVICE d ON d.LINE_N = lp.LINE_N AND d.DEVICE_TYPE IN ('ONT_ROUTER', 'ROUTER_DSL')
       AND d.INSTALL_DATE <= t.D AND COALESCE(d.REMOVED_DATE, '9999-12-31') > t.D
  WHERE lp.RULE = 'WIFI'
  QUALIFY ROW_NUMBER() OVER (PARTITION BY lp.TICKET_N ORDER BY d.INSTALL_DATE DESC, d.DEVICE_N) = 1
), bo AS (
  -- the blackout: the line whose serving site went down on 28 April 2025 (02_world_80's hit)
  SELECT t.TICKET_N, l.LINE_N
  FROM t
  JOIN W_LINE l ON l.CUST_N = t.CUST_N AND l.START_DATE <= '2025-04-28' AND COALESCE(l.END_DATE, '9999-12-31') > '2025-04-28'
       AND l.LINE_TYPE IN ('MOBILE', 'BROADBAND', 'FIXED_VOICE', 'TV')
  JOIN W_LINE_SITE ls ON ls.LINE_N = l.LINE_N
  JOIN (SELECT DISTINCT SITE_N FROM W_SITE_OUTAGE WHERE ORIGIN = 'BLACKOUT') o ON o.SITE_N = ls.SITE_N
  WHERE t.REASON = 'Falha de serviço (apagão)'
  QUALIFY ROW_NUMBER() OVER (PARTITION BY t.TICKET_N
                             ORDER BY CASE l.LINE_TYPE WHEN 'MOBILE' THEN 0 WHEN 'BROADBAND' THEN 1 WHEN 'FIXED_VOICE' THEN 2 ELSE 3 END,
                                      IFF(l.COMPONENT = 'M2M_1GB', 1, 0), l.LINE_N) = 1
), sm AS (
  -- a storm or fire that took the customer's radio site down (02_world_80's site_down)
  SELECT t.TICKET_N, l.LINE_N
  FROM t
  JOIN W_LINE l ON l.CUST_N = t.CUST_N AND l.LINE_TYPE = 'MOBILE'
  JOIN W_LINE_SITE ls ON ls.LINE_N = l.LINE_N
  JOIN W_SITE_OUTAGE o ON o.SITE_N = ls.SITE_N AND o.EVENT_KEY = t.EVENT_KEY AND o.HOURS_DOWN >= 3
       AND o.DOWN_FROM::DATE BETWEEN l.START_DATE AND COALESCE(l.END_DATE, '9999-12-31')
  WHERE t.IMPACT_KIND = 'MOBILE'
  QUALIFY ROW_NUMBER() OVER (PARTITION BY t.TICKET_N ORDER BY o.HOURS_DOWN DESC, o.OUTAGE_N, l.LINE_N) = 1
), sf AS (
  -- a storm or fire that cut the customer's fixed access
  SELECT t.TICKET_N, f.LINE_N
  FROM t JOIN W_FIXED_OUTAGE f ON f.CUST_N = t.CUST_N AND f.EVENT_KEY = t.EVENT_KEY
  WHERE t.IMPACT_KIND = 'FIXED'
  QUALIFY ROW_NUMBER() OVER (PARTITION BY t.TICKET_N ORDER BY f.LINE_N) = 1
), fr AS (
  SELECT t.TICKET_N, f.LINE_N, IFF(f.FRAUD_TYPE = 'SIM_SWAP', f.LINE_N * 10 + 5, NULL) AS DEVICE_N
  FROM t JOIN W_FRAUD f ON f.CUST_N = t.CUST_N AND f.FRAUD_TYPE IN ('SIM_SWAP', 'IRSF')
  WHERE t.REASON IN ('Fraude: SIM swap', 'Fraude: tráfego IRSF')
  UNION ALL
  SELECT t.TICKET_N, l.LINE_N, NULL
  FROM t JOIN W_LINE l ON l.CUST_N = t.CUST_N AND l.START_DATE <= t.D AND l.LINE_TYPE <> 'TV_PACK'
  WHERE t.REASON = 'Fraude: subscrição com identidade usurpada'
), items AS (
  SELECT dp.TICKET_N, 1::NUMBER(4, 0) AS ITEM_K, dp.LINE_N, dp.DEVICE_N, dp.RULE::VARCHAR AS RULE FROM device_pick dp
  UNION ALL
  SELECT lp.TICKET_N, 1, lp.LINE_N, w.DEVICE_N, lp.RULE
  FROM line_pick lp
  LEFT JOIN wifi w ON w.TICKET_N = lp.TICKET_N
  LEFT JOIN device_pick dp ON dp.TICKET_N = lp.TICKET_N
  WHERE dp.TICKET_N IS NULL
  UNION ALL SELECT TICKET_N, 1, LINE_N, NULL, 'APAGAO' FROM bo
  UNION ALL SELECT TICKET_N, 1, LINE_N, NULL, 'SITE_EM_BAIXO' FROM sm
  UNION ALL SELECT TICKET_N, 1, LINE_N, NULL, 'CORTE_FIXO' FROM sf
  UNION ALL SELECT TICKET_N, ROW_NUMBER() OVER (PARTITION BY TICKET_N ORDER BY LINE_N), LINE_N, DEVICE_N, 'FRAUDE' FROM fr
), fallback AS (
  -- no line in force that day: the line the customer held last before it (else its first one)
  SELECT t.TICKET_N, 1::NUMBER(4, 0) AS ITEM_K, l.LINE_N, NULL::NUMBER AS DEVICE_N, 'SEM_LINHA_ATIVA'::VARCHAR AS RULE
  FROM t
  LEFT JOIN (SELECT DISTINCT TICKET_N FROM items) i ON i.TICKET_N = t.TICKET_N
  JOIN W_LINE l ON l.CUST_N = t.CUST_N AND l.LINE_TYPE <> 'TV_PACK'
  WHERE i.TICKET_N IS NULL
  QUALIFY ROW_NUMBER() OVER (PARTITION BY t.TICKET_N ORDER BY IFF(l.START_DATE <= t.D, 0, 1), IFF(l.START_DATE <= t.D, DATEDIFF(day, l.START_DATE, t.D),
                                                                   DATEDIFF(day, t.D, l.START_DATE)), l.LINE_N) = 1
), all_items AS (
  SELECT * FROM items UNION ALL SELECT * FROM fallback
)
SELECT i.TICKET_N, i.ITEM_K, t.CUST_N, i.LINE_N, i.DEVICE_N, i.RULE, t.REASON,
       IFF(i.DEVICE_N IS NOT NULL, 'EQUIPAMENTO', 'LINHA')::VARCHAR AS ITEM_KIND,
       CASE WHEN t.REASON = 'Avaria técnica' THEN 'Diagnosticar e reparar'
            WHEN t.REASON = 'Cobertura de rede' THEN IFF(i.RULE = 'WIFI', 'Analisar a cobertura Wi-Fi na casa do cliente', 'Analisar a cobertura de rede')
            WHEN t.REASON = 'Equipamento' THEN IFF(i.DEVICE_N IS NOT NULL, 'Reparar ou substituir o equipamento', 'Apoiar na configuração do equipamento do cliente')
            WHEN t.REASON = 'Fraude: SIM swap' THEN 'Bloquear o cartão SIM fraudulento e emitir segunda via'
            WHEN t.REASON = 'Fraude: tráfego IRSF' THEN 'Barrar as chamadas para destinos internacionais de tarifação adicional'
            WHEN t.REASON LIKE 'Fraude%' THEN 'Suspender o serviço contratado com identidade usurpada'
            ELSE 'Repor o serviço' END::VARCHAR AS ACTION
FROM all_items i JOIN t ON t.TICKET_N = i.TICKET_N;

-- -----------------------------------------------------------------------------
-- Post-contact surveys. Every chat ends with "Avalie esta conversa de 1 a 5" (02_world_96) and
-- the app asks for 1 to 5 stars after a request; an answered helpline call, a shop visit and an
-- answered e-mail get an SMS or e-mail survey: 0 to 10, would you recommend SnowTelco, and was
-- your matter resolved. SMS and e-mail surveys go to one contact per customer and month at most,
-- the SMS only to a customer with a mobile number on file (est.). Answer rates (est.): chat 18%,
-- app 6%, helpline SMS 9%, shop SMS 7%, e-mail 4%. An SMS link lasts 48 h, an e-mail 7 days (est.).
-- The score follows the contact: resolved first time (+1.0) or not (-0.4), the virtual assistant
-- alone (+0.4), an out-of-hours chat left for a callback (-0.7), an app or shop request (+0.6, +0.7;
-- -0.2 if it opened a ticket), less for a wait over 5 minutes (-0.5), an abandoned attempt (-0.3),
-- an escalation (-0.3) or a price, cancellation or contested-bill contact (-0.5), plus a standard
-- normal draw (all est.). The 1-5 rating cuts that score at -1.2, -0.5, 0.2 and 0.9; the 0-10
-- score is 6.5 + 2.2 x it, rounded; "resolved" is yes for 92% of contacts resolved first time and
-- 12% of the rest (est.).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_SURVEY_RESPONSE AS
WITH h AS (
  SELECT h.CONTACT_N, h.CUST_N, h.CHANNEL, h.OUTCOME, h.REASON, h.START_TS, COALESCE(h.END_TS, h.START_TS) AS END_TS,
         h.WAIT_S, h.ABANDONED_ATTEMPTS, COALESCE(h.ESCALATED, FALSE) AS ESCALATED, COALESCE(h.HAS_TICKET, FALSE) AS HAS_TICKET,
         COALESCE(h.RESOLVED_FIRST_CONTACT, FALSE) AS RFC,
         CASE WHEN h.CHANNEL = 'Chat' THEN 'CHAT'
              WHEN h.CHANNEL = 'App Snow' AND h.OUTCOME = 'SELF_SERVICE' THEN 'APP'
              WHEN h.CHANNEL = 'Linha de apoio' AND h.OUTCOME = 'ATENDIDA' AND d.CONTACT_MOBILE IS NOT NULL THEN 'SMS'
              WHEN h.CHANNEL = 'Loja' AND h.OUTCOME = 'ATENDIDO_NA_LOJA' AND d.CONTACT_MOBILE IS NOT NULL THEN 'SMS'
              WHEN h.CHANNEL = 'E-mail' AND h.OUTCOME = 'RESPONDIDO' AND d.HAS_EMAIL THEN 'EMAIL' END AS SURVEY
  FROM W_CONTACT_HANDLING h JOIN W_DIGITAL_ID d ON d.CUST_N = h.CUST_N
), inv AS (
  SELECT h.*
  FROM h
  WHERE h.SURVEY IS NOT NULL
  QUALIFY h.SURVEY IN ('CHAT', 'APP')
       OR ROW_NUMBER() OVER (PARTITION BY h.CUST_N, h.SURVEY IN ('SMS', 'EMAIL'), DATE_TRUNC(month, h.START_TS)
                             ORDER BY h.START_TS, h.CONTACT_N) = 1
), s AS (
  SELECT i.*,
         CASE i.SURVEY WHEN 'CHAT' THEN 0.18 WHEN 'APP' THEN 0.06 WHEN 'EMAIL' THEN 0.04 ELSE IFF(i.CHANNEL = 'Loja', 0.07, 0.09) END AS P_ANSWER,
         CASE i.SURVEY WHEN 'CHAT' THEN i.END_TS WHEN 'APP' THEN i.END_TS
                       WHEN 'EMAIL' THEN DATEADD(hour, 10, DATEADD(day, 1, i.END_TS::DATE)::TIMESTAMP_NTZ)
                       ELSE DATEADD(minute, IFF(i.CHANNEL = 'Loja', 30 + FLOOR(90 * SYN_U(i.CONTACT_N, '99h_sent'))::INT,
                                                5 + FLOOR(25 * SYN_U(i.CONTACT_N, '99h_sent'))::INT), i.END_TS) END AS SENT_TS,
         -- minutes from the invitation to the answer (est.)
         CASE i.SURVEY WHEN 'CHAT' THEN (15 + 165 * SYN_U(i.CONTACT_N, '99h_lag')) / 60
                       WHEN 'APP' THEN (5 + 115 * SYN_U(i.CONTACT_N, '99h_lag')) / 60
                       WHEN 'EMAIL' THEN EXP(5.0 + 1.5 * SYN_N(i.CONTACT_N, '99h_lag'))
                       ELSE EXP(1.6 + 1.3 * SYN_N(i.CONTACT_N, '99h_lag')) END AS LAG_MIN,
         CASE WHEN i.CHANNEL = 'Chat' AND i.OUTCOME = 'ASSISTENTE_VIRTUAL' THEN 0.4
              WHEN i.CHANNEL = 'Chat' AND i.OUTCOME = 'PEDIDO_DE_CONTACTO' THEN -0.7
              WHEN i.CHANNEL IN ('App Snow', 'Loja') THEN IFF(i.HAS_TICKET, -0.2, IFF(i.CHANNEL = 'Loja', 0.7, 0.6))
              WHEN i.RFC THEN 1.0 ELSE -0.4 END
         + IFF(i.WAIT_S > 300, -0.5, 0) + IFF(i.ABANDONED_ATTEMPTS > 0, -0.3, 0) + IFF(i.ESCALATED, -0.3, 0)
         + IFF(i.REASON IN ('Reclamação de preço', 'Pedido de cancelamento', 'Contestação de fatura'), -0.5, 0)
         + SYN_N(i.CONTACT_N, '99h_sat') AS Z,
         IFF(i.CHANNEL = 'Loja', NOT i.HAS_TICKET, i.RFC) AS RESOLVED
  FROM inv i
  WHERE SYN_U(i.CONTACT_N, '99h_answer') < CASE i.SURVEY WHEN 'CHAT' THEN 0.18 WHEN 'APP' THEN 0.06 WHEN 'EMAIL' THEN 0.04
                                                         ELSE IFF(i.CHANNEL = 'Loja', 0.07, 0.09) END
)
SELECT s.CONTACT_N, s.CUST_N, s.CHANNEL, s.OUTCOME, s.SURVEY, s.SENT_TS,
       DATEADD(second, ROUND(60 * s.LAG_MIN)::INT, s.SENT_TS) AS ANSWER_TS, s.RFC AS RESOLVED_FIRST_CONTACT,
       IFF(s.SURVEY IN ('CHAT', 'APP'), CASE WHEN s.Z < -1.2 THEN 1 WHEN s.Z < -0.5 THEN 2 WHEN s.Z < 0.2 THEN 3 WHEN s.Z < 0.9 THEN 4 ELSE 5 END,
           NULL)::NUMBER(2, 0) AS CSAT,
       IFF(s.SURVEY IN ('SMS', 'EMAIL'), LEAST(10, GREATEST(0, ROUND(6.5 + 2.2 * s.Z))), NULL)::NUMBER(2, 0) AS NPS,
       IFF(s.SURVEY IN ('SMS', 'EMAIL'), IFF(SYN_U(s.CONTACT_N, '99h_res') < IFF(s.RESOLVED, 0.92, 0.12), 'Sim', 'Não'), NULL)::VARCHAR AS SAYS_RESOLVED
FROM s
WHERE s.LAG_MIN <= IFF(s.SURVEY = 'EMAIL', 7 * 1440, IFF(s.SURVEY = 'SMS', 2 * 1440, 60))
  AND DATEADD(second, ROUND(60 * s.LAG_MIN)::INT, s.SENT_TS) < DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM));

-- -----------------------------------------------------------------------------
-- Workarounds for the known problems (catalog.py's KNOWN_PROBLEMS 1-9) and the tickets they were
-- applied to (est. shares): Wi-Fi calling for poor coverage (every chat about coverage, as the
-- assistant advises in 02_world_96; 45% of the other coverage tickets of customers with fixed
-- internet; 50% of storm and fire radio outages when the home's fixed access was not cut too);
-- 30 GB of courtesy mobile data on a capped mobile plan while fixed internet or its router is down
-- for over 24 hours (60% of faults, 70% of storm and fire cuts); the fixed number forwarded to the
-- mobile while a fixed phone is down for over 24 hours (50%); and for every fraud case the block
-- that stops it. The blackout and the written complaints (10-16) have no workaround: no power, and
-- a complaint is answered, not worked around.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_PROBLEM_WORKAROUND AS
SELECT column1::NUMBER(4, 0) AS WORKAROUND_K, column2::NUMBER(4, 0) AS PROBLEM_K, column3::VARCHAR AS CODE, column4::VARCHAR AS NAME,
       column5::VARCHAR AS DESCRIPTION, column6::FLOAT AS SHARE
FROM VALUES
  (1, 2, 'VOWIFI', 'Chamadas por Wi-Fi',
   'Ativar as chamadas por Wi-Fi (VoWiFi) no telemóvel: as chamadas e os SMS passam pela rede Wi-Fi de casa ou do escritório enquanto a equipa de rede analisa a cobertura', 0.45),
  (2, 1, 'DADOS_CORTESIA', 'Dados móveis de cortesia',
   '30 GB de dados móveis oferecidos no tarifário móvel do cliente, para usar o telemóvel como ponto de acesso, até à reparação do acesso fixo', 0.60),
  (3, 1, 'REENCAMINHAMENTO', 'Reencaminhamento do telefone fixo',
   'Reencaminhamento das chamadas do número fixo para o telemóvel do cliente, sem custos, até à reparação da linha', 0.50),
  (4, 4, 'DADOS_CORTESIA', 'Dados móveis de cortesia até à troca do router',
   '30 GB de dados móveis oferecidos no tarifário móvel do cliente até à reparação ou substituição do router', 0.60),
  (5, 5, 'BLOQUEIO_SIM', 'Bloqueio do cartão SIM',
   'Bloqueio imediato do cartão SIM emitido na fraude e emissão de segunda via ao titular, após confirmação da identidade na loja', 1.00),
  (6, 6, 'BARRAMENTO', 'Barramento de chamadas internacionais',
   'Barramento das chamadas para destinos internacionais de tarifação adicional nas linhas afetadas, até o cliente reconfigurar a sua central telefónica', 1.00),
  (7, 7, 'SUSPENSAO', 'Suspensão do serviço e bloqueio dos equipamentos',
   'Suspensão dos serviços contratados com a identidade usurpada e bloqueio dos telemóveis por IMEI', 1.00),
  (8, 8, 'VOWIFI', 'Chamadas por Wi-Fi durante a falha do site',
   'Ativar as chamadas por Wi-Fi no telemóvel enquanto o site de rede móvel danificado pela tempestade não é reposto', 0.50),
  (9, 8, 'DADOS_CORTESIA', 'Dados móveis de cortesia durante o corte',
   '30 GB de dados móveis oferecidos no tarifário móvel do cliente até à reposição do acesso fixo cortado pela tempestade', 0.70),
  (10, 9, 'VOWIFI', 'Chamadas por Wi-Fi durante a falha do site',
   'Ativar as chamadas por Wi-Fi no telemóvel enquanto o site de rede móvel atingido pelo incêndio não é reposto', 0.50),
  (11, 9, 'DADOS_CORTESIA', 'Dados móveis de cortesia durante o corte',
   '30 GB de dados móveis oferecidos no tarifário móvel do cliente até à reposição do acesso fixo cortado pelo incêndio', 0.70);

CREATE OR REPLACE TABLE W_WORKAROUND_APPLIED AS
WITH i AS (
  SELECT i.TICKET_N, i.LINE_N, i.DEVICE_N, t.CUST_N, t.EVENT_KEY, t.OPENED_TS, t.OPENED_TS::DATE AS D,
         l.LINE_TYPE, l.COMPONENT, d.DEVICE_TYPE, COALESCE(c.CHANNEL, 'Linha de apoio') AS CHANNEL,
         -- the known problem, as loads/assurance.py numbers the tickets' reasons
         CASE t.REASON WHEN 'Avaria técnica' THEN 1 WHEN 'Cobertura de rede' THEN 2 WHEN 'Falha de serviço (apagão)' THEN 3
                       WHEN 'Equipamento' THEN 4 WHEN 'Fraude: SIM swap' THEN 5 WHEN 'Fraude: tráfego IRSF' THEN 6
                       WHEN 'Falha de serviço (intempérie)' THEN 8 WHEN 'Falha de serviço (incêndio)' THEN 9 ELSE 7 END AS PROBLEM_K,
         COALESCE(t.RESOLVED_TS, '9999-12-31'::TIMESTAMP_NTZ) >= DATEADD(hour, 24, t.OPENED_TS) AS OVER_24H
  FROM W_TICKET_ITEM i
  JOIN W_TICKET t ON t.TICKET_N = i.TICKET_N
  JOIN W_LINE l ON l.LINE_N = i.LINE_N
  LEFT JOIN W_DEVICE d ON d.DEVICE_N = i.DEVICE_N
  LEFT JOIN W_CONTACT c ON c.CONTACT_N = t.CONTACT_N
  WHERE i.ITEM_K = 1
), hold AS (
  -- what else the customer held that day
  SELECT i.TICKET_N,
         BOOLOR_AGG(l.COMPONENT IN ('MOBILE_10GB', 'MOBILE_20GB', 'MOBILE_30GB', 'MOBILE_50GB', 'MOBILE_POOL')) AS CAPPED_MOBILE,
         BOOLOR_AGG(l.LINE_TYPE = 'MOBILE' AND l.COMPONENT <> 'M2M_1GB') AS HAS_MOBILE,
         BOOLOR_AGG(l.LINE_TYPE = 'BROADBAND') AS HAS_BB
  FROM i JOIN W_LINE l ON l.CUST_N = i.CUST_N AND l.LINE_N <> i.LINE_N AND i.D BETWEEN l.START_DATE AND COALESCE(l.END_DATE, '9999-12-31')
  GROUP BY 1
), cut AS (SELECT DISTINCT CUST_N, EVENT_KEY FROM W_FIXED_OUTAGE)
SELECT i.TICKET_N, w.WORKAROUND_K, i.CUST_N, i.LINE_N, i.PROBLEM_K
FROM i
JOIN W_PROBLEM_WORKAROUND w ON w.PROBLEM_K = i.PROBLEM_K
LEFT JOIN hold h ON h.TICKET_N = i.TICKET_N
LEFT JOIN cut ON cut.CUST_N = i.CUST_N AND cut.EVENT_KEY = i.EVENT_KEY
WHERE CASE w.CODE
        WHEN 'VOWIFI' THEN i.LINE_TYPE = 'MOBILE' AND i.COMPONENT <> 'M2M_1GB'
                           AND ((i.CHANNEL = 'Chat' AND i.PROBLEM_K = 2)
                                OR (COALESCE(h.HAS_BB, FALSE) AND cut.CUST_N IS NULL AND SYN_U(i.TICKET_N, '99h_wa') < w.SHARE))
        WHEN 'DADOS_CORTESIA' THEN i.LINE_TYPE = 'BROADBAND' AND i.OVER_24H AND COALESCE(h.CAPPED_MOBILE, FALSE)
                                   AND (i.PROBLEM_K <> 4 OR i.DEVICE_TYPE IN ('ONT_ROUTER', 'ROUTER_DSL')) AND SYN_U(i.TICKET_N, '99h_wa') < w.SHARE
        WHEN 'REENCAMINHAMENTO' THEN i.LINE_TYPE = 'FIXED_VOICE' AND i.OVER_24H AND COALESCE(h.HAS_MOBILE, FALSE)
                                     AND SYN_U(i.TICKET_N, '99h_wa') < w.SHARE
        ELSE TRUE END;

-- -----------------------------------------------------------------------------
-- Organisations: the credit bureau SnowTelco buys company reports from (Informa D&B, the Dun &
-- Bradstreet partner in Portugal; the supplier and the date it started are est.) and the
-- Instituto da Segurança Social, I.P., which assigns the NISS (Decreto-Lei 83/2012, its organic
-- law). Their NIPCs are not given: neither was verified.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_CARE_DETAIL_ORG AS
SELECT column1::NUMBER(4, 0) AS ORG_K, column2::VARCHAR AS ROLE, column3::VARCHAR AS NAME, column4::VARCHAR AS LEGAL_NAME,
       column5::VARCHAR AS ORG_TYPE, column6::DATE AS SINCE_DATE, column7::VARCHAR AS SUPPLIES
FROM VALUES
  (1, 'AGENCIA_INFORMACAO_CREDITO', 'Informa D&B', 'Informa D&B - Serviços de Gestão de Empresas, S.A.', 'Sociedade anónima',
   '2008-01-02', 'Relatórios de informação comercial e de risco de crédito de empresas, e monitorização da carteira de clientes empresariais'),
  (2, 'SEGURANCA_SOCIAL', 'Segurança Social', 'Instituto da Segurança Social, I.P.', 'Instituto público', NULL,
   'Inscrição dos trabalhadores e atribuição do número de identificação da segurança social (NISS)');

-- Credit references: SnowTelco orders a bureau report on every company (SME, corporate) at sign-up
-- and renews its rating each January through the bureau's portfolio monitoring, the dates of the
-- credit profiles (W_CREDIT). Sole traders, public bodies and residential customers are scored on
-- SnowTelco's own payment history only (est.): Banco de Portugal's credit register (Central de
-- Responsabilidades de Crédito, Decreto-Lei 204/2008) answers only the institutions that report
-- to it, and Portugal has no consumer credit bureau a telecoms operator consults. Profiles dated
-- before the bureau contract (SINCE_DATE) have no report.
CREATE OR REPLACE TABLE W_CREDIT_REFERENCE AS
SELECT r.CUST_N, r.K, r.EFFECTIVE_DATE, o.ORG_K,
       IFF(r.K = 0, 'Relatório de informação comercial (adesão)', 'Monitorização de carteira: revisão anual do rating')::VARCHAR AS REPORT_TYPE,
       'IDB-' || TO_VARCHAR(r.EFFECTIVE_DATE, 'YYYYMMDD') || '-'
       || LPAD(SYN_SLOT(ROW_NUMBER() OVER (ORDER BY r.EFFECTIVE_DATE, r.CUST_N, r.K) - 1, 10000000)::VARCHAR, 7, '0') AS REPORT_REF
FROM W_CREDIT r
JOIN W_CUSTOMER c ON c.CUST_N = r.CUST_N
JOIN W_CARE_DETAIL_ORG o ON o.ROLE = 'AGENCIA_INFORMACAO_CREDITO' AND r.EFFECTIVE_DATE >= o.SINCE_DATE
WHERE c.CUST_TYPE IN ('SME', 'CORP');

-- -----------------------------------------------------------------------------
-- NISS (número de identificação da segurança social) of SnowTelco's own employees: its care
-- agents and supervisors (not Atalaia Contact's) and its account managers. The contractors'
-- technicians and the dealers' sales agents are on their employers' payrolls. Format: 11 digits,
-- the first 1 for a natural person (2 for a legal person), the last a check digit: the first ten
-- digits weighted 29, 23, 19, 17, 13, 11, 7, 5, 3, 2, and the check digit 9 minus the sum's last
-- digit (the rule the public NISS validators apply, e.g. github.com/edyspider/validate-niss).
-- The number is assigned at the first registration with the Segurança Social, here between ages
-- 18 and 25 and never after the person joined SnowTelco (est.).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_STAFF_NISS AS
WITH s AS (
  SELECT 'CARE'::VARCHAR AS STAFF_KIND, 300000 + a.AGENT_N AS PERSON_LOCAL_N, a.BIRTH_DATE, a.HIRE_DATE AS START_DATE
  FROM W_CARE_AGENT a WHERE a.EMPLOYER = 'SNOWTELCO' AND a.HIRE_DATE <= (SELECT END_DATE FROM W_PARAM)
  UNION ALL
  SELECT 'AM', 200000 + m.AM_N, m.BIRTH_DATE, m.START_DATE FROM W_ACCOUNT_MANAGER m
), b AS (
  SELECT s.*, '1' || IFF(SYN_U(s.PERSON_LOCAL_N, '99h_niss2') < 0.5, '1', '2')
              || LPAD(SYN_SLOT(ROW_NUMBER() OVER (ORDER BY HASH(s.PERSON_LOCAL_N, '99h_niss'), s.PERSON_LOCAL_N) - 1, 100000000)::VARCHAR, 8, '0') AS BASE10
  FROM s
)
SELECT b.STAFF_KIND, b.PERSON_LOCAL_N,
       b.BASE10 || (9 - MOD(SUBSTR(b.BASE10, 1, 1)::INT * 29 + SUBSTR(b.BASE10, 2, 1)::INT * 23 + SUBSTR(b.BASE10, 3, 1)::INT * 19
                            + SUBSTR(b.BASE10, 4, 1)::INT * 17 + SUBSTR(b.BASE10, 5, 1)::INT * 13 + SUBSTR(b.BASE10, 6, 1)::INT * 11
                            + SUBSTR(b.BASE10, 7, 1)::INT * 7 + SUBSTR(b.BASE10, 8, 1)::INT * 5 + SUBSTR(b.BASE10, 9, 1)::INT * 3
                            + SUBSTR(b.BASE10, 10, 1)::INT * 2, 10))::VARCHAR AS NISS,
       LEAST(b.START_DATE, DATEADD(day, FLOOR(2555 * SYN_U(b.PERSON_LOCAL_N, '99h_nissd'))::INT, DATEADD(year, 18, b.BIRTH_DATE))) AS ISSUE_DATE
FROM b;

-- -----------------------------------------------------------------------------
-- Number portability rules. Until 8 November 2025 the Regulamento n.º 58/2005 (as amended, last
-- by Regulamento n.º 85/2019) applied; from 9 November 2025 the Regulamento n.º 38/2025 of ANACOM
-- (Diário da República, 2.ª série, n.º 6, 9 January 2025; in force 10 months after publication,
-- art. 35.º, revoking 58/2005, art. 34.º), under the LCE (Lei 16/2022) arts. 141.º and 142.º:
-- https://files.diariodarepublica.pt/2s/2025/01/006000000/0046800496.pdf (text read). The 2005
-- text was not retrieved: its one-working-day deadline is the EU rule it transposed (Directive
-- 2002/22/EC art. 30(4), as amended by 2009/136/EC), its compensation amounts are those of 2025
-- divided by the 2009-2023 price update the 2025 preamble applied (about 15%) (est.), and its
-- refusal on the holder's data is est. (the 2025 code CVP replaced that check).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_PORT_RULE AS
SELECT column1::NUMBER(4, 0) AS RULE_K, column2::VARCHAR AS CODE, column3::VARCHAR AS REGIME, column4::VARCHAR AS KIND,
       column5::VARCHAR AS NAME, column6::VARCHAR AS VALUE_TO, column7::VARCHAR AS RANGE_INTERVAL,
       column8::DATE AS VALID_FROM, column9::DATE AS VALID_TO, column10::VARCHAR AS BASIS, column11::VARCHAR AS DESCRIPTION
FROM VALUES
  (1, 'PORT-58-PRAZO', '58/2005', 'PRAZO', 'Prazo da portabilidade', '1', 'dia útil', NULL, '2025-11-09',
   'Regulamento n.º 58/2005 (Diretiva 2002/22/CE, art. 30.º, n.º 4)',
   'O número é portado e ativado no prazo de um dia útil a contar do pedido de portabilidade, ou na data pedida pelo titular'),
  (2, 'PORT-58-RECUSA-DADOS', '58/2005', 'RECUSA', 'Recusa: dados do titular não correspondem', NULL, NULL, NULL, '2025-11-09',
   'Regulamento n.º 58/2005 (est.)',
   'O prestador doador recusa o pedido quando a identificação do titular no pedido não corresponde à que tem registada para o número'),
  (3, 'PORT-58-DESISTENCIA', '58/2005', 'DESISTENCIA', 'Desistência do pedido', NULL, NULL, NULL, '2025-11-09',
   'Regulamento n.º 58/2005 (est.)',
   'O titular pode desistir do pedido junto do prestador recetor, que cancela o pedido eletrónico antes do ponto de não retorno'),
  (4, 'PORT-58-COMP-ATRASO', '58/2005', 'COMPENSACAO', 'Compensação por atraso', '2.5', 'EUR por número e por dia de atraso (est.)', NULL,
   '2025-11-09', 'Regulamento n.º 58/2005 (montantes de 2009, est.)',
   'O prestador recetor compensa o titular por cada dia de atraso na portabilidade'),
  (5, 'PORT-58-COMP-INDEVIDA', '58/2005', 'COMPENSACAO', 'Compensação por portabilidade indevida', '20',
   'EUR por número e por dia, até 5000 EUR por pedido; 100 EUR por número ao prestador doador (est.)', NULL, '2025-11-09',
   'Regulamento n.º 58/2005 (montantes de 2009, est.)',
   'Um número portado sem o pedido do titular é compensado por cada dia em que se mantém indevidamente portado'),
  (6, 'PORT-38-PRAZO', '38/2025', 'PRAZO', 'Prazo da portabilidade', '1', 'dia útil a contar da data acordada', '2025-11-09', NULL,
   'Regulamento n.º 38/2025, art. 11.º, n.º 7; LCE, art. 141.º',
   'A portabilidade e a ativação do número ocorrem na data acordada com o titular, no prazo mais curto possível e até um dia útil a contar dessa data'),
  (7, 'PORT-38-INTERVENCAO', '38/2025', 'PRAZO', 'Prazo quando há intervenção física na rede', '1',
   'dia útil após a intervenção (concluída depois das 17h: dia útil seguinte)', '2025-11-09', NULL,
   'Regulamento n.º 38/2025, art. 11.º, n.os 8 e 9',
   'Se a mudança de prestador implica uma intervenção física na rede, o número é ativado até um dia útil após essa intervenção'),
  (8, 'PORT-38-ANTECEDENCIA', '38/2025', 'PRAZO', 'Antecedência do pedido eletrónico', '24', 'horas seguidas em dias úteis antes da janela',
   '2025-11-09', NULL, 'Regulamento n.º 38/2025, art. 11.º, n.º 5',
   'O prestador recetor envia o pedido eletrónico ao doador com pelo menos 24 horas, em dias úteis, de antecedência sobre a janela de portabilidade'),
  (9, 'PORT-38-RESPOSTA', '38/2025', 'PRAZO', 'Resposta do prestador doador', '15', 'horas seguidas em dias úteis', '2025-11-09', NULL,
   'Regulamento n.º 38/2025, art. 11.º, n.º 10',
   'O prestador doador aceita a janela de portabilidade ou recusa o pedido, fundamentadamente, até 15 horas, em dias úteis, após a submissão'),
  (10, 'PORT-38-CVP', '38/2025', 'VALIDACAO', 'Código de validação da portabilidade (CVP)', '12', 'carateres: prestador, tipo, código aleatório, NIF, controlo',
   '2025-11-09', NULL, 'Regulamento n.º 38/2025, art. 11.º, n.º 2, b), e art. 12.º',
   'O prestador recetor valida a identidade do titular pelo CVP, que o doador comunica nas faturas, por SMS e na área de cliente'),
  (11, 'PORT-38-RECUSA-A', '38/2025', 'RECUSA', 'Recusa: número não portável', NULL, NULL, '2025-11-09', NULL,
   'Regulamento n.º 38/2025, art. 15.º, n.º 1, a)', 'O número não é passível de portabilidade (art. 3.º, n.º 2)'),
  (12, 'PORT-38-RECUSA-B', '38/2025', 'RECUSA', 'Recusa: alteração do número pendente', NULL, NULL, '2025-11-09', NULL,
   'Regulamento n.º 38/2025, art. 15.º, n.º 1, b)', 'Está pendente um pedido de alteração do número'),
  (13, 'PORT-38-RECUSA-C', '38/2025', 'RECUSA', 'Recusa: segurança e defesa nacionais', NULL, NULL, '2025-11-09', NULL,
   'Regulamento n.º 38/2025, art. 15.º, n.º 1, c)', 'Salvaguarda da segurança e defesa nacionais'),
  (14, 'PORT-38-RECUSA-D', '38/2025', 'RECUSA', 'Recusa: CVP não corresponde', NULL, NULL, '2025-11-09', NULL,
   'Regulamento n.º 38/2025, art. 15.º, n.º 1, d)', 'O CVP do pedido não corresponde ao que o prestador doador comunicou ao titular'),
  (15, 'PORT-38-RECUSA-E', '38/2025', 'RECUSA', 'Recusa: condições de MSN ou DDI não respeitadas', NULL, NULL, '2025-11-09', NULL,
   'Regulamento n.º 38/2025, art. 15.º, n.º 1, e), e art. 13.º',
   'O pedido de portabilidade de números de um MSN ou de uma gama DDI não respeita as condições do art. 13.º'),
  (16, 'PORT-38-SEM-RECUSA', '38/2025', 'PRINCIPIO', 'Dívidas e suspensão não impedem a portabilidade', NULL, NULL, '2025-11-09', NULL,
   'Regulamento n.º 38/2025, art. 15.º, n.os 4 e 5',
   'O incumprimento de obrigações contratuais do titular não faz perder o direito à portabilidade, nem pode ser recusado o pedido de um número com contrato suspenso'),
  (17, 'PORT-38-DESISTENCIA', '38/2025', 'DESISTENCIA', 'Desistência do pedido', '12', 'horas seguidas em dias úteis para o prestador recetor cancelar',
   '2025-11-09', NULL, 'Regulamento n.º 38/2025, art. 16.º, n.º 2, a)',
   'Apresentada a desistência ao prestador recetor, este cancela o pedido eletrónico até 12 horas, em dias úteis, depois dela'),
  (18, 'PORT-38-COMP-ATRASO', '38/2025', 'COMPENSACAO', 'Compensação por atraso', '3', 'EUR por número e por dia completo de atraso',
   '2025-11-09', NULL, 'Regulamento n.º 38/2025, art. 29.º, n.º 2, a), e n.º 7',
   'O prestador recetor paga ao titular 3 euros por número e por dia completo de atraso, por crédito na fatura seguinte'),
  (19, 'PORT-38-COMP-INTERRUPCAO', '38/2025', 'COMPENSACAO', 'Compensação por interrupção do serviço', '23',
   'EUR por número e por dia, até 5750 EUR por pedido', '2025-11-09', NULL, 'Regulamento n.º 38/2025, art. 29.º, n.º 2, b)',
   'O prestador recetor paga ao titular 23 euros por número e por dia de interrupção do serviço'),
  (20, 'PORT-38-COMP-INDEVIDA', '38/2025', 'COMPENSACAO', 'Compensação por portabilidade indevida', '23',
   'EUR por número e por dia, até 5750 EUR por pedido; 115 EUR por número ao prestador doador', '2025-11-09', NULL,
   'Regulamento n.º 38/2025, arts. 17.º e 29.º, n.º 1, c) e d)',
   'Um número portado sem o pedido do titular: 23 euros por dia ao titular e 115 euros por número ao doador, pagos pelo prestador recetor'),
  (21, 'PORT-38-COMP-AGENDAMENTO', '38/2025', 'COMPENSACAO', 'Compensação por intervenção agendada não cumprida', '10', 'EUR',
   '2025-11-09', NULL, 'Regulamento n.º 38/2025, art. 29.º, n.º 3',
   'Se a intervenção nas instalações do titular não for cumprida e tiver de ser remarcada, por motivo que não lhe seja imputável'),
  (22, 'PORT-38-QUARENTENA', '38/2025', 'PRINCIPIO', 'Portabilidade após a cessação do contrato', '3', 'meses (tempo de quarentena)',
   '2025-11-09', NULL, 'Regulamento n.º 38/2025, arts. 2.º, ff), e 19.º, n.º 1',
   'Cessado o contrato, o titular mantém o direito de portar o número durante o tempo de quarentena, salvo se renunciar'),
  (23, 'PORT-38-PRE-PAGO', '38/2025', 'PRINCIPIO', 'Reembolso do saldo pré-pago', '1', 'EUR de encargo máximo; reembolso até 10 dias úteis',
   '2025-11-09', NULL, 'Regulamento n.º 38/2025, arts. 6.º, n.º 2, e 24.º',
   'O prestador doador reembolsa, a pedido, o crédito pré-pago remanescente do número portado'),
  (24, 'PORT-38-GRATUITA', '38/2025', 'PRINCIPIO', 'Sem encargos diretos para o titular', '0', 'EUR', '2025-11-09', NULL,
   'Regulamento n.º 38/2025, art. 5.º, n.º 9',
   'As empresas não cobram ao titular encargos diretos pela portabilidade do número');

-- -----------------------------------------------------------------------------
-- Portability requests that did not go through, each followed by the request that ported the
-- number (W_PORT): only those can be told from the data, since a number never ported would
-- belong to no line. 5 to 14 days before it (est.), the first request was withdrawn by the
-- customer (0.8%, est.) or refused by the donor: under Regulamento 58/2005 because the holder's
-- data did not match (2.5%, est.), under 38/2025 because the CVP did not match (1.5%), a number
-- change was pending (0.1%) or a business fixed line's MSN/DDI conditions were not met (1% of
-- those) (est.). Requests before the data begins, or before the other operator launched (DIGI,
-- 4 November 2024), are not recorded. The completed request's day is the one loads/products.py
-- gives it (1 to 3 days before the port, by HASH(LINE_N, 'portreq')); a late port's request is
-- earlier, as 02_world_99i dates it (W_PORT_DELAY).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_PORT_ATTEMPT AS
WITH p AS (
  SELECT p.DIRECTION, p.LINE_N, p.CUST_N, p.PHONE_NUMBER, p.PORT_DATE, p.OTHER_OPERATOR, p.LINE_TYPE, l.LINE_SEQ,
         IFF(p.DIRECTION = 'IN', 1, 2) AS DIR_K, c.IS_BUSINESS,
         DATEADD(day, -1 - MOD(ABS(HASH(p.LINE_N, 'portreq')), 3), p.PORT_DATE) AS REQ_DATE
  FROM W_PORT p JOIN W_LINE l ON l.LINE_N = p.LINE_N JOIN W_CUSTOMER c ON c.CUST_N = p.CUST_N
), a AS (
  SELECT p.*, SYN_U(p.LINE_SEQ * 10 + p.DIR_K, '99h_att') AS U,
         DATEADD(day, -5 - FLOOR(10 * SYN_U(p.LINE_SEQ * 10 + p.DIR_K, '99h_attd'))::INT, p.REQ_DATE) AS ATT_DATE
  FROM p
), k AS (
  SELECT a.*, a.ATT_DATE >= '2025-11-09' AS NEW_REGIME,
         CASE WHEN a.U < 0.008 THEN 'DESISTENCIA'
              WHEN a.ATT_DATE < '2025-11-09' AND a.U < 0.033 THEN 'RECUSA_DADOS'
              WHEN a.ATT_DATE >= '2025-11-09' AND a.U < 0.023 THEN 'RECUSA_CVP'
              WHEN a.ATT_DATE >= '2025-11-09' AND a.U < 0.024 THEN 'RECUSA_ALTERACAO'
              WHEN a.ATT_DATE >= '2025-11-09' AND a.LINE_TYPE = 'FIXED_VOICE' AND a.IS_BUSINESS AND a.U < 0.034 THEN 'RECUSA_MSN_DDI' END AS OUTCOME
  FROM a
), t AS (
  SELECT k.*,
         DATEADD(minute, 540 + FLOOR(720 * SYN_U(k.LINE_SEQ * 10 + k.DIR_K, '99h_atts'))::INT, k.ATT_DATE::TIMESTAMP_NTZ) AS SUBMIT_TS,
         cal.IS_OFFICE_DAY, cal.NEXT_OFFICE_DAY
  FROM k JOIN W_CAL cal ON cal.D = k.ATT_DATE
  LEFT JOIN REF_COMPETITOR rc ON rc.OPERATOR = k.OTHER_OPERATOR
  WHERE k.OUTCOME IS NOT NULL AND k.ATT_DATE >= (SELECT START_DATE FROM W_PARAM)
    AND k.ATT_DATE >= COALESCE(rc.COMMERCIAL_LAUNCH_DATE, '1990-01-01')
), r AS (
  SELECT t.*,
         -- the donor answers within its working hours (est.: 30 min to 6 h; next office day if submitted on a day off)
         DATEADD(minute, 30 + FLOOR(330 * SYN_U(t.LINE_SEQ * 10 + t.DIR_K, '99h_attr'))::INT,
                 IFF(t.IS_OFFICE_DAY, DATEADD(minute, 60, t.SUBMIT_TS), DATEADD(hour, 9, t.NEXT_OFFICE_DAY::TIMESTAMP_NTZ))) AS ANSWER_TS
  FROM t
)
SELECT r.LINE_N, r.LINE_SEQ, r.DIR_K, r.DIRECTION, r.CUST_N, r.PHONE_NUMBER, r.OTHER_OPERATOR, r.LINE_TYPE, r.PORT_DATE, r.REQ_DATE,
       r.OUTCOME, IFF(r.NEW_REGIME, '38/2025', '58/2005')::VARCHAR AS REGIME, r.SUBMIT_TS,
       -- the recipient validates and sends the electronic request (port-ins: SnowTelco)
       DATEADD(minute, 5 + FLOOR(55 * SYN_U(r.LINE_SEQ * 10 + r.DIR_K, '99h_attv'))::INT, r.SUBMIT_TS) AS VALIDATED_TS,
       r.ANSWER_TS,
       -- a withdrawal comes 1 to 36 h after the window was accepted, and the recipient cancels at once (est.),
       -- always before the day of the request that went through: a day off before the answer can bring that
       -- day within 36 h (a Saturday attempt answered on the Tuesday after a Monday holiday)
       IFF(r.OUTCOME = 'DESISTENCIA',
           DATEADD(minute, 60 + FLOOR(LEAST(2100, GREATEST(0, DATEDIFF(minute, r.ANSWER_TS, r.REQ_DATE::TIMESTAMP_NTZ) - 61))
                                      * SYN_U(r.LINE_SEQ * 10 + r.DIR_K, '99h_attc'))::INT, r.ANSWER_TS),
           NULL) AS CANCELLED_TS
FROM r;

-- Every request's steps, completed or not: submitted (the customer's request at the recipient, or
-- the electronic request a recipient sent SnowTelco), validated (identity and, from 9 November
-- 2025, the CVP), scheduled (the donor accepted the window), then completed on the port date
-- (W_PORT), refused or cancelled. A completed request is submitted on its day between 09:00 and
-- 21:00, validated 5-90 min later and accepted 30 min to 6 h later, before the port date (est.).
-- Here every port falls on the day the customer agreed (0 to 3 working days after the request);
-- 02_world_99i makes some late, replaces their steps (W_PORT_DELAY_STEP) and works out the
-- compensation owed. ACTOR is SnowTelco or the other operator.
CREATE OR REPLACE TABLE W_PORT_STEP AS
WITH p AS (
  SELECT p.DIRECTION, p.LINE_N, l.LINE_SEQ, IFF(p.DIRECTION = 'IN', 1, 2) AS DIR_K, p.OTHER_OPERATOR, p.PORT_DATE,
         DATEADD(day, -1 - MOD(ABS(HASH(p.LINE_N, 'portreq')), 3), p.PORT_DATE) AS REQ_DATE
  FROM W_PORT p JOIN W_LINE l ON l.LINE_N = p.LINE_N
), c AS (
  SELECT p.*, DATEADD(minute, 540 + FLOOR(720 * SYN_U(p.LINE_SEQ * 10 + p.DIR_K, '99h_reqs'))::INT, p.REQ_DATE::TIMESTAMP_NTZ) AS S1
  FROM p
), c2 AS (
  SELECT c.*, DATEADD(minute, 5 + FLOOR(85 * SYN_U(c.LINE_SEQ * 10 + c.DIR_K, '99h_reqv'))::INT, c.S1) AS S2
  FROM c
), c3 AS (
  SELECT c2.*, LEAST(DATEADD(minute, 30 + FLOOR(330 * SYN_U(c2.LINE_SEQ * 10 + c2.DIR_K, '99h_reqa'))::INT, c2.S2),
                     DATEADD(minute, -30, c2.PORT_DATE::TIMESTAMP_NTZ)) AS S3
  FROM c2
)
SELECT LINE_N, LINE_SEQ, DIR_K, 0::NUMBER(2, 0) AS ATTEMPT, 1::NUMBER(2, 0) AS STEP_K, 'Submetido'::VARCHAR AS STATUS, S1 AS STEP_TS,
       IFF(DIRECTION = 'IN', 'SNOWTELCO', OTHER_OPERATOR)::VARCHAR AS ACTOR, NULL::VARCHAR AS RULE_CODE FROM c3
UNION ALL SELECT LINE_N, LINE_SEQ, DIR_K, 0, 2, 'Validado', S2, 'SNOWTELCO', NULL FROM c3
UNION ALL SELECT LINE_N, LINE_SEQ, DIR_K, 0, 3, 'Agendado', GREATEST(S2, S3), IFF(DIRECTION = 'IN', OTHER_OPERATOR, 'SNOWTELCO'), NULL FROM c3
UNION ALL SELECT LINE_N, LINE_SEQ, DIR_K, 0, 4, 'Concluído', PORT_DATE::TIMESTAMP_NTZ, IFF(DIRECTION = 'IN', 'SNOWTELCO', OTHER_OPERATOR), NULL FROM c3
UNION ALL
-- the attempts: submitted, validated (by SnowTelco as recipient of a port-in, or as donor of a
-- port-out it accepted), then refused or, after the window was accepted, cancelled
SELECT LINE_N, LINE_SEQ, DIR_K, 1, 1, 'Submetido', SUBMIT_TS, IFF(DIRECTION = 'IN', 'SNOWTELCO', OTHER_OPERATOR), NULL FROM W_PORT_ATTEMPT
UNION ALL SELECT LINE_N, LINE_SEQ, DIR_K, 1, 2, 'Validado', VALIDATED_TS, 'SNOWTELCO', NULL
FROM W_PORT_ATTEMPT WHERE DIRECTION = 'IN' OR OUTCOME = 'DESISTENCIA'
UNION ALL
SELECT LINE_N, LINE_SEQ, DIR_K, 1, 3, IFF(OUTCOME = 'DESISTENCIA', 'Agendado', 'Recusado'), ANSWER_TS,
       IFF(DIRECTION = 'IN', OTHER_OPERATOR, 'SNOWTELCO'),
       CASE OUTCOME WHEN 'RECUSA_DADOS' THEN 'PORT-58-RECUSA-DADOS' WHEN 'RECUSA_CVP' THEN 'PORT-38-RECUSA-D'
                    WHEN 'RECUSA_ALTERACAO' THEN 'PORT-38-RECUSA-B' WHEN 'RECUSA_MSN_DDI' THEN 'PORT-38-RECUSA-E' END
FROM W_PORT_ATTEMPT
UNION ALL
SELECT LINE_N, LINE_SEQ, DIR_K, 1, 4, 'Cancelado', CANCELLED_TS, IFF(DIRECTION = 'IN', 'SNOWTELCO', OTHER_OPERATOR),
       IFF(REGIME = '38/2025', 'PORT-38-DESISTENCIA', 'PORT-58-DESISTENCIA')
FROM W_PORT_ATTEMPT WHERE OUTCOME = 'DESISTENCIA';

-- -----------------------------------------------------------------------------
-- Named users of mobile lines, as the company's fleet administrator (or the holder of a family
-- plan) records them for itemised bills (est. shares named: corporate and public 90%, SME 55%,
-- sole traders 20%, residential additional cards 30%). A business line passes to another employee
-- when its user leaves (est.: 12% a year, up to three users per line); only users the data's
-- period sees are kept. Corporate and public lines carry their cost centre (the billing account,
-- 02_world_30); their IoT cards are used by that cost centre, not by a person. An additional card
-- is used by a family member who shares the holder's father's surname (est.: 60% a child, 40%
-- a partner). Names come from the same lists as everyone else's (W_PICK).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_LINE_USER AS
WITH par AS (SELECT START_DATE AS D0, END_DATE AS D1 FROM W_PARAM),
l AS (
  SELECT l.LINE_N, l.LINE_SEQ, l.CUST_N, l.START_DATE, l.END_DATE, l.COMPONENT, l.IS_ADDON, c.CUST_TYPE, c.BIRTH_DATE AS HOLDER_BIRTH,
         a.ORG_N AS CC_ORG_N, COALESCE(l.END_DATE, DATEADD(day, 1, par.D1)) AS LINE_TO
  FROM W_LINE l
  JOIN W_CUSTOMER c ON c.CUST_N = l.CUST_N
  CROSS JOIN par
  LEFT JOIN W_SUB_ACCOUNT sa ON sa.SUB_N = l.SUB_N
  LEFT JOIN W_ACCOUNT a ON a.ACCOUNT_N = sa.ACCOUNT_N
  WHERE l.LINE_TYPE = 'MOBILE' AND (c.IS_BUSINESS OR l.IS_ADDON) AND COALESCE(l.END_DATE, '9999-12-31') > par.D0
), named AS (
  SELECT l.*,
         CASE WHEN l.COMPONENT = 'M2M_1GB' THEN 'CENTRO_CUSTO' WHEN l.IS_ADDON AND NOT l.CUST_TYPE IN ('SOHO', 'SME', 'CORP', 'PUB') THEN 'FAMILIAR'
              ELSE 'COLABORADOR' END AS KIND
  FROM l
  WHERE IFF(l.COMPONENT = 'M2M_1GB', l.CUST_TYPE IN ('CORP', 'PUB') AND l.CC_ORG_N IS NOT NULL,
            SYN_U(l.LINE_N, '99h_named') < CASE l.CUST_TYPE WHEN 'CORP' THEN 0.90 WHEN 'PUB' THEN 0.90 WHEN 'SME' THEN 0.55
                                                            WHEN 'SOHO' THEN 0.20 ELSE 0.30 END)
), ten AS (
  -- successive employees on a business line: tenures of -ln(U)/0.12 years (est.)
  SELECT n.*, k.INDEX + 1 AS TENURE_K,
         DATEADD(day, FLOOR(365.25 * (IFF(k.INDEX >= 1, -LN(SYN_U2(n.LINE_N, 1, '99h_ten')) / 0.12, 0)
                                    + IFF(k.INDEX >= 2, -LN(SYN_U2(n.LINE_N, 2, '99h_ten')) / 0.12, 0)))::INT, n.START_DATE) AS FROM_D,
         DATEADD(day, FLOOR(365.25 * (-LN(SYN_U2(n.LINE_N, 1, '99h_ten')) / 0.12
                                    + IFF(k.INDEX >= 1, -LN(SYN_U2(n.LINE_N, 2, '99h_ten')) / 0.12, 0)
                                    + IFF(k.INDEX >= 2, -LN(SYN_U2(n.LINE_N, 3, '99h_ten')) / 0.12, 0)))::INT, n.START_DATE) AS TO_D0
  FROM named n, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, IFF(n.KIND = 'COLABORADOR', 3, 1)))) k
), u AS (
  SELECT ten.*, IFF(ten.KIND <> 'COLABORADOR' OR ten.TENURE_K = 3, ten.LINE_TO, LEAST(ten.TO_D0, ten.LINE_TO)) AS TO_D
  FROM ten CROSS JOIN par
  WHERE ten.FROM_D < ten.LINE_TO
    AND IFF(ten.KIND <> 'COLABORADOR' OR ten.TENURE_K = 3, ten.LINE_TO, LEAST(ten.TO_D0, ten.LINE_TO)) > par.D0
), p AS (
  SELECT u.*, IFF(u.KIND = 'CENTRO_CUSTO', 100000000000 + u.CC_ORG_N, u.LINE_SEQ * 10 + u.TENURE_K) AS USER_N,
         IFF(SYN_U2(u.LINE_N, u.TENURE_K, '99h_ug') < 0.5, 'F', 'M') AS GENDER,
         -- birth year: employees 1958-2003, a child 25-40 years after the holder, a partner within 5 years (est.)
         CASE WHEN u.KIND = 'FAMILIAR' AND SYN_U(u.LINE_N, '99h_child') < 0.6
                THEN LEAST(2010, YEAR(COALESCE(u.HOLDER_BIRTH, '1975-01-01')) + 25 + FLOOR(16 * SYN_U(u.LINE_N, '99h_age'))::INT)
              WHEN u.KIND = 'FAMILIAR' THEN YEAR(COALESCE(u.HOLDER_BIRTH, '1975-01-01')) - 5 + FLOOR(11 * SYN_U(u.LINE_N, '99h_age'))::INT
              ELSE 1958 + FLOOR(46 * SYN_U2(u.LINE_N, u.TENURE_K, '99h_age'))::INT END AS BIRTH_YEAR
  FROM u
), d AS (SELECT MIN(BIRTH_DECADE) AS LO, MAX(BIRTH_DECADE) AS HI FROM REF_FIRST_NAME)
SELECT p.USER_N, p.LINE_N, p.LINE_SEQ, p.CUST_N, p.KIND, p.TENURE_K, p.FROM_D AS VALID_FROM, IFF(p.TO_D < p.LINE_TO, p.TO_D, p.END_DATE) AS VALID_TO,
       p.CC_ORG_N, IFF(p.KIND = 'CENTRO_CUSTO', NULL, p.GENDER) AS GENDER,
       IFF(p.KIND = 'CENTRO_CUSTO', NULL, g1.ITEM) AS GIVEN1,
       IFF(p.KIND = 'CENTRO_CUSTO', NULL, s1.ITEM) AS FAMILY_MOTHER,
       IFF(p.KIND = 'CENTRO_CUSTO', NULL, IFF(p.KIND = 'FAMILIAR', COALESCE(hn.FAMILY_FATHER, s2.ITEM), s2.ITEM)) AS FAMILY_FATHER
FROM p
CROSS JOIN d
LEFT JOIN W_PERSON_NAME hn ON hn.PERSON_N = p.CUST_N AND p.KIND = 'FAMILIAR'
LEFT JOIN W_PICK g1 ON g1.LIST = 'FN_' || p.GENDER || '_' || LEAST(d.HI, GREATEST(d.LO, FLOOR(p.BIRTH_YEAR / 10) * 10))
     AND g1.B = SYN_B(p.USER_N, '99h_given')
LEFT JOIN W_PICK s1 ON s1.LIST = 'SURNAME' AND s1.B = SYN_B(p.USER_N, '99h_mother')
LEFT JOIN W_PICK s2 ON s2.LIST = 'SURNAME' AND s2.B = SYN_B(p.USER_N, '99h_father');

-- -----------------------------------------------------------------------------
-- Check (fails closed): every ticket has an item on its own customer's line, in force that day
-- unless none was, a repair visit's ticket on the visit's broadband line; survey scores in range
-- and answered after the contact; NISS valid and unique; port steps in order and attempts before
-- their port; named users' tenures inside their line and not overlapping. Holds at any scale.
-- -----------------------------------------------------------------------------
WITH ti AS (
  SELECT COUNT(DISTINCT i.TICKET_N) AS TICKETS, COUNT(*) AS ITEMS,
         COUNT_IF(l.CUST_N <> i.CUST_N) AS OTHER_CUSTOMER,
         COUNT_IF(i.RULE IN ('PESO', 'CHAT', 'REPARACAO', 'MOVEL', 'WIFI')
                  AND NOT t.OPENED_TS::DATE BETWEEN l.START_DATE AND COALESCE(l.END_DATE, '9999-12-31')) AS NOT_IN_FORCE,
         COUNT_IF(i.RULE = 'SEM_LINHA_ATIVA') AS FALLBACK,
         COUNT_IF(i.DEVICE_N IS NOT NULL AND d.LINE_N IS DISTINCT FROM i.LINE_N) AS DEVICE_ELSEWHERE
  FROM W_TICKET_ITEM i JOIN W_TICKET t ON t.TICKET_N = i.TICKET_N JOIN W_LINE l ON l.LINE_N = i.LINE_N
  LEFT JOIN W_DEVICE d ON d.DEVICE_N = i.DEVICE_N
), rv AS (
  -- repair visits of fault and equipment tickets were booked for the first broadband line in force (02_world_85)
  SELECT COUNT(*) AS VISITS, COUNT_IF(i.LINE_N <> fb.FIRST_BB) AS OFF_LINE
  FROM (SELECT t.TICKET_N, MIN(l.LINE_N) AS FIRST_BB
        FROM (SELECT DISTINCT TICKET_N FROM W_WORK_ORDER WHERE WORK_TYPE = 'REPARACAO' AND TICKET_N IS NOT NULL) w
        JOIN W_TICKET t ON t.TICKET_N = w.TICKET_N AND t.REASON IN ('Avaria técnica', 'Equipamento')
        JOIN W_LINE l ON l.CUST_N = t.CUST_N AND l.LINE_TYPE = 'BROADBAND'
             AND t.OPENED_TS::DATE BETWEEN l.START_DATE AND COALESCE(l.END_DATE, '9999-12-31')
        GROUP BY 1) fb
  JOIN W_TICKET_ITEM i ON i.TICKET_N = fb.TICKET_N
), sv AS (
  SELECT COUNT(*) AS ANSWERS, COUNT_IF(s.ANSWER_TS < s.SENT_TS OR s.SENT_TS < h.START_TS) AS BEFORE_CONTACT,
         COUNT_IF(NOT COALESCE(s.CSAT BETWEEN 1 AND 5 OR s.NPS BETWEEN 0 AND 10, FALSE)) AS OUT_OF_RANGE,
         ROUND(AVG(IFF(s.RESOLVED_FIRST_CONTACT, s.CSAT, NULL)), 2) AS CSAT_RESOLVED, ROUND(AVG(IFF(NOT s.RESOLVED_FIRST_CONTACT AND s.CHANNEL = 'Chat'
           AND s.OUTCOME = 'ASSISTENTE', s.CSAT, NULL)), 2) AS CSAT_UNRESOLVED
  FROM W_SURVEY_RESPONSE s JOIN W_CONTACT_HANDLING h ON h.CONTACT_N = s.CONTACT_N
), ni AS (
  SELECT COUNT(*) AS N, COUNT(*) - COUNT(DISTINCT NISS) AS DUPLICATES,
         COUNT_IF(NOT RLIKE(NISS, '1[0-9]{10}') OR RIGHT(NISS, 1)::INT <> 9 - MOD(SUBSTR(NISS, 1, 1)::INT * 29 + SUBSTR(NISS, 2, 1)::INT * 23
                  + SUBSTR(NISS, 3, 1)::INT * 19 + SUBSTR(NISS, 4, 1)::INT * 17 + SUBSTR(NISS, 5, 1)::INT * 13 + SUBSTR(NISS, 6, 1)::INT * 11
                  + SUBSTR(NISS, 7, 1)::INT * 7 + SUBSTR(NISS, 8, 1)::INT * 5 + SUBSTR(NISS, 9, 1)::INT * 3 + SUBSTR(NISS, 10, 1)::INT * 2, 10)) AS INVALID
  FROM W_STAFF_NISS
), ps AS (
  SELECT COUNT(*) AS STEPS, COUNT_IF(ATTEMPT = 1 AND STEP_K = 1) AS ATTEMPTS,
         COUNT_IF(STEP_TS < PREV_TS) AS OUT_OF_ORDER
  FROM (SELECT s.*, LAG(s.STEP_TS) OVER (PARTITION BY s.LINE_N, s.DIR_K, s.ATTEMPT ORDER BY s.STEP_K) AS PREV_TS FROM W_PORT_STEP s)
), pa AS (
  SELECT COUNT_IF(COALESCE(a.CANCELLED_TS, a.ANSWER_TS) >= a.REQ_DATE::TIMESTAMP_NTZ) AS AFTER_PORT_REQUEST,
         COUNT_IF(a.SUBMIT_TS < rc.COMMERCIAL_LAUNCH_DATE) AS BEFORE_LAUNCH
  FROM W_PORT_ATTEMPT a LEFT JOIN REF_COMPETITOR rc ON rc.OPERATOR = a.OTHER_OPERATOR
), lu AS (
  SELECT COUNT(DISTINCT USER_N) AS USERS, COUNT(*) AS LINKS,
         COUNT_IF(VALID_FROM < l.START_DATE OR COALESCE(u.VALID_TO, '9999-12-31') > COALESCE(l.END_DATE, '9999-12-31')) AS OUTSIDE_LINE,
         COUNT_IF(KIND <> 'CENTRO_CUSTO' AND GIVEN1 IS NULL) AS UNNAMED
  FROM W_LINE_USER u JOIN W_LINE l ON l.LINE_N = u.LINE_N
), lo AS (
  SELECT COUNT(*) AS OVERLAPS FROM W_LINE_USER a JOIN W_LINE_USER b ON b.LINE_N = a.LINE_N AND b.TENURE_K = a.TENURE_K + 1
  WHERE b.VALID_FROM < a.VALID_TO
)
SELECT CASE
         WHEN ti.TICKETS <> (SELECT COUNT(*) FROM W_TICKET) THEN 'CHECK FAILED (care detail): ' || ((SELECT COUNT(*) FROM W_TICKET) - ti.TICKETS) || ' tickets without an item'
         WHEN ti.OTHER_CUSTOMER + ti.NOT_IN_FORCE + ti.DEVICE_ELSEWHERE > 0 THEN 'CHECK FAILED (care detail): ticket items on another customer''s line '
              || ti.OTHER_CUSTOMER || ', not in force ' || ti.NOT_IN_FORCE || ', device on another line ' || ti.DEVICE_ELSEWHERE
         WHEN rv.OFF_LINE > 0 THEN 'CHECK FAILED (care detail): ' || rv.OFF_LINE || ' repair tickets whose item is not the visit''s broadband line'
         WHEN sv.BEFORE_CONTACT + sv.OUT_OF_RANGE > 0 THEN 'CHECK FAILED (care detail): survey answers before the contact ' || sv.BEFORE_CONTACT
              || ', scores out of range ' || sv.OUT_OF_RANGE
         WHEN NOT COALESCE(sv.CSAT_RESOLVED > sv.CSAT_UNRESOLVED, TRUE) THEN 'CHECK FAILED (care detail): resolved contacts do not score above unresolved ones'
         WHEN ni.DUPLICATES + ni.INVALID > 0 THEN 'CHECK FAILED (care detail): NISS duplicated ' || ni.DUPLICATES || ', invalid ' || ni.INVALID
         WHEN ps.OUT_OF_ORDER > 0 OR pa.AFTER_PORT_REQUEST + pa.BEFORE_LAUNCH > 0 THEN 'CHECK FAILED (care detail): port steps out of order ' || ps.OUT_OF_ORDER
              || ', attempts ending after the port request ' || pa.AFTER_PORT_REQUEST || ', before the other operator launched ' || pa.BEFORE_LAUNCH
         WHEN lu.OUTSIDE_LINE + lu.UNNAMED + lo.OVERLAPS > 0 THEN 'CHECK FAILED (care detail): line users outside their line ' || lu.OUTSIDE_LINE
              || ', unnamed ' || lu.UNNAMED || ', overlapping ' || lo.OVERLAPS
         ELSE 'care detail OK: ' || ti.TICKETS || ' tickets, ' || ti.ITEMS || ' items (' || ti.FALLBACK || ' on a line not in force), '
              || rv.VISITS || ' repair tickets on their visit''s line; ' || sv.ANSWERS || ' survey answers (CSAT ' || COALESCE(sv.CSAT_RESOLVED::VARCHAR, 'n/a')
              || ' resolved, ' || COALESCE(sv.CSAT_UNRESOLVED::VARCHAR, 'n/a') || ' not); ' || (SELECT COUNT(*) FROM W_WORKAROUND_APPLIED)
              || ' workarounds; ' || (SELECT COUNT(*) FROM W_CREDIT_REFERENCE) || ' credit reports; ' || ni.N || ' NISS; '
              || ps.ATTEMPTS || ' refused or withdrawn port requests, ' || ps.STEPS || ' port steps; ' || lu.USERS || ' line users on ' || lu.LINKS || ' links'
       END
FROM ti, rv, sv, ni, ps, pa, lu, lo;
