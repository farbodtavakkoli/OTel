-- =============================================================================
-- SnowTelco world model, part 8: care contacts, tickets, porting, campaigns,
-- fraud incidents and credit profiles.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Porting. Port-out on churn ("Mudança de operador" / price / quality): from its launch on
-- 4 Nov 2024 DIGI takes 9-36% of residential leavers, more the more price-sensitive they
-- are (about a quarter overall); otherwise market share. ANACOM publishes no ports by
-- operator, so this is an estimate calibrated to DIGI's own figures: it took about
-- 120-210k ports from other operators in 2025 and 110-170k in 1T-3T2026 (mobile net adds
-- plus churn, less the NOWO base migrated by number port),
-- so an operator with SnowTelco's ~30% of SIMs loses about 36-63k and 33-51k to it.
-- Business customers (sole traders included) move all their lines to one operator, and
-- only MEO, NOS or Vodafone serve businesses (DIGI's offer does not cover them): weights
-- are their non-residential fixed-voice shares, 54.1 / 25.7 / 16.6 (ANACOM 4T2025).
-- Fixed numbers port too (geographic numbers keep their area code). About 1.9M of the
-- 5.4M fixed-voice accesses carry a ported number and ANACOM counts 23-35 thousand
-- geographic ports a quarter (2024 - 2T2025), so an operator with SnowTelco's ~25% of
-- fixed voice takes part in about 12-16 thousand: 35% of residential leavers and 80% of
-- businesses keep their fixed number (est.); residential recipients by fixed direct-access
-- share (MEO 42.0, NOS 34.4, Vodafone 21.1, DIGI/NOWO 1.9 of 99.4, ANACOM 4T2025; NOWO
-- before DIGI's launch). New customers' port-ins come with their numbers (W_NUMBER).
-- M2M SIMs never port (machine numbers). Mobile and fixed ports differ by LINE_TYPE.
CREATE OR REPLACE TABLE W_PORT AS
SELECT 'OUT'::VARCHAR AS DIRECTION, n.NUM_LINE_N AS LINE_N, l.CUST_N, n.PHONE_NUMBER, cl.CHURN_DATE AS PORT_DATE,
       CASE WHEN c.IS_BUSINESS THEN CASE WHEN SYN_U(c.CUST_N, 'rcptorg') < 54.1 / 96.4 THEN 'MEO'
                                         WHEN SYN_U(c.CUST_N, 'rcptorg') < 79.8 / 96.4 THEN 'NOS' ELSE 'Vodafone' END
            WHEN l.LINE_TYPE = 'FIXED_VOICE' THEN CASE WHEN SYN_U(l.LINE_N, 'rcptfix') < 42.0 / 99.4 THEN 'MEO'
                                                       WHEN SYN_U(l.LINE_N, 'rcptfix') < 76.4 / 99.4 THEN 'NOS'
                                                       WHEN SYN_U(l.LINE_N, 'rcptfix') < 97.5 / 99.4 THEN 'Vodafone'
                                                       WHEN cl.CHURN_DATE < '2024-11-04' THEN 'NOWO' ELSE 'DIGI' END
            WHEN cl.CHURN_DATE >= '2024-11-04' AND SYN_U(l.LINE_N, 'digi') < 0.09 + 0.27 * c.PRICE_SENSITIVITY THEN 'DIGI'
            WHEN SYN_U(l.LINE_N, 'rcpt') < 0.38 THEN 'MEO' WHEN SYN_U(l.LINE_N, 'rcpt') < 0.71 THEN 'NOS'
            WHEN SYN_U(l.LINE_N, 'rcpt') < 0.98 THEN 'Vodafone' ELSE 'Lycamobile' END::VARCHAR AS OTHER_OPERATOR,
       l.LINE_TYPE
FROM W_CUST_LIFE cl
JOIN W_CUSTOMER c ON c.CUST_N = cl.CUST_N
JOIN W_LINE l ON l.CUST_N = cl.CUST_N AND l.LINE_TYPE IN ('MOBILE', 'FIXED_VOICE') AND l.COMPONENT <> 'M2M_1GB' AND l.END_DATE = cl.CHURN_DATE
JOIN W_LINE_NUMBER n ON n.LINE_N = l.LINE_N
WHERE cl.CHURN_REASON IN ('Mudança de operador', 'Aumento de preço', 'Qualidade de serviço')
  AND SYN_U(l.LINE_N, 'keepnum') < CASE WHEN l.LINE_TYPE = 'MOBILE' THEN 0.92 WHEN c.IS_BUSINESS THEN 0.80 ELSE 0.35 END
UNION ALL
SELECT 'IN', n.NUM_LINE_N, l.CUST_N, n.PHONE_NUMBER, l.START_DATE, n.DONOR_OPERATOR, n.LINE_TYPE
FROM W_NUMBER n JOIN W_LINE l ON l.LINE_N = n.NUM_LINE_N
WHERE n.IS_PORTED_IN AND l.START_DATE >= (SELECT START_DATE FROM W_PARAM);

-- When customers get in touch (care_profiles.csv). Days are weighted by weekday (Mondays
-- busiest, weekends and holidays quieter; DOW_WEIGHT): the cumulative weight of each day lets
-- a contact's day be drawn in proportion inside the customer's month.
CREATE OR REPLACE TABLE W_CONTACT_DAY_WEIGHT AS
SELECT c.D, w.VALUE AS W, (SUM((w.VALUE)::NUMBER(38,12)) OVER (ORDER BY c.D))::FLOAT AS CUM_W
FROM W_CAL c
JOIN REF_CARE_PROFILE w ON w.PROFILE = 'DOW_WEIGHT'
     AND w.KEY = IFF(c.IS_HOLIDAY, 'HOLIDAY', DECODE(c.DOW, 1, 'MON', 2, 'TUE', 3, 'WED', 4, 'THU', 5, 'FRI', 6, 'SAT', 'SUN'));

-- Hours follow the channel's profile: the support line on working days and on weekends and
-- holidays (a Bell Canada telco profile, est. for the evening and weekend), shops in shopping
-- centres (10:00-23:00) and the digital channels (08:00-24:00, ~40% after 19:00). Only faults
-- reach the 24-hour technical line at night; other calls fall in the agents' hours
-- (CARE_HELPLINE_OPEN_H-CLOSE_H), and a business customer's on a working day in the business
-- line's (CARE_BUSINESS_OPEN_H-CLOSE_H). Each variant is the profile cut to its hours and scaled
-- back to 1, as a cumulative distribution.
CREATE OR REPLACE TABLE W_CONTACT_HOUR_CDF AS
WITH r AS (
  SELECT MAX(IFF(RULE_CODE = 'CARE_HELPLINE_OPEN_H', VALUE, NULL)) AS OPEN_H, MAX(IFF(RULE_CODE = 'CARE_HELPLINE_CLOSE_H', VALUE, NULL)) AS CLOSE_H,
         MAX(IFF(RULE_CODE = 'CARE_BUSINESS_OPEN_H', VALUE, NULL)) AS BUS_OPEN_H, MAX(IFF(RULE_CODE = 'CARE_BUSINESS_CLOSE_H', VALUE, NULL)) AS BUS_CLOSE_H
  FROM REF_CARE_RULE
), v AS (
  SELECT column1 AS PROFILE_KEY, column2 AS PROFILE, column3 AS CUT FROM VALUES
    ('HL_WD_ALL', 'HOUR_HELPLINE_WEEKDAY', 'ALL'), ('HL_WD_AGENT', 'HOUR_HELPLINE_WEEKDAY', 'AGENT'), ('HL_WD_BUS', 'HOUR_HELPLINE_WEEKDAY', 'BUS'),
    ('HL_WE_ALL', 'HOUR_HELPLINE_WEEKEND', 'ALL'), ('HL_WE_AGENT', 'HOUR_HELPLINE_WEEKEND', 'AGENT'),
    ('SHOP', 'HOUR_SHOP', 'ALL'), ('DIGITAL', 'HOUR_DIGITAL', 'ALL')
), h AS (
  SELECT v.PROFILE_KEY, p.KEY::INT AS H,
         p.VALUE * CASE v.CUT WHEN 'ALL' THEN 1
                              WHEN 'AGENT' THEN IFF(p.KEY::INT >= r.OPEN_H AND p.KEY::INT < r.CLOSE_H, 1, 0)
                              ELSE IFF(p.KEY::INT >= r.BUS_OPEN_H AND p.KEY::INT < r.BUS_CLOSE_H, 1, 0) END AS W
  FROM v JOIN REF_CARE_PROFILE p ON p.PROFILE = v.PROFILE CROSS JOIN r
)
SELECT PROFILE_KEY, H, LO, IFF(H = MAX(H) OVER (PARTITION BY PROFILE_KEY), 2, HI) AS HI
FROM (
  SELECT PROFILE_KEY, H, ((SUM((W)::NUMBER(38,12)) OVER (PARTITION BY PROFILE_KEY ORDER BY H))::FLOAT - W) / (SUM((W)::NUMBER(38,12)) OVER (PARTITION BY PROFILE_KEY))::FLOAT AS LO,
         (SUM((W)::NUMBER(38,12)) OVER (PARTITION BY PROFILE_KEY ORDER BY H))::FLOAT / (SUM((W)::NUMBER(38,12)) OVER (PARTITION BY PROFILE_KEY))::FLOAT AS HI
  FROM h
  QUALIFY HI > LO
);

-- Care contacts per customer-month: base rate by type, more with network pain, and
-- spikes after price-rise letters, after the blackout and in the month before churning.
-- The channel follows the digital profile (02_world_45): the App Snow only for app users,
-- chat (app or customer area) for account holders, e-mail for customers with an address,
-- shops for all but Floco customers (a digital-only brand); each scaled by the share of
-- contacts whose customer can use it, so the mix stays as it was (est.: app 22%, shop 14%,
-- chat 8%, e-mail 4%, support line the rest; W_DIGITAL_TARGET). Days and hours follow the
-- weekday weights and hourly profiles above.
CREATE OR REPLACE TABLE W_CONTACT AS
WITH cm AS (
  SELECT c.CUST_N, c.CUST_TYPE, c.IS_SIM_SWAP_VICTIM, c.ACQ_DATE, t.NETWORK_PAIN, m.MONTH_START, m.MONTH_IDX, cl.CHURN_DATE,
         -- The part of the month the customer is with SnowTelco (contacts only fall inside it).
         GREATEST(m.MONTH_START, c.ACQ_DATE) AS LIFE_FROM,
         LEAST(LAST_DAY(m.MONTH_START), COALESCE(cl.CHURN_DATE, '9999-12-31'), (SELECT END_DATE FROM W_PARAM)) AS LIFE_TO,
         CASE c.CUST_TYPE WHEN 'RES_PREPAID' THEN 0.04 WHEN 'RES_BUNDLE' THEN 0.11 ELSE 0.08 END
         * (0.6 + 1.2 * t.NETWORK_PAIN)
         -- Price-update letters (30 Dec 2024, 2 Dec 2025, for 1 Feb) drive extra calls until the
         -- first bill at the new price.
         * IFF(m.MONTH_START IN ('2025-01-01', '2025-02-01', '2025-12-01', '2026-01-01', '2026-02-01'), 1.5, 1.0)
         * IFF(cl.CHURN_DATE IS NOT NULL AND DATEDIFF(month, m.MONTH_START, cl.CHURN_DATE) BETWEEN 0 AND 1, 2.5, 1.0) AS RATE
  FROM W_CUSTOMER c
  JOIN W_CUST_TRAIT t USING (CUST_N)
  JOIN W_CUST_LIFE cl USING (CUST_N)
  JOIN W_MONTH m ON m.MONTH_START >= DATE_TRUNC(month, c.ACQ_DATE) AND m.MONTH_START <= COALESCE(cl.CHURN_DATE, '9999-12-31')
), k0 AS (
  SELECT cm.*, f.INDEX AS K, SYN_U2(cm.CUST_N, cm.MONTH_IDX * 10 + f.INDEX, 'cday') AS U_DAY
  -- Bernoulli(rate) plus an exponential tail for heavy contacters; at most 9 a month.
  FROM cm, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, LEAST(9, FLOOR(-LN(1 - SYN_U2(cm.CUST_N, cm.MONTH_IDX, 'ncontact')) * cm.RATE)
                                                    + IFF(SYN_U2(cm.CUST_N, cm.MONTH_IDX, 'c1') < cm.RATE, 1, 0))))) f
  WHERE cm.LIFE_FROM <= cm.LIFE_TO
), k1 AS (
  -- A point on the cumulative weekday weight between the first and the last day of the stay.
  SELECT k0.*, (a.CUM_W - a.W) + k0.U_DAY * (b.CUM_W - (a.CUM_W - a.W)) AS T
  FROM k0
  JOIN W_CONTACT_DAY_WEIGHT a ON a.D = k0.LIFE_FROM
  JOIN W_CONTACT_DAY_WEIGHT b ON b.D = k0.LIFE_TO
), k AS (
  SELECT k1.* EXCLUDE (U_DAY, T), dw.D AS CONTACT_DAY
  FROM k1 ASOF JOIN W_CONTACT_DAY_WEIGHT dw MATCH_CONDITION (k1.T < dw.CUM_W)
), ke AS (
  SELECT k.*, SYN_U2(k.CUST_N, k.MONTH_IDX * 10 + k.K, 'chan') AS U_CH,
         COALESCE(d.APP_FROM <= k.CONTACT_DAY AND k.CONTACT_DAY < COALESCE(d.APP_TO, '9999-12-31'), FALSE) AS EL_APP,
         COALESCE(d.REG_DATE <= k.CONTACT_DAY AND k.CONTACT_DAY < COALESCE(d.APP_TO, '9999-12-31'), FALSE) AS EL_ACC,
         d.HAS_EMAIL AS EL_MAIL,
         NOT COALESCE(d.FLOCO_FROM <= k.CONTACT_DAY, FALSE) AS EL_SHOP
  FROM k JOIN W_DIGITAL_ID d ON d.CUST_N = k.CUST_N
), sh AS (
  SELECT (SELECT V FROM W_DIGITAL_TARGET WHERE K = 'CARE_APP') / AVG(EL_APP::INT) AS P_APP,
         (SELECT V FROM W_DIGITAL_TARGET WHERE K = 'CARE_CHAT') / AVG(EL_ACC::INT) AS P_CHAT,
         (SELECT V FROM W_DIGITAL_TARGET WHERE K = 'CARE_EMAIL') / AVG(EL_MAIL::INT) AS P_MAIL,
         (SELECT V FROM W_DIGITAL_TARGET WHERE K = 'CARE_SHOP') / AVG(EL_SHOP::INT) AS P_SHOP
  FROM ke
), kc AS (
  SELECT ke.*,
         CASE WHEN ke.U_CH < IFF(ke.EL_APP, sh.P_APP, 0) THEN 'App Snow'
              WHEN ke.U_CH < IFF(ke.EL_APP, sh.P_APP, 0) + IFF(ke.EL_ACC, sh.P_CHAT, 0) THEN 'Chat'
              WHEN ke.U_CH < IFF(ke.EL_APP, sh.P_APP, 0) + IFF(ke.EL_ACC, sh.P_CHAT, 0) + IFF(ke.EL_MAIL, sh.P_MAIL, 0) THEN 'E-mail'
              WHEN ke.U_CH < IFF(ke.EL_APP, sh.P_APP, 0) + IFF(ke.EL_ACC, sh.P_CHAT, 0) + IFF(ke.EL_MAIL, sh.P_MAIL, 0) + IFF(ke.EL_SHOP, sh.P_SHOP, 0)
                THEN 'Loja'
              ELSE 'Linha de apoio' END AS CHANNEL0
  FROM ke CROSS JOIN sh
), kr AS (
  SELECT k.*,
         -- Shops are closed on 25 Dec and 1 Jan (W_CAL): those customers phone instead.
         IFF(k.CHANNEL0 = 'Loja' AND cal.IS_SHOP_CLOSED, 'Linha de apoio', k.CHANNEL0)::VARCHAR AS CHANNEL,
         -- Written complaints (complaints book, ANACOM) are their own layer (02_world_91).
         CASE
           -- Price complaints only after the letter announcing the update, through February.
           WHEN (k.CONTACT_DAY BETWEEN '2024-12-31' AND '2025-02-28' OR k.CONTACT_DAY BETWEEN '2025-12-03' AND '2026-02-28')
                AND SYN_U2(k.CUST_N, k.MONTH_IDX, 'pr') < 0.4 AND k.CUST_TYPE <> 'RES_PREPAID' THEN 'Reclamação de preço'
           -- Cancellation requests only in the 30 days before the customer actually leaves.
           WHEN k.CHURN_DATE IS NOT NULL AND DATEDIFF(day, k.CONTACT_DAY, k.CHURN_DATE) BETWEEN 0 AND 30
                AND SYN_U2(k.CUST_N, k.K, 'ch') < 0.5 THEN 'Pedido de cancelamento'
           WHEN SYN_U2(k.CUST_N, k.MONTH_IDX * 10 + k.K, 'why') < 0.30 THEN 'Dúvida sobre fatura'
           WHEN SYN_U2(k.CUST_N, k.MONTH_IDX * 10 + k.K, 'why') < 0.52 THEN 'Avaria técnica'
           WHEN SYN_U2(k.CUST_N, k.MONTH_IDX * 10 + k.K, 'why') < 0.66 THEN 'Alteração de tarifário'
           WHEN SYN_U2(k.CUST_N, k.MONTH_IDX * 10 + k.K, 'why') < 0.78 THEN 'Cobertura de rede'
           WHEN SYN_U2(k.CUST_N, k.MONTH_IDX * 10 + k.K, 'why') < 0.88 THEN 'Equipamento'
           ELSE 'Informações comerciais' END::VARCHAR AS REASON,
         cal.DOW >= 6 OR cal.IS_HOLIDAY AS DAY_OFF
  FROM kc k LEFT JOIN W_CAL cal ON cal.D = k.CONTACT_DAY
), kp AS (
  SELECT kr.*,
         CASE WHEN kr.CHANNEL IN ('App Snow', 'Chat', 'E-mail') THEN 'DIGITAL'
              WHEN kr.CHANNEL = 'Loja' THEN 'SHOP'
              WHEN kr.REASON IN ('Avaria técnica', 'Cobertura de rede', 'Equipamento') THEN IFF(kr.DAY_OFF, 'HL_WE_ALL', 'HL_WD_ALL')
              WHEN kr.CUST_TYPE IN ('SOHO', 'SME', 'CORP', 'PUB') AND NOT kr.DAY_OFF THEN 'HL_WD_BUS'
              ELSE IFF(kr.DAY_OFF, 'HL_WE_AGENT', 'HL_WD_AGENT') END AS PROFILE_KEY,
         SYN_U2(kr.CUST_N, kr.MONTH_IDX * 10 + kr.K, 'chour') AS U_HOUR
  FROM kr
)
SELECT kp.CUST_N * 10000 + kp.MONTH_IDX * 10 + kp.K AS CONTACT_N, kp.CUST_N,
       DATEADD(minute, h.H * 60 + FLOOR(SYN_U2(kp.CUST_N, kp.MONTH_IDX * 10 + kp.K, 'cmin') * 60)::INT, kp.CONTACT_DAY::TIMESTAMP_NTZ) AS CONTACT_TS,
       kp.CHANNEL, kp.REASON
FROM kp JOIN W_CONTACT_HOUR_CDF h ON h.PROFILE_KEY = kp.PROFILE_KEY AND kp.U_HOUR >= h.LO AND kp.U_HOUR < h.HI;

-- Blackout complaints: customers whose serving site went down on 28 April 2025 contact
-- care once power returns (from ~17:00 that evening), peaking on the 29th and tailing off
-- by 2 May. ~12% of affected customers, more for longer outages (est.). IDs use the
-- reserved slot CUST_N * 10000 + 9997.
INSERT INTO W_CONTACT
WITH hit AS (
  SELECT l.CUST_N, MAX(o.HOURS_DOWN) AS HOURS_DOWN
  FROM W_LINE l
  JOIN W_LINE_SITE ls ON ls.LINE_N = l.LINE_N
  JOIN W_SITE_OUTAGE o ON o.SITE_N = ls.SITE_N AND o.ORIGIN = 'BLACKOUT'
  JOIN W_CUST_LIFE cl ON cl.CUST_N = l.CUST_N
  JOIN W_CUSTOMER c ON c.CUST_N = l.CUST_N
  WHERE l.START_DATE <= '2025-04-28' AND COALESCE(l.END_DATE, '9999-12-31') > '2025-04-28'
    AND COALESCE(cl.CHURN_DATE, '9999-12-31') > '2025-05-02' AND c.ACQ_DATE <= '2025-04-28'
  GROUP BY l.CUST_N
), c AS (
  -- With the network back, customers report in the app (app users), by chat (account
  -- holders) or e-mail, else by phone (02_world_45; est. 30% app, 10% chat, 3% e-mail).
  SELECT hit.*, SYN_U(hit.CUST_N, 'bo_when') AS U_WHEN, SYN_U(hit.CUST_N, 'bo_ch') AS U_CH,
         COALESCE(d.APP_FROM <= '2025-04-28', FALSE) AS EL_APP, COALESCE(d.REG_DATE <= '2025-04-28', FALSE) AS EL_ACC, d.HAS_EMAIL AS EL_MAIL
  FROM hit JOIN W_DIGITAL_ID d ON d.CUST_N = hit.CUST_N
  WHERE SYN_U(hit.CUST_N, 'bo_contact') < LEAST(0.30, 0.06 + 0.015 * hit.HOURS_DOWN)
), sh AS (
  SELECT 0.30 / AVG(EL_APP::INT) AS P_APP, 0.10 / AVG(EL_ACC::INT) AS P_CHAT, 0.03 / AVG(EL_MAIL::INT) AS P_MAIL FROM c
)
SELECT c.CUST_N * 10000 + 9997, c.CUST_N,
       -- 25% the same evening, 45% on the 29th, then decaying to 2 May.
       CASE WHEN c.U_WHEN < 0.25 THEN DATEADD(minute, 17 * 60 + FLOOR(SYN_U(c.CUST_N, 'bo_m') * 390)::INT, '2025-04-28'::TIMESTAMP_NTZ)
            WHEN c.U_WHEN < 0.70 THEN DATEADD(minute, 8 * 60 + FLOOR(SYN_U(c.CUST_N, 'bo_m') * 840)::INT, '2025-04-29'::TIMESTAMP_NTZ)
            WHEN c.U_WHEN < 0.88 THEN DATEADD(minute, 8 * 60 + FLOOR(SYN_U(c.CUST_N, 'bo_m') * 840)::INT, '2025-04-30'::TIMESTAMP_NTZ)
            WHEN c.U_WHEN < 0.96 THEN DATEADD(minute, 8 * 60 + FLOOR(SYN_U(c.CUST_N, 'bo_m') * 840)::INT, '2025-05-01'::TIMESTAMP_NTZ)
            ELSE DATEADD(minute, 8 * 60 + FLOOR(SYN_U(c.CUST_N, 'bo_m') * 840)::INT, '2025-05-02'::TIMESTAMP_NTZ) END,
       CASE WHEN c.U_CH < IFF(c.EL_APP, sh.P_APP, 0) THEN 'App Snow'
            WHEN c.U_CH < IFF(c.EL_APP, sh.P_APP, 0) + IFF(c.EL_ACC, sh.P_CHAT, 0) THEN 'Chat'
            WHEN c.U_CH < IFF(c.EL_APP, sh.P_APP, 0) + IFF(c.EL_ACC, sh.P_CHAT, 0) + IFF(c.EL_MAIL, sh.P_MAIL, 0) THEN 'E-mail'
            ELSE 'Linha de apoio' END,
       'Falha de serviço (apagão)'
FROM c CROSS JOIN sh;

-- Storm and fire complaints (02_world_05_events). A home whose fixed access was cut calls
-- within 1-72 h (~55%, est.), from a mobile or the app; a customer whose serving radio site
-- stayed down for hours calls like after the blackout. One first contact per customer and
-- event; it opens a ticket that closes when the service is back. Customers left waiting
-- for rebuilt plant call again after 2-5 weeks (60%), and ~10% of those file in the Livro de
-- Reclamações: that gives SnowTelco ~700 of the ~2,200 storm complaints ANACOM had for
-- Kristin by July 2026. IDs: CUST_N * 10000 + 9900 + event (first), + 9950 + event (again).
CREATE OR REPLACE TABLE W_EVENT_CONTACT AS
WITH fixed_cut AS (
  SELECT f.CUST_N, f.EVENT_KEY, f.EVENT_IDX, f.CATEGORY, 'FIXED'::VARCHAR AS KIND, f.IS_REBUILD, f.DOWN_FROM, f.DOWN_TO,
         SYN_U(f.CUST_N, f.EVENT_KEY || 'ec') < 0.55 AS CALLS
  FROM W_FIXED_OUTAGE f
), site_down AS (
  SELECT l.CUST_N, o.EVENT_KEY, w.EVENT_IDX, w.CATEGORY, 'MOBILE' AS KIND, FALSE AS IS_REBUILD, MIN(o.DOWN_FROM) AS DOWN_FROM, MAX(o.DOWN_TO) AS DOWN_TO,
         SYN_U(l.CUST_N, o.EVENT_KEY || 'ecm') < LEAST(0.30, 0.06 + 0.015 * MAX(o.HOURS_DOWN)) AS CALLS
  FROM W_SITE_OUTAGE o
  JOIN W_WEATHER_EVENT w ON w.EVENT_KEY = o.EVENT_KEY
  JOIN W_LINE_SITE ls ON ls.SITE_N = o.SITE_N AND ls.LINE_TYPE = 'MOBILE'
  JOIN W_LINE l ON l.LINE_N = ls.LINE_N AND o.DOWN_FROM::DATE BETWEEN l.START_DATE AND COALESCE(l.END_DATE, '9999-12-31')
  WHERE o.HOURS_DOWN >= 3
  GROUP BY l.CUST_N, o.EVENT_KEY, w.EVENT_IDX, w.CATEGORY
), x AS (
  SELECT * FROM fixed_cut WHERE CALLS UNION ALL SELECT * FROM site_down WHERE CALLS
), first AS (
  SELECT x.*, x.CUST_N * 10000 + 9900 + x.EVENT_IDX AS CONTACT_N,
         -- Daytime call 1-72 h after the cut (people call once they can, est.).
         DATEADD(minute, 480 + FLOOR(SYN_U(x.CUST_N, x.EVENT_KEY || 'ecm2') * 840)::INT,
                 DATEADD(day, FLOOR(SYN_U(x.CUST_N, x.EVENT_KEY || 'ecd') * 3)::INT, DATEADD(hour, 1, x.DOWN_FROM)::DATE)::TIMESTAMP_NTZ) AS CONTACT_TS
  FROM x
  QUALIFY ROW_NUMBER() OVER (PARTITION BY x.CUST_N, x.EVENT_KEY ORDER BY IFF(x.KIND = 'FIXED', 0, 1)) = 1
)
SELECT f.CONTACT_N, f.CUST_N, f.EVENT_KEY, f.CATEGORY, f.KIND, f.IS_REBUILD, f.DOWN_TO, 1 AS CONTACT_K,
       GREATEST(f.CONTACT_TS, DATEADD(hour, 1, f.DOWN_FROM)) AS CONTACT_TS
FROM first f
UNION ALL
SELECT f.CUST_N * 10000 + 9950 + f.EVENT_IDX, f.CUST_N, f.EVENT_KEY, f.CATEGORY, f.KIND, f.IS_REBUILD, f.DOWN_TO, 2,
       DATEADD(minute, 540 + FLOOR(SYN_U(f.CUST_N, f.EVENT_KEY || 'ec2m') * 600)::INT,
               DATEADD(day, 14 + FLOOR(SYN_U(f.CUST_N, f.EVENT_KEY || 'ec2d') * 22)::INT, f.DOWN_FROM::DATE)::TIMESTAMP_NTZ)
FROM first f
WHERE f.IS_REBUILD AND SYN_U(f.CUST_N, f.EVENT_KEY || 'ec2') < 0.60
  AND DATEADD(day, 14, f.DOWN_FROM) < f.DOWN_TO;

-- Only contacts while the customer is still with SnowTelco and inside the window.
DELETE FROM W_EVENT_CONTACT e
USING W_CUST_LIFE cl
WHERE cl.CUST_N = e.CUST_N
  AND (e.CONTACT_TS::DATE > COALESCE(cl.CHURN_DATE, '9999-12-31') OR e.CONTACT_TS > DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM))
       OR (e.CONTACT_K = 2 AND e.CONTACT_TS >= e.DOWN_TO));

INSERT INTO W_CONTACT
WITH ec AS (
  -- Reported by phone, in the app (app users) or by chat (account holders): est. 33% app,
  -- 12% chat, scaled by who can use them (02_world_45).
  SELECT e.*, SYN_U(e.CUST_N, e.EVENT_KEY || 'ecch' || e.CONTACT_K) AS U_CH,
         COALESCE(d.APP_FROM <= e.CONTACT_TS::DATE AND e.CONTACT_TS::DATE < COALESCE(d.APP_TO, '9999-12-31'), FALSE) AS EL_APP,
         COALESCE(d.REG_DATE <= e.CONTACT_TS::DATE AND e.CONTACT_TS::DATE < COALESCE(d.APP_TO, '9999-12-31'), FALSE) AS EL_ACC
  FROM W_EVENT_CONTACT e JOIN W_DIGITAL_ID d ON d.CUST_N = e.CUST_N
), sh AS (SELECT 0.33 / AVG(EL_APP::INT) AS P_APP, 0.12 / AVG(EL_ACC::INT) AS P_CHAT FROM ec)
SELECT e.CONTACT_N, e.CUST_N, e.CONTACT_TS,
       CASE WHEN e.CONTACT_K = 2 AND SYN_U(e.CUST_N, e.EVENT_KEY || 'eclr') < 0.10 THEN 'Livro de Reclamações'
            WHEN e.U_CH < IFF(e.EL_APP, sh.P_APP, 0) THEN 'App Snow'
            WHEN e.U_CH < IFF(e.EL_APP, sh.P_APP, 0) + IFF(e.EL_ACC, sh.P_CHAT, 0) THEN 'Chat'
            ELSE 'Linha de apoio' END,
        CASE WHEN e.CONTACT_K = 2 THEN 'Reclamação: serviço ainda não reposto'
             WHEN e.CATEGORY = 'WILDFIRE' THEN 'Falha de serviço (incêndio)' ELSE 'Falha de serviço (intempérie)' END
FROM ec e CROSS JOIN sh;

-- Contested bills (02_world_71): the contact that opened each contestation, also after the
-- customer left (a bill run after leaving). Slots CUST_N * 10000 + 9500 + n.
INSERT INTO W_CONTACT
SELECT d.CONTACT_N, d.CUST_N, d.OPENED_TS, d.CHANNEL, 'Contestação de fatura' FROM W_DISPUTE d;

-- Technical contacts and outage complaints open trouble tickets. A storm or fire ticket
-- closes 10-60 min after the service is back (the cut repaired, or the site up again).
CREATE OR REPLACE TABLE W_TICKET AS
SELECT c.CONTACT_N AS TICKET_N, c.CUST_N, c.CONTACT_N, c.CONTACT_TS AS OPENED_TS,
       IFF(e.CONTACT_N IS NOT NULL,
           DATEADD(minute, 10 + FLOOR(50 * SYN_U(c.CONTACT_N, 'evclose'))::INT, GREATEST(e.DOWN_TO, c.CONTACT_TS)),
           DATEADD(minute, ROUND(60 * EXP(2.2 + 1.0 * SYN_N(c.CONTACT_N, 'ttr'))), c.CONTACT_TS)) AS RESOLVED_TS,
       c.REASON,
       CASE WHEN c.REASON = 'Falha de serviço (apagão)' THEN 'Crítica' WHEN e.CONTACT_N IS NOT NULL THEN 'Alta'
            WHEN SYN_U(c.CONTACT_N, 'sev') < 0.15 THEN 'Alta'
            WHEN SYN_U(c.CONTACT_N, 'sev') < 0.65 THEN 'Média' ELSE 'Baixa' END::VARCHAR AS SEVERITY,
       -- The storm or fire behind the ticket, and whether it was the fixed access or the radio site.
       e.EVENT_KEY, e.KIND AS IMPACT_KIND
FROM W_CONTACT c
LEFT JOIN W_EVENT_CONTACT e ON e.CONTACT_N = c.CONTACT_N AND e.CONTACT_K = 1
WHERE c.REASON IN ('Avaria técnica', 'Cobertura de rede', 'Falha de serviço (apagão)', 'Equipamento',
                   'Falha de serviço (intempérie)', 'Falha de serviço (incêndio)');
UPDATE W_TICKET SET RESOLVED_TS = NULL WHERE RESOLVED_TS > DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM));

-- Price-update letters to every active postpaid customer, at least a month before the update
-- takes effect on 1 February (Lei 16/2022). The 2026 letter went out the day MEO and
-- Vodafone announced theirs (2 Dec 2025, Lusa); MEO's 2025 notice came only ~2 weeks ahead.
CREATE OR REPLACE TABLE W_NOTIFICATION AS
SELECT c.CUST_N * 10 + y.K AS NOTIF_N, c.CUST_N, y.SENT AS SENT_DATE, y.TEXT AS SUBJECT
FROM W_CUSTOMER c
JOIN W_CUST_LIFE cl USING (CUST_N)
CROSS JOIN (SELECT 1 AS K, '2024-12-30'::DATE AS SENT, 'Atualização de preços a partir de 1 de fevereiro de 2025' AS TEXT
            UNION ALL SELECT 2, '2025-12-02'::DATE, 'Atualização de preços a partir de 1 de fevereiro de 2026') y
WHERE c.ACQ_DATE < y.SENT AND COALESCE(cl.CHURN_DATE, '9999-12-31') > y.SENT AND c.CUST_TYPE <> 'RES_PREPAID'
  -- Floco keeps its launch prices in 2026, so its customers get no letter that year.
  AND NOT (y.K = 2 AND c.BRAND = 'Floco');

-- Marketing campaigns and targeted contacts.
CREATE OR REPLACE TABLE W_CAMPAIGN AS
SELECT column1 AS CAMPAIGN_N, column2 AS NAME, column3::DATE AS START_DATE, column4::DATE AS END_DATE, column5 AS CAMPAIGN_TYPE,
       column6 AS TARGET, column7 AS OFFER_CODE
FROM VALUES
  (1, 'Black Friday 2024 - Snow 4 1 Giga', '2024-11-22', '2024-12-02', 'Aquisição', 'RES_MOBILE', 'SC_4_1G'),
  (2, 'Retenção pós-entrada DIGI', '2024-11-15', '2025-03-31', 'Retenção', 'OUT_OF_TERM', 'SC_4_500'),
  (3, 'Lançamento Floco', '2025-02-03', '2025-04-30', 'Aquisição', 'ALL', 'FL_MOV50'),
  (4, 'Upgrade Fibra 1 Giga', '2025-05-15', '2025-07-15', 'Upsell', 'RES_BUNDLE', 'SC_CASA1G'),
  (5, 'Verão em roaming', '2025-07-01', '2025-08-31', 'Fidelização', 'RES_MOBILE', 'SC_MOVUNL'),
  (6, 'Regresso às aulas - Móvel Ilimitado 5G', '2025-09-01', '2025-10-15', 'Upsell', 'RES_MOBILE', 'SC_MOVUNL'),
  (7, 'Black Friday 2025 - Snow 5 Max', '2025-11-21', '2025-12-01', 'Aquisição', 'RES_BUNDLE', 'SC_5_MAX'),
  (8, 'Retenção fim de fidelização 2026', '2026-01-15', '2026-06-30', 'Retenção', 'OUT_OF_TERM', 'SC_4_1G'),
  (9, 'Empresas: Frota 5G', '2026-03-01', '2026-05-31', 'Upsell', 'SME', 'SB_MOVUNL'),
  (10, 'Regresso às aulas 2026', '2026-09-01', '2026-10-15', 'Upsell', 'RES_MOBILE', 'SC_MOVUNL');

-- Campaign contacts respect GDPR consent (W_CONSENT_BASE): each targeted customer is
-- reached on the first channel, in a random preference order (e-mail first 60%, SMS
-- first 30%, phone first 10%), that they consented to on the contact date; no consent,
-- no contact. A contact can trigger an opt-out (unsubscribe link, STOP reply, "do not
-- call": e-mail 2.5%, SMS 4%, phone 6%, est.), after which that channel is never used again.
-- Retention campaigns (OUT_OF_TERM) are for residential postpaid customers out of commitment:
-- none of their subscriptions is still within its minimum term (W_SUBSCRIPTION.LOYALTY_MONTHS,
-- the contracts SID records) on the campaign's first day.
CREATE OR REPLACE TABLE W_CAMPAIGN_TARGET AS
WITH in_term AS (
  SELECT DISTINCT cp.CAMPAIGN_N, s.CUST_N
  FROM W_CAMPAIGN cp
  JOIN W_SUBSCRIPTION s ON s.LOYALTY_MONTHS > 0 AND s.START_DATE <= cp.START_DATE
   AND cp.START_DATE < LEAST(DATEADD(month, s.LOYALTY_MONTHS, s.START_DATE), COALESCE(s.END_DATE, '9999-12-31'))
  WHERE cp.TARGET = 'OUT_OF_TERM'
), cand AS (
  -- Contact day within the campaign, and before the customer leaves.
  SELECT cp.CAMPAIGN_N, c.CUST_N,
         DATEADD(day, FLOOR(SYN_U2(c.CUST_N, cp.CAMPAIGN_N, 'ctday')
                            * DATEDIFF(day, cp.START_DATE, LEAST(cp.END_DATE, DATEADD(day, -1, COALESCE(cl.CHURN_DATE, '9999-12-31'))))),
                 cp.START_DATE) AS CONTACT_DATE,
         SYN_U2(c.CUST_N, cp.CAMPAIGN_N, 'ctch') AS U_CH
  FROM W_CAMPAIGN cp
  JOIN W_CUSTOMER c ON (cp.TARGET = 'ALL' OR cp.TARGET = c.CUST_TYPE OR (cp.TARGET = 'OUT_OF_TERM' AND c.CUST_TYPE IN ('RES_BUNDLE', 'RES_MOBILE')))
  JOIN W_CUST_LIFE cl ON cl.CUST_N = c.CUST_N
  LEFT JOIN in_term it ON it.CAMPAIGN_N = cp.CAMPAIGN_N AND it.CUST_N = c.CUST_N
  WHERE c.ACQ_DATE < cp.START_DATE AND COALESCE(cl.CHURN_DATE, '9999-12-31') > cp.START_DATE AND it.CUST_N IS NULL
    AND SYN_U2(c.CUST_N, cp.CAMPAIGN_N, 'target') < 0.47 AND cp.START_DATE <= (SELECT END_DATE FROM W_PARAM)
), ok AS (
  -- Consent for each channel on the contact date (initial choice, then any later change).
  SELECT cand.CAMPAIGN_N, cand.CUST_N, cand.CONTACT_DATE, cand.U_CH,
         BOOLOR_AGG(b.PURPOSE_K = 1 AND IFF(b.CHANGE_DATE <= cand.CONTACT_DATE, b.CHANGE_TO_GIVEN, b.INITIAL_GIVEN)) AS OK_EMAIL,
         BOOLOR_AGG(b.PURPOSE_K = 2 AND IFF(b.CHANGE_DATE <= cand.CONTACT_DATE, b.CHANGE_TO_GIVEN, b.INITIAL_GIVEN)) AS OK_SMS,
         BOOLOR_AGG(b.PURPOSE_K = 3 AND IFF(b.CHANGE_DATE <= cand.CONTACT_DATE, b.CHANGE_TO_GIVEN, b.INITIAL_GIVEN)) AS OK_PHONE
  FROM cand JOIN W_CONSENT_BASE b ON b.CUST_N = cand.CUST_N AND b.PURPOSE_K IN (1, 2, 3)
  GROUP BY 1, 2, 3, 4
), ch AS (
  SELECT ok.*,
         CASE WHEN ok.U_CH < 0.6 THEN CASE WHEN ok.OK_EMAIL THEN 'E-mail' WHEN ok.OK_SMS THEN 'SMS' WHEN ok.OK_PHONE THEN 'Telemarketing' END
              WHEN ok.U_CH < 0.9 THEN CASE WHEN ok.OK_SMS THEN 'SMS' WHEN ok.OK_EMAIL THEN 'E-mail' WHEN ok.OK_PHONE THEN 'Telemarketing' END
              ELSE CASE WHEN ok.OK_PHONE THEN 'Telemarketing' WHEN ok.OK_SMS THEN 'SMS' WHEN ok.OK_EMAIL THEN 'E-mail' END
         END AS CHANNEL
  FROM ok
), opt AS (
  SELECT ch.*,
         SYN_U2(ch.CUST_N, ch.CAMPAIGN_N, 'optout') < CASE ch.CHANNEL WHEN 'E-mail' THEN 0.025 WHEN 'SMS' THEN 0.04 ELSE 0.06 END AS OPTS_OUT
  FROM ch WHERE ch.CHANNEL IS NOT NULL
), seq AS (
  SELECT opt.*,
         COUNT_IF(opt.OPTS_OUT) OVER (PARTITION BY opt.CUST_N, opt.CHANNEL ORDER BY opt.CONTACT_DATE, opt.CAMPAIGN_N
                                      ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS EARLIER_OPT_OUTS
  FROM opt
)
SELECT CAMPAIGN_N, CUST_N, CONTACT_DATE, CHANNEL::VARCHAR AS CHANNEL,
       SYN_U2(CUST_N, CAMPAIGN_N, 'resp') < 0.03 AS RESPONDED,
       OPTS_OUT AS OPTED_OUT,
       -- The opt-out is processed 1-4 days after the contact that triggered it.
       IFF(OPTS_OUT, DATEADD(day, 1 + FLOOR(SYN_U2(CUST_N, CAMPAIGN_N, 'optd') * 4)::INT, CONTACT_DATE), NULL) AS OPT_OUT_DATE
FROM seq
WHERE COALESCE(EARLIER_OPT_OUTS, 0) = 0;

-- Consent history per customer and purpose: the initial choice, a later change of mind
-- (unless a campaign opt-out came first) and opt-outs after a campaign contact.
CREATE OR REPLACE TABLE W_CONSENT_EVENT AS
WITH oo AS (
  SELECT t.CUST_N, p.PURPOSE_K, t.OPT_OUT_DATE, t.CAMPAIGN_N, t.CHANNEL
  FROM W_CAMPAIGN_TARGET t JOIN W_CONSENT_PURPOSE p ON p.CHANNEL = t.CHANNEL
  WHERE t.OPTED_OUT
), ev AS (
  SELECT b.CUST_N, b.PURPOSE_K, b.CONSENT_DATE AS EVENT_DATE, b.INITIAL_GIVEN AS GIVEN,
         IFF(b.INITIAL_GIVEN, 'Consentimento dado', 'Consentimento recusado')::VARCHAR AS VALUE, b.CONSENT_SOURCE AS SOURCE
  FROM W_CONSENT_BASE b
  UNION ALL
  SELECT b.CUST_N, b.PURPOSE_K, b.CHANGE_DATE, b.CHANGE_TO_GIVEN,
         IFF(b.CHANGE_TO_GIVEN, 'Consentimento dado', 'Consentimento retirado'), b.CHANGE_SOURCE
  FROM W_CONSENT_BASE b
  LEFT JOIN oo ON oo.CUST_N = b.CUST_N AND oo.PURPOSE_K = b.PURPOSE_K
  WHERE b.CHANGE_DATE IS NOT NULL AND (oo.OPT_OUT_DATE IS NULL OR b.CHANGE_DATE < oo.OPT_OUT_DATE)
  UNION ALL
  SELECT oo.CUST_N, oo.PURPOSE_K, oo.OPT_OUT_DATE, FALSE, 'Consentimento retirado',
         'Pedido de remoção após campanha ' || oo.CAMPAIGN_N || ' (' || oo.CHANNEL || ')'
  FROM oo
)
SELECT ev.CUST_N, ev.PURPOSE_K, ROW_NUMBER() OVER (PARTITION BY ev.CUST_N, ev.PURPOSE_K ORDER BY ev.EVENT_DATE, ev.SOURCE) AS SEQ,
       ev.EVENT_DATE, LEAD(ev.EVENT_DATE) OVER (PARTITION BY ev.CUST_N, ev.PURPOSE_K ORDER BY ev.EVENT_DATE, ev.SOURCE) AS VALID_TO,
       ev.GIVEN, ev.VALUE, ev.SOURCE
FROM ev;

SELECT IFF(COUNT(*) > 0, 'CHECK FAILED (consent): ' || COUNT(*) || ' campaign contacts without consent for their channel',
           'campaign consent OK: every contact has consent for its channel')
FROM W_CAMPAIGN_TARGET t
JOIN W_CONSENT_PURPOSE p ON p.CHANNEL = t.CHANNEL
LEFT JOIN W_CONSENT_EVENT e ON e.CUST_N = t.CUST_N AND e.PURPOSE_K = p.PURPOSE_K
     AND e.EVENT_DATE <= t.CONTACT_DATE AND COALESCE(e.VALID_TO, '9999-12-31') > t.CONTACT_DATE
WHERE NOT COALESCE(e.GIVEN, FALSE);

-- Retention campaigns reach only residential postpaid customers out of commitment.
SELECT IFF(COUNT(*) > 0, 'CHECK FAILED (campaigns): ' || COUNT(*) || ' retention contacts with prepaid customers or customers still in commitment',
           'campaign targets OK: retention contacts are all with postpaid customers out of commitment')
FROM W_CAMPAIGN_TARGET t
JOIN W_CAMPAIGN cp ON cp.CAMPAIGN_N = t.CAMPAIGN_N AND cp.TARGET = 'OUT_OF_TERM'
JOIN W_CUSTOMER c ON c.CUST_N = t.CUST_N
WHERE c.CUST_TYPE NOT IN ('RES_BUNDLE', 'RES_MOBILE')
   OR EXISTS (SELECT 1 FROM W_SUBSCRIPTION s WHERE s.CUST_N = t.CUST_N AND s.LOYALTY_MONTHS > 0 AND s.START_DATE <= cp.START_DATE
              AND cp.START_DATE < LEAST(DATEADD(month, s.LOYALTY_MONTHS, s.START_DATE), COALESCE(s.END_DATE, '9999-12-31')));

-- Fraud incidents.
CREATE OR REPLACE TABLE W_FRAUD AS
-- SIM swap: fraudster requests a replacement SIM in a shop with a forged ID; the
-- victim loses service, calls care, and SnowTelco opens a security incident.
SELECT 'SIM_SWAP'::VARCHAR AS FRAUD_TYPE, c.CUST_N, l.LINE_N,
       DATEADD(minute, FLOOR(SYN_U(c.CUST_N, 'swt') * 600) + 600, DATEADD(day, FLOOR(SYN_U(c.CUST_N, 'swd') * 7), '2026-03-09'::DATE)::TIMESTAMP_NTZ) AS EVENT_TS,
       'Substituição fraudulenta de cartão SIM em loja com documento falsificado; tentativa de acesso a homebanking'::VARCHAR AS SYNOPSIS
FROM W_CUSTOMER c
JOIN W_LINE l ON l.CUST_N = c.CUST_N AND l.LINE_TYPE = 'MOBILE' AND l.START_DATE < '2026-03-01' AND COALESCE(l.END_DATE, '9999-12-31') > '2026-03-20'
WHERE c.IS_SIM_SWAP_VICTIM
QUALIFY ROW_NUMBER() OVER (PARTITION BY c.CUST_N ORDER BY l.LINE_N) = 1
UNION ALL
-- IRSF: a compromised company PBX / SIMs dial premium international ranges over the weekend.
-- Detected by the fraud management system from the first premium-range calls.
SELECT 'IRSF', i.CUST_N, i.LINE_N, COALESCE(fe.FIRST_TS, '2026-11-21 01:00:00'::TIMESTAMP_NTZ),
       'Tráfego internacional para gamas de tarifação premium (IRSF) fora do horário laboral'
FROM W_IRSF_LINE i
LEFT JOIN (SELECT LINE_N, MIN(START_TS) AS FIRST_TS FROM W_EVENT
           WHERE DESTINATION_TYPE LIKE '%premium%' GROUP BY LINE_N) fe ON fe.LINE_N = i.LINE_N
UNION ALL
-- Subscription fraud: identity used to sign up, devices taken, bills never paid.
SELECT 'SUBSCRIPTION', c.CUST_N, NULL, DATEADD(day, 75, c.ACQ_DATE)::TIMESTAMP_NTZ,
       'Fraude de subscrição: adesão com identidade usurpada, equipamentos não devolvidos e faturas por pagar'
FROM W_CUSTOMER c WHERE c.IS_SUBSCRIPTION_FRAUD;

CREATE OR REPLACE TABLE W_FRAUD AS
SELECT ROW_NUMBER() OVER (ORDER BY FRAUD_TYPE, CUST_N, LINE_N) AS FRAUD_N, f.* FROM W_FRAUD f;

-- Every fraud case opens a fraud-team ticket (one per victim company for IRSF).
INSERT INTO W_TICKET
SELECT f.CUST_N * 10000 + 9998, f.CUST_N, NULL, DATEADD(minute, 140, MIN(f.EVENT_TS)),
       DATEADD(day, IFF(MIN(f.FRAUD_TYPE) = 'SUBSCRIPTION', 60, 3), MIN(f.EVENT_TS)),
       CASE MIN(f.FRAUD_TYPE) WHEN 'SIM_SWAP' THEN 'Fraude: SIM swap' WHEN 'IRSF' THEN 'Fraude: tráfego IRSF'
                              ELSE 'Fraude: subscrição com identidade usurpada' END,
       'Crítica', NULL, NULL
FROM W_FRAUD f GROUP BY f.CUST_N;
UPDATE W_TICKET SET RESOLVED_TS = NULL WHERE RESOLVED_TS > DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM));

-- SIM swap aftermath: the fraudulent replacement SIM, the victim's call to care,
-- and the legitimate SIM re-issued the next day. (Delete first: this layer can be re-run.)
DELETE FROM W_DEVICE WHERE MOD(DEVICE_N, 10) IN (5, 6);
DELETE FROM W_CONTACT WHERE MOD(CONTACT_N, 10000) = 9999;
INSERT INTO W_DEVICE
SELECT f.LINE_N * 10 + 5, f.LINE_N, 'SIM', NULL, 'USIM 5G',
       SYN_LUHN('8935119' || LPAD((l.LINE_SEQ * 10 + 5)::VARCHAR, 12, '0')),
       '26819' || LPAD(SYN_SLOT(l.LINE_SEQ * 10 + 5, 10000000000)::VARCHAR, 10, '0'),
       f.EVENT_TS::DATE, DATEADD(day, 1, f.EVENT_TS::DATE)
FROM W_FRAUD f JOIN W_LINE l ON l.LINE_N = f.LINE_N WHERE f.FRAUD_TYPE = 'SIM_SWAP'
UNION ALL
SELECT f.LINE_N * 10 + 6, f.LINE_N, 'SIM', NULL, 'USIM 5G',
       SYN_LUHN('8935119' || LPAD((l.LINE_SEQ * 10 + 6)::VARCHAR, 12, '0')),
       '26819' || LPAD(SYN_SLOT(l.LINE_SEQ * 10 + 6, 10000000000)::VARCHAR, 10, '0'),
       DATEADD(day, 1, f.EVENT_TS::DATE), NULL
FROM W_FRAUD f JOIN W_LINE l ON l.LINE_N = f.LINE_N WHERE f.FRAUD_TYPE = 'SIM_SWAP';

UPDATE W_DEVICE d SET REMOVED_DATE = f.EVENT_TS::DATE
FROM W_FRAUD f
WHERE f.FRAUD_TYPE = 'SIM_SWAP' AND d.DEVICE_N = f.LINE_N * 10 + 1;

INSERT INTO W_CONTACT
SELECT f.CUST_N * 10000 + 9999, f.CUST_N, DATEADD(minute, 95, f.EVENT_TS), 'Linha de apoio',
       'Perda de serviço móvel - suspeita de SIM swap'
FROM W_FRAUD f WHERE f.FRAUD_TYPE = 'SIM_SWAP';

-- Credit profile: score at acquisition, refreshed each January, 140 points lower
-- once the customer has had a collection case.
CREATE OR REPLACE TABLE W_CREDIT AS
WITH first_debt AS (SELECT CUST_N, MIN(CASE_START) AS FIRST_CASE FROM W_DUNNING GROUP BY CUST_N),
y AS (SELECT 1 AS K, '2025-01-15'::DATE AS EFFECTIVE UNION ALL SELECT 2, '2026-01-15'::DATE)
SELECT c.CUST_N, 0 AS K, c.ACQ_DATE AS EFFECTIVE_DATE, c.CREDIT_SCORE
FROM W_CUSTOMER c
UNION ALL
SELECT c.CUST_N, y.K, y.EFFECTIVE,
       LEAST(999, GREATEST(150, c.CREDIT_SCORE + ROUND(25 * SYN_N2(c.CUST_N, y.K, 'cs'))
             - IFF(fd.FIRST_CASE < y.EFFECTIVE, 140, 0)))
FROM W_CUSTOMER c
CROSS JOIN y
JOIN W_CUST_LIFE cl ON cl.CUST_N = c.CUST_N
LEFT JOIN first_debt fd ON fd.CUST_N = c.CUST_N
WHERE c.ACQ_DATE < y.EFFECTIVE AND COALESCE(cl.CHURN_DATE, '9999-12-31') > y.EFFECTIVE;

-- Storm and fire contacts: unique IDs, never before the cut they report, only from customers
-- whose access or serving site the event hit, and their tickets close once service is back.
SELECT CASE WHEN COUNT(*) <> COUNT(DISTINCT CONTACT_N) THEN 'CHECK FAILED (engagement): contact IDs repeat'
            WHEN (SELECT COUNT(*) FROM W_EVENT_CONTACT e JOIN W_WEATHER_EVENT w ON w.EVENT_KEY = e.EVENT_KEY
                  WHERE e.CONTACT_TS < w.HIT_FROM) > 0 THEN 'CHECK FAILED (engagement): storm contacts before the storm'
            WHEN (SELECT COUNT(*) FROM W_EVENT_CONTACT e
                  WHERE NOT EXISTS (SELECT 1 FROM W_FIXED_OUTAGE f WHERE f.CUST_N = e.CUST_N AND f.EVENT_KEY = e.EVENT_KEY)
                    AND NOT EXISTS (SELECT 1 FROM W_SITE_OUTAGE o JOIN W_LINE_SITE ls ON ls.SITE_N = o.SITE_N JOIN W_LINE l ON l.LINE_N = ls.LINE_N
                                    WHERE l.CUST_N = e.CUST_N AND o.EVENT_KEY = e.EVENT_KEY)) > 0
              THEN 'CHECK FAILED (engagement): storm contacts from customers the storm did not hit'
            WHEN (SELECT COUNT(*) FROM W_TICKET t JOIN W_EVENT_CONTACT e ON e.CONTACT_N = t.TICKET_N
                  WHERE t.RESOLVED_TS < LEAST(e.DOWN_TO, DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM)))) > 0
              THEN 'CHECK FAILED (engagement): storm tickets closed before the service was back'
            -- Ports: only MEO, NOS and Vodafone serve businesses, Lycamobile sells no fixed
            -- service, nobody ports to or from DIGI before its launch, M2M SIMs never port.
            WHEN (SELECT COUNT(*) FROM W_PORT p JOIN W_CUSTOMER c ON c.CUST_N = p.CUST_N
                  WHERE p.DIRECTION = 'OUT' AND c.IS_BUSINESS AND p.OTHER_OPERATOR NOT IN ('MEO', 'NOS', 'Vodafone')) > 0
              THEN 'CHECK FAILED (engagement): business numbers ported out to an operator without a business offer'
            WHEN (SELECT COUNT(*) FROM W_PORT p JOIN W_LINE l ON l.LINE_N = p.LINE_N
                  WHERE l.COMPONENT = 'M2M_1GB' OR (p.LINE_TYPE = 'FIXED_VOICE' AND p.OTHER_OPERATOR = 'Lycamobile')
                     OR (p.OTHER_OPERATOR = 'DIGI' AND p.PORT_DATE < '2024-11-04')) > 0
              THEN 'CHECK FAILED (engagement): M2M ports, fixed ports with Lycamobile or DIGI ports before its launch'
            -- Digital channels only for customers who could use them that day (02_world_45).
            WHEN (SELECT COUNT(*) FROM W_CONTACT c JOIN W_DIGITAL_ID d ON d.CUST_N = c.CUST_N
                  WHERE (c.CHANNEL = 'App Snow' AND NOT COALESCE(d.APP_FROM <= c.CONTACT_TS::DATE AND c.CONTACT_TS::DATE < COALESCE(d.APP_TO, '9999-12-31'), FALSE))
                     OR (c.CHANNEL = 'Chat' AND NOT COALESCE(d.REG_DATE <= c.CONTACT_TS::DATE AND c.CONTACT_TS::DATE < COALESCE(d.APP_TO, '9999-12-31'), FALSE))
                     OR (c.CHANNEL = 'E-mail' AND NOT d.HAS_EMAIL)
                     OR (c.CHANNEL = 'Loja' AND COALESCE(d.FLOCO_FROM <= c.CONTACT_TS::DATE, FALSE))) > 0
              THEN 'CHECK FAILED (engagement): contacts on a channel the customer could not use that day'
            ELSE 'engagement OK: ' || COUNT(*) || ' contacts; tickets ' || (SELECT COUNT(*) FROM W_TICKET) || '; ports '
                 || (SELECT COUNT(*) FROM W_PORT) || ' (' || (SELECT COUNT_IF(LINE_TYPE = 'FIXED_VOICE') FROM W_PORT) || ' fixed; '
                 || (SELECT COUNT_IF(OTHER_OPERATOR = 'DIGI' AND DIRECTION = 'OUT') FROM W_PORT) || ' to DIGI)'
                 || '; campaign contacts ' || (SELECT COUNT(*) FROM W_CAMPAIGN_TARGET) || '; fraud ' || (SELECT COUNT(*) FROM W_FRAUD)
                 || '; storm and fire contacts ' || (SELECT COUNT(*) FROM W_EVENT_CONTACT) || ' (Kristin complaints-book entries '
                 || (SELECT COUNT(*) FROM W_CONTACT c JOIN W_EVENT_CONTACT e ON e.CONTACT_N = c.CONTACT_N
                     WHERE e.EVENT_KEY = 'STORM_KRISTIN_2026' AND c.CHANNEL = 'Livro de Reclamações') || ')' END
FROM W_CONTACT;
