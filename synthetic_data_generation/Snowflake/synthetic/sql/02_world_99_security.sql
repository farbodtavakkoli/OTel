-- =============================================================================
-- SnowTelco world model, part 9j: security incidents, built last so they can read the
-- outages of 02_world_50 and 02_world_52, the digital accounts of 02_world_96 and the
-- contact centre of 02_world_98. Fraud cases stay in W_FRAUD (02_world_80).
-- * Losses of network integrity notified to ANACOM (Regulamento 303/2019): every real event
--   (storm, fire, the 28 April 2025 blackout) and every outage of a single site whose
--   accesses and duration reach an impact tier (INCIDENT_TIER_*). The initial notification
--   is due within 1 hour, the public notice for tiers I-IV within 4 hours of it, the end of
--   significant impact within 2 hours and the final report within 20 working days.
-- * Attacks: DDoS floods the security operations centre diverts to the scrubbing centre, the
--   evening MEO's network was attacked (14 Sep 2026), phishing and smishing campaigns using
--   the SnowTelco brand, and credential stuffing against the customer area and the app.
-- * Personal data breaches: accounts opened by credential stuffing and the other breaches of
--   PDB_OTHER_PER_MONTH. Customer data are notified to CNPD within 24 hours (Lei 41/2004 art.
--   3.º-A, Regulamento 611/2013), staff data within 72 hours when they carry a risk (RGPD art.
--   33.º), and the people affected are told when the breach may harm them.
-- The rates are estimates (security_rules.csv). Times are Lisbon clock times, moved out of the
-- skipped summer-time hour as 02_world_95 does.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- CNPD, the national supervisory authority for the RGPD (Lei 58/2019 art. 3.º; an independent
-- administrative entity, art. 4.º n.º 1), joins the external organisations of 02_world_89 as
-- number 10. It also receives the breach notifications of Lei 41/2004 art. 3.º-A. A rerun
-- replaces it.
DELETE FROM W_EXT_ORG WHERE ORG_N = 10;
INSERT INTO W_EXT_ORG (ORG_N, ORG_KIND, NAME, LEGAL_NAME, COUNTRY_ISO2, NIPC, SUPPLIES, SINCE_DATE, REF_KEY, DICOFRE, AGREEMENT_TYPE, AGREEMENT_NAME)
SELECT 10, 'AUTORIDADE_CONTROLO', 'CNPD', 'Comissão Nacional de Proteção de Dados', 'PT', NULL,
       'Autoridade de controlo da proteção de dados pessoais', '2005-01-02'::DATE, NULL, NULL, NULL, NULL;

-- Deadlines (network_rules.csv, security_rules.csv) and the estimated rates (security_rules.csv).
CREATE OR REPLACE TABLE W_SEC_PARAM AS
WITH r AS (
  SELECT RULE_CODE, VALUE FROM REF_SECURITY_RULE
  UNION ALL SELECT RULE_CODE, VALUE FROM REF_NETWORK_RULE WHERE RULE_CODE LIKE 'INCIDENT%'
)
SELECT MAX(IFF(RULE_CODE = 'INCIDENT_NOTIFY_ANACOM_HOURS', VALUE, NULL)) AS ANACOM_H,
       MAX(IFF(RULE_CODE = 'INCIDENT_END_NOTICE_HOURS', VALUE, NULL)) AS END_NOTICE_H,
       MAX(IFF(RULE_CODE = 'INCIDENT_FINAL_REPORT_WORKING_DAYS', VALUE, NULL)) AS FINAL_WD,
       MAX(IFF(RULE_CODE = 'INCIDENT_PUBLIC_NOTICE_HOURS', VALUE, NULL)) AS PUBLIC_H,
       MAX(IFF(RULE_CODE = 'INCIDENT_PUBLIC_NOTICE_MIN_TIER', VALUE, NULL)) AS PUBLIC_MAX_TIER,
       MAX(IFF(RULE_CODE = 'PDB_NOTIFY_ECS_HOURS', VALUE, NULL)) AS ECS_H,
       MAX(IFF(RULE_CODE = 'PDB_SECOND_NOTICE_DAYS', VALUE, NULL)) AS SECOND_D,
       MAX(IFF(RULE_CODE = 'PDB_NOTIFY_GDPR_HOURS', VALUE, NULL)) AS GDPR_H,
       MAX(IFF(RULE_CODE = 'NET_NOTIFY_MEDIAN_MINUTES', VALUE, NULL)) AS NET_NOTIFY_MED,
       MAX(IFF(RULE_CODE = 'NET_NOTIFY_LATE_PCT', VALUE, NULL)) / 100 AS NET_LATE,
       MAX(IFF(RULE_CODE = 'NET_PUBLIC_NOTICE_MEDIAN_MINUTES', VALUE, NULL)) AS PUBLIC_MED,
       MAX(IFF(RULE_CODE = 'NET_FINAL_REPORT_MEDIAN_WORKING_DAYS', VALUE, NULL)) AS FINAL_MED,
       MAX(IFF(RULE_CODE = 'DDOS_INCIDENTS_PER_MONTH', VALUE, NULL)) AS DDOS_PM,
       MAX(IFF(RULE_CODE = 'DDOS_PEAK_GBPS_MEDIAN', VALUE, NULL)) AS DDOS_GBPS_MED,
       MAX(IFF(RULE_CODE = 'DDOS_DURATION_MEDIAN_MINUTES', VALUE, NULL)) AS DDOS_DUR_MED,
       MAX(IFF(RULE_CODE = 'DDOS_CUSTOMER_IMPACT_PCT', VALUE, NULL)) / 100 AS DDOS_HIT,
       MAX(IFF(RULE_CODE = 'PHISHING_CAMPAIGNS_PER_MONTH', VALUE, NULL)) AS PHISH_PM,
       MAX(IFF(RULE_CODE = 'PHISHING_TAKEDOWN_MEDIAN_HOURS', VALUE, NULL)) AS PHISH_TAKEDOWN_MED,
       MAX(IFF(RULE_CODE = 'STUFFING_ATTACKS_PER_MONTH', VALUE, NULL)) AS STUFF_PM,
       MAX(IFF(RULE_CODE = 'STUFFING_ATTEMPTS_MEDIAN', VALUE, NULL)) AS STUFF_ATTEMPTS_MED,
       MAX(IFF(RULE_CODE = 'STUFFING_BREACH_PCT', VALUE, NULL)) / 100 AS STUFF_BREACH,
       MAX(IFF(RULE_CODE = 'STUFFING_ACCOUNTS_MEDIAN', VALUE, NULL)) AS STUFF_ACCOUNTS_MED,
       MAX(IFF(RULE_CODE = 'PDB_OTHER_PER_MONTH', VALUE, NULL)) AS PDB_PM,
       MAX(IFF(RULE_CODE = 'PDB_NOTIFY_MEDIAN_HOURS', VALUE, NULL)) AS PDB_NOTIFY_MED,
       MAX(IFF(RULE_CODE = 'PDB_NOTIFY_LATE_PCT', VALUE, NULL)) / 100 AS PDB_LATE
FROM r;

-- The six impact tiers: N accesses or more affected for H hours or more.
CREATE OR REPLACE TABLE W_SEC_TIER AS
SELECT t.TIER, t.ROMAN, a.VALUE AS MIN_ACCESSES, h.VALUE AS MIN_HOURS,
       IFF(h.VALUE < 1, ROUND(60 * h.VALUE)::INT || ' minutos', IFF(h.VALUE = 1, '1 hora', h.VALUE::INT || ' horas')) AS MIN_DURATION
FROM (VALUES (1, 'I'), (2, 'II'), (3, 'III'), (4, 'IV'), (5, 'V'), (6, 'VI')) t (TIER, ROMAN)
JOIN REF_NETWORK_RULE a ON a.RULE_CODE = 'INCIDENT_TIER_' || t.TIER || '_MIN_ACCESSES'
JOIN REF_NETWORK_RULE h ON h.RULE_CODE = 'INCIDENT_TIER_' || t.TIER || '_MIN_HOURS';

-- Office days by their running number (W_CAL.OFFICE_IDX), for deadlines in working days.
CREATE OR REPLACE TABLE W_SEC_OFFICE_DAY AS
SELECT OFFICE_IDX, MIN(D) AS D FROM W_CAL WHERE IS_OFFICE_DAY GROUP BY 1;

-- Every incident, before it gets its number and its timeline. Columns a category does not use
-- stay empty: NOTIFIED_TO is ANACOM for the network, CNPD for personal data breaches.
CREATE OR REPLACE TABLE W_SEC_STAGE (
  CATEGORY VARCHAR, SUBTYPE VARCHAR, SRC_KEY VARCHAR, EVENT_KEY VARCHAR, SITE_N NUMBER(38,0), TARGET_CUST_N NUMBER(38,0), ORG_N NUMBER(38,0),
  STARTED_TS TIMESTAMP_NTZ, DETECTED_TS TIMESTAMP_NTZ, NOTIFIABLE_TS TIMESTAMP_NTZ, TAKEDOWN_REQ_TS TIMESTAMP_NTZ, CUSTOMER_NOTICE_TS TIMESTAMP_NTZ,
  CONTAINED_TS TIMESTAMP_NTZ, ENDED_TS TIMESTAMP_NTZ, REGISTERED_TS TIMESTAMP_NTZ,
  NOTIFIED_TO VARCHAR, NOTIFY_TS TIMESTAMP_NTZ, NOTIFY_LATE BOOLEAN, LATE_REASON VARCHAR,
  PUBLIC_NOTICE_TS TIMESTAMP_NTZ, END_IMPACT_TS TIMESTAMP_NTZ, END_NOTICE_TS TIMESTAMP_NTZ, FINAL_REPORT_TS TIMESTAMP_NTZ, FINAL_DUE_DATE DATE,
  SECOND_NOTICE_TS TIMESTAMP_NTZ, SUBJECTS_NOTIFIED_TS TIMESTAMP_NTZ, CLOSED_TS TIMESTAMP_NTZ,
  DETECTION VARCHAR, TARGET VARCHAR, SYNOPSIS VARCHAR, CAUSE VARCHAR, WEAKNESS VARCHAR, CONTAINMENT VARCHAR,
  ATTACK_VECTOR VARCHAR, ATTACK_DESCRIPTION VARCHAR, ROOT_CAUSE VARCHAR,
  TIER NUMBER(1,0), ACCESSES_AFFECTED NUMBER(38,0), MOBILE_ACCESSES NUMBER(38,0), FIXED_ACCESSES NUMBER(38,0), SITES_AFFECTED NUMBER(38,0),
  ACCESS_HOURS NUMBER(38,0),
  REGIME VARCHAR, IS_DATA_BREACH BOOLEAN, SUBJECTS_AFFECTED NUMBER(38,0), SUBJECT_KIND VARCHAR, DATA_CATEGORIES VARCHAR,
  ATTACK_GBPS NUMBER(8,1), ATTACK_BYTES NUMBER(38,0), ATTACK_PACKETS NUMBER(38,0), PROTOCOL NUMBER(3,0),
  LOGIN_ATTEMPTS NUMBER(38,0), SOURCE_IPS NUMBER(38,0), ACCOUNTS_ACCESSED NUMBER(38,0), REPORTS_RECEIVED NUMBER(38,0), DOMAINS_REMOVED NUMBER(38,0),
  FIN_IMPACT_EUR NUMBER(14,2), ACCESS_LEVEL VARCHAR, IMPACT_C VARCHAR, IMPACT_I VARCHAR, IMPACT_A VARCHAR, IMPACT_OVERALL VARCHAR
);

-- -----------------------------------------------------------------------------
-- Losses of network integrity. A mobile line is down while its home site is down
-- (W_LINE_SITE), a fixed access while its cable is cut (W_FIXED_OUTAGE). A real event is
-- one incident however many sites and days it took; an outage no event caused is an
-- incident of its own.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_SEC_NET_ACCESS AS
SELECT COALESCE(o.EVENT_KEY, 'SITE-' || o.OUTAGE_N) AS INC_KEY, o.EVENT_KEY, IFF(o.EVENT_KEY IS NULL, o.OUTAGE_N, NULL) AS OUTAGE_N,
       o.SITE_N, l.LINE_N, 'MOVEL'::VARCHAR AS ACCESS_KIND, o.DOWN_FROM, o.DOWN_TO
FROM W_SITE_OUTAGE o
JOIN W_LINE_SITE ls ON ls.SITE_N = o.SITE_N AND ls.LINE_TYPE = 'MOBILE'
JOIN W_LINE l ON l.LINE_N = ls.LINE_N AND o.DOWN_FROM::DATE BETWEEN l.START_DATE AND COALESCE(l.END_DATE, '9999-12-31')
UNION ALL
SELECT f.EVENT_KEY, f.EVENT_KEY, NULL, NULL, f.LINE_N, 'FIXO', f.DOWN_FROM, f.DOWN_TO
FROM W_FIXED_OUTAGE f;

INSERT INTO W_SEC_STAGE (CATEGORY, SUBTYPE, SRC_KEY, EVENT_KEY, SITE_N, ORG_N, STARTED_TS, DETECTED_TS, NOTIFIABLE_TS, NOTIFIED_TO, NOTIFY_TS,
  NOTIFY_LATE, LATE_REASON, PUBLIC_NOTICE_TS, END_IMPACT_TS, END_NOTICE_TS, ENDED_TS, FINAL_REPORT_TS, FINAL_DUE_DATE, CLOSED_TS,
  DETECTION, TARGET, SYNOPSIS, CAUSE, WEAKNESS, CONTAINMENT, TIER, ACCESSES_AFFECTED, MOBILE_ACCESSES, FIXED_ACCESSES, SITES_AFFECTED,
  ACCESS_HOURS, FIN_IMPACT_EUR, ACCESS_LEVEL, IMPACT_C, IMPACT_I, IMPACT_A, IMPACT_OVERALL)
WITH t AS (
  SELECT a.INC_KEY, t.TIER, t.MIN_ACCESSES, COUNT_IF(DATEDIFF(minute, a.DOWN_FROM, a.DOWN_TO) >= 60 * t.MIN_HOURS) AS N
  FROM W_SEC_NET_ACCESS a CROSS JOIN W_SEC_TIER t
  GROUP BY 1, 2, 3
), best AS (
  -- The most significant tier the incident reaches; below tier VI it is not notifiable.
  SELECT INC_KEY, MIN(TIER) AS TIER FROM t WHERE N >= MIN_ACCESSES GROUP BY 1
), reach AS (
  -- It becomes notifiable when the N-th access of its tier has been down for the tier's H hours.
  SELECT a.INC_KEY, DATEADD(minute, ROUND(60 * tt.MIN_HOURS)::INT, a.DOWN_FROM) AS AT_TS
  FROM W_SEC_NET_ACCESS a JOIN best ON best.INC_KEY = a.INC_KEY JOIN W_SEC_TIER tt ON tt.TIER = best.TIER
  WHERE DATEDIFF(minute, a.DOWN_FROM, a.DOWN_TO) >= 60 * tt.MIN_HOURS
  QUALIFY ROW_NUMBER() OVER (PARTITION BY a.INC_KEY ORDER BY AT_TS, a.LINE_N) = tt.MIN_ACCESSES
), fin AS (
  -- Significant impact ends when fewer accesses than tier VI's are still down.
  SELECT a.INC_KEY, a.DOWN_TO AS END_TS
  FROM W_SEC_NET_ACCESS a JOIN best ON best.INC_KEY = a.INC_KEY
  QUALIFY ROW_NUMBER() OVER (PARTITION BY a.INC_KEY ORDER BY a.DOWN_TO DESC, a.LINE_N) = (SELECT MIN_ACCESSES FROM W_SEC_TIER WHERE TIER = 6)
), agg AS (
  SELECT a.INC_KEY, ANY_VALUE(a.EVENT_KEY) AS EVENT_KEY, MAX(a.OUTAGE_N) AS OUTAGE_N, MAX(a.SITE_N) AS SITE_N,
         MIN(a.DOWN_FROM) AS STARTED_TS, MAX(a.DOWN_TO) AS RESTORED_TS, COUNT(*) AS ACCESSES,
         COUNT_IF(a.ACCESS_KIND = 'MOVEL') AS MOBILE_ACCESSES, COUNT_IF(a.ACCESS_KIND = 'FIXO') AS FIXED_ACCESSES,
         COUNT(DISTINCT a.SITE_N) AS SITES, ROUND(SUM(DATEDIFF(minute, a.DOWN_FROM, a.DOWN_TO)) / 60) AS ACCESS_HOURS
  FROM W_SEC_NET_ACCESS a JOIN best ON best.INC_KEY = a.INC_KEY
  GROUP BY 1
), cr AS (
  -- What the event cost in art. 129.º credits on the customers' next bills (02_world_70 names it).
  SELECT lb.EVENT_KEY, -SUM(ch.AMOUNT_NET) AS EUR
  FROM W_CHARGE ch
  JOIN W_EVENT_LABEL lb ON lb.LABEL = REGEXP_SUBSTR(ch.DESCRIPTION, ', ([^)]+)\\) - Lei 16/2022', 1, 1, 'e', 1)
  WHERE ch.CHARGE_TYPE = 'CREDITO' AND ch.DESCRIPTION LIKE 'Crédito por indisponibilidade%'
  GROUP BY 1
), prob AS (
  -- The fault behind a single-site outage: its first site alarm.
  SELECT o.OUTAGE_N, MIN_BY(a.SPECIFIC_PROBLEM, a.RAISED) AS PROBLEM
  FROM W_SITE_OUTAGE o
  JOIN agg ON agg.OUTAGE_N = o.OUTAGE_N
  JOIN W_ALARM a ON a.SITE_N = o.SITE_N AND a.SERVICE_AFFECTING AND a.EVENT_KEY IS NULL AND a.CELL_N IS NULL AND NOT a.IS_PLANNED
   AND a.RAISED BETWEEN o.DOWN_FROM AND o.DOWN_TO
  GROUP BY 1
), n AS (
  SELECT agg.*, best.TIER, tr.ROMAN, tr.MIN_ACCESSES, tr.MIN_DURATION, reach.AT_TS AS NOTIFIABLE_TS,
         GREATEST(fin.END_TS, reach.AT_TS) AS END_IMPACT_TS, HASH(agg.INC_KEY) AS K, p.*
  FROM agg
  JOIN best ON best.INC_KEY = agg.INC_KEY
  JOIN W_SEC_TIER tr ON tr.TIER = best.TIER
  JOIN reach ON reach.INC_KEY = agg.INC_KEY
  JOIN fin ON fin.INC_KEY = agg.INC_KEY
  CROSS JOIN W_SEC_PARAM p
  -- Only incidents that reached their tier inside the data window are incidents yet.
  WHERE reach.AT_TS < DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM))
), n2 AS (
  -- The initial notification: within the hour, a few later (NET_NOTIFY_LATE_PCT).
  SELECT n.*, SYN_U(n.K, 'secnl') < n.NET_LATE AS LATE,
         DATEADD(minute, IFF(SYN_U(n.K, 'secnl') < n.NET_LATE, 61 + FLOOR(120 * SYN_U(n.K, 'secnl2')),
                             LEAST(60 * n.ANACOM_H - 1, ROUND(n.NET_NOTIFY_MED * EXP(0.4 * SYN_N(n.K, 'secnn')))))::INT,
                 n.NOTIFIABLE_TS) AS NOTIFY_TS
  FROM n
), n3 AS (
  -- The public notice for tiers I-IV; the end of significant impact, unless the initial
  -- notification already gave it, within 2 hours (median 50 min, est.); the final report
  -- 8 to 20 working days after the end of significant impact (NET_FINAL_REPORT_*).
  SELECT n2.*,
         IFF(n2.TIER <= n2.PUBLIC_MAX_TIER,
             DATEADD(minute, LEAST(60 * n2.PUBLIC_H - 1, ROUND(n2.PUBLIC_MED * EXP(0.5 * SYN_N(n2.K, 'secpn'))))::INT, n2.NOTIFY_TS), NULL) AS PUBLIC_TS,
         IFF(n2.END_IMPACT_TS <= n2.NOTIFY_TS, NULL,
             DATEADD(minute, LEAST(60 * n2.END_NOTICE_H - 1, ROUND(50 * EXP(0.4 * SYN_N(n2.K, 'secen'))))::INT, n2.END_IMPACT_TS)) AS END_NOTICE_TS,
         c.OFFICE_IDX AS IDX0,
         LEAST(n2.FINAL_WD, GREATEST(8, ROUND(n2.FINAL_MED * EXP(0.25 * SYN_N(n2.K, 'secfr'))))) AS WD
  FROM n2 JOIN W_CAL c ON c.D = n2.END_IMPACT_TS::DATE
), n4 AS (
  SELECT n3.*, DATEADD(minute, 600 + FLOOR(480 * SYN_U(n3.K, 'secft'))::INT, fr.D::TIMESTAMP_NTZ) AS FINAL_TS, due.D AS DUE_DATE
  FROM n3
  JOIN W_SEC_OFFICE_DAY fr ON fr.OFFICE_IDX = n3.IDX0 + n3.WD
  JOIN W_SEC_OFFICE_DAY due ON due.OFFICE_IDX = n3.IDX0 + n3.FINAL_WD
)
SELECT 'REDE', IFF(n4.EVENT_KEY IS NULL, 'Falha de um site', 'Evento: ' || lb.LABEL), n4.INC_KEY, n4.EVENT_KEY,
       IFF(n4.EVENT_KEY IS NULL, n4.SITE_N, NULL), NULL,
       n4.STARTED_TS, DATEADD(minute, 1 + FLOOR(3 * SYN_U(n4.K, 'secdt'))::INT, n4.STARTED_TS), n4.NOTIFIABLE_TS, 'ANACOM', n4.NOTIFY_TS,
       n4.LATE, IFF(n4.LATE, 'Notificação inicial após o prazo de 1 hora: incidente confirmado fora de horas', NULL),
       n4.PUBLIC_TS, n4.END_IMPACT_TS, n4.END_NOTICE_TS, n4.RESTORED_TS, n4.FINAL_TS, n4.DUE_DATE, n4.FINAL_TS,
       'Alarmes da rede no centro de operações de rede',
       IFF(n4.EVENT_KEY IS NULL, 'Site rádio ' || s.SITE_CODE, 'Rede de acesso móvel e fixa na área afetada'),
       'Perda de integridade da rede: '
         || IFF(n4.EVENT_KEY IS NULL,
                'site ' || s.SITE_CODE || ' (' || s.MUNICIPALITY || ') fora de serviço durante '
                  || REPLACE(TO_VARCHAR(ROUND(DATEDIFF(minute, n4.STARTED_TS, n4.RESTORED_TS) / 60, 1), 'FM990.0'), '.', ',') || ' h, '
                  || n4.ACCESSES || ' acessos móveis afetados',
                lb.LABEL || ', ' || n4.ACCESSES || ' acessos afetados (' || n4.MOBILE_ACCESSES || ' móveis, ' || n4.FIXED_ACCESSES || ' fixos) em '
                  || n4.SITES || ' sites')
         || '; patamar de impacto ' || n4.ROMAN,
       CASE WHEN n4.EVENT_KEY LIKE 'BLACKOUT%' THEN 'Falha de terceiros: corte geral do fornecimento de energia elétrica'
            WHEN n4.EVENT_KEY LIKE 'FIRE%' THEN 'Fenómeno natural: incêndio rural'
            WHEN n4.EVENT_KEY IS NOT NULL THEN 'Fenómeno natural: tempestade'
            ELSE 'Falha de sistema: ' || LOWER(COALESCE(prob.PROBLEM, 'avaria do equipamento do site')) END,
       CASE WHEN n4.EVENT_KEY LIKE 'BLACKOUT%' THEN 'Sites sem gerador, com baterias de autonomia inferior à duração do corte'
            WHEN n4.EVENT_KEY LIKE 'FIRE%' THEN 'Cabos aéreos e antenas na área ardida'
            WHEN n4.EVENT_KEY IS NOT NULL THEN 'Cabos aéreos expostos à queda de árvores e sites sem gerador'
            ELSE 'Site sem redundância de equipamento ou de transmissão' END,
       IFF(n4.EVENT_KEY IS NULL, 'Reparação do site pela equipa de manutenção',
           'Geradores móveis, reparação de cabos e de sites e reencaminhamento de tráfego'),
       n4.TIER, n4.ACCESSES, n4.MOBILE_ACCESSES, n4.FIXED_ACCESSES, n4.SITES, n4.ACCESS_HOURS, cr.EUR,
       'Sem acesso a dados (perda de disponibilidade)', 'Nenhum', 'Nenhum',
       CASE WHEN n4.TIER <= 2 THEN 'Crítico' WHEN n4.TIER <= 4 THEN 'Elevado' ELSE 'Médio' END,
       CASE WHEN n4.TIER <= 2 THEN 'Crítico' WHEN n4.TIER <= 4 THEN 'Elevado' ELSE 'Médio' END
FROM n4
LEFT JOIN W_EVENT_LABEL lb ON lb.EVENT_KEY = n4.EVENT_KEY
LEFT JOIN W_SITE s ON s.SITE_N = n4.SITE_N
LEFT JOIN cr ON cr.EVENT_KEY = n4.EVENT_KEY
LEFT JOIN prob ON prob.OUTAGE_N = n4.OUTAGE_N;

-- -----------------------------------------------------------------------------
-- DDoS attacks (DDOS_*): one draw per day; most come in the evening, when online gaming peaks
-- (60%, est.). Targets (est.): a business access with a fixed IP 45%, a residential access 30%,
-- SnowTelco's DNS servers 15%, the customer portal and app 10%. NetFlow anomaly detection
-- raises the alarm in 1-3 minutes and the traffic goes to the scrubbing centre 2-8 minutes later
-- (est.); until then an attacked customer's access may be saturated (DDOS_CUSTOMER_IMPACT_PCT).
-- -----------------------------------------------------------------------------
INSERT INTO W_SEC_STAGE (CATEGORY, SUBTYPE, SRC_KEY, TARGET_CUST_N, STARTED_TS, DETECTED_TS, CONTAINED_TS, ENDED_TS, CLOSED_TS,
  DETECTION, TARGET, SYNOPSIS, CAUSE, WEAKNESS, CONTAINMENT, ATTACK_VECTOR, ATTACK_DESCRIPTION, ROOT_CAUSE, ACCESSES_AFFECTED,
  ATTACK_GBPS, ATTACK_BYTES, ATTACK_PACKETS, PROTOCOL, ACCESS_LEVEL, IMPACT_C, IMPACT_I, IMPACT_A, IMPACT_OVERALL)
WITH d AS (
  SELECT w.D, w.DAY_IDX, HASH(w.DAY_IDX, 'ddos') AS K
  FROM W_DAY w CROSS JOIN W_SEC_PARAM p
  WHERE SYN_U(w.DAY_IDX, 'secddos') < p.DDOS_PM * 12 / 365.25
), a AS (
  SELECT d.*, SYN_U(d.K, 'vec') AS UV, SYN_U(d.K, 'tgt') AS UT,
         DATEADD(minute, FLOOR(60 * IFF(SYN_U(d.K, 'h0') < 0.6, 18 + 6 * SYN_U(d.K, 'h1'), 24 * SYN_U(d.K, 'h1')))::INT, d.D::TIMESTAMP_NTZ) AS STARTED_TS,
         1 + FLOOR(3 * SYN_U(d.K, 'det')) AS DET_MIN, 2 + FLOOR(7 * SYN_U(d.K, 'mit')) AS MIT_MIN,
         LEAST(720, GREATEST(15, ROUND(p.DDOS_DUR_MED * EXP(0.8 * SYN_N(d.K, 'dur'))))) AS DUR_MIN,
         LEAST(800, ROUND(p.DDOS_GBPS_MED * EXP(SYN_N(d.K, 'gbps')), 1)) AS GBPS,
         SYN_U(d.K, 'imp') < p.DDOS_HIT AS HIT
  FROM d CROSS JOIN W_SEC_PARAM p
), tgt AS (
  SELECT a.D, b.CUST_N
  FROM a JOIN W_BB_LINE b ON b.START_DATE <= a.D AND COALESCE(b.END_DATE, '9999-12-31') > a.D
   AND IFF(a.UT < 0.45, b.IS_ORGANIZATION AND b.IS_STATIC, NOT b.IS_ORGANIZATION)
   AND SYN_U(b.LINE_N, 'ddtc') < IFF(a.UT < 0.45, 0.02, 0.002)
  WHERE a.UT < 0.75
  QUALIFY ROW_NUMBER() OVER (PARTITION BY a.D ORDER BY SYN_U2(b.LINE_N, a.DAY_IDX, 'ddtp'), b.LINE_N) = 1
), v AS (
  SELECT a.*, t.CUST_N,
         CASE WHEN a.UV < 0.7 THEN 'Inundação UDP por amplificação '
                || CASE FLOOR(5 * SYN_U(a.K, 'amp')) WHEN 0 THEN 'DNS' WHEN 1 THEN 'NTP' WHEN 2 THEN 'CLDAP' WHEN 3 THEN 'SSDP' ELSE 'memcached' END
              WHEN a.UV < 0.9 THEN 'Inundação TCP SYN' ELSE 'Carpet bombing UDP (todo o prefixo do cliente)' END AS VECTOR,
         -- Mean packet size (est.): amplified replies are large, SYN packets small.
         CASE WHEN a.UV < 0.7 THEN 1200 WHEN a.UV < 0.9 THEN 60 ELSE 500 END AS PACKET_BYTES,
         CASE WHEN a.UT < 0.45 THEN 'Acesso de cliente empresarial com IP fixo' WHEN a.UT < 0.75 THEN 'Acesso de cliente residencial'
              WHEN a.UT < 0.9 THEN 'Servidores DNS da SnowTelco' ELSE 'Portal Cliente e App Snow' END AS TARGET,
         a.UT < 0.75 AND a.HIT AS SATURATED
  FROM a LEFT JOIN tgt t ON t.D = a.D
  WHERE a.UT >= 0.75 OR t.CUST_N IS NOT NULL
)
SELECT 'DDOS', IFF(v.UT < 0.75, 'Ataque a cliente', 'Ataque à infraestrutura'), 'DDOS-' || TO_VARCHAR(v.D, 'YYYY-MM-DD'), v.CUST_N,
       v.STARTED_TS, DATEADD(minute, v.DET_MIN, v.STARTED_TS), DATEADD(minute, v.DET_MIN + v.MIT_MIN, v.STARTED_TS),
       DATEADD(minute, v.DUR_MIN, v.STARTED_TS),
       DATEADD(minute, FLOOR(60 * (9 + 9 * SYN_U(v.K, 'cls')))::INT, DATEADD(day, 1, DATEADD(minute, v.DUR_MIN, v.STARTED_TS)::DATE)::TIMESTAMP_NTZ),
       'Deteção de anomalias de tráfego (NetFlow) no backbone IP', v.TARGET,
       'Ataque DDoS de ' || REPLACE(TO_VARCHAR(v.GBPS, 'FM9990.0'), '.', ',') || ' Gbit/s (' || LOWER(v.VECTOR) || ') contra ' || LOWER(v.TARGET)
         || '; tráfego desviado para o centro de limpeza ao fim de ' || (v.DET_MIN + v.MIT_MIN) || ' min'
         || IFF(v.SATURATED, ', com o acesso do cliente saturado até lá', ', sem impacto nos clientes'),
       'Ação maliciosa: ataque de negação de serviço distribuído (DDoS)',
       'Endereço IP público exposto; a mitigação só é ativada depois da deteção',
       'Tráfego desviado para o centro de limpeza; filtragem na origem pedida aos operadores de trânsito',
       v.VECTOR, 'Tráfego de pico de ' || REPLACE(TO_VARCHAR(v.GBPS, 'FM9990.0'), '.', ',') || ' Gbit/s durante ' || v.DUR_MIN || ' min',
       'Ataque externo a partir de uma botnet', IFF(v.SATURATED, 1, 0),
       v.GBPS, ROUND(v.GBPS * 1e9 / 8 * v.DUR_MIN * 60 * 0.5), ROUND(v.GBPS * 1e9 / 8 * v.DUR_MIN * 60 * 0.5 / v.PACKET_BYTES),
       IFF(v.UV >= 0.7 AND v.UV < 0.9, 6, 17),
       'Sem acesso a dados (ataque à disponibilidade)', 'Nenhum', 'Nenhum', IFF(v.SATURATED, 'Médio', 'Baixo'), IFF(v.SATURATED, 'Médio', 'Baixo')
FROM v;

-- The evening of 14 Sep 2026 (REF_EVENT): a mass DDoS attack on MEO's network caused internet
-- failures for several operators' customers (ECO). SnowTelco's network was not attacked: its
-- customers could not reach services hosted on MEO's network until MEO restored them.
INSERT INTO W_SEC_STAGE (CATEGORY, SUBTYPE, SRC_KEY, EVENT_KEY, ORG_N, STARTED_TS, DETECTED_TS, CONTAINED_TS, ENDED_TS, CLOSED_TS,
  DETECTION, TARGET, SYNOPSIS, CAUSE, WEAKNESS, CONTAINMENT, ATTACK_VECTOR, ATTACK_DESCRIPTION, ROOT_CAUSE,
  ACCESS_LEVEL, IMPACT_C, IMPACT_I, IMPACT_A, IMPACT_OVERALL)
SELECT 'DDOS', 'Ataque à rede de outro operador', 'DDOS-' || e.EVENT_KEY, e.EVENT_KEY, m.ORG_N,
       (e.START_DATE || ' ' || e.START_TIME)::TIMESTAMP_NTZ, DATEADD(minute, 12, (e.START_DATE || ' ' || e.START_TIME)::TIMESTAMP_NTZ),
       (e.END_DATE || ' ' || e.END_TIME)::TIMESTAMP_NTZ, (e.END_DATE || ' ' || e.END_TIME)::TIMESTAMP_NTZ,
       DATEADD(hour, 20, (e.END_DATE || ' ' || e.END_TIME)::TIMESTAMP_NTZ),
       'Monitorização do tráfego na interligação com a MEO e contactos de clientes',
       'Tráfego dos clientes SnowTelco para serviços alojados na rede da MEO',
       'Falhas no acesso a serviços alojados na rede da MEO, alvo de um ataque DDoS em massa (14/09/2026, 17:30-21:00); a rede SnowTelco não foi atacada',
       'Falha de terceiros: ataque DDoS à rede de outro operador', 'Dependência de serviços alojados na rede de outro operador',
       'Acompanhamento com a MEO; informação aos clientes na linha de apoio',
       'Ataque DDoS em massa à rede internacional da MEO', 'Degradação do tráfego para destinos na rede da MEO', 'Ataque externo à rede da MEO',
       'Sem acesso a dados (perda de disponibilidade fora da rede SnowTelco)', 'Nenhum', 'Nenhum', 'Baixo', 'Baixo'
FROM REF_EVENT e
JOIN W_EXT_ORG m ON m.ORG_KIND = 'OPERADOR_NACIONAL' AND m.REF_KEY = 'MEO'
WHERE e.EVENT_KEY = 'NETWORK_MEO_DDOS_2026_09_14' AND e.START_DATE <= (SELECT END_DATE FROM W_PARAM);

-- -----------------------------------------------------------------------------
-- Phishing and smishing campaigns using the SnowTelco brand (PHISHING_*). Kinds (est.): SMS of a
-- bill in arrears 55%, an e-mail refund 25%, SMS of points about to expire 20%. Found from
-- customer reports (60%) or brand monitoring (est.) a median 3 hours after the first messages;
-- removal of the fraudulent domains is asked within 15-90 minutes; customers are warned in the
-- app and on the website when 30 or more report the campaign (est.).
-- -----------------------------------------------------------------------------
INSERT INTO W_SEC_STAGE (CATEGORY, SUBTYPE, SRC_KEY, STARTED_TS, DETECTED_TS, TAKEDOWN_REQ_TS, CUSTOMER_NOTICE_TS, CONTAINED_TS, CLOSED_TS,
  DETECTION, TARGET, SYNOPSIS, CAUSE, WEAKNESS, CONTAINMENT, ATTACK_VECTOR, ATTACK_DESCRIPTION, ROOT_CAUSE, REPORTS_RECEIVED, DOMAINS_REMOVED,
  ACCESS_LEVEL, IMPACT_C, IMPACT_I, IMPACT_A, IMPACT_OVERALL)
WITH d AS (
  SELECT w.D, w.DAY_IDX, HASH(w.DAY_IDX, 'phish') AS K
  FROM W_DAY w CROSS JOIN W_SEC_PARAM p
  WHERE SYN_U(w.DAY_IDX, 'secphish') < p.PHISH_PM * 12 / 365.25
), a AS (
  SELECT d.*, SYN_U(d.K, 'kind') AS UK,
         DATEADD(minute, FLOOR(60 * (8 + 13 * SYN_U(d.K, 'h')))::INT, d.D::TIMESTAMP_NTZ) AS STARTED_TS,
         LEAST(2880, GREATEST(20, ROUND(180 * EXP(0.8 * SYN_N(d.K, 'det'))))) AS DET_MIN,
         15 + FLOOR(75 * SYN_U(d.K, 'req')) AS REQ_MIN,
         LEAST(240, GREATEST(2, p.PHISH_TAKEDOWN_MED * EXP(0.7 * SYN_N(d.K, 'tdn')))) AS TAKEDOWN_H,
         GREATEST(1, ROUND(40 * EXP(0.9 * SYN_N(d.K, 'rep')))) AS REPORTS,
         1 + FLOOR(5 * SYN_U(d.K, 'dom')) AS DOMAINS,
         IFF(SYN_U(d.K, 'dm') < 0.6, 'Denúncias de clientes (linha de apoio e endereço de abuso)',
             'Monitorização da marca (domínios semelhantes registados)') AS DETECTION
  FROM d CROSS JOIN W_SEC_PARAM p
)
SELECT 'PHISHING',
       CASE WHEN a.UK < 0.55 THEN 'Smishing: falsa fatura em atraso' WHEN a.UK < 0.8 THEN 'Phishing: falso reembolso por e-mail'
            ELSE 'Smishing: falsos pontos a expirar' END,
       'PHISHING-' || TO_VARCHAR(a.D, 'YYYY-MM-DD'),
       a.STARTED_TS, DATEADD(minute, a.DET_MIN, a.STARTED_TS), DATEADD(minute, a.DET_MIN + a.REQ_MIN, a.STARTED_TS),
       IFF(a.REPORTS >= 30, DATEADD(minute, a.DET_MIN + 60 + FLOOR(180 * SYN_U(a.K, 'ntc'))::INT, a.STARTED_TS), NULL),
       DATEADD(minute, a.DET_MIN + ROUND(60 * a.TAKEDOWN_H)::INT, a.STARTED_TS),
       DATEADD(minute, FLOOR(60 * (9 + 9 * SYN_U(a.K, 'cls')))::INT,
               DATEADD(day, 1, DATEADD(minute, a.DET_MIN + ROUND(60 * a.TAKEDOWN_H)::INT, a.STARTED_TS)::DATE)::TIMESTAMP_NTZ),
       a.DETECTION, 'Clientes SnowTelco (credenciais e dados de pagamento)',
       'Campanha de ' || IFF(a.UK >= 0.55 AND a.UK < 0.8, 'e-mail', 'SMS') || ' com a marca SnowTelco: '
         || CASE WHEN a.UK < 0.55 THEN 'falsa fatura em atraso com ligação para pagamento' WHEN a.UK < 0.8 THEN 'falso reembolso de pagamento em duplicado'
                 ELSE 'falsos pontos SnowTelco a expirar' END
         || '; ' || a.DOMAINS || IFF(a.DOMAINS = 1, ' domínio fraudulento removido, ', ' domínios fraudulentos removidos, ') || a.REPORTS
         || IFF(a.REPORTS = 1, ' denúncia de cliente', ' denúncias de clientes'),
       'Ação maliciosa: utilização fraudulenta da marca SnowTelco', 'Mensagens com a marca em que os clientes confiam; domínios semelhantes livres para registo',
       'Remoção dos domínios fraudulentos pedida aos registos e alojamentos; aviso aos clientes',
       IFF(a.UK >= 0.55 AND a.UK < 0.8, 'E-mail com ligação para sítio falso', 'SMS com ligação para sítio falso'),
       'Sítio falso que imita a área de pagamentos da SnowTelco e recolhe credenciais e dados de cartão', 'Engenharia social (phishing)',
       a.REPORTS, a.DOMAINS, 'Sem acesso aos sistemas da SnowTelco', 'Baixo', 'Nenhum', 'Nenhum', 'Baixo'
FROM a;

-- -----------------------------------------------------------------------------
-- Credential stuffing (STUFFING_*): bots try e-mail and password lists leaked elsewhere against
-- the customer area and the app, half of the attacks at night (est.). The bot rules of the web
-- application firewall flag them in 5-40 minutes and block the sources 10-90 minutes later
-- (est.). When some sign-ins succeed, the accounts' passwords are reset and their sessions ended
-- within 1-4 hours, CNPD is notified (Lei 41/2004 art. 3.º-A) and the holders are told.
-- -----------------------------------------------------------------------------
INSERT INTO W_SEC_STAGE (CATEGORY, SUBTYPE, SRC_KEY, STARTED_TS, DETECTED_TS, CONTAINED_TS, ENDED_TS, REGISTERED_TS, NOTIFIED_TO, NOTIFY_TS,
  NOTIFY_LATE, LATE_REASON, SECOND_NOTICE_TS, SUBJECTS_NOTIFIED_TS, CLOSED_TS, DETECTION, TARGET, SYNOPSIS, CAUSE, WEAKNESS, CONTAINMENT,
  ATTACK_VECTOR, ATTACK_DESCRIPTION, ROOT_CAUSE, REGIME, IS_DATA_BREACH, SUBJECTS_AFFECTED, SUBJECT_KIND, DATA_CATEGORIES,
  LOGIN_ATTEMPTS, SOURCE_IPS, ACCOUNTS_ACCESSED, ACCESS_LEVEL, IMPACT_C, IMPACT_I, IMPACT_A, IMPACT_OVERALL)
WITH d AS (
  SELECT w.D, w.DAY_IDX, HASH(w.DAY_IDX, 'stuff') AS K
  FROM W_DAY w CROSS JOIN W_SEC_PARAM p
  WHERE SYN_U(w.DAY_IDX, 'secstuff') < p.STUFF_PM * 12 / 365.25
), a AS (
  SELECT d.*, p.ECS_H, p.SECOND_D,
         DATEADD(minute, FLOOR(60 * IFF(SYN_U(d.K, 'h0') < 0.5, 6 * SYN_U(d.K, 'h1'), 24 * SYN_U(d.K, 'h1')))::INT, d.D::TIMESTAMP_NTZ) AS STARTED_TS,
         5 + FLOOR(35 * SYN_U(d.K, 'det')) AS DET_MIN, 10 + FLOOR(80 * SYN_U(d.K, 'blk')) AS BLOCK_MIN,
         60 + FLOOR(540 * SYN_U(d.K, 'dur')) AS DUR_MIN,
         LEAST(5000000, ROUND(p.STUFF_ATTEMPTS_MED * EXP(0.8 * SYN_N(d.K, 'att')))) AS ATTEMPTS,
         SYN_U(d.K, 'brc') < p.STUFF_BREACH AS BREACH,
         IFF(SYN_U(d.K, 'brc') < p.STUFF_BREACH, LEAST(400, GREATEST(1, ROUND(p.STUFF_ACCOUNTS_MED * EXP(0.9 * SYN_N(d.K, 'acc'))))), 0) AS ACCOUNTS,
         60 + FLOOR(180 * SYN_U(d.K, 'rst')) AS RESET_MIN,
         SYN_U(d.K, 'late') < p.PDB_LATE AS LATE,
         -- Minutes from detection to the notification to CNPD: within 24 hours, a few late.
         IFF(SYN_U(d.K, 'late') < p.PDB_LATE, 60 * p.ECS_H + 60 + FLOOR(2100 * SYN_U(d.K, 'late2')),
             LEAST(60 * p.ECS_H - 1, ROUND(60 * p.PDB_NOTIFY_MED * EXP(0.6 * SYN_N(d.K, 'ntf'))))) AS NOTIFY_MIN,
         SYN_U(d.K, 'snd') < 0.4 AS TWO_STEP
  FROM d CROSS JOIN W_SEC_PARAM p
), b AS (
  SELECT a.*, GREATEST(50, ROUND(a.ATTEMPTS / (80 * EXP(0.5 * SYN_N(a.K, 'ips'))))) AS IPS,
         DATEADD(minute, a.DET_MIN, a.STARTED_TS) AS DETECTED_TS
  FROM a
)
SELECT 'ACESSO_INDEVIDO', IFF(b.BREACH, 'Credential stuffing com contas acedidas', 'Credential stuffing bloqueado'), 'STUFFING-' || TO_VARCHAR(b.D, 'YYYY-MM-DD'),
       b.STARTED_TS, b.DETECTED_TS,
       IFF(b.BREACH, DATEADD(minute, b.RESET_MIN, b.DETECTED_TS), DATEADD(minute, b.BLOCK_MIN, b.DETECTED_TS)),
       DATEADD(minute, GREATEST(b.DUR_MIN, b.DET_MIN + b.BLOCK_MIN), b.STARTED_TS),
       IFF(b.BREACH, DATEADD(minute, b.RESET_MIN + 60, b.DETECTED_TS), NULL),
       IFF(b.BREACH, 'CNPD', NULL), IFF(b.BREACH, DATEADD(minute, b.NOTIFY_MIN, b.DETECTED_TS), NULL),
       IFF(b.BREACH, b.LATE, NULL),
       IFF(b.BREACH AND b.LATE, 'Notificação após o prazo de 24 horas: análise dos registos de autenticação para identificar as contas acedidas', NULL),
       IFF(b.BREACH AND b.TWO_STEP, DATEADD(minute, b.NOTIFY_MIN + 1440 + FLOOR(1440 * SYN_U(b.K, 'snd2'))::INT, b.DETECTED_TS), NULL),
       IFF(b.BREACH, DATEADD(minute, b.RESET_MIN + 120 + FLOOR(600 * SYN_U(b.K, 'sub'))::INT, b.DETECTED_TS), NULL),
       DATEADD(minute, FLOOR(60 * (9 + 9 * SYN_U(b.K, 'clh')))::INT,
               DATEADD(day, IFF(b.BREACH, 10, 2) + FLOOR(5 * SYN_U(b.K, 'cls'))::INT, b.DETECTED_TS::DATE)::TIMESTAMP_NTZ),
       'Regras de deteção de bots da firewall aplicacional (WAF)', 'Área de cliente e App Snow (autenticação por e-mail e palavra-passe)',
       'Ataque de credential stuffing à área de cliente e à App Snow: ' || b.ATTEMPTS || ' tentativas de autenticação a partir de ' || b.IPS
         || ' endereços IP; ' || IFF(b.BREACH, b.ACCOUNTS || IFF(b.ACCOUNTS = 1, ' conta acedida', ' contas acedidas')
                                      || ' com palavras-passe reutilizadas, repostas e notificadas', 'nenhuma conta acedida'),
       'Ação maliciosa: credenciais divulgadas noutros serviços testadas em massa',
       'Clientes que reutilizam a palavra-passe e não usam verificação em dois passos',
       IFF(b.BREACH, 'Origens bloqueadas, palavras-passe das contas acedidas repostas e sessões terminadas', 'Origens bloqueadas e verificação adicional ativada'),
       'Pedidos de autenticação automatizados a partir de uma botnet', 'Listas de e-mails e palavras-passe obtidas em fugas de dados de outros serviços',
       'Reutilização de palavras-passe', IFF(b.BREACH, 'ePrivacy', NULL), b.BREACH, IFF(b.BREACH, b.ACCOUNTS, NULL), IFF(b.BREACH, 'CLIENTE', NULL),
       IFF(b.BREACH, 'Identificação, contactos, faturas e consumos da área de cliente', NULL),
       b.ATTEMPTS, b.IPS, b.ACCOUNTS,
       IFF(b.BREACH, 'Acesso às contas de cliente (dados pessoais e faturas)', 'Sem acesso a dados'),
       IFF(b.BREACH, IFF(b.ACCOUNTS > 100, 'Elevado', 'Médio'), 'Nenhum'), IFF(b.BREACH, 'Baixo', 'Nenhum'), 'Nenhum',
       IFF(b.BREACH, IFF(b.ACCOUNTS > 100, 'Elevado', 'Médio'), 'Baixo')
FROM b;

-- -----------------------------------------------------------------------------
-- Other personal data breaches (PDB_OTHER_PER_MONTH). Causes (est.; human error first and
-- phishing second, as in CNPD's count for Portugal in 2025): an invoice or letter sent to another
-- customer 30%, an e-mail with customer data to the wrong recipient 20%, a staff mailbox taken
-- over by phishing 15%, staff looking up customers without cause 10%, a stolen unencrypted laptop
-- 8%, the contact-centre subcontractor revealing a customer's data to a third party 9%, staff
-- records sent in error 8%. Customer data: notified to CNPD within 24 hours (every breach); staff
-- data under the RGPD within 72 hours, except breaches unlikely to carry a risk (a few records,
-- half of them, est.), which only go into the register. People affected are told unless the
-- breach is unlikely to harm them (half of the single misdirected invoices, est.).
-- -----------------------------------------------------------------------------
INSERT INTO W_SEC_STAGE (CATEGORY, SUBTYPE, SRC_KEY, ORG_N, STARTED_TS, DETECTED_TS, CONTAINED_TS, REGISTERED_TS, NOTIFIED_TO, NOTIFY_TS,
  NOTIFY_LATE, LATE_REASON, SECOND_NOTICE_TS, SUBJECTS_NOTIFIED_TS, CLOSED_TS, DETECTION, TARGET, SYNOPSIS, CAUSE, WEAKNESS, CONTAINMENT,
  ATTACK_VECTOR, ATTACK_DESCRIPTION, ROOT_CAUSE, REGIME, IS_DATA_BREACH, SUBJECTS_AFFECTED, SUBJECT_KIND, DATA_CATEGORIES,
  ACCESS_LEVEL, IMPACT_C, IMPACT_I, IMPACT_A, IMPACT_OVERALL)
WITH d AS (
  SELECT w.D, w.DAY_IDX, HASH(w.DAY_IDX, 'pdb') AS K
  FROM W_DAY w CROSS JOIN W_SEC_PARAM p
  WHERE SYN_U(w.DAY_IDX, 'secpdb') < p.PDB_PM * 12 / 365.25
), a AS (
  SELECT d.*, p.ECS_H, p.GDPR_H, p.SECOND_D, p.PDB_LATE, p.PDB_NOTIFY_MED,
         CASE WHEN SYN_U(d.K, 'cause') < 0.30 THEN 'FATURA' WHEN SYN_U(d.K, 'cause') < 0.50 THEN 'EMAIL'
              WHEN SYN_U(d.K, 'cause') < 0.65 THEN 'PHISHING' WHEN SYN_U(d.K, 'cause') < 0.75 THEN 'INTERNO'
              WHEN SYN_U(d.K, 'cause') < 0.83 THEN 'PORTATIL' WHEN SYN_U(d.K, 'cause') < 0.92 THEN 'SUBCONTRATANTE' ELSE 'RH' END AS CAUSE,
         DATEADD(minute, FLOOR(60 * (9 + 9 * SYN_U(d.K, 'h')))::INT, d.D::TIMESTAMP_NTZ) AS DETECTED_TS
  FROM d CROSS JOIN W_SEC_PARAM p
), b AS (
  SELECT a.*,
         -- People affected (est.): a misdirected print run reaches many letters (15% of these).
         CASE a.CAUSE WHEN 'FATURA' THEN IFF(SYN_U(a.K, 'run') < 0.15, 20 + FLOOR(780 * SYN_U(a.K, 'n')), 1)
                      WHEN 'EMAIL' THEN LEAST(2000, GREATEST(2, ROUND(120 * EXP(SYN_N(a.K, 'n')))))
                      WHEN 'PHISHING' THEN LEAST(2000, GREATEST(5, ROUND(300 * EXP(0.9 * SYN_N(a.K, 'n')))))
                      WHEN 'INTERNO' THEN 1 + FLOOR(40 * SYN_U(a.K, 'n'))
                      WHEN 'PORTATIL' THEN LEAST(1000, GREATEST(1, ROUND(60 * EXP(0.8 * SYN_N(a.K, 'n')))))
                      WHEN 'SUBCONTRATANTE' THEN 1 + FLOOR(5 * SYN_U(a.K, 'n'))
                      ELSE 5 + FLOOR(295 * SYN_U(a.K, 'n')) END AS SUBJECTS,
         -- Days between the breach and its detection, and hours to contain it (est.).
         CASE a.CAUSE WHEN 'FATURA' THEN 2 + 8 * SYN_U(a.K, 'lag') WHEN 'PHISHING' THEN 1 + 19 * SYN_U(a.K, 'lag')
                      WHEN 'INTERNO' THEN 10 + 110 * SYN_U(a.K, 'lag') WHEN 'SUBCONTRATANTE' THEN 5 * SYN_U(a.K, 'lag')
                      ELSE 2 * SYN_U(a.K, 'lag') END AS LAG_D,
         CASE a.CAUSE WHEN 'FATURA' THEN 24 + 48 * SYN_U(a.K, 'cnt') WHEN 'EMAIL' THEN 1 + 5 * SYN_U(a.K, 'cnt')
                      WHEN 'PHISHING' THEN 1 + 3 * SYN_U(a.K, 'cnt') WHEN 'INTERNO' THEN 2 + 22 * SYN_U(a.K, 'cnt')
                      WHEN 'PORTATIL' THEN 0.5 + 1.5 * SYN_U(a.K, 'cnt') WHEN 'SUBCONTRATANTE' THEN 4 + 44 * SYN_U(a.K, 'cnt')
                      ELSE 1 + 7 * SYN_U(a.K, 'cnt') END AS CONTAIN_H,
         a.CAUSE = 'RH' AS IS_RGPD,
         SYN_U(a.K, 'late') < a.PDB_LATE AS LATE,
         SYN_U(a.K, 'risk') < 0.5 AS LOW_RISK,
         SYN_U(a.K, 'snd') < 0.4 AS TWO_STEP
  FROM a
), c AS (
  SELECT b.*,
         b.IS_RGPD AND b.SUBJECTS <= 10 AND b.LOW_RISK AS REGISTER_ONLY,
         NOT (b.CAUSE = 'FATURA' AND b.SUBJECTS = 1 AND b.LOW_RISK) AND NOT (b.IS_RGPD AND b.SUBJECTS <= 10) AS TELL_SUBJECTS,
         IFF(b.IS_RGPD, b.GDPR_H, b.ECS_H) AS DEADLINE_H,
         IFF(b.LATE, 60 * IFF(b.IS_RGPD, b.GDPR_H, b.ECS_H) + 60 + FLOOR(2100 * SYN_U(b.K, 'late2')),
             LEAST(60 * IFF(b.IS_RGPD, b.GDPR_H, b.ECS_H) - 1,
                   ROUND(60 * IFF(b.IS_RGPD, 30, b.PDB_NOTIFY_MED) * EXP(0.6 * SYN_N(b.K, 'ntf'))))) AS NOTIFY_MIN,
         GREATEST((SELECT START_DATE FROM W_PARAM)::TIMESTAMP_NTZ,
                  DATEADD(minute, -ROUND(1440 * b.LAG_D + 60 * 8 * SYN_U(b.K, 'lagh'))::INT, b.DETECTED_TS)) AS STARTED_TS
  FROM b
)
SELECT 'DADOS_PESSOAIS',
       CASE c.CAUSE WHEN 'FATURA' THEN 'Erro humano: fatura ou carta enviada a outro cliente'
                    WHEN 'EMAIL' THEN 'Erro humano: e-mail com dados de clientes para o destinatário errado'
                    WHEN 'PHISHING' THEN 'Phishing: caixa de correio de colaborador comprometida'
                    WHEN 'INTERNO' THEN 'Acesso indevido de colaborador a dados de clientes'
                    WHEN 'PORTATIL' THEN 'Furto de computador portátil não cifrado'
                    WHEN 'SUBCONTRATANTE' THEN 'Subcontratante: dados de cliente revelados a terceiro no contact center'
                    ELSE 'Erro humano: dados de colaboradores enviados por engano' END,
       'PDB-' || TO_VARCHAR(c.D, 'YYYY-MM-DD'), IFF(c.CAUSE = 'SUBCONTRATANTE', 300, NULL),
       c.STARTED_TS, c.DETECTED_TS, DATEADD(minute, ROUND(60 * c.CONTAIN_H)::INT, c.DETECTED_TS),
       DATEADD(minute, 120 + FLOOR(360 * SYN_U(c.K, 'reg'))::INT, c.DETECTED_TS),
       IFF(c.REGISTER_ONLY, NULL, 'CNPD'), IFF(c.REGISTER_ONLY, NULL, DATEADD(minute, c.NOTIFY_MIN, c.DETECTED_TS)),
       IFF(c.REGISTER_ONLY, NULL, c.LATE),
       IFF(c.LATE AND NOT c.REGISTER_ONLY,
           'Notificação após o prazo de ' || c.DEADLINE_H::INT || ' horas: '
             || CASE c.CAUSE WHEN 'PHISHING' THEN 'análise forense da caixa de correio para apurar os dados expostos'
                             WHEN 'INTERNO' THEN 'análise dos registos de acesso para apurar os clientes consultados'
                             ELSE 'apuramento dos titulares e dos dados afetados' END, NULL),
       IFF(NOT c.IS_RGPD AND c.TWO_STEP, DATEADD(minute, c.NOTIFY_MIN + 1440 + FLOOR(1440 * SYN_U(c.K, 'snd2'))::INT, c.DETECTED_TS), NULL),
       IFF(c.TELL_SUBJECTS, DATEADD(minute, IFF(c.REGISTER_ONLY, 0, c.NOTIFY_MIN) + 720 + FLOOR(3600 * SYN_U(c.K, 'sub'))::INT, c.DETECTED_TS), NULL),
       DATEADD(day, 12 + FLOOR(18 * SYN_U(c.K, 'cls'))::INT, c.DETECTED_TS),
       CASE c.CAUSE WHEN 'FATURA' THEN 'Contacto do cliente que recebeu a fatura de outro' WHEN 'EMAIL' THEN 'Alerta do colaborador que enviou o e-mail'
                    WHEN 'PHISHING' THEN 'Alerta de acessos anómalos ao correio eletrónico' WHEN 'INTERNO' THEN 'Auditoria aos registos de acesso ao CRM'
                    WHEN 'PORTATIL' THEN 'Participação do técnico (furto da viatura)' WHEN 'SUBCONTRATANTE' THEN 'Notificação do subcontratante (Atalaia Contact)'
                    ELSE 'Alerta do colaborador que enviou o ficheiro' END,
       IFF(c.IS_RGPD, 'Dados pessoais de colaboradores', 'Dados pessoais de clientes'),
       CASE c.CAUSE WHEN 'FATURA' THEN 'Erro humano: fatura ou carta enviada a outro cliente'
                    WHEN 'EMAIL' THEN 'Erro humano: e-mail com dados de clientes para o destinatário errado'
                    WHEN 'PHISHING' THEN 'Phishing: caixa de correio de colaborador comprometida'
                    WHEN 'INTERNO' THEN 'Acesso indevido de colaborador a dados de clientes'
                    WHEN 'PORTATIL' THEN 'Furto de computador portátil não cifrado'
                    WHEN 'SUBCONTRATANTE' THEN 'Subcontratante: dados de cliente revelados a terceiro no contact center'
                    ELSE 'Erro humano: dados de colaboradores enviados por engano' END
         || '; ' || c.SUBJECTS || IFF(c.SUBJECTS = 1, ' titular afetado', ' titulares afetados'),
       CASE c.CAUSE WHEN 'PHISHING' THEN 'Engenharia social (phishing)' WHEN 'INTERNO' THEN 'Uso indevido de acessos por colaborador'
                    WHEN 'PORTATIL' THEN 'Furto de equipamento' WHEN 'SUBCONTRATANTE' THEN 'Erro humano no subcontratante' ELSE 'Erro humano' END,
       CASE c.CAUSE WHEN 'FATURA' THEN 'Validação insuficiente das moradas na emissão'
                    WHEN 'EMAIL' THEN 'Envio de dados de clientes por e-mail sem cifra nem validação dos destinatários'
                    WHEN 'PHISHING' THEN 'Caixa de correio sem autenticação multifator' WHEN 'INTERNO' THEN 'Perfis de acesso ao CRM demasiado amplos'
                    WHEN 'PORTATIL' THEN 'Disco do portátil sem cifra' WHEN 'SUBCONTRATANTE' THEN 'Verificação da identidade do interlocutor não cumprida'
                    ELSE 'Envio de ficheiros de recursos humanos por e-mail sem cifra' END,
       CASE c.CAUSE WHEN 'FATURA' THEN 'Documento recuperado ou destruído pelo destinatário' WHEN 'EMAIL' THEN 'Destinatário pediu para eliminar o e-mail'
                    WHEN 'PHISHING' THEN 'Palavra-passe reposta, sessões terminadas e regras de reencaminhamento removidas'
                    WHEN 'INTERNO' THEN 'Acessos do colaborador revogados' WHEN 'PORTATIL' THEN 'Credenciais do técnico revogadas'
                    WHEN 'SUBCONTRATANTE' THEN 'Operador afastado do serviço e procedimento reforçado' ELSE 'Destinatário pediu para eliminar o ficheiro' END,
       CASE c.CAUSE WHEN 'PHISHING' THEN 'E-mail de phishing com falsa página de autenticação' WHEN 'INTERNO' THEN 'Consultas ao CRM sem motivo de serviço'
                    WHEN 'PORTATIL' THEN 'Furto do equipamento' END,
       CASE c.CAUSE WHEN 'PHISHING' THEN 'Credenciais do colaborador recolhidas e usadas para ler a caixa de correio'
                    WHEN 'INTERNO' THEN 'Colaborador consultou fichas de clientes fora das suas tarefas'
                    WHEN 'PORTATIL' THEN 'Computador portátil com dados de instalações furtado da viatura do técnico' END,
       CASE c.CAUSE WHEN 'PHISHING' THEN 'Engenharia social (phishing)' WHEN 'INTERNO' THEN 'Uso indevido de privilégios' WHEN 'PORTATIL' THEN 'Disco sem cifra' END,
       IFF(c.IS_RGPD, 'RGPD', 'ePrivacy'), TRUE, c.SUBJECTS, IFF(c.IS_RGPD, 'COLABORADOR', 'CLIENTE'),
       CASE c.CAUSE WHEN 'FATURA' THEN 'Nome, morada, NIF, consumos e valores faturados' WHEN 'EMAIL' THEN 'Nome, contactos, NIF e serviços contratados'
                    WHEN 'PHISHING' THEN 'Nome, contactos, NIF, IBAN e histórico de contactos' WHEN 'INTERNO' THEN 'Nome, morada, contactos, faturas e registos de chamadas'
                    WHEN 'PORTATIL' THEN 'Nome, morada e dados das instalações' WHEN 'SUBCONTRATANTE' THEN 'Nome, morada e serviços contratados'
                    ELSE 'Nome, NIF, IBAN e remuneração de colaboradores' END,
       CASE WHEN c.CAUSE IN ('PHISHING', 'INTERNO') THEN 'Acesso não autorizado a dados pessoais' WHEN c.CAUSE = 'PORTATIL' THEN 'Perda de controlo sobre dados pessoais'
            ELSE 'Divulgação de dados pessoais a terceiros' END,
       CASE WHEN c.SUBJECTS <= 10 THEN 'Baixo' WHEN c.SUBJECTS <= 500 THEN 'Médio' ELSE 'Elevado' END, 'Nenhum', IFF(c.CAUSE = 'PORTATIL', 'Baixo', 'Nenhum'),
       CASE WHEN c.SUBJECTS <= 10 THEN 'Baixo' WHEN c.SUBJECTS <= 500 THEN 'Médio' ELSE 'Elevado' END
FROM c;

-- Every incident with its number, in the order they were detected.
CREATE OR REPLACE TABLE W_SEC_INCIDENT AS
SELECT ROW_NUMBER() OVER (ORDER BY s.DETECTED_TS, s.CATEGORY, s.SRC_KEY) AS SEC_N, s.*
FROM W_SEC_STAGE s
WHERE s.DETECTED_TS < DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM));

-- The people involved. Customers whose data a breach exposed: customers on the day it happened
-- (any customer, est.). Accounts opened by credential stuffing: registered accounts that sign in
-- with an e-mail and a password. The customer whose access a DDoS attack targeted.
CREATE OR REPLACE TABLE W_SEC_SUBJECT AS
WITH act AS (
  SELECT c.CUST_N, c.ACQ_DATE, l.CHURN_DATE FROM W_CUSTOMER c JOIN W_CUST_LIFE l ON l.CUST_N = c.CUST_N
), n AS (SELECT COUNT(*) AS N FROM act)
SELECT i.SEC_N, a.CUST_N, 'Titular dos dados afetado'::VARCHAR AS ROLE
FROM W_SEC_INCIDENT i CROSS JOIN n
JOIN act a ON a.ACQ_DATE <= i.STARTED_TS::DATE AND COALESCE(a.CHURN_DATE, '9999-12-31') > i.STARTED_TS::DATE
 AND SYN_U2(a.CUST_N, i.SEC_N, 'pdbs') < LEAST(1, GREATEST(70, 4 * i.SUBJECTS_AFFECTED) / n.N)
WHERE i.CATEGORY = 'DADOS_PESSOAIS' AND i.SUBJECT_KIND = 'CLIENTE'
QUALIFY ROW_NUMBER() OVER (PARTITION BY i.SEC_N ORDER BY SYN_U2(a.CUST_N, i.SEC_N, 'pdbo'), a.CUST_N) <= i.SUBJECTS_AFFECTED
UNION ALL
SELECT i.SEC_N, d.CUST_N, 'Titular de conta acedida indevidamente'
FROM W_SEC_INCIDENT i
JOIN W_DIGITAL_ID d ON d.REG_DATE <= i.STARTED_TS::DATE AND d.LOGIN_KIND = 'E-mail' AND COALESCE(d.WEB_TO, '9999-12-31') > i.STARTED_TS::DATE
 AND SYN_U2(d.DIGITAL_N, i.SEC_N, 'css') < 0.002
JOIN act a ON a.CUST_N = d.CUST_N AND a.ACQ_DATE <= i.STARTED_TS::DATE AND COALESCE(a.CHURN_DATE, '9999-12-31') > i.STARTED_TS::DATE
WHERE i.CATEGORY = 'ACESSO_INDEVIDO' AND i.IS_DATA_BREACH
QUALIFY ROW_NUMBER() OVER (PARTITION BY i.SEC_N ORDER BY SYN_U2(d.DIGITAL_N, i.SEC_N, 'cso'), d.CUST_N) <= i.ACCOUNTS_ACCESSED
UNION ALL
SELECT SEC_N, TARGET_CUST_N, 'Cliente alvo do ataque' FROM W_SEC_INCIDENT WHERE TARGET_CUST_N IS NOT NULL;

-- -----------------------------------------------------------------------------
-- The timeline of each incident, in time order. A time in the skipped summer-time hour moves on
-- by an hour (02_world_95) and later steps keep their order; steps after the end of the data
-- have not happened yet.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_SEC_HISTORY AS
WITH h0 AS (
  SELECT SEC_N, 'STARTED' AS STEP, 1 AS ORD, STARTED_TS AS TS,
         CASE CATEGORY WHEN 'REDE' THEN 'Início: primeiros acessos sem serviço' WHEN 'DDOS' THEN IFF(EVENT_KEY IS NULL, 'Início do ataque', 'Início das falhas de acesso a serviços na rede da MEO')
                       WHEN 'PHISHING' THEN 'Início da campanha (primeiras mensagens)' WHEN 'ACESSO_INDEVIDO' THEN 'Início do ataque (tentativas de autenticação em massa)'
                       ELSE 'Ocorrência da violação' END AS DESCRIPTION
  FROM W_SEC_INCIDENT
  UNION ALL SELECT SEC_N, 'DETECTED', 2, DETECTED_TS, 'Deteção: ' || DETECTION FROM W_SEC_INCIDENT
  UNION ALL SELECT i.SEC_N, 'NOTIFIABLE', 3, i.NOTIFIABLE_TS,
                   'Atinge o patamar de impacto ' || t.ROMAN || ' (' || t.MIN_ACCESSES::INT || ' ou mais acessos afetados durante ' || t.MIN_DURATION || ')'
            FROM W_SEC_INCIDENT i JOIN W_SEC_TIER t ON t.TIER = i.TIER
  UNION ALL SELECT SEC_N, 'TAKEDOWN_REQUESTED', 4, TAKEDOWN_REQ_TS, 'Pedido de remoção dos domínios fraudulentos aos registos e alojamentos' FROM W_SEC_INCIDENT
  UNION ALL SELECT SEC_N, 'NOTIFIED', 5, NOTIFY_TS,
                   IFF(NOTIFIED_TO = 'ANACOM', 'Notificação inicial à ANACOM (Regulamento 303/2019)',
                       'Notificação à CNPD (' || IFF(REGIME = 'RGPD', 'RGPD, art. 33.º', 'Lei 41/2004, art. 3.º-A') || ')')
            FROM W_SEC_INCIDENT
  UNION ALL SELECT SEC_N, 'PUBLIC_NOTICE', 6, PUBLIC_NOTICE_TS, 'Informação ao público no sítio da SnowTelco (patamares I a IV)' FROM W_SEC_INCIDENT
  UNION ALL SELECT SEC_N, 'CUSTOMER_NOTICE', 6, CUSTOMER_NOTICE_TS, 'Aviso aos clientes na App Snow e no sítio da SnowTelco' FROM W_SEC_INCIDENT
  UNION ALL SELECT SEC_N, 'CONTAINED', 7, CONTAINED_TS,
                   CASE CATEGORY WHEN 'DDOS' THEN IFF(EVENT_KEY IS NULL, 'Tráfego desviado para o centro de limpeza (mitigação ativa)', 'A MEO repõe o serviço')
                                 WHEN 'PHISHING' THEN 'Último domínio fraudulento removido' ELSE 'Contenção: ' || CONTAINMENT END
            FROM W_SEC_INCIDENT
  UNION ALL SELECT SEC_N, 'REGISTERED', 8, REGISTERED_TS, 'Registo no registo interno de violações de dados pessoais' FROM W_SEC_INCIDENT
  UNION ALL SELECT SEC_N, 'END_IMPACT', 9, END_IMPACT_TS, 'Fim do impacto significativo (menos de 1000 acessos afetados)' FROM W_SEC_INCIDENT
  UNION ALL SELECT SEC_N, 'END_NOTICE', 10, END_NOTICE_TS, 'Notificação do fim do impacto significativo à ANACOM' FROM W_SEC_INCIDENT
  UNION ALL SELECT SEC_N, 'ENDED', 11, ENDED_TS,
                   CASE CATEGORY WHEN 'REDE' THEN 'Serviço reposto em todos os acessos' ELSE 'Fim do ataque' END
            FROM W_SEC_INCIDENT WHERE NOT (CATEGORY = 'DDOS' AND EVENT_KEY IS NOT NULL)
  UNION ALL SELECT SEC_N, 'SECOND_NOTICE', 12, SECOND_NOTICE_TS, 'Segunda notificação à CNPD (informação completa)' FROM W_SEC_INCIDENT
  UNION ALL SELECT SEC_N, 'SUBJECTS_NOTIFIED', 13, SUBJECTS_NOTIFIED_TS, 'Titulares dos dados informados da violação' FROM W_SEC_INCIDENT
  UNION ALL SELECT SEC_N, 'FINAL_REPORT', 14, FINAL_REPORT_TS, 'Notificação final à ANACOM, assinada pelo responsável de segurança' FROM W_SEC_INCIDENT
  UNION ALL SELECT SEC_N, 'CLOSED', 15, CLOSED_TS, 'Incidente fechado' FROM W_SEC_INCIDENT WHERE CATEGORY <> 'REDE'
), h1 AS (
  SELECT h0.*, IFF(g.G0 IS NULL, h0.TS, DATEADD(hour, 1, h0.TS)) AS TS1
  FROM h0 LEFT JOIN W_DST_GAP g ON h0.TS >= g.G0 AND h0.TS < g.G1
  WHERE h0.TS IS NOT NULL
), h2 AS (
  SELECT SEC_N, STEP, ORD, DESCRIPTION, MAX(TS1) OVER (PARTITION BY SEC_N ORDER BY TS, ORD ROWS UNBOUNDED PRECEDING) AS TS
  FROM h1
)
SELECT SEC_N, ROW_NUMBER() OVER (PARTITION BY SEC_N ORDER BY TS, ORD) AS STEP_N, STEP, TS, DESCRIPTION
FROM h2
WHERE TS < DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM));

-- The incidents take their times from the timeline (a step still to come is empty), whether a
-- notification was late from those times, and their status at the end of the data.
CREATE OR REPLACE TABLE W_SEC_INCIDENT AS
WITH h AS (
  SELECT SEC_N,
         MAX(IFF(STEP = 'STARTED', TS, NULL)) AS STARTED_TS, MAX(IFF(STEP = 'DETECTED', TS, NULL)) AS DETECTED_TS,
         MAX(IFF(STEP = 'NOTIFIABLE', TS, NULL)) AS NOTIFIABLE_TS, MAX(IFF(STEP = 'TAKEDOWN_REQUESTED', TS, NULL)) AS TAKEDOWN_REQ_TS,
         MAX(IFF(STEP = 'NOTIFIED', TS, NULL)) AS NOTIFY_TS, MAX(IFF(STEP = 'PUBLIC_NOTICE', TS, NULL)) AS PUBLIC_NOTICE_TS,
         MAX(IFF(STEP = 'CUSTOMER_NOTICE', TS, NULL)) AS CUSTOMER_NOTICE_TS, MAX(IFF(STEP = 'CONTAINED', TS, NULL)) AS CONTAINED_TS,
         MAX(IFF(STEP = 'REGISTERED', TS, NULL)) AS REGISTERED_TS, MAX(IFF(STEP = 'END_IMPACT', TS, NULL)) AS END_IMPACT_TS,
         MAX(IFF(STEP = 'END_NOTICE', TS, NULL)) AS END_NOTICE_TS, MAX(IFF(STEP = 'ENDED', TS, NULL)) AS ENDED_TS,
         MAX(IFF(STEP = 'SECOND_NOTICE', TS, NULL)) AS SECOND_NOTICE_TS, MAX(IFF(STEP = 'SUBJECTS_NOTIFIED', TS, NULL)) AS SUBJECTS_NOTIFIED_TS,
         MAX(IFF(STEP = 'FINAL_REPORT', TS, NULL)) AS FINAL_REPORT_TS, MAX(IFF(STEP = 'CLOSED', TS, NULL)) AS CLOSED_TS0
  FROM W_SEC_HISTORY GROUP BY 1
), j AS (
  SELECT i.* EXCLUDE (STARTED_TS, DETECTED_TS, NOTIFIABLE_TS, TAKEDOWN_REQ_TS, NOTIFY_TS, PUBLIC_NOTICE_TS, CUSTOMER_NOTICE_TS, CONTAINED_TS,
                      REGISTERED_TS, END_IMPACT_TS, END_NOTICE_TS, ENDED_TS, SECOND_NOTICE_TS, SUBJECTS_NOTIFIED_TS, FINAL_REPORT_TS, CLOSED_TS,
                      NOTIFY_LATE, LATE_REASON),
         h.* EXCLUDE (SEC_N, CLOSED_TS0), IFF(i.CATEGORY = 'REDE', h.FINAL_REPORT_TS, h.CLOSED_TS0) AS CLOSED_TS,
         i.LATE_REASON AS LATE_REASON0,
         CASE WHEN i.NOTIFIED_TO = 'ANACOM' THEN DATEADD(minute, ROUND(60 * p.ANACOM_H)::INT, h.NOTIFIABLE_TS)
              WHEN i.NOTIFIED_TO = 'CNPD' THEN DATEADD(hour, IFF(i.REGIME = 'RGPD', p.GDPR_H, p.ECS_H)::INT, h.DETECTED_TS) END AS NOTIFY_DEADLINE_TS
  FROM W_SEC_INCIDENT i JOIN h ON h.SEC_N = i.SEC_N CROSS JOIN W_SEC_PARAM p
)
SELECT j.* EXCLUDE (LATE_REASON0),
       IFF(j.NOTIFY_TS IS NULL, NULL, j.NOTIFY_TS > j.NOTIFY_DEADLINE_TS) AS NOTIFY_LATE,
       IFF(j.NOTIFY_TS > j.NOTIFY_DEADLINE_TS, COALESCE(j.LATE_REASON0, 'Notificação após o prazo'), NULL) AS LATE_REASON,
       CASE WHEN j.CATEGORY = 'REDE' THEN IFF(j.FINAL_REPORT_TS IS NOT NULL, 'Fechado', IFF(j.END_IMPACT_TS IS NOT NULL, 'Aguarda notificação final', 'Em curso'))
            ELSE IFF(j.CLOSED_TS IS NOT NULL, 'Fechado', 'Em investigação') END AS STATUS
FROM j;

-- A notification after its deadline says so in the timeline.
UPDATE W_SEC_HISTORY h SET DESCRIPTION = h.DESCRIPTION || ', fora do prazo'
FROM W_SEC_INCIDENT i WHERE i.SEC_N = h.SEC_N AND h.STEP = 'NOTIFIED' AND i.NOTIFY_LATE;

SELECT CASE
         WHEN (SELECT COUNT(*) FROM W_EXT_ORG WHERE ORG_N = 10 AND ORG_KIND = 'AUTORIDADE_CONTROLO') <> 1
           THEN 'CHECK FAILED (security): CNPD is not among the external organisations'
         WHEN (SELECT COUNT(DISTINCT CATEGORY) FROM W_SEC_INCIDENT) < 5
           THEN 'CHECK FAILED (security): an incident category has no incidents'
         -- Network: a tier, notifiable after it started, the public notice for tiers I-IV within
         -- 4 hours of the initial notification, the end notice within 2 hours, the final report
         -- by its due date.
         WHEN (SELECT COUNT(*) FROM W_SEC_INCIDENT i CROSS JOIN W_SEC_PARAM p WHERE i.CATEGORY = 'REDE'
                AND (i.TIER IS NULL OR i.NOTIFIABLE_TS < i.STARTED_TS OR i.NOTIFY_TS < i.NOTIFIABLE_TS
                     OR (i.TIER <= p.PUBLIC_MAX_TIER AND i.NOTIFY_TS IS NOT NULL AND DATEADD(hour, p.PUBLIC_H, i.NOTIFY_TS) < DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM))
                         AND (i.PUBLIC_NOTICE_TS IS NULL OR i.PUBLIC_NOTICE_TS > DATEADD(hour, p.PUBLIC_H, i.NOTIFY_TS)))
                     OR (i.TIER > p.PUBLIC_MAX_TIER AND i.PUBLIC_NOTICE_TS IS NOT NULL)
                     OR i.END_NOTICE_TS > DATEADD(hour, p.END_NOTICE_H, i.END_IMPACT_TS)
                     OR i.FINAL_REPORT_TS::DATE > i.FINAL_DUE_DATE)) > 0
           THEN 'CHECK FAILED (security): a network incident breaks its tier or notification deadlines'
         WHEN (SELECT COUNT_IF(NOTIFY_LATE) / NULLIF(COUNT(NOTIFY_LATE), 0) FROM W_SEC_INCIDENT) > 0.2
           THEN 'CHECK FAILED (security): over a fifth of the notifications are late'
         -- At most the national totals: ANACOM's tiered and public incidents of 2025, a tenth of
         -- the breaches notified to CNPD in Portugal in 2025.
         WHEN (SELECT COUNT(*) FROM W_SEC_INCIDENT WHERE CATEGORY = 'REDE' AND YEAR(NOTIFIABLE_TS) = 2025)
              > (SELECT VALUE FROM REF_USAGE_BENCHMARK WHERE METRIC = 'incidents_meeting_thresholds' AND PERIOD = '2025')
           OR (SELECT COUNT(*) FROM W_SEC_INCIDENT i CROSS JOIN W_SEC_PARAM p WHERE i.CATEGORY = 'REDE' AND i.TIER <= p.PUBLIC_MAX_TIER AND YEAR(i.NOTIFIABLE_TS) = 2025)
              > (SELECT VALUE FROM REF_USAGE_BENCHMARK WHERE METRIC = 'incidents_public_information' AND PERIOD = '2025')
           OR (SELECT COUNT(*) FROM W_SEC_INCIDENT WHERE NOTIFIED_TO = 'CNPD' AND YEAR(NOTIFY_TS) = 2025)
              > 0.1 * (SELECT VALUE FROM REF_USAGE_BENCHMARK WHERE METRIC = 'cnpd_breach_notifications_total' AND PERIOD = '2025')
           THEN 'CHECK FAILED (security): more incidents than the national totals allow'
         -- Breaches: CNPD's deadline (24 or 72 hours) unless late with a reason, the second
         -- notification within 3 days, every breach in the register, the people affected linked.
         WHEN (SELECT COUNT(*) FROM W_SEC_INCIDENT i CROSS JOIN W_SEC_PARAM p WHERE i.IS_DATA_BREACH
                AND ((i.REGISTERED_TS IS NULL AND i.DETECTED_TS < (SELECT END_DATE FROM W_PARAM)) OR (i.NOTIFY_LATE AND i.LATE_REASON IS NULL)
                     OR (NOT i.NOTIFY_LATE AND i.NOTIFY_TS > DATEADD(hour, IFF(i.REGIME = 'RGPD', p.GDPR_H, p.ECS_H), i.DETECTED_TS))
                     OR i.SECOND_NOTICE_TS > DATEADD(day, p.SECOND_D, i.NOTIFY_TS) OR (i.NOTIFIED_TO IS NULL AND i.REGIME <> 'RGPD'))) > 0
           THEN 'CHECK FAILED (security): a personal data breach breaks its notification rules'
         WHEN (SELECT COUNT(*) FROM W_SEC_INCIDENT i
               LEFT JOIN (SELECT SEC_N, COUNT(*) AS N FROM W_SEC_SUBJECT WHERE ROLE <> 'Cliente alvo do ataque' GROUP BY 1) s ON s.SEC_N = i.SEC_N
               WHERE i.IS_DATA_BREACH AND i.SUBJECT_KIND = 'CLIENTE' AND COALESCE(s.N, 0) <> i.SUBJECTS_AFFECTED) > 0
           THEN 'CHECK FAILED (security): a breach of customer data without exactly its customers linked'
         -- Timelines: in order, never in the skipped summer-time hour, nothing after the data.
         WHEN (SELECT COUNT(*) FROM (SELECT SEC_N, TS, LAG(TS) OVER (PARTITION BY SEC_N ORDER BY STEP_N) AS PREV FROM W_SEC_HISTORY) WHERE TS < PREV) > 0
           OR (SELECT COUNT(*) FROM W_SEC_HISTORY h, W_DST_GAP g WHERE h.TS >= g.G0 AND h.TS < g.G1) > 0
           OR (SELECT MAX(TS) FROM W_SEC_HISTORY) >= DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM))
           THEN 'CHECK FAILED (security): a timeline out of order, in the skipped hour or after the data'
         ELSE 'security OK: ' || COUNT(*) || ' incidents (' || COUNT_IF(CATEGORY = 'REDE') || ' losses of network integrity notified to ANACOM, '
              || COUNT_IF(CATEGORY = 'REDE' AND TIER <= 4) || ' of them public; ' || COUNT_IF(CATEGORY = 'DDOS') || ' DDoS attacks; '
              || COUNT_IF(CATEGORY = 'PHISHING') || ' phishing campaigns; ' || COUNT_IF(CATEGORY = 'ACESSO_INDEVIDO') || ' credential-stuffing attacks; '
              || COUNT_IF(IS_DATA_BREACH) || ' personal data breaches, ' || COUNT_IF(NOTIFIED_TO = 'CNPD') || ' notified to CNPD); '
              || (SELECT COUNT(*) FROM W_SEC_SUBJECT) || ' people involved, ' || (SELECT COUNT(*) FROM W_SEC_HISTORY) || ' timeline steps'
       END
FROM W_SEC_INCIDENT;
