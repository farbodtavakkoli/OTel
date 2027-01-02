-- =============================================================================
-- SnowTelco world model, part 9g: network operations detail (data release V5). What the
-- network operations centre (NOC), the outside-plant, field and logistics teams and the
-- revenue assurance team record about the network and stock the earlier layers built:
-- * the NOC's journal: who acknowledged, assigned, escalated, resolved and closed each service
--   problem (tracking records, TMF656), the operators' notes on the alarms they worked (TMF642
--   alarm comments), and one master problem per real event over the problems it caused;
-- * configurations with versions: OLT firmware and PON profiles, ONT and router firmware with
--   their line and service profiles and Wi-Fi, and each radio cell's PCI, tilt and power;
-- * cable routes in the outside-plant GIS: the ducts, trenches, poles and façades each cable
--   follows, section by section, through MEO's ducts and poles (ORAC, ORAP), E-REDES poles or
--   SnowTelco's own;
-- * the street address of every central office, the cooling unit of every radio site and
--   central office, and when the equipment SnowTelco lends its customers came back;
-- * the transfers and supplier shipments that answered the stock requests of 02_world_87;
-- * remote line tests at installation, on fault tickets and after repairs;
-- * the revenue assurance team, its objectives for the six controls of the semantic layer
--   (semantic/2e_revenue_assurance.sql) and its periodic reviews of them. The cases opened on
--   the controls' findings come after the semantic phase, in the SID load's writeback.
-- Rules and rates are estimates unless a source is given. Times are Lisbon clock times, moved
-- out of the skipped summer-time hour (W_DST_GAP) as 02_world_95 does. Draw labels start 99g_.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- -----------------------------------------------------------------------------
-- A. Master problems: one per real event (storm, fire, the 28 April 2025 blackout) over the
-- site outages and fixed-plant problems it caused; the plant problems are grouped by event
-- and OLT area, or municipality for MEO's copper, as loads/assurance.py groups them. The
-- NOC duty manager (one of six on a 24/7 rota, est.) declares a major incident 10-25 minutes
-- after the event's third problem is raised (est.) and closes it once the post-incident
-- report is approved, 7-21 days after the last service came back (est.).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_NETOPS_MASTER AS
WITH p AS (
  SELECT DATEADD(day, 1, END_DATE)::TIMESTAMP_NTZ AS END_TS FROM W_PARAM
), child AS (
  SELECT EVENT_KEY, DOWN_FROM, DOWN_TO, 'SITE'::VARCHAR AS KIND FROM W_SITE_OUTAGE WHERE EVENT_KEY IS NOT NULL
  UNION ALL
  SELECT f.EVENT_KEY, MIN(f.DOWN_FROM), MAX(f.DOWN_TO), 'FIXED'
  FROM W_FIXED_OUTAGE f JOIN W_LINE_SITE ls ON ls.LINE_N = f.LINE_N
  GROUP BY f.EVENT_KEY, IFF(ls.OLT_N IS NULL, 'COBRE', 'FIBRA'), COALESCE(ls.OLT_N, ls.DICOFRE::NUMBER)
), r AS (
  SELECT c.*, ROW_NUMBER() OVER (PARTITION BY c.EVENT_KEY ORDER BY c.DOWN_FROM, c.KIND, c.DOWN_TO) AS RK,
         COUNT(*) OVER (PARTITION BY c.EVENT_KEY) AS N
  FROM child c
), e AS (
  SELECT EVENT_KEY, HASH(EVENT_KEY, '99g_master') AS K,
         COUNT_IF(KIND = 'SITE') AS SITE_PROBLEMS, COUNT_IF(KIND = 'FIXED') AS FIXED_PROBLEMS,
         MIN(DOWN_FROM) AS FIRST_DOWN, MAX(DOWN_TO) AS LAST_UP, MAX(IFF(RK = LEAST(3, N), DOWN_FROM, NULL)) AS THIRD_DOWN
  FROM r GROUP BY EVENT_KEY
), d AS (
  SELECT e.*, lb.LABEL,
         DATEADD(minute, 10 + FLOOR(16 * SYN_U(e.K, '99g_mdecl'))::INT, e.THIRD_DOWN) AS DECL0,
         DATEADD(day, 7 + FLOOR(15 * SYN_U(e.K, '99g_mclose'))::INT, e.LAST_UP) AS CLOSE0
  FROM e JOIN W_EVENT_LABEL lb ON lb.EVENT_KEY = e.EVENT_KEY
), s AS (
  SELECT d.*, DATEADD(hour, IFF(g1.G0 IS NULL, 0, 1), d.DECL0) AS DECLARED_TS, DATEADD(hour, IFF(g2.G0 IS NULL, 0, 1), d.CLOSE0) AS CLOSE1
  FROM d
  LEFT JOIN W_DST_GAP g1 ON d.DECL0 >= g1.G0 AND d.DECL0 < g1.G1
  LEFT JOIN W_DST_GAP g2 ON d.CLOSE0 >= g2.G0 AND d.CLOSE0 < g2.G1
)
SELECT ROW_NUMBER() OVER (ORDER BY s.FIRST_DOWN, s.EVENT_KEY) AS MASTER_N, s.EVENT_KEY, s.LABEL AS EVENT_LABEL,
       s.SITE_PROBLEMS, s.FIXED_PROBLEMS, s.FIRST_DOWN, s.LAST_UP, s.DECLARED_TS,
       ('SP-' || TO_VARCHAR(s.DECLARED_TS, 'YYYYMMDD') || '-M' || ROW_NUMBER() OVER (ORDER BY s.FIRST_DOWN, s.EVENT_KEY))::VARCHAR AS MASTER_REF,
       ('noc.gestor' || LPAD((1 + FLOOR(6 * SYN_U(s.K, '99g_mgr')))::VARCHAR, 2, '0'))::VARCHAR AS MANAGER_ID,
       IFF(s.LAST_UP < p.END_TS, s.LAST_UP, NULL) AS RESOLVED_TS,
       IFF(s.CLOSE1 < p.END_TS, s.CLOSE1, NULL) AS CLOSED_TS
FROM s CROSS JOIN p;

-- -----------------------------------------------------------------------------
-- B. Tracking records of every service problem (TMF656 trackingRecord: action, user, system,
-- time), from the problem's own times: raised and restored are the outage's, the rest falls
-- between them. Steps after the end of the data are not recorded yet.
-- * Site outages: created by the fault-management correlation from the site's alarms;
--   acknowledged by the NOC operator on duty (24 operators, the alarms' users) 2-12 minutes
--   later on a normal day, 3-23 in a storm or fire and 5-45 in the blackout, when thousands of
--   sites fell at once (est.); assigned 5-30 minutes later to the district's radio maintenance
--   team, or, in the blackout, held until E-REDES brought the grid back; linked to the event's
--   master problem; resolved when the site came back; closed 30 minutes to 6 hours later, once
--   its counters were normal (est.).
-- * Fixed-plant problems: created from the ONTs' loss of signal (fibre) or the wholesale PPP
--   sessions going down (MEO's copper, ADSL); acknowledged 3-25 minutes later (est.); fibre
--   assigned 10-60 minutes later to the outside-plant contractor that took the area's first
--   cable repair work order (02_world_97), copper reported to MEO under its wholesale offer;
--   linked to the master problem; resolved with the last access; closed 1-24 hours later (est.).
-- * Master problems: declared, a situation report two hours later with the problems known by
--   then, resolved with the last service and closed after the post-incident report.
-- No step is shorter than the problem allows: acknowledgement within 40% and assignment
-- within the next 30% of a problem's duration.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_NETOPS_TRACK AS
WITH p AS (
  SELECT DATEADD(day, 1, END_DATE)::TIMESTAMP_NTZ AS END_TS FROM W_PARAM
), so AS (
  SELECT o.OUTAGE_N, o.ORIGIN, o.EVENT_KEY, o.DOWN_FROM, o.DOWN_TO, o.HOURS_DOWN, s.SITE_CODE, s.DISTRICT,
         m.MASTER_REF, m.DECLARED_TS, m.EVENT_LABEL, DATEDIFF(second, o.DOWN_FROM, o.DOWN_TO) AS DUR_S,
         ROUND(60 * CASE o.ORIGIN WHEN 'BG' THEN 2 + 10 * SYN_U(o.OUTAGE_N, '99g_tack')
                                  WHEN 'BLACKOUT' THEN 5 + 40 * SYN_U(o.OUTAGE_N, '99g_tack')
                                  ELSE 3 + 20 * SYN_U(o.OUTAGE_N, '99g_tack') END) AS ACK_S,
         ROUND(60 * (5 + 25 * SYN_U(o.OUTAGE_N, '99g_tasg'))) AS ASG_S
  FROM W_SITE_OUTAGE o
  JOIN W_SITE s ON s.SITE_N = o.SITE_N
  LEFT JOIN W_NETOPS_MASTER m ON m.EVENT_KEY = o.EVENT_KEY
), sot AS (
  SELECT so.*, DATEADD(second, LEAST(so.ACK_S, 0.4 * so.DUR_S)::INT, so.DOWN_FROM) AS ACK_TS FROM so
), site_steps AS (
  SELECT 'SITE'::VARCHAR AS PROBLEM_KIND, OUTAGE_N, NULL::VARCHAR AS EVENT_KEY, NULL::VARCHAR AS AREA_KIND, NULL::NUMBER(38,0) AS AREA_N,
         1 AS STEP, DOWN_FROM AS TS0, 'correlacao.automatica'::VARCHAR AS USER_ID, 'NOC-FM'::VARCHAR AS SYSTEM_ID,
         ('Criado: problema aberto automaticamente a partir dos alarmes do site ' || SITE_CODE)::VARCHAR AS DESCRIPTION
  FROM sot
  UNION ALL
  SELECT 'SITE', OUTAGE_N, NULL, NULL, NULL, 2, ACK_TS,
         'noc.operador' || LPAD(FLOOR(24 * SYN_U(OUTAGE_N, '99g_top1'))::VARCHAR, 2, '0'), 'NOC-SPM', 'Reconhecido pelo operador de serviço do NOC'
  FROM sot
  UNION ALL
  SELECT 'SITE', OUTAGE_N, NULL, NULL, NULL, 3, DATEADD(second, LEAST(ASG_S, 0.3 * DUR_S)::INT, ACK_TS),
         'noc.operador' || LPAD(FLOOR(24 * SYN_U(OUTAGE_N, '99g_top1'))::VARCHAR, 2, '0'), 'NOC-SPM',
         IFF(ORIGIN = 'BLACKOUT', 'Em espera: falha geral da rede elétrica; reposição dependente da E-REDES',
             'Atribuído à equipa de manutenção de rádio de ' || DISTRICT || COALESCE(' (' || EVENT_LABEL || ')', ''))
  FROM sot
  UNION ALL
  SELECT 'SITE', OUTAGE_N, NULL, NULL, NULL, 4,
         DATEADD(minute, 1 + FLOOR(9 * SYN_U(OUTAGE_N, '99g_tlnk'))::INT, GREATEST(ACK_TS, DECLARED_TS)),
         'noc.operador' || LPAD(FLOOR(24 * SYN_U(OUTAGE_N, '99g_top1'))::VARCHAR, 2, '0'), 'NOC-SPM',
         'Associado ao problema principal ' || MASTER_REF || ' (' || EVENT_LABEL || ')'
  FROM sot WHERE MASTER_REF IS NOT NULL
  UNION ALL
  SELECT 'SITE', OUTAGE_N, NULL, NULL, NULL, 5, DOWN_TO,
         'noc.operador' || LPAD(FLOOR(24 * SYN_U(OUTAGE_N, '99g_top2'))::VARCHAR, 2, '0'), 'NOC-SPM',
         'Resolvido: serviço reposto no site ' || SITE_CODE || ' após ' || REPLACE(TO_VARCHAR(ROUND(HOURS_DOWN, 1)), '.', ',') || ' h'
  FROM sot
  UNION ALL
  SELECT 'SITE', OUTAGE_N, NULL, NULL, NULL, 6, DATEADD(minute, 30 + FLOOR(331 * SYN_U(OUTAGE_N, '99g_tcls'))::INT, DOWN_TO),
         'noc.operador' || LPAD(FLOOR(24 * SYN_U(OUTAGE_N, '99g_top2'))::VARCHAR, 2, '0'), 'NOC-SPM',
         'Fechado: indicadores do site normais após a reposição'
  FROM sot
), fp AS (
  SELECT f.EVENT_KEY, IFF(ls.OLT_N IS NULL, 'COBRE', 'FIBRA')::VARCHAR AS AREA_KIND, COALESCE(ls.OLT_N, ls.DICOFRE::NUMBER) AS AREA_N,
         MIN(f.DOWN_FROM) AS DOWN_FROM, MAX(f.DOWN_TO) AS DOWN_TO
  FROM W_FIXED_OUTAGE f JOIN W_LINE_SITE ls ON ls.LINE_N = f.LINE_N
  GROUP BY 1, 2, 3
), fp_cable AS (
  SELECT DISTINCT f.EVENT_KEY, ls.OLT_N AS AREA_N, f.CABLE_N
  FROM W_FIXED_OUTAGE f JOIN W_LINE_SITE ls ON ls.LINE_N = f.LINE_N
  WHERE ls.OLT_N IS NOT NULL AND f.CABLE_N IS NOT NULL
), fp_repair AS (
  -- the contractor of the first cable repair work order on the area's cut cables
  SELECT c.EVENT_KEY, c.AREA_N, w.CONTRACTOR_N
  FROM fp_cable c
  JOIN fp ON fp.EVENT_KEY = c.EVENT_KEY AND fp.AREA_KIND = 'FIBRA' AND fp.AREA_N = c.AREA_N
  JOIN W_NETWORK_WORK_ORDER w ON w.KIND = 'REPARACAO_CABO' AND w.CABLE_N = c.CABLE_N
   AND w.START_TS >= fp.DOWN_FROM AND w.START_TS <= fp.DOWN_TO
  QUALIFY ROW_NUMBER() OVER (PARTITION BY c.EVENT_KEY, c.AREA_N ORDER BY w.START_TS, w.NWO_N) = 1
), fpx AS (
  SELECT fp.*, HASH(fp.EVENT_KEY, fp.AREA_KIND, fp.AREA_N) AS K, DATEDIFF(second, fp.DOWN_FROM, fp.DOWN_TO) AS DUR_S,
         o.OLT_CODE, mu.MUNICIPALITY, m.MASTER_REF, m.DECLARED_TS, m.EVENT_LABEL,
         COALESCE(ct.NAME, cd.NAME) AS CONTRACTOR
  FROM fp
  LEFT JOIN W_OLT o ON fp.AREA_KIND = 'FIBRA' AND o.OLT_N = fp.AREA_N
  JOIN W_MUNI mu ON mu.DICOFRE = IFF(fp.AREA_KIND = 'FIBRA', o.DICOFRE, LPAD(fp.AREA_N::VARCHAR, 4, '0'))
  LEFT JOIN W_NETOPS_MASTER m ON m.EVENT_KEY = fp.EVENT_KEY
  LEFT JOIN fp_repair r ON r.EVENT_KEY = fp.EVENT_KEY AND fp.AREA_KIND = 'FIBRA' AND r.AREA_N = fp.AREA_N
  LEFT JOIN W_CONTRACTOR ct ON ct.CONTRACTOR_N = r.CONTRACTOR_N
  LEFT JOIN (SELECT cdi.DISTRICT, MIN_BY(c2.NAME, c2.CONTRACTOR_N) AS NAME
             FROM W_CONTRACTOR_DISTRICT cdi JOIN W_CONTRACTOR c2 ON c2.CONTRACTOR_N = cdi.CONTRACTOR_N GROUP BY 1) cd
         ON cd.DISTRICT = mu.DISTRICT
), fpt AS (
  SELECT fpx.*, DATEADD(second, LEAST(ROUND(60 * (3 + 22 * SYN_U(K, '99g_fack'))), 0.4 * DUR_S)::INT, DOWN_FROM) AS ACK_TS FROM fpx
), fixed_steps AS (
  SELECT 'FIXED'::VARCHAR AS PROBLEM_KIND, NULL::NUMBER(38,0) AS OUTAGE_N, EVENT_KEY, AREA_KIND, AREA_N, 1 AS STEP, DOWN_FROM AS TS0,
         'correlacao.automatica'::VARCHAR AS USER_ID, 'NOC-FM'::VARCHAR AS SYSTEM_ID,
         IFF(AREA_KIND = 'FIBRA', 'Criado: perda de sinal (LOS) nos ONT da área do ' || OLT_CODE || ' (' || MUNICIPALITY || ')',
             'Criado: sessões PPP do acesso grossista ADSL em baixo em ' || MUNICIPALITY)::VARCHAR AS DESCRIPTION
  FROM fpt
  UNION ALL
  SELECT 'FIXED', NULL, EVENT_KEY, AREA_KIND, AREA_N, 2, ACK_TS,
         'noc.operador' || LPAD(FLOOR(24 * SYN_U(K, '99g_fop1'))::VARCHAR, 2, '0'), 'NOC-SPM', 'Reconhecido pelo operador de serviço do NOC'
  FROM fpt
  UNION ALL
  SELECT 'FIXED', NULL, EVENT_KEY, AREA_KIND, AREA_N, 3,
         DATEADD(second, LEAST(ROUND(60 * IFF(AREA_KIND = 'FIBRA', 10 + 50 * SYN_U(K, '99g_fasg'), 10 + 30 * SYN_U(K, '99g_fasg'))), 0.3 * DUR_S)::INT, ACK_TS),
         'noc.operador' || LPAD(FLOOR(24 * SYN_U(K, '99g_fop1'))::VARCHAR, 2, '0'), 'NOC-SPM',
         IFF(AREA_KIND = 'FIBRA', 'Atribuído à equipa de rede externa ' || CONTRACTOR || ' (reparação de cabos)',
             'Avaria em massa reportada à MEO (oferta grossista de acesso): pedido de reparação aberto')
  FROM fpt
  UNION ALL
  SELECT 'FIXED', NULL, EVENT_KEY, AREA_KIND, AREA_N, 4,
         DATEADD(minute, 1 + FLOOR(9 * SYN_U(K, '99g_flnk'))::INT, GREATEST(ACK_TS, DECLARED_TS)),
         'noc.operador' || LPAD(FLOOR(24 * SYN_U(K, '99g_fop1'))::VARCHAR, 2, '0'), 'NOC-SPM',
         'Associado ao problema principal ' || MASTER_REF || ' (' || EVENT_LABEL || ')'
  FROM fpt WHERE MASTER_REF IS NOT NULL
  UNION ALL
  SELECT 'FIXED', NULL, EVENT_KEY, AREA_KIND, AREA_N, 5, DOWN_TO,
         'noc.operador' || LPAD(FLOOR(24 * SYN_U(K, '99g_fop2'))::VARCHAR, 2, '0'), 'NOC-SPM',
         IFF(AREA_KIND = 'FIBRA', 'Resolvido: cabos reparados e todos os acessos da área repostos',
             'Resolvido: a MEO informou a reposição da rede de cobre; acessos ADSL repostos')
  FROM fpt
  UNION ALL
  SELECT 'FIXED', NULL, EVENT_KEY, AREA_KIND, AREA_N, 6, DATEADD(minute, 60 + FLOOR(1381 * SYN_U(K, '99g_fcls'))::INT, DOWN_TO),
         'noc.operador' || LPAD(FLOOR(24 * SYN_U(K, '99g_fop2'))::VARCHAR, 2, '0'), 'NOC-SPM',
         'Fechado: acessos estáveis após a reparação'
  FROM fpt
), mk AS (
  -- problems known two hours after the declaration, for its situation report
  SELECT m.MASTER_N,
         COUNT_IF(c.KIND = 'SITE') AS SITES_2H, COUNT_IF(c.KIND = 'FIXED') AS FIXED_2H
  FROM W_NETOPS_MASTER m
  JOIN (SELECT EVENT_KEY, DOWN_FROM, 'SITE' AS KIND FROM W_SITE_OUTAGE WHERE EVENT_KEY IS NOT NULL
        UNION ALL SELECT EVENT_KEY, DOWN_FROM, 'FIXED' FROM fp) c
    ON c.EVENT_KEY = m.EVENT_KEY AND c.DOWN_FROM <= DATEADD(hour, 2, m.DECLARED_TS)
  GROUP BY m.MASTER_N
), master_steps AS (
  SELECT 'MASTER'::VARCHAR AS PROBLEM_KIND, NULL::NUMBER(38,0) AS OUTAGE_N, m.EVENT_KEY, NULL::VARCHAR AS AREA_KIND, NULL::NUMBER(38,0) AS AREA_N,
         1 AS STEP, m.DECLARED_TS AS TS0, m.MANAGER_ID AS USER_ID, 'NOC-SPM'::VARCHAR AS SYSTEM_ID,
         ('Declarado incidente maior: ' || m.EVENT_LABEL || '; gestor do incidente ' || m.MANAGER_ID)::VARCHAR AS DESCRIPTION
  FROM W_NETOPS_MASTER m
  UNION ALL
  SELECT 'MASTER', NULL, m.EVENT_KEY, NULL, NULL, 2, DATEADD(hour, 2, m.DECLARED_TS), m.MANAGER_ID, 'NOC-SPM',
         'Ponto de situação: ' || k.SITES_2H || ' sites e ' || k.FIXED_2H || ' áreas da rede fixa afetados até agora'
  FROM W_NETOPS_MASTER m JOIN mk k ON k.MASTER_N = m.MASTER_N
  WHERE DATEADD(hour, 2, m.DECLARED_TS) < m.LAST_UP
  UNION ALL
  SELECT 'MASTER', NULL, m.EVENT_KEY, NULL, NULL, 3, m.LAST_UP, m.MANAGER_ID, 'NOC-SPM',
         'Resolvido: último serviço reposto (' || m.SITE_PROBLEMS || ' sites e ' || m.FIXED_PROBLEMS || ' áreas da rede fixa afetados)'
  FROM W_NETOPS_MASTER m
  UNION ALL
  SELECT 'MASTER', NULL, m.EVENT_KEY, NULL, NULL, 4, m.CLOSED_TS, m.MANAGER_ID, 'NOC-SPM', 'Fechado: relatório pós-incidente aprovado'
  FROM W_NETOPS_MASTER m WHERE m.CLOSED_TS IS NOT NULL
), steps AS (
  SELECT * FROM site_steps UNION ALL SELECT * FROM fixed_steps UNION ALL SELECT * FROM master_steps
), shifted AS (
  SELECT st.*, DATEADD(hour, IFF(g.G0 IS NULL, 0, 1), st.TS0) AS TS
  FROM steps st LEFT JOIN W_DST_GAP g ON st.TS0 >= g.G0 AND st.TS0 < g.G1
)
SELECT ROW_NUMBER() OVER (ORDER BY x.PROBLEM_KIND, COALESCE(x.OUTAGE_N, 0), COALESCE(x.EVENT_KEY, ''), COALESCE(x.AREA_KIND, ''),
                                   COALESCE(x.AREA_N, 0), x.TS, x.STEP) AS TRACK_N,
       x.PROBLEM_KIND, x.OUTAGE_N, x.EVENT_KEY, x.AREA_KIND, x.AREA_N,
       ROW_NUMBER() OVER (PARTITION BY x.PROBLEM_KIND, x.OUTAGE_N, x.EVENT_KEY, x.AREA_KIND, x.AREA_N ORDER BY x.TS, x.STEP) AS K,
       x.STEP, x.TS, x.USER_ID, x.SYSTEM_ID, x.DESCRIPTION
FROM shifted x CROSS JOIN p
WHERE x.TS < p.END_TS;

-- -----------------------------------------------------------------------------
-- C. Operators' notes on the alarms they worked (TMF642 comments). An operator acknowledges
-- every critical and major alarm (loads/assurance.py: user noc.operador + ALARM_N mod 24,
-- 3-27 minutes after it was raised) and writes a first note 1-6 minutes later: what the alarm
-- means and what was done first; an alarm that cleared before then gets a note that it was
-- transient. An alarm still raised after two hours gets a second note when it clears: the
-- cause found and the repair, by the operator who cleared it (the alarm's clearing user, or
-- the one who acknowledged it). The wording follows the NOC's standard repair actions per
-- cause (the alarms' PROPOSED_REPAIR_ACTIONS) (est.).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_NETOPS_ALARM_NOTE AS
WITH p AS (
  SELECT DATEADD(day, 1, END_DATE)::TIMESTAMP_NTZ AS END_TS FROM W_PARAM
), a AS (
  SELECT a.ALARM_N, a.ORIGIN, a.RAISED, a.CLEARED, a.SPECIFIC_PROBLEM, a.SEVERITY, a.EVENT_KEY,
         s.SITE_CODE, s.HAS_GENERATOR, s.BATTERY_HOURS, s.RAN_VENDOR, lb.LABEL,
         DATEADD(minute, 3 + MOD(a.ALARM_N, 25), a.RAISED) AS ACK_TS,
         'noc.operador' || LPAD(MOD(a.ALARM_N, 24)::VARCHAR, 2, '0') AS ACK_USER,
         IFF(MOD(a.ALARM_N, 3) = 0, 'noc.operador' || LPAD(MOD(a.ALARM_N * 7, 24)::VARCHAR, 2, '0'), NULL) AS CLEAR_USER,
         DATEADD(minute, 1 + FLOOR(6 * SYN_U(a.ALARM_N, '99g_note1'))::INT, DATEADD(minute, 3 + MOD(a.ALARM_N, 25), a.RAISED)) AS NOTE1_TS
  FROM W_ALARM a
  JOIN W_SITE s ON s.SITE_N = a.SITE_N
  LEFT JOIN W_EVENT_LABEL lb ON lb.EVENT_KEY = a.EVENT_KEY
  WHERE NOT a.IS_PLANNED AND a.SEVERITY IN ('critical', 'major')
), n AS (
  SELECT ALARM_N, 1 AS K, NOTE1_TS AS TS0, ACK_USER AS USER_ID,
         CASE WHEN NOTE1_TS >= CLEARED THEN 'Alarme limpo antes da análise (falha transitória): sem intervenção'
              ELSE CASE SPECIFIC_PROBLEM
                WHEN 'Perda de sinal na ligação de transmissão' THEN
                  IFF(EVENT_KEY IS NULL, 'Sem transmissão para o site ' || SITE_CODE || ': a verificar a ligação de backhaul com a equipa de transmissão',
                      'Sem transmissão (' || LABEL || '): provável dano no cabo ou no feixe hertziano; equipa de transmissão acionada')
                WHEN 'VSWR elevado na antena' THEN 'VSWR elevado: pedida verificação dos conectores e da cablagem da antena'
                WHEN 'Falha de unidade de rádio (RRU)' THEN 'Falha de RRU: reinício remoto da unidade em curso'
                WHEN 'Célula indisponível' THEN 'Célula indisponível: reinício remoto pedido ao centro de gestão ' || RAN_VENDOR
                WHEN 'Falha na fonte de alimentação' THEN 'Retificador em falha e site em baterias: pedida intervenção da equipa de energia'
                WHEN 'Falha de alimentação da rede elétrica (apagão)' THEN
                  'Apagão geral da rede elétrica: site em baterias' || IFF(HAS_GENERATOR, ', gerador fixo a arrancar',
                      ', sem gerador (autonomia das baterias de cerca de ' || REPLACE(TO_VARCHAR(ROUND(BATTERY_HOURS, 1)), '.', ',') || ' h)')
                WHEN 'Site fora de serviço: baterias esgotadas' THEN
                  IFF(ORIGIN = 'BLACKOUT', 'Site sem serviço: baterias esgotadas durante o apagão; aguarda a reposição da rede elétrica',
                      'Site sem serviço (' || LABEL || '): baterias esgotadas; pedido gerador móvel')
                WHEN 'Falha de alimentação da rede elétrica' THEN
                  'Falha da rede elétrica (' || LABEL || '): site em baterias' || IFF(HAS_GENERATOR, ', gerador fixo em funcionamento', '')
                WHEN 'Antenas danificadas pelo vento (estrutura afetada)' THEN 'Antenas danificadas pelo vento (' || LABEL || '): site sem serviço até à inspeção da estrutura'
                WHEN 'Antenas e cablagem danificadas pelo fogo' THEN 'Antenas e cablagem danificadas pelo fogo (' || LABEL || '): site sem serviço até à substituição'
                WHEN 'Temperatura elevada no armário' THEN 'Temperatura elevada no armário com o ' || LABEL || ' nas proximidades: a acompanhar'
                WHEN 'Unidade de rádio sem resposta' THEN 'Unidade de rádio sem resposta: reinício remoto pedido'
                WHEN 'Perda de sincronismo' THEN 'Perda de sincronismo: a verificar a referência GNSS do nó'
                WHEN 'Reinício de célula por falha de software' THEN 'Reinício da célula por falha de software: registos recolhidos para o fornecedor (' || RAN_VENDOR || ')'
                WHEN 'Falha da placa de banda base' THEN 'Falha da placa de banda base sem recuperação remota: enviada equipa de manutenção'
                ELSE 'Alarme em análise pelo NOC' END END AS NOTE
  FROM a
  UNION ALL
  SELECT ALARM_N, 2, DATEADD(minute, 1 + FLOOR(10 * SYN_U(ALARM_N, '99g_note2'))::INT, CLEARED), COALESCE(CLEAR_USER, ACK_USER),
         CASE SPECIFIC_PROBLEM
           WHEN 'Perda de sinal na ligação de transmissão' THEN
             IFF(EVENT_KEY IS NULL, 'Transmissão reposta após intervenção no equipamento de transmissão do site', 'Transmissão reposta após a reparação do cabo ou do feixe danificado')
           WHEN 'VSWR elevado na antena' THEN 'Conectores reapertados e jumper substituído: VSWR normal'
           WHEN 'Falha de unidade de rádio (RRU)' THEN 'RRU substituída pela equipa de manutenção'
           WHEN 'Célula indisponível' THEN 'Célula reposta após intervenção no local'
           WHEN 'Falha na fonte de alimentação' THEN 'Módulo retificador substituído: alimentação normal'
           WHEN 'Falha de alimentação da rede elétrica (apagão)' THEN 'Rede elétrica reposta pela E-REDES: baterias em recarga'
           WHEN 'Site fora de serviço: baterias esgotadas' THEN
             IFF(ORIGIN = 'BLACKOUT', 'Site reposto com o regresso da rede elétrica', 'Site reposto com energia da rede ou gerador móvel')
           WHEN 'Falha de alimentação da rede elétrica' THEN 'Energia da rede reposta'
           WHEN 'Antenas danificadas pelo vento (estrutura afetada)' THEN 'Antenas substituídas e realinhadas: site em serviço'
           WHEN 'Antenas e cablagem danificadas pelo fogo' THEN 'Antenas e cablagem substituídas: site em serviço'
           WHEN 'Temperatura elevada no armário' THEN 'Temperatura normal no armário'
           WHEN 'Unidade de rádio sem resposta' THEN 'Unidade de rádio substituída'
           WHEN 'Perda de sincronismo' THEN 'Sincronismo GNSS recuperado'
           WHEN 'Reinício de célula por falha de software' THEN 'Célula estável após correção de software do fornecedor'
           WHEN 'Falha da placa de banda base' THEN 'Placa de banda base substituída'
           ELSE 'Alarme limpo' END
  FROM a
  WHERE NOTE1_TS < CLEARED AND DATEDIFF(minute, RAISED, CLEARED) >= 120
), shifted AS (
  SELECT n.*, DATEADD(hour, IFF(g.G0 IS NULL, 0, 1), n.TS0) AS TS
  FROM n LEFT JOIN W_DST_GAP g ON n.TS0 >= g.G0 AND n.TS0 < g.G1
)
SELECT ROW_NUMBER() OVER (ORDER BY x.ALARM_N, x.K) AS NOTE_N, x.ALARM_N, x.K, x.TS, x.USER_ID::VARCHAR AS USER_ID,
       'NOC-FM'::VARCHAR AS SYSTEM_ID, x.NOTE::VARCHAR AS NOTE
FROM shifted x CROSS JOIN p
WHERE x.TS < p.END_TS;

-- -----------------------------------------------------------------------------
-- D. Configurations: the templates (configuration specifications) SnowTelco defines per
-- resource specification, and each resource's configuration in force, with its versions.
-- * Line profiles per speed and PON technology: downstream 10% above the advertised speed,
--   upstream half of it on GPON and the same on XGS-PON (est.); one service profile for every
--   fibre home, with the Internet, voice and television VLANs (est.).
-- * Router baselines per model, which the auto-configuration server (TR-069, BBF TR-069
--   Amendment 6) loads at the first connection: the latest firmware released by the install
--   date, then each firmware campaign that reaches the router while its line is active, one
--   night between 02:00 and 05:00 within the campaign's weeks. The release labels follow the
--   vendors' naming patterns; the releases and campaign dates are estimates (est.).
-- * OLT baselines per model: each OLT took the two releases of its firmware works (02_world_97:
--   Huawei V100R025C10 and V100R026C10, Nokia R25.06 and R26.06); the one before them is the
--   previous year's release (V100R024C10, R24.06), installed in the same week a year earlier
--   (est.: an annual upgrade cycle).
-- * Cell parameter sets per band, from the carriers (W_CARRIER: channel width, MIMO), and each
--   cell's physical cell identity (PCI: one PCI group per site, 168 for LTE and 336 for NR in
--   3GPP TS 36.211 and 38.211, the sector giving the PCI modulo 3, est.), electrical tilt (2-6
--   degrees on towers, 4-8 on rooftops, 1.5 less on the low bands and 1 more on 3.6 GHz, est.)
--   and maximum power (40 W per transmit chain, 200 W for a massive-MIMO unit, est.).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_NETOPS_CONFIG_SPEC AS
WITH v AS (
  SELECT SPEC_K::NUMBER(4, 0) AS SPEC_K, CODE::VARCHAR AS CODE, NAME::VARCHAR AS NAME, KIND::VARCHAR AS KIND, MATCH_KEY::VARCHAR AS MATCH_KEY,
         RESOURCE_SPEC_N::NUMBER(4, 0) AS RESOURCE_SPEC_N, DESCRIPTION::VARCHAR AS DESCRIPTION
  FROM VALUES
    (1, 'PL-GPON-200M', 'Perfil de linha GPON 200 Mb', 'LINHA', 'GPON|FIBRE_200', 3,
        'Descendente 220 Mb/s e ascendente 110 Mb/s (T-CONT tipo 4 com 10 Mb/s assegurados); portas GEM de Internet, voz e televisão'),
    (2, 'PL-GPON-500M', 'Perfil de linha GPON 500 Mb', 'LINHA', 'GPON|FIBRE_500', 3,
        'Descendente 550 Mb/s e ascendente 275 Mb/s (T-CONT tipo 4 com 20 Mb/s assegurados); portas GEM de Internet, voz e televisão'),
    (3, 'PL-GPON-1G', 'Perfil de linha GPON 1 Gb', 'LINHA', 'GPON|FIBRE_1000', 3,
        'Descendente 1100 Mb/s e ascendente 550 Mb/s (T-CONT tipo 4 com 50 Mb/s assegurados); portas GEM de Internet, voz e televisão'),
    (4, 'PL-XGSPON-1G', 'Perfil de linha XGS-PON 1 Gb', 'LINHA', 'XGS-PON|FIBRE_1000', 3,
        'Descendente 1100 Mb/s e ascendente 1100 Mb/s (T-CONT tipo 4 com 100 Mb/s assegurados); portas GEM de Internet, voz e televisão'),
    (5, 'SP-FTTH-3P', 'Perfil de serviço FTTH (Internet, voz e televisão)', 'SERVICO', 'FTTH', 3,
        'VLAN 100 Internet (IPoE com DHCPv4 e DHCPv6-PD), VLAN 101 voz (SIP, prioridade 802.1p 5) e VLAN 105 televisão (multicast IGMPv3)'),
    (6, 'CPE-HG8245X6', 'Configuração base do router Huawei HG8245X6', 'ROUTER', 'HG8245X6', 3,
        'ONT com router: Wi-Fi 6 a 2,4 GHz (20 MHz) e 5 GHz (80 MHz), WPA2/WPA3; 4 portas Gigabit e 1 porta de telefone; firewall e IPv6 ativos; gestão por TR-069'),
    (7, 'CPE-F6640', 'Configuração base do router ZTE ZXHN F6640', 'ROUTER', 'ZXHN F6640', 3,
        'ONT com router: Wi-Fi 6 a 2,4 GHz (20 MHz) e 5 GHz (80 MHz), WPA2/WPA3; 4 portas Gigabit e 2 portas de telefone; firewall e IPv6 ativos; gestão por TR-069'),
    (8, 'CPE-HG658V2', 'Configuração base do router Huawei HG658 V2', 'ROUTER', 'HG658 V2', 4,
        'Router xDSL: VDSL2 perfil 17a com recurso a ADSL2+; PPPoE na VLAN do acesso grossista da MEO; Wi-Fi 4 a 2,4 GHz, WPA2; gestão por TR-069'),
    (9, 'CPE-H298A', 'Configuração base do router ZTE ZXHN H298A', 'ROUTER', 'ZXHN H298A', 4,
        'Router xDSL: VDSL2 perfil 17a com recurso a ADSL2+; PPPoE na VLAN do acesso grossista da MEO; Wi-Fi 4 a 2,4 GHz, WPA2; gestão por TR-069'),
    (10, 'OLT-MA5800', 'Configuração base do OLT Huawei MA5800-X17', 'OLT', 'Huawei MA5800-X17', 8,
        'Portas GPON classe C+ e, nas placas XSHF, XGS-PON; perfis de linha PL-GPON-200M, PL-GPON-500M, PL-GPON-1G e PL-XGSPON-1G; perfil de serviço SP-FTTH-3P; proxy IGMP; 2 ligações 10GE em LACP ao BNG'),
    (11, 'OLT-FX16', 'Configuração base do OLT Nokia ISAM FX-16', 'OLT', 'Nokia ISAM FX-16', 8,
        'Portas GPON classe C+ e, nas placas FWLT-C, XGS-PON; perfis de linha PL-GPON-200M, PL-GPON-500M, PL-GPON-1G e PL-XGSPON-1G; perfil de serviço SP-FTTH-3P; proxy IGMP; 2 ligações 10GE em LACP ao BNG')
    AS t (SPEC_K, CODE, NAME, KIND, MATCH_KEY, RESOURCE_SPEC_N, DESCRIPTION)
), cell AS (
  SELECT (20 + ROW_NUMBER() OVER (ORDER BY ca.TECHNOLOGY, ca.BAND))::NUMBER(4, 0) AS SPEC_K,
         ('RAN-' || IFF(ca.TECHNOLOGY = '4G', 'LTE', 'NR') || '-' || UPPER(ca.BAND))::VARCHAR AS CODE,
         ('Parâmetros de célula ' || IFF(ca.TECHNOLOGY = '4G', 'LTE', 'NR') || ' na banda ' || ca.BAND)::VARCHAR AS NAME,
         'CELULA'::VARCHAR AS KIND, (ca.TECHNOLOGY || '|' || ca.BAND)::VARCHAR AS MATCH_KEY,
         IFF(ca.TECHNOLOGY = '4G', 6, 7)::NUMBER(4, 0) AS RESOURCE_SPEC_N,
         ('Canal de ' || ca.CHANNEL_MHZ || ' MHz, ' || ca.ANTENNAS || ' (' || ca.ROLE || '); potência máxima até '
          || IFF(ca.ANTENNAS LIKE '%MIMO%', 200, 40 * TRY_TO_NUMBER(REGEXP_SUBSTR(ca.ANTENNAS, '^([0-9]+)T', 1, 1, 'e', 1)))
          || ' W; PCI, inclinação elétrica e potência definidos por célula')::VARCHAR AS DESCRIPTION
  FROM W_CARRIER ca
), since AS (
  SELECT 'LINHA' AS KIND, TECH || '|' || COMPONENT AS MATCH_KEY, MIN(START_DATE) AS VALID_FROM FROM W_ONT GROUP BY 1, 2
  UNION ALL SELECT 'SERVICO', 'FTTH', MIN(START_DATE) FROM W_ONT
  UNION ALL SELECT 'ROUTER', MODEL, MIN(INSTALL_DATE) FROM W_DEVICE WHERE DEVICE_TYPE IN ('ONT_ROUTER', 'ROUTER_DSL') GROUP BY 1, 2
  UNION ALL SELECT 'OLT', MODEL, MIN(INSTALL_DATE) FROM W_OLT_CHASSIS GROUP BY 1, 2
  UNION ALL SELECT 'CELULA', TECHNOLOGY || '|' || BAND, MIN(START_DATE) FROM W_CELL GROUP BY 1, 2
)
SELECT x.SPEC_K, x.CODE, x.NAME, x.KIND, x.MATCH_KEY, x.RESOURCE_SPEC_N, x.DESCRIPTION, si.VALID_FROM
FROM (SELECT * FROM v UNION ALL SELECT * FROM cell) x
JOIN since si ON si.KIND = x.KIND AND si.MATCH_KEY = x.MATCH_KEY;

CREATE OR REPLACE TABLE W_NETOPS_OLT_FW AS
WITH w AS (
  SELECT pw.OLT_N, pw.PLANT_WORK_N, pw.DOWN_TO AS FROM_TS,
         SPLIT_PART(REGEXP_SUBSTR(pw.DESCRIPTION, '[(]([^)]+)[)]', 1, 1, 'e', 1), ' ', -1) AS RELEASE,
         1 + ROW_NUMBER() OVER (PARTITION BY pw.OLT_N ORDER BY pw.WORK_DATE, pw.PLANT_WORK_N) AS V
  FROM W_PLANT_WORK pw WHERE pw.KIND = 'FIRMWARE_OLT'
), v1 AS (
  SELECT ch.OLT_N, NULL::NUMBER(38, 0) AS PLANT_WORK_N,
         GREATEST(ch.INSTALL_DATE::TIMESTAMP_NTZ, DATEADD(day, -364, w.FROM_TS)) AS FROM_TS,
         IFF(ch.MODEL LIKE 'Huawei%', 'V100R024C10', 'R24.06') AS RELEASE, 1 AS V
  FROM W_OLT_CHASSIS ch JOIN w ON w.OLT_N = ch.OLT_N AND w.V = 2
), x AS (
  SELECT OLT_N, PLANT_WORK_N, FROM_TS, RELEASE, V FROM v1
  UNION ALL SELECT OLT_N, PLANT_WORK_N, FROM_TS, RELEASE, V FROM w
)
SELECT x.OLT_N, x.V::NUMBER(2, 0) AS V, x.RELEASE::VARCHAR AS RELEASE, x.PLANT_WORK_N, x.FROM_TS AS VALID_FROM,
       LEAD(x.FROM_TS) OVER (PARTITION BY x.OLT_N ORDER BY x.V) AS VALID_TO, ch.MODEL, ch.OLT_CODE, ch.XGS_FROM
FROM x JOIN W_OLT_CHASSIS ch ON ch.OLT_N = x.OLT_N;

-- Firmware per router model: the release a router of that model gets at its first connection
-- from the campaign start (V 0 is the release the model came with), and the campaign weeks (est.).
CREATE OR REPLACE TABLE W_NETOPS_CPE_FW AS
SELECT MODEL::VARCHAR AS MODEL, V::NUMBER(2, 0) AS V, RELEASE::VARCHAR AS RELEASE, CAMPAIGN_FROM::DATE AS CAMPAIGN_FROM, CAMPAIGN_TO::DATE AS CAMPAIGN_TO
FROM VALUES
  ('HG8245X6', 0, 'V5R020C10S115', '2022-01-03', '2022-01-03'),
  ('HG8245X6', 1, 'V5R021C00S260', '2023-11-06', '2023-12-15'),
  ('HG8245X6', 2, 'V5R021C10S285', '2025-06-16', '2025-07-25'),
  ('HG8245X6', 3, 'V5R022C00S120', '2026-04-13', '2026-05-22'),
  ('ZXHN F6640', 0, 'V9.0.10P2N8', '2022-01-03', '2022-01-03'),
  ('ZXHN F6640', 1, 'V9.0.10P5N12', '2024-02-05', '2024-03-15'),
  ('ZXHN F6640', 2, 'V9.0.11P2N3', '2025-03-10', '2025-04-18'),
  ('ZXHN F6640', 3, 'V9.0.12P1N4', '2026-02-09', '2026-03-20'),
  ('HG658 V2', 0, 'V100R001C02B055', '2021-05-03', '2021-06-11'),
  ('ZXHN H298A', 0, 'V1.0.4', '2022-01-03', '2022-01-03'),
  ('ZXHN H298A', 1, 'V1.0.5', '2022-09-05', '2022-10-14'),
  ('ZXHN H298A', 2, 'V1.0.6', '2025-09-15', '2025-10-24')
  AS t (MODEL, V, RELEASE, CAMPAIGN_FROM, CAMPAIGN_TO);

-- Each router's configurations: the first at installation, one more per firmware campaign that
-- reaches it while its line is active and before the end of the data.
CREATE OR REPLACE TABLE W_NETOPS_CPE_CONFIG AS
WITH p AS (
  SELECT DATEADD(day, 1, END_DATE)::TIMESTAMP_NTZ AS END_TS FROM W_PARAM
), dev AS (
  SELECT d.DEVICE_N, d.LINE_N, d.DEVICE_TYPE, d.MODEL, d.SERIAL, d.INSTALL_DATE, l.END_DATE AS LINE_END, l.BRAND, l.COMPONENT, o.TECH
  FROM W_DEVICE d
  JOIN W_LINE l ON l.LINE_N = d.LINE_N
  LEFT JOIN W_ONT o ON o.DEVICE_N = d.DEVICE_N
  WHERE d.DEVICE_TYPE IN ('ONT_ROUTER', 'ROUTER_DSL')
), first_fw AS (
  SELECT dev.DEVICE_N, MAX(f.V) AS V0
  FROM dev JOIN W_NETOPS_CPE_FW f ON f.MODEL = dev.MODEL AND f.CAMPAIGN_FROM <= dev.INSTALL_DATE
  GROUP BY 1
), steps AS (
  SELECT dev.DEVICE_N, ff.V0 AS V, dev.INSTALL_DATE::TIMESTAMP_NTZ AS FROM_TS, 'INSTALACAO'::VARCHAR AS CAUSE
  FROM dev JOIN first_fw ff ON ff.DEVICE_N = dev.DEVICE_N
  UNION ALL
  SELECT dev.DEVICE_N, f.V,
         DATEADD(minute, 120 + FLOOR(180 * SYN_U2(dev.DEVICE_N, f.V, '99g_cpet'))::INT,
                 DATEADD(day, FLOOR((DATEDIFF(day, f.CAMPAIGN_FROM, f.CAMPAIGN_TO) + 1) * SYN_U2(dev.DEVICE_N, f.V, '99g_cped'))::INT,
                         f.CAMPAIGN_FROM)::TIMESTAMP_NTZ),
         'CAMPANHA'
  FROM dev JOIN first_fw ff ON ff.DEVICE_N = dev.DEVICE_N
  JOIN W_NETOPS_CPE_FW f ON f.MODEL = dev.MODEL AND f.V > ff.V0
  -- a router switched off for the whole campaign misses it and takes the next one (3%, est.)
  WHERE SYN_U2(dev.DEVICE_N, f.V, '99g_cpemiss') >= 0.03
), kept AS (
  SELECT s.* FROM steps s
  JOIN dev ON dev.DEVICE_N = s.DEVICE_N CROSS JOIN p
  WHERE s.FROM_TS < p.END_TS AND (s.CAUSE = 'INSTALACAO' OR (s.FROM_TS > dev.INSTALL_DATE::TIMESTAMP_NTZ
        AND s.FROM_TS < COALESCE(dev.LINE_END, '9999-12-31')::TIMESTAMP_NTZ))
)
SELECT k.DEVICE_N, dev.LINE_N, dev.DEVICE_TYPE, dev.MODEL, dev.SERIAL, dev.TECH, dev.COMPONENT,
       ROW_NUMBER() OVER (PARTITION BY k.DEVICE_N ORDER BY k.FROM_TS, k.V) AS CFG_K, k.V, f.RELEASE, k.CAUSE, k.FROM_TS AS VALID_FROM,
       COALESCE(LEAD(k.FROM_TS) OVER (PARTITION BY k.DEVICE_N ORDER BY k.FROM_TS, k.V), dev.LINE_END::TIMESTAMP_NTZ) AS VALID_TO,
       (IFF(dev.BRAND = 'Floco', 'Floco-', 'SnowTelco-') || RIGHT(dev.SERIAL, 4))::VARCHAR AS SSID
FROM kept k
JOIN dev ON dev.DEVICE_N = k.DEVICE_N
JOIN W_NETOPS_CPE_FW f ON f.MODEL = dev.MODEL AND f.V = k.V;

CREATE OR REPLACE TABLE W_NETOPS_CELL_CONFIG AS
SELECT c.CELL_N, c.SITE_N, c.SECTOR, c.TECHNOLOGY, c.BAND, c.CELL_NAME, c.START_DATE,
       (IFF(c.TECHNOLOGY = '4G', 3 * MOD(c.SITE_N * 61 + 7, 168), 3 * MOD(c.SITE_N * 61 + 7, 336)) + MOD(c.SECTOR - 1, 3))::NUMBER(5, 0) AS PCI,
       ROUND(GREATEST(0.5, IFF(s.SITE_KIND = 'Rooftop', 4 + 4 * SYN_U(c.CELL_N, '99g_tilt'), 2 + 4 * SYN_U(c.CELL_N, '99g_tilt'))
             + CASE c.BAND WHEN 'B20' THEN -1.5 WHEN 'n28' THEN -1.5 WHEN 'n78' THEN 1 ELSE 0 END), 1)::NUMBER(4, 1) AS TILT_DEG,
       IFF(ca.ANTENNAS LIKE '%MIMO%', 200, 40 * TRY_TO_NUMBER(REGEXP_SUBSTR(ca.ANTENNAS, '^([0-9]+)T', 1, 1, 'e', 1)))::NUMBER(5, 0) AS MAX_POWER_W,
       ca.CHANNEL_MHZ, ca.ANTENNAS, s.SITE_KIND
FROM W_CELL c
JOIN W_SITE s ON s.SITE_N = c.SITE_N
JOIN W_CARRIER ca ON ca.BAND = c.BAND;

-- -----------------------------------------------------------------------------
-- E. Cable routes in the outside-plant GIS. A feeder runs from its central office (the CO
-- radio site, 02_world_52) to its street cabinet, a distribution cable from the cabinet to its
-- termination box. Each route is a short own section out of its start (15-50 m from a central
-- office, 3-12 m from a cabinet), the main run in the infrastructure 02_world_52 gave the
-- cable (MEO's ducts under ORAC or poles under ORAP, E-REDES poles, or SnowTelco's own), and a
-- short section into its end (3-12 m into a cabinet or up to a box on a pole or façade, 5-25 m
-- into a building through its ITED entry ducts, Decreto-Lei 123/2009), each at most a fifth of
-- the cable (est.). A façade cable reaches its block in own ducts (40% of the run, est.) and
-- then runs on the buildings. The sections add up to the cable's length. The path is drawn
-- along the street grid, first north-south or east-west (est.); sections lie at their depth or
-- height: ducts 0.6-0.8 m deep, poles 6 m up, façades 4 m (est.). A cable diverted for
-- third-party works (02_world_97) keeps its length: from the works on, a 40-150 m stretch in the
-- middle of its main run follows a detour (est.).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_NETOPS_ROUTE_SECTION AS
WITH c AS (
  SELECT c.CABLE_N, c.KIND, c.MEDIA, c.INFRA_OWNER, c.LENGTH_M, c.BUILT_DATE, COALESCE(b.IS_BUILDING, FALSE) AS IS_BUILDING,
         IFF(c.KIND = 'FEEDER', s.LATITUDE, cb.LATITUDE) AS A_LAT, IFF(c.KIND = 'FEEDER', s.LONGITUDE, cb.LONGITUDE) AS A_LON,
         IFF(c.KIND = 'FEEDER', cb.LATITUDE, b.LATITUDE) AS B_LAT0, IFF(c.KIND = 'FEEDER', cb.LONGITUDE, b.LONGITUDE) AS B_LON0,
         LEAST(ROUND(IFF(c.KIND = 'FEEDER', 15 + 35 * SYN_U(c.CABLE_N, '99g_ra'), 3 + 9 * SYN_U(c.CABLE_N, '99g_ra'))), FLOOR(0.2 * c.LENGTH_M)) AS LA,
         LEAST(ROUND(IFF(c.KIND = 'DISTRIBUTION' AND b.IS_BUILDING AND c.MEDIA <> 'Aéreo', 5 + 20 * SYN_U(c.CABLE_N, '99g_rb'),
                         3 + 9 * SYN_U(c.CABLE_N, '99g_rb'))), FLOOR(0.2 * c.LENGTH_M)) AS LB,
         SYN_U(c.CABLE_N, '99g_rc') < 0.5 AS NS_FIRST
  FROM W_CABLE c
  JOIN W_CABINET cb ON cb.CABINET_N = c.CABINET_N
  LEFT JOIN W_BOX b ON b.BOX_N = c.BOX_N
  LEFT JOIN W_OLT_CHASSIS ch ON ch.OLT_N = c.OLT_N
  LEFT JOIN W_SITE s ON s.SITE_N = ch.CO_SITE_N
), g AS (
  -- the street-grid path A -> corner -> B (B moved 1 m east when it coincides with A)
  SELECT c.*, IFF(c.A_LAT = c.B_LAT0 AND c.A_LON = c.B_LON0, c.B_LON0 + 0.00001, c.B_LON0) AS B_LON, c.B_LAT0 AS B_LAT,
         IFF(c.NS_FIRST, c.B_LAT0, c.A_LAT) AS C_LAT, IFF(c.NS_FIRST, c.A_LON, IFF(c.A_LAT = c.B_LAT0 AND c.A_LON = c.B_LON0, c.B_LON0 + 0.00001, c.B_LON0)) AS C_LON
  FROM c
), gl AS (
  SELECT g.*,
         111320 * SQRT(POWER(g.C_LAT - g.A_LAT, 2) + POWER((g.C_LON - g.A_LON) * COS(RADIANS(g.A_LAT)), 2)) AS L1,
         111320 * SQRT(POWER(g.B_LAT - g.C_LAT, 2) + POWER((g.B_LON - g.C_LON) * COS(RADIANS(g.A_LAT)), 2)) AS L2
  FROM g
), base AS (
  SELECT CABLE_N, 1 AS K, IFF(KIND = 'FEEDER', 'SAIDA_CENTRAL', 'SAIDA_ARMARIO')::VARCHAR AS SECTION_KIND, 'Própria'::VARCHAR AS OWNER,
         0::NUMBER(9, 0) AS FROM_M, LA::NUMBER(9, 0) AS TO_M
  FROM gl
  UNION ALL
  SELECT CABLE_N, 2,
         CASE WHEN MEDIA = 'Subterrâneo' AND INFRA_OWNER = 'MEO (ORAC)' THEN 'CONDUTA_MEO' WHEN MEDIA = 'Subterrâneo' THEN 'CONDUTA_PROPRIA'
              WHEN MEDIA = 'Aéreo' AND INFRA_OWNER = 'MEO (ORAP)' THEN 'POSTES_MEO' WHEN MEDIA = 'Aéreo' AND INFRA_OWNER = 'E-REDES' THEN 'POSTES_EREDES'
              WHEN MEDIA = 'Aéreo' THEN 'POSTES_PROPRIOS' ELSE 'CONDUTA_PROPRIA' END,
         IFF(MEDIA = 'Fachada', 'Própria', INFRA_OWNER), LA, IFF(MEDIA = 'Fachada', LA + ROUND(0.4 * (LENGTH_M - LA - LB)), LENGTH_M - LB)
  FROM gl
  UNION ALL
  SELECT CABLE_N, 3, 'FACHADA', 'Proprietário do edifício', LA + ROUND(0.4 * (LENGTH_M - LA - LB)), LENGTH_M - LB FROM gl WHERE MEDIA = 'Fachada'
  UNION ALL
  SELECT CABLE_N, 4,
         CASE WHEN KIND = 'FEEDER' THEN 'ENTRADA_ARMARIO' WHEN IS_BUILDING AND MEDIA <> 'Aéreo' THEN 'ENTRADA_EDIFICIO' ELSE 'LIGACAO_CAIXA' END,
         IFF(KIND = 'DISTRIBUTION' AND IS_BUILDING AND MEDIA <> 'Aéreo', 'Proprietário do edifício', 'Própria'), LENGTH_M - LB, LENGTH_M
  FROM gl
), div AS (
  SELECT pw.CABLE_N, pw.DOWN_TO AS DIV_TS, b.FROM_M AS M0, b.TO_M AS M1,
         LEAST(ROUND(40 + 110 * SYN_U(pw.CABLE_N, '99g_rdv')), FLOOR(0.5 * (b.TO_M - b.FROM_M)))::NUMBER(9, 0) AS D
  FROM W_PLANT_WORK pw
  JOIN base b ON b.CABLE_N = pw.CABLE_N AND b.K = 2
  WHERE pw.KIND = 'DESVIO_CABO' AND b.TO_M - b.FROM_M >= 4
), sec AS (
  SELECT b.CABLE_N, b.K, b.SECTION_KIND, b.OWNER, b.FROM_M, b.TO_M, gl.BUILT_DATE::TIMESTAMP_NTZ AS VALID_FROM,
         IFF(b.K = 2, dv.DIV_TS, NULL) AS VALID_TO, FALSE AS IS_DETOUR, gl.MEDIA
  FROM base b JOIN gl ON gl.CABLE_N = b.CABLE_N LEFT JOIN div dv ON dv.CABLE_N = b.CABLE_N
  UNION ALL
  SELECT dv.CABLE_N, 5, b.SECTION_KIND, b.OWNER, dv.M0, dv.M0 + FLOOR((dv.M1 - dv.M0 - dv.D) / 2), dv.DIV_TS, NULL, FALSE, gl.MEDIA
  FROM div dv JOIN base b ON b.CABLE_N = dv.CABLE_N AND b.K = 2 JOIN gl ON gl.CABLE_N = dv.CABLE_N
  UNION ALL
  SELECT dv.CABLE_N, 6, 'DESVIO', 'Própria', dv.M0 + FLOOR((dv.M1 - dv.M0 - dv.D) / 2), dv.M0 + FLOOR((dv.M1 - dv.M0 - dv.D) / 2) + dv.D,
         dv.DIV_TS, NULL, TRUE, gl.MEDIA
  FROM div dv JOIN gl ON gl.CABLE_N = dv.CABLE_N
  UNION ALL
  SELECT dv.CABLE_N, 7, b.SECTION_KIND, b.OWNER, dv.M0 + FLOOR((dv.M1 - dv.M0 - dv.D) / 2) + dv.D, dv.M1, dv.DIV_TS, NULL, FALSE, gl.MEDIA
  FROM div dv JOIN base b ON b.CABLE_N = dv.CABLE_N AND b.K = 2 JOIN gl ON gl.CABLE_N = dv.CABLE_N
), pts AS (
  -- the section's ends as fractions of the path, and where the corner falls
  SELECT s.*, gl.LENGTH_M AS CABLE_M, gl.A_LAT, gl.A_LON, gl.B_LAT, gl.B_LON, gl.C_LAT, gl.C_LON,
         IFF(gl.L1 + gl.L2 > 0, gl.L1 / (gl.L1 + gl.L2), 0.5) AS FC, s.FROM_M / gl.LENGTH_M AS F0, s.TO_M / gl.LENGTH_M AS F1
  FROM sec s JOIN gl ON gl.CABLE_N = s.CABLE_N
), xy AS (
  SELECT pts.*,
         CASE WHEN F0 <= FC AND FC > 0 THEN A_LAT + (C_LAT - A_LAT) * F0 / FC ELSE C_LAT + (B_LAT - C_LAT) * (F0 - FC) / (1 - FC) END AS Y0,
         CASE WHEN F0 <= FC AND FC > 0 THEN A_LON + (C_LON - A_LON) * F0 / FC ELSE C_LON + (B_LON - C_LON) * (F0 - FC) / (1 - FC) END AS X0,
         CASE WHEN F1 <= FC AND FC > 0 THEN A_LAT + (C_LAT - A_LAT) * F1 / FC ELSE C_LAT + (B_LAT - C_LAT) * (F1 - FC) / (1 - FC) END AS Y1,
         CASE WHEN F1 <= FC AND FC > 0 THEN A_LON + (C_LON - A_LON) * F1 / FC ELSE C_LON + (B_LON - C_LON) * (F1 - FC) / (1 - FC) END AS X1
  FROM pts
)
SELECT CABLE_N, ROW_NUMBER() OVER (PARTITION BY CABLE_N ORDER BY VALID_FROM, FROM_M, K) AS K, SECTION_KIND, OWNER,
       FROM_M, TO_M, (TO_M - FROM_M)::NUMBER(9, 0) AS LENGTH_M, VALID_FROM, VALID_TO,
       (CASE SECTION_KIND WHEN 'CONDUTA_MEO' THEN -0.8 WHEN 'CONDUTA_PROPRIA' THEN -0.6 WHEN 'SAIDA_CENTRAL' THEN -0.8
             WHEN 'SAIDA_ARMARIO' THEN -0.6 WHEN 'ENTRADA_ARMARIO' THEN -0.4 WHEN 'ENTRADA_EDIFICIO' THEN -0.5 WHEN 'FACHADA' THEN 4.0
             WHEN 'LIGACAO_CAIXA' THEN IFF(MEDIA = 'Aéreo', 5.0, IFF(MEDIA = 'Fachada', 3.0, -0.4))
             WHEN 'DESVIO' THEN IFF(MEDIA = 'Aéreo', 6.0, -0.6) ELSE 6.0 END)::NUMBER(4, 1) AS ELEVATION_M,
       -- positional accuracy of the GIS record: SnowTelco's own surveys, or the infrastructure
       -- owner's register it was copied from (est.)
       (CASE SECTION_KIND WHEN 'CONDUTA_MEO' THEN '3 m (cadastro de condutas da MEO, oferta ORAC)'
             WHEN 'POSTES_MEO' THEN '3 m (cadastro de postes da MEO, oferta ORAP)' WHEN 'POSTES_EREDES' THEN '5 m (cadastro de apoios da E-REDES)'
             WHEN 'ENTRADA_EDIFICIO' THEN '1 m (projeto ITED do edifício)' WHEN 'FACHADA' THEN '2 m (levantamento da obra)'
             ELSE '1 m (levantamento GNSS da obra, WGS84)' END)::VARCHAR AS ACCURACY,
       ('LINESTRING(' || TO_VARCHAR(X0::NUMBER(11, 6)) || ' ' || TO_VARCHAR(Y0::NUMBER(11, 6))
        || CASE WHEN IS_DETOUR THEN ', ' || TO_VARCHAR(((X0 + X1) / 2)::NUMBER(11, 6)) || ' '
                                     || TO_VARCHAR(((Y0 + Y1) / 2 + 0.35 * (TO_M - FROM_M) / 111320)::NUMBER(11, 6))
                WHEN F0 < FC AND FC < F1 THEN ', ' || TO_VARCHAR(C_LON::NUMBER(11, 6)) || ' ' || TO_VARCHAR(C_LAT::NUMBER(11, 6)) ELSE '' END
        || ', ' || TO_VARCHAR(X1::NUMBER(11, 6)) || ' ' || TO_VARCHAR(Y1::NUMBER(11, 6)) || ')')::VARCHAR AS GEOMETRY
FROM xy;

-- -----------------------------------------------------------------------------
-- F. Central offices' street addresses: each of the 307 central offices (the lowest-numbered
-- radio site of its municipality, 02_world_55) is the building on the CTT street nearest to the
-- site's point (W_STREET_POINT), with a door number drawn as 02_world_87 draws the shops'.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_NETOPS_CO_ADDRESS AS
WITH co AS (
  SELECT c.DICOFRE, c.CO_SITE_N, s.SITE_CODE, s.LATITUDE, s.LONGITUDE, m.DISTRICT, m.MUNICIPALITY, MIN(ch.INSTALL_DATE) AS SINCE
  FROM W_CO c
  JOIN W_SITE s ON s.SITE_N = c.CO_SITE_N
  JOIN W_MUNI m ON m.DICOFRE = c.DICOFRE
  LEFT JOIN W_OLT_CHASSIS ch ON ch.CO_SITE_N = c.CO_SITE_N
  GROUP BY 1, 2, 3, 4, 5, 6, 7
), near AS (
  SELECT co.DICOFRE, sp.CP4, sp.STREET_FULL, HAVERSINE(co.LATITUDE, co.LONGITUDE, sp.LATITUDE, sp.LONGITUDE) AS KM
  FROM co JOIN W_STREET_POINT sp ON sp.DICOFRE = co.DICOFRE
  QUALIFY ROW_NUMBER() OVER (PARTITION BY co.DICOFRE ORDER BY KM, sp.CP4, sp.STREET_FULL, sp.STREET_H, sp.DRAW) = 1
)
SELECT co.DICOFRE, co.CO_SITE_N, co.SITE_CODE, st.STREET_TYPE, st.STREET_NAME, st.STREET_FULL,
       (1 + FLOOR(EXP(2.2 + 0.9 * SYN_N(co.CO_SITE_N, '99g_codoor'))))::NUMBER(5, 0) AS DOOR_NUMBER,
       st.CP4, st.CP3, st.POSTAL_DESIGNATION, st.LOCALITY, co.DISTRICT, co.MUNICIPALITY, co.SINCE, ROUND(n.KM * 1000)::NUMBER(9, 0) AS DIST_M
FROM co
JOIN near n ON n.DICOFRE = co.DICOFRE
JOIN W_STREET st ON st.DICOFRE = n.DICOFRE AND st.CP4 = n.CP4 AND st.STREET_FULL = n.STREET_FULL
QUALIFY ROW_NUMBER() OVER (PARTITION BY co.DICOFRE ORDER BY st.IDX) = 1;

-- -----------------------------------------------------------------------------
-- G. Cooling: one unit per radio site and per central office equipment room, in the cabinet or
-- rack it cools (W_RACK: the site's cabinet, the central office's first OLT rack). The energy
-- rules already assume it (W_ENERGY_RULE COOLING_*: air conditioning in rooftop shelters,
-- cabinet cooling on towers). Rooftop shelters: two split air conditioners in N+1, 3.5 kW each,
-- 5 kW above 2.5 kW of peak load (est.). Tower cabinets: an air-to-air heat exchanger
-- (passive), or a DC cabinet air conditioner of 1.5 kW at 60% of the sites in the hot districts
-- of the south and interior and 25% elsewhere (est.). Central offices: two precision air
-- conditioners in N+1, sized at 1.5 kW per OLT plus 2 kW (est.). A unit is replaced after 12
-- years (est.), so sites older than that have a newer one.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_NETOPS_COOLING AS
WITH p AS (
  SELECT END_DATE FROM W_PARAM
), u AS (
  SELECT s.SITE_N, s.SITE_CODE, s.SITE_KIND, s.DISTRICT, r.INSTALL_DATE AS IN_SERVICE, sp.PEAK_KW, r.RACK_N, FALSE AS IS_CO, 0 AS OLTS
  FROM W_SITE s JOIN W_SITE_POWER sp ON sp.SITE_N = s.SITE_N JOIN W_RACK r ON r.KIND = 'SITE' AND r.SITE_N = s.SITE_N
  UNION ALL
  SELECT c.CO_SITE_N, s.SITE_CODE, 'Central', s.DISTRICT, MIN(r.INSTALL_DATE), NULL, MIN(r.RACK_N), TRUE, COUNT(*)
  FROM W_CO c JOIN W_SITE s ON s.SITE_N = c.CO_SITE_N JOIN W_RACK r ON r.KIND = 'CO' AND r.SITE_N = c.CO_SITE_N
  GROUP BY 1, 2, 3, 4
), k AS (
  SELECT u.*, ROW_NUMBER() OVER (ORDER BY u.IS_CO, u.SITE_N) AS COOLING_N,
         CASE WHEN u.IS_CO THEN 'AC_SALA' WHEN u.SITE_KIND = 'Rooftop' THEN 'AC_SHELTER'
              WHEN SYN_U(u.SITE_N, '99g_cool') < IFF(u.DISTRICT IN ('Beja', 'Évora', 'Portalegre', 'Santarém', 'Castelo Branco', 'Faro', 'Setúbal'), 0.60, 0.25)
              THEN 'AC_ARMARIO' ELSE 'PERMUTADOR' END AS KIND
  FROM u
)
SELECT k.COOLING_N, k.SITE_N, k.SITE_CODE, k.IS_CO, k.RACK_N, k.KIND, k.KIND <> 'PERMUTADOR' AS HAS_ACTIVE_COOLING,
       IFF(k.KIND IN ('AC_SALA', 'AC_SHELTER'), 2, 1)::NUMBER(2, 0) AS UNITS,
       (CASE k.KIND WHEN 'AC_SALA' THEN 1.5 * k.OLTS + 2 WHEN 'AC_SHELTER' THEN IFF(k.PEAK_KW > 2.5, 5.0, 3.5) WHEN 'AC_ARMARIO' THEN 1.5 ELSE 1.2 END)::NUMBER(5, 1) AS UNIT_KW,
       LEAST(p.END_DATE, IFF(k.IN_SERVICE < DATEADD(year, -12, '2024-10-01'::DATE),
                             DATEADD(day, FLOOR(365 * SYN_U(k.SITE_N + IFF(k.IS_CO, 1000000, 0), '99g_coolr'))::INT, DATEADD(year, 12, k.IN_SERVICE)),
                             k.IN_SERVICE)) AS INSTALL_DATE,
       ('CLM' || LPAD(k.COOLING_N::VARCHAR, 6, '0'))::VARCHAR AS SERIAL
FROM k CROSS JOIN p;

-- -----------------------------------------------------------------------------
-- H. The equipment SnowTelco lends its customers (fibre and DSL routers, TV boxes) stays its
-- property, lent free of charge for the contract (comodato, Código Civil art. 1129.º), and comes
-- back when the line ends. A plan change or a move to Floco puts a new router or box on the new
-- line (W_DEVICE), so the old one is swapped that day; otherwise the customer returns it at a
-- shop (45%) or by CTT in a prepaid envelope (42%) within 30 days, a courier collects it (5%),
-- and 8% never return it (est.). After termination for non-payment 55% are not returned (est.);
-- after the holder's death the family hands it in at a shop, and 15% do not (est.). A return
-- due after the end of the data, or a line ended less than 30 days before it, is still pending.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_NETOPS_CPE_RETURN AS
WITH p AS (
  SELECT END_DATE FROM W_PARAM
), d AS (
  SELECT d.DEVICE_N, d.LINE_N, d.DEVICE_TYPE, l.CUST_N, l.END_DATE AS LINE_END, l.END_REASON,
         SYN_U(d.DEVICE_N, '99g_ret') AS U, SYN_U(d.DEVICE_N, '99g_retd') AS U2
  FROM W_DEVICE d JOIN W_LINE l ON l.LINE_N = d.LINE_N CROSS JOIN p
  WHERE d.DEVICE_TYPE IN ('ONT_ROUTER', 'ROUTER_DSL', 'TV_BOX') AND l.END_DATE IS NOT NULL AND l.END_DATE <= p.END_DATE
), r AS (
  SELECT d.*,
         CASE WHEN d.END_REASON IN ('Alteração de tarifário', 'Migração para Floco') THEN 'TROCA'
              WHEN d.END_REASON = 'Cessação por incumprimento' THEN CASE WHEN d.U < 0.55 THEN 'NAO_DEVOLVIDO' WHEN d.U < 0.80 THEN 'CTT' ELSE 'LOJA' END
              WHEN d.END_REASON = 'Falecimento do titular' THEN IFF(d.U < 0.15, 'NAO_DEVOLVIDO', 'LOJA')
              ELSE CASE WHEN d.U < 0.08 THEN 'NAO_DEVOLVIDO' WHEN d.U < 0.53 THEN 'LOJA' WHEN d.U < 0.95 THEN 'CTT' ELSE 'RECOLHA' END END AS HOW,
         CASE WHEN d.END_REASON IN ('Alteração de tarifário', 'Migração para Floco') THEN 0
              WHEN d.END_REASON = 'Cessação por incumprimento' THEN 10 + FLOOR(80 * d.U2)
              WHEN d.END_REASON = 'Falecimento do titular' THEN 5 + FLOOR(55 * d.U2)
              ELSE 1 + FLOOR(29 * d.U2) END::INT AS DAYS
  FROM d
)
SELECT r.DEVICE_N, r.LINE_N, r.CUST_N, r.DEVICE_TYPE, r.LINE_END, r.END_REASON,
       (CASE WHEN r.HOW = 'NAO_DEVOLVIDO' AND r.LINE_END > DATEADD(day, -30, p.END_DATE) THEN 'PENDENTE'
             WHEN r.HOW <> 'NAO_DEVOLVIDO' AND DATEADD(day, r.DAYS, r.LINE_END) > p.END_DATE THEN 'PENDENTE'
             ELSE r.HOW END)::VARCHAR AS RETURN_KIND,
       IFF(r.HOW = 'NAO_DEVOLVIDO' OR DATEADD(day, r.DAYS, r.LINE_END) > p.END_DATE, NULL, DATEADD(day, r.DAYS, r.LINE_END)) AS RETURN_DATE
FROM r CROSS JOIN p;

-- -----------------------------------------------------------------------------
-- I. Stock transfers: one shipment per stock request (02_world_87), delivered on the request's
-- fulfilment date. Supplier orders come to the central warehouse at Carregado from the vendor's
-- European distribution centre by road (CMR), in 3-6 days (est.); the central warehouse
-- replenishes the regional ones by CTT Expresso pallets overnight on the mainland and by sea to
-- Madeira (3-5 days) and the Azores (4-7 days) (est.); each shop is replenished by the regional
-- warehouse serving its district (W_STOCK_LOCATION.SERVES) in 1-2 days (est.). Goods never
-- leave before the request; the carrier collects at 16:00-18:00 and delivers at 09:00-13:00
-- (est.).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_NETOPS_TRANSFER AS
WITH r AS (
  SELECT r.REQUEST_N, r.LOC_N AS TO_LOC_N, r.ITEM_N, r.REQUESTED_DATE, r.FULFILLED_DATE, r.QUANTITY, r.KIND, r.REQUEST_TYPE,
         l.DISTRICT AS TO_DISTRICT, l.NAME AS TO_NAME, i.BRAND, i.DEVICE_TYPE, i.MODEL
  FROM W_STOCK_REQUEST r
  JOIN W_STOCK_LOCATION l ON l.LOC_N = r.LOC_N
  JOIN W_STOCK_ITEM i ON i.ITEM_N = r.ITEM_N
), s AS (
  SELECT r.*, CASE r.KIND WHEN 'ARMAZEM_CENTRAL' THEN NULL WHEN 'ARMAZEM_REGIONAL' THEN 1 ELSE w.LOC_N END AS FROM_LOC_N,
         IFF(r.KIND = 'ARMAZEM_CENTRAL', o.ORG_N, NULL) AS SUPPLIER_ORG_N,
         CASE WHEN r.KIND = 'ARMAZEM_CENTRAL' THEN 3 + FLOOR(4 * SYN_U(r.REQUEST_N, '99g_trt'))
              WHEN r.KIND = 'ARMAZEM_REGIONAL' AND r.TO_LOC_N = 5 THEN 3 + FLOOR(3 * SYN_U(r.REQUEST_N, '99g_trt'))
              WHEN r.KIND = 'ARMAZEM_REGIONAL' AND r.TO_LOC_N = 6 THEN 4 + FLOOR(4 * SYN_U(r.REQUEST_N, '99g_trt'))
              WHEN r.KIND = 'ARMAZEM_REGIONAL' THEN 1
              ELSE 1 + FLOOR(2 * SYN_U(r.REQUEST_N, '99g_trt')) END::INT AS TRANSIT_D
  FROM r
  LEFT JOIN W_STOCK_LOCATION w ON r.KIND = 'LOJA' AND w.KIND = 'ARMAZEM_REGIONAL' AND ARRAY_CONTAINS(r.TO_DISTRICT::VARIANT, SPLIT(w.SERVES, '|'))
  LEFT JOIN (SELECT NAME, MIN(ORG_N) AS ORG_N FROM W_EXT_ORG GROUP BY 1) o ON o.NAME = r.BRAND
), d AS (
  SELECT s.*, GREATEST(s.REQUESTED_DATE, DATEADD(day, -s.TRANSIT_D, s.FULFILLED_DATE)) AS SHIPPED_DATE FROM s
)
SELECT d.REQUEST_N, d.KIND, d.REQUEST_TYPE, d.FROM_LOC_N, d.TO_LOC_N, d.TO_NAME, d.ITEM_N, d.DEVICE_TYPE, d.BRAND, d.MODEL, d.QUANTITY,
       d.SUPPLIER_ORG_N, IFF(d.KIND = 'ARMAZEM_CENTRAL', NULL, 20)::NUMBER(38, 0) AS CARRIER_ORG_N,
       (CASE WHEN d.KIND = 'ARMAZEM_CENTRAL' THEN 'Transporte rodoviário internacional do fornecedor (CMR)'
             WHEN d.TO_LOC_N IN (5, 6) THEN 'Transporte marítimo e CTT Expresso'
             WHEN d.KIND = 'ARMAZEM_REGIONAL' THEN 'CTT Expresso (carga paletizada)' ELSE 'CTT Expresso' END)::VARCHAR AS CARRIER,
       (IFF(d.KIND = 'ARMAZEM_CENTRAL', 'CMR-' || YEAR(d.SHIPPED_DATE) || '-' || LPAD(d.REQUEST_N::VARCHAR, 5, '0'),
            'DT' || LPAD(d.REQUEST_N::VARCHAR, 9, '0') || 'PT'))::VARCHAR AS TRACKING_CODE,
       d.REQUESTED_DATE, d.SHIPPED_DATE, d.FULFILLED_DATE AS DELIVERED_DATE, DATEDIFF(day, d.SHIPPED_DATE, d.FULFILLED_DATE) AS TRANSIT_DAYS,
       DATEADD(minute, 960 + FLOOR(120 * SYN_U(d.REQUEST_N, '99g_trs'))::INT, d.SHIPPED_DATE::TIMESTAMP_NTZ) AS SHIPPED_TS,
       DATEADD(minute, 540 + FLOOR(240 * SYN_U(d.REQUEST_N, '99g_trd'))::INT, d.FULFILLED_DATE::TIMESTAMP_NTZ) AS DELIVERED_TS
FROM d;

-- The carrier's checkpoints: collected or shipped, in transit for trips over a day, delivered.
CREATE OR REPLACE TABLE W_NETOPS_TRANSFER_STEP AS
SELECT t.REQUEST_N, 1 AS K, t.SHIPPED_TS AS TS,
       (IFF(t.KIND = 'ARMAZEM_CENTRAL', 'Expedido pelo fornecedor ' || COALESCE(t.BRAND, 'de cartões SIM'), 'Recolhido pela transportadora em ' || f.NAME))::VARCHAR AS MESSAGE
FROM W_NETOPS_TRANSFER t LEFT JOIN W_STOCK_LOCATION f ON f.LOC_N = t.FROM_LOC_N
UNION ALL
SELECT t.REQUEST_N, 2, DATEADD(minute, 840 + FLOOR(120 * SYN_U(t.REQUEST_N, '99g_trm'))::INT, t.SHIPPED_TS),
       IFF(t.TO_LOC_N IN (5, 6), 'Embarcado no porto de Lisboa', 'Em trânsito')
FROM W_NETOPS_TRANSFER t WHERE t.TRANSIT_DAYS >= 2
UNION ALL
SELECT t.REQUEST_N, 3, t.DELIVERED_TS, 'Entregue em ' || t.TO_NAME
FROM W_NETOPS_TRANSFER t;

-- -----------------------------------------------------------------------------
-- J. Remote line tests, as the helpdesk and the field technicians run them (BBF TR-143 for the
-- speed tests):
-- * at installation, once the service is active (60% into the successful visit, est.): the
--   access (optical levels of the ONT, or the DSL sync through MEO's wholesale portal), then a
--   speed test from the BNG and, when the order has a fixed phone, a VoIP registration and test
--   call;
-- * on every 'Avaria técnica' ticket, 2-8 minutes after it is opened: the broadband access the
--   customer holds that day, or for a mobile-only customer the line's registration and data
--   session; the access is faulty when a storm or fire cut it at that moment, or when the
--   ticket led to a repair visit (02_world_86: loss of signal 40%, low optical power 35%, ONT not
--   answering 25%; DSL: no sync 55%, noise 45%, est.); a mobile line fails when its home site is
--   down, or 15% of the time when it has not registered for hours (est.); otherwise the line
--   tests clean and the ticket is solved remotely;
-- * after a repair, at the end of the visit (85% into it, est.): the access again.
-- Optical levels follow the plant: the OLT port's transmit power (GPON 2.5-4.5 dBm, XGS-PON
-- 3.0-5.0, est.; ITU-T G.984.2 class B+/C+ and G.9807.1), the two 1:8 splitters (10.2-10.7 dB
-- each, est.), fibre loss over the feeder, distribution cable and drop (0.30 dB/km downstream
-- and 0.38 upstream on GPON, 0.28 and 0.40 on XGS-PON, splices included, est.) and 1.2-1.8 dB of
-- connectors (est.). Speed tests reach 90-97% of the plan downstream and 92-98% upstream (est.),
-- with the OLT's latency of the day (W_OLT_KPI_DAY) plus 0.5-1.5 ms; DSL sync falls with the
-- line's attenuation (est.).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_NETOPS_LINE_TEST AS
WITH p AS (
  SELECT DATEADD(day, 1, END_DATE)::TIMESTAMP_NTZ AS END_TS FROM W_PARAM
), fib AS (
  SELECT o.LINE_N, o.DEVICE_N, o.OLT_N, o.TREE_N, o.TECH, pb.BOX_N,
         (fe.LENGTH_M + di.LENGTH_M + 15 + 60 * SYN_U(o.CUST_N, '99g_drop')) / 1000 AS PATH_KM
  FROM W_ONT o
  JOIN W_PREMISE_BOX pb ON pb.CUST_N = o.CUST_N
  JOIN W_BOX_PLANT bp ON bp.BOX_N = pb.BOX_N
  JOIN W_CABLE fe ON fe.CABLE_N = bp.FEEDER_CABLE_N
  JOIN W_CABLE di ON di.CABLE_N = bp.DIST_CABLE_N
), inst AS (
  SELECT w.WORK_ORDER_N, w.CUST_N, i.LINE_N, v.ARRIVED_TS, 60 * v.DURATION_H AS DUR_MIN, vo.VOICE_LINE_N
  FROM W_WORK_ORDER w
  JOIN W_VISIT v ON v.WORK_ORDER_N = w.WORK_ORDER_N AND NOT v.FAILED
  JOIN W_ORDER_ITEM i ON i.ORDER_N = w.ORDER_N AND i.NEEDS_VISIT AND i.LINE_TYPE = 'BROADBAND'
  LEFT JOIN (SELECT ORDER_N, MIN(LINE_N) AS VOICE_LINE_N FROM W_ORDER_ITEM WHERE LINE_TYPE = 'FIXED_VOICE' GROUP BY 1) vo ON vo.ORDER_N = w.ORDER_N
  WHERE w.WORK_TYPE = 'INSTALACAO'
  QUALIFY ROW_NUMBER() OVER (PARTITION BY w.WORK_ORDER_N ORDER BY v.VISIT_K DESC, i.LINE_N) = 1
), rep AS (
  SELECT w.WORK_ORDER_N, w.TICKET_N, w.CUST_N, v.ARRIVED_TS, 60 * v.DURATION_H AS DUR_MIN, l.LINE_N
  FROM W_WORK_ORDER w
  JOIN W_TICKET t ON t.TICKET_N = w.TICKET_N
  JOIN W_VISIT v ON v.WORK_ORDER_N = w.WORK_ORDER_N AND NOT v.FAILED
  JOIN W_LINE l ON l.CUST_N = w.CUST_N AND l.LINE_TYPE = 'BROADBAND' AND t.OPENED_TS::DATE BETWEEN l.START_DATE AND COALESCE(l.END_DATE, '9999-12-31')
  WHERE w.WORK_TYPE = 'REPARACAO'
  QUALIFY ROW_NUMBER() OVER (PARTITION BY w.WORK_ORDER_N ORDER BY v.VISIT_K DESC, l.LINE_N) = 1
), tk AS (
  SELECT t.TICKET_N, t.CUST_N, t.OPENED_TS, DATEADD(second, ROUND(60 * (2 + 6 * SYN_U(t.TICKET_N, '99g_tkt')))::INT, t.OPENED_TS) AS TS,
         rw.WORK_ORDER_N AS REPAIR_WO
  FROM W_TICKET t
  LEFT JOIN (SELECT TICKET_N, MIN(WORK_ORDER_N) AS WORK_ORDER_N FROM W_WORK_ORDER WHERE WORK_TYPE = 'REPARACAO' GROUP BY 1) rw ON rw.TICKET_N = t.TICKET_N
  WHERE t.REASON = 'Avaria técnica'
), tk_line AS (
  -- the broadband access held that day (as the repair work order takes it), else the first mobile line
  SELECT tk.*, l.LINE_N, l.LINE_TYPE
  FROM tk JOIN W_LINE l ON l.CUST_N = tk.CUST_N AND (l.LINE_TYPE = 'BROADBAND' OR (l.LINE_TYPE = 'MOBILE' AND l.COMPONENT <> 'M2M_1GB'))
   AND tk.OPENED_TS::DATE BETWEEN l.START_DATE AND COALESCE(l.END_DATE, '9999-12-31')
  QUALIFY ROW_NUMBER() OVER (PARTITION BY tk.TICKET_N ORDER BY IFF(l.LINE_TYPE = 'BROADBAND', 0, 1), l.LINE_N) = 1
), tk_cut AS (
  SELECT DISTINCT x.TICKET_N
  FROM tk_line x JOIN W_FIXED_OUTAGE f ON f.LINE_N = x.LINE_N AND x.TS >= f.DOWN_FROM AND x.TS < f.DOWN_TO
  WHERE x.LINE_TYPE = 'BROADBAND'
), tk_site AS (
  SELECT x.TICKET_N, ls.SITE_N, MAX(IFF(o.OUTAGE_N IS NOT NULL, 1, 0)) AS SITE_DOWN
  FROM tk_line x
  JOIN W_LINE_SITE ls ON ls.LINE_N = x.LINE_N
  LEFT JOIN W_SITE_OUTAGE o ON o.SITE_N = ls.SITE_N AND x.TS >= o.DOWN_FROM AND x.TS < o.DOWN_TO
  WHERE x.LINE_TYPE = 'MOBILE'
  GROUP BY 1, 2
), t AS (
  SELECT 1 AS TRIG_K, 'INSTALACAO'::VARCHAR AS TRIGGER_KIND, i.WORK_ORDER_N AS SRC_N, i.WORK_ORDER_N, NULL::NUMBER(38, 0) AS TICKET_N, i.CUST_N, i.LINE_N,
         IFF(l.COMPONENT LIKE 'FIBRE%', 1, 2) AS SPEC_K, DATEADD(second, ROUND(60 * 0.60 * i.DUR_MIN)::INT, i.ARRIVED_TS) AS TS0, 'OK'::VARCHAR AS OUTCOME
  FROM inst i JOIN W_LINE l ON l.LINE_N = i.LINE_N
  UNION ALL
  SELECT 1, 'INSTALACAO', i.WORK_ORDER_N, i.WORK_ORDER_N, NULL, i.CUST_N, i.LINE_N, 3, DATEADD(second, ROUND(60 * 0.72 * i.DUR_MIN)::INT, i.ARRIVED_TS), 'OK'
  FROM inst i
  UNION ALL
  SELECT 1, 'INSTALACAO', i.WORK_ORDER_N, i.WORK_ORDER_N, NULL, i.CUST_N, i.VOICE_LINE_N, 4, DATEADD(second, ROUND(60 * 0.80 * i.DUR_MIN)::INT, i.ARRIVED_TS), 'OK'
  FROM inst i WHERE i.VOICE_LINE_N IS NOT NULL
  UNION ALL
  SELECT 2, 'AVARIA', x.TICKET_N, x.REPAIR_WO, x.TICKET_N, x.CUST_N, x.LINE_N,
         CASE WHEN x.LINE_TYPE = 'MOBILE' THEN 5 WHEN l.COMPONENT LIKE 'FIBRE%' THEN 1 ELSE 2 END, x.TS,
         CASE WHEN x.LINE_TYPE = 'MOBILE' THEN CASE WHEN ts.SITE_DOWN = 1 THEN 'SITE_EM_BAIXO' WHEN SYN_U(x.TICKET_N, '99g_tkm') < 0.15 THEN 'SEM_REGISTO' ELSE 'OK' END
              WHEN c.TICKET_N IS NOT NULL THEN 'CORTE_REDE'
              WHEN x.REPAIR_WO IS NOT NULL AND l.COMPONENT LIKE 'FIBRE%' THEN
                CASE WHEN SYN_U(x.TICKET_N, '99g_tkf') < 0.40 THEN 'LOS' WHEN SYN_U(x.TICKET_N, '99g_tkf') < 0.75 THEN 'POTENCIA_BAIXA' ELSE 'ONT_SEM_RESPOSTA' END
              WHEN x.REPAIR_WO IS NOT NULL THEN IFF(SYN_U(x.TICKET_N, '99g_tkf') < 0.55, 'SEM_SINCRONISMO', 'RUIDO')
              ELSE 'OK' END
  FROM tk_line x
  JOIN W_LINE l ON l.LINE_N = x.LINE_N
  LEFT JOIN tk_cut c ON c.TICKET_N = x.TICKET_N
  LEFT JOIN tk_site ts ON ts.TICKET_N = x.TICKET_N
  UNION ALL
  SELECT 3, 'FECHO_REPARACAO', r.WORK_ORDER_N, r.WORK_ORDER_N, r.TICKET_N, r.CUST_N, r.LINE_N, IFF(l.COMPONENT LIKE 'FIBRE%', 1, 2),
         DATEADD(second, ROUND(60 * 0.85 * r.DUR_MIN)::INT, r.ARRIVED_TS), 'OK'
  FROM rep r JOIN W_LINE l ON l.LINE_N = r.LINE_N
), m AS (
  SELECT t.*, DATEADD(hour, IFF(g.G0 IS NULL, 0, 1), t.TS0) AS TS, SYN_U2(t.SRC_N, t.TRIG_K * 10 + t.SPEC_K, '99g_tst') AS U,
         l.COMPONENT, cn.DOWNLOAD_MBPS, f.OLT_N, f.TREE_N, f.TECH, f.PATH_KM,
         IFF(f.TECH = 'XGS-PON', 3.0, 2.5) + 2.0 * SYN_U(f.TREE_N, '99g_otx') AS OLT_TX,
         20.4 + 0.5 * SYN_U(f.TREE_N, '99g_spl1') + 0.5 * SYN_U(f.BOX_N, '99g_spl2') + 1.2 + 0.6 * SYN_U(t.LINE_N, '99g_conn') AS LOSS_FIXED,
         IFF(f.TECH = 'XGS-PON', 5.0 + 2.5 * SYN_U(f.DEVICE_N, '99g_ontx'), 1.5 + 2.0 * SYN_U(f.DEVICE_N, '99g_ontx')) AS ONT_TX,
         10 + 35 * SYN_U(t.LINE_N, '99g_att') AS ATTEN
  FROM t
  JOIN W_LINE l ON l.LINE_N = t.LINE_N
  LEFT JOIN (SELECT DISTINCT COMPONENT, TRY_TO_NUMBER(REGEXP_SUBSTR(COMPONENT, '[0-9]+$')) AS DOWNLOAD_MBPS FROM W_LINE WHERE LINE_TYPE = 'BROADBAND') cn
         ON cn.COMPONENT = l.COMPONENT
  LEFT JOIN fib f ON f.LINE_N = t.LINE_N AND t.SPEC_K IN (1, 3)
  LEFT JOIN W_DST_GAP g ON t.TS0 >= g.G0 AND t.TS0 < g.G1
)
SELECT ROW_NUMBER() OVER (ORDER BY m.TRIG_K, m.SRC_N, m.SPEC_K) AS TEST_N, m.TRIGGER_KIND, m.SPEC_K, m.WORK_ORDER_N, m.TICKET_N,
       m.CUST_N, m.LINE_N, m.TS, m.OUTCOME, m.OLT_N, m.TECH,
       -- optical (spec 1): levels at the ONT and at the OLT, and the ranged distance; a low-power
       -- fault (a dirty connector, a bent or crushed fibre) puts both 7-12 dB down and always below
       -- -28.5 dBm, the operating margin of a class C+ port (sensitivity -30 dBm, est.)
       IFF(m.SPEC_K = 1 AND m.OUTCOME IN ('OK', 'POTENCIA_BAIXA'),
           ROUND(IFF(m.OUTCOME = 'POTENCIA_BAIXA', LEAST(-28.6 - 3 * SYN_U2(m.SRC_N, m.SPEC_K, '99g_lowf'), m.OLT_TX - m.LOSS_FIXED
                     - IFF(m.TECH = 'XGS-PON', 0.28, 0.30) * m.PATH_KM - 7 - 5 * SYN_U2(m.SRC_N, m.SPEC_K, '99g_lowp')),
                     m.OLT_TX - m.LOSS_FIXED - IFF(m.TECH = 'XGS-PON', 0.28, 0.30) * m.PATH_KM + 0.3 * (m.U - 0.5)), 2), NULL)::NUMBER(6, 2) AS RX_DBM,
       IFF(m.SPEC_K = 1 AND m.OUTCOME IN ('OK', 'POTENCIA_BAIXA'), ROUND(m.ONT_TX, 2), NULL)::NUMBER(6, 2) AS TX_DBM,
       IFF(m.SPEC_K = 1 AND m.OUTCOME IN ('OK', 'POTENCIA_BAIXA'),
           ROUND(IFF(m.OUTCOME = 'POTENCIA_BAIXA', LEAST(-28.6 - 3 * SYN_U2(m.SRC_N, m.SPEC_K, '99g_lowo'), m.ONT_TX - m.LOSS_FIXED
                     - IFF(m.TECH = 'XGS-PON', 0.40, 0.38) * m.PATH_KM - 7 - 5 * SYN_U2(m.SRC_N, m.SPEC_K, '99g_lowp')),
                     m.ONT_TX - m.LOSS_FIXED - IFF(m.TECH = 'XGS-PON', 0.40, 0.38) * m.PATH_KM + 0.3 * (SYN_U2(m.SRC_N, m.SPEC_K, '99g_orx') - 0.5)), 2),
           NULL)::NUMBER(6, 2) AS OLT_RX_DBM,
       IFF(m.SPEC_K = 1 AND m.OUTCOME IN ('OK', 'POTENCIA_BAIXA'), ROUND(m.PATH_KM, 2), NULL)::NUMBER(6, 2) AS DIST_KM,
       -- DSL (spec 2): sync, noise margin and attenuation
       IFF(m.SPEC_K IN (2, 3) AND m.COMPONENT LIKE 'DSL%' AND m.OUTCOME NOT IN ('SEM_SINCRONISMO', 'CORTE_REDE'),
           ROUND(LEAST(30720, GREATEST(4096, 52000 - 900 * m.ATTEN)) * (0.97 + 0.03 * m.U) * IFF(m.OUTCOME = 'RUIDO', 0.5, 1)), NULL)::NUMBER(9, 0) AS SYNC_DOWN_KBPS,
       IFF(m.SPEC_K IN (2, 3) AND m.COMPONENT LIKE 'DSL%' AND m.OUTCOME NOT IN ('SEM_SINCRONISMO', 'CORTE_REDE'),
           ROUND(LEAST(3072, GREATEST(768, 5200 - 80 * m.ATTEN)) * IFF(m.OUTCOME = 'RUIDO', 0.5, 1)), NULL)::NUMBER(9, 0) AS SYNC_UP_KBPS,
       IFF(m.SPEC_K = 2 AND m.OUTCOME NOT IN ('SEM_SINCRONISMO', 'CORTE_REDE'), ROUND(IFF(m.OUTCOME = 'RUIDO', 0.5 + 2 * m.U, 6 + 6 * m.U), 1), NULL)::NUMBER(5, 1) AS SNR_DB,
       IFF(m.SPEC_K = 2, ROUND(m.ATTEN, 1), NULL)::NUMBER(5, 1) AS ATTEN_DB,
       -- speed (spec 3)
       IFF(m.SPEC_K = 3, ROUND(IFF(m.COMPONENT LIKE 'FIBRE%', m.DOWNLOAD_MBPS * (0.90 + 0.07 * m.U),
                                   0.88 * LEAST(30720, GREATEST(4096, 52000 - 900 * m.ATTEN)) * (0.97 + 0.03 * m.U) / 1024), 1), NULL)::NUMBER(8, 1) AS DOWN_MBPS,
       IFF(m.SPEC_K = 3, ROUND(IFF(m.COMPONENT LIKE 'FIBRE%', m.DOWNLOAD_MBPS * IFF(m.TECH = 'XGS-PON', 1, 0.5) * (0.92 + 0.06 * SYN_U2(m.SRC_N, 3, '99g_up')),
                                   0.88 * LEAST(3072, GREATEST(768, 5200 - 80 * m.ATTEN)) / 1024), 1), NULL)::NUMBER(8, 1) AS UP_MBPS,
       IFF(m.SPEC_K = 3, ROUND(IFF(m.COMPONENT LIKE 'FIBRE%', COALESCE(k.LATENCY_MS, 2.0) + 0.5 + SYN_U2(m.SRC_N, 3, '99g_lat'),
                                   12 + 8 * SYN_U2(m.SRC_N, 3, '99g_lat')), 1), NULL)::NUMBER(6, 1) AS LATENCY_MS,
       -- VoIP (spec 4)
       IFF(m.SPEC_K = 4, ROUND(4.1 + 0.3 * m.U, 2), NULL)::NUMBER(4, 2) AS MOS,
       -- mobile (spec 5): the home site and a cell of it serving that day
       IFF(m.SPEC_K = 5, ts.SITE_N, NULL) AS SITE_N, IFF(m.SPEC_K = 5, ce.CELL_NAME, NULL)::VARCHAR AS CELL_NAME,
       IFF(m.SPEC_K = 5 AND m.OUTCOME = 'OK', 1 + FLOOR(59 * m.U), NULL)::NUMBER(4, 0) AS LAST_SEEN_MIN
FROM m
CROSS JOIN p
LEFT JOIN W_OLT_KPI_DAY k ON m.SPEC_K = 3 AND k.OLT_N = m.OLT_N AND k.D = m.TS::DATE
LEFT JOIN tk_site ts ON m.SPEC_K = 5 AND ts.TICKET_N = m.TICKET_N
LEFT JOIN (SELECT SITE_N, CELL_NAME, START_DATE FROM W_CELL QUALIFY ROW_NUMBER() OVER (PARTITION BY SITE_N ORDER BY START_DATE, CELL_N) = 1) ce
       ON m.SPEC_K = 5 AND ce.SITE_N = ts.SITE_N
WHERE m.TS < p.END_TS;

-- -----------------------------------------------------------------------------
-- K. Revenue assurance: the team (est.: a manager and three analysts in the finance division,
-- and the internal auditor who audits it), its objectives for the measures of the six controls
-- of semantic/2e_revenue_assurance.sql, and its reviews of the controls. No Portuguese operator
-- publishes its revenue assurance objectives: they are estimates (est.), counts per month of use
-- for the company at full size, scaled with the world (W_PARAM.SCALE), except the roaming gap,
-- a share of the lines the network saw. A value above its target plus the tolerance breaches the
-- objective. The reviews assess each control's design and what it finds month by month; none
-- uses the answer key the semantic layer scores the controls against.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_NETOPS_RA_STAFF AS
WITH v AS (
  SELECT K::NUMBER(2, 0) AS K, ROLE::VARCHAR AS ROLE, UNIT::VARCHAR AS UNIT, GENDER::VARCHAR AS GENDER, BIRTH_YEAR::NUMBER(4, 0) AS BIRTH_YEAR,
         HIRE_DATE::DATE AS HIRE_DATE
  FROM VALUES
    (1, 'Responsável de garantia de receita', 'Direção Financeira', 'F', 1978, '2016-03-01'),
    (2, 'Analista de garantia de receita', 'Direção Financeira', 'M', 1986, '2019-09-02'),
    (3, 'Analista de garantia de receita', 'Direção Financeira', 'F', 1991, '2021-02-01'),
    (4, 'Analista de garantia de receita', 'Direção Financeira', 'M', 1994, '2023-06-01'),
    (5, 'Auditora interna', 'Auditoria Interna', 'F', 1982, '2018-01-08')
    AS t (K, ROLE, UNIT, GENDER, BIRTH_YEAR, HIRE_DATE)
)
SELECT v.K, v.ROLE, v.UNIT, v.GENDER, DATEADD(day, FLOOR(365 * SYN_U(v.K, '99g_rabd'))::INT, DATE_FROM_PARTS(v.BIRTH_YEAR, 1, 1)) AS BIRTH_DATE,
       v.HIRE_DATE, fn.ITEM::VARCHAR AS GIVEN_NAME, (s1.ITEM || ' ' || s2.ITEM)::VARCHAR AS FAMILY_NAMES,
       ('SNW-F' || LPAD(v.K::VARCHAR, 4, '0'))::VARCHAR AS STAFF_NO,
       ('ra.' || REPLACE(SYN_ASCII(fn.ITEM), ' ', '') || '.' || REPLACE(SYN_ASCII(s2.ITEM), ' ', ''))::VARCHAR AS USER_ID
FROM v
JOIN W_PICK fn ON fn.LIST = 'FN_' || v.GENDER || '_' || (FLOOR(v.BIRTH_YEAR / 10) * 10)::INT AND fn.B = SYN_B(v.K, '99g_rafn')
JOIN W_PICK s1 ON s1.LIST = 'SURNAME' AND s1.B = SYN_B(v.K, '99g_rasn1')
JOIN W_PICK s2 ON s2.LIST = 'SURNAME' AND s2.B = SYN_B(v.K, '99g_rasn2');

-- J is the measure of loads/accounts_links.py the objective sets a target for (1-6 the findings of
-- RA-01 to RA-06, 21 the daily roaming gap); targets, tolerances and periods (est.).
CREATE OR REPLACE TABLE W_NETOPS_RA_OBJECTIVE AS
SELECT v.OBJ_K::NUMBER(2, 0) AS OBJ_K, v.J::NUMBER(3, 0) AS J, v.CONTROL_K::NUMBER(2, 0) AS CONTROL_K, v.NAME::VARCHAR AS NAME,
       v.DESCRIPTION::VARCHAR AS DESCRIPTION,
       IFF(v.IS_SHARE, v.TARGET, ROUND(v.TARGET * p.SCALE))::NUMBER(9, 0) AS TARGET, v.IS_SHARE::BOOLEAN AS IS_SHARE,
       v.COMPARATOR::VARCHAR AS COMPARATOR, v.PERIOD::VARCHAR AS CONFORMANCE_PERIOD, v.THRESHOLD_PCT::NUMBER(3, 0) AS THRESHOLD_PCT,
       v.TOLERANCE_PCT::NUMBER(3, 0) AS TOLERANCE_PCT, v.TOLERANCE_PERIOD::VARCHAR AS TOLERANCE_PERIOD, v.GRACE::NUMBER(2, 0) AS GRACE_PERIODS,
       p.START_DATE AS VALID_FROM
FROM VALUES
  (1, 1, 1, 'RA-01 Faturado mais tarde: ocorrências por mês de utilização',
      'Consumos tarifados faturados numa fatura posterior à do seu mês, por mês de utilização: no máximo 15 000 por mês com a empresa toda',
      15000, FALSE, '<=', 'Mês de utilização', 90, 10, 'Mês de utilização', 0),
  (2, 2, 2, 'RA-02 Por faturar após fatura: ocorrências por mês de utilização',
      'Nenhum consumo tarifado pode ficar por faturar depois de sair uma fatura posterior ao seu mês', 0, FALSE, '<=', 'Mês de utilização', 0, 0, 'Mês de utilização', 0),
  (3, 3, 3, 'RA-03 Prescrito: ocorrências por mês de utilização',
      'Nenhum consumo pode prescrever sem ser faturado (Lei 23/96, artigo 10.º)', 0, FALSE, '<=', 'Mês de utilização', 0, 0, 'Mês de utilização', 0),
  (4, 4, 4, 'RA-04 Após a fatura final: ocorrências por mês de utilização',
      'Nenhum consumo pode ser tarifado depois da fatura final da conta', 0, FALSE, '<=', 'Mês de utilização', 0, 0, 'Mês de utilização', 0),
  (5, 5, 5, 'RA-05 Conta órfã: contas de faturação sem cliente',
      'Nenhuma conta de faturação pode existir sem cliente que a detenha', 0, FALSE, '<=', 'Execução do controlo', 0, 0, 'Execução do controlo', 0),
  (6, 6, 6, 'RA-06 Cliente duplicado: indivíduos duplicados',
      'Nenhum indivíduo pode ter o NIF de outro', 0, FALSE, '<=', 'Execução do controlo', 0, 0, 'Execução do controlo', 0),
  (7, 21, NULL, 'Lacuna diária de roaming fora da UE: linhas sem dia tarifado',
      'Linhas em roaming fora da UE que a rede viu e ainda sem dia tarifado: no máximo 5% das linhas vistas no país nesse dia',
      5, TRUE, '<=', 'Dia e país', 80, 0, 'Dia', 1)
  AS v (OBJ_K, J, CONTROL_K, NAME, DESCRIPTION, TARGET, IS_SHARE, COMPARATOR, PERIOD, THRESHOLD_PCT, TOLERANCE_PCT, TOLERANCE_PERIOD, GRACE)
CROSS JOIN W_PARAM p;

-- The team's reviews of its controls (est.): a coverage assessment with internal audit, half-
-- yearly effectiveness reviews, internal audit's yearly audit and a trend analysis of summer
-- roaming. Each item assesses a control (RA-0k) or the roaming gap (LACUNA); its result, and
-- the recommendation it made with its outcome.
CREATE OR REPLACE TABLE W_NETOPS_RA_REVIEW AS
SELECT REVIEW_N::NUMBER(2, 0) AS REVIEW_N, REVIEW_TYPE::VARCHAR AS REVIEW_TYPE, NAME::VARCHAR AS NAME, CREATED::DATE AS CREATED,
       STARTED::DATE AS STARTED, COMPLETED::DATE AS COMPLETED, PERIOD_FROM::DATE AS PERIOD_FROM, PERIOD_TO::DATE AS PERIOD_TO,
       DESCRIPTION::VARCHAR AS DESCRIPTION
FROM VALUES
  (1, 'Cobertura', 'Avaliação de cobertura dos controlos de garantia de receita', '2025-01-06', '2025-01-13', '2025-03-14', '2024-10-01', '2024-12-31',
      'Avaliação, com a Auditoria Interna, dos seis controlos de garantia de receita e dos fluxos de faturação que não cobrem'),
  (2, 'Eficácia', 'Revisão semestral da eficácia dos controlos - 1.º semestre de 2025', '2025-07-01', '2025-07-07', '2025-08-29', '2025-01-01', '2025-06-30',
      'Funcionamento e resultados de cada controlo e da lacuna diária de roaming no semestre'),
  (3, 'Eficácia', 'Revisão semestral da eficácia dos controlos - 2.º semestre de 2025', '2026-01-05', '2026-01-12', '2026-02-27', '2025-07-01', '2025-12-31',
      'Funcionamento e resultados de cada controlo e da lacuna diária de roaming no semestre'),
  (4, 'Auditoria', 'Auditoria interna à garantia de receita de 2025', '2026-03-02', '2026-03-09', '2026-04-30', '2025-01-01', '2025-12-31',
      'Auditoria anual da Auditoria Interna aos controlos, objetivos e recomendações de garantia de receita'),
  (5, 'Eficácia', 'Revisão semestral da eficácia dos controlos - 1.º semestre de 2026', '2026-07-01', '2026-07-06', '2026-08-28', '2026-01-01', '2026-06-30',
      'Funcionamento e resultados de cada controlo e da lacuna diária de roaming no semestre'),
  (6, 'Análise de tendência', 'Análise de tendência do roaming fora da UE no verão de 2026', '2026-09-14', '2026-09-21', '2026-10-23', '2026-06-01', '2026-08-31',
      'Comparação dos picos de julho e agosto de 2026 com os de 2025 no controlo RA-01 e na lacuna diária de roaming')
  AS t (REVIEW_N, REVIEW_TYPE, NAME, CREATED, STARTED, COMPLETED, PERIOD_FROM, PERIOD_TO, DESCRIPTION);

CREATE OR REPLACE TABLE W_NETOPS_RA_REVIEW_ITEM AS
WITH v AS (
  SELECT REVIEW_N::NUMBER(2, 0) AS REVIEW_N, ITEM_K::NUMBER(2, 0) AS ITEM_K, PARAM::VARCHAR AS PARAM, RESULT::VARCHAR AS RESULT,
         RECOMMENDATION::VARCHAR AS RECOMMENDATION, REC_STATUS::VARCHAR AS REC_STATUS
  FROM VALUES
    (1, 1, 'RA-01', 'Identifica o roaming faturado numa fatura posterior; não cobre o roaming pré-pago, que não tem fatura',
        'Medir o atraso dos registos TAP também no pré-pago, registando a data de chegada de cada ficheiro', 'Em avaliação'),
    (1, 2, 'RA-02', 'Adequado: compara os consumos por faturar com a última fatura emitida ao cliente', NULL, NULL),
    (1, 3, 'RA-03', 'Adequado: aplica o prazo de seis meses da Lei 23/96 (artigo 10.º) aos consumos tarifados tarde', NULL, NULL),
    (1, 4, 'RA-04', 'Adequado para as contas encerradas com fatura final emitida', NULL, NULL),
    (1, 5, 'RA-05', 'Identifica as contas de faturação sem cliente herdadas da migração de 2019 do sistema de faturação anterior',
        'Planear a limpeza das contas sem cliente, depois de confirmar que não têm saldo nem consumos', 'Aprovada'),
    (1, 6, 'RA-06', 'Agrupa os indivíduos pelos oito primeiros dígitos do NIF, pelo que também apanha os NIF com o dígito de controlo errado', NULL, NULL),
    (1, 7, 'LACUNA', 'Sem medida para o roaming fora da UE cujos registos TAP ainda não chegaram: só se vê comparando as linhas que a rede vê no estrangeiro com as tarifadas',
        'Criar a medida diária da lacuna de roaming por país fora da UE', 'Adotada'),
    (2, 1, 'RA-01', 'Eficaz: o roaming faturado mais tarde concentra-se nos meses de mais viagens e é faturado nas faturas seguintes', NULL, NULL),
    (2, 2, 'RA-02', 'Sem ocorrências no semestre', NULL, NULL),
    (2, 3, 'RA-03', 'Ocorrências todos os meses: receita perdida por registos TAP recebidos mais de seis meses depois do consumo',
        'Reclamar aos parceiros de roaming os ficheiros TAP enviados fora do prazo acordado', 'Adotada'),
    (2, 4, 'RA-04', 'Ocorrências todos os meses, de baixo valor', NULL, NULL),
    (2, 5, 'RA-05', 'Contas sem cliente iguais às da avaliação de cobertura: limpeza por executar', NULL, NULL),
    (2, 6, 'RA-06', 'Clientes duplicados por unificar: cópias do sistema de faturação e de um antigo sistema das lojas',
        'Unificar os duplicados com a equipa de qualidade de dados', 'Aprovada'),
    (2, 7, 'LACUNA', 'A medida mostra a lacuna diária por país; parte dos registos em falta chega nas semanas seguintes', NULL, NULL),
    (3, 1, 'RA-01', 'Julho e agosto acima do objetivo mensal; os consumos foram faturados nas faturas seguintes, sem perda de receita',
        'Aplicar uma tolerância sazonal em julho e agosto', 'Rejeitada: mantém-se o objetivo e analisam-se os meses acima dele'),
    (3, 2, 'RA-02', 'Sem ocorrências no semestre', NULL, NULL),
    (3, 3, 'RA-03', 'Ocorrências todos os meses, mais no verão', NULL, NULL),
    (3, 4, 'RA-04', 'Ocorrências todos os meses, de baixo valor', NULL, NULL),
    (3, 5, 'RA-05', 'Limpeza das contas sem cliente adiada para 2026', NULL, NULL),
    (3, 6, 'RA-06', 'Unificação dos duplicados por iniciar', NULL, NULL),
    (3, 7, 'LACUNA', 'Lacuna maior em agosto, nos destinos de férias fora da UE', NULL, NULL),
    (4, 1, 'RA-01', 'Objetivo e tolerância documentados; meses acima do objetivo analisados nas revisões semestrais', NULL, NULL),
    (4, 2, 'RA-02', 'Sem ocorrências em 2025; desenho verificado', NULL, NULL),
    (4, 3, 'RA-03', 'Receita perdida por prescrição em todos os meses de 2025; reclamações aos parceiros em curso',
        'Medir o tempo de chegada dos ficheiros TAP por parceiro de roaming', 'Em avaliação'),
    (4, 4, 'RA-04', 'Receita perdida depois da fatura final em todos os meses de 2025',
        'Impedir a tarifação de consumos de contas com fatura final emitida e encaminhá-los para análise', 'Em avaliação'),
    (4, 5, 'RA-05', 'Limpeza das contas sem cliente aprovada em 2025 e ainda por executar',
        'Executar a limpeza das contas sem cliente até ao fim de 2026', 'Aprovada'),
    (4, 6, 'RA-06', 'Duplicados por unificar desde 2025',
        'Impedir a criação de um indivíduo com um NIF que já existe no sistema de faturação', 'Aprovada'),
    (4, 7, 'LACUNA', 'Medida em produção desde a avaliação de cobertura; a lacuna não abre casos, porque não há registo a faturar', NULL, NULL),
    (5, 1, 'RA-01', 'Dentro do objetivo em todos os meses do semestre', NULL, NULL),
    (5, 2, 'RA-02', 'Sem ocorrências no semestre', NULL, NULL),
    (5, 3, 'RA-03', 'Ocorrências de janeiro a abril; os meses seguintes ainda não prescreveram', NULL, NULL),
    (5, 4, 'RA-04', 'Ocorrências todos os meses, de baixo valor', NULL, NULL),
    (5, 5, 'RA-05', 'Contas sem cliente por limpar', NULL, NULL),
    (5, 6, 'RA-06', 'Duplicados por unificar', NULL, NULL),
    (5, 7, 'LACUNA', 'Sem alteração relevante face a 2025', NULL, NULL),
    (6, 1, 'RA-01', 'Julho e agosto de 2026 acima do objetivo, como em 2025; setembro de volta ao nível habitual', NULL, NULL),
    (6, 2, 'LACUNA', 'Lacuna de agosto semelhante à de 2025',
        'Reforçar o acompanhamento dos parceiros dos destinos de verão fora da UE', 'Adotada')
    AS t (REVIEW_N, ITEM_K, PARAM, RESULT, RECOMMENDATION, REC_STATUS)
)
-- items worked one after the other, three days apart, each in 10-20 days within the review
SELECT v.*, IFF(v.PARAM = 'LACUNA', 21, RIGHT(v.PARAM, 1)::INT)::NUMBER(3, 0) AS J,
       LEAST(DATEADD(day, 3 * (v.ITEM_K - 1), r.STARTED), r.COMPLETED) AS STARTED,
       LEAST(DATEADD(day, 3 * (v.ITEM_K - 1) + 10 + FLOOR(11 * SYN_U(v.REVIEW_N * 100 + v.ITEM_K, '99g_raitem'))::INT, r.STARTED), r.COMPLETED) AS COMPLETED
FROM v JOIN W_NETOPS_RA_REVIEW r ON r.REVIEW_N = v.REVIEW_N;

CREATE OR REPLACE TABLE W_NETOPS_RA_REVIEWER AS
SELECT REVIEW_N::NUMBER(2, 0) AS REVIEW_N, STAFF_K::NUMBER(2, 0) AS STAFF_K
FROM VALUES (1, 1), (1, 2), (1, 5), (2, 1), (2, 2), (2, 3), (3, 1), (3, 3), (3, 4), (4, 5), (4, 1), (5, 1), (5, 2), (5, 4), (6, 2), (6, 3)
  AS t (REVIEW_N, STAFF_K);

-- -----------------------------------------------------------------------------
-- Check: the facts agree with the records they rest on; nothing after the data or in the
-- skipped summer-time hour. Every test is relative, so it holds at any scale.
-- -----------------------------------------------------------------------------
SELECT CASE
  WHEN (SELECT COUNT(*) FROM W_NETOPS_MASTER) <> (SELECT COUNT(DISTINCT EVENT_KEY) FROM (SELECT EVENT_KEY FROM W_SITE_OUTAGE WHERE EVENT_KEY IS NOT NULL
                                                    UNION ALL SELECT EVENT_KEY FROM W_FIXED_OUTAGE))
    OR (SELECT COUNT(*) FROM W_NETOPS_MASTER WHERE DECLARED_TS < FIRST_DOWN OR DECLARED_TS >= DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM))) > 0
    THEN 'CHECK FAILED (network ops): a mass-outage event without exactly one master problem, or one declared outside its event'
  WHEN (SELECT COUNT(*) FROM W_SITE_OUTAGE) <> (SELECT COUNT(*) FROM W_NETOPS_TRACK WHERE PROBLEM_KIND = 'SITE' AND STEP = 1)
    OR (SELECT COUNT(*) FROM W_NETOPS_TRACK t JOIN W_SITE_OUTAGE o ON o.OUTAGE_N = t.OUTAGE_N
        WHERE t.TS < o.DOWN_FROM OR (t.STEP = 5 AND t.TS <> o.DOWN_TO) OR (t.STEP = 6 AND t.TS <= o.DOWN_TO)) > 0
    OR (SELECT COUNT(*) FROM W_NETOPS_TRACK WHERE TS >= DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM))) > 0
    THEN 'CHECK FAILED (network ops): a site outage without its tracking, or a step outside its outage or after the data'
  WHEN (SELECT COUNT(*) FROM W_NETOPS_ALARM_NOTE n JOIN W_ALARM a ON a.ALARM_N = n.ALARM_N
        WHERE n.TS < a.RAISED OR a.IS_PLANNED OR a.SEVERITY NOT IN ('critical', 'major') OR (n.K = 2 AND n.TS < a.CLEARED)) > 0
    THEN 'CHECK FAILED (network ops): an alarm note before its alarm, on an alarm no operator acknowledges, or a closing note before the clear'
  WHEN (SELECT COUNT(*) FROM W_NETOPS_OLT_FW a JOIN W_NETOPS_OLT_FW b ON b.OLT_N = a.OLT_N AND b.V = a.V + 1 WHERE a.VALID_TO <> b.VALID_FROM) > 0
    OR (SELECT COUNT(DISTINCT OLT_N) FROM W_NETOPS_OLT_FW) <> (SELECT COUNT(*) FROM W_OLT_CHASSIS)
    OR (SELECT COUNT(*) FROM W_NETOPS_CELL_CONFIG) <> (SELECT COUNT(*) FROM W_CELL)
    OR (SELECT COUNT(*) FROM W_NETOPS_CPE_CONFIG WHERE VALID_TO <= VALID_FROM) > 0
    OR (SELECT COUNT(DISTINCT DEVICE_N) FROM W_NETOPS_CPE_CONFIG) <> (SELECT COUNT(*) FROM W_DEVICE WHERE DEVICE_TYPE IN ('ONT_ROUTER', 'ROUTER_DSL'))
    THEN 'CHECK FAILED (network ops): a configuration missing, or versions out of order'
  WHEN (SELECT COUNT(*) FROM (SELECT r.CABLE_N, SUM(r.LENGTH_M) AS L FROM W_NETOPS_ROUTE_SECTION r WHERE r.VALID_TO IS NULL GROUP BY 1) x
        RIGHT JOIN W_CABLE c ON c.CABLE_N = x.CABLE_N WHERE COALESCE(x.L, -1) <> c.LENGTH_M) > 0
    OR (SELECT COUNT(*) FROM W_NETOPS_ROUTE_SECTION WHERE LENGTH_M <= 0 OR TRY_TO_GEOGRAPHY(GEOMETRY) IS NULL) > 0
    THEN 'CHECK FAILED (network ops): a cable route that does not add up to the cable, or a section without length or readable geometry'
  WHEN (SELECT COUNT(*) FROM W_NETOPS_CO_ADDRESS) <> (SELECT COUNT(*) FROM W_CO)
    OR (SELECT COUNT(*) FROM W_NETOPS_COOLING) <> (SELECT COUNT(*) FROM W_SITE) + (SELECT COUNT(*) FROM W_CO)
    THEN 'CHECK FAILED (network ops): a central office without its address, or a site or central office without its cooling unit'
  WHEN (SELECT COUNT(*) FROM W_NETOPS_CPE_RETURN WHERE RETURN_DATE < LINE_END OR RETURN_DATE > (SELECT END_DATE FROM W_PARAM)) > 0
    THEN 'CHECK FAILED (network ops): equipment returned before its line ended or after the data'
  WHEN (SELECT COUNT(*) FROM W_NETOPS_TRANSFER) <> (SELECT COUNT(*) FROM W_STOCK_REQUEST)
    OR (SELECT COUNT(*) FROM W_NETOPS_TRANSFER WHERE SHIPPED_DATE < REQUESTED_DATE OR SHIPPED_DATE >= DELIVERED_DATE OR FROM_LOC_N IS NULL AND KIND <> 'ARMAZEM_CENTRAL') > 0
    THEN 'CHECK FAILED (network ops): a stock request without its shipment, or one shipped before the request or after the delivery'
  WHEN (SELECT COUNT(*) FROM W_NETOPS_LINE_TEST t JOIN W_TICKET k ON k.TICKET_N = t.TICKET_N
        WHERE t.TRIGGER_KIND = 'AVARIA' AND (t.TS < k.OPENED_TS OR (t.WORK_ORDER_N IS NOT NULL AND t.SPEC_K IN (1, 2) AND t.OUTCOME = 'OK'))) > 0
    OR (SELECT COUNT(*) FROM W_NETOPS_LINE_TEST t JOIN W_VISIT v ON v.WORK_ORDER_N = t.WORK_ORDER_N AND NOT v.FAILED
        WHERE t.TRIGGER_KIND <> 'AVARIA' AND (t.TS < v.ARRIVED_TS OR t.TS > DATEADD(minute, 60 * v.DURATION_H + 60, v.ARRIVED_TS))) > 0
    OR (SELECT COUNT(*) FROM W_NETOPS_LINE_TEST WHERE TS >= DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM))) > 0
    OR (SELECT COUNT(*) FROM W_NETOPS_LINE_TEST WHERE SPEC_K = 1 AND ((OUTCOME = 'POTENCIA_BAIXA' AND RX_DBM >= -28.5) OR (OUTCOME = 'OK' AND RX_DBM < -30)
                                                                      OR (OUTCOME IN ('OK', 'POTENCIA_BAIXA') AND RX_DBM IS NULL))) > 0
    THEN 'CHECK FAILED (network ops): a line test outside its ticket or visit, a repaired fault that tested clean, or optical levels against the outcome'
  WHEN (SELECT COUNT(*) FROM W_NETOPS_RA_OBJECTIVE) <> 7
    OR (SELECT COUNT(*) FROM W_NETOPS_RA_REVIEW_ITEM WHERE STARTED > COMPLETED) > 0
    OR (SELECT COUNT(*) FROM W_NETOPS_RA_REVIEWER x JOIN W_NETOPS_RA_REVIEW r ON r.REVIEW_N = x.REVIEW_N
        JOIN W_NETOPS_RA_STAFF s ON s.K = x.STAFF_K WHERE s.HIRE_DATE > r.STARTED) > 0
    THEN 'CHECK FAILED (network ops): revenue assurance objectives, review items or reviewers out of order'
  WHEN (SELECT COUNT(*) FROM (SELECT TS FROM W_NETOPS_TRACK UNION ALL SELECT TS FROM W_NETOPS_ALARM_NOTE UNION ALL SELECT TS FROM W_NETOPS_LINE_TEST
                              UNION ALL SELECT TS FROM W_NETOPS_TRANSFER_STEP UNION ALL SELECT VALID_FROM FROM W_NETOPS_CPE_CONFIG) x
        JOIN W_DST_GAP g ON x.TS >= g.G0 AND x.TS < g.G1) > 0
    THEN 'CHECK FAILED (network ops): a time in the skipped summer-time hour'
  ELSE 'network ops OK: ' || (SELECT COUNT(*) FROM W_NETOPS_MASTER) || ' master problems, ' || (SELECT COUNT(*) FROM W_NETOPS_TRACK) || ' tracking records, '
       || (SELECT COUNT(*) FROM W_NETOPS_ALARM_NOTE) || ' alarm notes, ' || (SELECT COUNT(*) FROM W_NETOPS_CPE_CONFIG) || ' router and '
       || (SELECT COUNT(*) FROM W_NETOPS_OLT_FW) || ' OLT configurations, ' || (SELECT COUNT(*) FROM W_NETOPS_ROUTE_SECTION) || ' route sections, '
       || (SELECT COUNT(*) FROM W_NETOPS_COOLING) || ' cooling units, ' || (SELECT COUNT(*) FROM W_NETOPS_CPE_RETURN) || ' equipment returns, '
       || (SELECT COUNT(*) FROM W_NETOPS_TRANSFER) || ' stock transfers, ' || (SELECT COUNT(*) FROM W_NETOPS_LINE_TEST) || ' line tests, '
       || (SELECT COUNT(*) FROM W_NETOPS_RA_REVIEW) || ' revenue assurance reviews'
END;
