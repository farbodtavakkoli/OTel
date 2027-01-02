-- =============================================================================
-- SnowTelco world model, part 9k (data release V5): network projects and the steps behind
-- the installation and repair work orders. Built after every other layer: it reads the
-- quarterly capacity reviews (02_world_66, 02_world_69), the network work orders
-- (02_world_97), the work orders and visits (02_world_85, 02_world_86), the trouble tickets
-- and the fibre plant. It creates its own tables only and changes nothing before it.
-- * The network directorate (new facts): the network director, the head of network
--   planning, eight regional radio planning engineers and two transmission engineers. The
--   world had no network staff; the contact centre, account managers, dealers' agents and
--   contractors' technicians are other people's.
-- * Projects: every cell and backhaul upgrade a capacity review ordered is a project, with
--   its tasks and milestones (approval, design, work order, equipment, the works night, in
--   service, acceptance), its cost and its project manager; each review's upgrades form that
--   quarter's capacity programme, sponsored by the network director.
-- * Work-order workflows: each installation and repair work order runs its work
--   specification's process (feasibility, port reservation, booking, visit, activation,
--   closure; for a repair remote diagnosis, booking, visit, closure and the ticket's
--   closure). Every step agrees with what is recorded: the service order or ticket that
--   opened it, the work order's creation and booking as loads/fulfilment.py derives them,
--   each visit's slot, arrival, time on site and outcome, the customer's termination box,
--   the ticket's resolution and what SnowTelco pays the contractor (W_CONTRACTOR_INVOICE).
-- Every draw's label starts with 99b_.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- -----------------------------------------------------------------------------
-- The network directorate.
-- -----------------------------------------------------------------------------
-- Radio planning regions (est.): the districts each regional engineer covers. The radio
-- vendor follows them (W_SITE.RAN_VENDOR: Ericsson in the north and the islands, Nokia from
-- Coimbra to the Algarve).
CREATE OR REPLACE TABLE W_NET_REGION AS
SELECT column1::VARCHAR AS DISTRICT, column2::VARCHAR AS REGION
FROM VALUES
  ('Viana do Castelo', 'Norte'), ('Braga', 'Norte'), ('Porto', 'Norte'), ('Vila Real', 'Norte'), ('Bragança', 'Norte'),
  ('Aveiro', 'Norte'), ('Viseu', 'Norte'),
  ('Coimbra', 'Centro'), ('Leiria', 'Centro'), ('Guarda', 'Centro'), ('Castelo Branco', 'Centro'), ('Santarém', 'Centro'),
  ('Portalegre', 'Centro'),
  ('Lisboa', 'Lisboa'), ('Setúbal', 'Lisboa'),
  ('Évora', 'Sul'), ('Beja', 'Sul'), ('Faro', 'Sul'),
  ('Região Autónoma da Madeira', 'Ilhas'), ('Região Autónoma dos Açores', 'Ilhas');

-- The staff (new facts). Team size and regions (est.): two radio engineers where most
-- upgrades are (Norte, Lisboa, Sul), one elsewhere, and two transmission engineers for the
-- backhaul. Birth and start years (est.); everyone was in post before the data began.
-- Women 30% (est.). Names from the national frequency lists, as the account managers'
-- (02_world_92); staff numbers in SnowTelco's 'SNW-' series after the contact centre's.
CREATE OR REPLACE TABLE W_NET_STAFF AS
WITH s AS (
  SELECT column1::NUMBER(3, 0) AS STAFF_K, column2::VARCHAR AS ROLE, column3::VARCHAR AS REGIONS, column4::VARCHAR AS REGION_LABEL,
         column5::NUMBER(4, 0) AS BORN_FROM, column6::NUMBER(3, 0) AS BORN_YEARS,
         column7::NUMBER(4, 0) AS SINCE_FROM, column8::NUMBER(3, 0) AS SINCE_YEARS
  FROM VALUES
    (1, 'DIRETOR', NULL, NULL, 1966, 10, 2016, 4),
    (2, 'RESP_PLANEAMENTO', NULL, NULL, 1972, 10, 2012, 6),
    (3, 'GP_RADIO', 'Norte', 'Norte', 1978, 18, 2010, 13), (4, 'GP_RADIO', 'Norte', 'Norte', 1978, 18, 2010, 13),
    (5, 'GP_RADIO', 'Centro', 'Centro', 1978, 18, 2010, 13),
    (6, 'GP_RADIO', 'Lisboa', 'Lisboa', 1978, 18, 2010, 13), (7, 'GP_RADIO', 'Lisboa', 'Lisboa', 1978, 18, 2010, 13),
    (8, 'GP_RADIO', 'Sul', 'Sul', 1978, 18, 2010, 13), (9, 'GP_RADIO', 'Sul', 'Sul', 1978, 18, 2010, 13),
    (10, 'GP_RADIO', 'Ilhas', 'Ilhas', 1978, 18, 2010, 13),
    (11, 'GP_TRANSMISSAO', 'Norte|Centro|Ilhas', 'Norte, Centro e Ilhas', 1978, 18, 2010, 13),
    (12, 'GP_TRANSMISSAO', 'Lisboa|Sul', 'Lisboa e Sul', 1978, 18, 2010, 13)
), p AS (
  SELECT s.*, IFF(SYN_U(s.STAFF_K, '99b_gender') < 0.30, 'F', 'M')::VARCHAR AS GENDER,
         DATEADD(day, FLOOR(SYN_U(s.STAFF_K, '99b_born') * s.BORN_YEARS * 365.25)::INT, DATE_FROM_PARTS(s.BORN_FROM, 1, 1)) AS BIRTH_DATE,
         DATEADD(day, FLOOR(SYN_U(s.STAFF_K, '99b_since') * s.SINCE_YEARS * 365.25)::INT, DATE_FROM_PARTS(s.SINCE_FROM, 1, 1)) AS SINCE0
  FROM s
), d AS (SELECT MIN(BIRTH_DECADE) AS LO, MAX(BIRTH_DECADE) AS HI FROM REF_FIRST_NAME),
t AS (
  SELECT p.*, GREATEST(p.SINCE0, DATEADD(year, 24, p.BIRTH_DATE)) AS SINCE_DATE,
         LEAST(d.HI, GREATEST(d.LO, FLOOR(YEAR(p.BIRTH_DATE) / 10) * 10)) AS DEC_KEY, 870000000 + p.STAFF_K AS NAME_KEY
  FROM p, d
), v AS (
  -- The radio vendor of each region's sites, for the engineers' skills.
  SELECT r.REGION, LISTAGG(DISTINCT s.RAN_VENDOR, ' e ') WITHIN GROUP (ORDER BY s.RAN_VENDOR) AS VENDOR
  FROM W_SITE s JOIN W_NET_REGION r ON r.DISTRICT = s.DISTRICT GROUP BY 1
)
SELECT t.STAFF_K, t.ROLE, t.REGIONS, t.REGION_LABEL, t.GENDER, t.BIRTH_DATE, t.SINCE_DATE,
       'SNW-' || LPAD((7600 + t.STAFF_K)::VARCHAR, 5, '0') AS STAFF_NO,
       g1.ITEM AS GIVEN1, s1.ITEM AS FAMILY_MOTHER, s2.ITEM AS FAMILY_FATHER,
       CASE t.ROLE WHEN 'DIRETOR' THEN IFF(t.GENDER = 'F', 'Diretora de Rede', 'Diretor de Rede')
                   WHEN 'RESP_PLANEAMENTO' THEN 'Responsável de Planeamento e Engenharia de Rede'
                   WHEN 'GP_RADIO' THEN IFF(t.GENDER = 'F', 'Engenheira', 'Engenheiro') || ' de planeamento rádio - ' || t.REGION_LABEL
                   ELSE IFF(t.GENDER = 'F', 'Engenheira', 'Engenheiro') || ' de transmissão - ' || t.REGION_LABEL
       END::VARCHAR AS TITLE,
       CASE t.ROLE WHEN 'DIRETOR' THEN 'Gestão da rede e do investimento em rede'
                   WHEN 'RESP_PLANEAMENTO' THEN 'Planeamento de capacidade rádio e de transmissão; gestão de programas'
                   WHEN 'GP_RADIO' THEN 'Planeamento rádio LTE e 5G NR (' || v.VENDOR || '); otimização de rede; gestão de projetos'
                   ELSE 'Feixes hertzianos e fibra ótica; consignação de canais (ANACOM); gestão de projetos'
       END::VARCHAR AS SKILLS
FROM t
JOIN W_PICK g1 ON g1.LIST = 'FN_' || t.GENDER || '_' || t.DEC_KEY AND g1.B = SYN_B(t.NAME_KEY, '99b_given1')
JOIN W_PICK s1 ON s1.LIST = 'SURNAME' AND s1.B = SYN_B(t.NAME_KEY, '99b_mother')
JOIN W_PICK s2 ON s2.LIST = 'SURNAME' AND s2.B = SYN_B(t.NAME_KEY, '99b_father')
LEFT JOIN v ON v.REGION = t.REGIONS;

-- The regions each engineer covers, and their rank among the region's engineers of a kind.
CREATE OR REPLACE TABLE W_NET_STAFF_REGION AS
SELECT x.*, ROW_NUMBER() OVER (PARTITION BY x.ROLE, x.REGION ORDER BY x.STAFF_K) AS J,
       COUNT(*) OVER (PARTITION BY x.ROLE, x.REGION) AS N
FROM (SELECT s.STAFF_K, s.ROLE, f.VALUE::VARCHAR AS REGION FROM W_NET_STAFF s, TABLE(FLATTEN(SPLIT(s.REGIONS, '|'))) f
      WHERE s.REGIONS IS NOT NULL) x;

-- -----------------------------------------------------------------------------
-- Field-service processes: the steps SnowTelco's installation and repair processes are
-- built from, and each work specification's process (new facts; durations est.). The
-- systems are an operator's usual ones: order management with the network inventory,
-- field-service scheduling in 2-hour slots (02_world_85), the technician's mobile app,
-- service activation (OSS) and trouble-ticket management.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_WF_STEP_SPEC AS
SELECT column1::NUMBER(3, 0) AS STEP_SPEC_K, column2::VARCHAR AS CODE, column3::VARCHAR AS NAME, column4::VARCHAR AS MODE,
       column5::NUMBER(6, 0) AS EXPECTED_MIN, column6::VARCHAR AS SYSTEM, column7::VARCHAR AS INPUT, column8::VARCHAR AS OUTPUT,
       NULL::NUMBER(3, 0) AS WORK_SPEC_K
FROM VALUES
  -- Up to 4 hours of remote tests before a technician is sent (loads/fulfilment.py opens a
  -- repair's work order up to 4 hours after its ticket).
  (1, 'PASSO-DIAG', 'Diagnóstico remoto da avaria', 'Manual', 240, 'Linha de apoio técnico: testes remotos à linha e ao equipamento',
   'Pedido de assistência técnica', 'Avaria diagnosticada e visita técnica pedida'),
  (2, 'PASSO-VIAB', 'Verificação de viabilidade técnica', 'Automática', 1, 'Gestão de encomendas: cobertura da morada no inventário de rede',
   'Morada de instalação da ordem de serviço', 'Instalação viável na morada'),
  (3, 'PASSO-RESERVA', 'Reserva de porta na caixa de terminação ótica (CTO)', 'Automática', 1, 'Inventário de rede',
   'Caixa de terminação ótica que serve a morada', 'Porta do divisor reservada para o cliente'),
  (4, 'PASSO-MARCACAO', 'Marcação da visita técnica', 'Manual', 1, 'Agendamento da força de campo (janelas de 2 horas)',
   'Disponibilidade do cliente e da equipa do distrito', 'Visita marcada'),
  -- The new slot is booked half an hour after the failed visit (loads/fulfilment.py).
  (5, 'PASSO-REAGENDA', 'Reagendamento da visita técnica', 'Manual', 5, 'Agendamento da força de campo (janelas de 2 horas)',
   'Visita sem sucesso e o seu motivo', 'Nova visita marcada'),
  -- ADSL installs only, which the data holds none of: SnowTelco's ADSL runs on MEO's copper (2 days, est.).
  (6, 'PASSO-COBRE', 'Pedido de acesso em cobre à MEO', 'Automática', 2880, 'Portal grossista da MEO',
   'Morada e linha de cobre do cliente', 'Acesso em cobre atribuído'),
  (7, 'PASSO-ATIVACAO', 'Ativação do serviço', 'Automática', 10,
   'Ativação de serviços (OSS): ONT no OLT, perfil da linha de cobre ou recetor de satélite e cartão de acesso',
   'Equipamento ligado em casa do cliente', 'Serviço ativo'),
  (8, 'PASSO-FECHO-OT', 'Fecho da ordem de trabalho', 'Manual', 0, 'Aplicação móvel do técnico',
   'Trabalho executado no local', 'Ordem de trabalho fechada'),
  -- 10 to 40 minutes after the technician leaves (02_world_85's ticket resolution).
  (9, 'PASSO-FECHO-PEDIDO', 'Teste do serviço e fecho do pedido de assistência', 'Manual', 30,
   'Gestão de avarias: teste remoto e confirmação com o cliente', 'Ordem de trabalho fechada', 'Pedido de assistência resolvido')
UNION ALL
-- One visit step per work specification, at its standard time on site (02_world_86).
SELECT 10 + ws.SPEC_K, 'PASSO-VISITA-' || ws.SPEC_K, 'Visita técnica: ' || LOWER(LEFT(ws.NAME, 1)) || SUBSTR(ws.NAME, 2), 'Manual',
       ROUND(ws.STD_HOURS * 60), 'Aplicação móvel do técnico',
       'Ordem de trabalho, janela marcada e material do trabalho', 'Trabalho executado em casa do cliente', ws.SPEC_K
FROM W_WORK_SPEC ws;

-- Each work specification's process and the steps it runs, in order; the rebooking runs only
-- after a visit without success, and leads back to the visit.
CREATE OR REPLACE TABLE W_WF_SPEC_STEP AS
SELECT column1::NUMBER(3, 0) AS WF_K, column2::NUMBER(3, 0) AS SEQ, column3::NUMBER(3, 0) AS STEP_SPEC_K, column4::BOOLEAN AS IS_CONDITIONAL
FROM VALUES
  (1, 1, 2, FALSE), (1, 2, 3, FALSE), (1, 3, 4, FALSE), (1, 4, 11, FALSE), (1, 5, 5, TRUE), (1, 6, 7, FALSE), (1, 7, 8, FALSE),
  (2, 1, 2, FALSE), (2, 2, 4, FALSE), (2, 3, 12, FALSE), (2, 4, 5, TRUE), (2, 5, 7, FALSE), (2, 6, 8, FALSE),
  (3, 1, 2, FALSE), (3, 2, 6, FALSE), (3, 3, 4, FALSE), (3, 4, 13, FALSE), (3, 5, 5, TRUE), (3, 6, 7, FALSE), (3, 7, 8, FALSE),
  (4, 1, 1, FALSE), (4, 2, 4, FALSE), (4, 3, 14, FALSE), (4, 4, 5, TRUE), (4, 5, 8, FALSE), (4, 6, 9, FALSE),
  (5, 1, 1, FALSE), (5, 2, 4, FALSE), (5, 3, 15, FALSE), (5, 4, 5, TRUE), (5, 5, 8, FALSE), (5, 6, 9, FALSE),
  (6, 1, 1, FALSE), (6, 2, 4, FALSE), (6, 3, 16, FALSE), (6, 4, 5, TRUE), (6, 5, 8, FALSE), (6, 6, 9, FALSE);

-- What each step depends on: the step before it in its processes (the rebooking on the visit
-- it follows), and the activation also on the port or copper access reserved for it. The
-- activation runs during the visit, once the technician has connected the equipment.
CREATE OR REPLACE TABLE W_WF_STEP_DEP AS
SELECT DISTINCT STEP_SPEC_K, DEPENDS_ON_K FROM (
  SELECT x.STEP_SPEC_K, LAG(x.STEP_SPEC_K) OVER (PARTITION BY x.WF_K ORDER BY x.SEQ) AS DEPENDS_ON_K
  FROM W_WF_SPEC_STEP x WHERE NOT x.IS_CONDITIONAL
  UNION ALL
  SELECT r.STEP_SPEC_K, v.STEP_SPEC_K FROM W_WF_SPEC_STEP r JOIN W_WF_SPEC_STEP v ON v.WF_K = r.WF_K AND v.SEQ = r.SEQ - 1 WHERE r.IS_CONDITIONAL
  UNION ALL
  SELECT 7, column1 FROM VALUES (3), (6)
) WHERE DEPENDS_ON_K IS NOT NULL;

-- The processes, one per work specification (the start and end steps from W_WF_SPEC_STEP).
CREATE OR REPLACE TABLE W_WF_SPEC AS
WITH p AS (
  SELECT column1::NUMBER(3, 0) AS WF_K, column2::VARCHAR AS CODE, column3::VARCHAR AS START_EVENT, column4::VARCHAR AS END_EVENT,
         column5::VARCHAR AS EXIT_CONDITION, column6::VARCHAR AS INPUT_SOURCE, column7::VARCHAR AS OUTPUT_DESTINATION
  FROM VALUES
    (1, 'PROC-INST-FTTH', 'Ordem de serviço com instalação aberta', 'Serviço ativo e ordem de trabalho fechada', 'Acesso de fibra ativo',
     'Gestão de encomendas (ordem de serviço)', 'Inventário de serviços e faturação'),
    (2, 'PROC-INST-SAT', 'Ordem de serviço com instalação aberta', 'Serviço ativo e ordem de trabalho fechada', 'Televisão por satélite ativa',
     'Gestão de encomendas (ordem de serviço)', 'Inventário de serviços e faturação'),
    (3, 'PROC-INST-ADSL', 'Ordem de serviço com instalação aberta', 'Serviço ativo e ordem de trabalho fechada', 'Acesso ADSL ativo',
     'Gestão de encomendas (ordem de serviço)', 'Inventário de serviços e faturação'),
    (4, 'PROC-REP-FIBRA', 'Avaria sem resolução à distância', 'Pedido de assistência resolvido', 'Serviço reposto e confirmado com o cliente',
     'Gestão de avarias (pedido de assistência)', 'Gestão de avarias (pedido resolvido)'),
    (5, 'PROC-REP-COBRE', 'Avaria sem resolução à distância', 'Pedido de assistência resolvido', 'Serviço reposto e confirmado com o cliente',
     'Gestão de avarias (pedido de assistência)', 'Gestão de avarias (pedido resolvido)'),
    (6, 'PROC-SUBST-EQUIP', 'Equipamento avariado sem resolução à distância', 'Pedido de assistência resolvido',
     'Equipamento substituído e serviço confirmado com o cliente', 'Gestão de avarias (pedido de assistência)', 'Gestão de avarias (pedido resolvido)')
), e AS (
  -- The hand-off: the activation passes an install to service activation; a repair's work
  -- order closure passes it back to fault management.
  SELECT x.WF_K, MIN_BY(s.NAME, x.SEQ) AS START_STEP, MAX_BY(s.NAME, x.SEQ) AS END_STEP,
         COALESCE(MAX(IFF(x.STEP_SPEC_K = 7, s.NAME, NULL)), MAX(IFF(x.STEP_SPEC_K = 8, s.NAME, NULL))) AS HANDOFF_STEP, COUNT(*) AS N_STEPS
  FROM W_WF_SPEC_STEP x JOIN W_WF_STEP_SPEC s ON s.STEP_SPEC_K = x.STEP_SPEC_K GROUP BY 1
)
SELECT p.WF_K, ws.SPEC_K, p.CODE, 'Processo de ' || LOWER(LEFT(ws.NAME, 1)) || SUBSTR(ws.NAME, 2) AS NAME, ws.NAME AS WORK_NAME,
       p.START_EVENT, p.END_EVENT,
       'Visita sem sucesso (cliente ausente, infraestrutura em falta, sem acesso ao PT do edifício ou técnico sem material): nova visita marcada' AS EXCEPTION_EVENT,
       p.EXIT_CONDITION, p.INPUT_SOURCE, p.OUTPUT_DESTINATION, e.START_STEP, e.END_STEP, e.HANDOFF_STEP, e.N_STEPS,
       -- The processes are as old as the contractors' field service (02_world_89).
       (SELECT MIN(SINCE_DATE) FROM W_EXT_ORG WHERE ORG_KIND = 'INSTALADOR') AS SINCE
FROM p JOIN W_WORK_SPEC ws ON ws.SPEC_K = p.WF_K JOIN e ON e.WF_K = p.WF_K;

-- -----------------------------------------------------------------------------
-- The steps every work order ran. Times are those recorded: the service order's opening
-- (02_world_85), the work order's creation and each visit's booking as loads/fulfilment.py
-- derives them (an install 3 minutes after its service order; a repair once remote
-- diagnosis is given up, up to 4 hours after its ticket and always before the first slot;
-- a new visit 30 minutes after the failed one), each visit's arrival and time on site, and
-- the ticket's resolution. The automatic steps take a minute; the activation runs in the
-- visit's last quarter of an hour, before the technician closes the work order, which is
-- when the work order ends in SID. A visit costs what SnowTelco pays its contractor
-- (02_world_86): the install or repair price when done, the call-out price when it fails
-- for a reason not the contractor's own, nothing when the technician came without the
-- material. 2,398 installs (0.8%) had their service order opened, or their visit booked,
-- after the first slot had begun (SV_DELIVERY leaves their booking time blank): their
-- steps before the visit have no times.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_WO_STEP AS
WITH v AS (
  SELECT v.VISIT_N, v.WORK_ORDER_N, v.VISIT_K, v.FAILED, v.FAIL_REASON, v.SLOT_FROM, v.SLOT_TO, v.ARRIVED_TS,
         DATEADD(minute, ROUND(v.DURATION_H * 60)::INT, v.ARRIVED_TS) AS DONE_TS, vt.TECH_N, t.CONTRACTOR_N
  FROM W_VISIT v
  JOIN W_VISIT_TECH vt ON vt.VISIT_N = v.VISIT_N
  JOIN W_TECHNICIAN t ON t.TECH_N = vt.TECH_N
), vw AS (
  SELECT WORK_ORDER_N, COUNT(*) AS N_VISITS, MAX(VISIT_K) AS LAST_K, MIN(SLOT_FROM) AS FIRST_SLOT_FROM,
         MAX_BY(DONE_TS, VISIT_K) AS DONE_TS, MAX_BY(SLOT_FROM, VISIT_K) AS LAST_SLOT_FROM
  FROM v GROUP BY 1
), w AS (
  SELECT w.WORK_ORDER_N, w.WORK_TYPE, s.SPEC_K, ws.STD_HOURS, so.START_TS AS SO_START_TS,
         t.OPENED_TS, t.RESOLVED_TS, t.IMPACT_KIND, lb.LABEL AS EVENT_LABEL, bp.BOX_CODE,
         vw.N_VISITS, vw.LAST_K, vw.FIRST_SLOT_FROM, vw.DONE_TS,
         DATEADD(minute, ROUND(ws.STD_HOURS * 60)::INT, vw.LAST_SLOT_FROM) AS PLANNED_DONE_TS,
         IFF(w.WORK_TYPE = 'INSTALACAO', DATEADD(minute, 3, so.START_TS),
             DATEADD(minute, LEAST(240, FLOOR(DATEDIFF(minute, t.OPENED_TS, vw.FIRST_SLOT_FROM) / 2))::INT, t.OPENED_TS)) AS CREATED_TS
  FROM W_WORK_ORDER w
  JOIN W_WORK_ORDER_SPEC s ON s.WORK_ORDER_N = w.WORK_ORDER_N
  JOIN W_WORK_SPEC ws ON ws.SPEC_K = s.SPEC_K
  JOIN vw ON vw.WORK_ORDER_N = w.WORK_ORDER_N
  LEFT JOIN W_SERVICE_ORDER so ON so.ORDER_N = w.ORDER_N
  LEFT JOIN W_TICKET t ON t.TICKET_N = w.TICKET_N
  LEFT JOIN W_EVENT_LABEL lb ON lb.EVENT_KEY = t.EVENT_KEY
  LEFT JOIN W_PREMISE_BOX pb ON s.SPEC_K = 1 AND pb.CUST_N = w.CUST_N
  LEFT JOIN W_BOX_PLANT bp ON bp.BOX_N = pb.BOX_N
), wb AS (
  SELECT w.*, w.WORK_TYPE = 'INSTALACAO' AND w.CREATED_TS > w.FIRST_SLOT_FROM AS LATE_PREP FROM w
), vv AS (
  -- Each visit with its booking: the first with the work order, a new one 30 minutes after a
  -- failed visit. A new visit that began before then has no booking time: 02_world_85 moved
  -- the first visit of 15 repairs off a holiday onto the day of the second, in either order.
  SELECT v.*,
         IFF(v.VISIT_K = 1, IFF(w.LATE_PREP, NULL, DATEADD(minute, -1, w.CREATED_TS)),
             IFF(v.ARRIVED_TS < DATEADD(minute, 30, p.PREV_DONE_TS), NULL, DATEADD(minute, 25, p.PREV_DONE_TS))) AS BOOK_FROM,
         IFF(v.VISIT_K = 1, IFF(w.LATE_PREP, NULL, w.CREATED_TS),
             IFF(v.ARRIVED_TS < DATEADD(minute, 30, p.PREV_DONE_TS), NULL, DATEADD(minute, 30, p.PREV_DONE_TS))) AS BOOK_TO
  FROM v
  JOIN wb w ON w.WORK_ORDER_N = v.WORK_ORDER_N
  JOIN (SELECT VISIT_N, LAG(DONE_TS) OVER (PARTITION BY WORK_ORDER_N ORDER BY VISIT_K) AS PREV_DONE_TS FROM v) p ON p.VISIT_N = v.VISIT_N
), x AS (
  -- Remote diagnosis: from the ticket until the work order opens.
  SELECT w.WORK_ORDER_N, 1::NUMBER(3, 0) AS STEP_K, 1::NUMBER(3, 0) AS STEP_SPEC_K, NULL::NUMBER(2, 0) AS VISIT_K, 1::NUMBER(3, 0) AS SORT_K,
         w.OPENED_TS AS PLANNED_FROM, DATEADD(minute, 240, w.OPENED_TS) AS PLANNED_TO,
         w.OPENED_TS AS ACTUAL_FROM, DATEADD(minute, -1, w.CREATED_TS) AS ACTUAL_TO, w.OPENED_TS AS CREATED_TS,
         'Concluída'::VARCHAR AS STATUS,
         CASE WHEN w.IMPACT_KIND = 'FIXED' THEN 'Corte da rede exterior' || COALESCE(' (' || w.EVENT_LABEL || ')', '')
                                                || ': visita marcada para depois da reposição da rede'
              WHEN w.SPEC_K = 6 THEN 'Equipamento avariado: substituição em casa do cliente'
              ELSE 'Avaria não resolvida à distância: necessária visita técnica' END::VARCHAR AS OUTCOME,
         NULL::NUMBER(10, 2) AS PLANNED_EUR, NULL::NUMBER(10, 2) AS COST_EUR, NULL::NUMBER(38, 0) AS TECH_N, NULL::NUMBER(38, 0) AS CONTRACTOR_N,
         NULL::TIMESTAMP_NTZ AS SLOT_FROM, NULL::TIMESTAMP_NTZ AS SLOT_TO
  FROM wb w WHERE w.WORK_TYPE = 'REPARACAO'
  UNION ALL
  -- Feasibility, as the order is taken.
  SELECT w.WORK_ORDER_N, 2, 2, NULL, 2,
         IFF(w.LATE_PREP, NULL, w.SO_START_TS), IFF(w.LATE_PREP, NULL, DATEADD(minute, 1, w.SO_START_TS)),
         IFF(w.LATE_PREP, NULL, w.SO_START_TS), IFF(w.LATE_PREP, NULL, DATEADD(minute, 1, w.SO_START_TS)), IFF(w.LATE_PREP, NULL, w.SO_START_TS),
         'Concluída',
         CASE w.SPEC_K WHEN 1 THEN 'Viável: morada servida pela caixa de terminação ' || w.BOX_CODE
                       WHEN 2 THEN 'Viável: instalação de antena parabólica, sem rede fixa' ELSE 'Viável' END,
         NULL, NULL, NULL, NULL, NULL, NULL
  FROM wb w WHERE w.WORK_TYPE = 'INSTALACAO'
  UNION ALL
  -- A port of the customer's termination box, for a fibre install.
  SELECT w.WORK_ORDER_N, 3, 3, NULL, 3,
         IFF(w.LATE_PREP, NULL, DATEADD(minute, 1, w.SO_START_TS)), IFF(w.LATE_PREP, NULL, DATEADD(minute, 2, w.SO_START_TS)),
         IFF(w.LATE_PREP, NULL, DATEADD(minute, 1, w.SO_START_TS)), IFF(w.LATE_PREP, NULL, DATEADD(minute, 2, w.SO_START_TS)),
         IFF(w.LATE_PREP, NULL, DATEADD(minute, 1, w.SO_START_TS)),
         'Concluída', 'Porta reservada na caixa de terminação ' || w.BOX_CODE, NULL, NULL, NULL, NULL, NULL, NULL
  FROM wb w WHERE w.WORK_TYPE = 'INSTALACAO' AND w.SPEC_K = 1
  UNION ALL
  -- Each visit's booking: the first with the work order, a new one after a failed visit.
  SELECT v.WORK_ORDER_N, 10 + v.VISIT_K, IFF(v.VISIT_K = 1, 4, 5), v.VISIT_K, 10 * v.VISIT_K,
         v.BOOK_FROM, v.BOOK_TO, v.BOOK_FROM, v.BOOK_TO, v.BOOK_FROM, 'Concluída',
         IFF(v.VISIT_K = 1, 'Visita marcada', 'Nova visita marcada') || ' para ' || TO_VARCHAR(v.SLOT_FROM, 'YYYY-MM-DD') || ', das '
           || TO_VARCHAR(v.SLOT_FROM, 'HH24:MI') || ' às ' || TO_VARCHAR(v.SLOT_TO, 'HH24:MI'),
         NULL, NULL, NULL, NULL, v.SLOT_FROM, v.SLOT_TO
  FROM vv v
  UNION ALL
  -- The visits, at their contractor's price (W_CONTRACTOR's prices are whole cents).
  SELECT v.WORK_ORDER_N, 20 + v.VISIT_K, 10 + w.SPEC_K, v.VISIT_K, 10 * v.VISIT_K + 5,
         v.SLOT_FROM, DATEADD(minute, ROUND(w.STD_HOURS * 60)::INT, v.SLOT_FROM), v.ARRIVED_TS, v.DONE_TS, v.BOOK_TO,
         IFF(v.FAILED, 'Sem sucesso', 'Concluída'),
         IFF(v.FAILED, 'Sem sucesso: ' || v.FAIL_REASON,
             CASE w.SPEC_K WHEN 6 THEN 'Equipamento substituído' WHEN 4 THEN 'Avaria reparada' WHEN 5 THEN 'Avaria reparada'
                           ELSE 'Instalação concluída' END),
         IFF(w.WORK_TYPE = 'INSTALACAO', k.INSTALL_EUR, k.REPAIR_EUR)::NUMBER(10, 2),
         CASE WHEN v.FAILED AND v.FAIL_REASON = 'Técnico sem material ou equipamento' THEN 0 WHEN v.FAILED THEN k.CALLOUT_EUR
              WHEN w.WORK_TYPE = 'INSTALACAO' THEN k.INSTALL_EUR ELSE k.REPAIR_EUR END::NUMBER(10, 2),
         v.TECH_N, v.CONTRACTOR_N, v.SLOT_FROM, v.SLOT_TO
  FROM vv v JOIN wb w ON w.WORK_ORDER_N = v.WORK_ORDER_N JOIN W_CONTRACTOR k ON k.CONTRACTOR_N = v.CONTRACTOR_N
  UNION ALL
  -- The activation, while the technician is still on site.
  SELECT w.WORK_ORDER_N, 30, 7, NULL, 90,
         DATEADD(minute, -15, w.PLANNED_DONE_TS), DATEADD(minute, -5, w.PLANNED_DONE_TS),
         DATEADD(minute, -15, w.DONE_TS), DATEADD(minute, -5, w.DONE_TS), DATEADD(minute, -15, w.DONE_TS), 'Concluída',
         CASE w.SPEC_K WHEN 1 THEN 'Acesso de fibra ativo: ONT registada no OLT e serviços configurados'
                       WHEN 2 THEN 'Recetor de satélite e cartão de acesso ativos' ELSE 'Serviço ativo' END,
         NULL, NULL, NULL, NULL, NULL, NULL
  FROM wb w WHERE w.WORK_TYPE = 'INSTALACAO'
  UNION ALL
  -- The technician closes the work order as the work ends.
  SELECT w.WORK_ORDER_N, 40, 8, NULL, 91, w.PLANNED_DONE_TS, w.PLANNED_DONE_TS, w.DONE_TS, w.DONE_TS, w.DONE_TS, 'Concluída',
         'Ordem de trabalho fechada pelo técnico', NULL, NULL, NULL, NULL, NULL, NULL
  FROM wb w
  UNION ALL
  -- A repair's ticket is resolved once the service is confirmed.
  SELECT w.WORK_ORDER_N, 50, 9, NULL, 92, w.PLANNED_DONE_TS, DATEADD(minute, 30, w.PLANNED_DONE_TS), w.DONE_TS, w.RESOLVED_TS, w.DONE_TS,
         'Concluída', 'Serviço confirmado com o cliente; pedido de assistência resolvido', NULL, NULL, NULL, NULL, NULL, NULL
  FROM wb w WHERE w.WORK_TYPE = 'REPARACAO'
)
SELECT x.*, ROW_NUMBER() OVER (PARTITION BY x.WORK_ORDER_N ORDER BY x.SORT_K, x.STEP_K) AS SEQ FROM x;

-- One process per work order: its start (the first step with a time), end and cost.
CREATE OR REPLACE TABLE W_WO_PROCESS AS
SELECT s.WORK_ORDER_N, w.WORK_TYPE, ws.SPEC_K, w.CUST_N, w.IS_BUSINESS, w.REQUESTED_ON,
       MIN(s.ACTUAL_FROM) AS START_TS, MAX(s.ACTUAL_TO) AS END_TS, COUNT(*) AS N_STEPS,
       COUNT_IF(s.STEP_K BETWEEN 21 AND 29) AS N_VISITS, SUM(s.COST_EUR) AS COST_EUR
FROM W_WO_STEP s
JOIN W_WORK_ORDER w ON w.WORK_ORDER_N = s.WORK_ORDER_N
JOIN W_WORK_ORDER_SPEC ws ON ws.WORK_ORDER_N = s.WORK_ORDER_N
GROUP BY s.WORK_ORDER_N, w.WORK_TYPE, ws.SPEC_K, w.CUST_N, w.IS_BUSINESS, w.REQUESTED_ON;

-- -----------------------------------------------------------------------------
-- Network projects. Each upgrade a quarterly capacity review ordered (02_world_66: a 2100 or
-- 2600 MHz LTE carrier on a congested site, or 3.6 GHz NR by the 5G plan; 02_world_69: a
-- wider microwave channel on a busy backhaul link) is a project:
--   1 approval at the review (the first office day after the quarter, 02_world_69), 10:00;
--   2 radio or transmission design, until the network work order is issued;
--   3 the work order, issued on the 6th day of the quarter (02_world_97), 09:00;
--   4 the equipment, ordered with it from the vendor's framework contract and delivered
--     5 days to 3 days before the works night (planned: 14 days, est.);
--   5 the works night (the network work order: W_PLANNED_WORK's outage window);
--   6 in service at the end of that window;
--   7 acceptance and optimisation, 2 to 7 days of KPI monitoring after it (est.).
-- Upgrades that go live after the data are in progress: approved and ordered, their works
-- not done yet, and their network work order not in the world (02_world_97 keeps orders
-- that started by the end of the data).
-- Costs (est.; SnowTelco publishes none): equipment at framework prices, the night crew's
-- works, and the project manager's own hours on design and acceptance at a loaded EUR 60 an
-- hour (est.). Actual: equipment at its price, works and hours within -15% to +15% (est.).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_PROJECT AS
WITH u AS (
  SELECT u.UPGRADE_N AS PROJECT_N, IFF(u.HOT_SECTOR_DAYS IS NULL, '5G', 'CELULA')::VARCHAR AS KIND, 'CAPACIDADE'::VARCHAR AS WORK_KIND,
         u.UPGRADE_N AS REF_N, u.SITE_N, u.STEP, NULL::VARCHAR AS BH_KIND, u.BAND::VARCHAR AS WHAT, u.ORDER_Q, u.LIVE_ON,
         u.HOT_SECTOR_DAYS AS HOT_DAYS, (IFF(u.HOT_SECTOR_DAYS IS NULL, '5G', 'CELULA') || '-' || u.STEP)::VARCHAR AS COST_KEY
  FROM W_CAPACITY_UPGRADE u
  UNION ALL
  SELECT 100000 + b.BH_UPGRADE_N, 'BACKHAUL', 'BACKHAUL', b.BH_UPGRADE_N, b.SITE_N, b.STEP, b.STEP_KIND,
         LOWER(LEFT(b.FROM_LABEL, 1)) || SUBSTR(b.FROM_LABEL, 2) || ' para ' || LOWER(LEFT(b.TO_LABEL, 1)) || SUBSTR(b.TO_LABEL, 2),
         b.ORDER_Q, b.LIVE_ON, b.HOT_DAYS, 'BACKHAUL-' || b.STEP_KIND || '-' || b.STEP
  FROM W_BACKHAUL_UPGRADE b
), rev AS (
  SELECT q.ORDER_Q, MIN(c.D) AS REVIEW_ON
  FROM (SELECT DISTINCT ORDER_Q FROM u) q JOIN W_CAL c ON c.IS_OFFICE_DAY AND c.D >= DATEADD(quarter, 1, q.ORDER_Q)
  GROUP BY 1
), nw AS (
  SELECT p.KIND, p.REF_N, p.WORK_N, p.DOWN_FROM, p.DOWN_TO, n.NWO_N, n.CREATED_ON
  FROM W_PLANNED_WORK p JOIN W_NETWORK_WORK_ORDER n ON n.DOMAIN = 'RADIO' AND n.KIND = p.KIND AND n.SRC_N = p.WORK_N
  WHERE p.KIND IN ('CAPACIDADE', 'BACKHAUL')
), cost AS (
  SELECT column1::VARCHAR AS COST_KEY, column2::NUMBER(10, 2) AS EQUIP_EUR, column3::NUMBER(10, 2) AS WORKS_EUR,
         column4::NUMBER(5, 1) AS DESIGN_H, column5::NUMBER(5, 1) AS ACCEPT_H
  FROM VALUES
    ('CELULA-1', 11000, 1800, 15, 10),    -- LTE 2100 MHz (B1) carrier: radio units and licence for 3 sectors (est.)
    ('CELULA-2', 13500, 1800, 15, 10),    -- LTE 2600 MHz (B7) carrier, 3 sectors (est.)
    ('CELULA-3', 36000, 4800, 40, 20),    -- 3.6 GHz NR after congestion (est.)
    ('5G-3', 36000, 4800, 40, 20),        -- 3.6 GHz NR by the 5G plan: active antennas (AAU) and baseband, 3 sectors (est.)
    ('BACKHAUL-MW-1', 2600, 900, 12, 5),  -- microwave channel 28 to 56 MHz: capacity licence and radio change (est.)
    ('BACKHAUL-MW-2', 3400, 900, 12, 5),  -- microwave channel 56 to 112 MHz (est.)
    ('BACKHAUL-EBAND-1', 4200, 900, 10, 5), -- E-band channel 250 MHz to 2 GHz (est.)
    ('BACKHAUL-FIBRA-1', 1200, 600, 6, 3) -- fibre port upgrade at both ends (est.)
), p AS (
  SELECT u.*, s.SITE_CODE, s.DISTRICT, r.REGION, IFF(u.KIND = 'BACKHAUL', NULL, s.RAN_VENDOR)::VARCHAR AS VENDOR,
         DENSE_RANK() OVER (ORDER BY u.ORDER_Q) AS PROG_N, DATEADD(quarter, 1, u.ORDER_Q) AS WORKS_Q, rev.REVIEW_ON,
         nw.NWO_N, nw.WORK_N, nw.DOWN_FROM, nw.DOWN_TO,
         COALESCE(nw.CREATED_ON, DATEADD(day, 5, DATEADD(month, 3, u.ORDER_Q))) AS ORDERED_ON,
         u.LIVE_ON <= (SELECT END_DATE FROM W_PARAM) AS IS_LIVE,
         c.EQUIP_EUR, c.WORKS_EUR, c.DESIGN_H, c.ACCEPT_H, 60::NUMBER(6, 2) AS RATE_EUR_H
  FROM u
  JOIN W_SITE s ON s.SITE_N = u.SITE_N
  JOIN W_NET_REGION r ON r.DISTRICT = s.DISTRICT
  JOIN rev ON rev.ORDER_Q = u.ORDER_Q
  JOIN cost c ON c.COST_KEY = u.COST_KEY
  LEFT JOIN nw ON nw.KIND = u.WORK_KIND AND nw.REF_N = u.REF_N
), d AS (
  SELECT p.*,
         DATEADD(hour, 10, p.REVIEW_ON::TIMESTAMP_NTZ) AS APPROVED_TS, DATEADD(hour, 9, p.ORDERED_ON::TIMESTAMP_NTZ) AS ORDERED_TS,
         DATEADD(hour, 11, LEAST(DATEADD(day, 14, p.ORDERED_ON), DATEADD(day, -3, p.LIVE_ON))::TIMESTAMP_NTZ) AS PLANNED_DELIVERY_TS,
         DATEADD(hour, 11, DATEADD(day, 5 + FLOOR(SYN_U(p.PROJECT_N, '99b_deliver') * (DATEDIFF(day, p.ORDERED_ON, p.LIVE_ON) - 7))::INT,
                                   p.ORDERED_ON)::TIMESTAMP_NTZ) AS DELIVERY_TS,
         DATEADD(hour, 17, DATEADD(day, 7, p.LIVE_ON)::TIMESTAMP_NTZ) AS PLANNED_ACCEPT_TS,
         DATEADD(hour, 17, DATEADD(day, 2 + FLOOR(SYN_U(p.PROJECT_N, '99b_accept') * 6)::INT, p.LIVE_ON)::TIMESTAMP_NTZ) AS ACCEPT_TS,
         DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM))::TIMESTAMP_NTZ AS SNAP
  FROM p
), pm AS (
  SELECT d.PROJECT_N, r.STAFF_K
  FROM d JOIN W_NET_STAFF_REGION r ON r.REGION = d.REGION AND r.ROLE = IFF(d.KIND = 'BACKHAUL', 'GP_TRANSMISSAO', 'GP_RADIO')
   AND r.J = 1 + FLOOR(SYN_U(d.PROJECT_N, '99b_pm') * r.N)
)
SELECT d.PROJECT_N, d.KIND, d.WORK_KIND, d.REF_N, d.STEP, d.BH_KIND, d.WHAT, d.SITE_N, d.SITE_CODE, d.DISTRICT, d.REGION, d.VENDOR, d.HOT_DAYS,
       d.PROG_N, d.ORDER_Q, d.WORKS_Q, d.REVIEW_ON, d.APPROVED_TS, d.ORDERED_ON, d.ORDERED_TS, d.NWO_N, d.WORK_N, d.LIVE_ON, d.IS_LIVE,
       d.DOWN_FROM AS WORKS_FROM_TS, d.DOWN_TO AS WORKS_TO_TS, d.PLANNED_DELIVERY_TS,
       IFF(d.DELIVERY_TS < d.SNAP, d.DELIVERY_TS, NULL) AS DELIVERED_TS,
       d.PLANNED_ACCEPT_TS, IFF(d.IS_LIVE AND d.ACCEPT_TS < d.SNAP, d.ACCEPT_TS, NULL) AS ACCEPTED_TS,
       d.EQUIP_EUR, d.WORKS_EUR, d.DESIGN_H, d.ACCEPT_H, d.RATE_EUR_H,
       IFF(d.IS_LIVE, ROUND(d.WORKS_EUR * (0.85 + 0.30 * SYN_U(d.PROJECT_N, '99b_works')), 2), NULL)::NUMBER(10, 2) AS WORKS_ACTUAL_EUR,
       (ROUND(d.DESIGN_H * (0.85 + 0.30 * SYN_U(d.PROJECT_N, '99b_design')) * 2) / 2)::NUMBER(5, 1) AS DESIGN_ACTUAL_H,
       IFF(d.IS_LIVE AND d.ACCEPT_TS < d.SNAP, ROUND(d.ACCEPT_H * (0.85 + 0.30 * SYN_U(d.PROJECT_N, '99b_acceph')) * 2) / 2, NULL)::NUMBER(5, 1) AS ACCEPT_ACTUAL_H,
       (d.EQUIP_EUR + d.WORKS_EUR + (d.DESIGN_H + d.ACCEPT_H) * d.RATE_EUR_H)::NUMBER(12, 2) AS BUDGET_EUR,
       pm.STAFF_K AS PM_STAFF_K,
       IFF(d.IS_LIVE AND d.ACCEPT_TS < d.SNAP, 'Concluído', 'Em curso')::VARCHAR AS STATUS,
       'PRJ-' || CASE d.KIND WHEN 'BACKHAUL' THEN 'BH' WHEN '5G' THEN '5G' ELSE 'CAP' END || '-' || YEAR(d.REVIEW_ON) || '-'
         || LPAD(d.REF_N::VARCHAR, 4, '0') AS PROJECT_NR,
       CASE WHEN d.KIND = 'BACKHAUL' THEN 'Ampliação do backhaul do site ' || d.SITE_CODE || ' ('
                                          || IFF(d.BH_KIND = 'FIBRA', 'fibra ótica, ', 'feixe hertziano, ') || d.WHAT || ')'
            WHEN d.STEP = 1 THEN 'Portadora LTE 2100 MHz (B1) no site ' || d.SITE_CODE
            WHEN d.STEP = 2 THEN 'Portadora LTE 2600 MHz (B7) no site ' || d.SITE_CODE
            ELSE '5G NR 3,6 GHz (n78) no site ' || d.SITE_CODE END AS TITLE
FROM d JOIN pm ON pm.PROJECT_N = d.PROJECT_N;

-- Each project's tasks and milestones (k as above), with their planned and actual times
-- and costs and their state when the data ends.
CREATE OR REPLACE TABLE W_PROJECT_TASK AS
WITH k AS (
  SELECT column1::NUMBER(2, 0) AS TASK_K, column2::BOOLEAN AS IS_MILESTONE
  FROM VALUES (1, TRUE), (2, FALSE), (3, TRUE), (4, FALSE), (5, FALSE), (6, TRUE), (7, FALSE)
), t AS (
  SELECT p.PROJECT_N, p.PROJECT_NR, p.KIND, k.TASK_K, k.IS_MILESTONE, DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM))::TIMESTAMP_NTZ AS SNAP,
         CASE k.TASK_K
           WHEN 1 THEN 'Aprovação na revisão trimestral de capacidade'
           WHEN 2 THEN CASE WHEN p.KIND = 'BACKHAUL' AND p.BH_KIND = 'FIBRA' THEN 'Projeto de transmissão (porta de fibra nas duas pontas)'
                            WHEN p.KIND = 'BACKHAUL' THEN 'Projeto de transmissão e alteração da consignação do canal (ANACOM)'
                            WHEN p.STEP = 3 THEN 'Projeto rádio 5G e verificação da estrutura e da energia do site'
                            ELSE 'Projeto rádio e plano de frequências' END
           WHEN 3 THEN 'Ordem de trabalho de rede emitida'
           WHEN 4 THEN CASE WHEN p.KIND = 'BACKHAUL' AND p.BH_KIND = 'FIBRA' THEN 'Fornecimento dos módulos óticos e da licença da porta'
                            WHEN p.KIND = 'BACKHAUL' THEN 'Fornecimento do equipamento do feixe hertziano e da licença de capacidade'
                            WHEN p.STEP = 3 THEN 'Fornecimento das antenas ativas 3,6 GHz (' || p.VENDOR || ')'
                            ELSE 'Fornecimento das unidades rádio e da licença da portadora (' || p.VENDOR || ')' END
           WHEN 5 THEN 'Instalação e ativação no site (janela de manutenção 00h00-06h00)'
           WHEN 6 THEN 'Entrada em serviço'
           ELSE 'Aceitação e otimização (indicadores da rede)' END::VARCHAR AS NAME,
         CASE k.TASK_K WHEN 1 THEN p.APPROVED_TS WHEN 2 THEN p.APPROVED_TS WHEN 3 THEN p.ORDERED_TS WHEN 4 THEN p.ORDERED_TS
                       WHEN 5 THEN p.LIVE_ON::TIMESTAMP_NTZ ELSE DATEADD(hour, 6, p.LIVE_ON::TIMESTAMP_NTZ) END AS PLANNED_FROM,
         CASE k.TASK_K WHEN 1 THEN p.APPROVED_TS WHEN 2 THEN p.ORDERED_TS WHEN 3 THEN p.ORDERED_TS WHEN 4 THEN p.PLANNED_DELIVERY_TS
                       WHEN 7 THEN p.PLANNED_ACCEPT_TS ELSE DATEADD(hour, 6, p.LIVE_ON::TIMESTAMP_NTZ) END AS PLANNED_TO,
         CASE k.TASK_K WHEN 1 THEN p.APPROVED_TS WHEN 2 THEN p.APPROVED_TS WHEN 3 THEN p.ORDERED_TS WHEN 4 THEN p.ORDERED_TS
                       WHEN 5 THEN p.WORKS_FROM_TS ELSE p.WORKS_TO_TS END AS ACTUAL_FROM,
         CASE k.TASK_K WHEN 1 THEN p.APPROVED_TS WHEN 2 THEN p.ORDERED_TS WHEN 3 THEN p.ORDERED_TS WHEN 4 THEN p.DELIVERED_TS
                       WHEN 7 THEN p.ACCEPTED_TS ELSE p.WORKS_TO_TS END AS ACTUAL_TO,
         CASE k.TASK_K WHEN 2 THEN p.DESIGN_H * p.RATE_EUR_H WHEN 4 THEN p.EQUIP_EUR WHEN 5 THEN p.WORKS_EUR
                       WHEN 7 THEN p.ACCEPT_H * p.RATE_EUR_H ELSE 0 END::NUMBER(12, 2) AS PLANNED_EUR,
         CASE k.TASK_K WHEN 2 THEN p.DESIGN_ACTUAL_H * p.RATE_EUR_H WHEN 4 THEN IFF(p.DELIVERED_TS IS NULL, NULL, p.EQUIP_EUR)
                       WHEN 5 THEN p.WORKS_ACTUAL_EUR WHEN 7 THEN p.ACCEPT_ACTUAL_H * p.RATE_EUR_H
                       ELSE IFF(k.TASK_K = 6 AND NOT p.IS_LIVE, NULL, 0) END::NUMBER(12, 2) AS ACTUAL_EUR,
         CASE k.TASK_K WHEN 2 THEN p.DESIGN_H WHEN 7 THEN p.ACCEPT_H END AS PLANNED_H,
         CASE k.TASK_K WHEN 2 THEN p.DESIGN_ACTUAL_H WHEN 7 THEN p.ACCEPT_ACTUAL_H END AS ACTUAL_H
  FROM W_PROJECT p CROSS JOIN k
)
SELECT t.*,
       CASE WHEN t.ACTUAL_TO IS NOT NULL THEN 'Concluída' WHEN t.ACTUAL_FROM IS NOT NULL THEN 'Em curso' ELSE 'Planeada' END::VARCHAR AS STATUS,
       CASE WHEN t.ACTUAL_TO IS NOT NULL THEN 100 WHEN t.ACTUAL_FROM IS NULL THEN 0
            ELSE LEAST(90, GREATEST(1, ROUND(100 * DATEDIFF(minute, t.ACTUAL_FROM, t.SNAP) / NULLIF(DATEDIFF(minute, t.PLANNED_FROM, t.PLANNED_TO), 0))))
       END::NUMBER(3, 0) AS PCT_COMPLETE
FROM t;

-- Each project's earned value at the end of the data, on the 0/100 rule: a task's budget
-- counts as scheduled when it is due (planned) and as earned when it is done; its actual cost
-- is booked when it is done.
CREATE OR REPLACE TABLE W_PROJECT_EV AS
SELECT t.PROJECT_N, SUM(t.PLANNED_EUR) AS BUDGET_EUR,
       SUM(IFF(t.PLANNED_TO < t.SNAP, t.PLANNED_EUR, 0)) AS BCWS_EUR, SUM(IFF(t.STATUS = 'Concluída', t.PLANNED_EUR, 0)) AS BCWP_EUR,
       SUM(IFF(t.STATUS = 'Concluída', t.ACTUAL_EUR, 0)) AS ACWP_EUR
FROM W_PROJECT_TASK t GROUP BY 1;

-- Each quarter's capacity programme: the upgrades its review ordered, sponsored by the network
-- director and managed by the head of network planning, with its projects' earned value.
CREATE OR REPLACE TABLE W_PROGRAMME AS
WITH t AS (
  SELECT p.PROG_N, SUM(e.BUDGET_EUR) AS BUDGET_EUR, SUM(e.BCWS_EUR) AS BCWS_EUR, SUM(e.BCWP_EUR) AS BCWP_EUR, SUM(e.ACWP_EUR) AS ACWP_EUR
  FROM W_PROJECT_EV e JOIN W_PROJECT p ON p.PROJECT_N = e.PROJECT_N GROUP BY 1
)
SELECT p.PROG_N, p.ORDER_Q, p.WORKS_Q, MIN(p.REVIEW_ON) AS REVIEW_ON, MIN(p.APPROVED_TS) AS APPROVED_TS,
       'PRG-CAP-' || YEAR(p.WORKS_Q) || 'T' || QUARTER(p.WORKS_Q) AS PROGRAMME_NR,
       'Programa de capacidade da rede - ' || QUARTER(p.WORKS_Q) || '.º trimestre de ' || YEAR(p.WORKS_Q) AS TITLE,
       COUNT(*) AS N_PROJECTS, COUNT_IF(p.KIND = 'CELULA') AS N_CELL, COUNT_IF(p.KIND = '5G') AS N_5G, COUNT_IF(p.KIND = 'BACKHAUL') AS N_BACKHAUL,
       COUNT_IF(p.IS_LIVE) AS N_LIVE, COUNT_IF(p.STATUS = 'Concluído') AS N_DONE,
       MAX(p.PLANNED_ACCEPT_TS) AS PLANNED_END_TS, IFF(COUNT_IF(p.STATUS <> 'Concluído') = 0, MAX(p.ACCEPTED_TS), NULL) AS ACTUAL_END_TS,
       IFF(COUNT_IF(p.STATUS <> 'Concluído') = 0, 'Concluído', 'Em curso')::VARCHAR AS STATUS,
       ANY_VALUE(t.BUDGET_EUR) AS BUDGET_EUR, ANY_VALUE(t.BCWS_EUR) AS BCWS_EUR, ANY_VALUE(t.BCWP_EUR) AS BCWP_EUR, ANY_VALUE(t.ACWP_EUR) AS ACWP_EUR,
       1::NUMBER(3, 0) AS SPONSOR_K, 2::NUMBER(3, 0) AS MANAGER_K
FROM W_PROJECT p JOIN t ON t.PROG_N = p.PROG_N
GROUP BY p.PROG_N, p.ORDER_Q, p.WORKS_Q;

SELECT CASE
         -- The directorate: twelve people with names, every region with its engineers.
         WHEN (SELECT COUNT(*) FROM W_NET_STAFF) <> 12 OR (SELECT COUNT_IF(GIVEN1 IS NULL OR FAMILY_FATHER IS NULL) FROM W_NET_STAFF) > 0
              OR (SELECT COUNT(*) FROM W_SITE s LEFT JOIN W_NET_REGION r ON r.DISTRICT = s.DISTRICT WHERE r.REGION IS NULL) > 0
              OR (SELECT COUNT(*) FROM W_NET_STAFF WHERE SINCE_DATE >= (SELECT START_DATE FROM W_PARAM)) > 0
           THEN 'CHECK FAILED (projects): the network staff is incomplete, or a site district has no region'
         -- The processes: no installs of the ADSL process, which needs MEO's copper access step.
         WHEN (SELECT COUNT(*) FROM W_WF_SPEC) <> 6 OR (SELECT COUNT(*) FROM W_WORK_ORDER_SPEC s JOIN W_WORK_ORDER w ON w.WORK_ORDER_N = s.WORK_ORDER_N
                                                        WHERE s.SPEC_K = 3 AND w.WORK_TYPE = 'INSTALACAO') > 0
           THEN 'CHECK FAILED (projects): an ADSL install, whose copper access step has no rule'
         -- One process per work order, one visit step per visit, every step with a state.
         WHEN (SELECT COUNT(*) FROM W_WO_PROCESS) <> (SELECT COUNT(*) FROM W_WORK_ORDER)
              OR (SELECT COUNT_IF(STEP_K BETWEEN 21 AND 29) FROM W_WO_STEP) <> (SELECT COUNT(*) FROM W_VISIT)
              OR (SELECT COUNT(*) FROM W_WO_STEP WHERE STATUS IS NULL OR OUTCOME IS NULL OR (STEP_K = 3 AND OUTCOME NOT LIKE '%CTO-%')) > 0
           THEN 'CHECK FAILED (projects): a work order without its process, a visit without its step, or a step without a state'
         -- Steps in order: each starts when the one before it has ended (the activation during
         -- the final visit), and nothing after the data ends or in the skipped summer-time hour.
         -- Left out: the repairs whose recorded second visit began before the first had ended
         -- (counted below; 02_world_85's holiday move).
         WHEN (SELECT COUNT(*) FROM (SELECT s.WORK_ORDER_N, s.ACTUAL_FROM, LAG(s.ACTUAL_TO) OVER (PARTITION BY s.WORK_ORDER_N ORDER BY s.SEQ) AS PREV
                                     FROM W_WO_STEP s WHERE s.STEP_K <> 30 AND s.ACTUAL_FROM IS NOT NULL) o
               WHERE o.ACTUAL_FROM < o.PREV
                 AND o.WORK_ORDER_N NOT IN (SELECT v2.WORK_ORDER_N FROM W_WO_STEP v1 JOIN W_WO_STEP v2 ON v2.WORK_ORDER_N = v1.WORK_ORDER_N
                                            WHERE v1.STEP_K = 21 AND v2.STEP_K = 22 AND v2.ACTUAL_FROM < v1.ACTUAL_TO)) > 0
              OR (SELECT COUNT(*) FROM W_WO_STEP a JOIN W_WO_PROCESS p ON p.WORK_ORDER_N = a.WORK_ORDER_N
                  JOIN W_WO_STEP v ON v.WORK_ORDER_N = a.WORK_ORDER_N AND v.STEP_K = 20 + p.N_VISITS
                  WHERE a.STEP_K = 30 AND (a.ACTUAL_FROM < v.ACTUAL_FROM OR a.ACTUAL_TO > v.ACTUAL_TO OR v.STATUS <> 'Concluída')) > 0
              OR (SELECT MAX(ACTUAL_TO) FROM W_WO_STEP) >= DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM))
              OR (SELECT COUNT(*) FROM W_WO_STEP s, W_DST_GAP g
                  WHERE s.STEP_K IN (2, 3, 12, 30) AND ((s.ACTUAL_FROM >= g.G0 AND s.ACTUAL_FROM < g.G1) OR (s.ACTUAL_TO >= g.G0 AND s.ACTUAL_TO < g.G1))) > 0
           THEN 'CHECK FAILED (projects): work-order steps out of order, after the data or in the skipped hour'
         -- What the steps record: a repair's last step ends when its ticket was resolved, the
         -- visits cost what the contractors invoiced, month by month.
         WHEN (SELECT COUNT(*) FROM W_WO_STEP s JOIN W_WORK_ORDER w ON w.WORK_ORDER_N = s.WORK_ORDER_N JOIN W_TICKET t ON t.TICKET_N = w.TICKET_N
               WHERE s.STEP_K = 50 AND (s.ACTUAL_TO <> t.RESOLVED_TS OR s.ACTUAL_TO < s.ACTUAL_FROM)) > 0
              OR (SELECT COUNT(*) FROM (SELECT CONTRACTOR_N, DATE_TRUNC(month, SLOT_FROM)::DATE AS M, SUM(COST_EUR) AS EUR
                                        FROM W_WO_STEP WHERE STEP_K BETWEEN 21 AND 29 GROUP BY 1, 2) s
                  FULL JOIN (SELECT CONTRACTOR_N, MONTH_START AS M, SUM((AMOUNT_NET)::NUMBER(38, 2)) AS EUR FROM W_CONTRACTOR_INVOICE GROUP BY 1, 2) i
                    ON i.CONTRACTOR_N = s.CONTRACTOR_N AND i.M = s.M
                  WHERE COALESCE(s.EUR, 0) <> COALESCE(i.EUR, 0)) > 0
           THEN 'CHECK FAILED (projects): a repair closed apart from its ticket, or visit costs that differ from the contractors'' invoices'
         -- Projects: one per upgrade, the live ones with their works night and work order, dates
         -- in order, a manager and a budget for each, and the programmes adding up.
         WHEN (SELECT COUNT(*) FROM W_PROJECT) <> (SELECT COUNT(*) FROM W_CAPACITY_UPGRADE) + (SELECT COUNT(*) FROM W_BACKHAUL_UPGRADE)
              OR (SELECT COUNT(*) FROM W_PROJECT WHERE IS_LIVE <> (NWO_N IS NOT NULL) OR PM_STAFF_K IS NULL OR BUDGET_EUR <= 0) > 0
              OR (SELECT COUNT(*) FROM W_PROJECT WHERE NOT (APPROVED_TS < ORDERED_TS AND ORDERED_TS < PLANNED_DELIVERY_TS
                                                              AND PLANNED_DELIVERY_TS < LIVE_ON::TIMESTAMP_NTZ
                                                              AND COALESCE(DELIVERED_TS < LIVE_ON::TIMESTAMP_NTZ AND DELIVERED_TS > ORDERED_TS, TRUE)
                                                              AND COALESCE(WORKS_FROM_TS >= LIVE_ON::TIMESTAMP_NTZ AND WORKS_TO_TS <= DATEADD(hour, 6, LIVE_ON::TIMESTAMP_NTZ), NOT IS_LIVE)
                                                              AND COALESCE(ACCEPTED_TS > WORKS_TO_TS, TRUE))) > 0
              OR (SELECT COUNT(*) FROM W_PROJECT_TASK) <> 7 * (SELECT COUNT(*) FROM W_PROJECT)
              OR (SELECT COUNT(*) FROM W_PROJECT_TASK WHERE ACTUAL_TO >= SNAP OR (STATUS = 'Concluída' AND ACTUAL_EUR IS NULL)
                                                         OR ACTUAL_FROM > ACTUAL_TO OR PLANNED_FROM > PLANNED_TO) > 0
              OR (SELECT SUM(BUDGET_EUR) FROM W_PROGRAMME) <> (SELECT SUM(BUDGET_EUR) FROM W_PROJECT)
              OR (SELECT COUNT(*) FROM W_PROJECT_EV e JOIN W_PROJECT p ON p.PROJECT_N = e.PROJECT_N WHERE e.BUDGET_EUR <> p.BUDGET_EUR) > 0
              OR (SELECT COUNT(*) FROM W_PROGRAMME) <> (SELECT COUNT(DISTINCT ORDER_Q) FROM W_PROJECT)
           THEN 'CHECK FAILED (projects): an upgrade project out of step with its review, work order or works night'
         ELSE 'projects OK: ' || (SELECT COUNT(*) FROM W_NET_STAFF) || ' network staff; '
              || (SELECT COUNT(*) FROM W_PROGRAMME) || ' quarterly programmes, ' || (SELECT COUNT(*) FROM W_PROJECT) || ' projects ('
              || (SELECT COUNT_IF(STATUS = 'Concluído') FROM W_PROJECT) || ' done, EUR ' || (SELECT SUM(BUDGET_EUR) FROM W_PROJECT)::VARCHAR || ' budgeted); '
              || (SELECT COUNT(*) FROM W_WO_PROCESS) || ' work-order processes with ' || COUNT(*) || ' steps, EUR '
              || SUM(COST_EUR)::VARCHAR || ' paid for the visits; ' || COUNT_IF(STEP_K IN (2, 3, 11, 12) AND ACTUAL_FROM IS NULL)
              || ' booking or preparation steps without a time; '
              || (SELECT COUNT(*) FROM W_WO_STEP v1 JOIN W_WO_STEP v2 ON v2.WORK_ORDER_N = v1.WORK_ORDER_N
                  WHERE v1.STEP_K = 21 AND v2.STEP_K = 22 AND v2.ACTUAL_FROM < v1.ACTUAL_TO) || ' repairs with their second visit before the first ended'
       END
FROM W_WO_STEP;
