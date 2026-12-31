-- =============================================================================
-- SnowTelco world model, part 99d (data release V5): the marketing plans behind the
-- campaigns, their budgets and media, and the people who run them; how each contract
-- was signed; the documents attached to orders, quotes, interactions and security
-- incidents; and who may do what on customers' accounts (staff access profiles and
-- the delegations business customers give their interlocutors).
--
-- Reads every earlier layer and changes none of them: every table here is new. Draws use
-- labels starting with 99d_ and keys of their own, so no existing value moves.
-- Amounts are NUMBER(18, 2): sums are exact.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- -----------------------------------------------------------------------------
-- The marketing department: the director, six marketing managers who own the campaigns
-- and their budgets, and five campaign designers in CRM who build the lists and creatives
-- and report on the results (SID MarketingManager, MarketingDesigner). Headcount and areas
-- are (est.), on the usual split of a Portuguese operator's consumer, product, brand and
-- business marketing. Designer 9 leaves at the end of July 2026, after the retention
-- campaign of 2026 (est.); designer 12 joins in June 2025 for the product campaigns.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_MKT_STAFF AS
WITH v AS (
  SELECT column1::NUMBER(4, 0) AS STAFF_K, column2::VARCHAR AS ROLE, column3::VARCHAR AS AREA, column4::VARCHAR AS UNIT,
         column5::DATE AS START_DATE, column6::DATE AS END_DATE
  FROM VALUES
    (1, 'GESTOR', 'Marketing', 'Direção de Marketing', '2019-09-02', NULL),
    (2, 'GESTOR', 'aquisição de clientes residenciais', 'Marketing de Consumo', '2021-03-01', NULL),
    (3, 'GESTOR', 'retenção e fidelização', 'Marketing de Consumo', '2020-06-15', NULL),
    (4, 'GESTOR', 'produto - fibra e convergência', 'Marketing de Produto', '2022-01-10', NULL),
    (5, 'GESTOR', 'produto - móvel', 'Marketing de Produto', '2021-10-04', NULL),
    (6, 'GESTOR', 'marca Floco', 'Marca Floco', '2024-09-02', NULL),
    (7, 'GESTOR', 'marketing empresarial', 'Marketing Empresarial', '2020-02-03', NULL),
    (8, 'DESIGNER', 'consumo', 'CRM e Campanhas', '2022-05-02', NULL),
    (9, 'DESIGNER', 'retenção', 'CRM e Campanhas', '2021-09-13', '2026-07-31'),
    (10, 'DESIGNER', 'Floco', 'CRM e Campanhas', '2024-11-04', NULL),
    (11, 'DESIGNER', 'empresas', 'CRM e Campanhas', '2023-04-03', NULL),
    (12, 'DESIGNER', 'produto', 'CRM e Campanhas', '2025-06-02', NULL)
), g AS (
  SELECT v.*, 990400000 + v.STAFF_K AS NAME_KEY,
         IFF(SYN_U(990400000 + v.STAFF_K, '99d_gender') < 0.55, 'F', 'M')::VARCHAR AS GENDER,
         -- age when hired: 26-48, the director 38-52 (est.)
         DATEADD(day, -FLOOR((IFF(v.STAFF_K = 1, 38, 26) + IFF(v.STAFF_K = 1, 14, 22) * SYN_U(990400000 + v.STAFF_K, '99d_age')) * 365.25)::INT,
                 v.START_DATE) AS BIRTH_DATE
  FROM v
), d AS (SELECT MIN(BIRTH_DECADE) AS LO, MAX(BIRTH_DECADE) AS HI FROM REF_FIRST_NAME)
-- Names from the national frequency lists, as the account managers' (02_world_92).
SELECT g.STAFF_K, g.ROLE, g.AREA, g.UNIT, g.START_DATE, g.END_DATE, g.GENDER, g.BIRTH_DATE,
       'MKT' || LPAD(g.STAFF_K::VARCHAR, 3, '0') AS STAFF_NO,
       CASE WHEN g.STAFF_K = 1 THEN IFF(g.GENDER = 'F', 'Diretora de Marketing', 'Diretor de Marketing')
            WHEN g.ROLE = 'GESTOR' THEN IFF(g.GENDER = 'F', 'Gestora', 'Gestor') || ' de ' || g.AREA
            ELSE 'Designer de campanhas - ' || g.AREA END::VARCHAR AS TITLE,
       g1.ITEM AS GIVEN1, s1.ITEM AS FAMILY_MOTHER, s2.ITEM AS FAMILY_FATHER
FROM g CROSS JOIN d
JOIN W_PICK g1 ON g1.LIST = 'FN_' || g.GENDER || '_' || LEAST(d.HI, GREATEST(d.LO, FLOOR(YEAR(g.BIRTH_DATE) / 10) * 10))
     AND g1.B = SYN_B(g.NAME_KEY, '99d_given1')
JOIN W_PICK s1 ON s1.LIST = 'SURNAME' AND s1.B = SYN_B(g.NAME_KEY, '99d_mother')
JOIN W_PICK s2 ON s2.LIST = 'SURNAME' AND s2.B = SYN_B(g.NAME_KEY, '99d_father');

-- Who owns and who designs each campaign: the manager of the campaign's area, the
-- designer of its team (est.).
CREATE OR REPLACE TABLE W_MKT_CAMPAIGN_STAFF AS
SELECT column1::NUMBER(4, 0) AS CAMPAIGN_N, column2::NUMBER(4, 0) AS MANAGER_K, column3::NUMBER(4, 0) AS DESIGNER_K
FROM VALUES (1, 2, 8), (2, 3, 9), (3, 6, 10), (4, 4, 8), (5, 3, 9), (6, 5, 12), (7, 2, 8), (8, 3, 9), (9, 7, 11), (10, 5, 12);

-- -----------------------------------------------------------------------------
-- The marketing plans (SID OperationalMarketingPlan): one per plan year, approved with the
-- company's annual plan (W_PLAN, 02_world_94), holding a programme per kind of campaign
-- (acquisition, retention, upsell, loyalty), each holding the plans of its campaigns. The
-- data starts on 1 October 2024, so the 2024 plan holds its fourth quarter only, approved
-- at the end of September 2024 (est.). A campaign belongs to the plan of the year it starts;
-- its plan is approved six weeks before it starts (est.), never before its annual plan. A
-- plan runs to the end of its year, or to its last campaign's end if later.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_MKT_PLAN AS
WITH ty AS (
  SELECT column1::NUMBER(2, 0) AS TYPE_K, column2::VARCHAR AS CAMPAIGN_TYPE, column3::VARCHAR AS TYPE_CODE, column4::VARCHAR AS PROGRAMME
  FROM VALUES (1, 'Aquisição', 'AQU', 'Programa de aquisição'), (2, 'Retenção', 'RET', 'Programa de retenção'),
              (3, 'Upsell', 'UPS', 'Programa de upsell'), (4, 'Fidelização', 'FID', 'Programa de fidelização')
), yr AS (
  SELECT 2024::NUMBER(4, 0) AS PLAN_YEAR, '2024-09-23'::DATE AS APPROVED_DATE, (SELECT START_DATE FROM W_PARAM) AS VALID_FROM
  UNION ALL SELECT PLAN_YEAR, APPROVED_DATE, APPROVED_DATE FROM W_PLAN
), cp AS (
  SELECT c.CAMPAIGN_N, c.NAME, c.START_DATE, c.END_DATE, YEAR(c.START_DATE) AS PLAN_YEAR, ty.TYPE_K, ty.TYPE_CODE, ty.PROGRAMME,
         s.MANAGER_K, y.VALID_FROM AS YEAR_FROM, y.APPROVED_DATE AS YEAR_APPROVED
  FROM W_CAMPAIGN c
  JOIN ty ON ty.CAMPAIGN_TYPE = c.CAMPAIGN_TYPE
  JOIN W_MKT_CAMPAIGN_STAFF s ON s.CAMPAIGN_N = c.CAMPAIGN_N
  JOIN yr y ON y.PLAN_YEAR = YEAR(c.START_DATE)
  WHERE c.START_DATE <= (SELECT END_DATE FROM W_PARAM)
)
SELECT y.PLAN_YEAR::NUMBER(8, 0) AS PLAN_N, 'PLANO'::VARCHAR AS LEVEL, y.PLAN_YEAR, NULL::NUMBER(2, 0) AS TYPE_K,
       NULL::NUMBER(4, 0) AS CAMPAIGN_N, NULL::NUMBER(8, 0) AS PARENT_PLAN_N,
       ('PMK-' || y.PLAN_YEAR)::VARCHAR AS CODE,
       IFF(y.PLAN_YEAR = 2024, 'Plano de marketing 2024 (4.º trimestre)', 'Plano de marketing ' || y.PLAN_YEAR)::VARCHAR AS NAME,
       'Plano de marketing'::VARCHAR AS PLAN_TYPE, y.VALID_FROM,
       GREATEST(DATE_FROM_PARTS(y.PLAN_YEAR, 12, 31), MAX(cp.END_DATE)) AS VALID_TO, y.APPROVED_DATE, 1::NUMBER(4, 0) AS OWNER_STAFF_K
FROM yr y JOIN cp ON cp.PLAN_YEAR = y.PLAN_YEAR
GROUP BY y.PLAN_YEAR, y.VALID_FROM, y.APPROVED_DATE
UNION ALL
SELECT cp.PLAN_YEAR * 10 + cp.TYPE_K, 'PROGRAMA', cp.PLAN_YEAR, cp.TYPE_K, NULL, cp.PLAN_YEAR,
       'PMK-' || cp.PLAN_YEAR || '-' || cp.TYPE_CODE, cp.PROGRAMME || ' ' || cp.PLAN_YEAR, 'Programa de marketing',
       MIN(cp.YEAR_FROM), GREATEST(DATE_FROM_PARTS(cp.PLAN_YEAR, 12, 31), MAX(cp.END_DATE)), MIN(cp.YEAR_APPROVED),
       -- a programme with campaigns of two managers is the director's
       IFF(COUNT(DISTINCT cp.MANAGER_K) = 1, MIN(cp.MANAGER_K), 1)
FROM cp GROUP BY cp.PLAN_YEAR, cp.TYPE_K, cp.TYPE_CODE, cp.PROGRAMME
UNION ALL
SELECT 100000 + cp.CAMPAIGN_N, 'CAMPANHA', cp.PLAN_YEAR, cp.TYPE_K, cp.CAMPAIGN_N, cp.PLAN_YEAR * 10 + cp.TYPE_K,
       'PMK-' || cp.PLAN_YEAR || '-C' || LPAD(cp.CAMPAIGN_N::VARCHAR, 2, '0'), 'Plano de campanha - ' || cp.NAME, 'Plano de campanha',
       GREATEST(DATEADD(day, -42, cp.START_DATE), cp.YEAR_FROM), cp.END_DATE, GREATEST(DATEADD(day, -42, cp.START_DATE), cp.YEAR_FROM),
       cp.MANAGER_K
FROM cp;

-- -----------------------------------------------------------------------------
-- Mass media (SID Media) SnowTelco and Floco advertise in. The direct channels (e-mail,
-- SMS, telemarketing) are the campaigns' waves, not media.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_MKT_MEDIA AS
SELECT column1::NUMBER(2, 0) AS MEDIA_K, column2::VARCHAR AS CODE, column3::VARCHAR AS NAME, column4::VARCHAR AS DESCRIPTION,
       column5::DATE AS VALID_FROM
FROM VALUES
  (1, 'TV', 'Televisão', 'Canais generalistas (RTP1, SIC, TVI) e canais por subscrição', '2005-01-01'),
  (2, 'RADIO', 'Rádio', 'Rádios nacionais e regionais', '2005-01-01'),
  (3, 'IMPRENSA', 'Imprensa', 'Jornais diários e semanários, imprensa económica', '2005-01-01'),
  (4, 'PESQUISA', 'Internet: pesquisa', 'Anúncios pagos nos motores de pesquisa', '2005-01-01'),
  (5, 'SOCIAL', 'Internet: redes sociais e vídeo', 'Anúncios no Facebook, Instagram, YouTube, TikTok e LinkedIn', '2010-01-01'),
  (6, 'EXTERIOR', 'Publicidade exterior', 'Outdoors, mupis, centros comerciais, estações e aeroportos', '2005-01-01'),
  (7, 'CINEMA', 'Cinema', 'Publicidade nas salas antes das sessões', '2005-01-01');

-- Media plans of the campaigns (allocated, EUR excluding VAT, net of media discounts; all
-- (est.): launches and Black Friday on TV, outdoor and online, the product campaigns on
-- radio and online, the business campaign in the business press and LinkedIn; the
-- retention campaigns reach only customers already chosen, by direct channels). The
-- forecast is the plan as booked when the campaign starts (within 3%, est.); the achieved
-- spend runs 12% under to 8% over the plan (est.).
CREATE OR REPLACE TABLE W_MKT_CAMPAIGN_MEDIA AS
WITH v AS (
  SELECT column1::NUMBER(4, 0) AS CAMPAIGN_N, column2::NUMBER(2, 0) AS MEDIA_K, column3::NUMBER(18, 2) AS ALLOCATED_EUR
  FROM VALUES
    (1, 1, 420000), (1, 2, 60000), (1, 4, 90000), (1, 5, 140000), (1, 6, 110000),
    (3, 1, 950000), (3, 4, 280000), (3, 5, 820000), (3, 6, 380000), (3, 7, 60000),
    (4, 2, 60000), (4, 4, 45000), (4, 5, 65000),
    (5, 5, 55000), (5, 6, 45000),
    (6, 2, 70000), (6, 4, 50000), (6, 5, 120000),
    (7, 1, 580000), (7, 2, 80000), (7, 4, 140000), (7, 5, 210000), (7, 6, 150000),
    (9, 3, 55000), (9, 4, 35000), (9, 5, 45000),
    (10, 2, 75000), (10, 4, 55000), (10, 5, 130000)
)
SELECT v.CAMPAIGN_N, v.MEDIA_K, v.ALLOCATED_EUR,
       ROUND(v.ALLOCATED_EUR * (1 + (SYN_U2(v.CAMPAIGN_N, v.MEDIA_K, '99d_media_fc') - 0.5) * 0.06), 2)::NUMBER(18, 2) AS FORECAST_EUR,
       ROUND(v.ALLOCATED_EUR * (1 + (SYN_U2(v.CAMPAIGN_N, v.MEDIA_K, '99d_media_act') - 0.6) * 0.2), 2)::NUMBER(18, 2) AS ACHIEVED_EUR
FROM v JOIN W_CAMPAIGN c ON c.CAMPAIGN_N = v.CAMPAIGN_N
WHERE c.START_DATE <= (SELECT END_DATE FROM W_PARAM);

-- -----------------------------------------------------------------------------
-- Budget lines (EUR excluding VAT). Per campaign:
--   1 e-mail and 2 SMS: EUR 0.0015 an e-mail and EUR 0.0080 an SMS sent through the
--     messaging platforms (est.);
--   3 telemarketing: the outsourcer's agent hour of the year (W_CARE_BPO_INVOICE, as SID
--     holds it in Atalaia Contact's invoices) over the calls its agents made (W_CARE_TASK_AGENT,
--     the call times SID holds on each telemarketing contact); planned at 110 seconds a call (est.);
--   4 creative production by the agency (est.);
--   10 + medium: the media plan above.
-- Allocated is the plan at approval: the target group's planned contacts (W_CAMPAIGN_PLAN).
-- Forecast is the view a week before the start: the contacts on the wave lists (planned
-- targets still customers that day). Achieved is what was done: the contacts made
-- (W_CAMPAIGN_TARGET) and the calls' time.
-- Per annual plan, line 99: brand communication, sponsorships and market research, not tied
-- to a campaign: EUR 9.0 million in 2025 and 9.3 million in 2026, about 1% of retail
-- revenue, and 2.25 million for the fourth quarter of 2024 (est.); achieved within 3% (est.),
-- for 2026 to the end of the data, pro rata.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_MKT_BUDGET_LINE AS
WITH r AS (
  SELECT YEAR(MONTH_START) AS Y, MAX(EUR_HOUR)::NUMBER(10, 2) AS EUR_HOUR FROM W_CARE_BPO_INVOICE WHERE ROLE = 'AGENTE' GROUP BY 1
), cp AS (
  -- (a year without outsourced hours, at a small scale, prices no call)
  SELECT c.CAMPAIGN_N, c.START_DATE, p.PLAN_N, COALESCE(r.EUR_HOUR, 0) AS START_EUR_HOUR
  FROM W_CAMPAIGN c JOIN W_MKT_PLAN p ON p.CAMPAIGN_N = c.CAMPAIGN_N AND p.LEVEL = 'CAMPANHA'
  LEFT JOIN r ON r.Y = YEAR(c.START_DATE)
), pl AS (
  SELECT p.CAMPAIGN_N, p.CHANNEL, COUNT(*) AS PLANNED,
         COUNT_IF(COALESCE(cl.CHURN_DATE, '9999-12-31') > DATEADD(day, -7, cp.START_DATE)) AS LISTED
  FROM W_CAMPAIGN_PLAN p JOIN cp ON cp.CAMPAIGN_N = p.CAMPAIGN_N JOIN W_CUST_LIFE cl ON cl.CUST_N = p.CUST_N
  WHERE p.ARM = 'ALVO' AND p.IS_PLANNED_CONTACT
  GROUP BY 1, 2
), act AS (
  SELECT CAMPAIGN_N, CHANNEL, COUNT(*) AS SENT FROM W_CAMPAIGN_TARGET GROUP BY 1, 2
), tm AS (
  SELECT MOD(ta.REF_N, 100) AS CAMPAIGN_N, SUM(DATEDIFF(second, ta.START_TS, ta.END_TS)) AS CALL_S,
         SUM((DATEDIFF(second, ta.START_TS, ta.END_TS) * COALESCE(r.EUR_HOUR, 0) / 3600)::NUMBER(18, 6)) AS CALL_EUR
  FROM W_CARE_TASK_AGENT ta LEFT JOIN r ON r.Y = YEAR(ta.START_TS)
  WHERE ta.TASK_KIND = 'TELEVENDA'
  GROUP BY 1
), ch AS (
  SELECT column1::NUMBER(2, 0) AS LINE_K, column2::VARCHAR AS CHANNEL, column3::VARCHAR AS LINE_NAME, column4::NUMBER(10, 4) AS UNIT_EUR
  FROM VALUES (1, 'E-mail', 'E-mail (plataforma de envio)', 0.0015), (2, 'SMS', 'SMS (plataforma de envio)', 0.0080),
              (3, 'Telemarketing', 'Televendas (Atalaia Contact)', NULL)
), prod AS (
  SELECT column1::NUMBER(4, 0) AS CAMPAIGN_N, column2::NUMBER(18, 2) AS ALLOCATED_EUR
  FROM VALUES (1, 120000), (2, 8000), (3, 260000), (4, 25000), (5, 15000), (6, 30000), (7, 130000), (8, 8000), (9, 20000), (10, 30000)
), brand AS (
  SELECT column1::NUMBER(4, 0) AS PLAN_YEAR, column2::NUMBER(18, 2) AS ALLOCATED_EUR
  FROM VALUES (2024, 2250000), (2025, 9000000), (2026, 9300000)
)
SELECT cp.PLAN_N, cp.CAMPAIGN_N, ch.LINE_K, ch.LINE_NAME::VARCHAR AS LINE_NAME,
       COALESCE(pl.PLANNED, 0)::NUMBER(12, 0) AS PLANNED_UNITS, COALESCE(pl.LISTED, 0)::NUMBER(12, 0) AS LISTED_UNITS,
       COALESCE(a.SENT, 0)::NUMBER(12, 0) AS ACHIEVED_UNITS,
       ROUND(IFF(ch.LINE_K = 3, COALESCE(pl.PLANNED, 0) * 110 * cp.START_EUR_HOUR / 3600, COALESCE(pl.PLANNED, 0) * ch.UNIT_EUR), 2)::NUMBER(18, 2) AS ALLOCATED_EUR,
       ROUND(IFF(ch.LINE_K = 3, COALESCE(pl.LISTED, 0) * 110 * cp.START_EUR_HOUR / 3600, COALESCE(pl.LISTED, 0) * ch.UNIT_EUR), 2)::NUMBER(18, 2) AS FORECAST_EUR,
       ROUND(IFF(ch.LINE_K = 3, COALESCE(tm.CALL_EUR, 0), COALESCE(a.SENT, 0) * ch.UNIT_EUR), 2)::NUMBER(18, 2) AS ACHIEVED_EUR
FROM cp CROSS JOIN ch
LEFT JOIN pl ON pl.CAMPAIGN_N = cp.CAMPAIGN_N AND pl.CHANNEL = ch.CHANNEL
LEFT JOIN act a ON a.CAMPAIGN_N = cp.CAMPAIGN_N AND a.CHANNEL = ch.CHANNEL
LEFT JOIN tm ON tm.CAMPAIGN_N = cp.CAMPAIGN_N AND ch.LINE_K = 3
UNION ALL
-- creative production: forecast within 4%, achieved within 10% of the plan (est.)
SELECT cp.PLAN_N, cp.CAMPAIGN_N, 4, 'Produção criativa (agência)', NULL, NULL, NULL, pr.ALLOCATED_EUR,
       ROUND(pr.ALLOCATED_EUR * (1 + (SYN_U(cp.CAMPAIGN_N, '99d_prod_fc') - 0.5) * 0.08), 2)::NUMBER(18, 2),
       ROUND(pr.ALLOCATED_EUR * (1 + (SYN_U(cp.CAMPAIGN_N, '99d_prod_act') - 0.5) * 0.2), 2)::NUMBER(18, 2)
FROM cp JOIN prod pr ON pr.CAMPAIGN_N = cp.CAMPAIGN_N
UNION ALL
SELECT cp.PLAN_N, cp.CAMPAIGN_N, 10 + m.MEDIA_K, 'Meios: ' || md.NAME, NULL, NULL, NULL, m.ALLOCATED_EUR, m.FORECAST_EUR, m.ACHIEVED_EUR
FROM cp JOIN W_MKT_CAMPAIGN_MEDIA m ON m.CAMPAIGN_N = cp.CAMPAIGN_N JOIN W_MKT_MEDIA md ON md.MEDIA_K = m.MEDIA_K
UNION ALL
SELECT p.PLAN_N, NULL, 99, 'Comunicação de marca, patrocínios e estudos de mercado', NULL, NULL, NULL, b.ALLOCATED_EUR,
       ROUND(b.ALLOCATED_EUR * (1 + (SYN_U(b.PLAN_YEAR, '99d_brand_fc') - 0.5) * 0.04), 2)::NUMBER(18, 2),
       ROUND(b.ALLOCATED_EUR * (1 + (SYN_U(b.PLAN_YEAR, '99d_brand_act') - 0.5) * 0.06)
             * IFF(b.PLAN_YEAR = YEAR((SELECT END_DATE FROM W_PARAM)),
                   (DATEDIFF(day, DATE_FROM_PARTS(b.PLAN_YEAR, 1, 1), (SELECT END_DATE FROM W_PARAM)) + 1) / 365, 1), 2)::NUMBER(18, 2)
FROM brand b JOIN W_MKT_PLAN p ON p.PLAN_N = b.PLAN_YEAR AND p.LEVEL = 'PLANO';

-- The budgets (SID Budget): a campaign's budget (atomic) is the sum of its lines; the brand
-- line is an atomic budget of the annual plan; a programme's budget (composite) sums its
-- campaigns'; an annual budget sums its programmes' and the brand budget. Each is held by
-- the owner of its plan (W_MKT_PLAN).
CREATE OR REPLACE TABLE W_MKT_BUDGET AS
WITH camp AS (
  SELECT l.PLAN_N AS BUDGET_N, 'ATOMICO'::VARCHAR AS KIND, l.PLAN_N, l.CAMPAIGN_N, p.PARENT_PLAN_N AS PARENT_BUDGET_N,
         SUM(l.ALLOCATED_EUR) AS ALLOCATED_EUR, SUM(l.FORECAST_EUR) AS FORECAST_EUR, SUM(l.ACHIEVED_EUR) AS ACHIEVED_EUR,
         MIN(p.OWNER_STAFF_K) AS HOLDER_STAFF_K
  FROM W_MKT_BUDGET_LINE l JOIN W_MKT_PLAN p ON p.PLAN_N = l.PLAN_N
  WHERE l.CAMPAIGN_N IS NOT NULL
  GROUP BY l.PLAN_N, l.CAMPAIGN_N, p.PARENT_PLAN_N
), brand AS (
  SELECT 900000 + l.PLAN_N AS BUDGET_N, 'ATOMICO'::VARCHAR AS KIND, l.PLAN_N, NULL::NUMBER(4, 0) AS CAMPAIGN_N, l.PLAN_N AS PARENT_BUDGET_N,
         l.ALLOCATED_EUR, l.FORECAST_EUR, l.ACHIEVED_EUR, 1 AS HOLDER_STAFF_K
  FROM W_MKT_BUDGET_LINE l WHERE l.LINE_K = 99
), prog AS (
  SELECT p.PLAN_N AS BUDGET_N, 'COMPOSTO'::VARCHAR AS KIND, p.PLAN_N, NULL::NUMBER(4, 0) AS CAMPAIGN_N, p.PARENT_PLAN_N AS PARENT_BUDGET_N,
         SUM(c.ALLOCATED_EUR) AS ALLOCATED_EUR, SUM(c.FORECAST_EUR) AS FORECAST_EUR, SUM(c.ACHIEVED_EUR) AS ACHIEVED_EUR,
         MIN(p.OWNER_STAFF_K) AS HOLDER_STAFF_K
  FROM W_MKT_PLAN p JOIN camp c ON c.PARENT_BUDGET_N = p.PLAN_N
  WHERE p.LEVEL = 'PROGRAMA'
  GROUP BY p.PLAN_N, p.PARENT_PLAN_N
), parts AS (
  SELECT PARENT_BUDGET_N, ALLOCATED_EUR, FORECAST_EUR, ACHIEVED_EUR FROM prog
  UNION ALL SELECT PARENT_BUDGET_N, ALLOCATED_EUR, FORECAST_EUR, ACHIEVED_EUR FROM brand
), yr AS (
  SELECT p.PLAN_N AS BUDGET_N, 'COMPOSTO'::VARCHAR AS KIND, p.PLAN_N, NULL::NUMBER(4, 0) AS CAMPAIGN_N, NULL::NUMBER(8, 0) AS PARENT_BUDGET_N,
         SUM(x.ALLOCATED_EUR) AS ALLOCATED_EUR, SUM(x.FORECAST_EUR) AS FORECAST_EUR, SUM(x.ACHIEVED_EUR) AS ACHIEVED_EUR,
         MIN(p.OWNER_STAFF_K) AS HOLDER_STAFF_K
  FROM W_MKT_PLAN p JOIN parts x ON x.PARENT_BUDGET_N = p.PLAN_N
  WHERE p.LEVEL = 'PLANO'
  GROUP BY p.PLAN_N
)
SELECT BUDGET_N::NUMBER(8, 0) AS BUDGET_N, KIND, PLAN_N::NUMBER(8, 0) AS PLAN_N, CAMPAIGN_N, PARENT_BUDGET_N::NUMBER(8, 0) AS PARENT_BUDGET_N,
       ALLOCATED_EUR::NUMBER(18, 2) AS ALLOCATED_EUR, FORECAST_EUR::NUMBER(18, 2) AS FORECAST_EUR, ACHIEVED_EUR::NUMBER(18, 2) AS ACHIEVED_EUR,
       HOLDER_STAFF_K::NUMBER(4, 0) AS HOLDER_STAFF_K
FROM yr
UNION ALL SELECT * FROM prog
UNION ALL SELECT * FROM camp
UNION ALL SELECT * FROM brand;

-- -----------------------------------------------------------------------------
-- The creative of each wave (one per campaign and channel): the e-mail's subject, the SMS
-- text (GSM-7, without accents, so that it fits one SMS of 160 characters) and the call
-- script's outline. Every marketing message carries a way to opt out (Lei 41/2004, art.
-- 13.º-A); a call states who calls and why at the start, and a sale by phone binds the
-- customer only once confirmed in writing (DL 24/2014, art. 5.º, sales_rules.csv). The new
-- minimum-term contracts promoted get the 25% sign-up discount for six months that every
-- such contract gets on its bills (02_world_70).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_MKT_CREATIVE AS
SELECT column1::NUMBER(4, 0) AS CAMPAIGN_N, column2::VARCHAR AS EMAIL_SUBJECT, column3::VARCHAR AS SMS_TEXT, column4::VARCHAR AS CALL_SCRIPT
FROM VALUES
  (1, 'Black Friday SnowTelco: Snow 4 1 Giga com 25% de desconto nos primeiros 6 meses',
      'SnowTelco Black Friday: movel, fibra 1 Giga e TV no Snow 4 1 Giga com 25% de desconto 6 meses. Ate 2/12 em snowtelco.pt. STOP para nao receber',
      'Identificação da SnowTelco e do fim comercial; proposta Snow 4 1 Giga com 25% de desconto nos primeiros 6 meses e fidelização de 24 meses; envio do resumo do contrato e pedido de confirmação escrita'),
  (2, 'Obrigado por estar connosco: condições especiais no Snow 4 500',
      'SnowTelco: obrigado por estar connosco. Temos condicoes especiais para si no Snow 4 500. Veja em snowtelco.pt/ofertas. STOP para nao receber',
      'Identificação da SnowTelco; agradecimento ao cliente sem fidelização; proposta Snow 4 500 com novo período de 24 meses e desconto de adesão; resumo do contrato e confirmação escrita'),
  (3, 'Chegou a Floco: 50 GB por mês, sem fidelização e sem taxa de ativação',
      'Chegou a Floco, a marca digital da SnowTelco: 50 GB sem fidelizacao nem taxa de ativacao, tudo na app. Saiba mais em snowtelco.pt/floco. STOP para nao receber',
      'Identificação da SnowTelco e da marca Floco; Floco 50 GB sem fidelização e sem taxa de ativação, contratada na app; envio do resumo do contrato e confirmação escrita'),
  (4, 'Passe para 1 Giga: Snow Casa 1 Giga com 25% de desconto nos primeiros 6 meses',
      'SnowTelco: passe a sua fibra para 1 Giga com o Snow Casa 1 Giga e 25% de desconto 6 meses. Saiba mais em snowtelco.pt/1giga. STOP para nao receber',
      'Identificação da SnowTelco; mudança para Snow Casa 1 Giga com 25% de desconto nos primeiros 6 meses e fidelização de 24 meses; resumo do contrato e confirmação escrita'),
  (5, 'Neste verão, use o seu tarifário na UE como em Portugal',
      'SnowTelco: neste verao use os seus minutos e dados na UE como em Portugal. Fora da UE ative um pacote na app Snow. STOP para nao receber',
      'Identificação da SnowTelco; roaming na UE ao preço nacional e pacotes de roaming fora da UE na app Snow; sem proposta de venda'),
  (6, 'Regresso às aulas: dados ilimitados em 5G com o Snow Móvel Ilimitado 5G',
      'SnowTelco Regresso as aulas: dados ilimitados em 5G com o Snow Movel Ilimitado 5G. Mude ja em snowtelco.pt ou na app Snow. STOP para nao receber',
      'Identificação da SnowTelco; mudança para Snow Móvel Ilimitado 5G sem fidelização; resumo do contrato e confirmação escrita'),
  (7, 'Black Friday: Snow 5 Max com 25% de desconto nos primeiros 6 meses',
      'SnowTelco Black Friday: tudo no Snow 5 Max com 25% de desconto nos primeiros 6 meses. Ate 1/12 em snowtelco.pt. STOP para nao receber',
      'Identificação da SnowTelco e do fim comercial; proposta Snow 5 Max com 25% de desconto nos primeiros 6 meses e fidelização de 24 meses; resumo do contrato e confirmação escrita'),
  (8, 'A sua fidelização terminou: conheça as condições do Snow 4 1 Giga',
      'SnowTelco: a sua fidelizacao terminou. Conheca as condicoes do Snow 4 1 Giga para clientes como voce em snowtelco.pt/ofertas. STOP para nao receber',
      'Identificação da SnowTelco; cliente fora de fidelização; proposta Snow 4 1 Giga com novo período de 24 meses e desconto de adesão; resumo do contrato e confirmação escrita'),
  (9, 'Frota 5G: Snow Empresas Ilimitado 5G em todas as linhas da sua empresa',
      'SnowTelco Empresas: dados ilimitados em 5G em todas as linhas com o Snow Empresas Ilimitado 5G. Fale com o seu gestor. STOP para nao receber',
      'Identificação da SnowTelco; Snow Empresas Ilimitado 5G para a frota da empresa, com 25% de desconto nos primeiros 6 meses de cada linha; marcação de reunião com o gestor de conta'),
  (10, 'Regresso às aulas 2026: dados ilimitados em 5G com o Snow Móvel Ilimitado 5G',
       'SnowTelco Regresso as aulas: dados ilimitados em 5G com o Snow Movel Ilimitado 5G. Mude em snowtelco.pt ou na app Snow. STOP para nao receber',
       'Identificação da SnowTelco; mudança para Snow Móvel Ilimitado 5G sem fidelização; resumo do contrato e confirmação escrita');

-- -----------------------------------------------------------------------------
-- How each goal of the annual plan was to be met (SID GoalStrategy): the initiatives the
-- plan names for each company KPI. They are the ones the data holds: the yearly price
-- updates (REF_PLAN_RULE), the retention offers before a term ends and the campaigns
-- (02_world_30), the outsourced contact centre (02_world_98), the network works and site
-- power (02_world_95b, 97), the complaint handling (02_world_91).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_GOAL_STRATEGY AS
SELECT v.column1::NUMBER(4, 0) AS PLAN_YEAR, v.column2::NUMBER(2, 0) AS KPI_N, v.column3::VARCHAR AS NAME, v.column4::VARCHAR AS MANNER,
       p.APPROVED_DATE
FROM VALUES
  (2025, 1, 'Atualização de preços e mudança para pacotes e fibra',
   'Atualização anual de preços a 1 de fevereiro de 2025 (cerca de 2,4% na oferta mediana), comunicada com 30 dias de antecedência; mudança de clientes para pacotes convergentes e fibra (campanha Upgrade Fibra 1 Giga) e para tarifários móveis superiores (Regresso às aulas)'),
  (2025, 2, 'Reter a base perante a entrada da DIGI',
   'Ofertas de retenção um a três meses antes do fim da fidelização (exceto um grupo de controlo de 10%); campanha Retenção pós-entrada DIGI até 31 de março; lançamento da marca digital Floco a 3 de fevereiro'),
  (2025, 3, 'Campanhas de aquisição e marca Floco',
   'Lançamento Floco (3 de fevereiro a 30 de abril) e Black Friday Snow 5 Max (21 de novembro a 1 de dezembro), com desconto de adesão de 25% nos primeiros 6 meses dos contratos com fidelização'),
  (2025, 4, 'Ofertas de retenção e campanha pós-DIGI',
   'Ofertas de retenção antes do fim de cada fidelização, com novo período e desconto de fidelização; campanha Retenção pós-entrada DIGI aos clientes sem fidelização'),
  (2025, 5, 'Móvel: upsell e cartões adicionais',
   'Regresso às aulas - Móvel Ilimitado 5G (setembro e outubro) e cartões adicionais nos pacotes; Floco para os clientes que preferem uma oferta digital sem fidelização'),
  (2025, 6, 'Fibra: upgrade e pacotes convergentes',
   'Upgrade Fibra 1 Giga (15 de maio a 15 de julho) e Black Friday Snow 5 Max; venda de pacotes convergentes com fibra nas lojas, online e televendas'),
  (2025, 7, 'Dimensionamento do atendimento',
   'Linha de apoio com a equipa própria e a Atalaia Contact (Porto e Covilhã), turnos ao dimensionamento de cada fila; chamada de retorno em vez de espera; reforço das televendas nas campanhas'),
  (2025, 8, 'Disponibilidade da rede',
   'Ampliações de capacidade e de backhaul nos sites mais carregados; baterias e geradores nos sites críticos; resposta às intempéries e incêndios com equipas no terreno'),
  (2025, 9, 'Menos reclamações escritas',
   'Resposta às reclamações escritas em 15 dias úteis; correção dos erros de faturação e créditos de boa vontade nas contestações procedentes; créditos automáticos por indisponibilidade do serviço'),
  (2026, 1, 'Atualização de preços e mudança para pacotes e fibra',
   'Atualização anual de preços a 1 de fevereiro de 2026 (cerca de 2,3% na oferta mediana; Floco sem aumento), comunicada com 30 dias de antecedência; mudança para pacotes e fibra; upsell móvel e empresarial (Regresso às aulas 2026, Empresas: Frota 5G)'),
  (2026, 2, 'Reter os clientes no fim da fidelização',
   'Ofertas de retenção antes do fim de cada fidelização (exceto um grupo de controlo de 10%) e campanha Retenção fim de fidelização 2026 (15 de janeiro a 30 de junho); Floco a ganhar clientes aos outros operadores'),
  (2026, 3, 'Floco e campanha de Black Friday',
   'Floco a ganhar clientes aos outros operadores todo o ano; campanha de Black Friday no fim de novembro; desconto de adesão de 25% nos primeiros 6 meses dos contratos com fidelização'),
  (2026, 4, 'Ofertas e campanha de retenção',
   'Ofertas de retenção antes do fim de cada fidelização e campanha Retenção fim de fidelização 2026 aos clientes sem fidelização'),
  (2026, 5, 'Móvel: upsell e frotas empresariais',
   'Regresso às aulas 2026 (setembro e outubro) e Empresas: Frota 5G (março a maio) para as linhas das empresas'),
  (2026, 6, 'Fibra nos pacotes convergentes',
   'Venda de pacotes convergentes com fibra nas lojas, online e televendas, e mudança de clientes para velocidades superiores'),
  (2026, 7, 'Dimensionamento do atendimento',
   'Linha de apoio com a equipa própria e a Atalaia Contact, ao dimensionamento de cada fila; chamada de retorno em vez de espera'),
  (2026, 8, 'Disponibilidade da rede',
   'Ampliações de capacidade e de backhaul; baterias e geradores nos sites críticos depois do apagão de 28 de abril de 2025; reparação rápida dos cortes das tempestades'),
  (2026, 9, 'Menos reclamações escritas',
   'Resposta às reclamações escritas em 15 dias úteis; correção dos erros de faturação e créditos de boa vontade; créditos automáticos por indisponibilidade do serviço') v
JOIN W_PLAN p ON p.PLAN_YEAR = v.column1;

-- -----------------------------------------------------------------------------
-- How each contract was signed (SID AgreementAuthorization) and when its signatures were
-- complete (AgreementApproval). The contracts are SID's (loads/products.py, sales.py):
-- every minimum-term contract (a plan with a term and a main line), every renewal of a minimum
-- term (a retention offer accepted, Refidelização, or a large company's or public body's
-- renewal by contract, Renovação do contrato), and the contract of every won B2B deal. No term
-- is renewed without a signature (02_world_30). The method follows how the contract was sold:
--   shop (channel 1): handwritten digital signature on a tablet;
--   dealer (4): tablet, or paper in 20% (est.);
--   door-to-door (6): in writing (DL 24/2014, art. 9.º): paper in 70%, tablet in 30% (est.);
--   online (2): acceptance with a code sent by SMS;
--   phone (3): the contract binds only once the customer confirms in writing after SnowTelco's
--     call (DL 24/2014, art. 5.º, n.º 7), or, when the customer called, after receiving the
--     contract summary (Lei 16/2022, art. 120.º; both in sales_rules.csv): 0-2 days later
--     (est.), before the service starts. SnowTelco called when the customer had answered a
--     telemarketing campaign in the 30 days before the order;
--   account manager (5): advanced electronic signature of the company's representative, or a
--     qualified one for a public body (est.);
--   retention offer: the retention team's call, confirmed in writing 0-2 days later (est.);
--   renewal by contract: the qualified electronic signature of the company's or public body's
--     representative, together with its renewal deal's contract (02_world_92: the same minute
--     of the close date) or, for a term renewed before the data, in the afternoon of the office
--     day on or before a day drawn 0-29 days before the new term (est., as 02_world_92 dates a
--     renewal's close);
--   B2B deal contract: both sides, by qualified electronic signature (public procurement
--     platforms for public contracts), SnowTelco's attorney in the morning of the close date
--     and the customer in the afternoon (est.).
-- A contract signed in the data has its order; one signed before the data began takes a
-- channel drawn from the data's own mix of signing orders for its customer type, signed 1-10
-- days before it starts (est.); one renewed before the data was accepted from a retention
-- offer 30-90 days before it started (as 02_world_30 draws the offers).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_CONTRACT_SIGNATURE AS
WITH ml AS (SELECT DISTINCT SUB_N FROM W_LINE),
signup AS (
  SELECT s.SUB_N, s.CUST_N, c.CUST_TYPE, s.START_DATE, (rn.CUST_N IS NOT NULL) AS RENEWED_BEFORE
  FROM W_SUBSCRIPTION s
  JOIN ml ON ml.SUB_N = s.SUB_N
  JOIN CAT_OFFER o ON o.OFFER_CODE = s.OFFER_CODE
  JOIN W_CUSTOMER c ON c.CUST_N = s.CUST_N
  LEFT JOIN W_CONTRACT_TERM rn ON rn.CONTRACT_SUB_N = s.SUB_N AND rn.TERM_K = 0 AND rn.TERM_KIND = 'RENOVACAO_ANTERIOR'
  WHERE s.LOYALTY_MONTHS > 0
), ord AS (
  -- the order that created the contract's subscription, placed on or before its start
  SELECT o.SUB_N, o.CUST_N, o.ORDER_N, o.SALES_CHANNEL, o.ORDER_DATE
  FROM W_ORDER o JOIN W_SUBSCRIPTION s ON s.SUB_N = o.SUB_N
  WHERE o.ORDER_TYPE IN ('ADESAO', 'ALTERACAO', 'ADICAO') AND o.ORDER_DATE <= s.START_DATE
  QUALIFY ROW_NUMBER() OVER (PARTITION BY o.SUB_N ORDER BY o.ORDER_DATE, o.ORDER_N) = 1
), outb AS (
  SELECT DISTINCT o.ORDER_N
  FROM ord o JOIN W_CAMPAIGN_TARGET t ON t.CUST_N = o.CUST_N AND t.CHANNEL = 'Telemarketing' AND t.RESPONDED
       AND t.CONTACT_DATE BETWEEN DATEADD(day, -30, o.ORDER_DATE) AND o.ORDER_DATE
  WHERE o.SALES_CHANNEL = 3
), outb_share AS (
  SELECT COUNT(b.ORDER_N) / NULLIF(COUNT(*), 0) AS SHARE FROM ord o LEFT JOIN outb b ON b.ORDER_N = o.ORDER_N WHERE o.SALES_CHANNEL = 3
), mix AS (
  SELECT c.CUST_TYPE, o.SALES_CHANNEL, COUNT(*) AS N
  FROM W_ORDER o JOIN W_SUBSCRIPTION s ON s.SUB_N = o.SUB_N JOIN W_CUSTOMER c ON c.CUST_N = o.CUST_N
  WHERE o.ORDER_TYPE IN ('ADESAO', 'ALTERACAO') AND s.LOYALTY_MONTHS > 0
  GROUP BY 1, 2
), cum AS (
  SELECT CUST_TYPE, SALES_CHANNEL,
         (SUM(N) OVER (PARTITION BY CUST_TYPE ORDER BY SALES_CHANNEL ROWS UNBOUNDED PRECEDING) - N) / SUM(N) OVER (PARTITION BY CUST_TYPE) AS LO,
         SUM(N) OVER (PARTITION BY CUST_TYPE ORDER BY SALES_CHANNEL ROWS UNBOUNDED PRECEDING) / SUM(N) OVER (PARTITION BY CUST_TYPE) AS HI
  FROM mix
), su AS (
  -- a customer type with no signing order in the data (at a small scale) takes the residential bundles' mix
  SELECT u.*, o.ORDER_N, o.SALES_CHANNEL AS ORDER_CHANNEL, o.ORDER_DATE, (b.ORDER_N IS NOT NULL) AS ORDER_OUTBOUND,
         IFF(mt.CUST_TYPE IS NULL, 'RES_BUNDLE', u.CUST_TYPE) AS MIX_TYPE, SYN_U(u.SUB_N, '99d_sigch') AS U_CH
  FROM signup u LEFT JOIN ord o ON o.SUB_N = u.SUB_N LEFT JOIN outb b ON b.ORDER_N = o.ORDER_N
  LEFT JOIN (SELECT DISTINCT CUST_TYPE FROM mix) mt ON mt.CUST_TYPE = u.CUST_TYPE
), su2 AS (
  SELECT su.*,
         CASE WHEN su.ORDER_N IS NOT NULL THEN su.ORDER_CHANNEL::VARCHAR WHEN su.RENEWED_BEFORE THEN 'R' ELSE k.SALES_CHANNEL::VARCHAR END AS CH,
         CASE WHEN su.ORDER_N IS NOT NULL THEN 'ENCOMENDA' WHEN su.RENEWED_BEFORE THEN 'RETENCAO' ELSE 'SORTEIO' END AS CHANNEL_SOURCE
  FROM su LEFT JOIN cum k ON su.ORDER_N IS NULL AND NOT su.RENEWED_BEFORE AND k.CUST_TYPE = su.MIX_TYPE AND su.U_CH >= k.LO AND su.U_CH < k.HI
), su3 AS (
  -- the day the contract was presented and the day it was signed
  SELECT su2.*,
         CASE WHEN su2.CHANNEL_SOURCE = 'ENCOMENDA' THEN su2.ORDER_DATE
              WHEN su2.CHANNEL_SOURCE = 'RETENCAO' THEN DATEADD(day, -(30 + FLOOR(60 * SYN_U(su2.SUB_N, '99d_sigret')))::INT, su2.START_DATE)
              ELSE DATEADD(day, -(1 + FLOOR(10 * SYN_U(su2.SUB_N, '99d_siglag')))::INT, su2.START_DATE) END AS PRESENTED_DATE,
         IFF(su2.CH IN ('3', 'R'), FLOOR(3 * SYN_U(su2.SUB_N, '99d_sigconf'))::INT, 0) AS CONF_DAYS,
         COALESCE(su2.ORDER_OUTBOUND, FALSE) OR (su2.CHANNEL_SOURCE = 'SORTEIO' AND SYN_U(su2.SUB_N, '99d_sigout') < COALESCE(sh.SHARE, 0)) AS OUTBOUND,
         SYN_U(su2.SUB_N, '99d_sigpaper') < CASE su2.CH WHEN '4' THEN 0.20 WHEN '6' THEN 0.70 ELSE 0 END AS IS_PAPER
  FROM su2 CROSS JOIN outb_share sh
), signups AS (
  SELECT 'ADESAO'::VARCHAR AS AGR_KIND, s.SUB_N AS AGR_N, s.CUST_N, s.CUST_TYPE, 1 AS SIGNER_K, s.ORDER_N, NULL::NUMBER(38, 0) AS QUOTE_N,
         s.CH AS CHANNEL, s.CHANNEL_SOURCE, s.IS_PAPER, s.START_DATE AS CONTRACT_START,
         'CT-' || YEAR(s.START_DATE) || '-' || LPAD(s.SUB_N::VARCHAR, 11, '0') AS DOC_NUMBER,
         CASE WHEN s.CH = 'R' OR (s.CH = '3' AND s.OUTBOUND) THEN 'Consentimento escrito após chamada da SnowTelco (DL 24/2014, art. 5.º, n.º 7)'
              WHEN s.CH = '3' THEN 'Confirmação após receção do resumo do contrato (Lei 16/2022, art. 120.º)'
              WHEN s.CH = '1' THEN 'Assinatura digital em tablet na loja'
              WHEN s.CH = '4' AND s.IS_PAPER THEN 'Assinatura em papel no agente autorizado'
              WHEN s.CH = '4' THEN 'Assinatura digital em tablet no agente autorizado'
              WHEN s.CH = '6' AND s.IS_PAPER THEN 'Assinatura em papel (contrato fora do estabelecimento, DL 24/2014, art. 9.º)'
              WHEN s.CH = '6' THEN 'Assinatura digital em tablet (contrato fora do estabelecimento, DL 24/2014, art. 9.º)'
              WHEN s.CH = '2' THEN 'Aceitação online com código de confirmação enviado por SMS'
              WHEN s.CUST_TYPE = 'PUB' THEN 'Assinatura eletrónica qualificada do representante do organismo'
              ELSE 'Assinatura eletrónica avançada do representante da empresa' END AS METHOD,
         -- signing hours: shops and dealers 10:00-22:00, online 08:00-24:00, phone and SMS confirmations
         -- 09:00-22:00, account managers 09:00-19:00, door-to-door 10:00-21:00 (est.)
         DATEADD(minute, CASE s.CH WHEN '2' THEN 480 WHEN '5' THEN 540 WHEN '3' THEN 540 WHEN 'R' THEN 540 ELSE 600 END
                         + FLOOR(SYN_U(s.SUB_N, '99d_sigpres') * CASE s.CH WHEN '2' THEN 960 WHEN '5' THEN 600 WHEN '6' THEN 660 ELSE 720 END),
                 s.PRESENTED_DATE::TIMESTAMP_NTZ) AS PRESENTED_TS,
         -- a confirmation never falls on or after the day the service starts
         DATEADD(minute, CASE s.CH WHEN '2' THEN 480 WHEN '5' THEN 540 WHEN '3' THEN 540 WHEN 'R' THEN 540 ELSE 600 END
                         + FLOOR(SYN_U(s.SUB_N, '99d_sigmin') * CASE s.CH WHEN '2' THEN 960 WHEN '5' THEN 600 WHEN '6' THEN 660 ELSE 720 END),
                 DATEADD(day, GREATEST(0, LEAST(s.CONF_DAYS, DATEDIFF(day, s.PRESENTED_DATE, s.START_DATE) - 1)), s.PRESENTED_DATE)::TIMESTAMP_NTZ) AS SIGNED_RAW
  FROM su3 s
), renewals AS (
  SELECT 'RENOVACAO'::VARCHAR AS AGR_KIND, 5000000000000 + t.CONTRACT_SUB_N * 100 + t.TERM_K AS AGR_N, t.CUST_N, c.CUST_TYPE, 1 AS SIGNER_K,
         NULL::NUMBER(38, 0) AS ORDER_N, NULL::NUMBER(38, 0) AS QUOTE_N, 'R' AS CHANNEL, 'RETENCAO' AS CHANNEL_SOURCE, FALSE AS IS_PAPER,
         t.TERM_START AS CONTRACT_START,
         'CT-' || YEAR(t.TERM_START) || '-' || LPAD(t.CONTRACT_SUB_N::VARCHAR, 11, '0') || '-R' || t.TERM_K AS DOC_NUMBER,
         'Consentimento escrito após chamada da SnowTelco (DL 24/2014, art. 5.º, n.º 7)' AS METHOD,
         DATEADD(minute, 540 + FLOOR(SYN_U2(t.CONTRACT_SUB_N, t.TERM_K, '99d_rnpres') * 720), t.RET_OFFER_DATE::TIMESTAMP_NTZ) AS PRESENTED_TS,
         DATEADD(minute, 540 + FLOOR(SYN_U2(t.CONTRACT_SUB_N, t.TERM_K, '99d_rnmin') * 780),
                 DATEADD(day, LEAST(FLOOR(3 * SYN_U2(t.CONTRACT_SUB_N, t.TERM_K, '99d_rnconf'))::INT, DATEDIFF(day, t.RET_OFFER_DATE, t.TERM_START) - 1),
                         t.RET_OFFER_DATE)::TIMESTAMP_NTZ) AS SIGNED_RAW
  FROM W_CONTRACT_TERM t
  JOIN W_SUBSCRIPTION s ON s.SUB_N = t.CONTRACT_SUB_N
  JOIN CAT_OFFER o ON o.OFFER_CODE = s.OFFER_CODE
  JOIN W_CUSTOMER c ON c.CUST_N = t.CUST_N
  JOIN ml ON ml.SUB_N = s.SUB_N
  WHERE t.TERM_K >= 1 AND t.IS_IN_TERM AND t.STATUS IN ('CONCLUIDO', 'CESSADO', 'EM_CURSO') AND t.TERM_KIND = 'REFIDELIZACAO'
), biz AS (
  -- a large company's or public body's renewal by contract, signed with its won renewal deal, the
  -- method its customer signed the deal with; one renewed before the data has no deal
  SELECT t.CUST_N, c.CUST_TYPE, t.CONTRACT_SUB_N, t.TERM_K, t.TERM_START, o.OPP_N, o.CLOSE_DATE, o.PROCEDURE,
         DATEADD(day, -FLOOR(30 * SYN_U2(t.CONTRACT_SUB_N, t.TERM_K, '99d_bzday'))::INT, t.TERM_START) AS DAY_DRAW
  FROM W_CONTRACT_TERM t
  JOIN W_SUBSCRIPTION s ON s.SUB_N = t.CONTRACT_SUB_N
  JOIN CAT_OFFER co ON co.OFFER_CODE = s.OFFER_CODE
  JOIN W_CUSTOMER c ON c.CUST_N = t.CUST_N
  JOIN ml ON ml.SUB_N = s.SUB_N
  LEFT JOIN W_OPPORTUNITY o ON o.KIND = 'RENOVACAO' AND o.OUTCOME = 'GANHA' AND o.CUST_N = t.CUST_N AND o.ANCHOR = t.TERM_START
  WHERE t.TERM_K >= 1 AND t.IS_IN_TERM AND t.STATUS IN ('CONCLUIDO', 'CESSADO', 'EM_CURSO') AND t.TERM_KIND = 'RENOVACAO_CONTRATUAL'
), biz_renewals AS (
  SELECT 'RENOVACAO'::VARCHAR AS AGR_KIND, 5000000000000 + b.CONTRACT_SUB_N * 100 + b.TERM_K AS AGR_N, b.CUST_N, b.CUST_TYPE, 1 AS SIGNER_K,
         NULL::NUMBER(38, 0) AS ORDER_N, NULL::NUMBER(38, 0) AS QUOTE_N, '5' AS CHANNEL, 'PROPOSTA' AS CHANNEL_SOURCE, FALSE AS IS_PAPER,
         b.TERM_START AS CONTRACT_START,
         'CT-' || YEAR(b.TERM_START) || '-' || LPAD(b.CONTRACT_SUB_N::VARCHAR, 11, '0') || '-R' || b.TERM_K AS DOC_NUMBER,
         IFF(b.PROCEDURE IS NOT NULL OR (b.OPP_N IS NULL AND b.CUST_TYPE = 'PUB'),
             'Assinatura eletrónica qualificada na plataforma de contratação pública',
             'Assinatura eletrónica qualificada do representante da entidade') AS METHOD,
         -- the deal's customer signature; before the data, an office day (a weekday before the calendar starts)
         IFF(b.OPP_N IS NOT NULL,
             DATEADD(minute, 840 + FLOOR(SYN_U2(b.OPP_N, 1, '99d_dlmin') * 240), b.CLOSE_DATE::TIMESTAMP_NTZ),
             DATEADD(minute, 840 + FLOOR(SYN_U2(b.CONTRACT_SUB_N, b.TERM_K, '99d_bzmin') * 240),
                     COALESCE(k.PREV_OFFICE_DAY, DATEADD(day, -GREATEST(0, DAYOFWEEKISO(b.DAY_DRAW) - 5), b.DAY_DRAW))::TIMESTAMP_NTZ)) AS PRESENTED_TS,
         PRESENTED_TS AS SIGNED_RAW
  FROM biz b LEFT JOIN W_CAL k ON k.D = b.DAY_DRAW
), deal AS (
  SELECT q.OPP_N, q.QUOTE_N, o.CUST_N, o.CUST_TYPE, o.CLOSE_DATE, o.PROCEDURE
  FROM W_QUOTE q
  JOIN W_OPPORTUNITY o ON o.OPP_N = q.OPP_N
  JOIN (SELECT DISTINCT QUOTE_N FROM W_QUOTE_ITEM) i ON i.QUOTE_N = q.QUOTE_N
  WHERE q.STATUS = 'Aceite'
), deals AS (
  SELECT 'EMPRESARIAL'::VARCHAR AS AGR_KIND, d.OPP_N AS AGR_N, d.CUST_N, d.CUST_TYPE, k.SIGNER_K, NULL::NUMBER(38, 0) AS ORDER_N, d.QUOTE_N,
         NULL::VARCHAR AS CHANNEL, 'PROPOSTA' AS CHANNEL_SOURCE, FALSE AS IS_PAPER, d.CLOSE_DATE AS CONTRACT_START,
         'CTE-' || YEAR(d.CLOSE_DATE) || '-' || LPAD(d.OPP_N::VARCHAR, 6, '0') AS DOC_NUMBER,
         CASE WHEN k.SIGNER_K = 2 THEN 'Assinatura eletrónica qualificada do procurador da SnowTelco'
              WHEN d.PROCEDURE IS NOT NULL THEN 'Assinatura eletrónica qualificada na plataforma de contratação pública'
              WHEN d.CUST_TYPE IN ('PUB', 'CORP') THEN 'Assinatura eletrónica qualificada do representante da entidade'
              ELSE 'Assinatura eletrónica avançada do representante da empresa' END AS METHOD,
         DATEADD(minute, IFF(k.SIGNER_K = 2, 540, 840) + FLOOR(SYN_U2(d.OPP_N, k.SIGNER_K, '99d_dlmin') * 240), d.CLOSE_DATE::TIMESTAMP_NTZ) AS PRESENTED_TS,
         DATEADD(minute, IFF(k.SIGNER_K = 2, 540, 840) + FLOOR(SYN_U2(d.OPP_N, k.SIGNER_K, '99d_dlmin') * 240), d.CLOSE_DATE::TIMESTAMP_NTZ) AS SIGNED_RAW
  FROM deal d CROSS JOIN (SELECT 1 AS SIGNER_K UNION ALL SELECT 2) k
), a AS (
  SELECT AGR_KIND::VARCHAR AS AGR_KIND, AGR_N::NUMBER(38, 0) AS AGR_N, CUST_N, CUST_TYPE::VARCHAR AS CUST_TYPE, SIGNER_K::NUMBER(1, 0) AS SIGNER_K,
         ORDER_N, QUOTE_N, CHANNEL::VARCHAR AS CHANNEL, CHANNEL_SOURCE::VARCHAR AS CHANNEL_SOURCE, IS_PAPER, CONTRACT_START,
         DOC_NUMBER::VARCHAR AS DOC_NUMBER, METHOD::VARCHAR AS METHOD, PRESENTED_TS, GREATEST(SIGNED_RAW, PRESENTED_TS) AS SIGNED_TS FROM signups
  UNION ALL SELECT AGR_KIND, AGR_N, CUST_N, CUST_TYPE, SIGNER_K, ORDER_N, QUOTE_N, CHANNEL, CHANNEL_SOURCE, IS_PAPER, CONTRACT_START, DOC_NUMBER, METHOD,
         PRESENTED_TS, GREATEST(SIGNED_RAW, PRESENTED_TS) FROM renewals
  UNION ALL SELECT AGR_KIND, AGR_N, CUST_N, CUST_TYPE, SIGNER_K, ORDER_N, QUOTE_N, CHANNEL, CHANNEL_SOURCE, IS_PAPER, CONTRACT_START, DOC_NUMBER, METHOD,
         PRESENTED_TS, SIGNED_RAW FROM biz_renewals
  UNION ALL SELECT AGR_KIND, AGR_N, CUST_N, CUST_TYPE, SIGNER_K, ORDER_N, QUOTE_N, CHANNEL, CHANNEL_SOURCE, IS_PAPER, CONTRACT_START, DOC_NUMBER, METHOD,
         PRESENTED_TS, SIGNED_RAW FROM deals
)
SELECT a.AGR_KIND, a.AGR_N::NUMBER(38, 0) AS AGR_N, a.CUST_N, a.CUST_TYPE, a.SIGNER_K::NUMBER(1, 0) AS SIGNER_K, a.ORDER_N, a.QUOTE_N,
       a.CHANNEL::VARCHAR AS CHANNEL, a.CHANNEL_SOURCE::VARCHAR AS CHANNEL_SOURCE, a.IS_PAPER, a.CONTRACT_START, a.DOC_NUMBER::VARCHAR AS DOC_NUMBER,
       a.METHOD::VARCHAR AS METHOD, a.PRESENTED_TS, a.SIGNED_TS,
       MIN(a.PRESENTED_TS) OVER (PARTITION BY a.AGR_KIND, a.AGR_N) AS FIRST_TS,
       MAX(a.SIGNED_TS) OVER (PARTITION BY a.AGR_KIND, a.AGR_N) AS APPROVED_TS,
       COUNT(*) OVER (PARTITION BY a.AGR_KIND, a.AGR_N) AS N_SIGNATURES
FROM a;

-- -----------------------------------------------------------------------------
-- Port-in requests: each number ported in was asked for by its holder on a signed request,
-- which also ends the contract with the donor operator (operator practice, est.), dated as
-- the request in SID (loads/products.py: one to three days before the port, the same
-- expression) at a time of day drawn here.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_PORT_FORM AS
SELECT p.LINE_N, l.LINE_SEQ, p.CUST_N, p.PHONE_NUMBER, p.OTHER_OPERATOR, p.LINE_TYPE, p.PORT_DATE,
       DATEADD(minute, 600 + FLOOR(SYN_U(p.LINE_N, '99d_portmin') * 600),
               DATEADD(day, -1 - MOD(ABS(HASH(p.LINE_N, 'portreq')), 3), p.PORT_DATE)::TIMESTAMP_NTZ) AS SIGNED_TS
FROM W_PORT p JOIN W_LINE l ON l.LINE_N = p.LINE_N
WHERE p.DIRECTION = 'IN';

-- -----------------------------------------------------------------------------
-- The files of each security incident (02_world_99_security), dated as the step they record:
-- the notification to ANACOM (Regulamento 303/2019) or to the CNPD (Lei 41/2004, art. 3.º-A),
-- its follow-up and the final report; the notice to the people whose data was exposed, to
-- the public and to customers; for phishing, the capture of the message and the takedown
-- request; and the closing report. Sizes are (est.).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_SEC_DOCUMENT AS
WITH d AS (
  SELECT i.SEC_N, 1::NUMBER(2, 0) AS DOC_K, i.NOTIFY_TS AS DOC_TS, 'GERADO'::VARCHAR AS KIND, 'Formulário eletrónico'::VARCHAR AS DOC_TYPE,
         IFF(i.NOTIFIED_TO = 'ANACOM', 'Notificação do incidente à ANACOM', 'Notificação da violação de dados pessoais à CNPD')::VARCHAR AS NAME,
         180000::NUMBER(12, 0) AS SIZE_BYTES
  FROM W_SEC_INCIDENT i WHERE i.NOTIFY_TS IS NOT NULL
  UNION ALL SELECT i.SEC_N, 2, i.SECOND_NOTICE_TS, 'GERADO', 'Formulário eletrónico',
         IFF(i.NOTIFIED_TO = 'ANACOM', 'Notificação complementar à ANACOM', 'Notificação complementar à CNPD'), 150000
  FROM W_SEC_INCIDENT i WHERE i.SECOND_NOTICE_TS IS NOT NULL
  UNION ALL SELECT i.SEC_N, 3, i.FINAL_REPORT_TS, 'SIMPLES', 'Relatório', 'Relatório final do incidente', 900000
  FROM W_SEC_INCIDENT i WHERE i.FINAL_REPORT_TS IS NOT NULL
  UNION ALL SELECT i.SEC_N, 4, i.SUBJECTS_NOTIFIED_TS, 'GERADO', 'Comunicação', 'Comunicação aos titulares dos dados afetados', 120000
  FROM W_SEC_INCIDENT i WHERE i.SUBJECTS_NOTIFIED_TS IS NOT NULL
  UNION ALL SELECT i.SEC_N, 5, i.PUBLIC_NOTICE_TS, 'GERADO', 'Comunicação', 'Aviso público sobre o incidente', 90000
  FROM W_SEC_INCIDENT i WHERE i.PUBLIC_NOTICE_TS IS NOT NULL
  UNION ALL SELECT i.SEC_N, 6, i.CUSTOMER_NOTICE_TS, 'GERADO', 'Comunicação', 'Alerta aos clientes', 60000
  FROM W_SEC_INCIDENT i WHERE i.CUSTOMER_NOTICE_TS IS NOT NULL
  UNION ALL SELECT i.SEC_N, 7, i.DETECTED_TS, 'SIMPLES', 'Imagem', 'Captura da mensagem e do site fraudulentos', 450000
  FROM W_SEC_INCIDENT i WHERE i.CATEGORY = 'PHISHING'
  UNION ALL SELECT i.SEC_N, 8, i.TAKEDOWN_REQ_TS, 'GERADO', 'Pedido', 'Pedido de remoção do domínio fraudulento', 70000
  FROM W_SEC_INCIDENT i WHERE i.TAKEDOWN_REQ_TS IS NOT NULL
  UNION ALL SELECT i.SEC_N, 9, i.CLOSED_TS, 'SIMPLES', 'Relatório', 'Relatório de encerramento do incidente', 400000
  FROM W_SEC_INCIDENT i WHERE i.CLOSED_TS IS NOT NULL
)
SELECT d.*, i.CATEGORY, i.SUBTYPE,
       'INC-SEG-' || TO_VARCHAR(i.DETECTED_TS, 'YYYY') || '-' || LPAD(i.SEC_N::VARCHAR, 4, '0') AS INCIDENT_NUMBER
FROM d JOIN W_SEC_INCIDENT i ON i.SEC_N = d.SEC_N
WHERE d.DOC_TS <= DATEADD(day, 1, (SELECT END_DATE FROM W_PARAM))::TIMESTAMP_NTZ;

-- -----------------------------------------------------------------------------
-- Access profiles (SID PermissionSpecSet, ImplicitPermissionSpec): the actions each staff
-- role may take in the CRM and sales systems, as an operator's role-based access gives them
-- (est.). Two changes follow the data's incidents: after the four cases of a SnowTelco
-- employee looking up customers without cause (02_world_99_security: 'Perfis de acesso ao
-- CRM demasiado amplos', the last closed on 14 August 2026), free customer search ends on
-- 31 August 2026 and assistants see only the customer of the contact in hand, supervisors
-- search with a recorded reason (est.); after the SIM-swap frauds of March 2026
-- (02_world_80), a replacement SIM also needs a code sent to the holder, from 1 April 2026
-- (est.). The goodwill credits agents propose and supervisors approve up to EUR 30 are
-- the care layer's (02_world_99).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_ACCESS_RIGHT AS
SELECT column1::NUMBER(4, 0) AS RIGHT_K, column2::VARCHAR AS CODE, column3::VARCHAR AS NAME, column4::VARCHAR AS ENTITY_TYPE,
       column5::DATE AS VALID_FROM, column6::DATE AS VALID_TO
FROM VALUES
  (1, 'CLI-PESQUISA', 'Pesquisar e consultar qualquer cliente', 'Cliente', '2019-03-24', '2026-08-31'),
  (2, 'CLI-CONTACTO', 'Consultar o cliente do contacto em curso', 'Cliente', '2026-09-01', NULL),
  (3, 'CLI-PESQUISA-MOTIVO', 'Pesquisar clientes com motivo registado e auditado', 'Cliente', '2026-09-01', NULL),
  (4, 'CONTA-CONSULTA', 'Consultar contas de faturação, faturas e pagamentos', 'Conta de faturação', '2019-03-24', NULL),
  (5, 'CONTACTO-REGISTO', 'Registar contactos e pedidos do cliente', 'Interação', '2019-03-24', NULL),
  (6, 'AVARIA-GERIR', 'Abrir e atualizar pedidos de avaria', 'Pedido de avaria', '2019-03-24', NULL),
  (7, 'ENCOMENDA-CRIAR', 'Criar encomendas: adesões, alterações, adicionais e cessações', 'Encomenda', '2019-03-24', NULL),
  (8, 'CREDITO-PROPOR', 'Propor créditos de boa vontade', 'Fatura', '2019-03-24', NULL),
  (9, 'CREDITO-APROVAR', 'Aprovar créditos de boa vontade até 30 EUR', 'Fatura', '2019-03-24', NULL),
  (10, 'SIM-2VIA', 'Emitir segunda via de cartão SIM com o documento de identificação do titular', 'Cartão SIM', '2019-03-24', '2026-03-31'),
  (11, 'SIM-2VIA-CODIGO', 'Emitir segunda via de cartão SIM com o documento de identificação e um código enviado ao titular', 'Cartão SIM', '2026-04-01', NULL),
  (12, 'VENDA-REGISTO', 'Registar vendas e validar a identidade do novo cliente', 'Encomenda', '2019-03-24', NULL),
  (13, 'CARTEIRA-GERIR', 'Gerir as oportunidades e propostas da sua carteira', 'Oportunidade', '2019-03-24', NULL),
  (14, 'OT-EXECUTAR', 'Consultar e fechar as ordens de trabalho atribuídas', 'Ordem de trabalho', '2019-03-24', NULL),
  (15, 'CLI-VISITA', 'Consultar o nome, a morada e o contacto do cliente da visita', 'Cliente', '2019-03-24', NULL),
  (16, 'CAMPANHA-GERIR', 'Criar e aprovar campanhas, planos e orçamentos de marketing', 'Campanha', '2019-03-24', NULL),
  (17, 'LISTA-GERIR', 'Criar listas de alvos e grupos de controlo e extrair os resultados', 'Lista de alvos', '2019-03-24', NULL),
  (18, 'EMP-FATURAS', 'Consultar faturas e consumos da empresa na área de cliente empresarial', 'Conta de faturação', '2019-03-24', NULL),
  (19, 'EMP-PEDIDOS', 'Pedir serviços, alterações e cessações em nome da empresa', 'Encomenda', '2019-03-24', NULL),
  (20, 'EMP-SIM', 'Pedir segunda via dos cartões SIM das linhas da empresa', 'Cartão SIM', '2019-03-24', NULL);

CREATE OR REPLACE TABLE W_ACCESS_PROFILE AS
SELECT column1::NUMBER(4, 0) AS PROFILE_K, column2::VARCHAR AS CODE, column3::VARCHAR AS NAME, column4::VARCHAR AS DESCRIPTION
FROM VALUES
  (1, 'PERFIL-ASSISTENTE', 'Perfil CRM - assistente de apoio ao cliente', 'Atendimento: consulta do cliente, contactos, avarias, encomendas e propostas de crédito'),
  (2, 'PERFIL-SUPERVISOR', 'Perfil CRM - supervisor de contact center', 'O do assistente, com aprovação de créditos de boa vontade'),
  (3, 'PERFIL-VENDEDOR', 'Perfil de vendas - vendedor de agente ou de venda porta a porta', 'Registo de vendas e encomendas, segunda via de cartão SIM'),
  (4, 'PERFIL-GESTOR-CONTA', 'Perfil de vendas - gestor de conta empresarial', 'Carteira de clientes empresariais, propostas, contas e encomendas'),
  (5, 'PERFIL-TECNICO', 'Perfil de terreno - técnico', 'Ordens de trabalho atribuídas e dados do cliente da visita'),
  (6, 'PERFIL-GESTOR-MKT', 'Perfil de marketing - gestor de marketing', 'Campanhas, planos e orçamentos; listas e resultados'),
  (7, 'PERFIL-DESIGNER-MKT', 'Perfil de marketing - designer de campanhas', 'Listas de alvos, grupos de controlo e resultados'),
  (8, 'PERFIL-INTERLOCUTOR', 'Perfil de interlocutor empresarial', 'O que a empresa pode delegar no seu interlocutor na área de cliente empresarial');

CREATE OR REPLACE TABLE W_ACCESS_PROFILE_RIGHT AS
SELECT column1::NUMBER(4, 0) AS PROFILE_K, column2::NUMBER(4, 0) AS RIGHT_K
FROM VALUES
  (1, 1), (1, 2), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8),
  (2, 1), (2, 3), (2, 4), (2, 5), (2, 6), (2, 7), (2, 8), (2, 9),
  (3, 12), (3, 7), (3, 10), (3, 11),
  (4, 13), (4, 1), (4, 3), (4, 4), (4, 7),
  (5, 14), (5, 15),
  (6, 16), (6, 17),
  (7, 17),
  (8, 18), (8, 19), (8, 20);

-- Delegations (SID ExplicitPermission): each business customer authorises its interlocutor
-- (its contact person, loads/parties.py) to act on its accounts when it joins: to see the
-- bills, to ask for services and to ask for replacement SIMs. The bills stay visible 90 days
-- after the customer leaves, while its last bills arrive (as the invoice address does);
-- the rest end when it leaves.
CREATE OR REPLACE TABLE W_DELEGATION AS
SELECT c.CUST_N, d.DELEG_K, d.RIGHT_K, c.ACQ_DATE AS VALID_FROM,
       IFF(cl.CHURN_DATE <= (SELECT END_DATE FROM W_PARAM), IFF(d.DELEG_K = 1, DATEADD(day, 90, cl.CHURN_DATE), cl.CHURN_DATE), NULL) AS VALID_TO
FROM W_CUSTOMER c
JOIN W_CUST_LIFE cl ON cl.CUST_N = c.CUST_N
CROSS JOIN (SELECT column1::NUMBER(2, 0) AS DELEG_K, column2::NUMBER(4, 0) AS RIGHT_K FROM VALUES (1, 18), (2, 19), (3, 20)) d
WHERE c.IS_ORGANIZATION;

-- -----------------------------------------------------------------------------
-- Check: every campaign has a plan, a budget, a manager and a designer in post while its plan
-- ran; budgets add up; the telemarketing billed to campaigns stays within what the outsourcer
-- invoiced for agent hours each year; every signature falls between the contract's
-- presentation and its start (a deal's on its close date), only the renewals 02_world_30 starts
-- are signed, a renewal deal won (02_world_92) renews its term and one lost renews none, and
-- every signed contract has its customer's signature; delegations stay within the
-- customer's life; documents are dated inside their incident and the data.
-- -----------------------------------------------------------------------------
SELECT CASE WHEN
         (SELECT COUNT(*) FROM W_CAMPAIGN c LEFT JOIN W_MKT_BUDGET b ON b.CAMPAIGN_N = c.CAMPAIGN_N
          WHERE c.START_DATE <= (SELECT END_DATE FROM W_PARAM) AND b.BUDGET_N IS NULL) > 0
      OR (SELECT COUNT(*) FROM W_MKT_PLAN p JOIN W_MKT_CAMPAIGN_STAFF s ON s.CAMPAIGN_N = p.CAMPAIGN_N
          JOIN W_MKT_STAFF m ON m.STAFF_K IN (s.MANAGER_K, s.DESIGNER_K)
          WHERE p.LEVEL = 'CAMPANHA' AND (m.START_DATE > p.VALID_FROM OR COALESCE(m.END_DATE, '9999-12-31') < p.VALID_TO)) > 0
      OR (SELECT COUNT(*) FROM W_MKT_BUDGET b JOIN (SELECT PARENT_BUDGET_N, SUM(ALLOCATED_EUR) AS A, SUM(ACHIEVED_EUR) AS H
                                                     FROM W_MKT_BUDGET WHERE PARENT_BUDGET_N IS NOT NULL GROUP BY 1) x ON x.PARENT_BUDGET_N = b.BUDGET_N
          WHERE x.A <> b.ALLOCATED_EUR OR x.H <> b.ACHIEVED_EUR) > 0
      OR (SELECT COUNT(*) FROM W_MKT_PLAN p LEFT JOIN W_MKT_PLAN q ON q.PLAN_N = p.PARENT_PLAN_N
          WHERE p.PARENT_PLAN_N IS NOT NULL AND (q.PLAN_N IS NULL OR p.VALID_FROM < q.VALID_FROM OR p.VALID_TO > q.VALID_TO)) > 0
      OR (SELECT COUNT(*) FROM (SELECT YEAR(c.START_DATE) AS Y, SUM(l.ACHIEVED_EUR) AS TM_EUR FROM W_MKT_BUDGET_LINE l
                                 JOIN W_CAMPAIGN c ON c.CAMPAIGN_N = l.CAMPAIGN_N WHERE l.LINE_K = 3 GROUP BY 1) t
          JOIN (SELECT YEAR(MONTH_START) AS Y, SUM((AMOUNT_NET)::NUMBER(18, 2)) AS BPO_EUR FROM W_CARE_BPO_INVOICE WHERE ROLE = 'AGENTE' GROUP BY 1) b
            ON b.Y = t.Y WHERE t.TM_EUR > b.BPO_EUR) > 0
       OR (SELECT COUNT(*) FROM W_CONTRACT_SIGNATURE
           WHERE SIGNED_TS < PRESENTED_TS OR PRESENTED_TS < FIRST_TS OR SIGNED_TS > APPROVED_TS
              OR (AGR_KIND <> 'EMPRESARIAL' AND SIGNED_TS::DATE >= CONTRACT_START
                  AND NOT (CHANNEL_SOURCE IN ('ENCOMENDA', 'PROPOSTA') AND PRESENTED_TS::DATE = CONTRACT_START))
              OR (AGR_KIND = 'EMPRESARIAL' AND SIGNED_TS::DATE <> CONTRACT_START)
              OR METHOD IS NULL OR SIGNED_TS IS NULL) > 0
      OR (SELECT COUNT(*) FROM W_CONTRACT_SIGNATURE s JOIN W_CONTRACT_TERM t ON s.AGR_KIND = 'RENOVACAO'
            AND s.AGR_N = 5000000000000 + t.CONTRACT_SUB_N * 100 + t.TERM_K WHERE t.TERM_KIND NOT IN ('REFIDELIZACAO', 'RENOVACAO_CONTRATUAL')) > 0
      -- a renewal deal won renews its term, signed the day the deal closed; one lost renews none; every business
      -- renewal in the data has its won deal
      OR (SELECT COUNT(*) FROM W_OPPORTUNITY o
          LEFT JOIN W_CONTRACT_TERM t ON t.CUST_N = o.CUST_N AND t.TERM_START = o.ANCHOR AND t.TERM_K >= 1 AND t.TERM_KIND = 'RENOVACAO_CONTRATUAL'
          LEFT JOIN W_CONTRACT_SIGNATURE s ON s.AGR_KIND = 'RENOVACAO' AND s.AGR_N = 5000000000000 + t.CONTRACT_SUB_N * 100 + t.TERM_K
          WHERE o.KIND = 'RENOVACAO'
            AND ((o.OUTCOME = 'GANHA') <> (t.CUST_N IS NOT NULL) OR (o.OUTCOME = 'GANHA' AND COALESCE(s.SIGNED_TS::DATE <> o.CLOSE_DATE, TRUE)))) > 0
      OR (SELECT COUNT(*) FROM W_CONTRACT_TERM t CROSS JOIN W_PARAM p
          LEFT JOIN W_OPPORTUNITY o ON o.KIND = 'RENOVACAO' AND o.OUTCOME = 'GANHA' AND o.CUST_N = t.CUST_N AND o.ANCHOR = t.TERM_START
          WHERE t.TERM_KIND = 'RENOVACAO_CONTRATUAL' AND t.STATUS IN ('CONCLUIDO', 'CESSADO', 'EM_CURSO')
            AND t.TERM_START BETWEEN p.START_DATE AND p.END_DATE AND o.OPP_N IS NULL) > 0
      OR (SELECT COUNT(*) - COUNT_IF(N_SIGNATURES = 1 + IFF(AGR_KIND = 'EMPRESARIAL', 1, 0)) FROM W_CONTRACT_SIGNATURE WHERE SIGNER_K = 1) > 0
      OR (SELECT COUNT(*) FROM (SELECT AGR_KIND, AGR_N, SIGNER_K FROM W_CONTRACT_SIGNATURE GROUP BY 1, 2, 3 HAVING COUNT(*) > 1)) > 0
      OR (SELECT COUNT(*) FROM W_DELEGATION d JOIN W_CUST_LIFE cl ON cl.CUST_N = d.CUST_N
          WHERE d.VALID_TO < d.VALID_FROM OR (d.DELEG_K > 1 AND d.VALID_TO <> cl.CHURN_DATE)) > 0
      OR (SELECT COUNT(*) FROM W_SEC_DOCUMENT d JOIN W_SEC_INCIDENT i ON i.SEC_N = d.SEC_N WHERE d.DOC_TS < i.STARTED_TS) > 0
      OR (SELECT COUNT(*) FROM W_PORT_FORM WHERE SIGNED_TS::DATE >= PORT_DATE) > 0
    THEN 'CHECK FAILED (marketing and signatures): a campaign without a budget or its staff, budgets that do not add up, a plan outside its parent, '
         || 'telemarketing above the outsourcer''s invoices, a signature out of its contract''s dates, a renewal signed that no contract started, '
         || 'a renewal deal and its term apart, a contract without its signatures, a delegation outside the customer''s life, '
         || 'or a document out of its incident or port'
    ELSE 'marketing and signatures OK: ' || (SELECT COUNT(*) FROM W_MKT_PLAN) || ' marketing plans, ' || (SELECT COUNT(*) FROM W_MKT_BUDGET)
         || ' budgets (EUR ' || (SELECT TO_VARCHAR(SUM(ACHIEVED_EUR), '999,999,990') FROM W_MKT_BUDGET WHERE PARENT_BUDGET_N IS NULL) || ' spent), '
         || (SELECT COUNT(*) FROM W_MKT_STAFF) || ' marketing staff; ' || COUNT(*) || ' signatures on ' || COUNT_IF(SIGNER_K = 1) || ' contracts ('
         || COUNT_IF(IS_PAPER) || ' on paper; ' || COUNT_IF(AGR_KIND = 'RENOVACAO' AND CHANNEL_SOURCE = 'PROPOSTA')
         || ' business renewals, signed with their renewal deals); ' || (SELECT COUNT(*) FROM W_DELEGATION) || ' delegations; '
         || (SELECT COUNT(*) FROM W_PORT_FORM) || ' port-in requests and ' || (SELECT COUNT(*) FROM W_SEC_DOCUMENT) || ' incident documents'
  END
FROM W_CONTRACT_SIGNATURE;
