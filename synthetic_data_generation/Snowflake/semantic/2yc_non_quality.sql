-- =============================================================================
-- Semantic layer: cost of non-quality (SV_FINANCE)
-- What it costs SnowTelco when service fails the customer, month by month, each item from the table that
-- holds it, with what it is in the accounts so none is counted twice:
--   Receita devolvida   credits that come off revenue on the bills: outage credits (Lei 16/2022, art.
--                       129.º), SLA credits and goodwill. They are already inside retail revenue, so a cost
--                       page must not subtract them again.
--   Custo               money spent: the care time on contacts about faults, outages, coverage, equipment
--                       and contested bills, at the cost the contact centre's model gives each reason
--                       (FCT_CARE_AUTOMATION, as Insights' AI in care page shows it).
--   Passivo             money owed back: bills found wrong by the checks before the bill run and never
--                       credited back (2sa_bills_right.sql), a refund the customer is owed.
--   Volume              what SID counts but does not price: the technician hours on site of first visits
--                       that failed, and the written complaints.
-- Billing-error corrections credited on the bills (RS-ACERTO) give back an overcharge: they are shown, as
-- revenue given back, but are not a loss.
--   FCT_NON_QUALITY_MONTH  one row per month and item: the amount, its kind, and the volume behind it.
-- =============================================================================

CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_NON_QUALITY_MONTH (
    MONTH_START         DATE         NOT NULL COMMENT 'Month (of the bill, the contacts, the visits or the bills found wrong)',
    ITEM_ORDER          NUMBER(2,0)  NOT NULL COMMENT 'Order of the items',
    ITEM_CODE           VARCHAR      NOT NULL COMMENT 'CREDITO_AVARIA, CREDITO_SLA, BONIFICACAO, ACERTO_FATURACAO, CONTACTOS_AVARIA, CONTACTOS_INTEMPERIE, CONTACTOS_COBERTURA, CONTACTOS_EQUIPAMENTO, CONTACTOS_CONTESTACAO, VISITAS_FALHADAS, FATURAS_POR_CREDITAR or RECLAMACOES',
    ITEM                VARCHAR      NOT NULL COMMENT 'The item in words, e.g. Créditos por indisponibilidade, Contactos sobre avarias',
    ITEM_KIND           VARCHAR      NOT NULL COMMENT 'Receita devolvida, Custo, Passivo or Volume (no amount in SID)',
    IS_LOSS             BOOLEAN      NOT NULL COMMENT 'Counts in the cost of non-quality: FALSE for billing-error corrections, which give back an overcharge, and for volumes',
    AMOUNT_EUR          NUMBER(14,2) COMMENT 'EUR, before VAT; NULL for a volume',
    VOLUME              NUMBER(14,2) COMMENT 'What is behind it: credits, contacts, technician hours, bills or complaints',
    VOLUME_UNIT         VARCHAR      NOT NULL COMMENT 'créditos, contactos, horas de técnico, faturas or reclamações',
    SOURCE_TABLE        VARCHAR      NOT NULL COMMENT 'The table it comes from',
    CONSTRAINT PK_FCT_NON_QUALITY_MONTH PRIMARY KEY (MONTH_START, ITEM_CODE) RELY
) COMMENT = 'Cost of non-quality: by month, each cost of service failing the customer, with what it is in the accounts'
AS
WITH cal AS (
    SELECT MONTH_START FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), credits AS (
    SELECT DATE_TRUNC(month, BILL_DATE) AS MONTH_START, CREDIT_KIND, SUM(AMOUNT_EUR) AS EUR, COUNT(*) AS N
    FROM SID_ANALYTICS.SEMANTIC.FCT_SERVICE_CREDIT WHERE BILL_DATE IS NOT NULL GROUP BY 1, 2
), lines AS (
    SELECT BILL_MONTH AS MONTH_START, LINE_TYPE_CODE, -SUM(AMOUNT_EUR) AS EUR, COUNT(*) AS N
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE
    WHERE NOT IS_VAT AND LINE_TYPE_CODE IN ('RS-BONIF', 'RS-ACERTO')
    GROUP BY 1, 2
), contacts AS (
    SELECT a.MONTH_START,
           CASE WHEN a.REASON = 'Avaria técnica' THEN 'CONTACTOS_AVARIA'
                WHEN a.REASON IN ('Falha de serviço (intempérie)', 'Falha de serviço (incêndio)', 'Reclamação: serviço ainda não reposto') THEN 'CONTACTOS_INTEMPERIE'
                WHEN a.REASON = 'Cobertura de rede' THEN 'CONTACTOS_COBERTURA'
                WHEN a.REASON = 'Equipamento' THEN 'CONTACTOS_EQUIPAMENTO'
                WHEN a.REASON = 'Contestação de fatura' THEN 'CONTACTOS_CONTESTACAO' END AS ITEM_CODE,
           SUM(a.AGENT_CONTACTS) AS N, SUM(a.COST_EUR) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_AUTOMATION a
    GROUP BY 1, 2
), visits AS (
    SELECT VISIT_MONTH AS MONTH_START, SUM(HOURS_ON_SITE) AS HOURS, COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.FCT_FAILED_FIRST_VISIT GROUP BY 1
), owed AS (
    SELECT ISSUE_MONTH AS MONTH_START, SUM(NEVER_CREDITED_EUR) AS EUR, COUNT_IF(NEVER_CREDITED_EUR > 0) AS N
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_CHECK_FINDING WHERE ISSUE_MONTH IS NOT NULL GROUP BY 1
), complaints AS (
    SELECT FILED_MONTH AS MONTH_START, COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT WHERE FILED_MONTH IS NOT NULL GROUP BY 1
), items AS (
    SELECT c.MONTH_START, 1 AS O, 'CREDITO_AVARIA' AS CODE, 'Créditos por indisponibilidade' AS NAME, 'Receita devolvida' AS KIND, TRUE AS LOSS,
           COALESCE(x.EUR, 0) AS EUR, COALESCE(x.N, 0) AS VOL, 'créditos' AS UNIT, 'FCT_SERVICE_CREDIT' AS SRC
    FROM cal c LEFT JOIN credits x ON x.MONTH_START = c.MONTH_START AND x.CREDIT_KIND = 'Indisponibilidade'
    UNION ALL
    SELECT c.MONTH_START, 2, 'CREDITO_SLA', 'Créditos SLA', 'Receita devolvida', TRUE, COALESCE(x.EUR, 0), COALESCE(x.N, 0), 'créditos', 'FCT_SERVICE_CREDIT'
    FROM cal c LEFT JOIN credits x ON x.MONTH_START = c.MONTH_START AND x.CREDIT_KIND = 'SLA'
    UNION ALL
    SELECT c.MONTH_START, 3, 'BONIFICACAO', 'Bonificações comerciais', 'Receita devolvida', TRUE, COALESCE(x.EUR, 0), COALESCE(x.N, 0), 'créditos', 'FCT_BILL_LINE'
    FROM cal c LEFT JOIN lines x ON x.MONTH_START = c.MONTH_START AND x.LINE_TYPE_CODE = 'RS-BONIF'
    UNION ALL
    SELECT c.MONTH_START, 4, 'ACERTO_FATURACAO', 'Acertos de erros de faturação', 'Receita devolvida', FALSE, COALESCE(x.EUR, 0), COALESCE(x.N, 0), 'créditos', 'FCT_BILL_LINE'
    FROM cal c LEFT JOIN lines x ON x.MONTH_START = c.MONTH_START AND x.LINE_TYPE_CODE = 'RS-ACERTO'
    UNION ALL
    SELECT c.MONTH_START, 4 + DECODE(k.CODE, 'CONTACTOS_AVARIA', 1, 'CONTACTOS_INTEMPERIE', 2, 'CONTACTOS_COBERTURA', 3, 'CONTACTOS_EQUIPAMENTO', 4, 5), k.CODE,
           DECODE(k.CODE, 'CONTACTOS_AVARIA', 'Contactos sobre avarias', 'CONTACTOS_INTEMPERIE', 'Contactos sobre serviço por repor (tempestades, incêndios)',
                  'CONTACTOS_COBERTURA', 'Contactos sobre cobertura de rede', 'CONTACTOS_EQUIPAMENTO', 'Contactos sobre equipamento', 'Contactos sobre faturas contestadas'),
           'Custo', TRUE, COALESCE(x.EUR, 0), COALESCE(x.N, 0), 'contactos', 'FCT_CARE_AUTOMATION'
    FROM cal c
    CROSS JOIN (SELECT column1 AS CODE FROM VALUES ('CONTACTOS_AVARIA'), ('CONTACTOS_INTEMPERIE'), ('CONTACTOS_COBERTURA'), ('CONTACTOS_EQUIPAMENTO'), ('CONTACTOS_CONTESTACAO')) k
    LEFT JOIN contacts x ON x.MONTH_START = c.MONTH_START AND x.ITEM_CODE = k.CODE
    UNION ALL
    SELECT c.MONTH_START, 10, 'VISITAS_FALHADAS', 'Primeiras visitas falhadas', 'Volume', FALSE, NULL, COALESCE(x.HOURS, 0), 'horas de técnico', 'FCT_FAILED_FIRST_VISIT'
    FROM cal c LEFT JOIN visits x ON x.MONTH_START = c.MONTH_START
    UNION ALL
    SELECT c.MONTH_START, 11, 'FATURAS_POR_CREDITAR', 'Faturas erradas por creditar', 'Passivo', TRUE, COALESCE(x.EUR, 0), COALESCE(x.N, 0), 'faturas', 'FCT_BILL_CHECK_FINDING'
    FROM cal c LEFT JOIN owed x ON x.MONTH_START = c.MONTH_START
    UNION ALL
    SELECT c.MONTH_START, 12, 'RECLAMACOES', 'Reclamações escritas', 'Volume', FALSE, NULL, COALESCE(x.N, 0), 'reclamações', 'FCT_COMPLAINT'
    FROM cal c LEFT JOIN complaints x ON x.MONTH_START = c.MONTH_START
)
SELECT MONTH_START, O, CODE, NAME, KIND, LOSS, ROUND(EUR, 2), VOL, UNIT, SRC FROM items;
