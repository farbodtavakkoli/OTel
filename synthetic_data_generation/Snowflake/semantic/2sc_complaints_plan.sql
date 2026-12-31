-- =============================================================================
-- Semantic layer: complaints back to plan (SV_SERVICE_QUALITY)
-- Written complaints (the complaints book and ANACOM) against the annual plan's target, what each
-- comes from, what turns events into complaints, and the levers that bring them back to plan.
--   FCT_COMPLAINT_SOURCE   each written complaint with what it came from, from its cause and, for a
--                          contested bill, the contestation it refers to (FCT_DISPUTE): a billing
--                          error, a correct charge contested, a repeat or long fault, a storm, the
--                          blackout, a failed visit, a slow installation, a door-to-door sale, the
--                          price letter, leaving, a port or care.
--   FCT_COMPLAINT_TRIGGER  how often each kind of event became a written complaint, over the whole
--                          data: an installation more than 10 days after the order, a fault open
--                          over 72 hours, a second fault within 30 days, a rejected contestation of a
--                          correct charge answered on time without goodwill, a visit that failed for
--                          our reasons (not the customer's absence), a door-to-door sale. Events of the
--                          last 60 days are left out, as their complaints may still come.
--   FCT_COMPLAINT_LEVER    by the month the contestation behind them was opened, the complaints each
--                          lever would have avoided. The levers do not overlap, so they add up:
--                            FATURA_CERTA       the checks before the bill run (2sa): every complaint
--                                               from a contestation of a real billing error;
--                            RESPOSTA_NO_PRAZO  every contestation of a correct charge answered within
--                                               15 working days;
--                            BONIFICACAO_<kind> a goodwill credit on every on-time rejection of that
--                                               kind of correct charge, at its cost.
--                          The last two are the goodwill policy's (2sb, FCT_GOODWILL_POLICY): the
--                          contestations they apply to times the drop the experiment measured, so the
--                          goodwill page and this plan give the same numbers.
--   FCT_COMPLAINT_PLAN     by month: complaints filed, the plan's target and the gap.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_COMPLAINT_SOURCE: one row per written complaint, with what it came from.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT_SOURCE (
    COMPLAINT_ID          NUMBER(38,0) NOT NULL COMMENT 'Written complaint (FCT_COMPLAINT)',
    CUSTOMER_ID           NUMBER(38,0) COMMENT 'Customer who complained',
    FILED_DATE            DATE         NOT NULL COMMENT 'Day it was filed',
    FILED_MONTH           DATE         COMMENT 'Month it was filed; NULL before the reporting calendar starts',
    SOURCE_CODE           VARCHAR      NOT NULL COMMENT 'ERRO_FATURACAO, COBRANCA_CORRETA, AVARIA_REPETIDA, AVARIA_LONGA, TEMPESTADE, APAGAO, VISITA_FALHADA, INSTALACAO_LENTA, PORTA_A_PORTA, CARTA_PRECOS, CESSACAO, PORTABILIDADE or ATENDIMENTO',
    SOURCE                VARCHAR      NOT NULL COMMENT 'The same in words, e.g. Erro de faturação, Contestação de cobrança correta, Avaria repetida em 30 dias',
    DISPUTE_ID            NUMBER(38,0) COMMENT 'The contestation it refers to (FCT_DISPUTE), for a contested bill',
    DISPUTE_KIND_CODE     VARCHAR      COMMENT 'What that contestation was about',
    IS_FROM_BILLING_ERROR BOOLEAN      NOT NULL COMMENT 'TRUE when it comes from a contestation of a real billing error, which a check before the bill run would have caught',
    CONSTRAINT PK_FCT_COMPLAINT_SOURCE PRIMARY KEY (COMPLAINT_ID) RELY
) COMMENT = 'Complaints back to plan: each written complaint with what it came from'
AS
SELECT c.COMPLAINT_ID, c.CUSTOMER_ID, c.FILED_DATE, c.FILED_MONTH,
       CASE WHEN d.DISPUTE_ID IS NOT NULL AND d.IS_BILLING_ERROR_KIND THEN 'ERRO_FATURACAO'
            WHEN d.DISPUTE_ID IS NOT NULL THEN 'COBRANCA_CORRETA'
            WHEN c.CAUSE = 'avaria repetida em menos de 30 dias' THEN 'AVARIA_REPETIDA'
            WHEN c.CAUSE = 'avaria por resolver há mais de três dias' THEN 'AVARIA_LONGA'
            WHEN c.CAUSE = 'serviço fixo ainda não reposto depois da tempestade' THEN 'TEMPESTADE'
            WHEN c.CAUSE LIKE 'falha do serviço no apagão%' THEN 'APAGAO'
            WHEN c.CAUSE = 'visita técnica que não se realizou' THEN 'VISITA_FALHADA'
            WHEN c.CAUSE = 'atraso na instalação do serviço' THEN 'INSTALACAO_LENTA'
            WHEN c.CAUSE = 'condições contratadas numa venda porta a porta' THEN 'PORTA_A_PORTA'
            WHEN c.CAUSE = 'atualização de preços' THEN 'CARTA_PRECOS'
            WHEN c.CAUSE = 'processo de cessação do contrato' THEN 'CESSACAO'
            WHEN c.CAUSE = 'portabilidade do número' THEN 'PORTABILIDADE'
            ELSE 'ATENDIMENTO' END,
       CASE WHEN d.DISPUTE_ID IS NOT NULL AND d.IS_BILLING_ERROR_KIND THEN 'Erro de faturação'
            WHEN d.DISPUTE_ID IS NOT NULL THEN 'Contestação de cobrança correta'
            WHEN c.CAUSE = 'avaria repetida em menos de 30 dias' THEN 'Avaria repetida em 30 dias'
            WHEN c.CAUSE = 'avaria por resolver há mais de três dias' THEN 'Avaria por resolver há mais de 3 dias'
            WHEN c.CAUSE = 'serviço fixo ainda não reposto depois da tempestade' THEN 'Serviço por repor depois de uma tempestade'
            WHEN c.CAUSE LIKE 'falha do serviço no apagão%' THEN 'Apagão de 28 de abril de 2025'
            WHEN c.CAUSE = 'visita técnica que não se realizou' THEN 'Visita técnica falhada'
            WHEN c.CAUSE = 'atraso na instalação do serviço' THEN 'Instalação a mais de 10 dias'
            WHEN c.CAUSE = 'condições contratadas numa venda porta a porta' THEN 'Venda porta a porta'
            WHEN c.CAUSE = 'atualização de preços' THEN 'Carta de atualização de preços'
            WHEN c.CAUSE = 'processo de cessação do contrato' THEN 'Cessação do contrato'
            WHEN c.CAUSE = 'portabilidade do número' THEN 'Portabilidade'
            ELSE 'Atendimento' END,
       d.DISPUTE_ID, d.KIND_CODE, COALESCE(d.IS_BILLING_ERROR_KIND, FALSE)
FROM SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT c
LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_DISPUTE d ON d.COMPLAINT_ID = c.COMPLAINT_ID;

-- -----------------------------------------------------------------------------
-- FCT_COMPLAINT_TRIGGER: how often each kind of event became a written complaint.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT_TRIGGER (
    TRIGGER_CODE   VARCHAR     NOT NULL COMMENT 'INSTALACAO_LENTA, AVARIA_LONGA, AVARIA_REPETIDA, CONTESTACAO_REJEITADA, VISITA_FALHADA or PORTA_A_PORTA',
    TRIGGER_EVENT  VARCHAR     NOT NULL COMMENT 'The event in words, e.g. Instalação a mais de 10 dias da encomenda',
    EVENTS         NUMBER(9,0) NOT NULL COMMENT 'Events over the data, up to 60 days before its end',
    COMPLAINTS     NUMBER(9,0) NOT NULL COMMENT 'Of them, followed by a written complaint about them',
    CONVERSION     NUMBER(7,5) NOT NULL COMMENT 'Share that became a written complaint',
    CONSTRAINT PK_FCT_COMPLAINT_TRIGGER PRIMARY KEY (TRIGGER_CODE) RELY
) COMMENT = 'Complaints back to plan: how often each kind of event became a written complaint'
AS
WITH cal AS (
    SELECT DATEADD(day, -60, MAX(SNAPSHOT_DATE)) AS LAST_EVENT FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), cs AS (
    SELECT c.COMPLAINT_ID, c.CUSTOMER_ID, c.FILED_DATE, c.CAUSE, r.RELATED_BUSINESS_INTERACTION_ID AS REF_ID
    FROM SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT c
    LEFT JOIN SID_CORE.COMMON.BUSINESS_INTERACTION_REFERENCES r ON r.BUSINESS_INTERACTION_ID = c.COMPLAINT_ID
), faults AS (
    SELECT t.*, LAG(t.OPENED_TS) OVER (PARTITION BY t.CUSTOMER_ID ORDER BY t.OPENED_TS, t.TICKET_ID) AS PREV_TS
    FROM SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET t
    WHERE t.REASON IN ('Avaria técnica', 'Cobertura de rede', 'Equipamento')
), ev AS (
    SELECT 'INSTALACAO_LENTA' AS CODE, o.ORDER_ID AS EVENT_ID, BOOLOR_AGG(cs.COMPLAINT_ID IS NOT NULL) AS HAS_COMPLAINT
    FROM SID_ANALYTICS.SEMANTIC.FCT_ORDER o CROSS JOIN cal
    LEFT JOIN cs ON cs.CUSTOMER_ID = o.CUSTOMER_ID AND cs.CAUSE = 'atraso na instalação do serviço'
               AND cs.FILED_DATE BETWEEN o.ORDER_DATE AND DATEADD(day, 30, o.ORDER_DATE)
    WHERE o.ORDER_TYPE = 'Adesão' AND o.NEEDS_INSTALLATION AND o.LEAD_DAYS > 10 AND o.ORDER_DATE <= cal.LAST_EVENT
    GROUP BY 1, 2
    UNION ALL
    SELECT 'AVARIA_LONGA', f.TICKET_ID, BOOLOR_AGG(cs.COMPLAINT_ID IS NOT NULL)
    FROM faults f CROSS JOIN cal
    LEFT JOIN cs ON cs.REF_ID = f.TICKET_ID AND cs.CAUSE = 'avaria por resolver há mais de três dias'
    WHERE f.EVENT IS NULL AND f.OPENED_DATE <= cal.LAST_EVENT
      AND COALESCE(f.HOURS_TO_RESTORE, DATEDIFF(hour, f.OPENED_TS, cal.LAST_EVENT)) > 72
    GROUP BY 1, 2
    UNION ALL
    SELECT 'AVARIA_REPETIDA', f.TICKET_ID, BOOLOR_AGG(cs.COMPLAINT_ID IS NOT NULL)
    FROM faults f CROSS JOIN cal
    LEFT JOIN cs ON cs.REF_ID = f.TICKET_ID AND cs.CAUSE = 'avaria repetida em menos de 30 dias'
    WHERE DATEDIFF(day, f.PREV_TS, f.OPENED_TS) <= 30 AND f.OPENED_DATE <= cal.LAST_EVENT
    GROUP BY 1, 2
    UNION ALL
    SELECT 'CONTESTACAO_REJEITADA', d.DISPUTE_ID, d.IS_ESCALATED
    FROM SID_ANALYTICS.SEMANTIC.FCT_DISPUTE d CROSS JOIN cal
    WHERE NOT d.IS_BILLING_ERROR_KIND AND d.OUTCOME = 'Improcedente' AND d.IS_DECIDED_ON_TIME AND NOT d.HAS_GOODWILL
      AND COALESCE(d.CHANNEL, '') <> 'Livro de Reclamações' AND d.DECIDED_TS::DATE <= cal.LAST_EVENT
    UNION ALL
    SELECT 'VISITA_FALHADA', v.VISIT_ID, BOOLOR_AGG(cs.COMPLAINT_ID IS NOT NULL)
    FROM SID_ANALYTICS.SEMANTIC.FCT_VISIT v CROSS JOIN cal
    LEFT JOIN cs ON cs.REF_ID = v.WORK_ORDER_ID AND cs.CAUSE = 'visita técnica que não se realizou'
    WHERE v.OUTCOME = 'Sem sucesso' AND v.FAILURE_REASON <> 'Cliente ausente' AND v.SLOT_DATE <= cal.LAST_EVENT
    GROUP BY 1, 2
    UNION ALL
    SELECT 'PORTA_A_PORTA', o.ORDER_ID, BOOLOR_AGG(cs.COMPLAINT_ID IS NOT NULL)
    FROM SID_ANALYTICS.SEMANTIC.FCT_ORDER o CROSS JOIN cal
    LEFT JOIN cs ON cs.CUSTOMER_ID = o.CUSTOMER_ID AND cs.CAUSE = 'condições contratadas numa venda porta a porta'
               AND cs.FILED_DATE BETWEEN o.ORDER_DATE AND DATEADD(day, 60, o.ORDER_DATE)
    WHERE o.ORDER_TYPE = 'Adesão' AND o.SALES_CHANNEL = 'Venda porta-a-porta' AND o.ORDER_DATE <= cal.LAST_EVENT
    GROUP BY 1, 2
)
SELECT CODE,
       DECODE(CODE, 'INSTALACAO_LENTA', 'Instalação a mais de 10 dias da encomenda', 'AVARIA_LONGA', 'Avaria aberta há mais de 72 horas',
                    'AVARIA_REPETIDA', 'Segunda avaria em 30 dias', 'CONTESTACAO_REJEITADA', 'Contestação de cobrança correta rejeitada no prazo, sem bonificação',
                    'VISITA_FALHADA', 'Visita técnica falhada por razões nossas', 'Venda porta a porta'),
       COUNT(*), COUNT_IF(HAS_COMPLAINT), ROUND(COUNT_IF(HAS_COMPLAINT) / COUNT(*), 5)
FROM ev
GROUP BY CODE;

-- -----------------------------------------------------------------------------
-- FCT_COMPLAINT_LEVER: by the month the contestation behind them was opened, the complaints
-- each lever would have avoided, and what the goodwill credits would have cost.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT_LEVER (
    MONTH_START        DATE         NOT NULL COMMENT 'Month the contestation behind the complaints was opened',
    LEVER_CODE         VARCHAR      NOT NULL COMMENT 'FATURA_CERTA, RESPOSTA_NO_PRAZO or BONIFICACAO_<kind> (ATUALIZACAO_PRECO, CREDITO_AVARIA, PACOTES_DADOS, ROAMING)',
    LEVER              VARCHAR      NOT NULL COMMENT 'The lever in words, e.g. Verificar as faturas antes de as emitir, Bonificação: pacotes de dados adicionais',
    LEVER_ORDER        NUMBER(2,0)  NOT NULL COMMENT 'Order to take the levers in: the ones that cost no credit first, then goodwill from the cheapest per complaint avoided (over the data)',
    COMPLAINTS_AVOIDED NUMBER(10,2) NOT NULL COMMENT 'Complaints the lever would have avoided',
    CREDIT_COST_EUR    NUMBER(12,2) NOT NULL COMMENT 'Goodwill levers: what the credits would have cost, EUR before VAT; 0 for the others, whose cost (fixing the bill run, answering faster) SID does not show',
    CONSTRAINT PK_FCT_COMPLAINT_LEVER PRIMARY KEY (MONTH_START, LEVER_CODE) RELY
) COMMENT = 'Complaints back to plan: by month, the written complaints each lever would have avoided, and the cost of the goodwill credits'
AS
WITH avoided AS (
    -- the checks before the bill run: every complaint from a contestation of a real billing error
    SELECT OPENED_MONTH AS MONTH_START, 'FATURA_CERTA' AS LEVER_CODE, COUNT(*) AS N, 0 AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_DISPUTE
    WHERE COMPLAINT_ID IS NOT NULL AND IS_BILLING_ERROR_KIND
    GROUP BY 1
    UNION ALL
    -- answering on time and goodwill credits, on the correct charges: what the goodwill policy (2sb) expects
    SELECT MONTH_START, 'RESPOSTA_NO_PRAZO', SUM(ON_TIME_COMPLAINTS_AVOIDED), 0
    FROM SID_ANALYTICS.SEMANTIC.FCT_GOODWILL_POLICY WHERE NOT IS_BILLING_ERROR_KIND
    GROUP BY 1
    UNION ALL
    SELECT MONTH_START, 'BONIFICACAO_' || KIND_CODE, SUM(GOODWILL_COMPLAINTS_AVOIDED), SUM(POLICY_GOODWILL_EUR)
    FROM SID_ANALYTICS.SEMANTIC.FCT_GOODWILL_POLICY WHERE NOT IS_BILLING_ERROR_KIND
    GROUP BY 1, 2
), lever AS (
    SELECT MONTH_START, LEVER_CODE, SUM(N) AS N, SUM(EUR) AS EUR FROM avoided GROUP BY 1, 2
), rank_gw AS (
    -- goodwill from the cheapest per complaint avoided, over the whole data
    SELECT LEVER_CODE, ROW_NUMBER() OVER (ORDER BY SUM(EUR) / NULLIF(SUM(N), 0), LEVER_CODE) + 2 AS LEVER_ORDER
    FROM lever WHERE LEVER_CODE LIKE 'BONIFICACAO_%' GROUP BY 1
)
SELECT l.MONTH_START, l.LEVER_CODE,
       CASE l.LEVER_CODE WHEN 'FATURA_CERTA' THEN 'Verificar as faturas antes de as emitir'
                         WHEN 'RESPOSTA_NO_PRAZO' THEN 'Responder às contestações em 15 dias úteis'
                         WHEN 'BONIFICACAO_ATUALIZACAO_PRECO' THEN 'Bonificação: atualização de preço'
                         WHEN 'BONIFICACAO_CREDITO_AVARIA' THEN 'Bonificação: crédito por indisponibilidade do serviço'
                         WHEN 'BONIFICACAO_PACOTES_DADOS' THEN 'Bonificação: pacotes de dados adicionais'
                         WHEN 'BONIFICACAO_ROAMING' THEN 'Bonificação: roaming fora da UE' END,
       COALESCE(r.LEVER_ORDER, IFF(l.LEVER_CODE = 'FATURA_CERTA', 1, 2)), ROUND(l.N, 2), ROUND(l.EUR, 2)
FROM lever l
LEFT JOIN rank_gw r ON r.LEVER_CODE = l.LEVER_CODE
WHERE l.MONTH_START IS NOT NULL;

-- -----------------------------------------------------------------------------
-- FCT_COMPLAINT_PLAN: by month with a target, the complaints filed against the plan.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT_PLAN (
    MONTH_START       DATE         NOT NULL COMMENT 'Month',
    IS_COMPLETE_MONTH BOOLEAN      NOT NULL COMMENT 'FALSE for the month the data ends in',
    COMPLAINTS        NUMBER(9,0)  NOT NULL COMMENT 'Written complaints filed',
    TARGET            NUMBER(9,0)  NOT NULL COMMENT 'The annual plan''s target for the month (FCT_PLAN_MONTH.COMPLAINTS_TARGET)',
    OVER_PLAN         NUMBER(9,0)  NOT NULL COMMENT 'Complaints above the target (negative below it)',
    CONSTRAINT PK_FCT_COMPLAINT_PLAN PRIMARY KEY (MONTH_START) RELY
) COMMENT = 'Complaints back to plan: written complaints filed each month against the annual plan''s target'
AS
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), n AS (
    SELECT FILED_MONTH AS MONTH_START, COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT WHERE FILED_MONTH IS NOT NULL GROUP BY 1
)
SELECT p.MONTH_START, LAST_DAY(p.MONTH_START) <= cal.DATA_END, COALESCE(n.N, 0), p.COMPLAINTS_TARGET, COALESCE(n.N, 0) - p.COMPLAINTS_TARGET
FROM SID_ANALYTICS.SEMANTIC.FCT_PLAN_MONTH p
CROSS JOIN cal
LEFT JOIN n ON n.MONTH_START = p.MONTH_START
WHERE p.COMPLAINTS_TARGET IS NOT NULL AND p.MONTH_START <= cal.DATA_END;
