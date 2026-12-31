-- =============================================================================
-- Semantic layer: first-time-right field visits (SV_DELIVERY)
-- One row per first technician visit that failed (the technician could not do the work, and a
-- second visit did it), with what the failure measurably cost: the days from the failed visit to
-- the second one (how much later the service was installed or the fault fixed), the technician's
-- time at the address, the written complaints about the visit and, for an installation, the
-- revenue the wait put off: each day at a thirtieth of the ordered offering's latest monthly list
-- price, before VAT. The contractors' prices and invoices are in 2ve_contractors.sql (a visit that
-- failed for a reason not the contractor's own is paid as a call-out; one that failed for want of
-- material is not paid); SID records no travel times, and no euro figure is put on the visit here.
--
-- How each reason is prevented is a rule, stated here and in the view, not a measurement:
--   Cliente ausente                           Confirmar a visita na véspera e propor nova marcação
--                                             (confirm the visit the day before and offer to rebook);
--   Infraestrutura em falta (necessita obra)  Vistoriar a infraestrutura antes de marcar
--                                             (survey the plant before booking);
--   Sem acesso ao PT do edifício              Combinar o acesso ao PT do edifício ao marcar
--                                             (arrange access to the building's telecom room when
--                                             booking);
--   Técnico sem material ou equipamento       Confirmar o material e o equipamento da obra antes da saída
--                                             (check the job's material and equipment before the
--                                             technician sets out).
-- SV_DELIVERY's scenarios prevent fixed shares (30%, 45%, 60%) of each reason's failures: they are
-- scenarios, not savings made.
--
-- Apart from the contractor, nothing known before a visit predicts its failure in this data: about
-- 12% of the first visits fail for the common reasons, at random, when the committed day is three
-- days or more after the work order opened (almost none otherwise), alike for every contractor,
-- district and kind of customer; of the rest, each contractor's technicians fail for want of material
-- at its own rate (from 1.0% to 3.5%, graded in 2ve_contractors.sql). A failed
-- first visit is also dated earlier than a successful one (the second visit keeps the committed
-- day), so a short booking lead, a Saturday or a morning slot only look riskier: they are not
-- causes, and nothing here uses them.
-- A complaint about a visit refers to its work order (BusinessInteractionReferences to the
-- WorkOrder; ABOUT 'Visita técnica' in FCT_COMPLAINT), and only failures other than the
-- customer's absence bring one. A few repairs and equipment swaps had their second visit on the
-- day of the failed one (a first visit moved past a holiday): they count no delay.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_FAILED_FIRST_VISIT: one row per failed first visit (Appointment), with its second visit,
-- the prevention for its reason and what it cost.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_FAILED_FIRST_VISIT (
    VISIT_ID              NUMBER(38,0)  NOT NULL COMMENT 'SID Appointment ID of the failed first visit (FCT_VISIT)',
    VISIT_NUMBER          VARCHAR       NOT NULL COMMENT 'Appointment number, e.g. MAR-2026-000285379-1 (work order and visit)',
    WORK_ORDER_ID         NUMBER(38,0)  NOT NULL COMMENT 'Work order the visit was for (FCT_FIELD_WORK_ORDER)',
    WORK_ORDER_NUMBER     VARCHAR       NOT NULL COMMENT 'Work order number, e.g. OT-2026-000285379',
    WORK_TYPE             VARCHAR       NOT NULL COMMENT 'Instalação, Reparação or Substituição de equipamento',
    WORK_KIND             VARCHAR       NOT NULL COMMENT 'Instalação de fibra ótica (FTTH), Instalação de TV por satélite, Reparação de avaria em fibra, Reparação de avaria em cobre (ADSL/voz) or Substituição de equipamento (router ou box)',
    IS_BUSINESS           BOOLEAN       NOT NULL COMMENT 'TRUE for a business customer',
    DISTRICT              VARCHAR       NOT NULL COMMENT 'District of the address visited',
    CONTRACTOR            VARCHAR       COMMENT 'Regional contractor whose technician went',
    CUSTOMER_ID           NUMBER(38,0)  NOT NULL COMMENT 'Customer visited',
    FAILURE_REASON        VARCHAR       NOT NULL COMMENT 'Why it failed: Cliente ausente (customer not at home), Infraestrutura em falta (necessita obra) (missing infrastructure that needs works), Sem acesso ao PT do edifício (no access to the building''s telecom room) or Técnico sem material ou equipamento (the contractor''s technician came without the material or equipment)',
    PREVENTION            VARCHAR       NOT NULL COMMENT 'How the reason is prevented, a stated rule: Confirmar a visita na véspera e propor nova marcação (customer absent), Vistoriar a infraestrutura antes de marcar (missing infrastructure) or Combinar o acesso ao PT do edifício ao marcar (no access)',
    VISIT_DATE            DATE          NOT NULL COMMENT 'Day of the failed visit',
    VISIT_MONTH           DATE          COMMENT 'Month of the failed visit; NULL before the reporting calendar starts',
    SLOT_START            TIMESTAMP_NTZ NOT NULL COMMENT 'Start of the failed visit''s 2-hour slot, local time of the address',
    SECOND_VISIT_ID       NUMBER(38,0)  NOT NULL COMMENT 'SID Appointment ID of the second visit, which finished the work',
    SECOND_VISIT_DATE     DATE          NOT NULL COMMENT 'Day of the second visit',
    DELAY_DAYS            NUMBER(3,0)   NOT NULL COMMENT 'Days from the failed visit to the second one: how much later the service was installed or the fault fixed',
    HOURS_ON_SITE         NUMBER(5,2)   COMMENT 'Hours the technician spent at the address on the failed visit, from arrival to the visit closed (travel is not recorded); NULL without an arrival time',
    COMPLAINTS            NUMBER(3,0)   NOT NULL COMMENT 'Written complaints about the visit (FCT_COMPLAINT, ABOUT Visita técnica, referring to the work order)',
    ORDER_ID              NUMBER(38,0)  COMMENT 'Installations: the customer order installed (FCT_ORDER)',
    OFFERING_ID           NUMBER(38,0)  COMMENT 'Installations: the offering ordered (DIM_OFFERING)',
    MONTHLY_PRICE_NET_EUR NUMBER(12,4)  COMMENT 'Installations: the offering''s latest monthly list price, before VAT, EUR',
    DEFERRED_REVENUE_EUR  NUMBER(12,2)  COMMENT 'Installations: revenue the wait put off, DELAY_DAYS x MONTHLY_PRICE_NET_EUR / 30, before VAT, EUR; NULL for repairs and equipment swaps, which the customer was already paying for',
    CONSTRAINT PK_FCT_FAILED_FIRST_VISIT PRIMARY KEY (VISIT_ID) RELY
) COMMENT = 'Failed first technician visits (Appointment): why, how that reason is prevented, the days to the second visit, the technician''s time on site, the complaints and, for installations, the revenue put off'
AS
WITH complaint AS (
    -- A complaint about a visit refers to the work order (a WorkOrder, ID prefix 225).
    SELECT r.RELATED_BUSINESS_INTERACTION_ID AS WORK_ORDER_ID, COUNT(*) AS N
    FROM SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT c
    JOIN SID_CORE.COMMON.BUSINESS_INTERACTION_REFERENCES r ON r.BUSINESS_INTERACTION_ID = c.COMPLAINT_ID
    WHERE c.ABOUT = 'Visita técnica' AND FLOOR(r.RELATED_BUSINESS_INTERACTION_ID / 1e13) = 225
    GROUP BY 1
)
SELECT v.VISIT_ID, v.VISIT_NUMBER, v.WORK_ORDER_ID, w.WORK_ORDER_NUMBER, v.WORK_TYPE, v.WORK_KIND, v.IS_BUSINESS, v.DISTRICT, v.CONTRACTOR,
       v.CUSTOMER_ID, v.FAILURE_REASON,
       CASE v.FAILURE_REASON WHEN 'Cliente ausente' THEN 'Confirmar a visita na véspera e propor nova marcação'
                             WHEN 'Infraestrutura em falta (necessita obra)' THEN 'Vistoriar a infraestrutura antes de marcar'
                             WHEN 'Sem acesso ao PT do edifício' THEN 'Combinar o acesso ao PT do edifício ao marcar'
                             WHEN 'Técnico sem material ou equipamento' THEN 'Confirmar o material e o equipamento da obra antes da saída' END,
       v.SLOT_DATE, v.SLOT_MONTH, v.SLOT_START,
       s.VISIT_ID, s.SLOT_DATE, DATEDIFF(day, v.SLOT_DATE, s.SLOT_DATE),
       ROUND(DATEDIFF(minute, v.ARRIVED_TS, v.DONE_TS) / 60, 2),
       COALESCE(cp.N, 0),
       o.ORDER_ID, o.OFFERING_ID, d.MONTHLY_PRICE_NET_EUR,
       IFF(v.WORK_TYPE = 'Instalação', ROUND(DATEDIFF(day, v.SLOT_DATE, s.SLOT_DATE) * d.MONTHLY_PRICE_NET_EUR / 30, 2), NULL)
FROM SID_ANALYTICS.SEMANTIC.FCT_VISIT v
JOIN SID_ANALYTICS.SEMANTIC.FCT_VISIT s ON s.WORK_ORDER_ID = v.WORK_ORDER_ID AND s.VISIT_SEQUENCE = 2
JOIN SID_ANALYTICS.SEMANTIC.FCT_FIELD_WORK_ORDER w ON w.WORK_ORDER_ID = v.WORK_ORDER_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_ORDER o ON o.ORDER_ID = w.ORDER_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING d ON d.OFFERING_ID = o.OFFERING_ID
LEFT JOIN complaint cp ON cp.WORK_ORDER_ID = v.WORK_ORDER_ID
WHERE v.VISIT_SEQUENCE = 1 AND v.OUTCOME = 'Sem sucesso'
ORDER BY v.SLOT_START, v.VISIT_ID;
