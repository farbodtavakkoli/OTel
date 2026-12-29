-- =============================================================================
-- Semantic layer: cost to serve (SV_FINANCE)
-- What it costs SnowTelco to serve each customer in a year, against what the customer pays: the care
-- contacts it makes, the repair visits it needs, its roaming abroad and its calls to other networks,
-- the network energy its mobile data takes, the paper bills it is sent and the bills it never pays;
-- apart from what winning it cost (the installation and the dealer's commission). Every cost comes from
-- the table that holds it and is shared out to the customers that caused it:
--   Atendimento   the contact centre's invoice or staff cost of the month (FCT_CARE_COST_MONTH), less
--                 the outsourcer's telesales hours (roster hours of the OUTBOUND queue), at the month's
--                 cost per contact, on every contact an agent handled (FCT_CARE_CONTACT).
--   Reparações    the contractors' invoices (FCT_SETTLEMENT_LINE, Serviços técnicos): each line is one
--                 contractor, month and kind of visit, priced on its own visits (FCT_VISIT); a failed
--                 trip goes with the visit's work (a repair or an installation).
--   Roaming       what the partner networks billed for the customers' roaming (Roaming internacional,
--                 Saída), country by country and service by service, on each customer's usage abroad
--                 (FCT_LINE_USAGE_MONTH).
--   Interligação  what MEO billed for terminating the customers' calls (Interligação nacional, Saída),
--                 month by month, pro rata to each customer's domestic voice minutes.
--   Energia       the sites' energy bills (COMMON.COST) over the data the cells carried, month by month,
--                 on each customer's domestic mobile data; the rest of the traffic (visitors roaming
--                 on the network) is left unallocated.
--   Correio       each paper bill at CTT's 2026 bulk postage (DIGITAL_SHIFT_INFO, 2se): an estimate.
--   Incobráveis   the bills written off in the year, without their VAT (the region's rate on the bills).
-- Acquisition is kept apart: installation visits and their failed trips, priced as the repairs, and the
-- dealers' commissions less their clawbacks (FCT_COMMISSION). The outsourcer's telesales hours are
-- acquisition too, and left unallocated. Outage and SLA credits are revenue given back, already inside
-- the revenue: shown, never subtracted again. Revenue is what the customer was billed and topped up,
-- before VAT. A year is a whole calendar year from 2025, the latest up to the last month every cost is
-- known for (roaming is settled a month later than the rest).
--   FCT_COST_TO_SERVE       one row per customer and year: revenue, each cost, the margin after the
--                           cost to serve, and the acquisition costs.
--   FCT_COST_TO_SERVE_POOL  one row per year and cost: the source total, what was shared out, how, and
--                           what was left unallocated.
-- The check grades the source totals against the invoices, settlements and commissions the data was
-- built with, and that every cost is shared out whole.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_COST_TO_SERVE: each customer and year, its revenue, its cost to serve and its acquisition cost.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_COST_TO_SERVE (
    YEAR                NUMBER(4,0)  NOT NULL COMMENT 'Calendar year',
    CUSTOMER_ID         NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    CUSTOMER_NUMBER     VARCHAR      NOT NULL COMMENT 'Customer number',
    SEGMENT_CODE        VARCHAR      NOT NULL COMMENT 'RES_BUNDLE, RES_MOBILE, RES_PREPAID, SOHO, SME, CORP or PUB',
    SEGMENT             VARCHAR      NOT NULL COMMENT 'Segment, e.g. Residencial - pacotes fixos',
    IS_BUSINESS         BOOLEAN      NOT NULL COMMENT 'A business customer',
    BRAND               VARCHAR      COMMENT 'SnowTelco or Floco',
    REGION              VARCHAR      COMMENT 'Continente, Madeira or Açores',
    MONTHS              NUMBER(2,0)  NOT NULL COMMENT 'Months in the year (12, or fewer for the latest year)',
    MONTHS_ACTIVE       NUMBER(2,0)  NOT NULL COMMENT 'Of them, months it was a customer at some time',
    REVENUE_EUR         NUMBER(12,2) NOT NULL COMMENT 'Billed and topped up in the year, before VAT, EUR (credits already netted)',
    CARE_CONTACTS       NUMBER(6,0)  NOT NULL COMMENT 'Contacts an agent handled',
    CARE_EUR            NUMBER(12,2) NOT NULL COMMENT 'Their cost at the month''s cost per contact, telesales hours out, EUR',
    REPAIR_VISITS       NUMBER(5,0)  NOT NULL COMMENT 'Paid repair and equipment visits, failed trips included',
    REPAIR_EUR          NUMBER(12,2) NOT NULL COMMENT 'Their price on the contractors'' invoices, EUR before VAT',
    ROAMING_EUR         NUMBER(12,2) NOT NULL COMMENT 'What the partner networks billed for its roaming, at each country''s and service''s rate, EUR',
    INTERCONNECT_EUR    NUMBER(12,2) NOT NULL COMMENT 'Termination of its calls on MEO''s networks, pro rata to its domestic voice minutes, EUR',
    ENERGY_EUR          NUMBER(12,2) NOT NULL COMMENT 'Network energy of its domestic mobile data at the month''s energy per GB, EUR',
    MOBILE_GB           NUMBER(12,3) NOT NULL COMMENT 'Its domestic mobile data, GB',
    PAPER_BILLS         NUMBER(4,0)  NOT NULL COMMENT 'Paper bills issued to it in the year',
    POSTAGE_EUR         NUMBER(10,2) NOT NULL COMMENT 'Their CTT postage at 2026 bulk prices (an estimate), EUR',
    BAD_DEBT_EUR        NUMBER(12,2) NOT NULL COMMENT 'Its bills written off in the year, without VAT, EUR',
    COST_TO_SERVE_EUR   NUMBER(12,2) NOT NULL COMMENT 'Care, repairs, roaming, interconnect, energy, postage and bad debt, EUR',
    MARGIN_EUR          NUMBER(12,2) NOT NULL COMMENT 'Revenue less the cost to serve, EUR (before acquisition and the network''s fixed costs)',
    INSTALL_VISITS      NUMBER(5,0)  NOT NULL COMMENT 'Paid installation visits, failed trips included',
    INSTALL_EUR         NUMBER(12,2) NOT NULL COMMENT 'Their price on the contractors'' invoices, EUR before VAT',
    COMMISSION_EUR      NUMBER(12,2) NOT NULL COMMENT 'Dealers'' commissions on its sales less clawbacks, EUR before VAT',
    ACQUISITION_EUR     NUMBER(12,2) NOT NULL COMMENT 'Installations and commissions, EUR',
    CREDITS_EUR         NUMBER(12,2) NOT NULL COMMENT 'Outage and SLA credits on its bills: revenue given back, already inside REVENUE_EUR, EUR',
    IS_COST_ABOVE_REVENUE BOOLEAN    NOT NULL COMMENT 'Its cost to serve was more than its revenue',
    CONSTRAINT PK_FCT_COST_TO_SERVE PRIMARY KEY (YEAR, CUSTOMER_ID) RELY
) COMMENT = 'Cost to serve: each customer and year, its revenue, what serving it cost item by item, the margin, and what winning it cost'
AS
WITH lim AS (
    -- the last month every cost is known for
    SELECT LEAST((SELECT MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH),
                 (SELECT MAX(SERVICE_MONTH) FROM SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT_LINE WHERE SETTLEMENT_TYPE = 'Roaming internacional' AND DIRECTION = 'Saída'),
                 (SELECT MAX(SERVICE_MONTH) FROM SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT_LINE WHERE SETTLEMENT_TYPE = 'Interligação nacional' AND DIRECTION = 'Saída'),
                 (SELECT MAX(SERVICE_MONTH) FROM SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT_LINE WHERE SETTLEMENT_TYPE = 'Serviços técnicos'),
                 (SELECT MIN(M) FROM (SELECT EMPLOYER, MAX(MONTH_START) AS M FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_COST_MONTH WHERE IS_INVOICED GROUP BY 1))) AS LAST_MONTH
), mon AS (
    -- the months of each whole year from its January, the latest to that month
    SELECT d.MONTH_START, d.YEAR FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH d CROSS JOIN lim
    WHERE d.MONTH_START <= lim.LAST_MONTH
    QUALIFY MIN(d.MONTH_OF_YEAR) OVER (PARTITION BY d.YEAR) = 1
), yr AS (
    SELECT YEAR, COUNT(*) AS MONTHS FROM mon GROUP BY 1
), care_rate AS (
    SELECT m.MONTH_START, m.EMPLOYER,
           m.COST_EUR * (1 - COALESCE(r.OUT_MIN / NULLIF(r.ALL_MIN, 0), 0)) / NULLIF(m.AGENT_CONTACTS, 0) AS EUR_PER_CONTACT
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_COST_MONTH m
    LEFT JOIN (SELECT r.ROSTER_MONTH, r.EMPLOYER, SUM(r.WORKED_MINUTES) AS ALL_MIN, SUM(IFF(q.QUEUE_CODE = 'OUTBOUND', r.WORKED_MINUTES, 0)) AS OUT_MIN
               FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_ROSTER r LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_QUEUE q ON q.QUEUE_ID = r.QUEUE_ID
               GROUP BY 1, 2) r ON r.ROSTER_MONTH = m.MONTH_START AND r.EMPLOYER = m.EMPLOYER
    WHERE m.IS_INVOICED
), care AS (
    SELECT mon.YEAR, c.CUSTOMER_ID, COUNT(*) AS N, SUM(cr.EUR_PER_CONTACT) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT c
    JOIN mon ON mon.MONTH_START = c.CONTACT_MONTH
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_QUEUE q ON q.QUEUE_ID = c.QUEUE_ID
    JOIN care_rate cr ON cr.MONTH_START = c.CONTACT_MONTH AND cr.EMPLOYER = q.EMPLOYER
    WHERE c.IS_HANDLED_BY_AGENT
    GROUP BY 1, 2
), inv AS (
    -- each line of the contractors' invoices: contractor, month, kind of visit and its price a visit
    SELECT p.PARTNER AS CONTRACTOR, l.SERVICE_MONTH,
           CASE SPLIT_PART(l.DESCRIPTION, ' - ', 1) WHEN 'Instalações concluídas' THEN 'INST' WHEN 'Reparações concluídas' THEN 'REP' ELSE 'FAIL' END AS K,
           -l.AMOUNT_EUR / NULLIF(TRY_TO_NUMBER(REGEXP_SUBSTR(l.DESCRIPTION, '\\((\\d+) x', 1, 1, 'e', 1)), 0) AS EUR_VISIT
    FROM SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT_LINE l JOIN SID_ANALYTICS.SEMANTIC.DIM_PARTNER p ON p.PARTNER_ID = l.PARTNER_ID
    WHERE l.SETTLEMENT_TYPE = 'Serviços técnicos' AND l.LINE_KIND = 'A pagar'
), visits AS (
    -- the visits the contractors invoice: completed ones, and failed trips not down to the technician
    SELECT mon.YEAR, v.CUSTOMER_ID, v.WORK_KIND ILIKE 'Instalação%' AS IS_INSTALL, i.EUR_VISIT
    FROM SID_ANALYTICS.SEMANTIC.FCT_VISIT v
    JOIN mon ON mon.MONTH_START = v.SLOT_MONTH
    JOIN inv i ON i.CONTRACTOR = v.CONTRACTOR AND i.SERVICE_MONTH = v.SLOT_MONTH
     AND i.K = CASE WHEN v.OUTCOME = 'Concluída' AND v.WORK_KIND ILIKE 'Instalação%' THEN 'INST' WHEN v.OUTCOME = 'Concluída' THEN 'REP'
                    WHEN v.FAILURE_REASON <> 'Técnico sem material ou equipamento' THEN 'FAIL' END
), field AS (
    SELECT YEAR, CUSTOMER_ID, COUNT_IF(NOT IS_INSTALL) AS REP_N, SUM(IFF(IS_INSTALL, 0, EUR_VISIT)) AS REP_EUR,
           COUNT_IF(IS_INSTALL) AS INST_N, SUM(IFF(IS_INSTALL, EUR_VISIT, 0)) AS INST_EUR
    FROM visits GROUP BY 1, 2
), usage AS (
    -- each customer's mobile data, voice and SMS by month, at home and in each country abroad
    SELECT mon.YEAR, u.MONTH_START, u.CUSTOMER_ID, u.ROAMING_COUNTRY,
           SUM(IFF(k.ACCESS_TYPE_CODE = 'MOBILE', u.DATA_MB, 0)) / 1024 AS GB, SUM(COALESCE(u.VOICE_MINUTES, 0)) AS MIN_, SUM(COALESCE(u.SMS_COUNT, 0)) AS SMS
    FROM SID_ANALYTICS.SEMANTIC.FCT_LINE_USAGE_MONTH u
    JOIN mon ON mon.MONTH_START = u.MONTH_START
    JOIN SID_ANALYTICS.SEMANTIC.DIM_COMPONENT k ON k.COMPONENT_ID = u.COMPONENT_ID
    GROUP BY 1, 2, 3, 4
), roam_bill AS (
    -- what the partner networks billed, by month, country and service
    SELECT l.SERVICE_MONTH, c.ISO2_CODE, l.SERVICE, -SUM(l.AMOUNT_EUR) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT_LINE l
    JOIN SID_ANALYTICS.SEMANTIC.DIM_PARTNER p ON p.PARTNER_ID = l.PARTNER_ID
    JOIN SID_ANALYTICS.COMMON.COUNTRY c ON c.NAME = p.COUNTRY
    WHERE l.SETTLEMENT_TYPE = 'Roaming internacional' AND l.DIRECTION = 'Saída'
    GROUP BY 1, 2, 3
), roam_use AS (
    SELECT MONTH_START, ROAMING_COUNTRY, SUM(GB) AS GB, SUM(MIN_) AS MIN_, SUM(SMS) AS SMS FROM usage WHERE ROAMING_COUNTRY IS NOT NULL GROUP BY 1, 2
), roam_rate AS (
    SELECT r.MONTH_START, r.ROAMING_COUNTRY,
           SUM(IFF(b.SERVICE = 'Dados', b.EUR, 0)) / NULLIF(ANY_VALUE(r.GB), 0) AS EUR_GB,
           SUM(IFF(b.SERVICE = 'Voz', b.EUR, 0)) / NULLIF(ANY_VALUE(r.MIN_), 0) AS EUR_MIN,
           SUM(IFF(b.SERVICE = 'SMS', b.EUR, 0)) / NULLIF(ANY_VALUE(r.SMS), 0) AS EUR_SMS
    FROM roam_use r JOIN roam_bill b ON b.SERVICE_MONTH = r.MONTH_START AND b.ISO2_CODE = r.ROAMING_COUNTRY
    GROUP BY 1, 2
), roaming AS (
    SELECT u.YEAR, u.CUSTOMER_ID, SUM(COALESCE(u.GB * r.EUR_GB, 0) + COALESCE(u.MIN_ * r.EUR_MIN, 0) + COALESCE(u.SMS * r.EUR_SMS, 0)) AS EUR
    FROM usage u JOIN roam_rate r ON r.MONTH_START = u.MONTH_START AND r.ROAMING_COUNTRY = u.ROAMING_COUNTRY
    GROUP BY 1, 2
), dom_month AS (
    SELECT MONTH_START, SUM(MIN_) AS MIN_ FROM usage WHERE ROAMING_COUNTRY IS NULL GROUP BY 1
), interconnect AS (
    SELECT SERVICE_MONTH AS MONTH_START, -SUM(AMOUNT_EUR) AS EUR FROM SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT_LINE
    WHERE SETTLEMENT_TYPE = 'Interligação nacional' AND DIRECTION = 'Saída' GROUP BY 1
), energy_rate AS (
    -- the sites' energy bills (one per site and month: CE-<site>-<YYYYMM>) over the data the cells carried
    SELECT e.M AS MONTH_START, e.EUR / NULLIF(t.GB, 0) AS EUR_GB
    FROM (SELECT TRY_TO_DATE(RIGHT(ID, 6), 'YYYYMM') AS M, SUM(DIRECT_COST) AS EUR FROM SID_ANALYTICS.COMMON.COST WHERE CATEGORY = 'Energia' GROUP BY 1) e
    JOIN (SELECT MONTH_START AS M, SUM(TRAFFIC_GB) AS GB FROM SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY GROUP BY 1) t ON t.M = e.M
), network AS (
    SELECT u.YEAR, u.CUSTOMER_ID, SUM(u.GB) AS GB, SUM(u.GB * COALESCE(er.EUR_GB, 0)) AS ENERGY, SUM(COALESCE(ic.EUR * u.MIN_ / NULLIF(dm.MIN_, 0), 0)) AS INTERCONNECT
    FROM usage u
    LEFT JOIN energy_rate er ON er.MONTH_START = u.MONTH_START
    LEFT JOIN dom_month dm ON dm.MONTH_START = u.MONTH_START
    LEFT JOIN interconnect ic ON ic.MONTH_START = u.MONTH_START
    WHERE u.ROAMING_COUNTRY IS NULL
    GROUP BY 1, 2
), postage AS (
    SELECT mon.YEAR, b.CUSTOMER_ID, COUNT(*) AS N,
           SUM(IFF(TRY_TO_NUMBER(LEFT(c.POSTAL_CODE_PREFIX, 4)) BETWEEN 1000 AND 1990 OR TRY_TO_NUMBER(LEFT(c.POSTAL_CODE_PREFIX, 4)) BETWEEN 2600 AND 2950
                   OR TRY_TO_NUMBER(LEFT(c.POSTAL_CODE_PREFIX, 4)) BETWEEN 4000 AND 4475, i.POSTAGE_ZONE_A_EUR, i.POSTAGE_ZONE_B_EUR)) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_DELIVERY b
    JOIN mon ON mon.MONTH_START = b.ISSUE_MONTH
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = b.CUSTOMER_ID
    CROSS JOIN (SELECT MAX(IFF(ASSUMPTION_CODE = 'POSTAGE_ZONE_A', VALUE, NULL)) AS POSTAGE_ZONE_A_EUR,
                       MAX(IFF(ASSUMPTION_CODE = 'POSTAGE_ZONE_B', VALUE, NULL)) AS POSTAGE_ZONE_B_EUR
                FROM SID_ANALYTICS.SEMANTIC.DIGITAL_SHIFT_INFO) i
    WHERE b.MEDIUM = 'Papel'
    GROUP BY 1, 2
), vat AS (
    -- the VAT rate of each region, as the bills of the latest complete month charge it
    SELECT c.REGION, SUM(IFF(b.IS_VAT, b.AMOUNT_EUR, 0)) / NULLIF(SUM(IFF(b.IS_VAT, 0, b.AMOUNT_EUR)), 0) AS RATE
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE b JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = b.CUSTOMER_ID
    WHERE b.BILL_MONTH = (SELECT MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)
    GROUP BY 1
), bad_debt AS (
    SELECT mon.YEAR, w.CUSTOMER_ID, SUM(w.WRITE_OFF_EUR / (1 + COALESCE(v.RATE, 0))) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION w
    JOIN mon ON mon.MONTH_START = DATE_TRUNC(month, w.WRITTEN_OFF_DATE)
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = w.CUSTOMER_ID
    LEFT JOIN vat v ON v.REGION = c.REGION
    WHERE w.WRITE_OFF_EUR > 0
    GROUP BY 1, 2
), commission AS (
    SELECT mon.YEAR, k.CUSTOMER_ID, SUM(k.AMOUNT_EUR) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_COMMISSION k JOIN mon ON mon.MONTH_START = k.COMMISSION_MONTH
    GROUP BY 1, 2
), credits AS (
    SELECT mon.YEAR, s.CUSTOMER_ID, SUM(s.AMOUNT_EUR) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_SERVICE_CREDIT s JOIN mon ON mon.MONTH_START = DATE_TRUNC(month, s.BILL_DATE)
    GROUP BY 1, 2
), revenue AS (
    SELECT mon.YEAR, r.CUSTOMER_ID, SUM(COALESCE(r.BILLED_NET_EUR, 0) + COALESCE(r.TOPUP_NET_EUR, 0)) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_REVENUE_MONTH r JOIN mon ON mon.MONTH_START = r.MONTH_START
    GROUP BY 1, 2
), active AS (
    SELECT mon.YEAR, m.CUSTOMER_ID, COUNT_IF(m.IS_ACTIVE_AT_START OR m.IS_ACTIVE_AT_END) AS N
    FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH m JOIN mon ON mon.MONTH_START = m.MONTH_START
    GROUP BY 1, 2
), keys_ AS (
    SELECT YEAR, CUSTOMER_ID FROM revenue UNION SELECT YEAR, CUSTOMER_ID FROM active UNION SELECT YEAR, CUSTOMER_ID FROM care
    UNION SELECT YEAR, CUSTOMER_ID FROM field UNION SELECT YEAR, CUSTOMER_ID FROM roaming UNION SELECT YEAR, CUSTOMER_ID FROM network
    UNION SELECT YEAR, CUSTOMER_ID FROM postage UNION SELECT YEAR, CUSTOMER_ID FROM bad_debt UNION SELECT YEAR, CUSTOMER_ID FROM commission
    UNION SELECT YEAR, CUSTOMER_ID FROM credits
), x AS (
    SELECT k.YEAR, k.CUSTOMER_ID, c.CUSTOMER_NUMBER, c.SEGMENT_CODE, c.SEGMENT, c.IS_BUSINESS, c.BRAND, c.REGION, y.MONTHS,
           COALESCE(a.N, 0) AS MONTHS_ACTIVE, ROUND(COALESCE(rv.EUR, 0), 2) AS REVENUE,
           COALESCE(ca.N, 0) AS CARE_N, ROUND(COALESCE(ca.EUR, 0), 2) AS CARE,
           COALESCE(f.REP_N, 0) AS REP_N, ROUND(COALESCE(f.REP_EUR, 0), 2) AS REP,
           ROUND(COALESCE(ro.EUR, 0), 2) AS ROAM, ROUND(COALESCE(n.INTERCONNECT, 0), 2) AS INTERCONNECT, ROUND(COALESCE(n.ENERGY, 0), 2) AS ENERGY,
           ROUND(COALESCE(n.GB, 0), 3) AS GB, COALESCE(po.N, 0) AS PAPER_N, ROUND(COALESCE(po.EUR, 0), 2) AS POSTAGE,
           ROUND(COALESCE(bd.EUR, 0), 2) AS BAD_DEBT,
           COALESCE(f.INST_N, 0) AS INST_N, ROUND(COALESCE(f.INST_EUR, 0), 2) AS INST, ROUND(COALESCE(cm.EUR, 0), 2) AS COMMISSION,
           ROUND(COALESCE(cr.EUR, 0), 2) AS CREDITS
    FROM keys_ k
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = k.CUSTOMER_ID
    JOIN yr y ON y.YEAR = k.YEAR
    LEFT JOIN active a ON a.YEAR = k.YEAR AND a.CUSTOMER_ID = k.CUSTOMER_ID
    LEFT JOIN revenue rv ON rv.YEAR = k.YEAR AND rv.CUSTOMER_ID = k.CUSTOMER_ID
    LEFT JOIN care ca ON ca.YEAR = k.YEAR AND ca.CUSTOMER_ID = k.CUSTOMER_ID
    LEFT JOIN field f ON f.YEAR = k.YEAR AND f.CUSTOMER_ID = k.CUSTOMER_ID
    LEFT JOIN roaming ro ON ro.YEAR = k.YEAR AND ro.CUSTOMER_ID = k.CUSTOMER_ID
    LEFT JOIN network n ON n.YEAR = k.YEAR AND n.CUSTOMER_ID = k.CUSTOMER_ID
    LEFT JOIN postage po ON po.YEAR = k.YEAR AND po.CUSTOMER_ID = k.CUSTOMER_ID
    LEFT JOIN bad_debt bd ON bd.YEAR = k.YEAR AND bd.CUSTOMER_ID = k.CUSTOMER_ID
    LEFT JOIN commission cm ON cm.YEAR = k.YEAR AND cm.CUSTOMER_ID = k.CUSTOMER_ID
    LEFT JOIN credits cr ON cr.YEAR = k.YEAR AND cr.CUSTOMER_ID = k.CUSTOMER_ID
)
SELECT YEAR, CUSTOMER_ID, CUSTOMER_NUMBER, SEGMENT_CODE, SEGMENT, IS_BUSINESS, BRAND, REGION, MONTHS, MONTHS_ACTIVE, REVENUE,
       CARE_N, CARE, REP_N, REP, ROAM, INTERCONNECT, ENERGY, GB, PAPER_N, POSTAGE, BAD_DEBT,
       CARE + REP + ROAM + INTERCONNECT + ENERGY + POSTAGE + BAD_DEBT,
       REVENUE - (CARE + REP + ROAM + INTERCONNECT + ENERGY + POSTAGE + BAD_DEBT),
       INST_N, INST, COMMISSION, INST + COMMISSION, CREDITS,
       CARE + REP + ROAM + INTERCONNECT + ENERGY + POSTAGE + BAD_DEBT > REVENUE
FROM x
ORDER BY YEAR, SEGMENT_CODE;

-- -----------------------------------------------------------------------------
-- FCT_COST_TO_SERVE_POOL: each year's costs as their source tables hold them, what was shared out to
-- the customers and how.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_COST_TO_SERVE_POOL (
    YEAR            NUMBER(4,0)  NOT NULL COMMENT 'Calendar year (the months FCT_COST_TO_SERVE covers)',
    POOL_ORDER      NUMBER(2,0)  NOT NULL COMMENT 'Order of the costs',
    POOL_CODE       VARCHAR      NOT NULL COMMENT 'ATENDIMENTO, REPARACOES, ROAMING, INTERLIGACAO, ENERGIA, CORREIO, INCOBRAVEIS, TELEVENDAS, INSTALACOES, COMISSOES or CREDITOS',
    POOL            VARCHAR      NOT NULL COMMENT 'The cost in words, e.g. Atendimento, Roaming dos clientes',
    POOL_KIND       VARCHAR      NOT NULL COMMENT 'Custo de servir, Aquisição or Receita devolvida (already inside revenue)',
    ALLOCATION      VARCHAR      NOT NULL COMMENT 'Medido (each customer''s own contacts, visits, usage abroad, bills), Repartido (shared by a driver), Estimado (a price list, no invoice) or Não alocado',
    DRIVER          VARCHAR      NOT NULL COMMENT 'What it is shared out by',
    SOURCE_TABLE    VARCHAR      NOT NULL COMMENT 'The table the total comes from',
    SOURCE_EUR      NUMBER(14,2) NOT NULL COMMENT 'The total as its source holds it for the year, EUR before VAT',
    ALLOCATED_EUR   NUMBER(14,2) NOT NULL COMMENT 'Of it, shared out to the customers (FCT_COST_TO_SERVE), EUR',
    UNALLOCATED_EUR NUMBER(14,2) NOT NULL COMMENT 'Of it, not shared out: the energy of visitors'' traffic, telesales hours, and rounding',
    VOLUME          NUMBER(16,2) COMMENT 'What it was shared out on',
    VOLUME_UNIT     VARCHAR      COMMENT 'contactos, visitas, GB, faturas, horas, comissões or créditos; NULL where the driver mixes units',
    CONSTRAINT PK_FCT_COST_TO_SERVE_POOL PRIMARY KEY (YEAR, POOL_CODE) RELY
) COMMENT = 'Cost to serve: each year''s costs as their sources hold them, what was shared out to the customers, by what, and what was left unallocated'
AS
WITH yr AS (
    SELECT YEAR, MIN(MONTHS) AS MONTHS FROM SID_ANALYTICS.SEMANTIC.FCT_COST_TO_SERVE GROUP BY 1
), mon AS (
    SELECT d.MONTH_START, d.YEAR FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH d JOIN yr ON yr.YEAR = d.YEAR AND d.MONTH_OF_YEAR <= yr.MONTHS
), a AS (
    SELECT YEAR, SUM(CARE_EUR) AS CARE, SUM(CARE_CONTACTS) AS CARE_N, SUM(REPAIR_EUR) AS REP, SUM(REPAIR_VISITS) AS REP_N, SUM(ROAMING_EUR) AS ROAM,
           SUM(INTERCONNECT_EUR) AS IC, SUM(ENERGY_EUR) AS ENERGY, SUM(MOBILE_GB) AS GB, SUM(POSTAGE_EUR) AS POSTAGE, SUM(PAPER_BILLS) AS PAPER_N,
           SUM(BAD_DEBT_EUR) AS BAD_DEBT, SUM(INSTALL_EUR) AS INST, SUM(INSTALL_VISITS) AS INST_N, SUM(COMMISSION_EUR) AS COMMISSION, SUM(CREDITS_EUR) AS CREDITS
    FROM SID_ANALYTICS.SEMANTIC.FCT_COST_TO_SERVE GROUP BY 1
), care_src AS (
    SELECT mon.YEAR, SUM(m.COST_EUR * (1 - COALESCE(r.OUT_MIN / NULLIF(r.ALL_MIN, 0), 0))) AS SERVICE_EUR, SUM(m.COST_EUR * COALESCE(r.OUT_MIN / NULLIF(r.ALL_MIN, 0), 0)) AS TELESALES_EUR,
           SUM(r.OUT_MIN) / 60 AS TELESALES_HOURS
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_COST_MONTH m
    JOIN mon ON mon.MONTH_START = m.MONTH_START
    LEFT JOIN (SELECT r.ROSTER_MONTH, r.EMPLOYER, SUM(r.WORKED_MINUTES) AS ALL_MIN, SUM(IFF(q.QUEUE_CODE = 'OUTBOUND', r.WORKED_MINUTES, 0)) AS OUT_MIN
               FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_ROSTER r LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_QUEUE q ON q.QUEUE_ID = r.QUEUE_ID
               GROUP BY 1, 2) r ON r.ROSTER_MONTH = m.MONTH_START AND r.EMPLOYER = m.EMPLOYER
    WHERE m.IS_INVOICED
    GROUP BY 1
), settle AS (
    SELECT mon.YEAR, SUM(IFF(l.SETTLEMENT_TYPE = 'Serviços técnicos' AND l.LINE_KIND = 'A pagar', -l.AMOUNT_EUR, 0)) AS FIELD,
           SUM(IFF(l.SETTLEMENT_TYPE = 'Roaming internacional' AND l.DIRECTION = 'Saída', -l.AMOUNT_EUR, 0)) AS ROAM,
           SUM(IFF(l.SETTLEMENT_TYPE = 'Interligação nacional' AND l.DIRECTION = 'Saída', -l.AMOUNT_EUR, 0)) AS IC
    FROM SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT_LINE l JOIN mon ON mon.MONTH_START = l.SERVICE_MONTH
    GROUP BY 1
), energy AS (
    SELECT mon.YEAR, SUM(e.EUR) AS EUR
    FROM (SELECT TRY_TO_DATE(RIGHT(ID, 6), 'YYYYMM') AS M, SUM(DIRECT_COST) AS EUR FROM SID_ANALYTICS.COMMON.COST WHERE CATEGORY = 'Energia' GROUP BY 1) e
    JOIN mon ON mon.MONTH_START = e.M
    GROUP BY 1
), vat AS (
    SELECT c.REGION, SUM(IFF(b.IS_VAT, b.AMOUNT_EUR, 0)) / NULLIF(SUM(IFF(b.IS_VAT, 0, b.AMOUNT_EUR)), 0) AS RATE
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE b JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = b.CUSTOMER_ID
    WHERE b.BILL_MONTH = (SELECT MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)
    GROUP BY 1
), written_off AS (
    SELECT mon.YEAR, SUM(w.WRITE_OFF_EUR / (1 + COALESCE(v.RATE, 0))) AS EUR, COUNT(*) AS N
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION w
    JOIN mon ON mon.MONTH_START = DATE_TRUNC(month, w.WRITTEN_OFF_DATE)
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = w.CUSTOMER_ID
    LEFT JOIN vat v ON v.REGION = c.REGION
    WHERE w.WRITE_OFF_EUR > 0
    GROUP BY 1
), commission AS (
    SELECT mon.YEAR, SUM(k.AMOUNT_EUR) AS EUR, COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.FCT_COMMISSION k JOIN mon ON mon.MONTH_START = k.COMMISSION_MONTH GROUP BY 1
), credits AS (
    SELECT mon.YEAR, SUM(s.AMOUNT_EUR) AS EUR, COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.FCT_SERVICE_CREDIT s JOIN mon ON mon.MONTH_START = DATE_TRUNC(month, s.BILL_DATE) GROUP BY 1
), p AS (
    SELECT a.YEAR, 1 AS O, 'ATENDIMENTO' AS CODE, 'Atendimento' AS NAME, 'Custo de servir' AS KIND, 'Medido' AS ALLOC, 'Contactos atendidos por um agente' AS DRIVER,
           'FCT_CARE_COST_MONTH' AS SRC, cs.SERVICE_EUR AS SOURCE, a.CARE AS ALLOCATED, a.CARE_N AS VOL, 'contactos' AS UNIT
    FROM a LEFT JOIN care_src cs ON cs.YEAR = a.YEAR
    UNION ALL
    SELECT a.YEAR, 2, 'REPARACOES', 'Reparações e trocas de equipamento', 'Custo de servir', 'Medido', 'Visitas faturadas pelos prestadores', 'FCT_SETTLEMENT_LINE',
           a.REP, a.REP, a.REP_N, 'visitas' FROM a
    UNION ALL
    SELECT a.YEAR, 3, 'ROAMING', 'Roaming dos clientes', 'Custo de servir', 'Medido', 'Uso em roaming por país e serviço', 'FCT_SETTLEMENT_LINE',
           s.ROAM, a.ROAM, NULL, NULL FROM a LEFT JOIN settle s ON s.YEAR = a.YEAR
    UNION ALL
    SELECT a.YEAR, 4, 'INTERLIGACAO', 'Terminação de chamadas noutras redes', 'Custo de servir', 'Repartido', 'Minutos de voz nacionais', 'FCT_SETTLEMENT_LINE',
           s.IC, a.IC, NULL, NULL FROM a LEFT JOIN settle s ON s.YEAR = a.YEAR
    UNION ALL
    SELECT a.YEAR, 5, 'ENERGIA', 'Energia da rede móvel', 'Custo de servir', 'Repartido', 'GB de dados móveis nacionais', 'COMMON.COST',
           e.EUR, a.ENERGY, a.GB, 'GB' FROM a LEFT JOIN energy e ON e.YEAR = a.YEAR
    UNION ALL
    SELECT a.YEAR, 6, 'CORREIO', 'Envio de faturas em papel', 'Custo de servir', 'Estimado', 'Faturas em papel, ao preço dos CTT', 'DIGITAL_SHIFT_INFO',
           a.POSTAGE, a.POSTAGE, a.PAPER_N, 'faturas' FROM a
    UNION ALL
    SELECT a.YEAR, 7, 'INCOBRAVEIS', 'Faturas incobráveis', 'Custo de servir', 'Medido', 'Faturas anuladas, sem IVA', 'FCT_BILL_COLLECTION',
           w.EUR, a.BAD_DEBT, w.N, 'faturas' FROM a LEFT JOIN written_off w ON w.YEAR = a.YEAR
    UNION ALL
    SELECT a.YEAR, 8, 'TELEVENDAS', 'Televendas do prestador', 'Aquisição', 'Não alocado', 'Horas da fila de televendas', 'FCT_CARE_COST_MONTH',
           cs.TELESALES_EUR, 0, cs.TELESALES_HOURS, 'horas' FROM a LEFT JOIN care_src cs ON cs.YEAR = a.YEAR
    UNION ALL
    SELECT a.YEAR, 9, 'INSTALACOES', 'Instalações', 'Aquisição', 'Medido', 'Visitas faturadas pelos prestadores', 'FCT_SETTLEMENT_LINE',
           s.FIELD - a.REP, a.INST, a.INST_N, 'visitas' FROM a LEFT JOIN settle s ON s.YEAR = a.YEAR
    UNION ALL
    SELECT a.YEAR, 10, 'COMISSOES', 'Comissões de agentes, menos estornos', 'Aquisição', 'Medido', 'Comissões e estornos', 'FCT_COMMISSION',
           k.EUR, a.COMMISSION, k.N, 'comissões' FROM a LEFT JOIN commission k ON k.YEAR = a.YEAR
    UNION ALL
    SELECT a.YEAR, 11, 'CREDITOS', 'Créditos por indisponibilidade e SLA', 'Receita devolvida', 'Medido', 'Créditos nas faturas', 'FCT_SERVICE_CREDIT',
           c.EUR, a.CREDITS, c.N, 'créditos' FROM a LEFT JOIN credits c ON c.YEAR = a.YEAR
)
SELECT YEAR, O, CODE, NAME, KIND, ALLOC, DRIVER, SRC, ROUND(COALESCE(SOURCE, 0), 2), ROUND(COALESCE(ALLOCATED, 0), 2),
       ROUND(COALESCE(SOURCE, 0), 2) - ROUND(COALESCE(ALLOCATED, 0), 2), VOL, UNIT
FROM p;
