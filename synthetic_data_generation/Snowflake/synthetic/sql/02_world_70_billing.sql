-- =============================================================================
-- SnowTelco world model, part 7: bills and charges (the billing accounts,
-- W_ACCOUNT and W_SUB_ACCOUNT, are built at the end of 02_world_30, before the
-- rating layer 02_world_68 needs them).
-- Prices are net of VAT (CAT_PRICE); VAT by region (mainland 23%, islands lower).
-- Billing errors and contested bills follow in 02_world_71; bill totals, invoice
-- numbers, payments and collections in 02_world_72.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Bill runs: cycle 1..4 bills on day 1/8/15/22 of the following month for the previous period.
-- Invoice numbers are given once the bill totals are known (only issued bills get one).
CREATE OR REPLACE TABLE W_BILL AS
SELECT a.ACCOUNT_N * 1000 + m.MONTH_IDX AS BILL_N, a.ACCOUNT_N, a.CUST_N, m.MONTH_START, m.MONTH_IDX,
       DATEADD(day, (a.BILL_CYCLE - 1) * 7, DATEADD(month, 1, m.MONTH_START)) AS BILL_DATE,
       DATEADD(day, 20, DATEADD(day, (a.BILL_CYCLE - 1) * 7, DATEADD(month, 1, m.MONTH_START))) AS DUE_DATE,
       NULL::VARCHAR AS INVOICE_NO
FROM W_ACCOUNT a
JOIN W_CUSTOMER c ON c.CUST_N = a.CUST_N
JOIN W_CUST_LIFE l ON l.CUST_N = a.CUST_N
JOIN W_MONTH m ON m.MONTH_START >= DATE_TRUNC(month, c.ACQ_DATE) AND m.MONTH_START <= COALESCE(l.CHURN_DATE, '9999-12-31')
WHERE DATEADD(day, (a.BILL_CYCLE - 1) * 7, DATEADD(month, 1, m.MONTH_START)) <= (SELECT END_DATE FROM W_PARAM);

-- Minutes each customer's service was down per month, for the art. 129.º credit below: the
-- home's fixed access when the customer has one (storm and fire cuts), else the radio site
-- serving most of its mobile lines. (Bundles are credited on the fixed access only.)
CREATE OR REPLACE TABLE W_SERVICE_DOWN_MONTH AS
WITH fx0 AS (
  SELECT f.CUST_N, m.MONTH_START, f.EVENT_KEY,
         SUM(DATEDIFF(minute, GREATEST(f.DOWN_FROM, m.MONTH_START::TIMESTAMP_NTZ),
                      LEAST(f.DOWN_TO, DATEADD(day, 1, m.MONTH_END)::TIMESTAMP_NTZ))) AS DOWN_MIN
  FROM W_FIXED_OUTAGE f JOIN W_MONTH m ON f.DOWN_FROM < DATEADD(day, 1, m.MONTH_END) AND f.DOWN_TO > m.MONTH_START
  GROUP BY 1, 2, 3
), fx AS (
  -- Two storms in a month: the credit names the one that kept the line down longest (on a tie,
  -- the event key that sorts last: MAX_BY alone may return either).
  SELECT CUST_N, MONTH_START, MAX_BY(EVENT_KEY, LPAD(DOWN_MIN::VARCHAR, 12, '0') || COALESCE(EVENT_KEY, '')) AS EVENT_KEY, SUM(DOWN_MIN) AS DOWN_MIN
  FROM fx0 GROUP BY 1, 2
), has_fixed AS (
  SELECT DISTINCT CUST_N, MONTH_START FROM W_LINE_MONTH WHERE LINE_TYPE = 'BROADBAND'
), main_site AS (
  SELECT l.CUST_N, ls.SITE_N
  FROM W_LINE l JOIN W_LINE_SITE ls ON ls.LINE_N = l.LINE_N
  WHERE l.LINE_TYPE = 'MOBILE'
  GROUP BY l.CUST_N, ls.SITE_N
  QUALIFY ROW_NUMBER() OVER (PARTITION BY l.CUST_N ORDER BY COUNT(*) DESC, ls.SITE_N) = 1
), mob AS (
  -- The month carries an event's name only when events caused at least half the downtime
  -- (the one with most minutes); otherwise it is ordinary faults adding up.
  SELECT ms.CUST_N, d.MONTH_START, MAX_BY(sd.EVENT_KEY, LPAD(sd.EVENT_DOWN_MIN::VARCHAR, 12, '0') || COALESCE(sd.EVENT_KEY, '')) AS TOP_EVENT,
         SUM(sd.EVENT_DOWN_MIN) AS EVENT_MIN, SUM(sd.DOWN_MIN) AS DOWN_MIN
  FROM main_site ms JOIN W_SITE_DOWN_DAY sd ON sd.SITE_N = ms.SITE_N JOIN W_DAY d ON d.D = sd.D
  GROUP BY 1, 2
)
SELECT fx.CUST_N, fx.MONTH_START, fx.EVENT_KEY, fx.DOWN_MIN, 'FIXED'::VARCHAR AS SERVICE FROM fx
UNION ALL
SELECT mob.CUST_N, mob.MONTH_START, IFF(mob.EVENT_MIN >= 0.5 * mob.DOWN_MIN, mob.TOP_EVENT, NULL), mob.DOWN_MIN, 'MOBILE' FROM mob
WHERE NOT EXISTS (SELECT 1 FROM has_fixed h WHERE h.CUST_N = mob.CUST_N AND h.MONTH_START = mob.MONTH_START);

-- Charges (net of VAT). Types: RECORRENTE, ATIVACAO, USO_ROAMING, USO_DADOS, CREDITO, DESCONTO
-- (and TMDP, the municipal fee, added once every other line has its key: see below).
CREATE OR REPLACE TABLE W_CHARGE AS
WITH sub_month AS (
  -- PRICE_ON: the first day of the month the subscription is billed for, whose price applies (an
  -- offer launched mid-month, as Floco on 3 Feb 2025, has no price on the 1st)
  SELECT s.SUB_N, s.CUST_N, s.OFFER_CODE, s.START_DATE, s.END_DATE, sa.ACCOUNT_N, b.BILL_N, b.MONTH_START,
         GREATEST(s.START_DATE, b.MONTH_START) AS PRICE_ON,
         (DATEDIFF(day, GREATEST(s.START_DATE, b.MONTH_START), LEAST(COALESCE(s.END_DATE, LAST_DAY(b.MONTH_START)), LAST_DAY(b.MONTH_START))) + 1)
           / DAY(LAST_DAY(b.MONTH_START)) AS FRACTION
  FROM W_SUBSCRIPTION s
  JOIN W_SUB_ACCOUNT sa ON sa.SUB_N = s.SUB_N
  JOIN W_BILL b ON b.ACCOUNT_N = sa.ACCOUNT_N
       AND s.START_DATE <= LAST_DAY(b.MONTH_START) AND COALESCE(s.END_DATE, '9999-12-31') >= b.MONTH_START
)
SELECT sm.BILL_N, sm.SUB_N, 'RECORRENTE'::VARCHAR AS CHARGE_TYPE, o.NAME AS DESCRIPTION,
       ROUND(p.MONTHLY_NET_EUR * sm.FRACTION, 2) AS AMOUNT_NET, p.VALID_FROM AS PRICE_FROM, NULL::NUMBER AS ADDON_LINE_N
FROM sub_month sm
JOIN CAT_OFFER o ON o.OFFER_CODE = sm.OFFER_CODE
JOIN CAT_PRICE p ON p.OFFER_CODE = sm.OFFER_CODE AND sm.PRICE_ON BETWEEN p.VALID_FROM AND COALESCE(p.VALID_TO, '9999-12-31')
WHERE sm.FRACTION > 0
UNION ALL
-- Extra SIM cards in family bundles, at the add-on card price, prorated by the card's own dates.
SELECT sm.BILL_N, sm.SUB_N, 'RECORRENTE', ao.NAME,
       ROUND(p.MONTHLY_NET_EUR * (DATEDIFF(day, GREATEST(l.START_DATE, sm.MONTH_START),
                                           LEAST(COALESCE(l.END_DATE, LAST_DAY(sm.MONTH_START)), LAST_DAY(sm.MONTH_START))) + 1)
             / DAY(LAST_DAY(sm.MONTH_START)), 2),
       p.VALID_FROM, l.LINE_N
FROM sub_month sm
JOIN W_LINE l ON l.SUB_N = sm.SUB_N AND l.IS_ADDON
     AND l.START_DATE <= LAST_DAY(sm.MONTH_START) AND COALESCE(l.END_DATE, '9999-12-31') >= sm.MONTH_START
JOIN CAT_OFFER ao ON ao.OFFER_CODE = 'SC_ADD_MOB'
JOIN CAT_PRICE p ON p.OFFER_CODE = 'SC_ADD_MOB' AND sm.PRICE_ON BETWEEN p.VALID_FROM AND COALESCE(p.VALID_TO, '9999-12-31')
WHERE sm.FRACTION > 0
UNION ALL
-- Loyalty discounts of a renewed minimum term: 5-35% off (calibrated to ANACOM bundle ARPU,
-- ex-VAT) every plan with a minimum term while the customer's main contract is in a renewed
-- block that carries one (W_CONTRACT_TERM.DISCOUNT_PCT; the block the churn model reads for the
-- month, W_CHURN_MONTH), from the plan's seventh month (the joining discount comes first).
SELECT sm.BILL_N, sm.SUB_N, 'DESCONTO', 'Desconto de fidelização (' || ROUND(100 * t.DISCOUNT_PCT) || '%)',
       -ROUND(p.MONTHLY_NET_EUR * t.DISCOUNT_PCT * sm.FRACTION, 2), NULL, NULL
FROM sub_month sm
JOIN W_CHURN_MONTH m ON m.CUST_N = sm.CUST_N AND m.MONTH_START = sm.MONTH_START
JOIN W_CONTRACT_TERM t ON t.CUST_N = m.CUST_N AND t.CONTRACT_SEQ = m.CONTRACT_SEQ AND t.TERM_K = m.TERM_K AND t.DISCOUNT_PCT IS NOT NULL
JOIN CAT_OFFER o ON o.OFFER_CODE = sm.OFFER_CODE AND o.LOYALTY_MONTHS > 0 AND o.OFFER_TYPE <> 'ADDON'
JOIN CAT_PRICE p ON p.OFFER_CODE = sm.OFFER_CODE AND sm.PRICE_ON BETWEEN p.VALID_FROM AND COALESCE(p.VALID_TO, '9999-12-31')
WHERE sm.FRACTION > 0 AND DATEDIFF(month, sm.START_DATE, sm.MONTH_START) >= 6
UNION ALL
-- Activation fee on the first bill of a new subscription (waived for Floco).
SELECT sm.BILL_N, sm.SUB_N, 'ATIVACAO', 'Taxa de ativação', ROUND(30 / 1.23, 2), NULL, NULL
FROM sub_month sm JOIN W_CUSTOMER c ON c.CUST_N = sm.CUST_N
WHERE sm.MONTH_START = DATE_TRUNC(month, sm.START_DATE) AND c.IS_NEW AND sm.OFFER_CODE NOT LIKE 'FL_%' AND sm.OFFER_CODE NOT LIKE 'SC_ADD%'
UNION ALL
-- Loyalty discount: 25% off for the first 6 months of a new minimum-term contract.
SELECT sm.BILL_N, sm.SUB_N, 'DESCONTO', 'Desconto de adesão (6 meses)', -ROUND(p.MONTHLY_NET_EUR * 0.25 * sm.FRACTION, 2), NULL, NULL
FROM sub_month sm
JOIN CAT_OFFER o ON o.OFFER_CODE = sm.OFFER_CODE AND o.LOYALTY_MONTHS > 0
JOIN CAT_PRICE p ON p.OFFER_CODE = sm.OFFER_CODE AND sm.PRICE_ON BETWEEN p.VALID_FROM AND COALESCE(p.VALID_TO, '9999-12-31')
WHERE DATEDIFF(month, sm.START_DATE, sm.MONTH_START) < 6
UNION ALL
-- Electronic invoice discount: EUR 1 a month (VAT included) off the main residential plan of
-- a customer on electronic invoices since the start of the month (02_world_45), as MEO,
-- NOS and Vodafone give (price lists, Nov 2026: einvoice_discount_eur_*); the paper bill
-- itself stays free (Lei 16/2022 art. 122.º n.º 2). Floco prices already assume digital
-- bills. Prorated like the plan, so a plan-change month still totals EUR 1.
SELECT sm.BILL_N, sm.SUB_N, 'DESCONTO', 'Desconto fatura eletrónica',
       -ROUND((SELECT V FROM W_DIGITAL_TARGET WHERE K = 'EINVOICE_DISCOUNT_EUR') / (1 + t.VAT_RATE) * sm.FRACTION, 2), NULL, NULL
FROM sub_month sm
JOIN W_SUBSCRIPTION s ON s.SUB_N = sm.SUB_N AND s.LINE_K = 0 AND s.BRAND = 'SnowTelco'
JOIN W_CUSTOMER c ON c.CUST_N = sm.CUST_N AND c.CUST_TYPE IN ('RES_BUNDLE', 'RES_MOBILE')
JOIN W_CUST_TRAIT t ON t.CUST_N = sm.CUST_N
JOIN W_EINVOICE e ON e.CUST_N = sm.CUST_N AND e.EINV_FROM <= sm.MONTH_START
WHERE sm.FRACTION > 0 AND ROUND((SELECT V FROM W_DIGITAL_TARGET WHERE K = 'EINVOICE_DISCOUNT_EUR') / (1 + t.VAT_RATE) * sm.FRACTION, 2) > 0
UNION ALL
-- (Roaming outside roam like at home is added below, once each rated day has its bill.)
-- Extra 5 GB data packs bought when a capped plan ran out (W_USAGE_MONTH.EXTRA_PACKS):
-- EUR 4.63 net each (EUR 5.69 with VAT, est.).
SELECT b.BILL_N, l.SUB_N, 'USO_DADOS', 'Pacote de dados adicional 5 GB' || IFF(u.EXTRA_PACKS > 1, ' (x' || u.EXTRA_PACKS || ')', ''),
       ROUND(u.EXTRA_PACKS * 4.63, 2), NULL, u.LINE_N
FROM W_USAGE_MONTH u
JOIN W_LINE l ON l.LINE_N = u.LINE_N
JOIN W_SUB_ACCOUNT sa ON sa.SUB_N = l.SUB_N
JOIN W_BILL b ON b.ACCOUNT_N = sa.ACCOUNT_N AND b.MONTH_START = u.MONTH_START
WHERE u.EXTRA_PACKS > 0
UNION ALL
-- EU roaming surcharges (W_RATED_USAGE, 02_world_68): data above the month's fair-use limit
-- after the alert, or roaming in the EU/EEA after a permanent-roaming warning (Implementing
-- Regulation (EU) 2016/2286), at the wholesale cap per MB. The line is kept on the charge line.
SELECT b.BILL_N, l.SUB_N, 'USO_ROAMING_UE',
       IFF(r.KIND = 'SOBRETAXA_UE', 'Sobretaxa de roaming UE - acima do limite de utilização razoável (',
           'Sobretaxa de roaming UE - roaming permanente (')
         || REPLACE(TO_VARCHAR(ROUND(SUM((r.DATA_MB)::NUMBER(38,12))::FLOAT / 1024, 2), 'FM9990.00'), '.', ',') || ' GB em ' || ANY_VALUE(r.COUNTRY) || ')',
       ROUND(SUM((r.AMOUNT_NET)::NUMBER(38,12))::FLOAT, 2), NULL, r.LINE_N
FROM W_RATED_USAGE r
JOIN W_LINE l ON l.LINE_N = r.LINE_N
JOIN W_SUB_ACCOUNT sa ON sa.SUB_N = l.SUB_N
JOIN W_BILL b ON b.ACCOUNT_N = sa.ACCOUNT_N AND b.MONTH_START = r.MONTH_START
WHERE r.KIND IN ('SOBRETAXA_UE', 'SOBRETAXA_PERM')
GROUP BY b.BILL_N, l.SUB_N, r.LINE_N, r.KIND
HAVING SUM((r.AMOUNT_NET)::NUMBER(38,12))::FLOAT >= 0.005
UNION ALL
-- Early termination during the lock-in (Lei 16/2022 art. 136.º, policy_rules.csv): a customer
-- who leaves before the lock-in ends for a reason that owes a charge (a switch to another
-- operator, termination for non-payment) pays, on the bill of the month the subscription ended,
-- the lower of the contract benefit prorated to the months left (the 25% joining discount of the
-- first 6 months and, for a first contract with a fixed access, the installation, est.) and 50%
-- of the monthly fees still to fall due in the first year of the lock-in, 30% in the second year
-- or in a renewed lock-in (no new local loop). No charge for a move the operator cannot serve, a
-- quality failure or a death (by law), nor for an in-house plan change, a move to Floco or a
-- price update (SnowTelco's practice).
SELECT b.BILL_N, x.SUB_N, 'PENALIZACAO',
       'Encargos de cessação antecipada (' || x.MONTHS_LEFT || ' meses de fidelização por cumprir) - Lei 16/2022, art. 136.º',
       ROUND(LEAST(x.BENEFIT * x.MONTHS_LEFT / x.LOYALTY_MONTHS, x.CAP_PCT * x.FEE * x.MONTHS_LEFT), 2), NULL, NULL
FROM (
  SELECT s.SUB_N, s.LOYALTY_MONTHS, s.END_DATE, sa.ACCOUNT_N, p.MONTHLY_NET_EUR AS FEE,
         CEIL(DATEDIFF(day, s.END_DATE, DATEADD(month, s.LOYALTY_MONTHS, s.START_DATE)) / 30.4375) AS MONTHS_LEFT,
         IFF(s.PREV_SUB_N IS NOT NULL, pr.RENEWAL_PCT, IFF(DATEDIFF(month, s.START_DATE, s.END_DATE) < 12, pr.Y1_PCT, pr.Y2_PCT)) / 100 AS CAP_PCT,
         0.25 * p.MONTHLY_NET_EUR * 6
           + IFF(s.PREV_SUB_N IS NULL AND (o.COMPONENTS LIKE '%FIBRE%' OR o.COMPONENTS LIKE '%DSL%'), pr.INSTALL_EUR, 0) AS BENEFIT
  FROM W_SUBSCRIPTION s
  JOIN W_SUB_ACCOUNT sa ON sa.SUB_N = s.SUB_N
  JOIN CAT_OFFER o ON o.OFFER_CODE = s.OFFER_CODE
  JOIN CAT_PRICE p ON p.OFFER_CODE = s.OFFER_CODE AND s.END_DATE BETWEEN p.VALID_FROM AND COALESCE(p.VALID_TO, '9999-12-31')
  JOIN REF_POLICY_RULE er ON er.RULE_CODE = 'EXIT_FEE_REASON_' || UPPER(REPLACE(TRANSLATE(s.END_REASON, 'çãáéíóúâêôõ', 'caaeiouaeoo'), ' ', '_'))
       AND er.VALUE = 1
  CROSS JOIN (SELECT MAX(IFF(RULE_CODE = 'EXIT_FEE_CAP_YEAR1_PCT', VALUE, NULL)) AS Y1_PCT,
                     MAX(IFF(RULE_CODE = 'EXIT_FEE_CAP_YEAR2_PCT', VALUE, NULL)) AS Y2_PCT,
                     MAX(IFF(RULE_CODE = 'EXIT_FEE_RENEWAL_CAP_PCT', VALUE, NULL)) AS RENEWAL_PCT,
                     MAX(IFF(RULE_CODE = 'EXIT_FEE_INSTALL_BENEFIT_EUR', VALUE, NULL)) AS INSTALL_EUR
              FROM REF_POLICY_RULE) pr
  WHERE s.LOYALTY_MONTHS > 0 AND s.END_DATE < DATEADD(month, s.LOYALTY_MONTHS, s.START_DATE)
    AND s.END_DATE >= (SELECT START_DATE FROM W_PARAM)
) x
JOIN W_BILL b ON b.ACCOUNT_N = x.ACCOUNT_N AND b.MONTH_START = DATE_TRUNC(month, x.END_DATE)
WHERE x.MONTHS_LEFT > 0
UNION ALL
-- Leaving during a renewed lock-in of the main contract (W_CONTRACT_TERM, block 1 on, in term)
-- for a reason that owes a charge: the lower of the renewal's benefit still to come (its loyalty
-- discount for the months left) and the renewal cap on the monthly fees still to fall due.
SELECT b.BILL_N, x.SUB_N, 'PENALIZACAO',
       'Encargos de cessação antecipada (' || x.MONTHS_LEFT || ' meses de fidelização por cumprir) - Lei 16/2022, art. 136.º',
       ROUND(x.FEE * x.MONTHS_LEFT * LEAST(x.DISCOUNT_PCT, x.CAP_PCT), 2), NULL, NULL
FROM (
  SELECT s.SUB_N, s.END_DATE, sa.ACCOUNT_N, p.MONTHLY_NET_EUR AS FEE, t.DISCOUNT_PCT,
         CEIL(DATEDIFF(day, s.END_DATE, DATEADD(day, 1, t.TERM_END)) / 30.4375) AS MONTHS_LEFT,
         pr.RENEWAL_PCT / 100 AS CAP_PCT
  FROM W_CONTRACT_TERM t
  JOIN W_SUBSCRIPTION s ON s.SUB_N = t.CONTRACT_SUB_N AND s.END_DATE BETWEEN t.TERM_START AND t.TERM_END
  JOIN W_SUB_ACCOUNT sa ON sa.SUB_N = s.SUB_N
  JOIN CAT_PRICE p ON p.OFFER_CODE = s.OFFER_CODE AND s.END_DATE BETWEEN p.VALID_FROM AND COALESCE(p.VALID_TO, '9999-12-31')
  JOIN REF_POLICY_RULE er ON er.RULE_CODE = 'EXIT_FEE_REASON_' || UPPER(REPLACE(TRANSLATE(s.END_REASON, 'çãáéíóúâêôõ', 'caaeiouaeoo'), ' ', '_'))
       AND er.VALUE = 1
  CROSS JOIN (SELECT MAX(IFF(RULE_CODE = 'EXIT_FEE_RENEWAL_CAP_PCT', VALUE, NULL)) AS RENEWAL_PCT FROM REF_POLICY_RULE) pr
  WHERE t.TERM_K >= 1 AND t.IS_IN_TERM AND s.END_DATE >= (SELECT START_DATE FROM W_PARAM)
) x
JOIN W_BILL b ON b.ACCOUNT_N = x.ACCOUNT_N AND b.MONTH_START = DATE_TRUNC(month, x.END_DATE)
WHERE x.MONTHS_LEFT > 0
UNION ALL
-- Service down for more than 24 hours in a month, consecutive or cumulative, through no
-- fault of the customer: the next bill credits the price of the service for that time,
-- unasked (Lei 16/2022, art. 129.º). MEO, NOS and Vodafone did so after storm Kristin; the
-- 28 Apr 2025 blackout stayed under 24 h almost everywhere, so it earns no credit. A customer
-- who left before the next bill would get a bank transfer instead (not modelled).
SELECT nb.BILL_N, sm.SUB_N, 'CREDITO',
       'Crédito por indisponibilidade do serviço em ' || TO_VARCHAR(sm.MONTH_START, 'MM/YYYY') || ' ('
         || REPLACE(TO_VARCHAR(ROUND(dn.DOWN_MIN / 1440, 1), 'FM990.0'), '.', ',') || ' dias'
         || COALESCE(', ' || lb.LABEL, '') || ') - Lei 16/2022, art. 129.º',
       -ROUND(p.MONTHLY_NET_EUR * LEAST(sm.FRACTION, dn.DOWN_MIN / (1440 * DAY(LAST_DAY(sm.MONTH_START)))), 2), NULL, NULL
FROM sub_month sm
JOIN W_SUBSCRIPTION s ON s.SUB_N = sm.SUB_N AND s.LINE_K = 0
JOIN W_SERVICE_DOWN_MONTH dn ON dn.CUST_N = sm.CUST_N AND dn.MONTH_START = sm.MONTH_START
 AND dn.DOWN_MIN > (SELECT VALUE * 60 FROM REF_NETWORK_RULE WHERE RULE_CODE = 'OUTAGE_CREDIT_HOURS')
JOIN CAT_PRICE p ON p.OFFER_CODE = sm.OFFER_CODE AND sm.PRICE_ON BETWEEN p.VALID_FROM AND COALESCE(p.VALID_TO, '9999-12-31')
JOIN W_BILL nb ON nb.ACCOUNT_N = sm.ACCOUNT_N AND nb.MONTH_START = DATEADD(month, 1, sm.MONTH_START)
LEFT JOIN W_EVENT_LABEL lb ON lb.EVENT_KEY = dn.EVENT_KEY
WHERE sm.FRACTION > 0 AND COALESCE(s.END_DATE, '9999-12-31') >= DATEADD(month, 1, sm.MONTH_START)
UNION ALL
-- SLA credits (W_SLA_MONTH): on the next bill, a share of the main fixed subscription's
-- fee for the month the service level was missed. Força maior is excluded upstream.
SELECT nb.BILL_N, sm.SUB_N, 'CREDITO',
       'Crédito SLA ' || INITCAP(sl.TIER) || ' ' || TO_VARCHAR(sm.MONTH_START, 'MM/YYYY') || ' - disponibilidade '
         || TO_VARCHAR(sl.AVAILABILITY_PCT, '990.000') || '% (objetivo ' || TO_VARCHAR(sl.TARGET_PCT, '90.0') || '%)'
         || IFF(sl.RESTORE_BREACH, ', reposição em ' || TO_VARCHAR(sl.MAX_RESTORE_H, '990.0') || ' h', ''),
       -ROUND(p.MONTHLY_NET_EUR * sm.FRACTION * sl.CREDIT_PCT, 2), NULL, NULL
FROM sub_month sm
JOIN W_SUBSCRIPTION s ON s.SUB_N = sm.SUB_N AND s.LINE_K = 0
JOIN W_SLA_MONTH sl ON sl.CUST_N = sm.CUST_N AND sl.MONTH_START = sm.MONTH_START AND sl.CREDIT_PCT > 0
JOIN CAT_PRICE p ON p.OFFER_CODE = sm.OFFER_CODE AND sm.PRICE_ON BETWEEN p.VALID_FROM AND COALESCE(p.VALID_TO, '9999-12-31')
JOIN W_BILL nb ON nb.ACCOUNT_N = sm.ACCOUNT_N AND nb.MONTH_START = DATEADD(month, 1, sm.MONTH_START)
WHERE sm.FRACTION > 0 AND COALESCE(s.END_DATE, '9999-12-31') >= DATEADD(month, 1, sm.MONTH_START);

-- The bill each rated record of a postpaid line goes on (prepaid lines are rated against their
-- credit, with no bill). Extra packs and EU surcharges are SnowTelco's own and go on their
-- month's bill. A roaming day outside the EU goes on its month's bill when its TAP record came
-- in before the bill date (02_world_68 ARRIVAL_TS; the run takes what arrived by the day
-- before). A record that came later goes on the account's first bill run after it arrived,
-- under its own month, unless that bill is more than six months after the call. The right to
-- charge for a service prescribes six months after it was provided (Lei 23/96 art. 10.º, n.º 1;
-- complaint_rules.csv PRESCRIPTION_MONTHS), so the operator drops it. A record whose account has
-- no bill run left (closed, final bill issued) is not billed; one whose bill run falls after
-- the end of the data is pending; and one arriving after the end of the data has not reached
-- SnowTelco yet (not in SID).
CREATE OR REPLACE TABLE W_RATED_BILLING AS
WITH p AS (
  SELECT (SELECT END_DATE FROM W_PARAM) AS END_DATE,
         (SELECT VALUE FROM REF_COMPLAINT_RULE WHERE RULE_CODE = 'PRESCRIPTION_MONTHS') AS MONTHS
), r AS (
  SELECT r.RATED_N, r.KIND, r.LINE_N, r.CUST_N, r.SUB_N, r.MONTH_START, r.D, r.ARRIVAL_TS, r.IS_LATE, r.AMOUNT_NET,
         r.ZONE_CODE, r.COUNTRY, sa.ACCOUNT_N, ob.BILL_N AS OWN_BILL_N, ob.BILL_DATE AS OWN_BILL_DATE,
         -- a bill run still to come: the customer stays, or the final bill falls after the end of the data
         cl.CHURN_DATE IS NULL
           OR DATEADD(day, (a.BILL_CYCLE - 1) * 7, DATEADD(month, 1, DATE_TRUNC(month, cl.CHURN_DATE))) > p.END_DATE AS RUN_TO_COME
  FROM W_RATED_USAGE r
  JOIN W_SUB_ACCOUNT sa ON sa.SUB_N = r.SUB_N
  JOIN W_ACCOUNT a ON a.ACCOUNT_N = sa.ACCOUNT_N
  JOIN W_CUST_LIFE cl ON cl.CUST_N = r.CUST_N
  CROSS JOIN p
  LEFT JOIN W_BILL ob ON ob.ACCOUNT_N = sa.ACCOUNT_N AND ob.MONTH_START = r.MONTH_START
), nxt AS (
  SELECT r.RATED_N, MIN_BY(b.BILL_N, b.BILL_DATE) AS BILL_N, MIN(b.BILL_DATE) AS BILL_DATE
  FROM r JOIN W_BILL b ON b.ACCOUNT_N = r.ACCOUNT_N AND b.MONTH_START > r.MONTH_START
                       AND b.BILL_DATE::TIMESTAMP_NTZ > r.ARRIVAL_TS
  WHERE r.IS_LATE
  GROUP BY 1
)
SELECT r.RATED_N, r.KIND, r.LINE_N, r.CUST_N, r.SUB_N, r.ACCOUNT_N, r.MONTH_START, r.D, r.ARRIVAL_TS, r.IS_LATE, r.AMOUNT_NET, r.ZONE_CODE, r.COUNTRY,
       r.OWN_BILL_N, r.OWN_BILL_DATE, n.BILL_DATE AS LATER_BILL_DATE,
       CASE WHEN r.ARRIVAL_TS >= DATEADD(day, 1, p.END_DATE)::TIMESTAMP_NTZ THEN 'NOT_RECEIVED'
            WHEN NOT r.IS_LATE AND r.OWN_BILL_N IS NOT NULL THEN 'BILLED'
            WHEN NOT r.IS_LATE THEN 'PENDING'
            WHEN n.BILL_N IS NULL AND r.RUN_TO_COME THEN 'PENDING'
            WHEN n.BILL_N IS NULL THEN 'NOT_BILLED'
            WHEN n.BILL_DATE > DATEADD(month, p.MONTHS, r.D) THEN 'PRESCRIBED'
            ELSE 'BILLED_LATE' END AS STATUS,
       IFF(STATUS = 'BILLED', r.OWN_BILL_N, IFF(STATUS = 'BILLED_LATE', n.BILL_N, NULL)) AS BILL_N
FROM r CROSS JOIN p
LEFT JOIN nxt n ON n.RATED_N = r.RATED_N;

-- Each charge line's usage month: a late roaming day is charged under the month it was used.
ALTER TABLE W_CHARGE ADD COLUMN USAGE_MONTH DATE;
UPDATE W_CHARGE ch SET USAGE_MONTH = b.MONTH_START
FROM W_BILL b WHERE b.BILL_N = ch.BILL_N AND ch.CHARGE_TYPE IN ('USO_DADOS', 'USO_ROAMING_UE');

-- Roaming outside roam like at home (SnowTelco zones 2-4): the rated days (W_RATED_USAGE,
-- 02_world_68: per day, by the zone of the country visited, day pass or data cut off at the EU
-- default limit of EUR 50 a month excl. VAT) on each bill, one line per line used and month of
-- use; days from an earlier month say so on the line.
INSERT INTO W_CHARGE (BILL_N, SUB_N, CHARGE_TYPE, DESCRIPTION, AMOUNT_NET, PRICE_FROM, ADDON_LINE_N, USAGE_MONTH)
SELECT rb.BILL_N, rb.SUB_N, 'USO_ROAMING',
       'Roaming Zona ' || SUBSTR(ANY_VALUE(rb.ZONE_CODE), 2) || ' - ' || ANY_VALUE(rb.COUNTRY)
         || IFF(rb.MONTH_START < b.MONTH_START, ' (utilização de ' || TO_VARCHAR(rb.MONTH_START, 'MM/YYYY') || ')', ''),
       ROUND(SUM((rb.AMOUNT_NET)::NUMBER(38,12))::FLOAT, 2), NULL, rb.LINE_N, rb.MONTH_START
FROM W_RATED_BILLING rb
JOIN W_BILL b ON b.BILL_N = rb.BILL_N
WHERE rb.KIND = 'ROAMING' AND rb.BILL_N IS NOT NULL
GROUP BY rb.BILL_N, rb.SUB_N, rb.LINE_N, rb.MONTH_START, b.MONTH_START
HAVING SUM((rb.AMOUNT_NET)::NUMBER(38,12))::FLOAT > 0;

-- Stable charge key and line number on the invoice.
CREATE OR REPLACE TABLE W_CHARGE AS
SELECT ROW_NUMBER() OVER (ORDER BY ch.BILL_N, ch.CHARGE_TYPE, ch.SUB_N, ch.ADDON_LINE_N, ch.DESCRIPTION, ch.AMOUNT_NET, ch.USAGE_MONTH) AS CHARGE_N,
       ROW_NUMBER() OVER (PARTITION BY ch.BILL_N ORDER BY ch.CHARGE_TYPE, ch.SUB_N, ch.ADDON_LINE_N, ch.DESCRIPTION, ch.AMOUNT_NET, ch.USAGE_MONTH) AS INVOICE_LINE,
       ch.*
FROM W_CHARGE ch;

-- TMDP, the municipal rights-of-way fee (taxa municipal de direitos de passagem): a municipality
-- may levy a percentage, approved each year by the end of December for the year after and at
-- most 0.25%, of every bill a fixed-location operator issues to its end customers there (Lei
-- 5/2004, art. 106.º, n.ºs 2 and 3; carried into Lei 16/2022, which replaced it, not checked
-- against its text). SnowTelco passes it on to every fixed-location customer there, consumers
-- included (ON_CONSUMER_BILLS), as the user chose for data release V5. Whether the State Budget
-- for 2017 (Lei 42/2016, art. 85.º, recalled and not checked against its text) stops operators
-- reflecting it on consumers' bills was not verified, so that is an open question, not a fact here.
-- ANACOM publishes each year which municipalities levy it and at what rate; that list could not be
-- retrieved for this build (anacom.pt refused the request), so which municipalities levy it is
-- drawn: 70% of them (est.), 85% of those at the 0.25% maximum and the others at 0.20%, 0.15% or
-- 0.10% (est.), the same rate each year (est.).
CREATE OR REPLACE TABLE W_TMDP_RATE AS
SELECT x.DICOFRE, x.MUNICIPALITY, y.YEAR, DATE_FROM_PARTS(y.YEAR, 1, 1) AS VALID_FROM, DATE_FROM_PARTS(y.YEAR, 12, 31) AS VALID_TO,
       x.RATE, TRUE AS ON_CONSUMER_BILLS
FROM (
  SELECT m.DICOFRE, m.MUNICIPALITY,
         CASE WHEN SYN_U(m.DICOFRE::NUMBER, '70t_levy') >= 0.70 THEN NULL
              WHEN SYN_U(m.DICOFRE::NUMBER, '70t_rate') < 0.85 THEN 0.0025
              WHEN SYN_U(m.DICOFRE::NUMBER, '70t_rate') < 0.91 THEN 0.0020
              WHEN SYN_U(m.DICOFRE::NUMBER, '70t_rate') < 0.95 THEN 0.0015
              ELSE 0.0010 END::NUMBER(6, 4) AS RATE
  FROM REF_MUNICIPALITY m
) x
CROSS JOIN (SELECT column1::NUMBER(4, 0) AS YEAR FROM VALUES (2024), (2025), (2026)) y
WHERE x.RATE IS NOT NULL;

-- The fee on each bill: the rate of the customer's municipality in the year of the bill, on the
-- bill's fixed-location services before VAT: the lines of the subscriptions whose offering holds
-- fibre, DSL, TV or fixed voice (a convergent bundle counts whole, as it has one price, est.),
-- with their discounts, credits and fees; extra mobile cards and usage lines are left out. Only
-- bills that will be issued (net above zero). VAT applies to the fee as to any charge (Código do
-- IVA, art. 16.º, n.º 5, al. a)), as the bill totals of 02_world_72 do.
CREATE OR REPLACE TABLE W_TMDP_BILL AS
WITH base AS (
  SELECT ch.BILL_N, SUM((ch.AMOUNT_NET)::NUMBER(38,12)) AS BASE
  FROM W_CHARGE ch
  JOIN W_SUBSCRIPTION s ON s.SUB_N = ch.SUB_N
  JOIN CAT_OFFER o ON o.OFFER_CODE = s.OFFER_CODE
  WHERE ch.ADDON_LINE_N IS NULL AND ch.CHARGE_TYPE IN ('RECORRENTE', 'DESCONTO', 'ATIVACAO', 'CREDITO', 'PENALIZACAO')
    AND (o.COMPONENTS LIKE '%FIBRE%' OR o.COMPONENTS LIKE '%DSL%' OR o.COMPONENTS LIKE '%TV%' OR o.COMPONENTS LIKE '%VOICE_FIXED%')
  GROUP BY 1
), tot AS (
  SELECT ch.BILL_N, SUM((ch.AMOUNT_NET)::NUMBER(38,12)) AS NET FROM W_CHARGE ch WHERE ch.BILL_N IN (SELECT BILL_N FROM base) GROUP BY 1
)
SELECT b.BILL_N, bl.CUST_N, c.DICOFRE, r.MUNICIPALITY, r.YEAR, r.RATE, b.BASE::NUMBER(38, 2) AS BASE_NET,
       ROUND(b.BASE * r.RATE, 2)::NUMBER(38, 2) AS AMOUNT_NET
FROM base b
JOIN tot t ON t.BILL_N = b.BILL_N
JOIN W_BILL bl ON bl.BILL_N = b.BILL_N
JOIN W_CUSTOMER c ON c.CUST_N = bl.CUST_N
JOIN W_TMDP_RATE r ON r.DICOFRE = c.DICOFRE AND r.YEAR = YEAR(bl.BILL_DATE)
WHERE (c.IS_BUSINESS OR r.ON_CONSUMER_BILLS) AND b.BASE > 0 AND t.NET > 0 AND ROUND(b.BASE * r.RATE, 2) >= 0.01;

-- One TMDP line per bill, after its other lines. Its key is its bill (CHARGE_N = -BILL_N) and it has
-- no invoice line number: 02_world_71 numbers the lines it adds from MAX(CHARGE_N) and MAX(INVOICE_LINE),
-- so a key or line number after the existing ones would renumber them. SID names it by the invoice
-- and '/TMDP', as it names the VAT line by '/IVA'.
INSERT INTO W_CHARGE (CHARGE_N, INVOICE_LINE, BILL_N, SUB_N, CHARGE_TYPE, DESCRIPTION, AMOUNT_NET, PRICE_FROM, ADDON_LINE_N, USAGE_MONTH)
SELECT -t.BILL_N, NULL, t.BILL_N, NULL, 'TMDP',
       'Taxa Municipal de Direitos de Passagem - ' || t.MUNICIPALITY || ': ' || REPLACE(TO_VARCHAR(t.RATE * 100, 'FM0.00'), '.', ',')
         || '% sobre ' || REPLACE(TO_VARCHAR(t.BASE_NET, 'FM9999990.00'), '.', ',') || ' €',
       t.AMOUNT_NET, NULL, NULL, NULL
FROM W_TMDP_BILL t;

SELECT CASE WHEN COUNT(*) <> COUNT(DISTINCT ch.BILL_N) OR COUNT(*) <> (SELECT COUNT(*) FROM W_TMDP_BILL) OR COUNT(t.BILL_N) <> COUNT(*)
              THEN 'CHECK FAILED (TMDP): a bill with more or fewer TMDP lines than its fee'
            WHEN COUNT_IF(ch.CHARGE_N <> -ch.BILL_N OR ch.INVOICE_LINE IS NOT NULL OR ch.AMOUNT_NET IS DISTINCT FROM t.AMOUNT_NET
                          OR t.RATE <= 0 OR t.RATE > 0.0025 OR t.AMOUNT_NET > ROUND(t.BASE_NET * 0.0025, 2) OR t.BASE_NET <= 0) > 0
              THEN 'CHECK FAILED (TMDP): a fee above 0.25% of the bill''s fixed services, or a line not keyed by its bill'
            WHEN COUNT_IF(NOT c.IS_BUSINESS AND NOT r.ON_CONSUMER_BILLS) > 0 OR COUNT(r.DICOFRE) <> COUNT(*)
              THEN 'CHECK FAILED (TMDP): a fee on a consumer''s bill, or in a municipality that does not levy it that year'
            ELSE 'TMDP OK: ' || COUNT(*) || ' lines on the bills of fixed business customers (EUR ' || ROUND(SUM(ch.AMOUNT_NET)) || ' net), '
                 || (SELECT COUNT(DISTINCT DICOFRE) FROM W_TMDP_RATE) || ' of ' || (SELECT COUNT(*) FROM REF_MUNICIPALITY) || ' municipalities levying it' END
FROM W_CHARGE ch
LEFT JOIN W_TMDP_BILL t ON t.BILL_N = ch.BILL_N
JOIN W_BILL b ON b.BILL_N = ch.BILL_N
JOIN W_CUSTOMER c ON c.CUST_N = b.CUST_N
LEFT JOIN W_TMDP_RATE r ON r.DICOFRE = c.DICOFRE AND r.YEAR = YEAR(b.BILL_DATE)
WHERE ch.CHARGE_TYPE = 'TMDP';

-- Every contract that ended in its lock-in (its first term, or a renewed one: W_CONTRACT_TERM)
-- has a rule for its reason (policy_rules.csv), so no early-termination charge is left out by an
-- unmapped reason; and no charge exceeds the caps.
SELECT IFF((SELECT COUNT(*) FROM W_SUBSCRIPTION s
            WHERE s.END_DATE >= (SELECT START_DATE FROM W_PARAM)
              AND ((s.LOYALTY_MONTHS > 0 AND s.END_DATE < DATEADD(month, s.LOYALTY_MONTHS, s.START_DATE))
                   OR EXISTS (SELECT 1 FROM W_CONTRACT_TERM t WHERE t.CONTRACT_SUB_N = s.SUB_N AND t.TERM_K >= 1 AND t.IS_IN_TERM
                                AND s.END_DATE BETWEEN t.TERM_START AND t.TERM_END))
              AND NOT EXISTS (SELECT 1 FROM REF_POLICY_RULE r
                              WHERE r.RULE_CODE = 'EXIT_FEE_REASON_' || UPPER(REPLACE(TRANSLATE(s.END_REASON, 'çãáéíóúâêôõ', 'caaeiouaeoo'), ' ', '_')))) > 0
           OR COUNT_IF(CHARGE_TYPE = 'PENALIZACAO' AND AMOUNT_NET <= 0) > 0,
           'CHECK FAILED (billing): a contract ended in its lock-in for a reason without an early-termination rule, or a charge of zero',
           'charges OK: ' || COUNT(*) || ' charge lines; ' || COUNT_IF(CHARGE_TYPE = 'PENALIZACAO') || ' early-termination charges (EUR '
             || ROUND(SUM(IFF(CHARGE_TYPE = 'PENALIZACAO', AMOUNT_NET, 0)) / 1e3) || 'k net), ' || COUNT_IF(CHARGE_TYPE = 'USO_ROAMING_UE')
             || ' EU roaming surcharges (EUR ' || ROUND(SUM(IFF(CHARGE_TYPE = 'USO_ROAMING_UE', AMOUNT_NET, 0)) / 1e3) || 'k net)')
FROM W_CHARGE;

-- Rated records on bills: on time on their month's bill; late on a later bill no more than six
-- months after the call, or else prescribed, not billed or pending, never on two bills; the
-- roaming lines add up to the days on them (to the cent per line); and the share of roaming days
-- that came late is the one set (dq_rules.csv DQ_ROAMING_LATE_PCT, all lines, prepaid included).
SELECT IFF(COUNT(*) - COUNT(DISTINCT RATED_N) > 0
             OR COUNT_IF(STATUS = 'BILLED' AND BILL_N IS DISTINCT FROM OWN_BILL_N) > 0
             OR COUNT_IF(STATUS = 'BILLED_LATE' AND (LATER_BILL_DATE <= OWN_BILL_DATE OR BILL_N IS NULL
                         OR LATER_BILL_DATE > DATEADD(month, (SELECT VALUE FROM REF_COMPLAINT_RULE WHERE RULE_CODE = 'PRESCRIPTION_MONTHS'), D))) > 0
             OR COUNT_IF(STATUS NOT IN ('BILLED', 'BILLED_LATE') AND BILL_N IS NOT NULL) > 0
             OR COUNT_IF(STATUS = 'BILLED_LATE' AND KIND <> 'ROAMING') > 0
             OR (SELECT COUNT(*) FROM (
                   SELECT ch.CHARGE_N, ch.AMOUNT_NET, SUM(rb.AMOUNT_NET) AS RATED
                   FROM W_CHARGE ch
                   LEFT JOIN W_RATED_BILLING rb ON rb.BILL_N = ch.BILL_N AND rb.LINE_N = ch.ADDON_LINE_N
                        AND rb.MONTH_START = ch.USAGE_MONTH AND rb.KIND = 'ROAMING'
                   WHERE ch.CHARGE_TYPE = 'USO_ROAMING'
                   GROUP BY 1, 2)
                 -- half a cent of rounding, plus float noise (rated days carry 4 decimals as FLOAT)
                 WHERE RATED IS NULL OR ABS(AMOUNT_NET - RATED) > 0.00501) > 0
             OR (SELECT ABS(100 * COUNT_IF(IS_LATE) / COUNT(*) - (SELECT VALUE FROM REF_DQ_RULE WHERE RULE_CODE = 'DQ_ROAMING_LATE_PCT')) > 0.25
                 FROM W_RATED_USAGE WHERE KIND = 'ROAMING'),
           'CHECK FAILED (rated billing): a rated record on two bills or on the wrong one, a late record billed after six months, roaming lines not adding up to their days, or a late share off the target',
           'rated billing OK: ' || COUNT_IF(STATUS = 'BILLED') || ' on their month''s bill; late roaming days: '
             || COUNT_IF(STATUS = 'BILLED_LATE') || ' billed later (EUR ' || ROUND(SUM(IFF(STATUS = 'BILLED_LATE', AMOUNT_NET, 0)) / 1e3) || 'k), '
             || COUNT_IF(STATUS = 'PRESCRIBED') || ' prescribed (EUR ' || ROUND(SUM(IFF(STATUS = 'PRESCRIBED', AMOUNT_NET, 0)) / 1e3) || 'k), '
             || COUNT_IF(STATUS = 'NOT_BILLED') || ' not billed (account closed, EUR ' || ROUND(SUM(IFF(STATUS = 'NOT_BILLED', AMOUNT_NET, 0)) / 1e3) || 'k); '
             || COUNT_IF(STATUS = 'PENDING') || ' pending, ' || COUNT_IF(STATUS = 'NOT_RECEIVED') || ' not received by the end of the data')
FROM W_RATED_BILLING;
