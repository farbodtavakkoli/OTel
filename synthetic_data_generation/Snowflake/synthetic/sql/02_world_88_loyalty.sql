-- =============================================================================
-- SnowTelco world model, part 8e: the "Snow Pontos" loyalty programme (fictional).
-- Residential and SOHO customers join voluntarily (~46%, more among long-standing
-- customers). Rules: 10 points per euro paid (ex-VAT), double points on the bill of
-- the customer's anniversary month, 10 points per euro topped up (prepaid), a 1,000-point
-- joining bonus and 2,500 points per referral. Points do not expire while the customer
-- stays and are cancelled when they leave. Rewards come in 1,000-point steps (each worth
-- about EUR 5, i.e. ~0.5% back): partner vouchers, shop discounts on handsets and
-- accessories, or a donation to a charity, so they never touch the bill. About 40% of
-- members never redeem (est.). Balances never go negative.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

CREATE OR REPLACE TABLE W_LOYALTY_MEMBER AS
SELECT c.CUST_N,
       -- Customers join the programme some time after becoming customers (the programme
       -- itself started in 2022); new customers usually join within their first 3 months.
       GREATEST(DATEADD(day, FLOOR(SYN_U(c.CUST_N, 'loyd') * 90)::INT, c.ACQ_DATE),
                DATEADD(day, -FLOOR(SYN_U(c.CUST_N, 'loyj') * 900)::INT, (SELECT START_DATE FROM W_PARAM))) AS JOIN_DATE,
       cl.CHURN_DATE AS LEAVE_DATE,
       -- Tier from the customer's standing (recomputed yearly in a real programme; here fixed).
       CASE WHEN c.CUST_TYPE = 'SOHO' THEN 'Prata' WHEN DATEDIFF(year, c.ACQ_DATE, (SELECT END_DATE FROM W_PARAM)) >= 8 THEN 'Ouro'
            WHEN DATEDIFF(year, c.ACQ_DATE, (SELECT END_DATE FROM W_PARAM)) >= 3 THEN 'Prata' ELSE 'Bronze' END::VARCHAR AS TIER
FROM W_CUSTOMER c
JOIN W_CUST_LIFE cl ON cl.CUST_N = c.CUST_N
WHERE c.CUST_TYPE IN ('RES_BUNDLE', 'RES_MOBILE', 'RES_PREPAID', 'SOHO')
  AND SYN_U(c.CUST_N, 'loyin') < 0.40 + 0.015 * LEAST(8, DATEDIFF(year, c.ACQ_DATE, (SELECT END_DATE FROM W_PARAM)))
  -- Customers who left before the window never appear (their membership ended with them).
  AND COALESCE(cl.CHURN_DATE, '9999-12-31') >= (SELECT START_DATE FROM W_PARAM)
  -- A customer who leaves within 90 days of joining the operator may never join the programme.
  AND DATEADD(day, FLOOR(SYN_U(c.CUST_N, 'loyd') * 90)::INT, c.ACQ_DATE) < COALESCE(cl.CHURN_DATE, '9999-12-31')
  -- ... and customers who would join after the last day of data are not members yet.
  AND DATEADD(day, FLOOR(SYN_U(c.CUST_N, 'loyd') * 90)::INT, c.ACQ_DATE) <= (SELECT END_DATE FROM W_PARAM);

-- Points earned: on each paid bill, plus the joining bonus and referral bonuses.
CREATE OR REPLACE TABLE W_LOYALTY_EARN AS
WITH paid AS (
  SELECT m.CUST_N, bt.BILL_N, p.PAID_DATE, bt.TOTAL_NET, bt.MONTH_START,
         -- Double points on the bill of the customer's anniversary month (main subscription start).
         IFF(MONTH(bt.MONTH_START) = MONTH(a.START_DATE) AND bt.MONTH_START > a.START_DATE, 2, 1) AS MULTIPLIER
  FROM W_LOYALTY_MEMBER m
  JOIN W_BILL_TOTAL bt ON bt.CUST_N = m.CUST_N AND bt.BILL_DATE >= m.JOIN_DATE
  JOIN W_PAYMENT p ON p.BILL_N = bt.BILL_N AND p.PAID_DATE IS NOT NULL
  LEFT JOIN W_ANCHOR_SUB a ON a.CUST_N = m.CUST_N
), topup AS (
  -- Prepaid members earn on top-ups instead of bills.
  SELECT m.CUST_N, t.LINE_N, t.TOPUP_DATE, t.AMOUNT
  FROM W_LOYALTY_MEMBER m JOIN W_TOPUP t ON t.CUST_N = m.CUST_N AND t.TOPUP_DATE >= m.JOIN_DATE
), e AS (
  SELECT paid.CUST_N, paid.PAID_DATE AS EARN_DATE, 'FATURA'::VARCHAR AS EARN_TYPE, paid.BILL_N AS REF_N,
         FLOOR(10 * paid.TOTAL_NET * paid.MULTIPLIER) AS POINTS,
         IFF(paid.MULTIPLIER = 2, 'Pontos a dobrar - mês de aniversário de cliente', 'Pontos da fatura')::VARCHAR AS DESCRIPTION
  FROM paid WHERE paid.TOTAL_NET > 0
  UNION ALL
  SELECT t.CUST_N, t.TOPUP_DATE, 'CARREGAMENTO', t.LINE_N, FLOOR(10 * t.AMOUNT), 'Pontos do carregamento' FROM topup t
  UNION ALL
  SELECT m.CUST_N, m.JOIN_DATE, 'ADESAO', NULL, 1000, 'Bónus de adesão ao programa' FROM W_LOYALTY_MEMBER m
  WHERE m.JOIN_DATE >= (SELECT START_DATE FROM W_PARAM)
  UNION ALL
  -- Points carried over by members who joined before the window: about half of what they
  -- earned since joining is still unspent (est.), valued at their first bill (or, for
  -- prepaid, their first top-up) in the window.
  SELECT m.CUST_N, (SELECT START_DATE FROM W_PARAM), 'SALDO_INICIAL', NULL,
         FLOOR(0.5 * 10 * fb.MONTHLY * DATEDIFF(month, m.JOIN_DATE, (SELECT START_DATE FROM W_PARAM))),
         'Saldo transitado (pontos acumulados antes de outubro de 2024)'
  FROM W_LOYALTY_MEMBER m
  JOIN (SELECT CUST_N, MAX(MONTHLY) AS MONTHLY FROM (
          SELECT CUST_N, TOTAL_NET AS MONTHLY FROM W_BILL_TOTAL QUALIFY ROW_NUMBER() OVER (PARTITION BY CUST_N ORDER BY MONTH_START, BILL_N) = 1
          UNION ALL
          SELECT CUST_N, AMOUNT FROM W_TOPUP QUALIFY ROW_NUMBER() OVER (PARTITION BY CUST_N ORDER BY TOPUP_DATE, LINE_N) = 1)
        GROUP BY 1) fb
    ON fb.CUST_N = m.CUST_N
  WHERE m.JOIN_DATE < (SELECT START_DATE FROM W_PARAM)
  UNION ALL
  -- Referrals: ~7% of members refer someone during the window (est.).
  SELECT m.CUST_N, DATEADD(day, FLOOR(SYN_U(m.CUST_N, 'refd') * 700)::INT, GREATEST(m.JOIN_DATE, (SELECT START_DATE FROM W_PARAM))),
         'INDICACAO', NULL, 2500, 'Bónus por indicação de amigo'
  FROM W_LOYALTY_MEMBER m WHERE SYN_U(m.CUST_N, 'ref') < 0.07
)
SELECT ROW_NUMBER() OVER (ORDER BY e.CUST_N, e.EARN_DATE, e.EARN_TYPE, e.REF_N) AS EARN_N, e.*
FROM e
JOIN W_LOYALTY_MEMBER m ON m.CUST_N = e.CUST_N
WHERE e.POINTS > 0 AND e.EARN_DATE <= (SELECT END_DATE FROM W_PARAM)
  AND e.EARN_DATE <= COALESCE(m.LEAVE_DATE, '9999-12-31');

-- Redemptions: members try to redeem about every 9 months (est.). By each try a member
-- has redeemed a fixed share (30-90%, per member) of the points earned so far, rounded
-- down to 1,000-point steps, so the balance can never go negative. On leaving, the
-- remaining balance is cancelled.
CREATE OR REPLACE TABLE W_LOYALTY_BURN AS
WITH running AS (
  SELECT e.CUST_N, e.EARN_DATE, (SUM((e.POINTS)::NUMBER(38,12)) OVER (PARTITION BY e.CUST_N ORDER BY e.EARN_DATE, e.EARN_N ROWS UNBOUNDED PRECEDING))::FLOAT AS EARNED_SO_FAR
  FROM W_LOYALTY_EARN e
), tries AS (
  SELECT m.CUST_N, m.LEAVE_DATE, k.INDEX AS K, 0.30 + 0.60 * SYN_U(m.CUST_N, 'burnshare') AS SHARE,
         DATEADD(day, FLOOR(k.INDEX * 270 + 60 + 150 * SYN_U2(m.CUST_N, k.INDEX, 'burnd'))::INT, m.JOIN_DATE) AS BURN_DATE
  FROM W_LOYALTY_MEMBER m,
  TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, 2 + FLOOR(DATEDIFF(day, m.JOIN_DATE, (SELECT END_DATE FROM W_PARAM)) / 270)::INT))) k
  WHERE SYN_U(m.CUST_N, 'burnact') < 0.60   -- the rest never redeem
), avail AS (
  SELECT t.CUST_N, t.K, t.BURN_DATE, t.SHARE, COALESCE(MAX(r.EARNED_SO_FAR), 0) AS EARNED_BY_THEN
  FROM tries t LEFT JOIN running r ON r.CUST_N = t.CUST_N AND r.EARN_DATE <= t.BURN_DATE
  WHERE t.BURN_DATE >= (SELECT START_DATE FROM W_PARAM) AND t.BURN_DATE <= (SELECT END_DATE FROM W_PARAM)
    AND t.BURN_DATE < COALESCE(t.LEAVE_DATE, '9999-12-31')
  GROUP BY 1, 2, 3, 4
), steps AS (
  SELECT a.*, 1000 * FLOOR(a.SHARE * a.EARNED_BY_THEN / 1000) AS REDEEMED_TOTAL FROM avail a
), r AS (
  SELECT s.CUST_N, s.BURN_DATE, s.K,
         s.REDEEMED_TOTAL - COALESCE(LAG(s.REDEEMED_TOTAL) OVER (PARTITION BY s.CUST_N ORDER BY s.K), 0) AS POINTS
  FROM steps s
), b AS (
  -- Rewards (est.): partner vouchers and donations are redeemed in the App Snow (SID execution
  -- points SP-EP07, SP-EP10), shop discounts in a SnowTelco shop. Members without the app that
  -- day redeem in a shop; Floco members (a digital-only brand, no shops) in the app (02_world_45).
  SELECT r.CUST_N, r.BURN_DATE, 'RESGATE'::VARCHAR AS BURN_TYPE, r.POINTS,
         CASE WHEN COALESCE(d.FLOCO_FROM <= r.BURN_DATE, FALSE)
                THEN IFF(SYN_U2(r.CUST_N, r.K, 'rwd') < 0.80, 'Vale de parceiro (cinema e restauração)', 'Donativo a instituição de solidariedade social')
              WHEN NOT COALESCE(d.APP_FROM <= r.BURN_DATE AND r.BURN_DATE < COALESCE(d.APP_TO, '9999-12-31'), FALSE)
                THEN IFF(r.POINTS >= 5000 AND SYN_U2(r.CUST_N, r.K, 'rwd') < 0.55, 'Desconto em telemóvel na Loja SnowTelco', 'Desconto em acessórios na Loja SnowTelco')
              WHEN r.POINTS >= 5000 AND SYN_U2(r.CUST_N, r.K, 'rwd') < 0.45 THEN 'Desconto em telemóvel na Loja SnowTelco'
              WHEN SYN_U2(r.CUST_N, r.K, 'rwd') < 0.75 THEN 'Vale de parceiro (cinema e restauração)'
              WHEN SYN_U2(r.CUST_N, r.K, 'rwd') < 0.93 THEN 'Desconto em acessórios na Loja SnowTelco'
              ELSE 'Donativo a instituição de solidariedade social' END::VARCHAR AS REWARD
  FROM r JOIN W_DIGITAL_ID d ON d.CUST_N = r.CUST_N
  WHERE r.POINTS > 0
  UNION ALL
  -- Balance left when the customer leaves is cancelled.
  SELECT m.CUST_N, m.LEAVE_DATE, 'ANULACAO', e.EARNED - COALESCE(x.BURNED, 0), 'Anulação de pontos por cessação do contrato'
  FROM W_LOYALTY_MEMBER m
  JOIN (SELECT CUST_N, SUM((POINTS)::NUMBER(38,12))::FLOAT AS EARNED FROM W_LOYALTY_EARN GROUP BY 1) e ON e.CUST_N = m.CUST_N
  LEFT JOIN (SELECT CUST_N, SUM((POINTS)::NUMBER(38,12))::FLOAT AS BURNED FROM r GROUP BY 1) x ON x.CUST_N = m.CUST_N
  WHERE m.LEAVE_DATE IS NOT NULL AND m.LEAVE_DATE <= (SELECT END_DATE FROM W_PARAM) AND e.EARNED - COALESCE(x.BURNED, 0) > 0
)
SELECT ROW_NUMBER() OVER (ORDER BY b.CUST_N, b.BURN_DATE, b.BURN_TYPE) AS BURN_N, b.* FROM b;

-- Month-end balance per member (the SID balance record for that month).
CREATE OR REPLACE TABLE W_LOYALTY_BALANCE AS
WITH mm AS (
  SELECT m.CUST_N, mo.MONTH_START, mo.MONTH_IDX, mo.MONTH_END
  FROM W_LOYALTY_MEMBER m
  JOIN W_MONTH mo ON mo.MONTH_END >= GREATEST(m.JOIN_DATE, (SELECT START_DATE FROM W_PARAM))
       AND mo.MONTH_START <= COALESCE(m.LEAVE_DATE, '9999-12-31')
), mv AS (
  SELECT CUST_N, DATE_TRUNC(month, EARN_DATE)::DATE AS MONTH_START, SUM((POINTS)::NUMBER(38,12))::FLOAT AS EARNED, 0 AS BURNED FROM W_LOYALTY_EARN GROUP BY 1, 2
  UNION ALL
  SELECT CUST_N, DATE_TRUNC(month, BURN_DATE)::DATE, 0, SUM((POINTS)::NUMBER(38,12))::FLOAT FROM W_LOYALTY_BURN GROUP BY 1, 2
), mt AS (SELECT CUST_N, MONTH_START, SUM((EARNED)::NUMBER(38,12))::FLOAT AS EARNED, SUM((BURNED)::NUMBER(38,12))::FLOAT AS BURNED FROM mv GROUP BY 1, 2)
SELECT mm.CUST_N, mm.MONTH_START, mm.MONTH_IDX, mm.MONTH_END, COALESCE(mt.EARNED, 0) AS EARNED, COALESCE(mt.BURNED, 0) AS BURNED,
       (SUM((COALESCE(mt.EARNED, 0) - COALESCE(mt.BURNED, 0))::NUMBER(38,12)) OVER (PARTITION BY mm.CUST_N ORDER BY mm.MONTH_START ROWS UNBOUNDED PRECEDING))::FLOAT AS BALANCE
FROM mm LEFT JOIN mt ON mt.CUST_N = mm.CUST_N AND mt.MONTH_START = mm.MONTH_START;

SELECT IFF(COUNT_IF(BALANCE < 0) > 0 OR (SELECT COUNT(*) FROM W_LOYALTY_BURN WHERE POINTS <= 0) > 0,
           'CHECK FAILED (loyalty): negative balances ' || COUNT_IF(BALANCE < 0),
           'loyalty OK: ' || (SELECT COUNT(*) FROM W_LOYALTY_MEMBER) || ' members; ' || (SELECT COUNT(*) FROM W_LOYALTY_EARN) || ' earn events ('
             || ROUND((SELECT SUM(POINTS) FROM W_LOYALTY_EARN) / 1e6, 1) || 'M points), ' || (SELECT COUNT_IF(BURN_TYPE = 'RESGATE') FROM W_LOYALTY_BURN)
             || ' redemptions, ' || (SELECT COUNT_IF(BURN_TYPE = 'ANULACAO') FROM W_LOYALTY_BURN) || ' cancellations; ' || COUNT(*)
             || ' member-months; points outstanding ' || ROUND(SUM(IFF(MONTH_START = (SELECT MAX(MONTH_START) FROM W_MONTH), BALANCE, 0)) / 1e6, 1) || 'M')
FROM W_LOYALTY_BALANCE;
