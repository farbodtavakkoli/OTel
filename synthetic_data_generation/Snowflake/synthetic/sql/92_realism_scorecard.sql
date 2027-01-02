-- =============================================================================
-- SnowTelco realism scorecard: the world model against public Portuguese benchmarks
-- (REF_USAGE_BENCHMARK, ANACOM quarterly statistics). Run ad hoc after a regeneration:
-- builds SID_RAW.SYNTH.V_SCORECARD, one row per metric and quarter, with the band each
-- value must fall in. SID_CORE is a validated rendering of these tables (keys, levels
-- and the realism checks in 90_validate run on SID itself), so the world model is the
-- cheap place to measure market realism.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

CREATE OR REPLACE TABLE V_SCORECARD AS
WITH q AS (
  -- Quarters inside the data window that the benchmarks cover.
  SELECT column1 AS PERIOD, column2::DATE AS Q_START, column3::DATE AS Q_END FROM VALUES
    ('2024Q4', '2024-10-01', '2024-12-31'), ('2025Q1', '2025-01-01', '2025-03-31'), ('2025Q2', '2025-04-01', '2025-06-30'),
    ('2025Q3', '2025-07-01', '2025-09-30'), ('2025Q4', '2025-10-01', '2025-12-31')
), b AS (SELECT METRIC, PERIOD, VALUE FROM REF_USAGE_BENCHMARK),
-- Lines active at quarter end.
snap AS (
  SELECT q.PERIOD,
         COUNT_IF(l.LINE_TYPE = 'MOBILE' AND l.COMPONENT <> 'M2M_1GB') AS SIMS,
         COUNT_IF(l.LINE_TYPE = 'MOBILE' AND l.COMPONENT = 'MOBILE_PREPAID') AS PREPAID,
         COUNT_IF(l.LINE_TYPE = 'MOBILE' AND l.COMPONENT <> 'M2M_1GB' AND c.IS_BUSINESS) AS BUSINESS,
         COUNT_IF(l.LINE_TYPE = 'MOBILE' AND l.COMPONENT = 'M2M_1GB') AS M2M,
         COUNT_IF(l.LINE_TYPE = 'BROADBAND') AS BB
  FROM q
  JOIN W_LINE l ON l.START_DATE <= q.Q_END AND COALESCE(l.END_DATE, '9999-12-31') > q.Q_END
  JOIN W_CUSTOMER c ON c.CUST_N = l.CUST_N
  GROUP BY q.PERIOD
),
bundles AS (
  SELECT q.PERIOD, COUNT(*) AS N, COUNT_IF(s.OFFER_TYPE = '2P') AS P2, COUNT_IF(s.OFFER_TYPE = '3P') AS P3,
         COUNT_IF(s.OFFER_TYPE IN ('4P', '5P')) AS P45
  FROM q JOIN W_SUBSCRIPTION s ON s.START_DATE <= q.Q_END AND COALESCE(s.END_DATE, '9999-12-31') > q.Q_END
  WHERE s.OFFER_TYPE IN ('2P', '3P', '4P', '5P')
  GROUP BY q.PERIOD
),
-- Monthly usage per active access, averaged over the quarter's months.
use_m AS (
  SELECT q.PERIOD,
         AVG(IFF(u.LINE_TYPE = 'MOBILE' AND l.COMPONENT <> 'M2M_1GB' AND u.DATA_MB > 0, u.DATA_MB / 1024, NULL)) AS GB_MBB,
         100 * SUM(IFF(u.LINE_TYPE = 'MOBILE', u.DATA_MB * u.SHARE_5G, 0)) / NULLIF(SUM(IFF(u.LINE_TYPE = 'MOBILE', u.DATA_MB, 0)), 0) AS PCT_5G,
         AVG(IFF(u.LINE_TYPE = 'MOBILE' AND l.COMPONENT <> 'M2M_1GB', u.VOICE_MIN, NULL)) AS MIN_ACC,
         AVG(IFF(u.LINE_TYPE = 'MOBILE' AND l.COMPONENT <> 'M2M_1GB', u.SMS_COUNT, NULL)) AS SMS_ACC,
         AVG(IFF(u.LINE_TYPE = 'BROADBAND', u.DATA_MB / 1024, NULL)) AS GB_FBB
  FROM q
  JOIN W_USAGE_MONTH u ON u.MONTH_START BETWEEN q.Q_START AND q.Q_END AND u.ACTIVE_FRACTION >= 0.99
  JOIN W_LINE l ON l.LINE_N = u.LINE_N
  GROUP BY q.PERIOD
),
ports AS (
  SELECT q.PERIOD, COUNT_IF(p.DIRECTION = 'IN' AND p.LINE_TYPE = 'MOBILE') AS P_IN, COUNT_IF(p.DIRECTION = 'OUT' AND p.LINE_TYPE = 'MOBILE') AS P_OUT,
         COUNT_IF(p.LINE_TYPE = 'FIXED_VOICE') AS P_FIXED
  FROM q JOIN W_PORT p ON p.PORT_DATE BETWEEN q.Q_START AND q.Q_END GROUP BY q.PERIOD
),
fixed_snap AS (
  SELECT q.PERIOD, COUNT(*) AS FIXED_VOICE
  FROM q JOIN W_LINE l ON l.LINE_TYPE = 'FIXED_VOICE' AND l.START_DATE <= q.Q_END AND COALESCE(l.END_DATE, '9999-12-31') > q.Q_END
  GROUP BY q.PERIOD
),
-- SnowTelco's mobile ports to DIGI. No source gives DIGI's share of ports: DIGI took about
-- 120-210k ports from other operators in 2025 and 110-170k in 1T-3T2026 (est. from its
-- mobile net adds plus churn, less the NOWO base it migrated by number port),
-- scaled by SnowTelco's SIM share at the end of 2025.
digi AS (
  SELECT y.PERIOD, COUNT(p.LINE_N) AS N, y.LO_K, y.HI_K
  FROM (SELECT column1::VARCHAR AS PERIOD, column2::DATE AS F, column3::DATE AS T, column4 AS LO_K, column5 AS HI_K FROM VALUES
          ('2025', '2025-01-01', '2025-12-31', 120000, 210000), ('2026Q1-Q3', '2026-01-01', '2026-09-30', 110000, 170000)) y
  LEFT JOIN W_PORT p ON p.DIRECTION = 'OUT' AND p.LINE_TYPE = 'MOBILE' AND p.OTHER_OPERATOR = 'DIGI' AND p.PORT_DATE BETWEEN y.F AND y.T
  GROUP BY y.PERIOD, y.LO_K, y.HI_K
),
m AS (
  -- (area, metric, period, SnowTelco value, benchmark, low, high, note)
  SELECT 'Mercado' AS AREA, 'prepaid_share_pct' AS METRIC, s.PERIOD, 100 * s.PREPAID / s.SIMS AS VAL, b.VALUE AS BENCH,
         b.VALUE - 5 AS LO, b.VALUE + 5 AS HI, 'share of active SIMs excl. M2M, +/- 5 pp' AS NOTE
  FROM snap s JOIN b ON b.METRIC = 'prepaid_share_pct' AND b.PERIOD = s.PERIOD
  UNION ALL
  SELECT 'Mercado', 'business_share_pct', s.PERIOD, 100 * s.BUSINESS / s.SIMS, b.VALUE, b.VALUE - 3, b.VALUE + 3, '+/- 3 pp'
  FROM snap s JOIN b ON b.METRIC = 'business_share_pct' AND b.PERIOD = s.PERIOD
  UNION ALL
  SELECT 'Mercado', 'm2m_share_pct', s.PERIOD, 100 * s.M2M / (s.SIMS + s.M2M), 100 * b1.VALUE / b2.VALUE,
         100 * b1.VALUE / b2.VALUE - 3, 100 * b1.VALUE / b2.VALUE + 3, 'M2M share of all mobile accesses, +/- 3 pp'
  FROM snap s JOIN b b1 ON b1.METRIC = 'm2m_accesses' AND b1.PERIOD = s.PERIOD
  JOIN b b2 ON b2.METRIC = 'active_mobile_accesses_incl_m2m' AND b2.PERIOD = s.PERIOD
  UNION ALL
  SELECT 'Mercado', 'mobile_market_share_pct', s.PERIOD, 100 * s.SIMS / b.VALUE, NULL, 10, 35,
         'SIMs over market accesses in effective use; a mid-size operator holds 10-35%'
  FROM snap s JOIN b ON b.METRIC = 'mobile_accesses_effective_use_excl_m2m' AND b.PERIOD = s.PERIOD
  UNION ALL
  SELECT 'Mercado', 'fixed_bb_market_share_pct', s.PERIOD, 100 * s.BB / b.VALUE, NULL, 10, 40, 'broadband homes over market accesses'
  FROM snap s JOIN b ON b.METRIC = 'fixed_bb_accesses' AND b.PERIOD = s.PERIOD
  UNION ALL
  SELECT 'Mercado', 'mobile_base_growth_vs_market_pp', s.PERIOD,
         100 * (s.SIMS / LAG(s.SIMS) OVER (ORDER BY s.PERIOD) - 1) - 100 * (b.VALUE / LAG(b.VALUE) OVER (ORDER BY s.PERIOD) - 1),
         0, -1.5, 1.5, 'quarterly SIM growth minus market growth, +/- 1.5 pp'
  FROM snap s JOIN b ON b.METRIC = 'mobile_accesses_effective_use_excl_m2m' AND b.PERIOD = s.PERIOD
  UNION ALL
  SELECT 'Mercado', 'porting_involvement_vs_share', p.PERIOD, ((p.P_IN + p.P_OUT) / bp.VALUE) / (2 * s.SIMS / bm.VALUE), 1, 0.7, 1.3,
         'share of market ports SnowTelco takes part in, over twice its SIM share'
  FROM ports p JOIN snap s ON s.PERIOD = p.PERIOD
  JOIN b bp ON bp.METRIC = 'mobile_numbers_ported' AND bp.PERIOD = p.PERIOD
  JOIN b bm ON bm.METRIC = 'mobile_accesses_effective_use_excl_m2m' AND bm.PERIOD = p.PERIOD
  UNION ALL
  SELECT 'Mercado', 'port_in_to_out_ratio', p.PERIOD, p.P_IN / NULLIF(p.P_OUT, 0), NULL, 0.6, 1.4,
         'mobile; no per-operator benchmark yet; incumbents lost numbers to DIGI in 2025'
  FROM ports p
  UNION ALL
  -- Fixed portability: the fixed ports SnowTelco takes part in, over its share of fixed
  -- voice (ANACOM installed accesses at the year's end) times twice the geographic numbers
  -- ported. 4T2025 is left out: its 93.0 thousand (+261% year on year) is most likely the
  -- NOWO fixed base moving to DIGI by number port (inferred; ANACOM gives no reason).
  SELECT 'Mercado', 'fixed_porting_involvement_vs_share', p.PERIOD, p.P_FIXED / (2 * f.FIXED_VOICE / ba.VALUE * bp.VALUE), 1, 0.7, 1.3,
         'fixed ports (in + out) over twice the geographic numbers ported times the fixed-voice share; 4T2025 left out (NOWO migration, inferred)'
  FROM ports p JOIN fixed_snap f ON f.PERIOD = p.PERIOD
  JOIN b bp ON bp.METRIC = 'fixed_geographic_numbers_ported' AND bp.PERIOD = p.PERIOD
  JOIN b ba ON ba.METRIC = 'fixed_voice_access_installed_total' AND ba.PERIOD = IFF(p.PERIOD < '2025Q1', '2024Q4', '2025Q4')
  WHERE p.PERIOD <> '2025Q4'
  UNION ALL
  SELECT 'Mercado', 'mobile_ports_to_digi', d.PERIOD, d.N, (d.LO_K + d.HI_K) / 2 * s.SIMS / bm.VALUE, d.LO_K * s.SIMS / bm.VALUE, d.HI_K * s.SIMS / bm.VALUE,
         'mobile numbers ported out to DIGI vs its est. ports from other operators (2025: 120-210k, 1T-3T2026: 110-170k) times the SIM share'
  FROM digi d CROSS JOIN snap s
  JOIN b bm ON bm.METRIC = 'mobile_accesses_effective_use_excl_m2m' AND bm.PERIOD = s.PERIOD
  WHERE s.PERIOD = '2025Q4'
  UNION ALL
  SELECT 'Uso', 'mobile_data_gb_per_active_mbb_user_month', u.PERIOD, u.GB_MBB, b.VALUE, b.VALUE * 0.8, b.VALUE * 1.2, '+/- 20%'
  FROM use_m u JOIN b ON b.METRIC = 'mobile_data_gb_per_active_mbb_user_month' AND b.PERIOD = u.PERIOD
  UNION ALL
  SELECT 'Uso', 'mobile_data_5g_traffic_share_pct', u.PERIOD, u.PCT_5G, b.VALUE, b.VALUE - 6, b.VALUE + 6, '+/- 6 pp'
  FROM use_m u JOIN b ON b.METRIC = 'mobile_data_5g_traffic_share_pct' AND b.PERIOD = u.PERIOD
  UNION ALL
  SELECT 'Uso', 'voice_minutes_per_access_month', u.PERIOD, u.MIN_ACC, b.VALUE, b.VALUE * 0.8, b.VALUE * 1.2, '+/- 20%'
  FROM use_m u JOIN b ON b.METRIC = 'voice_minutes_per_access_month' AND b.PERIOD = u.PERIOD
  UNION ALL
  SELECT 'Uso', 'sms_per_access_month', u.PERIOD, u.SMS_ACC, b.VALUE, b.VALUE * 0.7, b.VALUE * 1.3, '+/- 30%'
  FROM use_m u JOIN b ON b.METRIC = 'sms_per_access_month' AND b.PERIOD = u.PERIOD
  UNION ALL
  SELECT 'Uso', 'fixed_bb_gb_per_access_month', u.PERIOD, u.GB_FBB, b.VALUE, b.VALUE * 0.8, b.VALUE * 1.2, '+/- 20%'
  FROM use_m u JOIN b ON b.METRIC = 'fixed_bb_gb_per_access_month' AND b.PERIOD = u.PERIOD
  UNION ALL
  SELECT 'Ofertas', 'bundle_share_2p_pct', x.PERIOD, 100 * x.P2 / x.N, b.VALUE, b.VALUE - 5, b.VALUE + 5, 'share of bundle subscribers, +/- 5 pp'
  FROM bundles x JOIN b ON b.METRIC = 'bundle_share_2p_pct' AND b.PERIOD = x.PERIOD
  UNION ALL
  SELECT 'Ofertas', 'bundle_share_3p_pct', x.PERIOD, 100 * x.P3 / x.N, b.VALUE, b.VALUE - 5, b.VALUE + 5, 'share of bundle subscribers, +/- 5 pp'
  FROM bundles x JOIN b ON b.METRIC = 'bundle_share_3p_pct' AND b.PERIOD = x.PERIOD
  UNION ALL
  SELECT 'Ofertas', 'bundle_share_4p_5p_pct', x.PERIOD, 100 * x.P45 / x.N, b.VALUE, b.VALUE - 5, b.VALUE + 5, 'share of bundle subscribers, +/- 5 pp'
  FROM bundles x JOIN b ON b.METRIC = 'bundle_share_4p_5p_pct' AND b.PERIOD = x.PERIOD
)
SELECT AREA::VARCHAR AS AREA, METRIC::VARCHAR AS METRIC, PERIOD::VARCHAR AS PERIOD, ROUND(VAL, 2) AS SNOWTELCO, ROUND(BENCH, 2) AS BENCHMARK,
       ROUND(LO, 2) AS LOW, ROUND(HI, 2) AS HIGH,
       CASE WHEN VAL IS NULL THEN 'N/A' WHEN VAL BETWEEN LO AND HI THEN 'OK' ELSE 'OFF' END::VARCHAR AS STATUS,
       ROUND(IFF(VAL IS NULL, NULL, IFF(VAL < LO, (LO - VAL) / NULLIF(HI - LO, 0), IFF(VAL > HI, (VAL - HI) / NULLIF(HI - LO, 0), 0))), 2) AS GAP,
       NOTE::VARCHAR AS NOTE
FROM m;

-- Yearly benchmarks (ANACOM "O Sector das Comunicações 2025"): revenue per bundle
-- subscriber, pay-TV technology mix, fixed voice use, roaming, revenue share. 2025 is the
-- first full calendar year inside the data window.
INSERT INTO V_SCORECARD
WITH b AS (SELECT METRIC, PERIOD, VALUE FROM REF_USAGE_BENCHMARK WHERE PERIOD = '2025'),
y AS (SELECT '2025-01-01'::DATE AS Y0, '2025-12-31'::DATE AS Y1),
bm AS (
  -- Net revenue (excl. VAT) and subscriber-months of bundle subscriptions, by bundle type.
  SELECT IFF(s.OFFER_TYPE IN ('4P', '5P'), '4p_5p', LOWER(s.OFFER_TYPE)) AS K, SUM(ch.AMOUNT_NET) AS NET, COUNT(DISTINCT s.SUB_N || '-' || bl.MONTH_IDX) AS SUB_MONTHS
  FROM W_CHARGE ch JOIN W_BILL bl ON bl.BILL_N = ch.BILL_N JOIN W_SUBSCRIPTION s ON s.SUB_N = ch.SUB_N, y
  WHERE bl.MONTH_START BETWEEN y.Y0 AND y.Y1 AND s.OFFER_TYPE IN ('2P', '3P', '4P', '5P')
  GROUP BY 1
),
tv AS (
  SELECT COUNT_IF(l.COMPONENT = 'TV_SAT_100') AS SAT, COUNT(*) AS N
  FROM W_LINE l WHERE l.LINE_TYPE = 'TV' AND l.START_DATE <= '2025-12-31' AND COALESCE(l.END_DATE, '9999-12-31') > '2025-12-31'
),
fv AS (
  SELECT AVG(u.VOICE_MIN) AS MIN_ACC FROM W_USAGE_MONTH u, y
  WHERE u.LINE_TYPE = 'FIXED_VOICE' AND u.MONTH_START BETWEEN y.Y0 AND y.Y1 AND u.ACTIVE_FRACTION >= 0.99
),
ro AS (
  -- Outbound roaming data per mobile access-month (only the days abroad count: W_ROAM_OUT_MONTH).
  SELECT (SELECT SUM(DATA_GB) FROM W_ROAM_OUT_MONTH, y WHERE MONTH_START BETWEEN y.Y0 AND y.Y1)
         / NULLIF((SELECT COUNT(*) FROM W_USAGE_MONTH u JOIN W_LINE l ON l.LINE_N = u.LINE_N, y
                   WHERE u.LINE_TYPE = 'MOBILE' AND l.COMPONENT <> 'M2M_1GB' AND u.MONTH_START BETWEEN y.Y0 AND y.Y1), 0) AS GB_ACC_MONTH
),
rev AS (
  -- Retail revenue excl. VAT: billed net charges plus prepaid top-ups net of 23% VAT.
  SELECT (SELECT SUM(ch.AMOUNT_NET) FROM W_CHARGE ch JOIN W_BILL bl ON bl.BILL_N = ch.BILL_N, y WHERE bl.MONTH_START BETWEEN y.Y0 AND y.Y1)
         + (SELECT SUM(AMOUNT) / 1.23 FROM W_TOPUP, y WHERE TOPUP_DATE BETWEEN y.Y0 AND y.Y1) AS EUR
),
mkt AS (
  SELECT (SELECT VALUE FROM REF_USAGE_BENCHMARK WHERE METRIC = 'mobile_accesses_effective_use_excl_m2m' AND PERIOD = '2025Q4') AS MOB,
         (SELECT VALUE FROM REF_USAGE_BENCHMARK WHERE METRIC = 'fixed_bb_accesses' AND PERIOD = '2025Q4') AS FBB
),
own AS (
  SELECT COUNT_IF(l.LINE_TYPE = 'MOBILE' AND l.COMPONENT <> 'M2M_1GB') AS MOB, COUNT_IF(l.LINE_TYPE = 'BROADBAND') AS FBB
  FROM W_LINE l WHERE l.START_DATE <= '2025-12-31' AND COALESCE(l.END_DATE, '9999-12-31') > '2025-12-31'
),
late AS (
  -- Roaming outside roam like at home billed in 2025, and the part billed after its month of use
  -- (TAP records that came after the bill run, 02_world_68/70; dq_rules.csv DQ_ROAMING_LATE_PCT).
  SELECT SUM(ch.AMOUNT_NET) AS EUR, SUM(IFF(ch.USAGE_MONTH < bl.MONTH_START, ch.AMOUNT_NET, 0)) AS LATE_EUR
  FROM W_CHARGE ch JOIN W_BILL bl ON bl.BILL_N = ch.BILL_N, y
  WHERE ch.CHARGE_TYPE = 'USO_ROAMING' AND bl.MONTH_START BETWEEN y.Y0 AND y.Y1
),
m AS (
  SELECT 'Receita' AS AREA, 'bundle_arpu_' || bm.K || '_eur_month' AS METRIC, '2025' AS PERIOD, bm.NET / bm.SUB_MONTHS AS VAL, b.VALUE AS BENCH,
         b.VALUE * 0.85 AS LO, b.VALUE * 1.15 AS HI, 'net revenue per bundle subscriber-month, +/- 15%' AS NOTE
  FROM bm JOIN b ON b.METRIC = 'bundle_arpu_' || bm.K || '_eur_month'
  UNION ALL
  SELECT 'Receita', 'retail_revenue_share_vs_access_share', '2025',
         (rev.EUR / 1000 / b.VALUE) / ((own.MOB / mkt.MOB + own.FBB / mkt.FBB) / 2), 1, 0.8, 1.2,
         'revenue share of the market over average mobile/broadband access share'
  FROM rev, own, mkt, b WHERE b.METRIC = 'retail_revenue_electronic_comms_keur'
  UNION ALL
  SELECT 'Receita', 'roaming_billed_late_share_pct', '2025', 100 * late.LATE_EUR / late.EUR, r.VALUE, r.VALUE / 2, r.VALUE * 5 / 3,
         'share of roaming revenue billed after its month of use (TAP records after the bill run): about the share of late days'
  FROM late, REF_DQ_RULE r WHERE r.RULE_CODE = 'DQ_ROAMING_LATE_PCT'
  UNION ALL
  SELECT 'TV', 'pay_tv_satellite_share_pct', '2025', 100 * tv.SAT / tv.N, 100 * bs.VALUE / bt.VALUE, 100 * bs.VALUE / bt.VALUE - 3,
         100 * bs.VALUE / bt.VALUE + 3, 'satellite (DTH) share of pay-TV, +/- 3 pp'
  FROM tv, b bs, b bt WHERE bs.METRIC = 'pay_tv_subscribers_satellite_dth_k' AND bt.METRIC = 'pay_tv_subscribers_k'
  UNION ALL
  SELECT 'Uso', 'fixed_voice_minutes_per_access_month', '2025', fv.MIN_ACC, b.VALUE, b.VALUE * 0.7, b.VALUE * 1.3, '+/- 30%'
  FROM fv, b WHERE b.METRIC = 'fixed_voice_minutes_per_access_month'
  UNION ALL
  SELECT 'Roaming', 'roaming_out_gb_per_access_month', '2025', ro.GB_ACC_MONTH, b.VALUE * 1024 / (mkt.MOB * 12),
         b.VALUE * 1024 / (mkt.MOB * 12) * 0.7, b.VALUE * 1024 / (mkt.MOB * 12) * 1.3, 'market TB abroad over market accesses, +/- 30%'
  FROM ro, mkt, b WHERE b.METRIC = 'roaming_out_data_tb'
  UNION ALL
  -- Direct debits not collected at the first attempt (rejected, returned, retried) or never.
  SELECT 'Pagamentos', 'direct_debit_failed_pct', '2025',
         100 * COUNT_IF(p.PAID_DATE IS NULL OR p.PAID_DATE <> p.COLLECTION_DATE) / NULLIF(COUNT(*), 0), MAX(b.VALUE), 6, 15,
         'Banco de Portugal SEPA rejected/returned rate across all sectors (11.5%); telecom share unknown, wide band'
  FROM W_PAYMENT p, y, b
  WHERE p.PAYMENT_METHOD = 'DEBITO_DIRETO' AND p.DUE_DATE BETWEEN y.Y0 AND y.Y1 AND b.METRIC = 'direct_debit_sepa_core_r_transaction_rate_pct'
)
SELECT AREA, METRIC, PERIOD, ROUND(VAL, 2), ROUND(BENCH, 2), ROUND(LO, 2), ROUND(HI, 2),
       CASE WHEN VAL IS NULL THEN 'N/A' WHEN VAL BETWEEN LO AND HI THEN 'OK' ELSE 'OFF' END,
       ROUND(IFF(VAL IS NULL, NULL, IFF(VAL < LO, (LO - VAL) / NULLIF(HI - LO, 0), IFF(VAL > HI, (VAL - HI) / NULLIF(HI - LO, 0), 0))), 2),
       NOTE
FROM m;

-- Real events (events.csv, event_impacts.csv): the blackout's power-restoration curve,
-- storm Kristin's damage and repair tail, Black Friday, the summer moves.
INSERT INTO V_SCORECARD
WITH i AS (SELECT EVENT_KEY, METRIC, VALUE, AT_TIME FROM REF_EVENT_IMPACT),
bo AS (
  -- Mainland sites with mains power back, by time, against E-REDES' customers resupplied.
  SELECT COUNT_IF(CLEARED <= '2025-04-28 22:30') / COUNT(*) AS BACK_2230, COUNT_IF(CLEARED <= '2025-04-29 00:00') / COUNT(*) AS BACK_0000
  FROM W_ALARM WHERE EVENT_KEY = 'BLACKOUT_2025_04_28' AND SPECIFIC_PROBLEM LIKE 'Falha de alimentação%'
),
kr AS (
  SELECT COUNT(*) AS CUT, COUNT_IF(DOWN_TO > '2026-02-28 12:00') / COUNT(*) AS LEFT_1M
  FROM W_FIXED_OUTAGE WHERE EVENT_KEY = 'STORM_KRISTIN_2026'
),
fbb AS (
  SELECT (SELECT COUNT(*) FROM W_LINE WHERE LINE_TYPE = 'BROADBAND' AND START_DATE <= '2025-12-31' AND COALESCE(END_DATE, '9999-12-31') > '2025-12-31')
         / (SELECT VALUE FROM REF_USAGE_BENCHMARK WHERE METRIC = 'fixed_bb_accesses' AND PERIOD = '2025Q4') AS SHARE
),
bf AS (
  SELECT COUNT_IF(SALE_DATE = '2025-11-28') / NULLIF(COUNT_IF(SALE_DATE BETWEEN '2025-11-03' AND '2025-11-21' AND DAYOFWEEKISO(SALE_DATE) < 6) / 15, 0) AS X
  FROM W_CUSTOMER WHERE IS_NEW
),
su AS (
  -- People present by district, August 2026 against May 2026 (the year of NOS's study):
  -- each district's traffic growth over the national growth of the subscribers' own traffic.
  SELECT s.DISTRICT, SUM(IFF(MONTH(t.D) = 8, t.DATA_MB, 0)) / NULLIF(SUM(IFF(MONTH(t.D) = 5, t.DATA_MB, 0)), 0) AS GROWTH
  FROM W_SITE_TRAFFIC_DAY t JOIN W_SITE s ON s.SITE_N = t.SITE_N
  WHERE t.D BETWEEN '2026-05-01' AND '2026-08-31' AND MONTH(t.D) IN (5, 8)
  GROUP BY 1
),
ng AS (
  SELECT (SUM(IFF(MONTH(t.D) = 8, t.DATA_MB, 0)) - (SELECT SUM(DATA_MB) FROM W_ROAM_IN_SITE_DAY WHERE D BETWEEN '2026-08-01' AND '2026-08-31'))
         / NULLIF(SUM(IFF(MONTH(t.D) = 5, t.DATA_MB, 0)) - (SELECT SUM(DATA_MB) FROM W_ROAM_IN_SITE_DAY WHERE D BETWEEN '2026-05-01' AND '2026-05-31'), 0) AS GROWTH
  FROM W_SITE_TRAFFIC_DAY t WHERE t.D BETWEEN '2026-05-01' AND '2026-08-31' AND MONTH(t.D) IN (5, 8)
),
nos AS (
  SELECT d.column1::VARCHAR AS DISTRICT, i.VALUE
  FROM (VALUES ('Lisboa', 'nos_users_change_pct_lisboa_august'), ('Faro', 'nos_users_growth_pct_faro'), ('Guarda', 'nos_users_growth_pct_guarda'),
               ('Viana do Castelo', 'nos_users_growth_pct_viana_do_castelo'), ('Bragança', 'nos_users_growth_pct_braganca'),
               ('Vila Real', 'nos_users_growth_pct_vila_real')) d
  JOIN REF_EVENT_IMPACT i ON i.EVENT_KEY = 'SEASON_SUMMER_2026_NOS_MOBILITY' AND i.METRIC = d.column2
),
fv AS (
  -- Foreign users (tourists and emigrants) by district in August 2026, as visitor-days on our sites.
  SELECT s.DISTRICT, SUM(r.VISITORS) / SUM(SUM(r.VISITORS)) OVER () AS SHARE
  FROM W_ROAM_IN_SITE_DAY r JOIN W_SITE s ON s.SITE_N = r.SITE_N
  WHERE r.D BETWEEN '2026-08-01' AND '2026-08-31'
  GROUP BY 1
),
fvb AS (
  SELECT d.column1::VARCHAR AS DISTRICT, i.VALUE
  FROM (VALUES ('Lisboa', 'nos_foreign_users_share_pct_lisboa'), ('Faro', 'nos_foreign_users_share_pct_faro'), ('Porto', 'nos_foreign_users_share_pct_porto'),
               ('Braga', 'nos_foreign_users_share_pct_braga'), ('Setúbal', 'nos_foreign_users_share_pct_setubal'),
               ('Viana do Castelo', 'nos_foreign_users_share_pct_viana_do_castelo')) d
  JOIN REF_EVENT_IMPACT i ON i.EVENT_KEY = 'SEASON_SUMMER_2026_NOS_MOBILITY' AND i.METRIC = d.column2
),
rq AS (
  -- Roaming by quarter: visitors on our network (in) and our customers abroad (out).
  SELECT i.PERIOD, i.IN_GB, i.IN_MIN, o.OUT_GB, o.OUT_MIN
  FROM (SELECT YEAR(MONTH_START) || 'Q' || QUARTER(MONTH_START) AS PERIOD, SUM(DATA_GB) AS IN_GB, SUM(VOICE_MIN) AS IN_MIN
        FROM W_ROAM_IN_MONTH GROUP BY 1) i
  JOIN (SELECT YEAR(MONTH_START) || 'Q' || QUARTER(MONTH_START) AS PERIOD, SUM(DATA_GB) AS OUT_GB, SUM(VOICE_MIN) AS OUT_MIN
        FROM W_ROAM_OUT_MONTH GROUP BY 1) o ON o.PERIOD = i.PERIOD
),
kt AS (
  -- Kristin fixed cuts still open at each date ANACOM reported a backlog.
  SELECT i.AT_TIME, i.VALUE, COUNT_IF(f.DOWN_TO > (i.AT_TIME || ' 12:00')::TIMESTAMP_NTZ) / COUNT(*) AS LEFT_SHARE
  FROM REF_EVENT_IMPACT i JOIN W_FIXED_OUTAGE f ON f.EVENT_KEY = 'STORM_KRISTIN_2026'
  WHERE i.EVENT_KEY = 'STORM_KRISTIN_2026' AND i.METRIC = 'anacom_fixed_accesses_still_affected'
  GROUP BY 1, 2
),
m AS (
  SELECT 'Eventos' AS AREA, 'blackout_power_back_by_2230_pct' AS METRIC, '2025-04-28' AS PERIOD, 100 * bo.BACK_2230 AS VAL,
         100 * i1.VALUE / i0.VALUE AS BENCH, 100 * i1.VALUE / i0.VALUE - 10 AS LO, 100 * i1.VALUE / i0.VALUE + 10 AS HI,
         'E-REDES customers resupplied at 22:30 over customers affected (ERSE), +/- 10 pp' AS NOTE
  FROM bo, i i1, i i0
  WHERE i1.EVENT_KEY = 'BLACKOUT_2025_04_28' AND i1.METRIC = 'eredes_customers_resupplied' AND i1.AT_TIME LIKE '2025-04-28 22:30%'
    AND i0.EVENT_KEY = 'BLACKOUT_2025_04_28' AND i0.METRIC = 'erse_customers_affected'
  UNION ALL
  SELECT 'Eventos', 'blackout_power_back_by_midnight_pct', '2025-04-28', 100 * bo.BACK_0000, 100 * i1.VALUE / i0.VALUE,
         100 * i1.VALUE / i0.VALUE - 5, 100, 'E-REDES customers resupplied at midnight (6.2M of 6.4M)'
  FROM bo, i i1, i i0
  WHERE i1.EVENT_KEY = 'BLACKOUT_2025_04_28' AND i1.METRIC = 'eredes_customers_resupplied' AND i1.AT_TIME LIKE '2025-04-29 00:00%'
    AND i0.EVENT_KEY = 'BLACKOUT_2025_04_28' AND i0.METRIC = 'erse_customers_affected'
  UNION ALL
  SELECT 'Eventos', 'kristin_fixed_cuts_share_of_market_pct', '2026-01-28', 100 * kr.CUT / i.VALUE, 100 * fbb.SHARE,
         100 * fbb.SHARE * 0.7, 100 * fbb.SHARE * 1.3, 'SnowTelco cuts over ANACOM''s 300k customers affected, against its fixed broadband share, +/- 30%'
  FROM kr, fbb, i WHERE i.EVENT_KEY = 'STORM_KRISTIN_2026' AND i.METRIC = 'anacom_telecom_customers_affected'
  UNION ALL
  SELECT 'Eventos', 'kristin_still_cut_after_1_month_pct', '2026-02-28', 100 * kr.LEFT_1M, 100 * i.VALUE / 300000,
         100 * i.VALUE / 300000 * 0.7, 100 * i.VALUE / 300000 * 1.3, '53k of ~300k without communications a month on (Renascença), +/- 30%'
  FROM kr, i WHERE i.EVENT_KEY = 'STORM_KRISTIN_2026' AND i.METRIC = 'customers_without_communications'
  UNION ALL
  SELECT 'Eventos', 'kristin_still_cut_' || TO_VARCHAR(kt.AT_TIME::DATE, 'YYYYMMDD') || '_pct', kt.AT_TIME, 100 * kt.LEFT_SHARE, 100 * kt.VALUE / 300000,
         100 * kt.VALUE / 300000 * 0.6, 100 * kt.VALUE / 300000 * 1.4, 'ANACOM fixed accesses still affected over ~300k, +/- 40%'
  FROM kt
  UNION ALL
  SELECT 'Eventos', 'black_friday_signups_vs_weekday_x', '2025-11-28', bf.X, 1 + i.VALUE / 100, 1.5, 2.2,
         'sign-ups on Black Friday over an early-November weekday; SIBS total spend +79% on the November daily average'
  FROM bf, i WHERE i.EVENT_KEY = 'COMMERCIAL_BLACKFRIDAY_2025' AND i.METRIC = 'total_spend_uplift_pct_vs_nov_daily_avg'
  UNION ALL
  SELECT 'Eventos', 'summer_people_present_vs_may_' || TRANSLATE(LOWER(nos.DISTRICT), 'çã ', 'ca_') || '_pct', '2026-08',
         100 * (su.GROWTH / ng.GROWTH - 1), nos.VALUE,
         IFF(nos.VALUE < 0, nos.VALUE * 1.5, nos.VALUE * 0.6), IFF(nos.VALUE < 0, nos.VALUE * 0.5, nos.VALUE * 1.4),
         'NOS 2026 summer study (people in the district, August vs May); district traffic growth over the subscribers'' national growth, +/- 40-50%'
  FROM nos JOIN su ON su.DISTRICT = nos.DISTRICT CROSS JOIN ng
  UNION ALL
  SELECT 'Eventos', 'august_foreign_users_share_' || TRANSLATE(LOWER(fvb.DISTRICT), 'ú ', 'u_') || '_pct', '2026-08', 100 * fv.SHARE, fvb.VALUE,
         fvb.VALUE * 0.7, fvb.VALUE * 1.3, 'NOS: district share of all foreign users (tourists and emigrants) in August 2026, +/- 30%'
  FROM fvb JOIN fv ON fv.DISTRICT = fvb.DISTRICT
  UNION ALL
  SELECT 'Roaming', 'roaming_in_to_out_internet_ratio_x', b.PERIOD, rq.IN_GB / NULLIF(rq.OUT_GB, 0), b.VALUE, b.VALUE * 0.75, b.VALUE * 1.25,
         'ANACOM national roaming in / roaming out internet traffic; our visitors over our customers abroad, +/- 25%'
  FROM REF_USAGE_BENCHMARK b JOIN rq ON rq.PERIOD = b.PERIOD
  WHERE b.METRIC = 'roaming_in_to_out_internet_traffic_ratio'
  UNION ALL
  SELECT 'Roaming', 'roaming_in_to_out_voice_ratio_x', b.PERIOD, rq.IN_MIN / NULLIF(rq.OUT_MIN, 0), b.VALUE, b.VALUE * 0.75, b.VALUE * 1.25,
         'ANACOM national roaming in / roaming out minutes, +/- 25%'
  FROM REF_USAGE_BENCHMARK b JOIN rq ON rq.PERIOD = b.PERIOD
  WHERE b.METRIC = 'roaming_in_to_out_voice_minutes_ratio'
  UNION ALL
  SELECT 'Roaming', 'roaming_out_q3_vs_q2_x', '2025', q3.OUT_GB / NULLIF(q2.OUT_GB, 0), t3.VALUE / t2.VALUE, 1.1, 1.8,
         'outbound roaming traffic 3Q2025 over 2Q2025 against INE residents'' trips abroad (1.3M vs 0.98M); summer trips are longer'
  FROM rq q3, rq q2, REF_USAGE_BENCHMARK t3, REF_USAGE_BENCHMARK t2
  WHERE q3.PERIOD = '2025Q3' AND q2.PERIOD = '2025Q2' AND t3.METRIC = 'ine_resident_trips_abroad' AND t3.PERIOD = '2025Q3'
    AND t2.METRIC = 'ine_resident_trips_abroad' AND t2.PERIOD = '2025Q2'
)
SELECT AREA, METRIC, PERIOD, ROUND(VAL, 2), ROUND(BENCH, 2), ROUND(LO, 2), ROUND(HI, 2),
       CASE WHEN VAL IS NULL THEN 'N/A' WHEN VAL BETWEEN LO AND HI THEN 'OK' ELSE 'OFF' END,
       ROUND(IFF(VAL IS NULL, NULL, IFF(VAL < LO, (LO - VAL) / NULLIF(HI - LO, 0), IFF(VAL > HI, (VAL - HI) / NULLIF(HI - LO, 0), 0))), 2),
       NOTE
FROM m;

-- Written complaints (ANACOM "Reclamações": the complaints book and ANACOM's own service):
-- the 2025 rate against the big three, SnowTelco's quarterly share of the market's complaints
-- against its 2025 share, the subject and channel mix, the storm complaints after Kristin,
-- and replies within the 15 working days the law allows.
INSERT INTO V_SCORECARD
WITH b AS (SELECT METRIC, PERIOD, VALUE FROM REF_USAGE_BENCHMARK),
cu AS (
  SELECT AVG(N) AS AVG_CUSTOMERS FROM (
    SELECT m.MONTH_START, COUNT(*) AS N
    FROM W_MONTH m JOIN W_CUSTOMER c ON c.ACQ_DATE <= m.MONTH_END JOIN W_CUST_LIFE cl ON cl.CUST_N = c.CUST_N
    WHERE YEAR(m.MONTH_START) = 2025 AND COALESCE(cl.CHURN_DATE, '9999-12-31') > m.MONTH_END GROUP BY 1)
),
k AS (SELECT c.*, YEAR(c.FILED_TS) || 'Q' || QUARTER(c.FILED_TS) AS Q FROM W_COMPLAINT c),
y AS (SELECT COUNT_IF(YEAR(FILED_TS) = 2025) AS N25 FROM k),
mk AS (SELECT MAX(VALUE) AS M25 FROM b WHERE METRIC = 'complaints_electronic_comms_total' AND PERIOD = '2025'),
kq AS (SELECT Q, COUNT(*) AS N FROM k GROUP BY 1),
tp AS (
  SELECT column1 AS TOPIC_K, column2::VARCHAR AS KEY, column3::VARCHAR AS METRIC FROM VALUES
    (10, 'billing', 'complaints_topic_billing'), (11, 'service_faults', 'complaints_topic_service_faults'),
    (12, 'contracting', 'complaints_topic_contracting'), (13, 'technical_assistance', 'complaints_topic_technical_assistance'),
    (14, 'cancellation', 'complaints_topic_cancellation')
),
tb AS (SELECT tp.*, b.VALUE, SUM(b.VALUE) OVER () AS ALL_V FROM tp JOIN b ON b.METRIC = tp.METRIC AND b.PERIOD = '2025'),
kt AS (SELECT TOPIC_K, COUNT_IF(YEAR(FILED_TS) = 2025) AS N FROM k GROUP BY 1),
pc AS (SELECT column1::VARCHAR AS PERIOD FROM VALUES ('2025'), ('2026Q1'), ('2026Q2')),
kc AS (
  SELECT pc.PERIOD, CASE k.CHANNEL WHEN 'LIVRO_ELETRONICO' THEN 'electronic_book' WHEN 'LIVRO_PAPEL' THEN 'paper_book' ELSE 'anacom_service' END AS KEY,
         COUNT(*) AS N, SUM(COUNT(*)) OVER (PARTITION BY pc.PERIOD) AS ALL_N
  FROM pc JOIN k ON (pc.PERIOD = '2025' AND YEAR(k.FILED_TS) = 2025) OR pc.PERIOD = k.Q
  GROUP BY 1, 2
),
own AS (SELECT COUNT(*) AS FBB FROM W_LINE l WHERE l.LINE_TYPE = 'BROADBAND' AND l.START_DATE <= '2025-12-31' AND COALESCE(l.END_DATE, '9999-12-31') > '2025-12-31'),
m AS (
  SELECT 'Reclamações' AS AREA, 'complaints_per_1000_customers' AS METRIC, '2025' AS PERIOD, 1000 * y.N25 / cu.AVG_CUSTOMERS AS VAL,
         nos.VALUE AS BENCH, meo.VALUE AS LO, vdf.VALUE AS HI,
         'written complaints per 1,000 customers: NOS target, band MEO - Vodafone' AS NOTE
  FROM y, cu, b nos, b meo, b vdf
  WHERE nos.METRIC = 'complaints_per_1000_customers_nos' AND nos.PERIOD = '2025' AND meo.METRIC = 'complaints_per_1000_customers_meo'
    AND meo.PERIOD = '2025' AND vdf.METRIC = 'complaints_per_1000_customers_vodafone' AND vdf.PERIOD = '2025'
  UNION ALL
  SELECT 'Reclamações', 'complaints_share_of_market_vs_2025_x', mq.PERIOD, (COALESCE(kq.N, 0) / mq.VALUE) / (y.N25 / mk.M25), 1, 0.75, 1.25,
         'quarterly share of ANACOM''s electronic-comms complaints over the 2025 share, +/- 25%'
  FROM b mq CROSS JOIN y CROSS JOIN mk LEFT JOIN kq ON kq.Q = mq.PERIOD
  WHERE mq.METRIC = 'complaints_electronic_comms_total' AND mq.PERIOD LIKE '20%Q%'
  UNION ALL
  SELECT 'Reclamações', 'complaints_subject_' || tb.KEY || '_pct', '2025', 100 * COALESCE(kt.N, 0) / y.N25,
         100 * 0.94 * tb.VALUE / tb.ALL_V, 100 * 0.94 * tb.VALUE / tb.ALL_V - 5, 100 * 0.94 * tb.VALUE / tb.ALL_V + 5,
         'share of 2025 complaints by subject vs ANACOM''s subject counts (normalised: a complaint can cite several), +/- 5 pp'
  FROM tb CROSS JOIN y LEFT JOIN kt ON kt.TOPIC_K = tb.TOPIC_K
  UNION ALL
  SELECT 'Reclamações', 'complaints_channel_' || kc.KEY || '_pct', kc.PERIOD, 100 * kc.N / kc.ALL_N, bc.VALUE,
         bc.VALUE - IFF(kc.KEY = 'anacom_service', 3, 8), bc.VALUE + IFF(kc.KEY = 'anacom_service', 3, 8),
         'share of written complaints by channel vs ANACOM, +/- 8 pp (ANACOM''s service +/- 3 pp)'
  FROM kc JOIN b bc ON bc.METRIC = 'complaints_channel_' || kc.KEY || '_pct' AND bc.PERIOD = kc.PERIOD
  UNION ALL
  SELECT 'Reclamações', 'storm_complaints_to_2026_07_15', '2026', COUNT_IF(k.SOURCE_KIND = 'TEMPESTADE' AND k.FILED_TS < '2026-07-16'),
         MAX(i.VALUE) * MAX(own.FBB) / MAX(mf.VALUE), 0.6 * MAX(i.VALUE) * MAX(own.FBB) / MAX(mf.VALUE), 1.6 * MAX(i.VALUE) * MAX(own.FBB) / MAX(mf.VALUE),
         'written storm complaints by 15 Jul 2026 vs ANACOM''s ~2,200 times SnowTelco''s share of fixed broadband accesses'
  FROM k, own, REF_EVENT_IMPACT i, b mf
  WHERE i.EVENT_KEY = 'STORM_KRISTIN_2026' AND i.METRIC = 'anacom_storm_complaints_cumulative' AND i.AT_TIME = '2026-07-15'
    AND mf.METRIC = 'fixed_bb_accesses' AND mf.PERIOD = '2025Q4'
  UNION ALL
  SELECT 'Reclamações', 'complaints_replied_within_15_working_days_pct', '2025',
         100 * COUNT_IF(YEAR(k.FILED_TS) = 2025 AND k.REPLIED_TS::DATE <= k.REPLY_DUE) / NULLIF(COUNT_IF(YEAR(k.FILED_TS) = 2025 AND k.REPLIED_TS IS NOT NULL), 0),
         NULL, 90, 100, 'replies within the legal 15 working days (DL 156/2005); no published rate, band est.'
  FROM k
)
SELECT AREA, METRIC, PERIOD, ROUND(VAL, 2), ROUND(BENCH, 2), ROUND(LO, 2), ROUND(HI, 2),
       CASE WHEN VAL IS NULL THEN 'N/A' WHEN VAL BETWEEN LO AND HI THEN 'OK' ELSE 'OFF' END,
       ROUND(IFF(VAL IS NULL, NULL, IFF(VAL < LO, (LO - VAL) / NULLIF(HI - LO, 0), IFF(VAL > HI, (VAL - HI) / NULLIF(HI - LO, 0), 0))), 2),
       NOTE
FROM m;

-- Sales ("Vendas"): B2B win rates (SnowTelco as a challenger, est.), who wins the deals
-- SnowTelco loses (MEO, NOS, Vodafone by their non-residential shares, ANACOM 4T2025), the
-- procedures of the public contracts SnowTelco wins (BASE, MEO over the 5 years to Nov 2026
-- without framework agreements, which SnowTelco is not on), lead conversion and lost leads
-- per sale.
INSERT INTO V_SCORECARD
WITH b AS (SELECT METRIC, PERIOD, VALUE FROM REF_USAGE_BENCHMARK),
o AS (SELECT * FROM W_OPPORTUNITY WHERE YEAR(CLOSE_DATE) = 2025 AND OUTCOME IN ('GANHA', 'PERDIDA')),
l AS (SELECT * FROM W_LEAD WHERE YEAR(LEAD_DATE) = 2025),
-- Non-residential fixed-voice shares (the business market proxy), 4Q2025.
nr AS (
  SELECT w.OP, b.VALUE AS SHARE, SUM(b.VALUE) OVER () AS BIG3
  FROM (SELECT column1::VARCHAR AS OP, column2::VARCHAR AS METRIC FROM VALUES ('MEO', 'fixed_voice_nonres_access_share_meo_pct'),
          ('NOS', 'fixed_voice_nonres_access_share_nos_group_pct'), ('Vodafone', 'fixed_voice_nonres_access_share_vodafone_pct')) w
  JOIN b ON b.METRIC = w.METRIC AND b.PERIOD = '2025Q4'
),
-- MEO's BASE procedure mix over 5 years, without framework agreements (SnowTelco is not on AQ-SCU-2024).
pm AS (
  SELECT w.PROC, b.VALUE / (100 - fa.VALUE) * 100 AS BENCH
  FROM (SELECT column1::VARCHAR AS PROC, column2::VARCHAR AS METRIC FROM VALUES ('AJUSTE_DIRETO', 'public_contracts_share_direct_award_meo_pct'),
          ('CONSULTA_PREVIA', 'public_contracts_share_prior_consultation_meo_pct'), ('CONCURSO_PUBLICO', 'public_contracts_share_open_tender_meo_pct')) w
  JOIN b ON b.METRIC = w.METRIC
  JOIN b fa ON fa.METRIC = 'public_contracts_share_framework_agreement_meo_pct' AND fa.PERIOD = b.PERIOD
),
m AS (
  SELECT 'Vendas' AS AREA, 'b2b_win_rate_corp_pub_pct' AS METRIC, '2025' AS PERIOD,
         100 * COUNT_IF(OUTCOME = 'GANHA') / NULLIF(COUNT(*), 0) AS VAL, 25 AS BENCH, 20 AS LO, 30 AS HI,
         'new-business win rate, corporate and public (est.; global vendor benchmarks: Ebsta new-logo 19%, Loopio RFP 39%)' AS NOTE
  FROM o WHERE KIND = 'NOVO_CLIENTE' AND CUST_TYPE IN ('CORP', 'PUB')
  UNION ALL
  SELECT 'Vendas', 'b2b_win_rate_soho_sme_pct', '2025', 100 * COUNT_IF(OUTCOME = 'GANHA') / NULLIF(COUNT(*), 0), 40, 35, 45,
         'new-business win rate, SOHO and SME through account managers (est.)'
  FROM o WHERE KIND = 'NOVO_CLIENTE' AND CUST_TYPE IN ('SOHO', 'SME')
  UNION ALL
  SELECT 'Vendas', 'lost_deals_won_by_' || LOWER(nr.OP) || '_pct', '2025',
         100 * COUNT_IF(o.COMPETITOR = nr.OP) / NULLIF(COUNT(*), 0), 100 * nr.SHARE / nr.BIG3, 100 * nr.SHARE / nr.BIG3 - 5, 100 * nr.SHARE / nr.BIG3 + 5,
         'share of lost deals won by the operator vs its non-residential fixed-voice share among MEO, NOS and Vodafone (ANACOM 4T2025), +/- 5 pp'
  FROM o CROSS JOIN nr
  WHERE o.OUTCOME = 'PERDIDA'
  GROUP BY nr.OP, nr.SHARE, nr.BIG3
  UNION ALL
  SELECT 'Vendas', 'public_contracts_won_' || LOWER(pm.PROC) || '_pct', '2025',
         100 * COUNT_IF(o.PROCEDURE = pm.PROC) / NULLIF(COUNT(*), 0), pm.BENCH, pm.BENCH - 10, pm.BENCH + 10,
         'procedure of the public contracts SnowTelco won vs BASE (MEO, 5 years, renormalised without framework agreements), +/- 10 pp'
  FROM o CROSS JOIN pm
  WHERE o.OUTCOME = 'GANHA' AND o.PROCEDURE IS NOT NULL
  GROUP BY pm.PROC, pm.BENCH
  UNION ALL
  SELECT 'Vendas', 'lead_conversion_pct', '2025',
         100 * COUNT_IF(OUTCOME = 'CONVERTIDA') / NULLIF(COUNT_IF(OUTCOME IN ('CONVERTIDA', 'PERDIDA')), 0), NULL, 35, 50,
         'leads that converted, all sources (leads that left their details; est.)'
  FROM l
  UNION ALL
  SELECT 'Vendas', 'lost_leads_per_sale', '2025',
         COUNT_IF(KIND = 'AQUISICAO' AND OUTCOME <> 'CONVERTIDA') / NULLIF(COUNT_IF(KIND = 'AQUISICAO' AND OUTCOME = 'CONVERTIDA'), 0), NULL, 1.0, 1.5,
         'lost or open acquisition leads per new postpaid customer (decision 2026-11-26: 1-1.5)'
  FROM l
)
SELECT AREA, METRIC, PERIOD, ROUND(VAL, 2), ROUND(BENCH, 2), ROUND(LO, 2), ROUND(HI, 2),
       CASE WHEN VAL IS NULL THEN 'N/A' WHEN VAL BETWEEN LO AND HI THEN 'OK' ELSE 'OFF' END,
       ROUND(IFF(VAL IS NULL, NULL, IFF(VAL < LO, (LO - VAL) / NULLIF(HI - LO, 0), IFF(VAL > HI, (VAL - HI) / NULLIF(HI - LO, 0), 0))), 2),
       NOTE
FROM m;

-- Digital channels ("Digital"): electronic invoices on the bills of December 2025 against
-- MEO's 2025 adoption (Sustainability Report 2025; NOS 83% in 2023); accounts in the customer
-- area and App Snow at the end of the window (decision 2026-11-27) and how they fall with
-- age against INE's internet banking by age (2025); accounts active in a month; chats the
-- virtual assistant resolves (decision 2026-11-27; NOS reports >85% correct answers, not
-- resolution, so no market figure).
INSERT INTO V_SCORECARD
WITH b AS (SELECT METRIC, PERIOD, VALUE FROM REF_USAGE_BENCHMARK),
dl AS (SELECT * FROM W_BILL_DELIVERY WHERE DATE_TRUNC(month, BILL_DATE) = '2025-12-01'),
-- Persons and organisations with SnowTelco at the end of the window, with their account and
-- their exact age that day.
pa AS (
  SELECT d.IS_ORGANIZATION, d.REG_DATE IS NOT NULL AND d.REG_DATE <= p.END_DATE AS HAS_ACCOUNT,
         DATEDIFF(year, pe.BIRTH_DATE, p.END_DATE) - IFF(TO_CHAR(pe.BIRTH_DATE, 'MMDD') > TO_CHAR(p.END_DATE, 'MMDD'), 1, 0) AS AGE
  FROM W_DIGITAL_ID d JOIN W_CUSTOMER c ON c.CUST_N = d.CUST_N JOIN W_PERSON pe ON pe.PERSON_N = d.PERSON_N
  CROSS JOIN W_PARAM p
  WHERE c.ACQ_DATE <= p.END_DATE AND COALESCE(d.APP_TO, '9999-12-31') > p.END_DATE
),
-- Accounts of people who were customers at the end of October 2026, and those of them with a
-- session that month (registration can come a few days before the first order).
mau AS (
  SELECT COUNT(DISTINCT s.DIGITAL_N) / NULLIF((SELECT COUNT(*) FROM W_DIGITAL_ID d JOIN W_CUSTOMER c ON c.CUST_N = d.CUST_N
                                                WHERE d.REG_DATE <= '2026-10-31' AND COALESCE(d.APP_TO, '9999-12-31') > '2026-10-31'
                                                  AND c.ACQ_DATE <= '2026-10-31'), 0) AS V
  FROM W_DIGITAL_SESSION s
  JOIN W_DIGITAL_ID d ON d.DIGITAL_N = s.DIGITAL_N AND d.REG_DATE <= '2026-10-31' AND COALESCE(d.APP_TO, '9999-12-31') > '2026-10-31'
  JOIN W_CUSTOMER c ON c.CUST_N = d.CUST_N AND c.ACQ_DATE <= '2026-10-31'
  WHERE s.START_TS >= '2026-10-01' AND s.START_TS < '2026-11-01'
),
m AS (
  SELECT 'Digital' AS AREA, 'einvoice_share_of_bills_pct' AS METRIC, '2025' AS PERIOD,
         100 * COUNT_IF(dl.MEDIUM <> 'PAPER') / NULLIF(COUNT(*), 0) AS VAL, MAX(b.VALUE) AS BENCH, MAX(b.VALUE) - 5 AS LO, MAX(b.VALUE) + 5 AS HI,
         'bills issued in Dec 2025 sent electronically vs MEO''s 2025 e-invoice adoption (Sustainability Report 2025), +/- 5 pp' AS NOTE
  FROM dl JOIN b ON b.METRIC = 'einvoice_pct_meo' AND b.PERIOD = '2025'
  UNION ALL
  SELECT 'Digital', 'account_share_persons_pct', '2026-11', 100 * AVG(IFF(NOT IS_ORGANIZATION, HAS_ACCOUNT::INT, NULL)), 60, 55, 65,
         'active persons (residential and sole traders) with a customer-area or App Snow account at the end of the data (decision 2026-11-27)'
  FROM pa
  UNION ALL
  SELECT 'Digital', 'account_share_organisations_pct', '2026-11', 100 * AVG(IFF(IS_ORGANIZATION, HAS_ACCOUNT::INT, NULL)), 88, 83, 93,
         'active companies and public bodies with a business-portal user (est.)'
  FROM pa
  UNION ALL
  SELECT 'Digital', 'account_share_age_65_74_vs_25_34_ratio', '2026-11',
         AVG(IFF(NOT pa.IS_ORGANIZATION AND pa.AGE BETWEEN 65 AND 74, pa.HAS_ACCOUNT::INT, NULL))
           / NULLIF(AVG(IFF(NOT pa.IS_ORGANIZATION AND pa.AGE BETWEEN 25 AND 34, pa.HAS_ACCOUNT::INT, NULL)), 0),
         MAX(e65.VALUE) / MAX(e25.VALUE), MAX(e65.VALUE) / MAX(e25.VALUE) - 0.10, MAX(e65.VALUE) / MAX(e25.VALUE) + 0.10,
         'account share of persons aged 65-74 over 25-34 vs the same ratio of internet banking use (INE ICT survey 2025), +/- 0.10'
  FROM pa
  JOIN b e65 ON e65.METRIC = 'internet_banking_pct_age_65_74' AND e65.PERIOD = '2025'
  JOIN b e25 ON e25.METRIC = 'internet_banking_pct_age_25_34' AND e25.PERIOD = '2025'
  UNION ALL
  SELECT 'Digital', 'monthly_active_accounts_pct', '2026-10', 100 * mau.V, 60, 50, 70,
         'accounts of active customers with at least one session in October 2026 (est.; no Portuguese operator publishes it)'
  FROM mau
  UNION ALL
  SELECT 'Digital', 'chats_resolved_by_virtual_assistant_pct', '2025', 100 * COUNT_IF(OUTCOME = 'ASSISTENTE_VIRTUAL') / NULLIF(COUNT(*), 0), 45, 35, 55,
         'chats the virtual assistant closed without an assistant (decision 2026-11-27; NOS: >85% correct answers, a different measure)'
  FROM W_CHAT WHERE YEAR(CONTACT_TS) = 2025
)
SELECT AREA, METRIC, PERIOD, ROUND(VAL, 2), ROUND(BENCH, 2), ROUND(LO, 2), ROUND(HI, 2),
       CASE WHEN VAL IS NULL THEN 'N/A' WHEN VAL BETWEEN LO AND HI THEN 'OK' ELSE 'OFF' END,
       ROUND(IFF(VAL IS NULL, NULL, IFF(VAL < LO, (LO - VAL) / NULLIF(HI - LO, 0), IFF(VAL > HI, (VAL - HI) / NULLIF(HI - LO, 0), 0))), 2),
       NOTE
FROM m;

-- Network ("Rede"): the share of sites with 5G against NOS and Vodafone (the two mid-size
-- peers, ANACOM 3T2025), the share of 5G sites on 3.6 GHz against the market's share of 5G
-- base stations on 3.6 GHz (2T2026; base stations, not sites), the growth of mobile traffic
-- (2T2026 against 2T2025, ANACOM), dual-stack IPv6 on the fixed accesses each quarter
-- against APNIC's IPv6-capable Portuguese users, and IPv4v6 data profiles on the mobile lines
-- against APNIC's IPv6-capable users of Vodafone Portugal's AS12353 (users, not lines; +/- 10 pp).
INSERT INTO V_SCORECARD
WITH b AS (SELECT METRIC, PERIOD, VALUE FROM REF_USAGE_BENCHMARK),
cells AS (
  SELECT COUNT(DISTINCT IFF(TECHNOLOGY = '5G' AND START_DATE <= '2025-09-30', SITE_N, NULL)) AS SITES_5G_Q3,
         COUNT(DISTINCT IFF(BAND = 'n78' AND START_DATE <= '2026-06-30', SITE_N, NULL)) AS N78_Q2,
         COUNT(DISTINCT IFF(TECHNOLOGY = '5G' AND START_DATE <= '2026-06-30', SITE_N, NULL)) AS SITES_5G_Q2,
         (SELECT COUNT(*) FROM W_SITE) AS SITES
  FROM W_CELL
), mob AS (
  SELECT SUM(IFF(DATE_TRUNC(quarter, MONTH_START) = '2026-04-01', DATA_MB, 0)) / NULLIF(SUM(IFF(DATE_TRUNC(quarter, MONTH_START) = '2025-04-01', DATA_MB, 0)), 0) AS G
  FROM W_USAGE_MONTH WHERE LINE_TYPE = 'MOBILE'
), qe AS (
  SELECT DISTINCT DATE_TRUNC(quarter, D) AS Q, LAST_DAY(DATEADD(month, 2, DATE_TRUNC(quarter, D))) AS QE FROM W_DAY
), v6 AS (
  SELECT qe.Q, qe.QE, 100 * COUNT_IF(bl.IPV6_FROM <= qe.QE) / COUNT(*) AS V
  FROM qe JOIN W_BB_LINE bl ON bl.START_DATE <= qe.QE AND COALESCE(bl.END_DATE, '9999-12-31') > qe.QE
  WHERE qe.QE <= (SELECT END_DATE FROM W_PARAM)
  GROUP BY 1, 2
), mv6 AS (
  SELECT qe.Q, qe.QE, 100 * COUNT_IF(ml.IPV4V6_FROM <= qe.QE) / COUNT(*) AS V
  FROM qe JOIN W_MOBILE_LINE_IP ml ON ml.START_DATE <= qe.QE AND COALESCE(ml.END_DATE, '9999-12-31') > qe.QE
  WHERE qe.QE <= (SELECT END_DATE FROM W_PARAM)
  GROUP BY 1, 2
), m AS (
  SELECT 'Rede' AS AREA, 'sites_with_5g_pct' AS METRIC, '2025Q3' AS PERIOD, 100 * c.SITES_5G_Q3 / c.SITES AS VAL,
         (vf.VALUE + ns.VALUE) / 2 AS BENCH, vf.VALUE - 3 AS LO, ns.VALUE + 3 AS HI,
         'radio sites with 5G (3.6 GHz or 700 MHz) vs Vodafone 90.6% and NOS 94.0% of their sites (ANACOM 3T2025), -3/+3 pp' AS NOTE
  FROM cells c JOIN b vf ON vf.METRIC = 'sites_5g_share_pct_vodafone' AND vf.PERIOD = '2025Q3'
  JOIN b ns ON ns.METRIC = 'sites_5g_share_pct_nos' AND ns.PERIOD = '2025Q3'
  UNION ALL
  SELECT 'Rede', 'n78_share_of_5g_sites_pct', '2026Q2', 100 * c.N78_Q2 / NULLIF(c.SITES_5G_Q2, 0),
         100 * n.VALUE / t.VALUE, 100 * n.VALUE / t.VALUE - 10, 100 * n.VALUE / t.VALUE + 10,
         '5G sites with 3.6 GHz vs the market''s 5G base stations on 3.6 GHz (ANACOM 2T2026; base stations count per site and band), +/- 10 pp'
  FROM cells c JOIN b n ON n.METRIC = 'base_stations_5g_3600mhz_total' AND n.PERIOD = '2026Q2'
  JOIN b t ON t.METRIC = 'base_stations_5g_total' AND t.PERIOD = '2026Q2'
  UNION ALL
  SELECT 'Rede', 'mobile_data_traffic_growth_yoy_pct', '2026Q2', 100 * (mob.G - 1), g.VALUE, g.VALUE - 12, g.VALUE + 12,
         'mobile data of 2T2026 against 2T2025 vs the market''s mobile Internet traffic growth (ANACOM 2T2026), +/- 12 pp'
  FROM mob JOIN b g ON g.METRIC = 'mobile_data_traffic_growth_yoy_pct' AND g.PERIOD = '2026Q2'
  UNION ALL
  SELECT 'Rede', 'fixed_dual_stack_ipv6_pct', TO_CHAR(v6.Q, 'YYYY') || 'Q' || QUARTER(v6.Q), v6.V, a.VALUE, a.VALUE - 10, a.VALUE + 10,
         'active fixed accesses with an IPv6 prefix at quarter end vs APNIC''s IPv6-capable Portuguese users in that month (users, not lines), +/- 10 pp'
  FROM v6 JOIN b a ON a.METRIC = 'ipv6_capable_users_pct_pt' AND a.PERIOD = TO_CHAR(LEAST(v6.QE, (SELECT END_DATE FROM W_PARAM)), 'YYYY-MM')
  UNION ALL
  SELECT 'Rede', 'mobile_dual_stack_ipv6_pct', TO_CHAR(mv6.Q, 'YYYY') || 'Q' || QUARTER(mv6.Q), mv6.V, a.VALUE, a.VALUE - 10, a.VALUE + 10,
         'active mobile lines on an IPv4v6 data profile at quarter end vs APNIC''s IPv6-capable users of Vodafone Portugal (AS12353) in that month, +/- 10 pp'
  FROM mv6 JOIN b a ON a.METRIC = 'ipv6_capable_users_pct_vodafone_monthly' AND a.PERIOD = TO_CHAR(mv6.QE, 'YYYY-MM')
)
SELECT AREA, METRIC, PERIOD, ROUND(VAL, 2), ROUND(BENCH, 2), ROUND(LO, 2), ROUND(HI, 2),
       CASE WHEN VAL IS NULL THEN 'N/A' WHEN VAL BETWEEN LO AND HI THEN 'OK' ELSE 'OFF' END,
       ROUND(IFF(VAL IS NULL, NULL, IFF(VAL < LO, (LO - VAL) / NULLIF(HI - LO, 0), IFF(VAL > HI, (VAL - HI) / NULLIF(HI - LO, 0), 0))), 2),
       NOTE
FROM m;

-- Contact centre ("Atendimento"): the helpline in 2025, the first full year in the window,
-- against APCC's benchmarking study (2025 edition, data year 2024; telecommunications where it
-- reports the sector, else all sectors). Calls answered within 60 s on days without a storm, a
-- fire or the blackout (SnowTelco staffs to 80%, est.); abandonment outside the blackout week
-- (28 Apr-2 May 2025, when most callers hung up), at or below the sector's for a centre that
-- answers in half its time; time to answer at or below the sector's 69 s (above the 60 s legal
-- maximum SnowTelco staffs to); handling
-- time; first-contact resolution of contacts an agent handled; occupancy of the voice agents'
-- available time (shift time less the in-shift not-ready time, est. 15%); absenteeism; turnover
-- of permanent agents (fixed-term contracts for the peak months left out); agents per
-- supervisor at the end; SnowTelco's agents' base pay (APCC's telecom operators plus the 10%
-- in-house seniority premium of 02_world_98, est.); the outsourced share of agent hours.
INSERT INTO V_SCORECARD
WITH b AS (SELECT METRIC, PERIOD, VALUE FROM REF_USAGE_BENCHMARK),
cr AS (SELECT MAX(IFF(RULE_CODE = 'CC_SL_TARGET_PCT', VALUE, NULL)) AS SL_TARGET,
              MAX(IFF(RULE_CODE = 'CC_IN_SHIFT_SHRINKAGE_PCT', VALUE, NULL)) / 100 AS SHRINK
       FROM REF_CARE_RULE),
ev AS (SELECT DISTINCT CONTACT_TS::DATE AS D FROM W_CONTACT WHERE MOD(CONTACT_N, 10000) >= 9900),
qd AS (
  SELECT 100 * SUM(IFF(ev.D IS NULL, q.ANSWERED_IN_60S, 0)) / NULLIF(SUM(IFF(ev.D IS NULL, q.ANSWERED + q.ABANDONED, 0)), 0) AS SL_NORMAL,
         100 * SUM(IFF(q.D BETWEEN '2025-04-28' AND '2025-05-02', 0, q.ABANDONED))
           / NULLIF(SUM(IFF(q.D BETWEEN '2025-04-28' AND '2025-05-02', 0, q.OFFERED)), 0) AS ABANDON,
         SUM(q.ASA_S * q.ANSWERED) / NULLIF(SUM(q.ANSWERED), 0) AS ASA
  FROM W_CARE_QUEUE_DAY q LEFT JOIN ev ON ev.D = q.D
  WHERE YEAR(q.D) = 2025
),
qi AS (SELECT 100 * SUM(HANDLE_S_SUM) / NULLIF(SUM(ON_SHIFT) * 1800 * (1 - (SELECT SHRINK FROM cr)), 0) AS OCCUPANCY
       FROM W_CARE_QUEUE_INTERVAL WHERE YEAR(D) = 2025),
h AS (
  SELECT AVG(IFF(CHANNEL = 'Linha de apoio' AND OUTCOME = 'ATENDIDA', DATEDIFF(second, ANSWERED_TS, END_TS), NULL)) / 60 AS AHT_MIN,
         100 * COUNT_IF(AGENT_N IS NOT NULL AND RESOLVED_FIRST_CONTACT) / NULLIF(COUNT_IF(AGENT_N IS NOT NULL), 0) AS FCR
  FROM W_CONTACT_HANDLING WHERE YEAR(START_TS) = 2025
),
sh AS (
  SELECT 100 * COUNT_IF(s.STATUS = 'AUSENCIA') / NULLIF(COUNT_IF(s.STATUS IN ('TURNO', 'FORMACAO', 'AUSENCIA')), 0) AS ABSENT,
         100 * SUM(IFF(s.STATUS = 'TURNO' AND a.EMPLOYER = 'BPO', DATEDIFF(minute, s.SHIFT_FROM, s.SHIFT_TO), 0))
           / NULLIF(SUM(IFF(s.STATUS = 'TURNO', DATEDIFF(minute, s.SHIFT_FROM, s.SHIFT_TO), 0)), 0) AS OUTSOURCED
  FROM W_CARE_SHIFT s JOIN W_CARE_AGENT a ON a.AGENT_N = s.AGENT_N
  WHERE YEAR(s.D) = 2025 AND a.ROLE = 'AGENTE'
),
hc AS (
  SELECT AVG(N) AS AVG_PERMANENT FROM (
    SELECT d.D, COUNT(*) AS N FROM W_DAY d
    JOIN W_CARE_AGENT a ON a.ROLE = 'AGENTE' AND a.CONTRACT = 'Sem termo' AND a.HIRE_DATE <= d.D AND COALESCE(a.LEAVE_DATE, '9999-12-31') > d.D
    WHERE YEAR(d.D) = 2025 GROUP BY 1)
),
tv AS (
  SELECT 100 * COUNT_IF(a.ROLE = 'AGENTE' AND a.CONTRACT = 'Sem termo' AND YEAR(a.LEAVE_DATE) = 2025) / NULLIF(MAX(hc.AVG_PERMANENT), 0) AS TURNOVER,
         COUNT_IF(a.ROLE = 'AGENTE' AND a.HIRE_DATE <= p.END_DATE AND COALESCE(a.LEAVE_DATE, '9999-12-31') > p.END_DATE)
           / NULLIF(COUNT_IF(a.ROLE = 'SUPERVISOR' AND a.HIRE_DATE <= p.END_DATE AND COALESCE(a.LEAVE_DATE, '9999-12-31') > p.END_DATE), 0) AS SPAN
  FROM W_CARE_AGENT a CROSS JOIN hc CROSS JOIN W_PARAM p
),
pay AS (
  SELECT AVG(pa.BASE_PAY) AS BASE_PAY
  FROM W_CARE_PAY pa JOIN W_CARE_AGENT a ON a.AGENT_N = pa.AGENT_N
  WHERE a.ROLE = 'AGENTE' AND NOT a.IS_PART_TIME AND YEAR(pa.MONTH_START) = 2024 AND pa.SUBSIDY_PAY = 0
    AND pa.MONTH_START > DATE_TRUNC(month, a.HIRE_DATE) AND (a.LEAVE_DATE IS NULL OR pa.MONTH_START < DATE_TRUNC(month, a.LEAVE_DATE))
),
m AS (
  SELECT 'Atendimento' AS AREA, 'calls_answered_60s_normal_days_pct' AS METRIC, '2025' AS PERIOD, qd.SL_NORMAL AS VAL, cr.SL_TARGET AS BENCH,
         cr.SL_TARGET AS LO, 100 AS HI,
         'calls answered within 60 s on days without a storm, fire or the blackout vs the 80% SnowTelco staffs to (est.; DL 134/2009: 60 s)' AS NOTE
  FROM qd, cr
  UNION ALL
  SELECT 'Atendimento', 'calls_abandoned_pct', '2025', qd.ABANDON, x.VALUE, 1, x.VALUE,
         'calls hung up while waiting or cut by the closing message, outside the blackout week, at or below APCC all sectors '
         || '(2024; 3.5% in 2023)'
  FROM qd JOIN b x ON x.METRIC = 'cc_abandon_pct_all' AND x.PERIOD = '2024'
  UNION ALL
  SELECT 'Atendimento', 'time_to_answer_s', '2025', qd.ASA, x.VALUE, 10, x.VALUE,
         'mean wait of answered calls, at or below APCC telecom 69 s (2024; above the 60 s legal maximum SnowTelco staffs to)'
  FROM qd JOIN b x ON x.METRIC = 'cc_time_to_answer_s_telecom' AND x.PERIOD = '2024'
  UNION ALL
  SELECT 'Atendimento', 'inbound_call_handling_min', '2025', h.AHT_MIN, x.VALUE, x.VALUE * 0.8, x.VALUE * 1.2,
         'answered helpline calls, answer to end, vs APCC telecom inbound call duration (2024), +/- 20%'
  FROM h JOIN b x ON x.METRIC = 'cc_aht_inbound_min_telecom' AND x.PERIOD = '2024'
  UNION ALL
  SELECT 'Atendimento', 'first_contact_resolution_pct', '2025', h.FCR, x.VALUE, x.VALUE - 10, x.VALUE + 10,
         'contacts an agent handled with no ticket, transfer or callback vs APCC telecom net FCR (2024), +/- 10 pp'
  FROM h JOIN b x ON x.METRIC = 'cc_fcr_pct_telecom' AND x.PERIOD = '2024'
  UNION ALL
  SELECT 'Atendimento', 'voice_agent_occupancy_pct', '2025', qi.OCCUPANCY, x.VALUE, x.VALUE - 15, x.VALUE + 10,
         'call handling over the voice agents'' available time (in-shift not-ready time out) vs APCC telecom occupancy (2024), -15/+10 pp: '
         || 'small queues staffed to the 60 s rule run below the sector'
  FROM qi JOIN b x ON x.METRIC = 'cc_occupancy_pct_telecom' AND x.PERIOD = '2024'
  UNION ALL
  SELECT 'Atendimento', 'absenteeism_pct', '2025', sh.ABSENT, x.VALUE, x.VALUE - 2, x.VALUE + 2,
         'absence days over scheduled days (shifts, training, absences) vs APCC telecom absenteeism (2024), +/- 2 pp'
  FROM sh JOIN b x ON x.METRIC = 'cc_absenteeism_pct_telecom' AND x.PERIOD = '2024'
  UNION ALL
  SELECT 'Atendimento', 'permanent_agent_turnover_pct', '2025', tv.TURNOVER, x.VALUE, x.VALUE - 8, x.VALUE + 8,
         'permanent agents who left over their average headcount vs APCC telecom turnover (2024; all sectors 23.5%), +/- 8 pp'
  FROM tv JOIN b x ON x.METRIC = 'cc_agent_turnover_pct_telecom' AND x.PERIOD = '2024'
  UNION ALL
  SELECT 'Atendimento', 'agents_per_supervisor', '2026-11', tv.SPAN, x.VALUE, x.VALUE - 3, x.VALUE + 3,
         'agents per supervisor at the end of the data vs APCC all sectors (2024), +/- 3'
  FROM tv JOIN b x ON x.METRIC = 'cc_agents_per_supervisor_all' AND x.PERIOD = '2024'
  UNION ALL
  SELECT 'Atendimento', 'agent_base_pay_eur_month', '2024', pay.BASE_PAY, x.VALUE * 1.10, x.VALUE * 1.10 * 0.95, x.VALUE * 1.10 * 1.05,
         'full-time base pay of SnowTelco''s own agents (Oct-Dec 2024) vs APCC telecom operators (2024) plus the 10% in-house '
         || 'seniority premium (est.), +/- 5%'
  FROM pay JOIN b x ON x.METRIC = 'cc_agent_base_pay_eur_telecom' AND x.PERIOD = '2024'
  UNION ALL
  SELECT 'Atendimento', 'outsourced_agent_hours_pct', '2025', sh.OUTSOURCED, x.VALUE, x.VALUE - 10, x.VALUE + 10,
         'agent shift hours at the outsourcer vs APCC operations run with outsourcing, all sectors (2024), +/- 10 pp'
  FROM sh JOIN b x ON x.METRIC = 'cc_outsourced_operations_pct_all' AND x.PERIOD = '2024'
)
SELECT AREA, METRIC, PERIOD, ROUND(VAL, 2), ROUND(BENCH, 2), ROUND(LO, 2), ROUND(HI, 2),
       CASE WHEN VAL IS NULL THEN 'N/A' WHEN VAL BETWEEN LO AND HI THEN 'OK' ELSE 'OFF' END,
       ROUND(IFF(VAL IS NULL, NULL, IFF(VAL < LO, (LO - VAL) / NULLIF(HI - LO, 0), IFF(VAL > HI, (VAL - HI) / NULLIF(HI - LO, 0), 0))), 2),
       NOTE
FROM m;

-- Assurance ("Garantia"): the mean monthly availability of each SLA tier's fibre accesses
-- (força maior excluded) per complete quarter, at or above the tier's own monthly objective
-- (Ouro 99.9%, Prata 99.5%: SnowTelco's contract terms, est.). No Portuguese operator
-- publishes SLA results, so how often an SLA is missed is not benchmarked.
INSERT INTO V_SCORECARD
WITH m AS (
  SELECT 'Garantia' AS AREA, IFF(s.TIER = 'OURO', 'sla_ouro_mean_availability_pct', 'sla_prata_mean_availability_pct') AS METRIC,
         TO_CHAR(m.MONTH_START, 'YYYY') || 'Q' || QUARTER(m.MONTH_START) AS PERIOD, AVG(m.AVAILABILITY_PCT) AS VAL,
         MAX(s.TARGET_PCT) AS BENCH, MAX(s.TARGET_PCT) AS LO, 100 AS HI,
         'mean monthly availability of the tier''s SLA accesses, força maior excluded, at or above its monthly objective '
         || '(SnowTelco contract term, est.)' AS NOTE
  FROM W_SLA_MONTH m JOIN W_SLA s ON s.SLA_N = m.SLA_N
  WHERE DATE_TRUNC(quarter, m.MONTH_START) < DATE_TRUNC(quarter, (SELECT END_DATE FROM W_PARAM))
  GROUP BY 1, 2, 3
)
SELECT AREA, METRIC, PERIOD, ROUND(VAL, 2), ROUND(BENCH, 2), ROUND(LO, 2), ROUND(HI, 2),
       CASE WHEN VAL IS NULL THEN 'N/A' WHEN VAL BETWEEN LO AND HI THEN 'OK' ELSE 'OFF' END,
       ROUND(IFF(VAL IS NULL, NULL, IFF(VAL < LO, (LO - VAL) / NULLIF(HI - LO, 0), IFF(VAL > HI, (VAL - HI) / NULLIF(HI - LO, 0), 0))), 2),
       NOTE
FROM m;

-- Security ("Segurança", 02_world_99_security): SnowTelco's losses of network integrity at an
-- impact tier in 2025, and its public ones (tiers I-IV), against ANACOM's national counts times
-- SnowTelco's share of mobile accesses (2025Q4), at most twice that and never above the national
-- count (est.); its breach notifications to CNPD as a share of all of Portugal's, at most a
-- tenth (est.).
INSERT INTO V_SCORECARD
WITH b AS (SELECT METRIC, PERIOD, VALUE FROM REF_USAGE_BENCHMARK),
sh AS (
  SELECT (SELECT COUNT(*) FROM W_LINE WHERE LINE_TYPE = 'MOBILE' AND COMPONENT <> 'M2M_1GB' AND START_DATE <= '2025-12-31'
            AND COALESCE(END_DATE, '9999-12-31') > '2025-12-31')
         / (SELECT VALUE FROM b WHERE METRIC = 'mobile_accesses_effective_use_excl_m2m' AND PERIOD = '2025Q4') AS SHARE
), i AS (
  SELECT COUNT_IF(CATEGORY = 'REDE' AND YEAR(NOTIFIABLE_TS) = 2025) AS NET,
         COUNT_IF(CATEGORY = 'REDE' AND TIER <= 4 AND YEAR(NOTIFIABLE_TS) = 2025) AS PUB,
         COUNT_IF(NOTIFIED_TO = 'CNPD' AND YEAR(NOTIFY_TS) = 2025) AS PDB
  FROM W_SEC_INCIDENT
), m AS (
  SELECT 'Segurança' AS AREA, 'network_incidents_at_tier_2025' AS METRIC, '2025' AS PERIOD, i.NET AS VAL, x.VALUE * sh.SHARE AS BENCH,
         1 AS LO, LEAST(x.VALUE, 2 * x.VALUE * sh.SHARE) AS HI,
         'losses of network integrity at an impact tier vs ANACOM''s national count (' || x.VALUE::INT
         || ' in 2025) times SnowTelco''s share of mobile accesses; at most twice that (est.)' AS NOTE
  FROM i, sh, b x WHERE x.METRIC = 'incidents_meeting_thresholds' AND x.PERIOD = '2025'
  UNION ALL
  SELECT 'Segurança', 'network_incidents_public_2025', '2025', i.PUB, x.VALUE * sh.SHARE, 0, LEAST(x.VALUE, 2 * x.VALUE * sh.SHARE),
         'incidents in tiers I-IV (public notice) vs ANACOM''s ' || x.VALUE::INT || ' in 2025 times SnowTelco''s share of mobile accesses; at most twice that (est.)'
  FROM i, sh, b x WHERE x.METRIC = 'incidents_public_information' AND x.PERIOD = '2025'
  UNION ALL
  SELECT 'Segurança', 'cnpd_breach_notifications_share_2025_pct', '2025', 100 * i.PDB / x.VALUE, NULL, 0.5, 10,
         'SnowTelco''s personal data breach notifications as a share of all CNPD received in 2025 (' || x.VALUE::INT
         || ', all controllers); at most a tenth (est.)'
  FROM i, b x WHERE x.METRIC = 'cnpd_breach_notifications_total' AND x.PERIOD = '2025'
)
SELECT AREA, METRIC, PERIOD, ROUND(VAL, 2), ROUND(BENCH, 2), ROUND(LO, 2), ROUND(HI, 2),
       CASE WHEN VAL IS NULL THEN 'N/A' WHEN VAL BETWEEN LO AND HI THEN 'OK' ELSE 'OFF' END,
       ROUND(IFF(VAL IS NULL, NULL, IFF(VAL < LO, (LO - VAL) / NULLIF(HI - LO, 0), IFF(VAL > HI, (VAL - HI) / NULLIF(HI - LO, 0), 0))), 2),
       NOTE
FROM m;

SELECT AREA, METRIC, COUNT(*) AS QUARTERS, COUNT_IF(STATUS = 'OK') AS OK_QUARTERS,
       LISTAGG(PERIOD || ' ' || SNOWTELCO || ' vs ' || COALESCE(BENCHMARK::VARCHAR, LOW || '-' || HIGH), ' | ') WITHIN GROUP (ORDER BY PERIOD) AS DETAIL,
       MAX(GAP) AS WORST_GAP
FROM V_SCORECARD GROUP BY AREA, METRIC ORDER BY WORST_GAP DESC, AREA, METRIC;
