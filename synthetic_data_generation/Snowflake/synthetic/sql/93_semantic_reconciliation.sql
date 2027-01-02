-- =============================================================================
-- SnowTelco: the SID semantic views against the realism scorecard.
-- Recomputes every scorecard measure that SV_CUSTOMER_BASE, SV_REVENUE (its collections among them), SV_SALES,
-- SV_DIGITAL, SV_NETWORK (fixed usage among it), SV_CARE (its written complaints among them), SV_ASSURANCE,
-- SV_PARTNERS (roaming settled with partners) and SV_RISK (incidents notified to ANACOM and CNPD) cover,
-- with standard SQL over the semantic views (as Cortex Analyst queries them), and compares
-- it with V_SCORECARD, which measures the same thing on the world model the SID load
-- was rendered from. A measure that differs beyond its tolerance fails the check.
-- Builds SID_RAW.SYNTH.V_SEMANTIC_RECONCILIATION. Run after the semantic phase:
-- synth.py phase 'reconcile' rebuilds the scorecard first.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

CREATE OR REPLACE TABLE V_SEMANTIC_RECONCILIATION AS
WITH b AS (SELECT METRIC, PERIOD, VALUE FROM REF_USAGE_BENCHMARK),
-- Accesses at quarter end and ports in the quarter: the snapshot metrics take the last
-- month of each quarter by themselves. The mobile measures count mobile ports only.
q AS (
  SELECT quarter AS PERIOD, AGG(active_mobile_sims) AS SIMS, AGG(active_prepaid_sims) AS PREPAID, AGG(active_business_sims) AS BUSINESS,
         AGG(active_m2m_sims) AS M2M, AGG(active_fixed_broadband) AS BB, AGG(mobile_port_ins) AS P_IN, AGG(mobile_port_outs) AS P_OUT,
         AGG(fixed_port_ins) + AGG(fixed_port_outs) AS P_FIXED, AGG(active_fixed_voice) AS FIXED_VOICE
  FROM SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE
  GROUP BY quarter
),
-- Mobile numbers ported out to DIGI, in 2025 and in 1T-3T2026.
digi AS (
  SELECT IFF(PERIOD LIKE '2025%', '2025', '2026Q1-Q3') AS PERIOD, SUM(N) AS N
  FROM (SELECT quarter AS PERIOD, AGG(mobile_port_outs) AS N FROM SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE
        WHERE other_operator = 'DIGI' GROUP BY quarter)
  WHERE PERIOD BETWEEN '2025Q1' AND '2026Q3'
  GROUP BY 1
),
bundles AS (
  SELECT PERIOD, SUM(N) AS N, SUM(IFF(BUNDLE_CLASS = '2P', N, 0)) AS P2, SUM(IFF(BUNDLE_CLASS = '3P', N, 0)) AS P3,
         SUM(IFF(BUNDLE_CLASS = '4P/5P', N, 0)) AS P45
  FROM (SELECT quarter AS PERIOD, bundle_class AS BUNDLE_CLASS, AGG(active_bundle_subscriptions) AS N
        FROM SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE WHERE bundle_class IS NOT NULL GROUP BY quarter, bundle_class)
  GROUP BY PERIOD
),
-- 2025: net revenue per bundle subscriber-month, retail revenue, pay-TV technology mix.
arpu AS (
  SELECT bundle_class AS BUNDLE_CLASS, AGG(arpu_eur) AS ARPU
  FROM SID_ANALYTICS.SEMANTIC.SV_REVENUE WHERE year = 2025 AND bundle_class IS NOT NULL GROUP BY bundle_class
),
rev AS (
  SELECT AGG(net_billed_revenue) AS NET_BILLED, AGG(prepaid_revenue) AS PREPAID_NET, AGG(prepaid_topups_gross) AS PREPAID_GROSS,
         AGG(roaming_revenue) AS ROAMING, AGG(prior_period_roaming) AS ROAMING_LATE
  FROM SID_ANALYTICS.SEMANTIC.SV_REVENUE WHERE year = 2025
),
tv AS (
  SELECT SUM(IFF(COMPONENT_CODE = 'TV_SAT_100', N, 0)) AS SAT, SUM(N) AS N
  FROM (SELECT component_code AS COMPONENT_CODE, AGG(active_pay_tv) AS N
        FROM SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE WHERE year = 2025 GROUP BY component_code)
),
mkt AS (
  SELECT (SELECT VALUE FROM b WHERE METRIC = 'mobile_accesses_effective_use_excl_m2m' AND PERIOD = '2025Q4') AS MOB,
         (SELECT VALUE FROM b WHERE METRIC = 'fixed_bb_accesses' AND PERIOD = '2025Q4') AS FBB
),
-- 2025 sales (SV_SALES): deals by the year they were decided, leads by the year of first contact.
win AS (
  SELECT deal_segment_code AS SEG, AGG(won_deals) AS WON, AGG(lost_deals) AS LOST
  FROM SID_ANALYTICS.SEMANTIC.SV_SALES WHERE deal_type = 'Novo cliente' AND year = 2025 GROUP BY deal_segment_code
),
lost_to AS (
  SELECT competitor AS OP, AGG(lost_deals) AS N
  FROM SID_ANALYTICS.SEMANTIC.SV_SALES WHERE deal_status = 'Perdida' AND year = 2025 GROUP BY competitor
),
proc AS (
  SELECT public_procedure AS PROC, AGG(won_deals) AS N
  FROM SID_ANALYTICS.SEMANTIC.SV_SALES WHERE deal_status = 'Ganha' AND public_procedure IS NOT NULL AND year = 2025 GROUP BY public_procedure
),
leads25 AS (
  SELECT AGG(lead_conversion_rate) AS CONV, AGG(lost_leads_per_sale) AS LOST_PER_SALE FROM SID_ANALYTICS.SEMANTIC.SV_SALES WHERE year = 2025
),
-- Digital channels (SV_DIGITAL): accounts at the end of the data (November 2026), accounts
-- used in October 2026, invoices issued in December 2025, chats in 2025.
acct AS (
  SELECT party_type AS PARTY_TYPE, AGG(account_share) AS SHARE
  FROM SID_ANALYTICS.SEMANTIC.SV_DIGITAL WHERE month_label = '2026-11' GROUP BY party_type
),
acct_age AS (
  SELECT age_band AS AGE_BAND, AGG(account_share) AS SHARE
  FROM SID_ANALYTICS.SEMANTIC.SV_DIGITAL WHERE month_label = '2026-11' AND party_type = 'Pessoa singular' GROUP BY age_band
),
einv AS (SELECT AGG(einvoice_share_of_bills) AS V FROM SID_ANALYTICS.SEMANTIC.SV_DIGITAL WHERE month_label = '2025-12'),
mau AS (SELECT AGG(monthly_active_share) AS V FROM SID_ANALYTICS.SEMANTIC.SV_DIGITAL WHERE month_label = '2026-10'),
bot AS (SELECT AGG(virtual_assistant_resolution_rate) AS V FROM SID_ANALYTICS.SEMANTIC.SV_DIGITAL WHERE year = 2025),
-- Network (SV_NETWORK): sites with 5G and the 3.6 GHz share of 5G sites, fixed lines with
-- IPv6 and mobile lines on IPv4v6, at each quarter end (the snapshot metrics take the
-- quarter's last month by themselves); the growth of the customers' mobile data
-- (mobile_usage_months: the subscribers' usage, as the scorecard measures it, not the
-- cells' traffic, which also carries roamers and crowds); the sites' mains power back by
-- 22:30 and by midnight of the blackout.
net AS (
  SELECT quarter AS PERIOD, AGG(share_of_sites_with_5g) AS S5G, AGG(n78_share_of_5g_sites) AS N78, AGG(dual_stack_share) AS V6,
         AGG(mobile_dual_stack_share) AS MV6
  FROM SID_ANALYTICS.SEMANTIC.SV_NETWORK GROUP BY quarter
),
mob AS (
  SELECT quarter AS PERIOD, AGG(mobile_data_tb) AS TB FROM SID_ANALYTICS.SEMANTIC.SV_NETWORK WHERE quarter IN ('2025Q2', '2026Q2') GROUP BY quarter
),
blackout AS (
  SELECT (SELECT AGG(power_failure_alarms) FROM SID_ANALYTICS.SEMANTIC.SV_NETWORK
          WHERE alarm_event_kind = 'Apagão' AND alarm_cleared_ts <= '2025-04-28 22:30:00') AS BACK_2230,
         (SELECT AGG(power_failure_alarms) FROM SID_ANALYTICS.SEMANTIC.SV_NETWORK
          WHERE alarm_event_kind = 'Apagão' AND alarm_cleared_ts <= '2025-04-29 00:00:00') AS BACK_0000,
         (SELECT AGG(power_failure_alarms) FROM SID_ANALYTICS.SEMANTIC.SV_NETWORK WHERE alarm_event_kind = 'Apagão') AS N
),
-- Contact centre (SV_CARE): the helpline queues in 2025 (service level on days without a
-- storm, fire, the blackout or the SIM-swap wave; abandonment outside the blackout week),
-- contacts started in 2025, the agents' rosters and employment in 2025, agents per supervisor
-- at the end of the data and full-month base pay of SnowTelco's own full-time agents in 2024.
-- Occupancy is the view's share of shift time over the available time the sector reports:
-- the in-shift shrinkage of care_rules.csv is not in SID.
care_q AS (
  SELECT (SELECT AGG(service_level_60s) FROM SID_ANALYTICS.SEMANTIC.SV_CARE WHERE year = 2025 AND is_event_day = FALSE) AS SL,
         (SELECT AGG(abandonment_rate) FROM SID_ANALYTICS.SEMANTIC.SV_CARE
          WHERE year = 2025 AND calendar_day NOT BETWEEN '2025-04-28' AND '2025-05-02') AS AB,
         (SELECT AGG(average_speed_of_answer_s) FROM SID_ANALYTICS.SEMANTIC.SV_CARE WHERE year = 2025) AS ASA,
         (SELECT AGG(occupancy_of_shift_time) FROM SID_ANALYTICS.SEMANTIC.SV_CARE WHERE year = 2025) AS OCC,
         (SELECT AGG(avg_call_handling_minutes) FROM SID_ANALYTICS.SEMANTIC.SV_CARE WHERE year = 2025 AND channel = 'Linha de apoio') AS AHT,
         (SELECT AGG(first_contact_resolution_rate) FROM SID_ANALYTICS.SEMANTIC.SV_CARE WHERE year = 2025) AS FCR,
         (SELECT MAX(IFF(RULE_CODE = 'CC_IN_SHIFT_SHRINKAGE_PCT', VALUE, NULL)) / 100 FROM REF_CARE_RULE) AS SHRINK
),
care_s AS (
  SELECT (SELECT AGG(absenteeism_rate) FROM SID_ANALYTICS.SEMANTIC.SV_CARE WHERE year = 2025 AND agent_role = 'Assistente') AS ABSENT,
         (SELECT AGG(outsourced_share_of_shift_hours) FROM SID_ANALYTICS.SEMANTIC.SV_CARE WHERE year = 2025 AND agent_role = 'Assistente') AS OUTSOURCED,
         (SELECT AGG(turnover_rate) FROM SID_ANALYTICS.SEMANTIC.SV_CARE
          WHERE year = 2025 AND agent_role = 'Assistente' AND contract_type = 'Sem termo') AS TURNOVER,
         (SELECT AGG(agents_per_supervisor) FROM SID_ANALYTICS.SEMANTIC.SV_CARE WHERE month_label = '2026-11') AS SPAN,
         (SELECT AGG(average_full_month_base_pay) FROM SID_ANALYTICS.SEMANTIC.SV_CARE
          WHERE year = 2024 AND agent_role = 'Assistente' AND is_part_time = FALSE) AS PAY
),
-- Assurance (SV_ASSURANCE): each SLA tier's mean monthly availability per quarter (the
-- scorecard keeps the complete quarters).
sla_q AS (
  SELECT quarter AS PERIOD, sla_tier AS TIER, AGG(avg_availability_pct) AS AV
  FROM SID_ANALYTICS.SEMANTIC.SV_ASSURANCE
  GROUP BY quarter, sla_tier
),
-- Written complaints (SV_CARE), by the day they were filed: the 2025 rate per 1,000 customers
-- active at the month ends (SV_CUSTOMER_BASE), the quarterly share of ANACOM's complaints against
-- the 2025 share, the subject and channel mix, the storm complaints after Kristin and the replies
-- within 15 working days.
cmp_y AS (
  SELECT (SELECT AGG(complaint_count) FROM SID_ANALYTICS.SEMANTIC.SV_CARE WHERE year = 2025) AS N25,
         (SELECT AGG(on_time_reply_rate) FROM SID_ANALYTICS.SEMANTIC.SV_CARE WHERE year = 2025) AS ON_TIME,
         (SELECT AGG(complaint_count) FROM SID_ANALYTICS.SEMANTIC.SV_CARE
          WHERE complaint_cause = 'serviço fixo ainda não reposto depois da tempestade' AND calendar_day < '2026-07-16') AS STORM,
         (SELECT AVG(N) FROM (SELECT month, AGG(active_customers) AS N FROM SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE WHERE year = 2025 GROUP BY month)) AS CUSTOMERS,
         (SELECT MAX(VALUE) FROM b WHERE METRIC = 'complaints_electronic_comms_total' AND PERIOD = '2025') AS M25
),
cmp_q AS (SELECT quarter AS PERIOD, AGG(complaint_count) AS N FROM SID_ANALYTICS.SEMANTIC.SV_CARE GROUP BY quarter),
cmp_s AS (SELECT complaint_subject AS SUBJECT, AGG(complaint_count) AS N FROM SID_ANALYTICS.SEMANTIC.SV_CARE WHERE year = 2025 GROUP BY complaint_subject),
cmp_c AS (
  SELECT '2025' AS PERIOD, complaint_channel AS CHANNEL, AGG(complaint_count) AS N FROM SID_ANALYTICS.SEMANTIC.SV_CARE WHERE year = 2025 GROUP BY complaint_channel
  UNION ALL
  SELECT quarter, complaint_channel, AGG(complaint_count) FROM SID_ANALYTICS.SEMANTIC.SV_CARE WHERE quarter IN ('2026Q1', '2026Q2') GROUP BY quarter, complaint_channel
),
-- Collections (SV_REVENUE): direct debits due in 2025 that failed at the first presentation. Roaming
-- settled with partners (SV_PARTNERS): inbound over outbound data and voice by quarter, and outbound
-- data in the third quarter of 2025 over the second.
pay AS (SELECT AGG(direct_debit_failure_rate) AS DD_FAILED FROM SID_ANALYTICS.SEMANTIC.SV_REVENUE WHERE year = 2025),
roam AS (
  SELECT quarter AS PERIOD, AGG(roaming_in_to_out_data_ratio) AS DATA_RATIO, AGG(roaming_in_to_out_voice_ratio) AS VOICE_RATIO,
         AGG(outbound_roaming_gb) AS OUT_GB
  FROM SID_ANALYTICS.SEMANTIC.SV_PARTNERS GROUP BY quarter
),
-- Usage (SV_NETWORK): fixed internet GB and fixed voice minutes per line active the whole month,
-- as ANACOM's per-access figures are; outbound roaming data (what the partners bill, SV_PARTNERS)
-- per mobile line-month without M2M.
fix_q AS (
  SELECT quarter AS PERIOD, AGG(avg_fixed_gb_per_line) AS GB
  FROM SID_ANALYTICS.SEMANTIC.SV_NETWORK WHERE fixed_service = 'Internet fixa' GROUP BY quarter
),
fix_y AS (
  SELECT AGG(avg_fixed_voice_minutes_per_line) AS MIN_LINE FROM SID_ANALYTICS.SEMANTIC.SV_NETWORK WHERE fixed_service = 'Voz fixa' AND year = 2025
),
ro_y AS (
  SELECT (SELECT AGG(outbound_roaming_gb) FROM SID_ANALYTICS.SEMANTIC.SV_PARTNERS WHERE year = 2025)
         / NULLIF((SELECT AGG(mobile_line_months) FROM SID_ANALYTICS.SEMANTIC.SV_NETWORK WHERE year = 2025 AND is_m2m_usage = FALSE), 0) AS GB_LINE
),
-- Security (SV_RISK): losses of network integrity and public notices, and personal data breaches
-- notified to CNPD, in the year they were notified.
sec AS (
  SELECT AGG(network_integrity_incidents) AS NET, AGG(public_network_incidents) AS PUB, AGG(cnpd_notifications) AS PDB
  FROM SID_ANALYTICS.SEMANTIC.SV_RISK WHERE notified_year = 2025
),
-- (area, metric, period, value from the semantic views, tolerance, note)
m AS (
  SELECT 'Mercado' AS AREA, 'prepaid_share_pct' AS METRIC, q.PERIOD, 100 * q.PREPAID / q.SIMS AS VAL, 0.01 AS TOL,
         'active_prepaid_sims / active_mobile_sims' AS FROM_VIEWS
  FROM q
  UNION ALL
  SELECT 'Mercado', 'business_share_pct', q.PERIOD, 100 * q.BUSINESS / q.SIMS, 0.01, 'active_business_sims / active_mobile_sims' FROM q
  UNION ALL
  SELECT 'Mercado', 'm2m_share_pct', q.PERIOD, 100 * q.M2M / (q.SIMS + q.M2M), 0.01, 'm2m_share_of_mobile' FROM q
  UNION ALL
  SELECT 'Mercado', 'mobile_market_share_pct', q.PERIOD, 100 * q.SIMS / b.VALUE, 0.01, 'active_mobile_sims over ANACOM accesses'
  FROM q JOIN b ON b.METRIC = 'mobile_accesses_effective_use_excl_m2m' AND b.PERIOD = q.PERIOD
  UNION ALL
  SELECT 'Mercado', 'fixed_bb_market_share_pct', q.PERIOD, 100 * q.BB / b.VALUE, 0.01, 'active_fixed_broadband over ANACOM accesses'
  FROM q JOIN b ON b.METRIC = 'fixed_bb_accesses' AND b.PERIOD = q.PERIOD
  UNION ALL
  SELECT 'Mercado', 'mobile_base_growth_vs_market_pp', q.PERIOD,
         100 * (q.SIMS / LAG(q.SIMS) OVER (ORDER BY q.PERIOD) - 1) - 100 * (b.VALUE / LAG(b.VALUE) OVER (ORDER BY q.PERIOD) - 1), 0.01,
         'quarterly growth of active_mobile_sims minus market growth'
  FROM q JOIN b ON b.METRIC = 'mobile_accesses_effective_use_excl_m2m' AND b.PERIOD = q.PERIOD
  UNION ALL
  SELECT 'Mercado', 'porting_involvement_vs_share', q.PERIOD, ((q.P_IN + q.P_OUT) / bp.VALUE) / (2 * q.SIMS / bm.VALUE), 0.01,
         '(mobile_port_ins + mobile_port_outs) over ANACOM ports, over twice the SIM share'
  FROM q JOIN b bp ON bp.METRIC = 'mobile_numbers_ported' AND bp.PERIOD = q.PERIOD
  JOIN b bm ON bm.METRIC = 'mobile_accesses_effective_use_excl_m2m' AND bm.PERIOD = q.PERIOD
  UNION ALL
  SELECT 'Mercado', 'port_in_to_out_ratio', q.PERIOD, q.P_IN / NULLIF(q.P_OUT, 0), 0.01, 'mobile_port_ins over mobile_port_outs' FROM q
  UNION ALL
  SELECT 'Mercado', 'fixed_porting_involvement_vs_share', q.PERIOD, q.P_FIXED / (2 * q.FIXED_VOICE / ba.VALUE * bp.VALUE), 0.01,
         '(fixed_port_ins + fixed_port_outs) over twice the geographic numbers ported times the active_fixed_voice share'
  FROM q JOIN b bp ON bp.METRIC = 'fixed_geographic_numbers_ported' AND bp.PERIOD = q.PERIOD
  JOIN b ba ON ba.METRIC = 'fixed_voice_access_installed_total' AND ba.PERIOD = IFF(q.PERIOD < '2025Q1', '2024Q4', '2025Q4')
  WHERE q.PERIOD <> '2025Q4'
  UNION ALL
  SELECT 'Mercado', 'mobile_ports_to_digi', d.PERIOD, d.N, 0.5, 'mobile_port_outs with ports.other_operator = DIGI'
  FROM digi d
  UNION ALL
  SELECT 'Ofertas', 'bundle_share_2p_pct', x.PERIOD, 100 * x.P2 / x.N, 0.01, 'active_bundle_subscriptions by bundle_class' FROM bundles x
  UNION ALL
  SELECT 'Ofertas', 'bundle_share_3p_pct', x.PERIOD, 100 * x.P3 / x.N, 0.01, 'active_bundle_subscriptions by bundle_class' FROM bundles x
  UNION ALL
  SELECT 'Ofertas', 'bundle_share_4p_5p_pct', x.PERIOD, 100 * x.P45 / x.N, 0.01, 'active_bundle_subscriptions by bundle_class' FROM bundles x
  UNION ALL
  -- SID ties discounts to the bill, not to one subscription (21_facts_revenue.sql spreads them
  -- by rule), so ARPU per bundle class matches the world model's own links within 0.5%.
  SELECT 'Receita', 'bundle_arpu_' || DECODE(a.BUNDLE_CLASS, '2P', '2p', '3P', '3p', '4P/5P', '4p_5p') || '_eur_month', '2025', a.ARPU,
         0.005 * a.ARPU, 'arpu_eur by bundle_class, 2025'
  FROM arpu a
  UNION ALL
  -- The scorecard nets top-ups at 23%; the semantic layer uses each region's VAT rate, so the
  -- comparison takes gross top-ups at 23% as well.
  SELECT 'Receita', 'retail_revenue_share_vs_access_share', '2025',
         ((rev.NET_BILLED + rev.PREPAID_GROSS / 1.23) / 1000 / b.VALUE) / ((q.SIMS / mkt.MOB + q.BB / mkt.FBB) / 2), 0.01,
         'net_billed_revenue + prepaid_topups_gross / 1.23 (retail_revenue with regional VAT: '
           || ROUND((rev.NET_BILLED + rev.PREPAID_NET) / 1e6, 1) || ' M EUR)'
  FROM rev, mkt, q, b WHERE q.PERIOD = '2025Q4' AND b.METRIC = 'retail_revenue_electronic_comms_keur' AND b.PERIOD = '2025'
  UNION ALL
  SELECT 'Receita', 'roaming_billed_late_share_pct', '2025', 100 * rev.ROAMING_LATE / rev.ROAMING, 0.01,
         'prior_period_roaming / roaming_revenue, months billed in 2025' FROM rev
  UNION ALL
  SELECT 'TV', 'pay_tv_satellite_share_pct', '2025', 100 * tv.SAT / tv.N, 0.01, 'active_pay_tv by component_code, end of 2025' FROM tv
  UNION ALL
  SELECT 'Vendas', 'b2b_win_rate_corp_pub_pct', '2025', 100 * SUM(IFF(SEG IN ('CORP', 'PUB'), WON, 0)) / NULLIF(SUM(IFF(SEG IN ('CORP', 'PUB'), WON + LOST, 0)), 0), 0.01,
         'won_deals / (won_deals + lost_deals), new business, CORP and PUB' FROM win
  UNION ALL
  SELECT 'Vendas', 'b2b_win_rate_soho_sme_pct', '2025', 100 * SUM(IFF(SEG IN ('SOHO', 'SME'), WON, 0)) / NULLIF(SUM(IFF(SEG IN ('SOHO', 'SME'), WON + LOST, 0)), 0), 0.01,
         'won_deals / (won_deals + lost_deals), new business, SOHO and SME' FROM win
  UNION ALL
  SELECT 'Vendas', 'lost_deals_won_by_' || LOWER(OP) || '_pct', '2025', 100 * N / SUM(N) OVER (), 0.01, 'lost_deals by competitor' FROM lost_to
  UNION ALL
  SELECT 'Vendas', 'public_contracts_won_' || DECODE(PROC, 'Ajuste direto', 'ajuste_direto', 'Consulta prévia', 'consulta_previa', 'Concurso público', 'concurso_publico') || '_pct',
         '2025', 100 * N / SUM(N) OVER (), 0.01, 'won_deals by public_procedure' FROM proc
  UNION ALL
  SELECT 'Vendas', 'lead_conversion_pct', '2025', 100 * CONV, 0.01, 'lead_conversion_rate' FROM leads25
  UNION ALL
  SELECT 'Vendas', 'lost_leads_per_sale', '2025', LOST_PER_SALE, 0.01, 'lost_leads_per_sale' FROM leads25
  UNION ALL
  SELECT 'Digital', 'einvoice_share_of_bills_pct', '2025', 100 * V, 0.01, 'einvoice_share_of_bills, invoices issued in December 2025' FROM einv
  UNION ALL
  SELECT 'Digital', 'account_share_persons_pct', '2026-11', 100 * SHARE, 0.01, 'account_share, party_type Pessoa singular' FROM acct
  WHERE PARTY_TYPE = 'Pessoa singular'
  UNION ALL
  SELECT 'Digital', 'account_share_organisations_pct', '2026-11', 100 * SHARE, 0.01, 'account_share, party_type Organização' FROM acct
  WHERE PARTY_TYPE = 'Organização'
  UNION ALL
  SELECT 'Digital', 'account_share_age_65_74_vs_25_34_ratio', '2026-11',
         MAX(IFF(AGE_BAND = '65-74', SHARE, NULL)) / NULLIF(MAX(IFF(AGE_BAND = '25-34', SHARE, NULL)), 0), 0.01,
         'account_share of persons by age_band: 65-74 over 25-34' FROM acct_age
  UNION ALL
  SELECT 'Digital', 'monthly_active_accounts_pct', '2026-10', 100 * V, 0.01, 'monthly_active_share, October 2026' FROM mau
  UNION ALL
  SELECT 'Digital', 'chats_resolved_by_virtual_assistant_pct', '2025', 100 * V, 0.01, 'virtual_assistant_resolution_rate, chats in 2025' FROM bot
  UNION ALL
  SELECT 'Rede', 'sites_with_5g_pct', PERIOD, 100 * S5G, 0.01, 'share_of_sites_with_5g, end of the quarter' FROM net WHERE PERIOD = '2025Q3'
  UNION ALL
  SELECT 'Rede', 'n78_share_of_5g_sites_pct', PERIOD, 100 * N78, 0.01, 'n78_share_of_5g_sites, end of the quarter' FROM net WHERE PERIOD = '2026Q2'
  UNION ALL
  SELECT 'Rede', 'fixed_dual_stack_ipv6_pct', PERIOD, 100 * V6, 0.01, 'dual_stack_share, end of the quarter' FROM net
  UNION ALL
  SELECT 'Rede', 'mobile_dual_stack_ipv6_pct', PERIOD, 100 * MV6, 0.01, 'mobile_dual_stack_share, end of the quarter' FROM net
  UNION ALL
  SELECT 'Rede', 'mobile_data_traffic_growth_yoy_pct', '2026Q2',
         100 * (MAX(IFF(PERIOD = '2026Q2', TB, NULL)) / NULLIF(MAX(IFF(PERIOD = '2025Q2', TB, NULL)), 0) - 1), 0.01,
         'mobile_data_tb of 2026Q2 over 2025Q2 (the customers'' own usage)' FROM mob
  UNION ALL
  SELECT 'Eventos', 'blackout_power_back_by_2230_pct', '2025-04-28', 100 * BACK_2230 / NULLIF(N, 0), 0.01,
         'power_failure_alarms of the blackout (alarm_event_kind Apagão) cleared by 22:30, over all of them' FROM blackout
  UNION ALL
  SELECT 'Eventos', 'blackout_power_back_by_midnight_pct', '2025-04-28', 100 * BACK_0000 / NULLIF(N, 0), 0.01,
         'power_failure_alarms of the blackout cleared by midnight, over all of them' FROM blackout
  UNION ALL
  SELECT 'Atendimento', 'calls_answered_60s_normal_days_pct', '2025', 100 * SL, 0.01, 'service_level_60s on days.is_event_day FALSE' FROM care_q
  UNION ALL
  SELECT 'Atendimento', 'calls_abandoned_pct', '2025', 100 * AB, 0.01, 'abandonment_rate outside 28 April-2 May 2025' FROM care_q
  UNION ALL
  SELECT 'Atendimento', 'time_to_answer_s', '2025', ASA, 0.01, 'average_speed_of_answer_s' FROM care_q
  UNION ALL
  SELECT 'Atendimento', 'voice_agent_occupancy_pct', '2025', 100 * OCC / NULLIF(1 - SHRINK, 0), 0.01,
         'occupancy_of_shift_time over (1 - CC_IN_SHIFT_SHRINKAGE_PCT)' FROM care_q
  UNION ALL
  SELECT 'Atendimento', 'inbound_call_handling_min', '2025', AHT, 0.01, 'avg_call_handling_minutes of helpline calls' FROM care_q
  UNION ALL
  SELECT 'Atendimento', 'first_contact_resolution_pct', '2025', 100 * FCR, 0.01, 'first_contact_resolution_rate' FROM care_q
  UNION ALL
  SELECT 'Atendimento', 'absenteeism_pct', '2025', 100 * ABSENT, 0.01, 'absenteeism_rate of agents' FROM care_s
  UNION ALL
  SELECT 'Atendimento', 'outsourced_agent_hours_pct', '2025', 100 * OUTSOURCED, 0.01, 'outsourced_share_of_shift_hours of agents' FROM care_s
  UNION ALL
  SELECT 'Atendimento', 'permanent_agent_turnover_pct', '2025', 100 * TURNOVER, 0.01, 'turnover_rate of permanent agents' FROM care_s
  UNION ALL
  SELECT 'Atendimento', 'agents_per_supervisor', '2026-11', SPAN, 0.01, 'agents_per_supervisor on the last day of the data' FROM care_s
  UNION ALL
  SELECT 'Atendimento', 'agent_base_pay_eur_month', '2024', PAY, 0.01, 'average_full_month_base_pay of full-time agents, 2024' FROM care_s
  UNION ALL
  SELECT 'Garantia', IFF(TIER = 'Ouro', 'sla_ouro_mean_availability_pct', 'sla_prata_mean_availability_pct'), PERIOD, AV, 0.01,
         'avg_availability_pct by sla_tier' FROM sla_q
  UNION ALL
  SELECT 'Reclamações', 'complaints_per_1000_customers', '2025', 1000 * N25 / CUSTOMERS, 0.01,
         'complaint_count over the mean active_customers (SV_CUSTOMER_BASE) at the 2025 month ends' FROM cmp_y
  UNION ALL
  SELECT 'Reclamações', 'complaints_share_of_market_vs_2025_x', bq.PERIOD, (COALESCE(q.N, 0) / bq.VALUE) / (y.N25 / y.M25), 0.01,
         'complaint_count by quarter over ANACOM''s, against the 2025 share'
  FROM b bq CROSS JOIN cmp_y y LEFT JOIN cmp_q q ON q.PERIOD = bq.PERIOD
  WHERE bq.METRIC = 'complaints_electronic_comms_total' AND bq.PERIOD LIKE '20%Q%'
  UNION ALL
  SELECT 'Reclamações', 'complaints_subject_' || k.KEY || '_pct', '2025', 100 * COALESCE(s.N, 0) / y.N25, 0.01, 'complaint_count by complaint_subject'
  FROM (SELECT column1 AS SUBJECT, column2 AS KEY FROM VALUES ('Faturação', 'billing'), ('Avarias', 'service_faults'), ('Contratação', 'contracting'),
          ('Assistência técnica', 'technical_assistance'), ('Cessação do contrato', 'cancellation')) k
  CROSS JOIN cmp_y y LEFT JOIN cmp_s s ON s.SUBJECT = k.SUBJECT
  UNION ALL
  SELECT 'Reclamações', 'complaints_channel_' || k.KEY || '_pct', c.PERIOD, 100 * c.N / SUM(c.N) OVER (PARTITION BY c.PERIOD), 0.01,
         'complaint_count by complaint_channel'
  FROM cmp_c c
  JOIN (SELECT column1 AS CHANNEL, column2 AS KEY FROM VALUES ('Livro de Reclamações Eletrónico', 'electronic_book'),
          ('Livro de Reclamações em papel', 'paper_book'), ('Serviço de reclamações da ANACOM', 'anacom_service')) k ON k.CHANNEL = c.CHANNEL
  UNION ALL
  SELECT 'Reclamações', 'storm_complaints_to_2026_07_15', '2026', STORM, 0.01, 'complaint_count of the storm cause filed by 15 July 2026' FROM cmp_y
  UNION ALL
  SELECT 'Reclamações', 'complaints_replied_within_15_working_days_pct', '2025', 100 * ON_TIME, 0.01, 'on_time_reply_rate' FROM cmp_y
  UNION ALL
  SELECT 'Pagamentos', 'direct_debit_failed_pct', '2025', 100 * DD_FAILED, 0.01, 'direct_debit_failure_rate (SV_REVENUE)' FROM pay
  UNION ALL
  SELECT 'Roaming', 'roaming_in_to_out_internet_ratio_x', PERIOD, DATA_RATIO, 0.01, 'roaming_in_to_out_data_ratio by quarter (SV_PARTNERS)' FROM roam
  UNION ALL
  SELECT 'Roaming', 'roaming_in_to_out_voice_ratio_x', PERIOD, VOICE_RATIO, 0.01, 'roaming_in_to_out_voice_ratio by quarter (SV_PARTNERS)' FROM roam
  UNION ALL
  SELECT 'Roaming', 'roaming_out_q3_vs_q2_x', '2025', MAX(IFF(PERIOD = '2025Q3', OUT_GB, NULL)) / MAX(IFF(PERIOD = '2025Q2', OUT_GB, NULL)), 0.01,
         'outbound_roaming_gb of 2025Q3 over 2025Q2 (SV_PARTNERS)' FROM roam
  UNION ALL
  SELECT 'Roaming', 'roaming_out_gb_per_access_month', '2025', GB_LINE, 0.01,
         'outbound_roaming_gb (SV_PARTNERS) over mobile_line_months without M2M (SV_NETWORK), 2025' FROM ro_y
  UNION ALL
  SELECT 'Uso', 'fixed_bb_gb_per_access_month', PERIOD, GB, 0.01, 'avg_fixed_gb_per_line of fixed internet by quarter (SV_NETWORK)' FROM fix_q
  UNION ALL
  SELECT 'Uso', 'fixed_voice_minutes_per_access_month', '2025', MIN_LINE, 0.01, 'avg_fixed_voice_minutes_per_line, 2025 (SV_NETWORK)' FROM fix_y
  UNION ALL
  SELECT 'Segurança', 'network_incidents_at_tier_2025', '2025', NET, 0, 'network_integrity_incidents by notified_year (SV_RISK)' FROM sec
  UNION ALL
  SELECT 'Segurança', 'network_incidents_public_2025', '2025', PUB, 0, 'public_network_incidents by notified_year (SV_RISK)' FROM sec
  UNION ALL
  SELECT 'Segurança', 'cnpd_breach_notifications_share_2025_pct', '2025', 100 * sec.PDB / b.VALUE, 0.01,
         'cnpd_notifications by notified_year (SV_RISK) over all CNPD received in 2025'
  FROM sec, b WHERE b.METRIC = 'cnpd_breach_notifications_total' AND b.PERIOD = '2025'
)
SELECT m.AREA::VARCHAR AS AREA, m.METRIC::VARCHAR AS METRIC, m.PERIOD::VARCHAR AS PERIOD, ROUND(m.VAL, 4) AS SEMANTIC_VIEWS, s.SNOWTELCO AS SCORECARD,
       ROUND(m.VAL - s.SNOWTELCO, 4) AS DIFF, ROUND(m.TOL, 4) AS TOLERANCE,
       COALESCE(ABS(ROUND(m.VAL, 2) - s.SNOWTELCO) <= m.TOL, m.VAL IS NULL AND s.SNOWTELCO IS NULL) AS RECONCILED,
       s.BENCHMARK, s.LOW, s.HIGH, s.STATUS AS BENCHMARK_STATUS, m.FROM_VIEWS::VARCHAR AS FROM_VIEWS
FROM m JOIN V_SCORECARD s ON s.METRIC = m.METRIC AND s.PERIOD = m.PERIOD;

SELECT IFF(COALESCE(COUNT(*) > 0 AND COUNT_IF(NOT COALESCE(RECONCILED, FALSE)) = 0, FALSE),
           'OK (semantic reconciliation): ' || COUNT(*) || ' measures of ' || COUNT(DISTINCT METRIC) || ' metrics match the scorecard',
           'CHECK FAILED (semantic reconciliation): ' || COALESCE(COUNT_IF(NOT COALESCE(RECONCILED, FALSE)), 0) || ' of ' || COUNT(*)
             || ' measures differ from the scorecard: '
             || COALESCE(LISTAGG(IFF(NOT COALESCE(RECONCILED, FALSE), METRIC || ' ' || PERIOD || ' ' || COALESCE(SEMANTIC_VIEWS::VARCHAR, 'n/a') || ' vs '
                                     || COALESCE(SCORECARD::VARCHAR, 'n/a'), NULL), ', '), 'no measures computed'))
FROM V_SEMANTIC_RECONCILIATION;

SELECT AREA, METRIC, COUNT(*) AS PERIODS, COUNT_IF(RECONCILED) AS RECONCILED, MAX(ABS(DIFF)) AS MAX_ABS_DIFF,
       LISTAGG(PERIOD || ' ' || SEMANTIC_VIEWS || ' vs ' || SCORECARD, ' | ') WITHIN GROUP (ORDER BY PERIOD) AS DETAIL
FROM V_SEMANTIC_RECONCILIATION GROUP BY AREA, METRIC ORDER BY AREA, METRIC;
