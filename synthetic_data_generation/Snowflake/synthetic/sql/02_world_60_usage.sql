-- =============================================================================
-- SnowTelco world model, part 6: usage per line per month and per day.
-- Calibration (ANACOM): mobile broadband 17.7 GB/user/month (4Q2025, +37% y/y),
-- fixed broadband 323 GB/access/month (4Q2025), 5G ~22% of mobile traffic (3Q2025).
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- Lines active in each month, with the fraction of the month they were active.
CREATE OR REPLACE TABLE W_LINE_MONTH AS
SELECT l.LINE_N, l.CUST_N, l.LINE_TYPE, l.COMPONENT, l.OFFER_CODE, m.MONTH_START, m.MONTH_IDX,
       (DATEDIFF(day, GREATEST(l.START_DATE, m.MONTH_START), LEAST(COALESCE(l.END_DATE, m.MONTH_END), m.MONTH_END)) + 1)
         / m.DAYS_IN_MONTH AS ACTIVE_FRACTION,
       GREATEST(l.START_DATE, m.MONTH_START) AS ACT_FROM,
       LEAST(COALESCE(l.END_DATE, m.MONTH_END), m.MONTH_END) AS ACT_TO
FROM W_LINE l
JOIN W_MONTH m ON l.START_DATE <= m.MONTH_END AND COALESCE(l.END_DATE, '9999-12-31') >= m.MONTH_START
WHERE l.LINE_TYPE IN ('MOBILE', 'BROADBAND', 'FIXED_VOICE');

-- Per-line usage propensity (fixed for the line's life) and monthly usage.
CREATE OR REPLACE TABLE W_USAGE_MONTH AS
WITH handset AS (
  SELECT DISTINCT LINE_N FROM W_DEVICE WHERE DEVICE_TYPE = 'HANDSET'
), fx AS (
  -- Share of the month the home's fixed access was cut by a storm or fire (W_FIXED_OUTAGE).
  SELECT f.CUST_N, m.MONTH_START,
         LEAST(1, SUM(DATEDIFF(minute, GREATEST(f.DOWN_FROM, m.MONTH_START::TIMESTAMP_NTZ),
                               LEAST(f.DOWN_TO, DATEADD(day, 1, m.MONTH_END)::TIMESTAMP_NTZ))) / (1440 * m.DAYS_IN_MONTH)) AS FIXED_DOWN_FRAC
  FROM W_FIXED_OUTAGE f JOIN W_MONTH m ON f.DOWN_FROM < DATEADD(day, 1, m.MONTH_END) AND f.DOWN_TO > m.MONTH_START
  GROUP BY f.CUST_N, m.MONTH_START, m.DAYS_IN_MONTH
), offer AS (
  -- Free unlimited mobile data for a month in the hardest-hit districts after a storm
  -- (after Kristin MEO, NOS and Vodafone gave 30 days; SnowTelco does the same).
  SELECT DISTINCT c.CUST_N, DATE_TRUNC(month, DATEADD(day, 15, w.HIT_FROM))::DATE AS MONTH_START
  FROM W_WEATHER_EVENT w
  JOIN W_WEATHER_AREA a ON a.EVENT_KEY = w.EVENT_KEY AND a.P_MAINS >= 0.4
  JOIN W_CUSTOMER c ON c.DICOFRE = a.DICOFRE
  WHERE w.UNLIMITED_DATA_DAYS > 0
), lm AS (
  SELECT lm.*, c.CUST_TYPE, c.AGE_AT_START, c.IS_IRSF_VICTIM, h.LINE_N IS NOT NULL AS HAS_HANDSET,
         COALESCE(fx.FIXED_DOWN_FRAC, 0) AS FIXED_DOWN_FRAC, o.CUST_N IS NOT NULL AS UNLIMITED_OFFER
  FROM W_LINE_MONTH lm
  JOIN W_CUSTOMER c ON c.CUST_N = lm.CUST_N
  LEFT JOIN handset h ON h.LINE_N = lm.LINE_N
  LEFT JOIN fx ON fx.CUST_N = lm.CUST_N AND fx.MONTH_START = lm.MONTH_START
  LEFT JOIN offer o ON o.CUST_N = lm.CUST_N AND o.MONTH_START = lm.MONTH_START
), base AS (
  SELECT lm.*,
         -- Median GB by plan; long-tailed spread per line; +3%/month traffic growth (~+37%/year).
         -- (x1.30: also covers the use cut by the speed limit on capped plans, below.)
         CASE WHEN lm.COMPONENT IN ('MOBILE_UNL', 'MOBILE_POOL') THEN 24 WHEN lm.COMPONENT = 'MOBILE_50GB' THEN 16
              WHEN lm.COMPONENT = 'MOBILE_30GB' THEN 11 WHEN lm.COMPONENT = 'MOBILE_20GB' THEN 8 WHEN lm.COMPONENT = 'MOBILE_10GB' THEN 5
              WHEN lm.COMPONENT = 'MOBILE_PREPAID' THEN 4 WHEN lm.COMPONENT = 'M2M_1GB' THEN 0.05 ELSE 0 END
           * 1.30 * EXP(0.75 * SYN_N(lm.LINE_N, 'gbprop')) * POWER(1.03, lm.MONTH_IDX - 15)
           * IFF(lm.AGE_AT_START < 30, 1.6, IFF(lm.AGE_AT_START > 65, 0.45, 1.0)) AS GB_MEDIAN,
         -- Voice medians by plan, calibrated to ANACOM's ~200-210 min per access per month (2024-2025).
         CASE WHEN lm.COMPONENT IN ('MOBILE_UNL', 'MOBILE_POOL', 'MOBILE_20GB') THEN 242 WHEN lm.COMPONENT = 'MOBILE_PREPAID' THEN 66
              WHEN lm.COMPONENT = 'M2M_1GB' THEN 0 ELSE 148 END
           * EXP(0.65 * SYN_N(lm.LINE_N, 'minprop')) * IFF(lm.AGE_AT_START > 65, 1.25, 1.0) AS MIN_MEDIAN,
         -- Outbound roaming (ANACOM 2025: 59.6k TB used abroad, ~0.38 GB per mobile access a
         -- month, ~2.9% of domestic traffic). Holiday trips follow INE's residents' trips abroad
         -- (2025: 0.71M in Q1, 0.98M in Q2, 1.3M in Q3, ~0.87M in Q4): ~4-5% of lines travel in a
         -- winter month, ~6-7% in spring and autumn, 8% in July and 10% in August, for longer in
         -- summer; business lines twice as often. About 1.5% of lines roam most months
         -- (cross-border workers, students and family abroad), always to the same country (est.).
         -- A trip is one stretch of days inside the active month.
         lm.LINE_TYPE = 'MOBILE' AND lm.COMPONENT <> 'M2M_1GB' AND SYN_U(lm.LINE_N, 'froam') < 0.015 AS FREQ_ROAMER,
         lm.LINE_TYPE = 'MOBILE' AND lm.COMPONENT <> 'M2M_1GB'
           AND SYN_U2(lm.LINE_N, lm.MONTH_IDX, 'roam')
               < IFF(FREQ_ROAMER, 0.85, DECODE(MONTH(lm.MONTH_START), 1, 0.040, 2, 0.043, 3, 0.054, 4, 0.066, 5, 0.062, 6, 0.070,
                                               7, 0.083, 8, 0.099, 9, 0.073, 10, 0.062, 11, 0.044, 0.066)
                                        * IFF(lm.CUST_TYPE IN ('SOHO', 'SME', 'CORP', 'PUB'), 2.0, 1.0)) AS ROAMS,
         LEAST(DATEDIFF(day, lm.ACT_FROM, lm.ACT_TO) + 1,
               CASE WHEN FREQ_ROAMER THEN 8 + FLOOR(SYN_U2(lm.LINE_N, lm.MONTH_IDX, 'tripd') * 18)
                    WHEN MONTH(lm.MONTH_START) = 8 THEN 5 + FLOOR(SYN_U2(lm.LINE_N, lm.MONTH_IDX, 'tripd') * 12)
                    WHEN MONTH(lm.MONTH_START) = 7 THEN 4 + FLOOR(SYN_U2(lm.LINE_N, lm.MONTH_IDX, 'tripd') * 10)
                    ELSE 3 + FLOOR(SYN_U2(lm.LINE_N, lm.MONTH_IDX, 'tripd') * 10) END) AS TRIP_DAYS
  FROM lm
), u0 AS (
SELECT b.LINE_N, b.CUST_N, b.LINE_TYPE, b.MONTH_START, b.MONTH_IDX, b.ACTIVE_FRACTION,
       -- While a storm or fire has cut the home's fixed access, the broadband is idle and the
       -- household leans on mobile data instead (+50% of the line's use over that time, est.).
       CASE b.LINE_TYPE
         WHEN 'MOBILE' THEN ROUND(1024 * b.GB_MEDIAN * EXP(0.25 * SYN_N2(b.LINE_N, b.MONTH_IDX, 'gbm')) * b.ACTIVE_FRACTION
                                  * IFF(MONTH(b.MONTH_START) = 8, 1.08, 1.0) * (1 + 0.5 * b.FIXED_DOWN_FRAC), 1)
         WHEN 'BROADBAND' THEN ROUND(1024 * 258 * EXP(0.7 * SYN_N(b.LINE_N, 'fbprop')) * POWER(1.009, b.MONTH_IDX - 15)
                                     * EXP(0.15 * SYN_N2(b.LINE_N, b.MONTH_IDX, 'fbm')) * b.ACTIVE_FRACTION * (1 - b.FIXED_DOWN_FRAC), 1)
       END AS RAW_DATA_MB,
       CASE b.LINE_TYPE
         WHEN 'MOBILE' THEN ROUND(b.MIN_MEDIAN * EXP(0.2 * SYN_N2(b.LINE_N, b.MONTH_IDX, 'minm')) * b.ACTIVE_FRACTION * POWER(0.995, b.MONTH_IDX), 1)
         -- Fixed voice: ANACOM 33 min per access per month in 2024, 29 in 2025 (median 22, long tail).
         WHEN 'FIXED_VOICE' THEN ROUND(22 * EXP(0.9 * SYN_N(b.LINE_N, 'fvprop')) * b.ACTIVE_FRACTION * POWER(0.99, b.MONTH_IDX)
                                       * (1 - b.FIXED_DOWN_FRAC), 1)
       END AS VOICE_MIN,
       -- SMS sent: ANACOM shows ~46 per access per month in late 2024 falling to ~33 by
       -- late 2025 (messaging apps); median 31 with a long tail, -2.5% a month.
       IFF(b.LINE_TYPE = 'MOBILE' AND b.COMPONENT <> 'M2M_1GB',
           FLOOR(31 * EXP(0.9 * SYN_N(b.LINE_N, 'smsprop')) * b.ACTIVE_FRACTION * POWER(0.975, b.MONTH_IDX)), NULL) AS SMS_COUNT,
       -- 5G share of data: the line needs a 5G device (SnowTelco handset, or the customer's own
       -- phone: ~50% 5G-capable at the start of the window, +0.8 pp a month) and the share on
       -- 5G grows with coverage. Calibrated to ANACOM's 20-26% of mobile traffic (4Q2024-4Q2025).
       IFF(b.LINE_TYPE = 'MOBILE' AND b.COMPONENT <> 'M2M_1GB'
             AND (b.HAS_HANDSET OR SYN_U(b.LINE_N, 'byod5g') < LEAST(0.80, 0.50 + 0.008 * b.MONTH_IDX)),
           LEAST(0.75, GREATEST(0, 0.32 + 0.003 * b.MONTH_IDX + 0.10 * SYN_N(b.LINE_N, '5g'))), 0) AS SHARE_5G,
       -- Outbound roaming: the country visited, and the trip (first day abroad, days abroad).
       -- Frequent roamers always go to the same country.
       IFF(b.ROAMS, IFF(b.FREQ_ROAMER, rf.ITEM, rc.ITEM), NULL) AS ROAM_COUNTRY,
       IFF(b.ROAMS, DATEADD(day, FLOOR(SYN_U2(b.LINE_N, b.MONTH_IDX, 'tripst') * (DATEDIFF(day, b.ACT_FROM, b.ACT_TO) + 2 - b.TRIP_DAYS))::INT,
                            b.ACT_FROM), NULL) AS ROAM_FROM,
       IFF(b.ROAMS, b.TRIP_DAYS, NULL) AS ROAM_DAYS,
       -- Data allowance of capped plans (MB, prorated when the line starts or ends in the month;
       -- the last, partial month's cycle runs to the month end); unlimited, pool and prepaid have
       -- none here, nor does a line in a month of free unlimited data after a storm.
       IFF(b.UNLIMITED_OFFER, NULL,
           CASE b.COMPONENT WHEN 'MOBILE_10GB' THEN 10 WHEN 'MOBILE_20GB' THEN 20 WHEN 'MOBILE_30GB' THEN 30 WHEN 'MOBILE_50GB' THEN 50 END
             * 1024 * (DATEDIFF(day, b.ACT_FROM, IFF(b.ACT_TO = (SELECT END_DATE FROM W_PARAM), LAST_DAY(b.MONTH_START), b.ACT_TO)) + 1)
             / DAY(LAST_DAY(b.MONTH_START))) AS CAP_MB,
        SYN_U2(b.LINE_N, b.MONTH_IDX, 'xpack') < 0.15 AS BUYS_PACKS, b.ACT_FROM, b.ACT_TO
FROM base b
LEFT JOIN W_PICK rc ON rc.LIST = 'ROAM_OUT' AND rc.B = SYN_B(b.LINE_N * 100 + b.MONTH_IDX, 'roamc')
LEFT JOIN W_PICK rf ON rf.LIST = 'ROAM_OUT' AND rf.B = SYN_B(b.LINE_N, 'roamcf')
)
-- A capped plan that runs out of data is slowed to 128 kbps until the next cycle (a few
-- hundred MB more), unless the customer buys extra 5 GB packs: ~15% do, enough to cover
-- what they use up to 10 packs a month (est.; billed in 02_world_70). CAP_MB (the month's
-- allowance, prorated) and CAP_HIT_DATE (the day a line was slowed, at its usual daily pace)
-- feed the allowance balances in 02_world_68.
SELECT u0.* EXCLUDE (RAW_DATA_MB, BUYS_PACKS, ACT_FROM, ACT_TO),
       -- Pack buyers stop at 10 packs a month, EUR 46.30 (est.), and are slowed after them.
       u0.CAP_MB + IFF(u0.BUYS_PACKS, 10 * 5120, 0) AS SLOW_AT_MB,
       CASE WHEN u0.CAP_MB IS NULL OR u0.RAW_DATA_MB <= SLOW_AT_MB THEN u0.RAW_DATA_MB
            ELSE ROUND(SLOW_AT_MB + 300 + 500 * SYN_U2(u0.LINE_N, u0.MONTH_IDX, 'thr'), 1) END AS DATA_MB,
       IFF(u0.CAP_MB IS NOT NULL AND u0.RAW_DATA_MB > u0.CAP_MB AND u0.BUYS_PACKS, LEAST(10, CEIL((u0.RAW_DATA_MB - u0.CAP_MB) / 5120)), 0) AS EXTRA_PACKS,
        IFF(u0.CAP_MB IS NOT NULL AND u0.RAW_DATA_MB > SLOW_AT_MB,
            DATEADD(day, CEIL((DATEDIFF(day, u0.ACT_FROM, u0.ACT_TO) + 1) * SLOW_AT_MB / u0.RAW_DATA_MB)::INT - 1, u0.ACT_FROM), NULL) AS CAP_HIT_DATE
FROM u0;

-- -----------------------------------------------------------------------------
-- EU roaming fair use (Implementing Regulation (EU) 2016/2286 art. 4(2), kept in force by
-- Regulation (EU) 2022/612): data used in the EU/EEA under roam like at home is limited to
-- twice the domestic price of the mobile service excl. VAT over the wholesale cap (EUR 1.55
-- per GB in 2024, 1.30 in 2025, 1.10 in 2026; policy_rules.csv), prorated to the days the line
-- was active. A bundle's mobile part is priced as the same mobile service sold on its own
-- (an extra card at the extra-card price); a prepaid line's limit is its monthly credit (the
-- plan price) over the cap; a capped plan whose allowance is at or below the limit is bound by
-- the allowance instead. At the limit the customer gets an SMS (Reg. 2022/612 art. 14(3)):
-- ~60% then stop using data abroad until they are home (est.), the rest pay the surcharge
-- (the wholesale cap per MB, catalog/usage_tariff.csv SOBRETAXA_DADOS_UE) on the data above
-- it, rated in 02_world_68. A line that ran out of its domestic allowance that month pays
-- rather than stops, so the packs it bought still match what it used.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_FUP_MONTH AS
WITH r AS (
  SELECT MAX(IFF(RULE_CODE = 'FUP_DATA_MULTIPLIER', VALUE, NULL)) AS MULT,
         MAX(IFF(RULE_CODE = 'FUP_STOP_AFTER_ALERT_PCT', VALUE, NULL)) / 100 AS P_STOP,
         MAX(IFF(RULE_CODE = 'FUP_WHOLESALE_DATA_EUR_GB_2024', VALUE, NULL)) AS CAP_2024,
         MAX(IFF(RULE_CODE = 'FUP_WHOLESALE_DATA_EUR_GB_2025', VALUE, NULL)) AS CAP_2025,
         MAX(IFF(RULE_CODE = 'FUP_WHOLESALE_DATA_EUR_GB_2026', VALUE, NULL)) AS CAP_2026
  FROM REF_POLICY_RULE
), u AS (
  SELECT u.LINE_N, u.CUST_N, u.MONTH_START, u.MONTH_IDX, u.ACTIVE_FRACTION, u.ROAM_COUNTRY, u.ROAM_FROM, u.ROAM_DAYS,
         u.DATA_MB, u.CAP_MB, u.EXTRA_PACKS, u.CAP_HIT_DATE,
         u.DATA_MB * LEAST(1, u.ROAM_DAYS / (mo.DAYS_IN_MONTH * u.ACTIVE_FRACTION) * 1.15) AS EU_MB,
         GREATEST(l.START_DATE, u.MONTH_START) AS PRICE_ON,   -- first active day (Floco is priced from 3 Feb 2025)
         CASE WHEN l.IS_ADDON THEN 'SC_ADD_MOB'
              WHEN o.OFFER_TYPE IN ('MOBILE_POSTPAID', 'MOBILE_PREPAID', 'MOBILE_POOL') THEN l.OFFER_CODE
              WHEN l.COMPONENT = 'MOBILE_UNL' THEN IFF(o.BRAND = 'Floco', 'FL_MOVUNL', IFF(o.SEGMENT = 'BUS', 'SB_MOVUNL', 'SC_MOVUNL'))
              WHEN l.COMPONENT = 'MOBILE_50GB' THEN 'FL_MOV50' WHEN l.COMPONENT = 'MOBILE_30GB' THEN 'SC_MOV30'
              WHEN l.COMPONENT = 'MOBILE_20GB' THEN 'SB_MOV20' WHEN l.COMPONENT = 'MOBILE_10GB' THEN 'SC_MOV10' END AS PRICE_OFFER
  FROM W_USAGE_MONTH u
  JOIN W_LINE l ON l.LINE_N = u.LINE_N
  JOIN CAT_OFFER o ON o.OFFER_CODE = l.OFFER_CODE
  JOIN W_MONTH mo ON mo.MONTH_START = u.MONTH_START
  JOIN CAT_ROAM_ZONE_COUNTRY z ON z.ISO2 = u.ROAM_COUNTRY AND u.ROAM_FROM BETWEEN z.VALID_FROM AND COALESCE(z.VALID_TO, '9999-12-31')
  WHERE u.ROAM_COUNTRY IS NOT NULL AND z.VOICE_ZONE = 'Z1' AND l.COMPONENT <> 'M2M_1GB' AND u.DATA_MB > 0
), f AS (
  SELECT u.*, p.MONTHLY_NET_EUR AS PRICE_NET, r.P_STOP,
         DECODE(YEAR(u.MONTH_START), 2024, r.CAP_2024, 2025, r.CAP_2025, r.CAP_2026) AS WHOLESALE_EUR_GB,
         IFF(u.PRICE_OFFER = 'SC_CARTAO', 1, r.MULT) * p.MONTHLY_NET_EUR * u.ACTIVE_FRACTION / WHOLESALE_EUR_GB * 1024 AS FUP_MB
  FROM u CROSS JOIN r
  JOIN CAT_PRICE p ON p.OFFER_CODE = u.PRICE_OFFER AND u.PRICE_ON BETWEEN p.VALID_FROM AND COALESCE(p.VALID_TO, '9999-12-31')
)
SELECT f.LINE_N, f.CUST_N, f.MONTH_START, f.MONTH_IDX, f.ROAM_COUNTRY, f.ROAM_FROM, f.ROAM_DAYS, f.PRICE_OFFER, f.PRICE_NET,
       f.WHOLESALE_EUR_GB, ROUND(f.FUP_MB, 1) AS FUP_MB, ROUND(f.EU_MB, 1) AS EU_MB_BEFORE,
       -- the day the limit was reached, at the trip's pace
       DATEADD(day, LEAST(f.ROAM_DAYS, CEIL(f.ROAM_DAYS * f.FUP_MB / f.EU_MB))::INT - 1, f.ROAM_FROM) AS ALERT_D,
       f.CAP_HIT_DATE IS NULL AND COALESCE(f.EXTRA_PACKS, 0) = 0 AND SYN_U2(f.LINE_N, f.MONTH_IDX, 'fupstop') < f.P_STOP AS STOPPED,
       IFF(STOPPED, ROUND(f.EU_MB, 1) - ROUND(f.FUP_MB, 1), 0) AS CUT_MB,
       IFF(STOPPED, 0, ROUND(f.EU_MB, 1) - ROUND(f.FUP_MB, 1)) AS EXCESS_MB
FROM f
WHERE ROUND(f.EU_MB, 1) > ROUND(f.FUP_MB, 1) AND NOT COALESCE(f.CAP_MB <= f.FUP_MB, FALSE);

-- Data used in the EU/EEA each month (02_world_66 and 02_world_89 read it), and the data a
-- customer did not use abroad after stopping at the limit, which comes off the month.
ALTER TABLE W_USAGE_MONTH ADD COLUMN EU_DATA_MB FLOAT, FUP_CUT_MB FLOAT;
UPDATE W_USAGE_MONTH u
SET EU_DATA_MB = ROUND(u.DATA_MB * LEAST(1, u.ROAM_DAYS / (mo.DAYS_IN_MONTH * u.ACTIVE_FRACTION) * 1.15), 1), FUP_CUT_MB = 0
FROM W_MONTH mo, CAT_ROAM_ZONE_COUNTRY z
WHERE mo.MONTH_START = u.MONTH_START AND z.ISO2 = u.ROAM_COUNTRY AND z.VOICE_ZONE = 'Z1'
  AND u.ROAM_FROM BETWEEN z.VALID_FROM AND COALESCE(z.VALID_TO, '9999-12-31') AND u.DATA_MB > 0;
UPDATE W_USAGE_MONTH u
SET FUP_CUT_MB = f.CUT_MB, EU_DATA_MB = u.EU_DATA_MB - f.CUT_MB, DATA_MB = ROUND(u.DATA_MB - f.CUT_MB, 1)
FROM W_FUP_MONTH f
WHERE f.LINE_N = u.LINE_N AND f.MONTH_START = u.MONTH_START AND f.STOPPED;

-- Permanent roaming (Implementing Regulation 2016/2286 art. 4(4) and 5): over a rolling window
-- of 4 consecutive months, a line that spent more than half of its active days roaming in the
-- EU/EEA and used more than half of its data there is warned by SMS on the first day of the
-- next month (the monthly review, est.). ~85% then show stable links with Portugal (students,
-- posted and cross-border workers, family abroad, est.) and are not surcharged. For the others,
-- from 14 days after the warning, data used in the EU/EEA pays the surcharge in every month whose
-- window still shows the pattern (rated in 02_world_68).
CREATE OR REPLACE TABLE W_ROAM_PERM_MONTH AS
WITH r AS (
  SELECT MAX(IFF(RULE_CODE = 'PRT_OBSERVATION_MONTHS', VALUE, NULL)) AS OBS_MONTHS,
         MAX(IFF(RULE_CODE = 'PRT_PRESENCE_ABROAD_PCT', VALUE, NULL)) / 100 AS P_PRESENCE,
         MAX(IFF(RULE_CODE = 'PRT_CONSUMPTION_ABROAD_PCT', VALUE, NULL)) / 100 AS P_CONSUMPTION,
         MAX(IFF(RULE_CODE = 'PRT_ALERT_DAYS', VALUE, NULL)) AS ALERT_DAYS,
         MAX(IFF(RULE_CODE = 'PRT_STABLE_LINKS_PCT', VALUE, NULL)) / 100 AS P_LINKS
  FROM REF_POLICY_RULE
), m AS (
  SELECT u.LINE_N, u.CUST_N, u.MONTH_START, u.MONTH_IDX, u.ACTIVE_FRACTION * mo.DAYS_IN_MONTH AS ACTIVE_DAYS,
         IFF(u.EU_DATA_MB IS NOT NULL, u.ROAM_DAYS, 0) AS EU_DAYS, COALESCE(u.EU_DATA_MB, 0) AS EU_MB, u.DATA_MB,
         u.ROAM_FROM, u.ROAM_DAYS
  FROM W_USAGE_MONTH u
  JOIN W_MONTH mo ON mo.MONTH_START = u.MONTH_START
  JOIN W_LINE l ON l.LINE_N = u.LINE_N
  WHERE u.LINE_TYPE = 'MOBILE' AND l.COMPONENT <> 'M2M_1GB' AND u.ACTIVE_FRACTION > 0
), w AS (
  SELECT m.*,
         (SUM((m.EU_DAYS)::NUMBER(38,12)) OVER (PARTITION BY m.LINE_N ORDER BY m.MONTH_IDX ROWS BETWEEN 3 PRECEDING AND CURRENT ROW))::FLOAT AS W_EU_DAYS,
         SUM(m.ACTIVE_DAYS) OVER (PARTITION BY m.LINE_N ORDER BY m.MONTH_IDX ROWS BETWEEN 3 PRECEDING AND CURRENT ROW) AS W_DAYS,
         (SUM((m.EU_MB)::NUMBER(38,12)) OVER (PARTITION BY m.LINE_N ORDER BY m.MONTH_IDX ROWS BETWEEN 3 PRECEDING AND CURRENT ROW))::FLOAT AS W_EU_MB,
         (SUM((m.DATA_MB)::NUMBER(38,12)) OVER (PARTITION BY m.LINE_N ORDER BY m.MONTH_IDX ROWS BETWEEN 3 PRECEDING AND CURRENT ROW))::FLOAT AS W_MB,
         MIN(m.MONTH_IDX) OVER (PARTITION BY m.LINE_N ORDER BY m.MONTH_IDX ROWS BETWEEN 3 PRECEDING AND CURRENT ROW) AS W_FIRST_IDX
  FROM m
), flag AS (
  -- the window ending in this month shows the pattern (four consecutive months)
  SELECT w.*, w.MONTH_IDX - w.W_FIRST_IDX = r.OBS_MONTHS - 1 AND w.W_EU_DAYS > r.P_PRESENCE * w.W_DAYS
                AND w.W_EU_MB > r.P_CONSUMPTION * w.W_MB AS FLAGGED
  FROM w CROSS JOIN r
), warned AS (
  SELECT LINE_N, DATEADD(month, 1, MIN(MONTH_START)) AS WARNED_D
  FROM flag WHERE FLAGGED GROUP BY 1
)
SELECT f.LINE_N, f.CUST_N, f.MONTH_START, f.MONTH_IDX, wd.WARNED_D, DATEADD(day, r.ALERT_DAYS, wd.WARNED_D) AS SURCHARGE_FROM,
       SYN_U(f.LINE_N, 'prtlinks') < r.P_LINKS AS PROVED_LINKS,
       ROUND(f.W_EU_DAYS / f.W_DAYS * 100, 1) AS PRESENCE_PCT, ROUND(f.W_EU_MB / NULLIF(f.W_MB, 0) * 100, 1) AS CONSUMPTION_PCT,
       -- this month is surcharged when last month's window still showed the pattern; only the
       -- trip days from SURCHARGE_FROM count
       CASE WHEN NOT PROVED_LINKS AND prev.FLAGGED AND f.EU_MB > 0 AND DATEADD(day, f.ROAM_DAYS - 1, f.ROAM_FROM) >= SURCHARGE_FROM
            THEN ROUND(f.EU_MB * (DATEDIFF(day, GREATEST(f.ROAM_FROM, SURCHARGE_FROM), DATEADD(day, f.ROAM_DAYS - 1, f.ROAM_FROM)) + 1) / f.ROAM_DAYS, 1)
            ELSE 0 END AS SURCHARGE_MB
FROM flag f
CROSS JOIN r
JOIN warned wd ON wd.LINE_N = f.LINE_N AND f.MONTH_START >= DATE_TRUNC(month, wd.WARNED_D)
LEFT JOIN flag prev ON prev.LINE_N = f.LINE_N AND prev.MONTH_IDX = f.MONTH_IDX - 1;

-- The SMS alerts: the EU fair-use limit reached, and the permanent-roaming warning.
CREATE OR REPLACE TABLE W_ROAM_ALERT AS
SELECT ROW_NUMBER() OVER (ORDER BY a.D, a.LINE_N, a.KIND) AS ALERT_N, a.* FROM (
SELECT f.LINE_N, f.CUST_N, f.ALERT_D AS D, 'LIMITE_UE'::VARCHAR AS KIND,
       ('SnowTelco: atingiu o limite de utilização razoável de dados em roaming na UE deste mês ('
        || REPLACE(TO_VARCHAR(ROUND(f.FUP_MB / 1024, 1), 'FM9990.0'), '.', ',') || ' GB). Os dados que usar a partir de agora custam '
        || REPLACE(TO_VARCHAR(t.PRICE_EUR_EXCL_VAT, 'FM0.000000'), '.', ',') || ' EUR/MB + IVA até regressar a Portugal.')::VARCHAR AS TEXT
FROM W_FUP_MONTH f
-- the surcharge price list (catalog/usage_tariff.csv), the price 02_world_68 rates the data at
JOIN CAT_USAGE_TARIFF t ON t.RATE_CODE = 'SOBRETAXA_DADOS_UE' AND f.ALERT_D BETWEEN t.VALID_FROM AND COALESCE(t.VALID_TO, '9999-12-31')
WHERE f.ALERT_D <= (SELECT END_DATE FROM W_PARAM)
UNION ALL
SELECT p.LINE_N, ANY_VALUE(p.CUST_N), p.WARNED_D, 'ROAMING_PERMANENTE',
       'SnowTelco: nos últimos 4 meses esteve mais tempo e usou mais dados em roaming na UE do que em Portugal. Se nos próximos 14 dias '
       || 'o padrão se mantiver, aplicaremos a sobretaxa de roaming prevista no Regulamento (UE) 2016/2286. Se tem residência ou ligações '
       || 'estáveis em Portugal, contacte-nos.'
FROM W_ROAM_PERM_MONTH p
WHERE p.WARNED_D <= (SELECT END_DATE FROM W_PARAM)
GROUP BY p.LINE_N, p.WARNED_D
) a;

SELECT IFF((SELECT COUNT(*) FROM W_FUP_MONTH WHERE CUT_MB < 0 OR EXCESS_MB < 0 OR CUT_MB + EXCESS_MB <= 0
              OR ALERT_D < ROAM_FROM OR ALERT_D > DATEADD(day, ROAM_DAYS - 1, ROAM_FROM)) > 0
             OR (SELECT COUNT(*) - COUNT(DISTINCT LINE_N || '-' || MONTH_START) FROM W_FUP_MONTH) > 0
             OR (SELECT COUNT(*) FROM W_USAGE_MONTH WHERE DATA_MB < 0 OR EU_DATA_MB < 0 OR EU_DATA_MB > DATA_MB + 0.2) > 0
             OR (SELECT COUNT(*) FROM W_FUP_MONTH f JOIN W_USAGE_MONTH u ON u.LINE_N = f.LINE_N AND u.MONTH_START = f.MONTH_START
                 WHERE f.STOPPED AND (u.CAP_HIT_DATE IS NOT NULL OR u.EXTRA_PACKS > 0)) > 0
             OR (SELECT COUNT(*) FROM W_ROAM_PERM_MONTH WHERE SURCHARGE_MB > 0 AND (PROVED_LINKS OR MONTH_START < DATE_TRUNC(month, SURCHARGE_FROM))) > 0,
           'CHECK FAILED (fair use): negative or empty excess, alerts outside the trip, repeated line-months, EU data above the month''s, '
             || 'a line that stopped after buying packs, or a surcharge on a line with stable links or before the warning',
           'fair use OK: ' || COUNT(*) || ' line-months over the EU limit (' || COUNT_IF(STOPPED) || ' stopped at the alert, '
             || ROUND(SUM(EXCESS_MB) / 1024) || ' GB above it charged, ' || ROUND(SUM(CUT_MB) / 1024) || ' GB not used); '
             || (SELECT COUNT(DISTINCT LINE_N) FROM W_ROAM_PERM_MONTH) || ' lines warned for permanent roaming, '
             || (SELECT COUNT(DISTINCT LINE_N) FROM W_ROAM_PERM_MONTH WHERE SURCHARGE_MB > 0) || ' surcharged ('
             || (SELECT ROUND(SUM(SURCHARGE_MB) / 1024) FROM W_ROAM_PERM_MONTH) || ' GB)')
FROM W_FUP_MONTH;

-- Trips outside roam like at home (SnowTelco zones 2-4 that day: outside the EU/EEA, the UK
-- and, from 2026, Ukraine; catalog/roaming_zone_countries.csv): what the traveller used each
-- day abroad. Most keep mobile data off and use Wi-Fi; ~25% turn it on (est.). Where
-- SnowTelco sells the Passe Diário Mundo they take it (up to its 200 MB a day, about half
-- their usual daily use, est.); elsewhere they pay per MB until the EU default limit of
-- EUR 50 a month excl. VAT bars data (Reg. (EU) 2022/612 art. 14). Calls made, calls received
-- and SMS abroad are 2%, 1.5% and 5% of the month's (est.). Rated in 02_world_68.
CREATE OR REPLACE TABLE W_ROAM_DAY AS
WITH mb AS (
  SELECT ZONE_CODE, PRICE_EUR_EXCL_VAT AS MB_NET FROM CAT_USAGE_TARIFF WHERE RATE_CODE = 'ROAM_DADOS'
), lim AS (
  SELECT PRICE_EUR_EXCL_VAT AS LIMIT_NET FROM CAT_USAGE_TARIFF WHERE RATE_CODE = 'LIMITE_DADOS_ROAMING'
), td AS (
  SELECT u.LINE_N, u.CUST_N, u.MONTH_START, u.MONTH_IDX, d.D, d.DAY_IDX, u.ROAM_COUNTRY AS ISO2, z.VOICE_ZONE, z.DATA_ZONE, mb.MB_NET,
         SYN_U2(u.LINE_N, u.MONTH_IDX, 'roamdata') < 0.25 AS DATA_ON, z.DAY_PASS AND DATA_ON AS ON_PASS,
         IFF(DATA_ON, IFF(ON_PASS, LEAST(200, u.DATA_MB / (m.DAYS_IN_MONTH * u.ACTIVE_FRACTION) * 0.5 * EXP(0.5 * SYN_N2(u.LINE_N, d.DAY_IDX, 'rdmb'))),
                          u.DATA_MB * 0.02 / u.ROAM_DAYS * EXP(0.5 * SYN_N2(u.LINE_N, d.DAY_IDX, 'rdmb'))), 0) AS RAW_MB,
         ROUND(u.VOICE_MIN * 0.02 / u.ROAM_DAYS * EXP(0.6 * SYN_N2(u.LINE_N, d.DAY_IDX, 'rvo')), 1) AS VOICE_OUT_MIN,
         ROUND(u.VOICE_MIN * 0.015 / u.ROAM_DAYS * EXP(0.6 * SYN_N2(u.LINE_N, d.DAY_IDX, 'rvi')), 1) AS VOICE_IN_MIN,
         FLOOR(COALESCE(u.SMS_COUNT, 0) * 0.05 / u.ROAM_DAYS + SYN_U2(u.LINE_N, d.DAY_IDX, 'rsms')) AS SMS
  FROM W_USAGE_MONTH u
  JOIN W_MONTH m ON m.MONTH_START = u.MONTH_START
  JOIN W_DAY d ON d.MONTH_START = u.MONTH_START AND d.D BETWEEN u.ROAM_FROM AND DATEADD(day, u.ROAM_DAYS - 1, u.ROAM_FROM)
  JOIN CAT_ROAM_ZONE_COUNTRY z ON z.ISO2 = u.ROAM_COUNTRY AND d.D BETWEEN z.VALID_FROM AND COALESCE(z.VALID_TO, '9999-12-31')
  JOIN mb ON mb.ZONE_CODE = z.DATA_ZONE
  WHERE u.ROAM_COUNTRY IS NOT NULL AND z.VOICE_ZONE <> 'Z1'
), c AS (
  SELECT td.*, (SUM((IFF(ON_PASS, 0, RAW_MB * MB_NET))::NUMBER(38,12)) OVER (PARTITION BY LINE_N, MONTH_START ORDER BY D ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING))::FLOAT AS SPENT_BEFORE
  FROM td
)
SELECT c.LINE_N, c.CUST_N, c.MONTH_START, c.MONTH_IDX, c.D, c.DAY_IDX, c.ISO2, c.VOICE_ZONE, c.DATA_ZONE, c.DATA_ON, c.ON_PASS,
       IFF(c.ON_PASS, ROUND(c.RAW_MB, 1), FLOOR(10 * LEAST(c.RAW_MB, GREATEST(0, (lim.LIMIT_NET - COALESCE(c.SPENT_BEFORE, 0)) / c.MB_NET))) / 10) AS DATA_MB,
       NOT c.ON_PASS AND c.DATA_ON AND COALESCE(c.SPENT_BEFORE, 0) + c.RAW_MB * c.MB_NET >= lim.LIMIT_NET AS DATA_BARRED,
       c.VOICE_OUT_MIN, c.VOICE_IN_MIN, c.SMS
FROM c CROSS JOIN lim;

-- Daily usage: last 90 days and the storyline weeks. Weekday rhythm, holidays,
-- and outages (blackout: data partly worked, voice mostly failed while a site was down).
-- Roaming shows only on the trip days. Days at home follow the month's use before any cut
-- at the EU fair-use limit; a customer who stopped at it uses no data abroad after that day.
CREATE OR REPLACE TABLE W_USAGE_DAY AS
WITH ld AS (
  SELECT u.LINE_N, u.CUST_N, u.LINE_TYPE, u.DATA_MB + COALESCE(u.FUP_CUT_MB, 0) AS DATA_MB, u.VOICE_MIN, u.SMS_COUNT, u.SHARE_5G,
         IFF(d.D BETWEEN u.ROAM_FROM AND DATEADD(day, u.ROAM_DAYS - 1, u.ROAM_FROM), u.ROAM_COUNTRY, NULL) AS ROAM_COUNTRY,
         COALESCE(d.D > fu.ALERT_D AND d.D <= DATEADD(day, u.ROAM_DAYS - 1, u.ROAM_FROM), FALSE) AS FUP_STOPPED,
         d.D, d.DAY_IDX, d.IS_WEEKEND, d.IS_HOLIDAY, d.HAS_EVENTS, m.DAYS_IN_MONTH, u.ACTIVE_FRACTION
  FROM W_USAGE_MONTH u
  JOIN W_DAY d ON d.MONTH_START = u.MONTH_START AND d.HAS_DAILY_USAGE
  JOIN W_MONTH m ON m.MONTH_START = u.MONTH_START
  JOIN W_LINE l ON l.LINE_N = u.LINE_N AND d.D BETWEEN l.START_DATE AND COALESCE(l.END_DATE, '9999-12-31')
  LEFT JOIN W_FUP_MONTH fu ON fu.LINE_N = u.LINE_N AND fu.MONTH_START = u.MONTH_START AND fu.STOPPED
), outage AS (
  -- Hours the line could not be used that day: its radio site was down (W_SITE_DOWN_DAY,
  -- every day of a multi-day outage) and, for fixed lines, a storm or fire had cut the
  -- home's access (W_FIXED_OUTAGE).
  SELECT LINE_N, D, LEAST(24, SUM(H)) AS HOURS_DOWN FROM (
    SELECT ls.LINE_N, sd.D, sd.DOWN_MIN / 60 AS H
    FROM W_LINE_SITE ls
    JOIN W_SITE_DOWN_DAY sd ON sd.SITE_N = ls.SITE_N
    JOIN W_DAY d ON d.D = sd.D AND d.HAS_DAILY_USAGE
    UNION ALL
    SELECT l.LINE_N, d.D,
           DATEDIFF(minute, GREATEST(f.DOWN_FROM, d.D::TIMESTAMP_NTZ), LEAST(f.DOWN_TO, DATEADD(day, 1, d.D)::TIMESTAMP_NTZ)) / 60
    FROM W_FIXED_OUTAGE f
    JOIN W_LINE l ON l.CUST_N = f.CUST_N AND l.LINE_TYPE IN ('BROADBAND', 'FIXED_VOICE')
    JOIN W_DAY d ON d.HAS_DAILY_USAGE AND d.D BETWEEN f.DOWN_FROM::DATE AND f.DOWN_TO::DATE
  ) GROUP BY 1, 2
), lo AS (
  -- Abroad, home-site outages do not apply; under roam like at home data use is ~15% above the
  -- home rate (est.): no home Wi-Fi, calibrated to ANACOM's outbound roaming GB per access;
  -- outside it the day is the trip's usage (W_ROAM_DAY).
  SELECT ld.*, IFF(ld.ROAM_COUNTRY IS NULL, COALESCE(o.HOURS_DOWN, 0), 0) AS HOURS_DOWN,
         IFF(ld.ROAM_COUNTRY IS NULL, 1.0, 1.15) AS ROAM_DATA_FACTOR, rd.LINE_N IS NOT NULL AS OUTSIDE_RLAH,
         rd.DATA_MB AS RD_DATA_MB, rd.VOICE_OUT_MIN + rd.VOICE_IN_MIN AS RD_VOICE_MIN, rd.SMS AS RD_SMS
  FROM ld
  LEFT JOIN outage o ON o.LINE_N = ld.LINE_N AND o.D = ld.D
  LEFT JOIN W_ROAM_DAY rd ON rd.LINE_N = ld.LINE_N AND rd.D = ld.D
)
SELECT ld.LINE_N, ld.CUST_N, ld.LINE_TYPE, ld.D, ld.DAY_IDX, ld.HAS_EVENTS, ld.ROAM_COUNTRY, ld.SHARE_5G,
       ld.HOURS_DOWN,
        IFF(ld.OUTSIDE_RLAH, ld.RD_DATA_MB,
            IFF(ld.FUP_STOPPED, 0,
                ROUND(ld.DATA_MB / (ld.DAYS_IN_MONTH * ld.ACTIVE_FRACTION) * IFF(ld.IS_WEEKEND OR ld.IS_HOLIDAY, 1.12, 0.95) * ld.ROAM_DATA_FACTOR
                      * EXP(0.35 * SYN_N2(ld.LINE_N, ld.DAY_IDX, 'dd')) * (1 - 0.6 * ld.HOURS_DOWN / 24), 1))) AS DATA_MB,
       IFF(ld.OUTSIDE_RLAH, ld.RD_VOICE_MIN,
           ROUND(ld.VOICE_MIN / (ld.DAYS_IN_MONTH * ld.ACTIVE_FRACTION) * IFF(ld.IS_WEEKEND OR ld.IS_HOLIDAY, 0.70, 1.10)
                 * EXP(0.45 * SYN_N2(ld.LINE_N, ld.DAY_IDX, 'dv')) * (1 - 0.9 * ld.HOURS_DOWN / 24), 1)) AS VOICE_MIN,
       IFF(ld.OUTSIDE_RLAH, ld.RD_SMS,
           FLOOR(ld.SMS_COUNT / (ld.DAYS_IN_MONTH * ld.ACTIVE_FRACTION) * EXP(0.6 * SYN_N2(ld.LINE_N, ld.DAY_IDX, 'ds')) + SYN_U2(ld.LINE_N, ld.DAY_IDX, 'dsr'))) AS SMS_COUNT
FROM lo ld
WHERE ld.ACTIVE_FRACTION > 0;

SELECT 'usage OK: ' || COUNT(*) || ' line-months; avg mobile GB in 2025-12: '
       || ROUND((SELECT AVG(DATA_MB) / 1024 FROM W_USAGE_MONTH WHERE LINE_TYPE = 'MOBILE' AND MONTH_START = '2025-12-01' AND DATA_MB > 0), 1)
       || '; avg fixed GB: ' || ROUND((SELECT AVG(DATA_MB) / 1024 FROM W_USAGE_MONTH WHERE LINE_TYPE = 'BROADBAND' AND MONTH_START = '2025-12-01'), 0)
       || '; line-days: ' || (SELECT COUNT(*) FROM W_USAGE_DAY)
FROM W_USAGE_MONTH;
