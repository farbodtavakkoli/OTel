-- =============================================================================
-- Semantic layer: traffic and usage, and revenue assurance (SV_NETWORK, SV_REVENUE, SV_PARTNERS)
-- Traffic: the customers' monthly fixed internet and fixed voice use (ServiceUsage US-2 and
-- US-3; mobile is FCT_MOBILE_USAGE_MONTH) and every line's monthly use, their daily use of
-- every service with the country a mobile line was in (US-4 to US-6: the last 90 days and
-- the storyline weeks), the hour of day of calls, SMS and data sessions (US-7 to US-9, the
-- 7-day event sample of a tenth of the lines, scaled to each day's totals), and the foreign
-- visitors on the network, site by site (US-10, the storyline weeks and the last 14 days).
-- Revenue assurance: every rated charge outside the plan (non-EU roaming days, extra data
-- packs, EU roaming surcharges: ProductUsage) with the bill line that charged it, or why none
-- did; and the daily wholesale traffic with each roaming partner and national operator, with
-- the settlement line it went on.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_FIXED_USAGE_MONTH: fixed internet and fixed voice use by month, district, technology
-- and market. A line active the whole month is a full-month line: per-line averages use those,
-- as ANACOM's per-access figures do.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_FIXED_USAGE_MONTH (
    MONTH_START              DATE         NOT NULL COMMENT 'Month of use',
    DISTRICT                 VARCHAR      NOT NULL COMMENT 'District of the customer',
    SERVICE_CODE             VARCHAR      NOT NULL COMMENT 'BROADBAND or FIXED_VOICE',
    SERVICE                  VARCHAR      NOT NULL COMMENT 'Internet fixa or Voz fixa',
    ACCESS_TECHNOLOGY        VARCHAR      NOT NULL COMMENT 'Fixed internet: FTTH (GPON) or ADSL2+; n/d for fixed voice',
    IS_BUSINESS              BOOLEAN      NOT NULL COMMENT 'TRUE for the lines of business (Empresarial) customers',
    LINES_WITH_USAGE         NUMBER(10,0) NOT NULL COMMENT 'Lines with a usage record for the month',
    FULL_MONTH_LINES         NUMBER(10,0) NOT NULL COMMENT 'Of them, lines active the whole month',
    DATA_GB                  NUMBER(16,3) NOT NULL COMMENT 'Fixed internet data (GB of 1024 MB)',
    FULL_MONTH_DATA_GB       NUMBER(16,3) NOT NULL COMMENT 'Of it, the data of full-month lines',
    VOICE_MINUTES            NUMBER(16,1) NOT NULL COMMENT 'Fixed voice minutes',
    FULL_MONTH_VOICE_MINUTES NUMBER(16,1) NOT NULL COMMENT 'Of them, the minutes of full-month lines',
    CONSTRAINT PK_FCT_FIXED_USAGE_MONTH PRIMARY KEY (MONTH_START, DISTRICT, SERVICE_CODE, ACCESS_TECHNOLOGY, IS_BUSINESS) RELY
) COMMENT = 'Monthly fixed internet and fixed voice use of the customers'' lines (ServiceUsage), by district and technology'
AS
WITH u AS (
    SELECT su.SERVICE_USAGE_ID, su.SERVICE_ID, m.MONTH_START, m.MONTH_END, us.ID AS SPEC
    FROM SID_ANALYTICS.SERVICE.SERVICE_USAGE su
    JOIN SID_ANALYTICS.COMMON.USAGE_SPECIFICATION us ON us.USAGE_SPECIFICATION_ID = su.USAGE_SPECIFICATION_ID AND us.ID IN ('US-2', 'US-3')
    JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH m ON m.MONTH_START = su.USAGE_DATE::DATE
), v AS (
    SELECT u.SERVICE_ID, u.MONTH_START, u.MONTH_END, u.SPEC,
           SUM(IFF(cs.ID = 'CAR-U1', TRY_TO_DOUBLE(c.VALUE), 0)) AS MB,
           SUM(IFF(cs.ID = 'CAR-U2', TRY_TO_DOUBLE(c.VALUE), 0)) AS MINUTES
    FROM u
    LEFT JOIN SID_ANALYTICS.COMMON.USAGE_CHARACTERISTIC_VALUE c ON c.USAGE_ID = u.SERVICE_USAGE_ID
    LEFT JOIN SID_ANALYTICS.COMMON.CHARACTERISTIC_SPECIFICATION cs ON cs.CHARACTERISTIC_SPECIFICATION_ID = c.USAGE_SPEC_CHARACTERISTIC_ID
     AND cs.ID IN ('CAR-U1', 'CAR-U2')
    GROUP BY 1, 2, 3, 4
), l AS (
    SELECT v.*, ap.CUSTOMER_ID, k.ACCESS_TYPE_CODE, k.ACCESS_TECHNOLOGY,
           ap.VALID_FOR_START_DATE_TIME::DATE <= v.MONTH_START AND COALESCE(ap.VALID_FOR_END_DATE_TIME::DATE >= v.MONTH_END, TRUE) AS IS_FULL
    FROM v
    JOIN SID_CORE.SERVICE.PRODUCT_REALIZED_AS_CF_SERVICE pc ON pc.CUSTOMER_FACING_SERVICE_ID = v.SERVICE_ID
    JOIN SID_ANALYTICS.PRODUCT.ATOMIC_PRODUCT ap ON ap.ATOMIC_PRODUCT_ID = pc.PRODUCT_ID
    JOIN SID_ANALYTICS.SEMANTIC.DIM_COMPONENT k ON k.COMPONENT_ID = ap.ATOMIC_PRODUCT_SPECIFICATION_ID
)
SELECT l.MONTH_START, COALESCE(dc.DISTRICT, 'n/d'), IFF(l.SPEC = 'US-2', 'BROADBAND', 'FIXED_VOICE'), IFF(l.SPEC = 'US-2', 'Internet fixa', 'Voz fixa'),
       IFF(l.SPEC = 'US-2', COALESCE(l.ACCESS_TECHNOLOGY, 'n/d'), 'n/d'), COALESCE(dc.IS_BUSINESS, FALSE),
       COUNT(*), COUNT_IF(l.IS_FULL),
       ROUND(SUM(l.MB) / 1024, 3), ROUND(SUM(IFF(l.IS_FULL, l.MB, 0)) / 1024, 3),
       ROUND(SUM(l.MINUTES), 1), ROUND(SUM(IFF(l.IS_FULL, l.MINUTES, 0)), 1)
FROM l
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER dc ON dc.CUSTOMER_ID = l.CUSTOMER_ID
GROUP BY 1, 2, 3, 4, 5, 6;

-- -----------------------------------------------------------------------------
-- FCT_LINE_USAGE_MONTH: each line's monthly use (ServiceUsage US-1 to US-3 on the line's
-- customer-facing service): mobile data, the part on 5G, voice, SMS and the country it
-- roamed in; fixed internet data; fixed voice minutes. FCT_MOBILE_USAGE_MONTH and
-- FCT_FIXED_USAGE_MONTH add the same records up by district. A customer's lines are stored
-- together, so the Customer 360 reads one customer without scanning every line's usage.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_LINE_USAGE_MONTH (
    MONTH_START     DATE         NOT NULL COMMENT 'Month of use',
    CUSTOMER_ID     NUMBER(38,0) NOT NULL,
    ACCESS_ID       NUMBER(38,0) NOT NULL COMMENT 'SID AtomicProduct ID of the line',
    COMPONENT_ID    NUMBER(38,0) COMMENT 'The line''s product specification (DIM_COMPONENT)',
    SERVICE_CODE    VARCHAR      NOT NULL COMMENT 'MOBILE, BROADBAND or FIXED_VOICE (usage specification US-1, US-2 or US-3)',
    IS_M2M          BOOLEAN      NOT NULL COMMENT 'TRUE for M2M/IoT SIMs',
    IS_FULL_MONTH   BOOLEAN      NOT NULL COMMENT 'TRUE when the line was active the whole month',
    DATA_MB         NUMBER(14,1) NOT NULL COMMENT 'Data used (MB): mobile or fixed internet',
    SHARE_5G        NUMBER(5,3)  COMMENT 'Mobile: the share of the data carried on 5G (0 to 1)',
    VOICE_MINUTES   NUMBER(12,1) NOT NULL COMMENT 'Voice minutes: mobile or fixed voice',
    SMS_COUNT       NUMBER(9,0)  NOT NULL COMMENT 'Mobile: SMS sent',
    ROAMING_COUNTRY VARCHAR      COMMENT 'Mobile: the country the line roamed in that month, if it did',
    CONSTRAINT PK_FCT_LINE_USAGE_MONTH PRIMARY KEY (ACCESS_ID, MONTH_START) RELY
) COMMENT = 'Monthly use of each customer line (ServiceUsage): data, the 5G share, voice, SMS and the roaming country'
AS
WITH u AS (
    SELECT su.SERVICE_USAGE_ID, su.SERVICE_ID, m.MONTH_START, m.MONTH_END, us.ID AS SPEC
    FROM SID_ANALYTICS.SERVICE.SERVICE_USAGE su
    JOIN SID_ANALYTICS.COMMON.USAGE_SPECIFICATION us ON us.USAGE_SPECIFICATION_ID = su.USAGE_SPECIFICATION_ID AND us.ID IN ('US-1', 'US-2', 'US-3')
    JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH m ON m.MONTH_START = su.USAGE_DATE::DATE
), v AS (
    SELECT u.SERVICE_ID, u.MONTH_START, u.MONTH_END, u.SPEC,
           SUM(IFF(cs.ID = 'CAR-U1', TRY_TO_NUMBER(c.VALUE, 14, 1), 0)) AS MB,
           SUM(IFF(cs.ID = 'CAR-U2', TRY_TO_NUMBER(c.VALUE, 12, 1), 0)) AS MINUTES,
           SUM(IFF(cs.ID = 'CAR-U3', TRY_TO_NUMBER(c.VALUE, 9, 0), 0)) AS SMS,
           MAX(IFF(cs.ID = 'CAR-U4', TRY_TO_NUMBER(c.VALUE, 5, 3), NULL)) AS SHARE_5G,
           MAX(IFF(cs.ID = 'CAR-U5', c.VALUE, NULL)) AS ROAMING_COUNTRY
    FROM u
    LEFT JOIN SID_ANALYTICS.COMMON.USAGE_CHARACTERISTIC_VALUE c ON c.USAGE_ID = u.SERVICE_USAGE_ID
    LEFT JOIN SID_ANALYTICS.COMMON.CHARACTERISTIC_SPECIFICATION cs ON cs.CHARACTERISTIC_SPECIFICATION_ID = c.USAGE_SPEC_CHARACTERISTIC_ID
     AND cs.ID IN ('CAR-U1', 'CAR-U2', 'CAR-U3', 'CAR-U4', 'CAR-U5')
    GROUP BY 1, 2, 3, 4
)
SELECT v.MONTH_START, ap.CUSTOMER_ID, ap.ATOMIC_PRODUCT_ID, ap.ATOMIC_PRODUCT_SPECIFICATION_ID,
       CASE v.SPEC WHEN 'US-1' THEN 'MOBILE' WHEN 'US-2' THEN 'BROADBAND' ELSE 'FIXED_VOICE' END,
       COALESCE(k.IS_M2M, FALSE),
       ap.VALID_FOR_START_DATE_TIME::DATE <= v.MONTH_START AND COALESCE(ap.VALID_FOR_END_DATE_TIME::DATE >= v.MONTH_END, TRUE),
       v.MB, v.SHARE_5G, v.MINUTES, v.SMS, v.ROAMING_COUNTRY
FROM v
JOIN SID_CORE.SERVICE.PRODUCT_REALIZED_AS_CF_SERVICE pc ON pc.CUSTOMER_FACING_SERVICE_ID = v.SERVICE_ID
JOIN SID_ANALYTICS.PRODUCT.ATOMIC_PRODUCT ap ON ap.ATOMIC_PRODUCT_ID = pc.PRODUCT_ID
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_COMPONENT k ON k.COMPONENT_ID = ap.ATOMIC_PRODUCT_SPECIFICATION_ID
ORDER BY ap.CUSTOMER_ID, ap.ATOMIC_PRODUCT_ID, v.MONTH_START;

-- -----------------------------------------------------------------------------
-- FCT_USAGE_DAY: the customers' daily use of each service (US-4 to US-6), with the country a
-- mobile line was in that day. Kept for the last 90 days and the storyline weeks only.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_USAGE_DAY (
    USAGE_DATE         DATE         NOT NULL COMMENT 'Day of use',
    MONTH_START        DATE         NOT NULL COMMENT 'Month of the day',
    SERVICE_CODE       VARCHAR      NOT NULL COMMENT 'MOBILE, BROADBAND or FIXED_VOICE',
    SERVICE            VARCHAR      NOT NULL COMMENT 'Móvel, Internet fixa or Voz fixa',
    ROAMING_COUNTRY    VARCHAR      NOT NULL COMMENT 'Country a mobile line was in that day, when abroad, e.g. Espanha; Portugal otherwise',
    LINES_WITH_USAGE   NUMBER(10,0) NOT NULL COMMENT 'Lines with a usage record for the day',
    DATA_GB            NUMBER(16,3) NOT NULL COMMENT 'Data used (GB of 1024 MB)',
    VOICE_MINUTES      NUMBER(16,1) NOT NULL COMMENT 'Voice minutes',
    SMS_COUNT          NUMBER(14,0) NOT NULL COMMENT 'SMS sent',
    LINES_WITH_OUTAGE  NUMBER(10,0) NOT NULL COMMENT 'Lines without service for part of the day (an outage at their cell, OLT or access)',
    OUTAGE_HOURS       NUMBER(12,2) NOT NULL COMMENT 'Hours without service of those lines',
    CONSTRAINT PK_FCT_USAGE_DAY PRIMARY KEY (USAGE_DATE, SERVICE_CODE, ROAMING_COUNTRY) RELY
) COMMENT = 'Daily usage of the customers'' lines (ServiceUsage), by service and the country a mobile line was in; the last 90 days and the storyline weeks'
AS
WITH u AS (
    SELECT su.SERVICE_USAGE_ID, su.USAGE_DATE::DATE AS USAGE_DATE, us.ID AS SPEC
    FROM SID_ANALYTICS.SERVICE.SERVICE_USAGE su
    JOIN SID_ANALYTICS.COMMON.USAGE_SPECIFICATION us ON us.USAGE_SPECIFICATION_ID = su.USAGE_SPECIFICATION_ID AND us.ID IN ('US-4', 'US-5', 'US-6')
), v AS (
    SELECT u.SERVICE_USAGE_ID, u.USAGE_DATE, u.SPEC,
           SUM(IFF(cs.ID = 'CAR-U1', TRY_TO_DOUBLE(c.VALUE), 0)) AS MB,
           SUM(IFF(cs.ID = 'CAR-U2', TRY_TO_DOUBLE(c.VALUE), 0)) AS MINUTES,
           SUM(IFF(cs.ID = 'CAR-U3', TRY_TO_DOUBLE(c.VALUE), 0)) AS SMS,
           MAX(IFF(cs.ID = 'CAR-U5', c.VALUE, NULL)) AS ISO2,
           SUM(IFF(cs.ID = 'CAR-U6', TRY_TO_DOUBLE(c.VALUE), 0)) AS HOURS_DOWN
    FROM u
    LEFT JOIN SID_ANALYTICS.COMMON.USAGE_CHARACTERISTIC_VALUE c ON c.USAGE_ID = u.SERVICE_USAGE_ID
    LEFT JOIN SID_ANALYTICS.COMMON.CHARACTERISTIC_SPECIFICATION cs ON cs.CHARACTERISTIC_SPECIFICATION_ID = c.USAGE_SPEC_CHARACTERISTIC_ID
     AND cs.ID IN ('CAR-U1', 'CAR-U2', 'CAR-U3', 'CAR-U5', 'CAR-U6')
    GROUP BY 1, 2, 3
)
SELECT v.USAGE_DATE, DATE_TRUNC(month, v.USAGE_DATE)::DATE,
       DECODE(v.SPEC, 'US-4', 'MOBILE', 'US-5', 'BROADBAND', 'FIXED_VOICE'), DECODE(v.SPEC, 'US-4', 'Móvel', 'US-5', 'Internet fixa', 'Voz fixa'),
       COALESCE(co.NAME, v.ISO2, 'Portugal'),
       COUNT(*), ROUND(SUM(v.MB) / 1024, 3), ROUND(SUM(v.MINUTES), 1), SUM(v.SMS),
       COUNT_IF(v.HOURS_DOWN > 0), ROUND(SUM(v.HOURS_DOWN), 2)
FROM v
LEFT JOIN SID_ANALYTICS.COMMON.COUNTRY co ON co.ISO2_CODE = v.ISO2
GROUP BY 1, 2, 3, 4, 5;

-- -----------------------------------------------------------------------------
-- FCT_USAGE_HOUR: when in the day the customers call, text and use data. The event sample
-- (US-7 to US-9: every call, SMS and data session of a tenth of the mobile lines over the
-- last 7 days) gives each hour's share of the day; the day's totals (FCT_USAGE_DAY, every
-- line) scale it, so the hours of a day add up to the day. Calls and SMS are the ones the
-- customers made (originated), as the daily totals count them.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_USAGE_HOUR (
    USAGE_DATE      DATE         NOT NULL COMMENT 'Day',
    MONTH_START     DATE         NOT NULL COMMENT 'Month of the day',
    HOUR_OF_DAY     NUMBER(2,0)  NOT NULL COMMENT 'Hour the call, SMS or session started, 0 to 23 (Lisbon time)',
    HOUR_LABEL      VARCHAR      NOT NULL COMMENT 'Hour as HH:00, e.g. 09:00',
    DAY_TYPE        VARCHAR      NOT NULL COMMENT 'Dia útil or Fim de semana',
    SERVICE_CODE    VARCHAR      NOT NULL COMMENT 'VOZ, SMS or DADOS',
    SERVICE         VARCHAR      NOT NULL COMMENT 'Chamadas de voz, SMS or Dados móveis',
    SAMPLE_EVENTS   NUMBER(12,0) NOT NULL COMMENT 'Calls made, SMS sent or data sessions started in the sample',
    SAMPLE_VOLUME   NUMBER(16,2) NOT NULL COMMENT 'Sample volume: minutes, SMS or MB',
    SCALED_EVENTS   NUMBER(16,0) NOT NULL COMMENT 'Calls, SMS or sessions of every line, estimated from the sample',
    SCALED_VOLUME   NUMBER(18,2) NOT NULL COMMENT 'Minutes, SMS or MB of every line: the hour''s share of the sample times the day''s total',
    CONSTRAINT PK_FCT_USAGE_HOUR PRIMARY KEY (USAGE_DATE, HOUR_OF_DAY, SERVICE_CODE) RELY
) COMMENT = 'Calls, SMS and mobile data by hour of day (the 7-day event sample, scaled to each day''s totals)'
AS
WITH e AS (
    SELECT u.USAGE_ID, u.USAGE_DATE, us.ID AS SPEC
    FROM SID_ANALYTICS.COMMON.USAGE u
    JOIN SID_ANALYTICS.COMMON.USAGE_SPECIFICATION us ON us.USAGE_SPECIFICATION_ID = u.USAGE_SPECIFICATION_ID AND us.ID IN ('US-7', 'US-8', 'US-9')
), v AS (
    SELECT e.USAGE_ID, e.USAGE_DATE, e.SPEC,
           MAX(IFF(cs.ID = 'CAR-U13', c.VALUE, NULL)) AS EVENT_TYPE,
           MAX(IFF(cs.ID = 'CAR-U7', TRY_TO_DOUBLE(c.VALUE), NULL)) AS SECONDS,
           MAX(IFF(cs.ID = 'CAR-U12', TRY_TO_DOUBLE(c.VALUE), NULL)) AS MB
    FROM e
    JOIN SID_ANALYTICS.COMMON.USAGE_CHARACTERISTIC_VALUE c ON c.USAGE_ID = e.USAGE_ID
    JOIN SID_ANALYTICS.COMMON.CHARACTERISTIC_SPECIFICATION cs ON cs.CHARACTERISTIC_SPECIFICATION_ID = c.USAGE_SPEC_CHARACTERISTIC_ID
     AND cs.ID IN ('CAR-U13', 'CAR-U7', 'CAR-U12')
    GROUP BY 1, 2, 3
), h AS (
    SELECT v.USAGE_DATE::DATE AS D, HOUR(v.USAGE_DATE) AS H, DECODE(v.SPEC, 'US-7', 'VOZ', 'US-8', 'SMS', 'DADOS') AS SVC,
           COUNT(*) AS EVENTS,
           SUM(CASE v.SPEC WHEN 'US-7' THEN COALESCE(v.SECONDS, 0) / 60 WHEN 'US-8' THEN 1 ELSE COALESCE(v.MB, 0) END) AS VOLUME
    FROM v
    WHERE v.EVENT_TYPE IN ('VOZ_ORIGINADA', 'SMS_ORIGINADO', 'DADOS')
    GROUP BY 1, 2, 3
), day_total AS (
    SELECT USAGE_DATE AS D, SUM(VOICE_MINUTES) AS VOZ, SUM(SMS_COUNT) AS SMS, SUM(DATA_GB) * 1024 AS DADOS
    FROM SID_ANALYTICS.SEMANTIC.FCT_USAGE_DAY WHERE SERVICE_CODE = 'MOBILE' GROUP BY 1
), s AS (
    SELECT h.*, SUM(h.VOLUME) OVER (PARTITION BY h.D, h.SVC) AS DAY_SAMPLE,
           CASE h.SVC WHEN 'VOZ' THEN t.VOZ WHEN 'SMS' THEN t.SMS ELSE t.DADOS END AS DAY_ALL
    FROM h JOIN day_total t ON t.D = h.D
)
SELECT s.D, DATE_TRUNC(month, s.D)::DATE, s.H, LPAD(s.H::VARCHAR, 2, '0') || ':00',
       IFF(DAYOFWEEKISO(s.D) >= 6, 'Fim de semana', 'Dia útil'),
       s.SVC, DECODE(s.SVC, 'VOZ', 'Chamadas de voz', 'SMS', 'SMS', 'Dados móveis'),
       s.EVENTS, ROUND(s.VOLUME, 2),
       ROUND(s.EVENTS * s.DAY_ALL / NULLIF(s.DAY_SAMPLE, 0)), ROUND(s.VOLUME * s.DAY_ALL / NULLIF(s.DAY_SAMPLE, 0), 2)
FROM s;

-- -----------------------------------------------------------------------------
-- FCT_ROAMING_VISITOR_DAY: foreign visitors on SnowTelco's network (US-10), by day, the
-- district of the site and their home country. A visitor passes through several sites in a
-- day, so the counts are visitor-site-days, not people.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_ROAMING_VISITOR_DAY (
    VISIT_DATE         DATE         NOT NULL COMMENT 'Day',
    MONTH_START        DATE         NOT NULL COMMENT 'Month of the day',
    DISTRICT           VARCHAR      NOT NULL COMMENT 'District of the sites',
    HOME_COUNTRY       VARCHAR      NOT NULL COMMENT 'Country of the visitors'' operator, e.g. Reino Unido',
    VISITOR_SITE_DAYS  NUMBER(12,0) NOT NULL COMMENT 'Visitors counted at each site, summed over the sites (one visitor at three sites counts three)',
    DATA_GB            NUMBER(14,3) NOT NULL COMMENT 'Data the visitors used (GB of 1024 MB)',
    VOICE_MINUTES      NUMBER(14,1) NOT NULL COMMENT 'Voice minutes the visitors made',
    CONSTRAINT PK_FCT_ROAMING_VISITOR_DAY PRIMARY KEY (VISIT_DATE, DISTRICT, HOME_COUNTRY) RELY
) COMMENT = 'Foreign visitors'' traffic on SnowTelco''s network by day, district and home country (Usage US-10); the storyline weeks and the last 14 days'
AS
WITH u AS (
    SELECT u.USAGE_ID, u.USAGE_DATE::DATE AS D
    FROM SID_ANALYTICS.COMMON.USAGE u
    JOIN SID_ANALYTICS.COMMON.USAGE_SPECIFICATION us ON us.USAGE_SPECIFICATION_ID = u.USAGE_SPECIFICATION_ID AND us.ID = 'US-10'
), v AS (
    SELECT u.USAGE_ID, u.D,
           MAX(IFF(cs.ID = 'CAR-U14', c.VALUE, NULL)) AS SITE_CODE,
           MAX(IFF(cs.ID = 'CAR-U15', c.VALUE, NULL)) AS ISO2,
           SUM(IFF(cs.ID = 'CAR-U16', TRY_TO_DOUBLE(c.VALUE), 0)) AS VISITORS,
           SUM(IFF(cs.ID = 'CAR-U1', TRY_TO_DOUBLE(c.VALUE), 0)) AS MB,
           SUM(IFF(cs.ID = 'CAR-U2', TRY_TO_DOUBLE(c.VALUE), 0)) AS MINUTES
    FROM u
    JOIN SID_ANALYTICS.COMMON.USAGE_CHARACTERISTIC_VALUE c ON c.USAGE_ID = u.USAGE_ID
    JOIN SID_ANALYTICS.COMMON.CHARACTERISTIC_SPECIFICATION cs ON cs.CHARACTERISTIC_SPECIFICATION_ID = c.USAGE_SPEC_CHARACTERISTIC_ID
     AND cs.ID IN ('CAR-U14', 'CAR-U15', 'CAR-U16', 'CAR-U1', 'CAR-U2')
    GROUP BY 1, 2
)
SELECT v.D, DATE_TRUNC(month, v.D)::DATE, COALESCE(s.DISTRICT, 'n/d'), COALESCE(co.NAME, v.ISO2),
       SUM(v.VISITORS), ROUND(SUM(v.MB) / 1024, 3), ROUND(SUM(v.MINUTES), 1)
FROM v
LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_SITE s ON s.SITE_CODE = v.SITE_CODE
LEFT JOIN SID_ANALYTICS.COMMON.COUNTRY co ON co.ISO2_CODE = v.ISO2
GROUP BY 1, 2, 3, 4;

-- -----------------------------------------------------------------------------
-- FCT_RATED_USAGE: one row per rated charge outside the plan (ProductUsage: a non-EU roaming
-- day, an extra data pack, an EU roaming surcharge), with the bill line that charged it.
-- A postpaid charge goes on its month's bill, or on a later one when its TAP record came in
-- after the bill run. One left off every bill is pending when the account still has a bill run
-- to come; prescribed when its next bill came more than six months after the use (the right to
-- charge for a service lapses then: Lei 23/96 art. 10.º, n.º 1); and lost when the customer left
-- and the final bill (of the month they left) went out without it. A charge rated at EUR 0.00
-- gets no bill line. A prepaid charge is taken from the line's credit, with no bill.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE (
    RATED_USAGE_ID     NUMBER(38,0) NOT NULL COMMENT 'SID ProductUsage ID',
    CHARGE_KIND_CODE   VARCHAR      NOT NULL COMMENT 'UP-ROAM-DIA, UP-PACOTE-5GB or UP-SOBRETAXA-UE',
    CHARGE_KIND        VARCHAR      NOT NULL COMMENT 'Roaming fora da UE (dia), Pacote de dados 5 GB or Sobretaxa de roaming na UE',
    USAGE_DATE         DATE         NOT NULL COMMENT 'Day of the use',
    USAGE_MONTH        DATE         NOT NULL COMMENT 'Month of the use',
    ACCESS_ID          NUMBER(38,0) COMMENT 'Line (AtomicProduct) the charge is for',
    CUSTOMER_ID        NUMBER(38,0) COMMENT 'Customer of the line',
    BILLING_ACCOUNT_ID NUMBER(38,0) COMMENT 'Billing account of the line',
    IS_PREPAID         BOOLEAN      NOT NULL COMMENT 'TRUE for a prepaid line: the charge is taken from its credit',
    COUNTRY            VARCHAR      COMMENT 'Roaming: country visited, e.g. Estados Unidos',
    ROAMING_ZONE       VARCHAR      COMMENT 'Roaming: SnowTelco tariff zone, e.g. Z2',
    DATA_MB            NUMBER(14,1) COMMENT 'Data rated (MB)',
    VOICE_MINUTES      NUMBER(12,1) COMMENT 'Voice minutes rated, made and received',
    SMS_COUNT          NUMBER(10,0) COMMENT 'SMS rated',
    AMOUNT_EUR         NUMBER(12,2) NOT NULL COMMENT 'Rated amount, EUR excluding VAT',
    BILL_LINE_ID       NUMBER(38,0) COMMENT 'Bill line that charged it; NULL when not billed',
    BILL_MONTH         DATE         COMMENT 'Service month of that bill',
    BILL_DATE          DATE         COMMENT 'Issue date of that bill',
    IS_BILLED          BOOLEAN      NOT NULL COMMENT 'TRUE when a bill line charged it',
    BILLING_OUTCOME    VARCHAR      NOT NULL COMMENT 'Faturado no mês, Faturado mais tarde, Por faturar, Prescrito, Conta encerrada, Sem valor (rated at EUR 0.00) or Pré-pago',
    IS_REVENUE_LEAKAGE BOOLEAN      NOT NULL COMMENT 'TRUE when a postpaid charge will never be billed: prescribed or its account closed',
    CONSTRAINT PK_FCT_RATED_USAGE PRIMARY KEY (RATED_USAGE_ID) RELY
) COMMENT = 'Rated charges outside the plan (ProductUsage), with the bill line that charged each or why none did'
AS
WITH r AS (
    SELECT pu.PRODUCT_USAGE_ID, us.ID AS KIND, pu.USAGE_DATE::DATE AS D, pu.PRODUCT_ID
    FROM SID_ANALYTICS.COMMON.PRODUCT_USAGE pu
    JOIN SID_ANALYTICS.COMMON.USAGE_SPECIFICATION us ON us.USAGE_SPECIFICATION_ID = pu.USAGE_SPECIFICATION_ID
     AND us.ID IN ('UP-ROAM-DIA', 'UP-PACOTE-5GB', 'UP-SOBRETAXA-UE')
), v AS (
    SELECT r.PRODUCT_USAGE_ID,
           MAX(IFF(cs.ID = 'CAR-U5', c.VALUE, NULL)) AS ISO2,
           MAX(IFF(cs.ID = 'CAR-U17', c.VALUE, NULL)) AS ZONE,
           SUM(IFF(cs.ID = 'CAR-U1', TRY_TO_DOUBLE(c.VALUE), NULL)) AS MB,
           SUM(IFF(cs.ID IN ('CAR-U2', 'CAR-U18'), TRY_TO_DOUBLE(c.VALUE), NULL)) AS MINUTES,
           SUM(IFF(cs.ID = 'CAR-U3', TRY_TO_DOUBLE(c.VALUE), NULL)) AS SMS,
           SUM(IFF(cs.ID = 'CAR-U19', TRY_TO_DOUBLE(c.VALUE), 0)) AS EUR
    FROM r
    JOIN SID_ANALYTICS.COMMON.USAGE_CHARACTERISTIC_VALUE c ON c.USAGE_ID = r.PRODUCT_USAGE_ID
    JOIN SID_ANALYTICS.COMMON.CHARACTERISTIC_SPECIFICATION cs ON cs.CHARACTERISTIC_SPECIFICATION_ID = c.USAGE_SPEC_CHARACTERISTIC_ID
     AND cs.ID IN ('CAR-U5', 'CAR-U17', 'CAR-U1', 'CAR-U2', 'CAR-U18', 'CAR-U3', 'CAR-U19')
    GROUP BY 1
), b AS (
    SELECT x.PRODUCT_USAGE_ID, MIN(bl.BILL_LINE_ID) AS BILL_LINE_ID, MIN(bl.BILL_MONTH) AS BILL_MONTH, MIN(bl.BILL_DATE) AS BILL_DATE
    FROM SID_CORE.COMMON.APPLIED_USAGE_RATE_REPRESENTS_RATED_APPLIED_CUSTOMER_BILLING_PRODUCT_USAGE_RATE x
    JOIN SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE bl ON bl.BILL_LINE_ID = x.APPLIED_CUSTOMER_BILLING_PRODUCT_USAGE_RATE_ID AND bl.ALLOCATION_N = 1
    GROUP BY 1
), last_bill AS (
    SELECT BILLING_ACCOUNT_ID, MAX(BILL_DATE) AS LAST_BILL_DATE, MAX(BILL_MONTH) AS LAST_BILL_MONTH
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE WHERE NOT IS_CREDIT_NOTE GROUP BY 1
), j AS (
    SELECT r.*, v.ISO2, v.ZONE, v.MB, v.MINUTES, v.SMS, v.EUR, ap.CUSTOMER_ID, ap.CUSTOMER_BILLING_ACCOUNT_ID AS ACCOUNT_ID,
           COALESCE(k.IS_PREPAID, FALSE) AS IS_PREPAID, b.BILL_LINE_ID, b.BILL_MONTH, b.BILL_DATE, lb.LAST_BILL_DATE,
           lb.LAST_BILL_MONTH, dc.CUSTOMER_UNTIL
    FROM r
    JOIN v ON v.PRODUCT_USAGE_ID = r.PRODUCT_USAGE_ID
    LEFT JOIN SID_ANALYTICS.PRODUCT.ATOMIC_PRODUCT ap ON ap.ATOMIC_PRODUCT_ID = r.PRODUCT_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_COMPONENT k ON k.COMPONENT_ID = ap.ATOMIC_PRODUCT_SPECIFICATION_ID
    LEFT JOIN b ON b.PRODUCT_USAGE_ID = r.PRODUCT_USAGE_ID
    LEFT JOIN last_bill lb ON lb.BILLING_ACCOUNT_ID = ap.CUSTOMER_BILLING_ACCOUNT_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER dc ON dc.CUSTOMER_ID = ap.CUSTOMER_ID
), o AS (
    SELECT j.*,
           CASE WHEN j.IS_PREPAID THEN 'Pré-pago'
                WHEN j.BILL_LINE_ID IS NOT NULL AND j.BILL_MONTH <= DATE_TRUNC(month, j.D) THEN 'Faturado no mês'
                WHEN j.BILL_LINE_ID IS NOT NULL THEN 'Faturado mais tarde'
                WHEN ROUND(j.EUR, 2) = 0 THEN 'Sem valor'
                -- a bill came after the six months: every bill before it had passed the charge over
                WHEN j.LAST_BILL_DATE > DATEADD(month, 6, j.D) THEN 'Prescrito'
                -- the final bill, for the month the customer left, has gone out
                WHEN j.CUSTOMER_UNTIL IS NOT NULL AND j.LAST_BILL_MONTH >= DATE_TRUNC(month, j.CUSTOMER_UNTIL) THEN 'Conta encerrada'
                ELSE 'Por faturar' END AS OUTCOME
    FROM j
)
SELECT o.PRODUCT_USAGE_ID, o.KIND,
       DECODE(o.KIND, 'UP-ROAM-DIA', 'Roaming fora da UE (dia)', 'UP-PACOTE-5GB', 'Pacote de dados 5 GB', 'Sobretaxa de roaming na UE'),
       o.D, DATE_TRUNC(month, o.D)::DATE, o.PRODUCT_ID, o.CUSTOMER_ID, o.ACCOUNT_ID, o.IS_PREPAID,
       COALESCE(co.NAME, o.ISO2), o.ZONE, ROUND(o.MB, 1), ROUND(o.MINUTES, 1), o.SMS, ROUND(o.EUR, 2),
       o.BILL_LINE_ID, o.BILL_MONTH, o.BILL_DATE, o.BILL_LINE_ID IS NOT NULL, o.OUTCOME,
       o.OUTCOME IN ('Prescrito', 'Conta encerrada')
FROM o
LEFT JOIN SID_ANALYTICS.COMMON.COUNTRY co ON co.ISO2_CODE = o.ISO2;

-- -----------------------------------------------------------------------------
-- FCT_WHOLESALE_DAY: daily wholesale traffic with each roaming partner (TAP records through
-- the clearing house, UP-TAP-DIA) and national operator (interconnection, UP-ITX-DIA), by
-- direction and service, with the settlement line a receivable day went on.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_WHOLESALE_DAY (
    WHOLESALE_USAGE_ID NUMBER(38,0) NOT NULL COMMENT 'SID ProductUsage ID',
    TRAFFIC_DATE       DATE         NOT NULL COMMENT 'Day of the traffic',
    TRAFFIC_MONTH      DATE         NOT NULL COMMENT 'Month of the traffic',
    PARTNER_ID         NUMBER(38,0) COMMENT 'Roaming partner or national operator',
    TRAFFIC_TYPE       VARCHAR      NOT NULL COMMENT 'Roaming internacional or Interligação nacional',
    DIRECTION          VARCHAR      NOT NULL COMMENT 'A receber (the partner pays SnowTelco) or A pagar (SnowTelco pays the partner)',
    SERVICE            VARCHAR      NOT NULL COMMENT 'Dados, Voz, SMS, Terminação fixa or Terminação móvel',
    VOLUME             NUMBER(16,3) COMMENT 'Volume in UNIT',
    UNIT               VARCHAR      COMMENT 'GB, min or SMS',
    AMOUNT_EUR         NUMBER(14,2) NOT NULL COMMENT 'Value of the day''s traffic at the wholesale rate, EUR (positive both ways)',
    SETTLEMENT_LINE_ID NUMBER(38,0) COMMENT 'Settlement line a receivable day was charged on; NULL for payables and days not yet settled',
    IS_SETTLED         BOOLEAN      COMMENT 'Receivables: TRUE when the day is on a settlement line; NULL for payables',
    CONSTRAINT PK_FCT_WHOLESALE_DAY PRIMARY KEY (WHOLESALE_USAGE_ID) RELY
) COMMENT = 'Daily wholesale traffic with roaming partners and national operators (ProductUsage), with the settlement line it went on'
AS
WITH w AS (
    SELECT pu.PRODUCT_USAGE_ID, us.ID AS SPEC, pu.USAGE_DATE::DATE AS D
    FROM SID_ANALYTICS.COMMON.PRODUCT_USAGE pu
    JOIN SID_ANALYTICS.COMMON.USAGE_SPECIFICATION us ON us.USAGE_SPECIFICATION_ID = pu.USAGE_SPECIFICATION_ID AND us.ID IN ('UP-TAP-DIA', 'UP-ITX-DIA')
), v AS (
    SELECT w.PRODUCT_USAGE_ID,
           MAX(IFF(cs.ID = 'CAR-U13', c.VALUE, NULL)) AS DIR_SERVICE,
           MAX(IFF(cs.ID = 'CAR-U12', TRY_TO_DOUBLE(c.VALUE), NULL)) AS MB,
           MAX(IFF(cs.ID = 'CAR-U2', TRY_TO_DOUBLE(c.VALUE), NULL)) AS MINUTES,
           MAX(IFF(cs.ID = 'CAR-U3', TRY_TO_DOUBLE(c.VALUE), NULL)) AS SMS,
           MAX(IFF(cs.ID = 'CAR-U19', TRY_TO_DOUBLE(c.VALUE), NULL)) AS EUR
    FROM w
    JOIN SID_ANALYTICS.COMMON.USAGE_CHARACTERISTIC_VALUE c ON c.USAGE_ID = w.PRODUCT_USAGE_ID
    JOIN SID_ANALYTICS.COMMON.CHARACTERISTIC_SPECIFICATION cs ON cs.CHARACTERISTIC_SPECIFICATION_ID = c.USAGE_SPEC_CHARACTERISTIC_ID
     AND cs.ID IN ('CAR-U13', 'CAR-U12', 'CAR-U2', 'CAR-U3', 'CAR-U19')
    GROUP BY 1
), p AS (
    SELECT USAGE_ID, MIN(PARTY_ROLE_ID) AS PARTNER_ID FROM SID_ANALYTICS.COMMON.USAGE_INVOLVES GROUP BY 1
), s AS (
    SELECT PRODUCT_USAGE_ID, MIN(APPLIED_PARTY_BILLING_PRODUCT_USAGE_RATE_ID) AS LINE_ID
    FROM SID_CORE.ENGAGED_PARTY.APPLIED_USAGE_RATE_REPRESENTS_RATED_APPLIED_PARTY_BILLING_PRODUCT_USAGE_RATE GROUP BY 1
)
SELECT w.PRODUCT_USAGE_ID, w.D, DATE_TRUNC(month, w.D)::DATE, p.PARTNER_ID,
       IFF(w.SPEC = 'UP-TAP-DIA', 'Roaming internacional', 'Interligação nacional'),
       IFF(SPLIT_PART(v.DIR_SERVICE, ' ', 1) = 'A_RECEBER', 'A receber', 'A pagar'),
       DECODE(SPLIT_PART(v.DIR_SERVICE, ' ', 2), 'DADOS', 'Dados', 'VOZ', 'Voz', 'SMS', 'SMS', 'TERMINACAO_FIXA', 'Terminação fixa', 'Terminação móvel'),
       COALESCE(ROUND(v.MB / 1024, 3), v.MINUTES, v.SMS),
       CASE WHEN v.MB IS NOT NULL THEN 'GB' WHEN v.MINUTES IS NOT NULL THEN 'min' WHEN v.SMS IS NOT NULL THEN 'SMS' END,
       ROUND(COALESCE(v.EUR, 0), 2), s.LINE_ID,
       IFF(SPLIT_PART(v.DIR_SERVICE, ' ', 1) = 'A_RECEBER', s.LINE_ID IS NOT NULL, NULL)
FROM w
JOIN v ON v.PRODUCT_USAGE_ID = w.PRODUCT_USAGE_ID
LEFT JOIN p ON p.USAGE_ID = w.PRODUCT_USAGE_ID
LEFT JOIN s ON s.PRODUCT_USAGE_ID = w.PRODUCT_USAGE_ID;
