-- =============================================================================
-- Semantic layer: installs within 10 days (SV_SERVICE_QUALITY)
-- A sign-up that needs a technician gets its installation day when it is sold: the work order is
-- created minutes after the order with that day as its target, so an install that will take more
-- than 10 days is known on the order day. One in four of those customers files a written complaint
-- about the delay, and every day past the tenth puts off the monthly fee.
--   FCT_INSTALL         one row per sign-up with an installation: the order, its target and go-live
--                       days, whether it was known on the order day to go past 10 days, the fee put
--                       off, and the complaint about the delay.
--   FCT_INSTALL_MONTH   by month of the order: installs, those past 10 days, complaints, fee put off.
--   FCT_INSTALL_LEAD    by days from order to go-live past the tenth: installs and complaints. The
--                       complaint rate falls with longer leads only because a complaint is filed 11 to
--                       19 days after the order and must come after the install, not because longer
--                       waits bother customers less.
-- A complaint about a delay names no order in SID: it is matched, as in 2sc_complaints_plan.sql, by
-- the customer, its cause (atraso na instalação do serviço) and the 30 days after the order.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- FCT_INSTALL: one row per sign-up with an installation.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_INSTALL (
    ORDER_ID            NUMBER(38,0) NOT NULL COMMENT 'Order (FCT_ORDER)',
    ORDER_NUMBER        VARCHAR      NOT NULL COMMENT 'Order number',
    CUSTOMER_ID         NUMBER(38,0) NOT NULL COMMENT 'Customer (DIM_CUSTOMER)',
    OFFERING_ID         NUMBER(38,0) COMMENT 'Offering sold (DIM_OFFERING)',
    OFFERING            VARCHAR      COMMENT 'Offering name',
    SALES_CHANNEL       VARCHAR      COMMENT 'Channel of the sale',
    DISTRICT            VARCHAR      COMMENT 'District of the work order',
    WORK_ORDER_ID       NUMBER(38,0) COMMENT 'Installation work order (FCT_FIELD_WORK_ORDER)',
    ORDER_DATE          DATE         NOT NULL COMMENT 'Day it was sold',
    ORDER_MONTH         DATE         COMMENT 'Month it was sold; NULL before the reporting calendar starts',
    TARGET_DATE         DATE         COMMENT 'Installation day the work order was given when it was created, minutes after the order',
    COMPLETED_DATE      DATE         COMMENT 'Day the service went live',
    LEAD_DAYS           NUMBER(5,0)  COMMENT 'Days from the order to go-live',
    IS_OVER_10_DAYS     BOOLEAN      NOT NULL COMMENT 'Went live more than 10 days after the order',
    IS_KNOWN_AT_ORDER   BOOLEAN      NOT NULL COMMENT 'Its target day was more than 10 days after the order: known on the order day',
    FIRST_VISIT_FAILED  BOOLEAN      NOT NULL COMMENT 'The first technician visit failed (it is rebooked before the target, so it never delays the install)',
    MONTHLY_FEE_EUR     NUMBER(10,2) COMMENT 'The offering''s monthly fee, EUR before VAT',
    DAYS_OVER_10        NUMBER(5,0)  NOT NULL COMMENT 'Days past the tenth',
    FEE_PUT_OFF_EUR     NUMBER(10,2) NOT NULL COMMENT 'Monthly fee put off by those days: days x fee x 12 / 365, EUR before VAT',
    IS_IN_WINDOW        BOOLEAN      NOT NULL COMMENT 'Sold 60 days or more before the end of the data, so a complaint about it has had time to come',
    HAS_COMPLAINT       BOOLEAN      NOT NULL COMMENT 'The customer filed a written complaint about a late installation within 30 days of the order',
    COMPLAINT_ID        NUMBER(38,0) COMMENT 'That complaint (FCT_COMPLAINT)',
    CONSTRAINT PK_FCT_INSTALL PRIMARY KEY (ORDER_ID) RELY
) COMMENT = 'Installs within 10 days: each sign-up with an installation, whether it was known on the order day to go past 10 days, the fee put off and the complaint'
AS
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE) AS DATA_END, MIN(MONTH_START) AS FIRST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), o AS (
    SELECT o.*, w.TARGET_DATE, w.DISTRICT, w.FIRST_VISIT_FAILURE, f.OFFERING, f.MONTHLY_PRICE_NET_EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_ORDER o
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_FIELD_WORK_ORDER w ON w.WORK_ORDER_ID = o.INSTALL_WORK_ORDER_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING f ON f.OFFERING_ID = o.OFFERING_ID
    WHERE o.ORDER_TYPE = 'Adesão' AND o.NEEDS_INSTALLATION
), c AS (
    -- the first complaint about a late installation by the customer in the 30 days after each order
    SELECT o.ORDER_ID, MIN_BY(k.COMPLAINT_ID, k.FILED_TS) AS COMPLAINT_ID
    FROM o
    JOIN SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT k ON k.CUSTOMER_ID = o.CUSTOMER_ID AND k.CAUSE = 'atraso na instalação do serviço'
     AND k.FILED_DATE BETWEEN o.ORDER_DATE AND DATEADD(day, 30, o.ORDER_DATE)
    WHERE o.LEAD_DAYS > 10
    GROUP BY 1
)
SELECT o.ORDER_ID, o.ORDER_NUMBER, o.CUSTOMER_ID, o.OFFERING_ID, o.OFFERING, o.SALES_CHANNEL, o.DISTRICT, o.INSTALL_WORK_ORDER_ID, o.ORDER_DATE,
       IFF(DATE_TRUNC(month, o.ORDER_DATE) >= cal.FIRST_MONTH, DATE_TRUNC(month, o.ORDER_DATE), NULL), o.TARGET_DATE, o.COMPLETED_DATE, o.LEAD_DAYS,
       COALESCE(o.LEAD_DAYS > 10, FALSE), COALESCE(DATEDIFF(day, o.ORDER_DATE, o.TARGET_DATE) > 10, FALSE), o.FIRST_VISIT_FAILURE IS NOT NULL,
       o.MONTHLY_PRICE_NET_EUR, GREATEST(COALESCE(o.LEAD_DAYS, 0) - 10, 0),
       ROUND(GREATEST(COALESCE(o.LEAD_DAYS, 0) - 10, 0) * COALESCE(o.MONTHLY_PRICE_NET_EUR, 0) * 12 / 365, 2),
       o.ORDER_DATE <= DATEADD(day, -60, cal.DATA_END), c.COMPLAINT_ID IS NOT NULL, c.COMPLAINT_ID
FROM o CROSS JOIN cal
LEFT JOIN c ON c.ORDER_ID = o.ORDER_ID;

-- -----------------------------------------------------------------------------
-- FCT_INSTALL_MONTH: by month of the order.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_INSTALL_MONTH (
    MONTH_START         DATE         NOT NULL COMMENT 'Month the orders were taken',
    INSTALLS            NUMBER(9,0)  NOT NULL COMMENT 'Sign-ups with an installation',
    OVER_10_DAYS        NUMBER(9,0)  NOT NULL COMMENT 'Went live more than 10 days after the order',
    KNOWN_AT_ORDER      NUMBER(9,0)  NOT NULL COMMENT 'Known on the order day to go past 10 days',
    COMPLAINTS          NUMBER(9,0)  NOT NULL COMMENT 'Written complaints about the delay',
    DAYS_OVER_10        NUMBER(9,0)  NOT NULL COMMENT 'Days past the tenth, over all the installs',
    FEE_PUT_OFF_EUR     NUMBER(12,2) NOT NULL COMMENT 'Monthly fee put off by them, EUR before VAT',
    LEAD_DAYS_TOTAL     NUMBER(12,0) NOT NULL COMMENT 'Days from order to go-live, summed, for the average',
    LIVE                NUMBER(9,0)  NOT NULL COMMENT 'Of the installs, gone live',
    CONSTRAINT PK_FCT_INSTALL_MONTH PRIMARY KEY (MONTH_START) RELY
) COMMENT = 'Installs within 10 days: by month of the order, the installs, those past 10 days, the complaints and the fee put off'
AS
SELECT ORDER_MONTH, COUNT(*), COUNT_IF(IS_OVER_10_DAYS), COUNT_IF(IS_KNOWN_AT_ORDER), COUNT_IF(HAS_COMPLAINT), SUM(DAYS_OVER_10), SUM(FEE_PUT_OFF_EUR),
       COALESCE(SUM(LEAD_DAYS), 0), COUNT(COMPLETED_DATE)
FROM SID_ANALYTICS.SEMANTIC.FCT_INSTALL
WHERE ORDER_MONTH IS NOT NULL
GROUP BY 1;

-- -----------------------------------------------------------------------------
-- FCT_INSTALL_LEAD: by days from the order to go-live, past the tenth.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE SID_ANALYTICS.SEMANTIC.FCT_INSTALL_LEAD (
    LEAD_BAND_ORDER     NUMBER(2,0)  NOT NULL COMMENT 'Order of the bands',
    LEAD_BAND           VARCHAR      NOT NULL COMMENT '11 a 12 dias, 13 a 14 dias, 15 a 17 dias, 18 a 19 dias or 20 dias ou mais',
    INSTALLS            NUMBER(9,0)  NOT NULL COMMENT 'Installs past 10 days in the band, sold 60 days or more before the end of the data',
    COMPLAINTS          NUMBER(9,0)  NOT NULL COMMENT 'Of them, followed by a complaint about the delay',
    CONVERSION          NUMBER(7,5)  NOT NULL COMMENT 'Share that became a complaint (a decimal)',
    CONSTRAINT PK_FCT_INSTALL_LEAD PRIMARY KEY (LEAD_BAND) RELY
) COMMENT = 'Installs within 10 days: the complaints about a delay by how long it was, over the whole data'
AS
SELECT b.O, b.BAND, COUNT(*), COUNT_IF(i.HAS_COMPLAINT), ROUND(COUNT_IF(i.HAS_COMPLAINT) / COUNT(*), 5)
FROM SID_ANALYTICS.SEMANTIC.FCT_INSTALL i
JOIN (SELECT column1 AS O, column2 AS BAND, column3 AS LO, column4 AS HI
      FROM VALUES (1, '11 a 12 dias', 11, 12), (2, '13 a 14 dias', 13, 14), (3, '15 a 17 dias', 15, 17), (4, '18 a 19 dias', 18, 19), (5, '20 dias ou mais', 20, 100000)) b
  ON i.LEAD_DAYS BETWEEN b.LO AND b.HI
WHERE i.IS_IN_WINDOW
GROUP BY 1, 2;
