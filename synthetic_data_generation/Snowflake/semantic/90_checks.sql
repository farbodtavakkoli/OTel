-- =============================================================================
-- Semantic layer checks. A check that returns 'CHECK FAILED ...' fails the phase.
-- They compare the layer with SID_CORE and with itself, so they hold on any data load.
-- Every condition fails closed: an empty or missing input is a failure, not a pass.
-- =============================================================================

-- Build: SID did not change while the layer was built (no data load ran at the same time).
WITH now_ AS (
    SELECT (SELECT COUNT(*) FROM SID_CORE.CUSTOMER.CUSTOMER) AS SID_CUSTOMERS,
           GREATEST((SELECT MAX(_LOADED_AT) FROM SID_CORE.CUSTOMER.CUSTOMER), (SELECT MAX(_LOADED_AT) FROM SID_CORE.CUSTOMER.PRODUCT_OFFERING_INSTANCE),
                    (SELECT MAX(_LOADED_AT) FROM SID_CORE.PRODUCT.PRODUCT), (SELECT MAX(_LOADED_AT) FROM SID_CORE.COMMON.APPLIED_CUSTOMER_BILLING_RATE),
                    (SELECT MAX(_LOADED_AT) FROM SID_CORE.ENGAGED_PARTY.PARTY_PAYMENT)) AS SID_LOADED_AT
)
SELECT IFF(COALESCE(b.SID_CUSTOMERS = n.SID_CUSTOMERS AND b.SID_LOADED_AT = n.SID_LOADED_AT AND n.SID_CUSTOMERS > 0, FALSE),
           'OK (build): built from SID load ' || COALESCE(b.SID_LOAD_BATCH, 'n/a') || ', unchanged during the build',
           'CHECK FAILED (build): SID changed while the semantic layer was built (customers ' || COALESCE(b.SID_CUSTOMERS::VARCHAR, 'n/a') || ' -> '
             || COALESCE(n.SID_CUSTOMERS::VARCHAR, 'n/a') || ', last load ' || COALESCE(b.SID_LOADED_AT::VARCHAR, 'n/a') || ' -> '
             || COALESCE(n.SID_LOADED_AT::VARCHAR, 'n/a') || '): rerun the phase once the data load has finished')
FROM SID_ANALYTICS.SEMANTIC.BUILD_INFO b, now_ n;

-- Dimensions: every SID customer once, with a segment and a market; every offering a
-- subscription instantiates, with its offer type.
SELECT IFF(COALESCE(c.N = c.SID_N AND c.DISTINCT_N = c.N AND c.N > 0 AND c.UNCLASSIFIED = 0 AND o.IN_USE > 0 AND o.MISSING = 0 AND o.UNCLASSIFIED = 0, FALSE),
           'OK (dimensions): ' || c.N || ' customers, ' || o.IN_USE || ' offerings in use',
           'CHECK FAILED (dimensions): DIM_CUSTOMER ' || c.N || ' rows (' || c.DISTINCT_N || ' distinct) for ' || c.SID_N || ' SID customers, '
             || c.UNCLASSIFIED || ' without segment or market; ' || o.IN_USE || ' offerings in use, missing ' || COALESCE(o.MISSING, 0)
             || ', without offer type ' || COALESCE(o.UNCLASSIFIED, 0))
FROM (SELECT COUNT(*) AS N, COUNT(DISTINCT CUSTOMER_ID) AS DISTINCT_N, COUNT_IF(SEGMENT IS NULL OR MARKET IS NULL) AS UNCLASSIFIED,
             (SELECT COUNT(*) FROM SID_CORE.CUSTOMER.CUSTOMER) AS SID_N
      FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER) c,
     (SELECT COUNT(*) AS IN_USE, COUNT_IF(o.OFFERING_ID IS NULL) AS MISSING, COUNT_IF(o.OFFER_TYPE IS NULL) AS UNCLASSIFIED
      FROM (SELECT DISTINCT PRODUCT_OFFERING_SPECIFICATION_ID FROM SID_CORE.CUSTOMER.PRODUCT_OFFERING_INSTANCE) u
      LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING o ON o.OFFERING_ID = u.PRODUCT_OFFERING_SPECIFICATION_ID) o;

-- Snapshots: each month's end equals its start plus additions minus removals, its start
-- equals the previous month's end, and every snapshot covers every month.
WITH m AS (
    SELECT 'customers' AS SNAPSHOT, MONTH_START, COUNT_IF(IS_ACTIVE_AT_START) AS AT_START, COUNT_IF(IS_ACTIVE_AT_END) AS AT_END,
           COUNT_IF(IS_ACQUIRED) AS ADDED, COUNT_IF(IS_CHURNED) AS REMOVED
    FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH GROUP BY 2
    UNION ALL
    SELECT 'subscriptions', MONTH_START, COUNT_IF(IS_ACTIVE_AT_START), COUNT_IF(IS_ACTIVE_AT_END), COUNT_IF(IS_GROSS_ADD), COUNT_IF(IS_DISCONNECT)
    FROM SID_ANALYTICS.SEMANTIC.FCT_SUBSCRIPTION_MONTH GROUP BY 2
    UNION ALL
    SELECT 'accesses', MONTH_START, COUNT_IF(IS_ACTIVE_AT_START), COUNT_IF(IS_ACTIVE_AT_END), COUNT_IF(IS_GROSS_ADD), COUNT_IF(IS_DISCONNECT)
    FROM SID_ANALYTICS.SEMANTIC.FCT_ACCESS_MONTH GROUP BY 2
), j AS (
    SELECT m.*, LAG(AT_END) OVER (PARTITION BY SNAPSHOT ORDER BY MONTH_START) AS PREVIOUS_END FROM m
), months AS (SELECT COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)
SELECT IFF(COALESCE(COUNT_IF(AT_END <> AT_START + ADDED - REMOVED) = 0 AND COUNT_IF(PREVIOUS_END <> AT_START) = 0
                    AND COUNT(*) = 3 * MAX(months.N) AND MAX(months.N) > 0, FALSE),
           'OK (snapshots): ' || COUNT(*) || ' snapshot months reconcile',
           'CHECK FAILED (snapshots): ' || COUNT(*) || ' snapshot months for ' || COALESCE(MAX(months.N), 0) || ' months; end <> start + additions - removals in '
             || COALESCE(LISTAGG(IFF(AT_END <> AT_START + ADDED - REMOVED, SNAPSHOT || ' ' || MONTH_START, NULL), ', '), 'none')
             || '; start <> previous end in ' || COALESCE(LISTAGG(IFF(PREVIOUS_END <> AT_START, SNAPSHOT || ' ' || MONTH_START, NULL), ', '), 'none'))
FROM j, months;

-- Snapshot keys are unique, and the latest snapshot holds exactly the customers,
-- subscriptions and accesses that SID has open (validFor without an end) and started by
-- the snapshot date.
WITH l AS (
    SELECT MONTH_START, SNAPSHOT_DATE FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH QUALIFY MONTH_START = MAX(MONTH_START) OVER ()
), k AS (
    SELECT (SELECT COUNT(*) - COUNT(DISTINCT CUSTOMER_ID, MONTH_START) FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH)
           + (SELECT COUNT(*) - COUNT(DISTINCT SUBSCRIPTION_ID, MONTH_START) FROM SID_ANALYTICS.SEMANTIC.FCT_SUBSCRIPTION_MONTH)
           + (SELECT COUNT(*) - COUNT(DISTINCT ACCESS_ID, MONTH_START) FROM SID_ANALYTICS.SEMANTIC.FCT_ACCESS_MONTH)
           + (SELECT COUNT(*) - COUNT(DISTINCT PORT_REQUEST_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_PORT) AS DUPLICATES,
           (SELECT COUNT_IF(f.IS_ACTIVE_AT_END) FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH f JOIN l ON l.MONTH_START = f.MONTH_START) AS CUST_LATEST,
           (SELECT COUNT_IF(c.CUSTOMER_UNTIL IS NULL AND c.CUSTOMER_SINCE <= l.SNAPSHOT_DATE) FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c, l) AS CUST_OPEN,
           (SELECT COUNT_IF(f.IS_ACTIVE_AT_END) FROM SID_ANALYTICS.SEMANTIC.FCT_SUBSCRIPTION_MONTH f JOIN l ON l.MONTH_START = f.MONTH_START) AS SUB_LATEST,
           (SELECT COUNT_IF(s.VALID_FOR_END_DATE_TIME IS NULL AND s.VALID_FOR_START_DATE_TIME::DATE <= l.SNAPSHOT_DATE)
            FROM SID_CORE.CUSTOMER.PRODUCT_OFFERING_INSTANCE s, l) AS SUB_OPEN,
           (SELECT COUNT_IF(f.IS_ACTIVE_AT_END) FROM SID_ANALYTICS.SEMANTIC.FCT_ACCESS_MONTH f JOIN l ON l.MONTH_START = f.MONTH_START) AS ACC_LATEST,
           (SELECT COUNT_IF(p.VALID_FOR_END_DATE_TIME IS NULL AND p.VALID_FOR_START_DATE_TIME::DATE <= l.SNAPSHOT_DATE)
            FROM SID_CORE.PRODUCT.PRODUCT p
            JOIN SID_CORE.PRODUCT.ATOMIC_PRODUCT ap ON ap.ATOMIC_PRODUCT_ID = p.PRODUCT_ID
            JOIN SID_ANALYTICS.SEMANTIC.DIM_COMPONENT dc ON dc.COMPONENT_ID = ap.ATOMIC_PRODUCT_SPECIFICATION_ID, l) AS ACC_OPEN,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_PORT) AS PORTS
)
SELECT IFF(COALESCE(k.DUPLICATES = 0 AND k.CUST_LATEST = k.CUST_OPEN AND k.SUB_LATEST = k.SUB_OPEN AND k.ACC_LATEST = k.ACC_OPEN
                    AND k.CUST_LATEST > 0 AND k.SUB_LATEST > 0 AND k.ACC_LATEST > 0 AND k.PORTS > 0, FALSE),
           'OK (snapshot keys): latest month holds ' || k.CUST_LATEST || ' customers, ' || k.SUB_LATEST || ' subscriptions, ' || k.ACC_LATEST
             || ' accesses; ' || k.PORTS || ' port requests',
           'CHECK FAILED (snapshot keys): duplicate keys ' || COALESCE(k.DUPLICATES::VARCHAR, 'n/a') || '; latest month vs open in SID: customers '
             || COALESCE(k.CUST_LATEST::VARCHAR, 'n/a') || ' vs ' || COALESCE(k.CUST_OPEN::VARCHAR, 'n/a') || ', subscriptions '
             || COALESCE(k.SUB_LATEST::VARCHAR, 'n/a') || ' vs ' || COALESCE(k.SUB_OPEN::VARCHAR, 'n/a') || ', accesses '
             || COALESCE(k.ACC_LATEST::VARCHAR, 'n/a') || ' vs ' || COALESCE(k.ACC_OPEN::VARCHAR, 'n/a') || '; port requests ' || COALESCE(k.PORTS, 0))
FROM k;

-- Bill lines: every SID bill line is present, allocation keeps every amount, and
-- almost all revenue reaches a subscription.
WITH sid AS (
    SELECT rs.ID AS LINE_TYPE_CODE, COUNT(*) AS N, SUM(r.QUANTITY) AS EUR
    FROM SID_CORE.COMMON.APPLIED_CUSTOMER_BILLING_RATE r
    JOIN SID_CORE.COMMON.ROOT_ENTITY rs ON rs.ROOT_ENTITY_ID = r.APPLIED_CUSTOMER_BILLING_RATE_SPEC_ID
    WHERE r.CUSTOMER_BILL_ID IS NOT NULL
    GROUP BY 1
), fct AS (
    SELECT LINE_TYPE_CODE, COUNT(DISTINCT BILL_LINE_ID) AS N, SUM(AMOUNT_EUR) AS EUR,
           SUM(IFF(SUBSCRIPTION_ID IS NULL AND NOT IS_VAT, AMOUNT_EUR, 0)) AS UNATTRIBUTED_EUR,
           SUM(IFF(IS_VAT, 0, AMOUNT_EUR)) AS NET_EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE
    GROUP BY 1
), shares AS (
    SELECT COUNT(*) AS BAD FROM (SELECT BILL_LINE_ID FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE GROUP BY 1 HAVING ABS(SUM(ALLOCATION_SHARE) - 1) > 1e-9)
), j AS (
    SELECT COALESCE(s.LINE_TYPE_CODE, f.LINE_TYPE_CODE) AS LINE_TYPE_CODE, COALESCE(s.N, 0) AS SID_N, COALESCE(f.N, 0) AS FCT_N,
           COALESCE(s.EUR, 0) AS SID_EUR, COALESCE(f.EUR, 0) AS FCT_EUR, COALESCE(f.UNATTRIBUTED_EUR, 0) AS UNATTRIBUTED_EUR, COALESCE(f.NET_EUR, 0) AS NET_EUR
    FROM sid s FULL OUTER JOIN fct f ON f.LINE_TYPE_CODE = s.LINE_TYPE_CODE
)
SELECT IFF(COALESCE(COUNT_IF(j.SID_N <> j.FCT_N OR ABS(j.SID_EUR - j.FCT_EUR) > 0.01) = 0 AND MAX(sh.BAD) = 0 AND SUM(j.FCT_N) > 0
                    AND ABS(SUM(j.UNATTRIBUTED_EUR)) <= 0.0001 * ABS(SUM(j.NET_EUR)), FALSE),
           'OK (bill lines): ' || SUM(j.FCT_N) || ' lines and ' || ROUND(SUM(j.FCT_EUR), 2) || ' EUR as in SID; EUR reaching no subscription '
             || ROUND(SUM(j.UNATTRIBUTED_EUR), 2),
           'CHECK FAILED (bill lines): line types whose lines or EUR differ from SID '
             || COALESCE(LISTAGG(IFF(j.SID_N <> j.FCT_N OR ABS(j.SID_EUR - j.FCT_EUR) > 0.01,
                                     j.LINE_TYPE_CODE || ' ' || j.FCT_N || '/' || j.SID_N || ' lines ' || ROUND(j.FCT_EUR, 2) || '/' || ROUND(j.SID_EUR, 2) || ' EUR',
                                     NULL), ', '), 'none')
             || '; lines whose shares do not add up to 1: ' || COALESCE(MAX(sh.BAD), 0) || '; EUR reaching no subscription: '
             || COALESCE(ROUND(SUM(j.UNATTRIBUTED_EUR), 2), 0) || '; lines in the fact: ' || COALESCE(SUM(j.FCT_N), 0))
FROM j, shares sh;

-- Top-ups: there are some, with positive amounts, each netted at a regional VAT rate.
SELECT IFF(COALESCE(COUNT(*) > 0 AND COUNT_IF(AMOUNT_GROSS_EUR <= 0 OR VAT_RATE IS NULL OR CUSTOMER_ID IS NULL) = 0, FALSE),
           'OK (top-ups): ' || COUNT(*) || ' top-ups, ' || ROUND(SUM(AMOUNT_NET_EUR), 2) || ' EUR net',
           'CHECK FAILED (top-ups): ' || COUNT(*) || ' top-ups, ' || COALESCE(COUNT_IF(AMOUNT_GROSS_EUR <= 0), 0) || ' not positive, '
             || COALESCE(COUNT_IF(VAT_RATE IS NULL), 0) || ' without a VAT rate, ' || COALESCE(COUNT_IF(CUSTOMER_ID IS NULL), 0) || ' without a customer')
FROM SID_ANALYTICS.SEMANTIC.FCT_TOPUP;

-- Known defects: the published answer key is the quality phase's, row for row, and the
-- quality phase ran on the SID load the layer was built from (a reload drops the key, so an
-- older key cannot pass).
WITH k AS (
    SELECT COUNT(*) AS N, HASH_AGG(DEFECT_N, DEFECT_TYPE, SID_ID, TRUE_VALUE, RECORDED_VALUE) AS H, MIN(APPLIED_AT) AS APPLIED_AT
    FROM SID_RAW.SYNTH.KNOWN_DEFECT
), p AS (
    SELECT COUNT(*) AS N, HASH_AGG(DEFECT_N, DEFECT_TYPE, SID_ID, TRUE_VALUE, RECORDED_VALUE) AS H, COUNT(DISTINCT DEFECT_CLASS) AS CLASSES
    FROM SID_ANALYTICS.SEMANTIC.KNOWN_DEFECT
)
SELECT IFF(COALESCE(p.N = k.N AND p.H = k.H AND p.N > 0 AND p.CLASSES = 7 AND k.APPLIED_AT >= b.SID_LOADED_AT, FALSE),
           'OK (known defects): ' || p.N || ' defects in ' || p.CLASSES || ' classes, applied ' || k.APPLIED_AT::VARCHAR || ' to the load built from',
           'CHECK FAILED (known defects): ' || COALESCE(p.N::VARCHAR, 'n/a') || ' published vs ' || COALESCE(k.N::VARCHAR, 'n/a') || ' in the answer key, '
             || COALESCE(p.CLASSES::VARCHAR, 'n/a') || ' of 7 classes, applied ' || COALESCE(k.APPLIED_AT::VARCHAR, 'n/a') || ' to a load of '
             || COALESCE(b.SID_LOADED_AT::VARCHAR, 'n/a') || ': run the quality phase, then this phase')
FROM k, p, SID_ANALYTICS.SEMANTIC.BUILD_INFO b;

-- Sales: every SID lead, opportunity, quote and competitor observation is in its fact
-- once, each lead has a source, segment and outcome, each opportunity a segment and an
-- account manager, each lost deal its winner, and every converted acquisition or
-- campaign lead its order.
WITH k AS (
    SELECT (SELECT COUNT(*) FROM SID_CORE.CUSTOMER.SALES_LEAD) AS SID_LEADS,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.SALES_OPPORTUNITY) AS SID_OPPS,
           (SELECT COUNT(*) FROM SID_CORE.CUSTOMER.SALES_QUOTE) AS SID_QUOTES,
           (SELECT COUNT(*) FROM SID_CORE.MARKET_SALES.COMPETITOR_INTELLIGENCE) AS SID_CI,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_LEAD) AS LEADS,
           (SELECT COUNT(DISTINCT LEAD_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_LEAD) AS LEADS_DISTINCT,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_OPPORTUNITY) AS OPPS,
           (SELECT COUNT(DISTINCT OPPORTUNITY_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_OPPORTUNITY) AS OPPS_DISTINCT,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_QUOTE) AS QUOTES,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_COMPETITOR_PRICE) AS CI,
           (SELECT COUNT_IF(SOURCE IS NULL OR SEGMENT_CODE IS NULL OR OUTCOME IS NULL
                            OR (OUTCOME = 'Convertida' AND SOURCE_GROUP <> 'Pedido empresarial' AND ORDER_ID IS NULL))
            FROM SID_ANALYTICS.SEMANTIC.FCT_LEAD) AS BAD_LEADS,
           (SELECT COUNT_IF(SEGMENT_CODE IS NULL OR ACCOUNT_MANAGER_ID IS NULL OR (STATUS = 'Perdida' AND COMPETITOR IS NULL) OR QUOTES = 0)
            FROM SID_ANALYTICS.SEMANTIC.FCT_OPPORTUNITY) AS BAD_OPPS,
           (SELECT COUNT_IF(PRICE_EUR IS NULL OR OFFER_TYPE IS NULL) FROM SID_ANALYTICS.SEMANTIC.FCT_COMPETITOR_PRICE) AS BAD_CI
)
SELECT IFF(COALESCE(k.LEADS = k.SID_LEADS AND k.LEADS_DISTINCT = k.LEADS AND k.OPPS = k.SID_OPPS AND k.OPPS_DISTINCT = k.OPPS
                    AND k.QUOTES = k.SID_QUOTES AND k.CI = k.SID_CI AND k.BAD_LEADS = 0 AND k.BAD_OPPS = 0 AND k.BAD_CI = 0
                    AND k.LEADS > 0 AND k.OPPS > 0 AND k.QUOTES > 0 AND k.CI > 0, FALSE),
           'OK (sales): ' || k.LEADS || ' leads, ' || k.OPPS || ' opportunities, ' || k.QUOTES || ' quotes, ' || k.CI || ' competitor prices as in SID',
           'CHECK FAILED (sales): leads ' || COALESCE(k.LEADS::VARCHAR, 'n/a') || ' (' || COALESCE(k.LEADS_DISTINCT::VARCHAR, 'n/a') || ' distinct) vs SID '
             || COALESCE(k.SID_LEADS::VARCHAR, 'n/a') || ', opportunities ' || COALESCE(k.OPPS::VARCHAR, 'n/a') || ' vs ' || COALESCE(k.SID_OPPS::VARCHAR, 'n/a')
             || ', quotes ' || COALESCE(k.QUOTES::VARCHAR, 'n/a') || ' vs ' || COALESCE(k.SID_QUOTES::VARCHAR, 'n/a')
             || ', competitor prices ' || COALESCE(k.CI::VARCHAR, 'n/a') || ' vs ' || COALESCE(k.SID_CI::VARCHAR, 'n/a')
             || '; leads without source, segment, outcome or order ' || COALESCE(k.BAD_LEADS::VARCHAR, 'n/a')
             || '; opportunities without segment, account manager, winner or quote ' || COALESCE(k.BAD_OPPS::VARCHAR, 'n/a')
             || '; competitor prices without price or type ' || COALESCE(k.BAD_CI::VARCHAR, 'n/a'))
FROM k;

-- Digital: every SID account, session, chat and monthly invoice is in its fact once; every
-- account has its customer and sign-in name, every session its channel, device, sign-in
-- method and activity, every failed sign-in the session after it, and every chat its own
-- session, reason and outcome, with no handover outside 09:00-21:00; the electronic
-- invoices are SID's invoice deliveries; the month fact has FCT_CUSTOMER_MONTH's keys.
WITH k AS (
    SELECT (SELECT COUNT(*) FROM SID_CORE.ENGAGED_PARTY.PARTY_DIGITALD_ENTITY) AS SID_ACCOUNTS,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.COMMUNICATION_INTERACTION WHERE ID LIKE 'SES-%') AS SID_SESSIONS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.COMMON.AUDIT_RECORD_SECURITY_EVENT WHERE NAME IN ('Autenticação falhada', 'Conta bloqueada')) AS SID_FAILED,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.COMMUNICATION_INTERACTION_ITEM WHERE TYPE = 'Resultado do chat') AS SID_CHATS,
           (SELECT COUNT(*) FROM SID_CORE.ENGAGED_PARTY.ON_CYCLE_PARTY_BILL) AS SID_BILLS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.COMMON.NOTIFICATION n
            JOIN SID_ANALYTICS.COMMON.BUSINESS_INTERACTION_TYPE t ON t.BUSINESS_INTERACTION_TYPE_ID = n.BUSINESS_INTERACTION_TYPE_ID
            WHERE t.NAME = 'Envio de fatura') AS SID_SENT,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH) AS CUSTOMER_MONTHS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_DIGITAL_ACCOUNT) AS ACCOUNTS,
           (SELECT COUNT(DISTINCT ACCOUNT_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_DIGITAL_ACCOUNT) AS ACCOUNTS_DISTINCT,
           (SELECT COUNT_IF(CUSTOMER_ID IS NULL OR SIGN_IN_NAME IS NULL) FROM SID_ANALYTICS.SEMANTIC.FCT_DIGITAL_ACCOUNT) AS BAD_ACCOUNTS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_SESSION) AS SESSIONS,
           (SELECT COUNT(DISTINCT SESSION_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_SESSION) AS SESSIONS_DISTINCT,
           (SELECT COUNT_IF(CHANNEL IS NULL OR DEVICE IS NULL OR SIGN_IN_METHOD IS NULL OR ACTIVITY IS NULL)
            FROM SID_ANALYTICS.SEMANTIC.FCT_SESSION) AS BAD_SESSIONS,
           (SELECT SUM(FAILED_SIGN_INS) FROM SID_ANALYTICS.SEMANTIC.FCT_SESSION) AS FAILED,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CHAT) AS CHATS,
           (SELECT COUNT(DISTINCT CHAT_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_CHAT) AS CHATS_DISTINCT,
           (SELECT COUNT(DISTINCT SESSION_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_CHAT) AS CHAT_SESSIONS,
           (SELECT COUNT_IF(SESSION_ID IS NULL OR REASON IS NULL OR OUTCOME IS NULL OR (IS_HANDED_OVER AND NOT IN_ASSISTANT_HOURS))
            FROM SID_ANALYTICS.SEMANTIC.FCT_CHAT) AS BAD_CHATS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_DELIVERY) AS BILLS,
           (SELECT COUNT_IF(IS_ELECTRONIC) FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_DELIVERY) AS SENT,
           (SELECT COUNT_IF(CUSTOMER_ID IS NULL OR MEDIUM IS NULL) FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_DELIVERY) AS BAD_BILLS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_DIGITAL_CUSTOMER_MONTH) AS DIGITAL_MONTHS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_DIGITAL_CUSTOMER_MONTH d
            JOIN SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH c ON c.CUSTOMER_ID = d.CUSTOMER_ID AND c.MONTH_START = d.MONTH_START
             AND c.IS_ACTIVE_AT_END = d.IS_ACTIVE_AT_END) AS DIGITAL_MONTHS_MATCHED
)
SELECT IFF(COALESCE(k.ACCOUNTS = k.SID_ACCOUNTS AND k.ACCOUNTS_DISTINCT = k.ACCOUNTS AND k.BAD_ACCOUNTS = 0
                    AND k.SESSIONS = k.SID_SESSIONS AND k.SESSIONS_DISTINCT = k.SESSIONS AND k.BAD_SESSIONS = 0 AND k.FAILED = k.SID_FAILED
                    AND k.CHATS = k.SID_CHATS AND k.CHATS_DISTINCT = k.CHATS AND k.CHAT_SESSIONS = k.CHATS AND k.BAD_CHATS = 0
                    AND k.BILLS = k.SID_BILLS AND k.SENT = k.SID_SENT AND k.BAD_BILLS = 0
                    AND k.DIGITAL_MONTHS = k.CUSTOMER_MONTHS AND k.DIGITAL_MONTHS_MATCHED = k.CUSTOMER_MONTHS
                    AND k.ACCOUNTS > 0 AND k.SESSIONS > 0 AND k.FAILED > 0 AND k.CHATS > 0 AND k.SENT > 0, FALSE),
           'OK (digital): ' || k.ACCOUNTS || ' accounts, ' || k.SESSIONS || ' sessions with ' || k.FAILED || ' failed sign-ins, ' || k.CHATS
             || ' chats, ' || k.SENT || ' of ' || k.BILLS || ' invoices sent electronically, as in SID',
           'CHECK FAILED (digital): accounts ' || COALESCE(k.ACCOUNTS::VARCHAR, 'n/a') || ' (' || COALESCE(k.ACCOUNTS_DISTINCT::VARCHAR, 'n/a')
             || ' distinct) vs SID ' || COALESCE(k.SID_ACCOUNTS::VARCHAR, 'n/a') || ', without customer or sign-in name ' || COALESCE(k.BAD_ACCOUNTS::VARCHAR, 'n/a')
             || '; sessions ' || COALESCE(k.SESSIONS::VARCHAR, 'n/a') || ' (' || COALESCE(k.SESSIONS_DISTINCT::VARCHAR, 'n/a') || ' distinct) vs SID '
             || COALESCE(k.SID_SESSIONS::VARCHAR, 'n/a') || ', incomplete ' || COALESCE(k.BAD_SESSIONS::VARCHAR, 'n/a')
             || ', failed sign-ins attached ' || COALESCE(k.FAILED::VARCHAR, 'n/a') || ' of ' || COALESCE(k.SID_FAILED::VARCHAR, 'n/a')
             || '; chats ' || COALESCE(k.CHATS::VARCHAR, 'n/a') || ' (' || COALESCE(k.CHATS_DISTINCT::VARCHAR, 'n/a') || ' distinct, '
             || COALESCE(k.CHAT_SESSIONS::VARCHAR, 'n/a') || ' sessions) vs SID ' || COALESCE(k.SID_CHATS::VARCHAR, 'n/a')
             || ', without session, reason or outcome or handed over off hours ' || COALESCE(k.BAD_CHATS::VARCHAR, 'n/a')
             || '; invoices ' || COALESCE(k.BILLS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_BILLS::VARCHAR, 'n/a') || ', electronic '
             || COALESCE(k.SENT::VARCHAR, 'n/a') || ' vs SID deliveries ' || COALESCE(k.SID_SENT::VARCHAR, 'n/a') || ', without customer or medium '
             || COALESCE(k.BAD_BILLS::VARCHAR, 'n/a') || '; customer months ' || COALESCE(k.DIGITAL_MONTHS::VARCHAR, 'n/a') || ' ('
             || COALESCE(k.DIGITAL_MONTHS_MATCHED::VARCHAR, 'n/a') || ' matching) vs ' || COALESCE(k.CUSTOMER_MONTHS::VARCHAR, 'n/a'))
FROM k;

-- Network: every SID cell, alarm, network work order, service problem, cut cable, fibre
-- cable and licence item is in its fact once, and every cell-day's, cell-hour's, OLT-day's
-- and backhaul link-day's KPIs (each link-day with the capacity it had); every site,
-- problem, work order and cable has a district of DIM_DISTRICT, reached through SID links
-- (a plant work order's from its text); every access address has the date it started,
-- and the snapshot of the latest month holds exactly the addresses SID has in use and the
-- mobile data profiles open; every monthly mobile usage record is counted; every upgrade
-- order's capacity alert is found; the notices are SID's planned-work notices; the
-- microwave fees add up to the licence's.
WITH k AS (
    SELECT (SELECT COUNT(*) FROM SID_ANALYTICS.RESOURCE.EQUIPMENT e
            JOIN SID_ANALYTICS.RESOURCE.PHYSICAL_RESOURCE_SPEC sp ON sp.PHYSICAL_RESOURCE_SPEC_ID = e.PHYSICAL_RESOURCE_SPEC_ID
            WHERE sp.ID IN ('RS-CELL_4G', 'RS-CELL_5G')) AS SID_CELLS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.DIM_CELL) AS CELLS,
           (SELECT COUNT(DISTINCT CELL_ID) FROM SID_ANALYTICS.SEMANTIC.DIM_CELL) AS CELLS_DISTINCT,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.PLACE_PHYSICAL_RESOURCE_ASSOC pa JOIN SID_CORE.RESOURCE.RACK r ON r.RACK_ID = pa.PHYSICAL_RESOURCE_ID
            WHERE pa.PLACE_ROLE = 'Instalado no site') AS SID_SITES,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.DIM_SITE) AS SITES,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.DIM_DISTRICT) AS DISTRICTS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.DIM_SITE s LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_DISTRICT d ON d.DISTRICT = s.DISTRICT
            WHERE d.DISTRICT IS NULL) AS SITES_NO_DISTRICT,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.METRIC_MEASURE m
            JOIN SID_ANALYTICS.COMMON.METRIC_DEF_MEASURE d ON d.METRIC_DEF_MEASURE_ID = m.METRIC_DEF_MEASURE_ID AND d.CAPTURE_PERIOD = 'P1D'
            JOIN SID_ANALYTICS.COMMON.METRIC_DEFINITION kd ON kd.METRIC_DEFINITION_ID = d.METRIC_DEFINITION_ID AND kd.ID = 'KPI-RAN-PRB') AS SID_CELL_DAYS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY) AS CELL_DAYS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY d LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CELL c ON c.CELL_ID = d.CELL_ID
            WHERE c.CELL_ID IS NULL OR d.PRB_PCT IS NULL OR d.AVAILABILITY_PCT IS NULL) AS BAD_CELL_DAYS,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.METRIC_MEASURE m
            JOIN SID_ANALYTICS.COMMON.METRIC_DEF_MEASURE d ON d.METRIC_DEF_MEASURE_ID = m.METRIC_DEF_MEASURE_ID AND d.CAPTURE_PERIOD = 'PT1H'
            JOIN SID_ANALYTICS.COMMON.METRIC_DEFINITION kd ON kd.METRIC_DEFINITION_ID = d.METRIC_DEFINITION_ID AND kd.ID = 'KPI-RAN-DISP') AS SID_CELL_HOURS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CELL_HOUR) AS CELL_HOURS,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.METRIC_MEASURE m
            JOIN SID_ANALYTICS.COMMON.METRIC_DEF_MEASURE d ON d.METRIC_DEF_MEASURE_ID = m.METRIC_DEF_MEASURE_ID AND d.CAPTURE_PERIOD = 'P1D'
            JOIN SID_ANALYTICS.COMMON.METRIC_DEFINITION kd ON kd.METRIC_DEFINITION_ID = d.METRIC_DEFINITION_ID AND kd.ID = 'KPI-OLT-DISP') AS SID_OLT_DAYS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_OLT_DAY d JOIN SID_ANALYTICS.SEMANTIC.DIM_OLT o ON o.OLT_ID = d.OLT_ID) AS OLT_DAYS,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.METRIC_MEASURE m
            JOIN SID_ANALYTICS.COMMON.METRIC_DEF_MEASURE d ON d.METRIC_DEF_MEASURE_ID = m.METRIC_DEF_MEASURE_ID AND d.CAPTURE_PERIOD = 'P1D'
            JOIN SID_ANALYTICS.COMMON.METRIC_DEFINITION kd ON kd.METRIC_DEFINITION_ID = d.METRIC_DEFINITION_ID AND kd.ID = 'KPI-BH-OCUP') AS SID_BH_DAYS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_DAY) AS BH_DAYS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_DAY WHERE CAPACITY_MBPS IS NULL OR UTILISATION_PCT IS NULL OR THROUGHPUT_MBPS IS NULL) AS BAD_BH_DAYS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SERVICE.SERVICE_CHARACTERISTIC_VALUE v
            JOIN SID_CORE.COMMON.CHARACTERISTIC_SPECIFICATION cs ON cs.CHARACTERISTIC_SPECIFICATION_ID = v.SERVICE_SPEC_CHARACTERISTIC_ID AND cs.NAME = 'Tipo de PDN'
            WHERE v.VALID_FOR_END_DATE_TIME IS NULL) AS SID_PROFILES_OPEN,
           (SELECT SUM(MOBILE_LINES) FROM SID_ANALYTICS.SEMANTIC.FCT_MOBILE_IP_MONTH
            WHERE MONTH_START = (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)) AS MOBILE_LATEST,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SERVICE.SERVICE_USAGE su
            JOIN SID_ANALYTICS.COMMON.USAGE_SPECIFICATION us ON us.USAGE_SPECIFICATION_ID = su.USAGE_SPECIFICATION_ID AND us.ID = 'US-1'
            JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH m ON m.MONTH_START = su.USAGE_DATE::DATE) AS SID_USAGE_MONTHS,
           (SELECT SUM(LINES_WITH_USAGE) FROM SID_ANALYTICS.SEMANTIC.FCT_MOBILE_USAGE_MONTH) AS USAGE_MONTHS,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.BUSINESS_INTERACTION_REFERENCES r
            JOIN SID_ANALYTICS.COMMON.CONSEQUENCE_METRIC_NOTIFICATION n ON n.CONSEQUENCE_METRIC_NOTIFICATION_ID = r.RELATED_BUSINESS_INTERACTION_ID
             AND n.ID LIKE 'ALC-%') AS SID_ALERTED_WORKS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_NETWORK_WORK_ORDER WHERE ALERT_NUMBER IS NOT NULL AND ALERT_HOT_DAYS IS NOT NULL
             AND DAYS_ALERT_TO_WORK > 0) AS ALERTED_WORKS,
           (SELECT COUNT_IF(ALERT_NUMBER IS NULL) FROM SID_ANALYTICS.SEMANTIC.FCT_NETWORK_WORK_ORDER WHERE WORK_KIND = 'Ampliação do backhaul') AS BH_WORKS_NO_ALERT,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.RESOURCE_ALARM) AS SID_ALARMS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_NETWORK_ALARM) AS ALARMS,
           (SELECT COUNT(DISTINCT ALARM_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_NETWORK_ALARM) AS ALARMS_DISTINCT,
           (SELECT COUNT(*) FROM SID_ANALYTICS.COMMON.WORK_ORDER WHERE ID LIKE 'OTR-%') AS SID_WORKS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_NETWORK_WORK_ORDER) AS WORKS,
           (SELECT COUNT(DISTINCT WORK_ORDER_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_NETWORK_WORK_ORDER) AS WORKS_DISTINCT,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_NETWORK_WORK_ORDER w LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_DISTRICT d ON d.DISTRICT = w.DISTRICT
            WHERE d.DISTRICT IS NULL OR w.CREW IS NULL OR (w.WORK_DOMAIN = 'Rede rádio' AND w.SITE_ID IS NULL)) AS BAD_WORKS,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.BUSINESS_INTERACTION n
            JOIN SID_CORE.COMMON.BUSINESS_INTERACTION_TYPE t ON t.BUSINESS_INTERACTION_TYPE_ID = n.BUSINESS_INTERACTION_TYPE_ID
            WHERE t.NAME = 'Aviso de trabalhos programados') AS SID_NOTICES,
           (SELECT SUM(CUSTOMERS_NOTIFIED) FROM SID_ANALYTICS.SEMANTIC.FCT_NETWORK_WORK_ORDER) AS NOTICES,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SERVICE.SERVICE_PROBLEM WHERE CATEGORY <> 'Incidente maior') AS SID_PROBLEMS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_NETWORK_PROBLEM) AS PROBLEMS,
           (SELECT COUNT(DISTINCT PROBLEM_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_NETWORK_PROBLEM) AS PROBLEMS_DISTINCT,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_NETWORK_PROBLEM p LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_DISTRICT d ON d.DISTRICT = p.DISTRICT
            WHERE d.DISTRICT IS NULL OR (p.PROBLEM_KIND = 'Indisponibilidade de site' AND p.SITE_ID IS NULL)
               OR (p.NETWORK = 'Fibra' AND COALESCE(p.CABLES_CUT, 0) = 0)) AS BAD_PROBLEMS,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.PROBLEM_HAS_ROOT_CAUSE_RESOURCES) AS SID_CUTS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CABLE_CUT) AS CUTS,
           (SELECT COUNT(DISTINCT CABLE_ID, PROBLEM_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_CABLE_CUT) AS CUTS_DISTINCT,
           (SELECT COUNT(*) FROM SID_ANALYTICS.RESOURCE.CABLE cb
            JOIN SID_ANALYTICS.RESOURCE.PHYSICAL_RESOURCE_SPEC sp ON sp.PHYSICAL_RESOURCE_SPEC_ID = cb.PHYSICAL_RESOURCE_SPEC_ID
            WHERE sp.ID IN ('RS-CABO-ALIM', 'RS-CABO-DIST')) AS SID_CABLES,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_FIBRE_CABLE) AS CABLES,
           (SELECT COUNT(DISTINCT CABLE_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_FIBRE_CABLE) AS CABLES_DISTINCT,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_FIBRE_CABLE c LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_DISTRICT d ON d.DISTRICT = c.DISTRICT
            WHERE d.DISTRICT IS NULL OR c.BUILT_DATE IS NULL OR c.FIBRES IS NULL) AS BAD_CABLES,
           -- Line addresses: the BNGs' CGNAT pool (IPV4-NAT-, shared by port blocks, V5) belongs to no line.
           (SELECT COUNT(*) FROM SID_CORE.RESOURCE.LOGICAL_RESOURCE lr
            JOIN SID_ANALYTICS.RESOURCE.LOGICAL_RESOURCE_SPEC ls ON ls.LOGICAL_RESOURCE_SPEC_ID = lr.LOGICAL_RESOURCE_SPEC_ID AND ls.ID IN ('RS-IPV4-ACESSO', 'RS-IPV6-PD')
            JOIN SID_ANALYTICS.COMMON.ROOT_ENTITY re ON re.ROOT_ENTITY_ID = lr.LOGICAL_RESOURCE_ID
            WHERE re.ID NOT LIKE 'IPV4-NAT-%'
              AND TRY_TO_DATE(REGEXP_SUBSTR(re.DESCRIPTION, '\\| de ([0-9]{4}-[0-9]{2}-[0-9]{2})', 1, 1, 'e', 1)) IS NULL) AS ADDRESSES_UNDATED,
           (SELECT COUNT_IF(ls.ID = 'RS-IPV4-ACESSO' AND lr.IS_OPERATIONAL AND re.ID NOT LIKE 'IPV4-NAT-%') FROM SID_CORE.RESOURCE.LOGICAL_RESOURCE lr
            JOIN SID_ANALYTICS.RESOURCE.LOGICAL_RESOURCE_SPEC ls ON ls.LOGICAL_RESOURCE_SPEC_ID = lr.LOGICAL_RESOURCE_SPEC_ID
            JOIN SID_ANALYTICS.COMMON.ROOT_ENTITY re ON re.ROOT_ENTITY_ID = lr.LOGICAL_RESOURCE_ID) AS SID_V4_IN_USE,
           (SELECT COUNT_IF(ls.ID = 'RS-IPV6-PD' AND lr.IS_OPERATIONAL) FROM SID_CORE.RESOURCE.LOGICAL_RESOURCE lr
            JOIN SID_ANALYTICS.RESOURCE.LOGICAL_RESOURCE_SPEC ls ON ls.LOGICAL_RESOURCE_SPEC_ID = lr.LOGICAL_RESOURCE_SPEC_ID) AS SID_V6_IN_USE,
           (SELECT SUM(LINES_WITH_IPV4) FROM SID_ANALYTICS.SEMANTIC.FCT_FIXED_IP_MONTH
            WHERE MONTH_START = (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)) AS V4_LATEST,
           (SELECT SUM(LINES_WITH_IPV6) FROM SID_ANALYTICS.SEMANTIC.FCT_FIXED_IP_MONTH
            WHERE MONTH_START = (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)) AS V6_LATEST,
           (SELECT COUNT(*) FROM SID_ANALYTICS.COMMON.AGREEMENT_ITEM ai
            JOIN SID_CORE.COMMON.BUSINESS_INTERACTION bi ON bi.BUSINESS_INTERACTION_ID = ai.AGREEMENT_ID
            WHERE bi.ID IN ('TDUF-SNOWTELCO', 'LRSF-SNOWTELCO')) AS SID_LICENCE_ITEMS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_LICENCE) AS LICENCE_ITEMS,
           (SELECT COUNT_IF(ANNUAL_FEE_EUR IS NULL OR VALID_FROM IS NULL OR BAND IS NULL OR MHZ IS NULL) FROM SID_ANALYTICS.SEMANTIC.FCT_LICENCE) AS BAD_LICENCES,
           (SELECT SUM(ANNUAL_FEE_EUR) FROM SID_ANALYTICS.SEMANTIC.FCT_LICENCE WHERE LICENCE_NUMBER = 'LRSF-SNOWTELCO') AS MW_FEES,
           (SELECT TRY_TO_NUMBER(REPLACE(REGEXP_SUBSTR(a.STATEMENT_OF_INTENT, 'taxas anuais de ([0-9.]+) EUR', 1, 1, 'e', 1), '.', ''))
            FROM SID_CORE.COMMON.AGREEMENT a JOIN SID_CORE.COMMON.BUSINESS_INTERACTION bi ON bi.BUSINESS_INTERACTION_ID = a.AGREEMENT_ID
            WHERE bi.ID = 'LRSF-SNOWTELCO') AS MW_FEES_STATED,
           (SELECT SUM(MHZ) FROM SID_ANALYTICS.SEMANTIC.FCT_LICENCE WHERE LICENCE_NUMBER = 'TDUF-SNOWTELCO') AS SPECTRUM_MHZ,
           (SELECT TRY_TO_NUMBER(REGEXP_SUBSTR(a.STATEMENT_OF_INTENT, '([0-9]+) MHz em [0-9]+ faixas', 1, 1, 'e', 1))
            FROM SID_CORE.COMMON.AGREEMENT a JOIN SID_CORE.COMMON.BUSINESS_INTERACTION bi ON bi.BUSINESS_INTERACTION_ID = a.AGREEMENT_ID
            WHERE bi.ID = 'TDUF-SNOWTELCO') AS SPECTRUM_MHZ_STATED
)
SELECT IFF(COALESCE(k.CELLS = k.SID_CELLS AND k.CELLS_DISTINCT = k.CELLS AND k.SITES = k.SID_SITES AND k.SITES_NO_DISTRICT = 0 AND k.DISTRICTS = 20
                    AND k.CELL_DAYS = k.SID_CELL_DAYS AND k.BAD_CELL_DAYS = 0 AND k.ALARMS = k.SID_ALARMS AND k.ALARMS_DISTINCT = k.ALARMS
                    AND k.CELL_HOURS = k.SID_CELL_HOURS AND k.OLT_DAYS = k.SID_OLT_DAYS AND k.BH_DAYS = k.SID_BH_DAYS AND k.BAD_BH_DAYS = 0
                    AND k.MOBILE_LATEST = k.SID_PROFILES_OPEN AND k.USAGE_MONTHS = k.SID_USAGE_MONTHS
                    AND k.ALERTED_WORKS = k.SID_ALERTED_WORKS AND k.BH_WORKS_NO_ALERT = 0
                    AND k.CELL_HOURS > 0 AND k.OLT_DAYS > 0 AND k.BH_DAYS > 0 AND k.MOBILE_LATEST > 0 AND k.USAGE_MONTHS > 0 AND k.ALERTED_WORKS > 0
                    AND k.WORKS = k.SID_WORKS AND k.WORKS_DISTINCT = k.WORKS AND k.BAD_WORKS = 0 AND k.NOTICES = k.SID_NOTICES
                    AND k.PROBLEMS = k.SID_PROBLEMS AND k.PROBLEMS_DISTINCT = k.PROBLEMS AND k.BAD_PROBLEMS = 0
                    AND k.CUTS = k.SID_CUTS AND k.CUTS_DISTINCT = k.CUTS AND k.CABLES = k.SID_CABLES AND k.CABLES_DISTINCT = k.CABLES AND k.BAD_CABLES = 0
                    AND k.ADDRESSES_UNDATED = 0 AND k.V4_LATEST = k.SID_V4_IN_USE AND k.V6_LATEST = k.SID_V6_IN_USE
                    AND k.LICENCE_ITEMS = k.SID_LICENCE_ITEMS AND k.BAD_LICENCES = 0 AND ABS(ROUND(k.MW_FEES) - k.MW_FEES_STATED) <= 1
                    AND k.SPECTRUM_MHZ = k.SPECTRUM_MHZ_STATED
                    AND k.CELLS > 0 AND k.CELL_DAYS > 0 AND k.ALARMS > 0 AND k.WORKS > 0 AND k.CUTS > 0 AND k.CABLES > 0 AND k.V4_LATEST > 0, FALSE),
           'OK (network): ' || k.SITES || ' sites in ' || k.DISTRICTS || ' districts, ' || k.CELLS || ' cells, ' || k.CELL_DAYS || ' cell-days, '
             || k.CELL_HOURS || ' cell-hours, ' || k.OLT_DAYS || ' OLT-days, ' || k.BH_DAYS || ' backhaul link-days, '
             || k.ALARMS || ' alarms, ' || k.WORKS || ' work orders with ' || k.NOTICES || ' notices and ' || k.ALERTED_WORKS || ' capacity alerts, '
             || k.PROBLEMS || ' problems, ' || k.CUTS || ' cables cut of ' || k.CABLES || ', ' || k.V4_LATEST || ' lines with IPv4 and ' || k.V6_LATEST
             || ' with IPv6 now, ' || k.MOBILE_LATEST || ' mobile lines with a data profile, ' || k.USAGE_MONTHS || ' mobile usage line-months, '
             || k.LICENCE_ITEMS || ' licence items, as in SID',
           'CHECK FAILED (network): cells ' || COALESCE(k.CELLS::VARCHAR, 'n/a') || ' (' || COALESCE(k.CELLS_DISTINCT::VARCHAR, 'n/a') || ' distinct) vs SID '
             || COALESCE(k.SID_CELLS::VARCHAR, 'n/a') || '; sites ' || COALESCE(k.SITES::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_SITES::VARCHAR, 'n/a')
             || ', without a district ' || COALESCE(k.SITES_NO_DISTRICT::VARCHAR, 'n/a') || ', districts ' || COALESCE(k.DISTRICTS::VARCHAR, 'n/a')
             || '; cell-days ' || COALESCE(k.CELL_DAYS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_CELL_DAYS::VARCHAR, 'n/a') || ', incomplete '
             || COALESCE(k.BAD_CELL_DAYS::VARCHAR, 'n/a') || '; alarms ' || COALESCE(k.ALARMS::VARCHAR, 'n/a') || ' (' || COALESCE(k.ALARMS_DISTINCT::VARCHAR, 'n/a')
             || ' distinct) vs SID ' || COALESCE(k.SID_ALARMS::VARCHAR, 'n/a') || '; work orders ' || COALESCE(k.WORKS::VARCHAR, 'n/a') || ' ('
             || COALESCE(k.WORKS_DISTINCT::VARCHAR, 'n/a') || ' distinct) vs SID ' || COALESCE(k.SID_WORKS::VARCHAR, 'n/a') || ', incomplete '
             || COALESCE(k.BAD_WORKS::VARCHAR, 'n/a') || ', notices ' || COALESCE(k.NOTICES::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_NOTICES::VARCHAR, 'n/a')
             || '; problems ' || COALESCE(k.PROBLEMS::VARCHAR, 'n/a') || ' (' || COALESCE(k.PROBLEMS_DISTINCT::VARCHAR, 'n/a') || ' distinct) vs SID '
             || COALESCE(k.SID_PROBLEMS::VARCHAR, 'n/a') || ', incomplete ' || COALESCE(k.BAD_PROBLEMS::VARCHAR, 'n/a') || '; cables cut '
             || COALESCE(k.CUTS::VARCHAR, 'n/a') || ' (' || COALESCE(k.CUTS_DISTINCT::VARCHAR, 'n/a') || ' distinct) vs SID ' || COALESCE(k.SID_CUTS::VARCHAR, 'n/a')
             || '; cables ' || COALESCE(k.CABLES::VARCHAR, 'n/a') || ' (' || COALESCE(k.CABLES_DISTINCT::VARCHAR, 'n/a') || ' distinct) vs SID '
             || COALESCE(k.SID_CABLES::VARCHAR, 'n/a') || ', incomplete ' || COALESCE(k.BAD_CABLES::VARCHAR, 'n/a') || '; addresses without a start '
             || COALESCE(k.ADDRESSES_UNDATED::VARCHAR, 'n/a') || ', IPv4 now ' || COALESCE(k.V4_LATEST::VARCHAR, 'n/a') || ' vs SID in use '
             || COALESCE(k.SID_V4_IN_USE::VARCHAR, 'n/a') || ', IPv6 now ' || COALESCE(k.V6_LATEST::VARCHAR, 'n/a') || ' vs ' || COALESCE(k.SID_V6_IN_USE::VARCHAR, 'n/a')
             || '; cell-hours ' || COALESCE(k.CELL_HOURS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_CELL_HOURS::VARCHAR, 'n/a')
             || '; OLT-days ' || COALESCE(k.OLT_DAYS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_OLT_DAYS::VARCHAR, 'n/a')
             || '; backhaul link-days ' || COALESCE(k.BH_DAYS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_BH_DAYS::VARCHAR, 'n/a') || ', incomplete '
             || COALESCE(k.BAD_BH_DAYS::VARCHAR, 'n/a') || '; mobile lines now ' || COALESCE(k.MOBILE_LATEST::VARCHAR, 'n/a') || ' vs SID open profiles '
             || COALESCE(k.SID_PROFILES_OPEN::VARCHAR, 'n/a') || '; mobile usage line-months ' || COALESCE(k.USAGE_MONTHS::VARCHAR, 'n/a') || ' vs SID '
             || COALESCE(k.SID_USAGE_MONTHS::VARCHAR, 'n/a') || '; work orders with their alert ' || COALESCE(k.ALERTED_WORKS::VARCHAR, 'n/a') || ' vs SID '
             || COALESCE(k.SID_ALERTED_WORKS::VARCHAR, 'n/a') || ', backhaul upgrades without one ' || COALESCE(k.BH_WORKS_NO_ALERT::VARCHAR, 'n/a')
             || '; licence items ' || COALESCE(k.LICENCE_ITEMS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_LICENCE_ITEMS::VARCHAR, 'n/a') || ', incomplete '
             || COALESCE(k.BAD_LICENCES::VARCHAR, 'n/a') || ', microwave fees ' || COALESCE(ROUND(k.MW_FEES)::VARCHAR, 'n/a') || ' vs stated '
             || COALESCE(k.MW_FEES_STATED::VARCHAR, 'n/a') || ', spectrum MHz ' || COALESCE(k.SPECTRUM_MHZ::VARCHAR, 'n/a') || ' vs stated '
             || COALESCE(k.SPECTRUM_MHZ_STATED::VARCHAR, 'n/a'))
FROM k;

-- Contact centre: every SID contact, call attempt, callback, agent, roster entry, agent
-- month, pay slip, outsourcer invoice, telemarketing call, roaming alert and rule statement is
-- in its fact once; the queue half-hours add up to SID's daily queue KPIs, their service
-- level, abandonment and mean wait are SID's half-hourly KPIs at their rounding, and their
-- agents on shift are the rostered agents off their meal break; the agents' monthly
-- performance matches their rosters; pay slips add up; the outsourcer invoices the hours its
-- staff were rostered; every callback has its request; working days fall on weekdays.
WITH kpi AS (
    SELECT m.ROOT_ENTITY_ID AS QUEUE_ID, k.ID AS KPI, dm.CAPTURE_PERIOD AS P,
           TRY_TO_TIMESTAMP_NTZ(g.MEASURE_DATE_TIME, 'YYYY-MM-DD"T"HH24:MI:SS') AS T, m.VALUE::FLOAT AS V
    FROM SID_CORE.COMMON.METRIC_MEASURE m
    JOIN SID_CORE.COMMON.METRIC_MEASURE_GROUP g ON g.METRIC_MEASURE_GROUP_ID = m.METRIC_MEASURE_GROUP_ID AND g.NAME LIKE 'KPI % das filas de atendimento - %'
    JOIN SID_ANALYTICS.COMMON.METRIC_DEF_MEASURE dm ON dm.METRIC_DEF_MEASURE_ID = m.METRIC_DEF_MEASURE_ID
    JOIN SID_ANALYTICS.COMMON.METRIC_DEFINITION k ON k.METRIC_DEFINITION_ID = dm.METRIC_DEFINITION_ID AND k.ID LIKE 'KPI-CC-%'
), qd AS (
    SELECT QUEUE_ID, INTERVAL_DAY AS D, SUM(CALLS_OFFERED) AS OFFERED, SUM(CALLS_ANSWERED) AS ANSWERED
    FROM SID_ANALYTICS.SEMANTIC.FCT_QUEUE_INTERVAL GROUP BY 1, 2
), daily AS (
    SELECT COUNT(*) AS N,
           COUNT_IF((o.V IS DISTINCT FROM q.OFFERED::FLOAT AND NOT (o.V IS NULL AND q.OFFERED = 0))
                    OR (a.V IS DISTINCT FROM q.ANSWERED::FLOAT AND NOT (a.V IS NULL AND q.ANSWERED = 0))) AS BAD
    FROM qd q
    LEFT JOIN kpi o ON o.QUEUE_ID = q.QUEUE_ID AND o.T = q.D::TIMESTAMP_NTZ AND o.P = 'P1D' AND o.KPI = 'KPI-CC-OFERECIDAS'
    LEFT JOIN kpi a ON a.QUEUE_ID = q.QUEUE_ID AND a.T = q.D::TIMESTAMP_NTZ AND a.P = 'P1D' AND a.KPI = 'KPI-CC-ATENDIDAS'
), half AS (
    SELECT COUNT(*) AS N,
           COUNT_IF((q.CALLS_ANSWERED + q.CALLS_ABANDONED > 0
                     AND ROUND(100 * q.ANSWERED_WITHIN_60S / (q.CALLS_ANSWERED + q.CALLS_ABANDONED), 1)::FLOAT IS DISTINCT FROM s.V)
                    OR (q.CALLS_OFFERED > 0 AND ROUND(100 * q.CALLS_ABANDONED / q.CALLS_OFFERED, 1)::FLOAT IS DISTINCT FROM ab.V)
                    OR (q.CALLS_ANSWERED > 0 AND ROUND(q.WAIT_SECONDS / q.CALLS_ANSWERED, 1)::FLOAT IS DISTINCT FROM w.V)) AS BAD
    FROM SID_ANALYTICS.SEMANTIC.FCT_QUEUE_INTERVAL q
    LEFT JOIN kpi s ON s.QUEUE_ID = q.QUEUE_ID AND s.T = q.INTERVAL_START AND s.P = 'PT30M' AND s.KPI = 'KPI-CC-NS60'
    LEFT JOIN kpi ab ON ab.QUEUE_ID = q.QUEUE_ID AND ab.T = q.INTERVAL_START AND ab.P = 'PT30M' AND ab.KPI = 'KPI-CC-ABANDONO'
    LEFT JOIN kpi w ON w.QUEUE_ID = q.QUEUE_ID AND w.T = q.INTERVAL_START AND w.P = 'PT30M' AND w.KPI = 'KPI-CC-TME'
), on_shift AS (
    SELECT q.QUEUE_ID, q.INTERVAL_START, ANY_VALUE(q.AGENTS_ON_SHIFT) AS AGENTS, COUNT(r.ENTRY_ID) AS ROSTERED
    FROM SID_ANALYTICS.SEMANTIC.FCT_QUEUE_INTERVAL q
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_CARE_ROSTER r ON r.QUEUE_ID = q.QUEUE_ID AND r.ENTRY_KIND = 'Turno'
     AND r.START_TS <= q.INTERVAL_START AND r.END_TS > q.INTERVAL_START
     AND NOT (q.INTERVAL_START >= COALESCE(r.BREAK_FROM, '9999-12-31') AND q.INTERVAL_START < COALESCE(r.BREAK_TO, '9999-12-31'))
     AND r.AGENT_ID IN (SELECT AGENT_ID FROM SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT WHERE ROLE = 'Assistente')
    GROUP BY 1, 2
), rm AS (
    SELECT AGENT_ID, DATE_TRUNC(month, ROSTER_DAY)::DATE AS M, COUNT_IF(ENTRY_KIND = 'Turno') AS SHIFTS,
           SUM(IFF(ENTRY_KIND = 'Turno', WORKED_MINUTES, 0)) / 60 AS HOURS, COUNT_IF(ENTRY_KIND = 'Ausência') AS ABSENCES, COUNT_IF(IS_OVERTIME) AS OVERTIME
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_ROSTER GROUP BY 1, 2
), bpo AS (
    SELECT DATE_TRUNC(month, ROSTER_DAY)::DATE AS M, SUM(WORKED_MINUTES) / 60 AS H
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_ROSTER WHERE EMPLOYER = 'Atalaia Contact' AND ENTRY_KIND IN ('Turno', 'Formação') GROUP BY 1
), k AS (
    SELECT (SELECT COUNT(*) FROM SID_ANALYTICS.COMMON.COMMUNICATION_INTERACTION WHERE ID LIKE 'INT-%') AS SID_CONTACTS,
           (SELECT COUNT(DISTINCT p.COMMUNICATION_INTERACTION_ID) FROM SID_CORE.COMMON.PARTY_ROLE_INVOLVED_IN_COMMUNICATION_INTERACTION p
            JOIN SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT a ON a.AGENT_ID = p.PARTY_ROLE_ID
            JOIN SID_ANALYTICS.COMMON.COMMUNICATION_INTERACTION ci ON ci.COMMUNICATION_INTERACTION_ID = p.COMMUNICATION_INTERACTION_ID AND ci.ID LIKE 'INT-%') AS SID_HANDLED,
           (SELECT COUNT(*) FROM SID_ANALYTICS.COMMON.COMMUNICATION_INTERACTION_ITEM
            WHERE TYPE LIKE 'Tentativa de chamada _' OR TYPE = 'Pedido de chamada de retorno') AS SID_ATTEMPTS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.COMMON.COMMUNICATION_INTERACTION WHERE ID LIKE 'RET-%') AS SID_CALLBACKS,
           (SELECT COUNT(*) FROM SID_CORE.CUSTOMER.CUSTOMER_SERVICE_REPRESENTATIVE) AS SID_AGENTS,
           -- The agents' entries (shifts, training, holidays, absences): since V5 each roster also holds its
           -- queue's opening hours (ESCALA-, one per weekday), which no agent takes part in.
           (SELECT COUNT(*) FROM SID_CORE.COMMON.CALENDAR_ENTRY ce JOIN SID_ANALYTICS.COMMON.WORK_SCHEDULE ws ON ws.WORK_SCHEDULE_ID = ce.CALENDAR_ID
            WHERE ws.ID LIKE 'ESCALA-%' AND ce.ID NOT LIKE 'ESCALA-%') AS SID_ROSTER,
           (SELECT COUNT(*) FROM SID_ANALYTICS.COMMON.PERFORMANCE p JOIN SID_CORE.CUSTOMER.CUSTOMER_SERVICE_REPRESENTATIVE r
              ON r.CUSTOMER_SERVICE_REPRESENTATIVE_ID = p.PARTY_ROLE_ID) AS SID_AGENT_MONTHS,
           (SELECT COUNT(*) FROM SID_CORE.ENGAGED_PARTY.EMPLOYEE_PAY) AS SID_SLIPS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.COMMON.PARTY_SETTLEMENT ps
            JOIN SID_ANALYTICS.COMMON.PARTY_SETTLEMENT_SPECIFICATION sp ON sp.PARTY_SETTLEMENT_SPECIFICATION_ID = ps.PARTY_SETTLEMENT_SPECIFICATION_ID
            WHERE sp.NAME = 'Fatura mensal de prestação de serviços de contact center') AS SID_INVOICES,
           (SELECT COUNT(*) FROM SID_ANALYTICS.COMMON.COMMUNICATION_INTERACTION ci
            JOIN SID_CORE.COMMON.COMMUNICATION_INTERACTION_MEANS m ON m.INTERACTION_ID = ci.COMMUNICATION_INTERACTION_ID AND m.NAME = 'Telemarketing'
            WHERE ci.ID LIKE 'CMPC-%') AS SID_TELEMARKETING,
           (SELECT COUNT(*) FROM SID_ANALYTICS.COMMON.NOTIFICATION n
            JOIN SID_ANALYTICS.COMMON.BUSINESS_INTERACTION_TYPE t ON t.BUSINESS_INTERACTION_TYPE_ID = n.BUSINESS_INTERACTION_TYPE_ID
            WHERE t.NAME = 'Alerta de roaming') AS SID_ALERTS,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.POLICY_STATEMENT) AS SID_STATEMENTS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT) AS CONTACTS,
           (SELECT COUNT(DISTINCT CONTACT_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT) AS CONTACTS_DISTINCT,
           (SELECT COUNT_IF(CUSTOMER_ID IS NULL OR OUTCOME IS NULL OR (IS_HANDLED_BY_AGENT AND QUEUE_ID IS NULL)
                            OR (CHANNEL = 'Linha de apoio' AND OUTCOME <> 'Atendimento automático (IVR)' AND (QUEUE_ID IS NULL OR CALL_ATTEMPTS IS NULL)))
            FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT) AS BAD_CONTACTS,
           (SELECT COUNT_IF(IS_HANDLED_BY_AGENT) FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT) AS HANDLED,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CALLBACK) AS CALLBACKS,
           (SELECT COUNT_IF(CALLBACK_TS IS NOT NULL) FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT) AS CONTACT_CALLBACKS,
           (SELECT COUNT_IF(START_TS < REQUESTED_TS OR CUSTOMER_ID IS NULL) + (SELECT COUNT(*) - COUNT(DISTINCT CALLBACK_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_CALLBACK)
            FROM SID_ANALYTICS.SEMANTIC.FCT_CALLBACK) AS BAD_CALLBACKS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CALL_ATTEMPT) AS ATTEMPTS,
           (SELECT COUNT_IF(IS_OFFERED) FROM SID_ANALYTICS.SEMANTIC.FCT_CALL_ATTEMPT) AS OFFERED_ATTEMPTS,
           (SELECT SUM(CALLS_OFFERED) FROM SID_ANALYTICS.SEMANTIC.FCT_QUEUE_INTERVAL) AS OFFERED,
           (SELECT SUM(CALLBACKS_MADE) FROM SID_ANALYTICS.SEMANTIC.FCT_QUEUE_INTERVAL) AS INTERVAL_CALLBACKS,
           (SELECT N FROM daily) AS QUEUE_DAYS, (SELECT BAD FROM daily) AS BAD_DAYS,
           (SELECT N FROM half) AS HALF_HOURS, (SELECT BAD FROM half) AS BAD_HALF_HOURS,
           (SELECT COUNT_IF(AGENTS <> ROSTERED) FROM on_shift) AS BAD_ON_SHIFT,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT) AS AGENTS,
           (SELECT COUNT_IF(EMPLOYER IS NULL OR QUEUE_ID IS NULL OR SITE IS NULL OR WEEKLY_HOURS IS NULL) FROM SID_ANALYTICS.SEMANTIC.DIM_CARE_AGENT) AS BAD_AGENTS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_ROSTER) AS ROSTER,
           (SELECT COUNT_IF(ENTRY_KIND = 'Turno') FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_ROSTER) AS SHIFTS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_AGENT_MONTH) AS AGENT_MONTHS,
           (SELECT COUNT_IF(m.SHIFTS IS DISTINCT FROM r.SHIFTS OR ABS(m.SHIFT_HOURS - r.HOURS) > 0.01 OR m.ABSENCE_DAYS IS DISTINCT FROM r.ABSENCES
                            OR m.OVERTIME_SHIFTS IS DISTINCT FROM r.OVERTIME)
            FROM SID_ANALYTICS.SEMANTIC.FCT_AGENT_MONTH m LEFT JOIN rm r ON r.AGENT_ID = m.AGENT_ID AND r.M = m.MONTH_START) AS BAD_AGENT_MONTHS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_PAY_SLIP) AS SLIPS,
           (SELECT COUNT_IF(ABS(GROSS_PAY_EUR - (BASE_PAY_EUR + NIGHT_PAY_EUR + MEAL_ALLOWANCE_EUR + HOLIDAY_PAY_EUR + CHRISTMAS_PAY_EUR)) > 0.005 OR BASE_PAY_EUR <= 0)
            FROM SID_ANALYTICS.SEMANTIC.FCT_PAY_SLIP) AS BAD_SLIPS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_OUTSOURCER_INVOICE) AS INVOICES,
           (SELECT COUNT_IF(ABS(i.NET_EUR + i.VAT_EUR - i.TOTAL_EUR) > 0.005 OR b.H IS NULL OR ABS(i.AGENT_HOURS + i.SUPERVISOR_HOURS - b.H) > 0.05)
            FROM SID_ANALYTICS.SEMANTIC.FCT_OUTSOURCER_INVOICE i LEFT JOIN bpo b ON b.M = i.SERVICE_MONTH) AS BAD_INVOICES,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_TELEMARKETING_CALL) AS TELEMARKETING,
           (SELECT COUNT_IF(CUSTOMER_ID IS NULL OR CAMPAIGN_CODE IS NULL OR START_TS IS NULL) FROM SID_ANALYTICS.SEMANTIC.FCT_TELEMARKETING_CALL) AS BAD_TELEMARKETING,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_ROAMING_ALERT) AS ALERTS,
           (SELECT COUNT_IF(CUSTOMER_ID IS NULL OR (ALERT_KIND = 'Limite de utilização razoável na UE' AND (FAIR_USE_LIMIT_GB IS NULL OR SURCHARGE_EUR_PER_MB IS NULL)))
            FROM SID_ANALYTICS.SEMANTIC.FCT_ROAMING_ALERT) AS BAD_ALERTS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_POLICY_STATEMENT) AS STATEMENTS,
           (SELECT COUNT_IF(RULE_DOMAIN IS NULL OR VARIABLE_CODE IS NULL OR OPERATOR IS NULL OR VALUE_TEXT IS NULL) FROM SID_ANALYTICS.SEMANTIC.FCT_POLICY_STATEMENT) AS BAD_STATEMENTS,
           (SELECT COUNT(DISTINCT RULE_CODE) FROM SID_ANALYTICS.SEMANTIC.FCT_POLICY_STATEMENT) AS RULES,
           (SELECT COUNT_IF(IS_WORKING_DAY) FROM SID_ANALYTICS.SEMANTIC.DIM_CARE_DAY) AS WORKING_DAYS,
           (SELECT COUNT_IF(IS_WORKING_DAY AND IS_WEEKEND) FROM SID_ANALYTICS.SEMANTIC.DIM_CARE_DAY) AS WEEKEND_WORKING_DAYS,
           (SELECT COUNT_IF(IS_EVENT_DAY) FROM SID_ANALYTICS.SEMANTIC.DIM_CARE_DAY) AS EVENT_DAYS
)
SELECT IFF(COALESCE(k.CONTACTS = k.SID_CONTACTS AND k.CONTACTS_DISTINCT = k.CONTACTS AND k.BAD_CONTACTS = 0 AND k.HANDLED = k.SID_HANDLED
                    AND k.CALLBACKS = k.SID_CALLBACKS AND k.CONTACT_CALLBACKS = k.CALLBACKS AND k.BAD_CALLBACKS = 0 AND k.INTERVAL_CALLBACKS = k.CALLBACKS
                    AND k.ATTEMPTS = k.SID_ATTEMPTS AND k.OFFERED = k.OFFERED_ATTEMPTS AND k.BAD_DAYS = 0 AND k.BAD_HALF_HOURS = 0 AND k.BAD_ON_SHIFT = 0
                    AND k.AGENTS = k.SID_AGENTS AND k.BAD_AGENTS = 0 AND k.ROSTER = k.SID_ROSTER
                    AND k.AGENT_MONTHS = k.SID_AGENT_MONTHS AND k.BAD_AGENT_MONTHS = 0 AND k.SLIPS = k.SID_SLIPS AND k.BAD_SLIPS = 0
                    AND k.INVOICES = k.SID_INVOICES AND k.BAD_INVOICES = 0 AND k.TELEMARKETING = k.SID_TELEMARKETING AND k.BAD_TELEMARKETING = 0
                    AND k.ALERTS = k.SID_ALERTS AND k.BAD_ALERTS = 0 AND k.STATEMENTS = k.SID_STATEMENTS AND k.BAD_STATEMENTS = 0
                    AND k.WEEKEND_WORKING_DAYS = 0 AND k.WORKING_DAYS > 0 AND k.EVENT_DAYS > 0
                    AND k.CONTACTS > 0 AND k.HANDLED > 0 AND k.CALLBACKS > 0 AND k.HALF_HOURS > 0 AND k.QUEUE_DAYS > 0 AND k.AGENTS > 0
                    AND k.SHIFTS > 0 AND k.SLIPS > 0 AND k.INVOICES > 0 AND k.TELEMARKETING > 0 AND k.ALERTS > 0 AND k.STATEMENTS > 0, FALSE),
           'OK (care): ' || k.CONTACTS || ' contacts (' || k.HANDLED || ' handled by agents), ' || k.ATTEMPTS || ' call attempts and callback requests, '
             || k.CALLBACKS || ' callbacks, ' || k.HALF_HOURS || ' queue half-hours and ' || k.QUEUE_DAYS || ' queue-days matching SID''s queue KPIs, '
             || k.AGENTS || ' agents and supervisors, ' || k.SHIFTS || ' shifts of ' || k.ROSTER || ' roster entries, ' || k.AGENT_MONTHS || ' agent months, '
             || k.SLIPS || ' pay slips, ' || k.INVOICES || ' outsourcer invoices matching the rostered hours, ' || k.TELEMARKETING || ' telemarketing calls, '
             || k.ALERTS || ' roaming alerts, ' || k.STATEMENTS || ' statements of ' || k.RULES || ' rules, ' || k.WORKING_DAYS || ' working days and '
             || k.EVENT_DAYS || ' event days, as in SID',
           'CHECK FAILED (care): contacts ' || COALESCE(k.CONTACTS::VARCHAR, 'n/a') || ' (' || COALESCE(k.CONTACTS_DISTINCT::VARCHAR, 'n/a') || ' distinct) vs SID '
             || COALESCE(k.SID_CONTACTS::VARCHAR, 'n/a') || ', incomplete ' || COALESCE(k.BAD_CONTACTS::VARCHAR, 'n/a') || ', handled ' || COALESCE(k.HANDLED::VARCHAR, 'n/a')
             || ' vs SID ' || COALESCE(k.SID_HANDLED::VARCHAR, 'n/a') || '; callbacks ' || COALESCE(k.CALLBACKS::VARCHAR, 'n/a') || ' vs SID '
             || COALESCE(k.SID_CALLBACKS::VARCHAR, 'n/a') || ' (' || COALESCE(k.INTERVAL_CALLBACKS::VARCHAR, 'n/a') || ' in queue half-hours, '
             || COALESCE(k.CONTACT_CALLBACKS::VARCHAR, 'n/a') || ' on contacts, ' || COALESCE(k.BAD_CALLBACKS::VARCHAR, 'n/a') || ' before the request, without customer or repeated); attempts ' || COALESCE(k.ATTEMPTS::VARCHAR, 'n/a')
             || ' vs SID ' || COALESCE(k.SID_ATTEMPTS::VARCHAR, 'n/a') || ', offered ' || COALESCE(k.OFFERED::VARCHAR, 'n/a') || ' vs '
             || COALESCE(k.OFFERED_ATTEMPTS::VARCHAR, 'n/a') || '; queue-days off SID''s daily KPIs ' || COALESCE(k.BAD_DAYS::VARCHAR, 'n/a')
             || ', half-hours off SID''s KPIs ' || COALESCE(k.BAD_HALF_HOURS::VARCHAR, 'n/a') || ', agents on shift off the rosters '
             || COALESCE(k.BAD_ON_SHIFT::VARCHAR, 'n/a') || '; agents ' || COALESCE(k.AGENTS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_AGENTS::VARCHAR, 'n/a')
             || ', incomplete ' || COALESCE(k.BAD_AGENTS::VARCHAR, 'n/a') || '; roster ' || COALESCE(k.ROSTER::VARCHAR, 'n/a') || ' vs SID '
             || COALESCE(k.SID_ROSTER::VARCHAR, 'n/a') || '; agent months ' || COALESCE(k.AGENT_MONTHS::VARCHAR, 'n/a') || ' vs SID '
             || COALESCE(k.SID_AGENT_MONTHS::VARCHAR, 'n/a') || ', off the rosters ' || COALESCE(k.BAD_AGENT_MONTHS::VARCHAR, 'n/a') || '; pay slips '
             || COALESCE(k.SLIPS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_SLIPS::VARCHAR, 'n/a') || ', not adding up ' || COALESCE(k.BAD_SLIPS::VARCHAR, 'n/a')
             || '; invoices ' || COALESCE(k.INVOICES::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_INVOICES::VARCHAR, 'n/a') || ', off total or rostered hours '
             || COALESCE(k.BAD_INVOICES::VARCHAR, 'n/a') || '; telemarketing ' || COALESCE(k.TELEMARKETING::VARCHAR, 'n/a') || ' vs SID '
             || COALESCE(k.SID_TELEMARKETING::VARCHAR, 'n/a') || ', incomplete ' || COALESCE(k.BAD_TELEMARKETING::VARCHAR, 'n/a') || '; alerts '
             || COALESCE(k.ALERTS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_ALERTS::VARCHAR, 'n/a') || ', incomplete ' || COALESCE(k.BAD_ALERTS::VARCHAR, 'n/a')
             || '; statements ' || COALESCE(k.STATEMENTS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_STATEMENTS::VARCHAR, 'n/a') || ', incomplete '
             || COALESCE(k.BAD_STATEMENTS::VARCHAR, 'n/a') || '; working days ' || COALESCE(k.WORKING_DAYS::VARCHAR, 'n/a') || ' (' || COALESCE(k.WEEKEND_WORKING_DAYS::VARCHAR, 'n/a')
             || ' at weekends), event days ' || COALESCE(k.EVENT_DAYS::VARCHAR, 'n/a'))
FROM k;

-- Assurance: every SID SLA, SLA month, threshold crossing, intent, intent report and service
-- credit is in its fact once; the SLA breaches are SID's breached indicators, each with its
-- notice, and the NOC alerts SID's threshold notifications; every intent has its kind, owner,
-- handler and targets, and every remediation its alert, parent and site; every condition
-- report in the expressions is parsed, with its condition and members. The reports agree with
-- the data they summarise: a KPI condition's crossings and affected members are the month's
-- crossings of its rule's KPI, period and radio layer, an SLA condition's are the tier's SLA
-- months and breaches, and a remediation's 30-day verdict is the days over the limit recounted
-- from the daily KPIs against its rule's allowed crossings. Every outage credit names its problem.
WITH sla_perf AS (
    SELECT d.PERFORMANCE_ID
    FROM SID_CORE.COMMON.PERFORMANCE_SPECIFICATION_DEFINES d
    JOIN SID_ANALYTICS.RESOURCE.PERFORMANCE_SPECIFICATION s ON s.PERFORMANCE_SPECIFICATION_ID = d.PERFORMANCE_SPECIFICATION_ID
    WHERE s.ID = 'PS-SLA-MES'
), cond AS (
    SELECT c.*, r.PERIOD_MONTH, r.REPORT_STAGE, i.INTENT_KIND, i.INTENT_CODE, i.MAX_DAYS_OVER_LIMIT_AFTER
    FROM SID_ANALYTICS.SEMANTIC.FCT_INTENT_CONDITION c
    JOIN SID_ANALYTICS.SEMANTIC.FCT_INTENT_REPORT r ON r.REPORT_ID = c.REPORT_ID
    JOIN SID_ANALYTICS.SEMANTIC.DIM_INTENT i ON i.INTENT_ID = r.INTENT_ID
), kpi_x AS (
    -- the month's crossings of each KPI condition's KPI, period and radio layer
    SELECT c.REPORT_ID, c.CONDITION_KEY, c.THRESHOLD_CROSSINGS, c.MEMBERS_AFFECTED,
           COUNT(x.CROSSING_ID) AS CROSSINGS, COUNT(DISTINCT x.RESOURCE_ID) AS AFFECTED
    FROM cond c
    JOIN SID_ANALYTICS.SEMANTIC.DIM_THRESHOLD_RULE r ON r.THRESHOLD_RULE_ID = c.THRESHOLD_RULE_ID
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_THRESHOLD_RULE xr ON xr.KPI_CODE = r.KPI_CODE AND xr.MEASURE_PERIOD = r.MEASURE_PERIOD
     AND xr.TECHNOLOGY IS NOT DISTINCT FROM r.TECHNOLOGY
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_THRESHOLD_CROSSING x ON x.THRESHOLD_RULE_ID = xr.THRESHOLD_RULE_ID AND x.MONTH_START = c.PERIOD_MONTH
    WHERE c.INTENT_KIND = 'Limiar de KPI'
    GROUP BY 1, 2, 3, 4
), sla_x AS (
    SELECT c.REPORT_ID, c.CONDITION_KEY, c.MEMBERS, c.MEMBERS_AFFECTED, COUNT(m.SLA_MONTH_ID) AS N,
           IFF(c.CONDITION_KEY = 'availability', COUNT_IF(m.IS_AVAILABILITY_BREACH), COUNT_IF(m.IS_RESTORE_BREACH)) AS AFFECTED
    FROM cond c
    JOIN SID_ANALYTICS.SEMANTIC.DIM_SLA s ON s.TIER = DECODE(c.INTENT_CODE, 'INT-SLA-OURO', 'Ouro', 'INT-SLA-PRATA', 'Prata')
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_SLA_MONTH m ON m.SLA_ID = s.SLA_ID AND m.MONTH_START = c.PERIOD_MONTH
    WHERE c.INTENT_KIND = 'Acordo de nível de serviço'
    GROUP BY 1, 2, 3, 4
), k AS (
    SELECT (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.DIM_SLA) AS SLAS, (SELECT COUNT(DISTINCT SLA_ID) FROM SID_ANALYTICS.SEMANTIC.DIM_SLA) AS SLAS_DISTINCT,
           (SELECT COUNT(*) FROM SID_CORE.CUSTOMER.CUSTOMER_SERVICE_LEVEL_AGREEMENT) AS SID_SLAS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_SLA_MONTH) AS SLA_MONTHS, (SELECT COUNT(DISTINCT SLA_MONTH_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_SLA_MONTH) AS SLA_MONTHS_DISTINCT,
           (SELECT COUNT(*) FROM sla_perf) AS SID_SLA_MONTHS,
           (SELECT COUNT_IF(IS_AVAILABILITY_BREACH) + COUNT_IF(IS_RESTORE_BREACH) FROM SID_ANALYTICS.SEMANTIC.FCT_SLA_MONTH) AS BREACHES,
           (SELECT COUNT(DISTINCT b.PERFORMANCE_INDICATOR_ID) FROM SID_CORE.COMMON.PERFORMANCE_INDICATOR_RESULTS_IN b
              JOIN SID_CORE.COMMON.PERFORMANCE_INDICATOR i ON i.PERFORMANCE_INDICATOR_ID = b.PERFORMANCE_INDICATOR_ID
              JOIN sla_perf p ON p.PERFORMANCE_ID = i.PERFORMANCE_ID) AS SID_BREACHES,
           (SELECT COUNT(BREACH_NOTICE_NUMBER) FROM SID_ANALYTICS.SEMANTIC.FCT_SLA_MONTH) AS NOTICES,
           (SELECT COUNT(*) FROM SID_ANALYTICS.COMMON.CONSEQUENCE_PERFORMANCE_NOTIFICATION WHERE ID LIKE 'AV-SLA-%') AS SID_NOTICES,
           (SELECT COUNT_IF(IS_COMPLETE_MONTH AND (IS_BREACH <> (BREACH_NOTICE_NUMBER IS NOT NULL) OR (HAS_FORCE_MAJEURE AND FORCE_MAJEURE_EVENT IS NULL)))
              FROM SID_ANALYTICS.SEMANTIC.FCT_SLA_MONTH) AS BAD_SLA_MONTHS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_THRESHOLD_CROSSING) AS CROSSINGS,
           (SELECT COUNT(DISTINCT CROSSING_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_THRESHOLD_CROSSING) AS CROSSINGS_DISTINCT,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.METRIC_MEASURE_THRESHOLD_RULE) AS SID_CROSSINGS,
           (SELECT COUNT_IF(MONTH_START IS NULL OR (DISTRICT IS NULL AND RESOURCE_KIND <> 'Fila do contact center') OR CONSEQUENCE_CODE IS NULL)
              FROM SID_ANALYTICS.SEMANTIC.FCT_THRESHOLD_CROSSING) AS BAD_CROSSINGS,
           (SELECT COUNT_IF(IS_NOC_ALERT) FROM SID_ANALYTICS.SEMANTIC.FCT_THRESHOLD_CROSSING) AS NOC_ALERTS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.COMMON.CONSEQUENCE_METRIC_NOTIFICATION WHERE ID LIKE 'TCA-%') AS SID_NOC_ALERTS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.DIM_INTENT) AS INTENTS, (SELECT COUNT(DISTINCT INTENT_ID) FROM SID_ANALYTICS.SEMANTIC.DIM_INTENT) AS INTENTS_DISTINCT,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.INTENT) AS SID_INTENTS,
           (SELECT COUNT_IF(INTENT_KIND = 'Acordo de nível de serviço') FROM SID_ANALYTICS.SEMANTIC.DIM_INTENT) AS SLA_INTENTS,
           (SELECT COUNT_IF(INTENT_KIND = 'Limiar de KPI') FROM SID_ANALYTICS.SEMANTIC.DIM_INTENT) AS KPI_INTENTS,
           (SELECT COUNT_IF(INTENT_KIND = 'Remediação de capacidade') FROM SID_ANALYTICS.SEMANTIC.DIM_INTENT) AS CAP_INTENTS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.COMMON.CONSEQUENCE_METRIC_NOTIFICATION WHERE ID LIKE 'ALC-%') AS SID_ALERTS,
           (SELECT COUNT_IF(TARGET_COUNT = 0 OR CONDITION_COUNT = 0
                            OR (INTENT_KIND = 'Remediação de capacidade' AND (ALERT_DATE IS NULL OR PARENT_INTENT_ID IS NULL OR SITE_ID IS NULL)))
              FROM SID_ANALYTICS.SEMANTIC.DIM_INTENT) AS BAD_INTENTS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_INTENT_REPORT) AS REPORTS, (SELECT COUNT(DISTINCT REPORT_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_INTENT_REPORT) AS REPORTS_DISTINCT,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.INTENT_REPORT) AS SID_REPORTS,
           (SELECT COUNT_IF(PERIOD_MONTH IS NULL OR (IS_COMPLIANT IS NOT NULL AND CONDITIONS_REPORTED = 0) OR (IS_COMPLIANT AND CONDITIONS_NOT_MET > 0)
                            OR (REPORT_STAGE IN ('Mensal', 'Verificação') AND NOT IS_COMPLIANT AND CONDITIONS_NOT_MET = 0))
              FROM SID_ANALYTICS.SEMANTIC.FCT_INTENT_REPORT) AS BAD_REPORTS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_INTENT_CONDITION) AS CONDITIONS,
           (SELECT SUM(CONDITIONS_REPORTED) FROM SID_ANALYTICS.SEMANTIC.FCT_INTENT_REPORT) AS CONDITION_REPORTS,
           (SELECT COUNT_IF(MEMBERS IS NULL OR (INTENT_KIND <> 'Remediação de capacidade' AND MEMBERS_AFFECTED IS NULL)
                            OR (INTENT_KIND <> 'Acordo de nível de serviço' AND THRESHOLD_RULE_ID IS NULL)) FROM cond) AS BAD_CONDITIONS,
           (SELECT COUNT(*) FROM kpi_x) AS KPI_CONDITIONS,
           (SELECT COUNT_IF(CROSSINGS <> THRESHOLD_CROSSINGS OR AFFECTED <> MEMBERS_AFFECTED) FROM kpi_x) AS KPI_OFF,
           (SELECT COUNT(*) FROM sla_x) AS SLA_CONDITIONS,
           (SELECT COUNT_IF(N <> MEMBERS OR AFFECTED <> MEMBERS_AFFECTED) FROM sla_x) AS SLA_OFF,
           (SELECT COUNT_IF(c.REPORT_STAGE = 'Verificação') FROM cond c) AS VERIFIED,
           (SELECT COUNT_IF(c.REPORT_STAGE = 'Verificação' AND (c.DAYS_OVER_LIMIT IS DISTINCT FROM c.MAX_DAYS_OVER_LIMIT_AFTER
                            OR c.IS_MET <> (c.MAX_DAYS_OVER_LIMIT_AFTER <= r.ALLOWED_CROSSINGS)))
              FROM cond c JOIN SID_ANALYTICS.SEMANTIC.DIM_THRESHOLD_RULE r ON r.THRESHOLD_RULE_ID = c.THRESHOLD_RULE_ID) AS VERIFIED_OFF,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_SERVICE_CREDIT) AS CREDITS,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.APPLIED_CUSTOMER_BILLING_RATE
             WHERE DESCRIPTION LIKE 'Crédito por indisponibilidade%' OR DESCRIPTION LIKE 'Crédito SLA %') AS SID_CREDITS,
           (SELECT COUNT_IF(CREDITED_MONTH IS NULL OR DATEADD(month, 1, CREDITED_MONTH) <> BILL_MONTH
                            OR (CREDIT_KIND = 'Indisponibilidade' AND PROBLEM_ID IS NULL) OR (CREDIT_KIND = 'SLA' AND SLA_TIER IS NULL))
              FROM SID_ANALYTICS.SEMANTIC.FCT_SERVICE_CREDIT) AS BAD_CREDITS
)
SELECT IFF(COALESCE(k.SLAS = k.SID_SLAS AND k.SLAS_DISTINCT = k.SLAS AND k.SLA_MONTHS = k.SID_SLA_MONTHS AND k.SLA_MONTHS_DISTINCT = k.SLA_MONTHS
                    AND k.BREACHES = k.SID_BREACHES AND k.NOTICES = k.SID_NOTICES AND k.BAD_SLA_MONTHS = 0
                    AND k.CROSSINGS = k.SID_CROSSINGS AND k.CROSSINGS_DISTINCT = k.CROSSINGS AND k.BAD_CROSSINGS = 0 AND k.NOC_ALERTS = k.SID_NOC_ALERTS
                    AND k.INTENTS = k.SID_INTENTS AND k.INTENTS_DISTINCT = k.INTENTS AND k.SLA_INTENTS = 2 AND k.KPI_INTENTS = 10
                    AND k.CAP_INTENTS = k.SID_ALERTS AND k.BAD_INTENTS = 0
                    AND k.REPORTS = k.SID_REPORTS AND k.REPORTS_DISTINCT = k.REPORTS AND k.BAD_REPORTS = 0
                    AND k.CONDITIONS = k.CONDITION_REPORTS AND k.BAD_CONDITIONS = 0 AND k.KPI_OFF = 0 AND k.SLA_OFF = 0 AND k.VERIFIED_OFF = 0
                    AND k.CREDITS = k.SID_CREDITS AND k.BAD_CREDITS = 0
                    AND k.SLAS > 0 AND k.CROSSINGS > 0 AND k.NOC_ALERTS > 0 AND k.CAP_INTENTS > 0 AND k.KPI_CONDITIONS > 0 AND k.SLA_CONDITIONS > 0
                    AND k.VERIFIED > 0 AND k.CREDITS > 0, FALSE),
           'OK (assurance): ' || k.SLAS || ' SLAs and ' || k.SLA_MONTHS || ' SLA months with SID''s ' || k.BREACHES || ' breaches and '
             || k.NOTICES || ' notices, ' || k.CROSSINGS || ' threshold crossings and ' || k.NOC_ALERTS || ' NOC alerts, ' || k.INTENTS || ' intents ('
             || k.CAP_INTENTS || ' capacity remediations), ' || k.REPORTS || ' intent reports and ' || k.CONDITIONS || ' condition reports, '
             || k.KPI_CONDITIONS || ' KPI and ' || k.SLA_CONDITIONS || ' SLA conditions matching the crossings and SLA months, ' || k.VERIFIED
             || ' remediation checks matching the daily KPIs, ' || k.CREDITS || ' service credits, as in SID',
           'CHECK FAILED (assurance): SLAs ' || COALESCE(k.SLAS::VARCHAR, 'n/a') || ' (' || COALESCE(k.SLAS_DISTINCT::VARCHAR, 'n/a') || ' distinct) vs SID '
             || COALESCE(k.SID_SLAS::VARCHAR, 'n/a') || '; SLA months ' || COALESCE(k.SLA_MONTHS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_SLA_MONTHS::VARCHAR, 'n/a')
             || ', breaches ' || COALESCE(k.BREACHES::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_BREACHES::VARCHAR, 'n/a') || ', notices '
             || COALESCE(k.NOTICES::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_NOTICES::VARCHAR, 'n/a') || ', months without their notice or força maior event '
             || COALESCE(k.BAD_SLA_MONTHS::VARCHAR, 'n/a') || '; crossings ' || COALESCE(k.CROSSINGS::VARCHAR, 'n/a') || ' (' || COALESCE(k.CROSSINGS_DISTINCT::VARCHAR, 'n/a')
             || ' distinct) vs SID ' || COALESCE(k.SID_CROSSINGS::VARCHAR, 'n/a') || ', incomplete ' || COALESCE(k.BAD_CROSSINGS::VARCHAR, 'n/a') || ', NOC alerts '
             || COALESCE(k.NOC_ALERTS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_NOC_ALERTS::VARCHAR, 'n/a') || '; intents ' || COALESCE(k.INTENTS::VARCHAR, 'n/a')
             || ' vs SID ' || COALESCE(k.SID_INTENTS::VARCHAR, 'n/a') || ' (SLA ' || COALESCE(k.SLA_INTENTS::VARCHAR, 'n/a') || ', KPI ' || COALESCE(k.KPI_INTENTS::VARCHAR, 'n/a')
             || ', remediations ' || COALESCE(k.CAP_INTENTS::VARCHAR, 'n/a') || ' vs ' || COALESCE(k.SID_ALERTS::VARCHAR, 'n/a') || ' alerts), incomplete '
             || COALESCE(k.BAD_INTENTS::VARCHAR, 'n/a') || '; reports ' || COALESCE(k.REPORTS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_REPORTS::VARCHAR, 'n/a')
             || ', inconsistent ' || COALESCE(k.BAD_REPORTS::VARCHAR, 'n/a') || '; conditions ' || COALESCE(k.CONDITIONS::VARCHAR, 'n/a') || ' of '
             || COALESCE(k.CONDITION_REPORTS::VARCHAR, 'n/a') || ' condition reports, incomplete ' || COALESCE(k.BAD_CONDITIONS::VARCHAR, 'n/a') || ', KPI conditions off the crossings '
             || COALESCE(k.KPI_OFF::VARCHAR, 'n/a') || ' of ' || COALESCE(k.KPI_CONDITIONS::VARCHAR, 'n/a') || ', SLA conditions off the SLA months '
             || COALESCE(k.SLA_OFF::VARCHAR, 'n/a') || ' of ' || COALESCE(k.SLA_CONDITIONS::VARCHAR, 'n/a') || ', remediation checks off the daily KPIs '
             || COALESCE(k.VERIFIED_OFF::VARCHAR, 'n/a') || ' of ' || COALESCE(k.VERIFIED::VARCHAR, 'n/a') || '; credits ' || COALESCE(k.CREDITS::VARCHAR, 'n/a')
             || ' vs SID ' || COALESCE(k.SID_CREDITS::VARCHAR, 'n/a') || ', incomplete ' || COALESCE(k.BAD_CREDITS::VARCHAR, 'n/a'))
FROM k;

-- Delivery: every customer order once, with its customer, channel, offering and service order;
-- every service order item, customer work order and technician visit as in SID; installations
-- linked both ways (order to work order, work order to order) and repairs to their ticket; a
-- failed first visit on every work order that took two, with its reason; the pipeline only
-- holds orders open at its snapshot; and SV_DELIVERY's metrics give the tables' figures.
WITH k AS (
    SELECT (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_ORDER) AS ORDERS,
           (SELECT COUNT(DISTINCT ORDER_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_ORDER) AS ORDERS_DISTINCT,
           (SELECT COUNT(*) FROM SID_CORE.CUSTOMER.CUSTOMER_PRODUCT_ORDER) AS SID_ORDERS,
           (SELECT COUNT_IF(SERVICE_ORDER_ID IS NULL OR OFFERING_ID IS NULL OR LINES = 0 OR SUBSCRIPTIONS = 0 OR LEAD_DAYS < 0
                            OR (IS_LATE AND DAYS_LATE IS NULL) OR (NOT IS_LATE AND DAYS_LATE IS NOT NULL) OR PROVISIONING_HOURS < 0)
            FROM SID_ANALYTICS.SEMANTIC.FCT_ORDER) AS BAD_ORDERS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_ORDER_SERVICE) AS SERVICES,
           (SELECT COUNT(*) FROM SID_CORE.SERVICE.SERVICE_ORDER_ITEM) AS SID_SERVICES,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_FIELD_WORK_ORDER) AS WORK_ORDERS,
           (SELECT COUNT(DISTINCT WORK_ORDER_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_FIELD_WORK_ORDER) AS WORK_ORDERS_DISTINCT,
           (SELECT COUNT(*) FROM SID_ANALYTICS.COMMON.WORK_ORDER WHERE ID LIKE 'OT-%') AS SID_WORK_ORDERS,
           (SELECT COUNT_IF((WORK_TYPE = 'Instalação' AND ORDER_ID IS NULL) OR (WORK_TYPE <> 'Instalação' AND TICKET_NUMBER IS NULL)
                            OR CONTRACTOR IS NULL OR TECHNICIANS = 0 OR (VISITS = 2) = (FIRST_VISIT_FAILURE IS NULL) OR IS_FIRST_TIME_FIX <> (VISITS = 1))
            FROM SID_ANALYTICS.SEMANTIC.FCT_FIELD_WORK_ORDER) AS BAD_WORK_ORDERS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_FIELD_WORK_ORDER w
            WHERE w.WORK_TYPE = 'Instalação'
              AND NOT EXISTS (SELECT 1 FROM SID_ANALYTICS.SEMANTIC.FCT_ORDER o WHERE o.INSTALL_WORK_ORDER_ID = w.WORK_ORDER_ID AND o.ORDER_ID = w.ORDER_ID)) AS UNLINKED_INSTALLS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_VISIT) AS VISITS,
           -- the field-force visits (MAR-): since data release V5 SID also holds the appointments MEO books for its wholesale access
           (SELECT COUNT(*) FROM SID_CORE.COMMON.APPOINTMENT WHERE ID LIKE 'MAR-%') AS SID_VISITS,
           (SELECT COUNT_IF((OUTCOME = 'Sem sucesso') = (FAILURE_REASON IS NULL) OR ARRIVED_TS IS NULL OR DONE_TS IS NULL)
            FROM SID_ANALYTICS.SEMANTIC.FCT_VISIT) AS BAD_VISITS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_FIELD_WORK_ORDER w
            LEFT JOIN (SELECT WORK_ORDER_ID, COUNT(*) AS N, COUNT_IF(VISIT_SEQUENCE = 1 AND OUTCOME = 'Sem sucesso') AS FIRST_FAILED
                       FROM SID_ANALYTICS.SEMANTIC.FCT_VISIT GROUP BY 1) v ON v.WORK_ORDER_ID = w.WORK_ORDER_ID
            WHERE COALESCE(v.N, 0) <> w.VISITS OR (w.VISITS = 2) <> (COALESCE(v.FIRST_FAILED, 0) = 1)) AS VISITS_OFF,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_ORDER_PIPELINE) AS PIPELINE,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_ORDER_PIPELINE p
            JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH m ON m.MONTH_START = p.MONTH_START
            JOIN SID_ANALYTICS.SEMANTIC.FCT_ORDER o ON o.ORDER_ID = p.ORDER_ID
            WHERE o.ORDER_DATE > m.SNAPSHOT_DATE OR o.COMPLETED_DATE <= m.SNAPSHOT_DATE) AS PIPELINE_OFF,
           (SELECT AGG(order_count) FROM SID_ANALYTICS.SEMANTIC.SV_DELIVERY) AS SV_ORDERS,
           (SELECT AGG(work_order_count) FROM SID_ANALYTICS.SEMANTIC.SV_DELIVERY) AS SV_WORK_ORDERS,
           (SELECT AGG(visit_count) FROM SID_ANALYTICS.SEMANTIC.SV_DELIVERY) AS SV_VISITS,
           (SELECT AGG(orders_in_flight) FROM SID_ANALYTICS.SEMANTIC.SV_DELIVERY) AS SV_PIPELINE
)
SELECT IFF(COALESCE(k.ORDERS = k.SID_ORDERS AND k.ORDERS_DISTINCT = k.ORDERS AND k.BAD_ORDERS = 0 AND k.SERVICES = k.SID_SERVICES
                    AND k.WORK_ORDERS = k.SID_WORK_ORDERS AND k.WORK_ORDERS_DISTINCT = k.WORK_ORDERS AND k.BAD_WORK_ORDERS = 0 AND k.UNLINKED_INSTALLS = 0
                    AND k.VISITS = k.SID_VISITS AND k.BAD_VISITS = 0 AND k.VISITS_OFF = 0 AND k.PIPELINE_OFF = 0
                    AND k.SV_ORDERS = k.ORDERS AND k.SV_WORK_ORDERS = k.WORK_ORDERS AND k.SV_VISITS = k.VISITS AND k.SV_PIPELINE = k.PIPELINE
                    AND k.ORDERS > 0 AND k.WORK_ORDERS > 0 AND k.VISITS > 0 AND k.PIPELINE > 0, FALSE),
           'OK (delivery): ' || k.ORDERS || ' orders with ' || k.SERVICES || ' service items, ' || k.WORK_ORDERS || ' installation and repair work orders and '
             || k.VISITS || ' visits as in SID, installations linked to their orders, ' || k.PIPELINE || ' month-end orders in flight, SV_DELIVERY as the tables',
           'CHECK FAILED (delivery): orders ' || COALESCE(k.ORDERS::VARCHAR, 'n/a') || ' (' || COALESCE(k.ORDERS_DISTINCT::VARCHAR, 'n/a') || ' distinct) vs SID '
             || COALESCE(k.SID_ORDERS::VARCHAR, 'n/a') || ', incomplete ' || COALESCE(k.BAD_ORDERS::VARCHAR, 'n/a') || '; service items '
             || COALESCE(k.SERVICES::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_SERVICES::VARCHAR, 'n/a') || '; work orders '
             || COALESCE(k.WORK_ORDERS::VARCHAR, 'n/a') || ' (' || COALESCE(k.WORK_ORDERS_DISTINCT::VARCHAR, 'n/a') || ' distinct) vs SID '
             || COALESCE(k.SID_WORK_ORDERS::VARCHAR, 'n/a') || ', incomplete ' || COALESCE(k.BAD_WORK_ORDERS::VARCHAR, 'n/a') || ', installations not linked both ways '
             || COALESCE(k.UNLINKED_INSTALLS::VARCHAR, 'n/a') || '; visits ' || COALESCE(k.VISITS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_VISITS::VARCHAR, 'n/a')
             || ', incomplete ' || COALESCE(k.BAD_VISITS::VARCHAR, 'n/a') || ', work orders off their visits ' || COALESCE(k.VISITS_OFF::VARCHAR, 'n/a')
             || '; pipeline rows not open at their snapshot ' || COALESCE(k.PIPELINE_OFF::VARCHAR, 'n/a') || '; SV_DELIVERY orders ' || COALESCE(k.SV_ORDERS::VARCHAR, 'n/a')
             || ' vs ' || COALESCE(k.ORDERS::VARCHAR, 'n/a') || ', work orders ' || COALESCE(k.SV_WORK_ORDERS::VARCHAR, 'n/a') || ' vs '
             || COALESCE(k.WORK_ORDERS::VARCHAR, 'n/a') || ', visits ' || COALESCE(k.SV_VISITS::VARCHAR, 'n/a') || ' vs ' || COALESCE(k.VISITS::VARCHAR, 'n/a')
             || ', in flight ' || COALESCE(k.SV_PIPELINE::VARCHAR, 'n/a') || ' vs ' || COALESCE(k.PIPELINE::VARCHAR, 'n/a'))
FROM k;

-- Care cases: every trouble ticket once, as in SID, with its customer, and the contact that
-- opened it unless it is a fraud ticket; a storm or fire ticket names its event; a ticket is open
-- exactly when it has no restore time; each repair work order's ticket carries it; the backlog
-- only holds tickets open at its snapshot; every written complaint once, as in SID, with its
-- channel, subject, due date and, once replied, the reply; the paper ones with the sheet sent to
-- ANACOM; and SV_CARE's metrics give the tables' figures.
WITH k AS (
    SELECT (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET) AS TICKETS,
           (SELECT COUNT(DISTINCT TICKET_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET) AS TICKETS_DISTINCT,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.TROUBLE_TICKET t
            WHERE NOT EXISTS (SELECT 1 FROM SID_CORE.COMMON.REVENUE_ASSURANCE_TROUBLE_TICKET ra
                              WHERE ra.REVENUE_ASSURANCE_TROUBLE_TICKET_ID = t.TROUBLE_TICKET_ID)) AS SID_TICKETS,
           (SELECT COUNT_IF(CUSTOMER_ID IS NULL OR (TICKET_TYPE <> 'Fraude' AND CONTACT_CHANNEL IS NULL)
                            OR (REASON IN ('Falha de serviço (intempérie)', 'Falha de serviço (incêndio)') AND (EVENT IS NULL OR IMPACT IS NULL))
                            OR IS_OPEN <> (RESTORED_TS IS NULL) OR HOURS_TO_RESTORE < 0 OR OPENED_MONTH IS NULL)
            FROM SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET) AS BAD_TICKETS,
           (SELECT COUNT(DISTINCT TICKET_NUMBER) FROM SID_ANALYTICS.SEMANTIC.FCT_FIELD_WORK_ORDER WHERE TICKET_NUMBER IS NOT NULL) AS REPAIRED,
           (SELECT COUNT(REPAIR_WORK_ORDER_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET) AS WITH_REPAIR,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_TICKET_BACKLOG) AS BACKLOG,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_TICKET_BACKLOG b
            JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH m ON m.MONTH_START = b.MONTH_START
            JOIN SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET t ON t.TICKET_ID = b.TICKET_ID
            WHERE t.OPENED_TS >= DATEADD(day, 1, m.SNAPSHOT_DATE) OR t.RESTORED_TS < DATEADD(day, 1, m.SNAPSHOT_DATE)) AS BACKLOG_OFF,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT) AS COMPLAINTS,
           (SELECT COUNT(DISTINCT COMPLAINT_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT) AS COMPLAINTS_DISTINCT,
           (SELECT COUNT(*) FROM SID_CORE.CUSTOMER.CUSTOMER_PROBLEM WHERE FLOOR(CUSTOMER_PROBLEM_ID / 1e13) = 640) AS SID_COMPLAINTS,
           (SELECT COUNT(*) FROM SID_CORE.CUSTOMER.CLOSE_CUSTOMER_PROBLEM_SUMMARY WHERE FLOOR(CUSTOMER_PROBLEM_ID / 1e13) = 640) AS SID_REPLIES,
           (SELECT COUNT_IF(IS_REPLIED) FROM SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT) AS REPLIED,
           (SELECT COUNT_IF(CUSTOMER_ID IS NULL OR CHANNEL IS NULL OR SUBJECT IS NULL OR CAUSE IS NULL OR REPLY_DUE_DATE IS NULL OR FILED_MONTH IS NULL
                            OR (IS_REPLIED AND (OUTCOME_KIND IS NULL OR WORKING_DAYS_TO_REPLY IS NULL OR WORKING_DAYS_TO_REPLY < 0))
                            OR (NOT IS_REPLIED AND OUTCOME IS NOT NULL) OR (IS_REPLIED_ON_TIME AND NOT IS_REPLIED) OR (IS_OVERDUE AND IS_REPLIED)
                            OR (CHANNEL = 'Livro de Reclamações em papel') = (IS_SHEET_SENT_ON_TIME IS NULL))
            FROM SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT) AS BAD_COMPLAINTS,
           (SELECT AGG(ticket_count) FROM SID_ANALYTICS.SEMANTIC.SV_CARE) AS SV_TICKETS,
           (SELECT AGG(open_tickets) FROM SID_ANALYTICS.SEMANTIC.SV_CARE) AS SV_BACKLOG,
           (SELECT AGG(complaint_count) FROM SID_ANALYTICS.SEMANTIC.SV_CARE) AS SV_COMPLAINTS
)
SELECT IFF(COALESCE(k.TICKETS = k.SID_TICKETS AND k.TICKETS_DISTINCT = k.TICKETS AND k.BAD_TICKETS = 0 AND k.WITH_REPAIR = k.REPAIRED
                    AND k.BACKLOG_OFF = 0 AND k.COMPLAINTS = k.SID_COMPLAINTS AND k.COMPLAINTS_DISTINCT = k.COMPLAINTS AND k.REPLIED = k.SID_REPLIES
                    AND k.BAD_COMPLAINTS = 0 AND k.SV_TICKETS = k.TICKETS AND k.SV_BACKLOG = k.BACKLOG AND k.SV_COMPLAINTS = k.COMPLAINTS
                    AND k.TICKETS > 0 AND k.BACKLOG > 0 AND k.COMPLAINTS > 0, FALSE),
           'OK (care cases): ' || k.TICKETS || ' trouble tickets as in SID (' || k.WITH_REPAIR || ' with a repair visit), ' || k.BACKLOG
             || ' month-end open tickets, ' || k.COMPLAINTS || ' written complaints as in SID (' || k.REPLIED || ' replied), SV_CARE as the tables',
           'CHECK FAILED (care cases): tickets ' || COALESCE(k.TICKETS::VARCHAR, 'n/a') || ' (' || COALESCE(k.TICKETS_DISTINCT::VARCHAR, 'n/a') || ' distinct) vs SID '
             || COALESCE(k.SID_TICKETS::VARCHAR, 'n/a') || ', incomplete ' || COALESCE(k.BAD_TICKETS::VARCHAR, 'n/a') || ', with a repair '
             || COALESCE(k.WITH_REPAIR::VARCHAR, 'n/a') || ' vs repaired tickets ' || COALESCE(k.REPAIRED::VARCHAR, 'n/a') || '; backlog rows not open at their snapshot '
             || COALESCE(k.BACKLOG_OFF::VARCHAR, 'n/a') || '; complaints ' || COALESCE(k.COMPLAINTS::VARCHAR, 'n/a') || ' (' || COALESCE(k.COMPLAINTS_DISTINCT::VARCHAR, 'n/a')
             || ' distinct) vs SID ' || COALESCE(k.SID_COMPLAINTS::VARCHAR, 'n/a') || ', replied ' || COALESCE(k.REPLIED::VARCHAR, 'n/a') || ' vs SID replies '
             || COALESCE(k.SID_REPLIES::VARCHAR, 'n/a') || ', incomplete ' || COALESCE(k.BAD_COMPLAINTS::VARCHAR, 'n/a') || '; SV_CARE tickets '
             || COALESCE(k.SV_TICKETS::VARCHAR, 'n/a') || ', open tickets ' || COALESCE(k.SV_BACKLOG::VARCHAR, 'n/a') || ', complaints ' || COALESCE(k.SV_COMPLAINTS::VARCHAR, 'n/a'))
FROM k;

-- Risk: every fraud case once, as in SID, with its type, customer, ticket and detection, open
-- exactly when it has no closing time; every consent change once, as in SID; one consent row
-- per customer active at each month end, which at the latest month agrees with DIM_CUSTOMER's
-- current consents; and SV_RISK's metrics give the tables' figures.
WITH k AS (
    SELECT (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_FRAUD_CASE) AS FRAUD,
           (SELECT COUNT(DISTINCT CASE_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_FRAUD_CASE) AS FRAUD_DISTINCT,
           (SELECT COUNT(DISTINCT p.SECURITY_INCIDENT_ID) FROM SID_CORE.COMMON.SECURITY_EVENT_IS_PART_OF p
            JOIN SID_CORE.COMMON.ROOT_ENTITY re ON re.ROOT_ENTITY_ID = p.SECURITY_EVENT_ID
            WHERE re.DESCRIPTION IN ('SUBSCRIPTION', 'SIM_SWAP', 'IRSF')) AS SID_FRAUD,
           (SELECT COUNT_IF(CUSTOMER_ID IS NULL OR TICKET_NUMBER IS NULL OR DETECTION_METHOD IS NULL OR FRAUD_TYPE_CODE NOT IN ('SUBSCRIPTION', 'SIM_SWAP', 'IRSF')
                            OR IS_OPEN <> (CLOSED_TS IS NULL) OR DAYS_TO_CLOSE < 0 OR DETECTED_MONTH IS NULL)
            FROM SID_ANALYTICS.SEMANTIC.FCT_FRAUD_CASE) AS BAD_FRAUD,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CONSENT_CHANGE) AS CHANGES,
           (SELECT COUNT(DISTINCT CHANGE_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_CONSENT_CHANGE) AS CHANGES_DISTINCT,
           (SELECT COUNT(*) FROM SID_ANALYTICS.COMMON.PARTY_PRIVACY_AGREEMENT WHERE TYPE IN ('Consentimento', 'Retirada de consentimento')) AS SID_CHANGES,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CONSENT_MONTH) AS CONSENT_ROWS,
           (SELECT COUNT_IF(IS_ACTIVE_AT_END) FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH) AS ACTIVE_ROWS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CONSENT_MONTH m
            JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = m.CUSTOMER_ID
            WHERE m.MONTH_START = (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)
              AND (m.HAS_EMAIL_CONSENT <> c.CONSENT_EMAIL_MARKETING OR m.HAS_SMS_CONSENT <> c.CONSENT_SMS_MARKETING
                   OR m.HAS_PHONE_CONSENT <> c.CONSENT_PHONE_MARKETING OR m.HAS_PROFILING_CONSENT <> c.CONSENT_PROFILING)) AS LATEST_OFF,
           (SELECT AGG(fraud_case_count) FROM SID_ANALYTICS.SEMANTIC.SV_RISK) AS SV_FRAUD,
           (SELECT AGG(consent_change_count) FROM SID_ANALYTICS.SEMANTIC.SV_RISK) AS SV_CHANGES,
           (SELECT AGG(consent_base) FROM SID_ANALYTICS.SEMANTIC.SV_RISK) AS SV_CONSENT_ROWS
)
SELECT IFF(COALESCE(k.FRAUD = k.SID_FRAUD AND k.FRAUD_DISTINCT = k.FRAUD AND k.BAD_FRAUD = 0 AND k.CHANGES = k.SID_CHANGES AND k.CHANGES_DISTINCT = k.CHANGES
                    AND k.CONSENT_ROWS = k.ACTIVE_ROWS AND k.LATEST_OFF = 0 AND k.SV_FRAUD = k.FRAUD AND k.SV_CHANGES = k.CHANGES
                    AND k.SV_CONSENT_ROWS = k.CONSENT_ROWS AND k.FRAUD > 0 AND k.CHANGES > 0 AND k.CONSENT_ROWS > 0, FALSE),
           'OK (risk): ' || k.FRAUD || ' fraud cases and ' || k.CHANGES || ' consent changes as in SID, ' || k.CONSENT_ROWS
             || ' customer-months of consents, the latest as DIM_CUSTOMER, SV_RISK as the tables',
           'CHECK FAILED (risk): fraud cases ' || COALESCE(k.FRAUD::VARCHAR, 'n/a') || ' (' || COALESCE(k.FRAUD_DISTINCT::VARCHAR, 'n/a') || ' distinct) vs SID '
             || COALESCE(k.SID_FRAUD::VARCHAR, 'n/a') || ', incomplete ' || COALESCE(k.BAD_FRAUD::VARCHAR, 'n/a') || '; consent changes ' || COALESCE(k.CHANGES::VARCHAR, 'n/a')
             || ' (' || COALESCE(k.CHANGES_DISTINCT::VARCHAR, 'n/a') || ' distinct) vs SID ' || COALESCE(k.SID_CHANGES::VARCHAR, 'n/a') || '; consent rows '
             || COALESCE(k.CONSENT_ROWS::VARCHAR, 'n/a') || ' vs active customer-months ' || COALESCE(k.ACTIVE_ROWS::VARCHAR, 'n/a') || ', latest month off DIM_CUSTOMER '
             || COALESCE(k.LATEST_OFF::VARCHAR, 'n/a') || '; SV_RISK fraud ' || COALESCE(k.SV_FRAUD::VARCHAR, 'n/a') || ', changes ' || COALESCE(k.SV_CHANGES::VARCHAR, 'n/a')
             || ', consent rows ' || COALESCE(k.SV_CONSENT_ROWS::VARCHAR, 'n/a'))
FROM k;

-- Contracts and accounts: every sign-up, renewal and service contract once, as in SID, with its
-- holder and (for a sign-up or a renewal) its subscription; in commitment at the latest month end exactly when in force;
-- organisation customers, and only they, carry an account name; revenue per customer adds up to
-- the bill lines and top-ups; and the views give the tables' figures.
WITH k AS (
    SELECT (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CONTRACT) AS CONTRACTS,
           (SELECT COUNT(DISTINCT CONTRACT_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_CONTRACT) AS CONTRACTS_DISTINCT,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.AGREEMENT WHERE FLOOR(AGREEMENT_ID / 1e13) IN (205, 477)) AS SID_CONTRACTS,
           (SELECT COUNT_IF(COMMITMENT_MONTHS IS NULL OR (CONTRACT_KIND <> 'Contrato de prestação de serviços') <> (SUBSCRIPTION_ID IS NOT NULL)
                            OR (STATUS = 'Rescindido') <> (ENDED_EARLY_DATE IS NOT NULL) OR COMMITMENT_END_DATE <= SIGNED_DATE)
            FROM SID_ANALYTICS.SEMANTIC.FCT_CONTRACT) AS BAD_CONTRACTS,
           (SELECT COUNT_IF(IS_IN_FORCE) FROM SID_ANALYTICS.SEMANTIC.FCT_CONTRACT) AS IN_FORCE,
           (SELECT COUNT_IF(IS_IN_COMMITMENT_AT_END) FROM SID_ANALYTICS.SEMANTIC.FCT_CONTRACT_MONTH
            WHERE MONTH_START = (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)) AS IN_COMMITMENT,
           (SELECT COUNT_IF((PARTY_TYPE = 'Organização') <> (ACCOUNT_NAME IS NOT NULL)) FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER) AS NAMES_OFF,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_REVENUE_MONTH) AS REVENUE_ROWS,
           (SELECT COUNT(DISTINCT CUSTOMER_ID, MONTH_START) FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_REVENUE_MONTH) AS REVENUE_DISTINCT,
           (SELECT ROUND(SUM(BILLED_NET_EUR), 2) FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_REVENUE_MONTH) AS BILLED,
           (SELECT ROUND(SUM(IFF(IS_VAT, 0, AMOUNT_EUR)), 2) FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE WHERE CUSTOMER_ID IS NOT NULL) AS BILL_LINES,
           (SELECT ROUND(SUM(TOPUP_NET_EUR), 2) FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_REVENUE_MONTH) AS TOPUPS,
           (SELECT ROUND(SUM(AMOUNT_NET_EUR), 2) FROM SID_ANALYTICS.SEMANTIC.FCT_TOPUP WHERE CUSTOMER_ID IS NOT NULL) AS TOPUP_ROWS,
           (SELECT AGG(contracts_signed) FROM SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE) AS SV_CONTRACTS,
           (SELECT ROUND(AGG(account_revenue), 2) FROM SID_ANALYTICS.SEMANTIC.SV_REVENUE) AS SV_REVENUE
)
SELECT IFF(COALESCE(k.CONTRACTS = k.SID_CONTRACTS AND k.CONTRACTS_DISTINCT = k.CONTRACTS AND k.BAD_CONTRACTS = 0 AND k.IN_COMMITMENT = k.IN_FORCE
                    AND k.NAMES_OFF = 0 AND k.REVENUE_DISTINCT = k.REVENUE_ROWS AND k.BILLED = k.BILL_LINES AND k.TOPUPS = k.TOPUP_ROWS
                    AND k.SV_CONTRACTS = k.CONTRACTS AND ABS(k.SV_REVENUE - (k.BILLED + k.TOPUPS)) <= 0.05 AND k.CONTRACTS > 0 AND k.IN_FORCE > 0, FALSE),
           'OK (contracts and accounts): ' || k.CONTRACTS || ' contracts as in SID, ' || k.IN_FORCE || ' in commitment at the latest month end, '
             || k.REVENUE_ROWS || ' customer-months of revenue adding up to the bill lines and top-ups, account names on the organisations, the views as the tables',
           'CHECK FAILED (contracts and accounts): contracts ' || COALESCE(k.CONTRACTS::VARCHAR, 'n/a') || ' (' || COALESCE(k.CONTRACTS_DISTINCT::VARCHAR, 'n/a')
             || ' distinct) vs SID ' || COALESCE(k.SID_CONTRACTS::VARCHAR, 'n/a') || ', incomplete ' || COALESCE(k.BAD_CONTRACTS::VARCHAR, 'n/a')
             || '; in commitment ' || COALESCE(k.IN_COMMITMENT::VARCHAR, 'n/a') || ' vs in force ' || COALESCE(k.IN_FORCE::VARCHAR, 'n/a')
             || '; account names off ' || COALESCE(k.NAMES_OFF::VARCHAR, 'n/a') || '; revenue rows ' || COALESCE(k.REVENUE_ROWS::VARCHAR, 'n/a') || ' ('
             || COALESCE(k.REVENUE_DISTINCT::VARCHAR, 'n/a') || ' distinct), billed ' || COALESCE(k.BILLED::VARCHAR, 'n/a') || ' vs ' || COALESCE(k.BILL_LINES::VARCHAR, 'n/a')
             || ', top-ups ' || COALESCE(k.TOPUPS::VARCHAR, 'n/a') || ' vs ' || COALESCE(k.TOPUP_ROWS::VARCHAR, 'n/a') || '; SV contracts '
             || COALESCE(k.SV_CONTRACTS::VARCHAR, 'n/a') || ', SV account revenue ' || COALESCE(k.SV_REVENUE::VARCHAR, 'n/a'))
FROM k;

-- Collections: every issued bill once, with its customer, method and one outcome; every bill
-- payment, dunning case, suspension and write-off of SID once among the collection steps, with
-- the same write-off total as the bills; and SV_REVENUE gives the tables' figures.
WITH k AS (
    SELECT (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION) AS BILLS,
           (SELECT COUNT(DISTINCT BILL_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION) AS BILLS_DISTINCT,
           (SELECT COUNT(*) FROM SID_ANALYTICS.ENGAGED_PARTY.ON_CYCLE_PARTY_BILL) AS SID_BILLS,
           (SELECT COUNT_IF(PAYMENT_METHOD IS NULL OR OUTCOME NOT IN ('Paga no prazo', 'Paga com atraso', 'Em dívida', 'Por vencer', 'Abatida')
                            OR IS_PAID_ON_TIME <> (OUTCOME = 'Paga no prazo') OR (PAID_DATE IS NULL) <> (OUTCOME IN ('Em dívida', 'Por vencer', 'Abatida'))
                            OR (WRITTEN_OFF_DATE IS NULL) <> (OUTCOME <> 'Abatida') OR (WRITTEN_OFF_DATE IS NOT NULL AND NOT HAS_DUNNING_CASE))
            FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION) AS BAD_BILLS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_EVENT) AS EVENTS,
           (SELECT COUNT(DISTINCT EVENT_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_EVENT) AS EVENTS_DISTINCT,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.CUSTOMER_PAYMENT_ITEM WHERE CUSTOMER_BILL_ID IS NOT NULL) + (SELECT COUNT(*) FROM SID_CORE.CUSTOMER.DUNNING_CASE)
             + (SELECT COUNT(*) FROM SID_ANALYTICS.CUSTOMER.DUNNING_CASE_RULE rl JOIN SID_ANALYTICS.MARKET_SALES.DUNNING_RULE dr
                ON dr.DUNNING_RULE_ID = rl.DUNNING_RULE_ID WHERE dr.ID = 'DR-SUSPENSAO')
             + (SELECT COUNT(*) FROM SID_CORE.CUSTOMER.DUNNING_WRITE_OFF) AS SID_EVENTS,
           (SELECT ROUND(SUM(WRITE_OFF_EUR), 2) FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION) AS BILLS_WRITTEN_OFF,
           (SELECT ROUND(SUM(IFF(EVENT_TYPE = 'Abate', AMOUNT_EUR, 0)), 2) FROM SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_EVENT) AS EVENTS_WRITTEN_OFF,
           (SELECT AGG(bills_due) FROM SID_ANALYTICS.SEMANTIC.SV_REVENUE) AS SV_BILLS,
           (SELECT AGG(dunning_cases_opened) FROM SID_ANALYTICS.SEMANTIC.SV_REVENUE) AS SV_DUNNING,
           (SELECT COUNT(*) FROM SID_CORE.CUSTOMER.DUNNING_CASE) AS SID_DUNNING
)
SELECT IFF(COALESCE(k.BILLS = k.SID_BILLS AND k.BILLS_DISTINCT = k.BILLS AND k.BAD_BILLS = 0 AND k.EVENTS = k.SID_EVENTS AND k.EVENTS_DISTINCT = k.EVENTS
                    AND k.BILLS_WRITTEN_OFF = k.EVENTS_WRITTEN_OFF AND k.SV_BILLS = k.BILLS AND k.SV_DUNNING = k.SID_DUNNING AND k.BILLS > 0 AND k.EVENTS > 0, FALSE),
           'OK (collections): ' || k.BILLS || ' bills as in SID, each with one outcome, and ' || k.EVENTS || ' payments, dunning cases, suspensions and write-offs as in SID ('
             || k.EVENTS_WRITTEN_OFF || ' EUR written off), SV_REVENUE as the tables',
           'CHECK FAILED (collections): bills ' || COALESCE(k.BILLS::VARCHAR, 'n/a') || ' (' || COALESCE(k.BILLS_DISTINCT::VARCHAR, 'n/a') || ' distinct) vs SID '
             || COALESCE(k.SID_BILLS::VARCHAR, 'n/a') || ', inconsistent ' || COALESCE(k.BAD_BILLS::VARCHAR, 'n/a') || '; steps ' || COALESCE(k.EVENTS::VARCHAR, 'n/a')
             || ' (' || COALESCE(k.EVENTS_DISTINCT::VARCHAR, 'n/a') || ' distinct) vs SID ' || COALESCE(k.SID_EVENTS::VARCHAR, 'n/a') || '; written off '
             || COALESCE(k.BILLS_WRITTEN_OFF::VARCHAR, 'n/a') || ' vs ' || COALESCE(k.EVENTS_WRITTEN_OFF::VARCHAR, 'n/a') || '; SV bills ' || COALESCE(k.SV_BILLS::VARCHAR, 'n/a')
             || ', SV dunning ' || COALESCE(k.SV_DUNNING::VARCHAR, 'n/a'))
FROM k;

-- Campaigns and loyalty: every campaign contact once, as in SID, and every campaign lead on one
-- of them; every loyalty account and month once, as in SID, the balance never negative and at
-- the latest month equal to the net of every points movement; and SV_SALES gives the figures.
WITH k AS (
    SELECT (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_CONTACT) AS CONTACTS,
           (SELECT COUNT(DISTINCT CONTACT_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_CONTACT) AS CONTACTS_DISTINCT,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.COMMUNICATION_INTERACTION WHERE FLOOR(COMMUNICATION_INTERACTION_ID / 1e13) = 710) AS SID_CONTACTS,
           (SELECT COUNT(DISTINCT LEAD_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_CONTACT) AS LEADS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_LEAD WHERE SOURCE_GROUP = 'Campanha') AS CAMPAIGN_LEADS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_MONTH) AS MEMBER_MONTHS,
           (SELECT COUNT(DISTINCT LOYALTY_ACCOUNT_ID, MONTH_START) FROM SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_MONTH) AS MEMBER_MONTHS_DISTINCT,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.LOYALTY_BALANCE) AS SID_BALANCES,
           (SELECT COUNT_IF(BALANCE_AT_END < 0) FROM SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_MONTH) AS NEGATIVE,
           (SELECT SUM(BALANCE_AT_END) FROM SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_MONTH
            WHERE MONTH_START = (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)) AS LATEST_BALANCE,
           (SELECT SUM(IFF(MOVEMENT_TYPE = 'Ganho', POINTS, -POINTS)) FROM SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_MOVEMENT) AS NET_MOVEMENTS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_MOVEMENT) AS MOVEMENTS,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.LOYALTY_EARN) + (SELECT COUNT(*) FROM SID_CORE.ENGAGED_PARTY.LOYALTY_BURN) AS SID_MOVEMENTS,
           (SELECT AGG(campaign_contact_count) FROM SID_ANALYTICS.SEMANTIC.SV_SALES) AS SV_CONTACTS,
           (SELECT AGG(movement_points) FROM SID_ANALYTICS.SEMANTIC.SV_SALES) AS SV_POINTS,
           (SELECT SUM(POINTS) FROM SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_MOVEMENT) AS POINTS
)
SELECT IFF(COALESCE(k.CONTACTS = k.SID_CONTACTS AND k.CONTACTS_DISTINCT = k.CONTACTS AND k.LEADS = k.CAMPAIGN_LEADS AND k.MEMBER_MONTHS = k.SID_BALANCES
                    AND k.MEMBER_MONTHS_DISTINCT = k.MEMBER_MONTHS AND k.NEGATIVE = 0 AND k.LATEST_BALANCE = k.NET_MOVEMENTS AND k.MOVEMENTS = k.SID_MOVEMENTS
                    AND k.SV_CONTACTS = k.CONTACTS AND k.SV_POINTS = k.POINTS AND k.CONTACTS > 0 AND k.MEMBER_MONTHS > 0, FALSE),
           'OK (campaigns and loyalty): ' || k.CONTACTS || ' campaign contacts and ' || k.MOVEMENTS || ' points movements as in SID, every campaign lead on its contact, '
             || k.MEMBER_MONTHS || ' member-months with balances that add up, SV_SALES as the tables',
           'CHECK FAILED (campaigns and loyalty): contacts ' || COALESCE(k.CONTACTS::VARCHAR, 'n/a') || ' (' || COALESCE(k.CONTACTS_DISTINCT::VARCHAR, 'n/a')
             || ' distinct) vs SID ' || COALESCE(k.SID_CONTACTS::VARCHAR, 'n/a') || ', leads ' || COALESCE(k.LEADS::VARCHAR, 'n/a') || ' of '
             || COALESCE(k.CAMPAIGN_LEADS::VARCHAR, 'n/a') || '; member-months ' || COALESCE(k.MEMBER_MONTHS::VARCHAR, 'n/a') || ' (' || COALESCE(k.MEMBER_MONTHS_DISTINCT::VARCHAR, 'n/a')
             || ' distinct) vs SID ' || COALESCE(k.SID_BALANCES::VARCHAR, 'n/a') || ', negative ' || COALESCE(k.NEGATIVE::VARCHAR, 'n/a') || ', latest balance '
             || COALESCE(k.LATEST_BALANCE::VARCHAR, 'n/a') || ' vs movements ' || COALESCE(k.NET_MOVEMENTS::VARCHAR, 'n/a') || '; movements ' || COALESCE(k.MOVEMENTS::VARCHAR, 'n/a')
             || ' vs SID ' || COALESCE(k.SID_MOVEMENTS::VARCHAR, 'n/a') || '; SV contacts ' || COALESCE(k.SV_CONTACTS::VARCHAR, 'n/a') || ', points ' || COALESCE(k.SV_POINTS::VARCHAR, 'n/a'))
FROM k;

-- Partners: every partner and supplier once; every commission once, as in SID, on a completed
-- order with its dealer; every settlement and line once, as in SID, each settlement's net equal to
-- its receivable, payable and VAT lines; and SV_PARTNERS gives the tables' figures.
WITH k AS (
    SELECT (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.DIM_PARTNER) AS PARTNERS,
           (SELECT COUNT(*) FROM SID_CORE.ENGAGED_PARTY.PARTNER) + (SELECT COUNT(*) FROM SID_CORE.ENGAGED_PARTY.SUPPLIER) AS SID_PARTNERS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_COMMISSION) AS COMMISSIONS,
           (SELECT COUNT(DISTINCT COMMISSION_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_COMMISSION) AS COMMISSIONS_DISTINCT,
           (SELECT COUNT(*) FROM SID_CORE.MARKET_SALES.SALES_COMMISSION) AS SID_COMMISSIONS,
           (SELECT COUNT_IF(c.COMMISSION_DATE IS NULL OR c.AMOUNT_EUR IS NULL OR c.IS_CLAWBACK <> (c.AMOUNT_EUR < 0) OR p.PARTNER_ID IS NULL
                            OR p.PARTNER_TYPE NOT IN ('Agente autorizado', 'Empresa de venda porta a porta'))
            FROM SID_ANALYTICS.SEMANTIC.FCT_COMMISSION c LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_PARTNER p ON p.PARTNER_ID = c.PARTNER_ID) AS BAD_COMMISSIONS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT) AS SETTLEMENTS,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.PARTY_SETTLEMENT) AS SID_SETTLEMENTS,
           (SELECT COUNT_IF(ABS(NET_EUR - (RECEIVABLE_EUR + PAYABLE_EUR + VAT_EUR)) > 0.01 OR SERVICE_MONTH IS NULL) FROM SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT) AS BAD_SETTLEMENTS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT_LINE) AS LINES,
           (SELECT COUNT(*) FROM SID_CORE.ENGAGED_PARTY.APPLIED_PARTY_BILLING_RATE) AS SID_LINES,
           (SELECT ROUND(SUM(NET_EUR), 2) FROM SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT) AS NET,
           (SELECT ROUND(AGG(net_settlement_eur), 2) FROM SID_ANALYTICS.SEMANTIC.SV_PARTNERS) AS SV_NET,
           (SELECT ROUND(SUM(AMOUNT_EUR), 2) FROM SID_ANALYTICS.SEMANTIC.FCT_COMMISSION) AS COMMISSION_EUR,
           (SELECT ROUND(AGG(net_commissions), 2) FROM SID_ANALYTICS.SEMANTIC.SV_PARTNERS) AS SV_COMMISSION_EUR
)
SELECT IFF(COALESCE(k.PARTNERS = k.SID_PARTNERS AND k.COMMISSIONS = k.SID_COMMISSIONS AND k.COMMISSIONS_DISTINCT = k.COMMISSIONS AND k.BAD_COMMISSIONS = 0
                    AND k.SETTLEMENTS = k.SID_SETTLEMENTS AND k.BAD_SETTLEMENTS = 0 AND k.LINES = k.SID_LINES AND k.SV_NET = k.NET
                    AND k.SV_COMMISSION_EUR = k.COMMISSION_EUR AND k.COMMISSIONS > 0 AND k.SETTLEMENTS > 0, FALSE),
           'OK (partners): ' || k.PARTNERS || ' partners and suppliers, ' || k.COMMISSIONS || ' commissions and clawbacks on dealer orders, ' || k.SETTLEMENTS
             || ' settlements with ' || k.LINES || ' lines as in SID, each net equal to its lines, SV_PARTNERS as the tables',
           'CHECK FAILED (partners): partners ' || COALESCE(k.PARTNERS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_PARTNERS::VARCHAR, 'n/a') || '; commissions '
             || COALESCE(k.COMMISSIONS::VARCHAR, 'n/a') || ' (' || COALESCE(k.COMMISSIONS_DISTINCT::VARCHAR, 'n/a') || ' distinct) vs SID ' || COALESCE(k.SID_COMMISSIONS::VARCHAR, 'n/a')
             || ', incomplete ' || COALESCE(k.BAD_COMMISSIONS::VARCHAR, 'n/a') || '; settlements ' || COALESCE(k.SETTLEMENTS::VARCHAR, 'n/a') || ' vs SID '
             || COALESCE(k.SID_SETTLEMENTS::VARCHAR, 'n/a') || ', off ' || COALESCE(k.BAD_SETTLEMENTS::VARCHAR, 'n/a') || '; lines ' || COALESCE(k.LINES::VARCHAR, 'n/a')
             || ' vs SID ' || COALESCE(k.SID_LINES::VARCHAR, 'n/a') || '; SV net ' || COALESCE(k.SV_NET::VARCHAR, 'n/a') || ' vs ' || COALESCE(k.NET::VARCHAR, 'n/a')
             || ', SV commissions ' || COALESCE(k.SV_COMMISSION_EUR::VARCHAR, 'n/a') || ' vs ' || COALESCE(k.COMMISSION_EUR::VARCHAR, 'n/a'))
FROM k;

-- Semantic views: the metrics return the same figures as the tables they are built on.
WITH sv_base AS (
    SELECT AGG(active_customers) AS CUSTOMERS, AGG(active_mobile_sims) AS SIMS FROM SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE
), sv_revenue AS (
    SELECT AGG(net_billed_revenue) AS NET_EUR, AGG(prepaid_revenue) AS PREPAID_EUR FROM SID_ANALYTICS.SEMANTIC.SV_REVENUE
), sv_sales AS (
    SELECT AGG(lead_count) AS LEADS, AGG(opportunity_count) AS OPPS, AGG(quote_count) AS QUOTES, AGG(won_mrr_eur) AS WON_EUR
    FROM SID_ANALYTICS.SEMANTIC.SV_SALES
), sv_digital AS (
    SELECT AGG(customers_with_account) AS WITH_ACCOUNT, AGG(session_count) AS SESSIONS, AGG(chat_count) AS CHATS, AGG(electronic_bills) AS EBILLS
    FROM SID_ANALYTICS.SEMANTIC.SV_DIGITAL
), sv_network AS (
    SELECT AGG(sites_with_5g) AS SITES_5G, AGG(cell_day_count) AS CELL_DAYS, AGG(cut_cable_count) AS CUT_CABLES, AGG(cable_km) AS CABLE_KM,
           AGG(fixed_lines_with_ipv6) AS V6_LINES, AGG(mobile_lines_ipv4v6) AS MOBILE_V6, AGG(backhaul_link_days) AS BH_DAYS,
           AGG(mobile_data_tb) AS MOBILE_TB
    FROM SID_ANALYTICS.SEMANTIC.SV_NETWORK
), sv_care AS (
    SELECT AGG(contact_count) AS CONTACTS, AGG(offered_calls) AS OFFERED, AGG(agent_headcount) AS AGENTS, AGG(invoiced_net) AS BPO_EUR
    FROM SID_ANALYTICS.SEMANTIC.SV_CARE
), sv_assurance AS (
    SELECT AGG(sla_month_count) AS SLA_MONTHS, AGG(sla_breaches) AS BREACHES, AGG(crossing_count) AS CROSSINGS, AGG(intent_count) AS INTENTS,
           AGG(report_count) AS REPORTS, AGG(condition_count) AS CONDITIONS, AGG(credited_eur) AS CREDITED_EUR
    FROM SID_ANALYTICS.SEMANTIC.SV_ASSURANCE
), t AS (
    SELECT (SELECT COUNT_IF(IS_ACTIVE_AT_END) FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH
            WHERE MONTH_START = (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)) AS CUSTOMERS,
           (SELECT COUNT_IF(IS_ACTIVE_AT_END AND ACCESS_TYPE_CODE = 'MOBILE' AND NOT IS_M2M) FROM SID_ANALYTICS.SEMANTIC.FCT_ACCESS_MONTH
            WHERE MONTH_START = (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)) AS SIMS,
           (SELECT SUM(IFF(IS_VAT, 0, AMOUNT_EUR)) FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE) AS NET_EUR,
           (SELECT SUM(AMOUNT_NET_EUR) FROM SID_ANALYTICS.SEMANTIC.FCT_TOPUP) AS PREPAID_EUR,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_LEAD) AS LEADS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_OPPORTUNITY) AS OPPS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_QUOTE) AS QUOTES,
           (SELECT SUM(IFF(STATUS = 'Ganha', MRR_EUR, 0)) FROM SID_ANALYTICS.SEMANTIC.FCT_OPPORTUNITY) AS WON_EUR,
           (SELECT COUNT_IF(IS_ACTIVE_AT_END AND HAS_ACCOUNT) FROM SID_ANALYTICS.SEMANTIC.FCT_DIGITAL_CUSTOMER_MONTH
            WHERE MONTH_START = (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)) AS WITH_ACCOUNT,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_SESSION) AS SESSIONS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CHAT) AS CHATS,
           (SELECT COUNT_IF(IS_ELECTRONIC) FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_DELIVERY) AS EBILLS,
           (SELECT COUNT_IF(IS_ON_AIR AND HAS_5G) FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_MONTH
            WHERE MONTH_START = (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)) AS SITES_5G,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CELL_DAY) AS CELL_DAYS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CABLE_CUT) AS CUT_CABLES,
           (SELECT SUM(LENGTH_M) / 1000 FROM SID_ANALYTICS.SEMANTIC.FCT_FIBRE_CABLE) AS CABLE_KM,
           (SELECT SUM(LINES_WITH_IPV6) FROM SID_ANALYTICS.SEMANTIC.FCT_FIXED_IP_MONTH
            WHERE MONTH_START = (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)) AS V6_LINES,
           (SELECT SUM(IFF(PDN_TYPE = 'IPv4v6', MOBILE_LINES, 0)) FROM SID_ANALYTICS.SEMANTIC.FCT_MOBILE_IP_MONTH
            WHERE MONTH_START = (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)) AS MOBILE_V6,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_DAY) AS BH_DAYS,
           (SELECT SUM(DATA_GB) / 1024 FROM SID_ANALYTICS.SEMANTIC.FCT_MOBILE_USAGE_MONTH) AS MOBILE_TB,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT) AS CONTACTS,
           (SELECT SUM(CALLS_OFFERED) FROM SID_ANALYTICS.SEMANTIC.FCT_QUEUE_INTERVAL) AS OFFERED,
           (SELECT COUNT_IF(IS_EMPLOYED AND ROLE = 'Assistente') FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_STAFF_DAY
            WHERE STAFF_DAY = (SELECT MAX(DAY) FROM SID_ANALYTICS.SEMANTIC.DIM_CARE_DAY)) AS AGENTS,
           (SELECT SUM(NET_EUR) FROM SID_ANALYTICS.SEMANTIC.FCT_OUTSOURCER_INVOICE) AS BPO_EUR,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_SLA_MONTH) AS SLA_MONTHS,
           (SELECT COUNT_IF(IS_BREACH) FROM SID_ANALYTICS.SEMANTIC.FCT_SLA_MONTH) AS BREACHES,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_THRESHOLD_CROSSING) AS CROSSINGS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.DIM_INTENT) AS INTENTS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_INTENT_REPORT) AS REPORTS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_INTENT_CONDITION) AS CONDITIONS,
           (SELECT SUM(AMOUNT_EUR) FROM SID_ANALYTICS.SEMANTIC.FCT_SERVICE_CREDIT) AS CREDITED_EUR
)
SELECT IFF(COALESCE(b.CUSTOMERS = t.CUSTOMERS AND b.SIMS = t.SIMS AND ABS(r.NET_EUR - t.NET_EUR) <= 0.01 AND ABS(r.PREPAID_EUR - t.PREPAID_EUR) <= 0.01
                    AND s.LEADS = t.LEADS AND s.OPPS = t.OPPS AND s.QUOTES = t.QUOTES AND ABS(s.WON_EUR - t.WON_EUR) <= 0.01
                    AND d.WITH_ACCOUNT = t.WITH_ACCOUNT AND d.SESSIONS = t.SESSIONS AND d.CHATS = t.CHATS AND d.EBILLS = t.EBILLS
                    AND n.SITES_5G = t.SITES_5G AND n.CELL_DAYS = t.CELL_DAYS AND n.CUT_CABLES = t.CUT_CABLES AND ABS(n.CABLE_KM - t.CABLE_KM) <= 0.001
                    AND n.V6_LINES = t.V6_LINES AND t.SITES_5G > 0 AND t.CELL_DAYS > 0 AND t.CUT_CABLES > 0 AND t.V6_LINES > 0
                    AND n.MOBILE_V6 = t.MOBILE_V6 AND n.BH_DAYS = t.BH_DAYS AND ABS(n.MOBILE_TB - t.MOBILE_TB) <= 0.001
                    AND t.MOBILE_V6 > 0 AND t.BH_DAYS > 0 AND t.MOBILE_TB > 0
                    AND c.CONTACTS = t.CONTACTS AND c.OFFERED = t.OFFERED AND c.AGENTS = t.AGENTS AND ABS(c.BPO_EUR - t.BPO_EUR) <= 0.01
                    AND t.CONTACTS > 0 AND t.OFFERED > 0 AND t.AGENTS > 0 AND t.BPO_EUR > 0
                    AND a.SLA_MONTHS = t.SLA_MONTHS AND a.BREACHES = t.BREACHES AND a.CROSSINGS = t.CROSSINGS AND a.INTENTS = t.INTENTS
                    AND a.REPORTS = t.REPORTS AND a.CONDITIONS = t.CONDITIONS AND ABS(a.CREDITED_EUR - t.CREDITED_EUR) <= 0.01
                    AND t.SLA_MONTHS > 0 AND t.BREACHES > 0 AND t.CROSSINGS > 0 AND t.INTENTS > 0 AND t.CONDITIONS > 0 AND t.CREDITED_EUR > 0
                    AND t.CUSTOMERS > 0 AND t.SIMS > 0 AND t.NET_EUR <> 0 AND t.PREPAID_EUR > 0 AND t.LEADS > 0 AND t.OPPS > 0
                    AND t.WITH_ACCOUNT > 0 AND t.SESSIONS > 0 AND t.CHATS > 0 AND t.EBILLS > 0, FALSE),
           'OK (semantic views): ' || b.CUSTOMERS || ' customers, ' || b.SIMS || ' mobile SIMs, ' || ROUND(r.NET_EUR / 1e6, 1) || ' M EUR billed net, '
             || ROUND(r.PREPAID_EUR / 1e6, 1) || ' M EUR prepaid net, ' || s.LEADS || ' leads, ' || s.OPPS || ' opportunities, ' || s.QUOTES || ' quotes, '
             || d.WITH_ACCOUNT || ' customers with an account, ' || d.SESSIONS || ' sessions, ' || d.CHATS || ' chats, ' || d.EBILLS || ' e-invoices, '
             || n.SITES_5G || ' sites with 5G, ' || n.CELL_DAYS || ' cell-days, ' || n.CUT_CABLES || ' cables cut, ' || ROUND(n.CABLE_KM) || ' km of fibre cable, '
             || n.V6_LINES || ' lines with IPv6, ' || n.MOBILE_V6 || ' mobile lines on IPv4v6, ' || n.BH_DAYS || ' backhaul link-days, '
             || ROUND(n.MOBILE_TB) || ' TB of mobile data, ' || c.CONTACTS || ' customer contacts, ' || c.OFFERED || ' calls offered, '
             || c.AGENTS || ' agents now, ' || ROUND(c.BPO_EUR / 1e6, 2) || ' M EUR invoiced by the outsourcer, ' || a.SLA_MONTHS || ' SLA months ('
             || a.BREACHES || ' breached), ' || a.CROSSINGS || ' threshold crossings, ' || a.INTENTS || ' intents with ' || a.REPORTS || ' reports and '
             || a.CONDITIONS || ' conditions, ' || ROUND(a.CREDITED_EUR / 1e6, 2) || ' M EUR of service credits',
           'CHECK FAILED (semantic views): customers ' || COALESCE(b.CUSTOMERS::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.CUSTOMERS::VARCHAR, 'n/a')
             || ', SIMs ' || COALESCE(b.SIMS::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.SIMS::VARCHAR, 'n/a')
             || ', net billed EUR ' || COALESCE(ROUND(r.NET_EUR, 2)::VARCHAR, 'n/a') || ' vs ' || COALESCE(ROUND(t.NET_EUR, 2)::VARCHAR, 'n/a')
             || ', prepaid EUR ' || COALESCE(ROUND(r.PREPAID_EUR, 2)::VARCHAR, 'n/a') || ' vs ' || COALESCE(ROUND(t.PREPAID_EUR, 2)::VARCHAR, 'n/a')
             || ', leads ' || COALESCE(s.LEADS::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.LEADS::VARCHAR, 'n/a')
             || ', opportunities ' || COALESCE(s.OPPS::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.OPPS::VARCHAR, 'n/a')
             || ', quotes ' || COALESCE(s.QUOTES::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.QUOTES::VARCHAR, 'n/a')
             || ', won EUR ' || COALESCE(ROUND(s.WON_EUR, 2)::VARCHAR, 'n/a') || ' vs ' || COALESCE(ROUND(t.WON_EUR, 2)::VARCHAR, 'n/a')
             || ', customers with an account ' || COALESCE(d.WITH_ACCOUNT::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.WITH_ACCOUNT::VARCHAR, 'n/a')
             || ', sessions ' || COALESCE(d.SESSIONS::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.SESSIONS::VARCHAR, 'n/a')
             || ', chats ' || COALESCE(d.CHATS::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.CHATS::VARCHAR, 'n/a')
             || ', e-invoices ' || COALESCE(d.EBILLS::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.EBILLS::VARCHAR, 'n/a')
             || ', sites with 5G ' || COALESCE(n.SITES_5G::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.SITES_5G::VARCHAR, 'n/a')
             || ', cell-days ' || COALESCE(n.CELL_DAYS::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.CELL_DAYS::VARCHAR, 'n/a')
             || ', cables cut ' || COALESCE(n.CUT_CABLES::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.CUT_CABLES::VARCHAR, 'n/a')
             || ', km of cable ' || COALESCE(ROUND(n.CABLE_KM, 3)::VARCHAR, 'n/a') || ' vs ' || COALESCE(ROUND(t.CABLE_KM, 3)::VARCHAR, 'n/a')
             || ', lines with IPv6 ' || COALESCE(n.V6_LINES::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.V6_LINES::VARCHAR, 'n/a')
             || ', mobile lines on IPv4v6 ' || COALESCE(n.MOBILE_V6::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.MOBILE_V6::VARCHAR, 'n/a')
             || ', backhaul link-days ' || COALESCE(n.BH_DAYS::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.BH_DAYS::VARCHAR, 'n/a')
             || ', mobile TB ' || COALESCE(ROUND(n.MOBILE_TB, 3)::VARCHAR, 'n/a') || ' vs ' || COALESCE(ROUND(t.MOBILE_TB, 3)::VARCHAR, 'n/a')
             || ', contacts ' || COALESCE(c.CONTACTS::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.CONTACTS::VARCHAR, 'n/a')
             || ', calls offered ' || COALESCE(c.OFFERED::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.OFFERED::VARCHAR, 'n/a')
             || ', agents now ' || COALESCE(c.AGENTS::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.AGENTS::VARCHAR, 'n/a')
             || ', outsourcer EUR ' || COALESCE(ROUND(c.BPO_EUR, 2)::VARCHAR, 'n/a') || ' vs ' || COALESCE(ROUND(t.BPO_EUR, 2)::VARCHAR, 'n/a')
             || ', SLA months ' || COALESCE(a.SLA_MONTHS::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.SLA_MONTHS::VARCHAR, 'n/a')
             || ', SLA breaches ' || COALESCE(a.BREACHES::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.BREACHES::VARCHAR, 'n/a')
             || ', crossings ' || COALESCE(a.CROSSINGS::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.CROSSINGS::VARCHAR, 'n/a')
             || ', intents ' || COALESCE(a.INTENTS::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.INTENTS::VARCHAR, 'n/a')
             || ', intent reports ' || COALESCE(a.REPORTS::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.REPORTS::VARCHAR, 'n/a')
             || ', conditions ' || COALESCE(a.CONDITIONS::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.CONDITIONS::VARCHAR, 'n/a')
             || ', credits EUR ' || COALESCE(ROUND(a.CREDITED_EUR, 2)::VARCHAR, 'n/a') || ' vs ' || COALESCE(ROUND(t.CREDITED_EUR, 2)::VARCHAR, 'n/a'))
FROM sv_base b, sv_revenue r, sv_sales s, sv_digital d, sv_network n, sv_care c, sv_assurance a, t;

-- Plan and security: one plan row per month the plans set, every target there and in range, and
-- the views' plan metrics give the table's figures (a month-end target at the year's last month);
-- every security incident that is not a fraud case once, as in SID, an impact tier exactly for the
-- losses of network integrity and each of those notified to ANACOM, a deadline for every
-- notification, open exactly when it has no closing time; and SV_RISK's metrics give the table's.
WITH k AS (
    SELECT (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_PLAN_MONTH) AS PLAN_MONTHS,
           (SELECT COUNT(DISTINCT g.METRIC_MEASURE_GROUP_ID) FROM SID_CORE.COMMON.METRIC_MEASURE mm
            JOIN SID_CORE.COMMON.METRIC_DEF_MEASURE dm ON dm.METRIC_DEF_MEASURE_ID = mm.METRIC_DEF_MEASURE_ID
            JOIN SID_CORE.COMMON.METRIC_DEFINITION md ON md.METRIC_DEFINITION_ID = dm.METRIC_DEFINITION_ID AND md.ID LIKE 'KPI-EMP-%'
            JOIN SID_CORE.COMMON.METRIC_MEASURE_GROUP g ON g.METRIC_MEASURE_GROUP_ID = mm.METRIC_MEASURE_GROUP_ID) AS SID_PLAN_MONTHS,
           (SELECT COUNT_IF(NOT COALESCE(RETAIL_REVENUE_TARGET > 0 AND ACTIVE_CUSTOMERS_TARGET > 0 AND CUSTOMERS_ACQUIRED_TARGET > 0
                                         AND CUSTOMERS_CHURNED_TARGET > 0 AND MOBILE_SIMS_TARGET > 0 AND FIXED_BROADBAND_TARGET > 0
                                         AND SERVICE_LEVEL_60S_TARGET BETWEEN 0.5 AND 1 AND CELL_AVAILABILITY_TARGET BETWEEN 90 AND 100
                                         AND COMPLAINTS_TARGET > 0, FALSE))
            FROM SID_ANALYTICS.SEMANTIC.FCT_PLAN_MONTH) AS BAD_TARGETS,
           (SELECT SUM(RETAIL_REVENUE_TARGET) FROM SID_ANALYTICS.SEMANTIC.FCT_PLAN_MONTH WHERE PLAN_YEAR = 2025) AS PLAN_REVENUE,
           (SELECT AGG(retail_revenue_plan) FROM SID_ANALYTICS.SEMANTIC.SV_REVENUE WHERE year = 2025) AS SV_PLAN_REVENUE,
           (SELECT ACTIVE_CUSTOMERS_TARGET FROM SID_ANALYTICS.SEMANTIC.FCT_PLAN_MONTH WHERE MONTH_START = '2025-12-01') AS PLAN_CUSTOMERS,
           (SELECT AGG(active_customers_plan) FROM SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE WHERE year = 2025) AS SV_PLAN_CUSTOMERS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_SECURITY_INCIDENT) AS INCIDENTS,
           (SELECT COUNT(DISTINCT INCIDENT_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_SECURITY_INCIDENT) AS INCIDENTS_DISTINCT,
           (SELECT COUNT(DISTINCT p.SECURITY_INCIDENT_ID) FROM SID_CORE.COMMON.SECURITY_EVENT_IS_PART_OF p
            JOIN SID_CORE.COMMON.ROOT_ENTITY re ON re.ROOT_ENTITY_ID = p.SECURITY_EVENT_ID
            WHERE re.DESCRIPTION IN ('REDE', 'DDOS', 'PHISHING', 'ACESSO_INDEVIDO', 'DADOS_PESSOAIS')) AS SID_INCIDENTS,
           (SELECT COUNT_IF((CATEGORY_CODE = 'REDE') <> (IMPACT_TIER IS NOT NULL) OR (CATEGORY_CODE = 'REDE' AND NOTIFIED_TO IS DISTINCT FROM 'ANACOM')
                            OR (NOTIFIED_TO IS NOT NULL) <> (NOTIFICATION_DEADLINE_HOURS IS NOT NULL) OR HOURS_TO_NOTIFY < 0
                            OR IS_OPEN <> (CLOSED_TS IS NULL) OR DAYS_TO_CLOSE < 0 OR DETECTED_MONTH IS NULL)
            FROM SID_ANALYTICS.SEMANTIC.FCT_SECURITY_INCIDENT) AS BAD_INCIDENTS,
           (SELECT AGG(security_incident_count) FROM SID_ANALYTICS.SEMANTIC.SV_RISK) AS SV_INCIDENTS
)
SELECT IFF(COALESCE(k.PLAN_MONTHS = k.SID_PLAN_MONTHS AND k.PLAN_MONTHS > 0 AND k.BAD_TARGETS = 0
                    AND ABS(k.SV_PLAN_REVENUE - k.PLAN_REVENUE) < 0.01 AND k.SV_PLAN_CUSTOMERS = k.PLAN_CUSTOMERS
                    AND k.INCIDENTS = k.SID_INCIDENTS AND k.INCIDENTS_DISTINCT = k.INCIDENTS AND k.BAD_INCIDENTS = 0
                    AND k.SV_INCIDENTS = k.INCIDENTS AND k.INCIDENTS > 0, FALSE),
           'OK (plan and security): ' || k.PLAN_MONTHS || ' plan months as in SID, the plan metrics as the table; ' || k.INCIDENTS
             || ' security incidents as in SID, SV_RISK as the table',
           'CHECK FAILED (plan and security): plan months ' || COALESCE(k.PLAN_MONTHS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_PLAN_MONTHS::VARCHAR, 'n/a')
             || ', targets missing or out of range ' || COALESCE(k.BAD_TARGETS::VARCHAR, 'n/a') || ', 2025 revenue plan ' || COALESCE(k.SV_PLAN_REVENUE::VARCHAR, 'n/a')
             || ' vs ' || COALESCE(k.PLAN_REVENUE::VARCHAR, 'n/a') || ', December 2025 customer plan ' || COALESCE(k.SV_PLAN_CUSTOMERS::VARCHAR, 'n/a') || ' vs '
             || COALESCE(k.PLAN_CUSTOMERS::VARCHAR, 'n/a') || '; incidents ' || COALESCE(k.INCIDENTS::VARCHAR, 'n/a') || ' (' || COALESCE(k.INCIDENTS_DISTINCT::VARCHAR, 'n/a')
             || ' distinct) vs SID ' || COALESCE(k.SID_INCIDENTS::VARCHAR, 'n/a') || ', inconsistent ' || COALESCE(k.BAD_INCIDENTS::VARCHAR, 'n/a')
             || ', SV_RISK ' || COALESCE(k.SV_INCIDENTS::VARCHAR, 'n/a'))
FROM k;

-- Stock and resources: every stock count, restock request, shipment and device once, as in SID,
-- each consistent with its status; at every month end one SIM card in service per mobile line,
-- one router per fixed internet line and one box per TV service; the numbers in use at the latest
-- month end are those SID has in use; and the views give the tables' figures.
WITH acc AS (
    SELECT MONTH_START, COUNT_IF(IS_ACTIVE_AT_END AND ACCESS_TYPE_CODE = 'MOBILE') AS SIMS,
           COUNT_IF(IS_ACTIVE_AT_END AND ACCESS_TYPE_CODE = 'BROADBAND') AS BB, COUNT_IF(IS_ACTIVE_AT_END AND ACCESS_TYPE_CODE = 'TV') AS TV
    FROM SID_ANALYTICS.SEMANTIC.FCT_ACCESS_MONTH GROUP BY 1
), dev AS (
    SELECT MONTH_START, SUM(IFF(DEVICE_TYPE_CODE = 'SIM', IN_SERVICE_AT_END, 0)) AS SIMS,
           SUM(IFF(DEVICE_TYPE_CODE IN ('ONT_ROUTER', 'ROUTER_DSL'), IN_SERVICE_AT_END, 0)) AS ROUTERS,
           SUM(IFF(DEVICE_TYPE_CODE = 'TV_BOX', IN_SERVICE_AT_END, 0)) AS BOXES
    FROM SID_ANALYTICS.SEMANTIC.FCT_DEVICE_MONTH GROUP BY 1
), k AS (
    SELECT (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_STOCK_LEVEL) AS LEVELS,
           (SELECT COUNT(DISTINCT STOCK_LEVEL_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_STOCK_LEVEL) AS LEVELS_DISTINCT,
           (SELECT COUNT(*) FROM SID_CORE.PRODUCT.STOCK_ITEM_STOCK_LEVEL) AS SID_LEVELS,
           (SELECT COUNT_IF(IS_OUT_OF_STOCK <> (STATUS = 'Esgotado') OR IS_BELOW_REORDER_LEVEL <> (STATUS <> 'Disponível') OR QUANTITY < 0)
            FROM SID_ANALYTICS.SEMANTIC.FCT_STOCK_LEVEL) AS BAD_LEVELS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_STOCK_REQUEST) AS REQUESTS,
           (SELECT COUNT(DISTINCT REQUEST_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_STOCK_REQUEST) AS REQUESTS_DISTINCT,
           (SELECT COUNT(*) FROM SID_CORE.PRODUCT.STOCK_ITEM_REQUEST) AS SID_REQUESTS,
           (SELECT COUNT_IF(IS_OPEN <> (STATUS = 'Em curso') OR DAYS_TO_FULFIL < 0) FROM SID_ANALYTICS.SEMANTIC.FCT_STOCK_REQUEST) AS BAD_REQUESTS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_SHIPMENT) AS SHIPMENTS,
           (SELECT COUNT(DISTINCT SHIPMENT_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_SHIPMENT) AS SHIPMENTS_DISTINCT,
           (SELECT COUNT(*) FROM SID_CORE.PRODUCT.STOCK_ITEM_SHIPMENT WHERE REQUEST_TYPE LIKE 'Envio por transportadora%') AS SID_SHIPMENTS,
           (SELECT COUNT_IF(ACCEPTED_TS IS NULL OR ITEMS = 0 OR DELIVERED_TS < ACCEPTED_TS OR IS_DELIVERED <> (DELIVERED_TS IS NOT NULL))
            FROM SID_ANALYTICS.SEMANTIC.FCT_SHIPMENT) AS BAD_SHIPMENTS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_DEVICE) AS DEVICES,
           (SELECT COUNT(DISTINCT DEVICE_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_DEVICE) AS DEVICES_DISTINCT,
           (SELECT COUNT(*) FROM SID_CORE.RESOURCE.PHYSICAL_DEVICE) AS SID_DEVICES,
           (SELECT COUNT_IF(IS_IN_SERVICE <> (IN_SERVICE_UNTIL IS NULL) OR IN_SERVICE_UNTIL < IN_SERVICE_FROM) FROM SID_ANALYTICS.SEMANTIC.FCT_DEVICE) AS BAD_DEVICES,
           (SELECT COUNT(*) FROM acc LEFT JOIN dev ON dev.MONTH_START = acc.MONTH_START
            WHERE dev.MONTH_START IS NULL OR acc.SIMS <> dev.SIMS OR acc.BB <> dev.ROUTERS OR acc.TV <> dev.BOXES) AS DEVICE_MONTHS_OFF,
           (SELECT COUNT(*) FROM acc) AS ACCESS_MONTHS,
           (SELECT SUM(IN_USE_AT_END) FROM SID_ANALYTICS.SEMANTIC.FCT_NUMBER_MONTH
            WHERE MONTH_START = (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)) AS NUMBERS_IN_USE,
           (SELECT COUNT_IF(LR_STATUS = 1) FROM SID_ANALYTICS.RESOURCE.RESOURCE_NUMBER) AS SID_NUMBERS_IN_USE,
           (SELECT COUNT_IF(IS_OUT_OF_STOCK) FROM SID_ANALYTICS.SEMANTIC.FCT_STOCK_LEVEL WHERE MONTH_START = '2026-10-01') AS STOCKOUTS,
           (SELECT AGG(stockouts) FROM SID_ANALYTICS.SEMANTIC.SV_DELIVERY WHERE month = '2026-10-01') AS SV_STOCKOUTS,
           (SELECT AGG(shipment_count) FROM SID_ANALYTICS.SEMANTIC.SV_DELIVERY) AS SV_SHIPMENTS,
           (SELECT COUNT_IF(IS_IN_SERVICE) FROM SID_ANALYTICS.SEMANTIC.FCT_DEVICE) AS IN_SERVICE,
           (SELECT AGG(devices_in_service) FROM SID_ANALYTICS.SEMANTIC.SV_NETWORK) AS SV_IN_SERVICE
)
SELECT IFF(COALESCE(k.LEVELS = k.SID_LEVELS AND k.LEVELS_DISTINCT = k.LEVELS AND k.BAD_LEVELS = 0 AND k.REQUESTS = k.SID_REQUESTS
                    AND k.REQUESTS_DISTINCT = k.REQUESTS AND k.BAD_REQUESTS = 0 AND k.SHIPMENTS = k.SID_SHIPMENTS AND k.SHIPMENTS_DISTINCT = k.SHIPMENTS
                    AND k.BAD_SHIPMENTS = 0 AND k.DEVICES = k.SID_DEVICES AND k.DEVICES_DISTINCT = k.DEVICES AND k.BAD_DEVICES = 0
                    AND k.DEVICE_MONTHS_OFF = 0 AND k.ACCESS_MONTHS > 0 AND k.NUMBERS_IN_USE = k.SID_NUMBERS_IN_USE AND k.SV_STOCKOUTS = k.STOCKOUTS
                    AND k.SV_SHIPMENTS = k.SHIPMENTS AND k.SV_IN_SERVICE = k.IN_SERVICE AND k.LEVELS > 0 AND k.SHIPMENTS > 0 AND k.DEVICES > 0, FALSE),
           'OK (stock and resources): ' || k.LEVELS || ' stock counts, ' || k.REQUESTS || ' restock requests, ' || k.SHIPMENTS || ' shipments and '
             || k.DEVICES || ' devices as in SID; one SIM, router or box per line at every month end; ' || k.NUMBERS_IN_USE || ' numbers in use as in SID',
           'CHECK FAILED (stock and resources): stock counts ' || COALESCE(k.LEVELS::VARCHAR, 'n/a') || ' (' || COALESCE(k.LEVELS_DISTINCT::VARCHAR, 'n/a')
             || ' distinct) vs SID ' || COALESCE(k.SID_LEVELS::VARCHAR, 'n/a') || ', inconsistent ' || COALESCE(k.BAD_LEVELS::VARCHAR, 'n/a')
             || '; requests ' || COALESCE(k.REQUESTS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_REQUESTS::VARCHAR, 'n/a') || ', inconsistent '
             || COALESCE(k.BAD_REQUESTS::VARCHAR, 'n/a') || '; shipments ' || COALESCE(k.SHIPMENTS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_SHIPMENTS::VARCHAR, 'n/a')
             || ', inconsistent ' || COALESCE(k.BAD_SHIPMENTS::VARCHAR, 'n/a') || '; devices ' || COALESCE(k.DEVICES::VARCHAR, 'n/a') || ' vs SID '
             || COALESCE(k.SID_DEVICES::VARCHAR, 'n/a') || ', inconsistent ' || COALESCE(k.BAD_DEVICES::VARCHAR, 'n/a') || ', month ends off the accesses '
             || COALESCE(k.DEVICE_MONTHS_OFF::VARCHAR, 'n/a') || '; numbers in use ' || COALESCE(k.NUMBERS_IN_USE::VARCHAR, 'n/a') || ' vs SID '
             || COALESCE(k.SID_NUMBERS_IN_USE::VARCHAR, 'n/a') || '; views: stock-outs ' || COALESCE(k.SV_STOCKOUTS::VARCHAR, 'n/a') || ' vs '
             || COALESCE(k.STOCKOUTS::VARCHAR, 'n/a') || ', shipments ' || COALESCE(k.SV_SHIPMENTS::VARCHAR, 'n/a') || ', devices in service '
             || COALESCE(k.SV_IN_SERVICE::VARCHAR, 'n/a') || ' vs ' || COALESCE(k.IN_SERVICE::VARCHAR, 'n/a'))
FROM k;

-- Usage and revenue assurance: every fixed monthly, daily and visitor usage record counted once;
-- the hours of each event day add up to the day; every rated charge once, as in SID, billed
-- exactly when a bill line charges it and never when prepaid; each usage bill line and each
-- receivable settlement line the sum of the charges or traffic days behind it (to half a cent
-- each); and the views give the tables' figures.
WITH us AS (
    SELECT us.ID, COUNT(*) AS N
    FROM SID_ANALYTICS.COMMON.USAGE u
    JOIN SID_ANALYTICS.COMMON.USAGE_SPECIFICATION us ON us.USAGE_SPECIFICATION_ID = u.USAGE_SPECIFICATION_ID
    GROUP BY 1
), k AS (
    SELECT (SELECT SUM(LINES_WITH_USAGE) FROM SID_ANALYTICS.SEMANTIC.FCT_FIXED_USAGE_MONTH) AS FIXED_ROWS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SERVICE.SERVICE_USAGE su
            JOIN SID_ANALYTICS.COMMON.USAGE_SPECIFICATION s ON s.USAGE_SPECIFICATION_ID = su.USAGE_SPECIFICATION_ID AND s.ID IN ('US-2', 'US-3')
            JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH m ON m.MONTH_START = su.USAGE_DATE::DATE) AS SID_FIXED_ROWS,
           (SELECT SUM(LINES_WITH_USAGE) FROM SID_ANALYTICS.SEMANTIC.FCT_USAGE_DAY) AS DAY_ROWS,
           (SELECT SUM(N) FROM us WHERE ID IN ('US-4', 'US-5', 'US-6')) AS SID_DAY_ROWS,
           (SELECT COUNT(*) FROM (
               SELECT h.USAGE_DATE, h.SERVICE_CODE, SUM(h.SCALED_VOLUME) AS H,
                      MAX(CASE h.SERVICE_CODE WHEN 'VOZ' THEN d.VOZ WHEN 'SMS' THEN d.SMS ELSE d.DADOS END) AS D
               FROM SID_ANALYTICS.SEMANTIC.FCT_USAGE_HOUR h
               JOIN (SELECT USAGE_DATE, SUM(VOICE_MINUTES) AS VOZ, SUM(SMS_COUNT) AS SMS, SUM(DATA_GB) * 1024 AS DADOS
                     FROM SID_ANALYTICS.SEMANTIC.FCT_USAGE_DAY WHERE SERVICE_CODE = 'MOBILE' GROUP BY 1) d ON d.USAGE_DATE = h.USAGE_DATE
               GROUP BY 1, 2)
            WHERE ABS(H - D) > 0.001 * D + 1) AS HOURS_OFF,
           (SELECT COUNT(DISTINCT USAGE_DATE) FROM SID_ANALYTICS.SEMANTIC.FCT_USAGE_HOUR) AS HOUR_DAYS,
           (SELECT SUM(VISITOR_SITE_DAYS) FROM SID_ANALYTICS.SEMANTIC.FCT_ROAMING_VISITOR_DAY) AS VISITORS,
           (SELECT SUM(TRY_TO_DOUBLE(c.VALUE)) FROM SID_ANALYTICS.COMMON.USAGE_CHARACTERISTIC_VALUE c
            JOIN SID_ANALYTICS.COMMON.CHARACTERISTIC_SPECIFICATION cs ON cs.CHARACTERISTIC_SPECIFICATION_ID = c.USAGE_SPEC_CHARACTERISTIC_ID AND cs.ID = 'CAR-U16') AS SID_VISITORS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE) AS RATED,
           (SELECT COUNT(DISTINCT RATED_USAGE_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE) AS RATED_DISTINCT,
           (SELECT SUM(N) FROM us WHERE ID IN ('UP-ROAM-DIA', 'UP-PACOTE-5GB', 'UP-SOBRETAXA-UE')) AS SID_RATED,
           (SELECT COUNT_IF(IS_BILLED <> (BILLING_OUTCOME LIKE 'Faturado%') OR (IS_PREPAID AND IS_BILLED) OR IS_BILLED <> (BILL_LINE_ID IS NOT NULL))
            FROM SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE) AS BAD_RATED,
           (SELECT COUNT(*) FROM (
               SELECT r.BILL_LINE_ID, SUM(r.AMOUNT_EUR) AS RATED, COUNT(*) AS N, MAX(b.AMOUNT) AS BILLED
               FROM SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE r
               JOIN (SELECT BILL_LINE_ID, SUM(AMOUNT_EUR) AS AMOUNT FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE GROUP BY 1) b ON b.BILL_LINE_ID = r.BILL_LINE_ID
               GROUP BY 1)
            WHERE ABS(RATED - BILLED) > 0.005 * N + 0.01) AS BILL_LINES_OFF,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_WHOLESALE_DAY) AS WDAYS,
           (SELECT SUM(N) FROM us WHERE ID IN ('UP-TAP-DIA', 'UP-ITX-DIA')) AS SID_WDAYS,
           (SELECT COUNT(*) FROM (
               SELECT w.SETTLEMENT_LINE_ID, SUM(w.AMOUNT_EUR) AS DAYS_EUR, COUNT(*) AS N, MAX(l.AMOUNT_EUR) AS LINE_EUR
               FROM SID_ANALYTICS.SEMANTIC.FCT_WHOLESALE_DAY w
               JOIN SID_ANALYTICS.SEMANTIC.FCT_SETTLEMENT_LINE l ON l.LINE_ID = w.SETTLEMENT_LINE_ID
               GROUP BY 1)
            WHERE ABS(DAYS_EUR - LINE_EUR) > 0.005 * N + 0.01) AS SETTLEMENT_LINES_OFF,
           (SELECT SUM(AMOUNT_EUR) FROM SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE) AS RATED_EUR,
           (SELECT AGG(rated_amount) FROM SID_ANALYTICS.SEMANTIC.SV_REVENUE) AS SV_RATED_EUR,
           (SELECT AGG(daily_lines_with_usage) FROM SID_ANALYTICS.SEMANTIC.SV_NETWORK) AS SV_DAY_ROWS,
           (SELECT AGG(wholesale_traffic_days) FROM SID_ANALYTICS.SEMANTIC.SV_PARTNERS) AS SV_WDAYS
)
SELECT IFF(COALESCE(k.FIXED_ROWS = k.SID_FIXED_ROWS AND k.DAY_ROWS = k.SID_DAY_ROWS AND k.HOURS_OFF = 0 AND k.HOUR_DAYS > 0
                    AND k.VISITORS = k.SID_VISITORS AND k.RATED = k.SID_RATED AND k.RATED_DISTINCT = k.RATED AND k.BAD_RATED = 0
                    AND k.BILL_LINES_OFF = 0 AND k.WDAYS = k.SID_WDAYS AND k.SETTLEMENT_LINES_OFF = 0 AND ABS(k.SV_RATED_EUR - k.RATED_EUR) < 0.01
                    AND k.SV_DAY_ROWS = k.DAY_ROWS AND k.SV_WDAYS = k.WDAYS AND k.FIXED_ROWS > 0 AND k.RATED > 0 AND k.WDAYS > 0, FALSE),
           'OK (usage and assurance): ' || k.FIXED_ROWS || ' fixed line-months, ' || k.DAY_ROWS || ' line-days and ' || k.SID_VISITORS
             || ' visitor-site-days as in SID, the hours of ' || k.HOUR_DAYS || ' days adding up to them; ' || k.RATED || ' rated charges as in SID, '
             || 'every usage bill line and receivable settlement line the sum of what is behind it; the views as the tables',
           'CHECK FAILED (usage and assurance): fixed rows ' || COALESCE(k.FIXED_ROWS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_FIXED_ROWS::VARCHAR, 'n/a')
             || ', daily rows ' || COALESCE(k.DAY_ROWS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_DAY_ROWS::VARCHAR, 'n/a') || ', day-services whose hours do not add up '
             || COALESCE(k.HOURS_OFF::VARCHAR, 'n/a') || ', visitors ' || COALESCE(k.VISITORS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_VISITORS::VARCHAR, 'n/a')
             || '; rated ' || COALESCE(k.RATED::VARCHAR, 'n/a') || ' (' || COALESCE(k.RATED_DISTINCT::VARCHAR, 'n/a') || ' distinct) vs SID ' || COALESCE(k.SID_RATED::VARCHAR, 'n/a')
             || ', inconsistent ' || COALESCE(k.BAD_RATED::VARCHAR, 'n/a') || ', bill lines off their charges ' || COALESCE(k.BILL_LINES_OFF::VARCHAR, 'n/a')
             || '; wholesale days ' || COALESCE(k.WDAYS::VARCHAR, 'n/a') || ' vs SID ' || COALESCE(k.SID_WDAYS::VARCHAR, 'n/a') || ', settlement lines off their days '
             || COALESCE(k.SETTLEMENT_LINES_OFF::VARCHAR, 'n/a') || '; views: rated EUR ' || COALESCE(k.SV_RATED_EUR::VARCHAR, 'n/a') || ' vs '
              || COALESCE(k.RATED_EUR::VARCHAR, 'n/a') || ', line-days ' || COALESCE(k.SV_DAY_ROWS::VARCHAR, 'n/a') || ', wholesale days ' || COALESCE(k.SV_WDAYS::VARCHAR, 'n/a'))
FROM k;

-- Line usage: FCT_LINE_USAGE_MONTH holds the usage records that FCT_MOBILE_USAGE_MONTH and
-- FCT_FIXED_USAGE_MONTH add up by district, once each and every one on a customer of
-- DIM_CUSTOMER: month by month and service by service, the same lines, data, minutes and SMS,
-- to the rounding of the district tables (half a unit of their last decimal per district row).
WITH l AS (
    SELECT l.MONTH_START, l.SERVICE_CODE, COUNT(*) AS LINES, COUNT_IF(l.IS_FULL_MONTH) AS FULL_LINES,
           SUM(l.DATA_MB) / 1024 AS GB, SUM(l.DATA_MB * COALESCE(l.SHARE_5G, 0)) / 1024 AS GB_5G,
           SUM(l.VOICE_MINUTES) AS MINUTES, SUM(l.SMS_COUNT) AS SMS
    FROM SID_ANALYTICS.SEMANTIC.FCT_LINE_USAGE_MONTH l
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER dc ON dc.CUSTOMER_ID = l.CUSTOMER_ID
    GROUP BY 1, 2
), t AS (
    SELECT MONTH_START, 'MOBILE' AS SERVICE_CODE, COUNT(*) AS GROUPS, SUM(LINES_WITH_USAGE) AS LINES, NULL AS FULL_LINES,
           SUM(DATA_GB) AS GB, SUM(DATA_5G_GB) AS GB_5G, SUM(VOICE_MINUTES) AS MINUTES, SUM(SMS_COUNT) AS SMS
    FROM SID_ANALYTICS.SEMANTIC.FCT_MOBILE_USAGE_MONTH GROUP BY 1
    UNION ALL
    SELECT MONTH_START, SERVICE_CODE, COUNT(*), SUM(LINES_WITH_USAGE), SUM(FULL_MONTH_LINES), SUM(DATA_GB), NULL, SUM(VOICE_MINUTES), NULL
    FROM SID_ANALYTICS.SEMANTIC.FCT_FIXED_USAGE_MONTH GROUP BY 1, 2
), j AS (
    SELECT COALESCE(l.MONTH_START, t.MONTH_START) AS MONTH_START, COALESCE(l.SERVICE_CODE, t.SERVICE_CODE) AS SERVICE_CODE,
           l.LINES IS NOT DISTINCT FROM t.LINES
           AND (t.FULL_LINES IS NULL OR l.FULL_LINES = t.FULL_LINES)
           AND ABS(l.GB - t.GB) <= 0.0005 * t.GROUPS + 0.001
           AND (t.GB_5G IS NULL OR ABS(l.GB_5G - t.GB_5G) <= 0.0005 * t.GROUPS + 0.001)
           AND ABS(l.MINUTES - t.MINUTES) <= 0.05 * t.GROUPS + 0.01
           AND (t.SMS IS NULL OR l.SMS = t.SMS) AS SAME
    FROM l FULL OUTER JOIN t ON t.MONTH_START = l.MONTH_START AND t.SERVICE_CODE = l.SERVICE_CODE
), k AS (
    SELECT (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_LINE_USAGE_MONTH) AS N,
           (SELECT COUNT(DISTINCT ACCESS_ID, MONTH_START) FROM SID_ANALYTICS.SEMANTIC.FCT_LINE_USAGE_MONTH) AS DISTINCT_N,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_LINE_USAGE_MONTH u
            LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER dc ON dc.CUSTOMER_ID = u.CUSTOMER_ID WHERE dc.CUSTOMER_ID IS NULL) AS ORPHANS,
           (SELECT COUNT(*) FROM j) AS COMPARED,
           (SELECT COUNT_IF(NOT COALESCE(SAME, FALSE)) FROM j) AS DIFFERENT,
           (SELECT LISTAGG(IFF(COALESCE(SAME, FALSE), NULL, SERVICE_CODE || ' ' || MONTH_START), ', ') FROM j) AS WHERE_DIFFERENT
)
SELECT IFF(COALESCE(k.N > 0 AND k.DISTINCT_N = k.N AND k.ORPHANS = 0 AND k.COMPARED > 0 AND k.DIFFERENT = 0, FALSE),
           'OK (line usage): ' || k.N || ' line-months, each on a customer, adding up to the district tables in all ' || k.COMPARED
             || ' months and services',
           'CHECK FAILED (line usage): ' || COALESCE(k.N::VARCHAR, 'n/a') || ' line-months (' || COALESCE(k.DISTINCT_N::VARCHAR, 'n/a') || ' distinct), '
             || COALESCE(k.ORPHANS::VARCHAR, 'n/a') || ' without a customer in DIM_CUSTOMER; different from the district tables in '
             || COALESCE(k.DIFFERENT::VARCHAR, 'n/a') || ' of ' || COALESCE(k.COMPARED::VARCHAR, 'n/a') || ' months and services: '
             || COALESCE(NULLIF(k.WHERE_DIFFERENT, ''), 'none'))
FROM k;

-- Geography: GEO_AREA has the 20 districts and autonomous regions under the names DIM_DISTRICT
-- uses, the 308 municipalities each in one of them, readable GeoJSON, and a point for every
-- country the usage, visitor and bill facts name (by its Portuguese name, as SID's Country);
-- every site has a point in Portugal and the H3 cells of that point, and lies inside its
-- municipality's outline in SID (within 10 m: the world places points on a plane in degrees,
-- this tests on the sphere, and SID keeps 6 decimals); every problem, cut cable, visit and
-- customer with an address has an H3 cell.
WITH g AS (
    SELECT COUNT_IF(LAYER = 'district') AS DISTRICTS, COUNT_IF(LAYER = 'municipality') AS MUNICIPALITIES,
           COUNT_IF(LAYER = 'municipality' AND DISTRICT IS NULL) AS MUNICIPALITIES_ORPHAN, COUNT_IF(LAYER = 'country') AS COUNTRIES,
           COUNT_IF(TRY_PARSE_JSON(GEOJSON) IS NULL) AS BAD_JSON
    FROM SID_ANALYTICS.SEMANTIC.GEO_AREA
), muni AS (
    SELECT n.NAME, TO_GEOGRAPHY(aa.GEOMETRY) AS G
    FROM SID_ANALYTICS.COMMON.ADMINISTRATIVE_AREA aa
    JOIN SID_ANALYTICS.ENGAGED_PARTY.GEOGRAPHIC_LOCATION_NAME n ON n.GEOGRAPHIC_LOCATION_ID = aa.ADMINISTRATIVE_AREA_ID
    WHERE aa.TYPE = 'Município'
), site_in AS (
    SELECT s.SITE_ID, COALESCE(BOOLOR_AGG(ST_DWITHIN(m.G, ST_MAKEPOINT(s.LONGITUDE, s.LATITUDE), 10)), FALSE) AS INSIDE
    FROM SID_ANALYTICS.SEMANTIC.DIM_SITE s LEFT JOIN muni m ON m.NAME = s.MUNICIPALITY
    GROUP BY 1
), k AS (
    SELECT (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.DIM_DISTRICT d WHERE NOT EXISTS (
              SELECT 1 FROM SID_ANALYTICS.SEMANTIC.GEO_AREA a WHERE a.LAYER = 'district' AND a.NAME = d.DISTRICT)) AS DISTRICTS_UNMAPPED,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.DIM_SITE
            WHERE LATITUDE IS NULL OR LATITUDE NOT BETWEEN 32.3 AND 42.2 OR LONGITUDE NOT BETWEEN -31.4 AND -6.1
               OR H3_R6 IS DISTINCT FROM H3_LATLNG_TO_CELL_STRING(LATITUDE, LONGITUDE, 6)
               OR H3_R7 IS DISTINCT FROM H3_LATLNG_TO_CELL_STRING(LATITUDE, LONGITUDE, 7)) AS SITES_BAD,
           (SELECT COUNT_IF(NOT INSIDE) FROM site_in) AS SITES_OUTSIDE,
           (SELECT COUNT_IF(H3_R7 IS NULL) FROM SID_ANALYTICS.SEMANTIC.FCT_NETWORK_PROBLEM) AS PROBLEMS_UNMAPPED,
           (SELECT COUNT_IF(H3_R7 IS NULL) FROM SID_ANALYTICS.SEMANTIC.FCT_CABLE_CUT) AS CUTS_UNMAPPED,
           (SELECT COUNT_IF(H3_R7 IS NULL) FROM SID_ANALYTICS.SEMANTIC.FCT_VISIT) AS VISITS_UNMAPPED,
           (SELECT COUNT_IF(DISTRICT IS NOT NULL AND HOME_H3_R7 IS NULL) FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER) AS CUSTOMERS_UNMAPPED,
           (SELECT COUNT_IF(HOME_H3_R7 IS NOT NULL) FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER) AS CUSTOMERS_MAPPED,
           (SELECT COUNT(*) FROM (
              SELECT ROAMING_COUNTRY AS COUNTRY FROM SID_ANALYTICS.SEMANTIC.FCT_USAGE_DAY
              UNION SELECT HOME_COUNTRY FROM SID_ANALYTICS.SEMANTIC.FCT_ROAMING_VISITOR_DAY
              UNION SELECT ROAMING_COUNTRY FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE) c
            WHERE c.COUNTRY IS NOT NULL AND NOT EXISTS (
              SELECT 1 FROM SID_ANALYTICS.SEMANTIC.GEO_AREA a WHERE a.LAYER = 'country' AND a.NAME = c.COUNTRY)) AS COUNTRIES_UNMAPPED
)
SELECT IFF(COALESCE(g.DISTRICTS = 20 AND g.MUNICIPALITIES = 308 AND g.MUNICIPALITIES_ORPHAN = 0 AND g.COUNTRIES > 0 AND g.BAD_JSON = 0
                    AND k.DISTRICTS_UNMAPPED = 0 AND k.SITES_BAD = 0 AND k.SITES_OUTSIDE = 0 AND k.PROBLEMS_UNMAPPED = 0
                    AND k.CUTS_UNMAPPED = 0 AND k.VISITS_UNMAPPED = 0 AND k.CUSTOMERS_UNMAPPED = 0 AND k.CUSTOMERS_MAPPED > 0
                    AND k.COUNTRIES_UNMAPPED = 0, FALSE),
           'OK (geography): ' || g.DISTRICTS || ' districts, ' || g.MUNICIPALITIES || ' municipalities and ' || g.COUNTRIES
             || ' countries mapped; every site inside its municipality; ' || k.CUSTOMERS_MAPPED || ' customers with an H3 cell',
           'CHECK FAILED (geography): ' || COALESCE(g.DISTRICTS::VARCHAR, 'n/a') || ' districts, ' || COALESCE(g.MUNICIPALITIES::VARCHAR, 'n/a')
             || ' municipalities (' || COALESCE(g.MUNICIPALITIES_ORPHAN::VARCHAR, 'n/a') || ' without a district), '
             || COALESCE(g.BAD_JSON::VARCHAR, 'n/a') || ' unreadable GeoJSON; ' || COALESCE(k.DISTRICTS_UNMAPPED::VARCHAR, 'n/a')
             || ' DIM_DISTRICT names without an outline; sites: ' || COALESCE(k.SITES_BAD::VARCHAR, 'n/a') || ' with a bad point or H3 cell, '
             || COALESCE(k.SITES_OUTSIDE::VARCHAR, 'n/a') || ' outside their municipality; unmapped: ' || COALESCE(k.PROBLEMS_UNMAPPED::VARCHAR, 'n/a')
             || ' problems, ' || COALESCE(k.CUTS_UNMAPPED::VARCHAR, 'n/a') || ' cut cables, ' || COALESCE(k.VISITS_UNMAPPED::VARCHAR, 'n/a')
             || ' visits, ' || COALESCE(k.CUSTOMERS_UNMAPPED::VARCHAR, 'n/a') || ' customers, ' || COALESCE(k.COUNTRIES_UNMAPPED::VARCHAR, 'n/a')
             || ' countries')
FROM g, k;

-- Next best action (29_nba.sql, SV_NEXT_BEST_ACTION): every customer active at the end of the data
-- has one ranked list with a single next best action; nothing is to be done now without the consent
-- it needs, nor while a complaint, a fault or a dunning case is open (tested on those facts, not on
-- the decisions' own rows), nor within 30 days of a campaign contact; large companies and public
-- bodies are left to their account managers, and not scored; offerings proposed are on sale; probabilities lie in
-- [0, 1]; only customers who allow profiling are scored; the churn model ranks better than chance
-- but not suspiciously well (an AUC above 0.95 would point to a feature leaking the outcome); and
-- the view's totals equal the tables'.
WITH cal AS (
    SELECT MAX(MONTH_START) AS LAST_MONTH, MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), active AS (
    SELECT m.CUSTOMER_ID FROM SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH m CROSS JOIN cal
    WHERE m.MONTH_START = cal.LAST_MONTH AND m.IS_ACTIVE_AT_END
), n AS (
    SELECT n.*, a.IS_MARKETING, a.NEEDS_PROFILING, c.SEGMENT_CODE, c.CONSENT_EMAIL_MARKETING, c.CONSENT_SMS_MARKETING,
           c.CONSENT_PHONE_MARKETING, c.CONSENT_PROFILING
    FROM SID_ANALYTICS.SEMANTIC.FCT_NEXT_BEST_ACTION n
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_NBA_ACTION a ON a.ACTION_CODE = n.ACTION_CODE
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = n.CUSTOMER_ID
), issue AS (
    SELECT CUSTOMER_ID FROM SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT WHERE NOT IS_REPLIED
    UNION SELECT t.CUSTOMER_ID FROM SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET t CROSS JOIN cal
          WHERE t.IS_OPEN OR (t.NETWORK_PROBLEM_ID IS NOT NULL AND t.OPENED_DATE > DATEADD(day, -30, cal.DATA_END))
    UNION SELECT CUSTOMER_ID FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_COLLECTION
          WHERE OUTCOME = 'Em dívida' AND HAS_DUNNING_CASE AND SUSPENDED_DATE IS NULL AND WRITTEN_OFF_DATE IS NULL
), k AS (
    SELECT (SELECT COUNT(*) FROM active) AS ACTIVE,
           (SELECT COUNT(DISTINCT CUSTOMER_ID) FROM n) AS CUSTOMERS,
           (SELECT COUNT(*) FROM active a WHERE NOT EXISTS (SELECT 1 FROM n WHERE n.CUSTOMER_ID = a.CUSTOMER_ID)) AS ACTIVE_MISSING,
           (SELECT COUNT(*) FROM (SELECT CUSTOMER_ID FROM n GROUP BY 1
              HAVING COUNT_IF(IS_BEST) <> 1 OR COUNT_IF(ACTION_RANK = 1) <> 1 OR MAX(ACTION_RANK) <> COUNT(*))) AS BAD_RANKS,
           (SELECT COUNT(*) FROM n WHERE IS_MARKETING IS NULL) AS UNKNOWN_ACTIONS,
           (SELECT COUNT(*) FROM n WHERE IS_CONTACT_NOW AND (NOT IS_BEST OR HOLD_REASON IS NOT NULL OR ACTION_CODE = 'NO_ACTION')) AS BAD_CONTACT_NOW,
           (SELECT COUNT(*) FROM n WHERE IS_CONTACT_NOW AND IS_MARKETING AND NOT COALESCE(
               (CHANNEL = 'Telemarketing' AND CONSENT_PHONE_MARKETING) OR (CHANNEL = 'E-mail' AND CONSENT_EMAIL_MARKETING)
               OR (CHANNEL = 'SMS' AND CONSENT_SMS_MARKETING), FALSE)) AS CONTACT_WITHOUT_CONSENT,
           (SELECT COUNT(*) FROM n WHERE NEEDS_PROFILING AND NOT COALESCE(CONSENT_PROFILING, FALSE)) AS PROFILING_WITHOUT_CONSENT,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_SCORE s JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = s.CUSTOMER_ID
            WHERE NOT COALESCE(c.CONSENT_PROFILING, FALSE) OR c.SEGMENT_CODE IN ('CORP', 'PUB')) AS SCORED_WITHOUT_CONSENT,
           (SELECT COUNT(*) FROM n WHERE IS_CONTACT_NOW AND IS_MARKETING AND CUSTOMER_ID IN (SELECT CUSTOMER_ID FROM issue)) AS SALE_DURING_ISSUE,
           (SELECT COUNT(*) FROM n JOIN SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_CONTACT cc
              ON cc.CUSTOMER_ID = n.CUSTOMER_ID AND cc.CONTACT_DATE > DATEADD(day, -30, n.SNAPSHOT_DATE)
            WHERE n.IS_CONTACT_NOW AND n.IS_MARKETING) AS CONTACT_TOO_SOON,
           (SELECT COUNT(*) FROM n WHERE SEGMENT_CODE IN ('CORP', 'PUB') AND ACTION_CODE <> 'NO_ACTION') AS MANAGED_WITH_ACTION,
           (SELECT COUNT(*) FROM n LEFT JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING o ON o.OFFERING_ID = n.OFFERING_ID
            WHERE n.OFFERING_ID IS NOT NULL AND COALESCE(o.STATUS, '') <> 'Ativo') AS OFFERS_NOT_ON_SALE,
           (SELECT COUNT(*) FROM n WHERE CHURN_PROBABILITY NOT BETWEEN 0 AND 1)
             + (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_SCORE WHERE CHURN_PROBABILITY NOT BETWEEN 0 AND 1) AS BAD_PROBABILITIES,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_SCORE) AS SCORED,
           (SELECT COUNT_IF(CHURN_PROBABILITY IS NOT NULL) FROM n WHERE IS_BEST) AS SCORED_DECIDED,
           (SELECT COUNT_IF(IS_CONTACT_NOW) FROM n) AS CONTACT_NOW
), v AS (
    -- Filtered on months, as the dashboards' figures are: a second path from a table to the months fails here.
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NEXT_BEST_ACTION
        METRICS decisions.customers_decided, decisions.contact_now_customers, decisions.eligible_actions, decisions.expected_value_now
        WHERE months.year >= 2024)
), vs AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NEXT_BEST_ACTION
        METRICS churn_scores.scored_customers, churn_test.test_rows, model_info.model_auc, model_features.feature_importance
        WHERE months.year >= 2024)
), t AS (
    SELECT COUNT_IF(IS_BEST) AS DECIDED, COUNT_IF(IS_CONTACT_NOW) AS CONTACT_NOW, COUNT(*) AS ELIGIBLE,
           SUM(IFF(IS_CONTACT_NOW, EXPECTED_VALUE_EUR, 0)) AS EV_NOW,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_TEST) AS TEST_ROWS
    FROM SID_ANALYTICS.SEMANTIC.FCT_NEXT_BEST_ACTION
)
SELECT IFF(COALESCE(k.ACTIVE > 0 AND k.CUSTOMERS = k.ACTIVE AND k.ACTIVE_MISSING = 0 AND k.BAD_RANKS = 0 AND k.UNKNOWN_ACTIONS = 0
                    AND k.BAD_CONTACT_NOW = 0 AND k.CONTACT_WITHOUT_CONSENT = 0 AND k.PROFILING_WITHOUT_CONSENT = 0
                    AND k.SCORED_WITHOUT_CONSENT = 0 AND k.SALE_DURING_ISSUE = 0 AND k.CONTACT_TOO_SOON = 0 AND k.MANAGED_WITH_ACTION = 0
                    AND k.OFFERS_NOT_ON_SALE = 0 AND k.BAD_PROBABILITIES = 0 AND k.SCORED > 0 AND k.SCORED_DECIDED = k.SCORED
                    AND m.SCORED_CUSTOMERS = k.SCORED AND m.FEATURES >= 20 AND m.TEST_AUC BETWEEN 0.55 AND 0.95 AND m.TOP_DECILE_LIFT > 1
                    AND k.CONTACT_NOW > 0 AND v.CUSTOMERS_DECIDED = t.DECIDED AND v.CONTACT_NOW_CUSTOMERS = t.CONTACT_NOW
                    AND v.ELIGIBLE_ACTIONS = t.ELIGIBLE AND ABS(v.EXPECTED_VALUE_NOW - t.EV_NOW) <= 0.01
                    AND vs.SCORED_CUSTOMERS = k.SCORED AND vs.MODEL_AUC = m.TEST_AUC AND vs.TEST_ROWS = t.TEST_ROWS AND t.TEST_ROWS > 0
                    AND ABS(vs.FEATURE_IMPORTANCE - 1) <= 0.01, FALSE),
           'OK (next best action): ' || k.CUSTOMERS || ' active customers with a next best action, ' || k.CONTACT_NOW || ' to act on now; '
             || k.SCORED || ' scored for churn (AUC ' || m.TEST_AUC || ', lift ' || m.TOP_DECILE_LIFT || ' in the top decile, '
             || m.FEATURES || ' features); no contact without consent or during a complaint, fault or dunning case',
           'CHECK FAILED (next best action): ' || COALESCE(k.CUSTOMERS::VARCHAR, 'n/a') || ' customers decided for '
             || COALESCE(k.ACTIVE::VARCHAR, 'n/a') || ' active (' || COALESCE(k.ACTIVE_MISSING::VARCHAR, 'n/a') || ' missing), '
             || COALESCE(k.BAD_RANKS::VARCHAR, 'n/a') || ' with a bad ranking, ' || COALESCE(k.UNKNOWN_ACTIONS::VARCHAR, 'n/a') || ' unknown actions, '
             || COALESCE(k.BAD_CONTACT_NOW::VARCHAR, 'n/a') || ' bad contact-now flags; contacts without consent '
             || COALESCE(k.CONTACT_WITHOUT_CONSENT::VARCHAR, 'n/a') || ', profiling without consent ' || COALESCE(k.PROFILING_WITHOUT_CONSENT::VARCHAR, 'n/a')
             || ' (scored without it or account-managed ' || COALESCE(k.SCORED_WITHOUT_CONSENT::VARCHAR, 'n/a') || '), sales during an issue ' || COALESCE(k.SALE_DURING_ISSUE::VARCHAR, 'n/a')
             || ', contacts within 30 days of a campaign ' || COALESCE(k.CONTACT_TOO_SOON::VARCHAR, 'n/a') || ', account-managed with an action '
             || COALESCE(k.MANAGED_WITH_ACTION::VARCHAR, 'n/a') || ', offerings not on sale ' || COALESCE(k.OFFERS_NOT_ON_SALE::VARCHAR, 'n/a')
             || ', probabilities outside [0, 1] ' || COALESCE(k.BAD_PROBABILITIES::VARCHAR, 'n/a') || '; scored ' || COALESCE(k.SCORED::VARCHAR, 'n/a')
             || ' (decisions ' || COALESCE(k.SCORED_DECIDED::VARCHAR, 'n/a') || ', model ' || COALESCE(m.SCORED_CUSTOMERS::VARCHAR, 'n/a')
             || '), AUC ' || COALESCE(m.TEST_AUC::VARCHAR, 'n/a') || ', lift ' || COALESCE(m.TOP_DECILE_LIFT::VARCHAR, 'n/a')
             || ', features ' || COALESCE(m.FEATURES::VARCHAR, 'n/a') || '; view vs tables: decided ' || COALESCE(v.CUSTOMERS_DECIDED::VARCHAR, 'n/a')
             || ' vs ' || COALESCE(t.DECIDED::VARCHAR, 'n/a') || ', contact now ' || COALESCE(v.CONTACT_NOW_CUSTOMERS::VARCHAR, 'n/a') || ' vs '
             || COALESCE(t.CONTACT_NOW::VARCHAR, 'n/a') || ', actions ' || COALESCE(v.ELIGIBLE_ACTIONS::VARCHAR, 'n/a') || ' vs '
             || COALESCE(t.ELIGIBLE::VARCHAR, 'n/a') || ', expected value ' || COALESCE(ROUND(v.EXPECTED_VALUE_NOW, 2)::VARCHAR, 'n/a') || ' vs '
             || COALESCE(ROUND(t.EV_NOW, 2)::VARCHAR, 'n/a') || ', scored ' || COALESCE(vs.SCORED_CUSTOMERS::VARCHAR, 'n/a')
             || ', test rows ' || COALESCE(vs.TEST_ROWS::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.TEST_ROWS::VARCHAR, 'n/a')
             || ', feature shares ' || COALESCE(ROUND(vs.FEATURE_IMPORTANCE, 4)::VARCHAR, 'n/a'))
FROM k
LEFT JOIN SID_ANALYTICS.SEMANTIC.NBA_MODEL_INFO m ON TRUE
CROSS JOIN v CROSS JOIN vs CROSS JOIN t;

-- Incidents (2b_incidents.sql): one per service problem. The customers behind a fibre cut are
-- traced for nearly every access SID records, every credited and ticketed customer is listed,
-- every contact about a problem is counted, and SV_ASSURANCE agrees with the tables.
WITH k AS (
    SELECT (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_NETWORK_PROBLEM) AS PROBLEMS, COUNT(*) AS INCIDENTS,
           SUM(IFF(NETWORK = 'Fibra', ACCESSES_AFFECTED, 0)) AS FIBRE_ACCESSES, SUM(IFF(NETWORK = 'Fibra', CUSTOMERS_TRACED, 0)) AS FIBRE_TRACED,
           SUM(CONTACTS) AS CONTACTS, SUM(CONTACTS_AFTER_15_MIN) AS AFTER_15, SUM(CREDITS_EUR) AS CREDITS_EUR,
           COUNT_IF(RAISED_MONTH IS NOT NULL) AS IN_CALENDAR, SUM(IFF(RAISED_MONTH IS NOT NULL, CONTACTS, 0)) AS CONTACTS_IN_CALENDAR,
           COUNT_IF(CONTACTS_AFTER_15_MIN > CONTACTS OR CONTACTS_FIRST_HOUR > CONTACTS) AS BAD_SPLITS
    FROM SID_ANALYTICS.SEMANTIC.FCT_INCIDENT
), c AS (
    SELECT COUNT(*) AS N, COUNT_IF(IS_TRACED) AS TRACED, COUNT_IF(IS_CREDITED) AS CREDITED, COUNT_IF(HAS_TICKET) AS TICKETED,
           COUNT_IF(MINUTES_TO_FIRST_CONTACT < 0) AS NEGATIVE, COUNT_IF(CONTACTS > 0 AND FIRST_CONTACT_WINDOW IS NULL) AS NO_WINDOW,
           COUNT_IF(IS_TRACED AND NETWORK <> 'Fibra') AS TRACED_NOT_FIBRE
    FROM SID_ANALYTICS.SEMANTIC.FCT_INCIDENT_CUSTOMER
), s AS (
    SELECT COUNT(DISTINCT PROBLEM_ID, CUSTOMER_ID) AS CREDITED FROM SID_ANALYTICS.SEMANTIC.FCT_SERVICE_CREDIT
    WHERE CREDIT_KIND = 'Indisponibilidade' AND PROBLEM_ID IS NOT NULL AND CUSTOMER_ID IS NOT NULL
), t AS (
    SELECT COUNT(DISTINCT NETWORK_PROBLEM_ID, CUSTOMER_ID) AS TICKETED FROM SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET
    WHERE NETWORK_PROBLEM_ID IS NOT NULL AND CUSTOMER_ID IS NOT NULL
), ct AS (
    SELECT COUNT(*) AS CONTACTS FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT cc
    JOIN SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET tt ON tt.TICKET_NUMBER = cc.TICKET_NUMBER
    WHERE tt.NETWORK_PROBLEM_ID IS NOT NULL
), v AS (
    -- Filtered on months, as the dashboards' figures are: a second path to the months fails here.
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_ASSURANCE
        METRICS incidents.incident_count, incidents.incident_contacts WHERE months.year >= 2024)
)
SELECT IFF(COALESCE(k.INCIDENTS > 0 AND k.INCIDENTS = k.PROBLEMS AND k.FIBRE_ACCESSES > 0
                    AND k.FIBRE_TRACED BETWEEN 0.98 * k.FIBRE_ACCESSES AND k.FIBRE_ACCESSES
                    AND c.TRACED = k.FIBRE_TRACED AND c.CREDITED = s.CREDITED AND c.TICKETED = t.TICKETED AND k.CONTACTS = ct.CONTACTS
                    AND c.NEGATIVE = 0 AND c.NO_WINDOW = 0 AND c.TRACED_NOT_FIBRE = 0 AND k.BAD_SPLITS = 0
                    AND v.INCIDENT_COUNT = k.IN_CALENDAR AND v.INCIDENT_CONTACTS = k.CONTACTS_IN_CALENDAR, FALSE),
           'OK (incidents): ' || k.INCIDENTS || ' incidents, one per service problem; ' || k.FIBRE_TRACED || ' customers traced behind fibre cuts for '
             || k.FIBRE_ACCESSES || ' accesses SID records; ' || c.N || ' customer rows with every credited (' || s.CREDITED || ') and ticketed ('
             || t.TICKETED || ') customer; ' || k.CONTACTS || ' contacts, ' || k.AFTER_15 || ' of them 15 minutes or more after detection',
           'CHECK FAILED (incidents): ' || COALESCE(k.INCIDENTS::VARCHAR, 'n/a') || ' incidents for ' || COALESCE(k.PROBLEMS::VARCHAR, 'n/a')
             || ' problems; fibre traced ' || COALESCE(k.FIBRE_TRACED::VARCHAR, 'n/a') || ' for ' || COALESCE(k.FIBRE_ACCESSES::VARCHAR, 'n/a')
             || ' accesses (rows ' || COALESCE(c.TRACED::VARCHAR, 'n/a') || '); credited ' || COALESCE(c.CREDITED::VARCHAR, 'n/a') || ' vs '
             || COALESCE(s.CREDITED::VARCHAR, 'n/a') || ', ticketed ' || COALESCE(c.TICKETED::VARCHAR, 'n/a') || ' vs ' || COALESCE(t.TICKETED::VARCHAR, 'n/a')
             || ', contacts ' || COALESCE(k.CONTACTS::VARCHAR, 'n/a') || ' vs ' || COALESCE(ct.CONTACTS::VARCHAR, 'n/a') || '; negative minutes '
             || COALESCE(c.NEGATIVE::VARCHAR, 'n/a') || ', contacts without a window ' || COALESCE(c.NO_WINDOW::VARCHAR, 'n/a') || ', traced off fibre '
             || COALESCE(c.TRACED_NOT_FIBRE::VARCHAR, 'n/a') || ', bad splits ' || COALESCE(k.BAD_SPLITS::VARCHAR, 'n/a') || '; view: incidents '
             || COALESCE(v.INCIDENT_COUNT::VARCHAR, 'n/a') || ' vs ' || COALESCE(k.IN_CALENDAR::VARCHAR, 'n/a') || ', contacts '
             || COALESCE(v.INCIDENT_CONTACTS::VARCHAR, 'n/a') || ' vs ' || COALESCE(k.CONTACTS_IN_CALENDAR::VARCHAR, 'n/a'))
FROM k CROSS JOIN c CROSS JOIN s CROSS JOIN t CROSS JOIN ct
LEFT JOIN v ON TRUE;

-- The business case for AI in care (2c_care_automation.sql): every contact-centre contact is
-- classed once, the cost of each month is spread over exactly the contacts its agents handled,
-- and SV_CARE agrees with the tables.
WITH k AS (
    -- every complete month has its cost; only the latest, partial one may still wait for the outsourcer's invoice
    SELECT COUNT(*) AS MONTHS, SUM(COST_EUR) AS COST, SUM(AGENT_CONTACTS) AS AGENT_CONTACTS,
           COUNT_IF(cm.AGENTS <= 0 OR cm.WORKED_HOURS <= 0 OR (m.IS_COMPLETE AND NOT cm.IS_INVOICED) OR cm.COST_EUR <= 0) AS EMPTY_MONTHS,
           COUNT_IF(NOT cm.IS_INVOICED) AS NOT_INVOICED
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_COST_MONTH cm
    JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH m ON m.MONTH_START = cm.MONTH_START
), a AS (
    SELECT SUM(CONTACTS) AS CONTACTS, SUM(AGENT_CONTACTS) AS AGENT_CONTACTS, SUM(COST_EUR) AS COST,
           COUNT_IF(AUTOMATION_CLASS NOT IN ('Resolúvel por um agente de IA', 'Evitável com aviso proativo', 'Assistido por IA')) AS BAD_CLASS,
           SUM(IFF(AUTOMATION_CLASS = 'Resolúvel por um agente de IA', CONTACTS, 0)) AS RESOLVABLE,
           SUM(IFF(AUTOMATION_CLASS = 'Evitável com aviso proativo', CONTACTS, 0)) AS AVOIDABLE
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_AUTOMATION
), c AS (
    SELECT COUNT(*) AS CONTACTS FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT WHERE IS_CONTACT_CENTRE_CHANNEL AND CONTACT_MONTH IS NOT NULL
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE
        METRICS care_automation.automation_contacts, care_costs.care_cost_eur WHERE months.year >= 2024)
)
SELECT IFF(COALESCE(k.MONTHS > 0 AND k.EMPTY_MONTHS = 0 AND a.CONTACTS = c.CONTACTS AND a.AGENT_CONTACTS = k.AGENT_CONTACTS
                    AND ABS(a.COST - k.COST) <= 1 AND a.BAD_CLASS = 0 AND a.RESOLVABLE > 0 AND a.AVOIDABLE > 0
                    AND v.AUTOMATION_CONTACTS = a.CONTACTS AND ABS(v.CARE_COST_EUR - k.COST) <= 1, FALSE),
           'OK (care business case): ' || k.MONTHS || ' employer-months (' || k.NOT_INVOICED || ' not invoiced yet) costing ' || ROUND(k.COST / 1e6, 2) || ' M EUR over '
             || k.AGENT_CONTACTS || ' contacts handled; ' || a.CONTACTS || ' contacts classed, ' || a.RESOLVABLE || ' an AI agent could resolve, '
             || a.AVOIDABLE || ' a notice would pre-empt',
           'CHECK FAILED (care business case): ' || COALESCE(k.MONTHS::VARCHAR, 'n/a') || ' employer-months (' || COALESCE(k.EMPTY_MONTHS::VARCHAR, 'n/a')
             || ' empty); contacts classed ' || COALESCE(a.CONTACTS::VARCHAR, 'n/a') || ' vs ' || COALESCE(c.CONTACTS::VARCHAR, 'n/a')
             || '; agent contacts ' || COALESCE(a.AGENT_CONTACTS::VARCHAR, 'n/a') || ' vs ' || COALESCE(k.AGENT_CONTACTS::VARCHAR, 'n/a')
             || '; cost spread ' || COALESCE(ROUND(a.COST)::VARCHAR, 'n/a') || ' vs ' || COALESCE(ROUND(k.COST)::VARCHAR, 'n/a')
             || '; bad classes ' || COALESCE(a.BAD_CLASS::VARCHAR, 'n/a') || '; view contacts ' || COALESCE(v.AUTOMATION_CONTACTS::VARCHAR, 'n/a')
             || ', cost ' || COALESCE(ROUND(v.CARE_COST_EUR)::VARCHAR, 'n/a'))
FROM k CROSS JOIN a CROSS JOIN c
LEFT JOIN v ON TRUE;

-- Value-based capex (2d_capex.sql): every complete quarter reviews every radio site once; the
-- plan's upgrades are the capacity alerts of the radio kind; a value-based plan picks exactly
-- as many sites as the plan ordered; the decisions add up; SV_NETWORK agrees with the table.
WITH k AS (
    SELECT COUNT(DISTINCT QUARTER_START) AS QUARTERS, COUNT(*) AS ROWS_, COUNT(DISTINCT QUARTER_START, SITE_ID) AS KEYS_,
           COUNT_IF(IS_IN_PLAN) AS IN_PLAN, COUNT_IF(IS_VALUE_PICK) AS PICKS,
           COUNT_IF(DECISION = 'Manter') AS KEEP, COUNT_IF(DECISION = 'Adiar') AS DEFER, COUNT_IF(DECISION = 'Antecipar') AS FORWARD,
           COUNT_IF(IS_VALUE_PICK AND NOT IS_VALUE_CANDIDATE) AS PICK_NOT_CANDIDATE, COUNT_IF(HOT_DAYS < 0 OR HOT_DAYS > 92) AS BAD_DAYS,
           COUNT_IF(REVENUE_AT_RISK_EUR < 0) AS NEGATIVE, COUNT_IF(IS_LATEST_QUARTER) AS LATEST
    FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_PRIORITY
), q AS (
    SELECT COUNT(*) AS BAD_QUARTERS FROM (
        SELECT QUARTER_START, COUNT_IF(IS_IN_PLAN) AS P, COUNT_IF(IS_VALUE_PICK) AS V, MAX(PLANNED_UPGRADES) AS N,
               COUNT_IF(IS_VALUE_CANDIDATE) AS C
        FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_PRIORITY GROUP BY 1)
    WHERE P <> N OR V <> LEAST(N, C)
), a AS (
    SELECT COUNT(*) AS ALERTS FROM SID_ANALYTICS.SEMANTIC.DIM_INTENT i
    WHERE i.INTENT_KIND = 'Remediação de capacidade' AND i.CAPACITY_KIND = 'Rádio'
      AND DATEADD(quarter, -1, DATE_TRUNC(quarter, i.ALERT_DATE)) IN (SELECT DISTINCT QUARTER_START FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_PRIORITY)
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK
        METRICS site_priorities.planned_site_upgrades, site_priorities.value_picks WHERE months.year >= 2024)
)
SELECT IFF(COALESCE(k.QUARTERS > 0 AND k.ROWS_ = k.KEYS_ AND k.IN_PLAN = a.ALERTS AND k.IN_PLAN > 0 AND q.BAD_QUARTERS = 0
                    AND k.KEEP + k.DEFER = k.IN_PLAN AND k.KEEP + k.FORWARD = k.PICKS AND k.PICK_NOT_CANDIDATE = 0
                    AND k.BAD_DAYS = 0 AND k.NEGATIVE = 0 AND k.LATEST > 0
                    AND v.PLANNED_SITE_UPGRADES = k.IN_PLAN AND v.VALUE_PICKS = k.PICKS, FALSE),
           'OK (value-based capex): ' || k.QUARTERS || ' quarters of ' || (k.ROWS_ / k.QUARTERS) || ' sites; ' || k.IN_PLAN || ' planned upgrades, '
             || k.KEEP || ' kept, ' || k.DEFER || ' deferred and ' || k.FORWARD || ' brought forward by value',
           'CHECK FAILED (value-based capex): ' || COALESCE(k.QUARTERS::VARCHAR, 'n/a') || ' quarters, rows ' || COALESCE(k.ROWS_::VARCHAR, 'n/a')
             || ' vs keys ' || COALESCE(k.KEYS_::VARCHAR, 'n/a') || '; in plan ' || COALESCE(k.IN_PLAN::VARCHAR, 'n/a') || ' vs alerts '
             || COALESCE(a.ALERTS::VARCHAR, 'n/a') || '; quarters with bad picks ' || COALESCE(q.BAD_QUARTERS::VARCHAR, 'n/a') || '; keep '
             || COALESCE(k.KEEP::VARCHAR, 'n/a') || ', defer ' || COALESCE(k.DEFER::VARCHAR, 'n/a') || ', forward ' || COALESCE(k.FORWARD::VARCHAR, 'n/a')
             || ', picks ' || COALESCE(k.PICKS::VARCHAR, 'n/a') || ' (not candidates ' || COALESCE(k.PICK_NOT_CANDIDATE::VARCHAR, 'n/a') || '); bad days '
             || COALESCE(k.BAD_DAYS::VARCHAR, 'n/a') || ', negative ' || COALESCE(k.NEGATIVE::VARCHAR, 'n/a') || '; view planned '
             || COALESCE(v.PLANNED_SITE_UPGRADES::VARCHAR, 'n/a') || ', picks ' || COALESCE(v.VALUE_PICKS::VARCHAR, 'n/a'))
FROM k CROSS JOIN q CROSS JOIN a
LEFT JOIN v ON TRUE;

-- Revenue assurance controls (2e_revenue_assurance.sql): six controls with findings and two rows of
-- what no control can see; every usage finding is a rated charge with the outcome its control
-- targets; the scores add up to the findings; no control reads the answer key, so a finding that
-- is not a known defect is reported, not hidden; SV_REVENUE agrees with the tables.
WITH c AS (
    SELECT COUNT(*) AS ROWS_, COUNT_IF(IS_DETECTABLE) AS DETECTABLE, COUNT_IF(IS_DETECTABLE AND FINDINGS = 0) AS EMPTY_CONTROLS,
           SUM(FINDINGS) AS FINDINGS, SUM(FINDINGS_IN_KEY) AS IN_KEY, COUNT_IF(KEY_DEFECTS_FOUND > KEY_DEFECTS OR FINDINGS_IN_KEY > FINDINGS) AS BAD_SCORES,
           COUNT_IF(NOT IS_DETECTABLE AND (FINDINGS > 0 OR KEY_DEFECTS = 0)) AS BAD_UNSEEN
    FROM SID_ANALYTICS.SEMANTIC.FCT_RA_CONTROL
), f AS (
    SELECT COUNT(*) AS N, COUNT_IF(IS_IN_ANSWER_KEY) AS IN_KEY,
           COUNT_IF(CONTROL_CODE IN ('RA-01', 'RA-02', 'RA-03', 'RA-04') AND AMOUNT_EUR IS NULL) AS USAGE_WITHOUT_AMOUNT,
           COUNT_IF(IS_LEAKAGE AND CONTROL_CODE NOT IN ('RA-03', 'RA-04')) AS BAD_LEAKAGE
    FROM SID_ANALYTICS.SEMANTIC.FCT_RA_FINDING
), o AS (
    SELECT COUNT(*) AS BAD_OUTCOMES FROM SID_ANALYTICS.SEMANTIC.FCT_RA_FINDING f
    JOIN SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE r ON r.RATED_USAGE_ID = f.ITEM_ID
    WHERE f.CONTROL_CODE IN ('RA-01', 'RA-02', 'RA-03', 'RA-04')
      AND r.BILLING_OUTCOME <> DECODE(f.CONTROL_CODE, 'RA-01', 'Faturado mais tarde', 'RA-02', 'Por faturar', 'RA-03', 'Prescrito', 'Conta encerrada')
), g AS (
    SELECT COUNT(*) AS N, COUNT_IF(GAP_LINES < 0 OR GAP_LINES > NETWORK_LINES) AS BAD FROM SID_ANALYTICS.SEMANTIC.FCT_RA_ROAMING_GAP
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE
        METRICS ra_controls.ra_findings_total, ra_findings.ra_finding_count WHERE months.year >= 2024)
)
SELECT IFF(COALESCE(c.ROWS_ = 8 AND c.DETECTABLE = 6 AND c.EMPTY_CONTROLS = 0 AND c.BAD_SCORES = 0 AND c.BAD_UNSEEN = 0
                    AND c.FINDINGS = f.N AND c.IN_KEY = f.IN_KEY AND f.USAGE_WITHOUT_AMOUNT = 0 AND f.BAD_LEAKAGE = 0 AND o.BAD_OUTCOMES = 0
                    AND g.N > 0 AND g.BAD = 0 AND v.RA_FINDINGS_TOTAL = c.FINDINGS AND v.RA_FINDING_COUNT = f.N, FALSE),
           'OK (revenue assurance): ' || c.DETECTABLE || ' controls found ' || f.N || ' items, ' || f.IN_KEY || ' of them known defects; '
             || (c.ROWS_ - c.DETECTABLE) || ' kinds of known defect no control on SID can see; ' || g.N || ' country-days of roaming compared',
           'CHECK FAILED (revenue assurance): rows ' || COALESCE(c.ROWS_::VARCHAR, 'n/a') || ', controls ' || COALESCE(c.DETECTABLE::VARCHAR, 'n/a')
             || ' (empty ' || COALESCE(c.EMPTY_CONTROLS::VARCHAR, 'n/a') || ', bad scores ' || COALESCE(c.BAD_SCORES::VARCHAR, 'n/a') || ', bad unseen rows '
             || COALESCE(c.BAD_UNSEEN::VARCHAR, 'n/a') || '); findings ' || COALESCE(c.FINDINGS::VARCHAR, 'n/a') || ' vs ' || COALESCE(f.N::VARCHAR, 'n/a')
             || ', known ' || COALESCE(c.IN_KEY::VARCHAR, 'n/a') || ' vs ' || COALESCE(f.IN_KEY::VARCHAR, 'n/a') || '; usage without an amount '
             || COALESCE(f.USAGE_WITHOUT_AMOUNT::VARCHAR, 'n/a') || ', bad leakage ' || COALESCE(f.BAD_LEAKAGE::VARCHAR, 'n/a') || ', bad outcomes '
             || COALESCE(o.BAD_OUTCOMES::VARCHAR, 'n/a') || '; gap rows ' || COALESCE(g.N::VARCHAR, 'n/a') || ' (bad ' || COALESCE(g.BAD::VARCHAR, 'n/a')
             || '); view findings ' || COALESCE(v.RA_FINDINGS_TOTAL::VARCHAR, 'n/a') || ', ' || COALESCE(v.RA_FINDING_COUNT::VARCHAR, 'n/a'))
FROM c CROSS JOIN f CROSS JOIN o CROSS JOIN g
LEFT JOIN v ON TRUE;

-- The B2B account plan (2f_account_plan.sql): one row per active business account at the end of the data; every account
-- holds a product; a next offer only for a family it lacks, with an offering of that family on sale; the renewal risk
-- follows the main plan's minimum term, and that term is the one the data was built with for every account it scores (but
-- those whose term turns after the snapshot date, within its month); on
-- every test month end the high band leaves at 1.75 times the rate of all accounts or more and holds more of the leavers
-- than the rule before it (since V5 no plan renews silently, so the band holds more accounts and V5's lift is 1.89 to 2.22,
-- the rule before it about 1.07), whose leavers are the departures the data was built to draw (within 1%); SV_SALES agrees.
WITH k AS (
    SELECT COUNT(*) AS N, COUNT(DISTINCT CUSTOMER_ID) AS KEYS_, COUNT_IF(FAMILIES_HELD NOT BETWEEN 1 AND 3) AS BAD_FAMILIES,
           COUNT_IF(NEXT_FAMILY = 'Móvel pós-pago' AND MOBILE_SUBSCRIPTIONS > 0 OR NEXT_FAMILY = 'Pacote multiple play' AND BUNDLE_SUBSCRIPTIONS > 0
                    OR NEXT_FAMILY = 'IoT / M2M' AND IOT_SUBSCRIPTIONS > 0) AS OFFER_ALREADY_HELD,
           COUNT_IF(NEXT_FAMILY IS NOT NULL AND (NEXT_OFFERING_CODE IS NULL OR POTENTIAL_MRR_EUR IS NULL)) AS OFFER_WITHOUT_OFFERING,
           COUNT_IF(RENEWAL_RISK IS DISTINCT FROM DECODE(MAIN_TERM_STATE, 'Fora de fidelização', 'Alto', 'Termina em 6 meses', 'Médio', 'Em fidelização', 'Baixo')
                    OR MAIN_TERM_STATE = 'Termina em 6 meses' AND DATEDIFF(month, SNAPSHOT_MONTH, DATE_TRUNC(month, MAIN_COMMITMENT_END)) NOT BETWEEN 0 AND 6
                    OR MAIN_TERM_STATE = 'Em fidelização' AND DATEDIFF(month, SNAPSHOT_MONTH, DATE_TRUNC(month, MAIN_COMMITMENT_END)) <= 6) AS BAD_RISK,
           COUNT(NEXT_FAMILY) AS WITH_OFFER, COUNT_IF(RENEWAL_RISK = 'Alto') AS HIGH_RISK
    FROM SID_ANALYTICS.SEMANTIC.FCT_ACCOUNT_PLAN
), a AS (
    SELECT COUNT(DISTINCT s.CUSTOMER_ID) AS ACTIVE
    FROM SID_ANALYTICS.SEMANTIC.FCT_SUBSCRIPTION_MONTH s
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = s.CUSTOMER_ID
    WHERE c.IS_BUSINESS AND s.IS_ACTIVE_AT_END AND s.MONTH_START = (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.FCT_SUBSCRIPTION_MONTH)
), o AS (
    SELECT COUNT(*) AS NOT_ON_SALE FROM SID_ANALYTICS.SEMANTIC.FCT_ACCOUNT_PLAN p
    JOIN SID_ANALYTICS.SEMANTIC.DIM_OFFERING d ON d.OFFERING_CODE = p.NEXT_OFFERING_CODE
    WHERE d.STATUS <> 'Ativo'
), w AS (
    -- the minimum term the data was built with: the main contract's 24-month block, in term or not, in the snapshot's month;
    -- an account whose term ends, or turns its 24 months, after the snapshot date but within its month is read by the day
    -- in SID and by the month in the data, so it is left out
    SELECT COUNT(*) AS SCORED, COUNT_IF(m.IN_TERM <> (p.MAIN_TERM_STATE <> 'Fora de fidelização')) AS TERM_OFF
    FROM SID_ANALYTICS.SEMANTIC.FCT_ACCOUNT_PLAN p
    JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH dm ON dm.MONTH_START = p.SNAPSHOT_MONTH
    JOIN SID_RAW.SYNTH.W_CHURN_MONTH m ON m.CUST_N = p.CUSTOMER_ID - 1050000000000000 AND m.MONTH_START = p.SNAPSHOT_MONTH
    WHERE NOT COALESCE(MONTH(p.MAIN_COMMITMENT_END) = MONTH(dm.SNAPSHOT_DATE) AND DAY(p.MAIN_COMMITMENT_END) > DAY(dm.SNAPSHOT_DATE), FALSE)
), tt AS (
    SELECT SNAPSHOT_MONTH, MAX(SNAPSHOT_LEFT) AS LEFT_N,
           MAX(IFF(RULE_CODE = 'FIDELIZACAO' AND RISK_BAND = 'Alto', LIFT, NULL)) AS NEW_LIFT,
           MAX(IFF(RULE_CODE = 'FIDELIZACAO' AND RISK_BAND = 'Alto', SHARE_OF_LEAVERS, NULL)) AS NEW_SHARE,
           MAX(IFF(RULE_CODE = 'ANTERIOR' AND RISK_BAND = 'Alto', SHARE_OF_LEAVERS, NULL)) AS OLD_SHARE,
           COUNT(*) AS ROWS_
    FROM SID_ANALYTICS.SEMANTIC.FCT_RENEWAL_RISK_TEST GROUP BY 1
), d AS (
    -- the departures the data was built to draw (the churn model's month), for the accounts active at each test month end
    SELECT tt.SNAPSHOT_MONTH, COUNT(ck.CUST_N) AS DRAWN
    FROM tt
    JOIN SID_ANALYTICS.SEMANTIC.FCT_CUSTOMER_MONTH cm ON cm.MONTH_START = tt.SNAPSHOT_MONTH AND cm.IS_ACTIVE_AT_END
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = cm.CUSTOMER_ID AND c.IS_BUSINESS
    LEFT JOIN SID_RAW.SYNTH.W_CHURN_KEY ck ON ck.CUST_N = cm.CUSTOMER_ID - 1050000000000000
     AND ck.CHURN_MONTH BETWEEN DATEADD(month, 1, tt.SNAPSHOT_MONTH) AND DATEADD(month, 6, tt.SNAPSHOT_MONTH)
    GROUP BY 1
), t AS (
    SELECT COUNT(*) AS SNAPS, COUNT_IF(tt.ROWS_ = 6 AND tt.NEW_LIFT >= 1.75 AND tt.NEW_SHARE > tt.OLD_SHARE) AS BETTER,
           COUNT_IF(ABS(tt.LEFT_N - d.DRAWN) <= 0.01 * d.DRAWN) AS AS_DRAWN, AVG(tt.NEW_SHARE) AS NEW_SHARE, AVG(tt.OLD_SHARE) AS OLD_SHARE,
           MIN(tt.NEW_LIFT) AS MIN_LIFT
    FROM tt JOIN d ON d.SNAPSHOT_MONTH = tt.SNAPSHOT_MONTH
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SALES
        METRICS account_plans.planned_accounts, account_plans.accounts_with_next_offer, account_plans.high_risk_renewals WHERE months.year >= 2024)
)
SELECT IFF(COALESCE(k.N > 0 AND k.N = k.KEYS_ AND k.N = a.ACTIVE AND k.BAD_FAMILIES = 0 AND k.OFFER_ALREADY_HELD = 0 AND k.OFFER_WITHOUT_OFFERING = 0
                    AND k.BAD_RISK = 0 AND o.NOT_ON_SALE = 0 AND k.WITH_OFFER > 0 AND w.SCORED >= 0.9 * k.N AND w.TERM_OFF = 0
                    AND t.SNAPS >= 6 AND t.BETTER = t.SNAPS AND t.AS_DRAWN = t.SNAPS
                    AND v.PLANNED_ACCOUNTS = k.N AND v.ACCOUNTS_WITH_NEXT_OFFER = k.WITH_OFFER AND v.HIGH_RISK_RENEWALS = k.HIGH_RISK, FALSE),
           'OK (account plan): ' || k.N || ' active business accounts, ' || k.WITH_OFFER || ' with a next offer, ' || k.HIGH_RISK
             || ' at high renewal risk (main plan out of its minimum term, the term the data was built with for all ' || w.SCORED || ' it scores); on '
             || t.SNAPS || ' test month ends the high band held ' || ROUND(100 * t.NEW_SHARE, 1) || '% of the leavers within six months at '
             || ROUND(t.MIN_LIFT, 1) || 'x the rate or more, the rule before it ' || ROUND(100 * t.OLD_SHARE, 1) || '%',
           'CHECK FAILED (account plan): ' || COALESCE(k.N::VARCHAR, 'n/a') || ' rows (' || COALESCE(k.KEYS_::VARCHAR, 'n/a') || ' accounts) for '
             || COALESCE(a.ACTIVE::VARCHAR, 'n/a') || ' active; bad families ' || COALESCE(k.BAD_FAMILIES::VARCHAR, 'n/a') || ', offers already held '
             || COALESCE(k.OFFER_ALREADY_HELD::VARCHAR, 'n/a') || ', offers without an offering ' || COALESCE(k.OFFER_WITHOUT_OFFERING::VARCHAR, 'n/a')
             || ', not on sale ' || COALESCE(o.NOT_ON_SALE::VARCHAR, 'n/a') || ', bad risk bands ' || COALESCE(k.BAD_RISK::VARCHAR, 'n/a')
             || '; terms off ' || COALESCE(w.TERM_OFF::VARCHAR, 'n/a') || ' of ' || COALESCE(w.SCORED::VARCHAR, 'n/a') || '; test month ends '
             || COALESCE(t.SNAPS::VARCHAR, 'n/a') || ', better ' || COALESCE(t.BETTER::VARCHAR, 'n/a') || ', leavers as drawn ' || COALESCE(t.AS_DRAWN::VARCHAR, 'n/a')
             || '; view accounts ' || COALESCE(v.PLANNED_ACCOUNTS::VARCHAR, 'n/a') || ', with an offer ' || COALESCE(v.ACCOUNTS_WITH_NEXT_OFFER::VARCHAR, 'n/a')
             || ', high risk ' || COALESCE(v.HIGH_RISK_RENEWALS::VARCHAR, 'n/a'))
FROM k CROSS JOIN a CROSS JOIN o CROSS JOIN w CROSS JOIN t
LEFT JOIN v ON TRUE;

-- First-time right (2i_first_time_right.sql): one row per failed first visit, each with its second visit; every complaint
-- about a visit is on one of them, none from a customer who was not at home; every installation is priced; SV_DELIVERY
-- agrees with the table.
WITH f AS (
    SELECT COUNT(*) AS N, COUNT(DISTINCT VISIT_ID) AS KEYS_, COUNT_IF(VISIT_MONTH IS NOT NULL) AS IN_CALENDAR, COUNT_IF(DELAY_DAYS < 0) AS NEGATIVE,
           SUM(COMPLAINTS) AS COMPLAINTS, COUNT_IF(FAILURE_REASON = 'Cliente ausente' AND COMPLAINTS > 0) AS ABSENT_COMPLAINTS,
           COUNT_IF(WORK_TYPE = 'Instalação' AND DEFERRED_REVENUE_EUR IS NULL) AS INSTALLS_UNPRICED, COUNT_IF(PREVENTION IS NULL) AS NO_RULE
    FROM SID_ANALYTICS.SEMANTIC.FCT_FAILED_FIRST_VISIT
), v AS (
    SELECT COUNT_IF(VISIT_SEQUENCE = 1 AND OUTCOME = 'Sem sucesso') AS N FROM SID_ANALYTICS.SEMANTIC.FCT_VISIT
), c AS (
    SELECT COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT WHERE ABOUT = 'Visita técnica'
), s AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DELIVERY METRICS first_visit_failures.failed_first_visits WHERE months.year >= 2024)
)
SELECT IFF(COALESCE(f.N = f.KEYS_ AND f.N = v.N AND f.NEGATIVE = 0 AND f.COMPLAINTS = c.N AND f.ABSENT_COMPLAINTS = 0 AND f.INSTALLS_UNPRICED = 0
                    AND f.NO_RULE = 0 AND s.FAILED_FIRST_VISITS = f.IN_CALENDAR, FALSE),
           'OK (first-time right): ' || f.N || ' failed first visits, each with its second visit; ' || f.COMPLAINTS || ' complaints about a visit',
           'CHECK FAILED (first-time right): ' || COALESCE(f.N::VARCHAR, 'n/a') || ' rows, ' || COALESCE(f.KEYS_::VARCHAR, 'n/a') || ' keys, '
             || COALESCE(v.N::VARCHAR, 'n/a') || ' failed first visits in FCT_VISIT; complaints ' || COALESCE(f.COMPLAINTS::VARCHAR, 'n/a') || ' vs '
             || COALESCE(c.N::VARCHAR, 'n/a') || '; negative delays ' || COALESCE(f.NEGATIVE::VARCHAR, 'n/a') || '; absent with a complaint '
             || COALESCE(f.ABSENT_COMPLAINTS::VARCHAR, 'n/a') || '; installs unpriced ' || COALESCE(f.INSTALLS_UNPRICED::VARCHAR, 'n/a')
             || '; view ' || COALESCE(s.FAILED_FIRST_VISITS::VARCHAR, 'n/a') || ' vs ' || COALESCE(f.IN_CALENDAR::VARCHAR, 'n/a'))
FROM f CROSS JOIN v CROSS JOIN c
LEFT JOIN s ON TRUE;

-- The helpline forecast (2g_care_forecast.sql): every helpline queue forecast on every day of the test and of the 14
-- days after the data, each day spread over its 48 half-hours with the same calls (to the rounding of the half-hours);
-- the test knows what came and the forecast does not; every open half-hour has agents needed and, in the test, agents
-- on shift; SV_CARE agrees with the tables.
WITH r AS (
    SELECT MAX(IFF(FORECAST_RUN = 'Teste', DATEDIFF(day, FORECAST_FROM, FORECAST_TO) + 1, NULL)) AS TEST_DAYS,
           MAX(IFF(FORECAST_RUN <> 'Teste', DATEDIFF(day, FORECAST_FROM, FORECAST_TO) + 1, NULL)) AS NEXT_DAYS
    FROM SID_ANALYTICS.SEMANTIC.CARE_FORECAST_RUN
), q AS (
    SELECT COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.DIM_CARE_QUEUE WHERE IS_VOICE_QUEUE
), d AS (
    SELECT COUNT_IF(FORECAST_RUN = 'Teste') AS TEST_ROWS, COUNT_IF(FORECAST_RUN <> 'Teste') AS NEXT_ROWS,
           COUNT_IF(FORECAST_RUN = 'Teste' AND ROUTINE_CALLS IS NULL) AS TEST_UNKNOWN, COUNT_IF(FORECAST_RUN <> 'Teste' AND ROUTINE_CALLS IS NOT NULL) AS NEXT_KNOWN,
           SUM(FORECAST_CALLS) AS CALLS, SUM(ABS(FORECAST_CALLS - ROUTINE_CALLS)) / NULLIF(SUM(ROUTINE_CALLS), 0) AS ERR
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_FORECAST_DAY
), h AS (
    SELECT COUNT(*) AS N, SUM(FORECAST_CALLS) AS CALLS, COUNT_IF(IS_OPEN AND AGENTS_NEEDED < 1) AS OPEN_UNSTAFFED,
           COUNT_IF(FORECAST_RUN = 'Teste' AND IS_OPEN AND AGENTS_ON_SHIFT IS NULL) AS TEST_NO_ROSTER
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_FORECAST
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CARE METRICS care_forecast_days.forecast_new_calls, care_forecasts.open_half_hours)
)
SELECT IFF(COALESCE(d.TEST_ROWS = r.TEST_DAYS * q.N AND d.NEXT_ROWS = r.NEXT_DAYS * q.N AND d.TEST_UNKNOWN = 0 AND d.NEXT_KNOWN = 0
                    AND h.N = (d.TEST_ROWS + d.NEXT_ROWS) * 48 AND ABS(h.CALLS - d.CALLS) <= 0.001 * d.CALLS AND h.OPEN_UNSTAFFED = 0 AND h.TEST_NO_ROSTER = 0
                    AND d.ERR < 0.5 AND ABS(v.FORECAST_NEW_CALLS - d.CALLS) < 1, FALSE),
           'OK (helpline forecast): ' || q.N || ' queues, ' || r.TEST_DAYS || ' test days at ' || ROUND(100 * d.ERR, 1) || '% error by day, '
             || r.NEXT_DAYS || ' days ahead',
           'CHECK FAILED (helpline forecast): ' || COALESCE(d.TEST_ROWS::VARCHAR, 'n/a') || ' test and ' || COALESCE(d.NEXT_ROWS::VARCHAR, 'n/a')
             || ' forecast queue days for ' || COALESCE(q.N::VARCHAR, 'n/a') || ' queues; ' || COALESCE(h.N::VARCHAR, 'n/a') || ' half-hours; calls '
             || COALESCE(d.CALLS::VARCHAR, 'n/a') || ' by day vs ' || COALESCE(h.CALLS::VARCHAR, 'n/a') || ' by half-hour; open unstaffed '
             || COALESCE(h.OPEN_UNSTAFFED::VARCHAR, 'n/a') || ', test without roster ' || COALESCE(h.TEST_NO_ROSTER::VARCHAR, 'n/a') || '; error '
             || COALESCE(d.ERR::VARCHAR, 'n/a') || '; view ' || COALESCE(v.FORECAST_NEW_CALLS::VARCHAR, 'n/a'))
FROM r CROSS JOIN q CROSS JOIN d CROSS JOIN h
LEFT JOIN v ON TRUE;

-- The cost of AI (2h_ai_cost.sql): one row of assumptions with a price per credit and an agent's hour; each answer is
-- one request with its credits; the days run from the go-live to today; SV_AI_COST agrees with the views (which read
-- Snowflake's usage history, so an account where SnowTelco AI has not answered yet has none).
WITH p AS (
    SELECT COUNT(*) AS N, MIN(EUR_PER_CREDIT) AS EUR, MIN(AGENT_EUR_PER_HOUR) AS AGENT FROM SID_ANALYTICS.SEMANTIC.AI_COST_ASSUMPTION
), a AS (
    SELECT COUNT(*) AS N, COUNT(DISTINCT REQUEST_ID) AS KEYS_, COUNT_IF(CREDITS IS NULL OR CREDITS < 0) AS BAD FROM SID_ANALYTICS.SEMANTIC.FCT_AI_ANSWER
), d AS (
    SELECT COUNT(*) AS N, MIN(DAY) AS FIRST_DAY FROM SID_ANALYTICS.SEMANTIC.DIM_AI_DAY
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_AI_COST METRICS answers.answer_count)
)
SELECT IFF(COALESCE(p.N = 1 AND p.EUR > 0 AND p.AGENT > 0 AND a.N = a.KEYS_ AND a.BAD = 0 AND d.N > 0 AND COALESCE(v.ANSWER_COUNT, 0) = a.N, FALSE),
           'OK (cost of AI): ' || a.N || ' SnowTelco AI answers since ' || d.FIRST_DAY || ', at EUR ' || p.EUR || ' a credit',
           'CHECK FAILED (cost of AI): ' || COALESCE(p.N::VARCHAR, 'n/a') || ' assumption rows (EUR ' || COALESCE(p.EUR::VARCHAR, 'n/a') || ', agent hour '
             || COALESCE(p.AGENT::VARCHAR, 'n/a') || '); answers ' || COALESCE(a.N::VARCHAR, 'n/a') || ' (' || COALESCE(a.KEYS_::VARCHAR, 'n/a')
             || ' requests, ' || COALESCE(a.BAD::VARCHAR, 'n/a') || ' without credits); days ' || COALESCE(d.N::VARCHAR, 'n/a') || '; view '
             || COALESCE(v.ANSWER_COUNT::VARCHAR, 'n/a'))
FROM p CROSS JOIN a CROSS JOIN d
LEFT JOIN v ON TRUE;

-- The network anomaly radar (2j_network_anomalies.sql): one row per hexagon and day; the models checked exactly the days
-- of their windows and flagged nothing else; both models and the rule find at least two fifths of the answer key with
-- at least three in ten of their flags in it; the radar found most of the crowds that put days in the key; SV_NETWORK
-- counts what the table holds.
WITH t AS (
    SELECT COUNT(*) AS N, COUNT(DISTINCT H3_R6) AS HEXES, COUNT(DISTINCT DAY) AS DAYS, COUNT_IF(MODEL IS NOT NULL) AS CHECKED,
           COUNT_IF(USUAL_GB IS NULL OR USUAL_GB <= 0) AS NO_USUAL
    FROM SID_ANALYTICS.SEMANTIC.HEX_TRAFFIC_DAY
), o AS (
    SELECT COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.HEX_ANOMALY_OUTPUT
), f AS (
    SELECT COUNT(*) AS N, COUNT_IF((IS_FLAGGED OR IS_RULE_FLAGGED) AND NOT IS_CHECKED) AS FLAGGED_UNCHECKED, COUNT_IF(IS_FLAGGED) AS FLAGS
    FROM SID_ANALYTICS.SEMANTIC.FCT_HEX_ANOMALY_DAY
), g AS (
    SELECT MODEL, COUNT_IF(MODEL_RESULT = 'Acerto') / NULLIF(COUNT_IF(IS_IN_KEY), 0) AS MODEL_RECALL,
           COUNT_IF(MODEL_RESULT = 'Acerto') / NULLIF(COUNT_IF(IS_FLAGGED), 0) AS MODEL_PRECISION,
           COUNT_IF(RULE_RESULT = 'Acerto') / NULLIF(COUNT_IF(IS_IN_KEY), 0) AS RULE_RECALL,
           COUNT_IF(RULE_RESULT = 'Acerto') / NULLIF(COUNT_IF(IS_RULE_FLAGGED), 0) AS RULE_PRECISION
    FROM SID_ANALYTICS.SEMANTIC.FCT_HEX_ANOMALY_DAY WHERE IS_CHECKED GROUP BY MODEL
), e AS (
    SELECT COUNT_IF(IS_FOUND IS NOT NULL) AS WITH_KEY, COUNT_IF(IS_FOUND) AS FOUND
    FROM SID_ANALYTICS.SEMANTIC.FCT_ANOMALY_EVENT WHERE CATEGORY = 'Multidão' AND IS_CHECKED
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS hex_anomaly_days.anomaly_flags, hex_anomaly_days.anomaly_hex_days)
)
SELECT IFF(COALESCE(t.N = t.HEXES * t.DAYS AND t.NO_USUAL = 0 AND o.N = t.CHECKED AND f.N = t.N AND f.FLAGGED_UNCHECKED = 0
                    AND g.MODEL_RECALL >= 0.4 AND g.MODEL_PRECISION >= 0.3 AND g.RULE_RECALL >= 0.4 AND g.RULE_PRECISION >= 0.3
                    AND e.FOUND * 2 > e.WITH_KEY AND v.ANOMALY_FLAGS = f.FLAGS AND v.ANOMALY_HEX_DAYS = f.N, FALSE),
           'OK (anomaly radar): ' || t.HEXES || ' hexagons over ' || t.DAYS || ' days, ' || f.FLAGS || ' model flags; worst model recall '
             || ROUND(100 * g.MODEL_RECALL) || '% at ' || ROUND(100 * g.MODEL_PRECISION) || '% precision; ' || e.FOUND || ' of ' || e.WITH_KEY || ' crowds found',
           'CHECK FAILED (anomaly radar): ' || COALESCE(t.N::VARCHAR, 'n/a') || ' hexagon-days for ' || COALESCE(t.HEXES::VARCHAR, 'n/a') || ' hexagons x '
             || COALESCE(t.DAYS::VARCHAR, 'n/a') || ' days, ' || COALESCE(t.NO_USUAL::VARCHAR, 'n/a') || ' without a usual level; '
             || COALESCE(o.N::VARCHAR, 'n/a') || ' model rows for ' || COALESCE(t.CHECKED::VARCHAR, 'n/a') || ' checked; ' || COALESCE(f.FLAGGED_UNCHECKED::VARCHAR, 'n/a')
             || ' flags on unchecked days; recall/precision model ' || COALESCE(g.MODEL_RECALL::VARCHAR, 'n/a') || '/' || COALESCE(g.MODEL_PRECISION::VARCHAR, 'n/a')
             || ', rule ' || COALESCE(g.RULE_RECALL::VARCHAR, 'n/a') || '/' || COALESCE(g.RULE_PRECISION::VARCHAR, 'n/a') || '; crowds found '
             || COALESCE(e.FOUND::VARCHAR, 'n/a') || ' of ' || COALESCE(e.WITH_KEY::VARCHAR, 'n/a') || '; view ' || COALESCE(v.ANOMALY_FLAGS::VARCHAR, 'n/a'))
FROM t CROSS JOIN o CROSS JOIN f CROSS JOIN (SELECT MIN(MODEL_RECALL) AS MODEL_RECALL, MIN(MODEL_PRECISION) AS MODEL_PRECISION,
                                                  MIN(RULE_RECALL) AS RULE_RECALL, MIN(RULE_PRECISION) AS RULE_PRECISION FROM g) g
CROSS JOIN e
LEFT JOIN v ON TRUE;

-- Churn explained (2k_churn_explained.sql): the explained model scored the same test and decision rows as the current
-- model; it ranks better than chance and no better than the ceiling; every score's explanations add up to it, and each
-- customer's reasons multiply to their odds over the average customer's; the gain curves reach every leaver;
-- SV_NEXT_BEST_ACTION reads the same model.
WITH i AS (
    SELECT * FROM SID_ANALYTICS.SEMANTIC.CHURN_EXPLAINED_INFO
), n AS (
    SELECT (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_TEST) AS TEST_ROWS, (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_SCORE) AS SCORED,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_EXPLAINED) AS EXPLAINED
), r AS (
    SELECT COUNT(*) AS CUSTOMERS, COUNT_IF(N <> 7) AS NOT_SEVEN, MAX(ABS(LN(F) - LN(ODDS))) AS GAP
    FROM (SELECT x.CUSTOMER_ID, COUNT(*) AS N, EXP(SUM(x.CONTRIBUTION)) AS F, ANY_VALUE(e.ODDS_FACTOR) AS ODDS
          FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_REASON x JOIN SID_ANALYTICS.SEMANTIC.FCT_CHURN_EXPLAINED e ON e.CUSTOMER_ID = x.CUSTOMER_ID
          GROUP BY 1)
), gn AS (
    SELECT COUNT(*) AS N, COUNT_IF(PCT_CONTACTED = 100 AND ABS(PCT_LEAVERS - 100) > 0.001) AS SHORT FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_GAIN
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NEXT_BEST_ACTION METRICS explained_info.explained_auc, churn_explained.explained_customers)
)
SELECT IFF(COALESCE(i.TEST_ROWS = n.TEST_ROWS AND i.SCORED_CUSTOMERS = n.SCORED AND n.EXPLAINED = n.SCORED AND i.TEST_AUC BETWEEN 0.55 AND i.CEILING_TEST_AUC
                    AND i.TOP_DECILE_LIFT > 1 AND i.MAX_EXPLANATION_GAP < 0.0001 AND r.CUSTOMERS = n.SCORED AND r.NOT_SEVEN = 0 AND r.GAP < 0.0001
                    AND gn.N = 300 AND gn.SHORT = 0 AND v.EXPLAINED_AUC = i.TEST_AUC AND v.EXPLAINED_CUSTOMERS = n.SCORED, FALSE),
           'OK (churn explained): test AUC ' || i.TEST_AUC || ' against ' || i.CURRENT_TEST_AUC || ' (current) and ' || i.CEILING_TEST_AUC
             || ' (ceiling); ' || n.SCORED || ' customers explained, largest gap ' || TO_VARCHAR(i.MAX_EXPLANATION_GAP, 'TM9'),
           'CHECK FAILED (churn explained): test rows ' || COALESCE(i.TEST_ROWS::VARCHAR, 'n/a') || ' vs ' || COALESCE(n.TEST_ROWS::VARCHAR, 'n/a')
             || '; scored ' || COALESCE(i.SCORED_CUSTOMERS::VARCHAR, 'n/a') || ' vs ' || COALESCE(n.SCORED::VARCHAR, 'n/a') || ' (explained ' || COALESCE(n.EXPLAINED::VARCHAR, 'n/a')
             || '); AUC ' || COALESCE(i.TEST_AUC::VARCHAR, 'n/a') || ' (ceiling ' || COALESCE(i.CEILING_TEST_AUC::VARCHAR, 'n/a') || '); lift '
             || COALESCE(i.TOP_DECILE_LIFT::VARCHAR, 'n/a') || '; score gap ' || COALESCE(i.MAX_EXPLANATION_GAP::VARCHAR, 'n/a') || '; reasons for '
             || COALESCE(r.CUSTOMERS::VARCHAR, 'n/a') || ' customers, ' || COALESCE(r.NOT_SEVEN::VARCHAR, 'n/a') || ' without seven, gap '
             || COALESCE(r.GAP::VARCHAR, 'n/a') || '; gain rows ' || COALESCE(gn.N::VARCHAR, 'n/a') || ', ' || COALESCE(gn.SHORT::VARCHAR, 'n/a')
             || ' short; view ' || COALESCE(v.EXPLAINED_AUC::VARCHAR, 'n/a'))
FROM i CROSS JOIN n CROSS JOIN r CROSS JOIN gn
LEFT JOIN v ON TRUE;

-- Collections early warning (2l_collections_risk.sql): every open bill scored, with four reasons; the model ranks better
-- than the credit-rating rule and no better than the ceiling, and its drivers' shares add up to one; only the riskiest
-- tenth gets a treatment; every gain curve reaches all the dunning cases; SV_REVENUE reads the same bills.
WITH i AS (
    SELECT * FROM SID_ANALYTICS.SEMANTIC.COLLECTIONS_RISK_INFO
), k AS (
    SELECT COUNT(*) AS N, COUNT(DISTINCT BILL_ID) AS KEYS_, COUNT_IF(TREATMENT <> 'Nenhuma' AND RISK_DECILE < 10) AS TREATED_OUTSIDE,
           COUNT_IF(TREATMENT <> 'Nenhuma') AS TREATED, SUM(RISK_EUR) AS RISK_EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_RISK
), r AS (
    SELECT COUNT(*) AS BILLS, COUNT_IF(N <> 4) AS NOT_FOUR FROM (SELECT BILL_ID, COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_REASON GROUP BY 1)
), g AS (
    SELECT COUNT(DISTINCT MODEL) AS MODELS, COUNT_IF(PCT_CONTACTED = 100 AND ABS(PCT_DUNNING - 100) > 0.001) AS SHORT FROM SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_GAIN
), d AS (
    SELECT SUM(SHARE) AS SHARES FROM SID_ANALYTICS.SEMANTIC.FCT_COLLECTION_DRIVER
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS collection_risks.open_bills_scored, collection_model.collections_model_auc)
)
SELECT IFF(COALESCE(k.N = i.OPEN_BILLS AND k.N = k.KEYS_ AND r.BILLS = k.N AND r.NOT_FOUR = 0 AND k.TREATED_OUTSIDE = 0 AND k.TREATED > 0
                    AND i.MODEL_AUC > i.RULE_AUC AND i.MODEL_AUC <= i.CEILING_AUC AND i.MODEL_TOP_CAPTURE > i.RULE_TOP_CAPTURE
                    AND ABS(d.SHARES - 1) < 0.0001 AND g.MODELS = 3 AND g.SHORT = 0
                    AND v.OPEN_BILLS_SCORED = k.N AND v.COLLECTIONS_MODEL_AUC = i.MODEL_AUC, FALSE),
           'OK (collections early warning): ' || k.N || ' open bills scored, AUC ' || i.MODEL_AUC || ' against ' || i.RULE_AUC || ' (rule) and '
             || i.CEILING_AUC || ' (ceiling); ' || k.TREATED || ' bills to treat, EUR ' || ROUND(k.RISK_EUR / 1e6, 2) || ' M expected in dunning',
           'CHECK FAILED (collections early warning): ' || COALESCE(k.N::VARCHAR, 'n/a') || ' rows (' || COALESCE(k.KEYS_::VARCHAR, 'n/a') || ' bills) for '
             || COALESCE(i.OPEN_BILLS::VARCHAR, 'n/a') || ' open; reasons for ' || COALESCE(r.BILLS::VARCHAR, 'n/a') || ', ' || COALESCE(r.NOT_FOUR::VARCHAR, 'n/a')
             || ' without four; treated outside the top tenth ' || COALESCE(k.TREATED_OUTSIDE::VARCHAR, 'n/a') || '; AUC ' || COALESCE(i.MODEL_AUC::VARCHAR, 'n/a')
             || ' rule ' || COALESCE(i.RULE_AUC::VARCHAR, 'n/a') || ' ceiling ' || COALESCE(i.CEILING_AUC::VARCHAR, 'n/a') || '; driver shares '
             || COALESCE(d.SHARES::VARCHAR, 'n/a') || '; gain curves ' || COALESCE(g.MODELS::VARCHAR, 'n/a') || ', ' || COALESCE(g.SHORT::VARCHAR, 'n/a')
             || ' short; view ' || COALESCE(v.OPEN_BILLS_SCORED::VARCHAR, 'n/a'))
FROM i CROSS JOIN k CROSS JOIN r CROSS JOIN g CROSS JOIN d
LEFT JOIN v ON TRUE;

-- Resilience by value (2m_resilience.sql): one row per cable and site; every hardening proposed has a cost and a rank,
-- and none is proposed where it keeps nothing; the budget curve never falls; extra battery never darkens a site; ranked
-- by exposure, the first tenth of aerial kilometres held more of the latest year's lost customer-hours than ranked by
-- history; SV_NETWORK reads the same plan.
WITH a AS (
    SELECT COUNT(*) AS N, COUNT(DISTINCT ASSET_ID) AS KEYS_, COUNT_IF(HARDENING <> 'Nenhuma') AS HARDENED,
           COUNT_IF(HARDENING <> 'Nenhuma' AND (HARDENING_COST_EUR <= 0 OR VALUE_RANK IS NULL OR KEPT_CUSTOMER_HOURS_YEAR <= 0)) AS BAD
    FROM SID_ANALYTICS.SEMANTIC.FCT_RESILIENCE_ASSET
), c AS (
    SELECT COUNT_IF(D < 0) AS FALLS FROM (SELECT KEPT_CUSTOMER_HOURS_YEAR - LAG(KEPT_CUSTOMER_HOURS_YEAR) OVER (ORDER BY BUDGET_EUR) AS D FROM SID_ANALYTICS.SEMANTIC.FCT_RESILIENCE_CURVE)
), b AS (
    SELECT COUNT(*) AS N, COUNT_IF(SITES_STILL_DARK > SITES_DARK OR KEPT_SITE_HOURS > DARK_SITE_HOURS) AS BAD FROM SID_ANALYTICS.SEMANTIC.FCT_BATTERY_SCENARIO
), t AS (
    SELECT MAX(IFF(RANKING = 'Exposição', PCT_LOST, NULL)) AS EXPOSURE, MAX(IFF(RANKING = 'Histórico', PCT_LOST, NULL)) AS HISTORY
    FROM SID_ANALYTICS.SEMANTIC.FCT_RESILIENCE_BACKTEST WHERE PCT_KM = 10
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK METRICS resilience_assets.hardening_assets)
)
SELECT IFF(COALESCE(a.N > 0 AND a.N = a.KEYS_ AND a.HARDENED > 0 AND a.BAD = 0 AND c.FALLS = 0 AND b.N > 0 AND b.BAD = 0
                    AND t.EXPOSURE > t.HISTORY AND v.HARDENING_ASSETS = a.HARDENED, FALSE),
           'OK (resilience): ' || a.N || ' cables and sites, ' || a.HARDENED || ' to harden; the first 10% of aerial km by exposure held '
             || ROUND(t.EXPOSURE, 1) || '% of the latest year''s lost customer-hours, by history ' || ROUND(t.HISTORY, 1) || '%',
           'CHECK FAILED (resilience): ' || COALESCE(a.N::VARCHAR, 'n/a') || ' rows (' || COALESCE(a.KEYS_::VARCHAR, 'n/a') || ' assets), '
             || COALESCE(a.BAD::VARCHAR, 'n/a') || ' hardenings without a cost, rank or effect; curve falls ' || COALESCE(c.FALLS::VARCHAR, 'n/a')
             || '; battery rows ' || COALESCE(b.N::VARCHAR, 'n/a') || ', ' || COALESCE(b.BAD::VARCHAR, 'n/a') || ' bad; back-test exposure '
             || COALESCE(t.EXPOSURE::VARCHAR, 'n/a') || ' vs history ' || COALESCE(t.HISTORY::VARCHAR, 'n/a') || '; view ' || COALESCE(v.HARDENING_ASSETS::VARCHAR, 'n/a'))
FROM a CROSS JOIN c CROSS JOIN b CROSS JOIN t
LEFT JOIN v ON TRUE;

-- Data quality (2n_data_quality.sql): one rule per kind of known defect (late roaming aside), the findings add up to the
-- rules; the detectors are precise (99% or more of the findings are known defects) and find most of them (95%); each
-- data metric function counts what its detector finds (the duplicate count both kinds of copy, within 0.1%); every
-- column of our personal-data list is tagged; SV_DATA_OFFICE reads the same findings.
WITH k AS (
    SELECT COUNT(DISTINCT DEFECT_TYPE || SID_TABLE) AS KINDS FROM SID_ANALYTICS.SEMANTIC.KNOWN_DEFECT WHERE DEFECT_CLASS <> 'Late usage'
), r AS (
    SELECT COUNT(*) AS RULES, SUM(FINDINGS) AS FINDINGS, SUM(TRUE_FINDINGS) AS TRUE_, SUM(KNOWN_DEFECTS) AS KNOWN,
           COUNT_IF(DMF_COUNT IS NOT NULL AND DEFECT_CLASS <> 'Duplicate' AND DMF_COUNT <> FINDINGS) AS DMF_OFF,
           MAX(IFF(DEFECT_CLASS = 'Duplicate', DMF_COUNT, NULL)) AS DUP_DMF, SUM(IFF(DEFECT_CLASS = 'Duplicate', FINDINGS, 0)) AS DUP_FOUND,
           COUNT(DMF_COUNT) AS WITH_DMF
    FROM SID_ANALYTICS.SEMANTIC.FCT_DQ_RULE
), f AS (
    SELECT COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.FCT_DQ_FINDING
), p AS (
    SELECT COUNT(*) AS N, COUNT_IF(NOT IS_TAGGED AND ROWS_HELD > 0 AND AGREEMENT <> 'Só o classificador') AS UNTAGGED, COUNT_IF(AGREEMENT = 'Ambos') AS BOTH_
    FROM SID_ANALYTICS.SEMANTIC.FCT_PII_COLUMN
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DATA_OFFICE METRICS dq_rules.dq_findings_total, dq_findings.finding_count)
)
SELECT IFF(COALESCE(r.RULES = k.KINDS AND r.FINDINGS = f.N AND r.TRUE_ >= 0.99 * r.FINDINGS AND r.TRUE_ >= 0.95 * r.KNOWN AND r.DMF_OFF = 0 AND r.WITH_DMF >= 10
                    AND ABS(r.DUP_DMF - r.DUP_FOUND) <= 0.001 * r.DUP_FOUND AND p.N > 0 AND p.UNTAGGED = 0 AND p.BOTH_ > 0
                    AND v.DQ_FINDINGS_TOTAL = f.N AND v.FINDING_COUNT = f.N, FALSE),
           'OK (data quality): ' || r.RULES || ' rules, ' || f.N || ' findings, precision ' || ROUND(r.TRUE_ / r.FINDINGS, 4) || ', recall '
             || ROUND(r.TRUE_ / r.KNOWN, 4) || '; ' || r.WITH_DMF || ' rules with a data metric function, all agreeing; ' || p.N || ' personal-data columns',
           'CHECK FAILED (data quality): ' || COALESCE(r.RULES::VARCHAR, 'n/a') || ' rules for ' || COALESCE(k.KINDS::VARCHAR, 'n/a') || ' kinds; findings '
             || COALESCE(r.FINDINGS::VARCHAR, 'n/a') || ' vs ' || COALESCE(f.N::VARCHAR, 'n/a') || ' rows, ' || COALESCE(r.TRUE_::VARCHAR, 'n/a') || ' true of '
             || COALESCE(r.KNOWN::VARCHAR, 'n/a') || ' known; DMFs off ' || COALESCE(r.DMF_OFF::VARCHAR, 'n/a') || ' (duplicates ' || COALESCE(r.DUP_DMF::VARCHAR, 'n/a')
             || ' vs ' || COALESCE(r.DUP_FOUND::VARCHAR, 'n/a') || '); personal data ' || COALESCE(p.N::VARCHAR, 'n/a') || ' columns, ' || COALESCE(p.UNTAGGED::VARCHAR, 'n/a')
             || ' untagged; view ' || COALESCE(v.DQ_FINDINGS_TOTAL::VARCHAR, 'n/a'))
FROM k CROSS JOIN r CROSS JOIN f CROSS JOIN p
LEFT JOIN v ON TRUE;

-- Golden record and audiences (2o_golden_record.sql): one golden record per customer; three channels for every active
-- customer; a channel reaches no one who has not consented, and the stewards' fixes never reach fewer than the contacts
-- as recorded, in the latest month or any other; SV_CUSTOMER_BASE reads the same records.
WITH g AS (
    SELECT COUNT(*) AS N, COUNT(DISTINCT CUSTOMER_ID) AS KEYS_, COUNT_IF(STATUS = 'Ativo') AS ACTIVE, COUNT_IF(NOT IS_CLEAN) AS WITH_FINDINGS
    FROM SID_ANALYTICS.SEMANTIC.FCT_GOLDEN_RECORD
), d AS (
    SELECT COUNT(*) AS N, COUNT_IF(STATUS = 'Ativo') AS ACTIVE FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER
), a AS (
    SELECT COUNT(*) AS N, COUNT_IF(REACHES_AS_RECORDED AND NOT HAS_CONSENT) + COUNT_IF(REACHES_AFTER_FIX AND NOT HAS_CONSENT) AS WITHOUT_CONSENT,
           COUNT_IF(REACHES_AS_RECORDED AND NOT REACHES_AFTER_FIX) AS LOST_BY_FIX, COUNT_IF(REACHES_AFTER_FIX) - COUNT_IF(REACHES_AS_RECORDED) AS WON_BACK
    FROM SID_ANALYTICS.SEMANTIC.FCT_REACHABLE_AUDIENCE
), m AS (
    SELECT COUNT(*) AS N, COUNT_IF(REACHED_AFTER_FIX < REACHED_AS_RECORDED OR REACHED_AS_RECORDED > CONSENTED OR WITH_CONTACT > CONSENTED) AS BAD
    FROM SID_ANALYTICS.SEMANTIC.FCT_AUDIENCE_MONTH
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE METRICS golden_records.golden_customers, reachable_audiences.audience_reached_after_fix)
)
SELECT IFF(COALESCE(g.N = d.N AND g.N = g.KEYS_ AND g.ACTIVE = d.ACTIVE AND a.N = 3 * d.ACTIVE AND a.WITHOUT_CONSENT = 0 AND a.LOST_BY_FIX = 0
                    AND m.N > 0 AND m.BAD = 0 AND v.GOLDEN_CUSTOMERS = g.N
                    AND v.AUDIENCE_REACHED_AFTER_FIX = (SELECT COUNT_IF(REACHES_AFTER_FIX) FROM SID_ANALYTICS.SEMANTIC.FCT_REACHABLE_AUDIENCE), FALSE),
           'OK (golden record): ' || g.N || ' customers, ' || g.WITH_FINDINGS || ' with a finding on their record; the fixes win back '
             || a.WON_BACK || ' channel contacts in the latest month',
           'CHECK FAILED (golden record): ' || COALESCE(g.N::VARCHAR, 'n/a') || ' records (' || COALESCE(g.KEYS_::VARCHAR, 'n/a') || ' customers) for '
             || COALESCE(d.N::VARCHAR, 'n/a') || '; audience rows ' || COALESCE(a.N::VARCHAR, 'n/a') || ' for ' || COALESCE(d.ACTIVE::VARCHAR, 'n/a') || ' active, '
             || COALESCE(a.WITHOUT_CONSENT::VARCHAR, 'n/a') || ' reached without consent, ' || COALESCE(a.LOST_BY_FIX::VARCHAR, 'n/a') || ' lost by a fix; months '
             || COALESCE(m.N::VARCHAR, 'n/a') || ', ' || COALESCE(m.BAD::VARCHAR, 'n/a') || ' bad; view ' || COALESCE(v.GOLDEN_CUSTOMERS::VARCHAR, 'n/a'))
FROM g CROSS JOIN d CROSS JOIN a CROSS JOIN m
LEFT JOIN v ON TRUE;

-- Tourism and mobility (2p_mobility_product.sql): what is published and withheld adds up to the visitor data; no cell
-- published on its own is under 100 visitor-site-days, and no pool of fewer than two countries is published; the data
-- product holds exactly the published cells and the crowds, its sampled days behind the aggregation policy.
WITH s AS (
    SELECT SUM(VISITOR_SITE_DAYS) AS N FROM SID_ANALYTICS.SEMANTIC.FCT_ROAMING_VISITOR_DAY
), m AS (
    SELECT SUM(IFF(DISCLOSURE IN ('Publicado', 'Retido'), AVG_DAY_VISITOR_SITE_DAYS * SAMPLE_DAYS, 0)) AS ACCOUNTED,
           COUNT_IF(IS_PUBLISHED) AS PUBLISHED, COUNT_IF(IS_PUBLISHED AND AVG_DAY_VISITOR_SITE_DAYS < 100) AS SMALL,
           COUNT_IF(IS_PUBLISHED AND HOME_COUNTRY = 'Outros países' AND COUNTRIES < 2) AS LONE_POOLS, COUNT_IF(DISCLOSURE = 'Retido') AS WITHHELD
    FROM SID_ANALYTICS.SEMANTIC.FCT_MOBILITY_MONTH
), p AS (
    SELECT (SELECT COUNT(*) FROM SID_PRODUCTS.MOBILITY.VISITOR_MONTH) AS MONTH_ROWS, (SELECT COUNT(*) FROM SID_PRODUCTS.MOBILITY.EVENT_FOOTPRINT) AS EVENT_ROWS,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_EVENT_FOOTPRINT) AS EVENTS,
           (SELECT COUNT(*) FROM TABLE(SID_PRODUCTS.INFORMATION_SCHEMA.POLICY_REFERENCES(REF_ENTITY_NAME => 'SID_PRODUCTS.MOBILITY.VISITOR_DAY', REF_ENTITY_DOMAIN => 'TABLE'))
            WHERE POLICY_KIND = 'AGGREGATION_POLICY') AS POLICIES
)
SELECT IFF(COALESCE(ABS(m.ACCOUNTED - s.N) <= 0.0001 * s.N AND m.SMALL = 0 AND m.LONE_POOLS = 0 AND p.MONTH_ROWS = m.PUBLISHED AND p.EVENT_ROWS = p.EVENTS
                    AND p.EVENTS > 0 AND p.POLICIES = 1, FALSE),
           'OK (mobility product): ' || m.PUBLISHED || ' cells published, ' || m.WITHHELD || ' withheld, adding up to the '
             || s.N || ' visitor-site-days sampled; ' || p.EVENTS || ' crowd footprints; the sampled days behind an aggregation policy',
           'CHECK FAILED (mobility product): published and withheld ' || COALESCE(ROUND(m.ACCOUNTED)::VARCHAR, 'n/a') || ' vs ' || COALESCE(s.N::VARCHAR, 'n/a')
             || ' sampled; ' || COALESCE(m.SMALL::VARCHAR, 'n/a') || ' small cells and ' || COALESCE(m.LONE_POOLS::VARCHAR, 'n/a') || ' lone pools published; product '
             || COALESCE(p.MONTH_ROWS::VARCHAR, 'n/a') || ' cells for ' || COALESCE(m.PUBLISHED::VARCHAR, 'n/a') || ', ' || COALESCE(p.EVENT_ROWS::VARCHAR, 'n/a')
             || ' crowds for ' || COALESCE(p.EVENTS::VARCHAR, 'n/a') || '; aggregation policies ' || COALESCE(p.POLICIES::VARCHAR, 'n/a'))
FROM s CROSS JOIN m CROSS JOIN p;

-- Competitive churn (2q_competitive_churn.sql): DIGI's measured share of our mobile leavers is within a point of the rule
-- the data was built with in every segment and brand with 1,000 leavers or more, and nil for businesses; every profiled
-- customer has an exposure; the matching scenarios cover the customers DIGI has a comparable offer for; SV_CUSTOMER_BASE
-- reads the same exposure.
WITH c AS (
    SELECT COUNT_IF(PORTS >= 1000 AND ABS(DIFFERENCE) > 0.01) AS OFF_RULE, COUNT_IF(SEGMENT_CODE IN ('SOHO', 'SME', 'CORP', 'PUB') AND DIGI_PORTS > 0) AS BUSINESS_TO_DIGI,
           MAX(ABS(DIFFERENCE)) AS WORST, COUNT(*) AS GROUPS_
    FROM SID_ANALYTICS.SEMANTIC.FCT_DIGI_RULE_CHECK
), e AS (
    SELECT COUNT(*) AS N, COUNT_IF(DIGI_PRICE_EUR IS NOT NULL) AS MATCHABLE, SUM(DIGI_PROBABILITY_YEAR) AS LEAVERS FROM SID_ANALYTICS.SEMANTIC.FCT_RIVAL_EXPOSURE
), s AS (
    SELECT COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.FCT_CHURN_SCORE
), m AS (
    SELECT COUNT(*) AS N, MAX(IFF(SCENARIO = 'Todos', CUSTOMERS, NULL)) AS ALL_CUSTOMERS FROM SID_ANALYTICS.SEMANTIC.FCT_DIGI_MATCH
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_CUSTOMER_BASE METRICS rival_exposure.exposed_customers)
)
SELECT IFF(COALESCE(c.GROUPS_ > 0 AND c.OFF_RULE = 0 AND c.BUSINESS_TO_DIGI = 0 AND e.N = s.N AND m.N = 3 AND m.ALL_CUSTOMERS = e.MATCHABLE
                    AND v.EXPOSED_CUSTOMERS = e.N, FALSE),
           'OK (competitive churn): DIGI''s share within ' || ROUND(100 * c.WORST, 2) || ' points of the rule in every segment; ' || e.N
             || ' customers exposed, ' || ROUND(e.LEAVERS) || ' expected to leave to DIGI within a year',
           'CHECK FAILED (competitive churn): ' || COALESCE(c.OFF_RULE::VARCHAR, 'n/a') || ' segments off the rule (worst ' || COALESCE(c.WORST::VARCHAR, 'n/a')
             || '), ' || COALESCE(c.BUSINESS_TO_DIGI::VARCHAR, 'n/a') || ' business segments lost to DIGI; exposure ' || COALESCE(e.N::VARCHAR, 'n/a') || ' for '
             || COALESCE(s.N::VARCHAR, 'n/a') || ' scored; scenarios ' || COALESCE(m.N::VARCHAR, 'n/a') || ', all ' || COALESCE(m.ALL_CUSTOMERS::VARCHAR, 'n/a')
             || ' vs ' || COALESCE(e.MATCHABLE::VARCHAR, 'n/a') || ' matchable; view ' || COALESCE(v.EXPOSED_CUSTOMERS::VARCHAR, 'n/a'))
FROM c CROSS JOIN e CROSS JOIN s CROSS JOIN m
LEFT JOIN v ON TRUE;

-- Model monitoring (2r_model_monitoring.sql): both models are monitored month by month, their decision month included;
-- where outcomes are known the monitor's AUC agrees with our SQL's to 0.002 and stays within 0.05 of the test AUC;
-- the drift table covers every column of both monitors; SV_DATA_OFFICE reads the same months.
WITH h AS (
    SELECT COUNT(DISTINCT MODEL_NAME) AS MODELS, COUNT_IF(SAMPLE_ROLE = 'Decisão') AS DECISIONS, COUNT_IF(OUTCOMES_KNOWN > 0) AS WITH_OUTCOMES,
           COUNT_IF(OUTCOMES_KNOWN > 0 AND (MONITOR_AUC IS NULL OR ABS(MONITOR_AUC - SQL_AUC) > 0.002)) AS DISAGREE,
           COUNT_IF(OUTCOMES_KNOWN > 0 AND MONITOR_AUC < TEST_AUC - 0.05) AS FELL, COUNT(*) AS N
    FROM SID_ANALYTICS.SEMANTIC.FCT_MODEL_HEALTH
), d AS (
    SELECT COUNT(DISTINCT MODEL_NAME || COLUMN_NAME) AS COLS FROM SID_ANALYTICS.SEMANTIC.FCT_MODEL_FEATURE_DRIFT
), c AS (
    SELECT COUNT(*) AS COLS FROM SID_ANALYTICS.INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = 'SEMANTIC' AND ((TABLE_NAME = 'COLLECTIONS_MONITOR_SOURCE' AND COLUMN_NAME NOT IN ('BILL_ID', 'SCORED_TS', 'SAMPLE_ROLE', 'WENT_TO_DUNNING'))
                                      OR (TABLE_NAME = 'CHURN_MONITOR_SOURCE' AND COLUMN_NAME NOT IN ('ROW_ID', 'SCORED_TS', 'SAMPLE_ROLE', 'CHURNED_NEXT_2M')))
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_DATA_OFFICE METRICS model_health.model_rows_scored)
)
SELECT IFF(COALESCE(h.MODELS = 2 AND h.DECISIONS = 2 AND h.WITH_OUTCOMES > 0 AND h.DISAGREE = 0 AND h.FELL = 0 AND d.COLS = c.COLS AND c.COLS > 0
                    AND v.MODEL_ROWS_SCORED = (SELECT SUM(ROWS_SCORED) FROM SID_ANALYTICS.SEMANTIC.FCT_MODEL_HEALTH), FALSE),
           'OK (model monitoring): 2 models over ' || h.N || ' model-months; the monitors'' AUC agrees with ours in all ' || h.WITH_OUTCOMES
             || ' months with outcomes; drift on ' || d.COLS || ' columns',
           'CHECK FAILED (model monitoring): ' || COALESCE(h.MODELS::VARCHAR, 'n/a') || ' models, ' || COALESCE(h.DECISIONS::VARCHAR, 'n/a') || ' decision months, '
             || COALESCE(h.DISAGREE::VARCHAR, 'n/a') || ' months where the monitor disagrees, ' || COALESCE(h.FELL::VARCHAR, 'n/a') || ' with the AUC fallen; drift columns '
             || COALESCE(d.COLS::VARCHAR, 'n/a') || ' of ' || COALESCE(c.COLS::VARCHAR, 'n/a') || '; view ' || COALESCE(v.MODEL_ROWS_SCORED::VARCHAR, 'n/a'))
FROM h CROSS JOIN d CROSS JOIN c
LEFT JOIN v ON TRUE;

-- Contested bills (2s_disputes.sql): one row per SID billing dispute, each with a kind, an outcome, a customer and the
-- contested bill's month; what SID's text says agrees with the answer key on the kind, the amount, the outcome, the
-- goodwill, the credit and the escalation of every one; SV_SERVICE_QUALITY reads the same contestations.
WITH d AS (
    SELECT COUNT(*) AS N, COUNT_IF(f.KIND_CODE IS NULL OR f.OUTCOME IS NULL OR f.CUSTOMER_ID IS NULL OR f.BILL_MONTH IS NULL) AS INCOMPLETE,
           COUNT_IF(w.DISPUTE_N IS NULL) AS NOT_IN_KEY,
           COUNT_IF(f.KIND_CODE <> w.KIND OR f.CONTESTED_EUR <> ROUND(w.CONTESTED_NET, 2) OR f.HAS_GOODWILL <> w.GOODWILL
                    OR ABS(f.CREDIT_EUR - ROUND(w.CREDIT_NET, 2)) > 0.005 OR f.IS_ESCALATED <> (w.ESCALATED_TS IS NOT NULL)
                    OR f.OUTCOME <> COALESCE(DECODE(w.OUTCOME, 'PROCEDENTE', 'Procedente', 'PARCIAL', 'Parcialmente procedente', 'IMPROCEDENTE', 'Improcedente'),
                                             'Em análise')) AS DISAGREE
    FROM SID_ANALYTICS.SEMANTIC.FCT_DISPUTE f
    LEFT JOIN SID_RAW.SYNTH.W_DISPUTE w ON w.DISPUTE_N = f.DISPUTE_ID - 4200000000000000
), s AS (
    SELECT COUNT(*) AS N FROM SID_ANALYTICS.CUSTOMER.CUSTOMER_BILLING_DISPUTE
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS disputes.dispute_count)
)
SELECT IFF(COALESCE(d.N > 0 AND d.N = s.N AND d.INCOMPLETE = 0 AND d.NOT_IN_KEY = 0 AND d.DISAGREE = 0 AND v.DISPUTE_COUNT = d.N, FALSE),
           'OK (contested bills): ' || d.N || ' contestations, every one agreeing with the answer key',
           'CHECK FAILED (contested bills): ' || COALESCE(d.N::VARCHAR, 'n/a') || ' rows for ' || COALESCE(s.N::VARCHAR, 'n/a') || ' SID disputes; '
             || COALESCE(d.INCOMPLETE::VARCHAR, 'n/a') || ' incomplete, ' || COALESCE(d.NOT_IN_KEY::VARCHAR, 'n/a') || ' not in the answer key, '
             || COALESCE(d.DISAGREE::VARCHAR, 'n/a') || ' disagreeing with it; view ' || COALESCE(v.DISPUTE_COUNT::VARCHAR, 'n/a'))
FROM d CROSS JOIN s
LEFT JOIN v ON TRUE;

-- Bills right first time (2sa_bills_right.sql): the checks for a fee billed twice and a bill after the contract ended find
-- every such error the data was built with and nothing else; the check for a missing discount finds at least 90% of them,
-- with at least 95% of its findings real; the months add up to the checks; SV_SERVICE_QUALITY reads the same findings.
WITH c AS (
    SELECT COUNT(*) AS N, COUNT_IF(CHECK_CODE IN ('BR-01', 'BR-02') AND (PRECISION < 0.999 OR RECALL < 0.999)) AS EXACT_OFF,
           COUNT_IF(CHECK_CODE = 'BR-03' AND (PRECISION < 0.95 OR RECALL < 0.90)) AS DISCOUNT_OFF,
           SUM(FINDINGS) AS FINDINGS, MIN(PRECISION) AS MIN_PRECISION, MIN(RECALL) AS MIN_RECALL
    FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_CHECK
), m AS (
    SELECT SUM(FINDINGS) AS FINDINGS FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_CHECK_MONTH
), f AS (
    SELECT COUNT_IF(ISSUE_MONTH IS NULL) AS NO_MONTH FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_CHECK_FINDING
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS bill_checks.check_findings)
)
SELECT IFF(COALESCE(c.N = 3 AND c.EXACT_OFF = 0 AND c.DISCOUNT_OFF = 0 AND m.FINDINGS = c.FINDINGS - f.NO_MONTH AND v.CHECK_FINDINGS = c.FINDINGS, FALSE),
           'OK (bills right first time): ' || c.FINDINGS || ' findings; precision at least ' || ROUND(100 * c.MIN_PRECISION, 1) || '%, recall at least '
             || ROUND(100 * c.MIN_RECALL, 1) || '%',
           'CHECK FAILED (bills right first time): ' || COALESCE(c.N::VARCHAR, 'n/a') || ' checks; ' || COALESCE(c.EXACT_OFF::VARCHAR, 'n/a') || ' exact checks off, '
             || COALESCE(c.DISCOUNT_OFF::VARCHAR, 'n/a') || ' discount check off; months ' || COALESCE(m.FINDINGS::VARCHAR, 'n/a') || ' vs '
             || COALESCE(c.FINDINGS::VARCHAR, 'n/a') || '; view ' || COALESCE(v.CHECK_FINDINGS::VARCHAR, 'n/a'))
FROM c CROSS JOIN m CROSS JOIN f
LEFT JOIN v ON TRUE;

-- Goodwill that pays (2sb_goodwill.sql): in every group of the experiment with 500 contestations or more, the share taken
-- further is within 3.5 standard errors of the rule the data was built with (the error of a share of that many
-- contestations at the rule's rate: from 0.5 points for the largest group to 5.6 for a group of 500); for each of the
-- four kinds of correct charge, an on-time rejection with a goodwill credit is taken further less often than one
-- without; no policy row is negative; SV_SERVICE_QUALITY reads the same experiment.
WITH g AS (
    SELECT DISPUTES, ABS(ESCALATION_RATE - RULE_ESCALATION_RATE) AS GAP,
           ABS(ESCALATION_RATE - RULE_ESCALATION_RATE) / NULLIF(SQRT(RULE_ESCALATION_RATE * (1 - RULE_ESCALATION_RATE) / DISPUTES), 0) AS Z
    FROM SID_ANALYTICS.SEMANTIC.FCT_GOODWILL_TEST
), t AS (
    SELECT COUNT(*) AS GROUPS_, COUNT_IF(DISPUTES >= 500 AND (Z IS NULL OR Z > 3.5)) AS OFF_RULE,
           MAX(IFF(DISPUTES >= 500, GAP, NULL)) AS WORST, MAX(IFF(DISPUTES >= 500, Z, NULL)) AS WORST_Z, SUM(DISPUTES) AS DISPUTES
    FROM g
), e AS (
    SELECT COUNT(*) AS KINDS, COUNT_IF(NOT (R_GOODWILL < R_NONE)) AS NO_EFFECT
    FROM (SELECT KIND_CODE, MAX(IFF(HAS_GOODWILL, ESCALATION_RATE, NULL)) AS R_GOODWILL, MAX(IFF(NOT HAS_GOODWILL, ESCALATION_RATE, NULL)) AS R_NONE
          FROM SID_ANALYTICS.SEMANTIC.FCT_GOODWILL_TEST
          WHERE NOT IS_BILLING_ERROR_KIND AND OUTCOME = 'Improcedente' AND ANSWER = 'No prazo'
          GROUP BY 1)
), p AS (
    SELECT SUM(GOODWILL_COMPLAINTS_AVOIDED) AS AVOIDED, COUNT_IF(GOODWILL_COMPLAINTS_AVOIDED < 0 OR ON_TIME_COMPLAINTS_AVOIDED < 0) AS NEGATIVE
    FROM SID_ANALYTICS.SEMANTIC.FCT_GOODWILL_POLICY
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS goodwill_test.test_disputes)
)
SELECT IFF(COALESCE(t.GROUPS_ > 0 AND t.OFF_RULE = 0 AND e.KINDS = 4 AND e.NO_EFFECT = 0 AND p.AVOIDED > 0 AND p.NEGATIVE = 0
                    AND v.TEST_DISPUTES = t.DISPUTES, FALSE),
           'OK (goodwill): every group of 500 or more within ' || ROUND(t.WORST_Z, 2) || ' standard errors of the rule (at most '
             || ROUND(100 * t.WORST, 2) || ' points); a goodwill credit lowers escalation for all 4 kinds of correct charge',
           'CHECK FAILED (goodwill): ' || COALESCE(t.OFF_RULE::VARCHAR, 'n/a') || ' groups off the rule (worst ' || COALESCE(ROUND(t.WORST_Z, 2)::VARCHAR, 'n/a')
             || ' standard errors, ' || COALESCE(ROUND(100 * t.WORST, 2)::VARCHAR, 'n/a') || ' points); '
             || COALESCE(e.NO_EFFECT::VARCHAR, 'n/a') || ' of ' || COALESCE(e.KINDS::VARCHAR, 'n/a') || ' kinds without an effect; '
             || COALESCE(p.NEGATIVE::VARCHAR, 'n/a') || ' negative policy rows; view ' || COALESCE(v.TEST_DISPUTES::VARCHAR, 'n/a'))
FROM t CROSS JOIN e CROSS JOIN p
LEFT JOIN v ON TRUE;

-- Complaints back to plan (2sc_complaints_plan.sql): every written complaint has a source, which agrees with the answer
-- key complaint by complaint; the plan covers every month with a target up to the data and adds up to their complaints;
-- the lever that checks the bills avoids exactly the complaints from contestations of real billing errors; no lever is
-- negative; every trigger has events; SV_SERVICE_QUALITY reads the same plan.
WITH s AS (
    SELECT COUNT(*) AS N, COUNT_IF(w.COMPLAINT_N IS NULL) AS NOT_IN_KEY, COUNT_IF(s.IS_FROM_BILLING_ERROR) AS FROM_ERRORS,
           COUNT_IF(s.SOURCE_CODE <> CASE w.SOURCE_KIND WHEN 'CONTESTACAO' THEN IFF(s.IS_FROM_BILLING_ERROR, 'ERRO_FATURACAO', 'COBRANCA_CORRETA')
                                                         WHEN 'VENDA_PORTA_A_PORTA' THEN 'PORTA_A_PORTA' WHEN 'ATUALIZACAO_PRECO' THEN 'CARTA_PRECOS'
                                                         WHEN 'PORTABILIDADE_IN' THEN 'PORTABILIDADE' WHEN 'PORTABILIDADE_OUT' THEN 'PORTABILIDADE'
                                                         ELSE w.SOURCE_KIND END) AS DISAGREE
    FROM SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT_SOURCE s
    LEFT JOIN SID_RAW.SYNTH.W_COMPLAINT w ON w.COMPLAINT_N = s.COMPLAINT_ID - 6400000000000000
), c AS (
    SELECT COUNT(*) AS N, COUNT_IF(FILED_MONTH >= (SELECT MIN(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT_PLAN)) AS SINCE_PLAN
    FROM SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT
), p AS (
    SELECT COUNT(*) AS MONTHS_, SUM(COMPLAINTS) AS COMPLAINTS FROM SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT_PLAN
), t AS (
    SELECT COUNT(*) AS N, COUNT_IF(EVENTS = 0) AS EMPTY FROM SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT_TRIGGER
), l AS (
    SELECT SUM(IFF(LEVER_CODE = 'FATURA_CERTA', COMPLAINTS_AVOIDED, 0)) AS BILLS, COUNT_IF(COMPLAINTS_AVOIDED < 0 OR CREDIT_COST_EUR < 0) AS NEGATIVE
    FROM SID_ANALYTICS.SEMANTIC.FCT_COMPLAINT_LEVER
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS complaint_plan.complaints_filed)
)
SELECT IFF(COALESCE(s.N > 0 AND s.N = c.N AND s.NOT_IN_KEY = 0 AND s.DISAGREE = 0 AND p.MONTHS_ > 0 AND p.COMPLAINTS = c.SINCE_PLAN
                    AND t.N = 6 AND t.EMPTY = 0 AND l.BILLS = s.FROM_ERRORS AND l.NEGATIVE = 0 AND v.COMPLAINTS_FILED = p.COMPLAINTS, FALSE),
           'OK (complaints back to plan): ' || s.N || ' complaints, every source as in the answer key; ' || p.MONTHS_ || ' months against the plan; '
             || s.FROM_ERRORS || ' complaints the bill checks avoid',
           'CHECK FAILED (complaints back to plan): ' || COALESCE(s.N::VARCHAR, 'n/a') || ' sources for ' || COALESCE(c.N::VARCHAR, 'n/a') || ' complaints, '
             || COALESCE(s.DISAGREE::VARCHAR, 'n/a') || ' disagreeing with the answer key; plan ' || COALESCE(p.COMPLAINTS::VARCHAR, 'n/a') || ' vs '
             || COALESCE(c.SINCE_PLAN::VARCHAR, 'n/a') || '; triggers ' || COALESCE(t.N::VARCHAR, 'n/a') || '; bill lever ' || COALESCE(l.BILLS::VARCHAR, 'n/a')
             || ' vs ' || COALESCE(s.FROM_ERRORS::VARCHAR, 'n/a') || '; view ' || COALESCE(v.COMPLAINTS_FILED::VARCHAR, 'n/a'))
FROM s CROSS JOIN c CROSS JOIN p CROSS JOIN t CROSS JOIN l
LEFT JOIN v ON TRUE;

-- Installs within 10 days (2ta_installs.sql): one row per sign-up with an installation; the target day known on the
-- order day flags exactly the installs that went past 10 days; every complaint about a late installation the data was
-- built with is matched to its order, and nothing else; the months add up; SV_SERVICE_QUALITY reads the same installs.
WITH i AS (
    SELECT COUNT(*) AS N, COUNT_IF(IS_KNOWN_AT_ORDER <> IS_OVER_10_DAYS) AS FLAG_OFF, COUNT_IF(IS_OVER_10_DAYS) AS LATE,
           COUNT_IF(HAS_COMPLAINT) AS COMPLAINTS, COUNT_IF(HAS_COMPLAINT AND NOT IS_OVER_10_DAYS) AS STRAY
    FROM SID_ANALYTICS.SEMANTIC.FCT_INSTALL
), o AS (
    SELECT COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.FCT_ORDER WHERE ORDER_TYPE = 'Adesão' AND NEEDS_INSTALLATION
), k AS (
    SELECT COUNT(*) AS N,
           COUNT_IF(f.ORDER_ID IS NULL) AS UNMATCHED
    FROM SID_RAW.SYNTH.W_COMPLAINT w
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_INSTALL f ON f.ORDER_ID = w.SOURCE_N + 2200000000000000 AND f.COMPLAINT_ID = w.COMPLAINT_N + 6400000000000000
    WHERE w.SOURCE_KIND = 'INSTALACAO_LENTA'
), m AS (
    SELECT SUM(INSTALLS) AS N FROM SID_ANALYTICS.SEMANTIC.FCT_INSTALL_MONTH
), n AS (
    SELECT COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.FCT_INSTALL WHERE ORDER_MONTH IS NOT NULL
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS installs.install_count)
)
SELECT IFF(COALESCE(i.N > 0 AND i.N = o.N AND i.FLAG_OFF = 0 AND i.STRAY = 0 AND k.N > 0 AND k.UNMATCHED = 0 AND i.COMPLAINTS = k.N AND m.N = n.N
                    AND v.INSTALL_COUNT = i.N, FALSE),
           'OK (installs within 10 days): ' || i.N || ' installs, ' || i.LATE || ' past 10 days, every one known on the order day; '
             || k.N || ' complaints, every one matched to its order',
           'CHECK FAILED (installs within 10 days): ' || COALESCE(i.N::VARCHAR, 'n/a') || ' installs for ' || COALESCE(o.N::VARCHAR, 'n/a') || ' orders; '
             || COALESCE(i.FLAG_OFF::VARCHAR, 'n/a') || ' flagged wrongly; ' || COALESCE(k.UNMATCHED::VARCHAR, 'n/a') || ' of ' || COALESCE(k.N::VARCHAR, 'n/a')
             || ' known complaints unmatched, ' || COALESCE(i.STRAY::VARCHAR, 'n/a') || ' stray; months ' || COALESCE(m.N::VARCHAR, 'n/a') || ' vs '
             || COALESCE(n.N::VARCHAR, 'n/a') || '; view ' || COALESCE(v.INSTALL_COUNT::VARCHAR, 'n/a'))
FROM i CROSS JOIN o CROSS JOIN k CROSS JOIN m CROSS JOIN n
LEFT JOIN v ON TRUE;

-- Fault ageing (2tb_fault_ageing.sql): one row per regular fault (no storm, fire or blackout); every complaint about a
-- fault open over three days, and every one about a fault repeated within 30 days, that the data was built with names a
-- fault of the table; the chance of going past 72 hours rises with each age; the watchlist holds only faults still
-- open; SV_SERVICE_QUALITY reads the same faults.
WITH f AS (
    SELECT COUNT(*) AS N, COUNT_IF(HAS_LONG_COMPLAINT) AS LONG_C, COUNT_IF(HAS_REPEAT_COMPLAINT) AS REPEAT_C, COUNT_IF(IS_OVER_72H) AS LONG_F
    FROM SID_ANALYTICS.SEMANTIC.FCT_FAULT
), t AS (
    SELECT COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.FCT_TROUBLE_TICKET
    WHERE REASON IN ('Avaria técnica', 'Cobertura de rede', 'Equipamento') AND EVENT IS NULL
), k AS (
    SELECT COUNT_IF(w.SOURCE_KIND = 'AVARIA_LONGA') AS LONG_K, COUNT_IF(w.SOURCE_KIND = 'AVARIA_REPETIDA') AS REPEAT_K,
           COUNT_IF(w.SOURCE_KIND = 'AVARIA_LONGA' AND NOT COALESCE(f.HAS_LONG_COMPLAINT, FALSE)) AS LONG_MISSED,
           COUNT_IF(w.SOURCE_KIND = 'AVARIA_REPETIDA' AND NOT COALESCE(f.HAS_REPEAT_COMPLAINT, FALSE)) AS REPEAT_MISSED
    FROM SID_RAW.SYNTH.W_COMPLAINT w
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_FAULT f ON f.TICKET_ID = w.SOURCE_N + 6020000000000000
    WHERE w.SOURCE_KIND IN ('AVARIA_LONGA', 'AVARIA_REPETIDA')
), a AS (
    SELECT COUNT(*) AS N, COUNT_IF(SHARE_PAST_72H <= PREV) AS NOT_RISING
    FROM (SELECT SHARE_PAST_72H, LAG(SHARE_PAST_72H, 1, 0) OVER (ORDER BY AGE_HOURS) AS PREV FROM SID_ANALYTICS.SEMANTIC.FCT_FAULT_AGEING)
), w AS (
    SELECT COUNT(*) AS N, COUNT_IF(f.TICKET_ID IS NULL OR NOT f.IS_OPEN) AS NOT_OPEN
    FROM SID_ANALYTICS.SEMANTIC.FCT_FAULT_WATCHLIST l LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_FAULT f ON f.TICKET_ID = l.TICKET_ID
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS faults.fault_count)
)
SELECT IFF(COALESCE(f.N > 0 AND f.N = t.N AND k.LONG_K > 0 AND k.LONG_MISSED = 0 AND k.REPEAT_MISSED = 0 AND f.LONG_C = k.LONG_K AND f.REPEAT_C = k.REPEAT_K
                    AND a.N = 5 AND a.NOT_RISING = 0 AND w.NOT_OPEN = 0 AND v.FAULT_COUNT = f.N, FALSE),
           'OK (fault ageing): ' || f.N || ' regular faults, ' || f.LONG_F || ' past 72 hours; ' || k.LONG_K || ' and ' || k.REPEAT_K
             || ' complaints about long and repeated faults, every one on its fault; ' || w.N || ' open faults on the watchlist',
           'CHECK FAILED (fault ageing): ' || COALESCE(f.N::VARCHAR, 'n/a') || ' faults for ' || COALESCE(t.N::VARCHAR, 'n/a') || ' tickets; complaints missed '
             || COALESCE(k.LONG_MISSED::VARCHAR, 'n/a') || ' long, ' || COALESCE(k.REPEAT_MISSED::VARCHAR, 'n/a') || ' repeated (table ' || COALESCE(f.LONG_C::VARCHAR, 'n/a')
             || '/' || COALESCE(f.REPEAT_C::VARCHAR, 'n/a') || ', key ' || COALESCE(k.LONG_K::VARCHAR, 'n/a') || '/' || COALESCE(k.REPEAT_K::VARCHAR, 'n/a')
             || '); ageing ' || COALESCE(a.N::VARCHAR, 'n/a') || ' ages, ' || COALESCE(a.NOT_RISING::VARCHAR, 'n/a') || ' not rising; watchlist '
             || COALESCE(w.NOT_OPEN::VARCHAR, 'n/a') || ' not open; view ' || COALESCE(v.FAULT_COUNT::VARCHAR, 'n/a'))
FROM f CROSS JOIN t CROSS JOIN k CROSS JOIN a CROSS JOIN w
LEFT JOIN v ON TRUE;

-- Outage credits under 24 hours (2tc_outage_credits.sql): at least 90% of the fixed customer-months the data was built
-- with 12 to 24 hours down (by a storm or fire) are found on the plant, and at least 90% of those found are in the
-- answer key; every outage-credit contestation of a found customer-month is on it; crediting unasked costs more per
-- complaint avoided than goodwill; SV_SERVICE_QUALITY reads the same customer-months.
WITH o AS (
    SELECT COUNT(*) AS N, COUNT(k.CUST_N) AS IN_KEY, COUNT_IF(o.IS_CONTESTED) AS CONTESTED
    FROM SID_ANALYTICS.SEMANTIC.FCT_SHORT_OUTAGE o
    LEFT JOIN SID_RAW.SYNTH.W_SERVICE_DOWN_MONTH k ON k.CUST_N = o.CUSTOMER_ID - 1050000000000000 AND k.MONTH_START = o.MONTH_START
     AND k.DOWN_MIN > 720 AND k.DOWN_MIN <= 1440
), f AS (
    -- the fixed customer-months of the key (W_SERVICE_DOWN_MONTH.SERVICE), within the months of the table
    SELECT COUNT(*) AS N, COUNT(o.CUSTOMER_ID) AS FOUND
    FROM SID_RAW.SYNTH.W_SERVICE_DOWN_MONTH k
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_SHORT_OUTAGE o ON o.CUSTOMER_ID = k.CUST_N + 1050000000000000 AND o.MONTH_START = k.MONTH_START
    WHERE k.DOWN_MIN > 720 AND k.DOWN_MIN <= 1440 AND k.SERVICE = 'FIXED'
      AND k.MONTH_START BETWEEN (SELECT MIN(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.FCT_SHORT_OUTAGE) AND (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.FCT_SHORT_OUTAGE)
), p AS (
    SELECT SUM(UNASKED_CREDIT_EUR) / NULLIF(SUM(ESCALATED), 0) AS UNASKED, SUM(GOODWILL_EUR) / NULLIF(SUM(GOODWILL_AVOIDED), 0) AS GOODWILL
    FROM SID_ANALYTICS.SEMANTIC.FCT_SHORT_OUTAGE_POLICY
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS short_outages.short_outage_months)
)
SELECT IFF(COALESCE(o.N > 0 AND f.N > 0 AND f.FOUND >= 0.90 * f.N AND o.IN_KEY >= 0.90 * o.N AND o.CONTESTED > 0 AND p.UNASKED > p.GOODWILL
                    AND v.SHORT_OUTAGE_MONTHS = o.N, FALSE),
           'OK (outage credits under 24 hours): ' || o.N || ' customer-months found on the plant, ' || ROUND(100 * f.FOUND / f.N, 1) || '% of the fixed ones the data was built with, '
             || ROUND(100 * o.IN_KEY / o.N, 1) || '% of them right; unasked EUR ' || ROUND(p.UNASKED) || ' per complaint avoided against EUR ' || ROUND(p.GOODWILL) || ' for goodwill',
           'CHECK FAILED (outage credits under 24 hours): ' || COALESCE(o.N::VARCHAR, 'n/a') || ' found, ' || COALESCE(o.IN_KEY::VARCHAR, 'n/a') || ' in the key; '
             || COALESCE(f.FOUND::VARCHAR, 'n/a') || ' of ' || COALESCE(f.N::VARCHAR, 'n/a') || ' fixed ones found; unasked ' || COALESCE(ROUND(p.UNASKED)::VARCHAR, 'n/a')
             || ' vs goodwill ' || COALESCE(ROUND(p.GOODWILL)::VARCHAR, 'n/a') || '; view ' || COALESCE(v.SHORT_OUTAGE_MONTHS::VARCHAR, 'n/a'))
FROM o CROSS JOIN f CROSS JOIN p
LEFT JOIN v ON TRUE;

-- SLA credits owed (2td_sla_accrual.sql): one row per SLA month with a credit; the formula gives every booked credit within
-- two cents, a fee billed twice counted once; every credit booked is in the answer key with its amount; only the months whose bill is not
-- issued yet are owed; the balance at the end of the data is what they add up to; SV_SERVICE_QUALITY reads the same.
WITH a AS (
    SELECT COUNT(*) AS N, COUNT_IF(STATUS = 'Creditado') AS BOOKED, COUNT_IF(STATUS = 'Por creditar') AS OWED_N,
           SUM(IFF(STATUS = 'Por creditar', OWED_EUR, 0)) AS OWED, COUNT_IF(STATUS = 'Creditado' AND ABS(OWED_EUR - ROUND(MONTHLY_FEE_EUR * CREDIT_PCT / 100, 2)) > 0.02) AS OFF_FORMULA,
           COUNT_IF(STATUS = 'Por creditar' AND CREDIT_BILL_MONTH <= (SELECT MAX(BILL_MONTH) FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_LINE WHERE NOT IS_CREDIT_NOTE AND BILL_DATE IS NOT NULL)) AS OWED_BUT_BILLED
    FROM SID_ANALYTICS.SEMANTIC.FCT_SLA_ACCRUAL
), m AS (
    SELECT COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.FCT_SLA_MONTH WHERE CREDIT_PCT > 0
), k AS (
    -- the SLA credits the data was built with: a CREDITO line on the next month's bill (W_CHARGE, W_BILL)
    SELECT COUNT(*) AS N, COUNT_IF(a.SLA_ID IS NULL OR ABS(-c.EUR - a.OWED_EUR) > 0.005) AS DIFFER
    FROM (SELECT b.CUST_N, b.MONTH_START, SUM(c.AMOUNT_NET) AS EUR
          FROM SID_RAW.SYNTH.W_CHARGE c JOIN SID_RAW.SYNTH.W_BILL b ON b.BILL_N = c.BILL_N
          WHERE c.CHARGE_TYPE = 'CREDITO' AND c.DESCRIPTION LIKE 'Crédito SLA%'
          GROUP BY 1, 2) c
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_SLA_ACCRUAL a ON a.STATUS = 'Creditado' AND a.CUSTOMER_ID = c.CUST_N + 1050000000000000
     AND a.MONTH_START = DATEADD(month, -1, c.MONTH_START)
), b AS (
    SELECT OWED_EUR FROM SID_ANALYTICS.SEMANTIC.FCT_SLA_ACCRUAL_MONTH WHERE MONTH_START = (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.FCT_SLA_ACCRUAL_MONTH)
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS sla_accruals.sla_months_with_credit)
)
SELECT IFF(COALESCE(a.N > 0 AND a.N = m.N AND a.OFF_FORMULA = 0 AND k.N = a.BOOKED AND k.DIFFER = 0 AND a.OWED_BUT_BILLED = 0 AND ABS(b.OWED_EUR - a.OWED) < 0.01
                    AND v.SLA_MONTHS_WITH_CREDIT = a.N, FALSE),
           'OK (SLA credits owed): ' || a.N || ' SLA months with a credit, ' || a.BOOKED || ' credited as in the answer key; EUR ' || ROUND(a.OWED, 2) || ' owed on '
             || a.OWED_N || ' at the end of the data',
           'CHECK FAILED (SLA credits owed): ' || COALESCE(a.N::VARCHAR, 'n/a') || ' rows for ' || COALESCE(m.N::VARCHAR, 'n/a') || ' SLA months; '
             || COALESCE(a.OFF_FORMULA::VARCHAR, 'n/a') || ' off the formula; ' || COALESCE(k.N::VARCHAR, 'n/a') || ' in the key for ' || COALESCE(a.BOOKED::VARCHAR, 'n/a')
             || ' booked, ' || COALESCE(k.DIFFER::VARCHAR, 'n/a') || ' differing; ' || COALESCE(a.OWED_BUT_BILLED::VARCHAR, 'n/a') || ' owed though billed; balance '
             || COALESCE(b.OWED_EUR::VARCHAR, 'n/a') || ' vs ' || COALESCE(a.OWED::VARCHAR, 'n/a') || '; view ' || COALESCE(v.SLA_MONTHS_WITH_CREDIT::VARCHAR, 'n/a'))
FROM a CROSS JOIN m CROSS JOIN k CROSS JOIN b
LEFT JOIN v ON TRUE;

-- Spectrum renewal (2ua_spectrum.sql): one row per right of use of frequencies, each with the fee and end the answer
-- key holds; the rights a renewal decides are exactly those ending on 9 March 2027; every cell's band is on a right;
-- the hand-back model, tested on the days before 2600 MHz went live, is within 3 points on average; each scenario
-- that keeps less of the band congests no fewer sector-days; SV_NETWORK_PLAN reads the same rights.
WITH b AS (
    SELECT COUNT(*) AS N, COUNT_IF(w.RIGHT_N IS NULL OR ABS(b.ANNUAL_FEE_EUR - w.ANNUAL_FEE_EUR) > 0.01 OR b.VALID_TO <> w.VALID_TO
                                   OR COALESCE(b.RENEWAL_PROPOSED_TO, '1900-01-01') <> COALESCE(w.RENEWAL_DRAFT_TO, '1900-01-01')) AS DISAGREE,
           COUNT_IF(b.ENDS_IN_2027 <> (b.DECISION <> 'Fora desta renovação')) AS DECISION_OFF, SUM(b.CELLS) AS CELLS,
           SUM(IFF(b.ENDS_IN_2027, b.ANNUAL_FEE_EUR, 0)) AS FEE_2027
    FROM SID_ANALYTICS.SEMANTIC.FCT_SPECTRUM_BAND b
    LEFT JOIN SID_RAW.SYNTH.W_SPECTRUM_RIGHT w ON w.RIGHT_N = b.LICENCE_ITEM_ID - 3510000000000000
), c AS (
    SELECT COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.DIM_CELL WHERE ON_AIR_DATE <= (SELECT MAX(SNAPSHOT_DATE) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)
), t AS (
    SELECT COUNT(*) AS N, AVG(ABS_ERROR_PCT) AS MAE FROM SID_ANALYTICS.SEMANTIC.FCT_SPECTRUM_BACKTEST
), s AS (
    SELECT COUNT(*) AS N, COUNT_IF(DAYS_OVER_80 < PREV) AS FEWER
    FROM (SELECT DAYS_OVER_80, LAG(DAYS_OVER_80, 1, 0) OVER (ORDER BY SCENARIO_ORDER) AS PREV FROM SID_ANALYTICS.SEMANTIC.FCT_SPECTRUM_SCENARIO WHERE SCENARIO_ORDER <= 3)
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK_PLAN METRICS spectrum_bands.spectrum_fee_eur)
)
SELECT IFF(COALESCE(b.N = 7 AND b.DISAGREE = 0 AND b.DECISION_OFF = 0 AND b.CELLS = c.N AND t.N > 0 AND t.MAE <= 3 AND s.N = 3 AND s.FEWER = 0
                    AND v.SPECTRUM_FEE_EUR = (SELECT SUM(ANNUAL_FEE_EUR) FROM SID_ANALYTICS.SEMANTIC.FCT_SPECTRUM_BAND), FALSE),
           'OK (spectrum renewal): 7 rights as in the answer key, EUR ' || ROUND(b.FEE_2027) || ' a year of them ending on 9 March 2027; the hand-back model within '
             || ROUND(t.MAE, 1) || ' points on ' || t.N || ' sectors',
           'CHECK FAILED (spectrum renewal): ' || COALESCE(b.N::VARCHAR, 'n/a') || ' rights, ' || COALESCE(b.DISAGREE::VARCHAR, 'n/a') || ' disagreeing with the answer key, '
             || COALESCE(b.DECISION_OFF::VARCHAR, 'n/a') || ' with the wrong decision; cells ' || COALESCE(b.CELLS::VARCHAR, 'n/a') || ' vs ' || COALESCE(c.N::VARCHAR, 'n/a')
             || '; back-test ' || COALESCE(ROUND(t.MAE, 2)::VARCHAR, 'n/a') || ' points on ' || COALESCE(t.N::VARCHAR, 'n/a') || '; scenarios out of order '
             || COALESCE(s.FEWER::VARCHAR, 'n/a') || '; view ' || COALESCE(v.SPECTRUM_FEE_EUR::VARCHAR, 'n/a'))
FROM b CROSS JOIN c CROSS JOIN t CROSS JOIN s
LEFT JOIN v ON TRUE;

-- Backhaul capacity plan (2ub_backhaul.sql): every widening the data was built with is a link and quarter the review
-- widened in SID, with the same hot days at the step, and no other; a link is widened exactly when it ran 10 hot days
-- or more at its step; the nowcast on day 54 caught at least three in four widenings at a precision of at least three in
-- four; SV_NETWORK_PLAN reads the same links.
WITH q AS (
    SELECT COUNT_IF(IS_WIDENED) AS WIDENED, COUNT_IF((HOT_DAYS >= 10) <> IS_WIDENED) AS RULE_OFF FROM SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_QUARTER
), k AS (
    SELECT COUNT(*) AS N, COUNT_IF(q.LINK_ID IS NULL OR NOT q.IS_WIDENED OR q.HOT_DAYS <> u.HOT_DAYS) AS DISAGREE
    FROM SID_RAW.SYNTH.W_BACKHAUL_UPGRADE u
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_QUARTER q ON q.LINK_ID = u.LINK_N + 3110000000000000 AND q.QUARTER_START = u.ORDER_Q
), t AS (
    SELECT SUM(CAUGHT) / NULLIF(SUM(FLAGGED), 0) AS PRECISION_, SUM(CAUGHT) / NULLIF(SUM(WIDENED), 0) AS RECALL_ FROM SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_BACKTEST
), n AS (
    SELECT COUNT(*) AS N, COUNT_IF(STATUS IN ('Ampliar', 'Provável')) AS TO_WIDEN FROM SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_NOWCAST
), l AS (
    SELECT COUNT(DISTINCT BACKHAUL_LINK_ID) AS N FROM SID_ANALYTICS.SEMANTIC.DIM_SITE WHERE BACKHAUL_LINK_ID IS NOT NULL
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK_PLAN METRICS backhaul_nowcast.backhaul_links)
)
SELECT IFF(COALESCE(k.N > 0 AND k.N = q.WIDENED AND k.DISAGREE = 0 AND q.RULE_OFF = 0 AND t.PRECISION_ >= 0.75 AND t.RECALL_ >= 0.75 AND n.N = l.N
                    AND v.BACKHAUL_LINKS = n.N, FALSE),
           'OK (backhaul capacity plan): ' || k.N || ' widenings, every one as in the answer key; the nowcast on day 54 caught ' || ROUND(100 * t.RECALL_)
             || '% at ' || ROUND(100 * t.PRECISION_) || '% precision; ' || n.TO_WIDEN || ' links to widen after this quarter',
           'CHECK FAILED (backhaul capacity plan): ' || COALESCE(q.WIDENED::VARCHAR, 'n/a') || ' widened for ' || COALESCE(k.N::VARCHAR, 'n/a') || ' in the key, '
             || COALESCE(k.DISAGREE::VARCHAR, 'n/a') || ' disagreeing; rule off ' || COALESCE(q.RULE_OFF::VARCHAR, 'n/a') || '; nowcast ' || COALESCE(ROUND(t.PRECISION_, 3)::VARCHAR, 'n/a')
             || ' / ' || COALESCE(ROUND(t.RECALL_, 3)::VARCHAR, 'n/a') || '; links ' || COALESCE(n.N::VARCHAR, 'n/a') || ' vs ' || COALESCE(l.N::VARCHAR, 'n/a')
             || '; view ' || COALESCE(v.BACKHAUL_LINKS::VARCHAR, 'n/a'))
FROM q CROSS JOIN k CROSS JOIN t CROSS JOIN n CROSS JOIN l
LEFT JOIN v ON TRUE;

-- Roaming partner scorecard (2va_roaming_partners.sql): every roaming partner and month the data was built with is a
-- settlement here, with the same GB each way and the same money owed each way to the cent; the years add up to the
-- months; a partner is net outbound exactly when we owed it more than it owed us, and one owing money past due is to be
-- chased; SV_PARTNER_PLAN reads the same partners.
WITH k AS (
    SELECT s.ORG_N + 1200000000000000 AS PARTNER_ID, s.MONTH_START,
           SUM(IFF(l.DIRECTION = 'A_RECEBER' AND l.SERVICE = 'DADOS', l.VOLUME, 0)) AS GB_IN, SUM(IFF(l.DIRECTION = 'A_PAGAR' AND l.SERVICE = 'DADOS', l.VOLUME, 0)) AS GB_OUT,
           SUM(IFF(l.DIRECTION = 'A_RECEBER', l.AMOUNT_EUR, 0)) AS REC, SUM(IFF(l.DIRECTION = 'A_PAGAR', l.AMOUNT_EUR, 0)) AS PAY
    FROM SID_RAW.SYNTH.W_SETTLEMENT s JOIN SID_RAW.SYNTH.W_SETTLEMENT_LINE l ON l.SETTLEMENT_N = s.SETTLEMENT_N
    WHERE s.KIND = 'ROAMING'
    GROUP BY 1, 2
), c AS (
    SELECT COUNT(*) AS N, COUNT(r.SETTLEMENT_ID) AS FOUND,
           COUNT_IF(ABS(r.GB_IN - k.GB_IN) > 0.01 OR ABS(r.GB_OUT - k.GB_OUT) > 0.01 OR ABS(r.RECEIVABLE_EUR - k.REC) > 0.01 OR ABS(r.PAYABLE_EUR - k.PAY) > 0.01) AS DISAGREE
    FROM k LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_ROAMING_SETTLEMENT r ON r.PARTNER_ID = k.PARTNER_ID AND r.SERVICE_MONTH = k.MONTH_START
), s AS (
    SELECT COUNT(*) AS N, SUM(NET_EUR) AS NET FROM SID_ANALYTICS.SEMANTIC.FCT_ROAMING_SETTLEMENT
), p AS (
    SELECT SUM(SETTLEMENTS) AS N, SUM(NET_EUR) AS NET, COUNT_IF(IS_NET_OUTBOUND <> (PAYABLE_EUR > RECEIVABLE_EUR)) AS OUTBOUND_OFF,
           COUNT_IF(OVERDUE_EUR > 0 AND ACTION <> 'Cobrar') AS NOT_CHASED, COUNT(DISTINCT PARTNER_ID) AS PARTNERS
    FROM SID_ANALYTICS.SEMANTIC.FCT_ROAMING_PARTNER
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNER_PLAN METRICS roaming_partners.partner_net_eur)
)
SELECT IFF(COALESCE(c.N > 0 AND c.FOUND = c.N AND c.DISAGREE = 0 AND s.N = c.N AND p.N = s.N AND ABS(p.NET - s.NET) < 0.01 AND p.OUTBOUND_OFF = 0
                    AND p.NOT_CHASED = 0 AND ABS(v.PARTNER_NET_EUR - p.NET) < 0.01, FALSE),
           'OK (roaming partners): ' || p.PARTNERS || ' partners over ' || c.N || ' settlements, every one as in the answer key; net EUR ' || ROUND(p.NET),
           'CHECK FAILED (roaming partners): ' || COALESCE(c.FOUND::VARCHAR, 'n/a') || ' of ' || COALESCE(c.N::VARCHAR, 'n/a') || ' settlements found, '
             || COALESCE(c.DISAGREE::VARCHAR, 'n/a') || ' disagreeing; ' || COALESCE(s.N::VARCHAR, 'n/a') || ' rows; years ' || COALESCE(p.N::VARCHAR, 'n/a')
             || '; outbound flag off ' || COALESCE(p.OUTBOUND_OFF::VARCHAR, 'n/a') || ', overdue not chased ' || COALESCE(p.NOT_CHASED::VARCHAR, 'n/a')
             || '; view ' || COALESCE(v.PARTNER_NET_EUR::VARCHAR, 'n/a'))
FROM c CROSS JOIN s CROSS JOIN p
LEFT JOIN v ON TRUE;

-- Interconnect balance (2vd_interconnect.sql): every operator, month and kind of termination the data was built with is
-- here with the same minutes and money each way to the cent, and nothing else; SV_PARTNER_PLAN reads the same balance.
WITH k AS (
    SELECT s.ORG_N + 1200000000000000 AS PARTNER_ID, s.MONTH_START, IFF(l.SERVICE = 'TERMINACAO_FIXA', 'Terminação fixa', 'Terminação móvel') AS TERMINATION,
           SUM(IFF(l.DIRECTION = 'A_RECEBER', l.VOLUME, 0)) AS MIN_IN, SUM(IFF(l.DIRECTION = 'A_PAGAR', l.VOLUME, 0)) AS MIN_OUT,
           SUM(IFF(l.DIRECTION = 'A_RECEBER', l.AMOUNT_EUR, 0)) AS REC, SUM(IFF(l.DIRECTION = 'A_PAGAR', l.AMOUNT_EUR, 0)) AS PAY
    FROM SID_RAW.SYNTH.W_SETTLEMENT s JOIN SID_RAW.SYNTH.W_SETTLEMENT_LINE l ON l.SETTLEMENT_N = s.SETTLEMENT_N
    WHERE s.KIND = 'INTERLIGACAO'
    GROUP BY 1, 2, 3
), c AS (
    SELECT COUNT(*) AS N, COUNT(i.PARTNER_ID) AS FOUND,
           COUNT_IF(ABS(i.MINUTES_IN - k.MIN_IN) > 0.5 OR ABS(i.MINUTES_OUT - k.MIN_OUT) > 0.5 OR ABS(i.RECEIVABLE_EUR - k.REC) > 0.01 OR ABS(i.PAYABLE_EUR - k.PAY) > 0.01) AS DISAGREE
    FROM k LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_INTERCONNECT_MONTH i ON i.PARTNER_ID = k.PARTNER_ID AND i.SERVICE_MONTH = k.MONTH_START AND i.TERMINATION = k.TERMINATION
), t AS (
    SELECT COUNT(*) AS N, SUM(NET_EUR) AS NET FROM SID_ANALYTICS.SEMANTIC.FCT_INTERCONNECT_MONTH
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNER_PLAN METRICS interconnect.interconnect_net_eur)
)
SELECT IFF(COALESCE(c.N > 0 AND c.FOUND = c.N AND c.DISAGREE = 0 AND t.N = c.N AND ABS(v.INTERCONNECT_NET_EUR - t.NET) < 0.01, FALSE),
           'OK (interconnect balance): ' || t.N || ' operator-months, every one as in the answer key; net EUR ' || ROUND(t.NET),
           'CHECK FAILED (interconnect balance): ' || COALESCE(c.FOUND::VARCHAR, 'n/a') || ' of ' || COALESCE(c.N::VARCHAR, 'n/a') || ' found, '
             || COALESCE(c.DISAGREE::VARCHAR, 'n/a') || ' disagreeing; ' || COALESCE(t.N::VARCHAR, 'n/a') || ' rows; view ' || COALESCE(v.INTERCONNECT_NET_EUR::VARCHAR, 'n/a'))
FROM c CROSS JOIN t
LEFT JOIN v ON TRUE;

-- UK roaming (2xa_roaming_portfolio.sql): each month's data EE carried for our customers is EE's outbound data in the
-- answer key; the lines' share of it adds up to it, year by year; the surcharges are the UK fair-use surcharges SID
-- rated; a cap reaches no more data than there is, and saves and earns nothing negative; SV_PRICING reads the same.
WITH k AS (
    SELECT l.MONTH_START, SUM(l.VOLUME) AS GB
    FROM SID_RAW.SYNTH.W_SETTLEMENT_LINE l JOIN SID_RAW.SYNTH.W_SETTLEMENT s ON s.SETTLEMENT_N = l.SETTLEMENT_N
    JOIN SID_ANALYTICS.SEMANTIC.DIM_PARTNER p ON p.PARTNER_ID = s.ORG_N + 1200000000000000 AND p.COUNTRY = 'Reino Unido'
    WHERE s.KIND = 'ROAMING' AND l.DIRECTION = 'A_PAGAR' AND l.SERVICE = 'DADOS'
    GROUP BY 1
), m AS (
    SELECT COUNT(*) AS N, COUNT(k.MONTH_START) AS FOUND, COUNT_IF(ABS(m.GB_OUT - k.GB) > 0.01) AS DISAGREE, SUM(m.SURCHARGE_EUR) AS SURCHARGE
    FROM SID_ANALYTICS.SEMANTIC.FCT_UK_ROAMING_MONTH m LEFT JOIN k ON k.MONTH_START = m.MONTH_START
), y AS (
    SELECT COUNT_IF(ABS(l.GB - m.GB) > 0.5) AS OFF
    FROM (SELECT YEAR, SUM(UK_GB) AS GB FROM SID_ANALYTICS.SEMANTIC.FCT_UK_ROAMING_LINE GROUP BY 1) l
    JOIN (SELECT YEAR(MONTH_START) AS YEAR, SUM(GB_OUT) AS GB FROM SID_ANALYTICS.SEMANTIC.FCT_UK_ROAMING_MONTH GROUP BY 1) m ON m.YEAR = l.YEAR
), r AS (
    SELECT SUM(AMOUNT_EUR) AS EUR FROM SID_ANALYTICS.SEMANTIC.FCT_RATED_USAGE
    WHERE COUNTRY = 'Reino Unido' AND CHARGE_KIND_CODE = 'UP-SOBRETAXA-UE' AND USAGE_MONTH IN (SELECT MONTH_START FROM SID_ANALYTICS.SEMANTIC.FCT_UK_ROAMING_MONTH)
), o AS (
    SELECT COUNT_IF(c.GB > a.GB + 0.01 OR c.SAVED_EUR < 0 OR c.EARNED_EUR < 0) AS OFF, COUNT(*) AS N
    FROM SID_ANALYTICS.SEMANTIC.FCT_UK_ROAMING_OPTION c JOIN SID_ANALYTICS.SEMANTIC.FCT_UK_ROAMING_OPTION a ON a.YEAR = c.YEAR AND a.OPTION_CODE = 'MANTER'
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PRICING METRICS uk_months.uk_gb_out)
)
SELECT IFF(COALESCE(m.N > 0 AND m.FOUND = m.N AND m.DISAGREE = 0 AND y.OFF = 0 AND ABS(m.SURCHARGE - r.EUR) < 0.01 AND o.N > 0 AND o.OFF = 0
                    AND ABS(v.UK_GB_OUT - (SELECT SUM(GB_OUT) FROM SID_ANALYTICS.SEMANTIC.FCT_UK_ROAMING_MONTH)) < 0.01, FALSE),
           'OK (UK roaming): ' || m.N || ' months of EE data, every one as in the answer key; the lines add up to it; EUR ' || ROUND(m.SURCHARGE) || ' of UK surcharges',
           'CHECK FAILED (UK roaming): ' || COALESCE(m.FOUND::VARCHAR, 'n/a') || ' of ' || COALESCE(m.N::VARCHAR, 'n/a') || ' months found, ' || COALESCE(m.DISAGREE::VARCHAR, 'n/a')
             || ' disagreeing; years off ' || COALESCE(y.OFF::VARCHAR, 'n/a') || '; surcharges ' || COALESCE(m.SURCHARGE::VARCHAR, 'n/a') || ' vs ' || COALESCE(r.EUR::VARCHAR, 'n/a')
             || '; options off ' || COALESCE(o.OFF::VARCHAR, 'n/a') || '; view ' || COALESCE(v.UK_GB_OUT::VARCHAR, 'n/a'))
FROM m CROSS JOIN y CROSS JOIN r CROSS JOIN o
LEFT JOIN v ON TRUE;

-- Sales calendar forecast (2wa_sales_calendar.sql): one row per day from October 2024 to 60 days after the data; on the
-- November and December 2025 test the forecast misses by under 8% a day on average and by less than half the
-- same-weekday rule, and lands Black Friday 2025 within 10%; every Black Friday and phone launch the data was built with
-- is on its day here; on the test the forecast rises and falls with the generator's own calendar weight (correlation
-- 0.85 or more: the weight leaves out that account managers sell on office days only); SV_MARKET_PLAN reads the same
-- sign-ups.
WITH d AS (
    SELECT COUNT(*) AS N, DATEDIFF(day, MIN(DAY), MAX(DAY)) + 1 AS SPAN,
           AVG(IFF(PART = 'Teste', ABS(TEST_FORECAST - FIRST_ORDERS) / NULLIF(FIRST_ORDERS, 0), NULL)) AS TEST_ERR,
           AVG(IFF(PART = 'Teste', ABS(BASELINE - FIRST_ORDERS) / NULLIF(FIRST_ORDERS, 0), NULL)) AS BASE_ERR,
           MAX(IFF(PART = 'Teste' AND EVENT = 'Black Friday', ABS(TEST_FORECAST - FIRST_ORDERS) / NULLIF(FIRST_ORDERS, 0), NULL)) AS BF_ERR,
           COUNT_IF(PART = 'Previsão') AS AHEAD, SUM(FIRST_ORDERS) AS ORDERS
    FROM SID_ANALYTICS.SEMANTIC.FCT_SALES_DAY
), k AS (
    SELECT COUNT_IF(w.IS_BLACK_FRIDAY AND s.EVENT <> 'Black Friday') + COUNT_IF(w.IS_LAUNCH_DAY AND s.EVENT <> 'Lançamento de telemóvel') AS EVENTS_OFF,
           CORR(IFF(s.PART = 'Teste', s.TEST_FORECAST, NULL), IFF(s.PART = 'Teste', w.W, NULL)) AS FORECAST_CORR
    FROM SID_RAW.SYNTH.W_SALES_DAY w JOIN SID_ANALYTICS.SEMANTIC.FCT_SALES_DAY s ON s.DAY = w.D
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_MARKET_PLAN METRICS sales_days.sign_ups)
)
SELECT IFF(COALESCE(d.N = d.SPAN AND d.AHEAD = 60 AND d.TEST_ERR < 0.08 AND d.TEST_ERR < 0.5 * d.BASE_ERR AND d.BF_ERR < 0.10 AND k.EVENTS_OFF = 0
                    AND k.FORECAST_CORR >= 0.85 AND v.SIGN_UPS = d.ORDERS, FALSE),
           'OK (sales calendar): November-December 2025 forecast ' || ROUND(100 * d.TEST_ERR, 1) || '% off a day against ' || ROUND(100 * d.BASE_ERR, 1)
             || '% for the same-weekday rule; Black Friday ' || ROUND(100 * d.BF_ERR, 1) || '% off; it follows the generator''s calendar at ' || ROUND(k.FORECAST_CORR, 3),
           'CHECK FAILED (sales calendar): ' || COALESCE(d.N::VARCHAR, 'n/a') || ' days for ' || COALESCE(d.SPAN::VARCHAR, 'n/a') || '; ' || COALESCE(d.AHEAD::VARCHAR, 'n/a')
             || ' ahead; test ' || COALESCE(ROUND(d.TEST_ERR, 4)::VARCHAR, 'n/a') || ' vs baseline ' || COALESCE(ROUND(d.BASE_ERR, 4)::VARCHAR, 'n/a') || '; Black Friday '
             || COALESCE(ROUND(d.BF_ERR, 4)::VARCHAR, 'n/a') || '; events off ' || COALESCE(k.EVENTS_OFF::VARCHAR, 'n/a') || '; correlation ' || COALESCE(ROUND(k.FORECAST_CORR, 3)::VARCHAR, 'n/a')
             || '; view ' || COALESCE(v.SIGN_UPS::VARCHAR, 'n/a'))
FROM d CROSS JOIN k
LEFT JOIN v ON TRUE;

-- Price position (2wd_price_position.sql): every rival observation the data was built with is in force here on every
-- month end between its first and last day, at its price; every month end of the data has rival offers; every price
-- change is a change; SV_MARKET_PLAN reads the same month ends.
WITH k AS (
    SELECT COUNT(*) AS N,
           COUNT_IF(ABS(p.PRICE_EUR - w.MONTHLY_PRICE_EUR) > 0.005) AS PRICE_OFF
    FROM SID_RAW.SYNTH.W_COMPETITOR_OFFER w
    JOIN SID_ANALYTICS.SEMANTIC.FCT_PRICE_POSITION_DAY p ON p.OBSERVATION_ID = w.CI_N + 4730000000000000
), e AS (
    -- each observation's month ends in force, as the key's validity gives them, against the rows here
    SELECT COUNT(*) AS EXPECTED, COUNT(p.OBSERVATION_ID) AS FOUND
    FROM SID_RAW.SYNTH.W_COMPETITOR_OFFER w
    JOIN (SELECT MONTH_START, LEAST(LAST_DAY(MONTH_START), (SELECT MAX(SNAPSHOT_DATE) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)) AS AT_DATE FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH) c
      ON c.AT_DATE >= w.VALID_FROM AND (w.VALID_TO IS NULL OR c.AT_DATE <= w.VALID_TO)
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_PRICE_POSITION_DAY p ON p.OBSERVATION_ID = w.CI_N + 4730000000000000 AND p.AT_DATE = c.AT_DATE
), m AS (
    SELECT (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH) AS MONTHS, COUNT(DISTINCT AT_DATE) AS WITH_OFFERS, COUNT(*) AS ROWS_
    FROM SID_ANALYTICS.SEMANTIC.FCT_PRICE_POSITION_DAY
), c AS (
    SELECT COUNT(*) AS N, COUNT_IF(CHANGE_EUR = 0) AS NOT_A_CHANGE FROM SID_ANALYTICS.SEMANTIC.FCT_PRICE_CHANGE
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_MARKET_PLAN METRICS price_position.rival_offers)
)
SELECT IFF(COALESCE(k.N > 0 AND k.PRICE_OFF = 0 AND e.EXPECTED > 0 AND e.FOUND = e.EXPECTED AND e.EXPECTED = m.ROWS_ AND m.WITH_OFFERS >= m.MONTHS - 1
                    AND c.N > 0 AND c.NOT_A_CHANGE = 0 AND v.RIVAL_OFFERS = m.ROWS_, FALSE),
           'OK (price position): ' || m.ROWS_ || ' rival offer-month ends over ' || m.WITH_OFFERS || ' month ends, every one as in the answer key; ' || c.N || ' price changes',
           'CHECK FAILED (price position): ' || COALESCE(k.PRICE_OFF::VARCHAR, 'n/a') || ' prices off; ' || COALESCE(e.FOUND::VARCHAR, 'n/a') || ' of '
             || COALESCE(e.EXPECTED::VARCHAR, 'n/a') || ' offer-month ends found, ' || COALESCE(m.ROWS_::VARCHAR, 'n/a') || ' rows; month ends ' || COALESCE(m.WITH_OFFERS::VARCHAR, 'n/a')
             || ' of ' || COALESCE(m.MONTHS::VARCHAR, 'n/a') || '; changes ' || COALESCE(c.N::VARCHAR, 'n/a') || '; view ' || COALESCE(v.RIVAL_OFFERS::VARCHAR, 'n/a'))
FROM k CROSS JOIN e CROSS JOIN m CROSS JOIN c
LEFT JOIN v ON TRUE;

-- Bad-debt provision (2sd_bad_debt_provision.sql): one matrix of age and credit rating, learned on the 2025 month ends;
-- on every 2026 test month end whose write-offs are known it provisions within 20% of what was later written off (it
-- runs 3% to 16% high, as its file says), far nearer than provisioning only what is over 90 days past due; every
-- month end of the receivables has its provision; SV_FINANCE reads the same provisions.
WITH t AS (
    SELECT COUNT(*) AS N, MAX(ABS(ERROR_PCT)) AS WORST, AVG(ABS(PROVISION_90_DAYS_EUR - WRITTEN_OFF_LATER_EUR) / NULLIF(WRITTEN_OFF_LATER_EUR, 0)) AS D90_ERR,
           AVG(ABS(ERROR_PCT)) AS AVG_ERR
    FROM SID_ANALYTICS.SEMANTIC.FCT_PROVISION_MONTH WHERE PERIOD = 'Teste'
), m AS (
    SELECT (SELECT COUNT(DISTINCT MONTH_END) FROM SID_ANALYTICS.SEMANTIC.FCT_RECEIVABLE_MONTH) AS RECEIVABLE_MONTHS, COUNT(*) AS PROVISION_MONTHS, SUM(PROVISION_EUR) AS PROVISION
    FROM SID_ANALYTICS.SEMANTIC.FCT_PROVISION_MONTH
), r AS (
    SELECT COUNT(*) AS CELLS, COUNT_IF(LOSS_RATE < 0 OR LOSS_RATE > 1) AS OFF FROM SID_ANALYTICS.SEMANTIC.FCT_PROVISION_RATE
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_FINANCE METRICS provisions.provision_eur)
)
SELECT IFF(COALESCE(t.N > 0 AND t.WORST <= 0.20 AND t.AVG_ERR < t.D90_ERR AND m.PROVISION_MONTHS >= m.RECEIVABLE_MONTHS - 2 AND r.CELLS > 0 AND r.OFF = 0
                    AND ABS(v.PROVISION_EUR - m.PROVISION) < 0.01, FALSE),
           'OK (bad-debt provision): ' || t.N || ' test month ends within ' || ROUND(100 * t.WORST, 1) || '% of the write-offs (over-90-days rule: ' || ROUND(100 * t.D90_ERR) || '% off)',
           'CHECK FAILED (bad-debt provision): ' || COALESCE(t.N::VARCHAR, 'n/a') || ' test month ends, worst ' || COALESCE(ROUND(t.WORST, 4)::VARCHAR, 'n/a') || ', average '
             || COALESCE(ROUND(t.AVG_ERR, 4)::VARCHAR, 'n/a') || ' against ' || COALESCE(ROUND(t.D90_ERR, 4)::VARCHAR, 'n/a') || '; months ' || COALESCE(m.PROVISION_MONTHS::VARCHAR, 'n/a')
             || ' of ' || COALESCE(m.RECEIVABLE_MONTHS::VARCHAR, 'n/a') || '; rates off ' || COALESCE(r.OFF::VARCHAR, 'n/a') || '; view ' || COALESCE(v.PROVISION_EUR::VARCHAR, 'n/a'))
FROM t CROSS JOIN m CROSS JOIN r
LEFT JOIN v ON TRUE;

-- Year-end landing (2ya_landing.sql): nine KPIs for each plan year; the actuals to October are what the semantic views
-- give; the 2025 test lands within 2% of the actual year for every flow and stock but complaints (within 5%: the
-- December price letter adds a wave no method sees) and within 1 point for the rates; the plan is the plan's targets;
-- SV_FINANCE reads the same landing.
WITH l AS (
    SELECT COUNT_IF(YEAR = 2025) AS N25, COUNT_IF(YEAR = 2026) AS N26,
           COUNT_IF(YEAR = 2025 AND KPI_KIND <> 'Taxa' AND KPI_CODE <> 'RECLAMACOES' AND ABS(LANDING_ERROR_PCT) > 0.02) AS FLOW_OFF,
           COUNT_IF(YEAR = 2025 AND KPI_CODE = 'RECLAMACOES' AND ABS(LANDING_ERROR_PCT) > 0.05) AS COMPLAINTS_OFF,
           COUNT_IF(YEAR = 2025 AND KPI_KIND = 'Taxa' AND ABS(LANDING_ERROR_PCT) > 0.01 * IFF(KPI_CODE = 'DISPONIBILIDADE', 100, 1)) AS RATE_OFF,
           MAX(IFF(YEAR = 2025, ABS(LANDING_ERROR_PCT), NULL)) AS WORST,
           MAX(IFF(YEAR = 2026 AND KPI_CODE = 'RECEITA', ACTUAL_TO_OCT, NULL)) AS REV_TO_OCT,
           MAX(IFF(YEAR = 2026 AND KPI_CODE = 'RECEITA', PLAN, NULL)) AS REV_PLAN, MAX(IFF(YEAR = 2026 AND KPI_CODE = 'RECEITA', LANDING, NULL)) AS REV_LANDING
    FROM SID_ANALYTICS.SEMANTIC.FCT_LANDING
), a AS (
    SELECT SUM(RETAIL_REVENUE) AS REV FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE METRICS retail_revenue DIMENSIONS months.month_label
                                                         WHERE months.month_label BETWEEN '2026-01' AND '2026-10')
), p AS (
    SELECT SUM(RETAIL_REVENUE_TARGET) AS REV FROM SID_ANALYTICS.SEMANTIC.FCT_PLAN_MONTH WHERE PLAN_YEAR = 2026
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_FINANCE METRICS landing.year_landing WHERE landing.kpi_code = 'RECEITA' AND landing.landing_year = 2026)
)
SELECT IFF(COALESCE(l.N25 = 9 AND l.N26 = 9 AND l.FLOW_OFF = 0 AND l.COMPLAINTS_OFF = 0 AND l.RATE_OFF = 0 AND ABS(l.REV_TO_OCT - a.REV) < 1
                    AND ABS(l.REV_PLAN - p.REV) < 1 AND ABS(v.YEAR_LANDING - l.REV_LANDING) < 1, FALSE),
           'OK (year-end landing): 9 KPIs; the 2025 test within ' || ROUND(100 * l.WORST, 1) || '% of the actual year; 2026 revenue lands at EUR '
             || ROUND(l.REV_LANDING / 1e6, 2) || 'M against a plan of EUR ' || ROUND(l.REV_PLAN / 1e6, 2) || 'M',
           'CHECK FAILED (year-end landing): ' || COALESCE(l.N25::VARCHAR, 'n/a') || ' and ' || COALESCE(l.N26::VARCHAR, 'n/a') || ' KPIs; off: ' || COALESCE(l.FLOW_OFF::VARCHAR, 'n/a')
             || ' flows, ' || COALESCE(l.COMPLAINTS_OFF::VARCHAR, 'n/a') || ' complaints, ' || COALESCE(l.RATE_OFF::VARCHAR, 'n/a') || ' rates; revenue to October '
             || COALESCE(l.REV_TO_OCT::VARCHAR, 'n/a') || ' vs ' || COALESCE(a.REV::VARCHAR, 'n/a') || '; plan ' || COALESCE(l.REV_PLAN::VARCHAR, 'n/a') || ' vs '
             || COALESCE(p.REV::VARCHAR, 'n/a') || '; view ' || COALESCE(v.YEAR_LANDING::VARCHAR, 'n/a'))
FROM l CROSS JOIN a CROSS JOIN p
LEFT JOIN v ON TRUE;

-- Loyalty points liability (2yb_loyalty_liability.sql): one row per member at the end of the data, holding together the
-- balance the answer key holds; the breakage estimated from SID is within 2 points of the breakage the redemption draws
-- the data was built with give the same balances; every member the estimate takes to redeem is a redeemer in them; the
-- months add up; SV_FINANCE reads the same liability.
WITH m AS (
    SELECT COUNT(*) AS N, SUM(BALANCE_POINTS) AS BAL, SUM(TO_REDEEM_POINTS) AS EST, SUM(LIABILITY_EUR) AS LIABILITY,
           SUM(IFF(SID_RAW.SYNTH.SYN_U(CUSTOMER_ID - 1050000000000000, 'burnact') < 0.60,
                   LEAST(GREATEST((0.30 + 0.60 * SID_RAW.SYNTH.SYN_U(CUSTOMER_ID - 1050000000000000, 'burnshare')) * POINTS_EARNED - POINTS_REDEEMED, 0), BALANCE_POINTS), 0)) AS TRUTH,
           COUNT_IF(MEMBER_CLASS = 'Resgata' AND SID_RAW.SYNTH.SYN_U(CUSTOMER_ID - 1050000000000000, 'burnact') >= 0.60) AS FALSE_REDEEMERS
    FROM SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_MEMBER
), k AS (
    SELECT SUM(BALANCE) AS BAL FROM SID_RAW.SYNTH.W_LOYALTY_BALANCE WHERE MONTH_START = (SELECT MAX(MONTH_START) FROM SID_RAW.SYNTH.W_LOYALTY_BALANCE)
), t AS (
    SELECT BALANCE_POINTS AS BAL FROM SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_POINTS_MONTH WHERE MONTH_START = (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.FCT_LOYALTY_POINTS_MONTH)
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_FINANCE METRICS loyalty_members.points_liability_eur)
)
SELECT IFF(COALESCE(m.N > 0 AND m.BAL = k.BAL AND m.BAL = t.BAL AND ABS((1 - m.EST / m.BAL) - (1 - m.TRUTH / m.BAL)) <= 0.02 AND m.FALSE_REDEEMERS = 0
                    AND ABS(v.POINTS_LIABILITY_EUR - m.LIABILITY) < 0.01, FALSE),
           'OK (loyalty liability): ' || m.N || ' members holding ' || m.BAL || ' points, as in the answer key; breakage ' || ROUND(100 * (1 - m.EST / m.BAL), 1)
             || '% against ' || ROUND(100 * (1 - m.TRUTH / m.BAL), 1) || '% in the redemption draws; liability EUR ' || ROUND(m.LIABILITY),
           'CHECK FAILED (loyalty liability): ' || COALESCE(m.N::VARCHAR, 'n/a') || ' members, ' || COALESCE(m.BAL::VARCHAR, 'n/a') || ' points vs key ' || COALESCE(k.BAL::VARCHAR, 'n/a')
             || ' and months ' || COALESCE(t.BAL::VARCHAR, 'n/a') || '; estimate ' || COALESCE(m.EST::VARCHAR, 'n/a') || ' vs truth ' || COALESCE(ROUND(m.TRUTH)::VARCHAR, 'n/a')
             || '; false redeemers ' || COALESCE(m.FALSE_REDEEMERS::VARCHAR, 'n/a') || '; view ' || COALESCE(v.POINTS_LIABILITY_EUR::VARCHAR, 'n/a'))
FROM m CROSS JOIN k CROSS JOIN t
LEFT JOIN v ON TRUE;

-- Cost of non-quality (2yc_non_quality.sql): twelve items every month; the outage and SLA credits are the credits SID
-- books, the bills never credited back are the bill checks' findings, the care contacts are the contact centre's; only
-- billing-error corrections and volumes stay out of the cost; SV_FINANCE reads the same cost.
WITH n AS (
    SELECT COUNT(*) AS N, COUNT(DISTINCT MONTH_START) AS MONTHS, COUNT(DISTINCT ITEM_CODE) AS ITEMS,
           SUM(IFF(ITEM_CODE IN ('CREDITO_AVARIA', 'CREDITO_SLA'), AMOUNT_EUR, 0)) AS CREDITS,
           SUM(IFF(ITEM_CODE = 'FATURAS_POR_CREDITAR', AMOUNT_EUR, 0)) AS OWED, SUM(IFF(ITEM_KIND = 'Custo', AMOUNT_EUR, 0)) AS CARE,
           COUNT_IF(NOT IS_LOSS AND ITEM_CODE NOT IN ('ACERTO_FATURACAO', 'VISITAS_FALHADAS', 'RECLAMACOES')) AS LOSS_OFF,
           SUM(IFF(IS_LOSS, AMOUNT_EUR, 0)) AS COST
    FROM SID_ANALYTICS.SEMANTIC.FCT_NON_QUALITY_MONTH
), c AS (
    SELECT SUM(AMOUNT_EUR) AS EUR FROM SID_ANALYTICS.SEMANTIC.FCT_SERVICE_CREDIT
    WHERE BILL_DATE IS NOT NULL AND DATE_TRUNC(month, BILL_DATE) IN (SELECT MONTH_START FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)
), b AS (
    SELECT SUM(NEVER_CREDITED_EUR) AS EUR FROM SID_ANALYTICS.SEMANTIC.FCT_BILL_CHECK_FINDING WHERE ISSUE_MONTH IS NOT NULL
), a AS (
    SELECT SUM(COST_EUR) AS EUR FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_AUTOMATION
    WHERE REASON IN ('Avaria técnica', 'Falha de serviço (intempérie)', 'Falha de serviço (incêndio)', 'Reclamação: serviço ainda não reposto', 'Cobertura de rede',
                     'Equipamento', 'Contestação de fatura')
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_FINANCE METRICS non_quality.non_quality_eur)
)
SELECT IFF(COALESCE(n.ITEMS = 12 AND n.N = 12 * n.MONTHS AND ABS(n.CREDITS - c.EUR) < 0.01 AND ABS(n.OWED - b.EUR) < 0.01 AND ABS(n.CARE - a.EUR) < 0.01
                    AND n.LOSS_OFF = 0 AND ABS(v.NON_QUALITY_EUR - n.COST) < 0.01, FALSE),
           'OK (cost of non-quality): 12 items over ' || n.MONTHS || ' months; EUR ' || ROUND(n.COST) || ' in all, every item as its source table holds it',
           'CHECK FAILED (cost of non-quality): ' || COALESCE(n.ITEMS::VARCHAR, 'n/a') || ' items, ' || COALESCE(n.N::VARCHAR, 'n/a') || ' rows over ' || COALESCE(n.MONTHS::VARCHAR, 'n/a')
             || ' months; credits ' || COALESCE(n.CREDITS::VARCHAR, 'n/a') || ' vs ' || COALESCE(c.EUR::VARCHAR, 'n/a') || '; owed ' || COALESCE(n.OWED::VARCHAR, 'n/a') || ' vs '
             || COALESCE(b.EUR::VARCHAR, 'n/a') || '; care ' || COALESCE(n.CARE::VARCHAR, 'n/a') || ' vs ' || COALESCE(a.EUR::VARCHAR, 'n/a') || '; loss flags off '
             || COALESCE(n.LOSS_OFF::VARCHAR, 'n/a') || '; view ' || COALESCE(v.NON_QUALITY_EUR::VARCHAR, 'n/a'))
FROM n CROSS JOIN c CROSS JOIN b CROSS JOIN a
LEFT JOIN v ON TRUE;

-- Campaign uplift (2wb_campaign_uplift.sql): every campaign's groups are the answer key's to the customer, and its control
-- group is the share the data was built to leave out of it (W_CHURN_RULE.CAMPAIGN_TARGET_SHARE) within three standard
-- errors of a share of that many customers; only targets were contacted, every contact of SID among them; each campaign's
-- change in leavers by its horizon is within 3.5 standard errors of what being targeted truly changed (in the answer
-- key, each group's leavers less the same customers' leavers without the retention campaigns, W_CHURN_KEY, the control
-- group's difference taken off); among the customers with no marketing consent, never reached, no campaign moves churn by
-- 3.5 standard errors; both retention campaigns lower it; SV_MARKET_PLAN reads the same campaigns.
WITH r AS (
    SELECT 1 - MAX(IFF(RULE_CODE = 'CAMPAIGN_TARGET_SHARE', VALUE, NULL)) AS LEFT_OUT FROM SID_RAW.SYNTH.W_CHURN_RULE
), u AS (
    SELECT u.*, TRY_TO_NUMBER(SPLIT_PART(u.CAMPAIGN_CODE, '-', 3)) AS CAMPAIGN_N
    FROM SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_UPLIFT u WHERE u.CUT = 'Total'
), k AS (
    -- the answer key at each campaign's horizon: its groups, and what being targeted changed
    SELECT p.CAMPAIGN_N, COUNT_IF(p.ARM = 'ALVO') AS T_N, COUNT_IF(p.ARM = 'CONTROLO') AS C_N,
           AVG(IFF(p.ARM = 'ALVO', IFF(ck.CHURN_MONTH < u.HORIZON_END, 1, 0) - IFF(ck.CHURN_MONTH_IF_NO_CAMPAIGN < u.HORIZON_END, 1, 0), NULL))
             - AVG(IFF(p.ARM = 'CONTROLO', IFF(ck.CHURN_MONTH < u.HORIZON_END, 1, 0) - IFF(ck.CHURN_MONTH_IF_NO_CAMPAIGN < u.HORIZON_END, 1, 0), NULL)) AS TRUE_UPLIFT
    FROM SID_RAW.SYNTH.W_CAMPAIGN_PLAN p
    JOIN u ON u.CAMPAIGN_N = p.CAMPAIGN_N
    LEFT JOIN SID_RAW.SYNTH.W_CHURN_KEY ck ON ck.CUST_N = p.CUST_N
    GROUP BY 1
), c AS (
    SELECT COUNT(*) AS N, (SELECT COUNT(DISTINCT CAMPAIGN_N) FROM SID_RAW.SYNTH.W_CAMPAIGN_PLAN) AS KEY_N,
           COUNT_IF(ABS(u.CONTROL_SHARE - r.LEFT_OUT) > 3.5 * SQRT(r.LEFT_OUT * (1 - r.LEFT_OUT) / (u.TARGETS + u.CONTROLS))) AS SHARE_OFF,
           MAX(ABS(u.CONTROL_SHARE - r.LEFT_OUT) / SQRT(r.LEFT_OUT * (1 - r.LEFT_OUT) / (u.TARGETS + u.CONTROLS))) AS SHARE_Z,
           COUNT_IF(u.TARGETS <> k.T_N OR u.CONTROLS <> k.C_N) AS ARMS_OFF,
           COUNT_IF(ABS(u.CHURN_UPLIFT - k.TRUE_UPLIFT) > 3.5 * u.CHURN_UPLIFT_SE) AS UPLIFT_OFF,
           MAX(ABS(u.CHURN_UPLIFT - k.TRUE_UPLIFT) / NULLIF(u.CHURN_UPLIFT_SE, 0)) AS UPLIFT_Z,
           COUNT_IF(u.CAMPAIGN_TYPE = 'Retenção') AS RETENTION, COUNT_IF(u.CAMPAIGN_TYPE = 'Retenção' AND u.CHURN_UPLIFT < 0) AS RETENTION_KEPT,
           SUM(IFF(u.CAMPAIGN_TYPE = 'Retenção', u.CUSTOMERS_KEPT, 0)) AS KEPT, SUM(u.CONTACTED) AS CONTACTED, SUM(u.TARGETS + u.CONTROLS) AS ELIGIBLE,
           MIN(u.CONTROL_SHARE) AS MIN_SHARE, MAX(u.CONTROL_SHARE) AS MAX_SHARE
    FROM u
    JOIN k ON k.CAMPAIGN_N = u.CAMPAIGN_N
    CROSS JOIN r
), x AS (
    SELECT (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_CONTACT) AS CONTACTS,
           (SELECT COUNT_IF(IS_CONTACTED AND ARM = 'Controlo') FROM SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_ELIGIBLE) AS CONTROLS_CONTACTED
), pl AS (
    -- the placebo: customers who had consented to no channel the day before the campaign began
    SELECT COUNT(*) AS N, COUNT_IF(ABS(CHURN_UPLIFT) > 3.5 * CHURN_UPLIFT_SE) AS OFF, MAX(ABS(CHURN_UPLIFT) / NULLIF(CHURN_UPLIFT_SE, 0)) AS Z
    FROM SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_UPLIFT WHERE CUT = 'Perfil de consentimento' AND CUT_VALUE = 'Nenhum'
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_MARKET_PLAN METRICS campaign_uplift.uplift_eligible WHERE campaign_uplift.uplift_cut = 'Total')
)
SELECT IFF(COALESCE(c.N > 0 AND c.N = c.KEY_N AND c.SHARE_OFF = 0 AND c.ARMS_OFF = 0 AND c.UPLIFT_OFF = 0
                    AND c.RETENTION > 0 AND c.RETENTION_KEPT = c.RETENTION AND c.CONTACTED = x.CONTACTS AND x.CONTROLS_CONTACTED = 0
                    AND pl.N = c.N AND pl.OFF = 0 AND v.UPLIFT_ELIGIBLE = c.ELIGIBLE, FALSE),
           'OK (campaign uplift): ' || c.N || ' campaigns, control groups ' || ROUND(100 * c.MIN_SHARE, 2) || '%-' || ROUND(100 * c.MAX_SHARE, 2)
             || '% of the eligible as drawn; every uplift within ' || ROUND(c.UPLIFT_Z, 2) || ' standard errors of what targeting truly changed; the '
             || c.RETENTION || ' retention campaigns kept ' || ROUND(c.KEPT) || ' customers; no effect where no consent (at most ' || ROUND(pl.Z, 2) || ' standard errors)',
           'CHECK FAILED (campaign uplift): ' || COALESCE(c.N::VARCHAR, 'n/a') || ' of ' || COALESCE(c.KEY_N::VARCHAR, 'n/a') || ' campaigns; '
             || COALESCE(c.SHARE_OFF::VARCHAR, 'n/a') || ' control shares off (worst ' || COALESCE(ROUND(c.SHARE_Z, 2)::VARCHAR, 'n/a') || ' standard errors); '
             || COALESCE(c.ARMS_OFF::VARCHAR, 'n/a') || ' groups unlike the key; ' || COALESCE(c.UPLIFT_OFF::VARCHAR, 'n/a') || ' uplifts off the truth (worst '
             || COALESCE(ROUND(c.UPLIFT_Z, 2)::VARCHAR, 'n/a') || '); ' || COALESCE(c.RETENTION_KEPT::VARCHAR, 'n/a') || ' of ' || COALESCE(c.RETENTION::VARCHAR, 'n/a')
             || ' retention campaigns lower churn; contacts ' || COALESCE(c.CONTACTED::VARCHAR, 'n/a') || ' vs ' || COALESCE(x.CONTACTS::VARCHAR, 'n/a')
             || ', controls contacted ' || COALESCE(x.CONTROLS_CONTACTED::VARCHAR, 'n/a') || '; placebo off ' || COALESCE(pl.OFF::VARCHAR, 'n/a')
             || '; view ' || COALESCE(v.UPLIFT_ELIGIBLE::VARCHAR, 'n/a'))
FROM c CROSS JOIN x CROSS JOIN pl
LEFT JOIN v ON TRUE;

-- Floco scorecard (2wc_floco.sql): the customers Floco won from other operators, estimated from SID by what SnowTelco's own
-- residential sign-ups lost against prepaid ones when Floco launched, are within 3.5 standard errors of the wins the data
-- was built with (W_CUSTOMER.ACQ_SOURCE), and so is each segment's count of sign-ups diverted from SnowTelco; the donors of
-- Floco's ported numbers share out as the operators its wins left (W_CUSTOMER.WON_FROM), each within 3.5 standard errors
-- of a share of that many port-ins; Floco's sign-ups and the moves to a Floco plan are the answer key's to the customer
-- (W_MAIN_CONTRACT); the base at the data's last month end counts the movers as well; SV_MARKET_PLAN reads the same wins.
WITH k AS (
    SELECT COUNT_IF(ACQ_SOURCE = 'FLOCO_MARKET') AS MARKET, COUNT_IF(BRAND = 'Floco') AS SIGN_UPS,
           COUNT_IF(ACQ_SOURCE = 'FLOCO_DIVERTED' AND CUST_TYPE = 'RES_MOBILE') AS DIV_MOB,
           COUNT_IF(ACQ_SOURCE = 'FLOCO_DIVERTED' AND CUST_TYPE = 'RES_BUNDLE') AS DIV_BUN
    FROM SID_RAW.SYNTH.W_CUSTOMER
), d AS (
    SELECT WON_FROM AS DONOR, RATIO_TO_REPORT(COUNT(*)) OVER () AS KEY_SHARE
    FROM SID_RAW.SYNTH.W_CUSTOMER WHERE ACQ_SOURCE = 'FLOCO_MARKET' GROUP BY 1
), w AS (
    SELECT COUNT(*) AS ROWS_,
           MAX(IFF(SEGMENT_CODE = 'Total', MARKET_WINS, NULL)) AS WINS, MAX(IFF(SEGMENT_CODE = 'Total', MARKET_WINS_SE, NULL)) AS SE,
           MAX(IFF(SEGMENT_CODE = 'Total', MARKET_WINS_LOW, NULL)) AS LOW, MAX(IFF(SEGMENT_CODE = 'Total', MARKET_WINS_HIGH, NULL)) AS HIGH,
           MAX(IFF(SEGMENT_CODE = 'Total', FLOCO_SIGN_UPS, NULL)) AS SIGN_UPS, MAX(IFF(SEGMENT_CODE = 'Total', MOVERS, NULL)) AS MOVERS,
           MAX(IFF(SEGMENT_CODE = 'RES_MOBILE', DIVERTED, NULL)) AS DIV_MOB, MAX(IFF(SEGMENT_CODE = 'RES_MOBILE', MARKET_WINS_SE, NULL)) AS SE_MOB,
           MAX(IFF(SEGMENT_CODE = 'RES_BUNDLE', DIVERTED, NULL)) AS DIV_BUN, MAX(IFF(SEGMENT_CODE = 'RES_BUNDLE', MARKET_WINS_SE, NULL)) AS SE_BUN
    FROM SID_ANALYTICS.SEMANTIC.FCT_FLOCO_WINS
), p AS (
    SELECT COUNT(*) AS N, (SELECT COUNT(*) FROM d) AS KEY_N,
           COUNT_IF(ABS(f.FLOCO_SHARE - d.KEY_SHARE) > 3.5 * SQRT(d.KEY_SHARE * (1 - d.KEY_SHARE) / f.ALL_)) AS OFF,
           MAX(ABS(f.FLOCO_SHARE - d.KEY_SHARE)) AS WORST
    FROM (SELECT *, SUM(FLOCO_PORT_INS) OVER () AS ALL_ FROM SID_ANALYTICS.SEMANTIC.FCT_FLOCO_DONOR) f
    JOIN d ON d.DONOR = f.DONOR_OPERATOR
), m AS (
    SELECT COUNT(*) AS MOVERS FROM SID_RAW.SYNTH.W_MAIN_CONTRACT WHERE CONTRACT_SEQ = 2 AND BRAND = 'Floco'
), b AS (
    SELECT SUM(FLOCO_CUSTOMERS_END) AS BASE FROM SID_ANALYTICS.SEMANTIC.FCT_FLOCO_MONTH
    WHERE MONTH_START = (SELECT MAX(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.FCT_FLOCO_MONTH)
), a AS (
    SELECT COUNT_IF(STATUS = 'Ativo') AS ACTIVE_SIGN_UPS FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER WHERE BRAND = 'Floco'
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_MARKET_PLAN METRICS floco_wins.floco_market_wins WHERE floco_wins.wins_segment = 'Total')
)
SELECT IFF(COALESCE(w.ROWS_ = 3 AND ABS(w.WINS - k.MARKET) <= 3.5 * w.SE AND ABS(w.DIV_MOB - k.DIV_MOB) <= 3.5 * w.SE_MOB
                    AND ABS(w.DIV_BUN - k.DIV_BUN) <= 3.5 * w.SE_BUN AND w.SIGN_UPS = k.SIGN_UPS AND w.MOVERS = m.MOVERS
                    AND p.N > 0 AND p.N = p.KEY_N AND p.OFF = 0 AND b.BASE > a.ACTIVE_SIGN_UPS AND ABS(v.FLOCO_MARKET_WINS - w.WINS) < 0.5, FALSE),
           'OK (Floco): ' || ROUND(w.WINS) || ' wins from the market estimated (95% interval ' || ROUND(w.LOW) || '-' || ROUND(w.HIGH) || ') against '
             || k.MARKET || ' in the answer key (' || ROUND((w.WINS - k.MARKET) / w.SE, 2) || ' standard errors); diverted within '
             || ROUND(GREATEST(ABS(w.DIV_MOB - k.DIV_MOB) / w.SE_MOB, ABS(w.DIV_BUN - k.DIV_BUN) / w.SE_BUN), 2) || '; donors within '
             || ROUND(100 * p.WORST, 2) || ' points; ' || w.MOVERS || ' movers to Floco as in the key; base ' || b.BASE,
           'CHECK FAILED (Floco): rows ' || COALESCE(w.ROWS_::VARCHAR, 'n/a') || '; wins ' || COALESCE(ROUND(w.WINS)::VARCHAR, 'n/a') || ' vs '
             || COALESCE(k.MARKET::VARCHAR, 'n/a') || ' (SE ' || COALESCE(ROUND(w.SE)::VARCHAR, 'n/a') || '); diverted mobile ' || COALESCE(ROUND(w.DIV_MOB)::VARCHAR, 'n/a')
             || ' vs ' || COALESCE(k.DIV_MOB::VARCHAR, 'n/a') || ', bundle ' || COALESCE(ROUND(w.DIV_BUN)::VARCHAR, 'n/a') || ' vs ' || COALESCE(k.DIV_BUN::VARCHAR, 'n/a')
             || '; sign-ups ' || COALESCE(w.SIGN_UPS::VARCHAR, 'n/a') || ' vs ' || COALESCE(k.SIGN_UPS::VARCHAR, 'n/a') || '; movers ' || COALESCE(w.MOVERS::VARCHAR, 'n/a')
             || ' vs ' || COALESCE(m.MOVERS::VARCHAR, 'n/a') || '; donors ' || COALESCE(p.N::VARCHAR, 'n/a') || ', off ' || COALESCE(p.OFF::VARCHAR, 'n/a')
             || '; base ' || COALESCE(b.BASE::VARCHAR, 'n/a') || '; view ' || COALESCE(v.FLOCO_MARKET_WINS::VARCHAR, 'n/a'))
FROM k CROSS JOIN w CROSS JOIN p CROSS JOIN m CROSS JOIN b CROSS JOIN a
LEFT JOIN v ON TRUE;

-- Contact policy (2we_contact_policy.sql): every kind of campaign's contacts, responses and opt-outs by channel are the answer
-- key's to the contact (W_CAMPAIGN_TARGET); each one's opt-outs per response is within 3.5 standard errors of the rule the
-- data was built with (the channel's chance of an opt-out, 2.5% by e-mail, 4% by SMS and 6% by phone, over the contacts'
-- average chance of a response, W_CAMPAIGN_PLAN.P_RESPONSE: 02_world_30_subscriptions.sql), the error that of the log of a
-- ratio of two counts; a customer's later contacts opt out no more often than the first, within 3.5 standard errors, in
-- every kind and channel; a channel is used only for the kind of campaign whose responses the data was built to change
-- something (the retention campaigns, W_CAMPAIGN_PLAN.EFFECT_MULT), and every such kind has a first channel; SV_MARKET_PLAN
-- reads the same contacts.
WITH k AS (
    SELECT c.CAMPAIGN_TYPE, t.CHANNEL, COUNT(*) AS CONTACTS, COUNT_IF(t.RESPONDED) AS RESPONSES, COUNT_IF(t.OPTED_OUT) AS OPT_OUTS,
           DECODE(t.CHANNEL, 'E-mail', 0.025, 'SMS', 0.04, 0.06) / AVG(p.P_RESPONSE) AS RULE_RATIO,
           MIN(p.EFFECT_MULT) < 1 AS HAS_EFFECT
    FROM SID_RAW.SYNTH.W_CAMPAIGN_TARGET t
    JOIN SID_RAW.SYNTH.W_CAMPAIGN_PLAN p ON p.CAMPAIGN_N = t.CAMPAIGN_N AND p.CUST_N = t.CUST_N
    JOIN SID_RAW.SYNTH.W_CAMPAIGN c ON c.CAMPAIGN_N = t.CAMPAIGN_N
    GROUP BY 1, 2
), m AS (
    SELECT COUNT(*) AS N, (SELECT COUNT(*) FROM k) AS KEY_N,
           COUNT_IF(s.CONTACTS <> k.CONTACTS OR s.RESPONSES <> k.RESPONSES OR s.OPT_OUTS <> k.OPT_OUTS) AS COUNTS_OFF,
           COUNT_IF(ABS(LN(s.OPT_OUTS::FLOAT / s.RESPONSES) - LN(k.RULE_RATIO)) > 3.5 * SQRT(1 / s.OPT_OUTS::FLOAT + 1 / s.RESPONSES::FLOAT)) AS RULE_OFF,
           MAX(ABS(LN(s.OPT_OUTS::FLOAT / s.RESPONSES) - LN(k.RULE_RATIO)) / SQRT(1 / s.OPT_OUTS::FLOAT + 1 / s.RESPONSES::FLOAT)) AS RULE_Z,
           COUNT_IF(s.POLICY <> 'Não usar' AND NOT k.HAS_EFFECT) AS USED_WITHOUT_EFFECT,
           COUNT(DISTINCT IFF(k.HAS_EFFECT, s.CAMPAIGN_TYPE, NULL)) AS EFFECT_KINDS,
           COUNT(DISTINCT IFF(k.HAS_EFFECT AND s.POLICY = 'Usar primeiro', s.CAMPAIGN_TYPE, NULL)) AS EFFECT_KINDS_USED,
           MAX(IFF(s.POLICY = 'Usar primeiro', s.CHANNEL || ' for ' || s.CAMPAIGN_TYPE, NULL)) AS FIRST_CHOICE,
           SUM(s.CONTACTS) AS CONTACTS, SUM(s.OPT_OUTS) AS OPT_OUTS, SUM(s.RESPONSES) AS RESPONSES
    FROM SID_ANALYTICS.SEMANTIC.FCT_CONTACT_POLICY s
    JOIN k ON k.CAMPAIGN_TYPE = s.CAMPAIGN_TYPE AND k.CHANNEL = s.CHANNEL
), f AS (
    -- the first contact against the later ones, in each kind and channel
    SELECT COUNT(*) AS N, COUNT_IF(ABS(L - F) > 3.5 * SQRT(F * (1 - F) * (1 / FN + 1 / LN_))) AS FATIGUE,
           MAX(ABS(L - F) / SQRT(F * (1 - F) * (1 / FN + 1 / LN_))) AS FATIGUE_Z
    FROM (SELECT CAMPAIGN_TYPE, CHANNEL,
                 SUM(IFF(CONTACT_NTH = 1, OPT_OUTS, 0))::FLOAT / NULLIF(SUM(IFF(CONTACT_NTH = 1, CONTACTS, 0)), 0) AS F,
                 SUM(IFF(CONTACT_NTH = 1, CONTACTS, 0))::FLOAT AS FN,
                 SUM(IFF(CONTACT_NTH > 1, OPT_OUTS, 0))::FLOAT / NULLIF(SUM(IFF(CONTACT_NTH > 1, CONTACTS, 0)), 0) AS L,
                 SUM(IFF(CONTACT_NTH > 1, CONTACTS, 0))::FLOAT AS LN_
          FROM SID_ANALYTICS.SEMANTIC.FCT_CONTACT_PRESSURE GROUP BY 1, 2)
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_MARKET_PLAN METRICS contact_policy.policy_contacts)
)
SELECT IFF(COALESCE(m.N > 0 AND m.N = m.KEY_N AND m.COUNTS_OFF = 0 AND m.RULE_OFF = 0 AND m.USED_WITHOUT_EFFECT = 0 AND m.EFFECT_KINDS > 0
                    AND m.EFFECT_KINDS_USED = m.EFFECT_KINDS AND f.N = m.N AND f.FATIGUE = 0 AND v.POLICY_CONTACTS = m.CONTACTS, FALSE),
           'OK (contact policy): ' || m.CONTACTS || ' contacts, ' || m.OPT_OUTS || ' opt-outs for ' || m.RESPONSES || ' responses, as in the answer key; every opt-outs per response within '
             || ROUND(m.RULE_Z, 2) || ' standard errors of the rule; later contacts within ' || ROUND(f.FATIGUE_Z, 2) || ' of the first; first choice ' || m.FIRST_CHOICE,
           'CHECK FAILED (contact policy): ' || COALESCE(m.N::VARCHAR, 'n/a') || ' of ' || COALESCE(m.KEY_N::VARCHAR, 'n/a') || ' channels and kinds; '
             || COALESCE(m.COUNTS_OFF::VARCHAR, 'n/a') || ' counts off; ' || COALESCE(m.RULE_OFF::VARCHAR, 'n/a') || ' off the rule (worst ' || COALESCE(ROUND(m.RULE_Z, 2)::VARCHAR, 'n/a')
             || '); ' || COALESCE(m.USED_WITHOUT_EFFECT::VARCHAR, 'n/a') || ' channels used where responses change nothing; ' || COALESCE(m.EFFECT_KINDS_USED::VARCHAR, 'n/a') || ' of '
             || COALESCE(m.EFFECT_KINDS::VARCHAR, 'n/a') || ' kinds with a first channel; fatigue ' || COALESCE(f.FATIGUE::VARCHAR, 'n/a') || ' of ' || COALESCE(f.N::VARCHAR, 'n/a')
             || '; view ' || COALESCE(v.POLICY_CONTACTS::VARCHAR, 'n/a'))
FROM m CROSS JOIN f
LEFT JOIN v ON TRUE;

-- Paper bills to electronic invoices (2se_digital_shift.sql): one row per customer on paper at the end of the data, the
-- very customers the deliveries the data was built with leave on paper then; their paper bills in the 12 months are the
-- deliveries'; SID's readiness (an e-mail or the app) misses at most one in a thousand of those the data was built to be
-- able to move, and never says one can when it cannot; business bills carry no discount; each customer's postage and
-- discount are those of DIGITAL_SHIFT_INFO, whose printing cost has no value; the action follows the
-- readiness; the learned rates were tested on every readiness band of the next year; SV_FINANCE reads the same customers.
WITH p AS (
    SELECT COUNT(*) AS N, COUNT(DISTINCT CUSTOMER_ID) AS KEYS_, SUM(PAPER_BILLS_12M) AS BILLS, SUM(NET_SAVING_12M_EUR) AS NET,
           SUM(IFF(IS_BUSINESS, NET_SAVING_12M_EUR, 0)) AS BUSINESS_NET, COUNT_IF(IS_BUSINESS AND DISCOUNT_EUR_BILL <> 0) AS BUSINESS_DISCOUNT,
           COUNT_IF(CAN_SWITCH) AS READY,
           COUNT_IF(ACTION = 'Pedir e-mail ou app' AND CAN_SWITCH OR ACTION <> 'Pedir e-mail ou app' AND NOT CAN_SWITCH) AS BAD_ACTION
    FROM SID_ANALYTICS.SEMANTIC.FCT_PAPER_BILL_CUSTOMER
), w AS (
    -- the rule the data was built with: postpaid customers active at the end whose e-invoices had not started by then;
    -- they can move with an e-mail, or with the app on the day
    SELECT e.CUST_N, d.HAS_EMAIL OR (d.APP_FROM <= x.END_DATE AND COALESCE(d.APP_TO, '9999-12-31') > x.END_DATE) AS CAN
    FROM SID_RAW.SYNTH.W_EINVOICE e
    CROSS JOIN SID_RAW.SYNTH.W_PARAM x
    JOIN SID_RAW.SYNTH.W_DIGITAL_ID d ON d.DIGITAL_N = e.DIGITAL_N
    JOIN SID_RAW.SYNTH.W_CUSTOMER c ON c.CUST_N = e.CUST_N
    LEFT JOIN SID_RAW.SYNTH.W_CUST_LIFE l ON l.CUST_N = e.CUST_N
    WHERE (e.EINV_FROM IS NULL OR e.EINV_FROM > x.END_DATE) AND c.ACQ_DATE <= x.END_DATE AND (l.CHURN_DATE IS NULL OR l.CHURN_DATE > x.END_DATE)
), k AS (
    SELECT COUNT(*) AS N, COUNT(f.CUSTOMER_ID) AS FOUND, COUNT_IF(w.CAN AND NOT f.CAN_SWITCH) AS MISSED, COUNT_IF(NOT w.CAN AND f.CAN_SWITCH) AS FALSE_READY
    FROM w LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_PAPER_BILL_CUSTOMER f ON f.CUSTOMER_ID = w.CUST_N + 1050000000000000
), b AS (
    SELECT COUNT(*) AS N
    FROM SID_RAW.SYNTH.W_BILL_DELIVERY wb
    CROSS JOIN (SELECT DATEADD(month, -11, MAX(IFF(IS_COMPLETE, MONTH_START, NULL))) AS BILLS_FROM, MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS BILLS_TO
                FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH) i
    JOIN SID_ANALYTICS.SEMANTIC.FCT_PAPER_BILL_CUSTOMER f ON f.CUSTOMER_ID = wb.CUST_N + 1050000000000000
    WHERE wb.MEDIUM = 'PAPER' AND DATE_TRUNC(month, wb.BILL_DATE) BETWEEN i.BILLS_FROM AND i.BILLS_TO
), t AS (
    SELECT COUNT(*) AS N, COUNT_IF(COHORT = 'Teste' AND PREDICTED_SWITCHES IS NOT NULL) AS TESTED,
           SUM(IFF(COHORT = 'Teste', SWITCHED, 0)) AS SWITCHED, SUM(IFF(COHORT = 'Teste', PREDICTED_SWITCHES, 0)) AS PREDICTED
    FROM SID_ANALYTICS.SEMANTIC.FCT_PAPER_SWITCH_TEST
), a AS (
    -- the assumptions: printing has no value, business bills no discount
    SELECT COUNT(*) AS N, COUNT_IF(ASSUMPTION_CODE = 'PRINT_COST' AND VALUE IS NULL) AS PRINT_EMPTY,
           COUNT_IF(ASSUMPTION_CODE = 'DISCOUNT_BUSINESS' AND VALUE = 0) AS BUSINESS_NONE
    FROM SID_ANALYTICS.SEMANTIC.DIGITAL_SHIFT_INFO
), pr AS (
    -- each customer's postage and residential discount are those of DIGITAL_SHIFT_INFO for its zone and region
    SELECT COUNT_IF(f.POSTAGE_EUR_BILL IS DISTINCT FROM ip.VALUE OR NOT f.IS_BUSINESS AND f.DISCOUNT_EUR_BILL IS DISTINCT FROM id.VALUE) AS PRICES_OFF
    FROM SID_ANALYTICS.SEMANTIC.FCT_PAPER_BILL_CUSTOMER f
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIGITAL_SHIFT_INFO ip ON ip.ASSUMPTION_CODE = IFF(f.POSTAGE_ZONE = 'Zona A', 'POSTAGE_ZONE_A', 'POSTAGE_ZONE_B')
    LEFT JOIN SID_ANALYTICS.SEMANTIC.DIGITAL_SHIFT_INFO id
      ON id.ASSUMPTION_CODE = DECODE(f.REGION, 'Madeira', 'DISCOUNT_MADEIRA', 'Açores', 'DISCOUNT_ACORES', 'DISCOUNT_CONTINENTE')
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_FINANCE METRICS paper_customers.paper_customer_count, paper_customers.paper_net_saving_eur)
)
SELECT IFF(COALESCE(p.N > 0 AND p.N = p.KEYS_ AND k.N = p.N AND k.FOUND = p.N AND k.MISSED <= 0.001 * p.N AND k.FALSE_READY = 0 AND b.N = p.BILLS
                    AND p.BUSINESS_DISCOUNT = 0 AND p.BAD_ACTION = 0 AND t.N = 8 AND t.TESTED = 4
                    AND a.N = 11 AND a.PRINT_EMPTY = 1 AND a.BUSINESS_NONE = 1 AND pr.PRICES_OFF = 0
                    AND v.PAPER_CUSTOMER_COUNT = p.N AND ABS(v.PAPER_NET_SAVING_EUR - p.NET) < 0.01, FALSE),
           'OK (paper bills): ' || p.N || ' customers on paper at the end and their ' || p.BILLS || ' paper bills in 12 months, as in the deliveries the data was built with; '
             || p.READY || ' can move now (' || k.MISSED || ' missed by SID, none wrongly); moving the business ones saves EUR ' || ROUND(p.BUSINESS_NET)
             || ' a year, the residential ones cost EUR ' || ROUND(p.BUSINESS_NET - p.NET) || ' more in discount than postage; the learned rates predicted '
             || ROUND(t.PREDICTED) || ' moves in the test year against ' || t.SWITCHED,
           'CHECK FAILED (paper bills): ' || COALESCE(p.N::VARCHAR, 'n/a') || ' rows (' || COALESCE(p.KEYS_::VARCHAR, 'n/a') || ' customers) against '
             || COALESCE(k.N::VARCHAR, 'n/a') || ' on paper in the data, ' || COALESCE(k.FOUND::VARCHAR, 'n/a') || ' found; readiness missed '
             || COALESCE(k.MISSED::VARCHAR, 'n/a') || ', wrongly ready ' || COALESCE(k.FALSE_READY::VARCHAR, 'n/a') || '; bills ' || COALESCE(p.BILLS::VARCHAR, 'n/a')
             || ' vs ' || COALESCE(b.N::VARCHAR, 'n/a') || '; business with a discount ' || COALESCE(p.BUSINESS_DISCOUNT::VARCHAR, 'n/a') || ', actions off '
             || COALESCE(p.BAD_ACTION::VARCHAR, 'n/a') || '; test rows ' || COALESCE(t.N::VARCHAR, 'n/a') || ', tested ' || COALESCE(t.TESTED::VARCHAR, 'n/a')
             || '; assumptions ' || COALESCE(a.N::VARCHAR, 'n/a') || ', print cost empty ' || COALESCE(a.PRINT_EMPTY::VARCHAR, 'n/a') || ', business discount none '
             || COALESCE(a.BUSINESS_NONE::VARCHAR, 'n/a') || ', prices off ' || COALESCE(pr.PRICES_OFF::VARCHAR, 'n/a')
             || '; view ' || COALESCE(v.PAPER_CUSTOMER_COUNT::VARCHAR, 'n/a') || ' customers, EUR ' || COALESCE(v.PAPER_NET_SAVING_EUR::VARCHAR, 'n/a'))
FROM p CROSS JOIN k CROSS JOIN b CROSS JOIN t CROSS JOIN a CROSS JOIN pr
LEFT JOIN v ON TRUE;

-- A data boost for long radio outages (2te_data_boost.sql): one row per radio problem over 24 hours and customer it reached,
-- every customer of those incidents; at least 95% of them had a mobile line on the problem's site while it was down in the
-- data the data was built with, and SID reaches every one who had (since data release V5 it records the mobile services each
-- problem hit); the credits are the outage credits SID books for those problems; a pack only where a capped postpaid line can
-- take it; the months add up; SV_SERVICE_QUALITY reads the same boosts.
WITH b AS (
    SELECT COUNT(*) AS N, COUNT(DISTINCT PROBLEM_ID, CUSTOMER_ID) AS KEYS_, COUNT(DISTINCT PROBLEM_ID) AS PROBLEMS,
           COUNT_IF(BOOST_GB > 0) AS BOOSTS, COUNT_IF(BOOST_GB > 0 AND CAPPED_LINES = 0 OR BOOST_GB = 0 AND CAPPED_LINES > 0) AS BAD_BOOST,
           SUM(BOOST_COST_EUR) AS COST, SUM(RETAIL_VALUE_EUR) AS WORTH, COALESCE(SUM(CREDIT_EUR), 0) AS CREDIT
    FROM SID_ANALYTICS.SEMANTIC.FCT_DATA_BOOST
), i AS (
    SELECT COUNT(*) AS N
    FROM SID_ANALYTICS.SEMANTIC.FCT_INCIDENT_CUSTOMER ic JOIN SID_ANALYTICS.SEMANTIC.FCT_INCIDENT p ON p.PROBLEM_ID = ic.PROBLEM_ID
    WHERE p.NETWORK = 'Rede rádio' AND p.IS_OVER_24H
), c AS (
    SELECT COALESCE(SUM(AMOUNT_EUR), 0) AS EUR FROM SID_ANALYTICS.SEMANTIC.FCT_SERVICE_CREDIT
    WHERE PROBLEM_ID IN (SELECT PROBLEM_ID FROM SID_ANALYTICS.SEMANTIC.FCT_INCIDENT WHERE NETWORK = 'Rede rádio' AND IS_OVER_24H)
), w AS (
    -- the customers the data was built with on each problem's site: a mobile line homed on it, with service while it was down
    -- (the rule loads/network_links.py links a problem's services by)
    SELECT DISTINCT p.PROBLEM_ID, l.CUST_N + 1050000000000000 AS CUSTOMER_ID
    FROM SID_ANALYTICS.SEMANTIC.FCT_INCIDENT p
    JOIN SID_RAW.SYNTH.W_SITE_OUTAGE o ON 6010000000000000 + o.OUTAGE_N = p.PROBLEM_ID
    JOIN SID_RAW.SYNTH.W_LINE_SITE ls ON ls.SITE_N = o.SITE_N AND ls.LINE_TYPE = 'MOBILE'
    JOIN SID_RAW.SYNTH.W_LINE l ON l.LINE_N = ls.LINE_N AND l.START_DATE <= o.DOWN_TO::DATE AND COALESCE(l.END_DATE, '9999-12-31') > o.DOWN_FROM::DATE
    WHERE p.NETWORK = 'Rede rádio' AND p.IS_OVER_24H AND p.PROBLEM_ID IN (SELECT PROBLEM_ID FROM SID_ANALYTICS.SEMANTIC.FCT_DATA_BOOST)
), k AS (
    SELECT COUNT(*) AS ON_SITE, COUNT(d.CUSTOMER_ID) AS REACHED
    FROM w LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_DATA_BOOST d ON d.PROBLEM_ID = w.PROBLEM_ID AND d.CUSTOMER_ID = w.CUSTOMER_ID
), m AS (
    SELECT SUM(CUSTOMER_PROBLEMS) AS N, SUM(BOOSTS) AS BOOSTS, SUM(BOOST_COST_EUR) AS COST FROM SID_ANALYTICS.SEMANTIC.FCT_DATA_BOOST_MONTH
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SERVICE_QUALITY METRICS data_boost_months.boost_customer_problems, data_boosts.boost_eligible)
)
SELECT IFF(COALESCE(b.N > 0 AND b.N = b.KEYS_ AND b.N = i.N AND k.REACHED >= 0.95 * b.N AND k.REACHED = k.ON_SITE
                    AND ABS(b.CREDIT - c.EUR) < 0.01 AND b.BAD_BOOST = 0 AND m.N = b.N AND m.BOOSTS = b.BOOSTS AND ABS(m.COST - b.COST) < 1
                    AND v.BOOST_CUSTOMER_PROBLEMS = b.N AND v.BOOST_ELIGIBLE = b.BOOSTS, FALSE),
           'OK (data boost): ' || b.N || ' customers ' || b.PROBLEMS || ' radio problems over 24 hours reached, ' || ROUND(100 * k.REACHED / b.N, 1)
             || '% of them on the problem''s site in the data, which had ' || k.ON_SITE || ' there (SID reaches all of them); '
             || b.BOOSTS || ' boosts would cost EUR ' || ROUND(b.COST) || ', worth EUR ' || ROUND(b.WORTH) || ' at the pack''s price; outage credits EUR '
             || ROUND(b.CREDIT, 2) || ' as booked',
           'CHECK FAILED (data boost): ' || COALESCE(b.N::VARCHAR, 'n/a') || ' rows (' || COALESCE(b.KEYS_::VARCHAR, 'n/a') || ' keys) for '
             || COALESCE(i.N::VARCHAR, 'n/a') || ' incident customers; on the site ' || COALESCE(k.REACHED::VARCHAR, 'n/a') || ' of '
             || COALESCE(k.ON_SITE::VARCHAR, 'n/a') || '; credits ' || COALESCE(b.CREDIT::VARCHAR, 'n/a') || ' vs ' || COALESCE(c.EUR::VARCHAR, 'n/a')
             || '; packs off ' || COALESCE(b.BAD_BOOST::VARCHAR, 'n/a') || '; months ' || COALESCE(m.N::VARCHAR, 'n/a') || ', ' || COALESCE(m.BOOSTS::VARCHAR, 'n/a')
             || ' boosts; view ' || COALESCE(v.BOOST_CUSTOMER_PROBLEMS::VARCHAR, 'n/a') || ', ' || COALESCE(v.BOOST_ELIGIBLE::VARCHAR, 'n/a'))
FROM b CROSS JOIN i CROSS JOIN c CROSS JOIN k CROSS JOIN m
LEFT JOIN v ON TRUE;

-- Cost to serve (2yd_cost_to_serve.sql): one row per customer and whole year; each cost's source total is what the
-- invoices, settlements and commissions the data was built with charged in those months (the outsourcer's care invoices,
-- the contractors' invoices for repairs and installations, the partner networks' roaming and MEO's termination, the
-- dealers' commissions less clawbacks); every measured or shared cost is shared out whole (within 0.1%: the customers'
-- care is rounded to the cent), the energy short only of the visitors' traffic; the cost to serve adds up its items and
-- the margin is revenue less it; SV_FINANCE reads the same cost.
WITH c AS (
    SELECT COUNT(*) AS N, COUNT(DISTINCT YEAR, CUSTOMER_ID) AS KEYS_, COUNT(DISTINCT YEAR) AS YEARS,
           COUNT_IF(ABS(COST_TO_SERVE_EUR - (CARE_EUR + REPAIR_EUR + ROAMING_EUR + INTERCONNECT_EUR + ENERGY_EUR + POSTAGE_EUR + BAD_DEBT_EUR)) > 0.005
                    OR ABS(MARGIN_EUR - (REVENUE_EUR - COST_TO_SERVE_EUR)) > 0.005 OR ABS(ACQUISITION_EUR - (INSTALL_EUR + COMMISSION_EUR)) > 0.005) AS BAD_SUMS,
           SUM(IFF(YEAR = 2025, REVENUE_EUR, 0)) AS REVENUE_25, SUM(IFF(YEAR = 2025, COST_TO_SERVE_EUR, 0)) AS COST_25
    FROM SID_ANALYTICS.SEMANTIC.FCT_COST_TO_SERVE
), p AS (
    SELECT COUNT(*) AS N,
           COUNT_IF(POOL_CODE NOT IN ('ENERGIA', 'TELEVENDAS') AND ABS(UNALLOCATED_EUR) > GREATEST(5, 0.001 * ABS(SOURCE_EUR))) AS NOT_WHOLE,
           COUNT_IF(POOL_CODE = 'ENERGIA' AND NOT (ALLOCATED_EUR <= SOURCE_EUR AND ALLOCATED_EUR >= 0.8 * SOURCE_EUR)) AS ENERGY_OFF
    FROM SID_ANALYTICS.SEMANTIC.FCT_COST_TO_SERVE_POOL
), mon AS (
    SELECT d.MONTH_START, d.YEAR FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH d
    JOIN (SELECT YEAR, MIN(MONTHS) AS MONTHS FROM SID_ANALYTICS.SEMANTIC.FCT_COST_TO_SERVE GROUP BY 1) y ON y.YEAR = d.YEAR AND d.MONTH_OF_YEAR <= y.MONTHS
), w AS (
    -- what the data was built to charge in those months
    SELECT mon.YEAR, SUM(x.BPO) AS BPO, SUM(x.FIELD) AS FIELD, SUM(x.ROAM) AS ROAM, SUM(x.IC) AS IC, SUM(x.COMMISSION) AS COMMISSION
    FROM mon
    JOIN (SELECT MONTH_START, AMOUNT_NET AS BPO, 0 AS FIELD, 0 AS ROAM, 0 AS IC, 0 AS COMMISSION FROM SID_RAW.SYNTH.W_CARE_BPO_INVOICE
          UNION ALL SELECT MONTH_START, 0, AMOUNT_NET, 0, 0, 0 FROM SID_RAW.SYNTH.W_CONTRACTOR_INVOICE
          UNION ALL SELECT MONTH_START, 0, 0, IFF(KIND = 'ROAMING', AMOUNT_EUR, 0), IFF(KIND = 'INTERLIGACAO', AMOUNT_EUR, 0), 0
                    FROM SID_RAW.SYNTH.W_SETTLEMENT_LINE WHERE DIRECTION = 'A_PAGAR'
          UNION ALL SELECT EARNED_MONTH, 0, 0, 0, 0, AMOUNT FROM SID_RAW.SYNTH.W_COMMISSION
          UNION ALL SELECT DATE_TRUNC(month, CLAWBACK_DATE), 0, 0, 0, 0, -CLAWBACK_AMOUNT FROM SID_RAW.SYNTH.W_COMMISSION WHERE CLAWBACK_AMOUNT > 0) x
      ON x.MONTH_START = mon.MONTH_START
    GROUP BY 1
), s AS (
    SELECT q.YEAR, SUM(IFF(q.POOL_CODE IN ('REPARACOES', 'INSTALACOES'), q.SOURCE_EUR, 0)) AS FIELD, SUM(IFF(q.POOL_CODE = 'ROAMING', q.SOURCE_EUR, 0)) AS ROAM,
           SUM(IFF(q.POOL_CODE = 'INTERLIGACAO', q.SOURCE_EUR, 0)) AS IC, SUM(IFF(q.POOL_CODE = 'COMISSOES', q.SOURCE_EUR, 0)) AS COMMISSION
    FROM SID_ANALYTICS.SEMANTIC.FCT_COST_TO_SERVE_POOL q GROUP BY 1
), b AS (
    SELECT mon.YEAR, SUM(m.COST_EUR) AS BPO FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_COST_MONTH m JOIN mon ON mon.MONTH_START = m.MONTH_START
    WHERE m.EMPLOYER = 'Atalaia Contact' GROUP BY 1
), k AS (
    SELECT COUNT(*) AS YEARS,
           COUNT_IF(ABS(s.FIELD - w.FIELD) < 0.01 AND ABS(s.ROAM - w.ROAM) < 0.01 AND ABS(s.IC - w.IC) < 0.01 AND ABS(s.COMMISSION - w.COMMISSION) < 0.01
                    AND ABS(b.BPO - w.BPO) < 0.01) AS AS_BUILT
    FROM w JOIN s ON s.YEAR = w.YEAR JOIN b ON b.YEAR = w.YEAR
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_FINANCE METRICS cost_to_serve.cts_cost_eur WHERE cost_to_serve.cts_year = 2025)
)
SELECT IFF(COALESCE(c.N > 0 AND c.N = c.KEYS_ AND c.YEARS >= 2 AND c.BAD_SUMS = 0 AND p.N = 11 * c.YEARS AND p.NOT_WHOLE = 0 AND p.ENERGY_OFF = 0
                    AND k.YEARS = c.YEARS AND k.AS_BUILT = c.YEARS AND ABS(v.CTS_COST_EUR - c.COST_25) < 0.01, FALSE),
           'OK (cost to serve): ' || c.N || ' customer-years over ' || c.YEARS || ' years, every cost shared out whole and its source as the invoices, settlements and '
             || 'commissions the data was built with charged; 2025: revenue EUR ' || ROUND(c.REVENUE_25 / 1e6, 2) || 'M, cost to serve EUR ' || ROUND(c.COST_25 / 1e6, 2)
             || 'M (' || ROUND(100 * c.COST_25 / c.REVENUE_25, 1) || '% of revenue)',
           'CHECK FAILED (cost to serve): ' || COALESCE(c.N::VARCHAR, 'n/a') || ' rows (' || COALESCE(c.KEYS_::VARCHAR, 'n/a') || ' keys) over '
             || COALESCE(c.YEARS::VARCHAR, 'n/a') || ' years, ' || COALESCE(c.BAD_SUMS::VARCHAR, 'n/a') || ' rows not adding up; ' || COALESCE(p.N::VARCHAR, 'n/a')
             || ' pools, ' || COALESCE(p.NOT_WHOLE::VARCHAR, 'n/a') || ' not shared out whole, energy off ' || COALESCE(p.ENERGY_OFF::VARCHAR, 'n/a') || '; sources as built in '
             || COALESCE(k.AS_BUILT::VARCHAR, 'n/a') || ' of ' || COALESCE(k.YEARS::VARCHAR, 'n/a') || ' years; view ' || COALESCE(v.CTS_COST_EUR::VARCHAR, 'n/a')
             || ' vs ' || COALESCE(c.COST_25::VARCHAR, 'n/a'))
FROM c CROSS JOIN p CROSS JOIN k
LEFT JOIN v ON TRUE;

-- Copper exit (2uc_copper_exit.sql): every home on copper at the end of the data in the answer key is a row here and no
-- other, with its average internet use over its whole months of the last 12 within a rounding step; the sites with
-- 3.6 GHz are the key's; the copper rent and the router price carry no value; each scenario adds up to its homes, moves
-- no home out of reach, keeps every sector within the PRB limit, and the wider reach moves no fewer homes;
-- SV_NETWORK_PLAN reads the same homes.
WITH cal AS (
    SELECT MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_MONTH, MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), kl AS (
    SELECT l.LINE_N, l.LINE_SEQ FROM SID_RAW.SYNTH.W_LINE l CROSS JOIN cal
    WHERE l.COMPONENT = 'DSL_30' AND l.START_DATE <= cal.DATA_END AND (l.END_DATE IS NULL OR l.END_DATE > cal.DATA_END)
), ku AS (
    SELECT u.LINE_N, AVG(u.DATA_MB) / 1024 AS GB
    FROM SID_RAW.SYNTH.W_USAGE_MONTH u JOIN kl ON kl.LINE_N = u.LINE_N CROSS JOIN cal
    WHERE u.LINE_TYPE = 'BROADBAND' AND u.MONTH_START BETWEEN DATEADD(month, -11, cal.LAST_MONTH) AND cal.LAST_MONTH AND u.ACTIVE_FRACTION = 1
    GROUP BY 1
), h AS (
    SELECT COUNT(*) AS N, COUNT(h.ACCESS_ID) AS FOUND, COUNT_IF(ABS(h.GB_MONTH - ku.GB) > 0.01) AS USE_OFF,
           (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_COPPER_HOME) AS ROWS_
    FROM kl
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_COPPER_HOME h ON h.ACCESS_ID = kl.LINE_SEQ + 2020000000000000
    LEFT JOIN ku ON ku.LINE_N = kl.LINE_N
), ks AS (
    SELECT DISTINCT c.SITE_N + 3000000000000000 AS SITE_ID FROM SID_RAW.SYNTH.W_CELL c CROSS JOIN cal WHERE c.BAND = 'n78' AND c.START_DATE <= cal.DATA_END
), s AS (
    SELECT (SELECT COUNT(*) FROM ks) AS N, COUNT(*) AS ROWS_, COUNT(ks.SITE_ID) AS FOUND
    FROM SID_ANALYTICS.SEMANTIC.FCT_COPPER_SITE f LEFT JOIN ks ON ks.SITE_ID = f.SITE_ID
), i AS (
    SELECT COUNT_IF(ASSUMPTION_CODE IN ('COPPER_RENT', 'ROUTER_PRICE') AND VALUE IS NULL) AS UNSOURCED_EMPTY,
           MAX(IFF(ASSUMPTION_CODE = 'PRB_LIMIT', VALUE, NULL)) AS LIM
    FROM SID_ANALYTICS.SEMANTIC.COPPER_EXIT_INFO
), sc AS (
    SELECT COUNT(*) AS N, COUNT_IF(sc.COPPER_HOMES <> h.N OR sc.HOMES_MOVED > sc.HOMES_IN_REACH OR sc.MAX_PRB_AFTER > i.LIM) AS OFF,
           MAX(IFF(sc.SCENARIO_ORDER = 1, sc.HOMES_MOVED, NULL)) AS MOVED_1, MAX(IFF(sc.SCENARIO_ORDER = 3, sc.HOMES_MOVED, NULL)) AS MOVED_3,
           MAX(IFF(sc.SCENARIO_ORDER = 3, sc.SAVED_EUR_YEAR, NULL)) AS SAVED_3, MAX(IFF(sc.SCENARIO_ORDER = 3, sc.ROUTER_BREAK_EVEN_EUR, NULL)) AS BE_3
    FROM SID_ANALYTICS.SEMANTIC.FCT_COPPER_SCENARIO sc CROSS JOIN h CROSS JOIN i
), r AS (
    -- the homes moved in the widest scenario today, recounted from the homes
    SELECT COUNT_IF(REACH <> 'Fora do alcance' AND FITS_TODAY) AS MOVED_3, COUNT_IF(REACH = 'Fora do alcance' AND (FITS_TODAY OR FITS_NEXT_YEAR)) AS OUT_FITS
    FROM SID_ANALYTICS.SEMANTIC.FCT_COPPER_HOME
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK_PLAN METRICS copper_homes.copper_home_count)
)
SELECT IFF(COALESCE(h.N > 0 AND h.FOUND = h.N AND h.ROWS_ = h.N AND h.USE_OFF = 0 AND s.N > 0 AND s.ROWS_ = s.N AND s.FOUND = s.N
                    AND i.UNSOURCED_EMPTY = 2 AND sc.N = 4 AND sc.OFF = 0 AND sc.MOVED_3 >= sc.MOVED_1 AND r.MOVED_3 = sc.MOVED_3 AND r.OUT_FITS = 0
                    AND v.COPPER_HOME_COUNT = h.N, FALSE),
           'OK (copper exit): ' || h.N || ' homes on copper as in the answer key, ' || s.N || ' sites with 3.6 GHz; ' || sc.MOVED_1 || ' could move to 5G fixed wireless in their own H3 cell, '
             || sc.MOVED_3 || ' with the cells next to it, saving EUR ' || ROUND(sc.SAVED_3) || ' a year in repairs and credits (a router break-even of EUR '
             || sc.BE_3 || ' before the copper rent)',
           'CHECK FAILED (copper exit): ' || COALESCE(h.FOUND::VARCHAR, 'n/a') || ' of ' || COALESCE(h.N::VARCHAR, 'n/a') || ' homes found, ' || COALESCE(h.ROWS_::VARCHAR, 'n/a')
             || ' rows, use off ' || COALESCE(h.USE_OFF::VARCHAR, 'n/a') || '; sites ' || COALESCE(s.FOUND::VARCHAR, 'n/a') || ' of ' || COALESCE(s.N::VARCHAR, 'n/a')
             || ' (' || COALESCE(s.ROWS_::VARCHAR, 'n/a') || ' rows); unsourced inputs empty ' || COALESCE(i.UNSOURCED_EMPTY::VARCHAR, 'n/a') || ' of 2; scenarios '
             || COALESCE(sc.N::VARCHAR, 'n/a') || ', off ' || COALESCE(sc.OFF::VARCHAR, 'n/a') || ', moved ' || COALESCE(sc.MOVED_3::VARCHAR, 'n/a') || ' vs '
             || COALESCE(r.MOVED_3::VARCHAR, 'n/a') || '; view ' || COALESCE(v.COPPER_HOME_COUNT::VARCHAR, 'n/a'))
FROM h CROSS JOIN s CROSS JOIN i CROSS JOIN sc CROSS JOIN r
LEFT JOIN v ON TRUE;

-- Site energy (2ue_energy.sql): every site-month the data was built with is a row here, with the same grid kWh, diesel
-- litres, data carried, price, grid and diesel cost to the cent, and the kWh within a rounding step; the days metered add
-- up to the months; the mains failures are the key's, and the hours on a generator and dark agree with the key's power
-- events within 0.1%; the site table adds up to the months of its window, covers every site, and its action follows its
-- excess and rank; SV_NETWORK_PLAN reads the same energy.
WITH c AS (
    SELECT COUNT(*) AS N, COUNT(e.SITE_ID) AS FOUND,
           COUNT_IF(ABS(e.KWH - w.KWH) > 0.11 OR e.KWH_GRID <> w.KWH_GRID OR e.DIESEL_L <> w.DIESEL_L OR e.TRAFFIC_GB <> w.TRAFFIC_GB
                    OR e.TARIFF_EUR_KWH <> w.TARIFF_EUR_KWH OR e.GRID_EUR <> w.GRID_EUR OR e.DIESEL_EUR <> w.DIESEL_EUR OR e.DAYS <> w.DAYS) AS DISAGREE
    FROM SID_RAW.SYNTH.W_SITE_ENERGY_MONTH w
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_SITE_ENERGY_MONTH e ON e.SITE_ID = w.SITE_N + 3000000000000000 AND e.MONTH_START = w.MONTH_START
), m AS (
    SELECT COUNT(*) AS N, SUM(DAYS) AS DAYS, SUM(KWH) AS KWH, SUM(MAINS_FAILURES) AS FAILS, SUM(GENERATOR_HOURS) AS GEN_H, SUM(DARK_HOURS) AS DARK_H
    FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_ENERGY_MONTH
), dd AS (
    SELECT COUNT(*) AS N, SUM(KWH) AS KWH FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_ENERGY_DAY WHERE MONTH_START IS NOT NULL
), k AS (
    -- the key's power events, split by month as the months are
    SELECT COUNT(DISTINCT e.POWER_EVENT_N) AS FAILS,
           SUM(IFF(e.GEN_FROM < e.GEN_TO AND e.GEN_FROM < DATEADD(month, 1, mo.MONTH_START) AND e.GEN_TO > mo.MONTH_START,
                   DATEDIFF(minute, GREATEST(e.GEN_FROM, mo.MONTH_START::TIMESTAMP_NTZ), LEAST(e.GEN_TO, DATEADD(month, 1, mo.MONTH_START)::TIMESTAMP_NTZ)), 0)) / 60 AS GEN_H,
           SUM(IFF(e.DARK_FROM < DATEADD(month, 1, mo.MONTH_START) AND e.DARK_TO > mo.MONTH_START,
                   DATEDIFF(minute, GREATEST(e.DARK_FROM, mo.MONTH_START::TIMESTAMP_NTZ), LEAST(e.DARK_TO, DATEADD(month, 1, mo.MONTH_START)::TIMESTAMP_NTZ)), 0)) / 60 AS DARK_H
    FROM SID_RAW.SYNTH.W_SITE_POWER_EVENT e
    CROSS JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH mo
), w AS (
    -- the site table's window: the last 12 complete months
    SELECT COUNT(DISTINCT e.SITE_ID) AS SITES, SUM(e.KWH) AS KWH, SUM(e.ENERGY_EUR) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_ENERGY_MONTH e
    CROSS JOIN (SELECT MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_MONTH FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH) cal
    WHERE e.MONTH_START BETWEEN DATEADD(month, -11, cal.LAST_MONTH) AND cal.LAST_MONTH
), s AS (
    SELECT COUNT(*) AS N, SUM(KWH) AS KWH, SUM(ENERGY_EUR) AS EUR, COUNT_IF(EXCESS_KWH > 0) AS ABOVE, SUM(EXCESS_KWH) AS EXCESS_KWH, SUM(EXCESS_EUR) AS EXCESS_EUR,
           COUNT_IF(ACTION = 'Rever consumo') AS REVIEW,
           COUNT_IF(ACTION <> CASE WHEN EXCESS_KWH > 0 AND ENERGY_RANK <= CEIL(0.1 * (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_ENERGY)) THEN 'Rever consumo'
                                   WHEN EXCESS_KWH > 0 THEN 'Vigiar' ELSE 'Sem ação' END OR EXCESS_KWH < 0) AS ACTION_OFF
    FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_ENERGY
), d AS (
    SELECT COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.DIM_SITE
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK_PLAN METRICS site_energy.site_energy_kwh)
)
SELECT IFF(COALESCE(c.N > 0 AND c.FOUND = c.N AND c.DISAGREE = 0 AND m.N = c.N AND dd.N = m.DAYS AND ABS(dd.KWH - m.KWH) <= 0.05 * m.N AND m.FAILS = k.FAILS
                    AND ABS(m.GEN_H - k.GEN_H) <= 0.001 * k.GEN_H AND ABS(m.DARK_H - k.DARK_H) <= 0.001 * k.DARK_H
                    AND s.N = d.N AND w.SITES = s.N AND ABS(s.KWH - w.KWH) < 1 AND ABS(s.EUR - w.EUR) < 0.01 AND s.ACTION_OFF = 0
                    AND ABS(v.SITE_ENERGY_KWH - s.KWH) < 1, FALSE),
           'OK (site energy): ' || c.N || ' site-months as in the answer key, ' || m.FAILS || ' mains failures and ' || ROUND(m.GEN_H) || ' hours on a generator; over the last 12 months '
             || s.N || ' sites drew ' || ROUND(s.KWH / 1e6, 2) || ' GWh for EUR ' || ROUND(s.EUR) || ', ' || s.ABOVE || ' of them ' || ROUND(s.EXCESS_KWH / 1e6, 2)
             || ' GWh above their peers (EUR ' || ROUND(s.EXCESS_EUR) || ' a year), ' || s.REVIEW || ' to review',
           'CHECK FAILED (site energy): ' || COALESCE(c.FOUND::VARCHAR, 'n/a') || ' of ' || COALESCE(c.N::VARCHAR, 'n/a') || ' site-months found, '
             || COALESCE(c.DISAGREE::VARCHAR, 'n/a') || ' disagreeing, ' || COALESCE(m.N::VARCHAR, 'n/a') || ' rows; days metered ' || COALESCE(dd.N::VARCHAR, 'n/a')
             || ' vs ' || COALESCE(m.DAYS::VARCHAR, 'n/a') || '; mains failures ' || COALESCE(m.FAILS::VARCHAR, 'n/a')
             || ' vs ' || COALESCE(k.FAILS::VARCHAR, 'n/a') || '; generator hours ' || COALESCE(ROUND(m.GEN_H, 1)::VARCHAR, 'n/a') || ' vs ' || COALESCE(ROUND(k.GEN_H, 1)::VARCHAR, 'n/a')
             || '; dark hours ' || COALESCE(ROUND(m.DARK_H, 1)::VARCHAR, 'n/a') || ' vs ' || COALESCE(ROUND(k.DARK_H, 1)::VARCHAR, 'n/a') || '; sites '
             || COALESCE(s.N::VARCHAR, 'n/a') || ' vs ' || COALESCE(d.N::VARCHAR, 'n/a') || ', kWh ' || COALESCE(ROUND(s.KWH)::VARCHAR, 'n/a') || ' vs ' || COALESCE(ROUND(w.KWH)::VARCHAR, 'n/a')
             || ', action off ' || COALESCE(s.ACTION_OFF::VARCHAR, 'n/a') || '; view ' || COALESCE(v.SITE_ENERGY_KWH::VARCHAR, 'n/a'))
FROM c CROSS JOIN m CROSS JOIN dd CROSS JOIN k CROSS JOIN w CROSS JOIN s CROSS JOIN d
LEFT JOIN v ON TRUE;

-- Field contractors (2ve_contractors.sql): every invoice line the data was built with, from the first month of the
-- calendar, is the same count of installations, repairs and call-outs here at the same price, the month not yet
-- invoiced included; every invoice SID holds reconciles with the visits SID records; each contractor's own-failure rate
-- is within 3.5 standard errors of the key's; each district has its own contractor's row as in the key and its other
-- candidates only from the districts next to it, with a switch proposed only where it saves; SV_PARTNER_PLAN reads the
-- same invoices.
WITH k AS (
    SELECT i.CONTRACTOR_N + 1210000000000200 AS PARTNER_ID, i.MONTH_START,
           SUM(IFF(i.SERVICE = 'INSTALACAO', i.VISITS, 0)) AS INSTALLS, SUM(IFF(i.SERVICE = 'REPARACAO', i.VISITS, 0)) AS REPAIRS,
           SUM(IFF(i.SERVICE NOT IN ('INSTALACAO', 'REPARACAO'), i.VISITS, 0)) AS CALLOUTS, SUM(i.AMOUNT_NET) AS EUR
    FROM SID_RAW.SYNTH.W_CONTRACTOR_INVOICE i
    WHERE i.MONTH_START >= (SELECT MIN(MONTH_START) FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH)
    GROUP BY 1, 2
), c AS (
    SELECT COUNT(*) AS N, COUNT(m.PARTNER_ID) AS FOUND,
           COUNT_IF(m.INSTALLS <> k.INSTALLS OR m.REPAIRS <> k.REPAIRS OR m.CALLOUTS <> k.CALLOUTS OR ABS(m.VALUE_AT_PRICES_EUR - k.EUR) > 0.005) AS DISAGREE,
           SUM(IFF(m.SETTLEMENT_ID IS NULL, k.EUR, 0)) AS NOT_INVOICED
    FROM k LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_CONTRACTOR_MONTH m ON m.PARTNER_ID = k.PARTNER_ID AND m.MONTH_START = k.MONTH_START
), m AS (
    SELECT COUNT(*) AS N, COUNT(SETTLEMENT_ID) AS INVOICES, COUNT_IF(SETTLEMENT_ID IS NOT NULL AND NOT IS_RECONCILED) AS UNRECONCILED, SUM(INVOICED_EUR) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_CONTRACTOR_MONTH
), s AS (
    SELECT COUNT(*) AS N, COUNT(w.CONTRACTOR_N) AS FOUND,
           COUNT_IF(f.INSTALL_EUR <> w.INSTALL_EUR OR f.REPAIR_EUR <> w.REPAIR_EUR OR f.CALLOUT_EUR <> w.CALLOUT_EUR) AS PRICE_OFF,
           COUNT_IF(ABS(f.OWN_FAILURE_RATE - w.OWN_FAIL_PCT / 100) > 3.5 * f.OWN_FAILURE_SE) AS RATE_OFF,
           MAX(ABS(f.OWN_FAILURE_RATE - w.OWN_FAIL_PCT / 100) / NULLIF(f.OWN_FAILURE_SE, 0)) AS WORST_Z
    FROM SID_ANALYTICS.SEMANTIC.FCT_CONTRACTOR f
    LEFT JOIN SID_RAW.SYNTH.W_CONTRACTOR w ON w.CONTRACTOR_N = f.PARTNER_ID - 1210000000000200
    WHERE f.PERIOD = 'Todo o período'
), d AS (
    SELECT COUNT(DISTINCT x.DISTRICT) AS DISTRICTS, COUNT_IF(x.IS_CURRENT) AS CURRENT_ROWS,
           COUNT_IF(x.IS_CURRENT AND (w.CONTRACTOR_N IS NULL OR x.CANDIDATE_ID <> w.CONTRACTOR_N + 1210000000000200)) AS CURRENT_OFF,
           COUNT_IF(NOT x.IS_CURRENT AND x.VIA_DISTRICTS IS NULL) AS NOT_NEXT_TO,
           COUNT_IF(x.ACTION = 'Propor mudança' AND x.SAVING_EUR <= 0) AS BAD_PROPOSAL,
           COUNT_IF(x.ACTION = 'Propor mudança') AS PROPOSALS, SUM(IFF(x.ACTION = 'Propor mudança', x.SAVING_EUR, 0)) AS SAVING
    FROM SID_ANALYTICS.SEMANTIC.FCT_CONTRACTOR_DISTRICT x
    LEFT JOIN SID_RAW.SYNTH.W_CONTRACTOR_DISTRICT w ON w.DISTRICT = x.DISTRICT
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNER_PLAN METRICS contractor_months.contractor_invoiced_eur)
)
SELECT IFF(COALESCE(c.N > 0 AND c.FOUND = c.N AND c.DISAGREE = 0 AND m.N = c.N AND m.INVOICES > 0 AND m.UNRECONCILED = 0
                    AND s.N = 8 AND s.FOUND = s.N AND s.PRICE_OFF = 0 AND s.RATE_OFF = 0
                    AND d.DISTRICTS = 20 AND d.CURRENT_ROWS = d.DISTRICTS AND d.CURRENT_OFF = 0 AND d.NOT_NEXT_TO = 0 AND d.BAD_PROPOSAL = 0
                    AND ABS(v.CONTRACTOR_INVOICED_EUR - m.EUR) < 0.01, FALSE),
           'OK (field contractors): ' || c.N || ' contractor-months as in the answer key, ' || m.INVOICES || ' invoices reconciled (EUR ' || ROUND(m.EUR)
             || '), EUR ' || ROUND(c.NOT_INVOICED) || ' not yet invoiced; own-failure rates within ' || ROUND(s.WORST_Z, 1) || ' standard errors of the key; '
             || d.PROPOSALS || ' districts could switch to a neighbour for EUR ' || ROUND(d.SAVING) || ' a year',
           'CHECK FAILED (field contractors): ' || COALESCE(c.FOUND::VARCHAR, 'n/a') || ' of ' || COALESCE(c.N::VARCHAR, 'n/a') || ' contractor-months found, '
             || COALESCE(c.DISAGREE::VARCHAR, 'n/a') || ' disagreeing, ' || COALESCE(m.N::VARCHAR, 'n/a') || ' rows, ' || COALESCE(m.UNRECONCILED::VARCHAR, 'n/a')
             || ' invoices not reconciled; contractors ' || COALESCE(s.FOUND::VARCHAR, 'n/a') || ', prices off ' || COALESCE(s.PRICE_OFF::VARCHAR, 'n/a')
             || ', rates off ' || COALESCE(s.RATE_OFF::VARCHAR, 'n/a') || '; districts ' || COALESCE(d.DISTRICTS::VARCHAR, 'n/a') || ', current off '
             || COALESCE(d.CURRENT_OFF::VARCHAR, 'n/a') || ', not next to ' || COALESCE(d.NOT_NEXT_TO::VARCHAR, 'n/a') || ', bad proposals '
             || COALESCE(d.BAD_PROPOSAL::VARCHAR, 'n/a') || '; view ' || COALESCE(v.CONTRACTOR_INVOICED_EUR::VARCHAR, 'n/a'))
FROM c CROSS JOIN m CROSS JOIN s CROSS JOIN d
LEFT JOIN v ON TRUE;

-- Minimum term (2xb_minimum_term.sql): each renewal falling due in the data that SID shows is one the answer key drew
-- and each one the key drew is in SID, with at most 0.1% either way; every renewal and, from 90 days into the data (an
-- offer is made 30 to 90 days before), every retention offer and its answer is the key's draw; in every segment the
-- share renewed is within a point of the segment's own rule (W_CHURN_RULE.RENEWAL_SHARE: the retention offers accepted,
-- or, for large companies and public bodies, every term end of a customer who stays, so their term ends whose customer
-- left for another operator, the price or the quality of service within RENEWAL_LOST_DAYS are left out), or 3.5
-- standard errors where a segment is too small for that (the generator holds its own share to the point); in every
-- term state the monthly rate of leaving is
-- within 3 standard errors of the mean hazard the data was built with over the same customer-months (each exit is
-- a draw at that hazard), and leaving after a term ended is more likely than in one; SV_PRICING reads the same months.
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_DAY, MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), e AS (
    SELECT * FROM SID_ANALYTICS.SEMANTIC.FCT_TERM_END WHERE IS_CUSTOMER_AT_TERM_END
), kb AS (
    -- the key's blocks that began (the customer still with us on the day) in the data, in the segments with minimum terms
    SELECT t.* FROM SID_RAW.SYNTH.W_CONTRACT_TERM t CROSS JOIN cal
    JOIN SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c ON c.CUSTOMER_ID = t.CUST_N + 1050000000000000 AND c.SEGMENT_CODE IN ('RES_BUNDLE', 'SOHO', 'SME', 'CORP', 'PUB')
    WHERE t.TERM_K >= 1 AND t.STATUS IN ('CONCLUIDO', 'CESSADO', 'EM_CURSO') AND t.TERM_START BETWEEN cal.FIRST_DAY AND cal.DATA_END
), r AS (
    SELECT COUNT(e.CUSTOMER_ID) AS N, COUNT(kb.CUST_N) AS KEY_N,
           COUNT_IF(e.CUSTOMER_ID IS NOT NULL AND kb.CUST_N IS NULL) AS SID_ONLY, COUNT_IF(kb.CUST_N IS NOT NULL AND e.CUSTOMER_ID IS NULL) AS KEY_ONLY,
           COUNT_IF(e.IS_RENEWED <> kb.IS_IN_TERM) AS RENEW_DIFF,
           COUNT_IF(e.TERM_END_DATE >= DATEADD(day, 90, cal.FIRST_DAY)
                    AND (e.HAS_RETENTION_OFFER <> kb.OFFER_MADE OR (e.HAS_RETENTION_OFFER AND e.IS_OFFER_ACCEPTED <> kb.RET_ACCEPTED))) AS OFFER_DIFF
    FROM e FULL OUTER JOIN kb ON kb.CUST_N = e.CUSTOMER_ID - 1050000000000000 AND kb.TERM_START = e.TERM_END_DATE
    CROSS JOIN cal
), g AS (
    SELECT e.SEGMENT_CODE, COUNT(*) AS N, AVG(IFF(e.IS_RENEWED, 1, 0)) AS SHARE, MAX(k.VALUE) AS RULE_SHARE
    FROM e
    JOIN SID_RAW.SYNTH.W_CHURN_RULE k ON k.RULE_CODE = 'RENEWAL_SHARE' AND k.LEVEL = e.SEGMENT_CODE
    LEFT JOIN SID_RAW.SYNTH.W_CHURN_RULE d ON d.RULE_CODE = 'RENEWAL_LOST_DAYS' AND d.LEVEL = e.SEGMENT_CODE
    WHERE NOT COALESCE(e.CHURN_REASON IN ('Mudança de operador', 'Aumento de preço', 'Qualidade de serviço')
                       AND e.CUSTOMER_UNTIL <= DATEADD(day, d.VALUE, e.TERM_END_DATE), FALSE)
    GROUP BY 1
), s AS (
    SELECT COUNT(*) AS SEGMENTS, COUNT_IF(ABS(SHARE - RULE_SHARE) > GREATEST(0.01, 3.5 * SQRT(RULE_SHARE * (1 - RULE_SHARE) / N))) AS OFF,
           MAX(ABS(SHARE - RULE_SHARE)) AS WORST, (SELECT AVG(IFF(IS_RENEWED, 1, 0)) FROM e) AS SHARE,
           LISTAGG(SEGMENT_CODE || ' ' || ROUND(100 * SHARE, 1) || '% (rule ' || ROUND(100 * RULE_SHARE) || '%)', ', ')
             WITHIN GROUP (ORDER BY SEGMENT_CODE) AS BY_SEGMENT
    FROM g
), h AS (
    SELECT s.TERM_STATE_ORDER, COUNT(*) AS N, COUNT_IF(s.IS_VOLUNTARY_LEAVER)::FLOAT / COUNT(*) AS RATE, AVG(w.HAZARD) AS HAZARD,
           (COUNT_IF(s.IS_VOLUNTARY_LEAVER)::FLOAT / COUNT(*) - AVG(w.HAZARD)) / NULLIF(SQRT(AVG(w.HAZARD) * (1 - AVG(w.HAZARD)) / COUNT(*)), 0) AS Z
    FROM SID_ANALYTICS.SEMANTIC.FCT_TERM_STATE_MONTH s
    JOIN SID_ANALYTICS.SEMANTIC.DIM_MONTH m ON m.MONTH_START = s.MONTH_START AND m.IS_COMPLETE
    JOIN SID_RAW.SYNTH.W_CHURN_MONTH w ON w.CUST_N = s.CUSTOMER_ID - 1050000000000000 AND w.MONTH_START = s.MONTH_START
    GROUP BY 1
), hs AS (
    SELECT COUNT(*) AS STATES, COUNT_IF(Z IS NULL OR ABS(Z) > 3) AS OFF, MAX(ABS(Z)) AS WORST_Z,
           MAX(IFF(TERM_STATE_ORDER = 1, RATE, NULL)) AS IN_TERM, MAX(IFF(TERM_STATE_ORDER = 3, RATE, NULL)) AS AFTER_TERM
    FROM h
), t AS (
    SELECT SUM(CUSTOMERS) AS CUSTOMERS FROM SID_ANALYTICS.SEMANTIC.FCT_MINIMUM_TERM_MONTH
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PRICING METRICS term_months.term_customers)
)
SELECT IFF(COALESCE(r.N > 0 AND r.SID_ONLY <= 0.001 * r.N AND r.KEY_ONLY <= 0.001 * r.KEY_N AND r.RENEW_DIFF = 0 AND r.OFFER_DIFF = 0
                    AND s.SEGMENTS = 5 AND s.OFF = 0 AND hs.STATES = 4 AND hs.OFF = 0 AND hs.AFTER_TERM > hs.IN_TERM
                    AND t.CUSTOMERS > 0 AND v.TERM_CUSTOMERS = t.CUSTOMERS, FALSE),
           'OK (minimum term): ' || r.N || ' renewals due, each renewal and retention offer the answer key''s; '
             || ROUND(100 * s.SHARE, 2) || '% renewed, every segment within ' || ROUND(100 * s.WORST, 2) || ' points of its own rule ('
             || s.BY_SEGMENT || '; large companies and public bodies over the term ends of customers who stay); leaving '
             || ROUND(100 * hs.IN_TERM, 3) || '% a month in term and ' || ROUND(100 * hs.AFTER_TERM, 3)
             || '% after, every state within ' || ROUND(hs.WORST_Z, 2) || ' standard errors of the hazard',
           'CHECK FAILED (minimum term): ' || COALESCE(r.N::VARCHAR, 'n/a') || ' renewals due (' || COALESCE(r.SID_ONLY::VARCHAR, 'n/a')
             || ' not in the key, ' || COALESCE(r.KEY_ONLY::VARCHAR, 'n/a') || ' of the key''s missing), ' || COALESCE(r.RENEW_DIFF::VARCHAR, 'n/a')
             || ' renewals and ' || COALESCE(r.OFFER_DIFF::VARCHAR, 'n/a') || ' offers unlike the key; ' || COALESCE(s.OFF::VARCHAR, 'n/a') || ' of '
             || COALESCE(s.SEGMENTS::VARCHAR, 'n/a') || ' segments off their rule (' || COALESCE(s.BY_SEGMENT, 'n/a') || '); '
             || COALESCE(hs.OFF::VARCHAR, 'n/a') || ' of '
             || COALESCE(hs.STATES::VARCHAR, 'n/a') || ' states off the hazard (worst ' || COALESCE(ROUND(hs.WORST_Z, 2)::VARCHAR, 'n/a')
             || ' standard errors); in term ' || COALESCE(ROUND(100 * hs.IN_TERM, 3)::VARCHAR, 'n/a') || '%, after '
             || COALESCE(ROUND(100 * hs.AFTER_TERM, 3)::VARCHAR, 'n/a') || '%; view ' || COALESCE(v.TERM_CUSTOMERS::VARCHAR, 'n/a')
             || ' customer-months against ' || COALESCE(t.CUSTOMERS::VARCHAR, 'n/a'))
FROM r CROSS JOIN s CROSS JOIN hs CROSS JOIN t
LEFT JOIN v ON TRUE;

-- The right plan (2xc_right_plan.sql): every customer-month's data packs on the bill are the packs the answer key bought
-- for the customer's lines that month, and every customer-month the key has packs is there; at least 99% of the packs
-- go to the line the key bought them on, and at least 99.9% of those SID rates on the line or the line's data shows
-- (the rest are the account's packs left over, given to the line furthest past its allowance); the share of upsell
-- contacts that said yes on each channel is within 3 standard errors of the response chance the data was drawn
-- with over the same contacts (each answer is a draw); the steps are the six of the next best action, each on three
-- channels; SV_PRICING reads the same revenue change.
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_MONTH, MAX(IFF(IS_COMPLETE, MONTH_START, NULL)) AS LAST_COMPLETE FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), w AS (
    SELECT 2020000000000000 + wl.LINE_SEQ AS ACCESS_ID, wu.CUST_N + 1050000000000000 AS CUSTOMER_ID, wu.MONTH_START, wu.EXTRA_PACKS
    FROM SID_RAW.SYNTH.W_USAGE_MONTH wu
    JOIN SID_RAW.SYNTH.W_LINE wl ON wl.LINE_N = wu.LINE_N
    CROSS JOIN cal
    WHERE wu.EXTRA_PACKS > 0 AND wu.MONTH_START BETWEEN cal.FIRST_MONTH AND cal.LAST_COMPLETE
), wc AS (
    SELECT CUSTOMER_ID, MONTH_START, SUM(EXTRA_PACKS) AS PACKS FROM w GROUP BY 1, 2
), c AS (
    SELECT COUNT(p.CUSTOMER_ID) AS N, COUNT_IF(p.CUSTOMER_ID IS NULL) AS KEY_ONLY, COUNT_IF(wc.CUSTOMER_ID IS NULL) AS SID_ONLY,
           COUNT_IF(p.PACKS <> wc.PACKS) AS DIFF, SUM(p.PACKS) AS PACKS
    FROM SID_ANALYTICS.SEMANTIC.FCT_PACK_CUSTOMER_MONTH p
    FULL OUTER JOIN wc ON wc.CUSTOMER_ID = p.CUSTOMER_ID AND wc.MONTH_START = p.MONTH_START
), l AS (
    SELECT SUM(s.PACKS) AS PACKS, SUM(LEAST(s.PACKS, COALESCE(w.EXTRA_PACKS, 0))) AS RIGHT_LINE,
           SUM(IFF(s.PACK_SOURCE <> 'Atribuído', s.PACKS, 0)) AS SHOWN, SUM(IFF(s.PACK_SOURCE <> 'Atribuído', LEAST(s.PACKS, COALESCE(w.EXTRA_PACKS, 0)), 0)) AS SHOWN_RIGHT
    FROM SID_ANALYTICS.SEMANTIC.FCT_PACK_LINE_MONTH s
    LEFT JOIN w ON w.ACCESS_ID = s.ACCESS_ID AND w.MONTH_START = s.MONTH_START
), t AS (
    -- each upsell contact against the chance its answer was drawn with
    SELECT k.CHANNEL, COUNT(*) AS N, COUNT_IF(k.IS_RESPONDED)::FLOAT / COUNT(*) AS RATE, AVG(p.P_RESPONSE) AS P,
           (COUNT_IF(k.IS_RESPONDED)::FLOAT / COUNT(*) - AVG(p.P_RESPONSE)) / NULLIF(SQRT(AVG(p.P_RESPONSE) * (1 - AVG(p.P_RESPONSE)) / COUNT(*)), 0) AS Z
    FROM SID_ANALYTICS.SEMANTIC.FCT_CAMPAIGN_CONTACT k
    JOIN SID_RAW.SYNTH.W_CAMPAIGN cp ON cp.NAME = k.CAMPAIGN
    JOIN SID_RAW.SYNTH.W_CAMPAIGN_PLAN p ON p.CAMPAIGN_N = cp.CAMPAIGN_N AND p.CUST_N = k.CUSTOMER_ID - 1050000000000000
    WHERE k.CAMPAIGN_TYPE = 'Upsell'
    GROUP BY 1
), tk AS (
    SELECT COUNT(*) AS CHANNELS, MAX(ABS(Z)) AS WORST_Z,
           -- the take-up RIGHT_PLAN_INFO states, to its five decimals
           MAX(ABS(t.RATE - i.VALUE)) AS INFO_GAP, COUNT(i.VALUE) AS INFO_RATES
    FROM t LEFT JOIN SID_ANALYTICS.SEMANTIC.RIGHT_PLAN_INFO i
      ON i.ASSUMPTION_CODE = DECODE(t.CHANNEL, 'E-mail', 'TAKE_UP_EMAIL', 'SMS', 'TAKE_UP_SMS', 'Telemarketing', 'TAKE_UP_TELEMARKETING')
), rp AS (
    SELECT COUNT(DISTINCT FROM_OFFERING_CODE) AS STEPS, COUNT(*) AS ROWS_, SUM(IFF(CHANNEL_ORDER = 3, CHANGE_IF_ALL_EUR, 0)) AS CHANGE_ALL,
           SUM(IFF(CHANNEL_ORDER = 3, LINES, 0)) AS LINES
    FROM SID_ANALYTICS.SEMANTIC.FCT_RIGHT_PLAN
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PRICING METRICS right_plan.rp_change_if_all_eur)
)
SELECT IFF(COALESCE(c.N > 0 AND c.DIFF = 0 AND c.KEY_ONLY = 0 AND c.SID_ONLY = 0
                    AND l.RIGHT_LINE >= 0.99 * l.PACKS AND l.SHOWN_RIGHT >= 0.999 * l.SHOWN AND l.PACKS = c.PACKS
                    AND tk.CHANNELS = 3 AND tk.WORST_Z <= 3 AND tk.INFO_GAP <= 0.000005 AND tk.INFO_RATES = 3
                    AND rp.STEPS = 6 AND rp.ROWS_ = 18 AND rp.LINES > 0 AND ABS(v.RP_CHANGE_IF_ALL_EUR - rp.CHANGE_ALL) < 0.01, FALSE),
           'OK (right plan): ' || c.N || ' customer-months of packs, each the answer key''s; ' || ROUND(100 * l.RIGHT_LINE / l.PACKS, 2)
             || '% of ' || l.PACKS || ' packs on the key''s line; take-up within ' || ROUND(tk.WORST_Z, 2)
             || ' standard errors of the response chance; ' || rp.LINES || ' repeat buyers, EUR ' || ROUND(rp.CHANGE_ALL)
             || ' a year if all moved',
           'CHECK FAILED (right plan): ' || COALESCE(c.DIFF::VARCHAR, 'n/a') || ' of ' || COALESCE(c.N::VARCHAR, 'n/a') || ' customer-months unlike the key ('
             || COALESCE(c.KEY_ONLY::VARCHAR, 'n/a') || ' missing, ' || COALESCE(c.SID_ONLY::VARCHAR, 'n/a') || ' not in it); '
             || COALESCE(ROUND(100 * l.RIGHT_LINE / NULLIF(l.PACKS, 0), 2)::VARCHAR, 'n/a') || '% of ' || COALESCE(l.PACKS::VARCHAR, 'n/a')
             || ' packs on the key''s line, ' || COALESCE(ROUND(100 * l.SHOWN_RIGHT / NULLIF(l.SHOWN, 0), 3)::VARCHAR, 'n/a') || '% of those shown; '
             || COALESCE(tk.CHANNELS::VARCHAR, 'n/a') || ' channels, worst ' || COALESCE(ROUND(tk.WORST_Z, 2)::VARCHAR, 'n/a')
             || ' standard errors, info off by ' || COALESCE(ROUND(tk.INFO_GAP, 6)::VARCHAR, 'n/a') || '; ' || COALESCE(rp.STEPS::VARCHAR, 'n/a')
             || ' steps in ' || COALESCE(rp.ROWS_::VARCHAR, 'n/a') || ' rows; view EUR ' || COALESCE(ROUND(v.RP_CHANGE_IF_ALL_EUR)::VARCHAR, 'n/a')
             || ' against ' || COALESCE(ROUND(rp.CHANGE_ALL)::VARCHAR, 'n/a'))
FROM c CROSS JOIN l CROSS JOIN tk CROSS JOIN rp
LEFT JOIN v ON TRUE;

-- The yearly price rise (2xd_price_rise.sql): every customer SID shows a price letter to is one the answer key wrote to
-- and every letter of the key is in SID, on the same days, with the rise of each customer's list prices to the cent;
-- each rise's extra leavers, read from churn in the two months the letter bites against the months either side, are
-- within 3.5 standard errors of the leavers the letter caused in the data (customers who left in those months and
-- would not have without it: W_CHURN_KEY), each draw being random; the reason customers gave overstates them; and
-- SV_PRICING reads the same leavers.
WITH l AS (
    SELECT p.RISE_YEAR, p.CUSTOMER_ID, p.LETTER_ID, p.SENT_DATE, p.EFFECTIVE_DATE, p.RISE_EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_PRICE_RISE_CUSTOMER p WHERE p.PRICE_GROUP = 'Com carta'
), lj AS (
    SELECT COUNT(l.CUSTOMER_ID) AS N, COUNT(w.CUST_N) AS KEY_N, COUNT_IF(l.CUSTOMER_ID IS NULL) AS KEY_ONLY, COUNT_IF(w.CUST_N IS NULL) AS SID_ONLY,
           COUNT_IF(ABS(l.RISE_EUR - w.RISE_NET_EUR) > 0.005 OR l.LETTER_ID - 7030000000000000 <> w.NOTIF_N
                    OR l.SENT_DATE <> w.SENT_DATE OR l.EFFECTIVE_DATE <> w.EFFECTIVE_DATE) AS DIFF
    FROM l FULL OUTER JOIN SID_RAW.SYNTH.W_PRICE_LETTER w ON w.CUST_N = l.CUSTOMER_ID - 1050000000000000 AND YEAR(w.EFFECTIVE_DATE) = l.RISE_YEAR
), caused AS (
    -- the key's letter-caused leavers: they left in the month the rise took effect or the next, and without the letter would not have
    SELECT YEAR(w.EFFECTIVE_DATE) AS RISE_YEAR, COUNT(*) AS N
    FROM SID_RAW.SYNTH.W_PRICE_LETTER w
    JOIN SID_RAW.SYNTH.W_CHURN_KEY k ON k.CUST_N = w.CUST_N
    WHERE k.CHURN_MONTH IN (w.EFFECTIVE_DATE, DATEADD(month, 1, w.EFFECTIVE_DATE))
      AND (k.CHURN_MONTH_IF_NO_LETTER IS NULL OR k.CHURN_MONTH_IF_NO_LETTER <> k.CHURN_MONTH)
    GROUP BY 1
), e AS (
    SELECT COUNT(*) AS RISES, COUNT_IF(ABS(r.EXTRA_LEAVERS - c.N) > 3.5 * r.EXTRA_LEAVERS_SE) AS OFF,
           MAX(ABS(r.EXTRA_LEAVERS - c.N) / NULLIF(r.EXTRA_LEAVERS_SE, 0)) AS WORST_Z, COUNT_IF(r.PRICE_REASON_LEAVERS <= r.EXTRA_LEAVERS) AS STATED_LOW,
           SUM(r.EXTRA_LEAVERS) AS EXTRA, SUM(c.N) AS KEY_CAUSED,
           LISTAGG(r.RISE_YEAR || ': ' || r.EXTRA_LEAVERS || ' against ' || c.N, ', ') WITHIN GROUP (ORDER BY r.RISE_YEAR) AS BY_YEAR
    FROM SID_ANALYTICS.SEMANTIC.FCT_PRICE_RISE r JOIN caused c ON c.RISE_YEAR = r.RISE_YEAR
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PRICING METRICS price_rises.pr_extra_leavers)
)
SELECT IFF(COALESCE(lj.N > 0 AND lj.KEY_ONLY = 0 AND lj.SID_ONLY = 0 AND lj.DIFF = 0
                    AND e.RISES = 2 AND e.OFF = 0 AND e.STATED_LOW = 0 AND v.PR_EXTRA_LEAVERS = e.EXTRA, FALSE),
           'OK (price rise): ' || lj.N || ' letters, each the answer key''s with its rise; leavers it drove away ' || e.BY_YEAR
             || ' the letters caused, within ' || ROUND(e.WORST_Z, 2) || ' standard errors',
           'CHECK FAILED (price rise): ' || COALESCE(lj.N::VARCHAR, 'n/a') || ' letters (' || COALESCE(lj.KEY_ONLY::VARCHAR, 'n/a') || ' of the key''s missing, '
             || COALESCE(lj.SID_ONLY::VARCHAR, 'n/a') || ' not in it, ' || COALESCE(lj.DIFF::VARCHAR, 'n/a') || ' unlike it); '
             || COALESCE(e.RISES::VARCHAR, 'n/a') || ' rises, ' || COALESCE(e.OFF::VARCHAR, 'n/a') || ' off the caused leavers ('
             || COALESCE(e.BY_YEAR, 'n/a') || ', worst ' || COALESCE(ROUND(e.WORST_Z, 2)::VARCHAR, 'n/a') || ' standard errors), '
             || COALESCE(e.STATED_LOW::VARCHAR, 'n/a') || ' with the stated reason no higher; view ' || COALESCE(v.PR_EXTRA_LEAVERS::VARCHAR, 'n/a')
             || ' against ' || COALESCE(e.EXTRA::VARCHAR, 'n/a'))
FROM lj CROSS JOIN e
LEFT JOIN v ON TRUE;

-- The retention offer's return (2xe_retention_return.sql): every term end of the trial is a block the answer key drew,
-- with its arm (offered or held out) and its answer to the offer, but for held-out customers who left before the term
-- ended (the key keeps no block that never began without an offer) and at most 0.1% more; the share held out and the share accepting are within
-- 3.5 standard errors of the 10% and 40% the draws were made at; the leaving the offer prevents, read as the held-out
-- arm's churn within the year less the offered arm's, is within 3.5 standard errors of what the offers prevented in
-- the data over the same term ends (customers of the offered arm who left within the year without an offer and did
-- not with one, less the reverse: W_CHURN_KEY); keeping customers costs discounts in the first year, so the offered
-- arm pays more in loyalty discounts; and SV_PRICING reads the same first-year return.
WITH tr AS (
    SELECT t.*, w.CUST_N, w.RET_HOLDOUT, w.RET_OFFERED, w.OFFER_MADE, w.RET_ACCEPTED
    FROM SID_ANALYTICS.SEMANTIC.FCT_RETENTION_TRIAL t
    LEFT JOIN SID_RAW.SYNTH.W_CONTRACT_TERM w ON w.CUST_N = t.CUSTOMER_ID - 1050000000000000 AND w.TERM_START = t.TERM_END_DATE AND w.TERM_K >= 1
), a AS (
    SELECT COUNT(*) AS N, COUNT(CUST_N) AS FOUND, COUNT_IF(CUST_N IS NULL AND ARM_ORDER = 2 AND CUSTOMER_UNTIL <= TERM_END_DATE) AS NEVER_BEGAN,
           COUNT_IF(CUST_N IS NOT NULL AND ((ARM_ORDER = 1) <> OFFER_MADE OR (ARM_ORDER = 1 AND IS_OFFER_ACCEPTED <> RET_ACCEPTED))) AS DIFF,
           COUNT_IF(ARM_ORDER = 2) AS HELD, COUNT_IF(ARM_ORDER = 2 AND RET_OFFERED) AS HELD_BUT_DRAWN_OFFERED,
           COUNT_IF(ARM_ORDER = 1) AS OFFERED, COUNT_IF(ARM_ORDER = 1 AND IS_OFFER_ACCEPTED) AS ACCEPTED
    FROM tr
), r AS (
    SELECT MAX(IFF(RULE_CODE = 'RETENTION_OFFER_HOLDOUT', VALUE, NULL)) AS HOLDOUT, MAX(IFF(RULE_CODE = 'RETENTION_OFFER_ACCEPT', VALUE, NULL)) AS ACCEPT
    FROM SID_RAW.SYNTH.W_CHURN_RULE
), k AS (
    -- the leaving the offers prevented, from each offered term end's churn with and without its offer
    SELECT AVG(IFF(p.ARM_ORDER = 1, IFF(c.CHURN_MONTH_IF_NOT_OFFERED IS NOT NULL AND c.CHURN_MONTH_IF_NOT_OFFERED < DATEADD(month, 12, p.TERM_END_MONTH)
                                        AND c.CHURN_MONTH_IF_NOT_OFFERED >= p.TERM_END_MONTH, 1, 0)
                                    - IFF(c.CHURN_MONTH IS NOT NULL AND c.CHURN_MONTH < DATEADD(month, 12, p.TERM_END_MONTH)
                                          AND c.CHURN_MONTH >= p.TERM_END_MONTH, 1, 0), NULL)) AS PREVENTED
    FROM SID_ANALYTICS.SEMANTIC.FCT_RETENTION_TRIAL p
    JOIN SID_RAW.SYNTH.W_CHURN_KEY c ON c.CUST_N = p.CUSTOMER_ID - 1050000000000000
), s AS (
    SELECT * FROM SID_ANALYTICS.SEMANTIC.FCT_RETENTION_RETURN WHERE SEGMENT_CODE = 'TOTAL'
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PRICING METRICS retention_return.rr_year_one_return_eur WHERE retention_return.rr_segment_code = 'TOTAL')
)
SELECT IFF(COALESCE(a.N > 0 AND a.N - a.FOUND - a.NEVER_BEGAN <= 0.001 * a.N AND a.DIFF = 0
                    AND ABS(a.HELD / NULLIF(a.N, 0) - r.HOLDOUT) <= 3.5 * SQRT(r.HOLDOUT * (1 - r.HOLDOUT) / NULLIF(a.N, 0))
                    AND ABS(a.ACCEPTED / NULLIF(a.OFFERED, 0) - r.ACCEPT) <= 3.5 * SQRT(r.ACCEPT * (1 - r.ACCEPT) / NULLIF(a.OFFERED, 0))
                    AND ABS(s.CHURN_PREVENTED - k.PREVENTED) <= 3.5 * s.CHURN_PREVENTED_SE
                    AND s.OFFERED_DISCOUNT_12M_EUR > s.HELD_OUT_DISCOUNT_12M_EUR
                    AND ABS(v.RR_YEAR_ONE_RETURN_EUR - s.YEAR_ONE_RETURN_EUR) < 0.01, FALSE),
           'OK (retention return): ' || a.N || ' term ends, each arm and answer the answer key''s draw (' || a.NEVER_BEGAN
             || ' held out left before the term ended); ' || ROUND(100 * a.HELD / a.N, 2)
             || '% held out, ' || ROUND(100 * a.ACCEPTED / a.OFFERED, 2) || '% accepted; leaving prevented ' || ROUND(100 * s.CHURN_PREVENTED, 2)
             || ' points against ' || ROUND(100 * k.PREVENTED, 2) || ' in the data; first year EUR ' || ROUND(s.NET_12M_GAP_EUR, 2)
             || ' per term end, the gap turning positive ' || COALESCE(s.BREAK_EVEN_MONTH::VARCHAR, 'n/a') || ' months after the term end',
           'CHECK FAILED (retention return): ' || COALESCE(a.N::VARCHAR, 'n/a') || ' term ends, ' || COALESCE((a.N - a.FOUND - a.NEVER_BEGAN)::VARCHAR, 'n/a')
             || ' not in the key unexplained, ' || COALESCE(a.DIFF::VARCHAR, 'n/a') || ' unlike it; held out '
             || COALESCE(ROUND(100 * a.HELD / NULLIF(a.N, 0), 2)::VARCHAR, 'n/a') || '%, accepted '
             || COALESCE(ROUND(100 * a.ACCEPTED / NULLIF(a.OFFERED, 0), 2)::VARCHAR, 'n/a') || '%; leaving prevented '
             || COALESCE(ROUND(100 * s.CHURN_PREVENTED, 2)::VARCHAR, 'n/a') || ' points (SE ' || COALESCE(ROUND(100 * s.CHURN_PREVENTED_SE, 2)::VARCHAR, 'n/a')
             || ') against ' || COALESCE(ROUND(100 * k.PREVENTED, 2)::VARCHAR, 'n/a') || '; discounts ' || COALESCE(s.OFFERED_DISCOUNT_12M_EUR::VARCHAR, 'n/a')
             || ' against ' || COALESCE(s.HELD_OUT_DISCOUNT_12M_EUR::VARCHAR, 'n/a') || '; view EUR ' || COALESCE(ROUND(v.RR_YEAR_ONE_RETURN_EUR)::VARCHAR, 'n/a')
             || ' against ' || COALESCE(ROUND(s.YEAR_ONE_RETURN_EUR)::VARCHAR, 'n/a'))
FROM a CROSS JOIN r CROSS JOIN k
LEFT JOIN s ON TRUE
LEFT JOIN v ON TRUE;

-- Launch stock (2ud_launch_stock.sql): every launch model's handsets by month are the answer key's demand at the central
-- warehouse, exactly, and its units in the first 30 days the key's handsets installed then; at every month-end count the
-- shops stocking each launch model and those out of stock are the key's, one for one; the plan adds up (the central
-- warehouse's courier share and the shops' share make the whole, the regional warehouses carry the shops' share), each
-- location holds a Poisson quantile of its expected units, and the shop share is measured (not the key's 34%); SV_NETWORK_PLAN
-- reads the same first-month units. Shop demand and the units to hold are not graded: the key's launch stock-outs are drawn
-- at random whatever a shop holds.
WITH cal AS (
    SELECT MIN(MONTH_START) AS FIRST_DAY, MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), km AS (
    SELECT d.ITEM_N + 8740000000000000 AS STOCK_ITEM_ID, d.MONTH_START, d.DEMAND
    FROM SID_RAW.SYNTH.W_STOCK_DEMAND d
    WHERE d.LOC_N = 1 AND d.ITEM_N + 8740000000000000 IN (SELECT STOCK_ITEM_ID FROM SID_ANALYTICS.SEMANTIC.FCT_LAUNCH)
), m AS (
    -- the months with sales, both ways
    SELECT COUNT(*) AS N, COUNT(km.STOCK_ITEM_ID) AS IN_KEY, COUNT(f.STOCK_ITEM_ID) AS IN_SID, COUNT_IF(f.UNITS = km.DEMAND) AS SAME, SUM(f.UNITS) AS UNITS
    FROM (SELECT * FROM SID_ANALYTICS.SEMANTIC.FCT_LAUNCH_MONTH WHERE UNITS > 0) f
    FULL JOIN km ON km.STOCK_ITEM_ID = f.STOCK_ITEM_ID AND km.MONTH_START = f.MONTH_START
), kd AS (
    SELECT si.ITEM_N + 8740000000000000 AS STOCK_ITEM_ID, d.INSTALL_DATE
    FROM SID_RAW.SYNTH.W_DEVICE d
    JOIN SID_RAW.SYNTH.W_STOCK_ITEM si ON si.DEVICE_TYPE = d.DEVICE_TYPE AND COALESCE(si.BRAND, '') = COALESCE(d.BRAND, '') AND si.MODEL = d.MODEL
    WHERE d.DEVICE_TYPE = 'HANDSET' AND d.INSTALL_DATE >= (SELECT FIRST_DAY FROM cal)
), u AS (
    SELECT COUNT(*) AS N, COUNT_IF(l.UNITS_FIRST_30_DAYS = k.U30) AS SAME_30, COUNT_IF(l.UNITS_DAYS_31_60 IS NULL OR l.UNITS_DAYS_31_60 = k.U60) AS SAME_60,
           COUNT_IF(l.IS_GRADEABLE) AS GRADED, SUM(l.UNITS_FIRST_30_DAYS) AS U30
    FROM SID_ANALYTICS.SEMANTIC.FCT_LAUNCH l
    JOIN (SELECT l.STOCK_ITEM_ID, COUNT_IF(kd.INSTALL_DATE BETWEEN l.LAUNCH_DATE AND DATEADD(day, 29, l.LAUNCH_DATE)) AS U30,
                 COUNT_IF(kd.INSTALL_DATE BETWEEN DATEADD(day, 30, l.LAUNCH_DATE) AND DATEADD(day, 59, l.LAUNCH_DATE)) AS U60
          FROM SID_ANALYTICS.SEMANTIC.FCT_LAUNCH l LEFT JOIN kd ON kd.STOCK_ITEM_ID = l.STOCK_ITEM_ID GROUP BY 1) k ON k.STOCK_ITEM_ID = l.STOCK_ITEM_ID
    WHERE l.IS_GRADEABLE
), ks AS (
    SELECT s.ITEM_N + 8740000000000000 AS STOCK_ITEM_ID, s.MONTH_START, COUNT(*) AS SHOPS, COUNT_IF(s.QUANTITY = 0) AS SHOPS_OUT
    FROM SID_RAW.SYNTH.W_STOCK_LEVEL s CROSS JOIN cal
    WHERE s.KIND = 'LOJA' AND s.INVENTORY_DATE <= cal.DATA_END AND s.ITEM_N + 8740000000000000 IN (SELECT STOCK_ITEM_ID FROM SID_ANALYTICS.SEMANTIC.FCT_LAUNCH)
    GROUP BY 1, 2
), s AS (
    SELECT COUNT(*) AS N, COUNT(ks.STOCK_ITEM_ID) AS IN_KEY, COUNT_IF(f.SHOPS_STOCKED = ks.SHOPS AND f.SHOPS_OUT = ks.SHOPS_OUT) AS SAME, SUM(ks.SHOPS_OUT) AS SHOPS_OUT
    FROM SID_ANALYTICS.SEMANTIC.FCT_LAUNCH_MONTH f
    LEFT JOIN ks ON ks.STOCK_ITEM_ID = f.STOCK_ITEM_ID AND ks.MONTH_START = f.MONTH_START
    WHERE f.SHOPS_STOCKED > 0
), f AS (
    -- the count nearest day 30: the key's shops out on that day
    SELECT COUNT(*) AS N, COUNT_IF(l.SHOPS_OUT = ks.SHOPS_OUT AND l.SHOPS_STOCKED = ks.SHOPS) AS SAME,
           MAX(IFF(l.MODEL = 'Apple iPhone 17', l.SHOPS_OUT || ' of ' || l.SHOPS_STOCKED, NULL)) AS IPHONE_17
    FROM SID_ANALYTICS.SEMANTIC.FCT_LAUNCH l
    JOIN ks ON ks.STOCK_ITEM_ID = l.STOCK_ITEM_ID AND ks.MONTH_START = DATE_TRUNC(month, l.FIRST_COUNT_DATE)
    WHERE l.SHOPS_STOCKED > 0
), i AS (
    SELECT MAX(IFF(ASSUMPTION_CODE = 'SHOP_SHARE', VALUE, NULL)) AS SHARE, MAX(IFF(ASSUMPTION_CODE = 'SERVICE_LEVEL', VALUE, NULL)) AS SL
    FROM SID_ANALYTICS.SEMANTIC.LAUNCH_STOCK_INFO
), p AS (
    SELECT COUNT(*) AS N, COUNT(DISTINCT TIER) AS TIERS, COUNT(DISTINCT LOCATION_ID) AS LOCS,
           COUNT_IF(ABS(EXPECTED_UNITS_30D - LOCATION_SHARE * BASIS_UNITS_30D) > 0.01) AS PRODUCT_OFF,
           COUNT_IF(UNITS_TO_HOLD < FLOOR(EXPECTED_UNITS_30D - 0.7) OR UNITS_TO_HOLD > CEIL(EXPECTED_UNITS_30D + 3.5 * SQRT(EXPECTED_UNITS_30D) + 3)) AS QUANTILE_OFF,
           SUM(IFF(TIER = 'iPhone' AND LOCATION_TYPE = 'Loja', UNITS_TO_HOLD, 0)) AS IPHONE_SHOPS,
           SUM(IFF(TIER = 'iPhone' AND LOCATION_TYPE = 'Armazém central', UNITS_TO_HOLD, 0)) AS IPHONE_CENTRAL
    FROM SID_ANALYTICS.SEMANTIC.FCT_LAUNCH_PLAN
), pt AS (
    -- by tier: the central warehouse and the shops make the whole, the regional warehouses carry the shops' share
    SELECT COUNT(*) AS N,
           COUNT_IF(ABS(CENTRAL + SHOPS - 1) > 0.0001 OR ABS(REGIONAL - SHOPS) > 0.0001 OR ABS(SHOPS - i.SHARE) > 0.0001) AS OFF
    FROM (SELECT TIER, SUM(IFF(LOCATION_TYPE = 'Armazém central', LOCATION_SHARE, 0)) AS CENTRAL, SUM(IFF(LOCATION_TYPE = 'Armazém regional', LOCATION_SHARE, 0)) AS REGIONAL,
                 SUM(IFF(LOCATION_TYPE = 'Loja', LOCATION_SHARE, 0)) AS SHOPS
          FROM SID_ANALYTICS.SEMANTIC.FCT_LAUNCH_PLAN GROUP BY 1) t
    CROSS JOIN i
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK_PLAN METRICS launches.launch_units_30d)
)
SELECT IFF(COALESCE(m.N > 0 AND m.IN_KEY = m.N AND m.IN_SID = m.N AND m.SAME = m.N
                    AND u.N > 0 AND u.SAME_30 = u.N AND u.SAME_60 = u.N
                    AND s.N > 0 AND s.IN_KEY = s.N AND s.SAME = s.N AND f.N > 0 AND f.SAME = f.N
                    AND i.SHARE > 0.1 AND i.SHARE < 0.3 AND i.SL BETWEEN 0.5 AND 0.999
                    AND p.N = p.TIERS * (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.DIM_STOCK_LOCATION) AND p.LOCS > 0 AND p.PRODUCT_OFF = 0 AND p.QUANTILE_OFF = 0
                    AND pt.N = p.TIERS AND pt.OFF = 0
                    AND v.LAUNCH_UNITS_30D = u.U30, FALSE),
           'OK (launch stock): ' || m.N || ' launch-model months of handsets as the answer key''s central-warehouse demand (' || m.UNITS || ' handsets), '
             || u.N || ' launches'' first 30 days as in the key; ' || s.N || ' month-end shop counts with the key''s shops out (' || s.SHOPS_OUT || '; iPhone 17 '
             || f.IPHONE_17 || ' about day 30); at a shop share of ' || ROUND(100 * i.SHARE, 2) || '%, the next iPhone needs ' || p.IPHONE_SHOPS
             || ' units in the shops and ' || p.IPHONE_CENTRAL || ' in the central warehouse',
           'CHECK FAILED (launch stock): months ' || COALESCE(m.SAME::VARCHAR, 'n/a') || ' equal of ' || COALESCE(m.N::VARCHAR, 'n/a') || ' (key ' || COALESCE(m.IN_KEY::VARCHAR, 'n/a')
             || ', SID ' || COALESCE(m.IN_SID::VARCHAR, 'n/a') || '); first 30 days ' || COALESCE(u.SAME_30::VARCHAR, 'n/a') || ' of ' || COALESCE(u.N::VARCHAR, 'n/a')
             || ', days 31-60 ' || COALESCE(u.SAME_60::VARCHAR, 'n/a') || '; shop counts ' || COALESCE(s.SAME::VARCHAR, 'n/a') || ' of ' || COALESCE(s.N::VARCHAR, 'n/a')
             || ', at day 30 ' || COALESCE(f.SAME::VARCHAR, 'n/a') || ' of ' || COALESCE(f.N::VARCHAR, 'n/a') || '; shop share ' || COALESCE(i.SHARE::VARCHAR, 'n/a')
             || '; plan rows ' || COALESCE(p.N::VARCHAR, 'n/a') || ', product off ' || COALESCE(p.PRODUCT_OFF::VARCHAR, 'n/a') || ', quantile off ' || COALESCE(p.QUANTILE_OFF::VARCHAR, 'n/a')
             || ', tiers not adding up ' || COALESCE(pt.OFF::VARCHAR, 'n/a') || '; view ' || COALESCE(v.LAUNCH_UNITS_30D::VARCHAR, 'n/a'))
FROM m CROSS JOIN u CROSS JOIN s CROSS JOIN f CROSS JOIN i CROSS JOIN p CROSS JOIN pt
LEFT JOIN v ON TRUE;

-- One capex plan (2ye_capex_plan.sql): each plan's items are their source's. The hardenings are the resilience plan's
-- ranked ones that a budget up to the curve's largest reaches, in its order, with the same cost, customer-hours and
-- credits, and at every budget of the resilience curve those within it are that budget's row; the capacity items are the
-- upgrades the latest review ordered that were not live at the end of the data, and no other, with their revenue at risk
-- and never a euro value; CAPEX_PLAN_INFO counts the review's upgrades, those live and those to do as the review does;
-- the carrier rule the items follow gives the carrier that went live at every upgrade of the review already live, and
-- each item's couplings (2600 MHz, a link to widen) are its own; the spectrum items save the fees the answer key holds
-- for their rights (the unused ones are the rights the key has not deployed), and the two steps of 2600 MHz save and
-- congest what its scenarios do; the backhaul items are the links already ordered, to widen or likely, and no other,
-- with their fees; the energy items are the sites above their peers, in their order, with their excess; only a hardening
-- keeps a customer-hour or avoids a credit, so a site's backup counts once, and only a capacity upgrade carries revenue
-- at risk; the inputs without a source have no value; on the curve no budget's capex exceeds it, each value case funds
-- exactly the hardenings within the budget that pay back at its value within the payback term, the credits case is the
-- credits' own rate, and each break-even is what is left over the upgrades still to do, or over the links to widen;
-- SV_NETWORK_PLAN reads the same items. Exact on counts, EUR 1 on amounts (EUR 0.01 on the break-evens).
WITH i AS (
    SELECT * FROM SID_ANALYTICS.SEMANTIC.FCT_CAPEX_PLAN_ITEM
), info AS (
    SELECT MAX(IFF(ASSUMPTION_CODE = 'BUDGET_MAX', VALUE, NULL)) AS TOP, MAX(IFF(ASSUMPTION_CODE = 'PAYBACK_YEARS', VALUE, NULL)) AS YEARS,
           COUNT_IF(ASSUMPTION_CODE IN ('CH_VALUE', 'CAPACITY_UPGRADE_EUR', 'BACKHAUL_HARDWARE_EUR', 'ENERGY_FIX_EUR', 'CONGESTED_SECTOR_DAY_EUR', 'DISCOUNT_RATE')
                    AND VALUE IS NULL) AS UNSOURCED_EMPTY,
           COUNT_IF(ASSUMPTION_CODE LIKE 'CH_VALUE_%' AND VALUE IS NOT NULL) AS CASES,
           MAX(IFF(ASSUMPTION_CODE = 'CAPACITY_UPGRADES_ORDERED', VALUE, NULL)) AS ORDERED, MAX(IFF(ASSUMPTION_CODE = 'CAPACITY_UPGRADES_LIVE', VALUE, NULL)) AS LIVE,
           MAX(IFF(ASSUMPTION_CODE = 'CAPACITY_UPGRADES', VALUE, NULL)) AS TO_DO
    FROM SID_ANALYTICS.SEMANTIC.CAPEX_PLAN_INFO
), r AS (
    -- the hardenings against the resilience plan's ranked ones within the largest budget
    SELECT COUNT(*) AS N, COUNT(i.ITEM_ID) AS FOUND, (SELECT COUNT(*) FROM i WHERE SOURCE_PLAN = 'Resiliência') AS ROWS_,
           COUNT_IF(i.PLAN_RANK <> a.VALUE_RANK OR ABS(i.CAPEX_EUR - a.HARDENING_COST_EUR) > 1 OR ABS(i.CUMULATIVE_CAPEX_EUR - a.CUMULATIVE_COST_EUR) > 1
                    OR ABS(i.CUSTOMER_HOURS_KEPT_YEAR - a.KEPT_CUSTOMER_HOURS_YEAR) > 0.01 OR ABS(i.CREDITS_AVOIDED_EUR_YEAR - a.KEPT_CREDITS_EUR_YEAR) > 1) AS OFF_,
           SUM(i.CREDITS_AVOIDED_EUR_YEAR) / NULLIF(SUM(i.CUSTOMER_HOURS_KEPT_YEAR), 0) AS CREDIT_RATE
    FROM SID_ANALYTICS.SEMANTIC.FCT_RESILIENCE_ASSET a
    CROSS JOIN info
    LEFT JOIN i ON i.SOURCE_PLAN = 'Resiliência' AND i.ASSET_ID = a.ASSET_ID AND i.ITEM = a.ASSET_CODE
    WHERE a.VALUE_RANK IS NOT NULL AND a.CUMULATIVE_COST_EUR <= info.TOP
), rc AS (
    -- every budget of the resilience curve: the hardenings within it are its row
    SELECT COUNT(*) AS N,
           COUNT_IF(COALESCE(x.N, 0) <> c.ASSETS OR ABS(COALESCE(x.COST, 0) - c.COST_EUR) > 1 OR ABS(COALESCE(x.CH, 0) - c.KEPT_CUSTOMER_HOURS_YEAR) > 1
                    OR ABS(COALESCE(x.CR, 0) - c.KEPT_CREDITS_EUR_YEAR) > 1) AS OFF_
    FROM SID_ANALYTICS.SEMANTIC.FCT_RESILIENCE_CURVE c
    LEFT JOIN (SELECT b.BUDGET_EUR, COUNT(*) AS N, SUM(i.CAPEX_EUR) AS COST, SUM(i.CUSTOMER_HOURS_KEPT_YEAR) AS CH, SUM(i.CREDITS_AVOIDED_EUR_YEAR) AS CR
               FROM SID_ANALYTICS.SEMANTIC.FCT_RESILIENCE_CURVE b JOIN i ON i.SOURCE_PLAN = 'Resiliência' AND i.CUMULATIVE_CAPEX_EUR <= b.BUDGET_EUR
               GROUP BY 1) x ON x.BUDGET_EUR = c.BUDGET_EUR
), p AS (
    -- the latest review: its upgrades, those live by the end of the data (spent) and those still to do
    SELECT MAX(s.PLANNED_UPGRADES) AS PLANNED, COUNT_IF(s.IS_IN_PLAN) AS IN_PLAN, COUNT_IF(s.IS_IN_PLAN AND s.GO_LIVE_DATE <= cal.DATA_END) AS LIVE,
           COUNT_IF(s.IS_IN_PLAN AND (s.GO_LIVE_DATE IS NULL OR s.GO_LIVE_DATE > cal.DATA_END)) AS TO_DO,
           SUM(IFF(s.IS_IN_PLAN AND (s.GO_LIVE_DATE IS NULL OR s.GO_LIVE_DATE > cal.DATA_END), s.REVENUE_AT_RISK_EUR, 0)) AS RAR,
           MAX(s.QUARTER_START) AS QUARTER_START, ANY_VALUE(cal.DATA_END) AS DATA_END
    FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_PRIORITY s
    CROSS JOIN (SELECT MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH) cal
    WHERE s.IS_LATEST_QUARTER
), before AS (
    -- the bands each site had on air before the review's upgrades, which go live in the quarter after it
    SELECT c.SITE_ID, BOOLOR_AGG(c.BAND = 'B1') AS HAS_B1, BOOLOR_AGG(c.BAND = 'B7') AS HAS_B7
    FROM SID_ANALYTICS.SEMANTIC.DIM_CELL c CROSS JOIN p
    WHERE c.ON_AIR_DATE < DATEADD(quarter, 1, p.QUARTER_START)
    GROUP BY 1
), went AS (
    -- the carrier each upgrade of the review put on air
    SELECT c.SITE_ID, MAX(c.BAND) AS BAND
    FROM SID_ANALYTICS.SEMANTIC.DIM_CELL c CROSS JOIN p
    WHERE c.IS_CAPACITY_UPGRADE AND c.BAND IN ('B1', 'B7') AND c.ON_AIR_DATE >= DATEADD(quarter, 1, p.QUARTER_START)
    GROUP BY 1
), rule_ AS (
    -- the rule the items' carriers follow, tried on the review's upgrades already live: 2100 MHz at a site without it, else 2600 MHz
    SELECT COUNT(*) AS N, COUNT_IF(w.BAND IS DISTINCT FROM IFF(COALESCE(b.HAS_B1, FALSE), 'B7', 'B1')) AS OFF_
    FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_PRIORITY s
    CROSS JOIN p
    LEFT JOIN before b ON b.SITE_ID = s.SITE_ID
    LEFT JOIN went w ON w.SITE_ID = s.SITE_ID
    WHERE s.IS_LATEST_QUARTER AND s.IS_IN_PLAN AND s.GO_LIVE_DATE <= p.DATA_END
), cp AS (
    SELECT COUNT(*) AS N, COALESCE(SUM(i.REVENUE_AT_RISK_EUR), 0) AS RAR, COUNT(i.VALUE_EUR_YEAR) + COUNT(i.CAPEX_EUR) AS VALUED,
           COUNT_IF(s.SITE_ID IS NULL) AS NOT_TO_DO, COUNT_IF(i.CARRIER LIKE '2600%') AS ON_2600, COUNT_IF(i.DEPENDS_ON LIKE '%BH-%') AS NEED_LINK,
           COUNT_IF(i.CARRIER IS DISTINCT FROM IFF(COALESCE(b.HAS_B1, FALSE), IFF(COALESCE(b.HAS_B7, FALSE), NULL, '2600 MHz (B7)'), '2100 MHz (B1)')) AS CARRIER_OFF,
           COUNT_IF(COALESCE(i.CARRIER LIKE '2600%', FALSE) <> COALESCE(i.DEPENDS_ON LIKE '%sem ESP-2600-40%', FALSE)) AS B7_COUPLING_OFF,
           COUNT_IF((k.SITE_ID IS NOT NULL) <> COALESCE(i.DEPENDS_ON LIKE '%BH-' || i.ITEM || '%', FALSE)) AS LINK_COUPLING_OFF
    FROM i
    CROSS JOIN p
    LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_SITE_PRIORITY s ON s.SITE_ID = i.SITE_ID AND s.IS_LATEST_QUARTER AND s.IS_IN_PLAN
          AND (s.GO_LIVE_DATE IS NULL OR s.GO_LIVE_DATE > p.DATA_END)
    LEFT JOIN before b ON b.SITE_ID = i.SITE_ID
    LEFT JOIN (SELECT DISTINCT SITE_ID FROM i WHERE SOURCE_PLAN = 'Backhaul') k ON k.SITE_ID = i.SITE_ID
    WHERE i.SOURCE_PLAN = 'Capacidade rádio'
), w AS (
    SELECT RIGHT_N + 3510000000000000 AS LICENCE_ITEM_ID, ANNUAL_FEE_EUR, DEPLOYED, VALID_TO FROM SID_RAW.SYNTH.W_SPECTRUM_RIGHT
), sc AS (
    SELECT MAX(IFF(SCENARIO_CODE = 'RENOVAR_20', SAVING_EUR, NULL)) AS SAVE_HALF, MAX(IFF(SCENARIO_CODE = 'DEVOLVER', SAVING_EUR, NULL)) AS SAVE_ALL,
           MAX(IFF(SCENARIO_CODE = 'RENOVAR_20', EXTRA_DAYS_OVER_80, NULL)) AS DAYS_HALF, MAX(IFF(SCENARIO_CODE = 'DEVOLVER', EXTRA_DAYS_OVER_80, NULL)) AS DAYS_ALL
    FROM SID_ANALYTICS.SEMANTIC.FCT_SPECTRUM_SCENARIO
), hb AS (
    -- the scenarios' extra congested sector-days, and the same as a share of each sector's days over a year
    SELECT SUM(DAYS_OVER_80_HALF - DAYS_OVER_80_NOW) AS DAYS_HALF, SUM(DAYS_OVER_80_NONE - DAYS_OVER_80_NOW) AS DAYS_ALL,
           SUM((DAYS_OVER_80_HALF - DAYS_OVER_80_NOW)::FLOAT / SECTOR_DAYS) * 365.25 AS YEAR_HALF,
           SUM((DAYS_OVER_80_NONE - DAYS_OVER_80_NOW)::FLOAT / SECTOR_DAYS) * 365.25 AS YEAR_ALL
    FROM SID_ANALYTICS.SEMANTIC.FCT_SPECTRUM_HANDBACK
), sp AS (
    SELECT COUNT(*) AS N, COUNT_IF(i.ITEM_ID NOT LIKE 'ESP-2600-%') AS UNUSED,
           (SELECT COUNT(*) FROM w WHERE NOT w.DEPLOYED AND w.VALID_TO = '2027-03-09') AS KEY_UNUSED,
           COUNT_IF(i.ITEM_ID NOT LIKE 'ESP-2600-%' AND (ABS(i.VALUE_EUR_YEAR - w.ANNUAL_FEE_EUR) > 1 OR w.DEPLOYED OR i.CONGESTED_SECTOR_DAYS_ADDED <> 0)) AS UNUSED_OFF,
           SUM(IFF(i.ITEM_ID NOT LIKE 'ESP-2600-%', i.VALUE_EUR_YEAR, 0)) AS UNUSED_SAVED,
           SUM(IFF(i.ITEM_ID LIKE 'ESP-2600-%', i.VALUE_EUR_YEAR, 0)) AS B7_SAVED, MAX(IFF(i.ITEM_ID LIKE 'ESP-2600-%', w.ANNUAL_FEE_EUR, NULL)) AS B7_KEY_FEE,
           MAX(IFF(i.ITEM_ID = 'ESP-2600-20', i.VALUE_EUR_YEAR, NULL)) AS HALF_SAVED, MAX(IFF(i.ITEM_ID = 'ESP-2600-20', i.CONGESTED_SECTOR_DAYS_ADDED, NULL)) AS HALF_DAYS,
           SUM(IFF(i.ITEM_ID LIKE 'ESP-2600-%', i.CONGESTED_SECTOR_DAYS_ADDED, 0)) AS ALL_DAYS, MAX(IFF(i.ITEM_ID = 'ESP-2600-40', i.DEPENDS_ON, NULL)) AS DEPENDS,
           COUNT_IF(i.CAPEX_EUR <> 0) AS WITH_CAPEX
    FROM i JOIN w ON w.LICENCE_ITEM_ID = i.LICENCE_ITEM_ID
    WHERE i.SOURCE_PLAN = 'Espectro'
), bs AS (
    -- the links the backhaul plan will widen: already ordered, to widen (10 hot days) or likely
    SELECT COUNT(*) AS N, SUM(FEE_INCREASE_EUR) AS FEES FROM SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_NOWCAST WHERE STATUS IN ('Já encomendado', 'Ampliar', 'Provável')
), bh AS (
    SELECT COUNT(*) AS N, COUNT_IF(n.LINK_ID IS NULL OR n.STATUS NOT IN ('Já encomendado', 'Ampliar', 'Provável')) AS OUTSIDE,
           COUNT_IF(ABS(i.OPEX_CHANGE_EUR_YEAR - n.FEE_INCREASE_EUR) > 1) AS FEE_OFF, COALESCE(SUM(i.OPEX_CHANGE_EUR_YEAR), 0) AS FEES
    FROM i LEFT JOIN SID_ANALYTICS.SEMANTIC.FCT_BACKHAUL_NOWCAST n ON n.LINK_ID = i.LINK_ID
    WHERE i.SOURCE_PLAN = 'Backhaul'
), en AS (
    SELECT COUNT(*) AS N, COUNT(i.ITEM_ID) AS FOUND, (SELECT COUNT(*) FROM i WHERE SOURCE_PLAN = 'Energia') AS ROWS_,
           COUNT_IF(i.PLAN_RANK <> e.ENERGY_RANK OR ABS(i.VALUE_EUR_YEAR - e.EXCESS_EUR) > 0.01) AS OFF_, SUM(e.EXCESS_EUR) AS EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_SITE_ENERGY e
    LEFT JOIN i ON i.SOURCE_PLAN = 'Energia' AND i.SITE_ID = e.SITE_ID
    WHERE e.EXCESS_KWH > 0
), once AS (
    -- a site's backup counts once, and revenue at risk is only ever a capacity upgrade's weight
    SELECT COUNT_IF(SOURCE_PLAN <> 'Resiliência' AND (CUSTOMER_HOURS_KEPT_YEAR <> 0 OR CREDITS_AVOIDED_EUR_YEAR <> 0)) AS KEPT_OUTSIDE,
           (SELECT COUNT(*) FROM (SELECT SITE_ID FROM i WHERE CUSTOMER_HOURS_KEPT_YEAR > 0 AND SITE_ID IS NOT NULL GROUP BY 1 HAVING COUNT(*) > 1)) AS TWICE,
           COUNT_IF(SOURCE_PLAN <> 'Capacidade rádio' AND REVENUE_AT_RISK_EUR IS NOT NULL) AS RAR_OUTSIDE,
           COUNT(*) AS ITEMS, COUNT(DISTINCT ITEM_ID) AS KEYS_
    FROM i
), cv AS (
    -- each budget and value case: the hardenings within the budget whose customer-hours at that value pay their cost within the term
    SELECT COUNT(*) AS N, COUNT_IF(c.CAPEX_EUR > c.BUDGET_EUR) AS OVER_BUDGET,
           COUNT_IF(c.HARDENINGS <> COALESCE(x.N, 0) OR ABS(c.CAPEX_EUR - COALESCE(x.COST, 0)) > 1 OR ABS(c.CUSTOMER_HOURS_KEPT_YEAR - COALESCE(x.CH, 0)) > 1
                    OR c.BUDGET_LEFT_EUR <> c.BUDGET_EUR - c.CAPEX_EUR) AS OFF_,
           COUNT_IF(ABS(c.CAPACITY_BREAK_EVEN_EUR - c.BUDGET_LEFT_EUR / NULLIF(cp.N, 0)) > 0.01 OR ABS(c.BACKHAUL_BREAK_EVEN_EUR - c.BUDGET_LEFT_EUR / NULLIF(bs.N, 0)) > 0.01
                    OR cp.N = 0 OR bs.N = 0) AS BE_OFF,
           MAX(IFF(NOT c.IS_HYPOTHETICAL, c.CUSTOMER_HOUR_EUR, NULL)) AS V_CREDITS,
           MAX(IFF(c.BUDGET_EUR = 10000000 AND NOT c.IS_HYPOTHETICAL, c.HARDENINGS, NULL)) AS H_CREDITS,
           MAX(IFF(c.BUDGET_EUR = 10000000 AND NOT c.IS_HYPOTHETICAL, c.CAPACITY_BREAK_EVEN_EUR, NULL)) AS BE_CREDITS,
           MAX(IFF(c.BUDGET_EUR = 10000000 AND c.VALUE_CASE_ORDER = 3, c.HARDENINGS, NULL)) AS H_3,
           MAX(IFF(c.BUDGET_EUR = 10000000 AND c.VALUE_CASE_ORDER = 3, c.CAPEX_EUR, NULL)) AS CAPEX_3,
           MAX(IFF(c.BUDGET_EUR = 10000000 AND c.VALUE_CASE_ORDER = 3, c.CAPACITY_BREAK_EVEN_EUR, NULL)) AS BE_3,
           MAX(IFF(c.BUDGET_EUR = 10000000 AND c.VALUE_CASE_ORDER = 3, c.CUSTOMER_HOUR_EUR, NULL)) AS V_3
    FROM SID_ANALYTICS.SEMANTIC.FCT_CAPEX_PLAN_CURVE c
    CROSS JOIN cp
    CROSS JOIN bs
    LEFT JOIN (SELECT b.BUDGET_EUR, b.VALUE_CASE, COUNT(*) AS N, SUM(i.CAPEX_EUR) AS COST, SUM(i.CUSTOMER_HOURS_KEPT_YEAR) AS CH
               FROM SID_ANALYTICS.SEMANTIC.FCT_CAPEX_PLAN_CURVE b CROSS JOIN info
               JOIN i ON i.SOURCE_PLAN = 'Resiliência' AND i.CUMULATIVE_CAPEX_EUR <= b.BUDGET_EUR
                     AND i.CAPEX_EUR <= i.CUSTOMER_HOURS_KEPT_YEAR * b.CUSTOMER_HOUR_EUR * info.YEARS
               GROUP BY 1, 2) x ON x.BUDGET_EUR = c.BUDGET_EUR AND x.VALUE_CASE = c.VALUE_CASE
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_NETWORK_PLAN METRICS capex_plan_items.capex_item_count)
)
SELECT IFF(COALESCE(r.N > 0 AND r.FOUND = r.N AND r.ROWS_ = r.N AND r.OFF_ = 0 AND rc.N > 0 AND rc.OFF_ = 0
                    AND cp.N > 0 AND cp.N = p.TO_DO AND p.IN_PLAN = p.PLANNED AND p.LIVE + p.TO_DO = p.PLANNED AND cp.NOT_TO_DO = 0
                    AND ABS(cp.RAR - p.RAR) <= 1 AND cp.VALUED = 0 AND info.ORDERED = p.PLANNED AND info.LIVE = p.LIVE AND info.TO_DO = cp.N
                    AND cp.CARRIER_OFF = 0 AND rule_.N = p.LIVE AND rule_.OFF_ = 0 AND cp.B7_COUPLING_OFF = 0 AND cp.LINK_COUPLING_OFF = 0
                    AND sp.N = sp.UNUSED + 2 AND sp.UNUSED > 0 AND sp.UNUSED = sp.KEY_UNUSED AND sp.UNUSED_OFF = 0 AND sp.WITH_CAPEX = 0
                    AND ABS(sp.B7_SAVED - sp.B7_KEY_FEE) <= 1 AND ABS(sp.B7_SAVED - sc.SAVE_ALL) <= 1 AND ABS(sp.HALF_SAVED - sc.SAVE_HALF) <= 1
                    AND hb.DAYS_HALF = sc.DAYS_HALF AND hb.DAYS_ALL = sc.DAYS_ALL AND ABS(sp.HALF_DAYS - hb.YEAR_HALF) <= 0.05 AND ABS(sp.ALL_DAYS - hb.YEAR_ALL) <= 0.1
                    AND sp.DEPENDS = 'ESP-2600-20'
                    AND bh.N > 0 AND bh.N = bs.N AND bh.OUTSIDE = 0 AND bh.FEE_OFF = 0 AND ABS(bh.FEES - bs.FEES) <= 1
                    AND en.N > 0 AND en.FOUND = en.N AND en.ROWS_ = en.N AND en.OFF_ = 0
                    AND once.KEPT_OUTSIDE = 0 AND once.TWICE = 0 AND once.RAR_OUTSIDE = 0 AND once.ITEMS = once.KEYS_ AND info.UNSOURCED_EMPTY = 6
                    AND cv.N > 0 AND cv.N = rc.N * info.CASES AND cv.OVER_BUDGET = 0 AND cv.OFF_ = 0 AND cv.BE_OFF = 0 AND ABS(cv.V_CREDITS - r.CREDIT_RATE) < 0.000001
                    AND v.CAPEX_ITEM_COUNT = once.ITEMS, FALSE),
           'OK (capex plan): ' || once.ITEMS || ' items as their plans hold them: ' || sp.N || ' spectrum decisions saving the answer key''s fees (EUR '
             || ROUND(sp.UNUSED_SAVED) || ' a year for rights no cell uses), ' || r.N || ' hardenings matching the resilience curve at all ' || rc.N || ' budgets, '
             || cp.N || ' capacity upgrades still to do of the review''s ' || p.PLANNED || ' (' || p.LIVE || ' already live, every one on the carrier the rule gives; '
             || cp.ON_2600 || ' to do on 2600 MHz, ' || cp.NEED_LINK || ' needing their link widened), ' || bh.N || ' links to widen (EUR ' || ROUND(bh.FEES) || ' a year more in fees) and '
             || en.N || ' sites with EUR ' || ROUND(en.EUR) || ' a year of excess energy; with EUR 10M at the credits'' EUR ' || ROUND(cv.V_CREDITS, 3)
             || ' a customer-hour ' || cv.H_CREDITS || ' hardenings pay back and the upgrades to do fit up to EUR ' || ROUND(cv.BE_CREDITS) || ' each; at EUR '
             || ROUND(cv.V_3) || ', ' || cv.H_3 || ' for EUR ' || ROUND(cv.CAPEX_3) || ', up to EUR ' || ROUND(cv.BE_3),
           'CHECK FAILED (capex plan): hardenings ' || COALESCE(r.FOUND::VARCHAR, 'n/a') || ' of ' || COALESCE(r.N::VARCHAR, 'n/a') || ' (' || COALESCE(r.ROWS_::VARCHAR, 'n/a')
             || ' rows, ' || COALESCE(r.OFF_::VARCHAR, 'n/a') || ' off), curve budgets off ' || COALESCE(rc.OFF_::VARCHAR, 'n/a') || '; capacity ' || COALESCE(cp.N::VARCHAR, 'n/a')
             || ' vs ' || COALESCE(p.TO_DO::VARCHAR, 'n/a') || ' to do (' || COALESCE(p.LIVE::VARCHAR, 'n/a') || ' live of ' || COALESCE(p.PLANNED::VARCHAR, 'n/a')
             || '; info ' || COALESCE(ROUND(info.ORDERED)::VARCHAR, 'n/a') || '/' || COALESCE(ROUND(info.LIVE)::VARCHAR, 'n/a') || '/' || COALESCE(ROUND(info.TO_DO)::VARCHAR, 'n/a') || '), '
             || COALESCE(cp.NOT_TO_DO::VARCHAR, 'n/a') || ' not to do, carrier rule off on ' || COALESCE(rule_.OFF_::VARCHAR, 'n/a') || ' of ' || COALESCE(rule_.N::VARCHAR, 'n/a')
             || ' live, revenue at risk '
             || COALESCE(ROUND(cp.RAR)::VARCHAR, 'n/a') || ' vs ' || COALESCE(ROUND(p.RAR)::VARCHAR, 'n/a') || ', valued ' || COALESCE(cp.VALUED::VARCHAR, 'n/a')
             || ', carriers off ' || COALESCE(cp.CARRIER_OFF::VARCHAR, 'n/a') || ', couplings off ' || COALESCE(cp.B7_COUPLING_OFF::VARCHAR, 'n/a') || '/'
             || COALESCE(cp.LINK_COUPLING_OFF::VARCHAR, 'n/a') || '; spectrum ' || COALESCE(sp.N::VARCHAR, 'n/a') || ' items, unused ' || COALESCE(sp.UNUSED::VARCHAR, 'n/a')
             || ' vs ' || COALESCE(sp.KEY_UNUSED::VARCHAR, 'n/a') || ' (' || COALESCE(sp.UNUSED_OFF::VARCHAR, 'n/a') || ' off), 2600 MHz saved '
             || COALESCE(ROUND(sp.B7_SAVED)::VARCHAR, 'n/a') || ' vs ' || COALESCE(ROUND(sp.B7_KEY_FEE)::VARCHAR, 'n/a') || ', sector-days ' || COALESCE(sp.ALL_DAYS::VARCHAR, 'n/a')
             || ' vs ' || COALESCE(ROUND(hb.YEAR_ALL, 1)::VARCHAR, 'n/a') || '; links ' || COALESCE(bh.N::VARCHAR, 'n/a') || ' vs ' || COALESCE(bs.N::VARCHAR, 'n/a')
             || ' (' || COALESCE(bh.OUTSIDE::VARCHAR, 'n/a') || ' outside, ' || COALESCE(bh.FEE_OFF::VARCHAR, 'n/a') || ' fees off), fees ' || COALESCE(ROUND(bh.FEES)::VARCHAR, 'n/a') || ' vs ' || COALESCE(ROUND(bs.FEES)::VARCHAR, 'n/a')
             || '; energy ' || COALESCE(en.FOUND::VARCHAR, 'n/a') || ' of ' || COALESCE(en.N::VARCHAR, 'n/a') || ' (' || COALESCE(en.OFF_::VARCHAR, 'n/a') || ' off); kept outside resilience '
             || COALESCE(once.KEPT_OUTSIDE::VARCHAR, 'n/a') || ', sites twice ' || COALESCE(once.TWICE::VARCHAR, 'n/a') || ', revenue at risk outside capacity '
             || COALESCE(once.RAR_OUTSIDE::VARCHAR, 'n/a') || '; unsourced empty ' || COALESCE(info.UNSOURCED_EMPTY::VARCHAR, 'n/a') || ' of 6; curve ' || COALESCE(cv.N::VARCHAR, 'n/a')
             || ' rows, over budget ' || COALESCE(cv.OVER_BUDGET::VARCHAR, 'n/a') || ', off ' || COALESCE(cv.OFF_::VARCHAR, 'n/a') || ', break-evens off '
             || COALESCE(cv.BE_OFF::VARCHAR, 'n/a') || ', credits value '
             || COALESCE(cv.V_CREDITS::VARCHAR, 'n/a') || ' vs ' || COALESCE(ROUND(r.CREDIT_RATE, 6)::VARCHAR, 'n/a') || '; view ' || COALESCE(v.CAPEX_ITEM_COUNT::VARCHAR, 'n/a'))
FROM r CROSS JOIN rc CROSS JOIN p CROSS JOIN rule_ CROSS JOIN cp CROSS JOIN sc CROSS JOIN hb CROSS JOIN sp CROSS JOIN bs CROSS JOIN bh CROSS JOIN en CROSS JOIN once CROSS JOIN info CROSS JOIN cv
LEFT JOIN v ON TRUE;

-- Dealer channel value (2vb_dealers.sql): every dealer's commissions and clawbacks are the answer key's, to the cent; the
-- new customers counted by channel, brand and quarter, and by dealer, are those whose first sign-up the data holds; the
-- first-year churn of each channel and brand is within 3.5 standard errors of the churn the key's monthly hazards give
-- the same customers (a random draw: the hazards have no channel term, and terminations for non-payment, which they
-- leave out, are set aside), and so is every dealer's but at most one, none beyond 4.5: of 86 dealers' draws one past
-- 3.5 is chance (V5's dealer 1066, 89 of 453 against 60.9, its leavers exactly the world's draws); a dealer is flagged
-- only beyond 3.5 standard errors and kept
-- otherwise; the gross margin and the other channels' own cost per sale carry no value; SV_PARTNER_PLAN reads the same
-- commissions.
WITH cal AS (
    SELECT MAX(SNAPSHOT_DATE) AS DATA_END FROM SID_ANALYTICS.SEMANTIC.DIM_MONTH
), kc AS (
    SELECT c.ORG_N + 1200000000000000 AS PARTNER_ID, COUNT_IF(c.EARNED_DATE <= cal.DATA_END) AS SALES, SUM(IFF(c.EARNED_DATE <= cal.DATA_END, c.AMOUNT, 0)) AS EUR,
           COUNT_IF(c.CLAWBACK_AMOUNT > 0 AND c.CLAWBACK_DATE <= cal.DATA_END) AS CB, SUM(IFF(c.CLAWBACK_AMOUNT > 0 AND c.CLAWBACK_DATE <= cal.DATA_END, c.CLAWBACK_AMOUNT, 0)) AS CB_EUR
    FROM SID_RAW.SYNTH.W_COMMISSION c CROSS JOIN cal
    GROUP BY 1
), dc AS (
    SELECT COUNT(*) AS N, COUNT(d.PARTNER_ID) AS FOUND, COUNT(kc.PARTNER_ID) AS IN_KEY,
           COUNT_IF(d.SALES = kc.SALES AND d.COMMISSION_EUR = kc.EUR AND d.CLAWBACKS = kc.CB AND d.CLAWBACK_EUR = kc.CB_EUR) AS SAME,
           SUM(kc.EUR) AS EUR, SUM(kc.CB_EUR) AS CB_EUR
    FROM SID_ANALYTICS.SEMANTIC.FCT_DEALER_VALUE d FULL JOIN kc ON kc.PARTNER_ID = d.PARTNER_ID
), q AS (
    SELECT MIN(SIGNUP_QUARTER) AS F, DATEADD(day, -1, DATEADD(quarter, 1, MAX(SIGNUP_QUARTER))) AS T
    FROM SID_ANALYTICS.SEMANTIC.FCT_CHANNEL_VALUE WHERE IS_COMPLETE
), fo AS (
    SELECT o.CUSTOMER_ID, o.ORDER_ID, o.SALES_CHANNEL
    FROM SID_ANALYTICS.SEMANTIC.FCT_ORDER o WHERE o.ORDER_TYPE = 'Adesão'
    QUALIFY ROW_NUMBER() OVER (PARTITION BY o.CUSTOMER_ID ORDER BY o.ORDERED_TS, o.ORDER_ID) = 1
), co AS (
    SELECT c.CUSTOMER_ID, fo.ORDER_ID, fo.SALES_CHANNEL, c.BRAND, c.CUSTOMER_SINCE AS D0,
           IFF(c.CUSTOMER_UNTIL < DATEADD(day, 365, c.CUSTOMER_SINCE), 1, 0) AS L,
           IFF(c.CUSTOMER_UNTIL < DATEADD(day, 365, c.CUSTOMER_SINCE) AND c.CHURN_REASON = 'Cessação por incumprimento', 1, 0) AS NP
    FROM SID_ANALYTICS.SEMANTIC.DIM_CUSTOMER c
    JOIN fo ON fo.CUSTOMER_ID = c.CUSTOMER_ID
    CROSS JOIN q
    WHERE NOT c.IS_BUSINESS AND c.CUSTOMER_SINCE BETWEEN q.F AND q.T
), e AS (
    -- the key's chance of leaving of one's own accord within 365 days: its monthly hazards from the month after the
    -- sign-up, the month the 365th day falls in only for its days before it
    SELECT co.CUSTOMER_ID,
           1 - EXP(SUM(LN(1 - LEAST(m.HAZARD, 0.999999)
                     * IFF(m.MONTH_START < DATE_TRUNC(month, DATEADD(day, 365, co.D0)), 1, (DAY(DATEADD(day, 365, co.D0)) - 1) / DAY(LAST_DAY(m.MONTH_START)))))) AS P
    FROM co JOIN SID_RAW.SYNTH.W_CHURN_MONTH m ON m.CUST_N = co.CUSTOMER_ID - 1050000000000000
     AND m.MONTH_START BETWEEN DATEADD(month, 1, DATE_TRUNC(month, co.D0)) AND DATE_TRUNC(month, DATEADD(day, 365, co.D0))
    GROUP BY 1
), x AS (
    SELECT co.*, COALESCE(e.P, 0) AS P FROM co LEFT JOIN e ON e.CUSTOMER_ID = co.CUSTOMER_ID
), ch AS (
    SELECT COUNT(*) AS N, COUNT_IF(t.N = k.N AND t.L = k.L AND t.NP = k.NP) AS SAME, MAX(ABS(k.L - k.NP - k.EXP_) / SQRT(k.V)) AS WORST_Z,
           MAX(IFF(t.SALES_CHANNEL = 'Loja SnowTelco' AND t.BRAND = 'SnowTelco', t.VALUE_, NULL)) AS SHOP_VALUE,
           MAX(IFF(t.SALES_CHANNEL = 'Agentes e revendedores' AND t.BRAND = 'SnowTelco', t.VALUE_, NULL)) AS AGENT_VALUE
    FROM (SELECT SALES_CHANNEL, BRAND, SUM(SIGNUPS) AS N, SUM(LEFT_365D) AS L, SUM(LEFT_365D_NONPAYMENT) AS NP,
                 (SUM(REVENUE_12M_EUR) - SUM(COMMISSION_EUR) + SUM(CLAWBACK_EUR)) / SUM(SIGNUPS) AS VALUE_
          FROM SID_ANALYTICS.SEMANTIC.FCT_CHANNEL_VALUE WHERE IS_COMPLETE GROUP BY 1, 2) t
    FULL JOIN (SELECT SALES_CHANNEL, BRAND, COUNT(*) AS N, SUM(L) AS L, SUM(NP) AS NP, SUM(P) AS EXP_, SUM(P * (1 - P)) AS V FROM x GROUP BY 1, 2) k
      ON k.SALES_CHANNEL = t.SALES_CHANNEL AND k.BRAND = t.BRAND
), dl AS (
    SELECT COUNT(*) AS N, COUNT_IF(d.COHORT_SALES = COALESCE(k.N, 0) AND d.LEFT_365D = COALESCE(k.L, 0)) AS SAME,
           MAX(ABS(k.L - k.NP - k.EXP_) / SQRT(NULLIF(k.V, 0))) AS WORST_Z,
           COUNT_IF(ABS(k.L - k.NP - k.EXP_) / SQRT(NULLIF(k.V, 0)) > 3.5) AS BEYOND,
           COUNT_IF(d.IS_OUTLIER <> COALESCE(ABS(d.Z_SCORE) > 3.5, FALSE) OR (d.DEALER_ACTION = 'Manter') = d.IS_OUTLIER) AS FLAG_OFF,
           COUNT_IF(d.IS_OUTLIER) AS OUTLIERS, MAX(ABS(d.Z_SCORE)) AS WORST_Z_TYPE
    FROM SID_ANALYTICS.SEMANTIC.FCT_DEALER_VALUE d
    LEFT JOIN (SELECT k.PARTNER_ID, COUNT(*) AS N, SUM(x.L) AS L, SUM(x.NP) AS NP, SUM(x.P) AS EXP_, SUM(x.P * (1 - x.P)) AS V
               FROM SID_ANALYTICS.SEMANTIC.FCT_COMMISSION k JOIN x ON x.ORDER_ID = k.ORDER_ID
               WHERE NOT k.IS_CLAWBACK GROUP BY 1) k ON k.PARTNER_ID = d.PARTNER_ID
), i AS (
    SELECT COUNT_IF(ASSUMPTION_CODE IN ('GROSS_MARGIN', 'OWN_COST_PER_SALE') AND VALUE IS NULL) AS UNSOURCED_EMPTY,
           MAX(IFF(ASSUMPTION_CODE = 'OUTLIER_SE', VALUE, NULL)) AS LIM
    FROM SID_ANALYTICS.SEMANTIC.DEALER_VALUE_INFO
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNER_PLAN METRICS dealers.dealer_commission_eur)
)
SELECT IFF(COALESCE(dc.N > 0 AND dc.FOUND = dc.N AND dc.IN_KEY = dc.N AND dc.SAME = dc.N
                    AND ch.N > 0 AND ch.SAME = ch.N AND ch.WORST_Z <= 3.5
                    AND dl.N = dc.N AND dl.SAME = dl.N AND dl.BEYOND <= 1 AND dl.WORST_Z <= 4.5 AND dl.FLAG_OFF = 0
                    AND i.UNSOURCED_EMPTY = 2 AND i.LIM = 3.5
                    AND ABS(v.DEALER_COMMISSION_EUR - dc.EUR) < 0.01, FALSE),
           'OK (dealer channel value): ' || dc.N || ' dealers'' commissions and clawbacks as in the answer key to the cent (EUR ' || ROUND(dc.EUR) || ', EUR '
             || ROUND(dc.CB_EUR) || ' clawed back); ' || ch.N || ' channel-brand cohorts within ' || ROUND(ch.WORST_Z, 1) || ' and '
             || IFF(dl.BEYOND = 0, 'every dealer', 'every dealer but one') || ' within 3.5 (worst ' || ROUND(dl.WORST_Z, 1)
             || ') standard errors of the key''s first-year churn; ' || dl.OUTLIERS || ' dealers beyond 3.5 standard errors of their type (worst '
             || ROUND(dl.WORST_Z_TYPE, 1) || '); a SnowTelco sale is worth EUR ' || ROUND(ch.SHOP_VALUE) || ' in the first year in shops, EUR ' || ROUND(ch.AGENT_VALUE)
             || ' through agents, before the margin and the shops'' own costs',
           'CHECK FAILED (dealer channel value): dealers ' || COALESCE(dc.SAME::VARCHAR, 'n/a') || ' equal of ' || COALESCE(dc.N::VARCHAR, 'n/a') || ' (found '
             || COALESCE(dc.FOUND::VARCHAR, 'n/a') || ', in key ' || COALESCE(dc.IN_KEY::VARCHAR, 'n/a') || '); cohorts ' || COALESCE(ch.SAME::VARCHAR, 'n/a') || ' of '
             || COALESCE(ch.N::VARCHAR, 'n/a') || ', worst z ' || COALESCE(ROUND(ch.WORST_Z, 2)::VARCHAR, 'n/a') || '; dealers'' cohorts ' || COALESCE(dl.SAME::VARCHAR, 'n/a')
             || ' of ' || COALESCE(dl.N::VARCHAR, 'n/a') || ', worst z ' || COALESCE(ROUND(dl.WORST_Z, 2)::VARCHAR, 'n/a') || ' (' || COALESCE(dl.BEYOND::VARCHAR, 'n/a')
             || ' beyond 3.5), flags off ' || COALESCE(dl.FLAG_OFF::VARCHAR, 'n/a')
             || '; unsourced inputs empty ' || COALESCE(i.UNSOURCED_EMPTY::VARCHAR, 'n/a') || ' of 2; view ' || COALESCE(v.DEALER_COMMISSION_EUR::VARCHAR, 'n/a'))
FROM dc CROSS JOIN ch CROSS JOIN dl CROSS JOIN i
LEFT JOIN v ON TRUE;

-- Care make-or-buy (2vc_make_or_buy.sql): every month the outsourcer has invoiced, its queues' hours bought cost what SID's
-- invoice and the answer key's invoice lines say, to the cent, and their hours are the key's; SnowTelco's own queues cost
-- its staff's loaded pay as the key's pay slips give it (the subsidies spread over the year, the key's social-security
-- rate), to the cent, over the hours the key's shifts give; each queue's contacts are FCT_CARE_CONTACT's; each year adds up
-- to its months, and its break-even is bought less made pay, also an hour; the in-house overheads carry no value, so no
-- made cost or saving is stated; SV_PARTNER_PLAN reads the same bought cost.
WITH i AS (
    SELECT SERVICE_MONTH AS MONTH_START, NET_EUR FROM SID_ANALYTICS.SEMANTIC.FCT_OUTSOURCER_INVOICE
), kb AS (
    SELECT MONTH_START, SUM(AMOUNT_NET) AS EUR, SUM(HOURS) AS H FROM SID_RAW.SYNTH.W_CARE_BPO_INVOICE GROUP BY 1
), kp AS (
    SELECT w.MONTH_START, SUM((w.BASE_PAY * 14 / 12 + w.NIGHT_PAY) * (1 + p.EMPLOYER_SS) + w.MEAL_PAY) AS EUR
    FROM SID_RAW.SYNTH.W_CARE_PAY w CROSS JOIN SID_RAW.SYNTH.W_CARE_PARAM p GROUP BY 1
), kh AS (
    SELECT DATE_TRUNC(month, s.D)::DATE AS MONTH_START,
           SUM(DATEDIFF(minute, s.SHIFT_FROM, s.SHIFT_TO) - COALESCE(DATEDIFF(minute, s.BREAK_FROM, s.BREAK_TO), 0)) / 60 AS H
    FROM SID_RAW.SYNTH.W_CARE_SHIFT s JOIN SID_RAW.SYNTH.W_CARE_AGENT a ON a.AGENT_N = s.AGENT_N
    WHERE a.EMPLOYER = 'SNOWTELCO' AND s.STATUS IN ('TURNO', 'FORMACAO')
    GROUP BY 1
), m AS (
    SELECT MONTH_START, SUM(IFF(IS_OUTSOURCED, BOUGHT_EUR, 0)) AS BOUGHT, SUM(IFF(IS_OUTSOURCED, AGENT_HOURS + SUPERVISOR_HOURS, 0)) AS OUT_H,
           SUM(IFF(IS_OUTSOURCED, 0, MADE_PAY_EUR)) AS OWN_PAY, SUM(IFF(IS_OUTSOURCED, 0, AGENT_HOURS + SUPERVISOR_HOURS)) AS OWN_H, COUNT(*) AS QUEUES
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_SOURCING_MONTH GROUP BY 1
), mm AS (
    -- the months SID's invoices cover, each against the key
    SELECT COUNT(*) AS N, COUNT(m.MONTH_START) AS FOUND,
           COUNT_IF(ABS(m.BOUGHT - i.NET_EUR) < 0.005 AND ABS(m.BOUGHT - kb.EUR) < 0.005) AS BOUGHT_SAME, COUNT_IF(ABS(m.OUT_H - kb.H) < 0.25) AS HOURS_SAME,
           COUNT_IF(ABS(m.OWN_PAY - kp.EUR) < 0.005) AS PAY_SAME, COUNT_IF(ABS(m.OWN_H - kh.H) < 0.05) AS OWN_HOURS_SAME,
           MIN(m.QUEUES) AS MIN_QUEUES, SUM(i.NET_EUR) AS INVOICED
    FROM i
    LEFT JOIN m ON m.MONTH_START = i.MONTH_START
    LEFT JOIN kb ON kb.MONTH_START = i.MONTH_START
    LEFT JOIN kp ON kp.MONTH_START = i.MONTH_START
    LEFT JOIN kh ON kh.MONTH_START = i.MONTH_START
), c AS (
    SELECT COUNT(*) AS N, COUNT_IF(f.CONTACTS = COALESCE(x.N, 0)) AS SAME
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_SOURCING_MONTH f
    LEFT JOIN (SELECT CONTACT_MONTH, QUEUE_ID, COUNT(*) AS N FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_CONTACT
               WHERE IS_HANDLED_BY_AGENT AND IS_CONTACT_CENTRE_CHANNEL GROUP BY 1, 2) x ON x.CONTACT_MONTH = f.MONTH_START AND x.QUEUE_ID = f.QUEUE_ID
), y AS (
    SELECT COUNT(*) AS N,
           COUNT_IF(ABS(s.BREAK_EVEN_OVERHEAD_EUR - (s.BOUGHT_EUR - s.MADE_PAY_EUR)) > 0.01
                    OR ABS(s.BREAK_EVEN_OVERHEAD_EUR_HOUR - s.BREAK_EVEN_OVERHEAD_EUR / NULLIF(s.AGENT_HOURS + s.SUPERVISOR_HOURS, 0)) > 0.0001) AS BREAK_EVEN_OFF,
           COUNT_IF(s.MADE_EUR IS NOT NULL OR s.SAVING_EUR IS NOT NULL OR s.MADE_EUR_PER_CONTACT IS NOT NULL) AS VALUED
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_SOURCING s
), ym AS (
    -- each year against its months: the bought cost, and SnowTelco's own pay on its own queues
    SELECT COUNT(*) AS N, COUNT_IF(ABS(a.BOUGHT - b.BOUGHT) < 0.05 AND ABS(a.OWN_PAY - b.OWN_PAY) < 0.05) AS SAME
    FROM (SELECT YEAR, SUM(BOUGHT_EUR) AS BOUGHT, SUM(IFF(IS_OUTSOURCED, 0, MADE_PAY_EUR)) AS OWN_PAY FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_SOURCING GROUP BY 1) a
    FULL JOIN (SELECT YEAR(MONTH_START) AS YEAR, SUM(BOUGHT_EUR) AS BOUGHT, SUM(IFF(IS_OUTSOURCED, 0, MADE_PAY_EUR)) AS OWN_PAY
               FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_SOURCING_MONTH GROUP BY 1) b ON b.YEAR = a.YEAR
), h AS (
    -- the latest whole year, on the outsourcer's care queues (Televendas sells and handles no care contacts)
    SELECT MAX(YEAR) AS YEAR, SUM(BOUGHT_EUR) AS BOUGHT, SUM(MADE_PAY_EUR) AS MADE, SUM(CONTACTS) AS N, SUM(AGENT_HOURS + SUPERVISOR_HOURS) AS HOURS
    FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_SOURCING
    WHERE IS_OUTSOURCED AND CONTACTS > 0 AND YEAR = (SELECT MAX(YEAR) FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_SOURCING WHERE IS_COMPLETE_YEAR)
), info AS (
    SELECT COUNT_IF(ASSUMPTION_CODE = 'OVERHEAD_EUR_HOUR' AND VALUE IS NULL) AS UNSOURCED_EMPTY,
           MAX(IFF(ASSUMPTION_CODE = 'SOCIAL_SECURITY', VALUE, NULL)) = (SELECT MAX(EMPLOYER_SS) FROM SID_RAW.SYNTH.W_CARE_PARAM) AS SS_SAME
    FROM SID_ANALYTICS.SEMANTIC.CARE_SOURCING_INFO
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_PARTNER_PLAN METRICS care_sourcing.care_bought_eur)
)
SELECT IFF(COALESCE(mm.N > 0 AND mm.FOUND = mm.N AND mm.BOUGHT_SAME = mm.N AND mm.HOURS_SAME = mm.N AND mm.PAY_SAME = mm.N AND mm.OWN_HOURS_SAME = mm.N
                    AND mm.MIN_QUEUES = (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.DIM_CARE_QUEUE)
                    AND c.N > 0 AND c.SAME = c.N AND y.N > 0 AND y.BREAK_EVEN_OFF = 0 AND y.VALUED = 0 AND ym.N > 0 AND ym.SAME = ym.N
                    AND h.N > 0 AND info.UNSOURCED_EMPTY = 1 AND info.SS_SAME
                    AND ABS(v.CARE_BOUGHT_EUR - (SELECT SUM(BOUGHT_EUR) FROM SID_ANALYTICS.SEMANTIC.FCT_CARE_SOURCING)) < 0.01, FALSE),
           'OK (care make-or-buy): ' || mm.N || ' invoiced months bought as the answer key''s invoices to the cent (EUR ' || ROUND(mm.INVOICED)
             || '), SnowTelco''s own pay and hours as the key''s; in ' || h.YEAR || ' a care contact cost EUR ' || ROUND(h.BOUGHT / h.N, 2) || ' bought and EUR '
             || ROUND(h.MADE / h.N, 2) || ' at in-house pay; making breaks even at EUR ' || ROUND((h.BOUGHT - h.MADE) / h.HOURS, 2) || ' of overheads an hour ('
             || ROUND(100 * (h.BOUGHT - h.MADE) / h.MADE, 1) || '% of the pay), which SID does not value',
           'CHECK FAILED (care make-or-buy): months ' || COALESCE(mm.FOUND::VARCHAR, 'n/a') || ' of ' || COALESCE(mm.N::VARCHAR, 'n/a') || ', bought equal '
             || COALESCE(mm.BOUGHT_SAME::VARCHAR, 'n/a') || ', hours ' || COALESCE(mm.HOURS_SAME::VARCHAR, 'n/a') || ', own pay ' || COALESCE(mm.PAY_SAME::VARCHAR, 'n/a')
             || ', own hours ' || COALESCE(mm.OWN_HOURS_SAME::VARCHAR, 'n/a') || ', queues ' || COALESCE(mm.MIN_QUEUES::VARCHAR, 'n/a') || '; contacts '
             || COALESCE(c.SAME::VARCHAR, 'n/a') || ' of ' || COALESCE(c.N::VARCHAR, 'n/a') || '; years ' || COALESCE(ym.SAME::VARCHAR, 'n/a') || ' of ' || COALESCE(ym.N::VARCHAR, 'n/a')
             || ', break-even off ' || COALESCE(y.BREAK_EVEN_OFF::VARCHAR, 'n/a') || ', valued ' || COALESCE(y.VALUED::VARCHAR, 'n/a') || '; overhead empty '
             || COALESCE(info.UNSOURCED_EMPTY::VARCHAR, 'n/a') || ', social security as the key ' || COALESCE(info.SS_SAME::VARCHAR, 'n/a') || '; view '
             || COALESCE(v.CARE_BOUGHT_EUR::VARCHAR, 'n/a'))
FROM mm CROSS JOIN c CROSS JOIN y CROSS JOIN ym CROSS JOIN h CROSS JOIN info
LEFT JOIN v ON TRUE;
