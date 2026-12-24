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
           (SELECT COUNT(*) FROM SID_ANALYTICS.SERVICE.SERVICE_PROBLEM) AS SID_PROBLEMS,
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
           (SELECT COUNT(*) FROM SID_CORE.RESOURCE.LOGICAL_RESOURCE lr
            JOIN SID_ANALYTICS.RESOURCE.LOGICAL_RESOURCE_SPEC ls ON ls.LOGICAL_RESOURCE_SPEC_ID = lr.LOGICAL_RESOURCE_SPEC_ID AND ls.ID IN ('RS-IPV4-ACESSO', 'RS-IPV6-PD')
            JOIN SID_ANALYTICS.COMMON.ROOT_ENTITY re ON re.ROOT_ENTITY_ID = lr.LOGICAL_RESOURCE_ID
            WHERE TRY_TO_DATE(REGEXP_SUBSTR(re.DESCRIPTION, '\\| de ([0-9]{4}-[0-9]{2}-[0-9]{2})', 1, 1, 'e', 1)) IS NULL) AS ADDRESSES_UNDATED,
           (SELECT COUNT_IF(ls.ID = 'RS-IPV4-ACESSO' AND lr.IS_OPERATIONAL) FROM SID_CORE.RESOURCE.LOGICAL_RESOURCE lr
            JOIN SID_ANALYTICS.RESOURCE.LOGICAL_RESOURCE_SPEC ls ON ls.LOGICAL_RESOURCE_SPEC_ID = lr.LOGICAL_RESOURCE_SPEC_ID) AS SID_V4_IN_USE,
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
           (SELECT COUNT(*) FROM SID_CORE.COMMON.CALENDAR_ENTRY ce JOIN SID_ANALYTICS.COMMON.WORK_SCHEDULE ws ON ws.WORK_SCHEDULE_ID = ce.CALENDAR_ID
            WHERE ws.ID LIKE 'ESCALA-%') AS SID_ROSTER,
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
           (SELECT COUNT(*) FROM SID_CORE.COMMON.APPOINTMENT) AS SID_VISITS,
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
           (SELECT COUNT(*) FROM SID_CORE.COMMON.TROUBLE_TICKET) AS SID_TICKETS,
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

-- Contracts and accounts: every sign-up and service contract once, as in SID, with its holder and
-- (for a sign-up) its subscription; in commitment at the latest month end exactly when in force;
-- organisation customers, and only they, carry an account name; revenue per customer adds up to
-- the bill lines and top-ups; and the views give the tables' figures.
WITH k AS (
    SELECT (SELECT COUNT(*) FROM SID_ANALYTICS.SEMANTIC.FCT_CONTRACT) AS CONTRACTS,
           (SELECT COUNT(DISTINCT CONTRACT_ID) FROM SID_ANALYTICS.SEMANTIC.FCT_CONTRACT) AS CONTRACTS_DISTINCT,
           (SELECT COUNT(*) FROM SID_CORE.COMMON.AGREEMENT WHERE FLOOR(AGREEMENT_ID / 1e13) IN (205, 477)) AS SID_CONTRACTS,
           (SELECT COUNT_IF(COMMITMENT_MONTHS IS NULL OR (CONTRACT_KIND = 'Contrato de adesão') <> (SUBSCRIPTION_ID IS NOT NULL)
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
           (SELECT COUNT(*) FROM SID_CORE.COMMON.CUSTOMER_PAYMENT_ITEM) + (SELECT COUNT(*) FROM SID_CORE.CUSTOMER.DUNNING_CASE)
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
           (SELECT COUNT(*) FROM SID_CORE.PRODUCT.STOCK_ITEM_SHIPMENT) AS SID_SHIPMENTS,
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

-- The B2B account plan (2f_account_plan.sql): one row per active business account at the end of
-- the data; every account holds a product; a next offer only for a family it lacks, with an
-- offering of that family on sale; the renewal risk follows its rule; SV_SALES agrees.
WITH k AS (
    SELECT COUNT(*) AS N, COUNT(DISTINCT CUSTOMER_ID) AS KEYS_, COUNT_IF(FAMILIES_HELD NOT BETWEEN 1 AND 3) AS BAD_FAMILIES,
           COUNT_IF(NEXT_FAMILY = 'Móvel pós-pago' AND MOBILE_SUBSCRIPTIONS > 0 OR NEXT_FAMILY = 'Pacote multiple play' AND BUNDLE_SUBSCRIPTIONS > 0
                    OR NEXT_FAMILY = 'IoT / M2M' AND IOT_SUBSCRIPTIONS > 0) AS OFFER_ALREADY_HELD,
           COUNT_IF(NEXT_FAMILY IS NOT NULL AND (NEXT_OFFERING_CODE IS NULL OR POTENTIAL_MRR_EUR IS NULL)) AS OFFER_WITHOUT_OFFERING,
           COUNT_IF(RENEWAL_RISK <> CASE WHEN MONTHS_TO_RENEWAL <= 6 AND (SLA_BREACHES_12M > 0 OR TICKETS_12M >= 3 OR OUTAGES_12M >= 2) THEN 'Alto'
                                         WHEN MONTHS_TO_RENEWAL <= 6 THEN 'Médio' ELSE 'Baixo' END) AS BAD_RISK,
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
), v AS (
    SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_SALES
        METRICS account_plans.planned_accounts, account_plans.accounts_with_next_offer WHERE months.year >= 2024)
)
SELECT IFF(COALESCE(k.N > 0 AND k.N = k.KEYS_ AND k.N = a.ACTIVE AND k.BAD_FAMILIES = 0 AND k.OFFER_ALREADY_HELD = 0 AND k.OFFER_WITHOUT_OFFERING = 0
                    AND k.BAD_RISK = 0 AND o.NOT_ON_SALE = 0 AND k.WITH_OFFER > 0
                    AND v.PLANNED_ACCOUNTS = k.N AND v.ACCOUNTS_WITH_NEXT_OFFER = k.WITH_OFFER, FALSE),
           'OK (account plan): ' || k.N || ' active business accounts, ' || k.WITH_OFFER || ' with a next offer, ' || k.HIGH_RISK || ' at high renewal risk',
           'CHECK FAILED (account plan): ' || COALESCE(k.N::VARCHAR, 'n/a') || ' rows (' || COALESCE(k.KEYS_::VARCHAR, 'n/a') || ' accounts) for '
             || COALESCE(a.ACTIVE::VARCHAR, 'n/a') || ' active; bad families ' || COALESCE(k.BAD_FAMILIES::VARCHAR, 'n/a') || ', offers already held '
             || COALESCE(k.OFFER_ALREADY_HELD::VARCHAR, 'n/a') || ', offers without an offering ' || COALESCE(k.OFFER_WITHOUT_OFFERING::VARCHAR, 'n/a')
             || ', not on sale ' || COALESCE(o.NOT_ON_SALE::VARCHAR, 'n/a') || ', bad risk bands ' || COALESCE(k.BAD_RISK::VARCHAR, 'n/a')
             || '; view accounts ' || COALESCE(v.PLANNED_ACCOUNTS::VARCHAR, 'n/a') || ', with an offer ' || COALESCE(v.ACCOUNTS_WITH_NEXT_OFFER::VARCHAR, 'n/a'))
FROM k CROSS JOIN a CROSS JOIN o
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
