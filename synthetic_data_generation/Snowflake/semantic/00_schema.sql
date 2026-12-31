-- =============================================================================
-- SID-compliant data platform, compatible with Snowflake: semantic layer schema and access
-- Run as SID_ADMIN (deploy.py phase 'semantic'), after every SID data load. Safe to re-run.
--
--   SID_ANALYTICS.SEMANTIC  conformed dimensions (DIM_), facts (FCT_) and semantic views
--                           (SV_), one semantic view per business process:
--                             SV_CUSTOMER_BASE  customers, subscriptions, accesses, porting, contracts and their
--                                               commitment at each month end
--                             SV_REVENUE        billed revenue, prepaid top-ups, ARPU, revenue per customer and
--                                               lifetime value, bills and their payment, dunning and write-offs
--                             SV_SALES          leads, B2B opportunities and quotes, competitor prices, marketing
--                                               campaign contacts, the Snow Pontos loyalty programme
--                             SV_DIGITAL        digital accounts, sessions and sign-ins, chats, invoice delivery
--                             SV_NETWORK        sites, cells and KPIs, alarms, works and notices, cuts, fibre plant, IP, licences
--                             SV_CARE           customer contacts, helpline queues, callbacks, contact-centre staff, rosters,
--                                               pay, the outsourcer's invoices, telemarketing, roaming alerts, business rules,
--                                               trouble tickets and their month-end backlog, written complaints
--                             SV_ASSURANCE      business SLAs and their months, KPI threshold rules and crossings, NOC alerts,
--                                               intents (TM Forum TR290) with their reports and conditions, service credits
--                             SV_DELIVERY       customer orders with channel, seller and lead time, service orders, the
--                                               month-end pipeline, installation and repair work orders, technician visits
--                             SV_RISK           fraud cases, RGPD consent changes and every active customer's consents at
--                                               each month end
--                             SV_PARTNERS       partners and suppliers, dealer commissions and clawbacks, monthly
--                                               settlements (roaming, interconnection, dealers, contact centre) and their lines
--
-- The dimensions resolve the SID patterns that stand between the tables and a business
-- question: inheritance (shared IDs), names held on specifications (segment, offering),
-- and descriptive codes. The facts are tables rebuilt from SID_CORE on every run.
-- =============================================================================
CREATE SCHEMA IF NOT EXISTS SID_ANALYTICS.SEMANTIC WITH MANAGED ACCESS
  COMMENT = 'Business-process semantic layer over the SID-compliant model: conformed dimensions, facts and semantic views for Cortex Analyst and BI';

-- Analysts read the tables and query the semantic views; querying a semantic view needs
-- SELECT on the semantic view only, not on its tables.
GRANT USAGE ON SCHEMA SID_ANALYTICS.SEMANTIC TO DATABASE ROLE SID_ANALYTICS.READER;
GRANT SELECT ON ALL TABLES             IN SCHEMA SID_ANALYTICS.SEMANTIC TO DATABASE ROLE SID_ANALYTICS.READER;
GRANT SELECT ON FUTURE TABLES          IN SCHEMA SID_ANALYTICS.SEMANTIC TO DATABASE ROLE SID_ANALYTICS.READER;
GRANT SELECT ON ALL VIEWS              IN SCHEMA SID_ANALYTICS.SEMANTIC TO DATABASE ROLE SID_ANALYTICS.READER;
GRANT SELECT ON FUTURE VIEWS           IN SCHEMA SID_ANALYTICS.SEMANTIC TO DATABASE ROLE SID_ANALYTICS.READER;
GRANT SELECT ON ALL SEMANTIC VIEWS     IN SCHEMA SID_ANALYTICS.SEMANTIC TO DATABASE ROLE SID_ANALYTICS.READER;
GRANT SELECT ON FUTURE SEMANTIC VIEWS  IN SCHEMA SID_ANALYTICS.SEMANTIC TO DATABASE ROLE SID_ANALYTICS.READER;
GRANT CREATE TABLE, CREATE VIEW, CREATE SEMANTIC VIEW ON SCHEMA SID_ANALYTICS.SEMANTIC TO DATABASE ROLE SID_ANALYTICS.WRITER;
