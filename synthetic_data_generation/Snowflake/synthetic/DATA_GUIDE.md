# SnowTelco data guide

SnowTelco is a fictional converged operator in Portugal: mobile, fixed broadband, TV and fixed voice, for homes and businesses. Its data lives in Snowflake, in a data model that complies with the TM Forum Information Framework (SID). It is synthetic but calibrated to public Portuguese sources (ANACOM, INE, Banco de Portugal, CTT, the operators' own reports), and it carries the real events of its period: storms, the Iberian blackout, wildfires, DIGI's launch, price updates.

This guide is for people who use the data. How to build it is in the [`README.md`](../README.md) one folder up. The figures below are those of the full-scale load (`--scale 1`) the guide was written from.

## At a glance

| | |
|---|---|
| Period | 1 October 2024 to 23 November 2026 (November 2026 is partial). Daily usage covers the last 90 days, from 26 August 2026; call, SMS and session events the last 7 days, as a 10% sample. |
| Customers | 2.97 million over the period. Active: 2.41 million in October 2024, 2.30 million at the end of 2025, 2.24 million in November 2026. |
| Lines | 4.00 million mobile SIMs (621k prepaid), 243k M2M cards and 1.42 million fixed broadband homes in November 2026. |
| Revenue | 2025: EUR 947 million billed and EUR 98 million of prepaid top-ups, both excluding VAT. |
| Volume | 647 SID tables with data and 11.57 billion rows, among them 40.1 million bills, 204 million bill lines, 1.28 billion usage records and 60.7 million business interactions. |

## Where the data is

| Database | What it holds |
|---|---|
| `SID_CORE` | The SID-compliant model as tables, one per SID class, in the schemas `COMMON`, `ENGAGED_PARTY`, `CUSTOMER`, `PRODUCT`, `SERVICE`, `RESOURCE`, `MARKET_SALES` and `ENTERPRISE`. A SID entity spans its class hierarchy: a customer is one row each in `ROOT_ENTITY`, `ENTITY`, `PARTY_ROLE` and `CUSTOMER`, all with the same ID. `META` describes the model. |
| `SID_ANALYTICS` | One flattened view per SID entity (2,726), with its inherited attributes in one place. |
| `SID_ANALYTICS.SEMANTIC` | The business layer: dimensions (`DIM_`), facts (`FCT_`), thirteen semantic views (`SV_`) for Cortex Analyst and BI, and the defect answer key `KNOWN_DEFECT`. `BUILD_INFO` says which SID load it was built from, and `GEO_AREA` holds the outlines and points of the districts, municipalities and countries, for maps. It also holds two models in Snowflake's Model Registry, `CHURN_EXPLAINED_MODEL` and `COLLECTIONS_RISK_MODEL`, each with a model monitor. |
| `SID_ANALYTICS.FEATURE_STORE` | Snowflake's Feature Store: each customer's payment history at the start of every month (`CUSTOMER_PAYMENT_HISTORY` V1, a dynamic table refreshed daily), which the collections model reads. |
| `SID_PRODUCTS` | Data products to share outside SnowTelco. `MOBILITY` holds the tourism and mobility product: foreign visitors by month, district and home country, the footprints of crowds, and the sampled days behind them, which outside the data office can only be queried in groups of five rows or more. No row is a person or a line. |

The database roles `SID_CORE.READER` and `SID_ANALYTICS.READER` read them, and `SID_PRODUCTS.READER` the data products. Querying a semantic view needs only `SID_ANALYTICS.READER`.

**IDs** are numbers whose leading digits give the entity type: an ID is the type code × 10^13 plus a number. So `FLOOR(ID / 1e13)` tells a customer (105) from a person (100) or a bill line. Business identifiers (invoice numbers, NIFs, phone numbers, ticket IDs) are in the `ID` columns and are unique within their type, except where a documented defect says otherwise.

**Language:** names, statuses and descriptions are in Portuguese, as an operator in Portugal would hold them (`Ativo`, `Cessado`, `Encerrada`, `Mudança de operador`). The semantic views keep these values and list them in their column comments.

## What is in it

- **Customers and parties:**
  - Residential and business customers (SOHO, SME, corporate, public sector), each with a person or an organisation.
  - Names, tax numbers, addresses on real CTT streets, contacts, RGPD consents, credit profiles and payment methods.
  - Organisations have departments and cost centres. Two brands: SnowTelco and Floco, the digital brand.
- **Products:** 24 offerings held by customers (mobile plans, 1P to 5P bundles, prepaid, M2M, add-ons), with their prices over time, the subscriptions and the products in each (SIMs, fibre and DSL access, TV, fixed voice). Mobile and fixed numbers are ported in and out with the other Portuguese operators.
- **Billing:**
  - Monthly bills in four cycles, with fees, discounts, activation fees, roaming, data packs, EU roaming surcharges, early-exit fees and the outage credits the law requires.
  - Payments, dunning with suspension and termination for non-payment (Lei 16/2022), write-offs, billing errors, disputes and credit notes, and prepaid top-ups.
- **Usage:**
  - Monthly usage per line; daily usage for the last 90 days; events for the last 7.
  - Rated roaming outside the EU by day, data allowances with their daily debits, and wholesale traffic with roaming partners and interconnect.
- **Network:**
  - 33,591 cells with their bands and carriers, and the spectrum SnowTelco holds.
  - Daily and hourly cell KPIs, alarms, and outages tied to the events that caused them.
  - The passive fibre plant (14,147 street cabinets, splitters, 885,282 termination boxes, 899,429 cables over 825,075 km), BNGs, and each line's IPv4 address and IPv6 prefix.
  - Mobile data profiles, backhaul links, capacity alerts and upgrades, and planned works with their notices.
- **Geography:** the outlines of the 20 districts and autonomous regions and of the 308 municipalities (DGT's official CAOP, through geoapi.pt), and a point for each of the 38 countries in the data (Natural Earth), as SID GeographicLocations. Every customer's address, radio site and street cabinet has a point on its municipality's land (see "Things to know").
- **Service and care:**
  - Trouble tickets, field service, orders and fulfilment, shop and warehouse stock, loyalty.
  - Customer contacts in every channel (helpline, shops, App Snow, chat, e-mail, the official complaints book) and written complaints.
  - The contact centre: 765 agents and supervisors, SnowTelco's own and the outsourcer Atalaia Contact's (fictional), with rosters, pay and the outsourcer's invoices.
- **Sales and digital:**
  - B2C leads, B2B opportunities and quotes, and competitor prices.
  - Customer-area and App Snow accounts, sessions and sign-ins, chats with the virtual assistant, and electronic invoices.
- **Business rules:** 35 policy rules (for example the 60-second waiting rule, EU fair use, early-exit fees), each broken into its events, conditions and actions in SID's policy model.
- **Thresholds and intents:**
  - 24 KPI threshold rules, with severities, tolerances and consequences, and the crossings they raised.
  - The quarterly capacity review's trigger (10 days over the planning limit) is a rule value, `CAPACITY_REVIEW_HOT_DAYS`.
  - 1,047 intents in the TM Forum Intent Ontology (TIO v3, TR290 v3.8), with 2,657 intent reports: one business intent per SLA tier, one per daily KPI rule set, and one capacity remediation per capacity alert, each linked in SID to what it targets.
  - Every outage credit names the service problem behind it.
- **Plan and security:**
  - The annual plans for 2025 and 2026, which the executive committee approves each December: a monthly target for each of nine company KPIs (revenue, active customers, customers won and lost, SIM cards, fixed broadband, the helpline's service level, cell availability and written complaints), in SID's goal model (`ENTERPRISE`).
  - 288 security incidents: losses of network integrity notified to ANACOM, DDoS attacks, phishing campaigns using the brand, credential stuffing against the customer area and the app, and personal data breaches notified to CNPD, each with its assessment, impact and notification, and the people whose data was exposed.

## Real events in the data

The world reacts to 69 dated events from public sources (`synthetic/reference/events.csv`):

- **Storms** (9, and a tornado in Albufeira), among them Kirk (October 2024), Martinho (March 2025), Francis (New Year's Eve 2025), Kristin (28 January 2026, with cables still being repaired in July) and Charles (November 2026, which suspended a day of Web Summit). They cut cables and power, take cells down, and bring tickets, calls, complaints and outage credits.
- **The Iberian blackout** of 28 April 2025, from 11:33 to 23:22: the mainland grid lost, cells running on batteries, and helpline calls cut off by the closing message.
- **Wildfires** (12), among them Arganil in August 2025, the largest on record in Portugal.
- **Market:** DIGI's launch on 4 November 2024, the price updates of 2025 and 2026, and Vodafone's 2027 notice.
- **Crowds and commerce:** Fátima, festivals (NOS Alive, Rock in Rio, Marés Vivas), football celebrations, New Year's Eve, Web Summit, Black Friday, Christmas and phone launches.
- **Other:** the MEO DDoS attack of September 2026, and Algarve and summer tourism.

## How realistic it is

The realism scorecard (`SID_RAW.SYNTH.V_SCORECARD`) measures the data against 212 public benchmarks: the market (shares, the prepaid and business shares of SIMs, porting), usage, complaints, the impact of the events, the network, business SLAs, offers and bundle mix, roaming, customer care, sales, digital adoption, revenue, payments, TV and security incidents. 210 are within their bands. The semantic views reproduce 174 of these measures (77 metrics over their periods) within their tolerance (`V_SEMANTIC_RECONCILIATION`), so answers from the views agree with the scorecard.

The two exceptions:
- **2P bundle ARPU** is EUR 29.06 a month in 2025 (EUR 28.98 from `SV_REVENUE`, within the reconciliation tolerance), against ANACOM's EUR 19.97 (band 16.97–22.97). SnowTelco's list prices sit above the market averages of DECO PROteste in every category (3P EUR 49.09 against about EUR 33.50–35.25), and the 2P bundles show it most. It is accepted as a known limitation; 3P and 4P/5P ARPU are within their bands.
- **Mobile base growth against the market** cannot be measured for October to December 2024, the first quarter, which has no quarter before it.

Every source is listed in `synthetic/reference/sources.csv`, and the rules the data follows are in the `*_rules.csv` files next to it, each with its legal basis or source. Where no source exists, the value is an estimate marked `(est.)`.

## Asking questions: the semantic views

| View | Covers | For example |
|---|---|---|
| `SV_CUSTOMER_BASE` | Customers, subscriptions, accesses and porting, as month-end snapshots and flows; contracts with their commitment, and the commitment left at each month end; the annual plan's targets for customers and lines; each customer's golden record (the best name, e-mail and mobile SID holds, and what is wrong with the rest), whom each marketing channel can reach with consent and a working contact, the rivals that take our leavers, and each customer's exposure to DIGI with what matching its price would cost | How many customers do we have in each district today? Which operators do our ported-out numbers go to, month by month? How many contracts come out of commitment in each of the twelve months after October 2026? How many customers can each marketing channel reach today, and how many more once the data is fixed? Would matching DIGI's prices pay for itself? |
| `SV_REVENUE` | Billed revenue by line type and offering, prepaid top-ups, ARPU, roaming billed late; revenue per customer and account, lifetime value; every bill's payment, direct debits, dunning, suspensions, write-offs and credit ratings; every charge rated outside the plan and what happened to it; the plan's revenue target; six revenue assurance controls with their findings, scored against the answer key, and the daily roaming gap outside the EU; every open bill's chance of going to dunning before it falls due, with its reasons and treatment (the collections early warning, a model in the Model Registry) | What was the ARPU of 2P, 3P and 4P/5P bundles in 2025? Which business accounts brought the most revenue in 2025? How were the bills that fell due in 2025 paid, by payment method? How much roaming and extra usage did we rate in 2025, how much was billed, and how much leaked? Which open bills are most at risk of dunning, and what do we propose? |
| `SV_SALES` | Leads, B2B opportunities and quotes, competitor prices, marketing campaign contacts and responses, the Snow Pontos loyalty programme; the account plan of every active business customer (what it holds against its segment, the next offer, the next renewal and its risk) | Who won the business deals we lost in 2025, and why did we lose them? How did each marketing campaign perform? Which rewards did members redeem their points for in 2025? Which product family do business accounts lack most, and which renewals are at risk? |
| `SV_DIGITAL` | Digital accounts, sessions and sign-ins, chats, invoice delivery | How does digital account adoption change with age? How often did the virtual assistant resolve chats in 2025, by contact reason? |
| `SV_NETWORK` | Sites, cells and KPIs, alarms, capacity, works and notices, cuts, fibre plant, IP, spectrum; the customers' equipment and numbers, their usage by month, day and hour, and the foreign visitors on our network; the plan's availability target; each quarter's capacity plan ranked by the revenue at risk around each site; every aerial cable and radio site ranked by what hardening it costs for each customer-hour it keeps in service | How quickly did our sites get mains power back after the blackout of 28 April 2025? Which cables did storm Kristin cut, and how long did the repairs take? At what time of day do our customers make the most calls and use the most data? Which planned capacity upgrades could wait, and which should come forward? Where does hardening the network keep the most customers in service per euro? |
| `SV_CARE` | Customer contacts and their journeys, helpline queues, callbacks, trouble tickets and the tickets open at each month end, written complaints and their replies, contact-centre staff and pay, the outsourcer, telemarketing, roaming alerts, business rules; the plan's service-level and complaint targets; what the contact centre costs and which contacts AI could take on; the helpline forecast (each queue's calls per day and half-hour, SNOWFLAKE.ML.FORECAST), the agents each half-hour needs by Erlang C and the shortfall against the roster | How did the helpline service level on storm, fire and blackout days compare with normal days in 2025? How many trouble tickets did storm Kristin cause, and how long did service take to come back? How many written complaints did we receive in 2025 by subject, and how many did we answer within 15 working days? What could an AI agent save us in care? |
| `SV_ASSURANCE` | Business SLAs and their months, KPI threshold rules and crossings, NOC alerts, intents (TM Forum TR290) with their reports and conditions, service credits; every incident from outage to resolution, with the customers behind it and when they got in touch | Which intents are degraded now, and which intent manager handles them? Which storms cost us the most in outage credits, and which service problems were behind them? How many customers did each storm's fibre cuts cut off, and how many called before we could have told them? |
| `SV_DELIVERY` | Customer orders (sign-ups, add-ons, plan changes, cancellations) with channel, seller and lead time, service orders, the orders in flight at each month end, installation and repair work orders, technician visits, and every failed first visit with what it cost and the prevention for its reason; equipment stock at the warehouses and shops, restock requests, and CTT parcels to customers | Which sales channel brought the most sign-ups in 2025, and how fast were they delivered? What is the first-time fix rate of fibre installations, and why do visits fail? How many restock requests did we raise in 2025 by kind, and how long did the stock take to arrive? |
| `SV_RISK` | Fraud cases (subscription fraud, SIM swaps, premium-rate fraud) with their detection and investigation; security incidents and their notifications to ANACOM and CNPD; and RGPD consents: every change, and every active customer's consents at each month end | How many fraud cases did we have by type, and how long did the investigations take? How fast were personal data breaches notified to CNPD each year, and how many people did they affect? What share of our active customers consented to e-mail, SMS and telephone marketing and to profiling at the end of October 2026? |
| `SV_PARTNERS` | Partners and suppliers, dealer commissions and clawbacks, monthly settlements with roaming partners, national operators, dealers and the contact-centre supplier, with their traffic and payments; wholesale traffic by day | How much did each type of dealer earn in commissions in 2025, and how much was clawed back? What was our net roaming settlement with EU and non-EU partners in 2025? |
| `SV_NEXT_BEST_ACTION` | The next best action for every customer active at the end of the data: each action SnowTelco's rules allow, in order, with the offering, channel, consent, reasons, why it may wait and its expected value; the churn risk of the customers who allow profiling, how the churn model did on months it had not seen, and what it weighs | What is the next best action for our active customers, and how many can we contact now? Why do marketing actions have to wait? Which customer segments are most likely to leave in the next two months? |
| `SV_AI_COST` | What the SnowTelco app's assistant and its portal's AI briefs cost to run (the app is not part of this folder), from Snowflake's own usage history rather than SID: each answer with its tokens, credits and the SQL its tools ran, each AI brief, the portal's SQL by what ran it and its hosting by day, at an assumed price per credit | What does a SnowTelco AI answer cost, and how many minutes of an agent's time is that? What does hosting the portal cost a day? |
| `SV_DATA_OFFICE` | The data platform: the data-quality rules on the customer data, graded against the answer key, with the data metric functions that check them every morning; where personal data is held, against what Snowflake's classifier finds; how the two models in production rank and drift, month by month; and the tourism and mobility data product | How well do our data-quality rules find the known defects in the customer data? Where is personal data held, and does Snowflake's classifier agree with our list? How are our models doing in production, month by month? Which countries' visitors were on our network on an average day of August 2025? |

Each view carries 3 to 30 verified queries (160 in all) and instructions for Cortex Analyst. Ask them questions in Snowsight or through Cortex Analyst, or query them in SQL:

```sql
SELECT * FROM SEMANTIC_VIEW(SID_ANALYTICS.SEMANTIC.SV_REVENUE
  METRICS arpu_eur DIMENSIONS offerings.bundle_class
  WHERE months.year = 2025 AND offerings.bundle_class IS NOT NULL);
```

Things the views assume:
- Revenue excludes VAT unless a metric says otherwise.
- A bill counts in the month of service it bills; a credit note counts in the month it was issued.
- Snapshot metrics (active customers, SIMs, accounts) are at month end; use `months.is_complete_month` to leave out November 2026.
- Roaming that reached SnowTelco after its month's bill run is billed later. `roaming_revenue` counts it in the month billed, and `usage_month` gives the month of use.
- The annual plan's targets are the `*_plan` metrics, month by month, beside the metric they plan: compare them over the same months.

## Documented imperfections

Real operator data is wrong in known ways, and so is SnowTelco's. SID holds 1,662,899 defects that a data-quality tool should find, and every one is listed in the answer key **`SID_ANALYTICS.SEMANTIC.KNOWN_DEFECT`** with its true and recorded value.

| Defect class | What | How much |
|---|---|---|
| Name, Address | Names in capitals, without accents, with letters swapped, or given and family names swapped; street types abbreviated, doors missing, postcodes without their suffix or with digits swapped, informal localities | 4.33% of customers |
| Contact | Mobile numbers since given to another customer, after the 6-month guard period; e-mail domain typos | 72,923 |
| Identifier | Tax numbers with a wrong check digit | 8,941 |
| Duplicate | People copied by an old shop system (same NIF and mobile, no role) or by billing (a role on the billing account only) | 0.99% of customers |
| Migration leftover | From the 24 March 2019 move off the old BSS: old customer numbers (14,536 malformed), 9,651 billing accounts with no customer, 28 retired tariffs nobody holds, 8,058 contacts born "1900-01-01", 3,916 old status codes (`CANC`, `INATIVO`) | 980,519 |
| Late usage | Roaming records that arrived after their month's bill run: billed one to four bills later, past the 6-month prescription and so never billed (Lei 23/96), or not yet received | 3.02% of roaming days |

The key's columns:
- `DEFECT_CLASS`, `DEFECT_TYPE`, and `RULE_CODE` (its rule in `dq_rules.csv`);
- `ACTION`: `UPDATE` for a value changed, `INSERT` for a record that should not exist, `LOAD` for roaming billed late or missing;
- `CUSTOMER_ID`, for joining to `DIM_CUSTOMER`;
- `SID_TABLE`, `SID_COLUMN` and `SID_ID`: the SID row;
- `TRUE_VALUE` and `RECORDED_VALUE`, `DESCRIPTION` and `INTRODUCED_ON`.

For example, how many tax numbers fail their check digit, against the key:

```sql
WITH found AS (
  SELECT p.PARTY_ID FROM SID_CORE.ENGAGED_PARTY.PARTY p
  JOIN SID_CORE.ENGAGED_PARTY.INDIVIDUAL i ON i.INDIVIDUAL_ID = p.PARTY_ID
  WHERE RLIKE(p.ID, '[0-9]{9}')
    AND RIGHT(p.ID, 1)::INT <> MOD(MOD(11 - MOD(SUBSTR(p.ID,1,1)::INT*9 + SUBSTR(p.ID,2,1)::INT*8 + SUBSTR(p.ID,3,1)::INT*7
        + SUBSTR(p.ID,4,1)::INT*6 + SUBSTR(p.ID,5,1)::INT*5 + SUBSTR(p.ID,6,1)::INT*4 + SUBSTR(p.ID,7,1)::INT*3 + SUBSTR(p.ID,8,1)::INT*2, 11), 11), 10)
)
SELECT COUNT(*) AS FOUND, COUNT(k.SID_ID) AS IN_THE_KEY
FROM found f LEFT JOIN SID_ANALYTICS.SEMANTIC.KNOWN_DEFECT k ON k.SID_ID = f.PARTY_ID AND k.DEFECT_TYPE = 'NIF_CHECK_DIGIT';
```

The defects never touch what the semantic views count: districts, customer roles, products and bills stay true. They do show in the data the views expose, for example a customer's locality or postcode prefix in `DIM_CUSTOMER`, or the 28 retired tariffs in `DIM_OFFERING`.

## Things to know

- **Fictional:** SnowTelco, Floco, Atalaia Contact and every person in the data are fictional. Streets, municipalities, operators, regulators, events and laws are real.
- **Estimates:** sales funnels, digital use, contact-centre occupancy and first-contact resolution, error and dispute rates rest on estimates, because no Portuguese source publishes them. The rules files mark each one `(est.)`.
- **Prepaid usage is drawn from no balance:** top-ups are revenue, and usage is rated, but prepaid credit is not tracked.
- **Not modelled:** shop staff, retention saves, repeat calls (except customers whose fixed line is still down two weeks after a storm or a fire, who call again), collections calls, transfers between queues, arbitration centres, and the amounts of SID's `DISPUTED_AMOUNT`.
- **Network:** SnowTelco's spectrum is modelled on one real operator's assignments in ANACOM's public register. Backhaul load doesn't feed back into the cells, and ADSL runs on a rival's copper with no copper plant modelled.
- **PON trees never reach their thresholds:** the busiest tree peaks at about 20% of a GPON port's 2.488 Gbit/s in the busy hour (FTTH homes use a small share of their access). So the 70% and 85% PON rules, realistic planning limits, raise no crossings, and the PON intent reports compliant every month.
- **Intents are strict:** a month complies only if every member met its condition (TR290). Most network intents are degraded every month because a few of thousands of cells cross. The reports give how many members were affected and the share that complied.
- **The data ends on 23 November 2026,** so November's figures are partial and its bills not yet issued.
- **Orders count when they complete:** SID keeps only the orders that completed by the end of the data, so an order placed in the last days and still open on 23 November 2026 is not in it: 169 orders were placed that day, against 3,334 completed. Count orders by the day they completed, as `SV_DELIVERY`'s instructions say.
- **A trip abroad stays within its calendar month:** the generator draws each trip inside one month, so the lines abroad fall over the last days of every month and climb back over the first days of the next (107,576 on 25 September 2026, 16,933 on 1 October, 76,700 on 5 October). Compare whole months, not days.
- **Two delivery times are left blank where SID contradicts itself:** 2,304 visits booked after their slot began have no booking time (`BOOKED_TS`), and 21,945 same-day sign-ups whose service order was stamped complete before it opened have no provisioning time (`PROVISIONING_HOURS`).
- **Campaign responses are a flat 3%:** the generator gives every contact the same chance of a response, so response rates hardly differ between campaigns and channels.
- **The next best action is a snapshot, on estimated take-up:** `SV_NEXT_BEST_ACTION` decides once, for 23 November 2026, and its decisions hold 30 days. A complaint, a fault or a bill in dunning comes first; then retention, offers, the direct debit and the App Snow. Marketing needs the channel's consent, waits while one of those is open, and waits 30 days after a campaign contact; no campaign reached anyone in the data's last 30 days, so that rule holds no one back. Large companies and public bodies are left to their account managers. Because campaign responses are a flat 3%, take-up cannot be learned: expected values rest on estimates (3% for offers, 20% for renewals, 25% for retention contacts), and the data cannot show that the actions beat random targeting. The churn risk comes from a gradient-boosting model (`SNOWFLAKE.ML.CLASSIFICATION`) trained on a 5% sample of customer-months from April 2025 to May 2026 and tested on July and August 2026. It scores only customers who allow profiling (RGPD art. 22), about 39% of the active base, as do offers chosen from usage or top-ups. Its area under the ROC curve is about 0.67: what drives most departures in the data, each customer's price sensitivity and network trouble, is not recorded, so the model ranks customers better than it predicts any one of them. It cannot be seeded, so a rebuild moves scores slightly.
- **Several use cases are estimates on SID's facts:** nine tables in five of the views. A fibre cut's customers are traced on the plant, through the termination boxes behind the cut cables; SID links no mobile line to a radio site, so a radio outage's customers are only those who reported it or were credited for it. What AI could do in care is a rule on the contact's reason, and its savings are scenarios (30%, 45% and 60% of those contacts), not measurements; a month's outsourcing cost counts once Atalaia Contact has invoiced it. The revenue at risk around a site is the revenue of the customers whose address is in its H3 cell at resolution 7, shared between that cell's sites, times the share of the quarter's days the site was over the planning threshold: a ranking weight, not revenue lost. The revenue assurance controls never read the answer key `KNOWN_DEFECT`; they are scored against it afterwards. An account's next offer is the product family most of its segment holds and it lacks, and its potential one subscription at list price, a floor.
- **The last month's days are busier:** the generator draws each customer's contacts for a month, then places them in the days the data has, so November 2026's 23 days hold about a whole month's contacts: some 30% more per day than any other month. Daily figures for November run high, and the helpline forecast learns from complete months only.
- **The helpline forecast is of routine calls, on planning assumptions:** `SV_CARE`'s forecast leaves out calls about storms, fires, the blackout or SIM swaps, which an incident's what-if adds (`CARE_INCIDENT_CALL_RATE`). A national holiday takes the forecast of the queue's nearest Sunday. The agents needed assume 80% answered within 60 s and 15% in-shift shrinkage; SID holds only the 60-second rule.
- **A first visit fails at random:** about 14% of those whose committed day is three or more days out, alike for every contractor and district, so nothing known before a visit predicts it. Short booking times, Saturdays and morning slots only look riskier because failed visits are dated earlier. SID has no visit costs, so `SV_DELIVERY`'s prevention scenarios count visits, days and revenue put off.
- **`SV_AI_COST` is not SnowTelco's data:** it reads Snowflake's usage history live (a few hours behind, so today is partial), keeps only the SnowTelco app's assistant and portal, and prices credits at an assumed EUR 3.00. The app is not part of this folder, so in a new account the view has no answers to cost.
- **Personal data is tagged:** 40 columns, in `SID_CORE` and in the semantic layer's copies, carry the tag `SID_CORE.GOVERNANCE.PII`, whose value says what each holds. Masking policies hang on the tag but are off; once they are on, a role without `SID_PII_READER` sees each kind masked its own way (an e-mail keeps its domain, a phone its last three digits, a birth date its year) and only the consented customers of the audience table. A masking policy applies in a `WHERE` clause too, so such a role cannot search by a masked value.
- **Several use cases are graded against what the data was built with:** the collections model against the generator's own probability of a dunning case, the data-quality rules against `KNOWN_DEFECT`, DIGI's share of our leavers against the rule that drew it. None of them reads its answer key. SID records no collection calls, so the collections treatments are targeting, not measured savings; the resilience costs are estimates and its customer-hours a scenario; and DIGI's share follows who the customer is, not the price gap, so the data cannot say what a lower price would keep. Six `SID_CORE` tables carry data metric functions that run every morning, which changes their `LAST_ALTERED`: use `_LOADED_AT` or `BUILD_INFO` for when SID was loaded.
- **Lifetime value is revenue, not margin:** `SV_REVENUE`'s `revenue_lifetime_value` is revenue per customer-month times one over the monthly churn, because SID holds no costs. Where churn is tiny (large companies, public bodies) it runs to decades.
- **The annual plan is SnowTelco's own:** no Portuguese operator publishes its plan, so every target is an estimate (`plan_rules.csv`). The 2025 plan had only October and November 2024 to build on, so its revenue and its customers won and lost are flat across the year, and its complaints target comes from NOS's 2023 rate of 7.5 a year per 1,000 customers (ANACOM), the latest published when it was approved. The 2026 plan builds on each month of 2025.
- **Security incidents rest on estimates:** operators publish no attack counts or notification times, so the rates are estimates (`security_rules.csv`); the deadlines are the law's. A loss of network integrity is notified to ANACOM within an hour of reaching an impact tier (Regulamento 303/2019). A personal data breach is notified to CNPD within 24 hours when it touches customers' data, as for every communications provider (Lei 41/2004 art. 3.º-A, Regulamento 611/2013), or within 72 hours under the RGPD for staff data, a case the data does not contain.
- **One line's usage is a table, not a view:** `SID_ANALYTICS.SEMANTIC.FCT_LINE_USAGE_MONTH` holds every customer line's data, share on 5G, voice minutes, SMS and roaming country by month, stored by customer for a customer 360 view. It is in no semantic view; the semantic build checks that it adds up to `FCT_MOBILE_USAGE_MONTH` and `FCT_FIXED_USAGE_MONTH` month by month.
- **Places are synthetic, on real land:** the streets' names are CTT's, but not their positions. Each customer's address has a point on its real municipality's land: the CAOP outline less the sea, estuaries, lagoons, rivers and reservoirs that Overture Maps maps in it (OpenStreetMap's water; `reference/municipality_land.csv`). The addresses of a postcode gather round one point, a street's along a line from it, and its doors on either side of the street. A radio site is drawn again until it falls on its municipality's land; a street cabinet and a termination box stand among the homes they serve. So cable lengths, backhaul hops and the sites nearest a customer follow these points. In the semantic layer a customer's location is only the H3 cell of their address (resolution 6, about 36 km², and 7, about 5 km²); the exact point stays in SID. The outlines themselves, official and with their waters, come simplified for maps, to about 120 m, in `GEO_AREA`.

## Reproducing it

Every value is derived from IDs and the seed `20261124` with hashes, never random numbers. Floating-point sums are added as exact decimals, and the orderings that tied end in a key that breaks the tie, so the order in which Snowflake's parallel workers meet the rows does not change a value. This was checked when the data was signed off: the world model, built again in place and once from nothing, was identical in all 317 world and reference tables (column list, row count and a hash of every row), and later reloads were checked the same way. A full rebuild runs `python3 synthetic/synth.py run --connection <connection> --scale 1 --phases all` and takes about 85 minutes; the [`README.md`](../README.md) one folder up has the details.
