-- =============================================================================
-- SnowTelco world model, part 9h: the contact centre and its staff. Every care
-- contact that already exists is answered by someone: the queues the IVR routes calls
-- to, SnowTelco's own team in Lisboa (business customers, retention, written
-- complaints, the billing back office, supervision) and a fictional outsourcer,
-- Atalaia Contact, in Porto and Covilhã (the residential lines, chat and e-mail,
-- telemarketing), as the market does (APCC 2025: 75% of operations outsourced).
-- Staffing follows the contacts: a half-hour forecast of the normal load (the same
-- month and kind of day), the agents Erlang C needs to answer 80% of calls within the
-- legal 60 seconds (DL 134/2009), the headcount that roster needs with absence and
-- leave, and agents with hire dates, training, departures (17.4% a year) and temporary
-- contracts for the peaks. A storm or the blackout is not in the forecast: the centre
-- is overwhelmed the first day and reinforced with overtime from the next. 02_world_99
-- answers the calls.
-- Rules and calibration: reference/care_rules.csv, care_profiles.csv (APCC 2025, the
-- Código do Trabalho, DL 134/2009).
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- The rules this layer and 02_world_99 read, as one row.
CREATE OR REPLACE TABLE W_CARE_PARAM AS
SELECT MAX(IFF(RULE_CODE = 'CARE_MAX_WAIT_S', VALUE, NULL)) AS MAX_WAIT_S,
       MAX(IFF(RULE_CODE = 'CARE_CALLBACK_WORKING_DAYS', VALUE, NULL)) AS CALLBACK_WD,
       MAX(IFF(RULE_CODE = 'CARE_OUTBOUND_FROM_H', VALUE, NULL)) AS OUT_FROM_H,
       MAX(IFF(RULE_CODE = 'CARE_OUTBOUND_TO_H', VALUE, NULL)) AS OUT_TO_H,
       MAX(IFF(RULE_CODE = 'CARE_REPLY_WORKING_DAYS', VALUE, NULL)) AS REPLY_WD,
       MAX(IFF(RULE_CODE = 'CARE_HELPLINE_OPEN_H', VALUE, NULL)) AS HL_OPEN_H,
       MAX(IFF(RULE_CODE = 'CARE_HELPLINE_CLOSE_H', VALUE, NULL)) AS HL_CLOSE_H,
       MAX(IFF(RULE_CODE = 'CARE_BUSINESS_OPEN_H', VALUE, NULL)) AS BUS_OPEN_H,
       MAX(IFF(RULE_CODE = 'CARE_BUSINESS_CLOSE_H', VALUE, NULL)) AS BUS_CLOSE_H,
       MAX(IFF(RULE_CODE = 'LAB_MAX_DAY_H', VALUE, NULL)) AS LAB_DAY_H,
       MAX(IFF(RULE_CODE = 'LAB_MAX_WEEK_H', VALUE, NULL)) AS LAB_WEEK_H,
       MAX(IFF(RULE_CODE = 'LAB_MIN_DAILY_REST_H', VALUE, NULL)) AS LAB_REST_H,
       MAX(IFF(RULE_CODE = 'LAB_MEAL_BREAK_MIN', VALUE, NULL)) AS LAB_MEAL_MIN,
       MAX(IFF(RULE_CODE = 'LAB_NIGHT_FROM_H', VALUE, NULL)) AS NIGHT_FROM_H,
       MAX(IFF(RULE_CODE = 'LAB_NIGHT_TO_H', VALUE, NULL)) AS NIGHT_TO_H,
       MAX(IFF(RULE_CODE = 'LAB_NIGHT_PREMIUM_PCT', VALUE, NULL)) / 100 AS NIGHT_PREMIUM,
       MAX(IFF(RULE_CODE = 'LAB_PAY_MONTHS_PER_YEAR', VALUE, NULL)) AS PAY_MONTHS,
       MAX(IFF(RULE_CODE = 'LAB_MIN_WAGE_EUR_2024', VALUE, NULL)) AS MIN_WAGE_2024,
       MAX(IFF(RULE_CODE = 'LAB_MIN_WAGE_EUR_2025', VALUE, NULL)) AS MIN_WAGE_2025,
       MAX(IFF(RULE_CODE = 'LAB_MIN_WAGE_EUR_2026', VALUE, NULL)) AS MIN_WAGE_2026,
       MAX(IFF(RULE_CODE = 'LAB_EMPLOYER_SOCIAL_SECURITY_PCT', VALUE, NULL)) / 100 AS EMPLOYER_SS,
       MAX(IFF(RULE_CODE = 'CC_AHT_S_BILLING', VALUE, NULL)) AS AHT_BILLING,
       MAX(IFF(RULE_CODE = 'CC_AHT_S_TECHNICAL', VALUE, NULL)) AS AHT_TECHNICAL,
       MAX(IFF(RULE_CODE = 'CC_AHT_S_SALES', VALUE, NULL)) AS AHT_SALES,
       MAX(IFF(RULE_CODE = 'CC_AHT_S_RETENTION', VALUE, NULL)) AS AHT_RETENTION,
       MAX(IFF(RULE_CODE = 'CC_AHT_S_BUSINESS', VALUE, NULL)) AS AHT_BUSINESS,
       MAX(IFF(RULE_CODE = 'CC_WRAP_S', VALUE, NULL)) AS WRAP_S,
       MAX(IFF(RULE_CODE = 'CC_HOLD_S', VALUE, NULL)) AS HOLD_S,
       MAX(IFF(RULE_CODE = 'CC_CHAT_CONCURRENCY', VALUE, NULL)) AS CHAT_CONCURRENCY,
       MAX(IFF(RULE_CODE = 'CC_EMAIL_HANDLE_S', VALUE, NULL)) AS EMAIL_S,
       MAX(IFF(RULE_CODE = 'CC_EMAIL_REPLY_TARGET_H', VALUE, NULL)) AS EMAIL_TARGET_H,
       MAX(IFF(RULE_CODE = 'CC_COMPLAINT_HANDLE_MIN', VALUE, NULL)) AS COMPLAINT_MIN,
       MAX(IFF(RULE_CODE = 'CC_OCCUPANCY_PCT', VALUE, NULL)) / 100 AS OCCUPANCY,
       MAX(IFF(RULE_CODE = 'CC_ABSENTEEISM_PCT', VALUE, NULL)) / 100 AS ABSENTEEISM,
       MAX(IFF(RULE_CODE = 'CC_TURNOVER_PCT', VALUE, NULL)) / 100 AS TURNOVER,
       MAX(IFF(RULE_CODE = 'CC_AGENTS_PER_SUPERVISOR', VALUE, NULL)) AS AGENTS_PER_SUPERVISOR,
       MAX(IFF(RULE_CODE = 'CC_IN_SHIFT_SHRINKAGE_PCT', VALUE, NULL)) / 100 AS SHRINKAGE,
       MAX(IFF(RULE_CODE = 'CC_TRAINING_WORKING_DAYS', VALUE, NULL)) AS TRAINING_WD,
       MAX(IFF(RULE_CODE = 'CC_NEW_HIRE_AHT_FACTOR', VALUE, NULL)) AS NEW_HIRE_AHT_FACTOR,
       MAX(IFF(RULE_CODE = 'CC_PART_TIME_PCT', VALUE, NULL)) / 100 AS PART_TIME,
       MAX(IFF(RULE_CODE = 'CC_PATIENCE_MEAN_S', VALUE, NULL)) AS PATIENCE_S,
       MAX(IFF(RULE_CODE = 'CC_RETRY_MEDIAN_MIN', VALUE, NULL)) AS RETRY_MEDIAN_MIN,
       MAX(IFF(RULE_CODE = 'CC_CALLBACK_ACCEPT_PCT', VALUE, NULL)) / 100 AS CALLBACK_ACCEPT,
       MAX(IFF(RULE_CODE = 'CC_SL_TARGET_PCT', VALUE, NULL)) / 100 AS SL_TARGET,
       MAX(IFF(RULE_CODE = 'CC_AGENT_BASE_PAY_EUR_2024', VALUE, NULL)) AS AGENT_PAY_2024,
       MAX(IFF(RULE_CODE = 'CC_AGENT_BASE_PAY_EUR_2025', VALUE, NULL)) AS AGENT_PAY_2025,
       MAX(IFF(RULE_CODE = 'CC_SUPERVISOR_BASE_PAY_EUR_2024', VALUE, NULL)) AS SUPERVISOR_PAY_2024,
       MAX(IFF(RULE_CODE = 'CC_MEAL_ALLOWANCE_EUR_DAY_2024', VALUE, NULL)) AS MEAL_ALLOWANCE_2024,
       MAX(IFF(RULE_CODE = 'CC_BPO_PRICE_EUR_HOUR', VALUE, NULL)) AS BPO_PRICE_FLOOR,
       MAX(IFF(RULE_CODE = 'CC_BPO_MARKUP_PCT', VALUE, NULL)) / 100 AS BPO_MARKUP,
       MAX(IFF(RULE_CODE = 'CC_GOODWILL_AGENT_MAX_EUR', VALUE, NULL)) AS GOODWILL_AGENT_MAX,
       MAX(IFF(RULE_CODE = 'CC_GOODWILL_SUPERVISOR_MAX_EUR', VALUE, NULL)) AS GOODWILL_SUPERVISOR_MAX
FROM REF_CARE_RULE;

-- Sites: SnowTelco's own centre in Lisboa and the outsourcer's two in Porto and Covilhã
-- (APCC: contact-centre staff 57.5% in Lisboa, 20.4% in Porto, 3.2% in Castelo Branco).
CREATE OR REPLACE TABLE W_CARE_SITE AS
SELECT column1::INT AS SITE_K, column2::VARCHAR AS CODE, column3::VARCHAR AS NAME, column4::VARCHAR AS EMPLOYER, column5::VARCHAR AS DICOFRE
FROM VALUES (1, 'CC-LIS', 'Centro de Apoio ao Cliente SnowTelco - Lisboa', 'SNOWTELCO', '1106'),
            (2, 'CC-POR', 'Atalaia Contact - Centro do Porto', 'BPO', '1312'),
            (3, 'CC-COV', 'Atalaia Contact - Centro da Covilhã', 'BPO', '0503');

-- The outsourcer (fictional) joins the external organisations of 02_world_89 as number 300,
-- under a services contract since March 2019 (est.); a rerun replaces it.
DELETE FROM W_EXT_ORG WHERE ORG_N = 300;
INSERT INTO W_EXT_ORG (ORG_N, ORG_KIND, NAME, LEGAL_NAME, COUNTRY_ISO2, NIPC, SUPPLIES, SINCE_DATE, REF_KEY, DICOFRE, AGREEMENT_TYPE, AGREEMENT_NAME)
SELECT 300, 'CONTACT_CENTER', 'Atalaia Contact', 'Atalaia Contact - Serviços de Atendimento, S.A.', 'PT', SYN_NIF('51533817'),
       'Atendimento a clientes: linhas de faturação, apoio técnico e comercial, chat, e-mail e televendas (Porto e Covilhã)',
       '2019-03-01'::DATE, 'BPO', '1312', 'PRESTACAO_SERVICOS',
       'Contrato de prestação de serviços de contact center - Atalaia Contact - Serviços de Atendimento, S.A.';

-- Queues, the hours they answer and their handling time. The residential lines answer from
-- 08:00 to midnight every day, faults 24 hours (as MEO, NOS and Vodafone do); the business
-- line on working days 09:00-20:00; retention 09:00-21:00 (est.; earlier and later the
-- commercial line takes cancellations); chat and e-mail 09:00-22:00 (the hand-offs of
-- 02_world_96 run to 21:59); the written complaints and the billing back office on office days
-- 09:00-18:00 (est.); telemarketing in the legal outbound window, 09:00-22:00.
CREATE OR REPLACE TABLE W_CARE_QUEUE AS
SELECT v.column1::INT AS QUEUE_K, v.column2::VARCHAR AS CODE, v.column3::VARCHAR AS NAME, v.column4::VARCHAR AS KIND,
       v.column5::VARCHAR AS EMPLOYER, v.column6 * 60 AS OPEN_MIN, v.column7 * 60 AS CLOSE_MIN, v.column8::BOOLEAN AS OFFICE_DAYS_ONLY,
       CASE v.column2 WHEN 'FATURACAO' THEN p.AHT_BILLING WHEN 'TECNICO' THEN p.AHT_TECHNICAL WHEN 'COMERCIAL' THEN p.AHT_SALES
                      WHEN 'RETENCAO' THEN p.AHT_RETENTION WHEN 'EMPRESAS' THEN p.AHT_BUSINESS END AS AHT_S
FROM (SELECT * FROM VALUES
        (1, 'FATURACAO', 'Faturação e pagamentos', 'VOZ', 'BPO', 8, 24, FALSE),
        (2, 'TECNICO', 'Apoio técnico (avarias 24 horas)', 'VOZ', 'BPO', 0, 24, FALSE),
        (3, 'COMERCIAL', 'Comercial e tarifários', 'VOZ', 'BPO', 8, 24, FALSE),
        (4, 'RETENCAO', 'Retenção', 'VOZ', 'SNOWTELCO', 9, 21, FALSE),
        (5, 'EMPRESAS', 'Linha Empresas', 'VOZ', 'SNOWTELCO', 9, 20, TRUE),
        (6, 'DIGITAL', 'Chat e e-mail', 'DIGITAL', 'BPO', 9, 22, FALSE),
        (7, 'RECLAMACOES', 'Reclamações escritas', 'ESCRITO', 'SNOWTELCO', 9, 18, TRUE),
        (8, 'BACKOFFICE', 'Back office de faturação (contestações)', 'BACKOFFICE', 'SNOWTELCO', 9, 18, TRUE),
        (9, 'OUTBOUND', 'Televendas', 'OUTBOUND', 'BPO', 9, 22, FALSE)) v
CROSS JOIN W_CARE_PARAM p;

-- Agents needed for a half-hour (Erlang C): the fewest agents that answer the given share
-- of calls within the given seconds, for the expected calls and handling time.
CREATE OR REPLACE FUNCTION SYN_ERLANG_AGENTS(CALLS FLOAT, AHT_S FLOAT, PERIOD_S FLOAT, SL FLOAT, T_S FLOAT)
RETURNS FLOAT LANGUAGE JAVASCRIPT AS $$
  var a = CALLS * AHT_S / PERIOD_S;
  if (!(a > 0)) { return 0; }
  var b = 1.0, n = 0;
  while (n < 5000) {
    n += 1;
    b = a * b / (n + a * b);                       // Erlang B, built up one agent at a time
    if (n > a) {
      var c = n * b / (n - a * (1 - b));           // Erlang C: probability of waiting
      var sl = 1 - c * Math.exp(-(n - a) * T_S / AHT_S);
      if (sl >= SL) { return n; }
    }
  }
  return n;
$$;

-- The roster: for each queue, every agent's day (shift, day off, leave, absence or
-- training), from the half-hour requirement. Weekly days off fall on the quietest days
-- (two a week, consecutive where possible); leave is three weeks between mid-June and
-- September and nine days earlier or later in the year (22 working days); absence comes in
-- spells (8.1% of scheduled days, APCC). Each day the full-time agents (8 hours with a
-- 1-hour meal break after 3.5-4.5 hours) and then the part-time ones (5 hours, no break)
-- take the start that covers the most of what is still needed, never less than 11 hours
-- after their last shift ended (Código do Trabalho). On the days after a surge, when work
-- known in advance (not calls) outruns the roster, or when a half-hour would have nobody,
-- agents on their day off are called in for overtime (at most one day a week).
CREATE OR REPLACE FUNCTION SYN_CARE_ROSTER(KIND VARCHAR, P VARIANT)
RETURNS TABLE (QUEUE_K FLOAT, AGENT_N FLOAT, DAY_IDX FLOAT, STATUS VARCHAR, START_MIN FLOAT, END_MIN FLOAT,
               BREAK_FROM_MIN FLOAT, BREAK_TO_MIN FLOAT, OVERTIME BOOLEAN)
LANGUAGE JAVASCRIPT AS $$
{
  initialize: function (argumentInfo, context) { this.cfg = null; this.agents = []; this.days = []; },
  processRow: function (row, rowWriter, context) {
    if (row.KIND === 'C') { this.cfg = row.P; } else if (row.KIND === 'A') { this.agents.push(row.P); } else { this.days.push(row.P); }
  },
  finalize: function (rowWriter, context) {
    var cfg = this.cfg, agents = this.agents, days = this.days;
    if (!cfg || days.length === 0) { return; }
    days.sort(function (x, y) { return x.d - y.d; });
    agents.sort(function (x, y) { return x.n - y.n; });
    function rnd(a, b, c) {
      var v = [a | 0, b | 0, c | 0], h = 2166136261 | 0;
      for (var i = 0; i < 3; i++) {
        h = Math.imul(h ^ (v[i] & 0xffff), 16777619);
        h = Math.imul(h ^ ((v[i] >>> 16) & 0xffff), 16777619);
      }
      h ^= h >>> 13; h = Math.imul(h, 0x5bd1e995); h ^= h >>> 15;
      return (h >>> 0) / 4294967296;
    }
    var OPEN = cfg.open, CLOSE = cfg.close, REST = cfg.rest, FT = cfg.ftSpan, PT = cfg.ptSpan, MEAL = cfg.meal;
    var pAbs = cfg.abs, pStay = 0.6, pStart = pAbs * (1 - pStay) / (1 - pAbs);
    var i, j, k, a, ag;
    for (a = 0; a < agents.length; a++) {
      ag = agents[a];
      ag.lastEnd = -1e9; ag.absPrev = false; ag.vac = {}; ag.off = {}; ag.weekDays = 0; ag.weekOT = 0;
      // leave is staggered so a fifth of the team at most is away: five 21-day slots between
      // mid-June and September, six 9-day slots in the rest of the year, rotating by year
      for (k = 0; k < cfg.years.length; k++) {
        var ys = cfg.years[k];
        var s1 = ys + 165 + ((a + k) % 5) * 21;
        for (j = 0; j < 21; j++) { ag.vac[s1 + j] = true; }
        var slot = (a + 2 * k) % 6;
        var s2 = ys + (slot < 3 ? 15 + slot * 40 : 280 + (slot - 3) * 20);
        for (j = 0; j < 9; j++) { ag.vac[s2 + j] = true; }
      }
    }
    function employed(ag, d) { return d >= ag.hire && (ag.leave === null || ag.leave === undefined || d <= ag.leave); }
    function openDay(day) { return cfg.officeOnly ? day.office : true; }
    function emit(ag, d, status, s, e, bf, bt, ot) {
      rowWriter.writeRow({QUEUE_K: cfg.q, AGENT_N: ag.n, DAY_IDX: d, STATUS: status, START_MIN: s, END_MIN: e,
                          BREAK_FROM_MIN: bf, BREAK_TO_MIN: bt, OVERTIME: ot});
    }
    // weekly days off on the days with the most slack: agents left over the day's need, so a day
    // the team cannot cover still keeps agents in proportion to its need
    function planWeek(di) {
      var wk = [];
      for (j = di; j < days.length && (j === di || days[j].dow !== 1); j++) { wk.push(days[j]); }
      var left = [], need = [], tot, avail;
      for (k = 0; k < wk.length; k++) {
        tot = 0;
        for (i = 0; i < 48; i++) { tot += wk[k].req[i]; }
        avail = 0;
        for (a = 0; a < agents.length; a++) {
          ag = agents[a];
          if (employed(ag, wk[k].d) && wk[k].d >= ag.trained && !ag.vac[wk[k].d] && openDay(wk[k])) { avail += 1; }
        }
        left.push(avail);
        need.push(Math.max(tot / 16, 0.5));
      }
      function slack(k) { return openDay(wk[k]) ? left[k] / need[k] : -1e9; }
      var start = Math.floor(rnd(di, 7, 1) * Math.max(1, agents.length));
      for (var o = 0; o < agents.length; o++) {
        ag = agents[(start + o) % agents.length];
        ag.weekDays = 0; ag.weekOT = 0;
        var closed = 0, vd = 0, ok = [];
        for (k = 0; k < wk.length; k++) {
          var dd = wk[k].d;
          if (!openDay(wk[k])) { closed += 1; ok.push(false); continue; }
          if (ag.vac[dd]) { vd += 1; ok.push(false); continue; }
          ok.push(employed(ag, dd) && dd >= ag.trained);
        }
        var needOff = Math.max(0, Math.round(2 * wk.length / 7) - closed - vd);
        while (needOff > 0) {
          var best = -1, bestS = -1e18, two = needOff >= 2;
          for (k = 0; k < wk.length; k++) {
            if (!ok[k] || ag.off[wk[k].d]) { continue; }
            var s = slack(k);
            if (two && k + 1 < wk.length && ok[k + 1] && !ag.off[wk[k + 1].d]) { s = Math.min(s, slack(k + 1)) + 0.05; }
            if (s > bestS) { bestS = s; best = k; }
          }
          if (best < 0) { break; }
          ag.off[wk[best].d] = true; left[best] -= 1; needOff -= 1;
          if (two && best + 1 < wk.length && ok[best + 1] && !ag.off[wk[best + 1].d] && needOff > 0) {
            ag.off[wk[best + 1].d] = true; left[best + 1] -= 1; needOff -= 1;
          }
        }
      }
    }
    function assign(ag, day, cov, ot) {
      var d = day.d, span = ag.pt ? PT : FT, offs = ag.pt ? [-1] : [210, 240, 270];
      var minS = Math.max(OPEN, ag.lastEnd + REST - d * 1440);
      minS = Math.ceil(minS / 30) * 30;
      var best = null, bestG = -1e18, s, t, g, oi;
      for (s = minS; s + span <= CLOSE; s += 30) {
        for (oi = 0; oi < offs.length; oi++) {
          g = 0;
          for (t = s; t < s + span; t += 30) {
            if (offs[oi] >= 0 && t >= s + offs[oi] && t < s + offs[oi] + MEAL) { continue; }
            // what is still needed, and first of all a half-hour that would have nobody
            g += day.req[t / 30] - cov[t / 30] + (day.req[t / 30] > 0 && cov[t / 30] === 0 ? 1000 : 0);
          }
          if (g > bestG) { bestG = g; best = [s, offs[oi]]; }
        }
      }
      if (best === null) { return false; }
      s = best[0];
      for (t = s; t < s + span; t += 30) {
        if (best[1] >= 0 && t >= s + best[1] && t < s + best[1] + MEAL) { continue; }
        cov[t / 30] += 1;
      }
      emit(ag, d, 'TURNO', s, s + span, best[1] >= 0 ? s + best[1] : null, best[1] >= 0 ? s + best[1] + MEAL : null, ot);
      ag.lastEnd = d * 1440 + s + span; ag.weekDays += 1;
      return true;
    }
    for (var di = 0; di < days.length; di++) {
      var day = days[di], d = day.d;
      if (day.dow === 1 || di === 0) { planWeek(di); }
      var cov = [], working = [], offToday = [];
      for (i = 0; i < 48; i++) { cov.push(0); }
      for (a = 0; a < agents.length; a++) {
        ag = agents[a];
        if (!employed(ag, d)) { continue; }
        if (ag.vac[d]) { emit(ag, d, 'FERIAS', null, null, null, null, false); ag.absPrev = false; continue; }
        if (d < ag.trained) {
          if (day.office) { emit(ag, d, 'FORMACAO', 540, 1080, 780, 840, false); ag.lastEnd = d * 1440 + 1080; }
          else { emit(ag, d, 'FOLGA', null, null, null, null, false); }
          continue;
        }
        // a spell of absence runs on calendar days, so it carries over the days off
        if (!openDay(day) || ag.off[d]) { offToday.push(ag); continue; }
        if (rnd(ag.n, d, 3) < (ag.absPrev ? pStay : pStart)) { emit(ag, d, 'AUSENCIA', null, null, null, null, false); ag.absPrev = true; continue; }
        ag.absPrev = false;
        working.push(ag);
      }
      working.sort(function (x, y) { return (x.pt - y.pt) || (rnd(x.n, d, 5) - rnd(y.n, d, 5)); });
      for (a = 0; a < working.length; a++) {
        if (!assign(working[a], day, cov, false)) { emit(working[a], d, 'FOLGA', null, null, null, null, false); }
      }
      // overtime: after a surge until the need is met; for work known in advance (not calls),
      // whenever it is short; and on any day a half-hour that needs agents would have nobody
      var called = {}, planned = cfg.planned === true;
      function gaps() { var g = 0; for (var x = 0; x < 48; x++) { if (day.req[x] > 0 && cov[x] === 0) { g += 1; } } return g; }
      if (openDay(day) && (day.surge || planned || gaps() > 0)) {
        offToday.sort(function (x, y) { return (x.pt - y.pt) || (rnd(x.n, d, 6) - rnd(y.n, d, 6)); });
        for (a = 0; a < offToday.length; a++) {
          var unmet = 0;
          for (i = 0; i < 48; i++) { unmet += Math.max(0, day.req[i] - cov[i]); }
          if (unmet <= 0 || (!day.surge && !planned && gaps() === 0)) { break; }
          ag = offToday[a];
          // one overtime day a week at most: with the two days off planned, six shifts
          if (ag.weekOT >= 1) { continue; }
          if (assign(ag, day, cov, true)) { called[ag.n] = true; ag.weekOT += 1; }
        }
      }
      for (a = 0; a < offToday.length; a++) {
        if (!called[offToday[a].n]) { emit(offToday[a], d, 'FOLGA', null, null, null, null, false); }
      }
    }
  }
}
$$;

-- -----------------------------------------------------------------------------
-- Calls to the support line: the queue the IVR routes them to, and the draws the
-- simulation in 02_world_99 needs. A business customer on a working day reaches the
-- business line in its hours; faults, coverage, equipment and outages go to technical
-- support (24 hours, which also answers anything urgent at night); cancellations to
-- retention in its hours; bills, price complaints and contested bills to billing; the rest
-- to the commercial line. The IVR plays the outage message to callers in an area with a
-- known outage: ~70% hang up after it (est.), and ~12% of bill questions are answered by
-- the IVR (amount, payment reference; est.; APCC: IVR self-service is 7.3% of inbound
-- contacts). Caller patience is exponential around CC_PATIENCE_MEAN_S, redial after a
-- hang-up around CC_RETRY_MEDIAN_MIN, and handling time lognormal around the queue's AHT.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_CARE_CALL AS
WITH c AS (
  SELECT ct.CONTACT_N, ct.CUST_N, ct.CONTACT_TS, ct.REASON, cu.IS_BUSINESS, cal.IS_OFFICE_DAY,
         HOUR(ct.CONTACT_TS) AS H, DATEDIFF(day, (SELECT START_DATE FROM W_PARAM), ct.CONTACT_TS::DATE) AS DAY_IDX,
         ct.REASON IN ('Avaria técnica', 'Cobertura de rede', 'Equipamento', 'Falha de serviço (apagão)', 'Falha de serviço (intempérie)',
                       'Falha de serviço (incêndio)', 'Reclamação: serviço ainda não reposto', 'Perda de serviço móvel - suspeita de SIM swap') AS IS_TECH,
         ct.REASON LIKE 'Falha de serviço%' OR ct.REASON = 'Reclamação: serviço ainda não reposto' OR ct.REASON LIKE 'Perda de serviço%' AS IS_EVENT
  FROM W_CONTACT ct
  JOIN W_CUSTOMER cu ON cu.CUST_N = ct.CUST_N
  JOIN W_CAL cal ON cal.D = ct.CONTACT_TS::DATE
  WHERE ct.CHANNEL = 'Linha de apoio'
), q AS (
  SELECT c.*,
         CASE WHEN c.IS_BUSINESS AND c.IS_OFFICE_DAY AND c.H >= p.BUS_OPEN_H AND c.H < p.BUS_CLOSE_H THEN 'EMPRESAS'
              WHEN c.IS_TECH OR c.H < p.HL_OPEN_H THEN 'TECNICO'
              WHEN c.REASON = 'Pedido de cancelamento' AND c.H >= 9 AND c.H < 21 THEN 'RETENCAO'
              WHEN c.REASON IN ('Dúvida sobre fatura', 'Reclamação de preço', 'Contestação de fatura') THEN 'FATURACAO'
              ELSE 'COMERCIAL' END AS QUEUE_CODE
  FROM c CROSS JOIN W_CARE_PARAM p
)
SELECT q.CONTACT_N, q.CUST_N, q.CONTACT_TS, q.DAY_IDX, q.REASON, q.QUEUE_CODE, qu.QUEUE_K, NOT q.IS_EVENT AS IS_ROUTINE,
       (q.REASON LIKE 'Falha de serviço%' AND SYN_U(q.CONTACT_N, 'ivrout') < 0.70)
         OR (q.REASON = 'Dúvida sobre fatura' AND SYN_U(q.CONTACT_N, 'ivrbill') < 0.12) AS IVR_ONLY,
       ROUND(-LN(1 - SYN_U(q.CONTACT_N, 'patience')) * p.PATIENCE_S) AS PATIENCE_S,
       ROUND(-LN(1 - SYN_U(q.CONTACT_N, 'retry')) * p.RETRY_MEDIAN_MIN * 60 / LN(2)) AS RETRY_S,
       SYN_U(q.CONTACT_N, 'cbaccept') < p.CALLBACK_ACCEPT AS ACCEPTS_CALLBACK,
       -- lognormal with the queue's mean (sigma 0.55)
       GREATEST(60, ROUND(qu.AHT_S * EXP(0.55 * SYN_N(q.CONTACT_N, 'aht') - 0.55 * 0.55 / 2))) AS SERVICE_S
FROM q
CROSS JOIN W_CARE_PARAM p
JOIN W_CARE_QUEUE qu ON qu.CODE = q.QUEUE_CODE;

-- -----------------------------------------------------------------------------
-- Work that is not a phone queue: the human part of chats (from the assistant's first
-- message to the end, ~2.5 chats at once), e-mail replies (within CC_EMAIL_REPLY_TARGET_H,
-- in the team's hours), written complaints and contested-bill decisions (worked when they
-- were answered, 02_world_91 and 02_world_71), and telemarketing calls (in the legal outbound
-- window, more in the early evening when people are home; est.: 6 minutes when the customer
-- takes the offer, 1.5 when not). Callbacks are added by 02_world_99.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_CARE_TASK AS
WITH chat AS (
  SELECT c.CONTACT_N, c.CUST_N, MIN(m.SENT_TS) AS FROM_TS, c.END_TS AS TO_TS, NOT (c.REASON LIKE 'Falha de serviço%' OR c.REASON = 'Reclamação: serviço ainda não reposto' OR c.REASON LIKE 'Perda de serviço%') AS IS_ROUTINE
  FROM W_CHAT c JOIN W_CHAT_MESSAGE m ON m.CONTACT_N = c.CONTACT_N AND m.SPEAKER = 'Assistente'
  WHERE c.OUTCOME = 'ASSISTENTE'
  GROUP BY c.CONTACT_N, c.CUST_N, c.END_TS, c.REASON
), mail AS (
  -- the next moment the team is in, then a lognormal delay (median 2 hours, est.), kept inside
  -- the team's hours on the same day or the next
  SELECT e.CONTACT_N, e.CUST_N, e.CONTACT_TS, NOT (e.REASON LIKE 'Falha de serviço%' OR e.REASON = 'Reclamação: serviço ainda não reposto' OR e.REASON LIKE 'Perda de serviço%') AS IS_ROUTINE,
         IFF(HOUR(e.CONTACT_TS) >= 9 AND HOUR(e.CONTACT_TS) < 22, e.CONTACT_TS,
             DATEADD(hour, 9, IFF(HOUR(e.CONTACT_TS) < 9, e.CONTACT_TS::DATE, DATEADD(day, 1, e.CONTACT_TS::DATE))::TIMESTAMP_NTZ)) AS IN_TS,
         LEAST(p.EMAIL_TARGET_H * 60 - 1, ROUND(120 * EXP(0.8 * SYN_N(e.CONTACT_N, 'mailwait')))) AS WAIT_MIN, p.EMAIL_S
  FROM W_CONTACT e CROSS JOIN W_CARE_PARAM p
  WHERE e.CHANNEL = 'E-mail'
), mail2 AS (
  SELECT m.*, DATEADD(minute, m.WAIT_MIN, m.IN_TS) AS T0 FROM mail m
), tm AS (
  SELECT ROW_NUMBER() OVER (ORDER BY t.CONTACT_DATE, t.CUST_N, t.CAMPAIGN_N) AS TM_N, t.CAMPAIGN_N, t.CUST_N, t.CONTACT_DATE, t.RESPONDED,
         SYN_U2(t.CUST_N, t.CAMPAIGN_N, 'tmhour') AS U
  FROM W_CAMPAIGN_TARGET t WHERE t.CHANNEL = 'Telemarketing'
)
SELECT 'CHAT'::VARCHAR AS TASK_KIND, CONTACT_N AS REF_N, CUST_N, 'DIGITAL'::VARCHAR AS QUEUE_CODE, FROM_TS, TO_TS,
       DATEDIFF(second, FROM_TS, TO_TS) / (SELECT CHAT_CONCURRENCY FROM W_CARE_PARAM) AS WORK_S, IS_ROUTINE
FROM chat
UNION ALL
-- a reply that would land after 22:00 moves to the next morning
SELECT 'EMAIL', CONTACT_N, CUST_N, 'DIGITAL',
       IFF(HOUR(T0) >= 22 OR T0::DATE > IN_TS::DATE, DATEADD(minute, MOD(WAIT_MIN, 600), DATEADD(hour, 9, DATEADD(day, 1, IN_TS::DATE)::TIMESTAMP_NTZ)), T0),
       DATEADD(second, EMAIL_S, IFF(HOUR(T0) >= 22 OR T0::DATE > IN_TS::DATE, DATEADD(minute, MOD(WAIT_MIN, 600), DATEADD(hour, 9, DATEADD(day, 1, IN_TS::DATE)::TIMESTAMP_NTZ)), T0)),
       EMAIL_S, IS_ROUTINE
FROM mail2
UNION ALL
SELECT 'RECLAMACAO', c.COMPLAINT_N, c.CUST_N, 'RECLAMACOES', DATEADD(minute, -p.COMPLAINT_MIN, c.REPLIED_TS), c.REPLIED_TS, p.COMPLAINT_MIN * 60, TRUE
FROM W_COMPLAINT c CROSS JOIN W_CARE_PARAM p WHERE c.REPLIED_TS IS NOT NULL
UNION ALL
-- ~15 minutes to check a contested bill and decide (est.)
SELECT 'DECISAO', d.DISPUTE_N, d.CUST_N, 'BACKOFFICE', DATEADD(minute, -15, d.DECIDED_TS), d.DECIDED_TS, 900, TRUE
FROM W_DISPUTE d WHERE d.DECIDED_TS IS NOT NULL
UNION ALL
-- (REF_N: the campaign contact's own number, CUST_N * 100 + CAMPAIGN_N, as engagement.py loads it)
SELECT 'TELEVENDA', tm.CUST_N * 100 + tm.CAMPAIGN_N, tm.CUST_N, 'OUTBOUND',
       DATEADD(second, FLOOR(SYN_U2(tm.CUST_N, tm.CAMPAIGN_N, 'tmsec') * 1800)::INT,
               DATEADD(minute, 30 * CASE WHEN tm.U < 0.30 THEN 20 + FLOOR(tm.U / 0.30 * 6)          -- 10:00-13:00
                                         WHEN tm.U < 0.60 THEN 28 + FLOOR((tm.U - 0.30) / 0.30 * 8) -- 14:00-18:00
                                         ELSE 36 + FLOOR((tm.U - 0.60) / 0.40 * 7) END,             -- 18:00-21:30
                       tm.CONTACT_DATE::TIMESTAMP_NTZ)),
       NULL, IFF(tm.RESPONDED, 360, 90), TRUE
FROM tm;
UPDATE W_CARE_TASK SET TO_TS = DATEADD(second, WORK_S, FROM_TS) WHERE TO_TS IS NULL;

-- -----------------------------------------------------------------------------
-- Demand per queue and half-hour of every day the queue is open: calls that need an agent
-- (all, and the routine ones without an outage behind them) and minutes of other work.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_CARE_DEMAND AS
WITH g AS (
  SELECT q.QUEUE_K, q.CODE AS QUEUE_CODE, q.KIND, d.D, d.DAY_IDX, k.INDEX AS IV, cal.DOW, cal.IS_HOLIDAY, cal.IS_OFFICE_DAY,
         k.INDEX * 30 >= q.OPEN_MIN AND k.INDEX * 30 < q.CLOSE_MIN AND (NOT q.OFFICE_DAYS_ONLY OR cal.IS_OFFICE_DAY) AS IS_OPEN
  FROM W_CARE_QUEUE q
  CROSS JOIN W_DAY d
  CROSS JOIN TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, 48))) k
  JOIN W_CAL cal ON cal.D = d.D
), v AS (
  SELECT QUEUE_CODE, CONTACT_TS::DATE AS D, HOUR(CONTACT_TS) * 2 + FLOOR(MINUTE(CONTACT_TS) / 30) AS IV,
         COUNT(*) AS N, COUNT_IF(IS_ROUTINE) AS N_ROUTINE
  FROM W_CARE_CALL WHERE NOT IVR_ONLY GROUP BY 1, 2, 3
), w AS (
  -- work minutes, spread evenly over the half-hours each task spans
  SELECT t.QUEUE_CODE, DATEADD(minute, 30 * k.INDEX, t.SLOT0) AS SLOT, t.WORK_S / 60 / t.NSLOT AS MIN_IN_SLOT, t.IS_ROUTINE
  FROM (SELECT t.*, TIME_SLICE(t.FROM_TS, 30, 'MINUTE') AS SLOT0,
               GREATEST(1, CEIL(DATEDIFF(second, TIME_SLICE(t.FROM_TS, 30, 'MINUTE'), t.TO_TS) / 1800))::INT AS NSLOT
        FROM W_CARE_TASK t) t,
       TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, t.NSLOT))) k
), ws AS (
  SELECT QUEUE_CODE, SLOT::DATE AS D, HOUR(SLOT) * 2 + FLOOR(MINUTE(SLOT) / 30) AS IV, SUM((MIN_IN_SLOT)::NUMBER(38,12))::FLOAT AS WORK_MIN,
         SUM((IFF(IS_ROUTINE, MIN_IN_SLOT, 0))::NUMBER(38,12))::FLOAT AS ROUTINE_WORK_MIN
  FROM w GROUP BY 1, 2, 3
)
SELECT g.*, COALESCE(v.N, 0) AS ARRIVALS, COALESCE(v.N_ROUTINE, 0) AS ROUTINE_ARRIVALS, COALESCE(ws.WORK_MIN, 0) AS WORK_MIN,
       COALESCE(ws.ROUTINE_WORK_MIN, 0) AS ROUTINE_WORK_MIN
FROM g
LEFT JOIN v ON v.QUEUE_CODE = g.QUEUE_CODE AND v.D = g.D AND v.IV = g.IV
LEFT JOIN ws ON ws.QUEUE_CODE = g.QUEUE_CODE AND ws.D = g.D AND ws.IV = g.IV;

-- The requirement. Phone queues: the forecast is the average routine load of the same queue,
-- month, kind of day (working day, Saturday, Sunday or holiday) and half-hour; the day after
-- a surge (calls above 1.3 times the forecast), planners add 80% of yesterday's calls at that
-- hour. Erlang C gives the agents for 80% answered within 60 s, plus the in-shift shrinkage
-- (pauses, coaching). Other queues: the work minutes at the target occupancy. At least one
-- agent whenever a queue is open.
CREATE OR REPLACE TABLE W_CARE_REQ AS
WITH dt AS (
  SELECT d.*, CASE WHEN d.IS_HOLIDAY OR d.DOW = 7 THEN 'DOM' WHEN d.DOW = 6 THEN 'SAB' ELSE 'UTIL' END AS DAYTYPE FROM W_CARE_DEMAND d
), f AS (
  SELECT QUEUE_CODE, DATE_TRUNC(month, D) AS M, DAYTYPE, IV, AVG(ROUTINE_ARRIVALS) AS F_CALLS FROM dt GROUP BY 1, 2, 3, 4
), x AS (
  SELECT dt.*, f.F_CALLS,
         SUM(dt.ARRIVALS) OVER (PARTITION BY dt.QUEUE_CODE, dt.D) AS A_DAY,
         SUM(f.F_CALLS) OVER (PARTITION BY dt.QUEUE_CODE, dt.D) AS F_DAY
  FROM dt JOIN f ON f.QUEUE_CODE = dt.QUEUE_CODE AND f.M = DATE_TRUNC(month, dt.D) AND f.DAYTYPE = dt.DAYTYPE AND f.IV = dt.IV
), y AS (
  SELECT x.*, LAG(x.ARRIVALS) OVER (PARTITION BY x.QUEUE_CODE, x.IV ORDER BY x.D) AS A_PREV,
         LAG(x.A_DAY > 1.3 * x.F_DAY AND x.A_DAY > 20) OVER (PARTITION BY x.QUEUE_CODE, x.IV ORDER BY x.D) AS SURGE_PREV
  FROM x
)
SELECT y.QUEUE_K, y.QUEUE_CODE, y.KIND, y.D, y.DAY_IDX, y.IV, y.DOW, y.IS_HOLIDAY, y.IS_OFFICE_DAY, y.IS_OPEN, y.DAYTYPE,
       y.ARRIVALS, y.ROUTINE_ARRIVALS, y.WORK_MIN, y.ROUTINE_WORK_MIN, ROUND(y.F_CALLS, 2) AS FORECAST_CALLS, COALESCE(y.SURGE_PREV, FALSE) AS SURGE,
       IFF(COALESCE(y.SURGE_PREV, FALSE), GREATEST(y.F_CALLS, 0.8 * COALESCE(y.A_PREV, 0)), y.F_CALLS) AS EXPECTED_CALLS,
       CASE WHEN NOT y.IS_OPEN THEN 0
            WHEN y.KIND = 'VOZ' THEN GREATEST(1, CEIL(SYN_ERLANG_AGENTS(EXPECTED_CALLS, q.AHT_S, 1800, p.SL_TARGET, p.MAX_WAIT_S) / (1 - p.SHRINKAGE)))
            ELSE GREATEST(1, CEIL(y.WORK_MIN / 30 / p.OCCUPANCY / (1 - p.SHRINKAGE))) END::INT AS REQ,
       -- the plan without the reaction to surges or the work outages bring, which hiring
       -- follows (storms and outages are not foreseen)
       CASE WHEN NOT y.IS_OPEN THEN 0
            WHEN y.KIND = 'VOZ' THEN GREATEST(1, CEIL(SYN_ERLANG_AGENTS(y.F_CALLS, q.AHT_S, 1800, p.SL_TARGET, p.MAX_WAIT_S) / (1 - p.SHRINKAGE)))
            ELSE GREATEST(1, CEIL(y.ROUTINE_WORK_MIN / 30 / p.OCCUPANCY / (1 - p.SHRINKAGE))) END::INT AS REQ_PLAN
FROM y
JOIN W_CARE_QUEUE q ON q.CODE = y.QUEUE_CODE
CROSS JOIN W_CARE_PARAM p;

-- -----------------------------------------------------------------------------
-- Headcount and agents. Each month a queue needs its required hours on the phones, plus
-- absence and leave, in agents of ~154 hours a month (70% full-time 40 h, 30% part-time
-- 25 h a week). The permanent seats cover the queue's lower months (its 20th percentile);
-- above them, fixed-term agents are hired for the months they are needed (a month earlier,
-- to train). A permanent agent leaves at the turnover rate and the seat is filled two weeks
-- later by a new hire, who trains for ~21 working days and handles calls 30% slower in the
-- first month. One supervisor per 10.7 agents (APCC).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_CARE_HC AS
WITH d AS (
  SELECT QUEUE_CODE, KIND, D, SUM(REQ_PLAN) * 0.5 AS H FROM W_CARE_REQ GROUP BY 1, 2, 3
), mo AS (
  SELECT QUEUE_CODE, DATE_TRUNC(month, D)::DATE AS M, ANY_VALUE(KIND) AS KIND, AVG(H) AS H_DAY FROM d GROUP BY 1, 2
), pk AS (
  -- work known in advance (not calls) is staffed for the month's busiest week: campaign weeks,
  -- the e-mails after an outage
  SELECT QUEUE_CODE, M, MAX(H_DAY) AS H_DAY_PEAK
  FROM (SELECT QUEUE_CODE, DATE_TRUNC(month, D)::DATE AS M, DATE_TRUNC(week, D) AS WK, AVG(H) AS H_DAY FROM d GROUP BY 1, 2, 3)
  GROUP BY 1, 2
)
SELECT mo.QUEUE_CODE, mo.M, IFF(mo.KIND = 'VOZ', mo.H_DAY, pk.H_DAY_PEAK) * DAY(LAST_DAY(mo.M)) AS PRESENT_H,
       CEIL(PRESENT_H / (1 - p.ABSENTEEISM - 22 / 250) / (0.7 * 40 + 0.3 * 25) / (52 / 12))::INT AS HC
FROM mo JOIN pk ON pk.QUEUE_CODE = mo.QUEUE_CODE AND pk.M = mo.M CROSS JOIN W_CARE_PARAM p;

CREATE OR REPLACE TABLE W_CARE_SEAT AS
WITH b AS (
  SELECT QUEUE_CODE, GREATEST(1, FLOOR(PERCENTILE_CONT(0.2) WITHIN GROUP (ORDER BY HC)))::INT AS BASE, MAX(HC) AS PEAK
  FROM W_CARE_HC GROUP BY 1
)
SELECT b.QUEUE_CODE, k.INDEX + 1 AS SEAT_K, k.INDEX + 1 <= b.BASE AS IS_PERMANENT
FROM b, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, b.PEAK))) k;

CREATE OR REPLACE TABLE W_CARE_AGENT AS
WITH p AS (SELECT * FROM W_CARE_PARAM), w AS (SELECT START_DATE, END_DATE FROM W_PARAM),
perm AS (
  -- occupants of a permanent seat: the first was hired before the window (tenure looking back
  -- and forward both exponential at the turnover rate, at most 15 years back); each successor
  -- is hired two weeks after the previous one left
  SELECT s.QUEUE_CODE, s.SEAT_K, j.INDEX AS J, q.QUEUE_K,
         ROUND(-LN(1 - SYN_U2(q.QUEUE_K * 1000 + s.SEAT_K, j.INDEX, 'cctenure')) * 365 / -LN(1 - p.TURNOVER)) AS TENURE_D,
         LEAST(5475, ROUND(-LN(1 - SYN_U2(q.QUEUE_K * 1000 + s.SEAT_K, 0, 'ccback')) * 365 / -LN(1 - p.TURNOVER))) AS BACK_D
  FROM W_CARE_SEAT s JOIN W_CARE_QUEUE q ON q.CODE = s.QUEUE_CODE CROSS JOIN p, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, 8))) j
  WHERE s.IS_PERMANENT
), perm2 AS (
  SELECT pm.*, SUM(pm.TENURE_D) OVER (PARTITION BY pm.QUEUE_CODE, pm.SEAT_K ORDER BY pm.J ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS CUM_D
  FROM perm pm
), perm3 AS (
  SELECT pm.QUEUE_CODE, pm.SEAT_K, pm.J, 'Sem termo'::VARCHAR AS CONTRACT,
         IFF(pm.J = 0, DATEADD(day, -pm.BACK_D, w.START_DATE), DATEADD(day, pm.CUM_D - pm.TENURE_D + 14 * pm.J, w.START_DATE)) AS HIRE_DATE,
         DATEADD(day, pm.CUM_D + 14 * pm.J, w.START_DATE) AS LEAVE_DATE
  FROM perm2 pm CROSS JOIN w
), temp AS (
  -- fixed-term agents for the months above the permanent seats (consecutive months are one contract)
  SELECT s.QUEUE_CODE, s.SEAT_K, h.M, DATEDIFF(month, '2024-01-01', h.M) - ROW_NUMBER() OVER (PARTITION BY s.QUEUE_CODE, s.SEAT_K ORDER BY h.M) AS GRP
  FROM W_CARE_SEAT s JOIN W_CARE_HC h ON h.QUEUE_CODE = s.QUEUE_CODE AND h.HC >= s.SEAT_K
  WHERE NOT s.IS_PERMANENT
), temp2 AS (
  SELECT QUEUE_CODE, SEAT_K, ROW_NUMBER() OVER (PARTITION BY QUEUE_CODE, SEAT_K ORDER BY MIN(M)) - 1 AS J, 'A termo'::VARCHAR AS CONTRACT,
         DATEADD(day, -30, MIN(M)) AS HIRE_DATE, LAST_DAY(MAX(M)) AS LEAVE_DATE
  FROM temp GROUP BY QUEUE_CODE, SEAT_K, GRP
), occ AS (
  SELECT QUEUE_CODE, SEAT_K, J, CONTRACT, HIRE_DATE, LEAVE_DATE, 'AGENTE'::VARCHAR AS ROLE FROM perm3 CROSS JOIN w WHERE HIRE_DATE <= w.END_DATE
  UNION ALL
  SELECT QUEUE_CODE, SEAT_K, J, CONTRACT, HIRE_DATE, LEAVE_DATE, 'AGENTE' FROM temp2
  UNION ALL
  -- supervisors: permanent, one per 10.7 agents of the queue's average headcount, with longer
  -- tenures than agents; they stay through the window (est.)
  SELECT h.QUEUE_CODE, 900 + k.INDEX, 0, 'Sem termo',
         DATEADD(day, -LEAST(5475, ROUND(-LN(1 - SYN_U2(q.QUEUE_K, 900 + k.INDEX, 'ccsupback')) * 730 / -LN(1 - p.TURNOVER))), w.START_DATE),
         NULL, 'SUPERVISOR'
  FROM (SELECT QUEUE_CODE, CEIL(AVG(HC) / (SELECT AGENTS_PER_SUPERVISOR FROM W_CARE_PARAM))::INT AS N FROM W_CARE_HC GROUP BY 1) h
  JOIN W_CARE_QUEUE q ON q.CODE = h.QUEUE_CODE CROSS JOIN p CROSS JOIN w, TABLE(FLATTEN(ARRAY_GENERATE_RANGE(0, h.N))) k
)
SELECT ROW_NUMBER() OVER (ORDER BY q.QUEUE_K, o.ROLE DESC, o.SEAT_K, o.J) AS AGENT_N, o.QUEUE_CODE, q.QUEUE_K, q.EMPLOYER, o.ROLE, o.CONTRACT,
       o.SEAT_K, o.J,
       -- the outsourcer's agents work in Porto (60%) or Covilhã (est.)
       CASE WHEN q.EMPLOYER = 'SNOWTELCO' THEN 1 WHEN SYN_U2(q.QUEUE_K, o.SEAT_K, 'ccsite') < 0.6 THEN 2 ELSE 3 END AS SITE_K,
       o.HIRE_DATE, IFF(o.LEAVE_DATE > (SELECT END_DATE FROM W_PARAM), NULL, o.LEAVE_DATE) AS LEAVE_DATE,
       -- new hires train ~21 working days (APCC) before taking calls
       DATEADD(day, CEIL(p.TRAINING_WD * 7 / 5), o.HIRE_DATE) AS TRAINED_FROM,
       o.ROLE = 'AGENTE' AND SYN_U2(q.QUEUE_K * 1000 + o.SEAT_K, o.J, 'ccpt') < p.PART_TIME AS IS_PART_TIME
FROM occ o JOIN W_CARE_QUEUE q ON q.CODE = o.QUEUE_CODE CROSS JOIN p;

-- People: ~70% women (est.), born 1978-2005 (younger more often; supervisors ~7 years older)
-- and hired at 19 or older; names from the national lists; SnowTelco staff numbers SNW-, the
-- outsourcer's ATC-.
CREATE OR REPLACE TABLE W_CARE_AGENT AS
SELECT a.*,
       IFF(SYN_U(a.AGENT_N, 'ccgender') < 0.70, 'F', 'M')::VARCHAR AS GENDER,
       LEAST(DATEADD(year, -19, a.HIRE_DATE),
             DATEADD(day, -FLOOR(7300 + 7300 * POWER(SYN_U(a.AGENT_N, 'ccborn'), 1.6) + IFF(a.ROLE = 'SUPERVISOR', 2500, 0))::INT, '2025-01-01'::DATE)) AS BIRTH_DATE,
       IFF(a.EMPLOYER = 'SNOWTELCO', 'SNW-', 'ATC-') || LPAD(a.AGENT_N::VARCHAR, 5, '0') AS STAFF_NO
FROM W_CARE_AGENT a;

CREATE OR REPLACE TABLE W_CARE_AGENT_NAME AS
WITH d AS (SELECT MIN(BIRTH_DECADE) AS LO, MAX(BIRTH_DECADE) AS HI FROM REF_FIRST_NAME),
t AS (SELECT a.*, LEAST(d.HI, GREATEST(d.LO, FLOOR(YEAR(a.BIRTH_DATE) / 10) * 10)) AS DEC_KEY, 810000000 + a.AGENT_N AS NAME_KEY FROM W_CARE_AGENT a, d)
SELECT t.AGENT_N, g1.ITEM AS GIVEN1, s1.ITEM AS FAMILY_MOTHER, s2.ITEM AS FAMILY_FATHER
FROM t
JOIN W_PICK g1 ON g1.LIST = 'FN_' || t.GENDER || '_' || t.DEC_KEY AND g1.B = SYN_B(t.NAME_KEY, 'given1')
JOIN W_PICK s1 ON s1.LIST = 'SURNAME' AND s1.B = SYN_B(t.NAME_KEY, 'mother')
JOIN W_PICK s2 ON s2.LIST = 'SURNAME' AND s2.B = SYN_B(t.NAME_KEY, 'father');

-- -----------------------------------------------------------------------------
-- The roster (SYN_CARE_ROSTER above), queue by queue. Supervisors work office days
-- 09:00-18:00 with an hour's lunch, three weeks off in summer.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_CARE_SHIFT AS
WITH w AS (SELECT START_DATE FROM W_PARAM), p AS (SELECT * FROM W_CARE_PARAM),
input AS (
  SELECT q.QUEUE_K, 0 AS ORD, 'C' AS KIND,
         OBJECT_CONSTRUCT('q', q.QUEUE_K, 'open', q.OPEN_MIN, 'close', q.CLOSE_MIN, 'officeOnly', q.OFFICE_DAYS_ONLY, 'planned', q.KIND <> 'VOZ',
                          'abs', p.ABSENTEEISM, 'rest', p.LAB_REST_H * 60, 'meal', p.LAB_MEAL_MIN,
                          'ftSpan', p.LAB_DAY_H * 60 + p.LAB_MEAL_MIN, 'ptSpan', 300,
                          'years', ARRAY_CONSTRUCT(DATEDIFF(day, w.START_DATE, '2024-01-01'), DATEDIFF(day, w.START_DATE, '2025-01-01'),
                                                   DATEDIFF(day, w.START_DATE, '2026-01-01'))) AS P
  FROM W_CARE_QUEUE q CROSS JOIN p CROSS JOIN w
  UNION ALL
  SELECT a.QUEUE_K, 1, 'A',
         OBJECT_CONSTRUCT('n', a.AGENT_N, 'hire', DATEDIFF(day, w.START_DATE, a.HIRE_DATE), 'trained', DATEDIFF(day, w.START_DATE, a.TRAINED_FROM),
                          'leave', DATEDIFF(day, w.START_DATE, a.LEAVE_DATE), 'pt', IFF(a.IS_PART_TIME, 1, 0))
  FROM W_CARE_AGENT a CROSS JOIN w WHERE a.ROLE = 'AGENTE'
  UNION ALL
  SELECT r.QUEUE_K, 2 + r.DAY_IDX, 'D',
         OBJECT_CONSTRUCT('d', r.DAY_IDX, 'dow', ANY_VALUE(r.DOW), 'office', ANY_VALUE(r.IS_OFFICE_DAY), 'surge', BOOLOR_AGG(r.SURGE),
                          'req', ARRAY_AGG(r.REQ) WITHIN GROUP (ORDER BY r.IV))
  FROM W_CARE_REQ r GROUP BY r.QUEUE_K, r.DAY_IDX
), r AS (
  SELECT x.* FROM input i, TABLE(SYN_CARE_ROSTER(i.KIND::VARCHAR, i.P::VARIANT) OVER (PARTITION BY i.QUEUE_K ORDER BY i.ORD)) x
)
SELECT r.QUEUE_K::INT AS QUEUE_K, r.AGENT_N::INT AS AGENT_N, DATEADD(day, r.DAY_IDX, w.START_DATE) AS D, r.DAY_IDX::INT AS DAY_IDX, r.STATUS,
       IFF(r.START_MIN IS NULL, NULL, DATEADD(minute, r.START_MIN, DATEADD(day, r.DAY_IDX, w.START_DATE)::TIMESTAMP_NTZ)) AS SHIFT_FROM,
       IFF(r.END_MIN IS NULL, NULL, DATEADD(minute, r.END_MIN, DATEADD(day, r.DAY_IDX, w.START_DATE)::TIMESTAMP_NTZ)) AS SHIFT_TO,
       IFF(r.BREAK_FROM_MIN IS NULL, NULL, DATEADD(minute, r.BREAK_FROM_MIN, DATEADD(day, r.DAY_IDX, w.START_DATE)::TIMESTAMP_NTZ)) AS BREAK_FROM,
       IFF(r.BREAK_TO_MIN IS NULL, NULL, DATEADD(minute, r.BREAK_TO_MIN, DATEADD(day, r.DAY_IDX, w.START_DATE)::TIMESTAMP_NTZ)) AS BREAK_TO,
       r.OVERTIME
FROM r CROSS JOIN w
WHERE r.DAY_IDX BETWEEN 0 AND (SELECT DATEDIFF(day, START_DATE, END_DATE) FROM W_PARAM)
UNION ALL
SELECT a.QUEUE_K, a.AGENT_N, d.D, d.DAY_IDX,
       CASE WHEN NOT cal.IS_OFFICE_DAY THEN 'FOLGA'
            WHEN DAYOFYEAR(d.D) BETWEEN 196 + MOD(a.AGENT_N, 3) * 7 AND 216 + MOD(a.AGENT_N, 3) * 7 THEN 'FERIAS' ELSE 'TURNO' END,
       IFF(cal.IS_OFFICE_DAY AND NOT DAYOFYEAR(d.D) BETWEEN 196 + MOD(a.AGENT_N, 3) * 7 AND 216 + MOD(a.AGENT_N, 3) * 7, DATEADD(hour, 9, d.D::TIMESTAMP_NTZ), NULL),
       IFF(cal.IS_OFFICE_DAY AND NOT DAYOFYEAR(d.D) BETWEEN 196 + MOD(a.AGENT_N, 3) * 7 AND 216 + MOD(a.AGENT_N, 3) * 7, DATEADD(hour, 18, d.D::TIMESTAMP_NTZ), NULL),
       IFF(cal.IS_OFFICE_DAY AND NOT DAYOFYEAR(d.D) BETWEEN 196 + MOD(a.AGENT_N, 3) * 7 AND 216 + MOD(a.AGENT_N, 3) * 7, DATEADD(hour, 13, d.D::TIMESTAMP_NTZ), NULL),
       IFF(cal.IS_OFFICE_DAY AND NOT DAYOFYEAR(d.D) BETWEEN 196 + MOD(a.AGENT_N, 3) * 7 AND 216 + MOD(a.AGENT_N, 3) * 7, DATEADD(hour, 14, d.D::TIMESTAMP_NTZ), NULL),
       FALSE
FROM W_CARE_AGENT a
JOIN W_DAY d ON d.D >= a.HIRE_DATE AND d.D <= COALESCE(a.LEAVE_DATE, '9999-12-31')
JOIN W_CAL cal ON cal.D = d.D
WHERE a.ROLE = 'SUPERVISOR';

-- Agents on the phones per queue and half-hour (on shift, not on their meal break), to set
-- against the requirement.
CREATE OR REPLACE TABLE W_CARE_COVERAGE AS
SELECT r.QUEUE_K, r.QUEUE_CODE, r.D, r.IV, r.REQ, COUNT(s.AGENT_N) AS ON_SHIFT
FROM W_CARE_REQ r
LEFT JOIN W_CARE_SHIFT s ON s.QUEUE_K = r.QUEUE_K AND s.D = r.D AND s.STATUS = 'TURNO'
     AND s.AGENT_N IN (SELECT AGENT_N FROM W_CARE_AGENT WHERE ROLE = 'AGENTE')
     AND DATEADD(minute, 30 * r.IV, r.D::TIMESTAMP_NTZ) >= s.SHIFT_FROM AND DATEADD(minute, 30 * r.IV, r.D::TIMESTAMP_NTZ) < s.SHIFT_TO
     AND NOT (s.BREAK_FROM IS NOT NULL AND DATEADD(minute, 30 * r.IV, r.D::TIMESTAMP_NTZ) >= s.BREAK_FROM
              AND DATEADD(minute, 30 * r.IV, r.D::TIMESTAMP_NTZ) < s.BREAK_TO)
GROUP BY r.QUEUE_K, r.QUEUE_CODE, r.D, r.IV, r.REQ;

-- -----------------------------------------------------------------------------
-- Pay of SnowTelco's own staff, month by month: base pay at the telecom contact-centre
-- level (APCC 2024; 2025 as estimated; 2026 grown with the minimum wage, never below it),
-- 10% more for supervisors' and in-house agents' seniority (est.), pro rata for part-time;
-- the night premium (25% of the hourly rate for hours between 22:00 and 07:00); the meal
-- allowance per day worked; the holiday subsidy in June and the Christmas subsidy in
-- November (14 payments a year). The outsourcer bills SnowTelco per hour worked on its
-- shifts, at its loaded cost (base pay over 14 months, meal allowance and the employer's
-- 23.75% social security) plus its markup, never below the public-sector price found
-- (CC_BPO_PRICE_EUR_HOUR); supervisors' hours are billed 25% higher (est.).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_CARE_PAY AS
WITH p AS (SELECT * FROM W_CARE_PARAM),
base AS (
  SELECT a.AGENT_N, m.MONTH_START, a.ROLE, a.IS_PART_TIME,
         GREATEST(DECODE(YEAR(m.MONTH_START), 2024, p.MIN_WAGE_2024, 2025, p.MIN_WAGE_2025, p.MIN_WAGE_2026),
                  IFF(a.ROLE = 'SUPERVISOR', p.SUPERVISOR_PAY_2024, p.AGENT_PAY_2024)
                  * DECODE(YEAR(m.MONTH_START), 2024, 1, 2025, p.AGENT_PAY_2025 / p.AGENT_PAY_2024,
                           p.AGENT_PAY_2025 / p.AGENT_PAY_2024 * p.MIN_WAGE_2026 / p.MIN_WAGE_2025) * 1.10)
           * IFF(a.IS_PART_TIME, 25 / 40, 1) AS BASE_FULL,
         p.MEAL_ALLOWANCE_2024 * POWER(1.04, YEAR(m.MONTH_START) - 2024) AS MEAL_DAY, p.NIGHT_PREMIUM,
         a.HIRE_DATE, a.LEAVE_DATE, m.DAYS_IN_MONTH
  FROM W_CARE_AGENT a CROSS JOIN p
  JOIN W_MONTH m ON m.MONTH_START >= DATE_TRUNC(month, a.HIRE_DATE) AND m.MONTH_START <= COALESCE(a.LEAVE_DATE, '9999-12-31')
  WHERE a.EMPLOYER = 'SNOWTELCO'
), worked AS (
  SELECT s.AGENT_N, DATE_TRUNC(month, s.D) AS MONTH_START, COUNT_IF(s.STATUS IN ('TURNO', 'FORMACAO')) AS DAYS_WORKED,
         SUM(IFF(s.STATUS = 'TURNO',
                 GREATEST(0, DATEDIFF(minute, GREATEST(s.SHIFT_FROM, DATEADD(hour, 22, s.D::TIMESTAMP_NTZ)), s.SHIFT_TO))
                 + GREATEST(0, DATEDIFF(minute, s.SHIFT_FROM, LEAST(s.SHIFT_TO, DATEADD(hour, 7, s.D::TIMESTAMP_NTZ)))), 0)) / 60 AS NIGHT_H
  FROM W_CARE_SHIFT s GROUP BY 1, 2
)
SELECT b.AGENT_N, b.MONTH_START,
       -- prorated in the months the agent joined or left
       ROUND(b.BASE_FULL * (DATEDIFF(day, GREATEST(b.HIRE_DATE, b.MONTH_START), LEAST(COALESCE(b.LEAVE_DATE, LAST_DAY(b.MONTH_START)), LAST_DAY(b.MONTH_START))) + 1)
             / b.DAYS_IN_MONTH, 2) AS BASE_PAY,
       ROUND(COALESCE(w.NIGHT_H, 0) * b.BASE_FULL * 12 / (52 * IFF(b.IS_PART_TIME, 25, 40)) * b.NIGHT_PREMIUM, 2) AS NIGHT_PAY,
       ROUND(COALESCE(w.DAYS_WORKED, 0) * b.MEAL_DAY, 2) AS MEAL_PAY,
       IFF(MONTH(b.MONTH_START) IN (6, 11), BASE_PAY, 0) AS SUBSIDY_PAY,
       IFF(MONTH(b.MONTH_START) = 6, 'Subsídio de férias', IFF(MONTH(b.MONTH_START) = 11, 'Subsídio de Natal', NULL)) AS SUBSIDY_NAME
FROM base b LEFT JOIN worked w ON w.AGENT_N = b.AGENT_N AND w.MONTH_START = b.MONTH_START
WHERE b.MONTH_START <= (SELECT DATE_TRUNC(month, END_DATE) FROM W_PARAM);

CREATE OR REPLACE TABLE W_CARE_BPO_INVOICE AS
WITH p AS (SELECT * FROM W_CARE_PARAM),
h AS (
  SELECT DATE_TRUNC(month, s.D)::DATE AS MONTH_START, a.SITE_K, a.ROLE,
         SUM(DATEDIFF(minute, s.SHIFT_FROM, s.SHIFT_TO) - COALESCE(DATEDIFF(minute, s.BREAK_FROM, s.BREAK_TO), 0)) / 60 AS HOURS
  FROM W_CARE_SHIFT s JOIN W_CARE_AGENT a ON a.AGENT_N = s.AGENT_N
  WHERE a.EMPLOYER = 'BPO' AND s.STATUS IN ('TURNO', 'FORMACAO')
  GROUP BY 1, 2, 3
), rate AS (
  -- the outsourcer's loaded cost of an agent hour, plus its markup
  SELECT y.Y, GREATEST(p.BPO_PRICE_FLOOR,
                       ((DECODE(y.Y, 2024, p.AGENT_PAY_2024, 2025, p.AGENT_PAY_2025, p.AGENT_PAY_2025 * p.MIN_WAGE_2026 / p.MIN_WAGE_2025) * p.PAY_MONTHS)
                        * (1 + p.EMPLOYER_SS) + p.MEAL_ALLOWANCE_2024 * POWER(1.04, y.Y - 2024) * 230) / (40 * 52) * (1 + p.BPO_MARKUP)) AS EUR_HOUR
  FROM (SELECT column1 AS Y FROM VALUES (2024), (2025), (2026)) y CROSS JOIN p
)
SELECT ROW_NUMBER() OVER (ORDER BY h.MONTH_START, h.SITE_K, h.ROLE) AS INVOICE_LINE_N, h.MONTH_START, h.SITE_K, h.ROLE, ROUND(h.HOURS, 1) AS HOURS,
       ROUND(r.EUR_HOUR * IFF(h.ROLE = 'SUPERVISOR', 1.25, 1), 2) AS EUR_HOUR,
       ROUND(h.HOURS * r.EUR_HOUR * IFF(h.ROLE = 'SUPERVISOR', 1.25, 1), 2) AS AMOUNT_NET
FROM h JOIN rate r ON r.Y = YEAR(h.MONTH_START)
WHERE h.MONTH_START <= (SELECT DATE_TRUNC(month, END_DATE) FROM W_PARAM);

-- Checks: the roster keeps the labour rules (no shift over 9 hours with its break, 11 hours'
-- rest between shifts, at most six shifts in a calendar week), every agent-day has one status,
-- every routed call and task has an open queue, no pay below the minimum wage.
SELECT IFF((SELECT COUNT(*) FROM W_CARE_SHIFT WHERE STATUS = 'TURNO' AND DATEDIFF(minute, SHIFT_FROM, SHIFT_TO) > 540) > 0
             OR (SELECT COUNT(*) FROM (SELECT AGENT_N, SHIFT_FROM, LAG(SHIFT_TO) OVER (PARTITION BY AGENT_N ORDER BY SHIFT_FROM) AS PREV_TO
                                       FROM W_CARE_SHIFT WHERE STATUS IN ('TURNO', 'FORMACAO'))
                 WHERE DATEDIFF(minute, PREV_TO, SHIFT_FROM) < (SELECT LAB_REST_H * 60 FROM W_CARE_PARAM)) > 0
             OR (SELECT COUNT(*) FROM (SELECT AGENT_N, DATE_TRUNC(week, D) AS WK, COUNT_IF(STATUS = 'TURNO') AS N FROM W_CARE_SHIFT GROUP BY 1, 2) WHERE N > 6) > 0
             OR (SELECT COUNT(*) - COUNT(DISTINCT AGENT_N || '-' || D) FROM W_CARE_SHIFT) > 0
             OR (SELECT COUNT(*) FROM W_CARE_CALL c JOIN W_CARE_REQ r ON r.QUEUE_CODE = c.QUEUE_CODE AND r.D = c.CONTACT_TS::DATE
                   AND r.IV = HOUR(c.CONTACT_TS) * 2 + FLOOR(MINUTE(c.CONTACT_TS) / 30) WHERE NOT r.IS_OPEN AND NOT c.IVR_ONLY) > 0
             OR (SELECT COUNT(*) FROM W_CARE_PAY pa JOIN W_CARE_AGENT a ON a.AGENT_N = pa.AGENT_N CROSS JOIN W_CARE_PARAM p
                 WHERE NOT a.IS_PART_TIME AND pa.BASE_PAY > 0 AND pa.MONTH_START > DATE_TRUNC(month, a.HIRE_DATE)
                   AND (a.LEAVE_DATE IS NULL OR pa.MONTH_START < DATE_TRUNC(month, a.LEAVE_DATE))
                   AND pa.BASE_PAY < DECODE(YEAR(pa.MONTH_START), 2024, p.MIN_WAGE_2024, 2025, p.MIN_WAGE_2025, p.MIN_WAGE_2026) - 0.01) > 0,
           'CHECK FAILED (care staff): a shift over 9 hours, less than 11 hours'' rest, more than six shifts in a week, an agent-day twice, '
             || 'a call routed to a closed queue, or pay below the minimum wage',
           'care staff OK: ' || (SELECT COUNT_IF(ROLE = 'AGENTE') FROM W_CARE_AGENT) || ' agents and ' || (SELECT COUNT_IF(ROLE = 'SUPERVISOR') FROM W_CARE_AGENT)
             || ' supervisors (' || (SELECT COUNT_IF(EMPLOYER = 'BPO') FROM W_CARE_AGENT) || ' at the outsourcer), '
             || (SELECT COUNT(*) FROM W_CARE_AGENT WHERE LEAVE_DATE IS NULL AND ROLE = 'AGENTE') || ' agents at the end; '
             || COUNT_IF(STATUS = 'TURNO') || ' shifts (' || COUNT_IF(OVERTIME) || ' overtime), ' || COUNT_IF(STATUS = 'AUSENCIA') || ' absence days ('
             || ROUND(100 * COUNT_IF(STATUS = 'AUSENCIA') / NULLIF(COUNT_IF(STATUS IN ('TURNO', 'AUSENCIA')), 0), 1) || '%); '
             || (SELECT COUNT(*) FROM W_CARE_CALL) || ' calls routed (' || (SELECT COUNT_IF(IVR_ONLY) FROM W_CARE_CALL) || ' answered by the IVR), '
             || (SELECT COUNT(*) FROM W_CARE_TASK) || ' other tasks; required vs rostered agent-hours '
             || (SELECT ROUND(SUM(REQ) / 2) || ' / ' || ROUND(SUM(ON_SHIFT) / 2) FROM W_CARE_COVERAGE))
FROM W_CARE_SHIFT;
