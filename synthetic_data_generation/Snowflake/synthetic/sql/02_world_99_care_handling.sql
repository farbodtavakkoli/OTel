-- =============================================================================
-- SnowTelco world model, part 9i: handling the care contacts. Every call to the support
-- line meets the queue 02_world_98 routed it to and the agents rostered there: a
-- first-come-first-served simulation with the caller's patience (a caller who waits too
-- long hangs up and redials, at most three times), and the callback DL 134/2009 requires
-- when the wait would pass 60 seconds (offered by the IVR, served in the agents' idle time
-- within two working days and the 09:00-22:00 outbound window; the IVR stops offering it
-- when the queue's callback backlog is full). Chats, e-mails, written complaints,
-- contested-bill decisions and telemarketing calls go to an agent on shift. The result:
-- each care contact's real start and end, its handler and its outcome, first-contact
-- resolution, the queues' half-hour and daily KPIs and the agents' months.
-- =============================================================================
USE SCHEMA SID_RAW.SYNTH;

-- The queue simulation. Input per queue, in order: the configuration; then day by day the
-- agents' shifts ('S'), the callbacks chats asked for ('R') and the calls ('X') by arrival.
-- Times are seconds from the day's midnight. Output: every attempt and callback.
CREATE OR REPLACE FUNCTION SYN_CARE_QUEUE_SIM(KIND VARCHAR, P VARIANT)
RETURNS TABLE (QUEUE_K FLOAT, CONTACT_N FLOAT, ATTEMPT_K FLOAT, OUTCOME VARCHAR, DAY_IDX FLOAT, T_ARRIVE FLOAT, T_START FLOAT,
               T_END FLOAT, AGENT_N FLOAT, WAIT_S FLOAT)
LANGUAGE JAVASCRIPT AS $$
{
  initialize: function (argumentInfo, context) {
    var self = this;
    self.cfg = null; self.day = null; self.oi = 0; self.dueDone = false; self.agents = []; self.retries = []; self.cbs = [];
    self.rnd = function (a, b, c) {
      var v = [a | 0, b | 0, c | 0], h = 2166136261 | 0;
      for (var i = 0; i < 3; i++) {
        h = Math.imul(h ^ (v[i] & 0xffff), 16777619);
        h = Math.imul(h ^ ((v[i] >>> 16) & 0xffff), 16777619);
      }
      h ^= h >>> 13; h = Math.imul(h, 0x5bd1e995); h ^= h >>> 15;
      return (h >>> 0) / 4294967296;
    };
    self.emit = function (rw, c, k, outcome, d, ta, ts, te, agent, wait) {
      rw.writeRow({QUEUE_K: self.cfg.q, CONTACT_N: c, ATTEMPT_K: k, OUTCOME: outcome, DAY_IDX: d, T_ARRIVE: ta, T_START: ts,
                   T_END: te, AGENT_N: agent, WAIT_S: wait});
    };
    // a call (or a redial) reaches the queue
    self.handle = function (call, rw) {
      var cfg = self.cfg, agents = self.agents, best = -1, bestS = Infinity, i, ag, s;
      for (i = 0; i < agents.length; i++) {
        ag = agents[i];
        s = Math.max(call.t, ag.free, ag.s);
        if (ag.bf !== null && s >= ag.bf && s < ag.bt) { s = ag.bt; }
        if (s > ag.e - 120) { continue; }
        if (s < bestS) { bestS = s; best = i; }
      }
      if (best < 0) {
        // nobody will answer before the line closes: the IVR offers a callback, or the caller
        // hears the closing message
        if (call.cb && call.k === 1 && self.cbs.length < cfg.cbCap) {
          self.cbs.push({c: call.c, t: call.t + 45, d: self.day, x: call.x, oi: self.oi});
          self.emit(rw, call.c, call.k, 'PEDIDO_RETORNO', self.day, call.t, null, call.t + 45, null, 45);
        } else {
          self.emit(rw, call.c, call.k, 'ENCERRADA', self.day, call.t, null, call.t + 45, null, 45);
        }
        return;
      }
      var wait = bestS - call.t;
      if (wait > cfg.maxWait && call.k === 1 && call.cb && self.cbs.length < cfg.cbCap) {
        // the IVR offers a callback and the caller takes it
        self.cbs.push({c: call.c, t: call.t + 45, d: self.day, x: call.x, oi: self.oi});
        self.emit(rw, call.c, call.k, 'PEDIDO_RETORNO', self.day, call.t, null, call.t + 45, null, 45);
        return;
      }
      if (wait > call.p) {
        if (call.k < 3) {
          self.emit(rw, call.c, call.k, 'ABANDONADA', self.day, call.t, null, call.t + call.p, null, call.p);
          var u = self.rnd(call.c % 1000000007, call.k, 41);
          var r = {c: call.c, t: call.t + call.p + call.r * (0.5 + u), p: call.p * (0.6 + 0.8 * self.rnd(call.c % 1000000007, call.k, 43)),
                   x: call.x, cb: call.cb, r: call.r, k: call.k + 1};
          var lo = 0, hi = self.retries.length;
          while (lo < hi) { var mid = (lo + hi) >> 1; if (self.retries[mid].t <= r.t) { lo = mid + 1; } else { hi = mid; } }
          self.retries.splice(lo, 0, r);
        } else {
          // the third time the caller hangs up for good
          self.emit(rw, call.c, call.k, 'DESISTIU', self.day, call.t, null, call.t + call.p, null, call.p);
        }
        return;
      }
      ag = agents[best];
      var end = bestS + call.x * ag.f;
      // after each call the agent is not ready for a while (pauses, coaching: the in-shift
      // shrinkage the requirement allowed for)
      var nr = (end - bestS) * cfg.shrink / (1 - cfg.shrink);
      ag.free = end + nr; ag.busy.push([bestS, end + nr]);
      self.emit(rw, call.c, call.k, 'ATENDIDA', self.day, call.t, bestS, end, ag.n, wait);
    };
    // callbacks that would pass the two working days are made first thing on their last day
    self.serveDue = function (rw) {
      var cfg = self.cfg, keep = [], i, j, s, ag;
      for (j = 0; j < self.cbs.length; j++) {
        var cb = self.cbs[j];
        if (self.oi - cb.oi < cfg.cbWd) { keep.push(cb); continue; }
        var best = -1, bestS = Infinity;
        for (i = 0; i < self.agents.length; i++) {
          ag = self.agents[i];
          s = Math.max(ag.free, ag.s, cfg.outFrom);
          if (ag.bf !== null && s >= ag.bf && s < ag.bt) { s = ag.bt; }
          if (s + cb.x * ag.f > Math.min(ag.e, cfg.outTo)) { continue; }
          if (s < bestS) { bestS = s; best = i; }
        }
        if (best < 0) { keep.push(cb); continue; }
        ag = self.agents[best];
        var end = bestS + cb.x * ag.f, nr = (end - bestS) * cfg.shrink / (1 - cfg.shrink);
        ag.free = end + nr; ag.busy.push([bestS, end + nr]);
        self.emit(rw, cb.c, 9, 'RETORNO', self.day, bestS, bestS, end, ag.n, null);
      }
      self.cbs = keep;
    };
    self.flushRetries = function (t, rw) {
      while (self.retries.length > 0 && self.retries[0].t <= t) { self.handle(self.retries.shift(), rw); }
    };
    // end of a day: the redials still pending, then the callbacks in the agents' idle time
    self.endDay = function (rw) {
      var cfg = self.cfg, agents = self.agents, i, j, g;
      self.flushRetries(Infinity, rw);
      var gaps = [];
      for (i = 0; i < agents.length; i++) {
        var ag = agents[i], busy = ag.busy.slice().sort(function (x, y) { return x[0] - y[0]; });
        var w0 = Math.max(ag.s, cfg.outFrom), w1 = Math.min(ag.e - 120, cfg.outTo);
        var segs = ag.bf !== null ? [[w0, Math.min(w1, ag.bf)], [Math.max(w0, ag.bt), w1]] : [[w0, w1]];
        for (j = 0; j < segs.length; j++) {
          var cur = segs[j][0], stop = segs[j][1];
          for (var b = 0; b < busy.length && cur < stop; b++) {
            if (busy[b][1] <= cur) { continue; }
            if (busy[b][0] > cur) { gaps.push({a: i, s: cur, e: Math.min(busy[b][0], stop)}); }
            cur = Math.max(cur, busy[b][1]);
          }
          if (cur < stop) { gaps.push({a: i, s: cur, e: stop}); }
        }
      }
      var left = [];
      for (j = 0; j < self.cbs.length; j++) {
        var cb = self.cbs[j], earliest = cb.d === self.day ? cb.t + 900 : 0, bestG = -1, bestS = Infinity;
        for (g = 0; g < gaps.length; g++) {
          var s0 = Math.max(gaps[g].s, earliest), dur = cb.x * agents[gaps[g].a].f;
          if (s0 + dur <= gaps[g].e && s0 < bestS) { bestS = s0; bestG = g; }
        }
        if (bestG < 0) { left.push(cb); continue; }
        var gp = gaps[bestG], ag2 = agents[gp.a], end2 = bestS + cb.x * ag2.f;
        self.emit(rw, cb.c, 9, 'RETORNO', self.day, bestS, bestS, end2, ag2.n, null);
        // the rest of the gap stays free
        gaps.push({a: gp.a, s: end2, e: gp.e});
        gp.e = bestS;
      }
      self.cbs = left;
    };
  },
  processRow: function (row, rowWriter, context) {
    var self = this, p = row.P;
    if (row.KIND === 'C') { self.cfg = p; return; }
    if (self.day === null || p.d !== self.day) {
      if (self.day !== null) { self.endDay(rowWriter); }
      self.day = p.d; self.agents = []; self.retries = []; self.dueDone = false;
    }
    if (p.oi !== undefined) { self.oi = p.oi; }
    if (row.KIND === 'S') {
      self.agents.push({n: p.n, s: p.s, e: p.e, bf: (p.bf === undefined ? null : p.bf), bt: (p.bt === undefined ? null : p.bt), f: p.f, free: p.s, busy: []});
    } else if (row.KIND === 'R') {
      // a chat asked for a callback (attempt 0, to tell it from the IVR's)
      if (!self.dueDone) { self.serveDue(rowWriter); self.dueDone = true; }
      self.cbs.push({c: p.c, t: p.t, d: p.d, x: p.x, oi: p.oi});
      self.emit(rowWriter, p.c, 0, 'PEDIDO_RETORNO', p.d, p.t, null, p.t, null, null);
    } else {
      if (!self.dueDone) { self.serveDue(rowWriter); self.dueDone = true; }
      self.flushRetries(p.t, rowWriter);
      self.handle({c: p.c, t: p.t, p: p.p, x: p.x, cb: p.cb, r: p.r, k: 1}, rowWriter);
    }
  },
  finalize: function (rowWriter, context) {
    var self = this;
    if (self.day !== null) { self.endDay(rowWriter); }
    for (var j = 0; j < self.cbs.length; j++) {
      self.emit(rowWriter, self.cbs[j].c, 9, 'RETORNO_PENDENTE', self.cbs[j].d, self.cbs[j].t, null, null, null, null);
    }
  }
}
$$;

-- Other work to agents. Fixed-time work (chats, complaints, decisions) goes to the agent on
-- shift at its start with the fewest of that kind under way (three chats or open cases at
-- once), or, outside every shift, to the agent whose shift that day is nearest; the team's
-- supervisor takes it only when no agent works that day. E-mail replies and telemarketing
-- calls wait for an agent to be free (from their planned time on), so they can start later;
-- e-mails nobody can answer that day are answered first thing on the next.
CREATE OR REPLACE FUNCTION SYN_CARE_ASSIGN(KIND VARCHAR, P VARIANT)
RETURNS TABLE (QUEUE_K FLOAT, TASK_KIND VARCHAR, REF_N FLOAT, AGENT_N FLOAT, ON_SHIFT BOOLEAN, DAY_IDX FLOAT, T_START FLOAT, T_END FLOAT)
LANGUAGE JAVASCRIPT AS $$
{
  initialize: function (argumentInfo, context) { this.cfg = null; this.day = null; this.agents = []; this.pending = []; this.flushed = false; },
  processRow: function (row, rowWriter, context) {
    var p = row.P, cfg, i, k, ag;
    if (row.KIND === 'C') { this.cfg = p; return; }
    cfg = this.cfg;
    if (this.day === null || p.d !== this.day) { this.day = p.d; this.agents = []; this.flushed = false; }
    if (row.KIND === 'S') {
      this.agents.push({n: p.n, s: p.s, e: p.e, bf: (p.bf === undefined ? null : p.bf), bt: (p.bt === undefined ? null : p.bt),
                        sup: p.sup === 1, free: {}, ends: {}});
      return;
    }
    // e-mails left from earlier days are answered first, in the day's first free time
    if (!this.flushed) {
      this.flushed = true;
      var still = [];
      for (var q = 0; q < this.pending.length; q++) {
        var e = this.pending[q], bi = -1, bs = Infinity;
        for (i = 0; i < this.agents.length; i++) {
          ag = this.agents[i];
          if (ag.sup) { continue; }
          var s1 = Math.max(ag.free[e.k] || 0, ag.s);
          if (ag.bf !== null && s1 >= ag.bf && s1 < ag.bt) { s1 = ag.bt; }
          if (s1 + e.w <= ag.e && s1 < bs) { bs = s1; bi = i; }
        }
        if (bi < 0) { still.push(e); continue; }
        this.agents[bi].free[e.k] = bs + e.w;
        rowWriter.writeRow({QUEUE_K: cfg.q, TASK_KIND: e.k, REF_N: e.r, AGENT_N: this.agents[bi].n, ON_SHIFT: true, DAY_IDX: this.day, T_START: bs, T_END: bs + e.w});
      }
      this.pending = still;
    }
    var cap = cfg.caps[p.k] || 1, flex = cfg.flex[p.k] === true, w = p.te - p.t, pick = -1, onShift = false, start = p.t;
    for (var pass = 0; pass < 2 && pick < 0; pass++) {
      var best = -1, bestV = Infinity, near = -1, nearD = Infinity;
      for (i = 0; i < this.agents.length; i++) {
        ag = this.agents[i];
        if (ag.sup !== (pass === 1)) { continue; }
        if (flex) {
          var s0 = Math.max(p.t, ag.free[p.k] || 0, ag.s);
          if (ag.bf !== null && s0 >= ag.bf && s0 < ag.bt) { s0 = ag.bt; }
          if (s0 + w <= ag.e && s0 < bestV) { bestV = s0; best = i; }
        } else if (p.t >= ag.s && p.t < ag.e && !(ag.bf !== null && p.t >= ag.bf && p.t < ag.bt)) {
          var ends = ag.ends[p.k] || [], load = 0;
          for (k = 0; k < ends.length; k++) { if (ends[k] > p.t) { load += 1; } }
          if (load < cap && load < bestV) { bestV = load; best = i; }
        }
        var dist = p.t < ag.s ? ag.s - p.t : (p.t >= ag.e ? p.t - ag.e : 0);
        if (dist < nearD) { nearD = dist; near = i; }
      }
      if (best >= 0) { pick = best; onShift = true; if (flex) { start = bestV; } }
      else if (near >= 0) { pick = near; }
    }
    // an e-mail nobody can answer today waits for the next day
    if (!onShift && cfg.carry[p.k] === true) { this.pending.push({k: p.k, r: p.r, w: w}); return; }
    if (pick < 0) {
      rowWriter.writeRow({QUEUE_K: cfg.q, TASK_KIND: p.k, REF_N: p.r, AGENT_N: null, ON_SHIFT: false, DAY_IDX: p.d, T_START: p.t, T_END: p.te});
      return;
    }
    ag = this.agents[pick];
    if (flex && onShift) { ag.free[p.k] = start + w; }
    var kept = [], old = ag.ends[p.k] || [];
    for (k = 0; k < old.length; k++) { if (old[k] > start) { kept.push(old[k]); } }
    kept.push(start + w); ag.ends[p.k] = kept;
    rowWriter.writeRow({QUEUE_K: cfg.q, TASK_KIND: p.k, REF_N: p.r, AGENT_N: ag.n, ON_SHIFT: onShift, DAY_IDX: p.d, T_START: start, T_END: start + w});
  },
  finalize: function (rowWriter, context) {
    // e-mails still waiting when the data ends
    for (var q = 0; q < this.pending.length; q++) {
      var e = this.pending[q];
      rowWriter.writeRow({QUEUE_K: this.cfg.q, TASK_KIND: e.k, REF_N: e.r, AGENT_N: null, ON_SHIFT: false, DAY_IDX: null, T_START: null, T_END: null});
    }
  }
}
$$;

-- Agents' availability per day for the simulation: shifts on the phones, with the slower
-- handling of the first month after training.
CREATE OR REPLACE TABLE W_CARE_AVAIL AS
SELECT s.QUEUE_K, s.AGENT_N, s.DAY_IDX, s.D,
       DATEDIFF(second, s.D::TIMESTAMP_NTZ, s.SHIFT_FROM) AS S_FROM, DATEDIFF(second, s.D::TIMESTAMP_NTZ, s.SHIFT_TO) AS S_TO,
       DATEDIFF(second, s.D::TIMESTAMP_NTZ, s.BREAK_FROM) AS B_FROM, DATEDIFF(second, s.D::TIMESTAMP_NTZ, s.BREAK_TO) AS B_TO,
       IFF(s.D < DATEADD(day, 30, a.TRAINED_FROM), p.NEW_HIRE_AHT_FACTOR, 1) AS AHT_FACTOR
FROM W_CARE_SHIFT s
JOIN W_CARE_AGENT a ON a.AGENT_N = s.AGENT_N AND a.ROLE = 'AGENTE'
CROSS JOIN W_CARE_PARAM p
WHERE s.STATUS = 'TURNO';

-- Callbacks chats asked for out of hours (02_world_96): to the phone queue of their reason.
CREATE OR REPLACE TABLE W_CARE_CHAT_CALLBACK AS
SELECT c.CONTACT_N, c.CUST_N, c.END_TS AS REQUESTED_TS,
       CASE WHEN c.REASON IN ('Avaria técnica', 'Cobertura de rede', 'Equipamento') THEN 'TECNICO'
            WHEN c.REASON IN ('Dúvida sobre fatura', 'Reclamação de preço', 'Contestação de fatura') THEN 'FATURACAO'
            ELSE 'COMERCIAL' END AS QUEUE_CODE,
       GREATEST(60, ROUND(q.AHT_S * EXP(0.55 * SYN_N(c.CONTACT_N, 'cbaht') - 0.55 * 0.55 / 2))) AS SERVICE_S
FROM W_CHAT c
JOIN W_CARE_QUEUE q ON q.CODE = CASE WHEN c.REASON IN ('Avaria técnica', 'Cobertura de rede', 'Equipamento') THEN 'TECNICO'
                                     WHEN c.REASON IN ('Dúvida sobre fatura', 'Reclamação de preço', 'Contestação de fatura') THEN 'FATURACAO'
                                     ELSE 'COMERCIAL' END
WHERE c.OUTCOME = 'PEDIDO_DE_CONTACTO';

-- The simulation, queue by queue. The callback backlog the IVR accepts is about a tenth of a
-- normal day's calls (est.).
CREATE OR REPLACE TABLE W_CARE_ATTEMPT AS
WITH w AS (SELECT START_DATE FROM W_PARAM), p AS (SELECT * FROM W_CARE_PARAM),
vq AS (SELECT * FROM W_CARE_QUEUE WHERE KIND = 'VOZ'),
input AS (
  SELECT q.QUEUE_K, -1 AS DAY_IDX, 0 AS KORD, 0 AS T, 0 AS K2, 'C' AS KIND,
         OBJECT_CONSTRUCT('q', q.QUEUE_K, 'maxWait', p.MAX_WAIT_S, 'outFrom', p.OUT_FROM_H * 3600, 'outTo', p.OUT_TO_H * 3600,
                          'shrink', p.SHRINKAGE, 'cbWd', p.CALLBACK_WD,
                          'cbCap', GREATEST(5, ROUND(0.10 * (SELECT COUNT(*) FROM W_CARE_CALL c WHERE c.QUEUE_K = q.QUEUE_K AND NOT c.IVR_ONLY)
                                                     / (SELECT COUNT(*) FROM W_DAY)))) AS P
  FROM vq q CROSS JOIN p
  UNION ALL
  SELECT a.QUEUE_K, a.DAY_IDX, 0, a.S_FROM, a.AGENT_N, 'S',
         OBJECT_CONSTRUCT('d', a.DAY_IDX, 'n', a.AGENT_N, 's', a.S_FROM, 'e', a.S_TO, 'bf', a.B_FROM, 'bt', a.B_TO, 'f', a.AHT_FACTOR, 'oi', k.OFFICE_IDX)
  FROM W_CARE_AVAIL a JOIN vq q ON q.QUEUE_K = a.QUEUE_K JOIN W_CAL k ON k.D = a.D
  UNION ALL
  SELECT q.QUEUE_K, DATEDIFF(day, w.START_DATE, cc.REQUESTED_TS::DATE), 1, DATEDIFF(second, cc.REQUESTED_TS::DATE::TIMESTAMP_NTZ, cc.REQUESTED_TS), cc.CONTACT_N, 'R',
         OBJECT_CONSTRUCT('d', DATEDIFF(day, w.START_DATE, cc.REQUESTED_TS::DATE), 'c', cc.CONTACT_N,
                          't', DATEDIFF(second, cc.REQUESTED_TS::DATE::TIMESTAMP_NTZ, cc.REQUESTED_TS), 'x', cc.SERVICE_S, 'oi', k.OFFICE_IDX)
  FROM W_CARE_CHAT_CALLBACK cc JOIN vq q ON q.CODE = cc.QUEUE_CODE JOIN W_CAL k ON k.D = cc.REQUESTED_TS::DATE CROSS JOIN w
  WHERE cc.REQUESTED_TS::DATE <= (SELECT END_DATE FROM W_PARAM)
  UNION ALL
  SELECT c.QUEUE_K, c.DAY_IDX, 2, DATEDIFF(second, c.CONTACT_TS::DATE::TIMESTAMP_NTZ, c.CONTACT_TS), c.CONTACT_N, 'X',
         OBJECT_CONSTRUCT('d', c.DAY_IDX, 'c', c.CONTACT_N, 't', DATEDIFF(second, c.CONTACT_TS::DATE::TIMESTAMP_NTZ, c.CONTACT_TS),
                          'p', c.PATIENCE_S, 'x', c.SERVICE_S, 'cb', c.ACCEPTS_CALLBACK, 'r', c.RETRY_S, 'oi', k.OFFICE_IDX)
  FROM W_CARE_CALL c JOIN W_CAL k ON k.D = c.CONTACT_TS::DATE WHERE NOT c.IVR_ONLY
), r AS (
  SELECT x.* FROM input i, TABLE(SYN_CARE_QUEUE_SIM(i.KIND::VARCHAR, i.P::VARIANT) OVER (PARTITION BY i.QUEUE_K ORDER BY i.DAY_IDX, i.KORD, i.T, i.K2)) x
)
SELECT r.QUEUE_K::INT AS QUEUE_K, r.CONTACT_N::NUMBER AS CONTACT_N, r.ATTEMPT_K::INT AS ATTEMPT_K, r.OUTCOME, r.DAY_IDX::INT AS DAY_IDX,
       DATEADD(millisecond, ROUND(r.T_ARRIVE * 1000), DATEADD(day, r.DAY_IDX, w.START_DATE)::TIMESTAMP_NTZ) AS ARRIVE_TS,
       IFF(r.T_START IS NULL, NULL, DATEADD(millisecond, ROUND(r.T_START * 1000), DATEADD(day, r.DAY_IDX, w.START_DATE)::TIMESTAMP_NTZ)) AS START_TS,
       IFF(r.T_END IS NULL, NULL, DATEADD(millisecond, ROUND(r.T_END * 1000), DATEADD(day, r.DAY_IDX, w.START_DATE)::TIMESTAMP_NTZ)) AS END_TS,
       r.AGENT_N::INT AS AGENT_N, ROUND(r.WAIT_S) AS WAIT_S
FROM r CROSS JOIN w;

-- Other work to agents, with when it was actually done.
CREATE OR REPLACE TABLE W_CARE_TASK_AGENT AS
WITH w AS (SELECT START_DATE FROM W_PARAM), oq AS (SELECT * FROM W_CARE_QUEUE WHERE KIND <> 'VOZ'),
input AS (
  SELECT q.QUEUE_K, -1 AS DAY_IDX, 0 AS KORD, 0 AS T, 0 AS K2, '' AS K3, 'C' AS KIND,
         OBJECT_CONSTRUCT('q', q.QUEUE_K, 'flex', OBJECT_CONSTRUCT('EMAIL', TRUE, 'TELEVENDA', TRUE), 'carry', OBJECT_CONSTRUCT('EMAIL', TRUE),
                          'caps', OBJECT_CONSTRUCT('CHAT', 3, 'RECLAMACAO', 3, 'DECISAO', 3)) AS P
  FROM oq q
  UNION ALL
  SELECT s.QUEUE_K, s.DAY_IDX, 0, DATEDIFF(second, s.D::TIMESTAMP_NTZ, s.SHIFT_FROM), s.AGENT_N, '', 'S',
         OBJECT_CONSTRUCT('d', s.DAY_IDX, 'n', s.AGENT_N, 's', DATEDIFF(second, s.D::TIMESTAMP_NTZ, s.SHIFT_FROM), 'e', DATEDIFF(second, s.D::TIMESTAMP_NTZ, s.SHIFT_TO),
                          'bf', DATEDIFF(second, s.D::TIMESTAMP_NTZ, s.BREAK_FROM), 'bt', DATEDIFF(second, s.D::TIMESTAMP_NTZ, s.BREAK_TO),
                          'sup', IFF(a.ROLE = 'SUPERVISOR', 1, 0))
  FROM W_CARE_SHIFT s JOIN oq q ON q.QUEUE_K = s.QUEUE_K JOIN W_CARE_AGENT a ON a.AGENT_N = s.AGENT_N
  WHERE s.STATUS = 'TURNO'
  UNION ALL
  SELECT q.QUEUE_K, DATEDIFF(day, w.START_DATE, t.FROM_TS::DATE), 1, DATEDIFF(second, t.FROM_TS::DATE::TIMESTAMP_NTZ, t.FROM_TS), t.REF_N, t.TASK_KIND, 'T',
         OBJECT_CONSTRUCT('d', DATEDIFF(day, w.START_DATE, t.FROM_TS::DATE), 'k', t.TASK_KIND, 'r', t.REF_N,
                          't', DATEDIFF(second, t.FROM_TS::DATE::TIMESTAMP_NTZ, t.FROM_TS), 'te', DATEDIFF(second, t.FROM_TS::DATE::TIMESTAMP_NTZ, t.TO_TS))
  FROM W_CARE_TASK t JOIN oq q ON q.CODE = t.QUEUE_CODE CROSS JOIN w
  WHERE t.FROM_TS::DATE BETWEEN (SELECT START_DATE FROM W_PARAM) AND (SELECT END_DATE FROM W_PARAM)
)
SELECT x.QUEUE_K::INT AS QUEUE_K, x.TASK_KIND, x.REF_N::NUMBER AS REF_N, x.AGENT_N::INT AS AGENT_N, x.ON_SHIFT,
       DATEADD(millisecond, ROUND(x.T_START * 1000), DATEADD(day, x.DAY_IDX, w.START_DATE)::TIMESTAMP_NTZ) AS START_TS,
       DATEADD(millisecond, ROUND(x.T_END * 1000), DATEADD(day, x.DAY_IDX, w.START_DATE)::TIMESTAMP_NTZ) AS END_TS
FROM input i, TABLE(SYN_CARE_ASSIGN(i.KIND::VARCHAR, i.P::VARIANT) OVER (PARTITION BY i.QUEUE_K ORDER BY i.DAY_IDX, i.KORD, i.T, i.K2, i.K3)) x
CROSS JOIN w;

-- -----------------------------------------------------------------------------
-- Each care contact handled: its real start and end, who handled it and how it ended. A call
-- ends as the simulation found it (answered, a callback asked for, answered by the IVR, hung
-- up for good, or the closing message heard; a callback is an interaction of its own); chats
-- keep their times, with the agent who took the hand-over; e-mails end when the reply is sent;
-- shop visits last a lognormal ~12 minutes (est.); the app keeps its session times; written
-- complaints are filed at once (the reply is a separate letter).
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_CONTACT_HANDLING AS
WITH att AS (
  -- the inbound attempts (1-3) of a call; callbacks (attempt 9) are interactions of their own
  SELECT CONTACT_N, COUNT_IF(OUTCOME = 'ABANDONADA') AS ABANDONED,
         MAX(IFF(ATTEMPT_K BETWEEN 1 AND 8, ATTEMPT_K, NULL)) AS ATTEMPTS,
         MAX_BY(IFF(ATTEMPT_K BETWEEN 1 AND 8, OUTCOME, NULL), IFF(ATTEMPT_K BETWEEN 1 AND 8, ATTEMPT_K, -1)) AS FINAL_OUTCOME,
         MAX(IFF(OUTCOME = 'ATENDIDA', AGENT_N, NULL)) AS AGENT_N,
         MAX(IFF(OUTCOME = 'ATENDIDA', START_TS, NULL)) AS ANSWERED_TS,
         MAX(IFF(OUTCOME = 'ATENDIDA', END_TS, NULL)) AS ANSWER_END_TS,
         MAX(IFF(OUTCOME = 'ATENDIDA', WAIT_S, NULL)) AS LAST_WAIT_S,
         MAX(IFF(ATTEMPT_K BETWEEN 1 AND 8, END_TS, NULL)) AS LAST_END_TS
  FROM W_CARE_ATTEMPT GROUP BY 1
), task AS (
  SELECT t.TASK_KIND, t.REF_N, COALESCE(ta.START_TS, t.FROM_TS) AS FROM_TS, COALESCE(ta.END_TS, t.TO_TS) AS TO_TS, ta.AGENT_N, ta.ON_SHIFT
  FROM W_CARE_TASK t LEFT JOIN W_CARE_TASK_AGENT ta ON ta.TASK_KIND = t.TASK_KIND AND ta.REF_N = t.REF_N
), tk AS (SELECT DISTINCT CONTACT_N FROM W_TICKET WHERE CONTACT_N IS NOT NULL),
esc AS (SELECT DISTINCT CONTACT_N FROM W_DISPUTE WHERE WRITTEN_TS IS NOT NULL AND CONTACT_N IS NOT NULL),
base AS (
  SELECT c.CONTACT_N, c.CUST_N, c.CHANNEL, c.REASON, c.CONTACT_TS AS START_TS,
         CASE WHEN c.CHANNEL = 'Linha de apoio' AND cc.IVR_ONLY THEN 'IVR'
              WHEN c.CHANNEL = 'Linha de apoio' THEN a.FINAL_OUTCOME
              WHEN c.CHANNEL = 'Chat' THEN ch.OUTCOME
              -- an e-mail whose reply falls after the data ends is still waiting
              WHEN c.CHANNEL = 'E-mail' THEN IFF(em.AGENT_N IS NULL OR em.FROM_TS::DATE > (SELECT END_DATE FROM W_PARAM), 'POR_RESPONDER', 'RESPONDIDO')
              WHEN c.CHANNEL = 'Loja' THEN 'ATENDIDO_NA_LOJA'
              WHEN c.CHANNEL = 'App Snow' THEN 'SELF_SERVICE'
              ELSE 'REGISTADA' END AS OUTCOME,
         CASE WHEN c.CHANNEL = 'Linha de apoio' AND cc.IVR_ONLY THEN DATEADD(second, 60 + FLOOR(SYN_U(c.CONTACT_N, 'ivrdur') * 120)::INT, c.CONTACT_TS)
              WHEN c.CHANNEL = 'Linha de apoio' THEN COALESCE(a.ANSWER_END_TS, a.LAST_END_TS, DATEADD(second, 45, c.CONTACT_TS))
              WHEN c.CHANNEL IN ('Chat', 'App Snow') THEN COALESCE(sp.END_TS, DATEADD(minute, 4, c.CONTACT_TS))
              WHEN c.CHANNEL = 'E-mail' THEN IFF(em.AGENT_N IS NULL OR em.FROM_TS::DATE > (SELECT END_DATE FROM W_PARAM), NULL, em.TO_TS)
              WHEN c.CHANNEL = 'Loja' THEN DATEADD(second, ROUND(720 * EXP(0.45 * SYN_N(c.CONTACT_N, 'shopdur')))::INT, c.CONTACT_TS)
              ELSE c.CONTACT_TS END AS END_TS,
         CASE WHEN c.CHANNEL = 'Linha de apoio' THEN a.AGENT_N WHEN c.CHANNEL = 'Chat' THEN chat_t.AGENT_N WHEN c.CHANNEL = 'E-mail' THEN em.AGENT_N END AS AGENT_N,
         cc.QUEUE_CODE AS CALL_QUEUE, a.ANSWERED_TS, a.LAST_WAIT_S AS WAIT_S, COALESCE(a.ABANDONED, 0) AS ABANDONED_ATTEMPTS,
         tk.CONTACT_N IS NOT NULL AS HAS_TICKET, esc.CONTACT_N IS NOT NULL AS ESCALATED
  FROM W_CONTACT c
  LEFT JOIN W_CARE_CALL cc ON cc.CONTACT_N = c.CONTACT_N
  LEFT JOIN att a ON a.CONTACT_N = c.CONTACT_N
  LEFT JOIN W_CHAT ch ON ch.CONTACT_N = c.CONTACT_N
  LEFT JOIN W_CONTACT_SPAN sp ON sp.CONTACT_N = c.CONTACT_N
  LEFT JOIN task chat_t ON chat_t.TASK_KIND = 'CHAT' AND chat_t.REF_N = c.CONTACT_N
  LEFT JOIN task em ON em.TASK_KIND = 'EMAIL' AND em.REF_N = c.CONTACT_N
  LEFT JOIN tk ON tk.CONTACT_N = c.CONTACT_N
  LEFT JOIN esc ON esc.CONTACT_N = c.CONTACT_N
)
-- Resolved at the first contact: a contact an agent handled (a call answered, a chat taken over,
-- an e-mail answered) with no ticket and no written contestation following it (APCC telecom 68.5%).
SELECT b.*,
       b.OUTCOME IN ('ATENDIDA', 'ASSISTENTE', 'RESPONDIDO') AND NOT b.HAS_TICKET AND NOT b.ESCALATED AS RESOLVED_FIRST_CONTACT
FROM base b;

-- Contested bills: the back-office agent who decided, and for a goodwill credit the person
-- whose authority covers it (an agent up to CC_GOODWILL_AGENT_MAX_EUR, a supervisor up to
-- CC_GOODWILL_SUPERVISOR_MAX_EUR; above, the complaints team's supervisor).
CREATE OR REPLACE TABLE W_CARE_DECISION AS
WITH sup AS (
  SELECT s.D, a.QUEUE_CODE, MIN(s.AGENT_N) AS AGENT_N
  FROM W_CARE_SHIFT s JOIN W_CARE_AGENT a ON a.AGENT_N = s.AGENT_N AND a.ROLE = 'SUPERVISOR'
  WHERE s.STATUS = 'TURNO' GROUP BY 1, 2
)
SELECT d.DISPUTE_N, d.CUST_N, d.DECIDED_TS, d.GOODWILL, d.CREDIT_NET, ta.AGENT_N AS DECIDED_BY,
       CASE WHEN NOT d.GOODWILL OR d.CREDIT_NET <= p.GOODWILL_AGENT_MAX THEN ta.AGENT_N
            WHEN d.CREDIT_NET <= p.GOODWILL_SUPERVISOR_MAX THEN COALESCE(sb.AGENT_N, sr.AGENT_N)
            ELSE sr.AGENT_N END AS APPROVED_BY,
       CASE WHEN NOT d.GOODWILL OR d.CREDIT_NET <= p.GOODWILL_AGENT_MAX THEN 'AGENTE'
            WHEN d.CREDIT_NET <= p.GOODWILL_SUPERVISOR_MAX THEN 'SUPERVISOR' ELSE 'SUPERVISOR_RECLAMACOES' END AS APPROVER_LEVEL
FROM W_DISPUTE d
CROSS JOIN W_CARE_PARAM p
LEFT JOIN W_CARE_TASK_AGENT ta ON ta.TASK_KIND = 'DECISAO' AND ta.REF_N = d.DISPUTE_N
LEFT JOIN sup sb ON sb.D = d.DECIDED_TS::DATE AND sb.QUEUE_CODE = 'BACKOFFICE'
LEFT JOIN sup sr ON sr.D = d.DECIDED_TS::DATE AND sr.QUEUE_CODE = 'RECLAMACOES'
WHERE d.DECIDED_TS IS NOT NULL;

-- -----------------------------------------------------------------------------
-- KPIs. Phone queues per half-hour and day: calls offered (every attempt), answered,
-- abandoned (hung up while waiting, gave up, or reached the closing message), answered
-- within 60 s, average speed of answer and handling time, agents on the phones, callbacks;
-- occupancy is handling time over the agents' available time. Agents per month: calls and
-- tasks handled, handling time, hours on shift, absence and overtime.
-- -----------------------------------------------------------------------------
CREATE OR REPLACE TABLE W_CARE_QUEUE_INTERVAL AS
WITH a AS (
  SELECT QUEUE_K, ARRIVE_TS::DATE AS D, HOUR(ARRIVE_TS) * 2 + FLOOR(MINUTE(ARRIVE_TS) / 30) AS IV,
         COUNT_IF(OUTCOME IN ('ATENDIDA', 'ABANDONADA', 'DESISTIU', 'ENCERRADA') OR (OUTCOME = 'PEDIDO_RETORNO' AND ATTEMPT_K = 1 AND WAIT_S IS NOT NULL)) AS OFFERED,
         COUNT_IF(OUTCOME = 'ATENDIDA') AS ANSWERED,
         COUNT_IF(OUTCOME IN ('ABANDONADA', 'DESISTIU', 'ENCERRADA')) AS ABANDONED,
         COUNT_IF(OUTCOME = 'ATENDIDA' AND WAIT_S <= (SELECT MAX_WAIT_S FROM W_CARE_PARAM)) AS ANSWERED_IN_60S,
         SUM((IFF(OUTCOME = 'ATENDIDA', WAIT_S, 0))::NUMBER(38,12))::FLOAT AS WAIT_S_SUM,
         SUM(IFF(OUTCOME IN ('ATENDIDA', 'RETORNO'), DATEDIFF(millisecond, START_TS, END_TS) / 1000, 0)) AS HANDLE_S_SUM,
         COUNT_IF(OUTCOME = 'PEDIDO_RETORNO') AS CALLBACKS_REQUESTED, COUNT_IF(OUTCOME = 'RETORNO') AS CALLBACKS_MADE
  FROM W_CARE_ATTEMPT GROUP BY 1, 2, 3
)
SELECT cv.QUEUE_K, cv.QUEUE_CODE, cv.D, cv.IV, DATEADD(minute, 30 * cv.IV, cv.D::TIMESTAMP_NTZ) AS INTERVAL_START, cv.REQ, cv.ON_SHIFT,
       COALESCE(a.OFFERED, 0) AS OFFERED, COALESCE(a.ANSWERED, 0) AS ANSWERED, COALESCE(a.ABANDONED, 0) AS ABANDONED,
       COALESCE(a.ANSWERED_IN_60S, 0) AS ANSWERED_IN_60S, COALESCE(a.WAIT_S_SUM, 0) AS WAIT_S_SUM, COALESCE(a.HANDLE_S_SUM, 0) AS HANDLE_S_SUM,
       COALESCE(a.CALLBACKS_REQUESTED, 0) AS CALLBACKS_REQUESTED, COALESCE(a.CALLBACKS_MADE, 0) AS CALLBACKS_MADE
FROM W_CARE_COVERAGE cv
JOIN W_CARE_QUEUE q ON q.QUEUE_K = cv.QUEUE_K AND q.KIND = 'VOZ'
LEFT JOIN a ON a.QUEUE_K = cv.QUEUE_K AND a.D = cv.D AND a.IV = cv.IV;

CREATE OR REPLACE TABLE W_CARE_QUEUE_DAY AS
SELECT QUEUE_K, QUEUE_CODE, D, SUM(OFFERED) AS OFFERED, SUM(ANSWERED) AS ANSWERED, SUM(ABANDONED) AS ABANDONED, SUM(ANSWERED_IN_60S) AS ANSWERED_IN_60S,
       ROUND(100 * SUM(ANSWERED_IN_60S) / NULLIF(SUM(ANSWERED) + SUM(ABANDONED), 0), 2) AS SERVICE_LEVEL_PCT,
       ROUND(SUM((WAIT_S_SUM)::NUMBER(38,12))::FLOAT / NULLIF(SUM(ANSWERED), 0), 1) AS ASA_S,
       ROUND(SUM(HANDLE_S_SUM) / NULLIF(SUM(ANSWERED) + SUM(CALLBACKS_MADE), 0), 1) AS AHT_S,
       ROUND(100 * SUM(ABANDONED) / NULLIF(SUM(OFFERED), 0), 2) AS ABANDON_PCT,
       ROUND(100 * SUM(HANDLE_S_SUM) / NULLIF(SUM(ON_SHIFT) * 1800, 0), 2) AS OCCUPANCY_PCT,
       SUM(CALLBACKS_REQUESTED) AS CALLBACKS_REQUESTED, SUM(CALLBACKS_MADE) AS CALLBACKS_MADE, ROUND(SUM(ON_SHIFT) / 2, 1) AS AGENT_HOURS
FROM W_CARE_QUEUE_INTERVAL GROUP BY 1, 2, 3;

CREATE OR REPLACE TABLE W_CARE_AGENT_MONTH AS
WITH sh AS (
  SELECT AGENT_N, DATE_TRUNC(month, D)::DATE AS MONTH_START, COUNT_IF(STATUS = 'TURNO') AS SHIFTS, COUNT_IF(STATUS = 'AUSENCIA') AS ABSENCE_DAYS,
         COUNT_IF(OVERTIME) AS OVERTIME_SHIFTS, COUNT_IF(STATUS = 'FERIAS') AS LEAVE_DAYS, COUNT_IF(STATUS = 'FORMACAO') AS TRAINING_DAYS,
         SUM(IFF(STATUS = 'TURNO', DATEDIFF(minute, SHIFT_FROM, SHIFT_TO) - COALESCE(DATEDIFF(minute, BREAK_FROM, BREAK_TO), 0), 0)) / 60 AS SHIFT_H
  FROM W_CARE_SHIFT GROUP BY 1, 2
), calls AS (
  SELECT AGENT_N, DATE_TRUNC(month, START_TS)::DATE AS MONTH_START, COUNT(*) AS CALLS, SUM(DATEDIFF(millisecond, START_TS, END_TS) / 1000) AS HANDLE_S
  FROM W_CARE_ATTEMPT WHERE OUTCOME IN ('ATENDIDA', 'RETORNO') GROUP BY 1, 2
), tasks AS (
  SELECT ta.AGENT_N, DATE_TRUNC(month, t.FROM_TS)::DATE AS MONTH_START, COUNT(*) AS TASKS, SUM((t.WORK_S)::NUMBER(38,12))::FLOAT AS WORK_S
  FROM W_CARE_TASK_AGENT ta JOIN W_CARE_TASK t ON t.TASK_KIND = ta.TASK_KIND AND t.REF_N = ta.REF_N GROUP BY 1, 2
)
SELECT sh.*, COALESCE(c.CALLS, 0) AS CALLS, COALESCE(t.TASKS, 0) AS TASKS,
       ROUND((COALESCE(c.HANDLE_S, 0) + COALESCE(t.WORK_S, 0)) / 3600, 1) AS HANDLE_H,
       ROUND(COALESCE(c.HANDLE_S, 0) / NULLIF(c.CALLS, 0), 1) AS AHT_S,
       ROUND(100 * (COALESCE(c.HANDLE_S, 0) + COALESCE(t.WORK_S, 0)) / 3600 / NULLIF(sh.SHIFT_H, 0), 1) AS OCCUPANCY_PCT
FROM sh LEFT JOIN calls c ON c.AGENT_N = sh.AGENT_N AND c.MONTH_START = sh.MONTH_START
LEFT JOIN tasks t ON t.AGENT_N = sh.AGENT_N AND t.MONTH_START = sh.MONTH_START;

-- Checks: every call is accounted for once (answered, on a callback, by the IVR, or given
-- up), every answer by an agent on shift and never two calls at once, callbacks within two
-- working days and the outbound window, every human chat and e-mail with an agent, every
-- goodwill credit within the approver's authority.
SELECT IFF((SELECT COUNT(*) FROM W_CARE_CALL c WHERE NOT c.IVR_ONLY AND NOT EXISTS (SELECT 1 FROM W_CARE_ATTEMPT a WHERE a.CONTACT_N = c.CONTACT_N)) > 0
             OR (SELECT COUNT(*) FROM (SELECT AGENT_N, START_TS, END_TS, LAG(END_TS) OVER (PARTITION BY AGENT_N ORDER BY START_TS) AS PREV_END
                                       FROM W_CARE_ATTEMPT WHERE OUTCOME IN ('ATENDIDA', 'RETORNO'))
                 WHERE START_TS < DATEADD(millisecond, -1, PREV_END)) > 0
             OR (SELECT COUNT(*) FROM W_CARE_ATTEMPT a
                 LEFT JOIN W_CARE_SHIFT s ON s.AGENT_N = a.AGENT_N AND s.STATUS = 'TURNO' AND a.START_TS >= s.SHIFT_FROM AND a.START_TS < s.SHIFT_TO
                 WHERE a.OUTCOME IN ('ATENDIDA', 'RETORNO') AND s.AGENT_N IS NULL) > 0
             OR (SELECT COUNT(*) FROM W_CARE_ATTEMPT WHERE OUTCOME = 'RETORNO' AND (HOUR(START_TS) < (SELECT OUT_FROM_H FROM W_CARE_PARAM)
                   OR DATEADD(second, -1, END_TS) >= DATEADD(hour, (SELECT OUT_TO_H FROM W_CARE_PARAM), START_TS::DATE::TIMESTAMP_NTZ))) > 0
             OR (SELECT COUNT(*) FROM W_CONTACT_HANDLING WHERE CHANNEL IN ('Chat', 'E-mail') AND OUTCOME IN ('ASSISTENTE', 'RESPONDIDO') AND AGENT_N IS NULL) > 0
             OR (SELECT COUNT(*) FROM W_CARE_DECISION d CROSS JOIN W_CARE_PARAM p
                 WHERE d.GOODWILL AND d.CREDIT_NET > IFF(d.APPROVER_LEVEL = 'AGENTE', p.GOODWILL_AGENT_MAX, 1e9)) > 0
             OR (SELECT COUNT(*) FROM W_CONTACT_HANDLING WHERE END_TS < START_TS) > 0,
           'CHECK FAILED (care handling): a call lost, two calls at once, an answer off shift, a callback outside 09:00-22:00, '
             || 'a chat or e-mail without its agent, a credit above the approver''s authority, or a contact ending before it starts',
           'care handling OK: ' || COUNT_IF(OUTCOME = 'ATENDIDA') || ' calls answered (' || COUNT_IF(OUTCOME = 'ATENDIDA' AND WAIT_S <= 60)
             || ' within 60 s), ' || COUNT_IF(OUTCOME = 'ABANDONADA') || ' hung up while waiting, ' || COUNT_IF(OUTCOME = 'DESISTIU') || ' gave up, '
             || COUNT_IF(OUTCOME = 'ENCERRADA') || ' reached the closing message, ' || COUNT_IF(OUTCOME = 'PEDIDO_RETORNO') || ' callbacks asked for, '
             || COUNT_IF(OUTCOME = 'RETORNO') || ' made ('
             || (SELECT COUNT(*) FROM W_CARE_ATTEMPT r JOIN W_CARE_ATTEMPT q ON q.CONTACT_N = r.CONTACT_N AND q.OUTCOME = 'PEDIDO_RETORNO'
                 JOIN W_CAL kq ON kq.D = q.ARRIVE_TS::DATE JOIN W_CAL kr ON kr.D = r.START_TS::DATE
                 WHERE r.OUTCOME = 'RETORNO' AND kr.OFFICE_IDX - kq.OFFICE_IDX > (SELECT CALLBACK_WD FROM W_CARE_PARAM))
             || ' after two working days), ' || COUNT_IF(OUTCOME = 'RETORNO_PENDENTE') || ' pending; first-contact resolution '
             || (SELECT ROUND(100 * COUNT_IF(RESOLVED_FIRST_CONTACT) / NULLIF(COUNT_IF(OUTCOME IN ('ATENDIDA', 'ASSISTENTE', 'RESPONDIDO')), 0), 1) FROM W_CONTACT_HANDLING)
             || '%; tasks off shift ' || (SELECT COUNT_IF(NOT ON_SHIFT) FROM W_CARE_TASK_AGENT))
FROM W_CARE_ATTEMPT;
