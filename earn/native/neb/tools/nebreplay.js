#!/usr/bin/env node
'use strict';

// A pool on tape, for racing two NEB miners on exactly the same work.
//
// On the live pool a race is noisy: blocks alternate between Kepler and TESS every few seconds, each with its own
// model, and SRBMiner's figure is a 30 s average that steps every 10 s, so a TESS block of 7-45 s gives it few clean
// readings. This records the pool's messages once and plays them to each miner in turn, with a share target easy
// enough that shares measure the rate: each share is a ticket at or under 2^(256-bits), so shares * 2^bits / seconds
// is the attempts evaluated a second, whatever the miner shows.
//
//   node nebreplay.js record --pool neb.rabidmining.com:3470 --address neb1… --secs 1500 --out tape.jsonl
//   node nebreplay.js serve --tape tape.jsonl --port 3471 --bits 30 [--secs 1500] [--steady SLOT] [--pick N]
//       [--dataset neb-datasets.bin --check 20] [--wait 180]
//
// The pool speaks two protocols. A miner that subscribes with "neb-pool/1" (ours) gets spec/pool.md's: set_target,
// set_model [slot, hash, hex], notify with a job object. One that does not (SRBMiner) gets stratum's older form: a
// subscribe answer [[...], extranonce1, extranonce2 size], set_difficulty (target = 2^256 / difficulty), set_model
// [hash, slot, base64] and notify with a list (job id, parent, coinbase halves, branch, version, bits, time, clean,
// height, weights hash, slot, ..., the time window's end). record logs in both ways at once and keeps both.
//
// serve answers the login as the pool did, in the miner's protocol, then plays that protocol's part of the tape
// from its first job, at the tape's times, with the easy target and every job's times moved to now. Every share
// is accepted. --steady SLOT plays one job of that slot (the --pick'th block of it on the tape, default 0) for the
// whole run instead. --check N evaluates the first N shares of each slot on the reference (ours' protocol only)
// and counts those that are not at or under the target. A miner may drop and log in again; the tape goes on.
//
// It prints a line a block as the next one starts:
//   block 14226 slot 1 model 73cfcbb5 · 21.4 s · 151 shares · 7.57 GH/s
// a line every 10 s, and at the end each slot's totals ("total slot 1 · ...").

const fs = require('fs');
const net = require('net');
const crypto = require('crypto');
const stratum = require('../../../src/shared/neb/stratum');

function arg(name, fallback) {
  const i = process.argv.indexOf(name);
  return i > 0 && i + 1 < process.argv.length ? process.argv[i + 1] : fallback;
}

const say = (line) => console.log(new Date().toISOString().slice(11, 19) + ' ' + line);
const rate = (n) => (n >= 1e9 ? (n / 1e9).toFixed(3) + ' GH/s' : (n / 1e6).toFixed(1) + ' MH/s');
const hex32 = (v) => (v >>> 0).toString(16).padStart(8, '0');

// One line of either protocol: { kind: 'sub' | 'model' | 'job' | 'other', ... }.
function classify(line, p) {
  let msg;
  try {
    msg = JSON.parse(line);
  } catch (e) {
    return { kind: 'other' };
  }
  if (p !== 'c') {
    const m = stratum.parseMessage(line);
    if (m.kind === 'subscribed') return { kind: 'sub', msg };
    if (m.kind === 'model') return { kind: 'model', msg, hash: m.weightsHash, slot: m.slot };
    if (m.kind === 'job') return { kind: 'job', msg, id: m.jobId, height: m.height, slot: m.slot, clean: m.clean, hash: m.weightsHash, job: m };
    return { kind: 'other', msg };
  }
  const q = Array.isArray(msg.params) ? msg.params : [];
  if (msg.id === 1 && Array.isArray(msg.result)) return { kind: 'sub', msg };
  if (msg.method === 'mining.set_model') return { kind: 'model', msg, hash: String(q[0]), slot: q[1] };
  if (msg.method === 'mining.notify') {
    return { kind: 'job', msg, id: String(q[0]), height: q[9], slot: q[11], clean: q[8] === true, hash: String(q[10]) };
  }
  return { kind: 'other', msg };
}

function record() {
  const out = fs.createWriteStream(arg('--out', 'tape.jsonl'));
  const [host, port] = String(arg('--pool', 'neb.rabidmining.com:3470')).split(':');
  const login = stratum.loginOf(arg('--address', ''), arg('--worker', 'tape'));
  const t0 = Date.now();
  const socks = [];
  let n = 0;
  let done = false;
  const open = (p) => {
    let buf = '';
    const sock = net.connect({ host, port: Number(port) });
    socks.push(sock);
    sock.on('connect', () => {
      if (p === 'c') {
        // The pool picks the protocol by the miner's name: SRBMiner's gets the stratum form.
        sock.write(JSON.stringify({ id: 1, method: 'mining.subscribe', params: [arg('--stratum-agent', 'SRBMiner-MULTI/3.9.1')] }) + '\n');
        sock.write(JSON.stringify({ id: 2, method: 'mining.authorize', params: [login + 'c', 'x'] }) + '\n');
      } else {
        sock.write(stratum.encode(stratum.buildSubscribe('llmjob-earn-tools')));
      }
    });
    sock.on('error', (e) => say('record ' + p + ': ' + e.message));
    sock.on('close', () => { if (!done) setTimeout(() => open(p), 2000); });
    sock.on('data', (chunk) => {
      buf += String(chunk);
      let i;
      while ((i = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, i).trim();
        buf = buf.slice(i + 1);
        const e = classify(line, p);
        if (p === 'n') {
          const m = stratum.parseMessage(line);
          if (m.kind === 'subscribed') sock.write(stratum.encode(stratum.buildAuthorize(login)));
          if (m.kind === 'login-fail' || m.kind === 'subscribe-fail') say('record: ' + stratum.errorText(m.error));
        }
        if (e.kind === 'other' && !(e.msg && /set_target|set_difficulty/.test(String(e.msg.method)))) continue;
        out.write(JSON.stringify(p === 'c' ? { t: Date.now() - t0, p, line } : { t: Date.now() - t0, line }) + '\n');
        n++;
        if (p === 'n' && e.kind === 'job' && e.clean) say('block ' + e.height + ' slot ' + e.slot + ' model ' + e.hash.slice(0, 8));
      }
    });
  };
  open('n');
  open('c');
  setTimeout(() => {
    done = true;
    for (const s of socks) s.destroy();
    out.end(() => {
      say('recorded ' + n + ' messages');
      process.exit(0);
    });
  }, Number(arg('--secs', 1500)) * 1000);
}

// The tape: each protocol's answer to the login, and its models and jobs with their times.
function loadTape(file) {
  const rows = fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
  const tape = {};
  for (const p of ['n', 'c']) {
    const all = rows.filter((r) => (r.p || 'n') === p).map((r) => Object.assign({ t: r.t }, classify(r.line, p)));
    const sub = all.find((e) => e.kind === 'sub');
    if (sub) tape[p] = { subscribe: sub.msg.result, events: all.filter((e) => e.kind === 'model' || e.kind === 'job') };
  }
  if (!tape.n) throw new Error('the tape has no login answer');
  return tape;
}

// What to play, in the order and at the times to play it: for the whole tape, from ours' first job whose model came
// before it; for a steady run, the --pick'th block of `slot` (ours' protocol decides which), its model and its job.
function plan(tape, steady, pick) {
  const ev = tape.n.events;
  let at = -1;
  let height = null;
  const models = new Set();
  let seen = -1;
  for (let i = 0; i < ev.length && at < 0; i++) {
    const e = ev[i];
    if (e.kind === 'model') models.add(e.hash);
    if (e.kind !== 'job' || !models.has(e.hash)) continue;
    if (steady == null || (e.slot === steady && e.clean && ++seen === pick)) {
      at = i;
      height = e.height;
    }
  }
  if (at < 0) throw new Error(steady == null ? 'the tape has no job with its model' : 'the tape has no block ' + pick + ' of slot ' + steady);
  const t0 = ev[at].t;
  const out = {};
  for (const p of Object.keys(tape)) {
    const list = tape[p].events;
    if (steady != null) {
      const job = list.find((e) => e.kind === 'job' && e.height === height && e.clean);
      const model = job && list.find((e) => e.kind === 'model' && e.hash === job.hash);
      out[p] = job && model ? [Object.assign({}, model, { t: 0 }), Object.assign({}, job, { t: 0 })] : null;
      continue;
    }
    // Every model before the start, the last job before it (a protocol's job may come a little earlier), then the rest.
    const before = list.filter((e) => e.t < t0);
    const lastJob = before.filter((e) => e.kind === 'job').pop();
    out[p] = before.filter((e) => e.kind === 'model').concat(lastJob ? [lastJob] : []).map((e) => Object.assign({}, e, { t: 0 }))
      .concat(list.filter((e) => e.t >= t0).map((e) => Object.assign({}, e, { t: e.t - t0 })));
  }
  return out;
}

function easyTarget(bits) {
  // 2^(256 - bits) - 1, as 32 little-endian bytes.
  const b = Buffer.alloc(32);
  const full = 256 - bits;
  for (let i = 0; i < Math.floor(full / 8); i++) b[i] = 0xff;
  if (full % 8) b[Math.floor(full / 8)] = (1 << (full % 8)) - 1;
  return b.toString('hex');
}

function serve() {
  const bits = Number(arg('--bits', 30));
  const target = easyTarget(bits);
  const tape = loadTape(arg('--tape', 'tape.jsonl'));
  const steady = arg('--steady', null) == null ? null : Number(arg('--steady', null));
  const plays = plan(tape, steady, Number(arg('--pick', 0)));
  const last = plays.n[plays.n.length - 1].t;
  const secs = Number(arg('--secs', steady == null ? Math.ceil(last / 1000) + 5 : 600));
  const check = Number(arg('--check', 0));
  let ref = null;
  if (check > 0) {
    const nh = require('../../../src/shared/neb/nebhash2');
    const hdr = require('../../../src/shared/neb/header');
    const datasets = nh.parseDatasets(fs.readFileSync(arg('--dataset', 'neb-datasets.bin')));
    ref = { nh, hdr, datasets, models: new Map() };
  }
  const blocks = [];  // { height, slot, model, start, end, shares }
  const jobs = new Map();  // job id -> { block, job (ours' protocol only) }
  const checked = [0, 0];
  const badShares = [0, 0];
  let total = 0;
  let current = null;
  let started = null;
  let mode = null;  // the protocol of the first miner to log in: its jobs mark the blocks
  const clients = new Set();
  const sent = { n: { models: [], job: null }, c: { models: [], job: null } };
  const fresh = (e) => {
    const now = Math.floor(Date.now() / 1000);
    if (e.kind !== 'job') return e.msg;
    if (e.p === 'c') {
      const q = e.msg.params.slice();
      q[7] = hex32(now - 5);
      q[q.length - 1] = hex32(now + 7200);
      return Object.assign({}, e.msg, { params: q });
    }
    return Object.assign({}, e.msg, {
      params: [Object.assign({}, e.msg.params[0], { target, share_target: target, time_start: now - 5, expiry: now + 7200 })],
    });
  };
  const play = () => {
    started = Date.now();
    for (const p of Object.keys(plays)) {
      for (const e0 of plays[p] || []) {
        const e = Object.assign({ p }, e0);
        setTimeout(() => {
          const msg = fresh(e);
          if (e.kind === 'model') {
            sent[p].models.push(msg);
            if (ref && p === 'n') ref.models.set(e.hash, stratum.parseMessage(JSON.stringify(msg)));
          } else {
            sent[p].job = Object.assign({}, msg);
            if (p === mode) {
              if ((steady == null && e.clean) || !current) {
                const now = Date.now();
                if (current) current.end = now;
                current = { height: e.height, slot: e.slot, model: e.hash.slice(0, 8), start: now, end: null, shares: 0 };
                blocks.push(current);
                if (blocks.length > 1) blockLine(blocks[blocks.length - 2]);
              }
              jobs.set(e.id, { block: current, job: p === 'n' ? stratum.parseJob(msg.params[0]) : null });
            }
          }
          for (const c of clients) if (c.p === p) c.send(msg);
        }, e.t);
      }
    }
    setTimeout(finish, secs * 1000);
    setInterval(() => {
      say('serve t=' + Math.round((Date.now() - started) / 1000) + ' shares ' + total + (current ? ' · block ' + current.height + ' slot ' + current.slot : ''));
    }, 10000);
  };
  const onSubmit = (q, extranonce1) => {
    const j = jobs.get(String(q[1]));
    if (!j) return;
    j.block.shares++;
    total++;
    const s = j.block.slot;
    if (!ref || !j.job || checked[s] >= check) return;
    checked[s]++;
    const m = ref.models.get(j.job.weightsHash);
    const ds = ref.datasets[s];
    const header = ref.hdr.buildHeader(j.job, Buffer.from(extranonce1, 'hex'), Buffer.from(String(q[2]), 'hex'), q[3]);
    const r = ref.nh.shareEval(ref.nh.modelFromPacked(ds.arch, m.weights), ds, ref.hdr.attemptKey(header, q[4] >>> 0));
    if (!ref.nh.meetsTarget(r.ticket, Buffer.from(target, 'hex'))) {
      badShares[s]++;
      say('serve: a share above the target (slot ' + s + ', ' + badShares[s] + ' of ' + checked[s] + ' checked)');
    }
  };
  let shown = 0;
  // A miner that never logs in still ends the run.
  setTimeout(() => {
    if (started == null) {
      say('serve: no miner logged in');
      finish();
    }
  }, Number(arg('--wait', 180)) * 1000);
  const server = net.createServer((sock) => {
    const client = { p: null, send: (o) => sock.write(JSON.stringify(o) + '\n') };
    let extranonce1 = '';
    let buf = '';
    say('serve: a miner connected');
    sock.on('data', (chunk) => {
      buf += String(chunk);
      let i;
      while ((i = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, i).trim();
        buf = buf.slice(i + 1);
        if (!line) continue;
        if (shown < 6) {
          shown++;
          say('serve: got ' + line.slice(0, 200));
        }
        let msg;
        try {
          msg = JSON.parse(line);
        } catch (e) {
          continue;
        }
        if (msg.method === 'mining.subscribe') {
          client.p = Array.isArray(msg.params) && msg.params.includes(stratum.PROTOCOL) ? 'n' : 'c';
          if (!tape[client.p]) {
            say('serve: the tape has nothing in the protocol this miner speaks');
            sock.destroy();
            return;
          }
          if (client.p === 'c') {
            const r = tape.c.subscribe.slice();
            extranonce1 = crypto.randomBytes(String(r[1]).length / 2).toString('hex');
            r[1] = extranonce1;
            client.send({ id: msg.id, result: r, error: null });
          } else {
            extranonce1 = crypto.randomBytes(4).toString('hex');
            client.send({ id: msg.id, result: Object.assign({}, tape.n.subscribe, { extranonce1 }), error: null });
          }
        } else if (msg.method === 'mining.authorize') {
          client.send({ id: msg.id, result: true, error: null });
          say('serve: ' + String(msg.params && msg.params[0]).slice(-24) + ' logged in (' + (client.p === 'c' ? 'stratum' : 'neb-pool/1') + ')');
          if (client.p === 'c') client.send({ id: null, method: 'mining.set_difficulty', params: [2 ** bits] });
          else client.send({ id: null, method: 'mining.set_target', params: [target] });
          for (const mm of sent[client.p].models.slice(-4)) client.send(mm);
          if (sent[client.p].job) client.send(sent[client.p].job);
          clients.add(client);
          if (mode == null) mode = client.p;
          if (started == null) play();
        } else if (msg.method === 'mining.submit') {
          client.send({ id: msg.id, result: true, error: null });
          onSubmit(msg.params || [], extranonce1);
        } else if (msg.id != null) {
          client.send({ id: msg.id, result: true, error: null });
        }
      }
    });
    sock.on('error', () => {});
    sock.on('close', () => {
      clients.delete(client);
      say('serve: a miner left');
    });
  });
  function blockLine(b) {
    const s = ((b.end || Date.now()) - b.start) / 1000;
    say('block ' + b.height + ' slot ' + b.slot + ' model ' + b.model + ' · ' + s.toFixed(1) + ' s · ' + b.shares + ' shares · '
      + rate((b.shares * 2 ** bits) / s));
  }
  let finished = false;
  function finish() {
    if (finished) return;
    finished = true;
    if (current && !current.end) {
      current.end = Date.now();
      blockLine(current);
    }
    for (const slot of [0, 1]) {
      const bs = blocks.filter((b) => b.slot === slot);
      if (!bs.length) continue;
      const secsIn = bs.reduce((a, b) => a + (b.end - b.start) / 1000, 0);
      const shares = bs.reduce((a, b) => a + b.shares, 0);
      say('total slot ' + slot + ' · ' + bs.length + ' blocks · ' + secsIn.toFixed(1) + ' s · ' + shares + ' shares · '
        + rate((shares * 2 ** bits) / secsIn) + ' ± ' + (100 / Math.sqrt(Math.max(shares, 1))).toFixed(1) + '%'
        + (ref ? ' · ' + badShares[slot] + ' of ' + checked[slot] + ' checked above the target' : ''));
    }
    say('end serve');
    process.exit(0);
  }
  server.listen(Number(arg('--port', 3471)), arg('--host', '127.0.0.1'), () => say('serve: listening on ' + server.address().port
    + ' · ' + plays.n.filter((e) => e.kind === 'job').length + ' jobs · ' + secs + ' s · share target 2^-' + bits
    + (plays.c ? '' : ' · nothing for stratum miners on this tape')));
}

const cmd = process.argv[2];
if (cmd === 'record') record();
else if (cmd === 'serve') serve();
else {
  console.error('usage: nebreplay.js record|serve ...');
  process.exit(2);
}
