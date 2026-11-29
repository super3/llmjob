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
//       [--dataset neb-datasets.bin --check 20]
//
// serve answers the login as the pool did, then plays the tape from its first job,
// at the tape's times, every job's target and share target replaced by the easy one and its time window moved to
// now. Every share is accepted. --steady SLOT plays one job of that slot (the --pick'th block of it on the tape,
// default 0) for the whole run instead. --check N evaluates the first N shares of each slot on the reference and
// counts those that are not at or under the target.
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

function record() {
  const out = fs.createWriteStream(arg('--out', 'tape.jsonl'));
  const [host, port] = String(arg('--pool', 'neb.rabidmining.com:3470')).split(':');
  const t0 = Date.now();
  let sock;
  let n = 0;
  const open = () => {
    let buf = '';
    sock = net.connect({ host, port: Number(port) });
    sock.on('connect', () => sock.write(stratum.encode(stratum.buildSubscribe('llmjob-earn-tools'))));
    sock.on('error', (e) => say('record: ' + e.message));
    sock.on('close', () => { if (!done) setTimeout(open, 2000); });
    sock.on('data', (chunk) => {
      buf += String(chunk);
      let i;
      while ((i = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, i).trim();
        buf = buf.slice(i + 1);
        const m = stratum.parseMessage(line);
        if (m.kind === 'subscribed') sock.write(stratum.encode(stratum.buildAuthorize(stratum.loginOf(arg('--address', ''), arg('--worker', 'tape')))));
        if (m.kind === 'login-fail' || m.kind === 'subscribe-fail') say('record: ' + stratum.errorText(m.error));
        if (!['subscribed', 'target', 'model', 'job'].includes(m.kind)) continue;
        out.write(JSON.stringify({ t: Date.now() - t0, line }) + '\n');
        n++;
        if (m.kind === 'job' && m.clean) say('block ' + m.height + ' slot ' + m.slot + ' model ' + m.weightsHash.slice(0, 8));
      }
    });
  };
  let done = false;
  open();
  setTimeout(() => {
    done = true;
    sock.destroy();
    out.end(() => {
      say('recorded ' + n + ' messages');
      process.exit(0);
    });
  }, Number(arg('--secs', 1500)) * 1000);
}

// The tape: the pool's answer to the login, and every target, model and job with its time.
function loadTape(file) {
  const rows = fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
  const sub = rows.find((r) => stratum.parseMessage(r.line).kind === 'subscribed');
  if (!sub) throw new Error('the tape has no login answer');
  const events = rows.map((r) => ({ t: r.t, msg: JSON.parse(r.line), m: stratum.parseMessage(r.line) }))
    .filter((e) => e.m.kind === 'model' || e.m.kind === 'job');
  return { subscribe: JSON.parse(sub.line).result, events };
}

// The steady run: the --pick'th block of `slot` on the tape, its model and first job.
function steadyEvents(events, slot, pick) {
  const models = new Map();
  let seen = -1;
  for (const e of events) {
    if (e.m.kind === 'model') models.set(e.m.weightsHash, e);
    if (e.m.kind === 'job' && e.m.slot === slot && e.m.clean && models.has(e.m.weightsHash) && ++seen === pick) {
      return [Object.assign({}, models.get(e.m.weightsHash), { t: 0 }), Object.assign({}, e, { t: 0 })];
    }
  }
  throw new Error('the tape has no block ' + pick + ' of slot ' + slot + ' with its model');
}

// From the first job whose model came before it, at times counted from there.
function playEvents(events) {
  const models = new Set();
  for (let i = 0; i < events.length; i++) {
    const e = events[i];
    if (e.m.kind === 'model') models.add(e.m.weightsHash);
    if (e.m.kind === 'job' && models.has(e.m.weightsHash)) {
      const from = events.slice(0, i).filter((x) => x.m.kind === 'model').map((x) => Object.assign({}, x, { t: 0 }));
      return from.concat(events.slice(i).map((x) => Object.assign({}, x, { t: x.t - e.t })));
    }
  }
  throw new Error('the tape has no job with its model');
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
  const steady = arg('--steady', null);
  const events = steady == null ? playEvents(tape.events) : steadyEvents(tape.events, Number(steady), Number(arg('--pick', 0)));
  const secs = Number(arg('--secs', steady == null ? Math.ceil(events[events.length - 1].t / 1000) + 5 : 600));
  const check = Number(arg('--check', 0));
  let ref = null;
  if (check > 0) {
    const nh = require('../../../src/shared/neb/nebhash2');
    const hdr = require('../../../src/shared/neb/header');
    const datasets = nh.parseDatasets(fs.readFileSync(arg('--dataset', 'neb-datasets.bin')));
    ref = { nh, hdr, datasets, models: new Map() };
  }
  const blocks = [];  // { height, slot, model, start, end, shares }
  const jobs = new Map();  // job_id -> { block, job }
  const checked = [0, 0];
  const badShares = [0, 0];
  let total = 0;
  let current = null;
  let started = null;
  // The play is one for every login: a miner that drops and logs in again (SRBMiner does, around its fee) gets the
  // target, the models and the job of now, and the tape goes on.
  const clients = new Set();
  const sentModels = [];  // the raw set_model lines played so far
  let lastJob = null;
  const broadcast = (o) => { for (const c of clients) c.send(o); };
  const play = () => {
    started = Date.now();
    for (const e of events) {
      setTimeout(() => {
        if (e.m.kind === 'model') {
          sentModels.push(e.msg);
          if (ref) ref.models.set(e.m.weightsHash, e.m);
          broadcast(e.msg);
          return;
        }
        const p = Object.assign({}, e.msg.params[0], {
          target, share_target: target, time_start: Math.floor(Date.now() / 1000) - 5, expiry: Math.floor(Date.now() / 1000) + 7200,
        });
        if ((steady == null && p.clean) || !current) {
          const now = Date.now();
          if (current) current.end = now;
          current = { height: p.height, slot: p.slot, model: p.weights_hash.slice(0, 8), start: now, end: null, shares: 0 };
          blocks.push(current);
          if (blocks.length > 1) blockLine(blocks[blocks.length - 2]);
        }
        jobs.set(String(p.job_id), { block: current, job: stratum.parseJob(p) });
        lastJob = { id: null, method: 'mining.notify', params: [Object.assign({}, p, { clean: true })] };
        broadcast({ id: null, method: 'mining.notify', params: [p] });
      }, e.t);
    }
    setTimeout(finish, secs * 1000);
    setInterval(() => {
      say('serve t=' + Math.round((Date.now() - started) / 1000) + ' shares ' + total + (current ? ' · block ' + current.height + ' slot ' + current.slot : ''));
    }, 10000);
  };
  const onSubmit = (p, extranonce1) => {
    const j = jobs.get(String(p[1]));
    if (!j) return;
    j.block.shares++;
    total++;
    const s = j.job.slot;
    if (!ref || checked[s] >= check) return;
    checked[s]++;
    const m = ref.models.get(j.job.weightsHash);
    const ds = ref.datasets[s];
    const header = ref.hdr.buildHeader(j.job, Buffer.from(extranonce1, 'hex'), Buffer.from(String(p[2]), 'hex'), p[3]);
    const r = ref.nh.shareEval(ref.nh.modelFromPacked(ds.arch, m.weights), ds, ref.hdr.attemptKey(header, p[4] >>> 0));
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
    const extranonce1 = crypto.randomBytes(4).toString('hex');
    const client = { send: (o) => sock.write(JSON.stringify(o) + '\n') };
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
          client.send({ id: msg.id, result: Object.assign({}, tape.subscribe, { extranonce1 }), error: null });
        } else if (msg.method === 'mining.authorize') {
          client.send({ id: msg.id, result: true, error: null });
          say('serve: ' + String(msg.params && msg.params[0]).slice(-24) + ' logged in');
          client.send({ id: null, method: 'mining.set_target', params: [target] });
          for (const mm of sentModels.slice(-4)) client.send(mm);
          if (lastJob) client.send(lastJob);
          clients.add(client);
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
    + ' · ' + events.filter((e) => e.m.kind === 'job').length + ' jobs · ' + secs + ' s · share target 2^-' + bits));
}

const cmd = process.argv[2];
if (cmd === 'record') record();
else if (cmd === 'serve') serve();
else {
  console.error('usage: nebreplay.js record|serve ...');
  process.exit(2);
}
