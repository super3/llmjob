#!/usr/bin/env node
'use strict';

// What a miner earned in one leg of a NEB + Pearl race, from the lines it exchanged with each pool.
//
// A leg runs one miner (ours with --neb-swap, ours on one coin, or SRBMiner's neb_tess + pearlhash) through two
// relays, earn/tuning/salad/sharetap.py, one a pool: every line both ways lands in a JSON-lines file. This reads
// the two files and prints the work the pools accepted, which prices every miner the same way:
//
//   NEB    each accepted share is worth 2^256 / target attempts, the target the pool had set when it was sent
//          (set_target, or set_difficulty's 2^256 / difficulty in the older protocol the pool gives SRBMiner).
//          A block takes the network's difficulty in attempts, so blocks = attempts / difficulty.
//   Pearl  each accepted share is worth 2^256 / target of its job (the notify's target, big-endian); a block takes
//          difficulty * 2^48 of that (shared/earnings.js), so blocks = work / (difficulty * 2^48).
//
// It also counts, from the NEB pool's notify lines, how long the leg's blocks of each dataset lasted.
//
//   node dualsum.js --neb neb.jsonl --prl prl.jsonl [--from EPOCH --to EPOCH] [--neb-diff D --prl-diff D]
//
// With the two difficulties it adds the blocks each coin's work is worth. One line of JSON, then a plain line.

const fs = require('fs');

function arg(name, fallback) {
  const i = process.argv.indexOf(name);
  return i > 0 && i + 1 < process.argv.length ? process.argv[i + 1] : fallback;
}

const TWO256 = 2n ** 256n;
// 2^256 / x as a float, for a BigInt x > 0.
const over = (x) => Number((TWO256 * 1000000n) / x) / 1e6;

function lines(file, from, to) {
  if (!file || !fs.existsSync(file)) return [];
  const out = [];
  for (const l of fs.readFileSync(file, 'utf8').split('\n')) {
    if (!l.trim()) continue;
    let r;
    try { r = JSON.parse(l); } catch (e) { continue; }
    if (r.t < from || r.t > to || r.line == null) continue;
    let msg;
    try { msg = JSON.parse(r.line); } catch (e) { continue; }
    out.push({ t: r.t, c: r.c, d: r.d, msg });
  }
  return out;
}

// A little-endian hex target (NEB, neb-pool/1) as a BigInt.
const leTarget = (h) => BigInt('0x' + (Buffer.from(h, 'hex').reverse().toString('hex') || '0'));

function neb(recs) {
  const target = new Map();        // connection -> BigInt target
  const sent = new Map();          // connection:id -> attempts the share is worth
  const res = { accepted: 0, rejected: 0, attempts: 0, slots: {}, blocks: [] };
  let last = null;
  for (const { t, c, d, msg } of recs) {
    const p = msg.params;
    if (d === 'down' && msg.method === 'mining.set_target' && Array.isArray(p)) target.set(c, leTarget(String(p[0])));
    if (d === 'down' && msg.method === 'mining.set_difficulty' && Array.isArray(p) && Number(p[0]) > 0) {
      target.set(c, TWO256 / BigInt(Math.max(1, Math.round(Number(p[0])))));
    }
    if (d === 'down' && msg.method === 'mining.notify') {
      // neb-pool/1: a job object; the older form: a list with the height at 9 and the slot at 11.
      const j = p && !Array.isArray(p) ? p : (Array.isArray(p) && p[0] && typeof p[0] === 'object' ? p[0] : null);
      const parent = j ? j.parent : Array.isArray(p) ? p[1] : null;
      const slot = j ? j.slot : Array.isArray(p) ? p[11] : null;
      const height = j ? j.height : Array.isArray(p) ? p[9] : null;
      if (parent && (!last || last.parent !== parent)) {
        if (last) res.blocks.push({ height: last.height, slot: last.slot, secs: t - last.t });
        last = { parent, slot, height, t };
      }
    }
    if (d === 'up' && msg.method === 'mining.submit' && target.has(c)) sent.set(c + ':' + msg.id, over(target.get(c)));
    if (d === 'down' && msg.id != null && sent.has(c + ':' + msg.id)) {
      const k = c + ':' + msg.id;
      if (msg.result === true && !msg.error) {
        res.accepted++;
        res.attempts += sent.get(k);
        const s = last ? String(last.slot) : '?';
        res.slots[s] = (res.slots[s] || 0) + sent.get(k);
      } else res.rejected++;
      sent.delete(k);
    }
  }
  // The block the leg ended in, to the leg's last line.
  if (last && recs.length) res.blocks.push({ height: last.height, slot: last.slot, secs: recs[recs.length - 1].t - last.t });
  for (const b of res.blocks) {
    const s = String(b.slot);
    res['secs' + s] = (res['secs' + s] || 0) + b.secs;
  }
  res.blockCount = res.blocks.length;
  delete res.blocks;
  return res;
}

function prl(recs) {
  const jobs = new Map();          // job id -> work a share of it is worth
  const sent = new Map();
  const res = { accepted: 0, rejected: 0, work: 0 };
  for (const { c, d, msg } of recs) {
    const p = msg.params;
    if (d === 'down' && msg.method === 'mining.notify' && p && p.job_id && p.target) {
      jobs.set(String(p.job_id), over(BigInt('0x' + p.target)));
    }
    if (d === 'up' && msg.method === 'mining.submit') {
      const id = Array.isArray(p) ? p[1] : p && (p.job_id || p.jobId);
      if (jobs.has(String(id))) sent.set(c + ':' + msg.id, jobs.get(String(id)));
    }
    if (d === 'down' && msg.id != null && sent.has(c + ':' + msg.id)) {
      const k = c + ':' + msg.id;
      if (msg.result === true && !msg.error) {
        res.accepted++;
        res.work += sent.get(k);
      } else res.rejected++;
      sent.delete(k);
    }
  }
  return res;
}

function main() {
  const from = Number(arg('--from', 0));
  const to = Number(arg('--to', Infinity));
  const n = neb(lines(arg('--neb'), from, to));
  const p = prl(lines(arg('--prl'), from, to));
  const out = { secs: Number.isFinite(to) && from ? to - from : null, neb: n, prl: p };
  const nd = Number(arg('--neb-diff', 0));
  const pd = Number(arg('--prl-diff', 0));
  if (nd) out.nebBlocks = n.attempts / nd;
  if (pd) out.prlBlocks = p.work / (pd * 2 ** 48);
  console.log(JSON.stringify(out));
  console.log('neb ' + n.accepted + ' accepted, ' + n.rejected + ' rejected, ' + n.attempts.toExponential(4) + ' attempts · prl '
    + p.accepted + ' accepted, ' + p.rejected + ' rejected, ' + p.work.toExponential(4) + ' work');
}

if (require.main === module) main();
module.exports = { neb, prl, leTarget };
