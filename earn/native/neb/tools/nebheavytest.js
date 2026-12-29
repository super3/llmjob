#!/usr/bin/env node
'use strict';

// Check a core's combined scan on the recorded Kepler models, heavy and light, each beside the recorded TESS model,
// against the reference, on a card.
//
//   node earn/native/neb/tools/nebheavytest.js --addon <file.node> --dataset neb-datasets.bin [--count 262144]
//       [--tickets 256] [--device 0]
//
// For each pair of models: a stretch of `count` nonces at two targets (every ticket meets the first, about half the
// second), whose hits and count evaluated must be exactly the reference's; then `tickets` of the attempts evaluated,
// taken in turn from each count of live samples, each scanned alone at its own ticket (a hit) and one less (no hit), so the
// core's ticket is the reference's bit for bit. On the heavy model (model-kepler-heavy-syn.hex, half its samples live)
// the core must take attempts with 3 or more live samples in full (setModel's `heavy`), and on the light one
// (model-kepler-light-16e39aed.hex) none. Exit 0 when every check passes.

const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { nebCoreFactory, coverage, scanRange, hitList, heavyPick, ALL_ONES } = require('../../../src/main/nebCore');
const nh = require('../../../src/shared/neb/nebhash2');
const hdr = require('../../../src/shared/neb/header');
const { loadDatasets } = require('./pool');

function arg(name, fallback) {
  const i = process.argv.indexOf(name);
  return i > 0 && i + 1 < process.argv.length ? process.argv[i + 1] : fallback;
}

const VECTORS = path.join(__dirname, '..', 'vectors');
const TESS = 'model-tess-light-28bc4740.hex';
const PAIRS = [['heavy', 'model-kepler-heavy-syn.hex', true], ['light', 'model-kepler-light-16e39aed.hex', false]];
// Nonces a scan of the stretch: no more hits than a scan keeps, even when every attempt is evaluated and hits.
const PIECE = 4096;
const HALF = Buffer.concat([Buffer.alloc(31, 0xff), Buffer.from([0x7f])]);

function weightsOf(ds, file) {
  const packed = Buffer.from(fs.readFileSync(path.join(VECTORS, file), 'utf8').trim(), 'hex');
  const w = nh.modelFromPacked(ds.arch, packed).w;
  return { m: { arch: ds.arch, w: Int8Array.from(w) }, weights: Buffer.from(w.buffer, w.byteOffset, w.length) };
}

const le = (v) => Buffer.from(v.toString(16).padStart(64, '0'), 'hex').reverse();

async function main() {
  const env = Object.assign({}, process.env);
  const addon = arg('--addon', null);
  if (addon) env.NEB_CORE_PATH = path.resolve(addon);
  const factory = nebCoreFactory({ env, log: (level, line) => { if (level !== 'info') console.log(level + ': ' + line); } });
  if (!factory) return 1;
  const count = Number(arg('--count', 2 ** 18));
  const ticketCount = Number(arg('--tickets', 256));
  const { datasets } = loadDatasets(arg('--dataset', 'neb-datasets.bin'));
  const core = factory.createCore(Number(arg('--device', factory.devices[0].index)));
  let ok = true;
  const say = (pass, text) => {
    ok = ok && pass;
    console.log((pass ? 'PASS ' : 'FAIL ') + text);
  };
  try {
    datasets.forEach((ds, slot) => core.setDataset(slot, ds.arch, ds.values, ds.labels));
    const tess = weightsOf(datasets[1], TESS);
    const info1 = await core.setModel(1, tess.weights);
    const second = { m: tess.m, ds: datasets[1], cover: coverage(nh.liveSamples(tess.m, datasets[1]), info1.maxLive, 0, null, info1.heavy) };
    for (const [name, file, heavy] of PAIRS) {
      const kep = weightsOf(datasets[0], file);
      const info = await core.setModel(0, kep.weights);
      const model = { m: kep.m, ds: datasets[0], cover: coverage(nh.liveSamples(kep.m, datasets[0]), info.maxLive, 0, null, info.heavy) };
      // The card's choice must be nebCore.js heavyPick's, the same model of the costs.
      const want = heavyPick(info.live, info.samples);
      say((heavy ? info.heavy >= 3 : !info.heavy) && (info.heavy || 0) === want, name + ' setModel: ' + info.live + ' of ' + info.samples
        + ' live · heavy ' + (info.heavy || 0) + ', heavyPick ' + want);
      const header = crypto.randomBytes(hdr.HEADER_BYTES);
      const start = 2 ** 24 - (count >> 1);
      let tickets = [];
      for (const target of [ALL_ONES, HALF]) {
        const want = { hits: [], evaluated: 0, tickets: target === ALL_ONES ? [] : null };
        scanRange({ header, target }, model, start, start + count, want, second);
        if (want.tickets) tickets = want.tickets;
        // A scan keeps at most 4,096 hits (NB_MAX_HITS), so the stretch goes in pieces that have fewer.
        const res = { evaluated: 0 };
        let mine = [];
        for (let at = 0; at < count; at += PIECE) {
          const part = await core.scan({ slot: 0, slot2: 1, header, target, start: start + at, count: Math.min(PIECE, count - at), maxHits: PIECE });
          mine = mine.concat(hitList(part));
          res.evaluated += part.evaluated;
        }
        const same = mine.length === want.hits.length && mine.every((n, i) => n === want.hits[i]) && res.evaluated === want.evaluated;
        say(same, name + ' ' + (target === ALL_ONES ? 'all' : 'half') + ': ' + mine.length + ' hits, the reference has ' + want.hits.length
          + ' · ' + res.evaluated + ' evaluated, the reference ' + want.evaluated + ' of ' + count);
      }
      // The attempts by their live samples in slot 0, most first.
      const live0 = (nonce) => {
        const key = hdr.attemptKey(header, nonce);
        return nh.shareIndices(key, datasets[0].n, 0).filter((i) => model.cover.rowOf[i]).length;
      };
      const kinds = {};
      // Turn about from each count of live samples, so 3s, 4s and the table's 0 to 2 are all checked.
      const groups = new Map();
      for (const t of tickets) {
        const n = live0(t.nonce);
        if (!groups.has(n)) groups.set(n, []);
        groups.get(n).push({ t, n });
      }
      const order = [...groups.keys()].sort((a, b) => b - a).map((n) => groups.get(n));
      const pick = [];
      for (let i = 0; pick.length < ticketCount && order.some((g) => g.length > i); i++) {
        for (const g of order) if (i < g.length && pick.length < ticketCount) pick.push(g[i]);
      }
      let wrong = 0;
      for (const { t, n } of pick) {
        kinds[n] = (kinds[n] || 0) + 1;
        const at = BigInt('0x' + Buffer.from(t.ticket).reverse().toString('hex'));
        const one = (target) => core.scan({ slot: 0, slot2: 1, header, target, start: t.nonce, count: 1, maxHits: 1 });
        const hit = await one(le(at));
        const miss = at > 0n ? await one(le(at - 1n)) : { hits: Buffer.alloc(0) };
        if (hit.hits.length !== 4 || miss.hits.length !== 0) wrong++;
      }
      say(!wrong && pick.length > 0, name + ' tickets: ' + (pick.length - wrong) + ' of ' + pick.length + ' bit for bit · by live samples in slot 0: '
        + Object.keys(kinds).map((k) => k + ':' + kinds[k]).join(' '));
    }
  } finally {
    core.close();
  }
  console.log(ok ? 'PASS' : 'FAIL');
  return ok ? 0 : 1;
}

main().then((code) => { process.exitCode = code; }, (e) => {
  console.error('nebheavytest: ' + ((e && e.stack) || e));
  process.exitCode = 1;
});
