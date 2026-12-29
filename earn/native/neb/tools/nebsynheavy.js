#!/usr/bin/env node
'use strict';

// Remake vectors/model-kepler-heavy-syn.hex, a Kepler model with about half its samples live.
//
// From 00:00 to 00:18 UTC on 12 Dec 2026 the pool's Kepler models had 6,584 to 6,672 of 13,404 samples live, where
// they had 3,600 to 4,700 all day. None of those models was saved, so this makes one like them: the pool's model
// 16e39aed (block 33903, 4,193 live, vectors/model-kepler-light-16e39aed.hex) with the first 17 weights of output
// 0 of the last layer raised by 1. That leaves 6,723 live, and per live row about the same work as the pool's
// models: 9.4 of 32 outputs of the factored layer in error (10.0 on 16e39aed), 524 of 768 inputs not zero.
//
//   node earn/native/neb/tools/nebsynheavy.js --dataset neb-datasets.bin [--out file]

const fs = require('fs');
const path = require('path');
const nh = require('../../../src/shared/neb/nebhash2');
const { loadDatasets } = require('./pool');

function arg(name, fallback) {
  const i = process.argv.indexOf(name);
  return i > 0 && i + 1 < process.argv.length ? process.argv[i + 1] : fallback;
}

const vectors = path.join(__dirname, '..', 'vectors');
const ds = loadDatasets(arg('--dataset', 'neb-datasets.bin')).datasets[0];
const A = nh.archOf(ds.arch);
const light = fs.readFileSync(path.join(vectors, 'model-kepler-light-16e39aed.hex'), 'utf8').trim();
const m = nh.modelFromPacked(ds.arch, Buffer.from(light, 'hex'));
const L = A.layers[A.layers.length - 1];
let raised = 0;
for (let j = 0; j < L.cin && raised < 17; j++) {
  const f = L.wOff + j;
  if (m.w[f] < 7) {
    m.w[f]++;
    raised++;
  }
}
const hex = Buffer.from(nh.packWeights(m.w)).toString('hex');
const live = nh.liveSamples(m, ds).reduce((a, b) => a + b, 0);
const out = arg('--out', path.join(vectors, 'model-kepler-heavy-syn.hex'));
fs.writeFileSync(out, hex + '\n');
console.log(`${live} of ${ds.n} live · model ${nh.weightsHash(Buffer.from(hex, 'hex')).toString('hex').slice(0, 8)} · ${out}`);
