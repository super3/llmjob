#!/usr/bin/env node
'use strict';

// Save the pool's models to files, mining nothing. Each new model goes to
//   <out>/model-<kepler|tess>-<height>-<hash8>-<live>.hex
// in the form of vectors/model-*.hex (the packed weights in hex, then a newline), with a line a model:
//   model 0904a32e slot 0 · height 33800 · 6672 of 13404 live · 0.26% with 2 or fewer · 1.02% with 3 · saved ...
//
//   node earn/native/neb/tools/nebcapture.js --dataset neb-datasets.bin --pool host:port --address neb1… \
//       --out dir [--secs 600] [--min-live 0]
//
// --min-live N saves only Kepler models with at least N live samples (TESS ones are always saved, the first of
// each 10 only, as a heavy-model run needs a TESS model beside it).

const fs = require('fs');
const path = require('path');
const net = require('net');
const nh = require('../../../src/shared/neb/nebhash2');
const stratum = require('../../../src/shared/neb/stratum');
const { loadDatasets } = require('./pool');

function arg(name, fallback) {
  const i = process.argv.indexOf(name);
  return i > 0 && i + 1 < process.argv.length ? process.argv[i + 1] : fallback;
}

const say = (line) => console.log(new Date().toISOString().slice(11, 19) + ' ' + line);
const pct = (x) => (x * 100).toFixed(2) + '%';

function main() {
  const { datasets } = loadDatasets(arg('--dataset', 'neb-datasets.bin'));
  const [host, port] = String(arg('--pool', 'neb.rabidmining.com:3470')).split(':');
  const secs = Number(arg('--secs', 600));
  const out = arg('--out', '.');
  const minLive = Number(arg('--min-live', 0));
  fs.mkdirSync(out, { recursive: true });
  const seen = new Set();
  let height = 0;
  let tess = 0;
  let sock = null;
  let buf = '';
  let ending = false;
  setTimeout(() => {
    ending = true;
    if (sock) sock.destroy();
    process.exit(0);
  }, secs * 1000);
  const open = () => {
    buf = '';
    sock = net.connect({ host, port: Number(port) });
    sock.on('connect', () => sock.write(stratum.encode(stratum.buildSubscribe('llmjob-earn-tools'))));
    sock.on('error', (e) => say('capture: ' + e.message));
    sock.on('close', () => {
      if (!ending) setTimeout(open, 2000);
    });
    sock.on('data', onData);
  };
  function onData(chunk) {
    buf += String(chunk);
    let i;
    while ((i = buf.indexOf('\n')) >= 0) {
      const m = stratum.parseMessage(buf.slice(0, i));
      buf = buf.slice(i + 1);
      if (m.kind === 'subscribed') sock.write(stratum.encode(stratum.buildAuthorize(stratum.loginOf(arg('--address', ''), arg('--worker', 'capture')))));
      if (m.kind === 'login-fail' || m.kind === 'subscribe-fail') say('capture: ' + stratum.errorText(m.error));
      if (m.kind === 'job' && m.height) height = m.height;
      if (m.kind === 'model' && datasets[m.slot] && !seen.has(m.weightsHash)) {
        seen.add(m.weightsHash);
        const ds = datasets[m.slot];
        const live = nh.liveSamples(nh.modelFromPacked(ds.arch, m.weights), ds).reduce((a, b) => a + b, 0);
        const p = live / ds.n;
        const name = m.slot === 0 ? 'kepler' : 'tess';
        let saved = '';
        const keep = m.slot === 0 ? live >= minLive : tess++ % 10 === 0;
        if (keep) {
          const file = path.join(out, `model-${name}-${height}-${m.weightsHash.slice(0, 8)}-${live}.hex`);
          fs.writeFileSync(file, m.weights.toString('hex') + '\n');
          saved = ' · saved ' + path.basename(file);
        }
        say('model ' + m.weightsHash.slice(0, 8) + ' slot ' + m.slot + ' · height ' + height + ' · ' + live + ' of ' + ds.n
          + ' live · ' + pct(nh.candidateShare(p, 2)) + ' with 2 or fewer · ' + pct(nh.exactShare(p, 3)) + ' with 3' + saved);
      }
    }
  }
  open();
}

main();
