'use strict';

const fs = require('fs');
const path = require('path');
const nc = require('../src/main/nebCore');
const nh = require('../src/shared/neb/nebhash2');
const hdr = require('../src/shared/neb/header');

const VEC_DIR = path.join(__dirname, '..', 'native', 'neb', 'vectors');
const VECTORS = fs.readFileSync(path.join(VEC_DIR, 'nebhash2.txt'), 'utf8');
const PACKED = Buffer.from(fs.readFileSync(path.join(VEC_DIR, 'syn2-trained.hex'), 'utf8').trim(), 'hex');
// The check dataset, and its first 256 samples: the same mix of live and dead, and quick to go through.
const FULL = nc.checkDataset();
const DS = { arch: FULL.arch, n: 256, values: FULL.values.subarray(0, 256 * 784), labels: FULL.labels.subarray(0, 256) };
// The chain's vectors for the first two model states.
const TWO_STEPS = VECTORS.split('\n').filter((l) => !/^(share|state) \d+ [2-9] /.test(l)).join('\n');
const WEIGHTS = nh.modelFromPacked(nh.KEP1, PACKED).w;
const HEADER = Buffer.alloc(80, 3);

// The reference in JavaScript is slow, and slower still under the whole suite's coverage.
jest.setTimeout(120000);

function work(over = {}) {
  return { slot: 0, header: HEADER, target: nc.ALL_ONES, start: 0, count: 64, maxHits: 64, ...over };
}

function cpuCore() {
  const core = new nc.CpuCore({ device: 2 });
  core.setDataset(0, DS.arch, DS.values, DS.labels);
  return core;
}

describe('the check dataset', () => {
  test('5 samples in 8 are dead on the trained model', () => {
    const live = nh.liveSamples({ arch: nh.KEP1, w: WEIGHTS }, FULL);
    expect(live.reduce((a, b) => a + b, 0)).toBe(768);
    expect(Array.from(live.subarray(0, 8))).toEqual([0, 0, 0, 0, 0, 1, 1, 1]);
  });
});

describe('readWork', () => {
  test('takes well-formed work', () => {
    expect(nc.readWork(work())).toEqual(Object.assign(work(), { slot2: null }));
    expect(nc.readWork(work({ slot2: 1 })).slot2).toBe(1);
    expect(() => nc.readWork(work({ slot2: 0 }))).toThrow('slot2 must be another dataset slot');
    expect(nc.readWork(work({ maxHits: -1 })).maxHits).toBe(0);
    expect(nc.readWork(work({ start: 2 ** 32 - 1, count: 1 })).start).toBe(2 ** 32 - 1);
  });

  test('refuses the rest', () => {
    expect(() => nc.readWork()).toThrow('header must be 80 bytes');
    expect(() => nc.readWork(work({ header: Buffer.alloc(79) }))).toThrow('header must be 80 bytes');
    expect(() => nc.readWork(work({ target: 'ff' }))).toThrow('target must be 32 bytes');
    expect(() => nc.readWork(work({ target: Buffer.alloc(31) }))).toThrow('target must be 32 bytes');
    expect(() => nc.readWork(work({ start: -1 }))).toThrow('start must be a 32-bit nonce');
    expect(() => nc.readWork(work({ start: 2 ** 32 }))).toThrow('start must be a 32-bit nonce');
    expect(() => nc.readWork(work({ start: 1.5 }))).toThrow('start must be a 32-bit nonce');
    expect(() => nc.readWork(work({ count: 0 }))).toThrow('start + count passes 2^32');
    expect(() => nc.readWork(work({ count: 1.5 }))).toThrow('start + count passes 2^32');
    expect(() => nc.readWork(work({ start: 2 ** 32 - 1, count: 2 }))).toThrow('start + count passes 2^32');
  });
});

describe('hits', () => {
  test('packHits keeps maxHits nonces, little-endian, and says when there were more', () => {
    const r = nc.packHits([7, 0xdeadbeef, 9], 2, 11);
    expect(r).toEqual({ hits: Buffer.from('07000000efbeadde', 'hex'), overflow: true, evaluated: 11 });
    expect(nc.packHits([7], 2, 1).overflow).toBe(false);
    expect(nc.hitList({ hits: Buffer.from('0900000007000000ff', 'hex') })).toEqual([7, 9]);
  });
});

describe('the CPU core', () => {
  test('says what it is', () => {
    expect(new nc.CpuCore().device).toEqual({ index: 0, name: 'CPU (reference)', vendor: 'cpu' });
    expect(cpuCore().device.index).toBe(2);
    expect(nc.cpuAddon.devices()).toEqual([{ index: 0, name: 'CPU (reference)' }]);
    expect(nc.cpuAddon.createCore({ device: 1 }).device.index).toBe(1);
    expect(nc.cpuAddon.NEB_API).toBe(nc.API);
  });

  test('setModel reports the live samples; a scan evaluates only the attempts with at most 2', async () => {
    const core = cpuCore();
    expect(await core.setModel(0, Buffer.from(WEIGHTS.buffer))).toEqual({
      samples: 256, live: 96, maxLive: 2, entries: 0, tableBytes: 0, cpuMs: 0, gpuMs: 0, freeBytes: 0, totalBytes: 0, tripleBytes: 0,
      sparse: 0, sparseMax: 0, heavy: 0,
    });
    const live = nh.liveSamples({ arch: nh.KEP1, w: WEIGHTS }, DS);
    const few = [];
    for (let n = 0; n < 300; n++) if (nh.liveCount(hdr.attemptKey(HEADER, n), live) <= 2) few.push(n);
    expect(few.length).toBeGreaterThan(2);
    const all = await core.scan(work({ count: 300, maxHits: 300 }));
    expect(nc.hitList(all)).toEqual(few);
    expect(all.evaluated).toBe(few.length);
    expect(all.overflow).toBe(false);
    // A target nothing meets: the same attempts evaluated, no hit.
    const none = await core.scan(work({ count: 300, target: Buffer.alloc(32) }));
    expect(none).toEqual({ hits: Buffer.alloc(0), overflow: false, evaluated: few.length });
    // maxHits cuts the list and sets overflow.
    const cut = await core.scan(work({ count: 300, maxHits: 1 }));
    expect(nc.hitList(cut)).toEqual([few[0]]);
    expect(cut.overflow).toBe(true);
  }, 60000);

  test('buildTriples adds the attempts with 3 live samples among the rows it covers', async () => {
    const core = cpuCore();
    await core.setModel(0, WEIGHTS);
    const live = nh.liveSamples({ arch: nh.KEP1, w: WEIGHTS }, DS);
    const before = nc.hitList(await core.scan(work({ count: 200, maxHits: 200 })));
    expect(await core.buildTriples(0, 5000, 0)).toEqual({ rows: 96, entries: 0, tableBytes: 0, ms: 0 });
    const after = nc.hitList(await core.scan(work({ count: 200, maxHits: 200 })));
    const want = [];
    for (let n = 0; n < 200; n++) if (nh.liveCount(hdr.attemptKey(HEADER, n), live) <= 3) want.push(n);
    expect(after).toEqual(want);
    expect(after.length).toBeGreaterThan(before.length);
    // Half the rows: only the triples whose three rows are all among them.
    expect((await core.buildTriples(0, 48, 0)).rows).toBe(48);
    const some = nc.hitList(await core.scan(work({ count: 200, maxHits: 200 })));
    expect(some.length).toBeGreaterThanOrEqual(before.length);
    expect(some.length).toBeLessThan(after.length);
    // A new model drops the table.
    await core.setModel(0, WEIGHTS);
    expect(nc.hitList(await core.scan(work({ count: 200, maxHits: 200 })))).toEqual(before);
    await expect(new nc.CpuCore().buildTriples(0, 1, 0)).rejects.toThrow('the slot has no dataset');
  }, 120000);

  test('evalKeys gives the reference\'s digest and ticket', async () => {
    const core = cpuCore();
    await core.setModel(0, WEIGHTS);
    const keys = Buffer.concat([Buffer.alloc(32, 1), Buffer.alloc(32, 2), Buffer.alloc(5)]);
    const out = await core.evalKeys(0, keys);
    expect(out.length).toBe(128);
    const r = nh.shareEval({ arch: nh.KEP1, w: WEIGHTS }, DS, Buffer.alloc(32, 2));
    expect(out.subarray(64).equals(Buffer.concat([r.digest, r.ticket]))).toBe(true);
  });

  test('refuses a slot with no dataset or no model, and anything after close', async () => {
    const core = new nc.CpuCore();
    await expect(core.setModel(0, WEIGHTS)).rejects.toThrow('the slot has no dataset');
    core.setDataset(0, DS.arch, DS.values, DS.labels);
    await expect(core.scan(work())).rejects.toThrow('the slot has no model');
    await expect(core.evalKeys(0, Buffer.alloc(32))).rejects.toThrow('the slot has no model');
    await expect(core.scan({})).rejects.toThrow('header must be 80 bytes');
    await core.setModel(0, WEIGHTS);
    const running = core.scan(work({ count: 1000 }));
    core.close();
    await expect(running).rejects.toThrow('the core is closed');
    await expect(core.scan(work())).rejects.toThrow('the core is closed');
    expect(() => core.setDataset(0, DS.arch, DS.values, DS.labels)).toThrow('the core is closed');
  });
});

describe('coverage', () => {
  const live = Uint8Array.from([0, 1, 1, 0, 1, 0, 0, 0]);

  test('numbers the live samples as rows, from 1, in dataset order', () => {
    const c = nc.coverage(live, 2, 0);
    expect(Array.from(c.rowOf)).toEqual([0, 1, 2, 0, 3, 0, 0, 0]);
    expect(c).toMatchObject({ rows: 3, maxLive: 2, tripleRows: 0 });
  });

  test('the share evaluated is the pairs, plus the triples whose rows the table covers', () => {
    const p = 3 / 8;
    expect(nc.coveredShare(nc.coverage(live, 2, 0))).toBeCloseTo(nh.candidateShare(p, 2), 12);
    expect(nc.coveredShare(nc.coverage(live, 1, 0))).toBeCloseTo(nh.candidateShare(p, 1), 12);
    expect(nc.coveredShare(nc.coverage(live, 2, 3))).toBeCloseTo(nh.candidateShare(p, 3), 12);
    expect(nc.coveredShare(nc.coverage(live, 2, 1))).toBeCloseTo(nh.candidateShare(p, 2) + nh.exactShare(p, 3) / 27, 12);
    expect(nc.coveredShare(nc.coverage(new Uint8Array(8), 2, 0))).toBe(1);
  });

  test('sparse rows: kept out of the numbering, and 3 live samples with a sparse one among them are evaluated', () => {
    const c = nc.coverage(live, 2, 0, Uint8Array.from([0, 0, 1, 0, 0, 0, 0, 0]));
    expect(Array.from(c.rowOf)).toEqual([0, 1, nc.SPARSE_ROW, 0, 2, 0, 0, 0]);
    expect(c).toMatchObject({ rows: 2, sparse: 1, maxLive: 2, tripleRows: 0 });
    // Dead 5 in 8, dense 2 in 8, sparse 1 in 8: up to 2 live rows, or 3 with a sparse one among them.
    const exactly = (k) => [1, 16, 120, 560][k] * (3 / 8) ** k * (5 / 8) ** (16 - k);
    const want = exactly(0) + exactly(1) + exactly(2) + 560 * (5 / 8) ** 13 * ((3 / 8) ** 3 - (2 / 8) ** 3);
    expect(nc.coveredShare(c)).toBeCloseTo(want, 12);
    // With a triple table over both dense rows every attempt with 3 live samples is evaluated.
    c.tripleRows = 2;
    expect(nc.coveredShare(c)).toBeCloseTo(exactly(0) + exactly(1) + exactly(2) + exactly(3), 12);
    // A sparse flag on a dead sample means nothing.
    expect(nc.coverage(live, 2, 0, Uint8Array.from([1, 0, 0, 0, 0, 0, 0, 0])).sparse).toBe(0);
  });

  test('sparseSamples marks the live samples with few gradient entries; evaluates takes 3 live with one of them', () => {
    const m = { arch: nh.KEP1, w: WEIGHTS };
    const liveOf = nh.liveSamples(m, DS);
    expect(Array.from(nc.sparseSamples(m, DS, 0))).toEqual(new Array(DS.n).fill(0));
    expect(Array.from(nc.sparseSamples(m, DS, 1e9))).toEqual(Array.from(liveOf));
    // A threshold that takes some of the live samples and leaves the rest.
    let max = 256;
    let some = nc.sparseSamples(m, DS, max);
    while (some.reduce((a, b) => a + b, 0) < 8) some = nc.sparseSamples(m, DS, max *= 2);
    const kept = some.reduce((a, b) => a + b, 0);
    expect(kept).toBeLessThan(96);
    const c = nc.coverage(liveOf, 2, 0, some);
    expect(c.rows + c.sparse).toBe(96);
    const seen = {};
    for (let n = 0; n < 3000; n++) {
      const key = hdr.attemptKey(HEADER, n);
      const rows = nh.shareIndices(key, DS.n).map((i) => c.rowOf[i]).filter((r) => r);
      const thin = rows.filter((r) => r === nc.SPARSE_ROW).length;
      const want = rows.length <= 2 || (rows.length === 3 && thin > 0);
      seen[rows.length + (thin ? 's' : '')] = true;
      expect(nc.evaluates(c, key)).toBe(want);
    }
    expect(seen['3s'] && seen['3'] && seen['2s'] && seen['2'] && seen['4s']).toBe(true);
  }, 120000);

  test('evaluates: at most maxLive live samples, or exactly 3 that the triple table covers', () => {
    const all = nc.coverage(nh.liveSamples({ arch: nh.KEP1, w: WEIGHTS }, DS), 2, 0);
    const counts = {};
    for (let n = 0; n < 400; n++) {
      const key = hdr.attemptKey(HEADER, n);
      const rows = nh.shareIndices(key, DS.n).map((i) => all.rowOf[i]).filter((r) => r);
      const kind = rows.length <= 2 ? 'few' : rows.length === 3 ? (Math.max(...rows) <= 48 ? 'low3' : 'high3') : 'many';
      counts[kind] = (counts[kind] || 0) + 1;
      expect(nc.evaluates(all, key)).toBe(kind === 'few');
      expect(nc.evaluates(Object.assign({}, all, { tripleRows: 48 }), key)).toBe(kind === 'few' || kind === 'low3');
      expect(nc.evaluates(Object.assign({}, all, { tripleRows: 96 }), key)).toBe(kind !== 'many');
    }
    expect(Object.keys(counts).sort()).toEqual(['few', 'high3', 'low3', 'many']);
  });

  test('heavyPick: the path an RTX 4090 measured fastest at each share of a Kepler model live', () => {
    // Kepler models of 13,404 samples beside the TESS model of 11 Dec, 12 Dec 2026: attempts evaluated a
    // second, in millions, with the table alone, with 3 live rows in full and with 3 and 4.
    const measured = [
      [4211, 1367, 521, 388], [4850, 743, 489, 369], [5143, 529, 466, 367], [5327, 419, 433, 364],
      [5439, 361, 415, 360], [5800, 216, 348, 347], [6248, 107, 260, 331], [6723, 47, 167, 278],
    ];
    for (const [live, ...rates] of measured) {
      const pick = nc.heavyPick(live, 13404);
      const got = rates[[0, 3, 4].indexOf(pick)];
      // As fast as the best path, within the runs' spread (0.5%).
      expect(got).toBeGreaterThanOrEqual(Math.max(...rates) * 0.995);
    }
    expect([4211, 5143, 5327, 5439, 5800, 6248, 6723].map((live) => nc.heavyPick(live, 13404))).toEqual([0, 0, 3, 3, 3, 4, 4]);
    // The pool's light models of 11 Dec and the heavy ones of 12 Dec.
    expect(nc.heavyPick(4193, 13404)).toBe(0);
    expect(nc.heavyPick(6584, 13404)).toBe(4);
    // Dearer heavy attempts push the change to more live samples.
    expect(nc.heavyPick(5327, 13404, Object.assign({}, nc.HEAVY_COST, { three: 200, four: 200 }))).toBe(0);
  });

  test('heavy: in a combined scan, up to that many live samples, while the slot has no table but the pairs', () => {
    const live = nh.liveSamples({ arch: nh.KEP1, w: WEIGHTS }, DS);
    const c = nc.coverage(live, 2, 0, null, 3);
    expect(nc.heavyNow(c)).toBe(3);
    expect(nc.heavyNow(nc.coverage(live, 2, 0))).toBe(0);
    expect(nc.heavyNow(Object.assign({}, c, { tripleRows: 48 }))).toBe(0);
    expect(nc.heavyNow(Object.assign({}, c, { sparse: 5 }))).toBe(0);
    expect(nc.heavyNow(Object.assign({}, c, { maxLive: 1 }))).toBe(0);
    const seen = {};
    for (let n = 0; n < 400; n++) {
      const key = hdr.attemptKey(HEADER, n);
      const k = nh.shareIndices(key, DS.n).filter((i) => c.rowOf[i]).length;
      seen[Math.min(k, 4)] = true;
      expect(nc.evaluates(c, key)).toBe(k <= 2);
      expect(nc.evaluates(c, key, 0, true)).toBe(k <= 3);
      expect(nc.evaluates(Object.assign({}, c, { maxLive: 1 }), key, 0, true)).toBe(k <= 1);
    }
    expect(seen[2] && seen[3] && seen[4]).toBe(true);
  });

  test('targetFor: a 256-bit little-endian target a given fraction of tickets meet', () => {
    expect(nc.targetFor(1).equals(nc.ALL_ONES)).toBe(true);
    expect(nc.targetFor(7).equals(nc.ALL_ONES)).toBe(true);
    expect(nc.targetFor(0.5).toString('hex')).toBe('ff'.repeat(31) + '7f');
    expect(nc.targetFor(2 ** -32).toString('hex')).toBe('ff'.repeat(28) + '00000000');
  });
});

describe('nebCoreFactory', () => {
  const logs = () => {
    const lines = [];
    return { lines, log: (level, line) => lines.push(level + ' ' + line) };
  };
  const good = { NEB_API: 1, devices: () => [{ index: 0, name: 'Card' }], createCore: jest.fn(({ device }) => ({ device })) };
  const missing = () => { throw Object.assign(new Error('not there'), { code: 'MODULE_NOT_FOUND' }); };

  test('NEB_CORE=cpu is the CPU core', () => {
    const l = logs();
    const f = nc.nebCoreFactory({ env: { NEB_CORE: ' CPU ' }, log: l.log });
    expect(f.label).toBe('cpu');
    expect(f.file).toBeNull();
    expect(f.createCore(3).device.index).toBe(3);
    expect(l.lines).toEqual(['info NEB core: the CPU reference (NEB_CORE=cpu). For tests, not for mining.']);
  });

  test('looks beside the app, then in the dev tree; the first core that sees a card wins', () => {
    const l = logs();
    const tried = [];
    const f = nc.nebCoreFactory({
      env: {}, log: l.log, execPath: path.join('/app', 'earn'), resourcesPath: path.join('/app', 'resources'),
      require: (file) => { tried.push(file); if (file.endsWith(path.join('build', 'neb_cuda.node'))) return good; return missing(); },
    });
    expect(tried.slice(0, 3)).toEqual([
      path.join('/app', 'resources', 'native', 'neb_cuda.node'), path.join('/app', 'neb_cuda.node'), path.join('/app', 'native', 'neb_cuda.node'),
    ]);
    expect(f.label).toBe('neb_cuda');
    expect(f.devices).toEqual([{ index: 0, name: 'Card' }]);
    expect(f.createCore(4)).toEqual({ device: 4 });
    expect(l.lines).toEqual(['info NEB core: ' + f.file + ' · 1 card']);
  });

  test('the rig\'s own maker is tried first, and "cards" is plural', () => {
    const tried = [];
    const two = Object.assign({}, good, { devices: () => [{ index: 0 }, { index: 1 }] });
    const l = logs();
    const f = nc.nebCoreFactory({ env: {}, vendor: 'amd', log: l.log, require: (file) => { tried.push(path.basename(file)); return two; } });
    expect(tried).toEqual(['neb_hip.node']);
    expect(f.label).toBe('neb_hip');
    expect(l.lines[0]).toMatch(/ · 2 cards$/);
    nc.nebCoreFactory({ env: {}, vendor: 'intel', require: (file) => { tried.push(path.basename(file)); return good; } });
    expect(tried[1]).toBe('neb_cuda.node');
  });

  test('NEB_CORE_PATH tries that file alone', () => {
    const tried = [];
    const l = logs();
    expect(nc.nebCoreFactory({ env: { NEB_CORE_PATH: '/x/core.node' }, log: l.log, require: (file) => { tried.push(file); return missing(); } })).toBeNull();
    expect(tried).toEqual(['/x/core.node']);
    expect(l.lines).toEqual(['error NEB core: none found (NEB_CORE_PATH=/x/core.node)']);
  });

  test('says why each file that loaded was refused', () => {
    const l = logs();
    const files = {
      'neb_cuda.node': [() => { throw new Error('libcuda missing'); }, () => ({}), () => ({ NEB_API: 2, devices: () => [], createCore: () => {} })],
      'neb_hip.node': [() => ({ NEB_API: 1, devices: () => { throw new Error('no driver'); }, createCore: () => {} }),
        () => ({ NEB_API: 1, devices: () => [], createCore: () => {} }), () => ({ NEB_API: 1, devices: () => 5, createCore: () => {} }),
        () => null],
    };
    const f = nc.nebCoreFactory({
      env: {}, log: l.log, execPath: path.join('/app', 'earn'), resourcesPath: path.join('/app', 'res'),
      require: (file) => { const q = files[path.basename(file)]; return q.length ? q.shift()() : missing(); },
    });
    expect(f).toBeNull();
    expect(l.lines.map((s) => s.replace(/NEB core: \S+node /, 'NEB core: FILE '))).toEqual([
      'warn NEB core: FILE would not load: libcuda missing', 'warn NEB core: FILE is not a NEB core',
      'warn NEB core: FILE speaks NEB core API 2, this miner 1', 'warn NEB core: FILE could not list its cards: no driver',
      'warn NEB core: FILE found no card', 'warn NEB core: FILE found no card', 'warn NEB core: FILE is not a NEB core',
      'error NEB core: none found (looked for neb_cuda.node, neb_hip.node beside the app and in earn/native/neb/build)',
    ]);
  });

  test('with nothing given it reads the process\'s own environment and says nothing', () => {
    const before = process.env.NEB_CORE;
    process.env.NEB_CORE = 'cpu';
    try {
      expect(nc.nebCoreFactory().label).toBe('cpu');
    } finally {
      if (before === undefined) delete process.env.NEB_CORE; else process.env.NEB_CORE = before;
    }
    expect(nc.nebCoreFactory({ env: {}, require: missing })).toBeNull();
    // And Node's own loader when none is given: a file that is not there is passed over.
    expect(nc.nebCoreFactory({ env: { NEB_CORE_PATH: path.join(__dirname, 'no-such-core.node') } })).toBeNull();
  });
});

describe('verifyCore', () => {
  test('parseVectors reads one architecture\'s shares, by step', () => {
    const steps = nc.parseVectors(VECTORS, nh.KEP1);
    expect(steps.map((s) => s.shares.length)).toEqual([32, 1, 3, 32, 17, 2]);
    expect(steps[0].shares[0].digest).toBe('c904bc03b52554035df36f03cd196903fced9e03111b9803c3a3980380a9a603');
    expect(nc.parseVectors('', nh.KEP1)).toEqual([]);
  });

  test('a core that keeps sparse rows passes when it says how sparse, and fails the full check when it miscounts them', async () => {
    const m = { arch: nh.KEP1, w: WEIGHTS };
    let max = 256;
    while (nc.sparseSamples(m, DS, max).reduce((a, b) => a + b, 0) < 8) max *= 2;
    const core = new nc.CpuCore({ sparseMax: max });
    const opts = { ds: DS, weights: WEIGHTS, exactCount: 64, bigCount: 512, scanCount: 512, fullCount: 4, tripleRows: 0 };
    const r = await nc.verifyCore(core, opts);
    expect(r.checks.filter((c) => !c.ok)).toEqual([]);
    expect(r.info.sparse).toBeGreaterThanOrEqual(8);
    expect(r.info.sparseMax).toBe(max);
    expect(r.info.live).toBe(96);
    expect(r.checks.find((c) => c.name === 'full').detail).toMatch(/sparse rows, the reference has \d+$/);
    // The same core reporting no count of them.
    const liar = new nc.CpuCore({ sparseMax: max });
    const setModel = liar.setModel.bind(liar);
    liar.setModel = async (slot, weights) => Object.assign(await setModel(slot, weights), { sparse: undefined });
    const bad = await nc.verifyCore(liar, opts);
    expect(bad.checks.find((c) => c.name === 'full').ok).toBe(false);
    expect(bad.checks.find((c) => c.name === 'full').detail).toMatch(/ 0 sparse rows, the reference has [1-9]/);
  }, 240000);

  test('the CPU core passes every check', async () => {
    let clock = 0;
    const r = await nc.verifyCore(cpuCore(), { ds: DS, weights: WEIGHTS, vectors: TWO_STEPS, exactCount: 64, bigCount: 2048, scanCount: 1500, fullCount: 8, tripleRows: 768, tripleBytes: 2 ** 30, now: () => (clock += 500) });
    expect(r.checks.map((c) => c.name)).toEqual(['vectors', 'full', 'exact', 'top', 'combined', 'overflow', 'big', 'triples', 'big3', 'rebuilt', 'combined3']);
    expect(r.checks.filter((c) => !c.ok)).toEqual([]);
    expect(r.ok).toBe(true);
    expect(r.checks[0].detail).toBe('33 of 33 shares');
    expect(r.info.live).toBe(96);
    expect(r.screenRate).toBe(2048 / 0.5);
    expect(r.hashrate).toBeGreaterThan(0);
    expect(r.triples.rows).toBe(96);
    expect(r.tripleScreenRate).toBe(2048 / 0.5);
    expect(r.tripleHashrate).toBeGreaterThan(r.hashrate);
    expect(r.checks[8].detail).toMatch(/9\.474% expected/);
  }, 240000);

  test('a heavy core: the combined scans take 3 live samples, and its tickets are the reference\'s bit for bit', async () => {
    const heavy = () => {
      const core = new nc.CpuCore({ heavy: 3 });
      core.setDataset(0, DS.arch, DS.values, DS.labels);
      return core;
    };
    const opts = { ds: DS, weights: WEIGHTS, exactCount: 32, bigCount: 64, scanCount: 64, fullCount: 2, tripleRows: 0, combinedCount: 1024, ticketCount: 3 };
    const r = await nc.verifyCore(heavy(), opts);
    // The other checks count too few nonces here to judge rates; this one is exact.
    expect(r.checks.find((c) => c.name === 'combined').ok).toBe(true);
    expect(r.checks.find((c) => c.name === 'combined').detail).toMatch(/ · 3 of 3 tickets bit for bit$/);
    // A core whose single-nonce scans find nothing fails the tickets.
    const blind = heavy();
    const scan = blind.scan.bind(blind);
    blind.scan = async (w) => (w.count === 1 ? { hits: Buffer.alloc(0), overflow: false, evaluated: 1 } : scan(w));
    const bad = await nc.verifyCore(blind, opts);
    expect(bad.checks.find((c) => c.name === 'combined')).toMatchObject({ ok: false, detail: expect.stringMatching(/0 of 3 tickets/) });
  }, 240000);

  // A core that answers as the CPU core does, with changes.
  function bent(change) {
    const core = new nc.CpuCore();
    const real = { scan: core.scan.bind(core), evalKeys: core.evalKeys.bind(core), setModel: core.setModel.bind(core) };
    change(core, real);
    return core;
  }
  const quick = { ds: DS, weights: WEIGHTS, exactCount: 128, bigCount: 512, scanCount: 512, fullCount: 4, tripleRows: 0 };

  test('wrong digests fail the vectors and the full check; no vectors given, no vectors check', async () => {
    const core = bent((c, real) => { c.evalKeys = async (slot, keys) => { const out = await real.evalKeys(slot, keys); out[0] ^= 1; return out; }; });
    const r = await nc.verifyCore(core, Object.assign({}, quick, { vectors: VECTORS.split('\n').slice(0, 4).join('\n') }));
    expect(r.ok).toBe(false);
    expect(r.checks.find((c) => c.name === 'vectors')).toEqual({ name: 'vectors', ok: false, detail: '1 of 2 shares' });
    expect(r.checks.find((c) => c.name === 'full')).toMatchObject({ ok: false, detail: expect.stringMatching(/^3 of 4 keys/) });
    const none = await nc.verifyCore(cpuCore(), Object.assign({}, quick, { vectors: 'neb-nebhash2-vectors 1\n' }));
    expect(none.checks[0]).toEqual({ name: 'vectors', ok: false, detail: '0 of 0 shares' });
    const without = await nc.verifyCore(new nc.CpuCore(), quick);
    expect(without.checks.map((c) => c.name)).toEqual(['full', 'exact', 'top', 'combined', 'overflow', 'big']);
  }, 240000);

  test('a wrong live count fails the full check', async () => {
    const core = bent((c, real) => { c.setModel = async (slot, w) => Object.assign(await real.setModel(slot, w), { live: 700 }); });
    const r = await nc.verifyCore(core, quick);
    expect(r.checks.find((c) => c.name === 'full').ok).toBe(false);
  }, 240000);

  test('a missed hit, an extra hit, a wrong evaluated count and no overflow each fail', async () => {
    const missed = bent((c, real) => { c.scan = async (w) => { const r = await real.scan(w); return Object.assign(r, { hits: r.hits.subarray(4) }); }; });
    let r = await nc.verifyCore(missed, Object.assign({}, quick, { exactCount: 1024 }));
    expect(r.checks.filter((c) => !c.ok).map((c) => c.name)).toEqual(expect.arrayContaining(['exact', 'top', 'overflow']));

    const moved = bent((c, real) => {
      c.scan = async (w) => {
        const res = await real.scan(w);
        if (res.hits.length) res.hits.writeUInt32LE((res.hits.readUInt32LE(0) + 1) >>> 0, 0);
        return res;
      };
    });
    // 1,024 nonces a stretch: at 128 about 3.7 attempts are evaluated (2.9%), and about 1 run in 40 found none to
    // move, so the exact check passed and the test failed.
    r = await nc.verifyCore(moved, Object.assign({}, quick, { bigCount: 4096, exactCount: 1024 }));
    expect(r.checks.find((c) => c.name === 'exact').ok).toBe(false);
    expect(r.checks.find((c) => c.name === 'big')).toMatchObject({ ok: false, detail: expect.stringMatching(/ [1-9]\d* wrong /) });

    // Hits that have few live rows but do not meet the target they were asked for.
    const easy = bent((c, real) => { c.scan = (w) => real.scan(Object.assign({}, w, { target: nc.ALL_ONES })); });
    r = await nc.verifyCore(easy, Object.assign({}, quick, { bigCount: 4096, scanCount: 4096 }));
    expect(r.checks.find((c) => c.name === 'big')).toMatchObject({ ok: false, detail: expect.stringMatching(/ [1-9]\d* wrong /) });

    const miscount = bent((c, real) => { c.scan = async (w) => { const res = await real.scan(w); res.evaluated += 1; return res; }; });
    r = await nc.verifyCore(miscount, quick);
    expect(r.checks.find((c) => c.name === 'exact').ok).toBe(false);
  }, 240000);

  test('a model with every sample dead evaluates every attempt: the big target is still about 32 hits', async () => {
    const ds = { arch: DS.arch, n: DS.n, values: DS.values, labels: Buffer.alloc(DS.n) };
    const core = new nc.CpuCore();
    const r = await nc.verifyCore(core, { ds, weights: WEIGHTS, exactCount: 8, bigCount: 16, scanCount: 16, fullCount: 4, tripleRows: 0, random: (n) => Buffer.alloc(n, 5) });
    expect(r.info.live).toBe(0);
    expect(r.checks.find((c) => c.name === 'big').detail).toMatch(/100\.000% of attempts evaluated, 100\.000% expected/);
    expect(r.checks.find((c) => c.name === 'overflow').ok).toBe(true);
  }, 240000);
});
