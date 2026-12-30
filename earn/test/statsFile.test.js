'use strict';

const { statsFilePayload } = require('../src/shared/statsFile');

describe('statsFilePayload', () => {
  test('maps a live snapshot to the stats-file shape (ths stays in TH/s)', () => {
    const snap = { total: 354.1, accepted: 14820, rejected: 3, uptimeSec: 15128, gpu: 'RTX 5090' };
    expect(statsFilePayload(snap, { version: '0.1.14', nowMs: 1783300000000 })).toEqual({
      ver: '0.1.14', algo: 'pearlhash', ths: 354.1, accepted: 14820, rejected: 3,
      uptimeSec: 15128, gpu: 'RTX 5090', updatedMs: 1783300000000,
      schema: 1, mode: null, gate: null, mining: false,
      lastShareMs: null, model: null, tps: { gen: 0, prefill: 0 }, gpus: [], xmr: null, llmOff: null, rented: null,
    });
  });

  test('zeros and nulls a cold snapshot; tolerates missing args entirely', () => {
    expect(statsFilePayload()).toEqual({
      ver: '', algo: 'pearlhash', ths: 0, accepted: 0, rejected: 0,
      uptimeSec: 0, gpu: null, updatedMs: 0,
      schema: 1, mode: null, gate: null, mining: false,
      lastShareMs: null, model: null, tps: { gen: 0, prefill: 0 }, gpus: [], xmr: null, llmOff: null, rented: null,
    });
  });

  test('carries the rented-container label while a job runs', () => {
    expect(statsFilePayload({}, { rented: 'Rented: running a container · 9m left' }).rented)
      .toBe('Rented: running a container · 9m left');
  });

  test('non-finite or negative hashrate reads as 0, never NaN', () => {
    expect(statsFilePayload({ total: NaN }).ths).toBe(0);
    expect(statsFilePayload({ total: -5 }).ths).toBe(0);
    expect(statsFilePayload({ total: 'x' }).ths).toBe(0);
  });
});

// The CPU miner, for HiveOS's second algorithm. Its hashrate is H/s.
describe('statsFilePayload: the CPU miner', () => {
  test('carries the Monero engine\'s snapshot', () => {
    const xmr = { state: 'mining', hashrate: 1845.2, accepted: 3, rejected: 1, threads: 7, pages: 'thp' };
    expect(statsFilePayload({}, { xmr }).xmr).toEqual({
      algo: 'randomx', hs: 1845.2, accepted: 3, rejected: 1, threads: 7, state: 'mining',
    });
  });

  test('zeros what is missing, and is null with no CPU miner', () => {
    expect(statsFilePayload({}, { xmr: { hashrate: -3 } }).xmr).toEqual({
      algo: 'randomx', hs: 0, accepted: 0, rejected: 0, threads: 0, state: null,
    });
    expect(statsFilePayload({}, { xmr: {} }).xmr.hs).toBe(0);
    expect(statsFilePayload({}, { xmr: null }).xmr).toBeNull();
  });
});

describe('statsFilePayload: what the node is doing', () => {
  // The counters alone cannot express this.
  const model = { name: 'Qwen3.8-27B', quant: 'Q4_K_XL', ctxSize: 262144, vision: true };

  test('says why the LLM is off, in words, or null', () => {
    expect(statsFilePayload({}, { llmOff: { reason: 'weak-cpu', message: 'only 2 CPU threads for 6 GPUs' } }).llmOff)
      .toEqual({ reason: 'weak-cpu', message: 'only 2 CPU threads for 6 GPUs' });
    expect(statsFilePayload({}, { llmOff: null }).llmOff).toBeNull();
  });

  test('carries mode, gate and the mining flag', () => {
    const p = statsFilePayload({}, {
      mode: 'auto', gate: 'SERVING', mining: false,
    });
    expect(p).toMatchObject({ mode: 'auto', gate: 'SERVING', mining: false, schema: 1 });
    expect(p).not.toHaveProperty('strategy');
  });

  test('flattens the served model and both throughput figures', () => {
    const p = statsFilePayload({}, { llm: { model, ready: true, tps: 61.7, promptTps: 1840 } });
    expect(p.model).toEqual({ name: 'Qwen3.8-27B', quant: 'Q4_K_XL', ctxSize: 262144, vision: true, ready: true });
    expect(p.tps).toEqual({ gen: 61.7, prefill: 1840 });
  });

  test('model is null when nothing is loaded, not an object of nulls', () => {
    expect(statsFilePayload({}, { llm: { model: null, ready: false } }).model).toBeNull();
    expect(statsFilePayload({}, { llm: null }).model).toBeNull();
    expect(statsFilePayload({}, {}).model).toBeNull();
  });

  test('a model missing optional fields reads null rather than undefined', () => {
    const p = statsFilePayload({}, { llm: { model: { name: 'x' } } });
    expect(p.model).toEqual({ name: 'x', quant: null, ctxSize: null, vision: false, ready: false });
  });

  test('a nameless model reads null, not undefined', () => {
    expect(statsFilePayload({}, { llm: { model: { ctxSize: 4096 } } }).model)
      .toEqual({ name: null, quant: null, ctxSize: 4096, vision: false, ready: false });
  });

  test('lastShareMs passes through, and null stays null', () => {
    expect(statsFilePayload({ lastShareMs: 1783300000000 }, {}).lastShareMs).toBe(1783300000000);
    expect(statsFilePayload({ lastShareMs: null }, {}).lastShareMs).toBeNull();
    expect(statsFilePayload({}, {}).lastShareMs).toBeNull();
  });

  test('per-card rows pass through, defaulting to an empty array', () => {
    const card = { index: 0, gpu: 'RTX 5090', hashrate: 130, accepted: 9, rejected: 0, power: 600, temp: 61 };
    expect(statsFilePayload({ gpus: [card] }, {}).gpus).toEqual([{ ...card, pciBusId: null }]);
    expect(statsFilePayload({ gpus: 'nope' }, {}).gpus).toEqual([]);
  });

  // HiveOS binds each card's hashrate to a dashboard row by PCI bus. The bus is
  // looked up by the card's own index, so a rig mining on card 1 only gets card
  // 1's bus, not card 0's.
  test('each card carries its PCI bus id, looked up by its index', () => {
    const gpus = [{ index: 1, hashrate: 90 }, { index: 3, hashrate: 80 }];
    const pciBusIds = { 0: '00000000:01:00.0', 1: '00000000:02:00.0', 3: '00000000:81:00.0' };
    expect(statsFilePayload({ gpus }, { pciBusIds }).gpus).toEqual([
      { index: 1, hashrate: 90, pciBusId: '00000000:02:00.0' },
      { index: 3, hashrate: 80, pciBusId: '00000000:81:00.0' },
    ]);
    // The snapshot's own rows are not modified.
    expect(gpus[0]).toEqual({ index: 1, hashrate: 90 });
  });

  test('a card with no known bus id gets null', () => {
    expect(statsFilePayload({ gpus: [{ index: 2 }] }, { pciBusIds: { 0: '00000000:01:00.0' } }).gpus)
      .toEqual([{ index: 2, pciBusId: null }]);
    expect(statsFilePayload({ gpus: [null] }, { pciBusIds: {} }).gpus).toEqual([{ pciBusId: null }]);
  });
});
