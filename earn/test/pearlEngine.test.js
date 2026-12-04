'use strict';

const { EventEmitter } = require('events');
const { PearlEngine, POOL_GRACE_MS } = require('../src/main/pearlEngine');
const { RESTART_MS, RESTART_LIMIT } = require('../src/main/pearlMiner');
const { initStats, applyEvent, snapshot } = require('../src/shared/miningStats');
const { buildMinerReports } = require('../src/shared/minerReport');

// PearlEngine turns our own miner's events into the two the UI is driven by:
//
//   { type: 'status',    gpuIndex, hashrate, accepted, rejected, temp, gpu }
//   { type: 'connected', gpuIndex, endpoint, gpu }
//
// PearlMiner produces share/rejected/hashrate/job events instead. If this
// translation is wrong the miner still mines perfectly and the UI shows a dead
// card, which is the kind of failure nobody reports as a bug.

function fakeSocket() {
  const s = new EventEmitter();
  s.written = [];
  s.write = (d) => { s.written.push(d); return true; };
  s.destroy = () => { s.emit('close'); };
  return s;
}

function fakeCore() {
  const c = new EventEmitter();
  c.setJob = jest.fn();
  c.stop = jest.fn();
  return c;
}

const ADDR = 'prl1px5ervx6ftaegmdhqa5ajemh20j2uw7l9jt5j5s97rljp72yt3s8qncrxud';
const HEADER = '000000203a49fea8b6d42c60c543fe0f029749787679372495e5d2d1007e29e3'
  + '25e1c08065a0cedc057ba091aabd10476017b3d3f4e38eafb59707ded57f71e1feb7b5d155918b6a0dea0018';
const TARGET = '00000000000007fff80000000000000000000000000000000000000000000000';

function boot() {
  const sock = fakeSocket();
  const core = fakeCore();
  const e = new PearlEngine({ connect: () => sock, createCore: () => core });
  const events = { log: [], event: [], error: [], stopped: [] };
  for (const k of Object.keys(events)) e.on(k, (x) => events[k].push(x));
  return { e, sock, core, events };
}

function started() {
  const b = boot();
  b.e.start({ address: ADDR, worker: 'rig01', endpoint: 'us.pearl.herominers.com:1200', gpu: 'RTX 4090' });
  b.sock.emit('connect');
  return b;
}

function jobLine() {
  return JSON.stringify({
    id: null,
    method: 'mining.notify',
    params: { job_id: 'j1', header: HEADER, target: TARGET, height: 1, cert_version: 3 },
  }) + '\n';
}

describe('PearlEngine — the surface main.js drives', () => {
  test('exposes exactly what main.js drives', () => {
    const { e } = boot();
    expect(typeof e.start).toBe('function');
    expect(typeof e.stop).toBe('function');
    expect(typeof e.isRunning).toBe('function');
    expect(typeof e.releaseMemClocks).toBe('function');
    expect(e.isRunning()).toBe(false);
  });

  test('builds with no options, and a stop before any start is nothing', () => {
    const e = new PearlEngine();
    expect(() => e.stop()).not.toThrow();
    expect(e.isRunning()).toBe(false);
  });

  test('a start with no settings does not throw', () => {
    const b = boot();
    b.e.on('error', () => {});
    expect(() => b.e.start()).not.toThrow();
    b.e.stop();
  });

  // No endpoint given and no card name known: the announcement says so with
  // nulls rather than inventing either.
  test('announces a card it cannot name, on an endpoint it was not told', () => {
    const b = boot();
    b.e.start({ address: ADDR, worker: 'rig01' });
    b.sock.emit('connect');
    b.sock.emit('data', jobLine());
    expect(b.events.event.find((x) => x.type === 'connected'))
      .toEqual({ type: 'connected', gpuIndex: 0, endpoint: null, gpu: null });
    b.e.stop();
  });

  // main.js reads this to say a pool name did not resolve.
  test('passes a failed connect on as an event', () => {
    const b = started();
    b.e.miner.emit('connect-failed', { reason: 'getaddrinfo ENOTFOUND', dns: true });
    expect(b.events.event.pop())
      .toEqual({ type: 'connect-failed', reason: 'getaddrinfo ENOTFOUND', dns: true });
    b.e.stop();
  });

  // START LLM while mining-only runs: main.js keeps the miner and asks for its
  // memory clock locks back before the model starts. The call reaches the
  // miner; which cards it releases is PearlMiner's (pearlMiner.test.js).
  test('releaseMemClocks reaches the running miner, and is nothing before a start', () => {
    const { e } = boot();
    expect(() => e.releaseMemClocks()).not.toThrow();
    e.start({ address: ADDR, worker: 'rig01', endpoint: 'us.pearl.herominers.com:1200' });
    const release = jest.spyOn(e.miner, 'releaseMemClocks');
    e.releaseMemClocks();
    expect(release).toHaveBeenCalledTimes(1);
    expect(e.isRunning()).toBe(true);
    e.stop();
  });

  test('pauseCards and resumeCards reach the running miner, and are nothing before a start', () => {
    const { e } = boot();
    expect(e.pauseCards([0])).toEqual([]);
    expect(e.resumeCards([0])).toEqual([]);
    e.start({ address: ADDR, worker: 'rig01', endpoint: 'us.pearl.herominers.com:1200' });
    const pause = jest.spyOn(e.miner, 'pauseCards').mockReturnValue(['p']);
    const resume = jest.spyOn(e.miner, 'resumeCards').mockReturnValue(['r']);
    expect(e.pauseCards([1])).toEqual(['p']);
    expect(e.resumeCards(null)).toEqual(['r']);
    expect(pause).toHaveBeenCalledWith([1]);
    expect(resume).toHaveBeenCalledWith(null);
    e.stop();
  });

  test('holdCards and releaseCards: noted before a start, given to each start, and passed to the running miner', () => {
    const { e } = boot();
    expect(e.holdCards([0])).toEqual([]);
    expect(e.held).toEqual(new Set([0]));
    e.start({ address: ADDR, worker: 'rig01', endpoint: 'us.pearl.herominers.com:1200' });
    expect(e.miner.held).toBe(e.held);
    const hold = jest.spyOn(e.miner, 'holdCards').mockReturnValue(['h']);
    const release = jest.spyOn(e.miner, 'releaseCards').mockReturnValue(['r']);
    expect(e.holdCards([1])).toEqual(['h']);
    expect(e.releaseCards([0])).toEqual(['r']);
    expect(hold).toHaveBeenCalledWith([1]);
    expect(release).toHaveBeenCalledWith([0]);
    expect(e.held).toEqual(new Set([1]));
    e.stop();
    const { e: f } = boot();
    expect(f.releaseCards([1])).toEqual([]);
  });

  test('cardCount is the running miner\'s, and 0 before a start', () => {
    const { e } = boot();
    expect(e.cardCount()).toBe(0);
    e.start({ address: ADDR, worker: 'rig01', endpoint: 'us.pearl.herominers.com:1200' });
    jest.spyOn(e.miner, 'cardCount').mockReturnValue(2);
    expect(e.cardCount()).toBe(2);
    e.stop();
  });

  test('poolWait is the running miner\'s, and null before a start', () => {
    const { e } = boot();
    expect(e.poolWait()).toBeNull();
    e.start({ address: ADDR, worker: 'rig01', endpoint: 'us.pearl.herominers.com:1200' });
    jest.spyOn(e.miner, 'poolWait').mockReturnValue({ ms: 5, why: 'x' });
    expect(e.poolWait()).toEqual({ ms: 5, why: 'x' });
    e.stop();
  });

  // Both shells pass 'llmjob-earn/<version>', and the miner's login carries it.
  test('hands the agent it was given to the miner, which logs in with it', () => {
    const sock = fakeSocket();
    const e = new PearlEngine({ connect: () => sock, createCore: () => fakeCore(), agent: 'llmjob-earn/9.9.9' });
    e.start({ address: ADDR, worker: 'rig01', endpoint: 'us.pearl.herominers.com:1200' });
    sock.emit('connect');
    expect(e.miner.agent).toBe('llmjob-earn/9.9.9');
    expect(JSON.parse(sock.written[0]).params).toMatchObject({ agent: 'llmjob-earn/9.9.9', type: 'v2' });
    e.stop();

    // None given: none sent.
    const b = started();
    expect(JSON.parse(b.sock.written[0]).params).not.toHaveProperty('agent');
    b.e.stop();
  });

  // The shell's relaunch (PearlMiner._stuckFault) reaches every miner the engine builds; none given, none.
  test('hands the relaunch it was given to the miner', () => {
    const relaunch = jest.fn();
    const sock = fakeSocket();
    const e = new PearlEngine({ connect: () => sock, createCore: () => fakeCore(), relaunch });
    e.start({ address: ADDR, worker: 'rig01', endpoint: 'us.pearl.herominers.com:1200' });
    expect(e.miner.relaunch).toBe(relaunch);
    e.stop();
    const b = started();
    expect(b.e.miner.relaunch).toBeNull();
    b.e.stop();
  });

  // Each start builds a new miner, so a memory clock trial's answer can only
  // reach the next start through the store the shells pass (see
  // PearlMiner._recallMemClock; pearlMiner.test.js has what is kept).
  test('hands the memory clock store it was given to every miner it builds', () => {
    const store = { get: jest.fn(() => null), set: jest.fn() };
    const sock = fakeSocket();
    const e = new PearlEngine({ connect: () => sock, createCore: () => fakeCore(), memClockStore: store });
    e.start({ address: ADDR, worker: 'rig01', endpoint: 'us.pearl.herominers.com:1200' });
    const first = e.miner;
    expect(first.memClockStore).toBe(store);
    e.stop();
    e.start({ address: ADDR, worker: 'rig01', endpoint: 'us.pearl.herominers.com:1200' });
    expect(e.miner).not.toBe(first);
    expect(e.miner.memClockStore).toBe(store);
    e.stop();

    // None given: the miner remembers nothing, as before.
    const b = started();
    expect(b.e.miner.memClockStore).toBeNull();
    b.e.stop();
  });

  test('runs once started and stops on stop', () => {
    const { e, core } = started();
    expect(e.isRunning()).toBe(true);
    e.stop();
    expect(core.stop).toHaveBeenCalled();
    expect(e.isRunning()).toBe(false);
  });

  // Without a built addon there is nothing to mine with. That is a clean stop
  // with an explanation, not a crash and not a silently idle card.
  test('an unbuilt core stops cleanly and says why', () => {
    const sock = fakeSocket();
    const e = new PearlEngine({ connect: () => sock, createCore: null });
    const logs = [];
    e.on('log', (l) => logs.push(l));
    e.start({ address: ADDR, worker: 'rig01', endpoint: 'h:1' });
    expect(e.isRunning()).toBe(false);
    expect(logs.some((l) => /No Pearl core loaded/.test(l.line))).toBe(true);
  });
});

// The network board reports no hashrate while this is false (see offPool), so
// it must be true only while the pool has the login, or has just lost it to a
// routine reconnect.
describe('PearlEngine — whether the pool is connected', () => {
  const AUTH_OK = JSON.stringify({ id: 1, result: true, error: null }) + '\n';

  test('false before a start, and until the login is accepted', () => {
    const b = boot();
    expect(b.e.poolConnected()).toBe(false);
    b.e.start({ address: ADDR, worker: 'rig01', endpoint: 'us.pearl.herominers.com:1200' });
    b.sock.emit('connect');
    expect(b.e.poolConnected()).toBe(false);
    b.sock.emit('data', AUTH_OK);
    expect(b.e.poolConnected()).toBe(true);
    b.e.stop();
    expect(b.e.poolConnected()).toBe(false);
  });

  // Pools close connections every few minutes and the miner is back in
  // seconds. A report in that gap used to put the rig on the board at 0 TH/s
  // for a minute.
  test('a drop counts only once it has lasted POOL_GRACE_MS', () => {
    jest.useFakeTimers({ doNotFake: ['Date'] });
    const now = jest.spyOn(Date, 'now').mockReturnValue(1000000);
    try {
      const b = boot();
      // The miner opens the connection again after its backoff. This fake hands
      // back the same socket each time.
      const reconnect = () => { jest.runOnlyPendingTimers(); b.sock.emit('connect'); };
      b.e.start({ address: ADDR, worker: 'rig01', endpoint: 'us.pearl.herominers.com:1200' });
      b.sock.emit('connect');
      b.sock.emit('close'); // never logged in: nothing to bridge
      expect(b.e.poolConnected()).toBe(false);
      reconnect();
      b.sock.emit('data', AUTH_OK);
      b.sock.emit('close');
      expect(b.e.poolConnected(1000000 + POOL_GRACE_MS - 1)).toBe(true);
      expect(b.e.poolConnected(1000000 + POOL_GRACE_MS)).toBe(false);
      // Back before then: the next drop starts its own count.
      reconnect();
      b.sock.emit('data', AUTH_OK);
      now.mockReturnValue(2000000);
      b.sock.emit('close');
      expect(b.e.poolConnected(2000000 + POOL_GRACE_MS - 1)).toBe(true);
      expect(POOL_GRACE_MS).toBe(30000);
      b.e.stop();
    } finally {
      now.mockRestore();
      jest.useRealTimers();
    }
  });

  // The pool lookup saves an address once the pool takes the login there.
  test('passes on where the pool took the login', () => {
    const b = boot();
    const seen = [];
    b.e.on('authorized', (info) => seen.push(info));
    b.e.start({ address: ADDR, worker: 'rig01', endpoint: 'us.pearl.herominers.com:1200' });
    b.sock.remoteAddress = '51.81.1.1';
    b.sock.remoteFamily = 'IPv4';
    b.sock.emit('connect');
    b.sock.emit('data', AUTH_OK);
    expect(seen).toEqual([{ host: 'us.pearl.herominers.com', address: '51.81.1.1', family: 'IPv4' }]);
    b.e.stop();
  });
});

describe('PearlEngine — the events the UI actually reads', () => {
  test('announces the card once work arrives, not merely on connect', () => {
    const { sock, events } = started();
    expect(events.event.filter((e) => e.type === 'connected')).toHaveLength(0);
    sock.emit('data', jobLine());
    const c = events.event.filter((e) => e.type === 'connected');
    expect(c).toHaveLength(1);
    expect(c[0]).toEqual({
      type: 'connected', gpuIndex: 0,
      endpoint: 'us.pearl.herominers.com:1200', gpu: 'RTX 4090',
    });
  });

  // A job per block would otherwise re-announce the card every few seconds.
  test('the card is announced only once', () => {
    const { sock, events } = started();
    sock.emit('data', jobLine());
    sock.emit('data', jobLine());
    expect(events.event.filter((e) => e.type === 'connected')).toHaveLength(1);
  });

  test('a hashrate tick becomes a status the sparkline can read', () => {
    const { core, events } = started();
    core.emit('hashrate', 101.5);
    const s = events.event.filter((e) => e.type === 'status');
    expect(s).toHaveLength(1);
    expect(s[0].hashrate).toBe(101.5);
    expect(s[0].gpuIndex).toBe(0);
  });

  // The UI's counters are cumulative for the session; PearlMiner reports one
  // verdict per share as it lands.
  test('share verdicts accumulate rather than replace', () => {
    const { e, events } = started();
    e.miner.emit('share', { jobId: 'j1', accepted: true });
    e.miner.emit('share', { jobId: 'j1', accepted: true });
    e.miner.emit('rejected', { jobId: 'j1', reason: 'nope' });
    const last = events.event.filter((x) => x.type === 'status').pop();
    expect(last.accepted).toBe(2);
    expect(last.rejected).toBe(1);
  });

  test('a restart clears the counters', () => {
    const b = started();
    b.e.miner.emit('share', {});
    b.e.stop();
    b.e.start({ address: ADDR, worker: 'rig01', endpoint: 'h:1' });
    b.e.miner.emit('rejected', {});
    expect(b.events.event.pop()).toMatchObject({ accepted: 0, rejected: 1 });
  });

  // Power is not read at all, and a rig with nothing to answer for
  // temperature reports none. A made-up number would be worse than the blank
  // the UI already renders for a card that does not report one.
  test('power is absent, and so is temperature with no reader', () => {
    const { core, events } = started();
    core.emit('hashrate', 50);
    const s = events.event.find((e) => e.type === 'status');
    expect(s).not.toHaveProperty('power');
    expect(s.temp).toBeNull();
  });

  describe('card temperature', () => {
    // Sampling is async, so let the reader's promise settle before asserting.
    const settle = () => new Promise((r) => setImmediate(r));

    function withTemps(readTemps, opts) {
      const sock = fakeSocket();
      const core = fakeCore();
      const e = new PearlEngine(Object.assign(
        { connect: () => sock, createCore: () => core, readTemps }, opts));
      const events = [];
      e.on('event', (x) => events.push(x));
      e.start({ address: ADDR, worker: 'rig01', endpoint: 'h:1', gpu: 'RTX 4090' });
      sock.emit('connect');
      const status = () => events.filter((x) => x.type === 'status').pop();
      // The temperature the next status event carries.
      const temp = () => { e.miner.emit('hashrate', 1); return status().temp; };
      return { e, core, events, status, temp };
    }

    test('rides along on the status the UI already reads', async () => {
      const b = withTemps(() => Promise.resolve({ 0: 71 }));
      await settle();
      b.core.emit('hashrate', 50);
      expect(b.status().temp).toBe(71);
      b.e.stop();
    });

    // The first sample is taken at start rather than one interval in, or the
    // card would show no temperature for the first five seconds of every run.
    test('is sampled immediately, not one interval later', async () => {
      const read = jest.fn(() => Promise.resolve({ 0: 64 }));
      const b = withTemps(read);
      expect(read).toHaveBeenCalledTimes(1);
      await settle();
      expect(b.temp()).toBe(64);
      b.e.stop();
    });

    // This engine mines on one card. Another card's reading is not ours.
    test('takes this engine\'s own card, not whichever came first', async () => {
      const b = withTemps(() => Promise.resolve({ 1: 90, 0: 55 }));
      await settle();
      expect(b.temp()).toBe(55);
      b.e.stop();
    });

    // nvidia-smi reports "N/A" for a card that has no sensor, which parses to
    // nothing. Zero is not a temperature -- the UI reads >0 as "show it".
    test('a missing or zero reading stays null', async () => {
      for (const temps of [{}, { 0: 0 }, null]) {
        const b = withTemps(() => Promise.resolve(temps));
        await settle();
        expect(b.temp()).toBeNull();
        b.e.stop();
      }
    });

    // A temperature is the least important thing on the screen; it must never
    // be able to take the miner down with it.
    test('a reader that rejects or throws is survivable', async () => {
      const rejects = withTemps(() => Promise.reject(new Error('no nvidia-smi')));
      await settle();
      expect(rejects.temp()).toBeNull();
      expect(rejects.e.isRunning()).toBe(true);
      rejects.e.stop();

      const throws = withTemps(() => { throw new Error('spawn EACCES'); });
      await settle();
      expect(throws.temp()).toBeNull();
      expect(throws.e.isRunning()).toBe(true);
      throws.e.stop();
    });

    test('keeps sampling while mining and stops when the miner does', async () => {
      jest.useFakeTimers();
      try {
        const read = jest.fn(() => Promise.resolve({ 0: 70 }));
        const b = withTemps(read, { tempPollMs: 1000 });
        expect(read).toHaveBeenCalledTimes(1);
        jest.advanceTimersByTime(3000);
        expect(read).toHaveBeenCalledTimes(4);
        b.e.stop();
        jest.advanceTimersByTime(5000);
        expect(read).toHaveBeenCalledTimes(4);
        expect(b.temp()).toBeNull();
      } finally {
        jest.useRealTimers();
      }
    });
  });

  test('miner logs and errors pass straight through', () => {
    const { e, events } = started();
    e.miner.emit('log', { level: 'info', line: 'hello' });
    e.miner.emit('error', new Error('boom'));
    expect(events.log.some((l) => l.line === 'hello')).toBe(true);
    expect(events.error[0].message).toBe('boom');
  });

  // The CLI exits with the engine's 'stopped' code, and the service restarts
  // only on a non-zero one: a stop asked for is 0, and the miner stopping itself
  // because its last card failed and would not come back is 1.
  test('a stop that was asked for exits 0; the last card failing for good exits 1', () => {
    const asked = started();
    asked.e.stop();
    expect(asked.events.stopped).toEqual([0]);

    jest.useFakeTimers();
    try {
      const failed = started();
      failed.sock.emit('data', jobLine());
      // The card will not open again, so each restart fails until it is left off.
      failed.e.miner.createCore = () => { throw new Error('no CUDA device found'); };
      failed.core.emit('error', new Error('GPU 0: misaligned address'));
      expect(failed.e.isRunning()).toBe(true);
      jest.advanceTimersByTime(RESTART_MS * RESTART_LIMIT);
      expect(failed.events.error.map((err) => err.message)).toEqual(['no CUDA device found']);
      expect(failed.events.stopped).toEqual([1]);
      expect(failed.e.isRunning()).toBe(false);
    } finally {
      jest.useRealTimers();
    }
  });
});

describe('start() reports whether the engine actually started', () => {
  // PearlMiner.start() returns false when the core will not construct. That is
  // the only signal -- it emits 'error' but not 'stopped', because nothing
  // started -- so the engine must hand it back rather than swallow it.
  test('a miner that fails to start is reported as false', () => {
    const e = new PearlEngine({
      connect: () => ({ on() {}, write() {}, destroy() {} }),
      createCore: () => { throw new Error('not enough free VRAM for the rank-128 profile'); },
    });
    const errs = [];
    e.on('error', (err) => errs.push(err.message));
    expect(e.start({ address: 'prl1p', endpoint: 'pool:1200' })).toBe(false);
    expect(errs.join(' ')).toMatch(/rank-128/);
  });

  // The app does not stop the engine after a start that failed, so a poller
  // started anyway ran nvidia-smi every 5 s until the user pressed STOP.
  test('a start that failed reads no temperatures and keeps no card', () => {
    jest.useFakeTimers();
    try {
      const readTemps = jest.fn(() => Promise.resolve({ 0: 70 }));
      const e = new PearlEngine({
        connect: () => ({ on() {}, write() {}, destroy() {} }),
        createCore: () => { throw new Error('not enough free VRAM for the rank-128 profile'); },
        readTemps,
        tempPollMs: 1000,
      });
      e.on('error', () => {});
      expect(e.start({ address: 'prl1p', endpoint: 'pool:1200', gpu: 'RTX 4090' })).toBe(false);
      jest.advanceTimersByTime(5000);
      expect(readTemps).not.toHaveBeenCalled();
      expect(e.tempTimer).toBeNull();
      expect(e.cards.size).toBe(0);
    } finally {
      jest.useRealTimers();
    }
  });

  test('a miner that starts is not reported as failed', () => {
    const e = new PearlEngine({
      connect: () => ({ on() {}, write() {}, destroy() {} }),
      createCore: () => ({ setJob() {}, stop() {}, on() {} }),
    });
    expect(e.start({ address: 'prl1p', endpoint: 'pool:1200' })).not.toBe(false);
    e.stop();
  });
});

// The device label, the temperature and the board row all follow ONE index, and
// until now that index was the constant 0 while the card name came from a
// separate nvidia-smi probe. Both are only right while CUDA and nvidia-smi
// number the cards the same way; on a two-card rig they need not, and the app
// showed a 32 GB RTX PRO 4500 mining while an RTX 4070 ran at 100% (issue #226).
// What the core reports is the card that is mining, so it wins over both.
describe('PearlEngine — the card really mining', () => {
  const settle = () => new Promise((r) => setImmediate(r));

  function withDevice(device, readTemps) {
    const sock = fakeSocket();
    const core = fakeCore();
    if (device) core.device = device;
    const e = new PearlEngine({ connect: () => sock, createCore: () => core, readTemps });
    const events = [];
    e.on('event', (x) => events.push(x));
    e.start({ address: ADDR, worker: 'rig01', endpoint: 'h:1', gpu: 'NVIDIA RTX PRO 4500' });
    sock.emit('connect');
    return { e, sock, core, events, status: () => events.filter((x) => x.type === 'status').pop() };
  }

  test('reports the core\'s card, not the one detection guessed at', () => {
    const b = withDevice({ index: 1, name: 'NVIDIA GeForce RTX 4070' });
    b.core.emit('hashrate', 50);
    expect(b.status()).toMatchObject({ gpuIndex: 1, gpu: 'NVIDIA GeForce RTX 4070' });
  });

  // `connected` is what fills the device label on the mining screen. It carried
  // a hardcoded index 0 alongside a name from somewhere else entirely.
  test('names it on the connected event too', () => {
    const b = withDevice({ index: 1, name: 'NVIDIA GeForce RTX 4070' });
    b.sock.emit('data', jobLine());
    const c = b.events.find((e) => e.type === 'connected');
    expect(c).toMatchObject({ gpuIndex: 1, gpu: 'NVIDIA GeForce RTX 4070' });
  });

  // The temperature is read per index. Showing card 0's temperature for a run on
  // card 1 is how a rig looks idle and cool while a fan screams.
  test('reads the temperature of that card', async () => {
    const b = withDevice({ index: 1, name: 'NVIDIA GeForce RTX 4070' },
      () => Promise.resolve({ 0: 38, 1: 73 }));
    await settle();
    b.core.emit('hashrate', 50);
    expect(b.status().temp).toBe(73);
    b.e.stop();
  });

  // An older pearl_core.node reports no device at all, and then the engine has
  // nothing better than what it had before: index 0 and the detected name.
  test('keeps the old behaviour when the core says nothing', async () => {
    const b = withDevice(null, () => Promise.resolve({ 0: 38, 1: 73 }));
    await settle();
    b.core.emit('hashrate', 50);
    expect(b.status()).toMatchObject({ gpuIndex: 0, gpu: 'NVIDIA RTX PRO 4500', temp: 38 });
    b.e.stop();
  });
});

// The Intel core says how much memory its card has and how much of it the core
// has allocated (core.device.memTotalMb and memUsedMb). Nothing else can tell
// an Intel card's memory, so the engine passes both on with the card's status,
// which is how they reach the network board (shared/minerReport). The CUDA and
// AMD cores say neither, and their cards' events must not change.
describe('PearlEngine — a card\'s memory, from a core that reports it', () => {
  const ARC = { index: 0, name: 'Intel(R) Arc(TM) A750 Graphics', memTotalMb: 8128, memUsedMb: 1536 };

  // `devices` are handed out in turn, one for each time a card is opened.
  function withDevices(devices) {
    const sock = fakeSocket();
    const cores = [];
    const createCore = () => {
      const c = fakeCore();
      c.device = devices[Math.min(cores.length, devices.length - 1)];
      cores.push(c);
      return c;
    };
    const e = new PearlEngine({ connect: () => sock, createCore });
    const events = [];
    e.on('event', (x) => events.push(x));
    e.on('log', () => {});
    e.start({ address: ADDR, worker: 'arc750', endpoint: 'h:1' });
    sock.emit('connect');
    return { e, sock, cores, events, status: () => events.filter((x) => x.type === 'status').pop() };
  }

  test('rides on the card\'s status, from the first one', () => {
    const b = withDevices([ARC]);
    // A share before any hashrate tick: the figures are known from the start.
    b.e.miner.emit('share', { index: 0 });
    expect(b.status()).toMatchObject({ gpuIndex: 0, accepted: 1, memUsedMb: 1536, memTotalMb: 8128 });
    b.cores[0].emit('hashrate', 41.9);
    expect(b.status()).toEqual({
      type: 'status', gpuIndex: 0, hashrate: 41.9, accepted: 1, rejected: 0, temp: null,
      gpu: 'Intel(R) Arc(TM) A750 Graphics', memUsedMb: 1536, memTotalMb: 8128,
    });
    b.e.stop();
  });

  test('a core that reports none leaves the status as it was', () => {
    const b = withDevices([{ index: 0, name: 'NVIDIA GeForce RTX 4090' }]);
    b.cores[0].emit('hashrate', 285);
    expect(b.status()).toEqual({
      type: 'status', gpuIndex: 0, hashrate: 285, accepted: 0, rejected: 0, temp: null,
      gpu: 'NVIDIA GeForce RTX 4090',
    });
    b.e.stop();
  });

  // A card set aside for a prompt has its core closed, and a closed core holds
  // none of the card's memory. Opened again, the card reports what its new
  // core says.
  test('reads 0 used while the card\'s core is closed, and the new core\'s figures after', () => {
    const b = withDevices([ARC, { ...ARC, memUsedMb: 1792 }]);
    b.cores[0].emit('hashrate', 41.9);
    b.e.pauseCards([0]);
    expect(b.status()).toMatchObject({ hashrate: 0, memUsedMb: 0, memTotalMb: 8128 });
    b.e.resumeCards([0]);
    b.cores[1].emit('hashrate', 41.7);
    expect(b.status()).toMatchObject({ hashrate: 41.7, memUsedMb: 1792, memTotalMb: 8128 });
    b.e.stop();
  });

  test('each card carries its own', () => {
    const sock = fakeSocket();
    const cores = [];
    const mem = [{ memTotalMb: 8128, memUsedMb: 1536 }, { memTotalMb: 12216, memUsedMb: 2048 }];
    const createCore = (profile, opts) => {
      const c = fakeCore();
      c.device = { index: opts.deviceIndex, name: 'Intel Arc', ...mem[opts.deviceIndex] };
      cores.push(c);
      return c;
    };
    const e = new PearlEngine({ connect: () => sock, createCore });
    const events = [];
    e.on('event', (x) => events.push(x));
    e.start({ address: ADDR, worker: 'arc', endpoint: 'h:1', gpus: [{ index: 0, name: 'a' }, { index: 1, name: 'b' }] });
    cores[0].emit('hashrate', 40);
    cores[1].emit('hashrate', 60);
    const statusFor = (i) => events.filter((x) => x.type === 'status' && x.gpuIndex === i).pop();
    expect(statusFor(0)).toMatchObject({ memUsedMb: 1536, memTotalMb: 8128 });
    expect(statusFor(1)).toMatchObject({ memUsedMb: 2048, memTotalMb: 12216 });
    e.stop();
  });

  // The whole way, as both shells wire it: the engine's events into the stats
  // accumulator, its snapshot into the report. Each step has its own tests;
  // this one fails if two of them stop agreeing on the fields' names.
  test('reaches the card\'s row on the network board', () => {
    const b = withDevices([ARC]);
    const stats = initStats(0);
    b.e.on('event', (evt) => applyEvent(stats, evt, 0));
    b.cores[0].emit('hashrate', 41.9);
    // Linux: sysfs names the Intel card and has no memory figures for it.
    const probe = [{ index: 0, name: 'Intel Arc A750', usedMb: 0, totalMb: 0 }];
    const report = () => buildMinerReports({ address: ADDR, worker: 'arc750' }, snapshot(stats, 0), probe, '0.6.16');
    expect(report()).toEqual([expect.objectContaining({
      worker: 'arc750', gpu: 'Intel Arc A750', hashrate: 41.9, vramUsedMb: 1536, vramTotalMb: 8128,
    })]);
    // Set aside for a prompt: not mining, and holding none of the card's memory.
    b.e.pauseCards([0]);
    expect(report()).toEqual([expect.objectContaining({ hashrate: 0, vramUsedMb: 0, vramTotalMb: 8128 })]);
    b.e.stop();
  });

  // A new run reads its cards afresh: figures from the last run's core are not
  // carried into a run whose core reports none.
  test('a restart forgets the last run\'s figures', () => {
    const b = withDevices([ARC, { index: 0, name: 'Intel Arc A750' }]);
    b.cores[0].emit('hashrate', 41.9);
    b.e.stop();
    b.e.start({ address: ADDR, worker: 'arc750', endpoint: 'h:1' });
    b.cores[1].emit('hashrate', 41.9);
    expect(b.status()).not.toHaveProperty('memTotalMb');
    expect(b.status()).not.toHaveProperty('memUsedMb');
    b.e.stop();
  });
});

// A rig mines on every card it has, and the UI, the stats file and the board are
// all per card. The engine is what turns one miner's events into per-card ones.
describe('PearlEngine — a rig mining on several cards', () => {
  const settle = () => new Promise((r) => setImmediate(r));
  const GPUS = [
    { index: 0, name: 'NVIDIA RTX PRO 4500 Blackwell' },
    { index: 1, name: 'NVIDIA GeForce RTX 4070' },
  ];

  function fleet(readTemps) {
    const sock = fakeSocket();
    const cores = [];
    const createCore = (profile, opts) => {
      const c = fakeCore();
      c.device = { index: opts.deviceIndex, name: GPUS[opts.deviceIndex].name };
      cores.push(c);
      return c;
    };
    const e = new PearlEngine({ connect: () => sock, createCore, readTemps });
    const events = [];
    e.on('event', (x) => events.push(x));
    e.start({ address: ADDR, worker: 'rig01', endpoint: 'h:1', gpus: GPUS });
    sock.emit('connect');
    const statusFor = (i) => events.filter((x) => x.type === 'status' && x.gpuIndex === i).pop();
    return { e, sock, cores, events, statusFor };
  }

  test('reports each card under its own index and name', () => {
    const b = fleet();
    b.cores[0].emit('hashrate', 100);
    b.cores[1].emit('hashrate', 40);
    expect(b.statusFor(0)).toMatchObject({ hashrate: 100, gpu: 'NVIDIA RTX PRO 4500 Blackwell' });
    expect(b.statusFor(1)).toMatchObject({ hashrate: 40, gpu: 'NVIDIA GeForce RTX 4070' });
  });

  // The board learns which GPU is which from `connected`, so every card needs
  // one — a single event would leave the second card unnamed.
  test('announces every card when the pool hands out work', () => {
    const b = fleet();
    b.sock.emit('data', jobLine());
    const connected = b.events.filter((x) => x.type === 'connected');
    expect(connected.map((c) => [c.gpuIndex, c.gpu])).toEqual([
      [0, 'NVIDIA RTX PRO 4500 Blackwell'],
      [1, 'NVIDIA GeForce RTX 4070'],
    ]);
  });

  // Shares are counted per card, so the board shows which card is earning.
  test('counts shares against the card that found them', () => {
    const b = fleet();
    b.e.miner.emit('share', { index: 1 });
    b.e.miner.emit('share', { index: 1 });
    b.e.miner.emit('rejected', { index: 0 });
    expect(b.statusFor(1)).toMatchObject({ accepted: 2, rejected: 0 });
    expect(b.statusFor(0)).toMatchObject({ accepted: 0, rejected: 1 });
  });

  test('gives each card its own temperature', async () => {
    const b = fleet(() => Promise.resolve({ 0: 38, 1: 73 }));
    await settle();
    b.cores[0].emit('hashrate', 1);
    b.cores[1].emit('hashrate', 1);
    expect(b.statusFor(0).temp).toBe(38);
    expect(b.statusFor(1).temp).toBe(73);
    b.e.stop();
  });

  // A card that never started has no bucket — the rig must not report a GPU it
  // is not mining on.
  test('has nothing to say about a card that is not mining', async () => {
    const b = fleet(() => Promise.resolve({ 0: 38, 1: 73, 2: 80 }));
    await settle();
    b.cores[0].emit('hashrate', 1);
    b.cores[1].emit('hashrate', 1);
    expect(b.events.some((x) => x.gpuIndex === 2)).toBe(false);
    b.e.stop();
  });

  // Pearl's FP8 fork: the shells replan their cards on this event.
  test('passes the fork on as an event, before the miner stops', () => {
    const b = started();
    b.sock.emit('data', JSON.stringify({
      id: null, method: 'mining.notify',
      params: { job_id: 'j4', header: HEADER, target: TARGET, height: 77, cert_version: 4 },
    }) + String.fromCharCode(10));
    expect(b.events.event.find((x) => x.type === 'fork')).toEqual({ type: 'fork', certVersion: 4, height: 77 });
    expect(b.events.stopped).toEqual([0]);
    expect(b.e.isRunning()).toBe(false);
  });
});
