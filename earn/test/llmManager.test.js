'use strict';

const { EventEmitter } = require('events');
const { LlmManager } = require('../src/main/llmManager');

// A process that started: it has a pid, as every real one that spawned does.
function makeChild() {
  const proc = new EventEmitter();
  proc.pid = 4242;
  proc.stdout = new EventEmitter();
  proc.stderr = new EventEmitter();
  proc.kill = jest.fn();
  return proc;
}

describe('LlmManager', () => {
  test('constructs not running/ready; stop is a no-op', () => {
    const m = new LlmManager();
    expect(m.running).toBe(false);
    expect(m.ready).toBe(false);
    expect(m.stop()).toBe(false);
  });

  // mtmd puts the vision projector on the first GPU unless told otherwise.
  test('starts a server with a device and a projector with the projector on that device', () => {
    const spawn = jest.fn(() => makeChild());
    const m = new LlmManager({ spawn, env: { PATH: '/bin' } });
    m.start({ modelPath: '/m.gguf', mmprojPath: '/p.gguf', device: 'Vulkan1', platform: 'linux' });
    expect(spawn.mock.calls[0][2]).toEqual({ env: { PATH: '/bin', MTMD_BACKEND_DEVICE: 'Vulkan1' } });
    // Restricted to its cards (--gpu-index), it is shown only those.
    const spawn3 = jest.fn(() => makeChild());
    new LlmManager({ spawn: spawn3, env: { PATH: '/bin' } })
      .start({ modelPath: '/m.gguf', device: 'Vulkan0', visibleDevices: '1', platform: 'linux' });
    expect(spawn3.mock.calls[0][1]).toEqual(expect.arrayContaining(['--device', 'Vulkan0']));
    expect(spawn3.mock.calls[0][2]).toEqual({ env: { PATH: '/bin', GGML_VK_VISIBLE_DEVICES: '1' } });
    // Without a projector the server inherits the environment as before.
    const spawn2 = jest.fn(() => makeChild());
    new LlmManager({ spawn: spawn2 }).start({ modelPath: '/m.gguf', device: 'Vulkan1', platform: 'linux' });
    expect(spawn2.mock.calls[0]).toHaveLength(2);
  });

  test('start spawns llama-server with built args and sets the base URL', () => {
    const child = makeChild();
    const spawn = jest.fn(() => child);
    const m = new LlmManager({ spawn });

    const ok = m.start({ modelPath: '/m.gguf', nGpuLayers: 16, platform: 'win32' });

    expect(ok).toBe(true);
    expect(m.running).toBe(true);
    const [bin, args] = spawn.mock.calls[0];
    expect(bin).toBe('llama-server.exe');
    expect(args).toEqual(expect.arrayContaining(['--model', '/m.gguf', '--n-gpu-layers', '16']));
    expect(m.baseUrl).toBe('http://127.0.0.1:8080');
  });

  test('uses the bare binary off-Windows and is a no-op while already running', () => {
    const spawn = jest.fn(() => makeChild());
    const m = new LlmManager({ spawn });
    expect(m.start({})).toBe(true);
    expect(spawn.mock.calls[0][0]).toBe('llama-server');
    expect(m.start({})).toBe(false);
    expect(spawn).toHaveBeenCalledTimes(1);
  });

  test('flips to ready once on the listening line and emits stats for tokens/sec', () => {
    const child = makeChild();
    const m = new LlmManager({ spawn: () => child });
    const ready = jest.fn();
    const stats = jest.fn();
    const logs = [];
    m.on('ready', ready);
    m.on('stats', stats);
    m.on('log', (l) => logs.push(l.line));
    m.start({ modelPath: '/m.gguf' });

    // the pre-load listening line must NOT flip ready — the model is still loading
    child.stderr.emit('data', 'main: HTTP server is listening, hostname: 127.0.0.1, port: 8080\nloading model\n');
    expect(m.ready).toBe(false);
    expect(ready).not.toHaveBeenCalled();

    child.stderr.emit('data', 'main: server is listening on http://127.0.0.1:8080 - starting the main loop\n');
    expect(m.ready).toBe(true);
    expect(ready).toHaveBeenCalledTimes(1);
    expect(ready).toHaveBeenCalledWith({ baseUrl: 'http://127.0.0.1:8080' });

    // a later ready line must not re-emit ready
    child.stdout.emit('data', 'srv update_slots: all slots are idle\n');
    expect(ready).toHaveBeenCalledTimes(1);

    child.stdout.emit('data', 'eval time = 10 ms / 200 tokens ... 162.02 tokens per second\n');
    expect(stats).toHaveBeenCalledWith({ tokensPerSec: 162.02, promptTokensPerSec: null, tokens: 200 });
    // The prefill line is tagged separately: one regex used to match both, so
    // whichever printed last was reported as though it were the other.
    child.stdout.emit('data', 'prompt eval time = 5 ms / 900 tokens ... 1840.00 tokens per second\n');
    expect(stats).toHaveBeenCalledWith({ tokensPerSec: null, promptTokensPerSec: 1840, tokens: 900 });
    expect(logs).toContain('loading model');
  });

  test('exit resets state, errors are surfaced, and stop kills the process', () => {
    const child = makeChild();
    const m = new LlmManager({ spawn: () => child });
    const stopped = jest.fn();
    const onErr = jest.fn();
    m.on('stopped', stopped);
    m.on('error', onErr);
    m.start({ modelPath: '/m.gguf' });

    expect(m.stop()).toBe(true);
    expect(child.kill).toHaveBeenCalledTimes(1);

    child.emit('error', new Error('boom'));
    expect(onErr).toHaveBeenCalled();

    child.emit('exit', 0);
    expect(stopped).toHaveBeenCalledWith(0);
    expect(m.running).toBe(false);
    expect(m.ready).toBe(false);
  });

  test('tolerates a child with no stdout/stderr streams and start() with no opts', () => {
    const proc = new EventEmitter();
    proc.kill = jest.fn();
    const m = new LlmManager({ spawn: () => proc });
    expect(m.start()).toBe(true); // default opts
    proc.emit('exit', 1); // still wired without stream handlers
    expect(m.running).toBe(false);
  });

  // Self-heal on a port-bind clash (e.g. an update relaunch overlapping the
  // previous llama-server on port 8080): an exit before ready is retried.
  const flush = () => new Promise((r) => setImmediate(r));

  test('retries a spawn that exits before ready, then goes ready without emitting stopped', async () => {
    const children = [];
    const spawn = jest.fn(() => { const c = makeChild(); children.push(c); return c; });
    const m = new LlmManager({ spawn, sleep: () => Promise.resolve(), startAttempts: 3, retryDelayMs: 1 });
    const stopped = jest.fn();
    const ready = jest.fn();
    const logs = [];
    m.on('stopped', stopped);
    m.on('ready', ready);
    m.on('log', (l) => logs.push(l.line));

    m.start({ modelPath: '/m.gguf' });
    expect(spawn).toHaveBeenCalledTimes(1);

    // first attempt dies before ready → schedules a retry, stays "running"
    children[0].emit('exit', 1);
    await flush();
    expect(spawn).toHaveBeenCalledTimes(2);
    expect(stopped).not.toHaveBeenCalled();
    expect(m.running).toBe(true);
    expect(logs.some((l) => /retrying \(attempt 1\/3\)/.test(l))).toBe(true);

    // second attempt loads and goes ready
    children[1].stderr.emit('data', 'srv  llama_server: model loaded\n');
    expect(ready).toHaveBeenCalledTimes(1);
    expect(m.ready).toBe(true);

    // An exit AFTER it was ready is a crash, not a stop: llama-server dying
    // mid-serve used to be permanent, which took nodes out of the cluster for
    // hours while the miner kept running and the machine still looked healthy.
    children[1].emit('exit', 0);
    await flush();
    expect(spawn).toHaveBeenCalledTimes(3);
    expect(stopped).not.toHaveBeenCalled();
    expect(m.running).toBe(true);
  });

  test('restarts a crash after it was serving, and says so', async () => {
    const children = [];
    const spawn = jest.fn(() => { const c = makeChild(); children.push(c); return c; });
    const m = new LlmManager({ spawn, sleep: () => Promise.resolve(), retryDelayMs: 1 });
    const stopped = jest.fn();
    const crashed = jest.fn();
    const logs = [];
    m.on('stopped', stopped);
    m.on('crashed', crashed);
    m.on('log', (l) => logs.push(l.line));

    m.start({ modelPath: '/m.gguf' });
    children[0].stderr.emit('data', 'srv  llama_server: model loaded\n');
    expect(m.ready).toBe(true);

    children[0].emit('exit', 139); // segfault mid-generation
    await flush();

    expect(spawn).toHaveBeenCalledTimes(2);
    expect(stopped).not.toHaveBeenCalled();
    // The fleet needs this to pull the instance out of service while it is down,
    // or it keeps advertising a model that isn't listening and fails every job.
    expect(crashed).toHaveBeenCalledWith(expect.objectContaining({ code: 139, attempt: 1 }));
    expect(m.ready).toBe(false);
    expect(logs.some((l) => /crashed \(code 139\) after serving/.test(l))).toBe(true);
  });

  test('gives up after crashRestarts consecutive crashes', async () => {
    const children = [];
    const spawn = jest.fn(() => { const c = makeChild(); children.push(c); return c; });
    const m = new LlmManager({ spawn, sleep: () => Promise.resolve(), retryDelayMs: 1, crashRestarts: 2 });
    const stopped = jest.fn();
    m.on('stopped', stopped);

    m.start({ modelPath: '/m.gguf' });
    // Ready then dies, three times over: a model that cannot stay up must end as
    // a stopped LLM the user can see, not an endless respawn on their GPU.
    for (let i = 0; i < 3; i++) {
      children[i].stderr.emit('data', 'srv  llama_server: model loaded\n');
      children[i].emit('exit', 1);
      await flush();
    }
    expect(spawn).toHaveBeenCalledTimes(3); // initial + 2 restarts, then no more
    expect(stopped).toHaveBeenCalledWith(1);
    expect(m.running).toBe(false);
  });

  test('forgives earlier crashes once an instance has stayed up', async () => {
    const children = [];
    const spawn = jest.fn(() => { const c = makeChild(); children.push(c); return c; });
    let now = 1000;
    const m = new LlmManager({
      spawn, sleep: () => Promise.resolve(), retryDelayMs: 1,
      crashRestarts: 1, crashSettleMs: 60000, now: () => now,
    });
    const stopped = jest.fn();
    m.on('stopped', stopped);

    m.start({ modelPath: '/m.gguf' });
    children[0].stderr.emit('data', 'srv  llama_server: model loaded\n');
    children[0].emit('exit', 1);          // crash 1 of a budget of 1
    await flush();
    expect(spawn).toHaveBeenCalledTimes(2);

    children[1].stderr.emit('data', 'srv  llama_server: model loaded\n');
    now += 10 * 60 * 1000;                 // served ten minutes — a recovery
    children[1].emit('exit', 1);
    await flush();
    // Without the reset a node that crashes once a day would exhaust its budget
    // and stay down for good.
    expect(spawn).toHaveBeenCalledTimes(3);
    expect(stopped).not.toHaveBeenCalled();
  });

  test('a user stop after ready does not restart', async () => {
    const children = [];
    const spawn = jest.fn(() => { const c = makeChild(); children.push(c); return c; });
    const m = new LlmManager({ spawn, sleep: () => Promise.resolve(), retryDelayMs: 1 });
    const stopped = jest.fn();
    m.on('stopped', stopped);

    m.start({ modelPath: '/m.gguf' });
    children[0].stderr.emit('data', 'srv  llama_server: model loaded\n');
    m.stop();                    // sets _stopping — this is intentional
    children[0].emit('exit', 0);
    await flush();

    expect(spawn).toHaveBeenCalledTimes(1);
    expect(stopped).toHaveBeenCalledWith(0);
  });

  test('a stop between a crash and its restart says stopped at once, and spawns nothing', async () => {
    const children = [];
    const spawn = jest.fn(() => { const c = makeChild(); children.push(c); return c; });
    let wake;
    const m = new LlmManager({ spawn, sleep: () => new Promise((r) => { wake = r; }), retryDelayMs: 1 });
    const stopped = jest.fn();
    m.on('stopped', stopped);

    m.start({ modelPath: '/m.gguf' });
    children[0].stderr.emit('data', 'srv  llama_server: model loaded\n');
    children[0].emit('exit', 1);           // crashed; the restart is waiting
    expect(m.running).toBe(true);

    // Nothing is left to exit, so 'stopped' can't come from an exit. Without it,
    // a caller waiting for the LLM to stop waited out its whole budget.
    expect(m.stop()).toBe(true);
    expect(stopped).toHaveBeenCalledTimes(1);
    expect(stopped).toHaveBeenCalledWith(null);

    wake();                                // the restart's wait ends
    await flush();
    expect(spawn).toHaveBeenCalledTimes(1);
    expect(stopped).toHaveBeenCalledTimes(1);
    expect(m.stop()).toBe(false);          // already stopped
  });

  test('gives up after startAttempts spawns and emits stopped', async () => {
    const children = [];
    const spawn = jest.fn(() => { const c = makeChild(); children.push(c); return c; });
    const m = new LlmManager({ spawn, sleep: () => Promise.resolve(), startAttempts: 3, retryDelayMs: 1 });
    const stopped = jest.fn();
    m.on('stopped', stopped);

    m.start({});
    children[0].emit('exit', 1); await flush(); // → retry (spawn 2)
    children[1].emit('exit', 1); await flush(); // → retry (spawn 3)
    children[2].emit('exit', 1); await flush(); // exhausted → stopped

    expect(spawn).toHaveBeenCalledTimes(3);
    expect(stopped).toHaveBeenCalledWith(1);
    expect(m.running).toBe(false);
  });

  test('waits with a real timer between retries when no sleep is injected', async () => {
    const children = [];
    const spawn = jest.fn(() => { const c = makeChild(); children.push(c); return c; });
    const m = new LlmManager({ spawn, startAttempts: 2, retryDelayMs: 5 }); // default sleep

    m.start({});
    children[0].emit('exit', 1);
    await new Promise((r) => setTimeout(r, 25)); // let the real 5ms retry delay elapse
    expect(spawn).toHaveBeenCalledTimes(2);
  });

  test('stop() during the retry wait cancels the pending re-spawn', async () => {
    const children = [];
    let resolveSleep;
    const spawn = jest.fn(() => { const c = makeChild(); children.push(c); return c; });
    const m = new LlmManager({ spawn, sleep: () => new Promise((r) => { resolveSleep = r; }), startAttempts: 3, retryDelayMs: 5 });

    m.start({});
    children[0].emit('exit', 1); // schedules a retry, now waiting on sleep
    expect(m.stop()).toBe(true);  // proc already gone, but still "running" (retry pending)
    resolveSleep();
    await flush();

    expect(spawn).toHaveBeenCalledTimes(1); // retry was cancelled
    expect(m.running).toBe(false);
  });
});

// A binary that cannot be run at all (missing, not executable). Node gives the
// process no pid, emits 'error' and then 'close', and never 'exit'. Without
// 'exit' nothing said 'stopped': the GUI sat on "Starting…" and an llm-only CLI
// run idled forever.
describe('LlmManager spawn failure', () => {
  const flush = () => new Promise((r) => setTimeout(r, 0));
  function failing(extra = {}) {
    const children = [];
    const spawn = jest.fn(() => {
      const c = makeChild();
      delete c.pid;
      children.push(c);
      return c;
    });
    const m = new LlmManager({ spawn, sleep: () => Promise.resolve(), startAttempts: 3, retryDelayMs: 0, ...extra });
    const seen = { stopped: [], errors: [], downs: 0 };
    m.on('stopped', (code) => seen.stopped.push(code));
    m.on('error', (e) => seen.errors.push(e.message));
    m.on('ctx-downgrade', () => { seen.downs++; });
    return { m, spawn, children, seen };
  }
  const enoent = () => Object.assign(new Error('spawn llama-server ENOENT'), { code: 'ENOENT' });

  test('says stopped at once, with no retries and no step down the ladder', async () => {
    const { m, spawn, children, seen } = failing();
    m.start({ modelPath: '/m.gguf', ctxLadder: [262144, 131072] });
    children[0].emit('error', enoent());
    await flush();
    expect(seen.errors).toEqual(['spawn llama-server ENOENT']);
    expect(seen.stopped).toEqual([null]);
    expect(seen.downs).toBe(0);
    expect(spawn).toHaveBeenCalledTimes(1);
    expect(m.running).toBe(false);
    expect(m.proc).toBeNull();
    // Node sends no 'exit' after this, but one that came must not end it twice.
    children[0].emit('exit', -2);
    await flush();
    expect(seen.stopped).toEqual([null]);
    expect(spawn).toHaveBeenCalledTimes(1);
    // And the manager can be started again.
    expect(m.start({ modelPath: '/m.gguf' })).toBe(true);
    expect(spawn).toHaveBeenCalledTimes(2);
  });

  test('a stop() before the error still gets its stopped', () => {
    // A caller waiting for the LLM to stop waits on this. The kill does nothing to a process
    // that never started, so no exit is coming.
    const { m, children, seen } = failing();
    m.start({});
    expect(m.stop()).toBe(true);
    children[0].emit('error', enoent());
    expect(seen.stopped).toEqual([null]);
  });

  test('a late error from an earlier process does not stop the one now running', async () => {
    const { m, spawn, children, seen } = failing();
    m.start({});
    children[0].emit('exit', 1);   // exited before ready → retry
    await flush();
    expect(spawn).toHaveBeenCalledTimes(2);
    children[0].emit('error', enoent());
    expect(seen.stopped).toEqual([]);
    expect(m.running).toBe(true);
  });

  test('an error from a process that started waits for its exit', () => {
    const child = makeChild();
    const m = new LlmManager({ spawn: () => child });
    const stopped = jest.fn();
    m.on('stopped', stopped);
    m.on('error', () => {});
    m.start({});
    child.emit('error', new Error('kill EPERM'));
    expect(stopped).not.toHaveBeenCalled();
    expect(m.running).toBe(true);
    child.emit('exit', 1);
    expect(stopped).toHaveBeenCalledWith(1);
  });
});

// A large-context model is the one case where "won't start" is a sizing problem
// the client can fix itself, so it walks a ladder of context sizes down instead
// of restarting forever at a size the card cannot hold.
describe('LlmManager context ladder', () => {
  function ladderManager(extra = {}) {
    const children = [];
    const spawn = jest.fn(() => { const c = makeChild(); children.push(c); return c; });
    const m = new LlmManager({
      spawn, sleep: () => Promise.resolve(), startAttempts: 2, retryDelayMs: 0, ...extra,
    });
    return { m, spawn, children };
  }
  const ctxOf = (spawn, i) => {
    const args = spawn.mock.calls[i][1];
    return args[args.indexOf('--ctx-size') + 1];
  };
  const flush = () => new Promise((r) => setTimeout(r, 0));

  test('starts at the top rung', () => {
    const { m, spawn } = ladderManager();
    m.start({ modelPath: '/m.gguf', ctxLadder: [262144, 65536], ctxSize: 999 });
    // The ladder wins over a bare ctxSize — otherwise the two could disagree and
    // the server would be asked for a window the caller never chose.
    expect(ctxOf(spawn, 0)).toBe('262144');
  });

  test('exhausts the start retries at one rung BEFORE dropping to the next', async () => {
    // A port-bind clash also exits before ready. Shrinking the context because
    // the previous server had not released 8080 would apply the wrong fix, and
    // apply it permanently — so the retries at the current size come first.
    const { m, spawn, children } = ladderManager();
    const down = jest.fn();
    m.on('ctx-downgrade', down);
    m.start({ modelPath: '/m.gguf', ctxLadder: [262144, 65536] });

    children[0].emit('exit', 1);
    await flush();
    expect(spawn).toHaveBeenCalledTimes(2);
    expect(ctxOf(spawn, 1)).toBe('262144');   // still the same rung
    expect(down).not.toHaveBeenCalled();

    children[1].emit('exit', 1);
    await flush();
    expect(spawn).toHaveBeenCalledTimes(3);
    expect(ctxOf(spawn, 2)).toBe('65536');    // now it steps down
    expect(down).toHaveBeenCalledWith({ from: 262144, to: 65536 });
  });

  test('gives up once the ladder is spent, rather than looping forever', async () => {
    const { m, spawn, children } = ladderManager();
    const stopped = jest.fn();
    m.on('stopped', stopped);
    m.start({ modelPath: '/m.gguf', ctxLadder: [262144, 65536] });

    for (let i = 0; i < 4; i++) { children[i].emit('exit', 1); await flush(); }
    expect(spawn).toHaveBeenCalledTimes(4);   // 2 attempts x 2 rungs
    expect(stopped).toHaveBeenCalledWith(1);
    expect(m.running).toBe(false);
  });

  test('a server that becomes ready never downgrades', async () => {
    // Reaching ready proves the size fits. A later exit is a crash, and a crash
    // must not quietly shrink the context the node advertises.
    const { m, spawn, children } = ladderManager({ crashRestarts: 1 });
    const down = jest.fn();
    m.on('ctx-downgrade', down);
    m.start({ modelPath: '/m.gguf', ctxLadder: [262144, 65536] });

    children[0].stderr.emit('data', 'main: server is listening on http://127.0.0.1:8080 - starting the main loop\n');
    expect(m.ready).toBe(true);
    children[0].emit('exit', 1);
    await flush();

    expect(down).not.toHaveBeenCalled();
    expect(ctxOf(spawn, 1)).toBe('262144');
  });

  test('no ladder means the caller ctxSize is used unchanged', async () => {
    const { m, spawn, children } = ladderManager();
    m.start({ modelPath: '/m.gguf', ctxSize: 32768 });
    expect(ctxOf(spawn, 0)).toBe('32768');
    children[0].emit('exit', 1);
    await flush();
    expect(ctxOf(spawn, 1)).toBe('32768');
  });

  test('junk rungs are ignored rather than asked for', () => {
    const { m, spawn } = ladderManager();
    m.start({ modelPath: '/m.gguf', ctxLadder: [0, -5, 65536], ctxSize: 1 });
    expect(ctxOf(spawn, 0)).toBe('65536');
  });
});

describe('LlmManager busy (a prompt is running)', () => {
  const START = 'slot launch_slot_: id  0 | task 7 | processing task, is_child = 0\n';
  const END = 'slot      release: id  0 | task 7 | stop processing: n_tokens = 40, truncated = 0\n';

  function started() {
    const child = makeChild();
    const m = new LlmManager({ spawn: () => child, sleep: () => new Promise(() => {}) });
    const busy = [];
    m.on('busy', (b) => busy.push(b));
    m.start({ modelPath: '/m.gguf' });
    return { child, m, busy };
  }

  test('fires busy when a slot starts a request and idle when it ends', () => {
    const { child, m, busy } = started();
    expect(m.isBusy()).toBe(false);
    child.stderr.emit('data', START);
    expect(m.isBusy()).toBe(true);
    child.stderr.emit('data', END);
    expect(m.isBusy()).toBe(false);
    expect(busy).toEqual([true, false]);
  });

  test('reads stdout too', () => {
    const { child, busy } = started();
    child.stdout.emit('data', START + END);
    expect(busy).toEqual([true, false]);
  });

  test('a line cut across two chunks still counts', () => {
    const { child, busy } = started();
    child.stderr.emit('data', START);
    child.stderr.emit('data', END.slice(0, 30));
    expect(busy).toEqual([true]);
    child.stderr.emit('data', END.slice(30));
    expect(busy).toEqual([true, false]);
  });

  test('stays busy until the last of several slots ends', () => {
    const { child, busy } = started();
    child.stderr.emit('data', START + START.replace('id  0', 'id  1'));
    child.stderr.emit('data', END);
    expect(busy).toEqual([true]);
    child.stderr.emit('data', END.replace('id  0', 'id  1'));
    expect(busy).toEqual([true, false]);
  });

  test('a server that exits mid-request is no longer busy', () => {
    const { child, m, busy } = started();
    child.stderr.emit('data', START + 'half a line');
    m.stop();
    child.emit('exit', 0);
    expect(busy).toEqual([true, false]);
    expect(m.isBusy()).toBe(false);
  });

  test('remembers the bus id of the card it loaded on, and forgets it on a respawn', () => {
    const { child, m } = started();
    expect(m.deviceBusId).toBeNull();
    child.stderr.emit('data', 'llama_model_load_from_file_impl: using device Vulkan0 (NVIDIA GeForce RTX 3090) (0000:02:00.0) - 23893 MiB free\n');
    expect(m.deviceBusId).toBe('0000:02:00.0');
    m._spawn();
    expect(m.deviceBusId).toBeNull();
  });

  test('an exit while idle fires nothing', () => {
    const { child, m, busy } = started();
    m.stop();
    child.emit('exit', 0);
    expect(busy).toEqual([]);
  });
});

// The card dropped out from under llama-server. It stays up and fails every
// request after that, so we kill it and start a fresh one. From a node that
// failed every job sent to it, pausing mining for each one.
describe('LlmManager lost GPU', () => {
  const READY = 'srv  llama_server: model loaded\n';
  const START = 'slot launch_slot_: id  0 | task 0 | processing task, is_child = 0\n';
  const LOST = '4.55.314.438 E srv  update_slots: decode() failed: vk::Device::waitForFences: ErrorDeviceLost\n';
  const REPEAT = '4.55.314.461 E srv    send_error: task id = 0, error: decode() failed: vk::Device::waitForFences: ErrorDeviceLost\n';
  const END = 'slot      release: id  0 | task 0 | stop processing: n_tokens = 106, truncated = 0\n';
  const NEXT = '9.52.225.242 E slot      iterate: id  0 | task 14 | got exception: vk::Queue::submit: ErrorDeviceLost\n';
  const flush = () => new Promise((r) => setImmediate(r));

  function serving(opts = {}) {
    const children = [];
    const spawn = jest.fn(() => { const c = makeChild(); children.push(c); return c; });
    const waits = [];
    const m = new LlmManager({
      spawn, sleep: (ms) => { waits.push(ms); return Promise.resolve(); }, retryDelayMs: 1, ...opts,
    });
    const logs = [];
    const busy = [];
    const stopped = jest.fn();
    const crashed = jest.fn();
    const gpuLost = jest.fn();
    m.on('log', (l) => logs.push(l.line));
    m.on('busy', (b) => busy.push(b));
    m.on('stopped', stopped);
    m.on('crashed', crashed);
    m.on('gpu-lost', gpuLost);
    m.start({ modelPath: '/m.gguf' });
    children[0].stderr.emit('data', READY);
    return { m, spawn, children, waits, logs, busy, stopped, crashed, gpuLost };
  }

  // Lose the GPU on the newest server and let it die, as the kill makes it do.
  async function lose(t) {
    const c = t.children[t.children.length - 1];
    c.stderr.emit('data', READY + START + LOST);
    c.emit('exit', null);
    await flush();
  }

  test('kills the server once and starts a fresh one, after a pause for the driver', async () => {
    const t = serving();
    const c = t.children[0];
    c.stderr.emit('data', START + LOST + REPEAT + END);
    expect(c.kill).toHaveBeenCalledTimes(1);
    expect(c.kill).toHaveBeenCalledWith('SIGKILL');
    // Every request after the first logs it again. One kill is enough.
    c.stderr.emit('data', START + NEXT);
    expect(c.kill).toHaveBeenCalledTimes(1);
    expect(t.logs).toContain('local LLM lost its GPU (the driver reset or dropped the card) — stopping llama-server');

    c.emit('exit', null);
    await flush();
    expect(t.spawn).toHaveBeenCalledTimes(2);
    // A driver reset takes a few seconds; starting sooner can find no card.
    expect(t.waits).toEqual([10000]);
    expect(t.crashed).toHaveBeenCalledWith(expect.objectContaining({ restartInMs: 10000, attempt: 1 }));
    // A killed process's exit code says nothing, so the log says what happened,
    // and counts against the cap that applies.
    expect(t.logs).toContain('local LLM lost its GPU — restarting in 10s (1/3 within 60 minutes)');
    expect(t.logs.some((l) => /code null/.test(l))).toBe(false);
    expect(t.stopped).not.toHaveBeenCalled();
    expect(t.gpuLost).not.toHaveBeenCalled();
  });

  test('a request that never logs its end still lets mining resume', async () => {
    const t = serving();
    t.children[0].stderr.emit('data', START + NEXT);
    expect(t.children[0].kill).toHaveBeenCalledWith('SIGKILL');
    t.children[0].emit('exit', null);
    await flush();
    expect(t.busy).toEqual([true, false]);
  });

  test('the error split across two chunks still counts', () => {
    const t = serving();
    t.children[0].stderr.emit('data', START + LOST.slice(0, 40));
    expect(t.children[0].kill).not.toHaveBeenCalled();
    t.children[0].stderr.emit('data', LOST.slice(40));
    expect(t.children[0].kill).toHaveBeenCalledWith('SIGKILL');
  });

  test('ignores the error when no request is running', () => {
    // It comes from a running request. Outside one, it is only text the server
    // printed, such as a request echoed into the log.
    const t = serving();
    t.children[0].stderr.emit('data', LOST);
    expect(t.children[0].kill).not.toHaveBeenCalled();
  });

  test('leaves a server we are already stopping alone', () => {
    const t = serving();
    t.children[0].stderr.emit('data', START);
    t.m.stop();
    t.children[0].stderr.emit('data', LOST);
    expect(t.children[0].kill).toHaveBeenCalledTimes(1);
    expect(t.children[0].kill).not.toHaveBeenCalledWith('SIGKILL');
  });

  test('a late line from a server that already exited does not kill its replacement', async () => {
    const t = serving();
    t.children[0].emit('exit', 1);
    await flush();
    t.children[1].stderr.emit('data', READY + START);
    t.children[0].stderr.emit('data', LOST);
    expect(t.children[0].kill).not.toHaveBeenCalled();
    expect(t.children[1].kill).not.toHaveBeenCalled();
    // And an ordinary crash of the replacement is still reported as one.
    t.children[1].emit('exit', 1);
    await flush();
    expect(t.logs).toContain('local LLM crashed (code 1) after serving — restarting in 0s (2/5)');
  });

  test('a slower crash backoff wins over the pause for the driver', async () => {
    const t = serving({ retryDelayMs: 20000 });
    await lose(t);
    expect(t.waits).toEqual([20000]);
  });

  test('gives up after three lost GPUs in an hour, and says so', async () => {
    let now = 0;
    const t = serving({ now: () => now });
    await lose(t);
    now += 20 * 60 * 1000;
    await lose(t);
    expect(t.spawn).toHaveBeenCalledTimes(3);
    expect(t.logs).toContain('local LLM lost its GPU — restarting in 10s (2/3 within 60 minutes)');
    now += 20 * 60 * 1000;
    await lose(t);
    // A card that keeps losing its GPU would otherwise reload the model for
    // every request, forever: it can sit idle between losses for longer than
    // the crash tally waits before it forgives.
    expect(t.spawn).toHaveBeenCalledTimes(3);
    expect(t.stopped).toHaveBeenCalledTimes(1);
    expect(t.m.running).toBe(false);
    expect(t.logs).toContain('local LLM lost its GPU 3 times in 60 minutes — giving up. See Logs.');
    // Said apart from 'stopped', and before it, so the shell can remember the
    // card before it reacts to the stop: the next start forgets these losses.
    expect(t.gpuLost).toHaveBeenCalledTimes(1);
    expect(t.gpuLost).toHaveBeenCalledWith({ losses: 3 });
    expect(t.gpuLost.mock.invocationCallOrder[0]).toBeLessThan(t.stopped.mock.invocationCallOrder[0]);
  });

  test('losses more than an hour apart keep restarting', async () => {
    let now = 0;
    const t = serving({ now: () => now });
    for (let i = 0; i < 4; i++) {
      await lose(t);
      now += 61 * 60 * 1000;
    }
    expect(t.spawn).toHaveBeenCalledTimes(5);
    expect(t.stopped).not.toHaveBeenCalled();
  });

  test('the window and the pause can be set', async () => {
    let now = 0;
    const t = serving({ now: () => now, gpuLossLimit: 2, gpuLossWindowMs: 10 * 60 * 1000, gpuLossRestartMs: 3000 });
    await lose(t);
    now += 11 * 60 * 1000;
    await lose(t);
    expect(t.stopped).not.toHaveBeenCalled();
    expect(t.waits).toEqual([3000, 3000]);
  });

  test('a fresh start forgets earlier losses', async () => {
    const t = serving({ gpuLossLimit: 2 });
    await lose(t);
    t.m.stop();
    t.children[1].emit('exit', 0);
    await flush();
    t.m.start({ modelPath: '/m.gguf' });
    await lose(t);
    expect(t.stopped).toHaveBeenCalledTimes(1); // the user's stop, not a give-up
    expect(t.gpuLost).not.toHaveBeenCalled();
    expect(t.m.running).toBe(true);
  });
});

// A model that never loads says 'load-failed' before 'stopped', so the shell
// can try a smaller one. One that ran out of memory is not retried at the same
// size: memory does not come back the way a port does.
describe('LlmManager load-failed', () => {
  function failManager(extra = {}) {
    const children = [];
    const spawn = jest.fn(() => { const c = makeChild(); children.push(c); return c; });
    const m = new LlmManager({ spawn, sleep: () => Promise.resolve(), startAttempts: 3, retryDelayMs: 0, ...extra });
    const events = [];
    const logs = [];
    m.on('load-failed', (e) => events.push(['load-failed', e]));
    m.on('stopped', (c) => events.push(['stopped', c]));
    m.on('log', (l) => logs.push(l.line));
    return { m, spawn, children, events, logs };
  }
  const flush = () => new Promise((r) => setTimeout(r, 0));
  const OOM = 'ggml_vulkan: Device memory allocation of size 2147483648 failed.\n';
  const READY = 'main: server is listening on http://127.0.0.1:8080 - starting the main loop\n';

  test('out of memory while loading: no retries at that size, then oom and stopped', async () => {
    const t = failManager();
    t.m.start({ modelPath: '/m.gguf' });
    t.children[0].stderr.emit('data', OOM);
    t.children[0].emit('exit', 1);
    await flush();
    expect(t.spawn).toHaveBeenCalledTimes(1);
    expect(t.events).toEqual([['load-failed', { reason: 'oom' }], ['stopped', 1]]);
    expect(t.logs).toContain('local LLM ran out of memory while loading — not retrying at this size');
  });

  test('out of memory steps down the context ladder at once, and a fresh process starts clean', async () => {
    const t = failManager();
    t.m.start({ modelPath: '/m.gguf', ctxLadder: [65536, 32768] });
    t.children[0].stderr.emit('data', OOM);
    t.children[0].emit('exit', 1);
    await flush();
    expect(t.spawn).toHaveBeenCalledTimes(2); // straight to the next rung
    // The new process has not run out of memory: a plain exit retries again.
    t.children[1].emit('exit', 1);
    await flush();
    expect(t.spawn).toHaveBeenCalledTimes(3);
    t.children[2].emit('exit', 1); await flush();
    t.children[3].emit('exit', 1); await flush();
    expect(t.events).toEqual([['load-failed', { reason: 'exited' }], ['stopped', 1]]);
  });

  test('retries spent without an out-of-memory line: exited', async () => {
    const t = failManager({ startAttempts: 2 });
    t.m.start({});
    t.children[0].emit('exit', 1); await flush();
    t.children[1].emit('exit', 1); await flush();
    expect(t.events).toEqual([['load-failed', { reason: 'exited' }], ['stopped', 1]]);
  });

  test('an out-of-memory line from a ready server, or an old process, counts for nothing', async () => {
    const t = failManager({ crashRestarts: 1 });
    t.m.start({});
    t.children[0].stderr.emit('data', READY);
    t.children[0].stderr.emit('data', OOM); // a request echoed into the log
    t.children[0].emit('exit', 1);          // a crash: restarts
    await flush();
    t.children[0].stderr.emit('data', OOM); // late line from the dead process
    t.children[1].emit('exit', 1);          // the restart retries as before
    await flush();
    expect(t.spawn).toHaveBeenCalledTimes(3);
    expect(t.events).toEqual([]);
  });

  test('a start that was ready once never says load-failed, even when it gives up', async () => {
    const t = failManager({ startAttempts: 1, crashRestarts: 1 });
    t.m.start({});
    t.children[0].stderr.emit('data', READY);
    t.children[0].emit('exit', 1); await flush();   // crash → restart
    t.children[1].stderr.emit('data', OOM);         // the restart is short of memory
    t.children[1].emit('exit', 1); await flush();
    expect(t.events).toEqual([['stopped', 1]]);
    // A new start forgets it was ever ready.
    t.m.start({});
    t.children[2].emit('exit', 1); await flush();
    expect(t.events.slice(1)).toEqual([['load-failed', { reason: 'exited' }], ['stopped', 1]]);
  });

  test('a user stop before ready is not a failed load', async () => {
    const t = failManager();
    t.m.start({});
    t.children[0].stderr.emit('data', OOM);
    t.m.stop();
    t.children[0].emit('exit', 0);
    await flush();
    expect(t.events).toEqual([['stopped', 0]]);
  });
});

// A port something else holds. Two CLI runs started together both picked 8080;
// the loser retried 8080 until it gave up for good. Now a retry moves to a free
// port, and a pinned port that stays taken is tried again slowly, not never.
describe('LlmManager port taken', () => {
  const BIND = "start: couldn't bind HTTP server socket, hostname: 127.0.0.1, port: 8080\n";
  const READY = 'main: server is listening on http://127.0.0.1:8080 - starting the main loop\n';
  const flush = () => new Promise((r) => setTimeout(r, 0));
  function portManager(extra = {}) {
    const children = [];
    const spawn = jest.fn(() => { const c = makeChild(); children.push(c); return c; });
    const waits = [];
    let wake = null;
    const { hold, ...rest } = extra;
    // Each sleep is recorded; `hold` keeps it pending until wake().
    const sleep = jest.fn((ms) => { waits.push(ms); return hold ? new Promise((r) => { wake = r; }) : Promise.resolve(); });
    const m = new LlmManager(Object.assign({ spawn, sleep, startAttempts: 2, retryDelayMs: 1 }, rest));
    const events = [];
    const logs = [];
    m.on('port', (e) => events.push(['port', e]));
    m.on('stopped', (c) => events.push(['stopped', c]));
    m.on('load-failed', (e) => events.push(['load-failed', e]));
    m.on('log', (l) => logs.push(l.line));
    const portArg = (i) => { const a = spawn.mock.calls[i][1]; return a[a.indexOf('--port') + 1]; };
    return { m, spawn, children, waits, events, logs, portArg, wake: () => wake() };
  }

  // An out-of-memory line before a bind failure doesn't make it an OOM: the port moves, the context stays.
  test('a bind failure after an out-of-memory line still moves the port', async () => {
    const findFreePort = jest.fn(async () => 8081);
    const t = portManager({ findFreePort });
    t.m.start({});
    t.children[0].stderr.emit('data', 'graph_reserve: failed to allocate compute buffers' + String.fromCharCode(10));
    t.children[0].stderr.emit('data', BIND);
    t.children[0].emit('exit', 1);
    await flush();
    expect(t.portArg(1)).toBe('8081');
    expect(t.events).toEqual([['port', { from: 8080, to: 8081 }]]);
    expect(t.logs).not.toContain('local LLM ran out of memory while loading — not retrying at this size');
  });

  test('a retry after a bind failure moves to a free port above the taken one', async () => {
    const findFreePort = jest.fn(async () => 8081);
    const t = portManager({ findFreePort });
    t.m.start({});
    t.children[0].stderr.emit('data', BIND);
    t.children[0].emit('exit', 1);
    await flush();
    expect(findFreePort).toHaveBeenCalledWith('127.0.0.1', 8081, 10);
    expect(t.portArg(1)).toBe('8081');
    expect(t.m.baseUrl).toBe('http://127.0.0.1:8081');
    expect(t.events).toEqual([['port', { from: 8080, to: 8081 }]]);
    expect(t.logs).toContain('local LLM: port 8080 is taken — moving to port 8081');
    // It comes up there.
    t.children[1].stderr.emit('data', READY);
    expect(t.m.ready).toBe(true);
  });

  test('moves from the host and port it was given', async () => {
    const findFreePort = jest.fn(async () => 9005);
    const t = portManager({ findFreePort });
    t.m.start({ host: '0.0.0.0', port: 9000 });
    t.children[0].stderr.emit('data', BIND);
    t.children[0].emit('exit', 1);
    await flush();
    expect(findFreePort).toHaveBeenCalledWith('0.0.0.0', 9001, 10);
    expect(t.portArg(1)).toBe('9005');
  });

  test('a plain early exit retries on the same port', async () => {
    const findFreePort = jest.fn(async () => 8081);
    const t = portManager({ findFreePort });
    t.m.start({});
    t.children[0].emit('exit', 1);
    await flush();
    expect(findFreePort).not.toHaveBeenCalled();
    expect(t.portArg(1)).toBe('8080');
  });

  test('a pinned port never moves, and stays down only until it frees', async () => {
    const findFreePort = jest.fn(async () => 8081);
    const t = portManager({ findFreePort });
    t.m.start({ port: 9000, pinPort: true });
    for (let i = 0; i < 3; i++) {
      t.children[i].stderr.emit('data', BIND);
      t.children[i].emit('exit', 1);
      await flush();
    }
    expect(findFreePort).not.toHaveBeenCalled();
    expect(t.spawn).toHaveBeenCalledTimes(4);
    expect([0, 1, 2, 3].map(t.portArg)).toEqual(['9000', '9000', '9000', '9000']);
    // A quick retry first, then the slow one, which never gives up.
    expect(t.waits).toEqual([1, 60000, 60000]);
    expect(t.logs).toContain('local LLM is down: port 9000 is taken — trying again in 60s');
    expect(t.events).toEqual([]);
    t.children[3].stderr.emit('data', READY);
    expect(t.m.ready).toBe(true);
  });

  test('without findFreePort it waits on the same port, and a stop while waiting ends it', async () => {
    const t = portManager({ startAttempts: 1, portWaitMs: 5000, hold: true });
    t.m.start({});
    t.children[0].stderr.emit('data', BIND);
    t.children[0].emit('exit', 1);
    await flush();
    expect(t.waits).toEqual([5000]);
    expect(t.logs).toContain('local LLM is down: port 8080 is taken — trying again in 5s');
    t.m.stop();
    t.wake();
    await flush();
    expect(t.spawn).toHaveBeenCalledTimes(1);
    expect(t.events).toEqual([['stopped', null]]);
  });

  test('a stop while the server fails to bind does not retry', async () => {
    const t = portManager({ startAttempts: 1 });
    t.m.start({});
    t.children[0].stderr.emit('data', BIND);
    t.m.stop();
    t.children[0].emit('exit', 1);
    await flush();
    expect(t.spawn).toHaveBeenCalledTimes(1);
    expect(t.events).toEqual([['stopped', 1]]);
  });

  test('a bind line from a ready server, or an old process, counts for nothing', async () => {
    const findFreePort = jest.fn(async () => 8081);
    const t = portManager({ findFreePort, crashRestarts: 1 });
    t.m.start({});
    t.children[0].stderr.emit('data', READY);
    t.children[0].stderr.emit('data', BIND);
    t.children[0].emit('exit', 1); // a crash: restarts on the same port
    await flush();
    t.children[0].stderr.emit('data', BIND); // a late line from the dead process
    t.children[1].emit('exit', 1);
    await flush();
    expect(findFreePort).not.toHaveBeenCalled();
    expect([0, 1, 2].map(t.portArg)).toEqual(['8080', '8080', '8080']);
  });
});
