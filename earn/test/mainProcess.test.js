'use strict';

// Unit tests for the Electron main process (src/main/main.js). Everything with
// side effects is mocked — Electron, the updater, child_process, fs, http(s),
// and the local manager/IO/probe/nodeStore modules — while the pure ../shared
// modules run for real. Each scenario re-requires main.js under fresh mocks
// (jest.resetModules) so the module-global state (win, miner, llm, llmStatus)
// starts clean, then drives the captured app/ipc/updater/manager callbacks.

jest.mock('electron', () => {
  const handlers = {};
  const listeners = {};
  const appEvents = {};
  const windows = [];
  const state = { readyCb: null };
  function makeWindow() {
    const wcEvents = {};
    const events = {};
    const hooks = {};
    const w = {
      loadFile: jest.fn(),
      show: jest.fn(),
      hide: jest.fn(),
      focus: jest.fn(),
      restore: jest.fn(),
      isMinimized: jest.fn(() => false),
      on: jest.fn((ev, fn) => { events[ev] = fn; }),
      _events: events,
      isDestroyed: jest.fn(() => false),
      isVisible: jest.fn(() => false),
      isFocused: jest.fn(() => false),
      hookWindowMessage: jest.fn((msg, fn) => { hooks[msg] = fn; }),
      _hooks: hooks,
      getContentSize: jest.fn(() => [620, 650]),
      setContentSize: jest.fn(),
      webContents: {
        send: jest.fn(),
        on: jest.fn((ev, fn) => { wcEvents[ev] = fn; }),
        executeJavaScript: jest.fn(() => Promise.resolve(500)),
      },
      _wcEvents: wcEvents,
    };
    windows.push(w);
    return w;
  }
  const menu = { popup: jest.fn() };
  const trays = [];
  const powerEvents = {};
  return {
    app: {
      getPath: jest.fn(() => '/tmp/userData'),
      getVersion: jest.fn(() => '0.0.0-test'),
      isPackaged: false,
      quit: jest.fn(),
      relaunch: jest.fn(),
      on: jest.fn((ev, fn) => { appEvents[ev] = fn; }),
      whenReady: jest.fn(() => ({ then(fn) { state.readyCb = fn; } })),
      requestSingleInstanceLock: jest.fn(() => true),
      setLoginItemSettings: jest.fn(),
      getLoginItemSettings: jest.fn(() => ({ openAtLogin: false })),
      setAppUserModelId: jest.fn(),
    },
    BrowserWindow: Object.assign(jest.fn(() => makeWindow()), {
      getAllWindows: jest.fn(() => []),
    }),
    Menu: { buildFromTemplate: jest.fn(() => menu), _menu: menu },
    Tray: jest.fn(() => {
      const events = {};
      const t = {
        setToolTip: jest.fn(),
        setContextMenu: jest.fn(),
        on: jest.fn((ev, fn) => { events[ev] = fn; }),
        destroy: jest.fn(),
        _events: events,
      };
      trays.push(t);
      return t;
    }),
    Notification: Object.assign(jest.fn(() => {
      const events = {};
      return { show: jest.fn(), on: jest.fn((ev, fn) => { events[ev] = fn; }), _events: events };
    }), { isSupported: jest.fn(() => true) }),
    nativeImage: {
      createFromPath: jest.fn(() => {
        const img = { resize: jest.fn(() => ({ toPNG: jest.fn(() => 'png'), addRepresentation: jest.fn(), _size: 'resized' })) };
        return img;
      }),
    },
    powerMonitor: {
      getSystemIdleState: jest.fn(() => 'active'),
      on: jest.fn((ev, fn) => { powerEvents[ev] = fn; }),
      _events: powerEvents,
    },
    _trays: trays,
    ipcMain: {
      handle: jest.fn((ch, fn) => { handlers[ch] = fn; }),
      on: jest.fn((ch, fn) => { listeners[ch] = fn; }),
    },
    shell: { openExternal: jest.fn(() => Promise.resolve()), openPath: jest.fn(() => Promise.resolve('')) },
    crashReporter: { start: jest.fn() },
    dialog: { showMessageBox: jest.fn(() => Promise.resolve({ response: 1 })) },
    clipboard: { writeText: jest.fn() },
    _handlers: handlers,
    _listeners: listeners,
    _appEvents: appEvents,
    _windows: windows,
    _fireReady: () => state.readyCb && state.readyCb(),
  };
});

jest.mock('electron-updater', () => {
  const events = {};
  return {
    autoUpdater: {
      autoDownload: false,
      autoInstallOnAppQuit: false,
      on: jest.fn((ev, fn) => { events[ev] = fn; }),
      checkForUpdates: jest.fn(() => Promise.resolve()),
      quitAndInstall: jest.fn(),
      _events: events,
    },
  };
});

jest.mock('child_process', () => ({ spawn: jest.fn(), execFile: jest.fn() }));

// The log on disk (logFile.js has its own tests on a real folder). takeCrash
// says no crash unless a test sets it.
jest.mock('../src/main/logFile', () => ({
  makeLogFile: jest.fn(({ dir }) => ({
    dir,
    file: dir + '/earn.log',
    write: jest.fn(),
    markMining: jest.fn(),
    clearMining: jest.fn(),
    takeCrash: jest.fn(() => null),
  })),
}));

jest.mock('fs', () => {
  const fs = {
    existsSync: jest.fn(() => false),
    readFileSync: jest.fn(() => '{}'),
    writeFileSync: jest.fn(),
    copyFileSync: jest.fn(),
    chmodSync: jest.fn(),
    mkdirSync: jest.fn(),
    unlinkSync: jest.fn(),
  };
  // A JSON state file is replaced whole: written to a temp file beside it, then
  // renamed over (shared/settingsStore). The rename replays the temp file's
  // body as a write to the real path, so a test reads what landed there.
  fs.renameSync = jest.fn((from, to) => {
    const last = fs.writeFileSync.mock.calls.filter((c) => c[0] === from).pop();
    if (last) fs.writeFileSync(to, last[1]);
  });
  return fs;
});

// Default: any health probe fails fast (connection error on next tick).
jest.mock('http', () => ({
  get: jest.fn(() => {
    const req = {
      on: (ev, fn) => { if (ev === 'error') process.nextTick(fn); return req; },
      setTimeout: () => req,
      destroy: () => {},
    };
    return req;
  }),
}));
jest.mock('https', () => ({ get: jest.fn() }));

jest.mock('../src/main/io', () => ({
  postJson: jest.fn(() => Promise.resolve({ status: 200, data: {} })),
  getJson: jest.fn(() => Promise.resolve(null)),
  downloadFile: jest.fn(() => Promise.resolve()),
  streamChatCompletion: jest.fn(() => ({ done: Promise.resolve(), cancel: jest.fn() })),
  extractLlamaZip: jest.fn(() => Promise.resolve('/tmp/llm/llama-server')),
}));

jest.mock('../src/main/probe', () => ({
  detectRegion: jest.fn(() => Promise.resolve('us1')),
  detectVram: jest.fn(() => Promise.resolve(null)),
  detectGpusVram: jest.fn(() => Promise.resolve([])),
  // The board's cards: nvidia-smi's here, as each test sets them.
  detectBoardGpus: jest.fn((...a) => require('../src/main/probe').detectGpusVram(...a)),
  detectLlmGpus: jest.fn((...a) => require('../src/main/probe').detectGpusVram(...a)),
  detectPciBusIds: jest.fn(() => Promise.resolve({})),
  // llama-server's own card list. Empty by default, so every card keeps
  // --main-gpu; the tests that care set it.
  detectLlmDevices: jest.fn(() => Promise.resolve([])),
  // No card list by default: one core that places itself, which is what a rig
  // with no nvidia-smi gets. The multi-card tests set it explicitly.
  detectMinerGpus: jest.fn(() => Promise.resolve([])),
  // Nothing known about the cards: the core factory then picks the 12.8 build.
  detectCudaCards: jest.fn(() => Promise.resolve([])),
  // Empty by default: an unknown compute capability is what keeps Windows on the
  // 1.8.6 fallback, which is the shape most of these tests were written against.
  // The tests that care about the 1.9.1b Windows package set it explicitly.
  postMinerReport: jest.fn(() => Promise.resolve()),
  findFreePort: jest.fn(() => Promise.resolve(8080)),
  // GPU detection moved into probe so the GUI and the CLI share one
  // implementation — the GUI's own copy was Windows-only, which left the Linux
  // AppImage with no device name.
  detectGpuInfo: jest.fn(() => Promise.resolve(null)),
}));

jest.mock('../src/main/nodeStore', () => ({
  nodePath: jest.fn(() => '/tmp/store/node.json'),
  loadNode: jest.fn(() => null),
  saveNode: jest.fn(),
  migrateFrom: jest.fn(),
  // Serving no longer requires an account, so the app mints an identity whenever
  // a model is up. Default to an unlinked one — tests that care about the linked
  // path override it (and fakeNode() builds the same shape).
  getOrCreateNode: jest.fn(() => ({
    nodeId: 'abc123', publicKey: 'pk-test', secretKey: 'sk-test', name: null, connected: false,
  })),
}));

jest.mock('../src/main/pearlEngine', () => {
  const { EventEmitter } = require('events');
  class PearlEngine extends EventEmitter {
    constructor(opts) {
      super();
      this.opts = opts;
      this._running = false;
      this.start = jest.fn((settings) => {
        this.settings = settings;
        if (PearlEngine.startError) throw PearlEngine.startError;
        this._running = true;
      });
      this.stop = jest.fn(() => { this._running = false; });
      this.isRunning = jest.fn(() => this._running);
      this.poolConnected = jest.fn(() => true);
      this.releaseMemClocks = jest.fn();
      // The cards a pause or resume acted on: one card, unless a test says none.
      this.pauseCards = jest.fn(() => (PearlEngine.noCards ? [] : [{ index: 0, name: 'GPU0' }]));
      this.resumeCards = jest.fn(() => [{ index: 0, name: 'GPU0' }]);
      // Every planned card started, unless a test says fewer.
      this.cardCount = jest.fn(() => Math.max(1, ((this.settings && this.settings.gpus) || []).length));
      PearlEngine.instances.push(this);
    }
  }
  PearlEngine.instances = [];
  PearlEngine.startError = null;
  PearlEngine.noCards = false;
  return { PearlEngine };
});

// The Monero CPU miner: an engine that records what it is asked, the CPU facts
// its plan reads (8 CPUs, 16 GB: the default is 7 threads), and where its
// worker is. The real ones are tested in xmrEngine, cpuFacts and xmrWorker.
jest.mock('../src/main/xmrEngine', () => {
  const { EventEmitter } = require('events');
  class XmrEngine extends EventEmitter {
    constructor(opts) {
      super();
      this.opts = opts;
      this.running = false;
      this.start = jest.fn((settings) => {
        this.settings = settings;
        if (XmrEngine.noWorker) {
          // As the real one: logged, then emitted.
          this.emit('log', { level: 'error', line: 'cpu: there is no CPU miner (llmjob-xmr-worker) beside the app.' });
          this.emit('error', new Error('there is no CPU miner (llmjob-xmr-worker) beside the app.'));
          return false;
        }
        this.running = true;
        return true;
      });
      this.stop = jest.fn(() => { this.running = false; });
      this.isRunning = jest.fn(() => this.running);
      this.held = false;
      this.hold = jest.fn((on) => { const changed = this.held !== !!on; this.held = !!on; return changed; });
      this.snapshot = jest.fn(() => ({
        state: this.running ? 'mining' : 'stopped', hashrate: 1845.2, accepted: 3, rejected: 1, threads: 7,
        poolError: this.poolError,
      }));
      XmrEngine.instances.push(this);
    }
  }
  XmrEngine.instances = [];
  XmrEngine.noWorker = false;
  return { XmrEngine };
});
jest.mock('../src/main/cpuFacts', () => ({
  readCpuFacts: jest.fn(() => ({ cpus: 8, quotaCpus: null, memoryBytes: 16 * 2 ** 30, l3Bytes: null })),
}));
jest.mock('../src/main/xmrWorker', () => ({
  findWorker: jest.fn(() => '/app/resources/native/llmjob-xmr-worker'),
  makeSpawnWorker: jest.fn(() => 'spawnWorker'),
}));

jest.mock('../src/main/pearlCore', () => ({
  coreFactory: jest.fn(() => null),
}));

// The Quantus miner (Settings → GPU Coin): an engine that records what it is
// asked, and says why as the real one does when there is no core, and a core
// loader that finds one unless a test says otherwise. The real ones are tested
// in quantusEngine and quantusCore.
jest.mock('../src/main/quantusEngine', () => {
  const { EventEmitter } = require('events');
  class QuantusEngine extends EventEmitter {
    constructor(opts) {
      super();
      this.opts = opts;
      this._running = false;
      this.start = jest.fn((settings) => {
        this.settings = settings;
        if (!this.opts.factory) {
          this.emit('error', new Error('there is no Quantus core in this build'));
          return false;
        }
        this._running = true;
        return true;
      });
      this.stop = jest.fn(() => { this._running = false; });
      this.isRunning = jest.fn(() => this._running);
      this.poolConnected = jest.fn(() => true);
      QuantusEngine.instances.push(this);
    }
  }
  QuantusEngine.instances = [];
  return { QuantusEngine };
});
jest.mock('../src/main/quantusCore', () => ({
  quantusCoreFactory: jest.fn(() => ({ label: 'quantus_cuda', devices: [{ index: 0, name: 'NVIDIA GeForce RTX 4090' }] })),
}));

jest.mock('net', () => ({
  connect: jest.fn(() => ({ on: jest.fn(), write: jest.fn(), destroy: jest.fn() })),
  isIP: jest.requireActual('net').isIP,
}));

jest.mock('../src/main/llmManager', () => {
  const { EventEmitter } = require('events');
  class LlmManager extends EventEmitter {
    constructor(opts) {
      super();
      this.opts = opts;
      this.baseUrl = null;
      this._running = false;
      this.start = jest.fn((o) => {
        this._running = true;
        this.baseUrl = 'http://127.0.0.1:' + (o && o.port);
      });
      this.stop = jest.fn(() => { this._running = false; });
      this.isRunning = jest.fn(() => this._running);
      LlmManager.instances.push(this);
    }
  }
  LlmManager.instances = [];
  return { LlmManager };
});

jest.mock('../src/main/llmEngineManager', () => {
  class LlmEngineManager {
    constructor(opts) {
      this.opts = opts;
      LlmEngineManager.instances.push(this);
    }
    ensureServer(onProgress) { return LlmEngineManager.behavior.ensureServer(onProgress, this.opts); }
    ensureModel(onProgress, model) { return LlmEngineManager.behavior.ensureModel(onProgress, model); }
    ensureMmproj(onProgress, model) { return LlmEngineManager.behavior.ensureMmproj(onProgress, model); }
  }
  LlmEngineManager.instances = [];
  LlmEngineManager.behavior = {
    ensureServer: () => Promise.resolve('/tmp/llm/llama-server'),
    ensureModel: () => Promise.resolve('/tmp/llm/model.gguf'),
    // The default fleet model has no projector, so the default mock returns null
    // exactly as the real one does for a text-only model.
    ensureMmproj: () => Promise.resolve(null),
  };
  return { LlmEngineManager };
});

jest.mock('../src/main/jobWorker', () => {
  const { EventEmitter } = require('events');
  class JobWorker extends EventEmitter {
    constructor(opts) {
      super();
      this.opts = opts;
      this.start = jest.fn();
      this.stop = jest.fn();
      this.activeJobs = jest.fn(() => 1);
      JobWorker.instances.push(this);
    }
  }
  JobWorker.instances = [];
  return { JobWorker };
});

// The network gate opens real sockets, and this suite mocks http down to get(),
// so main gets a stand-in that records what it was asked to do. The real one is
// tested in lanShare.test.js.
jest.mock('../src/main/lanShare', () => {
  const share = { opts: null, sync: jest.fn(), status: jest.fn(() => null) };
  return { createLanShare: jest.fn((opts) => { share.opts = opts; return share; }), share };
});

const { EventEmitter } = require('events');
const nodeProto = require('../src/shared/node');
const { defaultWorker } = require('../src/shared/worker');

const KEYS = nodeProto.generateKeypair();
const VALID_ADDR = 'prl1p' + 'a'.repeat(30);

// main.js derives these from app.getPath('userData') with path.join, which
// yields backslashes on Windows — build the expectations the same way so the
// suite passes on every OS (same lesson as the nodeStore test).
const path = require('path');
const SETTINGS_PATH = path.join('/tmp/userData', 'settings.json');
const NODE_MIGRATE_PATH = path.join('/tmp/userData', 'node.json');

function fakeNode(extra) {
  return Object.assign({
    nodeId: 'abc123',
    publicKey: KEYS.publicKey,
    secretKey: KEYS.secretKey,
    name: null,
    connected: false,
  }, extra);
}

// ── timer capture (no real timers ever run) ──────────────────────────────────
const REAL_TIMERS = {
  setInterval: global.setInterval,
  clearInterval: global.clearInterval,
  setTimeout: global.setTimeout,
  clearTimeout: global.clearTimeout,
};
let timers = null;
function installTimers() {
  timers = { intervals: [], timeouts: [] };
  global.setInterval = jest.fn((fn, ms) => {
    const h = { fn, ms };
    h.unref = jest.fn();
    timers.intervals.push(h);
    return h;
  });
  global.setTimeout = jest.fn((fn, ms) => {
    const h = { fn, ms };
    h.unref = jest.fn();
    timers.timeouts.push(h);
    return h;
  });
  global.clearInterval = jest.fn();
  global.clearTimeout = jest.fn();
}

const REAL_PLATFORM = Object.getOwnPropertyDescriptor(process, 'platform');
function setPlatform(p) {
  Object.defineProperty(process, 'platform', { value: p, configurable: true });
}

// The llama-server download is arch-aware on macOS (arm64 vs Intel), so the
// suite has to be able to pin process.arch the same way it pins the platform.
const REAL_ARCH = Object.getOwnPropertyDescriptor(process, 'arch');
function setArch(a) {
  Object.defineProperty(process, 'arch', { value: a, configurable: true });
}

async function flush(rounds = 15) {
  for (let i = 0; i < rounds; i++) await new Promise((r) => setImmediate(r));
}

// Reset the registry, install fresh mocks/timers, and require main.js.
function loadMain(opts = {}) {
  jest.resetModules();
  installTimers();
  setPlatform(opts.platform || 'linux');
  if (opts.arch) setArch(opts.arch);
  if (opts.resourcesPath) process.resourcesPath = opts.resourcesPath;
  else delete process.resourcesPath;

  const ctx = {};
  ctx.electron = require('electron');
  ctx.updater = require('electron-updater').autoUpdater;
  ctx.cp = require('child_process');
  ctx.fs = require('fs');
  ctx.http = require('http');
  ctx.io = require('../src/main/io');
  ctx.probe = require('../src/main/probe');
  ctx.nodeStore = require('../src/main/nodeStore');
  ctx.PearlEngine = require('../src/main/pearlEngine').PearlEngine;
  ctx.XmrEngine = require('../src/main/xmrEngine').XmrEngine;
  ctx.cpuFacts = require('../src/main/cpuFacts');
  ctx.xmrWorker = require('../src/main/xmrWorker');
  ctx.LlmManager = require('../src/main/llmManager').LlmManager;
  ctx.LlmEngineManager = require('../src/main/llmEngineManager').LlmEngineManager;
  ctx.JobWorker = require('../src/main/jobWorker').JobWorker;
  ctx.lanShare = require('../src/main/lanShare').share;
  ctx.config = require('../src/shared/config');
  ctx.logFile = require('../src/main/logFile');
  ctx.appLog = () => ctx.logFile.makeLogFile.mock.results[0].value;
  ctx.timers = timers;
  if (opts.isPackaged) ctx.electron.app.isPackaged = true;
  if (opts.before) opts.before(ctx);
  require('../src/main/main');
  ctx.invoke = (ch, ...a) => ctx.electron._handlers[ch]({}, ...a);
  ctx.emit = (ch, ...a) => ctx.electron._listeners[ch]({}, ...a);
  // A window that is already listening for log lines, as the renderer's onLog
  // makes it (see send in main.js). A test of the hold-back passes logReady: false.
  if (opts.logReady !== false) ctx.emit('log:ready');
  ctx.win = () => ctx.electron._windows[0];
  ctx.sent = (ch) => ctx.electron._windows
    .flatMap((w) => w.webContents.send.mock.calls)
    .filter((c) => c[0] === ch)
    .map((c) => c[1]);
  ctx.interval = (ms) => ctx.timers.intervals.find((h) => h.ms === ms);
  ctx.timeout = (ms) => ctx.timers.timeouts.find((h) => h.ms === ms);
  return ctx;
}

async function boot(opts) {
  const ctx = loadMain(opts);
  ctx.electron._fireReady();
  await flush();
  return ctx;
}

// Wire http.get so the LLM health probe gets a response built by `respond`.
function wireHealth(ctx, respond) {
  ctx.http.get.mockImplementation((u, cb) => {
    const req = new EventEmitter();
    req.setTimeout = jest.fn((_ms, fn) => { req._onTimeout = fn; return req; });
    req.destroy = jest.fn();
    process.nextTick(() => respond(cb, req));
    return req;
  });
}
function healthRes(statusCode) {
  const res = new EventEmitter();
  res.statusCode = statusCode;
  res.resume = jest.fn();
  res.setEncoding = jest.fn();
  res.destroy = jest.fn();
  return res;
}
function wireHealthOk(ctx) {
  wireHealth(ctx, (cb) => {
    const res = healthRes(200);
    cb(res);
    res.emit('data', '{"status":"ok"}');
    res.emit('end');
  });
}

// The first load of main.js transforms and instruments it and most of the app
// with it. That one-time cost fell on the first test, and on a busy CPU it ran
// past the 5-second test timeout. Paying it here keeps every test's own time
// honest; the globals loadMain sets are put back as afterEach does.
beforeAll(() => {
  loadMain();
  Object.assign(global, REAL_TIMERS);
  delete process.resourcesPath;
  Object.defineProperty(process, 'platform', REAL_PLATFORM);
  Object.defineProperty(process, 'arch', REAL_ARCH);
}, 60000);

let errorSpy;
beforeEach(() => {
  errorSpy = jest.spyOn(console, 'error').mockImplementation(() => {});
});
afterEach(() => {
  errorSpy.mockRestore();
  Object.assign(global, REAL_TIMERS);
  delete process.resourcesPath;
  Object.defineProperty(process, 'platform', REAL_PLATFORM);
  Object.defineProperty(process, 'arch', REAL_ARCH);
});

// ── boot / window lifecycle ──────────────────────────────────────────────────

// Log lines sent before the renderer subscribes wait for it (see send).
describe('log lines before the window is listening', () => {
  const blip = (ctx, i) => ctx.updater._events.error(new Error('blip ' + i));
  const blips = (ctx) => ctx.sent('miner:log').map((l) => l.line).filter((l) => /blip/.test(l));

  it('wait for onLog, then go out in order, the last 200 of them', async () => {
    const ctx = await boot({ isPackaged: true, logReady: false });
    for (let i = 0; i < 205; i++) blip(ctx, i);
    expect(ctx.sent('miner:log')).toEqual([]);
    ctx.emit('log:ready');
    const got = blips(ctx);
    expect(got).toHaveLength(200);
    expect(got[0]).toMatch(/blip 5$/);
    expect(got[199]).toMatch(/blip 204$/);
    // Listening now: a line goes straight out.
    blip(ctx, 'now');
    expect(blips(ctx).pop()).toMatch(/blip now/);
  });

  it('a page that loads again holds them until its onLog subscribes', async () => {
    const ctx = await boot({ isPackaged: true });
    ctx.win()._wcEvents['did-start-loading']();
    blip(ctx, 'reload');
    expect(blips(ctx).some((l) => /blip reload/.test(l))).toBe(false);
    ctx.emit('log:ready');
    expect(blips(ctx).pop()).toMatch(/blip reload/);
  });

  // The parts split out of main.js see the flag as it is now, not a copy.
  it('the shared context reads the flag live', async () => {
    const ctx = await boot({ isPackaged: true });
    const shared = require('../src/main/appContext').ctx;
    expect(shared.logListening).toBe(true);
    ctx.win()._wcEvents['did-start-loading']();
    expect(shared.logListening).toBe(false);
  });
});

// The log on disk (logFile.js): every line, a mining marker, and a notice after a
// run that closed while mining.
describe('the log on disk', () => {
  it('gets every log line, window or not, and a first line naming the file', async () => {
    const ctx = loadMain({ logReady: false, isPackaged: true });
    const log = ctx.appLog();
    expect(ctx.logFile.makeLogFile).toHaveBeenCalledWith(expect.objectContaining({ dir: expect.stringMatching(/logs$/) }));
    expect(ctx.electron.crashReporter.start).toHaveBeenCalledWith({ uploadToServer: false });
    ctx.electron._fireReady();
    await flush();
    expect(log.write).toHaveBeenCalledWith('info', expect.stringMatching(/^LLMJob Earn 0\.0\.0-test on linux .*; log file: .*earn\.log$/));
    // Held back from the window (it isn't listening yet) but written to disk at once.
    ctx.updater._events.error(new Error('blip'));
    expect(log.write).toHaveBeenCalledWith(expect.any(String), expect.stringMatching(/blip/));
    expect(ctx.electron.dialog.showMessageBox).not.toHaveBeenCalled();
  });

  it('marks a mining session on START and clears it on STOP', async () => {
    const ctx = await boot();
    const log = ctx.appLog();
    ctx.emit('miner:start', {});
    expect(log.markMining).toHaveBeenCalledWith({ version: '0.0.0-test' });
    ctx.emit('miner:stop');
    expect(log.clearMining).toHaveBeenCalled();
  });

  it('after a run that closed while mining, logs it and offers the log folder', async () => {
    const ctx = loadMain();
    ctx.appLog().takeCrash.mockReturnValue({ startedAt: '2026-11-14T13:05:01.123Z' });
    ctx.electron.dialog.showMessageBox.mockResolvedValueOnce({ response: 0 });
    ctx.electron._fireReady();
    await flush();
    const lines = ctx.sent('miner:log').map((l) => l.line);
    expect(lines.some((l) => /closed unexpectedly while mining \(mining since 2026-11-14T13:05:01\.123Z\)\. Its log is in .*earn\.log/.test(l))).toBe(true);
    expect(ctx.electron.dialog.showMessageBox).toHaveBeenCalledWith(expect.objectContaining({ buttons: ['Open log folder', 'Close'] }));
    expect(ctx.electron.shell.openPath).toHaveBeenCalledWith(ctx.appLog().dir);
  });

  it('a marker with no time still gets the notice; Close opens nothing', async () => {
    const ctx = loadMain();
    ctx.appLog().takeCrash.mockReturnValue({});
    ctx.electron._fireReady();
    await flush();
    expect(ctx.sent('miner:log').some((l) => /closed unexpectedly while mining\. Its log/.test(l.line))).toBe(true);
    expect(ctx.electron.shell.openPath).not.toHaveBeenCalled();
  });

  it('a notice dialog that fails is dropped, and opens nothing', async () => {
    const ctx = loadMain();
    ctx.appLog().takeCrash.mockReturnValue({});
    ctx.electron.dialog.showMessageBox.mockRejectedValueOnce(new Error('no display'));
    ctx.electron._fireReady();
    await flush();
    expect(ctx.electron.dialog.showMessageBox).toHaveBeenCalled();
    expect(ctx.electron.shell.openPath).not.toHaveBeenCalled();
  });
});

const { ALL_LAYERS } = require('../src/shared/vram');

describe('app boot and window lifecycle', () => {
  it('creates the window, refreshes economics, and migrates the node store on ready', async () => {
    const ctx = await boot();
    expect(ctx.electron.BrowserWindow).toHaveBeenCalledTimes(1);
    expect(ctx.win().loadFile).toHaveBeenCalledWith(expect.stringContaining('index.html'));
    // economics refreshed from HeroMiners' pool stats
    expect(ctx.io.getJson).toHaveBeenCalledWith(ctx.config.ECON_API);
    // econ refresh interval registered and unref'd
    const econ = ctx.interval(10 * 60 * 1000);
    expect(econ).toBeTruthy();
    expect(econ.unref).toHaveBeenCalled();
    expect(ctx.nodeStore.migrateFrom).toHaveBeenCalledWith(NODE_MIGRATE_PATH);
    // node not connected → no pinger
    expect(ctx.interval(ctx.config.NODE.pingIntervalMs)).toBeUndefined();
  });

  it('fits the window to content and shows it on did-finish-load', async () => {
    const ctx = await boot();
    const w = ctx.win();
    w._wcEvents['did-finish-load']();
    await flush();
    expect(w.setContentSize).toHaveBeenCalledWith(620, 500);
    expect(w.show).toHaveBeenCalled();
  });

  it('does not show a window that was destroyed while measuring', async () => {
    const ctx = await boot();
    const w = ctx.win();
    w.webContents.executeJavaScript.mockRejectedValueOnce(new Error('gone'));
    w.isDestroyed.mockReturnValueOnce(false).mockReturnValue(true);
    w._wcEvents['did-finish-load']();
    await flush();
    expect(w.show).not.toHaveBeenCalled();
  });

  it('shows the window from the 1500ms fallback only while it is hidden', async () => {
    const ctx = await boot();
    const w = ctx.win();
    ctx.timeout(1500).fn();
    expect(w.show).toHaveBeenCalledTimes(1);
    w.isVisible.mockReturnValue(true);
    ctx.timeout(1500).fn();
    expect(w.show).toHaveBeenCalledTimes(1);
    w.isVisible.mockReturnValue(false);
    w.isDestroyed.mockReturnValue(true);
    ctx.timeout(1500).fn();
    expect(w.show).toHaveBeenCalledTimes(1);
  });

  it('builds a context menu for editable targets and selections only', async () => {
    const ctx = await boot();
    const w = ctx.win();
    const menuHandler = w._wcEvents['context-menu'];
    const Menu = ctx.electron.Menu;
    // The tray built its menu at startup; count only the context menu's.
    Menu.buildFromTemplate.mockClear();

    menuHandler({}, { isEditable: true, selectionText: '', editFlags: { canCut: true, canCopy: true, canPaste: true } });
    expect(Menu.buildFromTemplate).toHaveBeenCalledTimes(1);
    expect(Menu._menu.popup).toHaveBeenCalledWith({ window: w });
    const items = Menu.buildFromTemplate.mock.calls[0][0];
    expect(items.map((i) => i.role)).toEqual(['cut', 'copy', 'paste', undefined, 'selectAll']);

    menuHandler({}, { isEditable: false, selectionText: 'copy me', editFlags: {} });
    expect(Menu.buildFromTemplate).toHaveBeenCalledTimes(2);

    menuHandler({}, { isEditable: false, selectionText: '', editFlags: {} });
    expect(Menu.buildFromTemplate).toHaveBeenCalledTimes(2);

    // destroyed window: items built but never popped up
    w.isDestroyed.mockReturnValue(true);
    menuHandler({}, { isEditable: true, selectionText: '', editFlags: {} });
    expect(Menu._menu.popup).toHaveBeenCalledTimes(2);
  });

  // macOS: a Dock click brings the window back from the tray, and makes a new
  // one if it was closed. It used to do nothing while the window was hidden.
  it('shows the window on activate when none is on screen', async () => {
    const ctx = await boot();
    const activate = ctx.electron._appEvents['activate'];
    const w = ctx.win();
    activate({}, true);
    expect(w.show).not.toHaveBeenCalled();
    activate({}, false);
    expect(w.show).toHaveBeenCalledTimes(1);
    w.isDestroyed.mockReturnValue(true);
    activate({}, false);
    expect(ctx.electron.BrowserWindow).toHaveBeenCalledTimes(2);
  });

  it('starts the node pinger on boot when the machine is already linked', async () => {
    const ctx = await boot({
      before: (c) => {
        c.nodeStore.loadNode.mockReturnValue(fakeNode({ connected: true, name: 'rig' }));
      },
    });
    expect(ctx.interval(ctx.config.NODE.pingIntervalMs)).toBeTruthy();
    expect(ctx.io.postJson).toHaveBeenCalledWith(
      ctx.config.NODE.serverUrl + '/api/nodes/ping', expect.any(Object), 15000);
  });

  it('a GPU probe that blows up leaves the ping device null', async () => {
    const ctx = await boot({
      platform: 'win32',
      before: (c) => {
        c.nodeStore.loadNode.mockReturnValue(fakeNode({ connected: true, name: 'rig' }));
        c.cp.execFile.mockImplementation(() => { throw new Error('powershell missing'); });
      },
    });
    await flush();
    const pingBody = ctx.io.postJson.mock.calls.pop()[1];
    expect(pingBody).toMatchObject({ device: null, nodeId: 'abc123' });
  });

  it('window-all-closed stops everything and quits off macOS', () => {
    const ctx = loadMain();
    ctx.electron._appEvents['window-all-closed']();
    expect(ctx.electron.app.quit).toHaveBeenCalled();
  });

  it('window-all-closed does not quit on macOS', () => {
    const ctx = loadMain({ platform: 'darwin' });
    ctx.electron._appEvents['window-all-closed']();
    expect(ctx.electron.app.quit).not.toHaveBeenCalled();
  });

  // The leak this closes: Electron does NOT emit 'window-all-closed' when the
  // quit was started programmatically, which is exactly what the menu's Quit role
  // and Ctrl/Cmd+Q do. Without a before-quit hook the most ordinary way to close
  // the app skipped the only cleanup path and left llama-server and the miner
  // running — the user's GPU stayed pinned and port 8080 stayed bound.
  // 15s, not jest's default 5s: this one loads main.js, boots it and drains 15
  // rounds of the microtask queue, and on a degraded Windows runner that ran
  // past 5s and failed. It did exactly that during the v0.3.15 publish — the
  // Windows job died here, so the installer and latest.yml never uploaded and
  // the release shipped Mac + Linux only. Nothing here is slow by design, so
  // the headroom costs nothing on a healthy runner.
  it('before-quit stops the miner even when window-all-closed never fires', async () => {
    const ctx = await boot();
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    const miner = ctx.PearlEngine.instances[ctx.PearlEngine.instances.length - 1];

    expect(ctx.electron._appEvents['before-quit']).toBeInstanceOf(Function);
    ctx.electron._appEvents['before-quit']();

    expect(miner.stop).toHaveBeenCalled();
  }, 15000);

  it('before-quit is safe to run with nothing started', () => {
    const ctx = loadMain();
    expect(() => ctx.electron._appEvents['before-quit']()).not.toThrow();
  });
});

// ── simple ipc handlers ──────────────────────────────────────────────────────

describe('simple ipc handlers', () => {
  it('settings:get merges saved settings over the desktop defaults', async () => {
    const ctx = loadMain();
    const s = await ctx.invoke('settings:get');
    // worker defaults to this machine's hostname, not the shared 'rig01' constant,
    // so two rigs on one payout address don't collide into one board identity.
    expect(s).toMatchObject({ region: 'us', worker: defaultWorker(), mode: 'auto', address: '' });
    // The GPUs mine Pearl until Quantus is picked.
    expect(s).toMatchObject({ coin: 'pearl', quantusAddress: '' });
    expect(s.worker).toMatch(/^[a-z0-9-]{1,32}$/);
    // The region is filled in, but it was not saved: the renderer may pick the
    // nearest one.
    expect(s.regionSaved).toBe(false);

    ctx.fs.existsSync.mockImplementation((p) => p === SETTINGS_PATH);
    ctx.fs.readFileSync.mockReturnValue('{"address":"prl1x","mode":"llm"}');
    const s2 = await ctx.invoke('settings:get');
    expect(s2.address).toBe('prl1x');
    expect(s2.mode).toBe('llm');
    expect(s2.regionSaved).toBe(false);

    // A saved region is the user's choice, and the renderer leaves it alone.
    ctx.fs.readFileSync.mockReturnValue('{"address":"prl1x","region":"fr"}');
    expect(await ctx.invoke('settings:get')).toMatchObject({ region: 'fr', regionSaved: true });
  });

  // The pool and server name an option that exists: the saved ones, else
  // defaults, which is also what a file from before the choice gets.
  it('settings:get hands back a known pool and a server it has', async () => {
    const ctx = loadMain();
    expect(await ctx.invoke('settings:get')).toMatchObject({ pool: 'herominers', region: 'us' });
    ctx.fs.existsSync.mockImplementation((p) => p === SETTINGS_PATH);
    const saved = async (json) => {
      ctx.fs.readFileSync.mockReturnValue(json);
      const s = await ctx.invoke('settings:get');
      return [s.pool, s.region];
    };
    expect(await saved('{"pool":"kryptex","region":"eu"}')).toEqual(['kryptex', 'eu']);
    expect(await saved('{"pool":"kryptex","region":"de"}')).toEqual(['kryptex', 'us']);
    expect(await saved('{"pool":"nowhere","region":"eu"}')).toEqual(['herominers', 'us']);
    expect(await saved('{"region":"eu1"}')).toEqual(['herominers', 'de']);
  });

  // Every state file is replaced whole, through a temp file renamed over it,
  // so a power cut mid-write cannot leave half of one.
  it('saves settings through a temp file renamed over settings.json', async () => {
    const ctx = await boot();
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    const tmp = SETTINGS_PATH + '.' + process.pid + '.tmp';
    expect(ctx.fs.writeFileSync).toHaveBeenCalledWith(tmp, expect.stringContaining(VALID_ADDR), undefined);
    expect(ctx.fs.renameSync).toHaveBeenCalledWith(tmp, SETTINGS_PATH);
    ctx.emit('miner:stop');
  });

  it('settings:get logs and falls back to defaults on a corrupt settings file', async () => {
    const ctx = loadMain();
    ctx.fs.existsSync.mockImplementation((p) => p === SETTINGS_PATH);
    ctx.fs.readFileSync.mockReturnValue('not json at all');
    const s = await ctx.invoke('settings:get');
    expect(s.mode).toBe('auto');
    expect(errorSpy).toHaveBeenCalledWith(expect.stringContaining('Could not read settings'));
  });

  it('config:get, llm:status, app:version and region:detect answer directly', async () => {
    const ctx = loadMain();
    // The worker default is this machine's, the same one settings:get fills in,
    // so the renderer never falls back to the shared "rig01".
    expect(await ctx.invoke('config:get')).toEqual({
      pools: ctx.config.POOLS,
      defaults: Object.assign({}, ctx.config.DEFAULTS, { worker: defaultWorker() }),
      platform: { minerSupported: true },
      cpu: { available: 8, auto: 7, reason: null, canMine: true, worker: true },
    });
    expect(await ctx.invoke('llm:status')).toMatchObject({ ready: false, model: ctx.config.LLM.model.name });
    expect(await ctx.invoke('app:version')).toBe('0.0.0-test');
    expect(await ctx.invoke('region:detect')).toBe('us1');
    expect(ctx.probe.detectRegion).toHaveBeenCalled();
  });

  // Detection itself now lives in probe (and is tested there); main only unwraps
  // it to the plain name string the renderer's IPC contract expects. What matters
  // here is that it is NOT platform-gated any more — the old copy short-circuited
  // to null on anything but win32, which is why the Linux AppImage showed no
  // device name at all.
  it('gpu:detect returns the probed card name, on every platform', async () => {
    const ctx = loadMain({ platform: 'linux' });
    ctx.probe.detectGpuInfo.mockResolvedValue({ name: 'NVIDIA GeForce RTX 4090', count: 2 });
    expect(await ctx.invoke('gpu:detect')).toBe('NVIDIA GeForce RTX 4090');

    ctx.probe.detectGpuInfo.mockResolvedValue(null);
    expect(await ctx.invoke('gpu:detect')).toBeNull();
  });

  // The next launch reads it to decide whether to start again with a wider
  // thread pool (shared/threadPool.savedCardCount).
  it('gpu:detect saves the card count for the next launch, only when it changed', async () => {
    const FILE = path.join('/tmp/userData', 'gpu-count.json');
    const ctx = loadMain({ platform: 'win32' });
    let body = null;
    ctx.fs.existsSync.mockImplementation((p) => p === FILE && body != null);
    ctx.fs.readFileSync.mockImplementation((p) => (p === FILE ? body : '{}'));
    ctx.fs.writeFileSync.mockImplementation((p, data) => { if (p === FILE) body = data; });
    const writes = () => ctx.fs.writeFileSync.mock.calls.filter(([p]) => p === FILE).length;

    ctx.probe.detectGpuInfo.mockResolvedValue({ name: 'NVIDIA GeForce RTX 3070', count: 6 });
    await ctx.invoke('gpu:detect');
    expect(JSON.parse(body)).toEqual({ cards: 6 });
    expect(writes()).toBe(1);
    await ctx.invoke('gpu:detect');
    expect(writes()).toBe(1);

    ctx.probe.detectGpuInfo.mockResolvedValue({ name: 'NVIDIA GeForce RTX 3070', count: 2 });
    await ctx.invoke('gpu:detect');
    expect(JSON.parse(body)).toEqual({ cards: 2 });

    // No answer, or one without a count, keeps what was saved.
    for (const info of [null, { name: 'Apple M2' }]) {
      ctx.probe.detectGpuInfo.mockResolvedValue(info);
      await ctx.invoke('gpu:detect');
    }
    expect(writes()).toBe(2);
  });

  it('clipboard:write coerces null to an empty string', () => {
    const ctx = loadMain();
    ctx.emit('clipboard:write', null);
    expect(ctx.electron.clipboard.writeText).toHaveBeenCalledWith('');
    ctx.emit('clipboard:write', 'copied');
    expect(ctx.electron.clipboard.writeText).toHaveBeenCalledWith('copied');
  });

  it('open-external only opens http(s) URLs and swallows failures', async () => {
    const ctx = loadMain();
    const open = ctx.electron.shell.openExternal;
    ctx.emit('open-external', 'https://llmjob.com/x');
    expect(open).toHaveBeenCalledWith('https://llmjob.com/x');
    ctx.emit('open-external', 'http://llmjob.com/y');
    expect(open).toHaveBeenCalledTimes(2);
    ctx.emit('open-external', 'file:///etc/passwd');
    ctx.emit('open-external', 'not a url');
    expect(open).toHaveBeenCalledTimes(2);
    open.mockRejectedValueOnce(new Error('no browser'));
    ctx.emit('open-external', 'https://llmjob.com/z');
    await flush();
    expect(open).toHaveBeenCalledTimes(3);
  });

  // The other half of the resize loop. setContentSize round-trips the width back
  // through getContentSize, and on a DPI-scaled display that is not lossless —
  // so re-applying a size that was already correct still nudged the frame and
  // triggered the next fit. A fit that would change nothing must touch nothing.
  it('app:fit leaves the window alone when it already fits', async () => {
    const ctx = await boot();
    const w = ctx.win(); // getContentSize() → [620, 650]
    w.setContentSize.mockClear();

    w.webContents.executeJavaScript.mockResolvedValueOnce(650); // exactly right
    ctx.emit('app:fit');
    await flush();
    w.webContents.executeJavaScript.mockResolvedValueOnce(649); // within tolerance
    ctx.emit('app:fit');
    await flush();
    w.webContents.executeJavaScript.mockResolvedValueOnce(652);
    ctx.emit('app:fit');
    await flush();
    expect(w.setContentSize).not.toHaveBeenCalled();

    // …but a real mismatch still resizes, keeping the frame on the content.
    w.webContents.executeJavaScript.mockResolvedValueOnce(500);
    ctx.emit('app:fit');
    await flush();
    expect(w.setContentSize).toHaveBeenCalledWith(620, 500);
  });

  it('app:fit is a no-op before the window exists and measures it after', async () => {
    const ctx = loadMain();
    ctx.emit('app:fit'); // no window yet — early return
    ctx.electron._fireReady();
    await flush();
    const w = ctx.win();

    ctx.emit('app:fit');
    await flush();
    expect(w.setContentSize).toHaveBeenCalledWith(620, 500);

    // non-finite / non-positive heights are ignored
    w.setContentSize.mockClear();
    w.webContents.executeJavaScript.mockResolvedValueOnce(NaN);
    ctx.emit('app:fit');
    await flush();
    w.webContents.executeJavaScript.mockResolvedValueOnce(0);
    ctx.emit('app:fit');
    await flush();
    expect(w.setContentSize).not.toHaveBeenCalled();

    // measurement failure is swallowed
    w.webContents.executeJavaScript.mockRejectedValueOnce(new Error('nope'));
    ctx.emit('app:fit');
    await flush();

    // window destroyed between measure and resize
    w.isDestroyed.mockReturnValueOnce(false).mockReturnValueOnce(true);
    ctx.emit('app:fit');
    await flush();
    expect(w.setContentSize).not.toHaveBeenCalled();

    // window destroyed outright — early return
    w.webContents.executeJavaScript.mockClear();
    w.isDestroyed.mockReturnValue(true);
    ctx.emit('app:fit');
    await flush();
    expect(w.webContents.executeJavaScript).not.toHaveBeenCalled();
  });
});

// ── balance handlers ─────────────────────────────────────────────────────────

describe('balance handlers', () => {
  it('balance:get returns the parsed balance with a USD figure', async () => {
    const ctx = loadMain();
    ctx.io.getJson.mockResolvedValueOnce({
      stats: { balance: String(5 * 1e8) },
      payments: [{ amount: 10 * 1e8 }],
    });
    ctx.io.getJson.mockImplementation((url) => Promise.resolve(
      url.includes('blockbook') ? { totalReceived: '0', totalSent: '0' } : null));
    const b = await ctx.invoke('balance:get', VALID_ADDR);
    expect(b).toEqual({ pending: 5, paid: 10, earned: 15, usd: 15 * ctx.config.ECON.PRL_USD });
    expect(ctx.io.getJson).toHaveBeenCalledWith(
      expect.stringContaining('/api/stats_address?address=' + VALID_ADDR));
  });

  // #331: the owner's LLM rewards, from our own server by address.
  it('llm:rewards reads the address from our server, and is null on failure', async () => {
    const ctx = loadMain();
    expect(await ctx.invoke('llm:rewards', 'nope')).toBeNull();
    ctx.io.getJson.mockResolvedValueOnce({ unpaidPrl: 1 });
    expect(await ctx.invoke('llm:rewards', ' ' + VALID_ADDR.toUpperCase())).toEqual({ unpaidPrl: 1 });
    expect(ctx.io.getJson).toHaveBeenLastCalledWith(ctx.config.NODE.serverUrl + '/api/llm-rewards/' + VALID_ADDR.toLowerCase());
    ctx.io.getJson.mockRejectedValueOnce(new Error('offline'));
    expect(await ctx.invoke('llm:rewards', VALID_ADDR)).toBeNull();
  });

  it('balance:get is null for invalid addresses, fetch failures, empty and throwing payloads', async () => {
    const ctx = loadMain();
    expect(await ctx.invoke('balance:get', 'nope')).toBeNull();
    ctx.io.getJson.mockRejectedValueOnce(new Error('offline'));
    expect(await ctx.invoke('balance:get', VALID_ADDR)).toBeNull();
    ctx.io.getJson.mockResolvedValueOnce(null);
    expect(await ctx.invoke('balance:get', VALID_ADDR)).toBeNull();
    // a payload whose property access throws exercises the parse catch
    // (the pool's part is dropped; what the chain shows still stands)
    ctx.io.getJson.mockImplementation((url) => Promise.resolve(url.includes('blockbook')
      ? { totalReceived: String(16 * 1e8), totalSent: '0' }
      : { get stats() { throw new Error('boom'); } }));
    expect(await ctx.invoke('balance:get', VALID_ADDR)).toMatchObject({ pending: 0, paid: 16 });
  });

  // HeroMiners' 18 Nov 2026 relaunch dropped `balance` for an empty balance and
  // wiped `paid`. Lifetime paid then comes from what the chain says the address
  // received, and the pool alone failing still shows that.
  it('balance:get takes paid from the chain when the pool has lost it', async () => {
    const ctx = loadMain();
    const chainUrl = 'https://blockbook.pearlresearch.ai/api/v2/address/' + VALID_ADDR + '?details=basic';
    const got = (prl) => ({ totalReceived: String(prl * 1e8), totalSent: '0' });
    const answer = (pool, chain, old = null) => ctx.io.getJson.mockImplementation((url) => {
      if (url === chainUrl) return chain instanceof Error ? Promise.reject(chain) : Promise.resolve(chain);
      if (url.startsWith('https://oldpearl.herominers.com/')) return Promise.resolve(old);
      return Promise.resolve(pool);
    });
    const P = ctx.config.ECON.PRL_USD;
    answer({ stats: { firstSeen: '1795007097', paid_today: '0' }, payments: [] }, got(16));
    expect(await ctx.invoke('balance:get', VALID_ADDR)).toEqual({ pending: 0, paid: 16, earned: 16, usd: 16 * P });
    answer({ stats: { balance: String(2 * 1e8) } }, got(16));
    expect(await ctx.invoke('balance:get', VALID_ADDR)).toEqual({ pending: 2, paid: 16, earned: 18, usd: 18 * P });
    // The pool's own total wins when it is the larger one.
    answer({ stats: { balance: '0', paid: String(20 * 1e8) } }, got(16));
    expect(await ctx.invoke('balance:get', VALID_ADDR)).toEqual({ pending: 0, paid: 20, earned: 20, usd: 20 * P });
    answer(null, got(16));
    expect(await ctx.invoke('balance:get', VALID_ADDR)).toEqual({ pending: 0, paid: 16, earned: 16, usd: 16 * P });
    // Without the chain, the pool's wiped totals would show a wrong balance.
    answer({ stats: { balance: String(1e8) } }, new Error('offline'));
    expect(await ctx.invoke('balance:get', VALID_ADDR)).toBeNull();
    expect(ctx.io.getJson).toHaveBeenCalledWith(chainUrl);
    // The pre-relaunch pool's unpaid balance still counts until it moves over.
    // Its paid total plus the new pool's stands when the chain shows no more.
    answer({ stats: { firstSeen: '1795007097' } }, got(16),
      { stats: { balance: String(0.5 * 1e8), paid: String(15 * 1e8) } });
    expect(await ctx.invoke('balance:get', VALID_ADDR)).toEqual({ pending: 0.5, paid: 16, earned: 16.5, usd: 16.5 * P });
    answer({ stats: { balance: String(1e8) } }, got(0), { stats: { balance: String(0.5 * 1e8), paid: String(15 * 1e8) } });
    expect(await ctx.invoke('balance:get', VALID_ADDR)).toEqual({ pending: 1.5, paid: 15, earned: 16.5, usd: 16.5 * P });
    expect(ctx.io.getJson).toHaveBeenCalledWith(
      'https://oldpearl.herominers.com/api/stats_address?address=' + VALID_ADDR + '&longpoll=false');
  });

  // The explorer counts change an address paid back to itself as received.
  it('balance:get leaves out what the address paid itself, page by page', async () => {
    const ctx = loadMain();
    const base = 'https://blockbook.pearlresearch.ai/api/v2/address/' + VALID_ADDR;
    const tx = (txid, prl) => ({ txid, confirmations: 1, vout: [{ value: String(prl * 1e8), addresses: [VALID_ADDR] }] });
    const answer = (pageOf) => ctx.io.getJson.mockImplementation((url) => {
      if (url === base + '?details=basic') return Promise.resolve({ totalReceived: String(100 * 1e8), totalSent: String(90 * 1e8) });
      const m = url.startsWith(base) && url.match(/&page=(\d+)$/);
      if (m) return Promise.resolve(pageOf(Number(m[1])));
      return Promise.resolve({ stats: { firstSeen: '1' } });
    });
    const paid = async () => { const b = await ctx.invoke('balance:get', VALID_ADDR); return b && b.paid; };
    // 'b' is on both pages, pushed on by a new spend: it counts once.
    answer((p) => ({ page: p, totalPages: 2, transactions: p === 1 ? [tx('a', 30), tx('b', 10)] : [tx('b', 10), tx('c', 5)] }));
    expect(await paid()).toBe(55);
    answer((p) => (p === 1 ? { page: 1, totalPages: 2, transactions: [tx('a', 30)] } : null));
    expect(await paid()).toBeNull();
    // An address with more spends than it will read shows no figure.
    answer((p) => ({ page: p, totalPages: -1, transactions: [tx('t' + p, 1)] }));
    expect(await paid()).toBeNull();
    expect(ctx.io.getJson).toHaveBeenCalledWith(expect.stringMatching(/&page=10$/));
    expect(ctx.io.getJson).not.toHaveBeenCalledWith(expect.stringMatching(/&page=11$/));
  });

  // Kryptex answers in whole coins, from its own API.
  it('balance:get reads Kryptex when Settings picks it for Pearl', async () => {
    const ctx = loadMain();
    ctx.io.getJson.mockResolvedValueOnce({ reward: { week: 1 }, paid: 2, unpaid: 0.5 });
    expect(await ctx.invoke('balance:get', VALID_ADDR, 'kryptex'))
      .toEqual({ pending: 0.5, paid: 2, earned: 2.5, usd: 2.5 * ctx.config.ECON.PRL_USD });
    expect(ctx.io.getJson).toHaveBeenLastCalledWith(
      'https://pool.kryptex.com/prl/api/v1/miner/payouts/' + VALID_ADDR + '/stats');
    ctx.io.getJson.mockRejectedValueOnce(new Error('offline'));
    expect(await ctx.invoke('balance:get', VALID_ADDR, 'kryptex')).toBeNull();
    ctx.io.getJson.mockResolvedValueOnce({ paid: 'x', unpaid: 1 });
    expect(await ctx.invoke('balance:get', VALID_ADDR, 'kryptex')).toBeNull();
    expect(await ctx.invoke('balance:get', 'nope', 'kryptex')).toBeNull();
  });

  it('live economics feed the balance USD conversion', async () => {
    const ctx = loadMain({
      before: (c) => {
        c.io.getJson.mockImplementation((url) => {
          if (url === c.config.ECON_API) {
            return Promise.resolve({ lastblock: { difficulty: '34450000', reward: '227800000000' }, pool: { price: { usd: '0.5' } } });
          }
          if (url.includes('blockbook')) return Promise.resolve({ totalReceived: '0', totalSent: '0' });
          return Promise.resolve(null);
        });
      },
    });
    ctx.electron._fireReady();
    await flush();
    ctx.io.getJson.mockResolvedValueOnce({ stats: { balance: String(10 * 1e8) } });
    const b = await ctx.invoke('balance:get', VALID_ADDR);
    expect(b.usd).toBe(5);
  });
});

// ── updater ──────────────────────────────────────────────────────────────────

describe('updater', () => {
  it('walks the dev flow (checking → latest) for an unpackaged manual check', async () => {
    const ctx = await boot();
    ctx.emit('app:update:check');
    expect(ctx.sent('app:update')).toEqual([expect.objectContaining({ phase: 'checking' })]);
    ctx.timeout(700).fn();
    expect(ctx.sent('app:update')[1]).toMatchObject({ phase: 'latest' });
    expect(ctx.updater.checkForUpdates).not.toHaveBeenCalled();
  });

  it('wires autoUpdater in a packaged app and relays every phase', async () => {
    const ctx = await boot({ isPackaged: true });
    expect(ctx.updater.autoDownload).toBe(true);
    expect(ctx.updater.autoInstallOnAppQuit).toBe(true);
    expect(ctx.updater.checkForUpdates).toHaveBeenCalledTimes(1);
    const ev = ctx.updater._events;

    ev['checking-for-update']();
    ev['update-available']({ version: '9.9.9' });
    ev['update-not-available']();
    ev['download-progress']({ percent: 42 });
    ev['update-downloaded']({ version: '9.9.9' });
    ev['error'](new Error('feed broke'));
    ev['error']('plain string failure');

    const phases = ctx.sent('app:update').map((u) => u.phase);
    expect(phases).toEqual(['checking', 'available', 'none', 'progress', 'ready', 'error', 'error']);
    const logs = ctx.sent('miner:log').map((l) => l.line);
    expect(logs).toContain('update check failed: feed broke');
    expect(logs).toContain('update check failed: plain string failure');
  });

  // A rig that launched while GitHub's releases feed was down used to never
  // check again for the life of the process — it would sit on a broken build
  // until someone restarted it. Observed in the wild as a five-second 503
  // window on releases.atom.
  it('re-checks for updates on a timer, not just at startup', async () => {
    const ctx = await boot({ isPackaged: true });
    expect(ctx.updater.checkForUpdates).toHaveBeenCalledTimes(1);

    ctx.interval(ctx.config.NETWORK.updateCheckIntervalMs).fn();
    expect(ctx.updater.checkForUpdates).toHaveBeenCalledTimes(2);
  });

  it('a packaged manual check reports "latest" when nothing is found', async () => {
    const ctx = await boot({ isPackaged: true });
    ctx.emit('app:update:check');
    await flush();
    ctx.updater._events['update-not-available']();
    const phases = ctx.sent('app:update').map((u) => u.phase);
    expect(phases).toEqual(['checking', 'latest']);
  });

  // electron-updater emits 'error' and then rethrows, so a failed check used to
  // be logged twice — once by the event handler, once by the promise catch —
  // and every network blip printed a duplicate pair in the user's log.
  it('logs a failed check once, not once per code path', async () => {
    const ctx = await boot({
      isPackaged: true,
      before: (c) => c.updater.checkForUpdates.mockImplementation(() => {
        // what the real updater does: emit, then reject with the same error
        const err = new Error('rate limited');
        if (c.updater._events.error) c.updater._events.error(err);
        return Promise.reject(err);
      }),
    });
    await flush();
    const failures = ctx.sent('miner:log').map((l) => l.line)
      .filter((l) => l.startsWith('update check failed:'));
    expect(failures).toEqual(['update check failed: rate limited']);

    ctx.emit('app:update:check');
    await flush();
    expect(ctx.sent('app:update').map((u) => u.phase))
      .toEqual(['error', 'checking', 'error']);
    // the failed manual check reset the flag: the next silent result is 'none'
    ctx.updater._events['update-not-available']();
    expect(ctx.sent('app:update').map((u) => u.phase).slice(-1)).toEqual(['none']);
  });

  // One Windows install's resources/app-update.yml was all NUL bytes, after an
  // update was cut off. electron-updater reads it before every check, so every
  // check failed and the app could never update itself again.
  describe('a damaged app-update.yml', () => {
    const CONFIG = path.join('/res', 'app-update.yml');
    const COPY = path.join('/tmp/userData', 'app-update.yml');
    const { UPDATE_CONFIG } = require('../src/shared/updateConfig');
    const onDisk = (text) => (c) => c.fs.readFileSync.mockImplementation((p) => {
      if (p !== CONFIG) return '{}';
      if (text == null) throw Object.assign(new Error('ENOENT'), { code: 'ENOENT' });
      return text;
    });
    const logs = (ctx) => ctx.sent('miner:log').filter((l) => /app-update\.yml/.test(l.line));

    it('is replaced by a good copy before the first check', async () => {
      let readFrom;
      const ctx = await boot({
        isPackaged: true,
        resourcesPath: '/res',
        before: (c) => {
          onDisk('\0'.repeat(96))(c);
          c.updater.checkForUpdates.mockImplementation(() => { readFrom = c.updater.updateConfigPath; return Promise.resolve(); });
        },
      });
      expect(ctx.fs.writeFileSync).toHaveBeenCalledWith(COPY, UPDATE_CONFIG);
      expect(readFrom).toBe(COPY);
      expect(logs(ctx)).toEqual([{ level: 'warn', line: 'the updater\'s app-update.yml was missing or damaged — using a good copy from the app\'s data folder' }]);
    });

    // It runs at startup, before the renderer subscribes to log lines (after
    // its first round trips), and the warning was dropped. It waits now.
    it('and the warning reaches a window that starts listening late', async () => {
      const ctx = await boot({ isPackaged: true, resourcesPath: '/res', logReady: false, before: onDisk(null) });
      expect(logs(ctx)).toEqual([]);
      ctx.emit('log:ready');
      expect(logs(ctx)).toEqual([{ level: 'warn', line: 'the updater\'s app-update.yml was missing or damaged — using a good copy from the app\'s data folder' }]);
    });

    it('and so is a missing one', async () => {
      const ctx = await boot({ isPackaged: true, resourcesPath: '/res', before: onDisk(null) });
      expect(ctx.updater.updateConfigPath).toBe(COPY);
    });

    it('a good one is left alone', async () => {
      const ctx = await boot({ isPackaged: true, resourcesPath: '/res', before: onDisk(UPDATE_CONFIG) });
      expect(ctx.updater.updateConfigPath).toBeUndefined();
      expect(ctx.fs.writeFileSync).not.toHaveBeenCalledWith(COPY, expect.anything());
      expect(logs(ctx)).toEqual([]);
    });

    // The check still runs: it fails as it did before, and says why.
    it('a copy that cannot be written is logged, and the check runs anyway', async () => {
      const ctx = await boot({
        isPackaged: true,
        resourcesPath: '/res',
        before: (c) => {
          onDisk('\0')(c);
          c.fs.writeFileSync.mockImplementation((p) => { if (p === COPY) throw new Error('EACCES: permission denied'); });
        },
      });
      expect(ctx.updater.updateConfigPath).toBeUndefined();
      expect(logs(ctx)).toEqual([{ level: 'error', line: 'could not repair the updater\'s app-update.yml: EACCES: permission denied' }]);
      expect(ctx.updater.checkForUpdates).toHaveBeenCalledTimes(1);
    });
  });

  it('app:update:install stops engines and relaunches; failures are logged', async () => {
    const ctx = await boot({ isPackaged: true });
    ctx.emit('app:update:install');
    expect(ctx.updater.quitAndInstall).toHaveBeenCalledWith(true, true);
    // not mining → no resumeMining persisted
    expect(ctx.fs.writeFileSync).not.toHaveBeenCalled();

    ctx.updater.quitAndInstall.mockImplementationOnce(() => { throw new Error('locked'); });
    ctx.emit('app:update:install');
    expect(ctx.sent('miner:log').map((l) => l.line)).toContain('update install failed: locked');
  });
});

// ── macOS ────────────────────────────────────────────────────────────────────
// The Mac build serves the local LLM and never mines: AlphaPool has no Darwin
// engine. The gate has to be explicit, because every non-Windows path in
// shared/engine.js resolves to the LINUX artifact — an ungated Mac would
// download an ELF binary, chmod it, and spawn something the kernel refuses.

// v0.7.8 stopped paying Kryptex accounts. A rig that saved one kept starting
// with no line in the log to say why Pearl read 0.
describe('a saved Kryptex account', () => {
  const KRYPTEX = 'Kryptex accounts can\'t be paid any more. Enter your own Pearl address (prl1p…).';

  it('settings:get logs it, for Pearl only', async () => {
    const ctx = await boot();
    ctx.fs.existsSync.mockImplementation((p) => p === SETTINGS_PATH);
    ctx.fs.readFileSync.mockReturnValue('{"address":"miner@example.com"}');
    await ctx.invoke('settings:get');
    expect(ctx.sent('miner:log')).toContainEqual({ level: 'warn', line: KRYPTEX });
    const before = ctx.sent('miner:log').length;
    ctx.fs.readFileSync.mockReturnValue('{"address":"miner@example.com","coin":"quantus"}');
    await ctx.invoke('settings:get');
    ctx.fs.readFileSync.mockReturnValue('{"address":"' + VALID_ADDR + '"}');
    await ctx.invoke('settings:get');
    expect(ctx.sent('miner:log')).toHaveLength(before);
  });

  it('Auto runs only the LLM, and the log says Pearl is off and why', async () => {
    const ctx = await boot();
    ctx.emit('miner:start', { mode: 'auto', address: 'krxABCD12' });
    await flush();
    expect(ctx.PearlEngine.instances).toHaveLength(0);
    expect(ctx.sent('miner:log')).toContainEqual({ level: 'warn',
      line: KRYPTEX + ' Pearl mining is off until then; the local LLM runs alone.' });
    ctx.emit('miner:stop');
  });

  it('Mining mode runs nothing, and the log says why; LLM mode says nothing', async () => {
    const ctx = await boot();
    ctx.emit('miner:start', { mode: 'mining', address: 'krxABCD12' });
    await flush();
    expect(ctx.PearlEngine.instances).toHaveLength(0);
    expect(ctx.sent('miner:log')).toContainEqual({ level: 'warn', line: KRYPTEX + ' Pearl mining is off until then.' });

    const ctx2 = await boot();
    ctx2.emit('miner:start', { mode: 'llm', address: 'krxABCD12' });
    await flush();
    expect(ctx2.sent('miner:log').filter((l) => l.line.startsWith('Kryptex'))).toEqual([]);
    ctx2.emit('miner:stop');
  });
});

describe('macOS', () => {
  it('tells the renderer it cannot mine, so the UI stops offering the mining modes', async () => {
    const ctx = loadMain({ platform: 'darwin' });
    expect(await ctx.invoke('config:get')).toMatchObject({ platform: { minerSupported: false } });
  });

  it('auto: serves the LLM, never resolves or spawns a mining engine, and says why', async () => {
    const ctx = await boot({ platform: 'darwin' });
    ctx.emit('miner:start', { mode: 'auto', address: VALID_ADDR });
    await flush();

    // No engine resolution at all — not a failed download, not a spawn.
    expect(ctx.PearlEngine.instances).toHaveLength(0);
    expect(ctx.io.downloadFile).not.toHaveBeenCalled();
    // …but the model does come up, which is the whole point of the Mac build.
    expect(ctx.LlmManager.instances).toHaveLength(1);

    const logs = ctx.sent('miner:log');
    const note = logs.find((l) => /mining is not available on macOS/.test(l.line));
    expect(note).toMatchObject({ level: 'warn' });
    expect(note.line).toMatch(/local LLM runs as usual/);
  });

  it('mining-only: runs nothing, ends the session, and points at the LLM mode', async () => {
    const ctx = await boot({ platform: 'darwin' });
    ctx.emit('miner:start', { mode: 'mining', address: VALID_ADDR });
    await flush();

    expect(ctx.PearlEngine.instances).toHaveLength(0);
    expect(ctx.LlmManager.instances).toHaveLength(0);
    // The renderer's optimistic "running" state must be undone, or it shows STOP
    // for a session in which nothing is running.
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
    expect(ctx.sent('miner:log').map((l) => l.line).join('\n'))
      .toMatch(/Switch the compute mode to LLM/);
  });

  it('downloads the llama-server build matching the Mac architecture', async () => {
    for (const [arch, key] of [['arm64', 'darwin'], ['x64', 'darwin-x64']]) {
      const ctx = await boot({ platform: 'darwin', arch });
      ctx.emit('miner:start', { mode: 'llm' });
      await flush();
      expect(ctx.LlmEngineManager.instances[0].opts.serverUrl)
        .toBe(ctx.config.LLM.servers[ctx.config.LLM.model.server].serverUrl[key]);
    }
  });

  // Squirrel.Mac verifies the update bundle's signature against the running
  // app's, and this build carries only an ad-hoc one — so wiring the updater
  // would buy a periodic download that always ends in an error bar.
  it('never wires the auto-updater, even packaged', async () => {
    const ctx = await boot({ platform: 'darwin', isPackaged: true });
    expect(ctx.updater.checkForUpdates).not.toHaveBeenCalled();
    expect(ctx.updater.on).not.toHaveBeenCalled();
    expect(ctx.interval(ctx.config.NETWORK.updateCheckIntervalMs)).toBeUndefined();
  });

  it('"check for updates" opens the Releases page instead of running a check that cannot install', async () => {
    const ctx = await boot({ platform: 'darwin', isPackaged: true });
    ctx.emit('app:update:check');
    await flush();

    expect(ctx.sent('app:update')).toEqual([expect.objectContaining({ phase: 'manual' })]);
    expect(ctx.electron.shell.openExternal)
      .toHaveBeenCalledWith(ctx.config.NETWORK.releasesUrl);
    expect(ctx.updater.checkForUpdates).not.toHaveBeenCalled();
    expect(ctx.sent('miner:log').map((l) => l.line).join('\n'))
      .toContain('in-app updates are unavailable on macOS — opening ' + ctx.config.NETWORK.releasesUrl);
  });
});

// ── mining ───────────────────────────────────────────────────────────────────

describe('mining', () => {
  // The engine has no NVML reading of its own the way alpha-miner did, so main
  // hands it one. Asserting the option is present is not enough -- it has to
  // actually reach nvidia-smi, or the UI silently loses the temperature again.
  it('gives the engine a card-temperature reader wired to nvidia-smi', async () => {
    const ctx = await boot();
    ctx.probe.detectGpuTemps = jest.fn(() => Promise.resolve({ 0: 68 }));
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    const miner = ctx.PearlEngine.instances[0];
    expect(typeof miner.opts.readTemps).toBe('function');
    await expect(miner.opts.readTemps()).resolves.toEqual({ 0: 68 });
    expect(ctx.probe.detectGpuTemps).toHaveBeenCalled();
  });

  // The pool login names the miner, the same string the Monero miner sends.
  it('gives the engine the app\'s agent string for the pool login', async () => {
    const ctx = await boot();
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    expect(ctx.PearlEngine.instances[0].opts.agent).toBe('llmjob-earn/0.0.0-test');
  });

  // Every card mines, one core each, and the engine is told which cards.
  it('hands the engine every card nvidia-smi lists', async () => {
    const ctx = await boot();
    ctx.probe.detectMinerGpus.mockResolvedValue([
      { index: 0, name: 'NVIDIA RTX PRO 4500 Blackwell' },
      { index: 1, name: 'NVIDIA GeForce RTX 4070' },
    ]);
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({
      gpus: [
        { index: 0, name: 'NVIDIA RTX PRO 4500 Blackwell' },
        { index: 1, name: 'NVIDIA GeForce RTX 4070' },
      ],
    }));
  });

  // An AMD rig: nvidia-smi lists nothing, so the OS's count of AMD cards
  // (detectGpuInfo's `amd`) plans one core per card. Before, one core started
  // with no index and a rig of two R9700s mined on one.
  describe('on an AMD rig', () => {
    const R9700 = { name: 'AMD Radeon AI PRO R9700' };
    const amdInfo = (n) => ({ name: R9700.name, count: n, amd: Array(n).fill(R9700) });
    const lines = (ctx) => ctx.sent('miner:log').map((l) => l.line);
    let gpuIndexBefore;
    beforeEach(() => { gpuIndexBefore = process.env.PEARL_GPU_INDEX; delete process.env.PEARL_GPU_INDEX; });
    afterEach(() => {
      if (gpuIndexBefore === undefined) delete process.env.PEARL_GPU_INDEX;
      else process.env.PEARL_GPU_INDEX = gpuIndexBefore;
    });

    it('mines on every AMD card the OS lists, one core each, and says how to choose', async () => {
      const ctx = await boot({ platform: 'win32' });
      ctx.probe.detectGpuInfo.mockResolvedValue(amdInfo(2));
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({
        gpus: [{ index: 0, name: null }, { index: 1, name: null }],
      }));
      expect(require('../src/main/pearlCore').coreFactory).toHaveBeenCalledWith(expect.objectContaining({
        gpus: [{ index: 0, name: null }, { index: 1, name: null }],
      }));
      expect(lines(ctx)).toContain('mining on 2 AMD cards (GPU 0, 1), one core each; set PEARL_GPU_INDEX to choose cards');
    });

    it('leaves one card, or a count it cannot read, to the core', async () => {
      for (const info of [amdInfo(1), null]) {
        const ctx = await boot();
        ctx.probe.detectGpuInfo.mockResolvedValue(info);
        ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
        await flush();
        expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({ gpus: [] }));
        expect(lines(ctx).some((l) => l.includes('AMD cards'))).toBe(false);
      }
    });

    it('follows PEARL_GPU_INDEX when it is set', async () => {
      process.env.PEARL_GPU_INDEX = '1';
      const ctx = await boot();
      ctx.probe.detectGpuInfo.mockResolvedValue(amdInfo(2));
      ctx.probe.detectMinerGpus.mockResolvedValue([{ index: 1, name: null }]);
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({
        gpus: [{ index: 1, name: null }],
      }));
    });

    // A rig of Intel Arc cards is counted the same way, from the same answer
    // (its `intel`), and the core loader is told how many there are: that is
    // what makes it try the Intel core. An AMD rig's answer has no `intel`.
    it('an Intel Arc rig mines on every card the OS lists, and tells the loader it is one', async () => {
      const A750 = { name: 'Intel(R) Arc(TM) A750 Graphics', driverVersion: '32.0.101.6913' };
      const ctx = await boot({ platform: 'win32' });
      ctx.probe.detectGpuInfo.mockResolvedValue({ name: A750.name, count: 3, amd: [], intel: [A750, A750, A750] });
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      const three = [0, 1, 2].map((index) => ({ index, name: null }));
      expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({ gpus: three }));
      expect(require('../src/main/pearlCore').coreFactory).toHaveBeenCalledWith(expect.objectContaining({ gpus: three, intel: 3, cards: [] }));
      expect(lines(ctx)).toContain('mining on 3 Intel cards (GPU 0, 1, 2), one core each; set PEARL_GPU_INDEX to choose cards');
      expect(lines(ctx).some((l) => l.includes('AMD cards'))).toBe(false);

      const amd = await boot({ platform: 'win32' });
      amd.probe.detectGpuInfo.mockResolvedValue(amdInfo(2));
      amd.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(require('../src/main/pearlCore').coreFactory).toHaveBeenLastCalledWith(expect.objectContaining({ intel: 0 }));
      expect(lines(amd).some((l) => l.includes('Intel cards'))).toBe(false);
    });

    // An NVIDIA rig starts as it did: nothing more is asked of the OS.
    it('asks the OS nothing when nvidia-smi lists cards', async () => {
      const ctx = await boot({ platform: 'win32' });
      ctx.probe.detectMinerGpus.mockResolvedValue([{ index: 0, name: 'NVIDIA GeForce RTX 4090' }]);
      ctx.probe.detectCudaCards.mockResolvedValue([{ index: 0, major: 8, minor: 9, driverMajor: 610 }]);
      ctx.probe.detectGpuInfo.mockClear();
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(ctx.probe.detectGpuInfo).not.toHaveBeenCalled();
      expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({
        gpus: [{ index: 0, name: 'NVIDIA GeForce RTX 4090' }],
      }));
    });

    // The driver's version comes in the same Windows query, and a build reported
    // to move an idle card's VRAM to system RAM gets a warning. Mining starts anyway.
    it('logs the AMD driver once a start, warns about a bad build, and mines anyway', async () => {
      const ctx = await boot({ platform: 'win32' });
      const card = { name: R9700.name, driverVersion: '32.0.31007.5012' };
      ctx.probe.detectGpuInfo.mockResolvedValue({ name: R9700.name, count: 1, amd: [card] });
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      const logs = ctx.sent('miner:log');
      expect(logs.filter((l) => l.line.startsWith('AMD graphics driver'))).toEqual([
        { level: 'info', line: 'AMD graphics driver 32.0.31007.5012' },
        expect.objectContaining({ level: 'warn', line: expect.stringContaining('Adrenalin 26.9.2 or newer fixes it') }),
      ]);
      expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalled();
    });

    it('abandons a start that STOP overtakes while the OS is asked', async () => {
      const ctx = await boot();
      let release;
      ctx.probe.detectGpuInfo.mockReturnValue(new Promise((r) => { release = r; }));
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      ctx.emit('miner:stop');
      release(amdInfo(2));
      await flush();
      expect(ctx.PearlEngine.instances).toHaveLength(0);
    });
  });

  // PEARL_GPU_INDEX narrows the cards. What the app can't use (none, a typo)
  // and a listed card nvidia-smi doesn't show are logged, not dropped quietly.
  describe('PEARL_GPU_INDEX', () => {
    const ENV = 'PEARL_GPU_INDEX';
    let hadEnv, envBefore;
    beforeEach(() => {
      hadEnv = Object.prototype.hasOwnProperty.call(process.env, ENV);
      envBefore = process.env[ENV];
    });
    afterEach(() => {
      if (hadEnv) process.env[ENV] = envBefore;
      else delete process.env[ENV];
    });
    const warnings = (ctx) => ctx.sent('miner:log').filter((l) => l.level === 'warn').map((l) => l.line);

    it('passes the cards on, and logs one nvidia-smi does not list', async () => {
      process.env[ENV] = '0,5';
      const ctx = await boot();
      ctx.probe.detectMinerGpus.mockResolvedValue([{ index: 0, name: 'NVIDIA GeForce RTX 4090' }]);
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(ctx.probe.detectMinerGpus).toHaveBeenCalledWith(process.env, [0, 5]);
      expect(warnings(ctx)).toEqual(['skipping GPU 5 from PEARL_GPU_INDEX: nvidia-smi does not list it']);
    });

    it('ignores none with a warning, and every card mines', async () => {
      process.env[ENV] = 'none';
      const ctx = await boot();
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(ctx.probe.detectMinerGpus).toHaveBeenCalledWith(process.env, null);
      expect(warnings(ctx)).toEqual([
        'PEARL_GPU_INDEX=none ignored: the app cannot mine on no GPU (set Compute Mode to LLM for that); mining as if it were not set',
      ]);
    });

    it('says nothing when it is not set', async () => {
      delete process.env[ENV];
      const ctx = await boot();
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(ctx.probe.detectMinerGpus).toHaveBeenCalledWith(process.env, null);
      expect(warnings(ctx).filter((l) => l.includes(ENV))).toEqual([]);
    });

    // A card it leaves out does not mine, so it is not on the board, as in the
    // CLI. It used to get a row at half the mining card's hashrate.
    it('posts no board row for a card it leaves out', async () => {
      process.env[ENV] = '0';
      const ctx = await boot();
      ctx.probe.detectMinerGpus.mockResolvedValue([{ index: 0, name: 'RTX 4090' }]);
      ctx.probe.detectGpusVram.mockResolvedValue([
        { index: 0, name: 'RTX 4090', usedMb: 2000, totalMb: 24564 },
        { index: 1, name: 'RTX 3090', usedMb: 500, totalMb: 24576 },
      ]);
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining', worker: 'rig' });
      await flush();
      ctx.PearlEngine.instances[0].emit('event', { type: 'status', gpuIndex: 0, hashrate: 300, accepted: 10 });
      ctx.probe.postMinerReport.mockClear();
      ctx.interval(ctx.config.NETWORK.reportIntervalMs).fn();
      await flush();
      expect(ctx.probe.postMinerReport.mock.calls.map((c) => [c[0].worker, c[0].hashrate])).toEqual([['rig', 300]]);
    });
  });

  // The memory clock plan is shared/memClock's (memClock.test.js) and the lock
  // is PearlMiner's; the GUI's part is feeding the plan the cards, whether the
  // LLM co-runs and what LLMJOB_MINE_MEM_CLOCK in its environment says, and
  // handing the result to the engine. The renderer has no setting for it, so
  // the RTX 5090 default is how a GUI rig gets the lock -- which is the point:
  // before this, no GUI rig ever did -- and the environment variable is how it
  // gets off it, or onto it on another card. The default is a trial: the engine
  // is handed the 5090 as a card to try, and keeps the lock only if it is
  // faster (pearlMiner.test.js).
  describe('the memory clock', () => {
    const RTX5090 = { index: 0, major: 12, minor: 0, driverMajor: 610 };
    const RTX4090 = { index: 0, major: 8, minor: 9, driverMajor: 610 };
    const oneCard = (ctx, card, name) => {
      ctx.probe.detectMinerGpus.mockResolvedValue([{ index: 0, name }]);
      ctx.probe.detectCudaCards.mockResolvedValue([card]);
    };
    const lines = (ctx) => ctx.sent('miner:log').map((l) => l.line);
    // The variable is read from the real process.env on each start, so a test
    // that sets it puts it back.
    const ENV = 'LLMJOB_MINE_MEM_CLOCK';
    let hadEnv, envBefore;
    beforeEach(() => {
      hadEnv = Object.prototype.hasOwnProperty.call(process.env, ENV);
      envBefore = process.env[ENV];
      delete process.env[ENV];
    });
    afterEach(() => {
      if (hadEnv) process.env[ENV] = envBefore;
      else delete process.env[ENV];
    });

    it('is tried by default on an RTX 5090 mining alone, and the log says so', async () => {
      const ctx = await boot();
      oneCard(ctx, RTX5090, 'NVIDIA GeForce RTX 5090');
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({
        mineMemClockByIndex: { 0: 7001 }, mineMemClockDefault: true, mineMemClockTrial: [0],
      }));
      expect(ctx.sent('miner:log')).toContainEqual({
        level: 'info',
        line: 'trying a memory clock lock of 7001 MHz on GPU 0 by default (RTX 5090), kept only if the card mines '
          + 'faster; LLMJOB_MINE_MEM_CLOCK=7001 locks without a trial, LLMJOB_MINE_MEM_CLOCK=0 leaves the driver\'s clock',
      });
      // The plan rides on the start call only: what is saved is what the
      // renderer sent, and never the plan.
      const saved = ctx.fs.writeFileSync.mock.calls
        .filter((c) => c[0] === SETTINGS_PATH).map((c) => String(c[1]));
      expect(saved.length).toBeGreaterThan(0);
      for (const s of saved) expect(s).not.toContain('mineMemClock');
    });

    // The miner keeps each trial's answer for a week, so a card is not tried
    // again on every start (pearlMiner.test.js has what is kept and when it
    // is used). The app's part is the file: in userData, as the launch
    // shapes' is, and handed to the engine on every start.
    it('gives the engine a file in userData to remember trial answers in', async () => {
      const ctx = await boot();
      oneCard(ctx, RTX5090, 'NVIDIA GeForce RTX 5090');
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      const store = ctx.PearlEngine.instances[0].opts.memClockStore;
      const KEY = 'gpu0 NVIDIA GeForce RTX 5090';
      const answer = { keep: false, mhz: 7001, at: 1, onTh: 158.2, offTh: 158 };
      ctx.fs.writeFileSync.mockClear();
      store.set(KEY, answer);
      // Written whole, through a temp file beside it (settingsStore), so every
      // write is the file or its temp, in userData.
      const FILE = path.join('/tmp/userData', 'mem-clock-trials.json');
      const written = ctx.fs.writeFileSync.mock.calls.filter((c) => String(c[0]).includes('mem-clock-trials.json'));
      expect(written.length).toBeGreaterThan(0);
      for (const [file, text] of written) {
        expect(String(file).startsWith(FILE)).toBe(true);
        expect(JSON.parse(String(text))).toEqual({ [KEY]: answer });
      }
      expect(store.get(KEY)).toEqual(answer);
    });

    // 'auto' co-runs the LLM in the GUI, always.
    // A served model is memory-bandwidth-bound, so the card keeps its clock.
    it('is left to the driver when the LLM co-runs, and says why', async () => {
      const ctx = await boot();
      oneCard(ctx, RTX5090, 'NVIDIA GeForce RTX 5090');
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
      await flush();
      expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({
        mineMemClockByIndex: {}, mineMemClockDefault: false,
      }));
      // Not tried either: a trial would cut the memory clock under the model.
      expect(ctx.PearlEngine.instances[0].start.mock.calls[0][0].mineMemClockTrial).toBeUndefined();
      expect(lines(ctx)).toContain(
        'memory clock left to the driver on GPU 0: the LLM co-runs with the miner and needs full memory bandwidth');
      expect(lines(ctx).join('\n')).not.toContain('trying a memory clock lock');
    });

    // With the rotation fold off (LLMJOB_ROTATION_FOLD=0): on the fold, the
    // default, an RTX 40 card tries 810 MHz (next test).
    it('is not planned on any other card, with nothing in the log', async () => {
      const had = Object.prototype.hasOwnProperty.call(process.env, 'LLMJOB_ROTATION_FOLD');
      const was = process.env.LLMJOB_ROTATION_FOLD;
      process.env.LLMJOB_ROTATION_FOLD = '0';
      try {
        const ctx = await boot();
        oneCard(ctx, RTX4090, 'NVIDIA GeForce RTX 4090');
        ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
        await flush();
        expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({
          mineMemClockByIndex: {}, mineMemClockDefault: false,
        }));
        expect(lines(ctx).join('\n')).not.toMatch(/memory clock/);
      } finally {
        if (had) process.env.LLMJOB_ROTATION_FOLD = was;
        else delete process.env.LLMJOB_ROTATION_FOLD;
      }
    });

    it('an RTX 4090 on the default rotation fold tries 810 MHz', async () => {
      const keep = ['LLMJOB_ROTATION_FOLD', 'PEARL_FOLD_ROT'].map((k) => [k, Object.prototype.hasOwnProperty.call(process.env, k), process.env[k]]);
      for (const [k] of keep) delete process.env[k];
      try {
        const ctx = await boot();
        oneCard(ctx, RTX4090, 'NVIDIA GeForce RTX 4090');
        ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
        await flush();
        expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({
          mineMemClockByIndex: { 0: 810 }, mineMemClockDefault: true, mineMemClockTrial: [0],
        }));
      } finally {
        for (const [k, had, v] of keep) {
          if (had) process.env[k] = v;
          else delete process.env[k];
        }
      }
    });

    // The default is measured on a 5090 only. A rig that wants no part of it
    // turns it off the way the CLI does with --mine-mem-clock 0: nothing is
    // locked and nothing is tried.
    it('is turned off by LLMJOB_MINE_MEM_CLOCK=0, and the log says so', async () => {
      process.env[ENV] = '0';
      const ctx = await boot();
      oneCard(ctx, RTX5090, 'NVIDIA GeForce RTX 5090');
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({
        mineMemClockByIndex: {}, mineMemClockDefault: false,
      }));
      expect(ctx.PearlEngine.instances[0].start.mock.calls[0][0].mineMemClockTrial).toBeUndefined();
      expect(ctx.sent('miner:log')).toContainEqual(
        { level: 'info', line: 'LLMJOB_MINE_MEM_CLOCK=0: memory clocks left to the driver' });
    });

    // Any other value is a request, on every mining card, Blackwell or not.
    it('locks any card at the clock LLMJOB_MINE_MEM_CLOCK asks for', async () => {
      process.env[ENV] = '7001';
      const ctx = await boot();
      oneCard(ctx, RTX4090, 'NVIDIA GeForce RTX 4090');
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({
        mineMemClockByIndex: { 0: 7001 }, mineMemClockDefault: false,
      }));
      expect(ctx.sent('miner:log')).toContainEqual(
        { level: 'info', line: 'LLMJOB_MINE_MEM_CLOCK=7001 MHz on GPU 0' });
    });

    // An RTX 5090 included: asking for the default's own clock locks it at
    // once, with no trial. This is the GUI's way past the trial.
    it('LLMJOB_MINE_MEM_CLOCK=7001 locks an RTX 5090 with no trial', async () => {
      process.env[ENV] = '7001';
      const ctx = await boot();
      oneCard(ctx, RTX5090, 'NVIDIA GeForce RTX 5090');
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      const started = ctx.PearlEngine.instances[0].start.mock.calls[0][0];
      expect([started.mineMemClockByIndex, started.mineMemClockDefault, started.mineMemClockTrial])
        .toEqual([{ 0: 7001 }, false, undefined]);
      expect(ctx.sent('miner:log')).toContainEqual(
        { level: 'info', line: 'LLMJOB_MINE_MEM_CLOCK=7001 MHz on GPU 0' });
      expect(lines(ctx).join('\n')).not.toContain('trying a memory clock lock');
    });

    // auto is the same trial, asked for.
    it('LLMJOB_MINE_MEM_CLOCK=auto puts an RTX 5090 on trial, like any card with a lock to try', async () => {
      process.env[ENV] = 'auto';
      const ctx = await boot();
      oneCard(ctx, RTX5090, 'NVIDIA GeForce RTX 5090');
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({
        mineMemClockByIndex: { 0: 7001 }, mineMemClockDefault: false, mineMemClockTrial: [0],
      }));
      expect(ctx.sent('miner:log')).toContainEqual({
        level: 'info',
        line: 'LLMJOB_MINE_MEM_CLOCK=auto: trying a memory clock lock on GPU 0, kept only if the card mines faster',
      });
    });

    // Two AMD cards mine from the OS's count, but the lock is nvidia-smi's. The
    // request is set aside for that reason, mining alone or beside the LLM, and
    // no AMD card is sent to nvidia-smi (6 Nov: an AMD rig was blamed on the LLM).
    it('locks no AMD card, and says the lock is NVIDIA-only, on a rig of two', async () => {
      const gpuIndexBefore = process.env.PEARL_GPU_INDEX;
      delete process.env.PEARL_GPU_INDEX;
      process.env[ENV] = '7001';
      try {
        for (const mode of ['mining', 'auto']) {
          const ctx = await boot({ platform: 'win32' });
          const R9700 = { name: 'AMD Radeon AI PRO R9700' };
          ctx.probe.detectGpuInfo.mockResolvedValue({ name: R9700.name, count: 2, amd: [R9700, R9700] });
          ctx.emit('miner:start', { address: VALID_ADDR, mode });
          await flush();
          expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({
            gpus: [{ index: 0, name: null }, { index: 1, name: null }],
            mineMemClockByIndex: {}, mineMemClockDefault: false,
          }));
          expect(ctx.sent('miner:log')).toContainEqual({
            level: 'info',
            line: 'LLMJOB_MINE_MEM_CLOCK=7001: nvidia-smi lists no NVIDIA card, and the lock is NVIDIA-only',
          });
          expect(lines(ctx).join('\n')).not.toMatch(/MHz on GPU|needs full memory bandwidth/);
        }
      } finally {
        if (gpuIndexBefore === undefined) delete process.env.PEARL_GPU_INDEX;
        else process.env.PEARL_GPU_INDEX = gpuIndexBefore;
      }
    });

    // A request the LLM co-run refuses is a warning, as on the CLI (stderr).
    it('warns when the LLM co-run drops the requested clock', async () => {
      process.env[ENV] = '7001';
      const ctx = await boot();
      oneCard(ctx, RTX5090, 'NVIDIA GeForce RTX 5090');
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
      await flush();
      expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({
        mineMemClockByIndex: {},
      }));
      expect(ctx.sent('miner:log')).toContainEqual({
        level: 'warn',
        line: 'LLMJOB_MINE_MEM_CLOCK ignored: the LLM co-runs with the miner and needs full memory bandwidth',
      });
    });

    // A typo must not silently switch the default off: it is ignored, with a
    // warning, and the RTX 5090 default is applied as if it were unset.
    it('ignores a bad LLMJOB_MINE_MEM_CLOCK with a warning and keeps the default', async () => {
      process.env[ENV] = 'off';
      const ctx = await boot();
      oneCard(ctx, RTX5090, 'NVIDIA GeForce RTX 5090');
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({
        mineMemClockByIndex: { 0: 7001 }, mineMemClockDefault: true, mineMemClockTrial: [0],
      }));
      expect(ctx.sent('miner:log')).toContainEqual({
        level: 'warn',
        line: 'LLMJOB_MINE_MEM_CLOCK=off ignored (must be 0, auto, or a whole number of MHz, 100-30000); the RTX 5090 default stands',
      });
    });

    // START LLM while mining-only runs (renderer: mining -> auto, then start).
    // The miner is kept, so the lock it took on the mining-only start would
    // outlive the plan that allowed it. It is released before the LLM starts:
    // a served model must never sit on a locked card.
    it('is released when START LLM joins a running miner, before the model starts', async () => {
      const ctx = await boot();
      wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
      ctx.probe.detectVram.mockResolvedValue({ totalMb: 24000, usedMb: 1000 });
      oneCard(ctx, RTX5090, 'NVIDIA GeForce RTX 5090');
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      const miner = ctx.PearlEngine.instances[0];
      expect(miner.start).toHaveBeenCalledWith(expect.objectContaining({ mineMemClockByIndex: { 0: 7001 } }));
      let llmsAtRelease = null;
      miner.releaseMemClocks.mockImplementation(() => { llmsAtRelease = ctx.LlmManager.instances.length; });

      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
      await flush();
      expect(miner.releaseMemClocks).toHaveBeenCalledTimes(1);
      // The same miner, not a second one; and the LLM half still waits on proof
      // of hashrate, so the release came first by construction too.
      expect(ctx.PearlEngine.instances).toHaveLength(1);
      miner.emit('event', { type: 'status', hashrate: '2.5' });
      await flush(30);
      expect(ctx.LlmManager.instances).toHaveLength(1);
      expect(llmsAtRelease).toBe(0);
    });

    // LLM-only picked while mining (the mode buttons stay live): the plan no
    // longer mines, so the miner stops, which also releases its lock, before
    // the model starts on the cards. The session itself goes on.
    it('goes with the miner when LLM-only is picked mid-run, before the model starts', async () => {
      const ctx = await boot();
      wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
      ctx.probe.detectVram.mockResolvedValue({ totalMb: 24000, usedMb: 1000 });
      oneCard(ctx, RTX5090, 'NVIDIA GeForce RTX 5090');
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      const miner = ctx.PearlEngine.instances[0];
      expect(miner.isRunning()).toBe(true);
      let llmsAtStop = null;
      miner.stop.mockImplementation(() => { llmsAtStop = ctx.LlmManager.instances.length; miner._running = false; });

      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'llm' });
      await flush(30);
      expect(miner.stop).toHaveBeenCalledTimes(1);
      expect(llmsAtStop).toBe(0);
      expect(ctx.LlmManager.instances).toHaveLength(1);
      expect(ctx.PearlEngine.instances).toHaveLength(1);
      expect(ctx.sent('miner:stopped')).toHaveLength(0);
      // The mining figures read zero, not the last ones the miner reported.
      expect(ctx.sent('miner:stats').slice(-1)[0]).toMatchObject({ acceptedLabel: '0', uptime: '00m 00s' });

      // Stopping the session later stops what is left, and nothing twice.
      ctx.emit('miner:stop');
      expect(miner.stop).toHaveBeenCalledTimes(1);
      expect(ctx.sent('miner:stopped')).toHaveLength(1);
    });

    // A repeated mining-only start changes nothing, so it touches nothing.
    it('is kept when a start that keeps mining alone repeats', async () => {
      const ctx = await boot();
      oneCard(ctx, RTX5090, 'NVIDIA GeForce RTX 5090');
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(ctx.PearlEngine.instances).toHaveLength(1);
      expect(ctx.PearlEngine.instances[0].releaseMemClocks).not.toHaveBeenCalled();
    });
  });

  // The rotation fold (shared/rotationFold): the GUI's part is its one switch,
  // LLMJOB_ROTATION_FOLD in the app's environment, handed to the CUDA core as
  // PEARL_FOLD_ROT. Which cards run it, and the check of it, are the core's and
  // the miner's (pearlMinerFoldCheck.test.js).
  describe('the rotation fold', () => {
    const ENV = 'LLMJOB_ROTATION_FOLD';
    const CORE = 'PEARL_FOLD_ROT';
    const logged = (ctx) => ctx.sent('miner:log').filter((l) => /rotation fold|ROTATION_FOLD/.test(l.line));
    let before;
    beforeEach(() => {
      before = [ENV, CORE].map((k) => [k, Object.prototype.hasOwnProperty.call(process.env, k), process.env[k]]);
      delete process.env[ENV];
      delete process.env[CORE];
    });
    afterEach(() => {
      for (const [k, had, v] of before) {
        if (had) process.env[k] = v;
        else delete process.env[k];
      }
    });

    it('is on by default: the core\'s variable is 1, and nothing is logged', async () => {
      const ctx = await boot();
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalled();
      expect(process.env[CORE]).toBe('1');
      expect(logged(ctx)).toEqual([]);
    });

    it('LLMJOB_ROTATION_FOLD=0 turns it off: the core\'s variable is 0', async () => {
      process.env[ENV] = '0';
      const ctx = await boot();
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalled();
      expect(process.env[CORE]).toBe('0');
      expect(logged(ctx)).toEqual([]);
    });

    it('LLMJOB_ROTATION_FOLD=1 sets the core\'s variable for the miner it starts', async () => {
      process.env[ENV] = '1';
      const ctx = await boot();
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalled();
      expect(process.env[CORE]).toBe('1');
      expect(logged(ctx)).toEqual([]);
    });

    it('ignores a bad LLMJOB_ROTATION_FOLD with a warning, and keeps the default (on)', async () => {
      process.env[ENV] = 'true';
      const ctx = await boot();
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(process.env[CORE]).toBe('1');
      expect(logged(ctx)).toEqual([{
        level: 'warn',
        line: 'LLMJOB_ROTATION_FOLD=true ignored (must be 1 or 0); the rotation fold stays on',
      }]);
    });
  });

  // The core clock offset trial: the plan is shared/coreOffset's
  // (coreOffset.test.js) and the trial is PearlMiner's. The GUI's part is the
  // same as for the memory clock, and its one switch is LLMJOB_MINE_CORE_OFFSET
  // in the app's environment. Off unless that says auto.
  describe('the core clock offset', () => {
    const RTX4090 = { index: 0, major: 8, minor: 9, driverMajor: 610 };
    const oneCard = (ctx) => {
      ctx.probe.detectMinerGpus.mockResolvedValue([{ index: 0, name: 'NVIDIA GeForce RTX 4090' }]);
      ctx.probe.detectCudaCards.mockResolvedValue([RTX4090]);
    };
    const logged = (ctx) => ctx.sent('miner:log').filter((l) => /core clock offset|CORE_OFFSET/.test(l.line));
    const ENV = 'LLMJOB_MINE_CORE_OFFSET';
    let hadEnv, envBefore;
    beforeEach(() => {
      hadEnv = Object.prototype.hasOwnProperty.call(process.env, ENV);
      envBefore = process.env[ENV];
      delete process.env[ENV];
    });
    afterEach(() => {
      if (hadEnv) process.env[ENV] = envBefore;
      else delete process.env[ENV];
    });

    it('is not tried unless asked for, with nothing in the log', async () => {
      const ctx = await boot();
      oneCard(ctx);
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({ mineCoreOffsetTrial: [] }));
      expect(logged(ctx)).toEqual([]);
    });

    it('is tried with LLMJOB_MINE_CORE_OFFSET=auto, and the log says how little was measured', async () => {
      process.env[ENV] = 'auto';
      const ctx = await boot();
      oneCard(ctx);
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({ mineCoreOffsetTrial: [0] }));
      expect(logged(ctx)).toEqual([{
        level: 'info',
        line: 'LLMJOB_MINE_CORE_OFFSET=auto: trying core clock offsets on GPU 0, each step kept only if the card '
          + 'still computes right and mines faster (measured on one RTX 4090 only; it runs a card above the clock '
          + 'its maker set)',
      }]);
      // Like the memory clock's, the plan rides on the start call and is never saved.
      for (const c of ctx.fs.writeFileSync.mock.calls.filter((w) => w[0] === SETTINGS_PATH)) {
        expect(String(c[1])).not.toContain('mineCoreOffset');
      }
    });

    // 'auto' mode co-runs the LLM in the GUI, always.
    it('is dropped with a warning when the LLM co-runs', async () => {
      process.env[ENV] = 'auto';
      const ctx = await boot();
      oneCard(ctx);
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
      await flush();
      expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({ mineCoreOffsetTrial: [] }));
      expect(logged(ctx)).toEqual([{
        level: 'warn',
        line: 'LLMJOB_MINE_CORE_OFFSET ignored: the LLM co-runs with the miner, and a model is never served '
          + 'from a card running above its own clock',
      }]);
    });

    it('ignores a bad LLMJOB_MINE_CORE_OFFSET with a warning, and tries nothing', async () => {
      process.env[ENV] = '150';
      const ctx = await boot();
      oneCard(ctx);
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({ mineCoreOffsetTrial: [] }));
      expect(logged(ctx)).toEqual([{
        level: 'warn',
        line: 'LLMJOB_MINE_CORE_OFFSET=150 ignored (must be auto or 0); no core clock offset is tried',
      }]);
    });

    // START LLM while mining-only runs: the miner is kept, and the one call
    // that releases its memory clocks also ends its offset trial and puts its
    // cards back at 0 (PearlMiner.releaseMemClocks), before the model starts.
    it('is ended when START LLM joins a running miner, by the call that releases the memory clocks', async () => {
      process.env[ENV] = 'auto';
      const ctx = await boot();
      wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
      ctx.probe.detectVram.mockResolvedValue({ totalMb: 24000, usedMb: 1000 });
      oneCard(ctx);
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      const miner = ctx.PearlEngine.instances[0];
      expect(miner.start).toHaveBeenCalledWith(expect.objectContaining({ mineCoreOffsetTrial: [0] }));
      let llmsAtRelease = null;
      miner.releaseMemClocks.mockImplementation(() => { llmsAtRelease = ctx.LlmManager.instances.length; });
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
      await flush();
      expect(miner.releaseMemClocks).toHaveBeenCalledTimes(1);
      expect(llmsAtRelease).toBe(0);
      expect(ctx.PearlEngine.instances).toHaveLength(1);
    });
  });

  // Which build of the core loads is the factory's call (pearlCore.test.js); the
  // GUI hands it the mining cards and nvidia-smi's compute capabilities, and
  // puts what it says in the miner log.
  it('hands the core factory the mining cards and their compute capability', async () => {
    const ctx = await boot();
    const pearlCore = require('../src/main/pearlCore');
    const cards = [{ index: 0, major: 12, minor: 0, driverMajor: 610 }];
    ctx.probe.detectMinerGpus.mockResolvedValue([{ index: 0, name: 'NVIDIA GeForce RTX 5090' }]);
    ctx.probe.detectCudaCards.mockResolvedValue(cards);
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    const opts = pearlCore.coreFactory.mock.calls[pearlCore.coreFactory.mock.calls.length - 1][0];
    expect(opts).toMatchObject({ gpus: [{ index: 0, name: 'NVIDIA GeForce RTX 5090' }], cards });
    opts.log('warn', 'Pearl core: CUDA 12.8 build · the CUDA 13 build could not start (x)');
    expect(ctx.sent('miner:log')).toContainEqual(
      { level: 'warn', line: 'Pearl core: CUDA 12.8 build · the CUDA 13 build could not start (x)' });
  });

  // CUDA_VISIBLE_DEVICES=0 hid a rig's second card from the mining core while
  // nvidia-smi still listed it. main.js removes it at load and says so on start.
  it('clears CUDA_VISIBLE_DEVICES at load and logs it when mining starts', async () => {
    const had = Object.prototype.hasOwnProperty.call(process.env, 'CUDA_VISIBLE_DEVICES');
    const before = process.env.CUDA_VISIBLE_DEVICES;
    process.env.CUDA_VISIBLE_DEVICES = '0';
    try {
      const ctx = await boot();
      expect(process.env.CUDA_VISIBLE_DEVICES).toBeUndefined();
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(ctx.sent('miner:log').map((l) => l.line)).toContain(
        'ignoring CUDA_VISIBLE_DEVICES=0 so every GPU can mine (set PEARL_GPU_INDEX to mine on one card)');
    } finally {
      if (had) process.env.CUDA_VISIBLE_DEVICES = before;
      else delete process.env.CUDA_VISIBLE_DEVICES;
    }
  });

  it('says nothing about CUDA_VISIBLE_DEVICES when it was not set', async () => {
    const ctx = await boot();
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    expect(ctx.sent('miner:log').map((l) => l.line).join('\n')).not.toContain('CUDA_VISIBLE_DEVICES');
  });

  // Reading the card list is an await, so STOP can land inside a start again.
  // Starting a miner the user has already stopped leaves an engine nobody is
  // holding: the UI shows stopped and the cards keep mining.
  it('abandons a start that STOP overtakes while the cards are being read', async () => {
    const ctx = await boot();
    let release;
    ctx.probe.detectMinerGpus.mockReturnValue(new Promise((r) => { release = r; }));
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    ctx.emit('miner:stop');
    release([{ index: 0, name: 'RTX 4090' }]);
    await flush();
    expect(ctx.PearlEngine.instances).toHaveLength(0);
  });

  // The Kryptex server picked, and its 3% fee off the estimate: the same
  // hashrate on HeroMiners, which takes none, estimates 1/0.97 as much.
  it('mines Pearl on Kryptex when Settings picks it, and takes its fee off the estimate', async () => {
    const estimate = async (pool, region) => {
      const ctx = await boot();
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining', region, pool });
      await flush();
      const miner = ctx.PearlEngine.instances[0];
      miner.emit('event', { type: 'status', gpuIndex: 0, hashrate: 300, gpu: 'RTX 4090' });
      ctx.interval(1000).fn();
      await flush();
      const usd = Number(ctx.sent('miner:stats').slice(-1)[0].estDay.replace(/[$,]/g, ''));
      return { endpoint: miner.start.mock.calls[0][0].endpoint, usd };
    };
    const kx = await estimate('kryptex', 'eu');
    const hm = await estimate('herominers', 'us2');
    expect([kx.endpoint, hm.endpoint]).toEqual(['prl-eu.kryptex.network:7048', 'us2.pearl.herominers.com:1200']);
    expect(hm.usd).toBeGreaterThan(1);
    expect(kx.usd / hm.usd).toBeCloseTo(0.97, 2);
  });

  // The device label names every card that is mining. One name for two working
  // cards is the same lie issue #226 was about, one level up.
  it('labels the rig with every card that is mining', async () => {
    const ctx = await boot();
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    const miner = ctx.PearlEngine.instances[0];
    miner.emit('event', { type: 'status', gpuIndex: 0, hashrate: 100, gpu: 'RTX PRO 4500' });
    miner.emit('event', { type: 'status', gpuIndex: 1, hashrate: 40, gpu: 'RTX 4070' });
    ctx.interval(1000).fn();   // the stats ticker, which is what sends them
    await flush();
    const stats = ctx.sent('miner:stats');
    expect(stats[stats.length - 1].gpu).toBe('RTX PRO 4500 + RTX 4070');
  });

  it('does not start the LLM when STOP arrives during the miner hashrate wait', async () => {
    const ctx = await boot();

    // mode 'both' → start the miner, then wait for a non-zero hashrate before the LLM.
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'both' });
    await flush();
    const miner = ctx.PearlEngine.instances[0];
    expect(miner.start).toHaveBeenCalled(); // miner running, runPlan now awaiting waitForMinerUp

    ctx.emit('miner:stop'); // stop during the wait → miner torn down, epoch bumped
    await flush();

    // The LLM fleet must not come up for a stopped session.
    expect(ctx.LlmManager.instances).toHaveLength(0);
  });

  // A rig whose resolver is broken looks exactly like a pool that is down: the
  // engine reprints one opaque line every 5s. Say the useful thing — which host,
  // and that it is name resolution — ONCE, so the hint does not become the same
  // spam it exists to explain.
  it('explains a DNS failure once, naming the endpoint, and not for other failures', async () => {
    const ctx = await boot();
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining', region: 'us1' });
    await flush();
    const miner = ctx.PearlEngine.instances[0];

    const dnsLine = '[stratum] connect failed: DNS lookup failed: No such host is known.';
    for (let i = 0; i < 3; i++) {
      miner.emit('event', { type: 'connect-failed', reason: dnsLine, dns: true });
    }
    await flush();

    const hints = ctx.sent('miner:log').map((l) => l.line)
      .filter((l) => l.includes('could not resolve'));
    expect(hints).toHaveLength(1);
    expect(hints[0]).toContain('could not resolve us.pearl.herominers.com:1200');

    // A refused connection is the pool's problem — do not blame the resolver.
    miner.emit('event', { type: 'connect-failed', reason: 'connection refused', dns: false });
    await flush();
    expect(ctx.sent('miner:log').map((l) => l.line)
      .filter((l) => l.includes('could not resolve'))).toHaveLength(1);
  });

  it('an invalid address in mining mode runs nothing and tells the renderer', async () => {
    const ctx = await boot();
    ctx.emit('miner:start', { address: 'garbage', mode: 'mining' });
    await flush();
    expect(ctx.PearlEngine.instances).toHaveLength(0);
    expect(ctx.fs.writeFileSync).toHaveBeenCalled(); // still persisted
    expect(ctx.sent('miner:stopped').length).toBe(1);
  });

  // The Windows log that motivated this: 27 `miner:start` events in 11 minutes
  // (the Chat tab's START LLM fires one on every click while the LLM isn't
  // ready), each launching its own download+extract, all racing on the same
  // scratch files. Repeated identical starts must collapse into one run.
  it('coalesces a burst of identical miner:start events into a single run', async () => {
    const ctx = await boot();
    wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
    ctx.probe.detectVram.mockResolvedValue({ totalMb: 24000, usedMb: 1000 });

    for (let i = 0; i < 5; i++) ctx.emit('miner:start', { mode: 'llm' });
    await flush();

    const prepping = ctx.sent('miner:log').filter((l) => l.line.startsWith('preparing local LLM'));
    expect(prepping).toHaveLength(1);
    expect(ctx.LlmManager.instances).toHaveLength(1);
  });

  // A first run downloads ~100 MB of llama-server and a ~5 GB model. Before this,
  // the GUI logged "preparing local LLM…" and then said nothing for however long
  // that took, which reads as a hang — a user on a 2-GPU rig hit START seventeen
  // times in ninety seconds while the download was progressing fine. Progress has
  // to reach both the log and the hero line.
  it('reports model download progress to the log and the LLM hero', async () => {
    const ctx = await boot({
      before: (c) => {
        c.LlmEngineManager.behavior.ensureModel = (onProgress) => {
          onProgress(0);
          onProgress(42);
          return Promise.resolve('/tmp/llm/model.gguf');
        };
      },
    });
    wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
    ctx.probe.detectVram.mockResolvedValue({ totalMb: 24000, usedMb: 1000 });

    ctx.emit('miner:start', { mode: 'llm' });
    await flush();

    const lines = ctx.sent('miner:log').map((l) => l.line);
    expect(lines).toContain('downloading model ' + ctx.config.LLM.model.name + '… 0%');
    expect(lines).toContain('downloading model ' + ctx.config.LLM.model.name + '… 42%');
    const notes = ctx.sent('llm:status').map((s) => s.note).filter(Boolean);
    expect(notes).toContain('downloading model ' + ctx.config.LLM.model.name + '… 42%');
    // The model is loading off disk by now — the hero must not fall back to
    // looking idle between the download finishing and 'ready' firing.
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: false, note: 'Starting…' });
  });

  // downloadFile fires onProgress per chunk. Emitting every one would flood the
  // IPC and bury the log, so sub-5% moves inside 2s are dropped — but 100% is
  // never dropped, or the last thing shown is a stale "…95%". A repeated 100 is
  // still only reported once: on a slow link the 2s timer expires while the
  // percent hasn't moved, and re-logging the same number looks like a stutter.
  it('throttles progress chatter but always emits 100% exactly once', async () => {
    const ctx = await boot({
      before: (c) => {
        c.LlmEngineManager.behavior.ensureServer = (onProgress) => {
          [0, 1, 2, 3, 4, 99, 100, 100].forEach(onProgress);
          return Promise.resolve('/tmp/llm/llama-server');
        };
      },
    });
    wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
    ctx.probe.detectVram.mockResolvedValue({ totalMb: 24000, usedMb: 1000 });

    ctx.emit('miner:start', { mode: 'llm' });
    await flush();

    const pcts = ctx.sent('miner:log')
      .map((l) => l.line)
      .filter((l) => l.startsWith('downloading llama-server…'))
      .map((l) => l.replace(/\D+/g, ''));
    expect(pcts).toEqual(['0', '99', '100']); // 1–4 collapsed into the 0% report
  });

  // A garbage percent (a server with no content-length makes progressPercent
  // return null) must not paint "null%" over the hero.
  it('ignores a non-numeric progress value', async () => {
    const ctx = await boot({
      before: (c) => {
        c.LlmEngineManager.behavior.ensureModel = (onProgress) => {
          onProgress(null);
          onProgress(undefined);
          onProgress(-1);
          return Promise.resolve('/tmp/llm/model.gguf');
        };
      },
    });
    wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
    ctx.probe.detectVram.mockResolvedValue({ totalMb: 24000, usedMb: 1000 });

    ctx.emit('miner:start', { mode: 'llm' });
    await flush();

    expect(ctx.sent('miner:log').filter((l) => l.line.startsWith('downloading model'))).toHaveLength(0);
  });

  // …but a start that actually changes the plan must not be swallowed by the
  // one in flight. This is the START LLM button while mining-only is running.
  it('replays a mid-run start whose settings differ, so mining → both still serves', async () => {
    const ctx = await boot();
    wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
    ctx.probe.detectVram.mockResolvedValue({ totalMb: 24000, usedMb: 1000 });

    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'both' });
    await flush();

    // The replay ran with mode 'both': the already-running miner is kept and the
    // LLM half now waits on proof of hashrate, which mining-only never would.
    expect(ctx.PearlEngine.instances).toHaveLength(1);
    ctx.PearlEngine.instances[0].emit('event', { type: 'status', hashrate: '2.5' });
    await flush(30);
    expect(ctx.LlmManager.instances).toHaveLength(1);
  });

  it('miner:start with no payload defaults to auto → no address so no miner, but the LLM serves', async () => {
    const ctx = await boot();
    ctx.emit('miner:start');
    await flush();
    // DEFAULT_MODE is 'auto': mining needs a valid payout address and there is
    // none, but serving inference doesn't — so the LLM comes up on its own and
    // the session is NOT stopped.
    expect(ctx.PearlEngine.instances).toHaveLength(0);
    expect(ctx.LlmManager.instances).toHaveLength(1);
    expect(ctx.sent('miner:stopped')).toHaveLength(0);
  });
});

// ── zip extraction helpers (passed into the llama-server engine manager) ────

describe('zip extraction helpers', () => {

  async function llamaWinExtract() {
    // win32 + no resources → the llama server manager gets extractLlamaZipWin
    const ctx = await boot({ platform: 'win32' });
    wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
    ctx.probe.detectVram.mockResolvedValue({ totalMb: 24000, usedMb: 1000 });
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    return { ctx, extract: ctx.LlmEngineManager.instances[0].opts.extract };
  }

  it('extractLlamaZipWin flattens the zip and verifies llama-server exists', async () => {
    const { ctx, extract } = await llamaWinExtract();
    ctx.cp.execFile.mockImplementation((...args) => args[args.length - 1](null));
    ctx.fs.existsSync.mockImplementation((p) => p === '/tmp/llm/llama-server.exe');
    await expect(extract('/tmp/llm/l.zip', '/tmp/llm/llama-server.exe')).resolves.toBe('/tmp/llm/llama-server.exe');
    ctx.fs.existsSync.mockReturnValue(false);
    await expect(extract('/tmp/llm/l.zip', '/tmp/llm/llama-server.exe'))
      .rejects.toThrow('llama-server was not found in the downloaded archive');
    ctx.cp.execFile.mockImplementation((...args) => args[args.length - 1](new Error('ps broke')));
    await expect(extract('/tmp/llm/l.zip', '/tmp/llm/llama-server.exe')).rejects.toThrow('ps broke');
  });

  // Regression: the download lands at llmEngineManager's format-neutral
  // ARCHIVE_TMP ('llama-download.archive'). Expand-Archive validates by
  // extension and takes only '.zip', so it refused every Windows install with
  // "'.archive' is not a supported archive file format" and the local LLM could
  // never start. Unzip by content, not by name.
  it('extractLlamaZipWin unzips a file whose name is not .zip', async () => {
    const { ctx, extract } = await llamaWinExtract();
    ctx.cp.execFile.mockImplementation((...args) => args[args.length - 1](null));
    ctx.fs.existsSync.mockImplementation((p) => p === '/tmp/llm/llama-server.exe');
    const archive = '/tmp/llm/llama-download.archive';
    await expect(extract(archive, '/tmp/llm/llama-server.exe')).resolves.toBe('/tmp/llm/llama-server.exe');

    const ps = ctx.cp.execFile.mock.calls.pop()[1].pop();
    expect(ps).not.toContain('Expand-Archive');
    expect(ps).toContain("[System.IO.Compression.ZipFile]::ExtractToDirectory('" + archive + "',");
    // Add-Type is required on Windows PowerShell 5.1 and throws on 7, where the
    // type is already loaded — so it must be swallowed, not fatal.
    expect(ps).toContain('try{Add-Type -AssemblyName System.IO.Compression.FileSystem}catch{}');
  });

  it('the non-Windows llama extractor delegates to io.extractLlamaZip', async () => {
    const ctx = await boot();
    ctx.probe.detectVram.mockResolvedValue({ totalMb: 24000, usedMb: 1000 });
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    const serverEngine = ctx.LlmEngineManager.instances[0];
    await serverEngine.opts.extract('/tmp/z.tgz', '/tmp/llm/llama-server');
    expect(ctx.io.extractLlamaZip).toHaveBeenCalledWith('/tmp/z.tgz', '/tmp/llm/llama-server');
  });
});

// ── local LLM ────────────────────────────────────────────────────────────────

describe('local LLM', () => {
  it('adopts an already-healthy llama-server instead of spawning a second one', async () => {
    const ctx = await boot({
      before: (c) => {
        // getOrCreateNode returns the stored node when there is one, so both mocks
        // must agree — the worker signs and posts against this node's serverUrl.
        c.nodeStore.loadNode.mockReturnValue(fakeNode({ connected: true, serverUrl: 'https://custom.example' }));
        c.nodeStore.getOrCreateNode.mockReturnValue(fakeNode({ connected: true, serverUrl: 'https://custom.example' }));
        // the warm-up request fails — best-effort, must be swallowed
        c.io.streamChatCompletion.mockReturnValueOnce({ done: Promise.reject(new Error('warmup')), cancel: jest.fn() });
      },
    });
    wireHealthOk(ctx);
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();

    expect(ctx.LlmManager.instances).toHaveLength(0);
    const status = ctx.sent('llm:status').pop();
    expect(status).toMatchObject({ ready: true, endpoint: 'http://127.0.0.1:8080/v1', webUrl: 'http://127.0.0.1:8080' });
    expect(ctx.sent('miner:log').map((l) => l.line).join('\n')).toContain('already running on http://127.0.0.1:8080 — reusing it');
    expect(ctx.sent('miner:stopped')).toHaveLength(0);

    // linked + ready → the cluster job worker starts against the node's server
    expect(ctx.JobWorker.instances).toHaveLength(1);
    expect(ctx.JobWorker.instances[0].opts.serverUrl).toBe('https://custom.example');
    expect(ctx.JobWorker.instances[0].start).toHaveBeenCalled();

    // warm-up asked for a tiny streamed generation and discards its deltas
    const [warmBase, warmBody, warmOnDelta] = ctx.io.streamChatCompletion.mock.calls[0];
    expect(warmBase).toBe('http://127.0.0.1:8080');
    expect(warmBody.max_tokens).toBe(24);
    warmOnDelta('discarded');
    expect(ctx.sent('llm:chat:delta')).toHaveLength(0);

    // a second START adopts again, and a sync throw from the warm-up is swallowed
    ctx.io.streamChatCompletion.mockImplementationOnce(() => { throw new Error('sync boom'); });
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.sent('miner:stopped')).toHaveLength(0);
  });

  // After an update the lingering server is often the 27B a 5090 ran before.
  // This run planned nothing, so it was labelled with the default model: on the
  // hero, the board, telemetry and every cluster job sent to it.
  it('names the model an adopted server really serves, and its window', async () => {
    const ctx = await boot({
      before: (c) => {
        c.nodeStore.loadNode.mockReturnValue(fakeNode({ connected: true }));
        c.nodeStore.getOrCreateNode.mockReturnValue(fakeNode({ connected: true }));
      },
    });
    const tier = ctx.config.LLM.tiers[0];
    wireHealthOk(ctx);
    ctx.io.getJson.mockImplementation((url) => Promise.resolve(url === 'http://127.0.0.1:8080/v1/models'
      ? { object: 'list', data: [{ id: tier.name, meta: { n_ctx: 131072 } }] } : null));
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.LlmManager.instances).toHaveLength(0);
    expect(ctx.io.getJson).toHaveBeenCalledWith('http://127.0.0.1:8080/v1/models', { timeout: 2000 });
    expect(ctx.sent('llm:status').pop()).toMatchObject({
      ready: true, model: tier.name, vramMb: tier.vramFullMb, ctxSize: 131072,
    });
    expect(ctx.JobWorker.instances[0].opts.servingModel()).toBe(tier);
    expect(ctx.lanShare.sync).toHaveBeenLastCalledWith(false, { name: tier.name, ctxSize: 131072 });
  });

  it('keeps the label for an adopted server it does not know, but takes its window', async () => {
    const ctx = await boot();
    wireHealthOk(ctx);
    ctx.io.getJson.mockImplementation((url) => Promise.resolve(url.endsWith('/v1/models')
      ? { data: [{ id: 'someone-elses-model', meta: { n_ctx: 8192 } }] } : null));
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: true, model: ctx.config.LLM.model.name, ctxSize: 8192 });
  });

  it('a STOP while it asks an adopted server what it serves adopts nothing', async () => {
    const ctx = await boot();
    wireHealthOk(ctx);
    let answer;
    ctx.io.getJson.mockImplementation((url) => (url.endsWith('/v1/models')
      ? new Promise((r) => { answer = r; }) : Promise.resolve(null)));
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    ctx.emit('miner:stop');
    answer({ data: [{ id: 'x' }] });
    await flush();
    expect(ctx.sent('llm:status').filter((st) => st.ready)).toHaveLength(0);
    expect(ctx.sent('miner:log').map((l) => l.line).join('\n')).not.toContain('reusing it');
  });

  // Often the outgoing app's server, which goes away moments after the update.
  // With no manager to say so it stayed ready for good, and chat, the network
  // gate and the cluster worker kept using a model that was not there.
  it('lets go of an adopted server once it stops answering', async () => {
    const ctx = await boot();
    wireHealthOk(ctx);
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: true });
    const poll = ctx.interval(10000);
    expect(poll.unref).toHaveBeenCalled();

    wireHealth(ctx, (cb, req) => req.emit('error', new Error('connect ECONNREFUSED')));
    poll.fn();
    await flush();
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: true });   // one miss is not an exit
    poll.fn();
    await flush();
    expect(ctx.sent('miner:log').map((l) => l.line)).toContain('local LLM at http://127.0.0.1:8080 stopped answering');
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: false });
    // An llm-only START ends, as it does when a model it started dies.
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
  });

  it('refuses to start the LLM without enough free VRAM (llm-only ends the session)', async () => {
    const ctx = await boot();
    // One card with 4000 MB free — below the model's floor. The LLM sizes
    // against a single GPU (llama-server --split-mode none), so the per-card
    // figure is what the preflight uses.
    ctx.probe.detectGpusVram.mockResolvedValue([{ index: 0, name: 'gpu', usedMb: 4000, totalMb: 8000 }]);
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.sent('miner:log').map((l) => l.line).join('\n')).toContain('not enough free VRAM for the local LLM: 4000 MB free');
    // Derived from the model's floor rather than pinned: the message quotes
    // minVramMb, which moves whenever ctxSize does (a bigger window is a bigger
    // KV cache), and a literal here just breaks on every such change.
    const needGb = Math.round(ctx.config.LLM.model.minVramMb / 1024);
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: false, error: `Needs ~${needGb} GB free VRAM` });
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
    expect(ctx.LlmManager.instances).toHaveLength(0);
  });

  it('a rejection out of startLlm itself is caught and ends an llm-only session', async () => {
    const ctx = await boot({
      before: (c) => { c.probe.detectGpusVram.mockRejectedValue(new Error('probe exploded')); },
    });
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.LlmManager.instances).toHaveLength(0);
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
  });

  ['ensureServer', 'ensureModel'].forEach((step) => {
    it(`ends an llm-only session when ${step} fails`, async () => {
      const ctx = await boot({
        before: (c) => { c.LlmEngineManager.behavior[step] = () => Promise.reject(new Error(step + ' failed')); },
      });
      ctx.emit('miner:start', { mode: 'llm' });
      await flush();
      expect(ctx.sent('miner:log').map((l) => l.line)).toContain('LLM setup failed: ' + step + ' failed');
      expect(ctx.sent('miner:stopped')).toHaveLength(1);
      // …and the hero says so. Clearing the note without an error dropped the
      // row back to a grey dot and the model name, which is what "idle" looks
      // like — a download that died at 57% after twenty minutes appeared to
      // have simply never started.
      expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: false, note: null, error: 'Setup failed — see Logs' });
    });
  });

  // The path a large-card tier exists for, end to end: a 32 GB card idle
  // enough to hold it gets it, along with the projector and the flags the
  // model was measured with. No shipped tier has a projector today, so the
  // vision tier here is a fixture built on Qwen4's figures.
  it('gives a 32 GB card the vision tier, its projector and its tuned flags', async () => {
    const ctx = await boot({
      before: (c) => {
        const base = c.config.LLM.tiers[0];
        c.config.LLM.tiers.unshift(Object.assign({}, base, {
          key: 'vision-fixture', name: 'Vision-Fixture', file: 'vision-fixture.gguf', parts: undefined,
          vision: true, mmproj: { file: 'vision-fixture-mmproj.gguf', url: 'https://h/mmproj.gguf' },
        }));
        c.nodeStore.loadNode.mockReturnValue(fakeNode({ connected: true, name: 'rig' }));
        c.nodeStore.getOrCreateNode.mockReturnValue(fakeNode({ connected: true, name: 'rig' }));
        // A 5090 with nothing else on it — the real card totals, idle.
        c.probe.detectGpusVram.mockResolvedValue([{ index: 0, name: 'RTX 5090', usedMb: 0, totalMb: 32607 }]);
        // Like the real manager: a path only for a model that has a projector.
        c.LlmEngineManager.behavior.ensureMmproj = (cb, m) => Promise.resolve(m && m.mmproj ? '/tmp/llm/mmproj.gguf' : null);
      },
    });
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();

    const tier = ctx.config.LLM.tiers[0];
    expect(tier.key).toBe('vision-fixture');
    const llm = ctx.LlmManager.instances[0];
    expect(llm.start).toHaveBeenCalledWith(expect.objectContaining({
      alias: 'Vision-Fixture',
      mmprojPath: '/tmp/llm/mmproj.gguf',
      ctxSize: 131072,
      ctxLadder: tier.ctxLadder,
      extraArgs: tier.extraArgs,
    }));
    // The VRAM figure was measured with the quantised KV cache, so its absence
    // here would mean a node asking for more than it was sized for.
    const { extraArgs } = llm.start.mock.calls[0][0];
    expect(extraArgs.join(' ')).toContain('--cache-type-k q8_0');
    // And the log names the model the operator is actually getting.
    expect(ctx.sent('miner:log').map((l) => l.line).join('\n')).toContain(tier.name);

    // Everything that REPORTS a model must name the tier too, not the fleet
    // default. These all read LLM.model directly until selection became
    // per-node, at which point a 5090 serving Qwen told the hero, the network
    // board and — through metrics.model → openaiController.modelName — the
    // `model` field of every gateway completion that it was serving Gemma.
    expect(ctx.sent('llm:status').pop()).toMatchObject({ model: tier.name, vramMb: tier.vramFullMb, ctxSize: 131072 });
    llm.emit('ready', { baseUrl: llm.baseUrl });
    await flush();
    expect(ctx.JobWorker.instances[0].opts.servingModel()).toBe(tier);
  });

  // A card that mines serves Qwen4 at 131072, on Windows and Linux alike.
  for (const platform of ['win32', 'linux']) {
    it('a 32 GB card that mines on ' + platform + ' serves Qwen4', async () => {
      const ctx = await boot({
        platform,
        before: (c) => {
          // The PRO 4500 from the report, after the miner took its share.
          c.probe.detectGpusVram.mockResolvedValue([
            { index: 0, name: 'NVIDIA RTX PRO 4500 Blackwell', usedMb: 3600, totalMb: 32623 },
          ]);
          // Like the real manager: a path only for a model that has a projector.
          c.LlmEngineManager.behavior.ensureMmproj = (cb, m) => Promise.resolve(m && m.mmproj ? '/tmp/llm/mmproj.gguf' : null);
        },
      });
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'both' });
      await flush();
      ctx.PearlEngine.instances[0].emit('event', { type: 'status', hashrate: '2.5' });
      await flush(30);

      const corun = ctx.config.LLM.tiers.find((t) => t.key === 'qwen4-35b-a3b');
      const opts = ctx.LlmManager.instances[0].start.mock.calls[0][0];
      expect(ctx.sent('llm:status').pop()).toMatchObject({ model: corun.name, vramMb: corun.vramFullMb, ctxSize: 131072 });
      expect(opts).toMatchObject({ alias: corun.name, ctxSize: 131072, extraArgs: corun.extraArgs });
      // Qwen4 has no vision projector.
      expect(opts.mmprojPath).toBeNull();
    });
  }

  // The app plans after the miner is up, so the free VRAM it reads already has
  // the miner's share taken out. It used to take the reserve off again, which
  // counted the miner twice: the 5090 below (3 GB of desktop) got Gemma, and
  // the 8 GB card no LLM at all. Each card's miner is now counted once
  // (vram.beforeMiner). The usedMb figures are read with the miner running.
  for (const [name, totalMb, usedMb, key, before] of [
    ['RTX 5090', 32607, 5600, 'qwen4-35b-a3b', 'Gemma'],
    ['RTX 4090', 24564, 3100, null, 'Gemma'],
    ['RTX 4000 Ada', 20475, 3100, null, 'Gemma'],
    ['RTX 3060 Ti', 8192, 3100, null, 'no LLM'],
  ]) {
    const want = (ctx) => (key ? ctx.config.LLM.tiers.find((t) => t.key === key) : ctx.config.LLM.model);
    it('a mining ' + name + ' serves ' + (key || 'Gemma') + ' (was ' + before + ')', async () => {
      const ctx = await boot({
        before: (c) => { c.probe.detectGpusVram.mockResolvedValue([{ index: 0, name, usedMb, totalMb }]); },
      });
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'both' });
      await flush();
      ctx.PearlEngine.instances[0].emit('event', { type: 'status', hashrate: '2.5' });
      await flush(30);
      expect(ctx.LlmManager.instances[0].start.mock.calls[0][0].alias).toBe(want(ctx).name);
    });
  }

  // The same reading with no miner running counts nothing back: the 8 GB card
  // in LLM-only mode really has only 5 GB free, which is still enough for Gemma
  // without a reserve, and a 32 GB card with 7 GB in use is short for Qwen4.
  it('gives nothing back when the miner is not running', async () => {
    const ctx = await boot({
      before: (c) => {
        c.probe.detectGpusVram.mockResolvedValue([{ index: 0, name: 'RTX 5090', usedMb: 7000, totalMb: 32607 }]);
      },
    });
    ctx.emit('miner:start', { mode: 'llm' });
    await flush(30);
    // 25,607 free: Qwen4 is only offered where it fits beside a miner
    // (26,400), miner or not.
    expect(ctx.LlmManager.instances[0].start.mock.calls[0][0].alias).toBe(ctx.config.LLM.model.name);
  });

  // Compute Mode LLM gives a 32 GB card Qwen4, the same quant it
  // serves beside the miner. Picking Auto in Settings and pressing START LLM,
  // with no STOP between, brings the miner in beside the running model, which
  // is kept: there is nothing to reload.
  describe('when the miner joins a running model', () => {
    const CARD = 'NVIDIA RTX PRO 4500 Blackwell';
    const card = (usedMb) => [{ index: 0, name: CARD, usedMb, totalMb: 32623 }];

    for (const platform of ['win32', 'linux']) {
      it('on ' + platform + ', keeps the Qwen4 a 32 GB card serves alone', async () => {
        const ctx = await boot({
          platform,
          before: (c) => {
            c.probe.detectGpusVram.mockResolvedValue(card(500));
            c.LlmEngineManager.behavior.ensureMmproj = () => Promise.resolve('/tmp/llm/mmproj.gguf');
          },
        });
        ctx.emit('miner:start', { address: VALID_ADDR, mode: 'llm' });
        await flush(30);
        const big = ctx.LlmManager.instances[0];
        expect(big.start.mock.calls[0][0]).toMatchObject({ alias: 'Qwen4-35B-A3B-UD-IQ4_XS', ctxSize: 131072 });
        ctx.probe.detectGpusVram.mockResolvedValue(card(3600));

        ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
        await flush(30);
        ctx.PearlEngine.instances[0].emit('event', { type: 'status', hashrate: '2.5' });
        await flush(30);
        expect(ctx.LlmManager.instances).toHaveLength(1);
        expect(big.stop).not.toHaveBeenCalled();
        expect(ctx.PearlEngine.instances[0].isRunning()).toBe(true);
        expect(ctx.sent('miner:log').map((l) => l.line).join('\n')).not.toContain('restarting the local LLM');
      });
    }

    // The common cases change nothing: the same reserve, or a reserve that
    // gives the card the same model at the same context.
    for (const [what, first, usedMb] of [
      ['Auto started again on a 32 GB card', 'auto', 3600],
      ['the miner joining Gemma on a card with 24 GB free', 'llm', 8600],
    ]) {
      it('keeps the model for ' + what, async () => {
        const ctx = await boot({ before: (c) => { c.probe.detectGpusVram.mockResolvedValue(card(usedMb)); } });
        ctx.emit('miner:start', { address: VALID_ADDR, mode: first });
        await flush(30);
        if (first === 'auto') {
          ctx.PearlEngine.instances[0].emit('event', { type: 'status', hashrate: '2.5' });
          await flush(30);
        }
        ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
        await flush(30);
        ctx.PearlEngine.instances[0].emit('event', { type: 'status', hashrate: '2.5' });
        await flush(30);
        expect(ctx.LlmManager.instances).toHaveLength(1);
        expect(ctx.LlmManager.instances[0].stop).not.toHaveBeenCalled();
        expect(ctx.sent('miner:log').map((l) => l.line).join('\n')).not.toContain('restarting the local LLM');
      });
    }

    // A server adopted in LLM mode is kept: nothing here planned it, and
    // stopping the fleet would not stop it.
    it('keeps an adopted server', async () => {
      const ctx = await boot({ platform: 'win32', before: (c) => { c.probe.detectGpusVram.mockResolvedValue(card(500)); } });
      wireHealthOk(ctx);
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'llm' });
      await flush(30);
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
      await flush(30);
      ctx.PearlEngine.instances[0].emit('event', { type: 'status', hashrate: '2.5' });
      await flush(30);
      expect(ctx.LlmManager.instances).toHaveLength(0);
      expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: true });
      expect(ctx.sent('miner:log').filter((l) => /reusing it/.test(l.line))).toHaveLength(1);
    });
  });

  // The report this fix came from. nvidia-smi's GPU 0 is a 32 GB RTX PRO 4500,
  // but Vulkan lists the 12 GB RTX 4070 that drives the desktop first, so
  // --main-gpu 0 put the 27B model on the 4070 and it never started.
  it('loads on the planned card by llama-server\'s own name for it', async () => {
    const ctx = await boot({
      before: (c) => {
        c.probe.detectGpusVram.mockResolvedValue([
          { index: 0, name: 'NVIDIA RTX PRO 4500 Blackwell', usedMb: 500, totalMb: 32623 },
      { index: 1, name: 'NVIDIA GeForce RTX 4070', usedMb: 1500, totalMb: 12282 },
        ]);
        c.probe.detectLlmDevices.mockResolvedValue([
      { device: 'Vulkan0', name: 'NVIDIA GeForce RTX 4070' },
      { device: 'Vulkan1', name: 'NVIDIA RTX PRO 4500 Blackwell' },
    ]);
      },
    });
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();

    // After the runtime DLLs, which the listing needs on Windows.
    expect(ctx.probe.detectLlmDevices).toHaveBeenCalledWith('/tmp/llm/llama-server', '/tmp/llm/model.gguf');
    const llm = ctx.LlmManager.instances[0];
    expect(llm.start).toHaveBeenCalledWith(expect.objectContaining({ mainGpu: 0, device: 'Vulkan1' }));
    expect(ctx.sent('miner:log').map((l) => l.line))
      .toContain('local LLM starting on 1 GPU [0] (llama-server calls it Vulkan1)');
  });

  // On an NVIDIA card the CUDA build comes first, and the Vulkan build is the
  // fallback (LLM.cudaServer).
  describe('the CUDA build', () => {
    const CARD = [{ index: 0, name: 'NVIDIA GeForce RTX 5090', usedMb: 500, totalMb: 32607 }];
    const isCuda = (opts) => opts.dir.includes('cuda-');
    const CUDA_BIN = '/tmp/llm/cuda/llama-server.exe';
    const VULKAN_BIN = '/tmp/llm/llama-server.exe';
    const lines = (ctx) => ctx.sent('miner:log').map((l) => l.line);
    async function start(serverFor, devices) {
      const ctx = await boot({
        platform: 'win32',
        before: (c) => {
          c.probe.detectGpusVram.mockResolvedValue(CARD);
          c.LlmEngineManager.behavior.ensureServer = (onProgress, opts) => serverFor(opts, onProgress);
          for (const d of devices) c.probe.detectLlmDevices.mockResolvedValueOnce(d);
        },
      });
      ctx.emit('miner:start', { mode: 'llm' });
      await flush();
      return ctx;
    }
    const servers = (cuda, vulkan) => (opts) => (isCuda(opts) ? cuda() : vulkan());

    it('runs llama.cpp\'s CUDA build with its runtime, and never fetches the Vulkan one', async () => {
      const vulkan = jest.fn(() => Promise.resolve(VULKAN_BIN));
      const ctx = await start(servers(() => Promise.resolve(CUDA_BIN), vulkan),
        [[{ device: 'CUDA0', name: 'NVIDIA GeForce RTX 5090' }]]);
      const cuda = ctx.LlmEngineManager.instances.find((e) => isCuda(e.opts));
      // Qwen4 on the 5090 brings its own build (LLM.servers), in its own folders.
      const own = ctx.config.LLM.servers.b13146;
      expect(cuda.opts).toMatchObject({
        dir: expect.stringContaining('cuda-b13146'), serverUrl: own.cudaServer.win32.url, runtime: own.cudaServer.win32.runtime,
      });
      expect(ctx.LlmEngineManager.instances.find((e) => !isCuda(e.opts)).opts.serverDir)
        .toEqual(expect.stringContaining('vulkan-b13146'));
      expect(vulkan).not.toHaveBeenCalled();
      expect(ctx.LlmManager.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({
        binaryPath: CUDA_BIN, device: 'CUDA0',
      }));
    });

    it('reports the CUDA download\'s progress', async () => {
      const ctx = await start((opts, onProgress) => {
        if (onProgress) onProgress(100);
        return Promise.resolve(isCuda(opts) ? CUDA_BIN : VULKAN_BIN);
      }, [[{ device: 'CUDA0', name: 'NVIDIA GeForce RTX 5090' }]]);
      expect(lines(ctx)).toContain('downloading llama-server (CUDA)… 100%');
    });

    it('uses the Vulkan build when the CUDA build can\'t be fetched', async () => {
      const ctx = await start(servers(() => Promise.reject(new Error('HTTP 404')), () => Promise.resolve(VULKAN_BIN)),
        [[{ device: 'Vulkan0', name: 'NVIDIA GeForce RTX 5090' }]]);
      expect(lines(ctx)).toContain('could not get the CUDA build of llama-server (HTTP 404); using the Vulkan build');
      expect(ctx.LlmManager.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({
        binaryPath: VULKAN_BIN, device: 'Vulkan0',
      }));
    });

    // A driver too old for CUDA 13: the build runs but lists no card.
    it('uses the Vulkan build when the CUDA build lists no NVIDIA card', async () => {
      const ctx = await start(servers(() => Promise.resolve(CUDA_BIN), () => Promise.resolve(VULKAN_BIN)),
        [[], [{ device: 'Vulkan0', name: 'NVIDIA GeForce RTX 5090' }]]);
      expect(lines(ctx)).toContain('the CUDA build of llama-server lists no NVIDIA card; using the Vulkan build');
      expect(ctx.probe.detectLlmDevices).toHaveBeenLastCalledWith(VULKAN_BIN, '/tmp/llm/model.gguf');
      expect(ctx.LlmManager.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({
        binaryPath: VULKAN_BIN, device: 'Vulkan0',
      }));
    });

    it('says the setup failed when the Vulkan fallback can\'t be fetched either', async () => {
      const ctx = await start(servers(() => Promise.resolve(CUDA_BIN), () => Promise.reject(new Error('HTTP 503'))), [[]]);
      expect(lines(ctx)).toContain('LLM setup failed: HTTP 503');
      expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: false, error: 'Setup failed — see Logs' });
      expect(ctx.LlmManager.instances).toHaveLength(0);
    });

    it('says nothing after a STOP while the Vulkan fallback downloads', async () => {
      let fail;
      const ctx = await start(servers(() => Promise.resolve(CUDA_BIN),
        () => new Promise((resolve, reject) => { fail = reject; })), [[]]);
      ctx.emit('miner:stop');
      await flush();
      fail(new Error('HTTP 503'));
      await flush();
      expect(lines(ctx)).not.toContain('LLM setup failed: HTTP 503');
      expect(ctx.LlmManager.instances).toHaveLength(0);
    });
  });

  it('says so when it cannot tell which card is which, and keeps --main-gpu', async () => {
    const ctx = await boot({
      before: (c) => {
        c.probe.detectGpusVram.mockResolvedValue([
          { index: 0, name: 'RTX 4090', usedMb: 2000, totalMb: 24000 },
          { index: 1, name: 'RTX 3060', usedMb: 1000, totalMb: 12000 },
        ]);
      },
    });
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.sent('miner:log')).toContainEqual({ level: 'warn',
      line: 'llama-server did not list its cards, so the local LLM is placed by GPU number (--main-gpu), which may be a different card' });
    expect(ctx.LlmManager.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({ mainGpu: 0, device: undefined }));
  });

  it('starts llama-server, goes ready, serves jobs, streams stats, and reports its exit', async () => {
    const ctx = await boot({
      before: (c) => {
        c.nodeStore.loadNode.mockReturnValue(fakeNode({ connected: true, name: 'rig' }));
        c.nodeStore.getOrCreateNode.mockReturnValue(fakeNode({ connected: true, name: 'rig' }));
        // One roomy card (14 GB free) — the whole model fits, full offload,
        // pinned to GPU 0 (--main-gpu).
        c.probe.detectGpusVram.mockResolvedValue([{ index: 0, name: 'RTX 4080', usedMb: 2000, totalMb: 16000 }]);
      },
    });
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();

    const llm = ctx.LlmManager.instances[0];
    // free 14000 MB, no reserve → full offload, on GPU 0
    expect(llm.start).toHaveBeenCalledWith({
      platform: 'linux', binaryPath: '/tmp/llm/llama-server', modelPath: '/tmp/llm/model.gguf',
      host: '127.0.0.1', nGpuLayers: ALL_LAYERS, port: 8080, mainGpu: 0,
      // The chosen model's own serving parameters, forwarded through the fleet.
      // A 16 GB card resolves to the default model: no projector, no extra flags.
      mmprojPath: null, ctxSize: ctx.config.LLM.ctxSize,
      ctxLadder: [ctx.config.LLM.ctxSize], extraArgs: undefined,
      // What the server should call itself. Without it llama-server reports the
      // model PATH as its id, so /v1/models and every completion come back with
      // an absolute local path instead of the model name.
      alias: ctx.config.LLM.model.name,
    });
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: false }); // endpoint fills in on ready

    llm.emit('log', { level: 'info', line: 'llama says hi' });
    expect(ctx.sent('miner:log').map((l) => l.line)).toContain('llama says hi');

    llm.emit('ready', { baseUrl: llm.baseUrl });
    await flush();
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: true, webUrl: 'http://127.0.0.1:8080' });

    // the job worker came up with the default server URL and full wiring
    const worker = ctx.JobWorker.instances[0];
    expect(worker.opts.serverUrl).toBe(ctx.config.NODE.serverUrl);
    worker.emit('error', new Error('poll blip'));
    worker.emit('job', { id: 'j1' });
    worker.emit('done', { id: 'j1' });
    worker.emit('failed', { id: 'j2', error: 'oom' });
    const logs = ctx.sent('miner:log').map((l) => l.line);
    // Logged, not dropped: a node whose polls kept failing looked idle.
    expect(logs).toContain('job poll failed: poll blip (retrying)');
    expect(logs).toContain('cluster job j1 — running locally');
    expect(logs).toContain('cluster job j1 — done');
    expect(logs).toContain('cluster job j2 failed: oom');
    expect(logs).toContain('serving cluster jobs for the LLMJob network');

    // The worker's abort signal reaches the request (see JobWorker.stop).
    const signal = new AbortController().signal;
    worker.opts.post('https://x/api', { a: 1 }, { signal });
    expect(ctx.io.postJson).toHaveBeenCalledWith('https://x/api', { a: 1 }, 30000, { signal });
    const onDelta = jest.fn();
    const onReasoning = jest.fn();
    await worker.opts.runJob({ messages: [] }, { onDelta, onReasoning });
    expect(ctx.io.streamChatCompletion).toHaveBeenLastCalledWith('http://127.0.0.1:8080', { messages: [] }, onDelta, onReasoning);

    llm.emit('stats', { tokensPerSec: 33 });
    expect(ctx.sent('llm:status').pop()).toMatchObject({ tokensPerSec: 33 });

    // a linked ping while the worker runs reports its active jobs
    await ctx.invoke('node:connect', { token: 'tok' });
    await flush();
    expect(worker.activeJobs).toHaveBeenCalled();

    // Unlinking no longer stops serving: a machine that can run the model is
    // useful to the network account or not, so it keeps taking PUBLIC jobs (it
    // self-registers). Only losing the model stops the worker.
    ctx.nodeStore.loadNode.mockReturnValue(null);
    await ctx.invoke('node:connect', { token: 'tok' });
    await flush();
    expect(worker.stop).not.toHaveBeenCalled();
    ctx.nodeStore.loadNode.mockReturnValue(fakeNode({ connected: true, name: 'rig' }));

    // llama-server exits after ready in an llm-only session → session over
    llm.emit('stopped');
    await flush();
    expect(worker.stop).toHaveBeenCalled();
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: false, tokensPerSec: 0 });
  });

  it('runs one instance and worker per eligible GPU, summing their active jobs', async () => {
    const ctx = await boot({
      before: (c) => {
        c.nodeStore.loadNode.mockReturnValue(fakeNode({ connected: true, name: 'rig' }));
        c.nodeStore.getOrCreateNode.mockReturnValue(fakeNode({ connected: true, name: 'rig' }));
        // Two roomy cards → one llama-server + cluster worker pinned to each.
        c.probe.detectGpusVram.mockResolvedValue([
          { index: 0, name: 'RTX 4090', usedMb: 2000, totalMb: 24000 },
          { index: 1, name: 'RTX 4090', usedMb: 1000, totalMb: 24000 },
        ]);
        c.probe.findFreePort.mockImplementation((h, p) => Promise.resolve(p));
      },
    });
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();

    // The plural log names every planned card, but they start ONE AT A TIME:
    // simultaneous multi-GB model loads thrash the page cache (see LlmFleet).
    expect(ctx.sent('miner:log').map((l) => l.line)).toContain('local LLM starting on 2 GPUs [0, 1]');
    expect(ctx.LlmManager.instances).toHaveLength(1);
    const g0 = ctx.LlmManager.instances[0];
    expect(g0.start).toHaveBeenCalledWith(expect.objectContaining({ port: 8080, mainGpu: 0 }));

    // card 0 ready → card 1 spawns on the next port
    g0.emit('ready', { baseUrl: g0.baseUrl });
    await flush();
    expect(ctx.LlmManager.instances).toHaveLength(2);
    const g1 = ctx.LlmManager.instances[1];
    expect(g1.start).toHaveBeenCalledWith(expect.objectContaining({ port: 8081, mainGpu: 1 }));

    g1.emit('ready', { baseUrl: g1.baseUrl });
    await flush();
    expect(ctx.JobWorker.instances).toHaveLength(2);
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: true, webUrl: 'http://127.0.0.1:8080' });

    // An error on one card is logged, not swallowed: a binary that cannot run
    // says why only here. The fleet keeps the others up.
    g0.emit('error', new Error('transient blip'));
    expect(ctx.sent('miner:log')).toContainEqual({ level: 'error', line: 'local LLM error: transient blip' });
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: true });

    // a telemetry ping sums active jobs across every worker (each mock reports 1)
    await ctx.invoke('node:connect', { token: 'tok' });
    await flush();
    ctx.io.postJson.mockClear();
    const pinger = ctx.interval(ctx.config.NODE.pingIntervalMs);
    pinger.fn();
    await flush();
    expect(ctx.io.postJson.mock.calls.pop()[1].activeJobs).toBe(2);

    // disconnecting the node tears every worker down through stopWorker
    await ctx.invoke('node:disconnect');
    expect(ctx.JobWorker.instances[0].stop).toHaveBeenCalled();
    expect(ctx.JobWorker.instances[1].stop).toHaveBeenCalled();
  });

  // A restart after a crash is a model that is down. The row said ready all
  // through it while chat and cluster jobs failed against it.
  it('a crash restart is not shown as ready, unless another card still serves', async () => {
    const ctx = await boot({
      before: (c) => {
        c.probe.detectGpusVram.mockResolvedValue([
          { index: 0, name: 'RTX 4090', usedMb: 2000, totalMb: 24000 },
          { index: 1, name: 'RTX 4090', usedMb: 1000, totalMb: 24000 },
        ]);
        c.probe.findFreePort.mockImplementation((h, p) => Promise.resolve(p));
      },
    });
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    const g0 = ctx.LlmManager.instances[0];
    g0.emit('ready', { baseUrl: g0.baseUrl });
    await flush();
    const g1 = ctx.LlmManager.instances[1];
    g1.emit('ready', { baseUrl: g1.baseUrl });
    await flush();

    const sent = ctx.sent('llm:status').length;
    g0.emit('crashed', { code: 139, restartInMs: 3000, attempt: 1 });
    expect(ctx.sent('llm:status')).toHaveLength(sent);   // card 1 still serves
    g1.emit('crashed', { code: 139, restartInMs: 3000, attempt: 1 });
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: false, note: 'Restarting…' });
    g0.emit('ready', { baseUrl: g0.baseUrl });   // a restart landed
    await flush();
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: true, note: null });
    expect(ctx.sent('miner:stopped')).toHaveLength(0);
  });

  // One step down the 27B's ladder halves the window. The API tab and the
  // network gate kept the top rung: twice what the server had.
  it('shows and shares the window the card really loaded at', async () => {
    const ctx = await boot({
      before: (c) => {
        c.fs.existsSync.mockImplementation((p) => p === SETTINGS_PATH);
        c.fs.readFileSync.mockReturnValue('{"shareLlm":true}');
        c.probe.detectGpusVram.mockResolvedValue([{ index: 0, name: 'RTX 5090', usedMb: 0, totalMb: 32607 }]);
        c.LlmEngineManager.behavior.ensureMmproj = () => Promise.resolve('/tmp/llm/mmproj.gguf');
      },
    });
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    const tier = ctx.config.LLM.tiers[0];
    expect(ctx.sent('llm:status').pop()).toMatchObject({ model: tier.name, ctxSize: 131072 });
    const llm = ctx.LlmManager.instances[0];
    llm.emit('ctx-downgrade', { from: 131072, to: 65536 });
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: false, ctxSize: 65536 });
    llm.emit('ready', { baseUrl: llm.baseUrl });
    await flush();
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: true, ctxSize: 65536 });
    expect(ctx.lanShare.sync).toHaveBeenLastCalledWith(true, { name: tier.name, ctxSize: 65536 });
  });

  // Chat went to card 0 whatever it was doing: 25 tok/s on a mining RTX PRO
  // 4500 while the RTX 4070 beside it ran the same model at 82.
  it('sends chat to the faster card, not the first one', async () => {
    const ctx = await boot({
      before: (c) => {
        // Both cards too small for the big model, so both serve the default and
        // the test is only about which one chat goes to.
        c.probe.detectGpusVram.mockResolvedValue([
          { index: 0, name: 'RTX 4080', usedMb: 2000, totalMb: 16000 },
          { index: 1, name: 'RTX 4070', usedMb: 1000, totalMb: 12000 },
        ]);
        c.probe.findFreePort.mockImplementation((h, p) => Promise.resolve(p));
      },
    });
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    const g0 = ctx.LlmManager.instances[0];
    g0.emit('ready', { baseUrl: g0.baseUrl });
    await flush();
    const g1 = ctx.LlmManager.instances[1];
    g1.emit('ready', { baseUrl: g1.baseUrl });
    await flush();
    g0.emit('stats', { tokensPerSec: 24.8, promptTokensPerSec: null, tokens: 432 });
    g1.emit('stats', { tokensPerSec: 82, promptTokensPerSec: null, tokens: 270 });

    ctx.io.streamChatCompletion.mockClear();
    ctx.emit('llm:chat', [{ role: 'user', content: 'hi' }]);
    expect(ctx.io.streamChatCompletion.mock.calls[0][0]).toBe('http://127.0.0.1:8081');
    // The API address shown in the app stays on the first card.
    expect(ctx.sent('llm:status').pop()).toMatchObject({ webUrl: 'http://127.0.0.1:8080' });
  });

  it('still serves on a card that comes up after the node unlinks (public jobs need no account)', async () => {
    const ctx = await boot({
      before: (c) => {
        c.nodeStore.loadNode.mockReturnValue(fakeNode({ connected: true, name: 'rig' }));
        c.nodeStore.getOrCreateNode.mockReturnValue(fakeNode({ connected: true, name: 'rig' }));
        c.probe.detectGpusVram.mockResolvedValue([
          { index: 0, name: 'RTX 4090', usedMb: 2000, totalMb: 24000 },
          { index: 1, name: 'RTX 4090', usedMb: 1000, totalMb: 24000 },
        ]);
        c.probe.findFreePort.mockImplementation((h, p) => Promise.resolve(p));
      },
    });
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    // Instances start one at a time, so only GPU 0 exists until it settles.
    const g0 = ctx.LlmManager.instances[0];

    g0.emit('ready', { baseUrl: g0.baseUrl }); // linked → a worker for GPU 0
    await flush();
    expect(ctx.JobWorker.instances).toHaveLength(1);

    // The node drops before GPU 1 comes up. Serving no longer depends on the
    // account, so that card still gets a worker and takes public jobs.
    ctx.nodeStore.loadNode.mockReturnValue(null);
    const g1 = ctx.LlmManager.instances[1];
    g1.emit('ready', { baseUrl: g1.baseUrl });
    await flush();
    expect(ctx.JobWorker.instances).toHaveLength(2);
  });

  it('llm mode with a second start returns early while the server runs, and STOP stops it', async () => {
    const ctx = await boot({
      before: (c) => { c.probe.detectVram.mockResolvedValue({ totalMb: 24000, usedMb: 2000 }); },
    });
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.LlmManager.instances).toHaveLength(1);
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.LlmManager.instances).toHaveLength(1); // early return, no second spawn
    ctx.emit('miner:stop');
    expect(ctx.LlmManager.instances[0].stop).toHaveBeenCalled();
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: false });
  });

  it('co-runs mining and the LLM: waits for real hashrate, then flags a pre-ready LLM exit', async () => {
    const ctx = await boot({
      resourcesPath: '/res',
      before: (c) => { c.probe.findFreePort.mockResolvedValue(8081); },
    });

    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'both' });
    await flush();

    // miner is up, LLM is waiting for proof of hashrate
    const miner = ctx.PearlEngine.instances[0];
    expect(miner.start).toHaveBeenCalled();
    expect(ctx.LlmManager.instances).toHaveLength(0);

    miner.emit('event', { type: 'log' });            // ignored — not a status
    miner.emit('event', { type: 'status', hashrate: 0 }); // ignored — no work yet
    await flush();
    expect(ctx.LlmManager.instances).toHaveLength(0);
    miner.emit('event', { type: 'status', hashrate: '2.5' });
    await flush(30);

    // the wait's cap timer was cleared; firing it late is a settled no-op
    const cap = ctx.timeout(60000);
    expect(global.clearTimeout).toHaveBeenCalledWith(cap);
    cap.fn();

    // VRAM unknown → full offload; port 8080 busy → the fleet walks to 8081
    const llm = ctx.LlmManager.instances[0];
    expect(llm.start).toHaveBeenCalledWith(expect.objectContaining({
      nGpuLayers: ALL_LAYERS, port: 8081,
    }));

    // llama-server dies before ready while mining keeps running
    llm.emit('stopped');
    await flush();
    expect(ctx.sent('llm:status').pop()).toMatchObject({
      ready: false, error: 'The local LLM stopped before it was ready. See Logs.',
    });
    expect(ctx.sent('miner:stopped')).toHaveLength(0);

    // …and once an instance DOES come up, that error must not outlive it. On a
    // multi-GPU rig the next card follows the dead one, so this is the ordinary
    // case, not an edge one. The renderer ranks error above ready in both the
    // hero dot and its label, and nothing else clears it while a fleet runs —
    // startLlm's pre-spawn reset only fires on a fresh start — so a stale error
    // left the app permanently red while the model answered normally.
    llm.emit('ready', { baseUrl: 'http://127.0.0.1:8081' });
    await flush();
    const recovered = ctx.sent('llm:status').pop();
    expect(recovered).toMatchObject({ ready: true, endpoint: 'http://127.0.0.1:8081/v1' });
    expect(recovered.error).toBeNull();
  });

  it('both mode: the board report tags the GPU serving the local LLM', async () => {
    const ctx = await boot({
      before: (c) => {
        c.nodeStore.loadNode.mockReturnValue(fakeNode({ connected: true, name: 'rig' }));
        c.nodeStore.getOrCreateNode.mockReturnValue(fakeNode({ connected: true, name: 'rig' }));
        c.probe.detectGpusVram.mockResolvedValue([{ index: 0, name: 'RTX 4080', usedMb: 2000, totalMb: 16000 }]);
      },
    });

    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'both' });
    await flush();

    // the miner proves real hashrate → the LLM fleet starts
    const miner = ctx.PearlEngine.instances[0];
    miner.emit('event', { type: 'status', hashrate: '5' });
    await flush(30);

    const llm = ctx.LlmManager.instances[0];
    llm.emit('ready', { baseUrl: llm.baseUrl }); // GPU 0 now serves the model
    await flush();

    // a board report now tags GPU 0 with the served model
    ctx.probe.postMinerReport.mockClear();
    const reporter = ctx.interval(ctx.config.NETWORK.reportIntervalMs);
    reporter.fn();
    await flush();
    const payloads = ctx.probe.postMinerReport.mock.calls.map((c) => c[0]);
    expect(payloads.some((p) => p.llmModel === ctx.config.LLM.model.name)).toBe(true);
    // Linked, so the rows also carry the node id — the board's "serving the
    // cluster" marker, as opposed to merely running the model.
    expect(payloads.some((p) => p.nodeId === 'abc123')).toBe(true);
  });

  it('degrades to local-only when no node identity can be minted', async () => {
    // getOrCreateNode never returns null in production, but a read-only or full
    // disk could break identity persistence. The model must still run locally:
    // no worker, no crash, and the board row reports no node id.
    const ctx = await boot({
      before: (c) => {
        c.nodeStore.loadNode.mockReturnValue(null);
        c.nodeStore.getOrCreateNode.mockReturnValue(null);
        c.probe.detectGpusVram.mockResolvedValue([{ index: 0, name: 'RTX 4090', usedMb: 2000, totalMb: 24000 }]);
      },
    });
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'both' });
    await flush();
    ctx.PearlEngine.instances[0].emit('event', { type: 'status', hashrate: '5' });
    await flush(30);
    const llm = ctx.LlmManager.instances[0];
    llm.emit('ready', { baseUrl: llm.baseUrl });
    await flush();

    expect(ctx.JobWorker.instances).toHaveLength(0); // serving declined, app alive
    ctx.probe.postMinerReport.mockClear();
    ctx.interval(ctx.config.NETWORK.reportIntervalMs).fn();
    await flush();
    const payloads = ctx.probe.postMinerReport.mock.calls.map((c) => c[0]);
    expect(payloads.length).toBeGreaterThan(0);
    expect(payloads.every((p) => p.nodeId === null)).toBe(true);
  });

  it('board report carries the node id for an UNLINKED host, which now serves public jobs', async () => {
    const ctx = await boot({
      before: (c) => {
        // Unlinked but serving: the worker is armed on the fleet, not the account,
        // so this host takes public jobs and the board must mark it as serving.
        c.nodeStore.loadNode.mockReturnValue(fakeNode({ connected: false }));
        c.nodeStore.getOrCreateNode.mockReturnValue(fakeNode({ connected: false }));
        c.probe.detectGpusVram.mockResolvedValue([{ index: 0, name: 'RTX 4090', usedMb: 2000, totalMb: 24000 }]);
      },
    });

    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'both' });
    await flush();
    ctx.PearlEngine.instances[0].emit('event', { type: 'status', hashrate: '5' });
    await flush(30);
    const llm = ctx.LlmManager.instances[0];
    llm.emit('ready', { baseUrl: llm.baseUrl });
    await flush();

    ctx.probe.postMinerReport.mockClear();
    ctx.interval(ctx.config.NETWORK.reportIntervalMs).fn();
    await flush();
    const payloads = ctx.probe.postMinerReport.mock.calls.map((c) => c[0]);
    expect(payloads.length).toBeGreaterThan(0);
    expect(payloads.every((p) => p.nodeId === 'abc123')).toBe(true);
    // And it announced itself as serving without an account.
    expect(ctx.sent('miner:log').map((l) => l.line).join('\n')).toContain('unlinked node');
  });

  it('a miner that stops during the co-run wait releases the LLM start', async () => {
    const ctx = await boot();
    ctx.probe.detectVram.mockResolvedValue({ totalMb: 24000, usedMb: 2000 });
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
    await flush();
    const miner = ctx.PearlEngine.instances[0];
    expect(ctx.LlmManager.instances).toHaveLength(0);
    miner.emit('stopped', 1);
    await flush(30);
    expect(ctx.LlmManager.instances).toHaveLength(1);
  });

  it('installs the VC++ runtime DLLs beside llama-server on Windows', async () => {
    const path = require('path');
    const dll = (name) => path.join('/res', 'llm-runtime', name);
    const ctx = await boot({ platform: 'win32', resourcesPath: '/res' });
    ctx.probe.detectVram.mockResolvedValue({ totalMb: 24000, usedMb: 2000 });
    // two of the three DLLs available in the bundle, none installed yet
    ctx.fs.existsSync.mockImplementation((p) =>
      p === dll('msvcp140.dll') || p === dll('vcruntime140.dll'));
    // the first DLL copies fine; the second explodes → logged, start continues
    ctx.fs.copyFileSync
      .mockImplementationOnce(() => {})
      .mockImplementationOnce(() => { throw new Error('EPERM'); });

    ctx.emit('miner:start', { mode: 'llm' });
    await flush();

    const logs = ctx.sent('miner:log').map((l) => l.line);
    expect(logs).toContain('installed LLM runtime DLL: msvcp140.dll');
    expect(logs.join('\n')).toContain('could not install the LLM runtime DLLs: EPERM');
    expect(ctx.LlmManager.instances[0].start)
      .toHaveBeenCalledWith(expect.objectContaining({ binaryPath: '/tmp/llm/llama-server' }));
    // reserve 0 (llm-only), free 22000 → full offload despite the reserve arg branch
    expect(ctx.LlmManager.instances[0].start)
      .toHaveBeenCalledWith(expect.objectContaining({ nGpuLayers: ALL_LAYERS }));
  });
});

// ── health probe variants ────────────────────────────────────────────────────

// v0.6.3 stops the LLM after a card loses its GPU three times in an hour, but
// start() forgot that, so every START and every launch at login loaded the
// model there again, at the cost of up to three more driver resets each time.
describe('a card that keeps losing its GPU', () => {
  const GPU_LOST_PATH = path.join('/tmp/userData', 'gpu-lost.json');
  const ERROR = 'GPU kept failing — START LLM to retry';
  // The PRO 4500 from the report: 32 GB, nothing else on it.
  const PRO = { index: 0, name: 'NVIDIA RTX PRO 4500 Blackwell', usedMb: 0, totalMb: 32623 };
  const BUS = { 0: '00000000:01:00.0' };

  // gpu-lost.json in memory, so what main writes the next start reads back.
  function wireGpuLost(c, record) {
    const file = { body: record ? JSON.stringify(record) : null };
    c.fs.existsSync.mockImplementation((p) => p === GPU_LOST_PATH && file.body != null);
    c.fs.readFileSync.mockImplementation((p) => (p === GPU_LOST_PATH ? file.body : '{}'));
    c.fs.writeFileSync.mockImplementation((p, data) => { if (p === GPU_LOST_PATH) file.body = data; });
    return () => JSON.parse(file.body);
  }

  async function bootWith(cards, record, busIds) {
    let read;
    const ctx = await boot({
      before: (c) => {
        read = wireGpuLost(c, record);
        c.probe.detectGpusVram.mockResolvedValue(cards);
        c.probe.detectPciBusIds.mockResolvedValue(busIds || {});
      },
    });
    ctx.read = () => read();
    return ctx;
  }

  // The manager gives up: 'gpu-lost', then 'stopped' (see LlmManager).
  function giveUp(llm) {
    llm.emit('gpu-lost', { losses: 3 });
    llm.emit('stopped', null);
  }

  it('remembers the card, and the next START serves the next model down there', async () => {
    const ctx = await bootWith([PRO], null, BUS);
    const tier = ctx.config.LLM.tiers[0];
    // The next model down on a 32 GB card is Gemma.
    const next = ctx.config.LLM.model;
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    const first = ctx.LlmManager.instances[0];
    expect(first.start.mock.calls[0][0].alias).toBe(tier.name);
    first.emit('ready', { baseUrl: first.baseUrl });
    await flush();

    giveUp(first);
    await flush();
    // Keyed by the card's bus id, which stays with it when cards move, and by
    // its number and name, marked, for a start that gets no bus ids.
    expect(ctx.read()).toEqual({ version: '0.0.0-test', cards: {
      '0:1:0.0': [tier.name], '0:NVIDIA RTX PRO 4500 Blackwell +bus': [tier.name],
    } });
    expect(ctx.sent('miner:log').map((l) => l.line)).toContain(tier.name + ' kept losing GPU 0. It won\'t be started'
      + ' there again until the app updates or you press START LLM on the Chat tab.');
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: false, error: ERROR });
    expect(ctx.sent('miner:stopped')).toHaveLength(1); // LLM-only: the session ends

    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.LlmManager.instances[1].start.mock.calls[0][0].alias).toBe(next.name);
    const held = tier.name + ' kept losing GPU 0, so ' + next.name + ' runs there instead.'
      + ' To try it again, press STOP, then START LLM on the Chat tab.';
    expect(ctx.sent('miner:log').map((l) => l.line)).toContain(held);
    expect(ctx.sent('llm:status').pop()).toMatchObject({ model: next.name, held, error: null });
  });

  it('starts nothing on a card that lost it even with the smallest model, until START LLM', async () => {
    const tier = require('../src/shared/config').LLM.tiers[0];
    const gemma = require('../src/shared/config').LLM.model;
    const ctx = await bootWith([PRO], { version: '0.0.0-test', cards: { '0:1:0.0': [tier.name, gemma.name] } }, BUS);
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.LlmManager.instances).toHaveLength(0);
    const why = 'not starting the local LLM: it kept losing the GPU even with ' + gemma.name
      + '. Press START LLM on the Chat tab to try again.';
    expect(ctx.sent('miner:log').map((l) => l.line)).toContain(why);
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: false, error: ERROR, held: why });
    expect(ctx.sent('miner:stopped')).toHaveLength(1);

    // START LLM sends this before its START.
    ctx.emit('llm:retry');
    expect(ctx.read()).toEqual({ version: '0.0.0-test', cards: {} });
    expect(ctx.sent('miner:log').map((l) => l.line)).toContain('trying the cards that kept losing their GPU again');
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.LlmManager.instances[0].start.mock.calls[0][0].alias).toBe(tier.name);
    expect(ctx.sent('llm:status').pop()).toMatchObject({ held: null });

    // With nothing remembered there is nothing to write.
    const writes = ctx.fs.writeFileSync.mock.calls.length;
    ctx.emit('llm:retry');
    expect(ctx.fs.writeFileSync.mock.calls.length).toBe(writes);
  });

  // A start does not always know the bus ids: nvidia-smi can fail to give them
  // on one start and not the next. A loss saved with them is found without.
  it('finds a loss saved with bus ids on a start that gets none', async () => {
    const tier = require('../src/shared/config').LLM.tiers[0];
    const ctx = await bootWith([PRO], { version: '0.0.0-test', cards: {
      '0:1:0.0': [tier.name], '0:NVIDIA RTX PRO 4500 Blackwell +bus': [tier.name],
    } }, {});
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.LlmManager.instances[0].start.mock.calls[0][0].alias).toBe(ctx.config.LLM.model.name);
  });

  // On a rig nvidia-smi can't read, only llama-server may name the card's bus
  // id. The loss was saved under that alone, the next start looked up 'auto',
  // and the model went back on the failing card.
  it('finds a loss under the bus id llama-server printed, on a rig without nvidia-smi', async () => {
    const ctx = await bootWith([], null, {});
    const gemma = ctx.config.LLM.model;
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    const first = ctx.LlmManager.instances[0];
    first.emit('ready', { baseUrl: first.baseUrl });
    await flush();
    first.deviceBusId = '0000:01:00.0';
    giveUp(first);
    await flush();
    expect(ctx.read().cards).toEqual({ '0:1:0.0': [gemma.name], 'auto +bus': [gemma.name] });
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.LlmManager.instances).toHaveLength(1);
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: false, error: ERROR });
  });

  // A server already on the port (one left from a restart) is reused, not
  // planned, so nothing is held back on it: the old sentence has to go.
  it('clears the held sentence when it reuses a running server', async () => {
    const tier = require('../src/shared/config').LLM.tiers[0];
    const gemma = require('../src/shared/config').LLM.model;
    const ctx = await bootWith([PRO], { version: '0.0.0-test', cards: { '0:1:0.0': [tier.name, gemma.name] } }, BUS);
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.sent('llm:status').pop().held).toMatch(/kept losing the GPU/);
    wireHealthOk(ctx);
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: true, held: null });
  });

  // An update may have fixed what went wrong.
  it('forgets it when the app version changes', async () => {
    const tier = require('../src/shared/config').LLM.tiers[0];
    const ctx = await bootWith([PRO], { version: '0.6.4', cards: { '0:1:0.0': [tier.name] } }, BUS);
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.LlmManager.instances[0].start.mock.calls[0][0].alias).toBe(tier.name);
  });

  // The miner joining a running model never reloads it: Gemma, run there in
  // place of Qwen4, stays. A 48 GB card, which holds either beside the miner.
  it('keeps the model it fell back to when the miner joins', async () => {
    const tier = require('../src/shared/config').LLM.tiers[0];
    const big = { index: 0, name: 'NVIDIA RTX 6000 Ada Generation', usedMb: 0, totalMb: 49140 };
    const ctx = await bootWith([big], { version: '0.0.0-test', cards: { '0:1:0.0': [tier.name] } }, BUS);
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'llm' });
    await flush();
    // The next model down: Gemma.
    const fellBack = ctx.LlmManager.instances[0];
    expect(fellBack.start.mock.calls[0][0].alias).toBe(ctx.config.LLM.model.name);
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
    await flush(30);
    ctx.PearlEngine.instances[0].emit('event', { type: 'status', hashrate: '2.5' });
    await flush(30);
    expect(ctx.LlmManager.instances).toHaveLength(1);
    expect(fellBack.stop).not.toHaveBeenCalled();
    expect(ctx.sent('miner:log').map((l) => l.line).join('\n')).not.toContain('restarting the local LLM');
  });

  // Without bus ids the card is its number and name. Another card still
  // serving keeps the row free of the error, and the next START leaves the card
  // out of the plan rather than not starting at all.
  it('leaves a card out of a multi-card plan, and says nothing while another serves', async () => {
    const cards = [
      { index: 0, name: 'RTX 4080', usedMb: 1000, totalMb: 16000 },
      { index: 1, name: 'RTX 4080', usedMb: 2000, totalMb: 16000 },
    ];
    const ctx = await bootWith(cards, null);
    ctx.probe.findFreePort.mockImplementation((h, p) => Promise.resolve(p));
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    const [g0] = ctx.LlmManager.instances;
    g0.emit('ready', { baseUrl: g0.baseUrl });
    await flush();
    const g1 = ctx.LlmManager.instances[1];
    g1.emit('ready', { baseUrl: g1.baseUrl });
    await flush();

    giveUp(g0);
    await flush();
    const gemma = ctx.config.LLM.model.name;
    expect(ctx.read().cards).toEqual({ '0:RTX 4080': [gemma] });
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: true, error: null });

    ctx.emit('miner:stop');
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.sent('miner:log').map((l) => l.line)).toContain('local LLM starting on 1 GPU [1]');
    expect(ctx.LlmManager.instances[2].start).toHaveBeenCalledWith(expect.objectContaining({ mainGpu: 1 }));
  });

  // No nvidia-smi: one instance, on whatever card llama.cpp picks.
  it('remembers the card llama.cpp picked itself', async () => {
    const ctx = await bootWith([], null);
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    const llm = ctx.LlmManager.instances[0];
    llm.emit('ready', { baseUrl: llm.baseUrl });
    await flush();
    giveUp(llm);
    await flush();
    const gemma = ctx.config.LLM.model.name;
    expect(ctx.read().cards).toEqual({ auto: [gemma] });
    expect(ctx.sent('miner:log').map((l) => l.line)).toContain(gemma + ' kept losing the GPU. It won\'t be started'
      + ' there again until the app updates or you press START LLM on the Chat tab.');

    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.LlmManager.instances).toHaveLength(1);
    expect(ctx.sent('llm:status').pop()).toMatchObject({ error: ERROR });
  });
});

// rig01's RTX 4090 was planned the 27B IQ4_XS tier (since removed), which then never loaded:
// on Windows the Vulkan build's VRAM counts against system commit, and the box
// ran out. The app retried the same model and was left with no LLM. A model
// that fails to load now gives way to the next one down, ending at Gemma, and
// is not tried on that card again this session.
describe('a model that fails to load', () => {
  // 32 GB with 3.6 GB in use (a desktop, or the miner once it runs): Qwen4
  // both alone and beside the miner.
  const BUSY5090 = { index: 0, name: 'NVIDIA RTX 5090', usedMb: 3600, totalMb: 32607 };
  // 32 GB and empty: Qwen4 too, the one Qwen quant.
  const PRO = { index: 0, name: 'NVIDIA RTX PRO 4500 Blackwell', usedMb: 0, totalMb: 32623 };
  const BUS = { 0: '00000000:01:00.0' };

  async function bootWith(cards) {
    return boot({
      before: (c) => {
        c.probe.detectGpusVram.mockResolvedValue(cards);
        c.probe.detectPciBusIds.mockResolvedValue(BUS);
      },
    });
  }
  // What the manager sends when a model never loads: 'load-failed', then 'stopped'.
  function failLoad(llm, reason) {
    llm.emit('load-failed', { reason });
    llm.emit('stopped', 1);
  }
  const alias = (ctx, i) => ctx.LlmManager.instances[i].start.mock.calls[0][0].alias;
  const logs = (ctx) => ctx.sent('miner:log').map((l) => l.line);

  it('falls back to the next model down, says why once, and reports the LLM on', async () => {
    const ctx = await bootWith([BUSY5090]);
    const iq4 = ctx.config.LLM.tiers[0].name;
    const gemma = ctx.config.LLM.model.name;
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(alias(ctx, 0)).toBe(iq4);

    failLoad(ctx.LlmManager.instances[0], 'oom');
    await flush();
    expect(alias(ctx, 1)).toBe(gemma);
    const line = iq4 + ' didn\'t fit on this PC (out of memory while loading); using ' + gemma + ' instead';
    expect(logs(ctx).filter((l) => l === line)).toHaveLength(1);
    // The LLM-only START goes on: nothing ended it, and no error shows.
    expect(ctx.sent('miner:stopped')).toHaveLength(0);
    expect(ctx.sent('llm:status').pop()).toMatchObject({ model: gemma, error: null });

    const llm = ctx.LlmManager.instances[1];
    llm.emit('ready', { baseUrl: llm.baseUrl });
    await flush();
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: true, model: gemma, error: null });
  });

  it('beside the miner: mining carries on, and the board hears the next model down and that the LLM runs', async () => {
    const ctx = await bootWith([BUSY5090]);
    const gemma = ctx.config.LLM.model.name;
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
    await flush(30);
    const miner = ctx.PearlEngine.instances[0];
    miner.emit('event', { type: 'status', hashrate: '2.5' });
    await flush(30);
    expect(alias(ctx, 0)).toBe(ctx.config.LLM.tiers[0].name);
    failLoad(ctx.LlmManager.instances[0], 'oom');
    await flush(30);
    expect(alias(ctx, 1)).toBe(gemma);
    const llm = ctx.LlmManager.instances[1];
    llm.emit('ready', { baseUrl: llm.baseUrl });
    await flush();
    expect(miner.stop).not.toHaveBeenCalled();
    expect(ctx.PearlEngine.instances).toHaveLength(1);
    ctx.probe.postMinerReport.mockClear();
    ctx.interval(ctx.config.NETWORK.reportIntervalMs).fn();
    await flush();
    const payloads = ctx.probe.postMinerReport.mock.calls.map((c) => c[0]);
    expect(payloads.some((r) => r.llmModel === gemma && r.llm === 'on')).toBe(true);
  });

  it('walks down every tier, and stops at Gemma', async () => {
    // Only Qwen4 ships above Gemma, so a fixture tier with Qwen4's figures
    // sits between them to show the walk takes every step.
    const ctx = await boot({
      before: (c) => {
        c.config.LLM.tiers.push(Object.assign({}, c.config.LLM.tiers[0], {
          key: 'mid-fixture', name: 'Mid-Fixture', file: 'mid-fixture.gguf', parts: undefined,
        }));
        c.probe.detectGpusVram.mockResolvedValue([PRO]);
        c.probe.detectPciBusIds.mockResolvedValue(BUS);
      },
    });
    const [qwen4, mid] = ctx.config.LLM.tiers.map((m) => m.name);
    const gemma = ctx.config.LLM.model.name;
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(alias(ctx, 0)).toBe(qwen4);
    failLoad(ctx.LlmManager.instances[0], 'exited');
    await flush();
    expect(alias(ctx, 1)).toBe(mid);
    expect(logs(ctx)).toContain(qwen4 + ' didn\'t fit on this PC (it stopped before it was ready); using ' + mid + ' instead');
    failLoad(ctx.LlmManager.instances[1], 'exited');
    await flush();
    expect(alias(ctx, 2)).toBe(gemma);
    expect(logs(ctx)).toContain(mid + ' didn\'t fit on this PC (it stopped before it was ready); using ' + gemma + ' instead');
    // Nothing is smaller than Gemma: it fails as it always did.
    failLoad(ctx.LlmManager.instances[2], 'oom');
    await flush();
    expect(ctx.LlmManager.instances).toHaveLength(3);
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
  });

  it('remembers the failure for the session, so a later START goes straight to the next model down', async () => {
    const ctx = await bootWith([BUSY5090]);
    const iq4 = ctx.config.LLM.tiers[0].name;
    const gemma = ctx.config.LLM.model.name;
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    failLoad(ctx.LlmManager.instances[0], 'oom');
    await flush();
    ctx.emit('miner:stop');
    await flush();

    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.LlmManager.instances).toHaveLength(3);
    expect(alias(ctx, 2)).toBe(gemma);
    expect(logs(ctx)).toContain(iq4 + ' didn\'t fit on this PC earlier this session; using ' + gemma + ' instead');
  });

  it('leaves mining alone, and a failed fallback start leaves the miner running', async () => {
    const ctx = await bootWith([BUSY5090]);
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
    await flush(30);
    const miner = ctx.PearlEngine.instances[0];
    miner.emit('event', { type: 'status', hashrate: '2.5' });
    await flush(30);
    expect(alias(ctx, 0)).toBe(ctx.config.LLM.tiers[0].name);
    ctx.probe.detectGpusVram.mockRejectedValueOnce(new Error('nvidia-smi gone'));
    failLoad(ctx.LlmManager.instances[0], 'oom');
    await flush(30);
    expect(ctx.LlmManager.instances).toHaveLength(1);
    expect(miner.stop).not.toHaveBeenCalled();
    expect(ctx.sent('miner:stopped')).toHaveLength(0);
  });

  it('ends an LLM-only START whose fallback cannot start', async () => {
    const ctx = await bootWith([BUSY5090]);
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    ctx.probe.detectGpusVram.mockRejectedValueOnce(new Error('nvidia-smi gone'));
    failLoad(ctx.LlmManager.instances[0], 'oom');
    await flush();
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
  });

  it('a STOP while the fallback is starting ends nothing twice', async () => {
    const ctx = await bootWith([BUSY5090]);
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    failLoad(ctx.LlmManager.instances[0], 'oom');
    ctx.emit('miner:stop');
    await flush();
    expect(ctx.LlmManager.instances).toHaveLength(1);
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
  });
});

describe('sharing the local LLM on the network', () => {
  const ONE_CARD = [{ index: 0, name: 'RTX 4080', usedMb: 2000, totalMb: 16000 }];
  // settings.json with the switch on.
  const switchedOn = (c) => {
    c.fs.existsSync.mockImplementation((p) => p === SETTINGS_PATH);
    c.fs.readFileSync.mockReturnValue('{"shareLlm":true}');
  };

  it('opens the gate once a model answers, and closes it when the LLM stops', async () => {
    const ctx = await boot({ before: (c) => { switchedOn(c); c.probe.detectGpusVram.mockResolvedValue(ONE_CARD); } });
    const share = ctx.lanShare;
    // Before any model: nothing to forward to.
    expect(share.opts.upstreamUrl()).toBeFalsy();
    expect(share.opts.isLlmReady()).toBe(false);
    // ...and no fleet to tell about a request.
    expect(share.opts.track(8080, true)()).toBeUndefined();

    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(share.sync).not.toHaveBeenCalledWith(true, expect.anything());

    const llm = ctx.LlmManager.instances[0];
    llm.emit('ready', { baseUrl: llm.baseUrl });
    await flush();
    expect(share.sync).toHaveBeenLastCalledWith(true, { name: ctx.config.LLM.model.name, ctxSize: ctx.config.LLM.ctxSize });
    expect(share.opts.upstreamUrl()).toBe('http://127.0.0.1:8080');
    expect(share.opts.isLlmReady()).toBe(true);
    // A request through the gate reaches the fleet's tracker.
    expect(typeof share.opts.track(8080, true)).toBe('function');

    // llama-server dies on its own: the gate goes with it.
    share.sync.mockClear();
    llm.emit('stopped');
    await flush();
    expect(share.sync).toHaveBeenCalledWith(false, expect.anything());

    // And a user STOP closes it too.
    share.sync.mockClear();
    ctx.emit('miner:stop');
    expect(share.sync).toHaveBeenLastCalledWith(false, expect.anything());
  });

  it('keeps the gate shut while the switch is off', async () => {
    const ctx = await boot({ before: (c) => c.probe.detectGpusVram.mockResolvedValue(ONE_CARD) });
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    const llm = ctx.LlmManager.instances[0];
    llm.emit('ready', { baseUrl: llm.baseUrl });
    await flush();
    expect(ctx.lanShare.sync).toHaveBeenLastCalledWith(false, expect.anything());
    expect(ctx.lanShare.sync).not.toHaveBeenCalledWith(true, expect.anything());
  });

  it('opens the gate in front of an adopted llama-server', async () => {
    const ctx = await boot({ before: switchedOn });
    wireHealthOk(ctx);
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.LlmManager.instances).toHaveLength(0);
    expect(ctx.lanShare.sync).toHaveBeenLastCalledWith(true, expect.anything());
    expect(ctx.lanShare.opts.upstreamUrl()).toBe('http://127.0.0.1:8080');
  });

  it('saves the switch with no START running', async () => {
    const ctx = await boot();
    ctx.fs.writeFileSync.mockClear();
    ctx.emit('llm:share', true);
    expect(JSON.parse(ctx.fs.writeFileSync.mock.calls.pop()[1]).shareLlm).toBe(true);
    expect(ctx.lanShare.sync).toHaveBeenCalled();
  });

  it('applies the switch at once and saves it beside the other settings', async () => {
    const ctx = await boot({ before: (c) => c.probe.detectGpusVram.mockResolvedValue(ONE_CARD) });
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    const llm = ctx.LlmManager.instances[0];
    llm.emit('ready', { baseUrl: llm.baseUrl });
    await flush();

    ctx.fs.existsSync.mockImplementation((p) => p === SETTINGS_PATH);
    ctx.fs.readFileSync.mockReturnValue('{"address":"prl1x","mode":"llm"}');
    ctx.fs.writeFileSync.mockClear();
    ctx.emit('llm:share', true);
    const saved = JSON.parse(ctx.fs.writeFileSync.mock.calls.pop()[1]);
    expect(saved).toEqual({ address: 'prl1x', mode: 'llm', shareLlm: true });
    // It was saved, so the sync that follows reads it as on.
    ctx.fs.readFileSync.mockReturnValue(JSON.stringify(saved));
    ctx.emit('llm:share', true);
    expect(ctx.lanShare.sync).toHaveBeenLastCalledWith(true, expect.anything());

    // Anything but true is off.
    ctx.emit('llm:share', 'yes');
    expect(JSON.parse(ctx.fs.writeFileSync.mock.calls.pop()[1]).shareLlm).toBe(false);
  });

  it('tells the window when sharing starts, stops or fails, and logs what the gate says', async () => {
    const ctx = await boot();
    const share = ctx.lanShare;
    share.status.mockReturnValue({ urls: ['http://192.168.0.5:8000/v1'], error: null });
    share.opts.onChange();
    expect(ctx.sent('llm:status').pop()).toMatchObject({ lan: { urls: ['http://192.168.0.5:8000/v1'], error: null } });
    share.status.mockReturnValue(null);
    share.opts.onChange();
    expect(ctx.sent('llm:status').pop().lan).toBeNull();
    share.opts.log('sharing the local LLM on your network at http://192.168.0.5:8000/v1');
    expect(ctx.sent('miner:log').pop()).toEqual({ level: 'info', line: 'sharing the local LLM on your network at http://192.168.0.5:8000/v1' });
  });
});

describe('llama-server health probe', () => {
  // Each case wires one degenerate response; the probe must resolve false so
  // startLlm proceeds to the (failing) VRAM gate — proof it wasn't adopted.
  const cases = [
    ['a non-200 status', (cb) => { const res = healthRes(503); cb(res); }],
    ['an unrelated 200 body', (cb) => {
      const res = healthRes(200);
      cb(res);
      res.emit('data', '{"status":"definitely-not-ok"}');
      res.emit('end');
    }],
    ['an oversized body', (cb) => {
      const res = healthRes(200);
      cb(res);
      res.emit('data', 'x'.repeat(5000));
      res.emit('end');
    }],
    // The real stream after res.destroy(): no 'end', only 'close'. The probe
    // used to wait for 'end' and hang forever here.
    ['an oversized body that closes without ending', (cb) => {
      const res = healthRes(200);
      cb(res);
      res.emit('data', 'x'.repeat(5000));
      res.emit('close');
    }],
    ['a response stream error', (cb) => {
      const res = healthRes(200);
      cb(res);
      res.emit('error', new Error('reset'));
    }],
    ['a request timeout', (cb, req) => {
      req._onTimeout();
      req.emit('error', new Error('destroyed'));
    }],
  ];

  cases.forEach(([name, respond]) => {
    it(`treats ${name} as "no server running"`, async () => {
      const ctx = await boot();
      ctx.probe.detectGpusVram.mockResolvedValue([{ index: 0, name: 'gpu', usedMb: 0, totalMb: 4000 }]);
      wireHealth(ctx, respond);
      ctx.emit('miner:start', { mode: 'llm' });
      await flush();
      // fell through to the VRAM gate → nothing adopted, session ended
      expect(ctx.sent('miner:stopped')).toHaveLength(1);
      expect(ctx.sent('miner:log').map((l) => l.line).join('\n')).not.toContain('reusing it');
    });
  });

  it('treats an unparseable health URL as "no server running"', async () => {
    const ctx = await boot({
      before: (c) => { c.config.LLM.host = 'bad host'; },
    });
    ctx.probe.detectGpusVram.mockResolvedValue([{ index: 0, name: 'gpu', usedMb: 0, totalMb: 4000 }]);
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.http.get).not.toHaveBeenCalled();
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
  });
});

// ── in-app chat ──────────────────────────────────────────────────────────────

describe('in-app chat', () => {
  function deferred() {
    let resolve, reject;
    const p = new Promise((a, b) => { resolve = a; reject = b; });
    return { p, resolve, reject };
  }

  it('reports an error when the LLM is not running', async () => {
    const ctx = loadMain();
    ctx.electron._fireReady();
    await flush();
    ctx.emit('llm:chat', [{ role: 'user', content: 'hi' }]);
    expect(ctx.sent('llm:chat:error')).toEqual([{ message: 'the local LLM is not running' }]);
  });

  it('streams grounded turns, supersedes stale ones, and cancels on LLM stop', async () => {
    const ctx = await boot({
      before: (c) => { c.probe.detectVram.mockResolvedValue({ totalMb: 24000, usedMb: 2000 }); },
    });
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    const llm = ctx.LlmManager.instances[0];
    llm.emit('ready', { baseUrl: llm.baseUrl });
    await flush();
    ctx.io.streamChatCompletion.mockClear();

    // turn A: null messages still get the grounding system prompt
    const a = deferred();
    ctx.io.streamChatCompletion.mockReturnValueOnce({ done: a.p, cancel: jest.fn() });
    ctx.emit('llm:chat', null);
    const [baseA, bodyA, onDeltaA] = ctx.io.streamChatCompletion.mock.calls[0];
    expect(baseA).toBe('http://127.0.0.1:8080');
    expect(bodyA.messages).toHaveLength(1);
    expect(bodyA.messages[0].role).toBe('system');
    expect(bodyA.messages[0].content).toContain('LLMJob');
    onDeltaA('hel');
    onDeltaA('lo');
    expect(ctx.sent('llm:chat:delta')).toEqual([{ text: 'hel' }, { text: 'lo' }]);
    a.resolve();
    await flush();
    expect(ctx.sent('llm:chat:done')).toHaveLength(1);

    // turn B fails outright
    const b = deferred();
    ctx.io.streamChatCompletion.mockReturnValueOnce({ done: b.p, cancel: jest.fn() });
    ctx.emit('llm:chat', [{ role: 'user', content: 'q' }]);
    expect(ctx.io.streamChatCompletion.mock.calls[1][1].messages).toHaveLength(2);
    b.reject(new Error('model crashed'));
    await flush();
    expect(ctx.sent('llm:chat:error')).toEqual([{ message: 'model crashed' }]);

    // turn C is superseded by turn D; C's late rejection must not clear D
    const c = deferred();
    const cancelC = jest.fn();
    ctx.io.streamChatCompletion.mockReturnValueOnce({ done: c.p, cancel: cancelC });
    ctx.emit('llm:chat', [{ role: 'user', content: 'old' }]);
    const d = deferred();
    const cancelD = jest.fn();
    ctx.io.streamChatCompletion.mockReturnValueOnce({ done: d.p, cancel: cancelD });
    ctx.emit('llm:chat', [{ role: 'user', content: 'new' }]);
    expect(cancelC).toHaveBeenCalledWith('superseded by a new message');
    // C's late completion must not clear D's live stream
    c.resolve();
    await flush();
    expect(ctx.sent('llm:chat:done')).toHaveLength(2);

    // the LLM stopping cancels the in-flight turn D
    llm.emit('stopped');
    expect(cancelD).toHaveBeenCalledWith('the local LLM stopped');
    d.reject(new Error('stream closed'));
    await flush();
    expect(ctx.sent('llm:chat:error').map((e) => e.message)).toContain('stream closed');
  });
});

// ── node linking ─────────────────────────────────────────────────────────────

describe('node linking', () => {
  it('node:status is renderer-safe for missing, linked, and userless nodes', async () => {
    const ctx = loadMain();
    expect(await ctx.invoke('node:status')).toEqual({ connected: false, nodeId: null, name: null, user: null });
    ctx.nodeStore.loadNode.mockReturnValue(fakeNode({ connected: true, name: 'rig', user: 'alice' }));
    expect(await ctx.invoke('node:status')).toEqual({ connected: true, nodeId: 'abc123', name: 'rig', user: 'alice' });
    ctx.nodeStore.loadNode.mockReturnValue(fakeNode({ connected: false, name: 'rig' }));
    expect(await ctx.invoke('node:status')).toEqual({ connected: false, nodeId: 'abc123', name: 'rig', user: null });
  });

  it('node:connect rejects an empty token before any network call', async () => {
    const ctx = loadMain();
    expect(await ctx.invoke('node:connect', undefined)).toEqual({ error: 'Enter your pairing token first.' });
    expect(await ctx.invoke('node:connect', { token: '   ' })).toEqual({ error: 'Enter your pairing token first.' });
    expect(ctx.io.postJson).not.toHaveBeenCalled();
  });

  it('node:connect surfaces network failures and server rejections', async () => {
    const ctx = loadMain({
      before: (c) => { c.nodeStore.getOrCreateNode.mockReturnValue(fakeNode()); },
    });
    ctx.io.postJson.mockRejectedValueOnce(new Error('ECONNREFUSED'));
    expect(await ctx.invoke('node:connect', { token: 'tok' }))
      .toEqual({ error: 'Could not reach LLMJob — check your connection.' });

    ctx.io.postJson.mockResolvedValueOnce({ status: 401, data: { error: 'bad token' } });
    expect(await ctx.invoke('node:connect', { token: 'tok' })).toEqual({ error: 'bad token' });

    ctx.io.postJson.mockResolvedValueOnce({ status: 500, data: null });
    expect(await ctx.invoke('node:connect', { token: 'tok' })).toEqual({ error: 'Link failed (HTTP 500).' });
    expect(ctx.nodeStore.saveNode).not.toHaveBeenCalled();
  });

  // The server decides which id a machine is enrolled under and can answer with
  // one this end did not compute — a machine whose old narrow id turns out to be
  // taken by someone else's key is enrolled on the wide one instead. Keeping the
  // local id left it signing every later call as a row that does not exist.
  it('adopts a node id the server reassigns on register, and persists it', async () => {
    // Unlinked, so serving arms via the self-register path (/api/nodes/register).
    const node = fakeNode({ nodeId: '5840fc', connected: false });
    const ctx = await boot({
      before: (c) => {
        c.nodeStore.getOrCreateNode.mockReturnValue(node);
        c.nodeStore.loadNode.mockReturnValue(node);
        c.probe.detectGpusVram.mockResolvedValue([{ index: 0, name: 'RTX 4090', usedMb: 2000, totalMb: 24000 }]);
      },
    });
    ctx.io.postJson.mockResolvedValue({ status: 200, data: { nodeId: 'a1b2c3d4e5f60789' } });

    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    ctx.LlmManager.instances[0].emit('ready', { baseUrl: 'http://127.0.0.1:8080' });
    await flush();

    expect(node.nodeId).toBe('a1b2c3d4e5f60789');
    expect(ctx.nodeStore.saveNode).toHaveBeenCalledWith(
      expect.objectContaining({ nodeId: 'a1b2c3d4e5f60789' })
    );
    expect(ctx.sent('miner:log').map((l) => l.line).join('\n'))
      .toContain('node id updated by the network to a1b2c3d4e5f60789');
  });

  // The server now REFUSES a registration whose node id is held by a different
  // key (a fingerprint collision) rather than reporting a false success. That
  // arrives as a non-200 and must be reported, with the local identity untouched.
  it('reports a refused registration and leaves the node id alone', async () => {
    const node = fakeNode({ nodeId: '5840fc', connected: false });
    const ctx = await boot({
      before: (c) => {
        c.nodeStore.getOrCreateNode.mockReturnValue(node);
        c.nodeStore.loadNode.mockReturnValue(node);
        c.probe.detectGpusVram.mockResolvedValue([{ index: 0, name: 'RTX 4090', usedMb: 2000, totalMb: 24000 }]);
      },
    });
    ctx.io.postJson.mockResolvedValue({ status: 400, data: { error: 'Node key mismatch' } });

    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    ctx.LlmManager.instances[0].emit('ready', { baseUrl: 'http://127.0.0.1:8080' });
    await flush();

    expect(ctx.sent('miner:log').map((l) => l.line).join('\n'))
      .toContain('could not register with the network');
    expect(node.nodeId).toBe('5840fc');
    expect(ctx.nodeStore.saveNode).not.toHaveBeenCalled();
  });

  // A register that failed was the only one this run tried, so a server that
  // was down at that moment left the node polling for jobs it could never get.
  it('retries a failed registration with the next ping, and logs the failure once', async () => {
    const node = fakeNode({ connected: false });
    const ctx = await boot({
      before: (c) => {
        c.nodeStore.getOrCreateNode.mockReturnValue(node);
        c.nodeStore.loadNode.mockReturnValue(node);
        c.probe.detectGpusVram.mockResolvedValue([{ index: 0, name: 'RTX 4090', usedMb: 2000, totalMb: 24000 }]);
      },
    });
    ctx.io.postJson.mockRejectedValue(new Error('offline'));

    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    ctx.LlmManager.instances[0].emit('ready', { baseUrl: 'http://127.0.0.1:8080' });
    await flush();
    const registers = () => ctx.io.postJson.mock.calls.filter((c) => c[0].endsWith('/api/nodes/register'));
    const tried = registers().length;
    expect(tried).toBeGreaterThan(0);
    const lines = () => ctx.sent('miner:log').map((l) => l.line).join('\n');
    expect(lines().match(/could not register with the network/g)).toHaveLength(1);

    ctx.io.postJson.mockResolvedValue({ status: 200, data: {} });
    await ctx.interval(ctx.config.NODE.pingIntervalMs).fn();
    expect(registers()).toHaveLength(tried + 1);
    expect(lines()).toContain('serving public jobs as an unlinked node (abc123)');
    expect(lines().match(/could not register with the network/g)).toHaveLength(1);
  });

  // `connect --server` in the CLI stores a server in the node.json both shells
  // share. The GUI registered and polled there, but pinged and joined the
  // default, so the node showed offline on the server it served.
  it('pings and joins at the server node.json names', async () => {
    const node = fakeNode({ serverUrl: 'https://custom.example' });
    const ctx = await boot({
      before: (c) => { c.nodeStore.getOrCreateNode.mockReturnValue(node); },
    });
    ctx.io.postJson.mockResolvedValueOnce({ status: 201, data: { user: 'alice' } });
    await ctx.invoke('node:connect', { token: 'tok' });
    expect(ctx.io.postJson.mock.calls[0][0]).toBe('https://custom.example/api/nodes/join');

    ctx.nodeStore.loadNode.mockReturnValue(fakeNode({ connected: true, serverUrl: 'https://custom.example' }));
    ctx.io.postJson.mockClear();
    await ctx.interval(ctx.config.NODE.pingIntervalMs).fn();
    expect(ctx.io.postJson.mock.calls[0][0]).toBe('https://custom.example/api/nodes/ping');
  });

  // The ping runs from a timer. Signing outside its try made a corrupt key in
  // node.json an unhandled rejection there.
  it('a corrupt key in node.json cannot break a ping', async () => {
    const ctx = await boot({
      before: (c) => { c.nodeStore.getOrCreateNode.mockReturnValue(fakeNode()); },
    });
    ctx.io.postJson.mockResolvedValueOnce({ status: 201, data: {} });
    await ctx.invoke('node:connect', { token: 'tok' });
    ctx.nodeStore.loadNode.mockReturnValue(fakeNode({ connected: true, secretKey: 'not-a-key' }));
    ctx.io.postJson.mockClear();
    await expect(ctx.interval(ctx.config.NODE.pingIntervalMs).fn()).resolves.toBeUndefined();
    expect(ctx.io.postJson).not.toHaveBeenCalled();
  });

  it('node:connect adopts the id the server reports', async () => {
    const ctx = await boot({
      before: (c) => { c.nodeStore.getOrCreateNode.mockReturnValue(fakeNode({ nodeId: '5840fc' })); },
    });
    ctx.io.postJson.mockResolvedValueOnce({ status: 201, data: { user: 'alice', nodeId: 'a1b2c3d4e5f60789' } });
    await ctx.invoke('node:connect', { token: 'tok', name: 'myrig' });
    expect(ctx.nodeStore.saveNode).toHaveBeenCalledWith(
      expect.objectContaining({ nodeId: 'a1b2c3d4e5f60789', connected: true })
    );
  });

  it('node:connect links the node, starts pinging, and node:disconnect undoes it', async () => {
    const ctx = await boot({
      before: (c) => { c.nodeStore.getOrCreateNode.mockReturnValue(fakeNode()); },
    });
    ctx.io.postJson.mockResolvedValueOnce({ status: 201, data: { user: 'alice' } });
    const res = await ctx.invoke('node:connect', { token: ' tok ', name: '  myrig  ' });
    expect(res).toEqual({ success: true, nodeId: 'abc123', name: 'myrig', user: 'alice' });
    const joinBody = ctx.io.postJson.mock.calls[0][1];
    expect(joinBody).toMatchObject({ token: 'tok', nodeId: 'abc123', name: 'myrig', publicKey: KEYS.publicKey });
    expect(ctx.nodeStore.saveNode).toHaveBeenCalledWith(expect.objectContaining({
      connected: true, name: 'myrig', user: 'alice', linkedAt: expect.any(String),
    }));
    expect(ctx.sent('node:status').pop()).toMatchObject({ connected: false }); // loadNode mock still says unlinked

    // the immediate ping + interval
    ctx.nodeStore.loadNode.mockReturnValue(fakeNode({ connected: true, name: 'myrig' }));
    const pinger = ctx.interval(ctx.config.NODE.pingIntervalMs);
    expect(pinger).toBeTruthy();
    expect(pinger.unref).toHaveBeenCalled();
    ctx.probe.detectVram.mockResolvedValueOnce({ totalMb: 24000, usedMb: 2000 });
    pinger.fn();
    await flush();
    const pingBody = ctx.io.postJson.mock.calls.pop()[1];
    expect(pingBody).toMatchObject({ nodeId: 'abc123', vramTotal: 24000, vramUsed: 2000, name: 'myrig' });
    expect(pingBody.signature).toEqual(expect.any(String));

    // a ping survives probe failures and server unreachability
    ctx.probe.detectVram.mockRejectedValueOnce(new Error('no nvidia-smi'));
    ctx.io.postJson.mockRejectedValueOnce(new Error('offline'));
    pinger.fn();
    await flush();

    // an unlinked node makes the ping a silent no-op
    ctx.io.postJson.mockClear();
    ctx.nodeStore.loadNode.mockReturnValue(null);
    pinger.fn();
    await flush();
    expect(ctx.io.postJson).not.toHaveBeenCalled();

    // disconnect flips the stored flag and stops the pinger
    ctx.nodeStore.loadNode.mockReturnValue(fakeNode({ connected: true, name: 'myrig' }));
    expect(await ctx.invoke('node:disconnect')).toEqual({ ok: true });
    expect(ctx.nodeStore.saveNode).toHaveBeenCalledWith(expect.objectContaining({ connected: false }));
    expect(global.clearInterval).toHaveBeenCalledWith(pinger);
  });

  it('node:connect falls back to the stored name and node:disconnect tolerates a missing node', async () => {
    const ctx = loadMain({
      before: (c) => { c.nodeStore.getOrCreateNode.mockReturnValue(fakeNode({ name: 'stored' })); },
    });
    ctx.io.postJson.mockResolvedValueOnce({ status: 200, data: {} });
    const res = await ctx.invoke('node:connect', { token: 'tok' });
    expect(res).toEqual({ success: true, nodeId: 'abc123', name: 'stored', user: null });

    ctx.nodeStore.saveNode.mockClear();
    ctx.nodeStore.loadNode.mockReturnValue(null);
    expect(await ctx.invoke('node:disconnect')).toEqual({ ok: true });
    expect(ctx.nodeStore.saveNode).not.toHaveBeenCalled();
  });

  it('node:dashboard opens the dashboard URL', () => {
    const ctx = loadMain();
    ctx.emit('node:dashboard');
    expect(ctx.electron.shell.openExternal).toHaveBeenCalledWith(ctx.config.NODE.dashboardUrl);
  });

  it('a worker rename in Settings propagates to the linked node on start', async () => {
    const ctx = await boot({
      before: (c) => { c.nodeStore.loadNode.mockReturnValue(fakeNode({ connected: true, name: 'old' })); },
    });
    ctx.emit('miner:start', { address: 'bad', mode: 'mining', worker: 'renamed' });
    await flush();
    expect(ctx.nodeStore.saveNode).toHaveBeenCalledWith(expect.objectContaining({ name: 'renamed' }));
    expect(ctx.io.postJson).toHaveBeenCalledWith(
      ctx.config.NODE.serverUrl + '/api/nodes/ping', expect.any(Object), 15000);

    // unchanged name → no rewrite; missing worker → no rewrite; unlinked → no rewrite
    ctx.nodeStore.saveNode.mockClear();
    ctx.nodeStore.loadNode.mockReturnValue(fakeNode({ connected: true, name: 'renamed' }));
    ctx.emit('miner:start', { address: 'bad', mode: 'mining', worker: 'renamed' });
    await flush();
    ctx.emit('miner:start', { address: 'bad', mode: 'mining' });
    await flush();
    ctx.nodeStore.loadNode.mockReturnValue(fakeNode({ connected: false, name: 'other' }));
    ctx.emit('miner:start', { address: 'bad', mode: 'mining', worker: 'zzz' });
    await flush();
    expect(ctx.nodeStore.saveNode).not.toHaveBeenCalled();
  });
});

describe('the mining engine', () => {
  // There is one engine now. alpha-miner and AlphaPool are gone: the miner is
  // this process, the GPU work is a linked N-API addon, and the pool is
  // HeroMiners. So there is no binary to download, no version to select, no
  // driver floor to clear and nothing to spawn.
  it('starts our own core, with no binary to resolve first', async () => {
    const ctx = await boot();
    ctx.PearlEngine.instances.length = 0;
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    expect(ctx.PearlEngine.instances).toHaveLength(1);
    const e = ctx.PearlEngine.instances[0];
    expect(e.start).toHaveBeenCalled();
    // Nothing was downloaded and nothing was spawned to get here.
    expect(ctx.io.downloadFile).not.toHaveBeenCalled();
    expect(ctx.cp.spawn).not.toHaveBeenCalled();
  });

  // main.js resolves the endpoint from the region, exactly as before; the
  // engine is not asked to do it again.
  it('hands the resolved HeroMiners endpoint to the engine', async () => {
    const ctx = await boot();
    ctx.PearlEngine.instances.length = 0;
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    expect(ctx.PearlEngine.instances[0].settings.endpoint)
      .toBe('us.pearl.herominers.com:1200');
  });

  // net.connect takes the PORT first and PearlMiner hands over host first, so
  // the adapter flips them. Backwards, this fails to connect with an error that
  // names neither side.
  it('the injected connect passes host and port to net in the right order', async () => {
    const ctx = await boot();
    ctx.PearlEngine.instances.length = 0;
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    // AFTER boot: it resets the module registry, so a handle taken earlier
    // belongs to a mock instance main.js never saw.
    const net = require('net');
    net.connect.mockClear();
    ctx.PearlEngine.instances[0].opts.connect('pool.example', 1200);
    expect(net.connect).toHaveBeenCalledWith({ port: 1200, host: 'pool.example', lookup: expect.any(Function) });
  });

  // The GPU keeps working on its last job while the pool connection is being
  // reopened, but the pool gets nothing, so neither should the board.
  it('reports no hashrate to the board while the pool is not connected', async () => {
    const ctx = await boot();
    ctx.PearlEngine.instances.length = 0;
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    const miner = ctx.PearlEngine.instances[0];
    miner.emit('event', { type: 'status', hashrate: 120 });
    const reporter = ctx.interval(ctx.config.NETWORK.reportIntervalMs);

    ctx.probe.postMinerReport.mockClear();
    reporter.fn();
    await flush();
    expect(ctx.probe.postMinerReport.mock.calls.map((c) => c[0].hashrate)).toEqual([120]);
    // No CPU miner on this START: its hashrate is unknown (null), not 0.
    expect(ctx.probe.postMinerReport.mock.calls[0][0].xmrHashrate).toBeNull();

    miner.poolConnected.mockReturnValue(false);
    ctx.probe.postMinerReport.mockClear();
    reporter.fn();
    await flush();
    expect(ctx.probe.postMinerReport.mock.calls.map((c) => c[0].hashrate)).toEqual([0]);
  });

  // A failed system lookup falls back (shared/poolLookup); the app says which
  // address it used, and once the pool takes the login there, keeps the address
  // beside the node identity for next time. One lookup serves every start.
  it('finds the pool by a fallback when the system lookup fails, and says so', async () => {
    const ctx = await boot();
    ctx.PearlEngine.instances.length = 0;
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    const net = require('net');
    const dns = require('dns');
    net.connect.mockClear();
    ctx.PearlEngine.instances[0].opts.connect('pool.example', 1200);
    const { lookup } = net.connect.mock.calls[0][0];

    const fail = jest.spyOn(dns, 'lookup').mockImplementation((h, o, cb) => cb(Object.assign(new Error('no data'), { code: 'ENOENT' })));
    const resolver = jest.spyOn(dns.promises, 'Resolver').mockImplementation(() => ({
      setServers: jest.fn(),
      resolve4: jest.fn(() => Promise.resolve(['203.0.113.7'])),
    }));
    try {
      const got = await new Promise((resolve) => lookup('pool.example', {}, (err, address) => resolve({ err, address })));
      expect(got).toEqual({ err: null, address: '203.0.113.7' });
      expect(ctx.sent('miner:log')).toContainEqual({
        level: 'warn',
        line: 'could not look up pool.example (ENOENT); using 203.0.113.7 from DNS',
      });
      const cacheFile = path.join('/tmp/store', 'pool-addresses.json');
      expect(ctx.fs.writeFileSync).not.toHaveBeenCalledWith(cacheFile, expect.any(String));
      ctx.PearlEngine.instances[0].emit('authorized', { host: 'pool.example', address: '203.0.113.7', family: 'IPv4' });
      expect(JSON.parse(ctx.fs.writeFileSync.mock.calls.find((c) => c[0] === cacheFile)[1]))
        .toEqual({ 'pool.example': [{ address: '203.0.113.7', family: 4 }] });
    } finally {
      fail.mockRestore();
      resolver.mockRestore();
    }

    // The next start reuses the same lookup and its saved addresses.
    ctx.emit('miner:stop');
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    net.connect.mockClear();
    ctx.PearlEngine.instances[1].opts.connect('pool.example', 1200);
    expect(net.connect.mock.calls[0][0].lookup).toBe(lookup);
  });

  // Loading the addon is the one thing here that runs before the try/catch
  // around start(): a pearl_core.node that is present but throws on load would
  // otherwise take the whole main process with it.
  it('an addon that throws while loading is reported, not fatal', async () => {
    const ctx = await boot();
    const pearlCore = require('../src/main/pearlCore');
    pearlCore.coreFactory.mockImplementationOnce(() => { throw new Error('bad addon'); });
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    expect(ctx.sent('miner:log').some((l) => /start failed: bad addon/.test(l.line))).toBe(true);
  });

  // An engine error with no message would otherwise read "could not start
  // mining: undefined".
  it('an error carrying no message still says something useful', async () => {
    const ctx = await boot();
    ctx.PearlEngine.instances.length = 0;
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    ctx.PearlEngine.instances[0].emit('error', {});
    expect(ctx.sent('miner:log').some((l) => /the Pearl core did not initialise/.test(l.line)))
      .toBe(true);
  });

  // A throwing start is reported like any other launch failure rather than
  // taking the main process down.
  it('a failed start is reported, not thrown', async () => {
    const ctx = await boot();
    ctx.PearlEngine.instances.length = 0;
    ctx.PearlEngine.startError = new Error('no core');
    try {
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      expect(ctx.PearlEngine.instances).toHaveLength(1);
      expect(ctx.sent('miner:log').some((l) => /could not start mining/.test(l.line))).toBe(true);
    } finally {
      ctx.PearlEngine.startError = null;
    }
  });
});

// Right after a restart the GPU driver can still be coming up when mining starts at login (Jesster's RX 9070 XT,
// 9 Dec): a START that finds no card tries again in 30 s, up to 10 times in the app's first 10 minutes.
describe('a START that finds no card while the driver is still starting', () => {
  const NO_CARD = 'no CUDA device found — is an NVIDIA driver installed?';
  function laterCalls(spy) {
    return spy.mock.calls.filter((c) => c[1] === 30000).map((c) => c[0]);
  }

  it('tries again until a card answers, then mines', async () => {
    const ctx = await boot();
    const timers = jest.spyOn(global, 'setTimeout');
    try {
      ctx.PearlEngine.instances.length = 0;
      ctx.PearlEngine.startError = new Error(NO_CARD);
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      const lines = () => ctx.sent('miner:log').map((l) => l.line);
      expect(lines().filter((l) => /no GPU answered yet/.test(l))).toEqual([
        'no GPU answered yet (' + NO_CARD + '). This happens while the driver is still starting after a restart or'
          + ' an update; trying again in 30 s (1 of 10)',
      ]);
      expect(lines().some((l) => /could not start mining/.test(l))).toBe(false);
      ctx.PearlEngine.startError = null;
      laterCalls(timers).forEach((f) => f());
      await flush();
      expect(ctx.PearlEngine.instances).toHaveLength(2);
      expect(ctx.PearlEngine.instances[1].start).toHaveBeenCalled();
    } finally {
      ctx.PearlEngine.startError = null;
      timers.mockRestore();
    }
  });

  it('reports the failure after ten tries, or once the app has been up ten minutes', async () => {
    const ctx = await boot();
    const timers = jest.spyOn(global, 'setTimeout');
    try {
      ctx.PearlEngine.startError = new Error(NO_CARD);
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      for (let i = 0; i < 10; i++) {
        const next = laterCalls(timers).pop();
        timers.mockClear();
        next();
        await flush();
      }
      const lines = ctx.sent('miner:log').map((l) => l.line);
      expect(lines.filter((l) => /no GPU answered yet/.test(l))).toHaveLength(10);
      expect(lines.filter((l) => /could not start mining: no CUDA device found/.test(l))).toHaveLength(1);
    } finally {
      ctx.PearlEngine.startError = null;
      timers.mockRestore();
    }
  });

  it('does not wait once the app has been up for ten minutes', async () => {
    const ctx = await boot();
    const up = jest.spyOn(process, 'uptime').mockReturnValue(601);
    try {
      ctx.PearlEngine.startError = new Error(NO_CARD);
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      const lines = ctx.sent('miner:log').map((l) => l.line);
      expect(lines.some((l) => /no GPU answered yet/.test(l))).toBe(false);
      expect(lines.some((l) => /could not start mining: no CUDA device found/.test(l))).toBe(true);
    } finally {
      ctx.PearlEngine.startError = null;
      up.mockRestore();
    }
  });

  it('a START that throws something with no message is reported as before', async () => {
    const ctx = await boot();
    ctx.PearlEngine.startError = {};
    try {
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      const lines = ctx.sent('miner:log').map((l) => l.line);
      expect(lines.some((l) => /no GPU answered yet/.test(l))).toBe(false);
      expect(lines).toContain('could not start mining: the Pearl core did not initialise');
    } finally {
      ctx.PearlEngine.startError = null;
    }
  });

  it('a STOP in the meantime wins: no start after it', async () => {
    const ctx = await boot();
    const timers = jest.spyOn(global, 'setTimeout');
    try {
      ctx.PearlEngine.instances.length = 0;
      ctx.PearlEngine.startError = new Error(NO_CARD);
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
      await flush();
      ctx.PearlEngine.startError = null;
      ctx.emit('miner:stop');
      await flush();
      laterCalls(timers).forEach((f) => f());
      await flush();
      expect(ctx.PearlEngine.instances).toHaveLength(1);
    } finally {
      ctx.PearlEngine.startError = null;
      timers.mockRestore();
    }
  });
});

// ── tray, start with the computer, idle-only mining ───────────────────────────

const os = require('os');
const PREFS_PATH = path.join('/tmp/userData', 'preferences.json');

// Saved preferences, read the way main.js reads them: preferences.json exists
// and holds `saved`; every other file reads as missing.
function withPrefs(saved) {
  return (ctx) => {
    ctx.fs.existsSync.mockImplementation((p) => p === PREFS_PATH);
    ctx.fs.readFileSync.mockImplementation((p) => (p === PREFS_PATH ? JSON.stringify(saved) : '{}'));
  };
}

// What main.js last wrote to preferences.json.
function savedPrefs(ctx) {
  const writes = ctx.fs.writeFileSync.mock.calls.filter((c) => c[0] === PREFS_PATH);
  return writes.length ? JSON.parse(writes[writes.length - 1][1]) : null;
}

function closeEvent() {
  return { preventDefault: jest.fn() };
}

describe('the tray and closing the window', () => {
  it('puts an icon in the tray that opens the window and quits the app', async () => {
    const ctx = await boot();
    const tray = ctx.electron._trays[0];
    expect(ctx.electron.Tray).toHaveBeenCalledTimes(1);
    expect(tray.setToolTip).toHaveBeenCalledWith('LLMJob Earn');
    const template = ctx.electron.Menu.buildFromTemplate.mock.calls
      .map((c) => c[0]).find((t) => t.some((i) => i.label === 'Quit'));
    expect(template.map((i) => i.label || i.type)).toEqual(['Open LLMJob Earn', 'separator', 'Quit']);

    const w = ctx.win();
    template[0].click();
    expect(w.show).toHaveBeenCalled();
    expect(w.focus).toHaveBeenCalled();
    tray._events.click();
    expect(w.show).toHaveBeenCalledTimes(2);

    template[2].click();
    expect(ctx.electron.app.quit).toHaveBeenCalled();
    // A real quit: the window closes instead of hiding.
    const e = closeEvent();
    w._events.close(e);
    expect(e.preventDefault).not.toHaveBeenCalled();
  });

  it('closing the window hides it to the tray, and says so the first time only', async () => {
    const ctx = await boot();
    const w = ctx.win();
    const e = closeEvent();
    w._events.close(e);
    expect(e.preventDefault).toHaveBeenCalled();
    expect(w.hide).toHaveBeenCalledTimes(1);
    expect(ctx.electron.Notification).toHaveBeenCalledTimes(1);
    expect(ctx.electron.Notification.mock.calls[0][0].title).toBe('LLMJob Earn is still running');
    // Marked shown once the desktop shows it.
    expect(savedPrefs(ctx)).toBeNull();
    ctx.electron.Notification.mock.results[0].value._events.show();
    expect(savedPrefs(ctx).trayHintShown).toBe(true);

    w._events.close(closeEvent());
    expect(w.hide).toHaveBeenCalledTimes(2);
    expect(ctx.electron.Notification).toHaveBeenCalledTimes(1);
  });

  it('skips the notice where the desktop has no notifications, and does not try again', async () => {
    const ctx = await boot({ before: (c) => c.electron.Notification.isSupported.mockReturnValue(false) });
    ctx.win()._events.close(closeEvent());
    expect(ctx.win().hide).toHaveBeenCalled();
    expect(ctx.electron.Notification).not.toHaveBeenCalled();
    expect(savedPrefs(ctx).trayHintShown).toBe(true);
  });

  it('closing quits as before when the tray is switched off in Settings', async () => {
    const ctx = await boot({ before: withPrefs({ closeToTray: false }) });
    const e = closeEvent();
    ctx.win()._events.close(e);
    expect(e.preventDefault).not.toHaveBeenCalled();
    expect(ctx.win().hide).not.toHaveBeenCalled();
  });

  // Some Linux desktops have no tray. Hiding the window there would leave no
  // way back to it, so closing quits.
  it('closing quits when no tray icon could be made', async () => {
    const ctx = await boot({
      before: (c) => c.electron.Tray.mockImplementation(() => { throw new Error('no tray'); }),
    });
    const e = closeEvent();
    ctx.win()._events.close(e);
    expect(e.preventDefault).not.toHaveBeenCalled();
  });

  it('lets the window close on every real quit: quit, log-off, shutdown', async () => {
    const quits = [
      (ctx) => ctx.electron._appEvents['before-quit'](),
      (ctx) => ctx.win()._events['session-end'](),
      (ctx) => ctx.electron.powerMonitor._events.shutdown(),
    ];
    for (const quit of quits) {
      const ctx = await boot();
      quit(ctx);
      const e = closeEvent();
      ctx.win()._events.close(e);
      expect(e.preventDefault).not.toHaveBeenCalled();
    }
  });

  // Opening the app again while it runs brings this window back rather than
  // starting a second miner on the same cards.
  it('a second launch shows the window, restoring or recreating it', async () => {
    const ctx = await boot();
    const w = ctx.win();
    w.isMinimized.mockReturnValue(true);
    ctx.electron._appEvents['second-instance']();
    expect(w.restore).toHaveBeenCalled();
    expect(w.show).toHaveBeenCalled();

    w.isDestroyed.mockReturnValue(true);
    ctx.electron._appEvents['second-instance']();
    expect(ctx.electron.BrowserWindow).toHaveBeenCalledTimes(2);
  });

  it('a second copy quits at once without a window or a tray', async () => {
    const ctx = await boot({
      before: (c) => c.electron.app.requestSingleInstanceLock.mockReturnValue(false),
    });
    expect(ctx.electron.app.quit).toHaveBeenCalled();
    expect(ctx.electron.BrowserWindow).not.toHaveBeenCalled();
    expect(ctx.electron.Tray).not.toHaveBeenCalled();
  });
});

describe('starting with the computer', () => {
  const ENV_KEYS = ['APPIMAGE', 'XDG_CONFIG_HOME'];
  let savedEnv;
  beforeEach(() => { savedEnv = ENV_KEYS.map((k) => [k, process.env[k]]); });
  afterEach(() => {
    for (const [k, v] of savedEnv) {
      if (v === undefined) delete process.env[k];
      else process.env[k] = v;
    }
  });

  it('reports the defaults, and an empty change leaves them alone', async () => {
    const ctx = await boot();
    const defaults = { closeToTray: true, runAtStartup: false, mineWhenIdle: false, trayHintShown: false };
    expect(await ctx.invoke('prefs:get')).toEqual(defaults);
    expect(await ctx.invoke('prefs:set')).toEqual(defaults);
  });

  it('on Windows, sets a login item that starts the app hidden', async () => {
    const ctx = await boot({ platform: 'win32', isPackaged: true });
    const on = await ctx.invoke('prefs:set', { runAtStartup: true });
    expect(on.runAtStartup).toBe(true);
    expect(ctx.electron.app.setLoginItemSettings).toHaveBeenLastCalledWith({ openAtLogin: true, args: ['--hidden'] });
    expect(savedPrefs(ctx).runAtStartup).toBe(true);

    const off = await ctx.invoke('prefs:set', { runAtStartup: false });
    expect(off.runAtStartup).toBe(false);
    expect(ctx.electron.app.setLoginItemSettings).toHaveBeenLastCalledWith({ openAtLogin: false, args: [] });
  });

  // A dev run would register the bare Electron binary, so it refuses and
  // Settings shows the switch off.
  it('a dev run cannot start with the computer', async () => {
    const ctx = await boot({ platform: 'win32' });
    expect((await ctx.invoke('prefs:set', { runAtStartup: true })).runAtStartup).toBe(false);
    expect(ctx.electron.app.setLoginItemSettings).not.toHaveBeenCalled();
  });

  it('on Linux, writes an autostart entry that runs the AppImage, and removes it', async () => {
    process.env.APPIMAGE = '/home/u/Apps/LLMJob Earn.AppImage';
    process.env.XDG_CONFIG_HOME = '/home/u/.cfg';
    const ctx = await boot({ isPackaged: true });
    const file = path.join('/home/u/.cfg', 'autostart', 'llmjob-earn.desktop');

    expect((await ctx.invoke('prefs:set', { runAtStartup: true })).runAtStartup).toBe(true);
    expect(ctx.fs.mkdirSync).toHaveBeenCalledWith(path.dirname(file), { recursive: true });
    const write = ctx.fs.writeFileSync.mock.calls.find((c) => c[0] === file);
    expect(write[1]).toContain('Exec="/home/u/Apps/LLMJob Earn.AppImage" --hidden');

    ctx.fs.existsSync.mockImplementation((p) => p === file);
    expect((await ctx.invoke('prefs:set', { runAtStartup: false })).runAtStartup).toBe(false);
    expect(ctx.fs.unlinkSync).toHaveBeenCalledWith(file);
  });

  it('on Linux outside an AppImage, it cannot, and finds the entry under ~/.config', async () => {
    delete process.env.APPIMAGE;
    delete process.env.XDG_CONFIG_HOME;
    const ctx = await boot({ isPackaged: true });
    expect((await ctx.invoke('prefs:set', { runAtStartup: true })).runAtStartup).toBe(false);
    expect(ctx.fs.existsSync).toHaveBeenCalledWith(path.join(os.homedir(), '.config', 'autostart', 'llmjob-earn.desktop'));
    expect(ctx.fs.unlinkSync).not.toHaveBeenCalled();
  });

  it('says so in the log when the autostart entry cannot be written', async () => {
    process.env.APPIMAGE = '/home/u/LLMJob.AppImage';
    const ctx = await boot({ isPackaged: true });
    ctx.fs.mkdirSync.mockImplementationOnce(() => { throw new Error('EACCES'); });
    expect((await ctx.invoke('prefs:set', { runAtStartup: true })).runAtStartup).toBe(false);
    expect(ctx.sent('miner:log').map((l) => l.line))
      .toContain('could not change the start-with-computer setting: EACCES');
  });

  // An update can move or rename the installed app, so a start points the
  // login item at it again when it no longer does.
  it('re-registers the login item on start when it no longer points here', async () => {
    const ctx = await boot({ platform: 'win32', isPackaged: true, before: withPrefs({ runAtStartup: true }) });
    expect(ctx.electron.app.getLoginItemSettings).toHaveBeenCalledWith({ args: ['--hidden'] });
    expect(ctx.electron.app.setLoginItemSettings).toHaveBeenCalledWith({ openAtLogin: true, args: ['--hidden'] });
  });

  // setLoginItemSettings re-enables an entry, so writing it on every start undid
  // a "Disabled" set in Task Manager.
  it('leaves a login item that still points here alone', async () => {
    const ctx = await boot({
      platform: 'win32',
      isPackaged: true,
      before: (c) => {
        withPrefs({ runAtStartup: true })(c);
        c.electron.app.getLoginItemSettings.mockReturnValue({ openAtLogin: true });
      },
    });
    expect(ctx.electron.app.setLoginItemSettings).not.toHaveBeenCalled();
  });

  it('touches nothing on start while the switch is off', async () => {
    const ctx = await boot({ platform: 'win32', isPackaged: true });
    expect(ctx.electron.app.getLoginItemSettings).not.toHaveBeenCalled();
    expect(ctx.electron.app.setLoginItemSettings).not.toHaveBeenCalled();
  });

  describe('the Linux entry on start', () => {
    const file = path.join('/home/u/.cfg', 'autostart', 'llmjob-earn.desktop');
    const autostart = require('../src/shared/autostart');
    // preferences.json says the switch is on; the entry holds `onDisk`, or is
    // missing when that is null.
    const onDisk = (entry) => (c) => {
      withPrefs({ runAtStartup: true })(c);
      const prefs = c.fs.readFileSync.getMockImplementation();
      c.fs.readFileSync.mockImplementation((p, enc) => {
        if (p !== file) return prefs(p, enc);
        if (entry == null) throw new Error('ENOENT');
        return entry;
      });
    };
    const written = (ctx) => ctx.fs.writeFileSync.mock.calls.filter((c) => c[0] === file).map((c) => c[1]);
    beforeEach(() => {
      process.env.APPIMAGE = '/home/u/LLMJob-Earn-0.5.15.AppImage';
      process.env.XDG_CONFIG_HOME = '/home/u/.cfg';
    });

    it('follows an AppImage an update renamed, keeping the desktop\'s own switch for it', async () => {
      const old = autostart.linuxDesktopEntry('/home/u/LLMJob-Earn-0.5.14.AppImage') + 'Hidden=true\n';
      const ctx = await boot({ isPackaged: true, before: onDisk(old) });
      const [entry] = written(ctx);
      expect(entry).toContain('Exec="/home/u/LLMJob-Earn-0.5.15.AppImage" --hidden');
      expect(entry).toContain('Hidden=true');
    });

    it('leaves an entry that already points here alone, and writes a missing one', async () => {
      const current = autostart.linuxDesktopEntry('/home/u/LLMJob-Earn-0.5.15.AppImage');
      expect(written(await boot({ isPackaged: true, before: onDisk(current) }))).toEqual([]);
      expect(written(await boot({ isPackaged: true, before: onDisk(null) }))).toEqual([current]);
    });

    it('does nothing outside an AppImage', async () => {
      delete process.env.APPIMAGE;
      const ctx = await boot({ isPackaged: true, before: onDisk(null) });
      expect(written(ctx)).toEqual([]);
    });

    it('says so in the log when the entry cannot be written', async () => {
      const ctx = await boot({
        isPackaged: true,
        before: (c) => {
          onDisk(null)(c);
          c.fs.mkdirSync.mockImplementationOnce(() => { throw new Error('EACCES'); });
        },
      });
      expect(ctx.sent('miner:log').map((l) => l.line)).toContain('could not update the start-with-computer entry: EACCES');
    });

    // The update moves the AppImage to a new name and deletes this one. After an
    // install on quit, the next start may be the login itself.
    it('follows the AppImage when an update renames it', async () => {
      const ctx = await boot({ isPackaged: true, before: onDisk(autostart.linuxDesktopEntry('/home/u/LLMJob-Earn-0.5.15.AppImage')) });
      ctx.updater._events['appimage-filename-updated']('/home/u/LLMJob-Earn-0.5.16.AppImage');
      expect(written(ctx).pop()).toContain('Exec="/home/u/LLMJob-Earn-0.5.16.AppImage" --hidden');
    });
  });
});

describe('a launch at login', () => {
  let savedArgv;
  beforeEach(() => { savedArgv = process.argv; process.argv = process.argv.concat('--hidden'); });
  afterEach(() => { process.argv = savedArgv; });

  it('stays in the tray, and asks the renderer to start mining once', async () => {
    const ctx = await boot();
    const w = ctx.win();
    w._wcEvents['did-finish-load']();
    await flush();
    ctx.timeout(1500).fn();
    expect(w.show).not.toHaveBeenCalled();

    expect((await ctx.invoke('settings:get')).resumeMining).toBe(true);
    expect((await ctx.invoke('settings:get')).resumeMining).toBeUndefined();

    // Opened from the tray, it shows as usual.
    ctx.electron._trays[0]._events.click();
    expect(w.show).toHaveBeenCalled();
  });

  it('shows the window anyway when there is no tray to find it in', async () => {
    const ctx = await boot({
      before: (c) => c.electron.Tray.mockImplementation(() => { throw new Error('no tray'); }),
    });
    ctx.win()._wcEvents['did-finish-load']();
    await flush();
    expect(ctx.win().show).toHaveBeenCalled();
  });
});

describe('mining only when the computer is idle', () => {
  const START = { address: VALID_ADDR, mode: 'mining' };
  const watcher = (ctx) => ctx.timers.intervals.find((h) => h.fn.name === 'checkIdle');
  const idle = (ctx, state) => ctx.electron.powerMonitor.getSystemIdleState.mockReturnValue(state);

  async function bootIdleOnly() {
    const ctx = await boot({ before: withPrefs({ mineWhenIdle: true }) });
    ctx.PearlEngine.instances.length = 0;
    return ctx;
  }

  it('a START while the computer is in use waits for it to go idle', async () => {
    const ctx = await bootIdleOnly();
    ctx.emit('miner:start', START);
    await flush();
    expect(ctx.electron.powerMonitor.getSystemIdleState).toHaveBeenCalledWith(300);
    expect(ctx.PearlEngine.instances).toHaveLength(0);
    expect(ctx.sent('miner:idle')).toEqual([{ paused: true, idleAfterSec: 300 }]);
    expect(ctx.sent('miner:log').map((l) => l.line)).toContain(
      'paused while the computer is in use; mining starts again after 5 minutes without keyboard or mouse input',
    );
    // The renderer keeps its STOP button: the START still stands.
    expect(ctx.sent('miner:stopped')).toEqual([]);
    expect(watcher(ctx).ms).toBe(2000);
  });

  it('mines while nobody is at the computer, and stops as soon as someone is', async () => {
    const ctx = await bootIdleOnly();
    ctx.emit('miner:start', START);
    await flush();

    idle(ctx, 'idle');
    watcher(ctx).fn();
    await flush();
    expect(ctx.PearlEngine.instances).toHaveLength(1);
    expect(ctx.PearlEngine.instances[0].isRunning()).toBe(true);
    expect(ctx.sent('miner:idle').slice(-1)).toEqual([{ paused: false, idleAfterSec: 300 }]);

    // Nothing changes while it stays idle.
    watcher(ctx).fn();
    await flush();
    expect(ctx.PearlEngine.instances).toHaveLength(1);

    idle(ctx, 'active');
    watcher(ctx).fn();
    expect(ctx.PearlEngine.instances[0].stop).toHaveBeenCalled();
    expect(ctx.sent('miner:stats').slice(-1)[0].total).toBe(ctx.sent('miner:stats')[0].total);
    expect(ctx.sent('miner:stopped')).toEqual([]);

    // A locked screen is someone who walked away.
    idle(ctx, 'locked');
    watcher(ctx).fn();
    await flush();
    expect(ctx.PearlEngine.instances).toHaveLength(2);
  });

  it('starts at once when the computer is already idle', async () => {
    const ctx = await bootIdleOnly();
    idle(ctx, 'idle');
    ctx.emit('miner:start', START);
    await flush();
    expect(ctx.PearlEngine.instances).toHaveLength(1);
    expect(ctx.sent('miner:idle')).toEqual([]);
  });

  it('STOP ends the wait and the watcher', async () => {
    const ctx = await bootIdleOnly();
    ctx.emit('miner:start', START);
    await flush();
    const w = watcher(ctx);
    ctx.emit('miner:stop');
    expect(global.clearInterval).toHaveBeenCalledWith(w);
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
  });

  it('switching idle-only off while waiting starts mining now', async () => {
    const ctx = await bootIdleOnly();
    ctx.emit('miner:start', START);
    await flush();
    const w = watcher(ctx);
    const prefs = await ctx.invoke('prefs:set', { mineWhenIdle: false });
    await flush();
    expect(prefs.mineWhenIdle).toBe(false);
    expect(ctx.PearlEngine.instances).toHaveLength(1);
    expect(global.clearInterval).toHaveBeenCalledWith(w);
  });

  it('switching idle-only on while mining pauses once someone is at the computer', async () => {
    const ctx = await boot();
    ctx.PearlEngine.instances.length = 0;
    ctx.emit('miner:start', START);
    await flush();
    expect(watcher(ctx)).toBeUndefined();
    await ctx.invoke('prefs:set', { mineWhenIdle: true });
    watcher(ctx).fn();
    expect(ctx.PearlEngine.instances[0].stop).toHaveBeenCalled();
    expect(ctx.sent('miner:idle')).toEqual([{ paused: true, idleAfterSec: 300 }]);
  });

  // A pause cancels a start still in flight. A resume before that start has
  // wound down must still run, even with the same settings.
  it('a resume during a cancelled start still starts mining', async () => {
    const ctx = await bootIdleOnly();
    idle(ctx, 'idle');
    ctx.emit('miner:start', START);
    idle(ctx, 'active');
    watcher(ctx).fn();
    idle(ctx, 'idle');
    watcher(ctx).fn();
    await flush();
    const running = ctx.PearlEngine.instances.filter((m) => m.isRunning());
    expect(running).toHaveLength(1);
  });

  it('an update while waiting resumes after the restart, and lets the window close', async () => {
    const ctx = await boot({ isPackaged: true, before: withPrefs({ mineWhenIdle: true }) });
    ctx.emit('miner:start', START);
    await flush();
    ctx.emit('app:update:install');
    // The last write: a START while in use also saves the settings when it
    // brings up the plan without the miner.
    const write = ctx.fs.writeFileSync.mock.calls.filter((c) => c[0] === SETTINGS_PATH).pop();
    expect(JSON.parse(write[1]).resumeMining).toBe(true);
    const e = closeEvent();
    ctx.win()._events.close(e);
    expect(e.preventDefault).not.toHaveBeenCalled();
  });

  it('STOP drops a run queued behind a start still in flight', async () => {
    const ctx = await bootIdleOnly();
    let release;
    ctx.probe.detectMinerGpus.mockImplementationOnce(() => new Promise((r) => { release = () => r([]); }));
    idle(ctx, 'idle');
    ctx.emit('miner:start', START); // this run waits on nvidia-smi
    await flush();
    idle(ctx, 'active');
    watcher(ctx).fn(); // a pause queues a run
    idle(ctx, 'idle');
    watcher(ctx).fn(); // and so does a resume
    ctx.emit('miner:stop');
    release();
    await flush();
    expect(ctx.PearlEngine.instances.filter((m) => m.isRunning())).toHaveLength(0);
  });

  it('a pause saves the network switch as it is now, not as it was at START', async () => {
    const ctx = await bootIdleOnly();
    idle(ctx, 'idle');
    ctx.emit('miner:start', Object.assign({ shareLlm: true }, START));
    await flush();
    ctx.emit('llm:share', false);
    idle(ctx, 'active');
    watcher(ctx).fn();
    await flush();
    const last = ctx.fs.writeFileSync.mock.calls.filter((c) => c[0] === SETTINGS_PATH).pop();
    expect(JSON.parse(last[1]).shareLlm).toBe(false);
  });

  // Idle-only holds back mining only. The local LLM keeps serving chat, cluster
  // jobs and the network share while someone uses the computer.
  describe('with the local LLM', () => {
    const AUTO = { address: VALID_ADDR, mode: 'auto' };
    const ONE_CARD = [{ index: 0, name: 'RTX 4090', usedMb: 2000, totalMb: 24000 }];
    async function bootAuto() {
      const ctx = await boot({ before: (c) => { withPrefs({ mineWhenIdle: true })(c); c.probe.detectGpusVram.mockResolvedValue(ONE_CARD); } });
      ctx.PearlEngine.instances.length = 0;
      return ctx;
    }

    it('a pause stops mining and keeps the model, and a resume mines beside it', async () => {
      const ctx = await bootAuto();
      idle(ctx, 'idle');
      ctx.emit('miner:start', AUTO);
      await flush();
      const m = ctx.PearlEngine.instances[0];
      m.emit('event', { type: 'status', hashrate: 300 });
      await flush();
      const llm = ctx.LlmManager.instances[0];
      llm.emit('ready', { baseUrl: llm.baseUrl });
      await flush();

      idle(ctx, 'active');
      watcher(ctx).fn();
      await flush();
      expect(m.stop).toHaveBeenCalled();
      expect(llm.stop).not.toHaveBeenCalled();
      expect(ctx.LlmManager.instances).toHaveLength(1);
      expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: true });
      expect(ctx.sent('miner:idle').pop()).toEqual({ paused: true, idleAfterSec: 300 });

      idle(ctx, 'idle');
      watcher(ctx).fn();
      await flush();
      expect(ctx.PearlEngine.instances).toHaveLength(2);
      expect(ctx.PearlEngine.instances[1].isRunning()).toBe(true);
      expect(ctx.LlmManager.instances).toHaveLength(1);
      expect(llm.stop).not.toHaveBeenCalled();
    });

    it('a model that dies while mining is paused leaves the START standing', async () => {
      const ctx = await bootAuto();
      ctx.emit('miner:start', AUTO);
      await flush();
      const llm = ctx.LlmManager.instances[0];
      llm.emit('ready', { baseUrl: llm.baseUrl });
      await flush();
      llm.emit('stopped');
      await flush();
      expect(ctx.sent('miner:stopped')).toEqual([]);
      expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: false });
    });

    it('a START while someone is at the computer still starts the model', async () => {
      const ctx = await bootAuto();
      ctx.emit('miner:start', AUTO);
      await flush();
      expect(ctx.PearlEngine.instances).toHaveLength(0);
      expect(ctx.LlmManager.instances).toHaveLength(1);
      expect(ctx.LlmManager.instances[0].start).toHaveBeenCalled();
      expect(ctx.sent('miner:idle')).toEqual([{ paused: true, idleAfterSec: 300 }]);
      expect(ctx.sent('miner:stopped')).toEqual([]);
    });

    // A promise the test settles by hand, for a slow first-run model download.
    const deferred = () => { let resolve; const p = new Promise((r) => { resolve = r; }); return { p, resolve }; };
    afterEach(() => {
      require('../src/main/llmEngineManager').LlmEngineManager.behavior.ensureModel = () => Promise.resolve('/tmp/llm/model.gguf');
    });

    it('a resume mines at once, without waiting for the model download a paused START began', async () => {
      const ctx = await bootAuto();
      const dl = deferred();
      ctx.LlmEngineManager.behavior.ensureModel = () => dl.p;
      ctx.emit('miner:start', AUTO); // someone is at the computer: the model starts downloading
      await flush();
      idle(ctx, 'idle');
      watcher(ctx).fn();
      await flush();
      expect(ctx.PearlEngine.instances).toHaveLength(1);
      expect(ctx.PearlEngine.instances[0].isRunning()).toBe(true);
      dl.resolve('/tmp/llm/model.gguf');
      await flush();
      expect(ctx.PearlEngine.instances).toHaveLength(1);
      expect(ctx.LlmManager.instances).toHaveLength(1);
    });

    it('a resume that cannot start the miner says so', async () => {
      const ctx = await bootAuto();
      const dl = deferred();
      ctx.LlmEngineManager.behavior.ensureModel = () => dl.p;
      ctx.emit('miner:start', AUTO);
      await flush();
      ctx.probe.detectMinerGpus.mockRejectedValueOnce(new Error('nvidia-smi failed'));
      idle(ctx, 'idle');
      watcher(ctx).fn();
      await flush();
      expect(ctx.sent('miner:log').map((l) => l.line)).toContain('start failed: nvidia-smi failed');
      dl.resolve('/tmp/llm/model.gguf');
      await flush();
    });

    it('a run queued before the share switch flips saves the switch as it is now', async () => {
      const ctx = await bootAuto();
      const dl = deferred();
      ctx.LlmEngineManager.behavior.ensureModel = () => dl.p;
      idle(ctx, 'idle');
      ctx.emit('miner:start', Object.assign({ shareLlm: true }, AUTO));
      await flush();
      ctx.PearlEngine.instances[0].emit('event', { type: 'status', hashrate: 300 });
      await flush(); // the run now waits on the model download
      idle(ctx, 'active');
      watcher(ctx).fn(); // the pause queues a run
      await flush();
      ctx.emit('llm:share', false);
      dl.resolve('/tmp/llm/model.gguf');
      await flush();
      const last = ctx.fs.writeFileSync.mock.calls.filter((c) => c[0] === SETTINGS_PATH).pop();
      expect(JSON.parse(last[1]).shareLlm).toBe(false);
    });

    it('adopts a running llama-server once, not again on every pause and resume', async () => {
      const ctx = await bootAuto();
      wireHealthOk(ctx);
      ctx.emit('miner:start', AUTO);
      await flush();
      idle(ctx, 'idle');
      watcher(ctx).fn();
      await flush();
      ctx.PearlEngine.instances[0].emit('event', { type: 'status', hashrate: 300 });
      await flush();
      idle(ctx, 'active');
      watcher(ctx).fn();
      await flush();
      expect(ctx.sent('miner:log').filter((l) => /reusing it/.test(l.line))).toHaveLength(1);
    });

    it('a model that dies before it is ready while mining is paused shows why', async () => {
      const ctx = await bootAuto();
      ctx.emit('miner:start', AUTO);
      await flush();
      ctx.LlmManager.instances[0].emit('stopped', 1);
      await flush();
      expect(ctx.sent('llm:status').pop()).toMatchObject({ error: 'The local LLM stopped before it was ready. See Logs.' });
    });

    it('STOP, then START with the same settings during a slow start, still starts', async () => {
      const ctx = await bootAuto();
      const dl = deferred();
      ctx.LlmEngineManager.behavior.ensureModel = () => dl.p;
      ctx.emit('miner:start', AUTO); // paused START, downloading the model
      await flush();
      ctx.emit('miner:stop');
      idle(ctx, 'idle');
      ctx.emit('miner:start', AUTO);
      await flush();
      dl.resolve('/tmp/llm/model.gguf');
      await flush();
      expect(ctx.PearlEngine.instances.filter((m) => m.isRunning())).toHaveLength(1);
    });

    it('does nothing in LLM mode, where there is no mining to hold back', async () => {
      const ctx = await bootAuto();
      ctx.emit('miner:start', { mode: 'llm' });
      await flush();
      watcher(ctx).fn();
      await flush();
      expect(ctx.sent('miner:idle')).toEqual([]);
      expect(ctx.LlmManager.instances).toHaveLength(1);
      expect(ctx.LlmManager.instances[0].stop).not.toHaveBeenCalled();
    });
  });
});

// What main.js last wrote to settings.json.
function lastSettings(ctx) {
  const writes = ctx.fs.writeFileSync.mock.calls.filter((c) => c[0] === SETTINGS_PATH);
  return writes.length ? JSON.parse(writes[writes.length - 1][1]) : null;
}

// A promise the test settles by hand.
function later() {
  let resolve;
  let reject;
  const p = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { p, resolve, reject };
}

// Windows: the window's X, Alt+F4 and the taskbar's Close send SC_CLOSE before
// the close. A bare close is another program asking the app to exit: the
// installer, the uninstaller, Task Manager. Hiding from those left the app
// running until the installer force-killed it a second later.
describe('closing the window on Windows', () => {
  const WM_SYSCOMMAND = 0x0112;
  const wParam = (v) => { const b = Buffer.alloc(8); b.writeUInt32LE(v, 0); return b; };

  it('hides on the user\'s close, and quits on another program\'s', async () => {
    const ctx = await boot({ platform: 'win32' });
    const w = ctx.win();
    expect(w.hookWindowMessage).toHaveBeenCalledWith(WM_SYSCOMMAND, expect.any(Function));
    const sysCommand = w._hooks[WM_SYSCOMMAND];

    sysCommand(wParam(0xf060), Buffer.alloc(8)); // SC_CLOSE
    let e = closeEvent();
    w._events.close(e);
    expect(e.preventDefault).toHaveBeenCalled();
    expect(w.hide).toHaveBeenCalledTimes(1);

    // The installer's taskkill: no SC_CLOSE before it. The flag was used up.
    e = closeEvent();
    w._events.close(e);
    expect(e.preventDefault).not.toHaveBeenCalled();

    // Another system command (SC_MINIMIZE) is not a close.
    sysCommand(wParam(0xf020), Buffer.alloc(8));
    e = closeEvent();
    w._events.close(e);
    expect(e.preventDefault).not.toHaveBeenCalled();
  });

  it('counts a close as the user\'s when the window has the focus', async () => {
    const ctx = await boot({ platform: 'win32' });
    ctx.win().isFocused.mockReturnValue(true);
    const e = closeEvent();
    ctx.win()._events.close(e);
    expect(e.preventDefault).toHaveBeenCalled();
  });

  it('listens for SC_CLOSE on Windows only', async () => {
    const ctx = await boot();
    expect(ctx.win().hookWindowMessage).not.toHaveBeenCalled();
  });

  // Windows shows a notification only from an app whose id matches a Start
  // menu shortcut, which the installer makes with build.appId.
  it('takes the installer\'s app id on Windows, so its notification shows', () => {
    const ctx = loadMain({ platform: 'win32' });
    expect(ctx.electron.app.setAppUserModelId).toHaveBeenCalledWith(require('../package.json').build.appId);
    expect(loadMain().electron.app.setAppUserModelId).not.toHaveBeenCalled();
  });

  // electron-builder makes the description the exe's FileDescription, which
  // Windows shows as the app's name, in the firewall prompt and in Task
  // Manager. A sentence there filled the whole prompt.
  it('gives the exe a name for a description, not a sentence', () => {
    const pkg = require('../package.json');
    expect(pkg.description).toBe(pkg.build.productName);
  });

  it('the tray notice is tried once a run, and saved as shown only when it shows', async () => {
    const ctx = await boot({ platform: 'win32' });
    const w = ctx.win();
    w.isFocused.mockReturnValue(true);
    w._events.close(closeEvent());
    w._events.close(closeEvent());
    expect(ctx.electron.Notification).toHaveBeenCalledTimes(1);
    expect(savedPrefs(ctx)).toBeNull();
  });
});

// GNOME draws no tray icon without an AppIndicator extension, and Electron
// can't tell. Closing would hide the window with no way back.
describe('a GNOME desktop', () => {
  let savedDesktop;
  let savedArgv;
  beforeEach(() => {
    savedDesktop = process.env.XDG_CURRENT_DESKTOP;
    savedArgv = process.argv;
    process.env.XDG_CURRENT_DESKTOP = 'ubuntu:GNOME';
  });
  afterEach(() => {
    if (savedDesktop === undefined) delete process.env.XDG_CURRENT_DESKTOP;
    else process.env.XDG_CURRENT_DESKTOP = savedDesktop;
    process.argv = savedArgv;
  });
  // The bus says whether a tray host is there: `host()` decides each time.
  const bus = (host) => (c) => c.cp.execFile.mockImplementation((cmd, args, opts, cb) => cb(null, host() ? '(<true>,)' : '(<false>,)'));

  it('with no tray host, drops the icon, and closing the window quits', async () => {
    const ctx = await boot({ before: bus(() => false) });
    expect(ctx.cp.execFile).toHaveBeenCalledWith('gdbus', expect.any(Array), expect.any(Object), expect.any(Function));
    expect(ctx.electron._trays[0].destroy).toHaveBeenCalled();
    const e = closeEvent();
    ctx.win()._events.close(e);
    expect(e.preventDefault).not.toHaveBeenCalled();
  });

  it('keeps the icon when an AppIndicator extension draws it', async () => {
    const ctx = await boot({ before: bus(() => true) });
    expect(ctx.electron._trays[0].destroy).not.toHaveBeenCalled();
    const e = closeEvent();
    ctx.win()._events.close(e);
    expect(e.preventDefault).toHaveBeenCalled();
  });

  // At login the extension may still be loading.
  it('a launch at login waits for the extension, then starts in the tray', async () => {
    process.argv = process.argv.concat('--hidden');
    let host = false;
    const ctx = await boot({ before: bus(() => host) });
    expect(ctx.electron.BrowserWindow).not.toHaveBeenCalled();
    host = true;
    ctx.timers.timeouts.filter((h) => h.ms === 1000).pop().fn();
    await flush();
    expect(ctx.electron.BrowserWindow).toHaveBeenCalledTimes(1);
    expect(ctx.electron._trays[0].destroy).not.toHaveBeenCalled();
    ctx.win()._wcEvents['did-finish-load']();
    await flush();
    expect(ctx.win().show).not.toHaveBeenCalled();
  });

  it('a launch at login with no extension shows the window after the wait', async () => {
    process.argv = process.argv.concat('--hidden');
    const now = jest.spyOn(Date, 'now').mockReturnValue(1000);
    try {
      const ctx = await boot({ before: bus(() => false) });
      expect(ctx.electron.BrowserWindow).not.toHaveBeenCalled();
      now.mockReturnValue(1000 + 15000);
      ctx.timers.timeouts.filter((h) => h.ms === 1000).pop().fn();
      await flush();
      expect(ctx.electron._trays[0].destroy).toHaveBeenCalled();
      ctx.win()._wcEvents['did-finish-load']();
      await flush();
      expect(ctx.win().show).toHaveBeenCalled();
    } finally {
      now.mockRestore();
    }
  });

  // The check is a convenience: if asking the bus throws, the app starts as it
  // did before it asked, with the icon Electron made.
  it('a check that throws leaves the icon, and the window still opens', async () => {
    const throws = (c) => c.cp.execFile.mockImplementation(() => { throw new Error('spawn EACCES'); });
    const shown = await boot({ before: throws });
    expect(shown.electron.BrowserWindow).toHaveBeenCalledTimes(1);
    expect(shown.electron._trays[0].destroy).not.toHaveBeenCalled();

    process.argv = process.argv.concat('--hidden');
    const hidden = await boot({ before: throws });
    expect(hidden.electron.BrowserWindow).toHaveBeenCalledTimes(1);
    expect(hidden.electron._trays[0].destroy).not.toHaveBeenCalled();
  });

  it('asks nothing on other desktops, or when there is no tray icon at all', async () => {
    process.env.XDG_CURRENT_DESKTOP = 'KDE';
    expect((await boot()).cp.execFile).not.toHaveBeenCalled();
    process.env.XDG_CURRENT_DESKTOP = 'GNOME';
    const ctx = await boot({ before: (c) => c.electron.Tray.mockImplementation(() => { throw new Error('no tray'); }) });
    expect(ctx.cp.execFile).not.toHaveBeenCalled();
  });
});

describe('macOS in the background', () => {
  it('gives the tray a menu-bar-sized icon, with a Retina copy', async () => {
    const ctx = await boot({ platform: 'darwin' });
    const full = ctx.electron.nativeImage.createFromPath.mock.results[0].value;
    expect(ctx.electron.nativeImage.createFromPath).toHaveBeenCalledWith(expect.stringMatching(/icon\.png$/));
    expect(full.resize.mock.calls).toEqual([[{ width: 16, height: 16 }], [{ width: 32, height: 32 }]]);
    const icon = full.resize.mock.results[0].value;
    expect(icon.addRepresentation).toHaveBeenCalledWith({ scaleFactor: 2, buffer: 'png' });
    expect(ctx.electron.Tray).toHaveBeenCalledWith(icon);
  });

  // macOS's own login item can't pass --hidden, and from macOS 13 the app
  // can't tell it was started at login. A LaunchAgent can.
  it('starts with the computer through a LaunchAgent that starts it hidden', async () => {
    const ctx = await boot({ platform: 'darwin', isPackaged: true });
    const file = path.join(os.homedir(), 'Library', 'LaunchAgents', 'com.llmjob.earn.plist');
    expect((await ctx.invoke('prefs:set', { runAtStartup: true })).runAtStartup).toBe(true);
    const plist = ctx.fs.writeFileSync.mock.calls.find((c) => c[0] === file)[1];
    expect(plist).toContain('<string>--hidden</string>');
    expect(ctx.electron.app.setLoginItemSettings).not.toHaveBeenCalled();

    ctx.fs.existsSync.mockImplementation((p) => p === file);
    expect((await ctx.invoke('prefs:set', { runAtStartup: false })).runAtStartup).toBe(false);
    expect(ctx.fs.unlinkSync).toHaveBeenCalledWith(file);
  });

  it('rewrites the LaunchAgent on start only when the app has moved', async () => {
    const file = path.join(os.homedir(), 'Library', 'LaunchAgents', 'com.llmjob.earn.plist');
    const current = require('../src/shared/autostart').macLaunchAgent(process.execPath);
    for (const [onDisk, rewritten] of [[current, false], [current.replace('<string>--hidden', '<string>/old/app</string>\n    <string>--hidden'), true]]) {
      const ctx = await boot({
        platform: 'darwin',
        isPackaged: true,
        before: (c) => {
          withPrefs({ runAtStartup: true })(c);
          const prefs = c.fs.readFileSync.getMockImplementation();
          c.fs.readFileSync.mockImplementation((p, enc) => (p === file ? onDisk : prefs(p, enc)));
        },
      });
      expect(ctx.fs.writeFileSync.mock.calls.some((c) => c[0] === file)).toBe(rewritten);
    }
  });
});

// CUDA keeps a fault such as "misaligned address" for the life of the process, so a card that hit one mines
// again only in a new process (PearlMiner._stuckFault). The engine asks main for one through `relaunch`.
describe('starting again for a card whose CUDA state is lost', () => {
  const FILE = path.join('/tmp/userData', 'fault-relaunches.json');
  async function mining() {
    const store = { body: null };
    const ctx = await boot({
      before: (c) => {
        c.fs.existsSync.mockImplementation((p) => p === FILE && store.body != null);
        c.fs.readFileSync.mockImplementation((p) => (p === FILE ? store.body : '{}'));
        c.fs.writeFileSync.mockImplementation((p, data) => { if (p === FILE) store.body = data; });
      },
    });
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    return { ctx, store, relaunch: ctx.PearlEngine.instances[0].opts.relaunch };
  }

  it('restarts the app on the next tick and picks the START back up, in the tray when out of sight', async () => {
    const { ctx, store, relaunch } = await mining();
    const now = jest.spyOn(Date, 'now').mockReturnValue(5000);
    try {
      expect(relaunch({ device: { index: 0 }, fault: 'misaligned address' })).toBe(true);
    } finally {
      now.mockRestore();
    }
    expect(lastSettings(ctx)).toEqual({ resumeMining: true, resumeHidden: 5000 });
    expect(JSON.parse(store.body)).toEqual({ times: [5000] });
    // After the miner has stopped, not inside its call.
    expect(ctx.electron.app.relaunch).not.toHaveBeenCalled();
    await flush();
    expect(ctx.electron.app.relaunch).toHaveBeenCalledTimes(1);
    expect(ctx.electron.app.quit).toHaveBeenCalled();
  });

  it('opens in the window when it was open, and says no after three in an hour', async () => {
    const { ctx, relaunch } = await mining();
    ctx.win().isVisible.mockReturnValue(true);
    expect(relaunch()).toBe(true);
    expect(lastSettings(ctx)).toEqual({ resumeMining: true });
    expect(relaunch()).toBe(true);
    expect(relaunch()).toBe(true);
    expect(relaunch()).toBe(false);
  });

  // AMD: after a GPU fault ROCm refuses every HIP call in the process, so a START fails until the app is new
  // (Jesster's RX 9070 XT, 9 Dec). That START starts the app again instead of reporting a dead end.
  it('a START that fails because the process lost the GPU starts the app again', async () => {
    const store = { body: null };
    const FILE = path.join('/tmp/userData', 'fault-relaunches.json');
    const ctx = await boot({
      before: (c) => {
        c.fs.existsSync.mockImplementation((p) => p === FILE && store.body != null);
        c.fs.readFileSync.mockImplementation((p) => (p === FILE ? store.body : '{}'));
        c.fs.writeFileSync.mockImplementation((p, data) => { if (p === FILE) store.body = data; });
      },
    });
    ctx.PearlEngine.startError = new Error('HIP stopped working in this process (unspecified launch failure): after '
      + 'a GPU error ROCm refuses every later call; restart the miner');
    try {
      for (let i = 0; i < 4; i++) {
        ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
        await flush();
      }
    } finally {
      ctx.PearlEngine.startError = null;
    }
    const lines = ctx.sent('miner:log').map((l) => l.line);
    // Three new starts in an hour, then the fourth is reported as before.
    expect(lines.filter((l) => /Starting LLMJob Earn again/.test(l))).toHaveLength(3);
    expect(lines.filter((l) => /could not start mining: HIP stopped/.test(l))).toHaveLength(1);
    expect(ctx.electron.app.relaunch).toHaveBeenCalledTimes(3);
  });

  it('counts a destroyed window as out of sight', async () => {
    const { ctx, relaunch } = await mining();
    ctx.win().isDestroyed.mockReturnValue(true);
    expect(relaunch()).toBe(true);
    expect(lastSettings(ctx)).toHaveProperty('resumeHidden');
  });
});

// With the window closing to the tray the app rarely quits, and an update
// installs on quit: a rig started at login could run an old build for months.
describe('installing a downloaded update', () => {
  const START = { address: VALID_ADDR, mode: 'mining' };
  const downloaded = (ctx) => ctx.updater._events['update-downloaded']({ version: '9.9.9' });

  it('installs at once while the window is out of sight, and restarts in the tray, mining', async () => {
    const ctx = await boot({ isPackaged: true });
    ctx.emit('miner:start', START);
    await flush();
    const now = jest.spyOn(Date, 'now').mockReturnValue(5000);
    try {
      downloaded(ctx);
    } finally {
      now.mockRestore();
    }
    expect(ctx.updater.quitAndInstall).toHaveBeenCalledWith(true, true);
    expect(lastSettings(ctx)).toEqual({ resumeMining: true, resumeHidden: 5000 });
    expect(ctx.PearlEngine.instances[0].stop).toHaveBeenCalled();
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
  });

  it('waits while the window is open, and installs once it goes to the tray', async () => {
    const ctx = await boot({ isPackaged: true });
    const w = ctx.win();
    w.isVisible.mockReturnValue(true);
    downloaded(ctx);
    expect(ctx.updater.quitAndInstall).not.toHaveBeenCalled();
    w._events.close(closeEvent());
    w.isVisible.mockReturnValue(false);
    w._events.hide();
    expect(ctx.updater.quitAndInstall).toHaveBeenCalledWith(true, true);
    // Nothing was running: nothing to resume, only where to start.
    expect(Object.keys(lastSettings(ctx))).toEqual(['resumeHidden']);
  });

  it('a hide with no update waiting installs nothing', async () => {
    const ctx = await boot({ isPackaged: true });
    ctx.win()._events.hide();
    expect(ctx.updater.quitAndInstall).not.toHaveBeenCalled();
  });

  // On a first run the model is a download of several GB, which the restart
  // would throw away.
  it('waits for a START that is still bringing up the model', async () => {
    const ctx = await boot({ isPackaged: true });
    const dl = later();
    ctx.LlmEngineManager.behavior.ensureModel = () => dl.p;
    try {
      ctx.emit('miner:start', { mode: 'llm' });
      await flush();
      downloaded(ctx);
      expect(ctx.updater.quitAndInstall).not.toHaveBeenCalled();
      dl.resolve('/tmp/llm/model.gguf');
      await flush();
      expect(ctx.updater.quitAndInstall).toHaveBeenCalledWith(true, true);
    } finally {
      ctx.LlmEngineManager.behavior.ensureModel = () => Promise.resolve('/tmp/llm/model.gguf');
    }
  });

  // An install for all users would ask for an administrator's approval, with
  // nobody there to give it.
  it('on Windows, installs out of sight only where this user can write the app\'s folder', async () => {
    const probe = path.join(path.dirname(process.execPath), '.update-probe-' + process.pid);
    const ctx = await boot({ platform: 'win32', isPackaged: true });
    downloaded(ctx);
    expect(ctx.fs.writeFileSync).toHaveBeenCalledWith(probe, '');
    expect(ctx.fs.unlinkSync).toHaveBeenCalledWith(probe);
    expect(ctx.updater.quitAndInstall).toHaveBeenCalledTimes(1);

    const locked = await boot({ platform: 'win32', isPackaged: true });
    locked.fs.writeFileSync.mockImplementation((p) => { if (p === probe) throw new Error('EPERM'); });
    downloaded(locked);
    expect(locked.updater.quitAndInstall).not.toHaveBeenCalled();
    // The window's button still installs it.
    locked.emit('app:update:install');
    expect(locked.updater.quitAndInstall).toHaveBeenCalledWith(true, true);
  });

  // electron-updater reports a refused install (no installer file, say) through
  // 'error' and returns without quitting.
  it('an install the updater refuses leaves the START running and the window going to the tray', async () => {
    const ctx = await boot({ isPackaged: true });
    ctx.emit('miner:start', START);
    await flush();
    const before = ctx.fs.writeFileSync.mock.calls.length;
    ctx.updater.quitAndInstall.mockImplementationOnce(function refuse() { this.quitAndInstallCalled = false; });
    ctx.emit('app:update:install');
    expect(ctx.PearlEngine.instances[0].stop).not.toHaveBeenCalled();
    expect(ctx.sent('miner:stopped')).toEqual([]);
    expect(ctx.fs.writeFileSync.mock.calls.length).toBe(before);
    const e = closeEvent();
    ctx.win()._events.close(e);
    expect(e.preventDefault).toHaveBeenCalled();
  });

  it('and so does one that throws', async () => {
    const ctx = await boot({ isPackaged: true });
    ctx.updater.quitAndInstall.mockImplementationOnce(() => { throw new Error('locked'); });
    ctx.emit('app:update:install');
    expect(ctx.sent('miner:log').map((l) => l.line)).toContain('update install failed: locked');
    const e = closeEvent();
    ctx.win()._events.close(e);
    expect(e.preventDefault).toHaveBeenCalled();
  });

  describe('the restart', () => {
    const SAVED = (resumeHidden) => (c) => {
      c.fs.existsSync.mockImplementation((p) => p === SETTINGS_PATH);
      c.fs.readFileSync.mockImplementation((p) => (p === SETTINGS_PATH ? JSON.stringify({ address: VALID_ADDR, resumeHidden }) : '{}'));
    };

    it('starts in the tray straight after an update that installed out of sight', async () => {
      const now = jest.spyOn(Date, 'now').mockReturnValue(10 * 60 * 1000);
      try {
        const ctx = await boot({ before: SAVED(1) });
        expect(lastSettings(ctx)).toEqual({ address: VALID_ADDR });
        ctx.win()._wcEvents['did-finish-load']();
        await flush();
        expect(ctx.win().show).not.toHaveBeenCalled();
      } finally {
        now.mockRestore();
      }
    });

    // An install that never restarted the app must not hide the next launch.
    it('but not on an ordinary launch later', async () => {
      const now = jest.spyOn(Date, 'now').mockReturnValue(10 * 60 * 1000 + 1);
      try {
        const ctx = await boot({ before: SAVED(1) });
        expect(lastSettings(ctx)).toEqual({ address: VALID_ADDR });
        ctx.win()._wcEvents['did-finish-load']();
        await flush();
        expect(ctx.win().show).toHaveBeenCalled();
      } finally {
        now.mockRestore();
      }
    });
  });
});

// A START that nothing runs for any more ends, not just its STOP button. A
// session left behind kept the idle watcher going, which could bring the model
// and mining back while the window showed START.
describe('a START that ends on its own', () => {
  const watcher = (ctx) => ctx.timers.intervals.find((h) => h.fn.name === 'checkIdle');

  it('LLM mode with no room on the card ends the START and its idle watcher', async () => {
    const ctx = await boot({ before: withPrefs({ mineWhenIdle: true }) });
    ctx.probe.detectGpusVram.mockResolvedValue([{ index: 0, name: 'gpu', usedMb: 4000, totalMb: 8000 }]);
    ctx.emit('miner:start', { mode: 'llm' });
    const w = watcher(ctx);
    await flush();
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
    expect(global.clearInterval).toHaveBeenCalledWith(w);
  });

  it('LLM mode whose model dies ends the START and its idle watcher', async () => {
    const ctx = await boot({ before: withPrefs({ mineWhenIdle: true }) });
    ctx.emit('miner:start', { mode: 'llm' });
    const w = watcher(ctx);
    await flush();
    ctx.LlmManager.instances[0].emit('stopped', 1);
    await flush();
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
    expect(global.clearInterval).toHaveBeenCalledWith(w);
  });

  // auto mode whose miner could not start, then whose model died: nothing runs.
  it('auto mode whose miner never started ends when its model dies', async () => {
    const ctx = await boot();
    ctx.PearlEngine.instances.length = 0;
    ctx.PearlEngine.startError = new Error('no core');
    try {
      ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
      await flush();
    } finally {
      ctx.PearlEngine.startError = null;
    }
    ctx.LlmManager.instances[0].emit('stopped', 1);
    await flush();
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
  });

  // Every card failed and the engine stopped itself. The START used to stay on
  // STOP with nothing mining.
  it('mining mode whose engine gives up ends the START', async () => {
    const ctx = await boot();
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    const m = ctx.PearlEngine.instances[ctx.PearlEngine.instances.length - 1];
    m._running = false;
    m.emit('stopped', 1);
    await flush();
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
    expect(ctx.sent('miner:log').map((l) => l.line)).toContain('engine exited (code 1)');
  });

  // An adopted server has no process of ours, so the fleet has spawned nothing.
  // It still runs, so the START stays.
  it('an engine that gives up beside an adopted server leaves the START to it', async () => {
    const ctx = await boot();
    wireHealthOk(ctx);
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
    await flush();
    const m = ctx.PearlEngine.instances[ctx.PearlEngine.instances.length - 1];
    m.emit('event', { type: 'status', hashrate: '5' });
    await flush(30);
    expect(ctx.LlmManager.instances).toHaveLength(0);
    expect(ctx.sent('llm:status').pop()).toMatchObject({ ready: true });
    m._running = false;
    m.emit('stopped', 1);
    await flush();
    expect(ctx.sent('miner:stopped')).toEqual([]);
  });

  // STOP, then START again: the first engine's exit comes in late. It is not
  // the miner any more, so it must not end the new START.
  it('an old engine that exits late does not end the next START', async () => {
    const ctx = await boot();
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    const old = ctx.PearlEngine.instances[ctx.PearlEngine.instances.length - 1];
    ctx.emit('miner:stop');
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    const now = ctx.PearlEngine.instances[ctx.PearlEngine.instances.length - 1];
    expect(now).not.toBe(old);
    const stops = ctx.sent('miner:stopped').length;
    old.emit('stopped', 1);
    await flush();
    expect(ctx.sent('miner:stopped')).toHaveLength(stops);
    expect(now.stop).not.toHaveBeenCalled();
  });

  it("passes the engine's own log lines to the window", async () => {
    const ctx = await boot();
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush();
    const m = ctx.PearlEngine.instances[ctx.PearlEngine.instances.length - 1];
    m.emit('log', { level: 'info', line: 'pearl: share accepted' });
    expect(ctx.sent('miner:log')).toContainEqual({ level: 'info', line: 'pearl: share accepted' });
  });

  it('an engine that gives up beside a running model leaves the START to the model', async () => {
    const ctx = await boot();
    ctx.probe.detectVram.mockResolvedValue({ totalMb: 24000, usedMb: 2000 });
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
    await flush();
    const m = ctx.PearlEngine.instances[ctx.PearlEngine.instances.length - 1];
    m.emit('event', { type: 'status', hashrate: '5' });
    await flush(30);
    const llm = ctx.LlmManager.instances[0];
    llm.emit('ready', { baseUrl: llm.baseUrl });
    await flush();
    m._running = false;
    m.emit('stopped', 1);
    await flush();
    expect(ctx.sent('miner:stopped')).toEqual([]);
    // And then the model goes too: nothing runs.
    llm.emit('stopped');
    await flush();
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
  });

  // A fleet that stopped on its own was used again: its "was ready" flag hid
  // the error when the next model died before it was ready.
  it('a model that stopped on its own is not reused by the next run', async () => {
    const ctx = await boot();
    ctx.probe.detectVram.mockResolvedValue({ totalMb: 24000, usedMb: 2000 });
    const AUTO = { address: VALID_ADDR, mode: 'auto' };
    ctx.emit('miner:start', AUTO);
    await flush();
    ctx.PearlEngine.instances[ctx.PearlEngine.instances.length - 1].emit('event', { type: 'status', hashrate: '5' });
    await flush(30);
    const first = ctx.LlmManager.instances[0];
    first.emit('ready', { baseUrl: first.baseUrl });
    await flush();
    first.emit('stopped');
    await flush();
    expect(ctx.sent('miner:stopped')).toEqual([]);

    // START again: the miner still runs, and the model comes back on a new fleet.
    ctx.emit('miner:start', Object.assign({ worker: 'again' }, AUTO));
    await flush();
    ctx.PearlEngine.instances[ctx.PearlEngine.instances.length - 1].emit('event', { type: 'status', hashrate: '5' });
    await flush(30);
    expect(ctx.LlmManager.instances).toHaveLength(2);
    ctx.LlmManager.instances[1].emit('stopped', 1);
    await flush();
    expect(ctx.sent('llm:status').pop()).toMatchObject({ error: 'The local LLM stopped before it was ready. See Logs.' });
  });
});

// The model download can't be cancelled, so it goes on after STOP. It must not
// bring the LLM row back to life when it ends.
describe('STOP during the model download', () => {
  afterEach(() => {
    require('../src/main/llmEngineManager').LlmEngineManager.behavior.ensureModel = () => Promise.resolve('/tmp/llm/model.gguf');
  });

  async function downloading() {
    const ctx = await boot();
    const dl = later();
    let progress;
    ctx.LlmEngineManager.behavior.ensureModel = (onProgress) => { progress = onProgress; return dl.p; };
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    progress(10);
    expect(ctx.sent('llm:status').pop().note).toMatch(/^downloading model .* 10%$/);
    ctx.emit('miner:stop');
    return { ctx, dl, progress };
  }

  it('shows no more progress, and no "Starting…", and starts nothing', async () => {
    const { ctx, dl, progress } = await downloading();
    const sentAtStop = ctx.sent('llm:status').length;
    progress(60);
    dl.resolve('/tmp/llm/model.gguf');
    await flush();
    const after = ctx.sent('llm:status').slice(sentAtStop);
    expect(after.every((s) => s.note === null)).toBe(true);
    expect(ctx.LlmManager.instances).toHaveLength(0);
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
  });

  it('a download that fails after STOP shows no error', async () => {
    const { ctx, dl } = await downloading();
    dl.reject(new Error('connection reset'));
    await flush();
    expect(ctx.sent('llm:status').pop()).toMatchObject({ note: null, error: null });
    expect(ctx.sent('miner:log').map((l) => l.line).join('\n')).not.toContain('LLM setup failed');
  });

  it('a STOP while llama-server lists its cards starts nothing', async () => {
    const ctx = await boot();
    const listing = later();
    ctx.probe.detectLlmDevices.mockImplementationOnce(() => listing.p);
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    expect(ctx.probe.detectLlmDevices).toHaveBeenCalled();
    ctx.emit('miner:stop');
    listing.resolve([]);
    await flush();
    expect(ctx.LlmManager.instances).toHaveLength(0);
    expect(ctx.sent('llm:status').pop()).toMatchObject({ note: null });
    expect(ctx.sent('miner:log').map((l) => l.line).join('\n')).not.toContain('local LLM starting');
  });

  // A STOP and a new START move the epoch but leave a session: that START's own
  // run sets the note, so the stale one leaves it alone and starts nothing.
  it('a STOP and a new START while llama-server lists its cards start the model once', async () => {
    const ctx = await boot();
    const listing = later();
    ctx.probe.detectLlmDevices.mockImplementationOnce(() => listing.p);
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    ctx.emit('miner:stop');
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    listing.resolve([]);
    await flush();
    expect(ctx.LlmManager.instances).toHaveLength(1);
    expect(ctx.sent('llm:status').pop()).toMatchObject({ note: 'Starting…' });
  });

  it('a STOP while the app looks for a running server, or reads the cards, starts nothing', async () => {
    const ctx = await boot();
    ctx.emit('miner:start', { mode: 'llm' }); // waiting on the health probe
    ctx.emit('miner:stop');
    await flush();
    expect(ctx.probe.detectGpusVram).not.toHaveBeenCalled();

    const cards = later();
    ctx.probe.detectGpusVram.mockImplementationOnce(() => cards.p);
    ctx.emit('miner:start', { mode: 'llm' });
    await flush();
    ctx.emit('miner:stop');
    cards.resolve([]);
    await flush();
    expect(ctx.LlmEngineManager.instances).toHaveLength(0);
    expect(ctx.LlmManager.instances).toHaveLength(0);
  });
});

// ── Monero on the CPU ────────────────────────────────────────────────────────

describe('CPU mining (Monero)', () => {
  const XMR_ADDR = '87wTMj88rEGV3BFiYXJc2UHeTGmHikMRWAvAskmPgaF3PZxuxonkKaJZsprNmuhM1Aca7P6UbyatGFHkQfUTYgoNN1JxND9';
  const logs = (ctx) => ctx.sent('miner:log').map((l) => l.line);
  const start = async (ctx, extra) => {
    ctx.emit('miner:start', Object.assign({ address: VALID_ADDR, mode: 'mining', worker: 'w1' }, extra));
    await flush();
  };

  // llama-server needs host threads even with every layer on the card, so a
  // prompt holds the CPU miner too (shared/cpuHold).
  it('holds while the local LLM answers a prompt, and lets go when the LLM stops', async () => {
    const ctx = await boot();
    wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
    ctx.probe.detectGpusVram.mockResolvedValue([{ index: 0, name: 'RTX 4090', usedMb: 1000, totalMb: 24000 }]);
    await start(ctx, { mode: 'auto', cpuMining: true, xmrAddress: XMR_ADDR });
    ctx.PearlEngine.instances[0].emit('event', { type: 'status', hashrate: '2.5' });
    await flush(30);
    const cpu = ctx.XmrEngine.instances[0];
    expect(cpu.hold).toHaveBeenLastCalledWith(false);
    ctx.LlmManager.instances[0].emit('busy', true);
    expect(cpu.hold).toHaveBeenLastCalledWith(true);
    expect(logs(ctx)).toContain('cpu: paused while the local LLM answers a prompt');
    // Mining-only stops the LLM: the CPU mines again now.
    await start(ctx, { mode: 'mining', cpuMining: true, xmrAddress: XMR_ADDR });
    await flush(30);
    expect(logs(ctx)).toContain('cpu: mining again');
  });

  it('a prompt with no CPU miner holds nothing', async () => {
    const ctx = await boot();
    wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
    ctx.probe.detectGpusVram.mockResolvedValue([{ index: 0, name: 'RTX 4090', usedMb: 1000, totalMb: 24000 }]);
    await start(ctx, { mode: 'auto' });
    ctx.PearlEngine.instances[0].emit('event', { type: 'status', hashrate: '2.5' });
    await flush(30);
    ctx.LlmManager.instances[0].emit('busy', true);
    expect(logs(ctx)).not.toContain('cpu: paused while the local LLM answers a prompt');
  });

  it('is off by default, and saved settings say so', async () => {
    const ctx = await boot();
    expect(await ctx.invoke('settings:get')).toMatchObject({ cpuMining: false, xmrAddress: '', cpuThreads: 0 });
    await start(ctx);
    expect(ctx.XmrEngine.instances).toHaveLength(0);
    ctx.emit('miner:stop');
    expect(ctx.sent('cpu:stats')).toEqual([]);
  });

  it('mines beside the GPU on the planned threads, shows its numbers, and stops with it', async () => {
    const ctx = await boot({ resourcesPath: '/app/resources' });
    await start(ctx, { region: 'sg', cpuMining: true, xmrAddress: ' ' + XMR_ADDR + ' ', cpuThreads: 0 });
    const cpu = ctx.XmrEngine.instances[0];
    expect(ctx.xmrWorker.findWorker).toHaveBeenCalledWith(expect.objectContaining({ resourcesPath: '/app/resources' }));
    expect(cpu.opts).toMatchObject({
      workerPath: '/app/resources/native/llmjob-xmr-worker', spawnWorker: 'spawnWorker', agent: 'llmjob-earn/0.0.0-test',
    });
    expect(cpu.start).toHaveBeenCalledWith({
      address: XMR_ADDR, worker: 'w1', endpoint: 'sg.monero.herominers.com:1111', threads: 7,
    });

    // Its socket uses the same pool lookup, and a login that worked is saved.
    const net = require('net');
    cpu.opts.connect('de.monero.herominers.com', 1111);
    expect(net.connect).toHaveBeenLastCalledWith({ port: 1111, host: 'de.monero.herominers.com', lookup: expect.any(Function) });
    cpu.emit('authorized', { host: 'de.monero.herominers.com', address: '141.95.126.31', family: 'IPv4' });
    expect(ctx.fs.writeFileSync).toHaveBeenCalledWith(path.join('/tmp/store', 'pool-addresses.json'), expect.stringContaining('141.95.126.31'));

    cpu.emit('log', { level: 'info', line: 'cpu: XMR share accepted' });
    expect(logs(ctx)).toContain('cpu: XMR share accepted');

    // Its line comes on its own channel, at start and on every engine event.
    expect(ctx.sent('cpu:stats')).toHaveLength(1);
    cpu.emit('event', { type: 'status' });
    expect(ctx.sent('cpu:stats').slice(-1)[0]).toEqual({
      state: 'mining', hashrate: '1.85', accepted: 3, rejected: 1, threads: 7, error: null, pool: null,
    });
    // A pool it can't reach shows on the line.
    cpu.poolError = 'can\'t reach the Monero pool: connect ECONNREFUSED';
    cpu.emit('event', { type: 'connect-failed', reason: 'connect ECONNREFUSED', dns: false });
    expect(ctx.sent('cpu:stats').slice(-1)[0].pool).toBe('can\'t reach the Monero pool: connect ECONNREFUSED');
    expect(ctx.sent('miner:stats').slice(-1)[0]).not.toHaveProperty('cpu');
    // One that gave up says why, not why the pool was out.
    cpu.snapshot.mockReturnValueOnce({ state: 'failed', hashrate: 0, accepted: 3, rejected: 1, threads: 7, poolError: cpu.poolError });
    cpu.emit('error', new Error('the CPU miner stopped (exit code 1)'));
    cpu.emit('event', { type: 'status' });
    expect(ctx.sent('cpu:stats').slice(-1)[0]).toMatchObject({
      state: 'failed', error: 'the CPU miner stopped (exit code 1)', pool: null,
    });

    ctx.emit('miner:stop');
    expect(cpu.stop).toHaveBeenCalled();
    expect(ctx.sent('cpu:stats').slice(-1)[0]).toBeNull();
    // A late event from the stopped engine changes nothing.
    const n = ctx.sent('cpu:stats').length;
    cpu.emit('event', { type: 'status' });
    expect(ctx.sent('cpu:stats')).toHaveLength(n);
  });

  it('takes a thread count, capped so a CPU stays free, and the default worker name', async () => {
    const ctx = await boot();
    await start(ctx, { cpuMining: true, xmrAddress: XMR_ADDR, cpuThreads: 3, worker: '' });
    expect(ctx.XmrEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({ threads: 3, worker: 'rig01' }));
    ctx.emit('miner:stop');

    await start(ctx, { cpuMining: true, xmrAddress: XMR_ADDR, cpuThreads: 64 });
    expect(ctx.XmrEngine.instances[1].start).toHaveBeenCalledWith(expect.objectContaining({ threads: 7 }));
    expect(logs(ctx)).toContain('cpu: 64 threads asked for; running 7 so one of the 8 CPUs stays free for the GPU miner');
  });

  it('says why it does not mine: a bad address, or a computer it is off on', async () => {
    const ctx = await boot();
    await start(ctx, { cpuMining: true, xmrAddress: XMR_ADDR.slice(0, -1) + '8' });
    expect(ctx.XmrEngine.instances).toHaveLength(0);
    expect(logs(ctx)).toContain('cpu: not mining Monero: Monero address: the checksum does not match: check for a typo');
    expect(ctx.sent('cpu:stats').slice(-1)[0]).toEqual({
      state: 'stopped', hashrate: '0.00', accepted: 0, rejected: 0, threads: 0,
      error: 'Monero address: the checksum does not match: check for a typo', pool: null,
    });
    ctx.emit('miner:stop');

    const ctx2 = loadMain({ before: (c) => c.cpuFacts.readCpuFacts.mockReturnValue({ cpus: 4, memoryBytes: 16 * 2 ** 30 }) });
    ctx2.electron._fireReady();
    await flush();
    await start(ctx2, { cpuMining: true, xmrAddress: XMR_ADDR });
    expect(ctx2.XmrEngine.instances).toHaveLength(0);
    expect(logs(ctx2)).toContain('cpu: not mining Monero: off by default with 4 CPUs (it turns on by itself above 4 CPUs and 8 GB); set a thread count to mine anyway');
    expect(ctx2.sent('cpu:stats').slice(-1)[0]).toMatchObject({ state: 'stopped', error: expect.stringMatching(/^off by default/) });
    expect((await ctx2.invoke('config:get')).cpu).toEqual({
      available: 4, auto: 0, canMine: true, worker: true,
      reason: 'off by default with 4 CPUs (it turns on by itself above 4 CPUs and 8 GB); set a thread count to mine anyway',
    });
    // A build with no worker (macOS, or one CI built without it) says so.
    ctx2.xmrWorker.findWorker.mockReturnValueOnce(null);
    expect((await ctx2.invoke('config:get')).cpu.worker).toBe(false);
  });

  it('shows why the CPU miner stopped, until mining stops', async () => {
    const ctx = await boot();
    ctx.XmrEngine.noWorker = true;
    await start(ctx, { cpuMining: true, xmrAddress: XMR_ADDR });
    expect(logs(ctx).filter((l) => l === 'cpu: there is no CPU miner (llmjob-xmr-worker) beside the app.')).toHaveLength(1);
    expect(ctx.sent('cpu:stats').slice(-1)[0]).toMatchObject({
      state: 'stopped', error: 'there is no CPU miner (llmjob-xmr-worker) beside the app.',
    });
    ctx.emit('miner:stop');
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
    expect(ctx.sent('cpu:stats').slice(-1)[0]).toBeNull();
  });

  // The CLI mines Monero whatever the mode. So does the app: a START that runs
  // no GPU miner (LLM mode, or no Pearl address) still runs the CPU miner.
  it('mines in LLM mode, and with no Pearl address, and keeps the START while it runs', async () => {
    const ctx = await boot();
    // The card has no room for the model, so the LLM never starts.
    ctx.probe.detectGpusVram.mockResolvedValue([{ index: 0, name: 'gpu', usedMb: 4000, totalMb: 8000 }]);
    await start(ctx, { mode: 'llm', cpuMining: true, xmrAddress: XMR_ADDR });
    expect(ctx.PearlEngine.instances).toHaveLength(0);
    expect(ctx.XmrEngine.instances).toHaveLength(1);
    expect(ctx.XmrEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({ threads: 7 }));
    expect(ctx.sent('cpu:stats').slice(-1)[0]).toMatchObject({ state: 'mining' });
    expect(ctx.sent('miner:stopped')).toEqual([]);
    ctx.emit('miner:stop');
    expect(ctx.XmrEngine.instances[0].stop).toHaveBeenCalled();

    // Mining mode with no Pearl address: no GPU miner, no LLM, the CPU miner.
    await start(ctx, { address: '', mode: 'mining', cpuMining: true, xmrAddress: XMR_ADDR });
    expect(ctx.PearlEngine.instances).toHaveLength(0);
    expect(ctx.XmrEngine.instances[1].isRunning()).toBe(true);
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
    ctx.emit('miner:stop');

    // A CPU miner that could not start holds nothing up.
    ctx.XmrEngine.noWorker = true;
    await start(ctx, { mode: 'llm', cpuMining: true, xmrAddress: XMR_ADDR });
    expect(ctx.sent('miner:stopped')).toHaveLength(3);
  });

  it('keeps an LLM-mode START going when the model stops, while the CPU mines', async () => {
    const ctx = await boot();
    wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
    ctx.probe.detectVram.mockResolvedValue({ totalMb: 24000, usedMb: 1000 });
    await start(ctx, { mode: 'llm', cpuMining: true, xmrAddress: XMR_ADDR });
    const llm = ctx.LlmManager.instances[0];
    llm.emit('stopped');
    await flush();
    expect(ctx.sent('miner:stopped')).toEqual([]);
    expect(ctx.XmrEngine.instances[0].isRunning()).toBe(true);
  });

  // The CPU engine stopped itself (code 1). With nothing else running, the
  // START used to stay on STOP with nothing mining.
  it('a CPU miner that gives up ends a START it was all of, and still says why', async () => {
    const ctx = await boot();
    await start(ctx, { address: '', mode: 'mining', cpuMining: true, xmrAddress: XMR_ADDR });
    const cpu = ctx.XmrEngine.instances[0];
    cpu.running = false;
    cpu.emit('error', new Error('the CPU miner stopped (exit code 1)'));
    cpu.emit('stopped', 1);
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
    expect(ctx.sent('cpu:stats').slice(-1)[0]).toMatchObject({
      state: 'stopped', error: 'the CPU miner stopped (exit code 1)',
    });
    // The next START starts it again, with no old error.
    await start(ctx, { address: '', mode: 'mining', cpuMining: true, xmrAddress: XMR_ADDR });
    expect(ctx.XmrEngine.instances).toHaveLength(2);
    expect(ctx.sent('cpu:stats').slice(-1)[0]).toMatchObject({ state: 'mining', error: null });
  });

  it('a CPU miner that gives up beside the GPU miner leaves the START running', async () => {
    const ctx = await boot();
    await start(ctx, { cpuMining: true, xmrAddress: XMR_ADDR });
    const cpu = ctx.XmrEngine.instances[0];
    cpu.running = false;
    cpu.emit('stopped', 1);
    expect(ctx.sent('miner:stopped')).toEqual([]);
    // A stop we asked for, and a late one from an engine let go of, end nothing.
    cpu.emit('stopped', 0);
    ctx.emit('miner:stop');
    cpu.emit('stopped', 1);
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
  });

  // RAM and the Monero hashrate are the machine's, so every card's board row
  // carries the same values. Once the CPU miner has given up its hashrate is
  // null, which the board must not read as mining at 0 H/s.
  it('puts the machine\'s RAM, and its hashrate while it runs, on every board row', async () => {
    // main.js reads the real os module, the same object as this one.
    const os = require('os');
    const total = jest.spyOn(os, 'totalmem').mockReturnValue(32 * 2 ** 30);
    const free = jest.spyOn(os, 'freemem').mockReturnValue(20 * 2 ** 30);
    // No container memory limit, whatever the machine running the tests has.
    const limit = jest.spyOn(process, 'constrainedMemory').mockReturnValue(0);
    try {
      const ctx = await boot();
      ctx.probe.detectGpusVram.mockResolvedValue([
        { index: 0, name: 'RTX 4090', usedMb: 2000, totalMb: 24564 },
        { index: 1, name: 'RTX 4090', usedMb: 2000, totalMb: 24564 },
      ]);
      await start(ctx, { cpuMining: true, xmrAddress: XMR_ADDR });
      const reporter = ctx.interval(ctx.config.NETWORK.reportIntervalMs);
      const rows = () => ctx.probe.postMinerReport.mock.calls
        .map((c) => [c[0].worker, c[0].ramUsedMb, c[0].ramTotalMb, c[0].xmrHashrate]);

      ctx.probe.postMinerReport.mockClear();
      reporter.fn();
      await flush();
      expect(rows()).toEqual([
        ['w1/gpu0', 12288, 32768, 1845.2],
        ['w1/gpu1', 12288, 32768, 1845.2],
      ]);

      ctx.XmrEngine.instances[0].running = false;   // it gave up on its own
      ctx.probe.postMinerReport.mockClear();
      reporter.fn();
      await flush();
      expect(rows().map((r) => r[3])).toEqual([null, null]);
    } finally {
      total.mockRestore();
      free.mockRestore();
      limit.mockRestore();
    }
  });

  it('a START that turns it off stops the one running', async () => {
    const ctx = await boot();
    await start(ctx, { cpuMining: true, xmrAddress: XMR_ADDR });
    await start(ctx, { cpuMining: false, xmrAddress: XMR_ADDR });
    expect(ctx.XmrEngine.instances[0].stop).toHaveBeenCalled();
    expect(ctx.sent('cpu:stats').slice(-1)[0]).toBeNull();
  });

  describe('with idle-only on', () => {
    const watcher = (ctx) => ctx.timers.intervals.find((h) => h.fn.name === 'checkIdle');
    const idle = (ctx, state) => ctx.electron.powerMonitor.getSystemIdleState.mockReturnValue(state);

    // A Monero-only START: no Pearl address, no LLM. The first pause used to
    // end it, because nothing ran while paused.
    it('keeps a Monero-only START through a pause', async () => {
      const ctx = await boot({ before: withPrefs({ mineWhenIdle: true }) });
      await start(ctx, { address: '', mode: 'mining', cpuMining: true, xmrAddress: XMR_ADDR });
      expect(ctx.sent('miner:idle')).toEqual([{ paused: true, idleAfterSec: 300 }]);
      expect(ctx.sent('miner:stopped')).toEqual([]);
      expect(watcher(ctx)).toBeDefined();
      idle(ctx, 'idle');
      watcher(ctx).fn();
      await flush();
      expect(ctx.XmrEngine.instances).toHaveLength(1);
      expect(ctx.XmrEngine.instances[0].isRunning()).toBe(true);
      idle(ctx, 'active');
      watcher(ctx).fn();
      await flush();
      expect(ctx.sent('miner:stopped')).toEqual([]);
    });

    it('waits for the computer to be idle, and stops when someone is back', async () => {
      const ctx = await boot({ before: withPrefs({ mineWhenIdle: true }) });
      await start(ctx, { cpuMining: true, xmrAddress: XMR_ADDR });
      expect(ctx.XmrEngine.instances).toHaveLength(0);
      idle(ctx, 'idle');
      watcher(ctx).fn();
      await flush();
      expect(ctx.XmrEngine.instances).toHaveLength(1);
      idle(ctx, 'active');
      watcher(ctx).fn();
      await flush();
      expect(ctx.XmrEngine.instances[0].stop).toHaveBeenCalled();
      expect(ctx.sent('cpu:stats').slice(-1)[0]).toBeNull();
      expect(ctx.XmrEngine.instances).toHaveLength(1);
    });

    // LLM mode runs no GPU miner, but the CPU miner is mining all the same.
    it('pauses an LLM-mode START that mines on the CPU, and a resume mid-download starts only the CPU miner', async () => {
      const ctx = await boot({ before: withPrefs({ mineWhenIdle: true }) });
      let release;
      ctx.LlmEngineManager.behavior.ensureModel = () => new Promise((r) => { release = r; });
      await start(ctx, { mode: 'llm', cpuMining: true, xmrAddress: XMR_ADDR });
      expect(ctx.sent('miner:idle')).toEqual([{ paused: true, idleAfterSec: 300 }]);
      expect(ctx.XmrEngine.instances).toHaveLength(0);
      idle(ctx, 'idle');
      watcher(ctx).fn();
      await flush();
      expect(ctx.XmrEngine.instances).toHaveLength(1);
      expect(ctx.PearlEngine.instances).toHaveLength(0);
      release('/tmp/llm/model.gguf');
      await flush();
      ctx.LlmEngineManager.behavior.ensureModel = () => Promise.resolve('/tmp/llm/model.gguf');
    });
  });

  // A START that runs the GPU miner again (here after its core failed) must
  // not start a second CPU miner beside the first.
  it('does not start a second CPU miner beside a running one', async () => {
    const ctx = await boot();
    ctx.PearlEngine.startError = new Error('no core');
    await start(ctx, { cpuMining: true, xmrAddress: XMR_ADDR });
    ctx.PearlEngine.startError = null;
    await start(ctx, { cpuMining: true, xmrAddress: XMR_ADDR, mode: 'auto' });
    expect(ctx.PearlEngine.instances.length).toBeGreaterThan(1);
    expect(ctx.XmrEngine.instances).toHaveLength(1);
  });

  it('checks Monero addresses and reads the balance from HeroMiners\' Monero pool', async () => {
    const ctx = loadMain();
    expect(await ctx.invoke('xmr:check', XMR_ADDR)).toEqual({ ok: true, kind: 'subaddress' });
    expect(await ctx.invoke('xmr:check', 'nope')).toEqual({ ok: false, error: 'not a Monero address' });

    ctx.io.getJson.mockResolvedValueOnce({ stats: { balance: '12500000000', paid: '0' } });
    expect(await ctx.invoke('xmr:balance', XMR_ADDR)).toEqual({ pending: 0.0125, paid: 0, earned: 0.0125, usd: null });
    expect(ctx.io.getJson).toHaveBeenCalledWith(
      'https://monero.herominers.com/api/stats_address?address=' + XMR_ADDR + '&longpoll=false');
    // No balance yet: the pool leaves the field out.
    ctx.io.getJson.mockResolvedValueOnce({ stats: { shares_good: 12 } });
    expect((await ctx.invoke('xmr:balance', XMR_ADDR)).earned).toBe(0);

    expect(await ctx.invoke('xmr:balance', 'nope')).toBeNull();
    ctx.io.getJson.mockRejectedValueOnce(new Error('offline'));
    expect(await ctx.invoke('xmr:balance', XMR_ADDR)).toBeNull();
    ctx.io.getJson.mockResolvedValueOnce(null);
    expect(await ctx.invoke('xmr:balance', XMR_ADDR)).toBeNull();
  });

  // On Kryptex the coins are Kryptex's, and the price is still HeroMiners'.
  it('reads the Monero balance from Kryptex when Settings picks it', async () => {
    const STATS = 'https://monero.herominers.com/api/stats';
    const KX = 'https://pool.kryptex.com/xmr/api/v1/miner/payouts/' + XMR_ADDR + '/stats';
    let ctx = loadMain();
    ctx.io.getJson.mockImplementation((url) => Promise.resolve(url === STATS
      ? { pool: { price: { usd: '600.00' } } } : url === KX ? { paid: 1, unpaid: 0.5 } : null));
    expect(await ctx.invoke('xmr:balance', XMR_ADDR, 'kryptex')).toEqual({ pending: 0.5, paid: 1, earned: 1.5, usd: 900 });
    // Without a price, the coins alone.
    ctx = loadMain();
    ctx.io.getJson.mockImplementation((url) => Promise.resolve(url === KX ? { paid: 0, unpaid: 0.25 } : null));
    expect(await ctx.invoke('xmr:balance', XMR_ADDR, 'kryptex')).toEqual({ pending: 0.25, paid: 0, earned: 0.25, usd: null });
  });

  // One pick for both coins: Monero mines on the pool and server Pearl does.
  it('mines Monero on the pool and server picked for Pearl', async () => {
    const ctx = await boot();
    await start(ctx, { region: 'sg', pool: 'kryptex', cpuMining: true, xmrAddress: XMR_ADDR });
    expect(ctx.XmrEngine.instances[0].start).toHaveBeenCalledWith(
      expect.objectContaining({ endpoint: 'xmr-sg.kryptex.network:7029' }));
  });

  // Its dollar figure for Settings: the pool's own XMR price, from /api/stats,
  // read at most every 10 minutes like the PRL price.
  it('prices the Monero balance with the pool XMR price, read at most every 10 minutes', async () => {
    const ctx = loadMain();
    const STATS = 'https://monero.herominers.com/api/stats';
    let price = { pool: { price: { usd: '600.00' } } };
    // 2 XMR on the pool.
    ctx.io.getJson.mockImplementation((url) => (url !== STATS ? Promise.resolve({ stats: { balance: '2000000000000', paid: '0' } })
      : price ? Promise.resolve(price) : Promise.reject(new Error('offline'))));
    const now = jest.spyOn(Date, 'now').mockReturnValue(1e12);
    try {
      expect((await ctx.invoke('xmr:balance', XMR_ADDR)).usd).toBe(1200);
      price = { pool: { price: { usd: '700.00' } } };
      expect((await ctx.invoke('xmr:balance', XMR_ADDR)).usd).toBe(1200);
      expect(ctx.io.getJson.mock.calls.filter(([u]) => u === STATS)).toHaveLength(1);
      now.mockReturnValue(1e12 + 10 * 60 * 1000);
      expect((await ctx.invoke('xmr:balance', XMR_ADDR)).usd).toBe(1400);
      // A failed read keeps the last price.
      now.mockReturnValue(1e12 + 30 * 60 * 1000);
      price = null;
      expect((await ctx.invoke('xmr:balance', XMR_ADDR)).usd).toBe(1400);
      expect(ctx.io.getJson.mock.calls.filter(([u]) => u === STATS)).toHaveLength(3);
    } finally {
      now.mockRestore();
    }
  });
});

// While the LLM co-runs with the miner, a prompt hands its card to the LLM: the
// miner pauses that card and mines on it again after (shared/promptPause, where
// the timing is tested). Here: the app wires the busy signal to the miner, says
// so in the log, and lets go when the LLM stops.
describe('mining pauses while the local LLM answers a prompt', () => {
  const lines = (ctx) => ctx.sent('miner:log').map((l) => l.line);
  async function coRunning(ctx) {
    wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
    ctx.probe.detectGpusVram.mockResolvedValue([{ index: 0, name: 'RTX 4090', usedMb: 1000, totalMb: 24000 }]);
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
    await flush();
    const miner = ctx.PearlEngine.instances[0];
    miner.emit('event', { type: 'status', hashrate: '2.5' });
    await flush(30);
    return { miner, llm: ctx.LlmManager.instances[0] };
  }
  afterEach(() => { require('../src/main/pearlEngine').PearlEngine.noCards = false; });

  it('pauses the card the prompt runs on, and mines on it again at once when the LLM stops', async () => {
    const ctx = await boot();
    const { miner, llm } = await coRunning(ctx);
    llm.emit('busy', true);
    expect(miner.pauseCards).toHaveBeenCalledWith([0]);
    expect(lines(ctx)).toContain('mining paused on GPU 0 while the local LLM answers a prompt');

    // Mining-only stops the LLM. Nothing is left to answer a prompt, so the
    // card mines again now rather than after the usual wait.
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining' });
    await flush(30);
    expect(miner.resumeCards).toHaveBeenCalledWith([0]);
    expect(lines(ctx)).toContain('mining resumed on GPU 0');
  });

  // The app sends the model a "Say hello." the moment it is ready, to fill in
  // the Mine tab's tok/s. Mining pauses for it, so the figure is the card's own
  // speed, but starts again as soon as it ends: the usual 10s wait showed
  // Pearl and $/day at 0 for ten seconds on every START. The next prompt, a
  // real one, waits the usual time.
  it("pauses for the app's own warm-up prompt only until it ends", async () => {
    const ctx = await boot();
    const { miner, llm } = await coRunning(ctx);
    ctx.io.streamChatCompletion.mockClear();
    ctx.io.streamChatCompletion.mockReturnValueOnce({ done: new Promise(() => {}), cancel: jest.fn() });
    llm.emit('ready', { baseUrl: llm.baseUrl });
    await flush();
    expect(ctx.io.streamChatCompletion.mock.calls[0][1].messages[0].content).toBe('Say hello.');
    // Timers here are captured, not run: the resume is the one queued last.
    const resumeTimer = () => ctx.timers.timeouts.filter((h) => h.ms === 0 || h.ms === 10000).pop();
    llm.emit('busy', true);
    expect(miner.pauseCards).toHaveBeenCalledWith([0]);
    ctx.interval(1000).fn();
    expect(ctx.sent('miner:stats').slice(-1)[0].llmPaused).toBe(true);
    llm.emit('busy', false);
    expect(resumeTimer().ms).toBe(0);
    resumeTimer().fn();
    expect(miner.resumeCards).toHaveBeenCalledWith([0]);
    ctx.interval(1000).fn();
    expect(ctx.sent('miner:stats').slice(-1)[0].llmPaused).toBe(false);
    llm.emit('busy', true);
    llm.emit('busy', false);
    expect(resumeTimer().ms).toBe(10000);
  });

  it('a miner that starts while a prompt runs starts with that card paused', async () => {
    const ctx = await boot();
    const { miner, llm } = await coRunning(ctx);
    llm.emit('busy', true);
    // Idle-only style: the miner goes and a new one comes back mid-prompt.
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'llm' });
    await flush(30);
    expect(miner.isRunning()).toBe(false);
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
    await flush(30);
    const again = ctx.PearlEngine.instances[1];
    expect(again).toBeTruthy();
    expect(again.pauseCards).toHaveBeenCalledWith([0]);
  });

  it('in LLM-only mode a prompt pauses nothing and says nothing', async () => {
    const ctx = await boot();
    wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
    ctx.emit('miner:start', { mode: 'llm' });
    await flush(30);
    ctx.LlmManager.instances[0].emit('busy', true);
    expect(ctx.PearlEngine.instances).toHaveLength(0);
    expect(lines(ctx).some((l) => l.startsWith('mining paused'))).toBe(false);
  });

  it('STOP mid-prompt stops the miner and the LLM, and resumes nothing on a miner that is gone', async () => {
    const ctx = await boot();
    const { miner, llm } = await coRunning(ctx);
    llm.emit('busy', true);
    ctx.emit('miner:stop');
    await flush();
    expect(miner.stop).toHaveBeenCalled();
    expect(miner.resumeCards).not.toHaveBeenCalled();
    // And the log does not claim it did.
    expect(lines(ctx).some((l) => l.startsWith('mining resumed'))).toBe(false);
  });

  it('pauses the card the model really loaded on, not the one it was planned for', async () => {
    const ctx = await boot();
    wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
    ctx.probe.detectGpusVram.mockResolvedValue([
      { index: 0, name: 'RTX 4090', usedMb: 1000, totalMb: 24000 },
      { index: 1, name: 'RTX 4090', usedMb: 1000, totalMb: 24000 },
    ]);
    ctx.probe.detectPciBusIds.mockResolvedValue({ 0: '00000000:01:00.0', 1: '00000000:02:00.0' });
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
    await flush();
    const miner = ctx.PearlEngine.instances[0];
    miner.emit('event', { type: 'status', hashrate: '2.5' });
    await flush(30);
    // Started for card 0, but Vulkan put it on the card at bus 02, nvidia-smi's 1.
    const llm = ctx.LlmManager.instances[0];
    llm.deviceBusId = '0000:02:00.0';
    llm.emit('busy', true);
    expect(miner.pauseCards).toHaveBeenCalledWith([1]);
    // An instance that never said where it loaded, on a two-card rig: left alone.
    miner.pauseCards.mockClear();
    llm.deviceBusId = null;
    llm.emit('busy', false);
    llm.emit('busy', true);
    expect(miner.pauseCards).not.toHaveBeenCalled();
  });

  // Two 4090s, which Vulkan lists the other way round. The probe's bus ids put
  // the model on the planned card, and a prompt pauses that card.
  it('pauses the card matched by bus id when the server never says', async () => {
    const ctx = await boot();
    wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
    ctx.probe.detectGpusVram.mockResolvedValue([
      { index: 0, name: 'RTX 4090', usedMb: 1000, totalMb: 24000 },
      { index: 1, name: 'RTX 4090', usedMb: 1000, totalMb: 24000 },
    ]);
    ctx.probe.detectPciBusIds.mockResolvedValue({ 0: '00000000:01:00.0', 1: '00000000:02:00.0' });
    ctx.probe.detectLlmDevices.mockResolvedValue([
      { device: 'Vulkan0', name: 'RTX 4090', busId: '0000:02:00.0' },
      { device: 'Vulkan1', name: 'RTX 4090', busId: '0000:01:00.0' },
    ]);
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
    await flush();
    const miner = ctx.PearlEngine.instances[0];
    miner.emit('event', { type: 'status', hashrate: '2.5' });
    await flush(30);
    const llm = ctx.LlmManager.instances[0];
    expect(llm.start).toHaveBeenCalledWith(expect.objectContaining({ mainGpu: 0, device: 'Vulkan1' }));
    llm.emit('busy', true);
    expect(miner.pauseCards).toHaveBeenCalledWith([0]);
  });

  // An AMD rig: no nvidia-smi, so no cards and no bus ids, and PEARL_GPU_INDEX
  // names two mining cards.
  const amdRig = (ctx) => {
    process.env.PEARL_GPU_INDEX = '0,1';
    ctx.probe.detectGpusVram.mockResolvedValue([]);
    ctx.probe.detectPciBusIds.mockResolvedValue({});
    ctx.probe.detectMinerGpus.mockResolvedValue([{ index: 0, name: 'AMD' }, { index: 1, name: 'AMD' }]);
  };
  let gpuIndexBefore;
  beforeEach(() => { gpuIndexBefore = process.env.PEARL_GPU_INDEX; });
  afterEach(() => {
    if (gpuIndexBefore === undefined) delete process.env.PEARL_GPU_INDEX;
    else process.env.PEARL_GPU_INDEX = gpuIndexBefore;
  });

  it('with no bus ids and several mining cards, a prompt pauses nothing', async () => {
    const ctx = await boot();
    wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
    amdRig(ctx);
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
    await flush();
    const miner = ctx.PearlEngine.instances[0];
    miner.emit('event', { type: 'status', hashrate: '2.5' });
    await flush(30);
    ctx.LlmManager.instances[0].emit('busy', true);
    expect(miner.pauseCards).not.toHaveBeenCalled();
  });

  // The count is read when the LLM starts, with the bus ids. Read when the miner
  // started, a prompt spanning that start was paused at one end (when the rig
  // looked like one card) and never resumed at the other, until the 10-minute cap.
  it('a prompt that spans the miner starting maps to the same card at both ends', async () => {
    const ctx = await boot();
    wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
    amdRig(ctx);
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'llm' });
    await flush(30);
    const llm = ctx.LlmManager.instances[0];
    llm.emit('busy', true);
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
    await flush(30);
    const miner = ctx.PearlEngine.instances[0];
    expect(miner).toBeTruthy();
    llm.emit('busy', false);
    expect(miner.pauseCards).not.toHaveBeenCalled();
    expect(lines(ctx).some((l) => /busy for 10 minutes/.test(l))).toBe(false);
  });

  // The same rig with PEARL_GPU_INDEX unset: the miner plans from the OS's
  // count, and so does the count here. It used to be 0, and every prompt paused
  // both cards.
  const amdOs = (ctx, n) => {
    delete process.env.PEARL_GPU_INDEX;
    ctx.probe.detectGpusVram.mockResolvedValue([]);
    ctx.probe.detectPciBusIds.mockResolvedValue({});
    const R9700 = { name: 'AMD Radeon AI PRO R9700' };
    ctx.probe.detectGpuInfo.mockResolvedValue({ name: R9700.name, count: n, amd: Array(n).fill(R9700) });
  };

  it('with two AMD cards the OS lists, a prompt pauses nothing', async () => {
    const ctx = await boot({ platform: 'win32' });
    wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
    amdOs(ctx, 2);
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
    await flush();
    const miner = ctx.PearlEngine.instances[0];
    expect(miner.start).toHaveBeenCalledWith(expect.objectContaining({ gpus: [{ index: 0, name: null }, { index: 1, name: null }] }));
    miner.emit('event', { type: 'status', hashrate: '2.5' });
    await flush(30);
    ctx.LlmManager.instances[0].emit('busy', true);
    expect(miner.pauseCards).not.toHaveBeenCalled();
  });

  // The LLM shares the one card, so it still gets the card for each prompt.
  it('with one AMD card, a prompt still pauses it', async () => {
    const ctx = await boot({ platform: 'win32' });
    wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
    amdOs(ctx, 1);
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
    await flush();
    const miner = ctx.PearlEngine.instances[0];
    miner.emit('event', { type: 'status', hashrate: '2.5' });
    await flush(30);
    ctx.LlmManager.instances[0].emit('busy', true);
    expect(miner.pauseCards).toHaveBeenCalledWith(null);
  });

  // The OS lists two, but HIP has one: an old Radeon it has no code for fails on
  // its own, and one card mines. The LLM, started after the miner, counts the
  // cards that started, so that card still pauses for each prompt.
  it('with two AMD cards planned and one started, a prompt still pauses it', async () => {
    const ctx = await boot({ platform: 'win32' });
    wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
    amdOs(ctx, 2);
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
    await flush();
    const miner = ctx.PearlEngine.instances[0];
    expect(miner.start).toHaveBeenCalledWith(expect.objectContaining({ gpus: [{ index: 0, name: null }, { index: 1, name: null }] }));
    miner.cardCount.mockReturnValue(1);
    miner.emit('event', { type: 'status', hashrate: '2.5' });
    await flush(30);
    ctx.LlmManager.instances[0].emit('busy', true);
    expect(miner.pauseCards).toHaveBeenCalledWith(null);
  });

  // An LLM started before the miner (LLM mode, then auto) counts the same cards.
  it('counts the OS\'s AMD cards when the LLM starts first', async () => {
    const ctx = await boot();
    wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
    amdOs(ctx, 2);
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'llm' });
    await flush(30);
    const llm = ctx.LlmManager.instances[0];
    llm.emit('busy', true);
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'auto' });
    await flush(30);
    llm.emit('busy', false);
    expect(ctx.PearlEngine.instances[0].pauseCards).not.toHaveBeenCalled();
  });

  // macOS mines nothing and its GPU probe is slow, so the LLM's start asks nothing.
  it('asks macOS nothing about AMD cards when the LLM starts', async () => {
    const ctx = await boot({ platform: 'darwin' });
    wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
    ctx.probe.detectGpuInfo.mockClear();
    ctx.emit('miner:start', { mode: 'llm' });
    await flush(30);
    expect(ctx.LlmManager.instances).toHaveLength(1);
    expect(ctx.probe.detectGpuInfo).not.toHaveBeenCalled();
  });

  it('says nothing when the prompt runs on a card that is not mining', async () => {
    const ctx = await boot();
    const { miner, llm } = await coRunning(ctx);
    require('../src/main/pearlEngine').PearlEngine.noCards = true;
    llm.emit('busy', true);
    expect(miner.pauseCards).toHaveBeenCalled();
    expect(lines(ctx).some((l) => l.startsWith('mining paused'))).toBe(false);
  });
});

// Settings → GPU Coin set to Quantus: START mines Quantus with the core for the
// rig's cards, on the pool and server picked, and nothing of Pearl's runs.
describe('Quantus (Settings → GPU Coin)', () => {
  const { encodeQuantusAddress } = require('../src/shared/quantus/address');
  const Q_ADDR = encodeQuantusAddress(Buffer.alloc(32, 7));
  const quantusStart = (extra) => Object.assign({
    coin: 'quantus', quantusAddress: Q_ADDR, address: VALID_ADDR, mode: 'auto', worker: 'w1', region: 'us2', pool: 'herominers',
  }, extra);
  const engines = () => require('../src/main/quantusEngine').QuantusEngine.instances;
  const loader = () => require('../src/main/quantusCore').quantusCoreFactory;
  const lines = (ctx) => ctx.sent('miner:log').map((l) => l.line);
  let gpuIndexBefore;
  beforeEach(() => { gpuIndexBefore = process.env.PEARL_GPU_INDEX; delete process.env.PEARL_GPU_INDEX; });
  afterEach(() => {
    if (gpuIndexBefore === undefined) delete process.env.PEARL_GPU_INDEX;
    else process.env.PEARL_GPU_INDEX = gpuIndexBefore;
  });

  it('mines Quantus on an NVIDIA rig with the CUDA core, to its address, with no Pearl and no local LLM', async () => {
    const ctx = await boot({ resourcesPath: '/app/resources' });
    ctx.probe.detectMinerGpus.mockResolvedValue([{ index: 0, name: 'NVIDIA GeForce RTX 4090' }]);
    const smi = [{ index: 0, major: 8, minor: 9, driverMajor: 610 }];
    ctx.probe.detectCudaCards.mockResolvedValue(smi);
    ctx.emit('miner:start', quantusStart());
    await flush(30);
    expect(ctx.PearlEngine.instances).toHaveLength(0);
    expect(engines()).toHaveLength(1);
    const engine = engines()[0];
    // nvidia-smi's list goes to the loader, which picks the CUDA 12.8 or 13 core from it as the Pearl loader does.
    expect(loader()).toHaveBeenCalledWith(expect.objectContaining({ resourcesPath: '/app/resources', vendor: 'nvidia', cards: smi, gpus: [] }));
    expect(engine.opts.factory).toEqual({ label: 'quantus_cuda', devices: [{ index: 0, name: 'NVIDIA GeForce RTX 4090' }] });
    // Through the app's miner parts: its agent, and the shared pool lookup.
    expect(engine.opts.agent).toBe('llmjob-earn/0.0.0-test');
    expect(engine.start).toHaveBeenCalledWith({ address: Q_ADDR, worker: 'w1', endpoint: 'us2.quantus.herominers.com:1155', cards: null });
    // Auto runs no model beside Quantus, and the session stands on the miner.
    expect(ctx.LlmManager.instances).toHaveLength(0);
    expect(ctx.sent('miner:stopped')).toHaveLength(0);
    // The engine says where it connects; main doesn't name Pearl's pool.
    expect(lines(ctx).some((l) => l.startsWith('connecting to'))).toBe(false);
    // The core's lines reach the log.
    loader().mock.calls[0][0].log('info', 'Quantus core: quantus_cuda.node · 1 card');
    expect(lines(ctx)).toContain('Quantus core: quantus_cuda.node · 1 card');
  });

  it('reads in MH/s with no $/day, and reports a Quantus row to the board', async () => {
    const ctx = await boot();
    ctx.emit('miner:start', quantusStart());
    await flush(30);
    // The first report goes out at START: the Quantus address, and the coin.
    const rows = () => ctx.probe.postMinerReport.mock.calls.map((c) => c[0]);
    expect(rows()).toContainEqual(expect.objectContaining({ address: Q_ADDR, coin: 'quantus', worker: 'w1' }));
    engines()[0].emit('event', { type: 'status', gpuIndex: 0, hashrate: 9.9174e8, accepted: 3, rejected: 0, gpu: 'NVIDIA GeForce RTX 4090', coin: 'quantus' });
    ctx.interval(1000).fn();
    const view = ctx.sent('miner:stats').pop();
    expect(view).toMatchObject({ total: '991.7', estDay: '—', acceptedLabel: '3', gpu: 'NVIDIA GeForce RTX 4090' });
    // The next report carries the card's rate in H/s.
    ctx.probe.postMinerReport.mockClear();
    ctx.interval(ctx.config.NETWORK.reportIntervalMs).fn();
    await flush();
    expect(rows()).toContainEqual(expect.objectContaining({ coin: 'quantus', hashrate: 9.9174e8, accepted: 3 }));
    // STOP stops it.
    ctx.emit('miner:stop');
    await flush();
    expect(engines()[0].stop).toHaveBeenCalled();
  });

  it('a Pearl START still reads in TH/s with its $/day, as before', async () => {
    const ctx = await boot();
    ctx.emit('miner:start', { address: VALID_ADDR, mode: 'mining', coin: 'pearl', quantusAddress: Q_ADDR });
    await flush();
    expect(engines()).toHaveLength(0);
    expect(ctx.PearlEngine.instances).toHaveLength(1);
    ctx.PearlEngine.instances[0].emit('event', { type: 'status', gpuIndex: 0, hashrate: 337.7, accepted: 1 });
    ctx.interval(1000).fn();
    const view = ctx.sent('miner:stats').pop();
    expect(view.total).toBe('337.7');
    expect(view.estDay).toMatch(/^\$/);
    expect(lines(ctx).some((l) => l.startsWith('connecting to'))).toBe(true);
  });

  it('picks the core by the rig\'s cards: HIP on AMD, SYCL on Intel Arc, the loader\'s own order when nothing says', async () => {
    const R9700 = { name: 'AMD Radeon AI PRO R9700' };
    const A750 = { name: 'Intel(R) Arc(TM) A750 Graphics' };
    for (const [info, vendor] of [
      [{ name: R9700.name, count: 2, amd: [R9700, R9700] }, 'amd'],
      [{ name: A750.name, count: 2, amd: [], intel: [A750, A750] }, 'intel'],
      [null, null],
    ]) {
      const ctx = await boot();
      ctx.probe.detectGpuInfo.mockResolvedValue(info);
      ctx.emit('miner:start', quantusStart());
      await flush(30);
      expect(loader()).toHaveBeenLastCalledWith(expect.objectContaining({ vendor }));
      expect(engines()).toHaveLength(1);
    }
  });

  it('mines only the cards PEARL_GPU_INDEX names, and on the Kryptex server picked', async () => {
    process.env.PEARL_GPU_INDEX = '1';
    const ctx = await boot();
    ctx.probe.detectMinerGpus.mockResolvedValue([{ index: 1, name: 'NVIDIA GeForce RTX 4090' }]);
    ctx.emit('miner:start', quantusStart({ pool: 'kryptex', region: 'eu' }));
    await flush(30);
    expect(engines()[0].start).toHaveBeenCalledWith(expect.objectContaining({ cards: [1], endpoint: 'qtc-eu.kryptex.network:7049' }));
    expect(loader()).toHaveBeenLastCalledWith(expect.objectContaining({ gpus: [{ index: 1 }] }));
  });

  it('with no Quantus core here, says so as a failed Pearl start does, and STOP stays', async () => {
    const ctx = await boot({ before: () => { require('../src/main/quantusCore').quantusCoreFactory.mockReturnValue(null); } });
    ctx.emit('miner:start', quantusStart({ mode: 'mining' }));
    await flush(30);
    expect(ctx.sent('miner:engine')).toContainEqual({ phase: 'error', message: 'could not start mining: there is no Quantus core in this build' });
    expect(ctx.sent('miner:stopped')).toHaveLength(0);
  });

  it('a bad Quantus address mines nothing, Pearl included; LLM mode runs the model alone', async () => {
    let ctx = await boot();
    ctx.emit('miner:start', quantusStart({ quantusAddress: 'qzNope', mode: 'mining' }));
    await flush(30);
    expect(engines()).toHaveLength(0);
    expect(ctx.PearlEngine.instances).toHaveLength(0);
    expect(ctx.sent('miner:stopped')).toHaveLength(1);

    ctx = await boot();
    wireHealth(ctx, (cb, req) => req.emit('error', new Error('down')));
    ctx.emit('miner:start', quantusStart({ mode: 'llm' }));
    await flush(30);
    expect(engines()).toHaveLength(0);
    expect(ctx.LlmManager.instances).toHaveLength(1);
  });

  it('checks a Quantus address in main, where BLAKE2b is', async () => {
    const ctx = loadMain();
    expect(await ctx.invoke('quantus:check', Q_ADDR)).toEqual({ ok: true });
    expect(await ctx.invoke('quantus:check', 'nope')).toEqual({ ok: false, error: 'a Quantus address starts with qz' });
  });
});
// A coin per card, and Pearl's FP8 fork (shared/forkPlan). With no card picked
// for another coin and no FP8 job, a START is the one the tests above cover.
describe('a coin per card, and the FP8 fork', () => {
  const { encodeQuantusAddress } = require('../src/shared/quantus/address');
  const Q_ADDR = encodeQuantusAddress(Buffer.alloc(32, 7));
  const NOTICE = 'Pearl\'s planned FP8 upgrade drops support for this card; it can mine Quantus instead.';
  const RTX50 = { index: 0, name: 'NVIDIA GeForce RTX 5080' };
  const RTX30 = { index: 1, name: 'NVIDIA GeForce RTX 3080' };
  const start = (extra) => Object.assign({
    coin: 'pearl', quantusAddress: Q_ADDR, address: VALID_ADDR, mode: 'mining', worker: 'w1', region: 'us2', pool: 'herominers',
  }, extra);
  const engines = () => require('../src/main/quantusEngine').QuantusEngine.instances;
  const loader = () => require('../src/main/quantusCore').quantusCoreFactory;
  const lines = (ctx) => ctx.sent('miner:log').map((l) => l.line);
  const rows = (ctx) => ctx.probe.postMinerReport.mock.calls.map((c) => c[0]);
  const two = (ctx) => {
    ctx.probe.detectMinerGpus.mockResolvedValue([RTX50, RTX30]);
    ctx.probe.detectCudaCards.mockResolvedValue([
      { index: 0, major: 12, minor: 0, driverMajor: 590 }, { index: 1, major: 8, minor: 6, driverMajor: 590 },
    ]);
    ctx.probe.detectGpusVram.mockResolvedValue([
      { index: 0, name: RTX50.name, usedMb: 1, totalMb: 16000 }, { index: 1, name: RTX30.name, usedMb: 1, totalMb: 10000 },
    ]);
  };
  const one = (ctx) => {
    ctx.probe.detectMinerGpus.mockResolvedValue([{ index: 0, name: RTX30.name }]);
    ctx.probe.detectCudaCards.mockResolvedValue([{ index: 0, major: 8, minor: 6, driverMajor: 590 }]);
    ctx.probe.detectGpusVram.mockResolvedValue([{ index: 0, name: RTX30.name, usedMb: 1, totalMb: 10000 }]);
  };
  const saved = {};
  beforeEach(() => {
    for (const k of ['PEARL_GPU_INDEX', 'PEARL_FP8', 'LLMJOB_FORK_NOTICE']) {
      saved[k] = process.env[k];
      delete process.env[k];
    }
  });
  afterEach(() => {
    for (const k of Object.keys(saved)) {
      if (saved[k] === undefined) delete process.env[k];
      else process.env[k] = saved[k];
    }
  });

  it('a card picked for Quantus mines it beside the Pearl card, each to its own address', async () => {
    const ctx = await boot({ resourcesPath: '/app/resources' });
    two(ctx);
    ctx.emit('miner:start', start({ cardCoins: { 1: 'quantus' } }));
    await flush(30);
    const pearl = ctx.PearlEngine.instances[0];
    expect(pearl.start).toHaveBeenCalledWith(expect.objectContaining({ gpus: [RTX50], endpoint: 'us2.pearl.herominers.com:1200' }));
    expect(pearl.settings).not.toHaveProperty('fp8');
    const q = engines()[0];
    expect(q.start).toHaveBeenCalledWith({ address: Q_ADDR, worker: 'w1', endpoint: 'us2.quantus.herominers.com:1155', cards: [1] });
    expect(loader()).toHaveBeenLastCalledWith(expect.objectContaining({ vendor: 'nvidia', gpus: [{ index: 1 }] }));
    // The Pearl card is an RTX 50, which the fork keeps: no notice.
    expect(lines(ctx).some((l) => l.includes('FP8'))).toBe(false);

    // One reading for each coin, and one board row a card under its coin's address.
    pearl.emit('event', { type: 'status', gpuIndex: 0, hashrate: 230, accepted: 2 });
    q.emit('event', { type: 'status', gpuIndex: 1, hashrate: 9.917e8, accepted: 3, coin: 'quantus' });
    q.emit('log', { level: 'info', line: 'quantus: logged in to the pool' });
    q.emit('error', new Error('no card would open'));
    expect(lines(ctx)).toContain('quantus: logged in to the pool');
    expect(lines(ctx)).toContain('quantus: no card would open');
    ctx.interval(1000).fn();
    const view = ctx.sent('miner:stats').pop();
    expect(view).toMatchObject({ total: '230.0', quantusTotal: '991.7', coin: 'both', acceptedLabel: '5' });
    expect(view.estDay).toMatch(/^\$/);
    ctx.probe.postMinerReport.mockClear();
    ctx.interval(ctx.config.NETWORK.reportIntervalMs).fn();
    await flush();
    expect(rows(ctx)).toEqual([
      expect.objectContaining({ address: VALID_ADDR, worker: 'w1/gpu0', hashrate: 230 }),
      expect.objectContaining({ address: Q_ADDR, worker: 'w1/gpu1', hashrate: 9.917e8, coin: 'quantus' }),
    ]);
    // Each coin's cards follow their own pool connection.
    pearl.poolConnected.mockReturnValue(false);
    ctx.probe.postMinerReport.mockClear();
    ctx.interval(ctx.config.NETWORK.reportIntervalMs).fn();
    await flush();
    expect(rows(ctx).map((r) => r.hashrate)).toEqual([0, 9.917e8]);
    pearl.poolConnected.mockReturnValue(true);
    q.poolConnected.mockReturnValue(false);
    ctx.probe.postMinerReport.mockClear();
    ctx.interval(ctx.config.NETWORK.reportIntervalMs).fn();
    await flush();
    expect(rows(ctx).map((r) => r.hashrate)).toEqual([230, 0]);

    // The Pearl engine giving up leaves the START to the Quantus cards.
    pearl._running = false;
    pearl.emit('stopped', 1);
    expect(ctx.sent('miner:stopped')).toHaveLength(0);
    // And a START after that begins again from nothing: the old Quantus engine goes.
    ctx.emit('miner:start', start({ cardCoins: { 1: 'quantus' }, worker: 'w2' }));
    await flush(30);
    expect(q.stop).toHaveBeenCalled();
    expect(engines()).toHaveLength(2);
    // STOP stops both.
    ctx.emit('miner:stop');
    await flush();
    expect(engines()[1].stop).toHaveBeenCalled();
    expect(ctx.PearlEngine.instances[1].stop).toHaveBeenCalled();
  });

  it('the rig coin can be Quantus with one card kept on Pearl', async () => {
    const ctx = await boot();
    two(ctx);
    ctx.emit('miner:start', start({ coin: 'quantus', cardCoins: { 0: 'pearl' }, mode: 'auto' }));
    await flush(30);
    expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(
      expect.objectContaining({ gpus: [RTX50], endpoint: 'us2.pearl.herominers.com:1200' }));
    expect(engines()[0].start).toHaveBeenCalledWith(expect.objectContaining({ cards: [1] }));
    // The rig coin is Quantus, so Auto runs no model, as before.
    expect(ctx.LlmManager.instances).toHaveLength(0);
  });

  it('a card whose coin has no address is left out, with a line that says why', async () => {
    let ctx = await boot();
    two(ctx);
    ctx.emit('miner:start', start({ cardCoins: { 1: 'quantus' }, quantusAddress: '' }));
    await flush(30);
    expect(lines(ctx)).toContain('GPU 1 is set to mine Quantus, but there is no Quantus address: not mining.');
    expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({ gpus: [RTX50] }));
    expect(engines()).toHaveLength(0);

    // With the only card left out, nothing mines and the START ends.
    ctx = await boot();
    one(ctx);
    ctx.emit('miner:start', start({ cardCoins: { 0: 'quantus' }, quantusAddress: '' }));
    await flush(30);
    expect(lines(ctx)).toContain('GPU 0 is set to mine Quantus, but there is no Quantus address: not mining.');
    expect(ctx.PearlEngine.instances).toHaveLength(0);
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
  });

  it('with every card picked for Quantus the rig mines Quantus alone, on those cards', async () => {
    const ctx = await boot();
    two(ctx);
    ctx.emit('miner:start', start({ cardCoins: { 0: 'quantus', 1: 'quantus' } }));
    await flush(30);
    expect(ctx.PearlEngine.instances).toHaveLength(0);
    expect(engines()[0].start).toHaveBeenCalledWith(expect.objectContaining({ cards: [0, 1], endpoint: 'us2.quantus.herominers.com:1155' }));
    engines()[0].emit('event', { type: 'status', gpuIndex: 0, hashrate: 9.917e8, accepted: 3, coin: 'quantus' });
    ctx.interval(1000).fn();
    expect(ctx.sent('miner:stats').pop()).toMatchObject({ total: '991.7', coin: 'quantus', estDay: '—' });
  });

  it('before the fork, a card it will drop gets the notice in the log and nothing else changes', async () => {
    const ctx = await boot();
    one(ctx);
    ctx.emit('miner:start', start({ quantusAddress: '' }));
    await flush(30);
    expect(ctx.sent('miner:log')).toContainEqual({
      level: 'warn', line: 'GPU 0: ' + NOTICE + ' Add a Quantus address and it switches by itself.',
    });
    expect(ctx.PearlEngine.instances[0].start).toHaveBeenCalledWith(expect.objectContaining({ gpus: [{ index: 0, name: RTX30.name }] }));
    expect(engines()).toHaveLength(0);
    ctx.interval(1000).fn();
    expect(ctx.sent('miner:stats').pop()).not.toHaveProperty('coin');
  });

  it('lists the cards for the per-card coin menu, and which ones the fork drops', async () => {
    let ctx = await boot();
    two(ctx);
    expect(await ctx.invoke('gpu:cards')).toEqual([
      { index: 0, name: RTX50.name, drops: false }, { index: 1, name: RTX30.name, drops: true },
    ]);
    // LLMJOB_FORK_NOTICE=0: no card is marked, so Settings says nothing.
    process.env.LLMJOB_FORK_NOTICE = '0';
    expect((await ctx.invoke('gpu:cards')).map((c) => c.drops)).toEqual([false, false]);
    delete process.env.LLMJOB_FORK_NOTICE;
    // An AMD rig: the system counts the cards, and the fork drops every one.
    // No names: the system's order need not be the core's (shared/gpu planAmdGpus).
    ctx = await boot();
    const R9700 = { name: 'AMD Radeon AI PRO R9700' };
    ctx.probe.detectGpuInfo.mockResolvedValue({ name: R9700.name, count: 2, amd: [R9700, R9700] });
    expect(await ctx.invoke('gpu:cards')).toEqual([
      { index: 0, name: null, drops: true }, { index: 1, name: null, drops: true },
    ]);
    // Nothing known, or a probe that fails: no list.
    ctx = await boot();
    expect(await ctx.invoke('gpu:cards')).toEqual([]);
    ctx.probe.detectCudaCards.mockRejectedValue(new Error('no nvidia-smi'));
    expect(await ctx.invoke('gpu:cards')).toEqual([]);
  });

  it('at the fork the cards that cannot mine FP8 move to Quantus, and stay there for later STARTs', async () => {
    const ctx = await boot();
    one(ctx);
    ctx.emit('miner:start', start());
    await flush(30);
    const pearl = ctx.PearlEngine.instances[0];
    // Told before the fork, with nothing to add: there is a Quantus address.
    expect(lines(ctx)).toContain('GPU 0: ' + NOTICE);
    pearl.emit('event', { type: 'fork', certVersion: 4, height: 200000 });
    await flush(30);
    expect(pearl.stop).toHaveBeenCalled();
    expect(ctx.sent('miner:log')).toContainEqual({
      level: 'warn', line: 'Pearl has switched to FP8, which GPU 0 cannot mine. Mining Quantus instead.',
    });
    expect(ctx.PearlEngine.instances).toHaveLength(1);
    expect(engines()[0].start).toHaveBeenCalledWith({ address: Q_ADDR, worker: 'w1', endpoint: 'us2.quantus.herominers.com:1155', cards: [0] });
    // The START stands, and reads as Quantus though Settings still says Pearl.
    expect(ctx.sent('miner:stopped')).toHaveLength(0);
    engines()[0].emit('event', { type: 'status', gpuIndex: 0, hashrate: 9.917e8, accepted: 1, coin: 'quantus' });
    ctx.timers.intervals.filter((h) => h.ms === 1000).pop().fn();
    expect(ctx.sent('miner:stats').pop()).toMatchObject({ total: '991.7', coin: 'quantus', estDay: '—' });
    ctx.probe.postMinerReport.mockClear();
    ctx.timers.intervals.filter((h) => h.ms === ctx.config.NETWORK.reportIntervalMs).pop().fn();
    await flush();
    expect(rows(ctx)).toEqual([expect.objectContaining({ address: Q_ADDR, coin: 'quantus', hashrate: 9.917e8 })]);
    // A fork report from the engine that was replaced does nothing.
    pearl.emit('event', { type: 'fork', certVersion: 4, height: 200001 });
    await flush(30);
    expect(engines()).toHaveLength(1);

    // STOP and START again: no Pearl engine is tried, and no notice, as the fork has happened.
    ctx.emit('miner:stop');
    await flush();
    const before = lines(ctx).length;
    ctx.emit('miner:start', start({ mode: 'auto' }));
    await flush(30);
    expect(ctx.PearlEngine.instances).toHaveLength(1);
    expect(engines()).toHaveLength(2);
    expect(lines(ctx).slice(before).some((l) => l.startsWith('connecting to'))).toBe(false);
    expect(lines(ctx).slice(before).some((l) => l.includes(NOTICE))).toBe(false);
    // A Quantus rig now, so Auto runs no model beside it.
    expect(ctx.LlmManager.instances).toHaveLength(0);
  });

  it('at the fork a rig with no Quantus address stops mining with a reason', async () => {
    const ctx = await boot();
    one(ctx);
    ctx.emit('miner:start', start({ quantusAddress: '' }));
    await flush(30);
    ctx.PearlEngine.instances[0].emit('event', { type: 'fork', certVersion: 4, height: 200000 });
    await flush(30);
    expect(ctx.sent('miner:log')).toContainEqual({
      level: 'error',
      line: 'GPU 0 cannot mine Pearl since its FP8 upgrade, and there is no Quantus address to mine to instead. Add one and start again.',
    });
    expect(ctx.PearlEngine.instances).toHaveLength(1);
    expect(engines()).toHaveLength(0);
    // Nothing runs for the START any more, so it ends.
    expect(ctx.sent('miner:stopped')).toHaveLength(1);
  });

  it('at the fork in Auto, with no Quantus address, the cards stop and the local LLM goes on', async () => {
    const ctx = await boot();
    one(ctx);
    ctx.emit('miner:start', start({ quantusAddress: '', mode: 'auto' }));
    await flush(30);
    const pearl = ctx.PearlEngine.instances[0];
    pearl.emit('event', { type: 'status', gpuIndex: 0, hashrate: 100, accepted: 1 });
    await flush(30);
    expect(ctx.LlmManager.instances).toHaveLength(1);
    pearl.emit('event', { type: 'fork', certVersion: 4, height: 200000 });
    await flush(30);
    expect(pearl.stop).toHaveBeenCalled();
    expect(lines(ctx)).toContain(
      'GPU 0 cannot mine Pearl since its FP8 upgrade, and there is no Quantus address to mine to instead. Add one and start again.');
    expect(ctx.PearlEngine.instances).toHaveLength(1);
    expect(engines()).toHaveLength(0);
    // The model still runs for this START, so it stands.
    expect(ctx.sent('miner:stopped')).toHaveLength(0);
    expect(ctx.LlmManager.instances[0].stop).not.toHaveBeenCalled();
  });

  it('PEARL_FP8=1: an RTX 50 rig carries on through the fork, and on a rig of both kinds the other card moves', async () => {
    process.env.PEARL_FP8 = '1';
    let ctx = await boot();
    ctx.probe.detectMinerGpus.mockResolvedValue([RTX50]);
    ctx.probe.detectCudaCards.mockResolvedValue([{ index: 0, major: 12, minor: 0, driverMajor: 590 }]);
    ctx.emit('miner:start', start());
    await flush(30);
    let pearl = ctx.PearlEngine.instances[0];
    expect(pearl.start).toHaveBeenCalledWith(expect.objectContaining({ fp8: true }));
    pearl.emit('event', { type: 'fork', certVersion: 4, height: 1 });
    await flush(30);
    expect(pearl.stop).not.toHaveBeenCalled();
    expect(ctx.PearlEngine.instances).toHaveLength(1);
    expect(engines()).toHaveLength(0);

    ctx = await boot();
    two(ctx);
    ctx.emit('miner:start', start());
    await flush(30);
    pearl = ctx.PearlEngine.instances[0];
    expect(pearl.settings).not.toHaveProperty('fp8');
    expect(pearl.settings.gpus).toEqual([RTX50, RTX30]);
    pearl.emit('event', { type: 'fork', certVersion: 4, height: 1 });
    await flush(30);
    expect(lines(ctx)).toContain('Pearl has switched to FP8, which GPU 1 cannot mine. Mining Quantus instead.');
    expect(ctx.PearlEngine.instances[1].start).toHaveBeenCalledWith(expect.objectContaining({ gpus: [RTX50], fp8: true }));
    expect(engines()[0].start).toHaveBeenCalledWith(expect.objectContaining({ cards: [1] }));
  });

  it('a rig whose cards are not known moves as one, on PEARL_GPU_INDEX\'s cards', async () => {
    const ctx = await boot();
    ctx.emit('miner:start', start());
    await flush(30);
    // Nothing is known about the cards, so no notice goes out.
    expect(lines(ctx).some((l) => l.includes(NOTICE))).toBe(false);
    ctx.PearlEngine.instances[0].emit('event', { type: 'fork', certVersion: 4, height: 1 });
    await flush(30);
    expect(lines(ctx)).toContain('Pearl has switched to FP8, which this rig cannot mine. Mining Quantus instead.');
    expect(engines()[0].start).toHaveBeenCalledWith(expect.objectContaining({ cards: null }));
  });

  it('the CPU miner giving up leaves the START to the Quantus cards', async () => {
    const ctx = await boot();
    two(ctx);
    const xmrAddress = '87wTMj88rEGV3BFiYXJc2UHeTGmHikMRWAvAskmPgaF3PZxuxonkKaJZsprNmuhM1Aca7P6UbyatGFHkQfUTYgoNN1JxND9';
    ctx.emit('miner:start', start({ cardCoins: { 1: 'quantus' }, cpuMining: true, xmrAddress }));
    await flush(30);
    ctx.PearlEngine.instances[0]._running = false;
    ctx.XmrEngine.instances[0].running = false;
    ctx.XmrEngine.instances[0].emit('stopped', 1);
    await flush();
    expect(ctx.sent('miner:stopped')).toHaveLength(0);
  });
});
