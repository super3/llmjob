/** @jest-environment jsdom */
'use strict';

/* global window, document */

// Drives src/renderer/renderer.js against the real index.html markup with a
// fully stubbed window.llmjob bridge. Each load() re-requires the module into
// a fresh DOM; captured on* callbacks let tests fire main-process events.

const fs = require('fs');
const path = require('path');
// main sends exactly what this builds; a hand-written payload once hid that the
// banner's version never arrived.
const { formatUpdate } = require('../src/shared/updateStatus');

const RENDERER = path.join(__dirname, '..', 'src', 'renderer', 'renderer.js');
const HTML = fs.readFileSync(path.join(__dirname, '..', 'src', 'renderer', 'index.html'), 'utf8');
const BODY = HTML
  .slice(HTML.indexOf('<body>') + '<body>'.length, HTML.indexOf('</body>'))
  .replace(/<script[\s\S]*?<\/script>/g, '');

const ADDR = 'prl1p' + 'a'.repeat(30);
const ADDR2 = 'prl1p' + 'c'.repeat(30);
const ENDPOINT = 'http://127.0.0.1:8080/v1';
const WEB_URL = 'http://127.0.0.1:8080';

const $ = (id) => document.getElementById(id);

let rafQueue = [];
const flushRaf = () => { rafQueue.splice(0).forEach((cb) => cb()); };

async function flush() {
  for (let i = 0; i < 30; i++) await Promise.resolve();
}

function click(elm) {
  elm.dispatchEvent(new window.MouseEvent('click', { bubbles: true }));
}

function setInput(elm, value) {
  elm.value = value;
  elm.dispatchEvent(new window.Event('input', { bubbles: true }));
}

function submitChat() {
  $('chat-form').dispatchEvent(new window.Event('submit', { bubbles: true, cancelable: true }));
}

class ROStub {
  constructor(cb) { ROStub.cb = cb; }
  observe(elm) { ROStub.observed = elm; }
}

// Full bridge: every invoke resolves realistic data, every on* captures its
// callback into cbs so tests can fire main-process events.
function makeFullApi() {
  const cbs = {};
  const api = {
    // A rig that has STARTed before: main says its region was saved.
    getSettings: jest.fn().mockResolvedValue({
      address: ADDR, worker: 'w1', region: 'us2', regionSaved: true,
    }),
    getConfig: jest.fn().mockResolvedValue({
      // Each pool with its servers, the way main sends config POOLS.
      pools: {
        herominers: {
          name: 'HeroMiners', prlFeePct: 0, xmrFeePct: 0.9, regions: {
            us2: { flag: 'US', label: 'us2', name: 'Dallas' },
            eu1: { flag: 'EU', label: 'eu1', name: 'Falkenstein' },
          },
        },
        kryptex: {
          name: 'Kryptex', prlFeePct: 3, xmrFeePct: 1, regions: {
            us: { flag: 'US', name: 'N. America' },
            eu: { flag: 'EU', name: 'Europe' },
          },
        },
      },
      // main always sends these. The region fallback reads defaults.region
      // rather than carrying its own copy of the default, which is what used to
      // pin it to a pool-specific id. The worker is this machine's own default
      // (main's defaultWorker()).
      defaults: { region: 'us2', worker: 'this-rig' },
    }),
    detectGpu: jest.fn().mockResolvedValue('RTX 4090'),
    detectRegion: jest.fn().mockResolvedValue('eu1'),
    getBalance: jest.fn().mockResolvedValue({ earned: 1234.5678, usd: 12.3 }),
    getLlmStatus: jest.fn().mockResolvedValue(null),
    onLlm: jest.fn((cb) => { cbs.llm = cb; }),
    sendChat: jest.fn(),
    onChatDelta: jest.fn((cb) => { cbs.chatDelta = cb; }),
    onChatDone: jest.fn((cb) => { cbs.chatDone = cb; }),
    onChatError: jest.fn((cb) => { cbs.chatError = cb; }),
    getNodeStatus: jest.fn().mockResolvedValue(null),
    connectNode: jest.fn().mockResolvedValue({ success: true, nodeId: 'n1', name: 'rig-a', user: 'alice' }),
    disconnectNode: jest.fn().mockResolvedValue(undefined),
    onNodeStatus: jest.fn((cb) => { cbs.node = cb; }),
    openNodeDashboard: jest.fn(),
    startMiner: jest.fn(),
    stopMiner: jest.fn(),
    retryLlm: jest.fn(),
    openExternal: jest.fn(),
    copyText: jest.fn(),
    fitWindow: jest.fn(),
    onStats: jest.fn((cb) => { cbs.stats = cb; }),
    onCpuStats: jest.fn((cb) => { cbs.cpu = cb; }),
    onLog: jest.fn((cb) => { cbs.log = cb; }),
    onEngine: jest.fn((cb) => { cbs.engine = cb; }),
    onStopped: jest.fn((cb) => { cbs.stopped = cb; }),
    onUpdate: jest.fn((cb) => { cbs.update = cb; }),
    getVersion: jest.fn().mockResolvedValue('9.9.9'),
    checkForUpdate: jest.fn(),
    installUpdate: jest.fn(),
  };
  return { api, cbs };
}

// Partial bridge: subscriptions present, action methods absent, invokes
// resolving empty/falsy values — exercises every fallback branch.
function makePartialApi() {
  const cbs = {};
  const api = {
    getSettings: jest.fn().mockResolvedValue({}),
    getConfig: jest.fn().mockResolvedValue(null),
    detectGpu: jest.fn().mockResolvedValue('GpuB'),
    detectRegion: jest.fn().mockResolvedValue(''),
    getLlmStatus: jest.fn().mockResolvedValue(undefined),
    getNodeStatus: jest.fn().mockResolvedValue(undefined),
    getVersion: jest.fn().mockResolvedValue(''),
    onLlm: jest.fn((cb) => { cbs.llm = cb; }),
    onChatDelta: jest.fn((cb) => { cbs.chatDelta = cb; }),
    onChatDone: jest.fn((cb) => { cbs.chatDone = cb; }),
    onChatError: jest.fn((cb) => { cbs.chatError = cb; }),
    onNodeStatus: jest.fn((cb) => { cbs.node = cb; }),
    onStats: jest.fn((cb) => { cbs.stats = cb; }),
    onLog: jest.fn((cb) => { cbs.log = cb; }),
    onEngine: jest.fn((cb) => { cbs.engine = cb; }),
    onStopped: jest.fn((cb) => { cbs.stopped = cb; }),
    onUpdate: jest.fn((cb) => { cbs.update = cb; }),
  };
  return { api, cbs };
}

function loadRenderer({ api, noApi, resizeObserver, mutate } = {}) {
  jest.resetModules();
  document.body.innerHTML = BODY;
  if (mutate) mutate();
  if (noApi) delete window.llmjob;
  else window.llmjob = api || {};
  rafQueue = [];
  window.requestAnimationFrame = (cb) => { rafQueue.push(cb); return rafQueue.length; };
  if (resizeObserver) window.ResizeObserver = resizeObserver;
  else delete window.ResizeObserver;
  require(RENDERER);
}

async function boot(opts) {
  loadRenderer(opts);
  await flush();
}

const makeReady = (cbs, extra) => cbs.llm(Object.assign({
  ready: true, endpoint: ENDPOINT, webUrl: WEB_URL, tokensPerSec: 12.34, model: 'gemma',
}, extra));

beforeEach(() => { jest.useFakeTimers(); });

afterEach(() => {
  jest.clearAllTimers();
  jest.useRealTimers();
  delete window.llmjob;
  delete window.ResizeObserver;
  delete ROStub.cb;
  delete ROStub.observed;
  // The root outlives each test's body; a window-fill test leaves its fill on it.
  document.documentElement.style.removeProperty('--fill');
});

describe('boot with the full bridge', () => {
  it('shows the balance in dollars with a thousands separator', async () => {
    const { api } = makeFullApi();
    api.getBalance.mockResolvedValue({ earned: 578.559, usd: 1110.69 });
    await boot({ api });
    expect($('balance-usd').textContent).toBe('≈ $1,110.69');
  });

  it('populates settings, regions, balances, gpu and version at init', async () => {
    const { api } = makeFullApi();
    await boot({ api });
    expect($('addr-input').value).toBe(ADDR);
    expect($('set-worker').value).toBe('w1');
    // One menu for pool and server: a group per pool, headed by its fees, with
    // its servers under it, each the flag and the place.
    const opts = Array.from($('set-pool').options).map((o) => o.value);
    expect(opts).toEqual(['herominers:us2', 'herominers:eu1', 'kryptex:us', 'kryptex:eu']);
    expect(Array.from($('set-pool').querySelectorAll('optgroup')).map((g) => g.label))
      .toEqual(['HeroMiners · fees 0% Pearl, 0.9% Monero', 'Kryptex · fees 3% Pearl, 1% Monero']);
    expect($('set-pool').options[0].textContent).toBe('US Dallas');
    // A screen reader reads an option without its group, so each names its pool.
    expect($('set-pool').options[0].getAttribute('aria-label')).toBe('HeroMiners, Dallas');
    // The saved region stands. Detection used to replace it on every launch,
    // and the next START saved the replacement.
    expect($('set-pool').value).toBe('herominers:us2');
    // The pool's name in front of the server, with room made for it.
    expect($('pool-name').textContent).toBe('HeroMiners · ');
    // That name is hidden from screen readers, so the select's own name has it.
    expect($('set-pool').getAttribute('aria-label')).toBe('Pool: HeroMiners');
    expect($('set-pool').style.getPropertyValue('--pool-ch')).toBe('13');
    expect($('set-pool').style.getPropertyValue('--pool-ch-max')).toBe('13');
    expect(api.detectRegion).not.toHaveBeenCalled();
    expect($('device-label').textContent).toBe('RTX 4090');
    expect($('balance').textContent).toBe('1,234.568');
    expect($('balance-usd').textContent).toBe('≈ $12.30');
    expect($('balance-meta').hidden).toBe(false);
    expect($('get-wallet').hidden).toBe(true);
    expect($('app-version').textContent).toBe('v9.9.9');
    expect($('chat-suggestions').children).toHaveLength(3);
    expect($('btn-start').disabled).toBe(false);
    // llm defaults after a null status
    expect($('llm-hero-tps').textContent).toBe('0.0');
    expect($('llm-hero-detail').textContent).toBe('gemma-4-E4B-it');
    expect($('chat-stopped-model').textContent).toBe('the local model');
    expect($('api-model').textContent).toBe('—');
    expect($('api-model-meta').textContent).toBe('');
  });

  // The window lives on in the tray for weeks, with a line for every accepted
  // share. The Logs view used to keep every one of them.
  it('keeps the last 2,000 log lines', async () => {
    const { api, cbs } = makeFullApi();
    await boot({ api });
    for (let i = 1; i <= 2005; i++) cbs.log({ level: 'info', line: 'line ' + i });
    const lines = $('log-term').querySelectorAll('.ln');
    expect(lines).toHaveLength(2000);
    expect(lines[0].textContent).toMatch(/ line 6$/);
    expect(lines[1999].textContent).toMatch(/ line 2005$/);
  });

  // One pool and server for both coins. The balance is the pool's and follows
  // a change of pool at once; an answer for the pool just left is dropped.
  // Another server on the same pool keeps it. The pool doesn't change while
  // mining: the change would wait for the next START, and the balance would
  // show a pool that isn't mining.
  it('picks one pool and server, and reads the balance from that pool', async () => {
    const { api } = makeFullApi();
    api.getSettings.mockResolvedValue({ address: ADDR, worker: 'w1', region: 'eu', regionSaved: true, pool: 'kryptex' });
    await boot({ api });
    expect($('set-pool').value).toBe('kryptex:eu');
    expect($('pool-name').textContent).toBe('Kryptex · ');
    expect($('set-pool').getAttribute('aria-label')).toBe('Pool: Kryptex');
    // The longer name's room goes on the right, so the menu keeps its width.
    expect(['--pool-ch', '--pool-ch-max'].map((v) => $('set-pool').style.getPropertyValue(v))).toEqual(['10', '13']);
    expect(api.getBalance).toHaveBeenCalledWith(ADDR, 'kryptex');
    expect($('balance').textContent).toBe('1,234.568');

    const pick = (value) => {
      $('set-pool').value = value;
      $('set-pool').dispatchEvent(new window.Event('change', { bubbles: true }));
    };
    let pay;
    api.getBalance.mockImplementationOnce(() => new Promise((r) => { pay = r; }));
    pick('herominers:eu1');
    expect(api.getBalance).toHaveBeenLastCalledWith(ADDR, 'herominers');
    expect($('balance').textContent).toBe('0.000');
    expect($('pool-name').textContent).toBe('HeroMiners · ');
    expect($('set-pool').getAttribute('aria-label')).toBe('Pool: HeroMiners');
    pick('kryptex:eu');
    pay({ earned: 99, usd: 1 });
    await flush();
    expect($('balance').textContent).toBe('1,234.568');
    const reads = api.getBalance.mock.calls.length;
    pick('kryptex:us');
    expect(api.getBalance).toHaveBeenCalledTimes(reads);
    expect($('balance').textContent).toBe('1,234.568');

    click($('btn-start'));
    expect(api.startMiner).toHaveBeenCalledWith(expect.objectContaining({ pool: 'kryptex', region: 'us' }));
    expect($('set-pool').disabled).toBe(true);
    click($('btn-stop'));
    expect($('set-pool').disabled).toBe(false);
  });

  // A fresh install has no region of its own yet, so it takes the nearest.
  it('picks the nearest region only when none was saved', async () => {
    const { api } = makeFullApi();
    api.getSettings.mockResolvedValue({ address: ADDR, worker: 'w1', region: 'us2', regionSaved: false });
    await boot({ api });
    expect(api.detectRegion).toHaveBeenCalledTimes(1);
    expect($('set-pool').value).toBe('herominers:eu1');
  });

  // Detection measures HeroMiners' servers, so it leaves a Kryptex pick alone.
  it('leaves a Kryptex server alone when no region was saved', async () => {
    const { api } = makeFullApi();
    api.getSettings.mockResolvedValue({ address: ADDR, worker: 'w1', region: 'us', regionSaved: false, pool: 'kryptex' });
    await boot({ api });
    expect(api.detectRegion).toHaveBeenCalledTimes(1);
    expect($('set-pool').value).toBe('kryptex:us');
  });

  // A cleared Worker box falls back to this machine's name, which the box shows
  // as its placeholder. "rig01" put every rig on one address under one name.
  it('falls back to this machine\'s worker name, not rig01', async () => {
    const { api } = makeFullApi();
    api.getSettings.mockResolvedValue({ address: ADDR, region: 'us2', regionSaved: true });
    await boot({ api });
    expect($('set-worker').value).toBe('this-rig');
    expect($('set-worker').placeholder).toBe('this-rig');
    setInput($('set-worker'), '  ');
    click($('btn-start'));
    expect(api.startMiner).toHaveBeenCalledWith(expect.objectContaining({ worker: 'this-rig' }));
  });

  it('navigates tabs, settings, logs and unknown views', async () => {
    const { api, cbs } = makeFullApi();
    await boot({
      api,
      mutate: () => {
        const ghost = document.createElement('span');
        ghost.id = 'ghost-tab';
        ghost.setAttribute('data-tab', 'ghost');
        document.body.appendChild(ghost);
      },
    });
    click($('tab-chat'));
    expect($('view-chat').hidden).toBe(false);
    expect($('chat-stopped').hidden).toBe(false); // llm down → gate
    click($('tab-api'));
    expect($('view-api').hidden).toBe(false);
    expect($('tab-api').classList.contains('active')).toBe(true);
    // settings toggles back to the last real tab
    click($('btn-settings'));
    expect($('view-settings').hidden).toBe(false);
    click($('btn-settings'));
    expect($('view-api').hidden).toBe(false);
    // logs toggle + back link — the footer link relabels, since it is also the
    // way out of the logs view
    expect($('btn-logs').textContent).toBe('VIEW LOGS');
    click($('btn-logs'));
    expect($('view-logs').hidden).toBe(false);
    expect($('btn-logs').textContent).toBe('CLOSE LOGS');
    click($('btn-logs'));
    expect($('view-api').hidden).toBe(false);
    expect($('btn-logs').textContent).toBe('VIEW LOGS');
    click($('btn-logs'));
    click(document.querySelector('[data-back]'));
    expect($('view-api').hidden).toBe(false);
    expect($('btn-logs').textContent).toBe('VIEW LOGS'); // ← Back relabels too
    // unknown data-tab hides every view
    click($('ghost-tab'));
    expect($('view-mine').hidden).toBe(true);
    expect($('view-chat').hidden).toBe(true);
    expect($('view-api').hidden).toBe(true);
    // chat tab focuses the composer once the model is up
    makeReady(cbs);
    click($('tab-chat'));
    jest.advanceTimersByTime(0);
    expect(document.activeElement).toBe($('chat-input'));
    click($('tab-mine'));
    expect($('view-mine').hidden).toBe(false);
  });

  // Merge mining is gone from the UI but an address someone already configured
  // keeps earning. Settings are persisted FROM currentSettings(), so the value
  // has to survive a round trip it is never shown in — otherwise the first
  // Start quietly erases it and ends the earnings we kept it for.
  it('shares the local LLM on the network from the API tab', async () => {
    const { api, cbs } = makeFullApi();
    api.setShareLlm = jest.fn();
    await boot({ api });
    // Beside the endpoint it shares, not in Settings.
    expect($('view-api').contains($('set-share'))).toBe(true);
    expect($('view-settings').contains($('set-share'))).toBe(false);
    const flip = (on) => {
      $('set-share').checked = on;
      $('set-share').dispatchEvent(new window.Event('change', { bubbles: true }));
    };
    // Off: the note says what it would do, and nothing claims the network.
    expect($('set-share').checked).toBe(false);
    expect($('share-note').textContent).toBe('Anyone on your network can use it on port 8000, with no key.');
    expect($('api-lan').hidden).toBe(true);
    expect($('connect-reach').textContent).toBe('this computer');

    // On, before any model runs.
    flip(true);
    expect(api.setShareLlm).toHaveBeenLastCalledWith(true);
    expect($('share-note').textContent).toBe('Other devices can reach it on port 8000 while the local LLM runs.');

    // main reports the gate up: the first address is the one shown.
    makeReady(cbs, { lan: { urls: ['http://192.168.0.220:8000/v1', 'http://10.0.0.7:8000/v1'], error: null } });
    expect($('share-note').textContent).toBe('Other devices on your network can use it, with no key.');
    // The whole note is its tooltip too, in case it is cut short.
    expect($('share-note').title).toBe('Other devices on your network can use it, with no key.');
    expect($('api-lan').hidden).toBe(false);
    expect($('api-lan-url').textContent).toBe('http://192.168.0.220:8000/v1');
    expect($('connect-reach').textContent).toBe('this computer and your network');
    click($('api-lan-url'));
    expect(api.copyText).toHaveBeenLastCalledWith('http://192.168.0.220:8000/v1');

    makeReady(cbs, { lan: { urls: [], error: null } });
    expect($('share-note').textContent).toBe('Shared on port 8000, but this computer has no network address right now.');
    expect($('api-lan').hidden).toBe(true);

    makeReady(cbs, { lan: { urls: [], error: 'Port 8000 is already in use' } });
    expect($('share-note').textContent).toBe('Could not share it: Port 8000 is already in use.');
    expect($('share-note').classList.contains('err')).toBe(true);

    // START rewrites settings.json from what it sends, so the switch rides along.
    click($('btn-start'));
    expect(api.startMiner).toHaveBeenLastCalledWith(expect.objectContaining({ shareLlm: true }));

    // Off again: whatever main said last no longer shows.
    flip(false);
    expect(api.setShareLlm).toHaveBeenLastCalledWith(false);
    expect($('share-note').classList.contains('err')).toBe(false);
    expect($('api-lan').hidden).toBe(true);
  });

  it('shows a saved network switch as on', async () => {
    const { api } = makeFullApi();
    api.getSettings.mockResolvedValue({ address: ADDR, worker: 'w1', region: 'us2', shareLlm: true });
    await boot({ api });
    expect($('set-share').checked).toBe(true);
  });

  it('carries a stored MDL address through invisibly, with nothing to set it', async () => {
    const { api } = makeFullApi();
    const MDL = 'mdl1p' + 'b'.repeat(30);
    api.getSettings = jest.fn().mockResolvedValue({
      address: ADDR, worker: 'w1', region: 'eu1',
      mode: 'auto', mdlAddress: MDL, resumeMining: false,
    });
    await boot({ api });

    // nothing in the UI exposes or edits it
    expect($('set-mdl')).toBeNull();

    click($('btn-start'));
    expect(api.startMiner).toHaveBeenCalledWith(expect.objectContaining({ mdlAddress: MDL }));
  });

  // A downloaded update used to be announced only inside Settings — the one
  // screen a user has no reason to open — so a rig could sit on a stale build
  // with the fix already on disk. The banner rides the same state, and its
  // button does exactly what the ready Settings button does.
  it('announces a downloaded update on the Mine view and installs from it', async () => {
    const { api, cbs } = makeFullApi();
    await boot({ api });
    expect($('update-bar').hidden).toBe(true);

    cbs.update(formatUpdate('ready', { version: '9.9.9' }));
    expect($('update-bar').hidden).toBe(false);
    expect($('update-bar-text').textContent).toBe('Update downloaded (v9.9.9) — restart to apply.');

    click($('update-bar-btn'));
    expect(api.installUpdate).toHaveBeenCalled();

    // a later non-ready state takes it away again
    cbs.update({ show: true, phase: 'idle', text: 'Up to date' });
    expect($('update-bar').hidden).toBe(true);
  });

  // Version is optional in the payload; the banner must not read "(vundefined)".
  it('omits the version when the update payload has none', async () => {
    const { api, cbs } = makeFullApi();
    await boot({ api });
    cbs.update(formatUpdate('ready'));
    expect($('update-bar-text').textContent).toBe('Update downloaded — restart to apply.');
  });

  // The banner button is wired even on a bridge that cannot install (an older
  // preload, or a platform with no updater); clicking it must be a no-op rather
  // than a TypeError that takes the renderer down.
  it('the update banner button is inert when the bridge cannot install', async () => {
    const { api, cbs } = makeFullApi();
    delete api.installUpdate;
    await boot({ api });
    cbs.update(formatUpdate('ready', { version: '9.9.9' }));
    expect($('update-bar').hidden).toBe(false);
    expect(() => click($('update-bar-btn'))).not.toThrow();
  });

  // Wording is deliberately ours, not the v2 mock's. The mock says "Restart &
  // update" on the banner and HIDE LOGS on the toggle; we ship "Update &
  // restart" and CLOSE LOGS, both chosen after the mock was exported. Pinned so
  // a later mock sync does not quietly flip them back.
  it('keeps our wording over the mock on the update banner and the logs toggle', async () => {
    const { api, cbs } = makeFullApi();
    await boot({ api });
    expect($('update-bar-btn').textContent).toBe('Update & restart');

    cbs.update(formatUpdate('ready', { version: '9.9.9' }));
    expect($('btn-check-update').textContent).toBe('Update & restart');

    click($('btn-logs'));
    expect($('btn-logs').textContent).toBe('CLOSE LOGS');
  });

  it('switches compute modes and falls back on unknown ones', async () => {
    const { api } = makeFullApi();
    await boot({
      api,
      mutate: () => {
        const b = document.createElement('button');
        b.id = 'mode-empty';
        b.setAttribute('data-mode', '');
        document.getElementById('mode-seg').appendChild(b);
      },
    });
    click(document.querySelector('[data-mode="mining"]'));
    expect($('mode-hint').textContent).toMatch(/mining only/i);
    expect(document.querySelector('[data-mode="mining"]').classList.contains('active')).toBe(true);
    click(document.querySelector('[data-mode="llm"]'));
    expect($('mode-hint').textContent).toMatch(/Local model only/);
    click(document.querySelector('[data-mode="auto"]'));
    expect($('mode-hint').textContent).toMatch(/Balances mining/);
    // unknown mode → default hint
    click($('mode-empty'));
    expect($('mode-hint').textContent).toMatch(/Balances mining/);
    // canStart: invalid address + mining-only disables START
    setInput($('addr-input'), 'nope');
    click(document.querySelector('[data-mode="mining"]'));
    expect($('btn-start').disabled).toBe(true);
    click(document.querySelector('[data-mode="llm"]'));
    expect($('btn-start').disabled).toBe(false);
  });

  // macOS: main.js reports minerSupported:false on config:get, because there is
  // no alpha-miner build for it. Leaving "Mining" and "Mining+LLM" on screen
  // would arm a START that runs nothing at all.
  it('drops the mining modes when the platform has no engine', async () => {
    const { api } = makeFullApi();
    api.getConfig.mockResolvedValue({ platform: { minerSupported: false } });
    // Stored 'mining' on a box that cannot mine: the button is hidden, so leaving
    // the mode selected would light nothing and arm a run that does nothing.
    api.getSettings.mockResolvedValue({ address: ADDR, mode: 'mining' });
    await boot({ api });
    expect(document.querySelector('[data-mode="auto"]').classList.contains('active')).toBe(true);

    expect(document.querySelector('[data-mode="mining"]').hidden).toBe(true);
    // Mining+LLM is not hidden — it no longer exists.
    expect(document.querySelector('[data-mode="both"]')).toBeNull();
    // 'auto' and 'llm' survive: both degrade correctly to LLM-only, and 'auto'
    // is what a fresh install lands on.
    expect(document.querySelector('[data-mode="auto"]').hidden).toBe(false);
    expect(document.querySelector('[data-mode="llm"]').hidden).toBe(false);
    expect($('mode-hint').textContent).toMatch(/Runs the local LLM on this Mac/);
    // START is never blocked there — no mode left needs a payout address.
    setInput($('addr-input'), '');
    expect($('btn-start').disabled).toBe(false);

    // Picking LLM explicitly still reads normally.
    click(document.querySelector('[data-mode="llm"]'));
    expect($('mode-hint').textContent).toMatch(/Local model only/);
  });

  // A settings file written on a Windows/Linux rig (or by an older build) can
  // carry mode:'both'. Without the correction the segment would light nothing
  // and START would arm a plan whose mining half is refused anyway.
  it('rewrites a saved mining mode to auto on a platform that cannot mine', async () => {
    const { api } = makeFullApi();
    api.getConfig.mockResolvedValue({ platform: { minerSupported: false } });
    api.getSettings.mockResolvedValue({ address: ADDR, mode: 'both' });
    await boot({ api });

    expect(document.querySelector('[data-mode="auto"]').classList.contains('active')).toBe(true);
    click($('btn-start'));
    expect(api.startMiner).toHaveBeenCalledWith(expect.objectContaining({ mode: 'auto' }));
  });

  it('keeps every mode where mining works, including when config omits the platform', async () => {
    const { api } = makeFullApi();
    api.getConfig.mockResolvedValue({ platform: { minerSupported: true } });
    api.getSettings.mockResolvedValue({ address: ADDR, mode: 'both' });
    await boot({ api });
    expect(document.querySelector('[data-mode="mining"]').hidden).toBe(false);
    // A rig that stored the retired 'both' lands on auto — the same plan, and a
    // button that actually exists to show as selected.
    expect(document.querySelector('[data-mode="auto"]').classList.contains('active')).toBe(true);
  });

  it('starts and stops mining, renders stats, logs and engine phases', async () => {
    const { api, cbs } = makeFullApi();
    await boot({
      api,
      mutate: () => {
        const b = document.createElement('button');
        b.id = 'mode-empty';
        b.setAttribute('data-mode', '');
        document.getElementById('mode-seg').appendChild(b);
      },
    });
    // stats before mining are ignored
    cbs.stats({ total: '9.9', acceptedLabel: '9', uptime: '9m', estDay: '$9', points: [1] });
    expect($('hashrate').textContent).toBe('0.0');
    // start() guard: invalid address + mining-only mode is a no-op
    setInput($('addr-input'), '');
    click(document.querySelector('[data-mode="mining"]'));
    click($('btn-start'));
    expect(api.startMiner).not.toHaveBeenCalled();
    // valid start
    setInput($('addr-input'), ADDR);
    click(document.querySelector('[data-mode="auto"]'));
    click($('btn-start'));
    expect(api.startMiner).toHaveBeenCalledWith({
      address: ADDR, worker: 'w1', region: 'us2', mode: 'auto', mdlAddress: '', shareLlm: false,
      cpuMining: false, xmrAddress: '', cpuThreads: 0, pool: 'herominers', coin: 'pearl', quantusAddress: '',
      cardCoins: {},
    });
    expect($('addr-static').hidden).toBe(false);
    expect($('addr-static').textContent).toBe(ADDR);
    expect($('btn-stop').hidden).toBe(false);
    // Pearl says it is starting, amber, until the card shows a hashrate.
    expect($('mine-dot').className).toBe('dot2 busy');
    expect($('mine-detail').textContent).toBe('Starting…');
    expect($('mine-detail').classList.contains('quiet')).toBe(false);
    expect($('log-term').textContent).toMatch(/starting LLMJob Earn/);
    // live stats: multi-point chart + gpu label. main sends temp 0 until the
    // engine has a reading.
    cbs.stats({ total: '1.2', acceptedLabel: '34', uptime: '5m 00s', estDay: '$0.42', gpu: 'gpu-live', temp: 0, points: [1, 2, 3] });
    expect($('mine-dot').className).toBe('dot2 on');
    expect($('mine-detail').classList.contains('quiet')).toBe(true);
    expect($('hashrate').textContent).toBe('1.2');
    expect($('accepted').textContent).toBe('34');
    expect($('uptime').textContent).toBe('5m 00s');
    expect($('estday').textContent).toBe('$0.42');
    // The engine's name wins: it is the card the core actually opened, while the
    // detected one is a startup guess that can name a different card entirely
    // (issue #226).
    expect($('device-label').textContent).toBe('gpu-live'); // no temp reported yet → bare name
    expect($('mk-line').getAttribute('d')).toMatch(/^M0 .* L480 /);
    // Once the engine reports a core temperature it rides alongside the name, so
    // a rig that keeps crashing can be checked for heat without nvidia-smi.
    cbs.stats({ total: '1.2', acceptedLabel: '34', uptime: '5m 00s', estDay: '$0.42', gpu: 'gpu-live', temp: 86.4, points: [1, 2, 3] });
    expect($('device-label').textContent).toBe('gpu-live (86°C)');
    // A long name ends in an ellipsis under the chart, so its title has all of it.
    expect($('device-label').title).toBe('gpu-live (86°C)');
    // single point (flat-span pad fallback), no gpu — the label keeps the name
    // it last showed rather than reverting to the startup guess for a frame.
    // main's accumulator keeps the last reading, so the frame still carries it.
    cbs.stats({ total: '1', acceptedLabel: '1', uptime: '1m', estDay: '$1', temp: 86.4, points: [5] });
    expect($('device-label').textContent).toBe('gpu-live (86°C)');
    // An idle pause sends a zeroed frame: the card is no longer mining, so its
    // mining temperature goes. The label used to keep it for the whole pause.
    cbs.stats({ total: '0.0', acceptedLabel: '0', uptime: '0m 00s', estDay: '$0.00', temp: 0, points: [] });
    expect($('device-label').textContent).toBe('gpu-live');

    // A temperature with NO name on the frame still lands, against the name last
    // reported. Gating the label on the engine naming the card in the SAME frame
    // made the temperature permanently undisplayable, which no unit test caught
    // because the engine's event was correct — only running the app showed the
    // bare name.
    cbs.stats({ total: '1.2', acceptedLabel: '34', uptime: '5m 00s', estDay: '$0.42', temp: 64, points: [1, 2, 3] });
    expect($('device-label').textContent).toBe('gpu-live (64°C)');
    expect($('mk-line').getAttribute('d')).toMatch(/^M0 /);
    // empty + missing points → flat line
    cbs.stats({ total: '1', acceptedLabel: '1', uptime: '1m', estDay: '$1', points: [] });
    expect($('mk-line').getAttribute('d')).toBe('M0 71 L480 71');
    cbs.stats({ total: '1', acceptedLabel: '1', uptime: '1m', estDay: '$1' });
    expect($('mk-line').getAttribute('d')).toBe('M0 71 L480 71');
    // NaN points exercise the span fallback without throwing
    cbs.stats({ total: '1', acceptedLabel: '1', uptime: '1m', estDay: '$1', points: [NaN, NaN] });
    expect($('mk-line').getAttribute('d')).toMatch(/NaN/);
    // logs with and without an explicit level
    cbs.log({ line: 'warned', level: 'warn' });
    cbs.log({ line: 'plain' });
    const lines = $('log-term').querySelectorAll('.ln');
    expect(lines[lines.length - 2].className).toBe('ln warn');
    expect(lines[lines.length - 1].className).toBe('ln info');
    expect(lines[lines.length - 1].textContent).toMatch(/plain/);
    // engine phases
    cbs.engine(null);
    cbs.engine({ phase: 'other' });
    expect($('engine-status').textContent).toBe('');
    cbs.engine({ phase: 'error', message: 'boom' });
    expect($('engine-status').hidden).toBe(false);
    expect($('engine-status').textContent).toBe('boom');
    expect($('engine-status').classList.contains('err')).toBe(true);
    cbs.engine({ phase: 'error' });
    expect($('engine-status').textContent).toMatch(/Engine setup failed/);
    // main-process stop resets the dashboard, and unlocks the pool
    expect($('set-pool').disabled).toBe(true);
    cbs.stopped();
    expect($('set-pool').disabled).toBe(false);
    expect($('btn-start').hidden).toBe(false);
    expect($('hashrate').textContent).toBe('0.0');
    expect($('device-label').textContent).toBe('RTX 4090');
    expect($('engine-status').hidden).toBe(true);
    // restart with every settings fallback (empty worker/region/mode)
    setInput($('set-worker'), '');
    $('set-pool').value = 'zz'; // no such option → '' → the pool picked, and defaults.region
    click($('mode-empty'));
    click($('btn-start'));
    // No mode falls back to 'auto', the default everywhere else. It used to be
    // 'mining', a run without the LLM that nobody chose.
    expect(api.startMiner).toHaveBeenLastCalledWith({
      address: ADDR, worker: 'this-rig', region: 'us2', mode: 'auto', mdlAddress: '', shareLlm: false,
      cpuMining: false, xmrAddress: '', cpuThreads: 0, pool: 'herominers', coin: 'pearl', quantusAddress: '',
      cardCoins: {},
    });
    // A new run forgets the last run's card, so an engine that names none (an
    // older core, or a rig with no CUDA device list to report) shows the detected
    // name again rather than a card the previous run happened to pick. Nor does
    // it keep the last run's temperature: a new START's frames read 0 until the
    // engine has a reading.
    cbs.stats({ total: '2.0', acceptedLabel: '1', uptime: '1m', estDay: '$1', temp: 0, points: [1, 2] });
    expect($('device-label').textContent).toBe('RTX 4090');
    // manual stop
    click($('btn-stop'));
    expect(api.stopMiner).toHaveBeenCalled();
    expect($('btn-start').hidden).toBe(false);
  });

  // Mining stops on the card for each LLM prompt and starts again about 10s
  // later (shared/promptPause). A dip shorter than 3s, like the app's own
  // warm-up prompt and the card coming back after it, keeps the last rate on
  // screen. A pause that lasts reads 0 and says why, and $/day keeps what
  // mining makes instead of dropping to $0.00.
  it('says when Pearl is paused for an LLM prompt, and keeps $/day through it', async () => {
    let t = 1e9;
    const now = jest.spyOn(Date, 'now').mockImplementation(() => t);
    try {
      const { api, cbs } = makeFullApi();
      await boot({ api });
      setInput($('addr-input'), ADDR);
      click($('btn-start'));
      const frame = (total, estDay, llmPaused) => cbs.stats({ total, acceptedLabel: '1', uptime: '1m', estDay, points: [1, 2], llmPaused });
      const note = () => ($('mine-detail').classList.contains('quiet') ? '' : $('mine-detail').textContent);
      frame('313.5', '$5.98', false);
      expect([$('hashrate').textContent, note(), $('estday').textContent]).toEqual(['313.5', '', '$5.98']);
      // The first seconds of a pause: the last rate stays, nothing to say yet.
      t += 1000;
      frame('0.0', '$0.00', true);
      expect([$('hashrate').textContent, note(), $('estday').textContent]).toEqual(['313.5', '', '$5.98']);
      expect($('mine-dot').className).toBe('dot2 on');
      // A pause that lasts.
      t += 3000;
      frame('0.0', '$0.00', true);
      expect([$('hashrate').textContent, note(), $('estday').textContent]).toEqual(['0.0', 'Paused for an LLM prompt', '$5.98']);
      expect($('mine-dot').className).toBe('dot2 busy');
      t += 1000;
      frame('312.9', '$5.97', false);
      expect([$('hashrate').textContent, note(), $('estday').textContent]).toEqual(['312.9', '', '$5.97']);
      expect($('mine-dot').className).toBe('dot2 on');
      // A dip with no prompt behind it: held for a moment, then shown as it is.
      t += 1000;
      frame('0.0', '$0.00', false);
      expect([$('hashrate').textContent, $('estday').textContent]).toEqual(['312.9', '$5.97']);
      t += 3000;
      frame('0.0', '$0.00', false);
      expect([$('hashrate').textContent, note(), $('estday').textContent]).toEqual(['0.0', '', '$0.00']);
      // STOP clears it. A START paused for a prompt before the card showed a
      // hashrate is still starting, with nothing to keep.
      click($('btn-stop'));
      expect(note()).toBe('');
      click($('btn-start'));
      frame('0.0', '$0.00', true);
      expect([$('hashrate').textContent, note(), $('estday').textContent]).toEqual(['0.0', 'Starting…', '$0.00']);
    } finally {
      now.mockRestore();
    }
  });

  // #331: the LLM rewards row under the card, from our server by address.
  it('shows LLM rewards once the address has some, and hides them otherwise', async () => {
    const { api } = makeFullApi();
    const rewards = (over) => Object.assign({
      today: { prl: 0.0021, usd: 0.004, tokens: 2140, requests: 1 },
      unpaidPrl: 1.25, paidPrl: 3, nextPayout: '2026-11-23',
    }, over);
    api.getLlmRewards = jest.fn().mockResolvedValue(rewards());
    await boot({ api });
    expect(api.getLlmRewards).toHaveBeenCalledWith(ADDR);
    expect($('llm-rewards').hidden).toBe(false);
    expect($('llmr-today').textContent).toBe('0.0021');
    expect($('llmr-unpaid').textContent).toBe('1.2500');
    expect($('llmr-paid').textContent).toBe('3.0000');
    expect($('llmr-tokens').textContent).toBe('2,140');
    expect($('llmr-next').textContent).toBe('Next payout Mon 23 Nov');

    // No price for today yet: the PRL reads as a dash.
    api.getLlmRewards.mockResolvedValueOnce(rewards({ today: { prl: null, tokens: 5 }, unpaidPrl: 0, paidPrl: 0 }));
    jest.advanceTimersByTime(60000);
    await flush();
    expect($('llmr-today').textContent).toBe('—');
    expect($('llm-rewards').hidden).toBe(false);

    // Nothing earned, or the server unreachable: hidden.
    api.getLlmRewards.mockResolvedValueOnce(rewards({ today: { prl: 0, tokens: 0 }, unpaidPrl: 0, paidPrl: 0 }));
    jest.advanceTimersByTime(60000);
    await flush();
    expect($('llm-rewards').hidden).toBe(true);
    api.getLlmRewards.mockResolvedValueOnce(rewards());
    jest.advanceTimersByTime(60000);
    await flush();
    expect($('llm-rewards').hidden).toBe(false);
    api.getLlmRewards.mockResolvedValueOnce(null);
    jest.advanceTimersByTime(60000);
    await flush();
    expect($('llm-rewards').hidden).toBe(true);

    // A late answer for an address that has since changed is dropped, and an
    // invalid address hides the row.
    let answer;
    api.getLlmRewards.mockReturnValueOnce(new Promise((r) => { answer = r; }));
    jest.advanceTimersByTime(60000);
    await flush();
    setInput($('addr-input'), 'nope');
    answer(rewards());
    await flush();
    expect($('llm-rewards').hidden).toBe(true);
  });

  it('refreshes the pool balance with debounce, races and resets', async () => {
    const { api } = makeFullApi();
    await boot({ api });
    api.getBalance.mockClear();
    // null balance keeps the previous value
    api.getBalance.mockResolvedValueOnce(null);
    setInput($('addr-input'), ADDR2);
    setInput($('addr-input'), ADDR2); // second input clears the pending debounce
    jest.advanceTimersByTime(600);
    await flush();
    expect(api.getBalance).toHaveBeenCalledTimes(1);
    expect($('balance').textContent).toBe('1,234.568');
    // missing usd clears the fiat line
    api.getBalance.mockResolvedValueOnce({ earned: 2, usd: null });
    setInput($('addr-input'), ADDR);
    jest.advanceTimersByTime(600);
    await flush();
    expect($('balance').textContent).toBe('2.000');
    expect($('balance-usd').textContent).toBe('');
    // stale response for a superseded address is dropped
    let resolveBal;
    api.getBalance.mockReturnValueOnce(new Promise((r) => { resolveBal = r; }));
    setInput($('addr-input'), ADDR2);
    jest.advanceTimersByTime(600);
    await flush();
    setInput($('addr-input'), ADDR);
    resolveBal({ earned: 99, usd: 1 });
    await flush();
    expect($('balance').textContent).not.toBe('99.000');
    // invalid address resets balances and shows the wallet link
    setInput($('addr-input'), 'nope');
    expect($('balance').textContent).toBe('0.000');
    expect($('balance-usd').textContent).toBe('≈ $0.00');
    expect($('balance-meta').hidden).toBe(true);
    expect($('get-wallet').hidden).toBe(false);
    // the minute poll ticks without a valid address (guard path)
    api.getBalance.mockClear();
    jest.advanceTimersByTime(60000);
    expect(api.getBalance).not.toHaveBeenCalled();
  });

  // A first run downloads a ~5 GB model; the hero has to say so. Otherwise it
  // shows the model name and a grey dot the whole time, which looks identical to
  // "nothing is happening" and gets users clicking START over and over.
  it('shows the download/startup note on the hero until the LLM is ready', async () => {
    const { api, cbs } = makeFullApi();
    await boot({ api });

    cbs.llm({ note: 'downloading model gemma… 42%' });
    expect($('llm-hero-detail').textContent).toBe('downloading model gemma… 42%');
    expect($('llm-hero-detail').classList.contains('quiet')).toBe(false);
    expect($('llm-hero-dot').className).toBe('dot2 busy');

    cbs.llm({ note: 'Starting…' });
    expect($('llm-hero-detail').textContent).toBe('Starting…');

    // A real error outranks the note — the note is only ever "still working".
    cbs.llm({ note: 'Starting…', error: 'Needs ~4 GB free VRAM' });
    expect($('llm-hero-detail').textContent).toBe('Needs ~4 GB free VRAM');
    expect($('llm-hero-dot').className).toBe('dot2 err');

    // …and so does being ready, so a stale note can't linger over a live model.
    makeReady(cbs, { note: 'Starting…' });
    expect($('llm-hero-detail').textContent).toBe('gemma');
    expect($('llm-hero-detail').classList.contains('quiet')).toBe(true);
    expect($('llm-col').title).toBe('gemma');
    expect($('llm-hero-dot').className).toBe('dot2 on');
  });

  it('renders llm status transitions on the hero and gates', async () => {
    const { api, cbs } = makeFullApi();
    await boot({ api });
    cbs.llm({ error: 'GPU died' });
    expect($('llm-hero-dot').className).toBe('dot2 err');
    expect($('llm-hero-detail').textContent).toBe('GPU died');
    expect($('llm-hero-detail').classList.contains('err')).toBe(true);
    // The whole reason a card is held back is on hover; the line has room for
    // only a few words of it.
    cbs.llm({ error: 'GPU kept failing — START LLM to retry', held: 'it kept losing GPU 0' });
    expect($('llm-hero-detail').textContent).toBe('GPU kept failing — START LLM to retry');
    expect($('llm-col').title).toBe('it kept losing GPU 0');
    cbs.llm({ error: 'GPU died' });
    expect($('llm-hero-detail').classList.contains('quiet')).toBe(false);
    expect($('llm-hero-tps').textContent).toBe('0.0');
    makeReady(cbs);
    expect($('llm-hero-tps').textContent).toBe('12.3');
    expect($('llm-hero-dot').className).toBe('dot2 on');
    expect($('llm-hero-detail').textContent).toBe('gemma');
    expect($('chat-running').hidden).toBe(false);
    expect($('chat-stopped').hidden).toBe(true);
    expect($('api-running').hidden).toBe(false);
    expect($('api-endpoint-url').textContent).toBe(ENDPOINT);
    expect($('api-model').textContent).toBe('gemma');
    // The VRAM and context of whatever is served, not a fixed Gemma label.
    cbs.llm({ ready: true, model: 'Qwen3.8-27B-UD-Q4_K_XL', vramMb: 24518, ctxSize: 131072 });
    expect($('api-model-meta').textContent).toBe('~24 GB VRAM · 128K ctx');
    cbs.llm({ ready: true, model: 'gemma', vramMb: 4096, ctxSize: 32768 });
    expect($('api-model-meta').textContent).toBe('~4 GB VRAM · 32K ctx');
    // ready without endpoint keeps the last endpoint text, model is remembered
    cbs.llm({ ready: true });
    expect($('api-endpoint-url').textContent).toBe(ENDPOINT);
    expect($('llm-hero-detail').textContent).toBe('gemma');
    expect($('llm-hero-tps').textContent).toBe('0.0');
    // stopped again
    cbs.llm({});
    expect($('chat-stopped').hidden).toBe(false);
    expect($('api-stopped').hidden).toBe(false);
    expect($('chat-stopped-model').textContent).toBe('gemma');
  });

  it('runs the chat loop: send, stream, done, errors and new chat', async () => {
    const { api, cbs } = makeFullApi();
    await boot({ api });
    // submitting the pristine empty composer is a no-op
    submitChat();
    // not ready yet → submit is swallowed
    setInput($('chat-input'), 'early');
    expect($('chat-send').disabled).toBe(true);
    submitChat();
    expect(api.sendChat).not.toHaveBeenCalled();
    // ready without a model name → header falls back
    cbs.llm({ ready: true });
    setInput($('chat-input'), '  hi  ');
    expect($('chat-send').disabled).toBe(false);
    submitChat();
    expect($('chat-model').textContent).toBe('gemma-4-E4B-it');
    expect($('chat-head').hidden).toBe(false);
    expect($('chat-empty').hidden).toBe(true);
    expect(api.sendChat).toHaveBeenCalledWith([{ role: 'user', content: 'hi' }]);
    expect($('chat-input').value).toBe('');
    expect($('chat-send').disabled).toBe(true);
    let msgs = $('chat-messages').querySelectorAll('.chat-msg');
    expect(msgs).toHaveLength(2);
    expect(msgs[0].className).toBe('chat-msg user');
    expect(msgs[1].className).toBe('chat-msg assistant');
    expect(msgs[1].querySelector('.bubble').classList.contains('streaming')).toBe(true);
    // two addMsg calls queued a single rAF (throttled), flushing scrolls
    expect(rafQueue).toHaveLength(1);
    flushRaf();
    // deltas: null and empty are ignored, text appends
    cbs.chatDelta(null);
    cbs.chatDelta({ text: '' });
    cbs.chatDelta({ text: 'Hel' });
    flushRaf();
    cbs.chatDelta({ text: 'lo' });
    expect(msgs[1].querySelector('.bubble').textContent).toBe('Hello');
    // guards while streaming: submit, suggestion chip and new-chat are no-ops
    setInput($('chat-input'), 'while streaming');
    submitChat();
    click($('chat-suggestions').children[0]);
    click($('chat-new'));
    expect(api.sendChat).toHaveBeenCalledTimes(1);
    expect($('chat-messages').querySelectorAll('.chat-msg')).toHaveLength(2);
    // a ready status mid-stream does not abort the reply
    cbs.llm({ ready: true, model: 'gemma' });
    // done ends the stream; a duplicate done is ignored
    cbs.chatDone();
    expect(msgs[1].querySelector('.bubble').classList.contains('streaming')).toBe(false);
    cbs.chatDone();
    // a stray delta after the stream ended is dropped
    cbs.chatDelta({ text: 'late-delta' });
    expect(msgs[1].querySelector('.bubble').textContent).toBe('Hello');
    // a stray error with no active bubble only re-enables the composer
    cbs.chatError({ message: 'late' });
    // suggestion chip sends the canned prompt with history attached
    click($('tab-chat'));
    click($('chat-suggestions').children[0]);
    expect(api.sendChat).toHaveBeenCalledTimes(2);
    expect(api.sendChat.mock.calls[1][0]).toHaveLength(3);
    expect($('chat-model').textContent).toBe('gemma');
    // immediate done with no deltas stores an empty reply
    cbs.chatDone();
    // error without a message and without stream text
    setInput($('chat-input'), 'q1');
    submitChat();
    cbs.chatError(null);
    msgs = $('chat-messages').querySelectorAll('.chat-msg');
    let bubble = msgs[msgs.length - 1].querySelector('.bubble');
    expect(bubble.textContent).toBe('⚠ the chat request failed');
    expect(bubble.classList.contains('err')).toBe(true);
    // error after partial text keeps the partial reply
    setInput($('chat-input'), 'q2');
    submitChat();
    cbs.chatDelta({ text: 'part' });
    cbs.chatError({ message: 'oops' });
    msgs = $('chat-messages').querySelectorAll('.chat-msg');
    bubble = msgs[msgs.length - 1].querySelector('.bubble');
    expect(bubble.textContent).toBe('part\n\n⚠ oops');
    // llm dying mid-stream unbricks the composer via a synthetic error
    setInput($('chat-input'), 'q3');
    submitChat();
    cbs.llm({ ready: false });
    msgs = $('chat-messages').querySelectorAll('.chat-msg');
    bubble = msgs[msgs.length - 1].querySelector('.bubble');
    expect(bubble.textContent).toMatch(/the local LLM stopped/);
    // new chat wipes the thread (on the chat tab, then off it)
    makeReady(cbs);
    click($('chat-new'));
    expect($('chat-messages').children).toHaveLength(0);
    expect($('chat-empty').hidden).toBe(false);
    expect($('chat-head').hidden).toBe(true);
    click($('tab-mine'));
    click($('chat-new'));
    // whitespace-only submit is ignored
    setInput($('chat-input'), '   ');
    submitChat();
    expect(api.sendChat).toHaveBeenCalledTimes(5);
    // ending a stream off the chat tab skips the refocus
    click($('tab-chat'));
    setInput($('chat-input'), 'q4');
    submitChat();
    click($('tab-mine'));
    cbs.chatDone();
  });

  it('promotes the compute mode when starting the LLM from a gate', async () => {
    const { api, cbs } = makeFullApi();
    await boot({ api });
    const startLlm = document.querySelector('[data-start-llm]');
    // auto mode starts as-is
    click(startLlm);
    expect(api.startMiner).toHaveBeenCalledTimes(1);
    expect(api.startMiner.mock.calls[0][0].mode).toBe('auto');
    // START LLM, unlike START, gives a card that kept losing its GPU another
    // try, and says so before the start.
    expect(api.retryLlm).toHaveBeenCalledTimes(1);
    expect(api.retryLlm.mock.invocationCallOrder[0]).toBeLessThan(api.startMiner.mock.invocationCallOrder[0]);
    click($('btn-stop'));
    // mining-only + valid address → auto (was 'both', which meant the same)
    click(document.querySelector('[data-mode="mining"]'));
    click(startLlm);
    expect(api.startMiner.mock.calls[1][0].mode).toBe('auto');
    click($('btn-stop'));
    // mining-only + no address → llm-only
    setInput($('addr-input'), '');
    click(document.querySelector('[data-mode="mining"]'));
    click(startLlm);
    expect(api.startMiner.mock.calls[2][0].mode).toBe('llm');
    // already ready → no-op
    makeReady(cbs);
    click(startLlm);
    expect(api.startMiner).toHaveBeenCalledTimes(3);
    expect(api.retryLlm).toHaveBeenCalledTimes(3);
    // START never does.
    click($('btn-stop'));
    click($('btn-start'));
    expect(api.retryLlm).toHaveBeenCalledTimes(3);
  });

  it('copies and opens the API endpoint', async () => {
    const { api, cbs } = makeFullApi();
    await boot({ api });
    makeReady(cbs);
    click($('api-copy'));
    expect(api.copyText).toHaveBeenCalledWith(ENDPOINT);
    expect($('api-copy').textContent).toBe('Copied');
    jest.advanceTimersByTime(1200);
    expect($('api-copy').textContent).toBe('Copy API');
    click($('api-endpoint-url'));
    expect(api.copyText).toHaveBeenCalledTimes(2);
    jest.advanceTimersByTime(1200);
    click($('api-open'));
    expect(api.openExternal).toHaveBeenCalledWith(WEB_URL);
    // no webUrl → falls back to the endpoint
    cbs.llm({ ready: true, endpoint: ENDPOINT });
    click($('api-open'));
    expect(api.openExternal).toHaveBeenLastCalledWith(ENDPOINT);
    // external links go through the bridge
    click($('get-wallet'));
    expect(api.openExternal).toHaveBeenLastCalledWith('https://github.com/pearl-research-labs/pearl/releases');
  });

  it('links and unlinks the node with pairing tokens', async () => {
    const { api, cbs } = makeFullApi();
    await boot({ api });
    // empty token → inline error
    click($('connect-link'));
    expect($('connect-error').hidden).toBe(false);
    expect($('connect-error').textContent).toMatch(/pairing token first/);
    expect(api.connectNode).not.toHaveBeenCalled();
    // pairing token flow toggle
    click($('connect-pair-toggle'));
    expect($('connect-pair').hidden).toBe(false);
    expect(document.activeElement).toBe($('connect-token'));
    click($('connect-pair-toggle'));
    expect($('connect-pair').hidden).toBe(true);
    // successful link uses the worker name
    $('connect-token').value = '  tok-1  ';
    click($('connect-link'));
    await flush();
    expect(api.connectNode).toHaveBeenCalledWith({ token: 'tok-1', name: 'w1' });
    expect($('connect-link').textContent).toBe('Link');
    expect($('connect-done').hidden).toBe(false);
    expect($('connect-form').hidden).toBe(true);
    expect($('connected-avatar').textContent).toBe('A');
    expect($('connected-title').textContent).toBe('alice');
    expect($('connected-name').textContent).toBe('rig-a');
    expect($('connect-token').value).toBe('');
    expect($('connect-hint').textContent).toBe('');
    // rename shortcut jumps to settings
    click($('connected-rename'));
    expect($('view-settings').hidden).toBe(false);
    // disconnect
    click($('connect-disconnect'));
    await flush();
    expect(api.disconnectNode).toHaveBeenCalled();
    expect($('connect-form').hidden).toBe(false);
    expect($('connect-hint').textContent).toBe('Not linked to an account');
    // failure with a server error message; empty worker omits the name
    setInput($('set-worker'), '');
    api.connectNode.mockResolvedValueOnce({ success: false, error: 'bad token' });
    $('connect-token').value = 'tok-2';
    click($('connect-link'));
    await flush();
    expect(api.connectNode).toHaveBeenLastCalledWith({ token: 'tok-2', name: undefined });
    expect($('connect-error').textContent).toBe('bad token');
    // null response → generic failure, via the Enter key
    api.connectNode.mockResolvedValueOnce(null);
    $('connect-token').value = 'tok-3';
    $('connect-token').dispatchEvent(new window.KeyboardEvent('keydown', { key: 'Enter', cancelable: true }));
    await flush();
    expect($('connect-error').textContent).toBe('Connection failed.');
    // failure without an error string → generic failure
    api.connectNode.mockResolvedValueOnce({ success: false });
    $('connect-token').value = 'tok-4';
    click($('connect-link'));
    await flush();
    expect($('connect-error').textContent).toBe('Connection failed.');
    // other keys don't submit
    api.connectNode.mockClear();
    $('connect-token').dispatchEvent(new window.KeyboardEvent('keydown', { key: 'a' }));
    expect(api.connectNode).not.toHaveBeenCalled();
    // dashboard button
    click($('connect-dashboard'));
    expect(api.openNodeDashboard).toHaveBeenCalled();
    // pushed node status with minimal fields
    cbs.node({ connected: true });
    expect($('connected-title').textContent).toBe('Connected');
    expect($('connected-name').textContent).toBe('this rig');
    cbs.node({ connected: true, nodeId: 'n9' });
    expect($('connected-name').textContent).toBe('n9');
    cbs.node(null);
    expect($('connect-form').hidden).toBe(false);
  });

  it('drives the update checker through its phases', async () => {
    const { api, cbs } = makeFullApi();
    await boot({ api });
    click($('btn-check-update'));
    expect(api.checkForUpdate).toHaveBeenCalledTimes(1);
    expect($('btn-check-update').disabled).toBe(true);
    expect($('btn-check-update').textContent).toBe('Checking…');
    expect($('btn-check-update').classList.contains('checking')).toBe(true);
    expect($('btn-check-update').querySelector('svg')).not.toBeNull();
    cbs.update(null);
    cbs.update({ show: true, phase: 'checking', text: 'Checking for updates…' });
    expect($('update-status').hidden).toBe(true);
    expect($('btn-check-update').textContent).toBe('Checking…');
    // transient "up to date" note auto-dismisses; a second one resets the timer
    cbs.update({ show: true, phase: 'none', text: 'Up to date', transient: true });
    expect($('update-status').hidden).toBe(false);
    expect($('update-status').textContent).toBe('Up to date');
    expect($('btn-check-update').disabled).toBe(false);
    expect($('btn-check-update').textContent).toBe('Check for updates');
    expect($('btn-check-update').classList.contains('checking')).toBe(false);
    cbs.update({ show: true, phase: 'none', text: 'Still up to date', transient: true });
    jest.advanceTimersByTime(5000);
    expect($('update-status').hidden).toBe(true);
    // error state
    cbs.update({ show: true, phase: 'error', text: 'download failed', error: true });
    expect($('update-status').classList.contains('err')).toBe(true);
    // downloaded → the button becomes install-and-restart
    cbs.update({ show: true, phase: 'downloaded', text: 'Restart to update', ready: true });
    expect($('btn-check-update').textContent).toBe('Update & restart');
    expect($('btn-check-update').classList.contains('ready')).toBe(true);
    expect($('update-status').classList.contains('err')).toBe(false);
    click($('btn-check-update'));
    expect(api.installUpdate).toHaveBeenCalledTimes(1);
    expect(api.checkForUpdate).toHaveBeenCalledTimes(1);
  });

  it('debounces window refits through the resize observer', async () => {
    const { api } = makeFullApi();
    await boot({ api, resizeObserver: ROStub });
    const appEl = document.querySelector('.app');
    expect(ROStub.observed).toBe(appEl);
    let height = 0;
    appEl.getBoundingClientRect = () => ({ height });

    height = 500;
    ROStub.cb();
    jest.advanceTimersByTime(40);
    height = 600;
    ROStub.cb(); // a further height change resets the pending debounce
    jest.advanceTimersByTime(40);
    expect(api.fitWindow).not.toHaveBeenCalled();
    jest.advanceTimersByTime(40);
    expect(api.fitWindow).toHaveBeenCalledTimes(1);
  });

  // The reported bug: "the window keeps resizing automatically… it also starts
  // again as soon as I try to resize it manually". A ResizeObserver reports
  // width as well as height, and the fit only ever changes height — so a frame
  // resize that nudged .app's width (scrollbar, or DIP rounding on a scaled
  // display) asked for another fit, which nudged it again, forever.
  it('ignores width-only resizes so a fit cannot retrigger itself', async () => {
    const { api } = makeFullApi();
    await boot({ api, resizeObserver: ROStub });
    const appEl = document.querySelector('.app');
    appEl.getBoundingClientRect = () => ({ height: 500 }); // height never changes

    ROStub.cb(); // first observation: the height is new, so one fit is right
    jest.advanceTimersByTime(80);
    expect(api.fitWindow).toHaveBeenCalledTimes(1);

    ROStub.cb(); // the fit perturbed the width — must not schedule another
    ROStub.cb();
    jest.advanceTimersByTime(500);
    expect(api.fitWindow).toHaveBeenCalledTimes(1);
  });
});

describe('partial bridge (fallback settings, missing action methods)', () => {
  it('applies every settings fallback and skips absent bridge calls', async () => {
    const { api, cbs } = makePartialApi();
    await boot({ api });
    expect($('addr-input').value).toBe('');
    // No config, so no machine name to fall back to; main fills the default.
    expect($('set-worker').value).toBe('');
    expect($('set-pool').options).toHaveLength(0);
    // No pools from main, so no pool name to give.
    expect($('set-pool').getAttribute('aria-label')).toBe('Pool');
    // A falsy stored mode falls back to DEFAULT_MODE, not to mining-only:
    // mining-only switches the LLM off silently, which reads as "the LLM is
    // broken" with nothing in the logs to say otherwise.
    expect($('mode-hint').textContent).toMatch(/Balances mining/);
    // START is live even with no payout address, because auto can serve the LLM
    // on its own. A real fresh install behaves the same way, since main sends
    // DEFAULT_MODE; only the old mining-only fallback made it look disabled.
    expect($('btn-start').disabled).toBe(false);
    expect($('device-label').textContent).toBe('GpuB');
    expect($('app-version').textContent).toBe('—'); // empty version ignored
    // balance refreshes bail on the missing invoke methods
    setInput($('addr-input'), ADDR);
    jest.advanceTimersByTime(600);
    await flush();
    expect($('balance').textContent).toBe('0.000');
    // ready llm but no sendChat → submit is swallowed
    cbs.llm({ ready: true, endpoint: ENDPOINT });
    setInput($('chat-input'), 'hello');
    submitChat();
    expect($('chat-messages').children).toHaveLength(0);
    // copy without a clipboard bridge still flashes Copied
    click($('api-copy'));
    expect($('api-copy').textContent).toBe('Copied');
    jest.advanceTimersByTime(1200);
    expect($('api-copy').textContent).toBe('Copy API');
    // open with a url but no shell bridge
    click($('api-open'));
    // the network switch and its address without the bridge
    $('set-share').checked = true;
    $('set-share').dispatchEvent(new window.Event('change', { bubbles: true }));
    cbs.llm({ ready: true, endpoint: ENDPOINT, lan: { urls: ['http://192.168.0.5:8000/v1'], error: null } });
    click($('api-lan-url'));
    // connect/disconnect/dashboard without the node bridge
    $('connect-token').value = 'tok';
    click($('connect-link'));
    await flush();
    expect($('connect-link').disabled).toBe(false);
    click($('connect-disconnect'));
    await flush();
    click($('connect-dashboard'));
    // start/stop without the miner bridge still flip local state
    click($('btn-start'));
    expect($('btn-stop').hidden).toBe(false);
    click($('btn-stop'));
    expect($('btn-start').hidden).toBe(false);
    // START LLM without the retry bridge still starts
    cbs.llm({});
    click(document.querySelector('[data-start-llm]'));
    expect($('btn-stop').hidden).toBe(false);
    click($('btn-stop'));
    // update ready but no installer; then not-ready with no checker
    cbs.update({ show: true, phase: 'downloaded', text: 'r', ready: true });
    click($('btn-check-update'));
    cbs.update({ show: true, phase: 'none', text: 'n' });
    click($('btn-check-update'));
    expect($('btn-check-update').textContent).toBe('Check for updates');
    // external link without the shell bridge
    click($('get-wallet'));
  });
});

describe('no bridge at all', () => {
  it('boots and stays interactive with window.llmjob missing', async () => {
    await boot({ noApi: true });
    expect($('set-pool').options).toHaveLength(0);
    expect($('chat-suggestions').children).toHaveLength(3);
    expect($('mode-hint').textContent).toMatch(/Balances mining/); // default auto
    expect($('device-label').textContent).toBe('GPU · auto-detect');
    // auto mode can start even with no address or miner bridge
    click($('btn-start'));
    expect($('btn-stop').hidden).toBe(false);
    expect($('log-term').textContent).toMatch(/starting LLMJob Earn/);
    click($('btn-stop'));
    // chat gated (llm never comes up)
    setInput($('chat-input'), 'x');
    submitChat();
    expect($('chat-messages').children).toHaveLength(0);
    // endpoint actions with no endpoint
    click($('api-copy'));
    expect($('api-copy').textContent).toBe('Copy API');
    click($('api-open'));
    // connect actions bail
    $('connect-token').value = 'tok';
    click($('connect-link'));
    await flush();
    expect($('connect-done').hidden).toBe(true);
    click($('connect-disconnect'));
    await flush();
    click($('connect-dashboard'));
    // update check bails
    click($('btn-check-update'));
    expect($('btn-check-update').textContent).toBe('Check for updates');
    // external links are inert but preventDefault'd
    click($('get-wallet'));
  });
});

describe('deferred init and window-fit guards', () => {
  it('waits for DOMContentLoaded when the document is still loading', async () => {
    Object.defineProperty(document, 'readyState', { configurable: true, get: () => 'loading' });
    try {
      loadRenderer({ api: { fitWindow: jest.fn() } }); // no ResizeObserver → fit bails
      expect($('chat-suggestions').children).toHaveLength(0); // init deferred
      document.dispatchEvent(new window.Event('DOMContentLoaded'));
      await flush();
      expect($('chat-suggestions').children).toHaveLength(3);
    } finally {
      delete document.readyState;
    }
  });

  // A rig with no nvidia-smi has only the engine's label to go on, so it must
  // still get a name rather than an empty device row — the same fallback the
  // miner report keeps.
  it('falls back to the engine label when the GPU probe finds nothing', async () => {
    const { api, cbs } = makeFullApi();
    api.detectGpu = jest.fn().mockResolvedValue('');
    await boot({ api });
    expect($('device-label').textContent).toBe('GPU · auto-detect');

    setInput($('addr-input'), ADDR);
    click($('btn-start'));

    // Neither source has a name yet: no nvidia-smi, and the engine has not
    // named the card either. There is nothing to label the row with, so it is
    // left alone rather than reading "undefined (71°C)".
    cbs.stats({ total: '1.2', acceptedLabel: '3', uptime: '1m 00s', estDay: '$0.10', temp: 71, points: [1, 2, 3] });
    expect($('device-label').textContent).toBe('GPU · auto-detect');

    cbs.stats({ total: '1.2', acceptedLabel: '3', uptime: '1m 00s', estDay: '$0.10', gpu: 'RTX 5090', temp: 71, points: [1, 2, 3] });
    expect($('device-label').textContent).toBe('RTX 5090 (71°C)');
  });

  it('skips the resize observer when the app root is missing', async () => {
    const api = { fitWindow: jest.fn(), detectGpu: jest.fn().mockResolvedValue('') };
    await boot({
      api,
      resizeObserver: ROStub,
      mutate: () => { document.querySelector('.app').className = ''; },
    });
    expect(ROStub.observed).toBeUndefined();
    // detectGpu resolved falsy → label untouched
    expect($('device-label').textContent).toBe('GPU · auto-detect');
  });
});

describe('init interleavings', () => {
  it('does not clobber a session started while gpu detection is in flight', async () => {
    const { api } = makeFullApi();
    let resolveGpu;
    api.detectGpu = jest.fn(() => new Promise((r) => { resolveGpu = r; }));
    loadRenderer({ api });
    await flush(); // init parked awaiting detectGpu
    click($('btn-start')); // user starts mining mid-init
    expect(api.startMiner).toHaveBeenCalledTimes(1);
    resolveGpu('GPU-X');
    await flush();
    // mining → the label and region are left alone
    expect($('device-label').textContent).toBe('GPU · auto-detect');
    expect(api.detectRegion).not.toHaveBeenCalled();
  });

  it('resumes mining from saved settings', async () => {
    const { api } = makeFullApi();
    api.getSettings.mockResolvedValue({ address: ADDR, mode: 'mining', resumeMining: true });
    await boot({ api });
    expect(api.startMiner).toHaveBeenCalledTimes(1);
    expect(api.startMiner.mock.calls[0][0].mode).toBe('mining');
    expect($('btn-stop').hidden).toBe(false);
  });

  it('does not resume without a valid payout address', async () => {
    const { api } = makeFullApi();
    api.getSettings.mockResolvedValue({ address: 'bad', mode: 'mining', resumeMining: true });
    await boot({ api });
    expect(api.startMiner).not.toHaveBeenCalled();
    expect($('btn-start').hidden).toBe(false);
  });

  // An update restart saves resumeMining for any running START. LLM-only and
  // Auto start without a payout address, so they resume without one too.
  it.each(['llm', 'auto'])('resumes an %s START that has no payout address', async (mode) => {
    const { api } = makeFullApi();
    api.getSettings.mockResolvedValue({ address: '', mode, resumeMining: true });
    await boot({ api });
    expect(api.startMiner).toHaveBeenCalledTimes(1);
    expect(api.startMiner.mock.calls[0][0].mode).toBe(mode);
    expect($('btn-stop').hidden).toBe(false);
  });
});

// The Mine view's height, asserted against the stylesheet rather than the DOM.
//
// jsdom does no layout, so the bug this guards cannot be caught by rendering:
// #view-mine was pinned to a hard `height: 470px` alongside the views that
// scroll internally, and the update banner (which sits inside it, above content
// of a fixed size) pushed the START button straight out the bottom of its own
// section and across the footer -- 39px over VIEW LOGS / NEED HELP.
//
// Nothing clipped or scrolled either, which is why it looked like a paint bug:
// a fixed height means the overflow never grows .app, so the renderer's
// ResizeObserver never fires and the window is never refitted.
describe('mine view height', () => {
  const CSS = fs.readFileSync(path.join(__dirname, '..', 'src', 'renderer', 'styles.css'), 'utf8');

  // Every rule whose selector list mentions #view-mine, as [selector, body].
  const mineRules = CSS
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .split('}')
    .map((chunk) => chunk.split('{'))
    .filter((p) => p.length === 2 && /(^|,)\s*#view-mine\s*(,|$)/.test(p[0]))
    .map(([sel, body]) => [sel.trim(), body.trim()]);

  it('is bounded by min-height, never a fixed height', () => {
    expect(mineRules.length).toBeGreaterThan(0);
    const decls = mineRules.map(([, body]) => body).join(';');
    // A bare `height:` on this view is the regression; min-height is the fix.
    expect(/(^|;)\s*height\s*:/.test(decls)).toBe(false);
    expect(/min-height\s*:\s*(calc\(\s*)?\d/.test(decls)).toBe(true);
  });

  // The views that scroll internally still need a definite height, or their
  // flex children (chat list, log terminal) grow instead of scrolling.
  // main logs at info, warn and error. Each level has a colour of its own, so a
  // warning does not look like an ordinary line. Warnings had none.
  it('gives every log level its own colour', () => {
    const bare = CSS.replace(/\/\*[\s\S]*?\*\//g, '');
    const colour = (sel) => {
      const rule = bare.split('}').map((c) => c.split('{')).find((p) => p.length === 2 && p[0].trim() === sel);
      const m = rule && rule[1].match(/color:\s*([^;]+)/);
      return m ? m[1].trim() : null;
    };
    const levels = ['info', 'warn', 'error'].map((l) => colour('.log-term .ln.' + l + ' .m'));
    expect(levels.every(Boolean)).toBe(true);
    expect(new Set([colour('.log-term .ln .m'), ...levels]).size).toBe(4);
  });

  it('leaves the internally-scrolling views on a fixed height', () => {
    expect(/#view-chat[^{]*{[^}]*height:\s*(calc\(\s*)?\d/.test(CSS.replace(/\/\*[\s\S]*?\*\//g, ''))).toBe(true);
  });

  // A window taller than the content is filled by adding --fill to every view
  // and to the chart. A view left out would leave the footer short of the
  // bottom on that tab, or, for Mine, push START/STOP down without the chart.
  it('adds the spare height of a taller window to every view and the chart', () => {
    const bare = CSS.replace(/\/\*[\s\S]*?\*\//g, '');
    const body = (sel) => {
      const rule = bare.split('}').map((c) => c.split('{')).find((p) => p.length === 2 && p[0].split(',').map((s) => s.trim()).includes(sel));
      return rule ? rule[1] : '';
    };
    for (const v of ['#view-chat', '#view-api', '#view-settings', '#view-logs']) {
      expect(body(v)).toMatch(/(^|;)\s*height:\s*calc\(470px \+ var\(--fill, 0px\)\)/);
    }
    expect(body('#view-mine')).toMatch(/min-height:\s*calc\(470px \+ var\(--fill, 0px\)\)/);
    // The chart's own height matches the svg's height attribute and CHART_PX.
    expect(body('.chart-card svg')).toMatch(/height:\s*calc\(108px \+ var\(--fill, 0px\)\)/);
    expect(HTML).toMatch(/<svg id="mk-chart" viewBox="0 0 480 72" width="100%" height="108"/);
  });

  // "starting…" under Monero and the LLM comes and goes on every START. As a
  // line of its own it made the card, and so the window, grow and then shrink
  // back, so it hangs in the gap above the chart, out of the layout, and its
  // line fits in that gap.
  it('shows a reading\'s status line without changing the card\'s height', () => {
    const bare = CSS.replace(/\/\*[\s\S]*?\*\//g, '');
    const body = (sel) => {
      const rule = bare.split('}').map((c) => c.split('{')).find((p) => p.length === 2 && p[0].split(',').map((s) => s.trim()).includes(sel));
      return rule ? rule[1] : '';
    };
    expect(body('.reading')).toMatch(/position:\s*relative/);
    expect(body('.reading-detail')).toMatch(/position:\s*absolute/);
    expect(body('.reading-detail')).toMatch(/top:\s*100%/);
    const px = (rule, prop) => Number(body(rule).match(new RegExp('(?:^|;)\\s*' + prop + ':\\s*(\\d+)px'))[1]);
    expect(px('.reading-detail', 'margin-top') + px('.reading-detail', 'line-height')).toBeLessThanOrEqual(px('.readings', 'margin-bottom'));
  });
});

// A window made taller than the content by hand: snapped to half the screen, or
// maximised. jsdom does no layout, so .app's height is modelled as styles.css
// lays it out: the content's own height plus whatever --fill the renderer set.
describe('a window taller than the content', () => {
  const root = () => document.documentElement;
  const fill = () => root().style.getPropertyValue('--fill');
  let content;
  let innerHeight;
  let saved;

  beforeEach(() => {
    saved = Object.getOwnPropertyDescriptor(window, 'innerHeight');
    Object.defineProperty(window, 'innerHeight', { configurable: true, get: () => innerHeight });
  });
  afterEach(() => {
    if (saved) Object.defineProperty(window, 'innerHeight', saved);
    else delete window.innerHeight;
  });

  // Boots fitted: the first observation asks for a fit, as on every launch.
  async function bootFitted(api) {
    await boot({ api, resizeObserver: ROStub });
    content = 653;
    innerHeight = 653;
    document.querySelector('.app').getBoundingClientRect = () => ({ height: content + (parseFloat(fill()) || 0) });
    ROStub.cb();
    jest.advanceTimersByTime(80);
    expect(api.fitWindow).toHaveBeenCalledTimes(1);
  }
  const resizeTo = (h) => { innerHeight = h; ROStub.cb(); };
  const contentTo = (h) => { content = h; ROStub.cb(); };
  const ys = (d) => d.split(/[ML]\s*/).filter(Boolean).map((p) => Number(p.trim().split(/\s+/)[1]));

  it('watches the window as well as the content', async () => {
    const observed = [];
    class Spy { constructor(cb) { Spy.cb = cb; } observe(elm) { observed.push(elm); } }
    await boot({ api: makeFullApi().api, resizeObserver: Spy });
    expect(observed).toEqual([root(), document.querySelector('.app')]);
  });

  it('leaves a fitted window exactly as it was', async () => {
    const { api } = makeFullApi();
    await bootFitted(api);
    resizeTo(653);
    expect(fill()).toBe('');
    // A fit can leave a pixel or two; that is not spare height.
    resizeTo(655);
    expect(fill()).toBe('');
    expect($('mk-chart').getAttribute('viewBox')).toBe('0 0 480 72');
    expect($('mk-line').getAttribute('d')).toBe('M0 71 L480 71');
    expect($('mk-area').getAttribute('d')).toBe('M0 72 L0 71 L480 71 L480 72 Z');
  });

  it('gives the spare height to the views and the chart, and takes it back', async () => {
    const { api } = makeFullApi();
    await bootFitted(api);
    resizeTo(720); // the 654x759 half of a 1280x800 screen
    expect(fill()).toBe('67px');
    // 108 + 67 px tall at the same 1.5 px per unit: 72 * 175 / 108 = 116.7.
    expect($('mk-chart').getAttribute('viewBox')).toBe('0 0 480 116.7');
    expect($('mk-line').getAttribute('d')).toBe('M0 115.7 L480 115.7');
    expect($('mk-area').getAttribute('d')).toBe('M0 116.7 L0 115.7 L480 115.7 L480 116.7 Z');
    ROStub.cb(); // the fill grew .app; the content did not change, so nothing moves
    expect(fill()).toBe('67px');
    resizeTo(653);
    expect(fill()).toBe('');
    expect($('mk-chart').getAttribute('viewBox')).toBe('0 0 480 72');
    // Shorter than the content: no fill, the page scrolls as before.
    resizeTo(600);
    expect(fill()).toBe('');
    jest.advanceTimersByTime(500);
    expect(api.fitWindow).toHaveBeenCalledTimes(1);
  });

  it('draws the line at the same scale, only taller', async () => {
    const { api, cbs } = makeFullApi();
    await bootFitted(api);
    setInput($('addr-input'), ADDR);
    click($('btn-start'));
    cbs.stats({ total: '226.0', acceptedLabel: '9', uptime: '5m', estDay: '$2.50', gpu: 'g', points: [226, 226, 225, 226, 120, 118, 119, 121] });
    const before = ys($('mk-line').getAttribute('d'));
    resizeTo(761); // 108 px spare doubles the chart: 72 units become 144
    expect($('mk-chart').getAttribute('viewBox')).toBe('0 0 480 144');
    const after = ys($('mk-line').getAttribute('d'));
    // Each is rounded to 0.1, so doubling can be off by up to 0.15.
    after.forEach((y, i) => expect(Math.abs(y - 2 * before[i])).toBeLessThanOrEqual(0.151));
    // Stopping draws the flat line at the new height.
    click($('btn-stop'));
    expect($('mk-line').getAttribute('d')).toBe('M0 143 L480 143');
  });

  it('keeps a taller window its size while the content changes, until it no longer fits', async () => {
    const { api } = makeFullApi();
    await bootFitted(api);
    resizeTo(720);
    contentTo(638); // a shorter tab: the fill takes the difference
    expect(fill()).toBe('82px');
    contentTo(703); // the update banner: still fits
    expect(fill()).toBe('17px');
    jest.advanceTimersByTime(500);
    expect(api.fitWindow).toHaveBeenCalledTimes(1);
    contentTo(740); // no longer fits: the window grows to it, as before
    expect(fill()).toBe('');
    jest.advanceTimersByTime(80);
    expect(api.fitWindow).toHaveBeenCalledTimes(2);
  });

  it('still fits a fitted window to its content', async () => {
    const { api } = makeFullApi();
    await bootFitted(api);
    contentTo(638); // a fitted window follows the content down, with no fill
    expect(fill()).toBe('');
    jest.advanceTimersByTime(80);
    expect(api.fitWindow).toHaveBeenCalledTimes(2);
  });
});

// The hashrate sparkline's vertical scale.
//
// It takes its range from the visible points alone, with no fixed baseline. That
// is fine while the window still holds the ramp from zero, but once a rig has
// been up a few minutes every point is steady-state and the only thing left to
// scale against is the wiggle — so a card holding a flat 226 TH/s was drawing a
// violent sawtooth from about 1% of variation. A floor on the span keeps normal
// jitter looking like jitter while leaving real drops legible.
describe('hashrate sparkline scale', () => {
  // Y coordinates out of an SVG path's "M x y L x y ..." command string.
  const ys = (d) => d.split(/[ML]\s*/).filter(Boolean).map((p) => Number(p.trim().split(/\s+/)[1]));
  const spread = (d) => { const v = ys(d); return Math.max(...v) - Math.min(...v); };
  const H = 56;

  it('renders steady-state jitter as small, not full height', async () => {
    const { api, cbs } = makeFullApi();
    await boot({ api });
    setInput($('addr-input'), ADDR);
    click($('btn-start'));

    // ~1.8% peak-to-peak around 226 — what a healthy 4090 actually produces.
    const jitter = [226.1, 224.3, 227.0, 225.2, 226.8, 224.9, 226.4, 225.6];
    cbs.stats({ total: '226.0', acceptedLabel: '749', uptime: '8h 28m', estDay: '$2.50', gpu: 'g', points: jitter });
    const quiet = spread($('mk-line').getAttribute('d'));

    // Without the floor this filled the chart; it should now use well under half.
    expect(quiet).toBeLessThan(H * 0.45);
    expect(quiet).toBeGreaterThan(0);
  });

  // The jitter is anti-correlated (a 0.5s window that grabs a 13th batch borrows
  // it from the next), so a short centred mean cancels most of it. Measured on the
  // live app: 7.2px of 56 raw, 2.2px through a five-point window.
  it('smooths the alternating quantisation, not just the zoom', async () => {
    const { api, cbs } = makeFullApi();
    await boot({ api });
    setInput($('addr-input'), ADDR);
    click($('btn-start'));

    // Perfectly alternating, which is the worst case and close to what the
    // real -0.345 lag-1 autocorrelation produces.
    const zig = Array.from({ length: 30 }, (_, i) => (i % 2 ? 224 : 228));
    cbs.stats({ total: '226.0', acceptedLabel: '9', uptime: '5m', estDay: '$2.50', gpu: 'g', points: zig });
    const smoothed = spread($('mk-line').getAttribute('d'));

    // A five-point centred mean of a pure alternation is nearly constant, so
    // this should collapse to almost nothing.
    expect(smoothed).toBeLessThan(H * 0.1);
  });
  it('still gives a real drop the full chart', async () => {
    const { api, cbs } = makeFullApi();
    await boot({ api });
    setInput($('addr-input'), ADDR);
    click($('btn-start'));

    // A card falling out mid-window — this must stay unmistakable.
    const drop = [226, 226, 225, 226, 120, 118, 119, 121];
    cbs.stats({ total: '119.0', acceptedLabel: '749', uptime: '8h 30m', estDay: '$1.30', gpu: 'g', points: drop });
    expect(spread($('mk-line').getAttribute('d'))).toBeGreaterThan(H * 0.6);
  });

  // The floor is a fraction of the mean, so it must not divide by a zero mean
  // or a single point and emit NaN into the path.
  it('survives an all-zero window and a single point', async () => {
    const { api, cbs } = makeFullApi();
    await boot({ api });
    setInput($('addr-input'), ADDR);
    click($('btn-start'));

    cbs.stats({ total: '0.0', acceptedLabel: '0', uptime: '0m 05s', estDay: '$0.00', gpu: 'g', points: [0, 0, 0] });
    expect($('mk-line').getAttribute('d')).not.toMatch(/NaN/);
    cbs.stats({ total: '226.0', acceptedLabel: '1', uptime: '0m 06s', estDay: '$2.50', gpu: 'g', points: [226] });
    expect($('mk-line').getAttribute('d')).not.toMatch(/NaN/);
  });
});

describe('Background settings: tray, start with the computer, idle-only', () => {
  function withPrefs(api, cbs, prefs) {
    api.getPrefs = jest.fn().mockResolvedValue(prefs);
    // Main answers with what now holds; here, whatever was asked.
    api.setPrefs = jest.fn((change) => Promise.resolve(Object.assign({}, prefs, change)));
    api.onIdle = jest.fn((cb) => { cbs.idle = cb; });
  }

  it('shows the saved switches and saves each change', async () => {
    const { api, cbs } = makeFullApi();
    withPrefs(api, cbs, { closeToTray: true, runAtStartup: false, mineWhenIdle: false });
    await boot({ api });
    expect($('pref-tray').checked).toBe(true);
    expect($('pref-startup').checked).toBe(false);
    expect($('pref-idle').checked).toBe(false);

    $('pref-tray').checked = false;
    $('pref-tray').dispatchEvent(new window.Event('change'));
    expect(api.setPrefs).toHaveBeenLastCalledWith({ closeToTray: false });
    $('pref-idle').checked = true;
    $('pref-idle').dispatchEvent(new window.Event('change'));
    expect(api.setPrefs).toHaveBeenLastCalledWith({ mineWhenIdle: true });
    await flush();
    expect($('pref-idle').checked).toBe(true);
  });

  // A dev run, or Linux outside an AppImage, cannot start with the computer.
  // Main says so, and the switch goes back off.
  it('shows what main says holds, not just what was clicked', async () => {
    const { api, cbs } = makeFullApi();
    withPrefs(api, cbs, { closeToTray: true, runAtStartup: false, mineWhenIdle: false });
    api.setPrefs = jest.fn().mockResolvedValue({ closeToTray: true, runAtStartup: false, mineWhenIdle: false });
    await boot({ api });
    $('pref-startup').checked = true;
    $('pref-startup').dispatchEvent(new window.Event('change'));
    expect(api.setPrefs).toHaveBeenCalledWith({ runAtStartup: true });
    await flush();
    expect($('pref-startup').checked).toBe(false);
  });

  it('keeps STOP while paused for idle, and says what it is waiting for', async () => {
    const { api, cbs } = makeFullApi();
    withPrefs(api, cbs, { closeToTray: true, runAtStartup: false, mineWhenIdle: true });
    await boot({ api });
    click($('btn-start'));
    cbs.idle({ paused: true, idleAfterSec: 600 });
    expect($('btn-stop').hidden).toBe(false);
    expect($('idle-status').hidden).toBe(false);
    expect($('idle-status').textContent)
      .toBe('Waiting for your computer to be idle. Mining starts after 10 minutes without keyboard or mouse use.');
    expect($('mine-dot').className).toBe('dot2');

    cbs.idle({ paused: false });
    expect($('idle-status').hidden).toBe(true);
    // Mining starts again, so Pearl is starting again until its hashrate.
    expect($('mine-dot').className).toBe('dot2 busy');
    expect($('mine-detail').textContent).toBe('Starting…');

    // Paused again, then STOP: nothing left to wait for.
    cbs.idle({ paused: true });
    click($('btn-stop'));
    expect($('idle-status').hidden).toBe(true);
    expect($('btn-start').hidden).toBe(false);

    // A stop from main clears the wait too.
    click($('btn-start'));
    cbs.idle({ paused: true });
    cbs.stopped();
    expect($('idle-status').hidden).toBe(true);

    // An empty event counts as running.
    click($('btn-start'));
    cbs.idle(undefined);
    expect($('idle-status').hidden).toBe(true);
  });

  // Region detection can take seconds on a real network. The switches must not
  // wait for it, or Settings shows them all off until it answers.
  it('shows the switches before the slow detection at startup has answered', async () => {
    const { api, cbs } = makeFullApi();
    withPrefs(api, cbs, { closeToTray: true, runAtStartup: false, mineWhenIdle: false });
    api.detectRegion = jest.fn(() => new Promise(() => {}));
    await boot({ api });
    expect($('pref-tray').checked).toBe(true);
  });

  it('works with a bridge that has none of this', async () => {
    const { api } = makeFullApi();
    await boot({ api });
    $('pref-tray').checked = false;
    expect(() => $('pref-tray').dispatchEvent(new window.Event('change'))).not.toThrow();
    // A bridge that answers with nothing leaves the switches as they are.
    api.getPrefs = jest.fn().mockResolvedValue(null);
    await boot({ api });
    expect($('pref-tray').checked).toBe(false);
  });
});

// ── Monero on the CPU ────────────────────────────────────────────────────────

describe('CPU mining', () => {
  const XMR_ADDR = '87wTMj88rEGV3BFiYXJc2UHeTGmHikMRWAvAskmPgaF3PZxuxonkKaJZsprNmuhM1Aca7P6UbyatGFHkQfUTYgoNN1JxND9';
  const CPU = { available: 8, auto: 7, reason: null, canMine: true };
  const change = (elm) => elm.dispatchEvent(new window.Event('change', { bubbles: true }));
  const options = () => Array.from($('set-cpu-threads').options).map((o) => o.textContent);
  // The note under the address shows only a problem.
  const noteHidden = () => $('cpu-note').hidden && $('cpu-note').textContent === '';

  // A bridge with CPU mining set up the way main answers.
  function cpuApi(settings, cpu) {
    const { api, cbs } = makeFullApi();
    api.getSettings.mockResolvedValue(Object.assign({ address: ADDR, worker: 'w1', region: 'us2' }, settings));
    api.getConfig.mockResolvedValue({ defaults: { region: 'us2' }, cpu: cpu === undefined ? CPU : cpu });
    api.checkXmrAddress = jest.fn((a) => Promise.resolve(a === XMR_ADDR
      ? { ok: true, kind: 'subaddress' } : { ok: false, error: 'the checksum does not match: check for a typo' }));
    api.getXmrBalance = jest.fn().mockResolvedValue({ earned: 0.0125, pending: 0.0125, paid: 0 });
    api.onIdle = jest.fn((cb) => { cbs.idle = cb; });
    return { api, cbs };
  }

  it('is off by default: a blank address, no CPU line, and the note says what blank means', async () => {
    const { api } = cpuApi({});
    await boot({ api });
    expect($('set-xmr').value).toBe('');
    expect(noteHidden()).toBe(true);
    expect($('cpu-row').hidden).toBe(true);
    // The activity card is the GPU's alone, as before CPU mining.
    expect($('cpu-shares').hidden).toBe(true);
    expect(options()).toEqual(['Auto (7 threads)', '1 thread', '2 threads', '3 threads', '4 threads', '5 threads', '6 threads', '7 threads']);
    expect(api.checkXmrAddress).not.toHaveBeenCalled();
    click($('btn-start'));
    expect(api.startMiner).toHaveBeenCalledWith(expect.objectContaining({ cpuMining: false, xmrAddress: '', cpuThreads: 0 }));
  });

  // Mining mode greyed START out without a Pearl address, though main runs the
  // CPU miner on its own.
  it('a Monero address alone can START, and resume, in Mining mode', async () => {
    let h = cpuApi({ address: '', mode: 'mining' });
    await boot({ api: h.api });
    expect($('btn-start').disabled).toBe(true);
    setInput($('set-xmr'), XMR_ADDR);
    // Not until the check says it is good. Until then the line says it is
    // checking, not that the address is wrong.
    expect($('btn-start').disabled).toBe(true);
    expect($('cpu-meta').textContent).toBe('checking address…');
    jest.advanceTimersByTime(400);
    await flush();
    expect($('btn-start').disabled).toBe(false);
    expect($('cpu-meta').textContent).toBe('ready to start');
    expect($('cpu-meta').title).toBe('ready to start');
    click($('btn-start'));
    expect(h.api.startMiner).toHaveBeenCalledWith(expect.objectContaining({ address: '', cpuMining: true, xmrAddress: XMR_ADDR }));
    // Only the CPU mines: the GPU's dot stays grey.
    expect($('mine-dot').className).toBe('dot2');
    click($('btn-stop'));
    setInput($('set-xmr'), XMR_ADDR + 'x');
    expect($('btn-start').disabled).toBe(true);

    h = cpuApi({ address: '', mode: 'mining', xmrAddress: XMR_ADDR, resumeMining: true });
    await boot({ api: h.api });
    expect(h.api.startMiner).toHaveBeenCalledTimes(1);
    h = cpuApi({ address: '', mode: 'mining', xmrAddress: XMR_ADDR + 'x', resumeMining: true });
    await boot({ api: h.api });
    expect(h.api.startMiner).not.toHaveBeenCalled();
  });

  // Main forgets why the last run's CPU miner did not start, so the stopped
  // line said START would start it.
  it('stopped, the CPU line says when START will not run it', async () => {
    const meta = async (cpu, settings) => {
      const h = cpuApi(Object.assign({ xmrAddress: XMR_ADDR }, settings), cpu);
      await boot({ api: h.api });
      return $('cpu-meta').textContent;
    };
    expect(await meta(Object.assign({}, CPU, { worker: false }))).toBe("no CPU miner here");
    expect(await meta({ available: 1, auto: 0, canMine: false, reason: 'x' })).toBe("can't run here");
    expect(await meta({ available: 4, auto: 0, canMine: true, reason: 'x' })).toBe("off: set CPU threads");
    expect(await meta({ available: 4, auto: 0, canMine: true, reason: 'x' }, { cpuThreads: 2 })).toBe('ready to start');
    expect(await meta(null)).toBe('ready to start');
    // Picking a count in Settings changes it at once.
    await meta({ available: 4, auto: 0, canMine: true, reason: 'x' });
    $('set-cpu-threads').value = '2';
    change($('set-cpu-threads'));
    expect($('cpu-meta').textContent).toBe('ready to start');
  });

  it('on with a good address: the balance, the CPU line, and the settings START sends', async () => {
    // A saved address is what turns it on, whatever cpuMining says.
    const { api, cbs } = cpuApi({ cpuMining: false, xmrAddress: XMR_ADDR, cpuThreads: 3 });
    await boot({ api });
    expect(api.checkXmrAddress).toHaveBeenCalledWith(XMR_ADDR);
    expect($('set-xmr').value).toBe(XMR_ADDR);
    expect($('set-cpu-threads').value).toBe('3');
    expect(noteHidden()).toBe(true);
    expect($('cpu-row').hidden).toBe(false);
    expect($('cpu-meta').textContent).toBe('ready to start');
    expect($('cpu-row').title).toContain('0.0125 XMR earned');
    // Monero joins the card: a reading of its own, and its shares beside
    // Pearl's under the chart.
    expect($('cpu-shares').hidden).toBe(false);
    expect($('accepted').parentElement.textContent).toBe('0 PRL · 0 XMR');
    // "ready to start" adds nothing to the grey dot, so it stays in the tooltip.
    expect($('cpu-meta').classList.contains('quiet')).toBe(true);
    expect($('cpu-row').title).toBe('ready to start · 0.0125 XMR earned');

    click($('btn-start'));
    expect(api.startMiner).toHaveBeenCalledWith(expect.objectContaining({ cpuMining: true, xmrAddress: XMR_ADDR, cpuThreads: 3 }));
    // Locked while mining: the settings ride on the START.
    expect($('set-xmr').disabled).toBe(true);
    expect($('set-cpu-threads').disabled).toBe(true);
    expect($('cpu-meta').textContent).toBe('Starting…');
    expect($('cpu-dot').className).toBe('dot2');

    // Its own channel: an LLM-only START sends no GPU ticks. Those leave the
    // CPU line alone.
    const tick = (cpu) => cbs.cpu(cpu);
    tick({ state: 'starting', hashrate: '0.00', accepted: 0, rejected: 0, threads: 3, error: null });
    cbs.stats({ total: '1.0', acceptedLabel: '0', uptime: '00m 01s', estDay: '$0.01', points: [1] });
    expect($('cpu-meta').textContent).toBe('Starting…');
    expect($('cpu-dot').className).toBe('dot2 busy');
    tick({ state: 'dataset', hashrate: '0.00', accepted: 0, rejected: 0, threads: 3, error: null });
    // Building the dataset reads as starting, too.
    expect($('cpu-meta').textContent).toBe('Starting…');
    expect($('cpu-meta').classList.contains('quiet')).toBe(false);
    tick({ state: 'mining', hashrate: '1.85', accepted: 4, rejected: 0, threads: 3, error: null });
    expect($('cpu-rate').textContent).toBe('1.85');
    expect($('cpu-meta').textContent).toBe('4 accepted · 3 threads');
    // The count moves to the stats; the line is off the card.
    expect($('cpu-accepted').textContent).toBe('4');
    expect($('accepted').parentElement.textContent).toBe('0 PRL · 4 XMR');
    expect($('cpu-meta').classList.contains('quiet')).toBe(true);
    expect($('cpu-dot').className).toBe('dot2 on');
    tick({ state: 'mining', hashrate: '1.85', accepted: 4, rejected: 1, threads: 3, error: null });
    expect($('cpu-meta').textContent).toBe('4 accepted · 1 rejected · 3 threads');
    tick({ state: 'odd', hashrate: '0.00', accepted: 0, rejected: 0, threads: 3, error: null });
    expect($('cpu-meta').textContent).toBe('odd');
    expect($('cpu-dot').className).toBe('dot2');
    // A pool it can't reach, while it runs.
    tick({ state: 'starting', hashrate: '0.00', accepted: 0, rejected: 0, threads: 3, error: null,
      pool: 'can\'t reach the Monero pool: getaddrinfo ENOTFOUND de.monero.herominers.com' });
    expect($('cpu-meta').textContent).toBe('can\'t reach the Monero pool: getaddrinfo ENOTFOUND de.monero.herominers.com');
    expect($('cpu-meta').classList.contains('err')).toBe(true);
    expect($('cpu-dot').className).toBe('dot2 err');
    tick({ state: 'stopped', hashrate: '0.00', accepted: 0, rejected: 0, threads: 0, error: 'the CPU miner is missing' });
    expect($('cpu-meta').textContent).toBe('stopped: the CPU miner is missing');
    expect($('cpu-meta').classList.contains('err')).toBe(true);
    expect($('cpu-meta').classList.contains('quiet')).toBe(false);
    expect($('cpu-dot').className).toBe('dot2 err');
    tick(undefined);
    expect($('cpu-meta').textContent).toBe('Starting…');

    // Idle-only pauses it with the GPU miner.
    cbs.idle({ paused: true, idleAfterSec: 300 });
    expect($('cpu-meta').textContent).toBe('paused while in use');
    cbs.idle({ paused: false });

    // The balance refreshes with the Pearl one.
    api.getXmrBalance.mockResolvedValue({ earned: 0.5 });
    jest.advanceTimersByTime(60000);
    await flush();
    expect($('cpu-row').title).toContain('0.5000 XMR earned');

    click($('btn-stop'));
    expect($('set-xmr').disabled).toBe(false);
    expect($('cpu-rate').textContent).toBe('0.00');
    expect($('cpu-accepted').textContent).toBe('0');
  });

  it('checks the address as it is typed, and says what is wrong', async () => {
    const { api } = cpuApi({});
    await boot({ api });
    expect($('cpu-row').hidden).toBe(true);
    setInput($('set-xmr'), XMR_ADDR + 'x');
    // Typing turns it on before the check answers.
    expect($('cpu-row').hidden).toBe(false);
    expect(noteHidden()).toBe(true);
    setInput($('set-xmr'), XMR_ADDR.slice(0, -1) + '8');
    jest.advanceTimersByTime(400);
    await flush();
    expect(api.checkXmrAddress).toHaveBeenCalledTimes(1);
    // The same line, in red, so Settings keeps its height.
    expect($('cpu-note').textContent).toBe('This address won\'t work: the checksum does not match: check for a typo.');
    expect($('cpu-note').classList.contains('err')).toBe(true);
    expect($('cpu-meta').textContent).toBe('check the address');
    expect($('cpu-row').title).not.toContain('XMR earned');

    setInput($('set-xmr'), XMR_ADDR);
    jest.advanceTimersByTime(400);
    await flush();
    expect($('cpu-note').classList.contains('err')).toBe(false);
    expect($('cpu-row').title).toContain('0.0125 XMR earned');
    click($('btn-start'));
    expect(api.startMiner).toHaveBeenCalledWith(expect.objectContaining({ cpuMining: true, xmrAddress: XMR_ADDR }));
    click($('btn-stop'));

    // Cleared: off at once, nothing to check, no balance.
    setInput($('set-xmr'), '  ');
    expect($('cpu-row').hidden).toBe(true);
    expect(noteHidden()).toBe(true);
    jest.advanceTimersByTime(400);
    await flush();
    expect($('cpu-row').title).not.toContain('XMR earned');
    click($('btn-start'));
    expect(api.startMiner).toHaveBeenLastCalledWith(expect.objectContaining({ cpuMining: false, xmrAddress: '' }));
  });

  it('a check or a balance that comes back for an address since changed is dropped', async () => {
    const { api } = cpuApi({});
    let release;
    api.checkXmrAddress.mockImplementationOnce(() => new Promise((r) => { release = r; }));
    await boot({ api });
    setInput($('set-xmr'), XMR_ADDR);
    jest.advanceTimersByTime(400);
    setInput($('set-xmr'), 'other');
    release({ ok: true, kind: 'subaddress' });
    await flush();
    expect($('cpu-note').classList.contains('err')).toBe(false);
    expect(api.getXmrBalance).not.toHaveBeenCalled();

    let pay;
    api.getXmrBalance.mockImplementationOnce(() => new Promise((r) => { pay = r; }));
    setInput($('set-xmr'), XMR_ADDR);
    jest.advanceTimersByTime(400);
    await flush();
    setInput($('set-xmr'), 'something else');
    pay({ earned: 9 });
    await flush();
    expect($('cpu-row').title).not.toContain('XMR earned');
    // A pool that answers with no balance leaves it blank.
    api.getXmrBalance.mockResolvedValueOnce(null);
    setInput($('set-xmr'), XMR_ADDR);
    jest.advanceTimersByTime(400);
    await flush();
    expect($('cpu-row').title).not.toContain('XMR earned');
  });

  // Settings shows the Monero balance above its address, as the Mine view shows
  // the Pearl balance above the payout address.
  it('shows the Monero balance above its address once the address checks out', async () => {
    const xmrMeta = () => [$('xmr-balance-meta').hidden, $('xmr-balance').textContent, $('xmr-balance-usd').textContent];
    const { api } = cpuApi({});
    let pay;
    api.getXmrBalance.mockImplementationOnce(() => new Promise((r) => { pay = r; }));
    await boot({ api });
    expect(xmrMeta()).toEqual([true, '0.0000', '≈ $0.00']); // no address: hidden
    setInput($('set-xmr'), XMR_ADDR);
    expect(xmrMeta()[0]).toBe(true); // not until the check says it is good
    jest.advanceTimersByTime(400);
    await flush();
    expect(xmrMeta()).toEqual([false, '0.0000', '≈ $0.00']); // the pool has not answered yet
    pay({ earned: 1.5, pending: 0.0098, paid: 1.4902, usd: 1234.5 });
    await flush();
    expect(xmrMeta()).toEqual([false, '1.5000', '≈ $1,234.50']);

    // Without a price from the pool it shows the coins alone.
    api.getXmrBalance.mockResolvedValueOnce({ earned: 0.0098, usd: null });
    setInput($('set-xmr'), XMR_ADDR + ' ');
    jest.advanceTimersByTime(400);
    await flush();
    expect(xmrMeta()).toEqual([false, '0.0098', '']);

    // A wrong address, or none, hides it again.
    setInput($('set-xmr'), 'nope');
    jest.advanceTimersByTime(400);
    await flush();
    expect(xmrMeta()[0]).toBe(true);
    setInput($('set-xmr'), '');
    expect(xmrMeta()[0]).toBe(true);
  });

  it('typing an address and the thread count update the section', async () => {
    const { api } = cpuApi({});
    await boot({ api });
    setInput($('set-xmr'), XMR_ADDR);
    jest.advanceTimersByTime(400);
    await flush();
    expect($('cpu-row').hidden).toBe(false);
    expect(api.getXmrBalance).toHaveBeenCalledWith(XMR_ADDR, 'herominers');
    $('set-cpu-threads').value = '5';
    change($('set-cpu-threads'));
    expect(noteHidden()).toBe(true);
    click($('btn-start'));
    expect(api.startMiner).toHaveBeenCalledWith(expect.objectContaining({ cpuMining: true, cpuThreads: 5 }));
  });

  // The Monero balance is the pool's too, and follows a change of pool at
  // once; an answer for the pool just left is dropped.
  it('reads the Monero balance from the pool picked', async () => {
    const { api } = cpuApi({ xmrAddress: XMR_ADDR, pool: 'kryptex', region: 'eu' });
    api.getConfig.mockResolvedValue({
      defaults: { region: 'us2' }, cpu: CPU,
      pools: {
        herominers: { name: 'HeroMiners', prlFeePct: 0, xmrFeePct: 0.9, regions: { us2: { flag: 'US', name: 'Dallas' } } },
        kryptex: { name: 'Kryptex', prlFeePct: 3, xmrFeePct: 1, regions: { eu: { flag: 'EU', name: 'Europe' } } },
      },
    });
    await boot({ api });
    expect($('set-pool').value).toBe('kryptex:eu');
    expect(api.getXmrBalance).toHaveBeenCalledWith(XMR_ADDR, 'kryptex');
    expect($('xmr-balance').textContent).toBe('0.0125');
    let pay;
    api.getXmrBalance.mockImplementationOnce(() => new Promise((r) => { pay = r; }));
    $('set-pool').value = 'herominers:us2';
    change($('set-pool'));
    expect(api.getXmrBalance).toHaveBeenLastCalledWith(XMR_ADDR, 'herominers');
    expect($('xmr-balance').textContent).toBe('0.0000');
    $('set-pool').value = 'kryptex:eu';
    change($('set-pool'));
    pay({ earned: 7 });
    await flush();
    expect($('xmr-balance').textContent).toBe('0.0125');
    click($('btn-start'));
    expect(api.startMiner).toHaveBeenCalledWith(expect.objectContaining({ pool: 'kryptex', region: 'eu' }));
  });

  it('a build without the CPU miner says so, and a saved address can only be cleared', async () => {
    const none = Object.assign({}, CPU, { worker: false });
    let h = cpuApi({}, none);
    await boot({ api: h.api });
    expect($('cpu-note').textContent).toBe('This build has no CPU miner (llmjob-xmr-worker is not beside the app).');
    expect($('set-xmr').disabled).toBe(true);

    h = cpuApi({ xmrAddress: XMR_ADDR }, none);
    await boot({ api: h.api });
    expect($('set-xmr').disabled).toBe(false);
    setInput($('set-xmr'), '');
    expect($('cpu-row').hidden).toBe(true);
    expect($('set-xmr').disabled).toBe(true);
  });

  it('a default capped by L3 cache shows in the Auto count, with no note', async () => {
    const l3 = { available: 12, auto: 6, canMine: true,
      reason: 'one thread per 2 MB of L3 cache, and this CPU has 12 MB; more threads add power, not hashrate' };
    const h = cpuApi({ xmrAddress: XMR_ADDR }, l3);
    await boot({ api: h.api });
    expect(noteHidden()).toBe(true);
    expect(options()[0]).toBe('Auto (6 threads)');
    $('set-cpu-threads').value = '8';
    change($('set-cpu-threads'));
    expect(noteHidden()).toBe(true);
  });

  it('notes for a computer where it is off by default, or cannot run, or main did not say', async () => {
    const off = { available: 4, auto: 0, canMine: true, reason: 'off by default with 4 CPUs (it turns on by itself above 4 CPUs and 8 GB); set a thread count to mine anyway' };
    let h = cpuApi({ xmrAddress: XMR_ADDR }, off);
    await boot({ api: h.api });
    expect($('cpu-note').textContent).toBe('Auto: ' + off.reason + '.');
    expect(options()).toEqual(['Auto (off)', '1 thread', '2 threads', '3 threads']);
    $('set-cpu-threads').value = '3';
    change($('set-cpu-threads'));
    expect(noteHidden()).toBe(true);

    // A saved count above what this computer allows shows the most it allows.
    h = cpuApi({ cpuThreads: 12 }, off);
    await boot({ api: h.api });
    expect($('set-cpu-threads').value).toBe('3');

    h = cpuApi({ xmrAddress: XMR_ADDR }, { available: 1, auto: 0, canMine: false, reason: 'this app may use only 1 CPU here, and one always stays free for the GPU miner' });
    await boot({ api: h.api });
    expect($('cpu-note').textContent).toBe('Can\'t run here: this app may use only 1 CPU here, and one always stays free for the GPU miner.');
    expect(options()).toEqual(['Auto (off)']);

    h = cpuApi({ xmrAddress: XMR_ADDR, cpuThreads: 'x' }, null);
    await boot({ api: h.api });
    expect(noteHidden()).toBe(true);
    expect(options()).toEqual(['Auto (off)']);
    $('set-cpu-threads').value = '0';
    change($('set-cpu-threads'));
  });

  it('without the bridge\'s Monero calls, nothing is checked and no balance shows', async () => {
    const { api } = cpuApi({ xmrAddress: XMR_ADDR });
    delete api.checkXmrAddress;
    delete api.getXmrBalance;
    await boot({ api });
    expect($('cpu-meta').textContent).toBe('check the address');
    expect($('cpu-row').title).not.toContain('XMR earned');
  });
});

// Settings → GPU Coin: what the GPUs mine. Pearl unless Quantus is picked; the
// Mine tab's address box, reading and unit follow the pick.
describe('GPU coin: Pearl or Quantus', () => {
  const Q_ADDR = 'qzTestQuantusAddress' + 'x'.repeat(29);
  const Q_URL = 'https://docs.quantus.com/reference/tools-and-community/';
  const coinBtn = (c) => document.querySelector('[data-coin="' + c + '"]');
  const modeBtn = (m) => document.querySelector('[data-mode="' + m + '"]');

  // main's check: Q_ADDR is good, anything else has a bad checksum.
  function quantusApi(settings) {
    const { api, cbs } = makeFullApi();
    api.getSettings.mockResolvedValue(Object.assign({ address: ADDR, worker: 'w1', region: 'us2', regionSaved: true }, settings));
    api.checkQuantusAddress = jest.fn((a) => Promise.resolve(a === Q_ADDR ? { ok: true } : { ok: false, error: 'bad checksum (a typo?)' }));
    return { api, cbs };
  }

  // v0.7.8 stopped paying Kryptex accounts. One saved before then used to leave
  // START greyed in Mining mode with no reason, and Auto reading 0.0 TH/s as
  // if the card mined slowly.
  it('a saved Kryptex account: the Mine tab says why Pearl can\'t mine, and Auto doesn\'t look like mining', async () => {
    const KRYPTEX = 'Kryptex accounts can\'t be paid any more. Enter your own Pearl address (prl1p…).';
    const { api } = quantusApi({ address: 'miner@example.com' });
    await boot({ api });
    expect($('addr-error').hidden).toBe(false);
    expect($('addr-error').textContent).toBe(KRYPTEX);
    expect($('addr-error').title).toBe(KRYPTEX);
    expect($('addr-error').classList.contains('wrap')).toBe(true);
    expect($('get-wallet').hidden).toBe(true);
    expect($('balance-meta').hidden).toBe(true);
    click(modeBtn('mining'));
    expect($('btn-start').disabled).toBe(true);
    click(modeBtn('auto'));
    click($('btn-start'));
    expect(api.startMiner).toHaveBeenCalledWith(expect.objectContaining({ address: 'miner@example.com', mode: 'auto' }));
    expect($('mine-dot').className).toBe('dot2 err');
    expect($('mine-detail').textContent).toBe('Not mining: enter your prl1p… address');
    expect($('mine-detail').classList.contains('quiet')).toBe(false);
    expect($('addr-error').hidden).toBe(false);
    click($('btn-stop'));
    expect($('mine-dot').className).toBe('dot2');
    // Quantus has its own address: the Kryptex note is Pearl's alone.
    click(coinBtn('quantus'));
    expect($('addr-error').textContent).not.toBe(KRYPTEX);
    expect($('addr-error').classList.contains('wrap')).toBe(false);
    click(coinBtn('pearl'));
    setInput($('addr-input'), ADDR);
    expect($('addr-error').hidden).toBe(true);
    expect($('btn-start').disabled).toBe(false);
  });

  it('Pearl is the default, and the Mine tab reads as it always has', async () => {
    const { api } = quantusApi({});
    await boot({ api });
    expect(coinBtn('pearl').classList.contains('active')).toBe(true);
    expect(coinBtn('quantus').classList.contains('active')).toBe(false);
    expect($('mine-label').textContent).toBe('Pearl · GPU');
    expect($('hashrate-unit').textContent).toBe('TH/s');
    expect($('gpu-coin-tag').textContent).toBe(' PRL');
    expect($('addr-input').value).toBe(ADDR);
    expect($('addr-input').placeholder).toBe('Paste your prl1p… address');
    expect($('get-wallet').getAttribute('data-ext')).toBe('https://github.com/pearl-research-labs/pearl/releases');
    expect($('addr-error').hidden).toBe(true);
    expect($('balance-meta').hidden).toBe(false);
    expect($('estday').textContent).toBe('$0.00');
    expect($('mode-hint').textContent).toBe('Balances mining and the local LLM from free VRAM.');
    expect(api.checkQuantusAddress).not.toHaveBeenCalled();
  });

  it('a saved Quantus pick: its address, reading and unit, and a START that mines it', async () => {
    const { api, cbs } = quantusApi({ coin: 'quantus', quantusAddress: Q_ADDR });
    await boot({ api });
    expect(api.checkQuantusAddress).toHaveBeenCalledWith(Q_ADDR);
    expect(coinBtn('quantus').classList.contains('active')).toBe(true);
    expect($('addr-input').value).toBe(Q_ADDR);
    expect($('addr-input').placeholder).toBe('Paste your qz… Quantus address');
    expect($('mine-label').textContent).toBe('Quantus · GPU');
    expect($('hashrate-unit').textContent).toBe('MH/s');
    expect($('gpu-coin-tag').textContent).toBe(' QTC');
    expect($('estday').textContent).toBe('—');
    // No Quantus balance yet, and a good address needs no wallet link.
    expect($('balance-meta').hidden).toBe(true);
    expect($('get-wallet').hidden).toBe(true);
    expect($('get-wallet').getAttribute('data-ext')).toBe(Q_URL);
    // The hint says what each mode does with Quantus.
    expect($('mode-hint').textContent).toBe('Quantus mining only. The local LLM runs in LLM mode.');
    click(modeBtn('mining'));
    expect($('mode-hint').textContent).toBe('Quantus mining only — the local LLM stays off.');
    click(modeBtn('llm'));
    expect($('mode-hint').textContent).toBe('Local model only — no mining, no payout address needed.');
    click(modeBtn('auto'));
    click($('btn-start'));
    expect(api.startMiner).toHaveBeenCalledWith(expect.objectContaining({
      address: ADDR, mode: 'auto', coin: 'quantus', quantusAddress: Q_ADDR,
    }));
    expect($('addr-static').textContent).toBe(Q_ADDR);
    // The coin takes the next START.
    expect(coinBtn('pearl').disabled).toBe(true);
    expect(coinBtn('quantus').disabled).toBe(true);
    expect($('mine-dot').className).toBe('dot2 busy');
    cbs.stats({ total: '991.7', acceptedLabel: '3', uptime: '1m', estDay: '—', points: [9.9e8] });
    expect($('hashrate').textContent).toBe('991.7');
    expect($('estday').textContent).toBe('—');
    expect($('mine-dot').className).toBe('dot2 on');
    click($('btn-stop'));
    expect($('estday').textContent).toBe('—');
    expect(coinBtn('pearl').disabled).toBe(false);
  });

  it('a saved Quantus pick resumes once main has checked its address', async () => {
    const { api } = quantusApi({ coin: 'quantus', quantusAddress: Q_ADDR, mode: 'mining', resumeMining: true });
    await boot({ api });
    expect(api.startMiner).toHaveBeenCalledTimes(1);
    expect(api.startMiner).toHaveBeenCalledWith(expect.objectContaining({ coin: 'quantus', quantusAddress: Q_ADDR, mode: 'mining' }));
  });

  it('switching coins while stopped: each keeps its own address, and a Quantus one is checked in main', async () => {
    const { api } = quantusApi({ mode: 'mining' });
    await boot({ api });
    click(coinBtn('quantus'));
    expect($('addr-input').value).toBe('');
    expect($('get-wallet').hidden).toBe(false);
    expect($('get-wallet').getAttribute('data-ext')).toBe(Q_URL);
    expect($('balance-meta').hidden).toBe(true);
    expect($('estday').textContent).toBe('—');
    expect($('mode-hint').textContent).toBe('Quantus mining only — the local LLM stays off.');
    // Mining mode and no Quantus address: nothing to START.
    expect($('btn-start').disabled).toBe(true);
    setInput($('addr-input'), 'qzTypo');
    expect($('btn-start').disabled).toBe(true);
    // Typed again before the check: one check, of the last.
    setInput($('addr-input'), 'qzTypo2');
    jest.advanceTimersByTime(400);
    await flush();
    expect(api.checkQuantusAddress).toHaveBeenCalledTimes(1);
    expect(api.checkQuantusAddress).toHaveBeenCalledWith('qzTypo2');
    expect($('addr-error').hidden).toBe(false);
    expect($('addr-error').textContent).toBe('Not a Quantus address: bad checksum (a typo?)');
    expect($('addr-error').title).toBe('Not a Quantus address: bad checksum (a typo?)');
    expect($('get-wallet').hidden).toBe(true);
    setInput($('addr-input'), ' ' + Q_ADDR + ' ');
    // The old problem goes at once; START waits for the check.
    expect($('addr-error').hidden).toBe(true);
    expect($('btn-start').disabled).toBe(true);
    jest.advanceTimersByTime(400);
    await flush();
    expect($('btn-start').disabled).toBe(false);
    expect($('get-wallet').hidden).toBe(true);
    // Back to Pearl: its address, balance and unit, and Pearl's hint.
    click(coinBtn('pearl'));
    expect($('addr-input').value).toBe(ADDR);
    expect($('balance-meta').hidden).toBe(false);
    expect($('hashrate-unit').textContent).toBe('TH/s');
    expect($('mine-label').textContent).toBe('Pearl · GPU');
    expect($('estday').textContent).toBe('$0.00');
    expect($('mode-hint').textContent).toBe('Pearl mining only — the local LLM stays off.');
    setInput($('addr-input'), ADDR2);
    click(coinBtn('quantus'));
    expect($('addr-input').value).toBe(' ' + Q_ADDR + ' ');
    click($('btn-start'));
    expect(api.startMiner).toHaveBeenCalledWith(expect.objectContaining({ address: ADDR2, coin: 'quantus', quantusAddress: Q_ADDR }));
  });

  it('Auto with Quantus runs no LLM, so START needs the address; LLM mode starts without one', async () => {
    const { api } = quantusApi({ coin: 'quantus', mode: 'auto' });
    await boot({ api });
    expect($('btn-start').disabled).toBe(true);
    click(modeBtn('llm'));
    expect($('btn-start').disabled).toBe(false);
  });

  it('START LLM with Quantus picked switches to LLM mode, the one that runs the model', async () => {
    const { api } = quantusApi({ coin: 'quantus', quantusAddress: Q_ADDR, mode: 'auto' });
    await boot({ api });
    click(document.querySelector('[data-start-llm]'));
    expect(api.startMiner).toHaveBeenCalledWith(expect.objectContaining({ mode: 'llm', coin: 'quantus' }));
    expect(modeBtn('llm').classList.contains('active')).toBe(true);
  });

  it('a check that answers late or with nothing, and a bridge without the check', async () => {
    let release;
    const h = quantusApi({ coin: 'quantus' });
    await boot({ api: h.api });
    h.api.checkQuantusAddress.mockImplementationOnce(() => new Promise((r) => { release = r; }));
    setInput($('addr-input'), 'qzOld');
    jest.advanceTimersByTime(400);
    setInput($('addr-input'), Q_ADDR);
    release({ ok: false, error: 'stale' });
    await flush();
    // The answer for the old address is dropped.
    expect($('addr-error').hidden).toBe(true);
    jest.advanceTimersByTime(400);
    await flush();
    expect($('btn-start').disabled).toBe(false);
    // An empty box is not good, and is not sent to main.
    setInput($('addr-input'), '');
    jest.advanceTimersByTime(400);
    await flush();
    expect(h.api.checkQuantusAddress).toHaveBeenCalledTimes(2);
    expect($('btn-start').disabled).toBe(true);
    // No answer reads as not good, with no reason to show.
    h.api.checkQuantusAddress.mockResolvedValueOnce(null);
    setInput($('addr-input'), 'qzSomething');
    jest.advanceTimersByTime(400);
    await flush();
    expect($('addr-error').hidden).toBe(true);
    expect($('btn-start').disabled).toBe(true);
    // Nor does a check that fails in main (Electron's crypto once had no
    // BLAKE2b, and every check threw).
    h.api.checkQuantusAddress.mockRejectedValueOnce(new Error('Digest method not supported'));
    setInput($('addr-input'), Q_ADDR);
    jest.advanceTimersByTime(400);
    await flush();
    expect($('addr-error').hidden).toBe(true);
    expect($('btn-start').disabled).toBe(true);

    // Without the bridge's check a saved address never counts as good.
    const p = makePartialApi();
    p.api.getSettings.mockResolvedValue({ coin: 'quantus', quantusAddress: Q_ADDR });
    await boot({ api: p.api });
    expect($('mine-label').textContent).toBe('Quantus · GPU');
    expect($('addr-input').value).toBe(Q_ADDR);
    expect($('get-wallet').hidden).toBe(false);
  });
});

// Settings, under GPU Coin: a coin for each card on a rig with two or more,
// and the notice for a card Pearl's FP8 upgrade will stop (shared/forkPlan).
describe('a coin per card, and the FP8 notice', () => {
  const Q_ADDR = 'qzTestQuantusAddress' + 'x'.repeat(29);
  const NOTICE = 'Pearl\'s planned FP8 upgrade drops support for this card; it can mine Quantus instead.';
  const ADD = ' Add a Quantus address and it switches by itself.';
  const RTX50 = { index: 0, name: 'NVIDIA GeForce RTX 5080', drops: false };
  const RTX30 = { index: 1, name: 'NVIDIA GeForce RTX 3080', drops: true };
  const coinBtn = (c) => document.querySelector('[data-coin="' + c + '"]');
  const modeBtn = (m) => document.querySelector('[data-mode="' + m + '"]');
  const cardBtn = (i, c) => document.querySelector('[data-card="' + i + '"][data-card-coin="' + c + '"]');
  const picked = (i) => ['pearl', 'quantus'].filter((c) => cardBtn(i, c).classList.contains('active'));
  const sentCoins = (api) => api.startMiner.mock.calls[api.startMiner.mock.calls.length - 1][0].cardCoins;

  function cardsApi(cards, settings) {
    const { api, cbs } = makeFullApi();
    api.getSettings.mockResolvedValue(Object.assign({ address: ADDR, worker: 'w1', region: 'us2', regionSaved: true }, settings));
    api.checkQuantusAddress = jest.fn((a) => Promise.resolve(a === Q_ADDR ? { ok: true } : { ok: false, error: 'bad checksum (a typo?)' }));
    api.listCards = jest.fn(() => (cards ? Promise.resolve(cards) : Promise.reject(new Error('no probe'))));
    return { api, cbs };
  }

  it('one card the upgrade keeps: nothing new in Settings, and an old pick is not sent', async () => {
    const { api } = cardsApi([RTX50], { cardCoins: { 0: 'quantus' } });
    await boot({ api });
    expect($('card-coins').hidden).toBe(true);
    expect($('mine-label').textContent).toBe('Pearl · GPU');
    click($('btn-start'));
    expect(sentCoins(api)).toEqual({});
  });

  it('cards that are not known: no list, and the saved picks are kept', async () => {
    let made = cardsApi(null, { cardCoins: { 1: 'quantus' } });
    await boot({ api: made.api });
    expect($('card-coins').hidden).toBe(true);
    click($('btn-start'));
    expect(sentCoins(made.api)).toEqual({ 1: 'quantus' });
    // Main answering with nothing, and a saved value that is no list of picks.
    made = cardsApi([], { cardCoins: 'pearl' });
    made.api.listCards = jest.fn().mockResolvedValue(null);
    await boot({ api: made.api });
    expect($('card-coins').hidden).toBe(true);
    click($('btn-start'));
    expect(sentCoins(made.api)).toEqual({});
  });

  it('one card the upgrade stops: the notice, and a box for the Quantus address', async () => {
    const { api } = cardsApi([{ index: 0, name: 'NVIDIA GeForce RTX 3080', drops: true }], { mode: 'mining' });
    await boot({ api });
    expect($('card-coins').hidden).toBe(false);
    expect($('card-coins-title').textContent).toBe('Pearl FP8 upgrade');
    expect($('card-list').hidden).toBe(true);
    expect($('fork-notice').hidden).toBe(false);
    expect($('fork-notice').textContent).toBe(NOTICE + ADD);
    expect($('set-other-addr').placeholder).toBe('Quantus address (qz…) for the cards that mine it');
    expect($('other-addr-error').hidden).toBe(true);
    // A typo says so; typed again before the check, one check of the last.
    setInput($('set-other-addr'), 'qzTypo');
    setInput($('set-other-addr'), 'qzTypo2');
    jest.advanceTimersByTime(400);
    await flush();
    expect(api.checkQuantusAddress).toHaveBeenCalledTimes(1);
    expect($('other-addr-error').hidden).toBe(false);
    expect($('other-addr-error').textContent).toBe('Not a Quantus address: bad checksum (a typo?)');
    expect($('fork-notice').textContent).toBe(NOTICE + ADD);
    // A good one: the card will switch by itself, so the notice stops asking.
    setInput($('set-other-addr'), Q_ADDR);
    jest.advanceTimersByTime(400);
    await flush();
    expect($('other-addr-error').hidden).toBe(true);
    expect($('fork-notice').textContent).toBe(NOTICE);
    expect($('set-other-addr').value).toBe(Q_ADDR);
    click($('btn-start'));
    expect(api.startMiner).toHaveBeenCalledWith(expect.objectContaining({ coin: 'pearl', quantusAddress: Q_ADDR, cardCoins: {} }));
    expect($('set-other-addr').disabled).toBe(true);
    // With Quantus picked for the rig the card is not on Pearl: no notice, no section.
    click($('btn-stop'));
    click(coinBtn('quantus'));
    expect($('card-coins').hidden).toBe(true);
  });

  it('two cards: a coin each, the notice for the ones on Pearl that it stops, and a START that sends the picks', async () => {
    const { api, cbs } = cardsApi([RTX50, RTX30, { index: 2, name: null, drops: true }], { mode: 'mining', quantusAddress: Q_ADDR });
    await boot({ api });
    expect($('card-coins').hidden).toBe(false);
    expect($('card-coins-title').textContent).toBe('Coin per card');
    expect($('card-list').hidden).toBe(false);
    expect(Array.from(document.querySelectorAll('.card-name')).map((n) => n.textContent))
      .toEqual(['GPU 0 · NVIDIA GeForce RTX 5080', 'GPU 1 · NVIDIA GeForce RTX 3080', 'GPU 2']);
    expect([picked(0), picked(1), picked(2)]).toEqual([['pearl'], ['pearl'], ['pearl']]);
    expect($('fork-notice').textContent).toBe('GPU 1, 2: ' + NOTICE);
    // A card moved to Quantus now is no longer told.
    click(cardBtn(1, 'quantus'));
    expect(picked(1)).toEqual(['quantus']);
    expect($('fork-notice').textContent).toBe('GPU 2: ' + NOTICE);
    click(cardBtn(2, 'quantus'));
    expect($('fork-notice').hidden).toBe(true);
    // Back on the rig's coin, the pick is dropped.
    click(cardBtn(2, 'pearl'));
    expect(picked(2)).toEqual(['pearl']);
    click($('btn-start'));
    expect(sentCoins(api)).toEqual({ 1: 'quantus' });
    // Locked while mining, as GPU Coin is.
    expect(cardBtn(0, 'quantus').disabled).toBe(true);
    // The rig mines both: Pearl's reading, with the Quantus cards' rate beside it.
    cbs.stats({ total: '230.0', quantusTotal: '991.7', coin: 'both', acceptedLabel: '5', uptime: '1m', estDay: '$1.00', points: [230] });
    expect($('mine-label').textContent).toBe('Pearl · GPU');
    expect($('hashrate-unit').textContent).toBe('TH/s');
    expect($('mine-detail').textContent).toBe('+ Quantus 991.7 MH/s');
    expect($('mine-detail').classList.contains('quiet')).toBe(false);
    expect($('mine-dot').className).toBe('dot2 on');
    click($('btn-stop'));
    expect($('mine-detail').textContent).toBe('');
    expect(cardBtn(0, 'quantus').disabled).toBe(false);
  });

  it('the cards the upgrade moved: the reading turns to Quantus until STOP', async () => {
    const { api, cbs } = cardsApi([RTX50, RTX30], { mode: 'mining', quantusAddress: Q_ADDR });
    await boot({ api });
    click($('btn-start'));
    cbs.stats({ total: '230.0', acceptedLabel: '1', uptime: '1m', estDay: '$1.00', points: [230] });
    expect($('mine-label').textContent).toBe('Pearl · GPU');
    cbs.stats({ total: '991.7', coin: 'quantus', acceptedLabel: '2', uptime: '2m', estDay: '—', points: [9.9e8] });
    expect($('mine-label').textContent).toBe('Quantus · GPU');
    expect($('hashrate-unit').textContent).toBe('MH/s');
    expect($('gpu-coin-tag').textContent).toBe(' QTC');
    expect($('mine-detail').textContent).toBe('');
    click($('btn-stop'));
    expect($('mine-label').textContent).toBe('Pearl · GPU');
    expect($('hashrate-unit').textContent).toBe('TH/s');
  });

  it('a Quantus rig with a card kept on Pearl: the box holds the Pearl address, and either coin can START', async () => {
    const { api } = cardsApi([RTX50, RTX30], { address: '', mode: 'mining', coin: 'quantus', cardCoins: { 0: 'pearl' } });
    await boot({ api });
    expect([picked(0), picked(1)]).toEqual([['pearl'], ['quantus']]);
    expect($('set-other-addr').placeholder).toBe('Pearl address (prl1p…) for the cards that mine it');
    expect($('other-addr-error').hidden).toBe(true);
    // The Pearl card is an RTX 50, which the upgrade keeps.
    expect($('fork-notice').hidden).toBe(true);
    // No address for either coin: nothing to START.
    expect($('btn-start').disabled).toBe(true);
    setInput($('set-other-addr'), ADDR);
    expect($('btn-start').disabled).toBe(false);
    click($('btn-start'));
    expect(api.startMiner).toHaveBeenCalledWith(expect.objectContaining({
      address: ADDR, coin: 'quantus', quantusAddress: '', cardCoins: { 0: 'pearl' },
    }));
    expect($('mine-dot').className).toBe('dot2 busy');
    click($('btn-stop'));
    // Every card back on the rig's coin, which has no address.
    click(cardBtn(0, 'quantus'));
    expect($('btn-start').disabled).toBe(true);
    expect($('card-coins').hidden).toBe(false);
    click(modeBtn('llm'));
    expect($('btn-start').disabled).toBe(false);
  });

  it('a computer with no miner shows none of it', async () => {
    const { api } = cardsApi([RTX50, RTX30], {});
    api.getConfig.mockResolvedValue({ platform: { minerSupported: false } });
    await boot({ api });
    expect($('card-coins').hidden).toBe(true);
  });
});
