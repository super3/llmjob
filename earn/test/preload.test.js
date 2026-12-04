'use strict';

jest.mock('electron', () => ({
  contextBridge: { exposeInMainWorld: jest.fn() },
  ipcRenderer: { invoke: jest.fn(), send: jest.fn(), on: jest.fn() },
}));

const { contextBridge, ipcRenderer } = require('electron');
require('../src/main/preload');

// The API object preload exposed on the context bridge.
const [bridgeName, api] = contextBridge.exposeInMainWorld.mock.calls[0];

beforeEach(() => {
  ipcRenderer.invoke.mockClear();
  ipcRenderer.send.mockClear();
  ipcRenderer.on.mockClear();
});

it('exposes the llmjob API on the context bridge', () => {
  expect(bridgeName).toBe('llmjob');
  expect(typeof api).toBe('object');
});

describe('invoke-based methods', () => {
  // [apiMethod, channel, arg]
  const cases = [
    ['getSettings', 'settings:get'],
    ['getConfig', 'config:get'],
    ['detectGpu', 'gpu:detect'],
    ['listCards', 'gpu:cards'],
    ['detectRegion', 'region:detect'],
    ['checkXmrAddress', 'xmr:check', '87wTMj'],
    ['checkQuantusAddress', 'quantus:check', 'qzk7L3'],
    ['getLlmRewards', 'llm:rewards', 'prl1abc'],
    ['getLlmStatus', 'llm:status'],
    ['getNodeStatus', 'node:status'],
    ['connectNode', 'node:connect', { token: 't' }],
    ['disconnectNode', 'node:disconnect'],
    ['getVersion', 'app:version'],
    ['getPrefs', 'prefs:get'],
    ['setPrefs', 'prefs:set', { closeToTray: false }],
  ];

  cases.forEach(([method, channel, arg]) => {
    it(`${method} → ipcRenderer.invoke(${channel})`, () => {
      api[method](arg);
      if (arg === undefined) expect(ipcRenderer.invoke).toHaveBeenCalledWith(channel);
      else expect(ipcRenderer.invoke).toHaveBeenCalledWith(channel, arg);
    });
  });
});

describe('balances name their pool', () => {
  it.each([
    ['getBalance', 'balance:get', 'prl1abc'],
    ['getXmrBalance', 'xmr:balance', '87wTMj'],
  ])('%s passes the pool on to %s', (method, channel, address) => {
    api[method](address, 'kryptex');
    expect(ipcRenderer.invoke).toHaveBeenCalledWith(channel, address, 'kryptex');
  });
});

describe('send-based methods', () => {
  const cases = [
    ['sendChat', 'llm:chat', [{ role: 'user', content: 'hi' }]],
    ['setShareLlm', 'llm:share', true],
    ['retryLlm', 'llm:retry'],
    ['openNodeDashboard', 'node:dashboard'],
    ['startMiner', 'miner:start', { address: 'prl1abc' }],
    ['stopMiner', 'miner:stop'],
    ['openExternal', 'open-external', 'https://llmjob.com'],
    ['copyText', 'clipboard:write', 'text'],
    ['fitWindow', 'app:fit'],
    ['checkForUpdate', 'app:update:check'],
    ['installUpdate', 'app:update:install'],
  ];

  cases.forEach(([method, channel, arg]) => {
    it(`${method} → ipcRenderer.send(${channel})`, () => {
      api[method](arg);
      if (arg === undefined) expect(ipcRenderer.send).toHaveBeenCalledWith(channel);
      else expect(ipcRenderer.send).toHaveBeenCalledWith(channel, arg);
    });
  });
});

// Main holds log lines back until the window listens: subscribing says so.
describe('onLog', () => {
  it('tells main the window is listening once it has subscribed', () => {
    ipcRenderer.on.mockClear();
    ipcRenderer.send.mockClear();
    api.onLog(jest.fn());
    expect(ipcRenderer.on).toHaveBeenCalledWith('miner:log', expect.any(Function));
    expect(ipcRenderer.send).toHaveBeenCalledWith('log:ready');
    expect(ipcRenderer.on.mock.invocationCallOrder[0]).toBeLessThan(ipcRenderer.send.mock.invocationCallOrder[0]);
  });
});

describe('event subscriptions', () => {
  // [apiMethod, channel, forwardsPayload]
  const cases = [
    ['onLlm', 'llm:status', true],
    ['onChatDelta', 'llm:chat:delta', true],
    ['onChatDone', 'llm:chat:done', false],
    ['onChatError', 'llm:chat:error', true],
    ['onNodeStatus', 'node:status', true],
    ['onStats', 'miner:stats', true],
    ['onCpuStats', 'cpu:stats', true],
    ['onLog', 'miner:log', true],
    ['onEngine', 'miner:engine', true],
    ['onStopped', 'miner:stopped', false],
    ['onUpdate', 'app:update', true],
    ['onIdle', 'miner:idle', true],
  ];

  cases.forEach(([method, channel, forwardsPayload]) => {
    it(`${method} registers ${channel} and forwards to the callback`, () => {
      const cb = jest.fn();
      api[method](cb);

      expect(ipcRenderer.on).toHaveBeenCalledWith(channel, expect.any(Function));
      const handler = ipcRenderer.on.mock.calls.find((c) => c[0] === channel)[1];

      handler({ sender: 'evt' }, { some: 'data' });
      if (forwardsPayload) expect(cb).toHaveBeenCalledWith({ some: 'data' });
      else expect(cb).toHaveBeenCalledWith();
    });
  });
});
