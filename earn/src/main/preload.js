'use strict';

// Exposes a minimal, safe API to the renderer over the context bridge.
const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('llmjob', {
  getSettings: () => ipcRenderer.invoke('settings:get'),
  getConfig: () => ipcRenderer.invoke('config:get'),
  detectGpu: () => ipcRenderer.invoke('gpu:detect'),
  // The cards a START mines on, for the per-card coin list: [{ index, name, drops }].
  listCards: () => ipcRenderer.invoke('gpu:cards'),
  detectRegion: () => ipcRenderer.invoke('region:detect'),
  // `pool` is the pool picked in Settings (config POOLS), for both coins.
  getBalance: (address, pool) => ipcRenderer.invoke('balance:get', address, pool),
  getXmrBalance: (address, pool) => ipcRenderer.invoke('xmr:balance', address, pool),
  // LLM rewards for the payout address (#331), from our server.
  getLlmRewards: (address) => ipcRenderer.invoke('llm:rewards', address),
  checkXmrAddress: (address) => ipcRenderer.invoke('xmr:check', address),
  checkQuantusAddress: (address) => ipcRenderer.invoke('quantus:check', address),
  getLlmStatus: () => ipcRenderer.invoke('llm:status'),
  onLlm: (cb) => ipcRenderer.on('llm:status', (_e, d) => cb(d)),
  sendChat: (messages) => ipcRenderer.send('llm:chat', messages),
  setShareLlm: (on) => ipcRenderer.send('llm:share', on),
  retryLlm: () => ipcRenderer.send('llm:retry'),
  onChatDelta: (cb) => ipcRenderer.on('llm:chat:delta', (_e, d) => cb(d)),
  onChatDone: (cb) => ipcRenderer.on('llm:chat:done', () => cb()),
  onChatError: (cb) => ipcRenderer.on('llm:chat:error', (_e, d) => cb(d)),
  getNodeStatus: () => ipcRenderer.invoke('node:status'),
  connectNode: (opts) => ipcRenderer.invoke('node:connect', opts),
  disconnectNode: () => ipcRenderer.invoke('node:disconnect'),
  onNodeStatus: (cb) => ipcRenderer.on('node:status', (_e, d) => cb(d)),
  openNodeDashboard: () => ipcRenderer.send('node:dashboard'),
  startMiner: (settings) => ipcRenderer.send('miner:start', settings),
  stopMiner: () => ipcRenderer.send('miner:stop'),
  openExternal: (url) => ipcRenderer.send('open-external', url),
  copyText: (text) => ipcRenderer.send('clipboard:write', text),
  fitWindow: () => ipcRenderer.send('app:fit'),
  onStats: (cb) => ipcRenderer.on('miner:stats', (_e, d) => cb(d)),
  onCpuStats: (cb) => ipcRenderer.on('cpu:stats', (_e, d) => cb(d)),
  // Subscribing is what tells main the window is listening: it holds log lines
  // back until then, so none sent at startup are lost.
  onLog: (cb) => {
    ipcRenderer.on('miner:log', (_e, d) => cb(d));
    ipcRenderer.send('log:ready');
  },
  onEngine: (cb) => ipcRenderer.on('miner:engine', (_e, d) => cb(d)),
  onStopped: (cb) => ipcRenderer.on('miner:stopped', () => cb()),
  onUpdate: (cb) => ipcRenderer.on('app:update', (_e, d) => cb(d)),
  getVersion: () => ipcRenderer.invoke('app:version'),
  getPrefs: () => ipcRenderer.invoke('prefs:get'),
  setPrefs: (change) => ipcRenderer.invoke('prefs:set', change),
  onIdle: (cb) => ipcRenderer.on('miner:idle', (_e, d) => cb(d)),
  checkForUpdate: () => ipcRenderer.send('app:update:check'),
  installUpdate: () => ipcRenderer.send('app:update:install'),
});
