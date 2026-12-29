'use strict';

// The LLM start-up pieces both shells share (src/main/llmLaunch.js). The engine,
// fleet and manager are the real classes: only what they would download or
// probe is mocked.

jest.mock('../src/main/io', () => ({ downloadFile: jest.fn() }));
jest.mock('../src/main/probe', () => ({ findFreePort: jest.fn() }));
jest.mock('child_process', () => ({ spawn: jest.fn() }));
jest.mock('../src/main/gpuClocks', () => ({ resetMemoryClock: jest.fn(() => ({ ok: true, error: null })) }));
const mockReleaseLeftLocks = jest.fn();
jest.mock('../src/main/amdClocks', () => ({ createAmdClocks: () => ({ releaseLeftLocks: mockReleaseLeftLocks }) }));

const fs = require('fs');
const { spawn } = require('child_process');
const { resetMemoryClock } = require('../src/main/gpuClocks');
const { downloadFile } = require('../src/main/io');
const { findFreePort } = require('../src/main/probe');
const { LLM } = require('../src/shared/config');
const { ctxLadder } = require('../src/shared/models');
const path = require('path');
const { resolveServerUrl, cudaServerUrl, cudaServerRuntime } = require('../src/shared/llama');
const { LlmEngineManager } = require('../src/main/llmEngineManager');
const { LlmManager } = require('../src/main/llmManager');
const { LlmFleet } = require('../src/main/llmFleet');
const { llmEngine, llmCudaEngine, makeLlmFleet, llmRunOptions } = require('../src/main/llmLaunch');

describe('llmEngine', () => {
  // Both shells fetch through this, so the CLI goes through ensureServer too,
  // which puts the execute bit back on a cached binary.
  it('builds the engine for this platform with the shell\'s extractor', () => {
    const extract = jest.fn();
    const engine = llmEngine('/llm', extract);
    expect(engine).toBeInstanceOf(LlmEngineManager);
    expect(engine).toMatchObject({
      dir: '/llm', platform: process.platform, serverUrl: resolveServerUrl(process.platform, process.arch),
      fs, download: downloadFile, extract, chmod: fs.chmodSync,
    });
  });

  // #336: models stay in the instance's own folder, fetched resumably, and
  // the other instances' folders are searched after it.
  it('keeps models in dir, or LLMJOB_MODEL_DIR, or the folder given', () => {
    const { downloadModelFile } = require('../src/main/modelDownload');
    const saved = process.env.LLMJOB_MODEL_DIR;
    delete process.env.LLMJOB_MODEL_DIR;
    try {
      const engine = llmEngine('/llm', jest.fn());
      expect(engine.downloadModel).toBe(downloadModelFile);
      expect(engine.modelDirs[0]).toBe('/llm');
      expect(engine.modelDirs.length).toBeGreaterThan(1);
      expect(llmEngine('/llm', jest.fn(), LLM.model, '/srv/models').modelDirs[0]).toBe('/srv/models');
      process.env.LLMJOB_MODEL_DIR = '/env';
      expect(llmEngine('/llm', jest.fn()).modelDirs[0]).toBe('/env');
    } finally {
      if (saved === undefined) delete process.env.LLMJOB_MODEL_DIR; else process.env.LLMJOB_MODEL_DIR = saved;
    }
  });
});

describe('the engines for a model with its own llama.cpp build', () => {
  const qwen4 = LLM.tiers.find((m) => m.server);
  const own = LLM.servers[qwen4.server];

  it('keeps that build in its own folders, and the models in the LLM folder', () => {
    const vulkan = llmEngine('/llm', jest.fn(), qwen4);
    expect(vulkan).toMatchObject({
      dir: '/llm', serverDir: path.join('/llm', own.dir),
      serverUrl: resolveServerUrl(process.platform, process.arch, qwen4),
    });
    const cuda = llmCudaEngine('/llm', jest.fn(), '0.8.0', qwen4);
    expect(cuda).toMatchObject({
      dir: path.join('/llm', own.cudaServer.dir),
      serverUrl: cudaServerUrl('0.8.0', process.platform, qwen4), runtime: cudaServerRuntime(process.platform, qwen4),
    });
  });

  it('gives a model that names no build the default one, in the LLM folder', () => {
    const plain = Object.assign({}, LLM.model, { server: undefined });
    expect(llmEngine('/llm', jest.fn(), plain)).toMatchObject({ dir: '/llm', serverDir: '/llm' });
  });
});

describe('llmCudaEngine', () => {
  // The CUDA build lives in its own folder, named for the llama.cpp tag, and
  // comes from this client's own release.
  it('builds the engine for the CUDA build in its own folder', () => {
    const extract = jest.fn();
    const engine = llmCudaEngine('/llm', extract, '0.8.0');
    expect(engine).toBeInstanceOf(LlmEngineManager);
    expect(engine).toMatchObject({
      dir: path.join('/llm', LLM.cudaServer.dir), platform: process.platform,
      serverUrl: cudaServerUrl('0.8.0', process.platform), runtime: cudaServerRuntime(process.platform),
      fs, download: downloadFile, extract, chmod: fs.chmodSync,
    });
  });
});

describe('makeLlmFleet', () => {
  it('spawns retrying managers on free ports from LLM.port, with the shell\'s extras', () => {
    const makeWorker = jest.fn();
    const probeHealth = jest.fn();
    const fleet = makeLlmFleet({ makeWorker, probeHealth });
    expect(fleet).toBeInstanceOf(LlmFleet);
    expect(fleet).toMatchObject({ host: LLM.host, basePort: LLM.port, findFreePort, makeWorker, probeHealth });
    const mgr = fleet.makeManager();
    expect(mgr).toBeInstanceOf(LlmManager);
    expect(mgr).toMatchObject({ spawn, startAttempts: LLM.startAttempts, retryDelayMs: LLM.startRetryMs, findFreePort });
  });

  // A killed miner can leave a card's memory clock locked low, and a model on
  // that card decodes several times slower. The fleet hands it back first.
  it('hands a card\'s memory clock back to the driver through nvidia-smi', () => {
    const fleet = makeLlmFleet({});
    expect(fleet.releaseMemClock(1)).toEqual({ ok: true, error: null });
    expect(resetMemoryClock).toHaveBeenCalledWith(1);
    // And a lock a killed miner left on an AMD card.
    expect(mockReleaseLeftLocks).toHaveBeenCalledTimes(1);
  });
});

describe('llmRunOptions', () => {
  const files = { binaryPath: '/b', modelPath: '/m', mmprojPath: null };

  // The default model has no ctxSize of its own; reading model.ctxSize handed
  // llama-server `undefined` for it once.
  it('gives the default model the global context size', () => {
    expect(llmRunOptions(LLM.model, files)).toEqual({
      platform: process.platform, binaryPath: '/b', modelPath: '/m', mmprojPath: null,
      ctxSize: LLM.ctxSize, ctxLadder: [LLM.ctxSize], extraArgs: LLM.model.extraArgs,
      alias: LLM.model.name,
    });
  });

  it('carries a tier\'s own ladder, flags and projector', () => {
    const tier = LLM.tiers.find((t) => t.extraArgs && ctxLadder(t).length > 1);
    const opts = llmRunOptions(tier, { binaryPath: '/b', modelPath: '/m', mmprojPath: '/p' });
    expect(opts).toMatchObject({
      mmprojPath: '/p', ctxSize: ctxLadder(tier)[0], ctxLadder: ctxLadder(tier),
      extraArgs: tier.extraArgs, alias: tier.name,
    });
  });
});
