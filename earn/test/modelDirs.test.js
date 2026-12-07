'use strict';

const path = require('path');
const { realHome, cliModelDir, ownModelDir, legacyModelDirs, modelDirs } = require('../src/main/modelDirs');

// A rig with one CLI per GPU: the second instance runs with HOME set inside
// the first one's home.
const osRig = {
  homedir: () => '/home/worker/.miner-a2000',
  userInfo: () => ({ homedir: '/home/worker' }),
};

describe('modelDirs', () => {
  test('the real home comes from the user database, not HOME', () => {
    expect(realHome(osRig)).toBe('/home/worker');
    expect(realHome({ homedir: () => '/h', userInfo: () => ({ homedir: '' }) })).toBe('/h');
    expect(realHome({ homedir: () => '/h', userInfo: () => { throw new Error('no passwd entry'); } })).toBe('/h');
  });

  test('both CLI instances of one user keep models in the same llm folder', () => {
    expect(cliModelDir({ osMod: osRig })).toBe(path.join('/home/worker', '.local', 'share', 'llmjob-earn', 'llm'));
    expect(typeof cliModelDir()).toBe('string');
  });

  test('the own folder: --model-dir, else LLMJOB_MODEL_DIR, else the usual one', () => {
    expect(ownModelDir('/usual', { env: {} })).toBe('/usual');
    expect(ownModelDir('/usual', { env: { LLMJOB_MODEL_DIR: '/env' } })).toBe('/env');
    expect(ownModelDir('/usual', { override: '/flag', env: { LLMJOB_MODEL_DIR: '/env' } })).toBe('/flag');
    expect(typeof ownModelDir('/usual')).toBe('string');
  });

  test('the other folders: both CLI ones, and the desktop app\'s', () => {
    const cli = (h) => path.join(h, '.local', 'share', 'llmjob-earn', 'llm');
    const linux = legacyModelDirs({ env: {}, osMod: osRig, platform: 'linux' });
    expect(linux).toEqual([
      cli('/home/worker/.miner-a2000'), cli('/home/worker'),
      path.join('/home/worker/.miner-a2000', '.config', 'llmjob-earn', 'llm'),
    ]);
    expect(legacyModelDirs({ env: { XDG_CONFIG_HOME: '/cfg' }, osMod: osRig, platform: 'linux' })[2])
      .toBe(path.join('/cfg', 'llmjob-earn', 'llm'));
    expect(legacyModelDirs({ env: { APPDATA: '/ad' }, osMod: osRig, platform: 'win32' })[2])
      .toBe(path.join('/ad', 'llmjob-earn', 'llm'));
    expect(legacyModelDirs({ env: {}, osMod: osRig, platform: 'win32' })).toHaveLength(2);
    expect(legacyModelDirs({ env: {}, osMod: osRig, platform: 'darwin' })[2])
      .toBe(path.join('/home/worker/.miner-a2000', 'Library', 'Application Support', 'llmjob-earn', 'llm'));
    expect(legacyModelDirs().length).toBeGreaterThan(1);
  });

  test('the list starts with the own folder, ends with LLMJOB_MODEL_DIR, and has no repeats', () => {
    const one = { homedir: () => '/h', userInfo: () => ({ homedir: '/h' }) };
    const own = path.join('/h', '.local', 'share', 'llmjob-earn', 'llm');
    expect(modelDirs(own, { env: {}, osMod: one, platform: 'linux' })).toEqual([
      own, path.join('/h', '.config', 'llmjob-earn', 'llm'),
    ]);
    expect(modelDirs('/flag', { env: { LLMJOB_MODEL_DIR: '/env' }, osMod: one, platform: 'win32' })).toEqual([
      '/flag', own, '/env',
    ]);
    expect(modelDirs('/env', { env: { LLMJOB_MODEL_DIR: '/env' }, osMod: one, platform: 'win32' })).toEqual([
      '/env', own,
    ]);
    expect(modelDirs('/own')[0]).toBe('/own');
  });
});
