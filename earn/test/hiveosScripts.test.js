'use strict';

// Runs the real HiveOS hook scripts in hiveos/ under bash, the way HiveOS runs
// them, against made-up flight sheets, stats files and GPU lists in a temp dir:
//   h-config.sh  sourced, with the flight sheet's variables set
//   h-stats.sh   sourced, with the agent's $gpu_stats and $gpu_detect_json set
//   h-run.sh     executed, then stopped with Ctrl+C the way `miner stop` does
//
// They are HiveOS scripts, so they need Linux (h-stats.sh uses GNU stat), bash
// and jq. Without any of them the suite is skipped and its name says why.

const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawn, spawnSync } = require('child_process');
const { parseCliArgs } = require('../src/shared/cliArgs');

const PKG = path.join(__dirname, '..', 'hiveos');
const STATS_PATH = '/run/hive/llmjob-earn-stats.json';
const ADDR = 'prl1pql8r6m4z9x7v2k0t3whu8e2snd4p6c';
const MDL = 'mdl1pql8r6m4z9x7v2k0t3whu8e2snd4p6c';
const QTC = 'qzjTEdq3Wd1d98kaeE1RTDPBBYBfY6XpfCtaLq97wmfcACqCd';

function has(cmd) {
  return spawnSync(cmd, ['--version'], { stdio: 'ignore' }).status === 0;
}
const skipReason = process.platform !== 'linux' ? 'HiveOS scripts run on Linux only'
  : !has('bash') ? 'bash not found'
    : !has('jq') ? 'jq not found' : null;
const suite = (name, fn) => (skipReason
  ? describe.skip(name + ' (skipped: ' + skipReason + ')', fn)
  : describe(name, fn));

// A copy of the package in a temp dir. The manifest's absolute paths point into
// the temp dir, and bin/ holds stand-ins for the GPU tools that record any call:
// h-stats.sh must never run them.
let tmp;
let pkg;
let bin;
beforeEach(() => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'hiveos-'));
  pkg = path.join(tmp, 'llmjob-earn');
  bin = path.join(tmp, 'bin');
  fs.mkdirSync(pkg);
  fs.mkdirSync(bin);
  for (const f of ['h-config.sh', 'h-run.sh', 'h-stats.sh']) {
    fs.copyFileSync(path.join(PKG, f), path.join(pkg, f));
    fs.chmodSync(path.join(pkg, f), 0o755);
  }
  const manifest = fs.readFileSync(path.join(PKG, 'h-manifest.conf'), 'utf8')
    .replace(/^CUSTOM_CONFIG_FILENAME=.*$/m, 'CUSTOM_CONFIG_FILENAME=' + path.join(tmp, 'llmjob-earn.conf'))
    .replace(/^CUSTOM_LOG_BASENAME=.*$/m, 'CUSTOM_LOG_BASENAME=' + path.join(tmp, 'log', 'llmjob-earn'));
  fs.writeFileSync(path.join(pkg, 'h-manifest.conf'), manifest);
  for (const tool of ['gpu-stats', 'nvidia-smi', 'nvtool', 'gpu-detect']) {
    fs.writeFileSync(path.join(bin, tool),
      '#!/bin/sh\ntouch "' + path.join(tmp, 'ran-' + tool) + '"\nexit 1\n', { mode: 0o755 });
  }
});
afterEach(() => {
  fs.rmSync(tmp, { recursive: true, force: true });
});

// A script that never returns fails its test instead of hanging the run.
const SYNC = { encoding: 'utf8', timeout: 10000, killSignal: 'SIGKILL' };

function env(vars) {
  return Object.assign({
    PATH: bin + path.delimiter + process.env.PATH,
    HOME: tmp,
    // Where h-stats.sh looks when the agent's variables are empty. Never the
    // real /run/hive.
    GPU_STATS_JSON: path.join(tmp, 'no-gpu-stats.json'),
    GPU_DETECT_JSON: path.join(tmp, 'no-gpu-detect.json'),
  }, vars);
}

// ── h-config.sh ─────────────────────────────────────────────────────────────

// Source h-config.sh like HiveOS's miner_config_gen, and return the argument
// line it wrote (null if none) and what the CLI makes of it.
function config(vars) {
  const r = spawnSync('bash', ['-c', 'source "$1/h-config.sh"', '_', pkg], Object.assign({ env: env(vars) }, SYNC));
  const conf = path.join(tmp, 'llmjob-earn.conf');
  const line = fs.existsSync(conf) ? fs.readFileSync(conf, 'utf8').trim() : null;
  const parsed = line == null ? null : parseCliArgs(line.split(/\s+/));
  return { status: r.status, out: r.stdout + r.stderr, line, parsed };
}

suite('h-config.sh: wallet template', () => {
  // The address straight in the template, or %WAL% with it as the wallet: the
  // same to this script, which sees what HiveOS filled in.
  test('the address alone: with WORKER_NAME as the worker, and updates on', () => {
    const r = config({ CUSTOM_TEMPLATE: ADDR, WORKER_NAME: 'rig7' });
    expect(r.status).toBe(0);
    expect(r.line).toBe('--address ' + ADDR + ' --worker=rig7 --stats-file ' + STATS_PATH);
    expect(r.parsed.errors).toEqual([]);
    expect(r.parsed.settings).toMatchObject({
      address: ADDR, mdlAddress: null, worker: 'rig7', mode: 'auto', update: true, statsFile: STATS_PATH,
    });
  });

  // HiveOS's usual template. It used to reach --address whole, and the CLI
  // exited with "invalid Pearl address".
  test('%WAL%.%WORKER_NAME%: split at the first dot, and the template worker wins', () => {
    const r = config({ CUSTOM_TEMPLATE: ADDR + '.farm-b', WORKER_NAME: 'rig7' });
    expect(r.parsed.errors).toEqual([]);
    expect(r.parsed.settings).toMatchObject({ address: ADDR, worker: 'farm-b' });
  });

  test('a worker name with dots keeps them', () => {
    const r = config({ CUSTOM_TEMPLATE: ADDR + '.rig.01' });
    expect(r.parsed.settings).toMatchObject({ address: ADDR, worker: 'rig.01' });
  });

  test('the old prl1…+mdl1… wallet still splits into --address and --mdl', () => {
    const r = config({ CUSTOM_TEMPLATE: ADDR + '+' + MDL, WORKER_NAME: 'rig7' });
    expect(r.line).toContain('--address ' + ADDR + ' --mdl ' + MDL + ' --worker=rig7');
    expect(r.parsed.errors).toEqual([]);
    expect(r.parsed.settings).toMatchObject({ address: ADDR, mdlAddress: MDL, worker: 'rig7' });
  });

  test('prl1…+mdl1….worker: both splits at once', () => {
    const r = config({ CUSTOM_TEMPLATE: ADDR + '+' + MDL + '.farm-b', WORKER_NAME: 'rig7' });
    expect(r.parsed.errors).toEqual([]);
    expect(r.parsed.settings).toMatchObject({ address: ADDR, mdlAddress: MDL, worker: 'farm-b' });
  });

  test('stray whitespace from the form is dropped', () => {
    const r = config({ CUSTOM_TEMPLATE: '  ' + ADDR + '.farm-b \n', WORKER_NAME: 'rig7' });
    expect(r.parsed.errors).toEqual([]);
    expect(r.parsed.settings).toMatchObject({ address: ADDR, worker: 'farm-b' });
  });

  // A Quantus flight sheet: a qz… wallet and no Pearl address. It used to reach
  // --address, and the CLI exited with "invalid Pearl address".
  test('a qz… wallet mines Quantus, with no Pearl address', () => {
    let r = config({ CUSTOM_TEMPLATE: QTC, WORKER_NAME: 'rig7' });
    expect(r.status).toBe(0);
    expect(r.line).toBe('--quantus-address ' + QTC + ' --coin quantus --worker=rig7 --mode mining --stats-file ' + STATS_PATH);
    expect(r.parsed.errors).toEqual([]);
    expect(r.parsed.settings).toMatchObject({ coin: 'quantus', quantusAddress: QTC, address: '', worker: 'rig7', statsFile: STATS_PATH });
    // %WAL%.%WORKER_NAME%, stray spaces, and a stray +… are handled as for Pearl.
    r = config({ CUSTOM_TEMPLATE: ' ' + QTC + '+' + MDL + '.farm-b ', WORKER_NAME: 'rig7' });
    expect(r.line).not.toContain('--mdl');
    expect(r.parsed.errors).toEqual([]);
    expect(r.parsed.settings).toMatchObject({ coin: 'quantus', quantusAddress: QTC, worker: 'farm-b' });
  });

  test('a qz… wallet: Extra config\'s own --coin and --quantus-pool are kept', () => {
    for (const extra of ['--coin quantus', '--coin=quantus', '--region de --coin\tquantus']) {
      const r = config({ CUSTOM_TEMPLATE: QTC, CUSTOM_USER_CONFIG: extra });
      expect(r.line.match(/--coin/g)).toHaveLength(1);
      expect(r.parsed.errors).toEqual([]);
      expect(r.parsed.settings.coin).toBe('quantus');
    }
    let r = config({ CUSTOM_TEMPLATE: QTC, CUSTOM_USER_CONFIG: '--quantus-pool qtc-us.kryptex.network:7049' });
    expect(r.parsed.errors).toEqual([]);
    expect(r.parsed.settings).toMatchObject({ coin: 'quantus', quantusEndpoint: 'qtc-us.kryptex.network:7049' });
    // Asking for Pearl with only a Quantus address: the CLI says what is missing.
    r = config({ CUSTOM_TEMPLATE: QTC, CUSTOM_USER_CONFIG: '--coin pearl' });
    expect(r.parsed.errors).toContain('--address is required (your prl1p… payout address)');
  });

  // The other way, as before: a Pearl wallet with Quantus asked for in Extra config.
  test('a prl1… wallet with --coin quantus in Extra config still mines Quantus', () => {
    const r = config({ CUSTOM_TEMPLATE: ADDR, CUSTOM_USER_CONFIG: '--coin quantus --quantus-address ' + QTC });
    expect(r.line.startsWith('--address ' + ADDR + ' ')).toBe(true);
    expect(r.parsed.errors).toEqual([]);
    expect(r.parsed.settings).toMatchObject({ coin: 'quantus', quantusAddress: QTC });
  });

  test('no worker anywhere: no --worker, so the CLI uses the hostname', () => {
    const r = config({ CUSTOM_TEMPLATE: ADDR });
    expect(r.line).not.toContain('--worker');
    expect(r.parsed.errors).toEqual([]);
    expect(r.parsed.settings.workerProvided).toBe(false);
  });

  // h-run.sh splits the line on whitespace and expands globs, so neither may
  // reach it inside a worker name. A leading '-' must not read as a flag.
  test('a worker name cannot split the line, glob, or pass for a flag', () => {
    let r = config({ CUSTOM_TEMPLATE: ADDR, WORKER_NAME: 'my rig*[1]?' });
    expect(r.parsed.errors).toEqual([]);
    expect(r.parsed.settings.worker).toBe('my_rig__1__');
    r = config({ CUSTOM_TEMPLATE: ADDR, WORKER_NAME: '-rig' });
    expect(r.parsed.errors).toEqual([]);
    expect(r.parsed.settings.worker).toBe('-rig');
  });

  test('no wallet: says so, exits 1, writes nothing', () => {
    for (const t of ['', '   ', '.rig7', '+' + MDL]) {
      const r = config({ CUSTOM_TEMPLATE: t, WORKER_NAME: 'rig7' });
      expect(r.status).toBe(1);
      expect(r.out).toContain('No wallet set');
      expect(r.line).toBeNull();
    }
  });
});

suite('h-config.sh: mode and Extra config', () => {
  // HiveOS runs auto by default: the CLI checks the rig before the LLM starts
  // and turns it off when it can't run safely (shared/llmGuard).
  test('runs auto by default, passing no mode', () => {
    const r = config({ CUSTOM_TEMPLATE: ADDR });
    expect(r.line).not.toContain('--mode');
    expect(r.parsed.settings).toMatchObject({ mode: 'auto', modeProvided: false });
  });

  test('a --mode in Extra config replaces the default', () => {
    for (const [extra, mode] of [['--mode mining', 'mining'], ['--region de --mode=llm', 'llm'],
      ['--mode\tauto', 'auto']]) {
      const r = config({ CUSTOM_TEMPLATE: ADDR, CUSTOM_USER_CONFIG: extra });
      expect(r.line.match(/--mode/g)).toHaveLength(1);
      expect(r.parsed.errors).toEqual([]);
      expect(r.parsed.settings.mode).toBe(mode);
    }
  });

  test('other flags keep the default and go last', () => {
    const r = config({ CUSTOM_TEMPLATE: ADDR, CUSTOM_USER_CONFIG: '--region de --llm-model /m.gguf' });
    expect(r.line.endsWith('--region de --llm-model /m.gguf')).toBe(true);
    expect(r.parsed.errors).toEqual([]);
    expect(r.parsed.settings).toMatchObject({ mode: 'auto', region: 'de' });
  });

  test('the Pass field is ignored', () => {
    const r = config({ CUSTOM_TEMPLATE: ADDR, CUSTOM_PASS: 'secret-pass' });
    expect(r.line).not.toContain('secret-pass');
    expect(r.parsed.errors).toEqual([]);
  });

  // Old flight sheets carried AlphaPool's region ids. The CLI maps them now.
  test('an old flight sheet\'s --region eu1 mines in de', () => {
    const r = config({ CUSTOM_TEMPLATE: ADDR, CUSTOM_USER_CONFIG: '--region eu1' });
    expect(r.parsed.errors).toEqual([]);
    expect(r.parsed.settings).toMatchObject({ region: 'de', legacyRegion: 'eu1' });
  });

  // Not defended against in h-config.sh: the CLI names the bad flag in the
  // miner log, and HiveOS marks "Miner starting error" after a few restarts.
  test('a flag the CLI does not have is passed through for the CLI to report', () => {
    const r = config({ CUSTOM_TEMPLATE: ADDR, CUSTOM_USER_CONFIG: '--difficulty 131072' });
    expect(r.parsed.errors).toContain('unknown option: --difficulty');
  });
});

// HiveOS's `miner start` (bin/miner disable_gpu) exports CUDA_VISIBLE_DEVICES
// when a card is turned off (power limit 1 in the NVIDIA overclock, or
// GPU_DISABLE): the CUDA numbers of the cards still on, or one space when
// every NVIDIA card is off. It is left unset when none is off.
suite('h-config.sh: cards turned off in HiveOS', () => {
  const gpuIndex = (vars) => {
    const r = config(Object.assign({ CUSTOM_TEMPLATE: ADDR }, vars));
    expect(r.status).toBe(0);
    expect(r.parsed.errors).toEqual([]);
    return { line: r.line, gpuIndices: r.parsed.settings.gpuIndices };
  };

  test('none off (unset): no --gpu-index, every card mines', () => {
    const r = gpuIndex({});
    expect(r.line).not.toContain('--gpu-index');
    expect(r.gpuIndices).toBeNull();
  });

  test('the cards still on become --gpu-index', () => {
    expect(gpuIndex({ CUDA_VISIBLE_DEVICES: '0' })).toEqual({
      line: '--address ' + ADDR + ' --gpu-index=0 --stats-file ' + STATS_PATH,
      gpuIndices: [0],
    });
    expect(gpuIndex({ CUDA_VISIBLE_DEVICES: '0,2' }).gpuIndices).toEqual([0, 2]);
    expect(gpuIndex({ CUDA_VISIBLE_DEVICES: ' 1,3 ' }).gpuIndices).toEqual([1, 3]);
  });

  test('every card off (one space): --gpu-index=none', () => {
    expect(gpuIndex({ CUDA_VISIBLE_DEVICES: ' ' })).toMatchObject({ gpuIndices: [] });
    expect(gpuIndex({ CUDA_VISIBLE_DEVICES: ' ' }).line).toContain(' --gpu-index=none ');
    expect(gpuIndex({ CUDA_VISIBLE_DEVICES: '' }).gpuIndices).toEqual([]);
  });

  // Not from HiveOS's switch. The CLI drops the variable and logs that it did.
  test('GPU UUIDs, MIG ids or anything else: nothing passed on', () => {
    for (const v of ['GPU-8f0e2b1c-55aa-4c3d-9e1f-0123456789ab', 'MIG-1a2b3c4d', '0 2', '0,,2', '-1']) {
      const r = gpuIndex({ CUDA_VISIBLE_DEVICES: v });
      expect(r.line).not.toContain('--gpu-index');
      expect(r.gpuIndices).toBeNull();
    }
  });

  // The flight sheet's own choice wins, in either form. h-config.sh leaves its
  // flag out so the line names the cards once.
  test('a --gpu-index in Extra config replaces HiveOS\'s', () => {
    for (const extra of ['--gpu-index 1', '--region de --gpu-index=1']) {
      const r = gpuIndex({ CUDA_VISIBLE_DEVICES: '0,2', CUSTOM_USER_CONFIG: extra });
      expect(r.line.match(/--gpu-index/g)).toHaveLength(1);
      expect(r.gpuIndices).toEqual([1]);
    }
    expect(gpuIndex({ CUDA_VISIBLE_DEVICES: ' ', CUSTOM_USER_CONFIG: '--gpu-index 0' }).gpuIndices).toEqual([0]);
  });

  // HiveOS's numbers are NVIDIA cards. On a rig with NVIDIA and AMD cards the
  // AMD core would read them as AMD card numbers.
  test('with --core amd, HiveOS\'s NVIDIA choice is not passed on', () => {
    for (const extra of ['--core amd', '--core=amd', '--core  AMD', '--region de --core amd']) {
      for (const v of ['0,2', ' ']) {
        const r = gpuIndex({ CUDA_VISIBLE_DEVICES: v, CUSTOM_USER_CONFIG: extra });
        expect(r.line).not.toContain('--gpu-index');
        expect(r.gpuIndices).toBeNull();
      }
    }
    // A --gpu-index in Extra config still picks the AMD cards.
    expect(gpuIndex({ CUDA_VISIBLE_DEVICES: '0,2', CUSTOM_USER_CONFIG: '--core amd --gpu-index 1' }).gpuIndices)
      .toEqual([1]);
    // Another core keeps HiveOS's choice.
    expect(gpuIndex({ CUDA_VISIBLE_DEVICES: '0,2', CUSTOM_USER_CONFIG: '--core cu13' }).gpuIndices).toEqual([0, 2]);
  });

  // The same on a rig with NVIDIA and Intel cards: the Intel core numbers its
  // cards its own way.
  test('with --core intel, HiveOS\'s NVIDIA choice is not passed on', () => {
    for (const extra of ['--core intel', '--core=intel', '--core  Intel', '--region de --core intel']) {
      for (const v of ['0,2', ' ']) {
        const r = gpuIndex({ CUDA_VISIBLE_DEVICES: v, CUSTOM_USER_CONFIG: extra });
        expect(r.line).not.toContain('--gpu-index');
        expect(r.gpuIndices).toBeNull();
      }
    }
    expect(gpuIndex({ CUDA_VISIBLE_DEVICES: '0,2', CUSTOM_USER_CONFIG: '--core intel --gpu-index 1' }).gpuIndices)
      .toEqual([1]);
  });
});

// ── h-stats.sh ──────────────────────────────────────────────────────────────

// TH/s to kH/s, rounded down the way h-stats.sh does (both are IEEE doubles).
const kh = (ths) => Math.floor(ths * 1e9);

function card(index, ths, busId, extra) {
  return Object.assign({ index, gpu: 'NVIDIA GeForce RTX 4090', hashrate: ths, accepted: 10, rejected: 0,
    power: 0, temp: 50 + index, pciBusId: busId }, extra);
}

function statsFile(cards, extra) {
  return Object.assign({
    ver: '0.5.12', algo: 'pearlhash', schema: 1, mode: 'mining', mining: true,
    ths: cards.reduce((a, c) => a + c.hashrate, 0),
    accepted: cards.reduce((a, c) => a + c.accepted, 0),
    rejected: cards.reduce((a, c) => a + c.rejected, 0),
    uptimeSec: 1200, gpus: cards,
  }, extra);
}

// gpu-stats and gpu-detect output for these cards, in PCI order. `extra` are
// non-mining display devices (an iGPU, a BMC), listed first like gpu-detect
// does with IGPU_FIRST=1.
function gpuLists(nvidia, extra) {
  const all = (extra || []).map((busid) => ({ busid, brand: 'cpu', temp: '0', fan: '0' }))
    .concat(nvidia.map(([busid, temp, fan]) => ({ busid, brand: 'nvidia', temp: String(temp), fan: String(fan) })));
  return {
    gpu_stats: JSON.stringify({
      temp: all.map((g) => g.temp), fan: all.map((g) => g.fan), power: all.map(() => '0'),
      busids: all.map((g) => g.busid), brand: all.map((g) => g.brand),
    }),
    gpu_detect_json: JSON.stringify(all.map((g) => ({ busid: g.busid, brand: g.brand, name: 'x' }))),
  };
}

// Write the stats file (`ageSec` old) and source h-stats.sh like the agent.
function runStats(content, vars, ageSec) {
  const file = path.join(tmp, 'stats.json');
  if (content !== undefined) {
    fs.writeFileSync(file, typeof content === 'string' ? content : JSON.stringify(content));
    const t = Date.now() / 1000 - (ageSec || 0);
    fs.utimesSync(file, t, t);
  }
  const r = spawnSync('bash', ['-c', 'source "$1/h-stats.sh"; printf "%s\\n" "$khs" "$stats"', '_', pkg],
    Object.assign({ env: env(Object.assign({ LLMJOB_EARN_STATS_FILE: file }, vars)) }, SYNC));
  expect(r.status).toBe(0);
  const [khs, stats] = r.stdout.trim().split('\n');
  return { khs: Number(khs), stats: JSON.parse(stats) };
}

// The checks HiveOS's agent (hive 0.6-231, bin/sanitize) applies before it
// sends miner stats, restated: per-card hashrates are range-checked as kH/s
// whatever hs_units says, with 9999999999999 the most it passes; bus numbers
// are PCI bus numbers (0-255); ver is cut at 50 characters.
function expectHiveOsShape(khs, stats, algo = 'pearlhash') {
  expect(Number.isInteger(khs) && khs >= 0 && khs <= 9999999999999).toBe(true);
  expect(stats.hs_units).toBe('khs');
  for (const v of stats.hs) expect(Number.isInteger(v) && v >= 0 && v <= 9999999999999).toBe(true);
  expect(stats.temp).toHaveLength(stats.hs.length);
  expect(stats.fan).toHaveLength(stats.hs.length);
  if (stats.bus_numbers) {
    expect(stats.bus_numbers).toHaveLength(stats.hs.length);
    for (const b of stats.bus_numbers) expect(Number.isInteger(b) && b >= 0 && b <= 255).toBe(true);
  }
  expect(stats.ver.length).toBeLessThanOrEqual(50);
  expect(stats.algo).toBe(algo);
}

suite('h-stats.sh', () => {
  afterEach(() => {
    for (const tool of ['gpu-stats', 'nvidia-smi', 'nvtool', 'gpu-detect']) {
      expect(fs.existsSync(path.join(tmp, 'ran-' + tool))).toBe(false);
    }
  });

  test('1 GPU: its hashrate, bus, temp and fan', () => {
    const { khs, stats } = runStats(statsFile([card(0, 315.8, '00000000:01:00.0')]),
      gpuLists([['01:00.0', 64, 72]]));
    expectHiveOsShape(khs, stats);
    expect(khs).toBe(kh(315.8));
    expect(stats).toEqual({
      hs: [kh(315.8)], hs_units: 'khs', temp: [64], fan: [72], uptime: 1200, ver: '0.5.12',
      ar: [10, 0], algo: 'pearlhash', bus_numbers: [1],
    });
  });

  // CPU mining on (--xmr-address): Monero is the rig's second algorithm, in
  // kH/s like the first. It is the CPU's, so no card gets an hs2 entry.
  test('the CPU miner is the second algorithm', () => {
    const xmr = { algo: 'randomx', hs: 1845.2, accepted: 3, rejected: 1, threads: 7, state: 'mining' };
    const { khs, stats } = runStats(statsFile([card(0, 315.8, '00000000:01:00.0')], { xmr }),
      gpuLists([['01:00.0', 64, 72]]));
    expectHiveOsShape(khs, stats);
    expect(khs).toBe(kh(315.8));
    expect(stats).toMatchObject({ total_khs2: 1.8452, hs_units2: 'khs', algo2: 'randomx', ar2: [3, 1] });
    expect(stats).not.toHaveProperty('hs2');
    // A file from before CPU mining, or with it off, has no second algorithm.
    expect(runStats(statsFile([card(0, 1, null)], { xmr: null })).stats).not.toHaveProperty('algo2');
    expect(runStats(statsFile([card(0, 1, null)], { xmr: { state: 'starting' } })).stats)
      .toMatchObject({ total_khs2: 0, ar2: [0, 0] });
  });

  // It used to split the total evenly over the cards.
  test('2 GPUs: each card its own hashrate, bound to its own bus', () => {
    const { khs, stats } = runStats(
      statsFile([card(0, 310, '00000000:01:00.0'), card(1, 290, '00000000:0A:00.0')]),
      gpuLists([['01:00.0', 62, 70], ['0a:00.0', 59, 66]]));
    expectHiveOsShape(khs, stats);
    expect(khs).toBe(kh(600));
    expect(stats.hs).toEqual([kh(310), kh(290)]);
    expect(stats.bus_numbers).toEqual([1, 10]);
    expect(stats.temp).toEqual([62, 59]);
    expect(stats.fan).toEqual([70, 66]);
    expect(stats.ar).toEqual([20, 0]);
  });

  // It used to count the iGPU as a third card and give it a third of the total.
  test('2 GPUs and an iGPU: two entries, and the iGPU gets nothing', () => {
    const { khs, stats } = runStats(
      statsFile([card(0, 310, '00000000:01:00.0'), card(1, 290, '00000000:03:00.0')]),
      gpuLists([['01:00.0', 62, 70], ['03:00.0', 59, 66]], ['00:02.0']));
    expectHiveOsShape(khs, stats);
    expect(stats.hs).toEqual([kh(310), kh(290)]);
    expect(stats.bus_numbers).toEqual([1, 3]);
    expect(stats.temp).toEqual([62, 59]);
    expect(stats.fan).toEqual([70, 66]);
  });

  // Card 1 turned off in HiveOS: the CLI mines on 0 and 2 and writes only
  // those. Each must land on its own row, not on rows 0 and 1.
  test('a card turned off: only the mining cards, each on its own bus', () => {
    const lists = gpuLists([['01:00.0', 61, 70], ['02:00.0', 40, 30], ['03:00.0', 63, 72]]);
    let r = runStats(statsFile([card(0, 300, '00000000:01:00.0'), card(2, 280, '00000000:03:00.0')]), lists);
    expectHiveOsShape(r.khs, r.stats);
    expect(r.khs).toBe(kh(580));
    expect(r.stats.hs).toEqual([kh(300), kh(280)]);
    expect(r.stats.bus_numbers).toEqual([1, 3]);
    expect(r.stats.temp).toEqual([61, 63]);
    expect(r.stats.fan).toEqual([70, 72]);
    // Without the CLI's bus ids, the card's index still finds its row.
    r = runStats(statsFile([card(0, 300, null), card(2, 280, null)]), lists);
    expect(r.stats.bus_numbers).toEqual([1, 3]);
    expect(r.stats.temp).toEqual([61, 63]);
  });

  // Every card off: the CLI waits and keeps the file fresh with no cards.
  test('every card turned off: khs 0 and no cards', () => {
    const { khs, stats } = runStats(statsFile([], { mining: false }), gpuLists([['01:00.0', 40, 30]]));
    expect(khs).toBe(0);
    expect(stats.hs).toEqual([]);
    expect(stats.bus_numbers).toBeUndefined();
  });

  test('cards the CLI has no bus for: the NVIDIA cards gpu-detect lists stand in, past a BMC', () => {
    const { khs, stats } = runStats(statsFile([card(0, 130, null), card(1, 130, null)]),
      gpuLists([['41:00.0', 55, 60], ['c1:00.0', 57, 61]], ['03:00.0']));
    expectHiveOsShape(khs, stats);
    expect(stats.bus_numbers).toEqual([65, 193]);
    expect(stats.temp).toEqual([55, 57]);
  });

  test('a stats file with no bus at all (an older CLI) is read the same way', () => {
    const cards = [card(0, 130), card(1, 130)];
    for (const c of cards) delete c.pciBusId;
    const { stats } = runStats(statsFile(cards), gpuLists([['01:00.0', 55, 60], ['02:00.0', 57, 61]]));
    expect(stats.bus_numbers).toEqual([1, 2]);
  });

  test('a disabled card in gpu-detect is not counted', () => {
    const lists = gpuLists([['01:00.0', 55, 60], ['02:00.0', 57, 61]]);
    const detect = JSON.parse(lists.gpu_detect_json);
    detect.unshift({ busid: '00:10.0', brand: 'nvidia', vbios: 'DISABLED' });
    const { stats } = runStats(statsFile([card(0, 130, null), card(1, 130, null)]),
      Object.assign(lists, { gpu_detect_json: JSON.stringify(detect) }));
    expect(stats.bus_numbers).toEqual([1, 2]);
  });

  test('no bus from anywhere: bus_numbers left out, the CLI\'s own temps used', () => {
    const { khs, stats } = runStats(statsFile([card(0, 130, null), card(1, 120, null)]), {});
    expectHiveOsShape(khs, stats);
    expect(stats.bus_numbers).toBeUndefined();
    expect(stats.hs).toEqual([kh(130), kh(120)]);
    expect(stats.temp).toEqual([50, 51]);
    expect(stats.fan).toEqual([0, 0]);
  });

  test('gpu-detect covering fewer cards than mine: bus_numbers left out', () => {
    const { stats } = runStats(statsFile([card(0, 130, null), card(1, 120, null)]),
      gpuLists([['01:00.0', 55, 60]]));
    expect(stats.bus_numbers).toBeUndefined();
  });

  test('a card gpu-stats does not list keeps the CLI\'s temp and fan 0', () => {
    const { stats } = runStats(statsFile([card(0, 130, '00000000:05:00.0')]), gpuLists([['01:00.0', 55, 60]]));
    expect(stats.bus_numbers).toEqual([5]);
    expect(stats.temp).toEqual([50]);
    expect(stats.fan).toEqual([0]);
  });

  test('unreadable agent variables fall back to the files, then to nothing', () => {
    const lists = gpuLists([['01:00.0', 64, 72]]);
    fs.writeFileSync(path.join(tmp, 'gs.json'), lists.gpu_stats);
    const { stats } = runStats(statsFile([card(0, 100, '00000000:01:00.0')]),
      { gpu_stats: '', gpu_detect_json: 'not json', GPU_STATS_JSON: path.join(tmp, 'gs.json') });
    expect(stats.temp).toEqual([64]);
    expect(runStats(statsFile([card(0, 100, null)]), { gpu_stats: '[1]' }).stats.temp).toEqual([50]);
  });

  // A Quantus run (--coin quantus): algo quantus and the rate in MH/s, written
  // by shared/statsFile, here for two AMD cards whose buses the AMD core gave.
  test('Quantus: its algo, its MH/s as kH/s, and each AMD card on its own bus', () => {
    const { statsFilePayload } = require('../src/shared/statsFile');
    const file = statsFilePayload({
      total: 224.5e6, accepted: 39, rejected: 1, uptimeSec: 600,
      gpus: [{ index: 0, gpu: 'AMD Radeon RX 7800 XT', hashrate: 172.5e6, accepted: 30, rejected: 1, temp: 0 },
        { index: 1, gpu: 'AMD Radeon RX 6600', hashrate: 52e6, accepted: 9, rejected: 0, temp: 0 }],
    }, { coin: 'quantus', version: '0.7.7', mining: true, pciBusIds: { 0: '0000:03:00.0', 1: '0000:0a:00.0' } });
    const { khs, stats } = runStats(file, gpuLists([['03:00.0', 61, 40], ['0a:00.0', 55, 35]], ['00:02.0']));
    expectHiveOsShape(khs, stats, 'quantus');
    expect(khs).toBe(224500);
    expect(stats).toEqual({
      hs: [172500, 52000], hs_units: 'khs', temp: [61, 55], fan: [40, 35], uptime: 600, ver: '0.7.7',
      ar: [39, 1], algo: 'quantus', bus_numbers: [3, 10],
    });
  });

  // A Pearl file names no algo it does not mean, and an odd one falls back.
  test('the algo is the file\'s, and pearlhash when it names none', () => {
    expect(runStats(statsFile([card(0, 1, null)], { algo: undefined })).stats.algo).toBe('pearlhash');
    expect(runStats(statsFile([card(0, 1, null)], { algo: '' })).stats.algo).toBe('pearlhash');
    expect(runStats(statsFile([card(0, 1, null)], { algo: 7 })).stats.algo).toBe('pearlhash');
  });

  test('nothing mined yet: no cards, khs 0', () => {
    const { khs, stats } = runStats(statsFile([]), gpuLists([['01:00.0', 40, 30]]));
    expect(khs).toBe(0);
    expect(stats.hs).toEqual([]);
    expect(stats.bus_numbers).toBeUndefined();
  });

  test('a file 2 minutes old still counts', () => {
    expect(runStats(statsFile([card(0, 100, '00000000:01:00.0')]), {}, 110).khs).toBe(kh(100));
  });

  test('a stale file (miner hung or gone) reports 0 and null', () => {
    expect(runStats(statsFile([card(0, 100, '00000000:01:00.0')]), {}, 180)).toEqual({ khs: 0, stats: null });
  });

  test('no file, or one that is not JSON, reports 0 and null', () => {
    expect(runStats(undefined, {})).toEqual({ khs: 0, stats: null });
    expect(runStats('{"ths": 1', {})).toEqual({ khs: 0, stats: null });
  });
});

// ── h-run.sh ────────────────────────────────────────────────────────────────

// A stand-in CLI that logs its arguments and, on Ctrl+C, logs a few shutdown
// lines over 300 ms before exiting, as the real one does. It gives up after
// 10 s so nothing outlives a failed test. The wait loop counts in bash itself:
// it used to run `$(seq 200)` right after "started", and a Ctrl+C that landed
// while that subshell ran (the test sends it as soon as "started" is logged)
// sometimes lost the shutdown lines, so the test failed now and then in CI.
function fakeCli() {
  fs.writeFileSync(path.join(pkg, 'llmjob-earn-cli-linux'), [
    '#!/usr/bin/env bash',
    'trap \'echo "stopping"; sleep 0.3; echo "released clocks"; echo "stopped"; exit 0\' INT',
    'echo "started $*"',
    'for ((i = 0; i < 200; i++)); do sleep 0.05; done',
  ].join('\n') + '\n', { mode: 0o755 });
}

function logText() {
  const f = path.join(tmp, 'log', 'llmjob-earn.log');
  return fs.existsSync(f) ? fs.readFileSync(f, 'utf8') : '';
}

async function waitFor(fn, ms) {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    if (fn()) return true;
    await new Promise((r) => setTimeout(r, 25));
  }
  return fn();
}

// Start h-run.sh in its own process group, then send Ctrl+C to the whole group
// the way `miner stop` does through the screen's terminal.
const starts = () => (logText().match(/^started/gm) || []).length;
const groups = [];
afterEach(() => {
  for (const pid of groups.splice(0)) {
    try { process.kill(-pid, 'SIGKILL'); } catch (e) { /* already gone */ }
  }
});
async function runAndStop() {
  const before = starts();
  const child = spawn('bash', [path.join(pkg, 'h-run.sh')], { env: env({}), detached: true, stdio: 'ignore' });
  groups.push(child.pid);
  const exited = new Promise((resolve) => child.on('exit', (code, signal) => resolve({ code, signal })));
  expect(await waitFor(() => starts() > before, 5000)).toBe(true);
  process.kill(-child.pid, 'SIGINT');
  return exited;
}

suite('h-run.sh', () => {
  test('passes the config line to the CLI, and keeps its shutdown lines on Ctrl+C', async () => {
    fakeCli();
    fs.writeFileSync(path.join(tmp, 'llmjob-earn.conf'), '--address ' + ADDR + ' --worker=rig7\n');
    const end = await runAndStop();
    expect(end).toEqual({ code: 0, signal: null });
    expect(logText()).toBe('started --address ' + ADDR + ' --worker=rig7\nstopping\nreleased clocks\nstopped\n');
  }, 15000);

  // A restart within 30 s skips HiveOS's log rotation; the run that crashed is
  // the one worth keeping.
  test('appends to the log rather than replacing it', async () => {
    fakeCli();
    fs.writeFileSync(path.join(tmp, 'llmjob-earn.conf'), '--address ' + ADDR + '\n');
    await runAndStop();
    await runAndStop();
    expect(starts()).toBe(2);
    expect(logText().match(/^stopped$/gm)).toHaveLength(2);
  }, 15000);

  // A Quantus scan holds a libuv pool thread a card. Set by the CLI itself it
  // comes too late on some platforms, so h-run.sh sets it before the start.
  test('starts the CLI with a wide libuv pool, unless the rig chose a size', () => {
    fs.writeFileSync(path.join(pkg, 'llmjob-earn-cli-linux'), '#!/usr/bin/env bash\necho "pool=$UV_THREADPOOL_SIZE"\n', { mode: 0o755 });
    fs.writeFileSync(path.join(tmp, 'llmjob-earn.conf'), '--address ' + ADDR + '\n');
    expect(spawnSync('bash', [path.join(pkg, 'h-run.sh')], Object.assign({ env: env({}) }, SYNC)).status).toBe(0);
    expect(spawnSync('bash', [path.join(pkg, 'h-run.sh')], Object.assign({ env: env({ UV_THREADPOOL_SIZE: '8' }) }, SYNC)).status).toBe(0);
    expect(logText()).toBe('pool=32\npool=8\n');
  });

  test('no config file: says so and exits 1', () => {
    fakeCli();
    const r = spawnSync('bash', [path.join(pkg, 'h-run.sh')], Object.assign({ env: env({}) }, SYNC));
    expect(r.status).toBe(1);
    expect(r.stdout).toContain('Run miner restart');
    expect(logText()).toBe('');
  });
});

// ── h-config.sh: Pool URL ───────────────────────────────────────────────────
// HiveOS sets CUSTOM_URL to the flight sheet's Pool URL. h-config.sh passes it
// on as one word, and the CLI decides what it means.
suite('h-config.sh: Pool URL', () => {
  const BASE = '--address ' + ADDR;

  test('no Pool URL: the argument line is what it was', () => {
    for (const url of [undefined, '', '   ', '\n']) {
      const r = config(url === undefined ? { CUSTOM_TEMPLATE: ADDR } : { CUSTOM_TEMPLATE: ADDR, CUSTOM_URL: url });
      expect(r.status).toBe(0);
      expect(r.line).toBe(BASE + ' --stats-file ' + STATS_PATH);
      expect(r.parsed.settings).toMatchObject({ endpoint: null, poolUrl: null });
    }
  });

  // What our setup steps put there.
  test('the HeroMiners address is passed on, and the miner still picks the region', () => {
    const r = config({ CUSTOM_TEMPLATE: ADDR, CUSTOM_URL: 'us.pearl.herominers.com:1200' });
    expect(r.line).toBe(BASE + ' --hive-pool-url=us.pearl.herominers.com:1200 --stats-file ' + STATS_PATH);
    expect(r.parsed.errors).toEqual([]);
    expect(r.parsed.settings).toMatchObject({ endpoint: null, regionProvided: false });
    expect(r.parsed.settings.poolUrl.kind).toBe('herominers');
  });

  test('--region in Extra config still picks the HeroMiners region', () => {
    const r = config({ CUSTOM_TEMPLATE: ADDR, CUSTOM_URL: 'stratum+tcp://us.pearl.herominers.com:1200', CUSTOM_USER_CONFIG: '--region de' });
    expect(r.parsed.errors).toEqual([]);
    expect(r.parsed.settings).toMatchObject({ endpoint: null, region: 'de', regionProvided: true });
  });

  test('another pool is mined on, with or without a prefix or stray spaces', () => {
    for (const url of ['prl-us.kryptex.network:7048', 'stratum+tcp://prl-us.kryptex.network:7048',
      '  stratum+tcp://prl-us.kryptex.network:7048 \n']) {
      const r = config({ CUSTOM_TEMPLATE: ADDR, CUSTOM_URL: url });
      expect(r.parsed.errors).toEqual([]);
      expect(r.parsed.settings).toMatchObject({ endpoint: 'prl-us.kryptex.network:7048', endpointFrom: 'pool-url' });
    }
  });

  test('several URLs stay one word, and the first is used', () => {
    for (const url of ['a.example:1 b.example:2', 'stratum+tcp://a.example:1\nstratum+tcp://b.example:2', 'a.example:1\t \tb.example:2']) {
      const r = config({ CUSTOM_TEMPLATE: ADDR, CUSTOM_URL: url });
      expect(r.line.split(/\s+/).filter((w) => w.startsWith('--hive-pool-url='))).toHaveLength(1);
      expect(r.parsed.errors).toEqual([]);
      expect(r.parsed.settings).toMatchObject({ endpoint: 'a.example:1', endpointFrom: 'pool-url' });
      expect(r.parsed.settings.poolUrl.several).toBe(true);
    }
  });

  // h-run.sh expands * ? [ ] against the package folder, where h-*.sh matches.
  test('a Pool URL cannot split the line, glob, or stop the miner', () => {
    for (const url of ['h-*.sh:1 [a]?', '%URL%', 'prl-us.kryptex.network', '--mode llm', 'a b c d']) {
      const r = config({ CUSTOM_TEMPLATE: ADDR, CUSTOM_URL: url });
      expect(r.line).not.toMatch(/[*?[\]]/);
      expect(r.parsed.errors).toEqual([]);
      expect(r.parsed.settings).toMatchObject({ endpoint: null, mode: 'auto' });
    }
    expect(config({ CUSTOM_TEMPLATE: ADDR, CUSTOM_URL: 'h-*.sh:1' }).parsed.settings.poolUrl.kind).toBe('bad');
  });

  test('--pool in Extra config beats Pool URL', () => {
    const r = config({ CUSTOM_TEMPLATE: ADDR, CUSTOM_URL: 'prl-us.kryptex.network:7048', CUSTOM_USER_CONFIG: '--pool pool.example:3333' });
    expect(r.parsed.errors).toEqual([]);
    expect(r.parsed.settings).toMatchObject({ endpoint: 'pool.example:3333', endpointFrom: '--pool' });
  });

  // On a rig that mines Quantus the Pool URL is the Quantus pool. It was not
  // used at all, so Kryptex's Quantus pool there still mined on HeroMiners.
  test('a qz… wallet: Pool URL is the Quantus pool, and --quantus-pool in Extra config beats it', () => {
    let r = config({ CUSTOM_TEMPLATE: QTC, CUSTOM_URL: 'stratum+tcp://qtc-us.kryptex.network:7049' });
    expect(r.line).toBe('--quantus-address ' + QTC + ' --coin quantus --mode mining'
      + ' --hive-pool-url=stratum+tcp://qtc-us.kryptex.network:7049 --stats-file ' + STATS_PATH);
    expect(r.parsed.errors).toEqual([]);
    expect(r.parsed.settings).toMatchObject({
      coin: 'quantus', quantusEndpoint: 'qtc-us.kryptex.network:7049', quantusEndpointFrom: 'pool-url', endpoint: null,
    });
    r = config({ CUSTOM_TEMPLATE: QTC, CUSTOM_URL: 'qtc-us.kryptex.network:7049', CUSTOM_USER_CONFIG: '--quantus-pool pool.example:3333' });
    expect(r.parsed.errors).toEqual([]);
    expect(r.parsed.settings).toMatchObject({ quantusEndpoint: 'pool.example:3333', quantusEndpointFrom: '--quantus-pool' });
    // A prl1p… wallet with Quantus asked for in Extra config: the same.
    r = config({ CUSTOM_TEMPLATE: ADDR, CUSTOM_URL: 'qtc-us.kryptex.network:7049', CUSTOM_USER_CONFIG: '--coin quantus --quantus-address ' + QTC });
    expect(r.parsed.errors).toEqual([]);
    expect(r.parsed.settings).toMatchObject({ coin: 'quantus', quantusEndpoint: 'qtc-us.kryptex.network:7049', endpoint: null });
  });

  // The Pearl address from our setup steps, still there after the wallet became a qz… one.
  test('a qz… wallet: a HeroMiners address or a Pearl pool there leaves HeroMiners\' region to the miner', () => {
    for (const [url, kind] of [['us.quantus.herominers.com:1155', 'herominers'], ['us.pearl.herominers.com:1200', 'other-coin']]) {
      const r = config({ CUSTOM_TEMPLATE: QTC, CUSTOM_URL: url });
      expect(r.parsed.errors).toEqual([]);
      expect(r.parsed.settings).toMatchObject({ coin: 'quantus', quantusEndpoint: null, regionProvided: false });
      expect(r.parsed.settings.poolUrl.kind).toBe(kind);
    }
  });
});

// ── h-run.sh: updates ───────────────────────────────────────────────────────
// The CLI swaps a new package in and exits; HiveOS's loop then runs the new
// h-run.sh. A new version is on trial (.update-trial) with the old one waiting
// in llmjob-earn.prev, and h-run.sh puts the old one back when the new one ends
// with an error.

// A stand-in CLI that says whether it was told it runs under HiveOS, then exits
// with `code`.
function exitingCli(code) {
  fs.writeFileSync(path.join(pkg, 'llmjob-earn-cli-linux'),
    '#!/usr/bin/env bash\necho "hiveos=$LLMJOB_HIVEOS args=$*"\nexit ' + code + '\n', { mode: 0o755 });
}

suite('h-run.sh: updates', () => {
  const messagesFile = () => path.join(tmp, 'messages');
  const messages = () => (fs.existsSync(messagesFile()) ? fs.readFileSync(messagesFile(), 'utf8') : '');
  const runOnce = () => spawnSync('bash', [path.join(pkg, 'h-run.sh')], Object.assign({ env: env({}) }, SYNC));
  // The version before the update, marked so the tests can tell the two apart.
  const previous = () => {
    fs.cpSync(pkg, pkg + '.prev', { recursive: true });
    fs.writeFileSync(path.join(pkg + '.prev', 'old-version'), '0.6.9');
  };
  const onTrial = () => fs.writeFileSync(path.join(pkg, '.update-trial'), 'UPDATE_FROM=0.6.9\nUPDATE_TO=0.7.0\nUPDATE_AT=1\n');
  const rolledBack = () => fs.existsSync(path.join(pkg, 'old-version'));

  beforeEach(() => {
    fs.writeFileSync(path.join(tmp, 'llmjob-earn.conf'), '--address ' + ADDR + '\n');
    // HiveOS's message command, which posts to the dashboard.
    fs.writeFileSync(path.join(bin, 'message'), '#!/bin/sh\necho "$@" >> "' + messagesFile() + '"\n', { mode: 0o755 });
  });

  test('tells the CLI it runs under HiveOS, and exits with its exit code', () => {
    exitingCli(3);
    const r = runOnce();
    expect(r.status).toBe(3);
    expect(logText()).toBe('hiveos=1 args=--address ' + ADDR + '\n');
    expect(messages()).toBe('');
  });

  test('a version on trial that exits with an error is rolled back, and skipped for a day', () => {
    exitingCli(75);
    previous();
    onTrial();
    const before = Math.floor(Date.now() / 1000);
    const r = runOnce();
    expect(r.status).toBe(75);
    expect(rolledBack()).toBe(true);
    expect(fs.existsSync(path.join(pkg, '.update-trial'))).toBe(false);
    expect(fs.existsSync(pkg + '.prev')).toBe(false);
    expect(fs.existsSync(pkg + '.failed')).toBe(false);

    const skip = fs.readFileSync(path.join(pkg, '.update-skip'), 'utf8');
    const m = /^SKIP_VERSION=0\.7\.0\nSKIP_UNTIL=(\d+)\n$/.exec(skip);
    expect(m).not.toBeNull();
    expect(Number(m[1]) - before).toBeGreaterThanOrEqual(86400);
    expect(Number(m[1]) - before).toBeLessThan(86400 + 30);
    // What the old CLI reads to stay off this version.
    expect(require('../src/shared/hiveos').isSkipped(skip, '0.7.0', Date.now())).toBe(true);

    const text = 'LLMJob Earn v0.7.0 stopped with an error (exit code 75), so this rig went back to v0.6.9. '
      + 'It tries v0.7.0 again in a day.';
    expect(logText()).toContain(text + '\n');
    expect(messages()).toBe('warning ' + text + '\n');
  });

  test('the argument line HiveOS wrote while the new version ran goes back with the old one', () => {
    // The real manifest keeps the argument line inside the package.
    const inside = path.join(pkg, 'llmjob-earn.conf');
    const manifest = fs.readFileSync(path.join(pkg, 'h-manifest.conf'), 'utf8')
      .replace(/^CUSTOM_CONFIG_FILENAME=.*$/m, 'CUSTOM_CONFIG_FILENAME=' + inside);
    fs.writeFileSync(path.join(pkg, 'h-manifest.conf'), manifest);
    fs.writeFileSync(inside, '--address ' + ADDR + ' --worker=before\n');
    exitingCli(1);
    previous();
    fs.writeFileSync(inside, '--address ' + ADDR + ' --worker=after\n');
    onTrial();
    expect(runOnce().status).toBe(1);
    expect(rolledBack()).toBe(true);
    expect(fs.readFileSync(inside, 'utf8')).toBe('--address ' + ADDR + ' --worker=after\n');
  });

  // A version from before --hive-pool-url stops on it as an unknown option, and
  // HiveOS's loop would restart it for ever.
  test('a rollback to a version that does not know --hive-pool-url takes it off the argument line', () => {
    const inside = path.join(pkg, 'llmjob-earn.conf');
    const manifest = fs.readFileSync(path.join(pkg, 'h-manifest.conf'), 'utf8')
      .replace(/^CUSTOM_CONFIG_FILENAME=.*$/m, 'CUSTOM_CONFIG_FILENAME=' + inside);
    fs.writeFileSync(path.join(pkg, 'h-manifest.conf'), manifest);
    const line = (url) => '--address ' + ADDR + ' --mode mining' + url + ' --stats-file ' + STATS_PATH + ' --region de\n';
    const url = ' --hive-pool-url=stratum+tcp://a.example:1,b.example:2';

    // The old version knows the flag: the line goes back as it is.
    fs.writeFileSync(inside, line(''));
    exitingCli(1);
    previous();
    fs.writeFileSync(inside, line(url));
    onTrial();
    expect(runOnce().status).toBe(1);
    expect(rolledBack()).toBe(true);
    expect(fs.readFileSync(inside, 'utf8')).toBe(line(url));

    // The old version's h-config.sh has never heard of it.
    fs.rmSync(path.join(pkg, 'old-version'));
    fs.rmSync(path.join(pkg, '.update-skip'));
    exitingCli(1);
    previous();
    fs.writeFileSync(path.join(pkg + '.prev', 'h-config.sh'), '#!/usr/bin/env bash\n# an older version\n');
    fs.writeFileSync(inside, line(url));
    onTrial();
    expect(runOnce().status).toBe(1);
    expect(rolledBack()).toBe(true);
    expect(fs.readFileSync(inside, 'utf8')).toBe(line(''));
    expect(parseCliArgs(line('').trim().split(/\s+/)).errors).toEqual([]);
  });

  // HiveOS has no field for environment variables. A PEARL_NAME=value word in
  // Extra config is set in the CLI's environment instead of passed as a flag,
  // so a flight sheet can pick an Intel card's fold (PEARL_SYCL_FOLD).
  test('PEARL_ words of Extra config reach the CLI as environment, not arguments', () => {
    fs.writeFileSync(path.join(pkg, 'llmjob-earn-cli-linux'), '#!/usr/bin/env bash\n'
      + 'echo "fold=$PEARL_SYCL_FOLD seqp=$PEARL_SYCL_SEQP args=$*"\nexit 0\n', { mode: 0o755 });
    const r = config({
      CUSTOM_TEMPLATE: ADDR, CUSTOM_USER_CONFIG: '--mode mining PEARL_SYCL_FOLD=xmx8r PEARL_SYCL_SEQP=0 --region de',
    });
    expect(r.status).toBe(0);
    expect(runOnce().status).toBe(0);
    expect(logText()).toBe('fold=xmx8r seqp=0 args=--address ' + ADDR + ' --stats-file ' + STATS_PATH
      + ' --mode mining --region de\n');
  });

  // An old version's h-run.sh would pass them to its CLI, which stops on an
  // unknown option, and HiveOS's loop would restart it for ever.
  test('a rollback to a version that does not set PEARL_ words takes them off the argument line', () => {
    const inside = path.join(pkg, 'llmjob-earn.conf');
    const manifest = fs.readFileSync(path.join(pkg, 'h-manifest.conf'), 'utf8')
      .replace(/^CUSTOM_CONFIG_FILENAME=.*$/m, 'CUSTOM_CONFIG_FILENAME=' + inside);
    fs.writeFileSync(path.join(pkg, 'h-manifest.conf'), manifest);
    const line = (env) => '--address ' + ADDR + env + ' --region de\n';
    const envs = ' PEARL_SYCL_FOLD=xmx8r PEARL_SYCL_SEQP=0';
    // The old version knows them: the line goes back as it is.
    exitingCli(1);
    previous();
    fs.writeFileSync(inside, line(envs));
    onTrial();
    expect(runOnce().status).toBe(1);
    expect(rolledBack()).toBe(true);
    expect(fs.readFileSync(inside, 'utf8')).toBe(line(envs));
    // It does not.
    fs.rmSync(path.join(pkg, 'old-version'));
    fs.rmSync(path.join(pkg, '.update-skip'));
    exitingCli(1);
    previous();
    fs.writeFileSync(path.join(pkg + '.prev', 'h-run.sh'), '#!/usr/bin/env bash\n# an older version\n');
    fs.writeFileSync(inside, line(envs));
    onTrial();
    expect(runOnce().status).toBe(1);
    expect(rolledBack()).toBe(true);
    expect(fs.readFileSync(inside, 'utf8')).toBe(line(''));
  });

  test('a clean exit on trial is not rolled back', () => {
    exitingCli(0);
    previous();
    onTrial();
    expect(runOnce().status).toBe(0);
    expect(rolledBack()).toBe(false);
    expect(fs.existsSync(pkg + '.prev')).toBe(true);
    expect(messages()).toBe('');
  });

  test('an error with no trial, or no old version to go back to, is not rolled back', () => {
    exitingCli(1);
    previous();
    expect(runOnce().status).toBe(1);
    expect(rolledBack()).toBe(false);

    fs.rmSync(pkg + '.prev', { recursive: true });
    onTrial();
    expect(runOnce().status).toBe(1);
    expect(fs.existsSync(path.join(pkg, '.update-trial'))).toBe(true);
    expect(messages()).toBe('');
  });

  test('a rollback without HiveOS\'s message command still rolls back', () => {
    fs.rmSync(path.join(bin, 'message'));
    exitingCli(1);
    previous();
    onTrial();
    const r = spawnSync('bash', [path.join(pkg, 'h-run.sh')],
      Object.assign({ env: env({ PATH: bin + path.delimiter + '/usr/bin:/bin' }) }, SYNC));
    expect(r.status).toBe(1);
    expect(rolledBack()).toBe(true);
  });
});
