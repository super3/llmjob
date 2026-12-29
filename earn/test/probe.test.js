'use strict';

jest.mock('net');
jest.mock('child_process');
// postJson has its own tests (io.test.js); here only what is posted, where.
jest.mock('../src/main/io', () => ({ postJson: jest.fn() }));

const net = require('net');
const { execFile, spawn } = require('child_process');
const { postJson } = require('../src/main/io');
const { NETWORK } = require('../src/shared/config');
const { EventEmitter } = require('events');
const probe = require('../src/main/probe');

// A fake net.Socket that fires one lifecycle event after connect().
function fakeSocket(fire) {
  const h = {};
  return {
    setTimeout: jest.fn(),
    once(ev, cb) { h[ev] = cb; return this; },
    destroy: jest.fn(),
    connect: jest.fn(() => { process.nextTick(() => h[fire] && h[fire]()); }),
  };
}

// A fake net.Server for findFreePort: either binds ("listening") or fails.
function fakeServer(fail) {
  const h = {};
  return {
    once(ev, cb) { h[ev] = cb; return this; },
    close(cb) { if (cb) cb(); },
    listen() { process.nextTick(() => (fail ? h.error && h.error() : h.listening && h.listening())); },
  };
}

// execFile stub.
function execCb(err, stdout) {
  execFile.mockImplementation((_bin, _args, _opts, cb) => cb(err, stdout));
}

// A box with no /sys/class/drm, for the tests that are about nvidia-smi alone.
// Without it they read the real folder, and fail on a Linux box that has an AMD
// or an Intel Arc card: three did on the Arc rig, which listed its six A750s.
const NO_DRM = { fs: { readdirSync() { throw new Error('ENOENT'); } } };

beforeEach(() => {
  jest.clearAllMocks();
});

describe('pingEndpoint', () => {
  it('resolves a numeric latency on connect', async () => {
    net.Socket.mockImplementation(() => fakeSocket('connect'));
    const ms = await probe.pingEndpoint('host:5566', 1000);
    expect(typeof ms).toBe('number');
    expect(ms).toBeGreaterThanOrEqual(0);
  });

  it('resolves null on timeout (default timeout)', async () => {
    net.Socket.mockImplementation(() => fakeSocket('timeout'));
    expect(await probe.pingEndpoint('host:5566')).toBeNull();
  });

  it('resolves null on error', async () => {
    net.Socket.mockImplementation(() => fakeSocket('error'));
    expect(await probe.pingEndpoint('host:5566', 500)).toBeNull();
  });

  it('settles once even if multiple socket events fire', async () => {
    // connect then error: the second done() must be a no-op (settled guard).
    const h = {};
    const sock = {
      setTimeout: jest.fn(),
      once(ev, cb) { h[ev] = cb; return this; },
      destroy: jest.fn(),
      connect: jest.fn(() => process.nextTick(() => { h.connect(); h.error(); })),
    };
    net.Socket.mockImplementation(() => sock);
    const ms = await probe.pingEndpoint('host:5566', 100);
    expect(typeof ms).toBe('number');       // resolved from the first (connect)
    expect(sock.destroy).toHaveBeenCalledTimes(1);
  });
});

describe('detectRegion', () => {
  it('returns a region when endpoints respond', async () => {
    net.Socket.mockImplementation(() => fakeSocket('connect'));
    const region = await probe.detectRegion();
    expect(typeof region).toBe('string');
    expect(region.length).toBeGreaterThan(0);
  });

  it('falls back to the default when nothing is reachable', async () => {
    net.Socket.mockImplementation(() => fakeSocket('error'));
    expect(await probe.detectRegion()).toBe('us'); // DEFAULTS.region
  });
});

describe('detectVram', () => {
  it('sums used/total across GPU lines', async () => {
    execCb(null, '1024, 8192\n2048, 8192\n');
    expect(await probe.detectVram()).toEqual({ usedMb: 3072, totalMb: 16384 });
  });

  it('returns null on error', async () => {
    execCb(new Error('no smi'));
    expect(await probe.detectVram()).toBeNull();
  });

  it('returns null when nothing parses', async () => {
    execCb(null, 'garbage\n');
    expect(await probe.detectVram()).toBeNull();
  });
});

describe('detectGpusVram', () => {
  it('returns [] on error', async () => {
    execCb(new Error('x'));
    expect(await probe.detectGpusVram()).toEqual([]);
  });

  it('parses per-GPU rows', async () => {
    execCb(null, '0, RTX 4090, 1024, 24576\n');
    const rows = await probe.detectGpusVram();
    expect(rows).toHaveLength(1);
    expect(rows[0]).toMatchObject({ index: 0, usedMb: 1024, totalMb: 24576 });
  });
});

// The card list both shells mine on. One place, so the GUI and the CLI cannot
// drift apart on which cards mine — they had their own GPU detection once, and
// it took a shipped Linux build reporting no device at all to notice.
describe('detectMinerGpus', () => {
  it('lists every card nvidia-smi reports, in index order', async () => {
    execCb(null, '1, RTX 4070, 6694, 12282\n0, RTX PRO 4500, 4360, 32623\n');
    expect(await probe.detectMinerGpus({})).toEqual([
      { index: 0, name: 'RTX PRO 4500' },
      { index: 1, name: 'RTX 4070' },
    ]);
  });

  // No nvidia-smi: an empty list, which tells the caller to start one core and
  // let it choose its own card.
  it('is empty when nvidia-smi says nothing', async () => {
    execCb(new Error('no smi'));
    expect(await probe.detectMinerGpus({})).toEqual([]);
  });

  it('narrows to the card an operator pinned', async () => {
    execCb(null, '0, RTX PRO 4500, 4360, 32623\n1, RTX 4070, 6694, 12282\n');
    expect(await probe.detectMinerGpus({ PEARL_GPU_INDEX: '1' }))
      .toEqual([{ index: 1, name: 'RTX 4070' }]);
  });

  // Each shell passes its own choice (the CLI's --gpu-index, or PEARL_GPU_INDEX
  // as that shell read it), and that wins over the environment. Null means
  // every card.
  it('takes the caller\'s choice over PEARL_GPU_INDEX', async () => {
    execCb(null, '0, RTX 4090, 1024, 24576\n1, RTX 4090, 1024, 24576\n2, RTX 4090, 1024, 24576\n');
    expect(await probe.detectMinerGpus({ PEARL_GPU_INDEX: '1' }, [0, 2]))
      .toEqual([{ index: 0, name: 'RTX 4090' }, { index: 2, name: 'RTX 4090' }]);
    expect((await probe.detectMinerGpus({ PEARL_GPU_INDEX: '1' }, null)).map((g) => g.index))
      .toEqual([0, 1, 2]);
  });

  // Left out, the choice comes from the real environment.
  it('reads the real environment by default', async () => {
    execCb(null, '0, RTX 4090, 1024, 24576\n');
    expect(await probe.detectMinerGpus()).toEqual([{ index: 0, name: 'RTX 4090' }]);
  });
});

describe('detectGpuTemps', () => {
  it('maps card index to degrees', async () => {
    execCb(null, '0, 71\n1, 64\n');
    expect(await probe.detectGpuTemps()).toEqual({ 0: 71, 1: 64 });
  });

  it('returns {} on error, so a rig without nvidia-smi shows no temperature', async () => {
    execCb(new Error('no smi'));
    expect(await probe.detectGpuTemps()).toEqual({});
  });

  // A card with no sensor reports "N/A". Recording it as 0 would render as a
  // real reading of zero degrees.
  it('skips cards that do not report one', async () => {
    execCb(null, '0, [N/A]\n1, 64\n');
    expect(await probe.detectGpuTemps()).toEqual({ 1: 64 });
  });

  it('returns {} when nothing parses', async () => {
    execCb(null, 'garbage\n');
    expect(await probe.detectGpuTemps()).toEqual({});
  });
});

// What decides which build of the core loads (shared/coreVariant).
describe('detectCudaCards', () => {
  it('asks for index, compute capability and driver in one call', async () => {
    execCb(null, '0, 12.0, 610.57.04\n1, 8.9, 610.57.04\n');
    expect(await probe.detectCudaCards()).toEqual([
      { index: 0, major: 12, minor: 0, driverMajor: 610 },
      { index: 1, major: 8, minor: 9, driverMajor: 610 },
    ]);
    expect(execFile.mock.calls[0][1]).toEqual(
      ['--query-gpu=index,compute_cap,driver_version', '--format=csv,noheader']);
  });

  // No nvidia-smi, or a driver too old to know compute_cap: both mean the 12.8
  // build, which an empty list gives.
  it('is empty when nvidia-smi fails', async () => {
    execCb(new Error('Field "compute_cap" is not a valid field to query.'));
    expect(await probe.detectCudaCards()).toEqual([]);
  });
});

// Which PCI bus each card sits on, for the stats file HiveOS reads.
describe('detectPciBusIds', () => {
  it('asks nvidia-smi for each card index and bus id', async () => {
    execCb(null, '0, 00000000:01:00.0\n1, 00000000:02:00.0\n');
    expect(await probe.detectPciBusIds()).toEqual({ 0: '00000000:01:00.0', 1: '00000000:02:00.0' });
    expect(execFile.mock.calls[0][1]).toEqual(['--query-gpu=index,pci.bus_id', '--format=csv,noheader']);
  });

  it('is empty when nvidia-smi fails', async () => {
    execCb(new Error('nvidia-smi: not found'));
    expect(await probe.detectPciBusIds(NO_DRM)).toEqual({});
  });
});

// The system Mesa on Linux, for the old-Mesa advice on AMD rigs.
describe('readMesaVersion', () => {
  // Answer each package manager in turn: an Error, or its output.
  const answer = (...outs) => {
    execFile.mockImplementation((cmd, args, opts, cb) => {
      const o = outs.shift();
      if (o instanceof Error) cb(o); else cb(null, o);
    });
  };

  it('asks dpkg first', async () => {
    answer('1:25.0.7-2+deb13u1');
    expect(await probe.readMesaVersion()).toBe('25.0.7');
    expect(execFile.mock.calls.map((c) => c[0])).toEqual(['dpkg-query']);
    expect(execFile.mock.calls[0][1]).toEqual(['-W', '-f=${Version}', 'mesa-vulkan-drivers']);
    expect(execFile.mock.calls[0][2]).toEqual({ timeout: 5000, windowsHide: true });
  });

  it('then rpm, then pacman', async () => {
    answer(new Error('dpkg-query: not found'), 'package mesa-vulkan-drivers is not installed', 'vulkan-radeon 26.1.6-1');
    expect(await probe.readMesaVersion()).toBe('26.1.6');
    expect(execFile.mock.calls.map((c) => c[0])).toEqual(['dpkg-query', 'rpm', 'pacman']);
  });

  it('null when none of them knows', async () => {
    answer(new Error('a'), new Error('b'), new Error('c'));
    expect(await probe.readMesaVersion()).toBeNull();
  });
});

// llama-server's own card list, so the model goes on the card it was planned for.
describe('detectLlmDevices', () => {
  it('asks the installed llama-server, hidden, and reads its list', async () => {
    execCb(null, 'Available devices:\n  Vulkan0: NVIDIA GeForce RTX 4070 (11874 MiB, 11200 MiB free)\n'
      + '  Vulkan1: NVIDIA RTX PRO 4500 Blackwell (32111 MiB, 31500 MiB free)\n');
    expect(await probe.detectLlmDevices('/llm/llama-server')).toEqual([
      { device: 'Vulkan0', name: 'NVIDIA GeForce RTX 4070' },
      { device: 'Vulkan1', name: 'NVIDIA RTX PRO 4500 Blackwell' },
    ]);
    expect(execFile.mock.calls[0][0]).toBe('/llm/llama-server');
    expect(execFile.mock.calls[0][1]).toEqual(['--list-devices']);
    expect(execFile.mock.calls[0][2]).toMatchObject({ windowsHide: true });
    expect(execFile.mock.calls[0][2].env).toBeUndefined();
  });

  it('runs it with the environment given', async () => {
    execCb(null, 'Available devices:\n  Vulkan0: NVIDIA RTX A2000 12GB (12282 MiB, 11200 MiB free)\n');
    expect(await probe.detectLlmDevices('/llm/llama-server', null, { GGML_VK_VISIBLE_DEVICES: '1' }))
      .toEqual([{ device: 'Vulkan0', name: 'NVIDIA RTX A2000 12GB' }]);
    expect(execFile.mock.calls[0][2]).toMatchObject({ env: { GGML_VK_VISIBLE_DEVICES: '1' } });
  });

  it('is empty when it cannot run, or there is no binary', async () => {
    execCb(new Error('spawn ENOENT'));
    expect(await probe.detectLlmDevices('/llm/llama-server')).toEqual([]);
    execFile.mockClear();
    expect(await probe.detectLlmDevices(null)).toEqual([]);
    expect(execFile).not.toHaveBeenCalled();
  });

  const two = 'Available devices:\n  Vulkan0: NVIDIA GeForce RTX 4070 (11874 MiB, 11200 MiB free)\n'
    + '  Vulkan1: NVIDIA RTX PRO 4500 Blackwell (32111 MiB, 31500 MiB free)\n';

  it('adds each card\'s bus id on a rig of several, given the model', async () => {
    execCb(null, two);
    const child = fakeChild();
    spawn.mockImplementation(() => child);
    const p = probe.detectLlmDevices('/llm/llama-server', '/llm/m.gguf');
    await new Promise((r) => setImmediate(r));
    child.stdout.emit('data', 'x: using device Vulkan0 (NVIDIA GeForce RTX 4070) (0000:02:00.0) - 11200 MiB free\n'
      + 'x: using device Vulkan1 (NVIDIA RTX PRO 4500 Blackwell) (0000:01:00.0) - 31500 MiB free\nload: done\n');
    child.emit('exit', null);
    expect(await p).toEqual([
      { device: 'Vulkan0', name: 'NVIDIA GeForce RTX 4070', busId: '0000:02:00.0' },
      { device: 'Vulkan1', name: 'NVIDIA RTX PRO 4500 Blackwell', busId: '0000:01:00.0' },
    ]);
  });

  it('does not run the probe for one card, or without a model', async () => {
    execCb(null, 'Available devices:\n  Vulkan0: NVIDIA GeForce RTX 4090 (24138 MiB, 23370 MiB free)\n');
    expect(await probe.detectLlmDevices('/llm/llama-server', '/llm/m.gguf')).toHaveLength(1);
    execCb(null, two);
    expect(await probe.detectLlmDevices('/llm/llama-server')).toHaveLength(2);
    expect(spawn).not.toHaveBeenCalled();
  });

  it('leaves out a bus id the probe did not read', async () => {
    execCb(null, two);
    const child = fakeChild();
    spawn.mockImplementation(() => child);
    const p = probe.detectLlmDevices('/llm/llama-server', '/llm/m.gguf');
    await new Promise((r) => setImmediate(r));
    child.emit('exit', 1);
    expect(await p).toEqual([
      { device: 'Vulkan0', name: 'NVIDIA GeForce RTX 4070' },
      { device: 'Vulkan1', name: 'NVIDIA RTX PRO 4500 Blackwell' },
    ]);
  });
});

function fakeChild() {
  const c = new EventEmitter();
  c.stdout = new EventEmitter();
  c.stderr = new EventEmitter();
  c.kill = jest.fn();
  return c;
}

// --list-devices gives no bus ids, so a short llama-server run reads them.
describe('detectLlmBusIds', () => {
  it('runs a CPU-only load at -lv 4 on any free port, hidden', async () => {
    const child = fakeChild();
    spawn.mockImplementation(() => child);
    const p = probe.detectLlmBusIds('/llm/llama-server', '/llm/m.gguf');
    expect(spawn).toHaveBeenCalledWith('/llm/llama-server', ['--model', '/llm/m.gguf', '--n-gpu-layers', '0',
      '--split-mode', 'layer', '--fit', 'off', '-lv', '4', '--host', '127.0.0.1', '--port', '0'],
    { windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
    child.emit('exit', 0);
    expect(await p).toEqual({});
  });

  it('reads whole lines across chunks, and stops it once the device lines are out', async () => {
    const child = fakeChild();
    spawn.mockImplementation(() => child);
    const p = probe.detectLlmBusIds('/llm/llama-server', '/llm/m.gguf');
    child.stdout.emit('data', 'print_info: file size = 16 GiB\nx: using device Vulkan0 (A) (0000:02');
    child.stderr.emit('data', 'W something\n');
    child.stdout.emit('data', ':00.0) - 11200 MiB free\n\nx: using device Vulkan1 (B) (unknown id) - 900 MiB free\n');
    child.stdout.emit('data', 'x: using device Vulkan2 (C) (0000:03:00.0) - 31500 MiB free\n');
    expect(child.kill).not.toHaveBeenCalled();
    child.stdout.emit('data', 'load: 0 unused tokens\nload: more\n');
    expect(child.kill).toHaveBeenCalledTimes(1);
    child.emit('exit', null);
    expect(await p).toEqual({ Vulkan0: '0000:02:00.0', Vulkan2: '0000:03:00.0' });
  });

  it('gives up after 30 s, and carries on 5 s after a kill that never exits', async () => {
    jest.useFakeTimers();
    try {
      const child = fakeChild();
      spawn.mockImplementation(() => child);
      const p = probe.detectLlmBusIds('/llm/llama-server', '/llm/m.gguf');
      jest.advanceTimersByTime(29999);
      expect(child.kill).not.toHaveBeenCalled();
      jest.advanceTimersByTime(1);
      expect(child.kill).toHaveBeenCalledTimes(1);
      jest.advanceTimersByTime(5000);
      expect(await p).toEqual({});
    } finally {
      jest.useRealTimers();
    }
  });

  it('resolves empty when it cannot start', async () => {
    spawn.mockImplementation(() => { throw new Error('EINVAL'); });
    expect(await probe.detectLlmBusIds('/llm/llama-server', '/llm/m.gguf')).toEqual({});
    const child = fakeChild();
    spawn.mockImplementation(() => child);
    const p = probe.detectLlmBusIds('/llm/llama-server', '/llm/m.gguf');
    child.emit('error', new Error('spawn ENOENT'));
    expect(await p).toEqual({});
  });
});

describe('postMinerReport', () => {
  it('POSTs the payload to the configured report url and resolves', async () => {
    postJson.mockResolvedValue({ status: 200, data: null, raw: '' });
    await expect(probe.postMinerReport({ hello: 'world' })).resolves.toBeUndefined();
    expect(postJson).toHaveBeenCalledWith(NETWORK.reportUrl, { hello: 'world' }, 8000);
  });

  // An error, a timeout or a cut response all reject postJson. None of them
  // may reach mining.
  it('never rejects', async () => {
    postJson.mockRejectedValue(new Error('request timed out'));
    await expect(probe.postMinerReport({ a: 1 })).resolves.toBeUndefined();
  });
});

describe('findFreePort', () => {
  it('returns the first port that binds (default tries)', async () => {
    net.createServer.mockImplementation(() => fakeServer(false));
    expect(await probe.findFreePort('127.0.0.1', 8080)).toBe(8080);
  });

  it('walks forward and falls back to the start port when none bind', async () => {
    net.createServer.mockImplementation(() => fakeServer(true));
    expect(await probe.findFreePort('127.0.0.1', 8080, 3)).toBe(8080);
  });
});

describe('detectGpuInfo', () => {
  // Both shells used to carry their own copy of this and had drifted into
  // different detection METHODS — the GUI asked Windows' WMI and returned null
  // everywhere else, so the shipped Linux AppImage had no device name and never
  // applied the per-card difficulty. One implementation, nvidia-smi first.
  const withPlatform = (value, fn) => {
    const original = Object.getOwnPropertyDescriptor(process, 'platform');
    Object.defineProperty(process, 'platform', { value, configurable: true });
    return Promise.resolve(fn()).finally(() => Object.defineProperty(process, 'platform', original));
  };

  it('reads the card name and count from nvidia-smi', async () => {
    execCb(null, 'NVIDIA GeForce RTX 3070\nNVIDIA GeForce RTX 3070\n');
    expect(await probe.detectGpuInfo()).toEqual({ name: 'NVIDIA GeForce RTX 3070', count: 2 });
    expect(execFile).toHaveBeenCalledWith('nvidia-smi', expect.any(Array), { timeout: 5000 }, expect.any(Function));
  });

  // The regression that mattered: on Linux this used to be an unconditional null.
  it('works on Linux, where the old GUI copy always returned null', async () => {
    await withPlatform('linux', async () => {
      execCb(null, 'NVIDIA GeForce RTX 4090\n');
      expect(await probe.detectGpuInfo()).toEqual({ name: 'NVIDIA GeForce RTX 4090', count: 1 });
    });
  });

  it('gives up on a non-Windows box with no nvidia-smi', async () => {
    await withPlatform('linux', async () => {
      execCb(new Error('ENOENT'));
      expect(await probe.detectGpuInfo(NO_DRM)).toBeNull();
    });
  });

  it('falls back to WMI on Windows so a non-NVIDIA card still gets a name', async () => {
    await withPlatform('win32', async () => {
      execFile.mockImplementation((bin, _args, _opts, cb) => (bin === 'nvidia-smi'
        ? cb(new Error('not installed'))
        : cb(null, 'Intel(R) UHD Graphics\r\nAMD Radeon RX 7900 XTX\r\n')));
      expect(await probe.detectGpuInfo()).toEqual({
        name: 'AMD Radeon RX 7900 XTX', count: 1, amd: [{ name: 'AMD Radeon RX 7900 XTX', driverVersion: null }],
      });
      expect(execFile).toHaveBeenCalledWith('powershell.exe', expect.any(Array), { timeout: 5000 }, expect.any(Function));
    });
  });

  // nvidia-smi lists no AMD card, so the AMD cards Windows lists are what the
  // miner plans from. An APU's graphics beside them is not one. Each card's
  // driver version comes in the same query, for the AMD driver line.
  it('lists the discrete AMD cards from WMI, with their driver versions', async () => {
    await withPlatform('win32', async () => {
      execFile.mockImplementation((bin, _args, _opts, cb) => (bin === 'nvidia-smi'
        ? cb(new Error('not installed'))
        : cb(null, 'AMD Radeon(TM) Graphics|32.0.31007.5012\r\nAMD Radeon AI PRO R9700|32.0.31007.5012\r\n'
          + 'AMD Radeon AI PRO R9700|32.0.31007.5012\r\n')));
      const R9700 = { name: 'AMD Radeon AI PRO R9700', driverVersion: '32.0.31007.5012' };
      expect(await probe.detectGpuInfo()).toEqual({ name: 'AMD Radeon AI PRO R9700', count: 2, amd: [R9700, R9700] });
      // One query: names and driver versions together.
      const ps = execFile.mock.calls.filter((c) => c[0] === 'powershell.exe');
      expect(ps).toHaveLength(1);
      expect(ps[0][1][3]).toBe("Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name + '|' + $_.DriverVersion }");
    });
  });

  // An NVIDIA card Windows lists while nvidia-smi lists none: its driver is down,
  // and the core's error says so (main/pearlCore's nvidiaDriverDown).
  it('lists the NVIDIA cards WMI has when nvidia-smi has none', async () => {
    await withPlatform('win32', async () => {
      execFile.mockImplementation((bin, _args, _opts, cb) => (bin === 'nvidia-smi'
        ? cb(new Error('no devices'))
        : cb(null, 'NVIDIA GeForce RTX 4080 SUPER|32.0.15.8180\r\nMicrosoft Basic Display Adapter|10.0\r\n')));
      expect(await probe.detectGpuInfo()).toEqual({
        name: 'NVIDIA GeForce RTX 4080 SUPER', count: 1, amd: [],
        nvidia: [{ name: 'NVIDIA GeForce RTX 4080 SUPER', driverVersion: '32.0.15.8180' }],
      });
    });
  });

  it('returns null when the Windows fallback also fails', async () => {
    await withPlatform('win32', async () => {
      execFile.mockImplementation((_bin, _args, _opts, cb) => cb(new Error('nope')));
      expect(await probe.detectGpuInfo()).toBeNull();
    });
  });

  // macOS has neither nvidia-smi nor WMI, so before this it fell straight to
  // null and the device label read "GPU · auto-detect" — on the one platform
  // where that GPU is the only thing the app uses.
  const MAC_JSON = JSON.stringify({
    SPDisplaysDataType: [{ _name: 'Apple M3 Max', sppci_model: 'Apple M3 Max', sppci_cores: '40' }],
  });

  it('names the GPU on macOS via system_profiler', async () => {
    await withPlatform('darwin', async () => {
      execFile.mockImplementation((bin, _args, _opts, cb) => (bin === 'nvidia-smi'
        ? cb(new Error('ENOENT'))
        : cb(null, MAC_JSON)));
      expect(await probe.detectGpuInfo()).toEqual({ name: 'Apple M3 Max', count: 1 });
      expect(execFile).toHaveBeenCalledWith('system_profiler',
        ['SPDisplaysDataType', '-json'], { timeout: 10000 }, expect.any(Function));
    });
  });

  // If Apple reshapes that JSON, the CPU brand string still names the same SoC
  // on Apple silicon — the same answer by another route, not a guess.
  it('falls back to the CPU brand string when system_profiler cannot be parsed', async () => {
    await withPlatform('darwin', async () => {
      execFile.mockImplementation((bin, _args, _opts, cb) => {
        if (bin === 'nvidia-smi') return cb(new Error('ENOENT'));
        if (bin === 'system_profiler') return cb(null, 'not json at all');
        return cb(null, 'Apple M4 Pro\n');
      });
      expect(await probe.detectGpuInfo()).toEqual({ name: 'Apple M4 Pro', count: 1 });
      expect(execFile).toHaveBeenCalledWith('sysctl',
        ['-n', 'machdep.cpu.brand_string'], { timeout: 5000 }, expect.any(Function));
    });
  });

  it('falls back the same way when system_profiler itself fails', async () => {
    await withPlatform('darwin', async () => {
      execFile.mockImplementation((bin, _args, _opts, cb) => (bin === 'sysctl'
        ? cb(null, 'Apple M1\n')
        : cb(new Error('nope'))));
      expect(await probe.detectGpuInfo()).toEqual({ name: 'Apple M1', count: 1 });
    });
  });

  it('returns null on macOS when both probes fail', async () => {
    await withPlatform('darwin', async () => {
      execFile.mockImplementation((_bin, _args, _opts, cb) => cb(new Error('nope')));
      expect(await probe.detectGpuInfo()).toBeNull();
    });
  });

  it('returns null on macOS when sysctl answers with nothing usable', async () => {
    await withPlatform('darwin', async () => {
      execFile.mockImplementation((bin, _args, _opts, cb) => (bin === 'sysctl'
        ? cb(null, '   \n')
        : cb(new Error('nope'))));
      expect(await probe.detectGpuInfo()).toBeNull();
    });
  });

  it('returns null when WMI answers but names nothing usable', async () => {
    await withPlatform('win32', async () => {
      execFile.mockImplementation((bin, _args, _opts, cb) => (bin === 'nvidia-smi'
        ? cb(new Error('not installed'))
        : cb(null, '\r\n\r\n')));
      expect(await probe.detectGpuInfo()).toBeNull();
    });
  });

  // nvidia-smi can exit 0 yet print nothing useful; that must fall through to the
  // platform fallback rather than reporting a nameless GPU.
  it('falls through when nvidia-smi succeeds but names nothing', async () => {
    await withPlatform('linux', async () => {
      execCb(null, '\n\n');
      expect(await probe.detectGpuInfo(NO_DRM)).toBeNull();
    });
  });
});

describe('AMD cards from sysfs', () => {
  // A fake /sys/class/drm: files by path, and realpath for each card's device.
  const fakeFs = (files, real, entries) => ({
    readdirSync: jest.fn(() => {
      if (!entries) throw new Error('ENOENT');
      return entries;
    }),
    readFileSync: jest.fn((p) => {
      if (!(p in files)) throw new Error('ENOENT ' + p);
      return files[p];
    }),
    realpathSync: jest.fn((p) => {
      if (!(p in real)) throw new Error('ENOENT ' + p);
      return real[p];
    }),
  });
  const IDS = '1002  AMD\n\t7550  Navi 48 [Radeon RX 9070/9070 XT/9070 GRE]\n\t\t148c 2435  Reaper Radeon RX 9070 XT 16GB GDDR6\n';
  const card = (n, device, extra) => Object.assign({
    ['/d/card' + n + '/device/vendor']: '0x1002\n',
    ['/d/card' + n + '/device/device']: '0x' + device + '\n',
    ['/d/card' + n + '/device/subsystem_vendor']: '0x148c\n',
    ['/d/card' + n + '/device/subsystem_device']: '0x2435\n',
  }, extra || {});
  const files = {
    '/ids': IDS,
    ...card(1, '7550', {
      '/d/card1/device/mem_info_vram_total': String(16 * 2 ** 30),
      '/d/card1/device/mem_info_vram_used': String(512 * 2 ** 20),
    }),
    ...card(0, '7590'),
    ...card(2, '164e'),
    '/d/card3/device/vendor': '0x10de',
  };
  const real = { '/d/card1/device': '/sys/devices/pci0000:00/0000:01:00.0', '/d/card0/device': '/sys/devices/pci0000:00/0000:03:00.0' };
  const entries = ['card0', 'card0-DP-1', 'card1', 'card2', 'card3', 'renderD128'];
  const opts = { fs: fakeFs(files, real, entries), root: '/d', pciIds: ['/missing', '/ids', '/later'] };

  it('names each AMD card, in PCI bus order, with its VRAM', () => {
    expect(probe.detectAmdGpus(opts)).toEqual([
      { index: 0, name: 'AMD Radeon RX 9070 XT', usedMb: 512, totalMb: 16384 },
      { index: 1, name: 'AMD Radeon RX 9060/9060 XT', usedMb: 0, totalMb: 0 },
    ]);
  });

  // The LLM's cards: nvidia-smi's, else on Linux the AMD cards with a VRAM reading, marked amd.
  it('sizes the LLM on the AMD cards when nvidia-smi lists none, on Linux only', async () => {
    execCb(new Error('nvidia-smi not found'), '');
    await expect(probe.detectLlmGpus({ platform: 'linux', amd: opts })).resolves.toEqual([
      { index: 0, name: 'AMD Radeon RX 9070 XT', usedMb: 512, totalMb: 16384, amd: true },
    ]);
    await expect(probe.detectLlmGpus({ platform: 'darwin', amd: opts })).resolves.toEqual([]);
    execCb(null, '0, NVIDIA GeForce RTX 4090, 1000, 24564');
    const nv = await probe.detectLlmGpus({ platform: 'linux', amd: opts });
    expect(nv.map((c) => c.name)).toEqual(['NVIDIA GeForce RTX 4090']);
    execCb(new Error('nvidia-smi not found'), '');
    const here = await probe.detectLlmGpus();
    expect(Array.isArray(here)).toBe(true);
  });

  // Windows: the registry's 64-bit size, and the adapter counter's used figure on a one-card rig.
  it('reads an AMD card\'s VRAM from the Windows registry when nvidia-smi lists none', async () => {
    const GB = 2 ** 30;
    const out = ['card|Microsoft Basic Display Adapter|', 'card|AMD Radeon AI PRO R9700|' + 32 * GB,
      'card|Intel(R) UHD Graphics 770|' + GB, 'used|' + 512 * 2 ** 20, 'used|' + 3 * GB, 'used|', ''].join('\r\n');
    execFile.mockImplementation((bin, _args, _opts, cb) => (bin === 'powershell.exe' ? cb(null, out) : cb(new Error('no nvidia-smi'), '')));
    await expect(probe.detectLlmGpus({ platform: 'win32' })).resolves.toEqual([
      { index: 0, name: 'AMD Radeon AI PRO R9700', usedMb: 3072, totalMb: 32768, amd: true },
    ]);
    const ps = execFile.mock.calls.find((c) => c[0] === 'powershell.exe')[1].join(' ');
    expect(ps).toContain('HardwareInformation.qwMemorySize');
    expect(ps).toContain('{4d36e968-e325-11ce-bfc1-08002be10318}');
  });

  it('leaves used at 0 with two AMD cards, and is empty when PowerShell fails', async () => {
    const GB = 2 ** 30;
    expect(probe.parseWinAmdVram(['card|AMD Radeon RX 9070 XT|' + 16 * GB, 'card|AMD Radeon RX 9070 XT|' + 16 * GB,
      'used|' + GB, 'card|AMD Radeon RX 6600|0'].join('\n'))).toEqual([
      { index: 0, name: 'AMD Radeon RX 9070 XT', usedMb: 0, totalMb: 16384, amd: true },
      { index: 1, name: 'AMD Radeon RX 9070 XT', usedMb: 0, totalMb: 16384, amd: true },
    ]);
    expect(probe.parseWinAmdVram(['card|AMD Radeon RX 9070 XT|' + 16 * GB].join('\n'))[0].usedMb).toBe(0);
    expect(probe.parseWinAmdVram(null)).toEqual([]);
    execCb(new Error('powershell failed'), '');
    await expect(probe.detectLlmGpus({ platform: 'win32' })).resolves.toEqual([]);
  });

  it('keeps sysfs order when realpath fails, and is empty with no drm folder', () => {
    const noReal = { fs: fakeFs(files, {}, ['card1', 'card0']), root: '/d', pciIds: ['/ids'] };
    expect(probe.detectAmdGpus(noReal).map((c) => c.name)).toEqual(['AMD Radeon RX 9060/9060 XT', 'AMD Radeon RX 9070 XT']);
    expect(probe.detectAmdGpus({ fs: fakeFs({}, {}, null) })).toEqual([]);
  });

  it('looks for pci.ids in the usual places by default', () => {
    const own = { fs: fakeFs(files, real, ['card1']), root: '/d' };
    expect(probe.detectAmdGpus(own)[0].name).toBe('AMD Radeon RX 9070/9070 XT/9070 GRE');
  });

  it('reads the real system by default without throwing', () => {
    expect(Array.isArray(probe.detectAmdGpus())).toBe(true);
  });

  const withPlatform = (value, fn) => {
    const original = Object.getOwnPropertyDescriptor(process, 'platform');
    Object.defineProperty(process, 'platform', { value, configurable: true });
    return Promise.resolve(fn()).finally(() => Object.defineProperty(process, 'platform', original));
  };

  it('names the rig from its AMD card when Linux has no nvidia-smi', async () => {
    await withPlatform('linux', async () => {
      execCb(new Error('ENOENT'));
      expect(await probe.detectGpuInfo(opts)).toEqual({
        name: 'AMD Radeon RX 9070 XT', count: 2, amd: probe.detectAmdGpus(opts),
      });
      expect((await probe.detectGpuInfo(opts)).amd).toHaveLength(2);
      expect(await probe.detectGpuInfo({ fs: fakeFs({}, {}, null) })).toBeNull();
    });
  });

  // HiveOS matches each card to its temperature and fan by bus (h-stats.sh). An AMD rig has no
  // nvidia-smi, so the bus ids come from sysfs, by the AMD core's index.
  it('gives AMD cards\' bus ids on Linux when nvidia-smi lists none', async () => {
    execCb(new Error('ENOENT'));
    await withPlatform('linux', async () => {
      expect(await probe.detectPciBusIds(opts)).toEqual({ 0: '0000:01:00.0', 1: '0000:03:00.0' });
      // A card whose sysfs path didn't resolve to a PCI address gets none.
      expect(await probe.detectPciBusIds({ fs: fakeFs(files, {}, ['card1']), root: '/d', pciIds: ['/ids'] }))
        .toEqual({});
    });
    await withPlatform('win32', async () => {
      expect(await probe.detectPciBusIds(opts)).toEqual({});
    });
    execCb(null, '0, 00000000:01:00.0\n');
    await withPlatform('linux', async () => {
      expect(await probe.detectPciBusIds(opts)).toEqual({ 0: '00000000:01:00.0' });
    });
    expect(probe.detectAmdBusIds()).toEqual(expect.any(Object));
  });

  it('gives the board nvidia-smi\'s cards, else the AMD ones on Linux', async () => {
    execCb(null, '0, NVIDIA GeForce RTX 4090, 1000, 24564\n');
    expect((await probe.detectBoardGpus(opts))[0].name).toBe('NVIDIA GeForce RTX 4090');
    execCb(new Error('ENOENT'));
    await withPlatform('win32', async () => {
      expect(await probe.detectBoardGpus(opts)).toEqual([]);
    });
    await withPlatform('linux', async () => {
      expect((await probe.detectBoardGpus(opts)).map((c) => c.name))
        .toEqual(['AMD Radeon RX 9070 XT', 'AMD Radeon RX 9060/9060 XT']);
    });
  });
});
