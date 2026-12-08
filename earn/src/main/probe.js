'use strict';

// Host- and GPU-probing IO helpers shared by the Electron main process
// (main.js) and the headless CLI (earn-cli.js). Both shells previously kept
// byte-for-byte copies of these nvidia-smi / socket wrappers, so a fix to VRAM
// summing or region timing had to be made twice. Keeping them here means it
// lands in both. Thin wrappers over net/child_process and io.postJson —
// unit-tested by mocking those.

const fs = require('fs');
const net = require('net');
const { execFile, spawn } = require('child_process');

const { REGIONS, DEFAULTS, NETWORK } = require('../shared/config');
const { pickFastestRegion } = require('../shared/region');
const {
  parseGpuStats, pickGpu, countGpus, parseMacGpu, readGpuIndexEnv, planMinerGpus,
  parsePciBusIds, parsePciIds, amdCardName, parseVideoControllers, isDiscreteAmd,
  intelCardName, isDiscreteIntel,
} = require('../shared/gpu');
const { parseCudaCards } = require('../shared/coreVariant');
const { parseDeviceList, parseUsingDeviceLine } = require('../shared/llama');
const { postJson } = require('./io');
// Measure TCP connect latency (ms) to a "host:port" Stratum endpoint, or null
// if it can't be reached within the timeout. Never rejects.
function pingEndpoint(endpoint, timeoutMs) {
  return new Promise((resolve) => {
    const [host, portStr] = String(endpoint).split(':');
    const start = Date.now();
    const sock = new net.Socket();
    let settled = false;
    const done = (ms) => { if (!settled) { settled = true; sock.destroy(); resolve(ms); } };
    sock.setTimeout(timeoutMs || 2500);
    sock.once('connect', () => done(Date.now() - start));
    sock.once('timeout', () => done(null));
    sock.once('error', () => done(null));
    sock.connect(Number(portStr), host);
  });
}

// Auto-detect the lowest-latency pool region by pinging every region's endpoint
// in parallel; falls back to the default when nothing is reachable.
async function detectRegion() {
  const keys = Object.keys(REGIONS);
  const results = await Promise.all(keys.map((region) =>
    pingEndpoint(REGIONS[region].endpoint).then((ms) => ({ region, ms }))));
  return pickFastestRegion(results, DEFAULTS.region);
}

// One nvidia-smi query: `--query-gpu=<query>` as CSV with no header and, unless
// `units` is false, no units. Resolves its output, or null when nvidia-smi
// failed (not installed, no NVIDIA card, timed out after 5 s). Never rejects.
// Every probe below that asks nvidia-smi goes through here.
function runNvidiaSmi(query, units = true) {
  return new Promise((resolve) => {
    execFile('nvidia-smi',
      ['--query-gpu=' + query, units ? '--format=csv,noheader,nounits' : '--format=csv,noheader'],
      { timeout: 5000 },
      (err, stdout) => resolve(err ? null : stdout));
  });
}

// Live GPU VRAM (used/total, MB) via nvidia-smi — NVIDIA-only. Resolves
// { usedMb, totalMb } or null (no nvidia-smi / non-NVIDIA / parse failure). Sums
// across every GPU line so a multi-GPU rig reports the rig's total; both shells
// must agree on free-VRAM decisions. Never rejects.
function detectVram() {
  return runNvidiaSmi('memory.used,memory.total').then((stdout) => {
    if (stdout === null) return null;
    let usedMb = 0;
    let totalMb = 0;
    let any = false;
    for (const row of String(stdout).split(/\r?\n/)) {
      const parts = row.split(',').map((x) => parseInt(x, 10));
      if (parts.length >= 2 && Number.isFinite(parts[0]) && Number.isFinite(parts[1])) {
        usedMb += parts[0];
        totalMb += parts[1];
        any = true;
      }
    }
    return any ? { usedMb, totalMb } : null;
  });
}

// Per-card live VRAM (used/total, MB) via nvidia-smi — one entry per GPU so the
// network board reports each card's own headroom rather than the rig's sum.
// Resolves [{ index, name, usedMb, totalMb }] (empty on failure). Never rejects.
function detectGpusVram() {
  return runNvidiaSmi('index,name,memory.used,memory.total')
    .then((stdout) => (stdout === null ? [] : parseGpuStats(stdout)));
}

// Where Linux distributions put pci.ids (pciutils, hwdata).
const PCI_IDS_FILES = ['/usr/share/misc/pci.ids', '/usr/share/hwdata/pci.ids', '/usr/share/pci.ids'];

// AMD cards on Linux, from the amdgpu driver's sysfs files, in the same shape as
// detectGpusVram: [{ index, name, usedMb, totalMb }]. nvidia-smi knows none of
// them and ROCm calls an RX 9070 XT "AMD Radeon Graphics", so this is where an
// AMD rig's model and VRAM come from (shared/gpu.amdCardName has the naming).
// Cards are in PCI bus order, which is the order HIP numbers them in. Empty when
// there is no /sys/class/drm or no AMD card we name. `opts` ({ fs, root,
// pciIds }) is for tests. Never throws.
function detectAmdGpus(opts) {
  return amdCards(opts).map((c, index) => ({ index, name: c.name, usedMb: c.usedMb, totalMb: c.totalMb }));
}

// The AMD cards' PCI bus ids, { index: "0000:04:00.0" }, by detectAmdGpus's index. A card
// whose sysfs path couldn't be resolved to its PCI address has none. Never throws.
function detectAmdBusIds(opts) {
  return busIds(amdCards(opts));
}

// detectAmdGpus's cards with their sysfs bus, in PCI bus order.
function amdCards(opts) {
  return drmCards(opts, '1002', amdCardName);
}

// Intel Arc cards on Linux, from sysfs, in detectAmdGpus's shape and for its
// reason: nvidia-smi knows none of them (shared/gpu.intelCardName has the
// naming). The i915 and xe drivers publish no memory figures there, so usedMb
// and totalMb are 0, which the callers read as "not known". Never throws.
function detectIntelGpus(opts) {
  return intelCards(opts).map((c, index) => ({ index, name: c.name, usedMb: c.usedMb, totalMb: c.totalMb }));
}

// The Intel cards' PCI bus ids, as detectAmdBusIds gives the AMD cards'.
function detectIntelBusIds(opts) {
  return busIds(intelCards(opts));
}

function intelCards(opts) {
  return drmCards(opts, '8086', intelCardName);
}

// { index: bus } for the cards whose sysfs path resolved to a PCI address.
function busIds(cards) {
  const ids = {};
  cards.forEach((c, index) => {
    if (/^[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]$/i.test(c.bus)) ids[index] = c.bus;
  });
  return ids;
}

// The cards of one PCI vendor that `nameOf` names, with their sysfs bus and
// what the driver says of their memory, in PCI bus order.
function drmCards(opts, vendor, nameOf) {
  const o = opts || {};
  const fsx = o.fs || fs;
  const root = o.root || '/sys/class/drm';
  const read = (p) => {
    try { return String(fsx.readFileSync(p, 'utf8')).trim(); } catch (_) { return ''; }
  };
  let entries;
  try { entries = fsx.readdirSync(root); } catch (_) { return []; }
  let ids = '';
  for (const p of o.pciIds || PCI_IDS_FILES) if (!ids) ids = read(p);
  const found = [];
  for (const entry of entries) {
    if (!/^card\d+$/.test(entry)) continue;
    const dev = root + '/' + entry + '/device';
    const hex = (f) => read(dev + '/' + f).toLowerCase().replace(/^0x/, '');
    if (hex('vendor') !== vendor) continue;
    const device = hex('device');
    const name = nameOf(device, parsePciIds(ids, vendor, device, hex('subsystem_vendor'), hex('subsystem_device')));
    if (!name) continue;
    let bus = entry;
    try { bus = String(fsx.realpathSync(dev)).split('/').pop(); } catch (_) { /* keep the card's name */ }
    const mb = (f) => {
      const n = Number(read(dev + '/' + f) || NaN);
      return Number.isFinite(n) ? Math.round(n / 1048576) : 0;
    };
    found.push({ bus, name, usedMb: mb('mem_info_vram_used'), totalMb: mb('mem_info_vram_total') });
  }
  found.sort((a, b) => a.bus.localeCompare(b.bus));
  return found;
}

// The cards for the network board's rows: nvidia-smi's, or on Linux with none,
// the AMD cards, or with none of those the Intel Arc cards. Same shape as
// detectGpusVram. Never rejects.
async function detectBoardGpus(opts) {
  const cards = await detectGpusVram();
  if (cards.length || process.platform !== 'linux') return cards;
  const amd = detectAmdGpus(opts);
  return amd.length ? amd : detectIntelGpus(opts);
}

// The cards this rig mines on: one entry per card, [{ index, name }], in index
// order. Empty when nvidia-smi says nothing, which tells the caller to start a
// single core and let it choose its own card.
//
// Both shells ask this the same way so they cannot drift — the GUI and the CLI
// having their own GPU detection is what let the two disagree before (see
// detectGpuInfo below). `chosen` is the shell's choice of cards: a list, or null
// for every card. Both shells pass it, since each reads PEARL_GPU_INDEX itself
// to log what it did with it. Left out, PEARL_GPU_INDEX in `env` decides.
// Never rejects.
async function detectMinerGpus(env, chosen) {
  const cards = await detectGpusVram();
  const pick = chosen !== undefined ? chosen : readGpuIndexEnv(env || process.env).indices;
  return planMinerGpus(cards, pick);
}

// Per-card core temperature (°C) via nvidia-smi, as a map of card index →
// degrees. Resolves {} on any failure (no nvidia-smi, non-NVIDIA, unparseable),
// never rejects, so a rig without it simply shows no temperature rather than a
// wrong one.
//
// Our miner is the CUDA core rather than a scraped process, so unlike
// alpha-miner it has no NVML reading of its own to forward. This is where the
// number comes from instead. It is a spawn, so PearlEngine samples it on a slow
// timer rather than per status event — those fire on every share and every
// hashrate tick.
function detectGpuTemps() {
  return runNvidiaSmi('index,temperature.gpu').then((stdout) => {
    const out = {};
    if (stdout === null) return out;
    for (const row of String(stdout).split(/\r?\n/)) {
      const parts = row.split(',').map((x) => parseInt(x, 10));
      // A card that reports "N/A" parses to NaN; skip it rather than
      // recording a zero the UI would render as a real reading.
      if (parts.length >= 2 && Number.isFinite(parts[0]) && Number.isFinite(parts[1])) {
        out[parts[0]] = parts[1];
      }
    }
    return out;
  });
}

// Per-card board power (W) and fan speed (%) via nvidia-smi, as a map of card
// index → { power, fan }. Either is null when the card reports "[N/A]" (a
// laptop GPU has no fan of its own to read; some boards hide the power draw).
// Resolves {} on any failure and never rejects, like detectGpuTemps: a rig
// without nvidia-smi shows no reading rather than a wrong one. A spawn, so the
// caller samples it on a slow timer.
function detectGpuSensors() {
  return runNvidiaSmi('index,power.draw,fan.speed').then((stdout) => parseGpuSensors(stdout));
}

function parseGpuSensors(stdout) {
  const out = {};
  if (stdout == null) return out;
  const num = (x) => {
    const n = parseFloat(x);
    return Number.isFinite(n) && n >= 0 ? n : null;
  };
  for (const row of String(stdout).split(/\r?\n/)) {
    const parts = row.split(',').map((x) => x.trim());
    const index = parseInt(parts[0], 10);
    if (parts.length < 3 || !Number.isFinite(index)) continue;
    const power = num(parts[1]);
    const fan = num(parts[2]);
    if (power == null && fan == null) continue;
    out[index] = { power, fan };
  }
  return out;
}

// Each card's compute capability and the driver version, in one nvidia-smi
// call: what decides which build of the Pearl core this rig loads (see
// shared/coreVariant). Resolves [{ index, major, minor, driverMajor }], or []
// when nvidia-smi fails -- including a driver too old to know compute_cap,
// which is one that must stay on the 12.8 build anyway. Never rejects.
function detectCudaCards() {
  return runNvidiaSmi('index,compute_cap,driver_version', false)
    .then((stdout) => (stdout === null ? [] : parseCudaCards(stdout)));
}

// Each card's PCI bus id, as { index: '00000000:01:00.0' }, for the stats file
// HiveOS reads (see shared/gpu.parsePciBusIds). Resolves {} when nvidia-smi
// fails. Never rejects.
// On Linux with no NVIDIA card, the AMD cards' bus ids from sysfs, by the same index
// the AMD core numbers them with (detectAmdBusIds). Without them HiveOS's h-stats.sh
// couldn't match an AMD card to its temperature and fan, and showed 0 for both
// (7x RX 6700 XT, 9 November). `opts` is detectAmdGpus's, for tests.
function detectPciBusIds(opts) {
  return runNvidiaSmi('index,pci.bus_id', false).then((stdout) => {
    const ids = stdout === null ? {} : parsePciBusIds(stdout);
    if (Object.keys(ids).length || process.platform !== 'linux') return ids;
    // The Intel cards' when there is no AMD card, as detectGpuInfo lists them.
    const amd = detectAmdBusIds(opts);
    return detectAmdGpus(opts).length ? amd : detectIntelBusIds(opts);
  });
}

// The cards llama-server can load on, in its own order, as [{ device, name }]
// (see shared/llama.parseDeviceList). `binaryPath` is the installed
// llama-server. Asked before each start so the model can be put on the card it
// was planned for (llama.placeLlmPlan). The listing loads no model.
//
// With more than one card listed and `modelPath` given, each card also gets
// `busId`, its PCI bus id, from detectLlmBusIds. That tells cards of the same
// name apart, and tells prompt pause which card a prompt runs on. A card whose
// bus id could not be read has none. Resolves [] when llama-server can't be
// run. Never rejects.
//
// `env`, when given, is the environment llama-server runs with, so the CLI can
// see what it lists under GGML_VK_VISIBLE_DEVICES.
function detectLlmDevices(binaryPath, modelPath, env) {
  return new Promise((resolve) => {
    if (!binaryPath) return resolve([]);
    const opts = { timeout: 30000, windowsHide: true };
    if (env) opts.env = env;
    execFile(binaryPath, ['--list-devices'], opts,
      (err, stdout) => resolve(err ? [] : parseDeviceList(stdout)));
  }).then(async (list) => {
    if (list.length < 2 || !modelPath) return list;
    const ids = await detectLlmBusIds(binaryPath, modelPath);
    return list.map((d) => (ids[d.device] ? Object.assign({}, d, { busId: ids[d.device] }) : d));
  });
}

// Each card's PCI bus id as llama-server sees it, as { device: busId }.
//
// --list-devices prints none. b9902 prints them only while it loads a model,
// one "using device" line per card, and only at -lv 4
// (llama.parseUsingDeviceLine). That level is too chatty for a server that
// runs for hours: loading a model logged 231 lines instead of 10, and each
// prompt 35 instead of 10. So this runs a short one that reads the model's
// header and nothing more: CPU only (-ngl 0, --fit off), every card it would
// use (--split-mode layer), any free port (it binds before loading), killed at
// the first line after its device lines. On a 4090 box with the 27B model that
// took under a second. Resolves {} when it fails, after 30 s at most. Never
// rejects.
function detectLlmBusIds(binaryPath, modelPath) {
  return new Promise((resolve) => {
    const ids = {};
    let proc;
    try {
      proc = spawn(binaryPath, ['--model', modelPath, '--n-gpu-layers', '0', '--split-mode', 'layer',
        '--fit', 'off', '-lv', '4', '--host', '127.0.0.1', '--port', '0'],
      { windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
    } catch (e) {
      return resolve(ids);
    }
    let stopping = false;
    let grace = null;
    const done = () => { clearTimeout(timer); clearTimeout(grace); resolve(ids); };
    // Killed, it exits at once. If it never says so, carry on after 5 s.
    const stop = () => {
      if (stopping) return;
      stopping = true;
      proc.kill();
      grace = setTimeout(done, 5000);
    };
    const timer = setTimeout(stop, 30000);
    // Whole lines only, since a chunk can end mid-line. The device lines come
    // out together, so the next line on the same stream means they are all in.
    const read = (stream) => {
      let carry = '';
      let seen = false;
      stream.on('data', (chunk) => {
        const lines = (carry + chunk).split(/\r?\n/);
        carry = lines.pop();
        for (const line of lines) {
          if (/using device \S+/.test(line)) {
            seen = true;
            const e = parseUsingDeviceLine(line);
            if (e) ids[e.device] = e.busId;
          } else if (seen && line.trim()) {
            stop();
          }
        }
      });
    };
    read(proc.stdout);
    read(proc.stderr);
    proc.on('error', done);
    proc.on('exit', done);
  });
}

// Publish this miner's live status to the network board. Best effort: it never
// rejects, so a failed report cannot affect mining. It used to be its own HTTP
// client, which could hang on a cut response the same way postJson did.
function postMinerReport(payload) {
  return postJson(NETWORK.reportUrl, payload, 8000).then(() => {}, () => {});
}

// Find a port llama-server can actually bind, preferring `start` (8080), walking
// forward until a bind succeeds. On Windows a just-killed server's port can stay
// unavailable for 30s+, and other software may own 8080 outright; rather than
// fail on a fixed port, try the next few. Falls back to `start` if none is free.
function findFreePort(host, start, tries) {
  const attempt = (port, left) => new Promise((resolve) => {
    if (left <= 0) return resolve(start); // give up: fall back to the default
    const srv = net.createServer();
    srv.once('error', () => { srv.close(); resolve(attempt(port + 1, left - 1)); });
    srv.once('listening', () => srv.close(() => resolve(port)));
    srv.listen(port, host);
  });
  return attempt(start, tries || 10);
}

// The machine's GPU, as { name, count } — the representative card plus how many
// discrete GPUs the rig has. Resolves null when nothing can be identified.
//
// This is the last of the nvidia-smi wrappers to move here, and the reason it
// mattered: both shells had their own copy and they had diverged into DIFFERENT
// DETECTION METHODS. The GUI's copy asked Windows' Win32_VideoController via
// PowerShell and returned null on every other platform, so on the shipped Linux
// AppImage the device label was blank and the per-card difficulty lookup never
// ran — a Linux rig silently mined at the default difficulty. The CLI's copy
// used nvidia-smi and worked there. Now both get the union: nvidia-smi first
// (NVIDIA on any platform, which is what a mining rig runs), then WMI on Windows
// so a non-NVIDIA card still gets a name.
// The Mac's GPU as { name, count } — "Apple M3 Max" — or null. Never rejects.
//
// system_profiler is the canonical source (it is what About This Mac reads),
// and it is the only one that gets an Intel Mac's discrete card right. It is
// also slow and its JSON has been reshaped between macOS versions, so a failure
// falls back to the CPU brand string rather than giving up: on Apple silicon
// the SoC name IS the GPU name, so that fallback is the same answer by another
// route, not a guess. Only when both fail does the label stay unknown.
function detectMacGpuInfo() {
  return new Promise((resolve) => {
    execFile('system_profiler', ['SPDisplaysDataType', '-json'], { timeout: 10000 },
      (err, stdout) => {
        const info = err ? null : parseMacGpu(stdout);
        if (info) return resolve(info);
        execFile('sysctl', ['-n', 'machdep.cpu.brand_string'], { timeout: 5000 },
          (e2, out2) => {
            const name = e2 ? null : pickGpu([out2]);
            resolve(name ? { name, count: 1 } : null);
          });
      });
  });
}

// When nvidia-smi lists no card, the answer on Windows and Linux also has
// `amd`: the AMD cards the OS reports. On Windows that is
// [{ name, driverVersion }], on Linux detectAmdGpus' entries. nvidia-smi can't
// count them, so shared/gpu.planAmdGpus counts these. There is no `amd` when
// nvidia-smi answered, or on macOS.
//
// And `intel`, when that list of AMD cards is empty and the OS reports Intel
// Arc cards: the same entries for them (shared/gpu.isDiscreteIntel on Windows,
// detectIntelGpus on Linux). That is the rig the Intel core is tried on
// (shared/coreVariant), so a rig with an AMD card never has it.
function detectGpuInfo(opts) {
  return new Promise((resolve) => {
    runNvidiaSmi('name', false).then((stdout) => {
        if (stdout !== null) {
          const names = String(stdout).split(/\r?\n/);
          const name = pickGpu(names);
          if (name) return resolve({ name, count: countGpus(names) });
        }
        // No nvidia-smi (not installed, not on PATH, or no NVIDIA card).
        // macOS has no nvidia-smi and no WMI either, so it needs its own probe —
        // otherwise the Mac build, whose whole job is running the model on that
        // GPU, reports no device at all.
        if (process.platform === 'darwin') return resolve(detectMacGpuInfo());
        // Linux with no NVIDIA card: an AMD card, named from its PCI ids.
        if (process.platform !== 'win32') {
          const amd = detectAmdGpus(opts);
          if (amd.length) return resolve({ name: amd[0].name, count: amd.length, amd });
          const intel = detectIntelGpus(opts);
          return resolve(intel.length ? { name: intel[0].name, count: intel.length, amd, intel } : null);
        }
        // Each adapter's driver version rides on the same query, for the AMD
        // driver line at mining start (shared/amdDriver).
        execFile('powershell.exe',
          ['-NoProfile', '-NonInteractive', '-Command',
            "Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name + '|' + $_.DriverVersion }"],
          { timeout: 5000 },
          (e2, out2) => {
            if (e2) return resolve(null);
            const adapters = parseVideoControllers(out2);
            const names = adapters.map((a) => a.name);
            const name = pickGpu(names);
            const amd = adapters.filter((a) => isDiscreteAmd(a.name));
            const intel = amd.length ? [] : adapters.filter((a) => isDiscreteIntel(a.name));
            if (!name) return resolve(null);
            resolve(intel.length ? { name, count: countGpus(names), amd, intel } : { name, count: countGpus(names), amd });
          });
      });
  });
}

module.exports = {
  pingEndpoint,
  detectRegion,
  detectVram,
  detectGpusVram,
  detectAmdGpus,
  detectBoardGpus,
  detectMinerGpus,
  detectGpuTemps,
  detectGpuSensors,
  parseGpuSensors,
  detectCudaCards,
  detectPciBusIds,
  detectAmdBusIds,
  detectIntelGpus,
  detectIntelBusIds,
  detectLlmDevices,
  detectLlmBusIds,
  postMinerReport,
  findFreePort,
  detectGpuInfo,
};
