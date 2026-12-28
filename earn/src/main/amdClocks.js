'use strict';

// Lock and release an AMD card's memory clock while it mines, on Linux, through
// the amdgpu driver's files in sysfs. main/gpuClocks does the same for NVIDIA
// cards through nvidia-smi and says why a miner wants less memory clock;
// shared/memClock decides which cards try it.
//
// On a Radeon AI PRO R9700 at its 300 W limit the fold hardly reads DRAM, and
// memory held at 456 MHz, where the driver runs it at 1124 or 1258, left the
// watts for the cores: 2,382 MHz against 2,338, and +1.6 to +1.7% in
// hashrate.js. 96 MHz lost 13% and 772 MHz gained less (tuning/benchmark.md, 28
// December).
//
// A lock is two writes: `manual` to power_dpm_force_performance_level, then the
// number of the memory state to pp_dpm_mclk. `auto` to the first hands every
// clock back to the driver. The files are root's, so a process that is not root
// writes them through `sudo -n tee`, which never prompts: with no NOPASSWD rule
// it fails at once, and the card mines at the driver's clock. Nothing here
// throws; every call answers { ok, error }, as gpuClocks' do.
//
// A card its owner has set by hand (a level other than `auto`, as an overclock
// on HiveOS leaves) is not touched: `auto` would undo their settings. The one
// exception is a lock of our own that a killed run left behind. The driver's
// files can't tell the two apart, so each lock is written down first, one small
// file a card in the app's data folder: the clock, the process that holds it
// and the boot. A lock counts as left behind only when that process is gone.

const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');
const { TIMEOUT_MS, currentUid, reason } = require('./gpuClocks');
const { detectAmdBusIds } = require('./probe');
const { storeDir } = require('./nodeStore');

const LEVEL = 'power_dpm_force_performance_level';
const MCLK = 'pp_dpm_mclk';

// pp_dpm_mclk's lines, "1: 456Mhz *", as [{ state, mhz, current }].
function parseStates(text) {
  return [...String(text).matchAll(/^\s*(\d+):\s*(\d+)\s*MHz\s*(\*?)/gim)]
    .map((m) => ({ state: Number(m[1]), mhz: Number(m[2]), current: m[3] === '*' }));
}

// `deps` ({ fs, exec, getuid, busIds, root, dir, pid }) is for tests.
function createAmdClocks({
  fs: fsx = fs, exec = execFileSync, getuid = currentUid, busIds = detectAmdBusIds, root = '/sys/bus/pci/devices',
  dir = storeDir, pid = process.pid,
} = {}) {
  // The cards this process holds a lock on.
  const held = new Set();

  const fileOf = (index, name) => {
    const bus = busIds()[index];
    if (!bus) throw new Error('no amdgpu files for this card');
    return root + '/' + bus + '/' + name;
  };
  const read = (index, name) => String(fsx.readFileSync(fileOf(index, name), 'utf8')).trim();
  // argv and stdin, not a shell string: nothing here is ever a command line.
  const write = (index, name, value) => {
    const file = fileOf(index, name);
    if (getuid() === 0) fsx.writeFileSync(file, value);
    else exec('sudo', ['-n', 'tee', file], { input: value, timeout: TIMEOUT_MS, encoding: 'utf8', stdio: ['pipe', 'pipe', 'pipe'] });
  };
  const attempt = (work) => {
    try {
      work();
      return { ok: true, error: null };
    } catch (e) {
      return { ok: false, error: reason(e) };
    }
  };
  // The note of a lock: { mhz, pid, start, boot }. A process id is used again
  // after a while, so its start time goes with it.
  const noteOf = (index) => path.posix.join(dir(), 'amd-clock-' + busIds()[index].replace(/[:.]/g, '-') + '.json');
  const startOf = (id) => {
    try {
      return String(fsx.readFileSync('/proc/' + id + '/stat', 'utf8')).split(') ').pop().split(' ')[19];
    } catch (_) {
      return null;   // no such process
    }
  };
  const boot = () => String(fsx.readFileSync('/proc/sys/kernel/random/boot_id', 'utf8')).trim();
  const readNote = (index) => {
    try {
      return JSON.parse(fsx.readFileSync(noteOf(index), 'utf8'));
    } catch (_) {
      return null;
    }
  };
  const takeNote = (index, mhz) => {
    fsx.mkdirSync(dir(), { recursive: true });
    fsx.writeFileSync(noteOf(index), JSON.stringify({ mhz, pid, start: startOf(pid), boot: boot() }));
  };
  const dropNote = (index) => fsx.rmSync(noteOf(index), { force: true });

  // Whose clocks the card has: 'driver', 'ours', 'left' (a lock a killed run of
  // ours left), 'other' (one a running copy of the app holds) or 'owner'.
  const holder = (index) => {
    if (held.has(index)) return 'ours';
    const level = read(index, LEVEL);
    if (level === 'auto') return 'driver';
    const note = readNote(index);
    const locked = level === 'manual' && note && note.boot === boot()
      && parseStates(read(index, MCLK)).some((s) => s.current && s.mhz === note.mhz);
    if (!locked) return 'owner';
    return note.start && startOf(note.pid) === note.start ? 'other' : 'left';
  };
  const mustBeFree = (index) => {
    const who = holder(index);
    if (who === 'owner') throw new Error('its clocks are set by hand (' + LEVEL + ' is ' + read(index, LEVEL) + ')');
    if (who === 'other') throw new Error('another running copy of this app holds its memory clock');
  };
  const handBack = (index) => {
    write(index, LEVEL, 'auto');
    held.delete(index);
    dropNote(index);
  };

  return {
    // Hold card `index`'s memory at `mhz`, which has to be one of its states.
    lockMemoryClock: (index, mhz) => attempt(() => {
      mustBeFree(index);
      const states = parseStates(read(index, MCLK));
      const want = states.find((s) => s.mhz === mhz);
      if (!want) {
        throw new Error('it has no ' + mhz + ' MHz memory clock, only ' + (states.map((s) => s.mhz).join(', ') || 'unknown ones'));
      }
      takeNote(index, mhz);
      try {
        write(index, LEVEL, 'manual');
        write(index, MCLK, String(want.state));
      } catch (e) {
        // Half a lock is none: give the clocks back, and report the first error.
        attempt(() => handBack(index));
        throw e;
      }
      held.add(index);
    }),
    // Hand card `index`'s clocks back to the driver. Written even when they are
    // the driver's already: a trial asks this first to learn whether it may set
    // clocks at all.
    resetMemoryClock: (index) => attempt(() => {
      mustBeFree(index);
      handBack(index);
    }),
    // Take off every lock a killed run left, before a model loads (llmLaunch).
    // Every other card is left as it is and not written to, so a rig with no
    // rights asks for none, and a second copy of the app keeps its lock. One
    // card's failure does not stop the rest, and none stops the model: they are
    // returned, never thrown.
    releaseLeftLocks: () => {
      let cards = [];
      const listed = attempt(() => { cards = Object.keys(busIds()); });
      return [listed, ...cards.map((index) => attempt(() => { if (holder(index) === 'left') handBack(index); }))]
        .map((r) => r.error).filter(Boolean);
    },
    // What a failed call's log line says it needs, and how to release by hand.
    rights: 'root, or a sudoers NOPASSWD rule for this card\'s two clock files (README)',
    resetByHand: (index) => {
      try {
        return 'echo auto | sudo tee ' + fileOf(index, LEVEL);
      } catch (_) {
        return 'echo auto | sudo tee /sys/class/drm/card*/device/' + LEVEL;
      }
    },
  };
}

module.exports = { createAmdClocks, parseStates };
