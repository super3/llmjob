'use strict';

// amdClocks writes real clocks on a real card, so nothing here may reach the
// real sysfs, sudo or probe: every test hands it a card made of two files.
jest.mock('child_process', () => ({ execFileSync: jest.fn(), execFile: jest.fn() }));

const { createAmdClocks, parseStates } = require('../src/main/amdClocks');
const { TIMEOUT_MS } = require('../src/main/gpuClocks');

const DIR = '/sys/bus/pci/devices/0000:01:00.0/';
const LEVEL = DIR + 'power_dpm_force_performance_level';
const MCLK = DIR + 'pp_dpm_mclk';
const NOTE = '/data/amd-clock-0000-01-00-0.json';
const STATES = [96, 456, 772, 875, 1124, 1258];

// A card as the driver shows it. A write to pp_dpm_mclk moves the memory only
// under `manual`, and one the driver refuses throws, as EINVAL does.
function card({ level = 'auto', mhz = 1124, refuse = null } = {}) {
  const c = { level, mhz, writes: [], notes: {}, procs: { 100: '555' }, boot: 'b1' };
  c.read = (file) => {
    if (file.startsWith('/data/')) {
      if (file in c.notes) return c.notes[file];
      throw new Error('ENOENT');
    }
    if (file.endsWith('/boot_id')) return c.boot + '\n';
    if (file.startsWith('/proc/')) {
      const start = c.procs[file.split('/')[2]];
      if (!start) throw new Error('ENOENT');
      return '1 (a) b) S ' + '0 '.repeat(18) + start + ' 0';
    }
    if (file === LEVEL) return c.level + '\n';
    return STATES.map((s, i) => i + ': ' + s + 'Mhz ' + (s === c.mhz ? '*' : '')).join('\n') + '\n';
  };
  c.write = (file, value) => {
    if (file.startsWith('/data/')) { c.notes[file] = value; return; }
    c.writes.push([file.slice(DIR.length), value]);
    if (refuse && file.endsWith(refuse)) throw new Error('EINVAL: invalid argument, write');
    if (file === LEVEL) {
      c.level = value;
      if (value === 'auto') c.mhz = 1124;
    } else if (c.level === 'manual') c.mhz = STATES[Number(value)];
  };
  c.fs = { readFileSync: jest.fn(c.read), writeFileSync: jest.fn(c.write), mkdirSync: jest.fn(), rmSync: (f) => { delete c.notes[f]; } };
  return c;
}
const asRoot = (c, over) => createAmdClocks({
  fs: c.fs, getuid: () => 0, busIds: () => ({ 0: '0000:01:00.0' }), dir: () => '/data', pid: 100, ...over,
});

const OK = { ok: true, error: null };

test('reads the memory states and the one in use', () => {
  expect(parseStates('0: 96Mhz \n1: 456Mhz *\n')).toEqual([
    { state: 0, mhz: 96, current: false }, { state: 1, mhz: 456, current: true }]);
  expect(parseStates('')).toEqual([]);
});

test('a lock is manual, then the state that has the clock; a reset is auto', () => {
  const c = card();
  const clocks = asRoot(c);
  expect(clocks.lockMemoryClock(0, 456)).toEqual(OK);
  expect(c.mhz).toBe(456);
  expect(clocks.resetMemoryClock(0)).toEqual(OK);
  expect(c.level).toBe('auto');
  expect(c.writes).toEqual([
    ['power_dpm_force_performance_level', 'manual'], ['pp_dpm_mclk', '1'],
    ['power_dpm_force_performance_level', 'auto']]);
});

test('anyone but root goes through sudo -n tee, with the value on stdin', () => {
  const c = card();
  const exec = jest.fn((_cmd, args, opts) => c.write(args[2], opts.input));
  const clocks = asRoot(c, { exec, getuid: () => 1000 });
  expect(clocks.lockMemoryClock(0, 456)).toEqual(OK);
  expect(exec).toHaveBeenCalledWith('sudo', ['-n', 'tee', MCLK], expect.objectContaining({ input: '1', timeout: TIMEOUT_MS }));
  expect(c.fs.writeFileSync.mock.calls.map((x) => x[0])).toEqual([NOTE]);
});

test('no rights is an error in sudo\'s words, not a throw', () => {
  const exec = jest.fn(() => { throw Object.assign(new Error('failed'), { stderr: 'sudo: a password is required\n' }); });
  expect(asRoot(card(), { exec, getuid: () => 1000 }).resetMemoryClock(0))
    .toEqual({ ok: false, error: 'sudo: a password is required' });
});

test('a clock the card has no state for changes nothing', () => {
  const c = card();
  expect(asRoot(c).lockMemoryClock(0, 7001).error).toBe('it has no 7001 MHz memory clock, only 96, 456, 772, 875, 1124, 1258');
  const none = card();
  none.fs.readFileSync = (file) => (file === LEVEL ? 'auto' : '');
  expect(asRoot(none).lockMemoryClock(0, 456).error).toBe('it has no 456 MHz memory clock, only unknown ones');
  expect(c.writes.concat(none.writes)).toEqual([]);
});

test('a lock that stops half way gives the clocks back', () => {
  const c = card({ refuse: 'pp_dpm_mclk' });
  expect(asRoot(c).lockMemoryClock(0, 456)).toEqual({ ok: false, error: 'EINVAL: invalid argument, write' });
  expect(c.level).toBe('auto');
  expect(c.notes).toEqual({});
});

// `auto` would undo an owner's overclock, so a card set by hand is left alone.
test('a card whose clocks are set by hand is neither locked nor reset', () => {
  for (const over of [{ level: 'manual' }, { level: 'high', mhz: 456 }, { level: 'manual', mhz: 456 }]) {
    const c = card(over);
    const clocks = asRoot(c);
    expect(clocks.lockMemoryClock(0, 456).error).toMatch(/^its clocks are set by hand/);
    expect(clocks.resetMemoryClock(0).error).toMatch(/^its clocks are set by hand/);
    expect(c.writes).toEqual([]);
  }
});

// A run locks the card and is killed: its note stays, and its process is gone.
function killed(mhz = 456) {
  const c = card();
  asRoot(c).lockMemoryClock(0, mhz);
  c.procs = { 200: '777' };
  c.writes = [];
  return c;
}

test('a lock at any clock that a killed run left is taken off, by a trial or before a model loads', () => {
  for (const mhz of [456, 772]) {
    const c = killed(mhz);
    expect(asRoot(c, { pid: 200 }).resetMemoryClock(0)).toEqual(OK);
    const d = killed(mhz);
    expect(asRoot(d, { pid: 200 }).releaseLeftLocks()).toEqual([]);
    for (const x of [c, d]) expect([x.level, x.notes]).toEqual(['auto', {}]);
  }
  // And a new run takes it over, though its process id was used again.
  const c = killed();
  c.procs[100] = '999';
  expect(asRoot(c, { pid: 200 }).lockMemoryClock(0, 456)).toEqual(OK);
  expect(JSON.parse(c.notes[NOTE])).toEqual({ mhz: 456, pid: 200, start: '777', boot: 'b1' });
});

test('a lock another running copy of the app holds stays', () => {
  const c = card();
  asRoot(c).lockMemoryClock(0, 456);
  c.procs[200] = '777';
  const other = asRoot(c, { pid: 200 });
  expect(other.releaseLeftLocks()).toEqual([]);
  expect(other.resetMemoryClock(0).error).toBe('another running copy of this app holds its memory clock');
  expect(c.mhz).toBe(456);
});

test('an old note does not make the owner\'s settings ours', () => {
  const moved = killed();
  moved.mhz = 772;
  const rebooted = killed();
  rebooted.boot = 'b2';
  for (const c of [moved, rebooted]) {
    expect(asRoot(c, { pid: 200 }).releaseLeftLocks()).toEqual([]);
    expect(asRoot(c, { pid: 200 }).resetMemoryClock(0).error).toMatch(/set by hand/);
    expect(c.writes).toEqual([]);
  }
});

test('one card that fails does not keep the next one locked', () => {
  const c = killed();
  const clocks = asRoot(c, { pid: 200, busIds: () => ({ 0: '0000:09:00.0', 1: '0000:01:00.0' }) });
  const { readFileSync } = c.fs;
  c.fs.readFileSync = (file, enc) => { if (file.includes('0000:09')) throw new Error('EIO'); return readFileSync(file, enc); };
  expect(clocks.releaseLeftLocks()).toEqual(['EIO']);
  expect(c.level).toBe('auto');
});

test('a card list that cannot be read is returned as an error, so the model still loads', () => {
  const busIds = () => { throw new Error('no list'); };
  expect(asRoot(card(), { busIds }).releaseLeftLocks()).toEqual(['no list']);
});

test('a card with the driver\'s clocks is not written to before a model loads', () => {
  const c = card();
  expect(asRoot(c).releaseLeftLocks()).toEqual([]);
  expect(c.writes).toEqual([]);
});

test('a card the system does not list is an error, and says how to reset by hand', () => {
  const clocks = asRoot(card());
  expect(clocks.lockMemoryClock(3, 456)).toEqual({ ok: false, error: 'no amdgpu files for this card' });
  expect(clocks.resetByHand(0)).toBe('echo auto | sudo tee ' + LEVEL);
  expect(clocks.resetByHand(3)).toBe('echo auto | sudo tee /sys/class/drm/card*/device/power_dpm_force_performance_level');
  expect(clocks.rights).toMatch(/root/);
});

test('it is built with the real files and sudo when given none', () => {
  expect(Object.keys(createAmdClocks()).sort()).toEqual(['lockMemoryClock', 'releaseLeftLocks', 'resetByHand', 'resetMemoryClock', 'rights']);
});
