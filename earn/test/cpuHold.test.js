'use strict';

const { createCpuHold } = require('../src/shared/cpuHold');

// Timers are captured, not run, so each test fires the one it means.
function setup({ hold = true, release = true } = {}) {
  const timers = [];
  const logs = [];
  const h = {
    hold: jest.fn(() => hold),
    release: jest.fn(() => release),
  };
  const ch = createCpuHold({
    hold: h.hold,
    release: h.release,
    log: (line) => logs.push(line),
    resumeAfterMs: 10000,
    maxHoldMs: 600000,
    setTimer: (fn, ms) => { const t = { fn, ms, cleared: false, unref: jest.fn() }; timers.push(t); return t; },
    clearTimer: (t) => { t.cleared = true; },
  });
  const live = (ms) => timers.filter((t) => t.ms === ms && !t.cleared);
  return { ch, h, logs, timers, live };
}

describe('createCpuHold', () => {
  test('holds the CPU for a prompt and lets go a little after it ends', () => {
    const { ch, h, logs, live } = setup();
    ch.setBusy(0, true);
    expect(h.hold).toHaveBeenCalledTimes(1);
    expect(ch.held()).toBe(true);
    expect(logs).toEqual(['cpu: paused while the local LLM answers a prompt']);
    ch.setBusy(0, false);
    expect(h.release).not.toHaveBeenCalled();
    const [t] = live(10000);
    expect(t.unref).toHaveBeenCalled();
    t.fn();
    expect(h.release).toHaveBeenCalledTimes(1);
    expect(ch.held()).toBe(false);
    expect(logs[1]).toBe('cpu: mining again');
    expect(live(600000)).toEqual([]);
  });

  test('a prompt that starts before the wait is over keeps the hold', () => {
    const { ch, h, live } = setup();
    ch.setBusy(0, true);
    ch.setBusy(0, false);
    const [t] = live(10000);
    ch.setBusy(0, true);
    expect(t.cleared).toBe(true);
    expect(h.hold).toHaveBeenCalledTimes(1);
    expect(h.release).not.toHaveBeenCalled();
  });

  test('held while any card is busy', () => {
    const { ch, live } = setup();
    ch.setBusy(0, true);
    ch.setBusy(1, true);
    ch.setBusy(0, false);
    expect(live(10000)).toEqual([]);
    ch.setBusy(1, false);
    expect(live(10000)).toHaveLength(1);
    // A second idle signal does not queue another wait.
    ch.setBusy(1, false);
    expect(live(10000)).toHaveLength(1);
  });

  test('an idle signal with nothing held does nothing', () => {
    const { ch, h, timers } = setup();
    ch.setBusy(0, false);
    expect(timers).toEqual([]);
    expect(h.release).not.toHaveBeenCalled();
  });

  test('a prompt that runs too long lets the CPU go', () => {
    const { ch, h, logs, live } = setup();
    ch.setBusy(0, true);
    live(600000)[0].fn();
    expect(h.release).toHaveBeenCalledTimes(1);
    expect(ch.held()).toBe(false);
    expect(logs[1]).toBe('cpu: mining again (the prompt ran over 10 min)');
    // The busy card is forgotten: its idle signal later does nothing.
    ch.setBusy(0, false);
    expect(live(10000)).toEqual([]);
  });

  test('reset lets go at once', () => {
    const { ch, h, live } = setup();
    ch.setBusy(0, true);
    ch.setBusy(0, false);
    ch.reset();
    expect(h.release).toHaveBeenCalledTimes(1);
    expect(live(10000)).toEqual([]);
    expect(ch.held()).toBe(false);
    ch.reset();
    expect(h.release).toHaveBeenCalledTimes(1);
  });

  test('with no CPU miner running, it holds quietly and says nothing', () => {
    const { ch, logs, live } = setup({ hold: false, release: false });
    ch.setBusy(0, true);
    expect(ch.held()).toBe(true);
    ch.setBusy(0, false);
    live(10000)[0].fn();
    expect(logs).toEqual([]);
  });

  test('a miner held quietly says nothing when let go', () => {
    const { ch, logs, live } = setup({ hold: false, release: true });
    ch.setBusy(0, true);
    ch.setBusy(0, false);
    live(10000)[0].fn();
    expect(logs).toEqual([]);
  });

  test('defaults to the real timers and no log', () => {
    jest.useFakeTimers();
    try {
      const hold = jest.fn(() => true);
      const release = jest.fn(() => true);
      const ch = createCpuHold({ hold, release, resumeAfterMs: 5, maxHoldMs: 1000 });
      ch.setBusy(undefined, true);
      ch.setBusy(undefined, false);
      jest.advanceTimersByTime(5);
      expect(release).toHaveBeenCalledTimes(1);
    } finally {
      jest.useRealTimers();
    }
  });

  test('a timer without unref is fine', () => {
    const release = jest.fn(() => true);
    const timers = [];
    const ch = createCpuHold({
      hold: () => true, release, resumeAfterMs: 1, maxHoldMs: 2,
      setTimer: (fn, ms) => { const t = { fn, ms }; timers.push(t); return t; }, clearTimer: () => {},
    });
    ch.setBusy(0, true);
    ch.setBusy(0, false);
    timers.find((t) => t.ms === 1).fn();
    expect(release).toHaveBeenCalled();
  });
});
