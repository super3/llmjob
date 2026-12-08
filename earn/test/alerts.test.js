'use strict';

const { createAlerts, HOT_HOLD_MS, HOT_REPEAT_MS, STALL_MS, FAULT_REPEAT_MS } = require('../src/main/alerts');

function setup(prefs) {
  let t = 1000;
  const notify = jest.fn();
  const log = jest.fn();
  const p = Object.assign({ alertHot: true, alertTempC: 80, alertStop: true }, prefs);
  const alerts = createAlerts({ notify, log, getPrefs: () => p, now: () => t });
  return { alerts, notify, log, prefs: p, advance: (ms) => { t += ms; } };
}

describe('GPU too hot', () => {
  it('alerts once the GPU has stayed at the limit for 30 seconds, and logs it', () => {
    const a = setup();
    a.alerts.onStats({ temp: 82, total: 100 });
    a.advance(HOT_HOLD_MS - 1000);
    a.alerts.onStats({ temp: 83, total: 100 });
    expect(a.notify).not.toHaveBeenCalled();
    a.advance(1000);
    a.alerts.onStats({ temp: 84, total: 100 });
    expect(a.notify).toHaveBeenCalledTimes(1);
    expect(a.notify.mock.calls[0][0]).toBe('GPU running hot');
    expect(a.notify.mock.calls[0][1]).toMatch(/84°C, above your 80°C alert/);
    expect(a.log.mock.calls[0][0]).toMatch(/^GPU running hot: /);
  });

  it('ignores a short spike', () => {
    const a = setup();
    a.alerts.onStats({ temp: 90, total: 100 });
    a.advance(10000);
    a.alerts.onStats({ temp: 70, total: 100 });
    a.advance(HOT_HOLD_MS);
    a.alerts.onStats({ temp: 90, total: 100 });
    expect(a.notify).not.toHaveBeenCalled();
  });

  it('says it once per hot spell, and not again within 15 minutes', () => {
    const a = setup();
    const hot = (ms) => { a.alerts.onStats({ temp: 85, total: 100 }); a.advance(ms); a.alerts.onStats({ temp: 85, total: 100 }); };
    hot(HOT_HOLD_MS);
    a.advance(60000);
    a.alerts.onStats({ temp: 85, total: 100 });
    expect(a.notify).toHaveBeenCalledTimes(1);
    // Cools off, then heats up again too soon: still quiet.
    a.alerts.onStats({ temp: 70, total: 100 });
    hot(HOT_HOLD_MS);
    expect(a.notify).toHaveBeenCalledTimes(1);
    // After the repeat window it can say so again.
    a.alerts.onStats({ temp: 70, total: 100 });
    a.advance(HOT_REPEAT_MS);
    hot(HOT_HOLD_MS);
    expect(a.notify).toHaveBeenCalledTimes(2);
  });

  it('follows the limit and the switch in Settings', () => {
    const off = setup({ alertHot: false });
    off.alerts.onStats({ temp: 95, total: 100 });
    off.advance(HOT_HOLD_MS);
    off.alerts.onStats({ temp: 95, total: 100 });
    expect(off.notify).not.toHaveBeenCalled();

    const high = setup({ alertTempC: 90 });
    high.alerts.onStats({ temp: 85, total: 100 });
    high.advance(HOT_HOLD_MS);
    high.alerts.onStats({ temp: 85, total: 100 });
    expect(high.notify).not.toHaveBeenCalled();
  });

  it('never alerts on a card with no temperature reading', () => {
    const a = setup({ alertTempC: 50 });
    a.alerts.onStats({ temp: 0, total: 100 });
    a.advance(HOT_HOLD_MS);
    a.alerts.onStats({ temp: 0, total: 100 });
    expect(a.notify).not.toHaveBeenCalled();
  });
});

describe('Mining stops', () => {
  it('alerts when the hashrate has read 0 for 3 minutes after mining', () => {
    const a = setup();
    a.alerts.onStats({ temp: 60, total: 120 });
    a.alerts.onStats({ temp: 60, total: 0 });
    a.advance(STALL_MS - 1000);
    a.alerts.onStats({ temp: 60, total: 0 });
    expect(a.notify).not.toHaveBeenCalled();
    a.advance(1000);
    a.alerts.onStats({ temp: 60, total: 0 });
    expect(a.notify).toHaveBeenCalledWith('Mining stalled', expect.stringMatching(/0 for 3 minutes/));
    a.advance(STALL_MS);
    a.alerts.onStats({ temp: 60, total: 0 });
    expect(a.notify).toHaveBeenCalledTimes(1);
  });

  it('waits for a first hashrate: starting up is not a stall', () => {
    const a = setup();
    a.alerts.onStats({ temp: 40, total: 0 });
    a.advance(STALL_MS * 2);
    a.alerts.onStats({ temp: 40, total: 0 });
    expect(a.notify).not.toHaveBeenCalled();
  });

  it('does not count time paused for a local LLM prompt', () => {
    const a = setup();
    a.alerts.onStats({ temp: 60, total: 120 });
    a.alerts.onStats({ temp: 60, total: 0, llmPaused: true });
    a.advance(STALL_MS * 2);
    a.alerts.onStats({ temp: 60, total: 0, llmPaused: true });
    a.alerts.onStats({ temp: 60, total: 0 });
    a.advance(STALL_MS - 1000);
    a.alerts.onStats({ temp: 60, total: 0 });
    expect(a.notify).not.toHaveBeenCalled();
  });

  it('a new START forgets the last run', () => {
    const a = setup();
    a.alerts.onStats({ temp: 60, total: 120 });
    a.alerts.reset();
    a.alerts.onStats({ temp: 60, total: 0 });
    a.advance(STALL_MS);
    a.alerts.onStats({ temp: 60, total: 0 });
    expect(a.notify).not.toHaveBeenCalled();
  });

  it('alerts on an engine fault, at most once in 5 minutes, unless switched off', () => {
    const a = setup();
    a.alerts.onFault('could not start mining: no card');
    a.alerts.onFault('could not start mining: no card');
    expect(a.notify).toHaveBeenCalledTimes(1);
    expect(a.notify).toHaveBeenCalledWith('Mining stopped', 'could not start mining: no card');
    a.advance(FAULT_REPEAT_MS);
    a.alerts.onFault('again');
    expect(a.notify).toHaveBeenCalledTimes(2);

    const off = setup({ alertStop: false });
    off.alerts.onFault('x');
    off.alerts.onStats({ temp: 60, total: 120 });
    off.alerts.onStats({ temp: 60, total: 0 });
    off.advance(STALL_MS);
    off.alerts.onStats({ temp: 60, total: 0 });
    expect(off.notify).not.toHaveBeenCalled();
  });

  it('a notifier that throws does not take the stats ticker down', () => {
    const notify = jest.fn(() => { throw new Error('no toast'); });
    const log = jest.fn();
    const alerts = createAlerts({ notify, log, getPrefs: () => ({}), now: () => 0 });
    expect(() => alerts.onFault('x')).not.toThrow();
    expect(log).toHaveBeenCalled();
  });
});
