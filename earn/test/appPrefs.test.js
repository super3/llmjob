'use strict';

const { DEFAULT_PREFS, IDLE_AFTER_SEC, IDLE_POLL_MS, normalizePrefs, idleAction } = require('../src/shared/appPrefs');

describe('normalizePrefs', () => {
  test('a fresh install closes to the tray, and starts nothing on its own', () => {
    expect(normalizePrefs(undefined)).toEqual({
      closeToTray: true, runAtStartup: false, mineWhenIdle: false, trayHintShown: false, lightTheme: true, alertHot: true, alertTempC: 80, alertStop: true, profitAfterPower: false, elecPrice: 0.12,
    });
    expect(normalizePrefs('nonsense')).toEqual(DEFAULT_PREFS);
  });

  test('keeps saved booleans, and falls back on anything else', () => {
    expect(normalizePrefs({ closeToTray: false, runAtStartup: 'yes', mineWhenIdle: true, extra: 1 })).toEqual({
      closeToTray: false, runAtStartup: false, mineWhenIdle: true, trayHintShown: false, lightTheme: true, alertHot: true, alertTempC: 80, alertStop: true, profitAfterPower: false, elecPrice: 0.12,
    });
  });

  test('keeps the alert temperature a whole number from 50 to 100 °C', () => {
    expect(normalizePrefs({ alertTempC: 72.4 }).alertTempC).toBe(72);
    expect(normalizePrefs({ alertTempC: '120' }).alertTempC).toBe(100);
    expect(normalizePrefs({ alertTempC: 10 }).alertTempC).toBe(50);
    expect(normalizePrefs({ alertTempC: 'hot' }).alertTempC).toBe(80);
    expect(normalizePrefs({ alertTempC: null }).alertTempC).toBe(80);
  });

  test('keeps the electricity price from 0 to 5 dollars per kWh, to a tenth of a cent', () => {
    expect(normalizePrefs({ elecPrice: '0.1555' }).elecPrice).toBe(0.156);
    expect(normalizePrefs({ elecPrice: -1 }).elecPrice).toBe(0);
    expect(normalizePrefs({ elecPrice: 9 }).elecPrice).toBe(5);
    expect(normalizePrefs({ elecPrice: true }).elecPrice).toBe(0.12);
  });

  test('the defaults cannot be changed by accident', () => {
    expect(Object.isFrozen(DEFAULT_PREFS)).toBe(true);
  });
});

describe('idleAction', () => {
  test('idle means five minutes without input, checked every two seconds', () => {
    expect(IDLE_AFTER_SEC).toBe(300);
    expect(IDLE_POLL_MS).toBe(2000);
  });

  test('pauses when someone is at the computer, and resumes when they leave', () => {
    expect(idleAction('active', false)).toBe('pause');
    expect(idleAction('idle', true)).toBe('resume');
    expect(idleAction('locked', true)).toBe('resume');
  });

  test('does nothing when nothing changed', () => {
    expect(idleAction('active', true)).toBeNull();
    expect(idleAction('idle', false)).toBeNull();
  });

  // Some Linux desktops cannot report idle time. Mining there beats never
  // starting.
  test('a system that cannot tell counts as idle', () => {
    expect(idleAction('unknown', true)).toBe('resume');
    expect(idleAction('unknown', false)).toBeNull();
  });
});
