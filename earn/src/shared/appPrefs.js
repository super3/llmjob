'use strict';

// The desktop app's own behaviour, switched in Settings: what closing the window
// does, whether the app starts with the computer, and whether it mines only
// while nobody is using the computer. Pure, so the main process and its tests
// read them the same way.
//
// They live in their own file (preferences.json), not settings.json: every
// START rewrites settings.json from the renderer's mining fields, which would
// wipe these each time.

const DEFAULT_PREFS = Object.freeze({
  // Closing the window hides it to the tray and mining carries on. A miner that
  // stops when its window closes stops every time someone tidies their desktop.
  closeToTray: true,
  // Off until the user turns it on: a miner that starts itself with the
  // computer has to be something they chose.
  runAtStartup: false,
  mineWhenIdle: false,
  // The one-time "still running in the tray" notice has been shown. Not a
  // setting the user sees.
  trayHintShown: false,
  // The light look by default; the sun/moon button by the Settings gear
  // switches to the dark theme (theme.css) and back.
  lightTheme: true,
  // Alerts (Settings → Alerts): a notification when the GPU stays hotter than
  // alertTempC, and when mining stops or stalls without the user pressing STOP.
  alertHot: true,
  alertTempC: 80,
  alertStop: true,
  // The $/day on the mining card: earnings (false) or earnings minus the
  // electricity the GPU draws (true), at elecPrice dollars per kWh.
  profitAfterPower: false,
  elecPrice: 0.12,
});

// The temperature limit's range, in °C. Below 50 every card would alert at
// idle; above 100 the card has already throttled itself long before.
const ALERT_TEMP_MIN = 50;
const ALERT_TEMP_MAX = 100;

// Each number preference's range and how many decimals it keeps. Electricity
// is dollars per kWh: free (0) up to 5 dollars, to a tenth of a cent.
const NUMBER_PREFS = {
  alertTempC: { min: ALERT_TEMP_MIN, max: ALERT_TEMP_MAX, decimals: 0 },
  elecPrice: { min: 0, max: 5, decimals: 3 },
};

// The computer counts as idle after this long without keyboard or mouse input.
const IDLE_AFTER_SEC = 5 * 60;
// How often the idle watcher looks. Short, so mining stops within a couple of
// seconds of someone coming back.
const IDLE_POLL_MS = 2000;

// Every known preference from whatever was saved: a missing, mistyped or
// hand-edited value falls back to its default. All are booleans except the
// numbers in NUMBER_PREFS, each kept inside its range.
function normalizePrefs(raw) {
  const saved = raw && typeof raw === 'object' ? raw : {};
  const prefs = {};
  for (const key of Object.keys(DEFAULT_PREFS)) {
    if (typeof DEFAULT_PREFS[key] === 'number') {
      const r = NUMBER_PREFS[key];
      const k = Math.pow(10, r.decimals);
      const n = Math.round(Number(saved[key]) * k) / k;
      prefs[key] = Number.isFinite(n) && saved[key] !== null && saved[key] !== '' && typeof saved[key] !== 'boolean'
        ? Math.min(r.max, Math.max(r.min, n)) : DEFAULT_PREFS[key];
    } else {
      prefs[key] = typeof saved[key] === 'boolean' ? saved[key] : DEFAULT_PREFS[key];
    }
  }
  return prefs;
}

// What the idle watcher does next: 'pause', 'resume', or null for nothing.
// `idleState` is Electron's powerMonitor.getSystemIdleState(IDLE_AFTER_SEC):
// 'active', 'idle', 'locked' or 'unknown'. A locked screen is someone who
// walked away. 'unknown' is a system that cannot tell (some Linux desktops):
// mining there rather than never starting.
function idleAction(idleState, paused) {
  const away = idleState !== 'active';
  if (paused && away) return 'resume';
  if (!paused && !away) return 'pause';
  return null;
}

module.exports = { DEFAULT_PREFS, ALERT_TEMP_MIN, ALERT_TEMP_MAX, IDLE_AFTER_SEC, IDLE_POLL_MS, normalizePrefs, idleAction };
