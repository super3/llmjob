'use strict';

// ── Alerts ───────────────────────────────────────────────────────────────────
// The app's two warnings (Settings → Alerts), as Windows notifications:
//
//   GPU too hot    the hottest mining card has stayed at or above the user's
//                  limit (alertTempC) for HOT_HOLD_MS. Once per spell: it
//                  re-arms when the card cools HOT_REARM_C below the limit, and
//                  never repeats within HOT_REPEAT_MS.
//   Mining stops   the engine failed or exited on its own, or the hashrate has
//                  read 0 for STALL_MS after it had been mining. A prompt to the
//                  local LLM pauses mining on purpose, so that time doesn't count.
//
// The stats ticker (once a second, only while mining) feeds onStats; the engine's
// failures feed onFault. A user's STOP stops the ticker and is not a fault, so
// it never alerts. `notify(title, body)` and `log(line)` are the main process's;
// `now` is for tests.

const HOT_HOLD_MS = 30 * 1000;
const HOT_REPEAT_MS = 15 * 60 * 1000;
const HOT_REARM_C = 3;
const STALL_MS = 3 * 60 * 1000;
const FAULT_REPEAT_MS = 5 * 60 * 1000;

function createAlerts({ notify, log, getPrefs, now = Date.now }) {
  let hotSince = null;
  let hotFired = false;
  let lastHotAt = -Infinity;
  let rateSeen = false;
  let zeroSince = null;
  let stallFired = false;
  let lastFaultAt = -Infinity;

  const prefs = () => getPrefs() || {};
  const say = (title, body) => {
    try { notify(title, body); } catch (e) { /* no notifications here: the log still has it */ }
    try { log(title + ': ' + body); } catch (e) { /* nothing to log to */ }
  };

  // A new START: what the last run saw says nothing about this one.
  function reset() {
    hotSince = null;
    hotFired = false;
    rateSeen = false;
    zeroSince = null;
    stallFired = false;
  }

  function onStats({ temp, total, llmPaused }) {
    const t = now();
    const p = prefs();
    const limit = Number(p.alertTempC) || 80;
    const deg = Math.round(Number(temp) || 0);

    if (p.alertHot !== false && deg > 0 && deg >= limit) {
      if (hotSince === null) hotSince = t;
      if (!hotFired && t - hotSince >= HOT_HOLD_MS && t - lastHotAt >= HOT_REPEAT_MS) {
        hotFired = true;
        lastHotAt = t;
        say('GPU running hot', 'Your GPU is at ' + deg + '°C, above your ' + limit
          + '°C alert. Check its fans and airflow.');
      }
    } else if (p.alertHot === false || deg < limit - HOT_REARM_C) {
      hotSince = null;
      hotFired = false;
    }

    if (Number(total) > 0) {
      rateSeen = true;
      zeroSince = null;
      stallFired = false;
    } else if (llmPaused) {
      zeroSince = null;
    } else if (rateSeen) {
      if (zeroSince === null) zeroSince = t;
      if (!stallFired && p.alertStop !== false && t - zeroSince >= STALL_MS) {
        stallFired = true;
        say('Mining stalled', 'The hashrate has read 0 for ' + Math.round(STALL_MS / 60000)
          + ' minutes. Open LLMJob Earn and check the logs.');
      }
    }
  }

  // The engine failed to start, or exited without being stopped.
  function onFault(message) {
    const t = now();
    if (prefs().alertStop === false || t - lastFaultAt < FAULT_REPEAT_MS) return;
    lastFaultAt = t;
    say('Mining stopped', String(message || 'The miner stopped on its own.'));
  }

  return { reset, onStats, onFault };
}

module.exports = { createAlerts, HOT_HOLD_MS, HOT_REPEAT_MS, HOT_REARM_C, STALL_MS, FAULT_REPEAT_MS };
