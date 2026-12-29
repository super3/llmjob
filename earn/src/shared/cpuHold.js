'use strict';

// Hold CPU (Monero) mining while the local LLM answers a prompt.
//
// llama-server needs the CPU even with every layer on the card: it runs the
// sampler, the HTTP side and the GPU's command stream from host threads. With
// RandomX on most of the cores those threads wait their turn. On an R9700 box
// (12 vCPUs, Qwen4-35B-A3B, Vulkan) 8 Monero threads cut generation from
// ~111-121 to ~82 tok/s (pve1, 10 Dec 2026). This hands the CPU to the LLM for
// the length of each prompt, as promptPause does a card's GPU mining.
//
// The busy signal is LlmFleet's 'busy' event, one per llama-server instance
// (key: its card index). Any instance busy holds the CPU; it is let go
// `resumeAfterMs` after the last one goes idle, so a chat's next turn doesn't
// restart hashing in between. `maxHoldMs` is a safety net: a busy signal that
// never ends (a log line missed) can't keep the CPU idle for good.
//
// `hold()` and `release()` act on whatever CPU miner runs at the time, and
// return whether one did anything; only then is anything logged. `held()` is
// for a miner that starts during a prompt: it starts held.

function createCpuHold({
  hold, release, log = () => {}, resumeAfterMs, maxHoldMs,
  setTimer = setTimeout, clearTimer = clearTimeout,
}) {
  const busy = new Set();
  let isHeld = false;
  let shown = false;      // the hold stopped a running miner, so its end is logged too
  let resumeTimer = null;
  let capTimer = null;

  const unref = (t) => { if (t && typeof t.unref === 'function') t.unref(); return t; };
  const clear = (t) => { if (t) clearTimer(t); return null; };

  function letGo(why) {
    resumeTimer = clear(resumeTimer);
    capTimer = clear(capTimer);
    if (!isHeld) return;
    isHeld = false;
    if (release() && shown) log('cpu: mining again' + why);
    shown = false;
  }

  function setBusy(key, on) {
    if (on) busy.add(key); else busy.delete(key);
    if (busy.size) {
      resumeTimer = clear(resumeTimer);
      if (isHeld) return;
      isHeld = true;
      shown = !!hold();
      if (shown) log('cpu: paused while the local LLM answers a prompt');
      capTimer = unref(setTimer(() => {
        capTimer = null;
        busy.clear();
        letGo(' (the prompt ran over ' + Math.round(maxHoldMs / 60000) + ' min)');
      }, maxHoldMs));
      return;
    }
    if (isHeld && !resumeTimer) {
      resumeTimer = unref(setTimer(() => { resumeTimer = null; letGo(''); }, resumeAfterMs));
    }
  }

  // The LLM stopped, or the run ended: let go now.
  function reset() {
    busy.clear();
    letGo('');
  }

  return { setBusy, reset, held: () => isHeld };
}

module.exports = { createCpuHold };
