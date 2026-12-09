'use strict';

// How often the app may start itself again for a card whose CUDA state is lost (PearlMiner._stuckFault).
// A card that faults again soon after every new start is not having a one-off fault, and a restart a
// minute would only hide that, so after this many in an hour the card is left to its restarts and the
// log says why.
const FAULT_RELAUNCH_LIMIT = 3;
const FAULT_RELAUNCH_WINDOW_MS = 60 * 60 * 1000;

// `times` is the saved list of earlier starts (ms). Returns the list to save with `now` added, or null
// when there have been FAULT_RELAUNCH_LIMIT already within the window. Anything that isn't a time is
// dropped, so a damaged file allows a start rather than blocking every one.
function nextRelaunches(times, now) {
  const recent = (Array.isArray(times) ? times : [])
    .filter((t) => typeof t === 'number' && t <= now && now - t < FAULT_RELAUNCH_WINDOW_MS);
  return recent.length >= FAULT_RELAUNCH_LIMIT ? null : recent.concat(now);
}

// An error that says the whole process has lost the GPU, not just one card's core. After a GPU fault ROCm
// refuses every later HIP call in the process (native/amd pearl_host_hip.cpp), so opening a card again, or
// pressing START again, fails with this until the process is new. On Jesster's RX 9070 XT (9 Dec) a driver
// reset during an LLM job left Pearl at 0 for good while the LLM, a separate process, came back by itself.
const PROCESS_LOST = /stopped working in this process/;
function processLost(message) {
  return PROCESS_LOST.test(String(message || ''));
}

module.exports = { FAULT_RELAUNCH_LIMIT, FAULT_RELAUNCH_WINDOW_MS, nextRelaunches, processLost };
