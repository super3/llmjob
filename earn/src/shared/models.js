'use strict';

// Which model a node should serve, given the card it will serve from.
//
// Until now the fleet ran exactly one model and every node ran it. That works
// while the model is small enough for every card, and stops working the moment
// there is a model worth running that only a large card can hold: either every
// node is held to the small model, or small nodes are handed one they cannot
// load and crash-loop. Neither is acceptable, so the choice is made per node
// from the VRAM it actually has.
//
// The rule is deliberately the same all-or-nothing rule vram.js already applies
// to layers: a model is offered to a card only if the whole thing fits with the
// mining reserve set aside. There is no partial offload and no "mostly fits".

const { LLM } = require('./config');
const { requiredFreeMb } = require('./vram');

// Every model a node might serve, biggest first, with the small default last.
// LLM.tiers is optional so a config without it behaves exactly as before.
function allModels() {
  const tiers = Array.isArray(LLM.tiers) ? LLM.tiers : [];
  return [...tiers, LLM.model].filter(Boolean);
}

// The best model `freeMb` can host, or the fallback default when none of the
// larger tiers fit. Returns the same object shape everything downstream already
// expects from LLM.model, so callers need no special-casing.
//
// `freeMb == null` means VRAM could not be measured (no NVIDIA, no driver). That
// is NOT treated as "unlimited": an unmeasured card gets the default model,
// because the alternative is downloading 17 GB onto a machine that may not be
// able to run it. vram.js makes the same call for the same reason.
function pickModel(freeMb, reserveMb = 0, models = null) {
  const list = models || allModels();
  const fallback = list[list.length - 1] || null;
  const free = Number(freeMb);
  if (freeMb == null || !Number.isFinite(free)) return fallback;
  for (const m of list) {
    if (!m) continue;
    if (free >= requiredFreeMb(m, reserveMb)) return m;
  }
  return fallback;
}

// The context window to ask llama-server for, and the fallbacks to try if it
// refuses to start at that size. A model with no ladder gets a single-entry one
// so the caller never has to branch.
//
// The ladder exists because the VRAM cost of a very large context is the part we
// cannot predict from the weights: most of Qwen3.8's layers (a tier since
// removed) used linear attention whose state does not grow with context, so the
// true cost of 262144 was neither the linear extrapolation nor something we
// could read off the file size. Walking down beats guessing, and beats a node
// that restarts forever.
function ctxLadder(model) {
  const m = model || {};
  const ladder = Array.isArray(m.ctxLadder) ? m.ctxLadder.filter((n) => Number(n) > 0) : [];
  if (ladder.length) return [...ladder];
  const one = Number(m.ctxSize) || Number(LLM.ctxSize) || 0;
  return one > 0 ? [one] : [];
}

// Does this model need the vision projector? Used to decide whether there is a
// second file to download before the server can start.
function needsMmproj(model) {
  return !!(model && model.mmproj && model.mmproj.file && model.mmproj.url);
}

// What a first start downloads, in MB: the model's files (their sizes when the
// config has them, else its VRAM figure, which is larger) and the llama-server
// builds, the CUDA one with its archive about 1.5 GB. The HiveOS disk check
// (shared/llmGuard.preflight) leaves this plus a margin free.
const SERVER_DOWNLOAD_MB = 1536;
function downloadMb(model) {
  const m = model || {};
  const files = [m].concat(Array.isArray(m.parts) ? m.parts : []);
  const bytes = files.reduce((n, f) => n + (Number(f && f.bytes) || 0), 0);
  return (bytes > 0 ? Math.ceil(bytes / (1024 * 1024)) : Number(m.vramFullMb) || 0) + SERVER_DOWNLOAD_MB;
}

module.exports = { allModels, pickModel, ctxLadder, needsMmproj, downloadMb };
