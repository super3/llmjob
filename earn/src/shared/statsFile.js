'use strict';

// Payload written to the CLI's --stats-file path so external consumers — the
// HiveOS custom-miner h-stats.sh hook in particular — can read live telemetry
// without parsing miner logs. Pure so it's unit-testable; the CLI wires the
// timer and the atomic write around it.
//
// Units: `ths` and each card's `hashrate` in `gpus` are in TH/s (the snapshot's
// native unit). Consumers convert. HiveOS's h-stats.sh multiplies by 1e9 and
// sends kH/s for both `khs` and each card's `hs`, with hs_units "khs". Keep hs
// in kH/s: HiveOS range-checks it as kH/s whatever hs_units says.
function statsFilePayload(snap, meta) {
  const s = snap || {};
  const m = meta || {};
  const ths = Number(s.total);
  return {
    ver: String(m.version || ''),
    algo: 'pearlhash',
    ths: Number.isFinite(ths) && ths >= 0 ? ths : 0,
    accepted: Number(s.accepted) || 0,
    rejected: Number(s.rejected) || 0,
    uptimeSec: Number(s.uptimeSec) || 0,
    gpu: s.gpu || null,
    updatedMs: Number(m.nowMs) || 0,
    // ── additive ────────────────────────────────────────────────────────────
    // Everything above keeps its exact name and unit: HiveOS's h-stats.sh reads
    // those keys by name with jq, so adding beside them cannot break it.
    // `schema` exists so a consumer can tell an old writer from a new one
    // without inferring it from which keys happen to be present.
    schema: 1,
    // What the node is DOING, which the counters above cannot express.
    mode: m.mode || null,
    gate: m.gate || null,           // MINING | SERVING | SWITCHING->* | null
    mining: !!m.mining,
    // null rather than 0 -- "never" and "at the epoch" are different, and a
    // consumer showing "56 years ago" is worse than one showing nothing.
    lastShareMs: s.lastShareMs == null ? null : Number(s.lastShareMs),
    model: modelOf(m.llm),
    // Why the local LLM is off for this run, in words, or null while it runs or
    // may still start: { reason, message }, such as weak-cpu and "only 2 CPU
    // threads for 6 GPUs". The board gets only a short code.
    llmOff: m.llmOff ? { reason: String(m.llmOff.reason), message: String(m.llmOff.message) } : null,
    tps: {
      // Two different measurements, not two samples of one. They routinely
      // differ by an order of magnitude.
      gen: Number(m.llm && m.llm.tps) || 0,
      prefill: Number(m.llm && m.llm.promptTps) || 0,
    },
    // One row per mining card. Each also gets its PCI bus id (`pciBusId`,
    // nvidia-smi's "00000000:01:00.0", or null when unknown) from
    // meta.pciBusIds, keyed by the card's index. HiveOS's h-stats.sh sends it as
    // bus_numbers, which is how the dashboard puts each card's hashrate on that
    // card's row instead of matching by position.
    gpus: Array.isArray(s.gpus) ? s.gpus.map((g) => withBusId(g, m.pciBusIds)) : [],
    // The CPU miner (Monero), or null when it isn't on. `hs` is in H/s, not
    // TH/s like everything above. h-stats.sh sends it to HiveOS as the rig's
    // second algorithm.
    xmr: xmrOf(m.xmr),
    // "Rented: running a container · 42m left" while a rented container runs on
    // a card (issue #318), else null. h-stats.sh adds it to the version HiveOS
    // shows.
    rented: m.rented || null,
  };
}

function xmrOf(x) {
  if (!x) return null;
  return {
    algo: 'randomx',
    hs: Math.max(0, Number(x.hashrate) || 0),
    accepted: Number(x.accepted) || 0,
    rejected: Number(x.rejected) || 0,
    threads: Number(x.threads) || 0,
    state: x.state || null,
  };
}

function withBusId(card, busIds) {
  const id = busIds && card && busIds[card.index];
  return Object.assign({}, card, { pciBusId: id || null });
}

// The served model, flattened to the fields a consumer can act on. Returns null
// when nothing is loaded rather than an object of nulls, so "no model" is one
// check instead of five.
function modelOf(llm) {
  const model = llm && llm.model;
  if (!model) return null;
  return {
    name: model.name || null,
    quant: model.quant || null,
    ctxSize: Number(model.ctxSize) || null,
    vision: !!model.vision,
    ready: !!(llm && llm.ready),
  };
}

module.exports = { statsFilePayload };
