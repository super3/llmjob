'use strict';

// The LLM gate: the public endpoint in front of llama-server.

const { LlmGate, SERVING } = require('../shared/llmGate');
const { LlmGateServer } = require('./llmGateServer');

// A gate with nothing to switch.
//
// In llm mode there is no miner, so there is no handoff to manage -- but the
// public endpoint still has to BE the public endpoint. Without this the gate
// existed only in auto, so choosing llm mode silently moved callers from the
// documented port to llama-server's own one: the endpoint moved out from under
// every client at exactly the moment the operator committed to serving.
function createServeGate(opts = {}) {
  const {
    port, host, upstreamPort, modelName, ctxSize, isLlmReady, log = () => {},
    onListenError, track,
  } = opts;
  const gate = new LlmGate({
    isLlmReady,
    state: SERVING,
    // Never release. There is no miner to release TO, and firing would flip the
    // reported state to MINING while the model is loaded and answering.
    quietMs: Infinity,
  });
  const server = new LlmGateServer({ port, host, upstreamPort, modelName, ctxSize, gate, log, onListenError, track });
  return {
    gate,
    server,
    setCtxSize: (n) => server.setCtxSize(n),
    start() { server.start(); return this; },
    stop() { server.stop(); },
  };
}

module.exports = { createServeGate };
