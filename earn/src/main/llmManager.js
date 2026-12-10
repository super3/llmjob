'use strict';

const { EventEmitter } = require('events');
const {
  resolveServerBinary, buildServerArgs, buildServerEnv, serverBaseUrl, isServerReady, parseTiming,
  parseSlotEvent, parseUsingDevice, isDeviceLost, isOutOfMemory, isPortInUse,
} = require('../shared/llama');
const { LLM } = require('../shared/config');

// Spawns and supervises the llama.cpp `llama-server` child process. `spawn` is
// injected so this is testable without a real binary or GPU. Readiness is
// detected from the server's own "listening" log line (main.js can additionally
// poll /health), and tokens/sec is scraped from timing lines.
//
// Self-heal: llama-server exits immediately when it can't bind its fixed port
// ("couldn't bind HTTP server socket"), which happens when a previous server is
// still releasing port 8080 — e.g. right after an "Update & restart", when the
// outgoing app's server overlaps the resumed one. An early exit *before* the
// server ever became ready is therefore retried a few times (`startAttempts`,
// spaced by `retryDelayMs`) instead of being reported as a dead LLM, so it comes
// up on its own once the port frees.
//
// A port that something else holds for good does not free, though. Two
// earn-cli runs started together by systemd both probed 8080, both found it
// free, and the loser's server failed to bind it on every retry, then gave up:
// that node mined all day and served nothing. So when the server says the port
// is taken (llama.isPortInUse), the retry looks for a free port above the one
// that failed (`findFreePort`) and moves there, saying so with 'port'. A port
// the operator pinned (opts.pinPort, the CLI's --llm-port) never moves; once
// the quick retries are spent it is tried again every `portWaitMs` for as long
// as it stays taken, with a line saying the LLM is down, rather than never.
//
// An exit *after* it was ready is either the user stopping us or a crash, and
// those need opposite responses. `_stopping` tells them apart: it is set only by
// stop(). A crash therefore respawns too — llama-server dying mid-generation was
// silently permanent, because this branch treated every post-ready exit as
// intentional. In the field that took nodes out of the serving pool for hours at
// a time while the miner kept running, so the machine still looked healthy on the
// board with no model loaded and nothing ever restarting it.
//
// Crash restarts back off and are capped (`crashRestarts`), so a genuinely broken
// install surfaces as a stopped LLM instead of spinning forever; staying up for
// `crashSettleMs` counts as recovered and clears the tally.
//
// A lost GPU is a crash that llama-server doesn't notice. When the driver resets
// or drops the card, the server logs the error, fails that request and stays
// up, failing every request after it while /health still says ok
// (see llama.isDeviceLost). In the field that was a node failing every job sent
// to it, with mining pausing for each one. So we kill it and let the crash path
// above bring up a fresh one, which gets the card back. That restart waits at
// least `gpuLossRestartMs`, so a driver reset can finish first. It has its own
// cap: `gpuLossLimit` losses within `gpuLossWindowMs` stop the LLM. The crash
// tally can't do that job, because a card that only loses its GPU when a
// request arrives can sit idle past crashSettleMs between losses, which clears
// the tally, and it would reload the model forever.
//
// A server that never became ready in this start, and is out of retries and
// context sizes, says 'load-failed' before 'stopped', so the shell can try a
// smaller model (the desktop app does, see appLlm). One that ran out of memory
// while loading (llama.isOutOfMemory) is not retried at the same size: memory
// does not come back in three seconds the way a port does, and four more loads
// of a 14 GB model only delayed the fallback.
//
// Events:
//   ready    { baseUrl }
//   log      { level: 'info'|'error', line }
//   port     { from, to }   — the port was taken; the next spawn uses `to`
//   stats    { tokensPerSec, promptTokensPerSec, tokens }  one phase per event
//   crashed  { code, restartInMs, attempt }   — down, restarting shortly
//   ctx-downgrade { from, to }   — would not start at `from`, retrying at `to`
//   load-failed { reason }   — never became ready this start: 'oom' when it ran
//                              out of memory while loading, else 'exited'
//   gpu-lost { losses }   — gave up after gpuLossLimit lost GPUs; 'stopped' follows
//   stopped  exitCode, or null when no process was left to exit
//   error    Error
class LlmManager extends EventEmitter {
  constructor({
    spawn, sleep, startAttempts, retryDelayMs, crashRestarts, crashSettleMs, now, env,
    gpuLossLimit, gpuLossWindowMs, gpuLossRestartMs, findFreePort, portWaitMs,
  } = {}) {
    super();
    this.spawn = spawn;
    // The environment the server starts from (llama.buildServerEnv).
    this.env = env || process.env;
    this.sleep = sleep || ((ms) => new Promise((r) => setTimeout(r, ms)));
    this.now = now || Date.now;
    this.startAttempts = startAttempts || 1; // total spawn attempts (1 = no retry)
    this.retryDelayMs = retryDelayMs || 3000;
    // Where a retry moves when the port was taken (probe.findFreePort), and how
    // often a pinned port that stays taken is tried again.
    this.findFreePort = findFreePort || null;
    this.portWaitMs = portWaitMs || 60 * 1000;
    this._portTaken = false; // the current process said its port is taken
    // Restarts after a crash, i.e. an exit once the server had been serving.
    this.crashRestarts = crashRestarts == null ? 5 : crashRestarts;
    // Serving this long before dying counts as a recovery, not a crash loop.
    this.crashSettleMs = crashSettleMs == null ? 5 * 60 * 1000 : crashSettleMs;
    // A lost GPU: this many within the window stop the LLM, and a restart after
    // one waits at least this long.
    this.gpuLossLimit = gpuLossLimit == null ? 3 : gpuLossLimit;
    this.gpuLossWindowMs = gpuLossWindowMs == null ? 60 * 60 * 1000 : gpuLossWindowMs;
    this.gpuLossRestartMs = gpuLossRestartMs == null ? 10 * 1000 : gpuLossRestartMs;
    this._gpuLost = false; // the current process lost its GPU and is being killed
    this._gpuLosses = [];  // when each loss happened, for gpuLossLimit
    this.proc = null;
    this.running = false;
    this.ready = false;
    this.baseUrl = null;
    this._opts = null;
    this._attempt = 0;
    this._stopping = false;
    this._crashes = 0;
    this._readyAt = 0;
    // Whether this start has been ready at all, and whether the current process
    // ran out of memory while loading (see 'load-failed').
    this._everReady = false;
    this._oom = false;
    // Context sizes to try, largest first, and where we are in that list. A
    // large-context model is the one case where "it won't start" is a sizing
    // problem we can actually fix ourselves — see _onExit.
    this._ladder = [];
    this._ctxIdx = 0;
    // Slots working on a request right now, from llama-server's own log (see
    // _scanSlots). 'busy' fires when the first one starts and when the last one
    // ends, which is what lets the shells pause mining while a prompt runs.
    this._busySlots = new Set();
    // The unfinished end of the last chunk, per stream, for _scanSlots only.
    this._slotCarry = { out: '', err: '' };
    // The PCI bus id of the card this server loaded on, once it says (see
    // llama.parseUsingDevice). Null until then, and for a backend that does not
    // know it. b9902 says only at -lv 4, so in practice the fleet's own bus id
    // for the instance (llama.placeLlmPlan) is the one used.
    this.deviceBusId = null;
  }

  isBusy() { return this._busySlots.size > 0; }

  start(opts = {}) {
    if (this.running) return false;
    this._opts = opts;
    this._attempt = 0;
    this._stopping = false;
    this._crashes = 0;
    this._gpuLosses = [];
    this._readyAt = 0;
    this._everReady = false;
    // A model may offer several context sizes to try. Anything else keeps the
    // single size the caller asked for, so behaviour is unchanged without one.
    this._ladder = Array.isArray(opts.ctxLadder) ? opts.ctxLadder.filter((n) => Number(n) > 0) : [];
    this._ctxIdx = 0;
    this.running = true;
    this.baseUrl = serverBaseUrl(opts);
    this._spawn();
    return true;
  }

  // The context size this spawn should ask for: the current rung of the ladder,
  // or whatever the caller configured when there is no ladder.
  _ctxSize() {
    return this._ladder.length ? this._ladder[this._ctxIdx] : this._opts.ctxSize;
  }

  _spawn() {
    this._attempt++;
    const bin = resolveServerBinary(this._opts.binaryPath, this._opts.platform);
    const args = buildServerArgs({ ...this._opts, ctxSize: this._ctxSize() });
    // Its own environment only when it needs one: the projector's card.
    const env = buildServerEnv(this._opts, this.env);
    const proc = env ? this.spawn(bin, args, { env }) : this.spawn(bin, args);

    this.proc = proc;
    this.ready = false;
    this.deviceBusId = null;
    this._gpuLost = false;
    this._oom = false;
    this._portTaken = false;

    if (proc.stdout) proc.stdout.on('data', (c) => { this._onData(c); this._scanSlots(c, 'out', proc); });
    // llama logs to stderr
    if (proc.stderr) proc.stderr.on('data', (c) => { this._onData(c); this._scanSlots(c, 'err', proc); });
    let spawnFailed = false;
    proc.on('exit', (code) => { if (!spawnFailed) this._onExit(code); });
    proc.on('error', (err) => {
      this.emit('error', err);
      // A binary that could not be run at all (missing, not executable) has no
      // pid and never emits 'exit', so nothing said 'stopped': the GUI sat on
      // "Starting…" and an llm-only CLI run idled forever. The same file fails
      // the same way, so this skips the retries and the context ladder. Any
      // other 'error' comes from a process that did start, and its 'exit' still
      // follows. Node sends no 'exit' after a failed spawn, but one that did
      // must not end the run a second time.
      if (proc.pid === undefined && proc === this.proc) {
        spawnFailed = true;
        this.proc = null;
        this.running = false;
        this.emit('stopped', null);
      }
    });
  }

  _onExit(code) {
    // A server that is gone is working on nothing, whatever its last line said.
    this._slotCarry = { out: '', err: '' };
    this._setBusy(null, false, true);
    const wasReady = this.ready;
    const servedFor = wasReady ? this.now() - this._readyAt : 0;
    const portTaken = !wasReady && this._portTaken;
    this.proc = null;
    this.ready = false;

    // Exited before ever becoming ready, not a user stop, and attempts remain:
    // most likely a port-bind clash that clears once the previous server dies —
    // wait and re-spawn instead of declaring the LLM dead.
    // A taken port is the cause even when an out-of-memory line came first.
    if (!wasReady && !this._stopping && this._oom && !this._everReady && !portTaken) {
      this.emit('log', { level: 'warn', line: 'local LLM ran out of memory while loading — not retrying at this size' });
    } else if (!wasReady && !this._stopping && this._attempt < this.startAttempts) {
      this.emit('log', { level: 'info', line: 'local LLM exited before it was ready — retrying (attempt ' + this._attempt + '/' + this.startAttempts + ')' });
      this._retryIn(this.retryDelayMs, portTaken);
      return;
    } else if (portTaken && !this._stopping) {
      // Out of quick retries and the port is still taken. Usually a pinned
      // port; an unpinned one keeps moving up. Waiting costs nothing, while
      // giving up left the node offline until someone restarted it.
      this.emit('log', {
        level: 'error',
        line: 'local LLM is down: port ' + this._port() + ' is taken — trying again in ' + Math.round(this.portWaitMs / 1000) + 's',
      });
      this._retryIn(this.portWaitMs, true);
      return;
    }

    // Still never became ready, and the retries above are spent. If the model
    // offered smaller context sizes, the size is the likeliest thing we got
    // wrong: the KV cache for a very large window is the one cost we cannot read
    // off the weights ahead of time, so a card that is short by a little would
    // otherwise restart forever. Drop to the next rung and give it a full budget
    // of attempts there.
    //
    // Deliberately AFTER the retry branch, not instead of it: a port-bind clash
    // also exits before ready, and shrinking the context because the previous
    // server had not finished releasing 8080 would be the wrong fix applied
    // permanently.
    if (!wasReady && !this._stopping && this._ctxIdx + 1 < this._ladder.length) {
      const from = this._ladder[this._ctxIdx];
      this._ctxIdx++;
      this._attempt = 0;
      const to = this._ladder[this._ctxIdx];
      this.emit('log', { level: 'warn', line: 'local LLM would not start at a ' + from + '-token context — retrying at ' + to });
      this.emit('ctx-downgrade', { from, to });
      this._retryIn(this.retryDelayMs);
      return;
    }

    // It was serving and we didn't stop it: llama-server crashed, or lost its GPU
    // and we killed it. Bring it back.
    if (wasReady && !this._stopping) {
      const gpuLost = this._gpuLost;
      if (gpuLost) {
        const t = this.now();
        this._gpuLosses = this._gpuLosses.filter((at) => t - at < this.gpuLossWindowMs).concat(t);
        if (this._gpuLosses.length >= this.gpuLossLimit) {
          this.emit('log', { level: 'error', line: 'local LLM lost its GPU ' + this._gpuLosses.length + ' times in ' + Math.round(this.gpuLossWindowMs / 60000) + ' minutes — giving up. See Logs.' });
          this.running = false;
          // Said apart from 'stopped', which every stop sends, so the shell can
          // remember the card: start() forgets the losses, and the next start
          // would load the model there again.
          this.emit('gpu-lost', { losses: this._gpuLosses.length });
          this.emit('stopped', code);
          return;
        }
      }
      // A server that stayed up a good while and then died is an isolated crash,
      // not a loop — forgive the earlier ones so a long-lived node keeps healing.
      if (servedFor >= this.crashSettleMs) this._crashes = 0;
      if (this._crashes < this.crashRestarts) {
        this._crashes++;
        // Back off per consecutive crash so a model that dies on every request
        // doesn't spin the GPU, while a one-off comes back in seconds.
        const wait = Math.max(this.retryDelayMs * this._crashes, gpuLost ? this.gpuLossRestartMs : 0);
        // The exit code of a process we killed says nothing, so a lost GPU says
        // what happened instead, and counts against its own cap.
        const what = gpuLost
          ? 'lost its GPU — restarting in ' + Math.round(wait / 1000) + 's (' + this._gpuLosses.length + '/'
            + this.gpuLossLimit + ' within ' + Math.round(this.gpuLossWindowMs / 60000) + ' minutes)'
          : 'crashed (code ' + code + ') after serving — restarting in ' + Math.round(wait / 1000) + 's ('
            + this._crashes + '/' + this.crashRestarts + ')';
        this.emit('log', { level: 'error', line: 'local LLM ' + what });
        // Distinct from 'stopped', which means the LLM is gone for good. This says
        // "down, coming back": the fleet must stop offering this instance to the
        // cluster now, or it keeps advertising a model that isn't listening and
        // fails every job it is handed until the restart lands.
        this.emit('crashed', { code, restartInMs: wait, attempt: this._crashes });
        this._attempt = 0; // a crash restart gets the full startup-retry budget
        this._retryIn(wait);
        return;
      }
      this.emit('log', { level: 'error', line: 'local LLM crashed ' + this._crashes + ' times without staying up — giving up. See Logs.' });
    }

    // It never loaded at all this start. Said apart from 'stopped' so the shell
    // can tell a model that does not fit from one that ran and then died.
    if (!this._everReady && !this._stopping) this.emit('load-failed', { reason: this._oom ? 'oom' : 'exited' });

    this.running = false;
    this.emit('stopped', code);
  }

  _port() { return this._opts.port || LLM.port; }

  // Re-spawn after `ms`, unless we were stopped while waiting. `portTaken`
  // first moves to a free port (see _movePort).
  _retryIn(ms, portTaken) {
    this.sleep(ms).then(() => (portTaken ? this._movePort() : null)).then(() => {
      if (this._stopping || !this.running) return;
      this._spawn();
    });
  }

  // The last server could not bind its port. Look for a free one above it and
  // start the next server there. findFreePort skips the taken port and hands
  // back where it started when none of its tries is free, so that case just
  // tries the next port up. A pinned port stays where the operator put it.
  _movePort() {
    if (!this.findFreePort || this._opts.pinPort) return null;
    const from = this._port();
    const host = this._opts.host || LLM.host;
    return this.findFreePort(host, from + 1, 10).then((to) => {
      this._opts = Object.assign({}, this._opts, { port: to });
      this.baseUrl = serverBaseUrl(this._opts);
      this.emit('log', { level: 'warn', line: 'local LLM: port ' + from + ' is taken — moving to port ' + to });
      this.emit('port', { from, to });
    });
  }

  _onData(chunk) {
    const lines = String(chunk).split(/\r?\n/).filter(Boolean);
    for (const line of lines) {
      this.emit('log', { level: 'info', line });
      if (!this.ready && isServerReady(line)) {
        this.ready = true;
        this._everReady = true;
        this._readyAt = this.now();
        this.emit('ready', { baseUrl: this.baseUrl });
      }
      // Exactly one of the two is non-null per line, so a consumer can tell which
      // phase this measurement describes instead of guessing from magnitude.
      const t = parseTiming(line);
      if (t) {
        this.emit('stats', t.kind === 'prompt'
          ? { tokensPerSec: null, promptTokensPerSec: t.tokensPerSec, tokens: t.tokens }
          : { tokensPerSec: t.tokensPerSec, promptTokensPerSec: null, tokens: t.tokens });
      }
    }
  }

  // Slot start and end lines, read from whole lines only. _onData splits each
  // chunk as it comes, which is fine for the log, but a line cut across two
  // chunks there is two halves that each match nothing. For the log that costs
  // one odd line. Here it would lose a "stop processing" and leave mining
  // paused, so the unfinished end of a chunk waits for the rest.
  _scanSlots(chunk, stream, proc) {
    const text = this._slotCarry[stream] + String(chunk);
    const lines = text.split(/\r?\n/);
    this._slotCarry[stream] = lines.pop();
    for (const line of lines) {
      const ev = parseSlotEvent(line);
      if (ev) this._setBusy(ev.slot, ev.busy, false);
      const busId = parseUsingDevice(line);
      if (busId) this.deviceBusId = busId;
      if (isDeviceLost(line)) this._onGpuLost(proc);
      if (!this.ready && proc === this.proc && isOutOfMemory(line)) this._oom = true;
      if (!this.ready && proc === this.proc && isPortInUse(line)) this._portTaken = true;
    }
  }

  // The card dropped out from under llama-server, and it will fail every request
  // from here on (llama.isDeviceLost). Kill it; _onExit restarts it.
  //
  // Only for the process that is running now, so a late line from one that
  // already exited can't kill its replacement. Only once per process, since each
  // request after the first logs the error again. And only while a request is
  // running, which is where the error comes from: a line the server merely
  // printed, a request echoed into the log, doesn't restart it. Killed outright
  // rather than asked to stop, because a graceful shutdown tears down Vulkan on
  // the lost device and can hang there.
  _onGpuLost(proc) {
    if (proc !== this.proc || this._stopping || this._gpuLost || !this.isBusy()) return;
    this._gpuLost = true;
    this.emit('log', { level: 'error', line: 'local LLM lost its GPU (the driver reset or dropped the card) — stopping llama-server' });
    proc.kill('SIGKILL');
  }

  // `all` clears every slot (the server exited). 'busy' fires only when the
  // instance as a whole goes from idle to busy or back.
  _setBusy(slot, busy, all) {
    const was = this._busySlots.size > 0;
    if (all) this._busySlots.clear();
    else if (busy) this._busySlots.add(slot);
    else this._busySlots.delete(slot);
    const now = this._busySlots.size > 0;
    if (now !== was) this.emit('busy', now);
  }

  // A stop with a live process gets its 'stopped' from the exit (_onExit).
  // Between restarts there is none: the old server has exited and the next is
  // waiting to spawn, so nothing would ever exit and nothing said 'stopped'.
  // A caller waiting for it waited out its whole timeout (the CLI's old demand
  // mode handed the card back to the miner 45 s late). A spawn that failed outright has no 'exit' either; its 'error'
  // says 'stopped' instead (see _spawn).
  stop() {
    if (!this.running && !this.proc) return false;
    this._stopping = true; // cancels any pending retry
    this.running = false;
    if (this.proc) this.proc.kill();
    else this.emit('stopped', null);
    return true;
  }
}

module.exports = { LlmManager };
