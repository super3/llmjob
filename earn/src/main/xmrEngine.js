'use strict';

const { EventEmitter } = require('events');
const stratum = require('../shared/xmr/stratum');
const workerProto = require('../shared/xmr/worker');
const { shortenXmrAddress } = require('../shared/xmr/address');
const { wireEndpoint } = require('../shared/config');

// The Monero CPU miner: the pool connection, and the RandomX worker process
// (earn/xmr-worker) that does the hashing. It has the start/stop/event surface
// PearlEngine has, so both shells drive it the same way:
//
//   start(settings) -> bool   stop()   isRunning()   poolConnected()   snapshot()
//   'log'        { level, line }
//   'event'      { type: 'status', hashrate (H/s), accepted, rejected, threads, state }
//                { type: 'connect-failed', reason, dns }
//   'authorized' { host, address, family }   (for the pool-address cache)
//   'stopped'    code: 1 when it gave up on its own, else 0
//   'error'      Error: why it gave up. Already in the log, so a listener
//                keeps it for the UI rather than logging it again.
//
// The worker runs as its own process, never inside this one. If it crashes, or
// an antivirus deletes or kills it, the CPU miner stops and is restarted, and
// the GPU miner in this process carries on. Everything IO is injected (connect
// -> socket, spawnWorker -> child process), so the tests run with neither.
//
// settings: { address, worker, endpoint, threads, priority }
// priority is the worker's (idle, low or normal); without one it is
// worker.defaultPriority for this platform.

const RECONNECT_MS = 5000;
// After the pool refuses the login. It means a wrong address far more often
// than a pool hiccup, so it is not worth asking every 5 seconds.
const LOGIN_RETRY_MS = 60 * 1000;
const KEEPALIVE_MS = 60 * 1000;
// Nothing from the pool for this long, not even a keepalive reply: the
// connection is dead without having closed.
const SILENCE_MS = 5 * 60 * 1000;
// No new job for this long while the pool still answers keepalives: it has
// stopped following the chain, and its shares would be stale. Monero has a
// block every 2 minutes, and a 10-minute gap comes about once in 150.
const JOB_SILENCE_MS = 10 * 60 * 1000;
const WATCHDOG_MS = 30 * 1000;
// A worker that stops on its own is started again after RESTART_MS, unless it
// stopped within STABLE_MS of each of its last RESTART_LIMIT starts.
const RESTART_MS = 30 * 1000;
const RESTART_LIMIT = 3;
const STABLE_MS = 10 * 60 * 1000;
// How long a worker gets to exit after "quit" before it is killed.
const KILL_MS = 5000;
const POOL_GRACE_MS = 30 * 1000;

// Pool errors that mean it has dropped this rig's session while keeping the
// socket open. cryptonote-nodejs-pool, which HeroMiners runs, does that when
// it bans an IP: every submit and keepalive is then answered with "Your IP is
// banned", later "Unauthenticated", and no job comes again. Only a new login
// gets work back. XMRig reconnects on the same messages.
const SESSION_LOST = /unauthenticated|banned|invalid job id/i;

const PAGES = {
  hugetlb: 'huge pages',
  thp: 'transparent huge pages',
  normal: 'no huge pages (hashrate is up to 30% lower without them)',
};

function errText(e) {
  return (e && e.message) || String(e);
}

class XmrEngine extends EventEmitter {
  constructor({ connect, spawnWorker, workerPath, agent, now, timing, platform } = {}) {
    super();
    this.connect = connect;
    this.spawnWorker = spawnWorker;
    this.workerPath = workerPath || null;
    this.agent = agent || 'llmjob-earn';
    this.now = now || Date.now;
    this.platform = platform || process.platform;
    const t = timing || {};
    this.t = {
      reconnect: t.reconnect == null ? RECONNECT_MS : t.reconnect,
      loginRetry: t.loginRetry == null ? LOGIN_RETRY_MS : t.loginRetry,
      keepalive: t.keepalive == null ? KEEPALIVE_MS : t.keepalive,
      silence: t.silence == null ? SILENCE_MS : t.silence,
      jobSilence: t.jobSilence == null ? JOB_SILENCE_MS : t.jobSilence,
      watchdog: t.watchdog == null ? WATCHDOG_MS : t.watchdog,
      restart: t.restart == null ? RESTART_MS : t.restart,
      kill: t.kill == null ? KILL_MS : t.kill,
    };
    this.running = false;
    // Held off the CPU while the local LLM answers a prompt (hold). Kept across
    // starts and worker restarts, unlike everything _reset clears.
    this.held = false;
    this._reset();
  }

  // Pause hashing while the local LLM answers a prompt, and pick it up again
  // after. llama-server needs the CPU too, even with every layer on the card:
  // on a 12-vCPU R9700 box, 8 RandomX threads cut Qwen4's generation from
  // ~111-121 to ~82 tok/s (pve1, 10 Dec 2026). The worker keeps its dataset,
  // so a hold costs nothing to start or end. Works beside the pool's own pause
  // (a job it can't mine): the worker hashes only when neither holds it.
  // Returns whether the hold changed.
  hold(on) {
    on = !!on;
    if (this.held === on) return false;
    this.held = on;
    if (this.child && !this.workerPaused) {
      if (on) this._send(workerProto.pauseCommand());
      else if (this.job) this._resumeWorker();
    }
    return true;
  }

  // Resume starts the job over from its start nonce, so the job goes first
  // with a new one (worker.pauseCommand).
  _resumeWorker() {
    this._send(workerProto.jobCommand(this.job));
    this._send(workerProto.resumeCommand());
  }

  _reset() {
    this.sock = null;
    this.buf = '';
    this.sessionId = null;
    this.authorized = false;
    this.closingAuthorized = false;   // logged in when _closeSocket() closed it
    this.lostAt = null;
    this.loginRefused = false;
    // Why the pool can't be used right now, for the UI; cleared by a login.
    this.poolError = null;
    // Connections in a row that ended without a login, and the socket error
    // last logged. A pool that can't be reached is logged once, not every 5 s.
    this.poolFails = 0;
    this.lastSockError = null;
    this.job = null;
    this.sentNonces = new Set();   // nonces submitted for this.job
    this.workerPaused = false;     // told to pause: the pool sent nothing it can mine
    this.difficulty = null;
    this.submitId = 10;
    this.pending = new Map();      // submit id -> job id
    this.keepaliveIds = new Set();
    this.lastRx = 0;
    this.lastJobRx = 0;
    this.child = null;
    this.childBuf = '';
    this.state = 'stopped';
    this.hashrate = 0;
    this.accepted = 0;
    this.rejected = 0;
    this.timers = new Set();
    this.restart = { fails: 0, startedAt: 0 };
  }

  isRunning() { return this.running; }

  // Whether the pool has this rig's login, give or take a routine reconnect.
  poolConnected(now = this.now()) {
    if (!this.running) return false;
    if (this.authorized) return true;
    return this.lostAt != null && now - this.lostAt < POOL_GRACE_MS;
  }

  // The numbers the UI and the stats file show. Off the pool (past the grace
  // for a routine reconnect) the hashrate is 0: the worker may still be
  // hashing, but no share of it can go anywhere. Pearl's figure does the same.
  snapshot(now = this.now()) {
    return {
      // A miner that gave up says so until it starts again.
      state: this.running || this.state === 'failed' ? this.state : 'stopped',
      hashrate: this.poolConnected(now) ? this.hashrate : 0,
      accepted: this.accepted,
      rejected: this.rejected,
      threads: this.settings ? this.settings.threads : 0,
      poolError: this.poolConnected(now) ? null : this.poolError,
    };
  }

  _log(level, line) {
    this.emit('log', { level, line: 'cpu: ' + line });
  }

  _status() {
    const s = this.snapshot();
    this.emit('event', {
      type: 'status', hashrate: s.hashrate, accepted: s.accepted, rejected: s.rejected,
      threads: s.threads, state: s.state,
    });
  }

  _setState(state) {
    this.state = state;
    this._status();
  }

  _timer(fn, ms, repeat) {
    const t = (repeat ? setInterval : setTimeout)(() => {
      if (!repeat) this.timers.delete(t);
      fn();
    }, ms);
    this.timers.add(t);
    return t;
  }

  start(settings = {}) {
    if (this.running) return false;
    this._reset();
    this.settings = Object.assign({}, settings);
    if (!this.settings.priority) this.settings.priority = workerProto.defaultPriority(this.platform);
    if (!this.workerPath || !this.spawnWorker) {
      // A build can ship without the worker (CI builds it as an optional
      // step), so reinstalling is not the advice here. It is when the file
      // was found and then went missing (the ENOENT case below).
      const message = 'there is no CPU miner (llmjob-xmr-worker) beside the app: this build has none,'
        + ' or an antivirus removed it.';
      this._log('error', message);
      this.emit('error', new Error(message));
      return false;
    }
    this.running = true;
    const { host, port, tls } = wireEndpoint(settings.endpoint);
    this.host = host;
    this.port = Number(port);
    this.tls = tls;
    this._log('info', 'mining Monero for ' + shortenXmrAddress(settings.address) + ' on ' + settings.threads
      + ' CPU thread' + (settings.threads === 1 ? '' : 's') + ' at ' + this.settings.priority + ' priority · '
      + settings.endpoint);
    if (!this._startWorker()) return false;
    this._openSocket();
    this._timer(() => this._checkSilence(), this.t.watchdog, true);
    this._timer(() => this._sendKeepalive(), this.t.keepalive, true);
    return true;
  }

  // ── the worker ───────────────────────────────────────────────────────────

  _startWorker() {
    const args = workerProto.workerArgs(this.settings);
    let child;
    try {
      child = this.spawnWorker(this.workerPath, args);
    } catch (e) {
      this._workerFailed('could not start ' + this.workerPath + ': ' + errText(e), false);
      return false;
    }
    this.child = child;
    this.childBuf = '';
    this.workerPaused = false;
    this.restart.startedAt = this.now();
    this.hashrate = 0;
    this._setState('starting');
    child.stdout.on('data', (chunk) => {
      if (this.child !== child) return;
      this.childBuf += String(chunk);
      let i;
      // Re-checked per line: a line can end this worker, and the rest of the
      // chunk is then from a process that is gone.
      while (this.child === child && (i = this.childBuf.indexOf('\n')) >= 0) {
        const line = this.childBuf.slice(0, i);
        this.childBuf = this.childBuf.slice(i + 1);
        this._onWorkerLine(workerProto.parseWorkerLine(line));
      }
    });
    child.stderr.on('data', (chunk) => {
      // A worker since replaced has nothing to say about this one. One that
      // just exited, with none after it, may be saying why.
      if (this.child && this.child !== child) return;
      for (const line of String(chunk).split('\n')) if (line.trim()) this._log('warn', line.trim());
    });
    // A missing or unrunnable file is reported here, after spawn returned.
    // Neither is worth a restart: it would be the same file again.
    child.on('error', (e) => {
      if (this.child !== child) return;
      this.child = null;
      const code = e && e.code;
      if (code === 'ENOENT') {
        this._workerFailed('the CPU miner is missing (' + this.workerPath + '). An antivirus may have removed it;'
          + ' reinstalling puts it back.', false);
      } else if (code === 'EACCES') {
        // On Linux, most often a copy downloaded by hand without chmod +x.
        this._workerFailed('the CPU miner is not allowed to run (' + this.workerPath + '): '
          + (this.platform === 'win32' ? 'an antivirus may be blocking it.' : 'make it executable with chmod +x.'), false);
      } else {
        this._workerFailed('the CPU miner could not run: ' + errText(e), true);
      }
    });
    child.on('exit', (code, signal) => {
      if (this.child !== child) return;
      this.child = null;
      const how = signal ? 'signal ' + signal : 'exit code ' + code;
      const hint = signal === 'SIGKILL' ? ' (killed: out of memory, or an antivirus)' : '';
      this._workerFailed('the CPU miner stopped (' + how + ')' + hint, true);
    });
    // stdin breaks when the worker dies; the exit handler says so.
    child.stdin.on('error', () => {});
    // The pool won't send this job again. jobCommand gives it a new start
    // nonce, so the new worker doesn't find the old one's shares again.
    if (this.job) this._send(workerProto.jobCommand(this.job));
    // A worker that starts during a prompt starts held.
    if (this.held) this._send(workerProto.pauseCommand());
    return true;
  }

  _send(line) {
    const c = this.child;
    if (!c || c.stdin.destroyed) return;
    try { c.stdin.write(line); } catch (e) { /* it is exiting; the exit handler reports it */ }
  }

  _onWorkerLine(m) {
    switch (m.kind) {
      case 'hello':
        if (m.protocol !== workerProto.PROTOCOL) {
          this._killWorker();
          this._workerFailed('this llmjob-xmr-worker speaks protocol ' + m.protocol + ', the app speaks '
            + workerProto.PROTOCOL + ': it is from another release. Reinstall to get a matching one.', false);
          return;
        }
        this._log('info', 'RandomX worker ' + m.version + ' (RandomX ' + m.randomx + ') · '
          + (m.jit ? 'JIT' : 'no JIT') + ' · ' + (m.hardAes ? 'hardware AES' : 'software AES'));
        break;
      case 'selftest':
        if (!m.ok) {
          // The same build on the same CPU gives the same wrong answer every
          // time, so this is not worth a restart.
          this._killWorker();
          this._workerFailed('RandomX self-test failed, so nothing was mined: ' + m.message, false);
          return;
        }
        this._log('info', 'RandomX self-test passed (' + m.ms + ' ms)');
        break;
      case 'dataset':
        if (m.state === 'building') {
          this._setState('dataset');
          this._log('info', 'building the 2080 MiB RandomX dataset on ' + m.threads + ' thread'
            + (m.threads === 1 ? '' : 's') + ' (about a minute; again when Monero changes its seed, every 2048 blocks)');
        } else {
          // On Linux, say how to get them: 1280 two-MB pages took a 9070 XT rig's
          // dataset build to 3.1 s (6 Nov).
          const hint = m.pages === 'normal' && this.platform === 'linux'
            ? '; sudo sysctl -w vm.nr_hugepages=1280 gives them' : '';
          this._log('info', 'dataset ready in ' + (Math.round(m.ms / 100) / 10) + ' s · ' + (PAGES[m.pages] || m.pages) + hint);
          this._setState('mining');
        }
        break;
      case 'share':
        this._submit(m);
        break;
      case 'hashrate':
        this.hashrate = m.hs;
        this._status();
        break;
      case 'log':
        this._log(m.level, m.message);
        break;
      case 'error':
        // Not every fatal error ends the worker on its own (a dataset that
        // fails its check leaves it waiting), so a fatal one ends it here.
        if (m.fatal) {
          this._killWorker();
          this._workerFailed(m.message, true);
          return;
        }
        this._log('error', m.message);
        break;
      case 'unparseable':
      case 'unknown':
        this._log('info', 'worker: ' + m.raw.slice(0, 200));
        break;
      // 'empty' and 'bench' need nothing.
    }
  }

  // Only called while handling a line from the current worker.
  _killWorker() {
    const c = this.child;
    this.child = null;
    try { c.kill('SIGKILL'); } catch (e) { /* already gone */ }
  }

  // The worker is gone. Start it again in a while, unless it keeps failing or
  // retrying can't help, in which case the CPU miner stops.
  _workerFailed(message, retry) {
    this.hashrate = 0;
    this._log('error', message);
    if (retry) {
      if (this.now() - this.restart.startedAt >= STABLE_MS) this.restart.fails = 0;
      if (this.restart.fails < RESTART_LIMIT) {
        this.restart.fails++;
        this._setState('restarting');
        // Said when it happens, not when it is planned: a stop in the meantime
        // (a shutdown whose signal reached the worker first) restarts nothing.
        // stop() clears this timer, so it only fires while still running.
        this._timer(() => {
          this._log('info', 'restarting the CPU miner');
          this._startWorker();
        }, this.t.restart);
        return;
      }
      this._log('error', 'leaving the CPU miner off: it stopped within ' + STABLE_MS / 60000
        + ' minutes of each of ' + RESTART_LIMIT + ' restarts');
    }
    this.emit('error', new Error(message));
    this.stop(true);
  }

  // ── the pool ─────────────────────────────────────────────────────────────

  _openSocket() {
    let sock;
    try {
      sock = this.connect(this.host, this.port, this.tls);
    } catch (e) {
      this._log('error', 'pool connection failed: ' + errText(e));
      this._scheduleReconnect(this.t.reconnect);
      return;
    }
    this.sock = sock;
    this.buf = '';
    this.lastRx = this.now();
    this.lastJobRx = this.lastRx;
    sock.on('connect', () => {
      this._log('info', 'connecting to ' + this.host + ':' + this.port + ' · worker ' + (this.settings.worker || 'x'));
      sock.write(stratum.encode(stratum.buildLogin({
        address: this.settings.address, worker: this.settings.worker, agent: this.agent, host: this.host,
      })));
    });
    sock.on('data', (chunk) => {
      if (this.sock !== sock) return;
      this.lastRx = this.now();
      this.buf += String(chunk);
      let i;
      // Re-checked per line: a line can end this connection.
      while (this.sock === sock && !sock.destroyed && (i = this.buf.indexOf('\n')) >= 0) {
        const line = this.buf.slice(0, i);
        this.buf = this.buf.slice(i + 1);
        if (line.trim()) this._onPoolMessage(stratum.parseMessage(line, this.keepaliveIds));
      }
    });
    sock.on('error', (err) => {
      this.poolError = 'can\'t reach the Monero pool: ' + err.message;
      if (this.poolFails === 0 || err.message !== this.lastSockError) {
        this._log('error', 'pool socket error: ' + err.message);
      }
      this.lastSockError = err.message;
      this.emit('event', {
        type: 'connect-failed', reason: err.message,
        dns: /ENOTFOUND|EAI_AGAIN|getaddrinfo/i.test(String(err.message)),
      });
    });
    sock.on('close', () => {
      if (this.sock !== sock) return;
      this.sock = null;
      const wasIn = this.authorized || this.closingAuthorized;
      this.closingAuthorized = false;
      if (wasIn) this.lostAt = this.now();
      else {
        this.poolFails++;
        if (!this.poolError) this.poolError = 'the Monero pool closed the connection before the login';
      }
      this.authorized = false;
      this.sessionId = null;
      // The next session has jobs of its own. Its pool would reject a share
      // of this one.
      this.job = null;
      this.pending.clear();
      this.keepaliveIds.clear();
      // stop() lets go of the socket before closing it, so this is a close
      // nobody asked for.
      const refused = this.loginRefused;
      const wait = refused ? this.t.loginRetry : this.t.reconnect;
      this.loginRefused = false;
      if (this.poolFails <= 1) {
        this._log('info', 'pool connection closed; reconnecting in ' + Math.round(wait / 1000) + ' s'
          + (this.poolFails && !refused ? ' (until it connects, the retries are not logged)' : ''));
      }
      this._scheduleReconnect(wait);
    });
  }

  // Close the socket on purpose; its close handler reconnects. Logged out from
  // here, not from the close event: a share the worker finds in between is
  // dropped and logged, where it was written to a socket on its way out.
  _closeSocket() {
    this.closingAuthorized = this.authorized;
    this.authorized = false;
    this.sock.destroy();
  }

  // stop() clears this timer, so it only fires while still running.
  _scheduleReconnect(ms) {
    this._timer(() => this._openSocket(), ms);
  }

  _onPoolMessage(m) {
    switch (m.kind) {
      case 'login-ok':
        this.sessionId = m.sessionId;
        this.authorized = true;
        this.lostAt = null;
        this.poolError = null;
        this.poolFails = 0;
        this.lastSockError = null;
        // The reply came in on this.sock, so that is the address that worked.
        this.emit('authorized', { host: this.host, address: this.sock.remoteAddress, family: this.sock.remoteFamily });
        this._log('info', 'logged in to the pool');
        if (m.job) this._onPoolMessage(m.job);
        break;
      case 'login-fail':
        this.loginRefused = true;
        this.poolError = 'the Monero pool refused the login: ' + stratum.errorText(m.error);
        this._log('error', 'the pool refused the login: ' + stratum.errorText(m.error));
        this._closeSocket();
        break;
      case 'job':
        this.lastJobRx = this.now();
        // The job the worker already has. Sending it again would restart its
        // search for no gain.
        if (this.job && m.jobId === this.job.jobId && m.blob === this.job.blob && m.target === this.job.target) break;
        if (!this.job || m.jobId !== this.job.jobId) this.sentNonces.clear();
        this.job = m;
        if (m.difficulty !== this.difficulty) {
          this.difficulty = m.difficulty;
          this._log('info', 'pool difficulty ' + m.difficulty);
        }
        this._send(workerProto.jobCommand(m));
        if (this.workerPaused) {
          this.workerPaused = false;
          if (!this.held) this._send(workerProto.resumeCommand());
        }
        break;
      case 'bad-job':
        // The last job is over, and every share of it would be rejected. The
        // worker waits, dataset kept, for one it can mine.
        this._log('error', 'ignoring a job the CPU miner cannot mine' + (m.jobId ? ' (' + m.jobId + ')' : '') + ': ' + m.reason);
        this.job = null;
        if (!this.workerPaused && this.child) {
          if (!this.held) this._send(workerProto.pauseCommand());
          this.workerPaused = true;
        }
        break;
      case 'submit-accepted':
        if (this.pending.delete(m.id)) {
          this.accepted++;
          this._log('info', 'XMR share accepted');
          this._status();
        }
        break;
      case 'submit-rejected':
        if (this.pending.delete(m.id)) {
          this.rejected++;
          this._log('error', 'XMR share rejected: ' + stratum.errorText(m.error));
          this._status();
        }
        this._checkSessionLost(m.error);
        break;
      case 'keepalive':
        this.keepaliveIds.delete(m.id);
        this._checkSessionLost(m.error);
        break;
      case 'pool-error':
        this._log('error', 'pool: ' + stratum.errorText(m.error));
        this._checkSessionLost(m.error);
        break;
      case 'unknown':
      case 'unparseable':
        this._log('info', 'pool: ' + m.raw.slice(0, 200));
        break;
    }
  }

  // A share the worker found and checked. Only shares of the job the pool is
  // on now go out: HeroMiners holds back pay from a miner whose stale shares
  // pass 2-5%, and a share of the last job is usually stale. A share sent once
  // never goes again: cryptonote-nodejs-pool, which HeroMiners runs, can ban
  // the IP for a duplicate.
  _submit(share) {
    if (!this.authorized || !this.job || share.jobId !== this.job.jobId) {
      this._log('info', 'dropping a share for a job the pool has moved on from');
      return;
    }
    if (this.sentNonces.has(share.nonce)) {
      this._log('warn', 'dropping a share already sent (job ' + share.jobId + ', nonce ' + share.nonce + ')');
      return;
    }
    this.sentNonces.add(share.nonce);
    const id = this.submitId++;
    this.pending.set(id, share.jobId);
    this.sock.write(stratum.encode(stratum.buildSubmit(id, this.sessionId, share)));
  }

  // An error that means the pool dropped the session closes the socket, and
  // the close handler logs in again: in a minute after a ban, as after a
  // refused login, else in the usual few seconds.
  _checkSessionLost(error) {
    if (!error || !SESSION_LOST.test(error.message)) return;
    this._log('warn', 'the pool dropped this session (' + stratum.errorText(error) + '); logging in again');
    if (/banned/i.test(error.message)) this.loginRefused = true;
    this._closeSocket();
  }

  _sendKeepalive() {
    if (!this.authorized) return;
    const id = this.submitId++;
    this.keepaliveIds.add(id);
    // A pool that never answers keepalives must not grow this set forever.
    if (this.keepaliveIds.size > 16) this.keepaliveIds.delete(this.keepaliveIds.values().next().value);
    this.sock.write(stratum.encode(stratum.buildKeepalive(id, this.sessionId)));
  }

  _checkSilence() {
    if (!this.sock) return;
    const now = this.now();
    const mins = (ms) => Math.round(ms / 60000) + ' minutes';
    if (now - this.lastRx >= this.t.silence) {
      this._log('warn', 'no word from the pool in ' + mins(this.t.silence) + '; reconnecting');
    } else if (now - this.lastJobRx >= this.t.jobSilence) {
      this._log('warn', 'no new job from the pool in ' + mins(this.t.jobSilence) + '; reconnecting');
    } else return;
    this._closeSocket();
  }

  // `failed` marks the stop the engine makes on its own, which 'stopped' carries
  // as code 1 (see PearlEngine).
  stop(failed = false) {
    if (!this.running) return false;
    this.running = false;
    for (const t of this.timers) { clearTimeout(t); clearInterval(t); }
    this.timers.clear();
    if (this.sock) {
      const s = this.sock;
      this.sock = null;
      try { s.destroy(); } catch (e) { /* already closed */ }
    }
    this.authorized = false;
    this.closingAuthorized = false;
    const c = this.child;
    this.child = null;
    if (c) {
      // Ask first: the worker frees its 2 GiB and exits in milliseconds. Kill
      // it if it hasn't gone in KILL_MS.
      try { c.stdin.write(workerProto.quitCommand()); c.stdin.end(); } catch (e) { /* already exiting */ }
      const t = setTimeout(() => { try { c.kill('SIGKILL'); } catch (e) { /* gone */ } }, this.t.kill);
      t.unref();
      c.once('exit', () => clearTimeout(t));
    }
    this.hashrate = 0;
    this.state = failed ? 'failed' : 'stopped';
    this._status();
    this.emit('stopped', failed ? 1 : 0);
    return true;
  }
}

module.exports = {
  XmrEngine, RECONNECT_MS, LOGIN_RETRY_MS, KEEPALIVE_MS, SILENCE_MS, JOB_SILENCE_MS, RESTART_MS, RESTART_LIMIT, STABLE_MS,
  KILL_MS, POOL_GRACE_MS,
};
