'use strict';

const { EventEmitter } = require('events');
const { PearlMiner } = require('./pearlMiner');
const { PROFILE } = require('../shared/miner/pearlhash');

// The app's view of our own Pearl miner.
//
// The app's mining UI is driven by two events — a periodic `status` carrying
// hashrate and cumulative share counters per card, and a `connected` naming the
// endpoint and card. PearlMiner emits richer, differently shaped events (jobs,
// shares, per-core hashrate ticks), and this adapter turns them into those two.
//
// It exposes the surface both shells drive (start/stop/isRunning, and
// log/event/error/stopped). Keeping the translation here rather than in main.js
// is what makes it testable without Electron, a socket, or a GPU.
//
// Temperature comes from an injected `readTemps` (nvidia-smi, via probe.js),
// sampled on a slow timer, because the core has no reading of its own.
// Injected rather than required so this stays testable without a GPU, and
// absent when nothing answers -- the UI renders the bare card name for a rig
// that reports no temperature, which is better than inventing a number.
//
// Power is not reported. Nothing in the UI shows it.
const TEMP_POLL_MS = 5000;

// How long a dropped pool connection may take to come back before the network
// board hears 0 TH/s (see poolConnected).
const POOL_GRACE_MS = 30000;

class PearlEngine extends EventEmitter {
  constructor({ connect, createCore, profile, readTemps, tempPollMs, agent, memClockStore, kStore, relaunch } = {}) {
    super();
    this.connect = connect;
    // The shell's way to start this process again when a card's CUDA state is lost (PearlMiner._stuckFault).
    this.relaunch = relaunch || null;
    this.createCore = createCore;
    // Where memory clock trial answers are kept between starts (see
    // PearlMiner._recallMemClock). Both shells pass a file. Each start builds
    // a new miner, so this is what carries an answer from one to the next.
    this.memClockStore = memClockStore || null;
    // And each RX 9070 XT's k trial answer (see PearlMiner._planK).
    this.kStore = kStore || null;
    this.profile = profile || PROFILE;
    // 'llmjob-earn/<version>', which the miner sends with its login so a pool
    // can tell this miner apart. Both shells pass it.
    this.agent = agent || null;
    this.readTemps = readTemps || null;
    this.tempPollMs = tempPollMs || TEMP_POLL_MS;
    this.tempTimer = null;
    this.miner = null;
    // The cards another coin holds (see holdCards), kept across starts: a card NEB has when the miner starts
    // again is opened only when NEB gives it back.
    this.held = new Set();
    // One entry per mining card, keyed by card index:
    //   { name, hashrate, accepted, rejected, temp }
    // The UI, the stats accumulator and the network board are all per card
    // (miningStats buckets on the index the event carries), so this is the shape
    // they want. A rig mining on one card has one entry, which is what every
    // consumer saw before. A card whose core reports its memory also has
    // { memTotalMb, memUsedMb } (see _memory).
    this.cards = new Map();
    this.gpu = null;
    this.endpoint = null;
  }

  // Get-or-create a card's counters. Cumulative for the session, because that is
  // what the UI's counters mean.
  _card(index) {
    const i = Number.isInteger(index) ? index : 0;
    if (!this.cards.has(i)) {
      this.cards.set(i, { name: null, hashrate: 0, accepted: 0, rejected: 0, temp: null });
    }
    return this.cards.get(i);
  }

  // Keep what a card's core says of its memory: the card's size, and what the
  // core has allocated on it, in MB (PearlMiner's readDevice). Only the Intel
  // core says, and the network board has no other source for an Intel card
  // (shared/minerReport). Taken from every device the miner hands over, so a
  // card opened again, or closed (0 used), is followed. A device with no
  // figures changes nothing, and that card's events stay as they were.
  _memory(index, device) {
    if (device.memTotalMb == null) return;
    const card = this._card(index);
    card.memTotalMb = device.memTotalMb;
    card.memUsedMb = device.memUsedMb;
  }

  isRunning() {
    return !!(this.miner && this.miner.isRunning());
  }

  // Whether the pool has this rig's login, give or take a routine reconnect. The
  // network board shows 0 TH/s while this is false.
  //
  // Pools close connections every few minutes (one user's log shows 61 closes
  // in 7.4 hours), and the miner is back within seconds: RECONNECT_MS, then the
  // login.
  // The cards keep mining their job throughout. A report sent in that gap used
  // to post 0 TH/s, which then stood on the board until the next report a minute
  // later. So a drop counts for POOL_GRACE_MS before the board hears of it. A
  // connection that stays down, like a rig whose DNS fails for minutes, still
  // shows 0.
  poolConnected(now = Date.now()) {
    const m = this.miner;
    if (!m || !m.running) return false;
    if (m.authorized) return true;
    return m.lostAt != null && now - m.lostAt < POOL_GRACE_MS;
  }

  start(settings = {}) {
    this.cards.clear();
    this.gpu = settings.gpu || null;
    this.endpoint = settings.endpoint || null;

    const m = new PearlMiner({
      connect: this.connect, createCore: this.createCore, agent: this.agent, memClockStore: this.memClockStore,
      kStore: this.kStore, relaunch: this.relaunch,
    });
    this.miner = m;

    m.on('log', (l) => this.emit('log', l));
    m.on('error', (err) => this.emit('error', err));
    // The pool took the login: { host, address, family }, for the pool lookup.
    m.on('authorized', (info) => this.emit('authorized', info));
    // 1 when the miner stopped itself because every card failed, the only stop
    // nobody asked for. The CLI exits with this code, and a 0 there reads as a
    // clean exit: under the service's Restart=on-failure a rig whose cards all
    // faulted would then sit neither mining nor restarting.
    m.on('stopped', (info) => this.emit('stopped', info && info.failed ? 1 : 0));

    // The pool accepted the wallet and we have work: the cards are mining. This
    // is when the UI shows the endpoint and card name. One per card, because that is how the
    // board learns which GPU is which.
    m.on('job', () => {
      if (this._announced) return;
      this._announced = true;
      for (const [index, card] of this.cards) {
        this.emit('event', {
          type: 'connected',
          gpuIndex: index,
          endpoint: this.endpoint,
          gpu: card.name || this.gpu,
        });
      }
    });

    // The pool sent a job of Pearl's FP8 scheme: { certVersion, height }. The
    // shells replan their cards on it (shared/forkPlan). The miner stops itself
    // right after unless its cores are FP8 ones.
    m.on('fork', (info) => this.emit('event', Object.assign({ type: 'fork' }, info)));

    // Forwarded as a parsed event because that is the shape main.js's DNS hint
    // reads, and a name that does not resolve is worth saying plainly.
    m.on('connect-failed', (e) => this.emit('event', Object.assign({ type: 'connect-failed' }, e)));

    // Credited to the card that found it — the submit carries its index back.
    m.on('share', (e) => { this._card(e && e.index).accepted++; this._status(e && e.index); });
    m.on('rejected', (e) => { this._card(e && e.index).rejected++; this._status(e && e.index); });

    // Each core's own throughput tick drives the sparkline. Both sides count
    // multiply-accumulates per second in TH/s, which is the unit the UI's
    // hashrate field already carries.
    m.on('hashrate', (th, device) => {
      const index = device ? device.index : 0;
      this._card(index).hashrate = th;
      if (device) this._memory(index, device);
      this._status(index);
    });

    this._announced = false;
    // Propagate it. PearlMiner.start() returns false when the core will not
    // construct -- no VRAM for the rank-128 profile, no pearl_core.node -- and it
    // emits 'error' but NOT 'stopped', because nothing ever started. Discarding
    // this return dropped the only signal that the engine is dead rather than
    // merely quiet.
    const ok = m.start(Object.assign({}, settings, { profile: this.profile, held: this.held }));
    // A start that failed mines on no card, so there is nothing to name and no
    // temperature to read. Nothing stops the engine after it in the app, so a
    // poller started here ran nvidia-smi every few seconds until STOP.
    if (!ok) return ok;

    // The cores have now chosen their cards, so stop guessing at them. The GPU
    // name used to be detected separately (nvidia-smi's first card) and the index
    // was hardcoded to 0 -- both true only while CUDA and nvidia-smi happen to
    // number the cards the same way, which on a multi-GPU rig they need not
    // (issue #226). What the cores report is what is mining.
    for (const d of m.devices()) {
      this._card(d.index).name = d.name;
      this._memory(d.index, d);
    }
    // Nothing named a card: an older core that won't say. Keep the one bucket
    // and the detected name, which is what this did before.
    if (!this.cards.size) this._card(0).name = this.gpu;

    // Started after m.start() so the first sample already knows the cards: it
    // reads a temperature per mining card, and before the cores exist there are
    // none to read.
    this._startTemps();
    return ok;
  }

  stop() {
    this._stopTemps();
    if (this.miner) this.miner.stop();
  }

  // Hand every mining card's memory clock back to the driver without stopping,
  // and put every card back at core clock offset 0. main.js calls it when
  // START LLM joins a running miner, before the model starts (see
  // PearlMiner.releaseMemClocks). Nothing to do before a start.
  releaseMemClocks() {
    if (this.miner) this.miner.releaseMemClocks();
  }

  // Set cards aside while the local LLM answers a prompt, and bring them back
  // (see PearlMiner.pauseCards). `indices` is the cards, or null for all of
  // them. Nothing to do before a start.
  pauseCards(indices) {
    return this.miner ? this.miner.pauseCards(indices) : [];
  }

  resumeCards(indices) {
    return this.miner ? this.miner.resumeCards(indices) : [];
  }

  // Hand cards to another coin and take them back (see PearlMiner.holdCards).
  // Before a start this only notes them.
  holdCards(indices) {
    for (const i of indices) this.held.add(i);
    return this.miner ? this.miner.holdCards(indices) : [];
  }

  releaseCards(indices) {
    for (const i of indices) this.held.delete(i);
    return this.miner ? this.miner.releaseCards(indices) : [];
  }

  // How long the miner has gone without a pool job, and why (see
  // PearlMiner.poolWait). null before a start and while it has one.
  poolWait() {
    return this.miner ? this.miner.poolWait() : null;
  }

  // How many cards the miner runs (see PearlMiner.cardCount). 0 before a start.
  cardCount() {
    return this.miner ? this.miner.cardCount() : 0;
  }

  // Poll the card temperature while mining. Sampled once immediately so the
  // reading appears with the first status rather than five seconds into the
  // run, then on a timer -- a status event fires on every share and every
  // hashrate tick, and spawning nvidia-smi that often would cost more than the
  // number is worth. unref'd so it can never hold the process open.
  _startTemps() {
    if (!this.readTemps || this.tempTimer) return;
    const clear = () => { for (const card of this.cards.values()) card.temp = null; };
    const sample = () => {
      let p;
      // A reader that throws synchronously must not take the miner down with
      // it; a temperature is the least important thing on the screen.
      try {
        p = Promise.resolve(this.readTemps());
      } catch (e) {
        clear();
        return;
      }
      p.then((temps) => {
        // One reading per mining card. nvidia-smi answers for every card on the
        // rig; each of ours takes its own.
        for (const [index, card] of this.cards) {
          const t = temps ? Number(temps[index]) : NaN;
          card.temp = Number.isFinite(t) && t > 0 ? t : null;
        }
      }).catch(clear);
    };
    sample();
    this.tempTimer = setInterval(sample, this.tempPollMs);
    this.tempTimer.unref();
  }

  _stopTemps() {
    if (this.tempTimer) clearInterval(this.tempTimer);
    this.tempTimer = null;
    for (const card of this.cards.values()) card.temp = null;
  }

  // One status event for one card, carrying that card's own numbers. The index
  // is the core's own, which is nvidia-smi's too now that the shells pin
  // CUDA_DEVICE_ORDER (see shared/gpu.alignCudaDeviceOrder). It used to be
  // hardcoded to 0, so on a rig where the core landed elsewhere the temperature
  // shown belonged to a card that wasn't mining and the board row was filed
  // under the wrong GPU.
  //
  // A card whose core reports its memory carries that too, as memUsedMb and
  // memTotalMb (see _memory). The other cards' events have neither field.
  _status(index) {
    const i = Number.isInteger(index) ? index : 0;
    const card = this._card(i);
    const evt = {
      type: 'status',
      gpuIndex: i,
      hashrate: card.hashrate,
      accepted: card.accepted,
      rejected: card.rejected,
      temp: card.temp,
      gpu: card.name || this.gpu,
    };
    if (card.memTotalMb != null) {
      evt.memUsedMb = card.memUsedMb;
      evt.memTotalMb = card.memTotalMb;
    }
    this.emit('event', evt);
  }
}

module.exports = { PearlEngine, POOL_GRACE_MS };
