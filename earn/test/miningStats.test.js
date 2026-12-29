'use strict';

const { MAX_POINTS, initStats, applyEvent, snapshot, offPool, createRateMeter, meterSample, meterRead } = require('../src/shared/miningStats');

describe('initStats', () => {
  test('anchors the uptime clock and starts with no cards', () => {
    expect(initStats(1000)).toEqual({ startMs: 1000, gpus: {}, points: [], lastShareMs: null });
  });
  test('defaults startMs to 0 when omitted', () => {
    expect(initStats().startMs).toBe(0);
  });
});

describe('applyEvent', () => {
  test('returns the accumulator untouched for null stats', () => {
    expect(applyEvent(null, { type: 'status' })).toBeNull();
  });

  test('ignores a null event', () => {
    const s = initStats(0);
    expect(applyEvent(s, null)).toBe(s);
    expect(s).toEqual(initStats(0));
  });

  test('a status event fills the card bucket and appends the rig total as a point', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'status', gpuIndex: 0, hashrate: 286.86, accepted: 5, rejected: 1, temp: 71, gpu: 'NVIDIA GeForce RTX 4090' });
    expect(s.gpus[0]).toEqual({ index: 0, hashrate: 286.86, accepted: 5, rejected: 1, temp: 71, gpu: 'NVIDIA GeForce RTX 4090',
      carryAccepted: 0, carryRejected: 0, rawAccepted: 5, rawRejected: 1 });
    expect(s.points).toEqual([286.86]);
  });

  test('a card with no index folds into card 0', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'status', hashrate: 4 });
    expect(s.gpus[0].hashrate).toBe(4);
  });

  test('share counts are SET per card from the cumulative counter, not incremented', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'status', gpuIndex: 0, hashrate: 1, accepted: 5, rejected: 0 });
    applyEvent(s, { type: 'status', gpuIndex: 0, hashrate: 1, accepted: 8, rejected: 1 });
    expect(s.gpus[0].accepted).toBe(8);
    expect(s.gpus[0].rejected).toBe(1);
    expect(s.points).toEqual([1, 1]);
  });

  test('two cards accumulate independently; each point is the rig total', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'status', gpuIndex: 0, hashrate: 10, accepted: 2, gpu: 'RTX 4090' });
    applyEvent(s, { type: 'status', gpuIndex: 1, hashrate: 4, accepted: 1, gpu: 'RTX 4060 Ti' });
    expect(s.gpus[0].hashrate).toBe(10);
    expect(s.gpus[1].hashrate).toBe(4);
    expect(s.points).toEqual([10, 14]);   // total after each card's update
  });

  test('a sparse status event changes nothing it does not carry', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'status', gpuIndex: 0, hashrate: 9, accepted: 3, rejected: 2, gpu: 'keep' });
    applyEvent(s, { type: 'status', gpuIndex: 0 });
    expect(s.gpus[0]).toEqual({ index: 0, hashrate: 9, accepted: 3, rejected: 2, temp: 0, gpu: 'keep',
      carryAccepted: 0, carryRejected: 0, rawAccepted: 3, rawRejected: 2 });
  });

  test('caps the chart point buffer at MAX_POINTS', () => {
    const s = initStats(0);
    for (let i = 0; i < MAX_POINTS + 5; i++) applyEvent(s, { type: 'status', gpuIndex: 0, hashrate: i });
    expect(s.points.length).toBe(MAX_POINTS);
    expect(s.points[0]).toBe(5);
    expect(s.points[s.points.length - 1]).toBe(MAX_POINTS + 4);
  });

  test('a connected event records the gpu name on its card without a point', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'connected', gpuIndex: 0, endpoint: 'us2.alphapool.tech:5566', gpu: 'NVIDIA GeForce RTX 4090' });
    expect(s.gpus[0].gpu).toBe('NVIDIA GeForce RTX 4090');
    expect(s.points).toEqual([]);
  });

  test('a connected event without a gpu creates no card', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'connected', endpoint: 'h:1' });
    expect(s.gpus).toEqual({});
  });

  test('ignores unrecognised event types', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'whatever' });
    expect(s).toEqual(initStats(0));
  });
});

describe('snapshot', () => {
  test('projects a single card into the renderer shape with a one-card breakdown', () => {
    const s = initStats(1000);
    applyEvent(s, { type: 'status', gpuIndex: 0, hashrate: 3.2, accepted: 4, rejected: 0, temp: 64, gpu: 'RTX 4090' });
    expect(snapshot(s, 6000)).toEqual({
      total: 3.2, points: [3.2], accepted: 4, rejected: 0, temp: 64, gpu: 'RTX 4090',
      gpus: [{ index: 0, gpu: 'RTX 4090', hashrate: 3.2, accepted: 4, rejected: 0, temp: 64 }],
      uptimeSec: 5, lastShareMs: null,
    });
  });

  test('aggregates rig-level figures across cards and lists them by index', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'status', gpuIndex: 1, hashrate: 4, accepted: 1, rejected: 0, temp: 88, gpu: 'RTX 4060 Ti' });
    applyEvent(s, { type: 'status', gpuIndex: 0, hashrate: 10, accepted: 3, rejected: 1, temp: 62, gpu: 'RTX 4090' });
    const snap = snapshot(s, 0);
    expect(snap.total).toBe(14);
    expect(snap.accepted).toBe(4);
    expect(snap.rejected).toBe(1);
    expect(snap.gpu).toBe('RTX 4090');   // representative = lowest-index card
    expect(snap.gpus.map((g) => g.index)).toEqual([0, 1]);
    expect(snap.gpus[1]).toEqual({ index: 1, gpu: 'RTX 4060 Ti', hashrate: 4, accepted: 1, rejected: 0, temp: 88 });
  });

  test('reads zeros and a null gpu before any card reports', () => {
    expect(snapshot(initStats(0), 0)).toEqual({
      total: 0, points: [], accepted: 0, rejected: 0, temp: 0, gpu: null, gpus: [], uptimeSec: 0,
      lastShareMs: null,
    });
  });

  test('a card that reported only zeros yields a null representative name and zero totals', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'status', gpuIndex: 0, hashrate: 0 });
    const snap = snapshot(s, 0);
    expect(snap.gpu).toBeNull();
    expect(snap.total).toBe(0);
    expect(snap.gpus).toEqual([{ index: 0, gpu: null, hashrate: 0, accepted: 0, rejected: 0, temp: 0 }]);
  });

  test('returns a copy of points, not the live array', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'status', gpuIndex: 0, hashrate: 1 });
    const snap = snapshot(s, 0);
    snap.points.push(999);
    expect(s.points).toEqual([1]);
  });

  test('clamps uptime to 0 and treats a missing clock as 0', () => {
    const s = initStats(5000);
    expect(snapshot(s).uptimeSec).toBe(0);
  });
});

// Only the Intel core reports its card's memory, and the network board has no
// other source for an Intel card (see minerReport). The figures ride on the
// status event, and a card whose events have none is left exactly as it was.
describe('a card\'s memory, from a core that reports it', () => {
  const ARC = { type: 'status', gpuIndex: 0, hashrate: 41.9, gpu: 'Intel Arc A750' };

  test('rides from the status event into that card\'s snapshot entry', () => {
    const s = initStats(0);
    applyEvent(s, { ...ARC, memUsedMb: 1536, memTotalMb: 8128 });
    applyEvent(s, { type: 'status', gpuIndex: 1, hashrate: 285, gpu: 'RTX 4090' });
    expect(snapshot(s, 0).gpus).toEqual([
      { index: 0, gpu: 'Intel Arc A750', hashrate: 41.9, accepted: 0, rejected: 0, temp: 0, memUsedMb: 1536, memTotalMb: 8128 },
      { index: 1, gpu: 'RTX 4090', hashrate: 285, accepted: 0, rejected: 0, temp: 0 },
    ]);
  });

  // The stats file and the board are built from these entries: a rig with no
  // such card must see no new key, not a null one.
  test('a card that never reports memory has neither key', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'status', gpuIndex: 0, hashrate: 285, gpu: 'RTX 4090' });
    expect(s.gpus[0]).not.toHaveProperty('memTotalMb');
    const [card] = snapshot(s, 0).gpus;
    expect(card).not.toHaveProperty('memUsedMb');
    expect(card).not.toHaveProperty('memTotalMb');
  });

  test('an event without the figures keeps the last ones; a new reading replaces them', () => {
    const s = initStats(0);
    applyEvent(s, { ...ARC, memUsedMb: 1536, memTotalMb: 8128 });
    applyEvent(s, { type: 'status', gpuIndex: 0, hashrate: 42 });
    expect(snapshot(s, 0).gpus[0]).toMatchObject({ hashrate: 42, memUsedMb: 1536, memTotalMb: 8128 });
    // The card's core closed: it holds nothing now, and the size stands.
    applyEvent(s, { ...ARC, hashrate: 0, memUsedMb: 0, memTotalMb: 8128 });
    expect(snapshot(s, 0).gpus[0]).toMatchObject({ hashrate: 0, memUsedMb: 0, memTotalMb: 8128 });
  });

  // Off the pool the board hears no hashrate. The card's memory is still its
  // memory.
  test('stays on the card while the pool connection is down', () => {
    const s = initStats(0);
    applyEvent(s, { ...ARC, memUsedMb: 1536, memTotalMb: 8128 });
    expect(offPool(snapshot(s, 0)).gpus[0]).toMatchObject({ hashrate: 0, memUsedMb: 1536, memTotalMb: 8128 });
  });
});

describe('share counters across an engine restart', () => {
  // Demand mode stops and restarts the miner on every flip back to mining, and
  // PearlEngine.start() zeroes its counters. Without folding, an hour of mining
  // reads as a handful of shares.
  test('a counter that goes backwards banks the old session instead of losing it', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'status', gpuIndex: 0, accepted: 9, rejected: 2 });
    applyEvent(s, { type: 'status', gpuIndex: 0, accepted: 0, rejected: 0 });   // engine restarted
    expect(snapshot(s, 0).accepted).toBe(9);
    expect(snapshot(s, 0).rejected).toBe(2);
    applyEvent(s, { type: 'status', gpuIndex: 0, accepted: 3, rejected: 1 });
    expect(snapshot(s, 0).accepted).toBe(12);
    expect(snapshot(s, 0).rejected).toBe(3);
  });

  test('survives several restarts', () => {
    const s = initStats(0);
    for (const n of [4, 0, 5, 0, 1]) applyEvent(s, { type: 'status', gpuIndex: 0, accepted: n });
    expect(snapshot(s, 0).accepted).toBe(10);
  });

  test('a repeated total is not counted twice', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'status', gpuIndex: 0, accepted: 7 });
    applyEvent(s, { type: 'status', gpuIndex: 0, accepted: 7 });
    expect(snapshot(s, 0).accepted).toBe(7);
  });

  test('each card carries its own count', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'status', gpuIndex: 0, accepted: 5 });
    applyEvent(s, { type: 'status', gpuIndex: 1, accepted: 3 });
    applyEvent(s, { type: 'status', gpuIndex: 0, accepted: 0 });   // only card 0 restarted
    applyEvent(s, { type: 'status', gpuIndex: 0, accepted: 2 });
    expect(snapshot(s, 0).accepted).toBe(10);   // 5 banked + 2 + card 1's 3
  });
});

describe('lastShareMs', () => {
  test('stamps the clock when the accepted count rises', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'status', gpuIndex: 0, accepted: 1 }, 5000);
    expect(snapshot(s, 9000).lastShareMs).toBe(5000);
  });

  test('does not move when nothing was accepted', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'status', gpuIndex: 0, accepted: 1 }, 5000);
    applyEvent(s, { type: 'status', gpuIndex: 0, accepted: 1, hashrate: 3 }, 8000);
    expect(snapshot(s, 9000).lastShareMs).toBe(5000);
  });

  test('the backwards step of a restart is not a share', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'status', gpuIndex: 0, accepted: 4 }, 1000);
    applyEvent(s, { type: 'status', gpuIndex: 0, accepted: 0 }, 2000);
    expect(snapshot(s, 0).lastShareMs).toBe(1000);
  });

  test('a rejected share does not stamp it', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'status', gpuIndex: 0, rejected: 1 }, 5000);
    expect(snapshot(s, 0).lastShareMs).toBeNull();
  });

  test('stays null when the caller passes no clock', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'status', gpuIndex: 0, accepted: 1 });
    expect(snapshot(s, 0).lastShareMs).toBeNull();
  });
});

describe('rate meter', () => {
  test('reads 0 before any sample', () => {
    expect(meterRead(createRateMeter(), 5)).toBe(0);
  });

  test('a read with no time elapsed is the value as it stands', () => {
    const m = meterSample(createRateMeter(), 59.6, 1000);
    expect(meterRead(m, 1000)).toBe(59.6);
  });

  test('alternating windows average to the true rate, whichever phase the reads land on', () => {
    // A core's windows alternating 3 and 5 batches around a true 4 (44.7 / 74.5 around
    // 59.6), one every 589 ms, read once a second: the latest window would print only
    // one phase. The meter prints their time-weighted mean.
    const m = createRateMeter();
    meterSample(m, 44.7, 0);
    expect(meterRead(m, 0)).toBe(44.7);
    meterSample(m, 74.5, 589);
    meterSample(m, 44.7, 1178);
    expect(meterRead(m, 1178)).toBeCloseTo(59.6, 6);
    meterSample(m, 74.5, 1767);
    meterSample(m, 44.7, 2356);
    expect(meterRead(m, 2356)).toBeCloseTo(59.6, 6);
  });

  test('a re-reported value adds no weight of its own', () => {
    // A share re-reports the same rate; the mean is over time, not over events.
    const m = meterSample(createRateMeter(), 10, 0);
    meterSample(m, 10, 100);
    meterSample(m, 30, 500);
    expect(meterRead(m, 1000)).toBe(20);
  });

  test('with a window, a read is the mean over the window, not since the last read', () => {
    // An RTX 2080's seconds of 8, 9 and 10 launches (65, 73, 81 TH/s): each read is the
    // mean of the last 3 s, so the steps average out.
    const m = createRateMeter(3000);
    [65, 73, 81, 65].forEach((v, i) => meterSample(m, v, i * 1000));
    expect(meterRead(m, 3000)).toBeCloseTo(73, 6);
    meterSample(m, 73, 4000);
    expect(meterRead(m, 4000)).toBeCloseTo(73, 6);
    meterSample(m, 81, 5000);
    meterSample(m, 65, 6000);
    expect(meterRead(m, 6000)).toBeCloseTo(73, 6);
    // Half a second on: 2.5 s of 65, 73 and 81 and half a second of the 65 now showing.
    expect(meterRead(m, 6500)).toBeCloseTo((65 * 0.5 + 73 + 81 + 65 * 0.5) / 3, 6);
  });

  test('with a window, the first reads cover only the time since the first sample', () => {
    const m = meterSample(createRateMeter(15000), 40, 1000);
    expect(meterRead(m, 1000)).toBe(40);
    meterSample(m, 50, 2000);
    expect(meterRead(m, 3000)).toBe(45);
  });

  test('with a window, the long-run mean of the reads is the plain mean', () => {
    // Reads every second over a repeating 8, 9, 10 pattern: past the first window, their
    // mean is the pattern's.
    const m = createRateMeter(15000);
    let sum = 0;
    let n = 0;
    for (let i = 0; i <= 300; i++) {
      meterSample(m, [65, 73, 81][i % 3], i * 1000);
      const r = meterRead(m, i * 1000);
      if (i >= 15) { sum += r; n += 1; }
    }
    expect(sum / n).toBeCloseTo(73, 6);
  });

  test('with a window, spans older than the window are dropped', () => {
    const m = createRateMeter(2000);
    for (let i = 0; i < 100; i++) { meterSample(m, i, i * 1000); meterRead(m, i * 1000 + 500); }
    expect(m.spans.length).toBeLessThanOrEqual(5);
  });

  test('with a window, a backward clock step restarts the average instead of going negative', () => {
    const m = createRateMeter(15000);
    for (let i = 0; i <= 100; i++) { meterSample(m, 70, i * 1000); meterRead(m, i * 1000); }
    // the clock steps back 60 s
    const reads = [];
    for (let i = 0; i <= 80; i++) { const t = 40000 + i * 1000; meterSample(m, 70, t); reads.push(meterRead(m, t)); }
    for (const r of reads) expect(r).toBeCloseTo(70, 6);
    expect(m.spans.length).toBeLessThanOrEqual(16);
  });

  test('without a window, a backward clock step restarts the interval', () => {
    const m = meterSample(createRateMeter(), 50, 10000);
    expect(meterRead(m, 5000)).toBe(50);
    meterSample(m, 30, 6000);
    expect(meterRead(m, 7000)).toBeCloseTo(40, 6);
  });
});

// While the pool connection is down the board must not show the rig as mining:
// the pool gets no hashrate, so the board reports none. Everything else stays.
describe('offPool', () => {
  test('zeroes the hashrate, total and per card, and keeps the rest', () => {
    const stats = initStats(0);
    applyEvent(stats, { type: 'status', gpuIndex: 0, hashrate: 120, accepted: 7, gpu: 'RTX 5070 Ti' }, 1000);
    applyEvent(stats, { type: 'status', gpuIndex: 1, hashrate: 80, accepted: 3 }, 1000);
    const live = snapshot(stats, 2000);
    const off = offPool(live);
    expect(off.total).toBe(0);
    expect(off.gpus.map((g) => g.hashrate)).toEqual([0, 0]);
    expect(off.accepted).toBe(10);
    expect(off.gpus[0].gpu).toBe('RTX 5070 Ti');
    // The live snapshot itself is untouched.
    expect(live.total).toBe(200);
  });
});

// A rig mining Pearl on some cards and Quantus on the others (shared/forkPlan).
describe('a rig mining both coins', () => {
  function both() {
    const s = initStats(0);
    applyEvent(s, { type: 'status', gpuIndex: 0, hashrate: 230, accepted: 2, gpu: 'RTX 5080' });
    applyEvent(s, { type: 'status', gpuIndex: 1, hashrate: 9e8, accepted: 3, gpu: 'RTX 3080', coin: 'quantus' });
    return s;
  }

  test('keeps the two rates apart: total is Pearl TH/s, quantusTotal is Quantus H/s', () => {
    const snap = snapshot(both(), 0);
    expect(snap.total).toBe(230);
    expect(snap.quantusTotal).toBe(9e8);
    expect(snap.accepted).toBe(5);
    expect(snap.gpus[0]).not.toHaveProperty('coin');
    expect(snap.gpus[1]).toMatchObject({ index: 1, coin: 'quantus', hashrate: 9e8 });
    // The sparkline follows Pearl.
    expect(snap.points).toEqual([230, 230]);
  });

  test('a rig on one coin has no quantusTotal, and its total is every card', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'status', gpuIndex: 0, hashrate: 9e8, coin: 'quantus' });
    applyEvent(s, { type: 'status', gpuIndex: 1, hashrate: 8e8, coin: 'quantus' });
    const snap = snapshot(s, 0);
    expect(snap.total).toBe(1.7e9);
    expect(snap).not.toHaveProperty('quantusTotal');
    expect(snap.gpus[0].coin).toBe('quantus');
  });

  test('a card that moves from Pearl to Quantus is counted as Quantus from then on, and back', () => {
    const s = both();
    applyEvent(s, { type: 'status', gpuIndex: 0, hashrate: 1e9, coin: 'quantus' });
    expect(snapshot(s, 0)).toMatchObject({ total: 1.9e9 });
    expect(snapshot(s, 0)).not.toHaveProperty('quantusTotal');
    applyEvent(s, { type: 'status', gpuIndex: 0, hashrate: 231 });
    expect(snapshot(s, 0)).toMatchObject({ total: 231, quantusTotal: 9e8 });
  });

  test('offPool can take one coin off the pool and leave the other', () => {
    const live = snapshot(both(), 0);
    const noPearl = offPool(live, 'pearl');
    expect(noPearl).toMatchObject({ total: 0, quantusTotal: 9e8 });
    expect(noPearl.gpus.map((g) => g.hashrate)).toEqual([0, 9e8]);
    const noQuantus = offPool(live, 'quantus');
    expect(noQuantus).toMatchObject({ total: 230, quantusTotal: 0 });
    expect(noQuantus.gpus.map((g) => g.hashrate)).toEqual([230, 0]);
    expect(offPool(live)).toMatchObject({ total: 0, quantusTotal: 0 });
  });

  test('offPool by coin on a rig mining one coin zeroes it only for that coin', () => {
    const s = initStats(0);
    applyEvent(s, { type: 'status', gpuIndex: 0, hashrate: 9e8, coin: 'quantus' });
    const live = snapshot(s, 0);
    expect(offPool(live, 'pearl').total).toBe(9e8);
    expect(offPool(live, 'quantus').total).toBe(0);
    const p = initStats(0);
    applyEvent(p, { type: 'status', gpuIndex: 0, hashrate: 230 });
    expect(offPool(snapshot(p, 0), 'quantus').total).toBe(230);
    expect(offPool(snapshot(p, 0), 'pearl').total).toBe(0);
  });
});
