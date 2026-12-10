const MinerService = require('../src/services/minerService');
const { createTestDb } = require('./helpers/pgmem');

const ADDR = {
  a: 'prl1p' + 'a'.repeat(30),
  b: 'prl1p' + 'b'.repeat(30),
  c: 'prl1p' + 'c'.repeat(30),
};

describe('MinerService helpers', () => {
  test('minerFingerprint is a stable 12-char hex id', () => {
    const id = MinerService.minerFingerprint(ADDR.a, 'rig01');
    expect(id).toMatch(/^[0-9a-f]{12}$/);
    expect(MinerService.minerFingerprint(ADDR.a, 'rig01')).toBe(id);
    expect(MinerService.minerFingerprint(ADDR.a, 'rig02')).not.toBe(id);
  });

  test('isValidAddress accepts prl1p addresses and rejects others', () => {
    expect(MinerService.isValidAddress(ADDR.a)).toBe(true);
    expect(MinerService.isValidAddress('prl1pShort')).toBe(false);
    expect(MinerService.isValidAddress('bc1qwhatever')).toBe(false);
    expect(MinerService.isValidAddress(null)).toBe(false);
  });

  test('clampNum coerces to a finite, non-negative, capped number', () => {
    expect(MinerService.clampNum(12.5)).toBe(12.5);
    expect(MinerService.clampNum(-3)).toBe(0);
    expect(MinerService.clampNum('nope')).toBe(0);
    expect(MinerService.clampNum(50, 10)).toBe(10);
    expect(MinerService.clampNum(5, 10)).toBe(5);
  });

  // For the fields older clients never send, "unknown" and "zero" are different
  // answers: 0 H/s would claim a CPU miner that isn't there.
  test('clampOrNull keeps a missing or junk value null, and clamps the rest', () => {
    expect(MinerService.clampOrNull(4096, 1e7)).toBe(4096);
    expect(MinerService.clampOrNull(' 4096 ', 1e7)).toBe(4096); // a string holding a number counts
    expect(MinerService.clampOrNull(0, 1e7)).toBe(0);           // a real zero stays zero
    expect(MinerService.clampOrNull(5e7, 1e7)).toBe(1e7);       // clamped to the cap
    for (const junk of [undefined, null, '', '  ', true, [], [5], {}, 'lots', -1, NaN, Infinity]) {
      expect(MinerService.clampOrNull(junk, 1e7)).toBeNull();
    }
  });

  test('newestCard picks the most recently reported card that has the value, first on a tie', () => {
    const a = { worker: 'a', lastMs: 100, v: 1 };
    const b = { worker: 'b', lastMs: 300, v: null };
    const c = { worker: 'c', lastMs: 200, v: 2 };
    const d = { worker: 'd', lastMs: 200, v: 3 };
    const has = (x) => x.v != null;
    expect(MinerService.newestCard([a, b, c, d], has)).toBe(c);
    expect(MinerService.newestCard([b], has)).toBeNull();
    expect(MinerService.newestCard([], has)).toBeNull();
  });

  test('baseWorker strips a /gpuN suffix, leaving the host name', () => {
    expect(MinerService.baseWorker('rig9/gpu0')).toBe('rig9');
    expect(MinerService.baseWorker('rig9/gpu12')).toBe('rig9');
    expect(MinerService.baseWorker('rig01')).toBe('rig01'); // bare worker unchanged
    expect(MinerService.baseWorker(null)).toBe('');
  });

  // Windows and the Intel core's runtime name an Arc card with trademark marks
  // and a trailing "Graphics"; a Linux rig names it from its PCI id.
  test('cleanGpuName gives an Intel card one name and leaves other vendors alone', () => {
    expect(MinerService.cleanGpuName('Intel(R) Arc(TM) A750 Graphics')).toBe('Intel Arc A750');
    expect(MinerService.cleanGpuName('  Intel(R) Arc(TM) Pro A60 Graphics ')).toBe('Intel Arc Pro A60');
    expect(MinerService.cleanGpuName('Intel Arc A750')).toBe('Intel Arc A750'); // the Linux name is kept
    expect(MinerService.cleanGpuName('Intel(R) UHD Graphics 630')).toBe('Intel UHD Graphics 630'); // only a trailing word
    expect(MinerService.cleanGpuName('NVIDIA GeForce RTX 4090')).toBe('NVIDIA GeForce RTX 4090');
    expect(MinerService.cleanGpuName('AMD Radeon(TM) Graphics')).toBe('AMD Radeon(TM) Graphics');
  });

  test('formatAgo renders each tier', () => {
    expect(MinerService.formatAgo(-100)).toBe('just now');
    expect(MinerService.formatAgo(2000)).toBe('just now');
    expect(MinerService.formatAgo(12000)).toBe('12s ago');
    expect(MinerService.formatAgo(90 * 1000)).toBe('1m ago');
    expect(MinerService.formatAgo(2 * 3600 * 1000)).toBe('2h ago');
  });
});

describe('MinerService (db)', () => {
  let db;
  let service;
  beforeEach(async () => {
    db = await createTestDb();
    service = new MinerService(db);
  });
  afterEach(async () => {
    if (db.end) await db.end();
  });

  const setLastSeen = (id, ms) => db.query('UPDATE miners SET last_seen = $1 WHERE id = $2', [ms, id]);
  const count = async () => (await db.query('SELECT COUNT(*)::int AS n FROM miners', [])).rows[0].n;

  test('rejects an invalid or missing payout address', async () => {
    expect(await service.reportMiner({ address: 'nope', worker: 'rig01' })).toEqual({ error: 'Invalid payout address' });
    expect(await service.reportMiner()).toEqual({ error: 'Invalid payout address' }); // no args → default {}
    expect(await count()).toBe(0);
  });

  // A rig mining Quantus (the CLI's --coin quantus, or Quantus picked in the
  // app) reports its Quantus address and an H/s rate.
  describe('Quantus rows', () => {
    const QZ = 'qzjcT4MHLaDERXkDgKzuTw9pucQ39N5xV7jPAocpYbV98Uuug';
    const QZ2 = 'qzjf5kVvRzGYnnbq7nZuBZwj7dbrkJF91Nq3QWcT17iiqR8oo';

    test('take a Quantus address only with coin quantus, and keep its case', async () => {
      // A Quantus address without the coin is not a Pearl one, and the other way round.
      expect(await service.reportMiner({ address: QZ, worker: 'q' })).toEqual({ error: 'Invalid payout address' });
      expect(await service.reportMiner({ address: ADDR.a, worker: 'q', coin: 'quantus' })).toEqual({ error: 'Invalid payout address' });
      expect(await service.reportMiner({ address: 'qz0OIl' + 'x'.repeat(43), coin: 'quantus' })).toEqual({ error: 'Invalid payout address' });
      expect(await service.reportMiner({ coin: 'quantus' })).toEqual({ error: 'Invalid payout address' });
      expect(await count()).toBe(0);

      const r = await service.reportMiner({ address: ' ' + QZ + ' ', worker: 'q', coin: 'quantus', hashrate: 9.9e8 });
      expect(r.id).toBe(MinerService.minerFingerprint(QZ, 'q'));
      const row = (await db.query('SELECT address, coin, hashrate FROM miners', [])).rows[0];
      expect(row).toEqual({ address: QZ, coin: 'quantus', hashrate: 9.9e8 });
      // A Pearl row stores no coin.
      await service.reportMiner({ address: ADDR.a, worker: 'p', hashrate: 100, coin: 'pearl' });
      expect((await db.query("SELECT coin FROM miners WHERE worker = 'p'", [])).rows[0].coin).toBeNull();
    });

    test('clamp an H/s rate at 1e12, not at Pearl\'s 1e6', async () => {
      await service.reportMiner({ address: QZ, worker: 'q', coin: 'quantus', hashrate: 5e12 });
      expect(Number((await db.query('SELECT hashrate FROM miners', [])).rows[0].hashrate)).toBe(1e12);
    });

    test('rank after every Pearl host, carry their coin, and stay out of Pearl\'s total', async () => {
      await service.reportMiner({ address: ADDR.a, worker: 'p1', gpu: 'RTX 4090', hashrate: 337.7 });
      await service.reportMiner({ address: QZ, worker: 'q1/gpu0', gpu: 'RTX 4090', hashrate: 9.9e8, coin: 'quantus' });
      await service.reportMiner({ address: QZ, worker: 'q1/gpu1', gpu: 'RTX 3080', hashrate: 3.8e8, coin: 'quantus' });
      await service.reportMiner({ address: QZ2, worker: 'q2', gpu: 'RTX 5080', hashrate: 6.5e8, coin: 'quantus' });
      await service.reportMiner({ address: ADDR.b, worker: 'p2', gpu: 'RTX 3090', hashrate: 120 });
      const out = await service.getPublicMiners();
      expect(out.miners.map((m) => [m.worker, m.coin, m.hash])).toEqual([
        ['p1', undefined, 337.7], ['p2', undefined, 120], ['q1', 'quantus', 1.37e9], ['q2', 'quantus', 6.5e8],
      ]);
      expect(out.miners[0]).not.toHaveProperty('coin');
      expect(out.miners[0].cards[0]).not.toHaveProperty('coin');
      expect(out.miners[2].cards.map((c) => [c.worker, c.coin])).toEqual([['q1/gpu0', 'quantus'], ['q1/gpu1', 'quantus']]);
      expect(out.totalHashrate).toBe(457.7);
      expect(out.totalQuantusHashrate).toBe(2.02e9);
      expect(out.totalWorkers).toBe(5);
      expect(out.totalOnline).toBe(4);
    });

    // A rig mining both coins (earn's shared/forkPlan: a card picked for
    // Quantus, or the cards Pearl's FP8 fork moved) reports each card under
    // its coin's address. A host is keyed on its address, so the rig is two.
    test('a rig mining both coins shows as two hosts, one under each address', async () => {
      const machine = { version: '0.7.8', ramUsedMb: 9000, ramTotalMb: 32000 };
      await service.reportMiner({
        ...machine, address: ADDR.a, worker: 'mix/gpu0', gpu: 'RTX 5080', hashrate: 230, accepted: 4, xmrHashrate: 2100,
      });
      await service.reportMiner({
        ...machine, address: QZ, worker: 'mix/gpu1', gpu: 'RTX 3080', hashrate: 3.8e8, accepted: 7, coin: 'quantus',
      });
      const out = await service.getPublicMiners();
      expect(out.miners).toHaveLength(2);
      const [pearl, quantus] = out.miners;
      expect(pearl).toMatchObject({
        addr: ADDR.a, worker: 'mix', gpu: 'RTX 5080', gpus: 1, multi: false, hash: 230, accepted: 4,
        ramTotalMb: 32000, xmrHashrate: 2100,
      });
      expect(pearl).not.toHaveProperty('coin');
      expect(pearl.cards.map((c) => c.worker)).toEqual(['mix/gpu0']);
      // The Quantus cards carry no Monero hashrate, so the machine's counts once.
      expect(quantus).toMatchObject({
        coin: 'quantus', addr: QZ, worker: 'mix', gpu: 'RTX 3080', gpus: 1, multi: false, hash: 3.8e8, accepted: 7,
        ramTotalMb: 32000, xmrHashrate: null,
      });
      expect(quantus.cards).toEqual([expect.objectContaining({ worker: 'mix/gpu1', coin: 'quantus', hash: 3.8e8 })]);
      // Each coin's total in its own unit, and a worker a card.
      expect(out).toMatchObject({ totalHashrate: 230, totalQuantusHashrate: 3.8e8, totalWorkers: 2, totalOnline: 2 });

      // The fork moves the last Pearl card: its next report is a Quantus row
      // under the Quantus address, and the Pearl row ages out by itself.
      await service.reportMiner({
        ...machine, address: QZ, worker: 'mix/gpu0', gpu: 'RTX 5080', hashrate: 6.5e8, accepted: 1, coin: 'quantus',
      });
      const after = await service.getPublicMiners();
      const moved = after.miners.find((m) => m.coin === 'quantus');
      expect(moved).toMatchObject({ addr: QZ, worker: 'mix', gpus: 2, multi: true, hash: 1.03e9 });
      expect(moved.cards.map((c) => c.worker)).toEqual(['mix/gpu0', 'mix/gpu1']);
    });
  });

  test('inserts a miner and defaults the worker, gpu and region', async () => {
    const r = await service.reportMiner({ address: ADDR.a, hashrate: 100 });
    expect(r.success).toBe(true);
    expect(r.id).toBe(MinerService.minerFingerprint(ADDR.a, 'rig01'));
    const row = (await db.query('SELECT * FROM miners WHERE id = $1', [r.id])).rows[0];
    expect(row.worker).toBe('rig01');
    expect(row.gpu).toBeNull();
    expect(row.region).toBeNull();
    expect(row.version).toBeNull();  // no version reported → stored null
  });

  test('upserts on repeat and clamps/floors the numbers, storing VRAM + version', async () => {
    await service.reportMiner({ address: ADDR.a, worker: 'rig01', gpu: 'RTX 4090', region: 'us1', hashrate: 100, accepted: 5, version: '0.1.15' });
    await service.reportMiner({ address: ADDR.a, worker: 'rig01', gpu: 'RTX 4090', hashrate: 5e6, accepted: 9.9, vramUsedMb: 4096, vramTotalMb: 24564, version: '0.1.16' });
    expect(await count()).toBe(1);
    const row = (await db.query('SELECT * FROM miners', [])).rows[0];
    expect(Number(row.hashrate)).toBe(1e6);   // clamped to MAX_HASHRATE
    expect(Number(row.accepted)).toBe(9);      // floored
    expect(Number(row.vram_used)).toBe(4096);  // upserted
    expect(Number(row.vram_total)).toBe(24564);
    expect(row.version).toBe('0.1.16');        // reported version, upserted
  });

  // A Windows rig and a Linux rig of the same Intel cards read the same on the
  // board: the name is cleaned when it is stored.
  test('an Intel rig reads "Intel Arc A750 × N" whichever way its client named the cards', async () => {
    await service.reportMiner({ address: ADDR.a, worker: 'winarc/gpu0', gpu: 'Intel(R) Arc(TM) A750 Graphics', hashrate: 17, accepted: 3 });
    await service.reportMiner({ address: ADDR.a, worker: 'winarc/gpu1', gpu: 'Intel(R) Arc(TM) A750 Graphics', hashrate: 16, accepted: 2 });
    await service.reportMiner({ address: ADDR.b, worker: 'arc750/gpu1', gpu: 'Intel Arc A750', hashrate: 17, accepted: 1 });
    await service.reportMiner({ address: ADDR.b, worker: 'arc750/gpu2', gpu: 'Intel Arc A750', hashrate: 17, accepted: 1 });
    const out = await service.getPublicMiners();
    expect(out.miners.map((m) => [m.worker, m.gpu, m.gpus, m.hash])).toEqual([
      ['arc750', 'Intel Arc A750 × 2', 2, 34],
      ['winarc', 'Intel Arc A750 × 2', 2, 33],
    ]);
    expect(out.miners[1].cards.map((c) => c.gpu)).toEqual(['Intel Arc A750', 'Intel Arc A750']);
    expect(out.miners[1].vramTotalMb).toBe(0); // neither client knows an Intel card's memory yet
  });

  test('getPublicMiners returns one row per online worker (its own GPU/VRAM/last), sorted by hashrate', async () => {
    // ADDR.a runs two different cards on one address → two rows sharing the address.
    await service.reportMiner({ address: ADDR.a, worker: 'w-6000', gpu: 'NVIDIA RTX PRO 6000 Blackwell', hashrate: 300, accepted: 12, vramUsedMb: 8000, vramTotalMb: 98304, version: '0.1.16' });
    await service.reportMiner({ address: ADDR.a, worker: 'w-4090', gpu: 'NVIDIA GeForce RTX 4090', hashrate: 100, accepted: 5, vramUsedMb: 4096, vramTotalMb: 24564 });
    await service.reportMiner({ address: ADDR.b, worker: 'rig01', gpu: 'NVIDIA GeForce RTX 3090', hashrate: 200, accepted: 10 });
    await service.reportMiner({ address: ADDR.c, worker: 'rig01', hashrate: 0, accepted: 0 }); // no gpu, zero hashrate

    const out = await service.getPublicMiners();
    expect(out.totalWorkers).toBe(4);   // one row per online GPU/worker
    expect(out.totalOnline).toBe(4);    // four distinct nodes (a/w-6000, a/w-4090, b/rig01, c/rig01)
    expect(out.totalHashrate).toBe(600);

    // Ranked by hashrate desc: 6000(300) > b/3090(200) > a/4090(100) > c(0).
    expect(out.miners.map((m) => [m.addr, m.gpu])).toEqual([
      [ADDR.a, 'NVIDIA RTX PRO 6000 Blackwell'],
      [ADDR.b, 'NVIDIA GeForce RTX 3090'],
      [ADDR.a, 'NVIDIA GeForce RTX 4090'],
      [ADDR.c, '—'], // no worker reported a gpu → dash
    ]);

    // The two ADDR.a rows are distinct GPUs on one address, each its own VRAM.
    expect(out.miners.find((m) => m.worker === 'w-6000')).toMatchObject({
      addr: ADDR.a, hash: 300, accepted: 12, vramUsedMb: 8000, vramTotalMb: 98304, version: '0.1.16', last: 'just now',
    });
    // A worker that reported no version surfaces as null (not undefined).
    expect(out.miners.find((m) => m.addr === ADDR.c)).toMatchObject({ vramUsedMb: 0, vramTotalMb: 0, version: null });
  });

  test('records and surfaces the LLM a card is serving (host + per-card, blank when none)', async () => {
    // A two-card rig on ADDR.a: gpu0 serves the model, gpu1 has no room (blank).
    await service.reportMiner({ address: ADDR.a, worker: 'rig9/gpu0', gpu: 'RTX 4090', hashrate: 100, llmModel: 'Gemma-4-E4B-it-Q4_K_M' });
    await service.reportMiner({ address: ADDR.a, worker: 'rig9/gpu1', gpu: 'RTX 4060', hashrate: 90 });
    // A single-GPU host that isn't serving → null (older client / no LLM).
    await service.reportMiner({ address: ADDR.b, worker: 'rig01', gpu: 'RTX 3090', hashrate: 50 });

    // Stored verbatim on the serving card's row.
    const stored = (await db.query("SELECT llm_model FROM miners WHERE worker = 'rig9/gpu0'", [])).rows[0];
    expect(stored.llm_model).toBe('Gemma-4-E4B-it-Q4_K_M');

    const out = await service.getPublicMiners();
    const rig = out.miners.find((m) => m.worker === 'rig9');
    expect(rig.llmModel).toBe('Gemma-4-E4B-it-Q4_K_M'); // host shows the served model
    const byWorker = rig.cards.reduce((acc, c) => (Object.assign(acc, { [c.worker]: c.llmModel })), {});
    expect(byWorker['rig9/gpu0']).toBe('Gemma-4-E4B-it-Q4_K_M');
    expect(byWorker['rig9/gpu1']).toBeNull();                 // the non-serving card is blank
    expect(out.miners.find((m) => m.addr === ADDR.b).llmModel).toBeNull(); // non-serving host is blank
  });

  test('marks a host that serves cluster jobs with its node id, blank when it only runs a model', async () => {
    // Serving the cluster: the client sends its node id alongside the model.
    await service.reportMiner({ address: ADDR.a, worker: 'rig9/gpu0', gpu: 'RTX 4090', hashrate: 100, llmModel: 'Gemma-4-E4B-it-Q4_K_M', nodeId: '5840fc' });
    await service.reportMiner({ address: ADDR.a, worker: 'rig9/gpu1', gpu: 'RTX 4090', hashrate: 90, llmModel: 'Gemma-4-E4B-it-Q4_K_M', nodeId: '5840fc' });
    // Running the model but NOT serving (unlinked, or a client too old to send it).
    await service.reportMiner({ address: ADDR.b, worker: 'rig01', gpu: 'RTX 3090', hashrate: 50, llmModel: 'Gemma-4-E4B-it-Q4_K_M' });

    const stored = (await db.query("SELECT node_id FROM miners WHERE worker = 'rig9/gpu0'", [])).rows[0];
    expect(stored.node_id).toBe('5840fc');

    const out = await service.getPublicMiners();
    // The node id is the machine's, so the host row carries it once.
    expect(out.miners.find((m) => m.worker === 'rig9').nodeId).toBe('5840fc');
    // Advertising a model is not the same as serving — this host stays unmarked.
    expect(out.miners.find((m) => m.addr === ADDR.b).nodeId).toBeNull();
  });

  test('rejects a malformed node id rather than painting it onto the public board', async () => {
    // The ping is unauthenticated and the value is rendered in a chip, so anything
    // that isn't a real fingerprint (sha256(publicKey) sliced to 16 hex, or the 6
    // a machine enrolled under before ids were widened) is dropped.
    const junk = [
      'OFFICIAL ✓ SPONSORED — llmjob.io',   // content injection / defacement
      '<script>alert(1)</script>',
      '5840FC',                              // uppercase: not what a client emits
      '5840f',                               // too short
      '5840fcc',                             // between the two accepted widths
      'zzzzzz',                              // right length, not hex
      '  5840fc  ',                          // padded — trimmed, so this one is kept
    ];
    for (let i = 0; i < junk.length; i++) {
      await service.reportMiner({ address: ADDR.a, worker: 'junk' + i, gpu: 'RTX 4090', hashrate: 1, nodeId: junk[i] });
    }
    const rows = (await db.query('SELECT worker, node_id FROM miners ORDER BY worker', [])).rows;
    const byWorker = rows.reduce((acc, r) => (Object.assign(acc, { [r.worker]: r.node_id })), {});
    expect(byWorker.junk0).toBeNull();
    expect(byWorker.junk1).toBeNull();
    expect(byWorker.junk2).toBeNull();
    expect(byWorker.junk3).toBeNull();
    expect(byWorker.junk4).toBeNull();
    expect(byWorker.junk5).toBeNull();
    expect(byWorker.junk6).toBe('5840fc'); // surrounding whitespace is trimmed, not rejected
  });

  // Both widths are accepted: node ids were widened from 6 to 16 hex characters,
  // and a machine enrolled before that keeps its 6-character id. Rejecting the
  // old width would blank the serving chip for every existing rig.
  test('accepts a node id at either width', async () => {
    const wide = 'a1b2c3d4e5f60789';
    await service.reportMiner({ address: ADDR.a, worker: 'new-rig', gpu: 'RTX 4090', hashrate: 1, nodeId: wide });
    await service.reportMiner({ address: ADDR.a, worker: 'old-rig', gpu: 'RTX 3090', hashrate: 1, nodeId: '5840fc' });
    const rows = (await db.query('SELECT worker, node_id FROM miners ORDER BY worker', [])).rows;
    const byWorker = rows.reduce((acc, r) => (Object.assign(acc, { [r.worker]: r.node_id })), {});
    expect(byWorker['new-rig']).toBe(wide);
    expect(byWorker['old-rig']).toBe('5840fc');
  });

  test('keeps the node id on a host whose cards report no model (adopted server / warm-up)', async () => {
    // A host serving from an adopted llama-server reports a nodeId while
    // servingIndices() is still empty, so llmModel is null. The board must still
    // know this host serves — dropping the id here is what made it look like a
    // plain miner.
    await service.reportMiner({ address: ADDR.a, worker: 'rig9', gpu: 'RTX 4090', hashrate: 100, nodeId: '5840fc' });
    const host = (await service.getPublicMiners()).miners.find((m) => m.worker === 'rig9');
    expect(host.llmModel).toBeNull();
    expect(host.nodeId).toBe('5840fc');
  });

  test('combines a multi-GPU host (worker/gpuN) into one row that sums its cards', async () => {
    // One rig, three A4000s on ADDR.a: workers rig9/gpu0..2 → a single host row.
    await service.reportMiner({ address: ADDR.a, worker: 'rig9/gpu0', gpu: 'NVIDIA RTX A4000', hashrate: 96, accepted: 4, vramUsedMb: 5000, vramTotalMb: 16000, version: '0.2.10' });
    await service.reportMiner({ address: ADDR.a, worker: 'rig9/gpu1', gpu: 'NVIDIA RTX A4000', hashrate: 96, accepted: 4, vramUsedMb: 5000, vramTotalMb: 16000, version: '0.2.10' }); // ties gpu0's hashrate
    await service.reportMiner({ address: ADDR.a, worker: 'rig9/gpu2', gpu: 'NVIDIA RTX A4000', hashrate: 95, accepted: 3, vramUsedMb: 4900, vramTotalMb: 16000, version: '0.2.10' });
    await service.reportMiner({ address: ADDR.b, worker: 'rig01', gpu: 'NVIDIA GeForce RTX 3090', hashrate: 200, accepted: 10 });

    const out = await service.getPublicMiners();
    expect(out.totalWorkers).toBe(4); // four physical GPUs online
    expect(out.totalOnline).toBe(2);  // two nodes: the 3-card rig9 + the single 3090
    expect(out.totalHashrate).toBe(487);

    // The rig outranks the single 3090 on summed hashrate (287 > 200).
    const host = out.miners[0];
    expect(host).toMatchObject({
      addr: ADDR.a, worker: 'rig9', gpu: 'NVIDIA RTX A4000 × 3', gpus: 3, multi: true,
      hash: 287, accepted: 11, vramUsedMb: 14900, vramTotalMb: 48000, version: '0.2.10', last: 'just now',
    });
    // Cards ranked by hashrate, ties broken by worker: gpu0, gpu1 (both 96), gpu2 (95).
    expect(host.cards.map((c) => [c.worker, c.hash])).toEqual([
      ['rig9/gpu0', 96], ['rig9/gpu1', 96], ['rig9/gpu2', 95],
    ]);
    expect(host.cards[0]).toMatchObject({ gpu: 'NVIDIA RTX A4000', vramUsedMb: 5000, vramTotalMb: 16000, last: 'just now' });

    // The single-GPU host stays a plain, non-expandable row.
    expect(out.miners[1]).toMatchObject({ addr: ADDR.b, worker: 'rig01', gpu: 'NVIDIA GeForce RTX 3090', gpus: 1, multi: false });
    expect(out.miners[1].cards).toHaveLength(1);
  });

  test('stores the machine\'s RAM and Monero hashrate, clamped, and NULL when not sent or junk', async () => {
    const host = { ramUsedMb: 12288, ramTotalMb: 32768, xmrHashrate: 1845.25 };
    await service.reportMiner({ address: ADDR.a, worker: 'rig01', hashrate: 100, ...host });
    // A client too old to send them.
    await service.reportMiner({ address: ADDR.b, worker: 'rig01', hashrate: 100 });
    // Junk, and numbers past the caps.
    await service.reportMiner({ address: ADDR.c, worker: 'junk', hashrate: 1, ramUsedMb: 'lots', ramTotalMb: -5, xmrHashrate: true });
    await service.reportMiner({ address: ADDR.c, worker: 'huge', hashrate: 1, ramUsedMb: 1e9, ramTotalMb: 1e9, xmrHashrate: 1e9 });

    const cols = async (address, worker) => (await db.query(
      'SELECT ram_used, ram_total, xmr_hashrate FROM miners WHERE address = $1 AND worker = $2', [address, worker]
    )).rows[0];
    expect(await cols(ADDR.a, 'rig01')).toEqual({ ram_used: 12288, ram_total: 32768, xmr_hashrate: 1845.25 });
    expect(await cols(ADDR.b, 'rig01')).toEqual({ ram_used: null, ram_total: null, xmr_hashrate: null });
    expect(await cols(ADDR.c, 'junk')).toEqual({ ram_used: null, ram_total: null, xmr_hashrate: null });
    expect(await cols(ADDR.c, 'huge')).toEqual({ ram_used: 1e7, ram_total: 1e7, xmr_hashrate: 1e7 });

    // The upsert overwrites with NULL too: a rig that stopped CPU mining must not
    // keep its last Monero hashrate.
    await service.reportMiner({ address: ADDR.a, worker: 'rig01', hashrate: 100, ramUsedMb: 13000, ramTotalMb: 32768 });
    expect(await cols(ADDR.a, 'rig01')).toEqual({ ram_used: 13000, ram_total: 32768, xmr_hashrate: null });

    // Served per host, rounded like the other numbers; unknown stays null.
    const out = await service.getPublicMiners();
    expect(out.miners.find((m) => m.addr === ADDR.a)).toMatchObject({ ramUsedMb: 13000, ramTotalMb: 32768, xmrHashrate: null });
    expect(out.miners.find((m) => m.addr === ADDR.b)).toMatchObject({ ramUsedMb: null, ramTotalMb: null, xmrHashrate: null });
    expect(out.miners.find((m) => m.worker === 'huge')).toMatchObject({ ramUsedMb: 1e7, ramTotalMb: 1e7, xmrHashrate: 1e7 });
  });

  // RAM and the Monero hashrate are the machine's, so every card row of a host
  // reports them. Summing them like VRAM would count a 3-card rig's 32 GB as 96.
  test('a multi-GPU host reports its RAM and Monero hashrate once, from its newest card, never summed', async () => {
    const card = (worker, hashrate, extra) => service.reportMiner({
      address: ADDR.a, worker, gpu: 'NVIDIA RTX A4000', hashrate, vramUsedMb: 5000, vramTotalMb: 16000, ...extra,
    });
    const rows = [
      await card('rig9/gpu0', 96, { ramUsedMb: 12288, ramTotalMb: 32768, xmrHashrate: 1845.2 }),
      await card('rig9/gpu1', 96, { ramUsedMb: 12288, ramTotalMb: 32768, xmrHashrate: 1845.2 }),
      await card('rig9/gpu2', 95, { ramUsedMb: 12288, ramTotalMb: 32768, xmrHashrate: 1845.2 }),
    ];
    let host = (await service.getPublicMiners()).miners[0];
    expect(host).toMatchObject({ gpus: 3, vramTotalMb: 48000, ramUsedMb: 12288, ramTotalMb: 32768, xmrHashrate: 1845.2 });
    // Host-level only: the per-card breakdown doesn't repeat them.
    for (const c of host.cards) {
      expect(c).not.toHaveProperty('ramUsedMb');
      expect(c).not.toHaveProperty('ramTotalMb');
      expect(c).not.toHaveProperty('xmrHashrate');
    }

    // Rows that disagree, as when a card drops out of the reports and its row
    // stays online until OFFLINE_THRESHOLD. gpu1 is newest and its client has
    // stopped CPU mining (no Monero hashrate), so the host has none, even though
    // gpu2's older row still says 1900.
    await card('rig9/gpu1', 96, { ramUsedMb: 14000, ramTotalMb: 32768 });
    await card('rig9/gpu2', 95, { ramUsedMb: 13000, ramTotalMb: 32768, xmrHashrate: 1900 });
    const now = Date.now();
    await setLastSeen(rows[0].id, now - 3000);
    await setLastSeen(rows[1].id, now - 1000);
    await setLastSeen(rows[2].id, now - 2000);
    host = (await service.getPublicMiners()).miners[0];
    expect(host).toMatchObject({ ramUsedMb: 14000, ramTotalMb: 32768, xmrHashrate: null });

    // RAM is missing only from a client too old to send it, so it comes from
    // the newest card that has it: gpu1 is still newest, but sent none.
    await card('rig9/gpu1', 96, {});
    host = (await service.getPublicMiners()).miners[0];
    expect(host).toMatchObject({ ramUsedMb: 13000, ramTotalMb: 32768, xmrHashrate: null });
  });

  test('stores the mode and LLM state, and null for junk or a client too old to send them', async () => {
    await service.reportMiner({ address: ADDR.a, worker: 'rig01', hashrate: 1, mode: 'auto', llm: 'error' });
    await service.reportMiner({ address: ADDR.b, worker: 'rig01', hashrate: 1 });
    await service.reportMiner({ address: ADDR.c, worker: 'junk', hashrate: 1, mode: 'mining', llm: 'running' });
    await service.reportMiner({ address: ADDR.c, worker: 'num', hashrate: 1, mode: 7, llm: ['on'] });
    await service.reportMiner({ address: ADDR.c, worker: 'mine', hashrate: 1, mode: 'mine', llm: 'off' });
    const cols = async (address, worker) => (await db.query(
      'SELECT mode, llm FROM miners WHERE address = $1 AND worker = $2', [address, worker]
    )).rows[0];
    expect(await cols(ADDR.a, 'rig01')).toEqual({ mode: 'auto', llm: 'error' });
    expect(await cols(ADDR.b, 'rig01')).toEqual({ mode: null, llm: null });
    expect(await cols(ADDR.c, 'junk')).toEqual({ mode: null, llm: null });
    expect(await cols(ADDR.c, 'num')).toEqual({ mode: null, llm: null });
    expect(await cols(ADDR.c, 'mine')).toEqual({ mode: 'mine', llm: 'off' });

    const out = await service.getPublicMiners();
    expect(out.miners.find((m) => m.addr === ADDR.a)).toMatchObject({ mode: 'auto', llm: 'error' });
    expect(out.miners.find((m) => m.addr === ADDR.b)).toMatchObject({ mode: null, llm: null });
  });

  // The mode and LLM state are the machine's: the newest card's row wins.
  test('a multi-GPU host takes its mode and LLM state from its newest card', async () => {
    const card = (worker, extra) => service.reportMiner({ address: ADDR.a, worker, hashrate: 90, ...extra });
    const a = await card('rig9/gpu0', { mode: 'auto', llm: 'on' });
    const b = await card('rig9/gpu1', { mode: 'auto', llm: 'cpu' });
    const now = Date.now();
    await setLastSeen(a.id, now - 2000);
    await setLastSeen(b.id, now - 1000);
    const host = (await service.getPublicMiners()).miners[0];
    expect(host).toMatchObject({ gpus: 2, mode: 'auto', llm: 'cpu' });
  });

  test('drops a multi-GPU host\'s stale bare aggregate row (no phantom card, no doubled VRAM)', async () => {
    // Two real cards (rig9/gpu0..1) plus a leftover startup aggregate on the bare
    // worker "rig9": summed VRAM (32000) and zero hashrate. It must not appear as
    // a third card or double the host's VRAM.
    await service.reportMiner({ address: ADDR.a, worker: 'rig9/gpu0', gpu: 'NVIDIA RTX A4000', hashrate: 96, accepted: 4, vramUsedMb: 3000, vramTotalMb: 16000, version: '0.2.10' });
    await service.reportMiner({ address: ADDR.a, worker: 'rig9/gpu1', gpu: 'NVIDIA RTX A4000', hashrate: 95, accepted: 3, vramUsedMb: 3000, vramTotalMb: 16000, version: '0.2.10' });
    await service.reportMiner({ address: ADDR.a, worker: 'rig9', gpu: 'NVIDIA RTX A4000', hashrate: 0, accepted: 0, vramUsedMb: 100, vramTotalMb: 32000, version: '0.2.10' });

    const out = await service.getPublicMiners();
    expect(out.totalWorkers).toBe(2);   // the aggregate row is not a GPU
    const host = out.miners[0];
    expect(host).toMatchObject({ gpus: 2, gpu: 'NVIDIA RTX A4000 × 2', hash: 191, vramUsedMb: 6000, vramTotalMb: 32000 });
    expect(host.cards.map((c) => c.worker)).toEqual(['rig9/gpu0', 'rig9/gpu1']); // bare "rig9" gone

    // A genuine single-GPU host (only a bare worker) is untouched.
    await service.reportMiner({ address: ADDR.b, worker: 'rig01', gpu: 'NVIDIA GeForce RTX 3090', hashrate: 200 });
    const out2 = await service.getPublicMiners();
    expect(out2.miners.find((m) => m.addr === ADDR.b)).toMatchObject({ gpus: 1, worker: 'rig01', gpu: 'NVIDIA GeForce RTX 3090' });
  });

  test('ties in hashrate are ordered deterministically by address+worker (not DB row order)', async () => {
    await service.reportMiner({ address: ADDR.b, worker: 'rig01', gpu: 'X', hashrate: 50 });
    await service.reportMiner({ address: ADDR.a, worker: 'rig02', gpu: 'Z', hashrate: 50 });
    await service.reportMiner({ address: ADDR.a, worker: 'rig01', gpu: 'Y', hashrate: 50 });

    const out = await service.getPublicMiners();
    expect(out.miners.map((m) => [m.addr, m.worker])).toEqual([
      [ADDR.a, 'rig01'], [ADDR.a, 'rig02'], [ADDR.b, 'rig01'],
    ]);
  });

  test('omits workers past the online window but keeps their rows until prune', async () => {
    const r = await service.reportMiner({ address: ADDR.a, worker: 'rig01', hashrate: 100 });
    await setLastSeen(r.id, Date.now() - 10 * 60 * 1000); // 10 min: offline, not yet pruned
    const out = await service.getPublicMiners();
    expect(out.totalOnline).toBe(0);
    expect(await count()).toBe(1);
  });

  test('an offline worker is excluded, so a renamed worker leaves just the live row', async () => {
    // One rig, renamed rig01 → rig02: the old row lingers but stopped reporting.
    const stale = await service.reportMiner({ address: ADDR.a, worker: 'rig01', gpu: 'RTX 4090', hashrate: 206 });
    await service.reportMiner({ address: ADDR.a, worker: 'rig02', gpu: 'RTX 4090', hashrate: 285 });
    await setLastSeen(stale.id, Date.now() - 10 * 60 * 1000); // rig01 quiet for 10 min

    const out = await service.getPublicMiners();
    expect(out.totalWorkers).toBe(1);                       // only the live worker is a row
    expect(out.miners.map((m) => [m.worker, m.hash])).toEqual([['rig02', 285]]);
    expect(out.totalHashrate).toBe(285);
  });

  test('prunes miners not seen within the TTL', async () => {
    const r = await service.reportMiner({ address: ADDR.a, worker: 'rig01', hashrate: 100 });
    await setLastSeen(r.id, Date.now() - 2 * 60 * 60 * 1000); // 2 h: pruned
    const out = await service.getPublicMiners();
    expect(out.totalOnline).toBe(0);
    expect(await count()).toBe(0);
  });
});


// The server validated case-insensitively but never lowercased, and
// minerFingerprint keys the row on whatever it was handed — so one miner posting
// mixed case landed as two board rows with its hashrate split.
describe('address normalization', () => {
  it('treats case variants of one address as the same miner', async () => {
    const db = await createTestDb();
    const svc = new MinerService(db);
    const lower = 'prl1p' + 'a'.repeat(30);
    const upper = lower.toUpperCase();

    await svc.reportMiner({ address: lower, worker: 'rig1', hashrate: 10 });
    await svc.reportMiner({ address: upper, worker: 'rig1', hashrate: 20 });

    const { miners } = await svc.getPublicMiners();
    expect(miners).toHaveLength(1);            // one row, not two
    expect(miners[0].addr).toBe(lower);        // stored normalized
    expect(miners[0].hash).toBe(20);           // the second report updated the first
    if (db.end) await db.end();
  });

  it('normalizeAddress trims and lowercases', () => {
    expect(MinerService.normalizeAddress('  PRL1PAbC  ')).toBe('prl1pabc');
    expect(MinerService.normalizeAddress(null)).toBe('');
    expect(MinerService.normalizeAddress(undefined)).toBe('');
  });
});
