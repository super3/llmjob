// Exercises the actual node-pg-migrate migration files against an in-memory
// Postgres, so the migrations that run in production are covered — not just the
// db.js SCHEMA constant the other tests build from. Each migration here uses
// only `pgm.sql(...)`; the runner collects those statements and executes them.
const fs = require('fs');
const path = require('path');
const { newDb } = require('pg-mem');

const MIGRATIONS_DIR = path.join(__dirname, '../migrations');

function migrationFiles() {
  return fs.readdirSync(MIGRATIONS_DIR).filter((f) => f.endsWith('.cjs')).sort();
}

function load(file) {
  return require(path.join(MIGRATIONS_DIR, file));
}

function freshPool() {
  return new (newDb().adapters.createPg().Pool)();
}

// Run a migration's up/down by capturing its pgm.sql() calls and executing them.
async function apply(pool, mod, direction) {
  const statements = [];
  const pgm = { sql: (s) => statements.push(s) };
  await mod[direction](pgm);
  for (const s of statements) {
    await pool.query(s);
  }
}

const byName = (needle) => migrationFiles().find((f) => f.includes(needle));

describe('migrations', () => {
  it('every migration exports up/down functions', () => {
    const files = migrationFiles();
    expect(files.length).toBeGreaterThan(0);
    for (const file of files) {
      const mod = load(file);
      expect(typeof mod.up).toBe('function');
      expect(typeof mod.down).toBe('function');
    }
  });

  it('init migration creates a usable schema and rolls back', async () => {
    const pool = freshPool();
    const init = load(byName('init-schema'));

    await apply(pool, init, 'up');

    // Each core table exists and accepts a row.
    await pool.query("INSERT INTO jobs (id, status) VALUES ('j1', 'pending')");
    await pool.query("INSERT INTO nodes (node_id) VALUES ('n1')");
    await pool.query("INSERT INTO api_keys (hash) VALUES ('h1')");
    await pool.query("INSERT INTO request_logs (id) VALUES ('l1')");
    await pool.query("INSERT INTO node_join_tokens (user_id, token) VALUES ('u1', 't1')");
    await pool.query("INSERT INTO miners (id) VALUES ('m1')");
    const jobs = await pool.query('SELECT id FROM jobs');
    expect(jobs.rows).toHaveLength(1);

    await apply(pool, init, 'down');
    await expect(pool.query('SELECT 1 FROM jobs')).rejects.toBeDefined();
  });

  it('add-miners creates and drops the miners table', async () => {
    // Applied against a bare database (as it would be on a deployment created
    // before the miners table existed) the migration must create it standalone.
    const pool = freshPool();
    const mod = load(byName('add-miners'));

    await apply(pool, mod, 'up');
    await pool.query("INSERT INTO miners (id, address) VALUES ('m1', 'prl1abc')");
    expect((await pool.query('SELECT id FROM miners')).rows).toHaveLength(1);

    await apply(pool, mod, 'down');
    await expect(pool.query('SELECT 1 FROM miners')).rejects.toBeDefined();
  });

  it('add-miner-vram adds and drops the vram columns', async () => {
    const pool = freshPool();
    await apply(pool, load(byName('init-schema')), 'up');
    // Simulate an older miners table without the vram columns.
    await pool.query('ALTER TABLE miners DROP COLUMN vram_used');
    await pool.query('ALTER TABLE miners DROP COLUMN vram_total');

    const mod = load(byName('add-miner-vram'));
    await apply(pool, mod, 'up');
    await pool.query("INSERT INTO miners (id, vram_used, vram_total) VALUES ('m1', 1.5, 24)");
    expect((await pool.query('SELECT vram_used FROM miners')).rows[0].vram_used).toBe(1.5);

    await apply(pool, mod, 'down');
    await expect(pool.query('SELECT vram_used FROM miners')).rejects.toBeDefined();
  });

  it('add-miner-version adds and drops the version column', async () => {
    const pool = freshPool();
    await apply(pool, load(byName('init-schema')), 'up');
    await pool.query('ALTER TABLE miners DROP COLUMN version');

    const mod = load(byName('add-miner-version'));
    await apply(pool, mod, 'up');
    await pool.query("INSERT INTO miners (id, version) VALUES ('m1', '0.2.7')");
    expect((await pool.query('SELECT version FROM miners')).rows[0].version).toBe('0.2.7');

    await apply(pool, mod, 'down');
    await expect(pool.query('SELECT version FROM miners')).rejects.toBeDefined();
  });

  it('add-miner-llm-model adds and drops the llm_model column', async () => {
    const pool = freshPool();
    await apply(pool, load(byName('init-schema')), 'up');
    await pool.query('ALTER TABLE miners DROP COLUMN llm_model');

    const mod = load(byName('add-miner-llm-model'));
    await apply(pool, mod, 'up');
    await pool.query("INSERT INTO miners (id, llm_model) VALUES ('m1', 'Gemma-4-E4B-it-Q4_K_M')");
    expect((await pool.query('SELECT llm_model FROM miners')).rows[0].llm_model).toBe('Gemma-4-E4B-it-Q4_K_M');

    await apply(pool, mod, 'down');
    await expect(pool.query('SELECT llm_model FROM miners')).rejects.toBeDefined();
  });

  it('add-key-job-visibility adds and drops the visibility columns', async () => {
    const pool = freshPool();
    await apply(pool, load(byName('init-schema')), 'up');
    await pool.query('ALTER TABLE api_keys DROP COLUMN visibility');
    await pool.query('ALTER TABLE jobs DROP COLUMN visibility');

    const mod = load(byName('add-key-job-visibility'));
    await apply(pool, mod, 'up');
    await pool.query("INSERT INTO api_keys (hash, id, visibility) VALUES ('h1', 'k1', 'private')");
    await pool.query("INSERT INTO jobs (id, status, visibility) VALUES ('j1', 'pending', 'private')");
    expect((await pool.query('SELECT visibility FROM api_keys')).rows[0].visibility).toBe('private');
    expect((await pool.query('SELECT visibility FROM jobs')).rows[0].visibility).toBe('private');
    // existing api_keys default to public
    await pool.query("INSERT INTO api_keys (hash, id) VALUES ('h2', 'k2')");
    expect((await pool.query("SELECT visibility FROM api_keys WHERE id = 'k2'")).rows[0].visibility).toBe('public');

    await apply(pool, mod, 'down');
    await expect(pool.query('SELECT visibility FROM api_keys')).rejects.toBeDefined();
    await expect(pool.query('SELECT visibility FROM jobs')).rejects.toBeDefined();
  });

  it('add-miner-ram-xmr adds and drops the RAM and Monero hashrate columns', async () => {
    const pool = freshPool();
    await apply(pool, load(byName('init-schema')), 'up');
    // Simulate a miners table from before these columns existed.
    await pool.query('ALTER TABLE miners DROP COLUMN ram_used');
    await pool.query('ALTER TABLE miners DROP COLUMN ram_total');
    await pool.query('ALTER TABLE miners DROP COLUMN xmr_hashrate');
    await pool.query("INSERT INTO miners (id) VALUES ('old')");

    const mod = load(byName('add-miner-ram-xmr'));
    await apply(pool, mod, 'up');
    await pool.query("INSERT INTO miners (id, ram_used, ram_total, xmr_hashrate) VALUES ('m1', 12288, 32768, 1845.2)");
    const rows = (await pool.query('SELECT id, ram_used, ram_total, xmr_hashrate FROM miners ORDER BY id')).rows;
    expect(rows).toEqual([
      { id: 'm1', ram_used: 12288, ram_total: 32768, xmr_hashrate: 1845.2 },
      // A row from before keeps NULL: unknown, as for a client too old to send them.
      { id: 'old', ram_used: null, ram_total: null, xmr_hashrate: null },
    ]);

    // Idempotent: on a fresh database the schema already has the columns.
    await apply(pool, mod, 'up');

    await apply(pool, mod, 'down');
    await expect(pool.query('SELECT ram_used FROM miners')).rejects.toBeDefined();
    await expect(pool.query('SELECT ram_total FROM miners')).rejects.toBeDefined();
    await expect(pool.query('SELECT xmr_hashrate FROM miners')).rejects.toBeDefined();
  });

  it('add-miner-coin adds and drops the coin column', async () => {
    const pool = freshPool();
    await apply(pool, load(byName('init-schema')), 'up');
    // A miners table from before the column existed.
    await pool.query('ALTER TABLE miners DROP COLUMN coin');
    await pool.query("INSERT INTO miners (id) VALUES ('old')");

    const mod = load(byName('add-miner-coin'));
    await apply(pool, mod, 'up');
    await pool.query("INSERT INTO miners (id, coin) VALUES ('q1', 'quantus')");
    const rows = (await pool.query('SELECT id, coin FROM miners ORDER BY id')).rows;
    // A row from before keeps NULL, which is Pearl.
    expect(rows).toEqual([{ id: 'old', coin: null }, { id: 'q1', coin: 'quantus' }]);

    // Idempotent: on a fresh database the schema already has the column.
    await apply(pool, mod, 'up');

    await apply(pool, mod, 'down');
    await expect(pool.query('SELECT coin FROM miners')).rejects.toBeDefined();
  });

  it('add-miner-llm-state adds and drops the mode and llm columns', async () => {
    const pool = freshPool();
    await apply(pool, load(byName('init-schema')), 'up');
    // A miners table from before the columns existed.
    await pool.query('ALTER TABLE miners DROP COLUMN mode');
    await pool.query('ALTER TABLE miners DROP COLUMN llm');
    await pool.query("INSERT INTO miners (id) VALUES ('old')");

    const mod = load(byName('add-miner-llm-state'));
    await apply(pool, mod, 'up');
    await pool.query("INSERT INTO miners (id, mode, llm) VALUES ('m1', 'auto', 'cpu')");
    const rows = (await pool.query('SELECT id, mode, llm FROM miners ORDER BY id')).rows;
    // A row from before keeps NULL: unknown.
    expect(rows).toEqual([{ id: 'm1', mode: 'auto', llm: 'cpu' }, { id: 'old', mode: null, llm: null }]);

    // Idempotent: on a fresh database the schema already has the columns.
    await apply(pool, mod, 'up');

    await apply(pool, mod, 'down');
    await expect(pool.query('SELECT mode FROM miners')).rejects.toBeDefined();
    await expect(pool.query('SELECT llm FROM miners')).rejects.toBeDefined();
  });

  it('add-hot-path-indexes creates the three hot-path indexes and drops them', async () => {
    const pool = freshPool();
    await apply(pool, load(byName('init-schema')), 'up');
    // Drop what init-schema already declares, so `up` does the real work here
    // rather than no-opping on IF NOT EXISTS.
    await pool.query('DROP INDEX IF EXISTS idx_nodes_last_seen');
    await pool.query('DROP INDEX IF EXISTS idx_jobs_pending_queue');
    await pool.query('DROP INDEX IF EXISTS idx_jobs_status_updated');

    const mod = load(byName('add-hot-path-indexes'));
    await apply(pool, mod, 'up');
    // The queries the indexes exist for still answer correctly once they are on.
    await pool.query("INSERT INTO nodes (node_id, last_seen) VALUES ('n1', 100)");
    await pool.query("INSERT INTO jobs (id, status, priority, created_at, updated_at) VALUES ('j1', 'pending', 3, 10, 10)");
    await pool.query("INSERT INTO jobs (id, status, priority, created_at, updated_at) VALUES ('j2', 'pending', 9, 20, 20)");
    expect((await pool.query('SELECT node_id FROM nodes WHERE last_seen >= $1', [50])).rows).toHaveLength(1);
    const queue = await pool.query(
      "SELECT id FROM jobs WHERE status = 'pending' ORDER BY priority DESC, created_at ASC"
    );
    expect(queue.rows.map((r) => r.id)).toEqual(['j2', 'j1']);

    // Idempotent: re-running must not fail on the indexes it just created.
    await apply(pool, mod, 'up');

    await apply(pool, mod, 'down');
    // Dropping an index leaves the data intact — that is the whole point of it
    // being safe to roll back.
    expect((await pool.query('SELECT id FROM jobs')).rows).toHaveLength(2);
  });
  it('add-container-jobs creates the container tables and drops them', async () => {
    // Applied to a bare database, as on a deployment from before these tables
    // existed, the migration creates them standalone.
    const pool = freshPool();
    const mod = load(byName('add-container-jobs'));
    await apply(pool, mod, 'up');
    await pool.query(
      "INSERT INTO container_jobs (id, image, duration_sec, status) VALUES ('cj1', 'ghcr.io/super3/x@sha256:00', 60, 'pending')"
    );
    await pool.query("INSERT INTO container_runs (id, job_id, node_id, card, status) VALUES ('cr1', 'cj1', 'n1', 0, 'claimed')");
    await pool.query("INSERT INTO container_minutes (run_id, job_id, node_id, card) VALUES ('cr1', 'cj1', 'n1', 0)");
    await pool.query("INSERT INTO container_logs (run_id, seq, line) VALUES ('cr1', 0, 'hi')");
    await pool.query("INSERT INTO container_rigs (node_id) VALUES ('n1')");
    const job = (await pool.query('SELECT replicas, pay_rate_usd_hour FROM container_jobs')).rows[0];
    // One rig and $0 an hour unless the job says otherwise.
    expect(job).toEqual({ replicas: 1, pay_rate_usd_hour: 0 });
    expect((await pool.query('SELECT id, line FROM container_logs')).rows).toEqual([{ id: 1, line: 'hi' }]);

    await apply(pool, mod, 'down');
    await expect(pool.query('SELECT 1 FROM container_jobs')).rejects.toBeDefined();
    await expect(pool.query('SELECT 1 FROM container_minutes')).rejects.toBeDefined();
  });
});
