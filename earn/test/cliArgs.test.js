'use strict';

const fs = require('fs');
const path = require('path');
const {
  parseCliArgs, buildSettings, regionChoices, USAGE, VALUE_FLAGS, ALIASES, COINS,
} = require('../src/shared/cliArgs');
const { DEFAULTS, LEGACY_REGIONS } = require('../src/shared/config');

const ADDR = 'prl1pql8r6m4z9x7v2k0t3whu8e2snd4p6c';
const MDL = 'mdl1pql8r6m4z9x7v2k0t3whu8e2snd4p6c';

describe('parseCliArgs — flags', () => {
  test('non-array argv is treated as empty (address required)', () => {
    const r = parseCliArgs(undefined);
    expect(r.settings.address).toBe('');
    expect(r.errors).toContain('--address is required (your prl1p… payout address)');
  });

  test('--help short-circuits with no settings', () => {
    const r = parseCliArgs(['--help', '--address', ADDR]);
    expect(r.help).toBe(true);
    expect(r.settings).toBeNull();
    expect(r.errors).toEqual([]);
  });

  test('-h alias maps to --help', () => {
    expect(parseCliArgs(['-h']).help).toBe(true);
  });

  test('--version / -v short-circuits', () => {
    expect(parseCliArgs(['--version']).version).toBe(true);
    expect(parseCliArgs(['-v']).version).toBe(true);
    expect(parseCliArgs(['-v']).settings).toBeNull();
  });

  test('--no-report flips report to false', () => {
    expect(parseCliArgs(['--address', ADDR, '--no-report']).settings.report).toBe(false);
  });

  test('report defaults to true', () => {
    expect(parseCliArgs(['--address', ADDR]).settings.report).toBe(true);
  });

  test('--no-update flips update to false; defaults to true', () => {
    expect(parseCliArgs(['--address', ADDR]).settings.update).toBe(true);
    expect(parseCliArgs(['--address', ADDR, '--no-update']).settings.update).toBe(false);
  });

  test('--flag=value form', () => {
    const r = parseCliArgs(['--address=' + ADDR, '--worker=rig9']);
    expect(r.settings.address).toBe(ADDR);
    expect(r.settings.worker).toBe('rig9');
  });

  test('short alias with separate value', () => {
    const r = parseCliArgs(['-a', ADDR, '-w', 'rig5']);
    expect(r.settings.address).toBe(ADDR);
    expect(r.settings.worker).toBe('rig5');
  });

  test('missing value at end of argv', () => {
    const r = parseCliArgs(['--address']);
    expect(r.errors).toContain('missing value for --address');
  });

  test('missing value when next token is a flag', () => {
    const r = parseCliArgs(['--address', '--worker', 'rig1']);
    expect(r.errors).toContain('missing value for --address');
    expect(r.settings.worker).toBe('rig1');
  });

  test('unknown option is reported', () => {
    const r = parseCliArgs(['--address', ADDR, '--bogus']);
    expect(r.errors).toContain('unknown option: --bogus');
  });

  test('bare positional token is unknown', () => {
    const r = parseCliArgs(['whoops']);
    expect(r.errors).toContain('unknown option: whoops');
  });
});

describe('buildSettings — validation', () => {
  test('a full valid command parses cleanly', () => {
    const r = parseCliArgs([
      '-a', ADDR, '-m', MDL, '-r', 'de', '-w', 'rig7',
      '-g', 'RTX 4090',
      '--stats-file', '/run/hive/llmjob-earn-stats.json',
    ]);
    expect(r.errors).toEqual([]);
    expect(r.settings).toMatchObject({
      address: ADDR,
      mdlAddress: MDL,
      region: 'de',
      worker: 'rig7',
      gpu: 'RTX 4090',
      statsFile: '/run/hive/llmjob-earn-stats.json',
      report: true,
      update: true,
      regionProvided: true,
      gpuProvided: true,
      workerProvided: true,
    });
  });

  test('*Provided flags are false when the knobs are omitted (auto-detect eligible)', () => {
    const s = parseCliArgs(['--address', ADDR]).settings;
    expect(s.regionProvided).toBe(false);
    expect(s.gpuProvided).toBe(false);
    expect(s.workerProvided).toBe(false);
  });

  test('empty address value triggers the required error', () => {
    const r = parseCliArgs(['--address=']);
    expect(r.errors).toContain('--address is required (your prl1p… payout address)');
  });

  test('invalid Pearl address is rejected', () => {
    const r = parseCliArgs(['--address', 'nope123']);
    expect(r.errors).toContain('invalid Pearl address: nope123');
  });

  test('invalid MDL address is rejected but Pearl still parses', () => {
    const r = parseCliArgs(['--address', ADDR, '--mdl', 'mdl1pbad']);
    expect(r.errors).toContain('invalid MDL address: mdl1pbad');
    expect(r.settings.mdlAddress).toBeNull();
  });

  test('no MDL leaves mdlAddress null', () => {
    expect(parseCliArgs(['--address', ADDR]).settings.mdlAddress).toBeNull();
  });

  test('--pool takes a host:port and leaves the region alone', () => {
    const s = parseCliArgs(['-a', ADDR, '--pool', 'prl-us.kryptex.network:7048']).settings;
    expect(s).toMatchObject({ endpoint: 'prl-us.kryptex.network:7048', regionProvided: false });
    const both = parseCliArgs(['-a', ADDR, '--pool', 'stratum+tcp://pool.example:3333/', '-r', 'de']);
    expect(both.errors).toEqual([]);
    expect(both.settings).toMatchObject({ endpoint: 'pool.example:3333', region: 'de', regionProvided: true });
    expect(parseCliArgs(['-a', ADDR]).settings.endpoint).toBeNull();
  });

  // A pool's TLS port, for a network that blocks its plain one (issue #323).
  // Every spelling becomes ssl://host:port, which the engines dial with TLS.
  test('--pool, --xmr-pool and --quantus-pool take a TLS port as ssl://host:port', () => {
    for (const typed of ['ssl://prl-us.kryptex.network:8048', 'stratum+ssl://prl-us.kryptex.network:8048']) {
      const r = parseCliArgs(['-a', ADDR, '--pool=' + typed]);
      expect(r.errors).toEqual([]);
      expect(r.settings).toMatchObject({ endpoint: 'ssl://prl-us.kryptex.network:8048', endpointFrom: '--pool' });
    }
    const x = parseCliArgs(['-a', ADDR, '--xmr-address', XMR, '--xmr-pool', 'ssl://xmr-us.kryptex.network:8029']);
    expect(x.errors).toEqual([]);
    expect(x.settings.xmrEndpoint).toBe('ssl://xmr-us.kryptex.network:8029');
    const q = parseCliArgs(['--coin', 'quantus', '--quantus-address', 'qzjTEdq3Wd1d98kaeE1RTDPBBYBfY6XpfCtaLq97wmfcACqCd', '--quantus-pool',
      'tls://qtc-us.kryptex.network:8049']);
    expect(q.errors).toEqual([]);
    expect(q.settings.quantusEndpoint).toBe('ssl://qtc-us.kryptex.network:8049');
  });

  test('--pool without a valid port is an error', () => {
    for (const bad of ['prl-us.kryptex.network', 'pool.example:0', 'pool.example:65536', ':7048', '',
      'ssl://pool.example', 'http://pool.example:3333']) {
      const r = parseCliArgs(['-a', ADDR, '--pool=' + bad]);
      expect(r.errors).toContain('invalid --pool: ' + bad + ' (expected host:port, such as prl-us.kryptex.network:7048)');
      expect(r.settings.endpoint).toBeNull();
    }
  });

  const XMR = '87wTMj88rEGV3BFiYXJc2UHeTGmHikMRWAvAskmPgaF3PZxuxonkKaJZsprNmuhM1Aca7P6UbyatGFHkQfUTYgoNN1JxND9';

  // --hive-pool-url is the flight sheet's Pool URL, passed on by h-config.sh.
  test('no Pool URL, or an empty one: the region is the miner\'s to pick', () => {
    expect(parseCliArgs(['-a', ADDR]).settings).toMatchObject({ endpoint: null, endpointFrom: null, poolUrl: null });
    const r = parseCliArgs(['-a', ADDR, '--hive-pool-url=']);
    expect(r.errors).toEqual([]);
    expect(r.settings).toMatchObject({ endpoint: null, endpointFrom: null, regionProvided: false });
    expect(r.settings.poolUrl.kind).toBe('none');
  });

  test('a HeroMiners Pool URL does not pin the pool or the region', () => {
    for (const url of ['us.pearl.herominers.com:1200', 'de.pearl.herominers.com:1200',
      'stratum+tcp://us.pearl.herominers.com:1200', 'us2.pearl.herominers.com']) {
      const r = parseCliArgs(['-a', ADDR, '--hive-pool-url=' + url]);
      expect(r.errors).toEqual([]);
      expect(r.settings).toMatchObject({ endpoint: null, endpointFrom: null, region: 'us', regionProvided: false });
      expect(r.settings.poolUrl.kind).toBe('herominers');
    }
  });

  test('--region still picks the HeroMiners region with a HeroMiners Pool URL', () => {
    const r = parseCliArgs(['-a', ADDR, '--hive-pool-url=us.pearl.herominers.com:1200', '--region', 'de']);
    expect(r.errors).toEqual([]);
    expect(r.settings).toMatchObject({ endpoint: null, endpointFrom: null, region: 'de', regionProvided: true });
  });

  test('another pool in Pool URL is mined on, as --pool would', () => {
    for (const url of ['prl-us.kryptex.network:7048', 'stratum+tcp://prl-us.kryptex.network:7048',
      'prl-us.kryptex.network:7048,prl-eu.kryptex.network:7048']) {
      const r = parseCliArgs(['-a', ADDR, '--hive-pool-url=' + url]);
      expect(r.errors).toEqual([]);
      expect(r.settings).toMatchObject({ endpoint: 'prl-us.kryptex.network:7048', endpointFrom: 'pool-url' });
    }
    // The same settings --pool gives, but for where the endpoint came from.
    const viaFlag = parseCliArgs(['-a', ADDR, '--pool', 'prl-us.kryptex.network:7048']).settings;
    const viaUrl = parseCliArgs(['-a', ADDR, '--hive-pool-url', 'prl-us.kryptex.network:7048']).settings;
    expect(viaFlag.endpointFrom).toBe('--pool');
    expect(Object.assign({}, viaUrl, { endpointFrom: null, poolUrl: null }))
      .toEqual(Object.assign({}, viaFlag, { endpointFrom: null, poolUrl: null }));
  });

  test('a Pool URL that is not a host:port is not an error and changes nothing', () => {
    for (const url of ['prl-us.kryptex.network', '%URL%', 'stratum+ssl://pool.example:3333', 'pool.example:0']) {
      const r = parseCliArgs(['-a', ADDR, '--hive-pool-url=' + url]);
      expect(r.errors).toEqual([]);
      expect(r.settings).toMatchObject({ endpoint: null, endpointFrom: null });
      expect(r.settings.poolUrl).toMatchObject({ kind: 'bad', typed: url });
    }
  });

  test('--pool beats Pool URL, in either order', () => {
    for (const argv of [
      ['-a', ADDR, '--hive-pool-url=prl-us.kryptex.network:7048', '--pool', 'pool.example:3333'],
      ['-a', ADDR, '--pool', 'pool.example:3333', '--hive-pool-url=prl-us.kryptex.network:7048'],
      ['-a', ADDR, '--pool', 'pool.example:3333', '--hive-pool-url=us.pearl.herominers.com:1200'],
    ]) {
      const r = parseCliArgs(argv);
      expect(r.errors).toEqual([]);
      expect(r.settings).toMatchObject({ endpoint: 'pool.example:3333', endpointFrom: '--pool' });
    }
    // A bad --pool is still an error: Pool URL does not stand in for it.
    const bad = parseCliArgs(['-a', ADDR, '--pool', 'pool.example', '--hive-pool-url=prl-us.kryptex.network:7048']);
    expect(bad.errors).toContain('invalid --pool: pool.example (expected host:port, such as prl-us.kryptex.network:7048)');
    expect(bad.settings.endpoint).toBeNull();
  });

  test('the usage text documents --hive-pool-url', () => {
    expect(USAGE).toContain('--hive-pool-url <url>  The flight sheet\'s Pool URL, which the HiveOS package');
  });

  test('--xmr-pool takes a host:port for Monero, and nothing without it', () => {
    const r = parseCliArgs(['-a', ADDR, '--xmr-address', XMR, '--xmr-pool', 'xmr-us.kryptex.network:7029']);
    expect(r.errors).toEqual([]);
    expect(r.settings).toMatchObject({ xmrEndpoint: 'xmr-us.kryptex.network:7029', endpoint: null, regionProvided: false });
    expect(parseCliArgs(['-a', ADDR, '--xmr-address', XMR]).settings.xmrEndpoint).toBeNull();
  });

  test('--xmr-pool without a valid port is an error', () => {
    for (const bad of ['xmr-us.kryptex.network', 'pool.example:0', ':7029', '', 'ssl://pool.example']) {
      const r = parseCliArgs(['-a', ADDR, '--xmr-address', XMR, '--xmr-pool=' + bad]);
      expect(r.errors).toContain('invalid --xmr-pool: ' + bad + ' (expected host:port, such as xmr-us.kryptex.network:7029)');
      expect(r.settings.xmrEndpoint).toBeNull();
    }
  });

  // Like the other CPU flags: a HiveOS config that lost its address must not
  // stop Pearl.
  test('--xmr-pool without --xmr-address is a warning, not an error', () => {
    const r = parseCliArgs(['-a', ADDR, '--xmr-pool', 'xmr-us.kryptex.network:7029']);
    expect(r.errors).toEqual([]);
    expect(r.settings.warnings).toContain('--xmr-pool does nothing without --xmr-address: no CPU mining');
    expect(r.settings.xmrEndpoint).toBeNull();
  });

  test('the usage text documents --xmr-pool', () => {
    expect(USAGE).toContain('--xmr-pool <host:port>  Mine Monero on this stratum endpoint instead of');
    expect(USAGE).toContain('unless --xmr-pool says otherwise.');
    expect(USAGE).toContain('--xmr-pool moves Monero.');
  });

  test('unknown region is rejected with choices', () => {
    const r = parseCliArgs(['--address', ADDR, '--region', 'mars']);
    expect(r.errors).toContain('unknown region: mars (choices: ' + regionChoices() + ')');
  });

  // Old HiveOS flight sheets carry --region eu1 in Extra config. It used to be
  // an "unknown region" exit, and HiveOS restarted the miner in a loop.
  test('an old AlphaPool region maps to the nearest one and remembers what was typed', () => {
    for (const [old, now] of Object.entries(LEGACY_REGIONS)) {
      const r = parseCliArgs(['--address', ADDR, '--region', old]);
      expect(r.errors).toEqual([]);
      expect(r.settings).toMatchObject({ region: now, legacyRegion: old, regionProvided: true });
    }
    expect(parseCliArgs(['-a', ADDR, '-r', 'eu1']).settings.region).toBe('de');
    expect(Object.keys(LEGACY_REGIONS).sort()).toEqual(['eu1', 'eu2', 'hk1', 'in1', 'ru1', 'sg1', 'us1']);
  });

  test('a current region has no legacyRegion; us2 exists on both pools', () => {
    expect(parseCliArgs(['-a', ADDR, '-r', 'de']).settings.legacyRegion).toBeNull();
    expect(parseCliArgs(['-a', ADDR, '-r', 'us2']).settings).toMatchObject({ region: 'us2', legacyRegion: null });
    expect(parseCliArgs(['-a', ADDR]).settings.legacyRegion).toBeNull();
  });

  // A typo is loud: no quiet fall back to the default region.
  test('a region that is neither is still rejected, even an Object property name', () => {
    for (const bad of ['eu3', 'EU1', 'constructor', '__proto__', 'toString']) {
      expect(parseCliArgs(['-a', ADDR, '-r', bad]).errors)
        .toContain('unknown region: ' + bad + ' (choices: ' + regionChoices() + ')');
    }
  });

  test('the help says old ids still work', () => {
    expect(USAGE).toContain('An old AlphaPool id (eu1, sg1, …) maps to the nearest.');
  });

  test('region defaults when omitted', () => {
    expect(parseCliArgs(['--address', ADDR]).settings.region).toBe(DEFAULTS.region);
  });

  test('worker defaults when omitted', () => {
    expect(parseCliArgs(['--address', ADDR]).settings.worker).toBe(DEFAULTS.worker);
  });


  test('gpu is null when omitted', () => {
    const s = parseCliArgs(['--address', ADDR]).settings;
    expect(s.gpu).toBeNull();
    expect(s.statsFile).toBeNull();
  });
});

describe('buildSettings — compute mode / LLM', () => {
  test('mode defaults to auto, not provided, with null LLM paths', () => {
    const s = parseCliArgs(['--address', ADDR]).settings;
    expect(s.mode).toBe('auto');
    expect(s.modeProvided).toBe(false);
    expect(s.llmBinary).toBeNull();
    expect(s.llmModel).toBeNull();
  });

  test('explicit --mode is parsed and flagged as provided', () => {
    const s = parseCliArgs(['--address', ADDR, '--mode', 'both']).settings;
    expect(s.mode).toBe('both');
    expect(s.modeProvided).toBe(true);
  });

  test('--llm-max-instances is parsed, and rejected when not a positive integer', () => {
    expect(parseCliArgs(['--address', ADDR, '--llm-max-instances', '2']).settings.llmMaxInstances).toBe(2);
    // Unset means "no operator opinion" — the planner then uses every eligible card.
    expect(parseCliArgs(['--address', ADDR]).settings.llmMaxInstances).toBeNull();
    expect(parseCliArgs(['--address', ADDR, '--llm-max-instances', '0']).errors)
      .toContain('invalid --llm-max-instances: 0 (must be a positive integer)');
    expect(parseCliArgs(['--address', ADDR, '--llm-max-instances', 'two']).errors)
      .toContain('invalid --llm-max-instances: two (must be a positive integer)');
  });

  test('unknown mode is rejected with choices', () => {
    const r = parseCliArgs(['--address', ADDR, '--mode', 'turbo']);
    expect(r.errors).toContain('unknown mode: turbo (choices: mining, llm, auto)');
  });

  test('llm-only mode does not require a payout address', () => {
    const r = parseCliArgs(['--mode', 'llm']);
    expect(r.errors).toEqual([]);
    expect(r.settings.address).toBe('');
    expect(r.settings.mode).toBe('llm');
  });

  test('both/auto still require a payout address', () => {
    expect(parseCliArgs(['--mode', 'both']).errors)
      .toContain('--address is required (your prl1p… payout address)');
    expect(parseCliArgs(['--mode', 'auto']).errors)
      .toContain('--address is required (your prl1p… payout address)');
  });

  test('an invalid address is still rejected in llm mode', () => {
    const r = parseCliArgs(['--mode', 'llm', '--address', 'nope123']);
    expect(r.errors).toContain('invalid Pearl address: nope123');
  });

  test('--llm-binary and --llm-model are captured', () => {
    const s = parseCliArgs([
      '--mode', 'both', '--address', ADDR,
      '--llm-binary', '/opt/llama-server', '--llm-model', '/models/m.gguf',
    ]).settings;
    expect(s.llmBinary).toBe('/opt/llama-server');
    expect(s.llmModel).toBe('/models/m.gguf');
  });
});

describe('buildSettings — direct', () => {
  test('collects errors into the provided array; passes through report/update', () => {
    const errors = [];
    const s = buildSettings({}, errors, true, false);
    expect(s.address).toBe('');
    expect(s.report).toBe(true);
    expect(s.update).toBe(false);
    expect(errors.length).toBeGreaterThan(0);
  });
});

describe('metadata', () => {
  test('USAGE mentions the required address flag', () => {
    expect(USAGE).toContain('--address');
  });

  test('VALUE_FLAGS includes the value-taking options', () => {
    expect(VALUE_FLAGS.has('--address')).toBe(true);
    expect(VALUE_FLAGS.has('--help')).toBe(false);
  });
});

describe('--gate-port', () => {
  test('accepts a port', () => {
    expect(parseCliArgs(['--address', ADDR, '--gate-port', '9000']).settings.gatePort).toBe(9000);
  });
  test('accepts 0, which asks the OS to pick (used by tests)', () => {
    expect(parseCliArgs(['--address', ADDR, '--gate-port', '0']).settings.gatePort).toBe(0);
  });
  test('rejects a non-port', () => {
    const r = parseCliArgs(['--address', ADDR, '--gate-port', '99999']);
    expect(r.errors.join(' ')).toContain('invalid --gate-port');
  });
  test('rejects an empty value instead of reading it as port 0', () => {
    for (const v of ['', '  ']) {
      const r = parseCliArgs(['--address', ADDR, '--gate-port', v]);
      expect(r.errors.join(' ')).toContain('invalid --gate-port');
    }
  });
  test('is null when not given, so config decides', () => {
    expect(parseCliArgs(['--address', ADDR]).settings.gatePort).toBeNull();
  });
  // llm mode serves through a gate on this port and --gate-host too. The help
  // used to call it the auto-mode gate, used only when auto is demand-driven.
  // Auto mode with the model beside the miner has one too since issue #308.
  test('the help says llm mode has a gate too', () => {
    expect(USAGE).toContain('runs whenever a local LLM does: in llm mode and');
    expect(USAGE).not.toContain('unless the LLM');
    expect(USAGE).not.toContain('auto-mode gate');
    expect(USAGE).not.toContain('Only used when auto mode is demand-driven');
  });
});

describe('--mode help', () => {
  // 'both' is read as auto (llmMode.normalizeMode), but is no longer a mode.
  test('lists "both" only as the old name for "auto"', () => {
    expect(USAGE).toContain('Compute mode: mining/llm/auto (default: auto).');
    expect(USAGE).toContain('"both" is the old name for "auto" and still works.');
    expect(USAGE).not.toContain('"both"/"auto"');
  });
});

describe('--gate-host', () => {
  const errs = () => [];

  test('defaults to null, letting the gate pick loopback', () => {
    expect(buildSettings({}, errs(), true, false).gateHost).toBeNull();
  });

  test('carries an explicit bind address through', () => {
    expect(buildSettings({ '--gate-host': '0.0.0.0' }, errs(), true, false).gateHost).toBe('0.0.0.0');
  });

  test('trims the value', () => {
    expect(buildSettings({ '--gate-host': '  1.2.3.4 ' }, errs(), true, false).gateHost).toBe('1.2.3.4');
  });

  test('rejects an empty value rather than reading it as all interfaces', () => {
    // `--gate-host ""` meaning 0.0.0.0 would be the opposite of what someone
    // clearing the setting expects.
    const errors = [];
    buildSettings({ '--gate-host': '   ' }, errors, true, false);
    expect(errors.join(' ')).toContain('--gate-host');
  });

  test('is listed in the usage text', () => {
    expect(USAGE).toContain('--gate-host');
  });
});

describe('--gate-quiet', () => {
  const errs = () => [];

  test('defaults to null, letting the product default stand', () => {
    expect(buildSettings({}, errs(), true, false).gateQuietMs).toBeNull();
  });

  test('seconds in, milliseconds out', () => {
    expect(buildSettings({ '--gate-quiet': '600' }, errs(), true, false).gateQuietMs).toBe(600000);
    expect(buildSettings({ '--gate-quiet': '1.5' }, errs(), true, false).gateQuietMs).toBe(1500);
  });

  // A rig dedicated to inference wants the model resident, full stop. Releasing
  // it drops the prompt cache, so the next turn re-prefills the whole context.
  test('0 means never hand the card back', () => {
    expect(buildSettings({ '--gate-quiet': '0' }, errs(), true, false).gateQuietMs).toBe(Infinity);
  });

  test('rejects a negative or non-numeric value', () => {
    for (const bad of ['-1', 'soon', '']) {
      const errors = [];
      buildSettings({ '--gate-quiet': bad }, errors, true, false);
      expect(errors.join(' ')).toContain('--gate-quiet');
    }
  });

  test('is listed in the usage text', () => {
    expect(USAGE).toContain('--gate-quiet');
  });

  test('takes a value, so the next argv item is not read as a flag', () => {
    const { settings } = parseCliArgs(['-a', ADDR, '--gate-quiet', '300', '--no-report']);
    expect(settings.gateQuietMs).toBe(300000);
  });
});

describe('--mine-mem-clock', () => {
  const errs = () => [];

  // Null is "not given": the RTX 5090 default then applies (shared/memClock).
  test('is null unless given', () => {
    expect(buildSettings({}, errs(), true, false).mineMemClockMhz).toBeNull();
  });

  // The way to turn the RTX 5090 default off. An empty value is not 0: a
  // flight sheet with `--mine-mem-clock ""` has lost its number, not asked for
  // the driver's clock.
  test('0 means leave the driver\'s clock, and only a real 0 does', () => {
    expect(buildSettings({ '--mine-mem-clock': '0' }, errs(), true, false).mineMemClockMhz).toBe(0);
    expect(buildSettings({ '--mine-mem-clock': ' 0 ' }, errs(), true, false).mineMemClockMhz).toBe(0);
    expect(parseCliArgs(['-a', ADDR, '--mine-mem-clock=0']).settings.mineMemClockMhz).toBe(0);
    const errors = [];
    expect(buildSettings({ '--mine-mem-clock': '' }, errors, true, false).mineMemClockMhz).toBeNull();
    expect(errors).toContain('invalid --mine-mem-clock:  (must be 0, auto, or a whole number of MHz, 100-30000)');
  });

  test('carries a clock in MHz through', () => {
    expect(buildSettings({ '--mine-mem-clock': '7001' }, errs(), true, false).mineMemClockMhz).toBe(7001);
    expect(buildSettings({ '--mine-mem-clock': ' 405 ' }, errs(), true, false).mineMemClockMhz).toBe(405);
  });

  // The range catches the unit mistakes: `7` meaning 7 GHz, `7001000` meaning
  // kHz. Either would go straight to nvidia-smi as a clock no card runs at.
  test('rejects anything that is not a plausible whole number of MHz', () => {
    for (const bad of ['', ' ', '7', '99', '30001', '7001000', '7001.5', '-7001', 'fast']) {
      const errors = [];
      const s = buildSettings({ '--mine-mem-clock': bad }, errors, true, false);
      expect(errors).toContain('invalid --mine-mem-clock: ' + bad + ' (must be 0, auto, or a whole number of MHz, 100-30000)');
      expect(s.mineMemClockMhz).toBeNull();
    }
  });

  test('accepts the edges of the range', () => {
    expect(buildSettings({ '--mine-mem-clock': '100' }, errs(), true, false).mineMemClockMhz).toBe(100);
    expect(buildSettings({ '--mine-mem-clock': '30000' }, errs(), true, false).mineMemClockMhz).toBe(30000);
  });

  test('takes a value, in either form', () => {
    expect(parseCliArgs(['-a', ADDR, '--mine-mem-clock', '7001', '--no-report']).settings.mineMemClockMhz).toBe(7001);
    expect(parseCliArgs(['-a', ADDR, '--mine-mem-clock=7001']).settings.mineMemClockMhz).toBe(7001);
    expect(parseCliArgs(['-a', ADDR, '--mine-mem-clock']).errors).toContain('missing value for --mine-mem-clock');
  });

  // The flag's help has to carry the reason to use it, the value to use, and
  // what it needs -- nobody reads a README before a flight sheet. An RTX 5090
  // tries the lock by default, so it also has to say that, that the lock is
  // kept only if it is faster, that a number skips the trial, how to turn it
  // off, and not claim a measurement for any card but the one measured.
  test('is documented with the number, the default, the off switch and the requirement', () => {
    expect(VALUE_FLAGS.has('--mine-mem-clock')).toBe(true);
    expect(USAGE).toContain('--mine-mem-clock <MHz>');
    expect(USAGE).toContain('7001');
    expect(USAGE).toContain('NOPASSWD');
    expect(USAGE).toMatch(/while it mines, with no trial\./);
    expect(USAGE).toMatch(/Default: an RTX\s+5090 tries 7001 for five minutes and keeps it\s+only if it mines faster/);
    expect(USAGE).toMatch(/0 leaves/);
    expect(USAGE).toMatch(/A trial's answer is remembered\s+for a week\./);
    expect(USAGE).toMatch(/Only one\s+5090 has been measured/);
  });

  // "five minutes" is the trial's four turns (shared/memClockTrial).
  test('quotes the trial\'s real length', () => {
    const { TURN_MS, TURNS } = require('../src/shared/memClockTrial');
    expect(TURN_MS * TURNS.length).toBe(5 * 60 * 1000);
  });
});

// The core clock offset trial (shared/coreOffset). Its one value is auto: an
// offset is only set once the trial has checked it on that card.
describe('--mine-core-offset', () => {
  const errs = () => [];

  // Off unless asked for.
  test('is null unless given', () => {
    expect(buildSettings({}, errs(), true, false).mineCoreOffset).toBeNull();
    expect(parseCliArgs(['-a', ADDR]).settings.mineCoreOffset).toBeNull();
  });

  test('takes auto, in any case, and 0 for off', () => {
    expect(buildSettings({ '--mine-core-offset': 'auto' }, errs(), true, false).mineCoreOffset).toBe('auto');
    expect(buildSettings({ '--mine-core-offset': ' AUTO ' }, errs(), true, false).mineCoreOffset).toBe('auto');
    expect(buildSettings({ '--mine-core-offset': '0' }, errs(), true, false).mineCoreOffset).toBe(0);
  });

  test('refuses a number of MHz, and anything else', () => {
    for (const bad of ['', '150', '+100', '50', 'on']) {
      const errors = [];
      const s = buildSettings({ '--mine-core-offset': bad }, errors, true, false);
      expect(errors).toContain('invalid --mine-core-offset: ' + bad + ' (must be auto or 0)');
      expect(s.mineCoreOffset).toBeNull();
    }
  });

  test('takes a value, in either form', () => {
    expect(parseCliArgs(['-a', ADDR, '--mine-core-offset', 'auto', '--no-report']).settings.mineCoreOffset).toBe('auto');
    expect(parseCliArgs(['-a', ADDR, '--mine-core-offset=auto']).settings.mineCoreOffset).toBe('auto');
    expect(parseCliArgs(['-a', ADDR, '--mine-core-offset']).errors).toContain('missing value for --mine-core-offset');
  });

  // The help has to say what it does to the card and how little was measured:
  // nobody reads a README before a flight sheet.
  test('is documented with its steps, its default, what was measured, the rights and the risk', () => {
    expect(VALUE_FLAGS.has('--mine-core-offset')).toBe(true);
    expect(USAGE).toContain('--mine-core-offset <auto|0>');
    expect(USAGE).toMatch(/\+50,\s+\+100, then \+150 MHz/);
    expect(USAGE).toMatch(/Default: 0, off/);
    expect(USAGE).toMatch(/only one RTX 4090 has\s+been measured/);
    expect(USAGE).toMatch(/above the\s+clock its maker set/);
    expect(USAGE).toMatch(/can crash the driver or the PC/);
    expect(USAGE).toMatch(/Needs root, or\s+administrator rights on Windows/);
    expect(USAGE).toMatch(/skipped while an LLM\s+co-runs with it/);
  });
});

// How a card's search thread waits between launches (PEARL_WAIT in the CUDA core).
describe('--gpu-wait', () => {
  test('is unset by default', () => {
    expect(parseCliArgs(['-a', ADDR]).settings.gpuWait).toBeNull();
  });

  test('takes block, poll or spin, in any case', () => {
    for (const [arg, want] of [['block', 'block'], [' SPIN ', 'spin'], ['--gpu-wait=poll', 'poll']]) {
      const argv = arg.startsWith('--') ? ['-a', ADDR, arg] : ['-a', ADDR, '--gpu-wait', arg];
      const r = parseCliArgs(argv);
      expect([arg, r.errors, r.settings.gpuWait]).toEqual([arg, [], want]);
    }
  });

  test('anything else is an error that lists the choices', () => {
    const r = parseCliArgs(['-a', ADDR, '--gpu-wait', 'yield']);
    expect(r.errors).toEqual(['invalid --gpu-wait: yield (choices: block, poll, spin)']);
    expect(r.settings.gpuWait).toBeNull();
    expect(parseCliArgs(['-a', ADDR, '--gpu-wait']).errors).toEqual(['missing value for --gpu-wait']);
  });

  test('is listed in the usage text', () => {
    expect(USAGE).toContain('--gpu-wait <how>');
  });
});

// The rotation fold (shared/foldCheck): a second kernel for RTX 30, 40 and 50 cards, on by default.
describe('--rotation-fold and --no-rotation-fold', () => {
  // null is "nothing said": the CLI turns it into on, unless the rig set PEARL_FOLD_ROT=0 (earnCli.test.js).
  test('nothing said is null, the flag true, --no-rotation-fold false', () => {
    expect(parseCliArgs(['-a', ADDR]).settings.rotationFold).toBeNull();
    const r = parseCliArgs(['-a', ADDR, '--rotation-fold', '--worker', 'rig01']);
    expect([r.errors, r.settings.rotationFold, r.settings.worker]).toEqual([[], true, 'rig01']);
    const off = parseCliArgs(['-a', ADDR, '--no-rotation-fold']);
    expect([off.errors, off.settings.rotationFold]).toEqual([[], false]);
  });

  test('both together is an error', () => {
    const r = parseCliArgs(['-a', ADDR, '--rotation-fold', '--no-rotation-fold']);
    expect([r.errors, r.settings.rotationFold]).toEqual([['--rotation-fold and --no-rotation-fold together: pick one'], null]);
  });

  // `--rotation-fold=0` read as "on" would be the opposite of what was typed.
  test('take no value', () => {
    for (const flag of ['--rotation-fold', '--no-rotation-fold']) {
      for (const arg of [flag + '=0', flag + '=1', flag + '=']) {
        const r = parseCliArgs(['-a', ADDR, arg]);
        expect([arg, r.errors, r.settings.rotationFold]).toEqual([arg, [flag + ' takes no value'], null]);
      }
    }
  });

  test('the usage text says it is on by default, what it costs, and how to turn it off', () => {
    const at = USAGE.indexOf('      --no-rotation-fold ');
    const text = USAGE.slice(at, USAGE.indexOf('      --xmr-address')).replace(/\s+/g, ' ');
    expect(at).toBeGreaterThan(0);
    for (const part of [
      'Turn off the rotation fold, the second kernel RTX 30, 40 and 50 cards mine on by default.',
      '2.7% to 9.7% faster than the normal kernel on every RTX 30, 40 and 50 PC we measured',
      'about 1.3 GB more card memory',
      'If the card is not an RTX 30, 40 or 50',
      'checks 24 of the fold\'s hits on the CPU before it trusts it, and every share after that',
      'the card mines on the normal kernel',
      'In the desktop app: LLMJOB_ROTATION_FOLD=0 in its environment',
      '--rotation-fold turns it on over that.',
    ]) expect(text).toContain(part);
  });
});

// Which cards mine. HiveOS's h-config.sh writes this from the cards turned off
// there, so a bad value has to be loud, not read as "every card".
// Which core loads; HiveOS's Extra config takes flags, not environment variables.
describe('--core', () => {
  test('is unset by default', () => {
    expect(parseCliArgs(['-a', ADDR]).settings.core).toBeNull();
  });

  test('takes amd, cu12 or cu13, in any case', () => {
    for (const [arg, want] of [['amd', 'amd'], [' AMD ', 'amd'], ['cu12', 'cu12'], ['--core=cu13', 'cu13']]) {
      const argv = arg.startsWith('--') ? ['-a', ADDR, arg] : ['-a', ADDR, '--core', arg];
      const r = parseCliArgs(argv);
      expect([arg, r.errors, r.settings.core]).toEqual([arg, [], want]);
    }
  });

  test('anything else is an error that lists the choices', () => {
    const r = parseCliArgs(['-a', ADDR, '--core', 'rocm']);
    expect(r.errors).toEqual(['invalid --core: rocm (choices: cu12, cu13, amd, intel)']);
    expect(r.settings.core).toBeNull();
    expect(parseCliArgs(['-a', ADDR, '--core']).errors).toEqual(['missing value for --core']);
  });
});

describe('--gpu-index', () => {
  test('not given: every card (null)', () => {
    expect(parseCliArgs(['-a', ADDR]).settings.gpuIndices).toBeNull();
  });

  test('a card or a comma list, in either form, sorted and deduplicated', () => {
    expect(parseCliArgs(['-a', ADDR, '--gpu-index', '1']).settings.gpuIndices).toEqual([1]);
    expect(parseCliArgs(['-a', ADDR, '--gpu-index=2,0']).settings.gpuIndices).toEqual([0, 2]);
    expect(parseCliArgs(['-a', ADDR, '--gpu-index', '0,2,0']).settings.gpuIndices).toEqual([0, 2]);
    expect(parseCliArgs(['-a', ADDR, '--gpu-index', ' 0 , 2 ']).settings.gpuIndices).toEqual([0, 2]);
  });

  test('none: an empty list', () => {
    const r = parseCliArgs(['-a', ADDR, '--gpu-index=none']);
    expect(r.errors).toEqual([]);
    expect(r.settings.gpuIndices).toEqual([]);
  });

  test('empty, or not card numbers: an error that says what it takes', () => {
    expect(parseCliArgs(['-a', ADDR, '--gpu-index=']).errors)
      .toContain('invalid --gpu-index:  (must not be empty)');
    expect(parseCliArgs(['-a', ADDR, '--gpu-index', 'GPU-1a2b']).errors).toContain(
      'invalid --gpu-index: GPU-1a2b (give GPU numbers from nvidia-smi separated by commas, such as 0,2, or none)');
    expect(parseCliArgs(['-a', ADDR, '--gpu-index', '0,']).errors[0]).toMatch(/^invalid --gpu-index: 0, /);
    expect(parseCliArgs(['-a', ADDR, '--gpu-index']).errors).toContain('missing value for --gpu-index');
  });

  // The user's Extra config comes after h-config.sh's flags, and a repeated
  // flag keeps its last value.
  test('given twice, the last one wins', () => {
    expect(parseCliArgs(['-a', ADDR, '--gpu-index=0,2', '--gpu-index', '1']).settings.gpuIndices).toEqual([1]);
  });

  test('is in the help, with the list form, none, and the variable', () => {
    expect(VALUE_FLAGS.has('--gpu-index')).toBe(true);
    expect(USAGE).toContain('--gpu-index <list>');
    expect(USAGE).toMatch(/such as\s+0,2, or "none" for no GPU/);
    expect(USAGE).toContain('PEARL_GPU_INDEX');
  });
});

// Quantus on the GPUs instead of Pearl: --coin quantus, off by default.
describe('--coin and the Quantus flags', () => {
  // An address made from 32 zero bytes (shared/quantus/address).
  const QTC = 'qzjTEdq3Wd1d98kaeE1RTDPBBYBfY6XpfCtaLq97wmfcACqCd';

  test('Pearl by default, with no Quantus settings', () => {
    const r = parseCliArgs(['-a', ADDR]);
    expect(r.errors).toEqual([]);
    expect(r.settings).toMatchObject({ coin: 'pearl', quantusAddress: null, quantusEndpoint: null });
  });

  test('--coin quantus takes a Quantus address and needs no Pearl one', () => {
    const r = parseCliArgs(['--coin', 'Quantus', '--quantus-address', QTC, '--quantus-pool', 'stratum+tcp://qtc-us.kryptex.network:7049']);
    expect(r.errors).toEqual([]);
    expect(r.settings).toMatchObject({ coin: 'quantus', quantusAddress: QTC, quantusEndpoint: 'qtc-us.kryptex.network:7049', address: '' });
  });

  test('--coin quantus without a Quantus address, or with a bad one, is an error', () => {
    expect(parseCliArgs(['--coin', 'quantus']).errors)
      .toEqual(['--quantus-address is required with --coin quantus (your qz… payout address)']);
    expect(parseCliArgs(['--coin', 'quantus', '--quantus-address', 'qzabc']).errors)
      .toEqual(['invalid Quantus address: qzabc (wrong length)']);
  });

  test('an unknown coin, and quantus with --mode llm, are errors', () => {
    expect(parseCliArgs(['-a', ADDR, '--coin', 'btc']).errors).toEqual(['invalid --coin: btc (choices: pearl, quantus)']);
    expect(parseCliArgs(['--coin', 'quantus', '--quantus-address', QTC, '--mode', 'llm']).errors)
      .toEqual(['--coin quantus mines, and --mode llm runs no miner: leave one out']);
  });

  // The Quantus address is the backup for cards Pearl's FP8 fork drops, and
  // what a card set to Quantus mines to, so a Pearl rig keeps it.
  test('the Quantus flags are kept on a rig that mines Pearl, which still mines Pearl', () => {
    const r = parseCliArgs(['-a', ADDR, '--quantus-address', QTC, '--quantus-pool', 'qtc-us.kryptex.network:7049']);
    expect(r.errors).toEqual([]);
    expect(r.settings.warnings).toEqual([]);
    expect(r.settings).toMatchObject({
      coin: 'pearl', quantusAddress: QTC, quantusEndpoint: 'qtc-us.kryptex.network:7049', quantusEndpointFrom: '--quantus-pool',
      cardCoins: null,
    });
    expect(parseCliArgs(['-a', ADDR, '--quantus-address', 'qzabc']).errors[0]).toMatch(/^invalid Quantus address: qzabc/);
  });

  test('--card-coin gives single cards a coin, and each coin picked needs its address', () => {
    const r = parseCliArgs(['-a', ADDR, '--quantus-address', QTC, '--card-coin', '0:pearl,2:quantus']);
    expect(r.errors).toEqual([]);
    expect(r.settings.cardCoins).toEqual({ 0: 'pearl', 2: 'quantus' });
    expect(parseCliArgs(['--coin', 'quantus', '--quantus-address', QTC, '-a', ADDR, '--card-coin=1:pearl']).settings.cardCoins)
      .toEqual({ 1: 'pearl' });
    expect(parseCliArgs(['-a', ADDR, '--card-coin', '0:doge']).errors)
      .toEqual(['invalid --card-coin: expected <card>:<coin> pairs such as 0:pearl,1:quantus, got "0:doge"']);
    expect(parseCliArgs(['-a', ADDR, '--card-coin', '1:quantus']).errors)
      .toEqual(['--card-coin sets a card to Quantus, which needs --quantus-address (your qz… payout address)']);
    expect(parseCliArgs(['--coin', 'quantus', '--quantus-address', QTC, '--card-coin', '0:pearl']).errors)
      .toEqual(['--card-coin sets a card to Pearl, which needs --address (your prl1p… payout address)']);
    // A card set to the coin it already mines needs nothing more.
    expect(parseCliArgs(['-a', ADDR, '--card-coin', '0:pearl']).settings.cardCoins).toEqual({ 0: 'pearl' });
    const llm = parseCliArgs(['--mode', 'llm', '--card-coin', '0:quantus']);
    expect(llm.errors).toEqual([]);
    expect(llm.settings.warnings).toEqual(['--card-coin does nothing with --mode llm: no card mines']);
    expect(llm.settings.cardCoins).toBeNull();
    expect(USAGE).toContain('--card-coin <list>');
  });

  // Under HiveOS (--hive-pool-url, from h-config.sh) the flight sheet's Pool URL
  // is the Quantus pool when the rig mines Quantus.
  const QBASE = ['--coin', 'quantus', '--quantus-address', QTC];

  test('Pool URL: another Quantus pool is mined on, and Pearl\'s pool is left alone', () => {
    const r = parseCliArgs(QBASE.concat('--hive-pool-url=stratum+tcp://qtc-us.kryptex.network:7049'));
    expect(r.errors).toEqual([]);
    expect(r.settings).toMatchObject({
      quantusEndpoint: 'qtc-us.kryptex.network:7049', quantusEndpointFrom: 'pool-url', endpoint: null, endpointFrom: null,
    });
    expect(r.settings.poolUrl.kind).toBe('pool');
    // The same as --quantus-pool, but for where it came from.
    const viaFlag = parseCliArgs(QBASE.concat('--quantus-pool', 'qtc-us.kryptex.network:7049')).settings;
    expect(viaFlag.quantusEndpointFrom).toBe('--quantus-pool');
    expect(Object.assign({}, r.settings, { quantusEndpointFrom: null, poolUrl: null }))
      .toEqual(Object.assign({}, viaFlag, { quantusEndpointFrom: null, poolUrl: null }));
  });

  test('Pool URL: a HeroMiners Quantus address, another coin\'s pool, or nothing usable leaves HeroMiners\' region to the miner', () => {
    for (const [url, kind] of [['us.quantus.herominers.com:1155', 'herominers'], ['us.pearl.herominers.com:1200', 'other-coin'],
      ['prl-us.kryptex.network:7048', 'other-coin'], ['%URL%', 'bad'], ['', 'none']]) {
      const r = parseCliArgs(QBASE.concat('--hive-pool-url=' + url));
      expect(r.errors).toEqual([]);
      expect(r.settings).toMatchObject({ quantusEndpoint: null, quantusEndpointFrom: null, endpoint: null, regionProvided: false });
      expect(r.settings.poolUrl.kind).toBe(kind);
    }
  });

  test('Pool URL: --quantus-pool beats it, in either order', () => {
    for (const argv of [
      QBASE.concat('--hive-pool-url=qtc-us.kryptex.network:7049', '--quantus-pool', 'pool.example:3333'),
      QBASE.concat('--quantus-pool', 'pool.example:3333', '--hive-pool-url=qtc-us.kryptex.network:7049'),
    ]) {
      const r = parseCliArgs(argv);
      expect(r.errors).toEqual([]);
      expect(r.settings).toMatchObject({ quantusEndpoint: 'pool.example:3333', quantusEndpointFrom: '--quantus-pool' });
    }
    // A bad --quantus-pool is still an error: Pool URL does not stand in for it.
    const bad = parseCliArgs(QBASE.concat('--quantus-pool', 'pool.example', '--hive-pool-url=qtc-us.kryptex.network:7049'));
    expect(bad.errors).toEqual(['invalid --quantus-pool: pool.example (expected host:port, such as qtc-us.kryptex.network:7049)']);
    expect(bad.settings).toMatchObject({ quantusEndpoint: null, quantusEndpointFrom: null });
  });

  test('Pool URL on a Pearl rig is Pearl\'s, as before', () => {
    const r = parseCliArgs(['-a', ADDR, '--hive-pool-url=qtc-us.kryptex.network:7049']);
    expect(r.settings).toMatchObject({
      endpoint: 'qtc-us.kryptex.network:7049', endpointFrom: 'pool-url', quantusEndpoint: null, quantusEndpointFrom: null,
    });
  });

  test('--quantus-pool without a valid port is an error', () => {
    expect(parseCliArgs(['--coin', 'quantus', '--quantus-address', QTC, '--quantus-pool', 'qtc-us.kryptex.network']).errors)
      .toEqual(['invalid --quantus-pool: qtc-us.kryptex.network (expected host:port, such as qtc-us.kryptex.network:7049)']);
  });

  test('the help says what it is and that it is experimental', () => {
    expect(COINS).toEqual(['pearl', 'quantus']);
    expect(USAGE).toContain('--coin <coin>        What the GPUs mine: pearl (default) or quantus.');
    expect(USAGE).toContain('Quantus (QTC) is experimental');
  });
});

// earn/README.md has a copy of the usage. It listed flags that had been
// removed (--difficulty, --binary) for several releases, so check it against
// what the parser takes and what --help lists.
describe('the README\'s usage block', () => {
  // Option rows only: "  -a, --address <…>" or "      --mode <…>".
  const flagsIn = (text) => {
    const flags = [];
    for (const line of text.split('\n')) {
      const m = line.match(/^ {2}(?:(-[a-z]), )? *(--[a-z][a-z0-9-]*)/);
      if (m) flags.push({ short: m[1] || null, long: m[2] });
    }
    return flags;
  };
  // A Windows checkout has CRLF line endings (core.autocrlf), and the block
  // match and the row match below both split on '\n'.
  const readme = fs.readFileSync(path.join(__dirname, '..', 'README.md'), 'utf8').replace(/\r\n/g, '\n');
  const block = readme.match(/```\nUsage: llmjob-earn-cli [\s\S]*?```/);
  const documented = block ? flagsIn(block[0]) : [];

  test('is there, and lists options', () => {
    expect(block).not.toBeNull();
    expect(documented.length).toBeGreaterThan(10);
  });

  test('names only flags the CLI takes, with the right short forms', () => {
    for (const { short, long } of documented) {
      expect(parseCliArgs([long]).errors).not.toContain('unknown option: ' + long);
      if (short) expect(ALIASES[short]).toBe(long);
    }
  });

  test('lists every flag --help lists', () => {
    const names = documented.map((f) => f.long);
    for (const { long } of flagsIn(USAGE)) expect(names).toContain(long);
  });
});

// NEB: its own flags, and its cards out of --card-coin.
describe('NEB', () => {
  const NEB = 'neb1kwgy6lnm774h2cckdag40sj6sw25cpustla0gu5e37n0mn30wnzsjvwr4n';
  const QZ = 'qzjTEdq3Wd1d98kaeE1RTDPBBYBfY6XpfCtaLq97wmfcACqCd';

  test('off by default', () => {
    expect(parseCliArgs(['-a', ADDR]).settings).toMatchObject({ nebAddress: null, nebEndpoint: null, nebDataset: null, nebCards: null });
  });

  test('--card-coin N:neb gives cards to NEB and leaves the other pairs to the coin plan', () => {
    const r = parseCliArgs(['-a', ADDR, '--neb-address', ' ' + NEB + ' ', '--quantus-address', QZ, '--card-coin', '2:neb, 0:quantus,1=NEB,2:neb']);
    expect(r.errors).toEqual([]);
    expect(r.settings).toMatchObject({ nebAddress: NEB, nebCards: [1, 2], cardCoins: { 0: 'quantus' }, nebEndpoint: null, nebDataset: null });
    const only = parseCliArgs(['-a', ADDR, '--neb-address', NEB, '--card-coin', '0:neb']);
    expect(only.settings).toMatchObject({ nebCards: [0], cardCoins: null });
    // Nothing for NEB: as before.
    expect(parseCliArgs(['-a', ADDR, '--card-coin', '0:pearl']).settings).toMatchObject({ nebCards: null, cardCoins: { 0: 'pearl' } });
  });

  test('NEB cards need no Pearl address; without them it is still required', () => {
    const r = parseCliArgs(['--neb-address', NEB, '--card-coin', '0:neb']);
    expect(r.errors).toEqual([]);
    expect(r.settings).toMatchObject({ address: '', nebCards: [0] });
    expect(parseCliArgs(['--neb-address', NEB]).errors).toEqual(['--address is required (your prl1p… payout address)']);
    expect(parseCliArgs(['--card-coin', '0:neb']).errors).toEqual([
      '--address is required (your prl1p… payout address)',
      '--card-coin sets a card to NEB, which needs --neb-address (your neb1… payout address)',
    ]);
  });

  test('what it refuses', () => {
    expect(parseCliArgs(['-a', ADDR, '--neb-address', 'neb1nope']).errors).toEqual(['invalid NEB address: neb1nope (expected a neb1… address of 62 characters)']);
    expect(parseCliArgs(['-a', ADDR, '--card-coin', '1:neb']).errors)
      .toEqual(['--card-coin sets a card to NEB, which needs --neb-address (your neb1… payout address)']);
    expect(parseCliArgs(['--coin', 'quantus', '--quantus-address', QZ, '--neb-address', NEB, '--card-coin', '1:neb']).errors)
      .toEqual(['--card-coin cannot put a card on NEB beside --coin quantus yet']);
    expect(parseCliArgs(['-a', ADDR, '--neb-address', NEB, '--card-coin', '1:neb,0:doge']).errors)
      .toEqual(['invalid --card-coin: expected <card>:<coin> pairs such as 0:pearl,1:quantus, got "0:doge"']);
    expect(parseCliArgs(['-a', ADDR, '--neb-pool', 'nope']).errors).toEqual(['invalid --neb-pool: nope (expected host:port, such as neb.rabidmining.com:3470)']);
    const llm = parseCliArgs(['--mode', 'llm', '--neb-address', NEB, '--card-coin', '0:neb']);
    expect(llm.settings.warnings).toEqual(['--card-coin does nothing with --mode llm: no card mines']);
    expect(llm.settings.nebCards).toBeNull();
  });

  test('--neb-pool and --neb-dataset', () => {
    const r = parseCliArgs(['-a', ADDR, '--neb-pool', 'pool.example:3470', '--neb-dataset', ' /data/neb-datasets.bin ']);
    expect(r.errors).toEqual([]);
    expect(r.settings).toMatchObject({ nebEndpoint: 'pool.example:3470', nebDataset: '/data/neb-datasets.bin' });
    expect(parseCliArgs(['-a', ADDR, '--neb-dataset', ' ']).settings.nebDataset).toBeNull();
    for (const flag of ['--neb-address <neb1…>', '--neb-pool <host:port>', '--neb-dataset <file>']) expect(USAGE).toContain(flag);
  });

  test('NEB and Pearl on one card: --card-coin N:neb+pearl, or --neb-swap for every Pearl card', () => {
    expect(parseCliArgs(['-a', ADDR]).settings.nebSwap).toBeNull();
    const r = parseCliArgs(['-a', ADDR, '--neb-address', NEB, '--card-coin', '1:neb+pearl,0:neb,2:pearl']);
    expect(r.errors).toEqual([]);
    expect(r.settings).toMatchObject({ nebSwap: [1], nebCards: [0], cardCoins: { 2: 'pearl' } });
    const only = parseCliArgs(['-a', ADDR, '--neb-address', NEB, '--card-coin', '0:neb+pearl']);
    expect(only.settings).toMatchObject({ nebSwap: [0], nebCards: null, cardCoins: null });
    expect(parseCliArgs(['-a', ADDR, '--neb-address', NEB, '--neb-swap']).settings).toMatchObject({ nebSwap: true, nebCards: null });
    expect(parseCliArgs(['-a', ADDR, '--neb-address', NEB, '--neb-swap=1']).errors).toEqual(['--neb-swap takes no value']);
    expect(USAGE).toContain('--neb-swap');
  });

  test('NEB and Pearl on one card: what it needs', () => {
    expect(parseCliArgs(['-a', ADDR, '--neb-swap']).errors)
      .toEqual(['NEB and Pearl on one card needs --neb-address (your neb1… payout address)']);
    expect(parseCliArgs(['--neb-address', NEB, '--card-coin', '0:neb+pearl']).errors).toEqual([
      '--address is required (your prl1p… payout address)',
      'NEB and Pearl on one card needs --address (your prl1p… payout address)',
    ]);
    expect(parseCliArgs(['--coin', 'quantus', '--quantus-address', QZ, '-a', ADDR, '--neb-address', NEB, '--neb-swap']).errors)
      .toEqual(['NEB and Pearl on one card cannot run beside --coin quantus']);
    const llm = parseCliArgs(['--mode', 'llm', '--neb-address', NEB, '--neb-swap']);
    expect(llm.settings.warnings).toEqual(['--neb-swap and neb+pearl do nothing with --mode llm: no card mines']);
    expect(llm.settings.nebSwap).toBeNull();
  });
});

// Monero on the CPU: off unless an address is given.
describe('--xmr-address / --cpu-threads', () => {
  const XMR = '87wTMj88rEGV3BFiYXJc2UHeTGmHikMRWAvAskmPgaF3PZxuxonkKaJZsprNmuhM1Aca7P6UbyatGFHkQfUTYgoNN1JxND9';

  test('off by default', () => {
    const s = parseCliArgs(['-a', ADDR]).settings;
    expect(s.xmrAddress).toBeNull();
    expect(s.cpuThreads).toBeNull();
  });

  test('an address turns it on with the default thread count; a count can be given', () => {
    expect(parseCliArgs(['-a', ADDR, '--xmr-address', ' ' + XMR + ' ']).settings).toMatchObject({ xmrAddress: XMR, cpuThreads: null });
    const r = parseCliArgs(['-a', ADDR, '--xmr-address=' + XMR, '--cpu-threads', '6']);
    expect(r.errors).toEqual([]);
    expect(r.settings.cpuThreads).toBe(6);
    expect(parseCliArgs(['-a', ADDR, '--xmr-address', XMR, '--cpu-threads', '0']).settings.cpuThreads).toBe(0);
  });

  test('a bad address says why', () => {
    const r = parseCliArgs(['-a', ADDR, '--xmr-address', XMR.slice(0, -1) + '8']);
    expect(r.errors).toEqual(['invalid Monero address: ' + XMR.slice(0, -1) + '8 (the checksum does not match: check for a typo)']);
    expect(r.settings.xmrAddress).toBeNull();
  });

  test('a bad thread count, or one with no address to pay', () => {
    for (const bad of ['', '-1', '2.5', 'all']) {
      const r = parseCliArgs(['-a', ADDR, '--xmr-address', XMR, '--cpu-threads=' + bad]);
      expect(r.errors).toEqual(['invalid --cpu-threads: ' + bad + ' (must be 0 or more)']);
      expect(r.settings.cpuThreads).toBeNull();
    }
    // With no address it is a warning: an error stopped Pearl too.
    const none = parseCliArgs(['-a', ADDR, '--cpu-threads', '4']);
    expect(none.errors).toEqual([]);
    expect(none.settings.warnings).toEqual(['--cpu-threads does nothing without --xmr-address: no CPU mining']);
    // 0 asks for nothing, so it needs no address.
    expect(parseCliArgs(['-a', ADDR, '--cpu-threads', '0']).settings.warnings).toEqual([]);
  });

  test('--cpu-priority: idle, low or normal; none is the platform default', () => {
    expect(parseCliArgs(['-a', ADDR]).settings.cpuPriority).toBeNull();
    for (const p of ['idle', 'low', 'normal']) {
      expect(parseCliArgs(['-a', ADDR, '--xmr-address', XMR, '--cpu-priority', p]).settings.cpuPriority).toBe(p);
    }
    const r = parseCliArgs(['-a', ADDR, '--xmr-address', XMR, '--cpu-priority=realtime']);
    expect(r.errors).toEqual(['invalid --cpu-priority: realtime (choices: idle, low, normal)']);
    expect(r.settings.cpuPriority).toBeNull();
    // A HiveOS Extra config with a priority and no address mines Pearl and
    // says the priority does nothing.
    const none = parseCliArgs(['-a', ADDR, '--cpu-priority', 'normal']);
    expect(none.errors).toEqual([]);
    expect(none.settings.cpuPriority).toBeNull();
    expect(none.settings.warnings).toEqual(['--cpu-priority does nothing without --xmr-address: no CPU mining']);
  });

  test('--help says what they do', () => {
    expect(USAGE).toContain('--xmr-address <4…|8…>');
    expect(USAGE).toContain('--cpu-priority <p>');
    expect(USAGE).toContain('--cpu-threads <n>');
    expect(VALUE_FLAGS.has('--xmr-address')).toBe(true);
    expect(VALUE_FLAGS.has('--cpu-threads')).toBe(true);
  });
});
