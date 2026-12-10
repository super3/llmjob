'use strict';

// Pure argument parsing for the headless Linux CLI miner (src/cli/earn-cli.js).
// Turns a bare argv array into a validated settings object, the same shape the
// GUI's main process builds (address, worker, region, GPU). Kept pure and
// dependency-free so it's fully unit-tested; the CLI shell wires the real IO
// (download, spawn, network reporting) around it.

const { REGIONS, LEGACY_REGIONS, DEFAULTS, hostPort } = require('./config');
const { isValidAddress, isValidMdlAddress, normalizeAddress } = require('./address');
const { MODES, DEFAULT_MODE, isValidMode } = require('./llmMode');
const { parseMemClockMhz } = require('./memClock');
const { parseCoreOffset } = require('./coreOffset');
const { parseGpuIndexList } = require('./gpu');
const { checkXmrAddress } = require('./xmr/address');
const { checkQuantusAddress } = require('./quantus/address');
const { PRIORITIES } = require('./xmr/worker');
const { CU12, CU13, AMD, INTEL } = require('./coreVariant');
const { flightSheetPool, quantusFlightSheetPool } = require('./hiveos');
const { parseCardCoins } = require('./forkPlan');
const { isNebAddress } = require('./neb/address');
const { splitNebPairs, DEFAULT_ENDPOINT: NEB_ENDPOINT } = require('./neb/run');
const { CLI_ROTATION_FOLD_FLAG, CLI_NO_ROTATION_FOLD_FLAG } = require('./rotationFold');
const { CHECK_HITS: FOLD_CHECK_HITS } = require('./foldCheck');

// --core's choices, the values PEARL_CORE_VARIANT takes (shared/coreVariant).
const CORES = [CU12, CU13, AMD, INTEL];

// --coin's choices: what the GPUs mine. Pearl unless asked.
const COINS = ['pearl', 'quantus'];

// --gpu-wait's choices, the values PEARL_WAIT takes (native/src/pearl_host.cu): how a
// card's search thread waits for the GPU between launches.
const GPU_WAITS = ['block', 'poll', 'spin'];

// Short flags → their canonical long form.
// --mdl / -m are deliberately absent from USAGE: merge mining is retired from
// the UI and undocumented, but still parsed so an existing HiveOS flight sheet
// carrying it keeps mining instead of dying on 'unknown option'.
const ALIASES = {
  '-a': '--address',
  '-m': '--mdl',
  '-r': '--region',
  '-w': '--worker',
  '-g': '--gpu',

  '-h': '--help',
  '-v': '--version',
};

// Options that consume a following value. --gate-quiet set how long the old
// demand mode waited before mining again. That mode is gone, so the flag is
// read and ignored, which keeps a flight sheet that still passes it starting.
const VALUE_FLAGS = new Set([
  '--address', '--mdl', '--region', '--pool', '--hive-pool-url', '--worker',
  '--gpu', '--gpu-index', '--core', '--gpu-wait',
  '--stats-file',
  '--mode', '--llm-binary', '--llm-model', '--model-dir', '--llm-max-instances', '--llm-port', '--gate-port', '--gate-host',
  '--gate-quiet', '--mine-mem-clock', '--mine-core-offset',
  '--xmr-address', '--xmr-pool', '--cpu-threads', '--cpu-priority',
  '--coin', '--quantus-address', '--quantus-pool', '--card-coin',
  '--neb-address', '--neb-pool', '--neb-dataset',
]);

// Own keys only, so `--region constructor` is not a region.
function has(table, key) {
  return Object.prototype.hasOwnProperty.call(table, key);
}

function regionChoices() {
  return Object.keys(REGIONS).join(', ');
}

const USAGE = [
  'LLMJob Earn — headless Pearl (PRL) miner for Linux',
  '',
  'Usage: llmjob-earn-cli --address <prl1p…> [options]',
  '       llmjob-earn-cli connect --token <pairing-token>   Link this box to your LLMJob account',
  '       llmjob-earn-cli update                            Update the CLI to the latest release',
  '',
  'Required:',
  '  -a, --address <prl1p…>   Your Pearl payout address',
  '',
  'Options:',
  '      --mode <mode>        Compute mode: ' + MODES.join('/') + ' (default: ' + DEFAULT_MODE + ').',
  '                           "auto" mines and serves a local LLM, "mining" only',
  '                           mines, "llm" only serves (no payout address needed).',
  '                           "both" is the old name for "auto" and still works.',
  '      --llm-binary <path>  Path to a prebuilt llama-server binary. Optional:',
  '                           the CLI downloads one and unpacks it with `tar`',
  '                           — use this to skip that or point at your own build.',
  '      --llm-model <path>   Path to a GGUF model file (default: download the',
  '                           bundled small model on first run)',
  '      --model-dir <path>   Folder for downloaded models (default:',
  '                           $LLMJOB_MODEL_DIR, else .local/share/llmjob-earn/llm',
  '                           in your user\'s home, even when HOME points',
  '                           elsewhere)',
  '      --gate-port <port>   Port the LLM gate serves on (default: 8000). The gate',
  '                           runs whenever a local LLM does: in llm mode and',
  '                           in auto mode.',
  '      --gate-host <addr>   Address the gate binds (default: 0.0.0.0, every',
  '                           interface). Set 127.0.0.1 to keep it to this box.',
  '      --llm-max-instances <n>  Cap how many llama-servers run (default: one per',
  '                           eligible GPU, itself capped by free system RAM)',
  '      --llm-port <port>    Port the local llama-server listens on, kept even',
  '                           when taken (default: the first free port from',
  '                           8080, moving on if it turns out taken). More',
  '                           llama-servers take the ports after it. Set a',
  '                           different one for each CLI run on the same box.',
  '      --mine-mem-clock <MHz>  Lock each mining GPU\'s memory clock to <MHz>',
  '                           while it mines, with no trial. Default: an RTX',
  '                           5090 tries 7001 for five minutes and keeps it',
  '                           only if it mines faster, and every other card',
  '                           is left alone. 0 leaves the driver\'s clock',
  '                           everywhere; auto runs that trial on RTX 40 and',
  '                           RTX 50 cards. A trial\'s answer is remembered',
  '                           for a week. The fold barely touches DRAM,',
  '                           so a power-capped card spends the watts on its SM',
  '                           clock instead: 7001 took a 600 W RTX 5090 from',
  '                           95.7 to 103.4 TH/s (+8%). Only one',
  '                           5090 has been measured; lower raises the clock',
  '                           but cuts the work done per clock. Needs root, or',
  '                           a sudoers NOPASSWD rule for nvidia-smi. Released',
  '                           whenever mining stops; skipped while an LLM',
  '                           co-runs with it.',
  '      --mine-core-offset <auto|0>  auto tries a core clock offset on each',
  '                           RTX 20, 30, 40 or 50 card while it mines: +50,',
  '                           +100, then +150 MHz. A step is tried only after',
  '                           100 of its hits are recomputed right, and the',
  '                           fastest step that is right is kept.',
  '                           Default: 0, off. It runs the card above the',
  '                           clock its maker set, and only one RTX 4090 has',
  '                           been measured (+4.3% at +150 MHz, at 450 W): an',
  '                           unstable step can crash the driver or the PC',
  '                           before any check sees it. Needs root, or',
  '                           administrator rights on Windows. Set back to 0',
  '                           whenever mining stops; skipped while an LLM',
  '                           co-runs with it.',
  '  -r, --region <id>        Pool region: ' + Object.keys(REGIONS).join('/') + ' (default: auto-detect fastest)',
  '                           An old AlphaPool id (eu1, sg1, …) maps to the nearest.',
  '      --pool <host:port>   Mine Pearl on this stratum endpoint instead of a',
  '                           HeroMiners region, such as',
  '                           prl-us.kryptex.network:7048. It must use the same',
  '                           protocol as HeroMiners. --xmr-pool moves Monero.',
  '                           ssl://host:port is the pool\'s TLS port, for a',
  '                           network that blocks the plain one; the same',
  '                           goes for --xmr-pool and --quantus-pool.',
  '      --hive-pool-url <url>  The flight sheet\'s Pool URL, which the HiveOS package',
  '                           passes on. A HeroMiners address leaves the region',
  '                           to the miner. Another host:port is mined on, as',
  '                           with --pool, which beats it. With --coin quantus',
  '                           it is the Quantus pool, and --quantus-pool beats it.',
  '      --coin <coin>        What the GPUs mine: pearl (default) or quantus.',
  '                           Quantus (QTC) is experimental: it mines only (no',
  '                           local LLM) and needs --quantus-address instead of',
  '                           --address. NVIDIA cards mine it with the CUDA core,',
  '                           AMD cards with the HIP core (Linux, ROCm 7) and',
  '                           Intel Arc with the SYCL core. QUANTUS_CORE=cpu runs',
  '                           the slow CPU reference, for testing.',
  '      --quantus-address <qz…>  Your Quantus payout address, for --coin quantus',
  '                           and --card-coin. On a rig that mines Pearl it is',
  '                           also the backup: Pearl\'s planned FP8 upgrade ends',
  '                           Pearl mining on RTX 20/30/40, AMD and Intel cards,',
  '                           and when the pool switches those cards move to',
  '                           Quantus by themselves if this is set. Without it',
  '                           they stop.',
  '      --quantus-pool <host:port>  Mine Quantus on this stratum endpoint instead of',
  '                           HeroMiners, such as qtc-us.kryptex.network:7049.',
  '      --card-coin <list>   A coin for single cards, as <card>:<coin> pairs:',
  '                           0:pearl,1:quantus. A card not listed mines --coin.',
  '                           The cards on Quantus mine only; the local LLM uses',
  '                           the Pearl cards. A card can also mine NEB (Neural',
  '                           Engine Byte): 2:neb. Or NEB on its TESS blocks and',
  '                           Pearl the rest of the time: 2:neb+pearl. Experimental:',
  '                           NEB shows in the log only, not on the board.',
  '      --neb-swap           Every Pearl card mines NEB on TESS blocks and Pearl',
  '                           on Kepler blocks (2:neb+pearl for each card).',
  '      --neb-address <neb1…>  Your NEB payout address, for the cards --card-coin',
  '                           gives to NEB.',
  '      --neb-pool <host:port>  Mine NEB on this pool instead of',
  '                           ' + NEB_ENDPOINT + '.',
  '      --neb-dataset <file>  The NEB network\'s dataset file, neb-datasets.bin from',
  '                           github.com/SilasEigen/neb/releases (default: that',
  '                           name in the CLI\'s data folder).',
  '  -w, --worker <name>      Worker/rig name (default: this machine\'s hostname)',
  '  -g, --gpu <card>         GPU name to report on the board (default: auto-detect via nvidia-smi)',
  '      --gpu-index <list>   Mine only on these GPUs: nvidia-smi indices such as',
  '                           0,2, or "none" for no GPU (default: every GPU). The',
  '                           local LLM runs on the same cards, and with none',
  '                           picks its own. PEARL_GPU_INDEX takes the same list;',
  '                           the flag wins.',
  '      --core <build>       Which Pearl core to load: amd for AMD Radeon and',
  '                           Instinct cards (Linux, needs the ROCm 7 HIP',
  '                           runtime), intel for Intel Arc cards (needs',
  '                           Intel\'s Level Zero or OpenCL driver), or',
  '                           cu12/cu13 to force a CUDA build. Default: the',
  '                           CUDA build that fits the NVIDIA cards; when',
  '                           nvidia-smi lists none, the Intel core on a rig',
  '                           of Arc cards, else the AMD core first.',
  '                           PEARL_CORE_VARIANT takes the same values; the',
  '                           flag wins.',
  '      --gpu-wait <how>     How the miner waits for a card between launches:',
  '                           block sleeps until the driver wakes it (almost no',
  '                           CPU; the default on NVIDIA, and on AMD with fewer',
  '                           CPUs than cards plus one), poll sleeps and looks',
  '                           every half millisecond (NVIDIA; AMD waits as',
  '                           block), spin busy-waits and takes a whole CPU core',
  '                           a card (the default on other AMD rigs). PEARL_WAIT',
  '                           takes the same values; the flag wins.',
  '      --no-rotation-fold   Turn off the rotation fold, the second kernel RTX',
  '                           30, 40 and 50 cards mine on by default. It was',
  '                           2.7% to 9.7% faster than the normal kernel on',
  '                           every RTX 30, 40 and 50 PC we measured (Salad,',
  '                           12-13 November), and it uses about 1.3 GB more',
  '                           card memory. Each card checks ' + FOLD_CHECK_HITS + ' of the',
  '                           fold\'s hits on the CPU before it trusts it, and',
  '                           every share after that. If the card is not an RTX',
  '                           30, 40 or 50, a file is missing, memory is short',
  '                           or a check fails, the card mines on the normal',
  '                           kernel. In the desktop app: LLMJOB_ROTATION_FOLD=0',
  '                           in its environment; PEARL_FOLD_ROT=0 works for',
  '                           both. --rotation-fold turns it on over that.',

  '      --xmr-address <4…|8…>  Also mine Monero (XMR) on the CPU, paid to this',
  '                           address (a standard 4… address or an 8… subaddress).',
  '                           Off without it. Mines on HeroMiners, 0.9% pool fee,',
  '                           unless --xmr-pool says otherwise.',
  '      --xmr-pool <host:port>  Mine Monero on this stratum endpoint instead of',
  '                           HeroMiners, such as xmr-us.kryptex.network:7029.',
  '      --cpu-threads <n>    CPU threads for Monero (default: every CPU this',
  '                           process may use, less 1, or 2 on 6 CPUs or fewer,',
  '                           and no more than 1 per 2 MB of L3 cache; off by',
  '                           default on 4 CPUs or fewer or under 8 GB).',
  '                           At least one CPU always stays free for the GPU',
  '                           miner. 0 turns CPU mining off.',
  '      --cpu-priority <p>   Priority of the Monero threads: ' + PRIORITIES.join(', '),
  '                           (default: low on Linux, idle on Windows). One CPU',
  '                           stays free for the GPU miner at any priority;',
  '                           normal gets the most from a server whose CPUs',
  '                           are busy with other work.',
  '      --stats-file <path>  Write live stats JSON here every 10s (for HiveOS h-stats etc.)',
  '      --no-report          Do not publish live status to the public network board',
  '      --no-serve           Do not serve inference jobs for the LLMJob network',
  '                           (by default a rig serves public jobs even when it is',
  '                           not linked to an account; linking adds private queues)',
  '      --no-update          Do not auto-update the CLI to a newer release on start',
  '  -h, --help               Show this help and exit',
  '  -v, --version            Print the version and exit',
].join('\n');

// The small validators buildSettings reads its values with. Each takes the
// flag, the value as given, and `errors`, and answers the value to use, or null
// after pushing "invalid <flag>: <value> (<why>)".

// One of `choices`, compared after trimming (and lowercasing, with `lower`).
// `shown` is how the error quotes the value (as given, unless the caller says).
function oneOf(flag, raw, choices, errors, { lower = false, shown = raw }) {
  const v = lower ? String(raw).trim().toLowerCase() : String(raw).trim();
  if (choices.includes(v)) return v;
  errors.push('invalid ' + flag + ': ' + shown + ' (choices: ' + choices.join(', ') + ')');
  return null;
}

// A whole number from `min` up to `max`. Empty is
// refused, not read as 0: Number('') is 0, and a cleared setting must not
// quietly mean 0 (for --gate-port, a random port no client knows). `rule` is
// the error's reason.
function num(flag, raw, errors, { min, max = Infinity, rule }) {
  const text = String(raw).trim();
  const n = text === '' ? NaN : Number(text);
  if (Number.isInteger(n) && n >= min && n <= max) return n;
  errors.push('invalid ' + flag + ': ' + raw + ' (' + rule + ')');
  return null;
}

// A pool's host:port (config hostPort): both parts, as plain TCP, or as
// ssl://host:port for the pool's TLS port. `example` is the error's sample
// address.
function endpoint(flag, raw, errors, example) {
  const ep = hostPort(raw);
  if (!ep) errors.push('invalid ' + flag + ': ' + raw + ' (expected host:port, such as ' + example + ')');
  return ep;
}

// Fold the collected option map into a validated settings object, appending any
// validation problems to `errors`.
function buildSettings(opts, errors, report, update, serve) {
  // Compute mode (which engines run). Parsed before the address check because
  // LLM-only doesn't mine, so it needs no payout address.
  let mode = DEFAULT_MODE;
  if (opts['--mode'] != null) {
    mode = String(opts['--mode']).trim();
    if (!isValidMode(mode)) {
      errors.push('unknown mode: ' + mode + ' (choices: ' + MODES.join(', ') + ')');
    }
  }

  // What the GPUs mine. Parsed before the addresses: Quantus needs its own,
  // and no Pearl one.
  let coin = 'pearl';
  if (opts['--coin'] != null) {
    const c = String(opts['--coin']).trim().toLowerCase();
    if (COINS.includes(c)) coin = c;
    else errors.push('invalid --coin: ' + opts['--coin'] + ' (choices: ' + COINS.join(', ') + ')');
  }
  if (coin === 'quantus' && mode === 'llm') errors.push('--coin quantus mines, and --mode llm runs no miner: leave one out');

  const address = opts['--address'] != null ? String(opts['--address']).trim() : '';
  if (!address) {
    // The address is only required when the mode actually mines Pearl. "llm"
    // is LLM-only, so it can run with no payout address.
    // Nor when --card-coin gives cards to NEB: then only those cards mine.
    const nebOnly = opts['--neb-address'] != null && splitNebPairs(opts['--card-coin']).neb.length > 0;
    if (mode !== 'llm' && coin === 'pearl' && !nebOnly) errors.push('--address is required (your prl1p… payout address)');
  } else if (!isValidAddress(address)) {
    errors.push('invalid Pearl address: ' + address);
  }

  let mdlAddress = null;
  if (opts['--mdl'] != null) {
    const m = normalizeAddress(opts['--mdl']);
    if (isValidMdlAddress(m)) mdlAddress = m;
    else errors.push('invalid MDL address: ' + opts['--mdl']);
  }

  // An AlphaPool region id (eu1, sg1, ...) from an old flight sheet or service
  // file maps to the nearest HeroMiners region, and `legacyRegion` keeps what
  // was typed so the CLI can say so. Anything else is an error rather than the
  // default: a typo should be loud, not mine on another continent.
  // config.migrateRegion falls back to the default, so it is not used here.
  let region = DEFAULTS.region;
  let legacyRegion = null;
  if (opts['--region'] != null) {
    region = String(opts['--region']).trim();
    if (!has(REGIONS, region)) {
      if (has(LEGACY_REGIONS, region)) {
        legacyRegion = region;
        region = LEGACY_REGIONS[region];
      } else {
        errors.push('unknown region: ' + region + ' (choices: ' + regionChoices() + ')');
      }
    }
  }

  // Another pool for Pearl. Both parts are required: a pool has no default
  // port, and a missing one should be loud, not a connect to the wrong port.
  let pool = null;
  if (opts['--pool'] != null) pool = endpoint('--pool', opts['--pool'], errors, 'prl-us.kryptex.network:7048');
  // Where the endpoint came from, for the log: '--pool', 'pool-url' or null.
  let endpointFrom = pool ? '--pool' : null;

  // The flight sheet's Pool URL under HiveOS. --pool beats it. A HeroMiners
  // address or one that can't be used changes nothing, and is never an error:
  // the field is filled in on every rig (see shared/hiveos flightSheetPool).
  // On a rig that mines Quantus it is the Quantus pool, read with
  // --quantus-pool below, and Pearl's pool is left alone.
  let poolUrl = null;
  if (opts['--hive-pool-url'] != null) {
    poolUrl = flightSheetPool(opts['--hive-pool-url']);
    if (coin === 'quantus') poolUrl = quantusFlightSheetPool(poolUrl);
    else if (opts['--pool'] == null && poolUrl.kind === 'pool') {
      pool = poolUrl.endpoint;
      endpointFrom = 'pool-url';
    }
  }

  const worker = opts['--worker'] != null ? String(opts['--worker']).trim() : DEFAULTS.worker;
  const gpu = opts['--gpu'] != null ? String(opts['--gpu']).trim() : null;

  // Which cards mine: null for every card, [] for none, else nvidia-smi
  // indices. Blank is an error rather than "every card": HiveOS's h-config.sh
  // writes this flag, and a value lost on the way should be loud.
  let gpuIndices = null;
  if (opts['--gpu-index'] != null) {
    const parsed = parseGpuIndexList(opts['--gpu-index']);
    if (!parsed || parsed.error) {
      errors.push('invalid --gpu-index: ' + opts['--gpu-index'] + ' ('
        + (parsed ? parsed.error : 'must not be empty') + ')');
    } else {
      gpuIndices = parsed.indices;
    }
  }

  // Which core loads. Null leaves it to PEARL_CORE_VARIANT and then to
  // shared/coreVariant's pick. A flag because HiveOS's Extra config takes
  // flags and no environment variables, and an AMD rig has to ask for its core.
  const core = opts['--core'] != null ? oneOf('--core', opts['--core'], CORES, errors, { lower: true }) : null;

  // How a card's search thread waits between launches. Null leaves it to PEARL_WAIT
  // and then to the core's default. A flag for the same reason --core is one.
  const gpuWait = opts['--gpu-wait'] != null
    ? oneOf('--gpu-wait', opts['--gpu-wait'], GPU_WAITS, errors, { lower: true }) : null;

  // Monero on the CPU (shared/xmr). Off unless an address is given; the thread
  // count is null for the default, which shared/xmr/cpuPlan works out from
  // the CPUs this process may use.
  // A CPU flag with no address is a warning, not an error. A HiveOS Extra
  // config whose address was removed still carries them, and an error there
  // stopped Pearl too, the CLI exiting and restarting every few seconds.
  const warnings = [];
  const noCpuMining = (flag) => flag + ' does nothing without --xmr-address: no CPU mining';
  let xmrAddress = null;
  if (opts['--xmr-address'] != null) {
    const a = String(opts['--xmr-address']).trim();
    const check = checkXmrAddress(a);
    if (check.ok) xmrAddress = a;
    else errors.push('invalid Monero address: ' + a + ' (' + check.error + ')');
  }
  let cpuThreads = null;
  if (opts['--cpu-threads'] != null) {
    cpuThreads = num('--cpu-threads', opts['--cpu-threads'], errors, { min: 0, rule: 'must be 0 or more' });
    if (cpuThreads > 0 && opts['--xmr-address'] == null) warnings.push(noCpuMining('--cpu-threads'));
  }

  // Another pool for Monero, built like --pool. Without an address there is no
  // Monero to move, which is a warning like the other CPU flags.
  let xmrEndpoint = null;
  if (opts['--xmr-pool'] != null) {
    const ep = endpoint('--xmr-pool', opts['--xmr-pool'], errors, 'xmr-us.kryptex.network:7029');
    if (ep && opts['--xmr-address'] == null) warnings.push(noCpuMining('--xmr-pool'));
    else xmrEndpoint = ep;
  }

  // Quantus (shared/quantus). Its address is kept on a rig that mines Pearl
  // too: a card can be set to Quantus (--card-coin), and it is where the cards
  // Pearl's FP8 fork drops go (shared/forkPlan).
  let quantusAddress = null;
  if (opts['--quantus-address'] != null) {
    const a = String(opts['--quantus-address']).trim();
    const check = checkQuantusAddress(a);
    if (!check.ok) errors.push('invalid Quantus address: ' + a + ' (' + check.error + ')');
    else quantusAddress = a;
  } else if (coin === 'quantus') {
    errors.push('--quantus-address is required with --coin quantus (your qz… payout address)');
  }
  // A coin for single cards. Each coin picked needs its address, so a card is
  // never left with nothing to mine to.
  // NEB (shared/neb): the cards --card-coin gives it mine on an engine of their own.
  let nebAddress = null;
  if (opts['--neb-address'] != null) {
    const a = String(opts['--neb-address']).trim();
    if (!isNebAddress(a)) errors.push('invalid NEB address: ' + a + ' (expected a neb1… address of 62 characters)');
    else nebAddress = a;
  }
  const nebEndpoint = opts['--neb-pool'] != null ? endpoint('--neb-pool', opts['--neb-pool'], errors, NEB_ENDPOINT) : null;
  const nebDataset = opts['--neb-dataset'] != null ? String(opts['--neb-dataset']).trim() || null : null;
  let cardCoins = null;
  let nebCards = null;
  // The Pearl cards that mine NEB on its TESS blocks: true for all of them (--neb-swap), else a list or null.
  let nebSwap = null;
  const split = splitNebPairs(opts['--card-coin']);
  const swapWanted = !!opts['--neb-swap'] || split.swap.length > 0;
  if (swapWanted) {
    if (mode === 'llm') warnings.push('--neb-swap and neb+pearl do nothing with --mode llm: no card mines');
    else if (opts['--neb-address'] == null) errors.push('NEB and Pearl on one card needs --neb-address (your neb1… payout address)');
    else if (!address) errors.push('NEB and Pearl on one card needs --address (your prl1p… payout address)');
    else if (coin === 'quantus') errors.push('NEB and Pearl on one card cannot run beside --coin quantus');
    else nebSwap = opts['--neb-swap'] ? true : split.swap;
  }
  if (opts['--card-coin'] != null) {
    // The NEB pairs come out first: the coin plan (shared/forkPlan) is Pearl's and Quantus's.
    const nebPicked = split.neb.length || split.swap.length;
    const parsed = split.rest || !nebPicked ? parseCardCoins(split.rest) : { map: {} };
    const picked = parsed.map ? Object.values(parsed.map) : [];
    if (parsed.error) errors.push('invalid --card-coin: ' + parsed.error);
    else if (mode === 'llm') warnings.push('--card-coin does nothing with --mode llm: no card mines');
    else if (picked.includes('quantus') && opts['--quantus-address'] == null) {
      errors.push('--card-coin sets a card to Quantus, which needs --quantus-address (your qz… payout address)');
    } else if (picked.includes('pearl') && !address) {
      errors.push('--card-coin sets a card to Pearl, which needs --address (your prl1p… payout address)');
    } else if (split.neb.length && opts['--neb-address'] == null) {
      errors.push('--card-coin sets a card to NEB, which needs --neb-address (your neb1… payout address)');
    } else if (split.neb.length && coin === 'quantus') {
      errors.push('--card-coin cannot put a card on NEB beside --coin quantus yet');
    } else {
      cardCoins = picked.length ? parsed.map : null;
      nebCards = split.neb.length ? split.neb : null;
    }
  }
  let quantusEndpoint = null;
  if (opts['--quantus-pool'] != null) {
    quantusEndpoint = endpoint('--quantus-pool', opts['--quantus-pool'], errors, 'qtc-us.kryptex.network:7049');
  } else if (coin === 'quantus' && poolUrl && poolUrl.kind === 'pool') {
    // The flight sheet's Pool URL, which --quantus-pool beats.
    quantusEndpoint = poolUrl.endpoint;
  }
  // Where it came from, for the log: '--quantus-pool', 'pool-url' or null.
  const quantusEndpointFrom = !quantusEndpoint ? null : opts['--quantus-pool'] != null ? '--quantus-pool' : 'pool-url';

  // null: the platform's default (shared/xmr/worker.defaultPriority).
  let cpuPriority = null;
  if (opts['--cpu-priority'] != null) {
    const p = oneOf('--cpu-priority', opts['--cpu-priority'], PRIORITIES, errors,
      { shown: String(opts['--cpu-priority']).trim() });
    if (p && opts['--xmr-address'] == null) warnings.push(noCpuMining('--cpu-priority'));
    else cpuPriority = p;
  }

  // The rotation fold (shared/foldCheck): a second kernel for RTX 30, 40 and 50
  // cards, on by default. A flag for the reason --core is one; the CUDA core reads
  // PEARL_FOLD_ROT, which the CLI sets from this (shared/rotationFold). true asked
  // for, false turned off, null nothing said (on, unless the rig set
  // PEARL_FOLD_ROT=0 itself).
  let rotationFold = null;
  if (opts[CLI_ROTATION_FOLD_FLAG] === true && opts[CLI_NO_ROTATION_FOLD_FLAG] === true) {
    errors.push('--rotation-fold and --no-rotation-fold together: pick one');
  } else if (opts[CLI_ROTATION_FOLD_FLAG] === true) rotationFold = true;
  else if (opts[CLI_NO_ROTATION_FOLD_FLAG] === true) rotationFold = false;

  const statsFile = opts['--stats-file'] != null ? String(opts['--stats-file']) : null;
  const llmBinary = opts['--llm-binary'] != null ? String(opts['--llm-binary']) : null;
  const llmModel = opts['--llm-model'] != null ? String(opts['--llm-model']) : null;
  const modelDir = opts['--model-dir'] != null ? String(opts['--model-dir']) : null;

  // 0 asks the OS to pick a port (the tests use it).
  const gatePort = opts['--gate-port'] != null
    ? num('--gate-port', opts['--gate-port'], errors, { min: 0, max: 65535, rule: 'must be 0-65535' }) : null;
  // Empty string is rejected rather than silently meaning "all interfaces":
  // `--gate-host ""` reading as 0.0.0.0 would be the opposite of what someone
  // clearing the setting expects.
  let gateHost = null;
  if (opts['--gate-host'] != null) {
    gateHost = String(opts['--gate-host']).trim();
    if (!gateHost) errors.push('invalid --gate-host: must not be empty');
  }
  // A memory clock to lock while mining, in MHz, with no trial. Null (not
  // given) means the RTX 5090 default applies (shared/memClock): each 5090
  // tries a lock and keeps it only if it is faster. 0 turns that off and leaves
  // every card at the driver's clock; 'auto' tries a lock on the cards that
  // have one to try and keeps it where it is faster. The value's rules, and the GUI's
  // environment variable that takes the same values, are shared/memClock's.
  let mineMemClockMhz = null;
  if (opts['--mine-mem-clock'] != null) {
    const parsed = parseMemClockMhz(opts['--mine-mem-clock']);
    if (parsed.error) {
      errors.push('invalid --mine-mem-clock: ' + opts['--mine-mem-clock'] + ' (' + parsed.error + ')');
    } else {
      mineMemClockMhz = parsed.mhz;
    }
  }
  // Whether to try a core clock offset on the mining cards: 'auto' runs the
  // trial, 0 and null (not given) leave every card at its own clock. There is
  // no MHz to ask for: an offset is only set once the trial has checked it on
  // that card (shared/coreOffset, which also has the GUI's variable).
  let mineCoreOffset = null;
  if (opts['--mine-core-offset'] != null) {
    const parsed = parseCoreOffset(opts['--mine-core-offset']);
    if (parsed.error) {
      errors.push('invalid --mine-core-offset: ' + opts['--mine-core-offset'] + ' (' + parsed.error + ')');
    } else {
      mineCoreOffset = parsed.offset;
    }
  }
  // An explicit ceiling on concurrent llama-servers. Null means "no operator
  // opinion" — the planner then caps by eligible GPUs and free RAM on its own.
  const llmMaxInstances = opts['--llm-max-instances'] != null
    ? num('--llm-max-instances', opts['--llm-max-instances'], errors, { min: 1, rule: 'must be a positive integer' })
    : null;

  // The llama-server port, pinned: the fleet uses it as is and never moves off
  // it (llmFleet's pinPort). 0 is refused, unlike --gate-port: an OS-picked
  // port cannot be pinned, since nothing would know where the server went.
  const llmPort = opts['--llm-port'] != null
    ? num('--llm-port', opts['--llm-port'], errors, { min: 1, max: 65535, rule: 'must be 1-65535' }) : null;

  // Which knobs the user set explicitly. The CLI auto-detects the ones left
  // unset (fastest region; a per-host worker name), so
  // it needs to tell an explicit `--region us2` / `--worker rig01` from the
  // default.
  const regionProvided = opts['--region'] != null;
  const gpuProvided = opts['--gpu'] != null;
  const workerProvided = opts['--worker'] != null;
  const modeProvided = opts['--mode'] != null;

  return {
    address, mdlAddress, region, legacyRegion, endpoint: pool, endpointFrom, poolUrl, worker, gpu, gpuIndices, core, gpuWait, statsFile, xmrAddress, xmrEndpoint, cpuThreads, cpuPriority,
    coin, quantusAddress, quantusEndpoint, quantusEndpointFrom, cardCoins,
    nebAddress, nebEndpoint, nebDataset, nebCards, nebSwap,
    mode, llmBinary, llmModel, modelDir, llmMaxInstances, llmPort, gatePort, gateHost, mineMemClockMhz, mineCoreOffset,
    rotationFold,
    report, update, serve: serve !== false, regionProvided, gpuProvided, workerProvided, modeProvided,
    warnings,
  };
}

// Parse a bare argv (typically process.argv.slice(2)) into:
//   { help, version, errors, settings }
// `settings` is null when --help/--version short-circuits. Never throws — bad
// input is reported via the `errors` array so the caller controls exit codes.
// --no-report, --no-update and --no-serve land in settings.
function parseCliArgs(argv) {
  const args = Array.isArray(argv) ? argv : [];
  const opts = {};
  const errors = [];
  let help = false;
  let version = false;
  let report = true;
  let update = true;
  let serve = true;

  for (let i = 0; i < args.length; i++) {
    let token = String(args[i]);
    let value = null;

    // Support --flag=value.
    const eq = token.indexOf('=');
    if (token.startsWith('--') && eq !== -1) {
      value = token.slice(eq + 1);
      token = token.slice(0, eq);
    }

    const flag = ALIASES[token] || token;

    if (flag === '--help') { help = true; continue; }
    if (flag === '--version') { version = true; continue; }
    if (flag === '--no-report') { report = false; continue; }
    if (flag === '--no-serve') { serve = false; continue; }
    if (flag === '--no-update') { update = false; continue; }
    if (flag === CLI_ROTATION_FOLD_FLAG || flag === CLI_NO_ROTATION_FOLD_FLAG || flag === '--neb-swap') {
      // A switch: `--rotation-fold=0` must not read as "on".
      if (value != null) errors.push(flag + ' takes no value');
      else opts[flag] = true;
      continue;
    }

    if (VALUE_FLAGS.has(flag)) {
      if (value == null) {
        const next = i + 1 < args.length ? String(args[i + 1]) : null;
        if (next == null || next.startsWith('-')) {
          errors.push('missing value for ' + flag);
          continue;
        }
        value = next;
        i++;
      }
      opts[flag] = value;
      continue;
    }

    errors.push('unknown option: ' + token);
  }

  if (help || version) return { help, version, errors, settings: null };

  const settings = buildSettings(opts, errors, report, update, serve);
  return { help, version, errors, settings };
}

module.exports = { COINS, ALIASES, VALUE_FLAGS, USAGE, regionChoices, buildSettings, parseCliArgs };
