'use strict';

// Renumber the vector registers of the RDNA 4 fold so its instructions read from different register banks.
//
//   node regbank.js CODE_OBJECT ARCH LLVM_BIN_DIR
//
// RDNA 4 keeps VGPRs in four banks, register number mod 4. The compiler doesn't look at banks when it hands out
// registers, and it gave A' and B' of 832 of the fold's 1024 WMMAs the same bank. Timed alone on a Radeon AI PRO
// R9700 (wave64, eight waves), a WMMA costs 12.26 clocks when A' and B' are in different pairs of banks (0-1 and
// 2-3) and up to 12.45 when they are in the same pair, wherever the sum is. The readout's XORs and adds wait too
// when two of their sources share a bank. Renumbering for both was +1.4% in hashrate.js (tuning/benchmark.md, 28
// December).
//
// The program doesn't change: same instructions, same order, same size. Every VGPR gets a new number, one to one,
// and registers an instruction takes as a run (v[8:11]) stay a run. The registers the card fills in at the start
// (v0) keep theirs. The search is a hill climb from fixed seeds, so a build gives the same file every time.
//
// Checks, each of which stops the build: the disassembly has to assemble back to the very bytes it came from before
// anything is changed, every new instruction has to be as long as the old one, and code whose registers can't be
// read off its text (relative moves, calls, dual-issue pairs) is refused. The fold check (pearl_amd_foldtest) and
// verify-hits then test the result, as they test the compiler's.

const { execFileSync } = require('child_process');
const fs = require('fs');
const path = require('path');

const KERNEL = 'pearl_amd_fold_wmma12';
const BANKS = 4;
// What a WMMA whose A' and B' share a bank pair costs in the search, and each pair of a VALU's sources in one bank.
const WMMA_COST = 8;
const VALU_COST = 3;
const SEEDS = 6;
const STEPS = 60000;

// Every VGPR name in an instruction's text: v7, or v[8:11].
const VGPR = /\bv\[(\d+):(\d+)\]|\bv(\d+)\b/g;
const WMMA = /^v_wmma\S+ v\[\d+:\d+\], v(\d+), v(\d+),/;
// Registers these use are not in their text.
const REFUSED = /^(v_movrel|v_swaprel|s_set_gpr_idx|s_set_vgpr|s_swappc|s_call)|::/;

// The registers an instruction names, as [first, last] runs.
function runsOf(text) {
  return [...text.matchAll(VGPR)].map((m) => (m[3] !== undefined ? [+m[3], +m[3]] : [+m[1], +m[2]]));
}

// An instruction's single-register sources: what follows its destination.
function sourcesOf(text) {
  const comma = text.indexOf(',');
  const src = comma < 0 ? '' : text.slice(comma + 1);
  return [...new Set([...src.matchAll(/(?<![\w[])v(\d+)\b/g)].map((m) => +m[1]))];
}

// What the search needs of a kernel: the blocks of registers that move together, and the costs.
function analyse(lines) {
  let count = 0;
  const joined = new Set();   // r: r - 1 and r are in one run somewhere
  const wmma = new Map();
  const valu = new Map();
  const add = (map, key) => map.set(key, (map.get(key) || 0) + 1);
  for (const text of lines) {
    if (REFUSED.test(text)) throw new Error('cannot renumber around "' + text + '"');
    for (const [a, b] of runsOf(text)) {
      count = Math.max(count, b + 1);
      for (let r = a + 1; r <= b; r++) joined.add(r);
    }
    const w = WMMA.exec(text);
    if (w) add(wmma, w[1] + ',' + w[2]);
    else if (text.startsWith('v_') && !text.startsWith('v_wmma')) {
      const s = sourcesOf(text);
      if (s.length > 1) add(valu, s.sort((x, y) => x - y).join(','));
    }
  }
  const blocks = [];
  for (let r = 0; r < count; r++) {
    if (r && joined.has(r)) blocks[blocks.length - 1].push(r);
    else blocks.push([r]);
  }
  const terms = (map) => [...map].map(([key, n]) => ({ regs: key.split(',').map(Number), n }));
  return { count, blocks, wmma: terms(wmma), valu: terms(valu) };
}

const sameBankPair = (a, b) => ((a % BANKS) < 2) === ((b % BANKS) < 2);

// { wmma, valu, cost } of a numbering (map[old] = new): WMMAs with A' and B' in one bank pair, and extra sources
// in a bank already read by the same instruction.
function price(k, map) {
  let wmma = 0;
  let valu = 0;
  for (const t of k.wmma) if (sameBankPair(map[t.regs[0]], map[t.regs[1]])) wmma += t.n;
  for (const t of k.valu) {
    let seen = 0;
    for (const r of t.regs) {
      const bit = 1 << (map[r] % BANKS);
      if (seen & bit) valu += t.n;
      seen |= bit;
    }
  }
  return { wmma, valu, cost: WMMA_COST * wmma + VALU_COST * valu };
}

// A small seeded generator (mulberry32): Math.random would give every build another file.
function random(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6D2B79F5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// The cheapest numbering found. The block that holds v0 stays first, so v0 stays v0.
function search(k, { seeds = SEEDS, steps = STEPS } = {}) {
  const map = new Int32Array(k.count);
  const lay = (order) => {
    let n = 0;
    for (const r of k.blocks[0]) map[r] = n++;
    for (const b of order) for (const r of b) map[r] = n++;
    return map;
  };
  const identity = Int32Array.from({ length: k.count }, (_, r) => r);
  let best = { map: identity, ...price(k, identity) };
  if (k.blocks.length < 3) return best;
  for (let seed = 1; seed <= seeds; seed++) {
    const rnd = random(seed);
    let order = k.blocks.slice(1);
    let cost = price(k, lay(order)).cost;
    for (let i = 0; i < steps; i++) {
      const next = order.slice();
      const a = Math.floor(rnd() * next.length);
      const b = Math.floor(rnd() * next.length);
      if (rnd() < 0.5) next.splice(b, 0, next.splice(a, 1)[0]);
      else [next[a], next[b]] = [next[b], next[a]];
      const c = price(k, lay(next)).cost;
      if (c <= cost) { order = next; cost = c; }
    }
    if (cost < best.cost) best = { map: Int32Array.from(lay(order)), ...price(k, lay(order)) };
  }
  return best;
}

// One instruction's text under a numbering. A run that would not stay a run is a bug here, never a build.
function rename(text, map) {
  return text.replace(VGPR, (whole, a, b, one) => {
    if (one !== undefined) return 'v' + map[+one];
    const first = map[+a];
    for (let r = +a; r <= +b; r++) if (map[r] !== first + r - a) throw new Error('split the run ' + whole + ' of "' + text + '"');
    return 'v[' + first + ':' + (first + (b - a)) + ']';
  });
}

// llvm-objdump's lines for the kernel: [{ text, address, bytes }], only those that name a VGPR.
function parseDisassembly(out) {
  const found = [];
  for (const line of out.split(/\r?\n/)) {
    const m = /^\s+(\S.*?)\s*\/\/ ([0-9A-F]{12}):((?: [0-9A-F]{8})+)/.exec(line);
    if (!m) continue;
    const words = m[3].trim().split(' ');
    const bytes = Buffer.alloc(words.length * 4);
    words.forEach((w, i) => bytes.writeUInt32LE(parseInt(w, 16), i * 4));
    found.push({ text: m[1], address: parseInt(m[2], 16), bytes });
  }
  return found;
}

// llvm-mc --show-encoding's bytes, one buffer an instruction.
function parseEncodings(out) {
  return [...out.matchAll(/encoding: \[([^\]]*)\]/g)].map((m) => Buffer.from(m[1].split(',').map(Number)));
}

function main([file, arch, bin]) {
  if (!file || !arch || !bin) throw new Error('usage: node regbank.js CODE_OBJECT ARCH LLVM_BIN_DIR');
  const attr = '+wavefrontsize64,-wavefrontsize32';
  const run = (tool, args, input) => execFileSync(path.join(bin, tool), args, {
    input, encoding: 'utf8', maxBuffer: 1 << 28, stdio: ['pipe', 'pipe', 'inherit'],
  });
  const assemble = (texts) => {
    const enc = parseEncodings(run('llvm-mc',
      ['-triple=amdgcn-amd-amdhsa', '-mcpu=' + arch, '-mattr=' + attr, '--show-encoding'], texts.join('\n') + '\n'));
    if (enc.length !== texts.length) throw new Error('assembled ' + enc.length + ' of ' + texts.length + ' instructions');
    return enc;
  };

  const sections = run('llvm-readelf', ['-S', '-W', file]);
  const text = /\s\.text\s+PROGBITS\s+([0-9a-f]+)\s+([0-9a-f]+)/.exec(sections);
  if (!text) throw new Error('no .text in ' + file);
  const toFile = parseInt(text[2], 16) - parseInt(text[1], 16);
  const all = parseDisassembly(run('llvm-objdump',
    ['-d', '--mattr=' + attr, '--disassemble-symbols=' + KERNEL, file]));
  const code = all.filter((i) => runsOf(i.text).length);
  const kernel = analyse(all.map((i) => i.text));
  if (!kernel.wmma.length) throw new Error('no wave64 WMMA in ' + KERNEL + ' of ' + file);

  // The text has to say all there is to the instruction, or renaming in it would lose something.
  assemble(code.map((i) => i.text)).forEach((e, n) => {
    if (!e.equals(code[n].bytes)) throw new Error('"' + code[n].text + '" does not assemble back to itself');
  });

  const before = price(kernel, Array.from({ length: kernel.count }, (_, r) => r));
  const best = search(kernel);
  const data = fs.readFileSync(file);
  assemble(code.map((i) => rename(i.text, best.map))).forEach((e, n) => {
    const { bytes, address, text: was } = code[n];
    const at = address + toFile;
    if (e.length !== bytes.length) throw new Error('"' + was + '" changed length');
    if (!data.subarray(at, at + bytes.length).equals(bytes)) throw new Error('"' + was + '" is not where it should be');
    e.copy(data, at);
  });
  fs.writeFileSync(file, data);
  const total = kernel.wmma.reduce((n, t) => n + t.n, 0);
  console.log('regbank: ' + arch + ': WMMAs with both operands in one bank pair ' + before.wmma + ' -> ' + best.wmma
    + ' of ' + total + ', other same-bank sources ' + before.valu + ' -> ' + best.valu);
}

if (require.main === module) {
  try {
    main(process.argv.slice(2));
  } catch (e) {
    console.error('regbank: ' + e.message);
    process.exit(1);
  }
}

module.exports = { analyse, price, search, rename, runsOf, sourcesOf, parseDisassembly, parseEncodings };
