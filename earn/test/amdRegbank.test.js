'use strict';

// native/amd/regbank.js renumbers the RDNA 4 fold's registers after the
// compiler. Its result is tested on a card (the fold check, verify-hits); here,
// that a numbering is one to one, keeps every run a run, and is the same on
// every build.
const fs = require('fs');
const path = require('path');
const {
  analyse, price, search, rename, runsOf, sourcesOf, parseDisassembly, parseEncodings,
} = require('../native/amd/regbank');

// As the compiler numbers them: A' and B' of each WMMA in one bank.
const CODE = [
  'v_and_b32_e32 v1, 63, v0',
  'buffer_load_b128 v[8:11], v1, s[36:39], null offen',
  'buffer_load_b128 v[12:15], v1, s[40:43], null offen',
  'v_wmma_i32_16x16x16_iu8 v[4:7], v8, v12, v[4:7] neg_lo:[1,1,0]',
  'v_wmma_i32_16x16x16_iu8 v[4:7], v9, v13, v[4:7] neg_lo:[1,1,0]',
  'v_wmma_i32_16x16x16_iu8 v[4:7], v10, v14, v[4:7] neg_lo:[1,1,0]',
  'v_xor3_b32 v2, v3, v16, v20',
  'v_mov_b32_e32 v17, v18',
  's_nop 1',
];

test('reads runs, and a VALU\'s sources without its destination', () => {
  expect(runsOf(CODE[3])).toEqual([[4, 7], [8, 8], [12, 12], [4, 7]]);
  expect(sourcesOf('v_xor3_b32 v2, v3, v16, v3')).toEqual([3, 16]);
  expect(sourcesOf('v_nop')).toEqual([]);
});

test('finds a numbering with no shared bank, one to one, v0 in place, runs kept', () => {
  const k = analyse(CODE);
  const same = Array.from({ length: k.count }, (_, r) => r);
  expect(price(k, same)).toMatchObject({ wmma: 3, valu: 1 });
  const best = search(k, { seeds: 2, steps: 4000 });
  expect(best).toMatchObject({ wmma: 0, valu: 0, cost: 0 });
  expect([...best.map].sort((a, b) => a - b)).toEqual(same);
  expect(best.map[0]).toBe(0);
  const out = CODE.map((t) => rename(t, best.map));
  expect(out[1]).toMatch(new RegExp('^buffer_load_b128 v\\[' + best.map[8] + ':' + best.map[11] + '\\], v' + best.map[1] + ','));
  expect(price(analyse(out), same).cost).toBe(0);
  expect([...search(k, { seeds: 2, steps: 4000 }).map]).toEqual([...best.map]);
});

test('leaves code it cannot better as it is', () => {
  expect([...search(analyse(['v_mov_b32_e32 v1, v0'])).map]).toEqual([0, 1]);
});

test('refuses code whose registers are not in its text, and never splits a run', () => {
  for (const bad of ['v_movrels_b32_e32 v1, v2', 's_swappc_b64 s[30:31], s[2:3]', 'v_dual_mov_b32 v1, v2 :: v_dual_mov_b32 v4, v3']) {
    expect(() => analyse([bad])).toThrow('cannot renumber around');
  }
  expect(() => rename('ds_load_b64 v[0:1], v2', [0, 5, 2])).toThrow('split the run');
});

test('reads llvm-objdump and llvm-mc', () => {
  const [i] = parseDisassembly('0000 <k>:\n\tv_mov_b32_e32 v1, v2        // 000000024200: 7E020302\n\n');
  expect(i).toEqual({ text: 'v_mov_b32_e32 v1, v2', address: 0x24200, bytes: Buffer.from([0x02, 0x03, 0x02, 0x7e]) });
  expect(parseEncodings('\tv_mov_b32_e32 v1, v2 // encoding: [0x02,0x03,0x02,0x7e]\n')).toEqual([i.bytes]);
});

test('build-amd.sh runs it on the wave64 targets\' code objects, before they are packed', () => {
  const sh = fs.readFileSync(path.join(__dirname, '../native/amd/build-amd.sh'), 'utf8');
  const call = sh.indexOf('node "$HERE/regbank.js" "$d/$a.co" "$a" "$(dirname "$cc")"');
  expect(call).toBeGreaterThan(0);
  expect(call).toBeLessThan(sh.indexOf('clang-offload-bundler" -type=o'));
  expect(sh).toContain('[ -n "$(arch_flags "$a")" ] && [ "${PEARL_AMD_REGBANK:-1}" != 0 ]');
});
