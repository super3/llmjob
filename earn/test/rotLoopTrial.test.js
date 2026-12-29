'use strict';

// The RTX 40 loop trial (SearchLoop in native/src/pearl_core.cc) runs only on a card, so these check the parts of
// its text that keep it off every other card and out of the other cores.

const fs = require('fs');
const path = require('path');

const src = fs.readFileSync(path.join(__dirname, '../native/src/pearl_core.cc'), 'utf8').replace(/\r\n/g, '\n');

// The lines that compile without PEARL_NVML_OFFSETS, as in the AMD and Intel cores.
function outsideNvml(text) {
  const open = []; // one entry an open #if: true while it is the NVML guard
  const out = [];
  for (const line of text.split('\n')) {
    if (/^\s*#\s*if/.test(line)) open.push(/^\s*#\s*ifdef PEARL_NVML_OFFSETS\b/.test(line));
    else if (/^\s*#\s*endif/.test(line)) open.pop();
    else if (/^\s*#\s*(else|elif)/.test(line)) open[open.length - 1] = false;
    else if (!open.includes(true)) out.push(line.replace(/\/\/.*$/, ''));
  }
  return out.join('\n');
}

describe('RTX 40 loop trial', () => {
  test('runs only where the core may pick between the two loops, and PEARL_SHAPE_TRIAL=0 turns it off', () => {
    expect(src).toContain('bool r30Ask = pearl_host_rule_forms(ctx_) == 2;');
    expect(src).toContain('bool loopTrial = shape_trial_secs_ > 0 && r30Ask;');
  });

  test('is not in the AMD and Intel cores', () => {
    const text = outsideNvml(src);
    expect(text).toContain('nonce += regions;');
    expect(text).not.toMatch(/loopTrial|LOOP_|clockreasons|r30Ask/);
  });

  test('does not run on a card the rule has already switched', () => {
    const from = src.indexOf('} else if (++r30Clear >= R30_READS) {');
    const branch = src.slice(from, src.indexOf('pearl_host_set_shape(ctx_, 1)', from));
    expect(branch).toContain('loopTrial = false;');
  });

  test('keeps the RTX 30 loop only when it won, and keeps the answer only when the trial finished', () => {
    expect(src).toContain('return (t + 1) / 2 % 2;');
    expect(src).toContain('next = mid > LOOP_MIN_GAIN && ahead * 3 >= n * 2 ? 1 : 0;');
    // One place writes the answer: right after the verdict, so not when heat or the time limit ended the trial.
    const writes = src.split('loopKept[device_index_] = next + 1;');
    expect(writes).toHaveLength(2);
    expect(writes[0].slice(-200)).toContain('ahead * 3 >= n * 2 ? 1 : 0;');
  });

  test('times again after a change of either clock', () => {
    expect(src).toContain('if ((mem != 0 && mem != loopMem)\n            || (loopKeep && clockreasons::offsetSets[device_index_].load() != loopOffsets)) {');
    expect(src).toContain('if (f.error.empty() && index < clockreasons::CARDS) clockreasons::offsetSets[index]++;');
  });

  test('keeps the times and limits it was tested with', () => {
    const value = (name) => new RegExp(`const (?:double|int) ${name} = ([\\d.]+);`).exec(src)[1];
    expect(Object.fromEntries(['AFTER', 'WARM', 'LEG', 'GIVE_UP', 'EARLY', 'ROUNDS', 'HOT', 'MIN_GAIN']
      .map((n) => [n, Number(value('LOOP_' + n))]))).toEqual({
      AFTER: 45, WARM: 3, LEG: 10, GIVE_UP: 1200, EARLY: 4, ROUNDS: 9, HOT: 3, MIN_GAIN: 0.0005,
    });
    // The hardware's slowdown and power brake, and heat: not the power cap (0x4), which is what most cards meet.
    expect(src).toContain('LOOP_HEAT = 0x8ull | 0x20ull | 0x40ull | 0x80ull;');
  });
});
