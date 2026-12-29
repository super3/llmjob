'use strict';

const { parsePrice, parseDifficulty, parseReward, resolveEconomics } = require('../src/shared/economics');

// HeroMiners' /api/stats, the parts read here: figures come as strings.
function stats(over = {}, usd = '1.1407') {
  return {
    lastblock: { height: 124012, difficulty: '34452600.30923175', reward: '227790297138', ...over },
    pool: { price: { usd } },
  };
}

const FALLBACK = { DIFFICULTY: 34.45e6, BLOCK_REWARD: 2278, FEE: 1, PRL_USD: 1.14 };

describe('parsePrice', () => {
  test('reads a valid sub-$1000 price', () => {
    expect(parsePrice(stats())).toBeCloseTo(1.1407, 4);
  });
  test('rejects missing, zero, and absurdly high prices', () => {
    expect(parsePrice(null)).toBeNull();
    expect(parsePrice({})).toBeNull();
    expect(parsePrice({ pool: {} })).toBeNull();
    expect(parsePrice(stats({}, '0'))).toBeNull();
    expect(parsePrice(stats({}, '1500'))).toBeNull();
  });
});

describe('parseDifficulty', () => {
  test('reads the latest block\'s difficulty', () => {
    expect(parseDifficulty(stats())).toBeCloseTo(34452600.31, 2);
  });
  test('needs a block with a difficulty', () => {
    expect(parseDifficulty(null)).toBeNull();
    expect(parseDifficulty({})).toBeNull();
    expect(parseDifficulty({ lastblock: {} })).toBeNull();
    expect(parseDifficulty(stats({ difficulty: undefined }))).toBeNull();
  });
  test('rejects an out-of-range difficulty', () => {
    expect(parseDifficulty(stats({ difficulty: 0.5 }))).toBeNull();
    expect(parseDifficulty(stats({ difficulty: 1e16 }))).toBeNull();
  });
});

describe('parseReward', () => {
  test('reads the latest block\'s reward in PRL', () => {
    expect(parseReward(stats())).toBeCloseTo(2277.903, 3);
  });
  test('needs a block with a reward', () => {
    expect(parseReward(null)).toBeNull();
    expect(parseReward({ lastblock: {} })).toBeNull();
  });
  test('rejects an out-of-range reward', () => {
    expect(parseReward(stats({ reward: 1 }))).toBeNull();
    expect(parseReward(stats({ reward: 1e15 }))).toBeNull();
  });
});

describe('resolveEconomics', () => {
  test('uses live values when they parse, flagging them live', () => {
    const econ = resolveEconomics(stats(), FALLBACK);
    expect(econ.PRL_USD).toBeCloseTo(1.1407, 4);
    expect(econ.DIFFICULTY).toBeCloseTo(34452600.31, 2);
    expect(econ.BLOCK_REWARD).toBeCloseTo(2277.903, 3);
    expect(econ.FEE).toBe(1);
    expect(econ.live).toEqual({ price: true, difficulty: true, reward: true });
  });

  test('falls back per-field and flags nothing live when the API is empty', () => {
    const econ = resolveEconomics({}, FALLBACK);
    expect(econ).toMatchObject(FALLBACK);
    expect(econ.live).toEqual({ price: false, difficulty: false, reward: false });
  });

  test('keeps the live fields that parse and falls back on the rest', () => {
    const econ = resolveEconomics(stats({ reward: null }, null), FALLBACK);
    expect(econ.DIFFICULTY).toBeCloseTo(34452600.31, 2);
    expect(econ.BLOCK_REWARD).toBe(FALLBACK.BLOCK_REWARD);
    expect(econ.live).toEqual({ price: false, difficulty: true, reward: false });
  });

  test('tolerates a missing payload/fallback entirely', () => {
    const econ = resolveEconomics(undefined, FALLBACK);
    expect(econ.DIFFICULTY).toBe(FALLBACK.DIFFICULTY);
    expect(econ.live.price).toBe(false);
  });

  test('with no fallback at all, live fields are undefined but it never throws', () => {
    const econ = resolveEconomics();
    expect(econ.DIFFICULTY).toBeUndefined();
    expect(econ.FEE).toBeUndefined();
    expect(econ.live).toEqual({ price: false, difficulty: false, reward: false });
  });
});
