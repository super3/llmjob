'use strict';

const { buildPayoutsUrl, parsePayoutsPage, summarizePayouts } = require('../src/shared/payouts');

const ADDR = 'prl1pc648pjesa6l3dklqpcfh7lk6j3undjzpweyuzvfh9z7wylxykk5qy4v7p7';

// Shaped like prlscan's real answer for an address that was paid twice and
// sent once (2026-12-07).
const PAGE = {
  items: [
    { txid: 'e9cb', block_height: 153459, time: '2026-12-06T18:12:19Z', received_grains: 102591332, sent_grains: 0, delta_grains: 102591332, status: 'confirmed' },
    { txid: 'a91f', block_height: 153292, time: '2026-12-06T09:04:29Z', received_grains: 0, sent_grains: 100287880, delta_grains: -100287880, status: 'confirmed' },
    { txid: 'b953', block_height: 153122, time: '2026-12-05T23:07:40Z', received_grains: 100287880, sent_grains: 0, delta_grains: 100287880, status: 'confirmed', type_label: 'Hero Miners payout' },
  ],
  next_cursor: '',
};

describe('buildPayoutsUrl', () => {
  it('asks prlscan for the address, 100 at a time', () => {
    expect(buildPayoutsUrl(' ' + ADDR + ' ')).toBe('https://api.prlscan.com/v1/addresses/' + ADDR + '/txs?limit=100');
  });
  it('passes the cursor on, escaped', () => {
    expect(buildPayoutsUrl(ADDR, '153459:34:e9cb', 5)).toBe('https://api.prlscan.com/v1/addresses/' + ADDR + '/txs?limit=5&cursor=153459%3A34%3Ae9cb');
  });
});

describe('parsePayoutsPage', () => {
  it('keeps what came in, leaves out what went out, in PRL with the time in ms', () => {
    const p = parsePayoutsPage(PAGE);
    expect(p.next).toBeNull();
    expect(p.payouts).toEqual([
      { txid: 'e9cb', time: Date.parse('2026-12-06T18:12:19Z'), prl: 1.02591332, height: 153459, label: null, confirmed: true },
      { txid: 'b953', time: Date.parse('2026-12-05T23:07:40Z'), prl: 1.0028788, height: 153122, label: 'Hero Miners payout', confirmed: true },
    ]);
  });
  it('gives the next cursor while there is one', () => {
    expect(parsePayoutsPage({ items: PAGE.items.slice(0, 1), next_cursor: '153459:34:e9cb' }).next).toBe('153459:34:e9cb');
    expect(parsePayoutsPage({ items: [], next_cursor: 'x' }).next).toBeNull();
  });
  it('marks an unconfirmed payout, and survives a missing time or height', () => {
    const [p] = parsePayoutsPage({ items: [{ delta_grains: '5000000', status: 'pending' }] }).payouts;
    expect(p).toEqual({ txid: '', time: null, prl: 0.05, height: null, label: null, confirmed: false });
  });
  it('is null for a payload it cannot use', () => {
    for (const j of [null, 'x', [], {}, { items: 'no' }]) expect(parsePayoutsPage(j)).toBeNull();
  });
});

describe('summarizePayouts', () => {
  it('sorts newest first and totals in PRL and USD', () => {
    const s = summarizePayouts([{ time: 1, prl: 1 }, { time: 3, prl: 2 }, { time: 2, prl: 0.5 }], 1.5);
    expect(s.payouts.map((p) => p.time)).toEqual([3, 2, 1]);
    expect(s.total).toBe(3.5);
    expect(s.priceUsd).toBe(1.5);
    expect(s.totalUsd).toBeCloseTo(5.25);
  });
  it('leaves USD out without a price', () => {
    expect(summarizePayouts([{ time: 1, prl: 1 }])).toMatchObject({ priceUsd: null, totalUsd: null });
  });
});

describe('fetchPayouts', () => {
  let getJson;
  let fetchPayouts;
  beforeEach(() => {
    jest.resetModules();
    jest.doMock('../src/main/io', () => ({ getJson: jest.fn() }));
    getJson = require('../src/main/io').getJson;
    fetchPayouts = require('../src/main/balances').fetchPayouts;
  });
  afterEach(() => jest.dontMock('../src/main/io'));

  it('walks every page with the cursor and adds them up', async () => {
    getJson
      .mockResolvedValueOnce({ items: PAGE.items.slice(0, 2), next_cursor: 'c1' })
      .mockResolvedValueOnce({ items: PAGE.items.slice(2), next_cursor: '' });
    const r = await fetchPayouts(ADDR, 2);
    expect(getJson).toHaveBeenCalledTimes(2);
    expect(getJson.mock.calls[1][0]).toContain('&cursor=c1');
    expect(r.payouts.map((p) => p.txid)).toEqual(['e9cb', 'b953']);
    expect(r.total).toBeCloseTo(2.02879212);
    expect(r.totalUsd).toBeCloseTo(4.05758424);
    expect(r.partial).toBe(false);
  });

  it('says so when the first page cannot be read', async () => {
    getJson.mockRejectedValue(new Error('offline'));
    expect((await fetchPayouts(ADDR)).error).toMatch(/prlscan/);
  });

  it('keeps what it has when a later page fails, and marks the list partial', async () => {
    getJson.mockResolvedValueOnce({ items: PAGE.items.slice(0, 1), next_cursor: 'c1' }).mockRejectedValueOnce(new Error('x'));
    const r = await fetchPayouts(ADDR);
    expect(r.payouts).toHaveLength(1);
    expect(r.partial).toBe(true);
  });

  it('stops at the page cap and marks the list partial', async () => {
    getJson.mockResolvedValue({ items: PAGE.items.slice(0, 1), next_cursor: 'more' });
    const r = await fetchPayouts(ADDR, undefined, { maxPages: 3 });
    expect(getJson).toHaveBeenCalledTimes(3);
    expect(r.partial).toBe(true);
  });

  it('refuses an address that is not a Pearl address, with no network call', async () => {
    expect((await fetchPayouts('nope')).error).toMatch(/valid Pearl address/);
    expect(getJson).not.toHaveBeenCalled();
  });
});
