'use strict';

// Payout history for a Pearl address, read from the chain (prlscan), not the
// pool: HeroMiners keeps only the last ten payments and wiped its history in
// its 18 Nov 2026 relaunch, while the chain has every one.
//
// GET https://api.prlscan.com/v1/addresses/{address}/txs?limit=N[&cursor=C]
// → { items: [{ txid, block_height, time (ISO, UTC), received_grains,
//      sent_grains, delta_grains, status, type_label? }], next_cursor }
// Newest first. Amounts are grains (1e-8 PRL). `next_cursor` is the last item's
// key, and is empty when there is nothing after this page.
//
// A payout is a transaction that brought coins IN (delta above zero). Sends
// from the address are left out; a transaction that both sends and receives
// counts only if it leaves the address with more.
//
// The HTTPS GET runs in the main process (main/balances.js); this module only
// builds URLs and parses pages, so both are unit-testable.

const TXS_API = 'https://api.prlscan.com/v1/addresses/';
const GRAINS_PER_PRL = 1e8;
const PAGE_SIZE = 100;

function buildPayoutsUrl(address, cursor, limit) {
  const a = String(address == null ? '' : address).trim();
  let url = TXS_API + encodeURIComponent(a) + '/txs?limit=' + (Number(limit) > 0 ? Number(limit) : PAGE_SIZE);
  if (cursor) url += '&cursor=' + encodeURIComponent(cursor);
  return url;
}

// One page as { payouts, next }, or null when the payload is unusable.
// Each payout: { txid, time (ms since epoch), prl, height, label, confirmed }.
function parsePayoutsPage(json) {
  if (!json || typeof json !== 'object' || !Array.isArray(json.items)) return null;
  const payouts = [];
  for (const it of json.items) {
    if (!it || typeof it !== 'object') continue;
    const delta = Number(it.delta_grains);
    if (!Number.isFinite(delta) || delta <= 0) continue;
    const time = Date.parse(it.time);
    payouts.push({
      txid: typeof it.txid === 'string' ? it.txid : '',
      time: Number.isFinite(time) ? time : null,
      prl: delta / GRAINS_PER_PRL,
      height: Number.isFinite(Number(it.block_height)) ? Number(it.block_height) : null,
      label: typeof it.type_label === 'string' && it.type_label.trim() ? it.type_label.trim() : null,
      confirmed: it.status == null ? true : it.status === 'confirmed',
    });
  }
  const next = typeof json.next_cursor === 'string' && json.next_cursor ? json.next_cursor : null;
  return { payouts, next: json.items.length ? next : null };
}

// The list the Logs screen shows: payouts newest first, their total, and the
// total in USD when a price is known.
function summarizePayouts(payouts, priceUsd) {
  const list = payouts.slice().sort((a, b) => (b.time || 0) - (a.time || 0));
  const total = list.reduce((s, p) => s + p.prl, 0);
  const price = Number(priceUsd);
  const usd = priceUsd != null && Number.isFinite(price) && price >= 0 ? price : null;
  return { payouts: list, total, priceUsd: usd, totalUsd: usd == null ? null : total * usd };
}

module.exports = { TXS_API, PAGE_SIZE, buildPayoutsUrl, parsePayoutsPage, summarizePayouts };
