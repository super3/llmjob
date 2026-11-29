// nbk_third_w: the sparse rows' buckets (neb_kernel.h, nebk_third) done a warp a record. Included by neb_host.inc on
// NVIDIA only (NB_THIRD_WARP), where a warp is 32 threads and has its shuffles.
//
// nbk_third gives each thread a record of its own, and its p's and q's values came from the gathered rows: every load
// of a warp went to 32 rows, so the loads cost far more than the sums (63 ms of a 113 ms Kepler scan, 28 Nov). Here
// a warp's 32 lanes walk one record's slots together, so they read the same two rows p and q at once, from the rows
// themselves: p's direct values (2.8 KB of int16 on KEP1), its inputs (768 bytes) and its errors (32 bytes) all stay
// in the SM's L1 while the warp works on them, and the gathered rows are not needed at all, which frees their
// gigabytes for more sparse rows. A lane takes every fourth chunk of one lane of the digest (L = lane & 7), so it adds
// into one word. After a record, the lanes of each L add up, and the record's digest goes to the lane whose turn it
// is; after 32 records every lane does the ticket of its own.
//
// A block is 8 warps and NB_THREADS records of one bucket, as with nbk_third.

#define NBW_CLIP(g) ((g) < -NEBK_CLIP ? -NEBK_CLIP : ((g) > NEBK_CLIP ? NEBK_CLIP : (g)))

// One lane's chunks of one direct run (every fourth, from h): p's and q's values from the gathered rows (GT: 8 bytes
// a row a chunk) or from the rows themselves (cp, cq at the slots' places C).
template <bool CLIP, bool GT>
__device__ __forceinline__ nu32 nbw_run(nu32 acc, nu32 start, nu32 n, nu32 h, const int *V, const nu32 *T, const nu32 *C,
                                        const unsigned char *gp, const unsigned char *gq, const short *cp, const short *cq) {
  for (nu32 c = h; c < n; c += 4u) {
    const nu32 slot = 8u * (start + c);
    const int4 v0 = *(const int4 *)(V + slot), v1 = *(const int4 *)(V + slot + 4u);
    const uint4 t0 = *(const uint4 *)(T + slot), t1 = *(const uint4 *)(T + slot + 4u);
    uint2 pa = make_uint2(0u, 0u), pb = pa;
    if (GT) {
      pa = *(const uint2 *)(gp + slot);
      pb = *(const uint2 *)(gq + slot);
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
      int g;
      if (GT) {
        g = NEBK_B8(pa, i) + NEBK_B8(pb, i);
      } else {
        const nu32 e = C[slot + i];
        g = (int)cp[e] + (int)cq[e];
      }
      const int v = i < 4 ? NEBK_W4(v0, i) : NEBK_W4(v1, i - 4);
      const nu32 t = i < 4 ? NEBK_W4(t0, i) : NEBK_W4(t1, i - 4);
      if (CLIP) acc += ((nu32)NBW_CLIP(g + v) ^ t) - ((nu32)NBW_CLIP(g) ^ t);
      else acc += ((nu32)(g + v) ^ t) - ((nu32)g ^ t);
    }
  }
  return acc;
}

__global__ void nbk_third_w(NebScan S, NebRows R, const nu32 *pairs, const short *conv, const signed char *d5,
                            const signed char *x5, const unsigned char *gt, const nu32 *meta, const nu32 *moff, const NebRec *recs,
                            const nu32 *bcount, nu32 *hits, nu64 *total) {
  NB_SHARED_AT_LAUNCH(uint4, M4);
  nu32 *const M = (nu32 *)M4;
  __shared__ nu32 errs[NB_THREADS];  // a warp's 32 words: p's, q's and s's errors at s's outputs, a byte each
  const nu32 per = S.bcap / NB_THREADS;
  const nu32 k = blockIdx.x / per, first = (blockIdx.x % per) * NB_THREADS;
  nu32 have = bcount[k];
  if (have > S.bcap) have = S.bcap;
  if (first >= have) return;
  const nu32 *src = meta + moff[k], words = moff[k + 1u] - moff[k];
  for (nu32 i = threadIdx.x; i < words; i += NB_THREADS) M[i] = src[i];
  __syncthreads();
  if (threadIdx.x == 0) NB_ATOMIC_ADD64(total, (nu64)((have - first) < NB_THREADS ? have - first : NB_THREADS));
  const nu32 lane = threadIdx.x & 31u, w0 = first + (threadIdx.x & ~31u);
  if (w0 >= have) return;
  const nu32 nrec = have - w0 < 32u ? have - w0 : 32u;
  const NebRec *const mine = recs + (nu64)k * S.bcap + w0;
  nu32 *const werr = errs + (threadIdx.x & ~31u);
  const nu32 L = lane & 7u, h = lane >> 3;
  const nu32 pc = M[NEBK_M_PC], pj = M[NEBK_M_PJ], ne = M[NEBK_M_NE];
  // Where this lane's runs start: clip runs of lanes 0..7, then the others, then the inputs.
  nu32 c0 = 0, n0 = 0, f0 = 0;
  for (nu32 i = 0; i < 8u; i++) {
    n0 += M[i];
    if (i < L) { c0 += M[i]; n0 += M[8u + i]; f0 += M[16u + i]; }
  }
  const nu32 cn = M[L], nn = M[8u + L], fn = M[16u + L];
  const int *V = (const int *)(M + NEBK_M_HEAD);
  const nu32 *T = M + NEBK_M_HEAD + pc, *C = T + pc;
  const nu32 *E = M + nebk_m_e(pc);
  const nu32 *J = E + ((ne + 3u) & ~3u), *XS = J + pj;
  const nu32 stride = M[NEBK_M_STRIDE];
  const unsigned char *at = gt + ((nu64)M[NEBK_M_AT] | ((nu64)M[NEBK_M_AT + 1u] << 32));
  (void)stride; (void)at;
  // Each lane's own record: its rows and the pair table's digest of them, read at once for all 32 (one after another,
  // the pair table's reads from the card's memory each held the warp up).
  const nu32 mypq = lane < nrec ? mine[lane].pq : 0u;
  nu32 myD[8];
  {
    const nu32 *dg = pairs + (nu64)nebk_entry(mypq & 0xffffu, mypq >> 16) * 8u;
#pragma unroll
    for (int d = 0; d < 8; d++) myD[d] = dg[d];
  }
  for (nu32 r = 0; r < nrec; r++) {
    const nu32 pq = __shfl_sync(0xffffffffu, mypq, r);
    const nu32 p = pq & 0xffffu, q = pq >> 16;
    const short *cp = conv + (nu64)p * R.nc, *cq = conv + (nu64)q * R.nc;
    const signed char *xp = x5 + (nu64)p * R.cin, *xq = x5 + (nu64)q * R.cin;
    nu32 acc = 0;
    // Direct slots where the sum can pass the clip, then the others.
#if NB_THIRD_WARP == 2
    const unsigned char *gp = at + (nu64)p * stride, *gq = at + (nu64)q * stride;
    const bool wide = (gp[pc + pj] | gq[pc + pj]) != 0;
#else
    const unsigned char *gp = 0, *gq = 0;
    const bool wide = true;
#endif
#ifndef NB_DBG_NOCONV
    if (!wide) {
      acc = nbw_run<true, true>(acc, c0, cn, h, V, T, C, gp, gq, cp, cq);
      acc = nbw_run<false, true>(acc, n0, nn, h, V, T, C, gp, gq, cp, cq);
    } else {
      acc = nbw_run<true, false>(acc, c0, cn, h, V, T, C, gp, gq, cp, cq);
      acc = nbw_run<false, false>(acc, n0, nn, h, V, T, C, gp, gq, cp, cq);
    }
#endif
    // The factored layer: at s's output o and input j, p's error there times p's input, and q's, and s's.
    __syncwarp();
    if (lane < ne) {
      const nu32 w = E[lane], o = w & 0xffffu;
      werr[lane] = (nu32)(unsigned char)d5[(nu64)p * R.cout + o] | ((nu32)(unsigned char)d5[(nu64)q * R.cout + o] << 8)
                   | ((w >> 16) & 0xffu) << 16;
    }
    __syncwarp();
#ifndef NB_DBG_NOFAC
    for (nu32 c = h; c < fn; c += 4u) {
      const nu32 fs = 8u * (f0 + c);
      nu32 x[8], jj[8];
#if NB_THIRD_WARP == 2
      const uint2 xa = *(const uint2 *)(gp + pc + fs), xb = *(const uint2 *)(gq + pc + fs);
      const uint4 j0 = *(const uint4 *)(J + fs), j1 = *(const uint4 *)(J + fs + 4u);
      const uint4 s0 = *(const uint4 *)(XS + fs), s1 = *(const uint4 *)(XS + fs + 4u);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        jj[i] = i < 4 ? NEBK_W4(j0, i) : NEBK_W4(j1, i - 4);
        const nu32 xs = i < 4 ? NEBK_W4(s0, i) : NEBK_W4(s1, i - 4);
        x[i] = (nu32)(NEBK_B8(xa, i) & 0xff) | ((nu32)(NEBK_B8(xb, i) & 0xff) << 8) | ((xs & 0xffu) << 16);
      }
#else
#pragma unroll
      for (int i = 0; i < 8; i++) {
        jj[i] = J[fs + i];
        x[i] = (nu32)(unsigned char)xp[jj[i]] | ((nu32)(unsigned char)xq[jj[i]] << 8) | ((XS[fs + i] & 0xffu) << 16);
      }
#endif
      for (nu32 o_ = 0; o_ < ne; o_++) {
        const nu32 w3 = werr[o_], w2 = w3 & 0xffffu;
        const nu32 tb = (E[o_] & 0xffffu) * R.cin + R.base;
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const nu32 t = tb + jj[i];
          acc += ((nu32)NEB_DP4A(x[i], w3) ^ t) - ((nu32)NEB_DP4A(x[i], w2) ^ t);
        }
      }
    }
#endif
    // The lanes of each digest lane, added; then the record's digest to lane r.
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
#pragma unroll
    for (int d = 0; d < 8; d++) {
      const nu32 v = __shfl_sync(0xffffffffu, acc, d);
      if (lane == r) myD[d] += v;
    }
  }
  if (lane < nrec) {
    const NebRec rec = mine[lane];
    nebk_ticket(&S, rec.nonce, rec.key, myD, hits, NB_LEAN_TOP);
  }
}

