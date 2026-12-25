// Heavy models: a combined-ticket attempt whose slot has 3 or 4 live rows, its digest made in full on the card, a warp
// an attempt. Included by neb_host.inc on NVIDIA only (NB_HEAVY), where a warp is 32 threads and has its shuffles,
// __dp4a and __byte_perm.
//
// Why. From 00:00 to 00:18 UTC on 12 Dec 2026 the pool's Kepler models had half their samples live (6,600 of 13,404,
// where they had 3,600 to 4,700 all day). An attempt has 16 samples, so only 0.26% of attempts then had 2 live rows or
// fewer, which is all the pair table answers, and the card evaluated 0.22% of the nonces it screened: 9 MH/s on an
// RTX 2070 where SRBMiner showed 37. With 3 and 4 live rows evaluated too, 1.3% and 3.2% more of the attempts are.
//
// How. The slot's digest is the sum over its entries of clip(g) ^ tag, g the four rows' values summed (row 0, the zero
// row, pads an attempt of 3). Lane l of the warp takes 16-byte pieces l, l + 32 and l + 64 of each row's direct
// entries, all asked for at once, and inputs 4l .. 4l + 3 of each 128 of the factored layer. In the end lane l holds
// digest lanes 4 (l & 1) + i, four words A0..A3, added up across the lanes of each parity.
//   direct entries   kept a byte each (c8). A byte of 4 rows' values at one entry is made with __byte_perm, and
//                    __dp4a by 0x01010101 sums it. A value that a byte does not hold (|v| > 127: 10% of a Kepler
//                    model's rows have about 9) is -128 in c8 and on the row's list of wide entries: those entries are
//                    done again from the 16-bit rows after the sum, and the difference is added to the digest.
//   factored layer   output o of 32, by how many of the 4 rows have an error there: none, the constant zero5[o]; one,
//                    that row's out1 (built once a model); two or more, summed entry by entry, the inputs' 4 rows in
//                    one word for __dp4a with the 4 errors. Four rows' sums stay within 64 * 4 = 256, so no clip.
// The warp writes the digest to the attempt's record, and nbk_heavy's threads then do the tickets a thread each.
//
// Speed. RTX 4090, the heavy model (model-kepler-heavy-syn.hex) beside the TESS model of 11 Dec: 281 M attempts
// evaluated a second, 3.35% of the nonces, against 46 M with the pair table alone. An attempt costs about 1.8 ns, as
// much as 35 nonces screened. It waits on memory: the rows are 2.4 KB an attempt and mostly come from L2.

// A slot's rows for this (one model). nc is the direct entries (a multiple of 16, at most 1,536), and the factored layer is KEP1's:
// 768 inputs and 32 outputs, its tags o * 768 + j + base with base = 3 mod 4 (nb_set_model checks).
struct NebHeavy {
  const nu32 *c8;              // m1 rows of nc bytes: the direct values, -128 where a byte does not hold one
  const nu32 *woff;            // m1 + 1: where each row's wide entries start in `wide`
  const unsigned short *wide;  // the wide entries, by row
  const nu32 *out1;            // m1 x 32 x 8: what output o adds to each lane for a row alone
  const signed char *d5, *x5;  // the factored layer's errors (m1 x 32) and inputs (m1 x 768)
  const nu32 *zero5;           // 32 x 8: what output o adds when no row has an error there
  const short *conv;           // the direct values, 16 bits
  const nu32 *tag;             // nc: each direct entry's tag
  const nu32 *g2, *off2;       // for every pair of live rows, the outputs where both have an error (neb_kernel.h,
                               // nebk_g2): where a pair's start (off2) and their 8 lanes each. NULL when it did not fit
  nu32 nc;
  nu32 base;                   // the factored layer's first tag
};

#define NBH_CLIP(g) min(max((g), -NEBK_CLIP), NEBK_CLIP)

// Byte i of each of X0..X3 in one word, T_i: six byte-permutes for the four.
#define NBH_T4(X0, X1, X2, X3, T0, T1, T2, T3)                                                   \
  const nu32 p01l_ = __byte_perm((X0), (X1), 0x5140u), p23l_ = __byte_perm((X2), (X3), 0x5140u); \
  const nu32 p01h_ = __byte_perm((X0), (X1), 0x7362u), p23h_ = __byte_perm((X2), (X3), 0x7362u); \
  const nu32 T0 = __byte_perm(p01l_, p23l_, 0x5410u), T1 = __byte_perm(p01l_, p23l_, 0x7632u);   \
  const nu32 T2 = __byte_perm(p01h_, p23h_, 0x5410u), T3 = __byte_perm(p01h_, p23h_, 0x7632u);

// One slot's digest, by the whole warp (lane l), for rows x0 = r0 | r1 << 16, x1 = r2 | r3 << 16. out: 8 words.
// NBH_ADD(a, x): a += x as a multiply-add by `one` (1, where the compiler cannot see it), so the adds go to the
// multiply-add pipe and the adder keeps the xors, permutes and clips. Off: plain adds were faster on an RTX 4090.
#ifndef NBH_MAD
#define NBH_MAD 0
#endif
#if NBH_MAD
#define NBH_ADD(a, x) ((a) = (x) * one + (a))
#else
#define NBH_ADD(a, x) ((a) += (x))
#endif
// Blocks an SM the kernel is built for: 2 lets it keep all the direct values in registers (128 a thread). 3 spilled them
// and was 12% slower on an RTX 4090.
#ifndef NBH_MINB
#define NBH_MINB 2
#endif
// 16-byte pieces of a row's direct values a lane loads: enough for 32 * 16 * NBH_PIECES bytes (KEP1's 1,424 take 3).
#ifndef NBH_PIECES
#define NBH_PIECES 3
#endif

__device__ __forceinline__ void nb_hv_digest(const NebHeavy &H, nu32 x0, nu32 x1, nu32 *out, nu32 l, nu32 one) {
  const nu32 r0 = x0 & 0xffffu, r1 = x0 >> 16, r2 = x1 & 0xffffu, r3 = x1 >> 16;
  const nu32 ncw = H.nc >> 2;
  // What depends only on the rows is asked for at once, so the waits overlap: the errors at output l, the counts of
  // wide entries, and the direct values.
  const int e0 = H.d5[(nu64)r0 * 32u + l], e1 = H.d5[(nu64)r1 * 32u + l], e2 = H.d5[(nu64)r2 * 32u + l],
            e3 = H.d5[(nu64)r3 * 32u + l];
  const nu32 wides = (H.woff[r0 + 1u] - H.woff[r0]) + (H.woff[r1 + 1u] - H.woff[r1]) + (H.woff[r2 + 1u] - H.woff[r2])
                     + (H.woff[r3 + 1u] - H.woff[r3]);
  // The direct values 16 a load: lane l takes 16-byte pieces l, l + 32 and l + 64 of each row (NBH_PIECES of them).
  const nu32 pieces = ncw >> 2;
  uint4 Q[NBH_PIECES][4];
  {
    const uint4 *c0 = (const uint4 *)(H.c8 + (nu64)r0 * ncw), *c1 = (const uint4 *)(H.c8 + (nu64)r1 * ncw),
                *c2 = (const uint4 *)(H.c8 + (nu64)r2 * ncw), *c3 = (const uint4 *)(H.c8 + (nu64)r3 * ncw);
#pragma unroll
    for (int k = 0; k < NBH_PIECES; k++) {
      const nu32 w = l + 32u * k;
      if (w < pieces) {
        Q[k][0] = c0[w];
        Q[k][1] = c1[w];
        Q[k][2] = c2[w];
        Q[k][3] = c3[w];
      } else {
        Q[k][0] = Q[k][1] = Q[k][2] = Q[k][3] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  // The factored layer: lane l looks at output l. Its digest when no row, one row or (with g2) two rows have an error
  // there is one made before: asked for now, so the wait overlaps the direct values' sums.
  const nu32 cnt = (e0 != 0) + (e1 != 0) + (e2 != 0) + (e3 != 0);
  const nu32 dp = __byte_perm(__byte_perm((nu32)e0, (nu32)e1, 0x0040u), __byte_perm((nu32)e2, (nu32)e3, 0x0040u), 0x5410u);
  // Outputs this many rows or more in error are summed entry by entry.
  const nu32 least = H.g2 ? 3u : 2u;
  uint4 lo = make_uint4(0u, 0u, 0u, 0u), hi = lo;
  {
    const nu32 m0 = __ballot_sync(0xffffffffu, e0 != 0), m1 = __ballot_sync(0xffffffffu, e1 != 0),
               m2 = __ballot_sync(0xffffffffu, e2 != 0), m3 = __ballot_sync(0xffffffffu, e3 != 0);
    if (cnt < least) {
      const uint4 *src;
      if (cnt <= 1u) {
        const nu32 r = e0 ? r0 : (e1 ? r1 : (e2 ? r2 : r3));
        src = (const uint4 *)(cnt ? H.out1 + ((nu64)r * 32u + l) * 8u : H.zero5 + l * 8u);
      } else {
        // The two rows in error here, and their outputs in error: the pair's place in g2 is the outputs both have
        // before this one.
        nu32 ra, rb, ma, mb;
        if (e0) {
          ra = r0; ma = m0;
          if (e1) { rb = r1; mb = m1; } else if (e2) { rb = r2; mb = m2; } else { rb = r3; mb = m3; }
        } else if (e1) {
          ra = r1; ma = m1;
          if (e2) { rb = r2; mb = m2; } else { rb = r3; mb = m3; }
        } else {
          ra = r2; ma = m2; rb = r3; mb = m3;
        }
        const nu32 p = min(ra, rb), q = max(ra, rb);
        const nu64 at = (nu64)H.off2[nebk_entry(p - 1u, q - 1u)] + (nu32)__popc(ma & mb & ((1u << l) - 1u));
        src = (const uint4 *)(H.g2 + at * 8u);
      }
      lo = src[0];
      hi = src[1];
    }
  }
  // The direct values' sums. Word q of a piece is entries 4 q .. 4 q + 3: digest lanes 0..3 for an even q and 4..7 for
  // an odd one, B and C.
  nu32 B0 = 0, B1 = 0, B2 = 0, B3 = 0, C0 = 0, C1 = 0, C2 = 0, C3 = 0;
  {
    const uint4 *tg = (const uint4 *)H.tag;
#pragma unroll
    for (int k = 0; k < NBH_PIECES; k++) {
      const nu32 w = l + 32u * k;
      if (w >= pieces) break;
#define NBH_WORD_(q, F, D0, D1, D2, D3)                                                \
      {                                                                                \
        NBH_T4(Q[k][0].F, Q[k][1].F, Q[k][2].F, Q[k][3].F, T0, T1, T2, T3)             \
        const uint4 t = tg[4u * w + (q)];                                              \
        NBH_ADD(D0, (nu32)NBH_CLIP(__dp4a((int)T0, 0x01010101, 0)) ^ t.x);            \
        NBH_ADD(D1, (nu32)NBH_CLIP(__dp4a((int)T1, 0x01010101, 0)) ^ t.y);            \
        NBH_ADD(D2, (nu32)NBH_CLIP(__dp4a((int)T2, 0x01010101, 0)) ^ t.z);            \
        NBH_ADD(D3, (nu32)NBH_CLIP(__dp4a((int)T3, 0x01010101, 0)) ^ t.w);            \
      }
      NBH_WORD_(0, x, B0, B1, B2, B3)
      NBH_WORD_(1, y, C0, C1, C2, C3)
      NBH_WORD_(2, z, B0, B1, B2, B3)
      NBH_WORD_(3, w, C0, C1, C2, C3)
#undef NBH_WORD_
    }
  }
  // Both to the lanes' parity layout: an even lane keeps digest lanes 0..3, an odd one 4..7, and gives the other 4 to
  // its neighbour.
  const bool odd = (l & 1u) != 0u;
  nu32 A0 = (odd ? C0 : B0) + (odd ? hi.x : lo.x), A1 = (odd ? C1 : B1) + (odd ? hi.y : lo.y),
       A2 = (odd ? C2 : B2) + (odd ? hi.z : lo.z), A3 = (odd ? C3 : B3) + (odd ? hi.w : lo.w);
  A0 += __shfl_xor_sync(0xffffffffu, (odd ? B0 : C0) + (odd ? lo.x : hi.x), 1);
  A1 += __shfl_xor_sync(0xffffffffu, (odd ? B1 : C1) + (odd ? lo.y : hi.y), 1);
  A2 += __shfl_xor_sync(0xffffffffu, (odd ? B2 : C2) + (odd ? lo.z : hi.z), 1);
  A3 += __shfl_xor_sync(0xffffffffu, (odd ? B3 : C3) + (odd ? lo.w : hi.w), 1);
  nu32 m = __ballot_sync(0xffffffffu, cnt >= least);
  if (m) {
    // The 4 rows' inputs at this lane's 24 places, a word an input (byte k is row k's).
    nu32 T[6][4];
    const signed char *x0p = H.x5 + (nu64)r0 * 768u + 4u * l, *x1p = H.x5 + (nu64)r1 * 768u + 4u * l,
                      *x2p = H.x5 + (nu64)r2 * 768u + 4u * l, *x3p = H.x5 + (nu64)r3 * 768u + 4u * l;
#pragma unroll
    for (int c = 0; c < 6; c++) {
      const nu32 X0 = NEBK_LOAD4(x0p + 128 * c), X1 = NEBK_LOAD4(x1p + 128 * c), X2 = NEBK_LOAD4(x2p + 128 * c),
                 X3 = NEBK_LOAD4(x3p + 128 * c);
      NBH_T4(X0, X1, X2, X3, Y0, Y1, Y2, Y3)
      T[c][0] = Y0;
      T[c][1] = Y1;
      T[c][2] = Y2;
      T[c][3] = Y3;
    }
    // Input j = 128 c + 4 l + i of output o has the tag o * 768 + base + j, which is 3 mod 4 at i = 0: with h that plus 1,
    // the four tags are h - 1, h, h ^ 1 and h ^ 2.
    const nu32 hl = H.base + 1u + 4u * l;
    for (; m; m &= m - 1u) {
      const nu32 o = (nu32)(__ffs((int)m) - 1);
      const int d = (int)__shfl_sync(0xffffffffu, dp, o);
      const nu32 h0 = o * 768u + hl;
#pragma unroll
      for (int c = 0; c < 6; c++) {
        const nu32 h = h0 + 128u * c;
        NBH_ADD(A0, (nu32)__dp4a((int)T[c][0], d, 0) ^ (h - 1u));
        NBH_ADD(A1, (nu32)__dp4a((int)T[c][1], d, 0) ^ h);
        NBH_ADD(A2, (nu32)__dp4a((int)T[c][2], d, 0) ^ (h ^ 1u));
        NBH_ADD(A3, (nu32)__dp4a((int)T[c][3], d, 0) ^ (h ^ 2u));
      }
    }
  }
#pragma unroll
  for (int s = 2; s < 32; s <<= 1) {
    A0 += __shfl_xor_sync(0xffffffffu, A0, s);
    A1 += __shfl_xor_sync(0xffffffffu, A1, s);
    A2 += __shfl_xor_sync(0xffffffffu, A2, s);
    A3 += __shfl_xor_sync(0xffffffffu, A3, s);
  }
  if (l < 2u) ((uint4 *)out)[l] = make_uint4(A0, A1, A2, A3);
  // The wide entries: each done again from the 16-bit rows, once (by the first of the attempt's rows that has it).
  if (!wides) return;
  __syncwarp();
  const signed char *b0 = (const signed char *)(H.c8 + (nu64)r0 * ncw), *b1 = (const signed char *)(H.c8 + (nu64)r1 * ncw),
                    *b2 = (const signed char *)(H.c8 + (nu64)r2 * ncw), *b3 = (const signed char *)(H.c8 + (nu64)r3 * ncw);
  const short *s0 = H.conv + (nu64)r0 * H.nc, *s1 = H.conv + (nu64)r1 * H.nc, *s2 = H.conv + (nu64)r2 * H.nc,
              *s3 = H.conv + (nu64)r3 * H.nc;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const nu32 r = k == 0 ? r0 : (k == 1 ? r1 : (k == 2 ? r2 : r3));
    const nu32 end = H.woff[r + 1u];
    for (nu32 i = H.woff[r] + l; i < end; i += 32u) {
      const nu32 e = H.wide[i];
      const int v0 = b0[e], v1 = b1[e], v2 = b2[e], v3 = b3[e];
      if ((k > 0 && v0 == -128) || (k > 1 && v1 == -128) || (k > 2 && v2 == -128)) continue;
      const int u = v0 + v1 + v2 + v3, g = (int)s0[e] + (int)s1[e] + (int)s2[e] + (int)s3[e];
      const nu32 t = H.tag[e];
      const nu32 delta = ((nu32)NBH_CLIP(g) ^ t) - ((nu32)NBH_CLIP(u) ^ t);
      if (delta) atomicAdd(out + (e & 7u), delta);
    }
  }
}

// The attempts nbk_comb left in its block's records (hcount[block] of them): the warps make the heavy slots' digests,
// then each thread does an attempt's ticket.
__global__ void __launch_bounds__(NB_THREADS, NBH_MINB) nbk_heavy(NebScan S, NebHeavy H0, NebHeavy H1, const nu32 *pairs0, const nu32 *pairs1, const nu32 *triples,
                          NebHvRec *hrec, const nu32 *hcount, nu32 hcap, nu32 *hits) {
  const nu32 n = hcount[blockIdx.x];
  if (!n) return;
  NebHvRec *R = hrec + (nu64)blockIdx.x * hcap;
  const nu32 lane = threadIdx.x & 31u;
  // Warp w takes records w, w + 8, ...: 32 of them at a time, lane k reading the rows of the k-th, so the warp waits for
  // its records once a 32.
  const nu32 warps = NB_THREADS / 32u;
  for (nu32 first = threadIdx.x >> 5; first < n; first += 32u * warps) {
    const nu32 mine = first + warps * lane;
    nu32 f = 0, a0 = 0, a1 = 0, b0 = 0, b1 = 0;
    if (mine < n) {
      const NebHvRec *r = R + mine;
      f = r->flags;
      a0 = r->x[0][0];
      a1 = r->x[0][1];
      b0 = r->x[1][0];
      b1 = r->x[1][1];
    }
    const nu32 have = (n - first + warps - 1u) / warps;
    for (nu32 k = 0; k < have && k < 32u; k++) {
      nu32 *d = R[first + warps * k].d;
      const nu32 fk = __shfl_sync(0xffffffffu, f, k);
      const nu32 a0k = __shfl_sync(0xffffffffu, a0, k), a1k = __shfl_sync(0xffffffffu, a1, k);
      const nu32 b0k = __shfl_sync(0xffffffffu, b0, k), b1k = __shfl_sync(0xffffffffu, b1, k);
      if (fk & 1u) nb_hv_digest(H0, a0k, a1k, d, lane, S.one);
      if (fk & 2u) nb_hv_digest(H1, b0k, b1k, d + 8, lane, S.one);
    }
  }
  __syncthreads();
  for (nu32 i = threadIdx.x; i < n; i += NB_THREADS) {
    const NebHvRec *r = R + i;
    const nu32 f = r->flags;
    const nu32 *d0 = (f & 1u) ? r->d : nebk_digest(r->x[0][0], pairs0, triples);
    const nu32 *d1 = (f & 2u) ? r->d + 8 : nebk_digest(r->x[1][0], pairs1, triples);
    nebk_ticket2(&S, r->nonce, r->key, d0, d1, hits);
  }
}
