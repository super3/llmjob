// The NEB core on NVIDIA cards: CUDA's names for what neb_host.inc and neb_kernel.h need. All of the
// core is in those two files; the AMD core (amd/neb_hip.cpp) is the same with HIP's names.
#include <cuda_runtime.h>

#define G(x) cuda##x
#define NB_VENDOR "nvidia"
#define NB_PROP cudaDeviceProp
// Turing and newer: the cards the build makes code for.
#define NB_MIN_OK(p) ((p).major * 10 + (p).minor >= 75)
// Timed with tools/nebbench.js on an RTX 4090 (28 Nov 2026): 2^22 threads a launch, 20.5 G nonces/s on the
// recorded Kepler model, against 19.8 with 2^20; one nonce a thread between ticket steps (two: 19.0).
#ifndef NB_SCREEN_LOG2
#define NB_SCREEN_LOG2 22
#endif
// nbk_lean's launches of 2^19 threads (neb_host.inc): an RTX 4090 holds 5 of its blocks an SM (48 registers), 640 in
// all, so a launch of 2^18 threads (1,024 blocks) was 1.6 waves and ran its last part with the card a third full.
// On the recorded Kepler model (Windows, 29 Nov 2026): 23.75-23.9 G nonces/s against 22.9-23.15 with 2^18, and
// 23.65-23.75 with 2^20. Tried and not taken: launches of whole waves (640, 1,280 or 1,920 blocks: 21.7, 23.2, 23.7),
// six blocks an SM by launch bounds (23.6), and 2^26 nonces a launch (Kepler level, TESS 3% slower).
#ifndef NB_LEAN_LOG2
#define NB_LEAN_LOG2 19
#endif
// nbk_lean's tickets look at the top word first (neb_kernel.h, nebk_ticket): 24.3-24.5 G nonces/s on the recorded
// Kepler model against 23.75-23.85 (Windows, 29 Nov 2026).
#ifndef NB_LEAN_TOP
#define NB_LEAN_TOP true
#endif
// nbk_scan's tickets look at the top word first too, the rare tie finished by nbk_ties (neb_kernel.h, nebk_ticket):
// 61 registers against 56, still 4 blocks an SM. On the recorded TESS model with its table (rig01, 29 Nov 2026):
// 15.44-15.52 G nonces/s against 15.30-15.35. verify-core passes with every hit sent the tie way (NEBK_TIE_ALL).
#ifndef NB_SCAN_TOP
#define NB_SCAN_TOP true
#endif
// And it reads one word a sample, the live byte and the row together, so a candidate's rows need no second pass
// (neb_kernel.h, nebk_screen_w): TESS with its table 15.79-15.95 G nonces/s against 15.40-15.43, TESS alone 18.5-18.6
// against 18.0 (rig01, 29 Nov 2026).
#ifndef NB_SCAN_W
#define NB_SCAN_W 1
#endif
// The triple build keeps a tile's rows a in shared memory (neb_host.inc, nbk_triple).
#ifndef NB_TRIPLE_NEAR
#define NB_TRIPLE_NEAR 1
#endif
// And each entry's errors on the thread's stack, packed for the dot-product instruction (neb_kernel.h, nebk_triple):
// on an RTX 4090 (29 Nov 2026, with the padded rows of NB_CONV_STRIDE) a TESS table of 17 GB in 1.46 s against 1.74
// with the errors a byte each, and a Kepler table in 1.11 s against 1.23. Tried and not taken: the tile's rows a of
// the factored layer's inputs in shared memory (Kepler 0.95 s, TESS 1.70 s), and db x_b + dc x_c made once a warp in
// shared memory (TESS 1.98 s against 1.86).
#ifndef NEBK_ERRS_ON_STACK
#define NEBK_ERRS_ON_STACK 3
#endif
// The conv sums read 8 entries a load from shared memory, and row a of the factored layer 16 bytes a load (each
// thread's row is its own, so a load is 32 sectors however wide): TESS 1.36 s against 1.47, Kepler 0.79 against 1.11.
#ifndef NB_CONV_WIDE
#define NB_CONV_WIDE 1
#endif
#ifndef NEBK_LOAD16
#define NEBK_LOAD16 1
#endif
#if defined(__CUDA_ARCH__)
#define NEB_DP4A(x, y) __dp4a((int)(x), (int)(y), 0)
#define NEBK_ABC(a, b, c, k) __byte_perm(__byte_perm((a), (b), 0x0040u + (k) * 0x0011u), (c), 0x4410u + (k) * 0x1100u)
#endif
#define NEB_DEV __device__ __forceinline__
#define NEB_HD __host__ __device__ __forceinline__
// A block's shared memory whose size the launch gives.
#define NB_SHARED_AT_LAUNCH(type, name) extern __shared__ type name[]
#define NEB_ATOMIC_INC(p) atomicAdd((p), 1u)
#define NB_ATOMIC_ADD64(p, x) atomicAdd((p), (x))
#define NEB_ATOMIC_ADD(p, x) atomicAdd((p), (x))
#define NEB_MULHI(u, n) __umulhi((u), (n))
#define NEB_CTZ(x) ((unsigned int)(__ffs((int)(x)) - 1))
#define NEB_POPC(x) ((unsigned int)__popc(x))
// NEB_MAD: which hash's adds run as multiply-adds by a 1 the compiler cannot see. 1: BLAKE3's; 2: ChaCha8's;
// 3: both. An SM issues about two adder instructions a clock (add, xor, rotate all count) and about two
// multiply-adds beside them (earn/tuning/quantus-benchmark.md, ubench), and these hashes are a third adds.
// Timed on an RTX 4090: BLAKE3's adds this way, 20.5 G nonces/s against 20.0; ChaCha8's too, no change.
#ifndef NEB_MAD
#define NEB_MAD 1
#endif
#if (NEB_MAD & 1) && defined(__CUDA_ARCH__)
#define NEB_ADDB(a, b, one) ((b) * (one) + (a))
#endif
#if (NEB_MAD & 2) && defined(__CUDA_ARCH__)
#define NEB_ADDC(a, b, one) ((b) * (one) + (a))
#endif
// Tried and not taken (RTX 4090, 28 Nov 2026): rotations as multiplies (x * 2^n plus the high word of that
// product, the 2^n from `one`), to move work from the adder to the multiplier: 22.65 G nonces/s against 23.4
// with ChaCha8's rotations by 16 and 8 that way, and slower the more rotations went. The high-word multiply
// costs more than the adder slot it frees. Rotations as the byte-permute instruction: no change.
// Profiled with Nsight Compute on nbk_lean (29 Nov 2026): the adder pipe is 89% busy and the multiply-add pipe 50%;
// a nonce takes about 750 adder instructions (the hashes' xors and rotations) and 400 multiply-adds (their adds).
// Tried and not taken: one rotation of each step as a 64-bit multiply by 2^16, its two halves passed to the next add
// (two multiply-adds) and the next xor (one three-input instruction). The adder went to 82% and the multiplier to
// 67%, but the longer chain made it slower: 23.2 G nonces/s on Kepler with BLAKE3's done so, 23.4 with ChaCha8's,
// 22.8 with both, against 23.85.
// Tried again (29 Nov 2026, rig01): ChaCha8's words 12 to 15 kept split for its rotations by 16 and 8, with the
// multiplier hidden from the compiler (it turns a multiply by 2^n into shifts): the adder went from 91% to 79% busy and
// the multiply-adder to 73% (an IMAD.WIDE takes two of its slots), but the issue stayed at 0.75 an SM clock and the
// instructions grew 6%: 23.0 G nonces/s against 24.4. With two nonces a trip in nbk_lean for more independent work
// (95 registers, no spills): 22.9; two nonces a trip alone: 24.4, level. Launch bounds of 5 blocks an SM: 23.4 (spills).
// ChaCha8's adds as multiply-adds too (NEB_MAD 3): level. The screen is the adder's: about 676 of its 1,120 instructions
// a nonce are the hashes' xors and rotations.

// Sparse rows (off by default, NB_SPARSE_MAX in neb_host.inc) are done a warp a record from the gathered rows
// (cuda/neb_third_w.inc). On the recorded Kepler model with sparse rows of at most 2,000 entries (rig01, 29 Nov 2026):
// the buckets took 28 ms of a 2^30-nonce scan against 63 ms with nbk_third (31 ms without the vector loads of the
// slots, 48 ms with every lane's runs padded alike, 63 ms with the lanes splitting each run slot by slot), and reading the rows themselves instead of the gathered rows took
// 8.0 ms against 4.3 at 700 entries. Still a loss: 891 MH/s evaluated against 1,018 without sparse rows.
#ifndef NB_THIRD_WARP
#define NB_THIRD_WARP 2
#endif
// Tried and not taken (rig01, 29 Nov 2026): rotations as two multiply-adds, mad.lo(x, 2^n, mul.hi(x, 2^n)), with 2^n
// where the compiler cannot see it. Each moves an instruction off the adder for two on the multiply-adder, but
// IMAD.HI takes two of its slots and the issue stayed at 0.75 a clock: 24.28 G nonces/s on Kepler against 23.67 with
// BLAKE3's rotations by 16 done so, 23.14 with ChaCha8's too, and 21.9-22.2 with more.
// Heavy models: attempts with 3 or 4 live rows of a slot with no triple table, evaluated in full a warp an attempt in
// a combined scan (cuda/neb_heavy_w.inc).
#ifndef NB_HEAVY
#define NB_HEAVY 1
#endif
#include "../neb_host.inc"
