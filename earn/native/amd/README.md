# Pearl mining core for AMD GPUs (MVP)

A HIP port of the Pearl core in `../src`, for AMD Instinct and Radeon cards. It builds
`pearl_core_hip.node`, an addon with exactly the CUDA core's interface: `pearl_core.cc`
is compiled unchanged against a HIP host. The app tries it first when nvidia-smi lists no
NVIDIA card, and loads it with no fallback when asked to (`--core amd` or
`PEARL_CORE_VARIANT=amd`, see below). Linux releases carry it from v0.6.8, built by
`native-core.yml`'s `ubuntu-latest-hip` job. The Windows installer carries one built with
AMD's HIP SDK by its `windows-2022-hip` job, which no Windows Radeon has run yet.

**Status: mines on RDNA 3 and RDNA 4 cards, and on RDNA 2 (RX 6600 and RX 6800, 12 November) with
every hit checked; not yet run on CDNA (Instinct).** On gfx9 and gfx103x the app and the CLI mine with every hit checked: a fold whose layout
differs on the card would have every share rejected, and a pool can ban the address for that, so
each hit is recomputed in JS as the pool's verifier does before it is sent, and the card stops at
the first wrong one ("Untested cards mine with every hit checked", below). No setting turns the
check off: a kind of card leaves it by a change to `resolve_fold`, once one has passed the steps
under "Testing on real hardware". On 22 October,
unchanged, it passed steps 1-5 under "Testing on real hardware" on Salad: an RX 9070 XT (gfx1201)
at 93.8 TH/s and an RX 7900 XTX (gfx1100) at 38-50 TH/s depending on the PC, every checked hit
right and every share accepted on Kryptex (`earn/tuning/benchmark.md`, "AMD Radeon", notes). It was written
with no AMD card: correctness was first shown by running the same kernel source on the CPU
through HIP-CPU, with the matrix instructions emulated from AMD's documented lane layouts, and
checking hits against the JS reference the way the pool does. RDNA 2 runs the `dot4` fold. On 12 November, on a
lent HiveOS rig, it passed steps 2, 3 and 5 under "Testing on real hardware" on an RX 6600 (gfx1032)
and an RX 6800 (gfx1030): every fold check word right, verify-hits 400 of 400, and Kryptex accepted
every share (4, then 6 in a 10-minute run), none rejected. At the owner's 1400 MHz core cap an RX 6600 did 7.9 TH/s and the RX 6800
17.2, 85% of what the card's bare `v_dot4` did at that clock, and 107.7% of SRBMiner 3.8.6 on the same cards
(`earn/tuning/benchmark.md`, "RDNA 2 on a lent HiveOS rig"). Since then the `dot4` fold takes its A' words from
other lanes by DPP and stages 64-byte slabs: 8.46 and 18.36 TH/s there (+6.4%), 114.6% of SRBMiner; and on 13 November reads
8 bytes at a time and runs a slab loop of its own (below): 8.90 and 19.28 TH/s in the CLI, 120-121% of SRBMiner on
three cards at once. gfx103x stays among the checked cards until it has mined in a release.

This folder reads `../src` and writes only to `./build`. Building it changes nothing in the
NVIDIA build. `native-core.yml` builds both: the AMD core in its own `ubuntu-latest-hip` and
`windows-2022-hip` jobs.

## What is here

| File | What it is |
|---|---|
| `build-amd.sh` | builds the GPU addon, the CPU (HIP-CPU) addon, or runs the compile check |
| `src/pearl_amd_kernels.h` | every kernel the AMD core launches: the portable part of `pearl_kernel.cu`, then the folds |
| `src/pearl_amd_fold.h` | the AMD folds, their instruction layouts and CPU emulations, and the transcript hash kernel |
| `src/pearl_host_hip.cpp` | the host: `pearl_host.cu`'s C API on HIP |
| `compat/gpu`, `compat/cpu` | stand-ins for `<cuda.h>`, `<cuda_runtime.h>` and `<mma.h>` |
| `test/pearl_amd_foldtest.cpp` | runs each fold on random operands and checks every transcript word against the CPU; the layout check on hardware |
| `test/pearl_amd_peak.cpp` | times the RDNA matrix instruction with little or nothing else in the loop, and the clock it runs at; timing only |
| `test/verify-hits-profile.js` | `../probes/verify-hits.js` at a profile you choose (that one is fixed to mainnet) |
| `test/run-cpu-checks.sh` | every check that runs without a GPU |

## How it works

**The portable kernels are the CUDA core's own.** BLAKE3, the commitment trees, seeds,
noise, materialise and restamp are the first 1,188 lines of `pearl_kernel.cu`.
`build-amd.sh` copies the file up to the line `// A 16-byte global->shared copy that does
not pass through registers` (where the NVIDIA folds start) into
`build/gen/pearl_kernel_portable.cu` and compiles that. If the line moves, the build
stops and says so, so the two cannot drift silently.

**The folds are new.** Each computes C = A' x B'ᵀ in int32 over k and, at each of the 16
chunk ends, XORs every region's 256 running sums into that region's transcript word.
Each fold writes all 16 words of every region of the batch, and `pearl_amd_hash` hashes
them in a kernel of its own (as the CUDA core does on GA100 and Hopper). A build with
`-DPEARL_AMD_FUSE=1` hashes inside the fold instead (below).

| Fold | Targets | Instruction | Tile |
|---|---|---|---|
| `mfma16` | gfx942, gfx950 (MI300X/A, MI325X, MI350X, MI355X) | `v_mfma_i32_32x32x16_i8`, wave64 | 128x256, 4 waves of 64x128 |
| `mfma8` | gfx908, gfx90a (MI100, MI210, MI250, MI250X) | `v_mfma_i32_32x32x8_i8`, wave64 | 128x256, 4 waves of 64x128 |
| `wmma11` | gfx11 (RX 7000, Radeon PRO W7000, Ryzen AI 300 and Max) | `v_wmma_i32_16x16x16_iu8`, wave32 | 128x256, 8 waves of 64x64 |
| `wmma12` | gfx12 (RX 9060, RX 9070, Radeon AI PRO R9700) | `v_wmma_i32_16x16x16_iu8`, RDNA4 layout, wave64 (wave32 on Windows) | 512x256, 16 waves of 128x64 (128x256, 8 waves of 64x64 on Windows) |
| `dot4` | gfx1030-1032 (RX 6600 to 6950, Radeon PRO W6600 and W6800, V620); gfx11 and gfx12 only in a build with `-DPEARL_AMD_PF2=0` | `v_dot4_i32_i8` (`v_dot4_i32_iu8` on gfx11 and gfx12) from registers, wave32 | 128x256, 8 waves of 64x64 |
| `ref` | any (the baseline) | `v_dot4_i32_i8` where the card has it, else scalar | 32x64 |

The region pattern lines up with every one of these layouts. In a 32x64 block of C each
lane's accumulators belong to one region (two on RDNA, split by register), the eight
lanes that share a region differ in lane bits 0, 3 and 4, and three XOR shuffles finish
it. Lane r of the eight keeps words r and r + 8, so a region's transcript stays in
registers until the tile ends. The 16x16x16 WMMA on RDNA3 needs A and B duplicated in
both half-waves; the fold loads them that way.

**RDNA 4 on Linux mines a tile of its own** (`PEARL_AMD_REG2`, since 15 November): 32 rows
by 8 columns, rows {0-7, 16-23, 32-39, 48-55} and columns {0, 1, 16, 17, 32, 33, 48, 49}.
A lane of the `wmma12` fold holds 32 rows by 4 columns of its wave's C, so such a region
is two lanes: a chunk's readout is one word a lane, one DPP step and one XOR, not four
words through three cross-lane steps. The miner picks the tile, so the core reports it
(`core.tile`) and hashes its pattern into job_key, and config52 and the proofs carry it,
as the CUDA rotation fold does. +0.6% on an RX 9070 XT and up to +1.0% on an RX 9060 XT;
Kryptex took its shares. The Windows core has no wrap readout, so it keeps the profile's tile.

RDNA 2 has no matrix instruction, but by AMD's figures its `v_dot4_i32_i8` does 4 int8 MACs a lane
a clock, 256 a CU a clock: RDNA 3's WMMA rate. The `dot4` fold is the matrix folds' code (tile,
operand layout, staging, readout, store) with dot4s from registers in place of the instruction.
Each lane holds 8 rows by 8 columns of each 32x64 block, laid out so the region rules above hold
(`PearlAmdDot4` in `pearl_amd_fold.h`), and a k-step of 4 bytes is 24 words read from LDS and 128
dot4s a lane. On RDNA 2 the eight lanes of a dpp8 group hold the same eight A' rows, so each reads one of
them and every dot4 takes its A' word from the lane that read it, through the dot4's own dpp8 operand
(`PEARL_AMD_DOT4_DPPA`): 10 words read a k-step, not 24, each read 8 bytes wide since 13 November, so one
`ds_read_b64` serves two k-steps (`PEARL_AMD_DOT4_DPPA_KB`). And its slab is 64 bytes (`PEARL_AMD_DOT4_SLAB`;
the host lays out each fold's operands by that fold's slab), half the barriers of 32. Since 13 November RDNA 2 runs
a slab loop of its own (`PEARL_AMD_DOT4_ADDR`): buffer loads, LDS laid out so a slab's two buffers are one SGPR
offset apart, and every LDS address a lane base plus that offset plus an immediate, so a slab spends 6 VALU on
addresses, not about 51; and A' rows swizzled in LDS (`PEARL_AMD_DOT4_SWZ`), which takes the A' reads from 4 rows a
bank to 2 and the staging stores from 2 to none. The Linux core only. The reference fold reads both operands from LDS for every dot4, which is why it is
slow. The compiler first merged each row's reads for a slab into two 16-byte reads and waited on
each just before its dot4s, which spilled on gfx11 and ran at 10.2 TMAC/s on an RX 7800 XT; an
empty asm between k-steps keeps the reads apart and in flight (`PEARL_AMD_DOT4_SPLIT`), and the
fold runs at 18.0-18.1 there, in RDNA 2's loop. That card's `v_dot4_i32_iu8` did 18.5-19.2
TMAC/s in a kernel of nothing but dot4s, so the fold gets 94-98% of what the card's dot4 can do;
its own `wmma11` folds at 32.8. Per CU and clock, that dot4 rate is about half what AMD's figures
give RDNA 2's `v_dot4_i32_i8`; no RDNA 2 card has measured it. What an RDNA 2 card gets is
projected in `earn/tuning/benchmark.md` until one runs it. RDNA 3 and RDNA 4 release builds have no `dot4`
fold: it is slower there than their WMMA folds, and in their PF2 loop it spilled (before the
split; not tried since).

The matrix folds and `dot4` stage 32 bytes of k at a time through LDS, and read A' and B' in per-tile
order: each 128-row tile of A' and 256-row tile of B' is stored as k / 32 slabs of [rows][32
bytes] (`pearl_materialize16_tiled`, the kernel the CUDA tall fold's draw uses), so a block's
slab is one contiguous run of whole cache lines. Row-major, it was 32 bytes of every row's
128-byte line, and the next three slabs fetched the same lines again. On an RX 9060 XT (gfx1200,
4 MB of L2) that took the fold alone from 15.4 to 52.1 TMAC/s at the mainnet batch, and
hashrate.js from 21.75 to 51.3 TH/s (PC `a777486d`, 23 October). `-DPEARL_AMD_TILED=0` builds
the row-major layout. The reference fold reads row-major operands.

**RDNA 4 spends as few VALU as it can around its WMMAs.** On RDNA 4 a VALU instruction doesn't overlap
the matrix work: each one costs about a cycle of WMMA time (`test/pearl_amd_peak.cpp`, `earn/tuning/benchmark.md`,
4 November). So the RDNA 4 fold reads each lane's fragments for both k-steps of a slab with one 16-byte
LDS load (`PEARL_AMD_KPAIR`: a slab's k-steps may take its bytes in any order, as long as A' and B' take
them alike), and loads its slabs with buffer loads, whose base and slab offset are scalar
(`PEARL_AMD_BUFLD`). Before, the fold added the slab to each lane's 64-bit address for every global
load and made new LDS addresses for most fragments, about 9 VALU a slab of 32 WMMAs. On an RX 9070 XT
the two took `hashrate.js` from 115.8 to 125.6 TH/s on one PC (+8.5%).

**RDNA 3's gfx1100 and gfx1101 load their slabs with buffer loads too** (`PEARL_AMD_RDNA3_BUFLD`:
`PEARL_AMD_BUFLD` with `PEARL_AMD_TID`, 7 November, issue #287 item 2). Its fragments are 16 bytes
already, so KPAIR has nothing to give it, but its fold spent 12 VALU a slab on load addresses, mostly in
chains of 64-bit adds, and now spends none. On RDNA 3 a chained VALU beside the WMMAs costs about 4-5
clocks of WMMA time and a lone one about 1 (`test/pearl_amd_peak.cpp` on an RX 7900 XTX and an RX 7800
XT). Against the release on the same PC, the fold alone ran +1.02 to +1.25% a round and `hashrate.js`
+0.66 to +0.77% on an RX 7900 XTX (PC `57cc1801`), and +0.81 to +1.34% and +0.75 to +0.82% on an RX 7800
XT (`72dd708c`); TID alone gave +0.16% and +0.04% on the XTX, so the gain is the loads'. verify-hits
checked 400 of 400 hits on both. gfx1102, gfx1150 and gfx1151 weren't
measured and keep their global loads, and the Windows core leaves it out (`SET_OS` in `build-amd.sh`).
`-DPEARL_AMD_RDNA3_BUFLD=0` builds the fold without it. Only gfx11 and gfx12 code takes buffer loads,
whatever the setting.

**gfx1100 and gfx1101 also build three of RDNA 4's staging switches** (`PEARL_AMD_RDNA3_SET`: `PEARL_AMD_PFX`,
`PEARL_AMD_CRANK` and `PEARL_AMD_SCHEDB`, 7 November, issue #287 item 8). CRANK takes rank 128 at compile time,
which drops the per-slab division and the readout code an even slab never ran (the fold's code goes from 48 LDS
loads to 32) and makes a slab pair one block; SCHEDB keeps the WMMAs on their side of each barrier. Alone the two lost 1.2% on an RX 7800 XT: in the merged block three of the pair's six
slab loads sat just before a barrier whose fence waits for them, with no WMMA in between. PFX's LDS-only fence
lets those loads run on, so each gets 32 to 96 WMMAs. 226 VGPRs, 6 waves. Against the buffer-load fold on the
same PC, with a twin of it for the noise, the fold alone ran +0.60 to +0.88% a round and `hashrate.js` +0.89 to
+1.20% on an RX 7900 XTX (PC `28a12f15`), and +0.83 to +0.89% and +0.83 to +0.93% on an RX 7800 XT (`72dd708c`);
verify-hits checked 400 of 400 hits on the 7800 XT, and on Kryptex the XTX got 6 accepted shares and 0 rejected
in 10 minutes. The same with the loads pinned two slabs ahead (`PEARL_AMD_PF2PIN`, below) was about 0.2% slower
in the fold on both cards and in `hashrate.js` on the 7800 XT. It follows `PEARL_AMD_RDNA3_BUFLD`, so the other
gfx11 targets and the Windows core keep their code; `-DPEARL_AMD_RDNA3_SET=0` builds the fold without it.

**On top of that, RDNA 4 builds six more cuts** (`PEARL_AMD_RDNA4_SET`, 4 November). The wrap
readout picks the keep word's half with a scalar branch instead of selects (`PEARL_AMD_RDSEL`) and
skips a register copy before `v_permlanex16` (`PEARL_AMD_RDPERM=2`). The slab loop takes rank 128 at
compile time, so a chunk is a constant 4 slabs and the per-slab division goes (`PEARL_AMD_CRANK`),
with a `sched_barrier` before each slab's stores so the compiler can't move the WMMAs past the
barrier (`PEARL_AMD_SCHEDB`). And LDS rows are 32 bytes, their two halves swapped by row bits, where
they were 48 with padding, with each thread's store and read offsets pinned in registers
(`PEARL_AMD_LDS32`, `PEARL_AMD_LDS32_PIN`). Together `hashrate.js` read +4.3 to +4.6% on an RX 9070
XT and +4.6 to +5.4% on an RX 9060 XT, each interleaved on one PC, on three PCs a card, and
verify-hits passed 400 of 400 every time. CRANK makes the fold assume rank 128, so the card's caps
say so (`PEARL_AMD_CAP_RANK`) and the host refuses any other rank. `-DPEARL_AMD_RDNA4_SET=0` builds
the fold without them. The Windows core leaves them out, as it does the wrap readout: they were timed
only with ROCm's clang 22. Tried with them and left out: one array for both LDS tiles
(one LDS array for both tiles, level), a split slab barrier (1.1-1.4% slower on top) and 8 waves a SIMD
(2.1-2.6% slower); see `earn/tuning/benchmark.md`.

**With the set, the readout runs later and in three chains** (issue #287 item 4, 7 November). After
the six cuts the slab loop has no VALU but the readout's, about 88 instructions a chunk, run after
the chunk's last WMMAs. `PEARL_AMD_RDLATE=2` moves the XORs of a chunk's sums into the next slab,
after its fragment loads are issued, and the cross-lane steps and the keep one slab later, so they
run while those loads are in flight. `PEARL_AMD_RDTREE=1` XORs each region's 32 sums as three
chains, not one, which takes most of the readout's `s_delay_alu` waits out. Both are on by default
with the set (so Linux gfx12 only), and RDLATE falls back to 0 in a build that changes the set's
slab loop or ablates the fragment loads or the readout. `hashrate.js` against the release,
interleaved on one PC: +1.66 to +1.72% on an RX 9070 XT (k 8192) and +1.38 to +1.42% on an RX 9060
XT (k 4096), a copy of the release within 0.02%. verify-hits passed 400 of 400 on both cards, and
Kryptex accepted every share (15 of 15 on the 9070 XT, 7 of 7 on the 9060 XT). The fold
takes 213 VGPRs, not 201, and still runs 6 waves a SIMD. `-DPEARL_AMD_RDLATE=0 -DPEARL_AMD_RDTREE=0`
builds the release's fold, byte for byte.

**RDNA 4's wave32 blocks are 256x256, 16 waves** (`PEARL_AMD_W12_WR=4`, 14 November; the default was this until the
wave64 fold's 512x256 block, below). On RDNA 4 the slab loads from L2 cost
energy more than time: on a power-capped RX 9070 XT the fold with no staging ran 8.7% higher clock and did the same work
a clock (ablation 32), and the loads alone are 5% on an RX 9060 XT. A 256-row block loads a third fewer bytes a MAC.
It runs 8 waves a SIMD (two blocks a WGP, `amdgpu_waves_per_eu(8)`) in 192 VGPRs with no spills, which needs the late
readout off (`PEARL_AMD_RDLATE` 0; `PEARL_AMD_RDTREE` stays). At 4 waves a SIMD it was 7.8% slower. Against the
128x256 block on one PC, `hashrate.js`, 4 rounds with a twin within 0.3%: RX 9070 XT +1.2 to +1.5%, RX 9060 XT +1.5 to
+1.9%, the fold bit-exact and verify-hits 400 of 400 on both. The wmma12 fold's tile and thread count are its own
(`PEARL_AMD_W12_BM`, `PEARL_AMD_W12_T`, in the host's fold table and the fold test). The Windows core (built with
`PEARL_AMD_RDNA4_SET=0`) and stamp builds keep the 128x256 block; `-DPEARL_AMD_W12_WR=2` builds it anywhere.

RDNA 4 also takes its tiles in a different order (`PEARL_AMD_WALK`, gfx1200 and gfx1201 only):
supertiles about the size of what the card holds at once, 8 x 8 tiles on an RX 9070 XT and 4 x 8
on an RX 9060 XT (of the 256x256 blocks; 8 x 12 and 4 x 12 of the 128x256 ones), every other row of them backwards.
The 512x256 blocks keep those shapes: half as many of their tiles, what the card then holds, raced level. The blocks on
the card at once then need a quarter to 40% fewer bytes from past the L2 than the old 16-wide rows. Raced on Salad on 7 November
against v0.6.13's order on the same PC (`hashrate.js`): RX 9060 XT +0.38% and +1.85% on two PCs,
RX 9070 XT +0.56% and +0.75%; hits checked and Kryptex accepted every share. `=2` also deals each
supertile's blocks to one sub-tile per shader array: 0.04-0.20% above `=1`, under the bar, and on an
RX 7900 XTX the stamps show blocks aren't dealt to the arrays in turn. RDNA 3 keeps the old order
(at batch 128 `=1` is that order, and `=2` was level), and so does the Windows core, which mines
k 2048. `-DPEARL_AMD_WALK=0` builds the old order to race against. `pearl_amd_fold.h` has the
reasoning; `earn/test/amdWalk.test.js` checks that every tile is folded exactly once and where the
walk is on.

**Hashing inside the fold** (`PEARL_AMD_FUSE`, on for RDNA 3's gfx1100 and gfx1101 since 15 November and RDNA 4's gfx1200 since 17 November; 6 and 7 November). Each
fold stores every region's 16 words, 128 MiB a batch, and `pearl_amd_hash` reads them back: 0.41-0.45 ms
of a 30-31 ms batch on an RX 9060 XT (1.4%), whose 322 GB/s makes that read slow. With it a block
instead ends its tile by putting its 128 regions in the B' staging LDS, and half its threads hash one
region each into the hit list, with the same region numbers. The fold got 0.33 ms slower (the hash's
VALU doesn't overlap the WMMAs) and the batch 0.11 ms faster. `hashrate.js` against the release,
interleaved on one PC: +0.34% on an RX 9060 XT (+0.30 to +0.38% a round, copies of each build within
0.08%) and +0.36 to +0.44% on another, with verify-hits 400 of 400 and 7 Kryptex shares, none rejected.
On an RX 9070 XT (gfx1201, k 8192) it lost 0.50%: the hash kernel there takes 0.23 ms of 33.6, and the
fold got 0.36 ms slower. On 7 November, on top of the late readout and the tile order, it lost 0.47% on a
9060 XT and read level on a second, noisier one, so it is off by default on every other target. On 15 November it
went on in gfx1100 and gfx1101 code (goal-rdna3a): those cards mine power-limited, and the fused fold neither stores
64 MiB of transcripts a batch nor reads them back. `hashrate.js`, rounds in turn with a twin: RX 7900 XT +0.6% (batch
11.32 against 11.50 ms), RX 7900 XTX +0.6% on a noisy PC, RX 7800 XT level alone and +0.3 to +0.5% with
`PEARL_AMD_FOLDQ2` (below); verify-hits 400 of 400. On 17 November it went on in gfx1200 code (goal-rdna4r) in a
form of its own for RDNA 4's REG2 readout, whose words are in LDS (QLDS) when the slab loop ends: after one barrier,
the first half of the block's threads each read a region's 16 words there and hash it. RX 9060 XT `hashrate.js` +0.5% in each of 5 rounds
against the release and a twin within 0.1% of it. The RX 9070 XT (gfx1201) read level, so it keeps the hash kernel.
The Windows core leaves it out. The caps say which a card has
(`PEARL_AMD_CAP_FUSE`). With it the host skips the hash kernel, gives the fold no transcript buffer,
and the fold's description says "hash in the fold". The fold test checks the fold's hits against
`pearl_amd_hash`'s over the same words. `-DPEARL_AMD_FUSE=1` turns it on for every target.

**On gfx1200, B' goes straight from memory into registers** (`PEARL_AMD_GB`, 17 November, goal-rdna4u), as AMD's
own gfx1201 int8 kernels do (DirectToVgprB). Each wave loads its next slab's four B' tiles with `buffer_load_b128`
into the registers the slab just used, after its last WMMA; only A' is staged through LDS. B' then needs no LDS
store or read, and the fold takes 184 VGPRs, not 191. `hashrate.js`, rounds in turn with a twin: RX 9060 XT +0.4%
on two PCs (same clock, more work a clock), verify-hits 400 of 400. The RX 9070 XT (gfx1201, power-held) lost 0.3%,
so it keeps the LDS path. `-DPEARL_AMD_GB=1` turns it on for gfx1201 too, `=0` off.

**On gfx1201 and gfx1200, the fold is wave64 with a 64-byte slab** (`PEARL_AMD_W64K`, 20 November, goal-f-amd). A wave64 lane
holds 4 bytes of a fragment a k-step, so one 16-byte load carries four k-steps. Each wave folds a 128x64 tile, loads B'
straight into registers and read A' from LDS four tiles at a time (since 26 November A' goes straight into registers
too, `PEARL_AMD_W64KD=2`); a slab is 64 bytes of k, so a MAC needs half the
A' reads, B' loads and barriers of the 32-byte wave64 slab. RX 9070 XT, `hashrate.js` against the wave32 fold and a
twin: +1.0 to +1.3% on one PC and +2.5% on another, every round; verify-hits 400 of 400 on both; Kryptex took its
shares. The gain is clock: the card is power-held and this fold issues fewer LDS instructions. Wave64 is a compiler
flag, and a target attribute on the fold alone doesn't work (HIP's always_inline helpers are wave32), so
`build-amd.sh` compiles each of the two alone with `-mwavefrontsize64 -DPEARL_AMD_WAVE64=1` and bundles its code object with
the others' (`arch_flags`, `hipc`). The code object reports `PEARL_AMD_CAP_SLAB64` and the host tiles that card's
operands by 64. `PEARL_AMD_CFLAGS=-DPEARL_AMD_W64K=0` builds the wave32 fold. The Windows core keeps it. On the RX
9060 XT (gfx1200) it runs with the fused hash and B' direct as before: +0.9% on one PC, verify-hits 400 of 400.
What lost is in `earn/tuning/benchmark.md`.

**The wave64 fold's blocks are 512x256, 16 waves** (`PEARL_AMD_W12_WR=8`, 22 December, s5-cu), one block a WGP. A block
loads a quarter fewer bytes a MAC than 256x256. Alone that lost 0.6 to 0.8%; three parts turn it into a win, all on with
the block:
- `PEARL_AMD_QMAP`: which wave folds which tile. A CU is SIMDs 0 and 2, or 1 and 3, and waves go to the CUs two at a
  time, so in plain order a CU's waves would use 40 KB of lines a slab. With the map they use 32 KB, the size of its L0.
- `PEARL_AMD_W64KS`: the slab barrier split in two. A wave signals after its last WMMA and waits after its readout, so
  the waves don't wait for each other's readouts.
- `PEARL_AMD_W64KM`: a second barrier in the middle of the slab. A wave asks for each half of a slab's A' half a slab
  early: the second half right after the slab barrier, the next slab's first half right after this one. So the waves
  ask for both together and share the loads. The split barrier and this one are worth about 1% each.

`hashrate.js` in turn with the 256x256 build and a twin of it: RX 9070 XT +1.9% and +1.2% on two PCs, RX 9060 XT
+1.3%, most of it clock at the same watts. The fold test is bit-exact on all three, and verify-hits found no bad hit (400
of 400 on the RX 9070 XT). It takes 192 VGPRs with no spills. The host pass can't see a target's own flags, so the code
object reports `PEARL_AMD_CAP_TALL`, and the host and the fold test tile that card's A' by 512 rows and launch 1024
threads. The wave32 fold, the Windows core, stamp and ablation builds keep their blocks.
`PEARL_AMD_CFLAGS="-mwavefrontsize64 -DPEARL_AMD_WAVE64=1 -DPEARL_AMD_W12_WR=4" ./build-amd.sh gpu gfx1200 gfx1201`
builds the 256x256 block (name the targets: the flags are for these two).

**That fold's registers are renumbered after the compiler** (`regbank.js`, 28 December). VGPRs sit in four banks,
register number mod 4, and the compiler ignores that: it gave A' and B' the same bank in 832 of the 1024 WMMAs. A WMMA
issues up to 1.5% faster with A' and B' in different bank pairs (0-1 and 2-3), and the readout's XORs and adds wait
when their sources share a bank. For each wave64 target `build-amd.sh` hands the code object to `regbank.js`, which
finds a one-to-one renumbering with few conflicts and patches it in. The program stays the same: same instructions,
order and size. It first checks that the disassembly assembles back to the original bytes, and any surprise stops the
build. Radeon AI PRO R9700, `hashrate.js`, 3 rounds: +1.42%, the twin -0.07%, verify-hits 400 of 400.
`PEARL_AMD_REGBANK=0` in the environment of the build leaves the compiler's numbers. The gfx1200 code gets the same
pass but has not been timed. The Windows core and the other targets don't have it.
These counts and timings are from the 256x256 block. The 512x256 block above gets the same pass. With both, the R9700 is
0.6 to 0.8% faster than v0.7.10, which has only the renumbering (28 December, verify-hits 400 of 400).

**On gfx1101, the two pipeline slots fold on two queues** (`PEARL_AMD_FOLDQ2`, host, 15 November). A fold launch
ends with a tail of partly used CUs and a gap before the next launch, 2.3-2.8% of a launch on an RX 7900 XTX from
the fold test's stamps. With slot 1's batches on a second queue, one fold starts while the other's last blocks run.
Reseed's draws wait for that queue, and its folds wait for the draws. On an RX 7800 XT `hashrate.js` read +0.2 to
+0.3% alone and +0.3 to +0.5% with the fused hash, verify-hits 400 of 400. On gfx1100 the two folds overlapped whole
and the clock fell (RX 7900 XTX -0.8%, RX 7900 XT -1.0%), so it is gfx1101 only. `PEARL_AMD_FOLDQ2=0` or `1` in the
environment overrides it.

**The host** (`src/pearl_host_hip.cpp`) is `pearl_host.cu` without the NVIDIA folds. It
picks the fold from the card's `gcnArchName` and checks it against the folds the loaded
code object actually has (`pearl_amd_caps`), so a build without the card's target fails
with a message rather than searching nothing. `PEARL_AMD_FOLD=ref|mfma16|mfma8|wmma11|wmma12|dot4`
overrides the choice. A batch is at most 256 column offsets (`PEARL_AMD_COL_BATCH`), which
keeps each pipeline slot's transcript buffer to 128 MiB at the mainnet profile, and 128 on
gfx1100 and gfx1101 (RX 7900 and RX 7800/7700 cards), which were faster there in the
miner's own loop (+0.1 to +1.8% a round, `earn/tuning/benchmark.md`), and on gfx1200 at k 8192 or more (the
16 GB RX 9060 XT, +0.55%: at 256 a batch's B' fills its 32 MB Infinity Cache). A build that sets `PEARL_AMD_COL_BATCH`
gets that cap on every card; the variable of that name in the environment can only lower it,
to measure widths on one build. All work
runs in order on one stream; proof reads use a second, and a hit's reads are waited for
once. `PEARL_AMD_TRACE=1` prints a line on stderr every 10 s with each batch's GPU time for
the fold and the hash, how long the GPU sat idle between batches, and the search thread's
waits.

**Untested cards mine with every hit checked.** A card whose fold has not run on its kind of card
in a release (gfx9, gfx103x, or one whose architecture HIP could not read) mines only for an opener
that checks every hit before sending it (createCore's `checkHits`, which the app and
`verify-hits.js` pass), and the core then reports `core.untested`. The miner recomputes each of
that card's hits with `../../src/shared/miner/checkHit.js`, the check `verify-hits.js` runs (4.6
ms a hit at k 2048, 8.6 at k 4096), and at the first wrong one sends nothing, stops that card for
the run and logs a line asking you to report it. `PEARL_AMD_UNTESTED=1` does not turn the check
off. It only lets an opener that checks nothing open such a card, which is for `hashrate.js`: it
sends no shares. In v0.6.8 and v0.6.9 it let such a card mine with no check, and the error there
told RX 6000 owners to set it for the reference fold those cards ran then. They now run `dot4`, so
a setting carried over must not vouch for it.

**RDNA 4 mines k 4096 or 8192.** At k 4096 a hash covers twice the MACs, so there are half the hashes
and readouts per MAC, and credit per MAC is the same at rank 128. On an RX 9070 XT and an RX
9060 XT that was +1.0 to +1.2% (`earn/tuning/benchmark.md`). Past 16 chunks the folds need the wrap readout:
chunk c goes into word c % 16 after a rotl 13 (`PEARL_AMD_KWRAP` in `pearl_amd_fold.h`). It costs
about 0.4% at k 2048, so only the gfx12 code objects have it; every other target keeps today's
readout and mines k 2048. The Windows core has it on no target, so RDNA 4 mines k 2048 there:
with it, the HIP SDK's clang 21 put 24 bytes of the gfx12 fold in scratch memory, where ROCm's
clang 22 on Linux uses none, and no Windows Radeon has run either readout (`KWRAP_OS` in
`build-amd.sh`). One build holds both, since only a gfx12 device pass defines
`__GFX12__`. The app opens each core with `cardK`, and the host reads the card's caps
(`PEARL_AMD_CAP_KWRAP`) and picks k 4096 or 8192 where it can (`pearl_host_card_k`). The core reports it as
`core.k`, and the miner builds that card's config52, job_key, share bound and proofs from it, so a
rig of RDNA 4 and RDNA 3 cards mines both k side by side without mixing them. A share says its own
k, so the pool needs nothing from us.

**The big gfx1201 cards and the 16 GB RX 9060 XT mine k 8192.** On an RX 9070 XT (64 CUs), k 8192 read +0.5 to
+0.9% over k 4096, and HeroMiners and Kryptex both took its shares. On an RX 9060 XT (gfx1200, 32 CUs) it was about
6% slower with the fold of 4 November and +0.9% with the fold of 16 November (`earn/tuning/benchmark.md`). So the host
picks k 8192 on gfx1201 with at least 56 CUs (RX 9070 XT and Radeon AI PRO R9700 at 64, RX 9070 at 56) and on
gfx1200 with 12 GB or more, and k 4096 on the rest: the 8 GB RX 9060 XT, and the 48-CU RX 9070 GRE, since nothing
between 32 and 64 CUs has been timed.
**k 16384 is no card's default.** On four RX 9070 XT PCs it read +0.65%, level, level and -1.6% against k 8192
(goal-rdna4o and goal-rdna4p, 16 November), and an RX 9060 XT lost 3.5% (its 32 MB Infinity Cache no longer holds a
batch's B'). `PEARL_AMD_K=16384` still asks for it. Instead the app times k 8192 against k 16384 on each gfx1201
card that opens at k 8192, about 150 s once a week while it mines, and keeps k 16384 only when it is clearly faster on
that PC (`earn/src/shared/kTrial.js`; the core takes the pick as `kPin`). `LLMJOB_K_TRIAL=0` turns that off.
k 8192 needs about 3,633 MiB of VRAM, k 16384 about 6,961 MiB. That doesn't crowd an LLM: the app reads VRAM through
nvidia-smi only, so on an AMD card it runs the smallest model (~4 GB), which fits beside k 8192 on
any of these 16 GB and 32 GB cards. `PEARL_AMD_K` (2048, 4096, 8192 or 16384) picks the k on any RDNA 4
card; another value is ignored, and the "mining on GPU" line says so. Without the free VRAM its k
needs, a card tries each smaller k down to 4096 (from 16384 or 8192), then stays at k 2048 (k 4096 takes
about 1,969 MiB against 1,137), and the line says why. If a pool turns down 3 shares at a larger k and takes none, the
miner mines k 2048 on every card for the rest of the run (`K_REJECT_LIMIT` in `pearlMiner.js`).

`build-amd.sh check` fails a release build (no `PEARL_AMD_CFLAGS`) in which a gfx12 target lacks
the wrap readout or any other target has it, or, on Windows, in which any target has it. The fold test folds k
4096 on RDNA 4 by default, not k 8192 where the card mines that (verify-hits.js and hashrate.js open
the core with `cardK`, so they use the mined k), and names it on its device line; a 7th argument picks another.
`-DPEARL_AMD_KWRAP=0` builds today's release, k 2048 everywhere, to race against;
`-DPEARL_FOLD_K=4096` puts the wrap readout on every target. `PEARL_PROFILE_K=K` on
`hashrate.js` and `verify-hits.js` pins a core to k K; `test/sweep.sh` does that for a variant
whose flags set `PEARL_FOLD_K`, and times every variant's fold over the same MACs as a k 2048
build.

## Checked without a GPU

HIP-CPU (github.com/ROCm/HIP-CPU) runs HIP kernels as C++ on the CPU. The same
`pearl_host_hip.cpp` and kernels build against it into `pearl_core_hipcpu.node`; in that
build each matrix instruction is replaced by an emulation written from AMD's Matrix
Instruction Calculator layout. Everything else in the fold is the source the GPU runs. The `dot4`
fold needs no emulation: the CPU runs its code as it is, with four multiplies for each `v_dot4`.

`test/run-cpu-checks.sh`, on 2026-10-09 (4 cores, about 8 minutes):

| Check | Result |
|---|---|
| fold check, 256x512 and 512x1024, all five folds | every region's 16 words match the CPU computation |
| core, `ref` / `mfma16` / `mfma8` / `wmma11` / `wmma12`, constant fill, m=256 n=512 | 400 of 400 hits verified each, 95-176 salts |
| core, `mfma16` and `wmma12`, hashed fill | 400 of 400 each |
| core, `mfma16`, m=256 n=8192 (two batches a salt) | 400 of 400, 13 salts |

Since the RDNA 4 change (k 4096), it also builds `pearl_core_hipcpu_kwrap.node` and
`pearl_amd_foldtest_cpu_kwrap` with the wrap readout, and checks them at k 2048 and k 4096. The
kwrap core opened with `cardK` must pick k 4096 and pass every hit at that k; with
`PEARL_AMD_K=2048`, or the default core, it must stay at k 2048. With `SHARE_DIR` set, the k 4096
runs write their shares there for `probes/refverify.rs`, the spec's own verifier (amdtest.sh's
`refverify` task).

With the `dot4` fold it also checks `dot4` at its other k-steps (`_dot4k8`, `_dot4k16`) and runs
the whole core with it at k 2048 and, with the wrap readout, k 4096. All 23 checks passed on 2
November, on a Salad box's 4 CPUs in 17 minutes (amdtest.sh's `cpuchecks`): `dot4` 400 of 400 hits
at both k.

"Verified" is `verify-hits.js`'s check: Merkle proofs, seed chain, noise and fold
recomputed in JS, and the jackpot hash must match the core's exactly. The fold check was
also run with deliberate mistakes: a layout's lane-to-row map, its k offsets, a shuffle,
the column offset, the transcript word index, RDNA4's register split and RDNA3's
half-wave loads. Each one failed. (Swapping rows inside one region passes, and should:
it cannot change a transcript.)

What this cannot show: that the hardware matches the documented layouts. Step 2 below
checks that first.

One HIP-CPU problem had to be worked around: it can run work queued on the null stream
while earlier null-stream work is still running, which let a redraw rewrite A' under a
fold still reading it (about 1 hit in 6 failed in one run). The host now queues
everything on a stream of its own, which behaves the same on a GPU.

## Compile check

`./build-amd.sh check` with ROCm 7.2.4's hip-clang (LLVM 22). Every fold has no spills and
no scratch memory on every target:

| Target | Fold | VGPRs | AGPRs | LDS | Waves/SIMD |
|---|---|---|---|---|---|
| gfx908, gfx90a | mfma8 | 168 | 128 | 36 KB | 1 |
| gfx942, gfx950 | mfma16 | 168 | 128 | 36 KB | 1 |
| gfx1030, gfx1031, gfx1032 | dot4 | 215 | - | 60 KB | 4 |
| gfx1030, gfx1031, gfx1032 | ref | 42 | - | 13.5 KB | 16 |
| gfx1100, gfx1101 | wmma11 | 226 | - | 36 KB | 6 |
| gfx1102, gfx1150 | wmma11 | 240 | - | 36 KB | 4 |
| gfx1151 | wmma11 | 240 | - | 36 KB | 6 |
| gfx1200, gfx1201 | wmma12 (wave64) | 192 | - | 32 KB | 4 |

The hash kernel takes 49-52 VGPRs and the reference fold 40-46 everywhere. The wmma12 row is the wave64 fold with
the 512x256 block (22 December); the 256x256 one takes the same registers and 16 KB. The wave32 fold's 128x256 block
on 7 November was the RDNA 4 set's (`PEARL_AMD_RDNA4_SET`, 4 November) with the late readout (`PEARL_AMD_RDLATE=2`,
`PEARL_AMD_RDTREE=1`, 7 November) and the tile order (`PEARL_AMD_WALK`, 7 November): 213 VGPRs and 24 KB of LDS (214 on gfx1200 with
`PEARL_AMD_FUSE=1`), against 201 without the late readout, 193 and 36 KB without the set, and 198 before `PEARL_AMD_KPAIR` and `PEARL_AMD_BUFLD`
(CI check, 7 November). Its 7 waves are what the registers allow; it
runs 6, since a block is 8 waves, 2 to a SIMD. The Windows core's is still 193 and 36 KB. The gfx1100 and
gfx1101 rows have RDNA 3's buffer loads and staging cuts (`PEARL_AMD_RDNA3_BUFLD`, `PEARL_AMD_RDNA3_SET`):
226 VGPRs, against 232 with the loads alone and 240 without either, as the Windows core and the other gfx11
targets build it. On 2 November, with the
`dot4` fold, every row was the same as before but gfx103x's new `dot4` row; RDNA 2's loop built for
gfx1101 (`-DPEARL_AMD_PF2=0 -DPEARL_AMD_DPP=0`) put `dot4` at 205 VGPRs, 6 waves. A release check
also fails a target without the fold the host runs on it (`folds_of` in `build-amd.sh`).
`./build-amd.sh gpu` builds all 14 targets into one addon (about 2 minutes) and the fold check
binary.

## Building

On Linux you need ROCm 7.x with hip-clang (`rocm-llvm`, `hip-dev`,
`rocm-device-libs`; for running, `rocm-hip-runtime`), Node 22 and node-addon-api:

```sh
cd earn/native/amd
npm install --no-save node-addon-api
./build-amd.sh gpu                  # all 14 targets
./build-amd.sh gpu gfx1100          # or just your card's, which is faster
./build-amd.sh check                # registers, scratch and LDS per fold and target
```

The CPU build needs HIP-CPU, TBB (`libtbb-dev`) and clang:

```sh
git clone https://github.com/ROCm/HIP-CPU /tmp/hip-cpu
HIP_CPU_PATH=/tmp/hip-cpu ./build-amd.sh cpu
./test/run-cpu-checks.sh
```

The addon links `libamdhip64.so.7`, so the machine it runs on needs the ROCm 7 runtime.

### Windows

You need AMD's HIP SDK 7.2 for Windows (its installer sets `HIP_PATH`), Visual Studio's C++
tools, Node 22 and Git Bash. Start Git Bash from the "x64 Native Tools Command Prompt", so
MSVC is on PATH, then:

```sh
cd earn/native
npm install --prefix . --no-save node-addon-api node-gyp
amd/build-amd.sh winlib               # the 10 Radeon targets
amd/build-amd.sh winlib gfx1100       # or just your card's, which is faster
PEARL_BACKEND=hip npx node-gyp rebuild
cp build/Release/pearl_core.node amd/build/pearl_core_hip.node
```

`winlib` compiles the kernels and host with the SDK's clang into `build/win/pearl_hip.lib`,
and node-gyp links it with `pearl_core.cc` (`binding.gyp`, `PEARL_BACKEND=hip`), as it links
the CUDA core. Both halves use the static C runtime. The addon links `amdhip64_7.dll`, which
AMD's graphics driver installs in System32, so a PC with the driver needs nothing else. There
are no Instinct targets: AMD's Windows runtime is for Radeon cards. `check` works on Windows
too, and `winlib` also builds `build/pearl_amd_foldtest.exe`, the layout check below; CI
uploads it as `pearl-amd-foldtest-windows-2022`.

## Testing on real hardware

On a Linux box with an AMD GPU, ROCm 7.x installed, and the user in the `render` and
`video` groups:

```sh
# 1. Build for the card.
rocminfo | grep -m1 -o 'gfx[0-9a-f]*'                  # the card's target, e.g. gfx1100
cd earn/native/amd
npm install --no-save node-addon-api
./build-amd.sh gpu gfx1100

# 2. Layout check: every fold the card has, against the CPU. Must end in PASS.
./build/pearl_amd_foldtest
./build/pearl_amd_foldtest 2048 2048 3                # bigger; the CPU side takes ~10 s
./build/pearl_amd_foldtest 16384 16384 1 20 0         # timed only: each fold's rate in TMAC/s

# 3. The whole core at the mainnet profile, checked as the pool checks it. On a gfx9 or
#    gfx103x card, which hasn't run the core yet, steps 3 and 5 check every hit themselves;
#    step 4 checks none and sends nothing, so give that one line PEARL_AMD_UNTESTED=1. It
#    turns no check off.
#    Must print PASS with 400 verified. The reference fold is slow, so give it an easier target.
node ../probes/verify-hits.js build/pearl_core_hip.node 120
PEARL_AMD_FOLD=ref node ../probes/verify-hits.js build/pearl_core_hip.node 300 236

# 4. Hashrate, the number the app shows.
node ../probes/hashrate.js build/pearl_core_hip.node 60 10

# 5. Mine on the pool through the CLI.
cd ../..
PEARL_CORE_VARIANT=amd node src/cli/earn-cli.js --address <prl1p...> --mode mining
```

On Windows, take `pearl_core_hip.node` and `pearl_amd_foldtest.exe` from a native-core run's
`pearl-core-hip-windows-2022` and `pearl-amd-foldtest-windows-2022` artifacts (or build them,
above), and run steps 2-4 with those paths. The card's target is in the foldtest's first
line. Step 5 is the installed app: with no NVIDIA card it picks the AMD core itself.

If step 2 fails for a fold, its layout differs from the documented one: send the output
line, which names the first wrong region and word. If step 3 fails, send its JSON line.
For a speed report, send the output of steps 2 (timed), 4, and `rocm-smi` while step 4
runs.

## Using it in the app

The app and `earn-cli` load `pearl_core_hip.node` from beside the executable, the packaged
`native/` folder, or this folder's `build/`. A Linux release's copy is beside the CLI binary,
in the HiveOS package and in the AppImage, and the CLI updates it with the binary on a rig
that uses it. The Windows installer's is in `resources\native`. A Linux rig needs the ROCm 7
HIP runtime (`libamdhip64.so.7`); when it is missing, the log names the library the core
could not load. A Windows PC needs AMD's graphics driver, for `amdhip64_7.dll`.

When nvidia-smi lists no NVIDIA card, the app tries it first (`shared/coreVariant.js`). If
it isn't installed, won't load, or can't start on its first card, the CUDA 12.8 core takes
over, and the log says why. That keeps an NVIDIA rig whose nvidia-smi failed mining.
`PEARL_CORE_VARIANT=amd` (the CLI's `--core amd` sets it) asks for the AMD core on any rig,
and then nothing falls back to a
CUDA build. `PEARL_CORE_PATH=/path/to/pearl_core_hip.node` works too. Give it an absolute
path: a relative one counts from the executable's folder. With `PEARL_CORE_VARIANT=amd`,
a `PEARL_CORE_PATH` that doesn't load is the end of it; the CUDA cores aren't tried.

The app finds NVIDIA cards with nvidia-smi, which lists no AMD card. When it lists none and the
AMD core is in use, the app counts the AMD cards the system lists (Windows' display adapters,
Linux's `amdgpu` sysfs files), leaving out an APU's graphics. With two or more it starts one core
per card, HIP indices 0 to N-1, no more than `HIP_VISIBLE_DEVICES` or `ROCR_VISIBLE_DEVICES`
shows, and logs "mining on N AMD cards". With one, or a count it can't read, one core starts and
picks the AMD card with the most compute units times clock. If HIP lists a card the release has no
code for (an RX 5000 card, or an APU's graphics) before the ones it has, HIP loads no code for
any card after it; the error names that card, and `HIP_VISIBLE_DEVICES` hides it. To choose
cards yourself, give their indices with `--gpu-index 0,1` (or `PEARL_GPU_INDEX`); the app passes
indices nvidia-smi does not list straight to the core, one core each. Indices are HIP's, which
follow `rocm-smi` unless `HIP_VISIBLE_DEVICES` says otherwise. Temperatures and memory clocks
are read with nvidia-smi and stay empty on AMD; on Linux the board's VRAM rows come from sysfs.

Without nvidia-smi the app also can't tell which card the local LLM loaded on. While the
LLM co-runs on a rig mining on one AMD card, each prompt pauses that card, whichever card
the model is on. On several mining AMD cards it pauses none of them, and prompts run
beside the miner. Pausing only the LLM's card needs AMD bus ids for the mining cards (from
`rocm-smi`, say).

After a GPU fault (an unstable overclock, say) ROCm refuses every later HIP call in the process,
on every card, so all the AMD cards stop and the error says to restart the miner. A CUDA fault,
by contrast, stops only its own card.

## Gaps and next steps

- On 22 October `build-amd.sh check` compiled all 14 targets on ROCm 7.2 with no spills and no
  scratch, and the 10 CPU checks passed on the current sources.
- The first hardware runs were on Salad (`earn/tuning/salad/amdtest.py`, which builds this folder on a
  Salad AMD PC and runs the steps under "Testing on real hardware"). HIP reaches the GPU there
  through WSL2: `/dev/dxg` and Salad's bridge `/opt/rocm-host/lib/librocdxg.so`, with no `/dev/kfd`.
  On 23 October every Radeon class Salad rents ran: RX 9060 XT (gfx1200), RX 9070 XT (gfx1201),
  RX 7800 XT (gfx1101), RX 7900 XT and RX 7900 XTX (gfx1100). Each 300 s or 600 s hit check gave
  7.81-8.05 hits a salt with no failed hit, so the low counts of 22 October (6.92-7.55) came from
  short runs. `amdtest.sh`'s `duel` task runs SRBMiner on the same PC (earn/tuning/benchmark.md's method);
  the rows are in `earn/tuning/benchmark.md`.
- Pause only the LLM's card for a prompt on a rig of several AMD cards (see "Using it in
  the app"): read the mining cards' bus ids with `rocm-smi` or sysfs, and check HIP's
  card order against them on hardware.
- Run steps 1-5 above on an MI300X (CDNA 3: the mfma folds have only run on the CPU).
- RDNA 2 (12 November, `earn/tuning/benchmark.md`, "RDNA 2 on a lent HiveOS rig"): the DPP readout is on there
  now (+0.35% on an RX 6800); `PEARL_AMD_DOT4_K=8` (-1.6%), `PEARL_AMD_DOT4_WAVES=5` (-6.9%) and `-mcumode` (-8.0%)
  were slower, and 6 waves spills. Then (same day, same cap) the DPP8 A' k-step and 64-byte slabs: +6.4% on both
  chips. Timing-only ablations (`PEARL_AMD_DOT4_ABL`) had priced the old loop's LDS fragment reads at 11%, its slab
  barrier at 6% and the staging at 4%. Not the cause: VGPR bank conflicts. A dot4 that reads two operands from one
  bank runs at half to three quarters rate in a probe, and 643 of the old fold's 1032 dot4s did, but placing every
  operand by hand so none did (physical register constraints) changed the fold by -0.7% to +0.2%. Also slower: the
  next slab stored at the top of each slab (-3.4%); no change: an LDS-only slab barrier. 13 November: 8-byte
  fragment reads (`PEARL_AMD_DOT4_DPPA_KB=8`) and the next slab stored before the readout: +3.3% on both chips in
  `hashrate.js`, 118% of SRBMiner's figures there; 16-byte
  reads, a fold with A' from SGPRs (scalar loads, no dpp8), one with no LDS at all, and the next slab's store moved
  into the slab were slower or under +1.2% (benchmark.md). Later on 13 November RDNA 2's own slab loop
  (`PEARL_AMD_DOT4_ADDR`, `PEARL_AMD_DOT4_SWZ`: no address VALU in the loop but 6 a slab, and an LDS swizzle against
  bank conflicts): +2.0% on both chips, 19.31-19.34 and 8.91 TH/s in `hashrate.js`. Reads a k-pair ahead, the
  readout after the barrier, the readout's lane bit 4 step once a tile, conflict-free A' reads and 16-wave blocks
  of 64 sums a lane (8 waves a SIMD) were no faster or slower; with no slab barrier it ran +3.8%, so the barrier is
  most of what is left. Still to do: steps 1-5 at
  stock clocks, an RX 6700 (gfx1031), and taking gfx103x out of the checked cards once it has mined in a release.
- Speed: the operand layout is tuned (per-tile A' and B', above); tried on the RX 9060 XT and
  no faster on top of it: a group-of-4 tile walk, non-temporal A' loads, an LDS-only slab
  barrier with one slab of prefetch, batch widths 64 and 128, and 64-byte slabs (4% slower). On RDNA 3 the fold also
  loads two slabs ahead (`PEARL_AMD_PF2`) and does the readout's lane exchanges with DPP and
  `v_permlanex16` (`PEARL_AMD_DPP`): 31.10-31.16 TH/s to 32.17-32.28 on an RX 7800 XT (PC
  `16f1685c`), whose matrix instructions alone run the fold at 34.3 TMAC/s. That A/B against
  the old path is one PC per RDNA 3 chip (on gfx1100 each alone on an RX 7900 XTX: PF2 +2.4%, DPP
  +0.5%); a second PC of each is still to run. The compiler keeps the loads only one slab
  ahead, not two: on gfx1100 `__syncthreads()` waits for each slab's loads at the end of the step
  that issues them, and with PFX's barrier the compiler sinks them to that step's end instead.
  `PEARL_AMD_PF2PIN` keeps all of them two slabs ahead: PFX, TID,
  and the loads pinned at the top of the step by a memory clobber as well as a `sched_barrier`
  (`PEARL_AMD_LPIN=2`), since machine sinking moved half of them past the `sched_barrier` alone.
  235 VGPRs, 6 waves, no spills (see the comment in `pearl_amd_fold.h`). It stays off: one slab
  ahead already hides the loads (their wait at the fence is 0.8-1.9% of the slab loop, by the
  stamps), the pin alone ran the fold 0.05-0.42% faster, and with CRANK and SCHEDB it was 0.2%
  slower than `PEARL_AMD_RDNA3_SET`, which leaves three loads one slab ahead. RDNA 4 also has PF2
  and the DPP readout, and on top keeps the loads in flight across the slab barrier (`PEARL_AMD_PFX`: an
  LDS-only fence, since `__syncthreads()` waited for every outstanding global load there) and
  tells the compiler the thread index is under 256 (`PEARL_AMD_TID`): 52.88 TH/s to 59.99 on an
  RX 9060 XT (PC `ca4f64e4`). On RDNA 3 those two measured no faster alone; gfx1100 and gfx1101
  now take them with the buffer loads and `PEARL_AMD_RDNA3_SET`. A split slab
  barrier on gfx12 (`s_barrier_signal` after the LDS work, `s_barrier_wait` before the next slab)
  ran the same as this (59.39 against 59.99 on `ca4f64e4`, 33.20 against 32.85 on `54b217a9`)
  and was removed. Next: `v_mfma_i32_32x32x32_i8` on gfx950 (2x the rate; its
  layout is not in AMD's calculator yet, so gfx950 runs the gfx942 instruction); A' and B'
  materialised in fragment order so the folds skip LDS; `global_load_lds` on CDNA; persistent
  tiles; the batch and band sized from the L2 and Infinity Cache as `learnings.md` describes
  for NVIDIA.
- The hash inside the fold on other chips: `-DPEARL_AMD_FUSE=1` turns it on for every target.
  It is off by default (above): the RX 9070 XT lost 0.5% with it, an RX 9060 XT 0.47% on top of
  #287 items 4 and 5, and no RDNA 3 card has raced it. CI checks its registers on every target, without failing the run.
- AMD cards in the app: rocm-smi or amd-smi for card lists, temperatures and VRAM.
- Run the Windows core on a Radeon: steps 2-5 under "Testing on real hardware", and its speed
  against the Linux core's on the same card. HIP SDK 7.2's compiler is clang 21; ROCm 7.2.0's
  on Linux is AMD clang 22, so the two cores' code differs.
- On Windows a Ryzen's built-in graphics may be listed before the Radeon card. The core then
  stops with an error naming it, which `HIP_VISIBLE_DEVICES` fixes but the app can't set.
