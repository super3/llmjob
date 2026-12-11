# NEB (Neural Engine Byte) benchmarks

NEB mining is experimental and in no release. This file records what the NEB cores (`earn/native/neb`)
measured against the other miners. All rates are displayed rates: attempts evaluated a second for ours
(`earn/native/neb/README.md` says what that means), each miner's own figure for the others.

A NEB rate depends on the block's model. Blocks alternate between two datasets, Kepler and TESS, and each
model has its own share of attempts with few live rows, which is what a miner can evaluate. Compare rates
only on the same model.

## Does it pay (28 Nov 2026, about 04:30 UTC)

| | |
|---|---|
| Price | $0.484 last on SafeTrade NEB/USDT; 24 h range $0.423 to $0.60; 24 h volume about 54,800 NEB ($27.8k) |
| Network | about 9e12 H/s by rabidmining's node, 55 s a block (target 60 s), difficulty 4.9e14 |
| Reward | 20 NEB a block, 19 to the miner: about 27,400 NEB a day, about $13k |
| RTX 4090 | about 5 to 6 NEB a day at the rates below: $2.3 to $2.8 a day before power, at 430 W |

The estimate is rough: the price is thin, the network grew through the day, and Kepler models moved from
4.2% to 2.7% of attempts evaluated within three hours, which moves every miner's Kepler rate by a third.

## RTX 4090 against SRBMiner-MULTI 3.9.1

Salad PC 30ca683d (llmjob2 `t9-n1-4090-1`), driver 621.14, 450 W limit, stock clocks. Both miners on
neb.rabidmining.com:3470 with the same address, in turns of 300 s on the same PC. Fees: ours 0%, SRBMiner 1.5%.

| Race | Model (attempts with 2 or fewer live rows) | Ours | SRBMiner 3.9.1 | % of SRBMiner | Ours: power | SRBMiner: power |
|---|---|---:|---:|---:|---:|---:|
| 1 (d0ce09d0) | Kepler, 4.22% | 796 MH/s | 1,066 MH/s | 75% | 426 W | 450 W |
| 1 | Kepler, 3.75% | 715 MH/s | 952 MH/s | 75% | | |
| 1 | TESS, 25.2% | 4.00 GH/s | 7.34 GH/s | 55% | | |
| 2 (2c6c29e7) | Kepler 6c822852, 2.66% | 560 MH/s | 684 MH/s | 82% | 428 W | 450 W |
| not raced (40c2ae21) | Kepler d9dbf6c8, 3.15% | 688 MH/s | | | | |
| not raced (40c2ae21) | TESS, 30% to 32%, triple table up | 7.1 to 7.6 GH/s | | | | |

The last two rows are the final build alone on the pool for 240 s (45 accepted, none rejected): it screens
21.75 G nonces/s, which on race 2's model would be about 580 MH/s, 85% of SRBMiner. Its TESS rate is with
a triple table of every live row (16 to 18 GB, built in 3.8 to 4.4 s at the start of each TESS block).

Shares: ours 88 accepted in race 1 and 72 in race 2, none rejected, no hit refused by the CPU recheck.
SRBMiner 108 and 48, none rejected. The pool sets each session's difficulty, so the counts do not compare.
Race 2 had one TESS block of 13 s in our turn, too short to compare.

### Later on 28 Nov: the lean scan, a Kepler table and a faster build

Two other Salad PCs, both miners on rabidmining with the same address, in turns on the same PC. From the third
race on, `tools/nebwatch.js` ran beside SRBMiner and named the pool's model, so each of its readings is set
against ours on the same model. SRBMiner's figure is its API's; ours the miner's status line.

| PC, build | Kepler model (2 or fewer live) | Ours | SRBMiner 3.9.1 | % of SRBMiner | Notes |
|---|---|---:|---:|---:|---|
| 72ccff01 (400 W limit), e0e528ee | 73cfcbb5, 2.21% | 531 MH/s | 580 MH/s | 91.5% | Ours: lean scan, no Kepler table. SRBMiner with no table in memory; with one (19.6 GB) it showed 614 |
| 4da7d0eb (450 W, 87-90 C), 5abdeef3 | 0ac58523, 2.71% | 626 MH/s | 677 MH/s | 92.5% | Ours: no Kepler table |
| 4da7d0eb, f21b3f89 | 2ca5dd88, 2.83% | 693 MH/s | 702 MH/s | 98.7% | Ours with a 1,629-row table; 655 MH/s (93.3%) without. SRBMiner without |
| 4da7d0eb, 57505034 | 01bc7bb6, 2.46% | 631 MH/s | 666 MH/s | 94.7% | Ours with a 1,607-row table. SRBMiner without |
| 4da7d0eb, 57505034 | 2923e605, 2.55% | 643 to 654 MH/s | 666 MH/s | 96.5% to 98.1% | The same, two legs each |

Shares in these races: ours 17 to 45 accepted a leg, SRBMiner 23 to 45, none rejected, no hit refused by the
CPU recheck. The card under either miner: 2,385 to 2,475 MHz, 420 to 450 W, 100% busy.

What changed in ours between n1's races and these (`earn/native/neb/README.md` says how each works):

- The lean scan (`nbk_lean`) for models with few candidates: 23.2 G nonces/s against 20.7 on the recorded
  Kepler model on one PC, 24.0 to 24.8 on the pool's models.
- A triple table on Kepler models too. A card has one buffer for it and the datasets take turns; the screen
  tells from a sample's byte whether the table covers its row. Worth 7% on these models: 1,600 of 5,100 rows
  cover 3% of the attempts with three live rows, which are 2.3 times the attempts with two or fewer.
- The table build: 1.45 s for a Kepler model's 21 GB and 2.2 to 2.4 s for a TESS model's on PC 4da7d0eb. n1's
  build took 4.2 s and 5.5 s for tables of that size on PC 72ccff01.

What SRBMiner's numbers say, from the outside:

- It builds a triple table on Kepler models as well, when the card's memory is free: its rate on one model went
  from 580 to 614 MH/s as its memory went from 1.6 to 19.6 GB.
- Without a table its figure, divided by the model's share of attempts with two or fewer live rows, is 24.7 to
  27.1 G nonces/s on five models; ours screens 23.9 to 24.8 at the same clock and power. A plain screen would
  give the same figure on every model. So it either screens up to 12% more nonces a clock than ours on some
  models or evaluates attempts ours skips. One candidate: rows whose gradient has few entries (3% of a Kepler
  model's live rows have under 1,024 of 26,000), which could be added to a pair entry by entry.
- On TESS it showed 8.1 GH/s on a block where ours, with a table of 644 of 1,474 rows, showed 5.3. That table
  was small through a fault of ours, fixed since (the build's own tables found no room beside the buffer). No
  clean TESS pair has been raced since: TESS blocks last 5 to 30 s, shorter than a leg's start.

## RX 7900 XTX against suprminer 1.9.63

Salad PC 91701547 (llmjob2 `t9-n1-7900xtx-1`), ROCm 7.2 through WSL. Ours is the HIP core; suprminer is
its AMD (OpenCL) build, `-a neb -o stratum+tcp://neb.rabidmining.com:3470`. Same address, 300 s each.
Both 0% fee. No clock or power reading on these boxes.

| Race (2c6c29e7) | Model | Ours | suprminer 1.9.63 | % of suprminer |
|---|---|---:|---:|---:|
| 1 | Kepler 6c822852, 2.66% | 259 MH/s | 304 MH/s | 85% |

Shares: ours 33 accepted in 300 s, suprminer 26 in 210 s, none rejected. No TESS figure from this race.

### Later on 28 Nov

| PC, build | Kepler model | Ours | suprminer 1.9.63 | % of suprminer | Notes |
|---|---|---:|---:|---:|---|
| 116e18f0, d5425531 | 73cfcbb5, 2.21% | 255 MH/s | 278 MH/s | 91.7% | Ours: lean scan, no Kepler table |
| 2daa8b86, f21b3f89 | 2ca5dd88, 2.83% | 349 MH/s | 310 MH/s | 112.5% | Ours with a 1,644-row table; 326 MH/s (104.6%) without |
| 2daa8b86, 93cde7de | 962305a9, 2.48% | 300 MH/s | 271 MH/s | 110.5% | With a 1,629-row table |
| 2daa8b86, 57505034 | 01bc7bb6, 2.46% | 297 MH/s | 269 MH/s | 110% | With a 1,624-row table; the model named by nebwatch.js |
| 2daa8b86, 57505034 | 2923e605, 2.55% | 311 MH/s | 278 MH/s | 112% | The same |

The card of PC 2daa8b86 is the slower of the two: suprminer's figure by the model's share is 11.0 G nonces/s
there and 12.6 on PC 116e18f0, ours 11.4 and 11.6. The final build has not run on PC 116e18f0. suprminer
showed no sign of a triple table on Kepler models. Shares: ours 15 to 39 accepted a leg, none rejected.

On AMD the triple table takes longer: 1.9 s for a Kepler model's, 5.6 to 5.8 s for a TESS model's, and a card's
first 22 GB table waits 12 s more for its buffer. TESS blocks of 5 to 20 s often ended before the table was up.

## Bench on recorded models

`node earn/native/neb/tools/nebbench.js`: no pool, two models rabidmining sent on 28 Nov 2026
(`vectors/model-kepler-14038.hex`, 4.14% of attempts with 2 or fewer live rows; `model-tess-14037.hex`,
25.15%). "+3" is with a triple table over every row the card's memory holds.

| Card | Commit | Kepler | TESS | TESS +3 | Triple table, TESS | Pair table |
|---|---|---:|---:|---:|---|---|
| RTX 4090 | d0ce09d0 (first core, on the pool) | 796 MH/s at 4.22% | 4.00 GH/s | | | 0.86 s Kepler |
| RTX 4090 | 40c2ae21 | 883 MH/s (21.3 G nonces/s) | 4.48 GH/s | 7.03 GH/s | 21.9 GB in 5.4 s | 0.09 s Kepler, 0.014 s TESS |
| RX 7900 XTX | 2c6c29e7 | 393 MH/s (9.5 G nonces/s) | 2.10 GH/s | 2.85 GH/s | 20.4 GB in 6.7 s | 0.14 s Kepler, 0.03 s TESS |
| RTX 4090, PC 72ccff01 | 195e4e4f (n1's last) | 859 MH/s (20.7 G nonces/s) | 4.37 GH/s | 6.77 GH/s | 21.9 GB in 5.5 s | |
| RTX 4090, PC 4da7d0eb | 64c2a623 | 1,001 MH/s (24.2 G nonces/s) | 4.50 GH/s | 6.94 GH/s | 20.6 GB in 2.2 s | |
| RX 7900 XTX, PC 2daa8b86 | 93cde7de | 448 MH/s (10.8 G nonces/s) | 1.95 GH/s | 2.79 GH/s | 21.3 GB in 5.7 s | |

With a triple table over 1,604 of the recorded Kepler model's 4,758 live rows the RTX 4090 evaluates 1,027
MH/s (4.47% of 23.0 G nonces/s) and builds it in 1.6 s; n1's build made 861 MH/s with it and took
4.2 s (PC 72ccff01). The RX 7900 XTX: 481 MH/s, built in 2.1 s.

What moved the rates, in order (RTX 4090 unless said):

| Change | Before | After |
|---|---|---|
| Digest lanes in registers, not an indexed array, in the table builds | pair table 0.86 s | 0.17 s |
| Candidates listed per block, not through one atomic counter for the card | TESS 13.4 G nonces/s | 14.7 |
| Screen and ticket in one kernel, candidates in shared memory | TESS 14.7 | 17.3 |
| Table builds read each row's inputs once, not once an output | TESS triple table 11.7 s | 4.9 s |
| A list a thread on models with few candidates | Kepler 20.0 | 20.8 |
| BLAKE3's adds as multiply-adds | Kepler 20.0 | 20.5 |
| RX 7900 XTX: two nonces a thread between ticket steps | Kepler 8.7 | 9.5 |
| One candidate list a block, rows and tickets shared out after the screen (`nbk_lean`) | Kepler 20.7 | 23.2 |
| The same on the RX 7900 XTX | Kepler 10.1 | 11.8 |
| A live sample's byte says whether the triple table covers its row | Kepler with a table 18.3 G nonces/s, 820 MH/s | 22.9, 1,027 MH/s |
| Triple build: a slab in tiles of 32 rows by 32, a tile a block | TESS table 5.5 s | 4.4 s |
| A tile's rows in shared memory, 88 entries at a time | 4.4 s | 4.0 s |
| Eight slabs a launch; errors read once and xor tags in the factored layer's loop; the clip only where three rows can pass it | 4.0 s | 2.46 s |

Tried and not taken on 28 Nov, later (the ledger has each one's numbers): two nonces a thread with their hashes
interleaved (20.7 against 20.5); 48 warps an SM by capping registers at 40 (19.9, spills); CUDA 13.3's compiler
(the same sm_89 instructions as 12.8); 64-thread blocks; a list a block for models with many candidates too (TESS
16.9 against 17.4, and 5.2 against 6.4 on AMD); the sample bytes in shared memory for the round scan (16.9
against 17.8); a table a slab of the sums of rows b and c (a TESS table in 8.4 s against 5.5: the card's memory
is slower than its adders); two entries a multiply in the factored layer (the compiler already uses a 4-way dot
product there). On AMD the shared-memory copy of a tile's rows crashed the runtime and a stack array in the build
took a TESS table from 5.4 s to 15.2 s; both are NVIDIA-only.

Tried and not taken by n1: byte-permute rotates on CUDA (no change); ChaCha8's adds as multiply-adds (no
change); 128 or 512 threads a block on CUDA (4% and 7% slower); a bitmap in place of the byte table (the
same); evaluating 3-live attempts one by one (rows are dense: 83% of the direct entries and 10 to 17 of
the 32 outputs of the large layer are non-zero in a live row, so one attempt costs about 100 screens);
carrying the triple table from one model to the next (36% to 72% of rows change every model although
only 2 to 7 weights do).

## 29 Nov: racing on a tape of the pool

On the live pool a race is noisy. Blocks alternate every few seconds, each with its own model, and SRBMiner's
figure is a 30 s average, so a TESS block gave it 5 to 9 readings a race. `tools/nebreplay.js` records the pool's
messages once (both of its protocols: rabidmining gives a miner named SRBMiner the older stratum form) and plays
them to one miner at a time on 127.0.0.1, with a share target of 2^-30. Shares times 2^30 over the time is then
each miner's rate on the same blocks and models, whatever it shows. `nbox.sh` stages: `steady` (one TESS job of
the tape for 300 s each) and `replay` (the whole tape, 900 s, at its times). RTX 4090 PCs on Salad, 450 W limit.

| Build, PC | Work | Ours (shares) | SRBMiner 3.9.1 (shares) | % of SRBMiner |
|---|---|---:|---:|---:|
| 0115d6f8, PC3 | TESS, one job, 300 s | 7.781 GH/s (2,174) | 8.057 GH/s (2,251) | 96.6% |
| 0115d6f8, PC4 (power-limited, ~1.2 GHz) | TESS, one job, 300 s | 3.962 GH/s (1,107) | 3.880 GH/s (1,084) | 102.1% |
| 0115d6f8, PC3 | tape: 3 Kepler blocks, 543 s | 0.546 GH/s (276) | 0.673 GH/s (340) | 81.2% |
| 0115d6f8, PC4 | tape: 3 Kepler blocks, 544 s | 0.298 GH/s (151) | 0.367 GH/s (186) | 81.2% |
| 0115d6f8, PC3 | tape: 3 TESS blocks, 48 s | 6.957 GH/s (311) | 7.158 GH/s (320) | 97.2% |
| 0115d6f8, PC4 | tape: 3 TESS blocks, 48 s | 3.713 GH/s (166) | 3.355 GH/s (150) | 110.7% |
| 5840342c, PC5 | TESS, one job, 300 s | 6.811 GH/s (1,903) | 7.352 GH/s (2,054) | 92.6% |
| 5840342c, PC6 | TESS, one job, 300 s | 6.822 GH/s (1,906) | 7.026 GH/s (1,963) | 97.1% |
| 5840342c, PC5 | tape: 10 Kepler blocks, 503 s | 0.860 GH/s (403) | 0.815 GH/s (382) | 105.5% |
| 5840342c, PC6 | tape: 10 Kepler blocks, 458 s | 0.980 GH/s (418) | 0.865 GH/s (369) | 113.3% |
| 5840342c, PC5 | tape: 11 TESS blocks, 141 s | 6.444 GH/s (845) | 7.204 GH/s (944) | 89.4% |
| 5840342c, PC6 | tape: 10 TESS blocks, 140 s | 6.822 GH/s (892) | 7.260 GH/s (950) | 94.0% |

Each share count is about ±2-3% at 2,000 shares and ±6-8% at 150-350. SRBMiner's API figure matched its shares
on PC3 and was 5% over them on PC4.

What the tape races say:

- **Kepler depends on the models.** On the 09:36 tape it was behind, not level as the live races said. The models of 29 Nov have 5,150 to 5,350 live rows
  (1.9% to 2.5% of attempts have 2 or fewer), so our 21 GB triple table (1,605 rows) covers only ~3% of the
  attempts with three live rows and the rate is the screen's. SRBMiner held 1.6 GB through the first Kepler block
  (no triple table) and still made 646 MH/s by shares: about 31 G nonces/s screened against our 24.5. The live
  races compared displayed figures on models where our table counted for more. On the 10:45 tape (other models,
  the same Kepler code) ours was ahead, 105.5% and 113.3%. Whether ours leads depends on how many live rows the
  pool's models have.
- **TESS is behind**: 92.6% to 102.1% at one job by PC and model, and 89.4% to 94.0% over the 10:45 tape, whose 21
  TESS blocks lasted 2 to 38 s and each began with the table build. SRBMiner's screen being faster shows here too,
  less, since a TESS attempt is half tickets.

What changed in ours on 29 Nov (each verified with verify-core on the live TESS and Kepler models):

- The triple build: TESS 17 GB 1.86 -> 1.36 s, Kepler 21 GB 1.36 -> 0.79 s (dp4a for the factored layer's three
  products; conv rows padded in shared memory and read 16 bytes at a time; row a read 16 bytes at a time).
- nbk_scan (TESS): one word a sample, live byte and row together, so a candidate's rows need no second pass
  (+2.5%); top-word tickets with a tie list finished after the scan (+0.9%). Bench on rig01: 15.4 -> 15.9 G/s.
- The engine checks hits from setImmediate, while the next batch scans (it took ~16 ms a hit on the CPU).

Tried and not taken on 29 Nov (numbers in the ledger and the source): the Kepler screen's rotations moved to the
multiply-add pipe (ChaCha8 words kept split, IMAD.WIDE): adder 91% -> 79% busy, but the issue stayed at 0.75 a clock
and the rate fell 24.4 -> 23.0 G/s; the same with two nonces a trip, 22.9; two nonces a trip alone, level; launch
bounds for 5 blocks an SM (spills), 23.4; byte-permute rotations (the compiler already emits the same); the live
bytes in shared memory for nbk_scan, two nonces a round, 128- or 512-thread blocks; in the build, db x_b + dc x_c
made once a warp, and the tile's input rows in shared memory (Kepler faster, TESS slower).

## Where the rest of the gap is

- **RTX 4090, Kepler.** 81% to 113% of SRBMiner by shares on two tapes, depending on the models. The screen runs about 700 of its
  1,120 instructions a nonce on the card's adder, which is 91% busy; the hashes' xors and rotations are 676 of them.
  SRBMiner screens about 31 G nonces/s to our 24.5 at the same clock and power, so it needs ~15% fewer adder
  instructions a nonce, or keeps both pipes fuller than our compiler output does. Not tried: hand-written SASS.
- **29 Nov evening (n7), rig01:** the screen's loop is 1,105 instructions a nonce, 699 of them on the adder (342
  xors, 334 rotations). At two cycles a warp instruction that is a floor of ~1,400 cycles a warp-nonce, and the loop
  runs at ~1,480. "31 G nonces/s at 2,550 MHz" would be ~1,350, below that floor, so SRBMiner most likely evaluates
  more attempts per nonce (some with three live rows, as our sparse rows would), not hashes faster. Moving rotations
  to the multiply-adder lost (IMAD.HI takes two of its slots). Sparse rows done a warp a record
  (`cuda/neb_third_w.inc`) verify and cut the buckets' time from 63 to 28 ms a 2^30-nonce scan at 2,000 entries,
  but that is still a loss (891 against 1,018 MH/s); they stay off.
- **TESS on the RTX 4090.** 92.6% to 102.1% at one job, 89.4% to 94.0% over a tape. A block of 2 to 38 s spends
  about 1.4 s on the table first, and SRBMiner's faster screen shows here too.
- **RX 7900 XTX.** 110% to 113% of suprminer on one PC with the Kepler table; the faster card of the two PCs
  has only run the older build (91.7%).
- **Intel Arc.** No NEB miner lists Arc. The device code needs nothing Arc lacks; there is no core yet.

## 1 Dec: NEB + Pearl on one card (`--card-coin N:neb+pearl`)

Removed on 11 Dec (founder's call). NEB 1.1.0 changed the rules at block 30420 (9 Dec): every attempt is now scored on both models, so a TESS block costs the same as a Kepler one and the swap gains nothing. The results below are kept as a record.

The swap mines NEB during TESS blocks and Pearl during Kepler blocks, as SRBMiner 3.9.2 does. Raced on Salad
(llmjob2, high priority) at baffd3b6, 2 rounds of 15-minute legs each: our swap, Pearl only, NEB only, and
SRBMiner 3.9.2's swap (its legs logged shares only, so it has no figure here).

Blocks on the chain, 18:33 to 19:21 UTC, 57 blocks: strictly one Kepler, then one TESS. Kepler mean 89 s
(median 46 s), TESS mean 11 s (median 11 s; 10 of 28 under 5 s). TESS was 5.8% to 10.7% of the time; the pool's
own counts said 4% to 8% an hour. The pool shows about 12 times as much hashrate on TESS as on Kepler.

Priced at PRL $1.69 (the watcher's $0.000677 per TH/s an hour), NEB difficulty about 1.1e14, 19 NEB a block to
the miner. NEB a day from each leg's accepted-pool attempts; Pearl from the card's shown rate (4090 344 TH/s,
5070 Ti 159 TH/s, the fleet's median), times the share of time it wasn't on TESS. Pool-credited Pearl over the
legs swung 280 to 428 TH/s on the 4090, so share counts were only a check.

| Card | TESS share of time | Pearl only | NEB only | Swap (Pearl + NEB) | Swap / Pearl only |
|---|---|---|---|---|---|
| RTX 4090, NEB $0.229 (SafeTrade 24 h average) | 5.8% | $5.59/day | $3.05 | $6.85 (5.26 + 1.59) | 1.23 |
| RTX 4090, NEB $0.185 (last) | 5.8% | $5.59 | $2.46 | $6.55 (5.26 + 1.29) | 1.17 |
| RTX 5070 Ti, NEB $0.229 | 6.5% | $2.58 | $1.47 | $2.78 (2.41 + 0.37) | 1.08 |
| RTX 5070 Ti, NEB $0.185 | 6.5% | $2.58 | $1.18 | $2.71 (2.41 + 0.30) | 1.05 |

- The switch takes 37 to 77 ms each way. No share was rejected in any leg.
- The 4090 did about 8.7 GH/s on TESS within the swap; the 5070 Ti only about 1.7 GH/s, not yet explained
  (its smaller triple table, or 4 CPU threads for the model build).
- On Salad a 4090 at low priority ($0.253/hr) needs about 1.28 times Pearl-only to clear the watcher's 5% margin,
  so at these prices the swap does not bring rented 4090s back. On an owned card it adds $1.0 to $1.3 a day on a
  4090 and $0.1 to $0.2 on a 5070 Ti.
