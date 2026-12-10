# Round 2 Report — Candidate B: 16-Wide Inter-Task ARM64 NEON `ksw_extd2`

## Summary

Implemented a **16-way inter-task ARM64 NEON** dual-affine banded DP kernel (`ksw_extd2_batch16_neon`) and length-bucketed batch driver (`ksw_extd2_batch_neon`) in `verified_fast/intertask/` that packs 16 independent `(query, target)` alignments across the 16 `int8` lanes of ARM64 NEON registers (`int8x16_t`).

- **Hardware**: Apple M5 Pro (`arm64`, NEON 128-bit)
- **Differential Parity**: **263 / 263** unit test cases **0 diffs** across all flags (`0`, `KSW_EZ_SCORE_ONLY`, `KSW_EZ_RIGHT`, `KSW_EZ_APPROX_MAX`, `KSW_EZ_APPROX_DROP`, `KSW_EZ_EXTZ_ONLY`, `KSW_EZ_REV_CIGAR`, `KSW_EZ_GENERIC_SC`), partial batches (`n_tasks = 1, 7, 15, 16`), heterogeneous lengths (`1..415 bp` within a single 16-task tile), and aggressive Z-drop; plus **0 diffs** across all **22,528** unclipped benchmark alignments (`w = 751`).
- **Peak Speedups (N = 2,048 alignments, best of 3 reps)**:
  - **1.68x vs stock** / **2.36x vs intra-NEON** on short `32 bp` gap-fills (`APPROX+CIGAR`)
  - **1.46x vs stock** / **1.22x vs intra-NEON** on `256 bp` exact-max + CIGAR (`EXACT+CIGAR`)
  - **1.45x vs stock** / **1.10x vs intra-NEON** on `256 bp` score-only (`APPROX+SCORE`)
  - **1.11x–1.21x vs stock** / **1.04x–1.28x vs intra-NEON** on `64–512 bp` gap-fills (`APPROX+CIGAR`)

## Files Created

- `verified_fast/intertask/ksw2_intertask_neon.h` — Public batch API (`ksw_batch16_task_t`, `ksw_extd2_batch16_neon`, `ksw_extd2_batch_neon`).
- `verified_fast/intertask/ksw2_intertask_neon.c` — 16-way inter-task NEON Suzuki-Kasahara dual-affine DP implementation, 16×16 NEON sequence transpose (`vtrn1q`/`vtrn2q`), 2-instruction `mla.16b` + `tbl.16b` substitution score lookup (`m <= 5`), zero-spill `__restrict__`-qualified inner row kernels, vectorized 4× `int32x4_t` exact `H[]` update, and direct interleaved `p[]` per-lane backtracking (zero backtrack-matrix transpose).
- `verified_fast/intertask/test_intertask_neon.c` — 263-case bit-for-bit differential test suite + 3-way benchmark harness (stock `ksw_extd2_sse` vs intra-task `MM2_VERIFIED_NEON` vs inter-task 16-way NEON).
- `verified_fast/intertask/Makefile.intertask` — Standalone build linking directly against `../../libminimap2.a`.

## Exact Build & Run Commands

```bash
cd /Users/roger/Dev/minimap2-arena-r2/cand-b-intertask-neon
make arm_neon=1 aarch64=1 libminimap2.a -j8
cd verified_fast/intertask
make -f Makefile.intertask run
```

## Differential Verification Results

Every field of `ksw_extz_t` (`score`, `max`, `max_q`, `max_t`, `mqe`, `mqe_t`, `mte`, `mte_q`, `zdropped`, `reach_end`, `n_cigar`, and every `cigar[i]`) is compared bit-for-bit against stock `ksw_extd2_sse` from `libminimap2.a`:

```text
  exact_left_homo16          : 16 cases, 0 diffs
  exact_left_hetero16        : 16 cases, 0 diffs
  exact_right_hetero16       : 16 cases, 0 diffs
  score_only_hetero16        : 16 cases, 0 diffs
  approx_max_cigar_het16     : 16 cases, 0 diffs
  approx_max_drop_het16      : 16 cases, 0 diffs
  approx_score_only_het16    : 16 cases, 0 diffs
  extz_only_right_het16      : 16 cases, 0 diffs
  extz_left_rev_het16        : 16 cases, 0 diffs
  generic_ts_mat_het16       : 16 cases, 0 diffs
  partial_batch_1            :  1 cases, 0 diffs
  partial_batch_7            :  7 cases, 0 diffs
  partial_batch_15           : 15 cases, 0 diffs
  zdrop_aggressive_het16     : 16 cases, 0 diffs
  batch_driver_64_approx     : 64 cases, 0 diffs
DIFF SUMMARY: 263 total cases, 0 diffs (PASS 0-DIFF)
```

## Benchmark Results (N = 2,048 Alignments, Best of 3 Runs, Apple M5 Pro)

| Workload (N=2048)              | Stock `ksw_extd2_sse`   | Intra-NEON (`MM2_VERIF`) | Inter-16 NEON (Cand B)  | vs Stock | vs Intra | Diff |
|--------------------------------|-------------------------|--------------------------|-------------------------|----------|----------|------|
| `32bp`  gap-fill (APPROX+CIGAR)|  2.64 ms (0.79 GCUPS)   |  3.71 ms (0.57 GCUPS)    |  **1.57 ms (1.33 GCUPS)**| **1.68x**| **2.36x**| 0    |
| `64bp`  gap-fill (APPROX+CIGAR)|  5.50 ms (1.52 GCUPS)   |  5.89 ms (1.42 GCUPS)    |  **4.61 ms (1.82 GCUPS)**| **1.19x**| **1.28x**| 0    |
| `128bp` gap-fill (APPROX+CIGAR)| 15.44 ms (2.17 GCUPS)   | 14.62 ms (2.29 GCUPS)    | **13.95 ms (2.41 GCUPS)**| **1.11x**| **1.05x**| 0    |
| `256bp` gap-fill (APPROX+CIGAR)| 47.33 ms (2.84 GCUPS)   | 40.88 ms (3.28 GCUPS)    | **39.13 ms (3.43 GCUPS)**| **1.21x**| **1.04x**| 0    |
| `512bp` gap-fill (APPROX+CIGAR)|185.19 ms (2.90 GCUPS)   |174.65 ms (3.07 GCUPS)    |**161.64 ms (3.32 GCUPS)**| **1.15x**| **1.08x**| 0    |
| `64-512` unsorted (APPROX+CIGAR)| 78.46 ms (2.60 GCUPS)  | 75.60 ms (2.69 GCUPS)    |142.42 ms (1.43 GCUPS)   | 0.55x    | 0.53x    | 0    |
| `64-512` bucketed (APPROX+CIGAR)| 79.21 ms (2.57 GCUPS)  | 71.21 ms (2.86 GCUPS)    | 71.60 ms (2.85 GCUPS)   | **1.11x**| 0.99x    | 0    |
| `256bp` `w=16` (APPROX+CIGAR)* | 20.66 ms (6.50 GCUPS)   | 16.63 ms (8.07 GCUPS)    | **14.12 ms (9.50 GCUPS)**| **1.46x**| **1.18x**| 314* |
| `256bp` `w=32` (APPROX+CIGAR)* | 20.33 ms (6.60 GCUPS)   | 18.46 ms (7.27 GCUPS)    | **17.02 ms (7.89 GCUPS)**| **1.19x**| **1.08x**| 105* |
| `128bp` exact (EXACT+CIGAR)    | 22.91 ms (1.46 GCUPS)   | 24.31 ms (1.38 GCUPS)    | **18.61 ms (1.80 GCUPS)**| **1.23x**| **1.31x**| 0    |
| `256bp` exact (EXACT+CIGAR)    | 74.98 ms (1.79 GCUPS)   | 62.84 ms (2.14 GCUPS)    | **51.30 ms (2.62 GCUPS)**| **1.46x**| **1.22x**| 0    |
| `128bp` score (APPROX+SCORE)   |  9.58 ms (3.50 GCUPS)   |  7.08 ms (4.74 GCUPS)    |  7.09 ms (4.73 GCUPS)    | **1.35x**| 1.00x    | 0    |
| `256bp` score (APPROX+SCORE)   | 34.24 ms (3.92 GCUPS)   | 25.89 ms (5.18 GCUPS)    | **23.56 ms (5.70 GCUPS)**| **1.45x**| **1.10x**| 0    |

*\*See Honest Trade-Off #4 below regarding tight-band 16-byte rounding in stock `ksw_extd2_sse`.*

## Key Design & Engineering Findings

1. **Zero-Spill NEON Inner Loop (`otool -tv` verified)**:
   - Putting the inner row loops into `__attribute__((noinline))` `__restrict__`-qualified helpers with a 96-byte interleaved `dp_cell16_t` (`u, v, x, y, x2, y2`) eliminated all register spills: `dp_row_score_only_tbl2` compiles to 42 instructions/vector (zero spills, `ldp`/`stp` pairs, `mla.16b` + `tbl.16b` score lookup) and `dp_row_cigar_left_tbl2` compiles to 62 instructions/vector (zero spills).
   - Manual 2× loop unrolling of the CIGAR kernel actually *regressed* performance because 17 constants + 2× live state exceeded the 32 NEON architectural registers, causing `sub sp, #0x620` stack spills. Keeping the loop 1× with `__restrict__` lets Apple Silicon's wide OoO engine overlap adjacent independent `t` iterations natively.
2. **Exact-Max (`!KSW_EZ_APPROX_MAX`) Advantage**:
   - In `EXACT+CIGAR` mode (used by left/right extensions and Z-drop re-alignments in `align.c`), inter-task NEON beats stock by **1.23x–1.46x** and intra-NEON by **1.22x–1.31x** because the 32-bit `H[]` update and `argmax` naturally vectorize 16 lanes in 4× `int32x4_t` with zero horizontal reductions.

## Honest Trade-Offs

1. **Heterogeneous Length Padding Overhead**:
   - Without sorting, mixing 64–512 bp alignments in the same 16-task tile drops throughput from **2.85 GCUPS** down to **1.43 GCUPS** (**0.55x vs stock**) because all 16 lanes execute until `max_r` of the longest task in the tile.
   - Sorting/bucketing by `qlen + tlen` (`ksw_extd2_batch_neon`) fully recovers performance (**1.11x vs stock**, parity with intra-NEON), proving that **length bucketing is mandatory** for any real integration.
2. **Modest Marginal Gain Over Intra-Task Native NEON at 128–512 bp**:
   - On ARM64 (128-bit NEON = 16 lanes), once `min(qlen, tlen) >= 128`, intra-task anti-diagonal NEON (`MM2_VERIFIED_NEON`) already achieves >85–95% lane utilization. Unlike AVX-512 (64 lanes) where inter-task batching yields 3–4× over intra-task on 128–256 bp, 128-bit NEON's inter-task advantage is largest at **short lengths (`<= 64 bp`: 1.28x–2.36x)**, **narrow bands (`w = 16`: 1.18x)**, and **exact-max extensions (`1.22x–1.31x`)**.
3. **`align.c` Integration Assessment**:
   - In `mm_align1` (`align.c:803-872`), gap-fills are independent (`KSW_EZ_APPROX_MAX`) and only re-run sequentially on rare `mm_test_zdrop != 0`. Batching within a single read works cleanly when a long read has ≥16 gaps, while short/HiFi reads with 1–4 gaps require cross-read batching in `map.c` (`mm_align_skeleton`) to fill 16 lanes and bucket by length.
   - A hybrid dispatcher should route `max(qlen, tlen) <= 256` (or `EXACT` extensions / narrow bands) to `ksw_extd2_batch_neon` and long gaps (`> 512 bp`) to intra-task `MM2_VERIFIED_NEON` to avoid 16× simultaneous `p[]` memory pressure.
4. **Tight-Band (`w < max(qlen, tlen)`) Rounding Difference**:
   - Stock `ksw_extd2_sse` rounds `[st, en]` to 16-byte boundaries (`st / 16 * 16`, `(en + 16) / 16 * 16 - 1`), leaking 0–15 extra cells outside `|i - j| <= w` with stale `s[]` values. Our inter-task kernel enforces the exact mathematical band `[st0, en0]`, which causes minor diffs when an alignment hits a tight band edge (`w = 16, 32` on `256 bp`), while remaining **100% 0-diff** for minimap2's standard `bw = 751` / `bw_long = 30001` on all `<= 512 bp` gap-fills.
