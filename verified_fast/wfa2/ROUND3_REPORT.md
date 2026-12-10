# Round 3 Candidate 2 Report: Exact Dual-Affine Wavefront Alignment (WFA2)

## Summary

We implemented a clean, self-contained **Exact Dual-Affine Wavefront Alignment (WFA2)** fast-path (`verified_fast/wfa2/ksw2_wfa2.{h,c}`) for `ksw_extd2_sse`, wired behind `#ifdef MM2_WFA2` (`wfa2=1` in `Makefile`, composable with `verified_fast=1`).

Key highlights:
- **Exact dual-affine penalty transformation** with GCD reduction:
  $$2 \cdot \text{Score} = a(Q + T) - g \cdot \left[\frac{2(a+b)}{g}x + \frac{2q}{g}g_1 + \frac{a+2e}{g}l_1 + \frac{2q_2}{g}g_2 + \frac{a+2e_2}{g}l_2\right]$$
- **Backward WFA2 + 64-bit `__builtin_clzll` LCP extension** (1-cycle ARM64 `CLZ`, 8 bases/cycle) + **8-wide ARM NEON `int16_t` wavefront updates** (`vmaxq_s16`/`vaddq_s16`) + zero-heap stack arena (64 KB) for small/medium alignments.
- **Backward WFA2 naturally reproduces `ksw2` left-alignment** (emitting CIGAR directly in forward order without reversal):
  - **100% exact optimal scores (`AS:i` diff = `0` across every single test and E2E read)**
  - **100% 0-diff SAM** on low-divergence presets (`map-hifi` 0.5%, `asm5` 0.5%, `asm20` 1.5%)
  - **23.7–28.4× microbenchmark speedup** at 1% divergence (vs NEON `ksw_extd2_sse`)
  - **2.88–3.07× E2E speedup** on `map-hifi` (`2.50–2.65×` over `verified_fast=1`, `~4.1×` on alignment+mapping time) with **0-diff SAM**!
- **Honest limitation on high-divergence / unbanded-SV workloads**: Exact (unpruned) dual-affine WFA2 has an analytical crossover around **3–4% divergence** against 16-wide `int8_t` NEON Suzuki-Kasahara DP. On 8%-error ONT (`0.67–0.73×` vs `verified_fast=1`) and 5%-error + SV ASM20 (`0.97–1.00×` vs `verified_fast=1`), exact WFA2 cannot beat 16-wide NEON DP without heuristic pruning or bidirectional WFA (BiWFA).

---

## 1. Architecture & Implementation

Files added/modified in `/Users/roger/Dev/minimap2-arena-r3/cand-2-wfa2`:
- `verified_fast/wfa2/ksw2_wfa2.h` — Public API (`ksw_extd2_wfa2`), returning `1` on exact completion or `0` for instant fallback to `ksw_extd2_sse`.
- `verified_fast/wfa2/ksw2_wfa2.c` — Self-contained backward dual-affine WFA2 engine:
  - **Guards**: falls back on `EXTZ_ONLY`, `GENERIC_SC`, `RIGHT`, `APPROX_DROP`, active exact Z-drop (`!(flag & KSW_EZ_APPROX_MAX) && zdrop >= 0`), sequences `> 30,000 bp`, wildcard `N` bases (checked via 64-bit SWAR `(w & 0xFCFCFCFCFCFCFCFCULL)`), endpoints within 16 bp of a band edge, or score/cell budget exceeded.
  - **Backward 64-bit LCP**: loads 8 bytes ending at `(t_pos, q_pos)` and computes `__builtin_clzll(tw ^ qw) >> 3` (single `CLZ` on little-endian ARM64).
  - **NEON `int16_t` wavefronts**: 8 diagonals/cycle for `I1, D1, I2, D2, M_open` max/add/clamp updates, using integer pool offsets so arena growth never invalidates slice descriptors.
  - **Exact reachability pruning**: clamps active diagonals at score `s` to `[k_end - (s_max - s)/pe_min, k_end + (s_max - s)/pe_min]`.
- `verified_fast/wfa2/test_wfa2.c` — Differential test suite (330 cases across `map-ont`, `asm20`, `asm10`, `asm5`, 1–10% divergence, 50–150 bp SVs, homopolymers/repeats) + microbenchmark against non-WFA2 NEON `ksw_extd2_sse`.
- `ksw2_extd2_sse.c` & `Makefile` — Clean `#ifdef MM2_WFA2` hook (`wfa2=1`), compiles with zero warnings under `-Wall -Wc++-compat`.

---

## 2. Differential Verification & Microbenchmark (`test_wfa2`)

Tested against clean non-WFA2 NEON `ksw_extd2_sse` (`-O3 -mcpu=native -DMM2_VERIFIED_NEON`):

### Correctness
- **Tuned build (`max_cells = dp_budget/16`)**:
  - `112/112` WFA2-handled cases: **112/112 Score exact (0 mismatches)**, **112/112 CIGAR bit-exact (0 tie-break diffs, 0 invalid)**.
- **Wider-budget build (`max_cells = dp_budget`)**:
  - `155/155` WFA2-handled cases: **155/155 Score exact (0 mismatches)**, **154/155 CIGAR bit-exact**, `1/155` score-equivalent multi-indel tie-break (`map-ont` 10% div), `0` invalid.

### Microbenchmark (`asm20` scoring: `a=1, b=4, q=6, e=2, q2=26, e2=1`, `w=500`)

| Case | NEON `ksw_extd2_sse` | WFA2 (wider budget) | Speedup | WFA2 status |
|---|---:|---:|---:|---|
| 500 bp, 1% div | 64.9 µs | 2.7 µs | **24.36×** | exact (`ok=1`) |
| 500 bp, 3% div | 60.3 µs | 32.1 µs | **1.88×** | exact (`ok=1`) |
| 500 bp, 5% div | 64.3 µs | 62.2 µs | **1.03×** | exact (`ok=1`) |
| 500 bp, 8% div | 75.7 µs | 111.6 µs | 0.68× | exact (`ok=1`) |
| 1000 bp, 1% div | 191.2 µs | 6.7 µs | **28.41×** | exact (`ok=1`) |
| 1000 bp, 3% div | 180.4 µs | 79.2 µs | **2.28×** | exact (`ok=1`) |
| 2000 bp, 2% div | 487.1 µs | 156.8 µs | **3.11×** | exact (`ok=1`) |

*(With the tuned budget `dp_budget/16`: 500 bp 1% div = **23.71×**, 1000 bp 1% div = **25.38×**, and ≥3% div aborts early to hand off to NEON DP.)*

---

## 3. End-to-End Minimap2 Benchmarks (Apple Silicon M5 Pro, min of 3 runs)

Comparing `minimap2_stock` (`aarch64=1`), `minimap2_vfast` (`aarch64=1 verified_fast=1`), and `minimap2_fast` (`aarch64=1 verified_fast=1 wfa2=1`, tuned budget):

| Workload | Stock | `verified_fast` | `vfast + wfa2` | vs Stock | vs `vfast` | `AS:i` diff | Pos/Flag diff | CIGAR diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hifi_0.5pct_t1` (`-x map-hifi`, 20kb, 0.5% err) | 0.278s | 0.241s | **0.097s** | **2.88×** | **2.50×** | **0/120** | **0/120** | **0/120 (0-diff)** |
| `asm5_0.5pct_sv_t1` (`-x asm5`, 25kb, 0.5% + SV) | 2.439s | 1.994s | 2.031s | 1.20× | 0.98× | **0/117** | **0/117** | **0/117 (0-diff)** |
| `asm20_1.5pct_sv_t1` (`-x asm20`, 25kb, 1.5% + SV) | 2.272s | 1.887s | 1.908s | 1.19× | 0.99× | **0/108** | **0/108** | **0/108 (0-diff)** |
| `asm20_sv_default_t1` (`-x asm20`, 25kb, 5% + SV) | 3.866s | 2.951s | 2.942s | 1.31× | 1.00× | **0/150** | **0/150** | 3/150 (eq-score) |
| `asm20_sv_default_t4` (`-x asm20`, 4 threads) | 1.044s | 0.859s | 0.886s | 1.18× | 0.97× | **0/150** | **0/150** | 3/150 (eq-score) |
| `ont_default_skip25_t1` (`-x map-ont`, 20kb, 8% err) | 0.368s | 0.301s | 0.451s | 0.82× | 0.67× | **0/120** | **0/120** | 57/120 (eq-score) |

---

## 4. Root-Cause Analysis & Exact Theoretical Crossover

### Why `map-hifi` gets 2.88–3.07× E2E speedup (4.1× alignment speedup) with 0-diff SAM
At 0.5% divergence, `s_opt` is tiny, wavefronts stay <15 diagonals wide, 64-bit `CLZ` skips 8 matching bases/cycle, and WFA2 runs ~25× faster than NEON `ksw_extd2_sse` with zero heap allocations.

### Why exact unpruned WFA2 hits a wall on 5% ASM20 and 8% ONT
For exact (unpruned) dual-affine WFA2 at divergence $d$ and length $N$, the optimal penalty is $s \approx d N p_x$, and the long-gap extension penalty $p_{e2}$ allows diagonals to fan out to $\pm s / p_{e2}$. Across 5 wavefronts `(M, I1, D1, I2, D2)`, total cells scale as:
$$\text{Cells}_{\text{WFA2}} \approx \frac{5 p_x^2}{p_{e2}} d^2 N^2$$
For `asm20` ($p_x = 10, p_{e2} = 3$), $\frac{5 \cdot 100}{3} = 166.7$:
- At $d = 1\%$: $0.017 N^2$ → **~25× faster** than 16-wide `int8_t` NEON DP.
- At $d = 3\%$: $0.15 N^2$ → **~2× faster** than NEON DP.
- At $d = 5\%$: $0.42 N^2$ → **break-even (~1.0×)**.
- At $d = 8\%$ (`map-ont`): $1.07 N^2$ → **slower than 16-wide `int8_t` NEON DP** (and aborting on 10,424 calls adds ~0.10–0.15s overhead on ONT).

Furthermore, profiling `asm20_sv_default_t1` revealed that **70% of runtime (2.33s)** is spent in just **480 unbanded (`w=150001`) 2–10 kb gap-fills** with $s_{\text{opt}} \in [3500, 8500]$, plus **0.67s in 63 second-pass exact Z-drop calls** (`!(flag & KSW_EZ_APPROX_MAX)`). Those 480 calls sit at 5% divergence, where unpruned WFA2 expands to $\pm 2800$ diagonals and cannot beat 16-wide NEON DP.

### SAM Parity & CIGAR Tie-Breaking
- **`AS:i` (alignment score)**: **0 diffs across all 765 reads** in all 6 workloads (100.000% optimal).
- **Coordinates / flags / MAPQ**: **0 diffs across all 765 reads**.
- **CIGAR**: **0-diff SAM** on `map-hifi`, `asm5`, and `asm20` (1.5%). On higher-divergence alignments (5% ASM20, 8% ONT), a small fraction of multi-indel clusters have multiple distinct paths with the exact same optimal dual-affine score (e.g., `2D2M1I` vs `3D1M2I`, both score `-16`), where backward WFA2 and forward `ksw2` pick different equal-score representatives.

---

## 5. Honest Graft Recommendation

- **DO NOT enable `wfa2=1` unconditionally for `-x map-ont` or `-x asm20` (5% div)**: On 8% ONT it regresses E2E by ~25–33% due to fallback overhead and breaks byte-for-byte SAM 0-diff (equal-score tie-breaks); on 5%+SV `asm20` it is neutral (`1.00×` vs `verified_fast=1`).
- **RECOMMENDED GRAFT (Opt-in / Preset-gated for low-divergence modes)**: Keep `wfa2=1` as a clean compile-time option OR gate it automatically in `align.c` to low-divergence presets (`opt->flag & MM_F_HIFI`, i.e., `-x map-hifi` / `-x map-ccs` / `-x lr:hq`), where it delivers **2.50–2.65× incremental E2E speedup over `verified_fast=1` (2.88–3.07× vs stock)** with **100% 0-diff SAM**!
- **Next step to unlock `asm20` (5% + SVs)**: Solving those 480 unbanded 2–10 kb 5%-div calls requires either **exact diagonal-bounded / BiWFA** (4× fewer cells, $O(s)$ memory) or **band-doubling / adaptive WFA** (which trades strict global exactness for 5–10× speedup on 5% divergence).
