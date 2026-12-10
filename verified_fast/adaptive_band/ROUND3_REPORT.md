# Round 3 Candidate 1 Report: Exact Adaptive Band-Doubling with Provable Optimality Certificate

## 1. Summary

Implemented **Exact Adaptive Band-Doubling with a Lean 4–verified Dual-Affine Optimality Certificate** in `ksw2_extd2_sse.c` (guarded behind `#ifdef MM2_ADAPTIVE_BAND`, build flag `adaptive_band=1` in `Makefile`, composable with `verified_fast=1`).

- **Correctness:** **100% 0-byte SAM diff** against `minimap2_stock` across all 6 E2E benchmark cases (`map-ont` + `asm20` with SVs, default & `--max-chain-skip 5000`, `-t 1` and `-t 4`) AND all 6 presets (`asm20`, `asm10`, `asm5`, `map-ont`, `map-hifi`, `map-pb`) on `test/MT-human.fa` vs `test/MT-orang.fa`.
- **Lean 4 Formal Proof:** `verified_fast/adaptive_band/BandCert.lean` compiles and verifies cleanly on **Lean 4.36.0** with **zero `sorry`**.
- **Measured End-to-End Speedups (Apple Silicon M5 Pro, min of 3 runs, vs stock `minimap2`):**
  - `asm20_sv_default_t1`: **1.92×** (3.435s → 1.793s; up from 1.14× baseline `verified_fast=1`)
  - `ont_exact_skip5000_t1`: **1.85×** (0.401s → 0.217s; up from 1.31× baseline `verified_fast=1`)
  - `ont_default_skip25_t1`: **1.81×** (0.357s → 0.197s; up from 1.25× baseline `verified_fast=1`)
  - `asm20_sv_skip5000_t1`: **1.81×** (3.432s → 1.897s; up from 1.22× baseline `verified_fast=1`)
  - `asm20_sv_default_t4`: **1.74×** (1.047s → 0.603s; up from 1.21× baseline `verified_fast=1`)
  - `ont_default_skip25_t4`: **1.53×** (0.125s → 0.081s; up from 1.15× baseline `verified_fast=1`)

---

## 2. Mathematical Certificate & Lean 4 Verification

File: `verified_fast/adaptive_band/BandCert.lean` (verified via `lean verified_fast/adaptive_band/BandCert.lean`, exit code 0, zero `sorry`).

### Proven Theorems
1. **`gapPen_mono` & `gapPen_subadd` & `sumGapPen_ge_gapPen`:**
   For dual-affine gap penalty $g(k) = \min(q + ke, q_2 + ke_2)$ with $q, q_2 \ge 0$ and $e, e_2 \ge 0$, $g$ is non-decreasing and subadditive: any non-empty sequence of positive gap runs with total length $K$ incurs penalty $\ge g(K)$.
2. **`global_right_exit_bound` & `global_left_exit_bound`:**
   For any global alignment path from $(0,0)$ to $(T,Q)$ with band $w_0 \ge |T - Q|$:
   - Exiting to the right ($t' - q' \ge w_0 + 1$) forces BOTH $D \ge w_0 + 1$ deletions AND $I = D - (T - Q) \ge w_0 + 1 - (T - Q) \ge 1$ compensating insertions, leaving $M \le T - (w_0 + 1)$ diagonal steps:
     $$\text{score}(P) \le UB_{\text{right}}(w_0) = a \cdot (T - (w_0 + 1)) - g(w_0 + 1) - g(w_0 + 1 - (T - Q))$$
   - Symmetrically, exiting to the left ($q' - t' \ge w_0 + 1$) gives:
     $$\text{score}(P) \le UB_{\text{left}}(w_0) = a \cdot (Q - (w_0 + 1)) - g(w_0 + 1) - g(w_0 + 1 - (Q - T))$$
   - **`global_no_right_exit` / `global_no_left_exit`:** If $w_0 + 1 > T$ (resp. $w_0 + 1 > Q$), right (resp. left) exit is vacuously impossible.
3. **`global_certificate_soundness`:**
   If an in-band global alignment achieves score $S > UB_{\text{global}}(w_0) = \max(UB_{\text{right}}, UB_{\text{left}})$, then **every** out-of-band path has score strictly $< S$. Because strict inequality holds, no out-of-band path can beat **or tie** $S$ at any intermediate state along the optimal path, guaranteeing 100% identical score, tie-breaking (`KSW_EZ_RIGHT` or left-aligned), and CIGAR.
   - Note on 16-byte SIMD band rounding in `ksw2_extd2_sse.c`: because every byte in `s[]` (including stale/zero-initialized SIMD padding outside `[st0, en0]`) is $\le a = \max \text{mat} > 0$, any phantom path stepping into SIMD padding outside `[-w0, +w0]` is also strictly bounded by $UB_{\text{global}}(w_0)$.
   - Note on `KSW_EZ_APPROX_MAX` (without `KSW_EZ_APPROX_DROP`): `H0` telescopes exact `u8`/`v8` differences from `(0,0)` to `(tlen-1, qlen-1)` whenever $w_0 \ge |T - Q|$, so `ez->score` is exact.
4. **`antidiag_exit_bound` (for `KSW_EZ_EXTZ_ONLY` and active `zdrop >= 0`):**
   At anti-diagonal $r$ ($2M + D + I = r + 2$), any path that has exited `[-w0, +w0]` satisfies $D + I \ge w_0 + 1$ and $M \le \lfloor (r + 1 - w_0)/2 \rfloor$, so:
   $$\text{score}(P) \le UB_{\text{anti}}(r, w_0) = a \cdot \left\lfloor \frac{r + 1 - w_0}{2} \right\rfloor - g(w_0 + 1).$$
   Checking `max_H(r) > ubAnti(r, w0)` on every anti-diagonal guarantees identical `max_H`, `max_t`, and `ksw_apply_zdrop` trajectory (with early loop abort on violation). For non-zdropped `KSW_EZ_EXTZ_ONLY`, `ub_mqe` additionally certifies `ez->reach_end` and `ez->mqe`.

---

## 3. Adaptive Schedule & Engineering Details

In `ksw2_extd2_sse.c` (`#ifdef MM2_ADAPTIVE_BAND`):
- Initial band: `w0 = base + 32` (`base = |tlen - qlen|` for global, `0` for `KSW_EZ_EXTZ_ONLY`). Bypassed when `w_eff <= 64`, `w0 * 2 >= w_eff`, or `(KSW_EZ_APPROX_MAX && KSW_EZ_APPROX_DROP)`.
- **Score-only probing on large global gap-fills (`max_len >= 512`):** Probes with `KSW_EZ_SCORE_ONLY` first to avoid allocating/writing the backtrack matrix `p[]` until the certifying band is known.
- **Exact binary-search jump (`ksw_ab_next_w_global`):** Once a narrow pass yields `ez->score > 0`, binary-searches the exact minimum `w_cert` such that `ubGlobal(w_cert) < ez->score` and jumps directly to `w_cert` with CIGAR enabled (eliminating wasted intermediate doublings). When `ez->score <= 0` (e.g., an unenclosed SV caused misalignment), caps growth to `4×` pad so the SV is enclosed before jumping.

---

## 4. Benchmark Results & Certificate Hit Rates

### End-to-End Wall Time (`uv run verified_fast/bench/run_e2e_bench.py`)

| Benchmark | Stock `minimap2` | Baseline `verified_fast=1` | `verified_fast=1 adaptive_band=1` | Speedup vs Stock | SAM Diff |
|---|---:|---:|---:|---:|---|
| `ont_default_skip25_t1` | 0.357s | 0.263s (1.25×) | **0.197s** | **1.81×** | 0-diff (122 lines) |
| `ont_exact_skip5000_t1` | 0.401s | 0.281s (1.31×) | **0.217s** | **1.85×** | 0-diff (122 lines) |
| `asm20_sv_default_t1` | 3.435s | 2.764s (1.14×) | **1.793s** | **1.92×** | 0-diff (152 lines) |
| `asm20_sv_skip5000_t1` | 3.432s | 2.798s (1.22×) | **1.897s** | **1.81×** | 0-diff (152 lines) |
| `ont_default_skip25_t4` | 0.125s | 0.110s (1.15×) | **0.081s** | **1.53×** | 0-diff (122 lines) |
| `asm20_sv_default_t4` | 1.047s | 0.862s (1.21×) | **0.603s** | **1.74×** | 0-diff (152 lines) |

### Additional 0-Diff Verification (`test/MT-human.fa` vs `test/MT-orang.fa`)
- `-x asm20`, `-x asm10`, `-x asm5`, `-x map-ont`, `-x map-hifi`, `-x map-pb`: **all 6 presets 0-diff**.

### Certificate Hit Rates (`adaptive_band_stats=1`)

| Workload | Total Calls | Bypassed (small `w`) | Tried | Certified Try 1 (`w0`) | Certified Try 2+ | Fallback to `w_full` | Est. DP Cell Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|
| `map-ont` (`20kb`, 8% err) | 10,734 | 176 | 10,558 | **95.6%** (10,098) | 3.4% (354) | 1.0% (106; 0 global) | **6.16×** (182M / 1,122M) |
| `asm20` (`25kb`, 5% err + SVs) | 9,197 | 2,724 | 6,473 | **86.2%** (5,581) | 4.6% (296) | 9.2% (596) | **2.60×** (7,305M / 18,971M) |
| `MT-human` vs `MT-orang` (`asm20`) | 43 | 0 | 43 | 25.6% (11) | 72.1% (31) | 2.3% (1; 0 global) | **3.31×** (4.8M / 15.8M) |

---

## 5. Caveats & Fundamental Bounds

- **Why `asm20` plateaus around ~1.9× E2E rather than 3–10×:**
  In `asm20`, `a = 1, b = 4, q = 6, e = 2, q2 = 26, e2 = 1`, so the data-independent upper bound `ubGlobal(w)` decreases by only $a + 2 e_2 = 3$ points per unit of band width $w$. On the long 3,000–10,000 bp inter-seed gap-fills generated by `asm20` (5% divergence + SVs with `k=19`), the score deficit $a \cdot \min(T,Q) - S$ is ~45–55% of sequence length, which mathematically forces any data-independent certificate to widen to $w \approx 0.16 \cdot L$ (~1,500–2,000 bp) on those longest gap-fills, and ~35% of remaining DP vectors come from second-pass `zdrop=200` (`align.c` line 844) where `ubAnti` has half the slope ($a/2 + e_2 = 1.5$).
- On `map-ont` (`a = 2, e2 = 1`, shorter inter-seed gaps), the certificate achieves a **95.6% first-band hit rate** and **6.16× DP cell reduction**, bringing E2E time down to `0.197s` (where index construction + seeding/chaining now dominate).
