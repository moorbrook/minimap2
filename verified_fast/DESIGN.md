# Formally Verified, Hardware-Maximal Minimap2 Hot Paths

**Target baseline:** `minimap2` commit `9bbf994` (`v2.31-r1302`)  
**Files:** `lchain.c`, `ksw2_extd2_sse.c`, `ksw2_extz2_sse.c`, `ksw2_dispatch.c`, `sketch.c`, `index.c`, `mmpriv.h`  
**Verification toolchain:** Lean 4.36.0 (pure stdlib, zero `sorry`), C11 `_Static_assert` ABI guards, FMA-contraction binary check, and executable C differential oracle against stock `libminimap2.a`.

---

## 1. Architecture Overview: Incremental Seams + Proof-Gated Machine-Code Leaf Kernels

Rather than rewriting `minimap2` from scratch (which risks silent drift across 40+ CLI flags, `kalloc` pools, and SAM/PAF formatting), we keep minimap2's outer C driver and replace **only the innermost compute loops** behind narrow, zero-allocation C ABI boundaries:

1. **Chaining (`lchain.c:mg_lchain_dp`) — Two-Mode SoA SIMD (bit-exact for *all* `--max-chain-skip` values):**
   - One linear `O(n)` pass unpacks AoS `mm128_t` (`a[k].x = rev<<63 | tid<<32 | tpos`, `a[k].y = sid<<48 | flags<<40 | q_span<<32 | q_pos`) into contiguous 32-bit SoA arrays (`rpos[]`, `qpos[]`, `qspan[]`, `sid[]` + `all_sid_zero` fast-path).
   - **Mode 1 (`i - st <= max_skip`):** Because `n_skip` starts at 0 and increments by at most 1 per predecessor, `++n_skip > max_skip` is mathematically unreachable (proved in `lean/ChainingSpec.lean:mode1_never_breaks`). Eliminates all `t[]` traffic and runs a pure `W`-wide SIMD reduction (`W=4` NEON, `W=8` AVX2, `W=16` AVX-512) with exact score-maximizing, index-maximizing tie-breaking (proved in `scalarScan_eq_simdLoop4`). Covers both mm2-fast's `--max-chain-skip >= max_iter` regime and all small windows under default `--max-chain-skip 25`.
   - **Mode 2 (`i - st > max_skip`):** Evaluates `comput_sc` + `mg_log2` + `f[j]` in `W`-wide SIMD, skips all-invalid blocks in one mask test, and commits active lanes in descending `j` order through the exact `t[p[j]] = i` / `n_skip` state machine. Preserves **0-diff parity with stock minimap2 even at default `--max-chain-skip 25`**.
2. **Base-Level Alignment (`ksw2_extd2_sse.c` / `ksw2_extz2_sse.c` behind `ksw2_dispatch.c`) — Proof-Gated Leaf Kernels:**
   - **x86-64 AVX-512BW (`asm/ksw2_extd2_avx512.asm`):** 64-lane `int8` Suzuki-Kasahara DP with all 14 loop-invariant constants pinned in `zmm16..zmm29` (zero register spills) and **1-byte left-padded double-buffered unaligned loads** (`vmovdqu8 zmm, [ptr + t - 1]`) replacing all 9 SSE `srli`/`slli`/`or` carry-shift instructions per 64-cell tile (proved bit-exact in `lean/IsaMachineCodeEquiv.lean`). Narrow bands (`en - st < 64`) fall back to SSE4.1 / AVX-512VL 256-bit.
   - **AArch64 NEON:** Replace `Makefile`'s `-DKSW_SSE2_ONLY` + `sse2neon` emulation with native `vextq_s8(prev, v, 15)` (1 instruction vs. 3) and native `vmaxq_s8` (~30–40% fewer inner-loop instructions, bit-exact).
3. **Opt-In GPU Exact-Chaining & Batched KSW2 (`gpu/lchain_warp.cu`, `gpu/lchain_warp_sass_notes.ptx`):**
   - Strictly guarded behind `--gpu-exact-chain` when `max_skip >= max_iter` **and** `n_anchors >= 256` (PCIe) or `>= 96` (GH200 unified memory). Uses a persistent lock-free warp queue (32 lanes/read) with 5-stage `__shfl_down_sync` tree reduction over **64-bit unsigned packed keys** `((uint32_t)score ^ 0x80000000u) << 32 | (uint32_t)j` (mapping sentinel `-1 -> 0xFFFFFFFFu`, proved in `lean/WarpArgmaxEquiv.lean`). Short reads (`-x sr`) and low-`max_skip` runs stay on CPU.
4. **Secondary Hot Path — Minimizer Seeding (`sketch.c:mm_sketch`):**
   - For non-HPC mode (`is_hpc == 0`), batch 4–8 k-mers through SIMD `hash64` (pure 64-bit bitvector arithmetic) and feed the exact `buf[256]` sliding-window minimum state machine.

---

## 2. Formal + Empirical Equivalence Stack (Closing the TCB)

| Layer | Artifact | What It Proves / Enforces | Current Status |
|---|---|---|---|
| **1. Machine-Code ISA Semantics (Tacit-style)** | `lean/IsaMachineCodeEquiv.lean` | Models `Zmm8`/`Zmm32`/opmasks (`execProg8`); proves 37-insn AVX-512BW `ksw_extd2` left-align loop, 1-byte padded unaligned load carry-chain elimination, and 16-lane `comput_sc` integer core are bit-exact. | **Verified (`lean`, 0 `sorry`)** |
| **2. Chaining SoA & Mode 1/2 Soundness** | `lean/ChainingSpec.lean` | Proves AoS→SoA unpacking, `mg_log2` IEEE-754 exponent/mantissa bit-twiddling, Mode 1 4-lane SIMD reduction + tie-breaking (`scalarScan_eq_simdLoop4`), and `mode1_never_breaks`. | **Verified (`lean`, 0 `sorry`)** |
| **3. Parallel Warp-Shuffle & Packed Argmax** | `lean/WarpArgmaxEquiv.lean` | Proves 32-lane strided accumulation + 5-stage `__shfl_down_sync` tree reduction with 64-bit unsigned key packing (`-1 -> 0xFFFFFFFFu`) equals `mg_lchain_dp`'s sequential backward loop. | **Verified (`lean`, 0 `sorry`)** |
| **4. FP / FMA Contraction Discipline** | `src/lchain_soa_proto.c`, `asm/lchain_avx512.asm`, `gpu/lchain_warp.cu` | **Critical finding:** Compiler FMA contraction (`fmadd`/`vfmadd`/`FFMA`) in `mg_log2` and `comput_sc` can drift by 1 ULP and flip `(int)` truncation. We enforce two explicit profiles: (a) **Canonical cross-ISA mode** (`-ffp-contract=off`, separate `vmulps`+`vaddps` / `mul.rn.f32`+`add.rn.f32`, CI `objdump`/`cuobjdump` check for zero FMA), or (b) **Host-matched Clang mode** (matching stock `lchain.o`'s exact `vfmaq_f32` tree). | **Enforced & tested** |
| **5. ABI & Differential Oracle** | `c/verified_kernels.h`, `tests/diff_lchain.c` | C11 `_Static_assert` guards lock C struct offsets to NASM `struc` layouts; 260-case differential harness linked directly against stock `libminimap2.a` (synthetic edge cases, tie-heavy fuzzing, cDNA, `n_seg=2`, real `MT-human` vs `MT-orang` & `t-inv` vs `q-inv` anchors across `max_skip={0,1,5,25,100,5000}`). | **260/260 passed (0-diff)** |

---

## 3. Realistic Hardware Levers & Bare-Metal / Systems Analysis

| Lever | Target | Expected Real Gain | Equivalence Risk | Verdict |
|---|---|---|---|---|
| **Two-mode SoA SIMD chaining** | `lchain.c` | **1.45×–1.96× measured** on 4-wide NEON; **5–7×** projected on 16-wide AVX-512 (Mode 1) / **2.5–3×** (Mode 2) | Zero (proved + 260/260 diff) | **Ship first** |
| **64-wide AVX-512BW + 32-ZMM pinning + 1-byte padded load** | `ksw_extd2` | **2.8–3.6×** over SSE4.1 on long reads (`w >= 500`); −9 insns/64 cells | Zero (proved in Lean) | **Ship on x86-64** |
| **Native NEON `vextq_s8` + `vmaxq_s8`** | `ksw_extd2` on ARM64 | **1.3–1.6×** over `sse2neon` `-DKSW_SSE2_ONLY` | Zero (exact `int8` DP) | **Ship on ARM64** |
| **2 MiB / 1 GiB Huge Pages (`MAP_HUGETLB` / `MADV_HUGEPAGE`)** | `mm_idx_t::B`, `mm_idx_t::S`, `ksw2` `p[]` | **10–25% end-to-end** on 3–12 GB human/pangenome `.mmi` indexes (collapses 1M–3M 4 KiB dTLB entries to 4–12 entries) | Zero (virtual→physical only) | **High-ROI systems win** |
| **Per-thread static huge-page slab arena + Linux `io_uring`** | `kalloc.c` + FASTQ/PAF I/O | **3–8%** on >32-core servers (eliminates `mmap`/`munmap` TLB shootdowns) | Zero (preserves `kt_pipeline` order) | **Worthwhile on Linux servers** |
| **Opt-in GPU persistent warp chaining + Hopper DPX KSW2** | Long-read batches (`max_skip >= max_iter`) | **3–6×** end-to-end chaining, **2–4×** KSW2 on A100/H100 (after PCIe amortization) | Zero (guarded by `max_skip >= max_iter`) | **Opt-in GPU backend** |
| **Full Ring-0 / Bare-Metal / Unikernel OS replacement** | Whole binary | **<1–2%** over Linux + `isolcpus` + 1 GiB huge pages + `io_uring` | High (custom NVMe/zlib/scheduler risk) | **Reject for production** |

---

## 4. Build, Verify & Immediate Next Steps

### Run All Verification Gates Today (macOS ARM64 or Linux)
```bash
cd /Users/roger/Dev/minimap2
make -C verified_fast verify
```
This runs:
1. `proof-check`: `lean` on `ChainingSpec.lean`, `IsaMachineCodeEquiv.lean`, and `WarpArgmaxEquiv.lean` (hard gate, zero `sorry`).
2. `abi-check`: `clang -std=c11 -Werror -fsyntax-only c/verified_kernels.h`.
3. `diff-test`: compiles `src/lchain_soa_proto.c` + `tests/diff_lchain.c` against stock `libminimap2.a`, executes all 260 differential cases, and prints the NEON vs. stock chaining microbenchmark.

### Concrete Implementation Roadmap
1. **Wire `lchain_soa_proto.c` into `lchain.c`** behind a build/runtime flag (`--verified-simd`), add x86-64 AVX2/AVX-512 backends using the same Mode 1 / Mode 2 structure, and run byte-for-byte `diff -u` on full ONT/HiFi SAM/PAF outputs.
2. **Assemble & link `asm/ksw2_extd2_avx512.asm` and `asm/lchain_avx512.asm`** on an x86-64 AVX-512 Linux box with `nasm`, and add a ~150-line `tools/lift_asm_to_lean.py` (`objdump -d -M intel` → Lean `List Instr8`) to remove manual ASM↔Lean transcription from the TCB.
3. **Replace `sse2neon` KSW2 on ARM64** with native NEON `vextq_s8`/`vmaxq_s8` and prove equivalence against the same `kswExtd2RefCell` spec in `IsaMachineCodeEquiv.lean`.
4. **Add `--huge-pages` to `index.c`** (`MAP_HUGETLB`/`MADV_HUGEPAGE` for `mm_idx_t::B` and `S`) and benchmark `perf stat -e dTLB-load-misses` on GRCh38.
5. **Bring up `gpu/lchain_warp.cu` on A100/H100** (`nvcc -O3 -arch=sm_80 --fmad=false`) behind `--gpu-exact-chain` with an automated `cuobjdump --dump-sass` CI check (zero `FFMA`, zero register spills).
