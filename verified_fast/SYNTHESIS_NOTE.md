# Arena Synthesis Note

## 1. Arena Process Summary
- **Baseline:** Cloned `lh3/minimap2` (`9bbf994`, `v2.31-r1302`), verified `make arm_neon=1 aarch64=1` and Lean `4.36.0` on Apple Silicon (`arm64` macOS).
- **Fan-out:** 4 independent candidate subagents worked in isolated git worktrees under `/Users/roger/Dev/minimap2-arena/` without seeing the judging rubric:
  1. `cand-1-nasm-lean` — Hand-written AVX-512 NASM leaf kernels + Tacit Research–style Lean 4 ISA semantics proofs.
  2. `cand-2-mm2fast-incremental` — Incremental `mm2-fast`-style SoA SIMD drop-in kernels + Lean 4 proofs + runnable C differential harness & benchmark.
  3. `cand-3-gpu-sass-hybrid` — Heterogeneous GPU PTX/SASS warp-shuffle chaining & batched KSW2 + Lean 4 parallel-reduction proof + CPU warp-simulator oracle.
  4. `cand-4-rust-baremetal-verified` — Clean-room `#![no_std]` Rust + `core::arch` SIMD + Lean 4 proofs + huge-page/zero-libc/bare-metal systems analysis.

## 2. Cross-Judging Rubric Scores (1–5 per criterion, max 25)

| Rubric Criterion | Cand 1 (`nasm-lean`) | Cand 2 (`mm2fast-inc`) | Cand 3 (`gpu-sass`) | Cand 4 (`rust-bm`) |
|---|---|---|---|---|
| 1. Equivalence claim (Lean machine-code + diff) | **5.0** | 4.5 | 4.0 | 4.5 |
| 2. Realism of performance approach | 4.5 | **4.8** | 4.0 | 4.5 |
| 3. Clarity & actionability of next steps | 4.5 | **5.0** | 4.0 | 4.5 |
| 4. Coherence & maintainability | 4.0 | **5.0** | 3.8 | 4.3 |
| 5. Non-obvious exploration without dogma | **4.8** | 4.2 | **4.8** | 4.5 |
| **Total** | **22.8** | **23.5 (Base Winner)** | **20.6** | **22.3** |

## 3. Pick & Graft Decisions

### Why Candidate 2 Won as the Primary Base
- **Immediate, verified results on stock minimap2:** Only candidate that both proved Mode 1/Mode 2 soundness in Lean 4 *and* delivered a measured **1.45× (default `max_skip=25`) to 1.96× (`max_skip=5000`)** NEON speedup with **260/260 0-diff passes** against stock `libminimap2.a` (including real biological anchors from `MT-human.fa` vs `MT-orang.fa`).
- **Lowest integration & maintenance risk:** Keeps minimap2's CLI, `kalloc`, `kt_pipeline`, and 40+ flags untouched; plugs directly into `lchain.c` and `ksw2_dispatch.c`.
- **Caught real ARM64 & FP issues:** Spotted stock `Makefile`'s `-DKSW_SSE2_ONLY` + `sse2neon` penalty and disassembled `lchain.o` to expose Clang's 4-FMA contraction tree in `mg_log2`/`comput_sc`.

### What Was Grafted from Runners-Up
1. **From Candidate 1 (`cand-1-nasm-lean`):**
   - Grafted `lean/IsaMachineCodeEquiv.lean` (Tacit-style Lean 4 ISA semantics proving a 37-instruction AVX-512BW `ksw_extd2` kernel, 1-byte left-padded unaligned load eliminating 9 SSE carry-shift instructions, and 16-lane `comput_sc` integer core), `asm/ksw2_extd2_avx512.asm`, `asm/lchain_avx512.asm`, `c/verified_kernels.h` (`_Static_assert` ABI guards), and the **proof-gated `Makefile`** pattern.
   - *Reason:* Closes Candidate 2's main gap (machine-code-level Lean semantics rather than only C/algorithmic proofs).
2. **From Candidate 3 (`cand-3-gpu-sass-hybrid`):**
   - Grafted `lean/WarpArgmaxEquiv.lean` (the 64-bit unsigned packed key `((uint32_t)score ^ 0x80000000u) << 32 | (uint32_t)j` with `-1 -> 0xFFFFFFFFu` + 5-stage `__shfl_down_sync` equivalence proof) and `gpu/lchain_warp.cu` + `gpu/lchain_warp_sass_notes.ptx` as the **opt-in `--gpu-exact-chain` backend** (guarded by `max_skip >= max_iter` and `n_anchors >= 256`).
   - *Reason:* Provides a rigorously proved, non-dogmatic path for GPU-equipped long-read servers without compromising CPU default-mode equivalence.
3. **From Candidate 4 (`cand-4-rust-baremetal-verified`):**
   - Grafted the **explicit FMA-contraction discipline** (canonical `-ffp-contract=off` + automated `objdump`/`otool` gate vs. host-matched FMA mode) and the **systems-level huge-page roadmap** (2 MiB / 1 GiB huge pages for `mm_idx_t::B`/`S` and per-thread static arenas for 10–25% dTLB reduction, while rejecting full Ring-0/bare-metal OS replacement as <1–2% ROI with high equivalence risk).

### What Was Intentionally Left Behind
- **Rust + Cargo build dependency inside minimap2 (Cand 4):** Unnecessary build-system complexity for a pure-C/ASM repo once C11 + NASM + Lean 4 already provide zero-allocation leaf kernels and stronger machine-code proofs. (Cand 4's `#![no_std]` crate remains intact in `/Users/roger/Dev/minimap2-arena/cand-4-rust-baremetal-verified` if a pure-Rust library consumer wants it.)
- **Raw hand-written SASS for all of `comput_sc` (Cand 3):** Fragile across SM generations; retained only as a targeted Hopper DPX (`VIMNMX3`/`VADD4`) optimization for KSW2 and a `cuobjdump --dump-sass` verification gate.
- **Full bare-metal / Multiboot / UEFI boot mode (Cand 4):** Rejected after quantitative ROI analysis — Linux + `isolcpus` + 1 GiB huge pages + `io_uring` captures >95% of the hardware ceiling while keeping zlib, NVMe, and bit-exact I/O intact.
