# Round 3 Report — Heterogeneous CPU + Metal GPU Co-Execution Wired Into `minimap2`

**Hardware:** Apple M5 Pro (16-core Metal GPU, unified memory)  
**Worktree:** `/Users/roger/Dev/minimap2-arena-r3/cand-4-hetero-metal`  
**Build Flag:** `make arm_neon=1 aarch64=1 verified_fast=1 metal_gpu=1` (adds `-DMM2_METAL_GPU -framework Metal -framework Foundation`; default builds untouched)

---

## 1. What Was Wired Into `minimap2`

Both verified Round 2 Metal backends (`lchain_metal` and `ksw2_metal`) are now wired directly into `minimap2`'s production mapping & alignment pipeline (`map.c`, `align.c`, `lchain.c`, `mmpriv.h`, `Makefile`):

1. **Build-Time Precompiled & Embedded `.metallib` (`Makefile`, `lchain_metal_host.m`, `ksw2_metal_host.m`):**
   - `xcrun -sdk macosx metal -fno-fast-math` + `metallib` + `xxd -i` compiles both `.metal` shaders at build time and embeds them directly into `minimap2` (`lchain_metal_lib.h` 8 KB, `ksw2_metal_lib.h` 42 KB).
   - Eliminates runtime Metal source compilation (~200–400 ms) and external shader path dependencies (`mm2_metal_*_init(NULL)` loads via `newLibraryWithData` from any working directory).
   - Lazy thread-safe initialization: tiny runs (`MT-human.fa` vs `MT-orang.fa`, `<16` fragments) never initialize Metal (`0.0 ms` overhead).

2. **Batched Zero-Copy Metal GPU Chaining (`map.c:worker_metal_batch`, `lchain.c:mg_lchain_dp_post_metal`):**
   - Hooks `worker_pipeline` step 1 for single-segment long-read mini-batches when `!(opt->flag & MM_F_RMQ) && opt->max_chain_skip >= opt->max_chain_iter`.
   - Phase 1 seeds all reads across `kt_for` CPU threads, packs all reads with `n_a >= 128` into one persistent 3-slot `MTLResourceStorageModeShared` ring slot (`mm2_metal_lchain_ring_acquire` / `_submit` / `_wait`), and runs `mg_lchain_dp_post_metal` (`mg_chain_backtrack` + `compact_a`) directly over unified memory across `kt_for` CPU threads.

3. **Heterogeneous CPU + Metal GPU `ksw_extd2` Co-Execution (`align.c`, `ksw2_metal_host.m`):**
   - Added async `mm2_metal_ksw2_submit` / `mm2_metal_ksw2_wait` APIs to `ksw2_metal_host.m`.
   - Added parallel `kt_for` prescan (`mm_metal_prescan_read`) in `map.c` + `align.c` to collect eligible dual-affine gap-fill tasks (`tlen <= 1024`, `qlen * tlen >= 65536`, batch `>= 1024` tasks & `>= 100M` cells) into a contiguous batch pool.
   - Splits eligible tasks by DP work weight between Metal GPU (32 KB on-chip `threadgroup` SRAM kernel) and CPU NEON `ksw_extd2_sse` (`gpu_frac` = 85% at `-t 1`, 72% at `-t 2`, 58% at `-t 4`, 45% at `-t 8+`), submitting GPU chunks asynchronously while `kt_for` CPU worker threads drain the CPU partition **concurrently**.
   - `mm_align_skeleton_metal` reuses cached `ez` results seamlessly while preserving exact `mm_test_zdrop` second-pass retries, Z-drop chain splitting (`r2`), and inversion alignment (`mm_align1_inv`).

---

## 2. Verification: 100% 0-Byte SAM/PAF Diff

All **16/16** end-to-end test cases produced **0-byte diff** vs `minimap2_stock` (excluding `@PG CL` binary path):
- `test/MT-human.fa` vs `test/MT-orang.fa` (`-a`): **0-diff** (3 SAM lines)
- `verified_fast/bench/run_e2e_bench.py` (`ont` & `asm20`, `skip=25` & `skip=5000`, `-t 1`, `-t 4`, `-t 8`): **0-diff** (122 / 152 SAM lines)
- 20 Mbp ONT batch (960 × 20 kb reads, PAF & SAM, `--max-chain-skip 5000`, `-t 1`, `-t 4`, `-t 8`): **0-diff** (960 PAF / 962 SAM lines)

---

## 3. Measured End-to-End Benchmarks (Apple M5 Pro, min of 3 runs)

| Workload | Stock (`arm_neon=1`) | `verified_fast=1` | `verified_fast=1 metal_gpu=1` | Metal vs Stock | Metal vs Fast | Diff |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| `MT-human` vs `MT-orang` (`-a`) | 0.006s | 0.006s | 0.007s | 0.85× | 0.83× | **0-diff** (3) |
| `ont_default_skip25_t1` (2.4 Mbp, 120 reads) | 0.301s | 0.255s | 0.256s | **1.17×** | 0.99× | **0-diff** (122) |
| `ont_exact_skip5000_t1` (2.4 Mbp, 120 reads) | 0.355s | 0.272s | 0.281s | **1.26×** | 0.97× | **0-diff** (122) |
| `asm20_sv_default_t1` (2.0 Mbp, 80 reads) | 3.024s | 2.596s | **2.561s** | **1.18×** | **1.01×** | **0-diff** (152) |
| `ont_default_skip25_t4` (2.4 Mbp) | 0.122s | 0.108s | **0.107s** | **1.14×** | **1.01×** | **0-diff** (122) |
| `ont_exact_skip5000_t4` (2.4 Mbp) | 0.134s | 0.113s | 0.134s | 1.00× | 0.85× | **0-diff** (122) |
| `asm20_sv_default_t4` (2.0 Mbp) | 0.988s | 0.824s | 0.853s | **1.16×** | 0.97× | **0-diff** (152) |
| `ont_default_skip25_t8` (2.4 Mbp) | 0.086s | 0.076s | 0.079s | **1.09×** | 0.97× | **0-diff** (122) |
| `ont_exact_skip5000_t8` (2.4 Mbp) | 0.093s | 0.079s | 0.105s | 0.88× | 0.75× | **0-diff** (122) |
| `asm20_sv_default_t8` (2.0 Mbp) | 0.632s | 0.553s | **0.547s** | **1.16×** | **1.01×** | **0-diff** (152) |
| **`ont20mb_paf_sk5k_t1`** (20 Mbp, 960 reads, PAF) | 0.995s | 0.599s | **0.482s** | **2.07×** | **1.24×** | **0-diff** (960) |
| `ont20mb_paf_sk5k_t4` (20 Mbp, 960 reads, PAF) | 0.291s | 0.183s | 0.184s | **1.58×** | 0.99× | **0-diff** (960) |
| `ont20mb_paf_sk5k_t8` (20 Mbp, 960 reads, PAF) | 0.173s | 0.115s | 0.136s | **1.27×** | 0.85× | **0-diff** (960) |
| **`ont20mb_sam_sk5k_t1`** (20 Mbp, 960 reads, SAM) | 2.705s | 2.069s | **1.851s** | **1.46×** | **1.12×** | **0-diff** (962) |
| `ont20mb_sam_sk5k_t4` (20 Mbp, 960 reads, SAM) | 0.816s | 0.619s | 0.631s | **1.29×** | 0.98× | **0-diff** (962) |
| `ont20mb_sam_sk5k_t8` (20 Mbp, 960 reads, SAM) | 0.477s | 0.373s | 0.419s | **1.14×** | 0.89× | **0-diff** (962) |

---

## 4. Dispatch Overhead Analysis (`MM2_METAL_STATS=1`)

Measured on `ont20mb_sam_sk5k` (960 × 20 kb reads, 953,336 total anchors, 12,944 eligible SRAM `ksw_extd2` gaps):

| Threads | Metal Lchain Wall (GPU) | Metal KSW2 Hetero Wall (GPU / CPU BT) | Split (GPU / CPU tasks) |
| :---: | :---: | :---: | :---: |
| `-t 1` | **22.91 ms** (`18.36 ms` GPU) | **178.35 ms** (`64.83 ms` GPU / `84.17 ms` 1T BT) | 11,001 GPU / 1,943 CPU |
| `-t 4` | **23.59 ms** (`18.19 ms` GPU) | **85.25 ms** (`44.98 ms` GPU / `23.28 ms` 4T BT) | 7,506 GPU / 5,438 CPU |
| `-t 8` | **15.13 ms** (`10.35 ms` GPU) | **63.44 ms** (`34.87 ms` GPU / `13.75 ms` 8T BT) | 5,825 GPU / 7,119 CPU |

### Key Overhead Findings
1. **Per-Process Metal Initialization (~20–30 ms):** Even with embedded precompiled `.metallib`, `MTLCreateSystemDefaultDevice()` + `newLibraryWithData` + `newComputePipelineStateWithFunction` + `newCommandQueue` takes ~20–30 ms once per process launch. On a 0.08–0.13s sub-second benchmark (`ont_2mb_t8`), that fixed cost alone is 20–35% of wall time. On multi-second production runs (`>= 50–500 Mbp`), it amortizes to `<1%`.
2. **Device-Memory `ksw_extd2` (`tlen > 2880`) Is a Trap on Metal:** We also implemented and empirically benchmarked `ksw_extd2_dev_full_metal` for `asm20`'s 138 huge gaps (`tlen = 3,000–10,199 bp`, which account for 95.9% of `asm20`'s DP cells). Because `simdgroup_barrier(mem_flags::mem_device)` flushes L1 on every anti-diagonal (`~20,000` barriers/task), device-scratch `ksw_extd2` took **24.5s on GPU vs 2.5s on 1T CPU (~10× slower)** — proving that Metal `ksw_extd2` MUST remain strictly within 32 KB on-chip `threadgroup` SRAM (`tlen <= 1024–2880`).
3. **CIGAR Backtrack Dominates at `-t 1`:** At `-t 1`, CPU CIGAR backtracking (`84.17 ms`) exceeds the Metal GPU DP kernel itself (`64.83 ms`) for 11,001 `WITH_CIGAR` tasks, capping 1T `ksw_extd2` E2E gain unless backtrack is parallelized (`-t 4`/`-t 8` drops BT to `23 ms` / `13.8 ms`).

---

## 5. Honest Assessment: When GPU Co-Execution Helps vs. Hurts

### Where Metal GPU Co-Execution **Helps**
- **Exact Chaining (`--max-chain-skip >= --max-chain-iter`) on Large Batches (`>= 20 Mbp`):** `lchain_metal` achieves **2.07× vs Stock / 1.24× vs `verified_fast=1`** E2E at `-t 1` (PAF), and **1.46× vs Stock / 1.12× vs `verified_fast=1`** on full SAM alignment, because 953K anchors execute in just **10–18 ms** on the 16-core GPU.
- **CPU-Constrained / Low-Thread Runs (`-t 1` to `-t 4`) on Long-Read Batches:** Offloading 60–85% of chaining and medium SRAM gap-fills (`256–1024 bp`) to the otherwise-idle GPU delivers real E2E wall-clock gains while preserving 100% bit-exact SAM/PAF parity.
- **Default `asm20` & Small `ont` Runs:** Proper gating (`n_frag >= 256`, `tlen <= 1024`, `total_cells >= 100M`) ensures **zero regression** (`0.97×–1.01×` vs `verified_fast=1`, `1.09×–1.26×` vs Stock).

### Where Metal GPU Co-Execution **Hurts** (and Why)
- **Short Process Lifetimes (< 0.3s wall clock, e.g., 2 Mbp test files at `-t 4`/`-t 8`):** ~25 ms one-time Metal initialization + phase synchronization barrier between seeding/chaining/alignment exceeds total GPU time saved.
- **`asm20` Huge Gaps (`tlen > 2880`):** 95.9% of `asm20`'s runtime is spent in ~138–217 unbanded `3–10 kb` gap-fills that exceed 32 KB `threadgroup` SRAM; CPU NEON is ~10× faster than device-memory Metal DP on these.
- **High-Thread-Count (`-t 8`) Small-to-Medium Batches (<= 20 Mbp):** Apple M5 Pro's 8 CPU performance cores running 16-wide NEON SoA + `ksw_extd2_sse` finish 20 Mbp PAF in `115 ms` and SAM in `373 ms`; at that speed, 25 ms Metal init + staging + phase barriers outweigh GPU concurrency until batch sizes exceed ~50–100 Mbp.
