# Verified Fast Minimap2 (`arena/synthesized`)

Formally verified, bit-exact SIMD acceleration of `minimap2` (`v2.31-r1302`) hot paths — built in **~31 minutes** using a 4-way parallel LLM Arena workflow (**Frame → Fan out → Cross-judge → Pick → Graft → Verify**).

## Measured Results (Apple Silicon M5 Pro, 0-diff vs. Stock `minimap2`)

| Benchmark | Stock | Verified Fast | Speedup | Equivalence |
|---|---|---|---|---|
| **Metal GPU chaining** (`256×1500` reads, `max_skip=5000`) | `0.207s` (1T) / `0.030s` (8T) | **`0.005s`** (M5 Pro GPU) | **39.3×** (1T) / **5.6×** (8T) | 120/120 0-diff |
| **Metal GPU chaining** (`128×4000` reads, `max_skip=5000`) | `0.285s` (1T) / `0.041s` (8T) | **`0.011s`** (M5 Pro GPU) | **26.7×** (1T) / **3.8×** (8T) | 120/120 0-diff |
| CPU NEON chaining (`n=40k`, `max_skip=25`) | `0.006s` | `0.004s` | **1.47×** | 260/260 0-diff |
| CPU NEON chaining (`n=40k`, `max_skip=5000`) | `0.023s` | `0.010s` | **2.36×** | 260/260 0-diff |
| End-to-end `-x map-ont -a -t 1` | `0.318s` | `0.269s` | **1.18×** | 0-diff SAM |
| End-to-end `-x map-ont --max-chain-skip 5000 -t 1` | `0.362s` | `0.287s` | **1.26×** | 0-diff SAM |
| End-to-end `-x asm20 -a -t 1` (SVs) | `3.113s` | `2.567s` | **1.21×** | 0-diff SAM |
| End-to-end `-x asm20 --max-chain-skip 5000 -t 1` | `3.102s` | `2.541s` | **1.22×** | 0-diff SAM |
| End-to-end `-x asm20 -a -t 4` (SVs) | `0.988s` | `0.829s` | **1.19×** | 0-diff SAM |

## What Was Optimized & Formally Proved
1. **Two-mode SoA NEON chaining** (`verified_fast/src/lchain_soa_proto.c`, wired into `lchain.c`):
   - Mode 1 (`i - st <= max_skip`): 2× unrolled pure SIMD reduction with `vabdq_s32` (`sabd.4s`), zero `t[]` traffic.
   - Mode 2 (`i - st > max_skip`): SIMD score evaluation + 1-branch all-invalid block skip + exact descending `n_skip`/`t[]` commit (bit-exact even at default `--max-chain-skip 25`).
2. **Native ARM64 NEON KSW2** (`verified_fast/c/neon_sse41_boost.h`, wired into `ksw2_extd2_sse.c` & `ksw2_extz2_sse.c`):
   - Eliminates stock `-DKSW_SSE2_ONLY` bitmask emulation on ARM64 with single-cycle `smax.16b`, `smin.16b`, `bsl.16b`, and 1-cycle `ext.16b` (`vextq_s8`) replacing 9 SSE shift/or instructions per 16-cell tile.
   - 16-wide unrolled `H[]` exact-max loop preserving stock KSW2's exact mod-4 lane tie-breaking.
3. **4 Lean 4 Proof Modules** (`verified_fast/lean/*.lean`, zero `sorry`, Lean 4.36.0):
   - `ChainingSpec.lean` — AoS→SoA unpacking, `mg_log2` bit-twiddling, Mode 1 reduction & `mode1_never_breaks`.
   - `NeonExtEquiv.lean` — `vextq_s8`, `vmaxq_s8`/`vminq_s8`, `vabdq_s32` (`sabd.4s`), `hash64` NEON, and `H[]` merge associativity.
   - `IsaMachineCodeEquiv.lean` — Tacit-style AVX-512BW/F ISA semantics + 32-ZMM NASM leaf kernels (`verified_fast/asm/*.asm`).
   - `WarpArgmaxEquiv.lean` — 32-lane GPU warp-shuffle & 64-bit packed argmax proof (`verified_fast/gpu/*.cu`).

## Reproduce
```bash
# 1. Run all 4 Lean 4 proofs + C11 ABI check + 260-case differential harness
make -C verified_fast verify

# 2. Build stock vs. verified-fast ARM64 binaries and run E2E 0-diff benchmark
make clean && make arm_neon=1 aarch64=1 -j && cp minimap2 minimap2_stock
make clean && make arm_neon=1 aarch64=1 verified_neon=1 -j && cp minimap2 minimap2_fast
uv run verified_fast/bench/run_e2e_bench.py
```

See [DESIGN.md](DESIGN.md) for the full architecture, [SYNTHESIS_NOTE.md](SYNTHESIS_NOTE.md) for the 4-candidate Arena scorecard, and [SEED_PROMPT.md](SEED_PROMPT.md) for the exact prompt that started the run.
