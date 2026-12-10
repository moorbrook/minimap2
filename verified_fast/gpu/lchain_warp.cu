/*
 * lchain_warp.cu
 * Heterogeneous GPU batched exact-window chaining kernel for minimap2 (`mg_lchain_dp`).
 *
 * Equivalence contract (formally proven in ../lean/WarpArgmaxEquiv.lean):
 *   - Under exact window DP (`max_skip >= max_iter`, i.e., no `n_skip > max_skip` early break),
 *     each anchor i computes:
 *       (f[i], p[i]) = argmax_{j in [st, i-1]} (f[j] + comput_sc(a[i], a[j]))
 *     initialized with (q_span(i), -1), with tie-breaking identical to the sequential
 *     backward loop `for (j = i - 1; j >= st; --j)` with strict `sc > max_f`:
 *       1. Larger score wins.
 *       2. On tie with init_score, sentinel j = -1 wins.
 *       3. On tie among valid j >= 0, larger j (smaller i - j) wins.
 *   - Packed 64-bit unsigned key:
 *       key(score, j) = ((uint64_t)((uint32_t)score ^ 0x80000000u) << 32) | (uint32_t)j
 *     Because (uint32_t)(-1) == 0xFFFFFFFFu > any non-negative int32_t j,
 *     a single unsigned 64-bit max implements all three tie-breaking rules branchlessly.
 *   - IEEE-754 determinism:
 *     `mg_log2_rn` and `comput_sc_gpu` use explicit `__fmul_rn` / `__fadd_rn`
 *     (PTX `mul.rn.f32` / `add.rn.f32`) to prevent nvcc's default `--fmad=true`
 *     FMA contraction from drifting 1 ULP relative to stock x86 SSE2 `lchain.c`.
 *   - Exact `max_ii` handling:
 *     When `i - st` is clamped by `max_iter`, stock `lchain.c` lines 189–200 still
 *     probe `max_ii` if `max_ii >= 0 && max_ii < end_j` (where `end_j = st - 1`).
 *     We preserve this exact check in lane 0 (O(1) extra work per anchor).
 */

#include <stdint.h>
#include <limits.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD __host__ __device__ __forceinline__
#define DEV __device__ __forceinline__
#else
/* Allow syntax inspection with host C/C++ compilers */
#define HD static inline
#define DEV static inline
#define __global__
#define __shared__
#define __restrict__ restrict
#endif

#define MM_SEED_SEG_SHIFT 48
#define MM_SEED_SEG_MASK  (0xffULL << (MM_SEED_SEG_SHIFT))

typedef struct {
    uint64_t x; /* rev<<63 | tid<<32 | tpos */
    uint64_t y; /* flags<<40 | q_span<<32 | q_pos */
} mm128_gpu_t;

/* Per-read batch descriptor in pinned/unified host-device memory */
typedef struct {
    int32_t  anchor_off;    /* offset into concatenated batch anchor array `a` */
    int32_t  n_anchors;     /* number of anchors for this read (must fit int32_t) */
    int32_t  max_dist_x;
    int32_t  max_dist_y;
    int32_t  bw;
    int32_t  max_iter;
    float    chn_pen_gap;
    float    chn_pen_skip;
    int32_t  is_cdna;
    int32_t  n_seg;
} lchain_task_t;

/* --------------------------------------------------------------------------
 * IEEE-754 non-contracted float ops (prevents nvcc FFMA drift vs stock CPU)
 * -------------------------------------------------------------------------- */
DEV float fmul_rn_exact(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

DEV float fadd_rn_exact(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

/* Exact port of `mg_log2(float x)` from mmpriv.h:139-147 */
DEV float mg_log2_rn(float x) {
    union { float f; uint32_t i; } z;
    z.f = x;
    float log_2 = (float)(((int32_t)((z.i >> 23) & 255u)) - 128);
    z.i &= ~(255u << 23);
    z.i += (127u << 23);
    /* (-0.34484843f * z.f + 2.02466578f) * z.f - 0.67487759f without FMA */
    float p = fadd_rn_exact(fmul_rn_exact(-0.34484843f, z.f), 2.02466578f);
    p = fadd_rn_exact(fmul_rn_exact(p, z.f), -0.67487759f);
    return fadd_rn_exact(log_2, p);
}

/* Exact port of `comput_sc` from lchain.c:113-138 */
DEV int32_t comput_sc_gpu(
    uint64_t aix, uint64_t aiy,
    uint64_t ajx, uint64_t ajy,
    int32_t max_dist_x, int32_t max_dist_y, int32_t bw,
    float chn_pen_gap, float chn_pen_skip, int32_t is_cdna, int32_t n_seg)
{
    int32_t dq = (int32_t)aiy - (int32_t)ajy;
    int32_t sidi = (int32_t)((aiy & MM_SEED_SEG_MASK) >> MM_SEED_SEG_SHIFT);
    int32_t sidj = (int32_t)((ajy & MM_SEED_SEG_MASK) >> MM_SEED_SEG_SHIFT);
    if (dq <= 0 || dq > max_dist_x) return INT32_MIN;

    int32_t dr = (int32_t)(aix - ajx);
    if (sidi == sidj && (dr == 0 || dq > max_dist_y)) return INT32_MIN;

    int32_t dd = dr > dq ? dr - dq : dq - dr;
    if (sidi == sidj && dd > bw) return INT32_MIN;
    if (n_seg > 1 && !is_cdna && sidi == sidj && dr > max_dist_y) return INT32_MIN;

    int32_t dg = dr < dq ? dr : dq;
    int32_t q_span = (int32_t)((ajy >> 32) & 0xffu);
    int32_t sc = q_span < dg ? q_span : dg;

    if (dd || dg > q_span) {
        float lin_pen = fadd_rn_exact(
            fmul_rn_exact(chn_pen_gap, (float)dd),
            fmul_rn_exact(chn_pen_skip, (float)dg));
        float log_pen = dd >= 1 ? mg_log2_rn((float)(dd + 1)) : 0.0f;
        if (is_cdna || sidi != sidj) {
            if (sidi != sidj && dr == 0) {
                ++sc;
            } else if (dr > dq || sidi != sidj) {
                sc -= (int32_t)(lin_pen < log_pen ? lin_pen : log_pen);
            } else {
                sc -= (int32_t)fadd_rn_exact(lin_pen, fmul_rn_exact(0.5f, log_pen));
            }
        } else {
            sc -= (int32_t)fadd_rn_exact(lin_pen, fmul_rn_exact(0.5f, log_pen));
        }
    }
    return sc;
}

/* --------------------------------------------------------------------------
 * 64-bit unsigned key packing + 32-lane warp-shuffle argmax
 * Formally proven equivalent to `mg_lchain_dp`'s backward loop in
 * `lean/WarpArgmaxEquiv.lean` (`gpu_warp_equiv_seq_lchain` + `packKey_lt_iff`).
 * -------------------------------------------------------------------------- */
DEV uint64_t pack_cand(int32_t score, int32_t idx) {
    uint32_t s_u32 = ((uint32_t)score) ^ 0x80000000u;
    uint32_t j_u32 = (uint32_t)idx; /* -1 -> 0xFFFFFFFFu > all non-negative int32_t */
    return ((uint64_t)s_u32 << 32) | (uint64_t)j_u32;
}

DEV int32_t unpack_score(uint64_t key) {
    return (int32_t)(((uint32_t)(key >> 32)) ^ 0x80000000u);
}

DEV int32_t unpack_idx(uint64_t key) {
    return (int32_t)(uint32_t)(key & 0xFFFFFFFFu);
}

#ifdef __CUDA_ARCH__
DEV uint64_t warp_argmax_u64(uint64_t key) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        uint64_t other = __shfl_down_sync(0xffffffffu, key, offset);
        key = other > key ? other : key;
    }
    return key;
}

/*
 * Persistent batched chaining kernel:
 *   - Grid launched with enough warps to saturate SMs (e.g., 8 warps/block * 4 * #SMs).
 *   - Each warp dynamically claims the next read via `atomicAdd(next_task, 1)`
 *     in lane 0 and broadcasts `task_id` via `__shfl_sync`, eliminating straggler
 *     tail latency across heterogeneous read lengths.
 *   - Within a read, the 32 lanes of a warp cooperate on each anchor i:
 *       lane `l` evaluates j = (i - 1 - l), (i - 1 - l - 32), ... >= st,
 *       then reduces with `warp_argmax_u64`.
 */
__global__ void mg_lchain_dp_batched_warp_kernel(
    const lchain_task_t * __restrict__ tasks,
    int32_t                            n_tasks,
    int32_t *             __restrict__ next_task,
    const mm128_gpu_t *   __restrict__ all_a,
    int32_t *             __restrict__ all_f,
    int32_t *             __restrict__ all_p,
    int32_t *             __restrict__ all_v)
{
    const int lane = threadIdx.x & 31;

    while (true) {
        int32_t tid = 0;
        if (lane == 0) tid = atomicAdd(next_task, 1);
        tid = __shfl_sync(0xffffffffu, tid, 0);
        if (tid >= n_tasks) break;

        lchain_task_t t = tasks[tid];
        const mm128_gpu_t *a = all_a + t.anchor_off;
        int32_t *f = all_f + t.anchor_off;
        int32_t *p = all_p + t.anchor_off;
        int32_t *v = all_v + t.anchor_off;

        int32_t max_dist_x = t.max_dist_x < t.bw ? t.bw : t.max_dist_x;
        int32_t max_dist_y = (t.max_dist_y < t.bw && !t.is_cdna) ? t.bw : t.max_dist_y;
        int32_t bw         = t.bw;
        int32_t max_iter   = t.max_iter;

        int32_t st     = 0;
        int32_t max_ii = -1;

        for (int32_t i = 0; i < t.n_anchors; ++i) {
            uint64_t aix = a[i].x;
            uint64_t aiy = a[i].y;
            int32_t init_sc = (int32_t)((aiy >> 32) & 0xffu);

            /* Advance window start `st` (identical across all 32 lanes; lane 0 updates & broadcasts) */
            if (lane == 0) {
                while (st < i && ((aix >> 32) != (a[st].x >> 32) || aix > a[st].x + (uint64_t)max_dist_x))
                    ++st;
                if (i - st > max_iter) st = i - max_iter;
            }
            st = __shfl_sync(0xffffffffu, st, 0);

            /* Strided 32-lane local argmax over j in [st, i - 1] */
            uint64_t best = pack_cand(init_sc, -1);
            for (int32_t j = (i - 1) - lane; j >= st; j -= 32) {
                int32_t sc = comput_sc_gpu(
                    aix, aiy, a[j].x, a[j].y,
                    max_dist_x, max_dist_y, bw,
                    t.chn_pen_gap, t.chn_pen_skip, t.is_cdna, t.n_seg);
                if (sc != INT32_MIN) {
                    uint64_t cand = pack_cand(sc + f[j], j);
                    if (cand > best) best = cand;
                }
            }

            /* 5-stage warp-shuffle reduction (proven identical to backward loop) */
            best = warp_argmax_u64(best);

            /* Recompute `max_ii` across [st, i-1] if it fell out of `max_dist_x` */
            int32_t need_recomp = 0;
            if (lane == 0) {
                need_recomp = (max_ii < 0 || (int64_t)(aix - a[max_ii].x) > (int64_t)max_dist_x) ? 1 : 0;
            }
            need_recomp = __shfl_sync(0xffffffffu, need_recomp, 0);
            if (need_recomp) {
                /* Exact match to lchain.c:190-193: `for (j = i - 1; j >= st; --j) if (max < f[j]) ...` */
                uint64_t best_ii = pack_cand(INT32_MIN, -1);
                for (int32_t j = (i - 1) - lane; j >= st; j -= 32) {
                    uint64_t c = pack_cand(f[j], j);
                    if (c > best_ii) best_ii = c;
                }
                best_ii = warp_argmax_u64(best_ii);
                if (lane == 0) {
                    max_ii = (unpack_score(best_ii) == INT32_MIN && unpack_idx(best_ii) == -1)
                             ? -1 : unpack_idx(best_ii);
                }
            }

            /* Lane 0 finalizes `max_ii` fallback check (lchain.c:195-204) and writes f[i], p[i], v[i] */
            if (lane == 0) {
                int32_t max_f = unpack_score(best);
                int32_t max_j = unpack_idx(best);
                int32_t end_j = st - 1; /* exact window DP: loop never breaks early */
                if (max_ii >= 0 && max_ii < end_j) {
                    int32_t tmp = comput_sc_gpu(
                        aix, aiy, a[max_ii].x, a[max_ii].y,
                        max_dist_x, max_dist_y, bw,
                        t.chn_pen_gap, t.chn_pen_skip, t.is_cdna, t.n_seg);
                    if (tmp != INT32_MIN && max_f < tmp + f[max_ii]) {
                        max_f = tmp + f[max_ii];
                        max_j = max_ii;
                    }
                }
                f[i] = max_f;
                p[i] = max_j;
                v[i] = (max_j >= 0 && v[max_j] > max_f) ? v[max_j] : max_f;
                if (max_ii < 0 || ((int64_t)(aix - a[max_ii].x) <= (int64_t)max_dist_x && f[max_ii] < max_f))
                    max_ii = i;
            }
            /* Ensure f[i] write is visible to all 32 lanes before iteration i+1 */
            __syncwarp(0xffffffffu);
        }
    }
}
#endif /* __CUDA_ARCH__ */

/* --------------------------------------------------------------------------
 * Companion Batched KSW2 Descriptor (for inter-read / warp-cooperative extd2)
 * Matches ksw_extd2_sse signature in ksw2.h:71-72.
 * -------------------------------------------------------------------------- */
typedef struct {
    int32_t q_off, qlen;
    int32_t t_off, tlen;
    int8_t  q, e, q2, e2;
    int32_t w, zdrop, end_bonus, flag;
    /* Output fields written back to pinned host buffer */
    int32_t score, max, max_q, max_t, mqe, mqe_t, mte, mte_q, zdropped, reach_end;
} ksw_extd2_task_t;
