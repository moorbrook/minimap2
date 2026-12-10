/*
 * probe_sme2.c — Empirical Apple M5 Pro FEAT_SME2 (512-bit Streaming SVE2) Probe & Microbenchmark
 *
 * Compile: clang -O3 -mcpu=native verified_fast/sme2/probe_sme2.c -o probe_sme2
 * (or:     clang -O3 -march=armv8.5-a+sme2 verified_fast/sme2/probe_sme2.c -o probe_sme2)
 *
 * NOTE: Do NOT use -march=armv9.2-a+sme2 on Apple Silicon — armv9.2-a implies non-streaming
 * SVE (+sve), which triggers SIGILL (exit 132) outside smstart sm on M4/M5.
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <arm_sme.h>
#include <arm_neon.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

__arm_locally_streaming
static uint64_t get_svcntb(void) {
    return svcntb();
}

__arm_locally_streaming
static void test_sme2_ops(const int8_t *a, const int8_t *b, int8_t *out_max, int8_t *out_sel, int8_t *out_ext) {
    svbool_t pg = svptrue_b8();
    svint8_t va = svld1_s8(pg, a);
    svint8_t vb = svld1_s8(pg, b);
    svint8_t vmax = svmax_s8_x(pg, va, vb);
    svbool_t cmp = svcmpgt_s8(pg, va, vb);
    svint8_t vsel = svsel_s8(cmp, svdup_s8(1), svdup_s8(0));
    svint8_t vext = svext_s8(va, vb, 1);
    svst1_s8(pg, out_max, vmax);
    svst1_s8(pg, out_sel, vsel);
    svst1_s8(pg, out_ext, vext);
}

__arm_locally_streaming
static int32_t test_sme2_hmax(const int32_t *H, int n, int *max_j) {
    svbool_t pg = svptrue_b32();
    uint64_t vl32 = svcntw();
    svint32_t vmax = svdup_s32(-0x40000000);
    svint32_t vmax_j = svdup_s32(-1);
    svint32_t vj = svindex_s32(0, 1);
    svint32_t vstep = svdup_s32((int32_t)vl32);
    int i = 0;
    for (; i + (int)vl32 <= n; i += (int)vl32) {
        svint32_t vh = svld1_s32(pg, H + i);
        svbool_t gt = svcmpgt_s32(pg, vh, vmax);
        vmax = svsel_s32(gt, vh, vmax);
        vmax_j = svsel_s32(gt, vj, vmax_j);
        vj = svadd_s32_x(pg, vj, vstep);
    }
    int32_t max_val = svmaxv_s32(pg, vmax);
    svbool_t is_max = svcmpeq_s32(pg, vmax, svdup_s32(max_val));
    int32_t best_j = svminv_s32(is_max, vmax_j);
    for (; i < n; ++i) {
        if (H[i] > max_val) { max_val = H[i]; best_j = i; }
    }
    *max_j = best_j;
    return max_val;
}

__arm_locally_streaming
static void bench_streaming_entry(volatile int *sink) {
    *sink += (int)svcntb();
}

__arm_locally_streaming
__attribute__((noinline))
static void sme2_alu_bench(int iters, const int8_t *in, int8_t *out) {
    svbool_t pg = svptrue_b8();
    svint8_t a0 = svld1_s8(pg, in), a1 = svld1_s8(pg, in + 64), a2 = svld1_s8(pg, in + 128), a3 = svld1_s8(pg, in + 192);
    svint8_t b = svld1_s8(pg, in + 256);
    for (int i = 0; i < iters; ++i) {
        a0 = svadd_s8_x(pg, a0, b);
        a1 = svadd_s8_x(pg, a1, b);
        a2 = svadd_s8_x(pg, a2, b);
        a3 = svadd_s8_x(pg, a3, b);
        b  = svmax_s8_x(pg, b, a0);
        asm volatile("" : "+w"(a0), "+w"(a1), "+w"(a2), "+w"(a3), "+w"(b));
    }
    svst1_s8(pg, out, svadd_s8_x(pg, svadd_s8_x(pg, a0, a1), svadd_s8_x(pg, a2, a3)));
}

__attribute__((noinline))
static void neon_alu_bench(int iters, const int8_t *in, int8_t *out) {
    int8x16_t a0 = vld1q_s8(in), a1 = vld1q_s8(in + 16), a2 = vld1q_s8(in + 32), a3 = vld1q_s8(in + 48);
    int8x16_t b = vld1q_s8(in + 64);
    for (int i = 0; i < iters; ++i) {
        a0 = vaddq_s8(a0, b);
        a1 = vaddq_s8(a1, b);
        a2 = vaddq_s8(a2, b);
        a3 = vaddq_s8(a3, b);
        b  = vmaxq_s8(b, a0);
        asm volatile("" : "+w"(a0), "+w"(a1), "+w"(a2), "+w"(a3), "+w"(b));
    }
    vst1q_s8(out, vaddq_s8(vaddq_s8(a0, a1), vaddq_s8(a2, a3)));
}

int main(void) {
    uint64_t vl = get_svcntb();
    printf("Streaming SVE vector length (svcntb): %llu bytes (%llu bits)\n",
           (unsigned long long)vl, (unsigned long long)(vl * 8));

    int8_t a[128], b[128], out_max[128], out_sel[128], out_ext[128];
    for (int i = 0; i < (int)vl; ++i) {
        a[i] = (int8_t)(i - 32);
        b[i] = (int8_t)(31 - i);
    }
    test_sme2_ops(a, b, out_max, out_sel, out_ext);

    int ok = 1;
    for (int i = 0; i < (int)vl; ++i) {
        int8_t exp_max = a[i] > b[i] ? a[i] : b[i];
        int8_t exp_sel = a[i] > b[i] ? 1 : 0;
        int8_t exp_ext = (i + 1 < (int)vl) ? a[i + 1] : b[0];
        if (out_max[i] != exp_max || out_sel[i] != exp_sel || out_ext[i] != exp_ext) {
            printf("MISMATCH at lane %d\n", i);
            ok = 0;
            break;
        }
    }
    printf("SME2 int8 ops (svmax/svcmpgt/svsel/svext): %s\n", ok ? "PASS" : "FAIL");

    int32_t H[100];
    for (int i = 0; i < 100; ++i) H[i] = (i * 37) % 97;
    H[73] = 999; H[88] = 999;
    int max_j = -1;
    int32_t max_v = test_sme2_hmax(H, 100, &max_j);
    printf("SME2 int32 hmax: val=%d (exp 999), j=%d (exp 73) -> %s\n",
           max_v, max_j, (max_v == 999 && max_j == 73) ? "PASS" : "FAIL");

    volatile int sink = 0;
    const int N = 100000;
    uint64_t t0 = now_ns();
    for (int i = 0; i < N; ++i) bench_streaming_entry(&sink);
    uint64_t t1 = now_ns();
    printf("smstart/smstop roundtrip: %.2f ns/call (N=%d)\n", (double)(t1 - t0) / N, N);

    static _Alignas(64) int8_t in[512], out[64];
    for (int i = 0; i < 512; ++i) in[i] = (int8_t)(i & 7);
    const int iters = 20000000;
    uint64_t a0 = now_ns(); sme2_alu_bench(iters, in, out); uint64_t a1 = now_ns();
    uint64_t a2 = now_ns(); neon_alu_bench(iters * 4, in, out); uint64_t a3 = now_ns();
    printf("Raw int8 ALU (6.4 Gbyte-ops): SME2=%.1f ms | NEON=%.1f ms | SME2/NEON=%.2fx\n",
           (a1 - a0) / 1e6, (a3 - a2) / 1e6, (double)(a3 - a2) / (double)(a1 - a0));

    return ok && (max_v == 999 && max_j == 73) ? 0 : 1;
}
