#ifndef MM2_VERIFIED_KERNELS_H
#define MM2_VERIFIED_KERNELS_H

/*
 * verified_kernels.h — C ABI Bridge & Runtime Dispatch for Formally Verified
 * AVX-512 NASM Kernels (with AArch64 NEON/SVE2 & Stock C Fallback Hooks)
 *
 * Target: minimap2 2.31-r1302
 * Proofs: arena_artifact/lean/EquivProof.lean
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------- *
 * 1. Exact ABI Argument Structs (offsets verified against NASM `struc` defs) *
 * -------------------------------------------------------------------------- */

typedef struct {
    int8_t       *u;        /* +0  64B-aligned at index 0                     */
    int8_t       *v;        /* +8  1B left-padded: v[-1] holds v1             */
    int8_t       *x;        /* +16 1B left-padded: x[-1] holds x1             */
    int8_t       *y;        /* +24 64B-aligned                                */
    int8_t       *x2;       /* +32 1B left-padded: x2[-1] holds x21           */
    int8_t       *y2;       /* +40 64B-aligned                                */
    const int8_t *s;        /* +48 score row                                  */
    uint8_t      *pr;       /* +56 backtrack row                              */
    int64_t       st;       /* +64 start byte offset (multiple of 64)         */
    int64_t       en_excl;  /* +72 exclusive end byte offset (multiple of 64) */
    int8_t        q;        /* +80                                            */
    int8_t        q2;       /* +81                                            */
    int8_t        qe;       /* +82 q + e                                      */
    int8_t        qe2;      /* +83 q2 + e2                                    */
    int8_t        sc_mch;   /* +84 mat[0]                                     */
    int8_t        _pad[3];  /* +85                                            */
} ksw_extd2_tile_args_t;

typedef struct {
    const int32_t *aj_tpos;      /* +0  16 contiguous (int32_t)a[j].x values  */
    const int32_t *aj_qpos;      /* +8  16 contiguous (int32_t)a[j].y values  */
    const int32_t *aj_qspan;     /* +16 16 contiguous (a[j].y >> 32 & 0xff)   */
    const int32_t *aj_f;         /* +24 16 contiguous f[j] values             */
    int32_t        ai_tpos;      /* +32 (int32_t)a[i].x                       */
    int32_t        ai_qpos;      /* +36 (int32_t)a[i].y                       */
    int32_t        max_dist_x;   /* +40                                       */
    int32_t        max_dist_y;   /* +44                                       */
    int32_t        bw;           /* +48                                       */
    float          chn_pen_gap;  /* +52                                       */
    float          chn_pen_skip; /* +56                                       */
    int32_t        _pad;         /* +60                                       */
} mm_lchain_score16_args_t;

/* Compile-time ABI layout guards against silent drift from NASM `struc` defs */
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(offsetof(ksw_extd2_tile_args_t, st)      == 64, "ksw_tile_args.st offset mismatch");
_Static_assert(offsetof(ksw_extd2_tile_args_t, q)       == 80, "ksw_tile_args.q offset mismatch");
_Static_assert(offsetof(ksw_extd2_tile_args_t, sc_mch)  == 84, "ksw_tile_args.sc_mch offset mismatch");
_Static_assert(sizeof(ksw_extd2_tile_args_t)            == 88, "ksw_tile_args size mismatch");

_Static_assert(offsetof(mm_lchain_score16_args_t, ai_tpos)      == 32, "lchain_args.ai_tpos mismatch");
_Static_assert(offsetof(mm_lchain_score16_args_t, chn_pen_gap)  == 52, "lchain_args.chn_pen_gap mismatch");
_Static_assert(sizeof(mm_lchain_score16_args_t)                 == 64, "lchain_args size mismatch");
#endif

/* -------------------------------------------------------------------------- *
 * 2. NASM AVX-512 Symbols (x86-64 only, linked when MM2_VERIFIED_AVX512=1)   *
 * -------------------------------------------------------------------------- */

#if defined(__x86_64__) && defined(MM2_VERIFIED_AVX512)
void ksw_extd2_left_avx512(const ksw_extd2_tile_args_t *args);
void ksw_extd2_hmax_avx512(int32_t *H, const int8_t *v8, int32_t st0,
                           int32_t en16, int32_t *max_H_io, int32_t *max_t_io);
void mg_lchain_dp_score16_avx512(const mm_lchain_score16_args_t *args,
                                 int32_t *out_sc);
#endif

/* -------------------------------------------------------------------------- *
 * 3. Runtime CPU Feature Detection (extends ksw2_dispatch.c SIMD flags)      *
 * -------------------------------------------------------------------------- */

#define MM2_SIMD_AVX512F   0x100
#define MM2_SIMD_AVX512DQ  0x200
#define MM2_SIMD_AVX512BW  0x400
#define MM2_SIMD_AVX512VL  0x800
#define MM2_SIMD_VERIFIED_MASK (MM2_SIMD_AVX512F | MM2_SIMD_AVX512DQ | MM2_SIMD_AVX512BW | MM2_SIMD_AVX512VL)

static inline int mm2_has_verified_avx512(void)
{
#if defined(__x86_64__) && defined(MM2_VERIFIED_AVX512)
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    /* Check OSXSAVE (CPUID.1:ECX[27]) and ZMM state enabled in XCR0[7:5] + XCR0[2:1] */
    __asm__ volatile("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(1), "c"(0));
    if (!((ecx >> 27) & 1u)) return 0;
    uint32_t xcr0_lo = 0, xcr0_hi = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0xE6u) != 0xE6u) return 0; /* SSE + AVX + opmask + ZMM_Hi256 + Hi16_ZMM */
    /* Check CPUID.(EAX=7, ECX=0):EBX for AVX512F (16), AVX512DQ (17), AVX512BW (30), AVX512VL (31) */
    __asm__ volatile("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(7), "c"(0));
    const uint32_t need = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
    return (ebx & need) == need;
#else
    return 0;
#endif
}

/* -------------------------------------------------------------------------- *
 * 4. Drop-In Dispatch Hooks (x86-64 AVX-512 -> AArch64 NEON/SVE2 -> Stock)   *
 * -------------------------------------------------------------------------- */

static inline int mm2_dispatch_ksw_extd2_left(const ksw_extd2_tile_args_t *args)
{
#if defined(__x86_64__) && defined(MM2_VERIFIED_AVX512)
    if (mm2_has_verified_avx512()) {
        ksw_extd2_left_avx512(args);
        return 1;
    }
#endif
    (void)args;
    return 0; /* Caller falls back to stock ksw_extd2_sse41 / ksw_extd2_neon */
}

static inline int mm2_dispatch_lchain_score16(const mm_lchain_score16_args_t *args,
                                              int32_t out_sc[16])
{
#if defined(__x86_64__) && defined(MM2_VERIFIED_AVX512)
    if (mm2_has_verified_avx512()) {
        mg_lchain_dp_score16_avx512(args, out_sc);
        return 1;
    }
#endif
    (void)args;
    (void)out_sc;
    return 0; /* Caller falls back to stock scalar comput_sc loop */
}

#ifdef __cplusplus
}
#endif

#endif /* MM2_VERIFIED_KERNELS_H */
