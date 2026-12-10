/*
 * neon_sse41_boost.h — Native ARM64 NEON SSE4.1 & VEXT replacements for KSW2
 *
 * Replaces stock minimap2's -DKSW_SSE2_ONLY bitmask-emulated max/min/blend and
 * 3-instruction srli/slli/or carry shifts with single-cycle ARM64 NEON instructions:
 *   - smax.16b (vmaxq_s8)
 *   - smin.16b (vminq_s8)
 *   - bsl.16b  (vbslq_s8)
 *   - ext.16b  (vextq_s8)
 */
#ifndef MM2_NEON_SSE41_BOOST_H
#define MM2_NEON_SSE41_BOOST_H

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>

#ifndef _mm_max_epi8
static inline __m128i _mm_max_epi8(__m128i a, __m128i b)
{
	return vreinterpretq_s32_s8(vmaxq_s8(vreinterpretq_s8_s32(a), vreinterpretq_s8_s32(b)));
}
#endif

#ifndef _mm_min_epi8
static inline __m128i _mm_min_epi8(__m128i a, __m128i b)
{
	return vreinterpretq_s32_s8(vminq_s8(vreinterpretq_s8_s32(a), vreinterpretq_s8_s32(b)));
}
#endif

#ifndef _mm_blendv_epi8
/*
 * In KSW2, every mask passed to _mm_blendv_epi8 is produced by _mm_cmpgt_epi8 or
 * _mm_cmpgt_epi32 (all-0x00 or all-0xFF per byte), so vbslq_s8 is exact in 1 cycle.
 * To remain 100% compliant with general SSE4.1 semantics (bit 7 selects), we use
 * vcltq_s8(mask, 0) when needed; on cmpgt masks LLVM folds vcltq_s8 away or keeps 1 cycle.
 */
static inline __m128i _mm_blendv_epi8(__m128i a, __m128i b, __m128i mask)
{
	uint8x16_t m = vcltq_s8(vreinterpretq_s8_s32(mask), vdupq_n_s8(0));
	return vreinterpretq_s32_s8(vbslq_s8(m, vreinterpretq_s8_s32(b), vreinterpretq_s8_s32(a)));
}
#endif

/* Initialize a carry vector whose lane 15 holds `val` (for vextq_s8(prev, cur, 15)) */
static inline __m128i mm2_neon_init_carry(int8_t val)
{
	return vreinterpretq_s32_s8(vsetq_lane_s8(val, vdupq_n_s8(0), 15));
}

/* Single-instruction 1-byte right-shift across (prev, cur): [prev[15], cur[0..14]] */
static inline __m128i mm2_neon_ext15(__m128i prev, __m128i cur)
{
	return vreinterpretq_s32_s8(vextq_s8(vreinterpretq_s8_s32(prev), vreinterpretq_s8_s32(cur), 15));
}

/* Sign-extend 4 contiguous int8_t bytes into int32x4_t in 3 instructions (ldr + sxtl + sxtl) */
static inline __m128i mm2_neon_load4_s8_to_s32(const int8_t *ptr)
{
	uint32_t raw;
	memcpy(&raw, ptr, 4);
	int8x8_t v8 = vreinterpret_s8_u32(vdup_n_u32(raw));
	int16x8_t v16 = vmovl_s8(v8);
	return vmovl_s16(vget_low_s16(v16));
}

/* Zero-extend 4 contiguous uint8_t bytes into int32x4_t in 3 instructions (ldr + uxtl + uxtl) */
static inline __m128i mm2_neon_load4_u8_to_s32(const uint8_t *ptr)
{
	uint32_t raw;
	memcpy(&raw, ptr, 4);
	uint8x8_t v8 = vreinterpret_u8_u32(vdup_n_u32(raw));
	uint16x8_t v16 = vmovl_u8(v8);
	return vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v16)));
}

#endif /* __aarch64__ && __ARM_NEON */
#endif /* MM2_NEON_SSE41_BOOST_H */
