/*
 * ksw2_extd2_neon_pad2x.c — 1-byte left-padded double-buffered 2x-unrolled NEON ksw_extd2
 *
 * Plan B high-performance ARM64 NEON kernel (realizing the 1-byte left-padded unaligned-load
 * carry-chain elimination proved in verified_fast/lean/IsaMachineCodeEquiv.lean):
 *   1. Double-buffers v, x, x2 with 64-byte left/right padding so every chunk t >= st+16
 *      loads x_cur[t-1..t+14], v_cur[t-1..t+14], x2_cur[t-1..t+14] directly via vld1q_s8,
 *      completely eliminating all vextq_s8 instructions and loop-carried register dependencies.
 *   2. Uses aligned vld1q_s8 + vextq_s8 ONLY on the first chunk (t == st) to avoid any
 *      1-byte-store -> 16-byte-load store-to-load forwarding (STLF) hazard.
 *   3. 2x unrolls the main inner loop (32 bytes / iteration) to saturate all 4 NEON pipes on
 *      Apple M5 Pro P-cores, and uses vmaxq_s8(a, zero_) in parallel with vcgtq_s8(a, zero_).
 *   4. Guarantees 0-byte SAM diff against stock minimap2 across all modes (score-only,
 *      left-aligned CIGAR, right-aligned CIGAR, exact H[] max, approx max).
 */

#include <string.h>
#include <stdint.h>
#include <assert.h>
#include "ksw2.h"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>

static inline int8x16_t neon_init_carry(int8_t val)
{
	return vsetq_lane_s8(val, vdupq_n_s8(0), 15);
}

static inline int32x4_t neon_load4_s8_to_s32(const int8_t *ptr)
{
	uint32_t raw;
	memcpy(&raw, ptr, 4);
	int8x8_t v8 = vreinterpret_s8_u32(vdup_n_u32(raw));
	int16x8_t v16 = vmovl_s8(v8);
	return vmovl_s16(vget_low_s16(v16));
}

#define NEON_DP_SCORE_BODY(OFF, Z, XT1, VT1, X2T1, UT) do { \
	int8x16_t z    = (Z); \
	int8x16_t xt1  = (XT1); \
	int8x16_t vt1  = (VT1); \
	int8x16_t x2t1 = (X2T1); \
	int8x16_t ut   = (UT); \
	int8x16_t a  = vaddq_s8(xt1, vt1); \
	int8x16_t b  = vaddq_s8(vld1q_s8(y + (OFF)), ut); \
	int8x16_t a2 = vaddq_s8(x2t1, vt1); \
	int8x16_t b2 = vaddq_s8(vld1q_s8(y2 + (OFF)), ut); \
	z = vmaxq_s8(z, a); \
	z = vmaxq_s8(z, b); \
	z = vmaxq_s8(z, a2); \
	z = vmaxq_s8(z, b2); \
	z = vminq_s8(z, sc_mch_); \
	vst1q_s8(u + (OFF),      vsubq_s8(z, vt1)); \
	vst1q_s8(v_next + (OFF), vsubq_s8(z, ut)); \
	int8x16_t tmp = vsubq_s8(z, q_); \
	a = vsubq_s8(a, tmp); \
	b = vsubq_s8(b, tmp); \
	tmp = vsubq_s8(z, q2_); \
	a2 = vsubq_s8(a2, tmp); \
	b2 = vsubq_s8(b2, tmp); \
	vst1q_s8(x_next + (OFF),  vsubq_s8(vmaxq_s8(a,  zero_), qe_)); \
	vst1q_s8(y + (OFF),       vsubq_s8(vmaxq_s8(b,  zero_), qe_)); \
	vst1q_s8(x2_next + (OFF), vsubq_s8(vmaxq_s8(a2, zero_), qe2_)); \
	vst1q_s8(y2 + (OFF),      vsubq_s8(vmaxq_s8(b2, zero_), qe2_)); \
} while (0)

#define NEON_DP_LEFT_BODY(OFF, Z, XT1, VT1, X2T1, UT) do { \
	int8x16_t z    = (Z); \
	int8x16_t xt1  = (XT1); \
	int8x16_t vt1  = (VT1); \
	int8x16_t x2t1 = (X2T1); \
	int8x16_t ut   = (UT); \
	int8x16_t a  = vaddq_s8(xt1, vt1); \
	int8x16_t b  = vaddq_s8(vld1q_s8(y + (OFF)), ut); \
	int8x16_t a2 = vaddq_s8(x2t1, vt1); \
	int8x16_t b2 = vaddq_s8(vld1q_s8(y2 + (OFF)), ut); \
	int8x16_t d  = vandq_s8(vreinterpretq_s8_u8(vcgtq_s8(a, z)), c1_); \
	z = vmaxq_s8(z, a); \
	d = vbslq_s8(vcgtq_s8(b, z), c2_, d); \
	z = vmaxq_s8(z, b); \
	d = vbslq_s8(vcgtq_s8(a2, z), c3_, d); \
	z = vmaxq_s8(z, a2); \
	d = vbslq_s8(vcgtq_s8(b2, z), c4_, d); \
	z = vmaxq_s8(z, b2); \
	z = vminq_s8(z, sc_mch_); \
	vst1q_s8(u + (OFF),      vsubq_s8(z, vt1)); \
	vst1q_s8(v_next + (OFF), vsubq_s8(z, ut)); \
	int8x16_t tmp = vsubq_s8(z, q_); \
	a = vsubq_s8(a, tmp); \
	b = vsubq_s8(b, tmp); \
	tmp = vsubq_s8(z, q2_); \
	a2 = vsubq_s8(a2, tmp); \
	b2 = vsubq_s8(b2, tmp); \
	uint8x16_t c; \
	c = vcgtq_s8(a, zero_); \
	vst1q_s8(x_next + (OFF),  vsubq_s8(vmaxq_s8(a,  zero_), qe_)); \
	d = vorrq_s8(d, vandq_s8(vreinterpretq_s8_u8(c), c08_)); \
	c = vcgtq_s8(b, zero_); \
	vst1q_s8(y + (OFF),       vsubq_s8(vmaxq_s8(b,  zero_), qe_)); \
	d = vorrq_s8(d, vandq_s8(vreinterpretq_s8_u8(c), c10_)); \
	c = vcgtq_s8(a2, zero_); \
	vst1q_s8(x2_next + (OFF), vsubq_s8(vmaxq_s8(a2, zero_), qe2_)); \
	d = vorrq_s8(d, vandq_s8(vreinterpretq_s8_u8(c), c20_)); \
	c = vcgtq_s8(b2, zero_); \
	vst1q_s8(y2 + (OFF),      vsubq_s8(vmaxq_s8(b2, zero_), qe2_)); \
	d = vorrq_s8(d, vandq_s8(vreinterpretq_s8_u8(c), c40_)); \
	vst1q_s8(pr + (OFF), d); \
} while (0)

#define NEON_DP_RIGHT_BODY(OFF, Z, XT1, VT1, X2T1, UT) do { \
	int8x16_t z    = (Z); \
	int8x16_t xt1  = (XT1); \
	int8x16_t vt1  = (VT1); \
	int8x16_t x2t1 = (X2T1); \
	int8x16_t ut   = (UT); \
	int8x16_t a  = vaddq_s8(xt1, vt1); \
	int8x16_t b  = vaddq_s8(vld1q_s8(y + (OFF)), ut); \
	int8x16_t a2 = vaddq_s8(x2t1, vt1); \
	int8x16_t b2 = vaddq_s8(vld1q_s8(y2 + (OFF)), ut); \
	int8x16_t d  = vbicq_s8(c1_, vreinterpretq_s8_u8(vcgtq_s8(z, a))); \
	z = vmaxq_s8(z, a); \
	d = vbslq_s8(vcgtq_s8(z, b), d, c2_); \
	z = vmaxq_s8(z, b); \
	d = vbslq_s8(vcgtq_s8(z, a2), d, c3_); \
	z = vmaxq_s8(z, a2); \
	d = vbslq_s8(vcgtq_s8(z, b2), d, c4_); \
	z = vmaxq_s8(z, b2); \
	z = vminq_s8(z, sc_mch_); \
	vst1q_s8(u + (OFF),      vsubq_s8(z, vt1)); \
	vst1q_s8(v_next + (OFF), vsubq_s8(z, ut)); \
	int8x16_t tmp = vsubq_s8(z, q_); \
	a = vsubq_s8(a, tmp); \
	b = vsubq_s8(b, tmp); \
	tmp = vsubq_s8(z, q2_); \
	a2 = vsubq_s8(a2, tmp); \
	b2 = vsubq_s8(b2, tmp); \
	uint8x16_t c; \
	c = vcgeq_s8(a, zero_); \
	vst1q_s8(x_next + (OFF),  vsubq_s8(vmaxq_s8(a,  zero_), qe_)); \
	d = vorrq_s8(d, vandq_s8(vreinterpretq_s8_u8(c), c08_)); \
	c = vcgeq_s8(b, zero_); \
	vst1q_s8(y + (OFF),       vsubq_s8(vmaxq_s8(b,  zero_), qe_)); \
	d = vorrq_s8(d, vandq_s8(vreinterpretq_s8_u8(c), c10_)); \
	c = vcgeq_s8(a2, zero_); \
	vst1q_s8(x2_next + (OFF), vsubq_s8(vmaxq_s8(a2, zero_), qe2_)); \
	d = vorrq_s8(d, vandq_s8(vreinterpretq_s8_u8(c), c20_)); \
	c = vcgeq_s8(b2, zero_); \
	vst1q_s8(y2 + (OFF),      vsubq_s8(vmaxq_s8(b2, zero_), qe2_)); \
	d = vorrq_s8(d, vandq_s8(vreinterpretq_s8_u8(c), c40_)); \
	vst1q_s8(pr + (OFF), d); \
} while (0)

static void ksw_extd2_neon_pad2x_core(
	int qlen, int tlen, int8_t m, const int8_t *mat,
	int8_t q, int8_t e, int8_t q2, int8_t e2,
	int wl, int wr, int zdrop, int flag,
	int long_thres, int long_diff, int n_col_bytes,
	int8_t * restrict u,
	int8_t * restrict v_cur, int8_t * restrict v_next,
	int8_t * restrict x_cur, int8_t * restrict x_next,
	int8_t * restrict y,
	int8_t * restrict x2_cur, int8_t * restrict x2_next,
	int8_t * restrict y2,
	int8_t * restrict s,
	const uint8_t * restrict sf,
	const uint8_t * restrict qr,
	int32_t * restrict H,
	int8_t * restrict p,
	int * restrict off,
	int * restrict off_end,
	ksw_extz_t *ez)
{
	int r, t, qe = q + e, last_st, last_en;
	int with_cigar = !(flag & KSW_EZ_SCORE_ONLY), approx_max = !!(flag & KSW_EZ_APPROX_MAX);
	int32_t H0 = 0, last_H0_t = 0;

	const int8x16_t zero_   = vdupq_n_s8(0);
	const int8x16_t q_      = vdupq_n_s8(q);
	const int8x16_t q2_     = vdupq_n_s8(q2);
	const int8x16_t qe_     = vdupq_n_s8((int8_t)(q + e));
	const int8x16_t qe2_    = vdupq_n_s8((int8_t)(q2 + e2));
	const int8x16_t sc_mch_ = vdupq_n_s8(mat[0]);
	const int8x16_t sc_mis_ = vdupq_n_s8(mat[1]);
	const int8x16_t sc_N_   = vdupq_n_s8(mat[m * m - 1] == 0 ? (int8_t)(-e2) : mat[m * m - 1]);
	const int8x16_t m1_     = vdupq_n_s8((int8_t)(m - 1));
	const int8x16_t c1_     = vdupq_n_s8(1);
	const int8x16_t c2_     = vdupq_n_s8(2);
	const int8x16_t c3_     = vdupq_n_s8(3);
	const int8x16_t c4_     = vdupq_n_s8(4);
	const int8x16_t c08_    = vdupq_n_s8(0x08);
	const int8x16_t c10_    = vdupq_n_s8(0x10);
	const int8x16_t c20_    = vdupq_n_s8(0x20);
	const int8x16_t c40_    = vdupq_n_s8(0x40);

	for (r = 0, last_st = last_en = -1; r < qlen + tlen - 1; ++r) {
		int st = 0, en = tlen - 1, st0, en0;
		int8_t x1, x21, v1;
		const uint8_t *qrr = qr + (qlen - 1 - r);

		if (st < r - qlen + 1) st = r - qlen + 1;
		if (en > r) en = r;
		if (st < (r - wr + 1) >> 1) st = (r - wr + 1) >> 1;
		if (en > (r + wl) >> 1) en = (r + wl) >> 1;
		if (st > en) {
			ez->zdropped = 1;
			break;
		}
		st0 = st;
		en0 = en;
		st = (st / 16) * 16;
		en = ((en + 16) / 16) * 16 - 1;

		if (st > 0) {
			if (st - 1 >= last_st && st - 1 <= last_en) {
				x1 = x_cur[st - 1];
				x21 = x2_cur[st - 1];
				v1 = v_cur[st - 1];
			} else {
				x1 = (int8_t)(-q - e);
				x21 = (int8_t)(-q2 - e2);
				v1 = (int8_t)(-q - e);
			}
		} else {
			x1 = (int8_t)(-q - e);
			x21 = (int8_t)(-q2 - e2);
			v1 = (int8_t)(r == 0 ? -q - e : r < long_thres ? -e : r == long_thres ? long_diff : -e2);
		}
		if (en >= r) {
			y[r] = (int8_t)(-q - e);
			y2[r] = (int8_t)(-q2 - e2);
			u[r] = (int8_t)(r == 0 ? -q - e : r < long_thres ? -e : r == long_thres ? long_diff : -e2);
		}

		/* Loop fission: 2x-unrolled NEON score fill */
		if (!(flag & KSW_EZ_GENERIC_SC)) {
			t = st0;
			for (; t + 16 <= en0; t += 32) {
				int8x16_t sq0 = vld1q_s8((const int8_t *)&sf[t]);
				int8x16_t st0v = vld1q_s8((const int8_t *)&qrr[t]);
				int8x16_t sq1 = vld1q_s8((const int8_t *)&sf[t + 16]);
				int8x16_t st1v = vld1q_s8((const int8_t *)&qrr[t + 16]);
				uint8x16_t m0 = vorrq_u8(vceqq_s8(sq0, m1_), vceqq_s8(st0v, m1_));
				uint8x16_t m1 = vorrq_u8(vceqq_s8(sq1, m1_), vceqq_s8(st1v, m1_));
				int8x16_t r0 = vbslq_s8(m0, sc_N_, vbslq_s8(vceqq_s8(sq0, st0v), sc_mch_, sc_mis_));
				int8x16_t r1 = vbslq_s8(m1, sc_N_, vbslq_s8(vceqq_s8(sq1, st1v), sc_mch_, sc_mis_));
				vst1q_s8(&s[t], r0);
				vst1q_s8(&s[t + 16], r1);
			}
			for (; t <= en0; t += 16) {
				int8x16_t sq0 = vld1q_s8((const int8_t *)&sf[t]);
				int8x16_t st0v = vld1q_s8((const int8_t *)&qrr[t]);
				uint8x16_t m0 = vorrq_u8(vceqq_s8(sq0, m1_), vceqq_s8(st0v, m1_));
				int8x16_t r0 = vbslq_s8(m0, sc_N_, vbslq_s8(vceqq_s8(sq0, st0v), sc_mch_, sc_mis_));
				vst1q_s8(&s[t], r0);
			}
		} else {
			for (t = st0; t <= en0; ++t)
				s[t] = mat[sf[t] * m + qrr[t]];
		}

		/* Core DP loop: first chunk via vextq_s8 (0 STLF), rest via 2x-unrolled left-padded vld1q_s8 */
		int8x16_t xt1_first  = vextq_s8(neon_init_carry(x1),  vld1q_s8(x_cur + st),  15);
		int8x16_t vt1_first  = vextq_s8(neon_init_carry(v1),  vld1q_s8(v_cur + st),  15);
		int8x16_t x2t1_first = vextq_s8(neon_init_carry(x21), vld1q_s8(x2_cur + st), 15);

		if (!with_cigar) {
			NEON_DP_SCORE_BODY(st, vld1q_s8(s + st), xt1_first, vt1_first, x2t1_first, vld1q_s8(u + st));
			t = st + 16;
			for (; t + 31 <= en; t += 32) {
				NEON_DP_SCORE_BODY(t,      vld1q_s8(s + t),      vld1q_s8(x_cur + t - 1),  vld1q_s8(v_cur + t - 1),  vld1q_s8(x2_cur + t - 1),  vld1q_s8(u + t));
				NEON_DP_SCORE_BODY(t + 16, vld1q_s8(s + t + 16), vld1q_s8(x_cur + t + 15), vld1q_s8(v_cur + t + 15), vld1q_s8(x2_cur + t + 15), vld1q_s8(u + t + 16));
			}
			if (t <= en) {
				NEON_DP_SCORE_BODY(t, vld1q_s8(s + t), vld1q_s8(x_cur + t - 1), vld1q_s8(v_cur + t - 1), vld1q_s8(x2_cur + t - 1), vld1q_s8(u + t));
			}
		} else if (!(flag & KSW_EZ_RIGHT)) {
			int8_t *pr = p + (size_t)r * (size_t)n_col_bytes - st;
			off[r] = st;
			off_end[r] = en;
			NEON_DP_LEFT_BODY(st, vld1q_s8(s + st), xt1_first, vt1_first, x2t1_first, vld1q_s8(u + st));
			t = st + 16;
			for (; t + 31 <= en; t += 32) {
				NEON_DP_LEFT_BODY(t,      vld1q_s8(s + t),      vld1q_s8(x_cur + t - 1),  vld1q_s8(v_cur + t - 1),  vld1q_s8(x2_cur + t - 1),  vld1q_s8(u + t));
				NEON_DP_LEFT_BODY(t + 16, vld1q_s8(s + t + 16), vld1q_s8(x_cur + t + 15), vld1q_s8(v_cur + t + 15), vld1q_s8(x2_cur + t + 15), vld1q_s8(u + t + 16));
			}
			if (t <= en) {
				NEON_DP_LEFT_BODY(t, vld1q_s8(s + t), vld1q_s8(x_cur + t - 1), vld1q_s8(v_cur + t - 1), vld1q_s8(x2_cur + t - 1), vld1q_s8(u + t));
			}
		} else {
			int8_t *pr = p + (size_t)r * (size_t)n_col_bytes - st;
			off[r] = st;
			off_end[r] = en;
			NEON_DP_RIGHT_BODY(st, vld1q_s8(s + st), xt1_first, vt1_first, x2t1_first, vld1q_s8(u + st));
			t = st + 16;
			for (; t + 31 <= en; t += 32) {
				NEON_DP_RIGHT_BODY(t,      vld1q_s8(s + t),      vld1q_s8(x_cur + t - 1),  vld1q_s8(v_cur + t - 1),  vld1q_s8(x2_cur + t - 1),  vld1q_s8(u + t));
				NEON_DP_RIGHT_BODY(t + 16, vld1q_s8(s + t + 16), vld1q_s8(x_cur + t + 15), vld1q_s8(v_cur + t + 15), vld1q_s8(x2_cur + t + 15), vld1q_s8(u + t + 16));
			}
			if (t <= en) {
				NEON_DP_RIGHT_BODY(t, vld1q_s8(s + t), vld1q_s8(x_cur + t - 1), vld1q_s8(v_cur + t - 1), vld1q_s8(x2_cur + t - 1), vld1q_s8(u + t));
			}
		}

		/* Exact 32-bit H[] max loop (16-element NEON with stock-exact tie-breaking) */
		if (!approx_max) {
			int32_t max_H, max_t;
			if (r > 0) {
				max_H = H[en0] = en0 > 0 ? H[en0 - 1] + u[en0] : H[en0] + v_next[en0];
				max_t = en0;
				{
					int32_t en16 = st0 + ((en0 - st0) & ~15);
					int32x4_t mH0 = vdupq_n_s32(max_H), mT0 = vdupq_n_s32(-1);
					int32x4_t mH1 = vdupq_n_s32(max_H), mT1 = vdupq_n_s32(-1);
					int32x4_t mH2 = vdupq_n_s32(max_H), mT2 = vdupq_n_s32(-1);
					int32x4_t mH3 = vdupq_n_s32(max_H), mT3 = vdupq_n_s32(-1);
					const int32_t off0[4] = {0, 1, 2, 3};
					int32x4_t vt0 = vaddq_s32(vdupq_n_s32(st0), vld1q_s32(off0));
					int32x4_t vt1 = vaddq_s32(vt0, vdupq_n_s32(4));
					int32x4_t vt2 = vaddq_s32(vt0, vdupq_n_s32(8));
					int32x4_t vt3 = vaddq_s32(vt0, vdupq_n_s32(12));
					const int32x4_t v16_step = vdupq_n_s32(16);
					for (t = st0; t < en16; t += 16) {
						int8x16_t v16 = vld1q_s8(&v_next[t]);
						int16x8_t lo16 = vmovl_s8(vget_low_s8(v16));
						int16x8_t hi16 = vmovl_s8(vget_high_s8(v16));
						int32x4_t d0 = vmovl_s16(vget_low_s16(lo16));
						int32x4_t d1 = vmovl_s16(vget_high_s16(lo16));
						int32x4_t d2 = vmovl_s16(vget_low_s16(hi16));
						int32x4_t d3 = vmovl_s16(vget_high_s16(hi16));
						int32x4_t h0 = vaddq_s32(vld1q_s32(&H[t]),      d0);
						int32x4_t h1 = vaddq_s32(vld1q_s32(&H[t + 4]),  d1);
						int32x4_t h2 = vaddq_s32(vld1q_s32(&H[t + 8]),  d2);
						int32x4_t h3 = vaddq_s32(vld1q_s32(&H[t + 12]), d3);
						vst1q_s32(&H[t],      h0);
						vst1q_s32(&H[t + 4],  h1);
						vst1q_s32(&H[t + 8],  h2);
						vst1q_s32(&H[t + 12], h3);
						uint32x4_t c0 = vcgtq_s32(h0, mH0);
						uint32x4_t c1 = vcgtq_s32(h1, mH1);
						uint32x4_t c2 = vcgtq_s32(h2, mH2);
						uint32x4_t c3 = vcgtq_s32(h3, mH3);
						mH0 = vbslq_s32(c0, h0, mH0); mT0 = vbslq_s32(c0, vt0, mT0);
						mH1 = vbslq_s32(c1, h1, mH1); mT1 = vbslq_s32(c1, vt1, mT1);
						mH2 = vbslq_s32(c2, h2, mH2); mT2 = vbslq_s32(c2, vt2, mT2);
						mH3 = vbslq_s32(c3, h3, mH3); mT3 = vbslq_s32(c3, vt3, mT3);
						vt0 = vaddq_s32(vt0, v16_step);
						vt1 = vaddq_s32(vt1, v16_step);
						vt2 = vaddq_s32(vt2, v16_step);
						vt3 = vaddq_s32(vt3, v16_step);
					}
					{
						int32_t en1 = st0 + ((en0 - st0) & ~3);
						for (; t < en1; t += 4) {
							int32x4_t d0 = neon_load4_s8_to_s32(&v_next[t]);
							int32x4_t h0 = vaddq_s32(vld1q_s32(&H[t]), d0);
							vst1q_s32(&H[t], h0);
							uint32x4_t c0 = vcgtq_s32(h0, mH0);
							int32x4_t vt = vaddq_s32(vdupq_n_s32(t), vld1q_s32(off0));
							mH0 = vbslq_s32(c0, h0, mH0);
							mT0 = vbslq_s32(c0, vt, mT0);
						}
					}
					{
						uint32x4_t g01 = vorrq_u32(vcgtq_s32(mH1, mH0), vandq_u32(vceqq_s32(mH1, mH0), vcltq_s32(mT1, mT0)));
						g01 = vandq_u32(g01, vcgeq_s32(mT1, vdupq_n_s32(0)));
						mH0 = vbslq_s32(g01, mH1, mH0); mT0 = vbslq_s32(g01, mT1, mT0);

						uint32x4_t g23 = vorrq_u32(vcgtq_s32(mH3, mH2), vandq_u32(vceqq_s32(mH3, mH2), vcltq_s32(mT3, mT2)));
						g23 = vandq_u32(g23, vcgeq_s32(mT3, vdupq_n_s32(0)));
						mH2 = vbslq_s32(g23, mH3, mH2); mT2 = vbslq_s32(g23, mT3, mT2);

						uint32x4_t g02 = vorrq_u32(vcgtq_s32(mH2, mH0), vandq_u32(vceqq_s32(mH2, mH0), vcltq_s32(mT2, mT0)));
						g02 = vandq_u32(g02, vcgeq_s32(mT2, vdupq_n_s32(0)));
						mH0 = vbslq_s32(g02, mH2, mH0); mT0 = vbslq_s32(g02, mT2, mT0);

						int32_t HH[4], TT[4], i;
						vst1q_s32(HH, mH0);
						vst1q_s32(TT, mT0);
						for (i = 0; i < 4; ++i)
							if (max_H < HH[i]) max_H = HH[i], max_t = TT[i];
					}
					for (; t < en0; ++t) {
						H[t] += (int32_t)v_next[t];
						if (H[t] > max_H) max_H = H[t], max_t = t;
					}
				}
			} else {
				H[0] = v_next[0] - qe;
				max_H = H[0];
				max_t = 0;
			}
			if (en0 == tlen - 1 && H[en0] > ez->mte)
				ez->mte = H[en0], ez->mte_q = r - en0;
			if (r - st0 == qlen - 1 && H[st0] > ez->mqe)
				ez->mqe = H[st0], ez->mqe_t = st0;
			if (ksw_apply_zdrop(ez, 1, max_H, r, max_t, zdrop, e2)) break;
			if (r == qlen + tlen - 2 && en0 == tlen - 1)
				ez->score = H[tlen - 1];
		} else {
			if (r > 0) {
				if (last_H0_t >= st0 && last_H0_t <= en0 && last_H0_t + 1 >= st0 && last_H0_t + 1 <= en0) {
					int32_t d0 = v_next[last_H0_t];
					int32_t d1 = u[last_H0_t + 1];
					if (d0 > d1) H0 += d0;
					else H0 += d1, ++last_H0_t;
				} else if (last_H0_t >= st0 && last_H0_t <= en0) {
					H0 += v_next[last_H0_t];
				} else {
					++last_H0_t;
					H0 += u[last_H0_t];
				}
			} else {
				H0 = v_next[0] - qe;
				last_H0_t = 0;
			}
			if ((flag & KSW_EZ_APPROX_DROP) && ksw_apply_zdrop(ez, 1, H0, r, last_H0_t, zdrop, e2)) break;
			if (r == qlen + tlen - 2 && en0 == tlen - 1)
				ez->score = H0;
		}

		int8_t *tmp_p;
		tmp_p = v_cur;  v_cur  = v_next;  v_next  = tmp_p;
		tmp_p = x_cur;  x_cur  = x_next;  x_next  = tmp_p;
		tmp_p = x2_cur; x2_cur = x2_next; x2_next = tmp_p;
		last_st = st;
		last_en = en;
	}
}

void ksw_extd2_neon_pad2x(void *km, int qlen, const uint8_t *query, int tlen, const uint8_t *target, int8_t m, const int8_t *mat,
                          int8_t q, int8_t e, int8_t q2, int8_t e2, int w, int zdrop, int end_bonus, int flag, ksw_extz_t *ez)
{
	int t, n_col_, *off = 0, *off_end = 0, wl, wr, max_sc, min_sc, long_thres, long_diff;
	int with_cigar = !(flag & KSW_EZ_SCORE_ONLY), approx_max = !!(flag & KSW_EZ_APPROX_MAX);
	int32_t *H = 0;
	uint8_t *mem, *mem2 = 0, *sf, *qr;
	int8_t *u, *v_cur, *v_next, *x_cur, *x_next, *y, *x2_cur, *x2_next, *y2, *s, *p = 0;

	ksw_reset_extz(ez);
	if (m <= 1 || qlen <= 0 || tlen <= 0) return;

	if (q2 + e2 < q + e) t = q, q = q2, q2 = t, t = e, e = e2, e2 = t;

	if (w < 0) w = tlen > qlen ? tlen : qlen;
	wl = wr = w;
	n_col_ = qlen < tlen ? qlen : tlen;
	n_col_ = ((n_col_ < w + 1 ? n_col_ : w + 1) + 15) / 16 + 1;
	for (t = 1, max_sc = mat[0], min_sc = mat[1]; t < m * m; ++t) {
		max_sc = max_sc > mat[t] ? max_sc : mat[t];
		min_sc = min_sc < mat[t] ? min_sc : mat[t];
	}
	if (-min_sc > 2 * (q + e)) return;

	long_thres = e != e2 ? (q2 - q) / (e - e2) - 1 : 0;
	if (q2 + e2 + long_thres * e2 > q + e + long_thres * e)
		++long_thres;
	long_diff = long_thres * (e - e2) - (q2 - q) - e2;

	size_t t_stride = (size_t)(((tlen + 63) & ~63) + 128);
	if ((t_stride & 4095) == 0) t_stride += 64;
	size_t q_stride = (size_t)(((qlen + 63) & ~63) + 128);
	mem = (uint8_t *)kcalloc(km, t_stride * 11 + q_stride + 64, 1);
	uint8_t *base = (uint8_t *)(((size_t)mem + 63) & ~(size_t)63);
	u       = (int8_t *)(base + 0 * t_stride + 64);
	v_cur   = (int8_t *)(base + 1 * t_stride + 64);
	v_next  = (int8_t *)(base + 2 * t_stride + 64);
	x_cur   = (int8_t *)(base + 3 * t_stride + 64);
	x_next  = (int8_t *)(base + 4 * t_stride + 64);
	y       = (int8_t *)(base + 5 * t_stride + 64);
	x2_cur  = (int8_t *)(base + 6 * t_stride + 64);
	x2_next = (int8_t *)(base + 7 * t_stride + 64);
	y2      = (int8_t *)(base + 8 * t_stride + 64);
	s       = (int8_t *)(base + 9 * t_stride + 64);
	sf      = base + 10 * t_stride + 64;
	qr      = base + 11 * t_stride + 64;

	size_t init_len = t_stride - 64;
	memset(u,       -q  - e,  init_len);
	memset(v_cur,   -q  - e,  init_len);
	memset(v_next,  -q  - e,  init_len);
	memset(x_cur,   -q  - e,  init_len);
	memset(x_next,  -q  - e,  init_len);
	memset(y,       -q  - e,  init_len);
	memset(x2_cur,  -q2 - e2, init_len);
	memset(x2_next, -q2 - e2, init_len);
	memset(y2,      -q2 - e2, init_len);

	if (!approx_max) {
		int tlen16 = ((tlen + 15) / 16) * 16;
		H = (int32_t *)kmalloc(km, (size_t)tlen16 * sizeof(int32_t));
		for (t = 0; t < tlen16; ++t) H[t] = KSW_NEG_INF;
	}
	if (with_cigar) {
		mem2 = (uint8_t *)kmalloc(km, ((size_t)(qlen + tlen - 1) * (size_t)n_col_ + 1) * 16);
		p = (int8_t *)(((size_t)mem2 + 15) >> 4 << 4);
		off = (int *)kmalloc(km, (size_t)(qlen + tlen - 1) * sizeof(int) * 2);
		off_end = off + qlen + tlen - 1;
	}

	for (t = 0; t < qlen; ++t) qr[t] = query[qlen - 1 - t];
	memcpy(sf, target, (size_t)tlen);

	ksw_extd2_neon_pad2x_core(
		qlen, tlen, m, mat, q, e, q2, e2, wl, wr, zdrop, flag,
		long_thres, long_diff, n_col_ * 16,
		u, v_cur, v_next, x_cur, x_next, y, x2_cur, x2_next, y2, s, sf, qr,
		H, p, off, off_end, ez);

	kfree(km, mem);
	if (!approx_max) kfree(km, H);
	if (with_cigar) {
		int rev_cigar = !!(flag & KSW_EZ_REV_CIGAR);
		if (!ez->zdropped && !(flag & KSW_EZ_EXTZ_ONLY)) {
			ksw_backtrack(km, 1, rev_cigar, 0, (uint8_t *)p, off, off_end, n_col_ * 16, tlen - 1, qlen - 1, &ez->m_cigar, &ez->n_cigar, &ez->cigar);
		} else if (!ez->zdropped && (flag & KSW_EZ_EXTZ_ONLY) && ez->mqe + end_bonus > (int)ez->max) {
			ez->reach_end = 1;
			ksw_backtrack(km, 1, rev_cigar, 0, (uint8_t *)p, off, off_end, n_col_ * 16, ez->mqe_t, qlen - 1, &ez->m_cigar, &ez->n_cigar, &ez->cigar);
		} else if (ez->max_t >= 0 && ez->max_q >= 0) {
			ksw_backtrack(km, 1, rev_cigar, 0, (uint8_t *)p, off, off_end, n_col_ * 16, ez->max_t, ez->max_q, &ez->m_cigar, &ez->n_cigar, &ez->cigar);
		}
		kfree(km, mem2);
		kfree(km, off);
	}
}
#endif /* __aarch64__ && __ARM_NEON */
