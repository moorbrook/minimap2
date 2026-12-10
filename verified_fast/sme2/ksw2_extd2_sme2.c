/*
 * ksw2_extd2_sme2.c — 512-bit Streaming SVE2 (FEAT_SME2) ksw_extd2 kernel for Apple Silicon
 *
 * Exploits Apple M5 Pro's FEAT_SME2 (64-byte / 512-bit Z-registers, svcntb() == 64)
 * with:
 *   1. Single-entry __arm_locally_streaming outer anti-diagonal loop (1 smstart/smstop
 *      per alignment, ~9 ns overhead).
 *   2. 1-byte left-padded double-buffered v/x/x2 arrays eliminating loop-carried
 *      svext/shift dependency chains.
 *   3. Exact stock KSW2 [st..en] active window (16-byte rounded) with zero-cost SVE
 *      predication (svwhilelt_b8) on the final partial chunk -> guaranteed 0-byte SAM diff.
 *   4. 64-wide score-filling loop and 16-wide svint32_t H[] exact-max loop using
 *      single-instruction svld1sb_s32 sign-extending loads and stock-exact tie-breaking.
 */

#include <string.h>
#include <stdint.h>
#include <assert.h>
#include "ksw2.h"

#if defined(__aarch64__) && defined(MM2_SME2)
#include <arm_sme.h>

static inline int ksw_apply_zdrop_sme2(ksw_extz_t *ez, int32_t H, int r, int t, int zdrop, int8_t e) __arm_streaming_compatible
{
	if (H > (int32_t)ez->max) {
		ez->max = H;
		ez->max_t = t;
		ez->max_q = r - t;
	} else if (t >= ez->max_t && r - t >= ez->max_q) {
		int tl = t - ez->max_t, ql = (r - t) - ez->max_q, l;
		l = tl > ql ? tl - ql : ql - tl;
		if (zdrop >= 0 && (int32_t)ez->max - H > zdrop + l * e) {
			ez->zdropped = 1;
			return 1;
		}
	}
	return 0;
}

__arm_locally_streaming
static void ksw_extd2_sme2_core(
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
	const int vl = (int)svcntb();
	const int vl32 = (int)svcntw();
	const svbool_t ptrue8 = svptrue_b8();
	const svbool_t ptrue32 = svptrue_b32();

	const int with_cigar = !(flag & KSW_EZ_SCORE_ONLY);
	const int approx_max = !!(flag & KSW_EZ_APPROX_MAX);
	const int qe = q + e;

	const svint8_t zero_   = svdup_s8(0);
	const svint8_t q_      = svdup_s8(q);
	const svint8_t q2_     = svdup_s8(q2);
	const svint8_t qe_     = svdup_s8((int8_t)(q + e));
	const svint8_t qe2_    = svdup_s8((int8_t)(q2 + e2));
	const svint8_t sc_mch_ = svdup_s8(mat[0]);
	const svint8_t sc_mis_ = svdup_s8(mat[1]);
	const svint8_t sc_N_   = svdup_s8(mat[m * m - 1] == 0 ? (int8_t)(-e2) : mat[m * m - 1]);
	const svint8_t m1_     = svdup_s8((int8_t)(m - 1));

	const svint8_t c1_  = svdup_s8(1);
	const svint8_t c2_  = svdup_s8(2);
	const svint8_t c3_  = svdup_s8(3);
	const svint8_t c4_  = svdup_s8(4);
	const svint8_t c08_ = svdup_s8(0x08);
	const svint8_t c10_ = svdup_s8(0x10);
	const svint8_t c20_ = svdup_s8(0x20);
	const svint8_t c40_ = svdup_s8(0x40);

	int32_t H0 = 0;
	int last_H0_t = 0;
	int last_st = -1, last_en = -1;

	for (int r = 0; r < qlen + tlen - 1; ++r) {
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
		/* Exact stock KSW2 16-byte active window */
		st = (st / 16) * 16;
		en = ((en + 16) / 16) * 16 - 1;

		/* Left boundary conditions */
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
		x_cur[st - 1] = x1;
		x2_cur[st - 1] = x21;
		v_cur[st - 1] = v1;

		if (en >= r) {
			y[r] = (int8_t)(-q - e);
			y2[r] = (int8_t)(-q2 - e2);
			u[r] = (int8_t)(r == 0 ? -q - e : r < long_thres ? -e : r == long_thres ? long_diff : -e2);
		}

		/* Loop fission: 64-wide score filling matching exact stock [st0 .. s_end) */
		if (!(flag & KSW_EZ_GENERIC_SC)) {
			int s_end = st0 + (((en0 - st0) >> 4) + 1) * 16;
			int t = st0;
			for (; t + vl <= s_end; t += vl) {
				svint8_t sq  = svld1_s8(ptrue8, (const int8_t *)&sf[t]);
				svint8_t stv = svld1_s8(ptrue8, (const int8_t *)&qrr[t]);
				svbool_t mask = svorr_b_z(ptrue8, svcmpeq_s8(ptrue8, sq, m1_), svcmpeq_s8(ptrue8, stv, m1_));
				svbool_t eq   = svcmpeq_s8(ptrue8, sq, stv);
				svint8_t tmp  = svsel_s8(eq, sc_mch_, sc_mis_);
				tmp = svsel_s8(mask, sc_N_, tmp);
				svst1_s8(ptrue8, &s[t], tmp);
			}
			if (t < s_end) {
				svbool_t pg = svwhilelt_b8(t, s_end);
				svint8_t sq  = svld1_s8(pg, (const int8_t *)&sf[t]);
				svint8_t stv = svld1_s8(pg, (const int8_t *)&qrr[t]);
				svbool_t mask = svorr_b_z(pg, svcmpeq_s8(pg, sq, m1_), svcmpeq_s8(pg, stv, m1_));
				svbool_t eq   = svcmpeq_s8(pg, sq, stv);
				svint8_t tmp  = svsel_s8(eq, sc_mch_, sc_mis_);
				tmp = svsel_s8(mask, sc_N_, tmp);
				svst1_s8(pg, &s[t], tmp);
			}
		} else {
			for (int t = st0; t <= en0; ++t)
				s[t] = mat[sf[t] * m + qrr[t]];
		}

		/* Core DP loop: 64-wide Streaming SVE2 */
		const int en1_dp = en + 1;
		if (!with_cigar) {
			int t = st;
			for (; t + vl <= en1_dp; t += vl) {
				svint8_t z    = svld1_s8(ptrue8, s + t);
				svint8_t xt1  = svld1_s8(ptrue8, x_cur + t - 1);
				svint8_t vt1  = svld1_s8(ptrue8, v_cur + t - 1);
				svint8_t a    = svadd_s8_x(ptrue8, xt1, vt1);
				svint8_t ut   = svld1_s8(ptrue8, u + t);
				svint8_t b    = svadd_s8_x(ptrue8, svld1_s8(ptrue8, y + t), ut);
				svint8_t x2t1 = svld1_s8(ptrue8, x2_cur + t - 1);
				svint8_t a2   = svadd_s8_x(ptrue8, x2t1, vt1);
				svint8_t b2   = svadd_s8_x(ptrue8, svld1_s8(ptrue8, y2 + t), ut);

				z = svmax_s8_x(ptrue8, z, a);
				z = svmax_s8_x(ptrue8, z, b);
				z = svmax_s8_x(ptrue8, z, a2);
				z = svmax_s8_x(ptrue8, z, b2);
				z = svmin_s8_x(ptrue8, z, sc_mch_);

				svst1_s8(ptrue8, u + t, svsub_s8_x(ptrue8, z, vt1));
				svst1_s8(ptrue8, v_next + t, svsub_s8_x(ptrue8, z, ut));
				svint8_t tmp = svsub_s8_x(ptrue8, z, q_);
				a = svsub_s8_x(ptrue8, a, tmp);
				b = svsub_s8_x(ptrue8, b, tmp);
				tmp = svsub_s8_x(ptrue8, z, q2_);
				a2 = svsub_s8_x(ptrue8, a2, tmp);
				b2 = svsub_s8_x(ptrue8, b2, tmp);

				svst1_s8(ptrue8, x_next + t,  svsub_s8_x(ptrue8, svmax_s8_x(ptrue8, a,  zero_), qe_));
				svst1_s8(ptrue8, y + t,       svsub_s8_x(ptrue8, svmax_s8_x(ptrue8, b,  zero_), qe_));
				svst1_s8(ptrue8, x2_next + t, svsub_s8_x(ptrue8, svmax_s8_x(ptrue8, a2, zero_), qe2_));
				svst1_s8(ptrue8, y2 + t,      svsub_s8_x(ptrue8, svmax_s8_x(ptrue8, b2, zero_), qe2_));
			}
			if (t < en1_dp) {
				svbool_t pg = svwhilelt_b8(t, en1_dp);
				svint8_t z    = svld1_s8(pg, s + t);
				svint8_t xt1  = svld1_s8(pg, x_cur + t - 1);
				svint8_t vt1  = svld1_s8(pg, v_cur + t - 1);
				svint8_t a    = svadd_s8_x(pg, xt1, vt1);
				svint8_t ut   = svld1_s8(pg, u + t);
				svint8_t b    = svadd_s8_x(pg, svld1_s8(pg, y + t), ut);
				svint8_t x2t1 = svld1_s8(pg, x2_cur + t - 1);
				svint8_t a2   = svadd_s8_x(pg, x2t1, vt1);
				svint8_t b2   = svadd_s8_x(pg, svld1_s8(pg, y2 + t), ut);

				z = svmax_s8_x(pg, z, a);
				z = svmax_s8_x(pg, z, b);
				z = svmax_s8_x(pg, z, a2);
				z = svmax_s8_x(pg, z, b2);
				z = svmin_s8_x(pg, z, sc_mch_);

				svst1_s8(pg, u + t, svsub_s8_x(pg, z, vt1));
				svst1_s8(pg, v_next + t, svsub_s8_x(pg, z, ut));
				svint8_t tmp = svsub_s8_x(pg, z, q_);
				a = svsub_s8_x(pg, a, tmp);
				b = svsub_s8_x(pg, b, tmp);
				tmp = svsub_s8_x(pg, z, q2_);
				a2 = svsub_s8_x(pg, a2, tmp);
				b2 = svsub_s8_x(pg, b2, tmp);

				svst1_s8(pg, x_next + t,  svsub_s8_x(pg, svmax_s8_x(pg, a,  zero_), qe_));
				svst1_s8(pg, y + t,       svsub_s8_x(pg, svmax_s8_x(pg, b,  zero_), qe_));
				svst1_s8(pg, x2_next + t, svsub_s8_x(pg, svmax_s8_x(pg, a2, zero_), qe2_));
				svst1_s8(pg, y2 + t,      svsub_s8_x(pg, svmax_s8_x(pg, b2, zero_), qe2_));
			}
		} else if (!(flag & KSW_EZ_RIGHT)) { /* gap left-alignment */
			int8_t *pr = p + (size_t)r * (size_t)n_col_bytes - st;
			off[r] = st;
			off_end[r] = en;
			int t = st;
			for (; t + vl <= en1_dp; t += vl) {
				svint8_t z    = svld1_s8(ptrue8, s + t);
				svint8_t xt1  = svld1_s8(ptrue8, x_cur + t - 1);
				svint8_t vt1  = svld1_s8(ptrue8, v_cur + t - 1);
				svint8_t a    = svadd_s8_x(ptrue8, xt1, vt1);
				svint8_t ut   = svld1_s8(ptrue8, u + t);
				svint8_t b    = svadd_s8_x(ptrue8, svld1_s8(ptrue8, y + t), ut);
				svint8_t x2t1 = svld1_s8(ptrue8, x2_cur + t - 1);
				svint8_t a2   = svadd_s8_x(ptrue8, x2t1, vt1);
				svint8_t b2   = svadd_s8_x(ptrue8, svld1_s8(ptrue8, y2 + t), ut);

				svint8_t d = svsel_s8(svcmpgt_s8(ptrue8, a, z), c1_, zero_);
				z = svmax_s8_x(ptrue8, z, a);
				d = svsel_s8(svcmpgt_s8(ptrue8, b, z), c2_, d);
				z = svmax_s8_x(ptrue8, z, b);
				d = svsel_s8(svcmpgt_s8(ptrue8, a2, z), c3_, d);
				z = svmax_s8_x(ptrue8, z, a2);
				d = svsel_s8(svcmpgt_s8(ptrue8, b2, z), c4_, d);
				z = svmax_s8_x(ptrue8, z, b2);
				z = svmin_s8_x(ptrue8, z, sc_mch_);

				svst1_s8(ptrue8, u + t, svsub_s8_x(ptrue8, z, vt1));
				svst1_s8(ptrue8, v_next + t, svsub_s8_x(ptrue8, z, ut));
				svint8_t tmp = svsub_s8_x(ptrue8, z, q_);
				a = svsub_s8_x(ptrue8, a, tmp);
				b = svsub_s8_x(ptrue8, b, tmp);
				tmp = svsub_s8_x(ptrue8, z, q2_);
				a2 = svsub_s8_x(ptrue8, a2, tmp);
				b2 = svsub_s8_x(ptrue8, b2, tmp);

				svbool_t c;
				c = svcmpgt_s8(ptrue8, a, zero_);
				svst1_s8(ptrue8, x_next + t, svsub_s8_x(ptrue8, svmax_s8_x(ptrue8, a, zero_), qe_));
				d = svorr_s8_m(c, d, c08_);

				c = svcmpgt_s8(ptrue8, b, zero_);
				svst1_s8(ptrue8, y + t, svsub_s8_x(ptrue8, svmax_s8_x(ptrue8, b, zero_), qe_));
				d = svorr_s8_m(c, d, c10_);

				c = svcmpgt_s8(ptrue8, a2, zero_);
				svst1_s8(ptrue8, x2_next + t, svsub_s8_x(ptrue8, svmax_s8_x(ptrue8, a2, zero_), qe2_));
				d = svorr_s8_m(c, d, c20_);

				c = svcmpgt_s8(ptrue8, b2, zero_);
				svst1_s8(ptrue8, y2 + t, svsub_s8_x(ptrue8, svmax_s8_x(ptrue8, b2, zero_), qe2_));
				d = svorr_s8_m(c, d, c40_);

				svst1_s8(ptrue8, pr + t, d);
			}
			if (t < en1_dp) {
				svbool_t pg = svwhilelt_b8(t, en1_dp);
				svint8_t z    = svld1_s8(pg, s + t);
				svint8_t xt1  = svld1_s8(pg, x_cur + t - 1);
				svint8_t vt1  = svld1_s8(pg, v_cur + t - 1);
				svint8_t a    = svadd_s8_x(pg, xt1, vt1);
				svint8_t ut   = svld1_s8(pg, u + t);
				svint8_t b    = svadd_s8_x(pg, svld1_s8(pg, y + t), ut);
				svint8_t x2t1 = svld1_s8(pg, x2_cur + t - 1);
				svint8_t a2   = svadd_s8_x(pg, x2t1, vt1);
				svint8_t b2   = svadd_s8_x(pg, svld1_s8(pg, y2 + t), ut);

				svint8_t d = svsel_s8(svcmpgt_s8(pg, a, z), c1_, zero_);
				z = svmax_s8_x(pg, z, a);
				d = svsel_s8(svcmpgt_s8(pg, b, z), c2_, d);
				z = svmax_s8_x(pg, z, b);
				d = svsel_s8(svcmpgt_s8(pg, a2, z), c3_, d);
				z = svmax_s8_x(pg, z, a2);
				d = svsel_s8(svcmpgt_s8(pg, b2, z), c4_, d);
				z = svmax_s8_x(pg, z, b2);
				z = svmin_s8_x(pg, z, sc_mch_);

				svst1_s8(pg, u + t, svsub_s8_x(pg, z, vt1));
				svst1_s8(pg, v_next + t, svsub_s8_x(pg, z, ut));
				svint8_t tmp = svsub_s8_x(pg, z, q_);
				a = svsub_s8_x(pg, a, tmp);
				b = svsub_s8_x(pg, b, tmp);
				tmp = svsub_s8_x(pg, z, q2_);
				a2 = svsub_s8_x(pg, a2, tmp);
				b2 = svsub_s8_x(pg, b2, tmp);

				svbool_t c;
				c = svcmpgt_s8(pg, a, zero_);
				svst1_s8(pg, x_next + t, svsub_s8_x(pg, svmax_s8_x(pg, a, zero_), qe_));
				d = svorr_s8_m(c, d, c08_);

				c = svcmpgt_s8(pg, b, zero_);
				svst1_s8(pg, y + t, svsub_s8_x(pg, svmax_s8_x(pg, b, zero_), qe_));
				d = svorr_s8_m(c, d, c10_);

				c = svcmpgt_s8(pg, a2, zero_);
				svst1_s8(pg, x2_next + t, svsub_s8_x(pg, svmax_s8_x(pg, a2, zero_), qe2_));
				d = svorr_s8_m(c, d, c20_);

				c = svcmpgt_s8(pg, b2, zero_);
				svst1_s8(pg, y2 + t, svsub_s8_x(pg, svmax_s8_x(pg, b2, zero_), qe2_));
				d = svorr_s8_m(c, d, c40_);

				svst1_s8(pg, pr + t, d);
			}
		} else { /* gap right-alignment */
			int8_t *pr = p + (size_t)r * (size_t)n_col_bytes - st;
			off[r] = st;
			off_end[r] = en;
			int t = st;
			for (; t + vl <= en1_dp; t += vl) {
				svint8_t z    = svld1_s8(ptrue8, s + t);
				svint8_t xt1  = svld1_s8(ptrue8, x_cur + t - 1);
				svint8_t vt1  = svld1_s8(ptrue8, v_cur + t - 1);
				svint8_t a    = svadd_s8_x(ptrue8, xt1, vt1);
				svint8_t ut   = svld1_s8(ptrue8, u + t);
				svint8_t b    = svadd_s8_x(ptrue8, svld1_s8(ptrue8, y + t), ut);
				svint8_t x2t1 = svld1_s8(ptrue8, x2_cur + t - 1);
				svint8_t a2   = svadd_s8_x(ptrue8, x2t1, vt1);
				svint8_t b2   = svadd_s8_x(ptrue8, svld1_s8(ptrue8, y2 + t), ut);

				svint8_t d = svsel_s8(svcmpgt_s8(ptrue8, z, a), zero_, c1_);
				z = svmax_s8_x(ptrue8, z, a);
				d = svsel_s8(svcmpgt_s8(ptrue8, z, b), d, c2_);
				z = svmax_s8_x(ptrue8, z, b);
				d = svsel_s8(svcmpgt_s8(ptrue8, z, a2), d, c3_);
				z = svmax_s8_x(ptrue8, z, a2);
				d = svsel_s8(svcmpgt_s8(ptrue8, z, b2), d, c4_);
				z = svmax_s8_x(ptrue8, z, b2);
				z = svmin_s8_x(ptrue8, z, sc_mch_);

				svst1_s8(ptrue8, u + t, svsub_s8_x(ptrue8, z, vt1));
				svst1_s8(ptrue8, v_next + t, svsub_s8_x(ptrue8, z, ut));
				svint8_t tmp = svsub_s8_x(ptrue8, z, q_);
				a = svsub_s8_x(ptrue8, a, tmp);
				b = svsub_s8_x(ptrue8, b, tmp);
				tmp = svsub_s8_x(ptrue8, z, q2_);
				a2 = svsub_s8_x(ptrue8, a2, tmp);
				b2 = svsub_s8_x(ptrue8, b2, tmp);

				svbool_t c;
				c = svcmpge_s8(ptrue8, a, zero_);
				svst1_s8(ptrue8, x_next + t, svsub_s8_x(ptrue8, svmax_s8_x(ptrue8, a, zero_), qe_));
				d = svorr_s8_m(c, d, c08_);

				c = svcmpge_s8(ptrue8, b, zero_);
				svst1_s8(ptrue8, y + t, svsub_s8_x(ptrue8, svmax_s8_x(ptrue8, b, zero_), qe_));
				d = svorr_s8_m(c, d, c10_);

				c = svcmpge_s8(ptrue8, a2, zero_);
				svst1_s8(ptrue8, x2_next + t, svsub_s8_x(ptrue8, svmax_s8_x(ptrue8, a2, zero_), qe2_));
				d = svorr_s8_m(c, d, c20_);

				c = svcmpge_s8(ptrue8, b2, zero_);
				svst1_s8(ptrue8, y2 + t, svsub_s8_x(ptrue8, svmax_s8_x(ptrue8, b2, zero_), qe2_));
				d = svorr_s8_m(c, d, c40_);

				svst1_s8(ptrue8, pr + t, d);
			}
			if (t < en1_dp) {
				svbool_t pg = svwhilelt_b8(t, en1_dp);
				svint8_t z    = svld1_s8(pg, s + t);
				svint8_t xt1  = svld1_s8(pg, x_cur + t - 1);
				svint8_t vt1  = svld1_s8(pg, v_cur + t - 1);
				svint8_t a    = svadd_s8_x(pg, xt1, vt1);
				svint8_t ut   = svld1_s8(pg, u + t);
				svint8_t b    = svadd_s8_x(pg, svld1_s8(pg, y + t), ut);
				svint8_t x2t1 = svld1_s8(pg, x2_cur + t - 1);
				svint8_t a2   = svadd_s8_x(pg, x2t1, vt1);
				svint8_t b2   = svadd_s8_x(pg, svld1_s8(pg, y2 + t), ut);

				svint8_t d = svsel_s8(svcmpgt_s8(pg, z, a), zero_, c1_);
				z = svmax_s8_x(pg, z, a);
				d = svsel_s8(svcmpgt_s8(pg, z, b), d, c2_);
				z = svmax_s8_x(pg, z, b);
				d = svsel_s8(svcmpgt_s8(pg, z, a2), d, c3_);
				z = svmax_s8_x(pg, z, a2);
				d = svsel_s8(svcmpgt_s8(pg, z, b2), d, c4_);
				z = svmax_s8_x(pg, z, b2);
				z = svmin_s8_x(pg, z, sc_mch_);

				svst1_s8(pg, u + t, svsub_s8_x(pg, z, vt1));
				svst1_s8(pg, v_next + t, svsub_s8_x(pg, z, ut));
				svint8_t tmp = svsub_s8_x(pg, z, q_);
				a = svsub_s8_x(pg, a, tmp);
				b = svsub_s8_x(pg, b, tmp);
				tmp = svsub_s8_x(pg, z, q2_);
				a2 = svsub_s8_x(pg, a2, tmp);
				b2 = svsub_s8_x(pg, b2, tmp);

				svbool_t c;
				c = svcmpge_s8(pg, a, zero_);
				svst1_s8(pg, x_next + t, svsub_s8_x(pg, svmax_s8_x(pg, a, zero_), qe_));
				d = svorr_s8_m(c, d, c08_);

				c = svcmpge_s8(pg, b, zero_);
				svst1_s8(pg, y + t, svsub_s8_x(pg, svmax_s8_x(pg, b, zero_), qe_));
				d = svorr_s8_m(c, d, c10_);

				c = svcmpge_s8(pg, a2, zero_);
				svst1_s8(pg, x2_next + t, svsub_s8_x(pg, svmax_s8_x(pg, a2, zero_), qe2_));
				d = svorr_s8_m(c, d, c20_);

				c = svcmpge_s8(pg, b2, zero_);
				svst1_s8(pg, y2 + t, svsub_s8_x(pg, svmax_s8_x(pg, b2, zero_), qe2_));
				d = svorr_s8_m(c, d, c40_);

				svst1_s8(pg, pr + t, d);
			}
		}

		/* Exact 32-bit H[] max loop (16-wide svint32_t with stock-exact tie-breaking) */
		if (!approx_max) {
			int32_t max_H, max_t;
			if (r > 0) {
				max_H = H[en0] = en0 > 0 ? H[en0 - 1] + u[en0] : H[en0] + v_next[en0];
				max_t = en0;
				int en1 = st0 + ((en0 - st0) & ~3);
				if (en1 > st0) {
					svint32_t vmax_H = svdup_s32(max_H);
					svint32_t vmax_t = svdup_s32(max_t);
					svint32_t vt = svindex_s32(st0, 1);
					svint32_t vstep = svdup_s32(vl32);
					int t = st0;
					for (; t + vl32 <= en1; t += vl32) {
						svint32_t vd = svld1sb_s32(ptrue32, &v_next[t]);
						svint32_t vh = svadd_s32_x(ptrue32, svld1_s32(ptrue32, &H[t]), vd);
						svst1_s32(ptrue32, &H[t], vh);
						svbool_t gt = svcmpgt_s32(ptrue32, vh, vmax_H);
						vmax_H = svsel_s32(gt, vh, vmax_H);
						vmax_t = svsel_s32(gt, vt, vmax_t);
						vt = svadd_s32_x(ptrue32, vt, vstep);
					}
					if (t < en1) {
						svbool_t pg = svwhilelt_b32(t, en1);
						svint32_t vd = svld1sb_s32(pg, &v_next[t]);
						svint32_t vh = svadd_s32_x(pg, svld1_s32(pg, &H[t]), vd);
						svst1_s32(pg, &H[t], vh);
						svbool_t gt = svcmpgt_s32(pg, vh, vmax_H);
						vmax_H = svsel_s32(gt, vh, vmax_H);
						vmax_t = svsel_s32(gt, vt, vmax_t);
					}
					int32_t vec_max = svmaxv_s32(ptrue32, vmax_H);
					if (vec_max > max_H) {
						svbool_t eq = svcmpeq_s32(ptrue32, vmax_H, svdup_s32(vec_max));
						if (svcntp_b32(ptrue32, eq) == 1) {
							max_H = vec_max;
							max_t = svminv_s32(eq, vmax_t);
						} else {
							/* Rare multi-lane tie: exact stock mod-4 reduction */
							int32_t HH[64], TT[64];
							svst1_s32(ptrue32, HH, vmax_H);
							svst1_s32(ptrue32, TT, vmax_t);
							for (int i = 0; i < 4; ++i) {
								int32_t best_t = -1;
								for (int k = i; k < vl32; k += 4) {
									if (HH[k] == vec_max && (best_t < 0 || TT[k] < best_t))
										best_t = TT[k];
								}
								if (best_t >= 0) {
									max_H = vec_max;
									max_t = best_t;
									break;
								}
							}
						}
					}
				}
				for (int t = en1; t < en0; ++t) {
					H[t] += (int32_t)v_next[t];
					if (H[t] > max_H) {
						max_H = H[t];
						max_t = t;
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
			if (ksw_apply_zdrop_sme2(ez, max_H, r, max_t, zdrop, e2)) break;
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
			if ((flag & KSW_EZ_APPROX_DROP) && ksw_apply_zdrop_sme2(ez, H0, r, last_H0_t, zdrop, e2)) break;
			if (r == qlen + tlen - 2 && en0 == tlen - 1)
				ez->score = H0;
		}

		/* Swap double buffers */
		int8_t *tmp_p;
		tmp_p = v_cur;  v_cur  = v_next;  v_next  = tmp_p;
		tmp_p = x_cur;  x_cur  = x_next;  x_next  = tmp_p;
		tmp_p = x2_cur; x2_cur = x2_next; x2_next = tmp_p;
		last_st = st;
		last_en = en;
	}
}

void ksw_extd2_sme2(void *km, int qlen, const uint8_t *query, int tlen, const uint8_t *target, int8_t m, const int8_t *mat,
                    int8_t q, int8_t e, int8_t q2, int8_t e2, int w, int zdrop, int end_bonus, int flag, ksw_extz_t *ez)
{
	int t, n_col_, *off = 0, *off_end = 0, wl, wr, max_sc, min_sc, long_thres, long_diff;
	int with_cigar = !(flag & KSW_EZ_SCORE_ONLY), approx_max = !!(flag & KSW_EZ_APPROX_MAX);
	int32_t *H = 0;
	uint8_t *mem, *mem2 = 0, *sf, *qr;
	int8_t *u, *v0, *v1_buf, *x0, *x1_buf, *y, *x20, *x21_buf, *y2, *s, *p = 0;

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

	/* 64-byte aligned buffers with 64-byte left padding + 64-byte right padding */
	size_t t_stride = (size_t)(((tlen + 63) & ~63) + 128);
	size_t q_stride = (size_t)(((qlen + 63) & ~63) + 128);
	/* 11 target-length buffers (u, v0, v1, x0, x1, y, x20, x21, y2, s, sf) + 1 query buffer (qr) + 64B alignment */
	mem = (uint8_t *)kcalloc(km, t_stride * 11 + q_stride + 64, 1);
	uint8_t *base = (uint8_t *)(((size_t)mem + 63) & ~(size_t)63);
	u       = (int8_t *)(base + 0 * t_stride + 64);
	v0      = (int8_t *)(base + 1 * t_stride + 64);
	v1_buf  = (int8_t *)(base + 2 * t_stride + 64);
	x0      = (int8_t *)(base + 3 * t_stride + 64);
	x1_buf  = (int8_t *)(base + 4 * t_stride + 64);
	y       = (int8_t *)(base + 5 * t_stride + 64);
	x20     = (int8_t *)(base + 6 * t_stride + 64);
	x21_buf = (int8_t *)(base + 7 * t_stride + 64);
	y2      = (int8_t *)(base + 8 * t_stride + 64);
	s       = (int8_t *)(base + 9 * t_stride + 64);
	sf      = base + 10 * t_stride + 64;
	qr      = base + 11 * t_stride + 64;

	size_t init_len = t_stride - 64;
	memset(u,       -q  - e,  init_len);
	memset(v0,      -q  - e,  init_len);
	memset(v1_buf,  -q  - e,  init_len);
	memset(x0,      -q  - e,  init_len);
	memset(x1_buf,  -q  - e,  init_len);
	memset(y,       -q  - e,  init_len);
	memset(x20,     -q2 - e2, init_len);
	memset(x21_buf, -q2 - e2, init_len);
	memset(y2,      -q2 - e2, init_len);

	if (!approx_max) {
		int tlen16 = ((tlen + 15) / 16) * 16;
		H = (int32_t *)kmalloc(km, (size_t)(tlen16 + 16) * sizeof(int32_t));
		for (t = 0; t < tlen16; ++t) H[t] = KSW_NEG_INF;
	}
	if (with_cigar) {
		mem2 = (uint8_t *)kmalloc(km, ((size_t)(qlen + tlen - 1) * (size_t)n_col_ + 4) * 16);
		p = (int8_t *)(((size_t)mem2 + 15) >> 4 << 4);
		off = (int *)kmalloc(km, (size_t)(qlen + tlen - 1) * sizeof(int) * 2);
		off_end = off + qlen + tlen - 1;
	}

	for (t = 0; t < qlen; ++t) qr[t] = query[qlen - 1 - t];
	memcpy(sf, target, (size_t)tlen);

	ksw_extd2_sme2_core(
		qlen, tlen, m, mat, q, e, q2, e2, wl, wr, zdrop, flag,
		long_thres, long_diff, n_col_ * 16,
		u, v0, v1_buf, x0, x1_buf, y, x20, x21_buf, y2, s, sf, qr,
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
#endif /* __aarch64__ && MM2_SME2 */
