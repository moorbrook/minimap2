/*
 * lchain_soa_proto.c — Incremental mm2-fast–style SoA NEON SIMD prototype for mg_lchain_dp
 *
 * Drop-in replacement candidate for minimap2's mg_lchain_dp() in lchain.c.
 * Key properties:
 *   1. Unpacks mm128_t AoS anchors into 16-byte aligned SoA arrays (rpos, qpos, qspan, sid).
 *   2. Vectorizes comput_sc() + mg_log2() + f[j] addition across 4 lanes (ARM64 NEON),
 *      matching Apple Clang's exact FMA contraction tree (vfmaq_f32) for bit-exact FP scores.
 *   3. Two-mode inner loop preserving 100% bit-exact observational equivalence to stock mg_lchain_dp:
 *      - Mode 1 (i - st <= max_skip): n_skip > max_skip is unreachable; runs pure SIMD
 *        lane-wise max + argmax reduction with index-maximizing tie-breaking (zero t[] traffic).
 *      - Mode 2 (i - st > max_skip): SIMD-computes 4 scores at a time, skips all-invalid blocks
 *        in 1 branch, and commits active lanes through the exact n_skip / t[] state machine.
 */

#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include "mmpriv.h"
#include "kalloc.h"

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define LCHAIN_HAVE_NEON 1
#else
#define LCHAIN_HAVE_NEON 0
#endif

/* Match minimap2's mg_chain_backtrack exported from lchain.o */
extern uint64_t *mg_chain_backtrack(void *km, int64_t n, const int32_t *f, const int64_t *p,
                                    int32_t *v, int32_t *t, int32_t min_cnt, int32_t min_sc,
                                    int32_t max_drop, int32_t *n_u_, int32_t *n_v_);

/* Identical to static compact_a() in lchain.c */
static mm128_t *compact_a_soa(void *km, int32_t n_u, uint64_t *u, int32_t n_v, int32_t *v, mm128_t *a)
{
	mm128_t *b, *w;
	uint64_t *u2;
	int64_t i, j, k;

	b = Kmalloc(km, mm128_t, n_v);
	for (i = 0, k = 0; i < n_u; ++i) {
		int32_t k0 = k, ni = (int32_t)u[i];
		for (j = 0; j < ni; ++j)
			b[k++] = a[v[k0 + (ni - j - 1)]];
	}
	kfree(km, v);

	w = Kmalloc(km, mm128_t, n_u);
	for (i = k = 0; i < n_u; ++i) {
		w[i].x = b[k].x, w[i].y = (uint64_t)k << 32 | i;
		k += (int32_t)u[i];
	}
	radix_sort_128x(w, w + n_u);
	u2 = Kmalloc(km, uint64_t, n_u);
	for (i = k = 0; i < n_u; ++i) {
		int32_t j = (int32_t)w[i].y, n = (int32_t)u[j];
		u2[i] = u[j];
		memcpy(&a[k], &b[w[i].y >> 32], n * sizeof(mm128_t));
		k += n;
	}
	memcpy(u, u2, n_u * 8);
	memcpy(b, a, k * sizeof(mm128_t));
	kfree(km, a); kfree(km, w); kfree(km, u2);
	return b;
}

/* Scalar comput_sc identical to lchain.c (used for tail elements and max_ii check) */
static inline int32_t comput_sc_scalar(const mm128_t *ai, const mm128_t *aj,
                                       int32_t max_dist_x, int32_t max_dist_y, int32_t bw,
                                       float chn_pen_gap, float chn_pen_skip,
                                       int is_cdna, int n_seg)
{
	int32_t dq = (int32_t)ai->y - (int32_t)aj->y, dr, dd, dg, q_span, sc;
	int32_t sidi = (ai->y & MM_SEED_SEG_MASK) >> MM_SEED_SEG_SHIFT;
	int32_t sidj = (aj->y & MM_SEED_SEG_MASK) >> MM_SEED_SEG_SHIFT;
	if (dq <= 0 || dq > max_dist_x) return INT32_MIN;
	dr = (int32_t)(ai->x - aj->x);
	if (sidi == sidj && (dr == 0 || dq > max_dist_y)) return INT32_MIN;
	dd = dr > dq ? dr - dq : dq - dr;
	if (sidi == sidj && dd > bw) return INT32_MIN;
	if (n_seg > 1 && !is_cdna && sidi == sidj && dr > max_dist_y) return INT32_MIN;
	dg = dr < dq ? dr : dq;
	q_span = aj->y >> 32 & 0xff;
	sc = q_span < dg ? q_span : dg;
	if (dd || dg > q_span) {
		float lin_pen, log_pen;
		lin_pen = chn_pen_gap * (float)dd + chn_pen_skip * (float)dg;
		log_pen = dd >= 1 ? mg_log2(dd + 1) : 0.0f;
		if (is_cdna || sidi != sidj) {
			if (sidi != sidj && dr == 0) ++sc;
			else if (dr > dq || sidi != sidj) sc -= (int)(lin_pen < log_pen ? lin_pen : log_pen);
			else sc -= (int)(lin_pen + .5f * log_pen);
		} else sc -= (int)(lin_pen + .5f * log_pen);
	}
	return sc;
}

#if LCHAIN_HAVE_NEON
/*
 * 4-lane NEON mg_log2(dd + 1) matching mmpriv.h's mg_log2() bit-for-bit.
 * Matches Clang -O2 scalar FMA contraction:
 *   t1 = fma(z.f, -0.34484843f,  2.02466578f)
 *   t2 = fma(t1,  z.f,          -0.67487759f)
 *   log_pen = t2 + exp_f
 */
static inline float32x4_t mg_log2_neon4(int32x4_t dd)
{
	int32x4_t dd_p1 = vaddq_s32(dd, vdupq_n_s32(1));
	float32x4_t xf = vcvtq_f32_s32(dd_p1);
	uint32x4_t zi = vreinterpretq_u32_f32(xf);

	/* ((z.i >> 23) & 255) - 128 in uint32_t, then convert to float */
	uint32x4_t exp_u = vsubq_u32(vandq_u32(vshrq_n_u32(zi, 23), vdupq_n_u32(255u)),
	                             vdupq_n_u32(128u));
	float32x4_t exp_f = vcvtq_f32_u32(exp_u);

	/* z.i = (z.i & ~(255 << 23)) + (127 << 23) */
	uint32x4_t mant_i = vaddq_u32(vandq_u32(zi, vdupq_n_u32(~(255u << 23))),
	                              vdupq_n_u32(127u << 23));
	float32x4_t zf = vreinterpretq_f32_u32(mant_i);

	float32x4_t t1 = vfmaq_f32(vdupq_n_f32(2.02466578f), zf, vdupq_n_f32(-0.34484843f));
	float32x4_t t2 = vfmaq_f32(vdupq_n_f32(-0.67487759f), t1, zf);
	float32x4_t res = vaddq_f32(t2, exp_f);

	uint32x4_t ge1 = vcgeq_s32(dd, vdupq_n_s32(1));
	return vbslq_f32(ge1, res, vdupq_n_f32(0.0f));
}

/*
 * Ultra-fast 4-lane NEON comput_sc + f[j] for the dominant genomic case
 * (all_sid_zero && !is_cdna && n_seg == 1), with fast all-invalid early exit.
 * Uses 1-instruction vabdq_s32(dr, dq) for dd = |dr - dq| and pre-merged
 * max_dist_xy = min(max_dist_x, max_dist_y).
 */
static inline int comput_sc_neon4_genomic_skip(
	int32x4_t v_ri, int32x4_t v_qi,
	const int32_t * __restrict rpos, const int32_t * __restrict qpos,
	const int32_t * __restrict qspan, const int32_t * __restrict f, int64_t j0,
	int32x4_t v_max_dist_xy, int32x4_t v_bw,
	float32x4_t v_pen_gap, float32x4_t v_pen_skip,
	uint32x4_t *valid_out, int32x4_t *tot_out)
{
	const int32x4_t v_zero = vdupq_n_s32(0);
	int32x4_t rj  = vld1q_s32(&rpos[j0]);
	int32x4_t qj  = vld1q_s32(&qpos[j0]);

	int32x4_t dq = vsubq_s32(v_qi, qj);
	int32x4_t dr = vsubq_s32(v_ri, rj);
	int32x4_t dd = vabdq_s32(dr, dq);

	uint32x4_t v1 = vandq_u32(vcgtq_s32(dq, v_zero), vcleq_s32(dq, v_max_dist_xy));
	uint32x4_t valid = vbicq_u32(vandq_u32(v1, vcleq_s32(dd, v_bw)), vceqq_s32(dr, v_zero));
	if (vmaxvq_u32(valid) == 0) return 0;

	int32x4_t qsj = vld1q_s32(&qspan[j0]);
	int32x4_t fj  = vld1q_s32(&f[j0]);
	int32x4_t dg = vminq_s32(dr, dq);
	int32x4_t sc = vminq_s32(qsj, dg);
	uint32x4_t need_pen = vorrq_u32(vmvnq_u32(vceqq_s32(dd, v_zero)), vcgtq_s32(dg, qsj));

	float32x4_t dd_f = vcvtq_f32_s32(dd);
	float32x4_t dg_f = vcvtq_f32_s32(dg);
	float32x4_t lin_pen = vfmaq_f32(vmulq_f32(v_pen_skip, dg_f), v_pen_gap, dd_f);
	float32x4_t log_pen = mg_log2_neon4(dd);
	int32x4_t std_pen_i = vcvtq_s32_f32(vfmaq_f32(lin_pen, vdupq_n_f32(0.5f), log_pen));

	sc = vbslq_s32(need_pen, vsubq_s32(sc, std_pen_i), sc);
	*valid_out = valid;
	*tot_out = vaddq_s32(sc, fj);
	return 1;
}

/*
 * 4-lane NEON comput_sc + f[j] addition for contiguous predecessors [j0, j0+1, j0+2, j0+3].
 * Outputs:
 *   *valid_out: 0xffffffff for valid lanes, 0x00000000 for invalid lanes
 *   *tot_out:   comput_sc + f[j] for valid lanes (unspecified for invalid lanes)
 */
static inline void comput_sc_neon4(
	int32x4_t v_ri, int32x4_t v_qi, int32x4_t v_sidi,
	const int32_t *rpos, const int32_t *qpos, const int32_t *qspan,
	const int32_t *sid, const int32_t *f, int64_t j0,
	int32x4_t v_max_dist_x, int32x4_t v_max_dist_y, int32x4_t v_bw,
	float32x4_t v_pen_gap, float32x4_t v_pen_skip,
	int is_cdna, int n_seg, int all_sid_zero,
	uint32x4_t *valid_out, int32x4_t *tot_out)
{
	int32x4_t v_zero = vdupq_n_s32(0);
	int32x4_t rj = vld1q_s32(&rpos[j0]);
	int32x4_t qj = vld1q_s32(&qpos[j0]);
	int32x4_t qsj = vld1q_s32(&qspan[j0]);
	int32x4_t fj = vld1q_s32(&f[j0]);

	int32x4_t dq = vsubq_s32(v_qi, qj);
	int32x4_t dr = vsubq_s32(v_ri, rj);

	/* Basic validity: dq > 0 && dq <= max_dist_x */
	uint32x4_t valid = vandq_u32(vcgtq_s32(dq, v_zero), vcleq_s32(dq, v_max_dist_x));

	/* dd = |dr - dq| using exact branchless selection (matches dr > dq ? dr - dq : dq - dr) */
	uint32x4_t dr_gt_dq = vcgtq_s32(dr, dq);
	int32x4_t dd = vbslq_s32(dr_gt_dq, vsubq_s32(dr, dq), vsubq_s32(dq, dr));

	uint32x4_t same_sid;
	if (all_sid_zero) {
		same_sid = vdupq_n_u32(0xffffffffu);
	} else {
		int32x4_t sidj = vld1q_s32(&sid[j0]);
		same_sid = vceqq_s32(v_sidi, sidj);
	}

	/* if (sidi == sidj && (dr == 0 || dq > max_dist_y || dd > bw)) invalid */
	uint32x4_t dr_eq_0 = vceqq_s32(dr, v_zero);
	uint32x4_t dq_gt_y = vcgtq_s32(dq, v_max_dist_y);
	uint32x4_t dd_gt_bw = vcgtq_s32(dd, v_bw);
	uint32x4_t bad_same = vorrq_u32(vorrq_u32(dr_eq_0, dq_gt_y), dd_gt_bw);
	if (n_seg > 1 && !is_cdna) {
		bad_same = vorrq_u32(bad_same, vcgtq_s32(dr, v_max_dist_y));
	}
	valid = vbicq_u32(valid, vandq_u32(same_sid, bad_same));

	if (vmaxvq_u32(valid) == 0) {
		*valid_out = valid;
		*tot_out = vdupq_n_s32(INT32_MIN);
		return;
	}

	int32x4_t dg = vminq_s32(dr, dq);
	int32x4_t sc = vminq_s32(qsj, dg);

	uint32x4_t need_pen = vorrq_u32(vmvnq_u32(vceqq_s32(dd, v_zero)), vcgtq_s32(dg, qsj));

	/* Compute lin_pen and log_pen for all 4 lanes (masked by need_pen) */
	float32x4_t dd_f = vcvtq_f32_s32(dd);
	float32x4_t dg_f = vcvtq_f32_s32(dg);
	/* Match Clang -O2: fmul(pen_skip, dg_f) then fmadd(pen_gap, dd_f, ...) */
	float32x4_t lin_pen = vfmaq_f32(vmulq_f32(v_pen_skip, dg_f), v_pen_gap, dd_f);
	float32x4_t log_pen = mg_log2_neon4(dd);
	float32x4_t std_pen_f = vfmaq_f32(lin_pen, vdupq_n_f32(0.5f), log_pen);
	int32x4_t std_pen_i = vcvtq_s32_f32(std_pen_f);

	int32x4_t sc_pen;
	if (!is_cdna && all_sid_zero) {
		sc_pen = vsubq_s32(sc, std_pen_i);
	} else {
		uint32x4_t diff_sid = vmvnq_u32(same_sid);
		uint32x4_t cdna_or_diff = is_cdna ? vdupq_n_u32(0xffffffffu) : diff_sid;
		uint32x4_t bonus_mask = vandq_u32(diff_sid, dr_eq_0);
		uint32x4_t min_pen_mask = vandq_u32(cdna_or_diff, vorrq_u32(dr_gt_dq, diff_sid));
		int32x4_t min_pen_i = vcvtq_s32_f32(vminq_f32(lin_pen, log_pen));
		int32x4_t chosen_pen = vbslq_s32(min_pen_mask, min_pen_i, std_pen_i);
		sc_pen = vbslq_s32(bonus_mask, vaddq_s32(sc, vdupq_n_s32(1)), vsubq_s32(sc, chosen_pen));
	}

	sc = vbslq_s32(need_pen, sc_pen, sc);
	*valid_out = valid;
	*tot_out = vaddq_s32(sc, fj);
}
#endif /* LCHAIN_HAVE_NEON */

mm128_t *mg_lchain_dp_soa(int max_dist_x, int max_dist_y, int bw, int max_skip, int max_iter,
                          int min_cnt, int min_sc, float chn_pen_gap, float chn_pen_skip,
                          int is_cdna, int n_seg, int64_t n, mm128_t *a,
                          int *n_u_, uint64_t **_u, void *km)
{
	int32_t *f, *t, *v, n_u, n_v, mmax_f = 0, max_drop = bw;
	int32_t *rpos, *qpos, *qspan, *sid;
	int64_t *p, i, j, max_ii, st = 0;
	uint64_t *u;
	int all_sid_zero = 1;

	if (_u) *_u = 0, *n_u_ = 0;
	if (n == 0 || a == 0) {
		kfree(km, a);
		return 0;
	}
	if (max_dist_x < bw) max_dist_x = bw;
	if (max_dist_y < bw && !is_cdna) max_dist_y = bw;
	if (is_cdna) max_drop = INT32_MAX;

	p = Kmalloc(km, int64_t, n);
	f = Kmalloc(km, int32_t, n);
	v = Kmalloc(km, int32_t, n);
	t = Kcalloc(km, int32_t, n);

	/* Unpack AoS mm128_t -> SoA 32-bit arrays */
	rpos  = Kmalloc(km, int32_t, n);
	qpos  = Kmalloc(km, int32_t, n);
	qspan = Kmalloc(km, int32_t, n);
	sid   = Kmalloc(km, int32_t, n);
	for (i = 0; i < n; ++i) {
		rpos[i]  = (int32_t)a[i].x;
		qpos[i]  = (int32_t)a[i].y;
		qspan[i] = (int32_t)((a[i].y >> 32) & 0xff);
		int32_t s = (int32_t)((a[i].y & MM_SEED_SEG_MASK) >> MM_SEED_SEG_SHIFT);
		sid[i] = s;
		if (s != 0) all_sid_zero = 0;
	}

#if LCHAIN_HAVE_NEON
	const int32x4_t v_max_dist_x  = vdupq_n_s32(max_dist_x);
	const int32x4_t v_max_dist_y  = vdupq_n_s32(max_dist_y);
	const int32x4_t v_max_dist_xy = vdupq_n_s32(max_dist_x < max_dist_y ? max_dist_x : max_dist_y);
	const int32x4_t v_bw          = vdupq_n_s32(bw);
	const float32x4_t v_pen_gap   = vdupq_n_f32(chn_pen_gap);
	const float32x4_t v_pen_skip  = vdupq_n_f32(chn_pen_skip);
	const int32_t lane_off[4]     = {0, 1, 2, 3};
	const int32x4_t v_lane_off    = vld1q_s32(lane_off);
#endif

	for (i = 0, max_ii = -1; i < n; ++i) {
		int64_t max_j = -1, end_j;
		int32_t max_f = qspan[i], n_skip = 0;

		while (st < i && (a[i].x >> 32 != a[st].x >> 32 || a[i].x > a[st].x + max_dist_x)) ++st;
		if (i - st > max_iter) st = i - max_iter;

#if LCHAIN_HAVE_NEON
		int32x4_t v_ri   = vdupq_n_s32(rpos[i]);
		int32x4_t v_qi   = vdupq_n_s32(qpos[i]);
		int32x4_t v_sidi = vdupq_n_s32(sid[i]);

		if (i - st <= (int64_t)max_skip) {
			/*
			 * MODE 1: n_skip > max_skip is mathematically unreachable!
			 * Pure SIMD lane-wise max + argmax reduction, zero t[] traffic.
			 * 2x unrolled (8 lanes/iter) in the dominant genomic fast path to saturate
			 * Apple Silicon's 4 NEON execution pipes.
			 */
			if (all_sid_zero && !is_cdna && n_seg == 1) {
				int32x4_t vmax_f0 = vdupq_n_s32(max_f), vmax_j0 = vdupq_n_s32(-1);
				int32x4_t vmax_f1 = vdupq_n_s32(max_f), vmax_j1 = vdupq_n_s32(-1);
				const int32x4_t v_four = vdupq_n_s32(4);
				const int32x4_t v_eight = vdupq_n_s32(8);
				j = i - 8;
				int32x4_t vj1 = vaddq_s32(vdupq_n_s32((int32_t)(i - 4)), v_lane_off);
				int32x4_t vj0 = vsubq_s32(vj1, v_four);
				for (; j >= st; j -= 8) {
					uint32x4_t valid1, valid0;
					int32x4_t tot1, tot0;
					if (comput_sc_neon4_genomic_skip(
							v_ri, v_qi, rpos, qpos, qspan, f, j + 4,
							v_max_dist_xy, v_bw, v_pen_gap, v_pen_skip,
							&valid1, &tot1)) {
						uint32x4_t b1 = vandq_u32(valid1, vcgtq_s32(tot1, vmax_f1));
						vmax_f1 = vbslq_s32(b1, tot1, vmax_f1);
						vmax_j1 = vbslq_s32(b1, vj1,  vmax_j1);
					}
					if (comput_sc_neon4_genomic_skip(
							v_ri, v_qi, rpos, qpos, qspan, f, j,
							v_max_dist_xy, v_bw, v_pen_gap, v_pen_skip,
							&valid0, &tot0)) {
						uint32x4_t b0 = vandq_u32(valid0, vcgtq_s32(tot0, vmax_f0));
						vmax_f0 = vbslq_s32(b0, tot0, vmax_f0);
						vmax_j0 = vbslq_s32(b0, vj0,  vmax_j0);
					}
					vj1 = vsubq_s32(vj1, v_eight);
					vj0 = vsubq_s32(vj0, v_eight);
				}
				/* Handle remaining 4-element chunk if any */
				for (j += 4; j >= st; j -= 4) {
					uint32x4_t valid0;
					int32x4_t tot0;
					if (comput_sc_neon4_genomic_skip(
							v_ri, v_qi, rpos, qpos, qspan, f, j,
							v_max_dist_xy, v_bw, v_pen_gap, v_pen_skip,
							&valid0, &tot0)) {
						uint32x4_t b0 = vandq_u32(valid0, vcgtq_s32(tot0, vmax_f0));
						int32x4_t v_jvec = vaddq_s32(vdupq_n_s32((int32_t)j), v_lane_off);
						vmax_f0 = vbslq_s32(b0, tot0, vmax_f0);
						vmax_j0 = vbslq_s32(b0, v_jvec, vmax_j0);
					}
				}
				/* Merge (vmax_f1, vmax_j1) and (vmax_f0, vmax_j0): higher score, or tie -> larger j */
				uint32x4_t f0_gt = vcgtq_s32(vmax_f0, vmax_f1);
				uint32x4_t f0_eq = vceqq_s32(vmax_f0, vmax_f1);
				uint32x4_t j0_gt = vcgtq_s32(vmax_j0, vmax_j1);
				uint32x4_t take0 = vorrq_u32(f0_gt, vandq_u32(f0_eq, j0_gt));
				int32x4_t vmax_f = vbslq_s32(take0, vmax_f0, vmax_f1);
				int32x4_t vmax_j = vbslq_s32(take0, vmax_j0, vmax_j1);
				int32_t hf[4], hj[4];
				vst1q_s32(hf, vmax_f);
				vst1q_s32(hj, vmax_j);
				for (int k = 3; k >= 0; --k) {
					if (hj[k] >= 0 && (hf[k] > max_f || (hf[k] == max_f && (int64_t)hj[k] > max_j))) {
						max_f = hf[k];
						max_j = (int64_t)hj[k];
					}
				}
			} else {
				int32x4_t vmax_f = vdupq_n_s32(max_f);
				int32x4_t vmax_j = vdupq_n_s32(-1);
				for (j = i - 4; j >= st; j -= 4) {
					uint32x4_t valid;
					int32x4_t tot;
					comput_sc_neon4(v_ri, v_qi, v_sidi, rpos, qpos, qspan, sid, f, j,
					                v_max_dist_x, v_max_dist_y, v_bw, v_pen_gap, v_pen_skip,
					                is_cdna, n_seg, all_sid_zero, &valid, &tot);
					uint32x4_t better = vandq_u32(valid, vcgtq_s32(tot, vmax_f));
					int32x4_t v_jvec = vaddq_s32(vdupq_n_s32((int32_t)j), v_lane_off);
					vmax_f = vbslq_s32(better, tot, vmax_f);
					vmax_j = vbslq_s32(better, v_jvec, vmax_j);
				}
				int32_t hf[4], hj[4];
				vst1q_s32(hf, vmax_f);
				vst1q_s32(hj, vmax_j);
				for (int k = 3; k >= 0; --k) {
					if (hj[k] >= 0 && (hf[k] > max_f || (hf[k] == max_f && (int64_t)hj[k] > max_j))) {
						max_f = hf[k];
						max_j = (int64_t)hj[k];
					}
				}
			}
			/* Scalar tail for remaining < 4 predecessors [st .. j+3] */
			for (j = j + 3; j >= st; --j) {
				int32_t sc = comput_sc_scalar(&a[i], &a[j], max_dist_x, max_dist_y, bw,
				                              chn_pen_gap, chn_pen_skip, is_cdna, n_seg);
				if (sc == INT32_MIN) continue;
				sc += f[j];
				if (sc > max_f) {
					max_f = sc;
					max_j = j;
				}
			}
			end_j = st - 1;
		} else {
			/*
			 * MODE 2: i - st > max_skip.
			 * Compute 4 scores in NEON, skip all-invalid blocks in 1 branch,
			 * commit active lanes in exact descending j order through n_skip / t[].
			 */
			int broke = 0;
			end_j = st - 1;
			if (all_sid_zero && !is_cdna && n_seg == 1) {
				for (j = i - 4; j >= st; j -= 4) {
					uint32x4_t valid;
					int32x4_t tot;
					if (!comput_sc_neon4_genomic_skip(
							v_ri, v_qi, rpos, qpos, qspan, f, j,
							v_max_dist_xy, v_bw, v_pen_gap, v_pen_skip,
							&valid, &tot))
						continue;

					uint32_t vmask[4];
					int32_t scores[4];
					vst1q_u32(vmask, valid);
					vst1q_s32(scores, tot);
					for (int k = 3; k >= 0; --k) {
						if (!vmask[k]) continue;
						int64_t jj = j + k;
						int32_t sc = scores[k];
						if (sc > max_f) {
							max_f = sc;
							max_j = jj;
							if (n_skip > 0) --n_skip;
						} else if (t[jj] == (int32_t)i) {
							if (++n_skip > max_skip) {
								end_j = jj;
								broke = 1;
								break;
							}
						}
						if (p[jj] >= 0) t[p[jj]] = (int32_t)i;
					}
					if (broke) break;
				}
			} else {
				for (j = i - 4; j >= st; j -= 4) {
					uint32x4_t valid;
					int32x4_t tot;
					comput_sc_neon4(v_ri, v_qi, v_sidi, rpos, qpos, qspan, sid, f, j,
					                v_max_dist_x, v_max_dist_y, v_bw, v_pen_gap, v_pen_skip,
					                is_cdna, n_seg, all_sid_zero, &valid, &tot);
					if (vmaxvq_u32(valid) == 0) continue;

					uint32_t vmask[4];
					int32_t scores[4];
					vst1q_u32(vmask, valid);
					vst1q_s32(scores, tot);
					for (int k = 3; k >= 0; --k) {
						if (!vmask[k]) continue;
						int64_t jj = j + k;
						int32_t sc = scores[k];
						if (sc > max_f) {
							max_f = sc;
							max_j = jj;
							if (n_skip > 0) --n_skip;
						} else if (t[jj] == (int32_t)i) {
							if (++n_skip > max_skip) {
								end_j = jj;
								broke = 1;
								break;
							}
						}
						if (p[jj] >= 0) t[p[jj]] = (int32_t)i;
					}
					if (broke) break;
				}
			}
			if (!broke) {
				for (j = j + 3; j >= st; --j) {
					int32_t sc = comput_sc_scalar(&a[i], &a[j], max_dist_x, max_dist_y, bw,
					                              chn_pen_gap, chn_pen_skip, is_cdna, n_seg);
					if (sc == INT32_MIN) continue;
					sc += f[j];
					if (sc > max_f) {
						max_f = sc;
						max_j = j;
						if (n_skip > 0) --n_skip;
					} else if (t[j] == (int32_t)i) {
						if (++n_skip > max_skip) {
							end_j = j;
							break;
						}
					}
					if (p[j] >= 0) t[p[j]] = (int32_t)i;
				}
			}
		}
#else
		for (j = i - 1; j >= st; --j) {
			int32_t sc = comput_sc_scalar(&a[i], &a[j], max_dist_x, max_dist_y, bw,
			                              chn_pen_gap, chn_pen_skip, is_cdna, n_seg);
			if (sc == INT32_MIN) continue;
			sc += f[j];
			if (sc > max_f) {
				max_f = sc, max_j = j;
				if (n_skip > 0) --n_skip;
			} else if (t[j] == (int32_t)i) {
				if (++n_skip > max_skip)
					break;
			}
			if (p[j] >= 0) t[p[j]] = (int32_t)i;
		}
		end_j = j;
#endif

		if (max_ii < 0 || a[i].x - a[max_ii].x > (uint64_t)(int64_t)max_dist_x) {
			int32_t max = INT32_MIN;
			max_ii = -1;
			for (j = i - 1; j >= st; --j)
				if (max < f[j]) max = f[j], max_ii = j;
		}
		if (max_ii >= 0 && max_ii < end_j) {
			int32_t tmp = comput_sc_scalar(&a[i], &a[max_ii], max_dist_x, max_dist_y, bw,
			                               chn_pen_gap, chn_pen_skip, is_cdna, n_seg);
			if (tmp != INT32_MIN && max_f < tmp + f[max_ii])
				max_f = tmp + f[max_ii], max_j = max_ii;
		}
		f[i] = max_f;
		p[i] = max_j;
		v[i] = max_j >= 0 && v[max_j] > max_f ? v[max_j] : max_f;
		if (max_ii < 0 || (a[i].x - a[max_ii].x <= (uint64_t)(int64_t)max_dist_x && f[max_ii] < f[i]))
			max_ii = i;
		if (mmax_f < max_f) mmax_f = max_f;
	}

	kfree(km, rpos);
	kfree(km, qpos);
	kfree(km, qspan);
	kfree(km, sid);

	u = mg_chain_backtrack(km, n, f, p, v, t, min_cnt, min_sc, max_drop, &n_u, &n_v);
	*n_u_ = n_u, *_u = u;
	kfree(km, p); kfree(km, f); kfree(km, t);
	if (n_u == 0) {
		kfree(km, a); kfree(km, v);
		return 0;
	}
	return compact_a_soa(km, n_u, u, n_v, v, a);
}
