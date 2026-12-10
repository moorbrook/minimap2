/*
 * ksw2_intertask_neon.c — 16-wide inter-task ARM64 NEON dual-affine KSW2 (ksw_extd2)
 *
 * Implements the Suzuki-Kasahara difference-encoded dual-affine DP recurrence
 * across 16 independent alignments in parallel (1 alignment per int8 lane of
 * ARM64 NEON 128-bit registers), supporting both score-only and full CIGAR
 * traceback, left/right gap alignment, exact and approximate max/Z-drop,
 * generic scoring matrices, and heterogeneous (qlen, tlen, w) within a batch.
 */
#include <assert.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "ksw2_intertask_neon.h"

#if defined(__aarch64__) && defined(__ARM_NEON)

typedef struct __attribute__((aligned(16))) {
	int8x16_t u;
	int8x16_t v;
	int8x16_t x;
	int8x16_t y;
	int8x16_t x2;
	int8x16_t y2;
} dp_cell16_t;

/* 16x16 byte matrix transpose in NEON registers (4 stages of vtrn) */
static inline void transpose16x16_u8(uint8x16_t r[16])
{
	uint8x16_t t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15;
	/* Stage 1: 8-bit transpose */
	t0  = vtrn1q_u8(r[0],  r[1]);  t1  = vtrn2q_u8(r[0],  r[1]);
	t2  = vtrn1q_u8(r[2],  r[3]);  t3  = vtrn2q_u8(r[2],  r[3]);
	t4  = vtrn1q_u8(r[4],  r[5]);  t5  = vtrn2q_u8(r[4],  r[5]);
	t6  = vtrn1q_u8(r[6],  r[7]);  t7  = vtrn2q_u8(r[6],  r[7]);
	t8  = vtrn1q_u8(r[8],  r[9]);  t9  = vtrn2q_u8(r[8],  r[9]);
	t10 = vtrn1q_u8(r[10], r[11]); t11 = vtrn2q_u8(r[10], r[11]);
	t12 = vtrn1q_u8(r[12], r[13]); t13 = vtrn2q_u8(r[12], r[13]);
	t14 = vtrn1q_u8(r[14], r[15]); t15 = vtrn2q_u8(r[14], r[15]);

	/* Stage 2: 16-bit transpose */
	r[0]  = vreinterpretq_u8_u16(vtrn1q_u16(vreinterpretq_u16_u8(t0),  vreinterpretq_u16_u8(t2)));
	r[2]  = vreinterpretq_u8_u16(vtrn2q_u16(vreinterpretq_u16_u8(t0),  vreinterpretq_u16_u8(t2)));
	r[1]  = vreinterpretq_u8_u16(vtrn1q_u16(vreinterpretq_u16_u8(t1),  vreinterpretq_u16_u8(t3)));
	r[3]  = vreinterpretq_u8_u16(vtrn2q_u16(vreinterpretq_u16_u8(t1),  vreinterpretq_u16_u8(t3)));
	r[4]  = vreinterpretq_u8_u16(vtrn1q_u16(vreinterpretq_u16_u8(t4),  vreinterpretq_u16_u8(t6)));
	r[6]  = vreinterpretq_u8_u16(vtrn2q_u16(vreinterpretq_u16_u8(t4),  vreinterpretq_u16_u8(t6)));
	r[5]  = vreinterpretq_u8_u16(vtrn1q_u16(vreinterpretq_u16_u8(t5),  vreinterpretq_u16_u8(t7)));
	r[7]  = vreinterpretq_u8_u16(vtrn2q_u16(vreinterpretq_u16_u8(t5),  vreinterpretq_u16_u8(t7)));
	r[8]  = vreinterpretq_u8_u16(vtrn1q_u16(vreinterpretq_u16_u8(t8),  vreinterpretq_u16_u8(t10)));
	r[10] = vreinterpretq_u8_u16(vtrn2q_u16(vreinterpretq_u16_u8(t8),  vreinterpretq_u16_u8(t10)));
	r[9]  = vreinterpretq_u8_u16(vtrn1q_u16(vreinterpretq_u16_u8(t9),  vreinterpretq_u16_u8(t11)));
	r[11] = vreinterpretq_u8_u16(vtrn2q_u16(vreinterpretq_u16_u8(t9),  vreinterpretq_u16_u8(t11)));
	r[12] = vreinterpretq_u8_u16(vtrn1q_u16(vreinterpretq_u16_u8(t12), vreinterpretq_u16_u8(t14)));
	r[14] = vreinterpretq_u8_u16(vtrn2q_u16(vreinterpretq_u16_u8(t12), vreinterpretq_u16_u8(t14)));
	r[13] = vreinterpretq_u8_u16(vtrn1q_u16(vreinterpretq_u16_u8(t13), vreinterpretq_u16_u8(t15)));
	r[15] = vreinterpretq_u8_u16(vtrn2q_u16(vreinterpretq_u16_u8(t13), vreinterpretq_u16_u8(t15)));

	/* Stage 3: 32-bit transpose */
	t0  = vreinterpretq_u8_u32(vtrn1q_u32(vreinterpretq_u32_u8(r[0]),  vreinterpretq_u32_u8(r[4])));
	t4  = vreinterpretq_u8_u32(vtrn2q_u32(vreinterpretq_u32_u8(r[0]),  vreinterpretq_u32_u8(r[4])));
	t1  = vreinterpretq_u8_u32(vtrn1q_u32(vreinterpretq_u32_u8(r[1]),  vreinterpretq_u32_u8(r[5])));
	t5  = vreinterpretq_u8_u32(vtrn2q_u32(vreinterpretq_u32_u8(r[1]),  vreinterpretq_u32_u8(r[5])));
	t2  = vreinterpretq_u8_u32(vtrn1q_u32(vreinterpretq_u32_u8(r[2]),  vreinterpretq_u32_u8(r[6])));
	t6  = vreinterpretq_u8_u32(vtrn2q_u32(vreinterpretq_u32_u8(r[2]),  vreinterpretq_u32_u8(r[6])));
	t3  = vreinterpretq_u8_u32(vtrn1q_u32(vreinterpretq_u32_u8(r[3]),  vreinterpretq_u32_u8(r[7])));
	t7  = vreinterpretq_u8_u32(vtrn2q_u32(vreinterpretq_u32_u8(r[3]),  vreinterpretq_u32_u8(r[7])));
	t8  = vreinterpretq_u8_u32(vtrn1q_u32(vreinterpretq_u32_u8(r[8]),  vreinterpretq_u32_u8(r[12])));
	t12 = vreinterpretq_u8_u32(vtrn2q_u32(vreinterpretq_u32_u8(r[8]),  vreinterpretq_u32_u8(r[12])));
	t9  = vreinterpretq_u8_u32(vtrn1q_u32(vreinterpretq_u32_u8(r[9]),  vreinterpretq_u32_u8(r[13])));
	t13 = vreinterpretq_u8_u32(vtrn2q_u32(vreinterpretq_u32_u8(r[9]),  vreinterpretq_u32_u8(r[13])));
	t10 = vreinterpretq_u8_u32(vtrn1q_u32(vreinterpretq_u32_u8(r[10]), vreinterpretq_u32_u8(r[14])));
	t14 = vreinterpretq_u8_u32(vtrn2q_u32(vreinterpretq_u32_u8(r[10]), vreinterpretq_u32_u8(r[14])));
	t11 = vreinterpretq_u8_u32(vtrn1q_u32(vreinterpretq_u32_u8(r[11]), vreinterpretq_u32_u8(r[15])));
	t15 = vreinterpretq_u8_u32(vtrn2q_u32(vreinterpretq_u32_u8(r[11]), vreinterpretq_u32_u8(r[15])));

	/* Stage 4: 64-bit transpose */
	r[0]  = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u8(t0),  vreinterpretq_u64_u8(t8)));
	r[8]  = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u8(t0),  vreinterpretq_u64_u8(t8)));
	r[1]  = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u8(t1),  vreinterpretq_u64_u8(t9)));
	r[9]  = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u8(t1),  vreinterpretq_u64_u8(t9)));
	r[2]  = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u8(t2),  vreinterpretq_u64_u8(t10)));
	r[10] = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u8(t2),  vreinterpretq_u64_u8(t10)));
	r[3]  = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u8(t3),  vreinterpretq_u64_u8(t11)));
	r[11] = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u8(t3),  vreinterpretq_u64_u8(t11)));
	r[4]  = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u8(t4),  vreinterpretq_u64_u8(t12)));
	r[12] = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u8(t4),  vreinterpretq_u64_u8(t12)));
	r[5]  = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u8(t5),  vreinterpretq_u64_u8(t13)));
	r[13] = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u8(t5),  vreinterpretq_u64_u8(t13)));
	r[6]  = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u8(t6),  vreinterpretq_u64_u8(t14)));
	r[14] = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u8(t6),  vreinterpretq_u64_u8(t14)));
	r[7]  = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u8(t7),  vreinterpretq_u64_u8(t15)));
	r[15] = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u8(t7),  vreinterpretq_u64_u8(t15)));
}

static inline void transpose_targets_16(
	int n_tasks, const ksw_batch16_task_t *tasks, const int active_init[16],
	int max_tlen, int8_t pad_sym, uint8_t * __restrict__ t_trans)
{
	int t, k, min_tlen = max_tlen;
	if (n_tasks == 16) {
		for (k = 0; k < 16; ++k) {
			if (!active_init[k]) { min_tlen = 0; break; }
			if (tasks[k].tlen < min_tlen) min_tlen = tasks[k].tlen;
		}
	} else {
		min_tlen = 0;
	}
	int vec_end = min_tlen & ~15;
	for (t = 0; t < vec_end; t += 16) {
		uint8x16_t blk[16];
		for (k = 0; k < 16; ++k)
			blk[k] = vld1q_u8(tasks[k].target + t);
		transpose16x16_u8(blk);
		for (k = 0; k < 16; ++k)
			vst1q_u8(t_trans + (size_t)(t + k) * 16, blk[k]);
	}
	if (vec_end < max_tlen) {
		memset(t_trans + (size_t)vec_end * 16, (uint8_t)pad_sym, (size_t)(max_tlen - vec_end) * 16);
		for (k = 0; k < n_tasks; ++k) {
			if (!active_init[k]) continue;
			const uint8_t *src = tasks[k].target;
			int len = tasks[k].tlen;
			uint8_t *dst = t_trans + k;
			for (t = vec_end; t < len; ++t)
				dst[(size_t)t * 16] = src[t];
		}
	}
}

static inline void transpose_queries_rev_16(
	int n_tasks, const ksw_batch16_task_t *tasks, const int active_init[16],
	int max_qlen, int8_t pad_sym, uint8_t * __restrict__ q_rev_trans)
{
	int j, k, min_qlen = max_qlen;
	if (n_tasks == 16) {
		for (k = 0; k < 16; ++k) {
			if (!active_init[k]) { min_qlen = 0; break; }
			if (tasks[k].qlen < min_qlen) min_qlen = tasks[k].qlen;
		}
	} else {
		min_qlen = 0;
	}
	int vec_end = min_qlen & ~15;
	for (j = 0; j < vec_end; j += 16) {
		uint8x16_t blk[16];
		for (k = 0; k < 16; ++k) {
			uint8x16_t v = vld1q_u8(tasks[k].query + j);
			v = vrev64q_u8(v);
			blk[k] = vextq_u8(v, v, 8);
		}
		transpose16x16_u8(blk);
		int base = max_qlen - 16 - j;
		for (k = 0; k < 16; ++k)
			vst1q_u8(q_rev_trans + (size_t)(base + k) * 16, blk[k]);
	}
	if (vec_end < max_qlen) {
		memset(q_rev_trans, (uint8_t)pad_sym, (size_t)(max_qlen - vec_end) * 16);
		for (k = 0; k < n_tasks; ++k) {
			if (!active_init[k]) continue;
			const uint8_t *src = tasks[k].query;
			int len = tasks[k].qlen;
			uint8_t *dst = q_rev_trans + (size_t)(max_qlen - 1) * 16 + k;
			for (j = vec_end; j < len; ++j)
				dst[-(ptrdiff_t)j * 16] = src[j];
		}
	}
}

static void ksw_backtrack_lane16(
	void *km, int is_rev,
	const uint8_t * __restrict__ p, const int * __restrict__ off_union, int n_col,
	int qlen, int tlen, int wl, int wr,
	int lane, int i0, int j0,
	int *m_cigar_, int *n_cigar_, uint32_t **cigar_)
{
	int n_cigar = 0, m_cigar = *m_cigar_, i = i0, j = j0, r, state = 0;
	uint32_t *cigar = *cigar_, tmp;
	if (wl >= tlen && wr >= qlen) {
		while (i >= 0 && j >= 0) {
			r = i + j;
			tmp = p[((size_t)r * (size_t)n_col + (size_t)(i - off_union[r])) * 16 + (size_t)lane];
			if (state == 0) state = tmp & 7;
			else if (!((tmp >> (state + 2)) & 1)) state = 0;
			if (state == 0) state = tmp & 7;
			if (state == 0) cigar = ksw_push_cigar(km, &n_cigar, &m_cigar, cigar, KSW_CIGAR_MATCH, 1), --i, --j;
			else if (state == 1 || state == 3) cigar = ksw_push_cigar(km, &n_cigar, &m_cigar, cigar, KSW_CIGAR_DEL, 1), --i;
			else cigar = ksw_push_cigar(km, &n_cigar, &m_cigar, cigar, KSW_CIGAR_INS, 1), --j;
		}
	} else {
		while (i >= 0 && j >= 0) {
			int force_state = -1;
			int st0 = 0, en0 = tlen - 1;
			r = i + j;
			if (st0 < r - qlen + 1) st0 = r - qlen + 1;
			if (st0 < ((r - wr + 1) >> 1)) st0 = (r - wr + 1) >> 1;
			if (en0 > r) en0 = r;
			if (en0 > ((r + wl) >> 1)) en0 = (r + wl) >> 1;
			if (i < st0) force_state = 2;
			if (i > en0) force_state = 1;
			tmp = force_state < 0 ? p[((size_t)r * (size_t)n_col + (size_t)(i - off_union[r])) * 16 + (size_t)lane] : 0;
			if (state == 0) state = tmp & 7;
			else if (!((tmp >> (state + 2)) & 1)) state = 0;
			if (state == 0) state = tmp & 7;
			if (force_state >= 0) state = force_state;
			if (state == 0) cigar = ksw_push_cigar(km, &n_cigar, &m_cigar, cigar, KSW_CIGAR_MATCH, 1), --i, --j;
			else if (state == 1 || state == 3) cigar = ksw_push_cigar(km, &n_cigar, &m_cigar, cigar, KSW_CIGAR_DEL, 1), --i;
			else cigar = ksw_push_cigar(km, &n_cigar, &m_cigar, cigar, KSW_CIGAR_INS, 1), --j;
		}
	}
	if (i >= 0) cigar = ksw_push_cigar(km, &n_cigar, &m_cigar, cigar, KSW_CIGAR_DEL, i + 1);
	if (j >= 0) cigar = ksw_push_cigar(km, &n_cigar, &m_cigar, cigar, KSW_CIGAR_INS, j + 1);
	if (!is_rev)
		for (i = 0; i < (n_cigar >> 1); ++i)
			tmp = cigar[i], cigar[i] = cigar[n_cigar - 1 - i], cigar[n_cigar - 1 - i] = tmp;
	*m_cigar_ = m_cigar, *n_cigar_ = n_cigar, *cigar_ = cigar;
}

/* =========================================================================
 * Zero-spill, __restrict__-qualified NEON inner row kernels (m <= 5 tbl2)
 * ========================================================================= */

static __attribute__((noinline)) void dp_row_score_only_tbl2(
	dp_cell16_t * __restrict__ dp,
	const uint8_t * __restrict__ t_trans,
	const uint8_t * __restrict__ qrr_trans,
	int st_union, int en_union,
	int8x16_t x1_, int8x16_t x21_, int8x16_t v1_,
	int8x16x2_t mat_tbl2, uint8x16_t vm_,
	int8x16_t q_, int8x16_t q2_,
	int8x16_t qe_, int8x16_t qe2_, int8x16_t sc_mch_)
{
	const int8x16_t zero_ = vdupq_n_s8(0);
	int t;
	for (t = st_union; t <= en_union; ++t) {
		dp_cell16_t *cell = &dp[t];
		uint8x16_t idx = vmlaq_u8(vld1q_u8(qrr_trans + (size_t)t * 16), vld1q_u8(t_trans + (size_t)t * 16), vm_);
		int8x16_t z = vqtbl2q_s8(mat_tbl2, idx);
		int8x16_t xt1 = x1_;   x1_  = cell->x;
		int8x16_t vt1 = v1_;   v1_  = cell->v;
		int8x16_t x2t1 = x21_; x21_ = cell->x2;
		int8x16_t ut = cell->u;
		int8x16_t a  = vaddq_s8(xt1, vt1);
		int8x16_t b  = vaddq_s8(cell->y, ut);
		int8x16_t a2 = vaddq_s8(x2t1, vt1);
		int8x16_t b2 = vaddq_s8(cell->y2, ut);
		z = vmaxq_s8(z, a);
		z = vmaxq_s8(z, b);
		z = vmaxq_s8(z, a2);
		z = vmaxq_s8(z, b2);
		z = vminq_s8(z, sc_mch_);
		cell->u = vsubq_s8(z, vt1);
		cell->v = vsubq_s8(z, ut);
		int8x16_t tq = vsubq_s8(z, q_);
		a = vsubq_s8(a, tq); b = vsubq_s8(b, tq);
		tq = vsubq_s8(z, q2_);
		a2 = vsubq_s8(a2, tq); b2 = vsubq_s8(b2, tq);
		cell->x  = vsubq_s8(vmaxq_s8(a,  zero_), qe_);
		cell->y  = vsubq_s8(vmaxq_s8(b,  zero_), qe_);
		cell->x2 = vsubq_s8(vmaxq_s8(a2, zero_), qe2_);
		cell->y2 = vsubq_s8(vmaxq_s8(b2, zero_), qe2_);
	}
}

static __attribute__((noinline)) void dp_row_cigar_left_tbl2(
	dp_cell16_t * __restrict__ dp,
	const uint8_t * __restrict__ t_trans,
	const uint8_t * __restrict__ qrr_trans,
	uint8_t * __restrict__ pr,
	int st_union, int en_union,
	int8x16_t x1_, int8x16_t x21_, int8x16_t v1_,
	int8x16x2_t mat_tbl2, uint8x16_t vm_,
	int8x16_t q_, int8x16_t q2_,
	int8x16_t qe_, int8x16_t qe2_, int8x16_t sc_mch_)
{
	const int8x16_t zero_ = vdupq_n_s8(0);
	const uint8x16_t c1_  = vdupq_n_u8(1),    c2_  = vdupq_n_u8(2);
	const uint8x16_t c3_  = vdupq_n_u8(3),    c4_  = vdupq_n_u8(4);
	const uint8x16_t c08_ = vdupq_n_u8(0x08), c10_ = vdupq_n_u8(0x10);
	const uint8x16_t c20_ = vdupq_n_u8(0x20), c40_ = vdupq_n_u8(0x40);
	int t;
	for (t = st_union; t <= en_union; ++t) {
		dp_cell16_t *cell = &dp[t];
		uint8x16_t idx = vmlaq_u8(vld1q_u8(qrr_trans + (size_t)t * 16), vld1q_u8(t_trans + (size_t)t * 16), vm_);
		int8x16_t z = vqtbl2q_s8(mat_tbl2, idx);
		int8x16_t xt1 = x1_;   x1_  = cell->x;
		int8x16_t vt1 = v1_;   v1_  = cell->v;
		int8x16_t x2t1 = x21_; x21_ = cell->x2;
		int8x16_t ut = cell->u;
		int8x16_t a  = vaddq_s8(xt1, vt1);
		int8x16_t b  = vaddq_s8(cell->y, ut);
		int8x16_t a2 = vaddq_s8(x2t1, vt1);
		int8x16_t b2 = vaddq_s8(cell->y2, ut);
		uint8x16_t d = vandq_u8(vcgtq_s8(a, z), c1_);
		z = vmaxq_s8(z, a);
		d = vbslq_u8(vcgtq_s8(b, z), c2_, d);
		z = vmaxq_s8(z, b);
		d = vbslq_u8(vcgtq_s8(a2, z), c3_, d);
		z = vmaxq_s8(z, a2);
		d = vbslq_u8(vcgtq_s8(b2, z), c4_, d);
		z = vmaxq_s8(z, b2);
		z = vminq_s8(z, sc_mch_);
		cell->u = vsubq_s8(z, vt1);
		cell->v = vsubq_s8(z, ut);
		int8x16_t tq = vsubq_s8(z, q_);
		a = vsubq_s8(a, tq); b = vsubq_s8(b, tq);
		tq = vsubq_s8(z, q2_);
		a2 = vsubq_s8(a2, tq); b2 = vsubq_s8(b2, tq);
		cell->x  = vsubq_s8(vmaxq_s8(a,  zero_), qe_);
		cell->y  = vsubq_s8(vmaxq_s8(b,  zero_), qe_);
		cell->x2 = vsubq_s8(vmaxq_s8(a2, zero_), qe2_);
		cell->y2 = vsubq_s8(vmaxq_s8(b2, zero_), qe2_);
		d = vorrq_u8(d, vandq_u8(vcgtq_s8(a,  zero_), c08_));
		d = vorrq_u8(d, vandq_u8(vcgtq_s8(b,  zero_), c10_));
		d = vorrq_u8(d, vandq_u8(vcgtq_s8(a2, zero_), c20_));
		d = vorrq_u8(d, vandq_u8(vcgtq_s8(b2, zero_), c40_));
		vst1q_u8(pr + (size_t)(t - st_union) * 16, d);
	}
}

static __attribute__((noinline)) void dp_row_cigar_right_tbl2(
	dp_cell16_t * __restrict__ dp,
	const uint8_t * __restrict__ t_trans,
	const uint8_t * __restrict__ qrr_trans,
	uint8_t * __restrict__ pr,
	int st_union, int en_union,
	int8x16_t x1_, int8x16_t x21_, int8x16_t v1_,
	int8x16x2_t mat_tbl2, uint8x16_t vm_,
	int8x16_t q_, int8x16_t q2_,
	int8x16_t qe_, int8x16_t qe2_, int8x16_t sc_mch_)
{
	const int8x16_t zero_ = vdupq_n_s8(0);
	const uint8x16_t c1_  = vdupq_n_u8(1),    c2_  = vdupq_n_u8(2);
	const uint8x16_t c3_  = vdupq_n_u8(3),    c4_  = vdupq_n_u8(4);
	const uint8x16_t c08_ = vdupq_n_u8(0x08), c10_ = vdupq_n_u8(0x10);
	const uint8x16_t c20_ = vdupq_n_u8(0x20), c40_ = vdupq_n_u8(0x40);
	int t;
	for (t = st_union; t <= en_union; ++t) {
		dp_cell16_t *cell = &dp[t];
		uint8x16_t idx = vmlaq_u8(vld1q_u8(qrr_trans + (size_t)t * 16), vld1q_u8(t_trans + (size_t)t * 16), vm_);
		int8x16_t z = vqtbl2q_s8(mat_tbl2, idx);
		int8x16_t xt1 = x1_;   x1_  = cell->x;
		int8x16_t vt1 = v1_;   v1_  = cell->v;
		int8x16_t x2t1 = x21_; x21_ = cell->x2;
		int8x16_t ut = cell->u;
		int8x16_t a  = vaddq_s8(xt1, vt1);
		int8x16_t b  = vaddq_s8(cell->y, ut);
		int8x16_t a2 = vaddq_s8(x2t1, vt1);
		int8x16_t b2 = vaddq_s8(cell->y2, ut);
		uint8x16_t d = vbicq_u8(c1_, vcgtq_s8(z, a));
		z = vmaxq_s8(z, a);
		d = vbslq_u8(vcgtq_s8(z, b), d, c2_);
		z = vmaxq_s8(z, b);
		d = vbslq_u8(vcgtq_s8(z, a2), d, c3_);
		z = vmaxq_s8(z, a2);
		d = vbslq_u8(vcgtq_s8(z, b2), d, c4_);
		z = vmaxq_s8(z, b2);
		z = vminq_s8(z, sc_mch_);
		cell->u = vsubq_s8(z, vt1);
		cell->v = vsubq_s8(z, ut);
		int8x16_t tq = vsubq_s8(z, q_);
		a = vsubq_s8(a, tq); b = vsubq_s8(b, tq);
		tq = vsubq_s8(z, q2_);
		a2 = vsubq_s8(a2, tq); b2 = vsubq_s8(b2, tq);
		cell->x  = vsubq_s8(vmaxq_s8(a,  zero_), qe_);
		cell->y  = vsubq_s8(vmaxq_s8(b,  zero_), qe_);
		cell->x2 = vsubq_s8(vmaxq_s8(a2, zero_), qe2_);
		cell->y2 = vsubq_s8(vmaxq_s8(b2, zero_), qe2_);
		d = vorrq_u8(d, vbicq_u8(c08_, vcgtq_s8(zero_, a)));
		d = vorrq_u8(d, vbicq_u8(c10_, vcgtq_s8(zero_, b)));
		d = vorrq_u8(d, vbicq_u8(c20_, vcgtq_s8(zero_, a2)));
		d = vorrq_u8(d, vbicq_u8(c40_, vcgtq_s8(zero_, b2)));
		vst1q_u8(pr + (size_t)(t - st_union) * 16, d);
	}
}

/* Fallback for m > 5 alphabets */
static inline int8x16_t compute_score_fallback(
	const uint8_t *t_trans, const uint8_t *qrr_trans, int t_idx,
	int8_t m, const int8_t *mat, int is_generic,
	int8x16_t sc_mch_, int8x16_t sc_mis_, int8x16_t sc_N_, int8x16_t m1_)
{
	if (!is_generic) {
		int8x16_t sq = vld1q_s8((const int8_t *)(t_trans + (size_t)t_idx * 16));
		int8x16_t st = vld1q_s8((const int8_t *)(qrr_trans + (size_t)t_idx * 16));
		uint8x16_t eq = vceqq_s8(sq, st);
		uint8x16_t nm = vorrq_u8(vceqq_s8(sq, m1_), vceqq_s8(st, m1_));
		int8x16_t z = vbslq_s8(eq, sc_mch_, sc_mis_);
		return vbslq_s8(nm, sc_N_, z);
	} else {
		int8_t sbuf[16];
		const uint8_t *tp = t_trans + (size_t)t_idx * 16;
		const uint8_t *qp = qrr_trans + (size_t)t_idx * 16;
		int kk;
		for (kk = 0; kk < 16; ++kk) sbuf[kk] = mat[tp[kk] * m + qp[kk]];
		return vld1q_s8(sbuf);
	}
}

void ksw_extd2_batch16_neon(
	void *km,
	int n_tasks,
	const ksw_batch16_task_t *tasks,
	int8_t m, const int8_t *mat,
	int8_t q, int8_t e, int8_t q2, int8_t e2,
	int zdrop, int end_bonus, int flag,
	ksw_extz_t *ez)
{
	int k, r, t;
	int active[16], active_init[16], n_active = 0;
	int qlen[16], tlen[16], wl[16], wr[16];
	int last_st[16], last_en[16];
	int32_t H0[16], last_H0_t[16];
	int max_qlen = 0, max_tlen = 0, max_r = 0, max_w = 0;
	int with_cigar = !(flag & KSW_EZ_SCORE_ONLY);
	int approx_max = !!(flag & KSW_EZ_APPROX_MAX);
	int is_right   = !!(flag & KSW_EZ_RIGHT);
	int is_generic = !!(flag & KSW_EZ_GENERIC_SC);
	int qe, max_sc, min_sc, long_thres, long_diff, n_col = 0;
	int use_tbl2 = 0;
	int8x16x2_t mat_tbl2;
	uint8x16_t vm_ = vdupq_n_u8((uint8_t)m);
	int8x16_t zero_, q_, q2_, qe_, qe2_, sc_mch_, sc_mis_, sc_N_, m1_;
	uint8_t *mem = 0, *t_trans = 0, *q_rev_trans = 0, *p = 0;
	dp_cell16_t *dp = 0;
	int32_t *H = 0;
	int *off_union = 0;

	if (n_tasks <= 0) return;
	if (n_tasks > 16) n_tasks = 16;

	for (k = 0; k < n_tasks; ++k) ksw_reset_extz(&ez[k]);
	if (m <= 1) return;

	if (q2 + e2 < q + e) {
		int8_t tmp = q; q = q2; q2 = tmp;
		tmp = e; e = e2; e2 = tmp;
	}
	qe = q + e;

	for (t = 1, max_sc = mat[0], min_sc = mat[1]; t < m * m; ++t) {
		max_sc = max_sc > mat[t] ? max_sc : mat[t];
		min_sc = min_sc < mat[t] ? min_sc : mat[t];
	}
	if (-min_sc > 2 * (q + e)) return;

	for (k = 0; k < 16; ++k) {
		active[k] = active_init[k] = 0;
		qlen[k] = tlen[k] = wl[k] = wr[k] = 0;
		last_st[k] = last_en[k] = -1;
		H0[k] = 0;
		last_H0_t[k] = 0;
	}
	for (k = 0; k < n_tasks; ++k) {
		if (tasks[k].qlen > 0 && tasks[k].tlen > 0) {
			int ql = tasks[k].qlen, tl = tasks[k].tlen;
			int wk = tasks[k].w < 0 ? (tl > ql ? tl : ql) : tasks[k].w;
			active[k] = active_init[k] = 1;
			qlen[k] = ql;
			tlen[k] = tl;
			wl[k] = wr[k] = wk;
			if (ql > max_qlen) max_qlen = ql;
			if (tl > max_tlen) max_tlen = tl;
			if (ql + tl - 1 > max_r) max_r = ql + tl - 1;
			if (wk > max_w) max_w = wk;
			++n_active;
		}
	}
	if (n_active == 0) return;

	long_thres = e != e2 ? (q2 - q) / (e - e2) - 1 : 0;
	if (q2 + e2 + long_thres * e2 > q + e + long_thres * e)
		++long_thres;
	long_diff = long_thres * (e - e2) - (q2 - q) - e2;

	{
		int8_t sc_N_val = mat[m * m - 1] == 0 ? (int8_t)(-e2) : mat[m * m - 1];
		zero_   = vdupq_n_s8(0);
		q_      = vdupq_n_s8(q);
		q2_     = vdupq_n_s8(q2);
		qe_     = vdupq_n_s8((int8_t)(q + e));
		qe2_    = vdupq_n_s8((int8_t)(q2 + e2));
		sc_mch_ = vdupq_n_s8(mat[0]);
		sc_mis_ = vdupq_n_s8(mat[1]);
		sc_N_   = vdupq_n_s8(sc_N_val);
		m1_     = vdupq_n_s8((int8_t)(m - 1));

		if (m <= 5) {
			int8_t tbl_buf[32];
			int a_i, b_i;
			memset(tbl_buf, 0, sizeof(tbl_buf));
			if (is_generic) {
				memcpy(tbl_buf, mat, (size_t)(m * m));
			} else {
				for (a_i = 0; a_i < m; ++a_i) {
					for (b_i = 0; b_i < m; ++b_i) {
						if (a_i == m - 1 || b_i == m - 1) tbl_buf[a_i * m + b_i] = sc_N_val;
						else tbl_buf[a_i * m + b_i] = (a_i == b_i) ? mat[0] : mat[1];
					}
				}
			}
			mat_tbl2.val[0] = vld1q_s8(tbl_buf);
			mat_tbl2.val[1] = vld1q_s8(tbl_buf + 16);
			use_tbl2 = 1;
		}
	}

	{
		size_t dp_bytes = (size_t)max_tlen * sizeof(dp_cell16_t);
		size_t tt_bytes = (size_t)max_tlen * 16;
		size_t qt_bytes = (size_t)max_qlen * 16;
		mem = (uint8_t *)kmalloc(km, dp_bytes + tt_bytes + qt_bytes + 32);
		dp = (dp_cell16_t *)(((uintptr_t)mem + 15) & ~(uintptr_t)15);
		t_trans = (uint8_t *)dp + dp_bytes;
		q_rev_trans = t_trans + tt_bytes;
	}

	{
		int8x16_t neg_qe  = vdupq_n_s8((int8_t)(-q - e));
		int8x16_t neg_qe2 = vdupq_n_s8((int8_t)(-q2 - e2));
		for (t = 0; t < max_tlen; ++t) {
			dp[t].u  = neg_qe;
			dp[t].v  = neg_qe;
			dp[t].x  = neg_qe;
			dp[t].y  = neg_qe;
			dp[t].x2 = neg_qe2;
			dp[t].y2 = neg_qe2;
		}
	}

	transpose_targets_16(n_tasks, tasks, active_init, max_tlen, (int8_t)(m - 1), t_trans);
	transpose_queries_rev_16(n_tasks, tasks, active_init, max_qlen, (int8_t)(m - 1), q_rev_trans);

	if (!approx_max) {
		int32x4_t v_ninf = vdupq_n_s32(KSW_NEG_INF);
		H = (int32_t *)kmalloc(km, (size_t)max_tlen * 16 * sizeof(int32_t));
		for (t = 0; t < max_tlen; ++t) {
			vst1q_s32(&H[(size_t)t * 16 + 0],  v_ninf);
			vst1q_s32(&H[(size_t)t * 16 + 4],  v_ninf);
			vst1q_s32(&H[(size_t)t * 16 + 8],  v_ninf);
			vst1q_s32(&H[(size_t)t * 16 + 12], v_ninf);
		}
	}

	if (with_cigar) {
		int min_len = max_qlen < max_tlen ? max_qlen : max_tlen;
		n_col = (min_len < max_w + 1 ? min_len : max_w + 1) + 1;
		p = (uint8_t *)kmalloc(km, (size_t)max_r * (size_t)n_col * 16);
		off_union = (int *)kmalloc(km, (size_t)max_r * sizeof(int));
	}

	/* Main anti-diagonal loop across all 16 tasks */
	for (r = 0; r < max_r && n_active > 0; ++r) {
		int st0[16], en0[16];
		int st_union = max_tlen, en_union = -1;
		int max_st0 = 0, min_en0 = max_tlen;
		int8_t bound_uv = (int8_t)(r == 0 ? -q - e : r < long_thres ? -e : r == long_thres ? long_diff : -e2);
		int8x16_t x1_, x21_, v1_;
		const uint8_t *qrr_trans = q_rev_trans + (ptrdiff_t)(max_qlen - 1 - r) * 16;

		for (k = 0; k < 16; ++k) {
			if (!active[k]) {
				st0[k] = max_tlen;
				en0[k] = -1;
				continue;
			}
			int s = 0, en = tlen[k] - 1;
			if (s < r - qlen[k] + 1) s = r - qlen[k] + 1;
			if (en > r) en = r;
			if (s < ((r - wr[k] + 1) >> 1)) s = (r - wr[k] + 1) >> 1;
			if (en > ((r + wl[k]) >> 1)) en = (r + wl[k]) >> 1;
			if (s > en) {
				ez[k].zdropped = 1;
				active[k] = 0;
				--n_active;
				st0[k] = max_tlen;
				en0[k] = -1;
				continue;
			}
			st0[k] = s;
			en0[k] = en;
			if (s < st_union) st_union = s;
			if (en > en_union) en_union = en;
			if (s > max_st0) max_st0 = s;
			if (en < min_en0) min_en0 = en;
		}
		if (n_active == 0 || st_union > en_union) break;

		if (st_union == 0) {
			x1_  = vdupq_n_s8((int8_t)(-q - e));
			x21_ = vdupq_n_s8((int8_t)(-q2 - e2));
			v1_  = vdupq_n_s8(bound_uv);
		} else {
			for (k = 0; k < 16; ++k) {
				if (!active[k]) continue;
				if (st0[k] == st_union && (st0[k] - 1 < last_st[k] || st0[k] - 1 > last_en[k])) {
					((int8_t *)&dp[st_union - 1].x)[k]  = (int8_t)(-q - e);
					((int8_t *)&dp[st_union - 1].x2)[k] = (int8_t)(-q2 - e2);
					((int8_t *)&dp[st_union - 1].v)[k]  = (int8_t)(-q - e);
				}
			}
			x1_  = dp[st_union - 1].x;
			x21_ = dp[st_union - 1].x2;
			v1_  = dp[st_union - 1].v;
		}
		for (k = 0; k < 16; ++k) {
			if (!active[k]) continue;
			if (st0[k] > st_union && (st0[k] - 1 < last_st[k] || st0[k] - 1 > last_en[k])) {
				((int8_t *)&dp[st0[k] - 1].x)[k]  = (int8_t)(-q - e);
				((int8_t *)&dp[st0[k] - 1].x2)[k] = (int8_t)(-q2 - e2);
				((int8_t *)&dp[st0[k] - 1].v)[k]  = (int8_t)(-q - e);
			}
			if (en0[k] < r && en0[k] > last_en[k]) {
				((int8_t *)&dp[en0[k]].y)[k]  = (int8_t)(-q - e);
				((int8_t *)&dp[en0[k]].y2)[k] = (int8_t)(-q2 - e2);
				((int8_t *)&dp[en0[k]].u)[k]  = (int8_t)(-q - e);
			}
		}
		if (en_union >= r) {
			dp[r].y  = vdupq_n_s8((int8_t)(-q - e));
			dp[r].y2 = vdupq_n_s8((int8_t)(-q2 - e2));
			dp[r].u  = vdupq_n_s8(bound_uv);
		}

		/* Core 16-way NEON DP inner loop */
		if (use_tbl2) {
			if (!with_cigar) {
				dp_row_score_only_tbl2(dp, t_trans, qrr_trans, st_union, en_union,
									   x1_, x21_, v1_, mat_tbl2, vm_,
									   q_, q2_, qe_, qe2_, sc_mch_);
			} else if (!is_right) {
				uint8_t *pr = p + ((size_t)r * (size_t)n_col) * 16;
				off_union[r] = st_union;
				assert(en_union - st_union + 1 <= n_col);
				dp_row_cigar_left_tbl2(dp, t_trans, qrr_trans, pr, st_union, en_union,
									   x1_, x21_, v1_, mat_tbl2, vm_,
									   q_, q2_, qe_, qe2_, sc_mch_);
			} else {
				uint8_t *pr = p + ((size_t)r * (size_t)n_col) * 16;
				off_union[r] = st_union;
				assert(en_union - st_union + 1 <= n_col);
				dp_row_cigar_right_tbl2(dp, t_trans, qrr_trans, pr, st_union, en_union,
										x1_, x21_, v1_, mat_tbl2, vm_,
										q_, q2_, qe_, qe2_, sc_mch_);
			}
		} else {
			uint8_t *pr = with_cigar ? (p + ((size_t)r * (size_t)n_col) * 16) : 0;
			if (with_cigar) {
				off_union[r] = st_union;
				assert(en_union - st_union + 1 <= n_col);
			}
			const uint8x16_t c1_ = vdupq_n_u8(1), c2_ = vdupq_n_u8(2), c3_ = vdupq_n_u8(3), c4_ = vdupq_n_u8(4);
			const uint8x16_t c08_ = vdupq_n_u8(0x08), c10_ = vdupq_n_u8(0x10), c20_ = vdupq_n_u8(0x20), c40_ = vdupq_n_u8(0x40);
			for (t = st_union; t <= en_union; ++t) {
				int8x16_t z = compute_score_fallback(t_trans, qrr_trans, t, m, mat, is_generic, sc_mch_, sc_mis_, sc_N_, m1_);
				dp_cell16_t *cell = &dp[t];
				int8x16_t xt1 = x1_; x1_ = cell->x;
				int8x16_t vt1 = v1_; v1_ = cell->v;
				int8x16_t x2t1 = x21_; x21_ = cell->x2;
				int8x16_t ut = cell->u;
				int8x16_t a  = vaddq_s8(xt1, vt1);
				int8x16_t b  = vaddq_s8(cell->y, ut);
				int8x16_t a2 = vaddq_s8(x2t1, vt1);
				int8x16_t b2 = vaddq_s8(cell->y2, ut);
				uint8x16_t d = vdupq_n_u8(0);
				if (!with_cigar) {
					z = vmaxq_s8(z, a); z = vmaxq_s8(z, b); z = vmaxq_s8(z, a2); z = vmaxq_s8(z, b2);
					z = vminq_s8(z, sc_mch_);
				} else if (!is_right) {
					d = vandq_u8(vcgtq_s8(a, z), c1_); z = vmaxq_s8(z, a);
					d = vbslq_u8(vcgtq_s8(b, z), c2_, d); z = vmaxq_s8(z, b);
					d = vbslq_u8(vcgtq_s8(a2, z), c3_, d); z = vmaxq_s8(z, a2);
					d = vbslq_u8(vcgtq_s8(b2, z), c4_, d); z = vmaxq_s8(z, b2);
					z = vminq_s8(z, sc_mch_);
				} else {
					d = vbicq_u8(c1_, vcgtq_s8(z, a)); z = vmaxq_s8(z, a);
					d = vbslq_u8(vcgtq_s8(z, b), d, c2_); z = vmaxq_s8(z, b);
					d = vbslq_u8(vcgtq_s8(z, a2), d, c3_); z = vmaxq_s8(z, a2);
					d = vbslq_u8(vcgtq_s8(z, b2), d, c4_); z = vmaxq_s8(z, b2);
					z = vminq_s8(z, sc_mch_);
				}
				cell->u = vsubq_s8(z, vt1);
				cell->v = vsubq_s8(z, ut);
				int8x16_t tmpq = vsubq_s8(z, q_);
				a = vsubq_s8(a, tmpq); b = vsubq_s8(b, tmpq);
				tmpq = vsubq_s8(z, q2_);
				a2 = vsubq_s8(a2, tmpq); b2 = vsubq_s8(b2, tmpq);
				cell->x  = vsubq_s8(vmaxq_s8(a,  zero_), qe_);
				cell->y  = vsubq_s8(vmaxq_s8(b,  zero_), qe_);
				cell->x2 = vsubq_s8(vmaxq_s8(a2, zero_), qe2_);
				cell->y2 = vsubq_s8(vmaxq_s8(b2, zero_), qe2_);
				if (with_cigar) {
					if (!is_right) {
						d = vorrq_u8(d, vandq_u8(vcgtq_s8(a,  zero_), c08_));
						d = vorrq_u8(d, vandq_u8(vcgtq_s8(b,  zero_), c10_));
						d = vorrq_u8(d, vandq_u8(vcgtq_s8(a2, zero_), c20_));
						d = vorrq_u8(d, vandq_u8(vcgtq_s8(b2, zero_), c40_));
					} else {
						d = vorrq_u8(d, vbicq_u8(c08_, vcgtq_s8(zero_, a)));
						d = vorrq_u8(d, vbicq_u8(c10_, vcgtq_s8(zero_, b)));
						d = vorrq_u8(d, vbicq_u8(c20_, vcgtq_s8(zero_, a2)));
						d = vorrq_u8(d, vbicq_u8(c40_, vcgtq_s8(zero_, b2)));
					}
					vst1q_u8(pr + (size_t)(t - st_union) * 16, d);
				}
			}
		}

		/* Update H[] / H0[] and Z-drop per task */
		if (!approx_max) {
			int32_t max_H_arr[16], max_t_arr[16];
			if (r > 0) {
				for (k = 0; k < 16; ++k) {
					if (!active[k]) {
						max_H_arr[k] = KSW_NEG_INF;
						max_t_arr[k] = -1;
						continue;
					}
					int ek = en0[k];
					int32_t h_en = (ek > 0)
						? (H[(size_t)(ek - 1) * 16 + k] + (int32_t)((const int8_t *)&dp[ek].u)[k])
						: (H[(size_t)ek * 16 + k] + (int32_t)((const int8_t *)&dp[ek].v)[k]);
					H[(size_t)ek * 16 + k] = h_en;
					max_H_arr[k] = h_en;
					max_t_arr[k] = ek;
				}
				int32x4_t mH0 = vld1q_s32(max_H_arr + 0),  mH1 = vld1q_s32(max_H_arr + 4);
				int32x4_t mH2 = vld1q_s32(max_H_arr + 8),  mH3 = vld1q_s32(max_H_arr + 12);
				int32x4_t mT0 = vld1q_s32(max_t_arr + 0),  mT1 = vld1q_s32(max_t_arr + 4);
				int32x4_t mT2 = vld1q_s32(max_t_arr + 8),  mT3 = vld1q_s32(max_t_arr + 12);

				int homogeneous_interior = (n_active == 16 && max_st0 == st_union && min_en0 == en_union);
				if (homogeneous_interior) {
					for (t = st_union; t < en_union; ++t) {
						int8x16_t vv = dp[t].v;
						int16x8_t lo = vmovl_s8(vget_low_s8(vv));
						int16x8_t hi = vmovl_s8(vget_high_s8(vv));
						int32x4_t d0 = vmovl_s16(vget_low_s16(lo));
						int32x4_t d1 = vmovl_s16(vget_high_s16(lo));
						int32x4_t d2 = vmovl_s16(vget_low_s16(hi));
						int32x4_t d3 = vmovl_s16(vget_high_s16(hi));
						int32_t *Hp = &H[(size_t)t * 16];
						int32x4_t h0 = vaddq_s32(vld1q_s32(Hp + 0),  d0);
						int32x4_t h1 = vaddq_s32(vld1q_s32(Hp + 4),  d1);
						int32x4_t h2 = vaddq_s32(vld1q_s32(Hp + 8),  d2);
						int32x4_t h3 = vaddq_s32(vld1q_s32(Hp + 12), d3);
						vst1q_s32(Hp + 0,  h0);
						vst1q_s32(Hp + 4,  h1);
						vst1q_s32(Hp + 8,  h2);
						vst1q_s32(Hp + 12, h3);
						int32x4_t vt = vdupq_n_s32(t);
						uint32x4_t c0 = vcgtq_s32(h0, mH0); mH0 = vbslq_s32(c0, h0, mH0); mT0 = vbslq_s32(c0, vt, mT0);
						uint32x4_t c1 = vcgtq_s32(h1, mH1); mH1 = vbslq_s32(c1, h1, mH1); mT1 = vbslq_s32(c1, vt, mT1);
						uint32x4_t c2 = vcgtq_s32(h2, mH2); mH2 = vbslq_s32(c2, h2, mH2); mT2 = vbslq_s32(c2, vt, mT2);
						uint32x4_t c3 = vcgtq_s32(h3, mH3); mH3 = vbslq_s32(c3, h3, mH3); mT3 = vbslq_s32(c3, vt, mT3);
					}
				} else {
					int32x4_t vst0_0 = vld1q_s32(st0 + 0),  vst0_1 = vld1q_s32(st0 + 4);
					int32x4_t vst0_2 = vld1q_s32(st0 + 8),  vst0_3 = vld1q_s32(st0 + 12);
					int32x4_t ven0_0 = vld1q_s32(en0 + 0),  ven0_1 = vld1q_s32(en0 + 4);
					int32x4_t ven0_2 = vld1q_s32(en0 + 8),  ven0_3 = vld1q_s32(en0 + 12);
					for (t = st_union; t < en_union; ++t) {
						int8x16_t vv = dp[t].v;
						int16x8_t lo = vmovl_s8(vget_low_s8(vv));
						int16x8_t hi = vmovl_s8(vget_high_s8(vv));
						int32x4_t d0 = vmovl_s16(vget_low_s16(lo));
						int32x4_t d1 = vmovl_s16(vget_high_s16(lo));
						int32x4_t d2 = vmovl_s16(vget_low_s16(hi));
						int32x4_t d3 = vmovl_s16(vget_high_s16(hi));
						int32_t *Hp = &H[(size_t)t * 16];
						int32x4_t vt = vdupq_n_s32(t);
						uint32x4_t m0 = vandq_u32(vcgeq_s32(vt, vst0_0), vcltq_s32(vt, ven0_0));
						uint32x4_t m1 = vandq_u32(vcgeq_s32(vt, vst0_1), vcltq_s32(vt, ven0_1));
						uint32x4_t m2 = vandq_u32(vcgeq_s32(vt, vst0_2), vcltq_s32(vt, ven0_2));
						uint32x4_t m3 = vandq_u32(vcgeq_s32(vt, vst0_3), vcltq_s32(vt, ven0_3));
						int32x4_t o0 = vld1q_s32(Hp + 0),  h0 = vaddq_s32(o0, d0);
						int32x4_t o1 = vld1q_s32(Hp + 4),  h1 = vaddq_s32(o1, d1);
						int32x4_t o2 = vld1q_s32(Hp + 8),  h2 = vaddq_s32(o2, d2);
						int32x4_t o3 = vld1q_s32(Hp + 12), h3 = vaddq_s32(o3, d3);
						vst1q_s32(Hp + 0,  vbslq_s32(m0, h0, o0));
						vst1q_s32(Hp + 4,  vbslq_s32(m1, h1, o1));
						vst1q_s32(Hp + 8,  vbslq_s32(m2, h2, o2));
						vst1q_s32(Hp + 12, vbslq_s32(m3, h3, o3));
						uint32x4_t c0 = vandq_u32(m0, vcgtq_s32(h0, mH0)); mH0 = vbslq_s32(c0, h0, mH0); mT0 = vbslq_s32(c0, vt, mT0);
						uint32x4_t c1 = vandq_u32(m1, vcgtq_s32(h1, mH1)); mH1 = vbslq_s32(c1, h1, mH1); mT1 = vbslq_s32(c1, vt, mT1);
						uint32x4_t c2 = vandq_u32(m2, vcgtq_s32(h2, mH2)); mH2 = vbslq_s32(c2, h2, mH2); mT2 = vbslq_s32(c2, vt, mT2);
						uint32x4_t c3 = vandq_u32(m3, vcgtq_s32(h3, mH3)); mH3 = vbslq_s32(c3, h3, mH3); mT3 = vbslq_s32(c3, vt, mT3);
					}
				}
				vst1q_s32(max_H_arr + 0,  mH0);
				vst1q_s32(max_H_arr + 4,  mH1);
				vst1q_s32(max_H_arr + 8,  mH2);
				vst1q_s32(max_H_arr + 12, mH3);
				vst1q_s32(max_t_arr + 0,  mT0);
				vst1q_s32(max_t_arr + 4,  mT1);
				vst1q_s32(max_t_arr + 8,  mT2);
				vst1q_s32(max_t_arr + 12, mT3);
			} else {
				const int8_t *v0 = (const int8_t *)&dp[0].v;
				for (k = 0; k < 16; ++k) {
					if (!active[k]) continue;
					H[k] = (int32_t)v0[k] - qe;
					max_H_arr[k] = H[k];
					max_t_arr[k] = 0;
				}
			}

			for (k = 0; k < 16; ++k) {
				if (!active[k]) continue;
				if (en0[k] == tlen[k] - 1 && H[(size_t)en0[k] * 16 + k] > ez[k].mte)
					ez[k].mte = H[(size_t)en0[k] * 16 + k], ez[k].mte_q = r - en0[k];
				if (r - st0[k] == qlen[k] - 1 && H[(size_t)st0[k] * 16 + k] > ez[k].mqe)
					ez[k].mqe = H[(size_t)st0[k] * 16 + k], ez[k].mqe_t = st0[k];
				if (ksw_apply_zdrop(&ez[k], 1, max_H_arr[k], r, max_t_arr[k], zdrop, e2)) {
					active[k] = 0;
					--n_active;
				} else {
					if (r == qlen[k] + tlen[k] - 2 && en0[k] == tlen[k] - 1)
						ez[k].score = H[(size_t)(tlen[k] - 1) * 16 + k];
					if (r == qlen[k] + tlen[k] - 2) {
						active[k] = 0;
						--n_active;
					}
				}
			}
		} else {
			for (k = 0; k < 16; ++k) {
				if (!active[k]) continue;
				if (r > 0) {
					int lt = last_H0_t[k];
					if (lt >= st0[k] && lt <= en0[k] && lt + 1 >= st0[k] && lt + 1 <= en0[k]) {
						int32_t d0 = ((const int8_t *)&dp[lt].v)[k];
						int32_t d1 = ((const int8_t *)&dp[lt + 1].u)[k];
						if (d0 > d1) H0[k] += d0;
						else H0[k] += d1, ++last_H0_t[k];
					} else if (lt >= st0[k] && lt <= en0[k]) {
						H0[k] += ((const int8_t *)&dp[lt].v)[k];
					} else {
						++last_H0_t[k];
						H0[k] += ((const int8_t *)&dp[last_H0_t[k]].u)[k];
					}
				} else {
					H0[k] = (int32_t)((const int8_t *)&dp[0].v)[k] - qe;
					last_H0_t[k] = 0;
				}
				if ((flag & KSW_EZ_APPROX_DROP) && ksw_apply_zdrop(&ez[k], 1, H0[k], r, last_H0_t[k], zdrop, e2)) {
					active[k] = 0;
					--n_active;
				} else {
					if (r == qlen[k] + tlen[k] - 2 && en0[k] == tlen[k] - 1)
						ez[k].score = H0[k];
					if (r == qlen[k] + tlen[k] - 2) {
						active[k] = 0;
						--n_active;
					}
				}
			}
		}

		for (k = 0; k < 16; ++k) {
			if (st0[k] <= en0[k]) {
				last_st[k] = st0[k];
				last_en[k] = en0[k];
			}
		}
	}

	kfree(km, mem);
	if (!approx_max) kfree(km, H);

	if (with_cigar) {
		int rev_cigar = !!(flag & KSW_EZ_REV_CIGAR);
		for (k = 0; k < n_tasks; ++k) {
			if (!active_init[k]) continue;
			if (!ez[k].zdropped && !(flag & KSW_EZ_EXTZ_ONLY)) {
				ksw_backtrack_lane16(km, rev_cigar, p, off_union, n_col, qlen[k], tlen[k], wl[k], wr[k],
									 k, tlen[k] - 1, qlen[k] - 1, &ez[k].m_cigar, &ez[k].n_cigar, &ez[k].cigar);
			} else if (!ez[k].zdropped && (flag & KSW_EZ_EXTZ_ONLY) && ez[k].mqe + end_bonus > (int)ez[k].max) {
				ez[k].reach_end = 1;
				ksw_backtrack_lane16(km, rev_cigar, p, off_union, n_col, qlen[k], tlen[k], wl[k], wr[k],
									 k, ez[k].mqe_t, qlen[k] - 1, &ez[k].m_cigar, &ez[k].n_cigar, &ez[k].cigar);
			} else if (ez[k].max_t >= 0 && ez[k].max_q >= 0) {
				ksw_backtrack_lane16(km, rev_cigar, p, off_union, n_col, qlen[k], tlen[k], wl[k], wr[k],
									 k, ez[k].max_t, ez[k].max_q, &ez[k].m_cigar, &ez[k].n_cigar, &ez[k].cigar);
			}
		}
		kfree(km, p);
		kfree(km, off_union);
	}
}

typedef struct {
	int idx;
	int key;
} batch_order_t;

static int cmp_batch_order(const void *a, const void *b)
{
	int ka = ((const batch_order_t *)a)->key;
	int kb = ((const batch_order_t *)b)->key;
	return (ka > kb) - (ka < kb);
}

void ksw_extd2_batch_neon(
	void *km,
	int n_tasks,
	const ksw_batch16_task_t *tasks,
	int8_t m, const int8_t *mat,
	int8_t q, int8_t e, int8_t q2, int8_t e2,
	int zdrop, int end_bonus, int flag,
	ksw_extz_t *ez)
{
	int i, j;
	if (n_tasks <= 0) return;
	if (n_tasks <= 16) {
		ksw_extd2_batch16_neon(km, n_tasks, tasks, m, mat, q, e, q2, e2, zdrop, end_bonus, flag, ez);
		return;
	}
	batch_order_t *ord = (batch_order_t *)kmalloc(km, (size_t)n_tasks * sizeof(batch_order_t));
	for (i = 0; i < n_tasks; ++i) {
		ord[i].idx = i;
		ord[i].key = tasks[i].qlen + tasks[i].tlen;
	}
	qsort(ord, (size_t)n_tasks, sizeof(batch_order_t), cmp_batch_order);

	for (i = 0; i < n_tasks; i += 16) {
		int cnt = n_tasks - i < 16 ? n_tasks - i : 16;
		ksw_batch16_task_t tile[16];
		ksw_extz_t tile_ez[16];
		for (j = 0; j < cnt; ++j) {
			tile[j] = tasks[ord[i + j].idx];
			tile_ez[j] = ez[ord[i + j].idx];
		}
		ksw_extd2_batch16_neon(km, cnt, tile, m, mat, q, e, q2, e2, zdrop, end_bonus, flag, tile_ez);
		for (j = 0; j < cnt; ++j)
			ez[ord[i + j].idx] = tile_ez[j];
	}
	kfree(km, ord);
}

#else /* Non-ARM64 fallback */

void ksw_extd2_batch16_neon(
	void *km, int n_tasks, const ksw_batch16_task_t *tasks,
	int8_t m, const int8_t *mat,
	int8_t q, int8_t e, int8_t q2, int8_t e2,
	int zdrop, int end_bonus, int flag, ksw_extz_t *ez)
{
	int k;
	for (k = 0; k < n_tasks; ++k)
		ksw_extd2_sse(km, tasks[k].qlen, tasks[k].query, tasks[k].tlen, tasks[k].target,
					  m, mat, q, e, q2, e2, tasks[k].w, zdrop, end_bonus, flag, &ez[k]);
}

void ksw_extd2_batch_neon(
	void *km, int n_tasks, const ksw_batch16_task_t *tasks,
	int8_t m, const int8_t *mat,
	int8_t q, int8_t e, int8_t q2, int8_t e2,
	int zdrop, int end_bonus, int flag, ksw_extz_t *ez)
{
	ksw_extd2_batch16_neon(km, n_tasks, tasks, m, mat, q, e, q2, e2, zdrop, end_bonus, flag, ez);
}

#endif
