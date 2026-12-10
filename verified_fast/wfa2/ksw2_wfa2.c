#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <limits.h>
#include "ksw2_wfa2.h"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define WFA_USE_NEON 1
#else
#define WFA_USE_NEON 0
#endif

/* int16_t wavefront cell representation: supports sequences up to 30,000 bp
 * with 2x smaller memory footprint and 8-wide NEON SIMD wavefront updates. */
#define WFA_MAX_LEN      30000
#define WF_NEG_INF       ((int16_t)-30000)

/* Stack fast-path sizes: zero heap allocations for small/medium alignments */
#define WFA_STACK_CELLS  32768  /* 64 KB */
#define WFA_STACK_SCORES 512    /* 512 score levels */

/* Hard caps before falling back to ksw_extd2_sse */
#define WFA_MAX_SCORES   4096
#define WFA_MAX_CELLS    1048576 /* 2 MB max arena */

typedef struct {
	int32_t lo;   /* lowest active diagonal k (lo > hi => empty) */
	int32_t hi;   /* highest active diagonal k */
	int32_t off;  /* start index in int16_t pool for diagonal lo */
} wfa_wf_t;

typedef struct {
	wfa_wf_t M;
	wfa_wf_t I1;
	wfa_wf_t D1;
	wfa_wf_t I2;
	wfa_wf_t D2;
} wfa_slice_t;

static inline int wfa_gcd(int a, int b)
{
	while (b != 0) {
		int t = a % b;
		a = b;
		b = t;
	}
	return a > 0 ? a : 1;
}

/* Fast 64-bit SWAR check for any base >= (m - 1).
 * For standard DNA (m == 5, bases 0..3 = ACGT, 4 = N), any byte >= 4 has
 * bit 2..7 set, so (word & 0xFCFCFCFCFCFCFCFCULL) != 0 iff a wildcard exists. */
static inline int wfa_has_wildcard(const uint8_t *seq, int len, int8_t m)
{
	int i = 0;
	uint8_t wild = (uint8_t)(m - 1);
	if (wild == 4) {
		for (; i + 8 <= len; i += 8) {
			uint64_t w;
			memcpy(&w, seq + i, 8);
			if (w & 0xFCFCFCFCFCFCFCFCULL) return 1;
		}
	}
	for (; i < len; ++i) {
		if (seq[i] >= wild) return 1;
	}
	return 0;
}

/* Backward 64-bit LCP extension from suffix-consumed (h, v).
 * Compares target[tlen - 1 - h] vs query[qlen - 1 - v] going backwards.
 * On little-endian ARM64, __builtin_clzll(tw ^ qw) >> 3 is a single CLZ + LSR. */
static inline int16_t wfa_extend_backward(const uint8_t *target, int tlen,
                                          const uint8_t *query, int qlen,
                                          int16_t h, int32_t k)
{
	int32_t t_pos = tlen - (int32_t)h;
	int32_t q_pos = qlen - ((int32_t)h - k);
	int32_t rem = t_pos < q_pos ? t_pos : q_pos;

#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
	while (rem >= 8) {
		uint64_t tw, qw, diff;
		memcpy(&tw, target + t_pos - 8, 8);
		memcpy(&qw, query + q_pos - 8, 8);
		diff = tw ^ qw;
		if (diff == 0) {
			t_pos -= 8;
			q_pos -= 8;
			rem -= 8;
			h = (int16_t)(h + 8);
		} else {
			int eq = __builtin_clzll(diff) >> 3;
			return (int16_t)(h + eq);
		}
	}
#endif
	while (rem > 0 && target[t_pos - 1] == query[q_pos - 1]) {
		--t_pos;
		--q_pos;
		--rem;
		++h;
	}
	return h;
}

static inline int16_t wf_get(const wfa_wf_t *wf, const int16_t *pool, int32_t k)
{
	if (k < wf->lo || k > wf->hi) return WF_NEG_INF;
	return pool[wf->off + (k - wf->lo)];
}

static inline int wfa_ensure_cells(void *km, int16_t **pool, int32_t *cap,
                                   int32_t *is_heap, int32_t need, int32_t max_cells)
{
	int32_t new_cap;
	int16_t *new_pool;
	if (need <= *cap) return 1;
	if (need > max_cells) return 0;
	new_cap = *cap;
	while (new_cap < need) {
		if (new_cap >= max_cells / 2) {
			new_cap = max_cells;
			break;
		}
		new_cap <<= 1;
	}
	if (*is_heap) {
		new_pool = (int16_t*)krealloc(km, *pool, (size_t)new_cap * sizeof(int16_t));
		if (!new_pool) return 0;
	} else {
		new_pool = (int16_t*)kmalloc(km, (size_t)new_cap * sizeof(int16_t));
		if (!new_pool) return 0;
		memcpy(new_pool, *pool, (size_t)(*cap) * sizeof(int16_t));
		*is_heap = 1;
	}
	*pool = new_pool;
	*cap = new_cap;
	return 1;
}

static inline int wfa_ensure_slices(void *km, wfa_slice_t **slices, int32_t *cap,
                                    int32_t *is_heap, int32_t need, int32_t max_scores)
{
	int32_t new_cap;
	wfa_slice_t *new_slices;
	if (need <= *cap) return 1;
	if (need > max_scores) return 0;
	new_cap = *cap;
	while (new_cap < need) {
		if (new_cap >= max_scores / 2) {
			new_cap = max_scores;
			break;
		}
		new_cap <<= 1;
	}
	if (*is_heap) {
		new_slices = (wfa_slice_t*)krealloc(km, *slices, (size_t)new_cap * sizeof(wfa_slice_t));
		if (!new_slices) return 0;
	} else {
		new_slices = (wfa_slice_t*)kmalloc(km, (size_t)new_cap * sizeof(wfa_slice_t));
		if (!new_slices) return 0;
		memcpy(new_slices, *slices, (size_t)(*cap) * sizeof(wfa_slice_t));
		*is_heap = 1;
	}
	*slices = new_slices;
	*cap = new_cap;
	return 1;
}

static inline void wfa_empty_slice(wfa_slice_t *sl)
{
	sl->M.lo = 1;  sl->M.hi = 0;  sl->M.off = 0;
	sl->I1.lo = 1; sl->I1.hi = 0; sl->I1.off = 0;
	sl->D1.lo = 1; sl->D1.hi = 0; sl->D1.off = 0;
	sl->I2.lo = 1; sl->I2.hi = 0; sl->I2.off = 0;
	sl->D2.lo = 1; sl->D2.hi = 0; sl->D2.off = 0;
}

static inline void wfa_range_add(int32_t *lo, int32_t *hi, const wfa_wf_t *src, int32_t dk)
{
	if (src->lo <= src->hi) {
		int32_t slo = src->lo + dk;
		int32_t shi = src->hi + dk;
		if (*lo > *hi) {
			*lo = slo;
			*hi = shi;
		} else {
			if (slo < *lo) *lo = slo;
			if (shi > *hi) *hi = shi;
		}
	}
}

/* Fill dst[0..len-1] with WF_NEG_INF */
static inline void wfa_fill_neginf(int16_t *dst, int32_t len)
{
	int32_t i = 0;
#if WFA_USE_NEON
	int16x8_t vinf = vdupq_n_s16(WF_NEG_INF);
	for (; i + 8 <= len; i += 8)
		vst1q_s16(dst + i, vinf);
#endif
	for (; i < len; ++i)
		dst[i] = WF_NEG_INF;
}

/* dst[k - dst_lo] = max(dst[k - dst_lo], src[k - dk - src_lo]) over overlap */
static inline void wfa_max_into(int16_t *dst, int32_t dst_lo, int32_t dst_hi,
                                const wfa_wf_t *src, const int16_t *pool, int32_t dk)
{
	int32_t ov_lo, ov_hi, len, i;
	const int16_t *sp;
	int16_t *dp;
	if (!src || src->lo > src->hi) return;
	ov_lo = src->lo + dk;
	ov_hi = src->hi + dk;
	if (ov_lo < dst_lo) ov_lo = dst_lo;
	if (ov_hi > dst_hi) ov_hi = dst_hi;
	if (ov_lo > ov_hi) return;
	len = ov_hi - ov_lo + 1;
	sp = pool + src->off + (ov_lo - dk - src->lo);
	dp = dst + (ov_lo - dst_lo);
	i = 0;
#if WFA_USE_NEON
	for (; i + 8 <= len; i += 8) {
		int16x8_t a = vld1q_s16(dp + i);
		int16x8_t b = vld1q_s16(sp + i);
		vst1q_s16(dp + i, vmaxq_s16(a, b));
	}
#endif
	for (; i < len; ++i) {
		if (sp[i] > dp[i]) dp[i] = sp[i];
	}
}

/* dst[k - dst_lo] = max(dst[k - dst_lo], src[k - dk - src_lo] + 1) over overlap */
static inline void wfa_max_add1_into(int16_t *dst, int32_t dst_lo, int32_t dst_hi,
                                     const wfa_wf_t *src, const int16_t *pool, int32_t dk)
{
	int32_t ov_lo, ov_hi, len, i;
	const int16_t *sp;
	int16_t *dp;
	if (!src || src->lo > src->hi) return;
	ov_lo = src->lo + dk;
	ov_hi = src->hi + dk;
	if (ov_lo < dst_lo) ov_lo = dst_lo;
	if (ov_hi > dst_hi) ov_hi = dst_hi;
	if (ov_lo > ov_hi) return;
	len = ov_hi - ov_lo + 1;
	sp = pool + src->off + (ov_lo - dk - src->lo);
	dp = dst + (ov_lo - dst_lo);
	i = 0;
#if WFA_USE_NEON
	{
		int16x8_t vone = vdupq_n_s16(1);
		for (; i + 8 <= len; i += 8) {
			int16x8_t a = vld1q_s16(dp + i);
			int16x8_t b = vaddq_s16(vld1q_s16(sp + i), vone);
			vst1q_s16(dp + i, vmaxq_s16(a, b));
		}
	}
#endif
	for (; i < len; ++i) {
		int16_t v = (int16_t)(sp[i] + 1);
		if (v > dp[i]) dp[i] = v;
	}
}

/* Clamp Insertion wavefront: valid iff 0 <= h && h <= qlen + k */
static inline void wfa_clamp_ins(int16_t *dst, int32_t lo, int32_t hi, int32_t qlen,
                                 wfa_wf_t *out, int32_t off, int32_t *pool_used)
{
	int32_t len = hi - lo + 1;
	int32_t i = 0;
#if WFA_USE_NEON
	{
		static const int16_t ramp[8] = {0, 1, 2, 3, 4, 5, 6, 7};
		int16x8_t vzero = vdupq_n_s16(0);
		int16x8_t vinf  = vdupq_n_s16(WF_NEG_INF);
		int16x8_t vstep = vdupq_n_s16(8);
		int16x8_t vmaxh = vaddq_s16(vdupq_n_s16((int16_t)(qlen + lo)), vld1q_s16(ramp));
		for (; i + 8 <= len; i += 8) {
			int16x8_t v = vld1q_s16(dst + i);
			/* valid iff v >= 0 && v <= qlen + k */
			uint16x8_t ok = vandq_u16(vcgeq_s16(v, vzero), vcleq_s16(v, vmaxh));
			vst1q_s16(dst + i, vbslq_s16(ok, v, vinf));
			vmaxh = vaddq_s16(vmaxh, vstep);
		}
	}
#endif
	for (; i < len; ++i) {
		int16_t v = dst[i];
		int32_t k = lo + i;
		if (v < 0 || (int32_t)v - k > qlen) dst[i] = WF_NEG_INF;
	}
	/* Trim leading/trailing WF_NEG_INF */
	{
		int32_t l = 0, r = len - 1;
		while (l <= r && dst[l] < 0) ++l;
		while (r >= l && dst[r] < 0) --r;
		if (l <= r) {
			out->lo = lo + l;
			out->hi = lo + r;
			out->off = off + l;
			*pool_used = off + r + 1;
		}
	}
}

/* Clamp Deletion wavefront: valid iff 1 <= h && h <= tlen */
static inline void wfa_clamp_del(int16_t *dst, int32_t lo, int32_t hi, int32_t tlen,
                                 wfa_wf_t *out, int32_t off, int32_t *pool_used)
{
	int32_t len = hi - lo + 1;
	int32_t i = 0;
#if WFA_USE_NEON
	{
		int16x8_t vone  = vdupq_n_s16(1);
		int16x8_t vtlen = vdupq_n_s16((int16_t)tlen);
		int16x8_t vinf  = vdupq_n_s16(WF_NEG_INF);
		for (; i + 8 <= len; i += 8) {
			int16x8_t v = vld1q_s16(dst + i);
			uint16x8_t ok = vandq_u16(vcgeq_s16(v, vone), vcleq_s16(v, vtlen));
			vst1q_s16(dst + i, vbslq_s16(ok, v, vinf));
		}
	}
#endif
	for (; i < len; ++i) {
		int16_t v = dst[i];
		if (v < 1 || (int32_t)v > tlen) dst[i] = WF_NEG_INF;
	}
	{
		int32_t l = 0, r = len - 1;
		while (l <= r && dst[l] < 0) ++l;
		while (r >= l && dst[r] < 0) --r;
		if (l <= r) {
			out->lo = lo + l;
			out->hi = lo + r;
			out->off = off + l;
			*pool_used = off + r + 1;
		}
	}
}

/* Clamp M mismatch wavefront: valid iff 1 <= h && h <= min(tlen, qlen + k) */
static inline void wfa_clamp_m(int16_t *dst, int32_t lo, int32_t hi, int32_t tlen, int32_t qlen)
{
	int32_t len = hi - lo + 1;
	int32_t i = 0;
#if WFA_USE_NEON
	{
		static const int16_t ramp[8] = {0, 1, 2, 3, 4, 5, 6, 7};
		int16x8_t vone  = vdupq_n_s16(1);
		int16x8_t vtlen = vdupq_n_s16((int16_t)tlen);
		int16x8_t vinf  = vdupq_n_s16(WF_NEG_INF);
		int16x8_t vstep = vdupq_n_s16(8);
		int16x8_t vqk   = vaddq_s16(vdupq_n_s16((int16_t)(qlen + lo)), vld1q_s16(ramp));
		for (; i + 8 <= len; i += 8) {
			int16x8_t v = vld1q_s16(dst + i);
			int16x8_t vmaxh = vminq_s16(vtlen, vqk);
			uint16x8_t ok = vandq_u16(vcgeq_s16(v, vone), vcleq_s16(v, vmaxh));
			vst1q_s16(dst + i, vbslq_s16(ok, v, vinf));
			vqk = vaddq_s16(vqk, vstep);
		}
	}
#endif
	for (; i < len; ++i) {
		int16_t v = dst[i];
		int32_t k = lo + i;
		int32_t max_h = tlen < (qlen + k) ? tlen : (qlen + k);
		if (v < 1 || (int32_t)v > max_h) dst[i] = WF_NEG_INF;
	}
}

enum {
	WFA_ST_M  = 0,
	WFA_ST_D1 = 1,
	WFA_ST_I1 = 2,
	WFA_ST_D2 = 3,
	WFA_ST_I2 = 4
};

int ksw_extd2_wfa2(void *km, int qlen, const uint8_t *query, int tlen, const uint8_t *target,
                   int8_t m, const int8_t *mat,
                   int8_t q, int8_t e, int8_t q2, int8_t e2,
                   int w, int zdrop, int end_bonus, int flag, ksw_extz_t *ez)
{
	int a, b, px, po1, pe1, po2, pe2, g, po1e1, po2e2, pe_min;
	int32_t k_end, band_w, band_limited;
	int32_t s_max, max_cells;
	int16_t stack_pool[WFA_STACK_CELLS];
	wfa_slice_t stack_slices[WFA_STACK_SCORES];
	int16_t *pool = stack_pool;
	wfa_slice_t *slices = stack_slices;
	int32_t pool_cap = WFA_STACK_CELLS, pool_used = 0, pool_heap = 0;
	int32_t slice_cap = WFA_STACK_SCORES, slice_heap = 0;
	int32_t s, s_opt = -1;

	(void)end_bonus;

	/* 1. Fast eligibility guards */
	if (m <= 1 || qlen <= 0 || tlen <= 0 || qlen > WFA_MAX_LEN || tlen > WFA_MAX_LEN)
		return 0;
	if (flag & (KSW_EZ_EXTZ_ONLY | KSW_EZ_GENERIC_SC | KSW_EZ_RIGHT | KSW_EZ_APPROX_DROP))
		return 0;
	if (!(flag & KSW_EZ_APPROX_MAX) && zdrop >= 0) return 0;

	/* Normalize dual-affine parameters identically to ksw_extd2_sse */
	if (q2 + e2 < q + e) {
		int8_t tmp;
		tmp = q; q = q2; q2 = tmp;
		tmp = e; e = e2; e2 = tmp;
	}

	a = (int)mat[0];
	b = -(int)mat[1];
	if (a <= 0 || b < 0 || q < 0 || e < 0 || q2 < 0 || e2 < 0) return 0;
	if (b > 2 * ((int)q + (int)e)) return 0;

	/* Band checks */
	if (w < 0) {
		band_w = tlen > qlen ? tlen : qlen;
		band_limited = 0;
	} else {
		band_w = w;
		band_limited = (w < (tlen > qlen ? tlen : qlen));
	}
	k_end = (int32_t)(tlen - qlen);
	if (k_end < -band_w || k_end > band_w) return 0;
	if (band_limited && (k_end <= -(band_w - 16) || k_end >= (band_w - 16))) return 0;

	/* Reject sequences containing wildcard base (m - 1, typically 'N'=4) */
	if (wfa_has_wildcard(query, qlen, m) || wfa_has_wildcard(target, tlen, m))
		return 0;

	/* 2. Exact penalty transformation */
	px  = 2 * (a + b);
	po1 = 2 * (int)q;
	pe1 = a + 2 * (int)e;
	po2 = 2 * (int)q2;
	pe2 = a + 2 * (int)e2;
	if (px <= 0 || pe1 <= 0 || pe2 <= 0) return 0;

	g = wfa_gcd(px, wfa_gcd(po1, wfa_gcd(pe1, wfa_gcd(po2, pe2))));
	px  /= g;
	po1 /= g;
	pe1 /= g;
	po2 /= g;
	pe2 /= g;
	po1e1 = po1 + pe1;
	po2e2 = po2 + pe2;
	pe_min = pe1 < pe2 ? pe1 : pe2;

	/* 3. Adaptive score & cell budgets tuned to the exact WFA2 vs 16-wide NEON DP crossover.
	 * Stock ksw_extd2_sse evaluates ~min(qlen,tlen) * eff_w cells at 16 cells/SIMD-iter.
	 * Exact dual-affine WFA2 beats NEON DP when total wavefront cells <= ~dp_budget / 8
	 * (typically <= 3-4% divergence). Abort early otherwise to keep fallback overhead < 3%. */
	{
		int32_t min_len = qlen < tlen ? qlen : tlen;
		int32_t max_len = qlen > tlen ? qlen : tlen;
		int32_t eff_w = band_w < max_len ? band_w : max_len;
		int64_t dp_budget = (int64_t)min_len * (int64_t)(eff_w + 16);

		/* For tiny alignments (< 64 bp), 16-wide NEON DP is already < 0.5 us;
		 * only run WFA2 on tiny alignments if they are an exact match (s == 0). */
		if (min_len < 64) {
			if (k_end == 0 && (int32_t)wfa_extend_backward(target, tlen, query, qlen, 0, 0) == tlen) {
				ksw_reset_extz(ez);
				ez->score = a * tlen;
				if (!(flag & KSW_EZ_SCORE_ONLY)) {
					ez->cigar = ksw_push_cigar(km, &ez->n_cigar, &ez->m_cigar, ez->cigar, KSW_CIGAR_MATCH, tlen);
				}
				return 1;
			}
			return 0;
		}

		max_cells = (int32_t)(dp_budget / 16);
		if (max_cells < 1024) max_cells = 1024;
		if (max_cells > WFA_MAX_CELLS) max_cells = WFA_MAX_CELLS;

		/* Score budget: ~3% divergence (exact crossover vs 16-wide NEON DP) */
		s_max = (int32_t)((int64_t)max_len * px / 30 + po2 + 20 * pe2);
		if (s_max < 64) s_max = 64;
		if (s_max > WFA_MAX_SCORES - 1) s_max = WFA_MAX_SCORES - 1;

		/* Instant O(1) pre-check: if |k_end| alone exceeds s_max, fall back immediately */
		{
			int32_t abs_k = k_end < 0 ? -k_end : k_end;
			if (abs_k * pe_min > s_max) return 0;
		}
	}

	/* 4. Initialize s = 0 */
	wfa_empty_slice(&slices[0]);
	slices[0].M.lo = 0;
	slices[0].M.hi = 0;
	slices[0].M.off = 0;
	pool[0] = wfa_extend_backward(target, tlen, query, qlen, 0, 0);
	pool_used = 1;

	if (k_end == 0 && (int32_t)pool[0] == tlen) {
		s_opt = 0;
		goto backtrack;
	}

	/* 5. Main Wavefront Loop */
	for (s = 1; s <= s_max; ++s) {
		wfa_slice_t *cur;
		int32_t i1_lo = 1, i1_hi = 0;
		int32_t d1_lo = 1, d1_hi = 0;
		int32_t i2_lo = 1, i2_hi = 0;
		int32_t d2_lo = 1, d2_hi = 0;
		int32_t m_lo = 1, m_hi = 0;
		int32_t k_min_reach, k_max_reach, max_dk_rem;

		if (s >= slice_cap) {
			if (!wfa_ensure_slices(km, &slices, &slice_cap, &slice_heap, s + 1, s_max + 1))
				goto fallback;
		}
		cur = &slices[s];
		wfa_empty_slice(cur);

		max_dk_rem = (s_max - s) / pe_min;
		k_min_reach = k_end - max_dk_rem;
		k_max_reach = k_end + max_dk_rem;
		if (k_min_reach < -qlen) k_min_reach = -qlen;
		if (k_max_reach > tlen)  k_max_reach = tlen;
		if (k_min_reach < -band_w) k_min_reach = -band_w;
		if (k_max_reach > band_w)  k_max_reach = band_w;

		/* --- I1[s][k] = max(M[s - po1e1][k+1], I1[s - pe1][k+1]) --- */
		if (s >= po1e1) wfa_range_add(&i1_lo, &i1_hi, &slices[s - po1e1].M, -1);
		if (s >= pe1)   wfa_range_add(&i1_lo, &i1_hi, &slices[s - pe1].I1,  -1);
		if (i1_lo <= i1_hi) {
			if (band_limited && (i1_lo <= -band_w || i1_hi >= band_w)) goto fallback;
			if (i1_lo < k_min_reach) i1_lo = k_min_reach;
			if (i1_hi > k_max_reach) i1_hi = k_max_reach;
			if (i1_lo <= i1_hi) {
				int32_t len = i1_hi - i1_lo + 1;
				int32_t off;
				int16_t *dst;
				if (!wfa_ensure_cells(km, &pool, &pool_cap, &pool_heap, pool_used + len, max_cells))
					goto fallback;
				off = pool_used;
				dst = pool + off;
				wfa_fill_neginf(dst, len);
				if (s >= po1e1) wfa_max_into(dst, i1_lo, i1_hi, &slices[s - po1e1].M, pool, -1);
				if (s >= pe1)   wfa_max_into(dst, i1_lo, i1_hi, &slices[s - pe1].I1,  pool, -1);
				wfa_clamp_ins(dst, i1_lo, i1_hi, qlen, &cur->I1, off, &pool_used);
			}
		}

		/* --- D1[s][k] = max(M[s - po1e1][k-1], D1[s - pe1][k-1]) + 1 --- */
		if (s >= po1e1) wfa_range_add(&d1_lo, &d1_hi, &slices[s - po1e1].M, +1);
		if (s >= pe1)   wfa_range_add(&d1_lo, &d1_hi, &slices[s - pe1].D1,  +1);
		if (d1_lo <= d1_hi) {
			if (band_limited && (d1_lo <= -band_w || d1_hi >= band_w)) goto fallback;
			if (d1_lo < k_min_reach) d1_lo = k_min_reach;
			if (d1_hi > k_max_reach) d1_hi = k_max_reach;
			if (d1_lo <= d1_hi) {
				int32_t len = d1_hi - d1_lo + 1;
				int32_t off;
				int16_t *dst;
				if (!wfa_ensure_cells(km, &pool, &pool_cap, &pool_heap, pool_used + len, max_cells))
					goto fallback;
				off = pool_used;
				dst = pool + off;
				wfa_fill_neginf(dst, len);
				if (s >= po1e1) wfa_max_add1_into(dst, d1_lo, d1_hi, &slices[s - po1e1].M, pool, +1);
				if (s >= pe1)   wfa_max_add1_into(dst, d1_lo, d1_hi, &slices[s - pe1].D1,  pool, +1);
				wfa_clamp_del(dst, d1_lo, d1_hi, tlen, &cur->D1, off, &pool_used);
			}
		}

		/* --- I2[s][k] = max(M[s - po2e2][k+1], I2[s - pe2][k+1]) --- */
		if (s >= po2e2) wfa_range_add(&i2_lo, &i2_hi, &slices[s - po2e2].M, -1);
		if (s >= pe2)   wfa_range_add(&i2_lo, &i2_hi, &slices[s - pe2].I2,  -1);
		if (i2_lo <= i2_hi) {
			if (band_limited && (i2_lo <= -band_w || i2_hi >= band_w)) goto fallback;
			if (i2_lo < k_min_reach) i2_lo = k_min_reach;
			if (i2_hi > k_max_reach) i2_hi = k_max_reach;
			if (i2_lo <= i2_hi) {
				int32_t len = i2_hi - i2_lo + 1;
				int32_t off;
				int16_t *dst;
				if (!wfa_ensure_cells(km, &pool, &pool_cap, &pool_heap, pool_used + len, max_cells))
					goto fallback;
				off = pool_used;
				dst = pool + off;
				wfa_fill_neginf(dst, len);
				if (s >= po2e2) wfa_max_into(dst, i2_lo, i2_hi, &slices[s - po2e2].M, pool, -1);
				if (s >= pe2)   wfa_max_into(dst, i2_lo, i2_hi, &slices[s - pe2].I2,  pool, -1);
				wfa_clamp_ins(dst, i2_lo, i2_hi, qlen, &cur->I2, off, &pool_used);
			}
		}

		/* --- D2[s][k] = max(M[s - po2e2][k-1], D2[s - pe2][k-1]) + 1 --- */
		if (s >= po2e2) wfa_range_add(&d2_lo, &d2_hi, &slices[s - po2e2].M, +1);
		if (s >= pe2)   wfa_range_add(&d2_lo, &d2_hi, &slices[s - pe2].D2,  +1);
		if (d2_lo <= d2_hi) {
			if (band_limited && (d2_lo <= -band_w || d2_hi >= band_w)) goto fallback;
			if (d2_lo < k_min_reach) d2_lo = k_min_reach;
			if (d2_hi > k_max_reach) d2_hi = k_max_reach;
			if (d2_lo <= d2_hi) {
				int32_t len = d2_hi - d2_lo + 1;
				int32_t off;
				int16_t *dst;
				if (!wfa_ensure_cells(km, &pool, &pool_cap, &pool_heap, pool_used + len, max_cells))
					goto fallback;
				off = pool_used;
				dst = pool + off;
				wfa_fill_neginf(dst, len);
				if (s >= po2e2) wfa_max_add1_into(dst, d2_lo, d2_hi, &slices[s - po2e2].M, pool, +1);
				if (s >= pe2)   wfa_max_add1_into(dst, d2_lo, d2_hi, &slices[s - pe2].D2,  pool, +1);
				wfa_clamp_del(dst, d2_lo, d2_hi, tlen, &cur->D2, off, &pool_used);
			}
		}

		/* --- M[s][k] = extend(max(M[s - px][k]+1, I1[s][k], D1[s][k], I2[s][k], D2[s][k])) --- */
		if (s >= px) wfa_range_add(&m_lo, &m_hi, &slices[s - px].M, 0);
		wfa_range_add(&m_lo, &m_hi, &cur->I1, 0);
		wfa_range_add(&m_lo, &m_hi, &cur->D1, 0);
		wfa_range_add(&m_lo, &m_hi, &cur->I2, 0);
		wfa_range_add(&m_lo, &m_hi, &cur->D2, 0);

		if (m_lo <= m_hi) {
			if (m_lo < k_min_reach) m_lo = k_min_reach;
			if (m_hi > k_max_reach) m_hi = k_max_reach;
			if (m_lo <= m_hi) {
				int32_t len = m_hi - m_lo + 1;
				int32_t off, k, valid_lo = 1, valid_hi = 0;
				int16_t *dst;
				if (!wfa_ensure_cells(km, &pool, &pool_cap, &pool_heap, pool_used + len, max_cells))
					goto fallback;
				off = pool_used;
				dst = pool + off;
				wfa_fill_neginf(dst, len);
				if (s >= px) {
					wfa_max_add1_into(dst, m_lo, m_hi, &slices[s - px].M, pool, 0);
					wfa_clamp_m(dst, m_lo, m_hi, tlen, qlen);
				}
				wfa_max_into(dst, m_lo, m_hi, &cur->D1, pool, 0);
				wfa_max_into(dst, m_lo, m_hi, &cur->I1, pool, 0);
				wfa_max_into(dst, m_lo, m_hi, &cur->D2, pool, 0);
				wfa_max_into(dst, m_lo, m_hi, &cur->I2, pool, 0);

				for (k = m_lo; k <= m_hi; ++k) {
					int16_t best = dst[k - m_lo];
					if (best >= 0) {
						best = wfa_extend_backward(target, tlen, query, qlen, best, k);
						dst[k - m_lo] = best;
						if (valid_lo > valid_hi) valid_lo = k;
						valid_hi = k;
					}
				}
				if (valid_lo <= valid_hi) {
					cur->M.lo = valid_lo;
					cur->M.hi = valid_hi;
					cur->M.off = off + (valid_lo - m_lo);
					pool_used = off + (valid_hi - m_lo) + 1;
					if (k_end >= valid_lo && k_end <= valid_hi &&
					    (int32_t)dst[k_end - m_lo] == tlen) {
						s_opt = s;
						goto backtrack;
					}
				}
			}
		}
	}

fallback:
	if (pool_heap) kfree(km, pool);
	if (slice_heap) kfree(km, slices);
	return 0;

backtrack:
	ksw_reset_extz(ez);
	ez->score = (a * (qlen + tlen) - g * s_opt) / 2;

	if (!(flag & KSW_EZ_SCORE_ONLY)) {
		int32_t cur_s = s_opt;
		int32_t cur_k = k_end;
		int32_t cur_h = tlen;
		int state = WFA_ST_M;
		int n_cigar = 0, m_cigar = ez->m_cigar;
		uint32_t *cigar = ez->cigar;

		while (cur_s > 0 || cur_h > 0 || cur_k != 0) {
			if (state == WFA_ST_M) {
				if (cur_s == 0) {
					if (cur_h > 0)
						cigar = ksw_push_cigar(km, &n_cigar, &m_cigar, cigar, KSW_CIGAR_MATCH, cur_h);
					break;
				}
				{
					const wfa_slice_t *sl = &slices[cur_s];
					int32_t max_h = tlen < (qlen + cur_k) ? tlen : (qlen + cur_k);
					int32_t c_m  = (cur_s >= px) ? (int32_t)wf_get(&slices[cur_s - px].M, pool, cur_k) + 1 : -100000;
					int32_t c_d1 = (int32_t)wf_get(&sl->D1, pool, cur_k);
					int32_t c_i1 = (int32_t)wf_get(&sl->I1, pool, cur_k);
					int32_t c_d2 = (int32_t)wf_get(&sl->D2, pool, cur_k);
					int32_t c_i2 = (int32_t)wf_get(&sl->I2, pool, cur_k);
					int32_t h_open, lcp;
					int next_st;

					if (c_m > max_h || c_m < 1) c_m = -100000;

					h_open = c_d1; next_st = WFA_ST_D1;
					if (c_i1 > h_open) { h_open = c_i1; next_st = WFA_ST_I1; }
					if (c_d2 > h_open) { h_open = c_d2; next_st = WFA_ST_D2; }
					if (c_i2 > h_open) { h_open = c_i2; next_st = WFA_ST_I2; }
					if (c_m  > h_open) { h_open = c_m;  next_st = WFA_ST_M;  }

					lcp = cur_h - h_open;
					if (next_st == WFA_ST_M) {
						cigar = ksw_push_cigar(km, &n_cigar, &m_cigar, cigar, KSW_CIGAR_MATCH, lcp + 1);
						cur_s -= px;
						cur_h = h_open - 1;
						state = WFA_ST_M;
					} else {
						if (lcp > 0)
							cigar = ksw_push_cigar(km, &n_cigar, &m_cigar, cigar, KSW_CIGAR_MATCH, lcp);
						cur_h = h_open;
						state = next_st;
					}
				}
			} else if (state == WFA_ST_D1) {
				int32_t c_ext = (cur_s >= pe1) ? (int32_t)wf_get(&slices[cur_s - pe1].D1, pool, cur_k - 1) + 1 : -100000;
				cigar = ksw_push_cigar(km, &n_cigar, &m_cigar, cigar, KSW_CIGAR_DEL, 1);
				cur_k -= 1;
				cur_h -= 1;
				if (c_ext == cur_h + 1) {
					cur_s -= pe1;
					state = WFA_ST_D1;
				} else {
					cur_s -= po1e1;
					state = WFA_ST_M;
				}
			} else if (state == WFA_ST_I1) {
				int32_t c_ext = (cur_s >= pe1) ? (int32_t)wf_get(&slices[cur_s - pe1].I1, pool, cur_k + 1) : -100000;
				cigar = ksw_push_cigar(km, &n_cigar, &m_cigar, cigar, KSW_CIGAR_INS, 1);
				cur_k += 1;
				if (c_ext == cur_h) {
					cur_s -= pe1;
					state = WFA_ST_I1;
				} else {
					cur_s -= po1e1;
					state = WFA_ST_M;
				}
			} else if (state == WFA_ST_D2) {
				int32_t c_ext = (cur_s >= pe2) ? (int32_t)wf_get(&slices[cur_s - pe2].D2, pool, cur_k - 1) + 1 : -100000;
				cigar = ksw_push_cigar(km, &n_cigar, &m_cigar, cigar, KSW_CIGAR_DEL, 1);
				cur_k -= 1;
				cur_h -= 1;
				if (c_ext == cur_h + 1) {
					cur_s -= pe2;
					state = WFA_ST_D2;
				} else {
					cur_s -= po2e2;
					state = WFA_ST_M;
				}
			} else { /* WFA_ST_I2 */
				int32_t c_ext = (cur_s >= pe2) ? (int32_t)wf_get(&slices[cur_s - pe2].I2, pool, cur_k + 1) : -100000;
				cigar = ksw_push_cigar(km, &n_cigar, &m_cigar, cigar, KSW_CIGAR_INS, 1);
				cur_k += 1;
				if (c_ext == cur_h) {
					cur_s -= pe2;
					state = WFA_ST_I2;
				} else {
					cur_s -= po2e2;
					state = WFA_ST_M;
				}
			}
		}

		if (flag & KSW_EZ_REV_CIGAR) {
			int i;
			for (i = 0; i < (n_cigar >> 1); ++i) {
				uint32_t tmp = cigar[i];
				cigar[i] = cigar[n_cigar - 1 - i];
				cigar[n_cigar - 1 - i] = tmp;
			}
		}
		ez->m_cigar = m_cigar;
		ez->n_cigar = n_cigar;
		ez->cigar = cigar;
	}

	if (pool_heap) kfree(km, pool);
	if (slice_heap) kfree(km, slices);
	return 1;
}
