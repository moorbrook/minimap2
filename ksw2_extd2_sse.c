#include <string.h>
#include <stdio.h>
#include <assert.h>
#include "ksw2.h"
#ifdef MM2_WFA2
#include "verified_fast/wfa2/ksw2_wfa2.h"
#endif
#if defined(MM2_SME2) && defined(__aarch64__)
void ksw_extd2_sme2(void *km, int qlen, const uint8_t *query, int tlen, const uint8_t *target, int8_t m, const int8_t *mat,
				    int8_t q, int8_t e, int8_t q2, int8_t e2, int w, int zdrop, int end_bonus, int flag, ksw_extz_t *ez);
#elif defined(MM2_NEON_PAD2X) && defined(__aarch64__) && defined(__ARM_NEON)
void ksw_extd2_neon_pad2x(void *km, int qlen, const uint8_t *query, int tlen, const uint8_t *target, int8_t m, const int8_t *mat,
				          int8_t q, int8_t e, int8_t q2, int8_t e2, int w, int zdrop, int end_bonus, int flag, ksw_extz_t *ez);
#endif

#ifdef __SSE2__
#ifdef USE_SIMDE
#include <simde/x86/sse2.h>
#else
#include <emmintrin.h>
#endif

#if defined(MM2_VERIFIED_NEON) && defined(__aarch64__) && defined(__ARM_NEON)
#include "verified_fast/c/neon_sse41_boost.h"
#undef KSW_SSE2_ONLY
#ifndef __SSE4_1__
#define __SSE4_1__ 1
#endif
#elif defined(KSW_SSE2_ONLY)
#undef __SSE4_1__
#endif

#if defined(__SSE4_1__) && !(defined(MM2_VERIFIED_NEON) && defined(__aarch64__) && defined(__ARM_NEON))
#ifdef USE_SIMDE
#include <simde/x86/sse4.1.h>
#else
#include <smmintrin.h>
#endif
#endif

#ifdef MM2_ADAPTIVE_BAND
#include <limits.h>
#ifdef MM2_ADAPTIVE_BAND_STATS
#include <stdatomic.h>
static _Atomic uint64_t g_ab_calls_total = 0;
static _Atomic uint64_t g_ab_calls_bypass = 0;
static _Atomic uint64_t g_ab_cert_try1 = 0;
static _Atomic uint64_t g_ab_cert_tryN = 0;
static _Atomic uint64_t g_ab_fallback_full = 0;
static _Atomic uint64_t g_ab_global_calls = 0;
static _Atomic uint64_t g_ab_extz_calls = 0;
static _Atomic uint64_t g_ab_cells_full_est = 0;
static _Atomic uint64_t g_ab_cells_used_est = 0;
static _Atomic uint64_t g_ab_fb_global_cells = 0;
static _Atomic uint64_t g_ab_fb_extz_cells = 0;
static _Atomic uint64_t g_ab_byp_cells = 0;
static _Atomic uint64_t g_ab_vec_gapprox = 0;
static _Atomic uint64_t g_ab_vec_gexact = 0;
static _Atomic uint64_t g_ab_vec_extz = 0;
__attribute__((destructor))
static void ksw_ab_print_stats(void) {
	uint64_t tot = atomic_load(&g_ab_calls_total);
	if (tot == 0) return;
	uint64_t byp = atomic_load(&g_ab_calls_bypass);
	uint64_t t1  = atomic_load(&g_ab_cert_try1);
	uint64_t tN  = atomic_load(&g_ab_cert_tryN);
	uint64_t fb  = atomic_load(&g_ab_fallback_full);
	uint64_t gc  = atomic_load(&g_ab_global_calls);
	uint64_t ec  = atomic_load(&g_ab_extz_calls);
	uint64_t cf  = atomic_load(&g_ab_cells_full_est);
	uint64_t cu  = atomic_load(&g_ab_cells_used_est);
	uint64_t tried = t1 + tN + fb;
	fprintf(stderr, "[AB_STATS] total=%llu bypass=%llu (byp_cells=%.2fM) tried=%llu (global=%llu extz=%llu) "
	                "try1=%llu (%.1f%%) tryN=%llu (%.1f%%) fallback=%llu (%.1f%%, g_fb=%.2fM e_fb=%.2fM) "
	                "cells_est=%.2fM/%.2fM (%.2fx reduction)\n"
	                "[AB_VECS]  g_approx=%.2fM g_exact=%.2fM extz=%.2fM (total_cells=%.2fM)\n",
	        (unsigned long long)tot, (unsigned long long)byp, atomic_load(&g_ab_byp_cells) / 1e6,
	        (unsigned long long)tried, (unsigned long long)gc, (unsigned long long)ec,
	        (unsigned long long)t1, tried ? 100.0 * t1 / tried : 0.0,
	        (unsigned long long)tN, tried ? 100.0 * tN / tried : 0.0,
	        (unsigned long long)fb, tried ? 100.0 * fb / tried : 0.0,
	        atomic_load(&g_ab_fb_global_cells) / 1e6, atomic_load(&g_ab_fb_extz_cells) / 1e6,
	        cu / 1e6, cf / 1e6, cu ? (double)cf / (double)cu : 1.0,
	        atomic_load(&g_ab_vec_gapprox) / 1e6, atomic_load(&g_ab_vec_gexact) / 1e6,
	        atomic_load(&g_ab_vec_extz) / 1e6,
	        16.0 * (atomic_load(&g_ab_vec_gapprox) + atomic_load(&g_ab_vec_gexact) + atomic_load(&g_ab_vec_extz)) / 1e6);
}
#endif

static inline int64_t ksw_ab_gap_pen(int64_t k, int64_t q, int64_t e, int64_t q2, int64_t e2)
{
	int64_t p1 = q + k * e;
	int64_t p2 = q2 + k * e2;
	return p1 < p2 ? p1 : p2;
}

static inline int64_t ksw_ab_ub_global(int64_t max_sc, int64_t q, int64_t e, int64_t q2, int64_t e2,
                                       int64_t tlen, int64_t qlen, int64_t w0)
{
	int64_t d_exit = w0 + 1;
	int64_t g_exit = ksw_ab_gap_pen(d_exit, q, e, q2, e2);
	int64_t ub_r = INT64_MIN, ub_l = INT64_MIN;
	if (d_exit <= tlen) {
		int64_t i_min = d_exit - (tlen - qlen);
		ub_r = max_sc * (tlen - d_exit) - g_exit - ksw_ab_gap_pen(i_min, q, e, q2, e2);
	}
	if (d_exit <= qlen) {
		int64_t d_min = d_exit - (qlen - tlen);
		ub_l = max_sc * (qlen - d_exit) - g_exit - ksw_ab_gap_pen(d_min, q, e, q2, e2);
	}
	return ub_r > ub_l ? ub_r : ub_l;
}

static inline int64_t ksw_ab_ub_mqe(int64_t max_sc, int64_t q, int64_t e, int64_t q2, int64_t e2,
                                    int64_t tlen, int64_t qlen, int64_t w0)
{
	int64_t d_exit = w0 + 1;
	int64_t g_exit = ksw_ab_gap_pen(d_exit, q, e, q2, e2);
	int64_t ub_r = INT64_MIN, ub_l = INT64_MIN;
	if (d_exit <= tlen) {
		int64_t m_r = qlen < (tlen - d_exit) ? qlen : (tlen - d_exit);
		ub_r = max_sc * m_r - g_exit;
	}
	if (d_exit <= qlen) {
		int64_t m_l = qlen - d_exit;
		ub_l = max_sc * m_l - g_exit;
	}
	return ub_r > ub_l ? ub_r : ub_l;
}

static inline int ksw_ab_next_w_global(int64_t score, int64_t max_sc, int64_t q, int64_t e, int64_t q2, int64_t e2,
                                       int64_t tlen, int64_t qlen, int w_lo, int w_hi)
{
	int lo = w_lo, hi = w_hi;
	while (lo < hi) {
		int mid = lo + ((hi - lo) >> 1);
		if (ksw_ab_ub_global(max_sc, q, e, q2, e2, tlen, qlen, mid) < score)
			hi = mid;
		else
			lo = mid + 1;
	}
	return lo;
}

static inline int ksw_ab_next_w_anti(int64_t max_H, int64_t r, int64_t max_sc, int64_t q, int64_t e, int64_t q2, int64_t e2,
                                     int w_lo, int w_hi)
{
	int lo = w_lo, hi = w_hi;
	while (lo < hi) {
		int mid = lo + ((hi - lo) >> 1);
		int64_t ub = r >= mid - 1 ? max_sc * ((r + 1 - mid) >> 1) - ksw_ab_gap_pen((int64_t)mid + 1, q, e, q2, e2) : INT64_MIN;
		if (ub < max_H)
			hi = mid;
		else
			lo = mid + 1;
	}
	return lo;
}

static void ksw_extd2_sse_core(void *km, int qlen, const uint8_t *query, int tlen, const uint8_t *target, int8_t m, const int8_t *mat,
				   int8_t q, int8_t e, int8_t q2, int8_t e2, int w, int zdrop, int end_bonus, int flag, ksw_extz_t *ez,
				   int check_anti_ub, int *anti_ok_out, int *fail_r_out, int32_t *fail_H_out)
#else
#ifdef KSW_CPU_DISPATCH
#ifdef __SSE4_1__
void ksw_extd2_sse41(void *km, int qlen, const uint8_t *query, int tlen, const uint8_t *target, int8_t m, const int8_t *mat,
				   int8_t q, int8_t e, int8_t q2, int8_t e2, int w, int zdrop, int end_bonus, int flag, ksw_extz_t *ez)
#else
void ksw_extd2_sse2(void *km, int qlen, const uint8_t *query, int tlen, const uint8_t *target, int8_t m, const int8_t *mat,
				   int8_t q, int8_t e, int8_t q2, int8_t e2, int w, int zdrop, int end_bonus, int flag, ksw_extz_t *ez)
#endif
#else
void ksw_extd2_sse(void *km, int qlen, const uint8_t *query, int tlen, const uint8_t *target, int8_t m, const int8_t *mat,
				   int8_t q, int8_t e, int8_t q2, int8_t e2, int w, int zdrop, int end_bonus, int flag, ksw_extz_t *ez)
#endif // ~KSW_CPU_DISPATCH
#endif // ~MM2_ADAPTIVE_BAND
{
#if defined(MM2_VERIFIED_NEON) && defined(__aarch64__) && defined(__ARM_NEON)
#define __dp_code_block1 \
	z = _mm_load_si128(&s[t]); \
	tmp = _mm_load_si128(&x[t]);                     /* tmp <- x[r-1][t..t+15] */ \
	xt1 = mm2_neon_ext15(x1_, tmp);                  /* 1-cycle ext.16b: x[r-1][t-1..t+14] */ \
	x1_ = tmp; \
	tmp = _mm_load_si128(&v[t]);                     /* tmp <- v[r-1][t..t+15] */ \
	vt1 = mm2_neon_ext15(v1_, tmp);                  /* 1-cycle ext.16b: v[r-1][t-1..t+14] */ \
	v1_ = tmp; \
	a = _mm_add_epi8(xt1, vt1);                      /* a <- x[r-1][t-1..t+14] + v[r-1][t-1..t+14] */ \
	ut = _mm_load_si128(&u[t]);                      /* ut <- u[t..t+15] */ \
	b = _mm_add_epi8(_mm_load_si128(&y[t]), ut);     /* b <- y[r-1][t..t+15] + u[r-1][t..t+15] */ \
	tmp = _mm_load_si128(&x2[t]); \
	x2t1 = mm2_neon_ext15(x21_, tmp); \
	x21_ = tmp; \
	a2= _mm_add_epi8(x2t1, vt1); \
	b2= _mm_add_epi8(_mm_load_si128(&y2[t]), ut);
#else
#define __dp_code_block1 \
	z = _mm_load_si128(&s[t]); \
	xt1 = _mm_load_si128(&x[t]);                     /* xt1 <- x[r-1][t..t+15] */ \
	tmp = _mm_srli_si128(xt1, 15);                   /* tmp <- x[r-1][t+15] */ \
	xt1 = _mm_or_si128(_mm_slli_si128(xt1, 1), x1_); /* xt1 <- x[r-1][t-1..t+14] */ \
	x1_ = tmp; \
	vt1 = _mm_load_si128(&v[t]);                     /* vt1 <- v[r-1][t..t+15] */ \
	tmp = _mm_srli_si128(vt1, 15);                   /* tmp <- v[r-1][t+15] */ \
	vt1 = _mm_or_si128(_mm_slli_si128(vt1, 1), v1_); /* vt1 <- v[r-1][t-1..t+14] */ \
	v1_ = tmp; \
	a = _mm_add_epi8(xt1, vt1);                      /* a <- x[r-1][t-1..t+14] + v[r-1][t-1..t+14] */ \
	ut = _mm_load_si128(&u[t]);                      /* ut <- u[t..t+15] */ \
	b = _mm_add_epi8(_mm_load_si128(&y[t]), ut);     /* b <- y[r-1][t..t+15] + u[r-1][t..t+15] */ \
	x2t1= _mm_load_si128(&x2[t]); \
	tmp = _mm_srli_si128(x2t1, 15); \
	x2t1= _mm_or_si128(_mm_slli_si128(x2t1, 1), x21_); \
	x21_= tmp; \
	a2= _mm_add_epi8(x2t1, vt1); \
	b2= _mm_add_epi8(_mm_load_si128(&y2[t]), ut);
#endif

#define __dp_code_block2 \
	_mm_store_si128(&u[t], _mm_sub_epi8(z, vt1));    /* u[r][t..t+15] <- z - v[r-1][t-1..t+14] */ \
	_mm_store_si128(&v[t], _mm_sub_epi8(z, ut));     /* v[r][t..t+15] <- z - u[r-1][t..t+15] */ \
	tmp = _mm_sub_epi8(z, q_); \
	a = _mm_sub_epi8(a, tmp); \
	b = _mm_sub_epi8(b, tmp); \
	tmp = _mm_sub_epi8(z, q2_); \
	a2= _mm_sub_epi8(a2, tmp); \
	b2= _mm_sub_epi8(b2, tmp);

	int r, t, qe = q + e, n_col_, *off = 0, *off_end = 0, tlen_, qlen_, last_st, last_en, wl, wr, max_sc, min_sc, long_thres, long_diff;
#ifdef MM2_ADAPTIVE_BAND
	int anti_ok = 1;
	int64_t anti_gap_pen = 0;
#endif
	int with_cigar = !(flag&KSW_EZ_SCORE_ONLY), approx_max = !!(flag&KSW_EZ_APPROX_MAX);
	int32_t *H = 0, H0 = 0, last_H0_t = 0;
	uint8_t *qr, *sf, *mem, *mem2 = 0;
	__m128i q_, q2_, qe_, qe2_, zero_, sc_mch_, sc_mis_, m1_, sc_N_;
	__m128i *u, *v, *x, *y, *x2, *y2, *s, *p = 0;

	ksw_reset_extz(ez);
	if (m <= 1 || qlen <= 0 || tlen <= 0) return;

#if defined(MM2_SME2) && defined(__aarch64__)
#ifdef MM2_ADAPTIVE_BAND
	if (!anti_ok_out)
#endif
	{
		int eff_w = qlen < tlen ? qlen : tlen;
		if (w >= 0 && w + 1 < eff_w) eff_w = w + 1;
		if (eff_w >= 64) {
			ksw_extd2_sme2(km, qlen, query, tlen, target, m, mat, q, e, q2, e2, w, zdrop, end_bonus, flag, ez);
			return;
		}
	}
#elif defined(MM2_NEON_PAD2X) && defined(__aarch64__) && defined(__ARM_NEON)
#ifdef MM2_ADAPTIVE_BAND
	if (!anti_ok_out)
#endif
	{
		int eff_w = qlen < tlen ? qlen : tlen;
		if (w >= 0 && w + 1 < eff_w) eff_w = w + 1;
		if (eff_w >= 48) {
			ksw_extd2_neon_pad2x(km, qlen, query, tlen, target, m, mat, q, e, q2, e2, w, zdrop, end_bonus, flag, ez);
			return;
		}
	}
#endif

	if (q2 + e2 < q + e) t = q, q = q2, q2 = t, t = e, e = e2, e2 = t; // make sure q+e no larger than q2+e2

	zero_   = _mm_set1_epi8(0);
	q_      = _mm_set1_epi8(q);
	q2_     = _mm_set1_epi8(q2);
	qe_     = _mm_set1_epi8(q + e);
	qe2_    = _mm_set1_epi8(q2 + e2);
	sc_mch_ = _mm_set1_epi8(mat[0]);
	sc_mis_ = _mm_set1_epi8(mat[1]);
	sc_N_   = mat[m*m-1] == 0? _mm_set1_epi8(-e2) : _mm_set1_epi8(mat[m*m-1]);
	m1_     = _mm_set1_epi8(m - 1); // wildcard

	if (w < 0) w = tlen > qlen? tlen : qlen;
	wl = wr = w;
	tlen_ = (tlen + 15) / 16;
	n_col_ = qlen < tlen? qlen : tlen;
	n_col_ = ((n_col_ < w + 1? n_col_ : w + 1) + 15) / 16 + 1;
	qlen_ = (qlen + 15) / 16;
	for (t = 1, max_sc = mat[0], min_sc = mat[1]; t < m * m; ++t) {
		max_sc = max_sc > mat[t]? max_sc : mat[t];
		min_sc = min_sc < mat[t]? min_sc : mat[t];
	}
	if (-min_sc > 2 * (q + e)) return; // otherwise, we won't see any mismatches

	long_thres = e != e2? (q2 - q) / (e - e2) - 1 : 0;
	if (q2 + e2 + long_thres * e2 > q + e + long_thres * e)
		++long_thres;
	long_diff = long_thres * (e - e2) - (q2 - q) - e2;

	mem = (uint8_t*)kcalloc(km, tlen_ * 8 + qlen_ + 1, 16);
	u = (__m128i*)(((size_t)mem + 15) >> 4 << 4); // 16-byte aligned
	v = u + tlen_, x = v + tlen_, y = x + tlen_, x2 = y + tlen_, y2 = x2 + tlen_;
	s = y2 + tlen_, sf = (uint8_t*)(s + tlen_), qr = sf + tlen_ * 16;
	memset(u,  -q  - e,  tlen_ * 16);
	memset(v,  -q  - e,  tlen_ * 16);
	memset(x,  -q  - e,  tlen_ * 16);
	memset(y,  -q  - e,  tlen_ * 16);
	memset(x2, -q2 - e2, tlen_ * 16);
	memset(y2, -q2 - e2, tlen_ * 16);
	if (!approx_max) {
		H = (int32_t*)kmalloc(km, tlen_ * 16 * 4);
		for (t = 0; t < tlen_ * 16; ++t) H[t] = KSW_NEG_INF;
	}
	if (with_cigar) {
		mem2 = (uint8_t*)kmalloc(km, ((size_t)(qlen + tlen - 1) * n_col_ + 1) * 16);
		p = (__m128i*)(((size_t)mem2 + 15) >> 4 << 4);
		off = (int*)kmalloc(km, (qlen + tlen - 1) * sizeof(int) * 2);
		off_end = off + qlen + tlen - 1;
	}

	for (t = 0; t < qlen; ++t) qr[t] = query[qlen - 1 - t];
	memcpy(sf, target, tlen);
#ifdef MM2_ADAPTIVE_BAND
	if (check_anti_ub) anti_gap_pen = ksw_ab_gap_pen((int64_t)w + 1, q, e, q2, e2);
#endif

	for (r = 0, last_st = last_en = -1; r < qlen + tlen - 1; ++r) {
		int st = 0, en = tlen - 1, st0, en0, st_, en_;
		int8_t x1, x21, v1;
		uint8_t *qrr = qr + (qlen - 1 - r);
		int8_t *u8 = (int8_t*)u, *v8 = (int8_t*)v, *x8 = (int8_t*)x, *x28 = (int8_t*)x2;
		__m128i x1_, x21_, v1_;
		// find the boundaries
		if (st < r - qlen + 1) st = r - qlen + 1;
		if (en > r) en = r;
		if (st < (r-wr+1)>>1) st = (r-wr+1)>>1; // take the ceil
		if (en > (r+wl)>>1) en = (r+wl)>>1; // take the floor
		if (st > en) {
			ez->zdropped = 1;
			break;
		}
		st0 = st, en0 = en;
		st = st / 16 * 16, en = (en + 16) / 16 * 16 - 1;
		// set boundary conditions
		if (st > 0) {
			if (st - 1 >= last_st && st - 1 <= last_en) {
				x1 = x8[st - 1], x21 = x28[st - 1], v1 = v8[st - 1]; // (r-1,s-1) calculated in the last round
			} else {
				x1 = -q - e, x21 = -q2 - e2;
				v1 = -q - e;
			}
		} else {
			x1 = -q - e, x21 = -q2 - e2;
			v1 = r == 0? -q - e : r < long_thres? -e : r == long_thres? long_diff : -e2;
		}
		if (en >= r) {
			((int8_t*)y)[r] = -q - e, ((int8_t*)y2)[r] = -q2 - e2;
			u8[r] = r == 0? -q - e : r < long_thres? -e : r == long_thres? long_diff : -e2;
		}
		// loop fission: set scores first
		if (!(flag & KSW_EZ_GENERIC_SC)) {
			for (t = st0; t <= en0; t += 16) {
				__m128i sq, st, tmp, mask;
				sq = _mm_loadu_si128((__m128i*)&sf[t]);
				st = _mm_loadu_si128((__m128i*)&qrr[t]);
				mask = _mm_or_si128(_mm_cmpeq_epi8(sq, m1_), _mm_cmpeq_epi8(st, m1_));
				tmp = _mm_cmpeq_epi8(sq, st);
#ifdef __SSE4_1__
				tmp = _mm_blendv_epi8(sc_mis_, sc_mch_, tmp);
				tmp = _mm_blendv_epi8(tmp,     sc_N_,   mask);
#else
				tmp = _mm_or_si128(_mm_andnot_si128(tmp,  sc_mis_), _mm_and_si128(tmp,  sc_mch_));
				tmp = _mm_or_si128(_mm_andnot_si128(mask, tmp),     _mm_and_si128(mask, sc_N_));
#endif
				_mm_storeu_si128((__m128i*)((int8_t*)s + t), tmp);
			}
		} else {
			for (t = st0; t <= en0; ++t)
				((uint8_t*)s)[t] = mat[sf[t] * m + qrr[t]];
		}
		// core loop
#if defined(MM2_VERIFIED_NEON) && defined(__aarch64__) && defined(__ARM_NEON)
		x1_  = mm2_neon_init_carry(x1);
		x21_ = mm2_neon_init_carry(x21);
		v1_  = mm2_neon_init_carry(v1);
#else
		x1_  = _mm_cvtsi32_si128((uint8_t)x1);
		x21_ = _mm_cvtsi32_si128((uint8_t)x21);
		v1_  = _mm_cvtsi32_si128((uint8_t)v1);
#endif
		st_ = st / 16, en_ = en / 16;
		assert(en_ - st_ + 1 <= n_col_);
#ifdef MM2_ADAPTIVE_BAND_STATS
		if (flag & KSW_EZ_EXTZ_ONLY) atomic_fetch_add(&g_ab_vec_extz, (uint64_t)(en_ - st_ + 1));
		else if (approx_max)         atomic_fetch_add(&g_ab_vec_gapprox, (uint64_t)(en_ - st_ + 1));
		else                         atomic_fetch_add(&g_ab_vec_gexact, (uint64_t)(en_ - st_ + 1));
#endif
		if (!with_cigar) { // score only
			for (t = st_; t <= en_; ++t) {
				__m128i z, a, b, a2, b2, xt1, x2t1, vt1, ut, tmp;
				__dp_code_block1;
#ifdef __SSE4_1__
				z = _mm_max_epi8(z, a);
				z = _mm_max_epi8(z, b);
				z = _mm_max_epi8(z, a2);
				z = _mm_max_epi8(z, b2);
				z = _mm_min_epi8(z, sc_mch_);
				__dp_code_block2; // save u[] and v[]; update a, b, a2 and b2
				_mm_store_si128(&x[t],  _mm_sub_epi8(_mm_max_epi8(a,  zero_), qe_));
				_mm_store_si128(&y[t],  _mm_sub_epi8(_mm_max_epi8(b,  zero_), qe_));
				_mm_store_si128(&x2[t], _mm_sub_epi8(_mm_max_epi8(a2, zero_), qe2_));
				_mm_store_si128(&y2[t], _mm_sub_epi8(_mm_max_epi8(b2, zero_), qe2_));
#else
				tmp = _mm_cmpgt_epi8(a,  z);
				z = _mm_or_si128(_mm_andnot_si128(tmp, z), _mm_and_si128(tmp, a));
				tmp = _mm_cmpgt_epi8(b,  z);
				z = _mm_or_si128(_mm_andnot_si128(tmp, z), _mm_and_si128(tmp, b));
				tmp = _mm_cmpgt_epi8(a2, z);
				z = _mm_or_si128(_mm_andnot_si128(tmp, z), _mm_and_si128(tmp, a2));
				tmp = _mm_cmpgt_epi8(b2, z);
				z = _mm_or_si128(_mm_andnot_si128(tmp, z), _mm_and_si128(tmp, b2));
				tmp = _mm_cmplt_epi8(sc_mch_, z);
				z = _mm_or_si128(_mm_and_si128(tmp, sc_mch_), _mm_andnot_si128(tmp, z));
				__dp_code_block2;
				tmp = _mm_cmpgt_epi8(a, zero_);
				_mm_store_si128(&x[t],  _mm_sub_epi8(_mm_and_si128(tmp, a),  qe_));
				tmp = _mm_cmpgt_epi8(b, zero_);
				_mm_store_si128(&y[t],  _mm_sub_epi8(_mm_and_si128(tmp, b),  qe_));
				tmp = _mm_cmpgt_epi8(a2, zero_);
				_mm_store_si128(&x2[t], _mm_sub_epi8(_mm_and_si128(tmp, a2), qe2_));
				tmp = _mm_cmpgt_epi8(b2, zero_);
				_mm_store_si128(&y2[t], _mm_sub_epi8(_mm_and_si128(tmp, b2), qe2_));
#endif
			}
		} else if (!(flag&KSW_EZ_RIGHT)) { // gap left-alignment
			__m128i *pr = p + (size_t)r * n_col_ - st_;
			off[r] = st, off_end[r] = en;
			for (t = st_; t <= en_; ++t) {
				__m128i d, z, a, b, a2, b2, xt1, x2t1, vt1, ut, tmp;
				__dp_code_block1;
#ifdef __SSE4_1__
				d = _mm_and_si128(_mm_cmpgt_epi8(a, z), _mm_set1_epi8(1));       // d = a  > z? 1 : 0
				z = _mm_max_epi8(z, a);
				d = _mm_blendv_epi8(d, _mm_set1_epi8(2), _mm_cmpgt_epi8(b,  z)); // d = b  > z? 2 : d
				z = _mm_max_epi8(z, b);
				d = _mm_blendv_epi8(d, _mm_set1_epi8(3), _mm_cmpgt_epi8(a2, z)); // d = a2 > z? 3 : d
				z = _mm_max_epi8(z, a2);
				d = _mm_blendv_epi8(d, _mm_set1_epi8(4), _mm_cmpgt_epi8(b2, z)); // d = a2 > z? 3 : d
				z = _mm_max_epi8(z, b2);
				z = _mm_min_epi8(z, sc_mch_);
#else // we need to emulate SSE4.1 intrinsics _mm_max_epi8() and _mm_blendv_epi8()
				tmp = _mm_cmpgt_epi8(a,  z);
				d = _mm_and_si128(tmp, _mm_set1_epi8(1));
				z = _mm_or_si128(_mm_andnot_si128(tmp, z), _mm_and_si128(tmp, a));
				tmp = _mm_cmpgt_epi8(b,  z);
				d = _mm_or_si128(_mm_andnot_si128(tmp, d), _mm_and_si128(tmp, _mm_set1_epi8(2)));
				z = _mm_or_si128(_mm_andnot_si128(tmp, z), _mm_and_si128(tmp, b));
				tmp = _mm_cmpgt_epi8(a2, z);
				d = _mm_or_si128(_mm_andnot_si128(tmp, d), _mm_and_si128(tmp, _mm_set1_epi8(3)));
				z = _mm_or_si128(_mm_andnot_si128(tmp, z), _mm_and_si128(tmp, a2));
				tmp = _mm_cmpgt_epi8(b2, z);
				d = _mm_or_si128(_mm_andnot_si128(tmp, d), _mm_and_si128(tmp, _mm_set1_epi8(4)));
				z = _mm_or_si128(_mm_andnot_si128(tmp, z), _mm_and_si128(tmp, b2));
				tmp = _mm_cmplt_epi8(sc_mch_, z);
				z = _mm_or_si128(_mm_and_si128(tmp, sc_mch_), _mm_andnot_si128(tmp, z));
#endif
				__dp_code_block2;
				tmp = _mm_cmpgt_epi8(a, zero_);
				_mm_store_si128(&x[t],  _mm_sub_epi8(_mm_and_si128(tmp, a),  qe_));
				d = _mm_or_si128(d, _mm_and_si128(tmp, _mm_set1_epi8(0x08))); // d = a > 0? 1<<3 : 0
				tmp = _mm_cmpgt_epi8(b, zero_);
				_mm_store_si128(&y[t],  _mm_sub_epi8(_mm_and_si128(tmp, b),  qe_));
				d = _mm_or_si128(d, _mm_and_si128(tmp, _mm_set1_epi8(0x10))); // d = b > 0? 1<<4 : 0
				tmp = _mm_cmpgt_epi8(a2, zero_);
				_mm_store_si128(&x2[t], _mm_sub_epi8(_mm_and_si128(tmp, a2), qe2_));
				d = _mm_or_si128(d, _mm_and_si128(tmp, _mm_set1_epi8(0x20))); // d = a > 0? 1<<5 : 0
				tmp = _mm_cmpgt_epi8(b2, zero_);
				_mm_store_si128(&y2[t], _mm_sub_epi8(_mm_and_si128(tmp, b2), qe2_));
				d = _mm_or_si128(d, _mm_and_si128(tmp, _mm_set1_epi8(0x40))); // d = b > 0? 1<<6 : 0
				_mm_store_si128(&pr[t], d);
			}
		} else { // gap right-alignment
			__m128i *pr = p + (size_t)r * n_col_ - st_;
			off[r] = st, off_end[r] = en;
			for (t = st_; t <= en_; ++t) {
				__m128i d, z, a, b, a2, b2, xt1, x2t1, vt1, ut, tmp;
				__dp_code_block1;
#ifdef __SSE4_1__
				d = _mm_andnot_si128(_mm_cmpgt_epi8(z, a), _mm_set1_epi8(1));    // d = z > a?  0 : 1
				z = _mm_max_epi8(z, a);
				d = _mm_blendv_epi8(_mm_set1_epi8(2), d, _mm_cmpgt_epi8(z, b));  // d = z > b?  d : 2
				z = _mm_max_epi8(z, b);
				d = _mm_blendv_epi8(_mm_set1_epi8(3), d, _mm_cmpgt_epi8(z, a2)); // d = z > a2? d : 3
				z = _mm_max_epi8(z, a2);
				d = _mm_blendv_epi8(_mm_set1_epi8(4), d, _mm_cmpgt_epi8(z, b2)); // d = z > b2? d : 4
				z = _mm_max_epi8(z, b2);
				z = _mm_min_epi8(z, sc_mch_);
#else // we need to emulate SSE4.1 intrinsics _mm_max_epi8() and _mm_blendv_epi8()
				tmp = _mm_cmpgt_epi8(z, a);
				d = _mm_andnot_si128(tmp, _mm_set1_epi8(1));
				z = _mm_or_si128(_mm_and_si128(tmp, z), _mm_andnot_si128(tmp, a));
				tmp = _mm_cmpgt_epi8(z, b);
				d = _mm_or_si128(_mm_and_si128(tmp, d), _mm_andnot_si128(tmp, _mm_set1_epi8(2)));
				z = _mm_or_si128(_mm_and_si128(tmp, z), _mm_andnot_si128(tmp, b));
				tmp = _mm_cmpgt_epi8(z, a2);
				d = _mm_or_si128(_mm_and_si128(tmp, d), _mm_andnot_si128(tmp, _mm_set1_epi8(3)));
				z = _mm_or_si128(_mm_and_si128(tmp, z), _mm_andnot_si128(tmp, a2));
				tmp = _mm_cmpgt_epi8(z, b2);
				d = _mm_or_si128(_mm_and_si128(tmp, d), _mm_andnot_si128(tmp, _mm_set1_epi8(4)));
				z = _mm_or_si128(_mm_and_si128(tmp, z), _mm_andnot_si128(tmp, b2));
				tmp = _mm_cmplt_epi8(sc_mch_, z);
				z = _mm_or_si128(_mm_and_si128(tmp, sc_mch_), _mm_andnot_si128(tmp, z));
#endif
				__dp_code_block2;
				tmp = _mm_cmpgt_epi8(zero_, a);
				_mm_store_si128(&x[t],  _mm_sub_epi8(_mm_andnot_si128(tmp, a),  qe_));
				d = _mm_or_si128(d, _mm_andnot_si128(tmp, _mm_set1_epi8(0x08))); // d = a > 0? 1<<3 : 0
				tmp = _mm_cmpgt_epi8(zero_, b);
				_mm_store_si128(&y[t],  _mm_sub_epi8(_mm_andnot_si128(tmp, b),  qe_));
				d = _mm_or_si128(d, _mm_andnot_si128(tmp, _mm_set1_epi8(0x10))); // d = b > 0? 1<<4 : 0
				tmp = _mm_cmpgt_epi8(zero_, a2);
				_mm_store_si128(&x2[t], _mm_sub_epi8(_mm_andnot_si128(tmp, a2), qe2_));
				d = _mm_or_si128(d, _mm_andnot_si128(tmp, _mm_set1_epi8(0x20))); // d = a > 0? 1<<5 : 0
				tmp = _mm_cmpgt_epi8(zero_, b2);
				_mm_store_si128(&y2[t], _mm_sub_epi8(_mm_andnot_si128(tmp, b2), qe2_));
				d = _mm_or_si128(d, _mm_andnot_si128(tmp, _mm_set1_epi8(0x40))); // d = b > 0? 1<<6 : 0
				_mm_store_si128(&pr[t], d);
			}
		}
		if (!approx_max) { // find the exact max with a 32-bit score array
			int32_t max_H, max_t;
			// compute H[], max_H and max_t
			if (r > 0) {
				max_H = H[en0] = en0 > 0? H[en0-1] + u8[en0] : H[en0] + v8[en0]; // special casing the last element
				max_t = en0;
#if defined(MM2_VERIFIED_NEON) && defined(__aarch64__) && defined(__ARM_NEON)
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
						int8x16_t v16 = vld1q_s8(&v8[t]);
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
					/* Handle remaining 4-element chunks [en16 .. en1) */
					{
						int32_t en1 = st0 + ((en0 - st0) & ~3);
						for (; t < en1; t += 4) {
							int32x4_t d0 = mm2_neon_load4_s8_to_s32(&v8[t]);
							int32x4_t h0 = vaddq_s32(vld1q_s32(&H[t]), d0);
							vst1q_s32(&H[t], h0);
							uint32x4_t c0 = vcgtq_s32(h0, mH0);
							int32x4_t vt = vaddq_s32(vdupq_n_s32(t), vld1q_s32(off0));
							mH0 = vbslq_s32(c0, h0, mH0);
							mT0 = vbslq_s32(c0, vt, mT0);
						}
					}
					/* Reduce 4 accumulators per mod-4 lane (smallest T wins within each lane),
					 * then reduce across lanes 0..3 with strict `max_H < HH[i]` to match stock KSW2 bit-for-bit. */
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
						H[t] += (int32_t)v8[t];
						if (H[t] > max_H) max_H = H[t], max_t = t;
					}
				}
#else
				int32_t HH[4], tt[4], en1 = st0 + (en0 - st0) / 4 * 4, i;
				__m128i max_H_, max_t_;
				max_H_ = _mm_set1_epi32(max_H);
				max_t_ = _mm_set1_epi32(max_t);
				for (t = st0; t < en1; t += 4) { // this implements: H[t]+=v8[t]-qe; if(H[t]>max_H) max_H=H[t],max_t=t;
					__m128i H1, tmp, t_;
					H1 = _mm_loadu_si128((__m128i*)&H[t]);
					t_ = _mm_setr_epi32(v8[t], v8[t+1], v8[t+2], v8[t+3]);
					H1 = _mm_add_epi32(H1, t_);
					_mm_storeu_si128((__m128i*)&H[t], H1);
					t_ = _mm_set1_epi32(t);
					tmp = _mm_cmpgt_epi32(H1, max_H_);
#ifdef __SSE4_1__
					max_H_ = _mm_blendv_epi8(max_H_, H1, tmp);
					max_t_ = _mm_blendv_epi8(max_t_, t_, tmp);
#else
					max_H_ = _mm_or_si128(_mm_and_si128(tmp, H1), _mm_andnot_si128(tmp, max_H_));
					max_t_ = _mm_or_si128(_mm_and_si128(tmp, t_), _mm_andnot_si128(tmp, max_t_));
#endif
				}
				_mm_storeu_si128((__m128i*)HH, max_H_);
				_mm_storeu_si128((__m128i*)tt, max_t_);
				for (i = 0; i < 4; ++i)
					if (max_H < HH[i]) max_H = HH[i], max_t = tt[i] + i;
				for (; t < en0; ++t) { // for the rest of values that haven't been computed with SSE
					H[t] += (int32_t)v8[t];
					if (H[t] > max_H)
						max_H = H[t], max_t = t;
				}
#endif
			} else H[0] = v8[0] - qe, max_H = H[0], max_t = 0; // special casing r==0
			// update ez
#ifdef MM2_ADAPTIVE_BAND
			if (check_anti_ub && r >= w - 1) {
				int64_t ub_r = (int64_t)max_sc * ((int64_t)(r + 1 - w) >> 1) - anti_gap_pen;
				if ((int64_t)max_H <= ub_r) {
					anti_ok = 0;
					if (fail_r_out) *fail_r_out = r;
					if (fail_H_out) *fail_H_out = max_H;
					break;
				}
			}
#endif
			if (en0 == tlen - 1 && H[en0] > ez->mte)
				ez->mte = H[en0], ez->mte_q = r - en0;
			if (r - st0 == qlen - 1 && H[st0] > ez->mqe)
				ez->mqe = H[st0], ez->mqe_t = st0;
			if (ksw_apply_zdrop(ez, 1, max_H, r, max_t, zdrop, e2)) break;
			if (r == qlen + tlen - 2 && en0 == tlen - 1)
				ez->score = H[tlen - 1];
		} else { // find approximate max; Z-drop might be inaccurate, too.
			if (r > 0) {
				if (last_H0_t >= st0 && last_H0_t <= en0 && last_H0_t + 1 >= st0 && last_H0_t + 1 <= en0) {
					int32_t d0 = v8[last_H0_t];
					int32_t d1 = u8[last_H0_t + 1];
					if (d0 > d1) H0 += d0;
					else H0 += d1, ++last_H0_t;
				} else if (last_H0_t >= st0 && last_H0_t <= en0) {
					H0 += v8[last_H0_t];
				} else {
					++last_H0_t, H0 += u8[last_H0_t];
				}
			} else H0 = v8[0] - qe, last_H0_t = 0;
			if ((flag & KSW_EZ_APPROX_DROP) && ksw_apply_zdrop(ez, 1, H0, r, last_H0_t, zdrop, e2)) break;
			if (r == qlen + tlen - 2 && en0 == tlen - 1)
				ez->score = H0;
		}
		last_st = st, last_en = en;
		//for (t = st0; t <= en0; ++t) printf("(%d,%d)\t(%d,%d,%d,%d)\t%d\n", r, t, ((int8_t*)u)[t], ((int8_t*)v)[t], ((int8_t*)x)[t], ((int8_t*)y)[t], H[t]); // for debugging
	}
	kfree(km, mem);
	if (!approx_max) kfree(km, H);
	if (with_cigar) { // backtrack
		int rev_cigar = !!(flag & KSW_EZ_REV_CIGAR);
#ifdef MM2_ADAPTIVE_BAND
		if (anti_ok) {
#endif
		if (!ez->zdropped && !(flag&KSW_EZ_EXTZ_ONLY)) {
			ksw_backtrack(km, 1, rev_cigar, 0, (uint8_t*)p, off, off_end, n_col_*16, tlen-1, qlen-1, &ez->m_cigar, &ez->n_cigar, &ez->cigar);
		} else if (!ez->zdropped && (flag&KSW_EZ_EXTZ_ONLY) && ez->mqe + end_bonus > (int)ez->max) {
			ez->reach_end = 1;
			ksw_backtrack(km, 1, rev_cigar, 0, (uint8_t*)p, off, off_end, n_col_*16, ez->mqe_t, qlen-1, &ez->m_cigar, &ez->n_cigar, &ez->cigar);
		} else if (ez->max_t >= 0 && ez->max_q >= 0) {
			ksw_backtrack(km, 1, rev_cigar, 0, (uint8_t*)p, off, off_end, n_col_*16, ez->max_t, ez->max_q, &ez->m_cigar, &ez->n_cigar, &ez->cigar);
		}
#ifdef MM2_ADAPTIVE_BAND
		}
#endif
		kfree(km, mem2); kfree(km, off);
	}
#ifdef MM2_ADAPTIVE_BAND
	if (anti_ok_out) *anti_ok_out = anti_ok;
#endif
}

#ifdef MM2_ADAPTIVE_BAND
#ifdef KSW_CPU_DISPATCH
#ifdef __SSE4_1__
void ksw_extd2_sse41(void *km, int qlen, const uint8_t *query, int tlen, const uint8_t *target, int8_t m, const int8_t *mat,
				   int8_t q, int8_t e, int8_t q2, int8_t e2, int w, int zdrop, int end_bonus, int flag, ksw_extz_t *ez)
#else
void ksw_extd2_sse2(void *km, int qlen, const uint8_t *query, int tlen, const uint8_t *target, int8_t m, const int8_t *mat,
				   int8_t q, int8_t e, int8_t q2, int8_t e2, int w, int zdrop, int end_bonus, int flag, ksw_extz_t *ez)
#endif
#else
void ksw_extd2_sse(void *km, int qlen, const uint8_t *query, int tlen, const uint8_t *target, int8_t m, const int8_t *mat,
				   int8_t q, int8_t e, int8_t q2, int8_t e2, int w, int zdrop, int end_bonus, int flag, ksw_extz_t *ez)
#endif
{
	int max_len = tlen > qlen ? tlen : qlen;
	int diff = tlen > qlen ? tlen - qlen : qlen - tlen;
	int w_full = w < 0 ? max_len : w;
	int w_eff = w_full < max_len - 1 ? w_full : max_len - 1;
	int is_extz = !!(flag & KSW_EZ_EXTZ_ONLY);
	int approx_max = !!(flag & KSW_EZ_APPROX_MAX);
	int approx_drop = !!(flag & KSW_EZ_APPROX_DROP);
	int max_sc, i;

#ifdef MM2_WFA2
	if (ksw_extd2_wfa2(km, qlen, query, tlen, target, m, mat, q, e, q2, e2, w, zdrop, end_bonus, flag, ez))
		return;
#endif
#ifdef MM2_ADAPTIVE_BAND_STATS
	atomic_fetch_add(&g_ab_calls_total, 1);
#endif

	if (m <= 1 || qlen <= 0 || tlen <= 0 || q < 0 || e <= 0 || q2 < 0 || e2 <= 0 ||
	    (approx_max && approx_drop) || w_eff <= 64) {
#ifdef MM2_ADAPTIVE_BAND_STATS
		atomic_fetch_add(&g_ab_calls_bypass, 1);
		atomic_fetch_add(&g_ab_byp_cells, (uint64_t)(qlen + tlen) * (uint64_t)(w_eff + 1));
#endif
		ksw_extd2_sse_core(km, qlen, query, tlen, target, m, mat, q, e, q2, e2, w, zdrop, end_bonus, flag, ez, 0, 0, 0, 0);
		return;
	}
	for (i = 1, max_sc = mat[0]; i < (int)m * (int)m; ++i)
		if (mat[i] > max_sc) max_sc = mat[i];
	if (max_sc <= 0) {
#ifdef MM2_ADAPTIVE_BAND_STATS
		atomic_fetch_add(&g_ab_calls_bypass, 1);
		atomic_fetch_add(&g_ab_byp_cells, (uint64_t)(qlen + tlen) * (uint64_t)(w_eff + 1));
#endif
		ksw_extd2_sse_core(km, qlen, query, tlen, target, m, mat, q, e, q2, e2, w, zdrop, end_bonus, flag, ez, 0, 0, 0, 0);
		return;
	}

	int base = is_extz ? 0 : diff;
	int pad = 32;
	int w0 = base + pad;
	if (w0 * 2 >= w_eff) {
#ifdef MM2_ADAPTIVE_BAND_STATS
		atomic_fetch_add(&g_ab_calls_bypass, 1);
		atomic_fetch_add(&g_ab_byp_cells, (uint64_t)(qlen + tlen) * (uint64_t)(w_eff + 1));
#endif
		ksw_extd2_sse_core(km, qlen, query, tlen, target, m, mat, q, e, q2, e2, w, zdrop, end_bonus, flag, ez, 0, 0, 0, 0);
		return;
	}

#ifdef MM2_ADAPTIVE_BAND_STATS
	if (is_extz) atomic_fetch_add(&g_ab_extz_calls, 1);
	else         atomic_fetch_add(&g_ab_global_calls, 1);
	atomic_fetch_add(&g_ab_cells_full_est, (uint64_t)(qlen + tlen) * (uint64_t)(w_eff + 1));
#endif

	int need_anti = is_extz || (!approx_max && zdrop >= 0);
#ifdef MM2_ADAPTIVE_BAND_STATS
	int try_idx = 0;
#endif
	int w_limit = (!is_extz && !need_anti) ? (w_eff * 7) / 8 : (w_eff >> 1);
	/* For large global approx-max gap-fills (max_len >= 512), probe with
	 * KSW_EZ_SCORE_ONLY first so we never allocate/write the backtrack matrix p[]
	 * until we know the exact certifying band width w_cert. */
	int want_cigar = !(flag & KSW_EZ_SCORE_ONLY);
	int probe_score_only = (want_cigar && !is_extz && !need_anti && max_len >= 512);
	while (w0 <= w_limit) {
		int anti_ok = 1, fail_r = 0;
		int32_t fail_H = 0;
		int cur_flag = probe_score_only ? (flag | KSW_EZ_SCORE_ONLY) : flag;
#ifdef MM2_ADAPTIVE_BAND_STATS
		++try_idx;
		atomic_fetch_add(&g_ab_cells_used_est, (uint64_t)(qlen + tlen) * (uint64_t)(w0 + 1));
#endif
		ksw_extd2_sse_core(km, qlen, query, tlen, target, m, mat, q, e, q2, e2, w0, zdrop, end_bonus, cur_flag, ez,
		                   need_anti, &anti_ok, &fail_r, &fail_H);

		int certified = 0;
		if (!is_extz) {
			if (!need_anti) {
				if (!ez->zdropped) {
					int64_t ub = ksw_ab_ub_global(max_sc, q, e, q2, e2, tlen, qlen, w0);
					if ((int64_t)ez->score > ub) certified = 1;
				}
			} else if (anti_ok) {
				if (ez->zdropped) {
					certified = 1;
				} else {
					int64_t ub = ksw_ab_ub_global(max_sc, q, e, q2, e2, tlen, qlen, w0);
					if ((int64_t)ez->score > ub) certified = 1;
				}
			}
		} else {
			if (anti_ok) {
				if (ez->zdropped) {
					certified = 1;
				} else {
					int64_t ub_mqe = ksw_ab_ub_mqe(max_sc, q, e, q2, e2, tlen, qlen, w0);
					if (ez->mqe + end_bonus > (int)ez->max) {
						if ((int64_t)ez->mqe > ub_mqe) certified = 1;
					} else {
						if (ub_mqe + (int64_t)end_bonus <= (int64_t)ez->max) certified = 1;
					}
				}
			}
		}

		if (certified) {
			if (probe_score_only) {
				/* Certified on a score-only probe: re-run at this exact tight w0 with CIGAR */
				ksw_extd2_sse_core(km, qlen, query, tlen, target, m, mat, q, e, q2, e2, w0, zdrop, end_bonus, flag, ez, 0, 0, 0, 0);
			}
#ifdef MM2_ADAPTIVE_BAND_STATS
			if (try_idx == 1) atomic_fetch_add(&g_ab_cert_try1, 1);
			else              atomic_fetch_add(&g_ab_cert_tryN, 1);
#endif
			return;
		}

		/* Compute smart next band width:
		 * If global score > 0 and w_cert <= w_limit, w0 already enclosed the true
		 * alignment, so jump directly to w_cert (guaranteed to certify on next try)
		 * and enable CIGAR immediately.
		 * Otherwise cap jump to 4x pad so a misaligned narrow-band score (e.g. from
		 * an SV larger than w0) doesn't jump prematurely to w_full before enclosing the SV. */
		int w_cap = base + pad * 4;
		int w_next = w_cap;
		if (!is_extz && (!need_anti || anti_ok) && !ez->zdropped) {
			int w_cert = ksw_ab_next_w_global(ez->score, max_sc, q, e, q2, e2, tlen, qlen, w0 + 1, w_eff);
			if (ez->score > 0 && w_cert <= w_limit) {
				w_next = w_cert;
				probe_score_only = 0; /* next pass is expected to certify: compute CIGAR directly */
			} else if (w_cert > w0 && w_cert < w_next) {
				w_next = w_cert;
			}
		} else if (need_anti && !anti_ok) {
			int w_anti = ksw_ab_next_w_anti(fail_H, fail_r, max_sc, q, e, q2, e2, w0 + 1, w_eff);
			int w_quad = base + pad * 4;
			w_next = w_anti > w_quad ? w_anti : w_quad;
		}
		if (w_next <= w0) w_next = w0 + 32;
		w0 = w_next;
		pad = w0 - base;
	}

#ifdef MM2_ADAPTIVE_BAND_STATS
	atomic_fetch_add(&g_ab_fallback_full, 1);
	{
		uint64_t c = (uint64_t)(qlen + tlen) * (uint64_t)(w_eff + 1);
		atomic_fetch_add(&g_ab_cells_used_est, c);
		if (is_extz) atomic_fetch_add(&g_ab_fb_extz_cells, c);
		else         atomic_fetch_add(&g_ab_fb_global_cells, c);
	}
#endif
	ksw_extd2_sse_core(km, qlen, query, tlen, target, m, mat, q, e, q2, e2, w, zdrop, end_bonus, flag, ez, 0, 0, 0, 0);
}
#endif // ~MM2_ADAPTIVE_BAND
#endif // __SSE2__
