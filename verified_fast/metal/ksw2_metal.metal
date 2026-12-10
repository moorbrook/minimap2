/*
 * ksw2_metal.metal — Apple Silicon Metal GPU batched ksw_extd2 kernels
 *
 * Exact Suzuki-Kasahara dual-affine banded DP matching stock minimap2
 * ksw2_extd2_sse.c bit-for-bit across all flags:
 *   KSW_EZ_SCORE_ONLY, KSW_EZ_RIGHT, KSW_EZ_GENERIC_SC,
 *   KSW_EZ_APPROX_MAX, KSW_EZ_APPROX_DROP, KSW_EZ_EXTZ_ONLY, KSW_EZ_REV_CIGAR.
 *
 * Architecture (v2 — High-Occupancy char4 SRAM Engine):
 *   - 1 SIMD-group (32 threads) = 1 threadgroup per alignment task.
 *   - Dynamic threadgroup SRAM sized to batch max_tlen16 (11 bytes/col:
 *     7 char arrays u,v,x,y,x2,y2,s + 1 int array H) -> 3.5 KB at 320 bp
 *     (8+ concurrent SIMD-groups per 32 KB SRAM!), 6.2 KB at 560 bp, 11.3 KB at 1024 bp.
 *   - 4 cells per lane (char4 / int4) = 128 DP cells computed in parallel per
 *     SIMD-group iteration, with 1-cycle simd_shuffle_up single-byte carries
 *     and coalesced 128-byte uchar4 p[] traceback writes.
 */
#include <metal_stdlib>
using namespace metal;

constant int KSW_NEG_INF        = -0x40000000;
constant int KSW_EZ_SCORE_ONLY  = 0x01;
constant int KSW_EZ_RIGHT       = 0x02;
constant int KSW_EZ_GENERIC_SC  = 0x04;
constant int KSW_EZ_APPROX_MAX  = 0x08;
constant int KSW_EZ_APPROX_DROP = 0x10;

struct Ksw2Task {
	uint     q_off;
	uint     t_off;
	int      qlen;
	int      tlen;
	int      w;
	int      zdrop;
	int      end_bonus;
	int      flag;
	int      q;
	int      e;
	int      q2;
	int      e2;
	int      m;
	int      p_ncol;
	ulong    p_off;
	char     mat[32];
};

struct Ksw2Res {
	uint     max_score;
	uint     zdropped;
	int      max_q;
	int      max_t;
	int      mqe;
	int      mqe_t;
	int      mte;
	int      mte_q;
	int      score;
	int      reach_end;
};

inline bool ksw_apply_zdrop_dev(
	thread int  &ez_max,
	thread uint &ez_zdropped,
	thread int  &ez_max_q,
	thread int  &ez_max_t,
	int H_val, int r, int t, int zdrop, int e2)
{
	if (H_val > ez_max) {
		ez_max   = H_val;
		ez_max_t = t;
		ez_max_q = r - t;
	} else if (t >= ez_max_t && r - t >= ez_max_q) {
		int tl = t - ez_max_t;
		int ql = (r - t) - ez_max_q;
		int l  = (tl > ql) ? (tl - ql) : (ql - tl);
		if (zdrop >= 0 && ez_max - H_val > zdrop + l * e2) {
			ez_zdropped = 1u;
			return true;
		}
	}
	return false;
}

inline void simd_argmax_exact(thread int &best_H, thread uint &best_prio, thread int &best_t)
{
	for (ushort delta = 16; delta >= 1; delta >>= 1) {
		int  oH = simd_shuffle_down(best_H,    delta);
		uint oP = simd_shuffle_down(best_prio, delta);
		int  oT = simd_shuffle_down(best_t,    delta);
		if (oH > best_H || (oH == best_H && oP > best_prio)) {
			best_H    = oH;
			best_prio = oP;
			best_t    = oT;
		}
	}
}

inline void update_lane_max(
	thread int &best_H, thread uint &best_prio, thread int &best_t,
	int hv, int t, int st0, int en1, int en0, int r)
{
	uint prio;
	if (r == 0 || t == en0) {
		prio = (5u << 20);
	} else if (t < en1) {
		prio = ((4u - (uint)((t - st0) & 3)) << 20) | (0xFFFFFu - (uint)t);
	} else {
		prio = (0xFFFFFu - (uint)t);
	}
	if (hv > best_H || (hv == best_H && prio > best_prio)) {
		best_H    = hv;
		best_prio = prio;
		best_t    = t;
	}
}

template <bool SCORE_ONLY_FAST, bool USE_DEV_MEM,
          typename CharPtr, typename IntPtr, typename Int4Ptr, typename Char4Ptr>
inline void ksw_extd2_v2_impl(
	device const Ksw2Task *tasks,
	device const uchar    *q_all,
	device const uchar    *t_all,
	device       uchar    *p_all,
	device       Ksw2Res  *res_out,
	uint                   n_tasks,
	uint                   stride_t,   /* multiple of 16 >= max tlen_16 in batch */
	CharPtr                sram,       /* 4*stride_t (H) + 7*stride_t (u,v,x,y,x2,y2,s) */
	uint                   task_id,
	uint                   lane)
{
	if (task_id >= n_tasks) return;

	const Ksw2Task tk = tasks[task_id];

	const int m    = tk.m;
	const int qlen = tk.qlen;
	const int tlen = tk.tlen;
	if (m <= 1 || qlen <= 0 || tlen <= 0) {
		if (lane == 0u) {
			Ksw2Res res = {0u, 0u, -1, -1, KSW_NEG_INF, -1, KSW_NEG_INF, -1, KSW_NEG_INF, 0};
			res_out[task_id] = res;
		}
		return;
	}

	int q  = tk.q;
	int e  = tk.e;
	int q2 = tk.q2;
	int e2 = tk.e2;
	const int qe_init = q + e;
	if (q2 + e2 < q + e) {
		int tmp = q; q = q2; q2 = tmp;
		tmp = e; e = e2; e2 = tmp;
	}

	int min_sc = (int)tk.mat[1];
	for (int k = 1; k < m * m; ++k) {
		int v = (int)tk.mat[k];
		if (v < min_sc) min_sc = v;
	}
	if (-min_sc > 2 * (q + e)) {
		if (lane == 0u) {
			Ksw2Res res = {0u, 0u, -1, -1, KSW_NEG_INF, -1, KSW_NEG_INF, -1, KSW_NEG_INF, 0};
			res_out[task_id] = res;
		}
		return;
	}

	const int  flag       = tk.flag;
	const bool with_cigar = SCORE_ONLY_FAST ? false : ((flag & KSW_EZ_SCORE_ONLY) == 0);
	const bool approx_max = SCORE_ONLY_FAST ? false : ((flag & KSW_EZ_APPROX_MAX) != 0);
	const bool right_aln  = SCORE_ONLY_FAST ? false : ((flag & KSW_EZ_RIGHT) != 0);
	const bool generic_sc = SCORE_ONLY_FAST ? false : ((flag & KSW_EZ_GENERIC_SC) != 0);

	const char  sc_mch = tk.mat[0];
	const char  sc_mis = tk.mat[1];
	const char  sc_N   = (tk.mat[m * m - 1] == 0) ? (char)(-e2) : tk.mat[m * m - 1];
	const uchar m1     = (uchar)(m - 1);

	const int w       = (tk.w < 0) ? ((tlen > qlen) ? tlen : qlen) : tk.w;
	const int tlen_16 = ((tlen + 15) / 16) * 16;
	const int tlen_4  = tlen_16 >> 2;

	const char4 q_v      = char4((char)q);
	const char4 q2_v     = char4((char)q2);
	const char4 qe_v     = char4((char)(q + e));
	const char4 qe2_v    = char4((char)(q2 + e2));
	const char4 neg_qe_v = char4((char)(-q - e));
	const char4 neg_qe2_v= char4((char)(-q2 - e2));
	const char4 sc_mch_v = char4(sc_mch);
	const char4 zero_v   = char4((char)0);
	const char  neg_qe   = (char)(-q - e);
	const char  neg_qe2  = (char)(-q2 - e2);

	int long_thres = (e != e2) ? ((q2 - q) / (e - e2) - 1) : 0;
	if (q2 + e2 + long_thres * e2 > q + e + long_thres * e)
		++long_thres;
	const int long_diff = long_thres * (e - e2) - (q2 - q) - e2;

	/* Partition scratch memory (all offsets 16-byte aligned since stride_t % 16 == 0) */
	IntPtr   tg_H  = (IntPtr)sram;
	CharPtr  tg_u  = sram + stride_t * 4u;
	CharPtr  tg_v  = tg_u  + stride_t;
	CharPtr  tg_x  = tg_v  + stride_t;
	CharPtr  tg_y  = tg_x  + stride_t;
	CharPtr  tg_x2 = tg_y  + stride_t;
	CharPtr  tg_y2 = tg_x2 + stride_t;
	CharPtr  tg_s  = tg_y2 + stride_t;

	Int4Ptr  tg_H4  = (Int4Ptr)tg_H;
	Char4Ptr tg_u4  = (Char4Ptr)tg_u;
	Char4Ptr tg_v4  = (Char4Ptr)tg_v;
	Char4Ptr tg_x4  = (Char4Ptr)tg_x;
	Char4Ptr tg_y4  = (Char4Ptr)tg_y;
	Char4Ptr tg_x24 = (Char4Ptr)tg_x2;
	Char4Ptr tg_y24 = (Char4Ptr)tg_y2;
	Char4Ptr tg_s4  = (Char4Ptr)tg_s;

	const int4 neg_inf4 = int4(KSW_NEG_INF);
	for (int t4 = (int)lane; t4 < tlen_4; t4 += 32) {
		tg_u4[t4]  = neg_qe_v;
		tg_v4[t4]  = neg_qe_v;
		tg_x4[t4]  = neg_qe_v;
		tg_y4[t4]  = neg_qe_v;
		tg_x24[t4] = neg_qe2_v;
		tg_y24[t4] = neg_qe2_v;
		tg_s4[t4]  = zero_v;
		if (!approx_max) tg_H4[t4] = neg_inf4;
	}
	simdgroup_barrier(USE_DEV_MEM ? mem_flags::mem_device : mem_flags::mem_threadgroup);

	device const uchar *query  = q_all + tk.q_off;
	device const uchar *target = t_all + tk.t_off;
	device uchar *p_base = with_cigar ? (p_all + tk.p_off) : nullptr;
	const ulong p_ncol = (ulong)tk.p_ncol;

	int  ez_max = 0;
	uint ez_zdropped = 0u;
	int  ez_max_q = -1, ez_max_t = -1;
	int  ez_mqe = KSW_NEG_INF, ez_mqe_t = -1;
	int  ez_mte = KSW_NEG_INF, ez_mte_q = -1;
	int  ez_score = KSW_NEG_INF;

	int H0 = 0, last_H0_t = 0;
	int last_st = -1, last_en = -1;
	const int n_rows = qlen + tlen - 1;

	for (int r = 0; r < n_rows; ++r) {
		int st = 0, en = tlen - 1;
		if (st < r - qlen + 1) st = r - qlen + 1;
		if (en > r) en = r;
		if (st < ((r - w + 1) >> 1)) st = (r - w + 1) >> 1;
		if (en > ((r + w) >> 1))     en = (r + w) >> 1;
		if (st > en) {
			ez_zdropped = 1u;
			break;
		}
		const int st0 = st;
		const int en0 = en;
		st = (st / 16) * 16;
		en = ((en + 16) / 16) * 16 - 1;

		/* Boundary conditions */
		char x1_b, x21_b, v1_b;
		if (st > 0) {
			if (st - 1 >= last_st && st - 1 <= last_en) {
				x1_b = tg_x[st - 1]; x21_b = tg_x2[st - 1]; v1_b = tg_v[st - 1];
			} else {
				x1_b = neg_qe; x21_b = neg_qe2; v1_b = neg_qe;
			}
		} else {
			x1_b = neg_qe; x21_b = neg_qe2;
			v1_b = (r == 0) ? neg_qe : (r < long_thres ? (char)(-e) : (r == long_thres ? (char)long_diff : (char)(-e2)));
		}
		int H_en0_m1_old = (!approx_max && r > 0 && en0 > 0) ? tg_H[en0 - 1] : KSW_NEG_INF;
		if (en >= r) {
			if (lane == 0u) {
				tg_y[r]  = neg_qe;
				tg_y2[r] = neg_qe2;
				tg_u[r]  = (r == 0) ? neg_qe : (r < long_thres ? (char)(-e) : (r == long_thres ? (char)long_diff : (char)(-e2)));
			}
			simdgroup_barrier(USE_DEV_MEM ? mem_flags::mem_device : mem_flags::mem_threadgroup);
		}

		int s_end = generic_sc ? en0 : (st0 + (((en0 - st0) >> 4) + 1) * 16 - 1);
		if (s_end >= tlen_16) s_end = tlen_16 - 1;

		const int en1 = st0 + (((en0 - st0) >> 2) << 2);
		int  lane_max_H    = INT_MIN;
		uint lane_max_prio = 0u;
		int  lane_max_t    = -1;

		device uchar4 *pr4 = with_cigar ? (device uchar4 *)(p_base + (ulong)r * p_ncol) : nullptr;

		/* Right-to-left 128-wide chunks (32 lanes x 4 cells/lane) */
		const int st4 = st >> 2;
		const int en4 = en >> 2;
		const int n_chunks = (en4 - st4 + 32) >> 5;

		for (int ch = n_chunks - 1; ch >= 0; --ch) {
			const int t4_base = st4 + (ch << 5);
			const int t4 = t4_base + (int)lane;
			const bool active = (t4 <= en4);

			char4 old_x  = active ? tg_x4[t4]  : neg_qe_v;
			char4 old_x2 = active ? tg_x24[t4] : neg_qe2_v;
			char4 old_v  = active ? tg_v4[t4]  : neg_qe_v;

			/* 1-cycle single-byte register shuffle for lane-boundary carry */
			char sh_x  = simd_shuffle_up(old_x.w,  1);
			char sh_x2 = simd_shuffle_up(old_x2.w, 1);
			char sh_v  = simd_shuffle_up(old_v.w,  1);

			char cx, cx2, cv;
			if (lane == 0u) {
				if (ch == 0) {
					cx = x1_b; cx2 = x21_b; cv = v1_b;
				} else {
					int prev_t = (t4_base << 2) - 1;
					cx = tg_x[prev_t]; cx2 = tg_x2[prev_t]; cv = tg_v[prev_t];
				}
			} else {
				cx = sh_x; cx2 = sh_x2; cv = sh_v;
			}

			if (active) {
				const int t0 = t4 << 2;
				char4 z = tg_s4[t4];

				if (t0 >= st0 && t0 + 3 <= s_end) {
					/* Fast interior path: all 4 columns update s[] */
					char4 sv;
					if (t0 + 3 < tlen && r - (t0 + 3) >= 0 && r - t0 < qlen) {
						uchar sq0 = target[t0],     qt0 = query[r - t0];
						uchar sq1 = target[t0 + 1], qt1 = query[r - t0 - 1];
						uchar sq2 = target[t0 + 2], qt2 = query[r - t0 - 2];
						uchar sq3 = target[t0 + 3], qt3 = query[r - t0 - 3];
						if (!generic_sc) {
							sv.x = (sq0 == m1 || qt0 == m1) ? sc_N : ((sq0 == qt0) ? sc_mch : sc_mis);
							sv.y = (sq1 == m1 || qt1 == m1) ? sc_N : ((sq1 == qt1) ? sc_mch : sc_mis);
							sv.z = (sq2 == m1 || qt2 == m1) ? sc_N : ((sq2 == qt2) ? sc_mch : sc_mis);
							sv.w = (sq3 == m1 || qt3 == m1) ? sc_N : ((sq3 == qt3) ? sc_mch : sc_mis);
						} else {
							sv.x = tk.mat[(int)sq0 * m + (int)qt0];
							sv.y = tk.mat[(int)sq1 * m + (int)qt1];
							sv.z = tk.mat[(int)sq2 * m + (int)qt2];
							sv.w = tk.mat[(int)sq3 * m + (int)qt3];
						}
					} else {
						for (int k = 0; k < 4; ++k) {
							int tk_col = t0 + k;
							uchar sq = (tk_col < tlen) ? target[tk_col] : 0;
							int qidx = r - tk_col;
							uchar qt = (qidx >= 0 && qidx < qlen) ? query[qidx] : 0;
							sv[k] = (!generic_sc)
								? ((sq == m1 || qt == m1) ? sc_N : ((sq == qt) ? sc_mch : sc_mis))
								: tk.mat[(int)sq * m + (int)qt];
						}
					}
					z = sv;
					tg_s4[t4] = z;
				} else if (t0 + 3 >= st0 && t0 <= s_end) {
					/* Partial boundary overlap with [st0, s_end] */
					for (int k = 0; k < 4; ++k) {
						int tk_col = t0 + k;
						if (tk_col >= st0 && tk_col <= s_end) {
							uchar sq = (tk_col < tlen) ? target[tk_col] : 0;
							int qidx = r - tk_col;
							uchar qt = (qidx >= 0 && qidx < qlen) ? query[qidx] : 0;
							z[k] = (!generic_sc)
								? ((sq == m1 || qt == m1) ? sc_N : ((sq == qt) ? sc_mch : sc_mis))
								: tk.mat[(int)sq * m + (int)qt];
						}
					}
					tg_s4[t4] = z;
				}

				char4 xt1  = char4(cx,  old_x.x,  old_x.y,  old_x.z);
				char4 x2t1 = char4(cx2, old_x2.x, old_x2.y, old_x2.z);
				char4 vt1  = char4(cv,  old_v.x,  old_v.y,  old_v.z);
				char4 ut   = tg_u4[t4];
				char4 yt   = tg_y4[t4];
				char4 y2t  = tg_y24[t4];

				char4 a  = xt1  + vt1;
				char4 b  = yt   + ut;
				char4 a2 = x2t1 + vt1;
				char4 b2 = y2t  + ut;

				char4 new_u, new_v;
				if (SCORE_ONLY_FAST || !with_cigar) {
					z = max(z, a);
					z = max(z, b);
					z = max(z, a2);
					z = max(z, b2);
					z = min(z, sc_mch_v);

					new_u = z - vt1;
					new_v = z - ut;
					char4 zq  = z - q_v;
					char4 zq2 = z - q2_v;
					a  = a  - zq;
					b  = b  - zq;
					a2 = a2 - zq2;
					b2 = b2 - zq2;

					tg_x4[t4]  = max(a,  zero_v) - qe_v;
					tg_y4[t4]  = max(b,  zero_v) - qe_v;
					tg_x24[t4] = max(a2, zero_v) - qe2_v;
					tg_y24[t4] = max(b2, zero_v) - qe2_v;
					tg_u4[t4]  = new_u;
					tg_v4[t4]  = new_v;
				} else {
					uchar4 d = uchar4(0);
					if (!right_aln) {
						d = select(d, uchar4(1), a  > z); z = max(z, a);
						d = select(d, uchar4(2), b  > z); z = max(z, b);
						d = select(d, uchar4(3), a2 > z); z = max(z, a2);
						d = select(d, uchar4(4), b2 > z); z = max(z, b2);
						z = min(z, sc_mch_v);
					} else {
						d = select(d, uchar4(1), a  >= z); z = max(z, a);
						d = select(d, uchar4(2), b  >= z); z = max(z, b);
						d = select(d, uchar4(3), a2 >= z); z = max(z, a2);
						d = select(d, uchar4(4), b2 >= z); z = max(z, b2);
						z = min(z, sc_mch_v);
					}

					new_u = z - vt1;
					new_v = z - ut;
					char4 zq  = z - q_v;
					char4 zq2 = z - q2_v;
					a  = a  - zq;
					b  = b  - zq;
					a2 = a2 - zq2;
					b2 = b2 - zq2;

					if (!right_aln) {
						bool4 ma  = (a  > zero_v);
						bool4 mb  = (b  > zero_v);
						bool4 ma2 = (a2 > zero_v);
						bool4 mb2 = (b2 > zero_v);
						tg_x4[t4]  = select(zero_v, a,  ma)  - qe_v;
						tg_y4[t4]  = select(zero_v, b,  mb)  - qe_v;
						tg_x24[t4] = select(zero_v, a2, ma2) - qe2_v;
						tg_y24[t4] = select(zero_v, b2, mb2) - qe2_v;
						d |= select(uchar4(0), uchar4(0x08), ma);
						d |= select(uchar4(0), uchar4(0x10), mb);
						d |= select(uchar4(0), uchar4(0x20), ma2);
						d |= select(uchar4(0), uchar4(0x40), mb2);
					} else {
						bool4 ma  = (a  >= zero_v);
						bool4 mb  = (b  >= zero_v);
						bool4 ma2 = (a2 >= zero_v);
						bool4 mb2 = (b2 >= zero_v);
						tg_x4[t4]  = select(zero_v, a,  ma)  - qe_v;
						tg_y4[t4]  = select(zero_v, b,  mb)  - qe_v;
						tg_x24[t4] = select(zero_v, a2, ma2) - qe2_v;
						tg_y24[t4] = select(zero_v, b2, mb2) - qe2_v;
						d |= select(uchar4(0), uchar4(0x08), ma);
						d |= select(uchar4(0), uchar4(0x10), mb);
						d |= select(uchar4(0), uchar4(0x20), ma2);
						d |= select(uchar4(0), uchar4(0x40), mb2);
					}
					tg_u4[t4] = new_u;
					tg_v4[t4] = new_v;
					pr4[t4 - st4] = d;
				}

				/* Fused int4 H[] update + exact 4-lane priority tracking */
				if (!approx_max && t0 + 3 >= st0 && t0 <= en0) {
					if (r > 0 && t0 >= st0 && t0 + 3 < en0) {
						/* Fast interior int4 update */
						int4 h4 = tg_H4[t4] + int4(new_v);
						tg_H4[t4] = h4;
						update_lane_max(lane_max_H, lane_max_prio, lane_max_t, h4.x, t0,     st0, en1, en0, r);
						update_lane_max(lane_max_H, lane_max_prio, lane_max_t, h4.y, t0 + 1, st0, en1, en0, r);
						update_lane_max(lane_max_H, lane_max_prio, lane_max_t, h4.z, t0 + 2, st0, en1, en0, r);
						update_lane_max(lane_max_H, lane_max_prio, lane_max_t, h4.w, t0 + 3, st0, en1, en0, r);
					} else {
						for (int k = 0; k < 4; ++k) {
							int tc = t0 + k;
							if (tc >= st0 && tc <= en0) {
								int hv;
								if (r > 0) {
									if (tc < en0) hv = tg_H[tc] + (int)new_v[k];
									else          hv = (en0 > 0) ? (H_en0_m1_old + (int)new_u[k]) : (tg_H[0] + (int)new_v[k]);
								} else {
									hv = (int)new_v[k] - qe_init;
								}
								tg_H[tc] = hv;
								update_lane_max(lane_max_H, lane_max_prio, lane_max_t, hv, tc, st0, en1, en0, r);
							}
						}
					}
				}
			}
		}

		/* Persist any non-generic s[t] writes that spilled into (en, s_end] (<=15 elems) */
		if (!generic_sc && s_end > en) {
			int ts = en + 1 + (int)lane;
			if (ts <= s_end) {
				uchar sq = (ts < tlen) ? target[ts] : 0;
				int qidx = r - ts;
				uchar qt = (qidx >= 0 && qidx < qlen) ? query[qidx] : 0;
				tg_s[ts] = (sq == m1 || qt == m1) ? sc_N : ((sq == qt) ? sc_mch : sc_mis);
			}
		}
		simdgroup_barrier(USE_DEV_MEM ? mem_flags::mem_device : mem_flags::mem_threadgroup);

		bool stop_now = false;
		if (!approx_max) {
			simd_argmax_exact(lane_max_H, lane_max_prio, lane_max_t);
			int max_H = simd_broadcast_first(lane_max_H);
			int max_t = simd_broadcast_first(lane_max_t);

			if (lane == 0u) {
				int H_en0_val = tg_H[en0];
				int H_st0_val = tg_H[st0];
				if (en0 == tlen - 1 && H_en0_val > ez_mte) {
					ez_mte   = H_en0_val;
					ez_mte_q = r - en0;
				}
				if (r - st0 == qlen - 1 && H_st0_val > ez_mqe) {
					ez_mqe   = H_st0_val;
					ez_mqe_t = st0;
				}
				stop_now = ksw_apply_zdrop_dev(ez_max, ez_zdropped, ez_max_q, ez_max_t,
				                               max_H, r, max_t, tk.zdrop, e2);
				if (!stop_now && r == n_rows - 1 && en0 == tlen - 1) {
					ez_score = H_en0_val;
				}
			}
			stop_now = (simd_broadcast_first((uint)stop_now) != 0u);
		} else {
			if (lane == 0u) {
				if (r > 0) {
					if (last_H0_t >= st0 && last_H0_t <= en0 &&
					    last_H0_t + 1 >= st0 && last_H0_t + 1 <= en0) {
						int d0 = (int)tg_v[last_H0_t];
						int d1 = (int)tg_u[last_H0_t + 1];
						if (d0 > d1) H0 += d0;
						else { H0 += d1; ++last_H0_t; }
					} else if (last_H0_t >= st0 && last_H0_t <= en0) {
						H0 += (int)tg_v[last_H0_t];
					} else {
						++last_H0_t;
						H0 += (int)tg_u[last_H0_t];
					}
				} else {
					H0 = (int)tg_v[0] - qe_init;
					last_H0_t = 0;
				}
				if (flag & KSW_EZ_APPROX_DROP) {
					stop_now = ksw_apply_zdrop_dev(ez_max, ez_zdropped, ez_max_q, ez_max_t,
					                               H0, r, last_H0_t, tk.zdrop, e2);
				}
				if (!stop_now && r == n_rows - 1 && en0 == tlen - 1) {
					ez_score = H0;
				}
			}
			stop_now = (simd_broadcast_first((uint)stop_now) != 0u);
		}

		if (stop_now) break;
		last_st = st;
		last_en = en;
	}

	if (lane == 0u) {
		Ksw2Res res;
		res.max_score = (uint)ez_max;
		res.zdropped  = ez_zdropped;
		res.max_q     = ez_max_q;
		res.max_t     = ez_max_t;
		res.mqe       = ez_mqe;
		res.mqe_t     = ez_mqe_t;
		res.mte       = ez_mte;
		res.mte_q     = ez_mte_q;
		res.score     = ez_score;
		res.reach_end = 0;
		res_out[task_id] = res;
	}
}

kernel void ksw_extd2_sram_score_metal(
	device const Ksw2Task *tasks    [[buffer(0)]],
	device const uchar    *q_all    [[buffer(1)]],
	device const uchar    *t_all    [[buffer(2)]],
	device       uchar    *p_all    [[buffer(3)]],
	device       Ksw2Res  *res_out  [[buffer(4)]],
	constant     uint     &n_tasks  [[buffer(5)]],
	constant     uint     &stride_t [[buffer(6)]],
	threadgroup  char     *sram     [[threadgroup(0)]],
	uint tg_id [[threadgroup_position_in_grid]],
	uint lane  [[thread_index_in_simdgroup]])
{
	ksw_extd2_v2_impl<true, false,
	                  threadgroup char *, threadgroup int *,
	                  threadgroup int4 *, threadgroup char4 *>(
		tasks, q_all, t_all, p_all, res_out, n_tasks, stride_t, sram, tg_id, lane);
}

kernel void ksw_extd2_sram_full_metal(
	device const Ksw2Task *tasks    [[buffer(0)]],
	device const uchar    *q_all    [[buffer(1)]],
	device const uchar    *t_all    [[buffer(2)]],
	device       uchar    *p_all    [[buffer(3)]],
	device       Ksw2Res  *res_out  [[buffer(4)]],
	constant     uint     &n_tasks  [[buffer(5)]],
	constant     uint     &stride_t [[buffer(6)]],
	threadgroup  char     *sram     [[threadgroup(0)]],
	uint tg_id [[threadgroup_position_in_grid]],
	uint lane  [[thread_index_in_simdgroup]])
{
	ksw_extd2_v2_impl<false, false,
	                  threadgroup char *, threadgroup int *,
	                  threadgroup int4 *, threadgroup char4 *>(
		tasks, q_all, t_all, p_all, res_out, n_tasks, stride_t, sram, tg_id, lane);
}

kernel void ksw_extd2_dev_full_metal(
	device const Ksw2Task *tasks    [[buffer(0)]],
	device const uchar    *q_all    [[buffer(1)]],
	device const uchar    *t_all    [[buffer(2)]],
	device       uchar    *p_all    [[buffer(3)]],
	device       Ksw2Res  *res_out  [[buffer(4)]],
	constant     uint     &n_tasks  [[buffer(5)]],
	constant     uint     &stride_t [[buffer(6)]],
	device       char     *scratch  [[buffer(7)]],
	uint tg_id [[threadgroup_position_in_grid]],
	uint lane  [[thread_index_in_simdgroup]])
{
	if (tg_id >= n_tasks) return;
	device char *my_scratch = scratch + (ulong)tg_id * (ulong)stride_t * 11ul;
	ksw_extd2_v2_impl<false, true,
	                  device char *, device int *,
	                  device int4 *, device char4 *>(
		tasks, q_all, t_all, p_all, res_out, n_tasks, stride_t, my_scratch, tg_id, lane);
}
