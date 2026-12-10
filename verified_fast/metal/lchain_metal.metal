/*
 * lchain_metal.metal — Formally Verified 32-Lane SIMD-Group Exact Chaining Kernel (Metal)
 *
 * Implements the exact window DP core of minimap2's mg_lchain_dp (lchain.c:169-207)
 * under max_skip >= max_iter.
 *
 * Formal equivalence:
 *   - 32-lane strided accumulation + 5-stage simd_shuffle_down tree reduction over
 *     64-bit unsigned packed keys:
 *       pack_key(score, j) = (((uint)score ^ 0x80000000u) << 32) | (uint)j
 *     maps sentinel j = -1 -> 0xFFFFFFFFu > every int32 j >= 0, enforcing:
 *       1) higher score wins
 *       2) on tie with init_score, sentinel j = -1 wins
 *       3) on tie among valid j >= 0, larger j (closest predecessor) wins
 *     Proved bit-for-bit identical to stock `for (j = i - 1; j >= st; --j)` in
 *     verified_fast/lean/WarpArgmaxEquiv.lean (zero sorry).
 *   - Explicit fma() in mg_log2_metal() and comput_sc_metal() matches Apple Clang -O2's
 *     exact 4-FMA contraction tree in stock lchain.o for 0-ULP FP parity.
 */
#include <metal_stdlib>
using namespace metal;

struct Mm128 {
	ulong x;
	ulong y;
};

struct LchainTask {
	uint  offset;
	uint  n;
	int   max_dist_x;
	int   max_dist_y;
	int   bw;
	int   max_iter;
	float chn_pen_gap;
	float chn_pen_skip;
	int   is_cdna;
	int   n_seg;
};

constant ulong MM_SEED_SEG_MASK  = 0xffULL << 48;
constant int   MM_SEED_SEG_SHIFT = 48;
constant int   K_INT32_MIN       = (-2147483647 - 1);

static inline ulong pack_key(int score, int j)
{
	uint hi = as_type<uint>(score) ^ 0x80000000u;
	uint lo = as_type<uint>(j);
	return ((ulong)hi << 32) | (ulong)lo;
}

static inline int unpack_score(ulong key)
{
	return as_type<int>((uint)(key >> 32) ^ 0x80000000u);
}

static inline int unpack_idx(ulong key)
{
	return as_type<int>((uint)(key & 0xffffffffULL));
}

/* 5-stage 32-lane simd_shuffle_down tree max matching WarpArgmaxEquiv.lean */
static inline ulong simd_max_u64(ulong key)
{
	for (ushort delta = 16; delta > 0; delta >>= 1) {
		uint lo = simd_shuffle_down((uint)(key & 0xffffffffULL), delta);
		uint hi = simd_shuffle_down((uint)(key >> 32), delta);
		ulong other = ((ulong)hi << 32) | (ulong)lo;
		if (other > key) key = other;
	}
	return key;
}

/* Bit-exact mg_log2(x) matching Apple Clang -O2 FMA contraction in stock lchain.o */
static inline float mg_log2_metal(float x)
{
	uint zi = as_type<uint>(x);
	float log_2 = (float)(((zi >> 23) & 255u) - 128u);
	zi &= ~(255u << 23);
	zi += (127u << 23);
	float zf = as_type<float>(zi);
	float t1 = fma(zf, -0.34484843f, 2.02466578f);
	float t2 = fma(t1, zf, -0.67487759f);
	return t2 + log_2;
}

/* Bit-exact comput_sc matching lchain.c:113-138 + Apple Clang -O2 FMA contraction */
static inline int comput_sc_metal(
	Mm128 ai, Mm128 aj,
	int max_dist_x, int max_dist_y, int bw,
	float chn_pen_gap, float chn_pen_skip,
	int is_cdna, int n_seg)
{
	int dq = (int)ai.y - (int)aj.y;
	if (dq <= 0 || dq > max_dist_x) return K_INT32_MIN;

	int sidi = (int)((ai.y & MM_SEED_SEG_MASK) >> MM_SEED_SEG_SHIFT);
	int sidj = (int)((aj.y & MM_SEED_SEG_MASK) >> MM_SEED_SEG_SHIFT);
	int dr = (int)(ai.x - aj.x);
	if (sidi == sidj && (dr == 0 || dq > max_dist_y)) return K_INT32_MIN;

	int dd = dr > dq ? (dr - dq) : (dq - dr);
	if (sidi == sidj && dd > bw) return K_INT32_MIN;
	if (n_seg > 1 && !is_cdna && sidi == sidj && dr > max_dist_y) return K_INT32_MIN;

	int dg = dr < dq ? dr : dq;
	int q_span = (int)((aj.y >> 32) & 0xffULL);
	int sc = q_span < dg ? q_span : dg;
	if (dd != 0 || dg > q_span) {
		float lin_pen = fma(chn_pen_gap, (float)dd, chn_pen_skip * (float)dg);
		float log_pen = dd >= 1 ? mg_log2_metal((float)(dd + 1)) : 0.0f;
		if (is_cdna || sidi != sidj) {
			if (sidi != sidj && dr == 0) ++sc;
			else if (dr > dq || sidi != sidj) sc -= (int)(lin_pen < log_pen ? lin_pen : log_pen);
			else sc -= (int)fma(log_pen, 0.5f, lin_pen);
		} else {
			sc -= (int)fma(log_pen, 0.5f, lin_pen);
		}
	}
	return sc;
}

/*
 * One 32-thread SIMD-group per chaining task.
 * Dispatch with:
 *   threadsPerThreadgroup = MTLSizeMake(32, 1, 1) (or 128 = 4 simdgroups/TG)
 *   threadgroupsPerGrid   = ceil(n_tasks / simdgroups_per_tg)
 */
kernel void mg_lchain_dp_batched_metal(
	device const LchainTask *tasks   [[buffer(0)]],
	device const Mm128      *a_all   [[buffer(1)]],
	device int              *f_all   [[buffer(2)]],
	device int              *p_all   [[buffer(3)]],
	device int              *v_all   [[buffer(4)]],
	constant uint           &n_tasks [[buffer(5)]],
	uint tg_id                       [[threadgroup_position_in_grid]],
	uint sg_id                       [[simdgroup_index_in_threadgroup]],
	uint sg_cnt                      [[simdgroups_per_threadgroup]],
	uint lane                        [[thread_index_in_simdgroup]])
{
	uint task_idx = tg_id * sg_cnt + sg_id;
	if (task_idx >= n_tasks) return;

	LchainTask tk = tasks[task_idx];
	int n = (int)tk.n;
	if (n <= 0) return;

	device const Mm128 *a = a_all + tk.offset;
	device int *f = f_all + tk.offset;
	device int *p = p_all + tk.offset;
	device int *v = v_all + tk.offset;

	int max_dist_x = tk.max_dist_x;
	int max_dist_y = tk.max_dist_y;
	int bw         = tk.bw;
	int max_iter   = tk.max_iter;
	if (max_dist_x < bw) max_dist_x = bw;
	if (max_dist_y < bw && !tk.is_cdna) max_dist_y = bw;

	int st = 0;
	int max_ii = -1;

	for (int i = 0; i < n; ++i) {
		Mm128 ai = a[i];
		int init_sc = (int)((ai.y >> 32) & 0xffULL);

		/* Lane 0 advances sliding window `st` and broadcasts to all 32 lanes */
		if (lane == 0) {
			while (st < i && ((a[i].x >> 32) != (a[st].x >> 32) ||
			                  a[i].x > a[st].x + (ulong)(long)max_dist_x)) {
				++st;
			}
			if (i - st > max_iter) st = i - max_iter;
		}
		int cur_st = simd_broadcast_first(st);

		/* 32-lane strided backward scan: j = (i - 1) - lane, -32, ... >= cur_st */
		ulong best = pack_key(init_sc, -1);
		for (int j = (i - 1) - (int)lane; j >= cur_st; j -= 32) {
			int sc = comput_sc_metal(ai, a[j], max_dist_x, max_dist_y, bw,
			                         tk.chn_pen_gap, tk.chn_pen_skip, tk.is_cdna, tk.n_seg);
			if (sc != K_INT32_MIN) {
				ulong cand = pack_key(sc + f[j], j);
				if (cand > best) best = cand;
			}
		}

		/* 5-stage SIMD-group tree reduction (bit-exact per WarpArgmaxEquiv.lean) */
		ulong red = simd_max_u64(best);

		/* Check if max_ii needs recomputation (broadcast from lane 0) */
		int need_recomp = 0;
		if (lane == 0) {
			if (max_ii < 0 || a[i].x - a[max_ii].x > (ulong)(long)max_dist_x)
				need_recomp = 1;
		}
		need_recomp = simd_broadcast_first(need_recomp);

		if (need_recomp) {
			/* Recompute max_ii = argmax_{j in [cur_st .. i-1]} f[j] (largest j wins on tie) */
			ulong m_best = pack_key(K_INT32_MIN, -1);
			for (int j = (i - 1) - (int)lane; j >= cur_st; j -= 32) {
				ulong cand = pack_key(f[j], j);
				if (cand > m_best) m_best = cand;
			}
			ulong m_red = simd_max_u64(m_best);
			if (lane == 0) {
				max_ii = unpack_idx(m_red);
			}
		}

		if (lane == 0) {
			int max_f = unpack_score(red);
			int max_j = unpack_idx(red);
			int end_j = cur_st - 1;

			if (max_ii >= 0 && max_ii < end_j) {
				int tmp = comput_sc_metal(ai, a[max_ii], max_dist_x, max_dist_y, bw,
				                          tk.chn_pen_gap, tk.chn_pen_skip, tk.is_cdna, tk.n_seg);
				if (tmp != K_INT32_MIN && max_f < tmp + f[max_ii]) {
					max_f = tmp + f[max_ii];
					max_j = max_ii;
				}
			}

			f[i] = max_f;
			p[i] = max_j;
			v[i] = (max_j >= 0 && v[max_j] > max_f) ? v[max_j] : max_f;
			if (max_ii < 0 || (a[i].x - a[max_ii].x <= (ulong)(long)max_dist_x && f[max_ii] < f[i])) {
				max_ii = i;
			}
		}

		/* Ensure lane 0's store to f[i] is visible to all 32 lanes on iteration i+1 */
		simdgroup_barrier(mem_flags::mem_device);
	}
}
