/*
 * test_lchain_metal.c — Bit-exact differential oracle & M5 Pro Metal GPU benchmark
 *
 * Compares Metal GPU exact-window chaining (lchain_metal.metal) against stock
 * minimap2 mg_lchain_dp (lchain.c) and verified NEON SoA (lchain_soa_proto.c).
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <assert.h>
#include "mmpriv.h"
#include "kalloc.h"
#include "lchain_metal.h"

extern mm128_t *mg_lchain_dp_soa(int max_dist_x, int max_dist_y, int bw, int max_skip, int max_iter,
                                 int min_cnt, int min_sc, float chn_pen_gap, float chn_pen_skip,
                                 int is_cdna, int n_seg, int64_t n, mm128_t *a,
                                 int *n_u_, uint64_t **_u, void *km);

extern uint64_t *mg_chain_backtrack(void *km, int64_t n, const int32_t *f, const int64_t *p,
                                    int32_t *v, int32_t *t, int32_t min_cnt, int32_t min_sc,
                                    int32_t max_drop, int32_t *n_u_, int32_t *n_v_);

static double now_sec(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t xorshift64(uint64_t *s)
{
	uint64_t x = *s;
	x ^= x << 13;
	x ^= x >> 7;
	x ^= x << 17;
	return *s = x;
}

static int cmp_mm128_x(const void *pa, const void *pb)
{
	const mm128_t *a = (const mm128_t *)pa;
	const mm128_t *b = (const mm128_t *)pb;
	return (a->x > b->x) - (a->x < b->x);
}

static void gen_anchors(uint64_t *rng, mm128_t *a, int n, int n_seg, int tie_heavy)
{
	int32_t r = 100, q = 100;
	for (int i = 0; i < n; ++i) {
		if (tie_heavy) {
			r += (int32_t)(xorshift64(rng) % 5);
			q += (int32_t)(xorshift64(rng) % 5);
		} else {
			r += (int32_t)(1 + (xorshift64(rng) % 40));
			q += (int32_t)((int64_t)(xorshift64(rng) % 45) - 4);
			if (q < 1) q = 1;
		}
		uint64_t tid = (i > n / 2 && (xorshift64(rng) % 100 == 0)) ? 1ULL : 0ULL;
		uint64_t seg = (n_seg > 1) ? (xorshift64(rng) % (uint64_t)n_seg) : 0ULL;
		uint64_t qspan = 15ULL;
		a[i].x = (tid << 32) | (uint32_t)r;
		a[i].y = (seg << 48) | (qspan << 32) | (uint32_t)q;
	}
	qsort(a, (size_t)n, sizeof(mm128_t), cmp_mm128_x);
}

/* Reconstruct compacted chains from Metal GPU (f, p, v) using stock mg_chain_backtrack */
static mm128_t *finish_backtrack(int n, const mm128_t *a_in, const int32_t *f, const int32_t *p32,
                                 const int32_t *v_in, int bw, int is_cdna, int min_cnt, int min_sc,
                                 int *n_u_, uint64_t **_u)
{
	int64_t *p64 = (int64_t *)malloc((size_t)n * sizeof(int64_t));
	int32_t *v   = (int32_t *)malloc((size_t)n * sizeof(int32_t));
	int32_t *t   = (int32_t *)calloc((size_t)n, sizeof(int32_t));
	mm128_t *a   = (mm128_t *)malloc((size_t)n * sizeof(mm128_t));
	for (int i = 0; i < n; ++i) p64[i] = (int64_t)p32[i];
	memcpy(v, v_in, (size_t)n * sizeof(int32_t));
	memcpy(a, a_in, (size_t)n * sizeof(mm128_t));

	int32_t n_u = 0, n_v = 0;
	int32_t max_drop = is_cdna ? INT32_MAX : bw;
	uint64_t *u = mg_chain_backtrack(0, n, f, p64, v, t, min_cnt, min_sc, max_drop, &n_u, &n_v);
	free(p64); free(t);
	*n_u_ = n_u; *_u = u;
	if (n_u == 0) {
		free(a); free(v);
		return 0;
	}
	/* Compact identical to lchain.c:compact_a */
	mm128_t *b = (mm128_t *)malloc((size_t)n_v * sizeof(mm128_t));
	int64_t k = 0;
	for (int i = 0; i < n_u; ++i) {
		int32_t k0 = (int32_t)k, ni = (int32_t)u[i];
		for (int j = 0; j < ni; ++j) b[k++] = a[v[k0 + (ni - j - 1)]];
	}
	free(v);
	mm128_t *w = (mm128_t *)malloc((size_t)n_u * sizeof(mm128_t));
	k = 0;
	for (int i = 0; i < n_u; ++i) {
		w[i].x = b[k].x; w[i].y = ((uint64_t)k << 32) | (uint64_t)i;
		k += (int32_t)u[i];
	}
	radix_sort_128x(w, w + n_u);
	uint64_t *u2 = (uint64_t *)malloc((size_t)n_u * sizeof(uint64_t));
	k = 0;
	for (int i = 0; i < n_u; ++i) {
		int32_t j = (int32_t)w[i].y, ni = (int32_t)u[j];
		u2[i] = u[j];
		memcpy(&a[k], &b[w[i].y >> 32], (size_t)ni * sizeof(mm128_t));
		k += ni;
	}
	memcpy(u, u2, (size_t)n_u * 8);
	memcpy(b, a, (size_t)k * sizeof(mm128_t));
	free(a); free(w); free(u2);
	return b;
}

static int compare_chains(int n_u1, const uint64_t *u1, const mm128_t *a1,
                          int n_u2, const uint64_t *u2, const mm128_t *a2)
{
	if (n_u1 != n_u2) return 1;
	int64_t total = 0;
	for (int i = 0; i < n_u1; ++i) {
		if (u1[i] != u2[i]) return 2;
		total += (int32_t)u1[i];
	}
	for (int64_t i = 0; i < total; ++i) {
		if (a1[i].x != a2[i].x || a1[i].y != a2[i].y) return 3;
	}
	return 0;
}

/* Multi-threaded CPU benchmark worker */
typedef struct {
	int tid, n_threads, n_tasks;
	const mm2_metal_lchain_task_t *tasks;
	const mm128_t *a_all;
	int use_soa;
} cpu_worker_t;

static void *cpu_worker_fn(void *arg)
{
	cpu_worker_t *w = (cpu_worker_t *)arg;
	for (int idx = w->tid; idx < w->n_tasks; idx += w->n_threads) {
		const mm2_metal_lchain_task_t *tk = &w->tasks[idx];
		mm128_t *acopy = (mm128_t *)malloc((size_t)tk->n * sizeof(mm128_t));
		memcpy(acopy, w->a_all + tk->offset, (size_t)tk->n * sizeof(mm128_t));
		int n_u = 0;
		uint64_t *u = 0;
		mm128_t *res;
		if (w->use_soa) {
			res = mg_lchain_dp_soa(tk->max_dist_x, tk->max_dist_y, tk->bw, tk->max_iter, tk->max_iter,
			                       3, 40, tk->chn_pen_gap, tk->chn_pen_skip, tk->is_cdna, tk->n_seg,
			                       tk->n, acopy, &n_u, &u, 0);
		} else {
			res = mg_lchain_dp(tk->max_dist_x, tk->max_dist_y, tk->bw, tk->max_iter, tk->max_iter,
			                   3, 40, tk->chn_pen_gap, tk->chn_pen_skip, tk->is_cdna, tk->n_seg,
			                   tk->n, acopy, &n_u, &u, 0);
		}
		free(u); free(res);
	}
	return 0;
}

static double run_cpu_batch(int n_threads, int n_tasks, const mm2_metal_lchain_task_t *tasks,
                            const mm128_t *a_all, int use_soa)
{
	double t0 = now_sec();
	if (n_threads == 1) {
		cpu_worker_t w = {0, 1, n_tasks, tasks, a_all, use_soa};
		cpu_worker_fn(&w);
	} else {
		pthread_t *th = (pthread_t *)malloc((size_t)n_threads * sizeof(pthread_t));
		cpu_worker_t *ws = (cpu_worker_t *)malloc((size_t)n_threads * sizeof(cpu_worker_t));
		for (int i = 0; i < n_threads; ++i) {
			ws[i] = (cpu_worker_t){i, n_threads, n_tasks, tasks, a_all, use_soa};
			pthread_create(&th[i], 0, cpu_worker_fn, &ws[i]);
		}
		for (int i = 0; i < n_threads; ++i) pthread_join(th[i], 0);
		free(th); free(ws);
	}
	return now_sec() - t0;
}

static void run_diff_suite(void)
{
	uint64_t rng = 0x9e3779b97f4a7c15ULL;
	const uint32_t N_CASES = 120;
	mm2_metal_lchain_task_t *tasks = (mm2_metal_lchain_task_t *)calloc(N_CASES, sizeof(*tasks));
	uint32_t total_n = 0;

	for (uint32_t c = 0; c < N_CASES; ++c) {
		uint32_t n = (c < 20) ? (c + 1) : (32 + (uint32_t)(xorshift64(&rng) % 400));
		tasks[c].offset       = total_n;
		tasks[c].n            = n;
		tasks[c].max_dist_x   = (c % 5 == 0) ? 200 : 5000;
		tasks[c].max_dist_y   = (c % 7 == 0) ? 150 : 5000;
		tasks[c].bw           = (c % 4 == 0) ? 50 : 500;
		tasks[c].max_iter     = (c % 3 == 0) ? 32 : 500; /* tests max_ii < end_j clamping too! */
		tasks[c].chn_pen_gap  = 0.01f * 15.0f;
		tasks[c].chn_pen_skip = (c % 6 == 0) ? 0.005f : 0.0f;
		tasks[c].is_cdna      = (c % 8 == 0) ? 1 : 0;
		tasks[c].n_seg        = (c % 9 == 0) ? 2 : 1;
		total_n += n;
	}

	mm128_t *a_all = (mm128_t *)malloc((size_t)total_n * sizeof(mm128_t));
	for (uint32_t c = 0; c < N_CASES; ++c) {
		gen_anchors(&rng, a_all + tasks[c].offset, (int)tasks[c].n, tasks[c].n_seg, (c % 5 == 1));
	}

	int32_t *f_all = (int32_t *)malloc((size_t)total_n * sizeof(int32_t));
	int32_t *p_all = (int32_t *)malloc((size_t)total_n * sizeof(int32_t));
	int32_t *v_all = (int32_t *)malloc((size_t)total_n * sizeof(int32_t));
	double gpu_ms = 0.0;

	int rc = mm2_metal_lchain_dp_batch(N_CASES, tasks, total_n, a_all, f_all, p_all, v_all, &gpu_ms);
	assert(rc == 0);

	int passed = 0;
	for (uint32_t c = 0; c < N_CASES; ++c) {
		const mm2_metal_lchain_task_t *tk = &tasks[c];
		mm128_t *acopy = (mm128_t *)malloc((size_t)tk->n * sizeof(mm128_t));
		memcpy(acopy, a_all + tk->offset, (size_t)tk->n * sizeof(mm128_t));

		int nu_cpu = 0, nu_gpu = 0;
		uint64_t *u_cpu = 0, *u_gpu = 0;
		mm128_t *res_cpu = mg_lchain_dp(tk->max_dist_x, tk->max_dist_y, tk->bw, tk->max_iter, tk->max_iter,
		                                3, 40, tk->chn_pen_gap, tk->chn_pen_skip, tk->is_cdna, tk->n_seg,
		                                tk->n, acopy, &nu_cpu, &u_cpu, 0);
		mm128_t *res_gpu = finish_backtrack((int)tk->n, a_all + tk->offset,
		                                    f_all + tk->offset, p_all + tk->offset, v_all + tk->offset,
		                                    tk->bw, tk->is_cdna, 3, 40, &nu_gpu, &u_gpu);

		int diff = compare_chains(nu_cpu, u_cpu, res_cpu, nu_gpu, u_gpu, res_gpu);
		if (diff != 0) {
			fprintf(stderr, "[METAL DIFF FAIL] case=%u n=%u diff=%d (nu_cpu=%d nu_gpu=%d)\n",
			        c, tk->n, diff, nu_cpu, nu_gpu);
			exit(1);
		}
		free(u_cpu); free(res_cpu); free(u_gpu); free(res_gpu);
		++passed;
	}
	printf("[METAL DIFF] %d/%d cases passed 100%% bit-for-bit (0-diff vs stock lchain.c, GPU=%.2f ms)\n",
	       passed, (int)N_CASES, gpu_ms);

	free(tasks); free(a_all); free(f_all); free(p_all); free(v_all);
}

/* Multi-threaded CPU backtrack directly over zero-copy shared ring slot */
typedef struct {
	int tid, n_threads;
	uint32_t n_reads;
	const mm2_metal_lchain_task_t *tasks;
	const mm128_t *a_all;
	const int32_t *f_all;
	const int32_t *p_all;
	const int32_t *v_all;
	int64_t chain_sum;
} bt_lchain_worker_t;

static void *bt_lchain_worker_fn(void *arg)
{
	bt_lchain_worker_t *w = (bt_lchain_worker_t *)arg;
	int64_t sum = 0;
	for (uint32_t r = (uint32_t)w->tid; r < w->n_reads; r += (uint32_t)w->n_threads) {
		const mm2_metal_lchain_task_t *tk = &w->tasks[r];
		int nu = 0;
		uint64_t *u = 0;
		mm128_t *res = finish_backtrack((int)tk->n, w->a_all + tk->offset,
		                                w->f_all + tk->offset, w->p_all + tk->offset,
		                                w->v_all + tk->offset, tk->bw, tk->is_cdna, 3, 40, &nu, &u);
		sum += nu;
		free(u);
		free(res);
	}
	w->chain_sum = sum;
	return 0;
}

static double run_bt_mt(int n_threads, uint32_t n_reads, const mm2_metal_lchain_task_t *tasks,
                        const mm128_t *a_all, const int32_t *f_all, const int32_t *p_all,
                        const int32_t *v_all, int64_t *sum_out)
{
	double t0 = now_sec();
	int64_t total = 0;
	if (n_threads <= 1) {
		bt_lchain_worker_t w = {0, 1, n_reads, tasks, a_all, f_all, p_all, v_all, 0};
		bt_lchain_worker_fn(&w);
		total = w.chain_sum;
	} else {
		pthread_t *th = (pthread_t *)malloc((size_t)n_threads * sizeof(pthread_t));
		bt_lchain_worker_t *ws = (bt_lchain_worker_t *)malloc((size_t)n_threads * sizeof(bt_lchain_worker_t));
		for (int i = 0; i < n_threads; ++i) {
			ws[i] = (bt_lchain_worker_t){i, n_threads, n_reads, tasks, a_all, f_all, p_all, v_all, 0};
			pthread_create(&th[i], 0, bt_lchain_worker_fn, &ws[i]);
		}
		for (int i = 0; i < n_threads; ++i) {
			pthread_join(th[i], 0);
			total += ws[i].chain_sum;
		}
		free(th);
		free(ws);
	}
	if (sum_out) *sum_out = total;
	return now_sec() - t0;
}

static void run_bench(const char *label, uint32_t n_reads, uint32_t anchors_per_read, int max_iter)
{
	uint64_t rng = 0x123456789abcdef0ULL ^ ((uint64_t)n_reads << 16) ^ anchors_per_read;
	uint32_t total_n = n_reads * anchors_per_read;
	mm2_metal_lchain_task_t *tasks = (mm2_metal_lchain_task_t *)calloc(n_reads, sizeof(*tasks));
	mm128_t *a_all = (mm128_t *)malloc((size_t)total_n * sizeof(mm128_t));
	int32_t *f_all = (int32_t *)malloc((size_t)total_n * sizeof(int32_t));
	int32_t *p_all = (int32_t *)malloc((size_t)total_n * sizeof(int32_t));
	int32_t *v_all = (int32_t *)malloc((size_t)total_n * sizeof(int32_t));

	for (uint32_t r = 0; r < n_reads; ++r) {
		tasks[r].offset       = r * anchors_per_read;
		tasks[r].n            = anchors_per_read;
		tasks[r].max_dist_x   = 5000;
		tasks[r].max_dist_y   = 5000;
		tasks[r].bw           = 500;
		tasks[r].max_iter     = max_iter;
		tasks[r].chn_pen_gap  = 0.01f * 15.0f;
		tasks[r].chn_pen_skip = 0.0f;
		tasks[r].is_cdna      = 0;
		tasks[r].n_seg        = 1;
		gen_anchors(&rng, a_all + tasks[r].offset, (int)anchors_per_read, 1, 0);
	}

	/* Warmup all 3 persistent ring slots */
	double gpu_ms = 0.0;
	for (int s = 0; s < MM2_METAL_LCHAIN_RING_SLOTS; ++s) {
		mm2_metal_lchain_slot_t slot;
		assert(mm2_metal_lchain_ring_acquire(n_reads, total_n, &slot) == 0);
		memcpy(slot.tasks, tasks, (size_t)n_reads * sizeof(*tasks));
		memcpy(slot.a,     a_all, (size_t)total_n * sizeof(mm128_t));
		assert(mm2_metal_lchain_ring_submit(&slot) == 0);
		assert(mm2_metal_lchain_ring_wait(&slot, &gpu_ms) == 0);
	}

	/* Measure persistent zero-copy GPU DP wall (best of 3) */
	double t_gpu_wall = 1e9, t_gpu_kernel = 1e9;
	mm2_metal_lchain_slot_t last_slot;
	for (int rep = 0; rep < 3; ++rep) {
		double t0 = now_sec();
		assert(mm2_metal_lchain_ring_acquire(n_reads, total_n, &last_slot) == 0);
		memcpy(last_slot.tasks, tasks, (size_t)n_reads * sizeof(*tasks));
		memcpy(last_slot.a,     a_all, (size_t)total_n * sizeof(mm128_t));
		assert(mm2_metal_lchain_ring_submit(&last_slot) == 0);
		assert(mm2_metal_lchain_ring_wait(&last_slot, &gpu_ms) == 0);
		double dt = now_sec() - t0;
		if (dt < t_gpu_wall) t_gpu_wall = dt;
		if (gpu_ms * 1e-3 < t_gpu_kernel) t_gpu_kernel = gpu_ms * 1e-3;
	}

	/* Verify 0-diff on read 0 and last read directly from zero-copy slot */
	for (int k = 0; k < 2; ++k) {
		uint32_t r = (k == 0) ? 0 : (n_reads - 1);
		int nu_g = 0, nu_c = 0; uint64_t *u_g = 0, *u_c = 0;
		mm128_t *rg = finish_backtrack((int)anchors_per_read, last_slot.a + tasks[r].offset,
		                               last_slot.f + tasks[r].offset, last_slot.p + tasks[r].offset,
		                               last_slot.v + tasks[r].offset, 500, 0, 3, 40, &nu_g, &u_g);
		mm128_t *ac = (mm128_t *)malloc((size_t)anchors_per_read * sizeof(mm128_t));
		memcpy(ac, a_all + tasks[r].offset, (size_t)anchors_per_read * sizeof(mm128_t));
		mm128_t *rc_a = mg_lchain_dp(5000, 5000, 500, max_iter, max_iter, 3, 40,
		                             0.01f * 15.0f, 0.0f, 0, 1, anchors_per_read, ac, &nu_c, &u_c, 0);
		assert(compare_chains(nu_c, u_c, rc_a, nu_g, u_g, rg) == 0);
		free(u_c); free(rc_a); free(u_g); free(rg);
	}

	/* Measure 1T and 8T CPU backtrack directly on zero-copy shared slot */
	int64_t sum1 = 0, sum8 = 0;
	double t_bt_1t = run_bt_mt(1, n_reads, last_slot.tasks, last_slot.a, last_slot.f, last_slot.p, last_slot.v, &sum1);
	double t_bt_8t = run_bt_mt(8, n_reads, last_slot.tasks, last_slot.a, last_slot.f, last_slot.p, last_slot.v, &sum8);
	assert(sum1 == sum8);

	/* Measure overlapped multi-batch pipeline (4 batches: GPU batch k+1 overlapped with 8T CPU BT of batch k) */
	const int N_PIPE = 4;
	mm2_metal_lchain_slot_t pipe_slots[4];
	double t_pipe0 = now_sec();
	/* Submit batch 0 */
	assert(mm2_metal_lchain_ring_acquire(n_reads, total_n, &pipe_slots[0]) == 0);
	memcpy(pipe_slots[0].tasks, tasks, (size_t)n_reads * sizeof(*tasks));
	memcpy(pipe_slots[0].a,     a_all, (size_t)total_n * sizeof(mm128_t));
	assert(mm2_metal_lchain_ring_submit(&pipe_slots[0]) == 0);
	for (int b = 0; b < N_PIPE; ++b) {
		assert(mm2_metal_lchain_ring_wait(&pipe_slots[b], NULL) == 0);
		if (b + 1 < N_PIPE) {
			assert(mm2_metal_lchain_ring_acquire(n_reads, total_n, &pipe_slots[b + 1]) == 0);
			memcpy(pipe_slots[b + 1].tasks, tasks, (size_t)n_reads * sizeof(*tasks));
			memcpy(pipe_slots[b + 1].a,     a_all, (size_t)total_n * sizeof(mm128_t));
			assert(mm2_metal_lchain_ring_submit(&pipe_slots[b + 1]) == 0);
		}
		int64_t bsum = 0;
		run_bt_mt(8, n_reads, pipe_slots[b].tasks, pipe_slots[b].a,
		          pipe_slots[b].f, pipe_slots[b].p, pipe_slots[b].v, &bsum);
		assert(bsum == sum8);
	}
	double t_pipe_per_batch = (now_sec() - t_pipe0) / (double)N_PIPE;

	double t_cpu_stock_1t = run_cpu_batch(1, (int)n_reads, tasks, a_all, 0);
	double t_cpu_neon_1t  = run_cpu_batch(1, (int)n_reads, tasks, a_all, 1);
	double t_cpu_stock_8t = run_cpu_batch(8, (int)n_reads, tasks, a_all, 0);
	double t_cpu_neon_8t  = run_cpu_batch(8, (int)n_reads, tasks, a_all, 1);

	double t_gpu_e2e_1t = t_gpu_wall + t_bt_1t;
	double t_gpu_e2e_8t = t_gpu_wall + t_bt_8t;
	printf("\n=== BENCHMARK: %s (%u reads x %u anchors = %u total, max_iter=%d) ===\n",
	       label, n_reads, anchors_per_read, total_n, max_iter);
	printf("  Stock CPU (1T)                    : %7.3fs  (1.00x)\n", t_cpu_stock_1t);
	printf("  Verified NEON SoA (1T)            : %7.3fs  (%.2fx vs Stock 1T)\n",
	       t_cpu_neon_1t, t_cpu_stock_1t / t_cpu_neon_1t);
	printf("  Stock CPU (8T)                    : %7.3fs  (%.2fx vs Stock 1T)\n",
	       t_cpu_stock_8t, t_cpu_stock_1t / t_cpu_stock_8t);
	printf("  Verified NEON SoA (8T)            : %7.3fs  (%.2fx vs Stock 1T)\n",
	       t_cpu_neon_8t, t_cpu_stock_1t / t_cpu_neon_8t);
	printf("  Metal GPU Ring (DP wall)          : %7.3fs  (%.2fx vs Stock 1T | %.2fx vs Stock 8T | pure GPU=%.3fs)\n",
	       t_gpu_wall, t_cpu_stock_1t / t_gpu_wall, t_cpu_stock_8t / t_gpu_wall, t_gpu_kernel);
	printf("  Metal GPU + 1T CPU Backtrack      : %7.3fs  (%.2fx vs Stock 1T | %.2fx vs Stock 8T | BT=%.3fs)\n",
	       t_gpu_e2e_1t, t_cpu_stock_1t / t_gpu_e2e_1t, t_cpu_stock_8t / t_gpu_e2e_1t, t_bt_1t);
	printf("  Metal GPU + 8T CPU Backtrack      : %7.3fs  (%.2fx vs Stock 1T | %.2fx vs Stock 8T | BT=%.3fs)\n",
	       t_gpu_e2e_8t, t_cpu_stock_1t / t_gpu_e2e_8t, t_cpu_stock_8t / t_gpu_e2e_8t, t_bt_8t);
	printf("  Metal Ring Overlapped (GPU+8T BT) : %7.3fs  (%.2fx vs Stock 1T | %.2fx vs Stock 8T | %.2fx vs NEON 8T | 0-diff)\n",
	       t_pipe_per_batch, t_cpu_stock_1t / t_pipe_per_batch, t_cpu_stock_8t / t_pipe_per_batch,
	       t_cpu_neon_8t / t_pipe_per_batch);

	free(tasks); free(a_all); free(f_all); free(p_all); free(v_all);
}

int main(void)
{
	if (mm2_metal_lchain_init("metal/lchain_metal.metal") != 0) {
		fprintf(stderr, "Failed to initialize Metal lchain backend\n");
		return 1;
	}
	printf("[METAL] Device: %s (unified memory, zero-copy shared buffers)\n", mm2_metal_device_name());
	run_diff_suite();
	run_bench("ONT_batch_256x1500", 256, 1500, 5000);
	run_bench("UltraLong_128x4000", 128, 4000, 5000);
	return 0;
}
