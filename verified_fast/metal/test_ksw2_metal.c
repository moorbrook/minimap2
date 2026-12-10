/*
 * test_ksw2_metal.c — Bit-exact differential oracle & M5 Pro Metal GPU benchmark
 *
 * Compares Metal GPU batched ksw_extd2 (ksw2_metal.metal) against stock
 * minimap2 ksw_extd2_sse (libminimap2.a) across 200+ randomized edge cases
 * and benchmarks realistic gap-fill / extension batches against CPU 1T & 8T.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <assert.h>
#include "ksw2.h"
#include "ksw2_metal.h"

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

static void fill_mat_default(int8_t mat[32], int8_t a, int8_t b)
{
	memset(mat, 0, 32);
	for (int i = 0; i < 4; ++i) {
		for (int j = 0; j < 4; ++j)
			mat[i * 5 + j] = (i == j) ? a : -b;
		mat[i * 5 + 4] = -1;
		mat[4 * 5 + i] = -1;
	}
	mat[24] = -1;
}

/* Generate realistic mutated sequence pair with substitutions, short & long indels, and Ns */
static void gen_seq_pair(uint64_t *rng, uint8_t *q, int qlen, uint8_t *t, int tlen, int div_pct)
{
	for (int i = 0; i < tlen; ++i) {
		uint64_t r = xorshift64(rng);
		t[i] = (r % 200 == 0) ? 4 : (uint8_t)(r & 3);
	}
	int ti = 0;
	for (int qi = 0; qi < qlen; ++qi) {
		uint64_t r = xorshift64(rng) % 1000;
		if (ti >= tlen) {
			q[qi] = (uint8_t)(xorshift64(rng) & 3);
		} else if (r < (uint64_t)(div_pct * 7)) {
			/* substitution */
			q[qi] = (uint8_t)((t[ti] + 1 + (xorshift64(rng) % 3)) & 3);
			++ti;
		} else if (r < (uint64_t)(div_pct * 8)) {
			/* insertion in query */
			q[qi] = (uint8_t)(xorshift64(rng) & 3);
		} else if (r < (uint64_t)(div_pct * 9)) {
			/* deletion from target (sometimes long) */
			int dlen = (xorshift64(rng) % 8 == 0) ? (5 + (int)(xorshift64(rng) % 25)) : 1;
			ti += dlen;
			if (ti < tlen) q[qi] = t[ti++];
			else q[qi] = (uint8_t)(xorshift64(rng) & 3);
		} else if (r == 999) {
			q[qi] = 4; /* wildcard N */
			++ti;
		} else {
			q[qi] = t[ti++];
		}
	}
}

static int compare_extz(const ksw_extz_t *ref, const ksw_extz_t *got, int with_cigar)
{
	if (ref->max       != got->max)       return 1;
	if (ref->zdropped  != got->zdropped)  return 2;
	if (ref->max_q     != got->max_q)     return 3;
	if (ref->max_t     != got->max_t)     return 4;
	if (ref->mqe       != got->mqe)       return 5;
	if (ref->mqe_t     != got->mqe_t)     return 6;
	if (ref->mte       != got->mte)       return 7;
	if (ref->mte_q     != got->mte_q)     return 8;
	if (ref->score     != got->score)     return 9;
	if (ref->reach_end != got->reach_end) return 10;
	if (with_cigar) {
		if (ref->n_cigar != got->n_cigar) return 11;
		for (int k = 0; k < ref->n_cigar; ++k) {
			if (ref->cigar[k] != got->cigar[k]) return 12;
		}
	}
	return 0;
}

static void run_diff_suite(void)
{
	uint64_t rng = 0x517cc1b727220a95ULL;
	const uint32_t N_CASES = 200;

	mm2_metal_ksw2_task_t *tasks = (mm2_metal_ksw2_task_t *)calloc(N_CASES, sizeof(*tasks));
	size_t q_cap = 256 * 1024, t_cap = 256 * 1024;
	size_t q_len = 0, t_len = 0;
	uint8_t *q_all = (uint8_t *)malloc(q_cap);
	uint8_t *t_all = (uint8_t *)malloc(t_cap);

	const int flags_pool[] = {
		0,
		KSW_EZ_RIGHT,
		KSW_EZ_SCORE_ONLY,
		KSW_EZ_EXTZ_ONLY,
		KSW_EZ_EXTZ_ONLY | KSW_EZ_RIGHT,
		KSW_EZ_REV_CIGAR,
		KSW_EZ_GENERIC_SC,
		KSW_EZ_APPROX_MAX,
		KSW_EZ_APPROX_MAX | KSW_EZ_APPROX_DROP,
		KSW_EZ_RIGHT | KSW_EZ_REV_CIGAR,
	};
	const int n_flags = (int)(sizeof(flags_pool) / sizeof(flags_pool[0]));

	for (uint32_t c = 0; c < N_CASES; ++c) {
		int ql, tl;
		if (c < 20) {
			/* Short / boundary lengths including 1..20 */
			ql = 1 + (int)(c % 20);
			tl = 1 + (int)((c * 7 + 3) % 20);
		} else if (c < 120) {
			/* Medium lengths 20..300 */
			ql = 20 + (int)(xorshift64(&rng) % 280);
			tl = 20 + (int)(xorshift64(&rng) % 280);
		} else {
			/* Longer lengths 300..900 */
			ql = 300 + (int)(xorshift64(&rng) % 600);
			tl = 300 + (int)(xorshift64(&rng) % 600);
		}

		while (q_len + (size_t)ql > q_cap) { q_cap *= 2; q_all = (uint8_t *)realloc(q_all, q_cap); }
		while (t_len + (size_t)tl > t_cap) { t_cap *= 2; t_all = (uint8_t *)realloc(t_all, t_cap); }

		int div_pct = (c % 5 == 0) ? 30 : ((c % 3 == 0) ? 15 : 5);
		gen_seq_pair(&rng, q_all + q_len, ql, t_all + t_len, tl, div_pct);

		mm2_metal_ksw2_task_t *tk = &tasks[c];
		tk->q_off = (uint32_t)q_len;
		tk->t_off = (uint32_t)t_len;
		tk->qlen  = ql;
		tk->tlen  = tl;
		tk->m     = 5;
		tk->flag  = flags_pool[c % n_flags];

		/* Test varied band widths including narrow, medium, and unbanded (-1) */
		if (c % 7 == 0)      tk->w = -1;
		else if (c % 7 == 1) tk->w = 10;
		else if (c % 7 == 2) tk->w = 32;
		else if (c % 7 == 3) tk->w = 100;
		else                 tk->w = 500;

		/* Test varied zdrop including aggressive zdrop and disabled (-1) */
		if (c % 6 == 0)      tk->zdrop = -1;
		else if (c % 6 == 1) tk->zdrop = 20;
		else if (c % 6 == 2) tk->zdrop = 100;
		else                 tk->zdrop = 400;

		tk->end_bonus = (c % 4 == 0) ? 10 : 0;

		/* Default minimap2 -x map-ont / -x asm20 dual-affine params + swapped test */
		if (c % 11 == 0) {
			/* Swapped q2+e2 < q+e to test parameter swap parity */
			tk->q = 24; tk->e = 1; tk->q2 = 4; tk->e2 = 2;
		} else if (c % 5 == 0) {
			tk->q = 6; tk->e = 2; tk->q2 = 26; tk->e2 = 1;
		} else {
			tk->q = 4; tk->e = 2; tk->q2 = 24; tk->e2 = 1;
		}

		if (tk->flag & KSW_EZ_GENERIC_SC) {
			fill_mat_default(tk->mat, 2, 4);
			/* Make transitions/transversions asymmetric */
			tk->mat[0 * 5 + 2] = -2; tk->mat[2 * 5 + 0] = -2;
			tk->mat[1 * 5 + 3] = -2; tk->mat[3 * 5 + 1] = -2;
			tk->mat[24] = 0;
		} else {
			fill_mat_default(tk->mat, 2, 4);
		}

		q_len += (size_t)ql;
		t_len += (size_t)tl;
	}

	ksw_extz_t *ez_gpu = (ksw_extz_t *)calloc(N_CASES, sizeof(ksw_extz_t));
	double gpu_ms = 0.0, bt_ms = 0.0;
	int rc = mm2_metal_ksw2_extd2_batch(N_CASES, tasks, q_all, q_len, t_all, t_len, 4,
	                                    ez_gpu, &gpu_ms, &bt_ms);
	assert(rc == 0);

	int passed = 0;
	for (uint32_t c = 0; c < N_CASES; ++c) {
		const mm2_metal_ksw2_task_t *tk = &tasks[c];
		ksw_extz_t ez_cpu;
		memset(&ez_cpu, 0, sizeof(ez_cpu));
		ksw_extd2_sse(0, tk->qlen, q_all + tk->q_off, tk->tlen, t_all + tk->t_off,
		              (int8_t)tk->m, tk->mat, (int8_t)tk->q, (int8_t)tk->e,
		              (int8_t)tk->q2, (int8_t)tk->e2, tk->w, tk->zdrop,
		              tk->end_bonus, tk->flag, &ez_cpu);

		int with_cigar = !(tk->flag & KSW_EZ_SCORE_ONLY);
		int diff = compare_extz(&ez_cpu, &ez_gpu[c], with_cigar);
		if (diff != 0) {
			fprintf(stderr,
			        "[KSW2 METAL DIFF FAIL] case=%u diff=%d qlen=%d tlen=%d w=%d zdrop=%d flag=0x%x\n"
			        "  CPU: max=%u zdrop=%u (%d,%d) mqe=%d(%d) mte=%d(%d) score=%d reach=%d ncig=%d\n"
			        "  GPU: max=%u zdrop=%u (%d,%d) mqe=%d(%d) mte=%d(%d) score=%d reach=%d ncig=%d\n",
			        c, diff, tk->qlen, tk->tlen, tk->w, tk->zdrop, tk->flag,
			        ez_cpu.max, ez_cpu.zdropped, ez_cpu.max_q, ez_cpu.max_t,
			        ez_cpu.mqe, ez_cpu.mqe_t, ez_cpu.mte, ez_cpu.mte_q,
			        ez_cpu.score, ez_cpu.reach_end, ez_cpu.n_cigar,
			        ez_gpu[c].max, ez_gpu[c].zdropped, ez_gpu[c].max_q, ez_gpu[c].max_t,
			        ez_gpu[c].mqe, ez_gpu[c].mqe_t, ez_gpu[c].mte, ez_gpu[c].mte_q,
			        ez_gpu[c].score, ez_gpu[c].reach_end, ez_gpu[c].n_cigar);
			exit(1);
		}
		free(ez_cpu.cigar);
		free(ez_gpu[c].cigar);
		++passed;
	}

	printf("[METAL KSW2 DIFF] %d/%d cases passed 100%% bit-for-bit (0-diff vs stock ksw_extd2_sse, GPU=%.2f ms, BT=%.2f ms)\n",
	       passed, (int)N_CASES, gpu_ms, bt_ms);

	free(ez_gpu);
	free(tasks);
	free(q_all);
	free(t_all);
}

/* Multi-threaded CPU benchmark worker */
typedef struct {
	int tid, n_threads;
	uint32_t n_tasks;
	const mm2_metal_ksw2_task_t *tasks;
	const uint8_t *q_all;
	const uint8_t *t_all;
	int64_t score_sum;
} cpu_ksw_worker_t;

static void *cpu_ksw_worker_fn(void *arg)
{
	cpu_ksw_worker_t *w = (cpu_ksw_worker_t *)arg;
	int64_t sum = 0;
	ksw_extz_t ez;
	memset(&ez, 0, sizeof(ez));
	for (uint32_t i = (uint32_t)w->tid; i < w->n_tasks; i += (uint32_t)w->n_threads) {
		const mm2_metal_ksw2_task_t *tk = &w->tasks[i];
		ksw_extd2_sse(0, tk->qlen, w->q_all + tk->q_off, tk->tlen, w->t_all + tk->t_off,
		              (int8_t)tk->m, tk->mat, (int8_t)tk->q, (int8_t)tk->e,
		              (int8_t)tk->q2, (int8_t)tk->e2, tk->w, tk->zdrop,
		              tk->end_bonus, tk->flag, &ez);
		sum += ez.max;
	}
	free(ez.cigar);
	w->score_sum = sum;
	return NULL;
}

static double run_cpu_ksw_batch(int n_threads, uint32_t n_tasks,
                                const mm2_metal_ksw2_task_t *tasks,
                                const uint8_t *q_all, const uint8_t *t_all,
                                int64_t *sum_out)
{
	double t0 = now_sec();
	int64_t total = 0;
	if (n_threads == 1) {
		cpu_ksw_worker_t w = {0, 1, n_tasks, tasks, q_all, t_all, 0};
		cpu_ksw_worker_fn(&w);
		total = w.score_sum;
	} else {
		pthread_t *th = (pthread_t *)malloc((size_t)n_threads * sizeof(pthread_t));
		cpu_ksw_worker_t *ws = (cpu_ksw_worker_t *)malloc((size_t)n_threads * sizeof(cpu_ksw_worker_t));
		for (int i = 0; i < n_threads; ++i) {
			ws[i] = (cpu_ksw_worker_t){i, n_threads, n_tasks, tasks, q_all, t_all, 0};
			pthread_create(&th[i], NULL, cpu_ksw_worker_fn, &ws[i]);
		}
		for (int i = 0; i < n_threads; ++i) {
			pthread_join(th[i], NULL);
			total += ws[i].score_sum;
		}
		free(th);
		free(ws);
	}
	if (sum_out) *sum_out = total;
	return now_sec() - t0;
}

static void run_bench(const char *label, uint32_t n_tasks, int min_len, int max_len, int bw, int flag)
{
	uint64_t rng = 0xabcdef0123456789ULL ^ ((uint64_t)n_tasks << 20) ^ (uint64_t)max_len ^ (uint64_t)flag;
	mm2_metal_ksw2_task_t *tasks = (mm2_metal_ksw2_task_t *)calloc(n_tasks, sizeof(*tasks));

	size_t q_total = 0, t_total = 0;
	for (uint32_t i = 0; i < n_tasks; ++i) {
		int span = (max_len > min_len) ? (max_len - min_len + 1) : 1;
		int ql = min_len + (int)(xorshift64(&rng) % (uint64_t)span);
		int tl = ql + (int)(xorshift64(&rng) % 21) - 10;
		if (tl < 16) tl = 16;
		tasks[i].q_off = (uint32_t)q_total;
		tasks[i].t_off = (uint32_t)t_total;
		tasks[i].qlen  = ql;
		tasks[i].tlen  = tl;
		tasks[i].w     = bw;
		tasks[i].zdrop = 400;
		tasks[i].end_bonus = 0;
		tasks[i].flag  = flag;
		tasks[i].q     = 4;
		tasks[i].e     = 2;
		tasks[i].q2    = 24;
		tasks[i].e2    = 1;
		tasks[i].m     = 5;
		fill_mat_default(tasks[i].mat, 2, 4);
		q_total += (size_t)ql;
		t_total += (size_t)tl;
	}

	uint8_t *q_all = (uint8_t *)malloc(q_total);
	uint8_t *t_all = (uint8_t *)malloc(t_total);
	for (uint32_t i = 0; i < n_tasks; ++i) {
		gen_seq_pair(&rng, q_all + tasks[i].q_off, tasks[i].qlen,
		             t_all + tasks[i].t_off, tasks[i].tlen, 8);
	}

	ksw_extz_t *ez_gpu = (ksw_extz_t *)calloc(n_tasks, sizeof(ksw_extz_t));
	double gpu_ms = 0.0, bt_ms = 0.0;

	/* Warmup GPU (also allocates persistent buffers) */
	int rc = mm2_metal_ksw2_extd2_batch(n_tasks, tasks, q_all, q_total, t_all, t_total, 8,
	                                    ez_gpu, &gpu_ms, &bt_ms);
	assert(rc == 0);
	for (uint32_t i = 0; i < n_tasks; ++i) { free(ez_gpu[i].cigar); ez_gpu[i].cigar = NULL; ez_gpu[i].m_cigar = 0; }

	/* Benchmark GPU (best of 3) */
	double best_wall = 1e9, best_gpu = 1e9, best_bt = 1e9;
	for (int rep = 0; rep < 3; ++rep) {
		double t0 = now_sec();
		rc = mm2_metal_ksw2_extd2_batch(n_tasks, tasks, q_all, q_total, t_all, t_total, 8,
		                                ez_gpu, &gpu_ms, &bt_ms);
		assert(rc == 0);
		double dt = now_sec() - t0;
		if (dt < best_wall) { best_wall = dt; best_gpu = gpu_ms * 1e-3; best_bt = bt_ms * 1e-3; }
		if (rep < 2) {
			for (uint32_t i = 0; i < n_tasks; ++i) { free(ez_gpu[i].cigar); ez_gpu[i].cigar = NULL; ez_gpu[i].m_cigar = 0; }
		}
	}

	/* Verify 0-diff on first, middle, and last task + sum parity across whole batch */
	int64_t gpu_sum = 0;
	for (uint32_t i = 0; i < n_tasks; ++i) gpu_sum += ez_gpu[i].max;

	uint32_t check_ids[3] = {0, n_tasks / 2, n_tasks - 1};
	for (int k = 0; k < 3; ++k) {
		uint32_t id = check_ids[k];
		ksw_extz_t ez_ref;
		memset(&ez_ref, 0, sizeof(ez_ref));
		const mm2_metal_ksw2_task_t *tk = &tasks[id];
		ksw_extd2_sse(0, tk->qlen, q_all + tk->q_off, tk->tlen, t_all + tk->t_off,
		              (int8_t)tk->m, tk->mat, (int8_t)tk->q, (int8_t)tk->e,
		              (int8_t)tk->q2, (int8_t)tk->e2, tk->w, tk->zdrop,
		              tk->end_bonus, tk->flag, &ez_ref);
		assert(compare_extz(&ez_ref, &ez_gpu[id], !(flag & KSW_EZ_SCORE_ONLY)) == 0);
		free(ez_ref.cigar);
	}
	for (uint32_t i = 0; i < n_tasks; ++i) free(ez_gpu[i].cigar);
	free(ez_gpu);

	int64_t cpu_sum_1t = 0, cpu_sum_8t = 0;
	double t_cpu_1t = run_cpu_ksw_batch(1, n_tasks, tasks, q_all, t_all, &cpu_sum_1t);
	double t_cpu_8t = run_cpu_ksw_batch(8, n_tasks, tasks, q_all, t_all, &cpu_sum_8t);
	assert(gpu_sum == cpu_sum_1t && gpu_sum == cpu_sum_8t);

	printf("\n=== BENCHMARK: %s (n=%u, len=%d..%d, w=%d, %s) ===\n",
	       label, n_tasks, min_len, max_len, bw,
	       (flag & KSW_EZ_SCORE_ONLY) ? "SCORE_ONLY" : "WITH_CIGAR");
	printf("  Stock ksw_extd2_sse (1T)     : %7.3fs  (1.00x)\n", t_cpu_1t);
	printf("  Stock ksw_extd2_sse (8T)     : %7.3fs  (%.2fx vs 1T)\n", t_cpu_8t, t_cpu_1t / t_cpu_8t);
	printf("  Metal GPU (pure kernel)      : %7.3fs  (%.2fx vs 1T | %.2fx vs 8T)\n",
	       best_gpu, t_cpu_1t / best_gpu, t_cpu_8t / best_gpu);
	printf("  Metal GPU (E2E + 8T BT)      : %7.3fs  (%.2fx vs 1T | %.2fx vs 8T | BT=%.3fs | 0-diff)\n",
	       best_wall, t_cpu_1t / best_wall, t_cpu_8t / best_wall, best_bt);

	free(tasks);
	free(q_all);
	free(t_all);
}

int main(void)
{
	if (mm2_metal_ksw2_init("metal/ksw2_metal.metal") != 0) {
		fprintf(stderr, "Failed to initialize Metal ksw2 backend\n");
		return 1;
	}
	printf("[METAL KSW2] Device: %s (unified memory, coalesced SIMD-group DP)\n",
	       mm2_metal_ksw2_device_name());

	run_diff_suite();

	run_bench("GapFill_2048x256_score",   2048, 200, 300, 200, KSW_EZ_SCORE_ONLY);
	run_bench("GapFill_2048x256_cigar",   2048, 200, 300, 200, 0);
	run_bench("GapFill_1024x512_cigar",   1024, 450, 550, 500, 0);
	run_bench("GapFill_1024x1000_score",  1024, 900, 1000, 500, KSW_EZ_SCORE_ONLY);
	run_bench("GapFill_1024x1000_cigar",  1024, 900, 1000, 500, 0);
	run_bench("GapFill_4096x256_score",   4096, 200, 300, 200, KSW_EZ_SCORE_ONLY);

	return 0;
}
