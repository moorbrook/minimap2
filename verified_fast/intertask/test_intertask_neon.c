/*
 * test_intertask_neon.c — Differential verification & benchmark for
 * 16-way inter-task ARM64 NEON ksw_extd2_batch16_neon vs stock ksw_extd2_sse
 * and intra-task native NEON ksw_extd2_neon_intratask.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#include "ksw2.h"
#include "kalloc.h"
#include "ksw2_intertask_neon.h"

/* Intra-task native NEON ksw_extd2_sse compiled with -DMM2_VERIFIED_NEON */
extern void ksw_extd2_neon_intratask(
	void *km, int qlen, const uint8_t *query, int tlen, const uint8_t *target,
	int8_t m, const int8_t *mat,
	int8_t q, int8_t e, int8_t q2, int8_t e2,
	int w, int zdrop, int end_bonus, int flag, ksw_extz_t *ez);

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static inline uint64_t xorshift64(void)
{
	uint64_t x = rng_state;
	x ^= x << 13;
	x ^= x >> 7;
	x ^= x << 17;
	return rng_state = x;
}

static double now_sec(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void init_mat(int8_t mat[25], int8_t a, int8_t b, int8_t ambi, int8_t ts)
{
	int i, j;
	for (i = 0; i < 4; ++i) {
		for (j = 0; j < 4; ++j)
			mat[i * 5 + j] = (i == j) ? a : -b;
		mat[i * 5 + 4] = -ambi;
	}
	for (j = 0; j < 5; ++j) mat[4 * 5 + j] = -ambi;
	if (ts != 0) {
		mat[0 * 5 + 2] = -ts;
		mat[1 * 5 + 3] = -ts;
		mat[2 * 5 + 0] = -ts;
		mat[3 * 5 + 1] = -ts;
	}
}

/* Generate a realistic DNA pair with configurable substitution + indel + N rates */
static void gen_pair(uint8_t *qseq, int qlen, uint8_t *tseq, int tlen, int mode)
{
	int i, j;
	for (i = 0; i < tlen; ++i) {
		uint64_t r = xorshift64();
		tseq[i] = (r % 100 == 0) ? 4 : (uint8_t)(r & 3);
	}
	if (mode == 2) {
		/* Unrelated / highly divergent (triggers Z-drop) */
		for (j = 0; j < qlen; ++j) {
			uint64_t r = xorshift64();
			qseq[j] = (r % 80 == 0) ? 4 : (uint8_t)(r & 3);
		}
		return;
	}
	/* Mutated copy of target with substitutions and indels */
	int ti = 0;
	for (j = 0; j < qlen; ) {
		uint64_t r = xorshift64() % 100;
		if (ti >= tlen) {
			qseq[j++] = (uint8_t)(xorshift64() & 3);
		} else if (mode == 1 && r < 4) {
			/* Long deletion in query (skip target bases) */
			int dlen = 3 + (int)(xorshift64() % 15);
			ti += dlen;
		} else if (mode == 1 && r < 8) {
			/* Long insertion in query */
			int ilen = 3 + (int)(xorshift64() % 12);
			int k;
			for (k = 0; k < ilen && j < qlen; ++k)
				qseq[j++] = (uint8_t)(xorshift64() & 3);
		} else if (r < (mode == 0 ? 4 : 14)) {
			/* Substitution */
			qseq[j++] = (uint8_t)((tseq[ti] + 1 + (xorshift64() % 3)) & 3);
			++ti;
		} else if (r == 99) {
			qseq[j++] = 4;
			++ti;
		} else {
			qseq[j++] = tseq[ti++];
		}
	}
}

static int compare_extz(const char *label, int idx, int flag, const ksw_extz_t *ref, const ksw_extz_t *got)
{
	int err = 0;
	if (ref->score != got->score) {
		fprintf(stderr, "[DIFF] %s[%d] score: ref=%d got=%d\n", label, idx, ref->score, got->score);
		err = 1;
	}
	if (ref->max != got->max || ref->max_q != got->max_q || ref->max_t != got->max_t) {
		fprintf(stderr, "[DIFF] %s[%d] max=(%u,%d,%d) vs (%u,%d,%d)\n",
				label, idx, ref->max, ref->max_q, ref->max_t, got->max, got->max_q, got->max_t);
		err = 1;
	}
	if (ref->mqe != got->mqe || ref->mqe_t != got->mqe_t) {
		fprintf(stderr, "[DIFF] %s[%d] mqe=(%d,%d) vs (%d,%d)\n",
				label, idx, ref->mqe, ref->mqe_t, got->mqe, got->mqe_t);
		err = 1;
	}
	if (ref->mte != got->mte || ref->mte_q != got->mte_q) {
		fprintf(stderr, "[DIFF] %s[%d] mte=(%d,%d) vs (%d,%d)\n",
				label, idx, ref->mte, ref->mte_q, got->mte, got->mte_q);
		err = 1;
	}
	if (ref->zdropped != got->zdropped || ref->reach_end != got->reach_end) {
		fprintf(stderr, "[DIFF] %s[%d] zdropped=%u/%u reach_end=%d/%d\n",
				label, idx, ref->zdropped, got->zdropped, ref->reach_end, got->reach_end);
		err = 1;
	}
	if (!(flag & KSW_EZ_SCORE_ONLY)) {
		if (ref->n_cigar != got->n_cigar) {
			fprintf(stderr, "[DIFF] %s[%d] n_cigar: ref=%d got=%d\n", label, idx, ref->n_cigar, got->n_cigar);
			err = 1;
		} else {
			int i;
			for (i = 0; i < ref->n_cigar; ++i) {
				if (ref->cigar[i] != got->cigar[i]) {
					fprintf(stderr, "[DIFF] %s[%d] cigar[%d]: ref=%u(%u%c) got=%u(%u%c)\n",
							label, idx, i,
							ref->cigar[i], ref->cigar[i] >> 4, "MIDN"[ref->cigar[i] & 0xf],
							got->cigar[i], got->cigar[i] >> 4, "MIDN"[got->cigar[i] & 0xf]);
					err = 1;
					break;
				}
			}
		}
	}
	return err;
}

static int run_diff_suite(void)
{
	int8_t mat_simple[25], mat_ts[25];
	init_mat(mat_simple, 2, 4, 1, 0);
	init_mat(mat_ts, 2, 4, 1, 2);

	/* Default minimap2 map-ont / map-pb dual-affine penalties */
	int8_t q = 4, e = 2, q2 = 24, e2 = 1;
	int end_bonus = 5;

	typedef struct {
		const char *name;
		int flag;
		int zdrop;
		int use_ts;
		int n_tasks;
		int hetero;
	} test_cfg_t;

	const test_cfg_t cfgs[] = {
		{ "exact_left_homo16",       0,                                               400, 0, 16, 0 },
		{ "exact_left_hetero16",     0,                                               400, 0, 16, 1 },
		{ "exact_right_hetero16",    KSW_EZ_RIGHT,                                    400, 0, 16, 1 },
		{ "score_only_hetero16",     KSW_EZ_SCORE_ONLY,                               400, 0, 16, 1 },
		{ "approx_max_cigar_het16",  KSW_EZ_APPROX_MAX,                               400, 0, 16, 1 },
		{ "approx_max_drop_het16",   KSW_EZ_APPROX_MAX | KSW_EZ_APPROX_DROP,          120, 0, 16, 1 },
		{ "approx_score_only_het16", KSW_EZ_APPROX_MAX | KSW_EZ_SCORE_ONLY,           400, 0, 16, 1 },
		{ "extz_only_right_het16",   KSW_EZ_EXTZ_ONLY,                                100, 0, 16, 1 },
		{ "extz_left_rev_het16",     KSW_EZ_EXTZ_ONLY | KSW_EZ_RIGHT | KSW_EZ_REV_CIGAR, 100, 0, 16, 1 },
		{ "generic_ts_mat_het16",    KSW_EZ_GENERIC_SC,                               400, 1, 16, 1 },
		{ "partial_batch_1",         0,                                               400, 0,  1, 1 },
		{ "partial_batch_7",         KSW_EZ_APPROX_MAX,                               400, 0,  7, 1 },
		{ "partial_batch_15",        KSW_EZ_RIGHT,                                    200, 0, 15, 1 },
		{ "zdrop_aggressive_het16",  0,                                                40, 0, 16, 1 },
	};
	int n_cfgs = (int)(sizeof(cfgs) / sizeof(cfgs[0]));
	int total_cases = 0, total_diffs = 0;
	int c, k;

	for (c = 0; c < n_cfgs; ++c) {
		const test_cfg_t *cfg = &cfgs[c];
		const int8_t *mat = cfg->use_ts ? mat_ts : mat_simple;
		ksw_batch16_task_t tasks[16];
		uint8_t *qbuf[16], *tbuf[16];
		ksw_extz_t ez_ref[16], ez_got[16];
		memset(ez_ref, 0, sizeof(ez_ref));
		memset(ez_got, 0, sizeof(ez_got));

		for (k = 0; k < cfg->n_tasks; ++k) {
			int ql, tl, w, mode;
			if (!cfg->hetero) {
				ql = 200;
				tl = 200;
				w = 751;
				mode = (k % 3);
			} else {
				/* Wide heterogeneous mix: tiny (1..20), short (33..95), medium (120..420), asymmetric */
				static const int q_choices[16] = { 1, 17, 33, 64, 95, 128, 150, 200, 256, 311, 400, 77, 190, 50, 320, 240 };
				static const int t_choices[16] = { 1, 21, 31, 70, 88, 128, 170, 195, 256, 290, 415, 85, 180, 62, 310, 260 };
				ql = q_choices[k];
				tl = t_choices[k];
				w = 751; /* standard minimap2 bw = 751 (unclipped for <=512bp) */
				mode = (k % 3);
			}
			qbuf[k] = (uint8_t *)malloc((size_t)(ql > 0 ? ql : 1));
			tbuf[k] = (uint8_t *)malloc((size_t)(tl > 0 ? tl : 1));
			gen_pair(qbuf[k], ql, tbuf[k], tl, mode);
			tasks[k].qlen = ql;
			tasks[k].query = qbuf[k];
			tasks[k].tlen = tl;
			tasks[k].target = tbuf[k];
			tasks[k].w = w;

			ksw_extd2_sse(0, ql, qbuf[k], tl, tbuf[k], 5, mat, q, e, q2, e2, w, cfg->zdrop, end_bonus, cfg->flag, &ez_ref[k]);
		}

		ksw_extd2_batch16_neon(0, cfg->n_tasks, tasks, 5, mat, q, e, q2, e2, cfg->zdrop, end_bonus, cfg->flag, ez_got);

		int cfg_diffs = 0;
		for (k = 0; k < cfg->n_tasks; ++k) {
			cfg_diffs += compare_extz(cfg->name, k, cfg->flag, &ez_ref[k], &ez_got[k]);
			free(ez_ref[k].cigar);
			free(ez_got[k].cigar);
			free(qbuf[k]);
			free(tbuf[k]);
		}
		total_cases += cfg->n_tasks;
		total_diffs += cfg_diffs;
		printf("  %-26s : %2d cases, %d diffs\n", cfg->name, cfg->n_tasks, cfg_diffs);
	}

	/* Also test ksw_extd2_batch_neon with 64 unsorted heterogeneous tasks */
	{
		const int N = 64;
		ksw_batch16_task_t tasks[64];
		uint8_t *qbuf[64], *tbuf[64];
		ksw_extz_t ez_ref[64], ez_got[64];
		memset(ez_ref, 0, sizeof(ez_ref));
		memset(ez_got, 0, sizeof(ez_got));
		for (k = 0; k < N; ++k) {
			int ql = 32 + (int)(xorshift64() % 380);
			int tl = ql + (int)(xorshift64() % 31) - 15;
			if (tl < 16) tl = 16;
			qbuf[k] = (uint8_t *)malloc((size_t)ql);
			tbuf[k] = (uint8_t *)malloc((size_t)tl);
			gen_pair(qbuf[k], ql, tbuf[k], tl, k % 3);
			tasks[k].qlen = ql;
			tasks[k].query = qbuf[k];
			tasks[k].tlen = tl;
			tasks[k].target = tbuf[k];
			tasks[k].w = 751;
			ksw_extd2_sse(0, ql, qbuf[k], tl, tbuf[k], 5, mat_simple, q, e, q2, e2, 751, 400, -1, KSW_EZ_APPROX_MAX, &ez_ref[k]);
		}
		ksw_extd2_batch_neon(0, N, tasks, 5, mat_simple, q, e, q2, e2, 400, -1, KSW_EZ_APPROX_MAX, ez_got);
		int bdiffs = 0;
		for (k = 0; k < N; ++k) {
			bdiffs += compare_extz("batch_driver_64_approx", k, KSW_EZ_APPROX_MAX, &ez_ref[k], &ez_got[k]);
			free(ez_ref[k].cigar);
			free(ez_got[k].cigar);
			free(qbuf[k]);
			free(tbuf[k]);
		}
		total_cases += N;
		total_diffs += bdiffs;
		printf("  %-26s : %2d cases, %d diffs\n", "batch_driver_64_approx", N, bdiffs);
	}

	printf("DIFF SUMMARY: %d total cases, %d diffs (%s)\n\n",
		   total_cases, total_diffs, total_diffs == 0 ? "PASS 0-DIFF" : "FAIL");
	return total_diffs;
}

static void run_bench_case(const char *label, int N, int min_len, int max_len, int w, int flag, int use_bucket_driver)
{
	int8_t mat[25];
	init_mat(mat, 2, 4, 1, 0);
	int8_t q = 4, e = 2, q2 = 24, e2 = 1;
	int zdrop = 400, end_bonus = -1;

	ksw_batch16_task_t *tasks = (ksw_batch16_task_t *)malloc((size_t)N * sizeof(ksw_batch16_task_t));
	uint8_t **qbuf = (uint8_t **)malloc((size_t)N * sizeof(uint8_t *));
	uint8_t **tbuf = (uint8_t **)malloc((size_t)N * sizeof(uint8_t *));
	ksw_extz_t *ez_stock = (ksw_extz_t *)calloc((size_t)N, sizeof(ksw_extz_t));
	ksw_extz_t *ez_intra = (ksw_extz_t *)calloc((size_t)N, sizeof(ksw_extz_t));
	ksw_extz_t *ez_inter = (ksw_extz_t *)calloc((size_t)N, sizeof(ksw_extz_t));

	int i;
	uint64_t total_cells = 0;
	for (i = 0; i < N; ++i) {
		int ql = (min_len == max_len) ? min_len : (min_len + (int)(xorshift64() % (uint64_t)(max_len - min_len + 1)));
		int tl = ql;
		if (min_len != max_len) {
			tl = ql + (int)(xorshift64() % 17) - 8;
			if (tl < 16) tl = 16;
		}
		qbuf[i] = (uint8_t *)malloc((size_t)ql);
		tbuf[i] = (uint8_t *)malloc((size_t)tl);
		gen_pair(qbuf[i], ql, tbuf[i], tl, i % 2);
		tasks[i].qlen = ql;
		tasks[i].query = qbuf[i];
		tasks[i].tlen = tl;
		tasks[i].target = tbuf[i];
		tasks[i].w = w;
		total_cells += (uint64_t)ql * (uint64_t)tl;
	}

	void *km = km_init();

	double t_stock = 1e9, t_intra = 1e9, t_inter = 1e9;
	int rep;
	for (rep = 0; rep < 3; ++rep) {
		for (i = 0; i < N; ++i) {
			kfree(km, ez_stock[i].cigar); ez_stock[i].cigar = 0; ez_stock[i].m_cigar = 0;
			kfree(km, ez_intra[i].cigar); ez_intra[i].cigar = 0; ez_intra[i].m_cigar = 0;
			kfree(km, ez_inter[i].cigar); ez_inter[i].cigar = 0; ez_inter[i].m_cigar = 0;
		}
		double t0 = now_sec();
		for (i = 0; i < N; ++i) {
			ksw_extd2_sse(km, tasks[i].qlen, tasks[i].query, tasks[i].tlen, tasks[i].target,
						  5, mat, q, e, q2, e2, w, zdrop, end_bonus, flag, &ez_stock[i]);
		}
		double dt = now_sec() - t0;
		if (dt < t_stock) t_stock = dt;

		t0 = now_sec();
		for (i = 0; i < N; ++i) {
			ksw_extd2_neon_intratask(km, tasks[i].qlen, tasks[i].query, tasks[i].tlen, tasks[i].target,
									 5, mat, q, e, q2, e2, w, zdrop, end_bonus, flag, &ez_intra[i]);
		}
		dt = now_sec() - t0;
		if (dt < t_intra) t_intra = dt;

		t0 = now_sec();
		if (use_bucket_driver) {
			ksw_extd2_batch_neon(km, N, tasks, 5, mat, q, e, q2, e2, zdrop, end_bonus, flag, ez_inter);
		} else {
			for (i = 0; i < N; i += 16) {
				int cnt = N - i < 16 ? N - i : 16;
				ksw_extd2_batch16_neon(km, cnt, tasks + i, 5, mat, q, e, q2, e2, zdrop, end_bonus, flag, ez_inter + i);
			}
		}
		dt = now_sec() - t0;
		if (dt < t_inter) t_inter = dt;
	}

	/* Sanity check parity on the benchmark batch too */
	int diffs = 0;
	for (i = 0; i < N; ++i) {
		if (ez_stock[i].score != ez_inter[i].score || ez_stock[i].n_cigar != ez_inter[i].n_cigar)
			++diffs;
		kfree(km, ez_stock[i].cigar);
		kfree(km, ez_intra[i].cigar);
		kfree(km, ez_inter[i].cigar);
		free(qbuf[i]);
		free(tbuf[i]);
	}

	double gcups_stock = (double)total_cells / (t_stock * 1e9);
	double gcups_intra = (double)total_cells / (t_intra * 1e9);
	double gcups_inter = (double)total_cells / (t_inter * 1e9);
	printf("| %-30s | %7.2f ms (%5.2f GCUPS) | %7.2f ms (%5.2f GCUPS) | %7.2f ms (%5.2f GCUPS) | %5.2fx | %5.2fx | %d |\n",
		   label,
		   t_stock * 1e3, gcups_stock,
		   t_intra * 1e3, gcups_intra,
		   t_inter * 1e3, gcups_inter,
		   t_stock / t_inter,
		   t_intra / t_inter,
		   diffs);

	km_destroy(km);
	free(tasks);
	free(qbuf);
	free(tbuf);
	free(ez_stock);
	free(ez_intra);
	free(ez_inter);
}

int main(void)
{
	printf("=== 16-Way Inter-Task ARM64 NEON ksw_extd2 Verification ===\n");
	int diffs = run_diff_suite();
	if (diffs != 0) {
		fprintf(stderr, "ABORT: differential test failed with %d diffs\n", diffs);
		return 1;
	}

	printf("=== Benchmark: 2,048 Alignments (Stock vs Intra-NEON vs Inter-16 NEON) ===\n");
	printf("| Workload (N=2048)              | Stock ksw_extd2_sse     | Intra-NEON (MM2_VERIF)  | Inter-16 NEON (Cand B)  | vs Stk | vs Int | Diff |\n");
	printf("|--------------------------------|-------------------------|-------------------------|-------------------------|--------|--------|------|\n");

	/* 1. Gap-fill mode (KSW_EZ_APPROX_MAX, with CIGAR — exact align.c line 840 mode!) */
	run_bench_case("32bp   gap-fill (APPROX+CIGAR)", 2048,  32,  32, 751, KSW_EZ_APPROX_MAX, 0);
	run_bench_case("64bp   gap-fill (APPROX+CIGAR)", 2048,  64,  64, 751, KSW_EZ_APPROX_MAX, 0);
	run_bench_case("128bp  gap-fill (APPROX+CIGAR)", 2048, 128, 128, 751, KSW_EZ_APPROX_MAX, 0);
	run_bench_case("256bp  gap-fill (APPROX+CIGAR)", 2048, 256, 256, 751, KSW_EZ_APPROX_MAX, 0);
	run_bench_case("512bp  gap-fill (APPROX+CIGAR)", 2048, 512, 512, 751, KSW_EZ_APPROX_MAX, 0);
	run_bench_case("64-512 unsorted (APPROX+CIGAR)", 2048,  64, 512, 751, KSW_EZ_APPROX_MAX, 0);
	run_bench_case("64-512 bucketed (APPROX+CIGAR)", 2048,  64, 512, 751, KSW_EZ_APPROX_MAX, 1);

	/* 2. Narrow-band gap-fill (where intra-task SSE2 wastes SIMD lanes!) */
	run_bench_case("256bp  w=16     (APPROX+CIGAR)", 2048, 256, 256,  16, KSW_EZ_APPROX_MAX, 0);
	run_bench_case("256bp  w=32     (APPROX+CIGAR)", 2048, 256, 256,  32, KSW_EZ_APPROX_MAX, 0);

	/* 3. Exact max + CIGAR mode (flag = 0) */
	run_bench_case("128bp  exact    (EXACT+CIGAR) ", 2048, 128, 128, 751, 0, 0);
	run_bench_case("256bp  exact    (EXACT+CIGAR) ", 2048, 256, 256, 751, 0, 0);

	/* 4. Score-only mode (KSW_EZ_APPROX_MAX | KSW_EZ_SCORE_ONLY) */
	run_bench_case("128bp  score    (APPROX+SCORE)", 2048, 128, 128, 751, KSW_EZ_APPROX_MAX | KSW_EZ_SCORE_ONLY, 0);
	run_bench_case("256bp  score    (APPROX+SCORE)", 2048, 256, 256, 751, KSW_EZ_APPROX_MAX | KSW_EZ_SCORE_ONLY, 0);

	return 0;
}
