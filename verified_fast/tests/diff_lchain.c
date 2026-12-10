/*
 * diff_lchain.c — Differential equivalence harness & microbenchmark
 *                 comparing mg_lchain_dp_soa() against stock mg_lchain_dp().
 *
 * Tests:
 *   1. Synthetic edge cases (n=0..15, tie-breaking stress, multi-contig, multi-seg, cDNA).
 *   2. Randomized fuzzing across max_skip={0, 1, 5, 25, 5000} (both Mode 1 and Mode 2).
 *   3. Real biological anchor sets extracted from test/MT-human.fa vs test/MT-orang.fa
 *      and test/t-inv.fa vs test/q-inv.fa using libminimap2.a's own seeder.
 *   4. Throughput microbenchmark (stock vs SoA NEON) for both default max_skip=25
 *      and skip-disabled max_skip=5000.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "mmpriv.h"
#include "kalloc.h"
#include "kvec.h"

extern mm128_t *mg_lchain_dp_soa(
	int max_dist_x, int max_dist_y, int bw, int max_skip, int max_iter,
	int min_cnt, int min_sc, float chn_pen_gap, float chn_pen_skip,
	int is_cdna, int n_seg, int64_t n, mm128_t *a,
	int *n_u_, uint64_t **_u, void *km);

/* Simple deterministic xorshift64* PRNG */
static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint64_t rng_next(void)
{
	uint64_t x = rng_state;
	x ^= x >> 12;
	x ^= x << 25;
	x ^= x >> 27;
	rng_state = x;
	return x * 0x2545F4914F6CDD1DULL;
}

static double now_sec(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int compare_one_case(
	const char *label,
	int max_dist_x, int max_dist_y, int bw, int max_skip, int max_iter,
	int min_cnt, int min_sc, float chn_pen_gap, float chn_pen_skip,
	int is_cdna, int n_seg, int64_t n, const mm128_t *orig_a)
{
	mm128_t *a_ref = NULL, *a_soa = NULL;
	if (n > 0) {
		a_ref = (mm128_t *)malloc((size_t)n * sizeof(mm128_t));
		a_soa = (mm128_t *)malloc((size_t)n * sizeof(mm128_t));
		memcpy(a_ref, orig_a, (size_t)n * sizeof(mm128_t));
		memcpy(a_soa, orig_a, (size_t)n * sizeof(mm128_t));
	}

	int n_u_ref = -1, n_u_soa = -1;
	uint64_t *u_ref = NULL, *u_soa = NULL;

	mm128_t *out_ref = mg_lchain_dp(max_dist_x, max_dist_y, bw, max_skip, max_iter,
	                                min_cnt, min_sc, chn_pen_gap, chn_pen_skip,
	                                is_cdna, n_seg, n, a_ref, &n_u_ref, &u_ref, NULL);
	mm128_t *out_soa = mg_lchain_dp_soa(max_dist_x, max_dist_y, bw, max_skip, max_iter,
	                                    min_cnt, min_sc, chn_pen_gap, chn_pen_skip,
	                                    is_cdna, n_seg, n, a_soa, &n_u_soa, &u_soa, NULL);

	int fail = 0;
	if (n_u_ref != n_u_soa) {
		fprintf(stderr, "[FAIL] %s: n_u mismatch: ref=%d soa=%d\n", label, n_u_ref, n_u_soa);
		fail = 1;
	} else if (n_u_ref > 0) {
		if (memcmp(u_ref, u_soa, (size_t)n_u_ref * sizeof(uint64_t)) != 0) {
			fprintf(stderr, "[FAIL] %s: u[] mismatch\n", label);
			for (int i = 0; i < n_u_ref; ++i) {
				if (u_ref[i] != u_soa[i]) {
					fprintf(stderr, "  u[%d]: ref=(sc=%u, cnt=%u) soa=(sc=%u, cnt=%u)\n",
					        i, (unsigned)(u_ref[i] >> 32), (unsigned)(u_ref[i] & 0xffffffffu),
					        (unsigned)(u_soa[i] >> 32), (unsigned)(u_soa[i] & 0xffffffffu));
					break;
				}
			}
			fail = 1;
		} else {
			int64_t total_v = 0;
			for (int i = 0; i < n_u_ref; ++i) total_v += (int32_t)u_ref[i];
			if (memcmp(out_ref, out_soa, (size_t)total_v * sizeof(mm128_t)) != 0) {
				fprintf(stderr, "[FAIL] %s: compacted a[] mismatch (total_v=%lld)\n",
				        label, (long long)total_v);
				fail = 1;
			}
		}
	}

	free(u_ref);
	free(u_soa);
	free(out_ref);
	free(out_soa);
	return fail;
}

static mm128_t *gen_synthetic_anchors(int64_t n, int n_contigs, int n_seg, int tie_heavy)
{
	mm128_t *a = (mm128_t *)malloc((size_t)n * sizeof(mm128_t));
	uint32_t rpos = 100, qpos = 100;
	for (int64_t i = 0; i < n; ++i) {
		uint64_t r = rng_next();
		uint64_t tid = (uint64_t)(i * n_contigs / (n > 0 ? n : 1));
		uint64_t rev = (tid & 1);
		if (tie_heavy) {
			/* Deliberately create repeated diagonals & identical q_span to stress tie-breaking */
			rpos += (uint32_t)(r % 7);
			qpos += (uint32_t)((r >> 8) % 7);
		} else {
			if ((r & 0x3f) == 0) {
				/* Occasional jump */
				rpos += (uint32_t)((r >> 6) % 800);
				qpos += (uint32_t)((r >> 16) % 800);
			} else {
				uint32_t step = (uint32_t)(1 + ((r >> 6) % 25));
				rpos += step;
				int32_t jitter = (int32_t)((r >> 16) % 7) - 3;
				int32_t nq = (int32_t)qpos + (int32_t)step + jitter;
				qpos = nq > 0 ? (uint32_t)nq : 1;
			}
		}
		uint64_t qspan = 15 + ((r >> 24) % 5);
		uint64_t sid = (n_seg > 1) ? ((r >> 32) % (uint64_t)n_seg) : 0;
		a[i].x = (rev << 63) | (tid << 32) | (uint64_t)rpos;
		a[i].y = (sid << MM_SEED_SEG_SHIFT) | (qspan << 32) | (uint64_t)qpos;
	}
	radix_sort_128x(a, a + n);
	return a;
}

/* Read first sequence from a simple FASTA file */
static char *read_fasta_first(const char *path, int *len_out)
{
	FILE *fp = fopen(path, "r");
	if (!fp) return NULL;
	size_t cap = 32768, len = 0;
	char *seq = (char *)malloc(cap);
	char line[4096];
	int in_seq = 0;
	while (fgets(line, sizeof(line), fp)) {
		if (line[0] == '>') {
			if (in_seq) break;
			in_seq = 1;
			continue;
		}
		for (char *p = line; *p; ++p) {
			if (*p == '\n' || *p == '\r' || *p == ' ') continue;
			if (len + 1 >= cap) {
				cap *= 2;
				seq = (char *)realloc(seq, cap);
			}
			seq[len++] = *p;
		}
	}
	fclose(fp);
	seq[len] = '\0';
	*len_out = (int)len;
	return seq;
}

/* Extract real sorted anchors using stock minimap2's index + seeder */
static mm128_t *extract_real_anchors(const char *ref_fa, const char *qry_fa, int64_t *n_a_out)
{
	int rlen = 0, qlen = 0;
	char *rseq = read_fasta_first(ref_fa, &rlen);
	char *qseq = read_fasta_first(qry_fa, &qlen);
	if (!rseq || !qseq) {
		free(rseq);
		free(qseq);
		*n_a_out = 0;
		return NULL;
	}
	const char *seqs[1] = { rseq };
	const char *names[1] = { "ref0" };
	mm_idx_t *mi = mm_idx_str(10, 15, 0, 14, 1, seqs, names);

	mm128_v mv = {0, 0, 0};
	mm_sketch(NULL, qseq, qlen, mi->w, mi->k, 0, mi->flag & MM_I_HPC, &mv);

	int n_m = 0, rep_len = 0, n_mini_pos = 0;
	uint64_t *mini_pos = NULL;
	int64_t n_a = 0;
	mm_seed_t *m = mm_collect_matches(NULL, &n_m, qlen, 500, 4096, 5000, mi, &mv,
	                                  &n_a, &rep_len, &n_mini_pos, &mini_pos);

	mm128_t *a = (mm128_t *)malloc((size_t)(n_a > 0 ? n_a : 1) * sizeof(mm128_t));
	int64_t k = 0;
	for (int i = 0; i < n_m; ++i) {
		const uint64_t *cr = m[i].cr;
		for (uint32_t j = 0; j < m[i].n; ++j) {
			uint64_t r = cr[j];
			int32_t q_span = m[i].q_span;
			int32_t q_pos = m[i].q_pos;
			uint32_t rid = (uint32_t)(r >> 32);
			uint32_t rpos = (uint32_t)r >> 1;
			uint64_t rev = (r & 1) ^ (mv.a[i].y & 1);
			a[k].x = (rev << 63) | ((uint64_t)rid << 32) | rpos;
			a[k].y = ((uint64_t)q_span << 32) | (uint32_t)(rev ? qlen - 1 - q_pos : q_pos);
			++k;
		}
	}
	radix_sort_128x(a, a + k);
	*n_a_out = k;

	free(m);
	free(mini_pos);
	free(mv.a);
	mm_idx_destroy(mi);
	free(rseq);
	free(qseq);
	return a;
}

int main(void)
{
	int total_cases = 0, failures = 0;

	/* 1. Small/edge-case sizes n = 0..16 */
	for (int n = 0; n <= 16; ++n) {
		mm128_t *a = n > 0 ? gen_synthetic_anchors(n, 1, 1, 1) : NULL;
		int skips[] = {0, 2, 25, 5000};
		for (int s = 0; s < 4; ++s) {
			char buf[128];
			snprintf(buf, sizeof(buf), "edge_n=%d_skip=%d", n, skips[s]);
			failures += compare_one_case(buf, 5000, 5000, 500, skips[s], 5000,
			                             2, 20, 0.01f * 15, 0.0f, 0, 1, n, a);
			++total_cases;
		}
		free(a);
	}

	/* 2. Randomized fuzzing across modes, max_skip, cDNA, multi-seg, tie-heavy */
	int skips[] = {0, 1, 5, 25, 100, 5000};
	for (int trial = 0; trial < 30; ++trial) {
		int64_t n = 100 + (int64_t)(rng_next() % 1500);
		int is_cdna = (trial % 3 == 0);
		int n_seg = (trial % 4 == 0) ? 2 : 1;
		int tie_heavy = (trial % 2 == 0);
		int n_contigs = 1 + (trial % 3);
		float pen_gap = (trial % 2 == 0) ? 0.15f : 0.01f;
		float pen_skip = (trial % 3 == 0) ? 0.05f : 0.0f;
		mm128_t *a = gen_synthetic_anchors(n, n_contigs, n_seg, tie_heavy);
		for (int s = 0; s < 6; ++s) {
			char buf[128];
			snprintf(buf, sizeof(buf), "fuzz_t=%d_n=%lld_cdna=%d_seg=%d_skip=%d",
			         trial, (long long)n, is_cdna, n_seg, skips[s]);
			failures += compare_one_case(buf, 5000, 5000, 500, skips[s], 5000,
			                             3, 40, pen_gap, pen_skip, is_cdna, n_seg, n, a);
			++total_cases;
		}
		free(a);
	}

	/* 3. Real biological anchor sets from minimap2's test/ FASTAs */
	const char *real_pairs[][3] = {
		{ "MT-human_vs_MT-orang", "../test/MT-human.fa", "../test/MT-orang.fa" },
		{ "t-inv_vs_q-inv",       "../test/t-inv.fa",    "../test/q-inv.fa" },
	};
	for (int p = 0; p < 2; ++p) {
		int64_t n_a = 0;
		mm128_t *a = extract_real_anchors(real_pairs[p][1], real_pairs[p][2], &n_a);
		if (!a || n_a == 0) {
			fprintf(stderr, "[WARN] Could not extract real anchors for %s\n", real_pairs[p][0]);
			continue;
		}
		printf("[REAL] %s: extracted %lld anchors\n", real_pairs[p][0], (long long)n_a);
		for (int s = 0; s < 6; ++s) {
			char buf[128];
			snprintf(buf, sizeof(buf), "real_%s_skip=%d", real_pairs[p][0], skips[s]);
			failures += compare_one_case(buf, 5000, 5000, 500, skips[s], 5000,
			                             3, 40, 0.01f * 15, 0.0f, 0, 1, n_a, a);
			++total_cases;
		}
		free(a);
	}

	printf("[DIFF SUMMARY] %d/%d test cases passed (%d failures)\n",
	       total_cases - failures, total_cases, failures);
	if (failures != 0) return 1;

	/* 4. Microbenchmark: dense long-read-like anchor set (n = 40,000) */
	const int64_t bench_n = 40000;
	mm128_t *bench_a = gen_synthetic_anchors(bench_n, 1, 1, 0);
	int bench_skips[2] = { 25, 5000 };
	const char *bench_names[2] = { "default (max_skip=25, Mode 2)", "skip-disabled (max_skip=5000, Mode 1)" };

	printf("\n[BENCHMARK] n=%lld anchors, max_iter=5000, bw=500\n", (long long)bench_n);
	for (int b = 0; b < 2; ++b) {
		int reps = 5;
		double t_ref = 0.0, t_soa = 0.0;
		for (int r = 0; r < reps; ++r) {
			mm128_t *a1 = (mm128_t *)malloc((size_t)bench_n * sizeof(mm128_t));
			mm128_t *a2 = (mm128_t *)malloc((size_t)bench_n * sizeof(mm128_t));
			memcpy(a1, bench_a, (size_t)bench_n * sizeof(mm128_t));
			memcpy(a2, bench_a, (size_t)bench_n * sizeof(mm128_t));
			int nu1 = 0, nu2 = 0;
			uint64_t *u1 = NULL, *u2 = NULL;

			double t0 = now_sec();
			mm128_t *o1 = mg_lchain_dp(5000, 5000, 500, bench_skips[b], 5000,
			                           3, 40, 0.15f, 0.0f, 0, 1, bench_n, a1, &nu1, &u1, NULL);
			double t1 = now_sec();
			mm128_t *o2 = mg_lchain_dp_soa(5000, 5000, 500, bench_skips[b], 5000,
			                               3, 40, 0.15f, 0.0f, 0, 1, bench_n, a2, &nu2, &u2, NULL);
			double t2 = now_sec();

			assert(nu1 == nu2);
			assert(memcmp(u1, u2, (size_t)nu1 * sizeof(uint64_t)) == 0);
			t_ref += (t1 - t0);
			t_soa += (t2 - t1);
			free(u1); free(u2); free(o1); free(o2);
		}
		printf("  %-42s: stock=%.3fs  soa_neon=%.3fs  speedup=%.2fx\n",
		       bench_names[b], t_ref / reps, t_soa / reps, t_ref / t_soa);
	}
	free(bench_a);
	return 0;
}
