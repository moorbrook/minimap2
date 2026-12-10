#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <assert.h>
#include "ksw2.h"
#include "ksw2_wfa2.h"

/* Deterministic PRNG (xorshift64*) */
static uint64_t rng_state = 0x123456789abcdef0ULL;
static inline uint64_t rng_next(void)
{
	uint64_t x = rng_state;
	x ^= x >> 12;
	x ^= x << 25;
	x ^= x >> 27;
	rng_state = x;
	return x * 0x2545F4914F6CDD1DULL;
}
static inline double rng_dbl(void)
{
	return (double)(rng_next() >> 11) * (1.0 / 9007199254740992.0);
}

static void fill_mat(int8_t mat[25], int8_t a, int8_t b, int8_t sc_n)
{
	int i, j;
	for (i = 0; i < 5; ++i) {
		for (j = 0; j < 5; ++j) {
			if (i == 4 || j == 4) mat[i * 5 + j] = sc_n;
			else mat[i * 5 + j] = (i == j) ? a : -b;
		}
	}
}

static void gen_dna(uint8_t *seq, int len)
{
	int i;
	for (i = 0; i < len; ++i) seq[i] = (uint8_t)(rng_next() & 3);
}

static int mutate_seq(const uint8_t *ref, int rlen, uint8_t *qry, int max_qlen,
                      double sub_rate, double indel_rate, int sv_len, int sv_is_del)
{
	int i = 0, j = 0;
	int sv_pos = sv_len > 0 ? rlen / 2 : -1;
	int sv_done = 0;
	while (i < rlen && j < max_qlen - 200) {
		if (!sv_done && sv_pos >= 0 && i >= sv_pos) {
			sv_done = 1;
			if (sv_is_del) {
				i += sv_len;
				if (i >= rlen) break;
			} else {
				int k;
				for (k = 0; k < sv_len && j < max_qlen - 1; ++k)
					qry[j++] = (uint8_t)(rng_next() & 3);
			}
		}
		double r = rng_dbl();
		if (r < sub_rate) {
			uint8_t c = ref[i++];
			uint8_t nc = (uint8_t)((c + 1 + (rng_next() % 3)) & 3);
			qry[j++] = nc;
		} else if (r < sub_rate + indel_rate * 0.5) {
			i++; /* 1bp del */
		} else if (r < sub_rate + indel_rate) {
			qry[j++] = (uint8_t)(rng_next() & 3); /* 1bp ins */
			qry[j++] = ref[i++];
		} else {
			qry[j++] = ref[i++];
		}
	}
	return j;
}

/* Recompute exact dual-affine score of a CIGAR to independently validate it */
static int score_cigar(const uint8_t *query, int qlen, const uint8_t *target, int tlen,
                       int n_cigar, const uint32_t *cigar,
                       int a, int b, int q, int e, int q2, int e2, int *valid_out)
{
	int i, qi = 0, ti = 0, sc = 0;
	for (i = 0; i < n_cigar; ++i) {
		int op = cigar[i] & 0xf;
		int len = (int)(cigar[i] >> 4);
		if (op == KSW_CIGAR_MATCH) {
			int k;
			for (k = 0; k < len; ++k) {
				if (qi >= qlen || ti >= tlen) { *valid_out = 0; return KSW_NEG_INF; }
				sc += (query[qi] == target[ti]) ? a : -b;
				++qi; ++ti;
			}
		} else if (op == KSW_CIGAR_INS) {
			int c1 = q + len * e;
			int c2 = q2 + len * e2;
			sc -= (c1 < c2 ? c1 : c2);
			qi += len;
		} else if (op == KSW_CIGAR_DEL) {
			int c1 = q + len * e;
			int c2 = q2 + len * e2;
			sc -= (c1 < c2 ? c1 : c2);
			ti += len;
		} else {
			*valid_out = 0;
			return KSW_NEG_INF;
		}
	}
	*valid_out = (qi == qlen && ti == tlen);
	return sc;
}

static void print_cigar(const uint32_t *cigar, int n_cigar)
{
	const char *ops = "MIDN";
	int i;
	for (i = 0; i < n_cigar; ++i) {
		printf("%u%c", cigar[i] >> 4, ops[cigar[i] & 0xf]);
	}
}

static double now_sec(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
	const char *name;
	int8_t a, b, q, e, q2, e2;
} preset_t;

int main(void)
{
	static const preset_t presets[] = {
		{ "map-ont",  2, 4,  4, 2, 24, 1 },
		{ "asm20",    1, 4,  6, 2, 26, 1 },
		{ "asm10",    1, 9, 16, 2, 41, 1 },
		{ "asm5",     1, 19, 39, 3, 81, 1 },
	};
	int n_presets = (int)(sizeof(presets) / sizeof(presets[0]));
	int total_cases = 0, wfa_handled = 0, score_exact = 0, cigar_exact = 0, cigar_valid_eq = 0;
	int score_mismatch = 0, cigar_invalid = 0;
	int shown_diffs = 0;

	uint8_t *tseq = (uint8_t*)malloc(8192);
	uint8_t *qseq = (uint8_t*)malloc(8192);
	ksw_extz_t ez_ref, ez_wfa;
	memset(&ez_ref, 0, sizeof(ez_ref));
	memset(&ez_wfa, 0, sizeof(ez_wfa));

	printf("=== DIFFERENTIAL TEST SUITE (WFA2 vs stock ksw_extd2_sse) ===\n");

	/* 1. Targeted homopolymer & edge cases */
	{
		int8_t mat[25];
		fill_mat(mat, 2, 4, -1);
		const char *cases[][2] = {
			{ "AAAA", "AAA" },
			{ "AAA", "AAAA" },
			{ "CGAAAA", "CGAAA" },
			{ "CGAAA", "CGAAAA" },
			{ "CGAAAAGT", "CGAAAGT" },
			{ "ATATATAT", "ATATAT" },
			{ "ACGTACGTACGT", "ACGTACGTACGT" },
			{ "A", "A" },
			{ "A", "C" },
			{ "ACGT", "AGGT" },
		};
		int nc = (int)(sizeof(cases) / sizeof(cases[0]));
		int ci;
		for (ci = 0; ci < nc; ++ci) {
			int tl = (int)strlen(cases[ci][0]);
			int ql = (int)strlen(cases[ci][1]);
			int k;
			for (k = 0; k < tl; ++k) tseq[k] = (uint8_t)(cases[ci][0][k]=='A'?0:cases[ci][0][k]=='C'?1:cases[ci][0][k]=='G'?2:3);
			for (k = 0; k < ql; ++k) qseq[k] = (uint8_t)(cases[ci][1][k]=='A'?0:cases[ci][1][k]=='C'?1:cases[ci][1][k]=='G'?2:3);
			ksw_extd2_sse(0, ql, qseq, tl, tseq, 5, mat, 4, 2, 24, 1, 500, -1, -1, KSW_EZ_APPROX_MAX, &ez_ref);
			int ok = ksw_extd2_wfa2(0, ql, qseq, tl, tseq, 5, mat, 4, 2, 24, 1, 500, -1, -1, KSW_EZ_APPROX_MAX, &ez_wfa);
			total_cases++;
			if (!ok) continue;
			wfa_handled++;
			if (ez_wfa.score == ez_ref.score) score_exact++;
			else {
				score_mismatch++;
				printf("EDGE SCORE MISMATCH case %d: ref=%d wfa=%d\n", ci, ez_ref.score, ez_wfa.score);
			}
			if (ez_wfa.n_cigar == ez_ref.n_cigar && memcmp(ez_wfa.cigar, ez_ref.cigar, (size_t)ez_ref.n_cigar * 4) == 0) {
				cigar_exact++;
			} else {
				int valid = 0;
				int sc = score_cigar(qseq, ql, tseq, tl, ez_wfa.n_cigar, ez_wfa.cigar, 2, 4, 4, 2, 24, 1, &valid);
				if (valid && sc == ez_ref.score) cigar_valid_eq++;
				else cigar_invalid++;
				printf("EDGE CIGAR DIFF case %d (%s vs %s): ref=", ci, cases[ci][0], cases[ci][1]);
				print_cigar(ez_ref.cigar, ez_ref.n_cigar);
				printf(" wfa=");
				print_cigar(ez_wfa.cigar, ez_wfa.n_cigar);
				printf(" (valid=%d sc=%d ref_sc=%d)\n", valid, sc, ez_ref.score);
			}
		}
	}

	/* 2. Randomized sweep across presets, divergences (1%, 3%, 5%, 8%, 10%), and 50-150bp SVs */
	{
		const double divs[] = { 0.01, 0.03, 0.05, 0.08, 0.10 };
		const int lens[] = { 100, 300, 600, 1200 };
		int pi, di, li, rep;
		for (pi = 0; pi < n_presets; ++pi) {
			const preset_t *pr = &presets[pi];
			int8_t mat[25];
			fill_mat(mat, pr->a, pr->b, -pr->e2);
			for (di = 0; di < 5; ++di) {
				double div = divs[di];
				for (li = 0; li < 4; ++li) {
					int rlen = lens[li];
					for (rep = 0; rep < 4; ++rep) {
						int sv_len = (rep == 2) ? (50 + (int)(rng_next() % 101)) : (rep == 3 ? (50 + (int)(rng_next() % 101)) : 0);
						int sv_is_del = (rep == 2);
						if (rlen < 300) sv_len = 0;
						gen_dna(tseq, rlen);
						int qlen = mutate_seq(tseq, rlen, qseq, 8192, div * 0.6, div * 0.4, sv_len, sv_is_del);
						int w = 500;
						int flag = KSW_EZ_APPROX_MAX;

						ksw_extd2_sse(0, qlen, qseq, rlen, tseq, 5, mat, pr->q, pr->e, pr->q2, pr->e2, w, -1, -1, flag, &ez_ref);
						int ok = ksw_extd2_wfa2(0, qlen, qseq, rlen, tseq, 5, mat, pr->q, pr->e, pr->q2, pr->e2, w, -1, -1, flag, &ez_wfa);
						total_cases++;
						if (!ok) continue;
						wfa_handled++;

						if (ez_wfa.score == ez_ref.score) {
							score_exact++;
						} else {
							score_mismatch++;
							printf("SCORE MISMATCH [%s div=%.0f%% len=%d sv=%d]: ref=%d wfa=%d\n",
							       pr->name, div * 100, rlen, sv_len, ez_ref.score, ez_wfa.score);
						}

						if (ez_wfa.n_cigar == ez_ref.n_cigar &&
						    memcmp(ez_wfa.cigar, ez_ref.cigar, (size_t)ez_ref.n_cigar * 4) == 0) {
							cigar_exact++;
						} else {
							int valid = 0;
							int sc = score_cigar(qseq, qlen, tseq, rlen, ez_wfa.n_cigar, ez_wfa.cigar,
							                     pr->a, pr->b, pr->q, pr->e, pr->q2, pr->e2, &valid);
							if (valid && sc == ez_ref.score) {
								cigar_valid_eq++;
							} else {
								cigar_invalid++;
								printf("INVALID CIGAR [%s div=%.0f%% len=%d]: valid=%d sc=%d ref=%d\n",
								       pr->name, div * 100, rlen, valid, sc, ez_ref.score);
							}
							if (shown_diffs < 5) {
								shown_diffs++;
								printf("  (tie-break diff #%d [%s div=%.0f%% len=%d sv=%d] score=%d valid=%d)\n",
								       shown_diffs, pr->name, div * 100, rlen, sv_len, sc, valid);
							}
						}
					}
				}
			}
		}
	}

	printf("Total cases: %d | WFA2 handled: %d | Score exact: %d/%d (mismatches=%d)\n",
	       total_cases, wfa_handled, score_exact, wfa_handled, score_mismatch);
	printf("CIGAR bit-exact: %d/%d | Score-equivalent tie-break: %d | Invalid: %d\n\n",
	       cigar_exact, wfa_handled, cigar_valid_eq, cigar_invalid);

	assert(score_mismatch == 0);
	assert(cigar_invalid == 0);

	/* 3. Microbenchmark: ksw_extd2_wfa2 vs ksw_extd2_sse */
	printf("=== MICROBENCHMARK (asm20 scoring, w=500) ===\n");
	{
		int8_t mat[25];
		fill_mat(mat, 1, 4, -1);
		const struct { const char *label; int len; double div; int sv; int iters; } benches[] = {
			{ "500bp  1% div",         500,  0.01,   0, 200 },
			{ "500bp  3% div",         500,  0.03,   0, 200 },
			{ "500bp  5% div",         500,  0.05,   0, 200 },
			{ "500bp  8% div",         500,  0.08,   0, 100 },
			{ "1000bp 1% div",        1000,  0.01,   0, 100 },
			{ "1000bp 3% div",        1000,  0.03,   0, 100 },
			{ "1000bp 5% div",        1000,  0.05,   0, 100 },
			{ "1000bp 3% div + 100SV",1000,  0.03, 100,  50 },
			{ "2000bp 2% div",        2000,  0.02,   0,  50 },
			{ "2000bp 5% div + 120SV",2000,  0.05, 120,  30 },
		};
		int nb = (int)(sizeof(benches) / sizeof(benches[0]));
		int bi;
		for (bi = 0; bi < nb; ++bi) {
			gen_dna(tseq, benches[bi].len);
			int qlen = mutate_seq(tseq, benches[bi].len, qseq, 8192,
			                      benches[bi].div * 0.6, benches[bi].div * 0.4,
			                      benches[bi].sv, 1);
			int it, ok = 1;
			double t0, t_sse, t_wfa;

			/* Warmup */
			ksw_extd2_sse(0, qlen, qseq, benches[bi].len, tseq, 5, mat, 6, 2, 26, 1, 500, -1, -1, KSW_EZ_APPROX_MAX, &ez_ref);
			ok = ksw_extd2_wfa2(0, qlen, qseq, benches[bi].len, tseq, 5, mat, 6, 2, 26, 1, 500, -1, -1, KSW_EZ_APPROX_MAX, &ez_wfa);

			t0 = now_sec();
			for (it = 0; it < benches[bi].iters; ++it)
				ksw_extd2_sse(0, qlen, qseq, benches[bi].len, tseq, 5, mat, 6, 2, 26, 1, 500, -1, -1, KSW_EZ_APPROX_MAX, &ez_ref);
			t_sse = (now_sec() - t0) / benches[bi].iters * 1e6;

			t0 = now_sec();
			for (it = 0; it < benches[bi].iters; ++it)
				ok = ksw_extd2_wfa2(0, qlen, qseq, benches[bi].len, tseq, 5, mat, 6, 2, 26, 1, 500, -1, -1, KSW_EZ_APPROX_MAX, &ez_wfa);
			t_wfa = (now_sec() - t0) / benches[bi].iters * 1e6;

			printf("%-22s | sse=%7.1f us | wfa2=%7.1f us | speedup=%6.2fx | ok=%d sc=%d\n",
			       benches[bi].label, t_sse, t_wfa, t_sse / t_wfa, ok, ez_wfa.score);
		}
	}

	free(ez_ref.cigar);
	free(ez_wfa.cigar);
	free(tseq);
	free(qseq);
	return 0;
}
