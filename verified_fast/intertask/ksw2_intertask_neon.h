/*
 * ksw2_intertask_neon.h — 16-wide inter-task ARM64 NEON dual-affine KSW2 (ksw_extd2)
 *
 * Packs up to 16 independent (query, target) alignments across the 16 int8 lanes
 * of ARM64 NEON registers (int8x16_t), achieving full 16-lane SIMD utilization
 * even on short/medium gap-fill alignments (64..512 bp) where intra-task
 * anti-diagonal vectorization under-utilizes narrow bands.
 */
#ifndef KSW2_INTERTASK_NEON_H
#define KSW2_INTERTASK_NEON_H

#include <stdint.h>
#include "ksw2.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
	int qlen;
	const uint8_t *query;
	int tlen;
	const uint8_t *target;
	int w; /* band width (<0 to disable) */
} ksw_batch16_task_t;

/*
 * Align up to 16 independent (query, target) pairs simultaneously using
 * 16-way inter-task ARM64 NEON vectorization (1 alignment per int8 lane).
 *
 * Supports all ksw_extd2_sse modes:
 *   - score-only (KSW_EZ_SCORE_ONLY) and full CIGAR traceback
 *   - left-aligned and right-aligned gaps (KSW_EZ_RIGHT)
 *   - exact max/Z-drop and approximate max/Z-drop (KSW_EZ_APPROX_MAX, KSW_EZ_APPROX_DROP)
 *   - extension-only (KSW_EZ_EXTZ_ONLY) and end_bonus
 *   - reversed CIGAR (KSW_EZ_REV_CIGAR)
 *   - simple match/mismatch/N and generic scoring matrix (KSW_EZ_GENERIC_SC)
 *   - heterogeneous (qlen, tlen, w) within the same 16-task batch
 */
void ksw_extd2_batch16_neon(
	void *km,
	int n_tasks,
	const ksw_batch16_task_t *tasks,
	int8_t m, const int8_t *mat,
	int8_t q, int8_t e, int8_t q2, int8_t e2,
	int zdrop, int end_bonus, int flag,
	ksw_extz_t *ez);

/*
 * Batch driver for an arbitrary number of tasks:
 * Buckets/sorts task indices by (qlen + tlen) to minimize heterogeneous
 * length padding overhead, then dispatches 16-task tiles to
 * ksw_extd2_batch16_neon, writing results back in original task order.
 */
void ksw_extd2_batch_neon(
	void *km,
	int n_tasks,
	const ksw_batch16_task_t *tasks,
	int8_t m, const int8_t *mat,
	int8_t q, int8_t e, int8_t q2, int8_t e2,
	int zdrop, int end_bonus, int flag,
	ksw_extz_t *ez);

#ifdef __cplusplus
}
#endif

#endif /* KSW2_INTERTASK_NEON_H */
