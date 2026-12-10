/*
 * lchain_metal.h — Apple Silicon Metal GPU exact-chaining backend for minimap2
 *
 * Implements batched mg_lchain_dp DP core (max_skip >= max_iter) on Metal GPU using
 * zero-copy unified memory (MTLResourceStorageModeShared) and 32-lane simd_shuffle_down
 * tree reduction with the 64-bit unsigned packed argmax key proved in WarpArgmaxEquiv.lean.
 */
#ifndef MM2_LCHAIN_METAL_H
#define MM2_LCHAIN_METAL_H

#include <stdint.h>
#include "minimap.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
	uint32_t offset;       /* anchor offset in concatenated batch arrays */
	uint32_t n;            /* number of anchors in this read */
	int32_t  max_dist_x;
	int32_t  max_dist_y;
	int32_t  bw;
	int32_t  max_iter;
	float    chn_pen_gap;
	float    chn_pen_skip;
	int32_t  is_cdna;
	int32_t  n_seg;
} mm2_metal_lchain_task_t;

/* Initialize Metal device + compiled compute pipeline (idempotent; returns 0 on success) */
int mm2_metal_lchain_init(const char *shader_path);

/* Query GPU device name (e.g. "Apple M5 Pro") */
const char *mm2_metal_device_name(void);

/*
 * Run a batch of exact-window DP chaining tasks on Metal GPU.
 * Concatenated inputs/outputs:
 *   a_all[total_n]  (input anchors, mm128_t)
 *   f_all[total_n]  (output DP scores)
 *   p_all[total_n]  (output predecessor indices, int32_t; -1 if none)
 *   v_all[total_n]  (output running peak scores)
 * Returns 0 on success, non-zero on error.
 */
int mm2_metal_lchain_dp_batch(
	uint32_t n_tasks,
	const mm2_metal_lchain_task_t *tasks,
	uint32_t total_n,
	const mm128_t *a_all,
	int32_t *f_all,
	int32_t *p_all,
	int32_t *v_all,
	double *gpu_ms_out);

#ifdef __cplusplus
}
#endif

#endif /* MM2_LCHAIN_METAL_H */
