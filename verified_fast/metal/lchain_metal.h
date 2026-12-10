/*
 * lchain_metal.h — Apple Silicon Metal GPU exact-chaining backend for minimap2
 *
 * Implements batched mg_lchain_dp DP core (max_skip >= max_iter) on Metal GPU using
 * persistent zero-copy unified memory (MTLResourceStorageModeShared) ring buffers
 * and 32-lane simd_shuffle_down tree reduction with the 64-bit unsigned packed
 * argmax key proved in WarpArgmaxEquiv.lean.
 */
#ifndef MM2_LCHAIN_METAL_H
#define MM2_LCHAIN_METAL_H

#include <stdint.h>
#include "minimap.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MM2_METAL_LCHAIN_RING_SLOTS 3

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

/*
 * Zero-copy handle to a persistent MTLResourceStorageModeShared ring slot.
 * Caller populates tasks[0..n_tasks-1] and a[0..total_n-1] directly in shared
 * unified memory, submits asynchronously, and reads f/p/v directly after wait.
 */
typedef struct {
	int                      slot_idx;
	uint32_t                 n_tasks;
	uint32_t                 total_n;
	mm2_metal_lchain_task_t *tasks;
	mm128_t                 *a;
	int32_t                 *f;
	int32_t                 *p;
	int32_t                 *v;
} mm2_metal_lchain_slot_t;

/* Initialize Metal device + compiled compute pipeline (idempotent; returns 0 on success) */
int mm2_metal_lchain_init(const char *shader_path);

/* Query GPU device name (e.g. "Apple M5 Pro") */
const char *mm2_metal_device_name(void);

/*
 * Zero-copy persistent ring API for overlapped GPU DP + multi-threaded CPU backtrack:
 *   1. acquire: returns direct unified-memory pointers for the next ring slot
 *               (grows persistent MTLBuffers lazily if needed; waits if slot in flight).
 *   2. submit:  commits Metal DP command buffer asynchronously and returns immediately.
 *   3. wait:    waits for slot completion so CPU can backtrack directly on slot->f/p/v.
 */
int mm2_metal_lchain_ring_acquire(
	uint32_t n_tasks,
	uint32_t total_n,
	mm2_metal_lchain_slot_t *slot_out);

int mm2_metal_lchain_ring_submit(mm2_metal_lchain_slot_t *slot);

int mm2_metal_lchain_ring_wait(mm2_metal_lchain_slot_t *slot, double *gpu_ms_out);

/*
 * Synchronous convenience wrapper backed by the persistent ring (zero MTLBuffer
 * reallocations across repeated calls).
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
