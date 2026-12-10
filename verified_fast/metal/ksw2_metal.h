/*
 * ksw2_metal.h — Apple Silicon Metal GPU batched ksw_extd2 backend for minimap2
 *
 * Implements exact Suzuki-Kasahara dual-affine banded DP (ksw_extd2) on Metal GPU
 * using 1 thread per alignment task, SIMD-group-interleaved coalesced DP scratch
 * buffers in unified memory (MTLResourceStorageModeShared), and optional zero-copy
 * multi-threaded CPU CIGAR backtracking via stock ksw_backtrack.
 */
#ifndef MM2_KSW2_METAL_H
#define MM2_KSW2_METAL_H

#include <stdint.h>
#include "ksw2.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
	uint32_t q_off;       /* byte offset into q_all[] */
	uint32_t t_off;       /* byte offset into t_all[] */
	int32_t  qlen;
	int32_t  tlen;
	int32_t  w;           /* band width (<0 to disable) */
	int32_t  zdrop;       /* Z-drop threshold (<0 to disable) */
	int32_t  end_bonus;
	int32_t  flag;        /* KSW_EZ_* flags */
	int32_t  q;           /* gap open 1 */
	int32_t  e;           /* gap extend 1 */
	int32_t  q2;          /* gap open 2 */
	int32_t  e2;          /* gap extend 2 */
	int32_t  m;           /* alphabet size (typically 5; max 5 for mat[32]) */
	int32_t  p_ncol;      /* filled internally by host: n_col_ * 16 */
	uint64_t p_off;       /* filled internally by host: byte offset into p_all[] */
	int8_t   mat[32];     /* m*m scoring matrix (up to 5x5 = 25 bytes) */
} mm2_metal_ksw2_task_t;

typedef struct {
	uint32_t max_score;
	uint32_t zdropped;
	int32_t  max_q;
	int32_t  max_t;
	int32_t  mqe;
	int32_t  mqe_t;
	int32_t  mte;
	int32_t  mte_q;
	int32_t  score;
	int32_t  reach_end;
} mm2_metal_ksw2_res_t;

/* Initialize Metal device + compiled ksw_extd2 compute pipelines (idempotent; returns 0 on success) */
int mm2_metal_ksw2_init(const char *shader_path);

/* Query GPU device name (e.g. "Apple M5 Pro") */
const char *mm2_metal_ksw2_device_name(void);

/* Async handle for overlapped heterogeneous CPU + Metal GPU execution */
typedef struct {
	uint32_t n_tasks;
	int      any_cigar;
	int      active;
} mm2_metal_ksw2_req_t;

/* Submit a batch of exact ksw_extd2 alignments asynchronously to Metal GPU.
 * Automatically selects 32KB threadgroup SRAM (tlen <= 2880) or device scratch (tlen > 2880). */
int mm2_metal_ksw2_submit(
	uint32_t n_tasks,
	const mm2_metal_ksw2_task_t *tasks,
	const uint8_t *q_all,
	size_t q_total_bytes,
	const uint8_t *t_all,
	size_t t_total_bytes,
	mm2_metal_ksw2_req_t *req_out);

/* Wait for an in-flight Metal ksw_extd2 batch, unpack ez_out, and run CPU CIGAR backtrack. */
int mm2_metal_ksw2_wait(
	mm2_metal_ksw2_req_t *req,
	int n_bt_threads,
	ksw_extz_t *ez_out,
	double *gpu_ms_out,
	double *bt_ms_out);

/*
 * Run a batch of exact ksw_extd2 alignments on Metal GPU (synchronous wrapper).
 *
 * Inputs:
 *   n_tasks       number of alignment tasks
 *   tasks         array of n_tasks task descriptors (p_off/p_ncol ignored on input)
 *   q_all, q_len  concatenated query sequences (bytes in 0..m-1)
 *   t_all, t_len  concatenated target sequences (bytes in 0..m-1)
 *   n_bt_threads  CPU threads for CIGAR backtrack when !(flag & KSW_EZ_SCORE_ONLY) (1..16)
 *
 * Outputs:
 *   ez_out        array of n_tasks ksw_extz_t structs (caller frees ez_out[i].cigar)
 *   gpu_ms_out    optional: pure GPU execution time in milliseconds
 *   bt_ms_out     optional: CPU backtrack time in milliseconds
 *
 * Returns 0 on success, non-zero on error.
 */
int mm2_metal_ksw2_extd2_batch(
	uint32_t n_tasks,
	const mm2_metal_ksw2_task_t *tasks,
	const uint8_t *q_all,
	size_t q_total_bytes,
	const uint8_t *t_all,
	size_t t_total_bytes,
	int n_bt_threads,
	ksw_extz_t *ez_out,
	double *gpu_ms_out,
	double *bt_ms_out);

#ifdef __cplusplus
}
#endif

#endif /* MM2_KSW2_METAL_H */
