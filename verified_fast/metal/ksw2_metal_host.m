/*
 * ksw2_metal_host.m — Objective-C Metal runtime bridge for batched ksw_extd2
 *
 * Uses 1 SIMD-group (32 threads) per alignment task with 24 KB on-chip
 * threadgroup SRAM (zero DRAM traffic for DP scratch arrays), persistent
 * lazily-grown MTLResourceStorageModeShared buffers, and multi-threaded
 * zero-copy CPU CIGAR backtracking via stock ksw_backtrack.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include "ksw2_metal.h"
#ifdef MM2_METAL_EMBEDDED_LIB
#include "ksw2_metal_lib.h"
#endif

static id<MTLDevice>               g_device         = nil;
static id<MTLCommandQueue>         g_queue          = nil;
static id<MTLComputePipelineState> g_pipe_sram_sc   = nil;
static id<MTLComputePipelineState> g_pipe_sram_full = nil;
static id<MTLComputePipelineState> g_pipe_dev_full  = nil;
static id<MTLCommandBuffer>        g_inflight_cmd   = nil;
static char                        g_dev_name[128]  = "uninitialized";
static pthread_mutex_t             g_ksw_init_mu    = PTHREAD_MUTEX_INITIALIZER;

/* Persistent lazily-grown shared buffers */
static id<MTLBuffer> g_buf_tasks   = nil; static size_t g_cap_tasks   = 0;
static id<MTLBuffer> g_buf_q       = nil; static size_t g_cap_q       = 0;
static id<MTLBuffer> g_buf_t       = nil; static size_t g_cap_t       = 0;
static id<MTLBuffer> g_buf_p       = nil; static size_t g_cap_p       = 0;
static id<MTLBuffer> g_buf_res     = nil; static size_t g_cap_res     = 0;
static id<MTLBuffer> g_buf_scratch = nil; static size_t g_cap_scratch = 0;

static double now_sec(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static id<MTLBuffer> ensure_buf(id<MTLBuffer> __strong *buf, size_t *cap, size_t need)
{
	if (need < 64) need = 64;
	if (*buf == nil || *cap < need) {
		size_t alloc = need + (need >> 2);
		*buf = [g_device newBufferWithLength:alloc options:MTLResourceStorageModeShared];
		*cap = (*buf != nil) ? alloc : 0;
	}
	return *buf;
}

int mm2_metal_ksw2_init(const char *shader_path)
{
	pthread_mutex_lock(&g_ksw_init_mu);
	if (g_pipe_sram_full != nil) {
		pthread_mutex_unlock(&g_ksw_init_mu);
		return 0;
	}
	@autoreleasepool {
		g_device = MTLCreateSystemDefaultDevice();
		if (!g_device) {
			fprintf(stderr, "[METAL KSW2] No Metal device available\n");
			pthread_mutex_unlock(&g_ksw_init_mu);
			return -1;
		}
		strncpy(g_dev_name, [[g_device name] UTF8String], sizeof(g_dev_name) - 1);
		g_dev_name[sizeof(g_dev_name) - 1] = '\0';

		NSError *err = nil;
		id<MTLLibrary> lib = nil;

#ifdef MM2_METAL_EMBEDDED_LIB
		if (shader_path == NULL) {
			dispatch_data_t data = dispatch_data_create(
				ksw2_metal_metallib, ksw2_metal_metallib_len,
				dispatch_get_global_queue(0, 0), DISPATCH_DATA_DESTRUCTOR_DEFAULT);
			lib = [g_device newLibraryWithData:data error:&err];
			if (!lib) {
				fprintf(stderr, "[METAL KSW2] Embedded metallib load error: %s\n",
				        [[err localizedDescription] UTF8String]);
				pthread_mutex_unlock(&g_ksw_init_mu);
				return -3;
			}
		}
#endif
		if (!lib) {
			if (!shader_path) {
				fprintf(stderr, "[METAL KSW2] shader_path is NULL and embedded lib not compiled\n");
				pthread_mutex_unlock(&g_ksw_init_mu);
				return -2;
			}
			NSString *path = [NSString stringWithUTF8String:shader_path];
			NSString *src = [NSString stringWithContentsOfFile:path
			                                          encoding:NSUTF8StringEncoding
			                                             error:&err];
			if (!src) {
				fprintf(stderr, "[METAL KSW2] Failed to read shader %s: %s\n",
				        shader_path, [[err localizedDescription] UTF8String]);
				pthread_mutex_unlock(&g_ksw_init_mu);
				return -2;
			}

			MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
			opts.mathMode = MTLMathModeSafe;
#else
			opts.fastMathEnabled = NO;
#endif

			lib = [g_device newLibraryWithSource:src options:opts error:&err];
			if (!lib) {
				fprintf(stderr, "[METAL KSW2] Shader compile error: %s\n",
				        [[err localizedDescription] UTF8String]);
				pthread_mutex_unlock(&g_ksw_init_mu);
				return -3;
			}
		}

		id<MTLFunction> fn_sc  = [lib newFunctionWithName:@"ksw_extd2_sram_score_metal"];
		id<MTLFunction> fn_fl  = [lib newFunctionWithName:@"ksw_extd2_sram_full_metal"];
		id<MTLFunction> fn_dev = [lib newFunctionWithName:@"ksw_extd2_dev_full_metal"];
		if (!fn_sc || !fn_fl || !fn_dev) {
			fprintf(stderr, "[METAL KSW2] Kernel functions not found\n");
			pthread_mutex_unlock(&g_ksw_init_mu);
			return -4;
		}

		g_pipe_sram_sc = [g_device newComputePipelineStateWithFunction:fn_sc error:&err];
		if (!g_pipe_sram_sc) {
			fprintf(stderr, "[METAL KSW2] Pipeline error (score): %s\n",
			        [[err localizedDescription] UTF8String]);
			pthread_mutex_unlock(&g_ksw_init_mu);
			return -5;
		}
		g_pipe_sram_full = [g_device newComputePipelineStateWithFunction:fn_fl error:&err];
		if (!g_pipe_sram_full) {
			fprintf(stderr, "[METAL KSW2] Pipeline error (full): %s\n",
			        [[err localizedDescription] UTF8String]);
			pthread_mutex_unlock(&g_ksw_init_mu);
			return -5;
		}
		g_pipe_dev_full = [g_device newComputePipelineStateWithFunction:fn_dev error:&err];
		if (!g_pipe_dev_full) {
			fprintf(stderr, "[METAL KSW2] Pipeline error (dev): %s\n",
			        [[err localizedDescription] UTF8String]);
			pthread_mutex_unlock(&g_ksw_init_mu);
			return -5;
		}

		g_queue = [g_device newCommandQueue];
		if (!g_queue) {
			fprintf(stderr, "[METAL KSW2] CommandQueue creation failed\n");
			pthread_mutex_unlock(&g_ksw_init_mu);
			return -6;
		}
		pthread_mutex_unlock(&g_ksw_init_mu);
		return 0;
	}
}

const char *mm2_metal_ksw2_device_name(void)
{
	return g_dev_name;
}

/* Multi-threaded CPU CIGAR backtrack directly over zero-copy shared p_all */
typedef struct {
	int tid;
	int n_threads;
	uint32_t n_tasks;
	const mm2_metal_ksw2_task_t *tasks;
	const uint8_t *p_all;
	ksw_extz_t *ez_out;
} bt_worker_t;

static void *bt_worker_fn(void *arg)
{
	bt_worker_t *w = (bt_worker_t *)arg;
	int *off = NULL;
	int *off_end = NULL;
	int cap_rows = 0;

	for (uint32_t i = (uint32_t)w->tid; i < w->n_tasks; i += (uint32_t)w->n_threads) {
		const mm2_metal_ksw2_task_t *tk = &w->tasks[i];
		if ((tk->flag & KSW_EZ_SCORE_ONLY) || tk->p_ncol <= 0) continue;

		ksw_extz_t *ez = &w->ez_out[i];
		int n_rows = tk->qlen + tk->tlen - 1;
		if (n_rows > cap_rows) {
			cap_rows = n_rows + 256;
			off     = (int *)realloc(off,     (size_t)cap_rows * sizeof(int));
			off_end = (int *)realloc(off_end, (size_t)cap_rows * sizeof(int));
		}

		int bw = (tk->w < 0) ? (tk->tlen > tk->qlen ? tk->tlen : tk->qlen) : tk->w;
		for (int r = 0; r < n_rows; ++r) {
			int st = 0, en = tk->tlen - 1;
			if (st < r - tk->qlen + 1) st = r - tk->qlen + 1;
			if (en > r) en = r;
			if (st < ((r - bw + 1) >> 1)) st = (r - bw + 1) >> 1;
			if (en > ((r + bw) >> 1))     en = (r + bw) >> 1;
			if (st > en) break;
			off[r]     = (st / 16) * 16;
			off_end[r] = ((en + 16) / 16) * 16 - 1;
		}

		const uint8_t *p_task = w->p_all + tk->p_off;
		int rev_cigar = !!(tk->flag & KSW_EZ_REV_CIGAR);
		if (!ez->zdropped && !(tk->flag & KSW_EZ_EXTZ_ONLY)) {
			ksw_backtrack(0, 1, rev_cigar, 0, p_task, off, off_end, tk->p_ncol,
			              tk->tlen - 1, tk->qlen - 1, &ez->m_cigar, &ez->n_cigar, &ez->cigar);
		} else if (!ez->zdropped && (tk->flag & KSW_EZ_EXTZ_ONLY) && ez->mqe + tk->end_bonus > (int)ez->max) {
			ez->reach_end = 1;
			ksw_backtrack(0, 1, rev_cigar, 0, p_task, off, off_end, tk->p_ncol,
			              ez->mqe_t, tk->qlen - 1, &ez->m_cigar, &ez->n_cigar, &ez->cigar);
		} else if (ez->max_t >= 0 && ez->max_q >= 0) {
			ksw_backtrack(0, 1, rev_cigar, 0, p_task, off, off_end, tk->p_ncol,
			              ez->max_t, ez->max_q, &ez->m_cigar, &ez->n_cigar, &ez->cigar);
		}
	}

	free(off);
	free(off_end);
	return NULL;
}

int mm2_metal_ksw2_submit(
	uint32_t n_tasks,
	const mm2_metal_ksw2_task_t *tasks,
	const uint8_t *q_all,
	size_t q_total_bytes,
	const uint8_t *t_all,
	size_t t_total_bytes,
	mm2_metal_ksw2_req_t *req_out)
{
	if (!req_out) return -1;
	req_out->n_tasks = n_tasks;
	req_out->any_cigar = 0;
	req_out->active = 0;
	if (n_tasks == 0) return 0;
	if (!g_pipe_sram_full || !g_pipe_dev_full) return -1;

	@autoreleasepool {
		if (g_inflight_cmd != nil) {
			[g_inflight_cmd waitUntilCompleted];
			g_inflight_cmd = nil;
		}

		ensure_buf(&g_buf_tasks, &g_cap_tasks, (size_t)n_tasks * sizeof(mm2_metal_ksw2_task_t));
		ensure_buf(&g_buf_q,     &g_cap_q,     q_total_bytes > 0 ? q_total_bytes : 64);
		ensure_buf(&g_buf_t,     &g_cap_t,     t_total_bytes > 0 ? t_total_bytes : 64);
		ensure_buf(&g_buf_res,   &g_cap_res,   (size_t)n_tasks * sizeof(mm2_metal_ksw2_res_t));

		mm2_metal_ksw2_task_t *dev_tasks = (mm2_metal_ksw2_task_t *)[g_buf_tasks contents];
		memcpy(dev_tasks, tasks, (size_t)n_tasks * sizeof(mm2_metal_ksw2_task_t));
		if (q_total_bytes > 0) memcpy([g_buf_q contents], q_all, q_total_bytes);
		if (t_total_bytes > 0) memcpy([g_buf_t contents], t_all, t_total_bytes);

		uint64_t total_p_bytes = 0;
		int any_cigar = 0;
		int all_fast_score_only = 1;
		uint32_t max_t16 = 16;

		for (uint32_t i = 0; i < n_tasks; ++i) {
			mm2_metal_ksw2_task_t *tk = &dev_tasks[i];
			if (tk->tlen > 0) {
				uint32_t t16 = (uint32_t)(((tk->tlen + 15) / 16) * 16);
				if (t16 > max_t16) max_t16 = t16;
			}
			if (!(tk->flag & KSW_EZ_SCORE_ONLY) ||
			    (tk->flag & (KSW_EZ_GENERIC_SC | KSW_EZ_APPROX_MAX))) {
				all_fast_score_only = 0;
			}

			int q = tk->q, e = tk->e, q2 = tk->q2, e2 = tk->e2;
			if (q2 + e2 < q + e) { int t = q; q = q2; q2 = t; t = e; e = e2; e2 = t; }
			int min_sc = (tk->m > 1) ? (int)tk->mat[1] : 0;
			for (int k = 1; k < tk->m * tk->m; ++k)
				if (tk->mat[k] < min_sc) min_sc = tk->mat[k];

			if (!(tk->flag & KSW_EZ_SCORE_ONLY) && tk->m > 1 && tk->qlen > 0 && tk->tlen > 0 &&
			    -min_sc <= 2 * (q + e)) {
				int w = (tk->w < 0) ? (tk->tlen > tk->qlen ? tk->tlen : tk->qlen) : tk->w;
				int n_col_ = tk->qlen < tk->tlen ? tk->qlen : tk->tlen;
				n_col_ = ((n_col_ < w + 1 ? n_col_ : w + 1) + 15) / 16 + 1;
				int p_ncol = n_col_ * 16;
				tk->p_ncol = p_ncol;
				tk->p_off  = total_p_bytes;
				total_p_bytes += (uint64_t)(tk->qlen + tk->tlen - 1) * (uint64_t)p_ncol;
				any_cigar = 1;
			} else {
				tk->p_ncol = 0;
				tk->p_off  = 0;
			}
		}

		size_t p_bytes = total_p_bytes > 0 ? (size_t)total_p_bytes : 64u;
		if (!ensure_buf(&g_buf_p, &g_cap_p, p_bytes)) {
			fprintf(stderr, "[METAL KSW2] Buffer allocation failed (p=%zu)\n", p_bytes);
			return -2;
		}

		const uint32_t stride_t = max_t16;
		const int use_dev = (stride_t > 2880u);

		if (use_dev) {
			size_t scratch_bytes = (size_t)n_tasks * (size_t)stride_t * 11u;
			if (!ensure_buf(&g_buf_scratch, &g_cap_scratch, scratch_bytes)) {
				fprintf(stderr, "[METAL KSW2] Scratch allocation failed (%zu)\n", scratch_bytes);
				return -2;
			}
		}

		id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
		id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
		if (use_dev) {
			[enc setComputePipelineState:g_pipe_dev_full];
		} else {
			[enc setComputePipelineState:(all_fast_score_only ? g_pipe_sram_sc : g_pipe_sram_full)];
		}
		[enc setBuffer:g_buf_tasks offset:0 atIndex:0];
		[enc setBuffer:g_buf_q     offset:0 atIndex:1];
		[enc setBuffer:g_buf_t     offset:0 atIndex:2];
		[enc setBuffer:g_buf_p     offset:0 atIndex:3];
		[enc setBuffer:g_buf_res   offset:0 atIndex:4];
		[enc setBytes:&n_tasks  length:sizeof(uint32_t) atIndex:5];
		[enc setBytes:&stride_t length:sizeof(uint32_t) atIndex:6];
		if (use_dev) {
			[enc setBuffer:g_buf_scratch offset:0 atIndex:7];
		} else {
			const NSUInteger tg_mem_bytes = ((NSUInteger)stride_t * 11u + 15u) & ~(NSUInteger)15u;
			[enc setThreadgroupMemoryLength:tg_mem_bytes atIndex:0];
		}

		/* 1 SIMD-group (32 threads) per threadgroup */
		[enc dispatchThreadgroups:MTLSizeMake(n_tasks, 1, 1)
		    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
		[enc endEncoding];

		[cmd commit];
		g_inflight_cmd = cmd;
		req_out->any_cigar = any_cigar;
		req_out->active = 1;
		return 0;
	}
}

int mm2_metal_ksw2_wait(
	mm2_metal_ksw2_req_t *req,
	int n_bt_threads,
	ksw_extz_t *ez_out,
	double *gpu_ms_out,
	double *bt_ms_out)
{
	if (gpu_ms_out) *gpu_ms_out = 0.0;
	if (bt_ms_out)  *bt_ms_out  = 0.0;
	if (!req || !req->active || req->n_tasks == 0) return 0;

	@autoreleasepool {
		id<MTLCommandBuffer> cmd = g_inflight_cmd;
		g_inflight_cmd = nil;
		req->active = 0;

		if (cmd != nil) {
			[cmd waitUntilCompleted];
			if ([cmd status] != MTLCommandBufferStatusCompleted) {
				fprintf(stderr, "[METAL KSW2] Command buffer failed: %s\n",
				        [[[cmd error] localizedDescription] UTF8String]);
				return -3;
			}
			if (gpu_ms_out) {
				*gpu_ms_out = ([cmd GPUEndTime] - [cmd GPUStartTime]) * 1000.0;
			}
		}

		uint32_t n_tasks = req->n_tasks;
		const mm2_metal_ksw2_task_t *dev_tasks = (const mm2_metal_ksw2_task_t *)[g_buf_tasks contents];
		const mm2_metal_ksw2_res_t  *dev_res   = (const mm2_metal_ksw2_res_t *)[g_buf_res contents];

		for (uint32_t i = 0; i < n_tasks; ++i) {
			ksw_reset_extz(&ez_out[i]);
			ez_out[i].max       = dev_res[i].max_score;
			ez_out[i].zdropped  = dev_res[i].zdropped & 1u;
			ez_out[i].max_q     = dev_res[i].max_q;
			ez_out[i].max_t     = dev_res[i].max_t;
			ez_out[i].mqe       = dev_res[i].mqe;
			ez_out[i].mqe_t     = dev_res[i].mqe_t;
			ez_out[i].mte       = dev_res[i].mte;
			ez_out[i].mte_q     = dev_res[i].mte_q;
			ez_out[i].score     = dev_res[i].score;
			ez_out[i].reach_end = dev_res[i].reach_end;
		}

		if (req->any_cigar) {
			double tb0 = now_sec();
			const uint8_t *p_ptr = (const uint8_t *)[g_buf_p contents];
			if (n_bt_threads < 1) n_bt_threads = 1;
			if (n_bt_threads == 1 || n_tasks < 16) {
				bt_worker_t w = {0, 1, n_tasks, dev_tasks, p_ptr, ez_out};
				bt_worker_fn(&w);
			} else {
				pthread_t *th = (pthread_t *)malloc((size_t)n_bt_threads * sizeof(pthread_t));
				bt_worker_t *ws = (bt_worker_t *)malloc((size_t)n_bt_threads * sizeof(bt_worker_t));
				for (int t = 0; t < n_bt_threads; ++t) {
					ws[t] = (bt_worker_t){t, n_bt_threads, n_tasks, dev_tasks, p_ptr, ez_out};
					pthread_create(&th[t], NULL, bt_worker_fn, &ws[t]);
				}
				for (int t = 0; t < n_bt_threads; ++t) pthread_join(th[t], NULL);
				free(th);
				free(ws);
			}
			if (bt_ms_out) *bt_ms_out = (now_sec() - tb0) * 1000.0;
		}

		return 0;
	}
}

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
	double *bt_ms_out)
{
	mm2_metal_ksw2_req_t req;
	int rc = mm2_metal_ksw2_submit(n_tasks, tasks, q_all, q_total_bytes, t_all, t_total_bytes, &req);
	if (rc != 0) return rc;
	return mm2_metal_ksw2_wait(&req, n_bt_threads, ez_out, gpu_ms_out, bt_ms_out);
}
