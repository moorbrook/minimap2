/*
 * lchain_metal_host.m — Objective-C Metal runtime bridge for batched exact chaining
 *
 * Uses a persistent 3-slot MTLResourceStorageModeShared buffer ring for zero-copy
 * Apple Silicon unified memory and overlapped async GPU DP + multi-threaded CPU backtrack.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>
#include <pthread.h>
#include "lchain_metal.h"
#ifdef MM2_METAL_EMBEDDED_LIB
#include "lchain_metal_lib.h"
#endif

typedef struct {
	id<MTLBuffer>        buf_tasks;
	id<MTLBuffer>        buf_a;
	id<MTLBuffer>        buf_f;
	id<MTLBuffer>        buf_p;
	id<MTLBuffer>        buf_v;
	id<MTLCommandBuffer> inflight_cmd;
	uint32_t             cap_tasks;
	uint32_t             cap_n;
} ring_slot_t;

static id<MTLDevice>               g_device   = nil;
static id<MTLCommandQueue>         g_queue    = nil;
static id<MTLComputePipelineState> g_pipeline = nil;
static char                        g_dev_name[128] = "uninitialized";
static ring_slot_t                 g_ring[MM2_METAL_LCHAIN_RING_SLOTS];
static uint32_t                    g_ring_cursor = 0;
static pthread_mutex_t             g_init_mu = PTHREAD_MUTEX_INITIALIZER;

int mm2_metal_lchain_init(const char *shader_path)
{
	pthread_mutex_lock(&g_init_mu);
	if (g_pipeline != nil) {
		pthread_mutex_unlock(&g_init_mu);
		return 0;
	}
	@autoreleasepool {
		g_device = MTLCreateSystemDefaultDevice();
		if (!g_device) {
			fprintf(stderr, "[METAL] No Metal device available\n");
			pthread_mutex_unlock(&g_init_mu);
			return -1;
		}
		strncpy(g_dev_name, [[g_device name] UTF8String], sizeof(g_dev_name) - 1);
		g_dev_name[sizeof(g_dev_name) - 1] = '\0';

		NSError *err = nil;
		id<MTLLibrary> lib = nil;

#ifdef MM2_METAL_EMBEDDED_LIB
		if (shader_path == NULL) {
			dispatch_data_t data = dispatch_data_create(
				lchain_metal_metallib, lchain_metal_metallib_len,
				dispatch_get_global_queue(0, 0), DISPATCH_DATA_DESTRUCTOR_DEFAULT);
			lib = [g_device newLibraryWithData:data error:&err];
			if (!lib) {
				fprintf(stderr, "[METAL] Embedded metallib load error: %s\n",
				        [[err localizedDescription] UTF8String]);
				pthread_mutex_unlock(&g_init_mu);
				return -3;
			}
		}
#endif
		if (!lib) {
			if (!shader_path) {
				fprintf(stderr, "[METAL] shader_path is NULL and embedded lib not compiled\n");
				pthread_mutex_unlock(&g_init_mu);
				return -2;
			}
			NSString *path = [NSString stringWithUTF8String:shader_path];
			NSString *src = [NSString stringWithContentsOfFile:path
			                                          encoding:NSUTF8StringEncoding
			                                             error:&err];
			if (!src) {
				fprintf(stderr, "[METAL] Failed to read shader %s: %s\n",
				        shader_path, [[err localizedDescription] UTF8String]);
				pthread_mutex_unlock(&g_init_mu);
				return -2;
			}

			MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
			opts.mathMode = MTLMathModeSafe; /* Strict IEEE-754 parity with stock minimap2 */
#else
			opts.fastMathEnabled = NO;
#endif

			lib = [g_device newLibraryWithSource:src options:opts error:&err];
			if (!lib) {
				fprintf(stderr, "[METAL] Shader compile error: %s\n",
				        [[err localizedDescription] UTF8String]);
				pthread_mutex_unlock(&g_init_mu);
				return -3;
			}
		}

		id<MTLFunction> fn = [lib newFunctionWithName:@"mg_lchain_dp_batched_metal"];
		if (!fn) {
			fprintf(stderr, "[METAL] Kernel mg_lchain_dp_batched_metal not found\n");
			pthread_mutex_unlock(&g_init_mu);
			return -4;
		}

		g_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&err];
		if (!g_pipeline) {
			fprintf(stderr, "[METAL] Pipeline error: %s\n",
			        [[err localizedDescription] UTF8String]);
			pthread_mutex_unlock(&g_init_mu);
			return -5;
		}

		g_queue = [g_device newCommandQueue];
		if (!g_queue) {
			fprintf(stderr, "[METAL] CommandQueue creation failed\n");
			pthread_mutex_unlock(&g_init_mu);
			return -6;
		}
		pthread_mutex_unlock(&g_init_mu);
		return 0;
	}
}

const char *mm2_metal_device_name(void)
{
	return g_dev_name;
}

int mm2_metal_lchain_ring_acquire(
	uint32_t n_tasks,
	uint32_t total_n,
	mm2_metal_lchain_slot_t *slot_out)
{
	if (!g_pipeline || !slot_out) return -1;
	if (n_tasks == 0 || total_n == 0) return -2;

	@autoreleasepool {
		int idx = (int)(g_ring_cursor % MM2_METAL_LCHAIN_RING_SLOTS);
		g_ring_cursor++;
		ring_slot_t *rs = &g_ring[idx];

		/* If this ring slot is still in flight on GPU, wait before reusing */
		if (rs->inflight_cmd != nil) {
			[rs->inflight_cmd waitUntilCompleted];
			rs->inflight_cmd = nil;
		}

		MTLResourceOptions shared = MTLResourceStorageModeShared;

		if (rs->buf_tasks == nil || rs->cap_tasks < n_tasks) {
			uint32_t cap = n_tasks + (n_tasks >> 2) + 16u;
			rs->buf_tasks = [g_device newBufferWithLength:(size_t)cap * sizeof(mm2_metal_lchain_task_t)
			                                      options:shared];
			if (!rs->buf_tasks) return -3;
			rs->cap_tasks = cap;
		}

		if (rs->buf_a == nil || rs->cap_n < total_n) {
			uint32_t cap = total_n + (total_n >> 2) + 1024u;
			rs->buf_a = [g_device newBufferWithLength:(size_t)cap * sizeof(mm128_t) options:shared];
			rs->buf_f = [g_device newBufferWithLength:(size_t)cap * sizeof(int32_t) options:shared];
			rs->buf_p = [g_device newBufferWithLength:(size_t)cap * sizeof(int32_t) options:shared];
			rs->buf_v = [g_device newBufferWithLength:(size_t)cap * sizeof(int32_t) options:shared];
			if (!rs->buf_a || !rs->buf_f || !rs->buf_p || !rs->buf_v) return -4;
			rs->cap_n = cap;
		}

		slot_out->slot_idx = idx;
		slot_out->n_tasks  = n_tasks;
		slot_out->total_n  = total_n;
		slot_out->tasks    = (mm2_metal_lchain_task_t *)[rs->buf_tasks contents];
		slot_out->a        = (mm128_t *)[rs->buf_a contents];
		slot_out->f        = (int32_t *)[rs->buf_f contents];
		slot_out->p        = (int32_t *)[rs->buf_p contents];
		slot_out->v        = (int32_t *)[rs->buf_v contents];
		return 0;
	}
}

int mm2_metal_lchain_ring_submit(mm2_metal_lchain_slot_t *slot)
{
	if (!g_pipeline || !slot) return -1;
	if (slot->slot_idx < 0 || slot->slot_idx >= MM2_METAL_LCHAIN_RING_SLOTS) return -2;

	@autoreleasepool {
		ring_slot_t *rs = &g_ring[slot->slot_idx];
		uint32_t n_tasks = slot->n_tasks;

		id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
		id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
		[enc setComputePipelineState:g_pipeline];
		[enc setBuffer:rs->buf_tasks offset:0 atIndex:0];
		[enc setBuffer:rs->buf_a     offset:0 atIndex:1];
		[enc setBuffer:rs->buf_f     offset:0 atIndex:2];
		[enc setBuffer:rs->buf_p     offset:0 atIndex:3];
		[enc setBuffer:rs->buf_v     offset:0 atIndex:4];
		[enc setBytes:&n_tasks length:sizeof(uint32_t) atIndex:5];

		/* 4 SIMD-groups (128 threads) per threadgroup -> 4 reads per threadgroup */
		const NSUInteger sg_per_tg  = 4;
		const NSUInteger tg_threads = sg_per_tg * 32;
		const NSUInteger num_tgs    = (n_tasks + sg_per_tg - 1) / sg_per_tg;

		[enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
		    threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
		[enc endEncoding];

		[cmd commit];
		rs->inflight_cmd = cmd;
		return 0;
	}
}

int mm2_metal_lchain_ring_wait(mm2_metal_lchain_slot_t *slot, double *gpu_ms_out)
{
	if (!slot || slot->slot_idx < 0 || slot->slot_idx >= MM2_METAL_LCHAIN_RING_SLOTS) return -1;

	@autoreleasepool {
		ring_slot_t *rs = &g_ring[slot->slot_idx];
		id<MTLCommandBuffer> cmd = rs->inflight_cmd;
		if (cmd == nil) return 0;

		[cmd waitUntilCompleted];
		rs->inflight_cmd = nil;

		if ([cmd status] != MTLCommandBufferStatusCompleted) {
			fprintf(stderr, "[METAL] Command buffer failed: %s\n",
			        [[[cmd error] localizedDescription] UTF8String]);
			return -2;
		}

		if (gpu_ms_out) {
			double gpu_s = [cmd GPUEndTime] - [cmd GPUStartTime];
			*gpu_ms_out = gpu_s * 1000.0;
		}
		return 0;
	}
}

int mm2_metal_lchain_dp_batch(
	uint32_t n_tasks,
	const mm2_metal_lchain_task_t *tasks,
	uint32_t total_n,
	const mm128_t *a_all,
	int32_t *f_all,
	int32_t *p_all,
	int32_t *v_all,
	double *gpu_ms_out)
{
	if (n_tasks == 0 || total_n == 0) return 0;

	mm2_metal_lchain_slot_t slot;
	int rc = mm2_metal_lchain_ring_acquire(n_tasks, total_n, &slot);
	if (rc != 0) return rc;

	memcpy(slot.tasks, tasks, (size_t)n_tasks * sizeof(mm2_metal_lchain_task_t));
	memcpy(slot.a,     a_all, (size_t)total_n * sizeof(mm128_t));

	rc = mm2_metal_lchain_ring_submit(&slot);
	if (rc != 0) return rc;

	rc = mm2_metal_lchain_ring_wait(&slot, gpu_ms_out);
	if (rc != 0) return rc;

	memcpy(f_all, slot.f, (size_t)total_n * sizeof(int32_t));
	memcpy(p_all, slot.p, (size_t)total_n * sizeof(int32_t));
	memcpy(v_all, slot.v, (size_t)total_n * sizeof(int32_t));
	return 0;
}
