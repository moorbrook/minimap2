/*
 * lchain_metal_host.m — Objective-C Metal runtime bridge for batched exact chaining
 *
 * Uses MTLResourceStorageModeShared for zero-copy Apple Silicon unified memory.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>
#include "lchain_metal.h"

static id<MTLDevice>               g_device   = nil;
static id<MTLCommandQueue>         g_queue    = nil;
static id<MTLComputePipelineState> g_pipeline = nil;
static char                        g_dev_name[128] = "uninitialized";

int mm2_metal_lchain_init(const char *shader_path)
{
	@autoreleasepool {
		if (g_pipeline != nil) return 0;

		g_device = MTLCreateSystemDefaultDevice();
		if (!g_device) {
			fprintf(stderr, "[METAL] No Metal device available\n");
			return -1;
		}
		strncpy(g_dev_name, [[g_device name] UTF8String], sizeof(g_dev_name) - 1);
		g_dev_name[sizeof(g_dev_name) - 1] = '\0';

		NSError *err = nil;
		NSString *path = [NSString stringWithUTF8String:shader_path];
		NSString *src = [NSString stringWithContentsOfFile:path
		                                          encoding:NSUTF8StringEncoding
		                                             error:&err];
		if (!src) {
			fprintf(stderr, "[METAL] Failed to read shader %s: %s\n",
			        shader_path, [[err localizedDescription] UTF8String]);
			return -2;
		}

		MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
		opts.mathMode = MTLMathModeSafe; /* Strict IEEE-754 parity with stock minimap2 */
#else
		opts.fastMathEnabled = NO;
#endif

		id<MTLLibrary> lib = [g_device newLibraryWithSource:src options:opts error:&err];
		if (!lib) {
			fprintf(stderr, "[METAL] Shader compile error: %s\n",
			        [[err localizedDescription] UTF8String]);
			return -3;
		}

		id<MTLFunction> fn = [lib newFunctionWithName:@"mg_lchain_dp_batched_metal"];
		if (!fn) {
			fprintf(stderr, "[METAL] Kernel mg_lchain_dp_batched_metal not found\n");
			return -4;
		}

		g_pipeline = [g_device newComputePipelineStateWithFunction:fn error:&err];
		if (!g_pipeline) {
			fprintf(stderr, "[METAL] Pipeline error: %s\n",
			        [[err localizedDescription] UTF8String]);
			return -5;
		}

		g_queue = [g_device newCommandQueue];
		if (!g_queue) {
			fprintf(stderr, "[METAL] CommandQueue creation failed\n");
			return -6;
		}
		return 0;
	}
}

const char *mm2_metal_device_name(void)
{
	return g_dev_name;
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
	if (!g_pipeline) return -1;

	@autoreleasepool {
		MTLResourceOptions shared = MTLResourceStorageModeShared;

		id<MTLBuffer> buf_tasks = [g_device newBufferWithBytes:tasks
		                                                length:n_tasks * sizeof(mm2_metal_lchain_task_t)
		                                               options:shared];
		id<MTLBuffer> buf_a     = [g_device newBufferWithBytes:a_all
		                                                length:total_n * sizeof(mm128_t)
		                                               options:shared];
		id<MTLBuffer> buf_f     = [g_device newBufferWithLength:total_n * sizeof(int32_t) options:shared];
		id<MTLBuffer> buf_p     = [g_device newBufferWithLength:total_n * sizeof(int32_t) options:shared];
		id<MTLBuffer> buf_v     = [g_device newBufferWithLength:total_n * sizeof(int32_t) options:shared];

		id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
		id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
		[enc setComputePipelineState:g_pipeline];
		[enc setBuffer:buf_tasks offset:0 atIndex:0];
		[enc setBuffer:buf_a     offset:0 atIndex:1];
		[enc setBuffer:buf_f     offset:0 atIndex:2];
		[enc setBuffer:buf_p     offset:0 atIndex:3];
		[enc setBuffer:buf_v     offset:0 atIndex:4];
		[enc setBytes:&n_tasks length:sizeof(uint32_t) atIndex:5];

		/* 4 SIMD-groups (128 threads) per threadgroup -> 4 reads per threadgroup */
		const NSUInteger sg_per_tg = 4;
		const NSUInteger tg_threads = sg_per_tg * 32;
		const NSUInteger num_tgs = (n_tasks + sg_per_tg - 1) / sg_per_tg;

		[enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
		    threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
		[enc endEncoding];

		[cmd commit];
		[cmd waitUntilCompleted];

		if ([cmd status] != MTLCommandBufferStatusCompleted) {
			fprintf(stderr, "[METAL] Command buffer failed: %s\n",
			        [[[cmd error] localizedDescription] UTF8String]);
			return -2;
		}

		if (gpu_ms_out) {
			double gpu_s = [cmd GPUEndTime] - [cmd GPUStartTime];
			*gpu_ms_out = gpu_s * 1000.0;
		}

		memcpy(f_all, [buf_f contents], total_n * sizeof(int32_t));
		memcpy(p_all, [buf_p contents], total_n * sizeof(int32_t));
		memcpy(v_all, [buf_v contents], total_n * sizeof(int32_t));
		return 0;
	}
}
