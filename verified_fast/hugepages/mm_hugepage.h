#ifndef MM2_HUGEPAGE_H
#define MM2_HUGEPAGE_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <string.h>

#if !defined(_WIN32) && !defined(WIN32)
#include <sys/mman.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach/vm_statistics.h>
#endif
#endif

#define MM_HP_2MB (2UL << 20)
#define MM_HP_1GB (1UL << 30)

typedef enum {
	MM_HP_METHOD_NONE = 0,
	MM_HP_METHOD_LINUX_1GB,
	MM_HP_METHOD_LINUX_2MB,
	MM_HP_METHOD_LINUX_THP,
	MM_HP_METHOD_MACOS_2MB,
	MM_HP_METHOD_MMAP_FALLBACK,
	MM_HP_METHOD_MALLOC_FALLBACK
} mm_hp_method_t;

typedef struct {
	size_t req_size;
	size_t alloc_size;
	mm_hp_method_t method;
	int superpage_errno;
} mm_hp_info_t;

static inline const char *mm_hp_method_name(mm_hp_method_t m)
{
	switch (m) {
	case MM_HP_METHOD_LINUX_1GB:      return "linux_hugetlb_1gb";
	case MM_HP_METHOD_LINUX_2MB:      return "linux_hugetlb_2mb";
	case MM_HP_METHOD_LINUX_THP:      return "linux_thp_madvise";
	case MM_HP_METHOD_MACOS_2MB:      return "macos_superpage_2mb";
	case MM_HP_METHOD_MMAP_FALLBACK:  return "mmap_4k_or_16k_fallback";
	case MM_HP_METHOD_MALLOC_FALLBACK:return "malloc_fallback";
	default:                          return "none";
	}
}

static inline size_t mm_hp_round_up(size_t n, size_t align)
{
	return (n + align - 1) & ~(align - 1);
}

static inline void *mm_hp_alloc(size_t size, mm_hp_info_t *info_out)
{
	mm_hp_info_t info;
	memset(&info, 0, sizeof(info));
	info.req_size = size;

	if (size == 0) {
		if (info_out) *info_out = info;
		return NULL;
	}

#if defined(_WIN32) || defined(WIN32)
	void *p = malloc(size);
	info.alloc_size = size;
	info.method = MM_HP_METHOD_MALLOC_FALLBACK;
	if (info_out) *info_out = info;
	return p;
#else
	void *p = MAP_FAILED;
	size_t pg = (size_t)sysconf(_SC_PAGESIZE);
	if (pg == 0) pg = 4096;

#if defined(__linux__)
	/* 1. Try explicit 1 GiB huge pages if size >= 1 GiB */
#if defined(MAP_HUGETLB) && defined(MAP_HUGE_1GB)
	if (size >= MM_HP_1GB) {
		size_t sz1g = mm_hp_round_up(size, MM_HP_1GB);
		p = mmap(NULL, sz1g, PROT_READ | PROT_WRITE,
		         MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_1GB, -1, 0);
		if (p != MAP_FAILED) {
			info.alloc_size = sz1g;
			info.method = MM_HP_METHOD_LINUX_1GB;
			if (info_out) *info_out = info;
			return p;
		}
		info.superpage_errno = errno;
	}
#endif
	/* 2. Try explicit 2 MiB huge pages if size >= 2 MiB */
#if defined(MAP_HUGETLB)
	if (size >= MM_HP_2MB) {
		size_t sz2m = mm_hp_round_up(size, MM_HP_2MB);
		p = mmap(NULL, sz2m, PROT_READ | PROT_WRITE,
		         MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
		if (p != MAP_FAILED) {
			info.alloc_size = sz2m;
			info.method = MM_HP_METHOD_LINUX_2MB;
			if (info_out) *info_out = info;
			return p;
		}
		info.superpage_errno = errno;
	}
#endif
	/* 3. Fallback: regular mmap + MADV_HUGEPAGE (Transparent Huge Pages) */
	{
		size_t sz = (size >= MM_HP_2MB) ? mm_hp_round_up(size, MM_HP_2MB)
		                                : mm_hp_round_up(size, pg);
		p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		if (p != MAP_FAILED) {
#if defined(MADV_HUGEPAGE)
			if (madvise(p, sz, MADV_HUGEPAGE) == 0) {
				info.alloc_size = sz;
				info.method = MM_HP_METHOD_LINUX_THP;
				if (info_out) *info_out = info;
				return p;
			}
#endif
			info.alloc_size = sz;
			info.method = MM_HP_METHOD_MMAP_FALLBACK;
			if (info_out) *info_out = info;
			return p;
		}
	}
#elif defined(__APPLE__)
	/* 1. Try macOS 2 MiB superpage (works on x86_64 macOS; returns EINVAL on Apple Silicon) */
	if (size >= MM_HP_2MB) {
		size_t sz2m = mm_hp_round_up(size, MM_HP_2MB);
		p = mmap(NULL, sz2m, PROT_READ | PROT_WRITE,
		         MAP_PRIVATE | MAP_ANON, VM_FLAGS_SUPERPAGE_SIZE_2MB, 0);
		if (p != MAP_FAILED) {
			info.alloc_size = sz2m;
			info.method = MM_HP_METHOD_MACOS_2MB;
			if (info_out) *info_out = info;
			return p;
		}
		info.superpage_errno = errno;
	}
	/* 2. Fallback: contiguous anonymous mmap (16 KiB pages on Apple Silicon) */
	{
		size_t sz = (size >= MM_HP_2MB) ? mm_hp_round_up(size, MM_HP_2MB)
		                                : mm_hp_round_up(size, pg);
		p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
		if (p != MAP_FAILED) {
			info.alloc_size = sz;
			info.method = MM_HP_METHOD_MMAP_FALLBACK;
			if (info_out) *info_out = info;
			return p;
		}
	}
#else
	{
		size_t sz = mm_hp_round_up(size, pg);
		p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
		if (p != MAP_FAILED) {
			info.alloc_size = sz;
			info.method = MM_HP_METHOD_MMAP_FALLBACK;
			if (info_out) *info_out = info;
			return p;
		}
	}
#endif
	/* Final fallback: malloc */
	p = malloc(size);
	info.alloc_size = size;
	info.method = MM_HP_METHOD_MALLOC_FALLBACK;
	if (info_out) *info_out = info;
	return p;
#endif
}

static inline void mm_hp_free(void *ptr, size_t alloc_size, mm_hp_method_t method)
{
	if (!ptr) return;
#if defined(_WIN32) || defined(WIN32)
	(void)alloc_size; (void)method;
	free(ptr);
#else
	if (method == MM_HP_METHOD_MALLOC_FALLBACK) {
		free(ptr);
	} else {
		munmap(ptr, alloc_size);
	}
#endif
}

#endif /* MM2_HUGEPAGE_H */
