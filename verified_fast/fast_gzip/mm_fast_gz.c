#include "mm_fast_gz.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>

#ifdef MM2_HAVE_LIBDEFLATE
#include <libdeflate.h>
#endif

/* Export kstream symbols for index.c (which uses KSTREAM_DECLARE(gzFile, gzread)) */
#include "kseq.h"
__KS_TYPE(gzFile)
__KS_BASIC(, gzFile, 1 << 20)
__KS_GETUNTIL(, gzread)

#define MM2_FGZ_ZLIB_BUFSIZE   (1U << 20)            /* 1 MB internal zlib buffer */
#define MM2_FGZ_MMAP_CAP       (512ULL << 20)        /* 512 MB compressed cap for whole-member libdeflate */
#define MM2_FGZ_OUT_CAP        (1024ULL << 20)       /* 1 GB uncompressed cap per member */
#define MM2_FGZ_BGZF_BATCH     64                    /* up to 64 BGZF blocks (~4 MB) per parallel batch */
#define MM2_FGZ_MAX_THREADS    8

enum mm_fgz_mode {
	MM_FGZ_ZLIB = 0,
	MM_FGZ_RAW  = 1,
#ifdef MM2_HAVE_LIBDEFLATE
	MM_FGZ_LIBDEFLATE = 2,
	MM_FGZ_BGZF_MT    = 3
#endif
};

#ifdef MM2_HAVE_LIBDEFLATE
typedef struct {
	const uint8_t *in_ptr;
	size_t csize;
	size_t isize;
	size_t out_off;
} bgzf_job_t;

typedef struct {
	pthread_t *threads;
	struct libdeflate_decompressor **decomps;
	int n_threads;

	pthread_mutex_t mu;
	pthread_cond_t cv_work;
	pthread_cond_t cv_done;

	const bgzf_job_t *jobs;
	uint8_t *out_buf;
	int n_jobs;
	int next_job;
	int active_workers;
	int batch_id;
	int failed;
	int stop;
} bgzf_pool_t;
#endif

struct mm_fgz_s {
	enum mm_fgz_mode mode;
	int fd;
	gzFile gz;

#ifdef MM2_HAVE_LIBDEFLATE
	uint8_t *map_base;
	size_t map_size;
	size_t map_pos;

	uint8_t *out_buf;
	size_t out_cap;
	size_t out_len;
	size_t out_pos;

	struct libdeflate_decompressor *decomp;
	bgzf_pool_t *pool;
#endif
};

#ifdef MM2_HAVE_LIBDEFLATE
static inline uint16_t read_le16(const uint8_t *p)
{
	return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t read_le32(const uint8_t *p)
{
	return (uint32_t)p[0]
		| ((uint32_t)p[1] << 8)
		| ((uint32_t)p[2] << 16)
		| ((uint32_t)p[3] << 24);
}

static int parse_bgzf_block(const uint8_t *p, size_t rem, size_t *csize_out, size_t *isize_out)
{
	size_t xlen, pos, bsize, csize, isize;
	if (rem < 26) return 0;
	if (p[0] != 0x1f || p[1] != 0x8b || p[2] != 8) return 0;
	if ((p[3] & 0x04) == 0) return 0; /* FEXTRA required for BGZF */

	xlen = read_le16(p + 10);
	if (12 + xlen > rem) return 0;

	pos = 12;
	while (pos + 4 <= 12 + xlen) {
		uint8_t si1 = p[pos];
		uint8_t si2 = p[pos + 1];
		uint16_t slen = read_le16(p + pos + 2);
		if (pos + 4 + slen > 12 + xlen) return 0;
		if (si1 == 'B' && si2 == 'C' && slen == 2) {
			bsize = read_le16(p + pos + 4);
			csize = bsize + 1;
			if (csize < 26 || csize > rem) return 0;
			isize = read_le32(p + csize - 4);
			if (isize > 65536) return 0;
			*csize_out = csize;
			*isize_out = isize;
			return 1;
		}
		pos += 4 + slen;
	}
	return 0;
}

typedef struct {
	bgzf_pool_t *pool;
	int tid;
} bgzf_worker_arg_t;

static void *bgzf_worker_main(void *arg)
{
	bgzf_worker_arg_t *wa = (bgzf_worker_arg_t *)arg;
	bgzf_pool_t *pool = wa->pool;
	struct libdeflate_decompressor *d = pool->decomps[wa->tid];
	int last_batch = 0;
	free(wa);

	pthread_mutex_lock(&pool->mu);
	for (;;) {
		while (!pool->stop && pool->batch_id == last_batch)
			pthread_cond_wait(&pool->cv_work, &pool->mu);
		if (pool->stop) break;
		last_batch = pool->batch_id;

		for (;;) {
			int idx = pool->next_job;
			if (idx >= pool->n_jobs) break;
			pool->next_job = idx + 1;
			const bgzf_job_t job = pool->jobs[idx];
			uint8_t *out_ptr = pool->out_buf + job.out_off;
			pthread_mutex_unlock(&pool->mu);

			size_t act_in = 0, act_out = 0;
			enum libdeflate_result res = libdeflate_gzip_decompress_ex(
				d, job.in_ptr, job.csize, out_ptr, job.isize, &act_in, &act_out);

			pthread_mutex_lock(&pool->mu);
			if (res != LIBDEFLATE_SUCCESS || act_in != job.csize || act_out != job.isize)
				pool->failed = 1;
		}

		if (--pool->active_workers == 0)
			pthread_cond_signal(&pool->cv_done);
	}
	pthread_mutex_unlock(&pool->mu);
	return NULL;
}

static bgzf_pool_t *bgzf_pool_create(int n_threads)
{
	bgzf_pool_t *pool;
	int i;
	if (n_threads <= 1) return NULL;
	if (n_threads > MM2_FGZ_MAX_THREADS) n_threads = MM2_FGZ_MAX_THREADS;

	pool = (bgzf_pool_t *)calloc(1, sizeof(bgzf_pool_t));
	if (!pool) return NULL;
	pool->n_threads = n_threads;
	pool->threads = (pthread_t *)calloc((size_t)n_threads, sizeof(pthread_t));
	pool->decomps = (struct libdeflate_decompressor **)calloc((size_t)n_threads, sizeof(struct libdeflate_decompressor *));
	if (!pool->threads || !pool->decomps) {
		free(pool->threads);
		free(pool->decomps);
		free(pool);
		return NULL;
	}
	pthread_mutex_init(&pool->mu, NULL);
	pthread_cond_init(&pool->cv_work, NULL);
	pthread_cond_init(&pool->cv_done, NULL);

	for (i = 0; i < n_threads; ++i) {
		pool->decomps[i] = libdeflate_alloc_decompressor();
		bgzf_worker_arg_t *wa = (bgzf_worker_arg_t *)malloc(sizeof(bgzf_worker_arg_t));
		if (!pool->decomps[i] || !wa) {
			free(wa);
			pool->n_threads = i;
			break;
		}
		wa->pool = pool;
		wa->tid = i;
		if (pthread_create(&pool->threads[i], NULL, bgzf_worker_main, wa) != 0) {
			free(wa);
			libdeflate_free_decompressor(pool->decomps[i]);
			pool->decomps[i] = NULL;
			pool->n_threads = i;
			break;
		}
	}
	if (pool->n_threads == 0) {
		pthread_mutex_destroy(&pool->mu);
		pthread_cond_destroy(&pool->cv_work);
		pthread_cond_destroy(&pool->cv_done);
		free(pool->threads);
		free(pool->decomps);
		free(pool);
		return NULL;
	}
	return pool;
}

static void bgzf_pool_destroy(bgzf_pool_t *pool)
{
	int i;
	if (!pool) return;
	pthread_mutex_lock(&pool->mu);
	pool->stop = 1;
	pthread_cond_broadcast(&pool->cv_work);
	pthread_mutex_unlock(&pool->mu);

	for (i = 0; i < pool->n_threads; ++i) {
		pthread_join(pool->threads[i], NULL);
		libdeflate_free_decompressor(pool->decomps[i]);
	}
	pthread_mutex_destroy(&pool->mu);
	pthread_cond_destroy(&pool->cv_work);
	pthread_cond_destroy(&pool->cv_done);
	free(pool->threads);
	free(pool->decomps);
	free(pool);
}

static int mm_fgz_fallback_zlib(mm_fgz_t *f)
{
	if (lseek(f->fd, (off_t)f->map_pos, SEEK_SET) < 0)
		return -1;
	f->gz = gzdopen(f->fd, "rb");
	if (!f->gz) return -1;
	gzbuffer(f->gz, MM2_FGZ_ZLIB_BUFSIZE);
	f->fd = -1; /* owned by f->gz now */

	if (f->pool) {
		bgzf_pool_destroy(f->pool);
		f->pool = NULL;
	}
	if (f->decomp) {
		libdeflate_free_decompressor(f->decomp);
		f->decomp = NULL;
	}
	if (f->map_base) {
		munmap(f->map_base, f->map_size);
		f->map_base = NULL;
		f->map_size = 0;
	}
	free(f->out_buf);
	f->out_buf = NULL;
	f->out_cap = f->out_len = f->out_pos = 0;
	f->mode = MM_FGZ_ZLIB;
	return 0;
}

static int mm_fgz_refill_bgzf(mm_fgz_t *f)
{
	bgzf_job_t jobs[MM2_FGZ_BGZF_BATCH];

	for (;;) {
		int n_jobs = 0;
		size_t pos = f->map_pos;
		size_t total_out = 0;

		if (pos >= f->map_size) {
			f->out_len = f->out_pos = 0;
			return 0;
		}

		while (n_jobs < MM2_FGZ_BGZF_BATCH && pos < f->map_size) {
			size_t csize = 0, isize = 0;
			if (!parse_bgzf_block(f->map_base + pos, f->map_size - pos, &csize, &isize))
				break;
			jobs[n_jobs].in_ptr = f->map_base + pos;
			jobs[n_jobs].csize = csize;
			jobs[n_jobs].isize = isize;
			jobs[n_jobs].out_off = total_out;
			total_out += isize;
			pos += csize;
			++n_jobs;
		}

		if (n_jobs == 0) {
			/* Trailing non-BGZF data: fall back transparently to zlib */
			return mm_fgz_fallback_zlib(f) == 0 ? 1 : -1;
		}

		if (total_out == 0) {
			/* Empty BGZF EOF block(s); advance and continue (handles concatenated BGZF) */
			f->map_pos = pos;
			continue;
		}

		if (total_out > f->out_cap) {
			uint8_t *nb = (uint8_t *)realloc(f->out_buf, total_out);
			if (!nb) return mm_fgz_fallback_zlib(f) == 0 ? 1 : -1;
			f->out_buf = nb;
			f->out_cap = total_out;
		}

		if (f->pool && n_jobs >= 4) {
			bgzf_pool_t *pool = f->pool;
			pthread_mutex_lock(&pool->mu);
			pool->jobs = jobs;
			pool->out_buf = f->out_buf;
			pool->n_jobs = n_jobs;
			pool->next_job = 0;
			pool->active_workers = pool->n_threads;
			pool->failed = 0;
			pool->batch_id++;
			pthread_cond_broadcast(&pool->cv_work);
			while (pool->active_workers > 0)
				pthread_cond_wait(&pool->cv_done, &pool->mu);
			int failed = pool->failed;
			pthread_mutex_unlock(&pool->mu);

			if (failed)
				return mm_fgz_fallback_zlib(f) == 0 ? 1 : -1;
		} else {
			int i;
			for (i = 0; i < n_jobs; ++i) {
				size_t act_in = 0, act_out = 0;
				enum libdeflate_result res = libdeflate_gzip_decompress_ex(
					f->decomp, jobs[i].in_ptr, jobs[i].csize,
					f->out_buf + jobs[i].out_off, jobs[i].isize,
					&act_in, &act_out);
				if (res != LIBDEFLATE_SUCCESS || act_in != jobs[i].csize || act_out != jobs[i].isize)
					return mm_fgz_fallback_zlib(f) == 0 ? 1 : -1;
			}
		}

		f->map_pos = pos;
		f->out_len = total_out;
		f->out_pos = 0;
		return 1;
	}
}

static int mm_fgz_refill_libdeflate(mm_fgz_t *f)
{
	for (;;) {
		size_t rem;
		size_t est;

		if (f->map_pos >= f->map_size) {
			f->out_len = f->out_pos = 0;
			return 0;
		}

		rem = f->map_size - f->map_pos;
		if (f->out_cap == 0) {
			est = rem * 4;
			if (f->map_pos == 0 && f->map_size >= 18) {
				uint32_t isize = read_le32(f->map_base + f->map_size - 4);
				if ((size_t)isize >= f->map_size && (size_t)isize <= MM2_FGZ_OUT_CAP)
					est = (size_t)isize + 16;
			}
			if (est < 65536) est = 65536;
			if (est > MM2_FGZ_OUT_CAP) est = MM2_FGZ_OUT_CAP;
			f->out_buf = (uint8_t *)malloc(est);
			if (!f->out_buf)
				return mm_fgz_fallback_zlib(f) == 0 ? 1 : -1;
			f->out_cap = est;
		}

		for (;;) {
			size_t act_in = 0, act_out = 0;
			enum libdeflate_result res = libdeflate_gzip_decompress_ex(
				f->decomp, f->map_base + f->map_pos, rem,
				f->out_buf, f->out_cap, &act_in, &act_out);
			if (res == LIBDEFLATE_SUCCESS) {
				f->map_pos += act_in;
				if (act_out == 0) break; /* empty gzip member; try next member */
				f->out_len = act_out;
				f->out_pos = 0;
				return 1;
			} else if (res == LIBDEFLATE_INSUFFICIENT_SPACE) {
				size_t new_cap;
				uint8_t *nb;
				if (f->out_cap >= MM2_FGZ_OUT_CAP)
					return mm_fgz_fallback_zlib(f) == 0 ? 1 : -1;
				new_cap = f->out_cap * 2;
				if (new_cap > MM2_FGZ_OUT_CAP) new_cap = MM2_FGZ_OUT_CAP;
				nb = (uint8_t *)realloc(f->out_buf, new_cap);
				if (!nb)
					return mm_fgz_fallback_zlib(f) == 0 ? 1 : -1;
				f->out_buf = nb;
				f->out_cap = new_cap;
			} else {
				/* Corrupt or unsupported stream: let zlib handle it */
				return mm_fgz_fallback_zlib(f) == 0 ? 1 : -1;
			}
		}
	}
}
#endif /* MM2_HAVE_LIBDEFLATE */

mm_fgz_t *mm_fgz_open(const char *fn)
{
	mm_fgz_t *f = (mm_fgz_t *)calloc(1, sizeof(mm_fgz_t));
	if (!f) return NULL;
	f->fd = -1;

	/* Stdin or "-" -> streaming zlib with 1 MB buffer */
	if (!fn || strcmp(fn, "-") == 0) {
		f->gz = gzdopen(0, "rb");
		if (!f->gz) {
			free(f);
			return NULL;
		}
		gzbuffer(f->gz, MM2_FGZ_ZLIB_BUFSIZE);
		f->mode = MM_FGZ_ZLIB;
		return f;
	}

	f->fd = open(fn, O_RDONLY);
	if (f->fd < 0) {
		free(f);
		return NULL;
	}

	struct stat st;
	if (fstat(f->fd, &st) == 0 && S_ISREG(st.st_mode)) {
		uint8_t magic[2] = {0, 0};
		ssize_t nread = pread(f->fd, magic, 2, 0);

		/* Uncompressed regular file -> direct raw read() with sequential readahead */
		if (nread < 2 || magic[0] != 0x1f || magic[1] != 0x8b) {
#ifdef F_RDAHEAD
			fcntl(f->fd, F_RDAHEAD, 1);
#endif
			f->mode = MM_FGZ_RAW;
			return f;
		}

#ifdef MM2_HAVE_LIBDEFLATE
		if (st.st_size > 0) {
			size_t fsize = (size_t)st.st_size;
			void *mapped = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, f->fd, 0);
			if (mapped != MAP_FAILED) {
				madvise(mapped, fsize, MADV_SEQUENTIAL);
				size_t csize0 = 0, isize0 = 0;
				int is_bgzf = parse_bgzf_block((const uint8_t *)mapped, fsize, &csize0, &isize0);

				if (is_bgzf || fsize <= MM2_FGZ_MMAP_CAP) {
					f->decomp = libdeflate_alloc_decompressor();
					if (f->decomp) {
						f->map_base = (uint8_t *)mapped;
						f->map_size = fsize;
						f->map_pos = 0;
						if (is_bgzf) {
							int nthreads = 4;
							const char *env = getenv("MM2_FGZ_THREADS");
							if (env && *env) {
								int v = atoi(env);
								if (v >= 1 && v <= MM2_FGZ_MAX_THREADS) nthreads = v;
							}
							if (nthreads > 1 && csize0 < fsize)
								f->pool = bgzf_pool_create(nthreads);
							f->mode = MM_FGZ_BGZF_MT;
						} else {
							f->mode = MM_FGZ_LIBDEFLATE;
						}
						return f;
					}
				}
				munmap(mapped, fsize);
			}
		}
#endif
	}

	/* Fallback: streaming zlib with 1 MB internal buffer */
	f->gz = gzdopen(f->fd, "rb");
	if (!f->gz) {
		close(f->fd);
		free(f);
		return NULL;
	}
	gzbuffer(f->gz, MM2_FGZ_ZLIB_BUFSIZE);
	f->fd = -1;
	f->mode = MM_FGZ_ZLIB;
	return f;
}

int mm_fgz_read(mm_fgz_t *f, void *buf, unsigned int len)
{
	uint8_t *dst = (uint8_t *)buf;
	unsigned int total = 0;

	if (!f || len == 0) return 0;

	/* kseq.h treats any return < bufsize as EOF, so we MUST fill len bytes until genuine EOF. */
	while (total < len) {
		if (f->mode == MM_FGZ_RAW) {
			ssize_t r = read(f->fd, dst + total, len - total);
			if (r > 0) {
				total += (unsigned int)r;
			} else if (r == 0) {
				break;
			} else if (errno != EINTR) {
				break;
			}
		} else if (f->mode == MM_FGZ_ZLIB) {
			int r = gzread(f->gz, dst + total, len - total);
			if (r > 0) {
				total += (unsigned int)r;
			} else {
				break;
			}
		}
#ifdef MM2_HAVE_LIBDEFLATE
		else if (f->mode == MM_FGZ_BGZF_MT || f->mode == MM_FGZ_LIBDEFLATE) {
			if (f->out_pos < f->out_len) {
				size_t avail = f->out_len - f->out_pos;
				size_t take = (size_t)(len - total);
				if (take > avail) take = avail;
				memcpy(dst + total, f->out_buf + f->out_pos, take);
				f->out_pos += take;
				total += (unsigned int)take;
			} else {
				int rc = (f->mode == MM_FGZ_BGZF_MT)
					? mm_fgz_refill_bgzf(f)
					: mm_fgz_refill_libdeflate(f);
				if (rc <= 0) break;
				/* Note: refill may have switched f->mode to MM_FGZ_ZLIB on fallback;
				   the while loop will naturally continue reading via zlib. */
			}
		}
#endif
	}
	return (int)total;
}

void mm_fgz_close(mm_fgz_t *f)
{
	if (!f) return;
#ifdef MM2_HAVE_LIBDEFLATE
	if (f->pool) bgzf_pool_destroy(f->pool);
	if (f->decomp) libdeflate_free_decompressor(f->decomp);
	if (f->map_base) munmap(f->map_base, f->map_size);
	free(f->out_buf);
#endif
	if (f->gz) gzclose(f->gz);
	if (f->fd >= 0) close(f->fd);
	free(f);
}

const char *mm_fgz_backend_name(const mm_fgz_t *f)
{
	if (!f) return "null";
	switch (f->mode) {
	case MM_FGZ_RAW: return "raw";
	case MM_FGZ_ZLIB: return "zlib-1mb";
#ifdef MM2_HAVE_LIBDEFLATE
	case MM_FGZ_LIBDEFLATE: return "libdeflate";
	case MM_FGZ_BGZF_MT: return f->pool ? "bgzf-mt-libdeflate" : "bgzf-st-libdeflate";
#endif
	default: return "unknown";
	}
}
