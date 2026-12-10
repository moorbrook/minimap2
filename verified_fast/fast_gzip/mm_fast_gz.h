#ifndef MM2_FAST_GZ_H
#define MM2_FAST_GZ_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mm_fgz_s mm_fgz_t;

mm_fgz_t *mm_fgz_open(const char *fn);
int mm_fgz_read(mm_fgz_t *f, void *buf, unsigned int len);
void mm_fgz_close(mm_fgz_t *f);

/* Diagnostic helper: returns active backend name ("raw", "bgzf-mt", "libdeflate", "zlib"). */
const char *mm_fgz_backend_name(const mm_fgz_t *f);

#ifdef __cplusplus
}
#endif

#endif /* MM2_FAST_GZ_H */
