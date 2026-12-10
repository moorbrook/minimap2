#ifndef KSW2_WFA2_H_
#define KSW2_WFA2_H_

#include <stdint.h>
#include "ksw2.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Exact Dual-Affine Wavefront Alignment (WFA2) fast-path for ksw_extd2_sse.
 *
 * Returns 1 if WFA2 completed the exact optimal global dual-affine alignment
 * and populated `ez` (`ez->score`, and `ez->cigar`/`ez->n_cigar`/`ez->m_cigar`
 * unless KSW_EZ_SCORE_ONLY is set).
 *
 * Returns 0 if the call should fall back to stock ksw_extd2_sse (e.g.,
 * EXTZ_ONLY, GENERIC_SC, RIGHT, APPROX_DROP, exact Z-drop active, wildcard N
 * bases present, band edge reached, or WFA score/memory budget exceeded).
 * On fallback, `ez` is left untouched (or reset cleanly by ksw_extd2_sse).
 */
int ksw_extd2_wfa2(void *km, int qlen, const uint8_t *query, int tlen, const uint8_t *target,
                   int8_t m, const int8_t *mat,
                   int8_t q, int8_t e, int8_t q2, int8_t e2,
                   int w, int zdrop, int end_bonus, int flag, ksw_extz_t *ez);

#ifdef __cplusplus
}
#endif

#endif /* KSW2_WFA2_H_ */
