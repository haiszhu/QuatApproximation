#ifndef QA16_NEON_TILE_H
#define QA16_NEON_TILE_H

#include <arm_neon.h>

/* Compute a (2*pairs) x cols tile of A*B in harmonic order. A and out
 * are column-major, B is row-major. The caller supplies complete tiles
 * and constant dimensions (pairs <= 6, even cols <= 8). When adding,
 * finish the dot product before combining it with the previous field. */
static inline __attribute__((always_inline))
void qa16_neon_tile_update(int pairs, int cols, int terms, const double *a, int lda,
                           const double *b, int ldb, double *out, int ldc, int add)
{
    float64x2_t acc[8][6] = {0};
    for (int k = 0; k < terms; ++k) {
        float64x2_t w[6];
        for (int i = 0; i < pairs; ++i) w[i] = vld1q_f64(a + k * lda + 2 * i);
        for (int j = 0; j < cols; j += 2) {
            const float64x2_t x = vld1q_f64(b + k * ldb + j);
            for (int i = 0; i < pairs; ++i) {
                acc[j][i] = vfmaq_laneq_f64(acc[j][i], w[i], x, 0);
                acc[j + 1][i] = vfmaq_laneq_f64(acc[j + 1][i], w[i], x, 1);
            }
        }
    }
    for (int j = 0; j < cols; ++j)
        for (int i = 0; i < pairs; ++i) {
            double *dst = out + j * ldc + 2 * i;
            vst1q_f64(dst, add ? vaddq_f64(vld1q_f64(dst), acc[j][i]) : acc[j][i]);
        }
}

static inline __attribute__((always_inline))
void qa16_neon_tile(int pairs, int cols, int terms, const double *a, int lda,
                    const double *b, int ldb, double *out, int ldc)
{
    qa16_neon_tile_update(pairs, cols, terms, a, lda, b, ldb, out, ldc, 0);
}

#endif
