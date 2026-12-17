#include "qa16_x86.h"
#include <immintrin.h>
#include <stdlib.h>
#include <string.h>

int qa16_x86_available(void)
{
    const char *backend = getenv("LP16_LAPLACE_BACKEND");
    return backend && strcmp(backend, "avx2") == 0 &&
           __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

/* Column-major C=A*B for the short products in local expansion translation.
 * Their row counts are multiples of four and beta is zero. Larger products
 * are handled by the existing BLAS. */
__attribute__((target("avx2,fma")))
void qa16_x86_gemm(int32_t m, int32_t n, int32_t k, const double *a, int32_t lda, const double *b,
                   int32_t ldb, double *c, int32_t ldc)
{
    int32_t j = 0;
    /* The translation products have short inner dimensions. Four targets
     * reuse each 12-row block with twelve independent FMA accumulators.
     * Each output still visits the inner dimension in ascending order. */
    for (; j+3 < n; j += 4) {
        int32_t i = 0;
        for (; i+11 < m; i += 12) {
            __m256d sums[4][3] = {0};
            for (int32_t p = 0; p < k; ++p) {
                const double *col = a+(int64_t)p*lda+i;
                __m256d x = _mm256_loadu_pd(col);
                __m256d y = _mm256_loadu_pd(col+4);
                __m256d z = _mm256_loadu_pd(col+8);
                for (int t = 0; t < 4; ++t) {
                    __m256d right = _mm256_broadcast_sd(b+(int64_t)(j+t)*ldb+p);
                    sums[t][0] = _mm256_fmadd_pd(x, right, sums[t][0]);
                    sums[t][1] = _mm256_fmadd_pd(y, right, sums[t][1]);
                    sums[t][2] = _mm256_fmadd_pd(z, right, sums[t][2]);
                }
            }
            for (int t = 0; t < 4; ++t)
                for (int r = 0; r < 3; ++r)
                    _mm256_storeu_pd(c+(int64_t)(j+t)*ldc+i+4*r, sums[t][r]);
        }
        for (; i < m; i += 4) {
            __m256d sums[4] = {0};
            for (int32_t p = 0; p < k; ++p) {
                __m256d left = _mm256_loadu_pd(a+(int64_t)p*lda+i);
                for (int t = 0; t < 4; ++t)
                    sums[t] = _mm256_fmadd_pd(left, _mm256_broadcast_sd(b+(int64_t)(j+t)*ldb+p), sums[t]);
            }
            for (int t = 0; t < 4; ++t)
                _mm256_storeu_pd(c+(int64_t)(j+t)*ldc+i, sums[t]);
        }
    }
    for (; j+1 < n; j += 2) {
        for (int32_t i = 0; i < m; i += 4) {
            __m256d first = _mm256_setzero_pd(), second = _mm256_setzero_pd();
            const double *b0 = b+(int64_t)j*ldb, *b1 = b0+ldb;
            for (int32_t p = 0; p < k; ++p) {
                __m256d left = _mm256_loadu_pd(a+(int64_t)p*lda+i);
                first = _mm256_fmadd_pd(left, _mm256_broadcast_sd(b0+p), first);
                second = _mm256_fmadd_pd(left, _mm256_broadcast_sd(b1+p), second);
            }
            _mm256_storeu_pd(c+(int64_t)j*ldc+i, first);
            _mm256_storeu_pd(c+(int64_t)(j+1)*ldc+i, second);
        }
    }
    if (j < n) {
        for (int32_t i = 0; i < m; i += 4) {
            __m256d sum = _mm256_setzero_pd();
            for (int32_t p = 0; p < k; ++p) {
                const __m256d left = _mm256_loadu_pd(a+(int64_t)p*lda+i);
                sum = _mm256_fmadd_pd(left, _mm256_broadcast_sd(b+(int64_t)j*ldb+p), sum);
            }
            _mm256_storeu_pd(c+(int64_t)j*ldc+i, sum);
        }
    }
}
