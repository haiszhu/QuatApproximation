/* Order 4's small product in plain C. The fits decline, and the plain Fortran of quatapprox.f90 runs. orders/vr4.f90
 * has their arguments. */
#include <stdint.h>

/* c(ldc,n) = a(lda,k) b(ldb,n), m rows. */
void qa4_gemm_r64(int64_t m, int64_t n, int64_t k, const double *a, int64_t lda, const double *b, int64_t ldb, double *c, int64_t ldc)
{
    for (int64_t j = 0; j < n; ++j) {
        double *restrict out = c + j*ldc;
        for (int64_t i = 0; i < m; ++i) out[i] = 0;
        for (int64_t l = 0; l < k; ++l)
            for (int64_t i = 0; i < m; ++i) out[i] += a[i + l*lda]*b[l + j*ldb];
    }
}

#define DECLINE(name) int name(void) { return 1; }
DECLINE(qa4_lap3ddlp_build_fit)
DECLINE(qa4_lap3dslpn_build_fit)
DECLINE(qa4_lap3ddlp_build_fit_map)
DECLINE(qa4_sto3d_build_fit)
