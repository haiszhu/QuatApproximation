/* Quaternion LU factorization, adjoint solves and the compensated fit
 * residual on Apple ARM64.
 *
 * The factorization is the blocked algorithm of quaternion_factor in
 * quaternion_lu.f90: modulus pivoting with one common scale per column, right
 * division by the pivot, a unit-lower panel solve for U12 and the trailing
 * update A22 -= L21*U12 in quaternion order. Products accumulate as FMA
 * chains, one component at a time in left-factor order: the trailing update
 * runs on SME or, where qa16_arm_sme_available() answers 0, through dgemm, the
 * panel and the solves on NEON. Where a power of two gives an
 * exact reciprocal of the Fortran scale it replaces the division. Row
 * interchanges outside the current panel are applied once per panel, column by
 * column, which gives the same matrix as interchanging whole rows at once. */
#include <arm_neon.h>
#include <arm_sme.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "qa16_arm.h"

#define SME_TARGET __attribute__((target("sme2,sme-f64f64")))

extern void dgemm_(const char *, const char *, const int *, const int *, const int *, const double *,
                   const double *, const int *, const double *, const int *, const double *, double *, const int *);

/* Element (i,j) of component c in the Fortran array lu(n,n,4). */
#define LU(c, i, j) lu[((int64_t)(c) * n + (j)) * n + (i)]

/* ---- Quaternion products. ----
 * C -= A*B, component by component, as FMA chains in left-component order.
 * VS: A per row in vectors, B broadcast scalars. SV: A scalars, B vectors. */
#define QSUB_VS(C, A, B)                                                                       \
    do {                                                                                       \
        C[0] = vfmsq_n_f64(C[0], A[0], B[0]); C[0] = vfmaq_n_f64(C[0], A[1], B[1]);            \
        C[0] = vfmaq_n_f64(C[0], A[2], B[2]); C[0] = vfmaq_n_f64(C[0], A[3], B[3]);            \
        C[1] = vfmsq_n_f64(C[1], A[0], B[1]); C[1] = vfmsq_n_f64(C[1], A[1], B[0]);            \
        C[1] = vfmsq_n_f64(C[1], A[2], B[3]); C[1] = vfmaq_n_f64(C[1], A[3], B[2]);            \
        C[2] = vfmsq_n_f64(C[2], A[0], B[2]); C[2] = vfmaq_n_f64(C[2], A[1], B[3]);            \
        C[2] = vfmsq_n_f64(C[2], A[2], B[0]); C[2] = vfmsq_n_f64(C[2], A[3], B[1]);            \
        C[3] = vfmsq_n_f64(C[3], A[0], B[3]); C[3] = vfmsq_n_f64(C[3], A[1], B[2]);            \
        C[3] = vfmaq_n_f64(C[3], A[2], B[1]); C[3] = vfmsq_n_f64(C[3], A[3], B[0]);            \
    } while (0)
#define QSUB_SV(C, A, B)                                                                       \
    do {                                                                                       \
        C[0] = vfmsq_n_f64(C[0], B[0], A[0]); C[0] = vfmaq_n_f64(C[0], B[1], A[1]);            \
        C[0] = vfmaq_n_f64(C[0], B[2], A[2]); C[0] = vfmaq_n_f64(C[0], B[3], A[3]);            \
        C[1] = vfmsq_n_f64(C[1], B[1], A[0]); C[1] = vfmsq_n_f64(C[1], B[0], A[1]);            \
        C[1] = vfmsq_n_f64(C[1], B[3], A[2]); C[1] = vfmaq_n_f64(C[1], B[2], A[3]);            \
        C[2] = vfmsq_n_f64(C[2], B[2], A[0]); C[2] = vfmaq_n_f64(C[2], B[3], A[1]);            \
        C[2] = vfmsq_n_f64(C[2], B[0], A[2]); C[2] = vfmsq_n_f64(C[2], B[1], A[3]);            \
        C[3] = vfmsq_n_f64(C[3], B[3], A[0]); C[3] = vfmsq_n_f64(C[3], B[2], A[1]);            \
        C[3] = vfmaq_n_f64(C[3], B[1], A[2]); C[3] = vfmsq_n_f64(C[3], B[0], A[3]);            \
    } while (0)
/* Scalar C -= A*B in the same order. */
static inline void qsub(double c[4], const double a[4], const double b[4])
{
    c[0] = fma(-a[0], b[0], c[0]); c[0] = fma(a[1], b[1], c[0]); c[0] = fma(a[2], b[2], c[0]); c[0] = fma(a[3], b[3], c[0]);
    c[1] = fma(-a[0], b[1], c[1]); c[1] = fma(-a[1], b[0], c[1]); c[1] = fma(-a[2], b[3], c[1]); c[1] = fma(a[3], b[2], c[1]);
    c[2] = fma(-a[0], b[2], c[2]); c[2] = fma(a[1], b[3], c[2]); c[2] = fma(-a[2], b[0], c[2]); c[2] = fma(-a[3], b[1], c[2]);
    c[3] = fma(-a[0], b[3], c[3]); c[3] = fma(-a[1], b[2], c[3]); c[3] = fma(a[2], b[1], c[3]); c[3] = fma(-a[3], b[0], c[3]);
}
/* A*B for row vectors A and the broadcast quaternion B. */
#define QMUL_VS(R, A, B)                                                                       \
    do {                                                                                       \
        R[0] = vmulq_n_f64(A[0], B[0]); R[0] = vfmsq_n_f64(R[0], A[1], B[1]);                  \
        R[0] = vfmsq_n_f64(R[0], A[2], B[2]); R[0] = vfmsq_n_f64(R[0], A[3], B[3]);            \
        R[1] = vmulq_n_f64(A[0], B[1]); R[1] = vfmaq_n_f64(R[1], A[1], B[0]);                  \
        R[1] = vfmaq_n_f64(R[1], A[2], B[3]); R[1] = vfmsq_n_f64(R[1], A[3], B[2]);            \
        R[2] = vmulq_n_f64(A[0], B[2]); R[2] = vfmsq_n_f64(R[2], A[1], B[3]);                  \
        R[2] = vfmaq_n_f64(R[2], A[2], B[0]); R[2] = vfmaq_n_f64(R[2], A[3], B[1]);            \
        R[3] = vmulq_n_f64(A[0], B[3]); R[3] = vfmaq_n_f64(R[3], A[1], B[2]);                  \
        R[3] = vfmsq_n_f64(R[3], A[2], B[1]); R[3] = vfmaq_n_f64(R[3], A[3], B[0]);            \
    } while (0)
static inline void qmul(double r[4], const double a[4], const double b[4])
{
    r[0] = a[0] * b[0]; r[0] = fma(-a[1], b[1], r[0]); r[0] = fma(-a[2], b[2], r[0]); r[0] = fma(-a[3], b[3], r[0]);
    r[1] = a[0] * b[1]; r[1] = fma(a[1], b[0], r[1]); r[1] = fma(a[2], b[3], r[1]); r[1] = fma(-a[3], b[2], r[1]);
    r[2] = a[0] * b[2]; r[2] = fma(-a[1], b[3], r[2]); r[2] = fma(a[2], b[0], r[2]); r[2] = fma(a[3], b[1], r[2]);
    r[3] = a[0] * b[3]; r[3] = fma(a[1], b[2], r[3]); r[3] = fma(-a[2], b[1], r[3]); r[3] = fma(a[3], b[0], r[3]);
}

static int any_nonfinite(const double *v, int64_t count)
{
    const uint64x2_t mask = vdupq_n_u64(0x7ff0000000000000ull);
    uint64x2_t flag = vdupq_n_u64(0);
    int64_t i = 0;
    for (; i + 2 <= count; i += 2)
        flag = vorrq_u64(flag, vceqq_u64(vandq_u64(vld1q_u64((const uint64_t *)(v + i)), mask), mask));
    int result = (vgetq_lane_u64(flag, 0) | vgetq_lane_u64(flag, 1)) != 0;
    for (; i < count; ++i) result |= !isfinite(v[i]);
    return result;
}

static double max_abs(const double *x, int64_t len)
{
    float64x2_t m0 = vdupq_n_f64(0.0), m1 = vdupq_n_f64(0.0);
    int64_t i = 0;
    for (; i + 4 <= len; i += 4) {
        m0 = vmaxq_f64(m0, vabsq_f64(vld1q_f64(x + i)));
        m1 = vmaxq_f64(m1, vabsq_f64(vld1q_f64(x + i + 2)));
    }
    for (; i + 2 <= len; i += 2) m0 = vmaxq_f64(m0, vabsq_f64(vld1q_f64(x + i)));
    double m = vmaxvq_f64(vmaxq_f64(m0, m1));
    if (i < len && fabs(x[i]) > m) m = fabs(x[i]);
    return m;
}

/* 2^-e for x = f*2^e with f in [0.5,1): an exact reciprocal scale for x. Zero
 * when the power is outside the safe range and the caller must divide. */
static double power_scale(double x)
{
    int e;
    frexp(x, &e);
    return (e < -1000 || e > 1000) ? 0.0 : ldexp(1.0, -e);
}

/* ---- Panel factorization. ---- */

/* Factor column k of the panel ending at column l. Interchanges apply to the
 * panel columns only. Returns nonzero when the column is zero. */
static int factor_column(int64_t n, double *lu, int64_t k, int64_t f, int64_t l, int32_t *pivots,
                         double *scores)
{
    const int64_t len = n - k;
    double scale = 0.0;
    for (int c = 0; c < 4; ++c) {
        const double m = max_abs(&LU(c, k, k), len);
        if (m > scale) scale = m;
    }
    if (scale == 0.0) return 1;

    /* Squared moduli under one common scale; the first largest is the pivot. */
    const double *x0 = &LU(0, k, k), *x1 = &LU(1, k, k), *x2 = &LU(2, k, k), *x3 = &LU(3, k, k);
    const double s = power_scale(scale);
    int64_t i = 0;
    if (s != 0.0) {
        for (; i + 2 <= len; i += 2) {
            const float64x2_t v0 = vmulq_n_f64(vld1q_f64(x0 + i), s), v1 = vmulq_n_f64(vld1q_f64(x1 + i), s);
            const float64x2_t v2 = vmulq_n_f64(vld1q_f64(x2 + i), s), v3 = vmulq_n_f64(vld1q_f64(x3 + i), s);
            float64x2_t sum = vaddq_f64(vmulq_f64(v0, v0), vmulq_f64(v1, v1));
            sum = vaddq_f64(vaddq_f64(sum, vmulq_f64(v2, v2)), vmulq_f64(v3, v3));
            vst1q_f64(scores + i, sum);
        }
        for (; i < len; ++i) {
            const double v0 = x0[i] * s, v1 = x1[i] * s, v2 = x2[i] * s, v3 = x3[i] * s;
            scores[i] = ((v0 * v0 + v1 * v1) + v2 * v2) + v3 * v3;
        }
    } else {
        for (; i < len; ++i) {
            const double v0 = x0[i] / scale, v1 = x1[i] / scale, v2 = x2[i] / scale, v3 = x3[i] / scale;
            scores[i] = ((v0 * v0 + v1 * v1) + v2 * v2) + v3 * v3;
        }
    }
    int64_t best = 0;
    for (i = 1; i < len; ++i)
        if (scores[i] > scores[best]) best = i;
    const int64_t p = k + best;
    pivots[k] = (int32_t)(p + 1);
    if (p != k)
        for (int c = 0; c < 4; ++c)
            for (int64_t j = f; j <= l; ++j) {
                const double t = LU(c, k, j);
                LU(c, k, j) = LU(c, p, j);
                LU(c, p, j) = t;
            }

    /* Right division by the pivot, scaled to avoid overflow in its modulus. */
    double pivot[4], scaled[4], inverse[4];
    double pivot_scale = 0.0;
    for (int c = 0; c < 4; ++c) {
        pivot[c] = LU(c, k, k);
        if (fabs(pivot[c]) > pivot_scale) pivot_scale = fabs(pivot[c]);
    }
    const double ps = power_scale(pivot_scale);
    for (int c = 0; c < 4; ++c) scaled[c] = ps != 0.0 ? pivot[c] * ps : pivot[c] / pivot_scale;
    const double modulus = ((scaled[0] * scaled[0] + scaled[1] * scaled[1]) + scaled[2] * scaled[2]) + scaled[3] * scaled[3];
    inverse[0] = scaled[0] / modulus;
    for (int c = 1; c < 4; ++c) inverse[c] = -scaled[c] / modulus;

    /* Scale column k below the pivot and apply it to the rest of the panel. */
    const int64_t width = l - k;
    double upper[64][4];
    double (*u)[4] = width <= 64 ? upper : malloc((size_t)width * sizeof *u);
    for (int64_t j = 0; j < width; ++j)
        for (int c = 0; c < 4; ++c) u[j][c] = LU(c, k, k + 1 + j);
    double *col[4], *dst[4];
    for (int c = 0; c < 4; ++c) col[c] = &LU(c, 0, k);
    i = k + 1;
    for (; i + 2 <= n; i += 2) {
        float64x2_t a[4], r[4];
        for (int c = 0; c < 4; ++c) {
            a[c] = vld1q_f64(col[c] + i);
            a[c] = ps != 0.0 ? vmulq_n_f64(a[c], ps) : vdivq_f64(a[c], vdupq_n_f64(pivot_scale));
        }
        QMUL_VS(r, a, inverse);
        for (int c = 0; c < 4; ++c) vst1q_f64(col[c] + i, r[c]);
        for (int64_t j = 0; j < width; ++j) {
            float64x2_t v[4];
            for (int c = 0; c < 4; ++c) {
                dst[c] = &LU(c, i, k + 1 + j);
                v[c] = vld1q_f64(dst[c]);
            }
            QSUB_VS(v, r, u[j]);
            for (int c = 0; c < 4; ++c) vst1q_f64(dst[c], v[c]);
        }
    }
    for (; i < n; ++i) {
        double a[4], r[4];
        for (int c = 0; c < 4; ++c) a[c] = ps != 0.0 ? col[c][i] * ps : col[c][i] / pivot_scale;
        qmul(r, a, inverse);
        for (int c = 0; c < 4; ++c) col[c][i] = r[c];
        for (int64_t j = 0; j < width; ++j) {
            double v[4];
            for (int c = 0; c < 4; ++c) v[c] = LU(c, i, k + 1 + j);
            qsub(v, r, u[j]);
            for (int c = 0; c < 4; ++c) LU(c, i, k + 1 + j) = v[c];
        }
    }
    if (u != upper) free(u);
    return 0;
}

/* Interchanges of columns f..last of the panel, applied to every column
 * outside [f, l]. */
static void apply_interchanges(int64_t n, double *lu, const int32_t *pivots, int64_t f, int64_t last, int64_t l)
{
    for (int c = 0; c < 4; ++c)
        for (int64_t j = 0; j < n; ++j) {
            if (j == f) j = l + 1;
            if (j >= n) break;
            double *x = &LU(c, 0, j);
            for (int64_t k = f; k <= last; ++k) {
                const int64_t p = pivots[k] - 1;
                if (p != k) {
                    const double t = x[k];
                    x[k] = x[p];
                    x[p] = t;
                }
            }
        }
}

/* ---- Trailing update on SME. ----
 * C_c(i,j) -= sum over k and left components of A_left(i,k)*B_right(k,j) for
 * the quaternion product, right = left ^ c. Tile 2c+h holds component c of
 * rows i0+8h..i0+8h+7 and columns j0..j0+7. A is column-major (one plane per
 * component), B row-major, C column-major. */
#define MOP(op, c, left, right)                                                                \
    op(2 * (c), rows0, cols, a##left##0, b##right);                                            \
    op(2 * (c) + 1, rows1, cols, a##left##1, b##right);
#define FOR_TILES(X) X(0, 0) X(0, 1) X(1, 0) X(1, 1) X(2, 0) X(2, 1) X(3, 0) X(3, 1)

SME_TARGET __arm_locally_streaming __arm_new("za")
static void trailing_update(int64_t t, int64_t w, const double *A, int64_t lda, int64_t a_plane,
                            const double *B, int64_t ldb, int64_t b_plane, double *C, int64_t ldc,
                            int64_t c_plane)
{
    for (int64_t j0 = 0; j0 < t; j0 += 8) {
        const svbool_t cols = svwhilelt_b64(j0, t);
        const int64_t ncols = t - j0 < 8 ? t - j0 : 8;
        for (int64_t i0 = 0; i0 < t; i0 += 16) {
            const svbool_t rows0 = svwhilelt_b64(i0, t), rows1 = svwhilelt_b64(i0 + 8, t);
#define LOAD_TILE(c, h)                                                                        \
            for (int64_t s = 0; s < ncols; ++s)                                                \
                svld1_ver_za64(2 * (c) + (h), (uint32_t)s, rows##h,                            \
                               C + (c) * c_plane + (j0 + s) * ldc + i0 + 8 * (h));
            FOR_TILES(LOAD_TILE)
#undef LOAD_TILE
            const double *a = A + i0, *b = B + j0;
            for (int64_t k = 0; k < w; ++k) {
                const svfloat64_t a00 = svld1_f64(rows0, a), a01 = svld1_f64(rows1, a + 8);
                const svfloat64_t a10 = svld1_f64(rows0, a + a_plane), a11 = svld1_f64(rows1, a + a_plane + 8);
                const svfloat64_t a20 = svld1_f64(rows0, a + 2 * a_plane), a21 = svld1_f64(rows1, a + 2 * a_plane + 8);
                const svfloat64_t a30 = svld1_f64(rows0, a + 3 * a_plane), a31 = svld1_f64(rows1, a + 3 * a_plane + 8);
                const svfloat64_t b0 = svld1_f64(cols, b), b1 = svld1_f64(cols, b + b_plane);
                const svfloat64_t b2 = svld1_f64(cols, b + 2 * b_plane), b3 = svld1_f64(cols, b + 3 * b_plane);
                MOP(svmops_za64_f64_m, 0, 0, 0) MOP(svmops_za64_f64_m, 1, 0, 1)
                MOP(svmops_za64_f64_m, 2, 0, 2) MOP(svmops_za64_f64_m, 3, 0, 3)
                MOP(svmopa_za64_f64_m, 0, 1, 1) MOP(svmops_za64_f64_m, 1, 1, 0)
                MOP(svmopa_za64_f64_m, 2, 1, 3) MOP(svmops_za64_f64_m, 3, 1, 2)
                MOP(svmopa_za64_f64_m, 0, 2, 2) MOP(svmops_za64_f64_m, 1, 2, 3)
                MOP(svmops_za64_f64_m, 2, 2, 0) MOP(svmopa_za64_f64_m, 3, 2, 1)
                MOP(svmopa_za64_f64_m, 0, 3, 3) MOP(svmopa_za64_f64_m, 1, 3, 2)
                MOP(svmops_za64_f64_m, 2, 3, 1) MOP(svmops_za64_f64_m, 3, 3, 0)
                a += lda;
                b += ldb;
            }
#define STORE_TILE(c, h)                                                                       \
            for (int64_t s = 0; s < ncols; ++s)                                                \
                svst1_ver_za64(2 * (c) + (h), (uint32_t)s, rows##h,                            \
                               C + (c) * c_plane + (j0 + s) * ldc + i0 + 8 * (h));
            FOR_TILES(STORE_TILE)
#undef STORE_TILE
        }
    }
}

/* ---- Factorization. ---- */

int qa16_arm_quaternion_factor(int32_t n32, double *lu, int32_t *pivots, int32_t block_size)
{
    const int64_t n = n32;
    if (n <= 0) return 0;
    if (any_nonfinite(lu, 4 * n * n)) return -1;
    const int64_t step = block_size < 1 ? 1 : block_size;
    double *work = malloc((size_t)(n + 4 * step * n) * sizeof(double));
    if (!work) return -1;
    double *scores = work, *panel = work + n;
    int info = 0;
    for (int64_t f = 0; f < n && !info; f += step) {
        const int64_t l = (f + step < n ? f + step : n) - 1, w = l - f + 1;
        int64_t last = l;
        for (int64_t k = f; k <= l; ++k)
            if (factor_column(n, lu, k, f, l, pivots, scores)) {
                info = (int)(k + 1);
                last = k - 1;
                break;
            }
        apply_interchanges(n, lu, pivots, f, last, l);
        const int64_t t = n - l - 1;
        if (info || t == 0) continue;

        /* U12 = L11^-1 A12 in row-major panel rows, one plane per component. */
        const int64_t plane = w * t;
        for (int c = 0; c < 4; ++c)
            for (int64_t r = 0; r < w; ++r)
                for (int64_t j = 0; j < t; ++j) panel[c * plane + r * t + j] = LU(c, f + r, l + 1 + j);
        for (int64_t r = 1; r < w; ++r)
            for (int64_t h = 0; h < r; ++h) {
                const double a[4] = {LU(0, f + r, f + h), LU(1, f + r, f + h), LU(2, f + r, f + h), LU(3, f + r, f + h)};
                double *dst = panel + r * t, *src = panel + h * t;
                int64_t j = 0;
                for (; j + 2 <= t; j += 2) {
                    float64x2_t v[4], b[4];
                    for (int c = 0; c < 4; ++c) {
                        v[c] = vld1q_f64(dst + c * plane + j);
                        b[c] = vld1q_f64(src + c * plane + j);
                    }
                    QSUB_SV(v, a, b);
                    for (int c = 0; c < 4; ++c) vst1q_f64(dst + c * plane + j, v[c]);
                }
                for (; j < t; ++j) {
                    double v[4], b[4];
                    for (int c = 0; c < 4; ++c) {
                        v[c] = dst[c * plane + j];
                        b[c] = src[c * plane + j];
                    }
                    qsub(v, a, b);
                    for (int c = 0; c < 4; ++c) dst[c * plane + j] = v[c];
                }
            }
        for (int c = 0; c < 4; ++c)
            for (int64_t r = 0; r < w; ++r)
                for (int64_t j = 0; j < t; ++j) LU(c, f + r, l + 1 + j) = panel[c * plane + r * t + j];

        if (qa16_arm_sme_available()) {
            const uint64_t flags = qa16_arm_read_fpsr();
            trailing_update(t, w, &LU(0, l + 1, f), n, n * n, panel, t, plane, &LU(0, l + 1, l + 1), n, n * n);
            qa16_arm_write_fpsr(flags);
        } else {
            /* The same sixteen component products, right = left ^ c, through dgemm:
             * the panel's rows are the columns of its transposed right factor. */
            static const double sign[4][4] = {{-1, 1, 1, 1}, {-1, -1, -1, 1}, {-1, 1, -1, -1}, {-1, -1, 1, -1}};
            const int order = (int)n, trailing = (int)t, width = (int)w;
            const double one = 1;
            for (int c = 0; c < 4; ++c)
                for (int left = 0; left < 4; ++left)
                    dgemm_("N", "T", &trailing, &trailing, &width, &sign[c][left], &LU(left, l + 1, f), &order,
                           panel + (left ^ c) * plane, &trailing, &one, &LU(c, l + 1, l + 1), &order);
        }
    }
    free(work);
    return info;
}

/* ---- Adjoint solves. ---- */

/* sum over j of conj(a_j)*b_j for quaternion columns a and b of length len,
 * with planes a + c*a_plane and b + c*b_plane. */
static void conjugate_dot(const double *a, int64_t a_plane, const double *b, int64_t b_plane, int64_t len,
                          double out[4])
{
    float64x2_t acc[4][4];
    for (int v = 0; v < 4; ++v)
        for (int c = 0; c < 4; ++c) acc[v][c] = vdupq_n_f64(0.0);
    int64_t j = 0;
#define CONJ_STEP(v, offset)                                                                   \
    do {                                                                                       \
        float64x2_t x[4], y[4];                                                                \
        for (int c = 0; c < 4; ++c) {                                                          \
            x[c] = vld1q_f64(a + c * a_plane + j + (offset));                                  \
            y[c] = vld1q_f64(b + c * b_plane + j + (offset));                                  \
        }                                                                                      \
        acc[v][0] = vfmaq_f64(acc[v][0], x[0], y[0]); acc[v][0] = vfmaq_f64(acc[v][0], x[1], y[1]); \
        acc[v][0] = vfmaq_f64(acc[v][0], x[2], y[2]); acc[v][0] = vfmaq_f64(acc[v][0], x[3], y[3]); \
        acc[v][1] = vfmaq_f64(acc[v][1], x[0], y[1]); acc[v][1] = vfmsq_f64(acc[v][1], x[1], y[0]); \
        acc[v][1] = vfmsq_f64(acc[v][1], x[2], y[3]); acc[v][1] = vfmaq_f64(acc[v][1], x[3], y[2]); \
        acc[v][2] = vfmaq_f64(acc[v][2], x[0], y[2]); acc[v][2] = vfmaq_f64(acc[v][2], x[1], y[3]); \
        acc[v][2] = vfmsq_f64(acc[v][2], x[2], y[0]); acc[v][2] = vfmsq_f64(acc[v][2], x[3], y[1]); \
        acc[v][3] = vfmaq_f64(acc[v][3], x[0], y[3]); acc[v][3] = vfmsq_f64(acc[v][3], x[1], y[2]); \
        acc[v][3] = vfmaq_f64(acc[v][3], x[2], y[1]); acc[v][3] = vfmsq_f64(acc[v][3], x[3], y[0]); \
    } while (0)
    for (; j + 8 <= len; j += 8) {
        CONJ_STEP(0, 0);
        CONJ_STEP(1, 2);
        CONJ_STEP(2, 4);
        CONJ_STEP(3, 6);
    }
    for (; j + 2 <= len; j += 2) CONJ_STEP(0, 0);
#undef CONJ_STEP
    for (int c = 0; c < 4; ++c)
        out[c] = vaddvq_f64(vaddq_f64(vaddq_f64(acc[0][c], acc[1][c]), vaddq_f64(acc[2][c], acc[3][c])));
    for (; j < len; ++j) {
        const double x[4] = {a[j], a[a_plane + j], a[2 * a_plane + j], a[3 * a_plane + j]};
        const double y[4] = {b[j], b[b_plane + j], b[2 * b_plane + j], b[3 * b_plane + j]};
        out[0] = fma(x[0], y[0], out[0]); out[0] = fma(x[1], y[1], out[0]);
        out[0] = fma(x[2], y[2], out[0]); out[0] = fma(x[3], y[3], out[0]);
        out[1] = fma(x[0], y[1], out[1]); out[1] = fma(-x[1], y[0], out[1]);
        out[1] = fma(-x[2], y[3], out[1]); out[1] = fma(x[3], y[2], out[1]);
        out[2] = fma(x[0], y[2], out[2]); out[2] = fma(x[1], y[3], out[2]);
        out[2] = fma(-x[2], y[0], out[2]); out[2] = fma(-x[3], y[1], out[2]);
        out[3] = fma(x[0], y[3], out[3]); out[3] = fma(-x[1], y[2], out[3]);
        out[3] = fma(x[2], y[1], out[3]); out[3] = fma(-x[3], y[0], out[3]);
    }
}

/* Fortran exponent(): x = f*2^e with f in [0.5,1), and 0 for x = 0. */
static inline int fortran_exponent(double x)
{
    uint64_t bits;
    memcpy(&bits, &x, sizeof bits);
    const int biased = (int)((bits >> 52) & 0x7ff);
    if (biased != 0) return biased - 1022;
    int e = 0;
    frexp(x, &e);
    return e;
}

/* Fortran scale(): x*2^e, correctly rounded. */
static inline double fortran_scale(double x, int e)
{
    if (e >= -1022 && e <= 1023) {
        const uint64_t bits = (uint64_t)(e + 1023) << 52;
        double power;
        memcpy(&power, &bits, sizeof power);
        return x * power;
    }
    return ldexp(x, e);
}

void qa16_arm_quaternion_solve_adjoint(int32_t n32, const double *lu, const int32_t *pivots, double *rhs)
{
    const int64_t n = n32;
    const int64_t plane = n * n;
    /* P*A = L*U gives A^H = U^H*L^H*P. Solve with U^H, then with L^H. */
    for (int64_t i = 0; i < n; ++i) {
        double dot[4] = {0.0, 0.0, 0.0, 0.0}, value[4], pivot[4], scaled[4], quotient[4], r[4];
        conjugate_dot(&LU(0, 0, i), plane, rhs, n, i, dot);
        for (int c = 0; c < 4; ++c) value[c] = rhs[c * n + i] - dot[c];
        double pivot_max = 0.0, value_max = 0.0;
        for (int c = 0; c < 4; ++c) {
            pivot[c] = LU(c, i, i);
            if (fabs(pivot[c]) > pivot_max) pivot_max = fabs(pivot[c]);
            if (fabs(value[c]) > value_max) value_max = fabs(value[c]);
        }
        /* Power-of-two scaling as in the Fortran solve. */
        const int pivot_exponent = fortran_exponent(pivot_max), value_exponent = fortran_exponent(value_max);
        for (int c = 0; c < 4; ++c) {
            scaled[c] = fortran_scale(pivot[c], -pivot_exponent);
            value[c] = fortran_scale(value[c], -value_exponent);
        }
        const double modulus = ((scaled[0] * scaled[0] + scaled[1] * scaled[1]) + scaled[2] * scaled[2]) + scaled[3] * scaled[3];
        for (int c = 0; c < 4; ++c) quotient[c] = scaled[c] / modulus;
        r[0] = ((quotient[0] * value[0] - quotient[1] * value[1]) - quotient[2] * value[2]) - quotient[3] * value[3];
        r[1] = ((quotient[0] * value[1] + quotient[1] * value[0]) + quotient[2] * value[3]) - quotient[3] * value[2];
        r[2] = ((quotient[0] * value[2] - quotient[1] * value[3]) + quotient[2] * value[0]) + quotient[3] * value[1];
        r[3] = ((quotient[0] * value[3] + quotient[1] * value[2]) - quotient[2] * value[1]) + quotient[3] * value[0];
        for (int c = 0; c < 4; ++c) rhs[c * n + i] = fortran_scale(r[c], value_exponent - pivot_exponent);
    }
    for (int64_t i = n - 1; i >= 0; --i) {
        double dot[4] = {0.0, 0.0, 0.0, 0.0};
        conjugate_dot(&LU(0, i + 1, i), plane, rhs + i + 1, n, n - 1 - i, dot);
        for (int c = 0; c < 4; ++c) rhs[c * n + i] -= dot[c];
    }
    for (int64_t i = n - 1; i >= 0; --i) {
        const int64_t p = pivots[i] - 1;
        for (int c = 0; c < 4; ++c) {
            const double t = rhs[c * n + i];
            rhs[c * n + i] = rhs[c * n + p];
            rhs[c * n + p] = t;
        }
    }
}

/* ---- Compensated residual. ----
 * high <- high - md*x as high+low, with the FMA product error and TwoSum per
 * term in column order: the operations of the Fortran loop, row by row, so
 * the result is bitwise the same. The product error fma(-m,x,-product) enters
 * as sum_error - fma(m,x,product): the same value, and a zero of either sign
 * gives the same sum because sum_error is never -0. Diagonal blocks of order
 * nblock that are exactly zero contribute nothing when x is finite and are
 * skipped. */
#define RESIDUAL_TERM(h, lo, m)                                                                \
    do {                                                                                       \
        const float64x2_t product = vmulq_f64(m, negative_x);                                  \
        const float64x2_t next = vaddq_f64(h, product);                                        \
        const float64x2_t part = vsubq_f64(next, h);                                           \
        const float64x2_t sum_error = vaddq_f64(vsubq_f64(h, vsubq_f64(next, part)), vsubq_f64(product, part)); \
        const float64x2_t rounding = vfmaq_f64(product, m, positive_x);                        \
        lo = vaddq_f64(lo, vsubq_f64(sum_error, rounding));                                    \
        h = next;                                                                              \
    } while (0)

/* Whether every entry of the diagonal block is +0 or -0; count is a multiple of 8. */
static int block_is_zero(int64_t n, const double *md, int64_t first, int64_t count)
{
    for (int64_t j = first; j < first + count; ++j) {
        const uint64_t *col = (const uint64_t *)(md + j * n + first);
        uint64x2_t a0 = vdupq_n_u64(0), a1 = a0, a2 = a0, a3 = a0;
        for (int64_t i = 0; i < count; i += 8) {
            a0 = vorrq_u64(a0, vshlq_n_u64(vld1q_u64(col + i), 1));
            a1 = vorrq_u64(a1, vshlq_n_u64(vld1q_u64(col + i + 2), 1));
            a2 = vorrq_u64(a2, vshlq_n_u64(vld1q_u64(col + i + 4), 1));
            a3 = vorrq_u64(a3, vshlq_n_u64(vld1q_u64(col + i + 6), 1));
        }
        const uint64x2_t any = vorrq_u64(vorrq_u64(a0, a1), vorrq_u64(a2, a3));
        if (vgetq_lane_u64(any, 0) | vgetq_lane_u64(any, 1)) return 0;
    }
    return 1;
}

void qa16_arm_compensated_residual(int64_t n, int64_t nblock, const double *md, const double *x, double *high)
{
    int zero[64] = {0};
    const int64_t blocks = nblock > 0 && nblock % 8 == 0 && n % nblock == 0 && n / nblock <= 64 ? n / nblock : 0;
    if (blocks && !any_nonfinite(x, n))
        for (int64_t b = 0; b < blocks; ++b) zero[b] = block_is_zero(n, md, b * nblock, nblock);
    int64_t i0 = 0;
    for (; i0 + 8 <= n; i0 += 8) {
        float64x2_t h0 = vld1q_f64(high + i0), h1 = vld1q_f64(high + i0 + 2);
        float64x2_t h2 = vld1q_f64(high + i0 + 4), h3 = vld1q_f64(high + i0 + 6);
        float64x2_t l0 = vdupq_n_f64(0.0), l1 = l0, l2 = l0, l3 = l0;
        int64_t skip_first = n, skip_last = n;
        if (blocks && zero[i0 / nblock]) {
            skip_first = (i0 / nblock) * nblock;
            skip_last = skip_first + nblock;
        }
        for (int64_t j = 0; j < n; ++j) {
            if (j == skip_first) {
                j = skip_last - 1;
                continue;
            }
            const float64x2_t positive_x = vdupq_n_f64(x[j]), negative_x = vdupq_n_f64(-x[j]);
            const double *col = md + j * n + i0;
            const float64x2_t m0 = vld1q_f64(col), m1 = vld1q_f64(col + 2);
            const float64x2_t m2 = vld1q_f64(col + 4), m3 = vld1q_f64(col + 6);
            RESIDUAL_TERM(h0, l0, m0);
            RESIDUAL_TERM(h1, l1, m1);
            RESIDUAL_TERM(h2, l2, m2);
            RESIDUAL_TERM(h3, l3, m3);
        }
        vst1q_f64(high + i0, vaddq_f64(h0, l0));
        vst1q_f64(high + i0 + 2, vaddq_f64(h1, l1));
        vst1q_f64(high + i0 + 4, vaddq_f64(h2, l2));
        vst1q_f64(high + i0 + 6, vaddq_f64(h3, l3));
    }
    for (; i0 < n; ++i0) {
        double h = high[i0], lo = 0.0;
        for (int64_t j = 0; j < n; ++j) {
            const double m = md[j * n + i0];
            const double product = -m * x[j];
            const double next = h + product;
            const double part = next - h;
            const double sum_error = (h - (next - part)) + (product - part);
            lo = lo + (fma(-m, x[j], -product) + sum_error);
            h = next;
        }
        high[i0] = h + lo;
    }
}

/* ---- VR16 triangular blocks on NEON. ----
 * Keep eight right-hand sides of one row in registers across the entire
 * dot product. The inverse pivots for the upper block are scaled in Fortran. */
void qa16_arm_quaternion_leaf(int32_t first, int32_t last, const double *restrict lu, double *restrict rhs,
                               const double *restrict inverse)
{
    enum { n = 136, plane = n * n };
    const int lower = inverse == NULL;
    const int step = lower ? 1 : -1;
    const int stop = lower ? last : first - 1;
    for (int i = lower ? first + 1 : last - 1; i != stop; i += step) {
        const int from = lower ? first : i + 1, to = lower ? i : last;
        double *row = rhs + i * n;
        for (int t = 0; t < n; t += 8) {
            float64x2_t value[4][4];
            #pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k)
                for (int c = 0; c < 4; ++c)
                    value[k][c] = vld1q_f64(row + c * plane + t + 2 * k);

            #pragma clang loop unroll(disable)
            for (int j = from; j < to; ++j) {
                const double a[4] = {LU(0, i, j), LU(1, i, j), LU(2, i, j), LU(3, i, j)};
                const double *solved = rhs + j * n + t;
                #pragma clang loop unroll(full)
                for (int k = 0; k < 4; ++k) {
                    float64x2_t b[4];
                    for (int c = 0; c < 4; ++c) b[c] = vld1q_f64(solved + c * plane + 2 * k);
                    QSUB_SV(value[k], a, b);
                }
            }

            #pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                if (!lower) {
                    /* Left division via 0 - (-inverse) * value. */
                    const double *q = inverse + 4 * (i - first);
                    const double a[4] = {-q[0], -q[1], -q[2], -q[3]};
                    float64x2_t result[4] = {0};
                    QSUB_SV(result, a, value[k]);
                    for (int c = 0; c < 4; ++c) value[k][c] = result[c];
                }
                for (int c = 0; c < 4; ++c)
                    vst1q_f64(row + c * plane + t + 2 * k, value[k][c]);
            }
        }
    }
}

/* The RHS blocks are contiguous. LU blocks retain their column stride. */
void qa16_arm_pack_pair(int32_t rows, int32_t cols, int32_t ld, int32_t ldp, const double *restrict a,
                        const double *restrict b, double *restrict plus, double *restrict minus)
{
    int64_t count = rows;
    if (rows == ld && rows == ldp) {
        count *= cols;
        cols = 1;
    }
    for (int64_t j = 0; j < cols; ++j) {
        int64_t i = 0;
        #pragma clang loop unroll_count(4)
        for (; i + 4 <= count; i += 4) {
            for (int k = 0; k < 4; k += 2) {
                const float64x2_t x = vld1q_f64(a + j * ld + i + k);
                const float64x2_t y = vld1q_f64(b + j * ld + i + k);
                vst1q_f64(plus + j * ldp + i + k, vaddq_f64(x, y));
                vst1q_f64(minus + j * ldp + i + k, vsubq_f64(x, y));
            }
        }
        for (; i < count; ++i) {
            plus[j * ldp + i] = a[j * ld + i] + b[j * ld + i];
            minus[j * ldp + i] = a[j * ld + i] - b[j * ld + i];
        }
    }
}

/* ---- Batched solves on SME. ----
 * quaternion_solve in quaternion_lu.f90 for nrhs right-hand sides
 * rhs(nrhs,n,4): the interchanges, x_i -= L(i,j)*x_j for j < i, then
 * x_i = U(i,i)^-1 (x_i - sum over j > i of U(i,j)*x_j). Eight right-hand sides
 * at a time are held in the eight FP64 tiles, sixteen rows i per pass: tile
 * 2c+h holds component c of rows i0+8h..i0+8h+7, horizontal slices along the
 * right-hand sides. Each pass first subtracts the rows already solved, then
 * solves its own rows one by one, reading each finished row out of ZA and
 * applying it as a rank-one update to the rows that remain. */
#define SOLVE_MOP(c, left, right, op)                                                          \
    op(2 * (c), p0, cols, a##left##0, b##right);                                               \
    op(2 * (c) + 1, p1, cols, a##left##1, b##right);
#define SOLVE_PRODUCT                                                                          \
    SOLVE_MOP(0, 0, 0, svmops_za64_f64_m) SOLVE_MOP(1, 0, 1, svmops_za64_f64_m)               \
    SOLVE_MOP(2, 0, 2, svmops_za64_f64_m) SOLVE_MOP(3, 0, 3, svmops_za64_f64_m)               \
    SOLVE_MOP(0, 1, 1, svmopa_za64_f64_m) SOLVE_MOP(1, 1, 0, svmops_za64_f64_m)               \
    SOLVE_MOP(2, 1, 3, svmopa_za64_f64_m) SOLVE_MOP(3, 1, 2, svmops_za64_f64_m)               \
    SOLVE_MOP(0, 2, 2, svmopa_za64_f64_m) SOLVE_MOP(1, 2, 3, svmops_za64_f64_m)               \
    SOLVE_MOP(2, 2, 0, svmops_za64_f64_m) SOLVE_MOP(3, 2, 1, svmopa_za64_f64_m)               \
    SOLVE_MOP(0, 3, 3, svmopa_za64_f64_m) SOLVE_MOP(1, 3, 2, svmopa_za64_f64_m)               \
    SOLVE_MOP(2, 3, 1, svmops_za64_f64_m) SOLVE_MOP(3, 3, 0, svmops_za64_f64_m)
/* Column j of the factor, rows i0..i0+15, component by component. */
#define SOLVE_COLUMN(j)                                                                        \
    const double *col = lu + (j) * n + i0;                                                     \
    const svfloat64_t a00 = svld1_f64(p0, col), a01 = svld1_f64(p1, col + 8);                  \
    const svfloat64_t a10 = svld1_f64(p0, col + plane_lu), a11 = svld1_f64(p1, col + plane_lu + 8); \
    const svfloat64_t a20 = svld1_f64(p0, col + 2 * plane_lu), a21 = svld1_f64(p1, col + 2 * plane_lu + 8); \
    const svfloat64_t a30 = svld1_f64(p0, col + 3 * plane_lu), a31 = svld1_f64(p1, col + 3 * plane_lu + 8);
#define SOLVE_LOAD_ROW(t, h)                                                                   \
    for (int64_t s = 0; s < 8 && i0 + 8 * (h) + s < n; ++s)                                    \
        svld1_hor_za64(t, (uint32_t)s, cols, x + (t / 2) * plane + (i0 + 8 * (h) + s) * nrhs);
#define SOLVE_READ(h, s, v0, v1, v2, v3)                                                       \
    v0 = svread_hor_za64_f64_m(svdup_f64(0), cols, 0 + (h), s);                                \
    v1 = svread_hor_za64_f64_m(svdup_f64(0), cols, 2 + (h), s);                                \
    v2 = svread_hor_za64_f64_m(svdup_f64(0), cols, 4 + (h), s);                                \
    v3 = svread_hor_za64_f64_m(svdup_f64(0), cols, 6 + (h), s);

SME_TARGET __arm_locally_streaming __arm_new("za")
static void solve_streaming(int64_t n, int64_t nrhs, const double *lu, const double *pinv, double *rhs)
{
    const int64_t plane_lu = n * n, plane = n * nrhs;
    const svbool_t all = svptrue_b64();
    for (int64_t r0 = 0; r0 < nrhs; r0 += 8) {
        const svbool_t cols = svwhilelt_b64(r0, nrhs);
        double *x = rhs + r0;
        /* Unit lower triangle, top to bottom. */
        for (int64_t i0 = 0; i0 < n; i0 += 16) {
            const svbool_t rows0 = svwhilelt_b64(i0, n), rows1 = svwhilelt_b64(i0 + 8, n);
            svzero_za();
            SOLVE_LOAD_ROW(0, 0) SOLVE_LOAD_ROW(1, 1) SOLVE_LOAD_ROW(2, 0) SOLVE_LOAD_ROW(3, 1)
            SOLVE_LOAD_ROW(4, 0) SOLVE_LOAD_ROW(5, 1) SOLVE_LOAD_ROW(6, 0) SOLVE_LOAD_ROW(7, 1)
            {
                const svbool_t p0 = rows0, p1 = rows1;
                for (int64_t j = 0; j < i0; ++j) {
                    SOLVE_COLUMN(j)
                    const double *xj = x + j * nrhs;
                    const svfloat64_t b0 = svld1_f64(cols, xj), b1 = svld1_f64(cols, xj + plane);
                    const svfloat64_t b2 = svld1_f64(cols, xj + 2 * plane), b3 = svld1_f64(cols, xj + 3 * plane);
                    SOLVE_PRODUCT
                }
            }
            for (int64_t s = 0; s < 16 && i0 + s < n; ++s) {
                const int64_t j = i0 + s;
                svfloat64_t b0, b1, b2, b3;
                if (s < 8) {
                    SOLVE_READ(0, (uint32_t)s, b0, b1, b2, b3)
                } else {
                    SOLVE_READ(1, (uint32_t)(s - 8), b0, b1, b2, b3)
                }
                double *xj = x + j * nrhs;
                svst1_f64(cols, xj, b0);
                svst1_f64(cols, xj + plane, b1);
                svst1_f64(cols, xj + 2 * plane, b2);
                svst1_f64(cols, xj + 3 * plane, b3);
                /* Rows i > j of this pass. */
                const svbool_t p0 = svbic_b_z(all, rows0, svwhilelt_b64(i0, j + 1));
                const svbool_t p1 = svbic_b_z(all, rows1, svwhilelt_b64(i0 + 8, j + 1));
                SOLVE_COLUMN(j)
                SOLVE_PRODUCT
            }
        }
        /* Upper triangle, bottom to top, with the pivot inverses. */
        for (int64_t i0 = ((n - 1) / 16) * 16; i0 >= 0; i0 -= 16) {
            const svbool_t rows0 = svwhilelt_b64(i0, n), rows1 = svwhilelt_b64(i0 + 8, n);
            const int64_t top = i0 + 16 < n ? i0 + 16 : n;
            svzero_za();
            SOLVE_LOAD_ROW(0, 0) SOLVE_LOAD_ROW(1, 1) SOLVE_LOAD_ROW(2, 0) SOLVE_LOAD_ROW(3, 1)
            SOLVE_LOAD_ROW(4, 0) SOLVE_LOAD_ROW(5, 1) SOLVE_LOAD_ROW(6, 0) SOLVE_LOAD_ROW(7, 1)
            {
                const svbool_t p0 = rows0, p1 = rows1;
                for (int64_t j = top; j < n; ++j) {
                    SOLVE_COLUMN(j)
                    const double *xj = x + j * nrhs;
                    const svfloat64_t b0 = svld1_f64(cols, xj), b1 = svld1_f64(cols, xj + plane);
                    const svfloat64_t b2 = svld1_f64(cols, xj + 2 * plane), b3 = svld1_f64(cols, xj + 3 * plane);
                    SOLVE_PRODUCT
                }
            }
            for (int64_t s = top - i0 - 1; s >= 0; --s) {
                const int64_t j = i0 + s;
                svfloat64_t v0, v1, v2, v3;
                if (s < 8) {
                    SOLVE_READ(0, (uint32_t)s, v0, v1, v2, v3)
                } else {
                    SOLVE_READ(1, (uint32_t)(s - 8), v0, v1, v2, v3)
                }
                const double *q = pinv + 4 * j;
                svfloat64_t b0 = svmul_n_f64_x(all, v0, q[0]), b1 = svmul_n_f64_x(all, v1, q[0]);
                svfloat64_t b2 = svmul_n_f64_x(all, v2, q[0]), b3 = svmul_n_f64_x(all, v3, q[0]);
                b0 = svmls_n_f64_x(all, b0, v1, q[1]); b0 = svmls_n_f64_x(all, b0, v2, q[2]);
                b0 = svmls_n_f64_x(all, b0, v3, q[3]);
                b1 = svmla_n_f64_x(all, b1, v0, q[1]); b1 = svmla_n_f64_x(all, b1, v3, q[2]);
                b1 = svmls_n_f64_x(all, b1, v2, q[3]);
                b2 = svmls_n_f64_x(all, b2, v3, q[1]); b2 = svmla_n_f64_x(all, b2, v0, q[2]);
                b2 = svmla_n_f64_x(all, b2, v1, q[3]);
                b3 = svmla_n_f64_x(all, b3, v2, q[1]); b3 = svmls_n_f64_x(all, b3, v1, q[2]);
                b3 = svmla_n_f64_x(all, b3, v0, q[3]);
                double *xj = x + j * nrhs;
                svst1_f64(cols, xj, b0);
                svst1_f64(cols, xj + plane, b1);
                svst1_f64(cols, xj + 2 * plane, b2);
                svst1_f64(cols, xj + 3 * plane, b3);
                if (s == 0) continue;
                /* Rows i < j of this pass. */
                const svbool_t p0 = svand_b_z(all, rows0, svwhilelt_b64(i0, j));
                const svbool_t p1 = svand_b_z(all, rows1, svwhilelt_b64(i0 + 8, j));
                SOLVE_COLUMN(j)
                SOLVE_PRODUCT
            }
        }
    }
}

void qa16_arm_quaternion_solve(int32_t n32, int32_t nrhs32, const double *lu, const int32_t *pivots, double *rhs)
{
    const int64_t n = n32, nrhs = nrhs32, plane = n * nrhs;
    if (n <= 0 || nrhs <= 0) return;
    double *pinv = malloc((size_t)(4 * n) * sizeof(double));
    if (!pinv) return;
    for (int64_t i = 0; i < n; ++i) {
        if (pivots[i] - 1 != i)
            for (int c = 0; c < 4; ++c) {
                double *a = rhs + c * plane + i * nrhs, *b = rhs + c * plane + (pivots[i] - 1) * nrhs;
                for (int64_t r = 0; r < nrhs; ++r) {
                    const double t = a[r];
                    a[r] = b[r];
                    b[r] = t;
                }
            }
        /* The pivot's inverse, formed scaled by a power of two as in quaternion_solve. */
        double p[4], big = 0;
        for (int c = 0; c < 4; ++c) {
            p[c] = LU(c, i, i);
            if (fabs(p[c]) > big) big = fabs(p[c]);
        }
        const int e = fortran_exponent(big);
        double den = 0;
        for (int c = 0; c < 4; ++c) {
            p[c] = fortran_scale(p[c], -e);
            den += p[c] * p[c];
        }
        for (int c = 0; c < 4; ++c) pinv[4 * i + c] = fortran_scale((c ? -p[c] : p[c]) / den, -e);
    }
    const uint64_t flags = qa16_arm_read_fpsr();
    solve_streaming(n, nrhs, lu, pinv, rhs);
    qa16_arm_write_fpsr(flags);
    free(pinv);
}
