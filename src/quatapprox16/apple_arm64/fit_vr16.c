/* The order-16 fit on Apple ARM64: matrix products, the quaternion LU, the fit matrix and traces, GMRES. */
#include "vr16.h"

/* ======== Matrix products ======== */

#include <stdint.h>

extern void dgemm_(const char *, const char *, const int *, const int *, const int *, const double *,
                   const double *, const int *, const double *, const int *, const double *, double *, const int *);

/* B's rows are the columns of dgemm's transposed right factor. */
void qa16_arm_gemm(int64_t M, int64_t N, int64_t K, const double *A, int64_t lda,
                   const double *B, int64_t ldb, double *C, int64_t ldc, int mode)
{
    if (M <= 0 || N <= 0) return;
    const int m = (int)M, n = (int)N, k = (int)K, la = (int)lda, lb = (int)ldb, lc = (int)ldc;
    const double alpha = mode < 0 ? -1.0 : 1.0, beta = mode == 0 ? 0.0 : 1.0;
    dgemm_("N", "T", &m, &n, &k, &alpha, A, &la, B, &lb, &beta, C, &lc);
}

/* ======== The quaternion LU ======== */

/* Quaternion LU factorization, adjoint solves and the compensated fit
 * residual on Apple ARM64.
 *
 * The factorization is the blocked algorithm of quaternion_factor in
 * orders/vr16.f90: modulus pivoting with one common scale per column, right
 * division by the pivot, a unit-lower panel solve for U12 and the trailing
 * update A22 -= L21*U12 in quaternion order. Products accumulate as FMA
 * chains, one component at a time in left-factor order: the trailing update
 * runs through dgemm, the panel and the solves on NEON. Where a power of two gives an
 * exact reciprocal of the Fortran scale it replaces the division. Row
 * interchanges outside the current panel are applied once per panel, column by
 * column, which gives the same matrix as interchanging whole rows at once. */
#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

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

/* ======== Harmonics, the fit matrix and surface traces ======== */

/* Regular solid harmonics on Apple ARM64 for the DLP fit matrix, edge
 * gradients and Stokes density traces.
 *
 * The Cartesian recurrence of solid_harmonics in orders/vr16.f90
 * with two points per NEON vector, in the Fortran evaluation order: real
 * scalars scale complex values componentwise and complex products use the
 * plain formula. Only the gradients the callers return are kept, and they are
 * written straight into the callers' layouts. */
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

extern void dgemm_(const char *, const char *, const int *, const int *, const int *, const double *,
                   const double *, const int *, const double *, const int *, const double *, double *, const int *);

enum { NSOURCE = 136, NCOEFF = 153 };

static double first[NTERMS + 1][NTERMS + 1], second[NTERMS + 1][NTERMS + 1];
static pthread_once_t tables_once = PTHREAD_ONCE_INIT;

/* harmonic_recurrence in orders/vr16.f90. */
static void make_tables(void)
{
    for (int p = 0; p <= NTERMS; ++p) {
        if (p > 0) first[p][p] = sqrt((double)(2 * p - 1) / (2 * p));
        if (p < NTERMS) first[p + 1][p] = sqrt((double)(2 * p + 1));
        for (int n = p + 2; n <= NTERMS; ++n) {
            const double normalization = sqrt((double)((n - p) * (n + p)));
            first[n][p] = (double)(2 * n - 1) / normalization;
            second[n][p] = sqrt((double)((n + p - 1) * (n - p - 1))) / normalization;
        }
    }
}

typedef struct { float64x2_t re, im; } cvec;

static inline cvec cscale(float64x2_t a, cvec z) { return (cvec){vmulq_f64(a, z.re), vmulq_f64(a, z.im)}; }
static inline cvec cadd(cvec a, cvec b) { return (cvec){vaddq_f64(a.re, b.re), vaddq_f64(a.im, b.im)}; }
static inline cvec csub(cvec a, cvec b) { return (cvec){vsubq_f64(a.re, b.re), vsubq_f64(a.im, b.im)}; }
/* (a + i*b)*z */
static inline cvec cmul(float64x2_t a, float64x2_t b, cvec z)
{
    return (cvec){vsubq_f64(vmulq_f64(a, z.re), vmulq_f64(b, z.im)), vaddq_f64(vmulq_f64(a, z.im), vmulq_f64(b, z.re))};
}

/* Gradients of degree n and order p >= 0 for two points, in harmonic-axis
 * order (the points' coordinates 2, 3, 1). emit(n, p, g) receives each one. */
#define HARMONIC_GRADIENTS(x1, x2, x3, EMIT)                                                   \
    do {                                                                                       \
        const float64x2_t radius2 = vaddq_f64(vaddq_f64(vmulq_f64(x1, x1), vmulq_f64(x2, x2)), vmulq_f64(x3, x3)); \
        const float64x2_t two_x[3] = {vaddq_f64(x1, x1), vaddq_f64(x2, x2), vaddq_f64(x3, x3)}; \
        const float64x2_t zero = vdupq_n_f64(0.0);                                             \
        cvec diag_h = {vdupq_n_f64(1.0), zero}, diag_g[3] = {{zero, zero}, {zero, zero}, {zero, zero}}; \
        for (int p = 0; p <= NTERMS; ++p) {                                                    \
            if (p > 0) {                                                                       \
                /* H(p,p) = -first*xy*H(p-1,p-1); G = -first*(xy*G + dxy*H). */                \
                const float64x2_t f = vdupq_n_f64(-first[p][p]);                               \
                cvec g[3];                                                                     \
                for (int c = 0; c < 3; ++c) {                                                  \
                    cvec t = cmul(x1, x2, diag_g[c]);                                          \
                    if (c == 0) t = cadd(t, diag_h);                                           \
                    else if (c == 1) t = (cvec){vsubq_f64(t.re, diag_h.im), vaddq_f64(t.im, diag_h.re)}; \
                    g[c] = cscale(f, t);                                                       \
                }                                                                              \
                diag_h = cmul(vmulq_f64(f, x1), vmulq_f64(f, x2), diag_h);                     \
                for (int c = 0; c < 3; ++c) diag_g[c] = g[c];                                  \
            }                                                                                  \
            EMIT(p, p, diag_g);                                                                \
            if (p == NTERMS) break;                                                            \
            /* H(p+1,p) = first*x3*H(p,p); G = first*(x3*G + dz*H). */                         \
            cvec h_prev = diag_h, g_prev[3] = {diag_g[0], diag_g[1], diag_g[2]};               \
            const float64x2_t f1 = vdupq_n_f64(first[p + 1][p]);                               \
            cvec h_cur = cscale(vmulq_f64(f1, x3), diag_h), g_cur[3];                          \
            for (int c = 0; c < 3; ++c) {                                                      \
                cvec t = cscale(x3, diag_g[c]);                                                \
                if (c == 2) t = cadd(t, diag_h);                                               \
                g_cur[c] = cscale(f1, t);                                                      \
            }                                                                                  \
            EMIT(p + 1, p, g_cur);                                                             \
            for (int n = p + 2; n <= NTERMS; ++n) {                                            \
                const float64x2_t fn = vdupq_n_f64(first[n][p]), sn = vdupq_n_f64(second[n][p]); \
                const cvec h_next = csub(cscale(vmulq_f64(fn, x3), h_cur), cscale(vmulq_f64(sn, radius2), h_prev)); \
                cvec g_next[3];                                                                \
                for (int c = 0; c < 3; ++c) {                                                  \
                    cvec a = cscale(x3, g_cur[c]);                                             \
                    if (c == 2) a = cadd(a, h_cur);                                            \
                    const cvec b = cadd(cscale(radius2, g_prev[c]), cscale(two_x[c], h_prev)); \
                    g_next[c] = csub(cscale(fn, a), cscale(sn, b));                            \
                }                                                                              \
                EMIT(n, p, g_next);                                                            \
                h_prev = h_cur;                                                                \
                h_cur = h_next;                                                                \
                for (int c = 0; c < 3; ++c) {                                                  \
                    g_prev[c] = g_cur[c];                                                      \
                    g_cur[c] = g_next[c];                                                      \
                }                                                                              \
            }                                                                                  \
        }                                                                                      \
    } while (0)

static inline void load_points(const double *x, int64_t i, int64_t count, float64x2_t *x1, float64x2_t *x2,
                               float64x2_t *x3)
{
    const double *a = x + 3 * i, *b = i + 1 < count ? a + 3 : a;
    *x1 = (float64x2_t){a[1], b[1]};
    *x2 = (float64x2_t){a[2], b[2]};
    *x3 = (float64x2_t){a[0], b[0]};
}

/* qa16_lap3ddlp_build_matrix_r64: md(4*136,4*136) from the imaginary parts of
 * the positive-order gradients, global axes x, y, z = harmonic axes 3, 1, 2. */
void qa16_arm_build_matrix(const double *sx, double *md)
{
    pthread_once(&tables_once, make_tables);
    enum { N = NSOURCE, NFIT = 4 * NSOURCE };
    double *d = malloc(sizeof(double) * 3 * N * N);
    if (!d) abort();
    double *dx = d, *dy = d + N * N, *dz = d + 2 * N * N;  /* [k][point] */
    for (int64_t i = 0; i < N; i += 2) {
        float64x2_t x1, x2, x3;
        load_points(sx, i, N, &x1, &x2, &x3);
#define EMIT_MATRIX(n, p, g)                                                                   \
        if ((p) > 0) {                                                                         \
            const int64_t k = (int64_t)((n) * ((n) - 1) / 2 + (p) - 1) * N + i;                \
            vst1q_f64(dx + k, g[2].im);                                                        \
            vst1q_f64(dy + k, g[0].im);                                                        \
            vst1q_f64(dz + k, g[1].im);                                                        \
        }
        HARMONIC_GRADIENTS(x1, x2, x3, EMIT_MATRIX);
#undef EMIT_MATRIX
    }
    /* Column blocks of the quaternion gradient matrix with a zero diagonal. */
    const double *blocks[4][4] = {{NULL, dx, dy, dz}, {dx, NULL, dz, dy}, {dy, dz, NULL, dx}, {dz, dy, dx, NULL}};
    static const int negate[4][4] = {{0, 0, 0, 0}, {1, 0, 0, 1}, {1, 1, 0, 0}, {1, 0, 1, 0}};
    for (int cb = 0; cb < 4; ++cb)
        for (int64_t k = 0; k < N; ++k) {
            double *col = md + (int64_t)(cb * N + k) * NFIT;
            for (int rb = 0; rb < 4; ++rb) {
                double *dst = col + rb * N;
                if (!blocks[cb][rb]) {
                    memset(dst, 0, N * sizeof(double));
                    continue;
                }
                const double *src = blocks[cb][rb] + k * N;
                if (negate[cb][rb])
                    for (int64_t i = 0; i < N; i += 2) vst1q_f64(dst + i, vnegq_f64(vld1q_f64(src + i)));
                else
                    memcpy(dst, src, N * sizeof(double));
            }
        }
    free(d);
}

/* The Stokes fits need only the scalar part of the quaternion extension.
 * Lower the coefficients once for the edge values and again for the VR
 * gradients. Order p occupies position p in the nonnegative orders of n. */
static inline int trace_index(int n, int p) { return n * (n + 1) / 2 + p; }

typedef struct { double axial, up, down, first, second; } trace_factor;
static trace_factor trace_table[NCOEFF];
static pthread_once_t trace_once = PTHREAD_ONCE_INIT;

static void make_trace_table(void)
{
    for (int n = 1; n <= NTERMS; ++n) {
        for (int p = 0; p <= n; ++p) {
            trace_factor *t = &trace_table[trace_index(n, p)];
            t->axial = sqrt((double)((n - p) * (n + p)));
            t->up = 0.5 * sqrt((double)((n - p) * (n - p - 1)));
            t->down = 0.5 * sqrt((double)((n + p) * (n + p - 1)));
            if (n == p) {
                t->first = -sqrt((double)(2 * p - 1) / (2 * p));
            } else {
                t->first = (2 * n - 1) / t->axial;
                t->second = sqrt((double)((n - p - 1) * (n + p - 1))) / t->axial;
            }
        }
    }
}

static inline void store_trace_pair(double *dst, float64x2_t v, int64_t remaining)
{
    if (remaining > 1) vst1q_f64(dst, v);
    else vst1q_lane_f64(dst, v, 0);
}

/* With coefficients, accumulate three traces or their nine partials.
 * With NULL, store the real basis in the same order for batched DGEMM. */
static inline __attribute__((always_inline))
void evaluate_trace(int64_t count, const double *points, int degree, int width,
                    const double coef[][2][width], double *out)
{
    const float64x2_t zero = vdupq_n_f64(0.0);
    for (int64_t i = 0; i < count; i += 2) {
        int col = 0;
        float64x2_t x, y, z, sum[9] = {0};
        load_points(points, i, count, &y, &z, &x);
        const float64x2_t r2 = x * x + y * y + z * z;
        cvec diag = {vdupq_n_f64(1.0), zero};
        for (int p = 0; p <= degree; ++p) {
            if (p) {
                const double scale = trace_table[trace_index(p, p)].first;
                diag = cmul(y * scale, z * scale, diag);
            }
            cvec cur = diag, prev = {zero, zero};
            for (int n = p; n <= degree; ++n) {
                if (coef) {
                    const int k = trace_index(n, p);
                    for (int j = 0; j < width; ++j) sum[j] = vfmaq_n_f64(sum[j], cur.re, coef[k][0][j]);
                    if (p)
                        for (int j = 0; j < width; ++j) sum[j] = vfmaq_n_f64(sum[j], cur.im, coef[k][1][j]);
                } else {
                    store_trace_pair(out + i + col++ * count, cur.re, count - i);
                    if (p) store_trace_pair(out + i + col++ * count, cur.im, count - i);
                }
                if (n == degree) break;
                const trace_factor *t = &trace_table[trace_index(n + 1, p)];
                const cvec next = csub(cscale(x * t->first, cur), cscale(r2 * t->second, prev));
                prev = cur;
                cur = next;
            }
        }
        if (coef)
            for (int j = 0; j < width; ++j) store_trace_pair(out + j * count + i, sum[j], count - i);
    }
}

enum { VALUE_MODES = NTERMS * (NTERMS + 1) / 2, GRAD_MODES = (NTERMS - 1) * NTERMS / 2 };

static inline __attribute__((always_inline))
void trace_coefficients(int fields, const double *a, double f[][2][3], double g[][2][9])
{
    /* f_j = -sum_k vec(a_kj) . grad Im H_np, with x the polar axis. */
    for (int n = 1; n <= NTERMS; ++n) {
        for (int p = 1; p <= n; ++p) {
            const trace_factor *t = &trace_table[trace_index(n, p)];
            const int k = trace_index(n - 1, p - 1);
            for (int j = 0; j < fields; ++j) {
                const double *q = a + 4 * (j * NSOURCE + k);
                if (p < n) f[k + 1][1][j] -= t->axial * q[1];
                if (p + 1 < n) {
                    f[k + 2][1][j] -= t->up * q[2];
                    f[k + 2][0][j] += t->up * q[3];
                }
                if (p > 1) f[k][1][j] += t->down * q[2];
                f[k][0][j] += t->down * q[3];
            }
        }
    }

    /* The three derivatives land in orders p, p+1 and p-1 of degree n-1.
     * For p=0 the conjugate orders contribute to the same real field. */
    for (int n = 1; n < NTERMS; ++n) {
        for (int p = 0; p <= n; ++p) {
            const int mode = trace_index(n, p), k = trace_index(n - 1, p);
            const trace_factor *t = &trace_table[mode];
            for (int j = 0; j < fields; ++j) {
                const double u = f[mode][0][j], v = f[mode][1][j];
                const int r = 3 * j;
                if (p < n) {
                    g[k][0][r] += t->axial * u;
                    if (p) g[k][1][r] += t->axial * v;
                }
                if (p + 1 < n) {
                    const double up = p ? t->up : 2 * t->up;
                    g[k + 1][0][r + 1] += up * u;
                    g[k + 1][1][r + 1] += up * v;
                    g[k + 1][0][r + 2] -= up * v;
                    g[k + 1][1][r + 2] += up * u;
                }
                if (p) {
                    g[k - 1][0][r + 1] -= t->down * u;
                    g[k - 1][0][r + 2] -= t->down * v;
                    if (p > 1) {
                        g[k - 1][1][r + 1] -= t->down * v;
                        g[k - 1][1][r + 2] += t->down * u;
                    }
                }
            }
        }
    }
}

void qa16_arm_fit_trace3(int64_t m, const double *x, const double *a, double *grad, double *values)
{
    double f[VALUE_MODES][2][3] = {0}, g[GRAD_MODES][2][9] = {0};
    pthread_once(&trace_once, make_trace_table);
    trace_coefficients(3, a, f, g);
    evaluate_trace(NSOURCE, x, NTERMS - 2, 9, g, grad);
    evaluate_trace(m - NSOURCE, x + 3 * NSOURCE, NTERMS - 1, 3, f, values);
}

int qa16_arm_sto_slpn_traces(int nedge, const double *x, const double *a, double *grad, double *values)
{
    const int nv = NSOURCE, nf = 4 * NSOURCE, ng = 3 * nf;
    const int kg = (NTERMS - 1) * (NTERMS - 1), kf = NTERMS * NTERMS;
    const double one = 1.0, zero = 0.0;
    if (nedge <= 0) return 1;
    const size_t size = (size_t)kg * (nv + ng) + kf * ((size_t)nedge + nf);
    double *hg = malloc(size * sizeof(double));
    if (!hg) return 1;
    double *hf = hg + nv * kg, *cg = hf + (size_t)nedge * kf, *cf = cg + ng * kg;

    pthread_once(&trace_once, make_trace_table);
    evaluate_trace(nv, x, NTERMS - 2, 1, NULL, hg);
    evaluate_trace(nedge, x + 3 * nv, NTERMS - 1, 1, NULL, hf);
    for (int col = 0; col < nf; col += 3) {
        const int fields = nf - col < 3 ? nf - col : 3;
        double f[VALUE_MODES][2][3] = {0}, g[GRAD_MODES][2][9] = {0};
        trace_coefficients(fields, a + 4 * nv * col, f, g);

        /* Order zero is real. Only values use the top degree. */
        int v = 0, u = 0;
        for (int p = 0; p < NTERMS; ++p) {
            for (int n = p; n < NTERMS; ++n) {
                const int k = trace_index(n, p);
                for (int im = 0; im <= (p != 0); ++im) {
                    for (int j = 0; j < fields; ++j) cf[(col + j) * kf + v] = f[k][im][j];
                    ++v;
                    if (n == NTERMS - 1) continue;
                    for (int j = 0; j < 3 * fields; ++j) cg[(3 * col + j) * kg + u] = g[k][im][j];
                    ++u;
                }
            }
        }
    }
    dgemm_("N", "N", &nv, &ng, &kg, &one, hg, &nv, cg, &kg, &zero, grad, &nv);
    dgemm_("N", "N", &nedge, &nf, &kf, &one, hf, &nedge, cf, &kf, &zero, values, &nedge);
    free(hg);
    return 0;
}

/* qa16_lap3ddlp_build_edge_gradients_r64: fbd(3,153,nbd) complex, the
 * gradients of orders -l..0 for degrees 0..16, global axes = harmonic axes
 * 3, 1, 2. Negative orders are conjugates of the positive ones. */
void qa16_arm_edge_gradients(int64_t nbd, const double *sxbd, double *fbd)
{
    pthread_once(&tables_once, make_tables);
    static const int axis[3] = {2, 0, 1};
    for (int64_t i = 0; i < nbd; i += 2) {
        const int both = i + 1 < nbd;
        float64x2_t x1, x2, x3;
        load_points(sxbd, i, nbd, &x1, &x2, &x3);
        double *a = fbd + i * NCOEFF * 6, *b = a + NCOEFF * 6;
#define EMIT_EDGE(n, p, g)                                                                     \
        {                                                                                      \
            const int64_t row = (n) * ((n) + 1) / 2 + (n) - (p);                               \
            for (int c = 0; c < 3; ++c) {                                                      \
                const cvec v = g[axis[c]];                                                     \
                const float64x2_t im = (p) > 0 ? vnegq_f64(v.im) : v.im;                       \
                vst1q_f64(a + (row * 3 + c) * 2, vzip1q_f64(v.re, im));                        \
                if (both) vst1q_f64(b + (row * 3 + c) * 2, vzip2q_f64(v.re, im));              \
            }                                                                                  \
        }
        HARMONIC_GRADIENTS(x1, x2, x3, EMIT_EDGE);
#undef EMIT_EDGE
    }
}

/* ======== GMRES ======== */

#define QUATAPPROX16_APPLE_ARM64 1   /* the NEON loops of GMRES */
#include "../portable/fit_vr16.c"
