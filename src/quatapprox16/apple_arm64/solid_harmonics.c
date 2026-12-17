/* Regular solid-harmonic gradients on Apple ARM64 for the DLP fit matrix and
 * the edge gradients.
 *
 * The Cartesian recurrence of solid_harmonics in local_expansion_translation.f90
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
#include "qa16_arm.h"

enum { NTERMS = 16, NSOURCE = 136, NCOEFF = 153 };

static double first[NTERMS + 1][NTERMS + 1], second[NTERMS + 1][NTERMS + 1];
static pthread_once_t tables_once = PTHREAD_ONCE_INIT;

/* harmonic_recurrence in local_expansion_translation.f90. */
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
