/* Regular solid harmonics on Apple ARM64 for the DLP fit matrix, edge
 * gradients and Stokes density traces.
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

extern void dgemm_(const char *, const char *, const int *, const int *, const int *, const double *,
                   const double *, const int *, const double *, const int *, const double *, double *, const int *);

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
