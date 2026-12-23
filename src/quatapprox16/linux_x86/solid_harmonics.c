#pragma GCC target("avx2")
/* Regular solid-harmonic gradients on Linux x86-64 for the DLP fit matrix and
 * the edge gradients.
 *
 * The Cartesian recurrence of solid_harmonics in local_expansion_translation.f90
 * with four points per AVX2 vector, in the Fortran evaluation order: real
 * scalars scale complex values componentwise and complex products use the
 * plain formula. Only the gradients the callers return are kept, and they are
 * written straight into the callers' layouts. */
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "qa16_x86.h"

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

typedef qa16_x86_complex4 cvec;

static inline __m256d negate(__m256d x) { return _mm256_xor_pd(x, _mm256_set1_pd(-0.0)); }

static inline cvec cscale(__m256d a, cvec z) { return (cvec){_mm256_mul_pd(a, z.re), _mm256_mul_pd(a, z.im)}; }
static inline cvec cadd(cvec a, cvec b) { return (cvec){_mm256_add_pd(a.re, b.re), _mm256_add_pd(a.im, b.im)}; }
static inline cvec csub(cvec a, cvec b) { return (cvec){_mm256_sub_pd(a.re, b.re), _mm256_sub_pd(a.im, b.im)}; }
/* (a + i*b)*z */
static inline cvec cmul(__m256d a, __m256d b, cvec z)
{
    return (cvec){_mm256_sub_pd(_mm256_mul_pd(a, z.re), _mm256_mul_pd(b, z.im)), _mm256_add_pd(_mm256_mul_pd(a, z.im), _mm256_mul_pd(b, z.re))};
}

/* Advance H(n,p) and, when needed, its three Cartesian derivatives.
 * Each vector holds four points in harmonic-axis order (2, 3, 1). */
#define HARMONIC_RECURRENCE(x1, x2, x3, top, gradient, EMIT)                                              \
    do {                                                                                                  \
        const __m256d radius2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(x1, x1), _mm256_mul_pd(x2, x2)), _mm256_mul_pd(x3, x3));\
        const __m256d two_x[3] = {_mm256_add_pd(x1, x1), _mm256_add_pd(x2, x2), _mm256_add_pd(x3, x3)};   \
        const __m256d zero = _mm256_set1_pd(0.0);                                                         \
        cvec diag_h = {_mm256_set1_pd(1.0), zero}, diag_g[3] = {{zero, zero}, {zero, zero}, {zero, zero}};\
        for (int p = 0; p <= (top); ++p) {                                                                \
            if (p > 0) {                                                                                  \
                /* H(p,p) = -first*xy*H(p-1,p-1); G = -first*(xy*G + dxy*H). */                           \
                const __m256d f = _mm256_set1_pd(-first[p][p]);                                           \
                cvec g[3];                                                                                \
                if (gradient) for (int c = 0; c < 3; ++c) {                                               \
                    cvec t = cmul(x1, x2, diag_g[c]);                                                     \
                    if (c == 0) t = cadd(t, diag_h);                                                      \
                    else if (c == 1) t = (cvec){_mm256_sub_pd(t.re, diag_h.im), _mm256_add_pd(t.im, diag_h.re)};\
                    g[c] = cscale(f, t);                                                                  \
                }                                                                                         \
                diag_h = cmul(_mm256_mul_pd(f, x1), _mm256_mul_pd(f, x2), diag_h);                        \
                if (gradient) for (int c = 0; c < 3; ++c) diag_g[c] = g[c];                               \
            }                                                                                             \
            EMIT(p, p, diag_h, diag_g);                                                                   \
            if (p == (top)) break;                                                                        \
            /* H(p+1,p) = first*x3*H(p,p); G = first*(x3*G + dz*H). */                                    \
            cvec h_prev = diag_h, g_prev[3] = {diag_g[0], diag_g[1], diag_g[2]};                          \
            const __m256d f1 = _mm256_set1_pd(first[p + 1][p]);                                           \
            cvec h_cur = cscale(_mm256_mul_pd(f1, x3), diag_h), g_cur[3];                                 \
            if (gradient) for (int c = 0; c < 3; ++c) {                                                   \
                cvec t = cscale(x3, diag_g[c]);                                                           \
                if (c == 2) t = cadd(t, diag_h);                                                          \
                g_cur[c] = cscale(f1, t);                                                                 \
            }                                                                                             \
            EMIT(p + 1, p, h_cur, g_cur);                                                                 \
            for (int n = p + 2; n <= (top); ++n) {                                                        \
                const __m256d fn = _mm256_set1_pd(first[n][p]), sn = _mm256_set1_pd(second[n][p]);        \
                const cvec h_next = csub(cscale(_mm256_mul_pd(fn, x3), h_cur), cscale(_mm256_mul_pd(sn, radius2), h_prev));\
                cvec g_next[3];                                                                           \
                if (gradient) for (int c = 0; c < 3; ++c) {                                               \
                    cvec a = cscale(x3, g_cur[c]);                                                        \
                    if (c == 2) a = cadd(a, h_cur);                                                       \
                    const cvec b = cadd(cscale(radius2, g_prev[c]), cscale(two_x[c], h_prev));            \
                    g_next[c] = csub(cscale(fn, a), cscale(sn, b));                                       \
                }                                                                                         \
                EMIT(n, p, h_next, g_next);                                                               \
                h_prev = h_cur;                                                                           \
                h_cur = h_next;                                                                           \
                if (gradient) for (int c = 0; c < 3; ++c) {                                               \
                    g_prev[c] = g_cur[c];                                                                 \
                    g_cur[c] = g_next[c];                                                                 \
                }                                                                                         \
            }                                                                                             \
        }                                                                                                 \
    } while (0)

static inline void load_points(const double *x, int64_t i, int64_t count, __m256d *x1, __m256d *x2,
                               __m256d *x3)
{
    const double *a = x + 3*i, *b = i+1 < count ? a+3 : a;
    const double *c = i+2 < count ? a+6 : b, *d = i+3 < count ? a+9 : c;
    *x1 = _mm256_setr_pd(a[1], b[1], c[1], d[1]);
    *x2 = _mm256_setr_pd(a[2], b[2], c[2], d[2]);
    *x3 = _mm256_setr_pd(a[0], b[0], c[0], d[0]);
}

/* qa16_lap3ddlp_build_matrix_r64: md(4*136,4*136) from the imaginary parts of
 * the positive-order gradients, global axes x, y, z = harmonic axes 3, 1, 2. */
void qa16_x86_build_matrix(const double *sx, double *md)
{
    pthread_once(&tables_once, make_tables);
    enum { N = NSOURCE, NFIT = 4 * NSOURCE };
    double *d = malloc(sizeof(double) * 3 * N * N);
    if (!d) abort();
    double *dx = d, *dy = d + N * N, *dz = d + 2 * N * N;  /* [k][point] */
    for (int64_t i = 0; i < N; i += 4) {
        __m256d x1, x2, x3;
        load_points(sx, i, N, &x1, &x2, &x3);
#define EMIT_MATRIX(n, p, h, g)                                                                           \
        if ((p) > 0) {                                                                                    \
            const int64_t k = (int64_t)((n) * ((n) - 1) / 2 + (p) - 1) * N + i;                           \
            _mm256_storeu_pd(dx + k, g[2].im);                                                            \
            _mm256_storeu_pd(dy + k, g[0].im);                                                            \
            _mm256_storeu_pd(dz + k, g[1].im);                                                            \
        }
        HARMONIC_RECURRENCE(x1, x2, x3, NTERMS, 1, EMIT_MATRIX);
#undef EMIT_MATRIX
    }
    /* Column blocks of the quaternion gradient matrix with a zero diagonal. */
    const double *blocks[4][4] = {{NULL, dx, dy, dz}, {dx, NULL, dz, dy}, {dy, dz, NULL, dx}, {dz, dy, dx, NULL}};
    static const int negate_block[4][4] = {{0, 0, 0, 0}, {1, 0, 0, 1}, {1, 1, 0, 0}, {1, 0, 1, 0}};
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
                if (negate_block[cb][rb])
                    for (int64_t i = 0; i < N; i += 4) _mm256_storeu_pd(dst + i, negate(_mm256_loadu_pd(src + i)));
                else
                    memcpy(dst, src, N * sizeof(double));
            }
        }
    free(d);
}

/* qa16_lap3ddlp_build_edge_gradients_r64: fbd(3,153,nbd) complex, the
 * gradients of orders -l..0 for degrees 0..16, global axes = harmonic axes
 * 3, 1, 2. Negative orders are conjugates of the positive ones. */
void qa16_x86_edge_gradients(int64_t nbd, const double *sxbd, double complex *fbd)
{
    pthread_once(&tables_once, make_tables);
    static const int axis[3] = {2, 0, 1};
    for (int64_t i = 0; i < nbd; i += 4) {
        const int lanes = nbd-i < 4 ? (int)(nbd-i) : 4;
        __m256d x1, x2, x3;
        load_points(sxbd, i, nbd, &x1, &x2, &x3);
#define EMIT_EDGE(n, p, h, g)                                                                             \
        {                                                                                                 \
            const int row = (n) * ((n) + 1) / 2 + (n) - (p);                                              \
            for (int c = 0; c < 3; ++c) {                                                                 \
                const cvec v = g[axis[c]];                                                                \
                double re[4], im[4];                                                                      \
                _mm256_storeu_pd(re, v.re);                                                               \
                _mm256_storeu_pd(im, (p) > 0 ? negate(v.im) : v.im);                                      \
                for (int lane = 0; lane < lanes; ++lane)                                                  \
                    fbd[((i+lane)*NCOEFF + row)*3 + c] = CMPLX(re[lane], im[lane]);                       \
            }                                                                                             \
        }
        HARMONIC_RECURRENCE(x1, x2, x3, NTERMS, 1, EMIT_EDGE);
#undef EMIT_EDGE
    }
}

/* Store positive orders of the displacement harmonics and their optional
 * target derivatives in the column layout used by translation's products. */
static inline void store_displacement(int n, int p, cvec h, const cvec *g, int lanes, int slots,
                                      double *re, double *im, int ld_re, int ld_im)
{
    static const int axis[3] = {2, 0, 1};
    const int ri = n*(n+1)/2+p, ii = n*(n-1)/2+p-1;
    for (int s = 0; s < slots; ++s) {
        const cvec value = s == 0 ? h : (cvec){negate(g[axis[s-1]].re), negate(g[axis[s-1]].im)};
        if (ri < ld_re) {
            double values[4];
            _mm256_storeu_pd(values, value.re);
            for (int i = 0; i < lanes; ++i) re[(i*slots+s)*ld_re+ri] = values[i];
        }
        if (p > 0) {
            double values[4];
            _mm256_storeu_pd(values, value.im);
            for (int i = 0; i < lanes; ++i) im[(i*slots+s)*ld_im+ii] = values[i];
        }
    }
}

void qa16_x86_displacement(int64_t count, const double *tx, double *re, double *im, int32_t ld_re, int32_t ld_im,
                           int32_t top, int32_t slots)
{
    pthread_once(&tables_once, make_tables);
    for (int64_t t = 0; t < count; t += 4) {
        __m256d x1, x2, x3;
        load_points(tx,t,count,&x1,&x2,&x3);
        x1 = negate(x1);
        x2 = negate(x2);
        x3 = negate(x3);
        const int lanes = count-t < 4 ? (int)(count-t) : 4;
        double *target_re = re+t*slots*ld_re, *target_im = im+t*slots*ld_im;
#define EMIT_DISPLACEMENT_GRADIENT(n, p, h, g)                                                            \
        store_displacement((n), (p), (h), (g), lanes, 4, target_re, target_im, ld_re, ld_im)
#define EMIT_DISPLACEMENT_VALUE(n, p, h, g)                                                               \
        store_displacement((n), (p), (h), NULL, lanes, 1, target_re, target_im, ld_re, ld_im)
        if (slots == 4) HARMONIC_RECURRENCE(x1, x2, x3, top, 1, EMIT_DISPLACEMENT_GRADIENT);
        else HARMONIC_RECURRENCE(x1, x2, x3, top, 0, EMIT_DISPLACEMENT_VALUE);
#undef EMIT_DISPLACEMENT_GRADIENT
#undef EMIT_DISPLACEMENT_VALUE
    }
}

/* The backward pass consumes one complex harmonic at four targets.
 * Emit the value and optional xyz derivatives in that layout directly. */
void qa16_x86_backward_harmonics(int count, const double *tx, int top, int gradient,
                                cvec out[][NCOEFF])
{
    pthread_once(&tables_once, make_tables);
    __m256d x1, x2, x3;
    load_points(tx, 0, count, &x1, &x2, &x3);
    // The recurrence uses axes y,z,x. Differentiating -tx reverses the sign.
    static const int axis[3] = {2, 0, 1};
    x1 = negate(x1);
    x2 = negate(x2);
    x3 = negate(x3);
#define EMIT_VALUE(n, p, h, g) out[0][(n)*((n)+1)/2+(p)] = (h)
#define EMIT_GRAD(n, p, h, g) do {                                                      \
        const int row = (n)*((n)+1)/2+(p);                                              \
        out[0][row] = (h);                                                              \
        for (int c = 0; c < 3; ++c)                                                     \
            out[c+1][row] = (cvec){negate((g)[axis[c]].re), negate((g)[axis[c]].im)};   \
    } while (0)
    if (gradient) HARMONIC_RECURRENCE(x1, x2, x3, top, 1, EMIT_GRAD);
    else HARMONIC_RECURRENCE(x1, x2, x3, top, 0, EMIT_VALUE);
#undef EMIT_GRAD
#undef EMIT_VALUE
}

/* Keep each recurrence result as four adjacent targets. Pad the final
 * group with the last live point. Only live lanes reach the Fortran arrays. */
void qa16_x86_displacement4(int count, const double *tx, double *re, double *im, int pitch, int top)
{
    pthread_once(&tables_once, make_tables);
    for (int j = 0; j < pitch; j += 4) {
        __m256d x1, x2, x3;
        load_points(tx,j < count ? j : count-1,count,&x1,&x2,&x3);
        x1 = negate(x1);
        x2 = negate(x2);
        x3 = negate(x3);
#define EMIT_TARGETS(n, p, h, g) do {                                                       \
        if ((n) < NTERMS) _mm256_storeu_pd(re + j + pitch*((n)*((n)+1)/2+(p)), (h).re);   \
        if ((p) > 0) _mm256_storeu_pd(im + j + pitch*((n)*((n)-1)/2+(p)-1), (h).im);       \
    } while (0)
        HARMONIC_RECURRENCE(x1, x2, x3, top, 0, EMIT_TARGETS);
#undef EMIT_TARGETS
    }
}


enum { order = NTERMS, max_modes = order*(order+1)/2-1 };

static inline void add_scaled(__m256d *sum, __m256d value, __m256d scale)
{
    *sum = _mm256_add_pd(*sum, _mm256_mul_pd(value, scale));
}

// Lanes 0..2 hold the usual DLP fields. For SLPn the spare lane holds
// the first field of i*q=(-b,a,-d,c). Its dz, vy and vz coefficients
// are -b, -c and -d. Keep the same +/- order reduction in all lanes.
static inline __attribute__((always_inline)) void
harmonic_pack(int64_t m, int fields, int top, const double complex *at, const double *dz, const double *up, const double *down,
              const int32_t *real_index, const int32_t *imag_index, double *coefficients)
{
    const int expansion = (top+1)*(top+2)/2, modes = top*(top+1)/2-1, width = top*top-1;
    const __m256d zero = _mm256_setzero_pd();
    for (int64_t j = 0; j < m; ++j) {
        __m256d real_part[max_modes], imag_part[max_modes];
        memset(real_part, 0, modes*sizeof(*real_part));
        memset(imag_part, 0, modes*sizeof(*imag_part));
        for (int l = 2; l <= top; ++l) {
            for (int p = 0; p <= l; ++p) {
                int degree = l*(l+1)/2;
                int source = degree + l - p;
                int low_degree = (l-1)*l/2;
                int legendre = (order-1)*p + l-2;
                const double complex *q = at + 4*(expansion*j + source);
                double a = creal(q[0]), b = creal(q[1]), c = creal(q[2]), d = creal(q[3]);
                double ai = cimag(q[0]), bi = cimag(q[1]), ci = cimag(q[2]), di = cimag(q[3]);

                if (p < l) {
                    int h = low_degree + l-2-p;
                    __m256d scale = _mm256_broadcast_sd(dz + legendre);
                    add_scaled(&real_part[h], _mm256_setr_pd(a, d, -c, -b), scale);
                    add_scaled(&imag_part[h], _mm256_setr_pd(ai, di, -ci, -bi), scale);
                }

                __m256d vy_real = _mm256_setr_pd(-d, a, b, -c);
                __m256d vz_real = _mm256_setr_pd(c, -b, a, -d);
                if (p == 0) {
                    int h = low_degree + l-3;
                    __m256d scale = _mm256_set1_pd(2*up[legendre]);
                    add_scaled(&real_part[h], vy_real, scale);
                    add_scaled(&imag_part[h], _mm256_sub_pd(zero, vz_real), scale);
                    continue;
                }

                __m256d vy_imag = _mm256_setr_pd(-di, ai, bi, -ci);
                __m256d vz_imag = _mm256_setr_pd(ci, -bi, ai, -di);
                if (p <= l-2) {
                    int h = low_degree + l-3-p;
                    __m256d scale = _mm256_broadcast_sd(up + legendre);
                    add_scaled(&real_part[h], _mm256_add_pd(vy_real, vz_imag), scale);
                    add_scaled(&imag_part[h], _mm256_sub_pd(vy_imag, vz_real), scale);
                }
                int h = low_degree + l-1-p;
                __m256d scale = _mm256_broadcast_sd(down + legendre);
                real_part[h] = _mm256_sub_pd(real_part[h], _mm256_mul_pd(scale, _mm256_sub_pd(vy_real, vz_imag)));
                imag_part[h] = _mm256_sub_pd(imag_part[h], _mm256_mul_pd(scale, _mm256_add_pd(vy_imag, vz_real)));
            }
        }
        for (int h = 0; h < modes; ++h) {
            double re[4], im[4];
            _mm256_storeu_pd(re, real_part[h]);
            _mm256_storeu_pd(im, imag_part[h]);
            for (int component = 0; component < fields; ++component) {
                // Compact SLPn columns match f0(nbd,4,m) directly after DGEMM.
                int64_t column = fields == 4 ? 4*j+component : component*m+j;
                double *out = coefficients + column*width;
                out[real_index[h]-1] = re[component];
                if (imag_index[h]) out[imag_index[h]-1] = im[component];
            }
        }
    }
}

void qa16_x86_harmonic_pack(int64_t m, int32_t fields, int32_t top, const double complex *at, const double *dz, const double *up,
                            const double *down, const int32_t *real_index, const int32_t *imag_index, double *coefficients)
{
    if (fields == 4) harmonic_pack(m, 4, top, at, dz, up, down, real_index, imag_index, coefficients);
    else harmonic_pack(m, 3, top, at, dz, up, down, real_index, imag_index, coefficients);
}

/* Evaluate either three edge traces or their nine VR derivatives, four points per vector. */
__attribute__((target("avx2,fma"),always_inline))
static inline void trace_values(int64_t count, const double *x, int degree, int width,
                                const double coef[][2][width], double *out)
{
    for (int64_t i = 0; i < count; i += 4) {
        __m256d x1, x2, x3, sum[9] = {0};
        load_points(x,i,count,&x1,&x2,&x3);
#define EMIT_TRACE(n,p,h,g) do {                                                          \
        const int row = (n)*((n)+1)/2+(p);                                                \
        for (int j = 0; j < width; ++j) {                                                 \
            sum[j] = _mm256_fmadd_pd((h).re,_mm256_set1_pd(coef[row][0][j]),sum[j]);      \
            if (p) sum[j] = _mm256_fmadd_pd((h).im,_mm256_set1_pd(coef[row][1][j]),sum[j]); \
        }                                                                                 \
    } while (0)
        HARMONIC_RECURRENCE(x1,x2,x3,degree,0,EMIT_TRACE);
#undef EMIT_TRACE
        const __m256i mask = _mm256_setr_epi64x(-1,-(i+1<count),-(i+2<count),-(i+3<count));
        for (int j = 0; j < width; ++j) _mm256_maskstore_pd(out+j*count+i,mask,sum[j]);
    }
}

static inline void trace_coefficients(int fields, const double *a, double f[][2][3], double g[][2][9])
{
    /* Lower up to three quaternion fits to scalar fields, then differentiate
     * those fields. The polar axis is x and the orders are nonnegative. */
    for (int n = 1; n <= NTERMS; ++n) {
        for (int p = 1; p <= n; ++p) {
            const int k = n*(n-1)/2+p-1;
            const double axial = sqrt((n-p)*(n+p)), up = 0.5*sqrt((n-p)*(n-p-1));
            const double down = 0.5*sqrt((n+p)*(n+p-1));
            for (int j = 0; j < fields; ++j) {
                const double *q = a+4*(j*NSOURCE+k);
                if (p < n) f[k+1][1][j] -= axial*q[1];
                if (p+1 < n) {
                    f[k+2][1][j] -= up*q[2];
                    f[k+2][0][j] += up*q[3];
                }
                if (p > 1) f[k][1][j] += down*q[2];
                f[k][0][j] += down*q[3];
            }
        }
    }
    for (int n = 1; n < NTERMS; ++n) {
        for (int p = 0; p <= n; ++p) {
            const int k = n*(n-1)/2+p;
            const double axial = sqrt((n-p)*(n+p)), up = (p ? 0.5 : 1)*sqrt((n-p)*(n-p-1));
            const double down = 0.5*sqrt((n+p)*(n+p-1));
            for (int j = 0; j < fields; ++j) {
                const double u = f[k+n][0][j], v = f[k+n][1][j];
                const int r = 3*j;
                if (p < n) {
                    g[k][0][r] += axial*u;
                    if (p) g[k][1][r] += axial*v;
                }
                if (p+1 < n) {
                    g[k+1][0][r+1] += up*u;
                    g[k+1][1][r+1] += up*v;
                    g[k+1][0][r+2] -= up*v;
                    g[k+1][1][r+2] += up*u;
                }
                if (p) {
                    g[k-1][0][r+1] -= down*u;
                    g[k-1][0][r+2] -= down*v;
                    if (p > 1) {
                        g[k-1][1][r+1] -= down*v;
                        g[k-1][1][r+2] += down*u;
                    }
                }
            }
        }
    }
}

__attribute__((target("avx2,fma")))
void qa16_x86_fit_trace3(int64_t m, const double *x, const double *a, double *grad, double *values)
{
    double f[NSOURCE][2][3] = {0}, g[NSOURCE-NTERMS][2][9] = {0};
    pthread_once(&tables_once,make_tables);
    trace_coefficients(3,a,f,g);
    trace_values(NSOURCE,x,NTERMS-2,9,g,grad);
    trace_values(m-NSOURCE,x+3*NSOURCE,NTERMS-1,3,f,values);
}

extern void dgemm_(const char *, const char *, const int *, const int *, const int *, const double *,
                   const double *, const int *, const double *, const int *, const double *, double *, const int *);

// All 544 Stokes SLPn fits share the VR derivative and edge value bases.
int qa16_x86_sto_slpn_traces(int nedge, const double *x, const double *a, double *grad, double *values)
{
    const int nv = NSOURCE, nf = 4*NSOURCE, ng = 3*nf;
    const int kg = (NTERMS-1)*(NTERMS-1), kf = NTERMS*NTERMS;
    const double one = 1, zero = 0;
    if (nedge <= 0) return 1;
    double *hg = malloc(((size_t)kg*(nv+ng) + kf*((size_t)nedge+nf))*sizeof(double));
    if (!hg) return 1;
    double *hf = hg+nv*kg, *cg = hf+(size_t)nedge*kf, *cf = cg+ng*kg;
    pthread_once(&tables_once,make_tables);
    for (int edge = 0; edge <= 1; ++edge) {
        const int count = edge ? nedge : nv;
        for (int i = 0; i < count; i += 4) {
            __m256d x1, x2, x3;
            load_points(edge ? x+3*nv : x,i,count,&x1,&x2,&x3);
            double *dst = (edge ? hf : hg)+i;
            const __m256i mask = _mm256_setr_epi64x(-1,-(i+1<count),-(i+2<count),-(i+3<count));
            int col = 0;
#define EMIT_BASIS(n,p,h,g) do {                                                 \
            _mm256_maskstore_pd(dst+col++*count,mask,(h).re);                     \
            if (p) _mm256_maskstore_pd(dst+col++*count,mask,(h).im);              \
        } while (0)
            HARMONIC_RECURRENCE(x1,x2,x3,NTERMS-2+edge,0,EMIT_BASIS);
#undef EMIT_BASIS
        }
    }
    for (int col = 0; col < nf; col += 3) {
        const int fields = nf-col < 3 ? nf-col : 3;
        double f[NSOURCE][2][3] = {0}, g[NSOURCE-NTERMS][2][9] = {0};
        trace_coefficients(fields,a+4*nv*col,f,g);
        int v = 0, u = 0;
        for (int p = 0; p < NTERMS; ++p)
            for (int n = p; n < NTERMS; ++n) {
                const int k = n*(n+1)/2+p;
                for (int im = 0; im <= (p != 0); ++im) {
                    for (int j = 0; j < fields; ++j) cf[(col+j)*kf+v] = f[k][im][j];
                    ++v;
                    if (n == NTERMS-1) continue;
                    for (int j = 0; j < 3*fields; ++j) cg[(3*col+j)*kg+u] = g[k][im][j];
                    ++u;
                }
            }
    }
    dgemm_("N","N",&nv,&ng,&kg,&one,hg,&nv,cg,&kg,&zero,grad,&nv);
    dgemm_("N","N",&nedge,&nf,&kf,&one,hf,&nedge,cf,&kf,&zero,values,&nedge);
    free(hg);
    return 0;
}
