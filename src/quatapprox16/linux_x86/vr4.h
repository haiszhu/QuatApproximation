/* What the kernels of order 4 share, FP64 AVX2: the cubics on the edges, the harmonic basis and its integral J over the patch, and
 * the terms at the root of R^2. A vector holds four targets or four nodes. The formulas are those of orders/vr4.f90. */
#ifndef QUATAPPROX16_QA4_X86_H
#define QUATAPPROX16_QA4_X86_H
#pragma GCC target("avx2,fma")
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <string.h>

typedef __m256d v4;
#define INLINE static inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")
#define ALL(a) _mm256_set1_pd(a)
/* a b + c and c - a b: the Makefile builds these files without contraction */
#define MA(a, b, c) _mm256_fmadd_pd(a, b, c)
#define NMA(a, b, c) _mm256_fnmadd_pd(a, b, c)
#define LOAD(p) _mm256_loadu_pd(p)

enum { NS = 10, NB = 12, NEVEN = 15, N = 25, GL8 = 8, PANEL = 6, PANEL_DLPN = 8 };
#define TERMS(d) ((d)*((d) + 1)/2)              /* the first even term of degree d; the odd ones follow NEVEN */
enum { STO_DLP = 10, STO_SLP = 11, STO_SLPN = 12, STO_DLPN = 13 };      /* rrq4_mod's numbers */
static const int fit_node[5] = {0, 1, 2, 3, 11};        /* the edge nodes of the harmonic fit */

/* By node l, the coefficients of u^k of the polynomial that is 1 at node l of a Gauss-Legendre rule and 0 at the others. */
static double cubic[4][4], gl6_u[6], gl6[6][6], gl8_u[8], gl8[8][8];
/* Those of degree 7 whose value, k < 4, or slope is 1 at a GL4 node, all other values and slopes there 0: they give the edge. */
static double hermite[8][8];
static pthread_once_t tables_once = PTHREAD_ONCE_INIT;
static void lagrange(int n, double *u, double *c)
{
    for (int i = 0; i < n; ++i) {
        double t = -cos(3.14159265358979323846*(i + 0.75)/(n + 0.5));
        for (int step = 0; step < 8; ++step) {
            double p0 = 1, p1 = t;
            for (int k = 2; k <= n; ++k) { const double p2 = ((2*k - 1)*t*p1 - (k - 1)*p0)/k; p0 = p1; p1 = p2; }
            t -= p1*(t*t - 1)/(n*(t*p1 - p0));
        }
        u[i] = t;
    }
    for (int l = 0; l < n; ++l) {
        double *p = c + n*l, scale = 1;
        int degree = 0;
        memset(p, 0, n*sizeof *p);
        p[0] = 1;
        for (int i = 0; i < n; ++i) {
            if (i == l) continue;
            for (int k = ++degree; k > 0; --k) p[k] = p[k - 1] - u[i]*p[k];
            p[0] *= -u[i];
            scale *= u[l] - u[i];
        }
        for (int k = 0; k < n; ++k) p[k] /= scale;
    }
}
static void make_tables(void)
{
    double u[4];
    lagrange(4, u, cubic[0]); lagrange(6, gl6_u, gl6[0]); lagrange(8, gl8_u, gl8[0]);
    for (int k = 0; k < 4; ++k) {
        const double *p = cubic[k], slope = p[1] + u[k]*(2*p[2] + u[k]*3*p[3]);
        double *h = hermite[k], *g = hermite[4 + k];
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) { h[i + j] += p[i]*p[j]; g[i + j + 1] += p[i]*p[j]; }
        for (int i = 0; i < 8; ++i) { g[i] -= u[k]*h[i]; h[i] -= 2*slope*g[i]; }
    }
}
/* Every kernel that needs the tables calls this first. */
static void need_tables(void) { pthread_once(&tables_once, make_tables); }

INLINE void transpose(v4 *a)
{
    const v4 l0 = _mm256_unpacklo_pd(a[0], a[1]), h0 = _mm256_unpackhi_pd(a[0], a[1]), l1 = _mm256_unpacklo_pd(a[2], a[3]), h1 = _mm256_unpackhi_pd(a[2], a[3]);
    a[0] = _mm256_permute2f128_pd(l0, l1, 0x20); a[1] = _mm256_permute2f128_pd(h0, h1, 0x20);
    a[2] = _mm256_permute2f128_pd(l0, l1, 0x31); a[3] = _mm256_permute2f128_pd(h0, h1, 0x31);
}
/* v(k) of four targets from their rows p, n >= 4. */
INLINE void columns(const int n, const double *const p[4], v4 *v)
{
    UNROLL for (int k = 0; k < n; k += 4) {
        const int k0 = k + 4 <= n ? k : n - 4;
        v4 a[4];
        UNROLL for (int l = 0; l < 4; ++l) a[l] = LOAD(p[l] + k0);
        transpose(a);
        UNROLL for (int l = 0; l < 4; ++l) v[k0 + l] = a[l];
    }
}

/* out(f) += the sum over k of w(k) t(by_k*k + by_f*f) at four targets. */
INLINE void combine(const int nf, const int nk, const v4 *w, const double *t, int by_k, int by_f, v4 *out)
{
    for (int f0 = 0; f0 < nf; f0 += 12) {
        const int n = nf - f0 < 12 ? nf - f0 : 12;
        v4 s[12];
        UNROLL for (int f = 0; f < n; ++f) s[f] = out[f0 + f];
        for (int k = 0; k < nk; ++k) UNROLL for (int f = 0; f < n; ++f) s[f] = MA(w[k], ALL(t[by_k*k + by_f*(f0 + f)]), s[f]);
        UNROLL for (int f = 0; f < n; ++f) out[f0 + f] = s[f];
    }
}

/* Four targets from j on, the last one repeated past the end, and their weights w of 1/R at the 12 edge nodes, from the
 * integrals of u^k/R, k = 0:3, on each edge. */
typedef struct { int n; int64_t id[4]; v4 t[3], w[NB], omega; } targets4;
INLINE v4 of_targets(const int64_t *id, const double *v, int by, int at)
{
    return _mm256_setr_pd(v[by*id[0] + at], v[by*id[1] + at], v[by*id[2] + at], v[by*id[3] + at]);
}
INLINE void targets_at(int64_t j, int64_t m, const double *tx, int64_t nm, const double *moments, const double *omega, targets4 *q)
{
    q->n = m - j < 4 ? (int)(m - j) : 4;
    for (int l = 0; l < 4; ++l) q->id[l] = j + (l < q->n ? l : q->n - 1);
    UNROLL for (int c = 0; c < 3; ++c) q->t[c] = of_targets(q->id, tx, 3, c);
    q->omega = of_targets(q->id, omega, 1, 0);
    UNROLL for (int e = 0; e < 3; ++e) {
        v4 a[4];
        UNROLL for (int l = 0; l < 4; ++l) a[l] = LOAD(moments + nm*(3*q->id[l] + e));
        transpose(a);
        UNROLL for (int k = 0; k < 4; ++k)
            q->w[4*e + k] = MA(a[3], ALL(cubic[k][3]), MA(a[2], ALL(cubic[k][2]), MA(a[1], ALL(cubic[k][1]), a[0]*cubic[k][0])));
    }
}
/* v(0:n-1) of the targets to out(ld,:). */
INLINE void put(const targets4 *q, const int n, const v4 *v, double *out, int ld)
{
    int k = 0;
    for (; k + 4 <= n; k += 4) {
        v4 a[4] = {v[k], v[k + 1], v[k + 2], v[k + 3]};
        transpose(a);
        for (int l = 0; l < q->n; ++l) _mm256_storeu_pd(out + ld*q->id[l] + k, a[l]);
    }
    for (; k < n; ++k) for (int l = 0; l < q->n; ++l) out[ld*q->id[l] + k] = v[k][l];
}

/* The harmonic basis: the even terms x^i y^j, i+j <= degree, extended from z = 0, then the odd ones of one degree less. */
INLINE void harmonic_basis(const int degree, v4 x, v4 y, v4 z, v4 *h)
{
    const v4 zz = z*z, xx = x*x, yy = y*y, xy = x*y;
    h[0] = ALL(1); h[1] = x; h[2] = y; h[15] = z;
    if (degree < 2) return;
    const v4 a = xx - zz, b = yy - zz;
    h[3] = a; h[4] = xy; h[5] = b; h[16] = z*x; h[17] = z*y;
    if (degree < 3) return;
    const v4 zz3 = 3*zz, a3 = NMA(zz, ALL(1./3), xx), b3 = NMA(zz, ALL(1./3), yy);
    h[6] = x*(xx - zz3); h[7] = y*a; h[8] = x*b; h[9] = y*(yy - zz3);
    h[18] = z*a3; h[19] = z*xy; h[20] = z*b3;
    if (degree < 4) return;
    const v4 z4 = zz*zz;
    h[10] = MA(xx, xx - 6*zz, z4); h[11] = xy*(xx - zz3); h[12] = MA(z4, ALL(1./3), NMA(zz, xx + yy, xx*yy));
    h[13] = xy*(yy - zz3); h[14] = MA(yy, yy - 6*zz, z4);
    h[21] = h[16]*a; h[22] = h[17]*a3; h[23] = h[16]*b3; h[24] = h[17]*b;
}
#define EVEN(i, j) (TERMS((i) + (j)) + (j))
#define ODD(i, j) (NEVEN + EVEN(i, j))

/* Its derivatives along d of degree up to 4, from the values h. */
INLINE void harmonic_slopes(const v4 *h, v4 a, v4 b, v4 c, v4 *g)
{
    g[0] = ALL(0); g[NEVEN] = c;
    UNROLL for (int d = 1; d <= 4; ++d)
        UNROLL for (int j = 0; j <= d; ++j) {
            const int i = d - j;
            v4 e = ALL(0), l = ALL(0);
            if (i) e = a*h[EVEN(i - 1, j)]*(double)i;
            if (j) e = MA(b*h[EVEN(i, j - 1)], ALL(j), e);
            if (i > 1) l = h[ODD(i - 2, j)]*(double)(i*(i - 1));
            if (j > 1) l = MA(h[ODD(i, j - 2)], ALL(j*(j - 1)), l);
            g[EVEN(i, j)] = NMA(c, l, e);
            if (d == 4) continue;
            v4 o = c*h[EVEN(i, j)];
            if (i) o = MA(a*h[ODD(i - 1, j)], ALL(i), o);
            if (j) o = MA(b*h[ODD(i, j - 1)], ALL(j), o);
            g[ODD(i, j)] = o;
        }
}

/* The coefficients of the derivatives of f(25) in x, y, z. */
static inline void harmonic_gradient(const double *f, double df[3][N])
{
    memset(df, 0, 3*sizeof *df);
    for (int d = 0; d < 4; ++d)
        for (int j = 0; j <= d; ++j) {
            const int i = d - j, at = EVEN(i, j), odd = NEVEN + at;
            df[0][at] = (i + 1)*f[EVEN(i + 1, j)];
            df[1][at] = (j + 1)*f[EVEN(i, j + 1)];
            df[2][at] = f[odd];
            if (d == 3) continue;
            df[0][odd] = (i + 1)*f[ODD(i + 1, j)];
            df[1][odd] = (j + 1)*f[ODD(i, j + 1)];
            df[2][odd] = -(i + 2)*(i + 1)*f[EVEN(i + 2, j)] - (j + 2)*(j + 1)*f[EVEN(i, j + 2)];
        }
}

/* J[h] of the terms up to degree at four targets, from the weights w of 1/R at the edge nodes and the solid angle. About t a
 * term of degree k gives -int (r x tau).grad h/(k R) du, r = s-t, and a shift by -t returns to the origin. */
INLINE void harmonic_row(const int degree, const targets4 *q, const double *s, const double *ds, v4 *row)
{
    const v4 *t = q->t;
    v4 h[N][NB], d[NB][3], g[N][3];
    for (int i = 0; i < NB; ++i) {
        v4 r[3], f[N];
        UNROLL for (int c = 0; c < 3; ++c) r[c] = ALL(s[3*i + c]) - t[c];
        UNROLL for (int c = 0; c < 3; ++c) d[i][c] = q->w[i]*NMA(r[(c + 1)%3], ALL(ds[3*i + (c + 2)%3]), r[(c + 2)%3]*ds[3*i + (c + 1)%3]);
        harmonic_basis(degree - 1, r[0], r[1], r[2], f);
        UNROLL for (int b = 0; b < TERMS(degree); ++b) h[b][i] = f[b];
        UNROLL for (int b = NEVEN; b < NEVEN + TERMS(degree - 1); ++b) h[b][i] = f[b];
    }
    for (int b = 0; b < NEVEN + TERMS(degree - 1); b = b == TERMS(degree) - 1 ? NEVEN : b + 1) {
        v4 a[6];
        UNROLL for (int c = 0; c < 6; ++c) a[c] = d[c/3][c%3]*h[b][c/3];
        UNROLL for (int i = 2; i < NB; ++i) UNROLL for (int c = 0; c < 3; ++c) a[3*(i%2) + c] = MA(d[i][c], h[b][i], a[3*(i%2) + c]);
        UNROLL for (int c = 0; c < 3; ++c) g[b][c] = a[c] + a[3 + c];
    }
    row[0] = -q->omega;
    UNROLL for (int k = 1; k <= degree; ++k)
        UNROLL for (int j = 0; j <= k; ++j) {
            const int i = k - j;
            v4 v = ALL(0);
            if (i) v = MA(g[EVEN(i - 1, j)][0], ALL((double)i/k), v);
            if (j) v = MA(g[EVEN(i, j - 1)][1], ALL((double)j/k), v);
            if (i > 1) v = NMA(g[ODD(i - 2, j)][2], ALL((double)(i*(i - 1))/k), v);
            if (j > 1) v = NMA(g[ODD(i, j - 2)][2], ALL((double)(j*(j - 1))/k), v);
            row[EVEN(i, j)] = v;
        }
    UNROLL for (int k = 0; k < degree; ++k)
        UNROLL for (int j = 0; j <= k; ++j) {
            const int i = k - j;
            v4 v = g[EVEN(i, j)][2];
            if (i) v = MA(g[ODD(i - 1, j)][0], ALL(i), v);
            if (j) v = MA(g[ODD(i, j - 1)][1], ALL(j), v);
            row[ODD(i, j)] = v*(1./(k + 1));
        }

    /* The shift: in z, then in x and y by Horner's rule run backward. */
    const v4 z = t[2], z2 = z*z*0.5, z3 = z2*z*(1./3), z4 = z3*z*0.25;
    v4 le[NEVEN], lo[NEVEN], e[NEVEN], o[NEVEN];
#define LAPLACE(out, in, i, j) do { v4 v_ = ALL(0); \
        if ((i) > 1) v_ = MA((in)[EVEN((i) - 2, j)], ALL((i)*((i) - 1)), v_); \
        if ((j) > 1) v_ = MA((in)[EVEN(i, (j) - 2)], ALL((j)*((j) - 1)), v_); \
        out = v_; } while (0)
    UNROLL for (int k = 0; k <= degree; ++k)
        UNROLL for (int j = 0; j <= k; ++j) {
            const int b = EVEN(k - j, j);
            v4 v = row[b];
            LAPLACE(le[b], row, k - j, j);
            LAPLACE(lo[b], row + NEVEN, k - j, j);
            if (k > 1) v = NMA(z, lo[b], NMA(z2, le[b], v));
            if (k > 3) {
                v4 a, c;
                LAPLACE(a, le, k - j, j);
                LAPLACE(c, lo, k - j, j);
                v = MA(z3, c, MA(z4, a, v));
            }
            e[b] = v;
            if (k == degree) continue;
            v = MA(z, row[b], row[NEVEN + b]);
            if (k > 1) v = NMA(z3, le[b], NMA(z2, lo[b], v));
            o[b] = v;
        }
#undef LAPLACE
    UNROLL for (int odd = 0; odd < 2; ++odd) {
        v4 *p = odd ? o : e;
        const int top = degree - odd;
        UNROLL for (int j = 0; j < top; ++j)
            UNROLL for (int a = top - j - 1; a >= 0; --a)
                UNROLL for (int i = a; i < top - j; ++i) p[EVEN(i + 1, j)] = MA(t[0], p[EVEN(i, j)], p[EVEN(i + 1, j)]);
        UNROLL for (int i = 0; i < top; ++i)
            UNROLL for (int a = top - i - 1; a >= 0; --a)
                UNROLL for (int j = a; j < top - i; ++j) p[EVEN(i, j + 1)] = MA(t[1], p[EVEN(i, j)], p[EVEN(i, j + 1)]);
        UNROLL for (int b = 0; b < TERMS(top + 1); ++b) row[odd*NEVEN + b] = p[b];
    }
}

/* The Stokes nodes by component, with grad f = a df/du + b df/dv on the surface. */
typedef struct { double x[3][NS], n[3][NS], a[3][NS], b[3][NS]; } patch4;
static inline void patch_at(const double *sx, const double *snx, const double *rts, const double *rps, patch4 *q)
{
    for (int s = 0; s < NS; ++s) {
        const double *u = rts + 3*s, *w = rps + 3*s, *p = snx + 3*s;
        const double r = 1/((u[1]*w[2] - u[2]*w[1])*p[0] + (u[2]*w[0] - u[0]*w[2])*p[1] + (u[0]*w[1] - u[1]*w[0])*p[2]);
        for (int i = 0; i < 3; ++i) {
            const int i1 = (i + 1)%3, i2 = (i + 2)%3;
            q->x[i][s] = sx[3*s + i]; q->n[i][s] = p[i];
            q->a[i][s] = r*(w[i1]*p[i2] - w[i2]*p[i1]);
            q->b[i][s] = r*(p[i1]*u[i2] - p[i2]*u[i1]);
        }
    }
}

/* The edges with the basis at their 12 nodes, four per vector. */
typedef struct { v4 s[3][3], tau[3][3], h[3][N]; } nodes4;
INLINE void nodes_at(const double *sxbd, const double *dsxbd, nodes4 *b)
{
    UNROLL for (int e = 0; e < 3; ++e) {
        static const int64_t id[3][4] = {{0, 1, 2, 3}, {4, 5, 6, 7}, {8, 9, 10, 11}};
        UNROLL for (int c = 0; c < 3; ++c) { b->s[e][c] = of_targets(id[e], sxbd, 3, c); b->tau[e][c] = of_targets(id[e], dsxbd, 3, c); }
        harmonic_basis(4, b->s[e][0], b->s[e][1], b->s[e][2], b->h[e]);
    }
}
/* f(25) of degree up to degree at the nodes, out(12). */
INLINE void at_nodes(const int degree, const nodes4 *b, const double *f, double *out)
{
    UNROLL for (int e = 0; e < 3; ++e) {
        v4 v = b->h[e][0]*f[0], o = b->h[e][NEVEN]*f[NEVEN];
        UNROLL for (int k = 1; k < TERMS(degree + 1); ++k) v = MA(b->h[e][k], ALL(f[k]), v);
        UNROLL for (int k = 1; k < TERMS(degree); ++k) o = MA(b->h[e][NEVEN + k], ALL(f[NEVEN + k]), o);
        _mm256_storeu_pd(out + 4*e, v + o);
    }
}

/* out(c,:) = tau x g(:,c) at the 12 nodes, and the derivatives themselves in g. */
static inline void turned(const double *dsxbd, const nodes4 *b, int degree, const double df[3][N], double g[3][NB], double out[3][NB])
{
    for (int c = 0; c < 3; ++c) { if (degree == 3) at_nodes(3, b, df[c], g[c]); else at_nodes(2, b, df[c], g[c]); }
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < NB; ++i) out[c][i] = dsxbd[3*i + (c + 1)%3]*g[(c + 2)%3][i] - dsxbd[3*i + (c + 2)%3]*g[(c + 1)%3][i];
}

/* The harmonic f(25,nc) with the values rhs(1:10,:) at the nodes sx, the derivatives rhs(11:20,:) along snx there and the values
 * rhs(21:25,:) at the edge nodes fit_node. Elimination by columns, four at a time, with partial pivoting. No rows change places:
 * a taken row has a zero in the later multipliers. The matrix has 28 rows, three of them zero, to fill the vectors. */
enum { FIT_ROWS = 28, FIT_V = FIT_ROWS/4, FIT_MOST = N + N };
static inline int harmonic_fit(int nc, const double *sx, const double *snx, const double *sxbd, const double *rhs, double *f)
{
    v4 A[FIT_MOST][FIT_V], L[N][FIT_V], left[FIT_V];
    int at[N];
    double inv[N];
    for (int q = 0; q < 4; ++q) {
        double x[4][3];
        v4 h[N], g[N], p[3], u[3];
        for (int l = 0; l < 4; ++l) {
            const int i = 4*q + l;
            memcpy(x[l], i < NS ? sx + 3*i : sxbd + 3*fit_node[i < NS + 5 ? i - NS : 4], sizeof x[l]);
        }
        for (int c = 0; c < 3; ++c) p[c] = _mm256_setr_pd(x[0][c], x[1][c], x[2][c], x[3][c]);
        harmonic_basis(4, p[0], p[1], p[2], h);
        const v4 on = _mm256_castsi256_pd(q == 3 ? _mm256_setr_epi64x(-1, -1, -1, 0) : _mm256_set1_epi64x(-1));
        for (int k = 0; k < N; ++k) A[k][q] = _mm256_and_pd(on, h[k]);
        if (q == 3) continue;
        const v4 some = _mm256_castsi256_pd(q == 2 ? _mm256_setr_epi64x(-1, -1, 0, 0) : _mm256_set1_epi64x(-1));
        for (int c = 0; c < 3; ++c)
            u[c] = q < 2 ? _mm256_setr_pd(snx[12*q + c], snx[12*q + 3 + c], snx[12*q + 6 + c], snx[12*q + 9 + c])
                         : _mm256_setr_pd(snx[24 + c], snx[27 + c], 0, 0);
        harmonic_slopes(h, u[0], u[1], u[2], g);
        for (int k = 0; k < N; ++k) A[k][4 + q] = _mm256_and_pd(some, g[k]);
    }
    for (int c = 0; c < nc; ++c) {
        double b[FIT_ROWS] = {0};
        memcpy(b, rhs + N*c, NS*sizeof *b); memcpy(b + NS, rhs + N*c + 2*NS, 5*sizeof *b); memcpy(b + 16, rhs + N*c + NS, NS*sizeof *b);
        for (int v = 0; v < FIT_V; ++v) A[N + c][v] = LOAD(b + 4*v);
    }
    for (int v = 0; v < FIT_V; ++v) left[v] = ALL(1);
#define AT(k, r) (((const double *)A[k])[r])
#define LT(k, r) (((const double *)L[k])[r])
    for (int k0 = 0; k0 < N; k0 += 4) {
        const int k1 = k0 + 4 < N ? k0 + 4 : N;
        for (int j = k0; j < k1; ++j) {
            v4 a[FIT_V], size[FIT_V], most = ALL(0);
            UNROLL for (int v = 0; v < FIT_V; ++v) a[v] = A[j][v];
            for (int k = k0; k < j; ++k) {
                double u = AT(j, at[k]);
                for (int i = k0; i < k; ++i) u -= LT(i, at[k])*AT(j, at[i]);
                ((double *)A[j])[at[k]] = u;
            }
            for (int k = k0; k < j; ++k) { const v4 u = ALL(AT(j, at[k])); UNROLL for (int v = 0; v < FIT_V; ++v) a[v] = NMA(u, L[k][v], a[v]); }
            UNROLL for (int v = 0; v < FIT_V; ++v) {
                A[j][v] = a[v];
                a[v] = a[v]*left[v];
                size[v] = _mm256_andnot_pd(ALL(-0.0), a[v]);
                most = _mm256_max_pd(most, size[v]);
            }
            const __m128d half = _mm_max_pd(_mm256_castpd256_pd128(most), _mm256_extractf128_pd(most, 1));
            const double best = _mm_cvtsd_f64(_mm_max_sd(half, _mm_unpackhi_pd(half, half)));
            if (!(best > 0) || !(best < INFINITY)) return j + 1;
            unsigned place = 0;
            UNROLL for (int v = 0; v < FIT_V; ++v) place |= (unsigned)_mm256_movemask_pd(_mm256_cmp_pd(size[v], ALL(best), _CMP_EQ_OQ)) << 4*v;
            at[j] = __builtin_ctz(place);
            inv[j] = 1/AT(j, at[j]);
            ((double *)left)[at[j]] = 0;
            UNROLL for (int v = 0; v < FIT_V; ++v) L[j][v] = a[v]*inv[j];
            ((double *)L[j])[at[j]] = 0;
        }
        if (k1 - k0 < 4) {              /* the last column */
            for (int j = k1; j < N + nc; ++j) { const v4 u = ALL(AT(j, at[k0])); for (int v = 0; v < FIT_V; ++v) A[j][v] = NMA(u, L[k0][v], A[j][v]); }
            break;
        }
        const int *p = at + k0;
        const double l10 = LT(k0, p[1]), l20 = LT(k0, p[2]), l30 = LT(k0, p[3]), l21 = LT(k0 + 1, p[2]), l31 = LT(k0 + 1, p[3]), l32 = LT(k0 + 2, p[3]);
        for (int j = k1; j < N + nc; ++j) {
            const double u0 = AT(j, p[0]), u1 = AT(j, p[1]) - l10*u0, u2 = AT(j, p[2]) - l20*u0 - l21*u1, u3 = AT(j, p[3]) - l30*u0 - l31*u1 - l32*u2;
            const v4 a = ALL(u0), b = ALL(u1), c = ALL(u2), d = ALL(u3);
            UNROLL for (int v = 0; v < FIT_V; ++v)
                A[j][v] = NMA(d, L[k0 + 3][v], NMA(c, L[k0 + 2][v], NMA(b, L[k0 + 1][v], NMA(a, L[k0][v], A[j][v]))));
        }
    }
    for (int c = 0; c < nc; ++c)
        for (int j = N - 1; j >= 0; --j) {
            const double x = f[N*c + j] = AT(N + c, at[j])*inv[j];
            UNROLL for (int v = 0; v < FIT_V; ++v) A[N + c][v] = NMA(ALL(x), A[j][v], A[N + c][v]);
        }
#undef AT
#undef LT
    return 0;
}
#endif
