/* The parts of the order-8 kernels that edges_vr8.c and fit_vr8.c and edges_vr8.c share:
 * harmonics, the quaternion fit, the edges of a patch and the edge integrals
 * of the harmonics, FP64.
 *
 * Harmonics B(n,m) are packed as real m=0, then real and imaginary parts for
 * m=1..n, at n*n, n*n+2m-1 and n*n+2m, polar axis = coordinate 1. They obey
 *   B(n,m)(s+t) = sum B(h,k)(s) B(n-h,m-k)(t),  B(n,-m) = (-1)^m conj B(n,m),
 *   d1 B(n,m) = B(n-1,m),  (d2 +- i d3) B(n,m) = +-B(n-1,m+-1). */
#ifndef QA8_KERNELS_H
#define QA8_KERNELS_H
#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef double v2 __attribute__((vector_size(16)));
typedef int64_t i2 __attribute__((vector_size(16)));
#define INLINE static inline __attribute__((always_inline))
#define LANE(b, i) __builtin_shufflevector((b), (b), (i), (i))
#define ZIP(a, b, i) __builtin_shufflevector((a), (b), (i), (i) + 2)
#define NOINLINE static __attribute__((noinline, unused))
#define SHARED static __attribute__((unused))

enum {
    NV = 36,                             /* VR8 nodes */
    NF = 56, NP = NF/2,                  /* VR10 nodes of the fit, the last one twice, in vectors of two */
    NMAX = 10, NHMAX = (NMAX + 1)*(NMAX + 1), NH = NMAX*NMAX,
    GMAX = 12, CHUNK = 64
};
enum { DLP = 1, SLPN = 2, SLP = 3, DLPN = 4, DLPNN = 5, STO_DLP = 10, STO_SLP = 11, STO_SLPN = 12, STO_DLPN = 13 };
static const double fact[12] = {1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800};

INLINE v2 both(double a) { return (v2){a, a}; }
INLINE v2 load(const double *p) { v2 v; memcpy(&v, p, sizeof v); return v; }
INLINE void store(double *p, v2 v) { memcpy(p, &v, sizeof v); }
INLINE double hsum(v2 v) { return v[0] + v[1]; }
INLINE v2 pick(i2 m, v2 a, v2 b) { return (v2)((m & (i2)a) | (~m & (i2)b)); }
INLINE v2 vmax(v2 a, v2 b) { return pick(a > b, a, b); }

int32_t qa8_lap3d_fit(int nd, int potential, const double *x, const double *order, const double *rhs, double *F, double *P);
void qa8_gemm(int32_t m, int32_t n, int32_t k, const double *a, int32_t lda, const double *b, int32_t ldb, double *c, int32_t ldc);
void qa8_paired_gemm(int32_t m, int32_t ne, int32_t no, const double *a, int32_t lda, const double *pe, const double *po, int32_t ldb,
                     const int32_t *pa, const int32_t *pb, double *c, int32_t ldc);

/* ---- Harmonics. ---- */

/* b[k*n+i], k < (L+1)^2, at n vectors of points. */
INLINE void harmonics(int L, int n, const v2 *x, const v2 *y, const v2 *z, v2 *b)
{
    v2 r2[n];
    for (int i = 0; i < n; ++i) {
        r2[i] = x[i]*x[i] + y[i]*y[i] + z[i]*z[i];
        b[i] = both(1);
        if (!L) continue;
        b[n + i] = x[i];
        b[2*n + i] = -0.5*y[i];
        b[3*n + i] = -0.5*z[i];
    }
    for (int l = 2; l <= L; ++l) {
        v2 *c = b + l*l*n;
        const v2 *p = b + (l - 1)*(l - 1)*n, *q = b + (l - 2)*(l - 2)*n;
        for (int k = 0; k < 2*l - 3; ++k) {
            const int m = (k + 1)/2;
            const double s = 1.0/(l*l - m*m), t = (2*l - 1)*s;
            for (int i = 0; i < n; ++i) c[k*n + i] = t*x[i]*p[k*n + i] - s*r2[i]*q[k*n + i];
        }
        const v2 *re = p + (2*l - 3)*n, *im = re + n;
        const double s = -0.5/l;
        for (int i = 0; i < n; ++i) {
            c[(2*l - 3)*n + i] = x[i]*re[i];
            c[(2*l - 2)*n + i] = x[i]*im[i];
            c[(2*l - 1)*n + i] = s*(y[i]*re[i] - z[i]*im[i]);
            c[2*l*n + i] = s*(y[i]*im[i] + z[i]*re[i]);
        }
    }
}

/* Packed coefficients of the three derivatives of u = sum c_k B_k in the
 * degrees n0 to N; g has degree N-1. Strides are cs and gs, the components gd apart. */
SHARED void gradient_coefficients(int n0, int N, const double *c, int cs, double *g, int gs, int gd)
{
    for (int k = (n0 - 1)*(n0 - 1); k < N*N; ++k)
        for (int a = 0; a < 3; ++a) g[a*gd + k*gs] = 0;
    double *g1 = g, *g2 = g + gd, *g3 = g + 2*gd;
    for (int n = n0; n <= N; ++n) {
        const double *p = c + n*n*cs;
        const int o = (n - 1)*(n - 1);
#define RE(m) (o + ((m) ? 2*(m) - 1 : 0))*gs
#define IM(m) (o + 2*(m))*gs
        g1[RE(0)] += p[0];
        if (n > 1) { g2[RE(1)] += p[0]; g3[IM(1)] += p[0]; }
        for (int m = 1; m <= n; ++m) {
            const double re = p[(2*m - 1)*cs], im = p[2*m*cs];
            if (m < n) { g1[RE(m)] += re; g1[IM(m)] += im; }
            if (m + 1 < n) {
                g2[RE(m + 1)] += 0.5*re; g2[IM(m + 1)] += 0.5*im;
                g3[IM(m + 1)] += 0.5*re; g3[RE(m + 1)] -= 0.5*im;
            }
            g2[RE(m - 1)] -= 0.5*re;
            g3[RE(m - 1)] -= 0.5*im;
            if (m > 1) { g2[IM(m - 1)] -= 0.5*im; g3[IM(m - 1)] += 0.5*re; }
        }
#undef RE
#undef IM
    }
}

/* ---- Quaternion LU, two rows per vector. ----
 * Matrices are a[column][row/2][component]. */
typedef v2 column[NP][4];

/* c -= l*u for one quaternion u broadcast from (u0,u1),(u2,u3). */
#define QMSUB(...) QMSUBS(v2, LANE, __VA_ARGS__)
#define QMSUBS(v2, LANE, c0, c1, c2, c3, l, p, q) do { \
        const v2 l0_ = (l)[0], l1_ = (l)[1], l2_ = (l)[2], l3_ = (l)[3]; \
        c0 -= l0_*LANE(p, 0); c1 -= l0_*LANE(p, 1); c2 -= l0_*LANE(q, 0); c3 -= l0_*LANE(q, 1); \
        c0 += l1_*LANE(p, 1); c1 -= l1_*LANE(p, 0); c2 += l1_*LANE(q, 1); c3 -= l1_*LANE(q, 0); \
        c0 += l2_*LANE(q, 0); c1 -= l2_*LANE(q, 1); c2 -= l2_*LANE(p, 0); c3 += l2_*LANE(p, 1); \
        c0 += l3_*LANE(q, 1); c1 += l3_*LANE(q, 0); c2 -= l3_*LANE(p, 1); c3 -= l3_*LANE(p, 0); \
    } while (0)

INLINE void get(const column a, int row, double q[4])
{
    for (int c = 0; c < 4; ++c) q[c] = ((const double *)&a[row >> 1][c])[row & 1];
}
INLINE void put(column a, int row, const double q[4])
{
    for (int c = 0; c < 4; ++c) ((double *)&a[row >> 1][c])[row & 1] = q[c];
}
INLINE void mul(double r[4], const double a[4], const double b[4])
{
    r[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
    r[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
    r[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
    r[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
}

/* c(lo:hi) -= sum of four columns l_k(lo:hi) times the quaternions u_k. */
INLINE void rank4(int lo, int hi, const v2 (*const l[4])[4], const v2 u[4][2], v2 (*c)[4])
{
    int i = lo;
    /* Two rows at a time keep eight independent sums going. */
    for (; i + 1 < hi; i += 2) {
        v2 c0 = c[i][0], c1 = c[i][1], c2 = c[i][2], c3 = c[i][3];
        v2 d0 = c[i + 1][0], d1 = c[i + 1][1], d2 = c[i + 1][2], d3 = c[i + 1][3];
        QMSUB(c0, c1, c2, c3, l[0][i], u[0][0], u[0][1]); QMSUB(d0, d1, d2, d3, l[0][i + 1], u[0][0], u[0][1]);
        QMSUB(c0, c1, c2, c3, l[1][i], u[1][0], u[1][1]); QMSUB(d0, d1, d2, d3, l[1][i + 1], u[1][0], u[1][1]);
        QMSUB(c0, c1, c2, c3, l[2][i], u[2][0], u[2][1]); QMSUB(d0, d1, d2, d3, l[2][i + 1], u[2][0], u[2][1]);
        QMSUB(c0, c1, c2, c3, l[3][i], u[3][0], u[3][1]); QMSUB(d0, d1, d2, d3, l[3][i + 1], u[3][0], u[3][1]);
        c[i][0] = c0; c[i][1] = c1; c[i][2] = c2; c[i][3] = c3;
        c[i + 1][0] = d0; c[i + 1][1] = d1; c[i + 1][2] = d2; c[i + 1][3] = d3;
    }
    for (; i < hi; ++i)
        for (int k = 0; k < 4; ++k) QMSUB(c[i][0], c[i][1], c[i][2], c[i][3], l[k][i], u[k][0], u[k][1]);
}

/* The product l u of two quaternions takes eight real products of sums:
 *   A = (l0+l1)(u0+u1),  B = (l3-l2)(u2-u3),  C = (l0-l1)(u2+u3),  D = (l2+l3)(u0-u1),
 *   E = (l1+l3)(u1+u2)/2, F = (l1-l3)(u1-u2)/2, G = (l0+l2)(u0-u3)/2, H = (l0-l2)(u0+u3)/2,
 *   l u = [B - (E+F) + (G+H), A - (E+F) - (G+H), C + (E-F) + (G-H), D + (E-F) - (G-H)].
 * The factors of four u, as (A, B), (C, D), (H, E) and (G, -F). */
INLINE void right_factors(const v2 u[4][2], v2 g[4][4])
{
#pragma GCC unroll 4
    for (int k = 0; k < 4; ++k) {
        const v2 a = ZIP(u[k][0], u[k][1], 0), b = ZIP(u[k][0], u[k][1], 1);   /* (u0,u2), (u1,u3) */
        const v2 s = a + b, d = a - b;                                       /* (u0+u1,u2+u3), (u0-u1,u2-u3) */
        const v2 x = ZIP(u[k][0], u[k][1], 0), y = {u[k][1][1], u[k][0][1]};   /* (u0,u2), (u3,u1) */
        const v2 p = 0.5*(x + y), m = 0.5*(x - y);                             /* (H, E), (G, -F) */
        g[k][0] = (v2){s[0], d[1]};
        g[k][1] = (v2){s[1], d[0]};
        g[k][2] = p;
        g[k][3] = m;
    }
}
/* The products, and vectors of WIDE doubles with rows of one or two columns, or the platform's own */
#ifdef PRODUCTS
#include PRODUCTS
#else
typedef v2 wide;
enum { WIDE = 2 };
#define WLANE LANE
#define WZIP ZIP
#define SPREAD(v, i) LANE(v, i)                                         /* one entry */
INLINE wide take(const double *p, int part) { return part ? (v2){p[0], 0} : load(p); }
INLINE void give(double *p, wide v, int part) { if (part) p[0] = v[0]; else store(p, v); }
INLINE wide wjoin(const v2 *a, const v2 *b) { (void)b; return *a; }
INLINE void wsplit(v2 *a, v2 *b, wide v) { (void)b; *a = v; }
INLINE double wsum(wide v) { return hsum(v); }

/* W vectors of rows by four targets. */
INLINE void product_block(int W, int nb, int nv, const double *p, const v2 *q, int np, v2 out[4][7])
{
    v2 s[4][7];
#pragma GCC unroll 7
    for (int r = 0; r < W; ++r) s[0][r] = s[1][r] = s[2][r] = s[3][r] = both(0);
    for (int k = 0; k < nb; ++k, p += 2*nv, q += np) {
        const v2 q0 = q[0], q1 = q[1];
#pragma GCC unroll 7
        for (int r = 0; r < W; ++r) {
            const v2 v = load(p + 2*r);
            s[0][r] += v*LANE(q0, 0); s[1][r] += v*LANE(q0, 1);
            s[2][r] += v*LANE(q1, 0); s[3][r] += v*LANE(q1, 1);
        }
    }
#pragma GCC unroll 7
    for (int r = 0; r < W; ++r) for (int h = 0; h < 4; ++h) out[h][r] = s[h][r];
}

/* The same for up to three vectors of rows by eight targets, to out ld apart, n of them. */
INLINE void product_narrow(int W, int nb, int nv, const double *p, const v2 *q, int np, int n, double *out, int ld)
{
    v2 s[8][3];
#pragma GCC unroll 8
    for (int h = 0; h < 8; ++h)
#pragma GCC unroll 3
        for (int r = 0; r < W; ++r) s[h][r] = both(0);
    for (int k = 0; k < nb; ++k, p += 2*nv, q += np)
#pragma GCC unroll 4
        for (int h = 0; h < 4; ++h) {
            const v2 t = q[h];
#pragma GCC unroll 3
            for (int r = 0; r < W; ++r) {
                const v2 v = load(p + 2*r);
                s[2*h][r] += v*LANE(t, 0); s[2*h + 1][r] += v*LANE(t, 1);
            }
        }
    for (int h = 0; h < 8 && h < n; ++h)
#pragma GCC unroll 3
        for (int r = 0; r < W; ++r) store(out + h*ld + 2*r, s[h][r]);
}

/* out(nr,n) = sum_k a[k*nr+.] b[k*np+j]: nr rows, even, by n targets in
 * vectors, nb terms. Few wide blocks keep the short sums over k rare, and few rows take
 * eight targets at once. */
NOINLINE void product(int nr, int nb, int n, const double *a, const v2 *b, int np, double *out, int ld)
{
    const int nv = nr/2, blocks = (nv + 4)/5;
    int j = 0;
    if (nv < 4 || nv == 6)
        for (; j + 8 <= 2*np && j < n; j += 8) {
            double *o = out + j*ld;
            const v2 *q = b + j/2;
            if (nv == 1) product_narrow(1, nb, 1, a, q, np, n - j, o, ld);
            else if (nv == 2) product_narrow(2, nb, 2, a, q, np, n - j, o, ld);
            else for (int i = 0; i < nv; i += 3) product_narrow(3, nb, nv, a + 2*i, q, np, n - j, o + 2*i, ld);
        }
    for (; j < n; j += 4)
        for (int l = 0, i = 0; l < blocks; ++l) {
            const int w = (nv - i)/(blocks - l);
            const double *p = a + 2*i;
            const v2 *q = b + j/2;
            v2 s[4][7];
            switch (w) {
            case 7: product_block(7, nb, nv, p, q, np, s); break;
            case 6: product_block(6, nb, nv, p, q, np, s); break;
            case 5: product_block(5, nb, nv, p, q, np, s); break;
            case 4: product_block(4, nb, nv, p, q, np, s); break;
            case 3: product_block(3, nb, nv, p, q, np, s); break;
            case 2: product_block(2, nb, nv, p, q, np, s); break;
            default: product_block(1, nb, nv, p, q, np, s);
            }
            for (int h = 0; h < 4 && j + h < n; ++h)
                for (int r = 0; r < w; ++r) store(out + (j + h)*ld + 2*(i + r), s[h][r]);
            i += w;
        }
}

/* The quaternion_product from the factors l and r of its real products. */
INLINE void quaternion_block(int W, int K, int m, const v2 *l, int nl, const v2 *r, int nr, int np, int add, v2 (*const c[4])[4])
{
    v2 x[4][4][7], s[4][7];
#pragma GCC unroll 4
    for (int h = 0; h < 4; ++h) product_block(W, K, m/2, (const double *)(l + (4 + h)*nl), r + (4 + h)*nr, np, x[h]);
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j)
#pragma GCC unroll 7
        for (int i = 0; i < W; ++i) {
            const v2 e = x[0][j][i], f = x[1][j][i], g = x[2][j][i], w = x[3][j][i];
            const v2 p = e + f, q = g + w, u = f - e, t = w - g;
            x[0][j][i] = p + q; x[1][j][i] = p - q; x[2][j][i] = u + t; x[3][j][i] = u - t;
        }
    /* the component that takes the real product h */
    static const int to[4] = {1, 0, 2, 3};
#pragma GCC unroll 4
    for (int h = 0; h < 4; ++h) {
        const double *p = (const double *)(l + h*nl);
        const v2 *q = r + h*nr;
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j)
#pragma GCC unroll 7
            for (int i = 0; i < W; ++i) s[j][i] = add ? c[j][i][to[h]] + x[h][j][i] : x[h][j][i];
        for (int k = 0; k < K; ++k, p += m, q += np) {
            const v2 q0 = q[0], q1 = q[1];
#pragma GCC unroll 7
            for (int i = 0; i < W; ++i) {
                const v2 a = load(p + 2*i);
                s[0][i] -= a*LANE(q0, 0); s[1][i] -= a*LANE(q0, 1); s[2][i] -= a*LANE(q1, 0); s[3][i] -= a*LANE(q1, 1);
            }
        }
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j)
#pragma GCC unroll 7
            for (int i = 0; i < W; ++i) c[j][i][to[h]] = s[j][i];
    }
}
INLINE void quaternion_blocks(int m, int K, int n, const v2 *l, const v2 *r, int add, column *c, int rc)
{
    const int np = n/2, nl = K*m/2, nr = K*np, blocks = (m/2 + 4)/5;
    for (int j = 0; j < n; j += 4)
        for (int t = 0, i = 0; t < blocks; ++t) {
            const int w = (m/2 - i)/(blocks - t);
            v2 (*const q[4])[4] = {c[j] + rc/2 + i, c[j + 1] + rc/2 + i, c[j + 2] + rc/2 + i, c[j + 3] + rc/2 + i};
            if (w == 5) quaternion_block(5, K, m, l + i, nl, r + j/2, nr, np, add, q);
            else if (w == 4) quaternion_block(4, K, m, l + i, nl, r + j/2, nr, np, add, q);
            else quaternion_block(3, K, m, l + i, nl, r + j/2, nr, np, add, q);
            i += w;
        }
}
#endif
/* c(rc:rc+m,n) -= a(ra:ra+m,K) b(rb:rb+K,n) for quaternions, by those eight real products.
 * m and K are even, n a multiple of four. Without add c is minus the product, and its rows
 * may be those of b. */
NOINLINE void quaternion_product(int m, int K, int n, const column *a, int ra, const column *b, int rb, int add, column *c, int rc)
{
    const int np = n/2, nl = K*m/2, nr = K*np;
    static _Thread_local v2 l[8*NP*NF], r[8*NF*(NV/2 + 8)];   /* MATLAB gives a thread 512 KB of stack */
    for (int k = 0; k < K; ++k)
        for (int i = 0; i < m/2; ++i) {
            const v2 *q = a[k][ra/2 + i], a0 = q[0], a1 = q[1], a2 = q[2], a3 = q[3];
            v2 *o = l + k*(m/2) + i;
            o[0] = a0 + a1; o[nl] = a3 - a2; o[2*nl] = a0 - a1; o[3*nl] = a2 + a3;
            o[4*nl] = a1 + a3; o[5*nl] = a1 - a3; o[6*nl] = a0 + a2; o[7*nl] = a0 - a2;
        }
    for (int j = 0; j < n; j += 2)
        for (int k = 0; k < K; ++k) {
            const v2 *p = b[j][(rb + k) >> 1], *q = b[j + 1][(rb + k) >> 1];
            v2 u[4], *o = r + k*np + j/2;
#pragma GCC unroll 4
            for (int h = 0; h < 4; ++h) u[h] = k & 1 ? ZIP(p[h], q[h], 1) : ZIP(p[h], q[h], 0);
            o[0] = u[0] + u[1]; o[nr] = u[2] - u[3]; o[2*nr] = u[2] + u[3]; o[3*nr] = u[0] - u[1];
            o[4*nr] = 0.5*(u[1] + u[2]); o[5*nr] = 0.5*(u[1] - u[2]); o[6*nr] = 0.5*(u[0] - u[3]); o[7*nr] = 0.5*(u[0] + u[3]);
        }
    quaternion_blocks(m, K, n, l, r, add, c, rc);
}

/* The rows k0 to k0+3 of a column as the four quaternions of rank4. */
INLINE void four_rows(const v2 (*c)[4], v2 u[4][2])
{
#pragma GCC unroll 2
    for (int i = 0; i < 2; ++i) {
        u[2*i][0] = ZIP(c[i][0], c[i][1], 0); u[2*i][1] = ZIP(c[i][2], c[i][3], 0);
        u[2*i + 1][0] = ZIP(c[i][0], c[i][1], 1); u[2*i + 1][1] = ZIP(c[i][2], c[i][3], 1);
    }
}

/* Swap the rows k and pivot[k] of the columns c for k0 <= k < k1. */
INLINE void swap_rows(int k0, int k1, const int *pivot, int nc, column *c)
{
    for (int k = k0; k < k1; ++k) {
        const int p = pivot[k];
        for (int j = 0; p != k && j < nc; ++j) {
            double x[4], y[4];
            get(c[j], k, x); get(c[j], p, y);
            put(c[j], k, y); put(c[j], p, x);
        }
    }
}

/* Columns k0 to k0+3 of the factorization, by columns, and their unit lower part
 * without the ones in low. A row moves up only if its modulus exceeds the current
 * one threefold: the caller orders the nodes for a flat triangle. */
INLINE void panel(int n, int k0, column *a, column *low, double inv[NF][4], int *pivot)
{
    for (int t = 0; t < 4; ++t) {
        const int k = k0 + t, first = k >> 1;
        v2 (*ak)[4] = a[k], (*lk)[4] = low[t], u[3][2];
        for (int h = 0; h < t; ++h) {
            double p[4], q[4], r[4], z[4];
            get(ak, k0 + h, p);
            u[h][0] = (v2){p[0], p[1]}; u[h][1] = (v2){p[2], p[3]};
            for (int i = h + 1; i < t; ++i) {
                get(low[h], k0 + i, q); get(ak, k0 + i, r);
                mul(z, q, p);
                for (int c = 0; c < 4; ++c) r[c] -= z[c];
                put(ak, k0 + i, r);
            }
        }
        double above[4] = {0};
        if (t & 1) get(ak, k - 1, above);
        v2 norm[NP], top = both(-1);
        for (int i = first; i < n/2; ++i) {
            v2 c0 = ak[i][0], c1 = ak[i][1], c2 = ak[i][2], c3 = ak[i][3];
            if (t > 0) QMSUB(c0, c1, c2, c3, low[0][i], u[0][0], u[0][1]);
            if (t > 1) QMSUB(c0, c1, c2, c3, low[1][i], u[1][0], u[1][1]);
            if (t > 2) QMSUB(c0, c1, c2, c3, low[2][i], u[2][0], u[2][1]);
            ak[i][0] = c0; ak[i][1] = c1; ak[i][2] = c2; ak[i][3] = c3;
            norm[i] = c0*c0 + c1*c1 + c2*c2 + c3*c3;
            if (i == first && (t & 1)) norm[i][0] = -1;
            top = vmax(norm[i], top);
        }
        if (t & 1) put(ak, k - 1, above);
        double best = top[0] > top[1] ? top[0] : top[1], size = norm[first][t & 1];
        pivot[k] = k;
        if (best > 9*size) {
            int p = k;
            while (norm[p >> 1][p & 1] != best) ++p;
            pivot[k] = p;
            swap_rows(k, k + 1, pivot, 4, a + k0);
            swap_rows(k, k + 1, pivot, t, low);
            size = best;
        }
        get(ak, k, inv[k]);
        const double s = 1/size;
        inv[k][0] *= s;
        for (int c = 1; c < 4; ++c) inv[k][c] *= -s;
        const v2 m0 = {-inv[k][0], -inv[k][1]}, m1 = {-inv[k][2], -inv[k][3]};
        double diag[4];
        get(ak, k, diag);
        for (int i = first; i < n/2; ++i) {
            v2 c0 = both(0), c1 = c0, c2 = c0, c3 = c0;
            QMSUB(c0, c1, c2, c3, ak[i], m0, m1);
            ak[i][0] = lk[i][0] = c0; ak[i][1] = lk[i][1] = c1; ak[i][2] = lk[i][2] = c2; ak[i][3] = lk[i][3] = c3;
        }
        const double zero[4] = {0};
        for (int i = k0; i <= k; ++i) put(lk, i, zero);
        put(ak, k, diag);
        if (t & 1) put(ak, k - 1, above);
    }
}

/* The rows k0 to k0+3 of nc columns c times the inverse of the unit lower triangle in low,
 * whose other entries are not used. */
INLINE void lower_rows(int k0, int nc, const column *low, column *c)
{
    const int b = k0 >> 1;
    wide l[3][2][4];
    for (int k = 0; k < 3; ++k)
        for (int i = 0; i < 2; ++i)
            for (int h = 0; h < 4; ++h) {
                const v2 v = low[k][b + i][h], u = 2*i > k ? v : 2*i + 1 > k ? (v2){0, v[1]} : both(0);
                l[k][i][h] = wjoin(&u, &u);
            }
    for (int j = 0; j < nc; j += WIDE/2) {
        const int last = j + WIDE/2 > nc ? j : j + WIDE/2 - 1;
        v2 (*x)[4] = c[j] + b, (*y)[4] = c[last] + b;
        wide r[2][4];
#pragma GCC unroll 2
        for (int i = 0; i < 2; ++i)
#pragma GCC unroll 4
            for (int h = 0; h < 4; ++h) r[i][h] = wjoin(&x[i][h], &y[i][h]);
#pragma GCC unroll 3
        for (int k = 0; k < 3; ++k) {
            const wide *q = r[k >> 1];
            const wide u0 = k & 1 ? WZIP(q[0], q[1], 1) : WZIP(q[0], q[1], 0), u1 = k & 1 ? WZIP(q[2], q[3], 1) : WZIP(q[2], q[3], 0);
#pragma GCC unroll 2
            for (int i = k >> 1; i < 2; ++i) QMSUBS(wide, WLANE, r[i][0], r[i][1], r[i][2], r[i][3], l[k][i], u0, u1);
        }
#pragma GCC unroll 2
        for (int i = 0; i < 2; ++i)
#pragma GCC unroll 4
            for (int h = 0; h < 4; ++h) wsplit(&x[i][h], &y[i][h], r[i][h]);
    }
}

/* c(lo:hi) -= l(lo:hi,1:K) times the K quaternions of g, for two columns c and d, by the
 * same products. hi-lo is even. */
INLINE void rows_pair(int K, int lo, int hi, const column *l, const v2 (*g)[2][4], v2 (*c)[4], v2 (*d)[4])
{
    for (int i = lo; i < hi; i += WIDE/2) {
#define ROWS(a, h) wjoin(a[i] + h, a[i + WIDE/2 - 1] + h)
#define PUT(a, h, v) wsplit(a[i] + h, a[i + WIDE/2 - 1] + h, v)
        wide c0 = ROWS(c, 0), c1 = ROWS(c, 1), c2 = ROWS(c, 2), c3 = ROWS(c, 3), e = {0}, f = e, p = e, q = e;
        wide d0 = ROWS(d, 0), d1 = ROWS(d, 1), d2 = ROWS(d, 2), d3 = ROWS(d, 3), r = e, s = e, t = e, u = e;
        for (int k = 0; k < K; ++k) {
            const wide l0 = ROWS(l[k], 0), l1 = ROWS(l[k], 1), l2 = ROWS(l[k], 2), l3 = ROWS(l[k], 3);
            const wide m0 = l0 + l1, m1 = l3 - l2, m2 = l0 - l1, m3 = l2 + l3, m4 = l1 + l3, m5 = l1 - l3, m6 = l0 + l2, m7 = l0 - l2;
            const v2 *x = g[k][0], *y = g[k][1];
            c1 -= m0*SPREAD(x[0], 0); c0 -= m1*SPREAD(x[0], 1); c2 -= m2*SPREAD(x[1], 0); c3 -= m3*SPREAD(x[1], 1);
            e += m4*SPREAD(x[2], 1); f += m5*SPREAD(x[3], 1); p += m6*SPREAD(x[3], 0); q += m7*SPREAD(x[2], 0);
            d1 -= m0*SPREAD(y[0], 0); d0 -= m1*SPREAD(y[0], 1); d2 -= m2*SPREAD(y[1], 0); d3 -= m3*SPREAD(y[1], 1);
            r += m4*SPREAD(y[2], 1); s += m5*SPREAD(y[3], 1); t += m6*SPREAD(y[3], 0); u += m7*SPREAD(y[2], 0);
        }
        const wide a0 = e - f, a1 = e + f, a2 = p + q, a3 = p - q, b0 = r - s, b1 = r + s, b2 = t + u, b3 = t - u;
        PUT(c, 0, c0 + (a0 - a2)); PUT(c, 1, c1 + (a0 + a2)); PUT(c, 2, c2 - (a1 + a3)); PUT(c, 3, c3 - (a1 - a3));
        PUT(d, 0, d0 + (b0 - b2)); PUT(d, 1, d1 + (b0 + b2)); PUT(d, 2, d2 - (b1 + b3)); PUT(d, 3, d3 - (b1 - b3));
#undef ROWS
#undef PUT
    }
}

/* c(lo:hi) -= l(lo:hi,1:K) c(k0:k0+K) for nc columns c and the K = 4 or 8 columns l, in rows. */
INLINE void eliminate_rows(int k0, int K, int lo, int hi, int nc, const column *l, column *c)
{
    int j = 0;
    if (hi - lo > 4 && K == 8 && nc > 11) {
        j = nc/4*4;
        quaternion_product(hi - lo, K, j, l, lo, (const column *)c, k0, 1, c, lo);
    }
    for (; j < nc; j += 2) {
        v2 g[8][2][4];
        for (int h = 0; h < K; h += 4) {
            v2 u[4][2], x[4][4], y[4][4];
            four_rows((const v2 (*)[4])c[j] + ((k0 + h) >> 1), u);
            if (j + 1 == nc) {
                const v2 (*const q[4])[4] = {(const v2 (*)[4])l[h], (const v2 (*)[4])l[h + 1], (const v2 (*)[4])l[h + 2], (const v2 (*)[4])l[h + 3]};
                rank4(lo >> 1, hi >> 1, q, (const v2 (*)[2])u, c[j]);
                continue;
            }
            right_factors((const v2 (*)[2])u, x);
            four_rows((const v2 (*)[4])c[j + 1] + ((k0 + h) >> 1), u);
            right_factors((const v2 (*)[2])u, y);
            for (int k = 0; k < 4; ++k) { memcpy(g[h + k][0], x[k], sizeof x[k]); memcpy(g[h + k][1], y[k], sizeof y[k]); }
        }
        if (j + 1 == nc) break;
        if (K == 8) rows_pair(8, lo >> 1, hi >> 1, l, (const v2 (*)[2][4])g, c[j], c[j + 1]);
        else rows_pair(4, lo >> 1, hi >> 1, l, (const v2 (*)[2][4])g, c[j], c[j + 1]);
    }
}

/* P*A = L*U in place on the first n columns, applied to the other columns as well.
 * inv holds the pivots' inverses. Step k swapped the rows k and pivot[k], but not in the
 * columns of L of earlier blocks of eight. */
NOINLINE int factor(int n, int ncol, column *a, double inv[NF][4], int *pivot)
{
    column low[8];
    for (int k0 = 0; k0 < n; k0 += 8) {
        const int K = n - k0 < 8 ? 4 : 8;
        panel(n, k0, a, low, inv, pivot);
        if (K == 8) {
            swap_rows(k0, k0 + 4, pivot, 4, a + k0 + 4);
            lower_rows(k0, 4, (const column *)low, a + k0 + 4);
            eliminate_rows(k0, 4, k0 + 4, n, 4, (const column *)low, a + k0 + 4);
            panel(n, k0 + 4, a, low + 4, inv, pivot);
            swap_rows(k0 + 4, k0 + 8, pivot, 4, low);
            swap_rows(k0 + 4, k0 + 8, pivot, 4, a + k0);
        }
        const int rest = ncol - k0 - K;
        if (rest <= 0) break;
        column *c = a + k0 + K;
        swap_rows(k0, k0 + K, pivot, rest, c);
        lower_rows(k0, rest, (const column *)low, c);
        if (K == 8) {
            eliminate_rows(k0, 4, k0 + 4, k0 + 8, rest, (const column *)low, c);
            lower_rows(k0 + 4, rest, (const column *)low + 4, c);
            for (int h = 0; h < 4; ++h) for (int i = 0; i < 4; ++i) low[4 + h][k0/2][i] = low[4 + h][k0/2 + 1][i] = both(0);
        }
        if (k0 + K < n) eliminate_rows(k0, K, k0 + K, n, rest, (const column *)low, c);
    }
    return 0;
}

/* The rows k0 to k0+3 of nc columns c times the inverse of that triangle of a, with
 * inverses inv of its diagonal. */
INLINE void upper_rows(int k0, int nc, const column *a, const double inv[NF][4], column *c)
{
    const int b = k0 >> 1;
    for (int j = 0; j < nc; ++j) {
        v2 r[2][4];
        memcpy(r, c[j] + b, sizeof r);
#pragma GCC unroll 4
        for (int k = 3; k >= 0; --k) {
            const v2 *q = r[k >> 1];
            const double y[4] = {q[0][k & 1], q[1][k & 1], q[2][k & 1], q[3][k & 1]};
            double x[4];
            mul(x, inv[k0 + k], y);
            const v2 u0 = {x[0], x[1]}, u1 = {x[2], x[3]};
#pragma GCC unroll 2
            for (int i = 0; 2*i < k; ++i) QMSUB(r[i][0], r[i][1], r[i][2], r[i][3], a[k0 + k][b + i], u0, u1);
#pragma GCC unroll 4
            for (int h = 0; h < 4; ++h) r[k >> 1][h][k & 1] = x[h];
        }
        memcpy(c[j] + b, r, sizeof r);
    }
}

/* U*x = c for nrhs columns, in place, U of n rows. */
NOINLINE void back(int n, int nrhs, column *a, const double inv[NF][4], column *c)
{
    for (int k1 = n; k1 > 0;) {
        const int K = k1 & 4 ? 4 : 8, k0 = k1 - K;
        for (int k = k1 - 4; k >= k0; k -= 4) {
            upper_rows(k, nrhs, (const column *)a, inv, c);
            if (k > k0) eliminate_rows(k, 4, k0, k, nrhs, (const column *)a + k, c);
        }
        if (k0) eliminate_rows(k0, K, 0, k0, nrhs, (const column *)a + k0, c);
        k1 = k0;
    }
}

/* nrhs <= 8 columns c from their values at the VR8 nodes to those at the nodes of the fit,
 * one component after another, without those that are zero. */
SHARED void fit_nodes(int nrhs, const double *order, column *c)
{
    v2 b[NV*2*8];
    double o[4*8][NF];
    int col[4*8], n = 0;
    for (int r = 0; r < nrhs; ++r)
        for (int h = 0; h < 4; ++h) {
            double any = 0;
            for (int l = 0; l < NV/2; ++l) any += hsum(c[r][l][h]*c[r][l][h]);
            if (any != 0) col[n++] = 4*r + h;
        }
    const int np = (n + 3)/4*2;
    for (int i = 0; i < 2*np; i += 2) {
        const int p = col[i < n ? i : n - 1], q = col[i + 1 < n ? i + 1 : n - 1];
        for (int l = 0; l < NV/2; ++l) {
            b[2*l*np + i/2] = ZIP(c[p >> 2][l][p & 3], c[q >> 2][l][q & 3], 0);
            b[(2*l + 1)*np + i/2] = ZIP(c[p >> 2][l][p & 3], c[q >> 2][l][q & 3], 1);
        }
    }
    product(NF, NV, n, order, b, np, o[0], NF);
    memset(c, 0, nrhs*sizeof *c);
    for (int i = 0; i < n; ++i) for (int l = 0; l < NP; ++l) c[col[i] >> 2][l][col[i] & 3] = load(o[i] + 2*l);
}

/* A*x = c for nrhs columns c, in place, from the factors that factor left in a. */
NOINLINE void solve(int nrhs, column *a, const double inv[NF][4], const int *pivot, column *c)
{
    for (int k0 = 0; k0 < NF; k0 += 8) {
        swap_rows(k0, k0 + 8, pivot, nrhs, c);
        lower_rows(k0, nrhs, (const column *)a + k0, c);
        eliminate_rows(k0, 4, k0 + 4, k0 + 8, nrhs, (const column *)a + k0, c);
        lower_rows(k0 + 4, nrhs, (const column *)a + k0 + 4, c);
        if (k0 + 8 < NF) eliminate_rows(k0, 8, k0 + 8, NF, nrhs, (const column *)a + k0, c);
    }
    back(NF, nrhs, a, inv, c);
}

/* Columns n!*grad(Im B(n,m)) pure vectors, and if phi is present n!*Im B(n,m),
 * at the nodes order(56,36)*x: order takes VR8 values to the nodes of the fit. */
NOINLINE void fit_matrix(const double *x, const double *order, column *a, v2 phi[NF][NP])
{
    v2 p[3][NP] = {{{0}}}, b[NHMAX*NP];
    for (int l = 0; l < NV; ++l)
        for (int c = 0; c < 3; ++c)
            for (int i = 0; i < NP; ++i) p[c][i] += x[3*l + c]*load(order + NF*l + 2*i);
    if (phi) harmonics(NMAX, NP, p[0], p[1], p[2], b);
    else harmonics(NMAX - 1, NP, p[0], p[1], p[2], b);
    const v2 zero[NP] = {{0, 0}};
    int k = 0;
    for (int n = 1; n <= NMAX; ++n)
        for (int m = 1; m <= n; ++m, ++k) {
            const v2 *o = b + (n - 1)*(n - 1)*NP;
            const v2 *im0 = m < n ? o + 2*m*NP : zero;
            const v2 *imp = m + 1 < n ? o + (2*m + 2)*NP : zero, *rep = m + 1 < n ? o + (2*m + 1)*NP : zero;
            const v2 *imm = m > 1 ? o + (2*m - 2)*NP : zero, *rem = m > 1 ? o + (2*m - 3)*NP : o;
            const double f = fact[n], h = 0.5*f;
            for (int i = 0; i < NP; ++i) {
                a[k][i][0] = both(0);
                a[k][i][1] = f*im0[i];
                a[k][i][2] = h*(imp[i] - imm[i]);
                a[k][i][3] = -h*(rep[i] + rem[i]);
            }
            if (phi) for (int i = 0; i < NP; ++i) phi[k][i] = f*b[(n*n + 2*m)*NP + i];
        }
    /* a unit column for the repeated node */
    memset(a[k], 0, sizeof *a);
    a[k][k >> 1][0][k & 1] = 1;
    if (phi) memset(phi[k], 0, sizeof *phi);
}

/* F = sum n! grad(Im B(n,m)) a(n,m) as four packed fields q[component*qd+k*qs]. */
INLINE void monogenic_coefficients(const column a, double *q, int qs, int qd)
{
    for (int c = 0; c < 4; ++c)
        for (int k = 0; k < NH; ++k) q[c*qd + k*qs] = 0;
    int k = 0;
    for (int n = 1; n <= NMAX; ++n)
        for (int m = 1; m <= n; ++m, ++k) {
            double v[4];
            get(a, k, v);
            const int o = (n - 1)*(n - 1);
            const double f = fact[n], h = 0.5*f;
            const double d1[4] = {-f*v[1], f*v[0], -f*v[3], f*v[2]};
            const double d2[4] = {-h*v[2], h*v[3], h*v[0], -h*v[1]};
            const double d3[4] = {-h*v[3], -h*v[2], h*v[1], h*v[0]};
            for (int c = 0; c < 4; ++c) {
                double *p = q + c*qd + o*qs;
                if (m < n) p[2*m*qs] += d1[c];
                if (m + 1 < n) { p[(2*m + 2)*qs] += d2[c]; p[(2*m + 1)*qs] -= d3[c]; }
                if (m > 1) { p[(2*m - 2)*qs] -= d2[c]; p[(2*m - 3)*qs] -= d3[c]; }
                else p[0] -= d3[c];
            }
        }
}

/* The same for two columns a and b, in the vectors at q[component*qd+k*qs]. */
INLINE void monogenic_pair(const column a, const column b, double *q, int qs, int qd)
{
    int k = 0;
    for (int n = 1; n <= NMAX; ++n) {
        v2 u[NMAX + 3][4];
        const double h = 0.5*fact[n];
        memset(u[0], 0, 2*sizeof *u);
        memset(u[n + 2], 0, sizeof *u);
        for (int m = 1; m <= n; ++m, ++k) {
            const v2 *p = a[k >> 1], *r = b[k >> 1];
#pragma GCC unroll 4
            for (int c = 0; c < 4; ++c) u[m + 1][c] = h*(k & 1 ? ZIP(p[c], r[c], 1) : ZIP(p[c], r[c], 0));
        }
        double *o = q + (n - 1)*(n - 1)*qs;
        for (int m = 0; m < n; ++m) {
            const v2 *l = u[m], *v = u[m + 1], *r = u[m + 2];   /* of m-1, m and m+1 */
            double *re = o + (m ? 2*m - 1 : 0)*qs, *im = o + 2*m*qs;
            store(re, l[3] + r[3]); store(re + qd, l[2] + r[2]);
            store(re + 2*qd, -(l[1] + r[1])); store(re + 3*qd, -(l[0] + r[0]));
            if (!m) continue;
            store(im, (r[2] - l[2]) - 2*v[1]); store(im + qd, (l[3] - r[3]) + 2*v[0]);
            store(im + 2*qd, (l[0] - r[0]) - 2*v[3]); store(im + 3*qd, (r[1] - l[1]) + 2*v[2]);
        }
    }
}

/* ---- Edge data of one patch. ----
 * Edge nodes are packed in 3*g/2 vectors, edge by edge. */
typedef struct {
    int g, ne;                           /* nodes and vectors per edge */
    v2 y[3][3*GMAX/2], d[3][3*GMAX/2];   /* positions and tangents */
    v2 s[NHMAX*3*GMAX/2];                /* B_k(y) */
    v2 w[NHMAX*3*GMAX/2];                /* -y'.(y x grad) B_k(y) */
    v2 zonal[3*GMAX/4][NMAX + 1][4];     /* tables of numerators, by two vectors of nodes: */
    v2 pairs[3*GMAX/4][(NMAX + 1)*NMAX/2][8];  /* (h-1)! w and h! s for a = 0, then for a > 0 */
} edge_basis;

/* (y1 L1 + y2 L2 + y3 L3) B for L = x x grad, from
 *   L1 B(n,m) = i m B(n,m),
 *   (L2 +- i L3) B(n,m) = i (n+-m+1) B(n,m+-1).
 * out[k*stride] for the packed k of degree n, sign*L. */
SHARED void rotate_degree(int n, int count, double sign, const v2 *y1, const v2 *y2, const v2 *y3, const v2 *b, v2 *out)
{
    const v2 *re1 = b + count, *im1 = b + 2*count;
    for (int i = 0; i < count; ++i) out[i] = n ? sign*(n + 1)*(y3[i]*re1[i] - y2[i]*im1[i]) : both(0);
    for (int m = 1; m <= n; ++m) {
        const v2 *re = b + (2*m - 1)*count, *im = re + count;
        const v2 *rep = re + 2*count, *imp = im + 2*count;
        const v2 *rem = m > 1 ? re - 2*count : b, *imm = im - 2*count;
        const double up = m < n ? 0.5*sign*(n + m + 1) : 0, dn = 0.5*sign*(n - m + 1), c = sign*m;
        for (int i = 0; i < count; ++i) {
            const v2 pr = m < n ? rep[i] : both(0), pi = m < n ? imp[i] : both(0);
            const v2 qr = rem[i], qi = m > 1 ? imm[i] : both(0);
            out[(2*m - 1)*count + i] = up*(y3[i]*pr - y2[i]*pi) - dn*(y3[i]*qr + y2[i]*qi) - c*y1[i]*im[i];
            out[2*m*count + i] = up*(y3[i]*pi + y2[i]*pr) - dn*(y3[i]*qi - y2[i]*qr) + c*y1[i]*re[i];
        }
    }
}

/* y(3,3g) and d(3,3g) in the local frame */
SHARED void edge_basis_setup(int g, int N, const double *y, const double *d, edge_basis *e)
{
    const int nt = 3*g/2;
    e->g = g;
    e->ne = g/2;
    for (int i = 0; i < nt; ++i)
        for (int c = 0; c < 3; ++c) {
            e->y[c][i] = (v2){y[6*i + c], y[6*i + 3 + c]};
            e->d[c][i] = (v2){d[6*i + c], d[6*i + 3 + c]};
        }
    if (g == 8) harmonics(N, 12, e->y[0], e->y[1], e->y[2], e->s);
    else harmonics(N, nt, e->y[0], e->y[1], e->y[2], e->s);
    for (int n = 0; n <= N; ++n)
        rotate_degree(n, nt, -1, e->d[0], e->d[1], e->d[2], e->s + n*n*nt, e->w + n*n*nt);
}

/* Sums sum_k c_k B_k at the edge nodes, k < (N+1)^2. */
SHARED void edge_values(const edge_basis *e, int N, const double *c, int cs, v2 *f)
{
    const int nt = 3*e->ne;
    for (int i = 0; i < nt; i += 2) {
        v2 a = both(0), b = a, h = a, q = a;
        const v2 *s = e->s + i;
        for (int k = 0; k + 1 < (N + 1)*(N + 1); k += 2, s += 2*nt) {
            const v2 c0 = both(c[k*cs]), c1 = both(c[(k + 1)*cs]);
            a += c0*s[0]; b += c0*s[1];
            h += c1*s[nt]; q += c1*s[nt + 1];
        }
        if (!(N & 1)) { a += c[(N + 1)*(N + 1)*cs - cs]*s[0]; b += c[(N + 1)*(N + 1)*cs - cs]*s[1]; }
        f[i] = a + h;
        f[i + 1] = b + q;
    }
}

/* Coordinates of the targets of one chunk. */
typedef struct { double t[3][CHUNK + 4]; } edge_targets;

/* Target coordinates and harmonics of a chunk. np vectors, padded to an even
 * number by repeating the last target. */
INLINE int target_basis(int N, int n, const double *tx, edge_targets *q, v2 *b)
{
    const int np = (n + 3)/4*2;
    v2 t[3][CHUNK/2 + 2];
    for (int i = 0; i < 2*np; ++i) {
        const double *x = tx + 3*(i < n ? i : n - 1);
        for (int c = 0; c < 3; ++c) q->t[c][i] = ((double *)t[c])[i] = x[c];
    }
    harmonics(N, np, t[0], t[1], t[2], b);
    return np;
}

/* The integrals of one harmonic. I[B_k](x) for k = (l,s) is, by the addition
 * theorem and with S = B(h,.)(y), T = d! B(d,.)(x) and W = -y'.(y x grad) S,
 *   Omega B_k(x) + 1/l! sum_(h+d=l) int sum_(j+b=s) ((h-1)! d! W(j) T(b)/d!
 *                       + h! (d-1)! S(j) (y'.(x x grad) T)(b)/d!)/R dt.
 * x x grad steps b by one at most. With the steps moved to j, d > 0 has
 *   h! (alpha(j) + b/d beta(j)) T(b),  alpha = W/h + i G0,  beta = i G1,
 *   G0(j) = (e- S(j+1) + e+ S(j-1))/2,  e+- = y'_2 +- i y'_3,
 *   G1(j) = y'_1 S(j) + (e- S(j+1) - e+ S(j-1))/2,  -h-1 <= j <= h+1,
 * and beta = -alpha at j = h+1. T of degree d is the sum of T(b-c) T(c) over the
 * three c of degree one, so I follows degree by degree, from I = Omega at l = 0:
 *   I(l,s) = 1/l sum_c T(c) (I(l-1,s-c) + int (alpha(s-c) + c beta(s-c))/R dt)
 * with alpha and beta of h = l-1. Here f(-j) = (-1)^j conj f(j) for S, T, W, I,
 * G1 and i G0, so j >= 0 will do. d = 0 leaves W/l, which edge_fold takes to
 * the weights of 1/R. For each h < N the moments of alpha and beta are
 *   alpha(0), Im beta(0), alpha(j), beta(j) for 0 < j <= h, alpha(h+1). */
enum { NMOMENT = 2*NMAX*(NMAX + 1) };
typedef struct { int N, g; v2 packed[3*GMAX*NMOMENT/2]; } edge_tables;

SHARED void edge_tables_setup(int N, const edge_basis *b, edge_tables *t)
{
    const int nt = 3*b->ne, nm = 2*N*(N + 1);
    t->N = N;
    t->g = b->g;
    for (int i = 0; i < nt; ++i) {
        const v2 y1 = b->d[0][i], y2 = 0.5*b->d[1][i], y3 = 0.5*b->d[2][i];
        v2 z[NMOMENT], *q = z;
        for (int h = 0; h < N; ++h) {
            const v2 *s = b->s + h*h*nt + i, *w = b->w + h*h*nt + i;
            const double v = h ? 1./h : 0;
            v2 sr[NMAX + 3], si[NMAX + 3];
            sr[0] = s[0];
            si[0] = sr[h + 1] = si[h + 1] = sr[h + 2] = si[h + 2] = both(0);
            for (int j = 1; j <= h; ++j) { sr[j] = s[(2*j - 1)*nt]; si[j] = s[2*j*nt]; }
            *q++ = v*w[0] - 2*(y2*si[1] - y3*sr[1]);
            *q++ = y1*sr[0] + 2*(y2*sr[1] + y3*si[1]);
            for (int j = 1; j <= h + 1; ++j) {
                const v2 ur = y2*sr[j + 1] + y3*si[j + 1], ui = y2*si[j + 1] - y3*sr[j + 1];   /* e- S(j+1)/2 */
                const v2 lr = y2*sr[j - 1] - y3*si[j - 1], li = y2*si[j - 1] + y3*sr[j - 1];   /* e+ S(j-1)/2 */
                *q++ = (j > h ? both(0) : v*w[(2*j - 1)*nt]) - (ui + li);
                *q++ = (j > h ? both(0) : v*w[2*j*nt]) + (ur + lr);
                if (j > h) break;
                *q++ = li - ui - y1*si[j];
                *q++ = y1*sr[j] + ur - lr;
            }
        }
        for (int k = 0; k < nm/2; ++k) {
            t->packed[i*nm + k] = ZIP(z[2*k], z[2*k + 1], 0);
            t->packed[i*nm + nm/2 + k] = ZIP(z[2*k], z[2*k + 1], 1);
        }
    }
}

/* Take the terms of d = 0 in edge_rows to the weights of 1/R: nc columns, even,
 * of coef(nc,(N+1)^2+3g), the harmonics' coefficients and then the weights'. */
SHARED void edge_fold(int N, const edge_basis *b, int nc, double *coef)
{
    const int nb = (N + 1)*(N + 1), nt = 3*b->ne, g3 = 3*b->g;
    v2 w[NHMAX*3*GMAX/2];
    double add[3*GMAX][5*NV];
    for (int l = 0, k = 0; l <= N; ++l)
        for (; k < (l + 1)*(l + 1); ++k)
            for (int i = 0; i < nt; ++i) w[k*nt + i] = b->w[k*nt + i]*(l ? 1./l : 0);
    product(nc, nb, g3, coef, w, nt, add[0], 5*NV);
    for (int i = 0; i < g3; ++i)
        for (int c = 0; c < nc; ++c) coef[(nb + i)*(int64_t)nc + c] += add[i][c];
}

/* Transpose x(nr,n), n targets lx apart, to nr rows of np vectors of targets, nr even.
 * The last target fills them up. */
INLINE void targets_by_row(int nr, int lx, int n, int np, const double *x, v2 *out)
{
    for (int j = 0; j < np; ++j) {
        const double *p = x + (2*j < n ? 2*j : n - 1)*(int64_t)lx, *q = x + (2*j + 1 < n ? 2*j + 1 : n - 1)*(int64_t)lx;
        for (int i = 0; i < nr; i += 2) {
            const v2 a = load(p + i), b = load(q + i);
            out[i*np + j] = ZIP(a, b, 0);
            out[(i + 1)*np + j] = ZIP(a, b, 1);
        }
    }
}

/* The integrals I[B_k](x) of edges_vr8.c and fit_vr8.c, k < (N+1)^2, without the terms of edge_fold, then
 * the 3*g weights of 1/R, by np vectors of n <= CHUNK targets each: out[k*np+j/2]. Returns np.
 * weff1(3g,n) are those weights and omega(n) the solid angles. */
INLINE int edge_rows_order(int N, const edge_tables *t, int n, const double *tx, const double *weff1, const double *omega, v2 *out)
{
    const int nb = (N + 1)*(N + 1), g3 = 3*t->g, nm = 2*N*(N + 1), np = (n + 3)/4*2;
    static _Thread_local double moment[CHUNK + 4][NMOMENT];
    targets_by_row(g3, g3, n, np, weff1, out + nb*np);
    product(nm, g3, n, (const double *)t->packed, out + nb*np, np, moment[0], NMOMENT);
    for (int j = 0; j < 2*np; j += 2) {
        const int j0 = j < n ? j : n - 1, j1 = j + 1 < n ? j + 1 : n - 1;
        const double *x = tx + 3*j0, *y = tx + 3*j1, *u = moment[j0], *w = moment[j1];
        const v2 x1 = {x[0], y[0]}, x2 = {-0.5*x[1], -0.5*y[1]}, x3 = {-0.5*x[2], -0.5*y[2]};
        v2 r[2*NMAX + 1], *o = out + j/2;
        o[0] = r[0] = (v2){omega[j0], omega[j1]};
#pragma GCC unroll 10
        for (int l = 1; l <= N; ++l, u += 4*l - 4, w += 4*l - 4) {
            /* T of degree one over l: t0, tr + i ti and T(-1) = -conj T(1).
             * a = r + alpha of degree l-1, p = a + beta and q = a - beta. */
            const double f = 1./l;
            const v2 t0 = f*x1, tr = f*x2, ti = f*x3;
            v2 ar[NMAX + 2], ai[NMAX + 2], pr[NMAX + 2], pi[NMAX + 2], qr[NMAX + 2], qi[NMAX + 2];
            const v2 u0 = load(u), w0 = load(w);
            ar[0] = pr[0] = r[0] + ZIP(u0, w0, 0);
            pi[0] = ZIP(u0, w0, 1);
#pragma GCC unroll 10
            for (int s = 1; s <= l; ++s) {
                const v2 ua = load(u + 4*s - 2), wa = load(w + 4*s - 2);
                ar[s] = ZIP(ua, wa, 0);
                ai[s] = ZIP(ua, wa, 1);
                if (s == l) { qr[s] = 2*ar[s]; qi[s] = 2*ai[s]; break; }
                const v2 ub = load(u + 4*s), wb = load(w + 4*s), br = ZIP(ub, wb, 0), bi = ZIP(ub, wb, 1);
                ar[s] += r[2*s - 1];
                ai[s] += r[2*s];
                pr[s] = ar[s] + br; pi[s] = ai[s] + bi;
                qr[s] = ar[s] - br; qi[s] = ai[s] - bi;
            }
            o += (2*l - 1)*np;
            o[0] = r[0] = t0*ar[0] - 2*(qr[1]*tr + qi[1]*ti);
#pragma GCC unroll 10
            for (int s = 1; s <= l; ++s) {
                v2 c = t0*ar[s] + (pr[s - 1]*tr - pi[s - 1]*ti), d = t0*ai[s] + (pr[s - 1]*ti + pi[s - 1]*tr);
                if (s < l) { c -= qr[s + 1]*tr + qi[s + 1]*ti; d += qr[s + 1]*ti - qi[s + 1]*tr; }
                o[(2*s - 1)*np] = r[2*s - 1] = c;
                o[2*s*np] = r[2*s] = d;
            }
        }
    }
    return np;
}
SHARED int edge_rows(const edge_tables *t, int n, const double *tx, const double *weff1, const double *omega, v2 *out)
{
    if (t->N == NMAX) return edge_rows_order(NMAX, t, n, tx, weff1, omega, out);
    if (t->N == NMAX - 1) return edge_rows_order(NMAX - 1, t, n, tx, weff1, omega, out);
    return t->N == NMAX - 2 ? edge_rows_order(NMAX - 2, t, n, tx, weff1, omega, out) : edge_rows_order(NMAX - 3, t, n, tx, weff1, omega, out);
}


/* ======== Stokes ======== */

/* FP64 order-8 Stokes layer potentials of unit viscosity on the edges of one
 * patch, by the formulas of layerpot16's sto3d_close.f90.
 *
 * Let r = y-x, R = |r|, n the normal of the edge winding, a a target normal,
 * and for a quaternion density m = [m0,v] on the patch
 *
 *   4 pi C[m](x) = -int r n m/R^3 dS                                      (1)
 *                = Omega F + int [N[F0] + y'.f, N[f] - y' F0 - y' x f]/R dt
 *
 * with the left-monogenic fit F = [F0,f] of m and N, Omega of edges_vr8.c and fit_vr8.c.
 * C[[s,0]] has the scalar part -D[s] and C[[0,s n]] is the gradient of S[s].
 * With grad the surface gradient, F_j = grad f_j, k = div n, and for v = f, g
 *
 *   W[v] = grad(n.v) + (div v - k n.v) n,   g = sum n_j F_j - (div f) n,
 *
 * the velocities and the tractions of the density f are
 *
 *   8 pi S = Phi_4 - x_m Phi_m:     Phi_m = 4 pi grad S[f_m],
 *            Phi_4i = 4 pi (S[f_i] + d_i S[y.f])
 *   4 pi D = -Phi_4 + x_m Phi_m + int y' x Q f dt:     Phi_m = 4 pi vec C[F_m],
 *            Phi_4i = 4 pi (C_0[f_i] + C_i[sum y_j F_j])
 *   4 pi t[S] = a_m Phi_m - (a.x) Phi_4 - int (y'.(n x f) Q a + (n.f) y' x Q a) dt:
 *            Phi_4 = 4 pi vec C[W[f]],  Phi_mi = 4 pi (C_i[y_m W[f] + s e_m
 *            + (f_m-2 n_m s) n] + C_m[f_i n]),  s = n.f
 *   4 pi t[D] = a_m Phi_m - 2 (a.x) Phi_4 + int ((a.V) q + (a.q) V - (a.p) f - (a.f) p
 *            - 2 (y'.(n x g) Q a + s y' x Q a) - 6 (T a) q) dt,
 *            p = V x y',  q = y' x f:   Phi_4 = 4 pi vec C[W[g]],
 *            Phi_mi = 4 pi (C_i[2 y_m W[g] + 2 s e_m + (g_m-4 n_m s) n - F_m]
 *            + C_m[g_i n - F_i]),  s = n.g
 *
 * where V = r/R^3, Q = r r/R^3 and T = r r r/R^5. A kernel thus has twelve
 * functions Phi of the target, all sums of the same integrals I[B_k](x) and
 * weights of 1/R, and one, two or three tensors on the edges. */

enum { NC = NHMAX + 3*GMAX, NG = 3*NV, NLINE = 8, NN = (NMAX - 1)*(NMAX - 1) };
/* Components xx,xy,xz,yy,yz,zz of a symmetric tensor. */
static const int two[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};

/* The degree of the harmonics. */
INLINE int degree(int ikernel) { return ikernel == STO_SLP ? NMAX : NMAX - 1; }

/* For one density: the twelve functions in the harmonics of degree N and the
 * 3g weights of 1/R, and the densities of the tensors at the edge nodes: f
 * for D, y'.(n x f) and n.f for t[S], q, f, y'.(n x g) and n.g for t[D]. */
typedef struct { double coef[NC][12], line[NLINE][3*GMAX]; } qa8_sto3d_fit;

/* For the matrix: 4 pi C[p_k], or 4 pi [S,grad S][p_k] for S, of the 36
 * Koornwinder modes p_k. For the nodal densities, their surface gradients
 * (3,36) at the nodes and their values at the edge nodes, and the normal's
 * surface gradient, k and edge values. */
typedef struct {
    double coef[NC][4*NV], trace[NG + 3*GMAX][NV];
    double dn[NV][3][3], kappa[NV], edge_n[3*GMAX][3];
} qa8_sto3d_fit_map;

INLINE double dot3(const double *a, const double *b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }

#endif
