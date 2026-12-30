/* The edge integrals of order 4, FP64 AVX2, four targets at a time, as in apple_arm64/edges_vr4.c. They take solidangle16's
 * integrals of u^k over R, R^3 and R^5, which the pipeline always has, and decline without them. */
#include "vr4.h"

/* ======== The terms over R^3 and R^5 ======== */

typedef struct { v4 re, im; } c4;
INLINE c4 add(c4 a, c4 b) { return (c4){a.re + b.re, a.im + b.im}; }
INLINE c4 sub(c4 a, c4 b) { return (c4){a.re - b.re, a.im - b.im}; }
INLINE c4 mul(c4 a, c4 b) { return (c4){NMA(a.im, b.im, a.re*b.re), MA(a.im, b.re, a.re*b.im)}; }
INLINE c4 times(c4 a, v4 s) { return (c4){a.re*s, a.im*s}; }
INLINE v4 mul_im(c4 a, c4 b) { return MA(a.im, b.re, a.re*b.im); }
/* s + a b */
INLINE c4 more(c4 s, c4 a, c4 b) { return (c4){NMA(a.im, b.im, MA(a.re, b.re, s.re)), MA(a.im, b.re, MA(a.re, b.im, s.im))}; }
INLINE c4 dot(const c4 *a, const c4 *b) { return more(more(mul(a[0], b[0]), a[1], b[1]), a[2], b[2]); }
INLINE v4 dot3(const v4 *a, const v4 *b) { return MA(a[2], b[2], MA(a[1], b[1], a[0]*b[0])); }
INLINE c4 rdot(const v4 *a, const c4 *b)
{
    return (c4){MA(a[2], b[2].re, MA(a[1], b[1].re, a[0]*b[0].re)), MA(a[2], b[2].im, MA(a[1], b[1].im, a[0]*b[0].im))};
}
INLINE void cross(const c4 *a, const c4 *b, c4 *c)
{
    UNROLL for (int i = 0; i < 3; ++i) c[i] = sub(mul(a[(i + 1)%3], b[(i + 2)%3]), mul(a[(i + 2)%3], b[(i + 1)%3]));
}
/* the principal square root */
INLINE c4 root_of(c4 h)
{
    const v4 minus = ALL(-0.0), re = _mm256_andnot_pd(minus, h.re), im = _mm256_andnot_pd(minus, h.im);
    const v4 u = _mm256_sqrt_pd((_mm256_sqrt_pd(MA(h.re, h.re, h.im*h.im)) + re)*0.5), v = im*0.5/u;
    return (c4){_mm256_blendv_pd(u, v, h.re), _mm256_or_pd(_mm256_blendv_pd(v, u, h.re), _mm256_and_pd(minus, h.im))};
}
/* 1/sqrt(a) from its estimate of 12 bits and five terms of the series in the error. */
INLINE v4 inverse_sqrt(v4 a)
{
    const v4 y = _mm256_cvtps_pd(_mm_rsqrt_ps(_mm256_cvtpd_ps(a))), h = NMA(a*y, y, ALL(1));
    return y*MA(MA(MA(MA(ALL(35./128), h, ALL(5./16)), h, ALL(3./8)), h, ALL(1./2)), h, ALL(1));
}

/* The edges, of degree 7, and up to eight functions on them, cubics in u: by power of u, and at the GL8 nodes and those of the
 * panels' rule. rr has the powers of the square of s without its constant term. */
enum { MOST = GL8 + PANEL_DLPN };
typedef struct {
    int panel;
    double s[3][8][4], rr[3][15], f[3][4][8], x[3][MOST][4], tau[3][MOST][4], least[3][MOST], fn[3][MOST][8];
} edges4;
/* The functions v(by,12) at the 12 nodes, or for v = 0 the four that are 1 at one node of every edge. */
static void edges_at(const double *tgl, const double *sxbd, const double *dsxbd, int panel, int nf, const double *v, int by, edges4 *p)
{
    const double *up = panel == PANEL ? gl6_u : gl8_u;
    p->panel = panel;
    memset(p->rr, 0, sizeof p->rr);
    for (int e = 0; e < 3; ++e) {
        v4 s[8], f[4][2];
        for (int i = 0; i < 8; ++i) {
            double a[4] = {0};
            for (int k = 0; k < 4; ++k) for (int c = 0; c < 3; ++c)
                a[c] += hermite[k][i]*sxbd[3*(4*e + k) + c] + hermite[4 + k][i]*dsxbd[3*(4*e + k) + c];
            memcpy(p->s[e][i], a, sizeof a);
            s[i] = LOAD(a);
            for (int k = 1; k <= i; ++k) p->rr[e][i + k] += (k < i ? 2 : 1)*(a[0]*p->s[e][k][0] + a[1]*p->s[e][k][1] + a[2]*p->s[e][k][2]);
        }
        for (int i = 0; i < 4; ++i) {
            double b[8] = {0};
            for (int k = 0; k < 4; ++k) {
                if (v) for (int c = 0; c < nf; ++c) b[c] += cubic[k][i]*v[by*(4*e + k) + c];
                else b[k] = cubic[k][i];
            }
            memcpy(p->f[e][i], b, sizeof b);
            f[i][0] = LOAD(b); f[i][1] = LOAD(b + 4);
        }
        for (int k = 0; k < GL8 + panel; ++k) {
            const v4 u = ALL(k < GL8 ? tgl[k] : up[k - GL8]);
            v4 x = s[7], t = ALL(0);
            for (int i = 6; i >= 0; --i) { t = MA(t, u, x); x = MA(x, u, s[i]); }
            const v4 tt = t*t;
            _mm256_storeu_pd(p->x[e][k], x);
            _mm256_storeu_pd(p->tau[e][k], t);
            p->least[e][k] = 1e-26*(tt[0] + tt[1] + tt[2]);     /* a target on the node counts as 1e-13 away */
            for (int h = 0; h < 2; ++h) _mm256_storeu_pd(p->fn[e][k] + 4*h, MA(MA(MA(f[3][h], u, f[2][h]), u, f[1][h]), u, f[0][h]));
        }
    }
}

/* An edge at the roots z of four targets: r, t = dr/du, s2 = dt/du, h = R^2/((u-z)(u-conj z)), hp = dh/du,
 * g = 1/(Im z h^(3/2)). */
typedef struct { c4 u[3], du[2], r[3], t[3], s2[3], h, hp, g; v4 ib; } root4;
/* function c of edge e there */
INLINE c4 cubic_at(const root4 *o, const edges4 *p, int e, int c)
{
#define Q(i) ALL(p->f[e][i][c])
    return (c4){MA(o->u[2].re, Q(3), MA(o->u[1].re, Q(2), MA(o->u[0].re, Q(1), Q(0)))), MA(o->u[2].im, Q(3), MA(o->u[1].im, Q(2), o->u[0].im*Q(1)))};
}
INLINE c4 slope_at(const root4 *o, const edges4 *p, int e, int c)
{
    return (c4){MA(o->du[1].re, Q(3), MA(o->du[0].re, Q(2), Q(1))), MA(o->du[1].im, Q(3), o->du[0].im*Q(2))};
#undef Q
}
INLINE void root_at(const edges4 *p, int e, const v4 *x, c4 z, root4 *o)
{
    o->u[0] = z; o->u[1] = mul(z, z); o->u[2] = mul(o->u[1], z);
    o->du[0] = add(z, z); o->du[1] = times(o->u[1], ALL(3));
    const v4 none = ALL(0), a2 = 2*z.re, zz = MA(z.re, z.re, z.im*z.im);
    v4 re[3], im[3], r0[3];
    UNROLL for (int c = 0; c < 3; ++c) {
        c4 r = {ALL(p->s[e][7][c]), none}, t = {none, none}, s2 = t;
        UNROLL for (int i = 6; i >= 0; --i) { s2 = more(t, s2, z); t = more(r, t, z); r = mul(r, z); r.re += p->s[e][i][c]; }
        r0[c] = ALL(p->s[e][0][c]) - x[c];
        re[c] = r.re - x[c]; im[c] = r.im;
        o->t[c] = t; o->s2[c] = add(s2, s2);
    }
    /* Restore r(z).r(z) = 0. */
    const v4 yy = dot3(im, im), along = dot3(re, im)/yy;
    UNROLL for (int c = 0; c < 3; ++c) re[c] = NMA(along, im[c], re[c]);
    const v4 scale = _mm256_sqrt_pd(yy/_mm256_max_pd(dot3(re, re), 1e-32*yy));
    UNROLL for (int c = 0; c < 3; ++c) o->r[c] = (c4){re[c]*scale, im[c]};
    o->ib = 1/z.im;
    /* h and hp from the quotient of the polynomials, by powers from the highest on. r.t/(i Im z) is the same h, but in line
     * with an edge Im z is 1e-15 and it divides rounding. */
    v4 q1 = none, q2 = none;
    c4 h = {none, none}, hp = h;
    UNROLL for (int n = 12; n >= 0; --n) {
        v4 q = MA(a2, q1, NMA(zz, q2, ALL(p->rr[e][n + 2])));
        if (n < 6) UNROLL for (int c = 0; c < 3; ++c) q = MA(r0[c], ALL(2*p->s[e][n + 2][c]), q);
        q2 = q1; q1 = q;
        hp = more(h, hp, z); h = mul(h, z); h.re += q;
    }
    o->h = h; o->hp = hp;
    const c4 h3 = mul(o->h, root_of(o->h));
    const v4 size = o->ib/MA(h3.re, h3.re, h3.im*h3.im);
    o->g = (c4){h3.re*size, -h3.im*size};
}
/* The remainder of 3/2 int F/R^5 du is Im(k0 F(z) + k1 F'(z)); c3 and c5 are linepot16's remainders. */
INLINE void fifth(const root4 *o, c4 c3, c4 c5, c4 *k0, c4 *k1)
{
    const v4 half = o->ib*0.5, hh = 1.5/MA(o->h.re, o->h.re, o->h.im*o->h.im);
    const c4 eta = {c3.im*half, -c3.re*half}, over_h = {o->h.re*hh, -o->h.im*hh};
    const c4 g5 = mul(o->g, over_h);
    c4 k = sub(c5, times(mul(mul(eta, o->hp), over_h), ALL(5./3)));
    k.re = NMA(eta.im, o->ib, k.re);
    *k0 = mul(k, g5);
    *k1 = mul(eta, g5);
}

/* What is summed over an edge, by function f of the edge or, for the last three, for the density behind the functions:
 *   GRAD    f c/R^3, c = r x tau;
 *   HESS    f c/R^3, f r/R^3 and 3/2 f (c_i r_j+c_j r_i)/R^5 for xx, xy, xz, yy, yz;
 *   DLP     -r.f c/R^3;
 *   SLPN    a.r (s c - p r)/R^3, f = (p,s), a the target's normal;
 *   DLPN    the terms of the Stokes DLPn over R^3 and R^5, f = (f,p,s).
 * With the four cubics on the edge, nf = 4, the last three give a vector for every component of f. */
enum { GRAD, HESS, DLP, SLPN, DLPN };
static const int first[5] = {0, 0, 0, 1, 1}, second[5] = {0, 1, 2, 1, 2};
INLINE int parts(int kind) { return kind == DLP ? 3 : kind == SLPN ? 2 : 5; }
INLINE int each(int kind, int nf) { return kind == HESS ? 11 : kind == GRAD || nf == 1 ? 3 : 3*parts(kind); }

/* At node k of edge e, for the weights v3 of 1/R^3 and v5 of 1/R^5. */
INLINE void at_node(const int kind, const int nf, const edges4 *p, int e, int k, const v4 *a, const v4 *r, v4 v3, v4 v5, v4 *sum)
{
    const double *tau = p->tau[e][k], *f = p->fn[e][k];
    v4 c[3];
    UNROLL for (int i = 0; i < 3; ++i) c[i] = NMA(r[(i + 2)%3], ALL(tau[(i + 1)%3]), r[(i + 1)%3]*tau[(i + 2)%3]);
#define REAL3(q) (MA(ALL((q)[2]), z_[2], MA(ALL((q)[1]), z_[1], (q)[0]*z_[0])))
    if (kind == GRAD) {
        UNROLL for (int l = 0; l < nf; ++l) { const v4 s = v3*f[l]; UNROLL for (int i = 0; i < 3; ++i) sum[3*l + i] = MA(s, c[i], sum[3*l + i]); }
    } else if (kind == HESS) {
        v4 w[11];
        const v4 s = v5*1.5;
        UNROLL for (int i = 0; i < 3; ++i) { w[i] = v3*c[i]; w[3 + i] = v3*r[i]; }
        UNROLL for (int q = 0; q < 5; ++q) w[6 + q] = s*MA(c[second[q]], r[first[q]], c[first[q]]*r[second[q]]);
        UNROLL for (int l = 0; l < nf; ++l) UNROLL for (int i = 0; i < 11; ++i) sum[11*l + i] = MA(w[i], ALL(f[l]), sum[11*l + i]);
    } else if (nf == 4) {
        v4 w[15];
        v4 ar = v3;
        if (kind != DLP) ar *= dot3(a, r);
        if (kind == DLP) UNROLL for (int j = 0; j < 3; ++j) UNROLL for (int i = 0; i < 3; ++i) w[3*j + i] = -v3*r[j]*c[i];
        if (kind == DLPN) {
            /* a.r tau x e_j + (a x tau)_j r - a.c e_j - a_j c - 6 a.r c_j r/R^2 */
            const v4 ac = v3*dot3(a, c), a5 = 6*v5*dot3(a, r);
            UNROLL for (int j = 0; j < 3; ++j) {
                const int j1 = (j + 1)%3, j2 = (j + 2)%3;
                const v4 kr = NMA(a5, c[j], v3*NMA(a[j2], ALL(tau[j1]), a[j1]*tau[j2])), kc = v3*a[j];
                UNROLL for (int i = 0; i < 3; ++i) w[3*j + i] = NMA(kc, c[i], kr*r[i]);
                w[3*j + j] -= ac;
                w[3*j + j1] = MA(ar, ALL(tau[j2]), w[3*j + j1]);
                w[3*j + j2] = NMA(ar, ALL(tau[j1]), w[3*j + j2]);
            }
        }
        const int at = kind == DLPN ? 9 : 0, ns = 3*parts(kind);
        if (kind != DLP) { const v4 s = ar*(kind == DLPN ? 2. : 1.); UNROLL for (int i = 0; i < 3; ++i) { w[at + i] = -s*r[i]; w[at + 3 + i] = s*c[i]; } }
        UNROLL for (int l = 0; l < 4; ++l) UNROLL for (int i = 0; i < ns; ++i) sum[ns*l + i] = MA(w[i], ALL(f[l]), sum[ns*l + i]);
    } else if (kind == DLP) {
        const v4 *z_ = r, s = v3*REAL3(f);
        UNROLL for (int i = 0; i < 3; ++i) sum[i] = NMA(s, c[i], sum[i]);
    } else if (kind == SLPN) {
        const v4 ar = v3*dot3(a, r), s = ar*f[0], t = ar*f[1];
        UNROLL for (int i = 0; i < 3; ++i) sum[i] = MA(t, c[i], NMA(s, r[i], sum[i]));
    } else {
        const double q[3] = {tau[1]*f[2] - tau[2]*f[1], tau[2]*f[0] - tau[0]*f[2], tau[0]*f[1] - tau[1]*f[0]};
        const v4 s = dot3(a, r), ar = v3*s, ac = v3*dot3(a, c), *z_ = a, aq = REAL3(q), af = REAL3(f);
        z_ = r;
        const v4 rq = REAL3(q), kr = NMA(6*v5*s, rq, NMA(ar, ALL(2*f[3]), v3*aq)), kc = NMA(v3, af, ar*(2*f[4]));
        UNROLL for (int i = 0; i < 3; ++i) sum[i] = NMA(ac, ALL(f[i]), MA(ar, ALL(q[i]), MA(kc, c[i], MA(kr, r[i], sum[i]))));
    }
#undef REAL3
}

/* The remainders at the roots. */
INLINE void at_root(const int kind, const int nf, const edges4 *p, int e, const v4 *a, const root4 *o, c4 c3, c4 c5, v4 *sum)
{
    const c4 k3 = mul(c3, o->g), *r = o->r, *t = o->t;
    c4 c[3], cp[3], k0, k1;
    cross(r, t, c);
    if (kind == HESS || kind == DLPN) { fifth(o, c3, c5, &k0, &k1); cross(r, o->s2, cp); }
    if (kind == GRAD) {
        UNROLL for (int l = 0; l < nf; ++l) {
            const c4 k = mul(k3, cubic_at(o, p, e, l));
            UNROLL for (int i = 0; i < 3; ++i) sum[3*l + i] = mul_im(k, c[i]);
        }
    } else if (kind == HESS) {
        c4 w[11], d[5];
        UNROLL for (int i = 0; i < 3; ++i) { w[i] = mul(k3, c[i]); w[3 + i] = mul(k3, r[i]); }
        UNROLL for (int q = 0; q < 5; ++q) {
            const int i = first[q], j = second[q];
            const c4 F = more(mul(c[i], r[j]), c[j], r[i]), dF = more(more(more(mul(cp[i], r[j]), cp[j], r[i]), c[i], t[j]), c[j], t[i]);
            w[6 + q] = more(mul(k0, F), k1, dF);
            d[q] = mul(k1, F);
        }
        UNROLL for (int l = 0; l < nf; ++l) {
            const c4 f = cubic_at(o, p, e, l), df = slope_at(o, p, e, l);
            UNROLL for (int i = 0; i < 11; ++i) sum[11*l + i] = mul_im(w[i], f);
            UNROLL for (int q = 0; q < 5; ++q) sum[11*l + 6 + q] += mul_im(d[q], df);
        }
    } else if (nf == 4) {
        c4 w[15], d[9];
        const c4 ar = kind == DLP ? k3 : rdot(a, r), s = kind == DLP ? k3 : mul(k3, ar);
        if (kind == DLP) UNROLL for (int j = 0; j < 3; ++j) UNROLL for (int i = 0; i < 3; ++i) w[3*j + i] = times(mul(mul(k3, r[j]), c[i]), ALL(-1));
        if (kind == DLPN) {
            const c4 kac = mul(k3, rdot(a, c)), k0r = mul(times(k0, ALL(-4)), ar), k1r = mul(times(k1, ALL(-4)), ar), k1t = mul(times(k1, ALL(-4)), rdot(a, t));
            UNROLL for (int j = 0; j < 3; ++j) {
                const int j1 = (j + 1)%3, j2 = (j + 2)%3;
                const c4 kc = times(k3, a[j]), slope = mul(k1r, c[j]);
                c4 kr = mul(k3, sub(times(t[j2], a[j1]), times(t[j1], a[j2])));
                kr = more(more(more(kr, k0r, c[j]), k1t, c[j]), k1r, cp[j]);
                UNROLL for (int i = 0; i < 3; ++i) {
                    w[3*j + i] = sub(more(mul(kr, r[i]), slope, t[i]), mul(kc, c[i]));
                    d[3*j + i] = mul(slope, r[i]);
                }
                w[3*j + j] = sub(w[3*j + j], kac);
                w[3*j + j1] = more(w[3*j + j1], s, t[j2]);
                w[3*j + j2] = sub(w[3*j + j2], mul(s, t[j1]));
            }
        }
        const int at = kind == DLPN ? 9 : 0, ns = 3*parts(kind);
        if (kind != DLP) {
            const c4 k = times(s, ALL(kind == DLPN ? 2 : 1));
            UNROLL for (int i = 0; i < 3; ++i) { w[at + i] = times(mul(k, r[i]), ALL(-1)); w[at + 3 + i] = mul(k, c[i]); }
        }
        UNROLL for (int l = 0; l < 4; ++l) {
            const c4 f = cubic_at(o, p, e, l), df = slope_at(o, p, e, l);
            UNROLL for (int i = 0; i < ns; ++i) sum[ns*l + i] = mul_im(w[i], f);
            if (kind == DLPN) UNROLL for (int i = 0; i < 9; ++i) sum[ns*l + i] += mul_im(d[i], df);
        }
    } else {
        c4 f[5];
        const int nv = parts(kind);
        UNROLL for (int i = 0; i < nv; ++i) f[i] = cubic_at(o, p, e, i);
        if (kind == DLP) {
            const c4 s = mul(k3, dot(r, f));
            UNROLL for (int i = 0; i < 3; ++i) sum[i] = -mul_im(s, c[i]);
            return;
        }
        const c4 ar = rdot(a, r), s = mul(k3, ar);
        if (kind == SLPN) {
            const c4 sp = mul(s, f[0]), sn = mul(s, f[1]);
            UNROLL for (int i = 0; i < 3; ++i) sum[i] = mul_im(sn, c[i]) - mul_im(sp, r[i]);
            return;
        }
        /* with q = t x f, r.q = c.f, whose slope is c'.f + c.f'; k0 and k1 become those of -6/R^5 */
        c4 q[3], df[3];
        UNROLL for (int i = 0; i < 3; ++i) df[i] = slope_at(o, p, e, i);
        cross(t, f, q);
        k0 = times(k0, ALL(-4)); k1 = times(k1, ALL(-4));
        const c4 rq = dot(c, f), arq = mul(ar, rq), two = add(s, s), kt = mul(k1, arq), kac = mul(k3, rdot(a, c));
        c4 kr = sub(mul(k3, rdot(a, q)), mul(two, f[3]));
        kr = more(more(kr, k0, arq), k1, more(mul(rdot(a, t), rq), ar, add(dot(cp, f), dot(c, df))));
        const c4 kc = sub(mul(two, f[4]), mul(k3, rdot(a, f)));
        UNROLL for (int i = 0; i < 3; ++i)
            sum[i] = mul_im(kr, r[i]) + mul_im(kc, c[i]) + mul_im(kt, t[i]) + (mul_im(s, q[i]) - mul_im(kac, f[i]));
    }
}

/* linepot16's weights w1, roots and remainders of the pairs with rfc = 4, one after the other, edge by edge, and the integrals
 * of u^k over R, R^3 and with depth 2 R^5, nm x 3 per target, whose terms over R^3 and R^5 serve the pairs with rfc < 4. */
typedef struct { int depth; int64_t nm; const int64_t *rfc; const double *troot, *correction, *w1, *moments; int64_t next[3]; } weights4;
static weights4 weights_at(int depth, int64_t nm, int64_t m, const int64_t *rfc, const double *troot, const double *correction,
                           const double *w1, const double *moments)
{
    weights4 w = {depth, nm, rfc, troot, correction, w1, moments, {0, 0, 0}};
    int64_t count[3] = {0};
    if (depth) for (int64_t j = 0; j < m; ++j) for (int e = 0; e < 3; ++e) count[e] += rfc[3*j + e] == 4;
    w.next[1] = count[0]; w.next[2] = count[0] + count[1];
    return w;
}

/* sum(0:ns-1) of four pairs added to the rows out(ld,id), ns rounded up to vectors. */
INLINE void add_rows(const int ns, v4 *sum, int lanes, const int *id, double *out, int ld)
{
    UNROLL for (int k = 0; k < ns; k += 4) {
        transpose(sum + k);
        for (int l = 0; l < lanes; ++l) { double *o = out + ld*id[l] + k; _mm256_storeu_pd(o, LOAD(o) + sum[k + l]); }
    }
}

/* The sums of the targets j0 to j0+n-1, high(ld,n): their total or, for by > 0, edge e's from high(by*e,:) on. */
enum { CHUNK = 64 };
INLINE void high_sums(const int kind, const int nf, const edges4 *p, int64_t j0, int n, const double *tx, const double *tnx,
                      weights4 *w, double *high, int ld, int by)
{
    enum { SUMS = 60 };
    const int ns = each(kind, nf)*nf, normal = kind == SLPN || kind == DLPN, np = kind == DLPN ? PANEL_DLPN : PANEL, twice = kind == HESS || kind == DLPN;
    memset(high, 0, sizeof *high*ld*n);
    for (int e = 0; e < 3; ++e) {
        int near[CHUNK + 4], far[CHUNK + 4], bent[CHUNK + 4], nn = 0, nr = 0, nb = 0;     /* rfc = 4, rfc < 4, and a nonreal root */
        int64_t at[CHUNK + 4], ab[CHUNK + 4];
        for (int j = 0; j < n; ++j) {
            const int swap = w->rfc[3*(j0 + j) + e] == 4;
            const int64_t k = w->next[e] + nn;
            near[nn] = far[nr] = bent[nb] = j;
            at[nn] = ab[nb] = k;
            nb += swap && w->troot[2*k + 1] != 0;
            nn += swap; nr += !swap;
        }
        w->next[e] += nn;
        double *out = high + by*e;
#define LANES(list, count) const int lanes = count - i < 4 ? count - i : 4; int *id = list + i; \
        for (int l = lanes; l < 4; ++l) id[l] = id[lanes - 1]; \
        const int64_t j[4] = {j0 + id[0], j0 + id[1], j0 + id[2], j0 + id[3]}; \
        v4 x[3], a[3], sum[SUMS]; \
        UNROLL for (int c = 0; c < 3; ++c) { x[c] = of_targets(j, tx, 3, c); if (normal) a[c] = of_targets(j, tnx, 3, c); }
        for (int i = 0; i < nn; i += 4) {
            LANES(near, nn)
            for (int l = lanes; l < 4; ++l) at[i + l] = at[i + lanes - 1];
            const double *const q[4] = {w->w1 + GL8*at[i], w->w1 + GL8*at[i + 1], w->w1 + GL8*at[i + 2], w->w1 + GL8*at[i + 3]};
            v4 w1[GL8];
            columns(GL8, q, w1);
            UNROLL for (int k = 0; k < SUMS; ++k) sum[k] = ALL(0);
            UNROLL for (int k = 0; k < GL8; ++k) {
                v4 r[3];
                UNROLL for (int c = 0; c < 3; ++c) r[c] = ALL(p->x[e][k][c]) - x[c];
                const v4 y = inverse_sqrt(_mm256_max_pd(dot3(r, r), ALL(p->least[e][k]))), y2 = y*y, v3 = w1[k]*y*y2;
                at_node(kind, nf, p, e, k, a, r, v3, v3*y2, sum);
            }
            add_rows(ns, sum, lanes, id, out, ld);
        }
        for (int i = 0; i < nr; i += 4) {
            LANES(far, nr)
            const double *q[4];
            v4 v[2][PANEL_DLPN];
            for (int d = 0; d < (twice ? 2 : 1); ++d) {
                /* weights at the panels' nodes, which lie in pairs +-u */
                v4 mk[PANEL_DLPN];
                for (int l = 0; l < 4; ++l) q[l] = w->moments + w->nm*(3*j[l] + e) + 4 + np*d;
                columns(np, q, mk);
                UNROLL for (int l = 0; l < np/2; ++l) {
                    const double *c = np == PANEL ? gl6[l] : gl8[l];
                    v4 even = mk[0]*c[0], odd = mk[1]*c[1];
                    UNROLL for (int k = 2; k < np; k += 2) { even = MA(mk[k], ALL(c[k]), even); odd = MA(mk[k + 1], ALL(c[k + 1]), odd); }
                    v[d][l] = even + odd; v[d][np - 1 - l] = even - odd;
                }
            }
            UNROLL for (int k = 0; k < SUMS; ++k) sum[k] = ALL(0);
            UNROLL for (int k = 0; k < np; ++k) {
                v4 r[3];
                UNROLL for (int c = 0; c < 3; ++c) r[c] = ALL(p->x[e][GL8 + k][c]) - x[c];
                at_node(kind, nf, p, e, GL8 + k, a, r, v[0][k], twice ? v[1][k] : v[0][k], sum);
            }
            add_rows(ns, sum, lanes, id, out, ld);
        }
        for (int i = 0; i < nb; i += 4) {
            LANES(bent, nb)
            for (int l = lanes; l < 4; ++l) ab[i + l] = ab[i + lanes - 1];
            const int by = 2*w->depth;
            const c4 z = {of_targets(ab + i, w->troot, 2, 0), of_targets(ab + i, w->troot, 2, 1)};
            const c4 c3 = {of_targets(ab + i, w->correction, by, 0), of_targets(ab + i, w->correction, by, 1)};
            const c4 c5 = twice ? (c4){of_targets(ab + i, w->correction, by, 2), of_targets(ab + i, w->correction, by, 3)} : c3;
            root4 o;
            root_at(p, e, x, z, &o);
            UNROLL for (int k = ns; k < SUMS; ++k) sum[k] = ALL(0);
            at_root(kind, nf, p, e, a, &o, c3, c5, sum);
            add_rows(ns, sum, lanes, id, out, ld);
        }
#undef LANES
    }
}
/* Columns first to first+n-1 of the rows high(ld,:) of the targets q, the first of which is j0 in all. */
INLINE void of_rows(const int n, const targets4 *q, int64_t j0, const double *high, int ld, v4 *v)
{
    const double *const p[4] = {high + ld*(q->id[0] - j0), high + ld*(q->id[1] - j0), high + ld*(q->id[2] - j0), high + ld*(q->id[3] - j0)};
    columns(n, p, v);
}

/* ======== Laplace: the SLP, DLPn and DLPnn from the harmonic fit ======== */

int qa4_lap3d_build_fit(const double *sx, const double *snx, const double *sxbd, int32_t nc, const double *rhs, double *f)
{
    if (nc > N) return 1;
    need_tables();
    return harmonic_fit(nc, sx, snx, sxbd, rhs, f);
}

/* 4 pi times the SLP: J. */
INLINE void slp(const int nc, int64_t m, const double *tx, const double *sxbd, const double *dsxbd, const double *f, const double *omega,
                int64_t nm, const double *moments, double *pot)
{
    for (int64_t j = 0; j < m; j += 4) {
        targets4 q;
        v4 row[N], v[NS];
        targets_at(j, m, tx, nm, moments, omega, &q);
        harmonic_row(4, &q, sxbd, dsxbd, row);
        UNROLL for (int k = 0; k < nc; ++k) v[k] = ALL(0);
        combine(nc, N, row, f, 1, N, v);
        put(&q, nc, v, pot, nc);
    }
}
int qa4_lap3dslp_translate_edge_integrand(int64_t m, const double *tx, const double *sxbd, const double *dsxbd, int32_t nc,
                             const double *f, const double *tgl, const double *w1, const double *omega, int64_t nm,
                             const double *moments, double *pot)
{
    (void)tgl; (void)w1;
    if ((nc != 1 && nc != NS) || !moments) return 1;
    need_tables();
    if (nc == 1) slp(1, m, tx, sxbd, dsxbd, f, omega, nm, moments, pot);
    else slp(NS, m, tx, sxbd, dsxbd, f, omega, nm, moments, pot);
    return 0;
}

/* 4 pi times the DLP's gradient (3,nc,m),
 *   d_i J[phi] = J[d_i phi] + int (tau x grad phi)_i/R - phi c_i/R^3 du,
 * or without the remainders the SLP's, whose phi is 0 on the patch. For one density phi is the function on the edges, for ten
 * the four cubics are, and phi at the nodes comes last. */
INLINE void gradient(const int nc, int64_t m, const double *tx, const double *sxbd, const double *dsxbd, const double *f,
                     const double *tgl, weights4 *w, const double *omega, double *grad)
{
    enum { ROW = 16 };                  /* the terms of degree 3 */
    const int no = 3*nc, nf = nc == 1 ? 1 : 4, by = nc == 1 ? 0 : 12, ld = nc == 1 ? 4 : 36;
    nodes4 b;
    edges4 p;
    double phi[NS][NB], dc[3*NS][ROW], de[3*NS][NB], high[CHUNK*36];
    nodes_at(sxbd, dsxbd, &b);
    for (int k = 0; k < nc; ++k) {
        double df[3][N], g[3][NB];
        harmonic_gradient(f + N*k, df);
        for (int c = 0; c < 3; ++c) { memcpy(dc[3*k + c], df[c], 10*sizeof(double)); memcpy(dc[3*k + c] + 10, df[c] + NEVEN, 6*sizeof(double)); }
        turned(dsxbd, &b, 3, df, g, de + 3*k);
        if (w->depth) at_nodes(4, &b, f + N*k, phi[k]);
    }
    if (w->depth) edges_at(tgl, sxbd, dsxbd, PANEL, 1, nc == 1 ? phi[0] : 0, 1, &p);
    for (int64_t j0 = 0; j0 < m; j0 += CHUNK) {
        const int n = m - j0 < CHUNK ? (int)(m - j0) : CHUNK;
        if (w->depth) high_sums(GRAD, nf, &p, j0, n, tx, 0, w, high, ld, by);
        for (int64_t j = j0; j < j0 + n; j += 4) {
            targets4 q;
            v4 row[N], v[3*NS], h[36];
            targets_at(j, j0 + n, tx, w->nm, w->moments, omega, &q);
            harmonic_row(3, &q, sxbd, dsxbd, row);
            memmove(row + 10, row + NEVEN, 6*sizeof *row);
            UNROLL for (int k = 0; k < no; ++k) v[k] = ALL(0);
            combine(no, ROW, row, dc[0], 1, ROW, v);
            combine(no, NB, q.w, de[0], 1, NB, v);
            if (w->depth && nc == 1) {
                of_rows(4, &q, j0, high, ld, h);
                UNROLL for (int c = 0; c < 3; ++c) v[c] -= h[c];
            } else if (w->depth) {
                of_rows(36, &q, j0, high, ld, h);
                for (int c = 0; c < 3; ++c) {
                    v4 minus[NB], s[NS];
                    UNROLL for (int i = 0; i < NB; ++i) minus[i] = -h[3*i + c];
                    UNROLL for (int k = 0; k < NS; ++k) s[k] = v[3*k + c];
                    combine(NS, NB, minus, phi[0], 1, NB, s);
                    UNROLL for (int k = 0; k < NS; ++k) v[3*k + c] = s[k];
                }
            }
            put(&q, no, v, grad, no);
        }
    }
}
int qa4_lap3ddlpn_translate_edge_integrand(int64_t m, const double *tx, const double *sxbd, const double *dsxbd, int32_t nc,
                              const double *f, const double *tgl, const int64_t *rfc, const double *troot,
                              const double *correction, const double *w1, const double *omega, const double *moments, double *grad)
{
    if ((nc != 1 && nc != NS) || !moments) return 1;
    need_tables();
    weights4 w = weights_at(correction != 0, correction ? 4 + PANEL : 4, m, rfc, troot, correction, w1, moments);
    if (nc == 1) gradient(1, m, tx, sxbd, dsxbd, f, tgl, &w, omega, grad);
    else gradient(NS, m, tx, sxbd, dsxbd, f, tgl, &w, omega, grad);
    return 0;
}

/* 4 pi times the DLP's Hessian xx, xy, xz, yy, yz, zz (6,nc,m), with t the turned derivatives tau x grad,
 *   d_i d_j J[phi] = J[d_i d_j phi] + the symmetric part of
 *     int t_j d_i phi/R + (r_j t_i phi - c_j d_i phi)/R^3 - 3 phi c_i r_j/R^5 du,
 * from the integrals of the four cubics on every edge. */
INLINE void hessian(const int nc, int64_t m, const double *tx, const double *sxbd, const double *dsxbd, const double *f,
                    const double *tgl, weights4 *w, const double *omega, double *hess)
{
    enum { ROW = 9, LD = 3*44 };        /* the terms of degree 2 */
    nodes4 b;
    edges4 p;
    double phi[NS][NB], g[3][NS][NB], t[3][NS][NB], dc[5][NS][ROW], de[5][NS][NB], high[CHUNK*LD];
    nodes_at(sxbd, dsxbd, &b);
    for (int k = 0; k < nc; ++k) {
        double df[3][N], ddf[3][3][N], gk[3][NB], tk[3][NB], dd[3][NB], turn[3][3][NB];
        at_nodes(4, &b, f + N*k, phi[k]);
        harmonic_gradient(f + N*k, df);
        turned(dsxbd, &b, 3, df, gk, tk);
        for (int c = 0; c < 3; ++c) {
            memcpy(g[c][k], gk[c], sizeof gk[c]); memcpy(t[c][k], tk[c], sizeof tk[c]);
            harmonic_gradient(df[c], ddf[c]);
            turned(dsxbd, &b, 2, ddf[c], dd, turn[c]);
        }
        for (int q = 0; q < 5; ++q) {
            const int i = first[q], j = second[q];
            memcpy(dc[q][k], ddf[i][j], 6*sizeof(double)); memcpy(dc[q][k] + 6, ddf[i][j] + NEVEN, 3*sizeof(double));
            for (int l = 0; l < NB; ++l) de[q][k][l] = 0.5*(turn[i][j][l] + turn[j][i][l]);
        }
    }
    edges_at(tgl, sxbd, dsxbd, PANEL, 0, 0, 0, &p);
    for (int64_t j0 = 0; j0 < m; j0 += CHUNK) {
        const int n = m - j0 < CHUNK ? (int)(m - j0) : CHUNK;
        high_sums(HESS, 4, &p, j0, n, tx, 0, w, high, LD, 44);
        for (int64_t j = j0; j < j0 + n; j += 4) {
            targets4 q;
            v4 row[N], v[6*NS], h[LD], x[11][NB];
            targets_at(j, j0 + n, tx, w->nm, w->moments, omega, &q);
            harmonic_row(2, &q, sxbd, dsxbd, row);
            memmove(row + 6, row + NEVEN, 3*sizeof *row);
            of_rows(LD, &q, j0, high, LD, h);
            for (int l = 0; l < NB; ++l) for (int c = 0; c < 11; ++c) x[c][l] = h[11*l + c]*(c < 3 ? -0.5 : c < 6 ? 0.5 : -1.);
            for (int d = 0; d < 5; ++d) {
                const int a = first[d], c = second[d];
                v4 s[NS];
                UNROLL for (int k = 0; k < nc; ++k) s[k] = ALL(0);
                combine(nc, ROW, row, dc[d][0], 1, ROW, s);
                combine(nc, NB, q.w, de[d][0], 1, NB, s);
                combine(nc, NB, x[c], g[a][0], 1, NB, s);
                combine(nc, NB, x[a], g[c][0], 1, NB, s);
                combine(nc, NB, x[3 + c], t[a][0], 1, NB, s);
                combine(nc, NB, x[3 + a], t[c][0], 1, NB, s);
                combine(nc, NB, x[6 + d], phi[0], 1, NB, s);
                UNROLL for (int k = 0; k < nc; ++k) v[6*k + d] = s[k];
            }
            UNROLL for (int k = 0; k < nc; ++k) v[6*k + 5] = -(v[6*k] + v[6*k + 3]);
            put(&q, 6*nc, v, hess, 6*nc);
        }
    }
}
int qa4_lap3ddlpnn_translate_edge_integrand(int64_t m, const double *tx, const double *sxbd, const double *dsxbd, int32_t nc,
                               const double *f, const double *tgl, const int64_t *rfc, const double *troot,
                               const double *correction, const double *w1, const double *omega, const double *moments, double *hess)
{
    if ((nc != 1 && nc != NS) || !moments) return 1;
    need_tables();
    weights4 w = weights_at(2, 4 + 2*PANEL, m, rfc, troot, correction, w1, moments);
    if (nc == 1) hessian(1, m, tx, sxbd, dsxbd, f, tgl, &w, omega, hess);
    else hessian(NS, m, tx, sxbd, dsxbd, f, tgl, &w, omega, hess);
    return 0;
}

/* ======== Laplace: the DLP and SLPn from the quaternion fit ======== */

/* The DLP's integrand is tau.(L-F)/R + (r.F)(r.tau)/R^3 with F the translated field and L its linear part, plus l times the
 * solid angle. By parts over the closed boundary it is G/R, G = tau.L + r.F', a cubic in u through its values at the nodes. The
 * coefficient of s^i t^j in the field is a multiple of that of p^(i+j) in one harmonic cubic H, whose curl is -grad lam:
 *   G = tau.H0 + s.dH(s)/du + tau.(t x v) + t.(w x s) + t.((N t) x s),   l = l0 + t.v,   v = grad lam(t) = l1 + (S + E t) t,
 * S and E the symmetric traceless second and halved third derivatives of lam, N = E tau and w = S tau + N s. The table gives H
 * on the harmonics that x, y, z, xx, xy, xz, yy, yz, xxx, xxy, xxz, xyy, xyz, yyy, yyz start, then H0, l0, l1, S and E. */
typedef struct { double l0, l1[3], s2[5], e3[7], g[9][NB]; } field4;     /* G by its terms 1, x, y, z, xx-zz, yy-zz, xy, xz, yz */

/* The field of the DLP of the fit a, or the three of -a e_c, whose lam and H are those of one quaternion lam + H permuted. */
INLINE void fields_at(const int nf, const double *sxbd, const double *dsxbd, const double *a, const int32_t *index, const double *value, field4 *p)
{
    double h[64], lam[15];
    for (int i = 0; i < 64; ++i) h[i] = value[4*i]*a[index[4*i] - 1] + value[4*i + 1]*a[index[4*i + 1] - 1]
                                      + value[4*i + 2]*a[index[4*i + 2] - 1] + value[4*i + 3]*a[index[4*i + 3] - 1];
    const double *h0 = h + 45, *l = h + 48;
    if (nf == 1) {
        p->l0 = l[0];
        memcpy(p->l1, l + 1, sizeof p->l1); memcpy(p->s2, l + 4, sizeof p->s2); memcpy(p->e3, l + 9, sizeof p->e3);
    } else {
        const double q[15] = {l[1], l[2], l[3], -l[4], l[5], l[6], -l[7], l[8], -l[9], -l[10], l[11], -l[12], 2*l[13], -l[14], l[15]};
        memcpy(lam, q, sizeof lam);
        for (int c = 0; c < 3; ++c) {
            const double *u = h + c;
            p[c] = (field4){h0[c], {u[0], u[3], u[6]}, {-u[9], u[12], u[15], -u[18], u[21]},
                            {-u[24], -u[27], u[30], -u[33], 0.5*u[36], -u[39], u[42]}, {{0}}};
        }
    }
#define N3(a, x, b, y, c, z) MA(z, ALL(c), MA(y, ALL(b), (x)*(a)))
    for (int e = 0; e < 3; ++e) {
        static const int64_t id[3][4] = {{0, 1, 2, 3}, {4, 5, 6, 7}, {8, 9, 10, 11}};
        v4 s[3], tau[3], f[4];
        for (int c = 0; c < 3; ++c) { s[c] = of_targets(id[e], sxbd, 3, c); tau[c] = of_targets(id[e], dsxbd, 3, c); }
        const v4 x = s[0], y = s[1], z = s[2], tx = tau[0], ty = tau[1], tz = tau[2];
        const v4 zz = z*z, za = z*tz, xx = NMA(x, x, zz), yy = NMA(y, y, zz), dxx = NMA(x, tx, za), dyy = NMA(y, ty, za), dxy = MA(y, tx, x*ty);
        const v4 d[15] = {tx, ty, tz, dxx, dxy, MA(z, tx, x*tz), dyy, MA(z, ty, y*tz),
                          MA(xx, tx, 2*x*z*tz), MA(xx, ty, 2*y*dxx), NMA(xx, tz, 2*x*z*tx), MA(yy, tx, 2*x*dyy), MA(z, dxy, x*y*tz),
                          MA(yy, ty, 2*y*z*tz), NMA(yy, tz, 2*y*z*ty)};
        UNROLL for (int c = 0; c < 3; ++c) { f[c] = d[0]*h[c]; UNROLL for (int b = 1; b < 15; ++b) f[c] = MA(d[b], ALL(h[3*b + c]), f[c]); }
        if (nf == 1) _mm256_storeu_pd(p->g[0] + 4*e, MA(z, f[2], MA(y, f[1], MA(x, f[0], N3(h0[0], tx, h0[1], ty, h0[2], tz)))));
        else {
            f[3] = d[0]*lam[0];
            UNROLL for (int b = 1; b < 15; ++b) f[3] = MA(d[b], ALL(lam[b]), f[3]);
            UNROLL for (int c = 0; c < 3; ++c) {
                const int c1 = (c + 1)%3, c2 = (c + 2)%3;
                const v4 v = NMA(s[c], f[3], NMA(s[c1], f[c2], s[c2]*f[c1]));
                _mm256_storeu_pd(p[c].g[0] + 4*e, NMA(tau[c], ALL(l[0]), NMA(tau[c1], ALL(h0[c2]), MA(tau[c2], ALL(h0[c1]), v))));
            }
        }
        UNROLL for (int c = 0; c < nf; ++c) {
            const double *S = p[c].s2, *E = p[c].e3, exzz = -(E[0] + E[3]), eyzz = -(E[1] + E[5]), szz = -(S[0] + S[3]);
            const v4 nxx = N3(E[0], tx, E[1], ty, E[2], tz), nxy = N3(E[1], tx, E[3], ty, E[4], tz), nyy = N3(E[3], tx, E[5], ty, E[6], tz);
            const v4 nxz = N3(E[2], tx, E[4], ty, exzz, tz), nyz = N3(E[4], tx, E[6], ty, eyzz, tz), nzz = -(nxx + nyy);
            const v4 wx = MA(nxz, z, MA(nxy, y, MA(nxx, x, N3(S[0], tx, S[1], ty, S[2], tz))));
            const v4 wy = MA(nyz, z, MA(nyy, y, MA(nxy, x, N3(S[1], tx, S[3], ty, S[4], tz))));
            const v4 wz = MA(nzz, z, MA(nyz, y, MA(nxz, x, N3(S[2], tx, S[4], ty, szz, tz))));
            const v4 o[8] = {NMA(wz, y, wy*z), NMA(wx, z, wz*x), NMA(wy, x, wx*y), NMA(nxz, y, nxy*z), NMA(nxy, z, nyz*x),
                             NMA(nyz, y, MA(nxz, x, (nyy - nxx)*z)), NMA(nxy, x, MA(nyz, z, (nxx - nzz)*y)), NMA(nxz, z, MA(nxy, y, (nzz - nyy)*x))};
            UNROLL for (int b = 0; b < 8; ++b) _mm256_storeu_pd(p[c].g[1 + b] + 4*e, o[b]);
        }
    }
#undef N3
}

/* For one density the DLP (m), or the SLPn (3,m) as the three DLPs. */
INLINE void quaternion_one(const int nf, int64_t m, const double *tx, const double *sxbd, const double *dsxbd, const double *a,
                           const int32_t *index, const double *value, const double *moments, const double *omega, double *out)
{
    field4 p[3];
    fields_at(nf, sxbd, dsxbd, a, index, value, p);
    for (int64_t j = 0; j < m; j += 4) {
        targets4 q;
        v4 tau[3] = {ALL(0), ALL(0), ALL(0)}, o[3];
        targets_at(j, m, tx, 4, moments, omega, &q);
        combine(3, NB, q.w, dsxbd, 3, 1, tau);
        const v4 x = q.t[0], y = q.t[1], z = q.t[2];
        const v4 h[8] = {x, y, z, NMA(z, z, x*x), NMA(z, z, y*y), x*y, x*z, y*z};
        UNROLL for (int c = 0; c < nf; ++c) {
            const double *l1 = p[c].l1, *S = p[c].s2, *E = p[c].e3, exzz = -(E[0] + E[3]), eyzz = -(E[1] + E[5]);
#define E3(a, b, c, d) MA(z, ALL(d), MA(y, ALL(c), MA(x, ALL(b), ALL(a))))
            const v4 mxx = E3(S[0], E[0], E[1], E[2]), mxy = E3(S[1], E[1], E[3], E[4]), myy = E3(S[3], E[3], E[5], E[6]);
            const v4 mxz = E3(S[2], E[2], E[4], exzz), myz = E3(S[4], E[4], E[6], eyzz);
#undef E3
            const v4 vx = MA(mxz, z, MA(mxy, y, MA(mxx, x, ALL(l1[0])))), vy = MA(myz, z, MA(myy, y, MA(mxy, x, ALL(l1[1]))));
            const v4 vz = NMA(mxx + myy, z, MA(myz, y, MA(mxz, x, ALL(l1[2]))));
            const v4 l = MA(vz, z, MA(vy, y, MA(vx, x, ALL(p[c].l0))));
            v4 g[9], s = l*q.omega;
            UNROLL for (int b = 0; b < 9; ++b) g[b] = ALL(0);
            combine(9, NB, q.w, p[c].g[0], 1, NB, g);
            s = MA(NMA(z, vy, y*vz), tau[0], MA(NMA(x, vz, z*vx), tau[1], MA(NMA(y, vx, x*vy), tau[2], s))) + g[0];
            UNROLL for (int b = 0; b < 8; ++b) s = MA(h[b], g[1 + b], s);
            o[c] = s;
        }
        put(&q, nf, o, out, nf);
    }
}

/* For ten fits a, the DLP (10,m) or the SLPn (3,10,m): the sum's derivatives in the 40 entries of a quaternion fit, from the
 * terms of qa4_lap3d_mod's adjoint tables, D(c,k) = int r_c xi_k'/R times xi_b at the target, then (int tau/R, omega) xi_b. */
INLINE void quaternion_ten(const int slpn, int64_t m, const double *tx, const double *sxbd, const double *dsxbd, const double *a,
                           const int32_t *start, const int32_t *term, const double *value, const double *moments, const double *omega, double *out)
{
    enum { NX = 16 };
    double slope[NB][15];
    for (int i = 0; i < NB; ++i) {
        const double *r = sxbd + 3*i, *d = dsxbd + 3*i, x = r[0], y = r[1], z = r[2], dx = d[0], dy = d[1], dz = d[2];
        const double xx = x*x - z*z, yy = y*y - z*z, xy = x*y, xz = x*z, yz = y*z;
        const double h[15] = {dx, dy, dz, 2*(x*dx - z*dz), x*dy + y*dx, x*dz + z*dx, 2*(y*dy - z*dz), y*dz + z*dy,
                              3*xx*dx - 6*xz*dz, 2*xy*dx + xx*dy - 2*yz*dz, 2*xz*dx + xx*dz, yy*dx + 2*xy*dy - 2*xz*dz,
                              yz*dx + xz*dy + xy*dz, 3*yy*dy - 6*yz*dz, 2*yz*dy + yy*dz};
        memcpy(slope[i], h, sizeof h);
    }
    for (int64_t j = 0; j < m; j += 4) {
        targets4 q;
        v4 x[226], tau[4], w[3][NB], rows[4*NS], o[3*NS];
        targets_at(j, m, tx, 4, moments, omega, &q);
        const v4 t0 = q.t[0], t1 = q.t[1], t2 = q.t[2], cc = t2*t2, aa = NMA(t2, t2, t0*t0), bb = NMA(t2, t2, t1*t1), ab = t0*t1;
        const v4 xi[NX] = {ALL(1), t0, t1, t2, aa, ab, t0*t2, bb, t1*t2, t0*NMA(cc, ALL(2), aa), aa*t1, t2*MA(cc, ALL(2./3), aa),
                           t0*bb, ab*t2, t1*NMA(cc, ALL(2), bb), t2*MA(cc, ALL(2./3), bb)};
        for (int c = 0; c < 3; ++c) {
            v4 d[15];
            for (int i = 0; i < NB; ++i) w[c][i] = q.w[i]*(ALL(sxbd[3*i + c]) - q.t[c]);
            UNROLL for (int k = 0; k < 15; ++k) d[k] = ALL(0);
            combine(15, NB, w[c], slope[0], 15, 1, d);
            for (int k = 0; k < 15; ++k) x[3*k + c] = d[k];
        }
        for (int c = 0; c < 3; ++c) tau[c] = ALL(0);
        combine(3, NB, q.w, dsxbd, 3, 1, tau);
        tau[3] = q.omega;
        v4 *at = x + 45;
        for (int b = 1; b < 9; ++b) { const int n = b < 4 ? 24 : 9; for (int k = 0; k < n; ++k) *at++ = x[k]*xi[b]; }
        for (int b = 0; b < NX; ++b) for (int c = 0; c < 4; ++c) *at++ = tau[c]*xi[b];
        for (int i = 0; i < 4*NS; ++i) {
            v4 s = ALL(0);
            for (int k = start[i] - 1; k < start[i + 1] - 1; ++k) s = MA(x[term[k] - 1], ALL(value[k]), s);
            rows[i] = s;
        }
        UNROLL for (int k = 0; k < 3*NS; ++k) o[k] = ALL(0);
        if (!slpn) combine(NS, 4*NS, rows, a, 1, 4*NS, o);
        else for (int n = 0; n < NS; ++n) {
            /* the vector part q0 a - a0 q + a x q */
            v4 s[3] = {ALL(0), ALL(0), ALL(0)};
            for (int k = 0; k < NS; ++k) {
                const double *b = a + 4*(k + NS*n);
                const v4 *r = rows + 4*k;
                UNROLL for (int c = 0; c < 3; ++c) {
                    const int c1 = 1 + (c + 1)%3, c2 = 1 + (c + 2)%3;
                    s[c] = MA(r[0], ALL(b[1 + c]), NMA(r[1 + c], ALL(b[0]), MA(r[c2], ALL(b[c1]), NMA(r[c1], ALL(b[c2]), s[c]))));
                }
            }
            UNROLL for (int c = 0; c < 3; ++c) o[3*n + c] = s[c];
        }
        put(&q, slpn ? 3*NS : NS, o, out, slpn ? 3*NS : NS);
    }
}
#define QUATERNION(name, slpn) \
int name(int64_t m, const double *tx, const double *sxbd, const double *dsxbd, int32_t nc, const double *a, const int32_t *harmonic_index, \
         const double *harmonic_value, const int32_t *adjoint_first, const int32_t *adjoint_term, const double *adjoint_value, \
         const double *tgl, const double *w1, const double *omega, const double *moments, double *out) \
{ \
    (void)tgl; (void)w1; \
    if ((nc != 1 && nc != NS) || !moments) return 1; \
    need_tables(); \
    if (nc == 1) quaternion_one(slpn ? 3 : 1, m, tx, sxbd, dsxbd, a, harmonic_index, harmonic_value, moments, omega, out); \
    else quaternion_ten(slpn, m, tx, sxbd, dsxbd, a, adjoint_first, adjoint_term, adjoint_value, moments, omega, out); \
    return 0; \
}
QUATERNION(qa4_lap3ddlp_translate_edge_integrand, 0)
QUATERNION(qa4_lap3dslpn_translate_edge_integrand, 1)

/* ======== Stokes ======== */

/* The sums of twelve functions c(3,0:3,25) with the weights 1 and x, or a.x and a, their terms e(3,0:3,12) over R at the nodes, and
 * the terms over R^3 and R^5 of the edge values v(5,12), for nc densities. For one density v are the functions on the edges, for
 * more the four cubics are. */
INLINE void stokes(const int ikernel, const int one, int64_t m, const double *tx, const double *tnx, const double *sxbd, const double *dsxbd,
                   int nc, const double *c, const double *e, const double *v, const double *tgl, weights4 *w, const double *omega, double *u)
{
    enum { MANY = 3*NS };
    const int velocity = ikernel == STO_SLP || ikernel == STO_DLP, high = ikernel != STO_SLP;
    const int kind = ikernel == STO_DLP ? DLP : ikernel == STO_SLPN ? SLPN : DLPN, np = parts(kind), nf = one ? 1 : 4;
    const int by = one ? 0 : 12*np, ld = one ? 4 : 36*np;
    double sums[one ? CHUNK*4 : CHUNK*180];
    edges4 p;
    if (high) edges_at(tgl, sxbd, dsxbd, kind == DLPN ? PANEL_DLPN : PANEL, np, one ? v : 0, 5, &p);
    for (int64_t j0 = 0; j0 < m; j0 += CHUNK) {
        const int n = m - j0 < CHUNK ? (int)(m - j0) : CHUNK;
        if (high) high_sums(kind, nf, &p, j0, n, tx, tnx, w, sums, ld, by);
        for (int64_t j = j0; j < j0 + n; j += 4) {
            targets4 q;
            v4 row[N], b[4], h[180], o[3*MANY], z[3][MANY];
            targets_at(j, j0 + n, tx, w->nm, w->moments, omega, &q);
            harmonic_row(velocity ? 4 : 3, &q, sxbd, dsxbd, row);
            b[0] = ALL(1);
            UNROLL for (int i = 0; i < 3; ++i) b[1 + i] = velocity ? q.t[i] : of_targets(q.id, tnx, 3, i);
            if (!velocity) b[0] = dot3(b + 1, q.t)*(ikernel == STO_DLPN ? 2. : 1.);
            for (int k = 0; k < nc; ++k) UNROLL for (int i = 0; i < 3; ++i) z[i][k] = ALL(0);
            if (high && one) {
                of_rows(4, &q, j0, sums, ld, h);
                UNROLL for (int i = 0; i < 3; ++i) z[i][0] = h[i];
            } else if (high) {
                of_rows(36*np, &q, j0, sums, ld, h);
                for (int i = 0; i < 3; ++i)
                    for (int d = 0; d < np; ++d) {
                        v4 x[NB];
                        for (int l = 0; l < NB; ++l) x[l] = h[3*np*l + 3*d + i];
                        combine(MANY, NB, x, v + d, 5, 5*NB, z[i]);
                    }
            }
            for (int k = 0; k < nc; ++k) {
                const double *ck = c + 12*N*k;
                v4 s[12];
                UNROLL for (int f = 0; f < 12; ++f) s[f] = ALL(0);
                combine(12, 10, row, ck, 12, 1, s);
                combine(12, 6, row + NEVEN, ck + 12*NEVEN, 12, 1, s);
                combine(12, NB, q.w, e + 12*NB*k, 12, 1, s);
                if (velocity) {         /* the terms of degree 4, of the functions with weight 1 alone */
                    combine(3, 5, row + 10, ck + 12*10, 12, 1, s);
                    combine(3, 4, row + NEVEN + 6, ck + 12*(NEVEN + 6), 12, 1, s);
                }
                UNROLL for (int i = 0; i < 3; ++i)
                    o[3*k + i] = MA(b[3], s[9 + i], MA(b[2], s[6 + i], MA(b[1], s[3 + i], MA(b[0], s[i], z[i][k]))));
            }
            put(&q, one ? 3 : 3*nc, o, u, 3*nc);
        }
    }
}

/* 8 pi times the SLP or 4 pi times the DLP, SLPn or DLPn (3,nc,m), for nc = 1 or the 30 densities of the matrix. */
int qa4_sto3d_translate_edge_integrand(int32_t ikernel, int64_t m, const double *tx, const double *tnx, const double *sxbd, const double *dsxbd, int32_t nc,
                               const double *c, const double *e, const double *v, const double *tgl, const int64_t *rfc,
                               const double *troot, const double *correction, const double *w1,
                               const double *omega, const double *moments, double *u)
{
    if ((nc != 1 && nc != 3*NS) || !moments) return 1;
    need_tables();
    const int depth = ikernel == STO_SLP ? 0 : ikernel == STO_DLPN ? 2 : 1, panel = ikernel == STO_DLPN ? PANEL_DLPN : PANEL;
    weights4 w = weights_at(depth, 4 + depth*panel, m, rfc, troot, correction, w1, moments);
#define CALL(k) do { if (nc == 1) stokes(k, 1, m, tx, tnx, sxbd, dsxbd, 1, c, e, v, tgl, &w, omega, u); \
                     else stokes(k, 0, m, tx, tnx, sxbd, dsxbd, nc, c, e, v, tgl, &w, omega, u); } while (0)
    switch (ikernel) {
    case STO_SLP: CALL(STO_SLP); break;
    case STO_DLP: CALL(STO_DLP); break;
    case STO_SLPN: CALL(STO_SLPN); break;
    default: CALL(STO_DLPN); break;
    }
#undef CALL
    return 0;
}

/* The matrix: the blocks (i,c) for the density e_c that is 1 at node s, by columns 10 c + s. The fits above are linear in 25 data,
 * ten values V_s, ten slopes N_s and five edge values E_l. One pass per target gives G_i = J[d_i phi] + int (tau x grad phi)_i/R du
 * for the harmonic phi with one of them equal to 1, and J of the N_s. The blocks are then sums over the nodes, with D_c the surface
 * gradient, tau x n = q and x' the source:
 *   SLP     (x-x')_c G_i[N] - delta_ic J[N];
 *   DLP     (x'-x)_c G_i[V] + n_c G_i[N] -+ J[N](D_i n_c - n_i D_c) and the edges' terms with the density itself;
 *   SLPN    with s = n_c f and its slope D.f - div n s, and the edges' terms with s and p = q.f;
 *   DLPN    twice that for g_k = D_k n_c - n_k D_c, and G of the density along the target's normal. */
enum { ND = 3*NS, WIDE = 32, ROWS = 16 + NB };          /* rows of 30 columns, padded to vectors */
typedef struct {
    patch4 p;
    double g[ROWS][3*N], j[N][NS];                      /* G_i at nd i + data over the gradients' terms and 1/R at the nodes; J */
    double d[NS][WIDE], m[NS][WIDE];                    /* D_c, and D_i n_c - n_i D_c at (i,c) = (0,1), (1,2), (2,0) */
    double bend[NS], ne[NB][3], q[NB][3], at[NB][NS];   /* div n, n and tau x n at the edge nodes, edge_p by rows */
    double w[NS][WIDE], s[NB][WIDE], t[NB][WIDE];       /* the DLPn's slope, s and p */
} tables4;

/* out(k,:) += t(by_k*k + by_r*r) in(r,:) summed over r. */
INLINE void table_product(const int rows, const double *t, int by_k, int by_r, const double (*in)[WIDE], double (*out)[WIDE])
{
    for (int k = 0; k < rows; ++k) {
        v4 s[WIDE/4];
        UNROLL for (int f = 0; f < WIDE/4; ++f) s[f] = LOAD(out[k] + 4*f);
        for (int r = 0; r < NS; ++r) {
            const v4 a = ALL(t[by_k*k + by_r*r]);
            UNROLL for (int f = 0; f < WIDE/4; ++f) s[f] = MA(a, LOAD(in[r] + 4*f), s[f]);
        }
        UNROLL for (int f = 0; f < WIDE/4; ++f) _mm256_storeu_pd(out[k] + 4*f, s[f]);
    }
}
static int tables_at(const int ikernel, const double *sx, const double *snx, const double *rts, const double *rps, const double *sxbd,
                     const double *dsxbd, const double *du, const double *dv, const double *edge_p, tables4 *t)
{
    const int slp = ikernel == STO_SLP, nd = slp ? NS : N;
    double rhs[N][N] = {{0}}, phi[N][N];
    nodes4 b;
    patch_at(sx, snx, rts, rps, &t->p);
    for (int k = 0; k < nd; ++k) rhs[k][slp ? NS + k : k] = 1;
    if (harmonic_fit(nd, sx, snx, sxbd, rhs[0], phi[0])) return 1;
    nodes_at(sxbd, dsxbd, &b);
    for (int f = 0; f < nd; ++f) {
        double g[3][N], at[3][NB], edge[3][NB];
        harmonic_gradient(phi[f], g);
        turned(dsxbd, &b, 3, g, at, edge);
        for (int i = 0; i < 3; ++i) {
            for (int k = 0; k < 10; ++k) t->g[k][nd*i + f] = g[i][k];
            for (int k = 0; k < 6; ++k) t->g[10 + k][nd*i + f] = g[i][NEVEN + k];
            for (int k = 0; k < NB; ++k) t->g[16 + k][nd*i + f] = edge[i][k];
        }
    }
    for (int k = 0; k < N; ++k) for (int s = 0; s < NS; ++s) t->j[k][s] = phi[slp ? s : NS + s][k];
    if (slp) return 0;

    const double (*n)[NS] = t->p.n;
    memset(t->d, 0, sizeof t->d); memset(t->m, 0, sizeof t->m);
    for (int l = 0; l < NB; ++l) for (int s = 0; s < NS; ++s) t->at[l][s] = edge_p[l + NB*s];
    for (int r = 0; r < NS; ++r) {
        for (int c = 0; c < 3; ++c) for (int s = 0; s < NS; ++s) t->d[r][NS*c + s] = t->p.a[c][r]*du[r + NS*s] + t->p.b[c][r]*dv[r + NS*s];
        for (int i = 0; i < 3; ++i) for (int s = 0; s < NS; ++s) t->m[r][NS*i + s] = t->d[r][NS*i + s]*n[(i + 1)%3][r] - n[i][r]*t->d[r][NS*((i + 1)%3) + s];
    }
    if (ikernel == STO_DLP) return 0;
    for (int r = 0; r < NS; ++r) {
        t->bend[r] = 0;
        for (int c = 0; c < 3; ++c) for (int s = 0; s < NS; ++s) t->bend[r] += t->d[r][NS*c + s]*n[c][s];
    }
    for (int l = 0; l < NB; ++l) {
        double *ne = t->ne[l];
        for (int c = 0; c < 3; ++c) { ne[c] = 0; for (int s = 0; s < NS; ++s) ne[c] += t->at[l][s]*n[c][s]; }
        for (int c = 0; c < 3; ++c) t->q[l][c] = dsxbd[3*l + (c + 1)%3]*ne[(c + 2)%3] - dsxbd[3*l + (c + 2)%3]*ne[(c + 1)%3];
    }
    if (ikernel == STO_SLPN) return 0;
    /* the divergence of g_k less div n times its normal part, and that part and p at the edge nodes */
    for (int r = 0; r < NS; ++r) for (int f = 0; f < WIDE; ++f) t->w[r][f] = t->bend[r]*t->d[r][f];
    memset(t->s, 0, sizeof t->s); memset(t->t, 0, sizeof t->t);
    for (int k = 0; k < 3; ++k) {
        double g[NS][WIDE] = {{0}}, e[NB][WIDE] = {{0}};
        for (int r = 0; r < NS; ++r)
            for (int c = 0; c < 3; ++c) for (int s = 0; s < NS; ++s) g[r][NS*c + s] = t->d[r][NS*k + s]*n[c][r] - n[k][r]*t->d[r][NS*c + s];
        table_product(NS, t->d[0] + NS*k, WIDE, 1, (const double (*)[WIDE])g, t->w);
        table_product(NB, t->at[0], NS, 1, (const double (*)[WIDE])g, e);
        for (int l = 0; l < NB; ++l) for (int f = 0; f < WIDE; ++f) { t->s[l][f] += t->ne[l][k]*e[l][f]; t->t[l][f] += t->q[l][k]*e[l][f]; }
    }
    return 0;
}

INLINE void blocks(const int ikernel, int64_t m, const double *tx, const double *tnx, const double *sxbd, const double *dsxbd,
                   const tables4 *t, const double *tgl, weights4 *w, const double *omega, double *u)
{
    const int traction = ikernel == STO_SLPN || ikernel == STO_DLPN, high = ikernel != STO_SLP, nd = high ? N : NS;
    const int kind = ikernel == STO_DLP ? DLP : ikernel == STO_SLPN ? SLPN : DLPN, np = parts(kind), ld = 36*np;
    const double (*px)[NS] = t->p.x, (*n)[NS] = t->p.n;
    double sums[CHUNK*180];
    edges4 p;
    if (high) edges_at(tgl, sxbd, dsxbd, kind == DLPN ? PANEL_DLPN : PANEL, 0, 0, 0, &p);
    for (int64_t j0 = 0; j0 < m; j0 += CHUNK) {
        const int nt = m - j0 < CHUNK ? (int)(m - j0) : CHUNK;
        if (high) high_sums(kind, 4, &p, j0, nt, tx, tnx, w, sums, ld, 12*np);
        for (int64_t j = j0; j < j0 + nt; j += 4) {
            targets4 q;
            v4 row[N], k[ROWS], G[3*N], J[NS], h[180], a[3], o[3][ND], out[9*NS];
            targets_at(j, j0 + nt, tx, w->nm, w->moments, omega, &q);
            const v4 *x = q.t;
            harmonic_row(traction ? 3 : 4, &q, sxbd, dsxbd, row);
            memcpy(k, row, 10*sizeof *k); memcpy(k + 10, row + NEVEN, 6*sizeof *k); memcpy(k + 16, q.w, sizeof q.w);
            UNROLL for (int f = 0; f < 3*nd; ++f) G[f] = ALL(0);
            combine(3*nd, ROWS, k, t->g[0], 3*N, 1, G);
            if (traction) UNROLL for (int i = 0; i < 3; ++i) a[i] = of_targets(q.id, tnx, 3, i);
            else {
                UNROLL for (int s = 0; s < NS; ++s) J[s] = ALL(0);
                combine(NS, N, row, t->j[0], NS, 1, J);
            }
            if (!high) {
                for (int i = 0; i < 3; ++i)
                    for (int c = 0; c < 3; ++c)
                        for (int s = 0; s < NS; ++s) { const v4 r = (x[c] - px[c][s])*G[NS*i + s]; o[i][NS*c + s] = i == c ? (v4)(r - J[s]) : r; }
            } else {
                /* z(i,c,l): what the density's values at the edge nodes l are multiplied by */
                const v4 *V[3] = {G, G + N, G + 2*N}, *S[3] = {V[0] + NS, V[1] + NS, V[2] + NS}, *E[3] = {S[0] + NS, S[1] + NS, S[2] + NS};
                v4 z[3][3][NB], H[3][NS], aS[NS], dx[NS], an[NS], ex[5], A[NB], B[NB];
                of_rows(ld, &q, j0, sums, ld, h);
                if (kind != SLPN) for (int i = 0; i < 3; ++i) for (int c = 0; c < 3; ++c) for (int l = 0; l < NB; ++l) z[i][c][l] = h[3*np*l + 3*c + i];
                if (traction) {
                    const double two = kind == DLPN ? 2 : 1;
                    const v4 ax = dot3(a, x);
                    for (int s = 0; s < NS; ++s) {
                        dx[s] = two*NMA(a[2], ALL(px[2][s]), NMA(a[1], ALL(px[1][s]), NMA(a[0], ALL(px[0][s]), ax)));
                        an[s] = MA(a[2], ALL(n[2][s]), MA(a[1], ALL(n[1][s]), a[0]*n[0][s]));
                        aS[s] = MA(a[2], S[2][s], MA(a[1], S[1][s], a[0]*S[0][s]));
                    }
                    for (int l = 0; l < 5; ++l) {
                        const double *e = sxbd + 3*fit_node[l];
                        ex[l] = two*NMA(a[2], ALL(e[2]), NMA(a[1], ALL(e[1]), NMA(a[0], ALL(e[0]), ax)));
                    }
                }
                if (kind == DLP) {
                    for (int i = 0; i < 3; ++i)
                        for (int c = 0; c < 3; ++c) {
                            v4 *y = z[i][c];
                            for (int s = 0; s < NS; ++s) o[i][NS*c + s] = MA(S[i][s], ALL(n[c][s]), (px[c][s] - x[c])*V[i][s]);
                            if (c == (i + 1)%3) for (int l = 0; l < NB; ++l) y[l] = MA(q.w[l], ALL(dsxbd[3*l + (i + 2)%3]), y[l]);
                            if (c == (i + 2)%3) for (int l = 0; l < NB; ++l) y[l] = NMA(q.w[l], ALL(dsxbd[3*l + (i + 1)%3]), y[l]);
                            for (int l = 0; l < 5; ++l) y[fit_node[l]] = MA(sxbd[3*fit_node[l] + c] - x[c], E[i][l], y[fit_node[l]]);
                        }
                } else for (int i = 0; i < 3; ++i) {
                    const int at = kind == DLPN ? 9 : 0;
                    for (int l = 0; l < NB; ++l) { A[l] = h[3*np*l + at + i]; B[l] = h[3*np*l + at + 3 + i]; }
                    for (int l = 0; l < 5; ++l) B[fit_node[l]] = MA(ex[l], E[i][l], B[fit_node[l]]);
                    for (int s = 0; s < NS; ++s) H[i][s] = dx[s]*S[i][s];
                    if (kind == SLPN) {
                        v4 y[NS];
                        for (int s = 0; s < NS; ++s) y[s] = NMA(H[i][s], ALL(t->bend[s]), MA(an[s], S[i][s], dx[s]*V[i][s]));
                        for (int c = 0; c < 3; ++c) {
                            for (int s = 0; s < NS; ++s) {
                                const v4 r = NMA(a[c], S[i][s], y[s]*n[c][s]);
                                o[i][NS*c + s] = i == c ? (v4)(r - aS[s]) : r;
                            }
                            for (int l = 0; l < NB; ++l) z[i][c][l] = MA(A[l], ALL(t->q[l][c]), B[l]*t->ne[l][c]);
                        }
                        combine(ND, NS, H[i], t->d[0], WIDE, 1, o[i]);
                    } else {
                        v4 y[NS], ad[NS][NS], aV[NS], aE[5];
                        for (int s = 0; s < NS; ++s) { aV[s] = MA(a[2], V[2][s], MA(a[1], V[1][s], a[0]*V[0][s])); y[s] = -MA(an[s], S[i][s], dx[s]*V[i][s]); }
                        for (int l = 0; l < 5; ++l) aE[l] = MA(a[2], E[2][l], MA(a[1], E[1][l], a[0]*E[0][l]));
                        for (int r = 0; r < NS; ++r)
                            for (int s = 0; s < NS; ++s) ad[r][s] = MA(a[2], ALL(t->d[r][2*NS + s]), MA(a[1], ALL(t->d[r][NS + s]), a[0]*t->d[r][s]));
                        for (int c = 0; c < 3; ++c) {
                            v4 v[NS];
                            for (int s = 0; s < NS; ++s) v[s] = i == c ? MA(a[c], V[i][s], aV[s]) : (v4)(a[c]*V[i][s]);
                            for (int r = 0; r < NS; ++r) { const v4 f = S[i][r]*n[c][r]; UNROLL for (int s = 0; s < NS; ++s) v[s] = NMA(f, ad[r][s], v[s]); }
                            memcpy(o[i] + NS*c, v, sizeof v);
                            for (int l = 0; l < 5; ++l) { v4 *f = z[i][c] + fit_node[l]; *f = MA(a[c], E[i][l], *f); if (i == c) *f += aE[l]; }
                        }
                        combine(ND, NS, y, t->d[0], WIDE, 1, o[i]);
                        combine(ND, NS, H[i], t->w[0], WIDE, 1, o[i]);
                        combine(ND, NB, B, t->s[0], WIDE, 1, o[i]);
                        combine(ND, NB, A, t->t[0], WIDE, 1, o[i]);
                    }
                }
                if (kind != SLPN) {
                    v4 r[ND];
                    UNROLL for (int f = 0; f < ND; ++f) r[f] = ALL(0);
                    combine(ND, NS, kind == DLP ? J : aS, t->m[0], WIDE, 1, r);
                    for (int i = 0; i < 3; ++i) {
                        const int c = (i + 1)%3;
                        for (int s = 0; s < NS; ++s) { o[i][NS*c + s] -= r[NS*i + s]; o[c][NS*i + s] += r[NS*i + s]; }
                    }
                }
                for (int i = 0; i < 3; ++i) for (int c = 0; c < 3; ++c) combine(NS, NB, z[i][c], t->at[0], NS, 1, o[i] + NS*c);
            }
            for (int s = 0; s < NS; ++s) for (int c = 0; c < 3; ++c) for (int i = 0; i < 3; ++i) out[9*s + 3*c + i] = o[i][NS*c + s];
            put(&q, 9*NS, out, u, 9*NS);
        }
    }
}

/* The same multiples of the blocks u(3,3,10,m) for the densities e_c that are 1 at one node. */
int qa4_sto3d_edge_translate(int32_t ikernel, int64_t m, const double *tx, const double *tnx, const double *sx, const double *snx,
                             const double *rts, const double *rps, const double *sxbd, const double *dsxbd, const double *du,
                             const double *dv, const double *edge_p, const double *tgl, const int64_t *rfc, const double *troot,
                             const double *correction, const double *w1, const double *omega, const double *moments, double *u)
{
    if (!moments) return 1;
    need_tables();
    const int depth = ikernel == STO_SLP ? 0 : ikernel == STO_DLPN ? 2 : 1, panel = ikernel == STO_DLPN ? PANEL_DLPN : PANEL;
    weights4 w = weights_at(depth, 4 + depth*panel, m, rfc, troot, correction, w1, moments);
    tables4 t;
#define CALL(k) do { if (tables_at(k, sx, snx, rts, rps, sxbd, dsxbd, du, dv, edge_p, &t)) return 1; \
                     blocks(k, m, tx, tnx, sxbd, dsxbd, &t, tgl, &w, omega, u); } while (0)
    switch (ikernel) {
    case STO_SLP: CALL(STO_SLP); break;
    case STO_DLP: CALL(STO_DLP); break;
    case STO_SLPN: CALL(STO_SLPN); break;
    default: CALL(STO_DLPN); break;
    }
#undef CALL
    return 0;
}
