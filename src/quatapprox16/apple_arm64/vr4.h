/* Apple ARM64 kernels of qa4_lap3d_mod and qa4_sto3d_mod. */
#ifndef QUATAPPROX16_QA4_ARM_H
#define QUATAPPROX16_QA4_ARM_H
#include <stdint.h>

/* The DLP fit a(4,10) of a scalar density and the fits map(4,10,10) of the ten
 * unit densities, from the nodes sx(3,10) and md_poly. Nonzero for a zero or nonfinite pivot. */
int qa4_lap3ddlp_build_fit(const double *sx, const double *md_poly, const double *sigma, double *a);
int qa4_lap3ddlp_build_fit_map(const double *sx, const double *md_poly, double *map);
/* qa4_lap3d_mod's fits: qa4_lap3dslpn_build_fit_r64 for one density and
 * qa4_lap3d_build_fit_r64 for nc = 1 or 10. */
int qa4_lap3dslpn_build_fit(const double *sx, const double *md_poly, int32_t nc, const double *f, double *a);
int qa4_lap3d_build_fit(const double *sx, const double *snx, const double *sxbd, int32_t nc, const double *rhs, double *f);
/* qa4_lap3d_mod's order-4 DLP, SLP, SLPn, DLPn and DLPnn edge integrals from
 * linepot16's weights, for nc = 1 or 10 densities. moments, unless null, are
 * solidangle16's int t^k/R dt, k = 0:3, 4 x 3 x m, nm x 3 x m for the SLP, and
 * take the place of w1. The DLPn's and DLPnn's go on with int t^k/R^3 dt and the
 * DLPnn's with int t^k/R^5 dt, k = 0:5, for rfc < 4, 10 and 16 x 3 x m; troot,
 * correction and w1 then hold the pairs with rfc = 4 alone, edge by edge. The
 * DLPn without correction is the SLP's gradient, with moments 4 x 3 x m. */
int qa4_lap3ddlp_translate_edge_integrand(int64_t m, const double *tx, const double *sxbd, const double *dsxbd, int32_t nc,
                             const double *a, const int32_t *harmonic_index, const double *harmonic_value,
                             const int32_t *adjoint_first, const int32_t *adjoint_term, const double *adjoint_value,
                             const double *tgl, const double *w1, const double *omega, const double *moments, double *pot);
int qa4_lap3dslp_translate_edge_integrand(int64_t m, const double *tx, const double *sxbd, const double *dsxbd, int32_t nc,
                             const double *f, const double *tgl, const double *w1, const double *omega, int64_t nm,
                             const double *moments, double *pot);
int qa4_lap3dslpn_translate_edge_integrand(int64_t m, const double *tx, const double *sxbd, const double *dsxbd, int32_t nc,
                              const double *a, const int32_t *harmonic_index, const double *harmonic_value,
                              const int32_t *adjoint_first, const int32_t *adjoint_term, const double *adjoint_value,
                              const double *tgl, const double *w1, const double *omega, const double *moments, double *grad);
int qa4_lap3ddlpn_translate_edge_integrand(int64_t m, const double *tx, const double *sxbd, const double *dsxbd, int32_t nc,
                              const double *f, const double *tgl, const int64_t *rfc, const double *troot,
                              const double *correction, const double *w1, const double *omega, const double *moments, double *grad);
int qa4_lap3ddlpnn_translate_edge_integrand(int64_t m, const double *tx, const double *sxbd, const double *dsxbd, int32_t nc,
                               const double *f, const double *tgl, const int64_t *rfc, const double *troot,
                               const double *correction, const double *w1,
                               const double *omega, const double *moments, double *hess);
/* qa4_sto3d_mod's fit of one density and its edge integrals, also from moments:
 * 4 x 3 x m for the SLP, 10 for the DLP and SLPn, and for the DLPn 20, with
 * int t^k/R^3 dt and int t^k/R^5 dt, k = 0:7. */
int qa4_sto3d_build_fit(int32_t ikernel, const double *sx, const double *snx, const double *rts, const double *rps,
                        const double *sxbd, const double *dsxbd, const double *du, const double *dv, const double *edge_p, int32_t nc,
                        const double *f, double *c, double *e, double *v);
int qa4_sto3d_translate_edge_integrand(int32_t ikernel, int64_t m, const double *tx, const double *tnx, const double *sxbd, const double *dsxbd, int32_t nc,
                               const double *c, const double *e, const double *v, const double *tgl, const int64_t *rfc,
                               const double *troot, const double *correction, const double *w1,
                               const double *omega, const double *moments, double *u);
int qa4_sto3d_edge_translate(int32_t ikernel, int64_t m, const double *tx, const double *tnx, const double *sx, const double *snx,
                             const double *rts, const double *rps, const double *sxbd, const double *dsxbd, const double *du,
                             const double *dv, const double *edge_p, const double *tgl, const int64_t *rfc, const double *troot,
                             const double *correction, const double *w1, const double *omega, const double *moments, double *u);
#endif

/* What the order-4 Laplace and Stokes kernels share, FP64 NEON: the edges'
 * tables, harmonics, SSQ roots, harmonic fit and row of J. */
#ifndef QUATAPPROX16_QA4_KERNELS_H
#define QUATAPPROX16_QA4_KERNELS_H
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <string.h>

enum { EDGE_CHUNK = 64 };
static pthread_once_t edge_once_r64 = PTHREAD_ONCE_INIT;
static float64x2_t cubic_r64[4][2];         /* u^0:1 and u^2:3 of the cubic that is 1 at a GL4 node */
/* By powers of u, the polynomials of degree 7 whose value, k < 4, or slope is 1 at a GL4 node, all other values and
 * slopes there 0: they give the edge. */
static double hermite_r64[8][8];
/* The nodes +-u of the panels' GL rule, GL6 or for the Stokes DLPn GL8, and the
 * even and odd powers of the polynomial that is 1 at one of the positive ones and
 * 0 at the others, by powers. */
enum { NP_R64 = 6, NP_DLPN_R64 = 8, HALF_R64 = NP_DLPN_R64/2 };
typedef struct { double u[HALF_R64], even[HALF_R64][HALF_R64], odd[HALF_R64][HALF_R64]; } panel_rule_r64;
static panel_rule_r64 panel_gl6_r64, panel_gl8_r64;
#define FMAD(a, b, s) vfmaq_f64((a), (b), (s))
#define UNROLL _Pragma("clang loop unroll(full)")

/* Positive GL nodes and weights of an even order n, increasing. */
static inline void gauss_legendre(int n, double *x, double *w)
{
    for (int i = 0; i < n/2; ++i) {
        double z = cos(3.14159265358979323846*(i + 0.75)/(n + 0.5)), dp = 1;
        for (int it = 0; it < 60; ++it) {
            double p1 = 1, p2 = 0;
            for (int j = 0; j < n; ++j) {
                const double p3 = p2;
                p2 = p1;
                p1 = ((2*j + 1)*z*p2 - j*p3)/(j + 1);
            }
            dp = n*(z*p1 - p2)/(z*z - 1);
            const double step = p1/dp;
            z -= step;
            if (fabs(step) < 1e-16) break;
        }
        x[n/2 - 1 - i] = z;
        w[n/2 - 1 - i] = 2/((1 - z*z)*dp*dp);
    }
}

/* Solve a*x = b for m right-hand sides, row-major, by elimination with
 * partial pivoting; x replaces b. */
static inline void solve_small(int n, int m, double *a, double *b)
{
    for (int c = 0; c < n; ++c) {
        int p = c;
        for (int r = c + 1; r < n; ++r)
            if (fabs(a[r*n + c]) > fabs(a[p*n + c])) p = r;
        for (int k = 0; k < n; ++k) { const double t = a[c*n + k]; a[c*n + k] = a[p*n + k]; a[p*n + k] = t; }
        for (int k = 0; k < m; ++k) { const double t = b[c*m + k]; b[c*m + k] = b[p*m + k]; b[p*m + k] = t; }
        for (int r = 0; r < n; ++r) {
            if (r == c) continue;
            const double f = a[r*n + c]/a[c*n + c];
            for (int k = 0; k < n; ++k) a[r*n + k] -= f*a[c*n + k];
            for (int k = 0; k < m; ++k) b[r*m + k] -= f*b[c*m + k];
        }
    }
    for (int c = 0; c < n; ++c)
        for (int k = 0; k < m; ++k) b[c*m + k] /= a[c*n + c];
}

static inline void make_panel_rule_r64(int n, panel_rule_r64 *p)
{
    double unused[HALF_R64];
    const int half = n/2;
    gauss_legendre(n, p->u, unused);
    for (int l = 0; l < half; ++l) {
        double c[NP_DLPN_R64] = {1}, scale = 1; /* the product of t - t_i over the other nodes */
        int degree = 0;
        for (int i = 0; i < n; ++i) {
            const double t = i < half ? p->u[i] : -p->u[i - half];
            if (i == l) continue;
            for (int k = ++degree; k > 0; --k) c[k] = c[k - 1] - t*c[k];
            c[0] *= -t;
            scale *= p->u[l] - t;
        }
        for (int k = 0; k < half; ++k) { p->even[l][k] = c[2*k]/scale; p->odd[l][k] = c[2*k + 1]/scale; }
    }
}

static inline void make_edge_tables_r64(void)
{
    double x[2], w[2], t[4], vander[16], inverse[16] = {0};
    /* The GL4 nodes in increasing order. */
    gauss_legendre(4, x, w);
    t[0] = -x[1]; t[1] = -x[0]; t[2] = x[0]; t[3] = x[1];
    for (int k = 0; k < 4; ++k) {
        inverse[5*k] = 1; vander[4*k] = 1;
        for (int c = 1; c < 4; ++c) vander[4*k + c] = vander[4*k + c - 1]*t[k];
    }
    solve_small(4, 4, vander, inverse);
    for (int k = 0; k < 4; ++k) {
        double c4[4];
        for (int c = 0; c < 4; ++c) c4[c] = inverse[4*c + k];
        cubic_r64[k][0] = vld1q_f64(c4); cubic_r64[k][1] = vld1q_f64(c4 + 2);
        double *h = hermite_r64[k], *g = hermite_r64[4 + k];
        const double slope = c4[1] + t[k]*(2*c4[2] + t[k]*3*c4[3]);
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) { h[i + j] += c4[i]*c4[j]; g[i + j + 1] += c4[i]*c4[j]; }
        for (int i = 0; i < 8; ++i) { g[i] -= t[k]*h[i]; h[i] -= 2*slope*g[i]; }
    }
    make_panel_rule_r64(NP_R64, &panel_gl6_r64);
    make_panel_rule_r64(NP_DLPN_R64, &panel_gl8_r64);
}

/* The harmonic basis of degree up to 4: the even terms i+j <= 4, then the odd
 * ones i+j <= 3, of qa4_edges.c. */
enum { NEVEN = 15, NBASIS = 25, NFIELD_R64 = 5 };
#define TERMS(d) ((d)*((d) + 1)/2)              /* the first even term of degree d; the odd ones follow NEVEN */

static inline __attribute__((always_inline))
void harmonic_basis_r64(int degree, float64x2_t x, float64x2_t y, float64x2_t z, float64x2_t *h)
{
    const float64x2_t zz = vmulq_f64(z, z), xx = vmulq_f64(x, x), yy = vmulq_f64(y, y), xy = vmulq_f64(x, y), third = vdupq_n_f64(1.0/3);
    h[0] = vdupq_n_f64(1); h[1] = x; h[2] = y; h[15] = z;
    if (degree < 2) return;
    const float64x2_t a = vsubq_f64(xx, zz), b = vsubq_f64(yy, zz);
    h[3] = a; h[4] = xy; h[5] = b;
    h[16] = vmulq_f64(z, x); h[17] = vmulq_f64(z, y);
    if (degree < 3) return;
    const float64x2_t a3 = vfmsq_f64(xx, third, zz), b3 = vfmsq_f64(yy, third, zz);
    h[6] = vmulq_f64(x, vfmsq_n_f64(xx, zz, 3)); h[7] = vmulq_f64(y, a);
    h[8] = vmulq_f64(x, b); h[9] = vmulq_f64(y, vfmsq_n_f64(yy, zz, 3));
    h[18] = vmulq_f64(z, a3); h[19] = vmulq_f64(z, xy); h[20] = vmulq_f64(z, b3);
    if (degree < 4) return;
    const float64x2_t z4 = vmulq_f64(zz, zz), xy3 = vfmsq_n_f64(vdupq_n_f64(0), zz, 3);
    h[10] = FMAD(z4, xx, vfmsq_n_f64(xx, zz, 6)); h[11] = vmulq_f64(xy, vaddq_f64(xx, xy3));
    h[12] = FMAD(vfmsq_f64(vmulq_f64(xx, yy), zz, vaddq_f64(xx, yy)), third, z4);
    h[13] = vmulq_f64(xy, vaddq_f64(yy, xy3)); h[14] = FMAD(z4, yy, vfmsq_n_f64(yy, zz, 6));
    h[21] = vmulq_f64(h[16], a); h[22] = vmulq_f64(h[17], a3); h[23] = vmulq_f64(h[16], b3); h[24] = vmulq_f64(h[17], b);
}

/* The cubic in u through values at the 12 edge nodes, v[2*e:2*e+1] on edge e. */
static inline __attribute__((always_inline)) void edge_cubic_r64(const float64x2_t *v, int e, float64x2_t out[2])
{
    const float64x2_t lo = v[2*e], hi = v[2*e + 1];
    for (int k = 0; k < 2; ++k)
        out[k] = vfmaq_laneq_f64(vfmaq_laneq_f64(vfmaq_laneq_f64(vmulq_laneq_f64(cubic_r64[0][k], lo, 0), cubic_r64[1][k], lo, 1),
                                                 cubic_r64[2][k], hi, 0), cubic_r64[3][k], hi, 1);
}

/* The edges at the GL8 nodes, then at those of the panels' rule. */
enum { NQ_R64 = 8, NN_R64 = NQ_R64 + NP_DLPN_R64, NF_R64 = 7 };
typedef struct {
    double u[NN_R64][4];                /* powers of the nodes */
    double s[3][3][8];                  /* the edges by axis, of degree 7 in u */
    double rr[3][15];                   /* the square of s without its constant term */
    double x[3][NN_R64][3], tau[3][NN_R64][3], least[3][NN_R64];
    double f[3][NF_R64][4], fnode[3][NN_R64][NF_R64];   /* phi, grad phi and tau x grad phi */
} ssq_edges_r64;

/* linepot16's weights, roots and remainders of the targets, and the solid
 * angle. With one panel per edge the weights of 1/R^3 and 1/R^5 are those of
 * 1/R, whether an edge takes the swap or the Gauss rule.
 * moments, unless null, are solidangle16's int t^k/R du, k = 0:3, nm x 3 per
 * target. Then depth = 0 needs nothing else, and else they go on with
 * int t^k/R^3 du and for depth 2 int t^k/R^5 du, k = 0:5, or k = 0:7 for the
 * Stokes DLPn, for rfc < 4, while
 * troot, correction and w1 hold the pairs with rfc 4 alone: next[e] is the
 * place of edge e's next one. */
typedef struct {
    int depth;
    const int64_t *rfc;
    const double *troot, *correction, *w1, *omega;
    const double *moments;
    int nm;
    int64_t *next;
} ssq_weights_r64;

/* nf functions v by their values at the 12 nodes; panels is 0, 6 or 8. */
static inline void ssq_edges_at(const double *tgl, const double *sxbd, const double *dsxbd, int nf, const float64x2_t (*v)[6], int panels, ssq_edges_r64 *p)
{
    const int nodes = NQ_R64 + panels, half = panels/2;
    const double *up = panels == NP_DLPN_R64 ? panel_gl8_r64.u : panel_gl6_r64.u;
    for (int k = 0; k < nodes; ++k) {
        const double t = k < NQ_R64 ? tgl[k] : k < NQ_R64 + half ? up[k - NQ_R64] : -up[k - NQ_R64 - half];
        p->u[k][0] = 1; p->u[k][1] = t; p->u[k][2] = t*t; p->u[k][3] = p->u[k][2]*t;
    }
    memset(p->s, 0, sizeof p->s); memset(p->rr, 0, sizeof p->rr);
    for (int e = 0; e < 3; ++e) {
        float64x2_t a[2];
        for (int c = 0; c < 3; ++c) {
            double *q = p->s[e][c];
            for (int k = 0; k < 4; ++k)
                for (int i = 0; i < 8; ++i) q[i] += hermite_r64[k][i]*sxbd[3*(4*e + k) + c] + hermite_r64[4 + k][i]*dsxbd[3*(4*e + k) + c];
            for (int i = 1; i < 8; ++i) for (int k = 1; k < 8; ++k) p->rr[e][i + k] += q[i]*q[k];
        }
        for (int c = 0; c < nf; ++c) { edge_cubic_r64(v[c], e, a); memcpy(p->f[e][c], a, sizeof a); }
        for (int k = 0; k < nodes; ++k) {
            const double *u = p->u[k];
            double tt = 0;
            for (int c = 0; c < 3; ++c) {
                const double *q = p->s[e][c];
                double x = q[7], t = 0;
                for (int i = 6; i >= 0; --i) { t = t*u[1] + x; x = x*u[1] + q[i]; }
                p->x[e][k][c] = x; p->tau[e][k][c] = t;
                tt += p->tau[e][k][c]*p->tau[e][k][c];
            }
            p->least[e][k] = 1e-26*tt;  /* a target on the node counts as 1e-13 away */
            for (int c = 0; c < nf; ++c) {
                const double *q = p->f[e][c];
                p->fnode[e][k][c] = q[0] + u[1]*(q[1] + u[1]*(q[2] + u[1]*q[3]));
            }
        }
    }
}

typedef struct { float64x2_t re, im; } pair_c64;
#define INLINE static inline __attribute__((always_inline))
INLINE pair_c64 cadd(pair_c64 a, pair_c64 b) { return (pair_c64){vaddq_f64(a.re, b.re), vaddq_f64(a.im, b.im)}; }
INLINE pair_c64 csub(pair_c64 a, pair_c64 b) { return (pair_c64){vsubq_f64(a.re, b.re), vsubq_f64(a.im, b.im)}; }
INLINE pair_c64 cmul(pair_c64 a, pair_c64 b)
{
    return (pair_c64){vfmsq_f64(vmulq_f64(a.re, b.re), a.im, b.im), FMAD(vmulq_f64(a.re, b.im), a.im, b.re)};
}
INLINE pair_c64 cmla(pair_c64 s, pair_c64 a, pair_c64 b)
{
    return (pair_c64){vfmsq_f64(FMAD(s.re, a.re, b.re), a.im, b.im), FMAD(FMAD(s.im, a.re, b.im), a.im, b.re)};
}
INLINE pair_c64 cscale(pair_c64 a, float64x2_t s) { return (pair_c64){vmulq_f64(a.re, s), vmulq_f64(a.im, s)}; }
INLINE float64x2_t cmul_im(pair_c64 a, pair_c64 b) { return FMAD(vmulq_f64(a.re, b.im), a.im, b.re); }
INLINE void ccross(const pair_c64 a[3], const pair_c64 b[3], pair_c64 c[3])
{
    UNROLL for (int i = 0; i < 3; ++i) {
        const pair_c64 a1 = a[(i + 1)%3], a2 = a[(i + 2)%3], b1 = b[(i + 1)%3], b2 = b[(i + 2)%3];
        c[i].re = vfmaq_f64(vfmsq_f64(vfmsq_f64(vmulq_f64(a1.re, b2.re), a1.im, b2.im), a2.re, b1.re), a2.im, b1.im);
        c[i].im = vfmsq_f64(vfmsq_f64(FMAD(vmulq_f64(a1.re, b2.im), a1.im, b2.re), a2.re, b1.im), a2.im, b1.re);
    }
}
INLINE pair_c64 cdot(const pair_c64 a[3], const pair_c64 b[3])
{
    pair_c64 s = cmul(a[0], b[0]);
    UNROLL for (int i = 1; i < 3; ++i) {
        s.re = vfmsq_f64(FMAD(s.re, a[i].re, b[i].re), a[i].im, b[i].im);
        s.im = FMAD(FMAD(s.im, a[i].re, b[i].im), a[i].im, b[i].re);
    }
    return s;
}
/* the principal square root */
INLINE pair_c64 csqrt2(pair_c64 h)
{
    const float64x2_t size = vsqrtq_f64(FMAD(vmulq_f64(h.re, h.re), h.im, h.im));
    const float64x2_t u = vsqrtq_f64(vmulq_n_f64(vaddq_f64(size, vabsq_f64(h.re)), 0.5)), v = vdivq_f64(vmulq_n_f64(vabsq_f64(h.im), 0.5), u);
    const uint64x2_t left = vcltzq_f64(h.re);
    return (pair_c64){vbslq_f64(left, v, u), vbslq_f64(vdupq_n_u64(1ull << 63), h.im, vbslq_f64(left, u, v))};
}

/* The edge at a root pair z: r, t = dr/du, s2 = dt/du, h = R^2/((u-z)(u-conj z)), hp = dh/du and g = 1/(beta h^(3/2));
 * u = z, z^2 and z^3, du their slopes from z^2 on. */
typedef struct { pair_c64 z, u[3], du[2], r[3], t[3], s2[3], h, hp, g; float64x2_t ib; } ssq_root_r64;

/* a cubic with real coefficients at the root, and its slope */
INLINE pair_c64 cubic_at(const double *q, const ssq_root_r64 *o)
{
    const float64x2_t a = vld1q_f64(q), b = vld1q_f64(q + 2);
    return (pair_c64){vfmaq_laneq_f64(vfmaq_laneq_f64(vfmaq_laneq_f64(vdupq_laneq_f64(a, 0), o->u[0].re, a, 1), o->u[1].re, b, 0), o->u[2].re, b, 1),
                      vfmaq_laneq_f64(vfmaq_laneq_f64(vmulq_laneq_f64(o->u[0].im, a, 1), o->u[1].im, b, 0), o->u[2].im, b, 1)};
}
INLINE pair_c64 cubic_slope_at(const double *q, const ssq_root_r64 *o)
{
    const float64x2_t b = vld1q_f64(q + 2);
    return (pair_c64){vfmaq_laneq_f64(vfmaq_laneq_f64(vdupq_n_f64(q[1]), o->du[0].re, b, 0), o->du[1].re, b, 1),
                      vfmaq_laneq_f64(vmulq_laneq_f64(o->du[0].im, b, 0), o->du[1].im, b, 1)};
}

/* The remainders of a root pair take three passes over the list of an edge,
 * so that the square roots and divisions of many pairs overlap. */
INLINE void ssq_root_at(const ssq_edges_r64 *p, int e, const int *id, const int64_t *at, const double *tx, const ssq_weights_r64 *w, ssq_root_r64 *o)
{
    const int a = id[0], b = id[1];
    const double *za = w->troot + 2*at[0], *zb = w->troot + 2*at[1];
    const pair_c64 z = {{za[0], zb[0]}, {za[1], zb[1]}};
    const float64x2_t none = vdupq_n_f64(0), a2 = vmulq_n_f64(z.re, 2), zz = FMAD(vmulq_f64(z.re, z.re), z.im, z.im);
    pair_c64 r[3];
    float64x2_t r0[3];
    o->u[0] = z; o->u[1] = cmul(z, z); o->u[2] = cmul(o->u[1], z);
    o->du[0] = cadd(z, z); o->du[1] = cscale(o->u[1], vdupq_n_f64(3));
    UNROLL for (int i = 0; i < 3; ++i) {
        const double *s = p->s[e][i];
        const float64x2_t x = {tx[3*a + i], tx[3*b + i]};
        pair_c64 v = {vdupq_n_f64(s[7]), none}, t = {none, none}, s2 = t;
        UNROLL for (int n = 6; n >= 0; --n) {
            s2 = cmla(t, s2, z); t = cmla(v, t, z);
            v = cmla((pair_c64){vdupq_n_f64(s[n]), none}, v, z);
        }
        r0[i] = vsubq_f64(vdupq_n_f64(s[0]), x);
        r[i] = (pair_c64){vsubq_f64(v.re, x), v.im};
        o->t[i] = t; o->s2[i] = cadd(s2, s2);
    }
    /* Restore r(z).r(z) = 0. */
    float64x2_t xy = vmulq_f64(r[0].re, r[0].im), yy = vmulq_f64(r[0].im, r[0].im), xx = vdupq_n_f64(0);
    UNROLL for (int i = 1; i < 3; ++i) { xy = FMAD(xy, r[i].re, r[i].im); yy = FMAD(yy, r[i].im, r[i].im); }
    const float64x2_t along = vdivq_f64(xy, yy);
    UNROLL for (int i = 0; i < 3; ++i) { r[i].re = vfmsq_f64(r[i].re, along, r[i].im); xx = FMAD(xx, r[i].re, r[i].re); }
    const float64x2_t scale = vsqrtq_f64(vdivq_f64(yy, vmaxq_f64(xx, vmulq_n_f64(yy, 1e-32)))), ib = vdivq_f64(vdupq_n_f64(1), z.im);
    UNROLL for (int i = 0; i < 3; ++i) r[i].re = vmulq_f64(r[i].re, scale);
    /* h and hp from the quotient of the polynomials, by powers from the highest on. r.t/(i beta) is the same h, but in
     * line with an edge beta is 1e-15 and it divides rounding. */
    float64x2_t q1 = none, q2 = none;
    pair_c64 h = {none, none}, hp = h;
    UNROLL for (int n = 12; n >= 0; --n) {
        float64x2_t q = FMAD(vfmsq_f64(vdupq_n_f64(p->rr[e][n + 2]), zz, q2), a2, q1);
        if (n < 6) UNROLL for (int i = 0; i < 3; ++i) q = vfmaq_n_f64(q, r0[i], 2*p->s[e][i][n + 2]);
        q2 = q1; q1 = q;
        hp = cmla(h, hp, z); h = cmla((pair_c64){q, none}, h, z);
    }
    o->z = z; o->ib = ib; o->h = h; o->hp = hp;
    UNROLL for (int i = 0; i < 3; ++i) o->r[i] = r[i];
}

INLINE void ssq_root_power(ssq_root_r64 *o)
{
    const pair_c64 h3 = cmul(o->h, csqrt2(o->h));
    const float64x2_t size = vdivq_f64(o->ib, FMAD(vmulq_f64(h3.re, h3.re), h3.im, h3.im));
    o->g = (pair_c64){vmulq_f64(h3.re, size), vnegq_f64(vmulq_f64(h3.im, size))};
}

/* The K5 remainder 3/2 int F/R^5 du of F at the root is Im(k0 F(z) + k1 F'(z));
 * c3 and c5 are linepot16's remainders. */
INLINE void ssq_fifth_r64(const ssq_root_r64 *o, pair_c64 c3, pair_c64 c5, pair_c64 *k0, pair_c64 *k1)
{
    const pair_c64 h = o->h;
    const float64x2_t ib = o->ib, half = vmulq_n_f64(ib, 0.5), hh = vdivq_f64(vdupq_n_f64(1.5), FMAD(vmulq_f64(h.re, h.re), h.im, h.im));
    const pair_c64 eta = {vmulq_f64(c3.im, half), vnegq_f64(vmulq_f64(c3.re, half))}, over_h = {vmulq_f64(h.re, hh), vnegq_f64(vmulq_f64(h.im, hh))};
    const pair_c64 g5 = cmul(o->g, over_h);                                 /* 3/2/(beta h^(5/2)) */
    pair_c64 k = csub(c5, cscale(cmul(cmul(eta, o->hp), over_h), vdupq_n_f64(5.0/3)));
    k.re = vfmsq_f64(k.re, eta.im, ib);
    *k0 = cmul(k, g5);
    *k1 = cmul(eta, g5);
}

/* The weights of the targets from j on. */
INLINE ssq_weights_r64 ssq_weights_from(const ssq_weights_r64 *w, int64_t j)
{
    ssq_weights_r64 v = *w;
    v.omega += j;
    if (w->depth) v.rfc += 3*j;
    if (w->moments) { v.moments += 3*w->nm*j; return v; }
    v.w1 += 3*NQ_R64*j;
    if (w->depth) { v.troot += 6*j; v.correction += 6*w->depth*j; }
    return v;
}

/* Targets of one edge and the places of their weights and roots, an even
 * number: the last target may stand twice. */
typedef struct { int n, id[EDGE_CHUNK + 2]; int64_t at[EDGE_CHUNK + 2]; } ssq_list_r64;

INLINE void ssq_list_add(ssq_list_r64 *l, int j, int64_t at, int take) { l->id[l->n] = j; l->at[l->n] = at; l->n += take; }
INLINE void ssq_list_end(ssq_list_r64 *l) { if (l->n & 1) { l->id[l->n] = l->id[l->n - 1]; l->at[l->n] = l->at[l->n - 1]; ++l->n; } }

/* The pairs of edge e and n targets with moments: those with rfc 4, those on
 * panels, and those with a remainder. */
static inline void ssq_lists(const ssq_weights_r64 *w, int e, int n, ssq_list_r64 *swap, ssq_list_r64 *panel, ssq_list_r64 *root)
{
    const int64_t first = w->next[e];
    int near = 0, far = 0, nonreal = 0;
    for (int j = 0; j < n; ++j) {
        const int64_t at = first + near;
        const int is_near = (int)(w->rfc[3*j + e] >> 2);
        swap->id[near] = root->id[nonreal] = panel->id[far] = j;
        swap->at[near] = root->at[nonreal] = at;
        nonreal += is_near & (w->troot[2*at + 1] != 0);
        near += is_near; far += 1 - is_near;
    }
    w->next[e] = first + near;
    swap->n = near; panel->n = far; root->n = nonreal;
    ssq_list_end(swap); ssq_list_end(panel); ssq_list_end(root);
}

/* The first pair with rfc 4 of every edge. */
static inline void ssq_first(const int64_t *rfc, int64_t m, int64_t next[3])
{
    int64_t count[3] = {0};
    for (int64_t j = 0; j < m; ++j) for (int e = 0; e < 3; ++e) count[e] += rfc[3*j + e] >> 2;
    next[0] = 0; next[1] = count[0]; next[2] = count[0] + count[1];
}

/* The weights at the np = 6 or 8 nodes of the panels' rule of two targets with
 * the integrals a and b of t^k, k < np: they integrate a polynomial of degree
 * np-1 alike. */
INLINE void ssq_panel_weights(const int np, const double *a, const double *b, float64x2_t *w)
{
    const int H = np/2;
    const panel_rule_r64 *p = np == NP_DLPN_R64 ? &panel_gl8_r64 : &panel_gl6_r64;
    float64x2_t m[NP_DLPN_R64];
    UNROLL for (int k = 0; k < np; k += 2) {
        const float64x2_t x = vld1q_f64(a + k), y = vld1q_f64(b + k);
        m[k] = vzip1q_f64(x, y); m[k + 1] = vzip2q_f64(x, y);
    }
    UNROLL for (int l = 0; l < H; ++l) {
        float64x2_t even = vmulq_n_f64(m[0], p->even[l][0]), odd = vmulq_n_f64(m[1], p->odd[l][0]);
        UNROLL for (int k = 1; k < H; ++k) { even = vfmaq_n_f64(even, m[2*k], p->even[l][k]); odd = vfmaq_n_f64(odd, m[2*k + 1], p->odd[l][k]); }
        w[l] = vaddq_f64(even, odd); w[l + H] = vsubq_f64(even, odd);
    }
}

/* The weights of two targets at the GL8 nodes. */
INLINE void ssq_node_weights(const double *a, const double *b, float64x2_t w[NQ_R64])
{
    UNROLL for (int k = 0; k < NQ_R64; k += 2) { const float64x2_t x = vld1q_f64(a + k), y = vld1q_f64(b + k); w[k] = vzip1q_f64(x, y); w[k + 1] = vzip2q_f64(x, y); }
}

/* high(k,:) += sum(k) at the targets a and b, or a alone for b = a. */
INLINE void ssq_add(const int ns, double (*high)[EDGE_CHUNK + 4], int a, int b, const float64x2_t *sum)
{
    if (b == a + 1) { UNROLL for (int k = 0; k < ns; ++k) vst1q_f64(high[k] + a, vaddq_f64(vld1q_f64(high[k] + a), sum[k])); return; }
    UNROLL for (int k = 0; k < ns; ++k) {
        high[k][a] += vgetq_lane_f64(sum[k], 0);
        if (b != a) high[k][b] += vgetq_lane_f64(sum[k], 1);
    }
}

/* int u^k/R du of n targets by edge from their moments, and the solid angle. */
INLINE void ssq_first_moments(int n, const ssq_weights_r64 *w, double (*m)[EDGE_CHUNK + 4])
{
    for (int j = 0; j < n; j += 2) {
        const int j1 = j + 1 < n ? j + 1 : j;
        UNROLL for (int e = 0; e < 3; ++e) {
            const double *a = w->moments + w->nm*(3*j + e), *b = w->moments + w->nm*(3*j1 + e);
            UNROLL for (int k = 0; k < 4; k += 2) {
                const float64x2_t x = vld1q_f64(a + k), y = vld1q_f64(b + k);
                vst1q_f64(m[4*e + k] + j, vzip1q_f64(x, y));
                vst1q_f64(m[4*e + k + 1] + j, vzip2q_f64(x, y));
            }
        }
        vst1q_f64(m[12] + j, vld1q_lane_f64(w->omega + j1, vld1q_dup_f64(w->omega + j), 1));
    }
}

/* The derivatives of f(25) in x, y, z. */
static inline void harmonic_gradient_r64(const double *f, double df[3][NBASIS])
{
    memset(df, 0, 3*sizeof *df);
    for (int d = 0; d < 4; ++d)
        for (int j = 0; j <= d; ++j) {
            const int i = d - j, at = TERMS(d) + j, up = TERMS(d + 1) + j, up2 = TERMS(d + 2) + j;
            df[0][at] = (i + 1)*f[up];
            df[1][at] = (j + 1)*f[up + 1];
            df[2][at] = f[NEVEN + at];
            if (d == 3) continue;
            df[0][NEVEN + at] = (i + 1)*f[NEVEN + up];
            df[1][NEVEN + at] = (j + 1)*f[NEVEN + up + 1];
            df[2][NEVEN + at] = -(i + 2)*(i + 1)*f[up2] - (j + 2)*(j + 1)*f[up2 + 2];
        }
}

/* The edges with the basis at their 12 nodes. */
typedef struct { float64x2_t s[6][3], tau[6][3], h[6][NBASIS]; } edge_basis_r64;

static inline void edge_basis_at(const double *sxbd, const double *dsxbd, edge_basis_r64 *b)
{
    for (int i = 0; i < 6; ++i) {
        const float64x2x3_t s = vld3q_f64(sxbd + 6*i), t = vld3q_f64(dsxbd + 6*i);
        for (int c = 0; c < 3; ++c) { b->s[i][c] = s.val[c]; b->tau[i][c] = t.val[c]; }
        harmonic_basis_r64(4, s.val[0], s.val[1], s.val[2], b->h[i]);
    }
}

static inline __attribute__((always_inline)) float64x2_t harmonic_value_r64(int degree, const double *f, const float64x2_t *h)
{
    float64x2_t v = vmulq_n_f64(h[0], f[0]), w = vmulq_n_f64(h[NEVEN], f[NEVEN]);
    UNROLL for (int k = 1; k < TERMS(degree + 1); ++k) v = vfmaq_n_f64(v, h[k], f[k]);
    UNROLL for (int k = 1; k < TERMS(degree); ++k) w = vfmaq_n_f64(w, h[NEVEN + k], f[NEVEN + k]);
    return vaddq_f64(v, w);
}

/* qa4_lap3d_build_fit_r64: the harmonic f(25,nc) with given values and
 * derivatives along snx at the nodes sx(3,10), and values at the edge nodes
 * 1:4 and 12, rhs(25,nc) in that order. Elimination four columns at a time,
 * in a fixed order or, where that one would lose digits, with partial
 * pivoting. Returns k > 0 for a zero or nonfinite pivot k. */
enum { FIT_PAIRS = 25 };                /* a row of the matrix and up to 25 right-hand sides */

/* row -= the four pivot rows u times l, pairs from lo to hi. */
static inline __attribute__((always_inline))
void fit_update_r64(float64x2_t *row, float64x2_t (*const u[4]), const double l[4], int lo, int hi)
{
    const float64x2_t l0 = vld1q_f64(l), l1 = vld1q_f64(l + 2);
    for (int j = lo; j < hi; ++j)
        row[j] = vfmsq_laneq_f64(vfmsq_laneq_f64(vfmsq_laneq_f64(vfmsq_laneq_f64(row[j], u[0][j], l0, 0), u[1][j], l0, 1),
                                                 u[2][j], l1, 0), u[3][j], l1, 1);
}

static inline __attribute__((always_inline))
int harmonic_solve_r64(int nc, float64x2_t (*A)[FIT_PAIRS], double *f)
{
    enum { N = NBASIS };
    const int np = (N + nc + 1)/2;
    float64x2_t *row[N];
#define AT(r, c) ((double *)row[r])[c]
    for (int i = 0; i < N; ++i) row[i] = A[i];
    for (int k0 = 0; k0 < N; k0 += 4) {
        const int k1 = k0 + 4 < N ? k0 + 4 : N;
        /* the panel: each column updated just before its pivot search */
        for (int k = k0; k < k1; ++k) {
            double best = 0;
            int pivot = k;
            for (int i = k0; i < N; ++i) {
                double v = AT(i, k);
                const int last = i < k ? i : k;
                for (int c = k0; c < last; ++c) v -= AT(i, c)*AT(c, k);
                AT(i, k) = v;
                if (i >= k && fabs(v) > best) { best = fabs(v); pivot = i; }
            }
            if (!(best > 0) || !(best < INFINITY)) return k + 1;
            float64x2_t *t = row[k]; row[k] = row[pivot]; row[pivot] = t;
            const double r = 1/AT(k, k);
            for (int i = k + 1; i < N; ++i) AT(i, k) *= r;
        }
        if (k1 == N) break;
        const int lo = k1/2;
        for (int i = k0 + 1; i < k1; ++i)
            for (int c = k0; c < i; ++c)
                for (int j = lo; j < np; ++j) row[i][j] = vfmsq_n_f64(row[i][j], row[c][j], AT(i, c));
        float64x2_t *const u[4] = {row[k0], row[k0 + 1], row[k0 + 2], row[k0 + 3]};
        for (int i = k1; i < N; ++i) fit_update_r64(row[i], u, &AT(i, k0), lo, np);
    }
    /* The right-hand sides start at column N, an odd one. */
    for (int k = N - 1; k >= 0; --k) {
        const double r = 1/AT(k, k);
        double x[N];
        for (int c = 0; c < nc; ++c) x[c] = AT(k, N + c)*r;
        for (int c = 0; c < nc; ++c) f[N*c + k] = x[c];
        for (int i = 0; i < k; ++i) {
            const double l = AT(i, k);
            for (int c = 0; c < nc; ++c) AT(i, N + c) -= l*x[c];
        }
    }
#undef AT
    return 0;
}


/* An elimination order that suits patches from flat to strongly bent, with
 * aspect ratios up to 5: the row of each pivot. The even terms take the
 * value rows and the odd ones the slope rows, since on a flat patch the
 * even terms have no slope. The largest multiplier stays below 100 on spheres
 * and below FIT_GROWTH on all but a few percent of stretched and bent
 * patches, which then take the pivoted elimination. */
static const int fit_row[NBASIS] = {3, 23, 0, 20, 1, 7, 5, 4, 24, 21, 22, 6, 8, 9, 2, 16, 19, 12, 10, 18, 14, 13, 11, 17, 15};
enum { FIT_GROWTH = 1024 };

/* rows a and b less the four pivot rows u times l */
static inline __attribute__((always_inline))
void fit_update2_r64(float64x2_t *a, float64x2_t *b, const float64x2_t (*u)[FIT_PAIRS], const float64x2_t l[2][2], int lo, int hi)
{
    UNROLL for (int j = lo; j < hi; ++j) {
        const float64x2_t u0 = u[0][j], u1 = u[1][j], u2 = u[2][j], u3 = u[3][j];
        a[j] = vfmsq_laneq_f64(vfmsq_laneq_f64(vfmsq_laneq_f64(vfmsq_laneq_f64(a[j], u0, l[0][0], 0), u1, l[0][0], 1), u2, l[0][1], 0), u3, l[0][1], 1);
        b[j] = vfmsq_laneq_f64(vfmsq_laneq_f64(vfmsq_laneq_f64(vfmsq_laneq_f64(b[j], u0, l[1][0], 0), u1, l[1][0], 1), u2, l[1][1], 0), u3, l[1][1], 1);
    }
}

/* The pivot block at k0: its rows eliminated, and the inverse R of its upper
 * triangle. */
#define AT(r, c) ((double *)A[r])[c]
static inline __attribute__((always_inline))
void fit_pivot_r64(const int k0, const int np, float64x2_t (*A)[FIT_PAIRS], double (*R)[4], float64x2_t *grow)
{
    const int lo = k0/2 + 2;
    double d[4];
    UNROLL for (int k = 0; k < 4; ++k) {
        d[k] = 1/AT(k0 + k, k0 + k);
        UNROLL for (int i = k + 1; i < 4; ++i) {
            const double l = AT(k0 + i, k0 + k)*d[k];
            *grow = vmaxq_f64(*grow, vdupq_n_f64(fabs(l)));
            UNROLL for (int c = k + 1; c < 4; ++c) AT(k0 + i, k0 + c) -= l*AT(k0 + k, k0 + c);
            UNROLL for (int j = lo; j < np; ++j) A[k0 + i][j] = vfmsq_n_f64(A[k0 + i][j], A[k0 + k][j], l);
        }
    }
    UNROLL for (int k = 0; k < 4; ++k) {
        UNROLL for (int c = 0; c < k; ++c) R[k][c] = 0;
        R[k][k] = d[k];
    }
    UNROLL for (int c = 1; c < 4; ++c)
        UNROLL for (int k = c - 1; k >= 0; --k) {
            double t = 0;
            UNROLL for (int i = k + 1; i <= c; ++i) t -= AT(k0 + k, k0 + i)*R[i][c];
            R[k][c] = t*d[k];
        }
}

/* The rows i0 to i1-1, and row i1 for an odd number, less the pivot rows from k0 on. */
static inline __attribute__((always_inline))
void fit_rows_r64(const int k0, const int np, int i0, int i1, float64x2_t (*A)[FIT_PAIRS], const double (*R)[4], float64x2_t *grow)
{
    const float64x2_t r[4][2] = {{vld1q_f64(R[0]), vld1q_f64(R[0] + 2)}, {vld1q_f64(R[1]), vld1q_f64(R[1] + 2)},
                                 {vld1q_f64(R[2]), vld1q_f64(R[2] + 2)}, {vld1q_f64(R[3]), vld1q_f64(R[3] + 2)}};
    for (int i = i0; i < i1; i += 2) {
        float64x2_t l[2][2];
        UNROLL for (int h = 0; h < 2; ++h) {
            const float64x2_t a = A[i + h][k0/2], b = A[i + h][k0/2 + 1];
            l[h][0] = vfmaq_laneq_f64(vmulq_laneq_f64(r[0][0], a, 0), r[1][0], a, 1);
            l[h][1] = vfmaq_laneq_f64(vfmaq_laneq_f64(vfmaq_laneq_f64(vmulq_laneq_f64(r[0][1], a, 0), r[1][1], a, 1), r[2][1], b, 0), r[3][1], b, 1);
            *grow = vmaxq_f64(*grow, vmaxq_f64(vabsq_f64(l[h][0]), vabsq_f64(l[h][1])));
        }
        fit_update2_r64(A[i], A[i + 1], (const float64x2_t (*)[FIT_PAIRS])A + k0, l, k0/2 + 2, np);
    }
}

/* Elimination in the order of the rows, the right-hand sides from column rc
 * on, 25 for an odd number of them; nonzero when a multiplier passes
 * FIT_GROWTH. Each pivot block is taken as soon as its own rows are updated,
 * so that its chain of divisions runs beside the update of the rows below. */
static inline __attribute__((always_inline))
int harmonic_solve_fixed_r64(int nc, float64x2_t (*A)[FIT_PAIRS], double *f)
{
    enum { N = NBASIS };
    const int rc = nc & 1 ? N : N + 1, np = (rc + nc)/2;
    double inv[N/4][4][4];              /* inverses of the pivot blocks' upper triangles */
    float64x2_t grow = vdupq_n_f64(0);
    fit_pivot_r64(0, np, A, inv[0], &grow);
    UNROLL for (int k0 = 0; k0 + 4 < N; k0 += 4) {
        const double (*R)[4] = inv[k0/4];
        const int next = k0 + 8 < N;    /* another pivot block follows */
        if (next) {
            fit_rows_r64(k0, np, k0 + 4, k0 + 8, A, R, &grow);
            fit_pivot_r64(k0 + 4, np, A, inv[k0/4 + 1], &grow);
        }
        fit_rows_r64(k0, np, next ? k0 + 8 : k0 + 4, N, A, R, &grow);
    }
    if (!(vmaxvq_f64(grow) < FIT_GROWTH)) return 1;
    /* Back substitution, x(26,:) = -1 for the right-hand side in the rows. */
    const double last = 1/AT(N - 1, N - 1);
    if (nc > 1) {
        /* All columns together, four pairs at a time. A pair that holds
         * column 24 carries it along unused. */
        const int first = rc/2;
        for (int p0 = first; p0 < np; p0 += 4) {
            const int w = np - p0 < 4 ? np - p0 : 4;
            float64x2_t x[N][4];
            for (int p = 0; p < w; ++p) x[N - 1][p] = vmulq_n_f64(A[N - 1][p0 + p], last);
            for (int k0 = N - 5; k0 >= 0; k0 -= 4) {
                float64x2_t t[4][4];
                const double (*R)[4] = inv[k0/4];
#define BACK(w) do {                                                                                                  \
                UNROLL for (int r = 0; r < 4; ++r)                                                                    \
                    UNROLL for (int p = 0; p < (w); ++p) t[r][p] = vfmsq_n_f64(A[k0 + r][p0 + p], x[N - 1][p], AT(k0 + r, N - 1)); \
                for (int j = k0 + 4; j < N - 1; j += 2)                                                               \
                    UNROLL for (int r = 0; r < 4; ++r) {                                                              \
                        const float64x2_t a = A[k0 + r][j/2];                                                         \
                        UNROLL for (int p = 0; p < (w); ++p)                                                          \
                            t[r][p] = vfmsq_laneq_f64(vfmsq_laneq_f64(t[r][p], x[j][p], a, 0), x[j + 1][p], a, 1);    \
                    }                                                                                                 \
                UNROLL for (int p = 0; p < (w); ++p)                                                                  \
                    UNROLL for (int r = 0; r < 4; ++r) {                                                              \
                        float64x2_t v = vmulq_n_f64(t[r][p], R[r][r]);                                                \
                        UNROLL for (int i = r + 1; i < 4; ++i) v = vfmaq_n_f64(v, t[i][p], R[r][i]);                  \
                        x[k0 + r][p] = v;                                                                             \
                    }                                                                                                 \
            } while (0)
                if (w == 4) BACK(4); else if (w == 2) BACK(2); else BACK(w);
#undef BACK
            }
            for (int p = 0; p < w; ++p) {
                const int c = 2*(p0 + p) - rc;          /* the columns c and c+1 */
                for (int k = 0; k + 1 < N; k += 2) {
                    if (c >= 0) vst1q_f64(f + N*c + k, vzip1q_f64(x[k][p], x[k + 1][p]));
                    if (c + 1 < nc) vst1q_f64(f + N*(c + 1) + k, vzip2q_f64(x[k][p], x[k + 1][p]));
                }
                if (c >= 0) f[N*c + N - 1] = vgetq_lane_f64(x[N - 1][p], 0);
                if (c + 1 < nc) f[N*(c + 1) + N - 1] = vgetq_lane_f64(x[N - 1][p], 1);
            }
        }
        return 0;
    }
    for (int c = 0; c < nc; ++c) {
        double x[N + 1] __attribute__((aligned(16)));
        const int col = rc + c;
        x[N - 1] = AT(N - 1, col)*last;
        x[N] = -1;
        UNROLL for (int k0 = N - 5; k0 >= 0; k0 -= 4) {
            float64x2_t s[4][2];
            const int lo = k0/2 + 2, hi = N/2;
            UNROLL for (int r = 0; r < 4; ++r) {
                s[r][0] = vmulq_f64(A[k0 + r][hi], vld1q_f64(x + N - 1));
                s[r][1] = vdupq_n_f64(0);
            }
            UNROLL for (int j = lo; j < hi; ++j) {
                const float64x2_t v = vld1q_f64(x + 2*j);
                UNROLL for (int r = 0; r < 4; ++r) s[r][j & 1] = FMAD(s[r][j & 1], A[k0 + r][j], v);
            }
            const float64x2_t t0 = vpaddq_f64(vaddq_f64(s[0][0], s[0][1]), vaddq_f64(s[1][0], s[1][1]));
            const float64x2_t t1 = vpaddq_f64(vaddq_f64(s[2][0], s[2][1]), vaddq_f64(s[3][0], s[3][1]));
            const double t[4] = {-vgetq_lane_f64(t0, 0), -vgetq_lane_f64(t0, 1), -vgetq_lane_f64(t1, 0), -vgetq_lane_f64(t1, 1)};
            const double (*R)[4] = inv[k0/4];
            x[k0] = R[0][0]*t[0] + R[0][1]*t[1] + (R[0][2]*t[2] + R[0][3]*t[3]);
            x[k0 + 1] = R[1][1]*t[1] + R[1][2]*t[2] + R[1][3]*t[3];
            x[k0 + 2] = R[2][2]*t[2] + R[2][3]*t[3];
            x[k0 + 3] = R[3][3]*t[3];
        }
        memcpy(f + N*c, x, N*sizeof *f);
    }
#undef AT
    return 0;
}

/* The matrix, equation i in row at[i]. */
static inline __attribute__((always_inline))
void harmonic_matrix_r64(const double *sx, const double *snx, const double *sxbd, const int *at, float64x2_t (*A)[FIT_PAIRS])
{
    enum { NS = 10, N = NBASIS };
    static const int edge[6] = {0, 1, 2, 3, 11, 11};
    double x[6*3];
    for (int i = 0; i < 6; ++i) memcpy(x + 3*i, sxbd + 3*edge[i], 3*sizeof *x);
    for (int q = 0; q < 8; ++q) {
        float64x2_t h[N + 1], g[N + 1];
        const float64x2x3_t s = vld3q_f64(q < 5 ? sx + 6*q : x + 6*(q - 5));
        harmonic_basis_r64(4, s.val[0], s.val[1], s.val[2], h);
        h[N] = vdupq_n_f64(0);
        const int r = q < 5 ? 2*q : 2*q + 10;
        float64x2_t *a0 = A[at[r]], *a1 = A[r + 1 < N ? at[r + 1] : N];
        UNROLL for (int k = 0; k < N; k += 2) { a0[k/2] = vzip1q_f64(h[k], h[k + 1]); a1[k/2] = vzip2q_f64(h[k], h[k + 1]); }
        if (q >= 5) continue;
        const float64x2x3_t v = vld3q_f64(snx + 6*q);
        const float64x2_t a = v.val[0], b = v.val[1], c = v.val[2];
        /* the derivatives along snx, from the values */
        g[0] = g[N] = vdupq_n_f64(0);
        g[NEVEN] = c;
        UNROLL for (int d = 1; d <= 4; ++d)
            UNROLL for (int j = 0; j <= d; ++j) {
                const int i = d - j;
                float64x2_t e = vdupq_n_f64(0), o = e, l = e;
                if (i) { e = vmulq_n_f64(vmulq_f64(a, h[TERMS(d - 1) + j]), i); }
                if (j) e = vfmaq_n_f64(e, vmulq_f64(b, h[TERMS(d - 1) + j - 1]), j);
                if (i > 1) l = vmulq_n_f64(h[NEVEN + TERMS(d - 2) + j], i*(i - 1));
                if (j > 1) l = vfmaq_n_f64(l, h[NEVEN + TERMS(d - 2) + j - 2], j*(j - 1));
                g[TERMS(d) + j] = vfmsq_f64(e, c, l);
                if (d == 4) continue;
                o = vmulq_f64(c, h[TERMS(d) + j]);
                if (i) o = vfmaq_n_f64(o, vmulq_f64(a, h[NEVEN + TERMS(d - 1) + j]), i);
                if (j) o = vfmaq_n_f64(o, vmulq_f64(b, h[NEVEN + TERMS(d - 1) + j - 1]), j);
                g[NEVEN + TERMS(d) + j] = o;
            }
        a0 = A[at[NS + r]]; a1 = A[at[NS + r + 1]];
        UNROLL for (int k = 0; k < N; k += 2) { a0[k/2] = vzip1q_f64(g[k], g[k + 1]); a1[k/2] = vzip2q_f64(g[k], g[k + 1]); }
    }
}

/* The fit in the fixed order, else with partial pivoting. */
INLINE int harmonic_fit_r64(const int nc, const double *sx, const double *snx, const double *sxbd, const double *rhs, double *f)
{
    enum { N = NBASIS };
    float64x2_t A[N + 1][FIT_PAIRS];
    int at[N];
    for (int i = 0; i < N; ++i) at[fit_row[i]] = i;
    harmonic_matrix_r64(sx, snx, sxbd, at, A);
    for (int i = 0; i < N; ++i)
        for (int c = 0; c < nc; ++c) ((double *)A[at[i]])[(nc & 1 ? N : N + 1) + c] = rhs[N*c + i];
    if (!harmonic_solve_fixed_r64(nc, A, f)) return 0;
    for (int i = 0; i < N; ++i) at[i] = i;
    harmonic_matrix_r64(sx, snx, sxbd, at, A);
    for (int i = 0; i < N; ++i)
        for (int c = 0; c < nc; ++c) ((double *)A[i])[N + c] = rhs[N*c + i];
    return harmonic_solve_r64(nc, A, f);
}

/* The weights of 1/R at the 12 edge nodes from the moments m(12). */
INLINE void node_weights_r64(const float64x2_t *m, float64x2_t *w)
{
    UNROLL for (int i = 0; i < 12; ++i) {
        const float64x2_t *mk = m + (i & ~3), *q = cubic_r64[i & 3];
        w[i] = vfmaq_laneq_f64(vfmaq_laneq_f64(vfmaq_laneq_f64(vmulq_laneq_f64(mk[0], q[0], 0), mk[1], q[0], 1),
                                               mk[2], q[1], 0), mk[3], q[1], 1);
    }
}

/* J of the terms of degree up to `degree` at two targets t, from the weights
 * w(12) and the solid angle: about t a term h of degree k gives -int (r x tau).grad h/(k R) du,
 * and a shift by -t returns to the origin. row is indexed as the basis. */
static inline __attribute__((always_inline))
void harmonic_row_r64(int degree, const float64x2_t t[3], const double *sxbd, const double *dsxbd, const float64x2_t *w,
                      float64x2_t omega, float64x2_t *row)
{
    /* Six nodes at a time, whose w tau x r then stay in registers. */
    enum { NROW = 6 };
    float64x2_t g[NBASIS][3];
    for (int i0 = 0; i0 < 12; i0 += NROW) {
        float64x2_t h[NBASIS][NROW], d[NROW][3];
        UNROLL for (int i = 0; i < NROW; ++i) {
            const double *s = sxbd + 3*(i0 + i), *v = dsxbd + 3*(i0 + i);
            const float64x2_t r[3] = {vsubq_f64(vdupq_n_f64(s[0]), t[0]), vsubq_f64(vdupq_n_f64(s[1]), t[1]), vsubq_f64(vdupq_n_f64(s[2]), t[2])};
            float64x2_t f[NBASIS];
            UNROLL for (int c = 0; c < 3; ++c)
                d[i][c] = vmulq_f64(w[i0 + i], vfmsq_n_f64(vmulq_n_f64(r[(c + 2)%3], v[(c + 1)%3]), r[(c + 1)%3], v[(c + 2)%3]));
            harmonic_basis_r64(degree - 1, r[0], r[1], r[2], f);
            UNROLL for (int b = 0; b < TERMS(degree); ++b) h[b][i] = f[b];
            UNROLL for (int b = NEVEN; b < NEVEN + TERMS(degree - 1); ++b) h[b][i] = f[b];
        }
        _Pragma("clang loop unroll(disable)")
        for (int b = 0; b < NEVEN + TERMS(degree - 1); b += b == TERMS(degree) - 1 ? NEVEN + 1 - TERMS(degree) : 1) {
            float64x2_t a[3];
            UNROLL for (int c = 0; c < 3; ++c) a[c] = vmulq_f64(d[0][c], h[b][0]);
            UNROLL for (int i = 1; i < NROW; ++i)
                UNROLL for (int c = 0; c < 3; ++c) a[c] = FMAD(a[c], d[i][c], h[b][i]);
            UNROLL for (int c = 0; c < 3; ++c) g[b][c] = i0 ? vaddq_f64(g[b][c], a[c]) : a[c];
        }
    }
#define EVEN(i, j) (TERMS((i) + (j)) + (j))
#define ODD(i, j) (NEVEN + EVEN(i, j))
    row[0] = vnegq_f64(omega);
    UNROLL for (int k = 1; k <= degree; ++k)
        UNROLL for (int j = 0; j <= k; ++j) {
            const int i = k - j;
            float64x2_t v = vdupq_n_f64(0);
            if (i) v = vfmaq_n_f64(v, g[EVEN(i - 1, j)][0], (double)i/k);
            if (j) v = vfmaq_n_f64(v, g[EVEN(i, j - 1)][1], (double)j/k);
            if (i > 1) v = vfmsq_n_f64(v, g[ODD(i - 2, j)][2], (double)(i*(i - 1))/k);
            if (j > 1) v = vfmsq_n_f64(v, g[ODD(i, j - 2)][2], (double)(j*(j - 1))/k);
            row[EVEN(i, j)] = v;
        }
    UNROLL for (int k = 0; k < degree; ++k)
        UNROLL for (int j = 0; j <= k; ++j) {
            const int i = k - j;
            float64x2_t v = g[EVEN(i, j)][2];
            if (i) v = vfmaq_n_f64(v, g[ODD(i - 1, j)][0], i);
            if (j) v = vfmaq_n_f64(v, g[ODD(i, j - 1)][1], j);
            row[ODD(i, j)] = vmulq_n_f64(v, 1.0/(k + 1));
        }

    /* The shift: in z, then in x and y by Horner's rule run backward. */
    const float64x2_t z = t[2], z2 = vmulq_n_f64(vmulq_f64(z, z), 0.5), z3 = vmulq_n_f64(vmulq_f64(z2, z), 1.0/3), z4 = vmulq_n_f64(vmulq_f64(z3, z), 0.25);
    float64x2_t le[NEVEN], lo[NEVEN], e[NEVEN], o[NEVEN];
#define LAPLACE(out, in, i, j) do { float64x2_t v = vdupq_n_f64(0); \
        if ((i) > 1) v = vfmaq_n_f64(v, in[EVEN((i) - 2, j)], (i)*((i) - 1)); \
        if ((j) > 1) v = vfmaq_n_f64(v, in[EVEN(i, (j) - 2)], (j)*((j) - 1)); \
        out = v; } while (0)
    UNROLL for (int k = 0; k <= degree; ++k)
        UNROLL for (int j = 0; j <= k; ++j) {
            const int b = EVEN(k - j, j);
            float64x2_t v = row[b];
            LAPLACE(le[b], row, k - j, j);
            LAPLACE(lo[b], (row + NEVEN), k - j, j);
            if (k > 1) v = vfmsq_f64(vfmsq_f64(v, z2, le[b]), z, lo[b]);
            if (k > 3) {
                float64x2_t a, c;
                LAPLACE(a, le, k - j, j);
                LAPLACE(c, lo, k - j, j);
                v = FMAD(FMAD(v, z4, a), z3, c);
            }
            e[b] = v;
            if (k == degree) continue;
            v = FMAD(row[NEVEN + b], z, row[b]);
            if (k > 1) v = vfmsq_f64(vfmsq_f64(v, z2, lo[b]), z3, le[b]);
            o[b] = v;
        }
    UNROLL for (int odd = 0; odd < 2; ++odd) {
        float64x2_t *q = odd ? o : e;
        const int top = degree - odd;
        UNROLL for (int j = 0; j < top; ++j)
            UNROLL for (int a = top - j - 1; a >= 0; --a)
                UNROLL for (int i = a; i < top - j; ++i) q[EVEN(i + 1, j)] = FMAD(q[EVEN(i + 1, j)], t[0], q[EVEN(i, j)]);
        UNROLL for (int i = 0; i < top; ++i)
            UNROLL for (int a = top - i - 1; a >= 0; --a)
                UNROLL for (int j = a; j < top - i; ++j) q[EVEN(i, j + 1)] = FMAD(q[EVEN(i, j + 1)], t[1], q[EVEN(i, j)]);
        UNROLL for (int b = 0; b < TERMS(top + 1); ++b) row[odd*NEVEN + b] = q[b];
    }
#undef LAPLACE
#undef EVEN
#undef ODD
}


/* ======== Stokes ======== */

enum { STO_DLP = 10, STO_SLP = 11, STO_SLPN = 12, STO_DLPN = 13 };
enum { NS = 10, NB = 12, N = NBASIS, NQ = NQ_R64, NFUN = 12 };
static const int fit_node[5] = {0, 1, 2, 3, 11};    /* the edge nodes of the fit */

/* The nodes by component, with grad f = a df/du + b df/dv on the surface. */
typedef struct { double x[3][NS], n[3][NS], a[3][NS], b[3][NS], e[3][NB], tau[3][NB]; } sto3d_patch;

static void sto3d_patch_at(const double *sx, const double *snx, const double *rts, const double *rps,
                           const double *sxbd, const double *dsxbd, sto3d_patch *p)
{
    for (int c = 0; c < 3; ++c) {
        for (int s = 0; s < NS; ++s) { p->x[c][s] = sx[3*s + c]; p->n[c][s] = snx[3*s + c]; }
        for (int i = 0; i < NB; ++i) { p->e[c][i] = sxbd[3*i + c]; p->tau[c][i] = dsxbd[3*i + c]; }
    }
    for (int s = 0; s < NS; ++s) {
        const double *u = rts + 3*s, *v = rps + 3*s, *n = snx + 3*s;
        const double r = 1/((u[1]*v[2] - u[2]*v[1])*n[0] + (u[2]*v[0] - u[0]*v[2])*n[1] + (u[0]*v[1] - u[1]*v[0])*n[2]);
        for (int c = 0; c < 3; ++c) {
            const int c1 = (c + 1)%3, c2 = (c + 2)%3;
            p->a[c][s] = r*(v[c1]*n[c2] - v[c2]*n[c1]);
            p->b[c][s] = r*(n[c1]*u[c2] - n[c2]*u[c1]);
        }
    }
}

/* out(c,k) = sum over s of m(k,s) f(c,s) for three functions. */
INLINE void nodal(const int rows, const double *m, const double (*f)[NS], double *out)
{
    float64x2_t v[3][NB/2];
    UNROLL for (int c = 0; c < 3; ++c) UNROLL for (int k = 0; k < rows/2; ++k) v[c][k] = vdupq_n_f64(0);
    for (int s = 0; s < NS; ++s)
        UNROLL for (int k = 0; k < rows/2; ++k) {
            const float64x2_t a = vld1q_f64(m + rows*s + 2*k);
            UNROLL for (int c = 0; c < 3; ++c) v[c][k] = vfmaq_n_f64(v[c][k], a, f[c][s]);
        }
    UNROLL for (int c = 0; c < 3; ++c) UNROLL for (int k = 0; k < rows/2; ++k) vst1q_f64(out + rows*c + 2*k, v[c][k]);
}

/* The surface divergence div(s) of f(3,s) at the nodes, and the surface
 * gradients g(k,c,s) of its components. */
INLINE void divergence(const sto3d_patch *p, const double *du, const double *dv, const double (*f)[NS], double div[NS])
{
    double fu[3][NS], fv[3][NS];
    nodal(NS, du, f, fu[0]);
    nodal(NS, dv, f, fv[0]);
    for (int s = 0; s < NS; ++s)
        div[s] = fma(p->a[0][s], fu[0][s], p->b[0][s]*fv[0][s]) + fma(p->a[1][s], fu[1][s], p->b[1][s]*fv[1][s])
               + fma(p->a[2][s], fu[2][s], p->b[2][s]*fv[2][s]);
}
INLINE void surface_gradients(const sto3d_patch *p, const double *du, const double *dv, const double (*f)[NS], double g[3][3][NS])
{
    double fu[3][NS], fv[3][NS];
    nodal(NS, du, f, fu[0]);
    nodal(NS, dv, f, fv[0]);
    UNROLL for (int k = 0; k < 3; ++k)
        UNROLL for (int c = 0; c < 3; ++c)
            for (int s = 0; s < NS; ++s) g[k][c][s] = fma(p->a[c][s], fu[k][s], p->b[c][s]*fv[k][s]);
}

/* The gradients g of nf functions phi and tau x grad phi at the edge nodes. */
INLINE void fit_gradients(const int nf, const edge_basis_r64 *b, const double (*phi)[N], double (*g)[3][N], double (*edge)[3][NB])
{
    for (int f = 0; f < nf; ++f) {
        harmonic_gradient_r64(phi[f], g[f]);
        for (int i = 0; i < NB/2; ++i) {
            const float64x2_t *t = b->tau[i];
            float64x2_t v[3];
            for (int c = 0; c < 3; ++c) v[c] = harmonic_value_r64(3, g[f][c], b->h[i]);
            for (int c = 0; c < 3; ++c)
                vst1q_f64(edge[f][c] + 2*i, vfmsq_f64(vmulq_f64(t[(c + 1)%3], v[(c + 2)%3]), t[(c + 2)%3], v[(c + 1)%3]));
        }
    }
}

#endif
