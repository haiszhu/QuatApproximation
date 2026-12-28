#include "vr4.h"
/* The edge integrals of qa4_lap3d_mod for the three edges of an order-4 patch,
 * FP64 NEON. */
#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <string.h>

/* out(e) = sum of value(k,e)*a(index(k,e)) for rows of four entries,
 * fused in the order of k, two rows per NEON op. A row's zeros come last;
 * their exact zero products leave the sum as it is, so a pair of rows stops
 * at the first step where both are zeros: the tables are the same on every
 * call, and so are the branches. */
static void qa4_sparse_rows(int rows, const int32_t *index, const double *value, const double *a, double *out)
{
    for (int e = 0; e < rows; e += 2) {
        const int32_t *ia = index + 4*e, *ib = ia + 4;
        const double *va = value + 4*e, *vb = va + 4;
        float64x2_t acc = vmulq_f64(vld1q_lane_f64(vb, vld1q_dup_f64(va), 1),
                                    vld1q_lane_f64(a + ib[0] - 1, vld1q_dup_f64(a + ia[0] - 1), 1));
        /* The entries' places rise, so past the first step place 1 is a
         * zero that fills the row. */
        for (int k = 1; k < 4 && (ia[k] != 1 || ib[k] != 1); ++k)
            acc = vfmaq_f64(acc, vld1q_lane_f64(vb + k, vld1q_dup_f64(va + k), 1),
                            vld1q_lane_f64(a + ib[k] - 1, vld1q_dup_f64(a + ia[k] - 1), 1));
        vst1q_f64(out + e, acc);
    }
}

/* ---- Order-4 DLP and SLPn: SSQ edge integration by parts. ----
 * The DLP's edge integrand is tau.(L-F)/R + (r.F)(r.tau)/R^3 + l*(solid
 * angle), r = s-t, tau = ds/du, F the translated field, L and l the linear
 * fields. d(1/R)/du = -r.tau/R^3 on a closed boundary turns the first two
 * terms into G/R, G = tau.L + r.F', a cubic in u through its values at the
 * GL4 nodes. The integrals of u^k/R, k = 0:3, come from the SSQ weights at
 * GL5 nodes (ssq_moments_at), so no remainder of 1/R^3 is left. */
/* The field of one fit in t. */
typedef struct {
    float64x2_t g[6][12];               /* u^0:1 and u^2:3 of G on each edge by its twelve terms in t */
    double l0, l1[3], s2[5], e3[7];     /* l(t) = l0 + t.v, v = l1 + (s2 + e3 t) t, traceless and symmetric */
} edge_patch_r64;

/* G = tau.L(t) + (s-t).F'(t,s) and l at a target t. The field's coefficient
 * of s^i t^j is a multiple of that of p^(i+j) in one cubic field H(p) with
 * harmonic components, H = H1 + H2 + H3 by degree, H0 = L(0), and curl H is
 * -grad of a harmonic cubic lam. Then
 *   G = tau.H0 + s.dH(s)/du + tau.(t x v(t)) + t.(w x s) + t.((N t) x s),
 *   l = l0 + t.v(t),  v(t) = grad lam(t) = l1 + (S + E t) t,
 * with S and E the symmetric traceless second and halved third derivatives
 * of lam, N = E tau and w = S tau + N s. Each part is harmonic in t, so the
 * last one takes the five terms x^2-z^2, y^2-z^2, xy, xz, yz. The tables
 * give H by component on the harmonic polynomials that x, y, z, x^2, xy, xz,
 * y^2, yz, x^3, x^2y, x^2z, xy^2, xyz, y^3, y^2z start (the others follow
 * from the Laplacian), H0, l0, l1, S (xx, xy, xz, yy, yz) and
 * E (xxx, xxy, xxz, xyy, xyz, yyy, yyz). */
enum { NHARM = 64 };
typedef struct { float64x2_t s[6][3], tau[6][3], d[6][15]; } edge_slopes_r64;    /* two nodes per vector */

/* Along the edges, the derivatives of the harmonic polynomials. */
static inline __attribute__((always_inline)) void edge_slopes_at(const double *sxbd, const double *dsxbd, edge_slopes_r64 *b)
{
    for (int i = 0; i < 6; ++i) {
        const float64x2x3_t sv = vld3q_f64(sxbd + 6*i), dv = vld3q_f64(dsxbd + 6*i);
        const float64x2_t x = sv.val[0], y = sv.val[1], z = sv.val[2], tx = dv.val[0], ty = dv.val[1], tz = dv.val[2];
        const float64x2_t zz = vmulq_f64(z, z), za = vmulq_f64(z, tz), xz = vmulq_f64(x, z), yz = vmulq_f64(y, z);
        const float64x2_t xx = vfmsq_f64(zz, x, x), yy = vfmsq_f64(zz, y, y);      /* z^2-x^2, z^2-y^2 */
        const float64x2_t dxx = vfmsq_f64(za, x, tx), dyy = vfmsq_f64(za, y, ty);  /* their halved slopes */
        const float64x2_t xz2 = vaddq_f64(xz, xz), yz2 = vaddq_f64(yz, yz), x2 = vaddq_f64(x, x), y2 = vaddq_f64(y, y);
        const float64x2_t dxy = FMAD(vmulq_f64(x, ty), y, tx);
        const float64x2_t d[15] = {
            tx, ty, tz, dxx, dxy, FMAD(vmulq_f64(x, tz), z, tx), dyy, FMAD(vmulq_f64(y, tz), z, ty),
            FMAD(vmulq_f64(xx, tx), xz2, tz), FMAD(vmulq_f64(xx, ty), y2, dxx), vfmsq_f64(vmulq_f64(xz2, tx), xx, tz),
            FMAD(vmulq_f64(yy, tx), x2, dyy), FMAD(vmulq_f64(vmulq_f64(x, y), tz), z, dxy),
            FMAD(vmulq_f64(yy, ty), yz2, tz), vfmsq_f64(vmulq_f64(yz2, ty), yy, tz)};
        memcpy(b->d[i], d, sizeof d);
        for (int c = 0; c < 3; ++c) { b->s[i][c] = sv.val[c]; b->tau[i][c] = dv.val[c]; }
    }
}

/* The fields of the DLP of the fit a or, for nf = 3, of -a e_c: lam and H are the
 * components of one quaternion cubic q = lam + H, so that q e_c permutes them. */
static inline __attribute__((always_inline))
void edge_patch_setup_r64(const int nf, const edge_slopes_r64 *slopes, const double *a, const int32_t *harmonic_index,
                          const double *harmonic_value, edge_patch_r64 *p)
{
    enum { NP = 6 };
    double coeff[NHARM] __attribute__((aligned(16)));
    qa4_sparse_rows(NHARM, harmonic_index, harmonic_value, a, coeff);
    const double *h = coeff, *h0 = coeff + 45, *l = coeff + 48;
    float64x2_t g[3][12][NP];
    double lam[15];
    if (nf == 1) {
        p->l0 = l[0];
        memcpy(p->l1, l + 1, sizeof p->l1); memcpy(p->s2, l + 4, sizeof p->s2); memcpy(p->e3, l + 9, sizeof p->e3);
    } else {
        /* lam by the polynomials of slopes->d, and the reverse for the parts of H. */
        const double q[15] = {l[1], l[2], l[3], -l[4], l[5], l[6], -l[7], l[8], -l[9], -l[10], l[11], -l[12], 2*l[13], -l[14], l[15]};
        memcpy(lam, q, sizeof lam);
        for (int c = 0; c < 3; ++c) {
            const double *u = h + c;
            p[c].l0 = h0[c];
            for (int k = 0; k < 3; ++k) p[c].l1[k] = u[3*k];
            const double s2[5] = {-u[9], u[12], u[15], -u[18], u[21]}, e3[7] = {-u[24], -u[27], u[30], -u[33], 0.5*u[36], -u[39], u[42]};
            memcpy(p[c].s2, s2, sizeof s2); memcpy(p[c].e3, e3, sizeof e3);
        }
    }
#define N3(a, x, b, y, c, z) vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(x, a), y, b), z, c)
    for (int i = 0; i < NP; ++i) {
        const float64x2_t *s = slopes->s[i], *tau = slopes->tau[i], *d = slopes->d[i];
        const float64x2_t x = s[0], y = s[1], z = s[2], tx = tau[0], ty = tau[1], tz = tau[2];
        float64x2_t f[4];
        UNROLL for (int c = 0; c < 3; ++c) f[c] = vmulq_n_f64(d[0], h[c]);
        UNROLL for (int b = 1; b < 15; ++b)
            UNROLL for (int c = 0; c < 3; ++c) f[c] = vfmaq_n_f64(f[c], d[b], h[3*b + c]);
        if (nf == 1) g[0][0][i] = FMAD(FMAD(FMAD(N3(h0[0], tx, h0[1], ty, h0[2], tz), x, f[0]), y, f[1]), z, f[2]);
        else {
            f[3] = vmulq_n_f64(d[0], lam[0]);
            UNROLL for (int b = 1; b < 15; ++b) f[3] = vfmaq_n_f64(f[3], d[b], lam[b]);
            UNROLL for (int c = 0; c < 3; ++c) {
                const int c1 = (c + 1)%3, c2 = (c + 2)%3;
                const float64x2_t v = vfmsq_f64(vfmsq_f64(vmulq_f64(s[c2], f[c1]), s[c1], f[c2]), s[c], f[3]);
                g[c][0][i] = vfmsq_n_f64(vfmsq_n_f64(vfmaq_n_f64(v, tau[c2], h0[c1]), tau[c1], h0[c2]), tau[c], l[0]);
            }
        }
        UNROLL for (int c = 0; c < nf; ++c) {
            const double *sm = p[c].s2, *em = p[c].e3;
            const double exzz = -(em[0] + em[3]), eyzz = -(em[1] + em[5]), szz = -(sm[0] + sm[3]);
            const float64x2_t nxx = N3(em[0], tx, em[1], ty, em[2], tz), nxy = N3(em[1], tx, em[3], ty, em[4], tz);
            const float64x2_t nyy = N3(em[3], tx, em[5], ty, em[6], tz), nxz = N3(em[2], tx, em[4], ty, exzz, tz);
            const float64x2_t nyz = N3(em[4], tx, em[6], ty, eyzz, tz), nzz = vnegq_f64(vaddq_f64(nxx, nyy));
            const float64x2_t wx = FMAD(FMAD(FMAD(N3(sm[0], tx, sm[1], ty, sm[2], tz), nxx, x), nxy, y), nxz, z);
            const float64x2_t wy = FMAD(FMAD(FMAD(N3(sm[1], tx, sm[3], ty, sm[4], tz), nxy, x), nyy, y), nyz, z);
            const float64x2_t wz = FMAD(FMAD(FMAD(N3(sm[2], tx, sm[4], ty, szz, tz), nxz, x), nyz, y), nzz, z);
            float64x2_t (*o)[NP] = g[c];
            o[1][i] = vfmsq_f64(vmulq_f64(wy, z), wz, y);
            o[2][i] = vfmsq_f64(vmulq_f64(wz, x), wx, z);
            o[3][i] = vfmsq_f64(vmulq_f64(wx, y), wy, x);
            o[4][i] = vfmsq_f64(vmulq_f64(nxy, z), nxz, y);
            o[5][i] = vfmsq_f64(vmulq_f64(nyz, x), nxy, z);
            o[6][i] = vfmsq_f64(FMAD(vmulq_f64(vsubq_f64(nyy, nxx), z), nxz, x), nyz, y);
            o[7][i] = vfmsq_f64(FMAD(vmulq_f64(vsubq_f64(nxx, nzz), y), nyz, z), nxy, x);
            o[8][i] = vfmsq_f64(FMAD(vmulq_f64(vsubq_f64(nzz, nyy), x), nxy, y), nxz, z);
        }
        g[0][9][i] = tx; g[0][10][i] = ty; g[0][11][i] = tz;
    }
#undef N3
    for (int c = 0; c < nf; ++c)
        for (int b = 0; b < (c ? 9 : 12); ++b)
            for (int e = 0; e < 3; ++e) {
                float64x2_t q[2];
                edge_cubic_r64(g[c][b], e, q);
                p[c].g[2*e][b] = q[0]; p[c].g[2*e + 1][b] = q[1];
            }
}

/* Slopes along d at x of the harmonics xi(2:16) of qa4_lap3d_mod's adjoint
 * tables: the monomials with z to the power 0 or 1, completed. */
static void harmonic_slopes(const double *r, const double *d, double *h)
{
    const double x = r[0], y = r[1], z = r[2], dx = d[0], dy = d[1], dz = d[2];
    const double xx = x*x - z*z, yy = y*y - z*z, xy = x*y, xz = x*z, yz = y*z;
    h[0] = dx; h[1] = dy; h[2] = dz;
    h[3] = 2*(x*dx - z*dz); h[4] = x*dy + y*dx; h[5] = x*dz + z*dx; h[6] = 2*(y*dy - z*dz); h[7] = y*dz + z*dy;
    h[8] = 3*xx*dx - 6*xz*dz; h[9] = 2*xy*dx + xx*dy - 2*yz*dz; h[10] = 2*xz*dx + xx*dz;
    h[11] = yy*dx + 2*xy*dy - 2*xz*dz; h[12] = yz*dx + xz*dy + xy*dz; h[13] = 3*yy*dy - 6*yz*dz;
    h[14] = 2*yz*dy + yy*dz;
    h[15] = 0;
}

/* For ten fits, the derivative of the DLP's sum in each entry of a. The
 * integrals of u^k/R give weights W at the 12 nodes and the sum is
 * sum W*(tau.L + r.F') + l*omega. The terms are, in the order of the adjoint
 * tables, D(alpha,c) = sum W*r(c)*xi'(alpha) times xi(beta) at the target
 * for F', then (sum W*tau, omega)*xi(beta) for L and l. */
enum { ROWS_NB = 12, ROWS_NTERM = 226, ROWS_BATCH = 8 };

/* 2*nh targets, two per vector: tx and column j of the integrals m to rows. */
static inline __attribute__((always_inline))
void edge_rows_r64(int nh, const double *tx, const double (*m)[EDGE_CHUNK + 4], int j, const double *sxbd,
                   const double *dsxbd, const double (*slope)[16], const int32_t *adjoint_first,
                   const int32_t *adjoint_term, const double *adjoint_value, double (*rows)[ROWS_BATCH])
{
    enum { H = ROWS_BATCH/2 };
    float64x2_t xi[16][H], v[ROWS_NB][3][H], tau[4][H], x[ROWS_NTERM][H];
    for (int h = 0; h < nh; ++h) {
        const float64x2x3_t t = vld3q_f64(tx + 6*h);
        const float64x2_t a = t.val[0], b = t.val[1], c = t.val[2], cc = vmulq_f64(c, c);
        const float64x2_t aa = vfmsq_f64(vmulq_f64(a, a), c, c), bb = vfmsq_f64(vmulq_f64(b, b), c, c);
        xi[1][h] = a; xi[2][h] = b; xi[3][h] = c;
        xi[4][h] = aa; xi[5][h] = vmulq_f64(a, b); xi[6][h] = vmulq_f64(a, c);
        xi[7][h] = bb; xi[8][h] = vmulq_f64(b, c);
        xi[9][h] = vmulq_f64(a, vfmsq_n_f64(aa, cc, 2)); xi[10][h] = vmulq_f64(aa, b);
        xi[11][h] = vmulq_f64(c, vfmaq_n_f64(aa, cc, 2.0/3));
        xi[12][h] = vmulq_f64(a, bb); xi[13][h] = vmulq_f64(xi[5][h], c);
        xi[14][h] = vmulq_f64(b, vfmsq_n_f64(bb, cc, 2)); xi[15][h] = vmulq_f64(c, vfmaq_n_f64(bb, cc, 2.0/3));
        float64x2_t sum[3] = {vdupq_n_f64(0), vdupq_n_f64(0), vdupq_n_f64(0)};
        for (int e = 0; e < 3; ++e) {
            float64x2_t mk[4];
            for (int k = 0; k < 4; ++k) mk[k] = vld1q_f64(m[4*e + k] + j + 2*h);
            for (int k = 0; k < 4; ++k) {
                const double *s = sxbd + 3*(4*e + k), *d = dsxbd + 3*(4*e + k);
                float64x2_t w = vmulq_laneq_f64(mk[0], cubic_r64[k][0], 0);
                w = vfmaq_laneq_f64(w, mk[1], cubic_r64[k][0], 1);
                w = vfmaq_laneq_f64(w, mk[2], cubic_r64[k][1], 0);
                w = vfmaq_laneq_f64(w, mk[3], cubic_r64[k][1], 1);
                for (int c1 = 0; c1 < 3; ++c1) {
                    v[4*e + k][c1][h] = vmulq_f64(w, vsubq_f64(vdupq_n_f64(s[c1]), t.val[c1]));
                    sum[c1] = vfmaq_n_f64(sum[c1], w, d[c1]);
                }
            }
        }
        for (int c1 = 0; c1 < 3; ++c1) tau[c1][h] = sum[c1];
        tau[3][h] = vld1q_f64(m[12] + j + 2*h);
    }
    for (int k = 0; k < 16; k += 2) {
        float64x2_t d[2][3][H];
        memset(d, 0, sizeof d);
        for (int b = 0; b < ROWS_NB; ++b) {
            const float64x2_t s2 = vld1q_f64(slope[b] + k);
            for (int c = 0; c < 3; ++c)
                for (int h = 0; h < nh; ++h) {
                    d[0][c][h] = vfmaq_laneq_f64(d[0][c][h], v[b][c][h], s2, 0);
                    d[1][c][h] = vfmaq_laneq_f64(d[1][c][h], v[b][c][h], s2, 1);
                }
        }
        memcpy(x + 3*k, d, k < 14 ? sizeof d : sizeof d/2);
    }
    float64x2_t *at = x[45];
    for (int b = 1; b < 9; ++b)
        for (int k = 0; k < (b < 4 ? 24 : 9); ++k, at += H)
            for (int h = 0; h < nh; ++h) at[h] = vmulq_f64(x[k][h], xi[b][h]);
    memcpy(at, tau, sizeof tau);
    at += 4*H;
    for (int b = 1; b < 16; ++b)
        for (int c = 0; c < 4; ++c, at += H)
            for (int h = 0; h < nh; ++h) at[h] = vmulq_f64(tau[c][h], xi[b][h]);
    for (int i = 0; i < 40; ++i) {
        float64x2_t r[H];
        for (int h = 0; h < nh; ++h) r[h] = vdupq_n_f64(0);
        for (int k = adjoint_first[i] - 1; k < adjoint_first[i + 1] - 1; ++k) {
            const float64x2_t *y = x[adjoint_term[k] - 1], c = vld1q_dup_f64(adjoint_value + k);
            for (int h = 0; h < nh; ++h) r[h] = FMAD(r[h], y[h], c);
        }
        for (int h = 0; h < nh; ++h) vst1q_f64(rows[i] + 2*h, r[h]);
    }
}

/* The vector part of the DLP's quaternion rows times a(4,10,10), whose
 * scalar part is the pot, for 2*nh targets: q0 a - a0 q + a x q by node,
 * out(target,4,node) holding q0 and q. */
static inline __attribute__((always_inline))
void slpn_edge_rows_r64(const int nh, int nt, double out[][ROWS_BATCH], const double *a, double *grad)
{
    enum { NS = 10, H = 4 };
    for (int n = 0; n < NS; ++n) {
        float64x2_t s[3][H];
        double lane[3][ROWS_BATCH];
        for (int c = 0; c < 3; ++c) for (int h = 0; h < nh; ++h) s[c][h] = vdupq_n_f64(0);
        for (int k = 0; k < NS; ++k) {
            const float64x2_t p = vld1q_f64(a + 4*(k + NS*n)), q = vld1q_f64(a + 4*(k + NS*n) + 2);   /* a0, a1; a2, a3 */
            for (int h = 0; h < nh; ++h) {
                const float64x2_t r0 = vld1q_f64(out[4*k] + 2*h), r1 = vld1q_f64(out[4*k + 1] + 2*h);
                const float64x2_t r2 = vld1q_f64(out[4*k + 2] + 2*h), r3 = vld1q_f64(out[4*k + 3] + 2*h);
                s[0][h] = vfmsq_laneq_f64(vfmaq_laneq_f64(vfmsq_laneq_f64(vfmaq_laneq_f64(s[0][h], r0, p, 1), r1, p, 0), r3, q, 0), r2, q, 1);
                s[1][h] = vfmsq_laneq_f64(vfmaq_laneq_f64(vfmsq_laneq_f64(vfmaq_laneq_f64(s[1][h], r0, q, 0), r2, p, 0), r1, q, 1), r3, p, 1);
                s[2][h] = vfmsq_laneq_f64(vfmaq_laneq_f64(vfmsq_laneq_f64(vfmaq_laneq_f64(s[2][h], r0, q, 1), r3, p, 0), r2, p, 1), r1, q, 0);
            }
        }
        for (int c = 0; c < 3; ++c) for (int h = 0; h < nh; ++h) vst1q_f64(lane[c] + 2*h, s[c][h]);
        for (int t = 0; t < nt; ++t) for (int c = 0; c < 3; ++c) grad[3*(NS*t + n) + c] = lane[c][t];
    }
}

/* The scalar part: the DLP's quaternion rows times a(4,10,10). */
static inline __attribute__((always_inline))
void dlp_edge_rows_r64(const int nh, int nt, double out[][ROWS_BATCH], const double *a, double *pot)
{
    enum { NS = 10, H = 4 };
    for (int n = 0; n < NS; ++n) {
        float64x2_t s[H];
        double lane[ROWS_BATCH];
        for (int h = 0; h < nh; ++h) s[h] = vdupq_n_f64(0);
        for (int i = 0; i < 4*NS; i += 2) {
            const float64x2_t p = vld1q_f64(a + i + 4*NS*n);
            for (int h = 0; h < nh; ++h)
                s[h] = vfmaq_laneq_f64(vfmaq_laneq_f64(s[h], vld1q_f64(out[i] + 2*h), p, 0), vld1q_f64(out[i + 1] + 2*h), p, 1);
        }
        for (int h = 0; h < nh; ++h) vst1q_f64(lane + 2*h, s[h]);
        for (int t = 0; t < nt; ++t) pot[NS*t + n] = lane[t];
    }
}

/* For the ten fits a, the DLP (10,target) or the SLPn's vectors
 * (3,10,target) of n targets from their moments m(13). */
static inline __attribute__((always_inline))
void quaternion_rows_r64(const int slpn, int n, const double *tx, double (*moments)[EDGE_CHUNK + 4], const double *sxbd,
                         const double *dsxbd, const double (*slope)[16], const int32_t *adjoint_first,
                         const int32_t *adjoint_term, const double *adjoint_value, const double *a, double *value)
{
    enum { NS = 10 };
    for (int k = 0; k < 13; ++k)
        for (int j = n; j < n + 3; ++j) moments[k][j] = moments[k][n - 1];
    for (int j = 0; j < n;) {
        const int nh = n - j > 4 ? 4 : 2, nt = n - j < 2*nh ? n - j : 2*nh;
        double pad[3*ROWS_BATCH], out[4*NS][ROWS_BATCH];
        const double *s = tx + 3*j;
        if (nt < 2*nh) {
            for (int k = 0; k < 2*nh; ++k) memcpy(pad + 3*k, s + 3*(k < nt ? k : nt - 1), 3*sizeof *tx);
            s = pad;
        }
        if (nh == 4) edge_rows_r64(4, s, moments, j, sxbd, dsxbd, slope, adjoint_first, adjoint_term, adjoint_value, out);
        else edge_rows_r64(2, s, moments, j, sxbd, dsxbd, slope, adjoint_first, adjoint_term, adjoint_value, out);
        if (slpn && nh == 4) slpn_edge_rows_r64(4, nt, out, a, value + 3*NS*j);
        else if (slpn) slpn_edge_rows_r64(2, nt, out, a, value + 3*NS*j);
        else if (nh == 4) dlp_edge_rows_r64(4, nt, out, a, value + NS*j);
        else dlp_edge_rows_r64(2, nt, out, a, value + NS*j);
        j += nt;
    }
}

/* ---- Order-4 SLP, SLPn, DLPn and DLPnn. ----
 * For a harmonic phi of degree up to 4 in the frame whose third axis is the
 * gauge direction, and r = s-t, tau = ds/du, c = r x tau,
 *   J[phi] = int phi d(1/R)/dn - dphi/dn/R = -omega phi(t) - sum int c.P/R du,
 * P = int_0^1 grad phi(t+a*r) da. The SLP has phi = 0 and dphi/dn = -density
 * on the patch, the DLP's derivatives phi = density and dphi/dn = 0, and
 *   d_i J[phi] = J[d_i phi] + int (tau x grad phi)_i/R - phi c_i/R^3 du,
 *   d_i d_j J[phi] = J[d_i d_j phi] + the symmetric part of int
 *     (tau x grad d_i phi)_j/R + (r_j (tau x grad phi)_i - c_j d_i phi)/R^3
 *     - 3 phi c_i r_j/R^5 du.
 * The integrals come from the SSQ weights, as in qa4_lap3d_mod's
 * edge_weights: moments of u^k, k = 0:3, over R, R^3 and R^5 at GL5 nodes
 * and, where the root z of R^2 is nonreal, the K3 and K5 remainders at z. */

/* -c.P is a cubic in u through its values at the GL4 nodes. In t it is
 * harmonic, so a field of degree d takes the (d+1)^2 terms of the basis
 *   e(i,j) = p-z^2/2 Lp+z^4/24 LLp and o(i,j) = z p-z^3/6 Lp, p = x^i y^j,
 * L the plane Laplacian: the even ones i+j <= 4, then the odd ones i+j <= 3.
 * With phi by degrees, S_4 = phi_4, S_d = phi_d + s.grad S_(d+1)/(d+1), and
 * -c.P = sum over d of (t x tau - s x tau).grad S_d(t)/d. */
/* The terms of the field's own degree d hold tau alone: with
 * v = t x (int tau/R du) - omega t they and the field's share of -omega phi(t)
 * sum to grad phi_d(t).v/d. */
enum { NTOP_R64 = 7 };
typedef struct {
    float64x2_t g[NFIELD_R64][NBASIS][7];       /* by lower term: the cubics of the edges, then the field times -1 for omega */
    float64x2_t tau[3][6];                      /* tau, the cubics of the edges */
    double top[NTOP_R64][7];                    /* the parts of grad phi_d/d, by the harmonics of degree d-1 */
} harmonic_fields_r64;

/* Terms of degree d of a function, even E[0:d] and odd O[0:d-1] by j. */
/* v.grad of them, of degree d-1. */
static inline __attribute__((always_inline))
void harmonic_slope_r64(int d, const float64x2_t *E, const float64x2_t *O, const float64x2_t v[3], float64x2_t *e, float64x2_t *o)
{
    UNROLL for (int j = 0; j < d; ++j)
        e[j] = FMAD(vfmaq_n_f64(vmulq_n_f64(vmulq_f64(v[0], E[j]), d - j), vmulq_f64(v[1], E[j + 1]), j + 1), v[2], O[j]);
    UNROLL for (int j = 0; j < d - 1; ++j) {
        const float64x2_t l = vfmaq_n_f64(vmulq_n_f64(E[j], (d - j)*(d - 1 - j)), E[j + 2], (j + 2)*(j + 1));
        o[j] = vfmsq_f64(vfmaq_n_f64(vmulq_n_f64(vmulq_f64(v[0], O[j]), d - 1 - j), vmulq_f64(v[1], O[j + 1]), j + 1), v[2], l);
    }
}

/* (t x v).grad of them at t, of degree d. */
static inline __attribute__((always_inline))
void harmonic_turn_r64(int d, const float64x2_t *E, const float64x2_t *O, const float64x2_t v[3], float64x2_t *e, float64x2_t *o)
{
    float64x2_t l[4];
    UNROLL for (int j = 0; j < d - 1; ++j) l[j] = vfmaq_n_f64(vmulq_n_f64(E[j], (d - j)*(d - 1 - j)), E[j + 2], (j + 2)*(j + 1));
    UNROLL for (int j = 0; j <= d; ++j) {
        float64x2_t a = vdupq_n_f64(0);
        if (j < d) a = FMAD(vmulq_n_f64(vmulq_f64(v[2], E[j + 1]), -(j + 1)), v[1], O[j]);
        if (j) a = vfmsq_f64(vfmaq_n_f64(a, vmulq_f64(v[2], E[j - 1]), d - j + 1), v[0], O[j - 1]);
        e[j] = a;
    }
    UNROLL for (int j = 0; j < d; ++j) {
        float64x2_t a = vmulq_n_f64(E[j + 1], j + 1), b = vmulq_n_f64(E[j], d - j), c = vdupq_n_f64(0);
        if (j) { a = vaddq_f64(a, l[j - 1]); c = vmulq_n_f64(O[j - 1], d - j); }
        if (j < d - 1) { b = vaddq_f64(b, l[j]); c = vfmsq_n_f64(c, O[j + 1], j + 1); }
        o[j] = FMAD(vfmsq_f64(vmulq_f64(v[0], a), v[1], b), v[2], c);
    }
}

/* -c.P at two nodes s of tangents tau by its terms in t below the degree of f. */
static inline __attribute__((always_inline))
void harmonic_terms_r64(int degree, const double *f, const float64x2_t s[3], const float64x2_t tau[3], float64x2_t *g)
{
    const float64x2_t w[3] = {vfmsq_f64(vmulq_f64(s[2], tau[1]), s[1], tau[2]), vfmsq_f64(vmulq_f64(s[0], tau[2]), s[2], tau[0]),
                              vfmsq_f64(vmulq_f64(s[1], tau[0]), s[0], tau[1])};      /* tau x s */
    float64x2_t E[5], O[4], e[5], o[4], low[5] = {vdupq_n_f64(0)}, lowo[4];
    UNROLL for (int d = degree; d > 0; --d) {
        UNROLL for (int j = 0; j <= d; ++j) {
            E[j] = vdupq_n_f64(f[TERMS(d) + j]);
            if (d < degree) E[j] = vaddq_f64(E[j], e[j]);
            E[j] = vmulq_n_f64(E[j], 1.0/d);
        }
        UNROLL for (int j = 0; j < d; ++j) {
            O[j] = vdupq_n_f64(f[NEVEN + TERMS(d - 1) + j]);
            if (d < degree) O[j] = vaddq_f64(O[j], o[j]);
            O[j] = vmulq_n_f64(O[j], 1.0/d);
        }
        if (d < degree) {
            harmonic_turn_r64(d, E, O, tau, e, o);
            UNROLL for (int j = 0; j <= d; ++j) g[TERMS(d) + j] = vaddq_f64(e[j], low[j]);
            UNROLL for (int j = 0; j < d; ++j) g[NEVEN + TERMS(d - 1) + j] = vaddq_f64(o[j], lowo[j]);
        }
        harmonic_slope_r64(d, E, O, w, low, lowo);
        harmonic_slope_r64(d, E, O, s, e, o);
    }
    g[0] = low[0];
}

/* The moments over R, and with the terms over R^3 and R^5 of the DLP's
 * gradient and Hessian contracted with phi, or as moments in u^k by edge:
 * c_j/R^3, then r_j/R^3 and 3/2 (c_i r_j+c_j r_i)/R^5 for xx, xy, xz, yy, yz. */
enum { EDGE_ROWS, EDGE_GRAD, EDGE_HESS, EDGE_GRAD_ROWS, EDGE_HESS_ROWS, EDGE_SLPN_ROWS };
static const int high_sums_r64[5] = {0, 3, 5, 12, 44};

typedef struct {
    double m[13][EDGE_CHUNK + 4];       /* int u^k/R du by edge, k = 0:3, and the solid angle */
    double high[132][EDGE_CHUNK + 4];   /* the terms over R^3 and R^5 */
} ssq_moments_r64;

static const int hess_ix[5] = {0, 0, 0, 1, 1}, hess_iy[5] = {0, 1, 2, 1, 2};

/* The remainders on edge e of the targets id[0] and id[1], or of one alone
 * that stands twice, with the roots and moments at. */
INLINE void ssq_remainder_r64(int rows, const ssq_edges_r64 *p, int e, const int *id, const int64_t *at, const ssq_weights_r64 *w,
                              const ssq_root_r64 *o, ssq_moments_r64 *q)
{
    const int hess = rows == EDGE_HESS || rows == EDGE_HESS_ROWS, depth = w->depth;
    const double *ka = w->correction + 2*depth*at[0], *kb = w->correction + 2*depth*at[1];
    const pair_c64 g = o->g, c3 = {{ka[0], kb[0]}, {ka[1], kb[1]}}, k3 = cmul(c3, g);
    const pair_c64 *r = o->r, *t = o->t;
    pair_c64 c[3];
    float64x2_t sum[44];
    ccross(r, t, c);
    pair_c64 k0, k1, cp[3];             /* the K5 remainder of G is Im(k0 G(z) + k1 G'(z)) */
    if (hess) {
        const pair_c64 c5 = {{ka[2], kb[2]}, {ka[3], kb[3]}};
        pair_c64 s2[3];                 /* the edge's second derivative */
        ssq_fifth_r64(p, e, o, c3, c5, s2, &k0, &k1);
        ccross(r, s2, cp);
    }
    if (rows == EDGE_GRAD) {
        const pair_c64 k = cmul(k3, cubic_at(p->f[e][0], o));
        UNROLL for (int i = 0; i < 3; ++i) sum[i] = cmul_im(k, c[i]);
    } else if (rows == EDGE_HESS) {
        /* sym(r A) - sym(c D) - sym(t B), sym(a b)_ij = (a_i b_j+a_j b_i)/2 */
        pair_c64 A[3], B[3], D[3];
        const pair_c64 f = cubic_at(p->f[e][0], o), df = cubic_slope_at(p->f[e][0], o), s = cscale(cmul(k1, f), vdupq_n_f64(2));
        const pair_c64 k = cscale(cadd(cmul(k0, f), cmul(k1, df)), vdupq_n_f64(2));
        UNROLL for (int i = 0; i < 3; ++i) {
            A[i] = csub(csub(cmul(k3, cubic_at(p->f[e][4 + i], o)), cmul(k, c[i])), cmul(s, cp[i]));
            B[i] = cmul(s, c[i]);
            D[i] = cmul(k3, cubic_at(p->f[e][1 + i], o));
        }
        UNROLL for (int l = 0; l < 5; ++l) {
            const int i = hess_ix[l], j = hess_iy[l];
            float64x2_t v = vsubq_f64(vsubq_f64(cmul_im(r[i], A[j]), cmul_im(c[i], D[j])), cmul_im(t[i], B[j]));
            if (i != j) v = vmulq_n_f64(vaddq_f64(v, vsubq_f64(vsubq_f64(cmul_im(r[j], A[i]), cmul_im(c[j], D[i])), cmul_im(t[j], B[i]))), 0.5);
            sum[l] = v;
        }
    } else {
        const pair_c64 z = o->z, z2 = o->u[1], z3 = o->u[2];
#define POWERS(first, value) do { const pair_c64 p_ = (value); \
        sum[first] = p_.im; sum[(first) + 1] = cmul_im(p_, z); sum[(first) + 2] = cmul_im(p_, z2); sum[(first) + 3] = cmul_im(p_, z3); } while (0)
        UNROLL for (int i = 0; i < 3; ++i) POWERS(4*i, cmul(k3, c[i]));
        if (hess) {
            UNROLL for (int i = 0; i < 3; ++i) POWERS(12 + 4*i, cmul(k3, r[i]));
            UNROLL for (int l = 0; l < 5; ++l) {
                const int i = hess_ix[l], j = hess_iy[l];
                const pair_c64 f = cadd(cmul(c[i], r[j]), cmul(c[j], r[i]));
                const pair_c64 fp = cadd(cadd(cmul(cp[i], r[j]), cmul(cp[j], r[i])), cadd(cmul(c[i], t[j]), cmul(c[j], t[i])));
                const pair_c64 d = cmul(k1, f);
                POWERS(24 + 4*l, cadd(cmul(k0, f), cmul(k1, fp)));
                sum[25 + 4*l] = vaddq_f64(sum[25 + 4*l], d.im);
                sum[26 + 4*l] = vfmaq_n_f64(sum[26 + 4*l], cmul_im(d, z), 2);
                sum[27 + 4*l] = vfmaq_n_f64(sum[27 + 4*l], cmul_im(d, z2), 3);
            }
        }
#undef POWERS
    }
    ssq_add(high_sums_r64[rows], q->high + (rows >= EDGE_GRAD_ROWS ? high_sums_r64[rows]*e : 0), id[0], id[1], sum);
}

#define POWERS(at, value) do { const float64x2_t v_ = (value); (at)[0] = vaddq_f64((at)[0], v_); (at)[1] = vfmaq_laneq_f64((at)[1], v_, u0, 1); \
                (at)[2] = vfmaq_laneq_f64((at)[2], v_, u2, 0); (at)[3] = vfmaq_laneq_f64((at)[3], v_, u2, 1); } while (0)
/* The terms at node k of edge e, r from the targets, for the weights v3 of
 * 1/R^3 and v5 of 1/R^5. EDGE_HESS sums xy, xz and yz twice. */
INLINE void ssq_node(int rows, const ssq_edges_r64 *p, int e, int k, const float64x2_t *r, float64x2_t v3, float64x2_t v5, float64x2_t *high)
{
    const double *tau = p->tau[e][k], *f = p->fnode[e][k];
    const float64x2_t u0 = vld1q_f64(p->u[k]), u2 = vld1q_f64(p->u[k] + 2);
    float64x2_t c[3];
    UNROLL for (int i = 0; i < 3; ++i) c[i] = vfmsq_n_f64(vmulq_n_f64(r[(i + 1)%3], tau[(i + 2)%3]), r[(i + 2)%3], tau[(i + 1)%3]);
    if (rows == EDGE_GRAD) {
        const float64x2_t a = vmulq_n_f64(v3, f[0]);
        UNROLL for (int i = 0; i < 3; ++i) high[i] = FMAD(high[i], a, c[i]);
    } else if (rows == EDGE_HESS) {
        const float64x2_t a = vmulq_n_f64(v5, 3*f[0]);
        float64x2_t A[3], D[3];
        UNROLL for (int i = 0; i < 3; ++i) { A[i] = vfmsq_f64(vmulq_n_f64(v3, f[4 + i]), a, c[i]); D[i] = vmulq_n_f64(v3, f[1 + i]); }
        high[0] = vfmsq_f64(FMAD(high[0], r[0], A[0]), c[0], D[0]);
        high[3] = vfmsq_f64(FMAD(high[3], r[1], A[1]), c[1], D[1]);
#define SYM(l, i, j) high[l] = vfmsq_f64(vfmsq_f64(FMAD(FMAD(high[l], r[i], A[j]), r[j], A[i]), c[i], D[j]), c[j], D[i])
        SYM(1, 0, 1); SYM(2, 0, 2); SYM(4, 1, 2);
#undef SYM
    } else {
        UNROLL for (int i = 0; i < 3; ++i) POWERS(high + 4*i, vmulq_f64(v3, c[i]));
        if (rows != EDGE_HESS_ROWS) return;
        UNROLL for (int i = 0; i < 3; ++i) POWERS(high + 12 + 4*i, vmulq_f64(v3, r[i]));
        const float64x2_t a = vmulq_n_f64(v5, 1.5);
        UNROLL for (int l = 0; l < 5; ++l) {
            const int i = hess_ix[l], h = hess_iy[l];
            POWERS(high + 24 + 4*l, vmulq_f64(a, FMAD(vmulq_f64(c[i], r[h]), c[h], r[i])));
        }
    }
}

INLINE void half_sums(int rows, float64x2_t *high) { if (rows == EDGE_HESS) { high[1] = vmulq_n_f64(high[1], 0.5); high[2] = vmulq_n_f64(high[2], 0.5); high[4] = vmulq_n_f64(high[4], 0.5); } }

/* The terms over R^3 and R^5 of n targets with moments, but for the
 * remainders of the pairs in root: at the GL5 nodes for the pairs with rfc 4,
 * else at the GL6 nodes with the weights of the moments, which EDGE_GRAD
 * leaves to panel_sum_r64. */
INLINE void ssq_panels_at(int rows, const ssq_edges_r64 *p, int n, const double *tx, const ssq_weights_r64 *w, ssq_moments_r64 *q, ssq_list_r64 *root)
{
    const int ns = high_sums_r64[rows], each = rows >= EDGE_GRAD_ROWS;
    for (int k = 0; k < (each ? 3*ns : ns); ++k) memset(q->high[k], 0, n*sizeof q->high[k][0]);
    for (int e = 0; e < 3; ++e) {
        ssq_list_r64 swap, panel;
        ssq_lists(w, e, n, &swap, &panel, root + e);
        double (*out)[EDGE_CHUNK + 4] = q->high + (each ? ns*e : 0);
#define PAIR(l) const int a = (l).id[i], b = (l).id[i + 1]; const double *ta = tx + 3*a, *tb = tx + 3*b; \
        const float64x2_t t[3] = {{ta[0], tb[0]}, {ta[1], tb[1]}, {ta[2], tb[2]}}; \
        float64x2_t r[3], high[44]; UNROLL for (int k = 0; k < ns; ++k) high[k] = vdupq_n_f64(0)
        for (int i = 0; i < swap.n; i += 2) {
            PAIR(swap);
            float64x2_t w1[NQ_R64];
            ssq_node_weights(w->w1 + NQ_R64*swap.at[i], w->w1 + NQ_R64*swap.at[i + 1], w1);
            UNROLL for (int k = 0; k < NQ_R64; ++k) {
                UNROLL for (int c = 0; c < 3; ++c) r[c] = vsubq_f64(vdupq_n_f64(p->x[e][k][c]), t[c]);
                const float64x2_t r2 = vmaxq_f64(FMAD(FMAD(vmulq_f64(r[0], r[0]), r[1], r[1]), r[2], r[2]), vdupq_n_f64(p->least[e][k]));
                const float64x2_t i2 = vdivq_f64(vdupq_n_f64(1), r2), v3 = vmulq_f64(vmulq_f64(w1[k], vmulq_f64(vsqrtq_f64(r2), i2)), i2);
                ssq_node(rows, p, e, k, r, v3, vmulq_f64(v3, i2), high);
            }
            half_sums(rows, high);
            ssq_add(ns, out, a, b, high);
        }
        if (rows != EDGE_GRAD) for (int i = 0; i < panel.n; i += 2) {
            PAIR(panel);
            const double *ma = w->moments + w->nm*(3*a + e) + 4, *mb = w->moments + w->nm*(3*b + e) + 4;
            float64x2_t v3[NP_R64], v5[NP_R64];
            ssq_panel_weights(NP_R64, ma, mb, v3);
            if (w->depth == 2) ssq_panel_weights(NP_R64, ma + NP_R64, mb + NP_R64, v5);
            UNROLL for (int k = 0; k < NP_R64; ++k) {
                UNROLL for (int c = 0; c < 3; ++c) r[c] = vsubq_f64(vdupq_n_f64(p->x[e][NQ_R64 + k][c]), t[c]);
                ssq_node(rows, p, e, NQ_R64 + k, r, v3[k], w->depth == 2 ? v5[k] : v3[k], high);
            }
            half_sums(rows, high);
            ssq_add(ns, out, a, b, high);
        }
#undef PAIR
    }
}

/* The moments of n targets. */
INLINE void ssq_moments_at(int rows, const ssq_edges_r64 *p, int n, const double *tx, const ssq_weights_r64 *w, ssq_moments_r64 *q)
{
    enum { NQ = NQ_R64 };
    const int ns = high_sums_r64[rows];
    ssq_list_r64 list[3];               /* the targets with a remainder, by edge */
    list[0].n = list[1].n = list[2].n = 0;
    if (w->moments) {
        if (rows != EDGE_GRAD) ssq_first_moments(n, w, q->m);
        if (!ns) return;
        ssq_panels_at(rows, p, n, tx, w, q, list);
    } else for (int j = 0; j < n; j += 2) {
        const int j1 = j + 1 < n ? j + 1 : j;
        const float64x2_t t0 = vld1q_f64(tx + 3*j), t1 = vld1q_f64(tx + 3*j1);
        const float64x2_t t[3] = {vzip1q_f64(t0, t1), vzip2q_f64(t0, t1), {tx[3*j + 2], tx[3*j1 + 2]}};
        float64x2_t high[44];
        UNROLL for (int e = 0; e < 3; ++e) {
            float64x2_t w1[NQ], m[4];
            ssq_node_weights(w->w1 + NQ*(3*j + e), w->w1 + NQ*(3*j1 + e), w1);
            if (ns) {
                ssq_list_add(list + e, j, 3*j + e, w->rfc[3*j + e] == 4 && w->troot[2*(3*j + e) + 1] != 0);
                ssq_list_add(list + e, j1, 3*j1 + e, w->rfc[3*j1 + e] == 4 && w->troot[2*(3*j1 + e) + 1] != 0 && j1 != j);
            }
            UNROLL for (int k = 0; k < 4; ++k) m[k] = vdupq_n_f64(0);
            if (e == 0 || rows >= EDGE_GRAD_ROWS) UNROLL for (int k = 0; k < ns; ++k) high[k] = vdupq_n_f64(0);
            UNROLL for (int k = 0; k < NQ; ++k) {
                const float64x2_t u0 = vld1q_f64(p->u[k]), u2 = vld1q_f64(p->u[k] + 2);
                float64x2_t r[3];
                UNROLL for (int i = 0; i < 3; ++i) r[i] = vsubq_f64(vdupq_n_f64(p->x[e][k][i]), t[i]);
                const float64x2_t r2 = vmaxq_f64(FMAD(FMAD(vmulq_f64(r[0], r[0]), r[1], r[1]), r[2], r[2]), vdupq_n_f64(p->least[e][k]));
                if (!ns) { POWERS(m, vdivq_f64(w1[k], vsqrtq_f64(r2))); continue; }
                const float64x2_t i2 = vdivq_f64(vdupq_n_f64(1), r2), i1 = vmulq_f64(vsqrtq_f64(r2), i2);
                const float64x2_t v1 = vmulq_f64(w1[k], i1), v3 = vmulq_f64(v1, i2), v5 = vmulq_f64(v3, i2);
                POWERS(m, v1);
                ssq_node(rows, p, e, k, r, v3, v5, high);
            }
            UNROLL for (int k = 0; k < 4; ++k) vst1q_f64(q->m[4*e + k] + j, m[k]);
            if (rows >= EDGE_GRAD_ROWS) UNROLL for (int k = 0; k < ns; ++k) vst1q_f64(q->high[ns*e + k] + j, high[k]);
        }
        half_sums(rows, high);
        if (ns && rows < EDGE_GRAD_ROWS) UNROLL for (int k = 0; k < ns; ++k) vst1q_f64(q->high[k] + j, high[k]);
        vst1q_f64(q->m[12] + j, vld1q_lane_f64(w->omega + j1, vld1q_dup_f64(w->omega + j), 1));
    }
    if (ns)
        for (int e = 0; e < 3; ++e) {
            ssq_list_r64 *l = list + e;
            ssq_root_r64 root[EDGE_CHUNK/2 + 1];
            ssq_list_end(l);
            for (int i = 0; i < l->n; i += 2) ssq_root_at(p, e, l->id + i, l->at + i, tx, w, root + i/2);
            for (int i = 0; i < l->n; i += 2) ssq_root_power(root + i/2);
            for (int i = 0; i < l->n; i += 2) ssq_remainder_r64(rows, p, e, l->id + i, l->at + i, w, root + i/2, q);
        }
}
#undef POWERS

/* The edge functions of phi = f: at the 12 nodes phi, grad phi, tau x grad phi
 * and for the Hessian sym (tau x grad d_i phi)_j, xx, xy, xz, yy, yz. */
/* df = grad phi, ddf the second derivatives xx, xy, xz, yy, yz. */
static void edge_functions_r64(const edge_basis_r64 *b, const double *f, const double df[3][NBASIS], const double (*ddf)[NBASIS],
                               float64x2_t v[NF_R64][6], float64x2_t turn[5][6])
{
    for (int i = 0; i < 6; ++i) {
        const float64x2_t *h = b->h[i], *t = b->tau[i];
        float64x2_t g[3];
        v[0][i] = harmonic_value_r64(4, f, h);
        for (int c = 0; c < 3; ++c) v[1 + c][i] = g[c] = harmonic_value_r64(3, df[c], h);
        for (int c = 0; c < 3; ++c) v[4 + c][i] = vfmsq_f64(vmulq_f64(t[(c + 1)%3], g[(c + 2)%3]), t[(c + 2)%3], g[(c + 1)%3]);
        if (!ddf) continue;
        float64x2_t q[5], m[3][3];
        for (int c = 0; c < 5; ++c) q[c] = harmonic_value_r64(2, ddf[c], h);
        const float64x2_t row[3][3] = {{q[0], q[1], q[2]}, {q[1], q[3], q[4]}, {q[2], q[4], vnegq_f64(vaddq_f64(q[0], q[3]))}};
        for (int a = 0; a < 3; ++a)
            for (int c = 0; c < 3; ++c) m[a][c] = vfmsq_f64(vmulq_f64(t[(c + 1)%3], row[a][(c + 2)%3]), t[(c + 2)%3], row[a][(c + 1)%3]);
        for (int c = 0; c < 5; ++c) turn[c][i] = vmulq_n_f64(vaddq_f64(m[hess_ix[c]][hess_iy[c]], m[hess_iy[c]][hess_ix[c]]), 0.5);
    }
}

/* The table of a field: the function f, and extra at the nodes over R. */
static inline __attribute__((always_inline))
void harmonic_field_r64(int degree, const double *f, const edge_basis_r64 *b, const float64x2_t *extra, float64x2_t (*g)[7])
{
    float64x2_t node[6][NBASIS], v[6];
    for (int i = 0; i < 6; ++i) harmonic_terms_r64(degree, f, b->s[i], b->tau[i], node[i]);
    for (int k = 0; k < NEVEN + TERMS(degree - 1); ++k) {
        if (k >= TERMS(degree) && k < NEVEN) continue;
        for (int i = 0; i < 6; ++i) v[i] = k || !extra ? node[i][k] : vaddq_f64(node[i][k], extra[i]);
        for (int e = 0; e < 3; ++e) edge_cubic_r64(v, e, g[k] + 2*e);
        g[k][6] = (float64x2_t){-f[k], 0};
    }
}

/* The parts of grad phi_d/d behind the fields phi, grad phi or its second derivatives, d = 4, 3
 * or 2: x, y, z; xx, xy, xz, yy, yz; or xxx, xxy, xxz, xyy, xyz, yyy, yyz. */
static inline __attribute__((always_inline))
void harmonic_top_r64(int degree, const double *f, const edge_basis_r64 *b, harmonic_fields_r64 *p, const double df[3][NBASIS],
                      const double (*ddf)[NBASIS])
{
    const double *of[3] = {degree == 4 ? f : degree == 3 ? df[0] : ddf[0], degree == 3 ? df[1] : ddf ? ddf[1] : 0, ddf ? ddf[3] : 0};
    const int d = degree - 1;
    for (int c = 0; c < 3; ++c) {
        float64x2_t v[6];
        for (int i = 0; i < 6; ++i) v[i] = b->tau[i][c];
        for (int e = 0; e < 3; ++e) edge_cubic_r64(v, e, p->tau[c] + 2*e);
    }
    for (int k = 0, at = 0; k < 5 - degree; ++k) {
        double q[3][7];
        const double *g = of[k], scale = 1.0/degree;
        UNROLL for (int j = 0; j <= d; ++j) {
            const int up = TERMS(d + 1) + j;
            q[0][j] = scale*(d - j + 1)*g[up]; q[1][j] = scale*(j + 1)*g[up + 1]; q[2][j] = scale*g[NEVEN + TERMS(d) + j];
        }
        UNROLL for (int j = 0; j < d; ++j) {
            const int up = NEVEN + TERMS(d) + j, up2 = TERMS(d + 1) + j;
            q[0][d + 1 + j] = scale*(d - j)*g[up]; q[1][d + 1 + j] = scale*(j + 1)*g[up + 1];
            q[2][d + 1 + j] = -scale*((d - j + 1)*(d - j)*g[up2] + (j + 2)*(j + 1)*g[up2 + 2]);
        }
        for (int c = k ? 1 : 0; c < 3; ++c) memcpy(p->top[at++], q[c], sizeof q[c]);
    }
}

/* The sum of the moments m(13) of two targets x, y, z with the fields' tables. */
static inline __attribute__((always_inline))
void harmonic_sum_r64(int nf, int degree, const harmonic_fields_r64 *p, float64x2_t x, float64x2_t y, float64x2_t z,
                      const float64x2_t *m, float64x2_t *out)
{
    /* The place in top of d_i of each field, the last two of them from the trace. */
    static const int8_t place[3][5][3] = {{{0, 1, 2}}, {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}},
                                          {{0, 1, 2}, {1, 3, 4}, {2, 4, 7}, {3, 5, 6}, {4, 6, 8}}};
    const int nt = 11 - 2*degree, d = degree - 1;       /* 3, 5 and 7 parts */
    float64x2_t h[NBASIS], q[9], tau[3];
    harmonic_basis_r64(d, x, y, z, h);
    UNROLL for (int k = 0; k < nt; ++k) {
        q[k] = vmulq_n_f64(h[TERMS(d)], p->top[k][0]);
        UNROLL for (int j = 1; j <= d; ++j) q[k] = vfmaq_n_f64(q[k], h[TERMS(d) + j], p->top[k][j]);
        UNROLL for (int j = 0; j < d; ++j) q[k] = vfmaq_n_f64(q[k], h[NEVEN + TERMS(d - 1) + j], p->top[k][d + 1 + j]);
    }
    if (nf == 3) q[5] = vnegq_f64(vaddq_f64(q[0], q[3]));
    if (nf == 5) { q[7] = vnegq_f64(vaddq_f64(q[0], q[3])); q[8] = vnegq_f64(vaddq_f64(q[1], q[5])); }
    UNROLL for (int c = 0; c < 3; ++c) {
        float64x2_t a = vmulq_laneq_f64(m[0], p->tau[c][0], 0), b = vmulq_laneq_f64(m[1], p->tau[c][0], 1);
        UNROLL for (int i = 1; i < 6; ++i) { a = vfmaq_laneq_f64(a, m[2*i], p->tau[c][i], 0); b = vfmaq_laneq_f64(b, m[2*i + 1], p->tau[c][i], 1); }
        tau[c] = vaddq_f64(a, b);
    }
    const float64x2_t v[3] = {vfmsq_f64(vfmsq_f64(vmulq_f64(y, tau[2]), z, tau[1]), x, m[12]),
                              vfmsq_f64(vfmsq_f64(vmulq_f64(z, tau[0]), x, tau[2]), y, m[12]),
                              vfmsq_f64(vfmsq_f64(vmulq_f64(x, tau[1]), y, tau[0]), z, m[12])};
    UNROLL for (int c = 0; c < nf; ++c) {
        const float64x2_t (*g)[7] = p->g[c];
        const int8_t *at = place[nf/2][c];
        float64x2_t a[14];
#define ACC(k, b) do { const float64x2_t *t = g[b]; \
        UNROLL for (int i = 0; i < 6; ++i) { a[2*i] = vfmaq_laneq_f64(a[2*i], h[b], t[i], 0); a[2*i + 1] = vfmaq_laneq_f64(a[2*i + 1], h[b], t[i], 1); } \
        a[12] = vfmaq_laneq_f64(a[12], h[b], t[6], 0); } while (0)
        UNROLL for (int i = 0; i < 7; ++i) { a[2*i] = vdupq_laneq_f64(g[0][i], 0); a[2*i + 1] = vdupq_laneq_f64(g[0][i], 1); }
        UNROLL for (int b = 1; b < TERMS(degree); ++b) ACC(a, b);
        UNROLL for (int b = NEVEN; b < NEVEN + TERMS(d); ++b) ACC(a, b);
#undef ACC
        float64x2_t s[4] = {FMAD(vmulq_f64(a[0], m[0]), q[at[0]], v[0]), FMAD(vmulq_f64(a[1], m[1]), q[at[1]], v[1]),
                            FMAD(vmulq_f64(a[2], m[2]), q[at[2]], v[2]), FMAD(vmulq_f64(a[3], m[3]), a[12], m[12])};
        UNROLL for (int i = 4; i < 12; ++i) s[i & 3] = FMAD(s[i & 3], a[i], m[i]);
        out[c] = vaddq_f64(vaddq_f64(s[0], s[1]), vaddq_f64(s[2], s[3]));
    }
}

int qa4_lap3d_build_fit(const double *sx, const double *snx, const double *sxbd, int32_t nc, const double *rhs, double *f)
{
    if (nc != 1 && nc != 10) return -1;
    return nc == 1 ? harmonic_fit_r64(1, sx, snx, sxbd, rhs, f) : harmonic_fit_r64(10, sx, snx, sxbd, rhs, f);
}

/* Minus phi (s-t) x tau of the DLP's gradient on the panels, for all edges: the
 * polynomials in u through their values at the GL6 nodes, by powers, of
 * -phi s x tau and phi tau. */
typedef struct { float64x2_t g[3][NP_R64][3]; } panel_table_r64;

static void panel_table_at(const ssq_edges_r64 *p, panel_table_r64 *q)
{
    const double *u = panel_gl6_r64.u, a = u[0]*u[0], b = u[1]*u[1], c = u[2]*u[2];
    const double r[3] = {a*b*c, -(a*b + a*c + b*c), a + b + c};     /* u^6 at the nodes is r0 + r1 u^2 + r2 u^4 */
    for (int e = 0; e < 3; ++e) {
        const double (*s)[4] = p->s[e], *f = p->f[e][0];
        float64x2_t w[5][3], v[8][3];                               /* -s x tau, tau by powers, times phi */
#define CROSS(i, j, k, l) (s[i][k]*s[j][l] - s[j][k]*s[i][l])
        UNROLL for (int i = 0; i < 3; ++i) {
            const int i1 = (i + 1)%3, i2 = (i + 2)%3;
            const double n[5] = {CROSS(i2, i1, 0, 1), 2*CROSS(i2, i1, 0, 2), 3*CROSS(i2, i1, 0, 3) + CROSS(i2, i1, 1, 2),
                                 2*CROSS(i2, i1, 1, 3), CROSS(i2, i1, 2, 3)};
            UNROLL for (int k = 0; k < 5; ++k) ((double *)w[k])[i] = n[k];
            UNROLL for (int k = 0; k < 5; ++k) ((double *)w[k])[3 + i] = k < 3 ? (k + 1)*s[i][k + 1] : 0;
        }
#undef CROSS
        UNROLL for (int k = 0; k < 8; ++k)
            UNROLL for (int i = 0; i < 3; ++i) {
                float64x2_t t = vdupq_n_f64(0);
                UNROLL for (int l = 0; l < 4; ++l) if (k - l >= 0 && k - l < 5) t = vfmaq_n_f64(t, w[k - l][i], f[l]);
                v[k][i] = t;
            }
        UNROLL for (int k = 0; k < NP_R64; ++k)
            UNROLL for (int i = 0; i < 3; ++i) q->g[e][k][i] = vfmaq_n_f64(v[k][i], v[6 + (k & 1)][i], r[k/2]);
    }
}

/* The moments m(13) over R of two targets j and j1 and, with q, their sums with it over
 * the moments over R^3 of the pairs with rfc < 4. */
static inline __attribute__((always_inline))
void panel_sum_r64(const ssq_weights_r64 *w, int j, int j1, const panel_table_r64 *q, const float64x2_t t[3], float64x2_t *m, float64x2_t *out)
{
    float64x2_t s[2][6];
    UNROLL for (int i = 0; i < 6; ++i) s[0][i] = s[1][i] = vdupq_n_f64(0);
    UNROLL for (int e = 0; e < 3; ++e) {
        const double *a = w->moments + w->nm*(3*j + e), *b = w->moments + w->nm*(3*j1 + e);
        UNROLL for (int k = 0; k < 4; k += 2) {
            const float64x2_t x = vld1q_f64(a + k), y = vld1q_f64(b + k);
            m[4*e + k] = vzip1q_f64(x, y); m[4*e + k + 1] = vzip2q_f64(x, y);
        }
        if (!q) continue;
        const uint64x2_t on = vcltq_s64(vld1q_lane_s64(w->rfc + 3*j1 + e, vld1q_dup_s64(w->rfc + 3*j + e), 1), vdupq_n_s64(4));
        UNROLL for (int k = 0; k < NP_R64; k += 2) {
            const float64x2_t x = vld1q_f64(a + 4 + k), y = vld1q_f64(b + 4 + k);
            const float64x2_t v[2] = {vreinterpretq_f64_u64(vandq_u64(on, vreinterpretq_u64_f64(vzip1q_f64(x, y)))),
                                      vreinterpretq_f64_u64(vandq_u64(on, vreinterpretq_u64_f64(vzip2q_f64(x, y))))};
            UNROLL for (int l = 0; l < 2; ++l)
                UNROLL for (int c = 0; c < 3; ++c) {
                    s[l][2*c] = vfmaq_laneq_f64(s[l][2*c], v[l], q->g[e][k + l][c], 0);
                    s[l][2*c + 1] = vfmaq_laneq_f64(s[l][2*c + 1], v[l], q->g[e][k + l][c], 1);
                }
        }
    }
    m[12] = vld1q_lane_f64(w->omega + j1, vld1q_dup_f64(w->omega + j), 1);
    if (!q) return;
    UNROLL for (int i = 0; i < 6; ++i) s[0][i] = vaddq_f64(s[0][i], s[1][i]);
    UNROLL for (int c = 0; c < 3; ++c)
        out[c] = vfmsq_f64(FMAD(s[0][c], t[(c + 1)%3], s[0][3 + (c + 2)%3]), t[(c + 2)%3], s[0][3 + (c + 1)%3]);
}

/* 4 pi times the DLP's gradient (3,m), or its Hessian xx, xy, xz, yy, yz, zz
 * (6,m), for phi = f(25). */
static inline __attribute__((always_inline))
void harmonic_derivatives_r64(int rows, int64_t m, const double *tx, const double *sxbd, const double *dsxbd,
                              const double *f, const double *tgl, const ssq_weights_r64 *w, double *out)
{
    enum { MAXF = NFIELD_R64 };
    const int hess = rows == EDGE_HESS, nf = hess ? 5 : 3, degree = hess ? 2 : 3, no = hess ? 6 : 3;
    const int high = w->depth;          /* 0 for the SLP's gradient */
    pthread_once(&edge_once_r64, make_edge_tables_r64);
    ssq_edges_r64 p;
    edge_basis_r64 b;
    harmonic_fields_r64 fields;
    double df[3][NBASIS], ddf[MAXF][NBASIS];
    float64x2_t v[NF_R64][6], turn[5][6];
    harmonic_gradient_r64(f, df);
    if (hess) {
        double d[3][NBASIS];
        harmonic_gradient_r64(df[0], d);
        for (int c = 0; c < 3; ++c) memcpy(ddf[c], d[c], sizeof d[c]);
        harmonic_gradient_r64(df[1], d);
        for (int c = 1; c < 3; ++c) memcpy(ddf[2 + c], d[c], sizeof d[c]);
    }
    edge_basis_at(sxbd, dsxbd, &b);
    edge_functions_r64(&b, f, df, hess ? ddf : 0, v, turn);
    for (int c = 0; c < nf; ++c)
        harmonic_field_r64(degree, hess ? ddf[c] : df[c], &b, hess ? turn[c] : v[4 + c], fields.g[c]);
    harmonic_top_r64(degree, f, &b, &fields, df, hess ? ddf : 0);
    const int panels = !hess && w->moments;
    if (high || !panels) ssq_edges_at(tgl, sxbd, hess ? NF_R64 : 1, v, hess && w->moments ? NP_R64 : 0, &p);
    panel_table_r64 table;
    if (panels && high) panel_table_at(&p, &table);
    for (int64_t j0 = 0; j0 < m; j0 += EDGE_CHUNK) {
        const int n = (int)(m - j0 < EDGE_CHUNK ? m - j0 : EDGE_CHUNK);
        const double *t = tx + 3*j0;
        const ssq_weights_r64 wj = ssq_weights_from(w, j0);
        ssq_moments_r64 q;
        if (high) ssq_moments_at(rows, &p, n, t, &wj, &q);
        else if (!panels) ssq_moments_at(EDGE_ROWS, &p, n, t, &wj, &q);
        for (int j = 0; j < n; j += 2) {
            const int j1 = j + 1 < n ? j + 1 : j;
            const float64x2_t t0 = vld1q_f64(t + 3*j), t1 = vld1q_f64(t + 3*j1);
            const float64x2_t x[3] = {vzip1q_f64(t0, t1), vzip2q_f64(t0, t1), {t[3*j + 2], t[3*j1 + 2]}};
            float64x2_t mk[13], s[MAXF], more[3];
            if (panels) panel_sum_r64(&wj, j, j1, high ? &table : 0, x, mk, more);
            else UNROLL for (int k = 0; k < 13; ++k) mk[k] = vld1q_f64(q.m[k] + j);
            harmonic_sum_r64(nf, degree, &fields, x[0], x[1], x[2], mk, s);
            if (panels && high) UNROLL for (int c = 0; c < 3; ++c) s[c] = vaddq_f64(s[c], more[c]);
            double *o = out + no*(j0 + j), *o1 = out + no*(j0 + j1);
            for (int c = 0; c < nf; ++c) {
                const float64x2_t h = high ? vld1q_f64(q.high[c] + j) : vdupq_n_f64(0);
                s[c] = hess ? vaddq_f64(s[c], h) : vsubq_f64(s[c], h);
                vst1q_lane_f64(o1 + c, s[c], 1); vst1q_lane_f64(o + c, s[c], 0);
            }
            if (hess) { o1[5] = -(o1[0] + o1[3]); o[5] = -(o[0] + o[3]); }
        }
    }
}

/* s and t of ten functions, two per vector: the sums over n terms of x, y
 * times their tables. Twenty sums at once hide the latency of FMLA. */
static inline __attribute__((always_inline))
void rows_sum_r64(int n, const float64x2_t *x, const float64x2_t *y, const float64x2_t (*g)[5], const float64x2_t (*h)[5],
                  float64x2_t *s, float64x2_t *t)
{
    UNROLL for (int i = 0; i < 10; ++i) s[i] = t[i] = vdupq_n_f64(0);
    for (int k = 0; k < n; ++k)
        UNROLL for (int i = 0; i < 5; ++i) {
            s[2*i] = vfmaq_laneq_f64(s[2*i], x[k], g[k][i], 0); s[2*i + 1] = vfmaq_laneq_f64(s[2*i + 1], x[k], g[k][i], 1);
            t[2*i] = vfmaq_laneq_f64(t[2*i], y[k], h[k][i], 0); t[2*i + 1] = vfmaq_laneq_f64(t[2*i + 1], y[k], h[k][i], 1);
        }
}

/* The matrix rows of the SLP, the DLP's or the SLP's gradient (3,10,m) or the
 * DLP's Hessian (6,10,m), times 4 pi, for the functions f(25,10): out sums the
 * terms x of each component, the row of J and the moments in u^k, times the
 * table c of the ten functions, in which the apply's edge functions are cubics
 * in u. The SLP's phi is 0 on the patch, so its gradient drops -phi c/R^3. */
static inline __attribute__((always_inline))
void harmonic_translate_r64(int rows, int64_t m, const double *tx, const double *sxbd, const double *dsxbd,
                            const double *f, const double *tgl, const ssq_weights_r64 *w, double *out)
{
    enum { NS = 10, MAXT = 9 + 12 + 48 + 12 + 1 };
    const int degree = rows == EDGE_ROWS ? 4 : rows == EDGE_HESS_ROWS ? 2 : 3, nf = rows == EDGE_ROWS ? 1 : rows == EDGE_HESS_ROWS ? 5 : 3;
    const int no = nf == 5 ? 6 : nf, nr = TERMS(degree + 1) + TERMS(degree), ns = rows == EDGE_SLPN_ROWS ? 0 : high_sums_r64[rows];
    pthread_once(&edge_once_r64, make_edge_tables_r64);
    ssq_edges_r64 p;
    edge_basis_r64 b;
    float64x2_t table[NFIELD_R64][MAXT][NS/2];
    int from[NFIELD_R64][MAXT], n[NFIELD_R64];          /* the moment of each term: below 13 in m, then in high */
#define MOMENTS(at, v, a) do { float64x2_t k4[2]; \
        for (int e = 0; e < 3; ++e) { edge_cubic_r64(v, e, k4); \
            for (int k = 0; k < 4; ++k) { ((double *)table[c][n[c]])[i] = (a)*((const double *)k4)[k]; from[c][n[c]++] = (at) < 0 ? 4*e + k : 13 + ns*e + (at) + k; } } } while (0)
    if (rows != EDGE_ROWS) edge_basis_at(sxbd, dsxbd, &b);
    for (int i = 0; i < NS; ++i) {
        const double *fi = f + NBASIS*i;
        double df[3][NBASIS], ddf[NFIELD_R64][NBASIS], d[3][NBASIS];
        float64x2_t v[NF_R64][6], turn[5][6];
        if (rows != EDGE_ROWS) harmonic_gradient_r64(fi, df);
        if (rows == EDGE_HESS_ROWS) {
            harmonic_gradient_r64(df[0], d);
            memcpy(ddf[0], d[0], sizeof d);
            harmonic_gradient_r64(df[1], d);
            memcpy(ddf[3], d[1], 2*sizeof *d);
        }
        if (rows != EDGE_ROWS) edge_functions_r64(&b, fi, df, rows == EDGE_HESS_ROWS ? ddf : 0, v, turn);
        for (int c = 0; c < nf; ++c) {
            const double *g = rows == EDGE_ROWS ? fi : rows == EDGE_HESS_ROWS ? ddf[c] : df[c];
            for (int k = 0; k < nr; ++k) ((double *)table[c][k])[i] = g[k < TERMS(degree + 1) ? k : NEVEN + k - TERMS(degree + 1)];
            n[c] = nr;
            if (rows == EDGE_GRAD_ROWS || rows == EDGE_SLPN_ROWS) {
                MOMENTS(-1, v[4 + c], 1);
                if (rows == EDGE_GRAD_ROWS) MOMENTS(4*c, v[0], -1);
            } else if (rows == EDGE_HESS_ROWS) {
                const int a = hess_ix[c], j = hess_iy[c];
                const double half = a == j ? 1 : 0.5;
                MOMENTS(-1, turn[c], 1);
                MOMENTS(4*j, v[1 + a], -half);
                MOMENTS(12 + 4*j, v[4 + a], half);
                if (a != j) {
                    MOMENTS(4*a, v[1 + j], -half);
                    MOMENTS(12 + 4*a, v[4 + j], half);
                }
                MOMENTS(24 + 4*c, v[0], -1);
            }
        }
    }
#undef MOMENTS
    for (int c = 0; c < nf; ++c)        /* an even number of terms */
        if (n[c] & 1) { memset(table[c][n[c]], 0, sizeof table[c][0]); from[c][n[c]++] = 0; }
    ssq_edges_at(tgl, sxbd, 0, 0, ns && w->moments ? NP_R64 : 0, &p);
    for (int64_t j0 = 0; j0 < m; j0 += EDGE_CHUNK) {
        const int nt = (int)(m - j0 < EDGE_CHUNK ? m - j0 : EDGE_CHUNK);
        const double *t = tx + 3*j0;
        const ssq_weights_r64 wj = ssq_weights_from(w, j0);
        ssq_moments_r64 q;
        ssq_moments_at(ns ? rows : EDGE_ROWS, &p, nt, t, &wj, &q);
        for (int j = 0; j < nt; j += 2) {
            const int j1 = j + 1 < nt ? j + 1 : j;
            const float64x2_t x[3] = {{t[3*j], t[3*j1]}, {t[3*j + 1], t[3*j1 + 1]}, {t[3*j + 2], t[3*j1 + 2]}};
            float64x2_t mk[13 + 132], row[NBASIS];
            for (int k = 0; k < 13; ++k) mk[k] = vld1q_f64(q.m[k] + j);
            for (int k = 0; k < 3*ns; ++k) mk[13 + k] = vld1q_f64(q.high[k] + j);
            float64x2_t wk[12];
            node_weights_r64(mk, wk);
            harmonic_row_r64(degree, x, sxbd, dsxbd, wk, mk[12], row);
            float64x2_t a[NFIELD_R64][MAXT], s[NFIELD_R64 + 1][NS];
            for (int c = 0; c < nf; ++c) {
                for (int k = 0; k < nr; ++k) a[c][k] = row[k < TERMS(degree + 1) ? k : NEVEN + k - TERMS(degree + 1)];
                for (int k = nr; k < n[c]; ++k) a[c][k] = mk[from[c][k]];
            }
            for (int c = 0; c < nf; c += 2) {
                if (c + 1 < nf && n[c] == n[c + 1]) { rows_sum_r64(n[c], a[c], a[c + 1], table[c], table[c + 1], s[c], s[c + 1]); continue; }
                for (int l = c; l < nf && l < c + 2; ++l) {
                    float64x2_t more[NS];
                    const int h = n[l]/2;
                    rows_sum_r64(h, a[l], a[l] + h, table[l], table[l] + h, s[l], more);
                    UNROLL for (int i = 0; i < NS; ++i) s[l][i] = vaddq_f64(s[l][i], more[i]);
                }
            }
            for (int c = 0; c < nf; ++c) {
                double *o = out + no*NS*(j0 + j) + c, *o1 = out + no*NS*(j0 + j1) + c;
                for (int i = 0; i < NS; ++i) { vst1q_lane_f64(o1 + no*i, s[c][i], 1); vst1q_lane_f64(o + no*i, s[c][i], 0); }
            }
            if (nf == 5)
                for (int l = 0; l < 2; ++l)
                    for (int i = 0; i < NS; ++i) { double *o = out + 6*(NS*(j0 + (l ? j1 : j)) + i); o[5] = -(o[0] + o[3]); }
        }
    }
}

/* The sums of the moments of n targets with G and l of nf DLPs, G by its
 * terms 1, x, y, z, x^2-z^2, y^2-z^2, xy, xz, yz and t x v(t). The last three
 * hold tau alone, the same in each DLP: they are summed once. */
static inline __attribute__((always_inline))
void quaternion_sum_r64(const int nf, const edge_patch_r64 *p, int n, const double *tx, const double (*moments)[EDGE_CHUNK + 4], double *value)
{
#define E3(a, b, c, d) vfmaq_n_f64(vfmaq_n_f64(vfmaq_n_f64(vdupq_n_f64(a), x, b), y, c), z, d)
#define DOT3(a, b, c, d) FMAD(FMAD(FMAD(a, b, x), c, y), d, z)
    for (int j = 0; j < n; j += 2) {
        const int j1 = j + 1 < n ? j + 1 : j;
        const float64x2_t t0 = vld1q_f64(tx + 3*j), t1 = vld1q_f64(tx + 3*j1);
        const float64x2_t x = vzip1q_f64(t0, t1), y = vzip2q_f64(t0, t1), z = {tx[3*j + 2], tx[3*j1 + 2]};
        const float64x2_t zz = vmulq_f64(z, z), omega = vld1q_f64(moments[12] + j);
        const float64x2_t h[8] = {x, y, z, vsubq_f64(vmulq_f64(x, x), zz), vsubq_f64(vmulq_f64(y, y), zz),
                                  vmulq_f64(x, y), vmulq_f64(x, z), vmulq_f64(y, z)};
        float64x2_t m[12], tau[3], out[3];
        UNROLL for (int k = 0; k < 12; ++k) m[k] = vld1q_f64(moments[k] + j);
        UNROLL for (int b = 0; b < 3; ++b) {
            float64x2_t v = vmulq_laneq_f64(m[0], p->g[0][9 + b], 0);
            UNROLL for (int k = 1; k < 12; ++k) v = k & 1 ? vfmaq_laneq_f64(v, m[k], p->g[k/2][9 + b], 1) : vfmaq_laneq_f64(v, m[k], p->g[k/2][9 + b], 0);
            tau[b] = v;
        }
        UNROLL for (int c = 0; c < nf; ++c) {
            const double *l1 = p[c].l1, *sm = p[c].s2, *em = p[c].e3;
            const double exzz = -(em[0] + em[3]), eyzz = -(em[1] + em[5]);
            const float64x2_t mxx = E3(sm[0], em[0], em[1], em[2]), mxy = E3(sm[1], em[1], em[3], em[4]);
            const float64x2_t myy = E3(sm[3], em[3], em[5], em[6]), mxz = E3(sm[2], em[2], em[4], exzz);
            const float64x2_t myz = E3(sm[4], em[4], em[6], eyzz), mzz = vaddq_f64(mxx, myy);
            const float64x2_t vx = DOT3(vdupq_n_f64(l1[0]), mxx, mxy, mxz), vy = DOT3(vdupq_n_f64(l1[1]), mxy, myy, myz);
            const float64x2_t vz = vfmsq_f64(FMAD(FMAD(vdupq_n_f64(l1[2]), mxz, x), myz, y), mzz, z);
            const float64x2_t l = DOT3(vdupq_n_f64(p[c].l0), vx, vy, vz);
            const float64x2_t cx = vfmsq_f64(vmulq_f64(y, vz), z, vy), cy = vfmsq_f64(vmulq_f64(z, vx), x, vz), cz = vfmsq_f64(vmulq_f64(x, vy), y, vx);
            float64x2_t g[12];
            UNROLL for (int k = 0; k < 12; ++k) g[k] = k & 1 ? vdupq_laneq_f64(p[c].g[k/2][0], 1) : vdupq_laneq_f64(p[c].g[k/2][0], 0);
            UNROLL for (int b = 0; b < 8; ++b)
                UNROLL for (int k = 0; k < 6; ++k) {
                    const float64x2_t t = p[c].g[k][1 + b];
                    g[2*k] = vfmaq_laneq_f64(g[2*k], h[b], t, 0); g[2*k + 1] = vfmaq_laneq_f64(g[2*k + 1], h[b], t, 1);
                }
            float64x2_t s[4] = {vmulq_f64(l, omega), vmulq_f64(cx, tau[0]), vmulq_f64(cy, tau[1]), vmulq_f64(cz, tau[2])};
            UNROLL for (int k = 0; k < 12; ++k) s[k & 3] = FMAD(s[k & 3], g[k], m[k]);
            out[c] = vaddq_f64(vaddq_f64(s[0], s[1]), vaddq_f64(s[2], s[3]));
        }
        UNROLL for (int c = 0; c < nf; ++c) { vst1q_lane_f64(value + nf*j1 + c, out[c], 1); vst1q_lane_f64(value + nf*j + c, out[c], 0); }
    }
#undef E3
#undef DOT3
}

/* 4 pi times the SLP of the density behind f(25,nc), nc = 1 or 10: J. */
int qa4_lap3dslp_translate_edge_integrand(int64_t m, const double *tx, const double *sxbd, const double *dsxbd, int32_t nc,
                             const double *f, const double *tgl, const double *w1, const double *omega, int64_t nm,
                             const double *moments, double *pot)
{
    if (nc != 1 && nc != 10) return 1;
    const ssq_weights_r64 w = {.w1 = w1, .omega = omega, .moments = moments, .nm = (int)nm};
    if (nc != 1) { harmonic_translate_r64(EDGE_ROWS, m, tx, sxbd, dsxbd, f, tgl, &w, pot); return 0; }
    pthread_once(&edge_once_r64, make_edge_tables_r64);
    ssq_edges_r64 p;
    edge_basis_r64 b;
    harmonic_fields_r64 fields;
    edge_basis_at(sxbd, dsxbd, &b);
    harmonic_field_r64(4, f, &b, 0, fields.g[0]);
    harmonic_top_r64(4, f, &b, &fields, 0, 0);
    if (!moments) ssq_edges_at(tgl, sxbd, 0, 0, 0, &p);
    for (int64_t j0 = 0; j0 < m; j0 += EDGE_CHUNK) {
        const int n = (int)(m - j0 < EDGE_CHUNK ? m - j0 : EDGE_CHUNK);
        const double *t = tx + 3*j0;
        const ssq_weights_r64 wj = ssq_weights_from(&w, j0);
        ssq_moments_r64 q;
        ssq_moments_at(EDGE_ROWS, &p, n, t, &wj, &q);
        for (int j = 0; j < n; j += 2) {
            const int j1 = j + 1 < n ? j + 1 : j;
            float64x2_t mk[13], s;
            for (int k = 0; k < 13; ++k) mk[k] = vld1q_f64(q.m[k] + j);
            harmonic_sum_r64(1, 4, &fields, (float64x2_t){t[3*j], t[3*j1]}, (float64x2_t){t[3*j + 1], t[3*j1 + 1]},
                             (float64x2_t){t[3*j + 2], t[3*j1 + 2]}, mk, &s);
            vst1q_lane_f64(pot + j0 + j1, s, 1); vst1q_lane_f64(pot + j0 + j, s, 0);
        }
    }
    return 0;
}

/* The DLP's gradient (3,nc,m) and Hessian (6,nc,m) for phi = f(25,nc);
 * without correction the gradient of the SLP behind f. */
int qa4_lap3ddlpn_translate_edge_integrand(int64_t m, const double *tx, const double *sxbd, const double *dsxbd, int32_t nc,
                              const double *f, const double *tgl, const int64_t *rfc, const double *troot,
                              const double *correction, const double *w1, const double *omega, const double *moments, double *grad)
{
    if (nc != 1 && nc != 10) return 1;
    int64_t next[3];
    const ssq_weights_r64 w = {correction != 0, rfc, troot, correction, w1, omega, moments, correction ? 4 + NP_R64 : 4, next};
    if (moments && correction) ssq_first(rfc, m, next);
    if (nc == 1) harmonic_derivatives_r64(EDGE_GRAD, m, tx, sxbd, dsxbd, f, tgl, &w, grad);
    else if (!correction) harmonic_translate_r64(EDGE_SLPN_ROWS, m, tx, sxbd, dsxbd, f, tgl, &w, grad);
    else harmonic_translate_r64(EDGE_GRAD_ROWS, m, tx, sxbd, dsxbd, f, tgl, &w, grad);
    return 0;
}

int qa4_lap3ddlpnn_translate_edge_integrand(int64_t m, const double *tx, const double *sxbd, const double *dsxbd, int32_t nc,
                               const double *f, const double *tgl, const int64_t *rfc, const double *troot,
                               const double *correction, const double *w1, const double *omega, const double *moments, double *hess)
{
    if (nc != 1 && nc != 10) return 1;
    int64_t next[3];
    const ssq_weights_r64 w = {2, rfc, troot, correction, w1, omega, moments, 4 + 2*NP_R64, next};
    if (moments) ssq_first(rfc, m, next);
    if (nc == 1) harmonic_derivatives_r64(EDGE_HESS, m, tx, sxbd, dsxbd, f, tgl, &w, hess);
    else harmonic_translate_r64(EDGE_HESS_ROWS, m, tx, sxbd, dsxbd, f, tgl, &w, hess);
    return 0;
}

/* The scalar part (nc,m) of the edge sum for a(4,10,nc), the DLP, or its
 * vector part (3,nc,m), the SLPn: for nc = 1 the DLPs of a or of -a e_c,
 * else from the rows. */
static inline __attribute__((always_inline))
void quaternion_integration_r64(const int slpn, int64_t m, const double *tx, const double *sxbd, const double *dsxbd, int32_t nc,
                                const double *a, const int32_t *harmonic_index, const double *harmonic_value,
                                const int32_t *adjoint_first, const int32_t *adjoint_term, const double *adjoint_value,
                                const double *tgl, const double *w1, const double *omega, const double *moments, double *value)
{
    enum { NS = 10 };
    const int nf = slpn ? 3 : 1;
    const ssq_weights_r64 w = {.w1 = w1, .omega = omega, .moments = moments, .nm = 4};
    pthread_once(&edge_once_r64, make_edge_tables_r64);
    ssq_edges_r64 p;
    edge_patch_r64 field[3];
    double slope[ROWS_NB][16];
    if (!moments) ssq_edges_at(tgl, sxbd, 0, 0, 0, &p);
    if (nc == 1) {
        edge_slopes_r64 slopes;
        edge_slopes_at(sxbd, dsxbd, &slopes);
        edge_patch_setup_r64(nf, &slopes, a, harmonic_index, harmonic_value, field);
    } else
        for (int b = 0; b < ROWS_NB; ++b) harmonic_slopes(sxbd + 3*b, dsxbd + 3*b, slope[b]);
    for (int64_t j0 = 0; j0 < m; j0 += EDGE_CHUNK) {
        const int n = (int)(m - j0 < EDGE_CHUNK ? m - j0 : EDGE_CHUNK);
        const ssq_weights_r64 wj = ssq_weights_from(&w, j0);
        ssq_moments_r64 q;
        ssq_moments_at(EDGE_ROWS, &p, n, tx + 3*j0, &wj, &q);
        if (nc == 1) quaternion_sum_r64(nf, field, n, tx + 3*j0, q.m, value + nf*j0);
        else quaternion_rows_r64(slpn, n, tx + 3*j0, q.m, sxbd, dsxbd, slope, adjoint_first, adjoint_term, adjoint_value, a, value + nf*NS*j0);
    }
}

int qa4_lap3ddlp_translate_edge_integrand(int64_t m, const double *tx, const double *sxbd, const double *dsxbd, int32_t nc,
                             const double *a, const int32_t *harmonic_index, const double *harmonic_value,
                             const int32_t *adjoint_first, const int32_t *adjoint_term, const double *adjoint_value,
                             const double *tgl, const double *w1, const double *omega, const double *moments, double *pot)
{
    if (nc != 1 && nc != 10) return 1;
    quaternion_integration_r64(0, m, tx, sxbd, dsxbd, nc, a, harmonic_index, harmonic_value, adjoint_first, adjoint_term,
                               adjoint_value, tgl, w1, omega, moments, pot);
    return 0;
}

int qa4_lap3dslpn_translate_edge_integrand(int64_t m, const double *tx, const double *sxbd, const double *dsxbd, int32_t nc,
                              const double *a, const int32_t *harmonic_index, const double *harmonic_value,
                              const int32_t *adjoint_first, const int32_t *adjoint_term, const double *adjoint_value,
                              const double *tgl, const double *w1, const double *omega, const double *moments, double *grad)
{
    if (nc != 1 && nc != 10) return 1;
    quaternion_integration_r64(1, m, tx, sxbd, dsxbd, nc, a, harmonic_index, harmonic_value, adjoint_first, adjoint_term,
                               adjoint_value, tgl, w1, omega, moments, grad);
    return 0;
}

/* ======== Stokes ======== */

/* The integrals over 1/R of u^k by edge and the solid angle, m(13), and the
 * terms over R^3 and R^5 of n targets: for one density their sums (3), for
 * the matrix by the cubics L_k that are 1 at one GL4 node. The matrix's take
 * for the DLP and DLPn the 3 x 3 block (i,c) of a density e_c L_k, then for
 * the SLPn and DLPn the vectors a.r r L_k/R^3 and a.r c L_k/R^3. */
enum { HIGH = 15 };
typedef struct {
    double m[13][EDGE_CHUNK + 4], high[NB*HIGH][EDGE_CHUNK + 4];
} sto3d_moments;
typedef struct { ssq_edges_r64 p; double cubic[NN_R64][4], q[3][NN_R64][5]; } sto3d_edges;   /* q = tau x f, 2 p and 2 s at the nodes */

/* The nodes of the panels' rule: the DLPn's numerators over R^5 are of higher
 * degree. */
INLINE int sto3d_panel(int ikernel) { return ikernel == STO_DLPN ? NP_DLPN_R64 : NP_R64; }
INLINE int sto3d_block(int ikernel) { return ikernel == STO_DLP || ikernel == STO_DLPN ? 9 : 0; }
INLINE int sto3d_high(const int rows, int ikernel)
{
    if (ikernel == STO_SLP) return 0;
    return rows ? sto3d_block(ikernel) + (ikernel == STO_DLP ? 0 : 6) : 3;
}

static void sto3d_edges_at(const double *tgl, const double *sxbd, int nv, const double *v, int panels, sto3d_edges *q)
{
    const int nodes = NQ + panels;
    float64x2_t f[5][6];
    for (int c = 0; c < nv; ++c)
        for (int i = 0; i < 6; ++i) f[c][i] = (float64x2_t){v[10*i + c], v[10*i + 5 + c]};
    ssq_edges_at(tgl, sxbd, nv, (const float64x2_t (*)[6])f, panels, &q->p);
    for (int j = 0; j < nodes; ++j)
        for (int k = 0; k < 4; ++k) {
            const double *u = q->p.u[j], *a = (const double *)cubic_r64[k];
            q->cubic[j][k] = a[0] + a[1]*u[1] + a[2]*u[2] + a[3]*u[3];
        }
    if (nv == 5)
        for (int e = 0; e < 3; ++e)
            for (int k = 0; k < nodes; ++k) {
                const double *tau = q->p.tau[e][k], *h = q->p.fnode[e][k];
                for (int i = 0; i < 3; ++i) q->q[e][k][i] = tau[(i + 1)%3]*h[(i + 2)%3] - tau[(i + 2)%3]*h[(i + 1)%3];
                q->q[e][k][3] = 2*h[3]; q->q[e][k][4] = 2*h[4];
            }
}

INLINE float64x2_t dot3(const float64x2_t *a, const float64x2_t *b) { return FMAD(FMAD(vmulq_f64(a[0], b[0]), a[1], b[1]), a[2], b[2]); }
INLINE pair_c64 rdot3(const float64x2_t *a, const pair_c64 *b)
{
    return (pair_c64){FMAD(FMAD(vmulq_f64(a[0], b[0].re), a[1], b[1].re), a[2], b[2].re),
                      FMAD(FMAD(vmulq_f64(a[0], b[0].im), a[1], b[1].im), a[2], b[2].im)};
}
INLINE pair_c64 cneg(pair_c64 a) { return (pair_c64){vnegq_f64(a.re), vnegq_f64(a.im)}; }
INLINE pair_c64 cmla(pair_c64 s, pair_c64 a, pair_c64 b)
{
    return (pair_c64){vfmsq_f64(FMAD(s.re, a.re, b.re), a.im, b.im), FMAD(FMAD(s.im, a.re, b.im), a.im, b.re)};
}

/* The terms at node k of edge e for the weights v3 of 1/R^3 and v5 of 6/R^5. */
INLINE void sto3d_node(const int rows, const int ikernel, const sto3d_edges *g, int e, int k, const float64x2_t *a,
                       const float64x2_t *r, float64x2_t v3, float64x2_t v5, float64x2_t *high)
{
    const double *tau = g->p.tau[e][k], *f = g->p.fnode[e][k];
    float64x2_t c[3], ar = v3, a5 = v5, w[HIGH];
    UNROLL for (int i = 0; i < 3; ++i) c[i] = vfmsq_n_f64(vmulq_n_f64(r[(i + 1)%3], tau[(i + 2)%3]), r[(i + 2)%3], tau[(i + 1)%3]);
    if (ikernel != STO_DLP) { const float64x2_t s = dot3(a, r); ar = vmulq_f64(v3, s); a5 = vmulq_f64(v5, s); }
    if (!rows) {
        if (ikernel == STO_DLP) {
            const float64x2_t s = vmulq_f64(v3, vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(r[0], f[0]), r[1], f[1]), r[2], f[2]));
            UNROLL for (int i = 0; i < 3; ++i) high[i] = vfmsq_f64(high[i], s, c[i]);
            return;
        }
        if (ikernel == STO_SLPN) {
            const float64x2_t s = vmulq_n_f64(ar, f[0]), t = vmulq_n_f64(ar, f[1]);
            UNROLL for (int i = 0; i < 3; ++i) high[i] = FMAD(vfmsq_f64(high[i], s, r[i]), t, c[i]);
            return;
        }
        const double *q = g->q[e][k];
        const float64x2_t aq = vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(a[0], q[0]), a[1], q[1]), a[2], q[2]);
        const float64x2_t af = vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(a[0], f[0]), a[1], f[1]), a[2], f[2]);
        const float64x2_t rq = vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(r[0], q[0]), r[1], q[1]), r[2], q[2]);
        const float64x2_t ac = vmulq_f64(v3, dot3(a, c));
        const float64x2_t kr = vfmsq_f64(vfmsq_n_f64(vmulq_f64(v3, aq), ar, q[3]), a5, rq);
        const float64x2_t kc = vfmsq_f64(vmulq_n_f64(ar, q[4]), v3, af);
        UNROLL for (int i = 0; i < 3; ++i) high[i] = vfmsq_n_f64(vfmaq_n_f64(FMAD(FMAD(high[i], kr, r[i]), kc, c[i]), ar, q[i]), ac, f[i]);
        return;
    }
    const int nb = sto3d_block(ikernel);
    if (ikernel == STO_DLP)
        UNROLL for (int j = 0; j < 3; ++j) { const float64x2_t s = vnegq_f64(vmulq_f64(v3, r[j])); UNROLL for (int i = 0; i < 3; ++i) w[3*j + i] = vmulq_f64(s, c[i]); }
    if (ikernel == STO_DLPN) {
        /* a.r tau x e_c + (a x tau)_c r - a.c e_c - a_c c - 6 a.r c_c r/R^2 */
        const float64x2_t ac = vmulq_f64(v3, dot3(a, c));
        UNROLL for (int j = 0; j < 3; ++j) {
            const int j1 = (j + 1)%3, j2 = (j + 2)%3;
            const float64x2_t kr = vfmsq_f64(vmulq_f64(v3, vfmsq_n_f64(vmulq_n_f64(a[j1], tau[j2]), a[j2], tau[j1])), a5, c[j]), kc = vmulq_f64(v3, a[j]);
            UNROLL for (int i = 0; i < 3; ++i) w[3*j + i] = vfmsq_f64(vmulq_f64(kr, r[i]), kc, c[i]);
            w[3*j + j] = vsubq_f64(w[3*j + j], ac);
            w[3*j + j1] = vfmaq_n_f64(w[3*j + j1], ar, tau[j2]);
            w[3*j + j2] = vfmsq_n_f64(w[3*j + j2], ar, tau[j1]);
        }
    }
    if (ikernel != STO_DLP) UNROLL for (int i = 0; i < 3; ++i) { w[nb + i] = vmulq_f64(ar, r[i]); w[nb + 3 + i] = vmulq_f64(ar, c[i]); }
    const int ns = sto3d_high(1, ikernel);
    const float64x2_t l0 = vld1q_f64(g->cubic[k]), l1 = vld1q_f64(g->cubic[k] + 2);
    UNROLL for (int i = 0; i < ns; ++i) {
        high[i] = vfmaq_laneq_f64(high[i], w[i], l0, 0); high[ns + i] = vfmaq_laneq_f64(high[ns + i], w[i], l0, 1);
        high[2*ns + i] = vfmaq_laneq_f64(high[2*ns + i], w[i], l1, 0); high[3*ns + i] = vfmaq_laneq_f64(high[3*ns + i], w[i], l1, 1);
    }
}

/* The remainders at a root pair of edge e for the targets id[0] and id[1],
 * with the moments at. */
INLINE void sto3d_remainder(const int rows, const int ikernel, const sto3d_edges *g, int e, const int *id, const int64_t *at, const double *tnx,
                            const ssq_weights_r64 *w, const ssq_root_r64 *o, sto3d_moments *q)
{
    const int depth = w->depth, ns = sto3d_high(rows, ikernel), nb = sto3d_block(ikernel), j = id[0], j1 = id[1];
    const double *ka = w->correction + 2*depth*at[0], *kb = w->correction + 2*depth*at[1];
    const pair_c64 c3 = {{ka[0], kb[0]}, {ka[1], kb[1]}}, k3 = cmul(c3, o->g), *r = o->r, *t = o->t;
    float64x2_t a[3], sum[4*HIGH];
    pair_c64 c[3], ar = k3, at1 = k3, s2[3], cp[3], k0 = k3, k1 = k3;
    ccross(r, t, c);
    if (ikernel != STO_DLP) {
        UNROLL for (int i = 0; i < 3; ++i) a[i] = (float64x2_t){tnx[3*j + i], tnx[3*j1 + i]};
        ar = rdot3(a, r);
    }
    if (ikernel == STO_DLPN) {
        /* k0 and k1 of -6/R^5 */
        const pair_c64 c5 = {{ka[2], kb[2]}, {ka[3], kb[3]}};
        ssq_fifth_r64(&g->p, e, o, c3, c5, s2, &k0, &k1);
        k0 = cscale(k0, vdupq_n_f64(-4)); k1 = cscale(k1, vdupq_n_f64(-4));
        at1 = rdot3(a, t);
    }
    if (!rows) {
        pair_c64 f[5];
        const int nv = ikernel == STO_DLP ? 3 : ikernel == STO_SLPN ? 2 : 5;
        UNROLL for (int i = 0; i < nv; ++i) f[i] = cubic_at(g->p.f[e][i], o);
        if (ikernel == STO_DLP) {
            const pair_c64 s = cmul(k3, cdot(r, f));
            UNROLL for (int i = 0; i < 3; ++i) sum[i] = vnegq_f64(cmul_im(s, c[i]));
        } else if (ikernel == STO_SLPN) {
            const pair_c64 s = cmul(k3, ar), sp = cmul(s, f[0]), sn = cmul(s, f[1]);
            UNROLL for (int i = 0; i < 3; ++i) sum[i] = vsubq_f64(cmul_im(sn, c[i]), cmul_im(sp, r[i]));
        } else {
            /* r.(t x f) = c.f, and its slope c'.f+c.f', c' = r x s2 */
            pair_c64 tf[3], df[3];
            UNROLL for (int i = 0; i < 3; ++i) df[i] = cubic_slope_at(g->p.f[e][i], o);
            ccross(t, f, tf);
            ccross(r, s2, cp);
            const pair_c64 rq = cdot(c, f), s = cmul(k3, ar), arq = cmul(ar, rq), two = cadd(s, s);
            const pair_c64 kt = cmul(k1, arq), kac = cmul(k3, rdot3(a, c));
            pair_c64 kr = csub(cmul(k3, rdot3(a, tf)), cmul(two, f[3]));
            kr = cmla(kr, k0, arq);
            kr = cmla(kr, k1, cmla(cmul(at1, rq), ar, cadd(cdot(cp, f), cdot(c, df))));
            const pair_c64 kc = csub(cmul(two, f[4]), cmul(k3, rdot3(a, f)));
            UNROLL for (int i = 0; i < 3; ++i) {
                sum[i] = FMAD(FMAD(cmul_im(kr, r[i]), kc.re, c[i].im), kc.im, c[i].re);
                sum[i] = FMAD(FMAD(sum[i], kt.re, t[i].im), kt.im, t[i].re);
                sum[i] = FMAD(FMAD(sum[i], s.re, tf[i].im), s.im, tf[i].re);
                sum[i] = vfmsq_f64(vfmsq_f64(sum[i], kac.re, f[i].im), kac.im, f[i].re);
            }
        }
    } else {
        pair_c64 v[HIGH], dv[9], L[4], dL[4];
        UNROLL for (int k = 0; k < 4; ++k) L[k] = cubic_at((const double *)cubic_r64[k], o);
        if (ikernel == STO_DLPN) UNROLL for (int k = 0; k < 4; ++k) dL[k] = cubic_slope_at((const double *)cubic_r64[k], o);
        if (ikernel == STO_DLP) UNROLL for (int h = 0; h < 3; ++h) { const pair_c64 s = cneg(cmul(k3, r[h])); UNROLL for (int i = 0; i < 3; ++i) v[3*h + i] = cmul(s, c[i]); }
        if (ikernel == STO_DLPN) {
            ccross(r, s2, cp);
            const pair_c64 s = cmul(k3, ar), kac = cmul(k3, rdot3(a, c)), k0r = cmul(k0, ar), k1r = cmul(k1, ar), k1t = cmul(k1, at1);
            UNROLL for (int h = 0; h < 3; ++h) {
                const int h1 = (h + 1)%3, h2 = (h + 2)%3;
                const pair_c64 cross = {vfmsq_f64(vmulq_f64(a[h1], t[h2].re), a[h2], t[h1].re), vfmsq_f64(vmulq_f64(a[h1], t[h2].im), a[h2], t[h1].im)};
                const pair_c64 kc = cscale(k3, a[h]), slope = cmul(k1r, c[h]);
                pair_c64 kr = cmla(cmul(k3, cross), k0r, c[h]);
                kr = cmla(cmla(kr, k1t, c[h]), k1r, cp[h]);
                UNROLL for (int i = 0; i < 3; ++i) {
                    v[3*h + i] = csub(cmla(cmul(kr, r[i]), slope, t[i]), cmul(kc, c[i]));
                    dv[3*h + i] = cmul(slope, r[i]);
                }
                v[3*h + h] = csub(v[3*h + h], kac);
                v[3*h + h1] = cadd(v[3*h + h1], cmul(s, t[h2]));
                v[3*h + h2] = csub(v[3*h + h2], cmul(s, t[h1]));
            }
        }
        if (ikernel != STO_DLP) {
            const pair_c64 s = cmul(k3, ar);
            UNROLL for (int i = 0; i < 3; ++i) { v[nb + i] = cmul(s, r[i]); v[nb + 3 + i] = cmul(s, c[i]); }
        }
        UNROLL for (int k = 0; k < 4; ++k)
            UNROLL for (int i = 0; i < ns; ++i) {
                sum[ns*k + i] = cmul_im(v[i], L[k]);
                if (ikernel == STO_DLPN && i < 9) sum[ns*k + i] = vaddq_f64(sum[ns*k + i], cmul_im(dv[i], dL[k]));
            }
    }
    ssq_add(rows ? 4*ns : ns, q->high + (rows ? 4*ns*e : 0), j, j1, sum);
}

/* The terms over R^3 and R^5 of n targets with moments, but for the
 * remainders of the pairs in root: at the GL5 nodes for the pairs with rfc 4,
 * else at the panels' nodes with the weights of the moments. */
INLINE void sto3d_panels_at(const int rows, const int ikernel, const sto3d_edges *g, int n, const double *tx, const double *tnx,
                            const ssq_weights_r64 *w, sto3d_moments *q, ssq_list_r64 *root)
{
    const int ns = sto3d_high(rows, ikernel), total = rows ? 4*ns : ns, np = sto3d_panel(ikernel);
    for (int k = 0; k < (rows ? 3*total : total); ++k) memset(q->high[k], 0, n*sizeof q->high[k][0]);
    for (int e = 0; e < 3; ++e) {
        ssq_list_r64 swap, panel;
        ssq_lists(w, e, n, &swap, &panel, root + e);
        double (*out)[EDGE_CHUNK + 4] = q->high + (rows ? total*e : 0);
#define PAIR(l) const int j = (l).id[i], j1 = (l).id[i + 1]; const double *ta = tx + 3*j, *tb = tx + 3*j1; \
        const float64x2_t t[3] = {{ta[0], tb[0]}, {ta[1], tb[1]}, {ta[2], tb[2]}}; \
        float64x2_t r[3], a[3], high[4*HIGH]; UNROLL for (int k = 0; k < total; ++k) high[k] = vdupq_n_f64(0); \
        if (ikernel != STO_DLP) UNROLL for (int c = 0; c < 3; ++c) a[c] = (float64x2_t){tnx[3*j + c], tnx[3*j1 + c]}
        for (int i = 0; i < swap.n; i += 2) {
            PAIR(swap);
            float64x2_t w1[NQ];
            ssq_node_weights(w->w1 + NQ*swap.at[i], w->w1 + NQ*swap.at[i + 1], w1);
            UNROLL for (int k = 0; k < NQ; ++k) {
                UNROLL for (int c = 0; c < 3; ++c) r[c] = vsubq_f64(vdupq_n_f64(g->p.x[e][k][c]), t[c]);
                const float64x2_t r2 = vmaxq_f64(dot3(r, r), vdupq_n_f64(g->p.least[e][k])), i2 = vdivq_f64(vdupq_n_f64(1), r2);
                const float64x2_t v3 = vmulq_f64(vmulq_f64(w1[k], vmulq_f64(vsqrtq_f64(r2), i2)), i2);
                sto3d_node(rows, ikernel, g, e, k, a, r, v3, vmulq_f64(v3, vmulq_n_f64(i2, 6)), high);
            }
            ssq_add(total, out, j, j1, high);
        }
        for (int i = 0; i < panel.n; i += 2) {
            PAIR(panel);
            const double *ma = w->moments + w->nm*(3*j + e) + 4, *mb = w->moments + w->nm*(3*j1 + e) + 4;
            float64x2_t v3[NP_DLPN_R64], v5[NP_DLPN_R64];
            ssq_panel_weights(np, ma, mb, v3);
            if (ikernel == STO_DLPN) ssq_panel_weights(np, ma + np, mb + np, v5);
            UNROLL for (int k = 0; k < np; ++k) {
                UNROLL for (int c = 0; c < 3; ++c) r[c] = vsubq_f64(vdupq_n_f64(g->p.x[e][NQ + k][c]), t[c]);
                sto3d_node(rows, ikernel, g, e, NQ + k, a, r, v3[k], ikernel == STO_DLPN ? vmulq_n_f64(v5[k], 6) : v3[k], high);
            }
            ssq_add(total, out, j, j1, high);
        }
#undef PAIR
    }
}

INLINE void sto3d_moments_at(const int rows, const int ikernel, const sto3d_edges *g, int n, const double *tx, const double *tnx,
                             const ssq_weights_r64 *w, sto3d_moments *q)
{
    const int ns = sto3d_high(rows, ikernel), total = rows ? 4*ns : ns;
    ssq_list_r64 list[3];               /* the targets with a remainder, by edge */
    list[0].n = list[1].n = list[2].n = 0;
    if (w->moments) {
        ssq_first_moments(n, w, q->m);
        if (!ns) return;
        sto3d_panels_at(rows, ikernel, g, n, tx, tnx, w, q, list);
    } else for (int j = 0; j < n; j += 2) {
        const int j1 = j + 1 < n ? j + 1 : j;
        const float64x2_t t0 = vld1q_f64(tx + 3*j), t1 = vld1q_f64(tx + 3*j1);
        const float64x2_t t[3] = {vzip1q_f64(t0, t1), vzip2q_f64(t0, t1), {tx[3*j + 2], tx[3*j1 + 2]}};
        float64x2_t high[4*HIGH], a[3];
        if (ns && ikernel != STO_DLP) UNROLL for (int i = 0; i < 3; ++i) a[i] = (float64x2_t){tnx[3*j + i], tnx[3*j1 + i]};
        UNROLL for (int e = 0; e < 3; ++e) {
            float64x2_t w1[NQ], m[4];
            ssq_node_weights(w->w1 + NQ*(3*j + e), w->w1 + NQ*(3*j1 + e), w1);
            if (ns) {
                ssq_list_add(list + e, j, 3*j + e, w->rfc[3*j + e] == 4 && w->troot[2*(3*j + e) + 1] != 0);
                ssq_list_add(list + e, j1, 3*j1 + e, w->rfc[3*j1 + e] == 4 && w->troot[2*(3*j1 + e) + 1] != 0 && j1 != j);
            }
            UNROLL for (int k = 0; k < 4; ++k) m[k] = vdupq_n_f64(0);
            if (e == 0 || rows) UNROLL for (int k = 0; k < total; ++k) high[k] = vdupq_n_f64(0);
            UNROLL for (int k = 0; k < NQ; ++k) {
                const float64x2_t u0 = vld1q_f64(g->p.u[k]), u2 = vld1q_f64(g->p.u[k] + 2);
                float64x2_t r[3], v;
                UNROLL for (int i = 0; i < 3; ++i) r[i] = vsubq_f64(vdupq_n_f64(g->p.x[e][k][i]), t[i]);
                const float64x2_t r2 = vmaxq_f64(dot3(r, r), vdupq_n_f64(g->p.least[e][k]));
                if (!ns) v = vdivq_f64(w1[k], vsqrtq_f64(r2));
                else {
                    const float64x2_t i2 = vdivq_f64(vdupq_n_f64(1), r2);
                    v = vmulq_f64(w1[k], vmulq_f64(vsqrtq_f64(r2), i2));
                    const float64x2_t v3 = vmulq_f64(v, i2);
                    sto3d_node(rows, ikernel, g, e, k, a, r, v3, vmulq_f64(v3, vmulq_n_f64(i2, 6)), high);
                }
                m[0] = vaddq_f64(m[0], v); m[1] = vfmaq_laneq_f64(m[1], v, u0, 1);
                m[2] = vfmaq_laneq_f64(m[2], v, u2, 0); m[3] = vfmaq_laneq_f64(m[3], v, u2, 1);
            }
            UNROLL for (int k = 0; k < 4; ++k) vst1q_f64(q->m[4*e + k] + j, m[k]);
            if (rows) UNROLL for (int k = 0; k < total; ++k) vst1q_f64(q->high[total*e + k] + j, high[k]);
        }
        if (!rows) UNROLL for (int k = 0; k < total; ++k) vst1q_f64(q->high[k] + j, high[k]);
        vst1q_f64(q->m[12] + j, vld1q_lane_f64(w->omega + j1, vld1q_dup_f64(w->omega + j), 1));
    }
    if (ns)
        for (int e = 0; e < 3; ++e) {
            ssq_list_r64 *l = list + e;
            ssq_root_r64 root[EDGE_CHUNK/2 + 1];
            ssq_list_end(l);
            for (int i = 0; i < l->n; i += 2) ssq_root_at(&g->p, e, l->id + i, l->at + i, tx, w, root + i/2);
            for (int i = 0; i < l->n; i += 2) ssq_root_power(root + i/2);
            for (int i = 0; i < l->n; i += 2) sto3d_remainder(rows, ikernel, g, e, l->id + i, l->at + i, tnx, w, root + i/2, q);
        }
}

/* out(0:nf-1) += sum over k of w(k) t(k,:), two targets per vector. */
INLINE void combine_block(const int nf, int nk, const float64x2_t *w, const double *t, int ld, float64x2_t *out)
{
    float64x2_t s[16];
    UNROLL for (int f = 0; f < nf; ++f) s[f] = out[f];
    for (int k = 0; k < nk; ++k)
        UNROLL for (int f = 0; f < nf; f += 2) {
            const float64x2_t a = vld1q_f64(t + ld*k + f);
            s[f] = vfmaq_laneq_f64(s[f], w[k], a, 0); s[f + 1] = vfmaq_laneq_f64(s[f + 1], w[k], a, 1);
        }
    UNROLL for (int f = 0; f < nf; ++f) out[f] = s[f];
}

/* The sums for one density at n targets. */
INLINE void sto3d_integration(const int ikernel, int64_t m, const double *tx, const double *tnx, const double *sxbd, const double *dsxbd,
                              const double *c, const double *e, const double *v, const double *tgl, const ssq_weights_r64 *w, double *u)
{
    const int velocity = ikernel == STO_SLP || ikernel == STO_DLP, degree = velocity ? 4 : 3;
    sto3d_edges g;
    sto3d_edges_at(tgl, sxbd, ikernel == STO_SLP ? 0 : ikernel == STO_DLP ? 3 : ikernel == STO_SLPN ? 2 : 5, v, ikernel != STO_SLP && w->moments ? sto3d_panel(ikernel) : 0, &g);
    for (int64_t j0 = 0; j0 < m; j0 += EDGE_CHUNK) {
        const int n = (int)(m - j0 < EDGE_CHUNK ? m - j0 : EDGE_CHUNK);
        const double *t = tx + 3*j0, *a = tnx ? tnx + 3*j0 : 0;
        const ssq_weights_r64 wj = ssq_weights_from(w, j0);
        sto3d_moments q;
        sto3d_moments_at(0, ikernel, &g, n, t, a, &wj, &q);
        for (int j = 0; j < n; j += 2) {
            const int j1 = j + 1 < n ? j + 1 : j;
            const float64x2_t x[3] = {{t[3*j], t[3*j1]}, {t[3*j + 1], t[3*j1 + 1]}, {t[3*j + 2], t[3*j1 + 2]}};
            float64x2_t mk[12], wk[NB], row[N], s[NFUN], r[NFUN], b[4];
            for (int k = 0; k < 12; ++k) mk[k] = vld1q_f64(q.m[k] + j);
            node_weights_r64(mk, wk);
            harmonic_row_r64(degree, x, sxbd, dsxbd, wk, vld1q_f64(q.m[12] + j), row);
            /* two sums side by side, for the latency of the additions */
            UNROLL for (int f = 0; f < NFUN; ++f) s[f] = r[f] = vdupq_n_f64(0);
            combine_block(NFUN, 10, row, c, NFUN, s);
            combine_block(NFUN, NB, wk, e, NFUN, r);
            combine_block(NFUN, 6, row + NEVEN, c + NFUN*NEVEN, NFUN, s);
            UNROLL for (int f = 0; f < NFUN; ++f) s[f] = vaddq_f64(s[f], r[f]);
            if (velocity) {             /* the terms of degree 4 */
                combine_block(4, 5, row + 10, c + NFUN*10, NFUN, s);
                combine_block(4, 4, row + NEVEN + 6, c + NFUN*(NEVEN + 6), NFUN, s);
                b[0] = vdupq_n_f64(1); b[1] = x[0]; b[2] = x[1]; b[3] = x[2];
            } else {
                UNROLL for (int i = 0; i < 3; ++i) b[1 + i] = (float64x2_t){a[3*j + i], a[3*j1 + i]};
                b[0] = dot3(b + 1, x);
                if (ikernel == STO_DLPN) b[0] = vaddq_f64(b[0], b[0]);
            }
            UNROLL for (int i = 0; i < 3; ++i) {
                float64x2_t o = FMAD(FMAD(FMAD(vmulq_f64(b[0], s[i]), b[1], s[3 + i]), b[2], s[6 + i]), b[3], s[9 + i]);
                if (ikernel != STO_SLP) o = vaddq_f64(o, vld1q_f64(q.high[i] + j));
                vst1q_lane_f64(u + 3*(j0 + j1) + i, o, 1); vst1q_lane_f64(u + 3*(j0 + j) + i, o, 0);
            }
        }
    }
}

/* 8 pi times the SLP or 4 pi times the DLP, SLPn or DLPn (3,m). */
int qa4_sto3d_translate_edge_integrand(int32_t ikernel, int64_t m, const double *tx, const double *tnx, const double *sxbd, const double *dsxbd, int32_t nc,
                               const double *c, const double *e, const double *v, const double *tgl, const int64_t *rfc,
                               const double *troot, const double *correction, const double *w1,
                               const double *omega, const double *moments, double *u)
{
    if (nc != 1) return 1;
    int64_t next[3];
    const int depth = ikernel == STO_SLP ? 0 : ikernel == STO_DLPN ? 2 : 1;
    const ssq_weights_r64 w = {depth, rfc, troot, correction, w1, omega, moments, 4 + sto3d_panel(ikernel)*depth, next};
    if (moments && depth) ssq_first(rfc, m, next);
    pthread_once(&edge_once_r64, make_edge_tables_r64);
#define CALL(k) sto3d_integration(k, m, tx, tnx, sxbd, dsxbd, c, e, v, tgl, &w, u)
    switch (ikernel) {
    case STO_SLP: CALL(STO_SLP); break;
    case STO_DLP: CALL(STO_DLP); break;
    case STO_SLPN: CALL(STO_SLPN); break;
    default: CALL(STO_DLPN); break;
    }
#undef CALL
    return 0;
}

/* The matrix. The fits are linear in 25 data: ten values V_s, ten slopes N_s
 * and five edge values E_l. One pass per target gives G_i of the harmonic
 * functions with one of them equal to 1, and J of the N_s; the blocks (i,c)
 * for the unit density e_c at node s are then sums over the nodes with the
 * tables below. Columns of 30 are 10 c + s. */
enum { NG = 80, NC = 30 };
typedef struct {
    sto3d_patch p;
    double g[16 + NB][NG], j[N][NS];    /* G_i at nd i + data over the gradients' terms and 1/R at the edge nodes; J */
    double d[NS][NC];                   /* the surface gradient D_c(r,s) */
    double m[NS][NC];                   /* D_i n_c - n_i D_c at (i,c) = (0,1), (1,2), (2,0) */
    double bend[NS], ne[NB][3], q[NB][3], pt[NB][NS];   /* div n, n and tau x n at the edge nodes, edge_p by rows */
    double w[NS][NC], se[NB][NC], pe[NB][NC];           /* the DLPn's slope, s and p */
} sto3d_tables;

/* out(k,:) += t(k,r) in(r,:) summed over r, 30 columns. */
INLINE void table_product(const int rows, const double *t, int by_row, int by_col, const double (*in)[NC], double (*out)[NC])
{
    for (int k = 0; k < rows; ++k)
        for (int r = 0; r < NS; ++r) {
            const double a = t[by_row*k + by_col*r];
            UNROLL for (int f = 0; f < NC; f += 2) vst1q_f64(out[k] + f, vfmaq_n_f64(vld1q_f64(out[k] + f), vld1q_f64(in[r] + f), a));
        }
}

INLINE int sto3d_fit_tables(const int ikernel, const double *sx, const double *snx, const double *sxbd, const double *dsxbd, sto3d_tables *t)
{
    const int nd = ikernel == STO_SLP ? NS : N, slopes = ikernel == STO_SLP ? 0 : NS;
    double rhs[N][N], phi[N][N], g[N][3][N], edge[N][3][NB];
    edge_basis_r64 b;
    memset(rhs, 0, sizeof rhs);
    for (int k = 0; k < nd; ++k) rhs[k][ikernel == STO_SLP ? NS + k : k] = 1;
    if (ikernel == STO_SLP ? harmonic_fit_r64(NS, sx, snx, sxbd, rhs[0], phi[0]) : harmonic_fit_r64(N, sx, snx, sxbd, rhs[0], phi[0])) return 1;
    edge_basis_at(sxbd, dsxbd, &b);
    fit_gradients(nd, &b, (const double (*)[N])phi, g, edge);
    memset(t->g, 0, sizeof t->g);
    for (int i = 0; i < 3; ++i)
        for (int f = 0; f < nd; ++f) {
            const int at = nd*i + f;
            for (int k = 0; k < 10; ++k) t->g[k][at] = g[f][i][k];
            for (int k = 0; k < 6; ++k) t->g[10 + k][at] = g[f][i][NEVEN + k];
            for (int k = 0; k < NB; ++k) t->g[16 + k][at] = edge[f][i][k];
        }
    for (int k = 0; k < N; ++k) for (int s = 0; s < NS; ++s) t->j[k][s] = phi[slopes + s][k];
    return 0;
}

INLINE void sto3d_surface_tables(const int ikernel, const double *du, const double *dv, const double *edge_p, sto3d_tables *t)
{
    const sto3d_patch *p = &t->p;
    for (int l = 0; l < NB; ++l) for (int s = 0; s < NS; ++s) t->pt[l][s] = edge_p[l + NB*s];
    for (int r = 0; r < NS; ++r) {
        for (int c = 0; c < 3; ++c)
            for (int s = 0; s < NS; ++s) t->d[r][NS*c + s] = fma(p->a[c][r], du[r + NS*s], p->b[c][r]*dv[r + NS*s]);
        for (int i = 0; i < 3; ++i) {
            const int c = (i + 1)%3;
            for (int s = 0; s < NS; ++s) t->m[r][NS*i + s] = t->d[r][NS*i + s]*p->n[c][r] - p->n[i][r]*t->d[r][NS*c + s];
        }
    }
    if (ikernel == STO_DLP) return;
    for (int r = 0; r < NS; ++r) {
        double v = 0;
        for (int c = 0; c < 3; ++c) for (int s = 0; s < NS; ++s) v = fma(t->d[r][NS*c + s], p->n[c][s], v);
        t->bend[r] = v;
    }
    for (int l = 0; l < NB; ++l) {
        for (int c = 0; c < 3; ++c) {
            double v = 0;
            for (int s = 0; s < NS; ++s) v = fma(t->pt[l][s], p->n[c][s], v);
            t->ne[l][c] = v;
        }
        for (int c = 0; c < 3; ++c) t->q[l][c] = p->tau[(c + 1)%3][l]*t->ne[l][(c + 2)%3] - p->tau[(c + 2)%3][l]*t->ne[l][(c + 1)%3];
    }
    if (ikernel == STO_SLPN) return;
    /* g_k = D_k n_c - n_k D_c, its divergence less kappa n.g, and n.g and p at the edge nodes */
    for (int r = 0; r < NS; ++r) for (int f = 0; f < NC; ++f) t->w[r][f] = t->bend[r]*t->d[r][f];
    memset(t->se, 0, sizeof t->se);
    memset(t->pe, 0, sizeof t->pe);
    for (int k = 0; k < 3; ++k) {
        double g[NS][NC], he[NB][NC];
        for (int r = 0; r < NS; ++r)
            for (int c = 0; c < 3; ++c)
                for (int s = 0; s < NS; ++s) g[r][NS*c + s] = t->d[r][NS*k + s]*p->n[c][r] - p->n[k][r]*t->d[r][NS*c + s];
        table_product(NS, t->d[0] + NS*k, NC, 1, (const double (*)[NC])g, t->w);
        memset(he, 0, sizeof he);
        table_product(NB, edge_p, 1, NB, (const double (*)[NC])g, he);
        for (int l = 0; l < NB; ++l)
            for (int f = 0; f < NC; ++f) {
                t->se[l][f] = fma(t->ne[l][k], he[l][f], t->se[l][f]);
                t->pe[l][f] = fma(t->q[l][k], he[l][f], t->pe[l][f]);
            }
    }
}

/* out(0:29) += sum over k of w(k) t(k,:). */
INLINE void combine_columns(int nk, const float64x2_t *w, const double (*t)[NC], float64x2_t *out)
{
    combine_block(16, nk, w, t[0], NC, out);
    combine_block(14, nk, w, t[0] + 16, NC, out + 16);
}

INLINE void sto3d_translate(const int ikernel, int64_t m, const double *tx, const double *tnx, const double *sxbd, const double *dsxbd,
                            const sto3d_tables *t, const double *tgl, const ssq_weights_r64 *w, double *u)
{
    const int nd = ikernel == STO_SLP ? NS : N, ns = sto3d_high(1, ikernel), nb = sto3d_block(ikernel), traction = ikernel >= STO_SLPN;
    const sto3d_patch *p = &t->p;
    sto3d_edges g;
    sto3d_edges_at(tgl, sxbd, 0, 0, ikernel != STO_SLP && w->moments ? sto3d_panel(ikernel) : 0, &g);
    for (int64_t j0 = 0; j0 < m; j0 += EDGE_CHUNK) {
        const int n = (int)(m - j0 < EDGE_CHUNK ? m - j0 : EDGE_CHUNK);
        const double *tj = tx + 3*j0, *aj = traction ? tnx + 3*j0 : 0;
        const ssq_weights_r64 wj = ssq_weights_from(w, j0);
        sto3d_moments q;
        sto3d_moments_at(1, ikernel, &g, n, tj, aj, &wj, &q);
        for (int j = 0; j < n; j += 2) {
            const int j1 = j + 1 < n ? j + 1 : j;
            float64x2_t x[3], a[3], mk[12], wk[16 + NB], row[N], G[NG], J[NS], o[3][NC], z[3][3][NB];
            for (int i = 0; i < 3; ++i) x[i] = (float64x2_t){tj[3*j + i], tj[3*j1 + i]};
            if (traction) for (int i = 0; i < 3; ++i) a[i] = (float64x2_t){aj[3*j + i], aj[3*j1 + i]};
            for (int k = 0; k < 12; ++k) mk[k] = vld1q_f64(q.m[k] + j);
            node_weights_r64(mk, wk + 16);
            harmonic_row_r64(traction ? 3 : 4, x, sxbd, dsxbd, wk + 16, vld1q_f64(q.m[12] + j), row);
            for (int k = 0; k < 10; ++k) wk[k] = row[k];
            for (int k = 0; k < 6; ++k) wk[10 + k] = row[NEVEN + k];
            for (int f = 0; f < NG; ++f) G[f] = vdupq_n_f64(0);
            for (int f = 0; f < 3*nd; f += 16) combine_block(16, 16 + NB, wk, t->g[0] + f, NG, G + f);
            if (!traction) {
                for (int s = 0; s < NS; ++s) J[s] = vdupq_n_f64(0);
                combine_block(NS, N, row, t->j[0], NS, J);
            }
            if (ikernel == STO_SLP) {
                for (int i = 0; i < 3; ++i)
                    for (int c = 0; c < 3; ++c)
                        for (int s = 0; s < NS; ++s) {
                            const float64x2_t v = vmulq_f64(vsubq_f64(x[c], vdupq_n_f64(p->x[c][s])), G[NS*i + s]);
                            o[i][NS*c + s] = i == c ? vsubq_f64(v, J[s]) : v;
                        }
            } else {
                const float64x2_t *V[3] = {G, G + N, G + 2*N}, *S[3] = {G + NS, G + N + NS, G + 2*N + NS}, *E[3] = {G + 2*NS, G + N + 2*NS, G + 2*N + 2*NS};
                float64x2_t anti[NC], h[3][NS], aS[NS], dx[NS], an[NS], dxe[5], A[3][NB], B[3][NB];
#define BLOCK(l, k) vld1q_f64(q.high[ns*(l) + (k)] + j)
                if (nb) for (int i = 0; i < 3; ++i) for (int c = 0; c < 3; ++c) for (int l = 0; l < NB; ++l) z[i][c][l] = BLOCK(l, 3*c + i);
                if (traction) {
                    const float64x2_t ax = dot3(a, x);
                    for (int i = 0; i < 3; ++i) for (int l = 0; l < NB; ++l) { A[i][l] = BLOCK(l, nb + i); B[i][l] = BLOCK(l, nb + 3 + i); }
                    for (int s = 0; s < NS; ++s) {
                        dx[s] = vfmsq_n_f64(vfmsq_n_f64(vfmsq_n_f64(ax, a[0], p->x[0][s]), a[1], p->x[1][s]), a[2], p->x[2][s]);
                        an[s] = vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(a[0], p->n[0][s]), a[1], p->n[1][s]), a[2], p->n[2][s]);
                        aS[s] = FMAD(FMAD(vmulq_f64(a[0], S[0][s]), a[1], S[1][s]), a[2], S[2][s]);
                    }
                    for (int l = 0; l < 5; ++l) {
                        const int k = fit_node[l];
                        dxe[l] = vfmsq_n_f64(vfmsq_n_f64(vfmsq_n_f64(ax, a[0], p->e[0][k]), a[1], p->e[1][k]), a[2], p->e[2][k]);
                    }
                }
#undef BLOCK
                if (ikernel == STO_DLP) {
                    for (int i = 0; i < 3; ++i)
                        for (int c = 0; c < 3; ++c) {
                            for (int s = 0; s < NS; ++s)
                                o[i][NS*c + s] = vfmaq_n_f64(vmulq_f64(vsubq_f64(vdupq_n_f64(p->x[c][s]), x[c]), V[i][s]), S[i][s], p->n[c][s]);
                            if (c == (i + 1)%3) for (int l = 0; l < NB; ++l) z[i][c][l] = vfmaq_n_f64(z[i][c][l], wk[16 + l], p->tau[(i + 2)%3][l]);
                            if (c == (i + 2)%3) for (int l = 0; l < NB; ++l) z[i][c][l] = vfmsq_n_f64(z[i][c][l], wk[16 + l], p->tau[(i + 1)%3][l]);
                            for (int l = 0; l < 5; ++l) {
                                const int k = fit_node[l];
                                z[i][c][k] = FMAD(z[i][c][k], vsubq_f64(vdupq_n_f64(p->e[c][k]), x[c]), E[i][l]);
                            }
                        }
                } else if (ikernel == STO_SLPN) {
                    for (int i = 0; i < 3; ++i) {
                        float64x2_t b[NB];
                        for (int s = 0; s < NS; ++s) h[i][s] = vmulq_f64(dx[s], S[i][s]);
                        for (int l = 0; l < NB; ++l) b[l] = B[i][l];
                        for (int l = 0; l < 5; ++l) b[fit_node[l]] = FMAD(b[fit_node[l]], dxe[l], E[i][l]);
                        for (int c = 0; c < 3; ++c) {
                            for (int s = 0; s < NS; ++s) {
                                const float64x2_t v = vfmsq_n_f64(FMAD(vmulq_f64(dx[s], V[i][s]), an[s], S[i][s]), h[i][s], t->bend[s]);
                                o[i][NS*c + s] = vfmsq_f64(vmulq_n_f64(v, p->n[c][s]), a[c], S[i][s]);
                                if (i == c) o[i][NS*c + s] = vsubq_f64(o[i][NS*c + s], aS[s]);
                            }
                            for (int l = 0; l < NB; ++l) z[i][c][l] = vfmsq_n_f64(vmulq_n_f64(b[l], t->ne[l][c]), A[i][l], t->q[l][c]);
                        }
                        combine_columns(NS, h[i], t->d, o[i]);
                    }
                } else {
                    float64x2_t aV[NS], aE[5], ad[NS][NS];
                    for (int s = 0; s < NS; ++s) aV[s] = FMAD(FMAD(vmulq_f64(a[0], V[0][s]), a[1], V[1][s]), a[2], V[2][s]);
                    for (int l = 0; l < 5; ++l) aE[l] = FMAD(FMAD(vmulq_f64(a[0], E[0][l]), a[1], E[1][l]), a[2], E[2][l]);
                    for (int r = 0; r < NS; ++r)
                        for (int s = 0; s < NS; ++s)
                            ad[r][s] = vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(a[0], t->d[r][s]), a[1], t->d[r][NS + s]), a[2], t->d[r][2*NS + s]);
                    for (int i = 0; i < 3; ++i) {
                        float64x2_t y[NS], b[NB];
                        for (int s = 0; s < NS; ++s) {
                            const float64x2_t dx2 = vaddq_f64(dx[s], dx[s]);
                            y[s] = vnegq_f64(FMAD(vmulq_f64(dx2, V[i][s]), an[s], S[i][s]));
                            h[i][s] = vmulq_f64(dx2, S[i][s]);
                        }
                        for (int l = 0; l < NB; ++l) { b[l] = vaddq_f64(B[i][l], B[i][l]); A[i][l] = vmulq_n_f64(A[i][l], -2); }
                        for (int l = 0; l < 5; ++l) b[fit_node[l]] = FMAD(b[fit_node[l]], vaddq_f64(dxe[l], dxe[l]), E[i][l]);
                        for (int c = 0; c < 3; ++c) {
                            float64x2_t v[NS];
                            for (int s = 0; s < NS; ++s) { v[s] = vmulq_f64(a[c], V[i][s]); if (i == c) v[s] = vaddq_f64(v[s], aV[s]); }
                            for (int r = 0; r < NS; ++r) {
                                const float64x2_t k = vmulq_n_f64(S[i][r], p->n[c][r]);
                                UNROLL for (int s = 0; s < NS; ++s) v[s] = vfmsq_f64(v[s], k, ad[r][s]);
                            }
                            for (int s = 0; s < NS; ++s) o[i][NS*c + s] = v[s];
                            for (int l = 0; l < 5; ++l) {
                                const int k = fit_node[l];
                                z[i][c][k] = FMAD(z[i][c][k], a[c], E[i][l]);
                                if (i == c) z[i][c][k] = vaddq_f64(z[i][c][k], aE[l]);
                            }
                        }
                        combine_columns(NS, y, t->d, o[i]);
                        combine_columns(NS, h[i], t->w, o[i]);
                        combine_columns(NB, b, t->se, o[i]);
                        combine_columns(NB, A[i], t->pe, o[i]);
                    }
                }
                if (ikernel != STO_SLPN) {
                    for (int f = 0; f < NC; ++f) anti[f] = vdupq_n_f64(0);
                    combine_columns(NS, ikernel == STO_DLP ? J : aS, t->m, anti);
                    for (int i = 0; i < 3; ++i) {
                        const int c = (i + 1)%3;
                        for (int s = 0; s < NS; ++s) {
                            o[i][NS*c + s] = vsubq_f64(o[i][NS*c + s], anti[NS*i + s]);
                            o[c][NS*i + s] = vaddq_f64(o[c][NS*i + s], anti[NS*i + s]);
                        }
                    }
                }
                for (int i = 0; i < 3; ++i) for (int c = 0; c < 3; ++c) combine_block(NS, NB, z[i][c], t->pt[0], NS, o[i] + NS*c);
            }
            for (int s = 0; s < NS; ++s)
                for (int c = 0; c < 3; ++c)
                    for (int i = 0; i < 3; ++i) {
                        const int at = i + 3*(c + 3*s);
                        vst1q_lane_f64(u + 90*(j0 + j1) + at, o[i][NS*c + s], 1); vst1q_lane_f64(u + 90*(j0 + j) + at, o[i][NS*c + s], 0);
                    }
        }
    }
}

/* The same multiples of the blocks u(3,3,10,m) for the unit densities. */
int qa4_sto3d_edge_translate(int32_t ikernel, int64_t m, const double *tx, const double *tnx, const double *sx, const double *snx,
                             const double *rts, const double *rps, const double *sxbd, const double *dsxbd, const double *du,
                             const double *dv, const double *edge_p, const double *tgl, const int64_t *rfc, const double *troot,
                             const double *correction, const double *w1, const double *omega, const double *moments, double *u)
{
    int64_t next[3];
    const int depth = ikernel == STO_SLP ? 0 : ikernel == STO_DLPN ? 2 : 1;
    const ssq_weights_r64 w = {depth, rfc, troot, correction, w1, omega, moments, 4 + sto3d_panel(ikernel)*depth, next};
    if (moments && depth) ssq_first(rfc, m, next);
    sto3d_tables t;
    pthread_once(&edge_once_r64, make_edge_tables_r64);
    sto3d_patch_at(sx, snx, rts, rps, sxbd, dsxbd, &t.p);
#define CALL(k) do { if (sto3d_fit_tables(k, sx, snx, sxbd, dsxbd, &t)) return 1; if (k != STO_SLP) sto3d_surface_tables(k, du, dv, edge_p, &t); \
        sto3d_translate(k, m, tx, tnx, sxbd, dsxbd, &t, tgl, &w, u); } while (0)
    switch (ikernel) {
    case STO_SLP: CALL(STO_SLP); break;
    case STO_DLP: CALL(STO_DLP); break;
    case STO_SLPN: CALL(STO_SLPN); break;
    default: CALL(STO_DLPN); break;
    }
#undef CALL
    return 0;
}
