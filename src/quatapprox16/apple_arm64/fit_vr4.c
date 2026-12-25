#include "vr4.h"
/* The fits of qa4_lap3d_mod on the 10 nodes of an order-4 patch, FP64 NEON. */
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>

#define INLINE static inline __attribute__((always_inline))
#define UNROLL _Pragma("clang loop unroll(full)")

/* The order-4 DLP fit in one call: the coefficients a(4,10) with
 *   sum over k of g_k(x_s) a_k = sigma_s at the nodes x_s = sx(:,s),
 * quaternion products with g_k = grad Im(R_l^q), a vector quaternion, from
 * md_poly(20,3,10); sx in the patch frame. g_1 is constant, so subtracting
 * the first node's row leaves nine unknowns. Gauss elimination by rows
 * (nodes) takes the density along as the last column, and scales each
 * pivot row, so only the backward substitution is left. A row holds the
 * columns 2:10 and the density in pairs. No refinement, as the order-4 work
 * needs about 1e-6. Returns k > 0 for a zero or nonfinite pivot k. */
enum { NP = 5 };                        /* pairs of nodes */
typedef struct { float64x2_t q[2*NP][4]; } matrix_row;

/* c -= l*u, l = (l0, l1) a scalar quaternion. */
static inline __attribute__((always_inline)) void row_update(float64x2_t c[4], float64x2_t l0, float64x2_t l1, const float64x2_t u[4])
{
    c[0] = vfmsq_laneq_f64(c[0], u[0], l0, 0); c[1] = vfmsq_laneq_f64(c[1], u[1], l0, 0);
    c[2] = vfmsq_laneq_f64(c[2], u[2], l0, 0); c[3] = vfmsq_laneq_f64(c[3], u[3], l0, 0);
    c[0] = vfmaq_laneq_f64(c[0], u[1], l0, 1); c[1] = vfmsq_laneq_f64(c[1], u[0], l0, 1);
    c[2] = vfmaq_laneq_f64(c[2], u[3], l0, 1); c[3] = vfmsq_laneq_f64(c[3], u[2], l0, 1);
    c[0] = vfmaq_laneq_f64(c[0], u[2], l1, 0); c[1] = vfmsq_laneq_f64(c[1], u[3], l1, 0);
    c[2] = vfmsq_laneq_f64(c[2], u[0], l1, 0); c[3] = vfmaq_laneq_f64(c[3], u[1], l1, 0);
    c[0] = vfmaq_laneq_f64(c[0], u[3], l1, 1); c[1] = vfmaq_laneq_f64(c[1], u[2], l1, 1);
    c[2] = vfmsq_laneq_f64(c[2], u[1], l1, 1); c[3] = vfmsq_laneq_f64(c[3], u[0], l1, 1);
}

/* A squared norm with the row number in its lowest bits: the maximum of
 * these is the next pivot's norm and place. */
static inline float64x2_t tag_row(float64x2_t s, int i)
{
    return vreinterpretq_f64_u64(vsliq_n_u64(vdupq_n_u64((uint64_t)i), vshrq_n_u64(vreinterpretq_u64_f64(s), 4), 4));
}

/* Step k of the elimination over nq pairs of columns: scale the pivot row
 * and update the rest. */
static inline __attribute__((always_inline)) int fit_step(int k, int nq, matrix_row **row, double *most)
{
    const int j0 = (k + 1)/2, lane = !((k + 1) & 1);
    const double d = *most;
    if (!(d > 1e-300) || !(d < INFINITY)) return k + 2;
    const int next = (int)(vget_lane_u64(vreinterpret_u64_f64(vdup_n_f64(d)), 0) & 15);
    matrix_row *t = row[next]; row[next] = row[k]; row[k] = t;
    const float64x2_t *a = t->q[k/2], r = vdupq_n_f64(1/d);
    /* the pivot row by conj(p)/|p|^2: i = -that for row_update */
    const float64x2_t p0 = k & 1 ? vzip2q_f64(a[0], a[1]) : vzip1q_f64(a[0], a[1]), p1 = k & 1 ? vzip2q_f64(a[2], a[3]) : vzip1q_f64(a[2], a[3]);
    const float64x2_t i0 = vmulq_f64(vmulq_f64(p0, (float64x2_t){-1, 1}), r), i1 = vmulq_f64(p1, r);
    float64x2_t u[2*NP][4];
    for (int j = j0; j < nq; ++j) {
        for (int c = 0; c < 4; ++c) u[j][c] = vdupq_n_f64(0);
        row_update(u[j], i0, i1, t->q[j]);
        for (int c = 0; c < 4; ++c) t->q[j][c] = u[j][c];
    }
    float64x2_t best = vdupq_n_f64(0);
    for (int i = k + 1; i < 9; ++i) {
        matrix_row *w = row[i];
        const float64x2_t *b = w->q[k/2];
        const float64x2_t l0 = k & 1 ? vzip2q_f64(b[0], b[1]) : vzip1q_f64(b[0], b[1]);
        const float64x2_t l1 = k & 1 ? vzip2q_f64(b[2], b[3]) : vzip1q_f64(b[2], b[3]);
        for (int j = j0; j < nq; ++j) {
            float64x2_t c[4] = {w->q[j][0], w->q[j][1], w->q[j][2], w->q[j][3]};
            row_update(c, l0, l1, u[j]);
            for (int h = 0; h < 4; ++h) w->q[j][h] = c[h];
            if (j == j0) {
                const float64x2_t s = vaddq_f64(vfmaq_f64(vmulq_f64(c[0], c[0]), c[1], c[1]), vfmaq_f64(vmulq_f64(c[2], c[2]), c[3], c[3]));
                best = vmaxnmq_f64(best, tag_row(s, i));
            }
        }
    }
    *most = lane ? vgetq_lane_f64(best, 0) : vgetq_lane_f64(best, 1);
    return 0;
}

/* g_k at the nodes, col[k][component], two nodes per vector. */
static inline __attribute__((always_inline))
void fit_columns(const double *sx, const double *md_poly, float64x2_t col[10][3][NP])
{
#define W(k, c, m) md_poly[(m) + 20*(c) + 60*(k)]
    for (int p = 0; p < NP; ++p) {
        const float64x2x3_t s = vld3q_f64(sx + 6*p);
        const float64x2_t x = s.val[0], y = s.val[1], z = s.val[2], zero = vdupq_n_f64(0);
        const float64x2_t xx = vmulq_f64(x, x), yy = vmulq_f64(y, y), zz = vmulq_f64(z, z);
        const float64x2_t xy = vmulq_f64(x, y), xz = vmulq_f64(x, z), yz = vmulq_f64(y, z);
#define SUM2(k, c, m1, v1, m2, v2) vfmaq_n_f64(vmulq_n_f64(v1, W(k, c, m1)), v2, W(k, c, m2))
#define SUM3(k, c, m1, v1, m2, v2, m3, v3) vfmaq_n_f64(SUM2(k, c, m1, v1, m2, v2), v3, W(k, c, m3))
        col[0][0][p] = col[0][1][p] = zero; col[0][2][p] = vdupq_n_f64(W(0, 2, 0));
        col[1][0][p] = vmulq_n_f64(z, W(1, 0, 3)); col[1][1][p] = zero; col[1][2][p] = vmulq_n_f64(x, W(1, 2, 1));
        col[2][0][p] = zero; col[2][1][p] = vmulq_n_f64(z, W(2, 1, 3)); col[2][2][p] = vmulq_n_f64(y, W(2, 2, 2));
        col[3][0][p] = vmulq_n_f64(xz, W(3, 0, 6)); col[3][1][p] = vmulq_n_f64(yz, W(3, 1, 8));
        col[3][2][p] = SUM3(3, 2, 4, xx, 7, yy, 9, zz);
        col[4][0][p] = vmulq_n_f64(yz, W(4, 0, 8)); col[4][1][p] = vmulq_n_f64(xz, W(4, 1, 6)); col[4][2][p] = vmulq_n_f64(xy, W(4, 2, 5));
        col[5][0][p] = zero; col[5][1][p] = vmulq_n_f64(yz, W(5, 1, 8)); col[5][2][p] = SUM2(5, 2, 7, yy, 9, zz);
        col[6][0][p] = vmulq_f64(z, SUM3(6, 0, 12, xx, 17, yy, 19, zz));
        const float64x2_t xyz = vmulq_f64(xy, z);
        col[6][1][p] = vmulq_n_f64(xyz, W(6, 1, 14)); col[6][2][p] = vmulq_f64(x, SUM3(6, 2, 10, xx, 13, yy, 15, zz));
        col[7][0][p] = vmulq_n_f64(xyz, W(7, 0, 14)); col[7][1][p] = vmulq_f64(z, SUM3(7, 1, 12, xx, 17, yy, 19, zz));
        col[7][2][p] = vmulq_f64(y, SUM3(7, 2, 11, xx, 16, yy, 18, zz));
        col[8][0][p] = vmulq_f64(z, SUM2(8, 0, 17, yy, 19, zz)); col[8][1][p] = vmulq_n_f64(xyz, W(8, 1, 14));
        col[8][2][p] = vmulq_f64(x, SUM2(8, 2, 13, yy, 15, zz));
        col[9][0][p] = zero; col[9][1][p] = vmulq_f64(z, SUM2(9, 1, 17, yy, 19, zz)); col[9][2][p] = vmulq_f64(y, SUM2(9, 2, 16, yy, 18, zz));
#undef SUM2
#undef SUM3
    }
}

/* The fit for a scalar density sigma, or a vector one f(3,10). */
static inline __attribute__((always_inline))
int build_fit(const double *sx, const double *md_poly, const double *sigma, const double *f, double *a)
{
    float64x2_t col[10][3][NP];
    fit_columns(sx, md_poly, col);
    /* Rows by nodes, less the first node's row. */
    matrix_row base, store[10], *row[9];
    float64x2_t rhs[4][NP];
    const float64x2_t zero = vdupq_n_f64(0);
    for (int p = 0; p < NP; ++p) {
        const float64x2x3_t v = vld3q_f64((f ? f : sx) + 6*p);
        rhs[0][p] = f ? zero : vld1q_f64(sigma + 2*p);
        for (int c = 0; c < 3; ++c) rhs[1 + c][p] = f ? v.val[c] : zero;
    }
    for (int j = 0; j < 5; ++j)
        for (int c = 0; c < 4; ++c) {
            const float64x2_t *lo = c ? col[2*j + 1][c - 1] : 0, *hi = j == 4 ? rhs[c] : c ? col[2*j + 2][c - 1] : 0;
            if (!c && j < 4) {
                base.q[j][c] = zero;
                for (int i = 0; i < 10; ++i) store[i].q[j][c] = zero;
                continue;
            }
            float64x2_t first = zero;
            for (int p = 0; p < NP; ++p) {
                const float64x2_t l = lo ? lo[p] : zero, h = hi[p];
                const float64x2_t r0 = vzip1q_f64(l, h), r1 = vzip2q_f64(l, h);
                if (!p) first = base.q[j][c] = r0;
                store[2*p].q[j][c] = vsubq_f64(r0, first);
                store[2*p + 1].q[j][c] = vsubq_f64(r1, first);
            }
        }
    double best = 0;
    for (int i = 0; i < 9; ++i) {
        row[i] = store + i + 1;
        const float64x2_t *q = row[i]->q[0];
        best = fmax(best, vgetq_lane_f64(tag_row(vfmaq_f64(vfmaq_f64(vmulq_f64(q[1], q[1]), q[2], q[2]), q[3], q[3]), i), 0));
    }
    int info;
#define STEP(k) if ((info = fit_step(k, 5, row, &best))) return info;
    STEP(0) STEP(1) STEP(2) STEP(3) STEP(4) STEP(5) STEP(6) STEP(7) STEP(8)
#undef STEP
    /* x_k = y_k - sum over j > k of U(k,j) x_j, then the first node's row for
     * a_1. x is kept in the rows' pairs; a pair is stored whole, and for even
     * k its half x_k+1 comes in scalars. */
    float64x2_t x[5][4];
    double v[4] = {0, 0, 0, 0};             /* x_k+1 */
    for (int k = 8; k >= -1; --k) {
        const matrix_row *w = k < 0 ? &base : row[k];
        float64x2_t s[4];
        /* the density's column is lane 1 of the last pair */
        for (int c = 0; c < 4; ++c) s[c] = vcombine_f64(vget_high_f64(w->q[4][c]), vdup_n_f64(0));
        for (int j = 4; 2*j > k; --j) {
            const float64x2_t *u = w->q[j], *t = x[j];
            s[0] = vfmsq_f64(s[0], u[0], t[0]); s[1] = vfmsq_f64(s[1], u[0], t[1]); s[2] = vfmsq_f64(s[2], u[0], t[2]); s[3] = vfmsq_f64(s[3], u[0], t[3]);
            s[0] = vfmaq_f64(s[0], u[1], t[1]); s[1] = vfmsq_f64(s[1], u[1], t[0]); s[2] = vfmaq_f64(s[2], u[1], t[3]); s[3] = vfmsq_f64(s[3], u[1], t[2]);
            s[0] = vfmaq_f64(s[0], u[2], t[2]); s[1] = vfmsq_f64(s[1], u[2], t[3]); s[2] = vfmsq_f64(s[2], u[2], t[0]); s[3] = vfmaq_f64(s[3], u[2], t[1]);
            s[0] = vfmaq_f64(s[0], u[3], t[3]); s[1] = vfmaq_f64(s[1], u[3], t[2]); s[2] = vfmsq_f64(s[2], u[3], t[1]); s[3] = vfmsq_f64(s[3], u[3], t[0]);
        }
        double y[4] = {vaddvq_f64(s[0]), vaddvq_f64(s[1]), vaddvq_f64(s[2]), vaddvq_f64(s[3])};
        if (k < 0) {
            /* a_1 = (g k)^-1 y, g = W(0,2,0) */
            const double g = 1/W(0, 2, 0);
            a[0] = g*y[3]; a[1] = g*y[2]; a[2] = -g*y[1]; a[3] = -g*y[0];
            break;
        }
        if (!(k & 1) && k < 8) {
            const double *u = (const double *)w->q[k/2];
            y[0] = fma(u[7], v[3], fma(u[5], v[2], fma(u[3], v[1], fma(-u[1], v[0], y[0]))));
            y[1] = fma(u[7], v[2], fma(-u[5], v[3], fma(-u[3], v[0], fma(-u[1], v[1], y[1]))));
            y[2] = fma(-u[7], v[1], fma(-u[5], v[0], fma(u[3], v[3], fma(-u[1], v[2], y[2]))));
            y[3] = fma(-u[7], v[0], fma(u[5], v[1], fma(-u[3], v[2], fma(-u[1], v[3], y[3]))));
        }
        if (!(k & 1))
            for (int c = 0; c < 4; ++c) x[k/2][c] = (float64x2_t){y[c], v[c]};
        for (int c = 0; c < 4; ++c) a[4*(k + 1) + c] = v[c] = y[c];
    }
#undef W
    return 0;
}

int qa4_lap3ddlp_build_fit(const double *sx, const double *md_poly, const double *sigma, double *a)
{
    return build_fit(sx, md_poly, sigma, 0, a);
}

int qa4_lap3dslpn_build_fit(const double *sx, const double *md_poly, int32_t nc, const double *f, double *a)
{
    if (nc != 1) return 1;
    return build_fit(sx, md_poly, 0, f, a);
}

/* The fits to the unit scalar density at each node, map(4,10,10): a(4,10) for
 * node s at map(:,:,s). The columns 2:10 take the pairs 0:4
 * with a zero at the end, the ten densities the pairs 5:9. */
int qa4_lap3ddlp_build_fit_map(const double *sx, const double *md_poly, double *map)
{
    float64x2_t col[10][3][NP];
    fit_columns(sx, md_poly, col);
    matrix_row base, store[10], *row[9];
    const float64x2_t zero = vdupq_n_f64(0);
    for (int j = 0; j < 2*NP; ++j)
        for (int c = 0; c < 4; ++c) {
            base.q[j][c] = zero;
            for (int i = 0; i < 10; ++i) store[i].q[j][c] = zero;
        }
    for (int j = 0; j < NP; ++j) {
        for (int c = 1; c < 4; ++c) {
            float64x2_t first = zero;
            for (int p = 0; p < NP; ++p) {
                const float64x2_t l = col[2*j + 1][c - 1][p], h = j < NP - 1 ? col[2*j + 2][c - 1][p] : zero;
                const float64x2_t r0 = vzip1q_f64(l, h), r1 = vzip2q_f64(l, h);
                if (!p) first = base.q[j][c] = r0;
                store[2*p].q[j][c] = vsubq_f64(r0, first);
                store[2*p + 1].q[j][c] = vsubq_f64(r1, first);
            }
        }
        store[2*j].q[NP + j][0] = (float64x2_t){1, 0};
        store[2*j + 1].q[NP + j][0] = (float64x2_t){0, 1};
    }
    base.q[NP][0] = (float64x2_t){1, 0};
    double best = 0;
    for (int i = 0; i < 9; ++i) {
        row[i] = store + i + 1;
        row[i]->q[NP][0] = vsubq_f64(row[i]->q[NP][0], base.q[NP][0]);
        const float64x2_t *q = row[i]->q[0];
        best = fmax(best, vgetq_lane_f64(tag_row(vfmaq_f64(vfmaq_f64(vmulq_f64(q[1], q[1]), q[2], q[2]), q[3], q[3]), i), 0));
    }
    int info;
#define STEP(k) if ((info = fit_step(k, 2*NP, row, &best))) return info;
    STEP(0) STEP(1) STEP(2) STEP(3) STEP(4) STEP(5) STEP(6) STEP(7) STEP(8)
#undef STEP
    /* x_k = y_k - sum over j > k of U(k,j) x_j in place, then the first
     * node's row for a_1 = (g k)^-1 y, g = W(0,2,0). */
    for (int k = 7; k >= -1; --k) {
        matrix_row *w = k < 0 ? &base : row[k];
        for (int j = k + 1; j < 9; ++j) {
            const float64x2_t *b = w->q[j/2];
            const float64x2_t l0 = j & 1 ? vzip2q_f64(b[0], b[1]) : vzip1q_f64(b[0], b[1]);
            const float64x2_t l1 = j & 1 ? vzip2q_f64(b[2], b[3]) : vzip1q_f64(b[2], b[3]);
            for (int p = NP; p < 2*NP; ++p) row_update(w->q[p], l0, l1, row[j]->q[p]);
        }
    }
    const double g = 1/md_poly[40];
    for (int p = 0; p < NP; ++p) {
        const float64x2_t *y = base.q[NP + p];
        const float64x2_t first[4] = {vmulq_n_f64(y[3], g), vmulq_n_f64(y[2], g), vmulq_n_f64(y[1], -g), vmulq_n_f64(y[0], -g)};
        for (int c = 0; c < 4; ++c) {
            vst1q_lane_f64(map + 80*p + c, first[c], 0);
            vst1q_lane_f64(map + 80*p + c + 40, first[c], 1);
            for (int k = 0; k < 9; ++k) {
                vst1q_lane_f64(map + 80*p + 4*(k + 1) + c, row[k]->q[NP + p][c], 0);
                vst1q_lane_f64(map + 80*p + 4*(k + 1) + c + 40, row[k]->q[NP + p][c], 1);
            }
        }
    }
    return 0;
}

/* ======== Stokes ======== */

/* Up to eight functions side by side, two in a vector: the gradients'
 * terms g(c,k,:), zero beyond degree 3, and tau x grad phi, e(c,i,:), at the
 * edge nodes. */
enum { FP = 4 };
typedef struct { float64x2_t g[3][N][FP], e[3][NB][FP]; } sto3d_fields;
INLINE void side_by_side(const int nf, const double (*phi)[N], float64x2_t f[N][FP])
{
    static const double zero[N];
    UNROLL for (int p = 0; p < (nf + 1)/2; ++p) {
        const double *a = phi[2*p], *b = 2*p + 1 < nf ? phi[2*p + 1] : zero;
        for (int k = 0; k + 1 < N; k += 2) {
            const float64x2_t x = vld1q_f64(a + k), y = vld1q_f64(b + k);
            f[k][p] = vzip1q_f64(x, y); f[k + 1][p] = vzip2q_f64(x, y);
        }
        f[N - 1][p] = (float64x2_t){a[N - 1], b[N - 1]};
    }
}
INLINE void side_gradients(const int nf, const edge_basis_r64 *b, const double (*phi)[N], sto3d_fields *o)
{
    float64x2_t f[N][FP], (*g)[N][FP] = o->g;
    side_by_side(nf, phi, f);
    const int np = (nf + 1)/2;
    enum { NT = 16 };
    static const int term[NT] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, NEVEN, NEVEN + 1, NEVEN + 2, NEVEN + 3, NEVEN + 4, NEVEN + 5};
    memset(o->g, 0, sizeof o->g);
    UNROLL for (int d = 0; d < 4; ++d)
        UNROLL for (int j = 0; j <= d; ++j) {
            const int i = d - j, at = TERMS(d) + j, up = TERMS(d + 1) + j, up2 = TERMS(d + 2) + j;
            UNROLL for (int p = 0; p < np; ++p) {
                g[0][at][p] = vmulq_n_f64(f[up][p], i + 1);
                g[1][at][p] = vmulq_n_f64(f[up + 1][p], j + 1);
                g[2][at][p] = f[NEVEN + at][p];
                if (d == 3) continue;
                g[0][NEVEN + at][p] = vmulq_n_f64(f[NEVEN + up][p], i + 1);
                g[1][NEVEN + at][p] = vmulq_n_f64(f[NEVEN + up + 1][p], j + 1);
                g[2][NEVEN + at][p] = vfmsq_n_f64(vmulq_n_f64(f[up2][p], -(i + 2)*(i + 1)), f[up2 + 2][p], (j + 2)*(j + 1));
            }
        }
    /* Three pairs of nodes and one of functions at a time: 18 sums. */
    enum { NP = 3 };
    for (int i0 = 0; i0 < NB/2; i0 += NP)
        for (int p = 0; p < np; ++p) {
            float64x2_t v[NP][2][3];
            UNROLL for (int i = 0; i < NP; ++i) UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int c = 0; c < 3; ++c) v[i][h][c] = vdupq_n_f64(0);
            UNROLL for (int k = 0; k < NT; ++k) {
                const float64x2_t a[3] = {g[0][term[k]][p], g[1][term[k]][p], g[2][term[k]][p]};
                UNROLL for (int i = 0; i < NP; ++i) {
                    const float64x2_t h = b->h[i0 + i][term[k]];
                    UNROLL for (int c = 0; c < 3; ++c) { v[i][0][c] = vfmaq_laneq_f64(v[i][0][c], a[c], h, 0); v[i][1][c] = vfmaq_laneq_f64(v[i][1][c], a[c], h, 1); }
                }
            }
            UNROLL for (int i = 0; i < NP; ++i) {
                const float64x2_t *t = b->tau[i0 + i];
                UNROLL for (int c = 0; c < 3; ++c) {
                    const int c1 = (c + 1)%3, c2 = (c + 2)%3;
                    o->e[c][2*(i0 + i)][p] = vfmsq_laneq_f64(vmulq_laneq_f64(v[i][0][c2], t[c1], 0), v[i][0][c1], t[c2], 0);
                    o->e[c][2*(i0 + i) + 1][p] = vfmsq_laneq_f64(vmulq_laneq_f64(v[i][1][c2], t[c1], 1), v[i][1][c1], t[c2], 1);
                }
            }
        }
}

/* The twelve functions c(3,0:3) at one term or node from the components x,
 * y and z of the fields there: for the SLP and DLP grad f_3 and -grad f_q,
 * q = 0:2, for the SLPn and DLPn grad f_0 and -(grad f_q)_i-(grad f_3+i)_q,
 * q = 1:3. */
INLINE void twelve(const int velocity, const float64x2_t *x, const float64x2_t *y, const float64x2_t *z, double *out)
{
    if (velocity) {
        vst1q_f64(out, vzip2q_f64(x[1], y[1])); out[2] = vgetq_lane_f64(z[1], 1);
        vst1q_f64(out + 3, vnegq_f64(vzip1q_f64(x[0], y[0]))); out[5] = -vgetq_lane_f64(z[0], 0);
        vst1q_f64(out + 6, vnegq_f64(vzip2q_f64(x[0], y[0]))); out[8] = -vgetq_lane_f64(z[0], 1);
        vst1q_f64(out + 9, vnegq_f64(vzip1q_f64(x[1], y[1]))); out[11] = -vgetq_lane_f64(z[1], 0);
        return;
    }
    vst1q_f64(out, vzip1q_f64(x[0], y[0])); out[2] = vgetq_lane_f64(z[0], 0);
    vst1q_f64(out + 3, vnegq_f64(vaddq_f64(vzip2q_f64(x[0], y[0]), x[2]))); out[5] = -vgetq_lane_f64(z[0], 1) - vgetq_lane_f64(x[3], 0);
    vst1q_f64(out + 6, vnegq_f64(vaddq_f64(vzip1q_f64(x[1], y[1]), y[2]))); out[8] = -vgetq_lane_f64(z[1], 0) - vgetq_lane_f64(y[3], 0);
    vst1q_f64(out + 9, vnegq_f64(vaddq_f64(vzip2q_f64(x[1], y[1]), z[2]))); out[11] = -vgetq_lane_f64(z[1], 1) - vgetq_lane_f64(z[3], 0);
}

/* One density f(3,10): the twelve functions c(3,0:3,25), their terms
 * e(3,0:3,12) over R and the edge values v(5,12). */
int qa4_sto3d_build_fit(int32_t ikernel, const double *sx, const double *snx, const double *rts, const double *rps,
                        const double *sxbd, const double *dsxbd, const double *du, const double *dv, const double *edge_p, int32_t nc,
                        const double *f, double *c, double *e, double *v)
{
    if (nc != 1) return 1;
    enum { MAXF = 7 };
    const int twice = ikernel == STO_DLPN;
    sto3d_patch p;
    double rhs[MAXF][N], phi[MAXF][N], fs[3][NS], fe[3][NB];
    sto3d_patch_at(sx, snx, rts, rps, sxbd, dsxbd, &p);
    memset(rhs, 0, sizeof rhs);
    for (int k = 0; k < 3; ++k) for (int s = 0; s < NS; ++s) fs[k][s] = f[3*s + k];
    if (ikernel == STO_SLP) {
        for (int s = 0; s < NS; ++s) {
            for (int k = 0; k < 3; ++k) rhs[k][NS + s] = -fs[k][s];
            rhs[3][NS + s] = -(p.x[0][s]*fs[0][s] + p.x[1][s]*fs[1][s] + p.x[2][s]*fs[2][s]);
        }
        if (harmonic_fit_r64(4, sx, snx, sxbd, rhs[0], phi[0])) return 1;
    } else {
        double grad[3][3][NS], h[3][NS];        /* grad f_j, and g = F.n - n div f */
        nodal(NB, edge_p, (const double (*)[NS])fs, fe[0]);
        if (ikernel != STO_SLPN) {
            surface_gradients(&p, du, dv, (const double (*)[NS])fs, grad);
            for (int s = 0; s < NS; ++s) {
                const double div = grad[0][0][s] + grad[1][1][s] + grad[2][2][s];
                for (int i = 0; i < 3; ++i)
                    h[i][s] = fma(grad[0][i][s], p.n[0][s], fma(grad[1][i][s], p.n[1][s], grad[2][i][s]*p.n[2][s])) - p.n[i][s]*div;
            }
        }
        if (ikernel == STO_DLP) {
            for (int k = 0; k < 3; ++k) {
                memcpy(rhs[k], fs[k], sizeof fs[k]);
                for (int i = 0; i < 5; ++i) rhs[k][2*NS + i] = fe[k][fit_node[i]];
                for (int s = 0; s < NS; ++s) {
                    rhs[3][s] = fma(p.x[k][s], fs[k][s], rhs[3][s]);
                    rhs[3][NS + s] = fma(p.n[k][s], fs[k][s], rhs[3][NS + s]);
                    rhs[4 + k][NS + s] = -h[k][s];
                }
                for (int i = 0; i < 5; ++i) rhs[3][2*NS + i] = fma(p.e[k][fit_node[i]], fe[k][fit_node[i]], rhs[3][2*NS + i]);
            }
            for (int i = 0; i < NB; ++i) for (int k = 0; k < 3; ++k) v[5*i + k] = fe[k][i];
        } else {
            const double (*d)[NS] = twice ? (const double (*)[NS])h : (const double (*)[NS])fs, t = 1 + twice;
            double ne[3][NB], he[3][NB], along[NB], slope[NS], value[NS], bend[NS];
            nodal(NB, edge_p, (const double (*)[NS])p.n, ne[0]);
            nodal(NB, edge_p, d, he[0]);
            divergence(&p, du, dv, (const double (*)[NS])p.n, bend);
            divergence(&p, du, dv, d, slope);
            for (int s = 0; s < NS; ++s) {
                value[s] = fma(p.n[0][s], d[0][s], fma(p.n[1][s], d[1][s], p.n[2][s]*d[2][s]));
                slope[s] -= bend[s]*value[s];
            }
            for (int i = 0; i < NB; ++i) {
                along[i] = fma(ne[0][i], he[0][i], fma(ne[1][i], he[1][i], ne[2][i]*he[2][i]));
                double pe = 0;
                for (int k = 0; k < 3; ++k)
                    pe = fma(p.tau[k][i], ne[(k + 1)%3][i]*he[(k + 2)%3][i] - ne[(k + 2)%3][i]*he[(k + 1)%3][i], pe);
                double *vi = v + 5*i + (twice ? 3 : 0);
                vi[0] = pe; vi[1] = along[i];
                if (twice) for (int k = 0; k < 3; ++k) v[5*i + k] = fe[k][i];
            }
            memcpy(rhs[0], value, sizeof value);
            memcpy(rhs[0] + NS, slope, sizeof slope);
            for (int i = 0; i < 5; ++i) rhs[0][2*NS + i] = along[fit_node[i]];
            for (int k = 0; k < 3; ++k) {
                for (int s = 0; s < NS; ++s) {
                    rhs[1 + k][s] = t*p.x[k][s]*value[s] - (twice ? fs[k][s] : 0);
                    rhs[1 + k][NS + s] = t*p.x[k][s]*slope[s] + d[k][s] - t*p.n[k][s]*value[s];
                    rhs[4 + k][s] = twice ? -fs[k][s] : 0;
                    rhs[4 + k][NS + s] = d[k][s];
                }
                for (int i = 0; i < 5; ++i) {
                    const int j = fit_node[i];
                    rhs[1 + k][2*NS + i] = t*p.e[k][j]*along[j] - (twice ? fe[k][j] : 0);
                    rhs[4 + k][2*NS + i] = twice ? -fe[k][j] : 0;
                }
            }
        }
        if (harmonic_fit_r64(7, sx, snx, sxbd, rhs[0], phi[0])) return 1;
    }
    edge_basis_r64 b;
    sto3d_fields o;
    const int velocity = ikernel == STO_SLP || ikernel == STO_DLP;
    edge_basis_at(sxbd, dsxbd, &b);
    /* the DLP takes its last three functions themselves */
    if (velocity) side_gradients(4, &b, (const double (*)[N])phi, &o);
    else side_gradients(MAXF, &b, (const double (*)[N])phi, &o);
    for (int k = 0; k < N; ++k) {
        if (velocity) twelve(1, o.g[0][k], o.g[1][k], o.g[2][k], c + NFUN*k);
        else twelve(0, o.g[0][k], o.g[1][k], o.g[2][k], c + NFUN*k);
        if (velocity) for (int i = 0; i < 3; ++i) c[NFUN*k + i] += phi[ikernel == STO_SLP ? i : 4 + i][k];
    }
    for (int k = 0; k < NB; ++k) {
        if (velocity) twelve(1, o.e[0][k], o.e[1][k], o.e[2][k], e + NFUN*k);
        else twelve(0, o.e[0][k], o.e[1][k], o.e[2][k], e + NFUN*k);
        if (ikernel == STO_DLP)
            for (int i = 0; i < 3; ++i) {
                const int i1 = (i + 1)%3, i2 = (i + 2)%3;
                e[NFUN*k + i] += fe[i1][k]*p.tau[i2][k] - fe[i2][k]*p.tau[i1][k];
            }
    }
    return 0;
}

/* c(ldc,n) = a(lda,k) b(ldb,n), n = 4 or 6 and k <= 64. */
/* 2*vectors rows of c = a b for ncol = 4 or 6 columns, b row-major. */
INLINE void gemm_rows(int vectors, int ncol, int64_t k, const double *a, int64_t lda, const double *b, double *c, int64_t ldc)
{
    float64x2_t s[6][4];
    UNROLL for (int j = 0; j < ncol; ++j)
        UNROLL for (int v = 0; v < vectors; ++v) s[j][v] = vdupq_n_f64(0);
    for (int64_t i = 0; i < k; ++i, a += lda, b += 6) {
        float64x2_t p[3], x[4];
        UNROLL for (int j = 0; j < ncol/2; ++j) p[j] = vld1q_f64(b + 2*j);
        UNROLL for (int v = 0; v < vectors; ++v) x[v] = vld1q_f64(a + 2*v);
        UNROLL for (int j = 0; j < ncol/2; ++j)
            UNROLL for (int v = 0; v < vectors; ++v) {
                s[2*j][v] = vfmaq_laneq_f64(s[2*j][v], x[v], p[j], 0);
                s[2*j + 1][v] = vfmaq_laneq_f64(s[2*j + 1][v], x[v], p[j], 1);
            }
    }
    UNROLL for (int j = 0; j < ncol; ++j)
        UNROLL for (int v = 0; v < vectors; ++v) vst1q_f64(c + ldc*j + 2*v, s[j][v]);
}

INLINE void gemm(int ncol, int64_t m, int64_t k, const double *a, int64_t lda, const double *b, double *c, int64_t ldc)
{
    int64_t i = 0;
    for (; i + 8 <= m; i += 8) gemm_rows(4, ncol, k, a + i, lda, b, c + i, ldc);
    if (i + 4 <= m) { gemm_rows(2, ncol, k, a + i, lda, b, c + i, ldc); i += 4; }
    if (i + 2 <= m) { gemm_rows(1, ncol, k, a + i, lda, b, c + i, ldc); i += 2; }
    if (i < m) {
        float64x2_t s[3];
        UNROLL for (int j = 0; j < ncol/2; ++j) s[j] = vdupq_n_f64(0);
        for (int64_t l = 0; l < k; ++l)
            UNROLL for (int j = 0; j < ncol/2; ++j) s[j] = vfmaq_n_f64(s[j], vld1q_f64(b + 6*l + 2*j), a[i + lda*l]);
        UNROLL for (int j = 0; j < ncol/2; ++j) { vst1q_lane_f64(c + i + ldc*2*j, s[j], 0); vst1q_lane_f64(c + i + ldc*(2*j + 1), s[j], 1); }
    }
}

void qa4_gemm_r64(int64_t m, int64_t n, int64_t k, const double *a, int64_t lda, const double *b, int64_t ldb, double *c, int64_t ldc)
{
    enum { NODES = 64 };
    double t[NODES][6];
    for (int64_t i = 0; i < k; ++i)
        for (int64_t j = 0; j < n; ++j) t[i][j] = b[i + ldb*j];
    if (n == 6) gemm(6, m, k, a, lda, t[0], c, ldc);
    else gemm(4, m, k, a, lda, t[0], c, ldc);
}
