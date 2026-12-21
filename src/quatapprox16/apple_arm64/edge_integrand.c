/* Harmonic-reduced edge integrand fields on Apple ARM64.
 *
 * The reduction of contract_harmonic_field and the g1/g3 loop of
 * edge_integrand_packed in quaternion_edge_integrands.f90: the same sparse
 * derivative identities, accumulated as FMA chains, and the 255-column
 * contraction on NEON, SME or BLAS. NEON lanes hold two targets, so the reduced coefficients
 * are written in the row-major layout the outer products read. Targets are
 * processed in chunks so the coefficient block and fields stay small, and g3
 * is formed from each chunk's fields directly. For the SLP
 * (qa16_lap3dslp_edge_integrand_r64) a second product contracts the edge
 * harmonic values with the vector parts of at, and the edge terms are the
 * SLP's. For the four quaternion components (edge_integrand_packed0123) the
 * reduction adds a fourth field to the DLP's three: the twelve fields of the
 * left products e_p*at are these four with signs, so one product of four
 * columns per target serves all four components. For the DLP's gradient
 * (qa16_lap3ddlpn_edge_integrand_r64) each target brings four coefficient
 * sets, at and its three target derivatives, through the DLP's reduction and
 * product, and the edge terms combine their fields. */
#include <arm_neon.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "qa16_arm.h"
#include "neon_tile.h"
#include "edge_moments.h"

enum { NCOEFF = 153, NHIGHER = 150, EDGE_WIDTH = 900, CHUNK = 32, CHUNK4 = 24 };
/* Real, then imaginary, parts of the order -l..0 harmonics of degrees 1..16. */
enum { VALUE_WIDTH = 2 * (NCOEFF - 1) };

/* ---- Numerical-range guard. ----
 * The Fortran guard marks x extreme if |x| > sqrt(huge)/256 or x /= 0 and
 * |x| < sqrt(tiny). Here K is the high word of |x|-1 (as integers), which maps
 * zero to 0xffffffff. Unsigned min(K) <= 0x1fffffff covers every tiny nonzero
 * value and signed max(K) >= 0x5f6fffff covers every large value, infinity
 * and NaN. Both bounds are conservative; flagged data is rechecked exactly. */
typedef struct { uint32x4_t low; int32x4_t high; } range_scan;

static inline range_scan scan_start(void)
{
    return (range_scan){vdupq_n_u32(0xffffffffu), vdupq_n_s32(-1)};
}
static inline void scan_four(range_scan *s, float64x2_t x0, float64x2_t x1)
{
    const uint64x2_t magnitude = vdupq_n_u64(0x7fffffffffffffffull), one = vdupq_n_u64(1);
    uint64x2_t a0 = vsubq_u64(vandq_u64(vreinterpretq_u64_f64(x0), magnitude), one);
    uint64x2_t a1 = vsubq_u64(vandq_u64(vreinterpretq_u64_f64(x1), magnitude), one);
    uint32x4_t k = vuzp2q_u32(vreinterpretq_u32_u64(a0), vreinterpretq_u32_u64(a1));
    s->low = vminq_u32(s->low, k);
    s->high = vmaxq_s32(s->high, vreinterpretq_s32_u32(k));
}
static inline int scan_flagged(range_scan s)
{
    return vminvq_u32(s.low) <= 0x1fffffffu || vmaxvq_s32(s.high) >= 0x5f6fffff;
}
/* The same guard from the top 16 bits of each value (sign removed): |x| >=
 * 2^504 exactly when they are >= 0x5f70, and |x| < 2^-511 exactly when they
 * are < 0x2000, which also flags zeros; flagged data is rechecked exactly. */
typedef struct { uint16x8_t low, high; } halfword_scan;

static inline halfword_scan halfword_start(void)
{
    return (halfword_scan){vdupq_n_u16(0xffff), vdupq_n_u16(0)};
}
/* x[c] holds the real and imaginary parts of component c. With real_only the
 * imaginary halfwords are replaced by the top of 1.0, so they never flag. */
static inline void halfword_eight(halfword_scan *s, const float64x2_t x[4], int real_only)
{
    const uint32x4_t h0 = vuzp2q_u32(vreinterpretq_u32_f64(x[0]), vreinterpretq_u32_f64(x[1]));
    const uint32x4_t h1 = vuzp2q_u32(vreinterpretq_u32_f64(x[2]), vreinterpretq_u32_f64(x[3]));
    uint16x8_t top = vandq_u16(vuzp2q_u16(vreinterpretq_u16_u32(h0), vreinterpretq_u16_u32(h1)), vdupq_n_u16(0x7fff));
    if (real_only) top = vreinterpretq_u16_u32(vorrq_u32(vandq_u32(vreinterpretq_u32_u16(top), vdupq_n_u32(0xffff)),
                                                         vdupq_n_u32(0x3ff00000u)));
    s->low = vminq_u16(s->low, top);
    s->high = vmaxq_u16(s->high, top);
}
static inline int halfword_flagged(halfword_scan s)
{
    return vminvq_u16(s.low) < 0x2000 || vmaxvq_u16(s.high) >= 0x5f70;
}

static inline int extreme(double x)
{
    const double big = sqrt(DBL_MAX) / 256.0, small = sqrt(DBL_MIN);
    return fabs(x) > big || (x != 0.0 && fabs(x) < small);
}
static int any_extreme(int64_t n, const double *x)
{
    for (int64_t i = 0; i < n; ++i)
        if (extreme(x[i])) return 1;
    return 0;
}
/* Exact check of the real and imaginary parts of at(:,4:153,:). The K scan
 * passes zeros, so only a target with a value near the limits is rechecked. */
static int coefficients_extreme(int64_t m, const double *at)
{
    const int64_t count = 2 * 4 * (NCOEFF - 3);
    for (int64_t j = 0; j < m; ++j) {
        const double *x = at + (j * NCOEFF + 3) * 8;
        range_scan s = scan_start();
        for (int64_t i = 0; i < count; i += 4) scan_four(&s, vld1q_f64(x + i), vld1q_f64(x + i + 2));
        if (scan_flagged(s) && any_extreme(count, x)) return 1;
    }
    return 0;
}
static int basis_extreme(int64_t count, const double *basis)
{
    range_scan s = scan_start();
    int64_t i = 0;
    for (; i + 4 <= count; i += 4) scan_four(&s, vld1q_f64(basis + i), vld1q_f64(basis + i + 2));
    if (!scan_flagged(s) && i == count) return 0;
    return any_extreme(count, basis);
}

/* harmonics(:,column) = edge_basis(:,source-3)/dz for the global-x gradients. */
static void recover_harmonics_ld(int64_t nbd, const double *basis, const derivative_table *t, double *h, int64_t ld)
{
    for (int n = 2; n <= NTERMS; ++n)
        for (int p = 0; p < n; ++p) {
            int source = n * (n + 1) / 2 + n - p;         /* 0-based at row */
            int column = (n - 1) * (n - 1) - 1 + (p ? 2 * p - 1 : 0);
            const double scale = t->dz[n][p];
            const double *re = basis + (int64_t)(source - 3) * nbd;
            const double *im = basis + (int64_t)(NHIGHER + source - 3) * nbd;
            for (int64_t i = 0; i < nbd; ++i) {
                h[column * ld + i] = re[i] / scale;
                if (p) h[(column + 1) * ld + i] = im[i] / scale;
            }
        }
}

static void recover_harmonics(int64_t nbd, const double *basis, const derivative_table *t, double *h)
{
    recover_harmonics_ld(nbd, basis, t, h, nbd);
}

/* Transpose of the scalar DLP field reduction. The edge gradients in degrees
 * 2..16 come from the 255 real harmonics in degrees 1..15. */
void qa16_arm_edge_harmonics(int64_t nbd, const double *edge_basis, double *harmonics)
{
    derivative_table table;
    derivative_constants(&table);
    recover_harmonics(nbd, edge_basis, &table, harmonics);
}

void qa16_arm_dlp_edge_moments(int64_t m, const double *restrict product, double *restrict moments)
{
    derivative_table table;
    derivative_constants(&table);
    const field_moment zero = {{0, 0}, {0, 0}, {0, 0}};
    for (int64_t j = 0; j < m; ++j) {
        for (int n = 2; n <= NTERMS; ++n) {
            const double *base = product + 3 * HWIDTH * j + (n - 1) * (n - 1) - 1;
            double *order0 = moments + 8 * (NCOEFF * j + n * (n + 1) / 2 + n);
            field_moment lo = load_moment(base, 0), mid = load_moment(base, 1);
            zero_moment(order0, lo, mid, n, table.up[n][0]);
            for (int p = 1; p < n - 1; ++p) {
                const field_moment hi = load_moment(base, p + 1);
                nonzero_moment(order0 - 8 * p, lo, mid, hi, table.dz[n][p], table.up[n][p], table.down[n][p]);
                lo = mid;
                mid = hi;
            }
            /* Degree n-1 has no orders n or n+1. */
            nonzero_moment(order0 - 8 * (n - 1), lo, mid, zero, table.dz[n][n - 1], 0, table.down[n][n - 1]);
            nonzero_moment(order0 - 8 * n, mid, zero, zero, 0, 0, table.down[n][n]);
        }
    }
}

/* ---- Reduced coefficients of one degree for two targets (lanes). ----
 * Q[p][c] holds component c of at(:,source(p),j) for both targets. Each
 * output is dz*D + up*U - down*L as one FMA chain, where D, U and L come from
 * orders p, p-1 and p+1 of degree n; order zero keeps only the real part.
 * The translations leave exact zeros in the imaginary parts of order zero,
 * which the halfword scan skips, and in the real parts of degree 16, which
 * the K scan (exact, and passing zeros) covers instead.
 * Both lanes are always stored: the column pitch is even, and a lone last
 * target fills the second lane with a copy of itself. */
typedef struct { float64x2_t re[4], im[4]; } quaternion_pair;
typedef struct { halfword_scan halfword; range_scan k; } coefficient_scan;
enum { SCAN_HALFWORD, SCAN_REAL_ONLY, SCAN_K };

/* Component c of e_p*q is q[left_index[p][c]], negated where left_negate is
 * set (edge_integrand_packed0123's left_index and left_sign). */
static inline quaternion_pair load_pair(const double *a, const double *b, coefficient_scan *scan, int mode)
{
    float64x2_t va[4], vb[4];
    for (int c = 0; c < 4; ++c) {
        va[c] = vld1q_f64(a + 2 * c);
        vb[c] = vld1q_f64(b + 2 * c);
    }
    if (mode == SCAN_K) {
        scan_four(&scan->k, va[0], va[1]);
        scan_four(&scan->k, va[2], va[3]);
        scan_four(&scan->k, vb[0], vb[1]);
        scan_four(&scan->k, vb[2], vb[3]);
    } else {
        halfword_eight(&scan->halfword, va, mode == SCAN_REAL_ONLY);
        halfword_eight(&scan->halfword, vb, mode == SCAN_REAL_ONLY);
    }
    quaternion_pair q;
    for (int c = 0; c < 4; ++c) {
        q.re[c] = vzip1q_f64(va[c], vb[c]);
        q.im[c] = vzip2q_f64(va[c], vb[c]);
    }
    return q;
}

/* Lower term - down(n,p+1)*(vy + i*vz) and the stores of order p. */
#define FINISH_ORDER(p, L)                                                                     \
    do {                                                                                       \
        const double down = t->down[n][(p) + 1];                                               \
        re0 = vfmaq_n_f64(re0, L.re[3], down); re0 = vfmaq_n_f64(re0, L.im[2], down);          \
        re1 = vfmsq_n_f64(re1, L.re[0], down); re1 = vfmsq_n_f64(re1, L.im[1], down);          \
        re2 = vfmsq_n_f64(re2, L.re[1], down); re2 = vfmaq_n_f64(re2, L.im[0], down);          \
        const int row = base + ((p) ? 2 * (p) - 1 : 0);                                        \
        vst1q_f64(coef + row * ldb, re0);                                                      \
        vst1q_f64(coef + row * ldb + stride, re1);                                             \
        vst1q_f64(coef + row * ldb + 2 * stride, re2);                                         \
        if (fourth) {                                                                          \
            re3 = vfmaq_n_f64(re3, L.re[2], down); re3 = vfmsq_n_f64(re3, L.im[3], down);      \
            vst1q_f64(coef + row * ldb + 3 * stride, re3);                                     \
        }                                                                                      \
        if (p) {                                                                               \
            im0 = vfmaq_n_f64(im0, L.im[3], down); im0 = vfmsq_n_f64(im0, L.re[2], down);      \
            im1 = vfmsq_n_f64(im1, L.im[0], down); im1 = vfmaq_n_f64(im1, L.re[1], down);      \
            im2 = vfmsq_n_f64(im2, L.im[1], down); im2 = vfmsq_n_f64(im2, L.re[0], down);      \
            vst1q_f64(coef + (row + 1) * ldb, im0);                                            \
            vst1q_f64(coef + (row + 1) * ldb + stride, im1);                                   \
            vst1q_f64(coef + (row + 1) * ldb + 2 * stride, im2);                               \
            if (fourth) {                                                                      \
                im3 = vfmaq_n_f64(im3, L.im[2], down); im3 = vfmaq_n_f64(im3, L.re[3], down);  \
                vst1q_f64(coef + (row + 1) * ldb + 3 * stride, im3);                           \
            }                                                                                  \
        }                                                                                      \
    } while (0)
/* D = dz*[q1, q4, -q3] of order p, and -dz*q2 for the fourth field. */
#define START_ORDER(p, D)                                                                      \
    const double dz = t->dz[n][p];                                                             \
    float64x2_t re0 = vmulq_n_f64(D.re[0], dz), re1 = vmulq_n_f64(D.re[3], dz);                \
    float64x2_t re2 = vmulq_n_f64(D.re[2], -dz), re3 = vmulq_n_f64(D.re[1], -dz);              \
    float64x2_t im0 = vmulq_n_f64(D.im[0], dz), im1 = vmulq_n_f64(D.im[3], dz);                \
    float64x2_t im2 = vmulq_n_f64(D.im[2], -dz), im3 = vmulq_n_f64(D.im[1], -dz);
/* Order p >= 2 from U, D, L = orders p-1, p, p+1; loads L. */
#define GENERIC_ORDER(p, U, D, L)                                                              \
    do {                                                                                       \
        L = load_pair(at_a + (first - (p) - 1) * 8, at_b + (first - (p) - 1) * 8, &local, mode);       \
        START_ORDER(p, D)                                                                      \
        /* up(n,p-1)*(vy - i*vz), vy = [-q4, q1, q2], vz = [q3, -q2, q1]. */                   \
        const double up = t->up[n][(p) - 1];                                                   \
        re0 = vfmaq_n_f64(re0, U.im[2], up); re0 = vfmsq_n_f64(re0, U.re[3], up);              \
        im0 = vfmsq_n_f64(im0, U.im[3], up); im0 = vfmsq_n_f64(im0, U.re[2], up);              \
        re1 = vfmaq_n_f64(re1, U.re[0], up); re1 = vfmsq_n_f64(re1, U.im[1], up);              \
        im1 = vfmaq_n_f64(im1, U.im[0], up); im1 = vfmaq_n_f64(im1, U.re[1], up);              \
        re2 = vfmaq_n_f64(re2, U.re[1], up); re2 = vfmaq_n_f64(re2, U.im[0], up);              \
        im2 = vfmaq_n_f64(im2, U.im[1], up); im2 = vfmsq_n_f64(im2, U.re[0], up);              \
        if (fourth) {                                                                          \
            re3 = vfmsq_n_f64(re3, U.im[3], up); re3 = vfmsq_n_f64(re3, U.re[2], up);          \
            im3 = vfmsq_n_f64(im3, U.im[2], up); im3 = vfmaq_n_f64(im3, U.re[3], up);          \
        }                                                                                      \
        FINISH_ORDER(p, L);                                                                    \
    } while (0)

/* The DLP's three fields of degree n, and with fourth (a constant the inlining
 * folds) the fourth field of edge_integrand_packed0123 in the next column
 * block: the first field of the left product e_1*at, which with the other
 * three and their signs gives every field of e_p*at. */
static inline __attribute__((always_inline)) void
build_degree(int n, const double *at_a, const double *at_b, const derivative_table *t, double *coef,
             int64_t ldb, int64_t stride, coefficient_scan *scan, int fourth)
{
    /* Orders of degree n rotate through q0, q1 and q2. The range scans
     * accumulate locally, so successive calls do not chain through them. */
    const int first = n * (n + 1) / 2 + n;
    const int base = (n - 1) * (n - 1) - 1;
    const int mode = n == NTERMS ? SCAN_K : SCAN_HALFWORD;
    coefficient_scan local = {halfword_start(), scan_start()};
    quaternion_pair q0 = load_pair(at_a + first * 8, at_b + first * 8, &local, mode == SCAN_K ? SCAN_K : SCAN_REAL_ONLY);
    quaternion_pair q1 = load_pair(at_a + (first - 1) * 8, at_b + (first - 1) * 8, &local, mode), q2;
    {
        START_ORDER(0, q0)
        (void)im0; (void)im1; (void)im2; (void)im3;
        FINISH_ORDER(0, q1);
    }
    {
        q2 = load_pair(at_a + (first - 2) * 8, at_b + (first - 2) * 8, &local, mode);
        START_ORDER(1, q1)
        /* 2*up(n,0)*[-q4-i*q3, q1+i*q2, q2-i*q1] with real q(n,0). */
        const double c0 = 2 * t->up[n][0];
        re0 = vfmsq_n_f64(re0, q0.re[3], c0);
        im0 = vfmsq_n_f64(im0, q0.re[2], c0);
        re1 = vfmaq_n_f64(re1, q0.re[0], c0);
        im1 = vfmaq_n_f64(im1, q0.re[1], c0);
        re2 = vfmaq_n_f64(re2, q0.re[1], c0);
        im2 = vfmsq_n_f64(im2, q0.re[0], c0);
        if (fourth) {
            re3 = vfmsq_n_f64(re3, q0.re[2], c0);
            im3 = vfmaq_n_f64(im3, q0.re[3], c0);
        }
        FINISH_ORDER(1, q2);
    }
    /* From here q1 and q2 hold orders p-1 and p; order p+1 is loaded into q0. */
    int p = 2;
    for (; p + 3 <= n; p += 3) {
        GENERIC_ORDER(p, q1, q2, q0);
        GENERIC_ORDER(p + 1, q2, q0, q1);
        GENERIC_ORDER(p + 2, q0, q1, q2);
    }
    if (p < n) {
        GENERIC_ORDER(p, q1, q2, q0);
        if (p + 1 < n) GENERIC_ORDER(p + 1, q2, q0, q1);
    }
    if (mode == SCAN_K) {
        scan->k.low = vminq_u32(scan->k.low, local.k.low);
        scan->k.high = vmaxq_s32(scan->k.high, local.k.high);
    } else {
        scan->halfword.low = vminq_u16(scan->halfword.low, local.halfword.low);
        scan->halfword.high = vmaxq_u16(scan->halfword.high, local.halfword.high);
    }
}
#undef GENERIC_ORDER
#undef START_ORDER
#undef FINISH_ORDER

/* GL16 and GL24 give 48 and 72 rows. Both fit complete 12-row tiles.
 * The three fields have even pitch, so at most two columns remain. */
static inline __attribute__((always_inline))
void dlp_product(int rows, int cols, int terms, const double *harmonics, const double *coef, int ld,
                 double *field, int add)
{
    for (int i = 0; i < rows; i += 12) {
        int j = 0;
        for (; j + 4 <= cols; j += 4)
            qa16_neon_tile_update(6, 4, terms, harmonics + i, rows, coef + j, ld, field + i + j * rows, rows, add);
        if (j < cols)
            qa16_neon_tile_update(6, 2, terms, harmonics + i, rows, coef + j, ld, field + i + j * rows, rows, add);
    }
}

static void dlp_edge_product(int rows, int cols, const double *harmonics, const double *coef, double *field)
{
    dlp_product(rows, cols, HWIDTH, harmonics, coef, cols, field, 0);
}

enum { DLP_LOW_WIDTH = QA16_DLP_SPLIT * QA16_DLP_SPLIT - 1 };

/* Coefficient of one displacement mode in translated degree l. pack_displacements
 * orders each degree d as Re(0:d), Im(1:d). The imaginary translation rows
 * omit order zero. A four-mode tile can straddle the last admissible degree. */
static void dlp_weight_column(int l, int d, int order, const qa16_arm_degree_block *b,
                              const double *weights, double *at)
{
    if (l + d > NTERMS) {
        memset(at, 0, 8 * (l + 1) * sizeof(double));
    } else if (order <= d) {
        const int mode = d * (d + 1) / 2 + order;
        const double *w = weights + b->imag_offset + mode * b->imag_rows;
        for (int i = 0; i < b->imag_rows; ++i) {
            at[2 * i] = 0.0;
            at[2 * i + 1] = w[i];
        }
        memset(at + 8 * l, 0, 8 * sizeof(double));
    } else {
        const int mode = d * (d - 1) / 2 + (order - d) - 1;
        const double *w = weights + b->real_offset + mode * b->real_rows;
        for (int i = 0; i < b->real_rows; ++i) {
            at[2 * i] = w[i];
            at[2 * i + 1] = 0.0;
        }
    }
}

/* Edge degree q=l-1 and displacement degree d satisfy q+d <= 15.
 * For l=5:16 apply the derivative identities to the translation weights
 * once per density. Build four columns at a time of each of the three
 * rows-by-144 maps. The same 12-column scratch serves all 36 tiles. */
static void dlp_high_map(int rows, const double *h, const derivative_table *table,
                         const qa16_arm_degree_block *block, const double *weights, double *coef, double *map)
{
    double unit[2][8 * NCOEFF];
    int degree[QA16_DLP_MODES];
    for (int d = 0; d < NTERMS - QA16_DLP_SPLIT; ++d)
        for (int u = d * d; u < (d + 1) * (d + 1); ++u) degree[u] = d;

    for (int u = 0; u < QA16_DLP_MODES; u += 4) {
        const int top = NTERMS - degree[u];
        for (int l = QA16_DLP_SPLIT + 1; l <= top; ++l) {
            const int start = l * (l + 1) / 2;
            for (int j = 0; j < 4; j += 2) {
                for (int lane = 0; lane < 2; ++lane) {
                    const int v = u + j + lane, d = degree[v];
                    dlp_weight_column(l, d, v - d * d, block + l, weights, unit[lane] + 8 * start);
                }
                coefficient_scan scan = {halfword_start(), scan_start()};
                build_degree(l, unit[0], unit[1], table, coef + j, 12, 4, &scan, 0);
            }
        }
        const int terms = top * top - 1 - DLP_LOW_WIDTH;
        for (int c = 0; c < 3; ++c)
            dlp_product(rows, 4, terms, h + DLP_LOW_WIDTH * rows, coef + DLP_LOW_WIDTH * 12 + c * 4,
                        12, map + (size_t)(c * QA16_DLP_MODES + u) * rows, 0);
    }
}

/* ---- g1 and g3 for one target from its three field columns. ----
 * With constant (the SLP), v1..v3 are the value columns and
 *   g1 = (a.(f+linear) - tangent.constant)/R,  g3 = -b.v/R^3,
 * a = r x tangent and b = (r r^T - |r|^2 I) tangent; otherwise (the DLP)
 *   g1 = tangent.linear/R,  g3 = b.f/R^3,
 * and with f4 (edge_integrand_packed0123) for each quaternion component p,
 * from linear + 3p into g1 and g3 + nbd*p, with the fields of e_p*at:
 *   p = 0: ( f1,  f2,  f3),   p = 1: (f4, -f3, f2),
 *   p = 2: ( f3,  f4, -f1),   p = 3: (-f2, f1, f4). */
static void edge_terms(int64_t nbd, const double *s, const double *tangent, const double *target,
                       const double *linear, const double *f1, const double *f2, const double *f3,
                       const double *constant, const double *v1, const double *v2, const double *v3,
                       double *g1, double *g3, const double *f4)
{
    const double *sx = s, *sy = s + nbd, *sz = s + 2 * nbd;
    const double *t1 = tangent, *t2 = tangent + nbd, *t3 = tangent + 2 * nbd;
    int64_t i = 0;
    const float64x2_t px = vdupq_n_f64(target[0]), py = vdupq_n_f64(target[1]), pz = vdupq_n_f64(target[2]);
    const float64x2_t l1 = vdupq_n_f64(linear[0]), l2 = vdupq_n_f64(linear[1]), l3 = vdupq_n_f64(linear[2]);
    const float64x2_t one = vdupq_n_f64(1.0);
    if (constant) {
        const float64x2_t c1 = vdupq_n_f64(constant[0]), c2 = vdupq_n_f64(constant[1]);
        const float64x2_t c3 = vdupq_n_f64(constant[2]);
        for (; i + 2 <= nbd; i += 2) {
            float64x2_t r1 = vsubq_f64(vld1q_f64(sx + i), px), r2 = vsubq_f64(vld1q_f64(sy + i), py);
            float64x2_t r3 = vsubq_f64(vld1q_f64(sz + i), pz);
            float64x2_t a = vld1q_f64(t1 + i), b = vld1q_f64(t2 + i), c = vld1q_f64(t3 + i);
            float64x2_t xx = vmulq_f64(r1, r1), yy = vmulq_f64(r2, r2), zz = vmulq_f64(r3, r3);
            float64x2_t xy = vmulq_f64(r1, r2), xz = vmulq_f64(r1, r3), yz = vmulq_f64(r2, r3);
            float64x2_t xxyy = vaddq_f64(xx, yy);
            float64x2_t rinv = vdivq_f64(one, vsqrtq_f64(vaddq_f64(xxyy, zz)));
            float64x2_t a1 = vsubq_f64(vmulq_f64(r2, c), vmulq_f64(r3, b));
            float64x2_t a2 = vsubq_f64(vmulq_f64(r3, a), vmulq_f64(r1, c));
            float64x2_t a3 = vsubq_f64(vmulq_f64(r1, b), vmulq_f64(r2, a));
            float64x2_t cross = vaddq_f64(vaddq_f64(vmulq_f64(a1, vaddq_f64(vld1q_f64(f1 + i), l1)),
                                                    vmulq_f64(a2, vaddq_f64(vld1q_f64(f2 + i), l2))),
                                          vmulq_f64(a3, vaddq_f64(vld1q_f64(f3 + i), l3)));
            float64x2_t dot = vaddq_f64(vaddq_f64(vmulq_f64(a, c1), vmulq_f64(b, c2)), vmulq_f64(c, c3));
            vst1q_f64(g1 + i, vmulq_f64(rinv, vsubq_f64(cross, dot)));
            float64x2_t e1 = vaddq_f64(vaddq_f64(vnegq_f64(vmulq_f64(vaddq_f64(yy, zz), a)), vmulq_f64(xy, b)), vmulq_f64(xz, c));
            float64x2_t e2 = vaddq_f64(vsubq_f64(vmulq_f64(xy, a), vmulq_f64(vaddq_f64(xx, zz), b)), vmulq_f64(yz, c));
            float64x2_t e3 = vsubq_f64(vaddq_f64(vmulq_f64(xz, a), vmulq_f64(yz, b)), vmulq_f64(xxyy, c));
            float64x2_t value = vaddq_f64(vaddq_f64(vmulq_f64(e1, vld1q_f64(v1 + i)), vmulq_f64(e2, vld1q_f64(v2 + i))),
                                          vmulq_f64(e3, vld1q_f64(v3 + i)));
            vst1q_f64(g3 + i, vnegq_f64(vmulq_f64(vmulq_f64(vmulq_f64(rinv, rinv), rinv), value)));
        }
        for (; i < nbd; ++i) {
            double r1 = sx[i] - target[0], r2 = sy[i] - target[1], r3 = sz[i] - target[2];
            double xx = r1 * r1, yy = r2 * r2, zz = r3 * r3, xy = r1 * r2, xz = r1 * r3, yz = r2 * r3;
            double rinv = 1.0 / sqrt((xx + yy) + zz);
            double a1 = r2 * t3[i] - r3 * t2[i], a2 = r3 * t1[i] - r1 * t3[i], a3 = r1 * t2[i] - r2 * t1[i];
            double cross = (a1 * (f1[i] + linear[0]) + a2 * (f2[i] + linear[1])) + a3 * (f3[i] + linear[2]);
            double dot = (t1[i] * constant[0] + t2[i] * constant[1]) + t3[i] * constant[2];
            g1[i] = rinv * (cross - dot);
            double e1 = (-((yy + zz) * t1[i]) + xy * t2[i]) + xz * t3[i];
            double e2 = (xy * t1[i] - (xx + zz) * t2[i]) + yz * t3[i];
            double e3 = (xz * t1[i] + yz * t2[i]) - (xx + yy) * t3[i];
            g3[i] = -(rinv * rinv * rinv * ((e1 * v1[i] + e2 * v2[i]) + e3 * v3[i]));
        }
        return;
    }
    if (f4) {
        const float64x2_t m1 = vdupq_n_f64(linear[3]), m2 = vdupq_n_f64(linear[4]), m3 = vdupq_n_f64(linear[5]);
        const float64x2_t n1 = vdupq_n_f64(linear[6]), n2 = vdupq_n_f64(linear[7]), n3 = vdupq_n_f64(linear[8]);
        const float64x2_t o1 = vdupq_n_f64(linear[9]), o2 = vdupq_n_f64(linear[10]), o3 = vdupq_n_f64(linear[11]);
        for (; i + 2 <= nbd; i += 2) {
            float64x2_t r1 = vsubq_f64(vld1q_f64(sx + i), px), r2 = vsubq_f64(vld1q_f64(sy + i), py);
            float64x2_t r3 = vsubq_f64(vld1q_f64(sz + i), pz);
            float64x2_t a = vld1q_f64(t1 + i), b = vld1q_f64(t2 + i), c = vld1q_f64(t3 + i);
            float64x2_t xx = vmulq_f64(r1, r1), yy = vmulq_f64(r2, r2), zz = vmulq_f64(r3, r3);
            float64x2_t xy = vmulq_f64(r1, r2), xz = vmulq_f64(r1, r3), yz = vmulq_f64(r2, r3);
            float64x2_t xxyy = vaddq_f64(xx, yy);
            float64x2_t rinv = vdivq_f64(one, vsqrtq_f64(vaddq_f64(xxyy, zz)));
            float64x2_t rinv3 = vmulq_f64(vmulq_f64(rinv, rinv), rinv);
            float64x2_t e1 = vaddq_f64(vaddq_f64(vnegq_f64(vmulq_f64(vaddq_f64(yy, zz), a)), vmulq_f64(xy, b)), vmulq_f64(xz, c));
            float64x2_t e2 = vaddq_f64(vsubq_f64(vmulq_f64(xy, a), vmulq_f64(vaddq_f64(xx, zz), b)), vmulq_f64(yz, c));
            float64x2_t e3 = vsubq_f64(vaddq_f64(vmulq_f64(xz, a), vmulq_f64(yz, b)), vmulq_f64(xxyy, c));
            float64x2_t fa = vld1q_f64(f1 + i), fb = vld1q_f64(f2 + i), fc = vld1q_f64(f3 + i), fd = vld1q_f64(f4 + i);
            float64x2_t d0 = vaddq_f64(vaddq_f64(vmulq_f64(a, l1), vmulq_f64(b, l2)), vmulq_f64(c, l3));
            float64x2_t d1 = vaddq_f64(vaddq_f64(vmulq_f64(a, m1), vmulq_f64(b, m2)), vmulq_f64(c, m3));
            float64x2_t d2 = vaddq_f64(vaddq_f64(vmulq_f64(a, n1), vmulq_f64(b, n2)), vmulq_f64(c, n3));
            float64x2_t d3 = vaddq_f64(vaddq_f64(vmulq_f64(a, o1), vmulq_f64(b, o2)), vmulq_f64(c, o3));
            vst1q_f64(g1 + i, vmulq_f64(rinv, d0));
            vst1q_f64(g1 + nbd + i, vmulq_f64(rinv, d1));
            vst1q_f64(g1 + 2 * nbd + i, vmulq_f64(rinv, d2));
            vst1q_f64(g1 + 3 * nbd + i, vmulq_f64(rinv, d3));
            float64x2_t h0 = vaddq_f64(vaddq_f64(vmulq_f64(e1, fa), vmulq_f64(e2, fb)), vmulq_f64(e3, fc));
            float64x2_t h1 = vaddq_f64(vsubq_f64(vmulq_f64(e1, fd), vmulq_f64(e2, fc)), vmulq_f64(e3, fb));
            float64x2_t h2 = vsubq_f64(vaddq_f64(vmulq_f64(e1, fc), vmulq_f64(e2, fd)), vmulq_f64(e3, fa));
            float64x2_t h3 = vaddq_f64(vsubq_f64(vmulq_f64(e2, fa), vmulq_f64(e1, fb)), vmulq_f64(e3, fd));
            vst1q_f64(g3 + i, vmulq_f64(rinv3, h0));
            vst1q_f64(g3 + nbd + i, vmulq_f64(rinv3, h1));
            vst1q_f64(g3 + 2 * nbd + i, vmulq_f64(rinv3, h2));
            vst1q_f64(g3 + 3 * nbd + i, vmulq_f64(rinv3, h3));
        }
        for (; i < nbd; ++i) {
            double r1 = sx[i] - target[0], r2 = sy[i] - target[1], r3 = sz[i] - target[2];
            double xx = r1 * r1, yy = r2 * r2, zz = r3 * r3, xy = r1 * r2, xz = r1 * r3, yz = r2 * r3;
            double rinv = 1.0 / sqrt((xx + yy) + zz), rinv3 = rinv * rinv * rinv;
            double e1 = (-((yy + zz) * t1[i]) + xy * t2[i]) + xz * t3[i];
            double e2 = (xy * t1[i] - (xx + zz) * t2[i]) + yz * t3[i];
            double e3 = (xz * t1[i] + yz * t2[i]) - (xx + yy) * t3[i];
            double fa = f1[i], fb = f2[i], fc = f3[i], fd = f4[i];
            for (int p = 0; p < 4; ++p) {
                const double *l = linear + 3 * p;
                g1[nbd * p + i] = rinv * ((t1[i] * l[0] + t2[i] * l[1]) + t3[i] * l[2]);
            }
            g3[i] = rinv3 * ((e1 * fa + e2 * fb) + e3 * fc);
            g3[nbd + i] = rinv3 * ((e1 * fd - e2 * fc) + e3 * fb);
            g3[2 * nbd + i] = rinv3 * ((e1 * fc + e2 * fd) - e3 * fa);
            g3[3 * nbd + i] = rinv3 * ((e2 * fa - e1 * fb) + e3 * fd);
        }
        return;
    }
    for (; i + 2 <= nbd; i += 2) {
        float64x2_t r1 = vsubq_f64(vld1q_f64(sx + i), px), r2 = vsubq_f64(vld1q_f64(sy + i), py);
        float64x2_t r3 = vsubq_f64(vld1q_f64(sz + i), pz);
        float64x2_t a = vld1q_f64(t1 + i), b = vld1q_f64(t2 + i), c = vld1q_f64(t3 + i);
        float64x2_t xx = vmulq_f64(r1, r1), yy = vmulq_f64(r2, r2), zz = vmulq_f64(r3, r3);
        float64x2_t xy = vmulq_f64(r1, r2), xz = vmulq_f64(r1, r3), yz = vmulq_f64(r2, r3);
        float64x2_t xxyy = vaddq_f64(xx, yy);
        float64x2_t rinv = vdivq_f64(one, vsqrtq_f64(vaddq_f64(xxyy, zz)));
        float64x2_t dot = vaddq_f64(vaddq_f64(vmulq_f64(a, l1), vmulq_f64(b, l2)), vmulq_f64(c, l3));
        vst1q_f64(g1 + i, vmulq_f64(rinv, dot));
        float64x2_t e1 = vaddq_f64(vaddq_f64(vnegq_f64(vmulq_f64(vaddq_f64(yy, zz), a)), vmulq_f64(xy, b)), vmulq_f64(xz, c));
        float64x2_t e2 = vaddq_f64(vsubq_f64(vmulq_f64(xy, a), vmulq_f64(vaddq_f64(xx, zz), b)), vmulq_f64(yz, c));
        float64x2_t e3 = vsubq_f64(vaddq_f64(vmulq_f64(xz, a), vmulq_f64(yz, b)), vmulq_f64(xxyy, c));
        float64x2_t field = vaddq_f64(vaddq_f64(vmulq_f64(e1, vld1q_f64(f1 + i)), vmulq_f64(e2, vld1q_f64(f2 + i))),
                                      vmulq_f64(e3, vld1q_f64(f3 + i)));
        vst1q_f64(g3 + i, vmulq_f64(vmulq_f64(vmulq_f64(rinv, rinv), rinv), field));
    }
    for (; i < nbd; ++i) {
        double r1 = sx[i] - target[0], r2 = sy[i] - target[1], r3 = sz[i] - target[2];
        double xx = r1 * r1, yy = r2 * r2, zz = r3 * r3, xy = r1 * r2, xz = r1 * r3, yz = r2 * r3;
        double rinv = 1.0 / sqrt((xx + yy) + zz);
        g1[i] = rinv * ((t1[i] * linear[0] + t2[i] * linear[1]) + t3[i] * linear[2]);
        double e1 = (-((yy + zz) * t1[i]) + xy * t2[i]) + xz * t3[i];
        double e2 = (xy * t1[i] - (xx + zz) * t2[i]) + yz * t3[i];
        double e3 = (xz * t1[i] + yz * t2[i]) - (xx + yy) * t3[i];
        g3[i] = rinv * rinv * rinv * ((e1 * f1[i] + e2 * f2[i]) + e3 * f3[i]);
    }
}

/* edge_field(conjg(at),linear_basis) for the two degree-one orders
 * (-1,0). Their gradients are (0,-s,i*s) and (1,0,0), respectively. */
static void dlp_linear_terms(const double *at, double *linear, double *gas)
{
    const double s = sqrt(2.0) / 2.0;
    const double *p = at + 8, *r = at + 16;
    linear[0] = (p[5] * s + p[6] * s) + r[0];
    linear[1] = (-p[0] * s - p[3] * s) + r[6];
    linear[2] = (p[1] * s - p[2] * s) - r[4];
    *gas = (-p[4] * s + p[7] * s) + r[2];
}

int qa16_arm_dlp_split_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                            const double *dsxbd, const double *edge_basis, const double *low, const double *z,
                            const qa16_arm_degree_block *block, const double *weights,
                            double *g1, double *g3, double *gas, double *f0)
{
    enum { LOW_STRIDE = 8 * QA16_DLP_LOW, MAP_WIDTH = 3 * QA16_DLP_MODES, WIDTH = 3 * QA16_DLP_BATCH };
    if (nbd == 0) {
        double linear[3];
        for (int64_t j = 0; j < m; ++j) dlp_linear_terms(low + j * LOW_STRIDE, linear, gas + j);
        return 0;
    }
    /* Pad only the internal products. GL16 and GL24 already fill whole tiles. */
    if (nbd < 0 || nbd > INT_MAX / HWIDTH - 11) return 1;
    const int rows = ((int)nbd + 11) / 12 * 12;
    const int ncoef = 12 * HWIDTH;
    _Static_assert(12 * HWIDTH >= WIDTH * DLP_LOW_WIDTH, "insufficient low-degree scratch");
    const size_t size = (size_t)rows * (HWIDTH + MAP_WIDTH + WIDTH) + ncoef + 6 * nbd;
    double *h = malloc(size * sizeof(double));
    if (!h) return 1;
    double *map = h + HWIDTH * rows, *field = map + (size_t)MAP_WIDTH * rows;
    double *coef = field + WIDTH * rows, *points = coef + ncoef, *tangents = points + 3 * nbd;
    derivative_table table;
    derivative_constants(&table);
    if (rows != nbd) memset(h, 0, (size_t)rows * HWIDTH * sizeof(double));
    recover_harmonics_ld(nbd, edge_basis, &table, h, rows);
    dlp_high_map(rows, h, &table, block, weights, coef, map);
    for (int64_t i = 0; i < nbd; ++i)
        for (int c = 0; c < 3; ++c) {
            points[c * nbd + i] = sxbd[3 * i + c];
            tangents[c * nbd + i] = dsxbd[3 * i + c];
        }

    for (int64_t j0 = 0; j0 < m; j0 += QA16_DLP_BATCH) {
        const int count = m - j0 < QA16_DLP_BATCH ? (int)(m - j0) : QA16_DLP_BATCH;
        const int pitch = (count + 1) & ~1, cols = 3 * pitch;
        coefficient_scan scan = {halfword_start(), scan_start()};
        for (int t = 0; t < count; t += 2) {
            const double *a = low + (j0 + t) * LOW_STRIDE;
            const double *b = t + 1 < count ? a + LOW_STRIDE : a;
            for (int l = 2; l <= QA16_DLP_SPLIT; ++l)
                build_degree(l, a, b, &table, coef + t, cols, pitch, &scan, 0);
        }
        dlp_product(rows, cols, DLP_LOW_WIDTH, h, coef, cols, field, 0);
        for (int c = 0; c < 3; ++c)
            dlp_product(rows, pitch, QA16_DLP_MODES, map + (size_t)c * QA16_DLP_MODES * rows,
                        z + j0 * QA16_DLP_MODES, QA16_DLP_BATCH, field + c * pitch * rows, 1);

        for (int t = 0; t < count; ++t) {
            const int64_t j = j0 + t;
            double linear[3];
            dlp_linear_terms(low + j * LOW_STRIDE, linear, gas + j);
            const double *f = field + t * rows;
            if (f0)
                for (int c = 0; c < 3; ++c)
                    memcpy(f0 + (3 * j + c) * nbd, f + c * pitch * rows, (size_t)nbd * sizeof(double));
            edge_terms(nbd, points, tangents, tx + 3 * j, linear, f, f + pitch * rows, f + 2 * pitch * rows,
                       NULL, NULL, NULL, NULL, g1 + j * nbd, g3 + j * nbd, NULL);
        }
    }
    free(h);
    return 0;
}

/* For degrees 5:16, form the four edge maps once per fit. Each tile
 * holds four displacement modes for each of the four fields. */
static void slpn_high_map(int rows, const double *h, const derivative_table *table,
                          const qa16_arm_degree_block *block, const double *weights, double *coef, double *map)
{
    double unit[2][8 * NCOEFF];
    int degree[QA16_DLP_MODES];
    for (int d = 0; d < NTERMS - QA16_DLP_SPLIT; ++d)
        for (int u = d * d; u < (d + 1) * (d + 1); ++u) degree[u] = d;

    for (int u = 0; u < QA16_DLP_MODES; u += 4) {
        const int top = NTERMS - degree[u];
        for (int l = QA16_DLP_SPLIT + 1; l <= top; ++l) {
            const int start = l * (l + 1) / 2;
            for (int j = 0; j < 4; j += 2) {
                for (int lane = 0; lane < 2; ++lane) {
                    const int v = u + j + lane, d = degree[v];
                    dlp_weight_column(l, d, v - d * d, block + l, weights, unit[lane] + 8 * start);
                }
                coefficient_scan scan = {halfword_start(), scan_start()};
                build_degree(l, unit[0], unit[1], table, coef + j, 16, 4, &scan, 1);
            }
        }
        const int terms = top * top - 1 - DLP_LOW_WIDTH;
        for (int c = 0; c < 4; ++c)
            dlp_product(rows, 4, terms, h + DLP_LOW_WIDTH * rows, coef + DLP_LOW_WIDTH * 16 + c * 4,
                        16, map + (size_t)(c * QA16_DLP_MODES + u) * rows, 0);
    }
}

/* Apply 1, i, j and k on the left to the two degree-one orders.
 * The signed permutations commute with complex conjugation. */
static inline void slpn_linear_terms(const double *at, double *linear, double *gas)
{
    static const int index[4][4] = {{0, 1, 2, 3}, {1, 0, 3, 2}, {2, 3, 0, 1}, {3, 2, 1, 0}};
    static const double sign[4][4] = {{1, 1, 1, 1}, {-1, 1, -1, 1}, {-1, 1, 1, -1}, {-1, -1, 1, 1}};
    for (int p = 0; p < 4; ++p) {
        double q[24];
        for (int k = 8; k <= 16; k += 8)
            for (int c = 0; c < 4; ++c)
                for (int i = 0; i < 2; ++i)
                    q[k + 2 * c + i] = sign[p][c] * at[k + 2 * index[p][c] + i];
        dlp_linear_terms(q, linear + 3 * p, gas + p);
    }
}

int qa16_arm_slpn_split_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                             const double *dsxbd, const double *edge_basis, const double *low, const double *z,
                             const qa16_arm_degree_block *block, const double *weights,
                             double *g1, double *g3, double *gas, double *f0)
{
    enum { LOW_STRIDE = 8 * QA16_DLP_LOW, MAP_WIDTH = 4 * QA16_DLP_MODES, WIDTH = 4 * QA16_DLP_BATCH };
    if (nbd == 0) {
        double linear[12];
        for (int64_t j = 0; j < m; ++j) slpn_linear_terms(low + j * LOW_STRIDE, linear, gas + 4 * j);
        return 0;
    }
    /* Pad only the internal products. GL16 and GL24 already fill whole tiles. */
    if (nbd < 0 || nbd > INT_MAX / HWIDTH - 11) return 1;
    const int rows = ((int)nbd + 11) / 12 * 12;
    const int ncoef = 16 * HWIDTH;
    _Static_assert(16 * HWIDTH >= WIDTH * DLP_LOW_WIDTH, "insufficient low-degree scratch");
    const size_t size = (size_t)rows * (HWIDTH + MAP_WIDTH + WIDTH) + ncoef + 6 * nbd;
    double *h = malloc(size * sizeof(double));
    if (!h) return 1;
    double *map = h + HWIDTH * rows, *field = map + (size_t)MAP_WIDTH * rows;
    double *coef = field + WIDTH * rows, *points = coef + ncoef, *tangents = points + 3 * nbd;
    derivative_table table;
    derivative_constants(&table);
    if (rows != nbd) memset(h, 0, (size_t)rows * HWIDTH * sizeof(double));
    recover_harmonics_ld(nbd, edge_basis, &table, h, rows);
    slpn_high_map(rows, h, &table, block, weights, coef, map);
    for (int64_t i = 0; i < nbd; ++i)
        for (int c = 0; c < 3; ++c) {
            points[c * nbd + i] = sxbd[3 * i + c];
            tangents[c * nbd + i] = dsxbd[3 * i + c];
        }

    for (int64_t j0 = 0; j0 < m; j0 += QA16_DLP_BATCH) {
        const int count = m - j0 < QA16_DLP_BATCH ? (int)(m - j0) : QA16_DLP_BATCH;
        const int pitch = (count + 1) & ~1, cols = 4 * pitch;
        coefficient_scan scan = {halfword_start(), scan_start()};
        for (int t = 0; t < count; t += 2) {
            const double *a = low + (j0 + t) * LOW_STRIDE;
            const double *b = t + 1 < count ? a + LOW_STRIDE : a;
            for (int l = 2; l <= QA16_DLP_SPLIT; ++l)
                build_degree(l, a, b, &table, coef + t, cols, pitch, &scan, 1);
        }
        dlp_product(rows, cols, DLP_LOW_WIDTH, h, coef, cols, field, 0);
        for (int c = 0; c < 4; ++c)
            dlp_product(rows, pitch, QA16_DLP_MODES, map + (size_t)c * QA16_DLP_MODES * rows,
                        z + j0 * QA16_DLP_MODES, QA16_DLP_BATCH, field + c * pitch * rows, 1);

        for (int t = 0; t < count; ++t) {
            const int64_t j = j0 + t;
            double linear[12];
            slpn_linear_terms(low + j * LOW_STRIDE, linear, gas + 4 * j);
            const double *f = field + t * rows;
            if (f0)
                for (int c = 0; c < 4; ++c)
                    memcpy(f0 + (4 * j + c) * nbd, f + c * pitch * rows, (size_t)nbd * sizeof(double));
            edge_terms(nbd, points, tangents, tx + 3 * j, linear, f, f + pitch * rows, f + 2 * pitch * rows,
                       NULL, NULL, NULL, NULL, g1 + 4 * j * nbd, g3 + 4 * j * nbd, f + 3 * pitch * rows);
        }
    }
    free(h);
    return 0;
}

/* The SLP value basis starts at degree one. In each displacement degree,
 * real modes multiply imaginary edge harmonics and imaginary modes multiply
 * real edge harmonics. The next group overwrites the padding column of an
 * odd group. Reserve one extra column for the final group of each field. */
enum { SLP_LOW_VALUES = QA16_DLP_LOW - 1, SLP_MAP_STRIDE = QA16_DLP_MODES + 1 };

static void slp_value_high_map(int rows, const double *edge_values, const qa16_arm_degree_block *block,
                               const double *weights, double *coef, double *map)
{
    for (int d = 0; d < NTERMS - QA16_DLP_SPLIT; ++d) {
        const int top = NTERMS - d;
        const int terms = (top + 1) * (top + 2) / 2 - QA16_DLP_LOW;
        for (int imag = 0; imag <= 1; ++imag) {
            const int count = d + 1 - imag;
            if (!count) continue;
            const int pitch = (count + 1) & ~1;
            const int base = d * d + (imag ? d + 1 : 0);
            const int start = d * (imag ? d - 1 : d + 1) / 2;
            const double *v = edge_values + (SLP_LOW_VALUES + (imag ? 0 : NCOEFF - 1)) * rows;
            for (int l = QA16_DLP_SPLIT + 1; l <= top; ++l) {
                const qa16_arm_degree_block b = block[l];
                const int width = imag ? b.real_rows : b.imag_rows;
                const double *w = weights + (imag ? b.real_offset : b.imag_offset) + start * width;
                const int first = l * (l + 1) / 2 - QA16_DLP_LOW;
                for (int k = 0; k <= l; ++k) {
                    double *dst = coef + (first + k) * 3 * pitch;
                    /* The imaginary translation omits the order-zero row. */
                    if (!imag && k == l) {
                        memset(dst, 0, 3 * pitch * sizeof(double));
                        continue;
                    }
                    for (int c = 0; c < 3; ++c) {
                        for (int t = 0; t < count; ++t)
                            dst[c * pitch + t] = w[t * width + 4 * k + 1 + c];
                        if (count < pitch) dst[c * pitch + count] = 0;
                    }
                }
            }
            for (int c = 0; c < 3; ++c)
                dlp_product(rows, pitch, terms, v, coef + c * pitch, 3 * pitch,
                            map + (size_t)(c * SLP_MAP_STRIDE + base) * rows, 0);
        }
    }
}

int qa16_arm_slp_split_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                            const double *dsxbd, const double *edge_basis, const double *edge_values,
                            const double *low_d, const double *low_g, const double *z,
                            const qa16_arm_degree_block *block, const double *weights_d, const double *weights_g,
                            double *g1, double *g3, double *gas, double *f0)
{
    enum { LOW_STRIDE = 8 * QA16_DLP_LOW, WIDTH = 3 * QA16_DLP_BATCH,
           MAP_WIDTH = 3 * (2 * QA16_DLP_MODES + SLP_MAP_STRIDE),
           MAX_PITCH = (NTERMS - QA16_DLP_SPLIT + 1) & ~1,
           NCOEF = 3 * MAX_PITCH * (NCOEFF - QA16_DLP_LOW) };
    if (nbd == 0) {
        for (int64_t j = 0; j < m; ++j) {
            double linear[3];
            dlp_linear_terms(low_g + j * LOW_STRIDE, linear, gas + j);
            gas[j] += low_d[j * LOW_STRIDE];
        }
        return 0;
    }
    if (nbd < 0 || nbd > INT_MAX / VALUE_WIDTH - 11) return 1;
    const int rows = ((int)nbd + 11) / 12 * 12;
    _Static_assert(NCOEF >= 12 * HWIDTH && NCOEF >= WIDTH * DLP_LOW_WIDTH &&
                   NCOEF >= 2 * WIDTH * SLP_LOW_VALUES, "insufficient SLP coefficient scratch");
    const int padding = rows == nbd ? 0 : VALUE_WIDTH;
    const size_t size = (size_t)rows * (HWIDTH + MAP_WIDTH + 3 * WIDTH + padding) + NCOEF + 6 * nbd;
    double *h = malloc(size * sizeof(double));
    if (!h) return 1;
    double *grad_map = h + HWIDTH * rows, *value_map = grad_map + (size_t)3 * QA16_DLP_MODES * rows;
    double *field = value_map + (size_t)3 * SLP_MAP_STRIDE * rows, *phi = field + WIDTH * rows;
    double *map_g = phi + WIDTH * rows, *field_g = map_g + (size_t)3 * QA16_DLP_MODES * rows;
    double *coef = field_g + WIDTH * rows, *points = coef + NCOEF, *tangents = points + 3 * nbd;
    /* GL16 and GL24 fill complete tiles and read edge_values in place. */
    if (padding) {
        double *padded = tangents + 3 * nbd;
        memset(h, 0, (size_t)rows * HWIDTH * sizeof(double));
        memset(padded, 0, (size_t)rows * VALUE_WIDTH * sizeof(double));
        for (int k = 0; k < VALUE_WIDTH; ++k)
            memcpy(padded + k * rows, edge_values + k * nbd, (size_t)nbd * sizeof(double));
        edge_values = padded;
    }

    /* edge_terms uses -b.value / R^3 for SLP. Form value(d) - grad(g)
     * before multiplying the high-degree maps by the 144 shared modes. */
    derivative_table table;
    derivative_constants(&table);
    recover_harmonics_ld(nbd, edge_basis, &table, h, rows);
    dlp_high_map(rows, h, &table, block, weights_d, coef, grad_map);
    slp_value_high_map(rows, edge_values, block, weights_d, coef, value_map);
    dlp_high_map(rows, h, &table, block, weights_g, coef, map_g);
    for (int c = 0; c < 3; ++c) {
        double *dst = value_map + (size_t)c * SLP_MAP_STRIDE * rows;
        const double *src = map_g + (size_t)c * QA16_DLP_MODES * rows;
        for (int i = 0; i < QA16_DLP_MODES * rows; ++i) dst[i] -= src[i];
    }
    for (int64_t i = 0; i < nbd; ++i)
        for (int c = 0; c < 3; ++c) {
            points[c * nbd + i] = sxbd[3 * i + c];
            tangents[c * nbd + i] = dsxbd[3 * i + c];
        }

    for (int64_t j0 = 0; j0 < m; j0 += QA16_DLP_BATCH) {
        const int count = m - j0 < QA16_DLP_BATCH ? (int)(m - j0) : QA16_DLP_BATCH;
        const int pitch = (count + 1) & ~1, cols = 3 * pitch;
        for (int fit = 0; fit < 2; ++fit) {
            const double *low = fit == 0 ? low_d : low_g;
            coefficient_scan scan = {halfword_start(), scan_start()};
            for (int t = 0; t < count; t += 2) {
                const double *a = low + (j0 + t) * LOW_STRIDE;
                const double *b = t + 1 < count ? a + LOW_STRIDE : a;
                for (int l = 2; l <= QA16_DLP_SPLIT; ++l)
                    build_degree(l, a, b, &table, coef + t, cols, pitch, &scan, 0);
            }
            dlp_product(rows, cols, DLP_LOW_WIDTH, h, coef, cols, fit == 0 ? field : field_g, 0);
        }

        /* The value product takes the three vector components of degrees
         * 1:4 in the real and imaginary column order of edge_values. */
        for (int k = 0; k < SLP_LOW_VALUES; ++k) {
            double *cr = coef + k * cols, *ci = coef + (SLP_LOW_VALUES + k) * cols;
            for (int t = 0; t < pitch; ++t) {
                const double *at = low_d + (j0 + (t < count ? t : count - 1)) * LOW_STRIDE + 8 * (k + 1);
                for (int c = 0; c < 3; ++c) {
                    cr[c * pitch + t] = at[2 + 2 * c];
                    ci[c * pitch + t] = at[3 + 2 * c];
                }
            }
        }
        dlp_product(rows, cols, SLP_LOW_VALUES, edge_values, coef, cols, phi, 0);
        dlp_product(rows, cols, SLP_LOW_VALUES, edge_values + (NCOEFF - 1) * rows,
                    coef + SLP_LOW_VALUES * cols, cols, phi, 1);
        for (int i = 0; i < cols * rows; ++i) phi[i] -= field_g[i];
        for (int c = 0; c < 3; ++c) {
            dlp_product(rows, pitch, QA16_DLP_MODES, grad_map + (size_t)c * QA16_DLP_MODES * rows,
                        z + j0 * QA16_DLP_MODES, QA16_DLP_BATCH, field + c * pitch * rows, 1);
            dlp_product(rows, pitch, QA16_DLP_MODES, value_map + (size_t)c * SLP_MAP_STRIDE * rows,
                        z + j0 * QA16_DLP_MODES, QA16_DLP_BATCH, phi + c * pitch * rows, 1);
        }

        for (int t = 0; t < count; ++t) {
            const int64_t j = j0 + t;
            const double *at = low_d + j * LOW_STRIDE, *f = field + t * rows, *v = phi + t * rows;
            double linear[3], linear_g[3], unused, gas_g;
            dlp_linear_terms(at, linear, &unused);
            dlp_linear_terms(low_g + j * LOW_STRIDE, linear_g, &gas_g);
            const double constant[3] = {at[2] - linear_g[0], at[4] - linear_g[1], at[6] - linear_g[2]};
            gas[j] = at[0] + gas_g;
            /* The K3 projection uses the positive cubic field grad(g) - value(d). */
            if (f0)
                for (int c = 0; c < 3; ++c)
                    for (int i = 0; i < nbd; ++i)
                        f0[(3 * j + c) * nbd + i] = -v[c * pitch * rows + i];
            edge_terms(nbd, points, tangents, tx + 3 * j, linear, f, f + pitch * rows, f + 2 * pitch * rows,
                       constant, v, v + pitch * rows, v + 2 * pitch * rows, g1 + j * nbd, g3 + j * nbd, NULL);
        }
    }
    free(h);
    return 0;
}

/* ---- g1, g3 and g5 of the DLP's gradient for one target. ----
 * f[s] and linear + 3s are the three field columns and the degree-one field
 * of coefficient set s: the DLP's for s = 0 and its derivative in target
 * coordinate s for s = 1..3. In the split path uv supplies the high part
 * of b.f_c as (r.t) (Jr)_c - R^2 (Jt)_c. On mixed GL16 swaps f[1:3]
 * already includes the high degrees and the corresponding uv rows are zero.
 * With t the tangent and b as in edge_terms,
 *   g1_c = t.linear_c/R,
 *   g3_c = (b.f_c + r_c t.linear_0 - f_0(c) r.t - t(c) r.f_0 + 2 r_c t.f_0)/R^3,
 *   g5_c = 3 r_c b.f_0/R^5,
 * into g1 + nbd*(c-1), g3 + nbd*(c-1) and g5 + nbd*(c-1). */
static inline __attribute__((always_inline))
void gradient_terms(int64_t nbd, const double *s, const double *tangent, const double *target,
                    const double *linear, const double *f[4][3], const double *uv, size_t stride,
                    double *g1, double *g3, double *g5)
{
    const double *sx = s, *sy = s + nbd, *sz = s + 2 * nbd;
    const double *t1 = tangent, *t2 = tangent + nbd, *t3 = tangent + 2 * nbd;
    const float64x2_t px = vdupq_n_f64(target[0]), py = vdupq_n_f64(target[1]), pz = vdupq_n_f64(target[2]);
    const float64x2_t one = vdupq_n_f64(1.0), two = vdupq_n_f64(2.0), three = vdupq_n_f64(3.0);
    int64_t i = 0;
    for (; i + 2 <= nbd; i += 2) {
        const float64x2_t r[3] = {vsubq_f64(vld1q_f64(sx + i), px), vsubq_f64(vld1q_f64(sy + i), py),
                                  vsubq_f64(vld1q_f64(sz + i), pz)};
        const float64x2_t t[3] = {vld1q_f64(t1 + i), vld1q_f64(t2 + i), vld1q_f64(t3 + i)};
        float64x2_t xx = vmulq_f64(r[0], r[0]), yy = vmulq_f64(r[1], r[1]), zz = vmulq_f64(r[2], r[2]);
        float64x2_t xy = vmulq_f64(r[0], r[1]), xz = vmulq_f64(r[0], r[2]), yz = vmulq_f64(r[1], r[2]);
        float64x2_t xxyy = vaddq_f64(xx, yy);
        const float64x2_t r2 = vaddq_f64(xxyy, zz);
        float64x2_t rinv = vdivq_f64(one, vsqrtq_f64(r2));
        float64x2_t rinv3 = vmulq_f64(vmulq_f64(rinv, rinv), rinv);
        const float64x2_t e[3] = {
            vaddq_f64(vaddq_f64(vnegq_f64(vmulq_f64(vaddq_f64(yy, zz), t[0])), vmulq_f64(xy, t[1])), vmulq_f64(xz, t[2])),
            vaddq_f64(vsubq_f64(vmulq_f64(xy, t[0]), vmulq_f64(vaddq_f64(xx, zz), t[1])), vmulq_f64(yz, t[2])),
            vsubq_f64(vaddq_f64(vmulq_f64(xz, t[0]), vmulq_f64(yz, t[1])), vmulq_f64(xxyy, t[2]))};
        const float64x2_t f0[3] = {vld1q_f64(f[0][0] + i), vld1q_f64(f[0][1] + i), vld1q_f64(f[0][2] + i)};
#define DOT3(u, v) vaddq_f64(vaddq_f64(vmulq_f64(u[0], v[0]), vmulq_f64(u[1], v[1])), vmulq_f64(u[2], v[2]))
        const float64x2_t rt = DOT3(r, t), rf = DOT3(r, f0), tf = DOT3(t, f0), bf = DOT3(e, f0);
        const float64x2_t tl = vaddq_f64(vaddq_f64(vmulq_n_f64(t[0], linear[0]), vmulq_n_f64(t[1], linear[1])),
                                         vmulq_n_f64(t[2], linear[2]));
        const float64x2_t rinv5 = vmulq_f64(vmulq_f64(rinv3, rinv), rinv);
        for (int c = 0; c < 3; ++c) {
            const double *l = linear + 3 * (c + 1);
            const float64x2_t fc[3] = {vld1q_f64(f[c + 1][0] + i), vld1q_f64(f[c + 1][1] + i), vld1q_f64(f[c + 1][2] + i)};
            const float64x2_t dot = vaddq_f64(vaddq_f64(vmulq_n_f64(t[0], l[0]), vmulq_n_f64(t[1], l[1])),
                                              vmulq_n_f64(t[2], l[2]));
            vst1q_f64(g1 + c * nbd + i, vmulq_f64(rinv, dot));
            float64x2_t value = DOT3(e, fc);
            if (uv) {
                const double *u = uv + 2 * c * stride + i;
                const float64x2_t high = vsubq_f64(vmulq_f64(rt, vld1q_f64(u)), vmulq_f64(r2, vld1q_f64(u + stride)));
                value = vaddq_f64(value, high);
            }
            value = vaddq_f64(value, vmulq_f64(r[c], tl));
            value = vsubq_f64(value, vmulq_f64(f0[c], rt));
            value = vsubq_f64(value, vmulq_f64(t[c], rf));
            value = vaddq_f64(value, vmulq_f64(vmulq_f64(two, r[c]), tf));
            vst1q_f64(g3 + c * nbd + i, vmulq_f64(rinv3, value));
            vst1q_f64(g5 + c * nbd + i, vmulq_f64(vmulq_f64(vmulq_f64(three, r[c]), bf), rinv5));
        }
#undef DOT3
    }
    for (; i < nbd; ++i) {
        const double r[3] = {sx[i] - target[0], sy[i] - target[1], sz[i] - target[2]};
        const double t[3] = {t1[i], t2[i], t3[i]};
        double xx = r[0] * r[0], yy = r[1] * r[1], zz = r[2] * r[2], xy = r[0] * r[1], xz = r[0] * r[2], yz = r[1] * r[2];
        double rinv = 1.0 / sqrt((xx + yy) + zz), rinv3 = rinv * rinv * rinv;
        const double e[3] = {(-((yy + zz) * t[0]) + xy * t[1]) + xz * t[2], (xy * t[0] - (xx + zz) * t[1]) + yz * t[2],
                             (xz * t[0] + yz * t[1]) - (xx + yy) * t[2]};
        const double f0[3] = {f[0][0][i], f[0][1][i], f[0][2][i]};
#define DOT3(u, v) ((u[0] * v[0] + u[1] * v[1]) + u[2] * v[2])
        const double rt = DOT3(r, t), rf = DOT3(r, f0), tf = DOT3(t, f0), bf = DOT3(e, f0), tl = DOT3(t, linear);
        for (int c = 0; c < 3; ++c) {
            const double *l = linear + 3 * (c + 1);
            const double fc[3] = {f[c + 1][0][i], f[c + 1][1][i], f[c + 1][2][i]};
            g1[c * nbd + i] = rinv * DOT3(t, l);
            double value = DOT3(e, fc);
            if (uv) {
                const double *u = uv + 2 * c * stride + i;
                value += rt * u[0] - ((xx + yy) + zz) * u[stride];
            }
            g3[c * nbd + i] = rinv3 * ((((value + r[c] * tl) - f0[c] * rt) - t[c] * rf) + 2.0 * r[c] * tf);
            g5[c * nbd + i] = 3.0 * r[c] * bf * (rinv3 * rinv * rinv);
        }
#undef DOT3
    }
}

/* The weighted pass uses grad H_q / (q-1) for edge degrees q >= 2.
 * H is packed by degree, with order zero followed by real/imaginary pairs.
 * Degree one contributes to the linear field separately below. */
static void dlpn_edge_gradients(int rows, const derivative_table *table, double *h)
{
    const size_t stride = (size_t)HWIDTH * rows;
    for (int q = 2; q < NTERMS; ++q) {
        const double inv = 1.0 / (q - 1);
        const double *prev = h + ((q - 1) * (q - 1) - 1) * rows;
        for (int k = 0; k <= 2 * q; ++k) {
            const int p = (k + 1) / 2, im = p && !(k & 1);
            const double axial = inv * table->dz[q][p];
            const double up = inv * (p ? 1.0 : 2.0) * table->up[q][p];
            const double down = inv * table->down[q][p];
            double *dst = h + (q * q - 1 + k) * rows;
            for (int i = 0; i < rows; ++i) {
                double x = 0.0, y = 0.0, z = 0.0;
                if (p < q) x = axial * prev[k * rows + i];
                if (p + 1 < q) {
                    y = up * prev[(2 * p + 1 + im) * rows + i];
                    z = (im ? up : -up) * prev[(2 * p + 2 - im) * rows + i];
                }
                if (p == 1) {
                    if (im) z += down * prev[i];
                    else y -= down * prev[i];
                } else if (p > 1) {
                    y -= down * prev[(2 * p - 3 + im) * rows + i];
                    z += (im ? down : -down) * prev[(2 * p - 2 - im) * rows + i];
                }
                dst[stride + i] = x;
                dst[2 * stride + i] = y;
                dst[3 * stride + i] = z;
            }
        }
    }
}

/* DLPnn stores the leading Cartesian components of each nodal field.
 * Prefix offsets for F, x,y,z, xx,xy,xz,yy,yz,zz give 3 + 8 + 12 maps.
 * Linear terms still use all three components of every slot. */
enum { DLPNN_SLOTS = 10, DLPNN_FIELDS = 23 };
static const int dlpnn_offset[DLPNN_SLOTS + 1] = {
    0, 3, 6, 9, 11, 14, 17, 19, 22, DLPNN_FIELDS, DLPNN_FIELDS
};

/* Build each high-degree coefficient tile once for the base field and
 * all its scaled derivatives. The four or ten slots share the fitted weights. */
static inline void dlp_derivative_maps(int slots, int rows, const double *h, const derivative_table *table,
                                       const qa16_arm_degree_block *block, const double *weights,
                                       double *coef, double *map)
{
    double unit[2][8 * NCOEFF];
    int degree[QA16_DLP_MODES];
    for (int d = 0; d < NTERMS - QA16_DLP_SPLIT; ++d)
        for (int u = d * d; u < (d + 1) * (d + 1); ++u) degree[u] = d;

    for (int u = 0; u < QA16_DLP_MODES; u += 4) {
        const int top = NTERMS - degree[u];
        for (int l = QA16_DLP_SPLIT + 1; l <= top; ++l) {
            const int start = l * (l + 1) / 2;
            for (int j = 0; j < 4; j += 2) {
                for (int lane = 0; lane < 2; ++lane) {
                    const int v = u + j + lane, d = degree[v];
                    dlp_weight_column(l, d, v - d * d, block + l, weights, unit[lane] + 8 * start);
                }
                coefficient_scan scan = {halfword_start(), scan_start()};
                build_degree(l, unit[0], unit[1], table, coef + j, 12, 4, &scan, 0);
            }
        }
        const int terms = top * top - 1 - DLP_LOW_WIDTH;
        for (int axis = 0; axis < slots; ++axis) {
            const int base = slots == DLPNN_SLOTS ? dlpnn_offset[axis] : 3 * axis;
            const int width = slots == DLPNN_SLOTS ? dlpnn_offset[axis + 1] - base : 3;
            for (int c = 0; c < width; ++c)
                dlp_product(rows, 4, terms, h + (size_t)(axis * HWIDTH + DLP_LOW_WIDTH) * rows,
                            coef + DLP_LOW_WIDTH * 12 + c * 4, 12,
                            map + (size_t)((base + c) * QA16_DLP_MODES + u) * rows, 0);
        }
    }
}

static void dlpn_high_map(int rows, const double *h, const derivative_table *table,
                          const qa16_arm_degree_block *block, const double *weights, double *coef, double *map)
{
    dlp_derivative_maps(4, rows, h, table, block, weights, coef, map);
}

/* Displacement columns are packed as Re H_l^0..l followed by Im H_l^1..l. */
static inline int dlpn_mode(int l, int p, int im)
{
    return l * l + p + im * l;
}

/* Project the high-degree derivative maps once per panel. Each row of J
 * is one target derivative of the three-component field. For edge point y,
 * tangent t and displacement X = -target, form U = J(y+X) and V = Jt.
 * The target loop then needs just these six fields for J[(rr^T-R^2 I)t]. */
static void dlpn_project_maps(int rows, int nbd, const derivative_table *table, const double *restrict map,
                              const double *restrict points, const double *restrict tangents, double *restrict projected)
{
    enum { MODES = QA16_DLP_MODES, RADIAL = QA16_DLPN_RADIAL_MODES };
    const size_t stride = (size_t)MODES * rows;
    for (int axis = 0; axis < 3; ++axis) {
        const double *jx = map + 3 * (axis + 1) * stride, *jy = jx + stride, *jz = jy + stride;
        double *u = projected + (size_t)axis * (RADIAL + MODES) * rows, *v = u + (size_t)RADIAL * rows;
        for (int k = 0; k < MODES; ++k) {
            for (int i = 0; i < nbd; ++i) {
                const int idx = k * rows + i;
                u[idx] = (jx[idx] * points[i] + jy[idx] * points[nbd + i]) + jz[idx] * points[2 * nbd + i];
                v[idx] = (jx[idx] * tangents[i] + jy[idx] * tangents[nbd + i]) + jz[idx] * tangents[2 * nbd + i];
            }
        }

        /* Add JX by raising displacement degree l-1 to l with the transpose
         * of the harmonic gradient. The factor l/(l+1) converts between the
         * weighted LocLoc modes. Degree one precedes the derivative table.
         * The extra degree in u starts at zero in the panel scratch. */
        for (int l = 1; l <= NTERMS - QA16_DLP_SPLIT; ++l) {
            const int d = l - 1;
            const double scale = (double)l / ((l + 1) * (2 * l - 1));
            for (int p = 0; p <= l; ++p) {
                for (int im = 0; im <= (p != 0); ++im) {
                    double *out = u + dlpn_mode(l, p, im) * rows;
                    if (p < l) {
                        const double a = scale * (l == 1 ? 1.0 : table->dz[l][p]);
                        const double *x = jx + dlpn_mode(d, p, im) * rows;
                        for (int i = 0; i < rows; ++i) out[i] += a * x[i];
                    }
                    if (p + 1 < l) {
                        const double a = scale * table->up[l][p];
                        const double *y = jy + dlpn_mode(d, p + 1, im) * rows;
                        const double *z = jz + dlpn_mode(d, p + 1, 1 - im) * rows;
                        if (im) {
                            for (int i = 0; i < rows; ++i) out[i] += a * (y[i] - z[i]);
                        } else {
                            for (int i = 0; i < rows; ++i) out[i] += a * (y[i] + z[i]);
                        }
                    }
                    if (p == 1) {
                        const double a = -scale * (l == 1 ? sqrt(2.0) : 2 * table->down[l][1]);
                        const double *in = (im ? jz : jy) + d * d * rows;
                        for (int i = 0; i < rows; ++i) out[i] += a * in[i];
                    } else if (p > 1) {
                        const double a = scale * table->down[l][p];
                        const double *y = jy + dlpn_mode(d, p - 1, im) * rows;
                        const double *z = jz + dlpn_mode(d, p - 1, 1 - im) * rows;
                        if (im) {
                            for (int i = 0; i < rows; ++i) out[i] -= a * (y[i] + z[i]);
                        } else {
                            for (int i = 0; i < rows; ++i) out[i] += a * (z[i] - y[i]);
                        }
                    }
                }
            }
        }
    }
}

/* A full GL16 edge by eight targets uses two 12x4 tiles and one 4x8.
 * A short batch has an even pitch and the same eight-lane mode stride. */
static inline __attribute__((always_inline))
void dlpn_gl16_tile(const double *a, int rows, int pitch, int terms, const double *modes, double *out, int ld)
{
    enum { BATCH = QA16_DLP_BATCH };
    _Static_assert(BATCH == 8, "GL16 DLPn tiles require eight target lanes");
    if (pitch == 8) {
        qa16_neon_tile(6, 4, terms, a, rows, modes, BATCH, out, ld);
        qa16_neon_tile(6, 4, terms, a, rows, modes + 4, BATCH, out + 4 * ld, ld);
        qa16_neon_tile(2, 8, terms, a + 12, rows, modes, BATCH, out + 12, ld);
    } else {
        for (int i = 0; i < 16; i += 8) {
            if (pitch == 6) qa16_neon_tile(4, 6, terms, a + i, rows, modes, BATCH, out + i, ld);
            if (pitch == 4) qa16_neon_tile(4, 4, terms, a + i, rows, modes, BATCH, out + i, ld);
            if (pitch == 2) qa16_neon_tile(4, 2, terms, a + i, rows, modes, BATCH, out + i, ld);
        }
    }
}

/* Ordinary edges use the six projections Jr and Jt. On a swapped edge
 * both b.J and the SSQ correction need the same unprojected derivatives.
 * Add them to the low field once and zero the unused projections. */
static void dlpn_mixed_high(int mask, int rows, int pitch, const double *map, const double *projected,
                            const double *modes, double *uv, double *field)
{
    enum { MODES = QA16_DLP_MODES, RADIAL = QA16_DLPN_RADIAL_MODES, PAIR = RADIAL + MODES };
    for (int e = 0; e < 3; ++e) {
        const int edge = 16 * e;
        if (!(mask & (1 << e))) {
            for (int c = 0; c < 6; ++c) {
                const double *a = projected + ((c / 2) * PAIR + (c % 2) * RADIAL) * rows + edge;
                dlpn_gl16_tile(a, rows, pitch, c % 2 ? MODES : RADIAL, modes,
                               uv + c * pitch * rows + edge, rows);
            }
            continue;
        }
        for (int c = 0; c < 6 * pitch; ++c) memset(uv + c * rows + edge, 0, 16 * sizeof(double));

        /* The harmonic gradient and its cross product with a constant
         * are divergence-free degree by degree. Jzz = -Jxx - Jyy. */
        double buf[16 * QA16_DLP_BATCH];
        for (int h = 0; h < 8; ++h) {
            double *out = field + (3 + h) * pitch * rows + edge;
            const double *a = map + (3 + h) * MODES * rows + edge;
            dlpn_gl16_tile(a, rows, pitch, MODES, modes, buf, 16);
            for (int t = 0; t < pitch; ++t) {
                for (int k = 0; k < 16; k += 2) {
                    double *dst = out + t * rows + k;
                    const float64x2_t y = vld1q_f64(buf + t * 16 + k);
                    vst1q_f64(dst, vaddq_f64(vld1q_f64(dst), y));
                    if (h == 0 || h == 4) {
                        double *zz = dst + (8 - h) * pitch * rows;
                        vst1q_f64(zz, vsubq_f64(vld1q_f64(zz), y));
                    }
                }
            }
        }
    }
}

/* Only swapped edges need the unprojected high derivative field dotted
 * with delta T. Interpolating the six radial/tangent products to z would
 * interpolate geometry and field together. Reuse the pre-projection maps
 * and weighted displacement modes, gathering six active targets per tile. */
static void dlpn_ssq_high(int64_t m, int g, int rows, const int64_t *ids, const double *weights,
                          const double *map, const double *z_w, double *sum)
{
    enum { N = 6, MODES = QA16_DLP_MODES, BATCH = QA16_DLP_BATCH };
    double modes[MODES * N], tile[8 * N];
    for (int e = 0; e < 3; ++e) {
        for (int64_t next = 0; next < m;) {
            const double *w[N];
            int64_t target[N];
            int n = 0;
            while (next < m && n < N) {
                const int64_t j = next++, id = ids[3*j + e];
                if (!id) continue;
                target[n] = j;
                w[n] = weights + (id-1)*12*g;
                const double *z = z_w + (j - j%BATCH)*QA16_DLPN_RADIAL_MODES + j%BATCH;
                for (int k = 0; k < MODES; ++k) modes[N*k+n] = z[BATCH*k];
                ++n;
            }
            if (!n) break;
            for (int k = 0; k < MODES && n < N; ++k)
                for (int t = n; t < N; ++t) modes[N*k+t] = 0;
            for (int c = 0; c < 3; ++c) {
                float64x2_t acc[N] = {0};
                for (int v = 0; v < 3; ++v) {
                    const double *a = map + (size_t)(3*(c+1)+v)*MODES*rows + e*g;
                    for (int i = 0; i < g; i += 8) {
                        qa16_neon_tile(4, N, MODES, a+i, rows, modes, N, tile, 8);
                        for (int t = 0; t < n; ++t)
                            for (int k = 0; k < 8; k += 2)
                                acc[t] = vfmaq_f64(acc[t], vld1q_f64(tile+8*t+k), vld1q_f64(w[t]+v*g+i+k));
                    }
                }
                for (int t = 0; t < n; ++t) sum[3*target[t]+c] += vaddvq_f64(acc[t]);
            }
        }
    }
}

int qa16_arm_dlpn_split_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                             const double *dsxbd, const double *edge_basis, const double *low, const double *low_w,
                             const double *z, const double *z_w, const qa16_arm_degree_block *block,
                             const double *weights, double *g1, double *g3, double *g5, double *gas, double *f0,
                             const int64_t *ssq_id, const double *ssq_weights,
                             const double *ssq_linear, double *ssq_sum,
                             const qa16_arm_dlpn_batch *batches)
{
    enum { LOW_STRIDE = 8 * QA16_DLP_LOW, MODES = QA16_DLP_MODES, BATCH = QA16_DLP_BATCH, NCOEF = 12 * HWIDTH };
    enum { RADIAL = QA16_DLPN_RADIAL_MODES, PAIR = RADIAL + MODES };
    _Static_assert(NCOEF >= 3 * BATCH * DLP_LOW_WIDTH, "insufficient low-degree scratch");
    if (ssq_sum && (!ssq_id || !ssq_linear || (nbd != 48 && nbd != 72))) return 1;
    if (ssq_sum && !ssq_weights) {
        for (int64_t j = 0; j < 3*m; ++j) if (ssq_id[j]) return 1;
    }
    if (nbd < 0 || nbd > INT_MAX / HWIDTH - 11) return 1;
    const int rows = ((int)nbd + 11) / 12 * 12;
    const size_t size = (size_t)rows * (4 * HWIDTH + 12 * MODES + 18 * BATCH + 3 * PAIR) + NCOEF + 6 * nbd;
    double *h = calloc(size, sizeof(double));
    if (!h) return 1;
    double *map = h + (size_t)4 * HWIDTH * rows, *field = map + (size_t)12 * MODES * rows;
    double *uv = field + 12 * BATCH * rows, *projected = uv + 6 * BATCH * rows;
    double *coef = projected + (size_t)3 * PAIR * rows, *points = coef + NCOEF, *tangents = points + 3 * nbd;
    derivative_table table;
    derivative_constants(&table);
    if (nbd) {
        recover_harmonics_ld(nbd, edge_basis, &table, h, rows);
        dlpn_edge_gradients(rows, &table, h);
        dlpn_high_map(rows, h, &table, block, weights, coef, map);
        for (int64_t i = 0; i < nbd; ++i)
            for (int c = 0; c < 3; ++c) {
                points[c * nbd + i] = sxbd[3 * i + c];
                tangents[c * nbd + i] = dsxbd[3 * i + c];
            }
        dlpn_project_maps(rows, (int)nbd, &table, map, points, tangents, projected);
    }

    for (int64_t j0 = 0; j0 < m; j0 += BATCH) {
        const qa16_arm_dlpn_batch *batch = batches ? batches + j0 / BATCH : NULL;
        const int mask = batch ? batch->mask : 0;
        const int count = batch ? batch->count : (m - j0 < BATCH ? (int)(m - j0) : BATCH);
        const int pitch = (count + 1) & ~1, cols = 3 * pitch;
        for (int pass = 0; pass < 2; ++pass) {
            const double *at = pass ? low_w : low;
            const double *modes = pass ? z_w + j0 * RADIAL : z + j0 * MODES;
            coefficient_scan scan = {halfword_start(), scan_start()};
            for (int t = 0; t < count; t += 2) {
                const double *a = at + (j0 + t) * LOW_STRIDE, *b = t + 1 < count ? a + LOW_STRIDE : a;
                for (int l = 2; l <= QA16_DLP_SPLIT; ++l)
                    build_degree(l, a, b, &table, coef + t, cols, pitch, &scan, 0);
            }
            /* Pass zero forms F. Pass one skips the three degree-one modes
             * and forms its three target derivatives from the weighted fit. */
            const int skip = pass ? 3 : 0;
            for (int axis = pass; axis < (pass ? 4 : 1); ++axis) {
                double *out = field + axis * cols * rows;
                dlp_product(rows, cols, DLP_LOW_WIDTH - skip, h + (size_t)(axis * HWIDTH + skip) * rows,
                            coef + skip * cols, cols, out, 0);
                if (!pass) {
                    for (int c = 0; c < 3; ++c)
                        dlp_product(rows, pitch, MODES, map + (size_t)c * MODES * rows,
                                    modes, BATCH, out + c * pitch * rows, 1);
                } else if (!mask) {
                    const double *u = projected + (size_t)(axis - 1) * PAIR * rows;
                    double *pair = uv + 2 * (axis - 1) * pitch * rows;
                    dlp_product(rows, pitch, RADIAL, u, modes, BATCH, pair, 0);
                    dlp_product(rows, pitch, MODES, u + RADIAL * rows, modes, BATCH, pair + pitch * rows, 0);
                }
            }
        }

        if (mask) dlpn_mixed_high(mask, rows, pitch, map, projected, z_w + j0 * RADIAL, uv, field);

        /* The first three rows left in coef are the weighted degree-one
         * field. Its Cartesian derivatives give dL, whose antisymmetric part gives dgas. */
        const double scale[3] = {1.0, -sqrt(0.5), sqrt(0.5)};
        for (int t = 0; t < count; ++t) {
            const int64_t lane = j0 + t;
            const int64_t j = batch ? batch->target[t] : lane;
            double linear[12], *gas_j = gas + 4 * j;
            dlp_linear_terms(low + lane * LOW_STRIDE, linear, gas_j);
            for (int axis = 0; axis < 3; ++axis)
                for (int c = 0; c < 3; ++c)
                    linear[3 + 3 * axis + c] = scale[axis] * coef[axis * cols + c * pitch + t];
            for (int c = 0; c < 3; ++c) {
                const int a = (c + 1) % 3, b = (c + 2) % 3;
                gas_j[c + 1] = linear[3 + 3 * b + a] - linear[3 + 3 * a + b];
            }
            if (!nbd) continue;
            const double *f[4][3];
            for (int c = 0; c < 3; ++c) {
                for (int axis = 0; axis < 4; ++axis)
                    f[axis][c] = field + (axis * cols + c * pitch + t) * rows;
                if (f0) memcpy(f0 + (3 * j + c) * nbd, f[0][c], (size_t)nbd * sizeof(double));
            }
            if (ssq_sum) {
                const int g = (int)nbd / 3;
                for (int c = 0; c < 3; ++c) {
                    const double *u = ssq_linear + 9*j + 3*c;
                    double val = u[0]*linear[0] + u[1]*linear[1] + u[2]*linear[2];
                    float64x2_t acc = vdupq_n_f64(0.);
                    for (int e = 0; e < 3; ++e) {
                        const int64_t id = ssq_id[3*j+e];
                        if (!id) continue;
                        const double *w = ssq_weights + (id-1)*12*g;
                        for (int v = 0; v < 3; ++v) {
                            const double *dt = w + v*g, *dd = dt + 3*(c+1)*g;
                            for (int k = 0; k < g; k += 2) {
                                acc = vfmaq_f64(acc, vld1q_f64(dt+k), vld1q_f64(f[c+1][v]+e*g+k));
                                acc = vfmaq_f64(acc, vld1q_f64(dd+k), vld1q_f64(f[0][v]+e*g+k));
                            }
                        }
                    }
                    ssq_sum[3*j+c] = val + vaddvq_f64(acc);
                }
            }
            gradient_terms(nbd, points, tangents, tx + 3 * j, linear, f, uv + t * rows, pitch * rows,
                           g1 + 3 * j * nbd, g3 + 3 * j * nbd, g5 + 3 * j * nbd);
        }
    }
    if (ssq_sum && !batches) dlpn_ssq_high(m, (int)nbd/3, rows, ssq_id, ssq_weights, map, z_w, ssq_sum);
    free(h);
    return 0;
}

/* The geometry weights are contiguous triples. The three field components
 * are either contiguous (linear) or separated by a batch of edge columns. */
static inline double dlpnn_dot(const double *w, const double *f, int stride)
{
    return (w[0] * f[0] + w[1] * f[stride]) + w[2] * f[2 * stride];
}

static inline float64x2_t dlpnn_dot_pair(const float64x2_t *w, const float64x2_t *f)
{
    return (w[0] * f[0] + w[1] * f[1]) + w[2] * f[2];
}

int qa16_arm_dlpnn_split_edge(int64_t m, int64_t nbd, const double *edge_basis, int64_t pitch,
                              const double *low, const double *z, const qa16_arm_degree_block *block,
                              const double *weights, const double *la, const double *mu, double *line, double *gas)
{
    enum { BATCH = QA16_DLP_BATCH, MODES = QA16_DLP_MODES, LOW = 8 * QA16_DLP_LOW,
           COLS = 3 * BATCH, SLOTS = DLPNN_SLOTS };
    enum { DX = 1, DY, DZ, DXX, DXY, DXZ, DYY, DYZ, DZZ };
    if (nbd <= 0 || nbd > INT_MAX / HWIDTH - 11) return 1;
    const int rows = ((int)nbd + 11) / 12 * 12;
    const size_t stride = (size_t)HWIDTH * rows;
    const size_t map_size = (size_t)DLPNN_FIELDS * MODES * rows;
    const size_t size = SLOTS * stride + map_size + HWIDTH * COLS + (size_t)SLOTS * COLS * rows;
    double *h = calloc(size, sizeof(double));
    if (!h) return 1;
    double *map = h + SLOTS * stride, *coef = map + map_size;
    double *field = coef + HWIDTH * COLS;
    derivative_table table;
    derivative_constants(&table);
    recover_harmonics_ld(nbd, edge_basis, &table, h, rows);
    dlpn_edge_gradients(rows, &table, h);

    /* Differentiate grad H_q/(q-1) once more for Hess H_q/((q-1)(q-2)).
     * Seed grad H_1 explicitly. It also supplies the constant Hess H_2
     * needed for the linear terms. Borrow map until the panel maps are built. */
    const double scale[3] = {1.0, -sqrt(0.5), sqrt(0.5)};
    const int slot[3][3] = {{DXX,DXY,DXZ}, {DXY,DYY,DYZ}, {DXZ,DYZ,DZZ}};
    const int xslot[6] = {DX,DX,DX,DY,DY,DZ}, yslot[6] = {DX,DY,DZ,DY,DZ,DZ};
    for (int i = 0; i < 3; ++i) {
        double *grad = h + (1 + i) * stride;
        for (int k = 0; k < rows; ++k) grad[i * rows + k] = scale[i];
        memcpy(map, grad, stride * sizeof(double));
        dlpn_edge_gradients(rows, &table, map);
        for (int j = i; j < 3; ++j)
            memcpy(h + slot[i][j] * stride, map + (1 + j) * stride, stride * sizeof(double));
    }
    dlp_derivative_maps(SLOTS, rows, h, &table, block, weights, coef, map);

    /* Slots are value, x,y,z, xx,xy,xz,yy,yz,zz. After p derivatives,
     * edge degrees q>p contribute to the nodal field. The 2p+1 modes
     * at q=p give the constant field contracted with la instead of mu. */
    const int first[4] = {0, 1, 4, SLOTS}, skip[3] = {0, 3, 8};
    const int component_stride = BATCH * rows, field_stride = COLS * rows;
    for (int64_t j0 = 0; j0 < m; j0 += BATCH) {
        const int count = m - j0 < BATCH ? (int)(m - j0) : BATCH;
        double linear[BATCH][SLOTS][3];
        for (int pass = 0; pass < 3; ++pass) {
            const int64_t offset = pass * pitch + j0;
            const double *at = low + offset * LOW, *modes = z + offset * MODES;
            coefficient_scan scan = {halfword_start(), scan_start()};
            for (int t = 0; t < BATCH; t += 2)
                for (int l = pass == 2 ? 3 : 2; l <= QA16_DLP_SPLIT; ++l)
                    build_degree(l, at + t * LOW, at + (t + 1) * LOW, &table, coef + t, COLS, BATCH, &scan, 0);

            const int k0 = skip[pass];
            for (int s = first[pass]; s < first[pass + 1]; ++s) {
                const int base = dlpnn_offset[s], width = dlpnn_offset[s + 1] - base;
                double *out = field + s * field_stride;
                const double *hs = h + s * stride;
                dlp_product(rows, width * BATCH, DLP_LOW_WIDTH - k0, hs + k0 * rows, coef + k0 * COLS, COLS, out, 0);
                for (int c = 0; c < width; ++c)
                    dlp_product(rows, BATCH, MODES, map + (size_t)(base + c) * MODES * rows,
                                modes, BATCH, out + c * component_stride, 1);
                for (int t = 0; t < count; ++t) {
                    if (!pass) {
                        dlp_linear_terms(at + t * LOW, linear[t][0], gas + SLOTS * (j0 + t));
                        continue;
                    }
                    for (int c = 0; c < 3; ++c) {
                        double value = 0.0;
                        for (int k = skip[pass - 1]; k < k0; ++k)
                            value += coef[k * COLS + c * BATCH + t] * hs[k * rows];
                        linear[t][s][c] = value;
                    }
                }
            }
        }

        /* div F = 0 and its three derivatives recover four components.
         * Each F_c is harmonic, so F_c,zz = -F_c,xx - F_c,yy. */
        for (int p = 0; p < component_stride; p += 2) {
#define LOAD_FIELD(s,c) vld1q_f64(field + (s) * field_stride + (c) * component_stride + p)
#define STORE_FIELD(s,c,v) vst1q_f64(field + (s) * field_stride + (c) * component_stride + p, (v))
            STORE_FIELD(DZ, 2, -(LOAD_FIELD(DX, 0) + LOAD_FIELD(DY, 1)));
            STORE_FIELD(DXZ, 2, -(LOAD_FIELD(DXX, 0) + LOAD_FIELD(DXY, 1)));
            STORE_FIELD(DYZ, 2, -(LOAD_FIELD(DXY, 0) + LOAD_FIELD(DYY, 1)));
            const float64x2_t trace_xy = LOAD_FIELD(DXX, 2) + LOAD_FIELD(DYY, 2);
            STORE_FIELD(DYZ, 1, trace_xy - LOAD_FIELD(DXZ, 0));
            STORE_FIELD(DZZ, 0, -(LOAD_FIELD(DXX, 0) + LOAD_FIELD(DYY, 0)));
            STORE_FIELD(DZZ, 1, -(LOAD_FIELD(DXX, 1) + LOAD_FIELD(DYY, 1)));
            STORE_FIELD(DZZ, 2, -trace_xy);
#undef STORE_FIELD
#undef LOAD_FIELD
        }

        for (int t = 0; t < count; ++t) {
            const int64_t j = j0 + t;
            const double (*l)[3] = linear[t];
            const double *la0 = la + 3 * SLOTS * j, *mu0 = mu + 3 * SLOTS * nbd * j;
            double *g = gas + SLOTS * j;
            double sums[6];
            /* grad gas = -curl L. Differentiate the same identity for
             * each Hessian component, keeping both diagonal cross terms. */
            for (int v = 0; v < 3; ++v) {
                const int a = (v + 1) % 3, b = (v + 2) % 3;
                g[1 + v] = l[1 + b][a] - l[1 + a][b];
                for (int u = 0; u <= v; ++u) {
                    const int s = slot[u][v], x = 1 + u, y = 1 + v;
                    g[s] = l[slot[u][b]][a] - l[slot[u][a]][b];
                    sums[s - DXX] = dlpnn_dot(la0, l[s], 1) + dlpnn_dot(la0 + 3 * s, l[0], 1)
                                  + dlpnn_dot(la0 + 3 * x, l[y], 1) + dlpnn_dot(la0 + 3 * y, l[x], 1);
                }
            }

            /* Pair adjacent nodes. Transpose their weights into the same
             * lanes as the fields, then reuse both across all six entries.
             * Add the four product-rule terms in node order. */
            int k = 0;
            for (; k + 1 < nbd; k += 2) {
                const double *w = mu0 + 3 * SLOTS * k, *f = field + t * rows + k;
                float64x2_t vw[3 * SLOTS], vf[3 * SLOTS];
                #pragma clang loop unroll(full)
                for (int c = 0; c < 3 * SLOTS; c += 2) {
                    const float64x2_t w0 = vld1q_f64(w + c), w1 = vld1q_f64(w + 3 * SLOTS + c);
                    vw[c] = vzip1q_f64(w0, w1);
                    vw[c + 1] = vzip2q_f64(w0, w1);
                    vf[c] = vld1q_f64(f + c * component_stride);
                    vf[c + 1] = vld1q_f64(f + (c + 1) * component_stride);
                }
                #pragma clang loop unroll(full)
                for (int q = 0; q < 6; ++q) {
                    const int s = DXX + q, x = xslot[q], y = yslot[q];
                    const float64x2_t a = dlpnn_dot_pair(vw, vf + 3 * s);
                    const float64x2_t b = dlpnn_dot_pair(vw + 3 * s, vf);
                    const float64x2_t c = dlpnn_dot_pair(vw + 3 * x, vf + 3 * y);
                    const float64x2_t d = dlpnn_dot_pair(vw + 3 * y, vf + 3 * x);
                    for (int lane = 0; lane < 2; ++lane) {
                        sums[q] += a[lane];
                        sums[q] += b[lane];
                        sums[q] += c[lane];
                        sums[q] += d[lane];
                    }
                }
            }
            if (k < nbd) {
                const double *w = mu0 + 3 * SLOTS * k, *f = field + t * rows + k;
                for (int q = 0; q < 6; ++q) {
                    const int s = DXX + q, x = xslot[q], y = yslot[q];
                    sums[q] += dlpnn_dot(w, f + s * field_stride, component_stride);
                    sums[q] += dlpnn_dot(w + 3 * s, f, component_stride);
                    sums[q] += dlpnn_dot(w + 3 * x, f + y * field_stride, component_stride);
                    sums[q] += dlpnn_dot(w + 3 * y, f + x * field_stride, component_stride);
                }
            }
            memcpy(line + 6 * j, sums, sizeof(sums));
        }
    }
    free(h);
    return 0;
}

/* Returns 0 after writing g1 and g3, or 1 without a usable result when any
 * input lies in the extreme range that needs the direct contraction.
 * edge_values and constant, both given for the SLP or both NULL for the DLP,
 * are edge_values(nbd,304) and constant(3,m) of the Fortran SLP integrand.
 * With components 4, linear is linear(3,0:3,m) and g1, g3 are (nbd,0:3,m)
 * of edge_integrand_packed0123; the product has four field columns per
 * target, in chunks of CHUNK4 targets. With g5 (the DLP's gradient,
 * components 1) at is at(4,153,0:3,m) and linear is linear(3,0:3,m): the four
 * coefficient sets of a target are four columns of the DLP's reduction and
 * product, g1, g3 and g5 are (nbd,3,m), and f0(nbd,3,m), given with g5, takes
 * the field f_0 itself. For the DLP without g5, optional f0(nbd,fields,m)
 * returns the three or four columns used by edge_terms before contraction. */
int qa16_arm_edge_fields(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                         const double *dsxbd, const double *edge_basis, const double *at,
                         const double *linear, double *g1, double *g3, int64_t components,
                         const double *edge_values, const double *constant, double *g5, double *f0)
{
    if (m <= 0 || nbd <= 0) return 0;
    if ((edge_values == NULL) != (constant == NULL)) return 1;
    if (components != 1 && (components != 4 || edge_values)) return 1;
    if (g5 && (components != 1 || edge_values)) return 1;
    if ((g5 && !f0) || (edge_values && f0)) return 1;
    /* Coefficient sets per target, and in all. */
    const int64_t sets = g5 ? 4 : 1, total = sets * m;
    if (basis_extreme(nbd * EDGE_WIDTH, edge_basis)) return 1;
    derivative_table table;
    derivative_constants(&table);
    const int neon_dlp = components == 1 && !edge_values && !g5 && (nbd == 48 || nbd == 72)
                         && !qa16_arm_sme_available();
    const int64_t fields = components == 4 ? 4 : 3;
    const int64_t chunk = neon_dlp ? 8 : (components == 4 ? CHUNK4 : CHUNK);
    const int64_t width = fields * chunk;
    const int64_t value_work = edge_values ? VALUE_WIDTH * width + nbd * width : 0;
    double *work = malloc(sizeof(double) * (size_t)(nbd * HWIDTH + HWIDTH * width + nbd * width + 6 * nbd + value_work));
    if (!work) return 1;
    double *harmonics = work, *coef = harmonics + nbd * HWIDTH, *field = coef + HWIDTH * width;
    double *points = field + nbd * width, *tangents = points + 3 * nbd;
    double *value_coef = tangents + 3 * nbd, *values = value_coef + VALUE_WIDTH * width;
    recover_harmonics(nbd, edge_basis, &table, harmonics);
    for (int64_t i = 0; i < nbd; ++i)
        for (int c = 0; c < 3; ++c) {
            points[c * nbd + i] = sxbd[3 * i + c];
            tangents[c * nbd + i] = dsxbd[3 * i + c];
        }
    int status = 0, verified = 0;
    for (int64_t j0 = 0; j0 < total && !status; j0 += chunk) {
        const int64_t count = total - j0 < chunk ? total - j0 : chunk;
        /* Columns c*pitch+t for field c; an odd count leaves one padding
         * column per block. */
        const int64_t pitch = (count + 1) & ~(int64_t)1, columns = fields * pitch;
        coefficient_scan scan = {halfword_start(), scan_start()};
        if (neon_dlp) {
            /* Keep one target pair contiguous through all degrees. Eight
             * targets need 48,960 bytes for the three coefficient blocks. */
            for (int64_t t = 0; t < count; t += 2) {
                const double *a = at + (j0 + t) * NCOEFF * 8, *b = t + 1 < count ? a + NCOEFF * 8 : a;
                for (int n = 2; n <= NTERMS; ++n)
                    build_degree(n, a, b, &table, coef + t, columns, pitch, &scan, 0);
            }
        } else {
            for (int n = 2; n <= NTERMS; ++n)
                for (int64_t t = 0; t < count; t += 2) {
                    const double *a = at + (j0 + t) * NCOEFF * 8, *b = t + 1 < count ? a + NCOEFF * 8 : a;
                    if (fields == 4)
                        build_degree(n, a, b, &table, coef + t, columns, pitch, &scan, 1);
                    else
                        build_degree(n, a, b, &table, coef + t, columns, pitch, &scan, 0);
                }
        }
        if (!verified && (halfword_flagged(scan.halfword) || scan_flagged(scan.k))) {
            if (coefficients_extreme(total, at)) { status = 1; break; }
            verified = 1;
        }
        if (neon_dlp)
            dlp_edge_product((int)nbd, (int)columns, harmonics, coef, field);
        else
            qa16_arm_gemm(nbd, columns, HWIDTH, harmonics, nbd, coef, columns, field, nbd, 0);
        if (g5) {
            /* CHUNK is a multiple of four, so a chunk holds whole targets. */
            for (int64_t t = 0; t < count; t += 4) {
                const int64_t j = (j0 + t) / 4;
                const double *f[4][3];
                for (int set = 0; set < 4; ++set)
                    for (int c = 0; c < 3; ++c) f[set][c] = field + (c * pitch + t + set) * nbd;
                gradient_terms(nbd, points, tangents, tx + 3 * j, linear + 12 * j, f, NULL, 0,
                               g1 + 3 * j * nbd, g3 + 3 * j * nbd, g5 + 3 * j * nbd);
                for (int c = 0; c < 3; ++c) memcpy(f0 + (3 * j + c) * nbd, f[0][c], sizeof(double) * (size_t)nbd);
            }
            continue;
        }
        if (edge_values) {
            /* Row k of the value coefficients is Re (k < 152) or Im of row k+1
             * of at; column c*count+t is vector component c of target t. Each
             * row k+1 of at is one 64-byte quaternion; rows are written along
             * the targets. */
            const int64_t columns = 3 * count;
            for (int k = 0; k < NCOEFF - 1; ++k) {
                double *re = value_coef + k * columns, *im = value_coef + (NCOEFF - 1 + k) * columns;
                const double *z = at + (j0 * NCOEFF + k + 1) * 8;
                for (int64_t t = 0; t < count; ++t, z += NCOEFF * 8)
                    for (int c = 0; c < 3; ++c) {
                        re[c * count + t] = z[2 * (c + 1)];
                        im[c * count + t] = z[2 * (c + 1) + 1];
                    }
            }
            qa16_arm_gemm(nbd, columns, VALUE_WIDTH, edge_values, nbd, value_coef, columns, values, nbd, 0);
        }
        for (int64_t t = 0; t < count; ++t) {
            const int64_t j = j0 + t;
            const double *v = edge_values ? values : field;
            const int64_t vpitch = edge_values ? count : pitch;
            if (f0)
                for (int c = 0; c < fields; ++c)
                    memcpy(f0 + (fields * j + c) * nbd, field + (c * pitch + t) * nbd, sizeof(double) * (size_t)nbd);
            edge_terms(nbd, points, tangents, tx + 3 * j, linear + 3 * components * j, field + t * nbd,
                       field + (pitch + t) * nbd, field + (2 * pitch + t) * nbd,
                       edge_values ? constant + 3 * j : NULL, v + t * nbd, v + (vpitch + t) * nbd,
                       v + (2 * vpitch + t) * nbd, g1 + components * j * nbd, g3 + components * j * nbd,
                       fields == 4 ? field + (3 * pitch + t) * nbd : NULL);
        }
    }
    free(work);
    return status;
}

/* ---- Stokes DLP traction, forward edge evaluation. ---- */

/* The edge products have eight targets per component and padded rows.
 * The four-column patch maps still use the 12 x 4 tile in dlp_product. */
static inline __attribute__((always_inline))
void sto_edge_product(int rows, int cols, int terms, const double *h, const double *coef, int ld,
                      double *field, int add)
{
    for (int i = 0; i < rows; i += 6)
        for (int j = 0; j < cols; j += 8)
            qa16_neon_tile_update(3, 8, terms, h + i, rows, coef + j, ld, field + i + j * rows, rows, add);
}

/* Two adjacent nodes share a vector. The padded field row for an odd
 * last node has no corresponding weight in mu. */
static inline void sto_weight_pair(const double *mu, int both, int count, float64x2_t *w)
{
    #pragma clang loop unroll(full)
    for (int c = 0; c < count; c += 2) {
        const float64x2_t a = vld1q_f64(mu + c);
        const float64x2_t b = both ? vld1q_f64(mu + 3 * DLPNN_SLOTS + c) : vdupq_n_f64(0.0);
        w[c] = vzip1q_f64(a, b);
        w[c + 1] = vzip2q_f64(a, b);
    }
}

/* For the tangential fit (s,U), div U = 0 and grad s = curl U.
 * Store four values and only eight independent derivatives. */
static const int sto_vector_width[4] = {4, 3, 3, 2};

static inline void sto_jacobian_pair(double *out, const double *n, const double *mu,
                                     const double *field, int stride, int both)
{
    float64x2_t w[12], u[4][4], sum[3] = {0};
    sto_weight_pair(mu, both, 12, w);
    #pragma clang loop unroll(full)
    for (int d = 0; d < 4; ++d)
        for (int i = 0; i < sto_vector_width[d]; ++i)
            u[d][i] = vld1q_f64(field + (4*d+i)*stride);
    u[3][2] = -u[1][0] - u[2][1];
    u[1][3] = u[2][2] - u[3][1];
    u[2][3] = u[3][0] - u[1][2];
    u[3][3] = u[1][1] - u[2][0];

    /* Differentiate s*w + U cross w and accumulate both J n and J^T n. */
    #pragma clang loop unroll(full)
    for (int d = 0; d < 3; ++d) {
        const float64x2_t *dw = w + 3*(d+1);
        #pragma clang loop unroll(full)
        for (int i = 0; i < 3; ++i) {
            const int a = (i+1)%3, b = (i+2)%3;
            float64x2_t col = u[d+1][3]*w[i] + u[d+1][a]*w[b] - u[d+1][b]*w[a];
            col += u[0][3]*dw[i] + u[0][a]*dw[b] - u[0][b]*dw[a];
            sum[i] = vfmaq_n_f64(sum[i], col, n[d]);
            sum[d] = vfmaq_n_f64(sum[d], col, n[i]);
        }
    }
    for (int i = 0; i < 3; ++i) {
        out[i] += sum[i][0];
        out[i] += sum[i][1];
    }
}

static inline void sto_gradient_maps(int rows, const double *h, const derivative_table *table,
                                     const qa16_arm_degree_block *block, const double *weights,
                                     double *coef, double *map, int vector, int axis)
{
    const int width = vector ? 4 : 3;
    double unit[2][8 * NCOEFF];
    int degree[QA16_DLP_MODES];
    for (int d = 0; d < NTERMS - QA16_DLP_SPLIT; ++d)
        for (int u = d*d; u < (d+1)*(d+1); ++u) degree[u] = d;

    for (int u = 0; u < QA16_DLP_MODES; u += 4) {
        const int top = NTERMS - degree[u];
        for (int l = QA16_DLP_SPLIT + 1; l <= top; ++l) {
            const int start = l * (l + 1) / 2;
            for (int j = 0; j < 4; j += 2) {
                for (int lane = 0; lane < 2; ++lane) {
                    const int v = u + j + lane, d = degree[v];
                    dlp_weight_column(l, d, v - d*d, block + l, weights, unit[lane] + 8 * start);
                }
                coefficient_scan scan = {halfword_start(), scan_start()};
                build_degree(l, unit[0], unit[1], table, coef + j, 4*width, 4, &scan, vector);
            }
        }
        const int terms = top * top - 1 - DLP_LOW_WIDTH;
        for (int s = 0; s < 4; ++s) {
            if (!vector && s && s != axis + 1) continue;
            /* The three diagonal derivatives share the same displacement
             * modes and mu_0. Accumulate their high maps in slot one. */
            const int slot = vector ? s : (s != 0);
            const int add = !vector && s && axis > 0;
            const int needed = vector ? sto_vector_width[s] : width;
            for (int c = 0; c < needed; ++c)
                dlp_product(rows, 4, terms, h + (size_t)(s * HWIDTH + DLP_LOW_WIDTH) * rows,
                            coef + DLP_LOW_WIDTH * 4*width + c * 4, 4*width,
                            map + (size_t)((slot * width + c) * QA16_DLP_MODES + u) * rows, add);
        }
    }
}

/* Recover a vector channel by right multiplication by -e_i. */
static inline void sto_vector_field(double v[3], const double *f, int stride, int i)
{
    if (i == 0) {
        v[0] = f[3*stride]; v[1] = -f[2*stride]; v[2] = f[stride];
    } else if (i == 1) {
        v[0] = f[2*stride]; v[1] = f[3*stride]; v[2] = -f[0];
    } else {
        v[0] = -f[stride]; v[1] = f[0]; v[2] = f[3*stride];
    }
}

static inline __attribute__((always_inline))
int sto_gradient_edge(int64_t m, const double *tx, const double *normal, int nbd, int rows, const double *fit,
                      const double *la, const double *mu, const double *omega, const double *gradomega,
                      const derivative_table *table, const double *h, double *map, double *coef,
                      double *field, double *dst, int vector, int axis)
{
    enum { BATCH = QA16_DLP_BATCH, MODES = QA16_DLP_MODES, LOW = 8 * QA16_DLP_LOW };
    const int width = vector ? 4 : 3, cols = BATCH * width;
    const int stride = rows * BATCH;
    const int64_t pitch = (m + BATCH - 1) / BATCH * BATCH;
    qa16_arm_degree_block block[NTERMS + 1];
    double *low, *z;
    double *weights = qa16_arm_sto_dlpn_gradient(m, tx, fit, vector ? 4 : axis, pitch, block, &low, &z);
    if (!weights) return 1;
    sto_gradient_maps(rows, h, table, block, weights, coef, map, vector, axis);
    for (int64_t j0 = 0; j0 < m; j0 += BATCH) {
        const int count = m - j0 < BATCH ? (int)(m - j0) : BATCH;
        double linear[BATCH][4][4], gas[BATCH];
        for (int pass = 0; pass < 2; ++pass) {
            const int64_t offset = pass * pitch + j0;
            const double *at = low + offset * LOW, *modes = z + offset * MODES;
            coefficient_scan scan = {halfword_start(), scan_start()};
            for (int t = 0; t < BATCH; t += 2)
                for (int l = 2; l <= QA16_DLP_SPLIT; ++l)
                    build_degree(l, at + t * LOW, at + (t+1) * LOW, table, coef + t, cols, BATCH, &scan, vector);

            const int k0 = pass ? 3 : 0;
            for (int s = pass; s < (pass ? 4 : 1); ++s) {
                double *out = field + s * width * stride;
                const double *hs = h + (size_t)s * HWIDTH * rows;
                if (vector || !pass || s == axis + 1) {
                    const int needed = vector ? sto_vector_width[s] : width;
                    sto_edge_product(rows, needed*BATCH, DLP_LOW_WIDTH-k0, hs + k0*rows, coef + k0*cols, cols, out, 0);
                    /* Apply the combined trace map once, on the last axis. */
                    if (vector || !pass || axis == 2) {
                        const int slot = vector ? s : pass;
                        for (int c = 0; c < needed; ++c)
                            sto_edge_product(rows, BATCH, MODES, map + (size_t)(slot*width+c)*MODES*rows,
                                             modes, BATCH, out + c*stride, 1);
                    }
                }
                /* The angular coefficient needs all three linear derivatives. */
                for (int t = 0; t < count; ++t) {
                    if (!pass) {
                        dlp_linear_terms(at + t * LOW, linear[t][0], gas + t);
                        linear[t][0][3] = -gas[t];
                        continue;
                    }
                    for (int c = 0; c < width; ++c) {
                        double value = 0.0;
                        for (int i = 0; i < 3; ++i) value += coef[i*cols+c*BATCH+t] * hs[i*rows];
                        linear[t][s][c] = value;
                    }
                }
            }
        }
        for (int t = 0; t < count; ++t) {
            const int64_t j = j0 + t;
            const double (*l)[4] = linear[t];
            const double *w = la + 3 * DLPNN_SLOTS * j, *v = mu + 3 * DLPNN_SLOTS * nbd * j;
            if (vector) {
                const double *n = normal + 3*j;
                double *out = dst + 3*j;
                out[0] = out[1] = out[2] = 0.0;
                for (int i = 0; i < 3; ++i) {
                    double base[3], deriv[3][3];
                    sto_vector_field(base, l[0], 1, i);
                    for (int u = 0; u < 3; ++u) sto_vector_field(deriv[u], l[u+1], 1, i);
                    for (int u = 0; u < 3; ++u) {
                        const int a = (u+1)%3, b = (u+2)%3;
                        double sum = dlpnn_dot(w, deriv[u], 1) + dlpnn_dot(w + 3*(u+1), base, 1);
                        sum += (deriv[b][a] - deriv[a][b]) * omega[j] + l[0][i] * gradomega[3*j+u];
                        out[i] += n[u] * sum;
                        out[u] += n[i] * sum;
                    }
                }
                for (int k = 0; k < nbd; k += 2)
                    sto_jacobian_pair(out, n, v + 3*DLPNN_SLOTS*k, field + t*rows + k, stride, k+1 < nbd);
            } else {
                const int s = axis+1, a = (axis+1)%3, b = (axis+2)%3;
                double sum = dlpnn_dot(w, l[s], 1) + dlpnn_dot(w + 3*s, l[0], 1);
                for (int k = 0; k < nbd; ++k) {
                    const double *f = field + t*rows + k, *q = v + 3*DLPNN_SLOTS*k;
                    sum += dlpnn_dot(q, f + s*width*stride, stride);
                    sum += dlpnn_dot(q + 3*s, f, stride);
                }
                dst[j] += sum + (l[1+b][a] - l[1+a][b]) * omega[j] + gas[t] * gradomega[3*j+axis];
            }
        }
    }
    free(weights);
    return 0;
}

/* Transpose the scaled derivative in dlpn_edge_gradients onto the coefficients
 * along each target normal. Degree two stays in the linear contribution. */
static void sto_lower_normal(const double *restrict coef, const derivative_table *table,
                             const double *restrict normal, int count, double *restrict out)
{
    enum { BATCH = QA16_DLP_BATCH, COLS = 3 * BATCH };
    double n[3][COLS];
    for (int a = 0; a < 3; ++a)
        for (int i = 0; i < COLS; ++i) {
            const int t = i % BATCH;
            n[a][i] = normal[3 * (t < count ? t : 0) + a];
        }

    for (int q = 3; q < NTERMS; ++q) {
        const int start = q*q - 1, prev = (q-1)*(q-1) - 1;
        const double inv = 1.0 / (q-1);
        /* Each degree q-1 coefficient uses orders p and p +/- 1 of degree q. */
        for (int k = 0; k < 2*q-1; ++k) {
            const int p = (k+1)/2, im = p && !(k & 1);
            const double axial = inv * table->dz[q][p];
            const double down = inv * table->down[q][p+1];
            const double *mid = coef + (start+k)*COLS;
            double *dst = out + (prev+k)*COLS;
            if (!p) {
                for (int i = 0; i < COLS; ++i)
                    dst[i] = axial*mid[i]*n[0][i] + down*(mid[i+2*COLS]*n[2][i] - mid[i+COLS]*n[1][i]);
                continue;
            }
            const double up = inv * (p == 1 ? 2.0 : 1.0) * table->up[q][p-1];
            const double *low = coef + (start + (p == 1 ? 0 : k-2))*COLS;
            const double *high = mid + 2*COLS;
            const int off = im ? -COLS : COLS;
            for (int i = 0; i < COLS; ++i) {
                const double ly = p == 1 && im ? 0.0 : low[i];
                const double lz = p == 1 ? (im ? -low[i] : 0.0) : (im ? -low[i+off] : low[i+off]);
                const double hy = high[i], hz = im ? -high[i+off] : high[i+off];
                dst[i] = axial*mid[i]*n[0][i] + (up*ly-down*hy)*n[1][i] + (up*lz+down*hz)*n[2][i];
            }
        }
    }
}

/* Contract the four product-rule terms of d_i d_n (w . U).
 * u holds U, the three derivatives of U and those of d_n U. */
static inline void sto_hessian_pair(double *out, const double *n, const double *mu,
                                    const double *field, int stride, int both, const int slot[3][3])
{
    float64x2_t w[3 * DLPNN_SLOTS], u[7][3], wn[3] = {0}, un[3] = {0};
    sto_weight_pair(mu, both, 3 * DLPNN_SLOTS, w);
    for (int s = 0; s < 7; ++s)
        for (int c = 0; c < (s == 3 || s == 6 ? 2 : 3); ++c)
            u[s][c] = vld1q_f64(field + (3*s+c)*stride);
    /* Both U and its directional derivative are divergence-free. */
    u[3][2] = -u[1][0] - u[2][1];
    u[6][2] = -u[4][0] - u[5][1];
    for (int i = 0; i < 3; ++i)
        for (int c = 0; c < 3; ++c) {
            wn[c] = vfmaq_n_f64(wn[c], w[3*(1+i)+c], n[i]);
            un[c] = vfmaq_n_f64(un[c], u[1+i][c], n[i]);
        }
    #pragma clang loop unroll(full)
    for (int i = 0; i < 3; ++i) {
        float64x2_t wdn[3];
        for (int c = 0; c < 3; ++c)
            wdn[c] = w[3*slot[i][0]+c]*n[0] + w[3*slot[i][1]+c]*n[1] + w[3*slot[i][2]+c]*n[2];
        const float64x2_t a = dlpnn_dot_pair(w, u[4+i]);
        const float64x2_t b = dlpnn_dot_pair(wdn, u[0]);
        const float64x2_t c = dlpnn_dot_pair(wn, u[1+i]);
        const float64x2_t d = dlpnn_dot_pair(w + 3*(1+i), un);
        for (int lane = 0; lane < 2; ++lane) {
            out[i] += a[lane];
            out[i] += b[lane];
            out[i] += c[lane];
            out[i] += d[lane];
        }
    }
}

int qa16_arm_sto_dlpn_translate_edge(int64_t m, const double *tx, const double *normal, int64_t nbd,
                                    const double *edge_basis, const double *fit, const double *la,
                                    const double *mu, const double *omega, const double *gradomega,
                                    double *line, double *gas, double *trace, double *sym_jac_a)
{
    enum { BATCH = QA16_DLP_BATCH, WIDTH = 8 * NCOEFF, COLS = 3 * BATCH, SLOTS = DLPNN_SLOTS };
    enum { DXX = 4, DXY, DXZ, DYY, DYZ, DZZ, LOWER_WIDTH = (NTERMS-1)*(NTERMS-1) - 1 };
    if (m <= 0) return 0;
    if (nbd <= 0 || nbd > INT_MAX / (16 * QA16_DLP_MODES) - 11 || m > INT64_MAX - BATCH) return 1;
    const int rows = ((int)nbd + 11) / 12 * 12;
    const size_t stride = (size_t)HWIDTH * rows;
    const size_t map_size = (size_t)16 * QA16_DLP_MODES * rows;
    const size_t size = SLOTS * stride + map_size + HWIDTH * 4 * BATCH + (size_t)SLOTS * COLS * rows;
    double *h = calloc(size + 3 * BATCH * WIDTH, sizeof(double));
    if (!h) return 1;
    double *map = h + SLOTS * stride, *coef = map + map_size;
    double *field = coef + HWIDTH * 4 * BATCH, *translated = h + size;
    derivative_table table;
    derivative_constants(&table);
    recover_harmonics_ld(nbd, edge_basis, &table, h, rows);
    dlpn_edge_gradients(rows, &table, h);

    /* All five fits share the edge harmonics and their derivatives.
     * Use the gradient map scratch to differentiate each axis a second time. */
    const double scale[3] = {1.0, -sqrt(0.5), sqrt(0.5)};
    const int slot[3][3] = {{DXX,DXY,DXZ}, {DXY,DYY,DYZ}, {DXZ,DYZ,DZZ}};
    for (int i = 0; i < 3; ++i) {
        double *grad = h + (1 + i) * stride;
        for (int k = 0; k < rows; ++k) grad[i * rows + k] = scale[i];
        memcpy(map, grad, stride * sizeof(double));
        dlpn_edge_gradients(rows, &table, map);
        for (int j = i; j < 3; ++j)
            memcpy(h + slot[i][j] * stride, map + (1 + j) * stride, stride * sizeof(double));
    }

    /* The three passes evaluate 3 values, 8 first derivatives and 8
     * normal-contracted second derivatives. Keep all ten linear slots. */
    const int first[4] = {0, 1, 4, SLOTS}, skip[3] = {0, 3, 8};
    const int component_stride = BATCH * rows, field_stride = COLS * rows;
    for (int64_t j0 = 0; j0 < m; j0 += BATCH) {
        const int count = m - j0 < BATCH ? (int)(m - j0) : BATCH;
        qa16_arm_sto_dlpn_frozen(count, tx + 3*j0, fit, translated);
        double linear[BATCH][SLOTS][3];
        for (int pass = 0; pass < 3; ++pass) {
            const double *at = translated + pass * count * WIDTH;
            coefficient_scan scan = {halfword_start(), scan_start()};
            for (int t = 0; t < count; t += 2) {
                const int next = t + 1 < count ? t + 1 : t;
                for (int l = pass == 2 ? 3 : 2; l <= NTERMS; ++l)
                    build_degree(l, at + t * WIDTH, at + next * WIDTH, &table, coef + t, COLS, BATCH, &scan, 0);
            }
            const int k0 = skip[pass];
            if (pass == 2) {
                /* Reuse the map buffer for the degree-lowered coefficients. */
                sto_lower_normal(coef, &table, normal + 3*j0, count, map);
                for (int u = 0; u < 3; ++u)
                    sto_edge_product(rows, sto_vector_width[u+1]*BATCH, LOWER_WIDTH-3,
                                     h + stride*(u+1) + 3*rows, map + 3*COLS, COLS,
                                     field + (4+u)*field_stride, 0);
            }
            for (int s = first[pass]; s < first[pass + 1]; ++s) {
                const double *hs = h + s * stride;
                if (pass != 2) {
                    const int width = dlpnn_offset[s+1] - dlpnn_offset[s];
                    sto_edge_product(rows, width * BATCH, HWIDTH - k0, hs + k0 * rows,
                                     coef + k0 * COLS, COLS, field + s * field_stride, 0);
                }
                for (int t = 0; t < count; ++t) {
                    if (!pass) {
                        dlp_linear_terms(at + t * WIDTH, linear[t][0], gas + SLOTS * (j0 + t));
                        continue;
                    }
                    for (int c = 0; c < 3; ++c) {
                        double value = 0.0;
                        for (int k = skip[pass - 1]; k < k0; ++k)
                            value += coef[k * COLS + c * BATCH + t] * hs[k * rows];
                        linear[t][s][c] = value;
                    }
                }
            }
        }

        for (int t = 0; t < count; ++t) {
            const int64_t j = j0 + t;
            const double (*l)[3] = linear[t];
            const double *la0 = la + 3 * SLOTS * j, *mu0 = mu + 3 * SLOTS * nbd * j;
            double *g = gas + SLOTS * j;
            double sums[6];
            /* grad gas = -curl L. Differentiate the same identity for
             * each Hessian component, keeping both diagonal cross terms. */
            for (int v = 0; v < 3; ++v) {
                const int a = (v + 1) % 3, b = (v + 2) % 3;
                g[1 + v] = l[1 + b][a] - l[1 + a][b];
                for (int u = 0; u <= v; ++u) {
                    const int s = slot[u][v], x = 1 + u, y = 1 + v;
                    g[s] = l[slot[u][b]][a] - l[slot[u][a]][b];
                    sums[s - DXX] = dlpnn_dot(la0, l[s], 1) + dlpnn_dot(la0 + 3 * s, l[0], 1)
                                  + dlpnn_dot(la0 + 3 * x, l[y], 1) + dlpnn_dot(la0 + 3 * y, l[x], 1);
                }
            }

            const double *n = normal + 3*j;
            double *out = line + 3*j;
            for (int i = 0; i < 3; ++i) {
                out[i] = 0.0;
                for (int d = 0; d < 3; ++d) out[i] += sums[slot[i][d]-DXX] * n[d];
            }
            for (int k = 0; k < nbd; k += 2)
                sto_hessian_pair(out, n, mu0 + 3*SLOTS*k, field + t*rows + k, component_stride, k+1 < nbd, slot);
        }
    }

    /* Three diagonal derivatives for the trace, one quaternion derivative for J. */
    memset(trace, 0, (size_t)m * sizeof(double));
    int status = 0;
    for (int i = 0; i < 3 && !status; ++i)
        status = sto_gradient_edge(m, tx, normal, (int)nbd, rows, fit, la, mu, omega, gradomega,
                                   &table, h, map, coef, field, trace, 0, i);
    if (!status)
        status = sto_gradient_edge(m, tx, normal, (int)nbd, rows, fit, la, mu, omega, gradomega,
                                   &table, h, map, coef, field, sym_jac_a, 1, 0);
    free(h);
    return status;
}
