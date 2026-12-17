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
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "qa16_arm.h"
#include "neon_tile.h"

enum { NTERMS = 16, NCOEFF = 153, NHIGHER = 150, EDGE_WIDTH = 900, HWIDTH = 255, CHUNK = 32, CHUNK4 = 24 };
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

/* ---- Constants of the sparse derivative identities. ---- */
typedef struct { double dz[NTERMS + 1][NTERMS + 1], up[NTERMS + 1][NTERMS + 1], down[NTERMS + 1][NTERMS + 1]; } derivative_table;

static void derivative_constants(derivative_table *t)
{
    for (int n = 2; n <= NTERMS; ++n)
        for (int p = 0; p <= n; ++p) {
            int u = (n - p) * (n - p - 1);
            t->dz[n][p] = sqrt((double)((n - p) * (n + p)));
            t->up[n][p] = 0.5 * sqrt((double)(u > 0 ? u : 0));
            t->down[n][p] = 0.5 * sqrt((double)((n + p) * (n + p - 1)));
        }
}

/* harmonics(:,column) = edge_basis(:,source-3)/dz for the global-x gradients. */
static void recover_harmonics(int64_t nbd, const double *basis, const derivative_table *t, double *h)
{
    for (int n = 2; n <= NTERMS; ++n)
        for (int p = 0; p < n; ++p) {
            int source = n * (n + 1) / 2 + n - p;         /* 0-based at row */
            int column = (n - 1) * (n - 1) - 1 + (p ? 2 * p - 1 : 0);
            const double scale = t->dz[n][p];
            const double *re = basis + (int64_t)(source - 3) * nbd;
            const double *im = basis + (int64_t)(NHIGHER + source - 3) * nbd;
            for (int64_t i = 0; i < nbd; ++i) {
                h[column * nbd + i] = re[i] / scale;
                if (p) h[(column + 1) * nbd + i] = im[i] / scale;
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
static void dlp_edge_product(int rows, int cols, const double *harmonics, const double *coef, double *field)
{
    for (int i = 0; i < rows; i += 12) {
        int j = 0;
        for (; j + 4 <= cols; j += 4)
            qa16_neon_tile(6, 4, HWIDTH, harmonics + i, rows, coef + j, cols, field + i + j * rows, rows);
        if (j < cols)
            qa16_neon_tile(6, 2, HWIDTH, harmonics + i, rows, coef + j, cols, field + i + j * rows, rows);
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

/* ---- g1, g3 and g5 of the DLP's gradient for one target. ----
 * f[s] and linear + 3s are the three field columns and the degree-one field
 * of coefficient set s: the DLP's for s = 0 and its derivative in target
 * coordinate s for s = 1..3. With t the tangent and b as in edge_terms,
 *   g1_c = t.linear_c/R,
 *   g3_c = (b.f_c + r_c t.linear_0 - f_0(c) r.t - t(c) r.f_0 + 2 r_c t.f_0)/R^3,
 *   g5_c = 3 r_c b.f_0/R^5,
 * into g1 + nbd*(c-1), g3 + nbd*(c-1) and g5 + nbd*(c-1). */
static void gradient_terms(int64_t nbd, const double *s, const double *tangent, const double *target,
                           const double *linear, const double *f[4][3], double *g1, double *g3, double *g5)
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
        float64x2_t rinv = vdivq_f64(one, vsqrtq_f64(vaddq_f64(xxyy, zz)));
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
            float64x2_t value = vaddq_f64(DOT3(e, fc), vmulq_f64(r[c], tl));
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
            g3[c * nbd + i] = rinv3 * ((((DOT3(e, fc) + r[c] * tl) - f0[c] * rt) - t[c] * rf) + 2.0 * r[c] * tf);
            g5[c * nbd + i] = 3.0 * r[c] * bf * (rinv3 * rinv * rinv);
        }
#undef DOT3
    }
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
                gradient_terms(nbd, points, tangents, tx + 3 * j, linear + 12 * j, f, g1 + 3 * j * nbd,
                               g3 + 3 * j * nbd, g5 + 3 * j * nbd);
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
