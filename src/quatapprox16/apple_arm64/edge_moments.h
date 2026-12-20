#ifndef QA16_EDGE_MOMENTS_H
#define QA16_EDGE_MOMENTS_H

#include <arm_neon.h>
#include <math.h>

enum { NTERMS = 16, HWIDTH = NTERMS * NTERMS - 1 };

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

/* One complex H^T W moment for each field component, real and imaginary
 * parts in adjacent lanes. Order zero has no imaginary column. */
typedef struct { float64x2_t x, y, z; } field_moment;

static inline field_moment load_moment(const double *base, int p)
{
    if (p == 0) return (field_moment){{base[0], 0}, {base[HWIDTH], 0}, {base[2 * HWIDTH], 0}};
    const double *v = base + 2 * p - 1;
    return (field_moment){vld1q_f64(v), vld1q_f64(v + HWIDTH), vld1q_f64(v + 2 * HWIDTH)};
}

static inline float64x2_t times_i(float64x2_t z)
{
    return vextq_f64(z, z, 1) * (float64x2_t){-1.0, 1.0};
}

/* Transpose of q0*f + qv cross f, in the same component order as the
 * four split columns in contract_direct_field_transposed. */
static inline void store_moment(double *out, field_moment dx, field_moment dy, field_moment dz)
{
    vst1q_f64(out,     dx.x + dy.y + dz.z);
    vst1q_f64(out + 2, dy.z - dz.y);
    vst1q_f64(out + 4, dz.x - dx.z);
    vst1q_f64(out + 6, dx.y - dy.x);
}

/* Conjugate orders contribute twice to the real order-zero row. */
static inline void zero_moment(double *out, field_moment lo, field_moment mid, int n, double up)
{
    const double c = 2 * up;
    const field_moment dx = {lo.x * n, lo.y * n, lo.z * n};
    const field_moment dy = {{c * mid.x[0], 0}, {c * mid.y[0], 0}, {c * mid.z[0], 0}};
    const field_moment dz = {{-c * mid.x[1], 0}, {-c * mid.y[1], 0}, {-c * mid.z[1], 0}};
    store_moment(out, dx, dy, dz);
}

/* The adjoint of build_degree at nonzero order p takes its three inputs
 * from p-1, p, p+1. The global x axis is the harmonic z axis. */
static inline void nonzero_moment(double *out, field_moment lo, field_moment mid, field_moment hi,
                                  double axial, double up, double down)
{
    const field_moment dx = {mid.x * axial, mid.y * axial, mid.z * axial};
    const field_moment dy = {vfmsq_n_f64(hi.x * up, lo.x, down),
                             vfmsq_n_f64(hi.y * up, lo.y, down),
                             vfmsq_n_f64(hi.z * up, lo.z, down)};
    const field_moment dz = {times_i(vfmaq_n_f64(hi.x * up, lo.x, down)),
                             times_i(vfmaq_n_f64(hi.y * up, lo.y, down)),
                             times_i(vfmaq_n_f64(hi.z * up, lo.z, down))};
    store_moment(out, dx, dy, dz);
}

#endif
