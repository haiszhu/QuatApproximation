/* Batched local-expansion translation on Apple ARM64.
 *
 * Same arithmetic as the batched path of qa16_lap3ddlp_translate_r64 and
 * qa16_lap3dslp_translate_r64 in local_expansion_translation.f90: identical
 * translation factors, harmonic weights accumulated in the same order, and the
 * same Cartesian harmonic recurrence. NEON forms separate real and imaginary
 * products for DLP and interleaves them on output. SME writes the complex
 * layout directly. The DLP rows are degrees 1..16 and use displacement harmonics of
 * degree at most 15; the SLP adds the degree-zero row, which uses degree 16.
 * For qa16_lap3ddlpn_translate_r64 each target owns four columns of the same
 * products, the harmonics and their derivatives in the target. */
#include <arm_neon.h>
#include <arm_sme.h>
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "qa16_arm.h"
#include "neon_tile.h"
#include "edge_moments.h"

#define SME_TARGET __attribute__((target("sme2,sme-f64f64")))

enum { NSOURCE = 136, NCOEFF = 153, ROWS = 4 * NCOEFF, CHUNK = 64 };
/* Displacement harmonics through degree 16: real parts of degrees <= 15 (the
 * imaginary part of the DLP and SLP rows) and imaginary parts of degrees <= 16
 * (the SLP degree-zero row reads degree 16). */
enum { REAL_MODES = NSOURCE, IMAG_MODES = NTERMS * (NTERMS + 1) / 2 };

/* ---- Fixed tables, formed once. ---- */
static double factors[2][2][NSOURCE][NCOEFF];        /* factors(row,col,branch) of the DLP [0] and SLP [1] */
static double first[NTERMS + 1][NTERMS + 1], second[NTERMS + 1][NTERMS + 1];
/* factors(row,col,branch) = row_factor(row)*mode_factor(degree,order)*col_factor(col)
 * times the branch's sign, for qa16_arm_omegasdlp: anm(l,k) with the ratio's
 * l part, (-1)^degree anm(degree,order) degree!, and the ratio's n part over
 * anm(n,p). */
static double row_factor[2][NCOEFF], mode_factor[NTERMS + 1][NTERMS + 1], col_factor[2][NSOURCE];
/* qa16_arm_omegasdlp's terms row by row: the column (n,p) and the harmonic,
 * indexed into the first branch's harmonics of order p-k, their negatives for
 * odd k, then the second branch's of order p+k. */
enum { MODES1 = NTERMS * (NTERMS + 1) / 2, MODES2 = (NTERMS + 1) * (NTERMS + 1), OMEGA_TERMS = 7380 };
static struct { uint16_t col, mode; } omega_terms[OMEGA_TERMS];
static int omega_row_start[NCOEFF + 1];
/* The same terms for the SME sums, by blocks of 16 columns (one ZA vector
 * group each): block b lists its rows' runs omega_runs[omega_block_start[b]..]
 * of terms with the column local to the block, in the row-by-row order. */
enum { OMEGA_BLOCKS = (NSOURCE + 15) / 16, OMEGA_MODES = 2 * MODES1 + MODES2 };
static struct { uint16_t col, mode; } omega_block_terms[OMEGA_TERMS];
static struct { uint16_t row, start, stop; } omega_runs[OMEGA_BLOCKS * NCOEFF];
static int omega_block_start[OMEGA_BLOCKS + 1];
static pthread_once_t tables_once = PTHREAD_ONCE_INIT;

static void make_tables(void)
{
    double sqrt_factorial[2 * NTERMS + 1], factorial[2 * NTERMS + 1];
    double anm[NTERMS + 1][2 * NTERMS + 1];
    sqrt_factorial[0] = 1.0;
    factorial[0] = 1.0;
    for (int n = 1; n <= 2 * NTERMS; ++n) {
        sqrt_factorial[n] = sqrt_factorial[n - 1] * sqrt((double)n);
        factorial[n] = factorial[n - 1] * n;
    }
    for (int n = 0; n <= NTERMS; ++n)
        for (int p = -n; p <= n; ++p)
            anm[n][p + NTERMS] = (n % 2 ? -1.0 : 1.0) / (sqrt_factorial[n - p] * sqrt_factorial[n + p]);
    /* slprationp's ratio (l-1)!(n-l)!/n! for the SLP, (l-2)!(n-l)!/(n-1)! for the DLP. */
    for (int slp = 0; slp < 2; ++slp)
        for (int l = 1 - slp; l <= NTERMS; ++l)
            for (int k = -l; k <= 0; ++k) {
                const int row = l * (l + 1) / 2 + l + k;
                for (int n = l; n <= NTERMS; ++n) {
                    const int degree = n - l;
                    double ratio = 1.0;
                    if (slp && l > 0) ratio = factorial[l - 1] * factorial[degree] / factorial[n];
                    if (!slp && l > 1) ratio = factorial[l - 2] * factorial[degree] / factorial[n - 1];
                    for (int p = 1; p <= n; ++p) {
                        const int col = n * (n - 1) / 2 + p - 1;
                        for (int branch = 0; branch < 2; ++branch) {
                            const int q = branch ? -k : k;
                            if (abs(p - q) > degree) continue;
                            const int parity = (p - abs(p - q) - abs(q)) / 2 + n + l;
                            factors[slp][branch][col][row] = (parity % 2 ? -1.0 : 1.0) * anm[degree][p - q + NTERMS]
                                                             * anm[l][q + NTERMS] / anm[n][p + NTERMS] * ratio;
                        }
                    }
                }
            }
    for (int slp = 0; slp < 2; ++slp) {
        for (int l = 0; l <= NTERMS; ++l)
            for (int k = -l; k <= 0; ++k) {
                double ratio = 1.0;
                if (slp && l > 0) ratio = factorial[l - 1];
                if (!slp && l > 1) ratio = factorial[l - 2];
                row_factor[slp][l * (l + 1) / 2 + l + k] = anm[l][k + NTERMS] * ratio;
            }
        for (int n = 1; n <= NTERMS; ++n)
            for (int p = 1; p <= n; ++p)
                col_factor[slp][n * (n - 1) / 2 + p - 1] = 1.0 / (anm[n][p + NTERMS] * factorial[slp ? n : n - 1]);
    }
    for (int d = 0; d <= NTERMS; ++d)
        for (int q = 0; q <= d; ++q) mode_factor[d][q] = (d % 2 ? -1.0 : 1.0) * anm[d][q + NTERMS] * factorial[d];
    int term = 0;
    for (int l = 0; l <= NTERMS; ++l)
        for (int k = -l; k <= 0; ++k) {
            omega_row_start[l * (l + 1) / 2 + l + k] = term;
            /* All first-branch terms, then the second's: a column's two terms
             * are far apart, so its second update does not wait on the first. */
            for (int n = l; n <= NTERMS; ++n) {
                const int d = n - l, last = n < d + k ? n : d + k;
                for (int p = 1; p <= last; ++p)
                    omega_terms[term++] = (__typeof__(omega_terms[0])){(uint16_t)(n * (n - 1) / 2 + p - 1),
                        (uint16_t)((k % 2 ? MODES1 : 0) + d * (d - 1) / 2 + p - k - 1)};
            }
            for (int n = l; n <= NTERMS && k != 0; ++n) {
                const int d = n - l, start = 1 > -d - k ? 1 : -d - k, stop = n < d - k ? n : d - k;
                for (int p = start; p <= stop; ++p)
                    omega_terms[term++] = (__typeof__(omega_terms[0])){(uint16_t)(n * (n - 1) / 2 + p - 1),
                        (uint16_t)(2 * MODES1 + d * d + d + p + k)};
            }
        }
    omega_row_start[NCOEFF] = term;
    int run = 0;
    term = 0;
    for (int b = 0; b < OMEGA_BLOCKS; ++b) {
        omega_block_start[b] = run;
        for (int row = 0; row < NCOEFF; ++row) {
            const int start = term;
            for (int e = omega_row_start[row]; e < omega_row_start[row + 1]; ++e)
                if (omega_terms[e].col / 16 == b)
                    omega_block_terms[term++] = (__typeof__(omega_block_terms[0])){(uint16_t)(omega_terms[e].col % 16),
                                                                                    omega_terms[e].mode};
            if (term > start) omega_runs[run++] = (__typeof__(omega_runs[0])){(uint16_t)row, (uint16_t)start, (uint16_t)term};
        }
    }
    omega_block_start[OMEGA_BLOCKS] = run;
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

/* ---- Per-degree weight blocks. ----
 * Degree l owns 4(l+1) output rows, starting at shifted row 4*l*(l+1)/2.
 * The real part uses imaginary harmonics of degree <= 16-l; the imaginary
 * part uses real harmonics of degree <= 16-l on its first 4l rows. */
typedef qa16_arm_degree_block degree_block;

static int64_t degree_layout(degree_block block[NTERMS + 1], int first)
{
    int64_t offset = 0;
    for (int l = first; l <= NTERMS; ++l) {
        const int top = NTERMS - l;
        block[l] = (degree_block){4 * (l + 1), top * (top + 1) / 2, 4 * l, (top + 1) * (top + 2) / 2, 0, 0};
        block[l].real_offset = offset;
        offset += (int64_t)block[l].real_rows * block[l].real_terms;
        block[l].imag_offset = offset;
        offset += (int64_t)block[l].imag_rows * block[l].imag_terms;
    }
    return offset;
}

/* The weight loop of the Fortran batched translation, with each degree's
 * weights stored as a compact column-major block. */
static void harmonic_weights(const double *a, const degree_block block[NTERMS + 1], double *weights, int slp)
{
    for (int l = 1 - slp; l <= NTERMS; ++l) {
        double *real_w = weights + block[l].real_offset, *imag_w = weights + block[l].imag_offset;
        const int real_rows = block[l].real_rows, imag_rows = block[l].imag_rows;
        for (int k = -l; k <= 0; ++k) {
            const int row = l * (l + 1) / 2 + l + k;
            const int local = 4 * (k + l);
            for (int n = l; n <= NTERMS; ++n) {
                const int degree = n - l;
                const int last = n < degree + k ? n : degree + k;
                for (int p = 1; p <= last; ++p) {
                    const int col = n * (n - 1) / 2 + p - 1, q = p - k;
                    const int real_mode = degree * (degree + 1) / 2 + q, imag_mode = degree * (degree - 1) / 2 + q - 1;
                    const float64x2_t f = vdupq_n_f64(factors[slp][0][col][row]);
                    const float64x2_t lo = vmulq_f64(f, vld1q_f64(a + 4 * col));
                    const float64x2_t hi = vmulq_f64(f, vld1q_f64(a + 4 * col + 2));
                    double *w = real_w + local + (int64_t)real_rows * imag_mode;
                    vst1q_f64(w, vaddq_f64(vld1q_f64(w), lo));
                    vst1q_f64(w + 2, vaddq_f64(vld1q_f64(w + 2), hi));
                    if (k != 0) {
                        w = imag_w + local + (int64_t)imag_rows * real_mode;
                        vst1q_f64(w, vaddq_f64(vld1q_f64(w), lo));
                        vst1q_f64(w + 2, vaddq_f64(vld1q_f64(w + 2), hi));
                    }
                }
                if (k == 0) continue;  /* Physical order-zero edge moments are real. */
                const int start = 1 > -degree - k ? 1 : -degree - k, stop = n < degree - k ? n : degree - k;
                for (int p = start; p <= stop; ++p) {
                    const int col = n * (n - 1) / 2 + p - 1, q = p + k, aq = abs(q);
                    const int real_mode = degree * (degree + 1) / 2 + aq, imag_mode = degree * (degree - 1) / 2 + aq - 1;
                    const float64x2_t f = vdupq_n_f64(factors[slp][1][col][row]);
                    const float64x2_t lo = vmulq_f64(f, vld1q_f64(a + 4 * col));
                    const float64x2_t hi = vmulq_f64(f, vld1q_f64(a + 4 * col + 2));
                    double *w;
                    if (q != 0) {
                        w = real_w + local + (int64_t)real_rows * imag_mode;
                        vst1q_f64(w, vaddq_f64(vld1q_f64(w), q > 0 ? lo : vnegq_f64(lo)));
                        vst1q_f64(w + 2, vaddq_f64(vld1q_f64(w + 2), q > 0 ? hi : vnegq_f64(hi)));
                    }
                    w = imag_w + local + (int64_t)imag_rows * real_mode;
                    vst1q_f64(w, vsubq_f64(vld1q_f64(w), lo));
                    vst1q_f64(w + 2, vsubq_f64(vld1q_f64(w + 2), hi));
                }
            }
        }
    }
}

/* ---- Displacement harmonics for two targets per vector. ----
 * The regular solid-harmonic recurrence of solid_harmonics at x=-tx([2,3,1]),
 * through degree top. Row d*(d+1)/2+p of hr holds Re H(d,p) for d <= 15 and
 * row d*(d-1)/2+p-1 of hi holds Im H(d,p), with targets along each row. */
static void displacement_harmonics(int64_t count, const double *tx, double *hr, double *hi, int64_t ld, int top)
{
    for (int64_t t = 0; t < count; t += 2) {
        const int both = t + 1 < count;
        const double *u = tx + 3 * t, *v = both ? u + 3 : u;
        const float64x2_t x1 = vnegq_f64((float64x2_t){u[1], v[1]});
        const float64x2_t x2 = vnegq_f64((float64x2_t){u[2], v[2]});
        const float64x2_t x3 = vnegq_f64((float64x2_t){u[0], v[0]});
        const float64x2_t radius2 = vaddq_f64(vaddq_f64(vmulq_f64(x1, x1), vmulq_f64(x2, x2)), vmulq_f64(x3, x3));
        float64x2_t diag_re = vdupq_n_f64(1.0), diag_im = vdupq_n_f64(0.0);
        for (int p = 0; p <= top; ++p) {
            if (p > 0) {
                /* H(p,p) = -(first*xy)*H(p-1,p-1). */
                const float64x2_t f = vdupq_n_f64(first[p][p]);
                const float64x2_t c_re = vmulq_f64(f, x1), c_im = vmulq_f64(f, x2);
                const float64x2_t re = vsubq_f64(vmulq_f64(c_re, diag_re), vmulq_f64(c_im, diag_im));
                const float64x2_t im = vaddq_f64(vmulq_f64(c_re, diag_im), vmulq_f64(c_im, diag_re));
                diag_re = vnegq_f64(re);
                diag_im = vnegq_f64(im);
            }
            float64x2_t prev_re = diag_re, prev_im = diag_im, cur_re, cur_im;
            const int64_t column = t;
#define STORE_HARMONIC(n, re, im)                                                              \
            do {                                                                               \
                double *dst = hr + (int64_t)((n) * ((n) + 1) / 2 + p) * ld + column;           \
                if ((n) < NTERMS) {                                                            \
                    if (both) vst1q_f64(dst, re); else vst1q_lane_f64(dst, re, 0);             \
                }                                                                              \
                if (p > 0) {                                                                   \
                    dst = hi + (int64_t)((n) * ((n) - 1) / 2 + p - 1) * ld + column;           \
                    if (both) vst1q_f64(dst, im); else vst1q_lane_f64(dst, im, 0);             \
                }                                                                              \
            } while (0)
            STORE_HARMONIC(p, prev_re, prev_im);
            if (p == top) break;
            {
                const float64x2_t s = vmulq_f64(vdupq_n_f64(first[p + 1][p]), x3);
                cur_re = vmulq_f64(s, prev_re);
                cur_im = vmulq_f64(s, prev_im);
                STORE_HARMONIC(p + 1, cur_re, cur_im);
            }
            for (int n = p + 2; n <= top; ++n) {
                const float64x2_t s = vmulq_f64(vdupq_n_f64(first[n][p]), x3);
                const float64x2_t r = vmulq_f64(vdupq_n_f64(second[n][p]), radius2);
                const float64x2_t next_re = vsubq_f64(vmulq_f64(s, cur_re), vmulq_f64(r, prev_re));
                const float64x2_t next_im = vsubq_f64(vmulq_f64(s, cur_im), vmulq_f64(r, prev_im));
                STORE_HARMONIC(n, next_re, next_im);
                prev_re = cur_re; prev_im = cur_im;
                cur_re = next_re; cur_im = next_im;
            }
#undef STORE_HARMONIC
        }
    }
}

/* ---- Displacement harmonics with their target derivatives. ----
 * Each target owns columns 4t..4t+3 of hr and hi: the harmonics of
 * displacement_harmonics through degree 15, then their derivatives in tx(1),
 * tx(2) and tx(3), which are minus the gradient components 3, 1 and 2 at
 * x=-tx([2,3,1]). The recurrence is differentiated term by term, as
 * solid_harmonics does; h[0] is the value and h[1..3] its gradient. */
static void displacement_gradients(int64_t count, const double *tx, double *hr, double *hi, int64_t ld)
{
    const int top = NTERMS - 1;
    for (int64_t t = 0; t < count; t += 2) {
        const int both = t + 1 < count;
        const double *u = tx + 3 * t, *v = both ? u + 3 : u;
        const float64x2_t x[3] = {vnegq_f64((float64x2_t){u[1], v[1]}), vnegq_f64((float64x2_t){u[2], v[2]}),
                                  vnegq_f64((float64x2_t){u[0], v[0]})};
        const float64x2_t radius2 = vaddq_f64(vaddq_f64(vmulq_f64(x[0], x[0]), vmulq_f64(x[1], x[1])),
                                              vmulq_f64(x[2], x[2]));
        const float64x2_t zero = vdupq_n_f64(0.0);
        float64x2_t diag_re[4] = {vdupq_n_f64(1.0), zero, zero, zero}, diag_im[4] = {zero, zero, zero, zero};
        /* Slot s of a target stores h[0], or minus h[component[s]]. */
        static const int component[4] = {0, 3, 1, 2};
#define STORE_HARMONIC(n, re, im)                                                              \
        do {                                                                                   \
            double *dst = hr + (int64_t)((n) * ((n) + 1) / 2 + p) * ld + 4 * t;                \
            for (int s = 0; s < 4; ++s) {                                                      \
                const float64x2_t value = s ? vnegq_f64(re[component[s]]) : re[0];             \
                vst1q_lane_f64(dst + s, value, 0);                                             \
                if (both) vst1q_lane_f64(dst + 4 + s, value, 1);                               \
            }                                                                                  \
            if (p > 0) {                                                                       \
                dst = hi + (int64_t)((n) * ((n) - 1) / 2 + p - 1) * ld + 4 * t;                \
                for (int s = 0; s < 4; ++s) {                                                  \
                    const float64x2_t value = s ? vnegq_f64(im[component[s]]) : im[0];         \
                    vst1q_lane_f64(dst + s, value, 0);                                         \
                    if (both) vst1q_lane_f64(dst + 4 + s, value, 1);                           \
                }                                                                              \
            }                                                                                  \
        } while (0)
        for (int p = 0; p <= top; ++p) {
            if (p > 0) {
                /* H(p,p) = -first*xy*H(p-1,p-1), with d(xy) = (1, i, 0). */
                const float64x2_t f = vdupq_n_f64(first[p][p]);
                const float64x2_t c_re = vmulq_f64(f, x[0]), c_im = vmulq_f64(f, x[1]);
                const float64x2_t old_re = vmulq_f64(f, diag_re[0]), old_im = vmulq_f64(f, diag_im[0]);
                for (int c = 0; c < 4; ++c) {
                    float64x2_t re = vsubq_f64(vmulq_f64(c_re, diag_re[c]), vmulq_f64(c_im, diag_im[c]));
                    float64x2_t im = vaddq_f64(vmulq_f64(c_re, diag_im[c]), vmulq_f64(c_im, diag_re[c]));
                    if (c == 1) { re = vaddq_f64(re, old_re); im = vaddq_f64(im, old_im); }
                    if (c == 2) { re = vsubq_f64(re, old_im); im = vaddq_f64(im, old_re); }
                    diag_re[c] = vnegq_f64(re);
                    diag_im[c] = vnegq_f64(im);
                }
            }
            float64x2_t prev_re[4], prev_im[4], cur_re[4], cur_im[4];
            for (int c = 0; c < 4; ++c) { prev_re[c] = diag_re[c]; prev_im[c] = diag_im[c]; }
            STORE_HARMONIC(p, prev_re, prev_im);
            if (p == top) break;
            {
                /* H(p+1,p) = first*x3*H(p,p). */
                const float64x2_t f = vdupq_n_f64(first[p + 1][p]), s = vmulq_f64(f, x[2]);
                for (int c = 0; c < 4; ++c) { cur_re[c] = vmulq_f64(s, prev_re[c]); cur_im[c] = vmulq_f64(s, prev_im[c]); }
                cur_re[3] = vaddq_f64(cur_re[3], vmulq_f64(f, prev_re[0]));
                cur_im[3] = vaddq_f64(cur_im[3], vmulq_f64(f, prev_im[0]));
                STORE_HARMONIC(p + 1, cur_re, cur_im);
            }
            for (int n = p + 2; n <= top; ++n) {
                /* H(n,p) = first*x3*H(n-1,p) - second*|x|^2*H(n-2,p). */
                const float64x2_t f = vdupq_n_f64(first[n][p]), g = vdupq_n_f64(second[n][p]);
                const float64x2_t s = vmulq_f64(f, x[2]), r = vmulq_f64(g, radius2);
                float64x2_t next_re[4], next_im[4];
                for (int c = 0; c < 4; ++c) {
                    next_re[c] = vsubq_f64(vmulq_f64(s, cur_re[c]), vmulq_f64(r, prev_re[c]));
                    next_im[c] = vsubq_f64(vmulq_f64(s, cur_im[c]), vmulq_f64(r, prev_im[c]));
                }
                next_re[3] = vaddq_f64(next_re[3], vmulq_f64(f, cur_re[0]));
                next_im[3] = vaddq_f64(next_im[3], vmulq_f64(f, cur_im[0]));
                for (int c = 1; c < 4; ++c) {
                    const float64x2_t twice = vmulq_f64(g, vaddq_f64(x[c - 1], x[c - 1]));
                    next_re[c] = vsubq_f64(next_re[c], vmulq_f64(twice, prev_re[0]));
                    next_im[c] = vsubq_f64(next_im[c], vmulq_f64(twice, prev_im[0]));
                }
                STORE_HARMONIC(n, next_re, next_im);
                for (int c = 0; c < 4; ++c) {
                    prev_re[c] = cur_re[c]; prev_im[c] = cur_im[c];
                    cur_re[c] = next_re[c]; cur_im[c] = next_im[c];
                }
            }
        }
#undef STORE_HARMONIC
    }
}

/* ---- SME products. ----
 * For each degree, 16 output rows by 16 targets: tiles 0-3 hold the real part
 * and tiles 4-7 the imaginary part. Each element is one FMA chain over the
 * harmonic modes in order. Column s of a tile pair is one target's rows; the
 * real and imaginary slices are stored interleaved into at. */
#define TILE_PAIR_STORE(rv, tv)                                                                  \
    for (int s = 0; s < 8; ++s) {                                                                \
        const int64_t t = j0 + 8 * (tv) + s;                                                     \
        if (t < count) {                                                                         \
            svfloat64_t re = svread_ver_za64_f64_m(svdup_f64(0), all, 2 * (rv) + (tv), s);        \
            svfloat64_t im = svread_ver_za64_f64_m(svdup_f64(0), all, 4 + 2 * (rv) + (tv), s);    \
            svst2_f64((rv) ? rows1 : rows0, at + t * 2 * ROWS + 2 * (first_row + i0 + 8 * (rv)),   \
                      svcreate2_f64(re, im));                                                    \
        }                                                                                        \
    }

SME_TARGET __arm_locally_streaming __arm_new("za")
static void translate_streaming(int64_t count, const degree_block *block, const double *weights,
                                const double *hr, const double *hi, int64_t ld, double *at, int first)
{
    const svbool_t all = svptrue_b64();
    for (int l = first; l <= NTERMS; ++l) {
        const int64_t first_row = 4 * l * (l + 1) / 2;
        const int real_rows = block[l].real_rows, real_terms = block[l].real_terms;
        const int imag_rows = block[l].imag_rows, imag_terms = block[l].imag_terms;
        const double *real_w = weights + block[l].real_offset, *imag_w = weights + block[l].imag_offset;
        for (int64_t j0 = 0; j0 < count; j0 += 16) {
            const svbool_t cols0 = svwhilelt_b64(j0, count), cols1 = svwhilelt_b64(j0 + 8, count);
            for (int i0 = 0; i0 < real_rows; i0 += 16) {
                const svbool_t rows0 = svwhilelt_b64(i0, real_rows), rows1 = svwhilelt_b64(i0 + 8, real_rows);
                const svbool_t imag0 = svwhilelt_b64(i0, imag_rows), imag1 = svwhilelt_b64(i0 + 8, imag_rows);
                svzero_za();
                const double *a = real_w + i0, *b = hi + j0;
                for (int k = 0; k < real_terms; ++k) {
                    svfloat64_t a0 = svld1_f64(rows0, a), a1 = svld1_f64(rows1, a + 8);
                    svfloat64_t b0 = svld1_f64(cols0, b), b1 = svld1_f64(cols1, b + 8);
                    svmopa_za64_f64_m(0, rows0, cols0, a0, b0);
                    svmopa_za64_f64_m(1, rows0, cols1, a0, b1);
                    svmopa_za64_f64_m(2, rows1, cols0, a1, b0);
                    svmopa_za64_f64_m(3, rows1, cols1, a1, b1);
                    a += real_rows;
                    b += ld;
                }
                a = imag_w + i0;
                b = hr + j0;
                /* The order-zero row of degree zero is real. */
                for (int k = 0; k < (imag_rows > 0 ? imag_terms : 0); ++k) {
                    svfloat64_t a0 = svld1_f64(imag0, a), a1 = svld1_f64(imag1, a + 8);
                    svfloat64_t b0 = svld1_f64(cols0, b), b1 = svld1_f64(cols1, b + 8);
                    svmopa_za64_f64_m(4, imag0, cols0, a0, b0);
                    svmopa_za64_f64_m(5, imag0, cols1, a0, b1);
                    svmopa_za64_f64_m(6, imag1, cols0, a1, b0);
                    svmopa_za64_f64_m(7, imag1, cols1, a1, b1);
                    a += imag_rows;
                    b += ld;
                }
                TILE_PAIR_STORE(0, 0) TILE_PAIR_STORE(0, 1) TILE_PAIR_STORE(1, 0) TILE_PAIR_STORE(1, 1)
            }
        }
    }
}

/* Each degree has a multiple of four rows. The last tile may use spare
 * columns in the padded harmonic and product buffers, never in tx or at. */
static void translation_product(int rows, int count, int terms, const double *weights,
                                const double *h, int ld, double *out, int ldout)
{
    int i = 0;
    for (; i + 12 <= rows; i += 12)
        for (int j = 0; j < count; j += 4)
            qa16_neon_tile(6, 4, terms, weights + i, rows, h + j, ld, out + i + j * ldout, ldout);
    if (i + 8 <= rows) {
        for (int j = 0; j < count; j += 4)
            qa16_neon_tile(4, 4, terms, weights + i, rows, h + j, ld, out + i + j * ldout, ldout);
        i += 8;
    }
    if (i < rows)
        for (int j = 0; j < count; j += 8)
            qa16_neon_tile(2, 8, terms, weights + i, rows, h + j, ld, out + i + j * ldout, ldout);
}

static void translate_dlp_degrees(int count, const degree_block *block, const double *weights,
                                  const double *hr, const double *hi, int ld, double *re, double *at, int top)
{
    /* The zero-initialized scratch retains zero in degree zero, the real
     * part of degree 16 and each order-zero imaginary component. */
    const int rows = 4 * (top + 1) * (top + 2) / 2;
    double *im = re + rows * ld;
    for (int l = 1; l <= top; ++l) {
        const int row = 4 * l * (l + 1) / 2;
        const degree_block b = block[l];
        if (b.real_terms)
            translation_product(b.real_rows, count, b.real_terms, weights + b.real_offset, hi, ld, re + row, rows);
        translation_product(b.imag_rows, count, b.imag_terms, weights + b.imag_offset, hr, ld, im + row, rows);
    }
    for (int i = 0; i < count * rows; i += 2) {
        const float64x2x2_t z = {{vld1q_f64(re + i), vld1q_f64(im + i)}};
        vst2q_f64(at + 2 * i, z);
    }
}

static void translate_dlp_neon(int count, const degree_block *block, const double *weights,
                               const double *hr, const double *hi, int ld, double *re, double *at)
{
    translate_dlp_degrees(count, block, weights, hr, hi, ld, re, at, NTERMS);
}

/* Pack degrees 0:11 in batches of eight targets, real orders 0:d followed
 * by imaginary orders 1:d. The last batch reads only padded scratch. */
static void pack_displacements(int count, const double *hr, const double *hi, int ld, double *z)
{
    for (int t = 0; t < count; t += QA16_DLP_BATCH) {
        double *dst = z + t * QA16_DLP_MODES;
        for (int d = 0; d < NTERMS - QA16_DLP_SPLIT; ++d) {
            for (int p = 0; p <= d; ++p)
                memcpy(dst + (d * d + p) * QA16_DLP_BATCH, hr + (d * (d + 1) / 2 + p) * ld + t,
                       QA16_DLP_BATCH * sizeof(double));
            for (int p = 1; p <= d; ++p)
                memcpy(dst + (d * d + d + p) * QA16_DLP_BATCH, hi + (d * (d - 1) / 2 + p - 1) * ld + t,
                       QA16_DLP_BATCH * sizeof(double));
        }
    }
}

int qa16_arm_dlp_translate_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                                const double *dsxbd, const double *edge_basis, const double *a,
                                double *g1, double *g3, double *gas, double *work, double *f0)
{
    if (m <= 0) return 0;
    pthread_once(&tables_once, make_tables);
    degree_block block[NTERMS + 1];
    const int64_t weight_count = degree_layout(block, 1);
    const int ld = m < CHUNK ? ((int)m + 7) / 8 * 8 : CHUNK;
    const int scratch = (REAL_MODES + IMAG_MODES + 8 * QA16_DLP_LOW) * ld;
    double *weights = calloc((size_t)(weight_count + scratch), sizeof(double));
    if (!weights) return 1;
    double *hr = weights + weight_count, *hi = hr + REAL_MODES * ld, *re = hi + IMAG_MODES * ld;

    /* All degrees use the same fitted density J*a. Keep the high weight
     * blocks alive through the edge contraction, local to this call. */
    double coeff[4 * NSOURCE];
    for (int j = 0; j < NSOURCE; ++j) {
        coeff[4 * j] = a[4 * j];
        for (int c = 1; c < 4; ++c) coeff[4 * j + c] = -a[4 * j + c];
    }
    harmonic_weights(coeff, block, weights, 0);

    /* A single target cannot hold a padded batch of 144 modes alongside
     * its low coefficients. For m >= one batch, padding uses < 2*m slots. */
    _Static_assert(8 * QA16_DLP_LOW + 2 * QA16_DLP_MODES <= 8 * NCOEFF,
                   "DLP translation workspace too small");
    double ztail[QA16_DLP_BATCH * QA16_DLP_MODES];
    double *z = m < QA16_DLP_BATCH ? ztail : work + 8 * QA16_DLP_LOW * m;
    for (int64_t j = 0; j < m; j += CHUNK) {
        const int count = m - j < CHUNK ? (int)(m - j) : CHUNK;
        displacement_harmonics(count, tx + 3 * j, hr, hi, ld, NTERMS - 1);
        pack_displacements(count, hr, hi, ld, z + QA16_DLP_MODES * j);
        translate_dlp_degrees(count, block, weights, hr, hi, ld, re, work + 8 * QA16_DLP_LOW * j, QA16_DLP_SPLIT);
    }
    const int status = qa16_arm_dlp_split_edge(m, tx, nbd, sxbd, dsxbd, edge_basis, work, z,
                                               block, weights, g1, g3, gas, f0);
    free(weights);
    return status;
}

/* Two LocLoc passes with the same fitted density. The first gives the base
 * field. Weighting displacement degree d by d+1 in the second lets the edge
 * contraction recover all three target derivatives from one translation. */
int qa16_arm_dlpn_translate_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                                 const double *dsxbd, const double *edge_basis, const double *a,
                                 double *g1, double *g3, double *g5, double *gas, double *work, double *f0)
{
    return qa16_arm_dlpn_translate_edge_ssq(m, tx, nbd, sxbd, dsxbd, edge_basis, a, g1, g3, g5,
                                             gas, work, f0, NULL, NULL, NULL, NULL);
}

static inline int dlpn_swap_mask(const int64_t *id)
{
    return (id[0] != 0) | ((id[1] != 0) << 1) | ((id[2] != 0) << 2);
}

int qa16_arm_dlpn_translate_edge_ssq(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                                     const double *dsxbd, const double *edge_basis, const double *a,
                                     double *g1, double *g3, double *g5, double *gas, double *work, double *f0,
                                     const int64_t *ssq_id, const double *ssq_weights,
                                     const double *ssq_linear, double *ssq_sum)
{
    enum { BATCH = QA16_DLP_BATCH, MODES = QA16_DLP_MODES, LOW = 8 * QA16_DLP_LOW };
    enum { RADIAL = QA16_DLPN_RADIAL_MODES, D = NTERMS - QA16_DLP_SPLIT };
    if (m <= 0) return 0;

    /* Give each GL16 batch one SSQ edge mask. Only the translation input
     * is reordered. Edge weights and results use the original target IDs. */
    const double *targets = tx;
    qa16_arm_dlpn_batch *batches = NULL;
    double *extra = NULL;
    if (ssq_sum && nbd == 48 && !qa16_arm_sme_available()) {
        if (!ssq_id || !ssq_linear || (uint64_t)m > SIZE_MAX / (8 * NCOEFF * sizeof(double))) return 1;
        int64_t counts[8] = {0}, next[8];
        for (int64_t j = 0; j < m; ++j) ++counts[dlpn_swap_mask(ssq_id + 3 * j)];
        if (counts[0] != m) {
            if (!ssq_weights) return 1;
            int64_t packed = 0;
            for (int mask = 0; mask < 8; ++mask) {
                next[mask] = packed;
                packed += (counts[mask] + BATCH - 1) / BATCH * BATCH;
            }
            batches = malloc((size_t)(packed / BATCH) * sizeof(*batches));
            if (!batches) return 1;

            /* Up to seven padding lanes per mask can exceed the caller's
             * scratch for short lists. Keep the public workspace unchanged. */
            const int64_t needed = packed * (2 * LOW + MODES + RADIAL + 3);
            if (needed > 8 * NCOEFF * m) {
                extra = malloc((size_t)needed * sizeof(double));
                if (!extra) {
                    free(batches);
                    return 1;
                }
                work = extra;
            }
            double *xyz = work + packed * (2 * LOW + MODES + RADIAL);
            for (int64_t j = 0; j < m; ++j) {
                const int mask = dlpn_swap_mask(ssq_id + 3 * j);
                const int64_t k = next[mask]++;
                qa16_arm_dlpn_batch *batch = batches + k / BATCH;
                batch->mask = mask;
                batch->count = (int)(k % BATCH) + 1;
                batch->target[k % BATCH] = j;
                memcpy(xyz + 3 * k, tx + 3 * j, 3 * sizeof(double));
            }
            for (int64_t k = 0; k < packed; k += BATCH) {
                const int n = batches[k / BATCH].count;
                for (int t = n; t < BATCH; ++t)
                    memcpy(xyz + 3 * (k + t), xyz + 3 * (k + n - 1), 3 * sizeof(double));
            }
            targets = xyz;
            m = packed;
        }
    }

    pthread_once(&tables_once, make_tables);
    degree_block block[NTERMS + 1];
    const int64_t weight_count = degree_layout(block, 1);
    const int ld = m < CHUNK ? ((int)m + BATCH - 1) / BATCH * BATCH : CHUNK;
    const int scratch = (REAL_MODES + IMAG_MODES + LOW) * ld;
    double *weights = calloc((size_t)(weight_count + scratch), sizeof(double));
    if (!weights) {
        free(extra);
        free(batches);
        return 1;
    }
    double *hr = weights + weight_count, *hi = hr + REAL_MODES * ld, *re = hi + IMAG_MODES * ld;

    double coeff[4 * NSOURCE];
    for (int j = 0; j < NSOURCE; ++j) {
        coeff[4 * j] = a[4 * j];
        for (int c = 1; c < 4; ++c) coeff[4 * j + c] = -a[4 * j + c];
    }
    harmonic_weights(coeff, block, weights, 0);

    /* Each pass stores degrees 1:4 and a padded set of displacement modes.
     * With at least one full batch the padded pitch is smaller than 2*m. */
    _Static_assert(2 * LOW + 2 * (MODES + RADIAL) <= 8 * NCOEFF,
                   "DLPn translation workspace too small");
    const int64_t pitch = (m + BATCH - 1) / BATCH * BATCH;
    double tail[BATCH * (MODES + RADIAL)];
    double *low = work, *low_w = low + LOW * m;
    double *z = m < BATCH ? tail : low_w + LOW * m, *z_w = z + MODES * pitch;
    for (int64_t j = 0; j < m; j += CHUNK) {
        const int count = m - j < CHUNK ? (int)(m - j) : CHUNK;
        displacement_harmonics(count, targets + 3 * j, hr, hi, ld, NTERMS - 1);
        pack_displacements(count, hr, hi, ld, z + MODES * j);
        translate_dlp_degrees(count, block, weights, hr, hi, ld, re, low + LOW * j, QA16_DLP_SPLIT);

        /* Reuse the recurrence in place. The degree-zero weight is one. */
        for (int d = 1; d < NTERMS; ++d) {
            double *r = hr + ld * d * (d + 1) / 2, *i = hi + ld * d * (d - 1) / 2;
            for (int k = 0; k < (d + 1) * ld; k += 2)
                vst1q_f64(r + k, vmulq_n_f64(vld1q_f64(r + k), d + 1));
            for (int k = 0; k < d * ld; k += 2)
                vst1q_f64(i + k, vmulq_n_f64(vld1q_f64(i + k), d + 1));
        }
        /* Jt uses degrees 0:11. Append degree 12 for Jr in the same batch,
         * using the weighted harmonics already available for LocLoc. */
        for (int t = 0; t < count; t += BATCH) {
            double *dst = z_w + (j + t) * RADIAL;
            pack_displacements(BATCH, hr + t, hi + t, ld, dst);
            for (int p = 0; p <= D; ++p)
                memcpy(dst + (MODES + p) * BATCH, hr + (D * (D + 1) / 2 + p) * ld + t, BATCH * sizeof(double));
            for (int p = 1; p <= D; ++p)
                memcpy(dst + (MODES + D + p) * BATCH, hi + (D * (D - 1) / 2 + p - 1) * ld + t, BATCH * sizeof(double));
        }
        translate_dlp_degrees(count, block, weights, hr, hi, ld, re, low_w + LOW * j, QA16_DLP_SPLIT);
    }
    const int status = qa16_arm_dlpn_split_edge(m, tx, nbd, sxbd, dsxbd, edge_basis, low, low_w, z, z_w,
                                                block, weights, g1, g3, g5, gas, f0,
                                                ssq_id, ssq_weights, ssq_linear, ssq_sum, batches);
    free(extra);
    free(batches);
    free(weights);
    return status;
}

/* The three DLPnn passes use the same fitted density and displacement
 * recurrence. Translate degrees 1:4 explicitly and pack degrees d=0:11
 * of the displacement for the edge maps of translated degrees 5:16. */
int qa16_arm_dlpnn_translate_edge(int64_t m, const double *tx, int64_t nbd, const double *edge_basis,
                                  const double *a, const double *la, const double *mu, double *line, double *gas)
{
    enum { BATCH = QA16_DLP_BATCH, LOW = 8 * QA16_DLP_LOW, MODES = QA16_DLP_MODES };
    if (m <= 0) return 0;
    pthread_once(&tables_once, make_tables);
    degree_block block[NTERMS + 1];
    const int64_t weight_count = degree_layout(block, 1);
    const int ld = m < CHUNK ? ((int)m + BATCH - 1) / BATCH * BATCH : CHUNK;
    const int scratch = (REAL_MODES + IMAG_MODES + LOW) * ld;
    const size_t fixed = (size_t)weight_count + scratch;
    if ((uint64_t)m > (SIZE_MAX / sizeof(double) - fixed) / (3 * (LOW + MODES)) - (BATCH - 1)) return 1;
    const int64_t pitch = (m + BATCH - 1) / BATCH * BATCH;
    double *weights = calloc(fixed + 3 * pitch * (LOW + MODES), sizeof(double));
    if (!weights) return 1;
    double *hr = weights + weight_count, *hi = hr + REAL_MODES * ld, *re = hi + IMAG_MODES * ld;
    double *low = weights + fixed, *z = low + 3 * pitch * LOW;

    double coeff[4 * NSOURCE];
    for (int j = 0; j < NSOURCE; ++j) {
        coeff[4 * j] = a[4 * j];
        for (int c = 1; c < 4; ++c) coeff[4 * j + c] = -a[4 * j + c];
    }
    harmonic_weights(coeff, block, weights, 0);

    for (int64_t j = 0; j < m; j += CHUNK) {
        const int count = m - j < CHUNK ? (int)(m - j) : CHUNK;
        displacement_harmonics(count, tx + 3 * j, hr, hi, ld, NTERMS - 1);
        for (int pass = 0; pass < 3; ++pass) {
            /* In-place weights 1, d+1, (d+1)(d+2). The Hessian pass
             * doubles even the constant displacement mode. */
            if (pass) {
                for (int d = 0; d < NTERMS; ++d) {
                    double *r = hr + ld * d * (d + 1) / 2, *i = hi + ld * d * (d - 1) / 2;
                    for (int k = 0; k < (d + 1) * ld; k += 2)
                        vst1q_f64(r + k, vmulq_n_f64(vld1q_f64(r + k), d + pass));
                    for (int k = 0; k < d * ld; k += 2)
                        vst1q_f64(i + k, vmulq_n_f64(vld1q_f64(i + k), d + pass));
                }
            }
            const int64_t offset = pass * pitch + j;
            pack_displacements(count, hr, hi, ld, z + offset * MODES);
            translate_dlp_degrees(count, block, weights, hr, hi, ld, re, low + offset * LOW, QA16_DLP_SPLIT);
        }
    }
    const int status = qa16_arm_dlpnn_split_edge(m, nbd, edge_basis, pitch, low, z, block, weights, la, mu, line, gas);
    free(weights);
    return status;
}

/* The SLPn fit already includes the source normal in the patch frame.
 * Use the same displacement modes for all four quaternion fields. */
int qa16_arm_slpn_translate_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                                 const double *dsxbd, const double *edge_basis, const double *a,
                                 double *g1, double *g3, double *gas, double *work, double *f0)
{
    if (m <= 0) return 0;
    pthread_once(&tables_once, make_tables);
    degree_block block[NTERMS + 1];
    const int64_t weight_count = degree_layout(block, 1);
    const int ld = m < CHUNK ? ((int)m + 7) / 8 * 8 : CHUNK;
    const int scratch = (REAL_MODES + IMAG_MODES + 8 * QA16_DLP_LOW) * ld;
    double *weights = calloc((size_t)(weight_count + scratch), sizeof(double));
    if (!weights) return 1;
    double *hr = weights + weight_count, *hi = hr + REAL_MODES * ld, *re = hi + IMAG_MODES * ld;

    /* All degrees use the same fitted density J*a. Keep the high weight
     * blocks alive through the edge contraction, local to this call. */
    double coeff[4 * NSOURCE];
    for (int j = 0; j < NSOURCE; ++j) {
        coeff[4 * j] = a[4 * j];
        for (int c = 1; c < 4; ++c) coeff[4 * j + c] = -a[4 * j + c];
    }
    harmonic_weights(coeff, block, weights, 0);

    /* A single target cannot hold a padded batch of 144 modes alongside
     * its low coefficients. For m >= one batch, padding uses < 2*m slots. */
    _Static_assert(8 * QA16_DLP_LOW + 2 * QA16_DLP_MODES <= 8 * NCOEFF,
                   "SLPn translation workspace too small");
    double ztail[QA16_DLP_BATCH * QA16_DLP_MODES];
    double *z = m < QA16_DLP_BATCH ? ztail : work + 8 * QA16_DLP_LOW * m;
    for (int64_t j = 0; j < m; j += CHUNK) {
        const int count = m - j < CHUNK ? (int)(m - j) : CHUNK;
        displacement_harmonics(count, tx + 3 * j, hr, hi, ld, NTERMS - 1);
        pack_displacements(count, hr, hi, ld, z + QA16_DLP_MODES * j);
        translate_dlp_degrees(count, block, weights, hr, hi, ld, re, work + 8 * QA16_DLP_LOW * j, QA16_DLP_SPLIT);
    }
    const int status = qa16_arm_slpn_split_edge(m, tx, nbd, sxbd, dsxbd, edge_basis, work, z,
                                                block, weights, g1, g3, gas, f0);
    free(weights);
    return status;
}

/* The normal-density fit d needs the degree-zero row, hence imaginary
 * displacement harmonics through 16. The second fit g starts at degree one. */
int qa16_arm_slp_translate_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                                const double *dsxbd, const double *edge_basis, const double *edge_values,
                                const double *d, const double *g, double *g1, double *g3, double *gas,
                                double *work, double *f0)
{
    if (m <= 0) return 0;
    pthread_once(&tables_once, make_tables);
    degree_block block[NTERMS + 1];
    const int64_t weight_count = degree_layout(block, 0);
    const int ld = m < CHUNK ? ((int)m + 7) / 8 * 8 : CHUNK;
    const int scratch = (REAL_MODES + IMAG_MODES + 8 * QA16_DLP_LOW) * ld;
    double *weights_d = calloc((size_t)(2 * weight_count + scratch), sizeof(double));
    if (!weights_d) return 1;
    double *weights_g = weights_d + weight_count;
    double *hr = weights_g + weight_count, *hi = hr + REAL_MODES * ld, *re = hi + IMAG_MODES * ld;

    double coeff[4 * NSOURCE];
    for (int fit = 0; fit < 2; ++fit) {
        const double *a = fit == 0 ? d : g;
        for (int j = 0; j < NSOURCE; ++j) {
            coeff[4 * j] = a[4 * j];
            for (int c = 1; c < 4; ++c) coeff[4 * j + c] = -a[4 * j + c];
        }
        harmonic_weights(coeff, block, fit == 0 ? weights_d : weights_g, fit == 0);
    }

    /* Two low-degree expansions followed by the shared padded modes.
     * A partial first batch can exceed the caller's per-target storage. */
    _Static_assert(16 * QA16_DLP_LOW + 2 * QA16_DLP_MODES <= 8 * NCOEFF,
                   "SLP translation workspace too small");
    double *low_d = work, *low_g = low_d + 8 * QA16_DLP_LOW * m;
    double ztail[QA16_DLP_BATCH * QA16_DLP_MODES];
    double *z = m < QA16_DLP_BATCH ? ztail : low_g + 8 * QA16_DLP_LOW * m;
    for (int64_t j = 0; j < m; j += CHUNK) {
        const int count = m - j < CHUNK ? (int)(m - j) : CHUNK;
        displacement_harmonics(count, tx + 3 * j, hr, hi, ld, NTERMS);
        pack_displacements(count, hr, hi, ld, z + QA16_DLP_MODES * j);
        translation_product(4, count, block[0].real_terms, weights_d + block[0].real_offset,
                            hi, ld, re, 4 * QA16_DLP_LOW);
        translate_dlp_degrees(count, block, weights_d, hr, hi, ld, re, low_d + 8 * QA16_DLP_LOW * j, QA16_DLP_SPLIT);
        translate_dlp_degrees(count, block, weights_g, hr, hi, ld, re, low_g + 8 * QA16_DLP_LOW * j, QA16_DLP_SPLIT);
    }
    const int status = qa16_arm_slp_split_edge(m, tx, nbd, sxbd, dsxbd, edge_basis, edge_values,
                                               low_d, low_g, z, block, weights_d, weights_g, g1, g3, gas, f0);
    free(weights_d);
    return status;
}

/* Batched translation for m >= 1 targets whose coefficients passed the
 * Fortran range guard. a(4,136) as in the Fortran call; at(4,153,m) complex.
 * slp selects the SLP translation (with the degree-zero row) over the DLP.
 * gradient selects the DLP's with its target derivatives, at(4,153,0:3,m):
 * four columns of the same products for each target. */
void qa16_arm_translate(int64_t m, const double *tx, const double *a, double *at, int slp, int gradient)
{
    pthread_once(&tables_once, make_tables);
    slp = slp != 0 && !gradient;
    const int slots = gradient ? 4 : 1;
    degree_block block[NTERMS + 1];
    const int64_t weight_count = degree_layout(block, 1 - slp);
    const int neon = !slp && !gradient && !qa16_arm_sme_available();
    const int64_t columns = slots * m < CHUNK ? slots * m : CHUNK;
    const int64_t ld = neon ? (columns + 7) / 8 * 8 : columns;
    const int64_t scratch = neon ? 2 * ROWS * ld : 0;
    double *weights = calloc((size_t)(weight_count + (REAL_MODES + IMAG_MODES) * ld + 4 * NSOURCE + scratch),
                             sizeof(double));
    if (!weights) abort();
    double *hr = weights + weight_count, *hi = hr + REAL_MODES * ld, *coeff = hi + IMAG_MODES * ld;
    /* coeff = J*a with J = diag(1,-1,-1,-1). */
    for (int j = 0; j < NSOURCE; ++j) {
        coeff[4 * j] = a[4 * j];
        for (int c = 1; c < 4; ++c) coeff[4 * j + c] = -a[4 * j + c];
    }
    harmonic_weights(coeff, block, weights, slp);
    /* RRQ's DLP omits the degree-zero row. */
    if (!slp && !neon)
        for (int64_t t = 0; t < slots * m; ++t) memset(at + t * 2 * ROWS, 0, 8 * sizeof(double));
    for (int64_t t0 = 0; t0 < m; t0 += CHUNK / slots) {
        const int64_t count = m - t0 < CHUNK / slots ? m - t0 : CHUNK / slots;
        if (gradient) displacement_gradients(count, tx + 3 * t0, hr, hi, ld);
        else displacement_harmonics(count, tx + 3 * t0, hr, hi, ld, NTERMS - 1 + slp);
        if (neon) {
            translate_dlp_neon((int)count, block, weights, hr, hi, (int)ld, coeff + 4 * NSOURCE, at + t0 * 2 * ROWS);
            continue;
        }
        const uint64_t flags = qa16_arm_read_fpsr();
        translate_streaming(slots * count, block, weights, hr, hi, ld, at + slots * t0 * 2 * ROWS, 1 - slp);
        qa16_arm_write_fpsr(flags);
    }
    free(weights);
}

/* The sums of qa16_arm_omegasdlp for eight targets, one per lane: the
 * harmonics hcr/hci(mode,lane,set) and the moments mr/mi(component,row,lane,set)
 * with the factors and signs already on them. ZA vector group w holds column
 * 16b+w of block b, its four components in the group's vectors, and each term
 * adds its harmonics times the row's moments to its column. Output o sums the
 * pairs (harmonic set, moment set) (0,0), or with gradient (0,o+1) and (o+1,0)
 * for the target gradient's component o+1. */
SME_TARGET __arm_locally_streaming __arm_new("za")
static void omegasdlp_streaming(int64_t lanes, int gradient, int first_row, const double *hcr, const double *hci,
                                const double *mr, const double *mi, const double *scale, double *omega, int64_t m)
{
    const svbool_t pg = svwhilelt_b64((int64_t)0, lanes);
    for (int o = 0; o < (gradient ? 3 : 1); ++o) {
        double *out = omega + (int64_t)4 * NSOURCE * m * o;
        for (int b = 0; b < OMEGA_BLOCKS; ++b) {
            svzero_za();
            for (int j = 0; j < (gradient ? 2 : 1); ++j) {
                const int hs = gradient && j ? o + 1 : 0, ms = gradient && !j ? o + 1 : 0;
                const double *cr = hcr + (int64_t)hs * OMEGA_MODES * 8, *ci = hci + (int64_t)hs * OMEGA_MODES * 8;
                const double *ar = mr + (int64_t)ms * 4 * NCOEFF * 8, *ai = mi + (int64_t)ms * 4 * NCOEFF * 8;
                for (int r = omega_block_start[b]; r < omega_block_start[b + 1]; ++r) {
                    const int row = omega_runs[r].row;
                    if (row < first_row) continue;
                    const double *u = ar + 4 * 8 * row, *v = ai + 4 * 8 * row;
                    const svfloat64x4_t a_r = svcreate4_f64(svld1_f64(pg, u), svld1_f64(pg, u + 8),
                                                            svld1_f64(pg, u + 16), svld1_f64(pg, u + 24));
                    const svfloat64x4_t a_i = svcreate4_f64(svld1_f64(pg, v), svld1_f64(pg, v + 8),
                                                            svld1_f64(pg, v + 16), svld1_f64(pg, v + 24));
                    for (int e = omega_runs[r].start; e < omega_runs[r].stop; ++e) {
                        const uint32_t w = omega_block_terms[e].col;
                        const int64_t mode = 8 * (int64_t)omega_block_terms[e].mode;
                        svmla_single_za64_f64_vg1x4(w, a_r, svld1_f64(pg, ci + mode));
                        svmla_single_za64_f64_vg1x4(w, a_i, svld1_f64(pg, cr + mode));
                    }
                }
            }
            for (int w = 0; w < 16 && 16 * b + w < NSOURCE; ++w) {
                const int col = 16 * b + w;
                const svfloat64x4_t value = svread_za64_f64_vg1x4((uint32_t)w);
                svst1_f64(pg, out + m * col, svmul_n_f64_x(pg, svget4_f64(value, 0), scale[col]));
                svst1_f64(pg, out + m * (col + NSOURCE), svmul_n_f64_x(pg, svget4_f64(value, 1), scale[col]));
                svst1_f64(pg, out + m * (col + 2 * NSOURCE), svmul_n_f64_x(pg, svget4_f64(value, 2), scale[col]));
                svst1_f64(pg, out + m * (col + 3 * NSOURCE), svmul_n_f64_x(pg, svget4_f64(value, 3), scale[col]));
            }
        }
    }
}

/* ---- Reverse translation for the correction rows. ----
 * qa16_omegasdlp_r64 in local_expansion_translation.f90: each target's
 * moments of its translated coefficients taken back to the 4*136 fit
 * coefficients, omega(m,136,4), the transpose of the translation with every
 * target's own moments; with gradient, omega(m,136,4,3) for the target
 * gradient's three components from the four moment sets. Each factor splits
 * as row_factor*mode_factor*col_factor with the branch's signs: (-1)^k on the
 * first branch, and on the second the conjugate harmonic, (-1)^order for
 * negative orders and the minus of the Fortran sum. The mode factor and signs
 * go on the harmonics, the row factor and component sign on the moments and
 * the column factor on the result, so each row's terms are one flat list
 * (omega_terms) of column and harmonic. SME holds eight targets per vector
 * and the sums in ZA; NEON lanes hold two targets. */
void qa16_arm_omegasdlp(int64_t m, const double *tx, const double *moments, double *omega, int slp, int gradient)
{
    if (m <= 0) return;
    pthread_once(&tables_once, make_tables);
    slp = slp != 0 && !gradient;
    const int sets = gradient ? 4 : 1, first_degree = 1 - slp, top = gradient ? NTERMS - 1 : NTERMS - 1 + slp;
    static const double component_sign[4] = {1.0, -1.0, -1.0, -1.0};
    const int64_t hsize = (int64_t)OMEGA_MODES * 8, msize = (int64_t)4 * NCOEFF * 8;
    double *buffer = qa16_arm_sme_available()
                         ? calloc((size_t)(2 * sets * (hsize + msize) + 32 * (REAL_MODES + IMAG_MODES)), sizeof(double))
                         : NULL;
    if (buffer) {
        /* Eight targets per block: the harmonics of each set with the mode
         * factors and branch signs, and the moments of each set with the row
         * factors and component signs, then the sums on SME. */
        double *hcr = buffer, *hci = hcr + sets * hsize, *mr = hci + sets * hsize, *mi = mr + sets * msize;
        double *gr = mi + sets * msize, *gi = gr + 32 * REAL_MODES;
        for (int64_t t0 = 0; t0 < m; t0 += 8) {
            const int64_t count = m - t0 < 8 ? m - t0 : 8;
            const int64_t ld = gradient ? 32 : 8, stride = gradient ? 4 : 1;
            /* Lanes past the last target are never loaded; zero them so the
             * factors below raise no flags on stale values. */
            if (count < 8) memset(gr, 0, 32 * (REAL_MODES + IMAG_MODES) * sizeof(double));
            if (gradient)
                displacement_gradients(count, tx + 3 * t0, gr, gi, ld);
            else
                displacement_harmonics(count, tx + 3 * t0, gr, gi, ld, top);
            for (int d = 0; d <= top; ++d)
                for (int q = 0; q <= d; ++q) {
                    const double f = mode_factor[d][q], sign = q % 2 ? 1.0 : -1.0;
                    const int i1 = d * (d - 1) / 2 + q - 1, i2 = 2 * MODES1 + d * d + d;
                    const double *hre = gr + (int64_t)(d * (d + 1) / 2 + q) * ld, *him = gi + (int64_t)i1 * ld;
                    for (int s = 0; s < sets; ++s) {
                        double *cr = hcr + s * hsize, *ci = hci + s * hsize, re[8], im[8];
                        for (int t = 0; t < 8; ++t) {
                            re[t] = d < NTERMS ? f * hre[stride * t + s] : 0.0;
                            im[t] = q > 0 ? f * him[stride * t + s] : 0.0;
                        }
                        for (int t = 0; t < 8; ++t) {
                            /* Second branch, order q: -conj(H); order -q: -(-1)^q H. */
                            cr[8 * (i2 + q) + t] = -re[t];
                            ci[8 * (i2 + q) + t] = im[t];
                        }
                        if (q == 0) continue;
                        for (int t = 0; t < 8; ++t) {
                            cr[8 * i1 + t] = re[t];
                            ci[8 * i1 + t] = im[t];
                            cr[8 * (MODES1 + i1) + t] = -re[t];
                            ci[8 * (MODES1 + i1) + t] = -im[t];
                            cr[8 * (i2 - q) + t] = sign * re[t];
                            ci[8 * (i2 - q) + t] = sign * im[t];
                        }
                    }
                }
            static const double no_moments[2 * 4 * NCOEFF];
            for (int s = 0; s < sets; ++s) {
                double *ar = mr + s * msize, *ai = mi + s * msize;
                const double *u[8];
                for (int t = 0; t < 8; ++t) u[t] = t < count ? moments + 2 * 4 * NCOEFF * (s + sets * (t0 + t)) : no_moments;
                for (int l = first_degree; l <= NTERMS; ++l)
                    for (int k = -l; k <= 0; ++k)
                        for (int c = 0; c < 4; ++c) {
                            const int i = 4 * (l * (l + 1) / 2 + l + k) + c;
                            const double w = row_factor[slp][i / 4] * component_sign[c];
                            for (int t = 0; t < 8; ++t) ar[8 * i + t] = w * u[t][2 * i];
                            /* Physical order-zero edge moments are real. */
                            for (int t = 0; t < 8; ++t) ai[8 * i + t] = k ? w * u[t][2 * i + 1] : 0.0;
                        }
            }
            const uint64_t flags = qa16_arm_read_fpsr();
            omegasdlp_streaming(count, gradient, first_degree, hcr, hci, mr, mi, col_factor[slp], omega + t0, m);
            qa16_arm_write_fpsr(flags);
        }
        free(buffer);
        return;
    }
    /* Harmonics of degree d and order 0..d at d*(d+1)/2+order. An output's two
     * pairs are summed in one pass over the terms, so a column is loaded and
     * stored once for both. */
    double hr[2 * (NSOURCE + NTERMS + 1)], hi[2 * (NSOURCE + NTERMS + 1)], gr[8 * REAL_MODES], gi[8 * IMAG_MODES];
    float64x2_t hcr[2][2 * MODES1 + MODES2], hci[2][2 * MODES1 + MODES2];
    float64x2_t mr[2][NCOEFF][4], mi[2][NCOEFF][4], om[NSOURCE][4];
    const float64x2_t zero = vdupq_n_f64(0.0);
    for (int64_t t0 = 0; t0 < m; t0 += 2) {
        const int both = t0 + 1 < m, count = both ? 2 : 1;
        if (gradient) {
            memset(gr, 0, sizeof gr);
            memset(gi, 0, sizeof gi);
            displacement_gradients(count, tx + 3 * t0, gr, gi, 8);
        } else {
            memset(hr, 0, sizeof hr);
            memset(hi, 0, sizeof hi);
            displacement_harmonics(count, tx + 3 * t0, hr, hi, 2, top);
        }
        for (int o = 0; o < (gradient ? 3 : 1); ++o) {
            const int pair = gradient;
            for (int i = 0; i < NSOURCE; ++i)
                for (int c = 0; c < 4; ++c) om[i][c] = zero;
            for (int j = 0; j <= pair; ++j) {
                const int hs = gradient && j ? o + 1 : 0, ms = gradient && !j ? o + 1 : 0;
                float64x2_t *cr = hcr[j], *ci = hci[j];
                for (int d = 0; d <= top; ++d)
                    for (int q = 0; q <= d; ++q) {
                        float64x2_t re = zero, im = zero;
                        if (gradient) {
                            const int64_t ir = (int64_t)(d * (d + 1) / 2 + q) * 8 + hs;
                            const int64_t ii = (int64_t)(d * (d - 1) / 2 + q - 1) * 8 + hs;
                            re = (float64x2_t){gr[ir], gr[ir + 4]};
                            if (q > 0) im = (float64x2_t){gi[ii], gi[ii + 4]};
                        } else {
                            if (d < NTERMS) re = vld1q_f64(hr + 2 * (d * (d + 1) / 2 + q));
                            if (q > 0) im = vld1q_f64(hi + 2 * (d * (d - 1) / 2 + q - 1));
                        }
                        const double f = mode_factor[d][q];
                        re = vmulq_n_f64(re, f);
                        im = vmulq_n_f64(im, f);
                        if (q > 0) {
                            const int i = d * (d - 1) / 2 + q - 1;
                            cr[i] = re;
                            ci[i] = im;
                            cr[MODES1 + i] = vnegq_f64(re);
                            ci[MODES1 + i] = vnegq_f64(im);
                        }
                        /* Second branch, order q: -conj(H); order -q: -(-1)^q H. */
                        float64x2_t *br = cr + 2 * MODES1 + d * d + d, *bi = ci + 2 * MODES1 + d * d + d;
                        br[q] = vnegq_f64(re);
                        bi[q] = im;
                        if (q > 0) {
                            const double g = q % 2 ? 1.0 : -1.0;
                            br[-q] = vmulq_n_f64(re, g);
                            bi[-q] = vmulq_n_f64(im, g);
                        }
                    }
                for (int l = first_degree; l <= NTERMS; ++l)
                    for (int k = -l; k <= 0; ++k) {
                        const int row = l * (l + 1) / 2 + l + k;
                        const double scale = row_factor[slp][row];
                        for (int c = 0; c < 4; ++c) {
                            const double *u = moments + 2 * (c + 4 * (row + NCOEFF * (ms + sets * t0)));
                            const double *v = both ? u + 2 * 4 * NCOEFF * sets : u;
                            const double w = scale * component_sign[c];
                            mr[j][row][c] = vmulq_n_f64((float64x2_t){u[0], both ? v[0] : 0.0}, w);
                            /* Physical order-zero edge moments are real. */
                            mi[j][row][c] = k ? vmulq_n_f64((float64x2_t){u[1], both ? v[1] : 0.0}, w) : zero;
                        }
                    }
            }
            for (int row = 1 - slp; row < NCOEFF; ++row) {
                const float64x2_t a_r0 = mr[0][row][0], a_r1 = mr[0][row][1], a_r2 = mr[0][row][2], a_r3 = mr[0][row][3];
                const float64x2_t a_i0 = mi[0][row][0], a_i1 = mi[0][row][1], a_i2 = mi[0][row][2], a_i3 = mi[0][row][3];
                if (!pair) {
                    for (int e = omega_row_start[row]; e < omega_row_start[row + 1]; ++e) {
                        float64x2_t *op = om[omega_terms[e].col];
                        const float64x2_t vr = hcr[0][omega_terms[e].mode], vi = hci[0][omega_terms[e].mode];
                        op[0] = vfmaq_f64(vfmaq_f64(op[0], vi, a_r0), vr, a_i0);
                        op[1] = vfmaq_f64(vfmaq_f64(op[1], vi, a_r1), vr, a_i1);
                        op[2] = vfmaq_f64(vfmaq_f64(op[2], vi, a_r2), vr, a_i2);
                        op[3] = vfmaq_f64(vfmaq_f64(op[3], vi, a_r3), vr, a_i3);
                    }
                    continue;
                }
                const float64x2_t b_r0 = mr[1][row][0], b_r1 = mr[1][row][1], b_r2 = mr[1][row][2], b_r3 = mr[1][row][3];
                const float64x2_t b_i0 = mi[1][row][0], b_i1 = mi[1][row][1], b_i2 = mi[1][row][2], b_i3 = mi[1][row][3];
                for (int e = omega_row_start[row]; e < omega_row_start[row + 1]; ++e) {
                    float64x2_t *op = om[omega_terms[e].col];
                    const int mode = omega_terms[e].mode;
                    const float64x2_t vr = hcr[0][mode], vi = hci[0][mode], wr = hcr[1][mode], wi = hci[1][mode];
                    op[0] = vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(op[0], vi, a_r0), vr, a_i0), wi, b_r0), wr, b_i0);
                    op[1] = vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(op[1], vi, a_r1), vr, a_i1), wi, b_r1), wr, b_i1);
                    op[2] = vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(op[2], vi, a_r2), vr, a_i2), wi, b_r2), wr, b_i2);
                    op[3] = vfmaq_f64(vfmaq_f64(vfmaq_f64(vfmaq_f64(op[3], vi, a_r3), vr, a_i3), wi, b_r3), wr, b_i3);
                }
            }
            for (int c = 0; c < 4; ++c)
                for (int i = 0; i < NSOURCE; ++i) {
                    const float64x2_t value = vmulq_n_f64(om[i][c], col_factor[slp][i]);
                    double *dst = omega + t0 + m * (i + (int64_t)NSOURCE * (c + 4 * o));
                    dst[0] = vgetq_lane_f64(value, 0);
                    if (both) dst[1] = vgetq_lane_f64(value, 1);
                }
        }
    }
}

/* ---- Scalar DLP on NEON, transposed edge moments and backward LocLoc. ----
 * Both branches of omega_terms acting on the same row and column multiply
 * the same moment. Sum their signed harmonics once per target and reuse the
 * result across degrees and all four components. At order 16 the 7,244 DLP
 * terms give 5,900 updates with 308 distinct pairs of displacement modes. */
enum { DLP_PAIRS = 308 };
typedef struct { uint16_t first, second; } mode_pair;
typedef struct { uint16_t col, mode; } dlp_term;
typedef struct { int start, real_only, imag_only, end; } dlp_range;
typedef struct { float64x2_t re, im; } dlp_mode;

static mode_pair dlp_pairs[DLP_PAIRS];
static dlp_term dlp_terms[OMEGA_TERMS];
static dlp_range dlp_rows[NCOEFF];
static derivative_table dlp_derivatives;
static pthread_once_t dlp_once = PTHREAD_ONCE_INIT;

static void make_dlp_tables(void)
{
    pthread_once(&tables_once, make_tables);
    derivative_constants(&dlp_derivatives);
    int terms = 0, pairs = 0;
    for (int l = 1; l <= NTERMS; ++l)
        for (int r = 0; r <= l; ++r) {
            const int row = l * (l + 1) / 2 + l - r;
            int mode[NSOURCE];
            for (int col = 0; col < NSOURCE; ++col) mode[col] = -1;
            for (int t = omega_row_start[row]; t < omega_row_start[row + 1]; ++t) {
                const int col = omega_terms[t].col, h = omega_terms[t].mode;
                if (mode[col] < 0) {
                    mode[col] = h;
                    continue;
                }
                int i = 0;
                while (i < pairs && (dlp_pairs[i].first != mode[col] || dlp_pairs[i].second != h)) ++i;
                if (i == pairs) {
                    assert(pairs < DLP_PAIRS);
                    dlp_pairs[pairs++] = (mode_pair){mode[col], h};
                }
                mode[col] = OMEGA_MODES + i;
            }

            /* Im(H*M) needs only Re(M) when r=0, and only Im(M) when the
             * sole displacement has order p-r=0. Keep the three loops separate. */
            dlp_range *range = &dlp_rows[row];
            range->start = terms;
            for (int part = 0; part < 3; ++part) {
                for (int n = l; n <= NTERMS; ++n)
                    for (int p = 1; p <= n; ++p) {
                        const int col = n * (n - 1) / 2 + p - 1, h = mode[col];
                        if (h < 0) continue;
                        const int kind = r == 0 ? 1 : (p == r && h < OMEGA_MODES ? 2 : 0);
                        if (kind == part) dlp_terms[terms++] = (dlp_term){col, h};
                    }
                if (part == 0) range->real_only = terms;
                if (part == 1) range->imag_only = terms;
            }
            range->end = terms;
        }
    assert(pairs == DLP_PAIRS && terms == 5900);
}

/* Same signed displacement modes as qa16_arm_omegasdlp, followed by the
 * distinct sums used when both p+r and p-r are admissible. */
static inline __attribute__((always_inline))
void pack_dlp_modes(const double *hr, const double *hi, int stride, dlp_mode *h)
{
    /* The two targets are adjacent for scalar harmonics. Differentiated
     * harmonics store the value and three derivatives for each target. */
    for (int d = 0; d < NTERMS; ++d)
        for (int q = 0; q <= d; ++q) {
            const double scale = mode_factor[d][q];
            const double *r = hr + 2 * stride * (d * (d + 1) / 2 + q);
            const float64x2_t re = vmulq_n_f64((float64x2_t){r[0], r[stride]}, scale);
            float64x2_t im = vdupq_n_f64(0.0);
            const int b = 2 * MODES1 + d * d + d;
            if (q > 0) {
                const int i = d * (d - 1) / 2 + q - 1;
                const double *v = hi + 2 * stride * i;
                im = vmulq_n_f64((float64x2_t){v[0], v[stride]}, scale);
                h[i] = (dlp_mode){re, im};
                h[MODES1 + i] = (dlp_mode){-re, -im};
                h[b - q] = q % 2 ? h[i] : h[MODES1 + i];
            }
            h[b + q] = (dlp_mode){-re, im};
        }
    for (int i = 0; i < DLP_PAIRS; ++i) {
        const dlp_mode a = h[dlp_pairs[i].first], b = h[dlp_pairs[i].second];
        h[OMEGA_MODES + i] = (dlp_mode){a.re + b.re, a.im + b.im};
    }
}

static inline void dlp_displacements(int count, const double *tx, dlp_mode *h)
{
    double hr[2 * REAL_MODES] = {0}, hi[2 * IMAG_MODES] = {0};
    displacement_harmonics(count, tx, hr, hi, 2, NTERMS - 1);
    pack_dlp_modes(hr, hi, 1, h);
}

/* W_c = T^T I_c + (dT/dx_c)^T I_0. Both terms use the same paired DLP
 * columns. Keep the value modes across axes and load each moment row
 * directly into NEON registers for the two targets. */
void qa16_arm_dlpn_backward(int64_t m, const double *tx, const double *restrict moments, double *restrict rows)
{
    pthread_once(&dlp_once, make_dlp_tables);
    for (int64_t j = 0; j < m; j += 2) {
        const int both = j + 1 < m;
        double gr[8 * REAL_MODES], gi[8 * IMAG_MODES];
        if (!both) {
            memset(gr, 0, sizeof gr);
            memset(gi, 0, sizeof gi);
        }
        displacement_gradients(1 + both, tx + 3 * j, gr, gi, 8);
        dlp_mode h[OMEGA_MODES + DLP_PAIRS], dh[OMEGA_MODES + DLP_PAIRS];
        pack_dlp_modes(gr, gi, 4, h);
        for (int axis = 0; axis < 3; ++axis) {
            pack_dlp_modes(gr + axis + 1, gi + axis + 1, 4, dh);
            float64x2_t om[NSOURCE][4] = {0};
            for (int row = 1; row < NCOEFF; ++row) {
                /* Each target has four sets of complex quaternion moments,
                 * with the undifferentiated set first. */
                const double *a = moments + 8 * (row + NCOEFF * (4 * j));
                const double *b = both ? a + 8 * NCOEFF * 4 : a;
                const double *u = a + 8 * NCOEFF * (axis + 1), *v = b + 8 * NCOEFF * (axis + 1);
                float64x2_t rc[4], ic[4], r0[4], i0[4];
                for (int c = 0; c < 4; ++c) {
                    const double scale = c ? -row_factor[0][row] : row_factor[0][row];
                    const float64x2_t x = vld1q_f64(u + 2 * c), y = vld1q_f64(v + 2 * c);
                    const float64x2_t z = vld1q_f64(a + 2 * c), w = vld1q_f64(b + 2 * c);
                    rc[c] = vmulq_n_f64(vzip1q_f64(x, y), scale);
                    ic[c] = vmulq_n_f64(vzip2q_f64(x, y), scale);
                    r0[c] = vmulq_n_f64(vzip1q_f64(z, w), scale);
                    i0[c] = vmulq_n_f64(vzip2q_f64(z, w), scale);
                }
                const dlp_range range = dlp_rows[row];
                for (int e = range.start; e < range.real_only; ++e) {
                    const dlp_term t = dlp_terms[e];
                    const dlp_mode x = h[t.mode], y = dh[t.mode];
                    float64x2_t *out = om[t.col];
                    #pragma clang loop unroll(full)
                    for (int c = 0; c < 4; ++c) {
                        const float64x2_t value = vfmaq_f64(vfmaq_f64(out[c], x.im, rc[c]), x.re, ic[c]);
                        out[c] = vfmaq_f64(vfmaq_f64(value, y.im, r0[c]), y.re, i0[c]);
                    }
                }
                for (int e = range.real_only; e < range.imag_only; ++e) {
                    const dlp_term t = dlp_terms[e];
                    float64x2_t *out = om[t.col];
                    for (int c = 0; c < 4; ++c)
                        out[c] = vfmaq_f64(vfmaq_f64(out[c], h[t.mode].im, rc[c]), dh[t.mode].im, r0[c]);
                }
                for (int e = range.imag_only; e < range.end; ++e) {
                    const dlp_term t = dlp_terms[e];
                    float64x2_t *out = om[t.col];
                    for (int c = 0; c < 4; ++c)
                        out[c] = vfmaq_f64(vfmaq_f64(out[c], h[t.mode].re, ic[c]), dh[t.mode].re, i0[c]);
                }
            }
            for (int c = 0; c < 4; ++c)
                for (int k = 0; k < NSOURCE; ++k) {
                    double *dst = rows + j + m * (k + NSOURCE * (c + 4 * axis));
                    const float64x2_t value = vmulq_n_f64(om[k][c], col_factor[0][k]);
                    if (both) vst1q_f64(dst, value);
                    else vst1q_lane_f64(dst, value, 0);
                }
        }
    }
}

/* Two targets per vector. Consume one complex quaternion per target while
 * the derivative stencil is live, with the same component signs as LocLoc. */
static inline __attribute__((always_inline))
void accumulate_dlp_row(int row, const double *a, const double *b, const dlp_mode *restrict h,
                        float64x2_t (*restrict om)[4])
{
    const double scale = row_factor[0][row];
    float64x2_t re[4], im[4];
    for (int c = 0; c < 4; ++c) {
        const float64x2_t u = vld1q_f64(a + 2 * c), v = vld1q_f64(b + 2 * c);
        re[c] = vmulq_n_f64(vzip1q_f64(u, v), c ? -scale : scale);
        im[c] = vmulq_n_f64(vzip2q_f64(u, v), c ? -scale : scale);
    }
    const dlp_range range = dlp_rows[row];
    for (int i = range.start; i < range.real_only; ++i) {
        const dlp_term t = dlp_terms[i];
        const dlp_mode z = h[t.mode];
        float64x2_t *out = om[t.col];
        for (int c = 0; c < 4; ++c) out[c] = vfmaq_f64(vfmaq_f64(out[c], z.im, re[c]), z.re, im[c]);
    }
    for (int i = range.real_only; i < range.imag_only; ++i) {
        const dlp_term t = dlp_terms[i];
        float64x2_t *out = om[t.col];
        for (int c = 0; c < 4; ++c) out[c] = vfmaq_f64(out[c], h[t.mode].im, re[c]);
    }
    for (int i = range.imag_only; i < range.end; ++i) {
        const dlp_term t = dlp_terms[i];
        float64x2_t *out = om[t.col];
        for (int c = 0; c < 4; ++c) out[c] = vfmaq_f64(out[c], h[t.mode].re, im[c]);
    }
}

/* ---- DLPnn backward LocLoc on NEON. ----
 * After lowering the degree, the Cartesian derivative stencils act on the
 * output order p. Keep both parts of the complex sum, including p=0, until
 * all six Hessian entries have used it. Each vector holds two targets. */
enum { DLPNN_MODES = OMEGA_MODES + DLP_PAIRS };
typedef struct { float64x2_t ri, ii, rr, ir; } dlpnn_mode;
typedef struct { float64x2_t re[4], im[4]; } dlpnn_sum;

static dlp_term dlpnn_terms[2][OMEGA_TERMS];
static int dlpnn_start[2][NSOURCE + 1];
static pthread_once_t dlpnn_once = PTHREAD_ONCE_INIT;

static inline int dlpnn_index(int n, int p)
{
    return n * (n + 1) / 2 + p;
}

static void make_dlpnn_tables(void)
{
    pthread_once(&dlp_once, make_dlp_tables);
    for (int order = 1; order <= 2; ++order) {
        const int degree = NTERMS - order;
        const int cols = degree * (degree + 1) / 2;
        dlp_term *terms = dlpnn_terms[order - 1];
        int *start = dlpnn_start[order - 1];
        int count = 0;
        for (int l = 1; l <= degree; ++l)
            for (int r = l; r >= 0; --r) {
                const int row = dlpnn_index(l, l - r);
                start[row] = count;
                /* The two branches coincide at p=0. Pack their sum separately. */
                for (int n = l + r; n <= degree; ++n) {
                    assert(count < OMEGA_TERMS);
                    terms[count++] = (dlp_term){dlpnn_index(n, 0), DLPNN_MODES + dlpnn_index(n - l, r)};
                }
                /* Preserve the DLP row order, inserting one extra column per degree. */
                const dlp_range range = dlp_rows[row];
                for (int i = range.start; i < range.end; ++i) {
                    const dlp_term t = dlp_terms[i];
                    if (t.col >= cols) continue;
                    int n = 1;
                    while (t.col >= n * (n + 1) / 2) ++n;
                    assert(count < OMEGA_TERMS);
                    terms[count++] = (dlp_term){t.col + n + 1, t.mode};
                }
            }
        start[dlpnn_index(degree + 1, 0)] = count;
    }
}

/* The packed harmonic already contains d!. Restoring the differentiated
 * degree contributes (d+1) or (d+1)(d+2). The first letter of each weight
 * selects the moment part and the second selects the accumulated part. */
static void dlpnn_weight_modes(const dlp_mode *h, int order, dlpnn_mode *modes)
{
    const float64x2_t zero = {0, 0};
    for (int d = 0; d < NTERMS - order; ++d) {
        const double w = (d + 1.0) * (order == 1 ? 1.0 : d + 2.0);
        const int base = 2 * MODES1 + d * (d + 1);
        const int p0 = DLPNN_MODES + dlpnn_index(d, 0);
        modes[p0] = (dlpnn_mode){zero, zero, -w * h[base].re, zero};
        for (int q = 1; q <= d; ++q) {
            const int i = d * (d - 1) / 2 + q - 1;
            const dlp_mode z = h[i + (q % 2 ? MODES1 : 0)];
            modes[p0 + q] = (dlpnn_mode){zero, zero, (2 * w) * z.re, (-2 * w) * z.im};
            for (int j = i; j <= i + MODES1; j += MODES1) {
                const float64x2_t re = w * h[j].re, im = w * h[j].im;
                modes[j] = (dlpnn_mode){im, re, re, -im};
            }
        }
        for (int j = base - d; j <= base + d; ++j) {
            const float64x2_t re = w * h[j].re, im = w * h[j].im;
            modes[j] = (dlpnn_mode){im, re, -re, im};
        }
    }
    for (int i = 0; i < DLP_PAIRS; ++i) {
        const dlpnn_mode a = modes[dlp_pairs[i].first], b = modes[dlp_pairs[i].second];
        modes[OMEGA_MODES + i] = (dlpnn_mode){a.ri + b.ri, a.ii + b.ii, a.rr + b.rr, a.ir + b.ir};
    }
}

static void dlpnn_translate(const double *a, const double *b, const dlpnn_mode *restrict modes,
                            int order, dlpnn_sum *restrict sums)
{
    const dlp_term *terms = dlpnn_terms[order - 1];
    const int *start = dlpnn_start[order - 1];
    memset(sums, 0, NSOURCE * sizeof(*sums));
    for (int row = 1; row < dlpnn_index(NTERMS - order + 1, 0); ++row) {
        float64x2_t re[4], im[4];
        for (int c = 0; c < 4; ++c) {
            const double scale = c ? -row_factor[0][row] : row_factor[0][row];
            const float64x2_t u = vld1q_f64(a + 8 * row + 2 * c), v = vld1q_f64(b + 8 * row + 2 * c);
            re[c] = vmulq_n_f64(vzip1q_f64(u, v), scale);
            im[c] = vmulq_n_f64(vzip2q_f64(u, v), scale);
        }
        for (int i = start[row]; i < start[row + 1]; ++i) {
            const dlp_term t = terms[i];
            const dlpnn_mode z = modes[t.mode];
            dlpnn_sum *out = sums + t.col;
            #pragma clang loop unroll(full)
            for (int c = 0; c < 4; ++c) {
                out->im[c] = vfmaq_f64(vfmaq_f64(out->im[c], z.ri, re[c]), z.ii, im[c]);
                out->re[c] = vfmaq_f64(vfmaq_f64(out->re[c], z.rr, re[c]), z.ir, im[c]);
            }
        }
    }
}

/* The p-2 stencil reaches order -1 at p=1. In this signed basis its
 * real part changes sign and its imaginary part is even. */
static inline __attribute__((always_inline))
float64x2_t dlpnn_part(const dlpnn_sum *sums, int n, int p, int c, int real_part)
{
    if (n < 1 || abs(p) > n) return vdupq_n_f64(0.0);
    const dlpnn_sum *s = sums + dlpnn_index(n, abs(p));
    if (!real_part) return s->im[c];
    return p < 0 ? -s->re[c] : s->re[c];
}

static inline __attribute__((always_inline))
float64x2_t dlpnn_first(const dlpnn_sum *s, int n, int p, int c, int axis)
{
    if (axis == 0) return -dlpnn_part(s, n, p, c, 0);
    if (axis == 1) return 0.5 * (dlpnn_part(s, n, p - 1, c, 0) - dlpnn_part(s, n, p + 1, c, 0));
    return 0.5 * (dlpnn_part(s, n, p - 1, c, 1) + dlpnn_part(s, n, p + 1, c, 1));
}

static inline __attribute__((always_inline))
float64x2_t dlpnn_second(const dlpnn_sum *s, int n, int p, int c, int l)
{
    /* xx, xy, xz, yy, yz, zz */
    if (l < 3) return -dlpnn_first(s, n, p, c, l);
    if (l == 4) return 0.25 * (dlpnn_part(s, n, p - 2, c, 1) - dlpnn_part(s, n, p + 2, c, 1));
    const float64x2_t ends = dlpnn_part(s, n, p - 2, c, 0) + dlpnn_part(s, n, p + 2, c, 0);
    return (l == 3 ? 0.25 : -0.25) * ends - 0.5 * dlpnn_part(s, n, p, c, 0);
}

/* W_uv = T^T I_uv + T_u^T I_v + T_v^T I_u + T_uv^T I_0.
 * Translate each I_u once through degree 15 and I_0 once through degree 14.
 * Only T^T I_uv requires a separate translation for each Hessian entry. */
void qa16_arm_dlpnn_backward_grad(int64_t m, const double *tx, const double *restrict moments,
                                  double *restrict rows, double *restrict gradient)
{
    enum { SLOT = 8 * NCOEFF, TARGET = 10 * SLOT };
    static const int axes[6][2] = {{0,0}, {0,1}, {0,2}, {1,1}, {1,2}, {2,2}};
    pthread_once(&dlpnn_once, make_dlpnn_tables);
    for (int64_t j = 0; j < m; j += 2) {
        const int both = j + 1 < m;
        const double *a = moments + TARGET * j, *b = a + TARGET * both;
        dlp_mode h[DLPNN_MODES];
        dlpnn_mode modes[DLPNN_MODES + NSOURCE] = {0};
        dlpnn_sum grad[3][NSOURCE], hess[NSOURCE];
        dlp_displacements(1 + both, tx + 3 * j, h);
        dlpnn_weight_modes(h, 1, modes);
        for (int axis = 0; axis < 3; ++axis) {
            const int offset = (axis + 1) * SLOT;
            dlpnn_translate(a + offset, b + offset, modes, 1, grad[axis]);
        }
        if (gradient) {
            /* W_u = T^T I_u + T_u^T I_0. All axes share the lowered I_0 translation. */
            dlpnn_translate(a, b, modes, 1, hess);
            for (int axis = 0; axis < 3; ++axis) {
                float64x2_t om[NSOURCE][4] = {0};
                for (int row = 1; row < NCOEFF; ++row) {
                    const int r = 8 * row + (axis + 1) * SLOT;
                    accumulate_dlp_row(row, a + r, b + r, h, om);
                }
                for (int n = 1; n <= NTERMS; ++n)
                    for (int p = 1; p <= n; ++p) {
                        const int k = n * (n - 1) / 2 + p - 1;
                        for (int c = 0; c < 4; ++c) {
                            const float64x2_t sum = om[k][c] + dlpnn_first(hess, n - 1, p, c, axis);
                            const float64x2_t value = vmulq_n_f64(sum, col_factor[0][k]);
                            double *dst = gradient + j + m * (k + NSOURCE * (c + 4 * axis));
                            if (both) vst1q_f64(dst, value);
                            else vst1q_lane_f64(dst, value, 0);
                        }
                    }
            }
        }
        dlpnn_weight_modes(h, 2, modes);
        dlpnn_translate(a, b, modes, 2, hess);
        for (int l = 0; l < 6; ++l) {
            const int u = axes[l][0], v = axes[l][1];
            float64x2_t om[NSOURCE][4] = {0};
            for (int row = 1; row < NCOEFF; ++row) {
                const int r = 8 * row + (4 + l) * SLOT;
                accumulate_dlp_row(row, a + r, b + r, h, om);
            }
            for (int n = 1; n <= NTERMS; ++n)
                for (int p = 1; p <= n; ++p) {
                    const int k = n * (n - 1) / 2 + p - 1;
                    for (int c = 0; c < 4; ++c) {
                        const float64x2_t cross = dlpnn_first(grad[v], n - 1, p, c, u)
                                                + dlpnn_first(grad[u], n - 1, p, c, v);
                        const float64x2_t sum = om[k][c] + cross + dlpnn_second(hess, n - 2, p, c, l);
                        const float64x2_t value = vmulq_n_f64(sum, col_factor[0][k]);
                        double *dst = rows + j + m * (k + NSOURCE * (c + 4 * l));
                        if (both) vst1q_f64(dst, value);
                        else vst1q_lane_f64(dst, value, 0);
                    }
                }
        }
    }
}

void qa16_arm_dlpnn_backward(int64_t m, const double *tx, const double *moments, double *rows)
{
    qa16_arm_dlpnn_backward_grad(m, tx, moments, rows, NULL);
}

/* ---- Stokes DLP traction, forward LocLoc. ----
 * Freeze the scalar density eta.F - xi.F at each target before differentiating.
 * The three passes share a sparse traversal and the paired displacement modes. */
static uint8_t sto_degree[DLPNN_MODES];
static pthread_once_t sto_degree_once = PTHREAD_ONCE_INIT;

static void make_sto_degrees(void)
{
    pthread_once(&dlp_once, make_dlp_tables);
    for (int d = 0; d < NTERMS; ++d) {
        for (int q = 1; q <= d; ++q) {
            const int i = d * (d - 1) / 2 + q - 1;
            sto_degree[i] = sto_degree[MODES1 + i] = d;
        }
        for (int i = d * d; i < (d + 1) * (d + 1); ++i) sto_degree[2 * MODES1 + i] = d;
    }
    for (int i = 0; i < DLP_PAIRS; ++i) sto_degree[OMEGA_MODES + i] = sto_degree[dlp_pairs[i].first];
}

/* Specialize the pass count and skip the zero half of each one-sided mode. */
static inline __attribute__((always_inline))
void sto_frozen_terms(int first, int end, int passes, int real_part, int imag_part,
                      const float64x2_t a[][4], const dlp_mode modes[][3], dlpnn_sum sum[3])
{
    #pragma clang loop unroll(disable)
    for (int t = first; t < end; ++t) {
        const dlp_term term = dlp_terms[t];
        const dlp_mode *v = modes[term.mode];
        #pragma clang loop unroll(full)
        for (int pass = 0; pass < passes; ++pass) {
            #pragma clang loop unroll(full)
            for (int c = 0; c < 4; ++c) {
                if (real_part) sum[pass].re[c] = vfmaq_f64(sum[pass].re[c], a[term.col][c], v[pass].im);
                if (imag_part) sum[pass].im[c] = vfmaq_f64(sum[pass].im[c], a[term.col][c], v[pass].re);
            }
        }
    }
}

static inline __attribute__((always_inline))
void sto_frozen_row(dlp_range range, int passes, const float64x2_t a[][4],
                    const dlp_mode modes[][3], dlpnn_sum sum[3])
{
    sto_frozen_terms(range.start, range.real_only, passes, 1, 1, a, modes, sum);
    sto_frozen_terms(range.real_only, range.imag_only, passes, 1, 0, a, modes, sum);
    sto_frozen_terms(range.imag_only, range.end, passes, 0, 1, a, modes, sum);
}

void qa16_arm_sto_dlpn_frozen(int count, const double *tx, const double *fit, double *at)
{
    enum { WIDTH = 8 * NCOEFF };
    pthread_once(&sto_degree_once, make_sto_degrees);
    for (int j = 0; j < count; j += 2) {
        const int both = j + 1 < count;
        float64x2_t a[NSOURCE][4], x[3];
        for (int i = 0; i < 3; ++i) x[i] = (float64x2_t){tx[3*j+i], tx[3*(j+both)+i]};
        for (int k = 0; k < NSOURCE; ++k)
            for (int c = 0; c < 4; ++c) {
                const double *q = fit + 5 * (NSOURCE * c + k);
                float64x2_t u = vdupq_n_f64(q[3]);
                for (int i = 0; i < 3; ++i) u = vfmsq_n_f64(u, x[i], q[i]);
                a[k][c] = vmulq_n_f64(u, c ? -col_factor[0][k] : col_factor[0][k]);
            }

        dlp_mode h[DLPNN_MODES] = {0}, modes[DLPNN_MODES][3];
        dlp_displacements(1 + both, tx + 3*j, h);
        for (int i = 0; i < DLPNN_MODES; ++i) {
            modes[i][0] = h[i];
            for (int pass = 1; pass < 3; ++pass) {
                const double scale = sto_degree[i] + pass;
                modes[i][pass].re = vmulq_n_f64(modes[i][pass-1].re, scale);
                modes[i][pass].im = vmulq_n_f64(modes[i][pass-1].im, scale);
            }
        }
        for (int row = 1; row < NCOEFF; ++row) {
            dlpnn_sum sum[3] = {0};
            const dlp_range range = dlp_rows[row];
            /* The first and second derivative passes start at degrees 2 and 3. */
            if (row < 3) sto_frozen_row(range, 1, a, modes, sum);
            else if (row < 6) sto_frozen_row(range, 2, a, modes, sum);
            else sto_frozen_row(range, 3, a, modes, sum);
            for (int pass = 0; pass < 3; ++pass)
                for (int c = 0; c < 4; ++c) {
                    double *dst = at + WIDTH * (count * pass + j) + 8 * row + 2 * c;
                    const float64x2_t re = vmulq_n_f64(sum[pass].re[c], row_factor[0][row]);
                    const float64x2_t im = range.imag_only > range.real_only ? vdupq_n_f64(0.0)
                                          : vmulq_n_f64(sum[pass].im[c], row_factor[0][row]);
                    vst1q_f64(dst, vzip1q_f64(re, im));
                    if (both) vst1q_f64(dst + WIDTH, vzip2q_f64(re, im));
                }
        }
    }
}

/* One scalar trace component or the tangential quaternion. Translate degrees
 * 1:4 explicitly. Higher degrees use a single map per fit for the whole leaf. */
double *qa16_arm_sto_dlpn_gradient(int64_t m, const double *tx, const double *fit, int rhs,
                                  int64_t pitch, degree_block *block, double **low, double **z)
{
    enum { LOW = 8 * QA16_DLP_LOW, MODES = QA16_DLP_MODES };
    pthread_once(&tables_once, make_tables);
    const int64_t weight_count = degree_layout(block, 1);
    const int ld = pitch < CHUNK ? (int)pitch : CHUNK;
    const size_t fixed = weight_count + (REAL_MODES + IMAG_MODES + LOW) * ld;
    if ((uint64_t)pitch > (SIZE_MAX / sizeof(double) - fixed) / (2 * (LOW + MODES))) return NULL;
    double *weights = calloc(fixed + 2 * pitch * (LOW + MODES), sizeof(double));
    if (!weights) return NULL;
    double *hr = weights + weight_count, *hi = hr + REAL_MODES * ld, *re = hi + IMAG_MODES * ld;
    *low = weights + fixed;
    *z = *low + 2 * pitch * LOW;

    double coeff[4 * NSOURCE];
    for (int k = 0; k < NSOURCE; ++k)
        for (int c = 0; c < 4; ++c) {
            const double v = fit[rhs + 5 * (k + NSOURCE * c)];
            coeff[4*k+c] = c ? -v : v;
        }
    harmonic_weights(coeff, block, weights, 0);
    for (int64_t j = 0; j < m; j += CHUNK) {
        const int count = m - j < CHUNK ? (int)(m - j) : CHUNK;
        displacement_harmonics(count, tx + 3*j, hr, hi, ld, NTERMS - 1);
        for (int pass = 0; pass < 2; ++pass) {
            if (pass) {
                for (int d = 0; d < NTERMS; ++d) {
                    double *r = hr + ld * d * (d + 1) / 2, *i = hi + ld * d * (d - 1) / 2;
                    for (int k = 0; k < (d + 1) * ld; k += 2)
                        vst1q_f64(r + k, vmulq_n_f64(vld1q_f64(r + k), d + 1));
                    for (int k = 0; k < d * ld; k += 2)
                        vst1q_f64(i + k, vmulq_n_f64(vld1q_f64(i + k), d + 1));
                }
            }
            const int64_t offset = pass * pitch + j;
            pack_displacements(count, hr, hi, ld, *z + offset * MODES);
            translate_dlp_degrees(count, block, weights, hr, hi, ld, re, *low + offset * LOW, QA16_DLP_SPLIT);
        }
    }
    return weights;
}

/* ---- Stokes DLP traction, backward LocLoc. ----
 * Group the existing sparse translation by output column. A pair of
 * adjacent columns can load the same row of three moment sets just once. */
typedef struct { uint16_t row, mode; } sto_term;
typedef struct { uint16_t row, left, right; } sto_pair;
typedef struct {
    int start[NSOURCE + 1], pair_start[NSOURCE / 2 + 1];
    sto_term terms[OMEGA_TERMS];
    sto_pair pairs[OMEGA_TERMS];
} sto_columns;
typedef struct { uint8_t first[3], second[5]; double sign; } sto_stencil;
typedef struct { float64x2_t value[NSOURCE][4]; } sto_result;

static sto_columns sto_layout[3];
static sto_stencil sto_shift[NSOURCE];
static pthread_once_t sto_backward_once = PTHREAD_ONCE_INIT;

static void make_sto_backward(void)
{
    pthread_once(&dlpnn_once, make_dlpnn_tables);
    for (int n = 1; n <= NTERMS; ++n)
        for (int p = 1; p <= n; ++p) {
            sto_stencil *s = &sto_shift[n * (n - 1) / 2 + p - 1];
            /* Zero is the empty column. At p=1 the p-2 term uses signed order -1. */
            for (int i = -1; i <= 1; ++i)
                s->first[i+1] = n > 1 && p+i < n ? dlpnn_index(n-1, p+i) : 0;
            for (int i = -2; i <= 2; ++i)
                s->second[i+2] = n > 2 && abs(p+i) <= n-2 ? dlpnn_index(n-2, abs(p+i)) : 0;
            s->sign = p == 1 ? -1.0 : 1.0;
        }

    for (int order = 0; order <= 2; ++order) {
        sto_columns *layout = &sto_layout[order];
        const dlp_term *src = order ? dlpnn_terms[order-1] : dlp_terms;
        const int rows = dlpnn_index(NTERMS - order + 1, 0);
        const int pad = order ? DLPNN_MODES + NSOURCE : DLPNN_MODES;
        int cursor[NSOURCE];
        for (int row = 1; row < rows; ++row) {
            const int begin = order ? dlpnn_start[order-1][row] : dlp_rows[row].start;
            const int end = order ? dlpnn_start[order-1][row+1] : dlp_rows[row].end;
            for (int i = begin; i < end; ++i) ++layout->start[src[i].col+1];
        }
        for (int k = 0; k < NSOURCE; ++k) {
            cursor[k] = layout->start[k];
            layout->start[k+1] += layout->start[k];
        }
        for (int row = 1; row < rows; ++row) {
            const int begin = order ? dlpnn_start[order-1][row] : dlp_rows[row].start;
            const int end = order ? dlpnn_start[order-1][row+1] : dlp_rows[row].end;
            for (int i = begin; i < end; ++i)
                layout->terms[cursor[src[i].col]++] = (sto_term){row, src[i].mode};
        }
        int used = 0;
        for (int k = 0; k < NSOURCE; k += 2) {
            layout->pair_start[k/2] = used;
            int x = layout->start[k], y = layout->start[k+1];
            while (x < layout->start[k+1] || y < layout->start[k+2]) {
                const int rx = x < layout->start[k+1] ? layout->terms[x].row : NCOEFF;
                const int ry = y < layout->start[k+2] ? layout->terms[y].row : NCOEFF;
                const int row = rx < ry ? rx : ry;
                const int left = rx == row ? layout->terms[x++].mode : pad;
                const int right = ry == row ? layout->terms[y++].mode : pad;
                layout->pairs[used++] = (sto_pair){row, left, right};
            }
        }
        layout->pair_start[NSOURCE/2] = used;
    }
}

static inline __attribute__((always_inline))
void sto_pack_moments(const double *a, const double *b, dlpnn_sum *packed, int sets, int rows)
{
    for (int row = 1; row < rows; ++row) {
        const double s = row_factor[0][row];
        for (int k = 0; k < sets; ++k)
            for (int c = 0; c < 4; ++c) {
                const int t = k * 8 * NCOEFF + 8 * row + 2 * c;
                const float64x2_t u = vld1q_f64(a+t), v = vld1q_f64(b+t);
                packed[sets*row+k].re[c] = vmulq_n_f64(vzip1q_f64(u, v), c ? -s : s);
                packed[sets*row+k].im[c] = vmulq_n_f64(vzip2q_f64(u, v), c ? -s : s);
            }
    }
}

/* All three I_u share the degree-15 translation. Keep real and imaginary
 * parts for the mixed terms T_v^T I_u + T_u^T I_v. */
static void sto_lower_gradients(const double *a, const double *b, const dlpnn_mode *restrict modes,
                                dlpnn_sum out[3][NSOURCE])
{
    const sto_columns *layout = &sto_layout[1];
    dlpnn_sum packed[3 * NSOURCE];
    sto_pack_moments(a, b, packed, 3, NSOURCE);
    for (int col = 0; col < NSOURCE; ++col) {
        dlpnn_sum sum[3] = {0};
        #pragma clang loop unroll(disable)
        for (int i = layout->start[col]; i < layout->start[col+1]; ++i) {
            const sto_term term = layout->terms[i];
            const dlpnn_mode z = modes[term.mode];
            const dlpnn_sum *w = packed + 3 * term.row;
            #pragma clang loop unroll(full)
            for (int k = 0; k < 3; ++k) {
                #pragma clang loop unroll(full)
                for (int c = 0; c < 4; ++c) {
                    sum[k].im[c] = vfmaq_f64(vfmaq_f64(sum[k].im[c], z.ri, w[k].re[c]), z.ii, w[k].im[c]);
                    sum[k].re[c] = vfmaq_f64(vfmaq_f64(sum[k].re[c], z.rr, w[k].re[c]), z.ir, w[k].im[c]);
                }
            }
        }
        for (int k = 0; k < 3; ++k) out[k][col] = sum[k];
    }
}

/* Apply T^T to the three gradient sets or to the three normal projections. */
static void sto_translate_three(const double *a, const double *b, const dlp_mode *restrict modes,
                                sto_result out[3])
{
    const sto_columns *layout = &sto_layout[0];
    dlpnn_sum packed[3 * NCOEFF];
    sto_pack_moments(a, b, packed, 3, NCOEFF);
    for (int col = 0; col < NSOURCE; col += 2) {
        float64x2_t left[3][4] = {0}, right[3][4] = {0};
        #pragma clang loop unroll(disable)
        for (int i = layout->pair_start[col/2]; i < layout->pair_start[col/2+1]; ++i) {
            const sto_pair pair = layout->pairs[i];
            const dlp_mode x = modes[pair.left], y = modes[pair.right];
            const dlpnn_sum *w = packed + 3 * pair.row;
            #pragma clang loop unroll(full)
            for (int k = 0; k < 3; ++k) {
                #pragma clang loop unroll(full)
                for (int c = 0; c < 4; ++c) {
                    left[k][c] = vfmaq_f64(vfmaq_f64(left[k][c], x.im, w[k].re[c]), x.re, w[k].im[c]);
                    right[k][c] = vfmaq_f64(vfmaq_f64(right[k][c], y.im, w[k].re[c]), y.re, w[k].im[c]);
                }
            }
        }
        for (int k = 0; k < 3; ++k)
            for (int c = 0; c < 4; ++c) {
                out[k].value[col][c] = left[k][c];
                out[k].value[col+1][c] = right[k][c];
            }
    }
}

/* Lower I_0 once for each derivative order. */
static inline __attribute__((always_inline))
void sto_lower_value(const double *a, const double *b, const dlpnn_mode *restrict modes,
                     int order, dlpnn_sum out[NSOURCE])
{
    const sto_columns *layout = &sto_layout[order];
    const int count = dlpnn_index(NTERMS - order + 1, 0);
    dlpnn_sum packed[NSOURCE];
    sto_pack_moments(a, b, packed, 1, count);
    for (int col = 0; col < count; col += 2) {
        dlpnn_sum left = {0}, right = {0};
        #pragma clang loop unroll(disable)
        for (int i = layout->pair_start[col/2]; i < layout->pair_start[col/2+1]; ++i) {
            const sto_pair pair = layout->pairs[i];
            const dlpnn_mode x = modes[pair.left], y = modes[pair.right];
            const dlpnn_sum w = packed[pair.row];
            #pragma clang loop unroll(full)
            for (int c = 0; c < 4; ++c) {
                left.im[c] = vfmaq_f64(vfmaq_f64(left.im[c], x.ri, w.re[c]), x.ii, w.im[c]);
                left.re[c] = vfmaq_f64(vfmaq_f64(left.re[c], x.rr, w.re[c]), x.ir, w.im[c]);
                right.im[c] = vfmaq_f64(vfmaq_f64(right.im[c], y.ri, w.re[c]), y.ii, w.im[c]);
                right.re[c] = vfmaq_f64(vfmaq_f64(right.re[c], y.rr, w.re[c]), y.ir, w.im[c]);
            }
        }
        out[col] = left;
        out[col+1] = right;
    }
}

static inline __attribute__((always_inline))
void sto_first(const dlpnn_sum *s, const uint8_t *p, int c, float64x2_t v[3])
{
    v[0] = -s[p[1]].im[c];
    v[1] = 0.5 * (s[p[0]].im[c] - s[p[2]].im[c]);
    v[2] = 0.5 * (s[p[0]].re[c] + s[p[2]].re[c]);
}

static inline __attribute__((always_inline))
void sto_second(const dlpnn_sum *s, const sto_stencil *shift, int c, float64x2_t v[6])
{
    const uint8_t *p = shift->second;
    v[0] = s[p[2]].im[c];
    v[1] = -0.5 * (s[p[1]].im[c] - s[p[3]].im[c]);
    v[2] = -0.5 * (s[p[1]].re[c] + s[p[3]].re[c]);
    const float64x2_t ends = 0.25 * (s[p[0]].im[c] + s[p[4]].im[c]);
    v[3] = ends - 0.5 * v[0];
    v[4] = 0.25 * (shift->sign * s[p[0]].re[c] - s[p[4]].re[c]);
    v[5] = -ends - 0.5 * v[0];
}

void qa16_arm_sto_dlpn_backward(int64_t m, const double *tx, const double *normal,
                               const double *restrict moments, double *restrict rows, double *restrict gradient)
{
    enum { SLOT = 8 * NCOEFF, TARGET = 7 * SLOT };
    static const int slot[3][3] = {{0,1,2}, {1,3,4}, {2,4,5}};
    pthread_once(&sto_backward_once, make_sto_backward);
    for (int64_t j = 0; j < m; j += 2) {
        const int both = j + 1 < m;
        const double *a = moments + TARGET * j, *b = a + TARGET * both;
        /* The extra zero mode pads a missing member of a column pair. */
        dlp_mode h[DLPNN_MODES + 1];
        h[DLPNN_MODES] = (dlp_mode){0};
        dlpnn_mode modes[DLPNN_MODES + NSOURCE + 1] = {0};
        dlpnn_sum grad[3][NSOURCE], value[NSOURCE];
        sto_result result[3];
        dlp_displacements(1 + both, tx + 3*j, h);
        dlpnn_weight_modes(h, 1, modes);
        sto_lower_gradients(a + SLOT, b + SLOT, modes, grad);
        sto_lower_value(a, b, modes, 1, value);
        sto_translate_three(a + SLOT, b + SLOT, h, result);

        /* W_u = T^T I_u + T_u^T I_0. */
        for (int k = 0; k < NSOURCE; ++k)
            for (int c = 0; c < 4; ++c) {
                float64x2_t v[3];
                sto_first(value, sto_shift[k].first, c, v);
                #pragma clang loop unroll(full)
                for (int i = 0; i < 3; ++i) {
                    const float64x2_t w = vmulq_n_f64(result[i].value[k][c] + v[i], col_factor[0][k]);
                    double *dst = gradient + j + m * (k + NSOURCE * (c + 4*i));
                    if (both) vst1q_f64(dst, w);
                    else vst1q_lane_f64(dst, w, 0);
                }
            }

        /* The last three sets already contain sum_v normal_v I_uv.
         * Apply the same projection to the remaining product-rule terms. */
        dlpnn_weight_modes(h, 2, modes);
        sto_lower_value(a, b, modes, 2, value);
        sto_translate_three(a + 4*SLOT, b + 4*SLOT, h, result);
        float64x2_t direction[3];
        for (int i = 0; i < 3; ++i)
            direction[i] = (float64x2_t){normal[3*j+i], normal[3*(j+both)+i]};
        for (int k = 0; k < NSOURCE; ++k)
            for (int c = 0; c < 4; ++c) {
                float64x2_t v[3][3], w[6];
                for (int i = 0; i < 3; ++i) sto_first(grad[i], sto_shift[k].first, c, v[i]);
                sto_second(value, &sto_shift[k], c, w);
                #pragma clang loop unroll(full)
                for (int l = 0; l < 3; ++l) {
                    float64x2_t sum = result[l].value[k][c];
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 3; ++i)
                        sum = vfmaq_f64(sum, direction[i], v[i][l] + v[l][i] + w[slot[l][i]]);
                    const float64x2_t projected = vmulq_n_f64(sum, col_factor[0][k]);
                    double *dst = rows + j + m * (k + NSOURCE * (c + 4*l));
                    if (both) vst1q_f64(dst, projected);
                    else vst1q_lane_f64(dst, projected, 0);
                }
            }
    }
}

void qa16_arm_dlp_edge_translate(int64_t m, const double *tx, const double *product, const double *low, double *omega)
{
    pthread_once(&dlp_once, make_dlp_tables);
    const derivative_table *t = &dlp_derivatives;
    const field_moment zero = {{0, 0}, {0, 0}, {0, 0}};
    for (int64_t j = 0; j < m; j += 2) {
        const int both = j + 1 < m;
        float64x2_t om[NSOURCE][4] = {0};
        dlp_mode h[OMEGA_MODES + DLP_PAIRS];
        dlp_displacements(1 + both, tx + 3 * j, h);

        /* The two linear moments include the solid angle. Degree zero vanishes. */
        for (int row = 1; row <= 2; ++row) {
            const double *a = low + 8 * (3 * j + row);
            accumulate_dlp_row(row, a, a + 24 * both, h, om);
        }
        for (int l = 2; l <= NTERMS; ++l) {
            const int row = l * (l + 1) / 2 + l;
            const double *a = product + 3 * HWIDTH * j + (l - 1) * (l - 1) - 1;
            const double *base[2] = {a, a + 3 * HWIDTH * both};
            field_moment lo[2], mid[2];
            double moment[2][8];
            for (int lane = 0; lane < 2; ++lane) {
                lo[lane] = load_moment(base[lane], 0);
                mid[lane] = load_moment(base[lane], 1);
                zero_moment(moment[lane], lo[lane], mid[lane], l, t->up[l][0]);
            }
            accumulate_dlp_row(row, moment[0], moment[1], h, om);
            for (int r = 1; r <= l; ++r) {
                for (int lane = 0; lane < 2; ++lane) {
                    const field_moment hi = r + 1 < l ? load_moment(base[lane], r + 1) : zero;
                    nonzero_moment(moment[lane], lo[lane], mid[lane], hi, t->dz[l][r], t->up[l][r], t->down[l][r]);
                    lo[lane] = mid[lane];
                    mid[lane] = hi;
                }
                accumulate_dlp_row(row - r, moment[0], moment[1], h, om);
            }
        }
        for (int c = 0; c < 4; ++c)
            for (int k = 0; k < NSOURCE; ++k) {
                const float64x2_t value = vmulq_n_f64(om[k][c], col_factor[0][k]);
                double *dst = omega + j + m * (k + NSOURCE * c);
                if (both) vst1q_f64(dst, value);
                else vst1q_lane_f64(dst, value, 0);
            }
    }
}

/* ---- Scalar SLP on NEON, paired alpha and chi rows. ----
 * The two translations share the DLP table for degrees 1 through 16.
 * Only chi has a degree-zero row, which uses displacement degree 16.
 * Each target has two consecutive sets of three harmonic products and
 * two sets of three low-degree complex quaternions. */
enum { SLP_WIDTH = (NTERMS + 1) * (NTERMS + 1) - 1, SLP_LOW = 3 * 4 * 2 };

static inline void slp_displacements(int count, const double *tx, dlp_mode *h)
{
    double hr[2 * NCOEFF] = {0}, hi[2 * IMAG_MODES] = {0};
    displacement_harmonics(count, tx, hr, hi, 2, NTERMS);
    for (int d = 0; d < NTERMS; ++d)
        for (int q = 0; q <= d; ++q) {
            const double scale = mode_factor[d][q];
            const float64x2_t re = vmulq_n_f64(vld1q_f64(hr + 2 * (d * (d + 1) / 2 + q)), scale);
            float64x2_t im = vdupq_n_f64(0.0);
            const int b = 2 * MODES1 + d * d + d;
            if (q > 0) {
                const int i = d * (d - 1) / 2 + q - 1;
                im = vmulq_n_f64(vld1q_f64(hi + 2 * i), scale);
                h[i] = (dlp_mode){re, im};
                h[MODES1 + i] = (dlp_mode){-re, -im};
                h[b - q] = q % 2 ? h[i] : h[MODES1 + i];
            }
            h[b + q] = (dlp_mode){-re, im};
        }
    /* The constant chi moment is real, so only Im(H) enters this row. */
    for (int q = 1; q <= NTERMS; ++q) {
        const int i = NTERMS * (NTERMS - 1) / 2 + q - 1;
        h[i].im = vmulq_n_f64(vld1q_f64(hi + 2 * i), mode_factor[NTERMS][q]);
    }
    for (int i = 0; i < DLP_PAIRS; ++i) {
        const dlp_mode a = h[dlp_pairs[i].first], b = h[dlp_pairs[i].second];
        h[OMEGA_MODES + i] = (dlp_mode){a.re + b.re, a.im + b.im};
    }
}

static inline field_moment load_slp_moment(const double *base, int p)
{
    if (p == 0) return (field_moment){{base[0], 0}, {base[SLP_WIDTH], 0}, {base[2 * SLP_WIDTH], 0}};
    const double *v = base + 2 * p - 1;
    return (field_moment){vld1q_f64(v), vld1q_f64(v + SLP_WIDTH), vld1q_f64(v + 2 * SLP_WIDTH)};
}

/* The chi value weights are minus the alpha weights, including K3.
 * Read degree l directly while the gradient stencil uses degree l-1. */
static inline void slp_subtract_value(double *chi, const double *product, int l, int p)
{
    const field_moment value = load_slp_moment(product + (l * l - 1), p);
    vst1q_f64(chi + 2, vld1q_f64(chi + 2) - value.x);
    vst1q_f64(chi + 4, vld1q_f64(chi + 4) - value.y);
    vst1q_f64(chi + 6, vld1q_f64(chi + 6) - value.z);
}

/* Both sets use one traversal of the signed modes. Each NEON lane holds
 * one target, with alpha in components 0:3 and chi in components 4:7. */
static inline __attribute__((always_inline))
void accumulate_slp_row(int row, const double moment[2][2][8], const dlp_mode *restrict h,
                        float64x2_t (*restrict om)[8])
{
    float64x2_t re[8], im[8];
    for (int s = 0; s < 2; ++s) {
        const double scale = row_factor[s][row];
        for (int c = 0; c < 4; ++c) {
            const float64x2_t u = vld1q_f64(moment[s][0] + 2 * c), v = vld1q_f64(moment[s][1] + 2 * c);
            re[4 * s + c] = vmulq_n_f64(vzip1q_f64(u, v), c ? -scale : scale);
            im[4 * s + c] = vmulq_n_f64(vzip2q_f64(u, v), c ? -scale : scale);
        }
    }
    const dlp_range range = dlp_rows[row];
    for (int i = range.start; i < range.real_only; ++i) {
        const dlp_term t = dlp_terms[i];
        const dlp_mode z = h[t.mode];
        float64x2_t *out = om[t.col];
        for (int c = 0; c < 8; ++c) out[c] = vfmaq_f64(vfmaq_f64(out[c], z.im, re[c]), z.re, im[c]);
    }
    for (int i = range.real_only; i < range.imag_only; ++i) {
        const dlp_term t = dlp_terms[i];
        float64x2_t *out = om[t.col];
        for (int c = 0; c < 8; ++c) out[c] = vfmaq_f64(out[c], h[t.mode].im, re[c]);
    }
    for (int i = range.imag_only; i < range.end; ++i) {
        const dlp_term t = dlp_terms[i];
        float64x2_t *out = om[t.col];
        for (int c = 0; c < 8; ++c) out[c] = vfmaq_f64(out[c], h[t.mode].re, im[c]);
    }
}

void qa16_arm_slp_edge_translate(int64_t m, const double *tx, const double *product, const double *low,
                                 double *restrict alpha, double *restrict chi)
{
    pthread_once(&dlp_once, make_dlp_tables);
    const derivative_table *t = &dlp_derivatives;
    const field_moment zero = {{0, 0}, {0, 0}, {0, 0}};
    for (int64_t j = 0; j < m; j += 2) {
        const int both = j + 1 < m;
        const double *a[2] = {product + 6 * SLP_WIDTH * j, product + 6 * SLP_WIDTH * (j + both)};
        const double *u[2] = {low + 2 * SLP_LOW * j, low + 2 * SLP_LOW * (j + both)};
        float64x2_t om[NSOURCE][8], constant[4];
        dlp_mode h[OMEGA_MODES + DLP_PAIRS];
        slp_displacements(1 + both, tx + 3 * j, h);

        /* The alpha constant vanishes. The chi constant includes the solid angle. */
        for (int c = 0; c < 4; ++c) {
            const float64x2_t w = {u[0][SLP_LOW + 2 * c], u[1][SLP_LOW + 2 * c]};
            constant[c] = c ? -w : w;
        }
        for (int k = 0; k < NSOURCE; ++k)
            for (int c = 0; c < 4; ++c) {
                om[k][c] = vdupq_n_f64(0.0);
                om[k][4 + c] = h[k].im * constant[c];
            }

        double moment[2][2][8];
        for (int row = 1; row <= 2; ++row) {
            for (int lane = 0; lane < 2; ++lane) {
                for (int s = 0; s < 2; ++s)
                    memcpy(moment[s][lane], u[lane] + SLP_LOW * s + 8 * row, sizeof(moment[s][lane]));
                slp_subtract_value(moment[1][lane], a[lane], 1, 2 - row);
            }
            accumulate_slp_row(row, moment, h, om);
        }

        for (int l = 2; l <= NTERMS; ++l) {
            const int row = l * (l + 1) / 2 + l;
            const double *base[2][2];
            field_moment lo[2][2], mid[2][2];
            for (int lane = 0; lane < 2; ++lane) {
                for (int s = 0; s < 2; ++s) {
                    const double *b = a[lane] + s * 3 * SLP_WIDTH + (l - 1) * (l - 1) - 1;
                    base[s][lane] = b;
                    lo[s][lane] = load_slp_moment(b, 0);
                    mid[s][lane] = load_slp_moment(b, 1);
                    zero_moment(moment[s][lane], lo[s][lane], mid[s][lane], l, t->up[l][0]);
                }
                slp_subtract_value(moment[1][lane], a[lane], l, 0);
            }
            accumulate_slp_row(row, moment, h, om);
            for (int p = 1; p <= l; ++p) {
                for (int lane = 0; lane < 2; ++lane) {
                    for (int s = 0; s < 2; ++s) {
                        const field_moment hi = p + 1 < l ? load_slp_moment(base[s][lane], p + 1) : zero;
                        nonzero_moment(moment[s][lane], lo[s][lane], mid[s][lane], hi,
                                       t->dz[l][p], t->up[l][p], t->down[l][p]);
                        lo[s][lane] = mid[s][lane];
                        mid[s][lane] = hi;
                    }
                    slp_subtract_value(moment[1][lane], a[lane], l, p);
                }
                accumulate_slp_row(row - p, moment, h, om);
            }
        }

        for (int k = 0; k < NSOURCE; ++k)
            for (int s = 0; s < 2; ++s)
                for (int c = 0; c < 4; ++c) {
                    double *dst = (s ? chi : alpha) + j + m * (k + NSOURCE * c);
                    const float64x2_t value = vmulq_n_f64(om[k][4 * s + c], col_factor[s][k]);
                    if (both) vst1q_f64(dst, value);
                    else vst1q_lane_f64(dst, value, 0);
                }
    }
}
