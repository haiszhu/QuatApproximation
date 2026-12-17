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
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "qa16_arm.h"
#include "neon_tile.h"

#define SME_TARGET __attribute__((target("sme2,sme-f64f64")))

enum { NTERMS = 16, NSOURCE = 136, NCOEFF = 153, ROWS = 4 * NCOEFF, CHUNK = 64 };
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
typedef struct { int real_rows, real_terms, imag_rows, imag_terms; int64_t real_offset, imag_offset; } degree_block;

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
                                const double *h, int ld, double *out)
{
    int i = 0;
    for (; i + 12 <= rows; i += 12)
        for (int j = 0; j < count; j += 4)
            qa16_neon_tile(6, 4, terms, weights + i, rows, h + j, ld, out + i + j * ROWS, ROWS);
    if (i + 8 <= rows) {
        for (int j = 0; j < count; j += 4)
            qa16_neon_tile(4, 4, terms, weights + i, rows, h + j, ld, out + i + j * ROWS, ROWS);
        i += 8;
    }
    if (i < rows)
        for (int j = 0; j < count; j += 8)
            qa16_neon_tile(2, 8, terms, weights + i, rows, h + j, ld, out + i + j * ROWS, ROWS);
}

static void translate_dlp_neon(int count, const degree_block *block, const double *weights,
                               const double *hr, const double *hi, int ld, double *re, double *at)
{
    /* The zero-initialized scratch retains zero in degree zero, the real
     * part of degree 16 and each order-zero imaginary component. */
    double *im = re + ROWS * ld;
    for (int l = 1; l <= NTERMS; ++l) {
        const int row = 4 * l * (l + 1) / 2;
        const degree_block b = block[l];
        if (b.real_terms)
            translation_product(b.real_rows, count, b.real_terms, weights + b.real_offset, hi, ld, re + row);
        translation_product(b.imag_rows, count, b.imag_terms, weights + b.imag_offset, hr, ld, im + row);
    }
    for (int i = 0; i < count * ROWS; i += 2) {
        const float64x2x2_t z = {{vld1q_f64(re + i), vld1q_f64(im + i)}};
        vst2q_f64(at + 2 * i, z);
    }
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
