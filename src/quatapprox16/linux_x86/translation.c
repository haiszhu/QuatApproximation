#include "qa16_x86.h"
#include <immintrin.h>
#include <math.h>
#include <pthread.h>

/* Convert the real products for a target block to interleaved complex
 * expansion coefficients, in Fortran column order. */
__attribute__((target("avx2")))
void qa16_x86_pack_translation(int32_t rows, int32_t columns, const double *re, const double *im, double complex *out)
{
    const int64_t size = (int64_t)rows*columns;
    double *pairs = (double *)out;
    int64_t i = 0;
    for (; i+3 < size; i += 4) {
        const __m256d real = _mm256_loadu_pd(re+i), imag = _mm256_loadu_pd(im+i);
        const __m256d even = _mm256_unpacklo_pd(real, imag), odd = _mm256_unpackhi_pd(real, imag);
        _mm256_storeu_pd(pairs+2*i, _mm256_permute2f128_pd(even, odd, 0x20));
        _mm256_storeu_pd(pairs+2*i+4, _mm256_permute2f128_pd(even, odd, 0x31));
    }
    for (; i < size; ++i) out[i] = CMPLX(re[i], im[i]);
}

enum { ORDER = 16, SOURCES = 136, COEFFICIENTS = 153, OMEGA_TERMS = 7380 };

typedef struct {
    uint16_t source, mode;
    double real[2], imag[2];  /* DLP and SLP factors, including branch signs. */
} omega_term;

typedef struct {
    int start, end, complex_moment;
} omega_row;

static omega_term terms[OMEGA_TERMS];
static omega_row rows[COEFFICIENTS];
static pthread_once_t omega_tables_once = PTHREAD_ONCE_INIT;

static int harmonic_index(int degree, int order)
{
    return degree*(degree+1)/2+order;
}

/* The sparse transpose of locloc_tables. The two branches share the mode
 * indices but have different conjugation signs. The ratios are evaluated
 * in the same order as in the direct translation. */
static void make_omega_tables(void)
{
    double factorial[2*ORDER+1] = {1}, sqrt_factorial[2*ORDER+1] = {1};
    double anm[ORDER+1][2*ORDER+1];
    for (int d = 1; d <= 2*ORDER; ++d) {
        factorial[d] = factorial[d-1]*d;
        sqrt_factorial[d] = sqrt_factorial[d-1]*sqrt(d);
    }
    for (int n = 0; n <= ORDER; ++n)
        for (int p = -n; p <= n; ++p)
            anm[n][p+ORDER] = (n%2 ? -1.0 : 1.0)/(sqrt_factorial[n-p]*sqrt_factorial[n+p]);

    int entry = 0;
    for (int l = 0; l <= ORDER; ++l) {
        for (int k = -l; k <= 0; ++k) {
            const int row = harmonic_index(l,l+k);
            rows[row].start = entry;
            rows[row].complex_moment = k != 0;
            for (int n = l; n <= ORDER; ++n) {
                const int d = n-l;
                const double ratio[2] = {
                    l > 1 ? factorial[l-2]*factorial[d]/factorial[n-1] : 1.0,
                    l > 0 ? factorial[l-1]*factorial[d]/factorial[n] : 1.0
                };
                for (int branch = 0; branch < 2; ++branch) {
                    if (branch && !k) break;
                    const int q = branch ? -k : k;
                    for (int p = 1; p <= n; ++p) {
                        const int order = p-q, abs_order = order < 0 ? -order : order;
                        if (abs_order > d) continue;
                        const int parity = (p-abs_order-(q < 0 ? -q : q))/2+n+l;
                        const double factor = (parity%2 ? -1.0 : 1.0)*anm[d][order+ORDER]*anm[l][q+ORDER]/anm[n][p+ORDER];
                        omega_term *term = terms+entry++;
                        term->source = n*(n-1)/2+p-1;
                        term->mode = harmonic_index(d,abs_order);
                        for (int slp = 0; slp < 2; ++slp) {
                            const double weight = factor*ratio[slp];
                            term->real[slp] = branch ? -weight : weight;
                            term->imag[slp] = branch && order < 0 ? -weight : weight;
                        }
                    }
                }
            }
            rows[row].end = entry;
        }
    }
}

typedef struct { __m256d re, im; } vector_complex;

/* One lane per target. Pack value and derivative harmonics once for use by
 * all quaternion components and both pairs of a gradient contraction. */
__attribute__((target("avx2")))
static void displacement_vectors(int count, int slots, int top, const double *tx, vector_complex h[4][COEFFICIENTS])
{
    double re[16*COEFFICIENTS] = {0}, im[16*SOURCES] = {0};
    qa16_x86_displacement(count,tx,re,im,COEFFICIENTS,SOURCES,top,slots);
    for (int slot = 0; slot < slots; ++slot) {
        const double *r = re+slot*COEFFICIENTS, *z = im+slot*SOURCES;
        const int sr = slots*COEFFICIENTS, si = slots*SOURCES;
        for (int d = 0; d <= top; ++d) {
            for (int p = 0; p <= d; ++p) {
                const int ri = harmonic_index(d,p);
                h[slot][ri].re = _mm256_setr_pd(r[ri], r[sr+ri], r[2*sr+ri], r[3*sr+ri]);
                if (p) {
                    const int ii = d*(d-1)/2+p-1;
                    h[slot][ri].im = _mm256_setr_pd(z[ii], z[si+ii], z[2*si+ii], z[3*si+ii]);
                } else {
                    h[slot][ri].im = _mm256_setzero_pd();
                }
            }
        }
    }
}

__attribute__((target("avx2")))
static vector_complex moment_vector(const double complex *moments, int count, int stride, int include_imag)
{
    double re[4] = {0}, im[4] = {0};
    for (int lane = 0; lane < count; ++lane) {
        const double complex value = moments[lane*stride];
        re[lane] = creal(value);
        if (include_imag) im[lane] = cimag(value);
    }
    return (vector_complex){_mm256_loadu_pd(re), _mm256_loadu_pd(im)};
}

__attribute__((target("avx2,fma")))
void qa16_x86_omegasdlp(int64_t m, const double *tx, const double complex *moments, double *omega,
                       int32_t slp, int32_t gradient)
{
    pthread_once(&omega_tables_once,make_omega_tables);
    const int slots = gradient ? 4 : 1, outputs = gradient ? 3 : 1;
    const int stride = slots*4*COEFFICIENTS;
    const __m256d negative = _mm256_set1_pd(-0.0);
    for (int64_t start = 0; start < m; start += 4) {
        const int count = m-start < 4 ? (int)(m-start) : 4;
        const __m256i mask = _mm256_setr_epi64x(-1, -(count > 1), -(count > 2), -(count > 3));
        vector_complex h[4][COEFFICIENTS];
        displacement_vectors(count,slots,ORDER-1+slp,tx+3*start,h);
        for (int output = 0; output < outputs; ++output) {
            __m256d sum[SOURCES][4] = {0};
            for (int pair = 0; pair <= gradient; ++pair) {
                const int hs = pair ? output+1 : 0, ms = gradient && !pair ? output+1 : 0;
                const double complex *moment_set = moments+start*stride+ms*4*COEFFICIENTS;
                for (int row = 1-slp; row < COEFFICIENTS; ++row) {
                    const omega_row range = rows[row];
                    vector_complex weight[4];
                    for (int c = 0; c < 4; ++c)
                        weight[c] = moment_vector(moment_set+4*row+c,count,stride,range.complex_moment);
                    for (int i = range.start; i < range.end; ++i) {
                        const omega_term term = terms[i];
                        const vector_complex mode = h[hs][term.mode];
                        const __m256d im = _mm256_mul_pd(_mm256_set1_pd(term.imag[slp]),mode.im);
                        if (range.complex_moment) {
                            const __m256d re = _mm256_mul_pd(_mm256_set1_pd(term.real[slp]),mode.re);
                            for (int c = 0; c < 4; ++c) {
                                const __m256d product = _mm256_fmadd_pd(im,weight[c].re,_mm256_mul_pd(re,weight[c].im));
                                sum[term.source][c] = _mm256_add_pd(sum[term.source][c],product);
                            }
                        } else {
                            for (int c = 0; c < 4; ++c)
                                sum[term.source][c] = _mm256_fmadd_pd(im,weight[c].re,sum[term.source][c]);
                        }
                    }
                }
            }
            for (int c = 0; c < 4; ++c) {
                double *target = omega+((int64_t)output*4+c)*SOURCES*m+start;
                for (int source = 0; source < SOURCES; ++source) {
                    const __m256d value = c ? _mm256_xor_pd(sum[source][c],negative) : sum[source][c];
                    if (count == 4) _mm256_storeu_pd(target+source*m,value);
                    else _mm256_maskstore_pd(target+source*m,mask,value);
                }
            }
        }
    }
}
