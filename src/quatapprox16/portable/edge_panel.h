#ifndef QA16_EDGE_PANEL_H
#define QA16_EDGE_PANEL_H

/* Edge maps of one panel, shared by the kernels in portable/edges_vr16.c on every CPU
 * and by the AVX2 translations. Compile with AVX2 and FMA on x86. */
#include <complex.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "vec4.h"

enum { ORDER = 16, SOURCES = 136, COEFFICIENTS = 153, OMEGA_TERMS = 7380 };

typedef struct {
    uint16_t source, mode, degree;
    double real[2], imag[2];  /* DLP and SLP factors, including branch signs. */
} omega_term;

typedef struct {
    int start, end, complex_moment;
} omega_row;

static omega_term terms[OMEGA_TERMS];
static omega_row rows[COEFFICIENTS];
static double dlp_row_factor[COEFFICIENTS], dlp_mode_factor[COEFFICIENTS], dlp_col_factor[SOURCES];
static double slp_row_factor[COEFFICIENTS], slp_col_factor[SOURCES];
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

    // Row, mode and column normalizations for backward translations.
    for (int n = 0; n <= ORDER; ++n)
        for (int p = 0; p <= n; ++p) {
            const double a = anm[n][p+ORDER];
            dlp_row_factor[harmonic_index(n,n-p)] = a*(n > 1 ? factorial[n-2] : 1.0);
            slp_row_factor[harmonic_index(n,n-p)] = a*(n ? factorial[n-1] : 1.0);
            dlp_mode_factor[harmonic_index(n,p)] = fabs(a)*factorial[n];
            if (p) {
                dlp_col_factor[n*(n-1)/2+p-1] = 1.0/(a*factorial[n-1]);
                slp_col_factor[n*(n-1)/2+p-1] = 1.0/(a*factorial[n]);
            }
        }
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
                        term->degree = d;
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

enum { CHUNK = 64, SPLIT = 4, MODES = (ORDER-SPLIT)*(ORDER-SPLIT), ROWS = 4*COEFFICIENTS };

/* Each block of displacement modes ends at the highest translated
 * degree needed by its first mode. Store real and imaginary rows apart. */
enum { MODE_TILE = 8 };
typedef struct { int re, im, top; } mode_block;

static void translation_weights(const double *a, int slp, int ld, double *wr, double *wi, double complex *at,
                                const mode_block *block)
{
    pthread_once(&omega_tables_once,make_omega_tables);
    /* Read the same sparse coefficients as the reverse translation.
     * J negates the vector part. Im(H) gives Re(at), Re(H) gives Im(at). */
    for (int row = 1-slp; row < COEFFICIENTS; ++row) {
        const omega_row range = rows[row];
        for (int i = range.start; i < range.end; ++i) {
            const omega_term *t = terms+i;
            const int d = t->degree, p = t->mode-harmonic_index(d,0);
            for (int c = 0; c < 4; ++c) {
                const int r = 4*row+c;
                const double x = c ? -a[4*t->source+c] : a[4*t->source];
                if (r < ld) {
                    if (p) wr[(t->mode-d-1)*ld+r] += t->imag[slp]*x;
                    if (range.complex_moment) wi[t->mode*ld+r] += t->real[slp]*x;
                } else if (block) {
                    double *w = (double *)at;
                    const int u = d*d+p, v = u+d;
                    if (p) w[block[v].re+r*MODE_TILE] += t->imag[slp]*x;
                    if (range.complex_moment) w[block[u].im+r*MODE_TILE] += t->real[slp]*x;
                } else {
                    if (p) at[(d*d+d+p)*ROWS+r] += t->imag[slp]*x;
                    if (range.complex_moment) at[(d*d+p)*ROWS+r] += I*(t->real[slp]*x);
                }
            }
        }
    }
}

/* Every vector holds four targets at one mode, component or edge node.
 * The basis, weights and high-degree maps are constant across the panel. */
/* Four rows by three vectors leave four YMM registers for the three
 * inputs and one broadcast weight alongside twelve FMA accumulators. */
enum { TILE_ROWS = 4, GROUPS = 3, BATCH = 4*GROUPS };

enum { RADIAL = (ORDER-SPLIT+1)*(ORDER-SPLIT+1), LOW = 4*(SPLIT+1)*(SPLIT+2)/2, LOW_H = SPLIT*SPLIT-1, H = ORDER*ORDER-1,
       LOW_VALUES = LOW/4-1, WEIGHTS = 2*LOW*SOURCES };

typedef struct {
    int rows, slots, fields, slp;
    double dz[H], up[H], down[H];
    int32_t ri[SOURCES-1], ii[SOURCES-1];
    double *storage, *weights, *basis, *map, *scratch;
    vec *field, *linear, *modes, *uv;
    const double *values;
    double *projected;
} edge_panel;

/* Recover the regular harmonics from the supplied x derivatives. For the
 * derivative passes build grad H_q/(q-1) and Hess H_q/((q-1)(q-2)).
 * The degree-one seeds also give the constant part of each derivative. */
static void edge_basis(edge_panel *p, const double *edge, int nbd)
{
    const int n = p->rows;
    for (int l = 2; l <= ORDER; ++l) {
        for (int k = 0; k <= l; ++k) {
            const int t = (ORDER-1)*k+l-2;
            p->dz[t] = sqrt((l-k)*(l+k));
            p->up[t] = 0.5*sqrt((l-k)*(l-k-1));
            p->down[t] = 0.5*sqrt((l+k)*(l+k-1));
            if (k == l) continue;
            const int src = harmonic_index(l,l-k)-3;
            const int h = harmonic_index(l-1,l-1-k)-1;
            const int real = (l-1)*(l-1)+(k ? 2*k-1 : 0);
            p->ri[h] = real;
            p->ii[h] = k ? real+1 : 0;
            for (int j = 0; j < nbd; ++j) {
                p->basis[(real-1)*n+j] = edge[src*n+j]/p->dz[t];
                if (k) p->basis[real*n+j] = edge[(src+150)*n+j]/p->dz[t];
            }
        }
    }
    if (p->slots == 1) return;
    const double seed[3] = {1, -sqrt(0.5), sqrt(0.5)};
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < n; ++i) p->basis[((c+1)*H+c)*n+i] = seed[c];
    for (int axis = 0; axis < 3; ++axis) {
        for (int l = 2; l < ORDER; ++l) {
            const double scale = 1.0/(l-1);
            const double *prev = p->basis+((l-1)*(l-1)-1)*n;
            for (int k = 0; k <= 2*l; ++k) {
                const int q = (k+1)/2, t = (ORDER-1)*q+l-2;
                double *dst = p->basis+((axis+1)*H+l*l+k-1)*n;
                if (!axis) {
                    if (q < l)
                        for (int i = 0; i < n; ++i) dst[i] = scale*p->dz[t]*prev[k*n+i];
                    continue;
                }
                const int im = k && !(k%2), part = axis == 1 ? im : !im;
                if (q+1 < l) {
                    const double a = scale*p->up[t]*(q ? 1 : 2)*(axis == 2 && !im ? -1 : 1);
                    for (int i = 0; i < n; ++i) dst[i] = a*prev[(2*q+1+part)*n+i];
                }
                if (q > 1 || (q == 1 && !part)) {
                    const double b = scale*p->down[t]*(axis == 1 || !im ? -1 : 1);
                    const int col = q == 1 ? 0 : 2*q-3+part;
                    for (int i = 0; i < n; ++i) dst[i] += b*prev[col*n+i];
                }
            }
        }
    }
}

/* A is column-major. X and Y have the target index innermost. Broadcast
 * each weight across the same groups of four targets for every term. */
static void target_product(int rows, int terms, const double *restrict a, int ld,
                           const vec *restrict x, vec *restrict out, int add)
{
    for (int i = 0; i < rows; i += TILE_ROWS) {
        const int valid = rows-i < TILE_ROWS ? rows-i : TILE_ROWS;
        vec sum[TILE_ROWS][GROUPS] = {0};
        for (int k = 0; k < terms; ++k) {
            const double *w = a+i+k*ld;
            vec z[GROUPS];
            for (int t = 0; t < GROUPS; ++t) z[t] = x[k*GROUPS+t];
            for (int r = 0; r < TILE_ROWS; ++r) {
                const vec v = vec_set(w[r < valid ? r : 0]);
                for (int t = 0; t < GROUPS; ++t)
                    sum[r][t] = vec_fma(v,z[t],sum[r][t]);
            }
        }
        for (int r = 0; r < valid; ++r)
            for (int t = 0; t < GROUPS; ++t) {
                vec *y = out+(i+r)*GROUPS+t;
                if (add == 0) *y = sum[r][t];
                else if (add > 0) *y += sum[r][t];
                else *y -= sum[r][t];
            }
    }
}

/* Differentiate degree l into the real harmonics of degree l-1. Use
 * separate fields per target batch, or packed fields side by side for a
 * single edge projection. */
static void edge_coefficients(const edge_panel *p, const vec *re, const vec *im, vec *coef,
                              int first, int top, int groups, int packed)
{
    memset(coef,0,p->fields*(top*top-1)*groups*sizeof(vec));
    const int pitch = packed ? p->fields*groups : groups;
    const int stride = packed ? groups : LOW_H*groups;
    for (int l = first; l <= top; ++l) {
        for (int q = 0; q <= l; ++q) {
            const int pos = 4*harmonic_index(l,l-q)*groups;
            const int h = harmonic_index(l-1,l-1-q)-1, k = (ORDER-1)*q+l-2;
            for (int j = 0; j < groups; ++j) {
                const vec *r = re+pos+j, *i = im+pos+j;
                const vec a = r[0], b = r[groups], c = r[2*groups], d = r[3*groups];
                const vec ai = i[0], bi = i[groups], ci = i[2*groups], di = i[3*groups];
                const vec x[] = {a,d,-c,-b}, y[] = {-d,a,b,-c}, z[] = {c,-b,a,-d};
                const vec xi[] = {ai,di,-ci,-bi}, yi[] = {-di,ai,bi,-ci}, zi[] = {ci,-bi,ai,-di};
                for (int t = 0; t < p->fields; ++t) {
                    vec *dst = coef+t*stride+j;
                    if (q < l) {
                        dst[(p->ri[h]-1)*pitch] += p->dz[k]*x[t];
                        if (q) dst[(p->ii[h]-1)*pitch] += p->dz[k]*xi[t];
                    }
                    if (!q) {
                        dst[(p->ri[h-1]-1)*pitch] += (2*p->up[k])*y[t];
                        dst[(p->ii[h-1]-1)*pitch] -= (2*p->up[k])*z[t];
                        continue;
                    }
                    if (q <= l-2) {
                        dst[(p->ri[h-1]-1)*pitch] += p->up[k]*(y[t]+zi[t]);
                        dst[(p->ii[h-1]-1)*pitch] += p->up[k]*(yi[t]-z[t]);
                    }
                    dst[(p->ri[h+1]-1)*pitch] -= p->down[k]*(y[t]-zi[t]);
                    if (q > 1) dst[(p->ii[h+1]-1)*pitch] -= p->down[k]*(yi[t]+z[t]);
                }
            }
        }
    }
}

static inline void store_targets(double *out, int64_t stride, int live, vec x)
{
    out[0] = x[0];
    if (live > 1) out[stride] = x[1];
    if (live > 2) out[2*stride] = x[2];
    if (live > 3) out[3*stride] = x[3];
}

static inline vec load_targets(const double *in, int64_t stride, int live)
{
    return VEC4(in[0],live > 1 ? in[stride] : in[0],
                         live > 2 ? in[2*stride] : in[0],live > 3 ? in[3*stride] : in[0]);
}

/* The four SLPn traces are signed left products of the same low rows. */
static const int trace_index[4][4] = {{0,1,2,3}, {1,0,3,2}, {2,3,0,1}, {3,2,1,0}};
static const double trace_sign[4][4] = {{1,1,1,1}, {-1,1,-1,1}, {-1,1,1,-1}, {-1,-1,1,1}};

static inline vec dot4(const vec a[3], const vec b[3])
{
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

/* Add -x.J to the map u, where J is divergence-free in x. The transpose of
 * the harmonic gradient maps degree l-1 to l. On the second translation
 * pass, an extra l/(l+1) accounts for the degree weights. */
static inline __attribute__((always_inline))
void raise_degree(const edge_panel *p, int n, int top, int second, const double *jx, const double *jy,
                  const double *jz, double *u)
{
    for (int l = 1; l <= top; ++l) {
        const int d = l-1;
        const double scale = second ? (double)l/((l+1)*(2*l-1)) : 1.0/(2*l-1);
        for (int q = 0; q <= l; ++q) {
            const int k = (ORDER-1)*q+l-2;
            for (int im = 0; im <= (q != 0); ++im) {
                double *out = u+(l*l+q+im*l)*n;
                const int col = d*d+q;
                if (q < l) {
                    const double a = scale*(l == 1 ? 1 : p->dz[k]);
                    const double *x = jx+(col+im*d)*n;
                    for (int i = 0; i < n; ++i) out[i] += a*x[i];
                }
                if (q+1 < l) {
                    const double a = scale*p->up[k];
                    const double *b = jy+(col+1+im*d)*n, *z = jz+(col+1+(1-im)*d)*n;
                    for (int i = 0; i < n; ++i) out[i] += a*(im ? b[i]-z[i] : b[i]+z[i]);
                }
                if (q == 1) {
                    const double a = -scale*(l == 1 ? sqrt(2.0) : 2*p->down[k]);
                    const double *b = (im ? jz : jy)+d*d*n;
                    for (int i = 0; i < n; ++i) out[i] += a*b[i];
                } else if (q > 1) {
                    const double a = scale*p->down[k];
                    const double *b = jy+(col-1+im*d)*n, *z = jz+(col-1+(1-im)*d)*n;
                    for (int i = 0; i < n; ++i) out[i] += a*(im ? -(b[i]+z[i]) : z[i]-b[i]);
                }
            }
        }
    }
}

#endif
