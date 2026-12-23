#include "qa16_x86.h"
#include <assert.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

extern void dgemm_(const char *, const char *, const int *, const int *, const int *, const double *,
                   const double *, const int *, const double *, const int *, const double *, double *, const int *);

/* Convert the real products for a target block to interleaved complex
 * expansion coefficients, in Fortran column order. */
__attribute__((target("avx2")))
static void pack_translation(int size, const double *re, const double *im, double complex *out)
{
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

static void degree_products(int columns, int slp, int last, int ld, const double *wr, const double *wi,
                            const double *hr, const double *hi, double *re, double *im)
{
    const int inner = SOURCES;
    const double one = 1, zero = 0;
    /* The AVX2 tile handles short products. BLAS handles longer ones. */
    for (int l = 1-slp; l <= last; ++l) {
        const int lo = 4*harmonic_index(l,0);
        for (int part = 0; part < 2; ++part) {
            const int width = 4*(l+1-part), k = harmonic_index(ORDER-l+part,0);
            if (!width || !k) continue;
            const double *w = (part ? wi : wr)+lo, *h = part ? hr : hi;
            double *out = (part ? im : re)+lo;
            if (k <= 55)
                qa16_x86_gemm(width,columns,k,w,ld,h,inner,out,ld);
            else
                dgemm_("N","N",&width,&columns,&k,&one,w,&ld,h,&inner,&zero,out,&ld);
        }
    }
}

/* With modes, the high degrees share one map across targets. Only degrees
 * through four need translation on each pass. Without modes, translate the
 * full expansion, optionally including the three displacement derivatives. */
__attribute__((target("avx2")))
void qa16_x86_translate(int64_t m, const double *tx, const double *a, double complex *at,
                        int32_t slp, int32_t gradient, const int32_t *npasses, double *modes)
{
    const int slots = gradient ? 4 : 1, passes = npasses ? *npasses : 1;
    const int top = ORDER-1+slp, last = modes ? SPLIT : ORDER;
    const int ld = 4*harmonic_index(last+1,0), inner = SOURCES;
    const int capacity = slots*(m < CHUNK ? (int)m : CHUNK);
    /* One compact pair each for weights, displacement harmonics and products. */
    double *wr = calloc(2*(ld*inner + (inner+ld)*capacity),sizeof(double));
    if (!wr) abort();
    double *wi = wr+ld*inner, *hr = wi+ld*inner, *hi = hr+inner*capacity;
    double *re = hi+inner*capacity, *im = re+ld*capacity;
    if (modes) memset(at,0,ROWS*(MODES+passes*m)*sizeof(*at));

    translation_weights(a,slp,ld,wr,wi,at,NULL);
    for (int64_t start = 0; start < m; start += CHUNK) {
        const int count = m-start < CHUNK ? (int)(m-start) : CHUNK;
        const int columns = slots*count;
        qa16_x86_displacement(count,tx+3*start,hr,hi,inner,inner,top,slots);
        for (int pass = 0; pass < passes; ++pass) {
            if (modes) {
                /* Cumulative degree weights 1, d+1, (d+1)(d+2). */
                for (int j = 0; j < count; ++j) {
                    double *z = modes+MODES*(pass*m+start+j);
                    for (int d = 0; d <= top; ++d) {
                        double *r = hr+j*inner+harmonic_index(d,0);
                        double *s = hi+j*inner+d*(d-1)/2;
                        if (pass) {
                            for (int k = 0; k <= d; ++k) r[k] *= d+pass;
                            for (int k = 0; k < d; ++k) s[k] *= d+pass;
                        }
                        if (d >= ORDER-SPLIT) continue;
                        memcpy(z+d*d,r,(d+1)*sizeof(double));
                        memcpy(z+d*d+d+1,s,d*sizeof(double));
                    }
                }
            }
            degree_products(columns,slp,last,ld,wr,wi,hr,hi,re,im);
            double complex *out = at+ROWS*((modes ? MODES+pass*m : 0)+slots*start);
            for (int j = 0; j < columns; ++j)
                pack_translation(ld,re+j*ld,im+j*ld,out+j*ROWS);
        }
    }
    free(wr);
}

/* Fused Laplace apply. A panel owns the degree 5:16 maps, one set of
 * translation weights per fit, and scratch for one batch of targets. */
#pragma GCC push_options
#pragma GCC target("avx2,fma")
/* Every vector holds four targets at one mode, component or edge node.
 * The basis, weights and high-degree maps are constant across the panel. */
typedef __m256d_u vec;
/* Four rows by three vectors leave four YMM registers for the three
 * inputs and one broadcast weight alongside twelve FMA accumulators. */
enum { TILE_ROWS = 4, GROUPS = 3, BATCH = 4*GROUPS };

enum { RADIAL = (ORDER-SPLIT+1)*(ORDER-SPLIT+1), LOW = 4*(SPLIT+1)*(SPLIT+2)/2, LOW_H = SPLIT*SPLIT-1, H = ORDER*ORDER-1,
       LOW_VALUES = LOW/4-1, WEIGHTS = 2*LOW*SOURCES };
enum { DX = 1, DY, DZ, DXX, DXY, DXZ, DYY, DYZ, DZZ };
static const int hessian[3][3] = {{DXX,DXY,DXZ}, {DXY,DYY,DYZ}, {DXZ,DYZ,DZZ}};
/* Cumulative counts of independent DLPnn fields in value, gradient and Hessian order. */
static const int offsets[] = {0,3,6,9,11,14,17,19,22,23,23};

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
    for (int parent = 0; parent <= (p->slots == 10 ? 3 : 0); ++parent) {
        const double *src = p->basis+parent*H*n;
        for (int axis = parent ? parent-1 : 0; axis < 3; ++axis) {
            const int child = parent ? hessian[parent-1][axis] : axis+1;
            for (int l = 2; l < ORDER; ++l) {
                const double scale = 1.0/(l-1);
                const double *prev = src+((l-1)*(l-1)-1)*n;
                for (int k = 0; k <= 2*l; ++k) {
                    const int q = (k+1)/2, t = (ORDER-1)*q+l-2;
                    double *dst = p->basis+(child*H+l*l+k-1)*n;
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
}

void qa16_x86_edge_harmonics(int64_t nbd, const double *edge, double *harmonics)
{
    edge_panel panel = {.rows = (int)nbd, .slots = 1, .basis = harmonics};
    edge_basis(&panel,edge,(int)nbd);
}

static void edge_coefficients(const edge_panel *p, const vec *re, const vec *im, vec *coef,
                              int first, int top, int groups);

static int prepare_panel(edge_panel *p, int64_t nbd, const double *edge, const double *a,
                         int slots, int fields, const double *values, const double *g)
{
    if (nbd < 0 || nbd > INT32_MAX/(30*H)) return 1;
    const int n = nbd ? (int)nbd : 1, slp = g != NULL;
    const int maps = slots == 10 ? offsets[10] : fields*slots+3*slp;
    /* Each mode has at least LOW real and imaginary rows. Reuse this
     * scratch for the target batches once the maps are complete. */
    _Static_assert(2*MODES*LOW >= BATCH*(2*SOURCES+RADIAL+2*LOW+4*LOW_H+40+3+6*LOW_VALUES),
                   "insufficient translation scratch");
    mode_block block[MODES];
    int used = 0;
    /* Degree d occupies modes d*d through (d+1)*(d+1)-1. */
    _Static_assert(MODES % MODE_TILE == 0 && MODE_TILE % 4 == 0, "incomplete mode block");
    for (int u = 0, d = 0; u < MODES; u += MODE_TILE) {
        while ((d+1)*(d+1) <= u) ++d;
        const int len = 4*harmonic_index(ORDER-d+1,0)*MODE_TILE;
        for (int j = 0; j < MODE_TILE; ++j)
            block[u+j] = (mode_block){used+j,used+len+j,ORDER-d};
        used += 2*len;
    }
    const int cols = fields*MODE_TILE;
    const size_t scratch = used+cols*(H+n);
    const size_t size = (1+slp)*WEIGHTS + (size_t)n*(slots*H+maps*MODES+(fields*slots+3*slp)*BATCH)
                      + scratch + (slots == 4 ? (size_t)n*3*(MODES+RADIAL+2*BATCH) : 0);
    /* Maps and fields are overwritten. The zero-edge case still uses
     * a dummy row while evaluating the angular terms. */
    p->storage = nbd ? malloc((size+7)*sizeof(double)) : calloc(size+7,sizeof(double));
    if (!p->storage) return 1;
    p->weights = (double *)(((uintptr_t)p->storage+63) & ~(uintptr_t)63);
    p->rows = n;
    p->slots = slots;
    p->fields = fields;
    p->slp = slp;
    p->values = nbd ? values : NULL;
    p->basis = p->weights+(1+slp)*WEIGHTS;
    p->map = p->basis+slots*H*n;
    p->field = (vec *)(p->map+maps*MODES*n);
    p->scratch = (double *)p->field+(fields*slots+3*slp)*BATCH*n;
    if (slots == 4) {
        p->projected = p->scratch+scratch;
        p->uv = (vec *)(p->projected+3*(MODES+RADIAL)*n);
    }
    memset(p->weights,0,(1+slp)*WEIGHTS*sizeof(double));
    if (slots > 1) memset(p->basis+H*n,0,(slots-1)*H*n*sizeof(double));
    edge_basis(p,edge,nbd);

    double *coef = p->scratch+used, *tmp = coef+cols*H;
    const double one = 1, zero = 0;
    for (int fit = 0; fit <= slp; ++fit) {
        double *w = p->weights+fit*WEIGHTS;
        memset(p->scratch,0,used*sizeof(double));
        const int value_fit = slp && !fit;
        translation_weights(fit ? g : a,value_fit,LOW,w,w+WEIGHTS/2,(double complex *)p->scratch,block);
        if (!nbd) continue;
        /* As in the NEON split, contract degrees 5 through 16-d once per fit.
         * All derivative slots share the same high coefficients. */
        for (int u = 0; u < MODES; u += MODE_TILE) {
            const int top = block[u].top, k = top*top-1-LOW_H;
            const vec *re = (const vec *)(p->scratch+block[u].re);
            const vec *im = (const vec *)(p->scratch+block[u].im);
            edge_coefficients(p,re,im,(vec *)coef,SPLIT+1,top,MODE_TILE/4);
            for (int s = 0; s < slots+value_fit; ++s) {
                const int start = slots == 10 ? offsets[s] : s*fields;
                const int width = slots == 10 ? offsets[s+1]-start : fields;
                if (!width) continue;
                if (s == slots) {
                    /* SLP needs grad(g) - value(d). Read the three vector
                     * components directly, skipping each scalar component. */
                    const int terms = harmonic_index(top+1,0)-LOW/4;
                    for (int part = 0; part < 2; ++part) {
                        const double *v = (const double *)(part ? im : re);
                        const int ld = 4*MODE_TILE;
                        dgemm_("N","T",&n,&cols,&terms,&one,values+(part*(COEFFICIENTS-1)+LOW_VALUES)*n,
                               &n,v+(LOW+1)*MODE_TILE,&ld,part ? &one : &zero,tmp,&n);
                    }
                } else {
                    const int count = width*MODE_TILE;
                    dgemm_("N","T",&n,&count,&k,&one,p->basis+(s*H+LOW_H)*n,&n,
                           coef+LOW_H*cols,&cols,&zero,tmp,&n);
                }
                /* Keep the DLPn Jacobian column-major for dlpn_project_maps.
                 * The other complete tiles feed the 4 x 12 AVX2 product. */
                for (int c = 0; c < width; ++c) {
                    double *map = p->map+(fit*3+start+c)*MODES*n;
                    const double *src = tmp+c*MODE_TILE*n;
                    if (n % TILE_ROWS || (slots == 4 && s > 0)) {
                        for (int j = 0; j < MODE_TILE*n; ++j)
                            map[u*n+j] = fit ? src[j]-map[u*n+j] : src[j];
                    } else {
                        for (int i = 0; i < n; i += TILE_ROWS)
                            for (int j = 0; j < MODE_TILE; ++j) {
                                double *dst = map+i*MODES+(u+j)*TILE_ROWS;
                                for (int r = 0; r < TILE_ROWS; ++r)
                                    dst[r] = fit ? src[j*n+i+r]-dst[r] : src[j*n+i+r];
                            }
                    }
                }
            }
        }
    }
    return 0;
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
                const vec v = _mm256_set1_pd(w[r < valid ? r : 0]);
                for (int t = 0; t < GROUPS; ++t)
                    sum[r][t] = _mm256_fmadd_pd(v,z[t],sum[r][t]);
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

/* Translate the first four degrees, leaving real and imaginary parts
 * separate. Degree zero contributes only to the SLP normal-density fit. */
static void low_products(const double *w, int first, const vec *hr, const vec *hi, vec *re, vec *im)
{
    for (int l = first; l <= SPLIT; ++l) {
        const int row = 4*harmonic_index(l,0);
        target_product(4*(l+1),harmonic_index(ORDER-l,0),w+row,LOW,hi,re+row*GROUPS,0);
        if (l) target_product(4*l,harmonic_index(ORDER-l+1,0),w+WEIGHTS/2+row,LOW,hr,im+row*GROUPS,0);
    }
}

/* Differentiate degree l into the real harmonics of degree l-1.
 * Low degrees use separate fields. High degrees place the three or
 * four fields side by side for a single edge projection. */
static void edge_coefficients(const edge_panel *p, const vec *re, const vec *im, vec *coef,
                              int first, int top, int groups)
{
    memset(coef,0,p->fields*(top*top-1)*groups*sizeof(vec));
    const int high = first > SPLIT;
    const int pitch = high ? p->fields*groups : groups;
    const int stride = high ? groups : LOW_H*groups;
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
    return _mm256_setr_pd(in[0],live > 1 ? in[stride] : in[0],
                         live > 2 ? in[2*stride] : in[0],live > 3 ? in[3*stride] : in[0]);
}

/* The four SLPn traces are signed left products of the same low rows. */
static void linear_terms(const vec *re, const vec *im, int trace, vec *linear, vec *gas)
{
    static const int index[4][4] = {{0,1,2,3}, {1,0,3,2}, {2,3,0,1}, {3,2,1,0}};
    static const double sign[4][4] = {{1,1,1,1}, {-1,1,-1,1}, {-1,1,1,-1}, {-1,-1,1,1}};
    const double s = sqrt(0.5);
    for (int j = 0; j < GROUPS; ++j) {
        vec a[4], b[4], r[4];
        for (int c = 0; c < 4; ++c) {
            const int i = (4+index[trace][c])*GROUPS+j;
            a[c] = sign[trace][c]*re[i];
            b[c] = sign[trace][c]*im[i];
            r[c] = sign[trace][c]*re[i+4*GROUPS];
        }
        linear[j] = (b[2]*s+a[3]*s)+r[0];
        linear[GROUPS+j] = (-a[0]*s-b[1]*s)+r[3];
        linear[2*GROUPS+j] = (b[0]*s-a[1]*s)-r[2];
        gas[j] = (-a[2]*s+b[3]*s)+r[1];
    }
}


/* Pass weights are 1, d+1, (d+1)(d+2). The two SLP fits share the
 * unweighted displacement. The GL rules and panel maps are target independent. */
static void project_batch(edge_panel *p, int count, const double *tx, double *gas)
{
    static const int first[] = {0,1,4,10};
    const int n = p->rows, slots = p->slots, fields = p->fields, slp = p->slp;
    const int traces = fields == 4 ? 4 : 1, sets = slots*traces;
    const int passes = slots == 10 ? 3 : (slots == 4 || slp ? 2 : 1);
    vec *hr = (vec *)p->scratch, *hi = hr+SOURCES*GROUPS, *z = hi+SOURCES*GROUPS;
    vec *re = z+RADIAL*GROUPS, *im = re+LOW*GROUPS, *coef = im+LOW*GROUPS;
    vec *linear = coef+4*LOW_H*GROUPS, *angular = linear+30*GROUPS;
    vec *values = angular+10*GROUPS;
    p->linear = linear;
    p->modes = z;
    qa16_x86_displacement4(count,tx,(double *)hr,(double *)hi,BATCH,ORDER-1+slp);
    memset(im,0,LOW*GROUPS*sizeof(vec));
    for (int pass = 0; pass < passes; ++pass) {
        const int fit = slp && pass, order = pass-fit;
        if (!fit) {
            for (int d = 0; d < ORDER; ++d) {
                vec *r = hr+harmonic_index(d,0)*GROUPS, *s = hi+d*(d-1)/2*GROUPS;
                if (order) {
                    const vec weight = _mm256_set1_pd(d+order);
                    for (int k = 0; k < (d+1)*GROUPS; ++k) r[k] *= weight;
                    for (int k = 0; k < d*GROUPS; ++k) s[k] *= weight;
                }
                if (d*d >= (slots == 4 && pass ? RADIAL : MODES)) continue;
                memcpy(z+d*d*GROUPS,r,(d+1)*GROUPS*sizeof(vec));
                memcpy(z+(d*d+d+1)*GROUPS,s,d*GROUPS*sizeof(vec));
            }
        }
        /* The first derivative needs degrees 2:4, the second only 3:4. */
        low_products(p->weights+fit*WEIGHTS,slp && !fit ? 0 : order+1,hr,hi,re,im);
        if (!order) {
            for (int t = 0; t < traces; ++t)
                linear_terms(re,im,t,linear+(3*t+3*fit)*GROUPS,angular+(t+fit)*GROUPS);
            if (slp && !fit) {
                memcpy(angular,re,GROUPS*sizeof(vec));
                memcpy(values,re+GROUPS,3*GROUPS*sizeof(vec));
                for (int c = 0; c < 3; ++c)
                    for (int k = 0; k < LOW_VALUES; ++k) {
                        const int pos = (4*(k+1)+c+1)*GROUPS;
                        vec *col = values+(3+2*c*LOW_VALUES+k)*GROUPS;
                        memcpy(col,re+pos,GROUPS*sizeof(vec));
                        memcpy(col+LOW_VALUES*GROUPS,im+pos,GROUPS*sizeof(vec));
                    }
            } else if (fit) {
                for (int j = 0; j < GROUPS; ++j) angular[j] += angular[GROUPS+j];
                for (int j = 0; j < 3*GROUPS; ++j) linear[3*GROUPS+j] = values[j]-linear[3*GROUPS+j];
            }
        }
        edge_coefficients(p,re,im,coef,order == 2 ? 3 : 2,SPLIT,GROUPS);
        const int skip = (order+1)*(order+1)-1;
        for (int s = first[order]; s < first[order+1]; ++s) {
            const int start = slots == 10 ? offsets[s] : s*fields;
            const int width = slots == 10 ? offsets[s+1]-start : fields;
            const double *h = p->basis+s*H*n;
            for (int c = 0; c < fields; ++c) {
                const vec *q = coef+LOW_H*c*GROUPS;
                if (order) {
                    for (int j = 0; j < GROUPS; ++j) {
                        vec v = _mm256_setzero_pd();
                        for (int k = order*order-1; k < skip; ++k) v += h[k*n]*q[k*GROUPS+j];
                        linear[(3*s+c)*GROUPS+j] = v;
                    }
                }
                if (c >= width) continue;
                const double *map = p->map+(3*fit+start+c)*MODES*n;
                vec *out = p->field+((3*fit+c)*slots+s)*n*GROUPS;
                const int projected = slots == 4 && order;
                if (!projected && n % TILE_ROWS == 0) {
                    for (int i = 0; i < n; i += TILE_ROWS)
                        target_product(TILE_ROWS,MODES,map+i*MODES,TILE_ROWS,z,out+i*GROUPS,0);
                } else if (!projected) target_product(n,MODES,map,n,z,out,0);
                target_product(n,LOW_H-skip,h+skip*n,n,q+skip*GROUPS,out,!projected);
                if (fit && p->values)
                    for (int part = 0; part < 2; ++part)
                        target_product(n,LOW_VALUES,p->values+part*n*(COEFFICIENTS-1),n,
                                       values+(3+(2*c+part)*LOW_VALUES)*GROUPS,out,-1);
            }
        }
    }
    for (int j = 0; 4*j < count; ++j) {
        if (slots > 1) {
            /* grad(gas) = -curl(linear), also for each differentiated field. */
            for (int c = 0; c < 3; ++c) {
                const int a = (c+1)%3, b = (c+2)%3;
                angular[(c+1)*GROUPS+j] = linear[(3*(b+1)+a)*GROUPS+j]-linear[(3*(a+1)+b)*GROUPS+j];
                if (slots == 10)
                    for (int v = 0; v <= c; ++v)
                        angular[hessian[v][c]*GROUPS+j] = linear[(3*hessian[v][b]+a)*GROUPS+j]
                                                       - linear[(3*hessian[v][a]+b)*GROUPS+j];
            }
        }
        for (int s = 0; s < sets; ++s)
            store_targets(gas+4*j*sets+s,sets,count-4*j,angular[s*GROUPS+j]);
    }
}


static inline vec dot4(const vec a[3], const vec b[3])
{
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

/* Broadcast one edge node against four targets. Scatter only at the
 * Fortran output boundary, where edge nodes are contiguous. */
static inline __attribute__((always_inline))
void edge_terms(const edge_panel *p, int count, const double *tx, const double *y, const double *dy,
                double *g1, double *g3, double *g5, double *f0, int traces, int slp, const int64_t *target)
{
    const int gradient = target != NULL;
    const int n = p->rows, sets = gradient ? 4 : 1, outputs = gradient ? 3 : traces;
    /* Store the optional field along contiguous edge nodes. */
    if (f0 && !gradient) {
        const int nf = traces == 4 ? 4 : 3;
        for (int t = 0; t < count; ++t)
            for (int c = 0; c < nf; ++c)
                for (int i = 0; i < n; ++i)
                    f0[(t*nf+c)*n+i] = p->field[((3*slp+c)*n+i)*GROUPS+t/4][t%4];
    }
    for (int j = 0; 4*j < count; ++j) {
        const int live = count-4*j;
        vec x[3], l[4][3];
        for (int c = 0; c < 3; ++c) {
            x[c] = load_targets(tx+12*j+c,3,live);
            for (int a = 0; a < (slp ? 2 : gradient ? 4 : traces); ++a)
                l[a][c] = p->linear[(3*a+c)*GROUPS+j];
        }
        for (int i = 0; i < n; ++i) {
            vec r[3], t[3], b[3], f[3];
            const vec *base = p->field+i*GROUPS+j;
            for (int c = 0; c < 3; ++c) {
                r[c] = y[3*i+c]-x[c];
                t[c] = _mm256_set1_pd(dy[3*i+c]);
                f[c] = base[c*sets*n*GROUPS];
            }
            const vec rr = dot4(r,r), ri = _mm256_set1_pd(1.0)/_mm256_sqrt_pd(rr), ri3 = ri*ri*ri;
            for (int c = 0; c < 3; ++c) {
                const int u = c == 0 ? 1 : 0, v = c == 2 ? 1 : 2;
                const vec a = r[c]*r[u]*t[u], d = r[c]*r[v]*t[v];
                const vec diagonal = (r[u]*r[u]+r[v]*r[v])*t[c];
                b[c] = c == 2 ? (a+d)-diagonal : (a-diagonal)+d;
            }
            const int out = 4*j*outputs*n+i;
            if (gradient) {
                const vec rt = dot4(r,t), rf = dot4(r,f), tf = dot4(t,f), bf = dot4(b,f), tl = dot4(t,l[0]);
                for (int c = 0; c < 3; ++c) {
                    vec df[3];
                    for (int k = 0; k < 3; ++k) df[k] = base[(4*k+c+1)*n*GROUPS];
                    const vec *uv = p->uv+(2*c*n+i)*GROUPS+j;
                    vec third = dot4(b,df)+(rt*uv[0]-rr*uv[n*GROUPS]);
                    third = third+r[c]*tl-f[c]*rt-t[c]*rf+(r[c]+r[c])*tf;
                    const vec v1 = ri*dot4(t,l[c+1]), v3 = ri3*third, v5 = 3.0*r[c]*bf*ri3*ri*ri;
                    #pragma GCC unroll 8
                    for (int lane = 0; lane < 4 && lane < live; ++lane) {
                        const int64_t pos = (3*target[4*j+lane]+c)*n+i;
                        g1[pos] = v1[lane];
                        g3[pos] = v3[lane];
                        g5[pos] = v5[lane];
                        if (f0) f0[pos] = f[c][lane];
                    }
                }
            } else if (slp) {
                vec cross[3], phi[3];
                for (int c = 0; c < 3; ++c) {
                    const int u = (c+1)%3, v = (c+2)%3;
                    cross[c] = r[u]*t[v]-r[v]*t[u];
                    f[c] += l[0][c];
                    phi[c] = base[(3+c)*n*GROUPS];
                }
                store_targets(g1+out,n,live,ri*(dot4(cross,f)-dot4(t,l[1])));
                store_targets(g3+out,n,live,ri3*dot4(b,phi));
            } else {
                store_targets(g1+out,traces*n,live,ri*dot4(t,l[0]));
                store_targets(g3+out,traces*n,live,ri3*dot4(b,f));
                if (traces == 4) {
                    const vec d = base[3*n*GROUPS];
                    const vec left[3][3] = {{d,-f[2],f[1]}, {f[2],d,-f[0]}, {-f[1],f[0],d}};
                    for (int c = 1; c < 4; ++c) {
                        store_targets(g1+out+c*n,4*n,live,ri*dot4(t,l[c]));
                        store_targets(g3+out+c*n,4*n,live,ri3*dot4(b,left[c-1]));
                    }
                }
            }
        }
    }
}


int qa16_x86_dlp_translate_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                                const double *dsxbd, const double *basis, const double *a,
                                double *g1, double *g3, double *gas, double complex *work, double *f0)
{
    (void)work;
    edge_panel p;
    if (m <= 0) return 0;
    if (prepare_panel(&p,nbd,basis,a,1,3,NULL,NULL)) return 1;
    for (int64_t j = 0; j < m; j += BATCH) {
        const int count = m-j < BATCH ? (int)(m-j) : BATCH;
        project_batch(&p,count,tx+3*j,gas+j);
        if (nbd) edge_terms(&p,count,tx+3*j,sxbd,dsxbd,g1+j*nbd,g3+j*nbd,NULL,
                            f0 ? f0+3*j*nbd : NULL,1,0,0);
    }
    free(p.storage);
    return 0;
}

int qa16_x86_slp_translate_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                                const double *dsxbd, const double *basis, const double *values,
                                const double *d, const double *g, double *g1, double *g3, double *gas,
                                double complex *work, double *f0)
{
    (void)work;
    edge_panel p;
    if (m <= 0) return 0;
    if (prepare_panel(&p,nbd,basis,d,1,3,values,g)) return 1;
    for (int64_t j = 0; j < m; j += BATCH) {
        const int count = m-j < BATCH ? (int)(m-j) : BATCH;
        project_batch(&p,count,tx+3*j,gas+j);
        if (nbd) edge_terms(&p,count,tx+3*j,sxbd,dsxbd,g1+j*nbd,g3+j*nbd,NULL,
                            f0 ? f0+3*j*nbd : NULL,1,1,0);
    }
    free(p.storage);
    return 0;
}

int qa16_x86_slpn_translate_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                                 const double *dsxbd, const double *basis, const double *a,
                                 double *g1, double *g3, double *gas, double complex *work, double *f0)
{
    (void)work;
    edge_panel p;
    if (m <= 0) return 0;
    if (prepare_panel(&p,nbd,basis,a,1,4,NULL,NULL)) return 1;
    for (int64_t j = 0; j < m; j += BATCH) {
        const int count = m-j < BATCH ? (int)(m-j) : BATCH;
        project_batch(&p,count,tx+3*j,gas+4*j);
        if (nbd) edge_terms(&p,count,tx+3*j,sxbd,dsxbd,g1+4*j*nbd,g3+4*j*nbd,NULL,
                            f0 ? f0+4*j*nbd : NULL,4,0,0);
    }
    free(p.storage);
    return 0;
}

/* DLPn needs J.r and J.t for unswapped edges. Project the high-degree
 * Jacobian on the edge point and tangent once per panel. Raise the
 * displacement degree by one to include -J.tx in J.r. */
static void dlpn_project_maps(edge_panel *p, const double *y, const double *t)
{
    const int n = p->rows;
    for (int c = 0; c < 3; ++c) {
        const double *jx = p->map+3*(c+1)*MODES*n, *jy = jx+MODES*n, *jz = jy+MODES*n;
        double *u = p->projected+c*(RADIAL+MODES)*n, *v = u+RADIAL*n;
        for (int k = 0; k < MODES; ++k)
            for (int i = 0; i < n; ++i) {
                const int j = k*n+i;
                u[j] = jx[j]*y[3*i]+jy[j]*y[3*i+1]+jz[j]*y[3*i+2];
                v[j] = jx[j]*t[3*i]+jy[j]*t[3*i+1]+jz[j]*t[3*i+2];
            }
        memset(u+MODES*n,0,(RADIAL-MODES)*n*sizeof(double));
        /* The transpose of the harmonic gradient maps degree l-1 to l.
         * The extra l/(l+1) accounts for the second translation pass. */
        for (int l = 1; l <= ORDER-SPLIT; ++l) {
            const int d = l-1;
            const double scale = (double)l/((l+1)*(2*l-1));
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
}

int qa16_x86_dlpn_translate_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                                 const double *dsxbd, const double *basis, const double *a, double *g1,
                                 double *g3, double *g5, double *gas, double complex *work, double *f0,
                                 const int64_t *ssq_id, const double *ssq_weights, const double *ssq_linear,
                                 double *ssq_sum)
{
    (void)work;
    edge_panel p;
    if (m <= 0) return 0;
    if (prepare_panel(&p,nbd,basis,a,4,3,NULL,NULL)) return 1;
    if (nbd) dlpn_project_maps(&p,sxbd,dsxbd);
    /* Queue target IDs by the three GL16 SSQ edge flags. Keep the
     * original indices for weights and outputs, including short tails. */
    const int grouped = ssq_sum && nbd == 48;
    int64_t pending[8][BATCH];
    int fill[8] = {0};
    for (int64_t j = 0, tail = 0; j < m || tail < 8;) {
        int mask = 0;
        if (j < m) {
            if (grouped)
                for (int e = 0; e < 3; ++e) mask |= (ssq_id[3*j+e] != 0) << e;
            pending[mask][fill[mask]++] = j++;
            if (fill[mask] != BATCH) continue;
        } else {
            mask = tail++;
            if (!fill[mask]) continue;
        }
        const int count = fill[mask], n = p.rows;
        const int64_t *target = pending[mask];
        fill[mask] = 0;
        double xyz[3*BATCH], angular[4*BATCH];
        for (int t = 0; t < count; ++t)
            memcpy(xyz+3*t,tx+3*target[t],3*sizeof(double));
        project_batch(&p,count,xyz,angular);
        for (int t = 0; t < count; ++t)
            memcpy(gas+4*target[t],angular+4*t,4*sizeof(double));
        /* Other rules keep their original consecutive batches. */
        if (ssq_sum && !grouped)
            for (int t = 0; t < count; ++t)
                for (int e = 0; e < 3; ++e)
                    if (ssq_id[3*target[t]+e]) mask |= 1 << e;
        const int edges = mask && mask != 7 && n%3 == 0 ? 3 : 1, rows = n/edges;
        for (int e = 0; e < edges; ++e) {
            const int off = e*rows;
            for (int c = 0; c < 3; ++c) {
                vec *uv = p.uv+(2*c*n+off)*GROUPS;
                if (mask && (edges == 1 || (mask & (1 << e)))) {
                    /* For GL16 the high field is divergence-free. Accumulate
                     * -Jxx-Jyy into Jzz, leaving its low field in place. */
                    for (int k = 0; k < 3; ++k) {
                        if (grouped && c == 2 && k == 2) continue;
                        const double *map = p.map+(3*(c+1)+k)*MODES*n+off;
                        vec *dst = p.field+((4*k+c+1)*n+off)*GROUPS;
                        if (grouped && c == k) {
                            vec *zz = p.field+(11*n+off)*GROUPS;
                            target_product(rows,MODES,map,n,p.modes,uv,0);
                            for (int i = 0; i < rows*GROUPS; ++i) {
                                dst[i] += uv[i];
                                zz[i] -= uv[i];
                            }
                        } else {
                            target_product(rows,MODES,map,n,p.modes,dst,1);
                        }
                    }
                    memset(uv,0,rows*GROUPS*sizeof(vec));
                    memset(uv+n*GROUPS,0,rows*GROUPS*sizeof(vec));
                } else {
                    const double *u = p.projected+c*(RADIAL+MODES)*n+off;
                    target_product(rows,RADIAL,u,n,p.modes,uv,0);
                    target_product(rows,MODES,u+RADIAL*n,n,p.modes,uv+n*GROUPS,0);
                }
            }
        }
        /* SSQ positions are independent in each lane. Missing roots use
         * zero weights and never index another target's correction. */
        if (ssq_sum) {
            const int gl = nbd/3;
            for (int t = 0; 4*t < count; ++t) {
                const int live = count-4*t < 4 ? count-4*t : 4;
                const int64_t *ids = target+4*t;
                vec sum[3], l[3];
                for (int k = 0; k < 3; ++k) l[k] = p.linear[k*GROUPS+t];
                for (int c = 0; c < 3; ++c) {
                    vec w[3] = {0};
                    for (int lane = 0; lane < live; ++lane)
                        for (int k = 0; k < 3; ++k)
                            w[k][lane] = ssq_linear[9*ids[lane]+3*c+k];
                    sum[c] = dot4(l,w);
                }
                for (int e = 0; e < 3 && gl; ++e) {
                    if (!(mask & (1 << e))) continue;
                    const double *w[4] = {0};
                    int active = 0;
                    for (int lane = 0; lane < live; ++lane) {
                        const int64_t id = ssq_id[3*ids[lane]+e];
                        if (id) {
                            w[lane] = ssq_weights+(id-1)*12*gl;
                            active = 1;
                        }
                    }
                    if (!active) continue;
                    for (int k = 0; k < 3; ++k) {
                        const vec *f = p.field+(4*k*n+e*gl)*GROUPS+t;
                        vec v[3] = {0}, dv[3] = {0};
                        for (int i = 0; i < gl; ++i) {
                            vec weight[4] = {0};
                            for (int lane = 0; lane < 4; ++lane) {
                                if (!w[lane]) continue;
                                for (int c = 0; c < 4; ++c)
                                    weight[c][lane] = w[lane][(3*c+k)*gl+i];
                            }
                            for (int c = 0; c < 3; ++c) {
                                v[c] += f[i*GROUPS]*weight[c+1];
                                dv[c] += f[((c+1)*n+i)*GROUPS]*weight[0];
                            }
                        }
                        for (int c = 0; c < 3; ++c) sum[c] = sum[c]+v[c]+dv[c];
                    }
                }
                for (int lane = 0; lane < live; ++lane)
                    for (int c = 0; c < 3; ++c) ssq_sum[3*ids[lane]+c] = sum[c][lane];
            }
        }
        if (nbd) edge_terms(&p,count,xyz,sxbd,dsxbd,g1,g3,g5,f0,1,0,target);
    }
    free(p.storage);
    return 0;
}


int qa16_x86_dlpnn_translate_edge(int64_t m, const double *tx, int64_t nbd, const double *basis,
                                  const double *a, const double *la, const double *mu, double *line, double *gas)
{
    edge_panel p;
    if (m <= 0) return 0;
    if (prepare_panel(&p,nbd,basis,a,10,3,NULL,NULL)) return 1;
    const int x[6] = {DX,DX,DX,DY,DY,DZ}, y[6] = {DX,DY,DZ,DY,DZ,DZ};
    for (int64_t j = 0; j < m; j += BATCH) {
        const int count = m-j < BATCH ? (int)(m-j) : BATCH;
        project_batch(&p,count,tx+3*j,gas+10*j);
        for (int t = 0; 4*t < count; ++t) {
            const int live = count-4*t;
            const int64_t first = j+4*t;
            vec l[10][3], w[10][3], sum[6];
            for (int s = 0; s < 10; ++s)
                for (int c = 0; c < 3; ++c) {
                    l[s][c] = p.linear[(3*s+c)*GROUPS+t];
                    w[s][c] = load_targets(la+30*first+3*s+c,30,live);
                }
            for (int k = 0; k < 6; ++k) {
                const int s = k+DXX, u = x[k], v = y[k];
                sum[k] = dot4(w[0],l[s])+dot4(w[s],l[0])+dot4(w[u],l[v])+dot4(w[v],l[u]);
            }
            /* Reconstruct the seven dependent fields in registers. Each
             * target accumulates its four product-rule terms in node order. */
            for (int i = 0; i < nbd; ++i) {
                vec f[10][3];
                const double *src = mu+30*(first*nbd+i);
                for (int s = 0; s < 10; ++s) {
                    for (int c = 0; c < offsets[s+1]-offsets[s]; ++c)
                        f[s][c] = p.field[((10*c+s)*nbd+i)*GROUPS+t];
                    for (int c = 0; c < 3; ++c)
                        w[s][c] = load_targets(src+3*s+c,30*nbd,live);
                }
                f[DZ][2] = -f[DX][0]-f[DY][1];
                f[DXZ][2] = -f[DXX][0]-f[DXY][1];
                f[DYZ][2] = -f[DXY][0]-f[DYY][1];
                f[DYZ][1] = f[DXX][2]+f[DYY][2]-f[DXZ][0];
                for (int c = 0; c < 3; ++c) f[DZZ][c] = -f[DXX][c]-f[DYY][c];
                for (int k = 0; k < 6; ++k) {
                    const int s = k+DXX, u = x[k], v = y[k];
                    sum[k] += dot4(w[0],f[s]);
                    sum[k] += dot4(w[s],f[0]);
                    sum[k] += dot4(w[u],f[v]);
                    sum[k] += dot4(w[v],f[u]);
                }
            }
            for (int k = 0; k < 6; ++k) store_targets(line+6*first+k,6,live,sum[k]);
        }
    }
    free(p.storage);
    return 0;
}

typedef qa16_x86_complex4 vector_complex;

/* One lane per target. Pack value and derivative harmonics once for use by
 * all quaternion components and both pairs of a gradient contraction. */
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

static inline void accumulate_omega(omega_row range, const vector_complex *h, const vector_complex weight[4],
                                    int slp, vec sum[SOURCES][4])
{
    for (int i = range.start; i < range.end; ++i) {
        const omega_term term = terms[i];
        const vector_complex mode = h[term.mode];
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

static inline void store_omega(int64_t m, int count, double *omega, vec sum[SOURCES][4])
{
    const __m256d negative = _mm256_set1_pd(-0.0);
    const __m256i mask = _mm256_setr_epi64x(-1, -(count > 1), -(count > 2), -(count > 3));
    for (int c = 0; c < 4; ++c) {
        double *target = omega+c*SOURCES*m;
        for (int source = 0; source < SOURCES; ++source) {
            const __m256d value = c ? _mm256_xor_pd(sum[source][c],negative) : sum[source][c];
            if (count == 4) _mm256_storeu_pd(target+source*m,value);
            else _mm256_maskstore_pd(target+source*m,mask,value);
        }
    }
}

void qa16_x86_omegasdlp(int64_t m, const double *tx, const double complex *moments, double *omega,
                       int32_t slp, int32_t gradient)
{
    pthread_once(&omega_tables_once,make_omega_tables);
    const int slots = gradient ? 4 : 1, outputs = gradient ? 3 : 1;
    const int stride = slots*4*COEFFICIENTS;
    for (int64_t start = 0; start < m; start += 4) {
        const int count = m-start < 4 ? (int)(m-start) : 4;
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
                    accumulate_omega(range,h[hs],weight,slp,sum);
                }
            }
            store_omega(m,count,omega+(int64_t)output*4*SOURCES*m+start,sum);
        }
    }
}

/* The harmonic product has three fields per set, with real and imaginary
 * orders interleaved. Each vector samples the same order at four targets. */
static inline vector_complex edge_order(const double *base, int stride, int count, int l, int p)
{
    if (p > l) return (vector_complex){0};
    const double *v = base+l*l-1+(p ? 2*p-1 : 0);
    return (vector_complex){load_targets(v,stride,count),p ? load_targets(v+1,stride,count) : _mm256_setzero_pd()};
}

/* Apply the transposed derivative stencil to H^T W. The real order-zero
 * row combines both conjugate orders. Global x is the harmonic polar axis. */
static inline void edge_moment(const double *base, int width, int stride, int count, int l, int p, vector_complex w[4])
{
    const double axial = sqrt((l-p)*(l+p)), up = (p ? 0.5 : 1)*sqrt((l-p)*(l-p-1));
    const double down = 0.5*sqrt((l+p)*(l+p-1));
    vector_complex dx[3], dy[3], dz[3];
    for (int c = 0; c < 3; ++c) {
        const double *v = base+c*width;
        const vector_complex lo = p ? edge_order(v,stride,count,l-1,p-1) : (vector_complex){0};
        const vector_complex mid = edge_order(v,stride,count,l-1,p);
        const vector_complex hi = edge_order(v,stride,count,l-1,p+1);
        dx[c] = (vector_complex){axial*mid.re,axial*mid.im};
        dy[c] = (vector_complex){up*hi.re-down*lo.re,up*hi.im-down*lo.im};
        dz[c] = (vector_complex){-(up*hi.im+down*lo.im),up*hi.re+down*lo.re};
    }
    w[0] = (vector_complex){dx[0].re+dy[1].re+dz[2].re,dx[0].im+dy[1].im+dz[2].im};
    w[1] = (vector_complex){dy[2].re-dz[1].re,dy[2].im-dz[1].im};
    w[2] = (vector_complex){dz[0].re-dx[2].re,dz[0].im-dx[2].im};
    w[3] = (vector_complex){dx[1].re-dy[0].re,dx[1].im-dy[0].im};
}

/* Columns are (value,x,y,z) per target. Keep the two degree-one
 * moments from the line and solid-angle terms, and fill degrees 2:16. */
void qa16_x86_dlp_edge_moments(int64_t ncol, const double *restrict product, double complex *restrict moments)
{
    for (int64_t first = 0; first < ncol; first += 16)
        for (int slot = 0; slot < 4 && first+slot < ncol; ++slot) {
            const int64_t col = first+slot;
            const int count = ncol-col >= 16 ? 4 : (int)(ncol-col+3)/4;
            for (int l = 2; l <= ORDER; ++l)
                for (int p = 0; p <= l; ++p) {
                    vector_complex w[4];
                    edge_moment(product+3*H*col,H,12*H,count,l,p,w);
                    double *dst = (double *)(moments+4*(col*COEFFICIENTS+harmonic_index(l,l-p)));
                    // Transpose two components at a time into Fortran complex rows.
                    for (int c = 0; c < 4; c += 2) {
                        vec x = w[c].re, y = p ? w[c].im : _mm256_setzero_pd();
                        vec z = w[c+1].re, v = p ? w[c+1].im : _mm256_setzero_pd();
                        vec a = _mm256_unpacklo_pd(x,y), b = _mm256_unpackhi_pd(x,y);
                        vec u = _mm256_unpacklo_pd(z,v), s = _mm256_unpackhi_pd(z,v);
                        const int ld = 32*COEFFICIENTS;
                        _mm256_storeu_pd(dst+2*c,_mm256_permute2f128_pd(a,u,0x20));
                        if (count > 1) _mm256_storeu_pd(dst+2*c+ld,_mm256_permute2f128_pd(b,s,0x20));
                        if (count > 2) _mm256_storeu_pd(dst+2*c+2*ld,_mm256_permute2f128_pd(a,u,0x31));
                        if (count > 3) _mm256_storeu_pd(dst+2*c+3*ld,_mm256_permute2f128_pd(b,s,0x31));
                    }
                }
        }
}

/* Pair the signed orders p-r and p+r for each DLP column, as in the
 * NEON transpose. At order 16 the 5900 updates use 171 single modes
 * and 308 distinct pairs. SLP shares these modes for degrees 1 through 16. */
enum { DLPN_MODES = 171+308 };
typedef struct { uint16_t col, mode; } dlpn_term;
typedef struct { int a, b; double re, im, second; } dlpn_mode;
static dlpn_term dlpn_terms[OMEGA_TERMS];
static dlpn_mode dlpn_modes[DLPN_MODES];
static int dlpn_offset[COEFFICIENTS+1];
// Matrix assembly and DLPnn retain the original table and displacement layout.
static int imag_only[COEFFICIENTS];
static dlpn_term apply_terms[OMEGA_TERMS];

// The two lowered DLPnn translations also retain the order-zero column.
static dlpn_term dlpnn_terms[OMEGA_TERMS];
static int dlpnn_offset[COEFFICIENTS], dlpnn_end[COEFFICIENTS];
static double dlpnn_scale[DLPN_MODES];

static pthread_once_t dlpn_once = PTHREAD_ONCE_INIT;

static void make_dlpn_tables(void)
{
    pthread_once(&omega_tables_once,make_omega_tables);
    int entry = 0, modes = 0, lower = 0;
    for (int l = 1; l <= ORDER; ++l)
        for (int r = l; r >= 0; --r) {
            const int row = harmonic_index(l,l-r);
            dlpn_offset[row] = entry;
            int full = entry, tail = 0;
            dlpn_term imag[ORDER];
            dlpnn_offset[row] = lower;
            for (int d = 0; d <= ORDER-l; ++d) {
                if (l+d == ORDER-1) dlpnn_end[row] = lower;  // stop one degree earlier for I0
                if (l+d < ORDER && r <= d)
                    dlpnn_terms[lower++] = (dlpn_term){harmonic_index(l+d,0),DLPN_MODES+harmonic_index(d,r)};
                for (int p = r > d ? r-d : 1; p <= r+d; ++p) {
                    const int q = abs(p-r), a = harmonic_index(d,q);
                    // Negative orders conjugate the mode with parity (-1)^q.
                    const double re = p < r && q%2 ? dlp_mode_factor[a] : -dlp_mode_factor[a];
                    const double im = p < r && !(q%2) ? -dlp_mode_factor[a] : dlp_mode_factor[a];
                    const int b = r && p+r <= d ? harmonic_index(d,p+r) : 0;
                    const double second = b ? (r%2 ? -dlp_mode_factor[b] : dlp_mode_factor[b]) : 0;
                    int i = 0;
                    while (i < modes && (dlpn_modes[i].a != a || dlpn_modes[i].b != b || dlpn_modes[i].re != re ||
                           dlpn_modes[i].im != im || dlpn_modes[i].second != second)) ++i;
                    if (i == modes) {
                        assert(i < DLPN_MODES);
                        dlpnn_scale[modes] = d+1;
                        dlpn_modes[modes++] = (dlpn_mode){a,b,re,im,second};
                    }
                    dlpn_terms[entry++] = (dlpn_term){harmonic_index(l+d-1,p-1),i};
                    // A lone order-zero displacement multiplies only Im(moment).
                    if (p == r && !b) imag[tail++] = dlpn_terms[entry-1];
                    else apply_terms[full++] = dlpn_terms[entry-1];
                    if (l+d < ORDER) dlpnn_terms[lower++] = (dlpn_term){harmonic_index(l+d,p),i};
                }
            }
            imag_only[row] = full;
            memcpy(apply_terms+full,imag,tail*sizeof(*imag));
        }
    assert(lower <= OMEGA_TERMS);
    assert(modes == DLPN_MODES && entry == 5900);
    dlpn_offset[COEFFICIENTS] = entry;
}

/* W_c = T^T I_c + (dT/dx_c)^T I_0. Keep four targets per vector and
 * reuse the paired value modes across all three derivative axes. */
void qa16_x86_dlpn_backward(int64_t m, const double *tx, const double complex *restrict moments,
                           double *restrict output, const _Bool *apply)
{
    const int fast = apply && *apply;
    pthread_once(&dlpn_once,make_dlpn_tables);
    const dlpn_term *terms = fast ? apply_terms : dlpn_terms;
    const int *split = fast ? imag_only : dlpn_offset+1;
    const int stride = 16*COEFFICIENTS;  // 4 complex components times 4 sets
    for (int64_t start = 0; start < m; start += 4) {
        const int count = m-start < 4 ? (int)(m-start) : 4;
        vector_complex h[4][COEFFICIENTS];
        if (fast) qa16_x86_backward_harmonics(count,tx+3*start,ORDER-1,1,h);
        else displacement_vectors(count,4,ORDER-1,tx+3*start,h);
        _Alignas(64) vector_complex modes[2][DLPN_MODES];
        for (int axis = 1; axis <= 3; ++axis) {
            __m256d sum[SOURCES][4] = {0};
            // Slot 0 holds the value modes. Only slot 1 changes with the axis.
            for (int t = axis == 1 ? 0 : 1; t < 2; ++t) {
                const vector_complex *z = h[t ? axis : 0];
                for (int i = 0; i < DLPN_MODES; ++i) {
                    const dlpn_mode v = dlpn_modes[i];
                    modes[t][i].re = v.re*z[v.a].re+v.second*z[v.b].re;
                    modes[t][i].im = v.im*z[v.a].im+v.second*z[v.b].im;
                }
            }
            for (int row = 1; row < COEFFICIENTS; ++row) {
                const int complex_moment = rows[row].complex_moment;
                const double complex *src = moments+stride*start+4*row;
                vector_complex w[4][2];
                const double scale = dlp_row_factor[row];
                for (int k = 0; k < 4; ++k)
                    for (int t = 0; t < 2; ++t) {
                        const double *v = (const double *)(src+(t ? 0 : axis*4*COEFFICIENTS)+k);
                        w[k][t].re = load_targets(v,2*stride,count)*scale;
                        w[k][t].im = load_targets(v+1,2*stride,count)*scale;
                    }
                #pragma GCC unroll 2
                for (int e = dlpn_offset[row]; e < split[row]; ++e) {
                    const int i = terms[e].mode, col = terms[e].col;
                    for (int k = 0; k < 4; ++k) {
                        vec v = sum[col][k];
                        for (int t = 0; t < 2; ++t) {
                            v = _mm256_fmadd_pd(modes[t][i].im,w[k][t].re,v);
                            if (complex_moment) v = _mm256_fmadd_pd(modes[t][i].re,w[k][t].im,v);
                        }
                        sum[col][k] = v;
                    }
                }
                for (int e = split[row]; e < dlpn_offset[row+1]; ++e) {
                    const int i = terms[e].mode, col = terms[e].col;
                    for (int k = 0; k < 4; ++k) {
                        vec v = _mm256_fmadd_pd(modes[0][i].re,w[k][0].im,sum[col][k]);
                        sum[col][k] = _mm256_fmadd_pd(modes[1][i].re,w[k][1].im,v);
                    }
                }
            }
            for (int k = 0; k < SOURCES; ++k)
                for (int c = 0; c < 4; ++c) sum[k][c] *= dlp_col_factor[k];
            store_omega(m,count,output+start+4*SOURCES*m*(axis-1),sum);
        }
    }
}

/* Fuse the edge moments into backward LocLoc. SLP shares the displacement
 * and alpha product with chi, including the swapped-edge correction. */
static inline __attribute__((always_inline))
void edge_translate(int64_t m, const double *tx, const double *product, const double complex *low,
                    double *alpha, double *chi, int fast)
{
    pthread_once(&dlpn_once,make_dlpn_tables);
    const dlpn_term *terms = fast ? apply_terms : dlpn_terms;
    const int *split = fast ? imag_only : dlpn_offset+1;
    const int sets = chi ? 2 : 1, width = chi ? (ORDER+1)*(ORDER+1)-1 : H, stride = sets*3*width;
    for (int64_t start = 0; start < m; start += 4) {
        const int count = m-start < 4 ? (int)(m-start) : 4;
        const double *base = product+stride*start;
        vector_complex h[4][COEFFICIENTS];
        _Alignas(64) vector_complex modes[DLPN_MODES];
        __m256d sum[sets][SOURCES][4];
        memset(sum[0],0,sizeof(sum[0]));
        if (fast) qa16_x86_backward_harmonics(count,tx+3*start,ORDER-2+sets,0,h);
        else displacement_vectors(count,1,ORDER-2+sets,tx+3*start,h);
        for (int i = 0; i < DLPN_MODES; ++i) {
            const dlpn_mode v = dlpn_modes[i];
            modes[i].re = v.re*h[0][v.a].re+v.second*h[0][v.b].re;
            modes[i].im = v.im*h[0][v.a].im+v.second*h[0][v.b].im;
        }

        // Only chi has a constant moment. It is real and reaches degree 16.
        if (chi) {
            vec w[4];
            for (int c = 0; c < 4; ++c)
                w[c] = load_targets((const double *)(low+12*(2*start+1)+c),48,count);
            for (int n = 1; n <= ORDER; ++n)
                for (int p = 1; p <= n; ++p) {
                    const int i = harmonic_index(n,p), k = harmonic_index(n-1,p-1);
                    const vec z = h[0][i].im*dlp_mode_factor[i];
                    for (int c = 0; c < 4; ++c) sum[1][k][c] = z*w[c];
                }
        }
        for (int l = 1; l <= ORDER; ++l) {
            for (int p = 0; p <= l; ++p) {
                const int row = harmonic_index(l,l-p);
                vector_complex w[2][4];
                for (int s = 0; s < sets; ++s) {
                    if (l == 1) {
                        const double complex *v = low+12*(sets*start+s)+4*row;
                        for (int c = 0; c < 4; ++c) w[s][c] = moment_vector(v+c,count,12*sets,p);
                    } else {
                        edge_moment(base+s*3*width,width,stride,count,l,p,w[s]);
                    }
                    if (s) {
                        for (int c = 0; c < 3; ++c) {
                            const vector_complex value = edge_order(base+c*width,stride,count,l,p);
                            w[s][c+1].re -= value.re;
                            w[s][c+1].im -= value.im;
                        }
                    }
                    const double scale = s ? slp_row_factor[row] : dlp_row_factor[row];
                    for (int c = 0; c < 4; ++c) {
                        w[s][c].re *= scale;
                        w[s][c].im *= scale;
                    }
                }
                // Alpha and chi share the signed modes and one traversal of the row.
                #pragma GCC unroll 12
                for (int e = dlpn_offset[row]; e < split[row]; ++e) {
                    const dlpn_term t = terms[e];
                    const vector_complex z = modes[t.mode];
                    for (int s = 0; s < sets; ++s)
                        for (int c = 0; c < 4; ++c) {
                            vec x = _mm256_fmadd_pd(z.im,w[s][c].re,sum[s][t.col][c]);
                            if (p) x = _mm256_fmadd_pd(z.re,w[s][c].im,x);
                            sum[s][t.col][c] = x;
                        }
                }
                for (int e = split[row]; e < dlpn_offset[row+1]; ++e) {
                    const dlpn_term t = terms[e];
                    const vec z = modes[t.mode].re;
                    for (int s = 0; s < sets; ++s)
                        for (int c = 0; c < 4; ++c)
                            sum[s][t.col][c] = _mm256_fmadd_pd(z,w[s][c].im,sum[s][t.col][c]);
                }
            }
        }
        for (int s = 0; s < sets; ++s) {
            for (int k = 0; k < SOURCES; ++k)
                for (int c = 0; c < 4; ++c)
                    sum[s][k][c] *= s ? slp_col_factor[k] : dlp_col_factor[k];
            store_omega(m,count,(s ? chi : alpha)+start,sum[s]);
        }
    }
}

void qa16_x86_dlp_edge_translate(int64_t m, const double *tx, const double *product, const double complex *low,
                                  double *omega, const _Bool *apply)
{
    edge_translate(m,tx,product,low,omega,NULL,apply && *apply);
}

void qa16_x86_slp_edge_translate(int64_t m, const double *tx, const double *product, const double complex *low,
                                  double *alpha, double *chi, const _Bool *apply)
{
    edge_translate(m,tx,product,low,alpha,chi,apply && *apply);
}

/* Backward LocLoc with the output degree lowered by one or two. Keep
 * order zero and both complex parts for the Cartesian derivative stencils. */
typedef struct { __m256d re[4], im[4]; } dlpnn_sum;
// The first letter selects the moment part, the second the output part.
typedef struct { __m256d rr, ir, ri, ii; } dlpnn_mode;

// The p-2 stencil reaches -1 at p=1. Only the real part changes sign.
static inline vec dlpnn_part(const dlpnn_sum *s, int n, int p, int c, int real_part)
{
    if (n < 1 || abs(p) > n) return _mm256_setzero_pd();
    const dlpnn_sum *v = s+harmonic_index(n,abs(p));
    if (!real_part) return v->im[c];
    return p < 0 ? -v->re[c] : v->re[c];
}

static inline vec dlpnn_first(const dlpnn_sum *s, int n, int p, int c, int axis)
{
    if (axis == 0) return -dlpnn_part(s,n,p,c,0);
    if (axis == 1) return 0.5*(dlpnn_part(s,n,p-1,c,0)-dlpnn_part(s,n,p+1,c,0));
    return 0.5*(dlpnn_part(s,n,p-1,c,1)+dlpnn_part(s,n,p+1,c,1));
}

static inline vec dlpnn_second(const dlpnn_sum *s, int n, int p, int c, int l)
{
    if (l < 3) return -dlpnn_first(s,n,p,c,l);
    if (l == 4) return 0.25*(dlpnn_part(s,n,p-2,c,1)-dlpnn_part(s,n,p+2,c,1));
    const vec ends = dlpnn_part(s,n,p-2,c,0)+dlpnn_part(s,n,p+2,c,0);
    return (l == 3 ? 0.25 : -0.25)*ends-0.5*dlpnn_part(s,n,p,c,0);
}

/* W_uv = T^T I_uv + T_u^T I_v + T_v^T I_u + T_uv^T I_0.
 * Share the four lowered translations across xx, xy, xz, yy, yz, zz.
 * Each lane holds one target throughout the ten moment sets. */
void qa16_x86_dlpnn_backward(int64_t m, const double *tx, const double *product, const double complex *low,
                            double *output)
{
    static const int axes[6][2] = {{0,0},{0,1},{0,2},{1,1},{1,2},{2,2}};
    pthread_once(&dlpn_once,make_dlpn_tables);
    for (int64_t start = 0; start < m; start += 4) {
        const int count = m-start < 4 ? (int)(m-start) : 4;
        vector_complex h[4][COEFFICIENTS];
        _Alignas(64) dlpnn_sum lower[4][SOURCES];
        _Alignas(64) vector_complex paired[DLPN_MODES];
        _Alignas(64) dlpnn_mode modes[DLPN_MODES+SOURCES];
        displacement_vectors(count,1,ORDER-1,tx+3*start,h);
        for (int set = 0; set < 10; ++set) {
            const int order = set == 0 ? 2 : set < 4 ? 1 : 0;
            // All six Hessian entries share the value modes. Ix, Iy, Iz
            // also share the same first-derivative weights.
            if (set < 2) {
                for (int i = 0; i < DLPN_MODES; ++i) {
                    const dlpn_mode v = dlpn_modes[i];
                    const vec ar = v.re*h[0][v.a].re, ai = v.im*h[0][v.a].im;
                    const vec br = v.second*h[0][v.b].re, bi = v.second*h[0][v.b].im;
                    if (set == 0) paired[i] = (vector_complex){ar+br,ai+bi};
                    // Restore one or two degrees to the d! already in the mode.
                    const double d1 = dlpnn_scale[i], f = order == 1 ? d1 : d1*(d1+1);
                    modes[i] = (dlpnn_mode){f*(br-ar),f*(ai-bi),f*(ai+bi),f*(ar+br)};
                }
                // Both signed orders coincide at p=0.
                for (int d = 0; d < ORDER-order; ++d)
                    for (int r = 0; r <= d; ++r) {
                        const int i = harmonic_index(d,r);
                        const double f = (d+1.0)*(order == 1 ? 1.0 : d+2.0)*dlp_mode_factor[i]
                                         *(r == 0 ? 1 : r%2 ? -2 : 2);
                        modes[DLPN_MODES+i] = (dlpnn_mode){f*h[0][i].re,-f*h[0][i].im,{0},{0}};
                    }
            }
            _Alignas(64) __m256d sum[SOURCES][4];
            if (order) memset(lower[set],0,sizeof(lower[set]));
            else memset(sum,0,sizeof(sum));
            const int64_t index = 10*start+set;
            for (int l = 1; l <= ORDER-order; ++l)
                for (int p = 0; p <= l; ++p) {
                    const int row = harmonic_index(l,l-p);
                    vector_complex w[4];
                    if (l == 1) {
                        for (int c = 0; c < 4; ++c)
                            w[c] = moment_vector(low+12*index+4*row+c,count,120,p);
                    } else {
                        edge_moment(product+3*H*index,H,30*H,count,l,p,w);
                    }
                    for (int c = 0; c < 4; ++c) {
                        w[c].re *= dlp_row_factor[row];
                        w[c].im *= dlp_row_factor[row];
                        if (!p) w[c].im = _mm256_setzero_pd();
                    }
                    if (order) {
                        const int end = order == 1 ? dlpnn_offset[row+1] : dlpnn_end[row];
                        #pragma GCC unroll 8
                        for (int i = dlpnn_offset[row]; i < end; ++i) {
                            const dlpn_term t = dlpnn_terms[i];
                            const dlpnn_mode z = modes[t.mode];
                            dlpnn_sum *dst = lower[set]+t.col;
                            for (int c = 0; c < 4; ++c) {
                                const vec re = w[c].re, im = w[c].im;
                                dst->re[c] = _mm256_fmadd_pd(z.ir,im,_mm256_fmadd_pd(z.rr,re,dst->re[c]));
                                dst->im[c] = _mm256_fmadd_pd(z.ii,im,_mm256_fmadd_pd(z.ri,re,dst->im[c]));
                            }
                        }
                    } else {
                        #pragma GCC unroll 8
                        for (int i = dlpn_offset[row]; i < dlpn_offset[row+1]; ++i) {
                            const dlpn_term t = dlpn_terms[i];
                            const vector_complex z = paired[t.mode];
                            for (int c = 0; c < 4; ++c) {
                                vec x = _mm256_fmadd_pd(z.im,w[c].re,sum[t.col][c]);
                                if (p) x = _mm256_fmadd_pd(z.re,w[c].im,x);
                                sum[t.col][c] = x;
                            }
                        }
                    }
                }
            if (order) continue;
            const int l = set-4, u = axes[l][0]+1, v = axes[l][1]+1;
            for (int n = 1; n <= ORDER; ++n)
                for (int p = 1; p <= n; ++p) {
                    const int k = n*(n-1)/2+p-1;
                    for (int c = 0; c < 4; ++c) {
                        const vec cross = dlpnn_first(lower[v],n-1,p,c,u-1)+dlpnn_first(lower[u],n-1,p,c,v-1);
                        sum[k][c] = dlp_col_factor[k]*(sum[k][c]+cross+dlpnn_second(lower[0],n-2,p,c,l));
                    }
                }
            store_omega(m,count,output+4*SOURCES*m*l+start,sum);
        }
    }
}

#pragma GCC pop_options
