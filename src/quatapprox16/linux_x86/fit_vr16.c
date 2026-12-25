/* The order-16 fit on x86-64 with AVX2: matrix products, the quaternion LU, the fit matrix and traces, GMRES. */
#include "vr16.h"

/* ======== Matrix products ======== */

#include <immintrin.h>

/* Column-major C=A*B for the short products in local expansion translation.
 * Their row counts are multiples of four and beta is zero. Larger products
 * are handled by the existing BLAS. */
__attribute__((target("avx2,fma")))
void qa16_x86_gemm(int32_t m, int32_t n, int32_t k, const double *a, int32_t lda, const double *b,
                   int32_t ldb, double *c, int32_t ldc)
{
    int32_t j = 0;
    /* The translation products have short inner dimensions. Four targets
     * reuse each 12-row block with twelve independent FMA accumulators.
     * Each output still visits the inner dimension in ascending order. */
    for (; j+3 < n; j += 4) {
        int32_t i = 0;
        for (; i+11 < m; i += 12) {
            __m256d sums[4][3] = {0};
            for (int32_t p = 0; p < k; ++p) {
                const double *col = a+(int64_t)p*lda+i;
                __m256d x = _mm256_loadu_pd(col);
                __m256d y = _mm256_loadu_pd(col+4);
                __m256d z = _mm256_loadu_pd(col+8);
                for (int t = 0; t < 4; ++t) {
                    __m256d right = _mm256_broadcast_sd(b+(int64_t)(j+t)*ldb+p);
                    sums[t][0] = _mm256_fmadd_pd(x, right, sums[t][0]);
                    sums[t][1] = _mm256_fmadd_pd(y, right, sums[t][1]);
                    sums[t][2] = _mm256_fmadd_pd(z, right, sums[t][2]);
                }
            }
            for (int t = 0; t < 4; ++t)
                for (int r = 0; r < 3; ++r)
                    _mm256_storeu_pd(c+(int64_t)(j+t)*ldc+i+4*r, sums[t][r]);
        }
        for (; i < m; i += 4) {
            __m256d sums[4] = {0};
            for (int32_t p = 0; p < k; ++p) {
                __m256d left = _mm256_loadu_pd(a+(int64_t)p*lda+i);
                for (int t = 0; t < 4; ++t)
                    sums[t] = _mm256_fmadd_pd(left, _mm256_broadcast_sd(b+(int64_t)(j+t)*ldb+p), sums[t]);
            }
            for (int t = 0; t < 4; ++t)
                _mm256_storeu_pd(c+(int64_t)(j+t)*ldc+i, sums[t]);
        }
    }
    for (; j+1 < n; j += 2) {
        for (int32_t i = 0; i < m; i += 4) {
            __m256d first = _mm256_setzero_pd(), second = _mm256_setzero_pd();
            const double *b0 = b+(int64_t)j*ldb, *b1 = b0+ldb;
            for (int32_t p = 0; p < k; ++p) {
                __m256d left = _mm256_loadu_pd(a+(int64_t)p*lda+i);
                first = _mm256_fmadd_pd(left, _mm256_broadcast_sd(b0+p), first);
                second = _mm256_fmadd_pd(left, _mm256_broadcast_sd(b1+p), second);
            }
            _mm256_storeu_pd(c+(int64_t)j*ldc+i, first);
            _mm256_storeu_pd(c+(int64_t)(j+1)*ldc+i, second);
        }
    }
    if (j < n) {
        for (int32_t i = 0; i < m; i += 4) {
            __m256d sum = _mm256_setzero_pd();
            for (int32_t p = 0; p < k; ++p) {
                const __m256d left = _mm256_loadu_pd(a+(int64_t)p*lda+i);
                sum = _mm256_fmadd_pd(left, _mm256_broadcast_sd(b+(int64_t)j*ldb+p), sum);
            }
            _mm256_storeu_pd(c+(int64_t)j*ldc+i, sum);
        }
    }
}

/* ======== The quaternion LU ======== */

#include <immintrin.h>
#include <math.h>
#include <stdlib.h>

/* Compensated residual f-MD*x for fit refinement. Each lane retains the
 * scalar column order, including the FMA product error and TwoSum error. */
__attribute__((target("avx2,fma")))
void qa16_x86_compensated_residual(int64_t n, const double *md, const double *x, double *high)
{
    int64_t i = 0;
    for (; i+3 < n; i += 4) {
        __m256d hi = _mm256_loadu_pd(high+i), lo = _mm256_setzero_pd();
        for (int64_t j = 0; j < n; ++j) {
            const __m256d column = _mm256_loadu_pd(md+j*n+i);
            const __m256d scale = _mm256_set1_pd(-x[j]);
            const __m256d product = _mm256_mul_pd(column, scale);
            const __m256d next = _mm256_add_pd(hi, product);
            const __m256d part = _mm256_sub_pd(next, hi);
            const __m256d sum_error = _mm256_add_pd(_mm256_sub_pd(hi, _mm256_sub_pd(next, part)),
                                                   _mm256_sub_pd(product, part));
            lo = _mm256_add_pd(lo, _mm256_add_pd(_mm256_fmsub_pd(column, scale, product), sum_error));
            hi = next;
        }
        _mm256_storeu_pd(high+i, _mm256_add_pd(hi, lo));
    }
    for (; i < n; ++i) {
        double hi = high[i], lo = 0.0;
        for (int64_t j = 0; j < n; ++j) {
            const double m = -md[j*n+i], product = m*x[j], next = hi+product, part = next-hi;
            const double sum_error = (hi-(next-part))+(product-part);
            lo += fma(m, x[j], -product)+sum_error;
            hi = next;
        }
        high[i] = hi+lo;
    }
}

#pragma GCC push_options
#pragma GCC target("avx2,fma")

/* One quaternion per vector. Each shuffle selects the coefficients of the
 * right operand in the Hamilton product by i, j, or k. */
static inline __m256d multiply_left(const double a[4], __m256d b)
{
    const __m256d i_sign = _mm256_setr_pd(-0.0,0.0,-0.0,0.0);
    const __m256d j_sign = _mm256_setr_pd(-0.0,0.0,0.0,-0.0);
    const __m256d k_sign = _mm256_setr_pd(-0.0,-0.0,0.0,0.0);
    const __m256d b_i = _mm256_xor_pd(_mm256_permute4x64_pd(b,_MM_SHUFFLE(2,3,0,1)),i_sign);
    const __m256d b_j = _mm256_xor_pd(_mm256_permute4x64_pd(b,_MM_SHUFFLE(1,0,3,2)),j_sign);
    const __m256d b_k = _mm256_xor_pd(_mm256_permute4x64_pd(b,_MM_SHUFFLE(0,1,2,3)),k_sign);
    __m256d result = _mm256_mul_pd(_mm256_set1_pd(a[0]),b);
    result = _mm256_add_pd(result,_mm256_mul_pd(_mm256_set1_pd(a[1]),b_i));
    result = _mm256_add_pd(result,_mm256_mul_pd(_mm256_set1_pd(a[2]),b_j));
    return _mm256_add_pd(result,_mm256_mul_pd(_mm256_set1_pd(a[3]),b_k));
}

void qa16_x86_adjoint_update(int32_t n, int32_t first, int32_t count, const double *column,
                             const double *rhs, double *value)
{
    const int64_t plane = (int64_t)n*n;
    __m256d result = _mm256_loadu_pd(value);
    for (int32_t j = first; j < first+count; ++j) {
        const double a[4] = {column[j],-column[plane+j],-column[2*plane+j],-column[3*plane+j]};
        const __m256d b = _mm256_setr_pd(rhs[j],rhs[n+j],rhs[2*(int64_t)n+j],rhs[3*(int64_t)n+j]);
        result = _mm256_sub_pd(result,multiply_left(a,b));
    }
    _mm256_storeu_pd(value,result);
}

typedef struct { __m256d c[4]; } quaternion_batch;

static inline quaternion_batch load_batch(const double *a, int64_t stride, int lanes, __m256i mask)
{
    quaternion_batch value;
    for (int c = 0; c < 4; ++c) {
        const double *p = a+c*stride;
        value.c[c] = lanes == 4 ? _mm256_loadu_pd(p) : _mm256_maskload_pd(p,mask);
    }
    return value;
}

static inline void store_batch(double *a, int64_t stride, int lanes, __m256i mask, quaternion_batch x)
{
    for (int c = 0; c < 4; ++c) {
        if (lanes == 4) _mm256_storeu_pd(a+c*stride,x.c[c]);
        else _mm256_maskstore_pd(a+c*stride,mask,x.c[c]);
    }
}

/* Subtract q*b in Hamilton component order, one RHS per lane. */
static inline quaternion_batch subtract_left(quaternion_batch x, const double q[4], quaternion_batch b)
{
    const __m256d q0 = _mm256_set1_pd(q[0]), q1 = _mm256_set1_pd(q[1]);
    const __m256d q2 = _mm256_set1_pd(q[2]), q3 = _mm256_set1_pd(q[3]);
    for (int c = 0; c < 4; ++c) x.c[c] = _mm256_fnmadd_pd(q0,b.c[c],x.c[c]);
    x.c[0] = _mm256_fmadd_pd(q1,b.c[1],x.c[0]);
    x.c[1] = _mm256_fnmadd_pd(q1,b.c[0],x.c[1]);
    x.c[2] = _mm256_fmadd_pd(q1,b.c[3],x.c[2]);
    x.c[3] = _mm256_fnmadd_pd(q1,b.c[2],x.c[3]);
    x.c[0] = _mm256_fmadd_pd(q2,b.c[2],x.c[0]);
    x.c[1] = _mm256_fnmadd_pd(q2,b.c[3],x.c[1]);
    x.c[2] = _mm256_fnmadd_pd(q2,b.c[0],x.c[2]);
    x.c[3] = _mm256_fmadd_pd(q2,b.c[1],x.c[3]);
    x.c[0] = _mm256_fmadd_pd(q3,b.c[3],x.c[0]);
    x.c[1] = _mm256_fmadd_pd(q3,b.c[2],x.c[1]);
    x.c[2] = _mm256_fnmadd_pd(q3,b.c[1],x.c[2]);
    x.c[3] = _mm256_fnmadd_pd(q3,b.c[0],x.c[3]);
    return x;
}

/* Subtract a*b in left-component order, one panel row per lane. */
static inline quaternion_batch matrix_product(quaternion_batch sum, quaternion_batch a, const double b[4])
{
    const __m256d b0 = _mm256_set1_pd(b[0]), b1 = _mm256_set1_pd(b[1]);
    const __m256d b2 = _mm256_set1_pd(b[2]), b3 = _mm256_set1_pd(b[3]);
    sum.c[0] = _mm256_fnmadd_pd(a.c[0],b0,sum.c[0]);
    sum.c[1] = _mm256_fnmadd_pd(a.c[0],b1,sum.c[1]);
    sum.c[2] = _mm256_fnmadd_pd(a.c[0],b2,sum.c[2]);
    sum.c[3] = _mm256_fnmadd_pd(a.c[0],b3,sum.c[3]);
    sum.c[0] = _mm256_fmadd_pd(a.c[1],b1,sum.c[0]);
    sum.c[1] = _mm256_fnmadd_pd(a.c[1],b0,sum.c[1]);
    sum.c[2] = _mm256_fmadd_pd(a.c[1],b3,sum.c[2]);
    sum.c[3] = _mm256_fnmadd_pd(a.c[1],b2,sum.c[3]);
    sum.c[0] = _mm256_fmadd_pd(a.c[2],b2,sum.c[0]);
    sum.c[1] = _mm256_fnmadd_pd(a.c[2],b3,sum.c[1]);
    sum.c[2] = _mm256_fnmadd_pd(a.c[2],b0,sum.c[2]);
    sum.c[3] = _mm256_fmadd_pd(a.c[2],b1,sum.c[3]);
    sum.c[0] = _mm256_fmadd_pd(a.c[3],b3,sum.c[0]);
    sum.c[1] = _mm256_fmadd_pd(a.c[3],b2,sum.c[1]);
    sum.c[2] = _mm256_fnmadd_pd(a.c[3],b1,sum.c[2]);
    sum.c[3] = _mm256_fnmadd_pd(a.c[3],b0,sum.c[3]);
    return sum;
}

/* ---- Factorization. ----
 * Modulus pivoting, right division by the pivot and panels of eight columns
 * as in quaternion_factor. The working copy is stored by groups of four
 * columns, each a stack of 4x4 quaternion blocks of 64 doubles. A group waits
 * by rows, row i at group+16*i as [component][column], where interchanges,
 * the U12 solve and the trailing update run on whole vectors. Factoring turns
 * its blocks from the diagonal down to columns, column v of block b at
 * group+64*b+16*v as [component][row]. Zeros pad rows and columns to a
 * multiple of four. */
enum { TILE = 3, PRODUCTS = 8, PANEL = 8 };

typedef struct {
    int64_t n, rows, size;  /* order, blocks and doubles per group */
    double *w;              /* working copy */
    double *left;           /* combinations of L21, [block][product][column][4] */
} factor_work;

static inline void transpose4(__m256d r[4])
{
    const __m256d a = _mm256_unpacklo_pd(r[0],r[1]), b = _mm256_unpackhi_pd(r[0],r[1]);
    const __m256d c = _mm256_unpacklo_pd(r[2],r[3]), d = _mm256_unpackhi_pd(r[2],r[3]);
    r[0] = _mm256_permute2f128_pd(a,c,0x20);
    r[1] = _mm256_permute2f128_pd(b,d,0x20);
    r[2] = _mm256_permute2f128_pd(a,c,0x31);
    r[3] = _mm256_permute2f128_pd(b,d,0x31);
}

static inline quaternion_batch load_aligned(const double *p)
{
    return (quaternion_batch){{_mm256_load_pd(p),_mm256_load_pd(p+4),_mm256_load_pd(p+8),_mm256_load_pd(p+12)}};
}

static inline void store_aligned(double *p, quaternion_batch x)
{
    for (int c = 0; c < 4; ++c) _mm256_store_pd(p+4*c,x.c[c]);
}

/* Subtract l(h)*x(h) for h<count from two rows of four columns. The
 * quaternions l(h) are stride apart with components pitch apart. */
static inline __attribute__((always_inline)) void subtract_pair(double *row, const double *l0, const double *l1,
                                                                int64_t stride, int64_t pitch, const double *x, int64_t count)
{
    quaternion_batch a = load_aligned(row), b = load_aligned(row+16);
    for (int64_t h = 0; h < count; ++h, l0 += stride, l1 += stride) {
        const quaternion_batch y = load_aligned(x+16*h);
        a = subtract_left(a,(double[4]){l0[0],l0[pitch],l0[2*pitch],l0[3*pitch]},y);
        b = subtract_left(b,(double[4]){l1[0],l1[pitch],l1[2*pitch],l1[3*pitch]},y);
    }
    store_aligned(row,a);
    store_aligned(row+16,b);
}

/* One real product over a panel: s += a*b or s -= a*b with 4*groups columns
 * in vectors and four rows. Named sums keep the twelve accumulators in registers. */
static inline __attribute__((always_inline)) void tile_product(const int groups, const int subtract,
                                                               const double *restrict a, const double *restrict b,
                                                               __m256d s[4][TILE])
{
    __m256d x0 = s[0][0], x1 = s[1][0], x2 = s[2][0], x3 = s[3][0], y0, y1, y2, y3, z0, z1, z2, z3;
    if (groups > 1) { y0 = s[0][1]; y1 = s[1][1]; y2 = s[2][1]; y3 = s[3][1]; }
    if (groups > 2) { z0 = s[0][2]; z1 = s[1][2]; z2 = s[2][2]; z3 = s[3][2]; }
#define ADD(sum, l) sum = subtract ? _mm256_fnmadd_pd(l,u,sum) : _mm256_fmadd_pd(l,u,sum)
#define ROW(v) \
        u = _mm256_broadcast_sd(b+v); \
        ADD(x##v,x); \
        if (groups > 1) ADD(y##v,y); \
        if (groups > 2) ADD(z##v,z)
    for (int64_t k = 0; k < PANEL; ++k, a += 4*groups, b += 4) {
        const __m256d x = _mm256_load_pd(a);
        const __m256d y = groups > 1 ? _mm256_load_pd(a+4) : x, z = groups > 2 ? _mm256_load_pd(a+8) : x;
        __m256d u;
        ROW(0);
        ROW(1);
        ROW(2);
        ROW(3);
    }
#undef ROW
#undef ADD
    s[0][0] = x0; s[1][0] = x1; s[2][0] = x2; s[3][0] = x3;
    if (groups > 1) { s[0][1] = y0; s[1][1] = y1; s[2][1] = y2; s[3][1] = y3; }
    if (groups > 2) { s[0][2] = z0; s[1][2] = z1; s[2][2] = z2; s[3][2] = z3; }
}

/* C -= L*U for four rows and the given groups of columns, size apart. The
 * eight real products are those of quaternion_solve in orders/vr16.f90,
 * with (a,b,c,d) from L and (w,x,y,z) from U:
 *   P1=(d-c)(y-z), P2=(a+b)(w+x), P3=(a-b)(y+z), P4=(c+d)(w-x),
 *   P5=(b+d)(x+y)/2, P6=(b-d)(x-y)/2, P7=(a+c)(w-z)/2, P8=(a-c)(w+z)/2.
 * L*U is P1-(P5+P6)+(P7+P8), P2-(P5+P6)-(P7+P8), P3+(P5-P6)+(P7-P8) and
 * P4+(P5-P6)-(P7-P8). */
static inline __attribute__((always_inline)) void update_tile(const int groups, const double *restrict right,
                                                              const double *restrict left, double *restrict c, int64_t size)
{
    __m256d half[4][4][TILE], sum[4][TILE];
    for (int p = 0; p < 4; ++p) {
        for (int r = 0; r < 4; ++r)
            for (int g = 0; g < groups; ++g) half[p][r][g] = _mm256_setzero_pd();
        tile_product(groups,0,right+(4+p)*4*groups*PANEL,left+(4+p)*4*PANEL,half[p]);
    }
    for (int r = 0; r < 4; ++r)
        for (int g = 0; g < groups; ++g) {
            const __m256d s = half[0][r][g]+half[1][r][g], u = half[0][r][g]-half[1][r][g];
            const __m256d t = half[2][r][g]+half[3][r][g], v = half[2][r][g]-half[3][r][g];
            half[0][r][g] = s-t;
            half[1][r][g] = s+t;
            half[2][r][g] = u+v;
            half[3][r][g] = u-v;
        }
    for (int p = 0; p < 4; ++p) {
        for (int r = 0; r < 4; ++r)
            for (int g = 0; g < groups; ++g) sum[r][g] = _mm256_load_pd(c+g*size+16*r+4*p);
        tile_product(groups,1,right+p*4*groups*PANEL,left+p*4*PANEL,sum);
        for (int r = 0; r < 4; ++r)
            for (int g = 0; g < groups; ++g)
                _mm256_store_pd(c+g*size+16*r+4*p,p < 2 ? sum[r][g]+half[p][r][g] : sum[r][g]-half[p][r][g]);
    }
}

/* Interchange rows k and pivots[k] of a group stored by rows. */
static inline void swap_rows(double *group, int64_t from, int64_t to, const int32_t *pivots)
{
    for (int64_t k = from; k < to; ++k) {
        double *x = group+16*k, *y = group+16*(int64_t)(pivots[k]-1);
        const quaternion_batch a = load_aligned(x), b = load_aligned(y);
        store_aligned(x,b);
        store_aligned(y,a);
    }
}

/* The same for a group stored by columns. */
static inline void swap_factored(double *group, int64_t from, int64_t to, const int32_t *pivots)
{
    for (int64_t k = from; k < to; ++k) {
        const int64_t p = pivots[k]-1;
        double *x = group+k/4*64+k%4, *y = group+p/4*64+p%4;
        for (int e = 0; e < 64; e += 4) {
            const double t = x[e];
            x[e] = y[e];
            y[e] = t;
        }
    }
}

/* Interchange the rows of one waiting group for the columns [first,first+width)
 * of L and solve L11*U12=A12 in place. */
static inline void solve_upper(const factor_work *f, int64_t first, int64_t width, double *group, const int32_t *pivots)
{
    const double *l = f->w+first/4*f->size;
    double l11[PANEL][PANEL][4], *x = group+16*first;
    for (int64_t r = 1; r < width; ++r)
        for (int64_t h = 0; h < r; ++h)
            for (int c = 0; c < 4; ++c) l11[r][h][c] = l[h/4*f->size+(first+r)/4*64+h%4*16+4*c+r%4];
    swap_rows(group,first,first+width,pivots);
    for (int64_t r = 0; r < width; r += 2) {
        subtract_pair(x+16*r,l11[r][0],l11[r+1][0],4,1,x,r);
        store_aligned(x+16*r+16,subtract_left(load_aligned(x+16*r+16),l11[r+1][r],load_aligned(x+16*r)));
    }
}

/* Apply the group of columns at first to the next group of its panel. */
static void update_panel(const factor_work *f, int64_t first, const int32_t *pivots)
{
    const double *l = f->w+first/4*f->size;
    double *group = f->w+(first/4+1)*f->size;
    solve_upper(f,first,4,group,pivots);
    for (int64_t b = first/4+1; b < f->rows; ++b)
        for (int r = 0; r < 4; r += 2)
            subtract_pair(group+64*b+16*r,l+64*b+r,l+64*b+r+1,16,4,group+16*first,4);
}

/* Apply the panel at first to all columns on its right. */
static void update_trailing(const factor_work *f, int64_t first, const int32_t *pivots)
{
    const int64_t size = f->size, top = first/4+PANEL/4, rows = f->rows;
    const double *l = f->w+first/4*size;
    for (int64_t b = top; b < rows; ++b)
        for (int k = 0; k < PANEL; ++k) {
            const quaternion_batch q = load_aligned(l+k/4*size+64*b+k%4*16);
            double *out = f->left+((b-top)*PRODUCTS*PANEL+k)*4;
            _mm256_store_pd(out,         q.c[3]-q.c[2]);
            _mm256_store_pd(out+4*PANEL, q.c[0]+q.c[1]);
            _mm256_store_pd(out+8*PANEL, q.c[0]-q.c[1]);
            _mm256_store_pd(out+12*PANEL,q.c[2]+q.c[3]);
            _mm256_store_pd(out+16*PANEL,q.c[1]+q.c[3]);
            _mm256_store_pd(out+20*PANEL,q.c[1]-q.c[3]);
            _mm256_store_pd(out+24*PANEL,q.c[0]+q.c[2]);
            _mm256_store_pd(out+28*PANEL,q.c[0]-q.c[2]);
        }

    const __m256d half = _mm256_set1_pd(0.5);
    double right[PRODUCTS*PANEL*4*TILE] __attribute__((aligned(32)));
    for (int64_t j = top; j < rows; ) {
        /* Three groups fill the registers. Split four into two pairs. */
        const int64_t rest = rows-j;
        const int tile = rest == 4 ? 2 : rest < TILE ? (int)rest : TILE, next = 4*tile*PANEL;
        double *c = f->w+j*size;
        for (int g = 0; g < tile; ++g) {
            solve_upper(f,first,PANEL,c+g*size,pivots);
            for (int r = 0; r < PANEL; ++r) {
                const quaternion_batch q = load_aligned(c+g*size+16*(first+r));
                double *out = right+(r*tile+g)*4;
                _mm256_store_pd(out,       q.c[2]-q.c[3]);
                _mm256_store_pd(out+next,  q.c[0]+q.c[1]);
                _mm256_store_pd(out+2*next,q.c[2]+q.c[3]);
                _mm256_store_pd(out+3*next,q.c[0]-q.c[1]);
                _mm256_store_pd(out+4*next,half*(q.c[1]+q.c[2]));
                _mm256_store_pd(out+5*next,half*(q.c[1]-q.c[2]));
                _mm256_store_pd(out+6*next,half*(q.c[0]-q.c[3]));
                _mm256_store_pd(out+7*next,half*(q.c[0]+q.c[3]));
            }
        }
        for (int64_t b = top; b < rows; ++b) {
            const double *left = f->left+(b-top)*4*PRODUCTS*PANEL;
            if (tile == 3) update_tile(3,right,left,c+64*b,size);
            else if (tile == 2) update_tile(2,right,left,c+64*b,size);
            else update_tile(1,right,left,c+64*b,size);
        }
        j += tile;
    }
}

/* Factor the group whose diagonal block starts at row first. The pass for
 * column k finishes column k-1 of L, applies the earlier columns to column k
 * and finds its pivot, the first row of largest modulus. Return -1 when the
 * squared modulus is zero or too close to the ends of the exponent range to
 * order the rows and invert the pivot without scaling. */
static int factor_group(const factor_work *f, int64_t first, int32_t *pivots)
{
    const int64_t block = first/4;
    const int count = f->n-first < 4 ? (int)(f->n-first) : 4;
    double *group = f->w+block*f->size;
    for (int64_t b = block; b < f->rows; ++b)
        for (int c = 0; c < 4; ++c) {
            __m256d t[4];
            for (int r = 0; r < 4; ++r) t[r] = _mm256_load_pd(group+64*b+16*r+4*c);
            transpose4(t);
            for (int v = 0; v < 4; ++v) _mm256_store_pd(group+64*b+16*v+4*c,t[v]);
        }

    const quaternion_batch zero = {{_mm256_setzero_pd(),_mm256_setzero_pd(),_mm256_setzero_pd(),_mm256_setzero_pd()}};
    const __m256d lane = _mm256_setr_pd(0,1,2,3);
    double upper[4][4], inverse[4] = {0};
    for (int k = 0; k <= count; ++k) {
        __m256d best = _mm256_setzero_pd(), at = best;
        for (int64_t b = block; b < f->rows; ++b) {
            double *x = group+64*b;
            if (k) {
                const quaternion_batch a = load_aligned(x+16*(k-1));
                quaternion_batch l = matrix_product(zero,a,inverse);
                if (b == block) {
                    const __m256d below = _mm256_cmp_pd(lane,_mm256_set1_pd(k),_CMP_GE_OQ);
                    for (int c = 0; c < 4; ++c) l.c[c] = _mm256_blendv_pd(a.c[c],l.c[c],below);
                }
                store_aligned(x+16*(k-1),l);
            }
            if (k == count) continue;
            quaternion_batch a = load_aligned(x+16*k);
            __m256d sum = _mm256_setzero_pd();
            if (b == block) {
                /* U in row order, each row applied only to the rows below it. */
                for (int h = 0; h < k; ++h) {
                    for (int c = 0; c < 4; ++c) upper[h][c] = a.c[c][h];
                    const quaternion_batch next = matrix_product(a,load_aligned(x+16*h),upper[h]);
                    const __m256d below = _mm256_cmp_pd(lane,_mm256_set1_pd(h),_CMP_GT_OQ);
                    for (int c = 0; c < 4; ++c) a.c[c] = _mm256_blendv_pd(a.c[c],next.c[c],below);
                }
                for (int c = 0; c < 4; ++c) sum += a.c[c]*a.c[c];
                sum = _mm256_blendv_pd(sum,_mm256_set1_pd(-1.0),_mm256_cmp_pd(lane,_mm256_set1_pd(k),_CMP_LT_OQ));
            } else {
                for (int h = 0; h < k; ++h) a = matrix_product(a,load_aligned(x+16*h),upper[h]);
                for (int c = 0; c < 4; ++c) sum += a.c[c]*a.c[c];
            }
            store_aligned(x+16*k,a);
            at = _mm256_blendv_pd(at,_mm256_set1_pd((double)b),_mm256_cmp_pd(sum,best,_CMP_GT_OQ));
            best = _mm256_max_pd(sum,best);
        }
        if (k == count) break;

        int m = 0;
        for (int i = 1; i < 4; ++i)
            if (best[i] > best[m] || (best[i] == best[m] && at[i] < at[m])) m = i;
        if (!(best[m] > 1e-290 && best[m] < 1e290)) return -1;
        pivots[first+k] = 4*(int32_t)at[m]+m+1;
        swap_factored(group,first+k,first+k+1,pivots);

        /* Right division uses the negative inverse with the subtracting product. */
        const double *pivot = group+64*block+16*k+k;
        double norm = 0;
        for (int c = 0; c < 4; ++c) norm += pivot[4*c]*pivot[4*c];
        for (int c = 0; c < 4; ++c) inverse[c] = (c ? pivot[4*c] : -pivot[4*c])/norm;
    }
    return 0;
}

/* Return 0, or -1 with LU unchanged for the caller to run the portable
 * factorization: nonfinite or huge entries, or a pivot that factor_group
 * declines. */
int32_t qa16_x86_quaternion_factor(int32_t order, double *lu, int32_t *pivots)
{
    const int64_t n = order, plane = n*n, rows = (n+3)/4;
    if (n <= 0) return 0;
    double *storage = aligned_alloc(64,(64*rows*rows+4*PRODUCTS*PANEL*rows)*sizeof(double));
    if (!storage) return -1;
    const factor_work f = {n,rows,64*rows,storage,storage+64*rows*rows};

    /* Copy in by rows. A bounded sum of squares also keeps the updates finite. */
    const __m256d zero = _mm256_setzero_pd();
    __m256d squares[4] = {zero,zero,zero,zero};
    for (int64_t j = 0; j < n; j += 4)
        for (int64_t i = 0; i < n; i += 4) {
            const int lanes = n-i < 4 ? (int)(n-i) : 4;
            const __m256i mask = _mm256_setr_epi64x(-1,-(lanes>1),-(lanes>2),-(lanes>3));
            for (int c = 0; c < 4; ++c) {
                __m256d t[4];
                for (int v = 0; v < 4; ++v) {
                    const double *x = lu+c*plane+(j+v)*n+i;
                    t[v] = j+v >= n ? zero : lanes == 4 ? _mm256_loadu_pd(x) : _mm256_maskload_pd(x,mask);
                    squares[v] = _mm256_fmadd_pd(t[v],t[v],squares[v]);
                }
                transpose4(t);
                for (int r = 0; r < 4; ++r) _mm256_store_pd(f.w+j/4*f.size+16*(i+r)+4*c,t[r]);
            }
        }
    const __m256d sum = squares[0]+squares[1]+squares[2]+squares[3];
    int info = sum[0]+sum[1]+sum[2]+sum[3] < 1e290 ? 0 : -1;

    for (int64_t first = 0; first < n && !info; first += PANEL) {
        info = factor_group(&f,first,pivots);
        if (info || first+4 >= n) break;
        update_panel(&f,first,pivots);
        info = factor_group(&f,first+4,pivots);
        if (info) break;
        swap_factored(f.w+first/4*f.size,first+4,first+PANEL < n ? first+PANEL : n,pivots);
        update_trailing(&f,first,pivots);
    }
    if (info) {
        free(storage);
        return info;
    }

    /* Copy out. L takes the interchanges of all later panels at once. */
    int64_t from[n];
    for (int64_t j = 0; j < n; j += 4) {
        const double *group = f.w+j/4*f.size;
        const int64_t last = j/PANEL*PANEL+PANEL;
        const int columns = n-j < 4 ? (int)(n-j) : 4;
        if (j%PANEL == 0) {
            for (int64_t i = last; i < n; ++i) from[i] = i/4*64+i%4;
            for (int64_t k = last; k < n; ++k) {
                const int64_t p = pivots[k]-1, t = from[k];
                from[k] = from[p];
                from[p] = t;
            }
        }
        for (int64_t i = 0; i < n && i < last; i += 4) {
            const int lanes = n-i < 4 ? (int)(n-i) : 4;
            const __m256i mask = _mm256_setr_epi64x(-1,-(lanes>1),-(lanes>2),-(lanes>3));
            for (int c = 0; c < 4; ++c) {
                __m256d t[4];
                for (int v = 0; v < 4; ++v) t[v] = _mm256_load_pd(group+16*(i+v)+4*c);
                if (i < j) transpose4(t);
                for (int v = 0; v < columns; ++v) {
                    double *x = lu+c*plane+(j+v)*n+i;
                    if (lanes == 4) _mm256_storeu_pd(x,t[v]);
                    else _mm256_maskstore_pd(x,mask,t[v]);
                }
            }
        }
        for (int v = 0; v < columns; ++v)
            for (int64_t i = last; i < n; ++i) {
                const double *x = group+16*v+from[i];
                double *y = lu+(j+v)*n+i;
                y[0] = x[0];
                y[plane] = x[4];
                y[2*plane] = x[8];
                y[3*plane] = x[12];
            }
    }
    free(storage);
    return 0;
}

/* Two rows share the solved RHS vectors. Finish the adjacent-row
 * dependency after their common dot product, then divide on the left. */
void qa16_x86_quaternion_leaf(int32_t n, int32_t nrhs, int32_t first, int32_t last,
                             const double *restrict lu, double *restrict rhs, const double *restrict inverse)
{
    const int64_t stride = n, lp = stride*n, rp = stride*nrhs;
    const int step = inverse ? -1 : 1;
    for (int k = 0; k < last-first; k += 2) {
        const int64_t i = inverse ? last-1-k : first+k;
        const int from = inverse ? i+1 : first, to = inverse ? last : i;
        const int pair = k+1 < last-first;
        for (int64_t r = 0; r < nrhs; r += 4) {
            const int lanes = nrhs-r < 4 ? (int)(nrhs-r) : 4;
            const __m256i mask = _mm256_setr_epi64x(-1, -(lanes > 1), -(lanes > 2), -(lanes > 3));
            double *base = rhs+r;
            quaternion_batch a = load_batch(base+i*nrhs,rp,lanes,mask), b;
            if (pair) b = load_batch(base+(i+step)*nrhs,rp,lanes,mask);
            for (int64_t j = from; j < to; ++j) {
                const double *q = lu+j*n+i;
                const quaternion_batch x = load_batch(base+j*nrhs,rp,lanes,mask);
                a = subtract_left(a,(double[4]){q[0],q[lp],q[2*lp],q[3*lp]},x);
                if (pair) {
                    q += step;
                    b = subtract_left(b,(double[4]){q[0],q[lp],q[2*lp],q[3*lp]},x);
                }
            }
            if (inverse) {
                const double *p = inverse+i;
                a = subtract_left((quaternion_batch){0},(double[4]){-p[0],-p[stride],-p[2*stride],-p[3*stride]},a);
            }
            store_batch(base+i*nrhs,rp,lanes,mask,a);
            if (pair) {
                const double *q = lu+i*n+i+step;
                b = subtract_left(b,(double[4]){q[0],q[lp],q[2*lp],q[3*lp]},a);
                if (inverse) {
                    const double *p = inverse+i+step;
                    b = subtract_left((quaternion_batch){0},(double[4]){-p[0],-p[stride],-p[2*stride],-p[3*stride]},b);
                }
                store_batch(base+(i+step)*nrhs,rp,lanes,mask,b);
            }
        }
    }
}

void qa16_x86_quaternion_solve(int32_t n, int32_t nrhs, const double *lu, const int32_t *pivots,
                              const double *inverse, double *rhs)
{
    const int64_t plane = (int64_t)n*nrhs;
    for (int64_t r = 0; r < nrhs; r += 4) {
        const int lanes = nrhs-r < 4 ? (int)(nrhs-r) : 4;
        const __m256i mask = _mm256_setr_epi64x(-1, -(lanes > 1), -(lanes > 2), -(lanes > 3));
        double *base = rhs+r;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t p = pivots[i]-1;
            if (i == p) continue;
            const quaternion_batch a = load_batch(base+i*nrhs,plane,lanes,mask);
            const quaternion_batch b = load_batch(base+p*nrhs,plane,lanes,mask);
            store_batch(base+i*nrhs,plane,lanes,mask,b);
            store_batch(base+p*nrhs,plane,lanes,mask,a);
        }
    }
    qa16_x86_quaternion_leaf(n,nrhs,0,n,lu,rhs,NULL);
    qa16_x86_quaternion_leaf(n,nrhs,0,n,lu,rhs,inverse);
}

void qa16_x86_pack_pair(int32_t rows, int32_t cols, int32_t ld, int32_t ldp,
                        const double *restrict a, const double *restrict b,
                        double *restrict plus, double *restrict minus)
{
    int64_t n = rows;
    if (rows == ld && rows == ldp) {
        n *= cols;
        cols = 1;
    }
    for (int64_t j = 0; j < cols; ++j) {
        int64_t i = 0;
        for (; i+3 < n; i += 4) {
            const __m256d x = _mm256_loadu_pd(a+j*ld+i), y = _mm256_loadu_pd(b+j*ld+i);
            _mm256_storeu_pd(plus+j*ldp+i,x+y);
            _mm256_storeu_pd(minus+j*ldp+i,x-y);
        }
        for (; i < n; ++i) {
            plus[j*ldp+i] = a[j*ld+i]+b[j*ld+i];
            minus[j*ldp+i] = a[j*ld+i]-b[j*ld+i];
        }
    }
}

#pragma GCC pop_options

/* ======== Harmonics, the fit matrix and surface traces ======== */

#pragma GCC target("avx2")
/* Regular solid-harmonic gradients on Linux x86-64 for the DLP fit matrix and
 * the edge gradients.
 *
 * The Cartesian recurrence of solid_harmonics in orders/vr16.f90
 * with four points per AVX2 vector, in the Fortran evaluation order: real
 * scalars scale complex values componentwise and complex products use the
 * plain formula. Only the gradients the callers return are kept, and they are
 * written straight into the callers' layouts. */
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { NTERMS = 16, NSOURCE = 136, NCOEFF = 153 };

static double first[NTERMS + 1][NTERMS + 1], second[NTERMS + 1][NTERMS + 1];
static pthread_once_t tables_once = PTHREAD_ONCE_INIT;

/* harmonic_recurrence in orders/vr16.f90. */
static void make_tables(void)
{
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

typedef qa16_x86_complex4 cvec;

static inline __m256d negate(__m256d x) { return _mm256_xor_pd(x, _mm256_set1_pd(-0.0)); }

static inline cvec cscale(__m256d a, cvec z) { return (cvec){_mm256_mul_pd(a, z.re), _mm256_mul_pd(a, z.im)}; }
static inline cvec cadd(cvec a, cvec b) { return (cvec){_mm256_add_pd(a.re, b.re), _mm256_add_pd(a.im, b.im)}; }
static inline cvec csub(cvec a, cvec b) { return (cvec){_mm256_sub_pd(a.re, b.re), _mm256_sub_pd(a.im, b.im)}; }
/* (a + i*b)*z */
static inline cvec cmul(__m256d a, __m256d b, cvec z)
{
    return (cvec){_mm256_sub_pd(_mm256_mul_pd(a, z.re), _mm256_mul_pd(b, z.im)), _mm256_add_pd(_mm256_mul_pd(a, z.im), _mm256_mul_pd(b, z.re))};
}

/* Advance H(n,p) and, when needed, its three Cartesian derivatives.
 * Each vector holds four points in harmonic-axis order (2, 3, 1). */
#define HARMONIC_RECURRENCE(x1, x2, x3, top, gradient, EMIT)                                              \
    do {                                                                                                  \
        const __m256d radius2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(x1, x1), _mm256_mul_pd(x2, x2)), _mm256_mul_pd(x3, x3));\
        const __m256d two_x[3] = {_mm256_add_pd(x1, x1), _mm256_add_pd(x2, x2), _mm256_add_pd(x3, x3)};   \
        const __m256d zero = _mm256_set1_pd(0.0);                                                         \
        cvec diag_h = {_mm256_set1_pd(1.0), zero}, diag_g[3] = {{zero, zero}, {zero, zero}, {zero, zero}};\
        for (int p = 0; p <= (top); ++p) {                                                                \
            if (p > 0) {                                                                                  \
                /* H(p,p) = -first*xy*H(p-1,p-1); G = -first*(xy*G + dxy*H). */                           \
                const __m256d f = _mm256_set1_pd(-first[p][p]);                                           \
                cvec g[3];                                                                                \
                if (gradient) for (int c = 0; c < 3; ++c) {                                               \
                    cvec t = cmul(x1, x2, diag_g[c]);                                                     \
                    if (c == 0) t = cadd(t, diag_h);                                                      \
                    else if (c == 1) t = (cvec){_mm256_sub_pd(t.re, diag_h.im), _mm256_add_pd(t.im, diag_h.re)};\
                    g[c] = cscale(f, t);                                                                  \
                }                                                                                         \
                diag_h = cmul(_mm256_mul_pd(f, x1), _mm256_mul_pd(f, x2), diag_h);                        \
                if (gradient) for (int c = 0; c < 3; ++c) diag_g[c] = g[c];                               \
            }                                                                                             \
            EMIT(p, p, diag_h, diag_g);                                                                   \
            if (p == (top)) break;                                                                        \
            /* H(p+1,p) = first*x3*H(p,p); G = first*(x3*G + dz*H). */                                    \
            cvec h_prev = diag_h, g_prev[3] = {diag_g[0], diag_g[1], diag_g[2]};                          \
            const __m256d f1 = _mm256_set1_pd(first[p + 1][p]);                                           \
            cvec h_cur = cscale(_mm256_mul_pd(f1, x3), diag_h), g_cur[3];                                 \
            if (gradient) for (int c = 0; c < 3; ++c) {                                                   \
                cvec t = cscale(x3, diag_g[c]);                                                           \
                if (c == 2) t = cadd(t, diag_h);                                                          \
                g_cur[c] = cscale(f1, t);                                                                 \
            }                                                                                             \
            EMIT(p + 1, p, h_cur, g_cur);                                                                 \
            for (int n = p + 2; n <= (top); ++n) {                                                        \
                const __m256d fn = _mm256_set1_pd(first[n][p]), sn = _mm256_set1_pd(second[n][p]);        \
                const cvec h_next = csub(cscale(_mm256_mul_pd(fn, x3), h_cur), cscale(_mm256_mul_pd(sn, radius2), h_prev));\
                cvec g_next[3];                                                                           \
                if (gradient) for (int c = 0; c < 3; ++c) {                                               \
                    cvec a = cscale(x3, g_cur[c]);                                                        \
                    if (c == 2) a = cadd(a, h_cur);                                                       \
                    const cvec b = cadd(cscale(radius2, g_prev[c]), cscale(two_x[c], h_prev));            \
                    g_next[c] = csub(cscale(fn, a), cscale(sn, b));                                       \
                }                                                                                         \
                EMIT(n, p, h_next, g_next);                                                               \
                h_prev = h_cur;                                                                           \
                h_cur = h_next;                                                                           \
                if (gradient) for (int c = 0; c < 3; ++c) {                                               \
                    g_prev[c] = g_cur[c];                                                                 \
                    g_cur[c] = g_next[c];                                                                 \
                }                                                                                         \
            }                                                                                             \
        }                                                                                                 \
    } while (0)

static inline void load_points(const double *x, int64_t i, int64_t count, __m256d *x1, __m256d *x2,
                               __m256d *x3)
{
    const double *a = x + 3*i, *b = i+1 < count ? a+3 : a;
    const double *c = i+2 < count ? a+6 : b, *d = i+3 < count ? a+9 : c;
    *x1 = _mm256_setr_pd(a[1], b[1], c[1], d[1]);
    *x2 = _mm256_setr_pd(a[2], b[2], c[2], d[2]);
    *x3 = _mm256_setr_pd(a[0], b[0], c[0], d[0]);
}

/* qa16_lap3ddlp_build_matrix_r64: md(4*136,4*136) from the imaginary parts of
 * the positive-order gradients, global axes x, y, z = harmonic axes 3, 1, 2. */
void qa16_x86_build_matrix(const double *sx, double *md)
{
    pthread_once(&tables_once, make_tables);
    enum { N = NSOURCE, NFIT = 4 * NSOURCE };
    double *d = malloc(sizeof(double) * 3 * N * N);
    if (!d) abort();
    double *dx = d, *dy = d + N * N, *dz = d + 2 * N * N;  /* [k][point] */
    for (int64_t i = 0; i < N; i += 4) {
        __m256d x1, x2, x3;
        load_points(sx, i, N, &x1, &x2, &x3);
#define EMIT_MATRIX(n, p, h, g)                                                                           \
        if ((p) > 0) {                                                                                    \
            const int64_t k = (int64_t)((n) * ((n) - 1) / 2 + (p) - 1) * N + i;                           \
            _mm256_storeu_pd(dx + k, g[2].im);                                                            \
            _mm256_storeu_pd(dy + k, g[0].im);                                                            \
            _mm256_storeu_pd(dz + k, g[1].im);                                                            \
        }
        HARMONIC_RECURRENCE(x1, x2, x3, NTERMS, 1, EMIT_MATRIX);
#undef EMIT_MATRIX
    }
    /* Column blocks of the quaternion gradient matrix with a zero diagonal. */
    const double *blocks[4][4] = {{NULL, dx, dy, dz}, {dx, NULL, dz, dy}, {dy, dz, NULL, dx}, {dz, dy, dx, NULL}};
    static const int negate_block[4][4] = {{0, 0, 0, 0}, {1, 0, 0, 1}, {1, 1, 0, 0}, {1, 0, 1, 0}};
    for (int cb = 0; cb < 4; ++cb)
        for (int64_t k = 0; k < N; ++k) {
            double *col = md + (int64_t)(cb * N + k) * NFIT;
            for (int rb = 0; rb < 4; ++rb) {
                double *dst = col + rb * N;
                if (!blocks[cb][rb]) {
                    memset(dst, 0, N * sizeof(double));
                    continue;
                }
                const double *src = blocks[cb][rb] + k * N;
                if (negate_block[cb][rb])
                    for (int64_t i = 0; i < N; i += 4) _mm256_storeu_pd(dst + i, negate(_mm256_loadu_pd(src + i)));
                else
                    memcpy(dst, src, N * sizeof(double));
            }
        }
    free(d);
}

/* qa16_lap3ddlp_build_edge_gradients_r64: fbd(3,153,nbd) complex, the
 * gradients of orders -l..0 for degrees 0..16, global axes = harmonic axes
 * 3, 1, 2. Negative orders are conjugates of the positive ones. */
void qa16_x86_edge_gradients(int64_t nbd, const double *sxbd, double complex *fbd)
{
    pthread_once(&tables_once, make_tables);
    static const int axis[3] = {2, 0, 1};
    for (int64_t i = 0; i < nbd; i += 4) {
        const int lanes = nbd-i < 4 ? (int)(nbd-i) : 4;
        __m256d x1, x2, x3;
        load_points(sxbd, i, nbd, &x1, &x2, &x3);
#define EMIT_EDGE(n, p, h, g)                                                                             \
        {                                                                                                 \
            const int row = (n) * ((n) + 1) / 2 + (n) - (p);                                              \
            for (int c = 0; c < 3; ++c) {                                                                 \
                const cvec v = g[axis[c]];                                                                \
                double re[4], im[4];                                                                      \
                _mm256_storeu_pd(re, v.re);                                                               \
                _mm256_storeu_pd(im, (p) > 0 ? negate(v.im) : v.im);                                      \
                for (int lane = 0; lane < lanes; ++lane)                                                  \
                    fbd[((i+lane)*NCOEFF + row)*3 + c] = CMPLX(re[lane], im[lane]);                       \
            }                                                                                             \
        }
        HARMONIC_RECURRENCE(x1, x2, x3, NTERMS, 1, EMIT_EDGE);
#undef EMIT_EDGE
    }
}

/* Store positive orders of the displacement harmonics and their optional
 * target derivatives in the column layout used by translation's products. */
static inline void store_displacement(int n, int p, cvec h, const cvec *g, int lanes, int slots,
                                      double *re, double *im, int ld_re, int ld_im)
{
    static const int axis[3] = {2, 0, 1};
    const int ri = n*(n+1)/2+p, ii = n*(n-1)/2+p-1;
    for (int s = 0; s < slots; ++s) {
        const cvec value = s == 0 ? h : (cvec){negate(g[axis[s-1]].re), negate(g[axis[s-1]].im)};
        if (ri < ld_re) {
            double values[4];
            _mm256_storeu_pd(values, value.re);
            for (int i = 0; i < lanes; ++i) re[(i*slots+s)*ld_re+ri] = values[i];
        }
        if (p > 0) {
            double values[4];
            _mm256_storeu_pd(values, value.im);
            for (int i = 0; i < lanes; ++i) im[(i*slots+s)*ld_im+ii] = values[i];
        }
    }
}

void qa16_x86_displacement(int64_t count, const double *tx, double *re, double *im, int32_t ld_re, int32_t ld_im,
                           int32_t top, int32_t slots)
{
    pthread_once(&tables_once, make_tables);
    for (int64_t t = 0; t < count; t += 4) {
        __m256d x1, x2, x3;
        load_points(tx,t,count,&x1,&x2,&x3);
        x1 = negate(x1);
        x2 = negate(x2);
        x3 = negate(x3);
        const int lanes = count-t < 4 ? (int)(count-t) : 4;
        double *target_re = re+t*slots*ld_re, *target_im = im+t*slots*ld_im;
#define EMIT_DISPLACEMENT_GRADIENT(n, p, h, g)                                                            \
        store_displacement((n), (p), (h), (g), lanes, 4, target_re, target_im, ld_re, ld_im)
#define EMIT_DISPLACEMENT_VALUE(n, p, h, g)                                                               \
        store_displacement((n), (p), (h), NULL, lanes, 1, target_re, target_im, ld_re, ld_im)
        if (slots == 4) HARMONIC_RECURRENCE(x1, x2, x3, top, 1, EMIT_DISPLACEMENT_GRADIENT);
        else HARMONIC_RECURRENCE(x1, x2, x3, top, 0, EMIT_DISPLACEMENT_VALUE);
#undef EMIT_DISPLACEMENT_GRADIENT
#undef EMIT_DISPLACEMENT_VALUE
    }
}

/* qa_solid_harmonics_r64 without gradients: f(289,n), mode l*l+l+p+1. */
void qa16_x86_solid_harmonics(int64_t npoint, const double *x, double *f)
{
    pthread_once(&tables_once, make_tables);
    enum { NMODES = (NTERMS+1)*(NTERMS+1) };
    for (int64_t i = 0; i < npoint; i += 4) {
        const int lanes = npoint-i < 4 ? (int)(npoint-i) : 4;
        __m256d x1, x2, x3;
        load_points(x, i, npoint, &x1, &x2, &x3);
#define EMIT_MODES(n, p, h, g) do {                                                     \
        const __m256d minus = negate((h).im);                                           \
        const __m256d pairs[4] = {_mm256_unpacklo_pd((h).re, (h).im), _mm256_unpackhi_pd((h).re, (h).im),\
                                  _mm256_unpacklo_pd((h).re, minus), _mm256_unpackhi_pd((h).re, minus)}; \
        for (int lane = 0; lane < lanes; ++lane) {                                      \
            double *mode = f + 2*((i+lane)*NMODES + (n)*((n)+1));                       \
            const __m256d a = pairs[lane&1], b = pairs[2+(lane&1)];                     \
            if ((p) > 0) _mm_storeu_pd(mode-2*(p), lane < 2 ? _mm256_castpd256_pd128(b) : _mm256_extractf128_pd(b, 1));\
            _mm_storeu_pd(mode+2*(p), lane < 2 ? _mm256_castpd256_pd128(a) : _mm256_extractf128_pd(a, 1));\
        }                                                                               \
    } while (0)
        HARMONIC_RECURRENCE(x1, x2, x3, NTERMS, 0, EMIT_MODES);
#undef EMIT_MODES
    }
}

/* The backward pass consumes one complex harmonic at four targets.
 * Emit the value and optional xyz derivatives in that layout directly. */
void qa16_x86_backward_harmonics(int count, const double *tx, int top, int gradient,
                                cvec out[][NCOEFF])
{
    pthread_once(&tables_once, make_tables);
    __m256d x1, x2, x3;
    load_points(tx, 0, count, &x1, &x2, &x3);
    // The recurrence uses axes y,z,x. Differentiating -tx reverses the sign.
    static const int axis[3] = {2, 0, 1};
    x1 = negate(x1);
    x2 = negate(x2);
    x3 = negate(x3);
#define EMIT_VALUE(n, p, h, g) out[0][(n)*((n)+1)/2+(p)] = (h)
#define EMIT_GRAD(n, p, h, g) do {                                                      \
        const int row = (n)*((n)+1)/2+(p);                                              \
        out[0][row] = (h);                                                              \
        for (int c = 0; c < 3; ++c)                                                     \
            out[c+1][row] = (cvec){negate((g)[axis[c]].re), negate((g)[axis[c]].im)};   \
    } while (0)
    if (gradient) HARMONIC_RECURRENCE(x1, x2, x3, top, 1, EMIT_GRAD);
    else HARMONIC_RECURRENCE(x1, x2, x3, top, 0, EMIT_VALUE);
#undef EMIT_GRAD
#undef EMIT_VALUE
}

/* Keep each recurrence result as four adjacent targets. Pad the final
 * group with the last live point. Only live lanes reach the Fortran arrays. */
void qa16_x86_displacement4(int count, const double *tx, double *re, double *im, int pitch, int top)
{
    pthread_once(&tables_once, make_tables);
    for (int j = 0; j < pitch; j += 4) {
        __m256d x1, x2, x3;
        load_points(tx,j < count ? j : count-1,count,&x1,&x2,&x3);
        x1 = negate(x1);
        x2 = negate(x2);
        x3 = negate(x3);
#define EMIT_TARGETS(n, p, h, g) do {                                                       \
        if ((n) < NTERMS) _mm256_storeu_pd(re + j + pitch*((n)*((n)+1)/2+(p)), (h).re);   \
        if ((p) > 0) _mm256_storeu_pd(im + j + pitch*((n)*((n)-1)/2+(p)-1), (h).im);       \
    } while (0)
        HARMONIC_RECURRENCE(x1, x2, x3, top, 0, EMIT_TARGETS);
#undef EMIT_TARGETS
    }
}

enum { order = NTERMS, max_modes = order*(order+1)/2-1 };

static inline void add_scaled(__m256d *sum, __m256d value, __m256d scale)
{
    *sum = _mm256_add_pd(*sum, _mm256_mul_pd(value, scale));
}

// Lanes 0..2 hold the usual DLP fields. For SLPn the spare lane holds
// the first field of i*q=(-b,a,-d,c). Its dz, vy and vz coefficients
// are -b, -c and -d. Keep the same +/- order reduction in all lanes.
static inline __attribute__((always_inline)) void
harmonic_pack(int64_t m, int fields, int top, const double complex *at, const double *dz, const double *up, const double *down,
              const int32_t *real_index, const int32_t *imag_index, double *coefficients)
{
    const int expansion = (top+1)*(top+2)/2, modes = top*(top+1)/2-1, width = top*top-1;
    const __m256d zero = _mm256_setzero_pd();
    for (int64_t j = 0; j < m; ++j) {
        __m256d real_part[max_modes], imag_part[max_modes];
        memset(real_part, 0, modes*sizeof(*real_part));
        memset(imag_part, 0, modes*sizeof(*imag_part));
        for (int l = 2; l <= top; ++l) {
            for (int p = 0; p <= l; ++p) {
                int degree = l*(l+1)/2;
                int source = degree + l - p;
                int low_degree = (l-1)*l/2;
                int legendre = (order-1)*p + l-2;
                const double complex *q = at + 4*(expansion*j + source);
                double a = creal(q[0]), b = creal(q[1]), c = creal(q[2]), d = creal(q[3]);
                double ai = cimag(q[0]), bi = cimag(q[1]), ci = cimag(q[2]), di = cimag(q[3]);

                if (p < l) {
                    int h = low_degree + l-2-p;
                    __m256d scale = _mm256_broadcast_sd(dz + legendre);
                    add_scaled(&real_part[h], _mm256_setr_pd(a, d, -c, -b), scale);
                    add_scaled(&imag_part[h], _mm256_setr_pd(ai, di, -ci, -bi), scale);
                }

                __m256d vy_real = _mm256_setr_pd(-d, a, b, -c);
                __m256d vz_real = _mm256_setr_pd(c, -b, a, -d);
                if (p == 0) {
                    int h = low_degree + l-3;
                    __m256d scale = _mm256_set1_pd(2*up[legendre]);
                    add_scaled(&real_part[h], vy_real, scale);
                    add_scaled(&imag_part[h], _mm256_sub_pd(zero, vz_real), scale);
                    continue;
                }

                __m256d vy_imag = _mm256_setr_pd(-di, ai, bi, -ci);
                __m256d vz_imag = _mm256_setr_pd(ci, -bi, ai, -di);
                if (p <= l-2) {
                    int h = low_degree + l-3-p;
                    __m256d scale = _mm256_broadcast_sd(up + legendre);
                    add_scaled(&real_part[h], _mm256_add_pd(vy_real, vz_imag), scale);
                    add_scaled(&imag_part[h], _mm256_sub_pd(vy_imag, vz_real), scale);
                }
                int h = low_degree + l-1-p;
                __m256d scale = _mm256_broadcast_sd(down + legendre);
                real_part[h] = _mm256_sub_pd(real_part[h], _mm256_mul_pd(scale, _mm256_sub_pd(vy_real, vz_imag)));
                imag_part[h] = _mm256_sub_pd(imag_part[h], _mm256_mul_pd(scale, _mm256_add_pd(vy_imag, vz_real)));
            }
        }
        for (int h = 0; h < modes; ++h) {
            double re[4], im[4];
            _mm256_storeu_pd(re, real_part[h]);
            _mm256_storeu_pd(im, imag_part[h]);
            for (int component = 0; component < fields; ++component) {
                // Compact SLPn columns match f0(nbd,4,m) directly after DGEMM.
                int64_t column = fields == 4 ? 4*j+component : component*m+j;
                double *out = coefficients + column*width;
                out[real_index[h]-1] = re[component];
                if (imag_index[h]) out[imag_index[h]-1] = im[component];
            }
        }
    }
}

void qa16_x86_harmonic_pack(int64_t m, int32_t fields, int32_t top, const double complex *at, const double *dz, const double *up,
                            const double *down, const int32_t *real_index, const int32_t *imag_index, double *coefficients)
{
    if (fields == 4) harmonic_pack(m, 4, top, at, dz, up, down, real_index, imag_index, coefficients);
    else harmonic_pack(m, 3, top, at, dz, up, down, real_index, imag_index, coefficients);
}

/* Evaluate either three edge traces or their nine VR derivatives, four points per vector. */
__attribute__((target("avx2,fma"),always_inline))
static inline void trace_values(int64_t count, const double *x, int degree, int width,
                                const double coef[][2][width], double *out)
{
    for (int64_t i = 0; i < count; i += 4) {
        __m256d x1, x2, x3, sum[9] = {0};
        load_points(x,i,count,&x1,&x2,&x3);
#define EMIT_TRACE(n,p,h,g) do {                                                          \
        const int row = (n)*((n)+1)/2+(p);                                                \
        for (int j = 0; j < width; ++j) {                                                 \
            sum[j] = _mm256_fmadd_pd((h).re,_mm256_set1_pd(coef[row][0][j]),sum[j]);      \
            if (p) sum[j] = _mm256_fmadd_pd((h).im,_mm256_set1_pd(coef[row][1][j]),sum[j]); \
        }                                                                                 \
    } while (0)
        HARMONIC_RECURRENCE(x1,x2,x3,degree,0,EMIT_TRACE);
#undef EMIT_TRACE
        const __m256i mask = _mm256_setr_epi64x(-1,-(i+1<count),-(i+2<count),-(i+3<count));
        for (int j = 0; j < width; ++j) _mm256_maskstore_pd(out+j*count+i,mask,sum[j]);
    }
}

static inline void trace_coefficients(int fields, const double *a, double f[][2][3], double g[][2][9])
{
    /* Lower up to three quaternion fits to scalar fields, then differentiate
     * those fields. The polar axis is x and the orders are nonnegative. */
    for (int n = 1; n <= NTERMS; ++n) {
        for (int p = 1; p <= n; ++p) {
            const int k = n*(n-1)/2+p-1;
            const double axial = sqrt((n-p)*(n+p)), up = 0.5*sqrt((n-p)*(n-p-1));
            const double down = 0.5*sqrt((n+p)*(n+p-1));
            for (int j = 0; j < fields; ++j) {
                const double *q = a+4*(j*NSOURCE+k);
                if (p < n) f[k+1][1][j] -= axial*q[1];
                if (p+1 < n) {
                    f[k+2][1][j] -= up*q[2];
                    f[k+2][0][j] += up*q[3];
                }
                if (p > 1) f[k][1][j] += down*q[2];
                f[k][0][j] += down*q[3];
            }
        }
    }
    for (int n = 1; n < NTERMS; ++n) {
        for (int p = 0; p <= n; ++p) {
            const int k = n*(n-1)/2+p;
            const double axial = sqrt((n-p)*(n+p)), up = (p ? 0.5 : 1)*sqrt((n-p)*(n-p-1));
            const double down = 0.5*sqrt((n+p)*(n+p-1));
            for (int j = 0; j < fields; ++j) {
                const double u = f[k+n][0][j], v = f[k+n][1][j];
                const int r = 3*j;
                if (p < n) {
                    g[k][0][r] += axial*u;
                    if (p) g[k][1][r] += axial*v;
                }
                if (p+1 < n) {
                    g[k+1][0][r+1] += up*u;
                    g[k+1][1][r+1] += up*v;
                    g[k+1][0][r+2] -= up*v;
                    g[k+1][1][r+2] += up*u;
                }
                if (p) {
                    g[k-1][0][r+1] -= down*u;
                    g[k-1][0][r+2] -= down*v;
                    if (p > 1) {
                        g[k-1][1][r+1] -= down*v;
                        g[k-1][1][r+2] += down*u;
                    }
                }
            }
        }
    }
}

__attribute__((target("avx2,fma")))
void qa16_x86_fit_trace3(int64_t m, const double *x, const double *a, double *grad, double *values)
{
    double f[NSOURCE][2][3] = {0}, g[NSOURCE-NTERMS][2][9] = {0};
    pthread_once(&tables_once,make_tables);
    trace_coefficients(3,a,f,g);
    trace_values(NSOURCE,x,NTERMS-2,9,g,grad);
    trace_values(m-NSOURCE,x+3*NSOURCE,NTERMS-1,3,f,values);
}

extern void dgemm_(const char *, const char *, const int *, const int *, const int *, const double *,
                   const double *, const int *, const double *, const int *, const double *, double *, const int *);

// All 544 Stokes SLPn fits share the VR derivative and edge value bases.
int qa16_x86_sto_slpn_traces(int nedge, const double *x, const double *a, double *grad, double *values)
{
    const int nv = NSOURCE, nf = 4*NSOURCE, ng = 3*nf;
    const int kg = (NTERMS-1)*(NTERMS-1), kf = NTERMS*NTERMS;
    const double one = 1, zero = 0;
    if (nedge <= 0) return 1;
    double *hg = malloc(((size_t)kg*(nv+ng) + kf*((size_t)nedge+nf))*sizeof(double));
    if (!hg) return 1;
    double *hf = hg+nv*kg, *cg = hf+(size_t)nedge*kf, *cf = cg+ng*kg;
    pthread_once(&tables_once,make_tables);
    for (int edge = 0; edge <= 1; ++edge) {
        const int count = edge ? nedge : nv;
        for (int i = 0; i < count; i += 4) {
            __m256d x1, x2, x3;
            load_points(edge ? x+3*nv : x,i,count,&x1,&x2,&x3);
            double *dst = (edge ? hf : hg)+i;
            const __m256i mask = _mm256_setr_epi64x(-1,-(i+1<count),-(i+2<count),-(i+3<count));
            int col = 0;
#define EMIT_BASIS(n,p,h,g) do {                                                 \
            _mm256_maskstore_pd(dst+col++*count,mask,(h).re);                     \
            if (p) _mm256_maskstore_pd(dst+col++*count,mask,(h).im);              \
        } while (0)
            HARMONIC_RECURRENCE(x1,x2,x3,NTERMS-2+edge,0,EMIT_BASIS);
#undef EMIT_BASIS
        }
    }
    for (int col = 0; col < nf; col += 3) {
        const int fields = nf-col < 3 ? nf-col : 3;
        double f[NSOURCE][2][3] = {0}, g[NSOURCE-NTERMS][2][9] = {0};
        trace_coefficients(fields,a+4*nv*col,f,g);
        int v = 0, u = 0;
        for (int p = 0; p < NTERMS; ++p)
            for (int n = p; n < NTERMS; ++n) {
                const int k = n*(n+1)/2+p;
                for (int im = 0; im <= (p != 0); ++im) {
                    for (int j = 0; j < fields; ++j) cf[(col+j)*kf+v] = f[k][im][j];
                    ++v;
                    if (n == NTERMS-1) continue;
                    for (int j = 0; j < 3*fields; ++j) cg[(3*col+j)*kg+u] = g[k][im][j];
                    ++u;
                }
            }
    }
    dgemm_("N","N",&nv,&ng,&kg,&one,hg,&nv,cg,&kg,&zero,grad,&nv);
    dgemm_("N","N",&nedge,&nf,&kf,&one,hf,&nedge,cf,&kf,&zero,values,&nedge);
    free(hg);
    return 0;
}

/* ======== GMRES ======== */

#include "../portable/fit_vr16.c"
