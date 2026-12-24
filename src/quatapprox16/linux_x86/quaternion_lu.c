#include "qa16_x86.h"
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
 * eight real products are those of quaternion_solve in quaternion_lu.f90,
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
