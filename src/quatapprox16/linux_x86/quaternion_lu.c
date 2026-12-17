#include "qa16_x86.h"
#include <immintrin.h>
#include <math.h>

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

/* Subtract q*b with an independent RHS in each lane. Keep the Fortran solve's
 * component and triangular-row accumulation order. */
static inline quaternion_batch subtract_left(quaternion_batch x, const double q[4], quaternion_batch b)
{
    const __m256d q0 = _mm256_set1_pd(q[0]), q1 = _mm256_set1_pd(q[1]);
    const __m256d q2 = _mm256_set1_pd(q[2]), q3 = _mm256_set1_pd(q[3]);
    for (int c = 0; c < 4; ++c) x.c[c] = _mm256_sub_pd(x.c[c],_mm256_mul_pd(q0,b.c[c]));
    x.c[0] = _mm256_add_pd(x.c[0],_mm256_mul_pd(q1,b.c[1]));
    x.c[1] = _mm256_sub_pd(x.c[1],_mm256_mul_pd(q1,b.c[0]));
    x.c[2] = _mm256_add_pd(x.c[2],_mm256_mul_pd(q1,b.c[3]));
    x.c[3] = _mm256_sub_pd(x.c[3],_mm256_mul_pd(q1,b.c[2]));
    x.c[0] = _mm256_add_pd(x.c[0],_mm256_mul_pd(q2,b.c[2]));
    x.c[1] = _mm256_sub_pd(x.c[1],_mm256_mul_pd(q2,b.c[3]));
    x.c[2] = _mm256_sub_pd(x.c[2],_mm256_mul_pd(q2,b.c[0]));
    x.c[3] = _mm256_add_pd(x.c[3],_mm256_mul_pd(q2,b.c[1]));
    x.c[0] = _mm256_add_pd(x.c[0],_mm256_mul_pd(q3,b.c[3]));
    x.c[1] = _mm256_add_pd(x.c[1],_mm256_mul_pd(q3,b.c[2]));
    x.c[2] = _mm256_sub_pd(x.c[2],_mm256_mul_pd(q3,b.c[1]));
    x.c[3] = _mm256_sub_pd(x.c[3],_mm256_mul_pd(q3,b.c[0]));
    return x;
}

static inline quaternion_batch matrix_product(quaternion_batch sum, quaternion_batch a, const double b[4])
{
    const __m256d b0 = _mm256_set1_pd(b[0]), b1 = _mm256_set1_pd(b[1]);
    const __m256d b2 = _mm256_set1_pd(b[2]), b3 = _mm256_set1_pd(b[3]);
    for (int c = 0; c < 4; ++c) sum.c[c] = _mm256_fnmadd_pd(a.c[c],b0,sum.c[c]);
    sum.c[0] = _mm256_fmadd_pd(a.c[1],b1,sum.c[0]);
    sum.c[1] = _mm256_fnmadd_pd(a.c[0],b1,sum.c[1]);
    sum.c[2] = _mm256_fnmadd_pd(a.c[3],b1,sum.c[2]);
    sum.c[3] = _mm256_fmadd_pd(a.c[2],b1,sum.c[3]);
    sum.c[0] = _mm256_fmadd_pd(a.c[2],b2,sum.c[0]);
    sum.c[1] = _mm256_fmadd_pd(a.c[3],b2,sum.c[1]);
    sum.c[2] = _mm256_fnmadd_pd(a.c[0],b2,sum.c[2]);
    sum.c[3] = _mm256_fnmadd_pd(a.c[1],b2,sum.c[3]);
    sum.c[0] = _mm256_fmadd_pd(a.c[3],b3,sum.c[0]);
    sum.c[1] = _mm256_fnmadd_pd(a.c[2],b3,sum.c[1]);
    sum.c[2] = _mm256_fmadd_pd(a.c[1],b3,sum.c[2]);
    sum.c[3] = _mm256_fnmadd_pd(a.c[0],b3,sum.c[3]);
    return sum;
}

/* Right multiplication is noncommutative. Preserve the reference ordering
 * for each Hamilton component, including the last partial group. */
static inline quaternion_batch right_product(quaternion_batch a, const double b[4])
{
    __m256d x=a.c[0], y=a.c[1], z=a.c[2], w=a.c[3];
    return (quaternion_batch){{
        x*b[0]-y*b[1]-z*b[2]-w*b[3],
        x*b[1]+y*b[0]+z*b[3]-w*b[2],
        x*b[2]-y*b[3]+z*b[0]+w*b[1],
        x*b[3]+y*b[2]-z*b[1]+w*b[0]}};
}

/* Rank-one update of rows (k,end) of columns [first,last). Used for
 * both elimination within a panel and forward substitution into U12. */
static inline void update_rows(double *lu, int64_t n, int k, int end, int first, int last)
{
    const int64_t plane=n*n;
    for (int j=first;j<last;j++) {
        const double *u=lu+n*j+k;
        double b[4]={u[0],u[plane],u[2*plane],u[3*plane]};
        for (int64_t i=k+1;i<end;i+=4) {
            int lanes=end-i<4?(int)(end-i):4;
            __m256i mask=_mm256_setr_epi64x(-1,-(lanes>1),-(lanes>2),-(lanes>3));
            quaternion_batch product=right_product(load_batch(lu+n*k+i,plane,lanes,mask),b);
            quaternion_batch a=load_batch(lu+n*j+i,plane,lanes,mask);
            for (int c=0;c<4;c++) a.c[c]-=product.c[c];
            store_batch(lu+n*j+i,plane,lanes,mask,a);
        }
    }
}

/* Pivot selection is still data dependent. The score vectors share one
 * column scale. Scanning them in row order keeps maxloc's first tie. */
int32_t qa16_x86_panel(int32_t size, int32_t first, int32_t last, double *lu, int32_t *pivots, double *scores)
{
    const int64_t n=size, plane=n*n;
    for (int k=first;k<last;k++) {
        double *col=lu+n*k;
        __m256d peak=_mm256_setzero_pd();
        for (int64_t i=k;i<n;i+=4) {
            int lanes=n-i<4?(int)(n-i):4;
            __m256i mask=_mm256_setr_epi64x(-1,-(lanes>1),-(lanes>2),-(lanes>3));
            quaternion_batch a=load_batch(col+i,plane,lanes,mask);
            for (int c=0;c<4;c++)
                peak=_mm256_max_pd(peak,_mm256_andnot_pd(_mm256_set1_pd(-0.0),a.c[c]));
        }
        double scale=peak[0];
        for (int l=1;l<4;l++) if (peak[l]>scale) scale=peak[l];
        if (scale==0) return k+1;
        for (int64_t i=k;i<n;i+=4) {
            int lanes=n-i<4?(int)(n-i):4;
            __m256i mask=_mm256_setr_epi64x(-1,-(lanes>1),-(lanes>2),-(lanes>3));
            quaternion_batch a=load_batch(col+i,plane,lanes,mask);
            __m256d sum=_mm256_setzero_pd();
            for (int c=0;c<4;c++) {
                __m256d x=a.c[c]/scale;
                sum+=x*x;
            }
            _mm256_maskstore_pd(scores+i,mask,sum);
        }
        int p=k;
        for (int i=k+1;i<n;i++) if (scores[i]>scores[p]) p=i;
        pivots[k]=p+1;
        if (p!=k) for (int64_t j=0;j<4*n;j++) {
            double tmp=lu[j*n+k];
            lu[j*n+k]=lu[j*n+p];
            lu[j*n+p]=tmp;
        }
        double inv[4],norm=0;
        scale=0;
        for (int c=0;c<4;c++) if (fabs(col[k+c*plane])>scale) scale=fabs(col[k+c*plane]);
        for (int c=0;c<4;c++) {
            double x=col[k+c*plane]/scale;
            norm+=x*x;
            inv[c]=c?-x:x;
        }
        for (int c=0;c<4;c++) inv[c]/=norm;
        for (int64_t i=k+1;i<n;i+=4) {
            int lanes=n-i<4?(int)(n-i):4;
            __m256i mask=_mm256_setr_epi64x(-1,-(lanes>1),-(lanes>2),-(lanes>3));
            quaternion_batch a=load_batch(col+i,plane,lanes,mask);
            for (int c=0;c<4;c++) a.c[c]/=scale;
            store_batch(col+i,plane,lanes,mask,right_product(a,inv));
        }
        update_rows(lu,n,k,size,k+1,last);
    }
    for (int k=first;k<last-1;k++) update_rows(lu,n,k,last,last,size);
    return 0;
}

/* C -= L21*U12 for all four components in the same pass, amortizing the
 * loads of the left component planes over all quaternion products. */
void qa16_x86_schur_update(int32_t n, int32_t first, int32_t last, double *lu)
{
    const int64_t plane = (int64_t)n*n;
    int64_t j = last;
    /* The default 136-by-136 factorization leaves whole groups of four
     * rows. Share a left quaternion vector across three output columns.
     * Other panel widths and the final columns retain the masked path. */
    if ((n-last)%4 == 0) {
        const __m256i unused = _mm256_setzero_si256();
        for (; j+2 < n; j += 3) {
            for (int64_t i = last; i < n; i += 4) {
                quaternion_batch sum[3];
                for (int c = 0; c < 3; ++c)
                    sum[c] = load_batch(lu+(j+c)*n+i, plane, 4, unused);
                for (int64_t k = first; k < last; ++k) {
                    quaternion_batch left = load_batch(lu+k*n+i, plane, 4, unused);
                    for (int c = 0; c < 3; ++c) {
                        const double *u = lu+(j+c)*n+k;
                        const double b[4] = {u[0],u[plane],u[2*plane],u[3*plane]};
                        sum[c] = matrix_product(sum[c], left, b);
                    }
                }
                for (int c = 0; c < 3; ++c)
                    store_batch(lu+(j+c)*n+i, plane, 4, unused, sum[c]);
            }
        }
    }
    for (; j < n; ++j) {
        for (int64_t i = last; i < n; i += 4) {
            const int lanes = n-i < 4 ? (int)(n-i) : 4;
            const __m256i mask = _mm256_setr_epi64x(-1, -(lanes > 1), -(lanes > 2), -(lanes > 3));
            double *dst = lu+j*n+i;
            quaternion_batch sum = load_batch(dst,plane,lanes,mask);
            for (int64_t k = first; k < last; ++k) {
                const double *u = lu+j*n+k;
                const double b[4] = {u[0],u[plane],u[2*plane],u[3*plane]};
                sum = matrix_product(sum,load_batch(lu+k*n+i,plane,lanes,mask),b);
            }
            store_batch(dst,plane,lanes,mask,sum);
        }
    }
}

static inline quaternion_batch triangular_update(int64_t n, int32_t nrhs, int64_t i, int64_t first, int64_t last,
                                                 const double *lu, const double *rhs, int lanes, __m256i mask)
{
    const int64_t lp = n*n, rp = n*nrhs;
    quaternion_batch value = load_batch(rhs+i*nrhs,rp,lanes,mask);
    for (int64_t j = first; j < last; ++j) {
        const double *entry = lu+j*n+i;
        const double q[4] = {entry[0],entry[lp],entry[2*lp],entry[3*lp]};
        value = subtract_left(value,q,load_batch(rhs+j*nrhs,rp,lanes,mask));
    }
    return value;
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
        for (int64_t i = 1; i < n; ++i) {
            const quaternion_batch value = triangular_update(n,nrhs,i,0,i,lu,base,lanes,mask);
            store_batch(base+i*nrhs,plane,lanes,mask,value);
        }
        for (int64_t i = n-1; i >= 0; --i) {
            const quaternion_batch value = triangular_update(n,nrhs,i,i+1,n,lu,base,lanes,mask);
            const double negative_inverse[4] = {-inverse[i],-inverse[n+i],-inverse[2*(int64_t)n+i],-inverse[3*(int64_t)n+i]};
            const quaternion_batch zero = {0};
            store_batch(base+i*nrhs,plane,lanes,mask,subtract_left(zero,negative_inverse,value));
        }
    }
}

#pragma GCC pop_options
