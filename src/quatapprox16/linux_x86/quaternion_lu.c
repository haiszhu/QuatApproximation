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

extern void dgemm_(const char *, const char *, const int *, const int *, const int *, const double *,
                   const double *, const int *, const double *, const int *, const double *, double *, const int *);

/* Element (i,j) of component c in the Fortran array lu(n,n,4). */
#define LU(c, i, j) lu[((int64_t)(c) * n + (j)) * n + (i)]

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

/* 2^-e for x = f*2^e with f in [0.5,1): an exact reciprocal scale for x. Zero
 * when the power is outside the safe range and the caller must divide. */
static double power_scale(double x)
{
    int e;
    frexp(x, &e);
    return (e < -1000 || e > 1000) ? 0.0 : ldexp(1.0, -e);
}

/* Factor [first,last). Only swap rows in the panel until it is complete. */
static int factor_panel(int64_t n, int64_t first, int64_t last, double *lu,
                        int32_t *pivots, double *upper)
{
    const int64_t plane=n*n;
    for (int64_t k=first;k<last;k++) {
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

        /* First maximum in each lane, then first row across tied lanes. */
        const double s=power_scale(scale);
        __m256d best=_mm256_setzero_pd();
        __m256d index=_mm256_setr_pd(k,k+1,k+2,k+3), best_row=index;
        for (int64_t i=k;i<n;i+=4) {
            int lanes=n-i<4?(int)(n-i):4;
            __m256i mask=_mm256_setr_epi64x(-1,-(lanes>1),-(lanes>2),-(lanes>3));
            quaternion_batch a=load_batch(col+i,plane,lanes,mask);
            __m256d sum=_mm256_setzero_pd();
            for (int c=0;c<4;c++) {
                __m256d x=s!=0 ? a.c[c]*s : a.c[c]/scale;
                sum+=x*x;
            }
            best_row=_mm256_blendv_pd(best_row,index,_mm256_cmp_pd(sum,best,_CMP_GT_OQ));
            best=_mm256_max_pd(sum,best);
            index+=_mm256_set1_pd(4.0);
        }
        int m=0;
        for (int i=1;i<4;i++)
            if (best[i]>best[m] || (best[i]==best[m] && best_row[i]<best_row[m])) m=i;
        int p=(int)best_row[m];
        pivots[k]=p+1;
        if (p!=k) for (int c=0;c<4;c++) for (int64_t j=first;j<last;j++) {
            double tmp=LU(c,k,j);
            LU(c,k,j)=LU(c,p,j);
            LU(c,p,j)=tmp;
        }

        /* Right division uses the negative inverse with the subtracting product. */
        double inv[4],norm=0;
        scale=0;
        for (int c=0;c<4;c++) if (fabs(col[k+c*plane])>scale) scale=fabs(col[k+c*plane]);
        const double ps=power_scale(scale);
        for (int c=0;c<4;c++) {
            double x=ps!=0 ? col[k+c*plane]*ps : col[k+c*plane]/scale;
            norm+=x*x;
            inv[c]=c ? x : -x;
        }
        for (int c=0;c<4;c++) inv[c]/=norm;
        for (int64_t j=k+1;j<last;j++)
            for (int c=0;c<4;c++) upper[4*(j-first)+c]=LU(c,k,j);
        for (int64_t i=k+1;i<n;i+=4) {
            int lanes=n-i<4?(int)(n-i):4;
            __m256i mask=_mm256_setr_epi64x(-1,-(lanes>1),-(lanes>2),-(lanes>3));
            quaternion_batch a=load_batch(col+i,plane,lanes,mask);
            for (int c=0;c<4;c++) a.c[c]=ps!=0 ? a.c[c]*ps : a.c[c]/scale;
            quaternion_batch r=matrix_product((quaternion_batch){0},a,inv);
            store_batch(col+i,plane,lanes,mask,r);
            for (int64_t j=k+1;j<last;j++) {
                double *dst=&LU(0,i,j);
                quaternion_batch x=load_batch(dst,plane,lanes,mask);
                store_batch(dst,plane,lanes,mask,matrix_product(x,r,upper+4*(j-first)));
            }
        }
    }
    return 0;
}

int32_t qa16_x86_quaternion_factor(int32_t size, double *lu, int32_t *pivots, int32_t block_size)
{
    const int64_t n=size;
    if (n<=0) return 0;
    /* Check before modifying LU. Prefetch 2 KiB ahead into L2. */
    const __m256i exponent=_mm256_set1_epi64x(0x7ff0000000000000LL);
    for (int64_t i=0;i<4*n*n;i+=4) {
        if (i+256<4*n*n) _mm_prefetch((const char *)(lu+i+256),_MM_HINT_T1);
        __m256i x=_mm256_castpd_si256(_mm256_loadu_pd(lu+i));
        __m256i bad=_mm256_cmpeq_epi64(_mm256_and_si256(x,exponent),exponent);
        if (!_mm256_testz_si256(bad,bad)) return -1;
    }
    const int64_t step=block_size<1 ? 1 : block_size>n ? n : block_size;
    /* Reuse the packed U12 buffer for the pivot row while factoring the panel. */
    double *panel=malloc(4*step*(n>step ? n-step : 1)*sizeof(double));
    if (!panel) return -1;
    int info=0;
    for (int64_t first=0;first<n;first+=step) {
        const int64_t last=first+step<n ? first+step : n, w=last-first, t=n-last;
        info=factor_panel(n,first,last,lu,pivots,panel);

        /* Apply the completed pivots once per outside column, also on singular exit. */
        const int64_t done=info ? info-1 : last;
        for (int c=0;c<4;c++) for (int64_t j=0;j<n;j++) {
            if (j>=first && j<last) continue;
            double *x=&LU(c,0,j);
            for (int64_t k=first;k<done;k++) {
                int p=pivots[k]-1;
                if (p==k) continue;
                double tmp=x[k];
                x[k]=x[p];
                x[p]=tmp;
            }
        }
        if (info || !t) break;

        /* Solve L11 U12 = A12 across four contiguous columns of packed U12. */
        const int64_t plane=w*t;
        for (int c=0;c<4;c++)
            for (int64_t r=0;r<w;r++)
                for (int64_t j=0;j<t;j++) panel[c*plane+r*t+j]=LU(c,first+r,last+j);
        for (int64_t r=1;r<w;r++)
            for (int64_t h=0;h<r;h++) {
                double a[4];
                for (int c=0;c<4;c++) a[c]=LU(c,first+r,first+h);
                for (int64_t j=0;j<t;j+=4) {
                    const int lanes=t-j<4?(int)(t-j):4;
                    const __m256i mask=_mm256_setr_epi64x(-1,-(lanes>1),-(lanes>2),-(lanes>3));
                    double *dst=panel+r*t+j;
                    quaternion_batch x=load_batch(dst,plane,lanes,mask);
                    quaternion_batch b=load_batch(panel+h*t+j,plane,lanes,mask);
                    store_batch(dst,plane,lanes,mask,subtract_left(x,a,b));
                }
            }
        for (int c=0;c<4;c++)
            for (int64_t r=0;r<w;r++)
                for (int64_t j=0;j<t;j++) LU(c,first+r,last+j)=panel[c*plane+r*t+j];

        /* A22 -= L21*U12 in 16 real products. Full 8x4 tiles use eight AVX2
         * accumulators. BLAS handles irregular sizes with the same packed U12. */
        static const double sign[4][4] = {{-1, 1, 1, 1}, {-1, -1, -1, 1}, {-1, 1, -1, -1}, {-1, -1, 1, -1}};
        for (int c=0;c<4;c++)
            for (int left=0;left<4;left++) {
                const double *a=&LU(left,last,first);
                const double *b=panel+(left^c)*plane;
                double *dst=&LU(c,last,last);
                if (t%8) {
                    const int trailing=t, width=w;
                    const double one=1.0;
                    dgemm_("N","T",&trailing,&trailing,&width,&sign[c][left],a,&size,
                           b,&trailing,&one,dst,&size);
                    continue;
                }
                const __m256d alpha=_mm256_set1_pd(sign[c][left]);
                for (int64_t j=0;j<t;j+=4)
                    for (int64_t i=0;i<t;i+=8) {
                        __m256d lo[4]={0}, hi[4]={0};
                        for (int64_t k=0;k<w;k++) {
                            __m256d x=_mm256_loadu_pd(a+k*n+i), y=_mm256_loadu_pd(a+k*n+i+4);
                            for (int v=0;v<4;v++) {
                                const __m256d u=_mm256_set1_pd(b[k*t+j+v]);
                                lo[v]=_mm256_fmadd_pd(x,u,lo[v]);
                                hi[v]=_mm256_fmadd_pd(y,u,hi[v]);
                            }
                        }
                        for (int v=0;v<4;v++) {
                            double *d=dst+(j+v)*n+i;
                            _mm256_storeu_pd(d,  _mm256_fmadd_pd(alpha,lo[v],_mm256_loadu_pd(d)));
                            _mm256_storeu_pd(d+4,_mm256_fmadd_pd(alpha,hi[v],_mm256_loadu_pd(d+4)));
                        }
                    }
            }
    }
    free(panel);
    return info;
}

#undef LU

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
