// FP64 and FP32 scalar DLP and SLP fits with one step of compensated iterative refinement.
#include "qa16_cuda.h"
#include <cstdint>
#include <type_traits>

namespace {
constexpr int n = 136, tile_width = 8;
static_assert(n % tile_width == 0);

__device__ __forceinline__ float mul_rn(float a, float b) { return __fmul_rn(a,b); }
__device__ __forceinline__ double mul_rn(double a, double b) { return __dmul_rn(a,b); }
__device__ __forceinline__ float add_rn(float a, float b) { return __fadd_rn(a,b); }
__device__ __forceinline__ double add_rn(double a, double b) { return __dadd_rn(a,b); }
__device__ __forceinline__ float sub_rn(float a, float b) { return __fsub_rn(a,b); }
__device__ __forceinline__ double sub_rn(double a, double b) { return __dsub_rn(a,b); }

template<class T>
struct Q { T r, i, j, k; };

template<class T>
__device__ __forceinline__ Q<T> load(const T *lu, int row, int col)
{
    if constexpr (std::is_same_v<T,float>) {
        float4 v = reinterpret_cast<const float4 *>(lu)[row*n+col];
        return {v.x,v.y,v.z,v.w};
    }
    const T *p = lu + col*n + row;
    return {p[0], p[n*n], p[2*n*n], p[3*n*n]};
}

template<class T>
__device__ __forceinline__ Q<T> rounded_product(Q<T> a, Q<T> b)
{
    return {mul_rn(a.r,b.r) - mul_rn(a.i,b.i) - mul_rn(a.j,b.j) - mul_rn(a.k,b.k),
            mul_rn(a.r,b.i) + mul_rn(a.i,b.r) + mul_rn(a.j,b.k) - mul_rn(a.k,b.j),
            mul_rn(a.r,b.j) - mul_rn(a.i,b.k) + mul_rn(a.j,b.r) + mul_rn(a.k,b.i),
            mul_rn(a.r,b.k) + mul_rn(a.i,b.j) - mul_rn(a.j,b.i) + mul_rn(a.k,b.r)};
}

template<class T>
__device__ __forceinline__ Q<T> update(Q<T> v, Q<T> a, Q<T> x)
{
    // v -= conj(a) * x
    return {v.r-a.r*x.r-a.i*x.i-a.j*x.j-a.k*x.k,
            v.i-a.r*x.i+a.i*x.r+a.j*x.k-a.k*x.j,
            v.j-a.r*x.j-a.i*x.k+a.j*x.r+a.k*x.i,
            v.k-a.r*x.k+a.i*x.j-a.j*x.i+a.k*x.r};
}

template<class T>
__device__ __forceinline__ Q<T> rounded_update(Q<T> v, Q<T> a, Q<T> x)
{
    Q<T> p = rounded_product({a.r,-a.i,-a.j,-a.k}, x);
    return {v.r-p.r, v.i-p.i, v.j-p.j, v.k-p.k};
}

template<class T>
__device__ __forceinline__ int exponent(Q<T> v)
{
    int e;
    frexp(fmax(fmax(fabs(v.r),fabs(v.i)), fmax(fabs(v.j),fabs(v.k))), &e);
    return e;
}

template<class T>
__device__ __forceinline__ Q<T> scale(Q<T> v, int e)
{
    // Use a single normal power of two when representable.
    if constexpr (std::is_same_v<T,float>) {
        if (e>=-126 && e<=127) {
            float f = __int_as_float((e+127)<<23);
            return {v.r*f,v.i*f,v.j*f,v.k*f};
        }
        return {scalbnf(v.r,e), scalbnf(v.i,e), scalbnf(v.j,e), scalbnf(v.k,e)};
    } else if (e>=-1022 && e<=1023) {
        T f = __hiloint2double((e+1023)<<20,0);
        return {v.r*f,v.i*f,v.j*f,v.k*f};
    }
    return {scalbn(v.r,e), scalbn(v.i,e), scalbn(v.j,e), scalbn(v.k,e)};
}

template<class T>
struct Diagonal {
    Q<T> normalized_inverse;
    int power;

    __device__ void prepare(Q<T> p)
    {
        power = exponent(p);
        p = scale(p,-power);
        T norm = mul_rn(p.r,p.r) + mul_rn(p.i,p.i) + mul_rn(p.j,p.j) + mul_rn(p.k,p.k);
        normalized_inverse = {p.r/norm, p.i/norm, p.j/norm, p.k/norm};
    }

    // Left division by the conjugate pivot. Normalize the RHS as well
    // as the pivot to protect the intermediate quaternion product.
    __device__ Q<T> apply(Q<T> rhs) const
    {
        int e = exponent(rhs);
        return scale(rounded_product(normalized_inverse,scale(rhs,-e)),e-power);
    }
};

// P*Q^H=L*U. Apply U^-H and L^-H in registers, broadcasting each
// completed row to the other threads. Scatter by P^T in the caller.
template<bool first, class T>
__device__ __forceinline__ Q<T> solve(const T *lu, Q<T> v, const Diagonal<T> &diag,
                                     Q<T> *solved, Q<T> (*tile)[tile_width+1], int i)
{
    #pragma unroll 1
    for (int j=0; j<n; ++j) {
        if (i==j) solved[j] = v = diag.apply(v);
        __syncthreads();
        // Preserve the CPU product rounding in the initial U^H sweep.
        // FMA contraction here perturbs the correction on sensitive patches.
        if (i>j) {
            if constexpr (first || std::is_same_v<T,float>) v = rounded_update(v,load(lu,j,i),solved[j]);
            else v = update(v,load(lu,j,i),solved[j]);
        }
    }
    if constexpr (std::is_same_v<T,float>) {
        // VR16 is sensitive to rounding in both FP32 solves. Load eight
        // adjacent columns of the row-major L factor cooperatively. Pad
        // the tile so a column read spreads across shared memory banks.
        __syncthreads();
        for (int base=n-tile_width; base>=0; base-=tile_width) {
            #pragma unroll
            for (int t=i; t<tile_width*n; t+=n) {
                int col = t%tile_width, row = t/tile_width;
                if (row>base) tile[row][col] = load(lu,row,base+col);
            }
            __syncthreads();
            #pragma unroll 1
            for (int row=base+tile_width-1; row>=base; --row) {
                // All products are independent. The row owner subtracts
                // them in the CPU's ascending column order.
                if (i>row) {
                    Q<T> m = tile[i][row-base];
                    solved[i] = rounded_product(Q<T>{m.r,-m.i,-m.j,-m.k},v);
                }
                __syncthreads();
                if (i==row) {
                    #pragma unroll 4
                    for (int j=row+1; j<n; ++j) {
                        Q<T> x = solved[j];
                        v.r -= x.r;
                        v.i -= x.i;
                        v.j -= x.j;
                        v.k -= x.k;
                    }
                }
                __syncthreads();
            }
        }
    } else {
        #pragma unroll 1
        for (int j=n-1; j>=0; --j) {
            if (i==j) solved[j] = v;
            __syncthreads();
            if (i<j) v = update(v,load(lu,j,i),solved[j]);
        }
    }
    return v;
}

template<class T>
struct Sum {
    T hi, lo;

    // Error-free product split and TwoSum. Retain the rounded operations
    // explicitly even when nvcc contracts ordinary arithmetic into FMAs.
    __device__ void add(T a, T b)
    {
        T p = mul_rn(a,b);
        T next = add_rn(hi,p);
        T part = sub_rn(next,hi);
        T err = add_rn(sub_rn(hi,sub_rn(next,part)),sub_rn(p,part));
        lo = add_rn(lo,add_rn(fma(a,b,-p),err));
        hi = next;
    }
};

// Form sigma - MD*x from the three gradient blocks. Traverse the
// nonzero entries of each row in the same column order as Fortran.
template<class T>
__device__ __forceinline__ Q<T> residual(const T *g, Q<T> rhs, const Q<T> *x, int i)
{
    Sum<T> r{rhs.r,0}, a{rhs.i,0}, b{rhs.j,0}, c{rhs.k,0};
    #pragma unroll 4
    for (int j=0; j<n; ++j) {
        const T *p = g + 3*n*j + i;
        a.add(-p[0],x[j].r);
        b.add(-p[n],x[j].r);
        c.add(-p[2*n],x[j].r);
    }
    #pragma unroll 4
    for (int j=0; j<n; ++j) {
        const T *p = g + 3*n*j + i;
        r.add( p[0],x[j].i);
        b.add(-p[2*n],x[j].i);
        c.add( p[n],x[j].i);
    }
    #pragma unroll 4
    for (int j=0; j<n; ++j) {
        const T *p = g + 3*n*j + i;
        r.add( p[n],x[j].j);
        a.add( p[2*n],x[j].j);
        c.add(-p[0],x[j].j);
    }
    #pragma unroll 4
    for (int j=0; j<n; ++j) {
        const T *p = g + 3*n*j + i;
        r.add( p[2*n],x[j].k);
        a.add(-p[n],x[j].k);
        b.add( p[0],x[j].k);
    }
    return {r.hi+r.lo,a.hi+a.lo,b.hi+b.lo,c.hi+c.lo};
}

// Apply the same refined quaternion solve to either right-hand side.
template<class T>
__device__ __forceinline__ Q<T> refined(const T *grad, const T *lu, Q<T> rhs,
    const Diagonal<T>& diag, int i, int dst, Q<T>* solved, Q<T>* x, Q<T> (*tile)[tile_width+1])
{
    Q<T> v=solve<true>(lu,rhs,diag,solved,tile,i);
    x[dst]=v;
    __syncthreads();
    Q<T> r=residual(grad,rhs,x,i);
    Q<T> c=solve<false>(lu,r,diag,solved,tile,i);
    return {v.r+c.r,v.i+c.i,v.j+c.j,v.k+c.k};
}

template<bool slp,bool slpn=false,bool vector_rhs=false,int columns=1,class T>
__global__ void fit(const T *__restrict__ grad, const T *__restrict__ sigma,
                    const T *__restrict__ lu, const int *__restrict__ pivots,
                    const int *__restrict__ info, T *__restrict__ a,
                    const T *normal=nullptr, const T *frame=nullptr, const T *fm=nullptr)
{
    const size_t p = blockIdx.x;
    if (info[p] != 0) return;
    // Adjacent lanes handle all columns of the same row, sharing LU
    // and gradient loads. Pad the shared slabs to separate their banks.
    static_assert(columns==1 || (vector_rhs && std::is_same_v<T,double>));
    constexpr int pitch=n+(columns>1);
    const int i=threadIdx.x/columns, c=threadIdx.x%columns;
    const size_t patch=p+size_t(c)*gridDim.x;
    lu += p*4*n*n;
    __shared__ Q<T> rows[columns][pitch], solutions[columns][pitch];
    Q<T> *solved=rows[c], *x=solutions[c];
    __shared__ int swaps[n];
    __shared__ Q<T> tile[std::is_same_v<T,float> ? n : 1][tile_width+1];
    const T density = vector_rhs ? T(0) : sigma[p*n+i];
    if(c==0) swaps[i] = pivots[p*n+i]-1;
    Diagonal<T> diag;
    diag.prepare(load(lu,i,i));
    __syncthreads();

    // Trace the reverse pivot sequence once for both solutions.
    int dst = i;
    #pragma unroll 4
    for (int j=n-1; j>=0; --j) {
        int k = swaps[j];
        dst = dst==j ? k : dst==k ? j : dst;
    }
    grad += p*3*n*n;
    Q<T> rhs{density,0,0,0};
    T *out=a+(patch*(slp ? 2 : 1)*n+dst)*4;
    if constexpr(vector_rhs) {
        const T *v=sigma+3*(patch*n+i);
        rhs={0,v[0],v[1],v[2]};
    }
    if constexpr(slp || slpn) {
        // d fits [0, sigma R n]. Rotation is unscaled and column major.
        const T *u=normal+3*(p*n+i), *f=frame+13*p;
        rhs={0,density*(f[0]*u[0]+f[3]*u[1]+f[6]*u[2]),
               density*(f[1]*u[0]+f[4]*u[1]+f[7]*u[2]),
               density*(f[2]*u[0]+f[5]*u[1]+f[8]*u[2])};
    }
    if constexpr(slp) {
        Q<T> d=refined(grad,lu,rhs,diag,i,dst,solved,x,tile);
        x[dst]=d;
        out[4*n]=d.r; out[4*n+1]=d.i; out[4*n+2]=d.j; out[4*n+3]=d.k;
        __syncthreads();
        // Reuse the same factor for g, with right-hand side -F d.
        Sum<T> r{},a1{},a2{},a3{};
        for(int j=0;j<n;++j) {
            const T h=-fm[(p*n+j)*n+i];
            r.add(h,x[j].r); a1.add(h,x[j].i);
            a2.add(h,x[j].j); a3.add(h,x[j].k);
        }
        rhs={r.hi+r.lo,a1.hi+a1.lo,a2.hi+a2.lo,a3.hi+a3.lo};
        __syncthreads();
    }
    const Q<T> v=refined(grad,lu,rhs,diag,i,dst,solved,x,tile);
    out[0]=v.r; out[1]=v.i; out[2]=v.j; out[3]=v.k;
}
} // namespace

extern "C" cudaError_t qa16_cuda_lap3ddlp_fit_r64(int count, const double *grad, const double *sigma,
    const double *lu, const int *pivots, const int *info, double *a, cudaStream_t stream)
{
    if (count==0) return cudaSuccess;
    if (count<0 || !grad || !sigma || !lu || !pivots || !info || !a) return cudaErrorInvalidValue;
    fit<false><<<count,n,0,stream>>>(grad,sigma,lu,pivots,info,a);
    return cudaGetLastError();
}

extern "C" cudaError_t qa16_cuda_lap3ddlp_fit_r32(int count, const float *grad, const float *sigma,
    const float *lu, const int *pivots, const int *info, float *a, cudaStream_t stream)
{
    if (count==0) return cudaSuccess;
    if (count<0 || !grad || !sigma || !lu || !pivots || !info || !a) return cudaErrorInvalidValue;
    if (reinterpret_cast<std::uintptr_t>(lu)%alignof(float4)) return cudaErrorInvalidValue;
    fit<false><<<count,n,0,stream>>>(grad,sigma,lu,pivots,info,a);
    return cudaGetLastError();
}

extern "C" cudaError_t qa16_cuda_lap3dslp_fit_r64(int count, const double *grad, const double *sigma,
    const double *lu, const int *pivots, const int *info, const double *normal,
    const double *frame, const double *fm, double *a, cudaStream_t stream)
{
    if (!count) return cudaSuccess;
    if (count<0 || !grad || !sigma || !lu || !pivots || !info || !normal || !frame || !fm || !a)
        return cudaErrorInvalidValue;
    fit<true><<<count,n,0,stream>>>(grad,sigma,lu,pivots,info,a,normal,frame,fm);
    return cudaGetLastError();
}

extern "C" cudaError_t qa16_cuda_lap3dslp_fit_r32(int count, const float *grad, const float *sigma,
    const float *lu, const int *pivots, const int *info, const float *normal,
    const float *frame, const float *fm, float *a, cudaStream_t stream)
{
    if (!count) return cudaSuccess;
    if (count<0 || !grad || !sigma || !lu || !pivots || !info || !normal || !frame || !fm || !a)
        return cudaErrorInvalidValue;
    if (reinterpret_cast<std::uintptr_t>(lu)%alignof(float4)) return cudaErrorInvalidValue;
    fit<true><<<count,n,0,stream>>>(grad,sigma,lu,pivots,info,a,normal,frame,fm);
    return cudaGetLastError();
}

extern "C" cudaError_t qa16_cuda_lap3dslpn_fit_r64(int count, const double *grad, const double *sigma,
    const double *lu, const int *pivots, const int *info, const double *normal,
    const double *frame, double *a, cudaStream_t stream)
{
    if (!count) return cudaSuccess;
    if (count<0 || !grad || !sigma || !lu || !pivots || !info || !normal || !frame || !a)
        return cudaErrorInvalidValue;
    fit<false,true><<<count,n,0,stream>>>(grad,sigma,lu,pivots,info,a,normal,frame);
    return cudaGetLastError();
}

extern "C" cudaError_t qa16_cuda_lap3dslpn_fit_r32(int count, const float *grad, const float *sigma,
    const float *lu, const int *pivots, const int *info, const float *normal,
    const float *frame, float *a, cudaStream_t stream)
{
    if (!count) return cudaSuccess;
    if (count<0 || !grad || !sigma || !lu || !pivots || !info || !normal || !frame || !a)
        return cudaErrorInvalidValue;
    if (reinterpret_cast<std::uintptr_t>(lu)%alignof(float4)) return cudaErrorInvalidValue;
    fit<false,true><<<count,n,0,stream>>>(grad,sigma,lu,pivots,info,a,normal,frame);
    return cudaGetLastError();
}

extern "C" cudaError_t qa16_cuda_vector_fit_r64(int count,const double *grad,const double *vector,
    const double *lu,const int *pivots,const int *info,double *a,cudaStream_t stream) {
    if(!count) return cudaSuccess;
    if(count<0 || !grad || !vector || !lu || !pivots || !info || !a) return cudaErrorInvalidValue;
    fit<false,false,true><<<count,n,0,stream>>>(grad,vector,lu,pivots,info,a);
    return cudaGetLastError();
}
extern "C" cudaError_t qa16_cuda_vector_fit_r32(int count,const float *grad,const float *vector,
    const float *lu,const int *pivots,const int *info,float *a,cudaStream_t stream) {
    if(!count) return cudaSuccess;
    if(count<0 || !grad || !vector || !lu || !pivots || !info || !a) return cudaErrorInvalidValue;
    if(reinterpret_cast<std::uintptr_t>(lu)%alignof(float4)) return cudaErrorInvalidValue;
    fit<false,false,true><<<count,n,0,stream>>>(grad,vector,lu,pivots,info,a);
    return cudaGetLastError();
}

extern "C" cudaError_t qa16_cuda_vector_fit_many_r64(int count,int nrhs,const double *grad,const double *vector,
    const double *lu,const int *pivots,const int *info,double *a,cudaStream_t stream) {
    if(!count) return cudaSuccess;
    if(count<0 || !grad || !vector || !lu || !pivots || !info || !a) return cudaErrorInvalidValue;
    if(nrhs==3) fit<false,false,true,3><<<count,3*n,0,stream>>>(grad,vector,lu,pivots,info,a);
    else if(nrhs==4) fit<false,false,true,4><<<count,4*n,0,stream>>>(grad,vector,lu,pivots,info,a);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
