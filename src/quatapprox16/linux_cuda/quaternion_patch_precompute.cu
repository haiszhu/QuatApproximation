// FP64 and FP32 VR16 scalar Laplace precomputation, one source patch per block.
// See qa16_build_closepanel_precomp_r64 for the coordinate convention.
#include "qa16_cuda.h"
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace {
constexpr int N=136, plane=N*N, degree=16, terms=153;
constexpr int threads=256;
constexpr int edge_start=160;  // Keep the edge work in separate warps.
template<class T> struct Vec { T x,y,z; };
template<class T> struct Pair { T x,y; };

template<class T>
__device__ Vec<T> load(const T *p) { return {p[0],p[1],p[2]}; }
template<class T>
__device__ void store(T *p,Vec<T> x) { p[0]=x.x; p[1]=x.y; p[2]=x.z; }
template<class T>
__device__ bool valid(Vec<T> x) { return isfinite(x.x) && isfinite(x.y) && isfinite(x.z); }
template<class T>
__device__ Vec<T> operator+(Vec<T> a,Vec<T> b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
template<class T>
__device__ Vec<T> operator-(Vec<T> a,Vec<T> b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
template<class T>
__device__ Vec<T> operator*(T k,Vec<T> a) { return {k*a.x,k*a.y,k*a.z}; }
template<class T>
__device__ Vec<T> operator/(Vec<T> a,T k) { return {a.x/k,a.y/k,a.z/k}; }
template<class T>
__device__ T dot(Vec<T> a,Vec<T> b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
__device__ float product(float a,float b) { return __fmul_rn(a,b); }
__device__ double product(double a,double b) { return __dmul_rn(a,b); }
template<class T>
__device__ Vec<T> cross(Vec<T> a,Vec<T> b) {
    // Round both products identically. A contracted subtraction can leave
    // a nonzero normal even for two identical edge vectors.
    return {product(a.y,b.z)-product(a.z,b.y),
            product(a.z,b.x)-product(a.x,b.z),
            product(a.x,b.y)-product(a.y,b.x)};
}

template<class T>
struct Frame {
    Vec<T> a,b,c,origin;
    T scale;

    __device__ bool init(const T *v,const T *sw) {
        Vec<T> v0=load(v),v1=load(v+3),v2=load(v+6);
        origin=(v0+v1+v2)/T(3);
        Vec<T> dir=v0-origin,normal=cross(v1-v0,v2-v0);
        T length=sqrt(dot(dir,dir)),area2=sqrt(dot(normal,normal));
        if (!(length>0 && area2>0 && isfinite(length) && isfinite(area2))) return false;
        a=dir/length;
        c=normal/area2;
        b=cross(c,a);
        // Keep the CPU summation order for the scale of this sensitive fit.
        T area=0;
        #pragma unroll 4
        for (int i=0;i<N;++i) area+=sw[i];
        if (!(area>0 && isfinite(area))) return false;
        scale=T(1.25)/sqrt(2*area);
        return isfinite(scale) && scale>0;
    }
    __device__ Vec<T> rotate(Vec<T> d) const { return scale*Vec<T>{dot(a,d),dot(b,d),dot(c,d)}; }
    __device__ Vec<T> map(Vec<T> p) const { return rotate(p-origin); }
    __device__ void save(T *f) const {
        store(f,{a.x,b.x,c.x}); store(f+3,{a.y,b.y,c.y}); store(f+6,{a.z,b.z,c.z});
        store(f+9,origin); f[12]=scale;
    }
};

__device__ int index_of(int l,int p) { return l*(l+1)/2+p; }

template<class T>
__device__ Pair<T> factors(int k) {
    int l=0;
    while (index_of(l+1,0)<=k) ++l;
    int p=k-index_of(l,0);
    if (p==l) return {p ? sqrt(T(2*p-1)/(2*p)) : T(1),0};
    if (p+1==l) return {sqrt(T(2*p+1)),0};
    T den=sqrt(T((l-p)*(l+p)));
    return {(2*l-1)/den,sqrt(T((l+p-1)*(l-p-1)))/den};
}

// Harmonic axes are (y,z,x). Only diagonal modes need complex arithmetic
// on the surface. All off-diagonal factors are real and MD uses Im(dY).
template<class T>
__device__ Pair<T> diagonal(Pair<T> u,T k,Vec<T> x) {
    T a=-k*x.y,b=-k*x.z;
    return {a*u.x-b*u.y,a*u.y+b*u.x};
}

template<class T>
struct Mode {
    T value;
    Vec<T> g;
};

template<int order=degree,class T,class R,class Emit>
__device__ void surface_modes(Vec<T> x,const Pair<R> *tab,Emit emit) {
    Pair<T> y{1,0},dy{};
    T r2=x.y*x.y+x.z*x.z+x.x*x.x;
    for (int p=1;p<=order;++p) {
        T k=tab[index_of(p,p)].x;
        // The diagonal is analytic in y+i*z, so Im(d/dz)=Re(d/dy).
        dy={-k*(x.y*dy.x-x.z*dy.y+y.x),-k*(x.y*dy.y+x.z*dy.x+y.y)};
        y=diagonal(y,k,x);
        Mode<T> last{},cur{y.y,{0,dy.y,dy.x}};
        for (int l=p;l<=order;++l) {
            int m=l*(l-1)/2+p-1;
            emit(m,cur);
            if (l==order) break;
            auto a=tab[index_of(l+1,p)];
            Pair<T> t{a.x,a.y};
            Mode<T> next;
            next.value=(t.x*x.x)*cur.value-(t.y*r2)*last.value;
            next.g=t.x*(x.x*cur.g+Vec<T>{cur.value,0,0})-t.y*(r2*last.g+T(2)*last.value*x);
            last=cur;
            cur=next;
        }
    }
}

template<int order,class T>
__device__ void surface(int row,Vec<T> x,const Pair<T> *tab,T *grad,T *lu,T *fm) {
    surface_modes<order>(x,tab,[&](int m,Mode<T> cur) {
            // Three MD rows of blocks (X,Y,Z), with node as the fast index.
            if (fm) fm[m*N+row]=cur.value;
            T *dst=grad+3*N*m+row;
            dst[0]=cur.g.x; dst[N]=cur.g.y; dst[2*N]=cur.g.z;
            // The FP32 factorizer stores each quaternion contiguously, with
            // the source node as column. Adjacent lanes write adjacent float4s.
            if constexpr (std::is_same_v<T,float> && order==degree)
                reinterpret_cast<float4*>(lu)[m*N+row]=make_float4(0,-cur.g.x,-cur.g.y,-cur.g.z);
    });
}

// Differentiate the same MD recurrence to evaluate grad_s f directly
// at the VR nodes. The edge trace only needs the original scalar row.
template<class T> struct Jet {
    T v;
    Vec<T> g;
    __device__ Jet(T value=0,Vec<T> gradient={}) : v(value),g(gradient) {}
    __device__ Jet operator+(Jet a) const { return {v+a.v,g+a.g}; }
    __device__ Jet operator-(Jet a) const { return {v-a.v,g-a.g}; }
    __device__ Jet operator-() const { return {-v,T(-1)*g}; }
    __device__ Jet operator*(Jet a) const { return {v*a.v,v*a.g+a.v*g}; }
};

template<int columns=1,class T>
__global__ void fit_trace(int n,const T *frames,const T *sx,const T *normal,
        const T *boundary,const T *coeff,T *gradient,T *values) {
    const size_t p=blockIdx.x;
    const int i=threadIdx.x;
    __shared__ Pair<T> tab[terms];
    // The three Cartesian fits on the same patch share the Hessian
    // recurrence at VR nodes and the first derivatives at all edge nodes.
    __shared__ Vec<T> a[columns][N];
    const size_t stride=size_t(gridDim.x)*N;
    if(i<terms) tab[i]=factors<T>(i);
    if(i<N) {
        #pragma unroll
        for(int c=0;c<columns;c++) a[c][i]=load(coeff+4*(p*N+i+c*stride)+1);
    }
    __syncthreads();
    const T *f=frames+13*p;
    auto map=[&](Vec<T> pos) {
        Vec<T> x=pos-load(f+9);
        return f[12]*(x.x*load(f)+x.y*load(f+3)+x.z*load(f+6));
    };
    if(i<N) {
        using J=Jet<T>;
        const Vec<T> x=map(load(sx+3*(p*N+i)));
        const Vec<J> v{{x.x,{1,0,0}},{x.y,{0,1,0}},{x.z,{0,0,1}}};
        Vec<T> g[columns]{};
        surface_modes(v,tab,[&](int m,Mode<J> r) {
            #pragma unroll
            for(int c=0;c<columns;c++) {
                const auto w=a[c][m];
                g[c]=g[c]-(w.x*r.g.x.g+w.y*r.g.y.g+w.z*r.g.z.g);
            }
        });
        const Vec<T> u=load(normal+3*(p*N+i));
        #pragma unroll
        for(int c=0;c<columns;c++) {
            Vec<T> h=f[12]*Vec<T>{dot(load(f),g[c]),dot(load(f+3),g[c]),dot(load(f+6),g[c])};
            store(gradient+3*(p*N+i+c*stride),h-dot(u,h)*u);
        }
    }
    for(int k=i;k<15*n;k+=blockDim.x) {
        const size_t e=p*3+k/(5*n);
        const auto v=map(load(boundary+3*(e*5*n+k%(5*n))));
        T value[columns]{};
        surface_modes(v,tab,[&](int m,Mode<T> r) {
            #pragma unroll
            for(int c=0;c<columns;c++) value[c]-=dot(a[c][m],r.g);
        });
        #pragma unroll
        for(int c=0;c<columns;c++) values[(p+c*gridDim.x)*15*n+k]=value[c];
    }
}

// The fused edge evaluator applies the gradient transform to coefficients.
// Emit degrees 1..15 (DLP) or 1..16 (SLP) directly, in negative order,
// with the real order-zero term followed by real/imaginary pairs.
template<int rows,bool slp,class T>
__device__ void edge_modes(int i,Vec<T> x,const Pair<T> *tab,T *h) {
    T r2=x.y*x.y+x.z*x.z+x.x*x.x;
    Pair<T> diag{1,0};
    constexpr int limit=slp ? degree+1 : degree;
    for (int p=0;p<limit;++p) {
        if (p) diag=diagonal(diag,tab[index_of(p,p)].x,x);
        Pair<T> last{},cur=diag;
        for (int l=p;l<limit;++l) {
            if (l) {
                int col=l*l-1+(p ? 2*p-1 : 0);
                h[rows*col+i]=cur.x;
                if (p) h[rows*(col+1)+i]=-cur.y;
            }
            if (l==limit-1) break;
            Pair<T> t=tab[index_of(l+1,p)];
            T a=t.x*x.x,b=t.y*r2;
            Pair<T> next{a*cur.x-b*last.x,a*cur.y-b*last.y};
            last=cur;
            cur=next;
        }
    }
    if constexpr(!slp) h[255*rows+i]=0;
}

// FP64 uses one private tile per warp to convert coalesced MD stores into
// contiguous Q^H columns without an extra launch.
template<int tile>
__device__ void transpose_grad(const double *grad,double *lu) {
    constexpr int stride=tile+1;
    __shared__ double tmp[threads/32][tile][stride];
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    int x=lane%tile,y=lane/tile;
    constexpr int width=(N+tile-1)/tile;
    for (int tile_id=warp;tile_id<width*width;tile_id+=blockDim.x/32) {
        int i=tile*(tile_id/width),j=tile*(tile_id%width);
        #pragma unroll
        for (int c=0;c<3;c++) {
            #pragma unroll
            for (int k=y;k<tile;k+=32/tile)
                if (i+x<N && j+k<N) tmp[warp][k][x]=grad[(3*(j+k)+c)*N+i+x];
            __syncwarp();
            #pragma unroll
            for (int k=y;k<tile;k+=32/tile) {
                if (i+k<N && j+x<N) {
                    int dst=(i+k)*N+j+x;
                    if (c==0) lu[dst]=0;
                    lu[(c+1)*plane+dst]=-tmp[warp][x][k];
                }
            }
            __syncwarp();
        }
    }
}

template<int rows,bool slp,int fit_degree,class T>
__global__ void __launch_bounds__(threads,4) prepare(const T *sx,const T *sw,const T *vertices,
    const T *edge,const T *deriv,T *frames,T *grad,T *lu,
    T *fm,T *local_edge,T *local_deriv,T *h,int *info) {
    static_assert(edge_start+rows<=threads && N<=edge_start && terms<=threads);
    const size_t p=blockIdx.x;
    int i=threadIdx.x,j=i-edge_start;
    __shared__ Frame<T> frame;
    __shared__ T depth[N];
    __shared__ Pair<T> tab[terms];
    bool bad=i==0 && !frame.init(vertices+9*p,sw+N*p);
    if (i<terms) tab[i]=factors<T>(i);
    Vec<T> x{},d{};
    if (i<N) x=load(sx+3*(p*N+i));
    if (j>=0 && j<rows) {
        x=load(edge+3*(p*rows+j));
        d=load(deriv+3*(p*rows+j));
    }
    if (__syncthreads_or(bad || !valid(x) || !valid(d))) {
        if (i==0) info[p]=1;
        return;
    }
    if (i<N) depth[i]=dot(frame.c,x-frame.origin);
    __syncthreads();
    if (i==0) {
        T low=0;
        for (int k=0;k<N;++k) low=fmin(low,depth[k]);
        frame.origin=frame.origin-(T(1.25)*(-low))*frame.c;
    }
    __syncthreads();
    Vec<T> point{},tangent{};
    if (i<N || (j>=0 && j<rows)) point=frame.map(x);
    if (j>=0 && j<rows) tangent=frame.rotate(d);
    if (__syncthreads_or(!valid(point) || !valid(tangent))) {
        if (i==0) info[p]=1;
        return;
    }
    if (i==0) {
        frame.save(frames+13*p);
        info[p]=0;
    }
    constexpr int stride=N*fit_degree*(fit_degree+1)/2;
    if (i<N) surface<fit_degree>(i,point,tab,grad+3*stride*p,lu ? lu+4*plane*p : nullptr,
                                 fm ? fm+stride*p : nullptr);
    if (j>=0 && j<rows) {
        store(local_edge+3*(p*rows+j),point);
        store(local_deriv+3*(p*rows+j),tangent);
        edge_modes<rows,slp>(j,point,tab,h+(slp ? 288 : 256)*rows*p);
    }
    if constexpr (std::is_same_v<T,double>) {
        __syncthreads();
        transpose_grad<16>(grad+3*plane*p,lu+4*plane*p);
    }
}

template<class T>
__global__ void local_targets(const int *off,const T *frames,const T *tx,T *out) {
    size_t p=blockIdx.x;
    // R is column major in frame. No frame loads for empty ranges.
    const T *f=frames+13*p;
    for (size_t j=size_t(off[p])+threadIdx.x;j<size_t(off[p+1]);j+=blockDim.x) {
        Vec<T> x=load(tx+3*j)-load(f+9);
        store(out+3*j,f[12]*(x.x*load(f)+x.y*load(f+3)+x.z*load(f+6)));
    }
}

template<bool slp,int fit_degree=degree,class T>
cudaError_t launch_prepare(int count,int order,
    const T *sx,const T *sw,const T *vertices,const T *edge,
    const T *deriv,T *frame,T *grad,T *lu,T *fm,
    T *local_edge,T *local_deriv,T *harmonics,int *info,cudaStream_t stream) {
    if (count<0 || (order!=16 && order!=24)) return cudaErrorInvalidValue;
    if (!count) return cudaSuccess;
    if (!sx || !sw || !vertices || !edge || !deriv || !frame || !grad || (fit_degree==degree && !lu) || (slp && !fm) ||
        !local_edge || !local_deriv || !harmonics || !info) return cudaErrorInvalidValue;
    if constexpr (std::is_same_v<T,float>) {
        if (reinterpret_cast<std::uintptr_t>(lu)%alignof(float4)) return cudaErrorInvalidValue;
    }
    if (order==16)
        prepare<48,slp,fit_degree><<<count,threads,0,stream>>>(sx,sw,vertices,edge,deriv,frame,grad,lu,fm,
                                            local_edge,local_deriv,harmonics,info);
    else
        prepare<72,slp,fit_degree><<<count,threads,0,stream>>>(sx,sw,vertices,edge,deriv,frame,grad,lu,fm,
                                            local_edge,local_deriv,harmonics,info);
    return cudaGetLastError();
}

template<class T>
cudaError_t launch_targets(int count,const int *offsets,
    const T *frame,const T *tx,T *local_tx,cudaStream_t stream) {
    if (count<0) return cudaErrorInvalidValue;
    if (!count) return cudaSuccess;
    if (!offsets || !frame || !tx || !local_tx) return cudaErrorInvalidValue;
    local_targets<<<count,128,0,stream>>>(offsets,frame,tx,local_tx);
    return cudaGetLastError();
}
} // namespace

extern "C" cudaError_t qa16_cuda_lap3ddlp_precompute_r64(int count,int order,
    const double *sx,const double *sw,const double *vertices,const double *edge,
    const double *deriv,double *frame,double *grad,double *lu,double *fm,
    double *local_edge,double *local_deriv,double *harmonics,int *info,cudaStream_t stream) {
    return launch_prepare<false>(count,order,sx,sw,vertices,edge,deriv,frame,grad,lu,fm,
                          local_edge,local_deriv,harmonics,info,stream);
}

extern "C" cudaError_t qa16_cuda_local_targets_r64(int count,const int *offsets,
    const double *frame,const double *tx,double *local_tx,cudaStream_t stream) {
    return launch_targets(count,offsets,frame,tx,local_tx,stream);
}

extern "C" cudaError_t qa16_cuda_lap3ddlp_precompute_r32(int count,int order,
    const float *sx,const float *sw,const float *vertices,const float *edge,
    const float *deriv,float *frame,float *grad,float *lu,float *fm,
    float *local_edge,float *local_deriv,float *harmonics,int *info,cudaStream_t stream) {
    return launch_prepare<false>(count,order,sx,sw,vertices,edge,deriv,frame,grad,lu,fm,
                          local_edge,local_deriv,harmonics,info,stream);
}

extern "C" cudaError_t qa16_cuda_local_targets_r32(int count,const int *offsets,
    const float *frame,const float *tx,float *local_tx,cudaStream_t stream) {
    return launch_targets(count,offsets,frame,tx,local_tx,stream);
}

extern "C" cudaError_t qa16_cuda_lap3dslp_precompute_r64(int count,int order,
    const double *sx,const double *sw,const double *vertices,const double *edge,
    const double *deriv,double *frame,double *grad,double *lu,double *fm,
    double *local_edge,double *local_deriv,double *harmonics,int *info,cudaStream_t stream) {
    return launch_prepare<true>(count,order,sx,sw,vertices,edge,deriv,frame,grad,lu,fm,
                          local_edge,local_deriv,harmonics,info,stream);
}

extern "C" cudaError_t qa16_cuda_lap3dslp_precompute_r32(int count,int order,
    const float *sx,const float *sw,const float *vertices,const float *edge,
    const float *deriv,float *frame,float *grad,float *lu,float *fm,
    float *local_edge,float *local_deriv,float *harmonics,int *info,cudaStream_t stream) {
    return launch_prepare<true>(count,order,sx,sw,vertices,edge,deriv,frame,grad,lu,fm,
                          local_edge,local_deriv,harmonics,info,stream);
}

extern "C" cudaError_t qa16_cuda_fit_trace_r64(int count,int order,const double *frame,const double *sx,
    const double *snx,const double *boundary,const double *a,double *grad,double *edge_values,cudaStream_t stream) {
    if(!count) return cudaSuccess;
    if(count<0 || (order!=16 && order!=24) || !frame || !sx || !snx || !boundary ||
       !a || !grad || !edge_values) return cudaErrorInvalidValue;
    fit_trace<<<count,256,0,stream>>>(order,frame,sx,snx,boundary,a,grad,edge_values);
    return cudaGetLastError();
}
extern "C" cudaError_t qa16_cuda_fit_trace3_r64(int count,int order,const double *frame,const double *sx,
    const double *snx,const double *boundary,const double *a,double *grad,double *edge_values,cudaStream_t stream) {
    if(!count) return cudaSuccess;
    if(count<0 || (order!=16 && order!=24) || !frame || !sx || !snx || !boundary ||
       !a || !grad || !edge_values) return cudaErrorInvalidValue;
    fit_trace<3><<<count,256,0,stream>>>(order,frame,sx,snx,boundary,a,grad,edge_values);
    return cudaGetLastError();
}
extern "C" cudaError_t qa16_cuda_fit_trace_r32(int count,int order,const float *frame,const float *sx,
    const float *snx,const float *boundary,const float *a,float *grad,float *edge_values,cudaStream_t stream) {
    if(!count) return cudaSuccess;
    if(count<0 || (order!=16 && order!=24) || !frame || !sx || !snx || !boundary ||
       !a || !grad || !edge_values) return cudaErrorInvalidValue;
    fit_trace<<<count,256,0,stream>>>(order,frame,sx,snx,boundary,a,grad,edge_values);
    return cudaGetLastError();
}

extern "C" cudaError_t qa16_cuda_precompute_qr8_r32(int count,int order,
    const float *sx,const float *sw,const float *vertices,const float *edge,
    const float *deriv,float *frame,float *grad,float *fm,
    float *local_edge,float *local_deriv,float *harmonics,int *info,cudaStream_t stream) {
    static_assert(QA16_QR8_MODES==8*9/2);
    auto run=fm ? launch_prepare<true,8,float> : launch_prepare<false,8,float>;
    return run(count,order,sx,sw,vertices,edge,deriv,frame,grad,nullptr,fm,
               local_edge,local_deriv,harmonics,info,stream);
}
