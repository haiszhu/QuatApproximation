// Steps 4 and 7 at order 8, in FP64: the fits of all patches and the edge integrals of their near targets. Compiled three times,
// RRQ8_FAMILY=1 Laplace, 2 Helmholtz and 3 Stokes.
#include "steps_vr8.cuh"
#include <algorithm>

namespace qa8 {
namespace {
using rrq8::Group;
constexpr int family(int k) { return lp8::stokes(k) ? 3:lp8::helmholtz(k) ? 2:1; }
extern __shared__ double memory[];                     // of shared_bytes

// Step 4. A block fits one patch. fields is scratch, one for each block of the launch.
template<int kernel> __global__ void fit_kernel(int first,const Group *g,const float *sigma,double *fields,double *fit,int *status)
{
    constexpr Layer layer=fit_of(kernel);
    constexpr int M=densities(kernel),in=lp8::inputs(kernel);
    const size_t i=first+blockIdx.x;
    const int me=threadIdx.x;
    const Block team;
    const auto& tables=*reinterpret_cast<const Tables<double>*>(g->fit);
    const Local<double> p=local(g->source[i].patch.frame);
    double *a=memory,*x=fields+size_t(blockIdx.x)*fields_size(kernel,M),*next=a+4*nf*nf,*field1=x;
    if constexpr(M==1) { x=next; next+=right_side(1); }
    else field1+=right_side(M);
    long long *key=reinterpret_cast<long long*>(next);
    const Work<double> work{{a,1},reinterpret_cast<int*>(key+nf),key,{x,1},{field1,1},{field1+field(M),1}};
    sigma+=i*nv*in; fit+=i*fit_size(kernel);
    double d[nv][M<nv ? M:1];
    for(int l=0;l<nv;++l) {
        if constexpr(M==nv) d[l][0]=0;                 // the fits of all modes
        else if constexpr(kernel==RRQ8_STO_SLP) sto3dslp_densities(p,l,sigma+3*l,d[l]);
        else d[l][0]=double(sigma[l]);
    }
    const int code=fit_patch<double,layer,M>(team,tables,p,[&](int l,int s) { return d[l][M<nv ? s:0]; },work,fit,fit+fit_coef(kernel));
    if constexpr(maps_size(layer)>0) if(!code) fit_maps<double,layer>(team,tables,p,work,fit+fit_maps_at(kernel));
    if constexpr(fit_size(kernel)>fit_density(kernel))
        for(int l=me;l<in*nv;l+=blockDim.x) reinterpret_cast<float*>(fit+fit_density(kernel))[l]=sigma[l];
    if(code && !me) atomicOr(status,PG_GPU_SINGULAR);
}

// Step 7. A block takes the near targets of one patch, a thread one target. uc has result_size numbers for each.
template<int kernel> __global__ void translate_kernel(const long long *start,const double *tx,const double *tnx,const unsigned *group,
    const Group *g,const double *fit,const line8::Weights<double> *weights,const double *omega,double *uc)
{
    constexpr Layer layer=fit_of(kernel);
    constexpr Tensor tensor=tensor_of(kernel);
    constexpr int M=densities(kernel),K=rows(layer),nw=line8::components(tensor),out=lp8::outputs(kernel);
    const size_t i=blockIdx.x;
    const long long a=start[i],b=start[i+1];
    const pg8::Frame<double>& f=g->source[i].patch.frame;
    const Local<double> p=local(f);
    const auto& t=g->tables;
    const double *coef=fit+i*fit_size(kernel)+fit_coef(kernel);
    fit+=i*fit_size(kernel);
    for(long long j=rrq8::first_of(group,a,b,rrq8::near_class)+threadIdx.x;j<b;j+=blockDim.x) {
        const long long at=a+rrq8::place_of(group[j]);
        double x[3],normal[3]={0,0,0},left[integrals(layer)],w[nw ? nw:1][ng],*u=uc+j*result_size(kernel);
        rrq8::to_local(f,tx+3*at,x);
        if constexpr(lp8::traction(kernel)) for(int k=0;k<3;++k) normal[k]=pg8::dot(f.rotation[k],tnx+3*at);
        const line8::Weights<double> e=weights[j];
        if constexpr(tensor!=Tensor::none) line8::tensor_weights<double,tensor>(t.gl,t.bary,f.edge,x,normal,e,w);
        target_integrals<double,layer>(fit,x,e.w1,w,omega[j],left);
        if constexpr(M<nv) {
            double h[K][M];
            fields<double,layer,M>(coef,left,h);
            if constexpr(kernel==RRQ8_STO_SLP) sto3dslp_velocity(p,x,h,u);
            else for(int k=0;k<K;++k) u[k]=h[k][0];
        } else {
            double lap[K][nv];
            nodal_rows<double,layer>(*reinterpret_cast<const Tables<double>*>(g->fit),coef,left,lap);
            if constexpr(lp8::helmholtz(kernel)) {
                for(int k=0;k<K;++k) for(int l=0;l<nv;++l) u[k*nv+l]=lap[k][l];
                for(int k=0;k<3;++k) u[K*nv+k]=tx[3*at+k]-f.center[k];
            } else {
                constexpr int in=lp8::inputs(kernel);
                const float *s=reinterpret_cast<const float*>(fit+fit_density(kernel));
                double row[lp8::row_size(kernel)],v[out];
                sto3d_rows<double,double,layer>(p,fit+fit_maps_at(kernel),x,normal,lap,w,Lane<double>{row,1});
                for(int o=0;o<out;++o) v[o]=0;
                for(int o=0;o<out;++o) for(int c=0;c<in;++c) for(int l=0;l<nv;++l) v[o]+=row[(o*in+c)*nv+l]*double(s[in*l+c]);
                for(int o=0;o<out;++o) u[o]=v[o];
            }
        }
    }
}
}

// The kernels of one family. The densities of all patches are fitted 512 patches at a time, because each block needs scratch.
template<int F> int build_fit(int ikernel,int patches,const Group *g,const float *sigma,double *fit)
{
    constexpr int most=512;
    int *status=pg_gpu_status();
    int info=0;
    rrq8::with_kernel(ikernel,[&](auto k) {
        if constexpr(family(k)==F) {
            constexpr int M=densities(k);
            constexpr size_t bytes=shared_bytes<double>(M);
            int64_t scratch;
            pg_gpu_reserve(sizeof(double)*double(std::min(patches,most))*fields_size(k,M),&scratch);
            if(!scratch || !status || cudaFuncSetAttribute(fit_kernel<k>,cudaFuncAttributeMaxDynamicSharedMemorySize,int(bytes))!=cudaSuccess) {
                info=-7;
                return;
            }
            for(int first=0;first<patches;first+=most)
                fit_kernel<k><<<std::min(patches-first,most),rrq8::threads,bytes>>>(first,g,sigma,reinterpret_cast<double*>(scratch),fit,status);
        }
    });
    return info ? info:rrq8::started();
}
template<int F> int translate(int ikernel,int patches,const long long *start,const double *tx,const double *tnx,const unsigned *group,
    const Group *g,const double *fit,const line8::Weights<double> *weights,const double *omega,double *uc)
{
    rrq8::with_kernel(ikernel,[&](auto k) {
        if constexpr(family(k)==F) translate_kernel<k><<<patches,rrq8::threads>>>(start,tx,tnx,group,g,fit,weights,omega,uc);
    });
    return rrq8::started();
}
template int build_fit<RRQ8_FAMILY>(int,int,const Group*,const float*,double*);
template int translate<RRQ8_FAMILY>(int,int,const long long*,const double*,const double*,const unsigned*,const Group*,const double*,
    const line8::Weights<double>*,const double*,double*);
}

#if RRQ8_FAMILY==1
namespace qa4 {                                        // order 4, in steps_vr4.cu
int build_fit(int,int,const void*,const float*,void*);
int translate_edges(int,int,const long long*,const double*,const double*,const unsigned*,const void*,const void*,const void*,const void*,void*);
}
// 0, -3 where there is no code yet, or -7 if CUDA cannot start the kernel. frame, the weights, omega and uc are the arrays of the
// steps before, sigma the densities to fit, and tx, start and tnx those of copy-in.
extern "C" int qa8_gpu_build_fit_r64(const int *ikernel,const int *nv,const int *npatches,const void *frame,const float *sigma,double *fit)
{
    if(*nv==RRQ16_NODES) return qa16_gpu_build_fit_r64(fit);
    if((*nv!=RRQ8_NODES && *nv!=RRQ4_NODES) || !rrq8::known(*ikernel)) return -3;
    if(!*npatches) return 0;
    if(*nv==RRQ4_NODES) return qa4::build_fit(*ikernel,*npatches,frame,sigma,fit);
    const auto run=lp8::stokes(*ikernel) ? qa8::build_fit<3>:lp8::helmholtz(*ikernel) ? qa8::build_fit<2>:qa8::build_fit<1>;
    return run(*ikernel,*npatches,static_cast<const rrq8::Group*>(frame),sigma,fit);
}
extern "C" int qa8_gpu_translate_edge_integrand_r64(const int *ikernel,const int *nv,const int *npatches,const int64_t *m,const long long *start,
    const double *tx,const unsigned *group,const void *frame,const double *fit,const void *weights,
    const double *omega,double *uc,const double *tnx)
{
    if(*nv==RRQ16_NODES) return qa16_gpu_translate_edge_integrand_r64(uc);
    if((*nv!=RRQ8_NODES && *nv!=RRQ4_NODES) || !rrq8::known(*ikernel)) return -3;
    if(!*m) return 0;
    if(*nv==RRQ4_NODES) return qa4::translate_edges(*ikernel,*npatches,start,tx,tnx,group,frame,fit,weights,omega,uc);
    const auto run=lp8::stokes(*ikernel) ? qa8::translate<3>:lp8::helmholtz(*ikernel) ? qa8::translate<2>:qa8::translate<1>;
    return run(*ikernel,*npatches,start,tx,tnx,group,static_cast<const rrq8::Group*>(frame),fit,static_cast<const line8::Weights<double>*>(weights),
        omega,uc);
}
#endif
