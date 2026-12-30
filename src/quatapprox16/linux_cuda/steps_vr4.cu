// Steps 4 and 7 at order 4: the fits of all patches, in FP64, and the edge integrals of their near targets.
#include "edges_vr4.cuh"

namespace qa4 {
namespace {
using rrq4::Group; using rrq4::real;
constexpr int team=32;                                 // threads that fit a patch

// Step 4. A block fits one patch.
template<int kernel> __global__ void fit_kernel(const Group *g,const float *sigma,real *fit,int *status)
{
    const size_t i=blockIdx.x;
    const auto& p=g->source[i].frame;
    const auto& t=g->tables;
    const int me=threadIdx.x;
    bool regular;
    sigma+=i*nv*lp8::inputs(kernel); fit+=i*fit_size(kernel);
    if constexpr(quaternion(kernel)) {
        __shared__ Quaternion m[(nv-1)*nv];
        Quaternion a[nv];
        regular=quaternion_fit(p.x,[&](int j) {
            return kernel==RRQ8_LAP_DLP ? Quaternion{double(sigma[j]),{0,0,0}}:Quaternion{0,-double(sigma[j])*load<double>(p.n[j])};
        },m,a);
        // A component of the SLPn is the part of the function along its axis, as the real part is for the DLP.
        for(int c=me;c<lp8::outputs(kernel);c+=blockDim.x) {
            if(kernel==RRQ8_LAP_SLPN) for(int k=0;k<nv;++k) a[k]=a[k]*Quaternion{0,{c==0 ? -1.:0.,c==1 ? -1.:0.,c==2 ? -1.:0.}};
            quaternion_fields(t,p.node,p.slope,a,-pg8::inv4pi,fit+c*quaternion_size);
        }
    } else {
        __shared__ double a[nb*(nb+functions(kernel))];
        regular=harmonic_fit<kernel>(t,p,sigma,a,fit);
    }
    if(!regular && !me) atomicOr(status,PG_GPU_SINGULAR);
}

// Step 7. A block takes the near targets of one patch, a thread one target.
template<int kernel> __global__ void translate_kernel(const long long *start,const double *tx,const double *tnx,const unsigned *group,
    const Group *g,const real *fit,const line4::Weights<real> *weights,const real *omega,real *uc)
{
    const size_t i=blockIdx.x;
    const long long a=start[i],b=start[i+1];
    fit+=i*fit_size(kernel);
    for(long long j=rrq8::first_of(group,a,b,rrq8::near_class)+threadIdx.x;j<b;j+=blockDim.x) {
        const long long at=a+rrq8::place_of(group[j]);
        const line4::Weights<real> e=weights[j];
        translate<kernel>(g->tables.line,g->source[i].frame,fit,tx+3*at,tnx+3*at,e,omega[j],uc+j*result_size(kernel));
    }
}
}

int build_fit(int ikernel,int patches,const void *g,const float *sigma,void *fit)
{
    int *status=pg_gpu_status();
    if(!status) return -7;
    rrq8::with_kernel(ikernel,[&](auto k) {
        fit_kernel<k><<<patches,team>>>(static_cast<const Group*>(g),sigma,static_cast<real*>(fit),status);
    });
    return rrq8::started();
}
int translate_edges(int ikernel,int patches,const long long *start,const double *tx,const double *tnx,const unsigned *group,const void *g,
    const void *fit,const void *weights,const void *omega,void *uc)
{
    rrq8::with_kernel(ikernel,[&](auto k) {
        translate_kernel<k><<<patches,rrq8::threads>>>(start,tx,tnx,group,static_cast<const Group*>(g),static_cast<const real*>(fit),
            static_cast<const line4::Weights<real>*>(weights),static_cast<const real*>(omega),static_cast<real*>(uc));
    });
    return rrq8::started();
}
}
