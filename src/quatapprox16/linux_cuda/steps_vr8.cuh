// Order 8, steps 4 and 7 of rrq: the fit behind each kernel, and what the arrays between the steps hold. The merged kernels
// of rrq8_close.cu use the same.
#pragma once
#include "patchgeom16/linux_cuda/launch.cuh"
#include "linepot16/linux_cuda/edge_weights8.cuh"
#include "edges_vr8.cuh"

namespace qa8 {
using line8::Tensor;

// The fit behind a kernel. The gradient of the Helmholtz DLP also needs the Laplace DLP.
__host__ __device__ constexpr Layer fit_of(int k)
{
    return k==RRQ8_LAP_DLP || k==RRQ8_HELM_DLP ? Layer::lap3ddlp:k==RRQ8_LAP_SLP || k==RRQ8_HELM_SLP ? Layer::lap3dslp:
           k==RRQ8_LAP_SLPN || k==RRQ8_HELM_SLPN ? Layer::lap3dslpn:k==RRQ8_LAP_DLPN ? Layer::lap3ddlpn:k==RRQ8_HELM_DLPN ? Layer::lap3ddlpn_dlp:
           k==RRQ8_STO_DLP ? Layer::sto3ddlp:k==RRQ8_STO_SLP ? Layer::sto3dslp:k==RRQ8_STO_SLPN ? Layer::sto3dslpn:Layer::sto3ddlpn;
}
__host__ __device__ constexpr Tensor tensor_of(int k)
{
    return gradient(fit_of(k)) ? Tensor::lap3ddlpn:k==RRQ8_STO_DLP ? Tensor::sto3ddlp:
           k==RRQ8_STO_SLPN ? Tensor::sto3dslpn:k==RRQ8_STO_DLPN ? Tensor::sto3ddlpn:Tensor::none;
}
// Fits for one density: one, or for the Stokes SLP four. The other Stokes kernels and
// the Helmholtz split weight the density by the target, so they need all modes.
__host__ __device__ constexpr int densities(int k) { return k==RRQ8_STO_SLP ? 4:lp8::helmholtz(k) || lp8::stokes(k) ? nv:1; }

template<class T> __device__ inline Local<T> local(const pg8::Frame<T>& f) { return {f.x,f.n,f.edge,f.deriv,f.R,f.alpha,f.orientation}; }

// The threads of a block, or one thread
struct Block {
#ifdef __CUDA_ARCH__
    __host__ __device__ int id() const { return threadIdx.x; }
    __host__ __device__ int size() const { return blockDim.x; }
    __host__ __device__ void sync() const { __syncthreads(); }
#else
    __host__ __device__ int id() const { return 0; }
    __host__ __device__ int size() const { return 1; }
    __host__ __device__ void sync() const {}
#endif
};

// The matrix of a fit takes 97 KB of shared memory in FP64, so one block runs on each
// SM. The right side joins it if there is only one.
template<class S> constexpr size_t shared_bytes(int columns)
{
    return sizeof(S)*(4*nf*nf+(columns==1 ? right_side(1):0))+nf*sizeof(long long)+nf*sizeof(int);
}
__host__ __device__ constexpr int fields_size(int k,int columns)
{
    return (columns==1 ? 0:right_side(columns))+field(columns)+second_field(fit_of(k),columns);
}

// A patch's fit after step 4, in doubles: the moments at the edge nodes, the coefficients, the maps of the Stokes rows, and for
// them the density in FP32, which step 7 needs again.
__host__ __device__ constexpr int fit_coef(int k) { return ng*moments(fit_of(k)); }
__host__ __device__ constexpr int fit_maps_at(int k) { return fit_coef(k)+coefficients(fit_of(k),densities(k)); }
__host__ __device__ constexpr int fit_density(int k) { return fit_maps_at(k)+maps_size(fit_of(k)); }
__host__ __device__ constexpr int fit_size(int k) { return fit_density(k)+(lp8::stokes(k) && densities(k)==nv ? 3*nv/2:0); }
// A target's results after step 7: the potential, or for Helmholtz the Laplace rows(.,36) and the target from the patch's center
__host__ __device__ constexpr int result_size(int k) { return lp8::helmholtz(k) ? rows(fit_of(k))*nv+3:lp8::outputs(k); }
}
