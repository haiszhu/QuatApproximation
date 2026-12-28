// Steps 4 and 7 at order 16, in FP64: the fits, and the edge integrals of the close pairs before their weights. The kernels are those
// of launch.h, and swaps_vr16.cu prepares the edges with a singularity swap. Stokes fits several densities one after another, and
// Helmholtz 136 polynomials, too many to store for all pairs: step 8 runs their fits and edge integrals in windows.
#include "patchgeom16/linux_cuda/launch16.h"
#include "launch.h"
#include "swaps_vr16.hpp"
#include <algorithm>

using rrq16::reserve;
using rrq16::vr;
using rrq16::ng;

namespace {
bool fine(std::initializer_list<cudaError_t> errors)
{
    return std::all_of(errors.begin(),errors.end(),[](cudaError_t e) { return e==cudaSuccess; }) && cudaGetLastError()==cudaSuccess;
}
}

// Both return 0 or -7. The second also returns -102 if a step before it failed on some patch or target.
extern "C" {
int qa16_gpu_build_fit_r64(void *batch)
{
    auto& g=*static_cast<rrq16::Batch*>(batch);
    if(!g.close) return 0;
    const size_t P=g.patches;
    const bool slp=g.kernel==RRQ8_LAP_SLP || g.kernel==RRQ8_HELM_SLP || g.kernel==RRQ8_STO_SLP;
    if(!reserve(g.frame,13*P) || !reserve(g.local_edge,9*ng*P) || !reserve(g.local_deriv,9*ng*P) ||
       !reserve(g.harmonics,(slp ? 288:256)*3*ng*P) || !reserve(g.grad,3*vr*vr*P) || !reserve(g.lu,4*vr*vr*P) || !reserve(g.pivots,vr*P) ||
       !reserve(g.fit_info,P) || (slp && !reserve(g.fm,vr*vr*P))) return -7;
    const auto precompute=slp ? qa16_cuda_lap3dslp_precompute_r64:qa16_cuda_lap3ddlp_precompute_r64;
    // Both status arrays go to the summary, because the factorization writes over the first one.
    if(!fine({precompute(g.patches,ng,g.sx,g.sw,g.vertices,g.edge,g.deriv,g.frame,g.grad,g.lu,g.fm,g.local_edge,g.local_deriv,g.harmonics,
                  g.fit_info,0),
              qa16::summarize(g.patches,g.fit_info,nullptr,g.summary),
              qa16_cuda_quaternion_factor(g.patches,g.lu,g.pivots,g.fit_info,0),
              qa16::summarize(g.patches,g.fit_info,nullptr,g.summary)})) return -7;
    if(g.kernel>RRQ8_LAP_DLPN) return 0;
    if(!reserve(g.fit,(slp ? 8:4)*vr*P)) return -7;
    const cudaError_t error=slp ?
        qa16_cuda_lap3dslp_fit_r64(g.patches,g.grad,g.sigma,g.lu,g.pivots,g.fit_info,g.snx,g.frame,g.fm,g.fit,0) : g.kernel==RRQ8_LAP_SLPN ?
        qa16_cuda_lap3dslpn_fit_r64(g.patches,g.grad,g.sigma,g.lu,g.pivots,g.fit_info,g.snx,g.frame,g.fit,0) :
        qa16_cuda_lap3ddlp_fit_r64(g.patches,g.grad,g.sigma,g.lu,g.pivots,g.fit_info,g.fit,0);
    return fine({error}) ? 0:-7;
}

int qa16_gpu_translate_edge_integrand_r64(void *batch)
{
    auto& g=*static_cast<rrq16::Batch*>(batch);
    if(!g.close) return 0;
    const size_t C=g.close;
    const bool laplace=g.kernel<=RRQ8_LAP_DLPN,slpn=g.kernel==RRQ8_LAP_SLPN,dlpn=g.kernel==RRQ8_LAP_DLPN;
    const bool stokes=g.kernel>=RRQ8_STO_DLP,traction=g.kernel==RRQ8_STO_DLPN,cubes=dlpn || g.kernel==RRQ8_HELM_DLPN;
    const int *start=g.close_start;
    // Fields at the 48 edge nodes of a pair: values, for SLPn quaternions, and for DLPn three components, all twice but for SLPn.
    const size_t fields=3*ng*C*(slpn ? 4:dlpn ? 3:1);
    if(!reserve(g.local_tx,3*C) || !reserve(g.slots,3*C) || (laplace && (!reserve(g.g1,fields) || (!slpn && !reserve(g.g3,fields)) ||
       !reserve(g.gas,C*(dlpn ? 16:slpn ? 4:1))))) return -7;

    // Number the edges with a swap, and wait for how many there are and whether all went well until here.
    int found[2];
    if(!fine({qa16_cuda_local_targets_r64(g.patches,start,g.frame,g.close_tx,g.local_tx,0),
              qa16::summarize(g.close,g.codes+3*C,nullptr,g.summary),
              qa16::summarize(3*g.close,g.codes,g.rfc,g.summary,g.slots),
              cudaMemcpy(found,g.summary,sizeof found,cudaMemcpyDeviceToHost)})) return -7;
    if(found[0]) return -100-PG_GPU_NONFINITE;
    const size_t S=found[1];
    if(S && (!reserve(g.cubic,3*ng*S) || (cubes && !reserve(g.jacobian,(9*ng+12)*S)) ||
             (stokes && !reserve(g.swap_root,(traction ? 32:16)*S)) ||
             !fine({qa16::prepare_swaps<double>(g.patches,ng,start,g.slots,g.roots,g.gl,g.wgl,g.correction,g.sxbd,g.dsxbd,g.close_tx,g.frame,
                        g.w1,g.w3,g.cubic,g.jacobian,g.codes,g.swap_root,traction),
                    qa16::summarize(3*g.close,g.codes,nullptr,g.summary)}))) return -7;

    if(!laplace) return 0;
    const auto create=slpn ? qa16_cuda_slpn_fused_create_device:g.kernel==RRQ8_LAP_SLP ? qa16_cuda_slp_fused_create_device:
        qa16_cuda_fused_create_device;
    if(!fine({create(&g.fused,g.patches,ng,g.close,start)}) ||
       (S && !slpn && !fine({qa16_cuda_fused_bind_cubic(g.fused,g.slots,g.cubic)}))) return -7;
    cudaError_t error=cudaSuccess;
    switch(g.kernel) {
    case RRQ8_LAP_DLP:
        error=qa16_cuda_lap3ddlp_fused_r64(g.fused,g.local_tx,g.local_edge,g.local_deriv,g.harmonics,g.fit,g.g1,g.g3,g.gas,0); break;
    case RRQ8_LAP_SLP:
        error=qa16_cuda_lap3dslp_fused_r64(g.fused,g.local_tx,g.local_edge,g.local_deriv,g.harmonics,g.fit,g.g1,g.g3,g.gas,0); break;
    case RRQ8_LAP_SLPN: error=qa16_cuda_lap3dslpn_fused_r64(g.fused,g.local_tx,g.harmonics,g.fit,g.g1,g.gas,0); break;
    case RRQ8_LAP_DLPN:
        error=qa16_cuda_lap3ddlpn_fused_r64(g.fused,g.local_tx,g.local_edge,g.local_deriv,g.harmonics,g.fit,g.g1,g.g3,g.gas,0); break;
    }
    return fine({error}) ? 0:-7;
}
}
