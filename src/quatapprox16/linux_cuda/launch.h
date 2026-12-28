#ifndef QA16_CUDA_H
#define QA16_CUDA_H

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

/* FP64 scalar DLP patch setup. All arrays are device buffers in Fortran
 * order. Append count to each shape. For rows = 3*order (GL16 or GL24),
 * inputs are sx(3,136), sw(136), vertices(3,3), edge(3,rows) and
 * deriv(3,rows) in the same coordinate system. Outputs are frame(13)
 * (column-major R, c, alpha), grad(136,3,136), unfactored lu(136,136,4),
 * optional fm(136,136), local_edge(3,rows), local_deriv(3,rows) and
 * harmonics(rows,256). Only fm may be null. Supply distinct buffers.
 * info(count) is 0 on success or 1 for invalid geometry. Check it before
 * factoring. Rejected patches leave their other outputs unchanged.
 * Valid inputs must keep the scaled recurrence in the FP64 range. */
cudaError_t qa16_cuda_lap3ddlp_precompute_r64(int count, int order,
    const double *sx, const double *sw, const double *vertices,
    const double *edge, const double *deriv, double *frame, double *grad,
    double *lu, double *fm, double *local_edge, double *local_deriv,
    double *harmonics, int *info, cudaStream_t stream);

/* SLP retains degree 16 values. Use harmonics(3*order,288,count)
 * and supply fm for the second fit. All other layouts follow DLP. */
cudaError_t qa16_cuda_lap3dslp_precompute_r64(int count, int order,
    const double *sx, const double *sw, const double *vertices,
    const double *edge, const double *deriv, double *frame, double *grad,
    double *lu, double *fm, double *local_edge, double *local_deriv,
    double *harmonics, int *info, cudaStream_t stream);
cudaError_t qa16_cuda_lap3dslp_precompute_r32(int count, int order,
    const float *sx, const float *sw, const float *vertices,
    const float *edge, const float *deriv, float *frame, float *grad,
    float *lu, float *fm, float *local_edge, float *local_deriv,
    float *harmonics, int *info, cudaStream_t stream);

/* Map global targets into valid patch frames. Device offsets(count+1)
 * are nondecreasing, zero-based prefix sums. tx and local_tx are distinct
 * (3,offsets[count]) arrays. Patches with empty ranges need no frame. */
cudaError_t qa16_cuda_local_targets_r64(int count, const int *offsets,
    const double *frame, const double *tx, double *local_tx, cudaStream_t stream);

/* Native FP32 setup and target mapping. Same device arrays, status and
 * semantics as FP64 except for precision and LU layout. Supply a 16-byte
 * aligned lu(4,136,136,count) in (component,column,row,patch) order for
 * qa16_cuda_quaternion_factor_f32_rows. Use the same coordinate system for all
 * positions and targets. Scaled recurrences must fit in the FP32 range. */
cudaError_t qa16_cuda_lap3ddlp_precompute_r32(int count, int order,
    const float *sx, const float *sw, const float *vertices,
    const float *edge, const float *deriv, float *frame, float *grad,
    float *lu, float *fm, float *local_edge, float *local_deriv,
    float *harmonics, int *info, cudaStream_t stream);

cudaError_t qa16_cuda_local_targets_r32(int count, const int *offsets,
    const float *frame, const float *tx, float *local_tx, cudaStream_t stream);

/* In-place P*A=L*U for count independent, finite FP32 or FP64 quaternion matrices.
 * All arrays are device pointers. FP64 uses Fortran order lu(136,136,4,count),
 * pivots(136,count), info(count). A pivot is a one-based row interchange.
 * Per matrix, info=0 on success or the first one-based zero pivot column.
 * Unused pivots are zero. A singular matrix's partial factor is unspecified.
 * The return value reports launch errors. Synchronize before host reads. */
cudaError_t qa16_cuda_quaternion_factor(int count, double *lu, int *pivots,
                                       int *info, cudaStream_t stream);
/* FP32 stores 16-byte aligned, packed (real,i,j,k) quaternions by row.
 * Pass lu(4,136,136,count) in Fortran order (component,column,row,patch).
 * Pivot indices still refer to mathematical rows. */
cudaError_t qa16_cuda_quaternion_factor_f32_rows(int count, float *lu, int *pivots,
                                                int *info, cudaStream_t stream);

/* Fixed degree 8 on all 136 VR16 nodes. Fortran layouts append count.
 * Compact grad(136,3,36) and optional fm(136,36) use the first 36 modes.
 * Non-null fm requests the SLP edge layout (288 columns, otherwise 256).
 * Factor once into qr(QA16_QR8_FLOATS). A dependent or nonfinite column
 * sets info to the one-based column index. Check each setup call's info.
 * Fit returns 136 coefficients, zero after column 36, in the existing
 * DLP, vector, SLPn and SLP layouts. NORMAL and SLP need normal and frame.
 * Only SLP needs fm. Patches with nonzero info leave their output untouched. */
enum { QA16_FIT_SCALAR, QA16_FIT_VECTOR, QA16_FIT_NORMAL, QA16_FIT_SLP };
enum { QA16_QR8_MODES=36, QA16_QR8_FLOATS=4*QA16_QR8_MODES*(2*136+QA16_QR8_MODES+1)/2 };
cudaError_t qa16_cuda_precompute_qr8_r32(int count,int order,
    const float *sx,const float *sw,const float *vertices,const float *edge,
    const float *deriv,float *frame,float *grad,float *fm,
    float *local_edge,float *local_deriv,float *harmonics,int *info,cudaStream_t stream);
cudaError_t qa16_cuda_factor_qr8_r32(int count,const float *grad,float *qr,int *info,cudaStream_t stream);
cudaError_t qa16_cuda_fit_qr8_r32(int count,int kind,const float *qr,const int *info,
    const float *sigma,const float *normal,const float *frame,const float *fm,float *a,cudaStream_t stream);

/* SLP stores coefficients (4,136,2,count), g first and d second.
 * normal(3,136,count) contains global unit normals. frame and fm come
 * from the SLP precomputation. Reuses one LU for both refined solves. */
cudaError_t qa16_cuda_lap3dslp_fit_r64(int count, const double *grad, const double *sigma,
    const double *lu, const int *pivots, const int *info, const double *normal,
    const double *frame, const double *fm, double *a, cudaStream_t stream);
cudaError_t qa16_cuda_lap3dslp_fit_r32(int count, const float *grad, const float *sigma,
    const float *lu, const int *pivots, const int *info, const float *normal,
    const float *frame, const float *fm, float *a, cudaStream_t stream);

/* SLPn uses only d, the refined fit of [0, sigma R n]. */
cudaError_t qa16_cuda_lap3dslpn_fit_r64(int count, const double *grad, const double *sigma,
    const double *lu, const int *pivots, const int *info, const double *normal,
    const double *frame, double *a, cudaStream_t stream);
cudaError_t qa16_cuda_lap3dslpn_fit_r32(int count, const float *grad, const float *sigma,
    const float *lu, const int *pivots, const int *info, const float *normal,
    const float *frame, float *a, cudaStream_t stream);

/* FP64 scalar DLP fit. All buffers are device pointers in Fortran order.
 * grad(136,3,136,count) contains the original MD(137:544,1:136) blocks,
 * sigma(136,count) is scalar and a(4,136,count) feeds the fused evaluator.
 * lu, pivots and info are the unmodified outputs of qa16_cuda_quaternion_factor
 * on Q^H. A patch with info != 0 leaves a untouched. Enqueues on stream.
 * The output must not alias the inputs. A zero count is a no-op. */
cudaError_t qa16_cuda_lap3ddlp_fit_r64(int count, const double *grad, const double *sigma,
    const double *lu, const int *pivots, const int *info, double *a, cudaStream_t stream);

/* The fits of 136 densities values(136,136), one a column and the same for every patch, without refinement as on the CPU: for
 * the rows of a matrix. kind is QA16_FIT_SCALAR as for the DLP, _NORMAL as for the SLPn or _SLP. The last two need normal and
 * frame, and SLP needs fm. a(4,136,count,136), or (4,136,2,count,136) for SLP. A patch with info != 0 leaves a untouched. */
cudaError_t qa16_cuda_polynomial_fit_r64(int count,int kind,const double *values,const double *lu,const int *pivots,const int *info,
    const double *normal,const double *frame,const double *fm,double *a,cudaStream_t stream);

/* Native FP32 scalar DLP fit. Same shapes for grad, sigma and a as FP64.
 * Use the 16-byte aligned, packed lu(4,136,136,count) device buffer from
 * qa16_cuda_quaternion_factor_f32_rows. All fit arithmetic is FP32. */
cudaError_t qa16_cuda_lap3ddlp_fit_r32(int count, const float *grad, const float *sigma,
    const float *lu, const int *pivots, const int *info, float *a, cudaStream_t stream);

/* Scalar Laplace DLP edge integrands, one block per patch. Create the
 * reusable plan on the current GPU from nonnegative HOST counts in patch
 * order. order is 16 or 24, rows = 3*order, pairs = sum(counts) <= INT_MAX.
 * Setup completes before return. Destroy after all streams finish. */
typedef struct qa16_cuda_edge_plan qa16_cuda_edge_plan;
cudaError_t qa16_cuda_edge_create(qa16_cuda_edge_plan **plan, int patches,
                                  int order, const int *counts);
cudaError_t qa16_cuda_edge_destroy(qa16_cuda_edge_plan *plan);

/* HOST setup, once per patch. Convert the FP64 edge_basis(rows,900)
 * from qa16_lap3ddlp_pack_edge_basis_r64 to harmonics(rows,256).
 * Supply distinct input/output arrays and the same order as the plan. */
cudaError_t qa16_cuda_edge_pack_r64(int order, const double *edge_basis, double *harmonics);
cudaError_t qa16_cuda_edge_pack_r32(int order, const double *edge_basis, float *harmonics);

/* Asynchronous evaluation. All arrays are distinct DEVICE buffers in
 * Fortran order. Concatenate targets by patch. Use tx(3,pairs),
 * sxbd(3,rows,patches), dsxbd(3,rows,patches), harmonics(rows,256,patches),
 * at(2,4,153,pairs) with real/imaginary parts first, g1(rows,pairs),
 * g3(rows,pairs) and gas(pairs). Use separated points and finite inputs
 * in the patch frame for which the reduced transform and inverse-distance
 * products are representable. Use the CPU routine for extreme ranges.
 * A plan with no pairs accepts null data pointers. */
cudaError_t qa16_cuda_lap3ddlp_edge_r64(const qa16_cuda_edge_plan *plan,
    const double *tx, const double *sxbd, const double *dsxbd, const double *harmonics,
    const double *at, double *g1, double *g3, double *gas, cudaStream_t stream);

/* Experimental. FP32 cancellation can exceed 1e-7 in the assembled DLP. */
cudaError_t qa16_cuda_lap3ddlp_edge_r32(const qa16_cuda_edge_plan *plan,
    const float *tx, const float *sxbd, const float *dsxbd, const float *harmonics,
    const float *at, float *g1, float *g3, float *gas, cudaStream_t stream);

/* Fused scalar DLP translation and edge evaluation. Counts, order and
 * geometry have the same meaning as in the edge API. The plan owns a
 * bounded workspace. Serialize uses of a plan and finish before destroy. */
typedef struct qa16_cuda_fused_plan qa16_cuda_fused_plan;
cudaError_t qa16_cuda_fused_create(qa16_cuda_fused_plan **plan, int patches,
                                   int order, const int *counts);
/* Nonempty prevalidated batch. Borrow read-only DEVICE offsets(patches+1)
 * from zero to pairs, in nondecreasing order. Keep the offsets alive and
 * unchanged through the last use of the plan. No host counts are needed. */
cudaError_t qa16_cuda_fused_create_device(qa16_cuda_fused_plan **plan, int patches,
                                          int order, int pairs, const int *offsets);
/* Optional, borrowed device projection. slot(edge,pair) is -1 for a
   direct edge, otherwise the zero-based column of T(3,n,slots), in the
   geometry precision. On such edges g3 and the DLPn Jacobian dot are
   already weighted. Rebind the slot window before a sliced launch. */
cudaError_t qa16_cuda_fused_bind_cubic(qa16_cuda_fused_plan *plan,
    const int *slot, const void *weights);
cudaError_t qa16_cuda_fused_destroy(qa16_cuda_fused_plan *plan);

/* a(4,136,patches) contains real fitted quaternion coefficients BEFORE
 * translation. Use device harmonics from the matching precompute call or
 * qa16_cuda_edge_pack_r64 for FP64 and qa16_cuda_edge_pack_r32 for FP32.
 * Mixed uses FP64 geometry and outputs, FP32 a and harmonics. */
cudaError_t qa16_cuda_lap3ddlp_fused_r64(qa16_cuda_fused_plan *plan,
    const double *tx, const double *sxbd, const double *dsxbd, const double *harmonics,
    const double *a, double *g1, double *g3, double *gas, cudaStream_t stream);
cudaError_t qa16_cuda_lap3ddlp_fused_r32(qa16_cuda_fused_plan *plan,
    const float *tx, const float *sxbd, const float *dsxbd, const float *harmonics,
    const float *a, float *g1, float *g3, float *gas, cudaStream_t stream);
cudaError_t qa16_cuda_lap3ddlp_fused_mixed(qa16_cuda_fused_plan *plan,
    const double *tx, const double *sxbd, const double *dsxbd, const float *harmonics,
    const float *a, double *g1, double *g3, double *gas, cudaStream_t stream);

/* SLPn uses DLP harmonics, fields(4,3*order,pairs) and linear(4,pairs).
 * linear stores lx,ly,lz,gas in the local patch frame. */
cudaError_t qa16_cuda_slpn_fused_create_device(qa16_cuda_fused_plan **out,
    int patches, int order, int pairs, const int *offsets);

cudaError_t qa16_cuda_lap3dslpn_fused_r64(qa16_cuda_fused_plan *plan,
    const double *tx, const double *harmonics, const double *a,
    double *fields, double *linear, cudaStream_t stream);

cudaError_t qa16_cuda_lap3dslpn_fused_r32(qa16_cuda_fused_plan *plan,
    const float *tx, const float *harmonics, const float *a,
    float *fields, float *linear, cudaStream_t stream);

/* SLP plan combines the fitted g and d from qa16_cuda_lap3dslp_fit.
 * Its edge outputs include both contributions, before 1/(4 pi alpha).
 * Use 288-column edge harmonics and the shared fused_destroy routine. */
cudaError_t qa16_cuda_slp_fused_create_device(qa16_cuda_fused_plan **plan, int patches,
                                          int order, int pairs, const int *offsets);
cudaError_t qa16_cuda_lap3dslp_fused_r64(qa16_cuda_fused_plan *plan,
    const double *tx, const double *sxbd, const double *dsxbd, const double *harmonics,
    const double *a, double *g1, double *g3, double *gas, cudaStream_t stream);
cudaError_t qa16_cuda_lap3dslp_fused_r32(qa16_cuda_fused_plan *plan,
    const float *tx, const float *sxbd, const float *dsxbd, const float *harmonics,
    const float *a, float *g1, float *g3, float *gas, cudaStream_t stream);

/* DLPn uses an ordinary DLP plan. Output F(3,3*n,m), b.F_c(3,3*n,m)
 * and linear(4,0:3,m) containing L and gas for each coefficient set. */
cudaError_t qa16_cuda_lap3ddlpn_fused_r64(qa16_cuda_fused_plan *plan,
    const double *tx, const double *sx, const double *ds, const double *h,
    const double *a, double *field, double *dot, double *linear, cudaStream_t stream);
cudaError_t qa16_cuda_lap3ddlpn_fused_r32(qa16_cuda_fused_plan *plan,
    const float *tx, const float *sx, const float *ds, const float *h,
    const float *a, float *field, float *dot, float *linear, cudaStream_t stream);

/* Fit a pure imaginary local RHS vector(3,136,P) with the existing LU.
   For a scalar DLP fit a(4,136,P), fit_trace outputs global tangent
   gradients(3,136,P) and the fitted values on the first five GL panels
   of each edge. Supply compact boundary(3,5*order,3,P), with scalar
   edge_values(5*order,3,P). */
cudaError_t qa16_cuda_vector_fit_r64(int count,const double *grad,const double *vector,
    const double *lu,const int *pivots,const int *info,double *a,cudaStream_t stream);
/* Contiguous right-hand sides vector(3,136,P,nrhs) and a(4,136,P,nrhs).
   The three and four column paths share one LU per patch. */
cudaError_t qa16_cuda_vector_fit_many_r64(int count,int nrhs,const double *grad,const double *vector,
    const double *lu,const int *pivots,const int *info,double *a,cudaStream_t stream);
cudaError_t qa16_cuda_vector_fit_r32(int count,const float *grad,const float *vector,
    const float *lu,const int *pivots,const int *info,float *a,cudaStream_t stream);
cudaError_t qa16_cuda_fit_trace_r64(int count,int order,const double *frame,const double *sx,
    const double *snx,const double *boundary,const double *a,double *grad,double *edge_values,cudaStream_t stream);
/* Three contiguous slabs of a, grad and edge_values in component order. */
cudaError_t qa16_cuda_fit_trace3_r64(int count,int order,const double *frame,const double *sx,
    const double *snx,const double *boundary,const double *a,double *grad,double *edge_values,cudaStream_t stream);
cudaError_t qa16_cuda_fit_trace_r32(int count,int order,const float *frame,const float *sx,
    const float *snx,const float *boundary,const float *a,float *grad,float *edge_values,cudaStream_t stream);

/* SLPn plan and outputs. Translate four fits a(4,136,P,4) and combine
   their rows with factors(4,pairs) before projecting the edge field. */
cudaError_t qa16_cuda_combine_fused_r64(qa16_cuda_fused_plan *plan,const double *tx,
    const double *h,const double *a,const double *factors,double *field,double *linear,cudaStream_t stream);
cudaError_t qa16_cuda_combine_fused_r32(qa16_cuda_fused_plan *plan,const float *tx,
    const float *h,const float *a,const float *factors,float *field,float *linear,cudaStream_t stream);

/* Same inputs as combine_fused. Emit four consecutive field and linear
   arrays, each with offsets[P] pairs. The first three project fits 0..2
   separately. The last projects the weighted sum of all four fits. */
cudaError_t qa16_cuda_combine_components_r64(qa16_cuda_fused_plan *plan,const double *tx,
    const double *h,const double *a,const double *factors,double *field,double *linear,cudaStream_t stream);
cudaError_t qa16_cuda_combine_components_r32(qa16_cuda_fused_plan *plan,const float *tx,
    const float *h,const float *a,const float *factors,float *field,float *linear,cudaStream_t stream);

/* Backward translation, for the weights of the 136 fitted coefficients in one
 * value at a target. The fused evaluators translate a fit a(4,136) to a target
 * and return its fields: L and gas, then F at the edge nodes from 255 edge
 * harmonics. Here moments holds the factors of those fields in a value, and
 * the result w gives the same value as sum(w*a). Factors come in the order
 * L(3), gas, F(3,harmonics), in the local patch frame.
 *   DLP   moments(769,m), w(4,136,m). Also for SLPn, by quaternion products.
 *   SLP   moments(868+769,m), w(4,136,2,m) for the fits g and d. The first field
 *         has 288 harmonics. The second is the gradient of d.
 *   DLPN  moments(769,0:3,m), w(4,136,0:3,m). Column 0 is the DLP. Column c
 *         takes its own factors of the fields, and the factors of column 0 on
 *         the derivative of the fields along local axis c.
 * tx(3,m) are local targets. All arrays are distinct FP64 DEVICE buffers. */
typedef struct qa16_cuda_backward_plan qa16_cuda_backward_plan;
enum { QA16_BACKWARD_DLP, QA16_BACKWARD_SLP, QA16_BACKWARD_DLPN };
cudaError_t qa16_cuda_backward_create(qa16_cuda_backward_plan **plan, int kind);
cudaError_t qa16_cuda_backward_destroy(qa16_cuda_backward_plan *plan);
cudaError_t qa16_cuda_backward_r64(const qa16_cuda_backward_plan *plan, int pairs,
    const double *tx, const double *moments, double *w, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
#endif
