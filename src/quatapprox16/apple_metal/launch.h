#ifndef QA16_METAL_H
#define QA16_METAL_H

#import <Metal/Metal.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The interface of src/linux_cuda/launch.h for Apple GPUs. A device array
 * is a shared-storage MTLBuffer and a stream is an MTLCommandBuffer.
 * Metal has no double: in the _r64 calls every FP64 value x is two floats,
 * high = (float)x then low = (float)(x - high), about 48 bits. The _r32
 * calls are native FP32, as the CUDA ones are: the same arguments with one
 * float per value, so drop the leading 2 of every shape and read 8 as 4.
 * FP32 at 136 nodes is experimental: the fit amplifies its rounding. Every
 * call returns 0, 1 for an invalid argument, 2 when the device cannot
 * compile the kernels, or 3 for orders 8 and 4, which are not written yet. */

/* The compiled kernels, bound to one device. Blocking. */
typedef struct qa16_metal_kernels qa16_metal_kernels;
int qa16_metal_create(qa16_metal_kernels **kernels, id<MTLDevice> device);

/* Finish outstanding uses before destroying the kernels. NULL is accepted. */
int qa16_metal_destroy(qa16_metal_kernels *kernels);

/* Scalar DLP patch setup in float pairs. All arrays are device buffers in
 * Fortran order; append count to each shape. For rows = 3*order (GL16 or
 * GL24), inputs are sx(2,3,136), sw(2,136), vertices(2,3,3), edge(2,3,rows)
 * and deriv(2,3,rows): the VR nodes, area weights, corners in oriented order
 * and the base Gauss nodes of the three edges with d(node)/dt. Supply them in
 * one frame centred on the patch: a pair keeps 48 bits of an offset from
 * the patch, not of its place in the caller's frame. Outputs are frame(2,13)
 * (column-major R, c, alpha), q(8,136,136) (Q=X*i+Y*j+Z*k, the original
 * gradient blocks) and lu(8,136,136) (the unfactored Q^H), both packed by row
 * as qa16_metal_quaternion_factor takes them, local_edge(2,3,rows),
 * local_deriv(2,3,rows) and harmonics(2,rows,256). Supply distinct buffers.
 * info(count) is 0 on success or 1 for invalid geometry. Check it before
 * factoring. Rejected patches leave their other outputs unchanged. */
int qa16_metal_lap3ddlp_precompute_r64(const qa16_metal_kernels *kernels, int count, int order,
                                       id<MTLBuffer> sx, id<MTLBuffer> sw, id<MTLBuffer> vertices,
                                       id<MTLBuffer> edge, id<MTLBuffer> deriv, id<MTLBuffer> frame,
                                       id<MTLBuffer> q, id<MTLBuffer> lu, id<MTLBuffer> local_edge,
                                       id<MTLBuffer> local_deriv, id<MTLBuffer> harmonics, id<MTLBuffer> info,
                                       id<MTLCommandBuffer> commands);

/* Map targets into valid patch frames. Device offsets(count+1) are int,
 * nondecreasing, zero-based prefix sums. tx and local_tx are distinct
 * (2,3,offsets[count]) arrays, tx in the frame the patch's setup inputs
 * used. Patches with empty ranges need no frame. */
int qa16_metal_local_targets_r64(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> offsets,
                                 id<MTLBuffer> frame, id<MTLBuffer> tx, id<MTLBuffer> local_tx,
                                 id<MTLCommandBuffer> commands);

/* The same setup and target map in FP32: sx(3,136), sw(136), vertices(3,3),
 * edge and deriv(3,rows) in; frame(13), q and lu(4,136,136) packed by row as
 * qa16_metal_quaternion_factor_f32_rows takes them, local_edge and
 * local_deriv(3,rows) and harmonics(rows,256) out; tx and local_tx
 * (3,offsets[count]). Convert positions to float in a frame centred on the
 * patch, so that they keep enough digits to resolve it. */
int qa16_metal_lap3ddlp_precompute_r32(const qa16_metal_kernels *kernels, int count, int order,
                                       id<MTLBuffer> sx, id<MTLBuffer> sw, id<MTLBuffer> vertices,
                                       id<MTLBuffer> edge, id<MTLBuffer> deriv, id<MTLBuffer> frame,
                                       id<MTLBuffer> q, id<MTLBuffer> lu, id<MTLBuffer> local_edge,
                                       id<MTLBuffer> local_deriv, id<MTLBuffer> harmonics, id<MTLBuffer> info,
                                       id<MTLCommandBuffer> commands);
int qa16_metal_local_targets_r32(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> offsets,
                                 id<MTLBuffer> frame, id<MTLBuffer> tx, id<MTLBuffer> local_tx,
                                 id<MTLCommandBuffer> commands);

/* SLP retains degree 16 values. Use harmonics(2,rows,288,count) and supply
 * fm(2,136,136,count) for the second fit; in FP32 harmonics(rows,288,count)
 * and fm(136,136,count). All other layouts follow DLP. */
int qa16_metal_lap3dslp_precompute_r64(const qa16_metal_kernels *kernels, int count, int order,
                                       id<MTLBuffer> sx, id<MTLBuffer> sw, id<MTLBuffer> vertices,
                                       id<MTLBuffer> edge, id<MTLBuffer> deriv, id<MTLBuffer> frame,
                                       id<MTLBuffer> q, id<MTLBuffer> lu, id<MTLBuffer> fm,
                                       id<MTLBuffer> local_edge, id<MTLBuffer> local_deriv,
                                       id<MTLBuffer> harmonics, id<MTLBuffer> info, id<MTLCommandBuffer> commands);
int qa16_metal_lap3dslp_precompute_r32(const qa16_metal_kernels *kernels, int count, int order,
                                       id<MTLBuffer> sx, id<MTLBuffer> sw, id<MTLBuffer> vertices,
                                       id<MTLBuffer> edge, id<MTLBuffer> deriv, id<MTLBuffer> frame,
                                       id<MTLBuffer> q, id<MTLBuffer> lu, id<MTLBuffer> fm,
                                       id<MTLBuffer> local_edge, id<MTLBuffer> local_deriv,
                                       id<MTLBuffer> harmonics, id<MTLBuffer> info, id<MTLCommandBuffer> commands);

/* In-place P*A=L*U for count independent, finite quaternion matrices in float
 * pairs. lu(8,136,136,count) in Fortran order is (part, column, row, patch):
 * the four high parts (real, i, j, k) of an entry, then its four low parts,
 * packed by row. pivots(136,count) and info(count) are int. A pivot is a
 * one-based row interchange. Per matrix, info=0 on success or the first
 * one-based zero pivot column. Unused pivots are zero. A singular matrix's
 * partial factor is unspecified. Encodes one compute pass into commands and
 * returns. Commit and wait before host reads. */
int qa16_metal_quaternion_factor(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> lu,
                                 id<MTLBuffer> pivots, id<MTLBuffer> info, id<MTLCommandBuffer> commands);

/* The same factorization in FP32: lu(4,136,136,count) is (component, column,
 * row, patch), one quaternion (real, i, j, k) per entry, packed by row. */
int qa16_metal_quaternion_factor_f32_rows(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> lu,
                                          id<MTLBuffer> pivots, id<MTLBuffer> info, id<MTLCommandBuffer> commands);

/* Scalar DLP fit in float pairs, one density per patch, with one step of
 * iterative refinement. q(8,136,136,count) is Q=X*i+Y*j+Z*k packed by row as
 * the factor is, with zero real parts: the original gradient blocks, kept
 * because the residual needs them. sigma(2,136,count) is the density and
 * a(8,136,count) the coefficients, high parts (real, i, j, k) then low parts,
 * which feed the fused evaluator. lu, pivots and info are the unmodified
 * outputs of qa16_metal_quaternion_factor on Q^H. A patch with info != 0
 * leaves a untouched. The output must not alias the inputs. */
int qa16_metal_lap3ddlp_fit_r64(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> q,
                                id<MTLBuffer> sigma, id<MTLBuffer> lu, id<MTLBuffer> pivots,
                                id<MTLBuffer> info, id<MTLBuffer> a, id<MTLCommandBuffer> commands);

/* The same fit in FP32, with a compensated residual: q(4,136,136,count),
 * sigma(136,count), a(4,136,count), and lu, pivots and info from
 * qa16_metal_quaternion_factor_f32_rows. */
int qa16_metal_lap3ddlp_fit_r32(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> q,
                                id<MTLBuffer> sigma, id<MTLBuffer> lu, id<MTLBuffer> pivots,
                                id<MTLBuffer> info, id<MTLBuffer> a, id<MTLCommandBuffer> commands);

/* SLP stores coefficients (8,136,2,count), g first and d second.
 * normal(2,3,136,count) contains global unit normals. frame and fm come from
 * the SLP setup. Reuses one LU for both refined solves. In FP32
 * a(4,136,2,count), normal(3,136,count), frame(13,count), fm(136,136,count). */
int qa16_metal_lap3dslp_fit_r64(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> q,
                                id<MTLBuffer> sigma, id<MTLBuffer> lu, id<MTLBuffer> pivots,
                                id<MTLBuffer> info, id<MTLBuffer> normal, id<MTLBuffer> frame,
                                id<MTLBuffer> fm, id<MTLBuffer> a, id<MTLCommandBuffer> commands);
int qa16_metal_lap3dslp_fit_r32(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> q,
                                id<MTLBuffer> sigma, id<MTLBuffer> lu, id<MTLBuffer> pivots,
                                id<MTLBuffer> info, id<MTLBuffer> normal, id<MTLBuffer> frame,
                                id<MTLBuffer> fm, id<MTLBuffer> a, id<MTLCommandBuffer> commands);

/* SLPn uses only d, the refined fit of [0, sigma R n]: a(8,136,count), or
 * a(4,136,count) in FP32, with the SLP fit's normal and frame. */
int qa16_metal_lap3dslpn_fit_r64(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> q,
                                 id<MTLBuffer> sigma, id<MTLBuffer> lu, id<MTLBuffer> pivots,
                                 id<MTLBuffer> info, id<MTLBuffer> normal, id<MTLBuffer> frame, id<MTLBuffer> a,
                                 id<MTLCommandBuffer> commands);
int qa16_metal_lap3dslpn_fit_r32(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> q,
                                 id<MTLBuffer> sigma, id<MTLBuffer> lu, id<MTLBuffer> pivots,
                                 id<MTLBuffer> info, id<MTLBuffer> normal, id<MTLBuffer> frame, id<MTLBuffer> a,
                                 id<MTLCommandBuffer> commands);

/* Reusable plan for count patches of one edge order (16 or 24), rows =
 * 3*order. counts(patches) is a host array with the targets of each patch;
 * the counts and their sum, pairs, must be nonnegative ints. The plan keeps
 * the kernels, which must outlive it, and owns scratch storage that both
 * precisions use: serialize the calls on a plan. */
typedef struct qa16_metal_fused_plan qa16_metal_fused_plan;
int qa16_metal_fused_create(const qa16_metal_kernels *kernels, qa16_metal_fused_plan **plan, int patches, int order,
                            const int *counts);
/* Optional, borrowed projection for DLPn, as qa16_cuda_fused_bind_cubic's:
 * slot(edge,pair) int is -1 for a direct edge, otherwise the zero-based
 * column of weights(3,order,slots), in the precision of the call (two floats
 * a value in _r64) and in the local patch frame. On such edges DLPn's dot is
 * F_c with the weights in place of b, already weighted. NULL for both
 * unbinds. The plan keeps the buffers. */
int qa16_metal_fused_bind_cubic(qa16_metal_fused_plan *plan, id<MTLBuffer> slot, id<MTLBuffer> weights);
int qa16_metal_fused_destroy(qa16_metal_fused_plan *plan);

/* The SLP's plan, for the SLP calls only; destroy it with
 * qa16_metal_fused_destroy. */
int qa16_metal_slp_fused_create(const qa16_metal_kernels *kernels, qa16_metal_fused_plan **plan, int patches,
                                int order, const int *counts);

/* SLPn's plan, for the SLPn calls only. */
int qa16_metal_slpn_fused_create(const qa16_metal_kernels *kernels, qa16_metal_fused_plan **plan, int patches,
                                 int order, const int *counts);

/* Translate each patch's fit to its targets and return the two line
 * integrands and the solid-angle coefficient: the linear map of
 * qa16_lap3ddlp_translate_r64 followed by qa16_lap3ddlp_edge_integrand_r64.
 * The caller still computes the fit, line weights, solid angle and final
 * weighted sums. All arrays are device buffers of float pairs in Fortran
 * order: tx(2,3,pairs), the targets of each patch in order, in its local
 * frame; sxbd, dsxbd(2,3,rows,patches) and harmonics(2,rows,256,patches) from
 * qa16_metal_lap3ddlp_precompute_r64; a(8,136,patches) from
 * qa16_metal_lap3ddlp_fit_r64; g1, g3(2,rows,pairs) and gas(2,pairs) out.
 * f0(2,rows,3,pairs), or nil, takes the three field columns before their
 * contraction with b/R^3, as the CPU's optional f0 does. Supply distinct
 * buffers. Targets must be separated from the edge nodes. */
int qa16_metal_lap3ddlp_fused_r64(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> sxbd,
                                  id<MTLBuffer> dsxbd, id<MTLBuffer> harmonics, id<MTLBuffer> a, id<MTLBuffer> g1,
                                  id<MTLBuffer> g3, id<MTLBuffer> gas, id<MTLBuffer> f0,
                                  id<MTLCommandBuffer> commands);

/* The same evaluation in FP32: tx(3,pairs), sxbd and dsxbd(3,rows,patches)
 * and harmonics(rows,256,patches) from qa16_metal_lap3ddlp_precompute_r32,
 * a(4,136,patches) from qa16_metal_lap3ddlp_fit_r32; g1 and g3(rows,pairs),
 * gas(pairs) and f0(rows,3,pairs) or nil out. */
int qa16_metal_lap3ddlp_fused_r32(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> sxbd,
                                  id<MTLBuffer> dsxbd, id<MTLBuffer> harmonics, id<MTLBuffer> a, id<MTLBuffer> g1,
                                  id<MTLBuffer> g3, id<MTLBuffer> gas, id<MTLBuffer> f0,
                                  id<MTLCommandBuffer> commands);

/* SLP plan combines the fitted g and d, a(8,136,2,patches), g first. Its edge
 * outputs include both contributions, before 1/(4 pi alpha). Use the
 * 288-column edge harmonics of the SLP setup. f0 is the field on 1/R^3 as the
 * DLP's, or nil. In FP32 a(4,136,2,patches) and harmonics(rows,288,patches). */
int qa16_metal_lap3dslp_fused_r64(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> sxbd,
                                  id<MTLBuffer> dsxbd, id<MTLBuffer> harmonics, id<MTLBuffer> a, id<MTLBuffer> g1,
                                  id<MTLBuffer> g3, id<MTLBuffer> gas, id<MTLBuffer> f0,
                                  id<MTLCommandBuffer> commands);
int qa16_metal_lap3dslp_fused_r32(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> sxbd,
                                  id<MTLBuffer> dsxbd, id<MTLBuffer> harmonics, id<MTLBuffer> a, id<MTLBuffer> g1,
                                  id<MTLBuffer> g3, id<MTLBuffer> gas, id<MTLBuffer> f0,
                                  id<MTLCommandBuffer> commands);

/* SLPn uses the DLP setup's harmonics and the fit d, a(8,136,patches), and
 * returns fields(2,4,rows,pairs) and linear(2,4,pairs) in the local patch
 * frame, for the caller to contract with the edge geometry: at each edge node
 * the three field columns of the translated fit and the x field of i times
 * it, the CPU's f0(rows,4) of edge_integrand_packed0123 with the node first;
 * linear stores lx, ly, lz and gas. In FP32 a(4,136,patches),
 * fields(4,rows,pairs) and linear(4,pairs). */
int qa16_metal_lap3dslpn_fused_r64(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> harmonics,
                                   id<MTLBuffer> a, id<MTLBuffer> fields, id<MTLBuffer> linear,
                                   id<MTLCommandBuffer> commands);
int qa16_metal_lap3dslpn_fused_r32(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> harmonics,
                                   id<MTLBuffer> a, id<MTLBuffer> fields, id<MTLBuffer> linear,
                                   id<MTLCommandBuffer> commands);

/* DLPn, the DLP's target gradient, uses an ordinary DLP plan and the DLP's
 * tx, sx, ds, h and a. Output F, field(2,3,3*order,pairs), b.F_c,
 * dot(2,3,3*order,pairs), and linear(2,4,0:3,pairs) containing L and gas for
 * each coefficient set: the fit's, then its three target derivatives', all in
 * the local patch frame for the caller to contract. On an edge with a slot of
 * qa16_metal_fused_bind_cubic dot takes its weights for b. In FP32 field and
 * dot(3,3*order,pairs) and linear(4,0:3,pairs). The first call on a plan adds
 * a workspace for the edge gradients of a dispatch's patches. */
int qa16_metal_lap3ddlpn_fused_r64(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> sx,
                                   id<MTLBuffer> ds, id<MTLBuffer> h, id<MTLBuffer> a, id<MTLBuffer> field,
                                   id<MTLBuffer> dot, id<MTLBuffer> linear, id<MTLCommandBuffer> commands);
int qa16_metal_lap3ddlpn_fused_r32(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> sx,
                                   id<MTLBuffer> ds, id<MTLBuffer> h, id<MTLBuffer> a, id<MTLBuffer> field,
                                   id<MTLBuffer> dot, id<MTLBuffer> linear, id<MTLCommandBuffer> commands);

/* Stokes. Fit a pure imaginary right-hand side [0; v] with the DLP's factor:
 * vector(2,3,136,count) is v at the nodes in the patch frame, and q, lu,
 * pivots, info and a(8,136,count) are qa16_metal_lap3ddlp_fit_r64's. In FP32
 * vector(3,136,count) and a(4,136,count). */
int qa16_metal_vector_fit_r64(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> q, id<MTLBuffer> vector,
                              id<MTLBuffer> lu, id<MTLBuffer> pivots, id<MTLBuffer> info, id<MTLBuffer> a,
                              id<MTLCommandBuffer> commands);
int qa16_metal_vector_fit_r32(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> q, id<MTLBuffer> vector,
                              id<MTLBuffer> lu, id<MTLBuffer> pivots, id<MTLBuffer> info, id<MTLBuffer> a,
                              id<MTLCommandBuffer> commands);

/* For a scalar DLP fit a(8,136,count), the density it stands for off the
 * nodes: its tangential gradient at the VR nodes, grad(2,3,136,count) in the
 * caller's axes, and its values on the first five GL panels of each edge,
 * edge_values(2,5*order,3,count) at the compact boundary(2,3,5*order,3,count).
 * frame(2,13,count) and sx(2,3,136,count) are the setup's, snx(2,3,136,count)
 * the unit normals at the nodes, and boundary is in sx's frame. In FP32 drop
 * the leading 2 and a is (4,136,count). */
int qa16_metal_fit_trace_r64(const qa16_metal_kernels *kernels, int count, int order, id<MTLBuffer> frame,
                             id<MTLBuffer> sx, id<MTLBuffer> snx, id<MTLBuffer> boundary, id<MTLBuffer> a,
                             id<MTLBuffer> grad, id<MTLBuffer> edge_values, id<MTLCommandBuffer> commands);
int qa16_metal_fit_trace_r32(const qa16_metal_kernels *kernels, int count, int order, id<MTLBuffer> frame,
                             id<MTLBuffer> sx, id<MTLBuffer> snx, id<MTLBuffer> boundary, id<MTLBuffer> a,
                             id<MTLBuffer> grad, id<MTLBuffer> edge_values, id<MTLCommandBuffer> commands);

/* SLPn plan and outputs. Translate four fits a(8,136,patches,4), one after
 * the other, and combine their rows with factors(2,4,pairs) before projecting
 * the edge field: field(2,4,rows,pairs) and linear(2,4,pairs) are SLPn's of
 * the weighted sum. tx and h are qa16_metal_lap3dslpn_fused_r64's. In FP32
 * a(4,136,patches,4), factors(4,pairs), field(4,rows,pairs) and
 * linear(4,pairs). The first call on a plan adds a workspace for the four
 * contracted fits of a dispatch's patches. */
int qa16_metal_combine_fused_r64(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> h,
                                 id<MTLBuffer> a, id<MTLBuffer> factors, id<MTLBuffer> field, id<MTLBuffer> linear,
                                 id<MTLCommandBuffer> commands);
int qa16_metal_combine_fused_r32(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> h,
                                 id<MTLBuffer> a, id<MTLBuffer> factors, id<MTLBuffer> field, id<MTLBuffer> linear,
                                 id<MTLCommandBuffer> commands);

/* Same inputs as combine_fused. Emit four consecutive field and linear
 * arrays, each with the plan's pairs: field(2,4,rows,pairs,4) and
 * linear(2,4,pairs,4). The first three project fits 0..2 separately. The
 * last projects the weighted sum of all four fits. */
int qa16_metal_combine_components_r64(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> h,
                                      id<MTLBuffer> a, id<MTLBuffer> factors, id<MTLBuffer> field,
                                      id<MTLBuffer> linear, id<MTLCommandBuffer> commands);
int qa16_metal_combine_components_r32(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> h,
                                      id<MTLBuffer> a, id<MTLBuffer> factors, id<MTLBuffer> field,
                                      id<MTLBuffer> linear, id<MTLCommandBuffer> commands);

/* Rows of a layer's matrix in float pairs, the transpose of the fits and the
 * fused calls: from weights on the fields a fused call returns to the weights
 * of the density at the patch's 136 nodes, for a kernel that multiplies them
 * before the sum over the nodes, as the Helmholtz phase does. layer is one of
 * the four below and counts(patches) are host target counts. A rows call takes
 * at most `most` patches and `held` targets: the plan keeps 0.6 MB for each such
 * patch, 1.2 MB for the SLP, and 14 KB for each such target, 28 KB for the SLP
 * or 57 KB for DLPn. values(136,136) are 136 smooth densities at the
 * nodes, one a column, such as the Koornwinder polynomials, and inverse is the
 * matrix's inverse. A call fits each patch to them once. The kernels of a layer
 * are compiled at its first plan. Finish outstanding uses before destroying a
 * plan. NULL is accepted there. */
enum { QA16_BACKWARD_DLP = 0, QA16_BACKWARD_SLP = 1, QA16_BACKWARD_SLPN = 2, QA16_BACKWARD_DLPN = 3 };
typedef struct qa16_metal_backward_plan qa16_metal_backward_plan;
int qa16_metal_backward_create(const qa16_metal_kernels *kernels, qa16_metal_backward_plan **plan, int layer,
                               int patches, int order, const int *counts, int most, int held, const double *values,
                               const double *inverse);
int qa16_metal_backward_destroy(qa16_metal_backward_plan *plan);

/* The rows of the targets of patches first..first+count-1. tx(2,3,pairs) are
 * the local targets and harmonics the layer's patch setup's: 256 columns, the
 * SLP's 288. With m the targets of these patches in pair order,
 * weights(2,3,rows,sets,m) weigh the translated field at each edge node and
 * linear(2,4,sets,m) its terms lx, ly, lz and gas. DLP and SLPn have one set.
 * SLP has two, the field grad(g) - phi(d) and the field grad(d). DLPn has
 * four: set c = 1..3 weighs the field for component c of the gradient and set
 * 0 the field's derivative by component c of the target. lu and pivots are
 * the setup's factor, of info 0. normal and frame are the SLP fit's and read
 * by the SLP and SLPn, fm by the SLP; pass nil for what a layer does not read.
 * result(2,136,parts,m) has parts 1, SLPn's 3 vector components, or DLPn's 4:
 * with set 0 on the field itself, the scalar DLP's row, then the three
 * components, in the patch frame and with no factor of 1/(4 pi) or of the
 * frame's scale. Encodes one compute pass and returns. */
int qa16_metal_backward_rows_r64(const qa16_metal_backward_plan *plan, int first, int count, id<MTLBuffer> tx,
                                 id<MTLBuffer> harmonics, id<MTLBuffer> weights, id<MTLBuffer> linear,
                                 id<MTLBuffer> lu, id<MTLBuffer> pivots, id<MTLBuffer> normal, id<MTLBuffer> frame,
                                 id<MTLBuffer> fm, id<MTLBuffer> result, id<MTLCommandBuffer> commands);

#ifdef __cplusplus
}
#endif

#endif
