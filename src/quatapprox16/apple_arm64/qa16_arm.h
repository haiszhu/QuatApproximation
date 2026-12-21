/* Apple ARM64 backend for quatapprox16.
 *
 * The SME entry points use the FP64 outer-product engine (FEAT_SME2 with
 * FEAT_SME_F64F64 and a 512-bit streaming vector length). DLP translation
 * selects NEON or SME internally. The GEMM, edge fields and LU routines
 * can use dgemm without SME.
 * qa16_arm_sme_available() answers 0 in a build with the Makefile's
 * RRQ_ENABLE_SME=0, the default.
 * Every routine here is compiled with -ffp-contract=off: the only fused
 * operations are the outer-product accumulations and explicit FMAs. */
#ifndef QA16_ARM_H
#define QA16_ARM_H

#include <stdint.h>

int qa16_arm_sme_available(void);

/* Entering or leaving streaming mode sets FPSR to 0x0800009f, which raises
 * every cumulative IEEE flag. Streaming calls restore the caller's flags. */
static inline uint64_t qa16_arm_read_fpsr(void)
{
    uint64_t value;
    __asm__ volatile("mrs %0, fpsr" : "=r"(value) : : "memory");
    return value;
}
static inline void qa16_arm_write_fpsr(uint64_t value)
{
    __asm__ volatile("msr fpsr, %0" : : "r"(value) : "memory");
}

/* C (=, +=, -=) A*B for mode 0, 1, -1. A is column-major M x K with leading
 * dimension lda; B is row-major K x N with leading dimension ldb (row k starts
 * at B + k*ldb); C is column-major M x N. On SME each element of C is one FMA
 * chain over k = 0..K-1 in order, starting from 0 or from the previous C, the
 * caller's IEEE flags are preserved and flags raised inside are not reported.
 * Without SME the product is dgemm's, with ldb >= N. */
void qa16_arm_gemm(int64_t M, int64_t N, int64_t K, const double *A, int64_t lda,
                   const double *B, int64_t ldb, double *C, int64_t ldc, int mode);

/* Batched translation of qa16_lap3ddlp_translate_r64, with slp nonzero of
 * qa16_lap3dslp_translate_r64, or with gradient nonzero of
 * qa16_lap3ddlpn_translate_r64, for m >= 1 targets whose coefficients passed
 * the Fortran range guard. SLP and target derivatives require SME. */
void qa16_arm_translate(int64_t m, const double *tx, const double *a, double *at, int slp, int gradient);

/* Scalar DLP on NEON. work is the caller's complex (4,153,m) scratch.
 * The split stores only the low coefficients and the target harmonics. */
int qa16_arm_dlp_translate_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                                const double *dsxbd, const double *edge_basis, const double *a,
                                double *g1, double *g3, double *gas, double *work, double *f0);

/* DLPn on NEON. Both passes fit in the DLP scratch. The three integrands
 * and f0 have shape (nbd,3,m), and gas holds the value and gradient (4,m). */
int qa16_arm_dlpn_translate_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                                 const double *dsxbd, const double *edge_basis, const double *a,
                                 double *g1, double *g3, double *g5, double *gas, double *work, double *f0);

/* Additional SSQ weights are packed only for nonreal roots. ids(3,m) holds
 * one-based slots (zero skips the edge), weights(g,3,0:3,slots) stores delta T
 * and the three rows of delta D. linear(3,3,m) stores delta U transposed. */
int qa16_arm_dlpn_translate_edge_ssq(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                                     const double *dsxbd, const double *edge_basis, const double *a,
                                     double *g1, double *g3, double *g5, double *gas, double *work, double *f0,
                                     const int64_t *ssq_id, const double *ssq_weights,
                                     const double *ssq_linear, double *ssq_sum);

/* DLPnn on NEON. la(3,0:9,m) and mu(3,0:9,nbd,m) weight the linear
 * and higher fields. line(6,m) is ordered xx,xy,xz,yy,yz,zz. gas(0:9,m)
 * holds the angular coefficient, its gradient and its Hessian. */
int qa16_arm_dlpnn_translate_edge(int64_t m, const double *tx, int64_t nbd, const double *edge_basis,
                                  const double *a, const double *la, const double *mu, double *line, double *gas);

/* Stokes DLP traction. fit(5,136,4) contains F, eta.F and the tangential quaternion.
 * For local normal a, line(3,m) = H_line a and sym_jac_a(3,m) = (J+J^T)a.
 * trace and sym_jac_a include angular terms. gas retains DLPnn ordering. */
int qa16_arm_sto_dlpn_translate_edge(int64_t m, const double *tx, const double *normal, int64_t nbd,
                                    const double *edge_basis, const double *fit, const double *la,
                                    const double *mu, const double *omega, const double *gradomega,
                                    double *line, double *gas, double *trace, double *sym_jac_a);

/* NEON SLPn uses the same work layout. g1 and g3 have shape (nbd,4,m),
 * gas has shape (4,m), and optional f0 stores the four fields per node. */
int qa16_arm_slpn_translate_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                                 const double *dsxbd, const double *edge_basis, const double *a,
                                 double *g1, double *g3, double *gas, double *work, double *f0);

/* Scalar SLP on NEON. Both fits share the displacement harmonics.
 * Optional f0(nbd,3,m) holds the combined field for the K3 projection. */
int qa16_arm_slp_translate_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                                const double *dsxbd, const double *edge_basis, const double *edge_values,
                                const double *d, const double *g, double *g1, double *g3, double *gas,
                                double *work, double *f0);

/* Internal interface between translation.c and edge_integrand.c. */
enum {
    QA16_DLP_SPLIT = 4,
    QA16_DLP_LOW = (QA16_DLP_SPLIT + 1) * (QA16_DLP_SPLIT + 2) / 2,
    QA16_DLP_MODES = (16 - QA16_DLP_SPLIT) * (16 - QA16_DLP_SPLIT),
    /* The DLPn radial projection multiplies by one displacement coordinate. */
    QA16_DLPN_RADIAL_MODES = (16 - QA16_DLP_SPLIT + 1) * (16 - QA16_DLP_SPLIT + 1),
    QA16_DLP_BATCH = 8
};
typedef struct {
    int real_rows, real_terms, imag_rows, imag_terms;
    int64_t real_offset, imag_offset;
} qa16_arm_degree_block;

void qa16_arm_sto_dlpn_frozen(int count, const double *tx, const double *fit, double *at);
/* The returned allocation owns the weights and both packed translation buffers. */
double *qa16_arm_sto_dlpn_gradient(int64_t m, const double *tx, const double *fit, int rhs,
                                  int64_t pitch, qa16_arm_degree_block *block, double **low, double **z);

int qa16_arm_dlp_split_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                            const double *dsxbd, const double *edge_basis, const double *low, const double *z,
                            const qa16_arm_degree_block *block, const double *weights,
                            double *g1, double *g3, double *gas, double *f0);

/* Optional ordering for the GL16 DLPn forward contraction. Bit e marks
 * an SSQ correction on edge e for every live lane of the batch. */
typedef struct {
    int64_t target[QA16_DLP_BATCH];
    int mask, count;
} qa16_arm_dlpn_batch;

int qa16_arm_dlpn_split_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                             const double *dsxbd, const double *edge_basis, const double *low, const double *low_w,
                             const double *z, const double *z_w, const qa16_arm_degree_block *block,
                             const double *weights, double *g1, double *g3, double *g5, double *gas, double *f0,
                             const int64_t *ssq_id, const double *ssq_weights,
                             const double *ssq_linear, double *ssq_sum,
                             const qa16_arm_dlpn_batch *batches);

int qa16_arm_dlpnn_split_edge(int64_t m, int64_t nbd, const double *edge_basis, int64_t pitch,
                              const double *low, const double *z, const qa16_arm_degree_block *block,
                              const double *weights, const double *la, const double *mu, double *line, double *gas);

int qa16_arm_slpn_split_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                             const double *dsxbd, const double *edge_basis, const double *low, const double *z,
                             const qa16_arm_degree_block *block, const double *weights,
                             double *g1, double *g3, double *gas, double *f0);

int qa16_arm_slp_split_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                            const double *dsxbd, const double *edge_basis, const double *edge_values,
                            const double *low_d, const double *low_g, const double *z,
                            const qa16_arm_degree_block *block, const double *weights_d, const double *weights_g,
                            double *g1, double *g3, double *gas, double *f0);

/* Quaternion LU of lu(n,n,4) as quaternion_factor in quaternion_lu.f90, with
 * Fortran pivot numbering. Returns the Fortran info, or -1 without changing lu
 * when lu has a nonfinite entry. */
int qa16_arm_quaternion_factor(int32_t n, double *lu, int32_t *pivots, int32_t block_size);

/* qa16_omegasdlp_r64 in local_expansion_translation.f90: moments(4,153,m)
 * complex and omega(m,136,4); slp nonzero for the SLP translation; gradient
 * nonzero for the DLP's target gradient, moments(4,153,0:3,m) and
 * omega(m,136,4,3). */
void qa16_arm_omegasdlp(int64_t m, const double *tx, const double *moments, double *omega, int slp, int gradient);
/* DLPn NEON backward LocLoc for complex moments(4,153,0:3,m) and real rows(m,136,4,3). */
void qa16_arm_dlpn_backward(int64_t m, const double *tx, const double *moments, double *rows);
/* Ten complex moment sets (4,153,0:9,m) to six real rows (m,136,4,6). */
void qa16_arm_dlpnn_backward(int64_t m, const double *tx, const double *moments, double *rows);
void qa16_arm_dlpnn_backward_grad(int64_t m, const double *tx, const double *moments,
                                  double *rows, double *gradient);
/* Seven complex moment sets (4,153,0:6,m) to H a and grad, each (m,136,4,3). */
void qa16_arm_sto_dlpn_backward(int64_t m, const double *tx, const double *normal,
                               const double *moments, double *rows, double *gradient);
/* quaternion_solve_adjoint in quaternion_lu.f90 for rhs(n,4). */
void qa16_arm_quaternion_solve_adjoint(int32_t n, const double *lu, const int32_t *pivots, double *rhs);
/* NEON solve on [first,last) of lu(136,136,4) and rhs(136,136,4).
 * A null inverse selects unit lower. Upper uses inverse(4,last-first). */
void qa16_arm_quaternion_leaf(int32_t first, int32_t last, const double *lu, double *rhs, const double *inverse);
/* Pack A+B and A-B together, from leading dimension ld to ldp. */
void qa16_arm_pack_pair(int32_t rows, int32_t cols, int32_t ld, int32_t ldp, const double *a, const double *b,
                        double *plus, double *minus);
/* quaternion_solve for nrhs right-hand sides rhs(nrhs,n,4) on SME. */
void qa16_arm_quaternion_solve(int32_t n, int32_t nrhs, const double *lu, const int32_t *pivots, double *rhs);

/* high <- high - md*x for md(n,n), compensated as in the density fit. */
void qa16_arm_compensated_residual(int64_t n, int64_t nblock, const double *md, const double *x, double *high);

/* qa16_lap3ddlp_build_matrix_r64 for sx(3,136) into md(544,544). */
void qa16_arm_build_matrix(const double *sx, double *md);

/* Three scalar fits a(4,136,3) in the patch frame. The first 136 points of
 * x(3,m) give grad(136,3,3), the remaining points give values(m-136,3). */
void qa16_arm_fit_trace3(int64_t m, const double *x, const double *a, double *grad, double *values);

/* Stokes SLPn matrix, 136 scalar fits followed by 136 triples in modal order.
 * x(3,136+nedge), a(4,136,544), grad(136,3,544), values(nedge,544). */
int qa16_arm_sto_slpn_traces(int nedge, const double *x, const double *a, double *grad, double *values);

/* qa16_lap3ddlp_build_edge_gradients_r64 for sxbd(3,nbd) into fbd(3,153,nbd) complex. */
void qa16_arm_edge_gradients(int64_t nbd, const double *sxbd, double *fbd);

/* Scalar DLP on NEON. Recover H(nbd,255) from the packed gradients, then
 * map H^T W(255,3,m) to rows 4:153 of the complex moments(4,153,m). */
void qa16_arm_edge_harmonics(int64_t nbd, const double *edge_basis, double *harmonics);
void qa16_arm_dlp_edge_moments(int64_t m, const double *product, double *moments);

/* Transpose the same edge derivatives and immediately translate back to
 * omega(m,136,4). The complex low(4,3,m) supplies degrees zero and one. */
void qa16_arm_dlp_edge_translate(int64_t m, const double *tx, const double *product, const double *low, double *omega);

/* Interleaved alpha and chi products (288,3,2,m) and complex low(4,3,2,m).
 * Each translated output has shape (m,136,4). */
void qa16_arm_slp_edge_translate(int64_t m, const double *tx, const double *product, const double *low,
                                 double *alpha, double *chi);

/* Edge integrand g1 and g3 of the DLP (components 1), of the SLP when
 * edge_values and constant are given, or the DLP's four quaternion components
 * (components 4). Optional DLP f0 returns three or four fields per target.
 * With g5, g1, g3 and g5 of the DLP's gradient. Returns 1
 * without a result for extreme ranges. NEON forms the reduced coefficients
 * and contracts scalar DLP fields for GL16/24 when SME is off. Other
 * products use qa16_arm_gemm on SME or through dgemm. */
int qa16_arm_edge_fields(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                         const double *dsxbd, const double *edge_basis, const double *at,
                         const double *linear, double *g1, double *g3, int64_t components,
                         const double *edge_values, const double *constant, double *g5, double *f0);

#endif
