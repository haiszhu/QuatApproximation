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

/* Quaternion LU of lu(n,n,4) as quaternion_factor in quaternion_lu.f90, with
 * Fortran pivot numbering. Returns the Fortran info, or -1 without changing lu
 * when lu has a nonfinite entry. */
int qa16_arm_quaternion_factor(int32_t n, double *lu, int32_t *pivots, int32_t block_size);

/* qa16_omegasdlp_r64 in local_expansion_translation.f90: moments(4,153,m)
 * complex and omega(m,136,4); slp nonzero for the SLP translation; gradient
 * nonzero for the DLP's target gradient, moments(4,153,0:3,m) and
 * omega(m,136,4,3). */
void qa16_arm_omegasdlp(int64_t m, const double *tx, const double *moments, double *omega, int slp, int gradient);
/* quaternion_solve_adjoint in quaternion_lu.f90 for rhs(n,4). */
void qa16_arm_quaternion_solve_adjoint(int32_t n, const double *lu, const int32_t *pivots, double *rhs);
/* quaternion_solve for nrhs right-hand sides rhs(nrhs,n,4) on SME. */
void qa16_arm_quaternion_solve(int32_t n, int32_t nrhs, const double *lu, const int32_t *pivots, double *rhs);

/* high <- high - md*x for md(n,n), compensated as in the density fit. */
void qa16_arm_compensated_residual(int64_t n, int64_t nblock, const double *md, const double *x, double *high);

/* qa16_lap3ddlp_build_matrix_r64 for sx(3,136) into md(544,544). */
void qa16_arm_build_matrix(const double *sx, double *md);

/* qa16_lap3ddlp_build_edge_gradients_r64 for sxbd(3,nbd) into fbd(3,153,nbd) complex. */
void qa16_arm_edge_gradients(int64_t nbd, const double *sxbd, double *fbd);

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
