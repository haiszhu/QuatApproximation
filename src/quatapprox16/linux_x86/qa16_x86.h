#ifndef QA16_X86_H
#define QA16_X86_H

#include <complex.h>
#include <stdint.h>

void qa16_x86_fit_trace3(int64_t m, const double *x, const double *a, double *grad, double *values);
void qa16_x86_edge_harmonics(int64_t nbd, const double *edge_basis, double *harmonics);
void qa16_x86_dlp_edge_translate(int64_t m, const double *tx, const double *product, const double complex *low,
                                  double *omega);
void qa16_x86_slp_edge_translate(int64_t m, const double *tx, const double *product, const double complex *low,
                                  double *alpha, double *chi);
void qa16_x86_build_matrix(const double *sx, double *md);
void qa16_x86_edge_gradients(int64_t nbd, const double *sxbd, double complex *fbd);
void qa16_x86_harmonic_pack(int64_t m, int32_t fields, int32_t top, const double complex *at, const double *dz, const double *up,
                            const double *down, const int32_t *real_index, const int32_t *imag_index, double *coefficients);
int qa16_x86_extreme(int64_t m, int64_t ncoeff, const double complex *at,
                      int64_t size, const double *basis, double lower, double upper);
void qa16_x86_edge_fields(int64_t count, int64_t nbd, int64_t sets, const double *tx, const double *sxbd,
                         const double *dsxbd, const double *field, const double *linear, double *g1, double *g3,
                         const double *phi, const double *constant, double *g5, double *f0, const double *uv);
void qa16_x86_compensated_residual(int64_t n, const double *md, const double *x, double *high);
void qa16_x86_gemm(int32_t m, int32_t n, int32_t k, const double *a, int32_t lda, const double *b,
                   int32_t ldb, double *c, int32_t ldc);
void qa16_x86_displacement(int64_t count, const double *tx, double *re, double *im, int32_t ld_re, int32_t ld_im,
                           int32_t top, int32_t slots);
void qa16_x86_displacement4(int count, const double *tx, double *re, double *im, int pitch, int top);
void qa16_x86_translate(int64_t m, const double *tx, const double *a, double complex *at,
                        int32_t slp, int32_t gradient, const int32_t *npasses, double *modes);
int qa16_x86_dlp_translate_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                                const double *dsxbd, const double *basis, const double *a,
                                double *g1, double *g3, double *gas, double complex *work, double *f0);
int qa16_x86_slp_translate_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                                const double *dsxbd, const double *basis, const double *values,
                                const double *d, const double *g, double *g1, double *g3, double *gas,
                                double complex *work, double *f0);
int qa16_x86_slpn_translate_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                                 const double *dsxbd, const double *basis, const double *a,
                                 double *g1, double *g3, double *gas, double complex *work, double *f0);
int qa16_x86_dlpn_translate_edge(int64_t m, const double *tx, int64_t nbd, const double *sxbd,
                                 const double *dsxbd, const double *basis, const double *a, double *g1,
                                 double *g3, double *g5, double *gas, double complex *work, double *f0,
                                 const int64_t *ssq_id, const double *ssq_weights, const double *ssq_linear,
                                 double *ssq_sum);
int qa16_x86_dlpnn_translate_edge(int64_t m, const double *tx, int64_t nbd, const double *basis,
                                  const double *a, const double *la, const double *mu, double *line, double *gas);
void qa16_x86_omegasdlp(int64_t m, const double *tx, const double complex *moments, double *omega,
                       int32_t slp, int32_t gradient);

void qa16_x86_adjoint_update(int32_t n, int32_t first, int32_t count, const double *column,
                             const double *rhs, double *value);
int32_t qa16_x86_panel(int32_t n, int32_t first, int32_t last, double *lu, int32_t *pivots, double *scores);
void qa16_x86_schur_update(int32_t n, int32_t first, int32_t last, double *lu);
void qa16_x86_quaternion_solve(int32_t n, int32_t nrhs, const double *lu, const int32_t *pivots,
                              const double *inverse, double *rhs);

#endif
