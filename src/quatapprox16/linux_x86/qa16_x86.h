#ifndef QA16_X86_H
#define QA16_X86_H

#include <complex.h>
#include <stdint.h>
#include <immintrin.h>

typedef struct { __m256d re, im; } qa16_x86_complex4;
void qa16_x86_backward_harmonics(int count, const double *tx, int top, int gradient,
                                qa16_x86_complex4 out[][153]);

void qa16_x86_pack_pair(int32_t rows, int32_t cols, int32_t ld, int32_t ldp, const double *a, const double *b,
                        double *plus, double *minus);
void qa16_x86_dlp_edge_moments(int64_t ncol, const double *product, double complex *moments);
void qa16_x86_dlpn_backward(int64_t m, const double *tx, const double complex *moments, double *rows, const _Bool *apply);
void qa16_x86_dlpnn_backward(int64_t m, const double *tx, const double *product, const double complex *low,
                            double *rows);
int qa16_x86_sto_slpn_traces(int nedge, const double *x, const double *a, double *grad, double *values);
void qa16_x86_fit_trace3(int64_t m, const double *x, const double *a, double *grad, double *values);
void qa16_x86_edge_harmonics(int64_t nbd, const double *edge_basis, double *harmonics);
void qa16_x86_dlp_edge_translate(int64_t m, const double *tx, const double *product, const double complex *low,
                                  double *omega, const _Bool *apply);
void qa16_x86_slp_edge_translate(int64_t m, const double *tx, const double *product, const double complex *low,
                                  double *alpha, double *chi, const _Bool *apply);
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
int32_t qa16_x86_quaternion_factor(int32_t n, double *lu, int32_t *pivots, int32_t block_size);
void qa16_x86_quaternion_leaf(int32_t n, int32_t nrhs, int32_t first, int32_t last,
                             const double *lu, double *rhs, const double *inverse);
void qa16_x86_quaternion_solve(int32_t n, int32_t nrhs, const double *lu, const int32_t *pivots,
                              const double *inverse, double *rhs);

#endif
