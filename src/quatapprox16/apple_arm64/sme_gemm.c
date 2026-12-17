/* FP64 matrix products on the SME outer-product engine, or through dgemm
 * where qa16_arm_sme_available() answers 0.
 *
 * The file is compiled for the baseline Apple ARM64 target; only the
 * functions marked SME_TARGET use SME instructions, and they are reached
 * only after qa16_arm_sme_available() succeeds. The compiler owns the
 * streaming-mode and ZA transitions (locally streaming, new ZA state). */
#include <arm_sme.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/sysctl.h>
#include "qa16_arm.h"

#define SME_TARGET __attribute__((target("sme2,sme-f64f64")))

extern void dgemm_(const char *, const char *, const int *, const int *, const int *, const double *,
                   const double *, const int *, const double *, const int *, const double *, double *, const int *);

/* The Makefile's RRQ_ENABLE_SME: 0 (default) builds without SME dispatch. */
#ifndef RRQ_ENABLE_SME
#define RRQ_ENABLE_SME 0
#endif

SME_TARGET static size_t streaming_bytes(void)
{
    size_t bytes;
    __asm__("rdsvl %0, #1" : "=r"(bytes));
    return bytes;
}

int qa16_arm_sme_available(void)
{
    /* Answered before the feature bits and the streaming vector length are read. */
    if (!RRQ_ENABLE_SME) return 0;
    /* 0 unknown, 1 available, 2 unavailable; a benign race recomputes it. */
    static volatile int state = 0;
    if (state == 0) {
        const char *names[] = {"hw.optional.arm.FEAT_SME", "hw.optional.arm.FEAT_SME2",
                               "hw.optional.arm.FEAT_SME_F64F64"};
        int ok = 1;
        for (size_t i = 0; i < 3 && ok; ++i) {
            int flag = 0;
            size_t size = sizeof flag;
            if (sysctlbyname(names[i], &flag, &size, NULL, 0) != 0 || !flag) ok = 0;
        }
        if (ok) ok = streaming_bytes() == 64;
        state = ok ? 1 : 2;
    }
    return state == 1;
}

/* One 16 x 32 block of C in the eight FP64 tiles: tile 4r+c holds rows
 * 8r..8r+7 and columns 8c..8c+7. Vertical tile slices are columns of C. */
#define FOR_TILES(X) X(0,0,0) X(1,0,1) X(2,0,2) X(3,0,3) X(4,1,0) X(5,1,1) X(6,1,2) X(7,1,3)
#define STORE_TILE(t, r, c)                                                             \
    for (int s = 0; s < 8; ++s) {                                                       \
        int64_t col = j0 + 8 * (c) + s;                                                 \
        if (col < N) svst1_ver_za64(t, s, (r) ? row1 : row0, C + i0 + 8 * (r) + col * ldc); \
    }
#define LOAD_TILE(t, r, c)                                                              \
    for (int s = 0; s < 8; ++s) {                                                       \
        int64_t col = j0 + 8 * (c) + s;                                                 \
        if (col < N) svld1_ver_za64(t, s, (r) ? row1 : row0, C + i0 + 8 * (r) + col * ldc); \
    }
#define OUTER_STEP(op)                                                                  \
    for (int64_t k = 0; k < K; ++k) {                                                   \
        svfloat64_t a0 = svld1_f64(row0, a), a1 = svld1_f64(row1, a + 8);               \
        svfloat64_t b0 = svld1_f64(col0, b), b1 = svld1_f64(col1, b + 8);               \
        svfloat64_t b2 = svld1_f64(col2, b + 16), b3 = svld1_f64(col3, b + 24);         \
        op(0, row0, col0, a0, b0); op(1, row0, col1, a0, b1);                           \
        op(2, row0, col2, a0, b2); op(3, row0, col3, a0, b3);                           \
        op(4, row1, col0, a1, b0); op(5, row1, col1, a1, b1);                           \
        op(6, row1, col2, a1, b2); op(7, row1, col3, a1, b3);                           \
        a += lda;                                                                       \
        b += ldb;                                                                       \
    }

SME_TARGET __arm_locally_streaming __arm_new("za")
static void gemm_streaming(int64_t M, int64_t N, int64_t K, const double *A, int64_t lda,
                           const double *B, int64_t ldb, double *C, int64_t ldc, int mode)
{
    for (int64_t j0 = 0; j0 < N; j0 += 32) {
        const svbool_t col0 = svwhilelt_b64(j0, N), col1 = svwhilelt_b64(j0 + 8, N);
        const svbool_t col2 = svwhilelt_b64(j0 + 16, N), col3 = svwhilelt_b64(j0 + 24, N);
        for (int64_t i0 = 0; i0 < M; i0 += 16) {
            const svbool_t row0 = svwhilelt_b64(i0, M), row1 = svwhilelt_b64(i0 + 8, M);
            if (mode == 0) {
                svzero_za();
            } else {
                FOR_TILES(LOAD_TILE)
            }
            const double *a = A + i0, *b = B + j0;
            if (mode >= 0) {
                OUTER_STEP(svmopa_za64_f64_m)
            } else {
                OUTER_STEP(svmops_za64_f64_m)
            }
            FOR_TILES(STORE_TILE)
        }
    }
}

void qa16_arm_gemm(int64_t M, int64_t N, int64_t K, const double *A, int64_t lda,
                   const double *B, int64_t ldb, double *C, int64_t ldc, int mode)
{
    if (!qa16_arm_sme_available()) {
        /* B's rows are the columns of dgemm's transposed right factor. */
        if (M <= 0 || N <= 0) return;
        const int m = (int)M, n = (int)N, k = (int)K, la = (int)lda, lb = (int)ldb, lc = (int)ldc;
        const double alpha = mode < 0 ? -1.0 : 1.0, beta = mode == 0 ? 0.0 : 1.0;
        dgemm_("N", "T", &m, &n, &k, &alpha, A, &la, B, &lb, &beta, C, &lc);
        return;
    }
    const uint64_t flags = qa16_arm_read_fpsr();
    gemm_streaming(M, N, K, A, lda, B, ldb, C, ldc, mode);
    qa16_arm_write_fpsr(flags);
}
