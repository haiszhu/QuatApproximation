/* Vectors of four and the matrix products of the order-8 kernels with AVX2, for portable/vr8.h. */
#include <immintrin.h>

typedef __m256d v4, wide;
enum { WIDE = 4 };
#define WLANE(b, i) _mm256_permute_pd((b), 15*(i))
#define WZIP(a, b, i) _mm256_shuffle_pd((a), (b), 15*(i))
#define SPREAD(v, i) _mm256_broadcast_sd((const double *)&(v) + (i))
INLINE __m256i first_rows(int n) { return _mm256_cmpgt_epi64(_mm256_set1_epi64x(n), _mm256_setr_epi64x(0, 1, 2, 3)); }
INLINE v4 take(const double *p, int part) { return part ? _mm256_maskload_pd(p, first_rows(part)) : _mm256_loadu_pd(p); }
INLINE void give(double *p, v4 v, int part) { if (part) _mm256_maskstore_pd(p, first_rows(part), v); else _mm256_storeu_pd(p, v); }
INLINE v4 wjoin(const v2 *a, const v2 *b) { return _mm256_set_m128d(*b, *a); }
INLINE void wsplit(v2 *a, v2 *b, v4 v) { *b = _mm256_extractf128_pd(v, 1); *a = _mm256_castpd256_pd128(v); }
INLINE double wsum(v4 v) { return hsum(_mm256_castpd256_pd128(v) + _mm256_extractf128_pd(v, 1)); }

#define EACH(i, n) _Pragma("GCC unroll 8") for (int i = 0; i < (n); ++i)
INLINE v4 rows(const double *p, int half) { return half ? _mm256_zextpd128_pd256(_mm_loadu_pd(p)) : _mm256_loadu_pd(p); }

/* s[h][i] = sum_k p[k][i] q[k][h] for W vectors of the nr rows p, two rows in the last one if half is set, and T targets
 * q of nq */
INLINE void sums(int W, int T, int half, int nb, int nr, const double *p, const double *q, int nq, v4 s[][3])
{
    v4 t[8][3];
    EACH(h, T) EACH(i, W) t[h][i] = _mm256_setzero_pd();
    for (int k = 0; k < nb; ++k, p += nr, q += nq) {
        v4 v[3];
        EACH(i, W) v[i] = rows(p + 4*i, half && i == W - 1);
        EACH(h, T) { const v4 u = _mm256_broadcast_sd(q + h); EACH(i, W) t[h][i] += v[i]*u; }
    }
    EACH(h, T) EACH(i, W) s[h][i] = t[h][i];
}

/* out(nr,n) = sum_k a[k*nr+.] b[k*np+j]: nr rows, even, by n targets in vectors of two, nb terms.
 * Twelve sums fill the registers, and eight or more keep the additions busy. */
NOINLINE void product(int nr, int nb, int n, const double *a, const v2 *b, int np, double *out, int ld)
{
    const int nw = (nr + 3)/4, blocks = (nw + 2)/3;
    for (int j = 0, T; j < n; j += T) {
        const double *q = (const double *)b + j;
        T = nw == 1 && j + 8 <= 2*np ? 8 : 4;
        for (int l = 0, i = 0; l < blocks; ++l) {
            const int w = (nw - i)/(blocks - l), half = nr%4 && l + 1 == blocks;
            const double *p = a + 4*i;
            v4 s[8][3];
#define SUMS(W, T) do { if (half) sums(W, T, 1, nb, nr, p, q, 2*np, s); else sums(W, T, 0, nb, nr, p, q, 2*np, s); } while (0)
            if (w == 3) SUMS(3, 4); else if (w == 2) SUMS(2, 4); else if (T == 8) SUMS(1, 8); else SUMS(1, 4);
#undef SUMS
            for (int h = 0; h < T && j + h < n; ++h)
                for (int r = 0; r < w; ++r) {
                    double *o = out + (j + h)*ld + 4*(i + r);
                    if (half && r == w - 1) _mm_storeu_pd(o, _mm256_castpd256_pd128(s[h][r])); else _mm256_storeu_pd(o, s[h][r]);
                }
            i += w;
        }
    }
}

/* The product of quaternions as in portable/vr8.h, for W vectors of rows and four columns c. l and r have the factors
 * of the real products nl and nr doubles apart. */
INLINE void quaternion_block(int W, int half, int K, int m, const double *l, int nl, const double *r, int nr, int n, int add,
                             v2 (*const c[4])[4])
{
    static const int to[4] = {1, 0, 2, 3};
    v4 x[4][4][3], s[4][3];
    EACH(h, 4) sums(W, 4, half, K, m, l + (4 + h)*nl, r + (4 + h)*nr, n, x[h]);
    EACH(j, 4) EACH(i, W) {
        const v4 e = x[0][j][i], f = x[1][j][i], g = x[2][j][i], w = x[3][j][i];
        const v4 p = e + f, q = g + w, u = f - e, t = w - g;
        x[0][j][i] = p + q; x[1][j][i] = p - q; x[2][j][i] = u + t; x[3][j][i] = u - t;
    }
    EACH(h, 4) {
        const double *p = l + h*nl, *q = r + h*nr;
        EACH(j, 4) EACH(i, W) {
            const v2 *o = c[j][2*i] + to[h];
            s[j][i] = x[h][j][i];
            if (add) s[j][i] += half && i == W - 1 ? _mm256_zextpd128_pd256(o[0]) : _mm256_set_m128d(o[4], o[0]);
        }
        for (int k = 0; k < K; ++k, p += m, q += n) {
            v4 v[3];
            EACH(i, W) v[i] = rows(p + 4*i, half && i == W - 1);
            EACH(j, 4) { const v4 u = _mm256_broadcast_sd(q + j); EACH(i, W) s[j][i] -= v[i]*u; }
        }
        EACH(j, 4) EACH(i, W) {
            v2 *o = c[j][2*i] + to[h];
            o[0] = _mm256_castpd256_pd128(s[j][i]);
            if (!half || i < W - 1) o[4] = _mm256_extractf128_pd(s[j][i], 1);
        }
    }
}
INLINE void quaternion_blocks(int m, int K, int n, const v2 *l, const v2 *r, int add, column *c, int rc)
{
    const int nw = (m + 3)/4, blocks = (nw + 2)/3;
    for (int j = 0; j < n; j += 4)
        for (int t = 0, i = 0; t < blocks; ++t) {
            const int w = (nw - i)/(blocks - t), half = m%4 && t + 1 == blocks;
            const double *p = (const double *)l + 4*i, *q = (const double *)r + j;
            v2 (*const o[4])[4] = {c[j] + rc/2 + 2*i, c[j + 1] + rc/2 + 2*i, c[j + 2] + rc/2 + 2*i, c[j + 3] + rc/2 + 2*i};
#define BLOCK(W) do { if (half) quaternion_block(W, 1, K, m, p, K*m, q, K*n, n, add, o); \
                      else quaternion_block(W, 0, K, m, p, K*m, q, K*n, n, add, o); } while (0)
            if (w == 3) BLOCK(3); else if (w == 2) BLOCK(2); else BLOCK(1);
#undef BLOCK
            i += w;
        }
}

/* The gemm_block of portable/edges_vr8.c, by rows in vectors of four, of which the last has odd rows if that is not 0 */
enum { STRIP = 3 };
INLINE void gemm_block(int W, int k, const double *a, int lda, const double *const b[4], double *c, int ldc, int n, int odd)
{
    v4 s[4][3];
    if (W > STRIP) return;                  /* never asked for */
    EACH(h, 4) EACH(i, W) s[h][i] = _mm256_setzero_pd();
    for (int l = 0; l < k; ++l, a += lda) {
        v4 v[3];
        EACH(i, W) v[i] = take(a + 4*i, odd);
        EACH(h, 4) { const v4 u = _mm256_broadcast_sd(b[h] + l); EACH(i, W) s[h][i] += v[i]*u; }
    }
    for (int h = 0; h < n; ++h) EACH(i, W) give(c + h*(int64_t)ldc + 4*i, s[h][i], odd);
}
#undef EACH
