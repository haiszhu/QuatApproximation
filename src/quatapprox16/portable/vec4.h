#ifndef QA16_VEC4_H
#define QA16_VEC4_H

/* Four doubles, in one AVX2 register or two NEON registers. Arithmetic uses
 * the compiler's vector operators. Only the fused multiply-add and the square
 * root name the platform. */
#ifdef __x86_64__
#pragma GCC target("avx2,fma")
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <math.h>

#ifdef __x86_64__
typedef __m256d_u vec;
#else
typedef double vec __attribute__((vector_size(32),aligned(1),may_alias));
#endif

#define VEC4(a,b,c,d) ((vec){(a),(b),(c),(d)})
static inline vec vec_set(double x) { return (vec){x,x,x,x}; }
static inline vec vec_load(const double *p) { return *(const vec *)p; }
static inline void vec_store(double *p, vec x) { *(vec *)p = x; }

#ifdef __x86_64__
static inline vec vec_fma(vec a, vec b, vec c) { return _mm256_fmadd_pd(a,b,c); }
static inline vec vec_sqrt(vec a) { return _mm256_sqrt_pd(a); }
#elif defined(__aarch64__)
#define VEC_LOW(a) __builtin_shufflevector(a,a,0,1)
#define VEC_HIGH(a) __builtin_shufflevector(a,a,2,3)
static inline vec vec_join(float64x2_t a, float64x2_t b) { return __builtin_shufflevector(a,b,0,1,2,3); }
static inline vec vec_fma(vec a, vec b, vec c)
{
    return vec_join(vfmaq_f64(VEC_LOW(c),VEC_LOW(a),VEC_LOW(b)),vfmaq_f64(VEC_HIGH(c),VEC_HIGH(a),VEC_HIGH(b)));
}
static inline vec vec_sqrt(vec a) { return vec_join(vsqrtq_f64(VEC_LOW(a)),vsqrtq_f64(VEC_HIGH(a))); }
#else
static inline vec vec_fma(vec a, vec b, vec c)
{
    return VEC4(fma(a[0],b[0],c[0]),fma(a[1],b[1],c[1]),fma(a[2],b[2],c[2]),fma(a[3],b[3],c[3]));
}
static inline vec vec_sqrt(vec a) { return VEC4(sqrt(a[0]),sqrt(a[1]),sqrt(a[2]),sqrt(a[3])); }
#endif

/* Rows a:d of a 4 x 4 block to its columns. */
static inline void vec_transpose(vec a, vec b, vec c, vec d, vec out[4])
{
    const vec e = __builtin_shufflevector(a,b,0,4,2,6), f = __builtin_shufflevector(a,b,1,5,3,7);
    const vec g = __builtin_shufflevector(c,d,0,4,2,6), h = __builtin_shufflevector(c,d,1,5,3,7);
    out[0] = __builtin_shufflevector(e,g,0,1,4,5);
    out[1] = __builtin_shufflevector(f,h,0,1,4,5);
    out[2] = __builtin_shufflevector(e,g,2,3,6,7);
    out[3] = __builtin_shufflevector(f,h,2,3,6,7);
}

#endif
