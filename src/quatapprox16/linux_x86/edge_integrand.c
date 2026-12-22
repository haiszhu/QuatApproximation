#pragma GCC target("avx2")
#include "qa16_x86.h"
#include <immintrin.h>
#include <math.h>

typedef __m256d vec;
typedef struct { vec c[3]; } xyz;

/* Scan real and imaginary parts together. The original expression uses
 * strict bounds and permits zero. The first three modes are handled by
 * the linear correction and do not enter the reduced contraction. */
static inline int outside_range(const double *x, int64_t n, vec lo, vec hi)
{
    vec mask = _mm256_setzero_pd();
    int64_t i = 0;
    for (; i+3 < n; i += 4) {
        vec a = _mm256_andnot_pd(_mm256_set1_pd(-0.0), _mm256_loadu_pd(x+i));
        vec small = _mm256_and_pd(_mm256_cmp_pd(a, lo, _CMP_LT_OQ),
                                  _mm256_cmp_pd(a, _mm256_setzero_pd(), _CMP_NEQ_OQ));
        mask = _mm256_or_pd(mask, _mm256_or_pd(small, _mm256_cmp_pd(a, hi, _CMP_GT_OQ)));
    }
    for (; i < n; ++i) {
        double a = fabs(x[i]);
        if (a > hi[0] || (a != 0 && a < lo[0])) return 1;
    }
    return _mm256_movemask_pd(mask);
}

int qa16_x86_extreme(int64_t m, int64_t ncoeff, const double complex *at,
                      int64_t size, const double *basis, double lower, double upper)
{
    const vec lo = _mm256_set1_pd(lower), hi = _mm256_set1_pd(upper);
    /* Each mode has eight doubles and the basis has 900 columns. */
    for (int64_t j = 0; j < m; ++j) {
        const double complex *q = at + 4*(ncoeff*j + 3);
        if (outside_range((const double *)q, 8*(ncoeff-3), lo, hi)) return 1;
    }
    return outside_range(basis, size, lo, hi) != 0;
}

static inline vec dot(xyz a, xyz b)
{
    return _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a.c[0], b.c[0]), _mm256_mul_pd(a.c[1], b.c[1])),
                         _mm256_mul_pd(a.c[2], b.c[2]));
}

static inline xyz load_points(const double *p, int lanes)
{
    const double *q = lanes > 1 ? p+3 : p;
    const double *r = lanes > 2 ? p+6 : q;
    const double *s = lanes > 3 ? p+9 : r;
    return (xyz){{_mm256_setr_pd(p[0], q[0], r[0], s[0]), _mm256_setr_pd(p[1], q[1], r[1], s[1]),
                  _mm256_setr_pd(p[2], q[2], r[2], s[2])}};
}

static inline xyz broadcast(const double *p)
{
    return (xyz){{_mm256_broadcast_sd(p), _mm256_broadcast_sd(p+1), _mm256_broadcast_sd(p+2)}};
}

static inline xyz load_field(const double *p, int64_t stride, int lanes, __m256i mask)
{
    if (lanes == 4) return (xyz){{_mm256_loadu_pd(p), _mm256_loadu_pd(p+stride), _mm256_loadu_pd(p+2*stride)}};
    return (xyz){{_mm256_maskload_pd(p, mask), _mm256_maskload_pd(p+stride, mask), _mm256_maskload_pd(p+2*stride, mask)}};
}

static inline void store(double *p, int lanes, __m256i mask, vec value)
{
    if (lanes == 4) _mm256_storeu_pd(p, value);
    else _mm256_maskstore_pd(p, mask, value);
}

static inline xyz cross(xyz r, xyz t)
{
    xyz result;
    for (int c = 0; c < 3; ++c) {
        const int a = (c+1)%3, b = (c+2)%3;
        result.c[c] = _mm256_sub_pd(_mm256_mul_pd(r.c[a], t.c[b]), _mm256_mul_pd(r.c[b], t.c[a]));
    }
    return result;
}

static inline xyz project_tangent(xyz r, xyz t)
{
    xyz result;
    for (int c = 0; c < 3; ++c) {
        const int a = c == 0 ? 1 : 0, b = c == 2 ? 1 : 2;
        const vec aa = _mm256_mul_pd(r.c[a], r.c[a]), bb = _mm256_mul_pd(r.c[b], r.c[b]);
        const vec ca = _mm256_mul_pd(_mm256_mul_pd(r.c[c], r.c[a]), t.c[a]);
        const vec cb = _mm256_mul_pd(_mm256_mul_pd(r.c[c], r.c[b]), t.c[b]);
        const vec diagonal = _mm256_mul_pd(_mm256_add_pd(aa, bb), t.c[c]);
        result.c[c] = c == 2 ? _mm256_sub_pd(_mm256_add_pd(ca, cb), diagonal)
                             : _mm256_add_pd(_mm256_sub_pd(ca, diagonal), cb);
    }
    return result;
}

/* For SLPn (sets == 4 without g5), field is the four independent columns
 * per target in f0(nbd,4,count) order. All other paths have one block of
 * sets*count columns per Cartesian component. DLPn also returns g5 and
 * optional f0. Its optional uv stores the high-degree J.r and J.t columns. */
void qa16_x86_edge_fields(int64_t count, int64_t nbd, int64_t sets, const double *tx, const double *sxbd,
                         const double *dsxbd, const double *field, const double *linear, double *g1, double *g3,
                         const double *phi, const double *constant, double *g5, double *f0, const double *uv)
{
    const int64_t stride = nbd*sets*count;
    const int output_sets = g5 ? 3 : (int)sets;
    const vec one = _mm256_set1_pd(1.0), negative = _mm256_set1_pd(-0.0);
    for (int64_t j = 0; j < count; ++j) {
        const xyz target = broadcast(tx+3*j);
        const double *lin = linear+3*sets*j;
        for (int64_t i = 0; i < nbd; i += 4) {
            const int lanes = nbd-i < 4 ? (int)(nbd-i) : 4;
            const __m256i mask = _mm256_setr_epi64x(-1, -(lanes > 1), -(lanes > 2), -(lanes > 3));
            const xyz points = load_points(sxbd+3*i, lanes), t = load_points(dsxbd+3*i, lanes);
            const xyz r = {{_mm256_sub_pd(points.c[0], target.c[0]), _mm256_sub_pd(points.c[1], target.c[1]),
                            _mm256_sub_pd(points.c[2], target.c[2])}};
            const xyz b = project_tangent(r, t);
            const vec rinv = _mm256_div_pd(one, _mm256_sqrt_pd(dot(r, r)));
            const vec rinv3 = _mm256_mul_pd(_mm256_mul_pd(rinv, rinv), rinv);
            const double *fbase = field+j*sets*nbd+i;
            const int64_t out = j*output_sets*nbd+i;
            if (phi) {
                xyz f = load_field(fbase, stride, lanes, mask), l = broadcast(lin);
                for (int c = 0; c < 3; ++c) f.c[c] = _mm256_add_pd(f.c[c], l.c[c]);
                const vec first = _mm256_sub_pd(dot(cross(r, t), f), dot(t, broadcast(constant+3*j)));
                const vec third = dot(b, load_field(phi+j*nbd+i, stride, lanes, mask));
                store(g1+out, lanes, mask, _mm256_mul_pd(rinv, first));
                store(g3+out, lanes, mask, _mm256_mul_pd(_mm256_xor_pd(rinv3, negative), third));
            } else if (g5) {
                const xyz f = load_field(fbase, stride, lanes, mask);
                const vec rt = dot(r, t), rf = dot(r, f), tf = dot(t, f), bf = dot(b, f);
                const vec tl = dot(t, broadcast(lin));
                for (int c = 0; c < 3; ++c) {
                    const xyz df = load_field(fbase+(c+1)*nbd, stride, lanes, mask);
                    const int64_t dst = out+c*nbd;
                    vec third = dot(b, df);
                    if (uv) {
                        const double *u = uv+(2*c*count+j)*nbd+i, *v = u+count*nbd;
                        const vec jr = lanes == 4 ? _mm256_loadu_pd(u) : _mm256_maskload_pd(u,mask);
                        const vec jt = lanes == 4 ? _mm256_loadu_pd(v) : _mm256_maskload_pd(v,mask);
                        third += rt*jr-dot(r,r)*jt;
                    }
                    third = _mm256_add_pd(third, _mm256_mul_pd(r.c[c], tl));
                    third = _mm256_sub_pd(third, _mm256_mul_pd(f.c[c], rt));
                    third = _mm256_sub_pd(third, _mm256_mul_pd(t.c[c], rf));
                    third = _mm256_add_pd(third, _mm256_mul_pd(_mm256_add_pd(r.c[c], r.c[c]), tf));
                    vec fifth = _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(3.0), r.c[c]), bf);
                    fifth = _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(fifth, rinv3), rinv), rinv);
                    store(g1+dst, lanes, mask, _mm256_mul_pd(rinv, dot(t, broadcast(lin+3*(c+1)))));
                    store(g3+dst, lanes, mask, _mm256_mul_pd(rinv3, third));
                    store(g5+dst, lanes, mask, fifth);
                    if (f0) store(f0+dst, lanes, mask, f.c[c]);
                }
            } else if (sets == 4) {
                // Form the four left products in registers from a,b,c,d.
                const xyz f = load_field(fbase, nbd, lanes, mask);
                const vec d = lanes == 4 ? _mm256_loadu_pd(fbase+3*nbd)
                                         : _mm256_maskload_pd(fbase+3*nbd, mask);
                const vec x = f.c[0], y = f.c[1], z = f.c[2];
                const xyz left[4] = {f, {{d, _mm256_xor_pd(z, negative), y}},
                                        {{z, d, _mm256_xor_pd(x, negative)}},
                                        {{_mm256_xor_pd(y, negative), x, d}}};
                for (int p = 0; p < 4; ++p) {
                    const int64_t dst = out+p*nbd;
                    store(g1+dst, lanes, mask, _mm256_mul_pd(rinv, dot(t, broadcast(lin+3*p))));
                    store(g3+dst, lanes, mask, _mm256_mul_pd(rinv3, dot(b, left[p])));
                }
            } else {
                const xyz f = load_field(fbase, stride, lanes, mask);
                store(g1+out, lanes, mask, _mm256_mul_pd(rinv, dot(t, broadcast(lin))));
                store(g3+out, lanes, mask, _mm256_mul_pd(rinv3, dot(b, f)));
            }
        }
    }
}
