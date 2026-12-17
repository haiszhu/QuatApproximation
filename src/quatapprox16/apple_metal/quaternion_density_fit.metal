// Scalar DLP and SLP fits in float pairs with one step of compensated
// iterative refinement, after src/linux_cuda/quaternion_density_fit.cu. One
// threadgroup owns one patch and thread i its row i. Compiled after
// quaternion_lu.metal, whose quaternions and products it uses.

static inline Quaternion conjugate(Quaternion q)
{
    return Quaternion{float4(q.h.x, -q.h.yzw), float4(q.l.x, -q.l.yzw)};
}

// P*Q^H=L*U. Apply U^-H and L^-H, broadcasting each completed row to the
// other threads. The caller scatters by P^T. diagonal times scale is the
// inverse of the conjugate pivot.
static inline Quaternion solve(const device float4 *lu, Quaternion v, Quaternion diagonal, float scale,
                               threadgroup Quaternion *solved, int i)
{
    for (int j = 0; j < n; ++j) {
        if (i == j) {
            v = scaled(norm(add_product(Quaternion{float4(0), float4(0)}, diagonal, v)), scale);
            solved[j] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i > j && i < n) v = norm(add_product(v, conjugate(load(lu, j, i)), negative(solved[j])));
    }
    for (int j = n - 1; j >= 0; --j) {
        if (i == j) solved[j] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i < j) v = norm(add_product(v, conjugate(load(lu, j, i)), negative(solved[j])));
    }
    return v;
}

// Three floats a+b+c. The residual cancels down to the last bits of a pair,
// so it needs the next 24 bits of every product: a and b are summed exactly
// and c in float.
struct Residual {
    float4 a, b, c;
};

// s + x*y for one pair x and four pairs y.
static inline Residual accumulate(Residual s, float xh, float xl, float4 yh, float4 yl)
{
    const float4 p = xh * yh, c = xh * yl, d = xl * yh;
    float4 low = (fma(float4(xh), yl, -c) + fma(float4(xl), yh, -d)) + xl * yl;
    float4 t = s.a + p, v = t - s.a;
    const float4 second[4] = {(s.a - (t - v)) + (p - v), fma(float4(xh), yh, -p), c, d};
    s.a = t;
    for (int k = 0; k < 4; ++k) {
        t = s.b + second[k];
        v = t - s.b;
        low += (s.b - (t - v)) + (second[k] - v);
        s.b = t;
    }
    s.c += low;
    return s;
}

// The pair nearest a three-float sum.
static inline Quaternion rounded(Residual s)
{
    float4 t = s.a + s.b, v = t - s.a;
    const float4 low = ((s.a - (t - v)) + (s.b - v)) + s.c;
    const float4 h = t + low;
    v = h - t;
    return Quaternion{h, (t - (h - v)) + (low - v)};
}

// Row i of rhs - Q*x for Q=X*i+Y*j+Z*k, whose real part is zero.
static inline Quaternion residual(const device float4 *q, Quaternion rhs, const threadgroup Quaternion *x, int i)
{
    Residual s = {rhs.h, rhs.l, float4(0)};
    for (int j = 0; j < n; ++j) {
        const Quaternion g = load(q, i, j), b = negative(x[j]);
        s = accumulate(s, g.h.y, g.l.y, float4(-b.h.y, b.h.x, -b.h.w, b.h.z), float4(-b.l.y, b.l.x, -b.l.w, b.l.z));
        s = accumulate(s, g.h.z, g.l.z, float4(-b.h.z, b.h.w, b.h.x, -b.h.y), float4(-b.l.z, b.l.w, b.l.x, -b.l.y));
        s = accumulate(s, g.h.w, g.l.w, float4(-b.h.w, -b.h.z, b.h.y, b.h.x), float4(-b.l.w, -b.l.z, b.l.y, b.l.x));
    }
    return rounded(s);
}

// What thread i keeps for the solves of a patch: the inverse of its conjugate
// pivot with its scale, and the row its solution belongs to, traced through
// the reverse pivot sequence once for all solves.
struct Row {
    Quaternion diagonal;
    float scale;
    int dst;
};

static inline Row pivot(const device float4 *lu, const device int *pivots, threadgroup int *swaps, int i)
{
    Row row = {Quaternion{float4(0), float4(0)}, 1, i};
    if (i < n) {
        swaps[i] = pivots[i] - 1;
        const Quaternion p = load(lu, i, i);
        const float4 m = fabs(p.h);
        row.scale = column_scale(max(max(m.x, m.y), max(m.z, m.w)));
        row.diagonal = inverse(conjugate(scaled(p, row.scale)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = n - 1; j >= 0; --j) {
        const int k = swaps[j];
        row.dst = row.dst == j ? k : row.dst == k ? j : row.dst;
    }
    return row;
}

// The refined solve of one right-hand side: thread i gives its row of rhs and
// gets row.dst of the solution. x takes the first solution for the residual.
static inline Quaternion refined(const device float4 *q, const device float4 *lu, Quaternion rhs, Row row,
                                 threadgroup Quaternion *solved, threadgroup Quaternion *x, int i)
{
    const Quaternion v = solve(lu, rhs, row.diagonal, row.scale, solved, i);
    if (i < n) x[row.dst] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Quaternion correction = rhs;
    if (i < n) correction = residual(q, rhs, x, i);
    correction = solve(lu, correction, row.diagonal, row.scale, solved, i);
    const float4 t = v.h + correction.h, w = t - v.h;
    return norm(Quaternion{t, ((v.h - (t - w)) + (correction.h - w)) + (v.l + correction.l)});
}

// q(8,136,136,count) is Q packed by row as the factor is, sigma(2,136,count)
// the density and a(8,136,count) the fitted coefficients, each a float pair.
// lu, pivots and info are the outputs of factor on Q^H. A patch with a
// nonzero info leaves a untouched.
kernel void fit(const device float4 *q [[buffer(0)]], const device float2 *sigma [[buffer(1)]],
                const device float4 *lu [[buffer(2)]], const device int *pivots [[buffer(3)]],
                const device int *info [[buffer(4)]], device float4 *a [[buffer(5)]],
                uint patch [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]])
{
    if (info[patch] != 0) return;
    const int i = int(thread_id);
    q += patch * uint(2 * n * n);
    lu += patch * uint(2 * n * n);
    threadgroup Quaternion solved[n], x[n];
    threadgroup int swaps[n];
    const Row row = pivot(lu, pivots + patch * uint(n), swaps, i);
    Quaternion density = {float4(0), float4(0)};
    if (i < n) {
        const float2 s = sigma[patch * uint(n) + thread_id];
        density.h.x = s.x;
        density.l.x = s.y;
    }
    const Quaternion v = refined(q, lu, density, row, solved, x, i);
    if (i < n) {
        a += 2 * (patch * uint(n) + uint(row.dst));
        a[0] = v.h;
        a[1] = v.l;
    }
}

// The fit of a pure imaginary right-hand side with the same factor:
// vector(2,3,136,count) is [0; v] at each node, in the patch frame. The other
// arguments are fit's.
kernel void fit_vector(const device float4 *q [[buffer(0)]], const device float2 *vector [[buffer(1)]],
                       const device float4 *lu [[buffer(2)]], const device int *pivots [[buffer(3)]],
                       const device int *info [[buffer(4)]], device float4 *a [[buffer(5)]],
                       uint patch [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]])
{
    if (info[patch] != 0) return;
    const int i = int(thread_id);
    q += patch * uint(2 * n * n);
    lu += patch * uint(2 * n * n);
    threadgroup Quaternion solved[n], x[n];
    threadgroup int swaps[n];
    const Row row = pivot(lu, pivots + patch * uint(n), swaps, i);
    Quaternion rhs = {float4(0), float4(0)};
    if (i < n) {
        const device float2 *v = vector + 3 * (patch * uint(n) + thread_id);
        rhs.h = float4(0, v[0].x, v[1].x, v[2].x);
        rhs.l = float4(0, v[0].y, v[1].y, v[2].y);
    }
    const Quaternion fitted = refined(q, lu, rhs, row, solved, x, i);
    if (i < n) {
        a += 2 * (patch * uint(n) + uint(row.dst));
        a[0] = fitted.h;
        a[1] = fitted.l;
    }
}

// The fits of the SLP and of SLPn, its target gradient, with the one factor:
// d fits [0, sigma R n] and, for the SLP, g fits -fm d, the D part of Green's
// identity. normal(2,3,136,count) holds the global unit normals;
// frame(2,13,count), whose rotation is column-major and unscaled, and
// fm(2,136,136,count) come from the patch setup. The SLP's a(8,136,2,count)
// takes g first and d second; SLPn's a(8,136,count) is d.
template <bool slp>
static inline void fit_normal(const device float4 *q, const device float2 *sigma, const device float4 *lu,
                              const device int *pivots, device float4 *a, const device float2 *normal,
                              const device float2 *frame, const device float2 *fm, threadgroup Quaternion *solved,
                              threadgroup Quaternion *x, threadgroup int *swaps, uint patch, uint thread_id)
{
    const int i = int(thread_id);
    q += patch * uint(2 * n * n);
    lu += patch * uint(2 * n * n);
    a += (slp ? 4 : 2) * patch * uint(n);
    const Row row = pivot(lu, pivots + patch * uint(n), swaps, i);
    const Residual zero = {float4(0), float4(0), float4(0)};
    Quaternion rhs = {float4(0), float4(0)};
    if (i < n) {
        const device float2 *u = normal + 3 * (patch * uint(n) + thread_id), *f = frame + 13 * patch;
        Residual s = zero;
        for (int k = 0; k < 3; ++k)
            s = accumulate(s, u[k].x, u[k].y, float4(0, f[3 * k].x, f[3 * k + 1].x, f[3 * k + 2].x),
                           float4(0, f[3 * k].y, f[3 * k + 1].y, f[3 * k + 2].y));
        const Quaternion rotated = rounded(s);
        const float2 density = sigma[patch * uint(n) + thread_id];
        rhs = rounded(accumulate(zero, density.x, density.y, rotated.h, rotated.l));
    }
    const Quaternion d = refined(q, lu, rhs, row, solved, x, i);
    if (i < n) {
        const int first = slp ? 2 * (n + row.dst) : 2 * row.dst;
        x[row.dst] = d;
        a[first] = d.h;
        a[first + 1] = d.l;
    }
    if (!slp) return;
    fm += patch * uint(n * n);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < n) {
        Residual s = zero;
        for (int j = 0; j < n; ++j) {
            const float2 h = fm[j * n + i];
            s = accumulate(s, -h.x, -h.y, x[j].h, x[j].l);
        }
        rhs = rounded(s);
    }
    // The second solve overwrites x.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const Quaternion g = refined(q, lu, rhs, row, solved, x, i);
    if (i < n) {
        a[2 * row.dst] = g.h;
        a[2 * row.dst + 1] = g.l;
    }
}

// The other arguments are fit's.
kernel void fit_slp(const device float4 *q [[buffer(0)]], const device float2 *sigma [[buffer(1)]],
                    const device float4 *lu [[buffer(2)]], const device int *pivots [[buffer(3)]],
                    const device int *info [[buffer(4)]], device float4 *a [[buffer(5)]],
                    const device float2 *normal [[buffer(6)]], const device float2 *frame [[buffer(7)]],
                    const device float2 *fm [[buffer(8)]],
                    uint patch [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]])
{
    if (info[patch] != 0) return;
    threadgroup Quaternion solved[n], x[n];
    threadgroup int swaps[n];
    fit_normal<true>(q, sigma, lu, pivots, a, normal, frame, fm, solved, x, swaps, patch, thread_id);
}

kernel void fit_slpn(const device float4 *q [[buffer(0)]], const device float2 *sigma [[buffer(1)]],
                     const device float4 *lu [[buffer(2)]], const device int *pivots [[buffer(3)]],
                     const device int *info [[buffer(4)]], device float4 *a [[buffer(5)]],
                     const device float2 *normal [[buffer(6)]], const device float2 *frame [[buffer(7)]],
                     uint patch [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]])
{
    if (info[patch] != 0) return;
    threadgroup Quaternion solved[n], x[n];
    threadgroup int swaps[n];
    fit_normal<false>(q, sigma, lu, pivots, a, normal, frame, nullptr, solved, x, swaps, patch, thread_id);
}
