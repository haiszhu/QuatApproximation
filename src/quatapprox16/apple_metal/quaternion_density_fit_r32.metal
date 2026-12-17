// Scalar DLP and SLP fits in native FP32 with one step of compensated iterative
// refinement, after the float path of src/linux_cuda/quaternion_density_fit.cu
// (qa16_cuda_lap3ddlp_fit_r32, qa16_cuda_lap3dslp_fit_r32). One threadgroup owns one patch and thread i
// its row i. Compiled after quaternion_lu_r32.metal, whose quaternion products
// it uses. The 136-node fit is ill-conditioned in FP32: both solves keep the
// CPU's order of rounded operations, as the CUDA kernel does, because another
// order changes the solution.

// The exponent of the largest part, as frexp gives it.
static inline int exponent(float4 v)
{
    const float4 a = fabs(v);
    const float m = max(max(a.x, a.y), max(a.z, a.w));
    return m == 0 ? 0 : ((as_type<int>(m) >> 23) & 255) - 126;
}

// v times 2^e, with one normal power of two when it is representable.
static inline float4 scale(float4 v, int e)
{
    if (e >= -126 && e <= 127) return v * as_type<float>((e + 127) << 23);
    return ldexp(v, int4(e));
}

// The inverse of the conjugate pivot, normalised by its exponent.
struct Diagonal {
    float4 normalized_inverse;
    int power;

    void prepare(float4 p)
    {
        power = exponent(p);
        p = scale(p, -power);
        normalized_inverse = p / (((p.x * p.x + p.y * p.y) + p.z * p.z) + p.w * p.w);
    }

    // Left division by the conjugate pivot. The right-hand side is normalised
    // as well, to protect the quaternion product.
    float4 apply(float4 rhs) const
    {
        const int e = exponent(rhs);
        return scale(product(normalized_inverse, scale(rhs, -e)), e - power);
    }
};

// P*Q^H=L*U. Apply U^-H and L^-H, broadcasting each completed row to the
// other threads. The caller scatters by P^T. In the second sweep every thread
// below a row forms its product and the row's owner subtracts them in
// ascending column order.
static inline float4 solve(const device float4 *lu, float4 v, Diagonal diagonal, threadgroup float4 *solved, int i)
{
    for (int j = 0; j < n; ++j) {
        if (i == j) {
            v = diagonal.apply(v);
            solved[j] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i > j && i < n) v -= product(conjugate(load(lu, j, i)), solved[j]);
    }
    for (int row = n - 1; row >= 0; --row) {
        if (i > row && i < n) solved[i] = product(conjugate(load(lu, i, row)), v);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i == row)
            for (int j = row + 1; j < n; ++j) v -= solved[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return v;
}

// A sum with its rounding errors: the exact product error and a two-sum.
struct Sum {
    float4 hi, lo;
};

static inline Sum add(Sum s, float a, float4 y)
{
    const float4 p = a * y, next = s.hi + p, part = next - s.hi;
    const float4 error = (s.hi - (next - part)) + (p - part);
    s.lo += fma(float4(a), y, -p) + error;
    s.hi = next;
    return s;
}

// Row i of rhs - MD*x for Q=X*i+Y*j+Z*k, whose real part is zero. The four
// passes take the real, i, j and k parts of x in turn: the nonzero entries of
// each row of MD in the CPU's column order.
static inline float4 residual(const device float4 *q, float4 rhs, const threadgroup float4 *x, int i)
{
    Sum s = {rhs, float4(0)};
    q += i * n;
    for (int j = 0; j < n; ++j) s = add(s, x[j].x, float4(0, -q[j].y, -q[j].z, -q[j].w));
    for (int j = 0; j < n; ++j) s = add(s, x[j].y, float4(q[j].y, 0, -q[j].w, q[j].z));
    for (int j = 0; j < n; ++j) s = add(s, x[j].z, float4(q[j].z, q[j].w, 0, -q[j].y));
    for (int j = 0; j < n; ++j) s = add(s, x[j].w, float4(q[j].w, -q[j].z, q[j].y, 0));
    return s.hi + s.lo;
}

// What thread i keeps for the solves of a patch: the inverse of its conjugate
// pivot, and the row its solution belongs to, traced through the reverse
// pivot sequence once for all solves.
struct Row {
    Diagonal diagonal;
    int dst;
};

static inline Row pivot(const device float4 *lu, const device int *pivots, threadgroup int *swaps, int i)
{
    Row row = {{float4(0), 0}, i};
    if (i < n) {
        swaps[i] = pivots[i] - 1;
        row.diagonal.prepare(load(lu, i, i));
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
static inline float4 refined(const device float4 *q, const device float4 *lu, float4 rhs, Row row,
                             threadgroup float4 *solved, threadgroup float4 *x, int i)
{
    const float4 v = solve(lu, rhs, row.diagonal, solved, i);
    if (i < n) x[row.dst] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 correction = rhs;
    if (i < n) correction = residual(q, rhs, x, i);
    correction = solve(lu, correction, row.diagonal, solved, i);
    return v + correction;
}

// q(4,136,136,count) is Q packed by row as the factor is, sigma(136,count) the
// density and a(4,136,count) the fitted coefficients. lu, pivots and info are
// the outputs of factor on Q^H. A patch with a nonzero info leaves a untouched.
kernel void fit(const device float4 *q [[buffer(0)]], const device float *sigma [[buffer(1)]],
                const device float4 *lu [[buffer(2)]], const device int *pivots [[buffer(3)]],
                const device int *info [[buffer(4)]], device float4 *a [[buffer(5)]],
                uint patch [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]])
{
    if (info[patch] != 0) return;
    const int i = int(thread_id);
    q += patch * uint(n * n);
    lu += patch * uint(n * n);
    threadgroup float4 solved[n], x[n];
    threadgroup int swaps[n];
    const Row row = pivot(lu, pivots + patch * uint(n), swaps, i);
    float4 density = float4(0);
    if (i < n) density.x = sigma[patch * uint(n) + thread_id];
    const float4 v = refined(q, lu, density, row, solved, x, i);
    if (i < n) a[patch * uint(n) + uint(row.dst)] = v;
}

// The fit of a pure imaginary right-hand side with the same factor:
// vector(3,136,count) is [0; v] at each node, in the patch frame. The other
// arguments are fit's.
kernel void fit_vector(const device float4 *q [[buffer(0)]], const device float *vector [[buffer(1)]],
                       const device float4 *lu [[buffer(2)]], const device int *pivots [[buffer(3)]],
                       const device int *info [[buffer(4)]], device float4 *a [[buffer(5)]],
                       uint patch [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]])
{
    if (info[patch] != 0) return;
    const int i = int(thread_id);
    q += patch * uint(n * n);
    lu += patch * uint(n * n);
    threadgroup float4 solved[n], x[n];
    threadgroup int swaps[n];
    const Row row = pivot(lu, pivots + patch * uint(n), swaps, i);
    float4 rhs = float4(0);
    if (i < n) {
        const device float *v = vector + 3 * (patch * uint(n) + thread_id);
        rhs = float4(0, v[0], v[1], v[2]);
    }
    const float4 fitted = refined(q, lu, rhs, row, solved, x, i);
    if (i < n) a[patch * uint(n) + uint(row.dst)] = fitted;
}

// The fits of the SLP and of SLPn, its target gradient, with the one factor:
// d fits [0, sigma R n] and, for the SLP, g fits -fm d, the D part of Green's
// identity. normal(3,136,count) holds the global unit normals; frame(13,count),
// whose rotation is column-major and unscaled, and fm(136,136,count) come from
// the patch setup. The SLP's a(4,136,2,count) takes g first and d second;
// SLPn's a(4,136,count) is d.
template <bool slp>
static inline void fit_normal(const device float4 *q, const device float *sigma, const device float4 *lu,
                              const device int *pivots, device float4 *a, const device float *normal,
                              const device float *frame, const device float *fm, threadgroup float4 *solved,
                              threadgroup float4 *x, threadgroup int *swaps, uint patch, uint thread_id)
{
    const int i = int(thread_id);
    q += patch * uint(n * n);
    lu += patch * uint(n * n);
    a += (slp ? 2 : 1) * patch * uint(n);
    const Row row = pivot(lu, pivots + patch * uint(n), swaps, i);
    float4 rhs = float4(0);
    if (i < n) {
        const device float *u = normal + 3 * (patch * uint(n) + thread_id), *f = frame + 13 * patch;
        const float density = sigma[patch * uint(n) + thread_id];
        rhs = float4(0, density * ((f[0] * u[0] + f[3] * u[1]) + f[6] * u[2]),
                     density * ((f[1] * u[0] + f[4] * u[1]) + f[7] * u[2]),
                     density * ((f[2] * u[0] + f[5] * u[1]) + f[8] * u[2]));
    }
    const float4 d = refined(q, lu, rhs, row, solved, x, i);
    if (i < n) {
        x[row.dst] = d;
        a[slp ? n + row.dst : row.dst] = d;
    }
    if (!slp) return;
    fm += patch * uint(n * n);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < n) {
        Sum s = {float4(0), float4(0)};
        for (int j = 0; j < n; ++j) s = add(s, -fm[j * n + i], x[j]);
        rhs = s.hi + s.lo;
    }
    // The second solve overwrites x.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 g = refined(q, lu, rhs, row, solved, x, i);
    if (i < n) a[row.dst] = g;
}

// The other arguments are fit's.
kernel void fit_slp(const device float4 *q [[buffer(0)]], const device float *sigma [[buffer(1)]],
                    const device float4 *lu [[buffer(2)]], const device int *pivots [[buffer(3)]],
                    const device int *info [[buffer(4)]], device float4 *a [[buffer(5)]],
                    const device float *normal [[buffer(6)]], const device float *frame [[buffer(7)]],
                    const device float *fm [[buffer(8)]],
                    uint patch [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]])
{
    if (info[patch] != 0) return;
    threadgroup float4 solved[n], x[n];
    threadgroup int swaps[n];
    fit_normal<true>(q, sigma, lu, pivots, a, normal, frame, fm, solved, x, swaps, patch, thread_id);
}

kernel void fit_slpn(const device float4 *q [[buffer(0)]], const device float *sigma [[buffer(1)]],
                     const device float4 *lu [[buffer(2)]], const device int *pivots [[buffer(3)]],
                     const device int *info [[buffer(4)]], device float4 *a [[buffer(5)]],
                     const device float *normal [[buffer(6)]], const device float *frame [[buffer(7)]],
                     uint patch [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]])
{
    if (info[patch] != 0) return;
    threadgroup float4 solved[n], x[n];
    threadgroup int swaps[n];
    fit_normal<false>(q, sigma, lu, pivots, a, normal, frame, nullptr, solved, x, swaps, patch, thread_id);
}
