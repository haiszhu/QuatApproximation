// Partial-pivoting LU of Q^H in native FP32, after the float path of
// src/linux_cuda/lu_vr16.cu (qa16_cuda_quaternion_factor_f32_rows).
// One threadgroup owns one 136-node RRQ patch. A quaternion is one float4
// (real, i, j, k) and the matrix is packed by row: lu(4,136,136,count) in
// Fortran order is (component, column, row, patch).
//
// The host supplies THREADS (threads in a threadgroup, a multiple of 32),
// WIDTH (columns in a panel) and ROWS (row lanes of the trailing update).
#include <metal_stdlib>
using namespace metal;

// Metal's safe math mode still fuses a*b+c into one rounding. The FP32 fit is
// too ill-conditioned for that: the FP32 kernels round every product on its
// own, as the CPU does, and fuse only where they call fma.
#pragma METAL fp contract(off)

constant int n = 136;

static inline float4 load(const device float4 *a, int i, int j)
{
    return a[i * n + j];
}

static inline void store(device float4 *a, int i, int j, float4 q)
{
    a[i * n + j] = q;
}

static inline float4 conjugate(float4 q)
{
    return float4(q.x, -q.yzw);
}

// a*b for quaternions, each product rounded on its own.
static inline float4 product(float4 a, float4 b)
{
    return ((a.x * b + a.y * float4(-b.y, b.x, -b.w, b.z)) + a.z * float4(-b.z, b.w, b.x, -b.y)) +
           a.w * float4(-b.w, -b.z, b.y, b.x);
}

// c - a*b.
static inline float4 subtract_product(float4 c, float4 a, float4 b)
{
    c = fma(float4(-a.x), b, c);
    c = fma(float4(-a.y), float4(-b.y, b.x, -b.w, b.z), c);
    c = fma(float4(-a.z), float4(-b.z, b.w, b.x, -b.y), c);
    return fma(float4(-a.w), float4(-b.w, -b.z, b.y, b.x), c);
}

// A power of two that takes the largest part of a column to [1,2). Clamping
// the exponent keeps the scale normal at the finite extremes.
static inline float column_scale(float largest)
{
    return as_type<float>(max(1, 254 - (as_type<int>(largest) >> 23)) << 23);
}

// pivots(136,count) holds one-based row interchanges and info(count) is 0 or
// the first one-based zero pivot column. Unused pivots of a singular matrix
// are zero.
kernel void factor(device float4 *lu [[buffer(0)]], device int *pivots [[buffer(1)]],
                   device int *info [[buffer(2)]], uint patch [[threadgroup_position_in_grid]],
                   uint thread_id [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int t = int(thread_id), group = t / 32;
    lu += patch * uint(n * n);
    pivots += patch * uint(n);
    info += patch;
    threadgroup float4 panel[WIDTH][n];
    threadgroup float maxima[THREADS / 32], scores[THREADS / 32];
    threadgroup int rows[THREADS / 32], swaps[WIDTH], src[WIDTH], dst[WIDTH];

    for (int first = 0; first < n; first += WIDTH) {
        const int end = min(first + WIDTH, n), width = end - first;
        for (int e = t; e < (n - first) * width; e += THREADS)
            panel[e % width][first + e / width] = load(lu, first + e / width, first + e % width);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int h = 0; h < width; ++h) {
            const int k = first + h;
            // A common column scale keeps the order of the moduli at extreme
            // magnitudes. Idle threads still take part in both reductions.
            float largest = 0;
            for (int i = k + t; i < n; i += THREADS) {
                const float4 a = fabs(panel[h][i]);
                largest = max(largest, max(max(a.x, a.y), max(a.z, a.w)));
            }
            largest = simd_max(largest);
            if (lane == 0) maxima[group] = largest;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            largest = 0;
            for (int g = 0; g < THREADS / 32; ++g) largest = max(largest, maxima[g]);
            if (largest == 0) {
                if (t == 0) *info = k + 1;
                for (int i = k + t; i < n; i += THREADS) pivots[i] = 0;
                return;
            }
            const float scale = column_scale(largest);

            // The first row of the largest squared modulus.
            float score = -1;
            int row = n;
            for (int i = k + t; i < n; i += THREADS) {
                const float4 v = panel[h][i] * scale;
                const float s = dot(v, v);
                if (s > score) {
                    score = s;
                    row = i;
                }
            }
            const float top = simd_max(score);
            row = simd_min(score == top ? row : n);
            if (lane == 0) {
                scores[group] = top;
                rows[group] = row;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float best = -1;
            int pivot = n;
            for (int g = 0; g < THREADS / 32; ++g)
                if (scores[g] > best || (scores[g] == best && rows[g] < pivot)) {
                    best = scores[g];
                    pivot = rows[g];
                }
            if (t == 0) {
                swaps[h] = pivot;
                pivots[k] = pivot + 1;
            }
            if (t < width) {
                const float4 q = panel[t][k];
                panel[t][k] = panel[t][pivot];
                panel[t][pivot] = q;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Quaternion right division: the inverse multiplies on the right.
            const float4 p = panel[h][k] * scale, reciprocal = conjugate(p) * (1.0f / dot(p, p));
            for (int i = k + 1 + t; i < n; i += THREADS) {
                const float4 l = product(panel[h][i] * scale, reciprocal);
                panel[h][i] = l;
                for (int j = h + 1; j < width; ++j) panel[j][i] = subtract_product(panel[j][i], l, panel[j][k]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Compose the swaps in both directions: src is the row that ends in a
        // panel row, dst the row a panel row's old contents end in.
        if (t < width) {
            int from = first + t, to = first + t;
            for (int h = 0; h < width; ++h) {
                const int b = width - 1 - h;
                from = from == first + b ? swaps[b] : (from == swaps[b] ? first + b : from);
                to = to == first + h ? swaps[h] : (to == swaps[h] ? first + h : to);
            }
            src[t] = from;
            dst[t] = to;
        }
        for (int e = t; e < (n - first) * width; e += THREADS)
            store(lu, first + e / width, first + e % width, panel[e % width][first + e / width]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each outside row either stays put or ends up in the panel. Gather
        // all upper rows first. Apply the same permutation to earlier L.
        for (int j = t; j < n; j += THREADS) {
            if (first <= j && j < end) continue;
            float4 upper[WIDTH];
            for (int h = 0; h < width; ++h) upper[h] = load(lu, src[h], j);
            for (int h = 0; h < width; ++h)
                if (dst[h] >= end) store(lu, dst[h], j, load(lu, first + h, j));
            // Only trailing columns solve L11 * U12 = A12.
            for (int h = 0; h < width; ++h) {
                float4 u = upper[h];
                if (j >= end) {
                    for (int r = 0; r < h; ++r) u = subtract_product(u, panel[r][first + h], upper[r]);
                    upper[h] = u;
                }
                store(lu, first + h, j, u);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);

        // A22 -= L21 * U12. A thread keeps one column of U12 across its rows.
        for (int j = end + t / ROWS; j < n; j += THREADS / ROWS) {
            float4 upper[WIDTH];
            for (int h = 0; h < width; ++h) upper[h] = load(lu, first + h, j);
            for (int i = end + t % ROWS; i < n; i += ROWS) {
                float4 c = load(lu, i, j);
                for (int h = 0; h < width; ++h) c = subtract_product(c, panel[h][i], upper[h]);
                store(lu, i, j, c);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
    if (t == 0) *info = 0;
}
// Scalar DLP and SLP fits in native FP32 with one step of compensated iterative
// refinement, after the float path of src/linux_cuda/fit_vr16.cu
// (qa16_cuda_lap3ddlp_fit_r32, qa16_cuda_lap3dslp_fit_r32). One threadgroup owns one patch and thread i
// its row i. Compiled after fit_vr16_fp32.metal, whose quaternion products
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
