// Partial-pivoting LU of Q^H in float pairs. One threadgroup owns one 136-node
// RRQ patch, as one block does in src/linux_cuda/lu_vr16.cu.
//
// Metal has no double. A value is two floats, high then low, about 48 bits;
// a quaternion is two float4, the four high parts (real, i, j, k) then the
// four low parts. The matrix is packed by row: lu(8,136,136,count) in Fortran
// order is (part, column, row, patch). Compile in the safe math mode: the
// error terms below vanish if the compiler reassociates them.
//
// The host supplies THREADS (threads in a threadgroup, a multiple of 32),
// WIDTH (columns in a panel) and ROWS (row lanes of the trailing update).
#include <metal_stdlib>
using namespace metal;

constant int n = 136;

struct Quaternion {
    float4 h, l;
};

static inline Quaternion load(const device float4 *a, int i, int j)
{
    a += 2 * (i * n + j);
    return Quaternion{a[0], a[1]};
}

static inline void store(device float4 *a, int i, int j, Quaternion q)
{
    a += 2 * (i * n + j);
    a[0] = q.h;
    a[1] = q.l;
}

static inline Quaternion norm(Quaternion s)
{
    const float4 t = s.h + s.l;
    return Quaternion{t, s.l - (t - s.h)};
}

static inline Quaternion negative(Quaternion q)
{
    return Quaternion{-q.h, -q.l};
}

// s + a*b for one pair a and four pairs b: the exact product of the high
// parts, an exact sum with the running high part, and every error in the low.
static inline Quaternion accumulate(Quaternion s, float ah, float al, float4 bh, float4 bl)
{
    const float4 p = ah * bh;
    const float4 low = fma(float4(ah), bh, -p) + fma(float4(ah), bl, al * bh);
    const float4 t = s.h + p, v = t - s.h;
    return Quaternion{t, s.l + (((s.h - (t - v)) + (p - v)) + low)};
}

// s + a*b for quaternions; the low part is left unnormalised.
static inline Quaternion add_product(Quaternion s, Quaternion a, Quaternion b)
{
    s = accumulate(s, a.h.x, a.l.x, b.h, b.l);
    s = accumulate(s, a.h.y, a.l.y, float4(-b.h.y, b.h.x, -b.h.w, b.h.z), float4(-b.l.y, b.l.x, -b.l.w, b.l.z));
    s = accumulate(s, a.h.z, a.l.z, float4(-b.h.z, b.h.w, b.h.x, -b.h.y), float4(-b.l.z, b.l.w, b.l.x, -b.l.y));
    return accumulate(s, a.h.w, a.l.w, float4(-b.h.w, -b.h.z, b.h.y, b.h.x), float4(-b.l.w, -b.l.z, b.l.y, b.l.x));
}

// A power of two that takes the largest part of a column to [1,2). Clamping
// the exponent keeps the scale normal at the finite extremes.
static inline float column_scale(float largest)
{
    return as_type<float>(max(1, 254 - (as_type<int>(largest) >> 23)) << 23);
}

static inline Quaternion scaled(Quaternion q, float s)
{
    return Quaternion{q.h * s, q.l * s};
}

// conj(p)/|p|^2. The reciprocal of the squared modulus is one float division
// and its second-order correction.
static inline Quaternion inverse(Quaternion p)
{
    const float4 q = p.h * p.h, e = fma(p.h, p.h, -q) + 2.0f * p.h * p.l;
    float h = q.x, l = (e.x + e.y) + (e.z + e.w);
    for (int c = 1; c < 4; ++c) {
        const float t = h + q[c], v = t - h;
        l += (h - (t - v)) + (q[c] - v);
        h = t;
    }
    const float r = 1.0f / h, one = h * r;
    const float error = ((1.0f - one) - fma(h, r, -one)) - l * r;
    const float rl = r * (error + error * error);
    const float4 ch = float4(p.h.x, -p.h.yzw), cl = float4(p.l.x, -p.l.yzw);
    const float4 product = ch * r;
    return norm(Quaternion{product, fma(ch, float4(r), -product) + fma(ch, float4(rl), cl * r)});
}

// pivots(136,count) holds one-based row interchanges and info(count) is 0 or
// the first one-based zero pivot column, as qa16_cuda_quaternion_factor gives
// them. Unused pivots of a singular matrix are zero.
kernel void factor(device float4 *lu [[buffer(0)]], device int *pivots [[buffer(1)]],
                   device int *info [[buffer(2)]], uint patch [[threadgroup_position_in_grid]],
                   uint thread_id [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const int t = int(thread_id), group = t / 32;
    lu += patch * uint(2 * n * n);
    pivots += patch * uint(n);
    info += patch;
    threadgroup Quaternion panel[WIDTH][n];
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
                const float4 a = fabs(panel[h][i].h);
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
                const float4 v = panel[h][i].h * scale;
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
                const Quaternion q = panel[t][k];
                panel[t][k] = panel[t][pivot];
                panel[t][pivot] = q;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Quaternion right division: the inverse multiplies on the right.
            const Quaternion reciprocal = inverse(scaled(panel[h][k], scale));
            for (int i = k + 1 + t; i < n; i += THREADS) {
                const Quaternion l = norm(add_product(Quaternion{float4(0), float4(0)},
                                                      scaled(panel[h][i], scale), reciprocal));
                panel[h][i] = l;
                for (int j = h + 1; j < width; ++j)
                    panel[j][i] = norm(add_product(panel[j][i], l, negative(panel[j][k])));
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
            Quaternion upper[WIDTH];
            for (int h = 0; h < width; ++h) upper[h] = load(lu, src[h], j);
            for (int h = 0; h < width; ++h)
                if (dst[h] >= end) store(lu, dst[h], j, load(lu, first + h, j));
            // Only trailing columns solve L11 * U12 = A12.
            for (int h = 0; h < width; ++h) {
                Quaternion u = upper[h];
                if (j >= end) {
                    for (int r = 0; r < h; ++r) u = add_product(u, panel[r][first + h], negative(upper[r]));
                    u = norm(u);
                    upper[h] = u;
                }
                store(lu, first + h, j, u);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);

        // A22 -= L21 * U12. A thread keeps one column of U12 across its rows.
        for (int j = end + t / ROWS; j < n; j += THREADS / ROWS) {
            Quaternion upper[WIDTH];
            for (int h = 0; h < width; ++h) upper[h] = negative(load(lu, first + h, j));
            for (int i = end + t % ROWS; i < n; i += ROWS) {
                Quaternion c = load(lu, i, j);
                for (int h = 0; h < width; ++h) c = add_product(c, panel[h][i], upper[h]);
                store(lu, i, j, norm(c));
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
    if (t == 0) *info = 0;
}
// Scalar DLP and SLP fits in float pairs with one step of compensated
// iterative refinement, after src/linux_cuda/fit_vr16.cu. One
// threadgroup owns one patch and thread i its row i. Compiled after
// fit_vr16.metal, whose quaternions and products it uses.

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
