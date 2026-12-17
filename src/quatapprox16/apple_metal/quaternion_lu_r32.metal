// Partial-pivoting LU of Q^H in native FP32, after the float path of
// src/linux_cuda/quaternion_lu.cu (qa16_cuda_quaternion_factor_f32_rows).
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
