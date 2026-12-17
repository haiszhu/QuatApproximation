// Partial-pivoting LU of Q^H in float pairs. One threadgroup owns one 136-node
// RRQ patch, as one block does in src/linux_cuda/quaternion_lu.cu.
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
