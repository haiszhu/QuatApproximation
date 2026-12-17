// Scalar Laplace DLP precomputation in native FP32, one source patch per
// threadgroup, after the float path of
// src/linux_cuda/quaternion_patch_precompute.cu
// (qa16_cuda_lap3ddlp_precompute_r32, qa16_cuda_local_targets_r32). See
// qa16_build_closepanel_precomp_r64 for the coordinate convention.
// Compiled after quaternion_density_fit_r32.metal.

constant int degree = 16, edge_start = 160;  // Edge nodes start at this thread.

static inline float3 load3(const device float *p)
{
    return float3(p[0], p[1], p[2]);
}

static inline void store3(device float *p, float3 v)
{
    p[0] = v.x;
    p[1] = v.y;
    p[2] = v.z;
}

static inline bool valid(float3 v)
{
    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);
}

static inline float inner(float3 a, float3 b)
{
    return (a.x * b.x + a.y * b.y) + a.z * b.z;
}

// Both products of a component round the same way, so that two identical
// edge vectors give a zero normal.
static inline float3 outer(float3 a, float3 b)
{
    return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

// local = scale * R * (x - origin), with the rows a, b, c of R.
struct Frame {
    float3 a, b, c, origin;
    float scale;
};

static inline float3 rotate(Frame f, float3 d)
{
    return f.scale * float3(inner(f.a, d), inner(f.b, d), inner(f.c, d));
}

static inline int index_of(int l, int p)
{
    return l * (l + 1) / 2 + p;
}

// Positive-order solid harmonics of one VR node and their imaginary
// gradients, by the recurrence of the CPU's solid_harmonics. The harmonic
// axes are (y,z,x). Only diagonal modes need complex arithmetic on the
// surface; all off-diagonal factors are real and MD uses Im(dY). The node
// writes its row of Q=(0,X,Y,Z), its column of Q^H=-Q^T and, for SLP, its row
// of fm, the harmonics themselves.
static inline void surface(int row, float3 x, const device float4 *tab, device float4 *q, device float4 *lu,
                           bool slp, device float *fm)
{
    float yr = 1, yi = 0, dr = 0, di = 0;
    const float r2 = (x.y * x.y + x.z * x.z) + x.x * x.x;
    for (int p = 1; p <= degree; ++p) {
        const float k = tab[index_of(p, p)].x;
        // The diagonal is analytic in y+i*z, so Im(d/dz)=Re(d/dy).
        const float nr = -k * ((x.y * dr - x.z * di) + yr), ni = -k * ((x.y * di + x.z * dr) + yi);
        dr = nr;
        di = ni;
        const float a = -k * x.y, b = -k * x.z, zr = a * yr - b * yi, zi = a * yi + b * yr;
        yr = zr;
        yi = zi;
        float last = 0, value = yi;
        float3 last_g = float3(0), g = float3(0, di, dr);
        for (int l = p; l <= degree; ++l) {
            const int m = l * (l - 1) / 2 + p - 1;
            q[row * n + m] = float4(0, g);
            lu[m * n + row] = float4(0, -g);
            if (slp) fm[m * n + row] = value;
            if (l == degree) break;
            const float4 t = tab[index_of(l + 1, p)];
            const float next = (t.x * x.x) * value - (t.z * r2) * last;
            const float3 next_g = t.x * (x.x * g + float3(value, 0, 0)) - t.z * (r2 * last_g + (2.0f * last) * x);
            last = value;
            last_g = g;
            value = next;
            g = next_g;
        }
    }
}

// The fused edge evaluator applies the gradient transform to coefficients.
// Emit the underlying harmonics of degrees 1 to limit-1 directly, 15 for DLP
// and 16 for SLP, in negative order, with the real order-zero term followed
// by real/imaginary pairs.
static inline void edge_modes(int rows, int limit, int i, float3 x, const device float4 *tab, device float *h)
{
    const float r2 = (x.y * x.y + x.z * x.z) + x.x * x.x;
    float dr = 1, di = 0;
    for (int p = 0; p < limit; ++p) {
        if (p) {
            const float k = tab[index_of(p, p)].x, a = -k * x.y, b = -k * x.z;
            const float zr = a * dr - b * di, zi = a * di + b * dr;
            dr = zr;
            di = zi;
        }
        float lr = 0, li = 0, cr = dr, ci = di;
        for (int l = p; l < limit; ++l) {
            if (l) {
                const int col = l * l - 1 + (p ? 2 * p - 1 : 0);
                h[rows * col + i] = cr;
                if (p) h[rows * (col + 1) + i] = -ci;
            }
            if (l == limit - 1) break;
            const float4 t = tab[index_of(l + 1, p)];
            const float a = t.x * x.x, b = t.z * r2, nr = a * cr - b * lr, ni = a * ci - b * li;
            lr = cr;
            li = ci;
            cr = nr;
            ci = ni;
        }
    }
    if (limit == degree) h[255 * rows + i] = 0;
}

// True in every thread if any thread of the threadgroup passes true.
static inline bool any_thread(bool flag, threadgroup uint *flags, int group, uint lane)
{
    const uint part = simd_or(uint(flag));
    if (lane == 0) flags[group] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint all = 0;
    for (int g = 0; g < PREPARE_THREADS / 32; ++g) all |= flags[g];
    return all != 0;
}

struct Setup {
    int rows, slp;
};

// Per patch, with rows = 3 times the edge order: sx(3,136), sw(136),
// vertices(3,3), edge and deriv(3,rows) in, all in one frame; frame(13) (R
// column-major, c, alpha), q and lu(4,136,136) (Q and the unfactored Q^H,
// packed by row), local_edge and local_deriv(3,rows) and harmonics(rows,256)
// out. info is 0, or 1 for invalid geometry, which leaves the patch's other
// outputs unchanged. factors(4,153) holds the two recurrence factors of each
// (degree, order) in its first and third entries. With call.slp the
// harmonics run through degree 16, (rows,288), and fm(136,136) takes the
// harmonics at the VR nodes; without it fm is left alone.
kernel void prepare(const device float *sx [[buffer(0)]], const device float *sw [[buffer(1)]],
                    const device float *vertices [[buffer(2)]], const device float *edge [[buffer(3)]],
                    const device float *deriv [[buffer(4)]], device float *frames [[buffer(5)]],
                    device float4 *q [[buffer(6)]], device float4 *lu [[buffer(7)]],
                    device float *local_edge [[buffer(8)]], device float *local_deriv [[buffer(9)]],
                    device float *h [[buffer(10)]], device int *info [[buffer(11)]],
                    const device float4 *factors [[buffer(12)]], constant Setup &call [[buffer(13)]],
                    device float *fm [[buffer(14)]],
                    uint patch [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]])
{
    const int i = int(thread_id), j = i - edge_start, group = i / 32, rows = call.rows;
    threadgroup Frame frame;
    threadgroup float depth[n];
    threadgroup uint flags[PREPARE_THREADS / 32];
    bool bad = false;
    if (i == 0) {
        // The shifted corner centroid, oriented normal and scale
        // 1.25/sqrt(2 sum(sw)) of the CPU implementation.
        const device float *v = vertices + 9 * patch;
        const float3 v0 = load3(v), v1 = load3(v + 3), v2 = load3(v + 6);
        Frame f;
        f.origin = ((v0 + v1) + v2) / 3.0f;
        const float3 dir = v0 - f.origin, normal = outer(v1 - v0, v2 - v0);
        const float length = sqrt(inner(dir, dir)), area2 = sqrt(inner(normal, normal));
        // The CPU's summation order, for the scale of this sensitive fit.
        float area = 0;
        for (int k = 0; k < n; ++k) area += sw[patch * uint(n) + uint(k)];
        bad = !(length > 0 && area2 > 0 && area > 0 && isfinite(length) && isfinite(area2) && isfinite(area));
        if (!bad) {
            f.a = dir / length;
            f.c = normal / area2;
            f.b = outer(f.c, f.a);
            f.scale = 1.25f / sqrt(2.0f * area);
            bad = !(isfinite(f.scale) && f.scale > 0);
            frame = f;
        }
    }
    float3 x = float3(0), d = float3(0);
    if (i < n) x = load3(sx + 3 * (patch * uint(n) + thread_id));
    if (j >= 0 && j < rows) {
        x = load3(edge + 3 * (patch * uint(rows) + uint(j)));
        d = load3(deriv + 3 * (patch * uint(rows) + uint(j)));
    }
    if (any_thread(bad || !valid(x) || !valid(d), flags, group, lane)) {
        if (i == 0) info[patch] = 1;
        return;
    }
    if (i < n) depth[i] = inner(frame.c, x - frame.origin);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i == 0) {
        // Lower the origin until every node lies above the local xy-plane.
        float low = 0;
        for (int k = 0; k < n; ++k) low = min(low, depth[k]);
        frame.origin = frame.origin - (1.25f * (-low)) * frame.c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const Frame f = frame;
    float3 point = float3(0), tangent = float3(0);
    if (i < n || (j >= 0 && j < rows)) point = rotate(f, x - f.origin);
    if (j >= 0 && j < rows) tangent = rotate(f, d);
    if (any_thread(!valid(point) || !valid(tangent), flags, group, lane)) {
        if (i == 0) info[patch] = 1;
        return;
    }
    if (i == 0) {
        device float *out = frames + 13 * patch;
        store3(out, float3(f.a.x, f.b.x, f.c.x));
        store3(out + 3, float3(f.a.y, f.b.y, f.c.y));
        store3(out + 6, float3(f.a.z, f.b.z, f.c.z));
        store3(out + 9, f.origin);
        out[12] = f.scale;
        info[patch] = 0;
    }
    if (i < n)
        surface(i, point, factors, q + patch * uint(n * n), lu + patch * uint(n * n), call.slp != 0,
                fm + patch * uint(n * n));
    if (j >= 0 && j < rows) {
        store3(local_edge + 3 * (patch * uint(rows) + uint(j)), point);
        store3(local_deriv + 3 * (patch * uint(rows) + uint(j)), tangent);
        edge_modes(rows, degree + call.slp, j, point, factors, h + patch * uint((call.slp ? 288 : 256) * rows));
    }
}

// Map global targets into patch frames: local = alpha * R * (tx - c).
// offsets(count+1) are zero-based prefix sums; tx and local_tx are
// (3,offsets[count]). Patches with empty ranges need no frame.
kernel void local_targets(const device int *offsets [[buffer(0)]], const device float *frames [[buffer(1)]],
                          const device float *tx [[buffer(2)]], device float *out [[buffer(3)]],
                          uint patch [[threadgroup_position_in_grid]],
                          uint thread_id [[thread_index_in_threadgroup]])
{
    const device float *f = frames + 13 * patch;
    for (int j = offsets[patch] + int(thread_id); j < offsets[patch + 1]; j += TARGET_THREADS) {
        const float3 x = load3(tx + 3 * j) - load3(f + 9);
        store3(out + 3 * j, f[12] * ((x.x * load3(f) + x.y * load3(f + 3)) + x.z * load3(f + 6)));
    }
}

// A function of a point of the patch frame with its gradient there.
struct Jet {
    float v;
    float3 g;
};

static inline Jet operator+(Jet a, Jet b)
{
    return Jet{a.v + b.v, a.g + b.g};
}

static inline Jet operator-(Jet a)
{
    return Jet{-a.v, -a.g};
}

static inline Jet operator-(Jet a, Jet b)
{
    return Jet{a.v - b.v, a.g - b.g};
}

static inline Jet operator*(Jet a, Jet b)
{
    return Jet{a.v * b.v, a.v * b.g + b.v * a.g};
}

static inline Jet operator*(float k, Jet a)
{
    return Jet{k * a.v, k * a.g};
}

// surface's recurrence at the point (x,y,z), contracted with the vector parts
// a of a fit's coefficients as it goes: minus the sum over the modes of
// a . (X,Y,Z), the scalar the fit takes there. S is a float, or a Jet for the
// gradient too, after surface_modes of
// src/linux_cuda/quaternion_patch_precompute.cu; one and none are S's 1 and 0.
template <typename S>
static inline S surface_modes(S x, S y, S z, S one, S none, const device float4 *tab, const threadgroup float3 *a)
{
    S yr = one, yi = none, dr = none, di = none, total = none;
    const S r2 = (y * y + z * z) + x * x;
    for (int p = 1; p <= degree; ++p) {
        const float k = tab[index_of(p, p)].x;
        const S nr = -(k * ((y * dr - z * di) + yr)), ni = -(k * ((y * di + z * dr) + yi));
        dr = nr;
        di = ni;
        const S u = -(k * y), v = -(k * z), zr = u * yr - v * yi, zi = u * yi + v * yr;
        yr = zr;
        yi = zi;
        S last = none, value = yi, lx = none, ly = none, lz = none, gx = none, gy = di, gz = dr;
        for (int l = p; l <= degree; ++l) {
            const float3 c = a[l * (l - 1) / 2 + p - 1];
            total = total - ((c.x * gx + c.y * gy) + c.z * gz);
            if (l == degree) break;
            const float4 t = tab[index_of(l + 1, p)];
            const S twice = 2.0f * last;
            const S next = (t.x * x) * value - (t.z * r2) * last;
            const S nx = t.x * (x * gx + value) - t.z * (r2 * lx + twice * x);
            const S ny = t.x * (x * gy) - t.z * (r2 * ly + twice * y);
            const S nz = t.x * (x * gz) - t.z * (r2 * lz + twice * z);
            last = value;
            lx = gx;
            ly = gy;
            lz = gz;
            value = next;
            gx = nx;
            gy = ny;
            gz = nz;
        }
    }
    return total;
}

// The density a scalar DLP fit a(4,136,count) stands for, off its nodes: its
// tangential gradient at the VR nodes, gradient(3,136,count) in the caller's
// axes, and its values at boundary(3,5*order,3,count), the first five GL
// panels of each edge, values(5*order,3,count). frames, sx and the global
// unit normals normal(3,136,count) are the setup's, and boundary is in sx's
// frame.
kernel void fit_trace(const device float *frames [[buffer(0)]], const device float *sx [[buffer(1)]],
                      const device float *normal [[buffer(2)]], const device float *boundary [[buffer(3)]],
                      const device float4 *fit [[buffer(4)]], device float *gradient [[buffer(5)]],
                      device float *values [[buffer(6)]], const device float4 *factors [[buffer(7)]],
                      constant int &order [[buffer(8)]],
                      uint patch [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]])
{
    const int i = int(thread_id);
    threadgroup float3 coefficient[n];
    if (i < n) coefficient[i] = fit[patch * uint(n) + thread_id].yzw;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device float *f = frames + 13 * patch;
    const float3 e0 = load3(f), e1 = load3(f + 3), e2 = load3(f + 6), origin = load3(f + 9);
    const float scale = f[12];
    if (i < n) {
        const float3 d = load3(sx + 3 * (patch * uint(n) + thread_id)) - origin;
        const float3 x = scale * ((d.x * e0 + d.y * e1) + d.z * e2);
        const Jet g = surface_modes(Jet{x.x, float3(1, 0, 0)}, Jet{x.y, float3(0, 1, 0)}, Jet{x.z, float3(0, 0, 1)},
                                    Jet{1, float3(0)}, Jet{0, float3(0)}, factors, coefficient);
        const float3 h = scale * float3(inner(e0, g.g), inner(e1, g.g), inner(e2, g.g));
        const float3 u = load3(normal + 3 * (patch * uint(n) + thread_id));
        store3(gradient + 3 * (patch * uint(n) + thread_id), h - inner(u, h) * u);
    }
    for (int k = i; k < 15 * order; k += PREPARE_THREADS) {
        const float3 d = load3(boundary + 3 * (patch * uint(15 * order) + uint(k))) - origin;
        const float3 x = scale * ((d.x * e0 + d.y * e1) + d.z * e2);
        values[patch * uint(15 * order) + uint(k)] = surface_modes(x.x, x.y, x.z, 1.0f, 0.0f, factors, coefficient);
    }
}
