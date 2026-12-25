// Scalar Laplace DLP precomputation in native FP32, one source patch per
// threadgroup, after the float path of
// src/linux_cuda/setup_vr16.cu
// (qa16_cuda_lap3ddlp_precompute_r32, qa16_cuda_local_targets_r32). See
// qa16_build_closepanel_precomp_r64 for the coordinate convention.
// Compiled after fit_vr16_fp32.metal.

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
// src/linux_cuda/setup_vr16.cu; one and none are S's 1 and 0.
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
// Scalar Laplace DLP, SLP, SLPn and DLPn translation and edge integrands in
// native FP32, one source patch per threadgroup, after the float path of
// src/linux_cuda/edges_vr16_forward.cuh (qa16_cuda_lap3ddlp_fused_r32,
// qa16_cuda_lap3dslp_fused_r32, qa16_cuda_lap3dslpn_fused_r32,
// qa16_cuda_lap3ddlpn_fused_r32). The host composes translate_batched's linear
// map with the sparse edge derivative of contract_harmonic_field, once,
// independently of geometry and density. Compiled after
// edges_vr16_fp32.metal.

// DLP: four degree-one values and three 255-term field vectors per target, in
// groups of 32 rows that share the number of displacement harmonics.
constant int fields = 4 + 3 * 255, groups = (fields + 31) / 32, modes = 256;

// SLP evaluates two fields of a patch in turn, from the two fits of Green's
// identity. The first, grad(g) - phi(d), also takes the values through degree
// 16: 288 field vectors from 289 displacement harmonics, in rows padded to
// whole groups. The second, grad(d), has the DLP's layout and starts at the
// next group.
constant int slp_modes = 288, slp_grad = (4 + 3 * slp_modes + 31) / 32 * 32;

// SLPn, the SLP's target gradient, takes the fit d alone and returns its
// fields uncontracted: the DLP's four degree-one values, then four fields per
// mode, the three of the translated fit and the x field of i times it. As in
// edge_integrand_packed0123 they give every component and the swap remainder.
constant int slpn_fields = 4 + 4 * 255;

struct Group {
    int offset, count;
};

// The tables are those of the float-pair kernel: scale is h, and input counts
// the floats of a fit that keeps eight per quaternion.
struct Weight {
    int input;
    float h, l;
};

// Lane p generates the degrees n = p..top of one displacement. Positive orders
// are packed as (real,imag) after the real order-zero term of each degree.
// Mode k goes to h[TILE*k]: the targets of a pass lie side by side. weighted
// multiplies degree n by n + 1, for DLPn's second pass.
static inline void displacement(float3 t, const device float4 *rec, int p, int top, bool weighted,
                                threadgroup float *h)
{
    // The negative displacement in harmonic-axis order is (-y,-z,-x). The
    // minus sign of the diagonal recurrence cancels the first two.
    float x = t.y, y = t.z, a = 1, b = 0;
    const float z = -t.x, r2 = (x * x + y * y) + z * z;
    for (int bit = 1; bit <= top; bit *= 2) {
        if (p & bit) {
            const float c = a * x - b * y, d = a * y + b * x;
            a = c;
            b = d;
        }
        const float u = x * x - y * y;
        y = 2.0f * (x * y);
        x = u;
    }
    const float first = rec[p * (p + 1) / 2 + p].x;
    a = first * a;
    b = first * b;
    float last_r = 0, last_i = 0;
    for (int n = p; n <= top; ++n) {
        const int k = n * n + 2 * p;
        h[TILE * (k - (p != 0))] = weighted ? float(n + 1) * a : a;
        if (p) h[TILE * k] = weighted ? float(n + 1) * b : b;
        if (n == top) break;
        const float4 f = rec[(n + 1) * (n + 2) / 2 + p];
        const float u = f.x * z, v = f.z * r2, c = u * a - v * last_r, d = u * b - v * last_i;
        last_r = a;
        last_i = b;
        a = c;
        b = d;
    }
}

struct Fused {
    int first, rows, stride, field;
};

// Once per patch: contract its fit with the composed translation, entry k of
// w summing the weights of ranges[k] to ranges[k+1], and pack its edge
// harmonics four modes to a vector, as pack_nodes packs them.
static inline void contract(const device int *ranges, const device Weight *weights, const device float *a,
                            device float *w, int stride, const device float *h, device packed_float4 *packed,
                            int rows, int columns, int i)
{
    for (int k = i; k < stride; k += FUSED_THREADS) {
        float sum = 0;
        for (int j = ranges[k]; j < ranges[k + 1]; ++j) {
            const Weight t = weights[j];
            sum = fma(t.h, a[4 * (t.input >> 3) + (t.input & 3)], sum);
        }
        w[k] = sum;
    }
    for (int e = i; e < rows * (columns / 4); e += FUSED_THREADS) {
        const device float *c = h + 4 * (e / rows) * rows + e % rows;
        packed[e] = float4(c[0], c[rows], c[2 * rows], c[3 * rows]);
    }
    threadgroup_barrier(mem_flags::mem_device);
}

// DLPn's edge gradients of a patch, once, packed four modes to a vector as
// pack_gradient packs them: component c of grad(Y_l)/(l-1) for edge harmonic e
// of degree l >= 2, at each node, is at most two of the patch's harmonics of
// degree l-1. terms(2,3,255) are the host's; G is (4,rows,3,64).
static inline void gradients(const device Weight *terms, const device float *h, device packed_float4 *G, int rows,
                             int i)
{
    for (int k = i; k < (modes / 4) * rows; k += FUSED_THREADS) {
        const int group = k / rows, node = k % rows;
        for (int c = 0; c < 3; ++c) {
            float4 g = float4(0);
            for (int q = 0; q < 4 && 4 * group + q < modes - 1; ++q) {
                const device Weight *t = terms + 2 * (3 * (4 * group + q) + c);
                g[q] = fma(t[1].h, h[rows * t[1].input + node], t[0].h * h[rows * t[0].input + node]);
            }
            G[(3 * group + c) * rows + node] = g;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
}

// One field of a patch at its targets start..end-1: 0 is the DLP's, 1 and 2
// the SLP's first and second, 3 SLPn's, 4 and 5 DLPn's two passes. w is the patch's contracted fit, B
// the rows of a pass, packed the patch's edge harmonics and H the
// displacement harmonics of a pass. The first SLP field leaves the tangent
// numerator in g1 and the second completes it; f0, with keep, is the field on
// 1/R^3 of the DLP and of the first SLP field. SLPn takes no edge geometry: g1 is its fields(4,rows,pairs) and gas its
// linear(4,pairs).
// DLPn's first pass leaves the field in g1(3,rows,pairs) and the four
// degree-one values in gas(4,0:3,pairs). Its second, with the displacement
// harmonics weighted, has the DLP's rows b' again: g3(3,rows,pairs) is the sum
// over the edge harmonics of (b.b'_e) G_e, b the DLP's vector of the node and
// G the patch's gradients, and the rest of gas is linear_gradient's. On an edge
// with a slot b is that slot's row of cubic(3,order,slots).
// The inner loops read four floats at a time, as the CUDA float path does:
// the translation four targets of a mode, the projection four modes of a
// node and of a target's rows. Each sum keeps its order.
template <int field>
static inline void project_targets(const device Group *table, const device float4 *rec, const device float *w,
                                   device float *B, const device packed_float4 *packed,
                                   const device packed_float4 *G, const device float *tx,
                                   const device float *pos, const device float *tangent, device float *g1,
                                   device float *g3, device float *gas, device float *f0, bool keep, int rows,
                                   int start, int end, threadgroup float *H, int i,
                                   const device int *slot = nullptr, const device float *cubic = nullptr)
{
    const bool primary = field == 1;
    // The degrees and the lanes of a displacement, the rows of the
    // translation and the edge harmonics projected, a multiple of four.
    const int top = primary ? 16 : 15, lanes = top + 1, order = rows / 3;
    const int width = primary ? slp_grad : field == 3 ? slpn_fields : groups * 32;
    const int columns = primary ? slp_modes : modes;
    if (field == 2) table += slp_grad / 32;
    const threadgroup packed_float4 *side = (const threadgroup packed_float4 *)H;
    for (int j = start; j < end; j += TILE) {
        // One thread per target and order generates its displacement
        // harmonics. Duplicate a valid displacement for the tail.
        for (int e = i; e < lanes * TILE; e += FUSED_THREADS) {
            const int t = j + e / lanes;
            displacement(load3(tx + 3 * (t < end ? t : j)), rec, e % lanes, top, field == 5, H + e / lanes);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // One thread per row of the translation, for all targets of the pass.
        for (int r = i; r < width; r += FUSED_THREADS) {
            const Group range = table[r / 32];
            const device float *v = w + range.offset + r % 32;
            float4 sum[TILE / 4];
            for (int q = 0; q < TILE / 4; ++q) sum[q] = float4(0);
            for (int k = 0; k < range.count; ++k) {
                const float4 f = float4(v[32 * k]);
                for (int q = 0; q < TILE / 4; ++q) sum[q] = fma(float4(side[k * (TILE / 4) + q]), f, sum[q]);
            }
            for (int s = 0; s < TILE; ++s) B[s * width + r] = sum[s / 4][s % 4];
        }
        threadgroup_barrier(mem_flags::mem_device);
        // One thread per target and node of an edge projects the field at
        // that node of the three edges, high degree first as the CPU does.
        // The DLP layout has no mode 255.
        for (int e = i; e < TILE * order; e += FUSED_THREADS) {
            const int s = e / order, lane = e % order, t = j + s;
            if (t >= end) break;
            const device float *b = B + s * width;
            const device packed_float4 *v = (const device packed_float4 *)(b + 4);
            if (field == 5) {
                // The DLP's vector b of the lane's three nodes.
                const float3 target = load3(tx + 3 * t);
                float3 g[3], f[3] = {float3(0), float3(0), float3(0)};
                for (int m = 0; m < 3; ++m) {
                    const int node = lane + m * order;
                    const float3 x = load3(pos + 3 * node) - target, d = load3(tangent + 3 * node);
                    const float xx = x.x * x.x, yy = x.y * x.y, zz = x.z * x.z, xy = x.x * x.y, xz = x.x * x.z,
                                yz = x.y * x.z;
                    g[m] = float3((xy * d.y + xz * d.z) - (yy + zz) * d.x, (xy * d.x + yz * d.z) - (xx + zz) * d.y,
                                  (xz * d.x + yz * d.y) - (xx + yy) * d.z);
                    const int id = slot ? slot[3 * t + m] : -1;
                    if (id >= 0) g[m] = load3(cubic + 3 * (uint(id) * uint(order) + uint(lane)));
                }
                // Contract b with each mode's three rows first, then with the
                // mode's gradient. The rows past mode 254 and the gradients
                // of degree one are zero.
                for (int k = columns - 4; k >= 0; k -= 4) {
                    const float4 p = v[3 * (k / 4)], q = v[3 * (k / 4) + 1], r = v[3 * (k / 4) + 2];
                    const float3 b3 = float3(r.y, r.z, r.w), b2 = float3(q.z, q.w, r.x), b1 = float3(p.w, q.x, q.y),
                                 b0 = float3(p.x, p.y, p.z);
                    const device packed_float4 *c = G + 3 * (k / 4) * rows + lane;
                    for (int m = 0; m < 3; ++m) {
                        const float4 gx = c[m * order], gy = c[rows + m * order], gz = c[2 * rows + m * order];
                        const float a3 = inner(g[m], b3), a2 = inner(g[m], b2), a1 = inner(g[m], b1),
                                    a0 = inner(g[m], b0);
                        f[m] = fma(float3(gx.w, gy.w, gz.w), float3(a3), f[m]);
                        f[m] = fma(float3(gx.z, gy.z, gz.z), float3(a2), f[m]);
                        f[m] = fma(float3(gx.y, gy.y, gz.y), float3(a1), f[m]);
                        f[m] = fma(float3(gx.x, gy.x, gz.x), float3(a0), f[m]);
                    }
                }
                for (int m = 0; m < 3; ++m) {
                    device float *out = g3 + 3 * (uint(t) * uint(rows) + uint(lane + m * order));
                    out[0] = f[m].x;
                    out[1] = f[m].y;
                    out[2] = f[m].z;
                }
                if (lane < 12) {
                    // linear_gradient: the degree-one basis is (x,-y/sqrt(2),z/sqrt(2)),
                    // and the gradient of gas is minus the curl of L.
                    const float scale[] = {1, -0x1.6a09e6p-1f, 0x1.6a09e6p-1f};
                    const int c = lane / 4, part = lane % 4, a = (c + 1) % 3, k = (c + 2) % 3;
                    gas[16 * t + 4 + lane] = part == 3 ? scale[k] * b[4 + 3 * k + a] - scale[a] * b[4 + 3 * a + k]
                                                       : scale[c] * b[4 + 3 * c + part];
                }
                continue;
            }
            if (field == 3) {
                // A mode's four fields are one vector of the row; there is no mode 255.
                float4 f4[3] = {float4(0), float4(0), float4(0)};
                for (int k = columns - 4; k >= 0; k -= 4) {
                    const float4 b3 = k == modes - 4 ? float4(0) : float4(v[k + 3]), b2 = v[k + 2], b1 = v[k + 1],
                                 b0 = v[k];
                    const device packed_float4 *c = packed + (k / 4) * rows + lane;
                    for (int m = 0; m < 3; ++m) {
                        const float4 x = c[m * order];
                        if (k != modes - 4) f4[m] = fma(float4(x.w), b3, f4[m]);
                        f4[m] = fma(float4(x.z), b2, f4[m]);
                        f4[m] = fma(float4(x.y), b1, f4[m]);
                        f4[m] = fma(float4(x.x), b0, f4[m]);
                    }
                }
                device packed_float4 *out = (device packed_float4 *)g1 + uint(t) * uint(rows) + uint(lane);
                for (int m = 0; m < 3; ++m) out[m * order] = f4[m];
                if (lane < 4) gas[4 * t + lane] = b[lane];
                continue;
            }
            float3 f[3] = {float3(0), float3(0), float3(0)};
            for (int k = columns - 4; k >= 0; k -= 4) {
                const float4 p = v[3 * (k / 4)], q = v[3 * (k / 4) + 1], r = v[3 * (k / 4) + 2];
                const float3 b3 = float3(r.y, r.z, r.w), b2 = float3(q.z, q.w, r.x), b1 = float3(p.w, q.x, q.y),
                             b0 = float3(p.x, p.y, p.z);
                const device packed_float4 *c = packed + (k / 4) * rows + lane;
                for (int m = 0; m < 3; ++m) {
                    const float4 x = c[m * order];
                    if (primary || k != modes - 4) f[m] = fma(float3(x.w), b3, f[m]);
                    f[m] = fma(float3(x.z), b2, f[m]);
                    f[m] = fma(float3(x.y), b1, f[m]);
                    f[m] = fma(float3(x.x), b0, f[m]);
                }
            }
            if (field == 4) {
                for (int m = 0; m < 3; ++m) {
                    device float *out = g1 + 3 * (uint(t) * uint(rows) + uint(lane + m * order));
                    out[0] = f[m].x;
                    out[1] = f[m].y;
                    out[2] = f[m].z;
                }
                if (lane < 4) gas[16 * t + lane] = b[lane];
                continue;
            }
            const float3 l = float3(b[0], b[1], b[2]), target = load3(tx + 3 * t);
            if (field != 2 && lane == 0) gas[t] = b[3];
            for (int m = 0; m < 3; ++m) {
                const int node = lane + m * order;
                const float3 x = load3(pos + 3 * node) - target, d = load3(tangent + 3 * node);
                const float xx = x.x * x.x, yy = x.y * x.y, zz = x.z * x.z, xy = x.x * x.y, xz = x.x * x.z,
                            yz = x.y * x.z;
                const float inv = rsqrt((xx + yy) + zz);
                device float *first = g1 + uint(t) * uint(rows) + uint(node);
                if (field == 2) {
                    *first = inv * (*first + inner(outer(x, d), f[m] + l));
                    continue;
                }
                if (keep) {
                    device float *out = f0 + uint(t) * uint(3 * rows) + uint(node);
                    out[0] = f[m].x;
                    out[rows] = f[m].y;
                    out[2 * rows] = f[m].z;
                }
                const float3 g = float3((xy * d.y + xz * d.z) - (yy + zz) * d.x,
                                        (xy * d.x + yz * d.z) - (xx + zz) * d.y,
                                        (xz * d.x + yz * d.y) - (xx + yy) * d.z);
                *first = primary ? inner(l, d) : inv * inner(l, d);
                g3[uint(t) * uint(rows) + uint(node)] = ((inv * inv) * inv) * inner(g, f[m]);
            }
        }
        // The next pass overwrites both the harmonics and the rows.
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Patch first + threadgroup. offsets(patches+1) are zero-based prefix sums of
// the targets per patch. In: tx(3,pairs) local targets, sx and ds(3,rows)
// local edge nodes and tangents, h(rows,256) edge harmonics and a(4,136) the
// fit, per patch. Out: g1 and g3(rows,pairs), gas(pairs) and, with
// call.field, f0(rows,3,pairs), the field before its contraction with b/R^3.
// work holds call.stride + TILE*800 + 256*rows floats per threadgroup of the
// dispatch: the contracted fit, the translated rows of a pass, and the packed
// edge harmonics.
kernel void fused(const device Group *table [[buffer(0)]], const device int *ranges [[buffer(1)]],
                  const device Weight *weights [[buffer(2)]], const device float4 *rec [[buffer(3)]],
                  const device int *offsets [[buffer(4)]], const device float *tx [[buffer(5)]],
                  const device float *sx [[buffer(6)]], const device float *ds [[buffer(7)]],
                  const device float *harmonics [[buffer(8)]], const device float *fit [[buffer(9)]],
                  device float *work [[buffer(10)]], device float *g1 [[buffer(11)]],
                  device float *g3 [[buffer(12)]], device float *gas [[buffer(13)]],
                  constant Fused &call [[buffer(14)]], device float *f0 [[buffer(15)]],
                  uint block [[threadgroup_position_in_grid]],
                  uint thread_id [[thread_index_in_threadgroup]])
{
    // The fit's contraction is read once for all targets of a pass, so a pass
    // takes as many targets as their displacement harmonics fit here.
    threadgroup float H[modes * TILE];
    const int i = int(thread_id), rows = call.rows, width = groups * 32;
    const uint patch = uint(call.first) + block;
    const int start = offsets[patch], end = offsets[patch + 1];
    if (start == end) return;
    device float *w = work + block * uint(call.stride + TILE * width + modes * rows), *B = w + call.stride;
    device packed_float4 *packed = (device packed_float4 *)(B + TILE * width);
    contract(ranges, weights, fit + patch * uint(4 * n), w, call.stride, harmonics + patch * uint(modes * rows),
             packed, rows, modes, i);
    project_targets<0>(table, rec, w, B, packed, nullptr, tx, sx + patch * uint(3 * rows),
                       ds + patch * uint(3 * rows), g1, g3, gas, f0, call.field != 0, rows, start, end, H, i);
}

// The SLP's two fields, each at all targets of the patch. h is (rows,288) and
// a (4,136,2), g first, per patch; g1, g3 and gas take both fields'
// contributions and so does f0(rows,3,pairs), with call.field, the field on
// 1/R^3. work holds call.stride + TILE*896 + 288*rows floats per threadgroup.
kernel void fused_slp(const device Group *table [[buffer(0)]], const device int *ranges [[buffer(1)]],
                      const device Weight *weights [[buffer(2)]], const device float4 *rec [[buffer(3)]],
                      const device int *offsets [[buffer(4)]], const device float *tx [[buffer(5)]],
                      const device float *sx [[buffer(6)]], const device float *ds [[buffer(7)]],
                      const device float *harmonics [[buffer(8)]], const device float *fit [[buffer(9)]],
                      device float *work [[buffer(10)]], device float *g1 [[buffer(11)]],
                      device float *g3 [[buffer(12)]], device float *gas [[buffer(13)]],
                      constant Fused &call [[buffer(14)]], device float *f0 [[buffer(15)]],
                      uint block [[threadgroup_position_in_grid]],
                      uint thread_id [[thread_index_in_threadgroup]])
{
    threadgroup float H[(slp_modes + 1) * TILE];
    const int i = int(thread_id), rows = call.rows;
    const uint patch = uint(call.first) + block;
    const int start = offsets[patch], end = offsets[patch + 1];
    if (start == end) return;
    device float *w = work + block * uint(call.stride + TILE * slp_grad + slp_modes * rows), *B = w + call.stride;
    device packed_float4 *packed = (device packed_float4 *)(B + TILE * slp_grad);
    contract(ranges, weights, fit + patch * uint(8 * n), w, call.stride, harmonics + patch * uint(slp_modes * rows),
             packed, rows, slp_modes, i);
    const device float *pos = sx + patch * uint(3 * rows), *tangent = ds + patch * uint(3 * rows);
    project_targets<1>(table, rec, w, B, packed, nullptr, tx, pos, tangent, g1, g3, gas, f0, call.field != 0, rows, start,
                       end, H, i);
    project_targets<2>(table, rec, w, B, packed, nullptr, tx, pos, tangent, g1, g3, gas, nullptr, false, rows, start,
                       end, H, i);
}

// SLPn: the four fields of the fit d at each edge node of each target, for
// the close sum to contract. h is (rows,256) and a (4,136) per patch, as the
// DLP's; fields(4,rows,pairs) and linear(4,pairs), which holds lx, ly, lz and
// gas, are in the patch frame. work holds call.stride + TILE*1024 + 256*rows
// floats per threadgroup.
kernel void fused_slpn(const device Group *table [[buffer(0)]], const device int *ranges [[buffer(1)]],
                       const device Weight *weights [[buffer(2)]], const device float4 *rec [[buffer(3)]],
                       const device int *offsets [[buffer(4)]], const device float *tx [[buffer(5)]],
                       const device float *harmonics [[buffer(8)]], const device float *fit [[buffer(9)]],
                       device float *work [[buffer(10)]], device float *fields [[buffer(11)]],
                       device float *linear [[buffer(13)]], constant Fused &call [[buffer(14)]],
                       uint block [[threadgroup_position_in_grid]],
                       uint thread_id [[thread_index_in_threadgroup]])
{
    threadgroup float H[modes * TILE];
    const int i = int(thread_id), rows = call.rows;
    const uint patch = uint(call.first) + block;
    const int start = offsets[patch], end = offsets[patch + 1];
    if (start == end) return;
    device float *w = work + block * uint(call.stride + TILE * slpn_fields + modes * rows), *B = w + call.stride;
    device packed_float4 *packed = (device packed_float4 *)(B + TILE * slpn_fields);
    contract(ranges, weights, fit + patch * uint(4 * n), w, call.stride, harmonics + patch * uint(modes * rows),
             packed, rows, modes, i);
    project_targets<3>(table, rec, w, B, packed, nullptr, tx, nullptr, nullptr, fields, nullptr, linear, nullptr,
                       false, rows, start, end, H, i);
}

// DLPn, the DLP's target gradient, with the DLP's tables and arguments: the
// translated fit's field at each edge node, then the same translation of the
// displacement harmonics weighted by degree + 1, which serves the field's
// three target derivatives. field and dot(3,rows,pairs) are F and b.F_c, and
// linear(4,0:3,pairs) is lx, ly, lz and gas of the fit and of its three
// derivatives, in the patch frame, for the close sum to contract. terms are
// the gradients' and gradient holds 768*rows floats per threadgroup; work is
// the DLP's. With call.field, slot(3,pairs) and cubic(3,order,slots) are the
// projection of qa16_metal_fused_bind_cubic.
kernel void fused_dlpn(const device Group *table [[buffer(0)]], const device int *ranges [[buffer(1)]],
                       const device Weight *weights [[buffer(2)]], const device float4 *rec [[buffer(3)]],
                       const device int *offsets [[buffer(4)]], const device float *tx [[buffer(5)]],
                       const device float *sx [[buffer(6)]], const device float *ds [[buffer(7)]],
                       const device float *harmonics [[buffer(8)]], const device float *fit [[buffer(9)]],
                       device float *work [[buffer(10)]], device float *field [[buffer(11)]],
                       device float *dot [[buffer(12)]], device float *linear [[buffer(13)]],
                       constant Fused &call [[buffer(14)]], const device Weight *terms [[buffer(15)]],
                       device packed_float4 *gradient [[buffer(16)]],
                       const device int *slot [[buffer(17)]], const device float *cubic [[buffer(18)]],
                       uint block [[threadgroup_position_in_grid]],
                       uint thread_id [[thread_index_in_threadgroup]])
{
    threadgroup float H[modes * TILE];
    const int i = int(thread_id), rows = call.rows, width = groups * 32;
    const uint patch = uint(call.first) + block;
    const int start = offsets[patch], end = offsets[patch + 1];
    if (start == end) return;
    device float *w = work + block * uint(call.stride + TILE * width + modes * rows), *B = w + call.stride;
    device packed_float4 *packed = (device packed_float4 *)(B + TILE * width);
    device packed_float4 *G = gradient + block * uint(3 * (modes / 4) * rows);
    const device float *h = harmonics + patch * uint(modes * rows);
    const device float *pos = sx + patch * uint(3 * rows), *tangent = ds + patch * uint(3 * rows);
    contract(ranges, weights, fit + patch * uint(4 * n), w, call.stride, h, packed, rows, modes, i);
    gradients(terms, h, G, rows, i);
    project_targets<4>(table, rec, w, B, packed, G, tx, pos, tangent, field, dot, linear, nullptr, false, rows, start,
                       end, H, i);
    project_targets<5>(table, rec, w, B, packed, G, tx, pos, tangent, field, dot, linear, nullptr, false, rows, start,
                       end, H, i, call.field ? slot : nullptr, cubic);
}

// Stokes: SLPn's fields of four fits of a patch, combined target by target,
// after combined_edges of src/linux_cuda/edges_vr16_forward.cuh. w holds
// the four contracted fits, stride apart, and factors(4,pairs) the weight of
// each fit at each target. Without joint, fields(4,rows,pairs) and
// linear(4,pairs) are those of the weighted sum of the four translated fits.
// With joint there are four of each, pitch pairs apart: those of fits 0, 1
// and 2 alone, then the weighted sum's. B holds the rows of a pass, set by
// set.
template <bool joint>
static inline void combine_targets(const device Group *table, const device float4 *rec, const device float *w,
                                   int stride, device float *B, const device packed_float4 *packed,
                                   const device float *tx, const device float *factors, device float *fields,
                                   device float *linear, uint pitch, int rows, int start, int end,
                                   threadgroup float *H, int i)
{
    const int top = 15, lanes = top + 1, order = rows / 3, width = slpn_fields, columns = modes;
    const int sets = joint ? 4 : 1;
    const threadgroup packed_float4 *side = (const threadgroup packed_float4 *)H;
    for (int j = start; j < end; j += TILE) {
        for (int e = i; e < lanes * TILE; e += FUSED_THREADS) {
            const int t = j + e / lanes;
            displacement(load3(tx + 3 * (t < end ? t : j)), rec, e % lanes, top, false, H + e / lanes);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // One thread per row of the translation: each fit's row at the
        // targets of the pass, then their weighted sum.
        for (int r = i; r < width; r += FUSED_THREADS) {
            const Group range = table[r / 32];
            float4 combined[TILE / 4];
            for (int q = 0; q < TILE / 4; ++q) combined[q] = float4(0);
            for (int f = 0; f < 4; ++f) {
                const device float *v = w + f * stride + range.offset + r % 32;
                float4 sum[TILE / 4];
                for (int q = 0; q < TILE / 4; ++q) sum[q] = float4(0);
                for (int k = 0; k < range.count; ++k) {
                    const float4 c = float4(v[32 * k]);
                    for (int q = 0; q < TILE / 4; ++q) sum[q] = fma(float4(side[k * (TILE / 4) + q]), c, sum[q]);
                }
                for (int q = 0; q < TILE / 4; ++q) {
                    float4 scale;
                    for (int s = 0; s < 4; ++s) {
                        const int t = j + 4 * q + s;
                        if (joint && f < 3) B[(f * TILE + 4 * q + s) * width + r] = sum[q][s];
                        scale[s] = factors[4 * (t < end ? t : j) + f];
                    }
                    combined[q] = fma(scale, sum[q], combined[q]);
                }
            }
            for (int s = 0; s < TILE; ++s) B[((sets - 1) * TILE + s) * width + r] = combined[s / 4][s % 4];
        }
        threadgroup_barrier(mem_flags::mem_device);
        // One thread per set, target and node of an edge, as SLPn's.
        for (int e = i; e < sets * TILE * order; e += FUSED_THREADS) {
            const int set = e / (TILE * order), s = e % (TILE * order) / order, lane = e % order, t = j + s;
            if (t >= end) continue;
            const device float *b = B + (set * TILE + s) * width;
            const device packed_float4 *v = (const device packed_float4 *)(b + 4);
            float4 f4[3] = {float4(0), float4(0), float4(0)};
            for (int k = columns - 4; k >= 0; k -= 4) {
                const float4 b3 = k == modes - 4 ? float4(0) : float4(v[k + 3]), b2 = v[k + 2], b1 = v[k + 1],
                             b0 = v[k];
                const device packed_float4 *c = packed + (k / 4) * rows + lane;
                for (int m = 0; m < 3; ++m) {
                    const float4 x = c[m * order];
                    if (k != modes - 4) f4[m] = fma(float4(x.w), b3, f4[m]);
                    f4[m] = fma(float4(x.z), b2, f4[m]);
                    f4[m] = fma(float4(x.y), b1, f4[m]);
                    f4[m] = fma(float4(x.x), b0, f4[m]);
                }
            }
            const uint place = uint(set) * pitch + uint(t);
            device packed_float4 *out = (device packed_float4 *)fields + place * uint(rows) + uint(lane);
            for (int m = 0; m < 3; ++m) out[m * order] = f4[m];
            if (lane < 4) linear[4 * place + uint(lane)] = b[lane];
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct Combine {
    int first, rows, stride, patches;
    uint pitch;
};

// The weighted sum of four translated fits, projected once: SLPn's tables,
// harmonics and outputs, with a(4,136,patches,4), the four fits one after the
// other, and factors(4,pairs). work holds 4*call.stride + TILE*1024 +
// 256*rows floats per threadgroup: the contracted fits, the rows of a pass
// and the packed harmonics.
kernel void fused_combine(const device Group *table [[buffer(0)]], const device int *ranges [[buffer(1)]],
                          const device Weight *weights [[buffer(2)]], const device float4 *rec [[buffer(3)]],
                          const device int *offsets [[buffer(4)]], const device float *tx [[buffer(5)]],
                          const device float *harmonics [[buffer(8)]], const device float *fit [[buffer(9)]],
                          device float *work [[buffer(10)]], device float *fields [[buffer(11)]],
                          const device float *factors [[buffer(12)]], device float *linear [[buffer(13)]],
                          constant Combine &call [[buffer(14)]],
                          uint block [[threadgroup_position_in_grid]],
                          uint thread_id [[thread_index_in_threadgroup]])
{
    threadgroup float H[modes * TILE];
    const int i = int(thread_id), rows = call.rows;
    const uint patch = uint(call.first) + block;
    const int start = offsets[patch], end = offsets[patch + 1];
    if (start == end) return;
    device float *w = work + block * uint(4 * call.stride + TILE * slpn_fields + modes * rows);
    device float *B = w + 4 * call.stride;
    device packed_float4 *packed = (device packed_float4 *)(B + TILE * slpn_fields);
    // The first contraction also packs the patch's harmonics.
    for (int f = 0; f < 4; ++f)
        contract(ranges, weights, fit + (uint(f) * uint(call.patches) + patch) * uint(4 * n), w + f * call.stride,
                 call.stride, harmonics + patch * uint(modes * rows), packed, f ? 0 : rows, modes, i);
    combine_targets<false>(table, rec, w, call.stride, B, packed, tx, factors, fields, linear, 0, rows, start, end,
                           H, i);
}

// The same translation with four outputs, call.pitch pairs apart in
// fields(4,rows,pitch,4) and linear(4,pitch,4): fits 0, 1 and 2 projected
// alone, then the weighted sum of all four. work holds
// 4*call.stride + 4*TILE*1024 + 256*rows floats per threadgroup.
kernel void fused_components(const device Group *table [[buffer(0)]], const device int *ranges [[buffer(1)]],
                             const device Weight *weights [[buffer(2)]], const device float4 *rec [[buffer(3)]],
                             const device int *offsets [[buffer(4)]], const device float *tx [[buffer(5)]],
                             const device float *harmonics [[buffer(8)]], const device float *fit [[buffer(9)]],
                             device float *work [[buffer(10)]], device float *fields [[buffer(11)]],
                             const device float *factors [[buffer(12)]], device float *linear [[buffer(13)]],
                             constant Combine &call [[buffer(14)]],
                             uint block [[threadgroup_position_in_grid]],
                             uint thread_id [[thread_index_in_threadgroup]])
{
    threadgroup float H[modes * TILE];
    const int i = int(thread_id), rows = call.rows;
    const uint patch = uint(call.first) + block;
    const int start = offsets[patch], end = offsets[patch + 1];
    if (start == end) return;
    device float *w = work + block * uint(4 * call.stride + 4 * TILE * slpn_fields + modes * rows);
    device float *B = w + 4 * call.stride;
    device packed_float4 *packed = (device packed_float4 *)(B + 4 * TILE * slpn_fields);
    for (int f = 0; f < 4; ++f)
        contract(ranges, weights, fit + (uint(f) * uint(call.patches) + patch) * uint(4 * n), w + f * call.stride,
                 call.stride, harmonics + patch * uint(modes * rows), packed, f ? 0 : rows, modes, i);
    combine_targets<true>(table, rec, w, call.stride, B, packed, tx, factors, fields, linear, call.pitch, rows,
                          start, end, H, i);
}
