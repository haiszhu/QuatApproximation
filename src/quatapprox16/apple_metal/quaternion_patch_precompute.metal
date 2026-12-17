// Scalar Laplace precomputation in float pairs, one source patch per
// threadgroup, after src/linux_cuda/quaternion_patch_precompute.cu. See
// qa16_build_closepanel_precomp_r64 for the coordinate convention.
// Compiled after quaternion_lu.metal.

constant int degree = 16, edge_start = 160;  // Edge nodes start at this thread.

// One value in two floats, high then low.
struct Pair {
    float h, l;
};

static inline Pair quick(float a, float b)
{
    const float s = a + b;
    return Pair{s, b - (s - a)};
}

static inline Pair sum(float a, float b)
{
    const float s = a + b, v = s - a;
    return Pair{s, (a - (s - v)) + (b - v)};
}

static inline Pair prod(float a, float b)
{
    const float p = a * b;
    return Pair{p, fma(a, b, -p)};
}

static inline Pair operator+(Pair a, Pair b)
{
    Pair s = sum(a.h, b.h);
    const Pair t = sum(a.l, b.l);
    s = quick(s.h, s.l + t.h);
    return quick(s.h, s.l + t.l);
}

static inline Pair operator-(Pair a)
{
    return Pair{-a.h, -a.l};
}

static inline Pair operator-(Pair a, Pair b)
{
    return a + (-b);
}

static inline Pair operator*(Pair a, Pair b)
{
    const Pair p = prod(a.h, b.h);
    return quick(p.h, p.l + fma(a.h, b.l, a.l * b.h));
}

static inline Pair operator*(float a, Pair b)
{
    const Pair p = prod(a, b.h);
    return quick(p.h, fma(a, b.l, p.l));
}

static inline Pair operator/(Pair a, Pair b)
{
    const float first = a.h / b.h;
    Pair r = a - first * b;
    const float second = r.h / b.h;
    r = r - second * b;
    return quick(first, second) + Pair{r.h / b.h, 0};
}

static inline Pair root(Pair a)
{
    const float x = rsqrt(a.h), y = a.h * x;
    return quick(y, (a - prod(y, y)).h * (0.5f * x));
}

static inline bool less(Pair a, Pair b)
{
    return a.h < b.h || (a.h == b.h && a.l < b.l);
}

struct Vector {
    Pair x, y, z;
};

static inline Vector load(const device float2 *p)
{
    return Vector{Pair{p[0].x, p[0].y}, Pair{p[1].x, p[1].y}, Pair{p[2].x, p[2].y}};
}

static inline void store(device float2 *p, Vector v)
{
    p[0] = float2(v.x.h, v.x.l);
    p[1] = float2(v.y.h, v.y.l);
    p[2] = float2(v.z.h, v.z.l);
}

static inline bool valid(Vector v)
{
    return isfinite(v.x.h) && isfinite(v.y.h) && isfinite(v.z.h);
}

static inline Vector operator+(Vector a, Vector b)
{
    return Vector{a.x + b.x, a.y + b.y, a.z + b.z};
}

static inline Vector operator-(Vector a, Vector b)
{
    return Vector{a.x - b.x, a.y - b.y, a.z - b.z};
}

static inline Vector operator*(Pair k, Vector a)
{
    return Vector{k * a.x, k * a.y, k * a.z};
}

static inline Pair dot(Vector a, Vector b)
{
    return (a.x * b.x + a.y * b.y) + a.z * b.z;
}

static inline Vector cross(Vector a, Vector b)
{
    return Vector{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

// local = scale * R * (x - origin), with the rows a, b, c of R.
struct Frame {
    Vector a, b, c, origin;
    Pair scale;
};

static inline Vector rotate(Frame f, Vector d)
{
    return Vector{f.scale * dot(f.a, d), f.scale * dot(f.b, d), f.scale * dot(f.c, d)};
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
static inline void surface(int row, Vector x, const device float4 *tab, device float4 *q, device float4 *lu,
                           bool slp, device float2 *fm)
{
    const Pair zero = {0, 0};
    Pair yr = {1, 0}, yi = zero, dr = zero, di = zero;
    const Pair r2 = (x.y * x.y + x.z * x.z) + x.x * x.x;
    for (int p = 1; p <= degree; ++p) {
        const float4 f = tab[index_of(p, p)];
        const Pair k = {f.x, f.y};
        // The diagonal is analytic in y+i*z, so Im(d/dz)=Re(d/dy).
        const Pair nr = -(k * ((x.y * dr - x.z * di) + yr)), ni = -(k * ((x.y * di + x.z * dr) + yi));
        dr = nr;
        di = ni;
        const Pair a = -(k * x.y), b = -(k * x.z), zr = a * yr - b * yi, zi = a * yi + b * yr;
        yr = zr;
        yi = zi;
        Pair last = zero, value = yi;
        Vector last_g = {zero, zero, zero}, g = {zero, di, dr};
        for (int l = p; l <= degree; ++l) {
            const int m = l * (l - 1) / 2 + p - 1;
            const float4 high = float4(0, g.x.h, g.y.h, g.z.h), low = float4(0, g.x.l, g.y.l, g.z.l);
            q[2 * (row * n + m)] = high;
            q[2 * (row * n + m) + 1] = low;
            lu[2 * (m * n + row)] = -high;
            lu[2 * (m * n + row) + 1] = -low;
            if (slp) fm[m * n + row] = float2(value.h, value.l);
            if (l == degree) break;
            const float4 t = tab[index_of(l + 1, p)];
            const Pair first = {t.x, t.y}, second = {t.z, t.w};
            const Pair next = (first * x.x) * value - (second * r2) * last;
            const Vector next_g = first * (x.x * g + Vector{value, zero, zero}) -
                                  second * (r2 * last_g + (2.0f * last) * x);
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
static inline void edge_modes(int rows, int limit, int i, Vector x, const device float4 *tab, device float2 *h)
{
    const Pair zero = {0, 0};
    const Pair r2 = (x.y * x.y + x.z * x.z) + x.x * x.x;
    Pair dr = {1, 0}, di = zero;
    for (int p = 0; p < limit; ++p) {
        if (p) {
            const float4 f = tab[index_of(p, p)];
            const Pair k = {f.x, f.y}, a = -(k * x.y), b = -(k * x.z), zr = a * dr - b * di, zi = a * di + b * dr;
            dr = zr;
            di = zi;
        }
        Pair lr = zero, li = zero, cr = dr, ci = di;
        for (int l = p; l < limit; ++l) {
            if (l) {
                const int col = l * l - 1 + (p ? 2 * p - 1 : 0);
                h[rows * col + i] = float2(cr.h, cr.l);
                if (p) h[rows * (col + 1) + i] = float2(-ci.h, -ci.l);
            }
            if (l == limit - 1) break;
            const float4 t = tab[index_of(l + 1, p)];
            const Pair a = Pair{t.x, t.y} * x.x, b = Pair{t.z, t.w} * r2;
            const Pair nr = a * cr - b * lr, ni = a * ci - b * li;
            lr = cr;
            li = ci;
            cr = nr;
            ci = ni;
        }
    }
    if (limit == degree) h[255 * rows + i] = float2(0);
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

// Per patch, with rows = 3 times the edge order: sx(2,3,136), sw(2,136),
// vertices(2,3,3), edge and deriv(2,3,rows) in, all float pairs in one frame;
// frame(2,13) (R column-major, c, alpha), q and lu(8,136,136) (Q and the
// unfactored Q^H, packed by row), local_edge and local_deriv(2,3,rows) and
// harmonics(2,rows,256) out. info is 0, or 1 for invalid geometry, which
// leaves the patch's other outputs unchanged. factors(4,153) holds the two
// recurrence factors of each (degree, order). With call.slp the harmonics
// run through degree 16, (2,rows,288), and fm(2,136,136) takes the harmonics
// at the VR nodes; without it fm is left alone.
kernel void prepare(const device float2 *sx [[buffer(0)]], const device float2 *sw [[buffer(1)]],
                    const device float2 *vertices [[buffer(2)]], const device float2 *edge [[buffer(3)]],
                    const device float2 *deriv [[buffer(4)]], device float2 *frames [[buffer(5)]],
                    device float4 *q [[buffer(6)]], device float4 *lu [[buffer(7)]],
                    device float2 *local_edge [[buffer(8)]], device float2 *local_deriv [[buffer(9)]],
                    device float2 *h [[buffer(10)]], device int *info [[buffer(11)]],
                    const device float4 *factors [[buffer(12)]], constant Setup &call [[buffer(13)]],
                    device float2 *fm [[buffer(14)]],
                    uint patch [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]])
{
    const int i = int(thread_id), j = i - edge_start, group = i / 32, rows = call.rows;
    const Pair zero = {0, 0};
    threadgroup Frame frame;
    threadgroup Pair depth[n];
    threadgroup uint flags[PREPARE_THREADS / 32];
    bool bad = false;
    if (i == 0) {
        // The shifted corner centroid, oriented normal and scale
        // 1.25/sqrt(2 sum(sw)) of the CPU implementation.
        const device float2 *v = vertices + 9 * patch;
        const Vector v0 = load(v), v1 = load(v + 3), v2 = load(v + 6);
        Frame f;
        f.origin = (Pair{1, 0} / Pair{3, 0}) * ((v0 + v1) + v2);
        const Vector dir = v0 - f.origin, normal = cross(v1 - v0, v2 - v0);
        const Pair length2 = dot(dir, dir), area2 = dot(normal, normal);
        Pair area = zero;
        for (int k = 0; k < n; ++k) {
            const float2 w = sw[patch * uint(n) + uint(k)];
            area = area + Pair{w.x, w.y};
        }
        bad = !(length2.h > 0 && area2.h > 0 && area.h > 0 && isfinite(length2.h) && isfinite(area2.h) &&
                isfinite(area.h));
        if (!bad) {
            const Pair one = {1, 0};
            f.a = (one / root(length2)) * dir;
            f.c = (one / root(area2)) * normal;
            f.b = cross(f.c, f.a);
            f.scale = Pair{1.25f, 0} / root(2.0f * area);
            frame = f;
        }
    }
    Vector x = {zero, zero, zero}, d = x;
    if (i < n) x = load(sx + 3 * (patch * uint(n) + thread_id));
    if (j >= 0 && j < rows) {
        x = load(edge + 3 * (patch * uint(rows) + uint(j)));
        d = load(deriv + 3 * (patch * uint(rows) + uint(j)));
    }
    if (any_thread(bad || !valid(x) || !valid(d), flags, group, lane)) {
        if (i == 0) info[patch] = 1;
        return;
    }
    if (i < n) depth[i] = dot(frame.c, x - frame.origin);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i == 0) {
        // Lower the origin until every node lies above the local xy-plane.
        Pair low = zero;
        for (int k = 0; k < n; ++k)
            if (less(depth[k], low)) low = depth[k];
        frame.origin = frame.origin - (1.25f * (-low)) * frame.c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const Frame f = frame;
    Vector point = {zero, zero, zero}, tangent = point;
    if (i < n || (j >= 0 && j < rows)) point = rotate(f, x - f.origin);
    if (j >= 0 && j < rows) tangent = rotate(f, d);
    if (any_thread(!valid(point) || !valid(tangent), flags, group, lane)) {
        if (i == 0) info[patch] = 1;
        return;
    }
    if (i == 0) {
        device float2 *out = frames + 13 * patch;
        store(out, Vector{f.a.x, f.b.x, f.c.x});
        store(out + 3, Vector{f.a.y, f.b.y, f.c.y});
        store(out + 6, Vector{f.a.z, f.b.z, f.c.z});
        store(out + 9, f.origin);
        out[12] = float2(f.scale.h, f.scale.l);
        info[patch] = 0;
    }
    if (i < n)
        surface(i, point, factors, q + patch * uint(2 * n * n), lu + patch * uint(2 * n * n), call.slp != 0,
                fm + patch * uint(n * n));
    if (j >= 0 && j < rows) {
        store(local_edge + 3 * (patch * uint(rows) + uint(j)), point);
        store(local_deriv + 3 * (patch * uint(rows) + uint(j)), tangent);
        edge_modes(rows, degree + call.slp, j, point, factors, h + patch * uint((call.slp ? 288 : 256) * rows));
    }
}

// Map global targets into patch frames: local = alpha * R * (tx - c).
// offsets(count+1) are zero-based prefix sums; tx and local_tx are
// (2,3,offsets[count]). Patches with empty ranges need no frame.
kernel void local_targets(const device int *offsets [[buffer(0)]], const device float2 *frames [[buffer(1)]],
                          const device float2 *tx [[buffer(2)]], device float2 *out [[buffer(3)]],
                          uint patch [[threadgroup_position_in_grid]],
                          uint thread_id [[thread_index_in_threadgroup]])
{
    const device float2 *f = frames + 13 * patch;
    for (int j = offsets[patch] + int(thread_id); j < offsets[patch + 1]; j += TARGET_THREADS) {
        const Vector x = load(tx + 3 * j) - load(f + 9);
        const Pair scale = {f[12].x, f[12].y};
        store(out + 3 * j, scale * ((x.x * load(f) + x.y * load(f + 3)) + x.z * load(f + 6)));
    }
}

// A function of a point of the patch frame with its gradient there.
struct Jet {
    Pair v;
    Vector g;
};

static inline Jet operator+(Jet a, Jet b)
{
    return Jet{a.v + b.v, a.g + b.g};
}

static inline Jet operator-(Jet a)
{
    return Jet{-a.v, Vector{-a.g.x, -a.g.y, -a.g.z}};
}

static inline Jet operator-(Jet a, Jet b)
{
    return a + (-b);
}

static inline Jet operator*(Jet a, Jet b)
{
    return Jet{a.v * b.v, a.v * b.g + b.v * a.g};
}

static inline Jet operator*(Pair k, Jet a)
{
    return Jet{k * a.v, k * a.g};
}

static inline Jet operator*(float k, Jet a)
{
    return Jet{k * a.v, Vector{k * a.g.x, k * a.g.y, k * a.g.z}};
}

// surface's recurrence at the point (x,y,z), contracted with the vector parts
// a of a fit's coefficients as it goes: minus the sum over the modes of
// a . (X,Y,Z), the scalar the fit takes there. S is a Pair, or a Jet for the
// gradient too, after surface_modes of
// src/linux_cuda/quaternion_patch_precompute.cu; one and none are S's 1 and 0.
template <typename S>
static inline S surface_modes(S x, S y, S z, S one, S none, const device float4 *tab, const threadgroup Vector *a)
{
    S yr = one, yi = none, dr = none, di = none, total = none;
    const S r2 = (y * y + z * z) + x * x;
    for (int p = 1; p <= degree; ++p) {
        const float4 f = tab[index_of(p, p)];
        const Pair k = {f.x, f.y};
        const S nr = -(k * ((y * dr - z * di) + yr)), ni = -(k * ((y * di + z * dr) + yi));
        dr = nr;
        di = ni;
        const S u = -(k * y), v = -(k * z), zr = u * yr - v * yi, zi = u * yi + v * yr;
        yr = zr;
        yi = zi;
        S last = none, value = yi, lx = none, ly = none, lz = none, gx = none, gy = di, gz = dr;
        for (int l = p; l <= degree; ++l) {
            const Vector c = a[l * (l - 1) / 2 + p - 1];
            total = total - ((c.x * gx + c.y * gy) + c.z * gz);
            if (l == degree) break;
            const float4 t = tab[index_of(l + 1, p)];
            const Pair first = {t.x, t.y}, second = {t.z, t.w};
            const S twice = 2.0f * last;
            const S next = (first * x) * value - (second * r2) * last;
            const S nx = first * (x * gx + value) - second * (r2 * lx + twice * x);
            const S ny = first * (x * gy) - second * (r2 * ly + twice * y);
            const S nz = first * (x * gz) - second * (r2 * lz + twice * z);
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

// The density a scalar DLP fit a(8,136,count) stands for, off its nodes: its
// tangential gradient at the VR nodes, gradient(2,3,136,count) in the
// caller's axes, and its values at boundary(2,3,5*order,3,count), the first
// five GL panels of each edge, values(2,5*order,3,count). frames, sx and the
// global unit normals normal(2,3,136,count) are the setup's, and boundary is
// in sx's frame.
kernel void fit_trace(const device float2 *frames [[buffer(0)]], const device float2 *sx [[buffer(1)]],
                      const device float2 *normal [[buffer(2)]], const device float2 *boundary [[buffer(3)]],
                      const device float4 *fit [[buffer(4)]], device float2 *gradient [[buffer(5)]],
                      device float2 *values [[buffer(6)]], const device float4 *factors [[buffer(7)]],
                      constant int &order [[buffer(8)]],
                      uint patch [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]])
{
    const int i = int(thread_id);
    threadgroup Vector coefficient[n];
    if (i < n) {
        const device float4 *c = fit + 2 * (patch * uint(n) + thread_id);
        coefficient[i] = Vector{Pair{c[0].y, c[1].y}, Pair{c[0].z, c[1].z}, Pair{c[0].w, c[1].w}};
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device float2 *f = frames + 13 * patch;
    const Vector e0 = load(f), e1 = load(f + 3), e2 = load(f + 6), origin = load(f + 9);
    const Pair scale = {f[12].x, f[12].y}, zero = {0, 0}, one = {1, 0};
    if (i < n) {
        const Vector d = load(sx + 3 * (patch * uint(n) + thread_id)) - origin;
        const Vector x = scale * ((d.x * e0 + d.y * e1) + d.z * e2);
        const Vector flat = {zero, zero, zero};
        const Jet g = surface_modes(Jet{x.x, Vector{one, zero, zero}}, Jet{x.y, Vector{zero, one, zero}},
                                    Jet{x.z, Vector{zero, zero, one}}, Jet{one, flat}, Jet{zero, flat}, factors,
                                    coefficient);
        const Vector h = {scale * dot(e0, g.g), scale * dot(e1, g.g), scale * dot(e2, g.g)};
        const Vector u = load(normal + 3 * (patch * uint(n) + thread_id));
        store(gradient + 3 * (patch * uint(n) + thread_id), h - dot(u, h) * u);
    }
    for (int k = i; k < 15 * order; k += PREPARE_THREADS) {
        const Vector d = load(boundary + 3 * (patch * uint(15 * order) + uint(k))) - origin;
        const Vector x = scale * ((d.x * e0 + d.y * e1) + d.z * e2);
        const Pair value = surface_modes(x.x, x.y, x.z, one, zero, factors, coefficient);
        values[patch * uint(15 * order) + uint(k)] = float2(value.h, value.l);
    }
}
