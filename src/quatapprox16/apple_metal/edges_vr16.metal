// Scalar Laplace precomputation in float pairs, one source patch per
// threadgroup, after src/linux_cuda/setup_vr16.cu. See
// qa16_build_closepanel_precomp_r64 for the coordinate convention.
// Compiled after fit_vr16.metal.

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
// src/linux_cuda/setup_vr16.cu; one and none are S's 1 and 0.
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
// Scalar Laplace DLP, SLP, SLPn and DLPn translation and edge integrands in
// float pairs, one source patch per threadgroup, after
// src/linux_cuda/edges_vr16_forward.cuh. The host composes
// translate_batched's linear map with the sparse edge derivative of
// contract_harmonic_field, once, independently of geometry and density.
// Compiled after edges_vr16.metal.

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

// scale times the float at input of a patch's fit, whose low part is four on.
struct Weight {
    int input;
    float h, l;
};

// s + a*b with the rounding errors gathered in the low part of s.
static inline Pair accumulate(Pair s, Pair a, Pair b)
{
    const float p = a.h * b.h, low = fma(a.h, b.h, -p) + fma(a.h, b.l, a.l * b.h);
    const float t = s.h + p, v = t - s.h;
    return Pair{t, s.l + (((s.h - (t - v)) + (p - v)) + low)};
}

// A sum of products whose low part keeps its own rounding in a third float.
struct Sum {
    float h, l, e;
};

// s + a*b for SLPn's linear terms. The low part of the sum above is one
// float: over 256 terms its own rounding reaches 60 units of a pair, and the
// caller's sum multiplies each linear term by a whole edge integral.
static inline Sum accumulate(Sum s, Pair a, Pair b)
{
    const float p = a.h * b.h, low = fma(a.h, b.h, -p) + fma(a.h, b.l, a.l * b.h);
    const Pair t = sum(s.h, p), u = sum(s.l, t.l), v = sum(u.h, low);
    return Sum{t.h, v.h, s.e + (u.l + v.l)};
}

// Lane p generates the degrees n = p..top of one displacement. Positive orders
// are packed as (real,imag) after the real order-zero term of each degree.
// weighted multiplies degree n by n + 1, for DLPn's second pass.
static inline void displacement(Vector t, const device float4 *rec, int p, int top, bool weighted,
                                threadgroup Pair *h)
{
    // The negative displacement in harmonic-axis order is (-y,-z,-x). The
    // minus sign of the diagonal recurrence cancels the first two.
    Pair x = t.y, y = t.z, a = {1, 0}, b = {0, 0};
    const Pair z = -t.x, r2 = (x * x + y * y) + z * z;
    for (int bit = 1; bit <= top; bit *= 2) {
        if (p & bit) {
            const Pair c = a * x - b * y, d = a * y + b * x;
            a = c;
            b = d;
        }
        const Pair u = x * x - y * y;
        y = 2.0f * (x * y);
        x = u;
    }
    const float4 first = rec[p * (p + 1) / 2 + p];
    a = Pair{first.x, first.y} * a;
    b = Pair{first.x, first.y} * b;
    Pair last_r = {0, 0}, last_i = {0, 0};
    for (int n = p; n <= top; ++n) {
        const int k = n * n + 2 * p;
        h[k - (p != 0)] = weighted ? float(n + 1) * a : a;
        if (p) h[k] = weighted ? float(n + 1) * b : b;
        if (n == top) break;
        const float4 f = rec[(n + 1) * (n + 2) / 2 + p];
        const Pair u = Pair{f.x, f.y} * z, v = Pair{f.z, f.w} * r2;
        const Pair c = u * a - v * last_r, d = u * b - v * last_i;
        last_r = a;
        last_i = b;
        a = c;
        b = d;
    }
}

struct Fused {
    int first, rows, stride, field;
};

// Contract a patch's fit with the composed translation, once per patch: entry
// k of w sums the weights of ranges[k] to ranges[k+1].
static inline void contract(const device int *ranges, const device Weight *weights, const device float *a,
                            device float2 *w, int stride, int i)
{
    for (int k = i; k < stride; k += FUSED_THREADS) {
        Pair sum = {0, 0};
        for (int j = ranges[k]; j < ranges[k + 1]; ++j) {
            const Weight t = weights[j];
            sum = accumulate(sum, Pair{t.h, t.l}, Pair{a[t.input], a[t.input + 4]});
        }
        sum = quick(sum.h, sum.l);
        w[k] = float2(sum.h, sum.l);
    }
    threadgroup_barrier(mem_flags::mem_device);
}

// Row r < 32 of the translation at one target of a pass, H its displacement
// harmonics, summed with the third float.
static inline Pair single_row(const device Group *table, const device float2 *w, threadgroup Pair *H, int r)
{
    const device float2 *v = w + table->offset + r;
    Sum one = {0, 0, 0};
    for (int k = 0; k < table->count; ++k) {
        const float2 f = v[32 * k];
        one = accumulate(one, H[k], Pair{f.x, f.y});
    }
    const Pair value = sum(one.h, one.l);
    return Pair{value.h, value.l + one.e};
}

// DLPn's edge gradients of a patch, once: component c of grad(Y_l)/(l-1) for
// edge harmonic e of degree l >= 2, at each node, is at most two of the
// patch's harmonics of degree l-1. terms(2,3,255) are the host's, after
// pack_gradient; G is (2,3,rows,255).
static inline void gradients(const device Weight *terms, const device float2 *h, device float2 *G, int rows, int i)
{
    for (int k = i; k < (modes - 1) * rows; k += FUSED_THREADS) {
        const int node = k % rows;
        const device Weight *t = terms + 6 * (k / rows);
        for (int c = 0; c < 3; ++c) {
            const float2 x = h[rows * t[2 * c].input + node], y = h[rows * t[2 * c + 1].input + node];
            const Pair g = Pair{t[2 * c].h, t[2 * c].l} * Pair{x.x, x.y} +
                           Pair{t[2 * c + 1].h, t[2 * c + 1].l} * Pair{y.x, y.y};
            G[3 * k + c] = float2(g.h, g.l);
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
}

// One field of a patch at its targets start..end-1: 0 is the DLP's, 1 and 2
// the SLP's first and second, 3 SLPn's, 4 and 5 DLPn's two passes. w is the patch's contracted fit, B
// the rows of a pass, h the patch's edge harmonics and H the displacement
// harmonics of a pass. The first SLP field leaves the tangent numerator in g1
// and the second completes it; f0, with keep, is the field on 1/R^3 of the
// DLP and of the first SLP field. SLPn takes no edge geometry: g1 is its
// fields(2,4,rows,pairs) and gas its linear(2,4,pairs).
// DLPn's first pass leaves the field in g1(2,3,rows,pairs) and the four
// degree-one values in gas(2,4,0:3,pairs). Its second, with the displacement
// harmonics weighted, has the DLP's rows b' again: g3(2,3,rows,pairs) is the
// sum over the edge harmonics of (b.b'_e) G_e, b the DLP's vector of the node
// and G the patch's gradients, and the rest of gas is linear_gradient's. On an
// edge with a slot b is that slot's row of cubic(2,3,order,slots).
template <int field>
static inline void project_targets(const device Group *table, const device float4 *rec, const device float2 *w,
                                   device float2 *B, const device float2 *h, const device float2 *G,
                                   const device float2 *tx,
                                   const device float2 *pos, const device float2 *tangent, device float2 *g1,
                                   device float2 *g3, device float2 *gas, device float2 *f0, bool keep, int rows,
                                   int start, int end, threadgroup Pair *H, int i,
                                   const device int *slot = nullptr, const device float2 *cubic = nullptr)
{
    const bool primary = field == 1;
    // The degrees and the lanes of a displacement, its harmonics, the rows of
    // the translation and the edge harmonics projected.
    const int top = primary ? 16 : 15, lanes = top + 1, depth = field == 1 || field == 2 ? slp_modes + 1 : modes;
    const int width = primary ? slp_grad : field == 3 ? slpn_fields : groups * 32;
    const int columns = primary ? slp_modes : modes - 1;
    if (field == 2) table += slp_grad / 32;
    const Pair zero = {0, 0};
    for (int j = start; j < end; j += TILE) {
        // One thread per target and order generates its displacement
        // harmonics. Duplicate a valid displacement for the tail.
        for (int e = i; e < lanes * TILE; e += FUSED_THREADS) {
            const int t = j + e / lanes;
            displacement(load(tx + 3 * (t < end ? t : j)), rec, e % lanes, top, field == 5, H + (e / lanes) * depth);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // One thread per row of the translation, for all targets of the pass.
        for (int r = i; r < width; r += FUSED_THREADS) {
            const Group range = table[r / 32];
            const device float2 *v = w + range.offset + r % 32;
            Pair sum[TILE];
            for (int s = 0; s < TILE; ++s) sum[s] = zero;
            for (int k = 0; k < range.count; ++k) {
                const float2 f = v[32 * k];
                for (int s = 0; s < TILE; ++s) sum[s] = accumulate(sum[s], H[s * depth + k], Pair{f.x, f.y});
            }
            for (int s = 0; s < TILE; ++s) {
                const Pair value = quick(sum[s].h, sum[s].l);
                B[s * width + r] = float2(value.h, value.l);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        // One thread per target and edge node projects the field, high degree
        // first as the CPU does. The linear terms of SLPn and DLPn follow, one
        // thread per target and term: threads this phase leaves idle sum the
        // rows again.
        const int terms = field == 3 || field == 4 ? 4 : field == 5 ? 12 : 0;
        for (int e = i; e < TILE * (rows + terms); e += FUSED_THREADS) {
            if (e >= TILE * rows) {
                const int s = (e - TILE * rows) / terms, r = (e - TILE * rows) % terms, t = j + s;
                if (t >= end) continue;
                if (field == 5) {
                    // linear_gradient: the degree-one basis is (x,-y/sqrt(2),z/sqrt(2)),
                    // and the gradient of gas is minus the curl of L.
                    const Pair scale[] = {Pair{1, 0}, Pair{-0x1.6a09e6p-1f, -0x1.9fcef4p-27f},
                                          Pair{0x1.6a09e6p-1f, 0x1.9fcef4p-27f}};
                    const int c = r / 4, part = r % 4, a = (c + 1) % 3, k = (c + 2) % 3;
                    Pair value = part == 3 ? scale[k] * single_row(table, w, H + s * depth, 4 + 3 * k + a)
                                           : scale[c] * single_row(table, w, H + s * depth, 4 + 3 * c + part);
                    if (part == 3) value = value - scale[a] * single_row(table, w, H + s * depth, 4 + 3 * a + k);
                    gas[16 * t + 4 + r] = float2(value.h, value.l);
                    continue;
                }
                const Pair value = single_row(table, w, H + s * depth, r);
                gas[(field == 4 ? 16 : 4) * t + r] = float2(value.h, value.l);
                continue;
            }
            const int s = e / rows, node = e % rows, t = j + s;
            if (t >= end) continue;
            const device float2 *b = B + s * width;
            if (field == 5) {
                const Vector x = load(pos + 3 * node) - load(tx + 3 * t), d = load(tangent + 3 * node);
                const Pair xx = x.x * x.x, yy = x.y * x.y, zz = x.z * x.z, xy = x.x * x.y, xz = x.x * x.z, yz = x.y * x.z;
                Vector g = {(xy * d.y + xz * d.z) - (yy + zz) * d.x, (xy * d.x + yz * d.z) - (xx + zz) * d.y,
                            (xz * d.x + yz * d.y) - (xx + yy) * d.z};
                const int order = rows / 3, id = slot ? slot[3 * t + node / order] : -1;
                if (id >= 0) g = load(cubic + 3 * (uint(id) * uint(order) + uint(node % order)));
                Pair f[3] = {zero, zero, zero};
                // Degree one has no gradient here: its three modes are linear_gradient's.
                for (int k = columns - 1; k >= 3; --k) {
                    const float2 bx = b[4 + 3 * k], by = b[5 + 3 * k], bz = b[6 + 3 * k];
                    Pair a = accumulate(zero, g.x, Pair{bx.x, bx.y});
                    a = accumulate(a, g.y, Pair{by.x, by.y});
                    a = accumulate(a, g.z, Pair{bz.x, bz.y});
                    a = quick(a.h, a.l);
                    const device float2 *q = G + 3 * (rows * k + node);
                    for (int c = 0; c < 3; ++c) f[c] = accumulate(f[c], a, Pair{q[c].x, q[c].y});
                }
                device float2 *out = g3 + 3 * (uint(t) * uint(rows) + uint(node));
                for (int c = 0; c < 3; ++c) {
                    const Pair value = quick(f[c].h, f[c].l);
                    out[c] = float2(value.h, value.l);
                }
                continue;
            }
            if (field == 3) {
                Pair f[4] = {zero, zero, zero, zero};
                for (int k = columns - 1; k >= 0; --k) {
                    const float2 q = h[rows * k + node];
                    for (int c = 0; c < 4; ++c) {
                        const float2 x = b[4 + 4 * k + c];
                        f[c] = accumulate(f[c], Pair{q.x, q.y}, Pair{x.x, x.y});
                    }
                }
                device float2 *out = g1 + 4 * (uint(t) * uint(rows) + uint(node));
                for (int c = 0; c < 4; ++c) {
                    const Pair value = quick(f[c].h, f[c].l);
                    out[c] = float2(value.h, value.l);
                }
                continue;
            }
            Pair fx = zero, fy = zero, fz = zero;
            for (int k = columns - 1; k >= 0; --k) {
                const float2 q = h[rows * k + node], x = b[4 + 3 * k], y = b[5 + 3 * k], z = b[6 + 3 * k];
                fx = accumulate(fx, Pair{q.x, q.y}, Pair{x.x, x.y});
                fy = accumulate(fy, Pair{q.x, q.y}, Pair{y.x, y.y});
                fz = accumulate(fz, Pair{q.x, q.y}, Pair{z.x, z.y});
            }
            const Vector f = {quick(fx.h, fx.l), quick(fy.h, fy.l), quick(fz.h, fz.l)};
            if (field == 4) {
                device float2 *out = g1 + 3 * (uint(t) * uint(rows) + uint(node));
                out[0] = float2(f.x.h, f.x.l);
                out[1] = float2(f.y.h, f.y.l);
                out[2] = float2(f.z.h, f.z.l);
                continue;
            }
            const Vector l = {Pair{b[0].x, b[0].y}, Pair{b[1].x, b[1].y}, Pair{b[2].x, b[2].y}};
            const Vector x = load(pos + 3 * node) - load(tx + 3 * t), d = load(tangent + 3 * node);
            const Pair xx = x.x * x.x, yy = x.y * x.y, zz = x.z * x.z, xy = x.x * x.y, xz = x.x * x.z, yz = x.y * x.z;
            const Pair inv = Pair{1, 0} / root((xx + yy) + zz);
            device float2 *first = g1 + uint(t) * uint(rows) + uint(node);
            if (field == 2) {
                const Pair value = inv * (Pair{first->x, first->y} + dot(cross(x, d), f + l));
                *first = float2(value.h, value.l);
                continue;
            }
            if (keep) {
                device float2 *out = f0 + uint(t) * uint(3 * rows) + uint(node);
                out[0] = float2(f.x.h, f.x.l);
                out[rows] = float2(f.y.h, f.y.l);
                out[2 * rows] = float2(f.z.h, f.z.l);
            }
            if (node == 0) gas[t] = b[3];
            const Vector g = {(xy * d.y + xz * d.z) - (yy + zz) * d.x, (xy * d.x + yz * d.z) - (xx + zz) * d.y,
                              (xz * d.x + yz * d.y) - (xx + yy) * d.z};
            const Pair one = primary ? dot(l, d) : inv * dot(l, d), third = ((inv * inv) * inv) * dot(g, f);
            *first = float2(one.h, one.l);
            g3[uint(t) * uint(rows) + uint(node)] = float2(third.h, third.l);
        }
        // The next pass overwrites both the harmonics and the rows.
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Patch first + threadgroup. offsets(patches+1) are zero-based prefix sums of
// the targets per patch. In: tx(2,3,pairs) local targets, sx and ds(2,3,rows)
// local edge nodes and tangents, h(2,rows,256) edge harmonics and a(8,136)
// the fit, per patch. Out: g1 and g3(2,rows,pairs), gas(2,pairs) and, with
// call.field, f0(2,rows,3,pairs), the field before its contraction with
// b/R^3. work holds call.stride + TILE*800 pairs per threadgroup of the
// dispatch: the contracted fit, then the translated rows of a pass.
kernel void fused(const device Group *table [[buffer(0)]], const device int *ranges [[buffer(1)]],
                  const device Weight *weights [[buffer(2)]], const device float4 *rec [[buffer(3)]],
                  const device int *offsets [[buffer(4)]], const device float2 *tx [[buffer(5)]],
                  const device float2 *sx [[buffer(6)]], const device float2 *ds [[buffer(7)]],
                  const device float2 *harmonics [[buffer(8)]], const device float *fit [[buffer(9)]],
                  device float2 *work [[buffer(10)]], device float2 *g1 [[buffer(11)]],
                  device float2 *g3 [[buffer(12)]], device float2 *gas [[buffer(13)]],
                  constant Fused &call [[buffer(14)]], device float2 *f0 [[buffer(15)]],
                  uint block [[threadgroup_position_in_grid]],
                  uint thread_id [[thread_index_in_threadgroup]])
{
    // The fit's contraction is read once for all targets of a pass, so a pass
    // takes as many targets as their displacement harmonics fit here.
    threadgroup Pair H[TILE * modes];
    const int i = int(thread_id), rows = call.rows;
    const uint patch = uint(call.first) + block;
    const int start = offsets[patch], end = offsets[patch + 1];
    if (start == end) return;
    device float2 *w = work + block * uint(call.stride + TILE * groups * 32);
    contract(ranges, weights, fit + patch * uint(8 * n), w, call.stride, i);
    project_targets<0>(table, rec, w, w + call.stride, harmonics + patch * uint(modes * rows), nullptr, tx,
                       sx + patch * uint(3 * rows), ds + patch * uint(3 * rows), g1, g3, gas, f0, call.field != 0,
                       rows, start, end, H, i);
}

// The SLP's two fields, each at all targets of the patch. h is (2,rows,288)
// and a (8,136,2), g first, per patch; g1, g3 and gas take both fields'
// contributions and so does f0(2,rows,3,pairs), with call.field, the field
// on 1/R^3. work holds call.stride + TILE*896 pairs per threadgroup.
kernel void fused_slp(const device Group *table [[buffer(0)]], const device int *ranges [[buffer(1)]],
                      const device Weight *weights [[buffer(2)]], const device float4 *rec [[buffer(3)]],
                      const device int *offsets [[buffer(4)]], const device float2 *tx [[buffer(5)]],
                      const device float2 *sx [[buffer(6)]], const device float2 *ds [[buffer(7)]],
                      const device float2 *harmonics [[buffer(8)]], const device float *fit [[buffer(9)]],
                      device float2 *work [[buffer(10)]], device float2 *g1 [[buffer(11)]],
                      device float2 *g3 [[buffer(12)]], device float2 *gas [[buffer(13)]],
                      constant Fused &call [[buffer(14)]], device float2 *f0 [[buffer(15)]],
                      uint block [[threadgroup_position_in_grid]],
                      uint thread_id [[thread_index_in_threadgroup]])
{
    threadgroup Pair H[TILE * (slp_modes + 1)];
    const int i = int(thread_id), rows = call.rows;
    const uint patch = uint(call.first) + block;
    const int start = offsets[patch], end = offsets[patch + 1];
    if (start == end) return;
    device float2 *w = work + block * uint(call.stride + TILE * slp_grad), *B = w + call.stride;
    contract(ranges, weights, fit + patch * uint(16 * n), w, call.stride, i);
    const device float2 *h = harmonics + patch * uint(slp_modes * rows);
    const device float2 *pos = sx + patch * uint(3 * rows), *tangent = ds + patch * uint(3 * rows);
    project_targets<1>(table, rec, w, B, h, nullptr, tx, pos, tangent, g1, g3, gas, f0, call.field != 0, rows, start, end,
                       H, i);
    project_targets<2>(table, rec, w, B, h, nullptr, tx, pos, tangent, g1, g3, gas, nullptr, false, rows, start, end,
                       H, i);
}

// SLPn: the four fields of the fit d at each edge node of each target, for
// the close sum to contract. h is (2,rows,256) and a (8,136) per patch, as
// the DLP's; fields(2,4,rows,pairs) and linear(2,4,pairs), which holds lx, ly,
// lz and gas, are in the patch frame. work holds call.stride + TILE*1024
// pairs per threadgroup.
kernel void fused_slpn(const device Group *table [[buffer(0)]], const device int *ranges [[buffer(1)]],
                       const device Weight *weights [[buffer(2)]], const device float4 *rec [[buffer(3)]],
                       const device int *offsets [[buffer(4)]], const device float2 *tx [[buffer(5)]],
                       const device float2 *harmonics [[buffer(8)]], const device float *fit [[buffer(9)]],
                       device float2 *work [[buffer(10)]], device float2 *fields [[buffer(11)]],
                       device float2 *linear [[buffer(13)]], constant Fused &call [[buffer(14)]],
                       uint block [[threadgroup_position_in_grid]],
                       uint thread_id [[thread_index_in_threadgroup]])
{
    threadgroup Pair H[TILE * modes];
    const int i = int(thread_id), rows = call.rows;
    const uint patch = uint(call.first) + block;
    const int start = offsets[patch], end = offsets[patch + 1];
    if (start == end) return;
    device float2 *w = work + block * uint(call.stride + TILE * slpn_fields);
    contract(ranges, weights, fit + patch * uint(8 * n), w, call.stride, i);
    project_targets<3>(table, rec, w, w + call.stride, harmonics + patch * uint(modes * rows), nullptr, tx, nullptr,
                       nullptr, fields, nullptr, linear, nullptr, false, rows, start, end, H, i);
}

// DLPn, the DLP's target gradient, with the DLP's tables and arguments: the
// translated fit's field at each edge node, then the same translation of the
// displacement harmonics weighted by degree + 1, which serves the field's
// three target derivatives. field and dot(2,3,rows,pairs) are F and b.F_c,
// and linear(2,4,0:3,pairs) is lx, ly, lz and gas of the fit and of its three
// derivatives, in the patch frame, for the close sum to contract. terms are
// the gradients' and gradient holds 3*255*rows pairs per threadgroup; work is
// the DLP's. With call.field, slot(3,pairs) and cubic(2,3,order,slots) are
// the projection of qa16_metal_fused_bind_cubic.
kernel void fused_dlpn(const device Group *table [[buffer(0)]], const device int *ranges [[buffer(1)]],
                       const device Weight *weights [[buffer(2)]], const device float4 *rec [[buffer(3)]],
                       const device int *offsets [[buffer(4)]], const device float2 *tx [[buffer(5)]],
                       const device float2 *sx [[buffer(6)]], const device float2 *ds [[buffer(7)]],
                       const device float2 *harmonics [[buffer(8)]], const device float *fit [[buffer(9)]],
                       device float2 *work [[buffer(10)]], device float2 *field [[buffer(11)]],
                       device float2 *dot [[buffer(12)]], device float2 *linear [[buffer(13)]],
                       constant Fused &call [[buffer(14)]], const device Weight *terms [[buffer(15)]],
                       device float2 *gradient [[buffer(16)]],
                       const device int *slot [[buffer(17)]], const device float2 *cubic [[buffer(18)]],
                       uint block [[threadgroup_position_in_grid]],
                       uint thread_id [[thread_index_in_threadgroup]])
{
    threadgroup Pair H[TILE * modes];
    const int i = int(thread_id), rows = call.rows;
    const uint patch = uint(call.first) + block;
    const int start = offsets[patch], end = offsets[patch + 1];
    if (start == end) return;
    device float2 *w = work + block * uint(call.stride + TILE * groups * 32), *B = w + call.stride;
    device float2 *G = gradient + block * uint(3 * (modes - 1) * rows);
    const device float2 *h = harmonics + patch * uint(modes * rows);
    const device float2 *pos = sx + patch * uint(3 * rows), *tangent = ds + patch * uint(3 * rows);
    contract(ranges, weights, fit + patch * uint(8 * n), w, call.stride, i);
    gradients(terms, h, G, rows, i);
    project_targets<4>(table, rec, w, B, h, G, tx, pos, tangent, field, dot, linear, nullptr, false, rows, start, end,
                       H, i);
    project_targets<5>(table, rec, w, B, h, G, tx, pos, tangent, field, dot, linear, nullptr, false, rows, start, end,
                       H, i, call.field ? slot : nullptr, cubic);
}

// Stokes: SLPn's fields of four fits of a patch, combined target by target,
// after combined_edges of src/linux_cuda/edges_vr16_forward.cuh. w holds
// the four contracted fits, stride apart, and factors(2,4,pairs) the weight
// of each fit at each target. Without joint, fields(2,4,rows,pairs) and
// linear(2,4,pairs) are those of the weighted sum of the four translated
// fits. With joint there are four of each, pitch pairs apart: those of fits
// 0, 1 and 2 alone, then the weighted sum's. B holds the rows of a pass, set
// by set.
template <bool joint>
static inline void combine_targets(const device Group *table, const device float4 *rec, const device float2 *w,
                                   int stride, device float2 *B, const device float2 *h, const device float2 *tx,
                                   const device float2 *factors, device float2 *fields, device float2 *linear,
                                   uint pitch, int rows, int start, int end, threadgroup Pair *H, int i)
{
    const int top = 15, lanes = top + 1, depth = modes, width = slpn_fields, columns = modes - 1;
    const int sets = joint ? 4 : 1;
    const Pair zero = {0, 0};
    for (int j = start; j < end; j += TILE) {
        for (int e = i; e < lanes * TILE; e += FUSED_THREADS) {
            const int t = j + e / lanes;
            displacement(load(tx + 3 * (t < end ? t : j)), rec, e % lanes, top, false, H + (e / lanes) * depth);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // One thread per row of the translation: each fit's row at the
        // targets of the pass, then their weighted sum.
        for (int r = i; r < width; r += FUSED_THREADS) {
            const Group range = table[r / 32];
            Pair combined[TILE];
            for (int s = 0; s < TILE; ++s) combined[s] = zero;
            for (int f = 0; f < 4; ++f) {
                const device float2 *v = w + f * stride + range.offset + r % 32;
                Pair sum[TILE];
                for (int s = 0; s < TILE; ++s) sum[s] = zero;
                for (int k = 0; k < range.count; ++k) {
                    const float2 c = v[32 * k];
                    for (int s = 0; s < TILE; ++s) sum[s] = accumulate(sum[s], H[s * depth + k], Pair{c.x, c.y});
                }
                for (int s = 0; s < TILE; ++s) {
                    const Pair value = quick(sum[s].h, sum[s].l);
                    if (joint && f < 3) B[(f * TILE + s) * width + r] = float2(value.h, value.l);
                    const float2 scale = factors[4 * (j + s < end ? j + s : j) + f];
                    combined[s] = combined[s] + Pair{scale.x, scale.y} * value;
                }
            }
            for (int s = 0; s < TILE; ++s)
                B[((sets - 1) * TILE + s) * width + r] = float2(combined[s].h, combined[s].l);
        }
        threadgroup_barrier(mem_flags::mem_device);
        // One thread per set, target and edge node projects the fields, then
        // one per set, target and linear term sums its rows again.
        for (int e = i; e < sets * TILE * (rows + 4); e += FUSED_THREADS) {
            const int set = e / (TILE * (rows + 4)), rest = e % (TILE * (rows + 4));
            if (rest >= TILE * rows) {
                const int s = (rest - TILE * rows) / 4, r = (rest - TILE * rows) % 4, t = j + s;
                if (t >= end) continue;
                Pair value;
                if (set + 1 < sets) {
                    value = single_row(table, w + set * stride, H + s * depth, r);
                } else {
                    Sum all = {0, 0, 0};
                    for (int f = 0; f < 4; ++f) {
                        const float2 scale = factors[4 * t + f];
                        all = accumulate(all, Pair{scale.x, scale.y}, single_row(table, w + f * stride, H + s * depth, r));
                    }
                    const Pair total = sum(all.h, all.l);
                    value = Pair{total.h, total.l + all.e};
                }
                linear[4 * (uint(set) * pitch + uint(t)) + uint(r)] = float2(value.h, value.l);
                continue;
            }
            const int s = rest / rows, node = rest % rows, t = j + s;
            if (t >= end) continue;
            const device float2 *b = B + (set * TILE + s) * width;
            Pair f[4] = {zero, zero, zero, zero};
            for (int k = columns - 1; k >= 0; --k) {
                const float2 q = h[rows * k + node];
                for (int c = 0; c < 4; ++c) {
                    const float2 x = b[4 + 4 * k + c];
                    f[c] = accumulate(f[c], Pair{q.x, q.y}, Pair{x.x, x.y});
                }
            }
            device float2 *out = fields + 4 * ((uint(set) * pitch + uint(t)) * uint(rows) + uint(node));
            for (int c = 0; c < 4; ++c) {
                const Pair value = quick(f[c].h, f[c].l);
                out[c] = float2(value.h, value.l);
            }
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
// harmonics and outputs, with a(8,136,patches,4), the four fits one after the
// other, and factors(2,4,pairs). work holds 4*call.stride + TILE*1024 pairs
// per threadgroup: the contracted fits, then the rows of a pass.
kernel void fused_combine(const device Group *table [[buffer(0)]], const device int *ranges [[buffer(1)]],
                          const device Weight *weights [[buffer(2)]], const device float4 *rec [[buffer(3)]],
                          const device int *offsets [[buffer(4)]], const device float2 *tx [[buffer(5)]],
                          const device float2 *harmonics [[buffer(8)]], const device float *fit [[buffer(9)]],
                          device float2 *work [[buffer(10)]], device float2 *fields [[buffer(11)]],
                          const device float2 *factors [[buffer(12)]], device float2 *linear [[buffer(13)]],
                          constant Combine &call [[buffer(14)]],
                          uint block [[threadgroup_position_in_grid]],
                          uint thread_id [[thread_index_in_threadgroup]])
{
    threadgroup Pair H[TILE * modes];
    const int i = int(thread_id), rows = call.rows;
    const uint patch = uint(call.first) + block;
    const int start = offsets[patch], end = offsets[patch + 1];
    if (start == end) return;
    device float2 *w = work + block * uint(4 * call.stride + TILE * slpn_fields);
    for (int f = 0; f < 4; ++f)
        contract(ranges, weights, fit + (uint(f) * uint(call.patches) + patch) * uint(8 * n), w + f * call.stride,
                 call.stride, i);
    combine_targets<false>(table, rec, w, call.stride, w + 4 * call.stride, harmonics + patch * uint(modes * rows),
                           tx, factors, fields, linear, 0, rows, start, end, H, i);
}

// The same translation with four outputs, call.pitch pairs apart in
// fields(2,4,rows,pitch,4) and linear(2,4,pitch,4): fits 0, 1 and 2 projected
// alone, then the weighted sum of all four. work holds
// 4*call.stride + 4*TILE*1024 pairs per threadgroup.
kernel void fused_components(const device Group *table [[buffer(0)]], const device int *ranges [[buffer(1)]],
                             const device Weight *weights [[buffer(2)]], const device float4 *rec [[buffer(3)]],
                             const device int *offsets [[buffer(4)]], const device float2 *tx [[buffer(5)]],
                             const device float2 *harmonics [[buffer(8)]], const device float *fit [[buffer(9)]],
                             device float2 *work [[buffer(10)]], device float2 *fields [[buffer(11)]],
                             const device float2 *factors [[buffer(12)]], device float2 *linear [[buffer(13)]],
                             constant Combine &call [[buffer(14)]],
                             uint block [[threadgroup_position_in_grid]],
                             uint thread_id [[thread_index_in_threadgroup]])
{
    threadgroup Pair H[TILE * modes];
    const int i = int(thread_id), rows = call.rows;
    const uint patch = uint(call.first) + block;
    const int start = offsets[patch], end = offsets[patch + 1];
    if (start == end) return;
    device float2 *w = work + block * uint(4 * call.stride + 4 * TILE * slpn_fields);
    for (int f = 0; f < 4; ++f)
        contract(ranges, weights, fit + (uint(f) * uint(call.patches) + patch) * uint(8 * n), w + f * call.stride,
                 call.stride, i);
    combine_targets<true>(table, rec, w, call.stride, w + 4 * call.stride, harmonics + patch * uint(modes * rows),
                          tx, factors, fields, linear, call.pitch, rows, start, end, H, i);
}
// The transpose of the fused kernels in float pairs, after
// qa16_lap3ddlp_edge_translate_r64 and its SLP and DLPn siblings: from weights on the translated field at each edge node to a row of
// the layer's matrix, the weights of the density at the patch's 136 nodes. A
// kernel that depends on both the target and the source node, as the
// Helmholtz phase does, multiplies the row before the sum over the nodes.
// Compiled after edges_vr16.metal.
//
// For each target: the edge harmonics times the weights give one weight a row
// of the composed translation; the transposed edge derivative turns those into
// weights of the translated coefficients; and the transposed translation turns
// these into the moments, a quaternion for each of the fit. The moments times
// the patch's fits of a smooth basis of densities, solved once, give the row on
// that basis, and the inverse of its values at the nodes gives the row. Fits of
// the 136 unit densities would give the row at once, but the fits of a rough
// density are large and cancel, which loses up to ten digits.
// Every step is over targets, one a threadgroup, whatever their patches: a
// threadgroup a patch leaves most of the device idle. The entries of the
// translation are sorted for the same reason, so that the threads of a SIMD
// group have about as many each and read adjacent ones.
constant int coefficients = 8 * 153;

struct Backward {
    int first, rows, base, patches;
};

// The layers: the scalar DLP, the SLP with both its fits, SLPn, whose moments
// are the DLP's, and DLPn, with the moments of its three components after the
// scalar DLP's.
enum { backward_dlp, backward_slp, backward_slpn, backward_dlpn };

// The patch of target t of a call.
static inline uint patch_of(const device int *offsets, Backward call, int t)
{
    uint low = uint(call.first), high = low + uint(call.patches);
    while (high - low > 1) {
        const uint middle = (low + high) / 2;
        if (offsets[middle] <= t) low = middle;
        else high = middle;
    }
    return low;
}

// The weights of target j's translated coefficients: its edge weights times the
// patch's edge harmonics, then the transposed edge derivative. W holds the
// weights of the composed rows of every set. Out: q(8,copies,rows of the
// coefficients,m), a row a real or imaginary part of the four components, high
// parts then low parts.
template <int layer>
static inline void coefficients_of_target(const device int *edge_ranges, const device Weight *edge,
                                          const device int *offsets, const device float2 *harmonics,
                                          const device float2 *weights, const device float2 *linear, device float *q,
                                          Backward call, uint j, int i, threadgroup Pair *W)
{
    const bool slp = layer == backward_slp;
    const int sets = layer == backward_dlpn ? 4 : slp ? 2 : 1, copies = layer == backward_dlpn ? 4 : 1;
    const int inputs = coefficients * (slp ? 2 : 1), columns = slp ? slp_modes : modes - 1, rows = call.rows;
    const int stride = slp ? slp_grad : fields;
    const device float2 *h = harmonics + patch_of(offsets, call, call.base + int(j)) * uint((columns + !slp) * rows);
    const device float2 *w = weights + 3 * (j * uint(sets * rows));
    // One thread per edge harmonic. The SLP's second set takes the first 255.
    for (int k = i; k < columns; k += COEFFICIENT_THREADS) {
        Pair x[3 * sets];
        for (int c = 0; c < 3 * sets; ++c) x[c] = Pair{0, 0};
        for (int node = 0; node < rows; ++node) {
            const float2 a = h[rows * k + node];
            for (int set = 0; set < sets; ++set)
                for (int c = 0; c < 3; ++c) {
                    const float2 v = w[3 * (rows * set + node) + c];
                    x[3 * set + c] = accumulate(x[3 * set + c], Pair{a.x, a.y}, Pair{v.x, v.y});
                }
        }
        for (int set = 0; set < (slp && k >= modes - 1 ? 1 : sets); ++set)
            for (int c = 0; c < 3; ++c) W[set * stride + 4 + 3 * k + c] = quick(x[3 * set + c].h, x[3 * set + c].l);
    }
    for (int e = i; e < 4 * sets; e += COEFFICIENT_THREADS) {
        const float2 v = linear[4 * j * uint(sets) + uint(e)];
        W[e / 4 * stride + e % 4] = Pair{v.x, v.y};
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // One thread per translated coefficient. The SLP's second fit takes both
    // sets' weights.
    for (int k = i; k < inputs; k += COEFFICIENT_THREADS) {
        Pair v[copies];
        for (int c = 0; c < copies; ++c) v[c] = Pair{0, 0};
        for (int a = edge_ranges[k]; a < edge_ranges[k + 1]; ++a) {
            const Weight f = edge[a];
            for (int c = 0; c < copies; ++c) v[c] = accumulate(v[c], Pair{f.h, f.l}, W[c * fields + f.input]);
        }
        const uint row = uint(2 * (k / 8) + k % 2);
        device float *out = q + 8 * (uint(copies) * (uint(inputs / 4) * j + row)) + k % 8 / 2;
        for (int c = 0; c < copies; ++c) {
            const Pair r = quick(v[c].h, v[c].l);
            out[8 * c] = r.h;
            out[8 * c + 4] = r.l;
        }
    }
}

#define COEFFICIENTS_KERNEL(name, layer, length)                                                             \
    kernel void name(const device int *edge_ranges [[buffer(0)]], const device Weight *edge [[buffer(1)]],   \
                     const device int *offsets [[buffer(2)]], const device float2 *h [[buffer(3)]],          \
                     const device float2 *weights [[buffer(4)]], const device float2 *linear [[buffer(5)]],  \
                     device float *q [[buffer(6)]], constant Backward &call [[buffer(7)]],                   \
                     uint j [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]])        \
    {                                                                                                        \
        threadgroup Pair W[length];                                                                          \
        coefficients_of_target<layer>(edge_ranges, edge, offsets, h, weights, linear, q, call, j, int(i), W); \
    }

COEFFICIENTS_KERNEL(backward_coefficients_dlp, backward_dlp, fields)
COEFFICIENTS_KERNEL(backward_coefficients_slp, backward_slp, slp_grad + fields)
COEFFICIENTS_KERNEL(backward_coefficients_dlpn, backward_dlpn, 4 * fields)

// The terms of a quaternion of the fit that read one row of q: a displacement
// harmonic in the high half of input, or two, each with its factor.
struct Term {
    int input, second;
    float h, l, second_h, second_l;
};

// Target j's moments: the translation in transpose. It acts alike on the four
// components, up to the sign of the first. slices(2,s) are the first entry and
// the length of 32 quaternions, whose terms lie side by side, and order(k) says
// which quaternion of the fits lane k has. Out: moments(8,136,fits,copies,m),
// high parts (real, i, j, k) then low parts.
template <int layer>
static inline void moments_of_target(const device int *slices, const device Term *terms, const device int *order,
                                     const device float4 *rec, const device Weight *gradient, const device float2 *tx,
                                     const device float4 *q, device float4 *moments, Backward call, uint j, int i,
                                     threadgroup Pair *H, threadgroup Pair *G)
{
    const bool slp = layer == backward_slp, dlpn = layer == backward_dlpn;
    const int copies = dlpn ? 4 : 1, outputs = n * (slp ? 2 : 1), top = slp ? 16 : 15;
    for (int p = i; p <= top; p += MOMENT_THREADS) displacement(load(tx + 3 * (uint(call.base) + j)), rec, p, top, false, H);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (dlpn) {
        // The harmonics of the displacement differentiated by the target.
        for (int k = i; k < 3 * modes; k += MOMENT_THREADS) {
            const device Weight *g = gradient + 2 * k;
            G[k] = Pair{g[0].h, g[0].l} * H[g[0].input] + Pair{g[1].h, g[1].l} * H[g[1].input];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    q += j * uint(2 * copies * (slp ? 2 : 1) * coefficients / 4);
    for (int k = i; k < outputs; k += MOMENT_THREADS) {
        const device Term *term = terms + slices[2 * (k / 32)] + k % 32;
        Quaternion m[copies];
        for (int c = 0; c < copies; ++c) m[c] = Quaternion{float4(0), float4(0)};
        for (int a = 0; a < slices[2 * (k / 32) + 1]; ++a, term += 32) {
            const Term v = *term;
            const int mode = v.input >> 16;
            const Pair f = {v.h, v.l}, s = {v.second_h, v.second_l};
            const device float4 *z = q + 2 * copies * (v.input & 0xffff);
            const Pair g = accumulate(f * H[mode], s, H[v.second]);
            const float4 zh = z[0], zl = z[1];
            m[0] = accumulate(m[0], g.h, g.l, zh, zl);
            for (int c = 1; c < copies; ++c) {
                const threadgroup Pair *d = G + (c - 1) * modes;
                const Pair b = accumulate(f * d[mode], s, d[v.second]);
                m[c] = accumulate(m[c], g.h, g.l, z[2 * c], z[2 * c + 1]);
                m[c] = accumulate(m[c], b.h, b.l, zh, zl);
            }
        }
        const float4 sign = float4(1, -1, -1, -1);
        for (int c = 0; c < copies; ++c) {
            device float4 *M = moments + 2 * (uint(outputs) * (uint(copies) * j + uint(c)) + uint(order[k]));
            const Quaternion v = norm(m[c]);
            M[0] = sign * v.h;
            M[1] = sign * v.l;
        }
    }
}

#define MOMENTS_KERNEL(name, layer, length, gradients)                                                       \
    kernel void name(const device int *slices [[buffer(0)]], const device Term *terms [[buffer(1)]],         \
                     const device int *order [[buffer(2)]], const device float4 *rec [[buffer(3)]],          \
                     const device Weight *gradient [[buffer(4)]], const device float2 *tx [[buffer(5)]],     \
                     const device float4 *q [[buffer(6)]], device float4 *moments [[buffer(7)]],             \
                     constant Backward &call [[buffer(8)]], uint j [[threadgroup_position_in_grid]],         \
                     uint i [[thread_index_in_threadgroup]])                                                 \
    {                                                                                                        \
        threadgroup Pair H[length], G[gradients];                                                            \
        moments_of_target<layer>(slices, terms, order, rec, gradient, tx, q, moments, call, j, int(i), H, G); \
    }

MOMENTS_KERNEL(backward_moments_dlp, backward_dlp, modes, 1)
MOMENTS_KERNEL(backward_moments_slp, backward_slp, slp_modes + 1, 1)
MOMENTS_KERNEL(backward_moments_dlpn, backward_dlpn, modes, 3 * modes)

// The fits of a basis of densities and the rows from them, in float pairs.
// Compiled in fit_vr16.metal's library, whose quaternions, factor
// and products it uses. The host supplies SOLVE_THREADS and BATCH, and above
// COEFFICIENT_THREADS and MOMENT_THREADS, a multiple of 32.

// Y = Q^-1 Y for count right-hand sides in threadgroup memory, with the patch's
// factor P*Q^H=L*U: U^-H and then L^-H, a row of U or L a step, and P^T. The
// threads share out the rows of all the sides. Normalise after every update: low
// parts left to grow cost the DLPn's fits of high modes a factor of about five.
static inline void solve_modes(const device float4 *lu, const device int *pivots, threadgroup Quaternion (*Y)[n],
                               uint count, uint t)
{
    // Row -1 stands for the first step, which has nothing to subtract.
    for (int j = -1; j < n - 1; ++j) {
        for (uint e = t; e < (j < 0 ? 1 : uint(n - 1 - j)) * BATCH; e += SOLVE_THREADS) {
            const uint k = e % BATCH;
            const int i = j + 1 + int(e / BATCH);
            if (k >= count) continue;
            Quaternion v = Y[k][i];
            if (j >= 0) v = add_product(v, conjugate(load(lu, j, i)), negative(Y[k][j]));
            if (i == j + 1) {
                const Quaternion p = load(lu, i, i);
                const float4 m = fabs(p.h);
                const float scale = column_scale(max(max(m.x, m.y), max(m.z, m.w)));
                v = scaled(add_product(Quaternion{float4(0), float4(0)}, inverse(conjugate(scaled(p, scale))), norm(v)),
                           scale);
            }
            Y[k][i] = norm(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int j = n - 1; j > 0; --j) {
        for (uint e = t; e < uint(j) * BATCH; e += SOLVE_THREADS) {
            const uint k = e % BATCH;
            const int i = j - 1 - int(e / BATCH);
            if (k >= count) continue;
            Y[k][i] = norm(add_product(Y[k][i], conjugate(load(lu, j, i)), negative(Y[k][j])));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint k = t; k < count; k += SOLVE_THREADS)
        for (int j = n - 1; j >= 0; --j) {
            const int p = pivots[j] - 1;
            const Quaternion v = Y[k][j];
            Y[k][j] = Y[k][p];
            Y[k][p] = v;
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// The fits of the densities values(2,136,136), one a column: a threadgroup takes
// BATCH of them on one patch. Q*d=s with s the density in the real part or, for
// the SLP and SLPn, [0,v] times it with v the node's unit normal in the patch
// frame. The SLP also fits Q*g=-fm*d. lu, pivots, normal, frame and fm are the
// patch setup's. Out: fits(8,136,136,sets,patches) for this call's patches, d or
// the SLP's g and then d, in the order of its moments.
template <int layer>
static inline void fits_of_modes(const device float2 *values, const device float4 *lu, const device int *pivots,
                                 const device float2 *normal, const device float2 *frame, const device float2 *fm,
                                 device float4 *fits, Backward call, uint2 group, uint t, threadgroup Quaternion (*Y)[n])
{
    const bool slp = layer == backward_slp, turned = slp || layer == backward_slpn;
    const uint patch = uint(call.first) + group.x, first = group.y * BATCH, count = min(uint(BATCH), uint(n) - first);
    lu += patch * uint(2 * n * n);
    pivots += patch * uint(n);
    normal += 3 * patch * uint(n);
    frame += 13 * patch;
    fm += slp ? patch * uint(n * n) : 0;
    fits += group.x * uint(2 * n * n) * (slp ? 2 : 1);
    device float4 *d = fits + (slp ? 2 * n * n : 0);
    for (uint e = t; e < uint(n) * BATCH; e += SOLVE_THREADS) {
        const uint k = e % BATCH, i = e / BATCH;
        if (k >= count) continue;
        const float2 value = values[uint(n) * (first + k) + i];
        Quaternion s = {float4(value.x, 0, 0, 0), float4(value.y, 0, 0, 0)};
        if (turned) {
            const device float2 *u = normal + 3 * i;
            Pair v[3];
            for (uint r = 0; r < 3; ++r)
                v[r] = Pair{value.x, value.y} * (Pair{frame[r].x, frame[r].y} * Pair{u[0].x, u[0].y} +
                                                 Pair{frame[r + 3].x, frame[r + 3].y} * Pair{u[1].x, u[1].y} +
                                                 Pair{frame[r + 6].x, frame[r + 6].y} * Pair{u[2].x, u[2].y});
            s = Quaternion{float4(0, v[0].h, v[1].h, v[2].h), float4(0, v[0].l, v[1].l, v[2].l)};
        }
        Y[k][i] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    solve_modes(lu, pivots, Y, count, t);
    for (uint e = t; e < uint(n) * BATCH; e += SOLVE_THREADS)
        if (e % BATCH < count) store(d, int(first + e % BATCH), int(e / BATCH), Y[e % BATCH][e / BATCH]);
    if (!slp) return;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (uint e = t; e < uint(n) * BATCH; e += SOLVE_THREADS) {
        const uint k = e % BATCH, i = e / BATCH;
        if (k >= count) continue;
        Quaternion s = {float4(0), float4(0)};
        for (int j = 0; j < n; ++j) {
            const float2 h = fm[uint(j * n) + i];
            const Quaternion a = load(d, int(first + k), j);
            s = accumulate(s, -h.x, -h.y, a.h, a.l);
        }
        Y[k][i] = norm(s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    solve_modes(lu, pivots, Y, count, t);
    for (uint e = t; e < uint(n) * BATCH; e += SOLVE_THREADS)
        if (e % BATCH < count) store(fits, int(first + e % BATCH), int(e / BATCH), Y[e % BATCH][e / BATCH]);
}

#define FITS_KERNEL(name, layer)                                                                             \
    kernel void name(const device float2 *values [[buffer(0)]], const device float4 *lu [[buffer(1)]],       \
                     const device int *pivots [[buffer(2)]], const device float2 *normal [[buffer(3)]],      \
                     const device float2 *frame [[buffer(4)]], const device float2 *fm [[buffer(5)]],        \
                     device float4 *fits [[buffer(6)]], constant Backward &call [[buffer(7)]],               \
                     uint2 group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]])   \
    {                                                                                                        \
        threadgroup Quaternion Y[BATCH][n];                                                                  \
        fits_of_modes<layer>(values, lu, pivots, normal, frame, fm, fits, call, group, t, Y);                \
    }

// DLPn's fits are the DLP's.
FITS_KERNEL(backward_fits_dlp, backward_dlp)
FITS_KERNEL(backward_fits_slp, backward_slp)
FITS_KERNEL(backward_fits_slpn, backward_slpn)

// s + a*b lane by lane, for four pairs each.
static inline Quaternion accumulate(Quaternion s, Quaternion a, Quaternion b)
{
    const float4 p = a.h * b.h, low = fma(a.h, b.h, -p) + fma(a.h, b.l, a.l * b.h);
    const float4 t = s.h + p, v = t - s.h;
    return Quaternion{t, s.l + (((s.h - (t - v)) + (p - v)) + low)};
}

// s + the vector part of conj(a)*b, in the last three lanes.
static inline Quaternion accumulate_vector(Quaternion s, Quaternion a, Quaternion b)
{
    s = accumulate(s, a.h.x, a.l.x, b.h, b.l);
    s = accumulate(s, Quaternion{-a.h, -a.l}, Quaternion{b.h.xxxx, b.l.xxxx});
    s = accumulate(s, Quaternion{-a.h.xzwy, -a.l.xzwy}, Quaternion{b.h.xwyz, b.l.xwyz});
    return accumulate(s, Quaternion{a.h.xwyz, a.l.xwyz}, Quaternion{b.h.xzwy, b.l.xzwy});
}

// The rows from the moments M and the fits. A target's functional of the fit a
// is Re(M^H*a), SLPn's the vector part of M^H*a, and the SLP's the sum of those
// of g and d. On the fits of the basis it gives the row on the basis, and the
// inverse(2,136,136) of values, a column a node, takes that to the nodes. A
// threadgroup owns a target. Thread m takes the fit of density m and then node m.
template <int layer>
static inline void rows_of_target(const device int *offsets, const device float4 *moments, const device float4 *fits,
                                  const device float2 *inverse, device float2 *result, Backward call, uint j, uint t,
                                  threadgroup Pair *modal)
{
    const bool slp = layer == backward_slp, slpn = layer == backward_slpn;
    const uint sets = slp ? 2 : 1, copies = layer == backward_dlpn ? 4 : 1, parts = slpn ? 3 : copies;
    const uint patch = patch_of(offsets, call, call.base + int(j)) - uint(call.first);
    fits += patch * uint(2 * n * n) * sets;
    moments += j * uint(2 * n) * (sets * copies);
    if (t < uint(n)) {
        Quaternion s[copies];
        for (uint k = 0; k < copies; ++k) s[k] = Quaternion{float4(0), float4(0)};
        for (uint set = 0; set < sets; ++set)
            for (int i = 0; i < n; ++i) {
                const Quaternion d = load(fits + uint(2 * n * n) * set, int(t), i);
                for (uint k = 0; k < copies; ++k) {
                    const Quaternion y = load(moments, int(k + set), i);
                    s[k] = slpn ? accumulate_vector(s[k], y, d) : accumulate(s[k], y, d);
                }
            }
        for (uint k = 0; k < copies; ++k) {
            const Quaternion v = norm(s[k]);
            if (slpn)
                for (uint r = 0; r < 3; ++r) modal[uint(n) * r + t] = Pair{v.h[r + 1], v.l[r + 1]};
            else
                modal[uint(n) * k + t] = (Pair{v.h.x, v.l.x} + Pair{v.h.y, v.l.y}) + (Pair{v.h.z, v.l.z} + Pair{v.h.w, v.l.w});
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < uint(n)) {
        Pair x[parts];
        for (uint k = 0; k < parts; ++k) x[k] = Pair{0, 0};
        for (uint m = 0; m < uint(n); ++m) {
            const float2 u = inverse[uint(n) * t + m];
            for (uint k = 0; k < parts; ++k) x[k] = accumulate(x[k], modal[uint(n) * k + m], Pair{u.x, u.y});
        }
        for (uint k = 0; k < parts; ++k) {
            const Pair v = quick(x[k].h, x[k].l);
            result[uint(n) * (parts * j + k) + t] = float2(v.h, v.l);
        }
    }
}

#define ROWS_KERNEL(name, layer, parts)                                                                      \
    kernel void name(const device int *offsets [[buffer(0)]], const device float4 *moments [[buffer(1)]],    \
                     const device float4 *fits [[buffer(2)]], const device float2 *inverse [[buffer(3)]],    \
                     device float2 *result [[buffer(4)]], constant Backward &call [[buffer(5)]],             \
                     uint j [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]])        \
    {                                                                                                        \
        threadgroup Pair modal[parts * n];                                                                   \
        rows_of_target<layer>(offsets, moments, fits, inverse, result, call, j, t, modal);                   \
    }

ROWS_KERNEL(backward_rows_dlp, backward_dlp, 1)
ROWS_KERNEL(backward_rows_slp, backward_slp, 1)
ROWS_KERNEL(backward_rows_slpn, backward_slpn, 3)
ROWS_KERNEL(backward_rows_dlpn, backward_dlpn, 4)
