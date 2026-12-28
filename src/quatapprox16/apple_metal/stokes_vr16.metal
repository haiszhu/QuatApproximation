// The densities of the Stokes fits at order 16, after src/linux_cuda/rrq16_stokes.cu: steps 4 and 7 of the single layer, the
// double layer and their tractions. As the CUDA templates serve both precisions, this one source does: the host compiles it
// after linepot16's swap_vr16.metal with PAIRS defined, where a value is a float pair, or after rrq's rrq16_close_r32.metal,
// where it is a float, and it uses their arithmetic. The close sums of rrq16_stokes.metal come after it.
//
// A patch's arrays are in its packing frame, whose origin is the mean VR
// node, CUDA's center: a packed node is x - center and a packed target
// tx - center. The densities, the target normals and the results are in the
// caller's axes, which are the packing frame's. frame(13,patches) is the
// patch setup's: R by column, then c, then alpha.

#ifdef PAIRS
typedef Pair Real;
typedef float2 Stored;
// Floats in a fit's quaternion: its four high parts, then its four low parts.
constant int quaternion = 8;

static inline Pair real(float a)
{
    return Pair{a, 0};
}

static inline Pair value(float2 a)
{
    return Pair{a.x, a.y};
}

static inline void store(device float2 *p, Pair a)
{
    *p = float2(a.h, a.l);
}

static inline Pair inverse(Pair a)
{
    return reciprocal(a);
}

static inline Pair inverse_root(Pair a)
{
    return reciprocal(root(a));
}

static inline Pair part(const device float *a, int k)
{
    return Pair{a[k], a[k + 4]};
}

static inline void set_part(device float *a, int k, Pair v)
{
    a[k] = v.h;
    a[k + 4] = v.l;
}

// A pair's sum needs no compensation.
struct Sum {
    Pair value;
    void add(Pair x)
    {
        value = value + x;
    }
};

static inline Sum empty()
{
    return Sum{Pair{0, 0}};
}
#else
typedef float Real;
typedef float Stored;
constant int quaternion = 4;

static inline float real(float a)
{
    return a;
}

static inline float value(float a)
{
    return a;
}

static inline float load(const device float *p)
{
    return *p;
}

static inline void store(device float *p, float a)
{
    *p = a;
}

static inline float inverse(float a)
{
    return 1.0f / a;
}

static inline float inverse_root(float a)
{
    return 1.0f / sqrt(a);
}

static inline float part(const device float *a, int k)
{
    return a[k];
}

static inline void set_part(device float *a, int k, float v)
{
    a[k] = v;
}

static inline Sum empty()
{
    return Sum{0, 0};
}

static inline Complex operator*(float a, Complex b)
{
    return b * a;
}
#endif

struct Vec {
    Real x, y, z;
};

static inline Vec load3(const device Stored *v)
{
    return Vec{load(v), load(v + 1), load(v + 2)};
}

static inline void put(device Stored *v, Vec a)
{
    store(v, a.x);
    store(v + 1, a.y);
    store(v + 2, a.z);
}

static inline Vec operator+(Vec a, Vec b)
{
    return Vec{a.x + b.x, a.y + b.y, a.z + b.z};
}

static inline Vec operator-(Vec a, Vec b)
{
    return Vec{a.x - b.x, a.y - b.y, a.z - b.z};
}

static inline Vec operator*(Real k, Vec a)
{
    return Vec{k * a.x, k * a.y, k * a.z};
}

static inline Real dot(Vec a, Vec b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline Vec cross(Vec a, Vec b)
{
    return Vec{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

// R v.
static inline Vec rotate(const device Stored *R, Vec v)
{
    return v.x * load3(R) + v.y * load3(R + 3) + v.z * load3(R + 6);
}

// s along axis c.
static inline Vec along(int c, Real s)
{
    const Real none = real(0);
    return Vec{c == 0 ? s : none, c == 1 ? s : none, c == 2 ? s : none};
}

// What a kernel is called with, the host's struct call.
struct Call {
    int count;             // its nodes, pairs or samples
    int mode;              // a component, or the bit of S (1), D (2), Sn (4) or Dn (8)
    int order;             // the GL order
    int flag;              // contract_scalar: the SLP's scale. insert_component: project
    Stored two_pi, scale;  // 2 pi and 1/(4 pi)
};

// cudaMemcpy2D: rows of width floats, row i from src[first + i pitch] to
// dst[first + i pitch]. count is width times the rows.
struct Copy {
    uint count, width, src_first, src_pitch, dst_first, dst_pitch;
};

kernel void memcpy2d(const device float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                     constant Copy &copy [[buffer(2)]], uint i [[thread_position_in_grid]])
{
    if (i >= copy.count) return;
    const uint row = i / copy.width, k = i % copy.width;
    dst[copy.dst_first + row * copy.dst_pitch + k] = src[copy.src_first + row * copy.src_pitch + k];
}

// mu(136,patches), component mode of sigma(3,136,patches).
kernel void component(const device Stored *sigma [[buffer(0)]], device Stored *mu [[buffer(1)]],
                      constant Call &call [[buffer(2)]], uint i [[thread_position_in_grid]])
{
    if (i < uint(call.count)) mu[i] = sigma[3 * i + uint(call.mode)];
}

// mu = (x - center) . sigma, with sx(3,136,patches) packed.
kernel void centered_density(const device Stored *sx [[buffer(0)]], const device Stored *sigma [[buffer(1)]],
                             device Stored *mu [[buffer(2)]], constant Call &call [[buffer(3)]],
                             uint i [[thread_position_in_grid]])
{
    if (i < uint(call.count)) store(mu + i, dot(load3(sx + 3 * i), load3(sigma + 3 * i)));
}

// One set of translation coefficients a pair, weights(4,pairs): the first
// three multiply the Cartesian components' fits and the last the centred
// fit. xc is the packed target tx(3,pairs). Sn (mode 4) takes the target's
// normal a from tnx(3,targets) and ids(pairs): (a, -a.xc), and Dn (mode 8)
// (a, -2 a.xc). S and D take (-xc, 1).
kernel void combination(const device Stored *tx [[buffer(0)]], const device Stored *tnx [[buffer(1)]],
                        const device int *ids [[buffer(2)]], device Stored *weights [[buffer(3)]],
                        constant Call &call [[buffer(4)]], uint j [[thread_position_in_grid]])
{
    if (j >= uint(call.count)) return;
    const Vec xc = load3(tx + 3 * j);
    device Stored *w = weights + 4 * j;
    if (call.mode >= 4) {
        const Vec a = load3(tnx + 3 * uint(ids[j]));
        put(w, a);
        store(w + 3, real(call.mode == 8 ? -2.0f : -1.0f) * dot(a, xc));
    } else {
        put(w, Vec{-xc.x, -xc.y, -xc.z});
        store(w + 3, real(1));
    }
}

// rhs(3,136,patches) = R sigma, the vector fit's right-hand side.
kernel void rotate_density(const device Stored *frame [[buffer(0)]], const device Stored *sigma [[buffer(1)]],
                           device Stored *rhs [[buffer(2)]], constant Call &call [[buffer(3)]],
                           uint i [[thread_position_in_grid]])
{
    if (i < uint(call.count)) put(rhs + 3 * i, rotate(frame + 13 * (i / 136), load3(sigma + 3 * i)));
}

// The scalar traces of a vector fit use the right quaternion product
// a [0, -R(:,c)]: separate scalar solves lose the cross terms. fit and each
// b(quaternion,136,patches).
kernel void traction_coefficients(const device Stored *frame [[buffer(0)]], const device float *fit [[buffer(1)]],
                                  device float *b0 [[buffer(2)]], device float *b1 [[buffer(3)]],
                                  device float *b2 [[buffer(4)]], constant Call &call [[buffer(5)]],
                                  uint i [[thread_position_in_grid]])
{
    if (i >= uint(call.count)) return;
    const device float *a = fit + uint(quaternion) * i;
    const Real a0 = part(a, 0), a1 = part(a, 1), a2 = part(a, 2), a3 = part(a, 3);
    for (uint c = 0; c < 3; ++c) {
        const Vec r = load3(frame + 13 * (i / 136) + 3 * c);
        device float *b = (c == 0 ? b0 : c == 1 ? b1 : b2) + uint(quaternion) * i;
        set_part(b, 0, r.x * a1 + r.y * a2 + r.z * a3);
        set_part(b, 1, r.y * a3 - r.x * a0 - r.z * a2);
        set_part(b, 2, r.z * a1 - r.x * a3 - r.y * a0);
        set_part(b, 3, r.x * a2 - r.y * a1 - r.z * a0);
    }
}

// The four right-hand sides of the Maue fits, rhs0..rhs3(3,136,patches),
// turned into the patch frame. D (mode 2) takes the columns grad_s f_i and
// their first moment, from df0..df2(3,136,patches), the surface gradients of
// the density's components. Sn (mode 4) takes G_i and W[f] of
// lp16_sto3dslpn_closepanel_r64, the curvature included: df is then the
// traction traces' and dn0..dn2 the surface gradients of the normal's
// components. Dn (mode 8) takes the same with W[g] for the density g of
// dlpn_density: sigma and df are then g's, and F0..F2 those of the density
// itself, which its columns subtract.
kernel void surface_rhs(const device Stored *frame [[buffer(0)]], const device Stored *sx [[buffer(1)]],
                        const device Stored *snx [[buffer(2)]], const device Stored *sigma [[buffer(3)]],
                        const device Stored *df0 [[buffer(4)]], const device Stored *df1 [[buffer(5)]],
                        const device Stored *df2 [[buffer(6)]], const device Stored *dn0 [[buffer(7)]],
                        const device Stored *dn1 [[buffer(8)]], const device Stored *dn2 [[buffer(9)]],
                        device Stored *rhs0 [[buffer(10)]], device Stored *rhs1 [[buffer(11)]],
                        device Stored *rhs2 [[buffer(12)]], device Stored *rhs3 [[buffer(13)]],
                        constant Call &call [[buffer(14)]], const device Stored *F0 [[buffer(15)]],
                        const device Stored *F1 [[buffer(16)]], const device Stored *F2 [[buffer(17)]],
                        uint i [[thread_position_in_grid]])
{
    if (i >= uint(call.count)) return;
    const device Stored *R = frame + 13 * (i / 136);
    const bool traction = call.mode >= 4, twice = call.mode == 8;
    const Vec g[3] = {load3(df0 + 3 * i), load3(df1 + 3 * i), load3(df2 + 3 * i)};
    const Vec n = load3(snx + 3 * i), f = load3(sigma + 3 * i), x = load3(sx + 3 * i);
    const Real nc[3] = {n.x, n.y, n.z}, fc[3] = {f.x, f.y, f.z}, xc[3] = {x.x, x.y, x.z};
    Vec v = Vec{real(0), real(0), real(0)};
    Real sk = real(0);
    if (traction) {
        const Vec r[3] = {load3(dn0 + 3 * i), load3(dn1 + 3 * i), load3(dn2 + 3 * i)};
        sk = dot(n, f);
        const Real kappa = r[0].x + r[1].y + r[2].z;
        for (int c = 0; c < 3; ++c) v = v + nc[c] * g[c] + fc[c] * r[c];
        v = v + (g[0].x + g[1].y + g[2].z - kappa * sk) * n;
    }
    for (int c = 0; c < 3; ++c) {
        Vec col = g[c];
        if (twice)
            col = (2.0f * xc[c]) * v + (fc[c] - real(4) * nc[c] * sk) * n + along(c, 2.0f * sk) -
                  load3((c == 0 ? F0 : c == 1 ? F1 : F2) + 3 * i);
        else if (traction)
            col = xc[c] * v + (fc[c] - real(2) * nc[c] * sk) * n + along(c, sk);
        else
            v = v + xc[c] * g[c];
        put((c == 0 ? rhs0 : c == 1 ? rhs1 : rhs2) + 3 * i, rotate(R, col));
    }
    put(rhs3 + 3 * i, rotate(R, v));
}

// The first densities of the double layer's traction, as dlpn_density of
// rrq16_stokes.cu: from the surface gradients F_c of the density's components,
// g = sum_c n_c F_c - (div F) n in the caller's axes, and the three
// right-hand sides g_c n - F_c in the patch frame.
kernel void dlpn_density(const device Stored *frame [[buffer(0)]], const device Stored *snx [[buffer(1)]],
                         const device Stored *df0 [[buffer(2)]], const device Stored *df1 [[buffer(3)]],
                         const device Stored *df2 [[buffer(4)]], device Stored *g [[buffer(5)]],
                         device Stored *rhs0 [[buffer(6)]], device Stored *rhs1 [[buffer(7)]],
                         device Stored *rhs2 [[buffer(8)]], constant Call &call [[buffer(9)]],
                         uint i [[thread_position_in_grid]])
{
    if (i >= uint(call.count)) return;
    const device Stored *R = frame + 13 * (i / 136);
    const Vec n = load3(snx + 3 * i), F[3] = {load3(df0 + 3 * i), load3(df1 + 3 * i), load3(df2 + 3 * i)};
    const Vec v = n.x * F[0] + n.y * F[1] + n.z * F[2] - (F[0].x + F[1].y + F[2].z) * n;
    put(g + 3 * i, v);
    put(rhs0 + 3 * i, rotate(R, v.x * n - F[0]));
    put(rhs1 + 3 * i, rotate(R, v.y * n - F[1]));
    put(rhs2 + 3 * i, rotate(R, v.z * n - F[2]));
}

// Unit vectors from the three component slabs v0..v2(5 order,3,patches).
kernel void normalize_trace(device Stored *v0 [[buffer(0)]], device Stored *v1 [[buffer(1)]],
                            device Stored *v2 [[buffer(2)]], constant Call &call [[buffer(3)]],
                            uint i [[thread_position_in_grid]])
{
    if (i >= uint(call.count)) return;
    const Vec q = Vec{load(v0 + i), load(v1 + i), load(v2 + i)};
    const Real inv = inverse_root(dot(q, q));
    store(v0 + i, inv * q.x);
    store(v1 + i, inv * q.y);
    store(v2 + i, inv * q.z);
}
