// Scalar Laplace DLP, SLP, SLPn and DLPn translation and edge integrands in
// float pairs, one source patch per threadgroup, after
// src/linux_cuda/quaternion_fused_edge.cuh. The host composes
// translate_batched's linear map with the sparse edge derivative of
// contract_harmonic_field, once, independently of geometry and density.
// Compiled after quaternion_patch_precompute.metal.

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
// after combined_edges of src/linux_cuda/quaternion_fused_edge.cuh. w holds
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
