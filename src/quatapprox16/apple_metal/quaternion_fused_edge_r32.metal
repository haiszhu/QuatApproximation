// Scalar Laplace DLP, SLP, SLPn and DLPn translation and edge integrands in
// native FP32, one source patch per threadgroup, after the float path of
// src/linux_cuda/quaternion_fused_edge.cuh (qa16_cuda_lap3ddlp_fused_r32,
// qa16_cuda_lap3dslp_fused_r32, qa16_cuda_lap3dslpn_fused_r32,
// qa16_cuda_lap3ddlpn_fused_r32). The host composes translate_batched's linear
// map with the sparse edge derivative of contract_harmonic_field, once,
// independently of geometry and density. Compiled after
// quaternion_patch_precompute_r32.metal.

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
// after combined_edges of src/linux_cuda/quaternion_fused_edge.cuh. w holds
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
