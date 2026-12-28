// The Helmholtz edge sums at order 16 in float pairs, turned round: weights of the translated field at each edge node, which the
// backward kernels take to weights of the density, step 7. Compiled after linepot16's swap_vr16.metal, whose arithmetic and
// singularity swap it uses. The phases that go on top, step 8, are in rrq's rrq16_helmholtz.metal, compiled after it.
struct Rows {
    int first, base;  // the first patch of a dispatch and its first pair
    int kept;         // the first pair of the complex rows
};

enum { helmholtz_dlp, helmholtz_slp, helmholtz_slpn, helmholtz_dlpn };

// One thread a pair, a threadgroup a patch. With r a node less the target and
// d its tangent in the patch frame and b = r x (r x d), the sums of contract
// and contract_slpn are b.F w3/R^3 + d.l w1/R at the nodes and gas times the
// solid angle, SLPn's on the vector parts of the same products. The SLP's
// second field has (r x d).(F + l) w1/R, and an edge whose root is real beyond
// its ends takes w1 for w3. DLPn has contract_dlpn's sums, set 0 the DLP's for
// the field's derivatives and set c = 1..3 the rest of component c, a swap
// edge's from cubic and jacobian. weights(2,3,rows,sets,m) and
// linear(2,4,sets,m) from pair call.base on; the other arguments are those of
// contract_dlpn and project_swaps.
template <int layer>
static inline void edge_weights(int order, const device int *offsets, const device int *self, const device float2 *w1,
                                const device float2 *w3, const device float2 *w5, const device float2 *omega,
                                const device float4 *roots, const device int *levels, const device float2 *local_deriv,
                                const device float2 *frames, const device float2 *line, const device float2 *sx,
                                const device float *sx_low, const device float2 *coeff, const device float *coeff_low,
                                const device float2 *tx, const device float *tx_low, const device float2 *deriv,
                                const device float *deriv_low, const device int *slot, const device float2 *cubic,
                                const device float2 *jacobian, device float2 *weights, device float2 *linear,
                                constant Arguments &arguments, constant Rows &call, uint group, uint lane)
{
    const bool slp = layer == helmholtz_slp, dlpn = layer == helmholtz_dlpn;
    const uint sets = dlpn ? 4 : slp ? 2 : 1, n = uint(order), rows = 3 * n, patch = uint(call.first) + group,
               end = uint(offsets[patch + 1]);
    const Pair zero = Pair{0, 0};
    const device float2 *frame = frames + 13 * patch;
    for (uint j = uint(offsets[patch]) + lane; j < end; j += THREADS) {
        device float2 *W = weights + 3 * rows * sets * (j - uint(call.base)), *out = linear + 4 * sets * (j - uint(call.base));
        Triple t[3];
        for (uint c = 0; c < 3; ++c) t[c] = wide(load(tx + 3 * j + c), tx_low[3 * j + c]);
        Pair l[4][4];
        for (uint s = 0; s < 4; ++s)
            for (uint c = 0; c < 4; ++c) l[s][c] = zero;
        for (uint e = 0; e < 3; ++e) {
            const uint h = rows * j + e * n, row = (3 * patch + e) * 3;
            const float4 q = roots[3 * j + e];
            const Complex z = Complex{Pair{q.x, q.y}, Pair{q.z, q.w}};
            const bool swap = levels[3 * j + e] == 4 && z.y.h != 0,
                       first = swap || (slp && levels[3 * j + e] == 4 && fabs(z.x.h) > 1);
            const device float2 *T = cubic, *D = jacobian;
            if (dlpn && swap) {
                const uint id = uint(slot[3 * j + e]);
                T += 3 * n * id;
                D += (9 * n + 12) * id;
                for (uint c = 0; c < 3; ++c) {
                    for (uint i = 0; i < 3; ++i) l[c + 1][i] = l[c + 1][i] + load(D + 9 * n + 3 * c + i);
                    l[c + 1][3] = l[c + 1][3] + load(D + 9 * n + 9 + c);
                }
            }
            Projection p;
            if (!dlpn && swap)
                p = swap_projection(order, patch, j, e, z, w1, w3, local_deriv, frame, line, sx, sx_low, coeff,
                                    coeff_low, tx, tx_low, arguments);
            for (uint k = 0; k < n; ++k) {
                const uint node = 3 * (rows * patch + e * n + k);
                Triple b[3], g[3];
                for (uint c = 0; c < 3; ++c) {
                    const uint i = n * (row + c) + k;
                    b[c] = wide(load(sx + i), sx_low[i]) - t[c];
                    g[c] = wide(load(deriv + node + c), deriv_low[node + c]);
                }
                const Three<Triple> wide_r = turned(frame, b[0], b[1], b[2]), wide_d = turned(frame, g[0], g[1], g[2]);
                const Three<Pair> product = cross(wide_r, wide_d);
                const Pair r[3] = {narrow(wide_r.x), narrow(wide_r.y), narrow(wide_r.z)},
                           d[3] = {narrow(wide_d.x), narrow(wide_d.y), narrow(wide_d.z)},
                           xd[3] = {product.x, product.y, product.z};
                const Pair inv = reciprocal(root(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])), a = load(w1 + h + k),
                           a1 = a * inv, a3 = (((first ? a : load(w3 + h + k)) * inv) * inv) * inv;
                const Pair bv[3] = {r[1] * xd[2] - r[2] * xd[1], r[2] * xd[0] - r[0] * xd[2], r[0] * xd[1] - r[1] * xd[0]};
                for (uint c = 0; c < 3; ++c) {
                    Pair value = dlpn && swap ? load(T + 3 * k + c) : a3 * bv[c];
                    if (!dlpn && swap) value = value + (p.proj[c] * (p.scale * p.cardinal[k])).y;
                    W[3 * (e * n + k) + c] = float2(value.h, value.l);
                    l[0][c] = l[0][c] + a1 * d[c];
                    if (slp) {
                        const Pair second = a1 * xd[c];
                        W[3 * (rows + e * n + k) + c] = float2(second.h, second.l);
                        l[1][c] = l[1][c] + second;
                    }
                }
                if (!dlpn) continue;
                const Pair rt = r[0] * d[0] + r[1] * d[1] + r[2] * d[2],
                           a5 = 3.0f * ((((load(w5 + h + k) * inv) * inv) * inv) * inv * inv);
                for (uint c = 0; c < 3; ++c) {
                    if (!swap) l[c + 1][3] = l[c + 1][3] + a3 * xd[c];
                    for (uint i = 0; i < 3; ++i) {
                        Pair value;
                        if (swap) {
                            value = load(D + 9 * k + 3 * c + i);
                        } else {
                            const Pair rd = r[c] * d[i];
                            Pair third = 2.0f * rd - d[c] * r[i];
                            if (c == i) third = third - rt;
                            value = a3 * third + a5 * (r[c] * bv[i]);
                            l[c + 1][i] = l[c + 1][i] + a3 * rd;
                        }
                        W[3 * ((c + 1) * rows + e * n + k) + i] = float2(value.h, value.l);
                    }
                }
            }
        }
        const Pair two_pi = Pair{arguments.two_pi.x, arguments.two_pi.y};
        l[0][3] = self[j] ? load(omega + j) + two_pi : load(omega + j);
        for (uint s = 0; s < sets; ++s)
            for (uint c = 0; c < 4; ++c) out[4 * s + c] = float2(l[s][c].h, l[s][c].l);
    }
}

#define EDGE_WEIGHTS_KERNEL(name, order, layer)                                                             \
    kernel void name(const device int *offsets [[buffer(0)]], const device int *self [[buffer(1)]],         \
                     const device float2 *w1 [[buffer(2)]], const device float2 *w3 [[buffer(3)]],          \
                     const device float2 *w5 [[buffer(4)]], const device float2 *omega [[buffer(5)]],       \
                     const device float4 *roots [[buffer(6)]], const device int *levels [[buffer(7)]],      \
                     const device float2 *local_deriv [[buffer(8)]], const device float2 *frames [[buffer(9)]], \
                     const device float2 *line [[buffer(10)]], const device float2 *sx [[buffer(11)]],      \
                     const device float *sx_low [[buffer(12)]], const device float2 *coeff [[buffer(13)]],  \
                     const device float *coeff_low [[buffer(14)]], const device float2 *tx [[buffer(15)]],  \
                     const device float *tx_low [[buffer(16)]], const device float2 *deriv [[buffer(17)]],  \
                     const device float *deriv_low [[buffer(18)]], const device int *slot [[buffer(19)]],   \
                     const device float2 *cubic [[buffer(20)]], const device float2 *jacobian [[buffer(21)]], \
                     device float2 *weights [[buffer(22)]], device float2 *linear [[buffer(23)]],           \
                     constant Arguments &arguments [[buffer(24)]], constant Rows &call [[buffer(25)]],      \
                     uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) \
    {                                                                                                       \
        edge_weights<layer>(order, offsets, self, w1, w3, w5, omega, roots, levels, local_deriv, frames,    \
                            line, sx, sx_low, coeff, coeff_low, tx, tx_low, deriv, deriv_low, slot, cubic,  \
                            jacobian, weights, linear, arguments, call, group, lane);                       \
    }

// SLPn takes the DLP's weights.
EDGE_WEIGHTS_KERNEL(edge_weights16_dlp, 16, helmholtz_dlp)
EDGE_WEIGHTS_KERNEL(edge_weights24_dlp, 24, helmholtz_dlp)
EDGE_WEIGHTS_KERNEL(edge_weights16_slp, 16, helmholtz_slp)
EDGE_WEIGHTS_KERNEL(edge_weights24_slp, 24, helmholtz_slp)
EDGE_WEIGHTS_KERNEL(edge_weights16_dlpn, 16, helmholtz_dlpn)
EDGE_WEIGHTS_KERNEL(edge_weights24_dlpn, 24, helmholtz_dlpn)
