// The transpose of the fused kernels in float pairs, after
// qa16_lap3ddlp_edge_translate_r64 and its SLP and DLPn siblings: from weights on the translated field at each edge node to a row of
// the layer's matrix, the weights of the density at the patch's 136 nodes. A
// kernel that depends on both the target and the source node, as the
// Helmholtz phase does, multiplies the row before the sum over the nodes.
// Compiled after quaternion_fused_edge.metal.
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
// Compiled in quaternion_density_fit.metal's library, whose quaternions, factor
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
