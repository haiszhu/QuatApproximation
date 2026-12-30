// Order 4 on Metal: step 7, the edge integrals of fit_vr4.metal's fits. After edges_vr8.metal.

#if EQUATION == 0 && (LAYER == 0 || LAYER == 2)
// The Laplace DLP and SLPn, as qa4_lap3ddlp_translate_edge_integrand has them, for the SLPn once for each component:
//   sum over the edges of int G/R dt + l(x) omega,  l = l0 + x.v,  v = l1 + (S + E x) x,
// with G a cubic in t through its values at the four nodes, whose twelve terms in x are fit4's.
inline float part_sum(device const float *f, float3 t, device const float *w1, float omega)
{
    const float3 v = load(f + 1) + (traceless(f[4], f[5], f[6], f[7], f[8]) + contract(f + 9, t)) * t, turn = cross(t, v);
    const float4 linear(1, t), square(t.x * t.x - t.z * t.z, t.y * t.y - t.z * t.z, t.x * t.y, t.x * t.z);
    float sum = (f[0] + dot(t, v)) * omega;
    for (int i = 0; i < NE; ++i) {
        device const float *g = f + 16 + 12 * i;
        sum += w1[i] * (dot(linear, load4(g)) + dot(square, load4(g + 4)) + t.y * t.z * g[8] + dot(turn, load(g + 9)));
    }
    return sum;
}
#else
// J of the harmonic polynomials at t, as harmonic_rows has it: about t the one of degree k gives -int (r x tau).grad h/(k R) dt, and
// a shift by -t returns to the frame's origin.
inline void harmonic_row(device const Patch &p, float3 t, device const float *w1, float omega, thread float *row)
{
    float h[NH], dh[NH], even[15], odd[15], bend[3][15];
    for (int k = 0; k < NH; ++k) row[k] = 0;
    for (int i = 0; i < NE; ++i) {
        const float3 r = load(p.four[i]) - t;
        harmonic_basis(r, h);
        harmonic_slopes(h, cross(load(p.slope[i]), r), dh);
        for (int k = 0; k < NH; ++k) row[k] += w1[i] * dh[k];
    }
    for (int n = 0; n < 5; ++n)
        for (int j = 0; j <= n; ++j) {
            const int k = term(n - j, j);
            even[k] = n ? row[k] / n : -omega;
            odd[k] = n < 4 ? row[(15 + k) % NH] / (n + 1) : 0;
        }
    // In z, with the plane Laplacians of the even ones, twice, and of the odd ones: bend.
    for (int l = 0; l < 3; ++l) {
        thread const float *q = l == 0 ? even : l == 1 ? bend[0] : odd;
        for (int n = 0; n < 5; ++n)
            for (int j = 0; j <= n; ++j) {
                const int i = n - j;
                bend[l][term(i, j)] = (i > 1 ? i * (i - 1) * q[term(i - 2, j)] : 0) + (j > 1 ? j * (j - 1) * q[term(i, j - 2)] : 0);
            }
    }
    const float z = t.z, zz = z * z;
    for (int n = 0; n < 5; ++n)
        for (int j = 0; j <= n; ++j) {
            const int i = n - j, k = term(i, j);
            const float twice = (i > 1 ? i * (i - 1) * bend[2][term(i - 2, j)] : 0) + (j > 1 ? j * (j - 1) * bend[2][term(i, j - 2)] : 0);
            row[k] = even[k] - zz / 2 * bend[0][k] + zz * zz / 24 * bend[1][k] - z * bend[2][k] + zz * z / 6 * twice;
            if (n < 4) row[15 + k] = odd[k] - zz / 2 * bend[2][k] + z * even[k] - zz * z / 6 * bend[0][k];
        }
    // In x and y, by Horner's rule run backward.
    for (int family = 0; family < 2; ++family) {
        thread float *q = row + 15 * family;
        for (int j = 0; j < 4 - family; ++j) {
            const int k = 4 - family - j;
            for (int a = k - 1; a >= 0; --a) for (int i = a; i < k; ++i) q[term(i + 1, j)] += t.x * q[term(i, j)];
        }
        for (int i = 0; i < 4 - family; ++i) {
            const int k = 4 - family - i;
            for (int a = k - 1; a >= 0; --a) for (int j = a; j < k; ++j) q[term(i, j + 1)] += t.y * q[term(i, j)];
        }
    }
}
#endif

#if EQUATION == 2
// The integral over an edge at levels 0 to 3, on the level's nodes, from the powers of t that edge_integral takes.
inline float3 level_integral(device const Patch &p, constant Tables &tables, int e, int level, Point x, float3 a,
                             device const float4 *lines)
{
    device const float4 *power = lines + 2 * NG * (3 + e);
    float3 c[NG], sum = 0;
    shift_edge(p, e, x, c);
    for (int i = first_node(level); i < first_node(level + 1); ++i) {
        const float t = tables.panel[i][0];
        float3 d;
        const float3 r = edge_at(c, t, d);
        const float4 f = ((power[6] * t + power[4]) * t + power[2]) * t + power[0];
        const float s = ((power[7].x * t + power[5].x) * t + power[3].x) * t + power[1].x, r2 = dot(r, r);
        sum = edge_node(sum, r, r2, d, f.xyz, f.w, s, a, tables.panel[i][1] / (r2 * sqrt(r2)));
    }
    return sum;
}
#endif

// Step 7: values(COLUMNS,K,m), in the patch's frame. For Helmholtz a column is that of the density at one node. line has step 5's
// weights of r x tau/R^3 at the four nodes for the DLPn, and for Stokes those of 1/R at the NG, where the level is 4.
kernel void translate_edge_integrand4(device const Patch *patches [[buffer(0)]], device const packed_float3 *x [[buffer(1)]],
                                      device const packed_float3 *x_lo [[buffer(2)]], device const int2 *pairs [[buffer(3)]],
                                      device const int *group [[buffer(4)]], constant Tables &tables [[buffer(5)]],
                                      device const float *fits [[buffer(6)]], device const float *weights [[buffer(7)]],
                                      device const float *line [[buffer(8)]], device const float *angle [[buffer(9)]],
                                      device const packed_float3 *roots [[buffer(10)]], device const packed_float3 *normal [[buffer(11)]],
                                      device float *values [[buffer(12)]], device const int *levels [[buffer(13)]],
                                      uint id [[thread_position_in_grid]])
{
    if (group[id] < 3) return;
    const int patch = pairs[id].x;
    device const Patch &p = patches[patch];
    device const float *f = fits + FIT * patch, *w1 = weights + NE * id;
    const Point at = to_local(p, x[id], x_lo[id]);
    const float3 t = at.hi;
#if EQUATION == 0 && (LAYER == 0 || LAYER == 2)
    for (int k = 0; k < K; ++k) values[K * id + k] = part_sum(f + PART * k, t, w1, angle[id]);
#else
    float row[NH];
    harmonic_row(p, t, w1, angle[id], row);
#if EQUATION != 2
    device const float *tilt = f + COLUMNS * K * NH, *trace = tilt + COLUMNS * TILTS;
    for (int k = 0; k < K; ++k)
        for (int j = 0; j < COLUMNS; ++j) {
            float sum = 0;
            for (int b = 0; b < NH; ++b) sum += row[b] * f[COLUMNS * (K * b + k) + j];
            for (int i = 0; i < NE && VECTOR && k < 3; ++i) {
                sum += w1[i] * tilt[COLUMNS * (3 * i + k) + j];
                if (LINE) sum -= line[36 * id + 3 * i + k] * trace[COLUMNS * i + j];
            }
            values[COLUMNS * (K * id + k) + j] = sum;
        }
#else
    device const float4 *g = (device const float4 *)f;
    float4 sum[3] = {0, 0, 0};
    for (int b = 0; b < NH + NE; ++b)
        for (int i = 0; i < 3; ++i) sum[i] += (b < NH ? row[b % NH] : w1[b - NH]) * g[3 * b + i];
    const float3 a = TRACTION ? to_axes(p, normal[id]) : t;
    const float4 by(TRACTION ? (LAYER == DLPN ? 2 : 1) * dot(a, t) : 1, a);
    float3 u(dot(by, sum[0]), dot(by, sum[1]), dot(by, sum[2]));
    for (int e = 0; e < 3 && LAYER != SLP; ++e) {
        const int q = 3 * id + e;
        u += levels[q] == 4 ? edge_integral(p, tables, e, at, a, line + NG * q, roots[q], g + LINES)
                            : level_integral(p, tables, e, levels[q], at, a, g + LINES);
    }
    u *= PI4 * (LAYER == SLP ? 0.5f : DOUBLE ? p.orientation : 1);
    for (int i = 0; i < 3; ++i) values[3 * id + i] = u[i];
#endif
#endif
}
