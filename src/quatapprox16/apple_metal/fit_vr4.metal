// Order 4 on Metal: step 4, a patch's fits and what step 7 needs of them. The Laplace DLP and SLPn have ten quaternions, as
// qa4_lap3ddlp_build_fit, and the others 25 harmonic polynomials, as qa_lap3d_build_fit_r64 and qa4_sto3d_build_fit_r64.

enum {
    PART = 16 + 12 * NE,                            // of a quaternion fit: l, S and E, then the twelve terms at the edge nodes
    NH = 25,                                        // harmonic polynomials
    COLUMNS = EQUATION == HELMHOLTZ ? NV : 1,       // densities of a fit: for Helmholtz each is 1 at one node and 0 at the others
    TILTS = VECTOR ? 3 * NE : 0,                    // tau x grad phi at the edge nodes, for the gradients
    LINES = 3 * (NH + NE),                          // Stokes, in float4: what the edges take follows the coefficients
#if EQUATION == 0 && (LAYER == 0 || LAYER == 2)
    FIT = K * PART                                  // floats of a patch. The SLPn has a part for each component
#else
    FIT = EQUATION == STOKES ? 4 * (LINES + (LAYER == SLP ? 0 : 12 * NG)) : COLUMNS * (K * NH + TILTS + (LAYER == DLPN ? NE : 0))
#endif
};

#if EQUATION == 0 && (LAYER == 0 || LAYER == 2)
// Quaternions are (real, i, j, k).
inline float4 qmul(float4 a, float4 b)
{
    return float4(a.x * b.x - dot(a.yzw, b.yzw), a.x * b.yzw + b.x * a.yzw + cross(a.yzw, b.yzw));
}
// The ten columns at a node, the gradients of Im(R_l^p) for l = 1 to 4 and p = 1 to l: md_poly of orders/vr4.f90.
inline void columns(float3 s, thread float3 *g)
{
    const float x = s.x, y = s.y, z = s.z, xx = x * x, yy = y * y, zz = z * z;
    g[0] = -0.70710678f * float3(0, 0, 1);
    g[1] = -1.22474487f * float3(z, 0, x);
    g[2] = 1.22474487f * float3(0, z, y);
    g[3] = -0.43301270f * float3(8 * x * z, -2 * y * z, 4 * xx - yy - 3 * zz);
    g[4] = 2.73861279f * float3(y * z, x * z, x * y);
    g[5] = -0.55901699f * float3(0, 6 * y * z, 3 * (yy - zz));
    g[6] = -0.55901699f * float3(3 * z * (4 * xx - yy - zz), -6 * x * y * z, x * (4 * xx - 3 * yy - 9 * zz));
    g[7] = 0.79056942f * float3(12 * x * y * z, z * (6 * xx - 3 * yy - zz), y * (6 * xx - yy - 3 * zz));
    g[8] = -1.47901995f * float3(z * (3 * yy - zz), 6 * x * y * z, 3 * x * (yy - zz));
    g[9] = 2.09165007f * float3(0, z * (3 * yy - zz), y * (yy - 3 * zz));
}
// A symmetric and traceless matrix from xx, xy, xz, yy and yz, and the one that E, of the third derivatives xxx, xxy, xxz, xyy,
// xyz, yyy and yyz, makes of a vector.
inline float3x3 traceless(float xx, float xy, float xz, float yy, float yz)
{
    return float3x3(float3(xx, xy, xz), float3(xy, yy, yz), float3(xz, yz, -xx - yy));
}
template <typename T> inline float3x3 contract(T e, float3 v)
{
    return traceless(e[0] * v.x + e[1] * v.y + e[2] * v.z, e[1] * v.x + e[3] * v.y + e[4] * v.z,
                     e[2] * v.x + e[4] * v.y - (e[0] + e[3]) * v.z, e[3] * v.x + e[5] * v.y + e[6] * v.z,
                     e[4] * v.x + e[6] * v.y - (e[1] + e[5]) * v.z);
}

// One thread a patch: sum over k of g_k(x_i) a_k = sigma_i, or -n sigma_i for the SLPn, ten quaternions a. g_0 is constant, so the
// row of node 0 taken from the others leaves nine unknowns, by an LU with row pivots.
kernel void fit4(device const Patch *patches [[buffer(0)]], device const float *density [[buffer(1)]],
                 constant Tables &tables [[buffer(2)]], device float *fits [[buffer(3)]], uint id [[thread_position_in_grid]])
{
    device const Patch &p = patches[id];
    device const float *sigma = density + NV * id;
    float4 m[NV - 1][NV], a[NV], right[NV];
    float3 first[NV], g[NV];
    for (int i = 0; i < NV; ++i) right[i] = LAYER == DLP ? float4(sigma[i], 0, 0, 0) : float4(0, -p.orientation * sigma[i] * load(p.n[i]));
    columns(load(p.x[0]), first);
    for (int i = 0; i < NV - 1; ++i) {
        columns(load(p.x[i + 1]), g);
        for (int j = 0; j < NV - 1; ++j) m[i][j] = float4(0, g[j + 1] - first[j + 1]);
        m[i][NV - 1] = right[i + 1] - right[0];
    }
    for (int k = 0; k < NV - 1; ++k) {
        int best = k;
        for (int i = k + 1; i < NV - 1; ++i) if (dot(m[i][k], m[i][k]) > dot(m[best][k], m[best][k])) best = i;
        const float4 pivot = m[best][k], over = float4(pivot.x, -pivot.yzw) / dot(pivot, pivot);
        for (int j = k; j < NV; ++j) {
            const float4 v = m[best][j];
            m[best][j] = m[k][j];
            m[k][j] = qmul(over, v);
        }
        for (int i = k + 1; i < NV - 1; ++i)
            for (int j = k + 1; j < NV; ++j) m[i][j] -= qmul(m[i][k], m[k][j]);
    }
    float4 rest = right[0];
    for (int k = NV - 2; k >= 0; --k) {
        a[k + 1] = m[k][NV - 1];
        for (int j = k + 1; j < NV - 1; ++j) a[k + 1] -= qmul(m[k][j], a[j + 1]);
        rest -= qmul(float4(0, first[k + 1]), a[k + 1]);
    }
    a[0] = -M_SQRT2_F * float4(rest.w, rest.z, -rest.y, -rest.x);

    // The fields: h of H on fifteen polynomials, H(0), then l and its gradient at 0, S and E, see edge_patch_r64 of
    // apple_arm64/edges_vr4.c. The integrals take -orientation/(4 pi), for the SLPn -1/(4 pi). They are Re(q a) for a quaternion q of
    // the target, and the SLPn's components Re(q (-a e)) with e = i, j and k.
    for (int part = 0; part < K; ++part) {
        device float *fit = fits + FIT * id + PART * part;
        float c[64];
        float4 b[NV];
        for (int k = 0; k < NV; ++k) b[k] = LAYER == DLP ? a[k] : qmul(a[k], float4(0, -float3(part == 0, part == 1, part == 2)));
        for (int r = 0; r < 64; ++r) {
            c[r] = 0;
            for (int k = 0; k < 4; ++k) c[r] += tables.harmonic[r][k] * b[tables.place[r][k] / 4][tables.place[r][k] % 4];
            c[r] *= -(DOUBLE ? p.orientation : 1) / (4 * M_PI_F);
        }
        for (int k = 0; k < 16; ++k) fit[k] = c[48 + k];
        const float3x3 second = traceless(c[52], c[53], c[54], c[55], c[56]);
        thread const float *third = c + 57;
        for (int i = 0; i < NE; ++i) {
            const float3 s = load(p.four[i]), t = load(p.slope[i]);
            const float x = s.x, y = s.y, z = s.z, xx = z * z - x * x, yy = z * z - y * y;
            const float dxx = z * t.z - x * t.x, dyy = z * t.z - y * t.y, dxy = x * t.y + y * t.x;
            // The slopes of x, y, z, x^2, xy, xz, y^2, yz, x^3, x^2y, x^2z, xy^2, xyz, y^3 and y^2z, made harmonic.
            const float d[15] = {t.x, t.y, t.z, dxx, dxy, x * t.z + z * t.x, dyy, y * t.z + z * t.y,
                                 xx * t.x + 2 * x * z * t.z, xx * t.y + 2 * y * dxx, 2 * x * z * t.x - xx * t.z, yy * t.x + 2 * x * dyy,
                                 x * y * t.z + z * dxy, yy * t.y + 2 * y * z * t.z, 2 * y * z * t.y - yy * t.z};
            float3 slope = 0;
            for (int b = 0; b < 15; ++b) slope += d[b] * float3(c[3 * b], c[3 * b + 1], c[3 * b + 2]);
            const float3x3 n = contract(third, t);
            const float3 w = cross(second * t + n * s, s);
            device float *o = fit + 16 + 12 * i;
            o[0] = dot(float3(c[45], c[46], c[47]), t) + dot(s, slope);
            o[1] = w.x;
            o[2] = w.y;
            o[3] = w.z;
            o[4] = n[0][1] * z - n[0][2] * y;
            o[5] = n[1][2] * x - n[0][1] * z;
            o[6] = (n[1][1] - n[0][0]) * z + n[0][2] * x - n[1][2] * y;
            o[7] = (n[0][0] - n[2][2]) * y + n[1][2] * z - n[0][1] * x;
            o[8] = (n[2][2] - n[1][1]) * x + n[0][1] * y - n[0][2] * z;
            o[9] = t.x;
            o[10] = t.y;
            o[11] = t.z;
        }
    }
}
#else

// ---- The harmonic polynomials of degree up to 4. ----

// The place of x^i y^j: of its extension from z = 0 with zero slope, up to i + j = 4, and 15 further on, up to 3, of that of z x^i y^j.
constexpr int term(int i, int j) { return (i + j) * (i + j + 1) / 2 + j; }

// Their values at s, as harmonic_basis has them.
inline void harmonic_basis(float3 s, thread float *h)
{
    const float zz = s.z * s.z, x[5] = {1, s.x, s.x * s.x, s.x * s.x * s.x, s.x * s.x * s.x * s.x},
                y[5] = {1, s.y, s.y * s.y, s.y * s.y * s.y, s.y * s.y * s.y * s.y};
    for (int d = 0; d < 5; ++d)
        for (int j = 0; j <= d; ++j) {
            const int i = d - j, k = term(i, j);
            const float flat = x[i] * y[j],
                        bend = (i > 1 ? i * (i - 1) * x[i - 2] * y[j] : 0) + (j > 1 ? j * (j - 1) * x[i] * y[j - 2] : 0);
            h[k] = flat - 0.5f * zz * bend;
            if (d == 4) h[k] += zz * zz * (i == 2 ? 1 / 3.f : i % 4 == 0 ? 1 : 0);
            else h[15 + k] = s.z * (flat - zz / 6 * bend);
        }
}
// Their slopes along d, from the values h.
inline void harmonic_slopes(thread const float *h, float3 d, thread float *dh)
{
    thread const float *o = h + 15;
    for (int n = 0; n < 5; ++n)
        for (int j = 0; j <= n; ++j) {
            const int i = n - j, k = term(i, j);
            dh[k] = (i ? d.x * i * h[term(i - 1, j)] : 0) + (j ? d.y * j * h[term(i, j - 1)] : 0) -
                    d.z * ((i > 1 ? i * (i - 1) * o[term(i - 2, j)] : 0) + (j > 1 ? j * (j - 1) * o[term(i, j - 2)] : 0));
            if (n < 4) dh[15 + k] = d.z * h[k] + (i ? d.x * i * o[term(i - 1, j)] : 0) + (j ? d.y * j * o[term(i, j - 1)] : 0);
        }
}
// The coefficients of the gradient of the function c.
inline void harmonic_gradient(thread const float *c, thread float3 *g)
{
    thread const float *o = c + 15;
    for (int k = 0; k < NH; ++k) g[k] = 0;
    for (int n = 0; n < 4; ++n)
        for (int j = 0; j <= n; ++j) {
            const int i = n - j, k = term(i, j);
            g[k] = float3((i + 1) * c[term(i + 1, j)], (j + 1) * c[term(i, j + 1)], o[k]);
            if (n < 3) g[15 + k] = float3((i + 1) * o[term(i + 1, j)], (j + 1) * o[term(i, j + 1)],
                                          -(i + 2) * (i + 1) * c[term(i + 2, j)] - (j + 2) * (j + 1) * c[term(i, j + 2)]);
        }
}

#if EQUATION == 2
// The surface gradients df[j][l] of the components l of v at the nodes j, and their divergence.
inline float divergence(thread const float3 *df) { return df[0].x + df[1].y + df[2].z; }
inline void surface_gradient(device const Patch &p, constant Tables &t, thread const float3 *v, thread float3 (*df)[3])
{
    for (int j = 0; j < NV; ++j) {
        const float3 u = load(p.rts[j]), w = load(p.rps[j]), n = p.orientation * load(p.n[j]);
        const float jacobian = dot(cross(u, w), n);
        const float3 a = cross(w, n) / jacobian, b = cross(n, u) / jacobian;
        float3 du = 0, dv = 0;
        for (int i = 0; i < NV; ++i) { du += t.du[j][i] * (v[i] - v[0]); dv += t.dv[j][i] * (v[i] - v[0]); }
        for (int l = 0; l < 3; ++l) df[j][l] = du[l] * a + dv[l] * b;
    }
}
// What step 7 takes with 1 and the target, or with a.x and a, for each component, from the gradients g of the fits, and own.
inline void combine(thread const float3 *g, float3 own, device float4 *o)
{
    for (int i = 0; i < 3; ++i)
        o[i] = TRACTION ? float4(g[0][i], -g[1][i] - g[4 + i].x, -g[2][i] - g[4 + i].y, -g[3][i] - g[4 + i].z)
                        : float4(g[3][i] + own[i], -g[0][i], -g[1][i], -g[2][i]);
}
#endif

// One thread a patch: the harmonic functions phi with values or normal slopes given at the nodes, 0 the other, and values at five
// edge nodes. The density is the slope, with its sign changed, for the SLP and SLPn, and the value for the DLP and DLPn. Stokes has
// four functions for the SLP and seven for the others, see quatapprox.f90.
kernel void fit4(device const Patch *patches [[buffer(0)]], device const float *density [[buffer(1)]],
                 constant Tables &tables [[buffer(2)]], device float *fits [[buffer(3)]], uint id [[thread_position_in_grid]])
{
    device const Patch &p = patches[id];
    device const float *sigma = density + IN * NV * id;
    device float *fit = fits + FIT * id;
    enum { R = EQUATION != STOKES ? COLUMNS : LAYER == SLP ? 4 : 7, ALL = NH + R };
    const int nodes[5] = {0, 1, 2, 3, 11};          // of the edges, qa4_lap3d_fit_nodes
    float A[NH][ALL];
    for (int i = 0; i < NH; ++i) for (int j = NH; j < ALL; ++j) A[i][j] = 0;
    for (int i = 0; i < NV; ++i) {
        harmonic_basis(load(p.x[i]), A[i]);
        harmonic_slopes(A[i], p.orientation * load(p.n[i]), A[NV + i]);
    }
    for (int l = 0; l < 5; ++l) harmonic_basis(load(p.four[nodes[l]]), A[2 * NV + l]);
#if EQUATION != 2
    for (int j = 0; j < COLUMNS; ++j)
        for (int i = 0; i < NV; ++i) {
            const float s = EQUATION == HELMHOLTZ ? i == j : sigma[i];
            if (!DOUBLE) { A[NV + i][NH + j] = -s; continue; }
            A[i][NH + j] = s;
            for (int l = 0; l < 5; ++l) A[2 * NV + l][NH + j] += tables.edge[nodes[l]][i] * s;
        }
#else
    // f and h, the density of the traction terms, which for the DLPn is g, at the nodes. edge has f and tau.(n x h), and dots n.h.
    float3 f[NV], h[NV], n[NV], df[NV][3], dn[NV][3];
    float4 edge[NE];
    float dots[NE];
    for (int i = 0; i < NV; ++i) { f[i] = h[i] = to_axes(p, load(sigma + 3 * i)); n[i] = p.orientation * load(p.n[i]); }
    if (LAYER != SLP) surface_gradient(p, tables, f, df);
    if (DOUBLE) for (int i = 0; i < NV; ++i) h[i] = float3x3(df[i][0], df[i][1], df[i][2]) * n[i] - divergence(df[i]) * n[i];
    for (int i = 0; i < NE; ++i) {
        float3 v = 0, w = 0, m = 0;
        for (int j = 0; j < NV; ++j) { v += tables.edge[i][j] * f[j]; w += tables.edge[i][j] * h[j]; m += tables.edge[i][j] * n[j]; }
        edge[i] = float4(v, dot(load(p.slope[i]), cross(m, w)));
        dots[i] = dot(m, w);
    }
    if (TRACTION) { surface_gradient(p, tables, h, df); surface_gradient(p, tables, n, dn); }
    const float twice = LAYER == DLPN ? 2 : 1;
    for (int i = 0; i < NV; ++i) {
        const float3 x = load(p.x[i]);
        const float s = dot(n[i], h[i]), slope = TRACTION ? divergence(df[i]) - divergence(dn[i]) * s : 0;
        thread float *value = A[i] + NH, *normal = A[NV + i] + NH;
        if (LAYER == SLP) normal[3] = -dot(x, f[i]);
        if (LAYER == DLP) { value[3] = dot(x, f[i]); normal[3] = dot(n[i], f[i]); }
        if (TRACTION) { value[0] = s; normal[0] = slope; }
        for (int m = 0; m < 3; ++m) {
            if (LAYER == SLP) normal[m] = -f[i][m];
            if (LAYER == DLP) { value[m] = f[i][m]; normal[(4 + m) % R] = -h[i][m]; }
            if (!TRACTION) continue;
            value[1 + m] = twice * x[m] * s - (LAYER == DLPN ? f[i][m] : 0);
            normal[1 + m] = twice * x[m] * slope + h[i][m] - twice * n[i][m] * s;
            value[(4 + m) % R] = LAYER == DLPN ? -f[i][m] : 0;
            normal[(4 + m) % R] = h[i][m];
        }
    }
    for (int l = 0; l < 5 && LAYER != SLP; ++l) {
        const int i = nodes[l];
        const float3 x = load(p.four[i]);
        thread float *value = A[2 * NV + l] + NH;
        if (LAYER == DLP) value[3] = dot(x, edge[i].xyz);
        else value[0] = dots[i];
        for (int m = 0; m < 3; ++m) {
            if (LAYER == DLP) { value[m] = edge[i][m]; continue; }
            value[1 + m] = twice * x[m] * dots[i] - (LAYER == DLPN ? edge[i][m] : 0);
            value[(4 + m) % R] = LAYER == DLPN ? -edge[i][m] : 0;
        }
    }
#endif
    // Elimination with row pivots.
    for (int k = 0; k < NH; ++k) {
        int best = k;
        for (int i = k + 1; i < NH; ++i) if (abs(A[i][k]) > abs(A[best][k])) best = i;
        const float over = 1 / A[best][k];
        for (int j = k; j < ALL; ++j) {
            const float v = A[best][j];
            A[best][j] = A[k][j];
            A[k][j] = over * v;
        }
        for (int i = 0; i < NH; ++i) {
            const float v = A[i][k];
            if (i != k) for (int j = k + 1; j < ALL; ++j) A[i][j] -= v * A[k][j];
        }
    }
    float c[NH], b[NH];
#if EQUATION != 2
    // phi or its gradient, and D for the Helmholtz DLPn, by coefficient, component and density. Then at the edge nodes tau x grad phi
    // and for the DLPn phi.
    const float scale = PI4 * (DOUBLE ? p.orientation : LAYER == SLP ? 1 / p.alpha : 1);
    for (int j = 0; j < COLUMNS; ++j) {
        float3 g[NH];
        for (int k = 0; k < NH; ++k) c[k] = scale * A[k][NH + j];
        if (VECTOR) harmonic_gradient(c, g);
        for (int k = 0; k < NH; ++k)
            for (int l = 0; l < K; ++l) fit[COLUMNS * (K * k + l) + j] = VECTOR && l < 3 ? g[k][l] : c[k];
        for (int i = 0; i < NE && VECTOR; ++i) {
            float value = 0;
            float3 slope = 0;
            harmonic_basis(load(p.four[i]), b);
            for (int k = 0; k < NH; ++k) { value += b[k] * c[k]; slope += b[k] * g[k]; }
            slope = cross(load(p.slope[i]), slope);
            for (int l = 0; l < 3; ++l) fit[COLUMNS * (K * NH + 3 * i + l) + j] = slope[l];
            if (LAYER == DLPN) fit[COLUMNS * (K * NH + TILTS + i) + j] = value;
        }
    }
#else
    device float4 *o = (device float4 *)fit;
    float3 g[R][NH], at[R];
    for (int j = 0; j < R; ++j) {
        for (int k = 0; k < NH; ++k) c[k] = A[k][NH + j];
        harmonic_gradient(c, g[j]);
    }
    for (int k = 0; k < NH; ++k) {
        thread const float *own = A[k] + NH + (LAYER == DLP ? 4 : 0);
        for (int j = 0; j < R; ++j) at[j] = g[j][k];
        combine(at, float3(own[0], own[1], own[2]), o + 3 * k);
    }
    for (int i = 0; i < NE; ++i) {
        const float3 tau = load(p.slope[i]);
        harmonic_basis(load(p.four[i]), b);
        for (int j = 0; j < R; ++j) {
            at[j] = 0;
            for (int k = 0; k < NH; ++k) at[j] += b[k] * g[j][k];
            at[j] = cross(tau, at[j]);
        }
        combine(at, LAYER == DLP ? cross(edge[i].xyz, tau) : 0, o + 3 * (NH + i));
    }
    // For edge_integral: f and tau.(n x h), then n.h, at the NG nodes of each edge, and after the three edges their powers of t.
    for (int i = 0; i < 3 * NG && LAYER != SLP; ++i) {
        const int e = i / NG;
        float4 value = 0, power = 0;
        float2 s = 0;
        for (int k = 0; k < 4; ++k) {
            const float2 l(tables.cubic[80 + i % NG][k], i % NG < 4 ? tables.power[i % NG][k] : 0);
            value += l.x * edge[4 * e + k];
            power += l.y * edge[4 * e + k];
            s += l * dots[4 * e + k];
        }
        o[LINES + 2 * i] = value;
        o[LINES + 2 * i + 1] = s.x;
        o[LINES + 2 * (3 * NG + i)] = power;
        o[LINES + 2 * (3 * NG + i) + 1] = s.y;
    }
#endif
}
#endif
