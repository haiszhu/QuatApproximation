// Order 8 on Metal: step 7, the edge integrals of the fit. edge_weights and weights take steps 5 and 6 as well, for the
// merged kernels in rrq8_close.metal. Order 4 has its kernel in edges_vr4.metal and takes edge_integral, for Stokes, from here.

#if !SEPARATE
struct Edge {
    float w1[8];
    float3 line[8];
    float3 root;                                    // t0 and z of the swap, or 0
    float omega;
    int quarters;                                   // to subtract from omega, times pi/2
    bool failed;                                    // the edge needs a root that was not found
};
inline Edge edge_weights(device const Patch &p, constant Tables &t, int e, Point x)
{
    Edge out;
    float3 c[8], r[8];
    float r2[8], lambda[8], tau[8], q[8], h[8];
    const Root root = edge_root(p, t, e, x, c);
    edge_nodes(p, e, x, r, r2);
    out.root = root.level == 4 ? float3(root.t0, root.z) : 0;
    out.failed = root.failed;
    if (root.level == 4) {
        swap_moments(t, root.t0, root.z, r2, lambda, tau, q, h);
        for (int i = 0; i < 8; ++i) out.w1[i] = lambda[i] / sqrt(h[i]);
        if (LINE) swap_line(t, root.t0, root.z, c, r, r2, lambda, tau, q, h, out.w1, out.line);
    } else uniform_weights(t, r, r2, out.w1, out.line);
    out.failed |= !edge_angle(p, t, e, x, root.level, root.t0, root.z, c, r, r2, lambda, tau, h, out.omega, out.quarters);
    return out;
}

// The weights at the nodes of the three edges for a target at x, with their
// roots, and the solid angle: a node of the patch has the mean of its sides'.
// failures counts the edges inside the ellipse without a root.
inline float weights(device const Patch &p, constant Tables &tables, Point x, bool self, thread float *w1,
                     thread float3 *line, thread float3 *root, thread int &failures)
{
    float omega = 0;
    int quarters = self ? -4 : 0;
    failures = 0;
    for (int e = 0; e < 3; ++e) {
        const Edge edge = edge_weights(p, tables, e, x);
        omega += edge.omega;
        quarters += edge.quarters;
        failures += edge.failed;
        root[e] = edge.root;
        for (int i = 0; i < 8; ++i) {
            w1[8 * e + i] = edge.w1[i];
            if (LINE) line[8 * e + i] = edge.line[i];
        }
    }
    return omega - quarters * M_PI_2_F;
}
#endif

// The integrals of the harmonics of degree 1 to L, see edge_tables, from the sums
// u of the moments and the solid angle integral[0]. x has the harmonics of degree
// one: t0, tr + i ti and -(tr - i ti). a = I + alpha of degree L-1, p = a + beta
// and s = a - beta. L is a template argument because the compiler of macOS 27 can
// drop the last loop for L = 6 where the bound is a variable.
template <int L>
struct Degree {
    static inline void integrals(thread const float *u, float3 x, thread float *integral)
    {
        Degree<L - 1>::integrals(u, x, integral);
        const float3 v = x / L;
        thread const float *old = integral + (L - 1) * (L - 1);
        thread float *o = integral + L * L;
        u += 2 * L * (L - 1);
        float2 aj[L + 1], pj[L], sj[L + 1];
        aj[0] = float2(old[0] + u[0], 0);
        pj[0] = float2(aj[0].x, u[1]);
        for (int j = 1; j < L; ++j) {
            const float2 beta(u[4 * j], u[4 * j + 1]);
            aj[j] = float2(old[2 * j - 1] + u[4 * j - 2], old[2 * j] + u[4 * j - 1]);
            pj[j] = aj[j] + beta;
            sj[j] = aj[j] - beta;
        }
        aj[L] = float2(u[4 * L - 2], u[4 * L - 1]);
        sj[L] = 2 * aj[L];
        o[0] = v.x * aj[0].x - 2 * dot(sj[1], v.yz);
        for (int j = 1; j < L; ++j) {
            const float2 c = v.x * aj[j] + cmul(pj[j - 1], v.yz) +
                             float2(-dot(sj[j + 1], v.yz), sj[j + 1].x * v.z - sj[j + 1].y * v.y);
            o[2 * j - 1] = c.x;
            o[2 * j] = c.y;
        }
        const float2 c = v.x * aj[L] + cmul(pj[L - 1], v.yz);
        o[2 * L - 1] = c.x;
        o[2 * L] = c.y;
    }
};
template <>
struct Degree<0> {
    static inline void integrals(thread const float *, float3, thread float *) {}
};

#if EQUATION != 2 && ORDER == 8
// A target's integrals, in the patch's frame: the integrals of the harmonics and the weights of 1/R, contracted with the
// coefficients of the fits. mode(C,K) has those of the 36 modes, four in each V, or that of one density, with V a float and C = 1.
template <class V, int C>
inline void edge_translate(device const float4 *moments, device const V *coefficients, float3 x, float omega,
                           thread const float *w1, thread const float3 *line, thread V (*mode)[C])
{
    // A sum is kept in a register, then stored: the arrays of a thread are in memory.
    float moment[NM], integral[NB];
    device const float4 *z = moments;
    for (int k = 0; k < NM / 4; ++k) {
        float4 v = 0;
        for (int i = 0; i < NE; ++i) v += w1[i] * z[NM / 4 * i + k];
        for (int j = 0; j < 4; ++j) moment[4 * k + j] = v[j];
    }
    integral[0] = omega;
    Degree<DEG>::integrals(moment, x * float3(1, -0.5f, -0.5f), integral);

    device const V *c = coefficients, *edge = c + K * C * NB, *l = edge + K * C * NE;
    for (int k = 0; k < K; ++k)
        for (int j = 0; j < C; ++j) {
            const int at = C * k + j;
            V v = 0;
            for (int i = 0; i < NB; ++i) v += integral[i] * c[K * C * i + at];
            for (int i = 0; i < NE; ++i) v += w1[i] * edge[K * C * i + at];
            mode[k][j] = v;
        }
    if (LAYER == DLPN)
        for (int j = 0; j < C; ++j) {
            V v0 = 0, v1 = 0, v2 = 0;
            for (int i = 0; i < NE; ++i) {
                const float3 v = line[i % (LINE ? NE : 1)];
                device const V *h = l + 4 * C * i + j;
                const V h0 = h[0], h1 = h[C], h2 = h[2 * C], h3 = h[3 * C];
                v0 += v.y * h2 - v.z * h1 + v.x * h3;
                v1 += v.z * h0 - v.x * h2 + v.y * h3;
                v2 += v.x * h1 - v.y * h0 + v.z * h3;
            }
            mode[0][j] += v0;
            mode[1 % K][j] += v1;
            mode[2 % K][j] += v2;
        }
}

#if SEPARATE
// Step 7: values(1,K,m) of the density for Laplace, values(36,K,m) of the modes for Helmholtz.
kernel void translate_edge_integrand8(device const Patch *patches [[buffer(0)]], device const packed_float3 *x [[buffer(1)]],
                                      device const packed_float3 *x_lo [[buffer(2)]], device const int2 *pairs [[buffer(3)]],
                                      device const int *group [[buffer(4)]], constant Tables &tables [[buffer(5)]],
                                      device const float *fits [[buffer(6)]], device const float *w1 [[buffer(7)]],
                                      device const packed_float3 *line [[buffer(8)]], device const float *angle [[buffer(9)]],
                                      device Column *values [[buffer(12)]], uint id [[thread_position_in_grid]])
{
    if (group[id] < 3) return;
    const int patch = pairs[id].x;
    float w[NE];
    float3 l[LINE ? NE : 1];
    for (int i = 0; i < NE; ++i) w[i] = w1[NE * id + i];
    if (LINE) for (int i = 0; i < NE; ++i) l[i % (LINE ? NE : 1)] = line[NE * id + i];
    Column mode[K][COLUMNS];
    device const float *fit = fits + FIT * patch;
    edge_translate((device const float4 *)fit, (device const Column *)(fit + MOMENTS), to_local(patches[patch], x[id], x_lo[id]).hi,
                   angle[id], w, l, mode);
    for (int k = 0; k < K; ++k)
        for (int j = 0; j < COLUMNS; ++j) values[COLUMNS * (K * id + k) + j] = mode[k][j];
}
#endif
#elif EQUATION == 2
// A complex vector.
struct Complex3 {
    float3 re, im;
};
inline float2 cdot(Complex3 a, Complex3 b)
{
    return float2(dot(a.re, b.re) - dot(a.im, b.im), dot(a.re, b.im) + dot(a.im, b.re));
}
inline float2 cdot(float3 a, Complex3 b) { return float2(dot(a, b.re), dot(a, b.im)); }
inline Complex3 ccross(Complex3 a, Complex3 b)
{
    return {cross(a.re, b.re) - cross(a.im, b.im), cross(a.re, b.im) + cross(a.im, b.re)};
}
inline Complex3 cmul(float2 a, Complex3 b) { return {a.x * b.re - a.y * b.im, a.x * b.im + a.y * b.re}; }
inline Complex3 cadd(Complex3 a, Complex3 b) { return {a.re + b.re, a.im + b.im}; }
// Im(a b).
inline float3 imag_of(float2 a, Complex3 b) { return a.x * b.im + a.y * b.re; }

// sum and what the integral over an edge takes at a node with the weight w of 1/R^3. r, d = y', f and the scalars
// tau = y'.(N x v) and s = N.v: the part over R^3 with one r, with two and, over R^5, with three.
inline float3 edge_node(float3 sum, float3 r, float r2, float3 d, float3 f, float tau, float s, float3 a, float w)
{
    if (LAYER == DLP) return sum + (w * dot(r, f)) * cross(d, r);
    const float ra = dot(r, a);
    const float3 g = -ra * (tau * r + s * cross(d, r));
    if (LAYER == SLPN) return sum + w * g;
    const float3 q = cross(d, f), u = cross(r, d);
    return sum + w * (ra * q + dot(a, q) * r - dot(a, u) * f - dot(a, f) * u + 2 * g - (6 * ra * dot(r, q) / r2) * r);
}
// The integral over an edge from the weights w1 of 1/R at its NG nodes. lines has f and tau there, then s, and after the three edges
// the same by powers of t.
template <class G>
inline float3 edge_integral(device const Patch &p, constant Tables &tables, int e, Point x, float3 a,
                            device const float *w1, float3 root, G lines)
{
    float3 sum = 0;
    float3 r[NG];
    float r2[NG];
    const G value = lines + 2 * NG * e, power = lines + 2 * NG * (3 + e);
    edge_nodes(p, e, x, r, r2);
    for (int i = 0; i < NG; ++i)
        sum = edge_node(sum, r[i], r2[i], load(p.dy[NG * e + i]), value[2 * i].xyz, value[2 * i].w, value[2 * i + 1].x, a,
                        w1[i] / r2[i]);
    if (root.z == 0) return sum;
    // A target on an edge's extension has b = 0, and rho below no digit. There b
    // is at least 3e-4 of the distance to the end, which leaves the integrals'
    // first seven digits.
    const float t0 = root.x, a0 = root.y, b = max(root.z, 3e-4f * (abs(t0 + a0) - 1));

    // The remainders of the swap at z = a0 + i b: of g/|t-z|^3
    //   Im(K3 g(z))/b,  K3 = int (t-conj(z))/|t-z|^3 dt - sum lambda (t-conj(z))/|t-z|^2,
    // and of g/|t-z|^5, with K5 from the next even power,
    //   Im((K5 + Re K3/(2 b^2)) g(z) - i K3 g'(z)/(2 b))/b.
    // r(z) is as small as b. rho = r/b, H = R^2/|t-z|^2 with H(z) = -i rho.r'
    // and b H'(z) = -i (r'.r' + b rho.r'' - H)/2 keep all numbers in range.
    const float whole = t0 + a0, b2 = b * b, u1 = (1 + t0) + a0, u2 = (1 - t0) - a0, r1 = sqrt(u1 * u1 + b2),
                rr = sqrt(u2 * u2 + b2);
    const float i3 = u1 < 0 || u2 < 0 ? -4 * whole / (r1 * rr * (u2 * r1 - u1 * rr)) : (u2 * r1 + u1 * rr) / (r1 * rr * b2);
    float2 k3(-4 * whole / ((r1 + rr) * r1 * rr), i3), k5 = 0;
    if (LAYER == DLPN)
        k5 = float2(k3.x * b2 * (rr * rr + rr * r1 + r1 * r1) / (3 * r1 * r1 * rr * rr),
                    i3 * (0.5f * (b2 / (r1 * r1) + b2 / (rr * rr)) + (i3 * b2) * (i3 * b2) / 6));
    for (int i = 0; i < NG; ++i) {
        const float tau = (tables.t[i] - t0) + tables.t_lo[i] - a0, q = tau * tau + b2, w = w1[i] * sqrt(r2[i] / q) / q;
        k3 -= w * float2(tau, 1);
        k5 -= (w * (b2 / q)) * float2(tau, 1);
    }
    k3.y *= b;
    k5.y *= b;

    float3 c[NG];
    recenter(p, e, x, t0, c);
    const float2 z(a0, b), at(whole, b);
    Complex3 rho, d;
    horner(c, z, rho.re, rho.im, d.re, d.im);
    rho.re /= b;
    rho.im /= b;
    float4 vr = power[2 * NG - 2], vi = 0, gr = 0, gi = 0;
    float2 s(power[2 * NG - 1].x, 0);
    for (int i = NG - 2; i >= 0; --i) {
        if (LAYER == DLPN) {
            const float4 g = gr * at.x - gi * at.y + vr;
            gi = gr * at.y + gi * at.x + vi;
            gr = g;
        }
        const float4 v = vr * at.x - vi * at.y + power[2 * i];
        vi = vr * at.y + vi * at.x;
        vr = v;
        s = cmul(s, at) + float2(power[2 * i + 1].x, 0);
    }
    const Complex3 f = {vr.xyz, vi.xyz};
    const float2 tau(vr.w, vi.w), hd = cdot(rho, d), h(hd.y, -hd.x), over = cdiv(float2(1, 0), h),
        h3 = cmul(over, csqrt(over)), k = cmul(k3, h3);
    if (LAYER == DLP) return sum + b * imag_of(cmul(k, cdot(rho, f)), ccross(d, rho));
    const float2 ra = cdot(a, rho);
    const Complex3 g = cadd(cmul(tau, rho), cmul(s, ccross(d, rho)));
    sum -= (LAYER == DLPN ? 2 : 1) * b * imag_of(cmul(k, ra), g);
    if (LAYER == SLPN) return sum;

    const Complex3 q = ccross(d, f), u = ccross(rho, d);
    sum += imag_of(cmul(k, ra), q) + imag_of(cmul(k, cdot(a, q)), rho) - imag_of(cmul(k, cdot(a, u)), f) -
           imag_of(cmul(k, cdot(a, f)), u);
    // M = -6 (r.a) (r.q) r over b^3 and M' over b^2.
    Complex3 bend = {float((NG - 1) * (NG - 2)) * c[NG - 1], 0};
    for (int i = NG - 2; i >= 2; --i) {
        const float3 v = bend.re * z.x - bend.im * z.y + float(i * (i - 1)) * c[i];
        bend.im = bend.re * z.y + bend.im * z.x;
        bend.re = v;
    }
    const Complex3 df = {gr.xyz, gi.xyz}, dq = cadd(ccross(bend, f), ccross(d, df));
    const float2 rq = cdot(rho, q), raq = cmul(ra, rq), h5 = cmul(h3, over);
    const float2 dh = 0.5f * cmul(float2(0, -1), cdot(d, d) + b * cdot(rho, bend) - h);
    const Complex3 m = cmul(-6 * h5, cmul(raq, rho));
    Complex3 dm = cadd(cmul(cmul(cdot(a, d), rq) + b * cmul(ra, cdot(rho, dq)), rho), cmul(raq, d));
    dm = cadd(cmul(-6 * h5, dm), cmul(-2.5f * cmul(over, dh), m));
    return sum + imag_of(k5 + float2(0.5f * k3.x, 0), m) + imag_of(0.5f * float2(k3.y, -k3.x), dm);
}

#if ORDER == 8
// A target's sum in the patch's frame, from what fit_density leaves in g.
template <class G>
inline Sum pair_sum(device const Patch &p, constant Tables &tables, G g, Point t, float3 a, device const float *w1,
                    float omega, device const float *roots)
{
    float moment[NM], integral[NB];
    for (int k = 0; k < NM / 4; ++k) {
        float4 v = 0;
        for (int i = 0; i < NE; ++i) v += w1[i] * g[MOMENT + NM / 4 * i + k];
        for (int j = 0; j < 4; ++j) moment[4 * k + j] = v[j];
    }
    integral[0] = omega;
    Degree<DEG>::integrals(moment, t.hi * float3(1, -0.5f, -0.5f), integral);
    float4 sum[3] = {0, 0, 0};
    for (int k = 0; k < NB + NE; ++k) {
        const float v = k < NB ? integral[k % NB] : w1[k - NB];
        for (int i = 0; i < 3; ++i) sum[i] += v * g[COEFFICIENT + 3 * k + i];
    }
    const float times = LAYER == DLPN ? 2 * dot(a, t.hi) : LAYER == SLPN ? dot(a, t.hi) : 1;
    Sum u = {a.x * sum[0].xyz + a.y * sum[1].xyz + a.z * sum[2].xyz - times * float3(sum[0].w, sum[1].w, sum[2].w), 0};
    if (LAYER != SLP)
        for (int e = 0; e < 3; ++e)
            u.re += edge_integral(p, tables, e, t, a, w1 + 8 * e,
                                  float3(roots[3 * e], roots[3 * e + 1], roots[3 * e + 2]), g + LINES);
    u.re *= PI4 * (LAYER == SLP ? -0.5f : DOUBLE ? p.orientation : 1);
    return u;
}

#if SEPARATE
// Step 7: values(3,m) in the patch's frame.
kernel void translate_edge_integrand8(device const Patch *patches [[buffer(0)]], device const packed_float3 *x [[buffer(1)]],
                                      device const packed_float3 *x_lo [[buffer(2)]], device const int2 *pairs [[buffer(3)]],
                                      device const int *group [[buffer(4)]], constant Tables &tables [[buffer(5)]],
                                      device const float4 *fits [[buffer(6)]], device const float *w1 [[buffer(7)]],
                                      device const float *angle [[buffer(9)]], device const float *roots [[buffer(10)]],
                                      device const packed_float3 *normal [[buffer(11)]],
                                      device packed_float3 *values [[buffer(12)]], uint id [[thread_position_in_grid]])
{
    if (group[id] < 3) return;
    const int patch = pairs[id].x;
    device const Patch &p = patches[patch];
    const Point t = to_local(p, x[id], x_lo[id]);
    values[id] = pair_sum(p, tables, fits + FIT * patch, t, TRACTION ? to_axes(p, normal[id]) : t.hi, w1 + NE * id, angle[id],
                          roots + 9 * id).re;
}
#endif
#endif
#endif
