// ---- The fit. ----

template <int L>
inline void harmonics(float3 x, thread float *b)
{
    const float r2 = dot(x, x);
    b[0] = 1;
    b[1] = x.x;
    b[2] = -0.5f * x.y;
    b[3] = -0.5f * x.z;
    for (int l = 2; l <= L; ++l) {
        thread float *c = b + l * l, *p = b + (l - 1) * (l - 1), *q = b + (l - 2) * (l - 2);
        for (int k = 0; k < 2 * l - 3; ++k) {
            const int m = (k + 1) / 2;
            const float s = 1.f / (l * l - m * m), t = (2 * l - 1) * s;
            c[k] = t * x.x * p[k] - s * r2 * q[k];
        }
        const float re = p[2 * l - 3], im = p[2 * l - 2], s = -0.5f / l;
        c[2 * l - 3] = x.x * re;
        c[2 * l - 2] = x.x * im;
        c[2 * l - 1] = s * (x.y * re - x.z * im);
        c[2 * l] = s * (x.y * im + x.z * re);
    }
}

inline float4 mul(float4 a, float4 b)
{
    return a.x * b + a.y * float4(-b.y, b.x, -b.w, b.z) + a.z * float4(-b.z, b.w, b.x, -b.y) +
           a.w * float4(-b.w, -b.z, b.y, b.x);
}

// Column k of the factors: U above, the inverse of the pivot, L below.
inline void eliminate(int k, thread float4 *c, threadgroup float4 *a, threadgroup int *pivot)
{
    int r = k;
    float most = 0;
    for (int i = k; i < NV; ++i) {
        const float s = dot(c[i], c[i]);
        if (s > most) { most = s; r = i; }
    }
    const float4 d = c[r], inverse = float4(d.x, -d.yzw) / most;
    c[r] = c[k];
    c[k] = d;
    pivot[k] = r;
    threadgroup float4 *l = a + NV * k;
    for (int i = 0; i < k; ++i) l[i] = c[i];
    l[k] = inverse;
    for (int i = k + 1; i < NV; ++i) l[i] = mul(c[i], inverse);
}
inline void forward_step(int k, thread float4 *c, threadgroup const float4 *a, threadgroup const int *pivot)
{
    const int r = pivot[k];
    const float4 u = c[r];
    c[r] = c[k];
    c[k] = u;
    for (int i = k + 1; i < NV; ++i) c[i] -= mul(a[NV * k + i], u);
}
inline void backward(thread float4 *c, threadgroup const float4 *a)
{
    for (int k = NV - 1; k >= 0; --k) {
        const float4 u = mul(a[NV * k + k], c[k]);
        c[k] = u;
        for (int i = 0; i < k; ++i) c[i] -= mul(a[NV * k + i], u);
    }
}

// The packed fields of F = sum n! grad(Im B(n,m)) a(n,m), of degree 7.
inline void monogenic(thread const float4 *a, thread float4 *q)
{
    for (int k = 0; k < 64; ++k) q[k] = 0;
    for (int n = 1, k = 0; n <= 8; ++n) {
        const float f = FACT[n], h = 0.5f * f;
        thread float4 *p = q + (n - 1) * (n - 1);
        for (int m = 1; m <= n; ++m, ++k) {
            const float4 v = a[k], d1 = f * float4(-v.y, v.x, -v.w, v.z), d2 = h * float4(-v.z, v.w, v.x, -v.y),
                         d3 = h * float4(-v.w, -v.z, v.y, v.x);
            if (m < n) p[2 * m] += d1;
            if (m + 1 < n) { p[2 * m + 2] += d2; p[2 * m + 1] -= d3; }
            if (m > 1) { p[2 * m - 2] -= d2; p[2 * m - 3] -= d3; }
            else p[0] -= d3;
        }
    }
}

// The packed gradient, of degree 6, of the field F0 of degree 7.
inline void gradient(thread const float4 *f, thread float3 *g)
{
    for (int k = 0; k < 49; ++k) g[k] = 0;
    for (int n = 1; n <= 7; ++n) {
        thread const float4 *p = f + n * n;
        thread float3 *o = g + (n - 1) * (n - 1);
        o[0].x += p[0].x;
        if (n > 1) { o[1].y += p[0].x; o[2].z += p[0].x; }
        for (int m = 1; m <= n; ++m) {
            const float re = p[2 * m - 1].x, im = p[2 * m].x;
            const int to = m > 1 ? 2 * m - 3 : 0;
            if (m < n) { o[2 * m - 1].x += re; o[2 * m].x += im; }
            if (m + 1 < n) {
                o[2 * m + 1] += float3(0, 0.5f * re, -0.5f * im);
                o[2 * m + 2] += float3(0, 0.5f * im, 0.5f * re);
            }
            o[to] -= float3(0, 0.5f * re, 0.5f * im);
            if (m > 1) o[2 * m - 2] += float3(0, -0.5f * im, 0.5f * re);
        }
    }
}

// What a patch's edge nodes give for every density and target: the harmonics
// s, w = -y'.(y x grad) s over their degree, and the moments' integrands. The
// integral of one harmonic, I[B_k](x) for k = (l,s), is by the addition theorem
//   Omega B_k(x) + 1/l! sum_(h+d=l) int sum_(j+b=s) ((h-1)! d! W(j) T(b)/d!
//                       + h! (d-1)! S(j) (y'.(x x grad) T)(b)/d!)/R dt
// with S = B(h,.)(y), T = d! B(d,.)(x) and W = -y'.(y x grad) S. x x grad steps
// b by one at most. With the steps moved to j, d > 0 has
//   h! (alpha(j) + b/d beta(j)) T(b),  alpha = W/h + i G0,  beta = i G1,
//   G0(j) = (e- S(j+1) + e+ S(j-1))/2,  e+- = y'_2 +- i y'_3,
//   G1(j) = y'_1 S(j) + (e- S(j+1) - e+ S(j-1))/2,
// and beta = -alpha at j = h+1. T of degree d is the sum of T(b-c) T(c) over the
// three c of degree one, so I follows degree by degree, see close_rows. d = 0
// leaves W/l, which fit takes to the weights of 1/R. For each h < DEG the moments
// are alpha(0), Im beta(0), alpha(j) and beta(j) for 0 < j <= h, and alpha(h+1).
inline void edge_harmonics(float3 y, float3 d, thread float *s, thread float *w)
{
    harmonics<TOP>(y, s);
    w[0] = 0;
    for (int n = 1; n <= TOP; ++n) {
        // From L1 B(n,m) = i m B(n,m) and (L2 +- i L3) B(n,m) = i (n+-m+1) B(n,m+-1), L = x x grad.
        thread const float *b = s + n * n;
        thread float *o = w + n * n;
        const float over = -1.f / n;
        o[0] = over * (n + 1) * (d.z * b[1] - d.y * b[2]);
        for (int m = 1; m <= n; ++m) {
            const float re = b[2 * m - 1], im = b[2 * m], pr = m < n ? b[2 * m + 1] : 0, pi = m < n ? b[2 * m + 2] : 0;
            const float qr = m > 1 ? b[2 * m - 3] : b[0], qi = m > 1 ? b[2 * m - 2] : 0;
            const float up = 0.5f * over * (n + m + 1), down = 0.5f * over * (n - m + 1), c = over * m;
            o[2 * m - 1] = up * (d.z * pr - d.y * pi) - down * (d.z * qr + d.y * qi) - c * d.x * im;
            o[2 * m] = up * (d.z * pi + d.y * pr) - down * (d.z * qi - d.y * qr) + c * d.x * re;
        }
    }
}
inline void edge_moments(float3 d, thread const float *s, thread const float *w, thread float *z)
{
    const float y1 = d.x, y2 = 0.5f * d.y, y3 = 0.5f * d.z;
    for (int h = 0; h < DEG; ++h) {
        thread const float *b = s + h * h, *o = w + h * h;
        float sr[DEG + 3], si[DEG + 3];
        sr[0] = b[0];
        si[0] = sr[h + 1] = si[h + 1] = sr[h + 2] = si[h + 2] = 0;
        for (int j = 1; j <= h; ++j) { sr[j] = b[2 * j - 1]; si[j] = b[2 * j]; }
        *z++ = o[0] - 2 * (y2 * si[1] - y3 * sr[1]);
        *z++ = y1 * sr[0] + 2 * (y2 * sr[1] + y3 * si[1]);
        for (int j = 1; j <= h + 1; ++j) {
            const float ur = y2 * sr[j + 1] + y3 * si[j + 1], ui = y2 * si[j + 1] - y3 * sr[j + 1];
            const float lr = y2 * sr[j - 1] - y3 * si[j - 1], li = y2 * si[j - 1] + y3 * sr[j - 1];
            *z++ = (j > h ? 0 : o[2 * j - 1]) - (ui + li);
            *z++ = (j > h ? 0 : o[2 * j]) + (ur + lr);
            if (j > h) break;
            *z++ = li - ui - y1 * si[j];
            *z++ = y1 * sr[j] + ur - lr;
        }
    }
}
kernel void edge_tables(device const Patch *patches [[buffer(0)]], device float *values [[buffer(1)]],
                        device float *moments [[buffer(2)]], constant Call &call [[buffer(3)]],
                        uint2 q [[thread_position_in_grid]])
{
    device const Patch &p = patches[call.first + int(q.y)];
    const float3 d = load(p.dy[q.x]);
    float s[NS], w[NS], z[NM];
    edge_harmonics(load(p.y[q.x]), d, s, w);
    edge_moments(d, s, w, z);
    device float *v = values + 2 * NS * (NE * q.y + q.x), *o = moments + NM * (NE * q.y + q.x);
    for (int k = 0; k < NS; ++k) { v[2 * k] = s[k]; v[2 * k + 1] = w[k]; }
    for (int k = 0; k < NM; ++k) o[k] = z[k];
}

// Fit the 36 Koornwinder modes on one patch: a threadgroup of 72 threads, one
// for each column of the matrix and one for each mode. A mode, unlike the unit
// density of a node, is smooth, and its fit loses no digits against that of the
// density. Out go the coefficients that a target's integrals of the harmonics
// and weights of 1/R are contracted with, by coefficient, component and mode,
// and for DLPn y' F0 and y'.f by edge node. Stokes keeps the quaternions a of
// the modes as scalars, (4,36,36,P): a F0 of the density p Q, Q a quaternion, is
// that of p times Q from the right.
kernel void fit(device const Patch *patches [[buffer(0)]], device const float *values [[buffer(1)]],
                constant Tables &tables [[buffer(2)]], constant Call &call [[buffer(3)]],
                device float *coefficients [[buffer(4)]], threadgroup float4 *a [[threadgroup(0)]],
                threadgroup float *phi [[threadgroup(1)]], threadgroup int *pivot [[threadgroup(2)]],
                uint group [[threadgroup_position_in_grid]], uint thread_id [[thread_position_in_threadgroup]])
{
    device const Patch &p = patches[call.first + int(group)];
    const int id = thread_id, mode = id - NV;
    float4 c[NV];
    if (id < NV) {
        // Row id: the columns n! grad(Im B(n,m)), pure vectors, and for the SLP n! Im B(n,m).
        float b[NS];
        harmonics<TOP>(load(p.x[id]), b);
        for (int n = 1, k = 0; n <= 8; ++n)
            for (int m = 1; m <= n; ++m, ++k) {
                thread const float *o = b + (n - 1) * (n - 1);
                const float f = FACT[n], h = 0.5f * f, im0 = m < n ? o[2 * m] : 0;
                const float imp = m + 1 < n ? o[2 * m + 2] : 0, rep = m + 1 < n ? o[2 * m + 1] : 0;
                const float imm = m > 1 ? o[2 * m - 2] : 0, rem = m > 1 ? o[2 * m - 3] : o[0];
                a[NV * k + id] = float4(0, f * im0, h * (imp - imm), -h * (rep + rem));
                if (LAYER == SLP && EQUATION != STOKES) phi[NV * k + id] = f * b[(n * n + 2 * m) % NS];
            }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < NV; ++i) {
        if (id < NV) c[i] = a[NV * id + i];
        else if (DOUBLE || EQUATION == STOKES) c[i] = float4(tables.mode[mode][i], 0, 0, 0);
        else c[i] = float4(0, (p.orientation * tables.mode[mode][i]) * load(p.n[i]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id == 0) eliminate(0, c, a, pivot);
    for (int k = 0; k < NV; ++k) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (id <= k) continue;
        forward_step(k, c, a, pivot);
        if (id == k + 1 && id < NV) eliminate(id, c, a, pivot);
    }
    if (id < NV) return;
    backward(c, a);
    if (EQUATION == STOKES) {
        device float *out = coefficients + 4 * NV * (ulong(NV) * (call.first + group) + mode);
        for (int k = 0; k < NV; ++k)
            for (int j = 0; j < 4; ++j) out[4 * k + j] = c[k][j];
        return;
    }

    float4 f[NS];
    if (LAYER == SLP) {
        // The potential Phi - Psi: Psi is the fit of Phi's values at the nodes.
        float4 d[NV], psi[64];
        for (int i = 0; i < NV; ++i) {
            d[i] = 0;
            for (int k = 0; k < NV; ++k) d[i] += phi[NV * k + i] * c[k];
        }
        for (int k = 0; k < NV; ++k) forward_step(k, d, a, pivot);
        backward(d, a);
        monogenic(d, psi);
        for (int k = 0; k < NS; ++k) f[k] = k < 64 ? -psi[k % 64] : 0;
        for (int n = 1, k = 0; n <= 8; ++n)
            for (int m = 1; m <= n; ++m, ++k) f[(n * n + 2 * m) % NS] += FACT[n] * c[k];
    } else monogenic(c, f);

    // The fields u at the target: F0, P0, f, or grad F0 and F0.
    float4 u[NB];
    if (LAYER == DLPN) {
        float3 g[49];
        gradient(f, g);
        for (int k = 0; k < NB; ++k) u[k] = float4(k < 49 ? g[k % 49] : 0, f[k].x);
    } else for (int k = 0; k < NB; ++k) u[k] = LAYER == SLPN ? float4(f[k].yzw, 0) : float4(f[k].x, 0, 0, 0);
    const float scale = PI4 * (LAYER == DLP || LAYER == DLPN ? -p.orientation : LAYER == SLP ? 1 / p.alpha : 1);
    device float *out = coefficients + NC * NV * group + mode;
    for (int k = 0; k < NB; ++k)
        for (int j = 0; j < K; ++j) out[NV * (K * k + j)] = scale * u[k][j];
    for (int i = 0; i < NE; ++i) {
        device const float *v = values + 2 * NS * (NE * group + i);
        const float3 d = load(p.dy[i]);
        float4 at = 0, e = 0;
        float3 du = 0;
        for (int k = 0; k < NS; ++k) at += v[2 * k] * f[k];
        for (int k = 0; k < NB; ++k) {
            e += v[2 * k + 1] * u[k];
            if (LAYER == DLPN) du += v[2 * k] * u[k].xyz;
        }
        const float dot_f = dot(d, at.yzw);
        if (LAYER == DLP || LAYER == SLP) e.x += dot_f;
        else if (LAYER == SLPN) e.xyz -= d * at.x + cross(d, at.yzw);
        else e += float4(cross(du, d), dot_f);
        for (int j = 0; j < K; ++j) out[NV * (K * (NB + i) + j)] = scale * e[j];
        if (LAYER == DLPN) {
            const float4 h = scale * float4(d * at.x, dot_f);
            for (int j = 0; j < 4; ++j) out[NV * (K * (NB + NE) + 4 * i + j)] = h[j];
        }
    }
}
