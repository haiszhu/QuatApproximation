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
#if EQUATION != 2
// Step 4 one by one leaves one array, fit(FIT,P), for step 7: the moments of a patch, then the coefficients, those of the density
// for Laplace and those of the 36 modes for Helmholtz. The merged kernels have an array for each.
typedef conditional_t<EQUATION == LAPLACE, float, float4> Column;
enum {
    COLUMNS = EQUATION == LAPLACE ? 1 : NV / 4,
    MOMENTS = NM * NE,
    FIT = MOMENTS + (NC * COLUMNS * int(sizeof(Column) / 4) + 3) / 4 * 4
};
kernel void edge_tables(device const Patch *patches [[buffer(0)]], device float *values [[buffer(1)]],
                        device float *moments [[buffer(2)]], constant Call &call [[buffer(3)]],
                        uint2 q [[thread_position_in_grid]])
{
    device const Patch &p = patches[call.first + int(q.y)];
    const float3 d = load(p.dy[q.x]);
    float s[NS], w[NS], z[NM];
    edge_harmonics(load(p.y[q.x]), d, s, w);
    edge_moments(d, s, w, z);
    device float *v = values + 2 * NS * (NE * q.y + q.x), *o = moments + (SEPARATE ? FIT : MOMENTS) * q.y + NM * q.x;
    for (int k = 0; k < NS; ++k) { v[2 * k] = s[k]; v[2 * k + 1] = w[k]; }
    for (int k = 0; k < NM; ++k) o[k] = z[k];
}
#endif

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
#if SEPARATE && EQUATION == 1
    device float *out = coefficients + FIT * group + MOMENTS + mode;
#else
    device float *out = coefficients + NC * NV * group + mode;
#endif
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

#if EQUATION == 0 && SEPARATE
// The Laplace fit of a density, a thread a coefficient: the modes' coefficients by those of the density.
kernel void fit_density8(device const float4 *coefficients [[buffer(0)]], device const float4 *sigma [[buffer(1)]],
                         constant Tables &tables [[buffer(2)]], device float *fits [[buffer(3)]],
                         uint2 q [[thread_position_in_grid]])
{
    device const float4 *c = coefficients + NV / 4 * (NC * q.y + q.x), *s = sigma + NV / 4 * q.y;
    float sum = 0;
    for (int m = 0; m < NV; ++m) {
        float v = 0;
        for (int j = 0; j < NV / 4; ++j) v += dot(load4(tables.to_mode[m] + 4 * j), s[j]);
        sum += c[m / 4][m % 4] * v;
    }
    fits[FIT * q.y + MOMENTS + q.x] = sum;
}
#endif

#if EQUATION == 2
// ---- The Stokes fits of a density. ----
//
// With N the normal of the edges' winding, a the target's normal, grad the
// surface gradient, F_j = grad f_j, k = div N, V = r/R^3, Q = r r/R^3,
// T = r r r/R^5, C[m] the Cauchy integral of the quaternion density m, F its fit,
//   4 pi C[m] = Omega F + int [N[F0] + y'.f, N[f] - y' F0 - y' x f]/R dt,
// and for v = f and g = sum N_j F_j - (div f) N
//   W[v] = grad(N.v) + (div v - k N.v) N,
// the velocities and tractions of the density f are
//   8 pi S    = Phi4 - x_m Phi_m:  Phi_m = 4 pi grad S[f_m],  Phi4_i = 4 pi (S[f_i] + d_i S[y.f]),
//   4 pi D    = -Phi4 + x_m Phi_m + int y' x Q f dt:
//               Phi_m = 4 pi vec C[F_m],  Phi4_i = 4 pi (C_0[f_i] + C_i[sum y_j F_j]),
//   4 pi t[S] = a_m Phi_m - (a.x) Phi4 - int (y'.(N x f) Q a + (N.f) y' x Q a) dt:
//               Phi4 = 4 pi vec C[W[f]],  Phi_mi = 4 pi (C_i[y_m W[f] + s e_m + (f_m - 2 N_m s) N] + C_m[f_i N]),
//   4 pi t[D] = a_m Phi_m - 2 (a.x) Phi4 + int ((a.V) q + (a.q) V - (a.p) f - (a.f) p
//               - 2 (y'.(N x g) Q a + s y' x Q a) - 6 (T a) q) dt,  p = V x y',  q = y' x f:
//               Phi4 = 4 pi vec C[W[g]],
//               Phi_mi = 4 pi (C_i[2 y_m W[g] + 2 s e_m + (g_m - 4 N_m s) N - F_m] + C_m[g_i N - F_i]),
// with s = N.v. grad S[s] is the vector part of C[[0,s N]]. So a layer is
// sums of twelve functions Phi of the target, in the integrals of the harmonics
// and the weights of 1/R, and an integral over the edges.

enum {
    FITS = LAYER == SLP ? 4 : 7,                    // densities to fit
    // The group's float4: the twelve functions' coefficients, by harmonic and
    // edge node, the edges' densities at the nodes and as powers of t, and room
    // for the steps on the way. A step has its input and its output there.
    COEFFICIENT = 0,
    LINES = 3 * (NB + NE),
    ROOM = LINES + (LAYER == SLP ? 0 : 4 * NE),
    MOMENT = ROOM,                                  // [edge node][NM/4], when the rest is done
    INPUT = ROOM,                                   // [fit][node], then the fits' quaternions
    MODES = INPUT + NV * FITS,                      // [fit][mode]
    DENSITY = MODES + NV * FITS,                    // f, f less that of the first node, g
    POTENTIAL = INPUT + NV * FITS,                  // for the SLP, [3][node], then fits
    FIELD = LAYER == SLP ? POTENTIAL + 3 * NV : MODES, // [fit][64], then for the SLP [3][81]
    FIT = MOMENT + NE * NM / 4                      // what step 7 takes: the coefficients, the lines and the moments
};

// N at a node, less e3: a difference of the normals has no large part.
inline float3 tilt(device const Patch &p, int j)
{
    const float3 n = p.orientation * load(p.n[j]);
    return float3(n.xy, n.z > 0 ? -dot(n.xy, n.xy) / (1 + n.z) : n.z - 1);
}
// The dual vectors of the parameters at a node: grad = A d/du + B d/dv.
inline void dual(device const Patch &p, constant Tables &t, int j, float3 n, thread float3 &a, thread float3 &b)
{
    float3 xu = 0, xv = 0;
    for (int i = 0; i < NV; ++i) { xu += t.du[j][i] * load(p.x[i]); xv += t.dv[j][i] * load(p.x[i]); }
    a = cross(xv, n);
    b = cross(n, xu);
    const float jacobian = dot(xu, a);
    a /= jacobian;
    b /= jacobian;
}
// The columns grad v_l of a density.
inline float3x3 surface_gradient(constant Tables &t, int j, threadgroup const float4 *v, float3 a, float3 b)
{
    float3 u = 0, w = 0;
    for (int i = 0; i < NV; ++i) { u += t.du[j][i] * (v[i] - v[0]).xyz; w += t.dv[j][i] * (v[i] - v[0]).xyz; }
    return float3x3(u.x * a + w.x * b, u.y * a + w.y * b, u.z * a + w.z * b);
}

// The densities to fit at the nodes and those of the edges' integrals. false
// is the first step, for the DLPn's g.
inline void surface_density(device const Patch &p, constant Tables &t, int j, bool last, threadgroup float4 *g)
{
    threadgroup const float4 *f = g + DENSITY, *df = f + NV;
    threadgroup float4 *q = g + INPUT + j, *second = g + DENSITY + 2 * NV;
    const float3 n = p.orientation * load(p.n[j]), y = load(p.x[j]), fj = f[j].xyz;
    if (LAYER == SLP) {
        for (int m = 0; m < 3; ++m) q[NV * m] = float4(0, fj[m] * n);
        q[3 * NV] = float4(0, dot(y, fj) * n);
        return;
    }
    float3 a, b;
    dual(p, t, j, n, a, b);
    const float3x3 df_j = surface_gradient(t, j, df, a, b);
    if (LAYER == DLP) {
        for (int m = 0; m < 3; ++m) {
            q[NV * m] = float4(fj[m], 0, 0, 0);
            q[NV * (3 + m)] = float4(0, df_j[m]);
        }
        q[(6 % FITS) * NV] = float4(0, df_j * y);
        return;
    }
    if (!last) {
        second[j] = float4(df_j * n - (df_j[0].x + df_j[1].y + df_j[2].z) * n, 0);
        return;
    }
    const float3 v = LAYER == DLPN ? second[j].xyz : fj;
    const float3x3 dv = LAYER == DLPN ? surface_gradient(t, j, second, a, b) : df_j;
    float3 u = 0, w = 0;
    for (int i = 0; i < NV; ++i) { const float3 c = tilt(p, i); u += t.du[j][i] * c; w += t.dv[j][i] * c; }
    const float3x3 dn(u.x * a + w.x * b, u.y * a + w.y * b, u.z * a + w.z * b);
    const float s = dot(n, v), times = LAYER == DLPN ? 2 : 1;
    const float3 W = dn * v + dv * n + (dv[0].x + dv[1].y + dv[2].z - (dn[0].x + dn[1].y + dn[2].z) * s) * n;
    q[(6 % FITS) * NV] = float4(0, W);
    for (int m = 0; m < 3; ++m) {
        float3 e = 0;
        e[m] = times * s;
        const float3 less = LAYER == DLPN ? df_j[m] : 0;
        q[NV * m] = float4(0, times * y[m] * W + e + (v[m] - 2 * times * n[m] * s) * n - less);
        q[NV * (3 + m)] = float4(0, v[m] * n - less);
    }
}
// At edge node i: f for the DLP, y'.(N x f) and N.f for t[S], f, y'.(N x g) and N.g for t[D].
inline void edge_density(device const Patch &p, constant Tables &t, int i, threadgroup float4 *g)
{
    threadgroup const float4 *f = g + DENSITY, *df = f + NV, *second = df + NV;
    float3 v = 0, u = 0, n = 0;
    for (int j = 0; j < NV; ++j) {
        const float c = t.edge[i][j];
        v += c * df[j].xyz;
        if (LAYER == DLPN) u += c * second[j].xyz;
        if (LAYER != DLP) n += c * tilt(p, j);
    }
    v += f[0].xyz;
    n = normalize(n + float3(0, 0, 1));
    if (LAYER == SLPN) u = v;
    g[LINES + 2 * i] = float4(v, dot(load(p.dy[i]), cross(n, u)));
    g[LINES + 2 * i + 1] = dot(n, u);
}

// The coefficients of the Phi from the fits' fields, at the harmonics or at an
// edge node: value has the field's, or its y' forms and N there.
inline void combine(threadgroup float4 *c, int fit, float4 value)
{
    const float3 v = value.yzw;
    if (LAYER == SLP || LAYER == DLP) {
        const int m = LAYER == SLP ? fit : fit - 3;
        if (m >= 0 && m < 3) c[m].xyz += v;
        else if (m == 3) for (int i = 0; i < 3; ++i) c[i].w += v[i];
        else c[fit].w += value.x;
        return;
    }
    if (fit < 3) c[fit].xyz += v;
    else if (fit < 6) for (int m = 0; m < 3; ++m) c[m][fit - 3] += v[m];
    else for (int i = 0; i < 3; ++i) c[i].w += v[i];
}

// The threads of a group take the density of a patch through its fits to what step 7 needs, the first FIT of g.
// fit(4,36,36) is the inverse of the fits.
inline void fit_density(device const Patch &p, constant Tables &tables, device const float *density,
                        device const float4 *fit, threadgroup float4 *g, uint id, uint threads)
{
#define STEP threadgroup_barrier(mem_flags::mem_threadgroup)
#define SHARE(i, count) for (int i = id; i < count; i += threads)
    SHARE(j, NV) {
        const float3 f = load(density + 3 * j);
        g[DENSITY + j] = float4(to_axes(p, f), 0);
        g[DENSITY + NV + j] = float4(to_axes(p, f - load(density)), 0);
    }
    STEP;
    if (LAYER == DLPN) {
        SHARE(j, NV) surface_density(p, tables, j, false, g);
        STEP;
    }
    SHARE(j, NV) surface_density(p, tables, j, true, g);
    if (LAYER != SLP) SHARE(i, NE) edge_density(p, tables, i, g);
    STEP;
    if (LAYER != SLP)
        SHARE(i, 2 * NE) {
            const int e = i / 16, k = i / 2 % 8;
            float4 v = 0;
            for (int j = 0; j < 8; ++j) v += tables.power[k][j] * g[LINES + 16 * e + 2 * j + i % 2];
            g[LINES + 2 * NE + i] = v;
        }
    // To the modes and to the fits' quaternions.
    SHARE(i, FITS * NV) {
        float4 v = 0;
        for (int j = 0; j < NV; ++j) v += tables.to_mode[i % NV][j] * g[INPUT + i - i % NV + j];
        g[MODES + i] = v;
    }
    STEP;
    SHARE(i, FITS * NV) {
        float4 v = 0;
        for (int m = 0; m < NV; ++m) v += mul(fit[NV * m + i % NV], g[MODES + i - i % NV + m]);
        g[INPUT + i] = v;
    }
    STEP;
    if (LAYER == SLP) {
        // The potentials are Phi - Psi: Psi is the fit of Phi's values at the nodes.
        SHARE(j, NV) {
            float b[NS];
            harmonics<TOP>(load(p.x[j]), b);
            for (int r = 0; r < 3; ++r) {
                float4 v = 0;
                for (int n = 1, k = 0; n <= 8; ++n)
                    for (int m = 1; m <= n; ++m, ++k) v += FACT[n] * b[(n * n + 2 * m) % NS] * g[INPUT + NV * r + k];
                g[FIELD + NV * r + j] = v;
            }
        }
        STEP;
        SHARE(i, 3 * NV) {
            float4 v = 0;
            for (int j = 0; j < NV; ++j) v += tables.to_mode[i % NV][j] * g[FIELD + i - i % NV + j];
            g[FIELD + 3 * NV + i] = v;
        }
        STEP;
        SHARE(i, 3 * NV) {
            float4 v = 0;
            for (int m = 0; m < NV; ++m) v += mul(fit[NV * m + i % NV], g[FIELD + 3 * NV + i - i % NV + m]);
            g[(LAYER == SLP ? POTENTIAL : 0) + i] = v;
        }
        STEP;
    }
    // The fields of the fits.
    SHARE(r, FITS) {
        float4 a[NV], f[64];
        for (int k = 0; k < NV; ++k) a[k] = g[INPUT + NV * r + k];
        monogenic(a, f);
        for (int k = 0; k < 64; ++k) g[FIELD + 64 * r + k] = f[k];
        if (LAYER != SLP || r == 3) continue;
        threadgroup float4 *o = g + FIELD + 64 * FITS + NS * r;
        for (int k = 0; k < NV; ++k) a[k] = g[POTENTIAL + NV * r + k];
        monogenic(a, f);
        for (int k = 0; k < NS; ++k) o[k] = k < 64 ? -f[k % 64] : 0;
        for (int n = 1, k = 0; n <= 8; ++n)
            for (int m = 1; m <= n; ++m, ++k) o[(n * n + 2 * m) % NS] += FACT[n] * g[INPUT + NV * r + k];
    }
    STEP;
    SHARE(k, NB) {
        threadgroup float4 *c = g + COEFFICIENT + 3 * k;
        for (int i = 0; i < 3; ++i) c[i] = 0;
        if (k < 64) for (int r = 0; r < FITS; ++r) combine(c, r, g[FIELD + 64 * r + k]);
        if (LAYER == SLP) for (int i = 0; i < 3; ++i) c[i].w += g[FIELD + 64 * FITS + NS * i + k].x;
    }
    SHARE(i, NE) {
        const float3 d = load(p.dy[i]);
        float s[NS], w[NS];
        edge_harmonics(load(p.y[i]), d, s, w);
        threadgroup float4 *c = g + COEFFICIENT + 3 * (NB + i);
        for (int j = 0; j < 3; ++j) c[j] = 0;
        for (int r = 0; r < FITS; ++r) {
            float4 at = 0, e = 0;
            for (int k = 0; k < 64; ++k) { at += s[k] * g[FIELD + 64 * r + k]; e += w[k] * g[FIELD + 64 * r + k]; }
            combine(c, r, float4(e.x + dot(d, at.yzw), e.yzw - d * at.x - cross(d, at.yzw)));
        }
        if (LAYER != SLP) continue;
        for (int j = 0; j < 3; ++j) {
            float4 at = 0;
            float e = 0;
            for (int k = 0; k < NS; ++k) {
                const float4 f = g[FIELD + 64 * FITS + NS * j + k];
                at += s[k] * f;
                e += w[k] * f.x;
            }
            c[j].w += e + dot(d, at.yzw);
        }
    }
    STEP;
    SHARE(i, NE) {
        const float3 d = load(p.dy[i]);
        float s[NS], w[NS], z[NM];
        edge_harmonics(load(p.y[i]), d, s, w);
        edge_moments(d, s, w, z);
        for (int k = 0; k < NM / 4; ++k) g[MOMENT + NM / 4 * i + k] = float4(z[4 * k], z[4 * k + 1], z[4 * k + 2], z[4 * k + 3]);
    }
    STEP;
#undef STEP
#undef SHARE
}

#if SEPARATE
// Step 4, for all patches, a threadgroup a patch: fits(4,FIT,P).
kernel void fit_density8(device const Patch *patches [[buffer(0)]], device const float4 *inverse [[buffer(1)]],
                         device const float *sigma [[buffer(2)]], constant Tables &tables [[buffer(3)]],
                         device float4 *fits [[buffer(4)]], threadgroup float4 *g [[threadgroup(0)]],
                         uint patch [[threadgroup_position_in_grid]], uint id [[thread_position_in_threadgroup]],
                         uint threads [[threads_per_threadgroup]])
{
    fit_density(patches[patch], tables, sigma + 3 * NV * patch, inverse + ulong(NV * NV) * patch, g, id, threads);
    for (int i = id; i < FIT; i += threads) fits[FIT * patch + i] = g[i];
}
#endif
#endif
