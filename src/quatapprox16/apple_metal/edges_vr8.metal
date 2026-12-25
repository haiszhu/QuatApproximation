// ---- The edges seen from a target. ----

// The principal root.
inline float2 csqrt(float2 a)
{
    const float r = length(a), t = sqrt(0.5f * (r + abs(a.x)));
    if (t == 0) return 0;
    const float q = 0.5f * a.y / t;
    return a.x >= 0 ? float2(t, q) : float2(abs(q), a.y < 0 ? -t : t);
}
// The argument of a, as quarter turns and the rest: a sum of these has the
// error of its small parts only.
inline float whole_angle(float2 a, float sign, thread int &quarters)
{
    int n = 0;
    if (abs(a.y) > abs(a.x)) { n = a.y > 0 ? 1 : -1; a = a.y > 0 ? float2(a.y, -a.x) : float2(-a.y, a.x); }
    else if (a.x < 0) { n = a.y < 0 ? -2 : 2; a = -a; }
    quarters += sign < 0 ? -n : n;
    return sign * atan(a.y / a.x);
}
inline float2 upper(float2 z) { return float2(z.x, max(abs(z.y), 1e-12f)); }

// The parameter t0 of an edge next to the target.
inline float nearest(device const Patch &p, int e, Point x)
{
    device const float (*a)[3] = p.edge[e];
    const float3 c0 = load(a[0]) - x.hi;
    float t0 = 0;
    for (int it = 0; it < 3; ++it) {
        float3 v = load(a[7]), d = 0;
        for (int i = 6; i >= 0; --i) { d = d * t0 + v; v = v * t0 + (i ? load(a[i]) : c0); }
        t0 = clamp(t0 - dot(v, d) / dot(d, d), -1.5f, 1.5f);
    }
    return t0;
}
// An edge minus the target in powers of t - t0. The constant is as small as the
// distance and its rounding errors are too, so that a root t0 + z, |z| about the
// distance, has all its digits.
inline void recenter(device const Patch &p, int e, Point x, float t0, thread float3 *c)
{
#pragma METAL fp contract(off)
    device const float (*a)[3] = p.edge[e], (*a_lo)[3] = p.edge_lo[e];
    for (int i = 0; i < 8; ++i) c[i] = load(a[i]);
    float3 v = c[7], error = load(a_lo[7]);
    for (int i = 6; i >= 0; --i) {
        const float3 q = v * t0, w = q + c[i], b = w - q;
        error = error * t0 + ((fma(v, float3(t0), -q) + ((q - (w - b)) + (c[i] - b))) + load(a_lo[i]));
        v = w;
    }
    for (int k = 0; k < 7; ++k)
        for (int i = 6; i >= k; --i) c[i] = fma(float3(t0), c[i + 1], c[i]);
    c[0] = difference(v, error, x.hi, x.lo).hi;
}

// Value and derivative at z of the polynomial of degree 7.
inline void horner(thread const float3 *c, float2 z, thread float3 &pr, thread float3 &pi, thread float3 &dr,
                   thread float3 &di)
{
    pr = c[7];
    pi = dr = di = 0;
    for (int i = 6; i >= 0; --i) {
        const float3 s = dr * z.x - di * z.y + pr, v = pr * z.x - pi * z.y + c[i];
        di = dr * z.y + di * z.x + pi;
        dr = s;
        pi = pr * z.y + pi * z.x;
        pr = v;
    }
}

// The root z of R^2 with Im z > 0. A step solves the linear part of the edge
// exactly,
//   dz = -F/(G+S),  S^2 = G^2 - A F,  F = r.r,  G = r.r',  A = r'.r',
// so its error is the curvature times dz^2 however close the two conjugate
// roots are. False if the last step is not small. Then z is the first step's,
// the root of the edge's tangent, which tells whether the edge is close.
inline bool distance_root(thread const float3 *c, thread float2 &z)
{
    float2 step = 0, first = 0;
    z = 0;
    for (int it = 0; it < 5; ++it) {
        float3 pr, pi, dr, di;
        horner(c, z, pr, pi, dr, di);
        const float2 f(dot(pr, pr) - dot(pi, pi), 2 * dot(pr, pi)), g(dot(pr, dr) - dot(pi, di), dot(pr, di) + dot(pi, dr)),
            a(dot(dr, dr) - dot(di, di), 2 * dot(dr, di));
        float2 s = csqrt(cmul(g, g) - cmul(a, f));
        if (s.y < 0) s = -s;
        step = -cdiv(f, g + s);
        z = upper(z + step);
        if (it == 0) first = z;
    }
    const bool found = length(step) <= 1e-3f * z.y + 1e-6f;
    if (!found) z = first;
    return found;
}

// Weights at the nodes of one edge for a target, r = y - x and r2 = R^2: w1 of
// 1/R, with LINE line of r/R^3, and the edge's part of the solid angle. A root
// outside the ellipse leaves the plain Gauss rule. One inside takes the
// singularity swap 1/R = g/|t-z|, for whose factor 1/|t-z| the rule lambda is
// exact with degree 7.
constant bool LINE = LAYER == DLPN && EQUATION != STOKES;
struct Edge {
    float w1[8];
    float3 line[8];
    float3 root;                                    // t0 and z of the swap, or 0
    float omega;
    int quarters;                                   // to subtract from omega, times pi/2
    bool failed;                                    // the edge needs a root that was not found
};

// The angle: with the target's gauge along e3 the edge is gamma = X+iY at
// height Z, and adds
//   -int Im(gamma'/gamma) (1+Z/R) dt.
// The first part is the change of arg gamma, exact from the ends. The second
// has the poles w and conj(w) of the projected root gamma(w) = 0. With H =
// R^2/|t-z|^2, G = Z/sqrt(H) and c = G(w) it gives
//   -sum lambda (G Im(gamma'/gamma) - Im(c/(t-w))) - Im(c J),
//   J = int dt/((t-w)|t-z|),
// where c J is the change of log((P+c|t-z|)/(t-w)), P = (w-a)(t-a)+b^2 and
// z = a+ib. t and the roots here are less t0.
//
// Next to w both terms of a node are large. With gamma = (t-w) Q they are
//   G Im(Q'/Q) + Im((G-G(w))/(t-w)),
// and the divided differences of the polynomials Z and H have no difference of
// close numbers. Nor has H itself, the quotient of R^2 by (t-z)(t-conj(z)).
inline bool swapped_angle(thread const float3 *c, float2 z, float t0, thread const float *t, float2 first, float2 last,
                          thread const float *lambda, thread const float *h, thread const float *slope,
                          thread const float3 *r, thread float &omega, thread int &quarters)
{
    const float a = z.x, b = z.y;
    const float2 along = last - first;
    float2 w(a, first.y * along.x - first.x * along.y > 0 ? -b : b), step = 0;
    float3 pr, pi, dr, di;
    // On the side of the chord on which the target lies, w starts at z or conj(z).
    for (int it = 0; it < 5; ++it) {
        horner(c, w, pr, pi, dr, di);
        step = -cdiv(float2(pr.x - pi.y, pi.x + pr.y), float2(dr.x - di.y, di.x + dr.y));
        w += step;
    }
    // Right above a straight edge both sides give the same angle.
    if (abs(w.y) < 1e-12f) w.y = w.y < 0 ? -1e-12f : 1e-12f;

    float quotient[15];
    float2 hw = 0, zw = c[7].z;
    quotient[13] = quotient[14] = 0;
    for (int k = 12; k >= 0; --k) {
        float f = 0;
        for (int i = max(k - 5, 0); i <= min(k + 2, 7); ++i) f += dot(c[i], c[k + 2 - i]);
        quotient[k] = f + 2 * a * quotient[k + 1] - (a * a + b * b) * quotient[k + 2];
        hw = cmul(hw, w) + float2(quotient[k], 0);
    }
    for (int k = 6; k >= 0; --k) zw = cmul(zw, w) + float2(c[k].z, 0);
    const float2 root = csqrt(hw), cz = cdiv(zw, root);

    float sum = 0;
    for (int i = 0; i < 8; ++i) {
        const float2 delta(t[i] - w.x, -w.y);
        const float s = sqrt(h[i]), g = r[i].z / s, d2 = dot(delta, delta);
        if (d2 > 0.1f) {
            sum -= lambda[i] * (slope[i] * g - cmul(cz, conj(delta)).y / d2);
            continue;
        }
        float2 q = 0, value = 0, dq = 0, dz = 0, p = c[7].z, dh = 0, v = quotient[12];
        for (int k = 6; k >= 0; --k) {
            q = cmul(q, w) + c[k + 1].xy;
            dq = dq * t[i] + value;
            value = value * t[i] + q;
            dz = dz * t[i] + p;
            p = cmul(p, w) + float2(c[k].z, 0);
        }
        for (int k = 11; k >= 0; --k) {
            dh = dh * t[i] + v;
            v = cmul(v, w) + float2(quotient[k], 0);
        }
        dz = (dz - cdiv(cmul(zw, dh), cmul(root, root + float2(s, 0)))) / s;
        sum -= lambda[i] * (g * cdiv(dq, value).y + dz.y);
    }

    const float s = cz.x < 0 ? -1 : 1;
    const float2 d(w.x - a, w.y);
    const float u1 = (1 + t0) + a, u2 = (1 - t0) - a, r1 = length(float2(u1, b)), r2 = length(float2(u2, b));
    const float2 p1 = -u1 * d + float2(b * b, 0) + (s * r1) * cz, p2 = u2 * d + float2(b * b, 0) + (s * r2) * cz;
    float2 turn = cmul(cmul(p1, conj(p2)), cmul(float2((t0 - 1) + w.x, w.y), float2((t0 + 1) + w.x, -w.y)));
    float theta = whole_angle(turn, s, quarters);
    turn = cmul(last, conj(first));
    theta += whole_angle(turn, 1, quarters);
    if (turn.x < 0 && (turn.y < 0) != (w.y < 0)) quarters += w.y < 0 ? -4 : 4;
    // The angle jumps by 4 pi right under an edge, where the face beyond a right
    // angle has its targets. They take the outer side whatever the rounding.
    if (turn.x < 0 && s > 0 && w.y > 0 && w.y < 1e-5f * b) quarters -= 8;
    omega += sum - theta;
    return length(step) <= 1e-3f * abs(w.y) + 1e-6f;
}

inline Edge edge_weights(device const Patch &p, constant Tables &t, int e, Point x)
{
    float3 c[8];
    const float t0 = nearest(p, e, x);
    recenter(p, e, x, t0, c);
    Edge out;
    float3 r[8];
    float r2[8], slope[8];
    for (int i = 0; i < 8; ++i) {
        r[i] = (load(p.y[8 * e + i]) - x.hi) + (load(p.y_lo[8 * e + i]) - x.lo);
        r2[i] = dot(r[i], r[i]);
        device const float *d = p.dy[8 * e + i];
        slope[i] = d[1] * r[i].x - d[0] * r[i].y;
    }
    out.omega = 0;
    out.quarters = 0;
    float2 z;
    const bool found = distance_root(c, z);
    const float a = z.x, b = z.y, whole = t0 + a;
    const bool outside = whole * whole * t.ellipse[0] + b * b * t.ellipse[1] >= 1, swap = found && !outside;
    out.failed = !found && !outside;
    out.root = swap ? float3(t0, z) : 0;
    if (!swap) {
        for (int i = 0; i < 8; ++i) {
            // (1+Z/R)/|gamma|^2, for Z < 0 without the difference.
            const float height = r[i].z, distance = sqrt(r2[i]), w = t.w[i] / distance;
            out.w1[i] = w;
            out.omega -= slope[i] * w * (height < 0 ? 1 / (distance - height)
                                                    : (distance + height) / dot(r[i].xy, r[i].xy));
            if (LINE) out.line[i] = (w / r2[i]) * r[i];
        }
        return out;
    }

    // The moments of P_k(t)/|t-z|. That d/dt (P_(k+1)-P_(k-1)) |t-z| integrates to
    // zero gives them upward in k.
    const float u1 = (1 + t0) + a, u2 = (1 - t0) - a, b2 = b * b, r1 = sqrt(u1 * u1 + b2), rr = sqrt(u2 * u2 + b2);
    const float s1 = r1 + abs(u1), s2 = rr + abs(u2), size = whole * whole + b2;
    float m[8], lambda[8], h[8], q[8], tau[8];
    m[0] = log(u1 < 0 ? s2 / s1 : u2 < 0 ? s1 / s2 : s1 * s2 / b2);
    m[1] = -4 * whole / (r1 + rr) + whole * m[0];
    m[2] = 0.75f * (rr + r1 + 3 * whole * m[1] - (size + 2.f / 3) * m[0]);
    for (int k = 1; k < 6; ++k) {
        const float middle = (k + 1) * (k + 2) / (2 * k + 3.f) + k * (k - 1) / (2 * k - 1.f) + (2 * k + 1) * size;
        const float old = k > 1 ? (k - 1) * (k - 1) / (2 * k - 1.f) * m[k - 2] : 0;
        m[k + 2] = (2 * k + 3.f) / ((k + 2) * (k + 2)) *
                   (whole * ((2 * k + 3) * m[k + 1] + (2 * k - 1) * m[k - 1]) - middle * m[k] - old);
    }
    for (int i = 0; i < 8; ++i) {
        lambda[i] = 0;
        for (int k = 0; k < 8; ++k) lambda[i] += t.leg[i][k] * m[k];
        tau[i] = (t.t[i] - t0) + t.t_lo[i];
        q[i] = (tau[i] - a) * (tau[i] - a) + b2;
        h[i] = r2[i] / q[i];
        out.w1[i] = lambda[i] / sqrt(h[i]);
        slope[i] /= dot(r[i].xy, r[i].xy);
    }
    const int from = (e + 2) % 3;
    const float3 first = (load(p.corner[from]) - x.hi) + (load(p.corner_lo[from]) - x.lo),
                 last = (load(p.corner[e]) - x.hi) + (load(p.corner_lo[e]) - x.lo);
    out.failed = !swapped_angle(c, z, t0, tau, first.xy, last.xy, lambda, h, slope, r, out.omega, out.quarters);
    if (!LINE) return out;

    // r/R^3: the nodal term and the remainder Im(k3 l_i(z) r(z)/H(z)^(3/2))/Im z,
    //   k3 = int (t-conj(z))/|t-z|^3 dt - sum lambda (t-conj(z))/|t-z|^2,
    // H = R^2/|t-z|^2 and l_i the Lagrange functions. The powers give r(z), as
    // small as the distance, to all digits.
    float2 k3(-4 * whole / ((r1 + rr) * r1 * rr),
              u1 < 0 || u2 < 0 ? -4 * whole / (r1 * rr * (u2 * r1 - u1 * rr)) : (u2 * r1 + u1 * rr) / (r1 * rr * b2));
    float2 l[8], one = 0, hz = 0;
    float3 rz, iz, dr, di;
    horner(c, z, rz, iz, dr, di);
    for (int i = 0; i < 8; ++i) {
        k3 -= (lambda[i] / q[i]) * float2(tau[i] - a, 1);
        l[i] = (t.lambda[i] / q[i]) * float2(a - tau[i], -b);
        one += l[i];
        hz += h[i] * l[i];
    }
    k3.y *= b;
    hz = cdiv(hz, one);
    const float2 f = cdiv(k3, cmul(one, cmul(hz, csqrt(hz)))) / b;
    const float3 fr = f.x * rz - f.y * iz, fi = f.x * iz + f.y * rz;
    for (int i = 0; i < 8; ++i) out.line[i] = (out.w1[i] / r2[i]) * r[i] + l[i].x * fi + l[i].y * fr;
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
