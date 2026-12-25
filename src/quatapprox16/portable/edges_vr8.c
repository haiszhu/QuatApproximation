/* The order-8 edge integrals, by the formulas in fit_vr8.c and vr8.h. */
#include "vr8.h"

/* The tables of numerators, up to degree N. */
static void edge_basis_scale(int N, edge_basis *e)
{
    const int nt = 3*e->ne;
    for (int i = 0; i < nt; i += 2)
        for (int h = 0, l = 0; h <= N; ++h) {
            const double fw = h ? fact[h - 1] : 0, fs = fact[h];
            const v2 *w = e->w + h*h*nt + i, *s = e->s + h*h*nt + i;
            v2 *q = e->zonal[i/2][h];
            q[0] = fw*w[0]; q[1] = fw*w[1]; q[2] = fs*s[0]; q[3] = fs*s[1];
            for (int a = 1; a <= h; ++a, ++l) {
                q = e->pairs[i/2][l];
                w += nt; s += nt;
                q[0] = fw*w[0]; q[1] = fw*w[1]; q[4] = fs*s[0]; q[5] = fs*s[1];
                w += nt; s += nt;
                q[2] = fw*w[0]; q[3] = fw*w[1]; q[6] = fs*s[0]; q[7] = fs*s[1];
            }
        }
}

/* N[u] of eq. (1) at the edge nodes for u = sum c_k B_k of degree N, as the
 * packed coefficients of the target harmonics: t[k*ld+i], k < N^2.
 * With p = s y + (1-s) x, A = int_0^1 u(p) ds/s up to a function of x, and
 *   N = -y'.(y x grad_y) sum (h-1)! d!/(h+d)! ... + y'.(x x grad_x) sum h! (d-1)!/(h+d)! ...
 * over products of B of degree h in y and degree d in x. The first factor is
 * in the tables of e, the second acts on the target degree after the contraction. With
 * the factorials of h in the tables and those of h+d in the coefficients one
 * map serves both. The degree N is left to top_numerators. */
static void numerators(const edge_basis *e, int N, const double *u, v2 *t, int ld)
{
    const int nt = 3*e->ne;
    double cn[NHMAX + 1];
    v2 z[(2*NMAX + 1)*3*GMAX/2], map0[NMAX + 1], map[(NMAX + 1)*NMAX/2][2];
    for (int n = 0; n <= N; ++n)
        for (int l = n*n; l < (n + 1)*(n + 1); ++l) cn[l] = u[l]/fact[n];
    for (int d = 0; d < N; ++d) {
        const double scale[2] = {fact[d], d ? fact[d - 1] : 0};
        const int run = (N - d)*(N - d + 1)/2;
        for (int b = 0; b <= d; ++b) {
            /* (real, imaginary) edge mode a of degree h for the real and the
             * imaginary target mode b; for a = 0 (real, imaginary) target */
            for (int h = 0, l = 0; h <= N - d; ++h) {
                const double *p = cn + (h + d)*(h + d);
                map0[h] = b ? load(p + 2*b - 1) : (v2){p[0], 0};
                for (int a = 1; a <= h; ++a, ++l) {
                    if (!b) { map[l][0] = load(p + 2*a - 1); continue; }
                    const int g = a > b ? a - b : b - a;
                    const v2 ru = load(p + 2*(a + b) - 1), kl = g ? load(p + 2*g - 1)*(v2){1, a > b ? 1 : -1} : (v2){2*p[0], 0};
                    const v2 sg = both((a < b ? a : b) & 1 ? -1 : 1), dif = ru - sg*kl;
                    map[l][0] = ru + sg*kl;
                    map[l][1] = __builtin_shufflevector(dif, -dif, 1, 2);
                }
            }
            const int row = b ? 2*b - 1 : 0;
            v2 *o = t + (d*d + row)*ld;
            for (int i = 0; i < nt; i += 2) {
                const v2 (*zonal)[4] = (const v2 (*)[4])e->zonal[i/2], (*pairs)[8] = (const v2 (*)[8])e->pairs[i/2];
                v2 r[8], m[8];
                for (int j = 0; j < 8; ++j) r[j] = m[j] = both(0);
                for (int l = 0; l < run; ++l) {
                    const v2 p = map[l][0], g = b ? map[l][1] : p, *w = pairs[l];
                    r[0] += w[0]*LANE(p, 0); r[1] += w[1]*LANE(p, 0); r[2] += w[2]*LANE(p, 1); r[3] += w[3]*LANE(p, 1);
                    r[4] += w[4]*LANE(p, 0); r[5] += w[5]*LANE(p, 0); r[6] += w[6]*LANE(p, 1); r[7] += w[7]*LANE(p, 1);
                    if (!b) continue;
                    m[0] += w[0]*LANE(g, 0); m[1] += w[1]*LANE(g, 0); m[2] += w[2]*LANE(g, 1); m[3] += w[3]*LANE(g, 1);
                    m[4] += w[4]*LANE(g, 0); m[5] += w[5]*LANE(g, 0); m[6] += w[6]*LANE(g, 1); m[7] += w[7]*LANE(g, 1);
                }
                for (int h = 0; h <= N - d; ++h)
                    for (int j = 0; j < 4; ++j) {
                        r[j + (j & 2)] += zonal[h][j]*LANE(map0[h], 0);
                        if (b) m[j + (j & 2)] += zonal[h][j]*LANE(map0[h], 1);
                    }
                for (int j = 0; j < 2; ++j) {
                    o[i + j] = scale[0]*(r[j] + r[j + 2]);
                    z[row*nt + i + j] = scale[1]*(r[j + 4] + r[j + 6]);
                    if (!b) continue;
                    o[ld + i + j] = scale[0]*(m[j] + m[j + 2]);
                    z[(row + 1)*nt + i + j] = scale[1]*(m[j + 4] + m[j + 6]);
                }
            }
        }
        /* z.(y'.L) B(x) by target mode: the transpose of rotate_degree */
        if (!d) continue;
        const v2 *y1 = e->d[0], *y2 = e->d[1], *y3 = e->d[2];
        const double hd = 0.5*d;
        v2 *o = t + d*d*ld;
        for (int i = 0; i < nt; ++i) o[i] += hd*(y2[i]*z[2*nt + i] - y3[i]*z[nt + i]);
        for (int m = 1; m <= d; ++m) {
            const v2 *re = z + (2*m - 1)*nt, *im = re + nt;
            v2 *pr = o + (2*m - 1)*ld, *pi = pr + ld;
            const double c1 = m, lo = m == 1 ? d + 1 : 0.5*(d + m), hi = 0.5*(d - m);
            for (int i = 0; i < nt; ++i) {
                v2 r = c1*y1[i]*im[i], q = -c1*y1[i]*re[i];
                const v2 lr = m == 1 ? z[i] : re[i - 2*nt], li = m == 1 ? both(0) : im[i - 2*nt];
                r += lo*(y3[i]*lr + y2[i]*li);
                q += lo*(y3[i]*li - y2[i]*lr);
                if (m < d) {
                    r += hi*(y2[i]*im[i + 2*nt] - y3[i]*re[i + 2*nt]);
                    q -= hi*(y2[i]*re[i + 2*nt] + y3[i]*im[i + 2*nt]);
                }
                pr[i] += r;
                pi[i] += q;
            }
        }
    }
}

/* The part of N[u] of degree N in x is y'.(x x grad) u_N(x)/N: the same three
 * fields for every edge. t[k][i], k < 2N+1, holds component i, then u_N, from
 * the packed coefficients z of u_N. */
static void top_numerators(int N, const double *z, double (*t)[4])
{
    const double in = 1./N;
    for (int k = 0; k <= 2*N; ++k) { t[k][0] = t[k][1] = t[k][2] = 0; t[k][3] = z[k]; }
    t[0][1] = 0.5*z[2];
    t[0][2] = -0.5*z[1];
    for (int m = 1; m <= N; ++m) {
        const double *re = z + 2*m - 1, *im = re + 1, lo = in*(m == 1 ? N + 1 : 0.5*(N + m)), hi = in*0.5*(N - m);
        const double lr = m == 1 ? z[0] : re[-2], li = m == 1 ? 0 : im[-2];
        double *pr = t[2*m - 1], *pi = t[2*m];
        pr[0] = in*m*im[0];
        pi[0] = -in*m*re[0];
        pr[1] = lo*li; pr[2] = lo*lr;
        pi[1] = -lo*lr; pi[2] = lo*li;
        if (m < N) {
            pr[1] += hi*im[2]; pr[2] -= hi*re[2];
            pi[1] -= hi*re[2]; pi[2] -= hi*im[2];
        }
    }
}

/* ---- The kernels. ---- */

/* Degree of the harmonic fields u, their number and coefficients, u(k,out). */
static int kernel_fields(int ikernel, const double *F, const double *P, int *K, double u[3][NHMAX])
{
    *K = ikernel == SLPN || ikernel == DLPN ? 3 : 1;
    if (ikernel == SLP) { memcpy(u[0], P, NHMAX*sizeof(double)); return NMAX; }
    if (ikernel == DLP) { memcpy(u[0], F, NH*sizeof(double)); return NMAX - 1; }
    if (ikernel == SLPN) { for (int k = 0; k < 3; ++k) memcpy(u[k], F + (k + 1)*NH, NH*sizeof(double)); return NMAX - 1; }
    gradient_coefficients(1, NMAX - 1, F, 1, u[0], 1, NHMAX);
    return NMAX - 2;
}

/* The target-independent part of the 1/R numerators at the edge nodes,
 * and for DLPn the numerators y' F0 and y'.f of 1/R^3. */
INLINE void edge_constant(int ikernel, const edge_basis *b, const double *F, const double *P, int cs, int cd,
                          const double u[3][NHMAX], v2 e[3][3*GMAX/2], v2 h[4][3*GMAX/2])
{
    const int nt = 3*b->ne;
    v2 f[4][3*GMAX/2];
    const v2 *y1 = b->d[0], *y2 = b->d[1], *y3 = b->d[2];
    if (ikernel == SLP) for (int c = 1; c < 4; ++c) edge_values(b, NMAX, P + c*cd, cs, f[c]);
    else for (int c = 0; c < 4; ++c) edge_values(b, NMAX - 1, F + c*cd, cs, f[c]);
    if (ikernel == SLP || ikernel == DLP) {
        for (int i = 0; i < nt; ++i) e[0][i] = y1[i]*f[1][i] + y2[i]*f[2][i] + y3[i]*f[3][i];
    } else if (ikernel == SLPN) {
        for (int i = 0; i < nt; ++i) {
            e[0][i] = -(y1[i]*f[0][i] + y2[i]*f[3][i] - y3[i]*f[2][i]);
            e[1][i] = -(y2[i]*f[0][i] + y3[i]*f[1][i] - y1[i]*f[3][i]);
            e[2][i] = -(y3[i]*f[0][i] + y1[i]*f[2][i] - y2[i]*f[1][i]);
        }
    } else {
        v2 g[3][3*GMAX/2];
        for (int c = 0; c < 3; ++c) edge_values(b, NMAX - 2, u[c], 1, g[c]);
        for (int i = 0; i < nt; ++i) {
            e[0][i] = y3[i]*g[1][i] - y2[i]*g[2][i];
            e[1][i] = y1[i]*g[2][i] - y3[i]*g[0][i];
            e[2][i] = y2[i]*g[0][i] - y1[i]*g[1][i];
            h[0][i] = y1[i]*f[0][i];
            h[1][i] = y2[i]*f[0][i];
            h[2][i] = y3[i]*f[0][i];
            h[3][i] = y1[i]*f[1][i] + y2[i]*f[2][i] + y3[i]*f[3][i];
        }
    }
}

/* The scale of the raw sums: +-1/(4 pi) by eq. (1). */
static double kernel_scale(int ikernel)
{
    return (ikernel == DLP || ikernel == DLPN ? -1 : 1)*0.079577471545947667884;
}

/* SLP and DLP: the numerators at the edge nodes by harmonics of x. w(3g,m) are
 * the weights of 1/R. */
static void integrate_nodes(int N, int m, const double *tx, const edge_basis *b, const double *u,
                            const v2 *e, const double *w, const double *omega, double scale, double *pot)
{
    enum { MAXR = 3*GMAX + 2 };
    const int g = b->g, nt = 3*g/2, nv = nt + 1;
    v2 a[NHMAX*(MAXR/2)];
    double top[2*NMAX + 1][4] __attribute__((aligned(16)));
    top_numerators(N, u + N*N, top);
    numerators(b, N, u, a, nv);
    for (int i = 0; i < nt; ++i) a[i] += e[i];
    for (int q = 0; q < N*N; ++q) a[q*nv + nt] = (v2){u[q], 0};
    edge_targets q;
    v2 basis[NHMAX*(CHUNK/2 + 2)];
    for (int j0 = 0; j0 < m; j0 += CHUNK) {
        const int n = m - j0 < CHUNK ? m - j0 : CHUNK, np = target_basis(N, n, tx + 3*j0, &q, basis);
        double p[CHUNK][MAXR], f[CHUNK][4];
        product(2*nv, N*N, n, (const double *)a, basis, np, p[0], MAXR);
        product(4, 2*N + 1, n, top[0], basis + N*N*np, np, f[0], 4);
        for (int j = 0; j < n; ++j) {
            const double *wj = w + (j0 + j)*(int64_t)(3*g), *y = f[j];
            wide m0 = {0}, m1 = m0, m2 = m0, s = m0;
            for (int i = 0; i < 2*nt; i += WIDE) {
                const int part = WIDE > 2 && 2*nt - i < WIDE ? 2*nt - i : 0;
#define NODES(x) take((const double *)(x) + i, part)
                const wide wi = NODES(wj);
                m0 += wi*NODES(b->d[0]); m1 += wi*NODES(b->d[1]); m2 += wi*NODES(b->d[2]);
                s += wi*NODES(p[j]);
#undef NODES
            }
            pot[j0 + j] = scale*(wsum(s) + wsum(m0)*y[0] + wsum(m1)*y[1] + wsum(m2)*y[2] + omega[j0 + j]*(p[j][2*nt] + y[3]));
        }
    }
}

/* SLPn and DLPn: the rows of edge_rows by the three fields. v(3,3g,m) are the
 * weights of r/R^3 for the terms h of the DLPn. */
static void integrate_rows(int cubic, int N, int m, const double *tx, const edge_basis *b, const double u[3][NHMAX],
                           const v2 e[3][3*GMAX/2], const v2 h[4][3*GMAX/2], const double *w, const double *v,
                           const double *omega, double scale, double *pot)
{
    const int g3 = 3*b->g, nb = (N + 1)*(N + 1);
    static _Thread_local edge_tables t;
    static _Thread_local v2 rows[(NHMAX + 3*GMAX)*(CHUNK/2 + 2)];
    double c[NHMAX + 3*GMAX][4] __attribute__((aligned(16)));
    for (int q = 0; q < nb + g3; ++q) {
        for (int k = 0; k < 3; ++k) c[q][k] = q < nb ? u[k][q] : ((const double *)e[k])[q - nb];
        c[q][3] = 0;
    }
    edge_fold(N, b, 4, c[0]);
    edge_tables_setup(N, b, &t);
    for (int j0 = 0; j0 < m; j0 += CHUNK) {
        const int n = m - j0 < CHUNK ? m - j0 : CHUNK, np = edge_rows(&t, n, tx + 3*j0, w + j0*(int64_t)g3, omega + j0, rows);
        double f[CHUNK][4];
        product(4, nb + g3, n, c[0], rows, np, f[0], 4);
        for (int j = 0; j < n; ++j) {
            double *sum = f[j];
            if (cubic) {
                const double *vj = v + (j0 + j)*(int64_t)(3*g3), *h0 = (const double *)h[0], *h1 = (const double *)h[1], *h2 = (const double *)h[2], *h3 = (const double *)h[3];
                for (int i = 0; i < g3; ++i) {
                    const double *r = vj + 3*i;
                    sum[0] += r[1]*h2[i] - r[2]*h1[i] + r[0]*h3[i];
                    sum[1] += r[2]*h0[i] - r[0]*h2[i] + r[1]*h3[i];
                    sum[2] += r[0]*h1[i] - r[1]*h0[i] + r[2]*h3[i];
                }
            }
            for (int k = 0; k < 3; ++k) pot[(j0 + j)*3 + k] = scale*sum[k];
        }
    }
}

/* ---- The DLPnn. ----
 * Differentiate -4 pi grad D: the parts over Omega and R as eq. (1), which
 * leaves a term of V = r/R^3, and those over R^3 by grad_x V = 3 r r/R^5 - I/R^3
 * = Q. With G = grad F0, H = grad grad F0, h = y' F0, s = y'.f at the edge
 * point and sym the symmetric part, whose complement integrates to zero over
 * the closed edge,
 *
 *   -4 pi grad grad D = Omega H + int (N[H] - sym(y' x H))/R
 *                     + int sym(G (V x y') - V (y' x G)) + s Q + sym(Q x h),
 *
 * (y' x H)_ab = (y' x H_b)_a and (Q x h)_ab = (Q_b x h)_a for the columns b.
 * Each part is traceless: xx, xy, xz, yy and yz of the sum and of Q will do. */
enum { HESS = 5, HESS_N = NMAX - 3, HESS_NB = (HESS_N + 1)*(HESS_N + 1), HESS_ROWS = HESS_NB + 9*3*GMAX };
static const int six[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};

/* scale*sym(rot M rot'), rot(3,3) by columns. */
static void turn(const double *rot, double scale, const double M[3][3], double out[HESS])
{
    for (int k = 0; k < HESS; ++k) {
        const int c = six[k][0], d = six[k][1];
        double v = 0;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) v += (rot[c + 3*a]*rot[d + 3*b] + rot[d + 3*a]*rot[c + 3*b])*M[a][b];
        out[k] = 0.5*scale*v;
    }
}

/* out(nd,HESS) = sum_j L[j][.] f[j] of nf fields f(nd). */
INLINE void combine(int nd, int nf, const double L[][HESS], const double *const *f, double *out)
{
    for (int k = 0; k < HESS; ++k)
        for (int s = 0; s < nd; ++s) {
            double v = 0;
#pragma GCC unroll 6
            for (int j = 0; j < nf; ++j) v += L[j][k]*f[j][s];
            out[nd*k + s] = v;
        }
}

/* The coefficients c(ld,.) of the harmonics up to degree HESS_N, the weights
 * of 1/R, V and five of Q at the edge nodes, for nd densities F(nd,100,4). */
INLINE void hessian_coefficients(int nd, const edge_basis *b, const double *F, const double *rot, double scale, double *c, int ld)
{
    enum { X = 13 };
    static _Thread_local double u[9][NHMAX][NV], v[X][3*GMAX][NV], y[3*GMAX][NV];
    const int g3 = 3*b->g, nt = 3*b->ne;
    double (*const grad)[NHMAX][NV] = u, (*const hess)[NHMAX][NV] = u + 3;
    for (int s = 0; s < nd; ++s) {
        gradient_coefficients(1, NMAX - 1, F + s, nd, grad[0][0] + s, NV, NHMAX*NV);
        double h[3][3][NHMAX];
        for (int a = 0; a < 3; ++a) gradient_coefficients(1, NMAX - 2, grad[a][0] + s, NV, h[a][0], 1, NHMAX);
        for (int q = 0; q < 6; ++q) for (int k = 0; k < HESS_NB; ++k) hess[q][k][s] = h[six[q][0]][six[q][1]][k];
    }
    /* F0, f, G and H at the edge nodes */
    for (int q = 0; q < X; ++q) {
        const int N = q < 4 ? NMAX - 1 : q < 7 ? NMAX - 2 : HESS_N;
        if (nd > 1) {
            product(NV, (N + 1)*(N + 1), g3, q < 4 ? F + q*(int64_t)NV*NH : u[q - 4][0], b->s, nt, v[q][0], NV);
            continue;
        }
        v2 f[3*GMAX/2];
        edge_values(b, N, q < 4 ? F + q*NH : u[q - 4][0], q < 4 ? 1 : NV, f);
        for (int i = 0; i < g3; ++i) v[q][i][0] = ((const double *)f)[i];
    }
    double A[6][HESS], B[3][6][HESS], C[3][3][3][HESS], D[HESS][4][HESS];
    for (int q = 0; q < 6; ++q) {
        double M[3][3] = {{0}};
        M[six[q][0]][six[q][1]] = M[six[q][1]][six[q][0]] = 1;
        turn(rot, scale, (const double (*)[3])M, A[q]);
        for (int e = 0; e < 3; ++e) {
            /* -e x M by columns */
            double W[3][3] = {{0}};
            for (int l = 0; l < 3; ++l) { W[(e + 1)%3][l] = M[(e + 2)%3][l]; W[(e + 2)%3][l] = -M[(e + 1)%3][l]; }
            turn(rot, scale, (const double (*)[3])W, B[e][q]);
        }
        if (q == HESS) continue;
        if (six[q][0] == six[q][1]) M[2][2] = -1;
        turn(rot, scale, (const double (*)[3])M, D[q][3]);
        for (int e = 0; e < 3; ++e) {
            /* M x e by columns */
            double W[3][3] = {{0}};
            for (int l = 0; l < 3; ++l) { W[(e + 1)%3][l] = M[(e + 2)%3][l]; W[(e + 2)%3][l] = -M[(e + 1)%3][l]; }
            turn(rot, scale, (const double (*)[3])W, D[q][e]);
        }
    }
    /* V = e_i, y' = e_j, G = e_k */
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k) {
                double M[3][3] = {{0}};
                if (i != j) M[k][3 - i - j] += (j - i + 3)%3 == 1 ? 1 : -1;
                if (j != k) M[i][3 - j - k] -= (k - j + 3)%3 == 1 ? 1 : -1;
                turn(rot, scale, (const double (*)[3])M, C[i][j][k]);
            }
    for (int k = 0; k < HESS_NB; ++k) {
        const double *f[6] = {hess[0][k], hess[1][k], hess[2][k], hess[3][k], hess[4][k], hess[5][k]};
        combine(nd, 6, (const double (*)[HESS])A, f, c + k*(int64_t)ld);
    }
    c += HESS_NB*(int64_t)ld;
    for (int i = 0; i < g3; ++i) {
        const double d[3] = {((const double *)b->d[0])[i], ((const double *)b->d[1])[i], ((const double *)b->d[2])[i]};
        const double *f[6] = {v[7][i], v[8][i], v[9][i], v[10][i], v[11][i], v[12][i]};
        double L[6][HESS];
        for (int q = 0; q < 6; ++q) for (int k = 0; k < HESS; ++k) L[q][k] = d[0]*B[0][q][k] + d[1]*B[1][q][k] + d[2]*B[2][q][k];
        combine(nd, 6, (const double (*)[HESS])L, f, c + i*(int64_t)ld);
        const double *g[3] = {v[4][i], v[5][i], v[6][i]};
        for (int a = 0; a < 3; ++a) {
            for (int q = 0; q < 3; ++q) for (int k = 0; k < HESS; ++k) L[q][k] = d[0]*C[a][0][q][k] + d[1]*C[a][1][q][k] + d[2]*C[a][2][q][k];
            combine(nd, 3, (const double (*)[HESS])L, g, c + ((a + 1)*g3 + i)*(int64_t)ld);
        }
        for (int s = 0; s < nd; ++s) y[i][s] = d[0]*v[1][i][s] + d[1]*v[2][i][s] + d[2]*v[3][i][s];
        const double *h[2] = {v[0][i], y[i]};
        for (int q = 0; q < HESS; ++q) {
            for (int k = 0; k < HESS; ++k) { L[0][k] = d[0]*D[q][0][k] + d[1]*D[q][1][k] + d[2]*D[q][2][k]; L[1][k] = D[q][3][k]; }
            combine(nd, 2, (const double (*)[HESS])L, h, c + ((q + 4)*g3 + i)*(int64_t)ld);
        }
    }
}

/* out(6*m,nd), lda apart, xx, xy, xz, yy, yz, zz: scale rot H rot' at the
 * targets. line(3g,9,m) is from linepot_lap3ddlpnn_edge_weights_r64. */
INLINE void hessian(int nd, int g, int m, const double *tx, const double *edge, const double *deriv, const double *F, const double *w1,
                   const double *line, const double *omega, const double *rot, double *out, int lda)
{
    const int g3 = 3*g, ld = nd == 1 ? HESS + 1 : HESS*nd;
    static _Thread_local double c[HESS_ROWS*HESS*NV] __attribute__((aligned(16))), sum[CHUNK][HESS*NV];
    static _Thread_local v2 left[HESS_ROWS*(CHUNK/2 + 2)];
    edge_basis b;
    edge_tables tab;
    edge_basis_setup(g, NMAX - 1, edge, deriv, &b);
    edge_tables_setup(HESS_N, &b, &tab);
    if (nd == 1) memset(c, 0, sizeof(double)*ld*(HESS_NB + 9*g3));
    hessian_coefficients(nd, &b, F, rot, kernel_scale(DLP), c, ld);
    edge_fold(HESS_N, &b, ld, c);
    for (int j0 = 0; j0 < m; j0 += CHUNK) {
        const int n = m - j0 < CHUNK ? m - j0 : CHUNK, np = edge_rows(&tab, n, tx + 3*j0, w1 + j0*(int64_t)g3, omega + j0, left);
        targets_by_row(8*g3, 9*g3, n, np, line + j0*(int64_t)(9*g3), left + (HESS_NB + g3)*np);
        product(ld, HESS_NB + 9*g3, n, c, left, np, sum[0], HESS*NV);
        for (int s = 0; s < nd; ++s)
            for (int j = 0; j < n; ++j) {
                double *o = out + s*(int64_t)lda + 6*(j0 + j);
                for (int k = 0; k < HESS; ++k) o[k] = sum[j][nd*k + s];
                o[5] = -(o[0] + o[3]);
            }
    }
}

/* Apply for one density: a(100,4) and b(121,4) from the fit, targets tx(3,m),
 * edge nodes sxbd(3,nbd) and tangents dsxbd(3,nbd), all in the local frame.
 * w1(nbd,m) are the weights of 1/R and omega(m) the solid angles. The DLPn and
 * DLPnn take the line weights of linepot_lap3ddlpn_edge_weights_r64 and
 * linepot_lap3ddlpnn_edge_weights_r64. The pass forms the edge integrands,
 * contracts them and adds the solid angle term: pot(K,m) in the local frame, for
 * the normal of the edge winding. */
INLINE void translate_edge_integrand(int ikernel, int64_t m, const double *tx, int64_t nbd, const double *sxbd, const double *dsxbd,
                             const double *a, const double *b, const double *w1, const double *line, const double *omega, double *pot)
{
    static const double one[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const int g = (int)nbd/3;
    if (ikernel == DLPNN) { hessian(1, g, (int)m, tx, sxbd, dsxbd, a, w1, line, omega, one, pot, 0); return; }
    int K;
    double u[3][NHMAX];
    const int N = kernel_fields(ikernel, a, b, &K, u);
    const double (*uc)[NHMAX] = (const double (*)[NHMAX])u, scale = kernel_scale(ikernel);
    edge_basis q;
    v2 e[3][3*GMAX/2], h[4][3*GMAX/2];
    const v2 (*ec)[3*GMAX/2] = (const v2 (*)[3*GMAX/2])e, (*hc)[3*GMAX/2] = (const v2 (*)[3*GMAX/2])h;
    edge_basis_setup(g, ikernel == SLP ? NMAX : NMAX - 1, sxbd, dsxbd, &q);
    edge_constant(ikernel, &q, a, b, 1, ikernel == SLP ? NHMAX : NH, uc, e, h);
    if (K == 3) { integrate_rows(ikernel == DLPN, N, (int)m, tx, &q, uc, ec, hc, w1, line, omega, scale, pot); return; }
    edge_basis_scale(N, &q);
    integrate_nodes(N, (int)m, tx, &q, u[0], e[0], w1, omega, scale, pot);
}

/* Rows for nd densities, an even number: F(nd,100,4), P(nd,121,4) from the fits
 * of these densities or of the 36 unit densities. The K rows of a target are
 * scaled. rot is applied from the left to the three rows of a gradient. With
 * four, the DLPn has a fourth row, that of the DLP. The columns of a row's
 * product are harmonic coefficients, then edge nodes, and for the DLPn 3*(3g)
 * more of the 1/R^3 weights. With the fourth row the harmonics of degree 9,
 * which only this row has, come first. */
enum { NROWS = NHMAX + 4*3*GMAX };
typedef struct { int nd, K, g, nc, top, cubic; edge_tables tab; v2 c[4][NROWS*NV/2]; } lap3d_rows;
INLINE void rows_setup(int lap, int four, int nd, int g, const double *edge, const double *deriv, const double *F, const double *P,
                       const double *rot, lap3d_rows *q)
{
    const int K = lap == SLPN || lap == DLPN ? 3 : 1, cubic = lap == DLPN;
    const int N = lap == SLP ? NMAX : lap == DLPN ? NMAX - 2 : NMAX - 1, nb = (N + 1)*(N + 1), g3 = 3*g, nc = nb + (cubic ? 4 : 1)*g3;
    const double scale = kernel_scale(lap);
    /* the four parts at the edge nodes, then the three derivatives of the first */
    static _Thread_local double part[4][3*GMAX*NV], grads[3][NHMAX*NV], dgrads[3][3*GMAX*NV];
    double (*const f[4])[nd] = {(void *)part[0], (void *)part[1], (void *)part[2], (void *)part[3]};
    double (*const grad[3])[nd] = {(void *)grads[0], (void *)grads[1], (void *)grads[2]};
    double (*const dgrad[3])[nd] = {(void *)dgrads[0], (void *)dgrads[1], (void *)dgrads[2]};
    edge_basis b;
    edge_basis_setup(g, lap == SLP ? NMAX : NMAX - 1, edge, deriv, &b);
    const double *y1 = (const double *)b.d[0], *y2 = (const double *)b.d[1], *y3 = (const double *)b.d[2];
    for (int c = K == 1; c < 4; ++c) {
        if (lap == SLP) product(nd, NHMAX, g3, P + c*(int64_t)nd*NHMAX, b.s, 3*b.ne, f[c][0], nd);
        else product(nd, NH, g3, F + c*(int64_t)nd*NH, b.s, 3*b.ne, f[c][0], nd);
    }
    if (cubic) {
        for (int s = 0; s < nd; ++s) gradient_coefficients(1, NMAX - 1, F + s, nd, grad[0][0] + s, nd, NHMAX*NV);
        for (int c = 0; c < 3; ++c) product(nd, nb, g3, grad[c][0], b.s, 3*b.ne, dgrad[c][0], nd);
    }
    q->nd = nd;
    q->K = K + four;
    q->g = g;
    q->nc = nc;
    q->top = four ? NH - nb : 0;
    q->cubic = cubic;
    edge_tables_setup(four ? NMAX - 1 : N, &b, &q->tab);
    /* the harmonics' coefficients, then the numerators at the edge nodes */
    double (*c)[nd] = (double (*)[nd])q->c[0], (*c1)[nd] = (double (*)[nd])q->c[1], (*c2)[nd] = (double (*)[nd])q->c[2];
    if (K == 1) {
        const double *u = lap == SLP ? P : F;
        for (int i = 0; i < nb; ++i) for (int s = 0; s < nd; ++s) c[i][s] = scale*u[nd*i + s];
        for (int i = 0; i < g3; ++i)
            for (int s = 0; s < nd; ++s) c[nb + i][s] = scale*(y1[i]*f[1][i][s] + y2[i]*f[2][i][s] + y3[i]*f[3][i][s]);
        edge_fold(N, &b, nd, c[0]);
        return;
    }
    double r[3][3];
    for (int a = 0; a < 3; ++a) for (int k = 0; k < 3; ++k) r[a][k] = scale*rot[k + 3*a];
#define ROTATE(i, v0, v1, v2) do { \
        const double w0 = v0, w1 = v1, w2 = v2; \
        c[i][s] = r[0][0]*w0 + r[1][0]*w1 + r[2][0]*w2; \
        c1[i][s] = r[0][1]*w0 + r[1][1]*w1 + r[2][1]*w2; \
        c2[i][s] = r[0][2]*w0 + r[1][2]*w1 + r[2][2]*w2; \
    } while (0)
    const double *u = lap == SLPN ? F + (int64_t)nd*NH : grad[0][0];
    const int64_t next = lap == SLPN ? nd*NH : NV*NHMAX;
    for (int i = 0; i < nb; ++i) for (int s = 0; s < nd; ++s) ROTATE(i, u[nd*i + s], u[nd*i + s + next], u[nd*i + s + 2*next]);
    for (int i = 0; i < g3; ++i) {
        const double *f0 = f[0][i], *f1 = f[1][i], *f2 = f[2][i], *f3 = f[3][i], p1 = y1[i], p2 = y2[i], p3 = y3[i];
        if (lap == SLPN) {
            for (int s = 0; s < nd; ++s)
                ROTATE(nb + i, p3*f2[s] - p1*f0[s] - p2*f3[s], p1*f3[s] - p2*f0[s] - p3*f1[s], p2*f1[s] - p3*f0[s] - p1*f2[s]);
            continue;
        }
        const double *g0 = dgrad[0][i], *g1 = dgrad[1][i], *g2 = dgrad[2][i];
        for (int s = 0; s < nd; ++s) ROTATE(nb + i, p3*g1[s] - p2*g2[s], p1*g2[s] - p3*g0[s], p2*g0[s] - p1*g1[s]);
        /* r x (y' F0) + r (y'.f) by the three components of r */
        const int o = nb + g3 + 3*i;
        for (int s = 0; s < nd; ++s) {
            const double h0 = p1*f0[s], h1 = p2*f0[s], h2 = p3*f0[s], h3 = p1*f1[s] + p2*f2[s] + p3*f3[s];
            ROTATE(o, h3, -h2, h1);
            ROTATE(o + 1, h2, h3, -h0);
            ROTATE(o + 2, -h1, h0, h3);
        }
    }
#undef ROTATE
    for (int k = 0; k < 3; ++k) edge_fold(N, &b, nd, (double *)q->c[k]);
    if (!four) return;
    /* the row of the DLP with its top degree first */
    static _Thread_local double dl[(NH + 3*GMAX)*NV] __attribute__((aligned(16)));
    double (*const d)[nd] = (void *)dl;
    const double dlp = kernel_scale(DLP);
    for (int i = 0; i < NH; ++i) for (int s = 0; s < nd; ++s) d[i][s] = dlp*F[nd*i + s];
    for (int i = 0; i < g3; ++i)
        for (int s = 0; s < nd; ++s) d[NH + i][s] = dlp*(y1[i]*f[1][i][s] + y2[i]*f[2][i][s] + y3[i]*f[3][i][s]);
    edge_fold(NMAX - 1, &b, nd, d[0]);
    double (*c3)[nd] = (double (*)[nd])q->c[3];
    memcpy(c3, d + nb, q->top*sizeof *d);
    memcpy(c3 + q->top, d, nb*sizeof *d);
    memcpy(c3 + NH, d + NH, g3*sizeof *d);
}

/* rows[k] are the k-th rows of n <= CHUNK targets. */
static void rows_of(const lap3d_rows *q, int n, const double *tx, const double *w1, const double *line, const double *omega,
                    double rows[][CHUNK][NV])
{
    static _Thread_local v2 left[(NROWS + NHMAX)*(CHUNK/2 + 2)];
    const int g3 = 3*q->g, top = q->top, nb = q->nc - (q->cubic ? 4 : 1)*g3, np = (n + 3)/4*2;
    v2 *l = left + top*np;
    edge_rows(&q->tab, n, tx, w1, omega, l);
    if (top) {
        memcpy(left, l + nb*np, sizeof(v2)*top*np);
        memmove(l + nb*np, l + (nb + top)*np, sizeof(v2)*g3*np);
    }
    if (q->cubic) targets_by_row(3*g3, 3*g3, n, np, line, l + (nb + g3)*np);
    for (int k = 0; k < q->K; ++k) {
        if (k == 3) product(q->nd, top + nb + g3, n, (const double *)q->c[3], left, np, rows[3][0], NV);
        else product(q->nd, q->nc, n, (const double *)q->c[k], l, np, rows[k][0], NV);
    }
}

/* moments(K*m,nd), the values of the layers of nd densities, an even number, at
 * the m targets, K rows per target. a and b are from the fit, the others as in
 * translate_edge_integrand. rot(3,3) is applied from the left to the rows of a gradient,
 * and to both indices of the DLPnn, which takes the 36 unit densities. With
 * dlp(m,nd) the DLPn gives the values of the DLP too. */
static void edge_translate(int ikernel, int64_t m, const double *tx, int64_t nbd, const double *sxbd, const double *dsxbd,
                           int64_t nd, const double *a, const double *b, const double *w1, const double *line,
                           const double *omega, const double *rot, double *moments, double *dlp)
{
    const int g = (int)nbd/3, count = (int)nd;
    if (ikernel == DLPNN) { hessian(NV, g, (int)m, tx, sxbd, dsxbd, a, w1, line, omega, rot, moments, 6*(int)m); return; }
    static _Thread_local lap3d_rows q;
    if (count == NV) rows_setup(ikernel, dlp != 0, NV, g, sxbd, dsxbd, a, b, rot, &q);
    else rows_setup(ikernel, dlp != 0, count, g, sxbd, dsxbd, a, b, rot, &q);
    const int K = q.K - (dlp != 0);
    const int64_t lda = K*m;
    for (int64_t j0 = 0; j0 < m; j0 += CHUNK) {
        const int n = m - j0 < CHUNK ? (int)(m - j0) : CHUNK;
        double rows[4][CHUNK][NV] __attribute__((aligned(16)));
        rows_of(&q, n, tx + 3*j0, w1 + j0*nbd, q.cubic ? line + 3*j0*nbd : 0, omega + j0, rows);
        /* two rows and two densities at a time */
        const double *from[3*CHUNK];
        for (int j = 0; j < n; ++j) for (int k = 0; k < K; ++k) from[K*j + k] = rows[k][j];
        for (int s = 0; s < count; s += 2) {
            double *p = moments + s*lda + K*j0, *q = p + lda;
            int i = 0;
            for (; i + 1 < K*n; i += 2) {
                const v2 u = load(from[i] + s), v = load(from[i + 1] + s);
                store(p + i, ZIP(u, v, 0));
                store(q + i, ZIP(u, v, 1));
            }
            if (i < K*n) { p[i] = from[i][s]; q[i] = from[i][s + 1]; }
        }
        for (int s = 0; dlp && s < count; ++s) for (int j = 0; j < n; ++j) dlp[s*m + j0 + j] = rows[3][j][s];
    }
}

#ifndef PRODUCTS
/* W vectors of rows of a times four columns b[h] of k terms, two terms at a time, to n columns
 * of c. With odd set, the vector has only its first row. */
enum { STRIP = 5 };                       /* the most of W */
INLINE void gemm_block(int W, int k, const double *a, int lda, const double *const b[4], double *c, int ldc, int n, int odd)
{
    v2 s[4][5];
#pragma GCC unroll 4
    for (int h = 0; h < 4; ++h)
#pragma GCC unroll 5
        for (int r = 0; r < W; ++r) s[h][r] = both(0);
    int l = 0;
    for (; l + 1 < k; l += 2, a += 2*(int64_t)lda) {
        const v2 q[4] = {load(b[0] + l), load(b[1] + l), load(b[2] + l), load(b[3] + l)};
#pragma GCC unroll 2
        for (int i = 0; i < 2; ++i)
#pragma GCC unroll 5
            for (int r = 0; r < W; ++r) {
                const double *p = a + i*(int64_t)lda + 2*r;
                const v2 v = take(p, odd);
#pragma GCC unroll 4
                for (int h = 0; h < 4; ++h) s[h][r] += v*(i ? LANE(q[h], 1) : LANE(q[h], 0));
            }
    }
    if (l < k)
#pragma GCC unroll 5
        for (int r = 0; r < W; ++r) {
            const v2 v = take(a + 2*r, odd);
#pragma GCC unroll 4
            for (int h = 0; h < 4; ++h) s[h][r] += v*b[h][l];
        }
    for (int h = 0; h < n; ++h)
#pragma GCC unroll 5
        for (int r = 0; r < W; ++r)
            give(c + h*(int64_t)ldc + 2*r, s[h][r], odd);
}
#endif
/* The vectors of the next strip of the left rows, 0 for a last vector with less than WIDE of them */
INLINE int strip(int left)
{
    const int n = left/WIDE;
    return n >= 2*STRIP || n == STRIP ? STRIP : n > STRIP ? (n + 1)/2 : n;
}
/* Column-major c(ldc,n) = a(lda,k) b(ldb,n) of m rows. It reads a in place, where dgemm
 * copies it first, which takes long for k below 100. */
void qa8_gemm(int32_t m, int32_t n, int32_t k, const double *a, int32_t lda, const double *b, int32_t ldb, double *c, int32_t ldc)
{
    for (int i = 0; i < m;) {
        const int w = strip(m - i);
        for (int j = 0; j < n; j += 4) {
            const int nj = n - j < 4 ? n - j : 4;
            const double *p[4];
            for (int h = 0; h < 4; ++h) p[h] = b + (j + (h < nj ? h : nj - 1))*(int64_t)ldb;
            const double *const *q = (const double *const *)p;
            double *o = c + j*(int64_t)ldc + i;
            switch (w) {
            case 5: gemm_block(5, k, a + i, lda, q, o, ldc, nj, 0); break;
            case 4: gemm_block(4, k, a + i, lda, q, o, ldc, nj, 0); break;
            case 3: gemm_block(3, k, a + i, lda, q, o, ldc, nj, 0); break;
            case 2: gemm_block(2, k, a + i, lda, q, o, ldc, nj, 0); break;
            case 1: gemm_block(1, k, a + i, lda, q, o, ldc, nj, 0); break;
            default: gemm_block(1, k, a + i, lda, q, o, ldc, nj, m - i);
            }
        }
        i += w ? WIDE*w : m - i;
    }
}

/* W vectors of rows of qa8_paired_gemm, or the last odd rows. With e0, e1, e2 the columns of
 * three pairs that C permutes, e0-(e1+e2)/2, e1-e2 and e0+e1+e2 take their places. Of a triple
 * with a fixed node, the pair g and the node f give f-g/2 and f+g. */
INLINE void paired_strip(int W, int odd, int ne, int no, const double *a, int64_t lda, const double *const b[2], int64_t ldb,
                         const int32_t *pa, const int32_t *pb, double *c, int64_t ldc)
{
#define GET(x) take((x) + WIDE*r, odd)
#define PUT(x, v) give((x) + WIDE*r, v, odd)
    const int t = ne - no, s = (no - t)/3, e = t + 2*s;
    wide w[172*STRIP], g[NV*STRIP];
    for (int h = 0; h < 2; ++h) {
        const double *p = a + h*ne*lda;
        wide *q = w + h*ne*W;
        for (int k = 0; k < t; ++k)
#pragma GCC unroll 5
            for (int r = 0; r < W; ++r) {
                const wide x = GET(p + k*lda);
                if (h) { q[k*W + r] = x; continue; }
                const wide y = GET(p + (no + k)*lda);
                q[k*W + r] = y - 0.5*x; q[(no + k)*W + r] = y + x;
            }
        for (int k = t; k < t + s; ++k)
#pragma GCC unroll 5
            for (int r = 0; r < W; ++r) {
                const wide x = GET(p + k*lda), y = GET(p + (k + s)*lda), z = GET(p + (k + 2*s)*lda), u = y + z;
                q[k*W + r] = x - 0.5*u; q[(k + s)*W + r] = y - z; q[(k + 2*s)*W + r] = x + u;
            }
    }
    static const int col[] = {0, 12, 20, 32, 36};
    for (int h = 0; h < 4; ++h) {
        const int low = h & 1, n = low ? (h == 1 ? ne : no) - e : e;
        const double *p = b[h >> 1] + (low ? e + 12*ldb : 0);
        for (int j = col[h]; j < col[h + 1]; j += 4, p += 4*ldb) {
            const double *q[4] = {p, p + ldb, p + 2*ldb, p + 3*ldb};
            gemm_block(W, n, (const double *)(w + ((h >> 1)*ne + low*e)*W), WIDE*W, q, (double *)(g + j*W), WIDE*W, 4, 0);
        }
    }
    for (int k = 0; k < 4; ++k)
#pragma GCC unroll 5
        for (int r = 0; r < W; ++r) {
            const wide x = g[k*W + r], y = g[(16 + k)*W + r], z = g[(20 + k)*W + r], u = y - 0.5*x;
            PUT(c + (pa[16 + k] - 1)*ldc, y + x); PUT(c + (pa[k] - 1)*ldc, u + z); PUT(c + (pb[k] - 1)*ldc, u - z);
        }
    for (int k = 4; k < 8; ++k) {
        double *p[3], *q[3];
        for (int h = 0; h < 3; ++h) { p[h] = c + (pa[k + 4*h] - 1)*ldc; q[h] = c + (pb[k + 4*h] - 1)*ldc; }
#pragma GCC unroll 5
        for (int r = 0; r < W; ++r) {
            const wide *f = g + k*W + r, *o = f + 20*W;
            const wide x = f[0], y = f[4*W], z = f[8*W], u = z - 0.5*x, x1 = o[0], y1 = o[4*W], z1 = o[8*W], u1 = z1 - 0.5*x1;
            const wide e0 = z + x, e1 = u + y, e2 = u - y, o0 = z1 + x1, o1 = u1 + y1, o2 = u1 - y1;
            PUT(p[0], e0 + o0); PUT(q[0], e0 - o0); PUT(p[1], e1 + o1); PUT(q[1], e1 - o1); PUT(p[2], e2 + o2); PUT(q[2], e2 - o2);
        }
    }
#undef GET
#undef PUT
}
/* The rows c(ldc,36) at the VR8 nodes of a kernel a(lda,ne+no) at the nodes of a level,
 * its ne even and then its no odd columns, m rows. pe and po are ref%mid_q_even and
 * ref%mid_q_odd, in which the sums over the cyclic shift C and the rest do not mix, so that
 * the product takes little more than half the operations. pa and pb are the pairs of VR8. */
void qa8_paired_gemm(int32_t m, int32_t ne, int32_t no, const double *a, int32_t lda, const double *pe, const double *po, int32_t ldb,
                     const int32_t *pa, const int32_t *pb, double *c, int32_t ldc)
{
    const double *const b[2] = {pe, po};
    for (int i = 0; i < m;) {
        const int w = strip(m - i);
        switch (w) {
        case 5: paired_strip(5, 0, ne, no, a + i, lda, b, ldb, pa, pb, c + i, ldc); break;
        case 4: paired_strip(4, 0, ne, no, a + i, lda, b, ldb, pa, pb, c + i, ldc); break;
        case 3: paired_strip(3, 0, ne, no, a + i, lda, b, ldb, pa, pb, c + i, ldc); break;
        case 2: paired_strip(2, 0, ne, no, a + i, lda, b, ldb, pa, pb, c + i, ldc); break;
        case 1: paired_strip(1, 0, ne, no, a + i, lda, b, ldb, pa, pb, c + i, ldc); break;
        default: paired_strip(1, m - i, ne, no, a + i, lda, b, ldb, pa, pb, c + i, ldc);
        }
        i += w ? WIDE*w : m - i;
    }
}

#define EDGE int64_t m, const double *tx, int64_t nbd, const double *sxbd, const double *dsxbd
void qa8_lap3ddlp_translate_edge_integrand_r64(EDGE, const double *a, const double *w1, const double *omega, double *pot)
{
    translate_edge_integrand(DLP, m, tx, nbd, sxbd, dsxbd, a, 0, w1, 0, omega, pot);
}
void qa8_lap3dslp_translate_edge_integrand_r64(EDGE, const double *a, const double *b, const double *w1, const double *omega,
                                              double *pot)
{
    translate_edge_integrand(SLP, m, tx, nbd, sxbd, dsxbd, a, b, w1, 0, omega, pot);
}
void qa8_lap3dslpn_translate_edge_integrand_r64(EDGE, const double *a, const double *w1, const double *omega, double *grad)
{
    translate_edge_integrand(SLPN, m, tx, nbd, sxbd, dsxbd, a, 0, w1, 0, omega, grad);
}
void qa8_lap3ddlpn_translate_edge_integrand_r64(EDGE, const double *a, const double *w1, const double *line, const double *omega,
                                               double *grad)
{
    translate_edge_integrand(DLPN, m, tx, nbd, sxbd, dsxbd, a, 0, w1, line, omega, grad);
}
void qa8_lap3ddlpnn_translate_edge_integrand_r64(EDGE, const double *a, const double *w1, const double *line, const double *omega,
                                                double *hess)
{
    translate_edge_integrand(DLPNN, m, tx, nbd, sxbd, dsxbd, a, 0, w1, line, omega, hess);
}

void qa8_lap3ddlp_edge_translate_r64(EDGE, int64_t nc, const double *a, const double *w1, const double *omega, double *moments)
{
    edge_translate(DLP, m, tx, nbd, sxbd, dsxbd, nc, a, 0, w1, 0, omega, 0, moments, 0);
}
void qa8_lap3dslp_edge_translate_r64(EDGE, int64_t nc, const double *a, const double *b, const double *w1, const double *omega,
                                     double *moments)
{
    edge_translate(SLP, m, tx, nbd, sxbd, dsxbd, nc, a, b, w1, 0, omega, 0, moments, 0);
}
void qa8_lap3dslpn_edge_translate_r64(EDGE, int64_t nc, const double *a, const double *w1, const double *omega, const double *rot,
                                      double *moments)
{
    edge_translate(SLPN, m, tx, nbd, sxbd, dsxbd, nc, a, 0, w1, 0, omega, rot, moments, 0);
}
void qa8_lap3ddlpn_edge_translate_r64(EDGE, int64_t nc, const double *a, const double *w1, const double *line, const double *omega,
                                      const double *rot, double *moments, double *dlp)
{
    edge_translate(DLPN, m, tx, nbd, sxbd, dsxbd, nc, a, 0, w1, line, omega, rot, moments, dlp);
}
void qa8_lap3ddlpnn_edge_translate_r64(EDGE, const double *a, const double *w1, const double *line, const double *omega,
                                       const double *rot, double *moments)
{
    edge_translate(DLPNN, m, tx, nbd, sxbd, dsxbd, NV, a, 0, w1, line, omega, rot, moments, 0);
}

/* ======== Stokes, by the formulas in vr8.h ======== */

/* ---- The edge integrals. ---- */

/* The components of the line weights: Q for the DLP, Q a for the traction of
 * the SLP, V, Q a and T a for that of the DLP, with the target normal a. */
INLINE int tensors(int ikernel) { return ikernel == STO_SLP ? 0 : ikernel == STO_DLP ? 6 : ikernel == STO_SLPN ? 3 : 12; }

/* The layer of one density at the targets tx(3,m), with the normals tnx(3,m)
 * for a traction: pot(3,m). sxbd(3,nbd) and dsxbd(3,nbd) are the edge nodes and
 * tangents, w1(nbd,m) the weights of 1/R, line(nbd,.,m) those of the
 * linepot_sto3d*_edge_weights_r64 and omega(m) the solid angles, all in the
 * local frame. The SLP takes no line. */
void qa8_sto3d_translate_edge_integrand_r64(int ikernel, int64_t m, const double *tx, const double *tnx, int64_t nbd, const double *sxbd,
                                    const double *dsxbd, const qa8_sto3d_fit *f, const double *w1, const double *line,
                                    const double *omega, double *pot)
{
    const int g = (int)nbd/3, N = degree(ikernel), nc = (N + 1)*(N + 1) + 3*g, g3 = 3*g, nw = tensors(ikernel);
    static const double pi4 = 0.079577471545947667884;
    edge_basis b;
    static _Thread_local edge_tables tab;
    static _Thread_local v2 rows[NC*(CHUNK/2 + 2)];
    v2 coef[NC*6];
    edge_basis_setup(g, N, sxbd, dsxbd, &b);
    edge_tables_setup(N, &b, &tab);
    memcpy(coef, f->coef, nc*sizeof *f->coef);
    const v2 *y1 = b.d[0], *y2 = b.d[1], *y3 = b.d[2];
#define AT(p, i) load((p) + 2*(i))
#define SUM(k) (s[0][k][0] + s[0][k][1] + s[1][k][0] + s[1][k][1])
    for (int64_t j0 = 0; j0 < m; j0 += CHUNK) {
        const int n = m - j0 < CHUNK ? (int)(m - j0) : CHUNK;
        double val[CHUNK][12];
        const int np = edge_rows(&tab, n, tx + 3*j0, w1 + j0*g3, omega + j0, rows);
        product(12, nc, n, (const double *)coef, rows, np, val[0], 12);
        for (int j = 0; j < n; ++j) {
            const double *x = tx + 3*(j0 + j), *w = nw ? line + (j0 + j)*g3*nw : 0, (*h)[3] = (const double (*)[3])val[j];
            double *u = pot + 3*(j0 + j);
            v2 s[2][3] = {{{0, 0}, {0, 0}, {0, 0}}, {{0, 0}, {0, 0}, {0, 0}}};   /* of even and of odd i */
            if (ikernel == STO_SLP || ikernel == STO_DLP) {
                const double c = ikernel == STO_SLP ? 0.5*pi4 : -pi4;
                for (int i = 0; i < 3; ++i) u[i] = c*(h[3][i] - x[0]*h[0][i] - x[1]*h[1][i] - x[2]*h[2][i]);
                if (ikernel == STO_SLP) continue;
                /* y' x Q f */
                for (int i = 0; i < g3/2; ++i) {
                    const v2 f1 = AT(f->line[0], i), f2 = AT(f->line[1], i), f3 = AT(f->line[2], i);
                    const v2 xy = AT(w + g3, i), xz = AT(w + 2*g3, i), yz = AT(w + 4*g3, i);
                    const v2 p1 = AT(w, i)*f1 + xy*f2 + xz*f3, p2 = xy*f1 + AT(w + 3*g3, i)*f2 + yz*f3;
                    const v2 p3 = xz*f1 + yz*f2 + AT(w + 5*g3, i)*f3;
                    s[i & 1][0] += y2[i]*p3 - y3[i]*p2;
                    s[i & 1][1] += y3[i]*p1 - y1[i]*p3;
                    s[i & 1][2] += y1[i]*p2 - y2[i]*p1;
                }
                const double t[3] = {SUM(0), SUM(1), SUM(2)};
                for (int i = 0; i < 3; ++i) u[i] += pi4*t[i];
                continue;
            }
            const int dl = ikernel == STO_DLPN;
            const double *a = tnx + 3*(j0 + j), ax = (dl ? 2 : 1)*dot3(a, x), *qa = dl ? w + 3*g3 : w;
            for (int i = 0; i < g3/2; ++i) {
                const v2 b1 = AT(qa, i), b2 = AT(qa + g3, i), b3 = AT(qa + 2*g3, i), l1 = AT(f->line[dl ? 6 : 0], i), l2 = AT(f->line[dl ? 7 : 1], i);
                s[i & 1][0] -= l1*b1 + l2*(y2[i]*b3 - y3[i]*b2);
                s[i & 1][1] -= l1*b2 + l2*(y3[i]*b1 - y1[i]*b3);
                s[i & 1][2] -= l1*b3 + l2*(y1[i]*b2 - y2[i]*b1);
            }
            if (dl) {
                v2 r[3] = {{0, 0}, {0, 0}, {0, 0}};
                const double *ta = w + 6*g3;
                for (int i = 0; i < g3/2; ++i) {
                    const v2 v1 = AT(w, i), v2_ = AT(w + g3, i), v3 = AT(w + 2*g3, i);
                    const v2 q1 = AT(f->line[0], i), q2 = AT(f->line[1], i), q3 = AT(f->line[2], i);
                    const v2 f1 = AT(f->line[3], i), f2 = AT(f->line[4], i), f3 = AT(f->line[5], i);
                    const v2 p1 = v2_*y3[i] - v3*y2[i], p2 = v3*y1[i] - v1*y3[i], p3 = v1*y2[i] - v2_*y1[i];
                    const v2 aq = a[0]*q1 + a[1]*q2 + a[2]*q3, ap = a[0]*p1 + a[1]*p2 + a[2]*p3, af = a[0]*f1 + a[1]*f2 + a[2]*f3;
                    /* a.V - 6 T a, on q */
                    const v2 av = a[0]*v1 + a[1]*v2_ + a[2]*v3, xy = AT(ta + g3, i), xz = AT(ta + 2*g3, i), yz = AT(ta + 4*g3, i);
                    r[0] += (av - 6*AT(ta, i))*q1 - 6*(xy*q2 + xz*q3) + aq*v1 - ap*f1 - af*p1;
                    r[1] += (av - 6*AT(ta + 3*g3, i))*q2 - 6*(xy*q1 + yz*q3) + aq*v2_ - ap*f2 - af*p2;
                    r[2] += (av - 6*AT(ta + 5*g3, i))*q3 - 6*(xz*q1 + yz*q2) + aq*v3 - ap*f3 - af*p3;
                }
                for (int i = 0; i < 3; ++i) { s[0][i] = 2*(s[0][i] + s[1][i]) + r[i]; s[1][i] = (v2){0, 0}; }
            }
            const double t[3] = {SUM(0), SUM(1), SUM(2)};
            for (int i = 0; i < 3; ++i) u[i] = pi4*(a[0]*h[0][i] + a[1]*h[1][i] + a[2]*h[2][i] - ax*h[3][i] + t[i]);
        }
    }
#undef AT
#undef SUM
}

/* The four values of each nodal density from those of the modes. */
INLINE void nodal_values(const double *u, const double (*mode)[4], double (*node)[4])
{
    for (int k = 0; k < NV; k += 6) {
        v2 s[6][2];
        memset(s, 0, sizeof s);
        for (int m = 0; m < NV; ++m) {
            const v2 a = load(mode[m]), b = load(mode[m] + 2);
#pragma GCC unroll 6
            for (int q = 0; q < 6; ++q) { const double w = u[NV*(k + q) + m]; s[q][0] += w*a; s[q][1] += w*b; }
        }
        for (int q = 0; q < 6; ++q) { store(node[k + q], s[q][0]); store(node[k + q] + 2, s[q][1]); }
    }
}

/* H = 4 pi C[phi_k] as a matrix on a vector density: H v = s v + p x v. */
INLINE void action(const double h[4], double H[3][3])
{
    H[0][0] = H[1][1] = H[2][2] = h[0];
    H[0][1] = -h[3]; H[0][2] = h[2];
    H[1][0] = h[3];  H[1][2] = -h[1];
    H[2][0] = -h[2]; H[2][1] = h[1];
}

enum { NT = 4, NCOL = 9*NT, NROW = NG + 3*GMAX };

/* The rows of a tensor density v, f for t[S] and g for t[D] (t = 2), by the
 * nodal functions h(4,36) of a target x with normal a: on grad v and on the
 * edge values, in[row][3i+l], and on the nodal values, at[k][3i+l]. */
static void density_rows(double t, int g3, const double *x, const double *nx, const double *dy, const qa8_sto3d_fit_map *f,
                         const double *q, const double *tx, const double *a, const double (*h)[4], double (*in)[NCOL], double (*at)[9])
{
    for (int k = 0; k < NV; ++k) {
        const double *n = nx + 3*k, *y = x + 3*k, an = dot3(a, n);
        const double lam = t*(a[0]*(y[0] - tx[0]) + a[1]*(y[1] - tx[1]) + a[2]*(y[2] - tx[2]));
        double H[3][3], hn[3], ha[3], e[3];
        action(h[k], H);
        for (int i = 0; i < 3; ++i) { hn[i] = dot3(H[i], n); ha[i] = dot3(H[i], a); }
        const double c = dot3(a, hn), kn = lam*f->kappa[k] + 2*t*an;
        for (int l = 0; l < 3; ++l) e[l] = a[l] - kn*n[l];
        for (int i = 0; i < 3; ++i)
            for (int l = 0; l < 3; ++l) {
                for (int d = 0; d < 3; ++d) in[3*k + d][3*i + l] = lam*(H[i][d]*n[l] + (l == d ? hn[i] : 0));
                at[k][3*i + l] = lam*dot3(H[i], f->dn[k][l]) + t*ha[i]*n[l] + hn[i]*e[l] + (i == l ? c : 0);
            }
    }
    for (int j = 0; j < g3; ++j) {
        const double *d = dy + 3*j, *n = f->edge_n[j], b[3] = {t*q[j], t*q[g3 + j], t*q[2*g3 + j]};
        const double yn[3] = {d[1]*n[2] - d[2]*n[1], d[2]*n[0] - d[0]*n[2], d[0]*n[1] - d[1]*n[0]};
        const double yb[3] = {d[1]*b[2] - d[2]*b[1], d[2]*b[0] - d[0]*b[2], d[0]*b[1] - d[1]*b[0]};
        for (int i = 0; i < 3; ++i) for (int l = 0; l < 3; ++l) in[NG + j][3*i + l] = -(b[i]*yn[l] + yb[i]*n[l]);
    }
}

/* The matrix of the same operator, rows 3(j-1)+i and columns 3(k-1)+l of
 * moments(3m,108). x(3,36) and nx(3,36) are the nodes and normals, u(36,36)
 * takes nodal values to Koornwinder modes, and rot is the rotation of the local frame, whose transpose takes the result back. */
void qa8_sto3d_edge_translate_r64(int ikernel, int64_t m, const double *tx, const double *tnx, int64_t nbd, const double *sxbd,
                                  const double *dsxbd, const double *x, const double *nx, const double *u, const qa8_sto3d_fit_map *f,
                                  const double *w1, const double *line, const double *omega, const double *rot, double *moments)
{
    const int g = (int)nbd/3, N = degree(ikernel), nc = (N + 1)*(N + 1) + 3*g, g3 = 3*g, nw = tensors(ikernel), nr = NG + g3;
    const int64_t lda = 3*m;
    const int slp = ikernel == STO_SLP, dl = ikernel == STO_DLPN;
    const double (*R)[3] = (const double (*)[3])rot;   /* R[world][local] */
    edge_basis b;
    static _Thread_local edge_tables tab;
    static _Thread_local v2 rows[NC*(CHUNK/2 + 2)];
    static _Thread_local double mode[CHUNK][NV][4], val[CHUNK][NV][4], in[NROW][NCOL] __attribute__((aligned(16))), out[NCOL][NV], at[NT][NV][9];
    edge_basis_setup(g, N, sxbd, dsxbd, &b);
    edge_tables_setup(N, &b, &tab);
    const double scale = 0.079577471545947667884*(slp ? 0.5 : 1);
    for (int64_t j0 = 0; j0 < m; j0 += CHUNK) {
        const int n = m - j0 < CHUNK ? (int)(m - j0) : CHUNK;
        const int np = edge_rows(&tab, n, tx + 3*j0, w1 + j0*g3, omega + j0, rows);
        product(4*NV, nc, n, f->coef[0], rows, np, mode[0][0], 4*NV);
        for (int j = 0; j < n; ++j) nodal_values(u, (const double (*)[4])mode[j], val[j]);
        for (int j1 = 0; j1 < n; j1 += NT) {
            const int nt = n - j1 < NT ? n - j1 : NT;
            if (!slp) {
                for (int s = 0; s < nt; ++s) {
                    const int64_t j = j0 + j1 + s;
                    const double *t = tx + 3*j, *w = line + j*g3*nw, (*h)[4] = (const double (*)[4])val[j1 + s];
                    double (*col)[NCOL] = (double (*)[NCOL])(in[0] + 9*s);
                    if (ikernel != STO_DLP) {
                        density_rows(dl ? 2 : 1, g3, x, nx, dsxbd, f, dl ? w + 3*g3 : w, t, tnx + 3*j, h, col, at[s]);
                        continue;
                    }
                    for (int k = 0; k < NV; ++k) {
                        double H[3][3];
                        action(h[k], H);
                        const double r[3] = {t[0] - x[3*k], t[1] - x[3*k + 1], t[2] - x[3*k + 2]};
                        for (int i = 0; i < 3; ++i)
                            for (int l = 0; l < 3; ++l) {
                                for (int d = 0; d < 3; ++d) col[3*k + d][3*i + l] = r[l]*H[i][d];
                                at[s][k][3*i + l] = i == l ? -h[k][0] : 0;
                            }
                    }
                    for (int k = 0; k < g3; ++k) {
                        const double *d = dsxbd + 3*k;
                        for (int l = 0; l < 3; ++l) {
                            const double q0 = w[two[l][0]*g3 + k], q1 = w[two[l][1]*g3 + k], q2 = w[two[l][2]*g3 + k];
                            col[NG + k][l] = d[1]*q2 - d[2]*q1;
                            col[NG + k][3 + l] = d[2]*q0 - d[0]*q2;
                            col[NG + k][6 + l] = d[0]*q1 - d[1]*q0;
                        }
                    }
                }
                product(NV, nr, 9*nt, f->trace[0], (const v2 *)in, NCOL/2, out[0], NV);
                for (int s = 0; s < nt; ++s)
                    for (int c = 0; c < 9; ++c)
                        for (int k = 0; k < NV; ++k) out[9*s + c][k] += at[s][k][c];
            }
            if (dl) {
                /* from g to f */
                for (int s = 0; s < nt; ++s) {
                    const int64_t j = j0 + j1 + s;
                    const double *a = tnx + 3*j, *w = line + j*g3*nw, (*h)[4] = (const double (*)[4])val[j1 + s];
                    double (*col)[NCOL] = (double (*)[NCOL])(in[0] + 9*s);
                    for (int k = 0; k < NV; ++k) {
                        const double *n1 = nx + 3*k;
                        double H[3][3], E[3][3], en[3], hta[3];
                        action(h[k], H);
                        for (int i = 0; i < 3; ++i) {
                            for (int l = 0; l < 3; ++l) E[i][l] = out[9*s + 3*i + l][k];
                            en[i] = dot3(E[i], n1);
                            hta[i] = a[0]*H[0][i] + a[1]*H[1][i] + a[2]*H[2][i];
                        }
                        for (int i = 0; i < 3; ++i)
                            for (int l = 0; l < 3; ++l)
                                for (int d = 0; d < 3; ++d)
                                    col[3*k + d][3*i + l] = E[i][d]*n1[l] - H[i][d]*a[l] - (i == l ? hta[d] : 0) - (l == d ? en[i] : 0);
                    }
                    const double *ta = w + 6*g3;
                    for (int k = 0; k < g3; ++k) {
                        const double *d = dsxbd + 3*k, v[3] = {w[k], w[g3 + k], w[2*g3 + k]}, av = dot3(a, v);
                        const double p[3] = {v[1]*d[2] - v[2]*d[1], v[2]*d[0] - v[0]*d[2], v[0]*d[1] - v[1]*d[0]}, ap = dot3(a, p);
                        const double ay[3] = {a[1]*d[2] - a[2]*d[1], a[2]*d[0] - a[0]*d[2], a[0]*d[1] - a[1]*d[0]};
                        for (int i = 0; i < 3; ++i) {
                            double M[3];
                            for (int l = 0; l < 3; ++l) M[l] = -6*ta[two[i][l]*g3 + k];
                            M[i] += av;
                            const double my[3] = {M[1]*d[2] - M[2]*d[1], M[2]*d[0] - M[0]*d[2], M[0]*d[1] - M[1]*d[0]};
                            for (int l = 0; l < 3; ++l) col[NG + k][3*i + l] = my[l] + v[i]*ay[l] - p[i]*a[l] - (i == l ? ap : 0);
                        }
                    }
                }
                product(NV, nr, 9*nt, f->trace[0], (const v2 *)in, NCOL/2, out[0], NV);
            }
            for (int s = 0; s < nt; ++s) {
                const int64_t j = j0 + j1 + s;
                double *row = moments + 3*j;
                for (int k = 0; k < NV; ++k) {
                    double B[3][3];
                    if (slp) {
                        const double *h = val[j1 + s][k], *t = tx + 3*j;
                        const double r[3] = {x[3*k] - t[0], x[3*k + 1] - t[1], x[3*k + 2] - t[2]};
                        for (int i = 0; i < 3; ++i) for (int l = 0; l < 3; ++l) B[i][l] = h[i + 1]*r[l] + (i == l ? h[0] : 0);
                    } else
                        for (int i = 0; i < 3; ++i) for (int l = 0; l < 3; ++l) B[i][l] = out[9*s + 3*i + l][k];
                    for (int l = 0; l < 3; ++l) {
                        double *c = row + lda*(3*k + l), b1[3];
                        for (int i = 0; i < 3; ++i) b1[i] = scale*(B[i][0]*R[l][0] + B[i][1]*R[l][1] + B[i][2]*R[l][2]);
                        for (int i = 0; i < 3; ++i) c[i] = R[i][0]*b1[0] + R[i][1]*b1[1] + R[i][2]*b1[2];
                    }
                }
            }
        }
    }
}
