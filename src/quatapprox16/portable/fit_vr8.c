/* FP64 order-8 Laplace layer potentials on the edges of one patch.
 *
 * Let u be harmonic near the patch, r = y-x, R = |r| and w = r x y' on an
 * edge y(t). With u = sum u_h(r) in homogeneous degrees about the target x
 * and A = sum_{h>0} u_h/h,
 *
 *   I[u](x) = int (1/R) du/dn - u d(1/R)/dn dS
 *           = Omega u(x) + closed int (w.grad A)/R dt,                     (1)
 *
 * Omega = int r.n/R^3 dS. The numerator N[u] = w.grad A is harmonic in x, so
 * at each edge node it is one row of a small matrix times the harmonics of x.
 * The fit gives a left-monogenic F = [F0,f] = sum grad(Im B) a of degree 9
 * through the 55 VR10 nodes, D F = 0, from the degree-7 interpolant of the VR8
 * values. With all products exact in F the four potentials are
 *
 *   -4 pi D      = Omega F0 + int (N[F0] + y'.f)/R,          F = [sigma,0]
 *    4 pi grad S = Omega f + int (N[f] - y' F0 - y' x f)/R,  F = [0,sigma n]
 *    4 pi S      = Omega P0 + int (N[P0] + y'.p)/R,          P = Phi - Psi
 *   -4 pi grad D = Omega grad F0 + int (N[grad F0] - y' x grad F0)/R
 *                  + int (r x (y' F0) + r (y'.f))/R^3,       F = [sigma,0]
 *
 * The DLPnn, grad grad D, is the derivative of the last, see below.
 *
 * where D Phi = F = [0,sigma n] and Psi is the monogenic fit of Phi, so P
 * vanishes on the patch. F, f, y'.f and so on without an argument are taken
 * at the edge point: they do not depend on the target.
 *
 * The third axis of the local frame is the gauge direction of the solid
 * angle: Omega = int (r2 y1' - r1 y2')(R+r3)/(R rho^2), rho^2 = r1^2+r2^2. */
#include "vr8.h"

/* Put the rows of order(56,36) in the order that partial pivoting picks on a flat triangle.
 * Rows 37 to 56 of the second page get M with order(37:56,:) = M order(1:36,:). */
void qa8_lap3ddlp_fit_order_r64(const double *x, double *order)
{
    column a[NF];
    double inv[NF][4];
    int pivot[NF];
    fit_matrix(x, order, a, 0);
    if (factor(NF, NF, a, inv, pivot)) return;
    for (int l = 0; l < NV; ++l)
        for (int i = 0; i < NF; ++i) {
            const double t = order[NF*l + i];
            order[NF*l + i] = order[NF*l + pivot[i]];
            order[NF*l + pivot[i]] = t;
        }
    memset(a, 0, sizeof a);
    for (int l = 0; l < NV; ++l) for (int i = 0; i < NF; ++i) a[i][l >> 1][0][l & 1] = order[NF*l + i];
    if (factor(NV, NF, a, inv, pivot)) return;
    back(NV, NF - NV, a, (const double (*)[4])inv, a + NV);
    for (int l = 0; l < NV; ++l) for (int i = NV; i < NF; ++i) order[NF*(NV + l) + i] = a[i][l >> 1][0][l & 1];
}

/* P = Phi - Psi of a pair of densities at P, 121 rows ld apart and four fields,
 * from their coefficients: a[r] for F and s[r] for Psi. */
INLINE void potential_pair(const column a[2], const column s[2], double *P, int ld)
{
    v2 psi[4*NH];
    monogenic_pair(s[0], s[1], (double *)psi, 2, 2*NH);
    for (int c = 0; c < 4; ++c) {
        double *p = P + c*(int64_t)ld*NHMAX;
        for (int k = 0; k < NH; ++k) store(p + k*ld, -psi[c*NH + k]);
        for (int k = NH; k < NHMAX; ++k) store(p + k*ld, both(0));
        for (int n = 1, k = 0; n <= NMAX; ++n)
            for (int m = 1; m <= n; ++m, ++k) {
                const v2 u = a[0][k >> 1][c], v = a[1][k >> 1][c];
                double *o = p + (n*n + 2*m)*ld;
                store(o, load(o) + fact[n]*(k & 1 ? ZIP(u, v, 1) : ZIP(u, v, 0)));
            }
    }
}

/* ---- The fit of many densities. ----
 * The data have degree 7. So rows 37 to 56 of the system less M times rows 1 to 36 have none,
 * and go first, with the last 20 columns. The other 36 follow in the blocks of cut. */
static const int cut[] = {0, 12, 24, 36};
enum { CUTS = 3, NLOW = NF - NV };

/* Rows 37 to 56 of nc columns less M times rows 1 to 36, but for the components below first. */
static void clear_rows(int first, int nc, const double *order, column *c)
{
    static _Thread_local v2 b[NV*2*NF], m[NV*NLOW/2];
    static _Thread_local double o[4*NF*NLOW];
    const int n = (4 - first)*nc;
    for (int l = 0; l < NV; ++l) memcpy(m + l*NLOW/2, order + NF*(NV + l) + NV, NLOW*sizeof(double));
    for (int h = first; h < 4; ++h)
        for (int j = 0; j < nc; j += 2)
            for (int l = 0; l < NV; l += 2) {
                const v2 p = c[j][l/2][h], q = c[j + 1][l/2][h];
                v2 *t = b + l*n/2 + ((h - first)*nc + j)/2;
                t[0] = ZIP(p, q, 0); t[n/2] = ZIP(p, q, 1);
            }
    product(NLOW, NV, n, (const double *)m, b, n/2, o, NLOW);
    for (int h = first; h < 4; ++h)
        for (int j = 0; j < nc; ++j)
            for (int i = 0; i < NLOW/2; ++i) c[j][NV/2 + i][h] -= load(o + ((h - first)*nc + j)*NLOW + 2*i);
}

/* Minus the inverse of the n by n block of a at row and column k, in its place. */
static int invert(int k, int n, column *a)
{
    column d[2*NLOW];
    double inv[NF][4];
    int pivot[NF];
    for (int j = 0; j < n; ++j) {
        memcpy(d[j], a[k + j] + k/2, n/2*sizeof *d[0]);
        memset(d[n + j], 0, n/2*sizeof *d[0]);
        d[n + j][j/2][0][j & 1] = -1;
    }
    const int info = factor(n, 2*n, d, inv, pivot);
    if (info) return info;
    back(n, n, d, (const double (*)[4])inv, d + n);
    for (int j = 0; j < n; ++j) memcpy(a[k + j] + k/2, d[n + j], n/2*sizeof *d[0]);
    return 0;
}

/* Rows k to k+n of nc columns c times that inverse, and rows lo to 36 less their part of them. */
static void eliminate(int k, int n, int lo, int nc, const column *a, column *c)
{
    quaternion_product(n, n, nc, a + k, k, (const column *)c, k, 0, c, k);
    if (lo < NV) quaternion_product(NV - lo, n, nc, a + k, lo, (const column *)c, k, 1, c, lo);
}

static int block_factor(const double *order, column *a)
{
    clear_rows(1, NF, order, a);   /* the columns are pure vectors */
    int info = invert(NV, NLOW, a);
    if (info) return info;
    eliminate(NV, NLOW, 0, NV, (const column *)a, a);
    for (int b = 0; b < CUTS; ++b) {
        const int k = cut[b], e = cut[b + 1];
        if ((info = invert(k, e - k, a))) return info;
        if (e < NV) eliminate(k, e - k, e, NV - e, (const column *)a, a + e);
    }
    return 0;
}
/* Solve for nc columns c, which have zeros in rows 37 to 56 if zero is set. */
static void block_solve(int zero, int nc, const column *a, column *c)
{
    if (!zero) eliminate(NV, NLOW, 0, nc, a, c);
    for (int b = 0; b < CUTS; ++b) eliminate(cut[b], cut[b + 1] - cut[b], cut[b + 1], nc, a, c);
    for (int b = CUTS - 2; b >= 0; --b) {
        const int k = cut[b], e = cut[b + 1];
        quaternion_product(e - k, NV - e, nc, a + e, k, (const column *)c, e, 1, c, k);
    }
    quaternion_product(NLOW, NV, nc, a, NV, (const column *)c, 0, 1, c, NV);
}

/* Fit nd densities, one or an even number up to 36. rhs(4,36,nd) are the
 * quaternion traces at the nodes x(3,36) of the local frame. F(nd,100,4) gets
 * four packed fields of degree 9. With potential, for SLP, P(nd,121,4) gets the
 * potential Phi-Psi of degree 10. */
int32_t qa8_lap3d_fit(int nd, int potential, const double *x, const double *order, const double *rhs, double *F, double *P)
{
    static _Thread_local column a[NF + NV], s[NV];
    static _Thread_local double r[NF*4*NV], t[NF*4*NV];
    v2 phi[NF][NP];
    double inv[NF][4];
    int pivot[NF], info;
    const int blocks = nd > 10, nc = blocks ? (nd + 3)/4*4 : nd;
    fit_matrix(x, order, a, potential ? phi : 0);
    memset(a + NF, 0, nc*sizeof *a);
    if (blocks) {
        for (int h = 0; h < 4; ++h) {   /* [sigma,0] and [0,sigma n] have zero components */
            int any = 0;
            for (int l = 0; l < NV; ++l) for (int j = 0; j < nd; ++j) any |= (r[nd*l + j] = rhs[4*(NV*j + l) + h]) != 0;
            if (!any) continue;
            product(nd, NV, NV, r, (const v2 *)order, NP, t, nd);
            for (int j = 0; j < nd; ++j) for (int i = 0; i < NV; i += 2) a[NF + j][i >> 1][h] = (v2){t[nd*i + j], t[nd*i + nd + j]};
        }
    } else {
        for (int l = 0; l < NV; ++l) for (int j = 0; j < nd; ++j) memcpy(r + 4*(nd*l + j), rhs + 4*(NV*j + l), 4*sizeof(double));
        product(4*nd, NV, NF, r, (const v2 *)order, NP, t, 4*nd);
        for (int j = 0; j < nd; ++j) for (int i = 0; i < NF; ++i) put(a[NF + j], i, t + 4*(nd*i + j));
    }
    info = blocks ? block_factor(order, a) : factor(NF, NF + nd, a, inv, pivot);
    if (info) return info;
    if (blocks) block_solve(1, nc, (const column *)a, a + NF);
    else back(NF, nd, a, (const double (*)[4])inv, a + NF);
    if (nd == 1) monogenic_coefficients(a[NF], F, 1, NH);
    else for (int j = 0; j < nd; j += 2) monogenic_pair(a[NF + j], a[NF + j + 1], F + j, nd, nd*NH);
    if (!potential) return 0;
    /* the second trace, Phi at the nodes, through the stored factors */
    memset(s, 0, nc*sizeof *s);
    for (int j = 0; j < nd; ++j) for (int k = 0; k < NF; ++k) get(a[NF + j], k, r + 4*(nd*k + j));
    product(4*nd, NF, NF, r, phi[0], NP, t, 4*nd);
    for (int j = 0; j < nd; ++j) for (int i = 0; i < NF; ++i) put(s[j], i, t + 4*(nd*i + j));
    if (blocks) { clear_rows(0, nc, order, s); block_solve(0, nc, (const column *)a, s); }
    else solve(nd, a, (const double (*)[4])inv, pivot, s);
    for (int j = 0; j < nd; j += 2) {
        column u[2], v[2];
        const int j1 = j + (nd > 1);
        memcpy(u[0], a[NF + j], sizeof *u); memcpy(u[1], a[NF + j1], sizeof *u);
        memcpy(v[0], s[j], sizeof *v); memcpy(v[1], s[j1], sizeof *v);
        if (nd > 1) { potential_pair((const column *)u, (const column *)v, P + j, nd); continue; }
        v2 one[4*NHMAX];
        potential_pair((const column *)u, (const column *)v, (double *)one, 2);
        for (int k = 0; k < 4*NHMAX; ++k) P[k] = one[k][0];
    }
    return 0;
}

/* The DLP, DLPn and DLPnn share a fit, and the SLPn has it for other traces. */
void qa8_lap3ddlp_build_fit_r64(int64_t nc, const double *sx, const double *order, const double *density, double *a, int32_t *info)
{
    *info = qa8_lap3d_fit((int)nc, 0, sx, order, density, a, 0);
}
void qa8_lap3dslp_build_fit_r64(int64_t nc, const double *sx, const double *order, const double *density, double *a, double *b,
                                int32_t *info)
{
    *info = qa8_lap3d_fit((int)nc, 1, sx, order, density, a, b);
}


/* ======== Stokes, by the formulas in vr8.h ======== */

/* ---- The fits. ---- */

typedef struct {
    column a[NF + 4];
    double inv[NF][4];
    int pivot[NF];
    const double *order;
    const double *x, *n;
    v2 nodes[NN*NV/2];                   /* harmonics up to degree 8 at the VR8 nodes */
} fit_data;

/* Surface gradients at the nodes, grad[k][node][3], and, if val is present, edge values
 * of the scalar fields q[k][100], k < K. */
static void traces(const fit_data *d, const edge_basis *b, int K, const double (*q)[NH], double (*grad)[NV][3], double (*val)[3*GMAX])
{
    double g[3*4][NHMAX], out[12][NV];
    v2 c[NN*6], f[3*GMAX/2];
    for (int k = 0; k < K; ++k) {
        gradient_coefficients(1, NMAX - 1, q[k], 1, g[3*k], 1, NHMAX);
        if (!val) continue;
        edge_values(b, NMAX - 1, q[k], 1, f);
        memcpy(val[k], f, 3*b->g*sizeof(double));
    }
    const int np = (3*K + 3)/4*2;
    for (int i = 0; i < NN; ++i)
        for (int j = 0; j < 2*np; ++j) ((double *)(c + i*np))[j] = g[j < 3*K ? j : 3*K - 1][i];
    product(NV, NN, 3*K, (const double *)d->nodes, c, np, out[0], NV);
    for (int k = 0; k < K; ++k)
        for (int i = 0; i < NV; ++i) {
            const double *n = d->n + 3*i, h[3] = {out[3*k][i], out[3*k + 1][i], out[3*k + 2][i]}, s = dot3(n, h);
            for (int c3 = 0; c3 < 3; ++c3) grad[k][i][c3] = h[c3] - s*n[c3];
        }
}

/* Add the vector part of 4 pi C of the fits of the n columns a, n <= 8, each to the three
 * columns col[j] of coef. */
static void add_vectors(const edge_basis *b, int n, const column *a, int nb, const int (*col)[3], double (*coef)[12])
{
    const int m = (n + 1)/2*2, g3 = 3*b->g;
    double q[NH*4*8], f[3*GMAX*4*8];
    for (int j = 0; j < m; j += 2) monogenic_pair(a[j], a[j + 1 < n ? j + 1 : j], q + j, 4*m, m);
    product(4*m, NH, g3, q, b->s, 3*b->ne, f, 4*m);
    for (int k = 0; k < NH; ++k)
        for (int j = 0; j < n; ++j)
            for (int c = 0; c < 3; ++c) coef[k][col[j][c]] += q[4*m*k + (c + 1)*m + j];
    for (int i = 0; i < g3; ++i) {
        const double y[3] = {((const double *)b->d[0])[i], ((const double *)b->d[1])[i], ((const double *)b->d[2])[i]};
        for (int j = 0; j < n; ++j) {
            const double *p = f + 4*m*i + j;
            coef[nb + i][col[j][0]] -= y[0]*p[0] + y[1]*p[3*m] - y[2]*p[2*m];
            coef[nb + i][col[j][1]] -= y[1]*p[0] + y[2]*p[m] - y[0]*p[3*m];
            coef[nb + i][col[j][2]] -= y[2]*p[0] + y[0]*p[2*m] - y[1]*p[m];
        }
    }
}

/* The four fields q[j][4][100] of the fits of the n columns a, n even. */
static void coefficients(int n, const column *a, double (*q)[4][NH])
{
    for (int j = 0; j < n; j += 2) {
        double p[4][NH][2];
        monogenic_pair(a[j], a[j + 1], p[0][0], 2, 2*NH);
        for (int c = 0; c < 4; ++c)
            for (int i = 0; i < NH; ++i) { q[j][c][i] = p[c][i][0]; q[j + 1][c][i] = p[c][i][1]; }
    }
}

/* Add the scalar part, of a fit q[4][ld] of degree N. */
static void add_scalar(const edge_basis *b, int N, const double *q, int ld, int nb, int col, double (*coef)[12])
{
    v2 f[3][3*GMAX/2];
    for (int c = 0; c < 3; ++c) edge_values(b, N, q + (c + 1)*ld, 1, f[c]);
    const double *p[3] = {(const double *)f[0], (const double *)f[1], (const double *)f[2]};
    for (int k = 0; k < (N + 1)*(N + 1); ++k) coef[k][col] += q[k];
    for (int i = 0; i < 3*b->g; ++i)
        for (int c = 0; c < 3; ++c) coef[nb + i][col] += ((const double *)b->d[c])[i]*p[c][i];
}

/* W[v] at the nodes from v and the gradients of v and n. */
static void normal_density(const fit_data *d, const double (*v)[3], const double (*dv)[NV][3], const double (*dn)[NV][3], double (*w)[3])
{
    for (int i = 0; i < NV; ++i) {
        const double *n = d->n + 3*i, div = dv[0][i][0] + dv[1][i][1] + dv[2][i][2];
        const double kappa = dn[0][i][0] + dn[1][i][1] + dn[2][i][2], h = div - kappa*dot3(n, v[i]);
        for (int c = 0; c < 3; ++c) {
            w[i][c] = h*n[c];
            for (int j = 0; j < 3; ++j) w[i][c] += n[j]*dv[j][i][c] + v[i][j]*dn[j][i][c];
        }
    }
}

/* One density f(3,36) at the nodes x(3,36) with unit normals nx(3,36), all in
 * the local frame, on edge nodes edge(3,g,3) with tangents deriv(3,g,3). */
static int32_t build_fit(int ikernel, int g, const double *x, const double *nx, const double *order, const double *sigma,
                         const double *edge, const double *deriv, qa8_sto3d_fit *out)
{
    static _Thread_local fit_data d;
    static _Thread_local edge_basis b;
    const int slp = ikernel == STO_SLP, N = degree(ikernel), nb = (N + 1)*(N + 1);
    const double (*f)[3] = (const double (*)[3])sigma, (*n)[3] = (const double (*)[3])nx, (*y)[3] = (const double (*)[3])x;
    static const int by_three[4][3] = {{0, 1, 2}, {3, 4, 5}, {6, 7, 8}, {9, 10, 11}};
    double (*coef)[12] = out->coef, q[4][4][NH];
    v2 phi[NF][NP];
    memset(coef, 0, (nb + 3*g)*sizeof *coef);
    d.x = x; d.n = nx; d.order = order;
    edge_basis_setup(g, N, edge, deriv, &b);
    fit_matrix(x, order, d.a, slp ? phi : 0);
    /* first the fits [0,f_i n], [0,y.f n], or [f_j,0] and [0,n] */
    for (int k = 0; k < NV; ++k) {
        for (int j = 0; j < 4; ++j) {
            const double s = j < 3 ? f[k][j] : dot3(y[k], f[k]);
            const double p[4] = {0, s*n[k][0], s*n[k][1], s*n[k][2]}, r[4] = {s, 0, 0, 0}, h[4] = {0, n[k][0], n[k][1], n[k][2]};
            put(d.a[NF + j], k, slp ? p : j < 3 ? r : h);
        }
    }
    const int first = ikernel == STO_DLP ? 3 : 4;
    fit_nodes(first, order, d.a + NF);
    if (first < 4) memset(d.a[NF + 3], 0, sizeof(column));
    int info = factor(NF, NF + 4, d.a, d.inv, d.pivot);
    if (info) return info;
    const double (*inv)[4] = (const double (*)[4])d.inv;
    back(NF, first, d.a, inv, d.a + NF);

    if (slp) {
        column s[4];
        memset(s, 0, sizeof s);
        add_vectors(&b, 4, d.a + NF, nb, by_three, coef);
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < NF; ++k) {
                double p[4];
                get(d.a[NF + j], k, p);
                for (int i = 0; i < NP; ++i)
                    for (int c = 0; c < 4; ++c) s[j][i][c] += phi[k][i]*p[c];
            }
        solve(3, d.a, inv, d.pivot, s);
        coefficients(4, s, q);
        for (int j = 0; j < 3; ++j) {
            double P[4][NHMAX];
            for (int c = 0; c < 4; ++c) {
                for (int k = 0; k < NH; ++k) P[c][k] = -q[j][c][k];
                for (int k = NH; k < NHMAX; ++k) P[c][k] = 0;
            }
            for (int l = 1, k = 0; l <= NMAX; ++l)
                for (int m = 1; m <= l; ++m, ++k) {
                    double p[4];
                    get(d.a[NF + j], k, p);
                    for (int c = 0; c < 4; ++c) P[c][l*l + 2*m] += fact[l]*p[c];
                }
            add_scalar(&b, NMAX, P[0], NHMAX, nb, 9 + j, coef);
        }
        edge_fold(N, &b, 12, coef[0]);
        return 0;
    }

    v2 p[3][NP];
    for (int i = 0; i < NV/2; ++i) for (int c = 0; c < 3; ++c) p[c][i] = (v2){y[2*i][c], y[2*i + 1][c]};
    harmonics(NMAX - 2, NV/2, p[0], p[1], p[2], d.nodes);
    double fields[4][NH], df[3][NV][3], dn[3][NV][3], fe[3][3*GMAX], ne[3][3*GMAX];
    coefficients(4, d.a + NF, q);
    for (int j = 0; j < 3; ++j) {
        memcpy(fields[j], q[j][0], sizeof fields[j]);
        if (ikernel == STO_DLP) add_scalar(&b, NMAX - 1, q[j][0], NH, nb, 9 + j, coef);
    }
    traces(&d, &b, 3, (const double (*)[NH])fields, df, fe);
    if (ikernel == STO_DLP) {
        column c[4];
        for (int k = 0; k < NV; ++k) {
            double s[4] = {0};
            for (int j = 0; j < 3; ++j) {
                const double r[4] = {0, df[j][k][0], df[j][k][1], df[j][k][2]};
                put(c[j], k, r);
                for (int h = 1; h < 4; ++h) s[h] += y[k][j]*r[h];
            }
            put(c[3], k, s);
        }
        fit_nodes(4, order, c);
        solve(4, d.a, inv, d.pivot, c);
        add_vectors(&b, 4, c, nb, by_three, coef);
        for (int c3 = 0; c3 < 3; ++c3) memcpy(out->line[c3], fe[c3], 3*g*sizeof(double));
        edge_fold(N, &b, 12, coef[0]);
        return 0;
    }

    traces(&d, &b, 3, (const double (*)[NH])q[3] + 1, dn, ne);
    for (int i = 0; i < 3*g; ++i) {
        const double s = 1/sqrt(ne[0][i]*ne[0][i] + ne[1][i]*ne[1][i] + ne[2][i]*ne[2][i]);
        for (int c = 0; c < 3; ++c) ne[c][i] *= s;
    }
    const double (*v)[3] = f, (*dv)[NV][3] = (const double (*)[NV][3])df;
    double gd[NV][3], dg[3][NV][3], ge[3][3*GMAX], w[NV][3];
    const double *ve[3] = {fe[0], fe[1], fe[2]}, *dy[3] = {(const double *)b.d[0], (const double *)b.d[1], (const double *)b.d[2]};
    column c[7];
    if (ikernel == STO_DLPN) {
        memset(c[3], 0, sizeof c[3]);
        for (int k = 0; k < NV; ++k) {
            const double div = df[0][k][0] + df[1][k][1] + df[2][k][2];
            for (int l = 0; l < 3; ++l)
                gd[k][l] = n[k][0]*df[0][k][l] + n[k][1]*df[1][k][l] + n[k][2]*df[2][k][l] - div*n[k][l];
        }
        for (int i = 0; i < NV; ++i)
            for (int j = 0; j < 3; ++j) { const double r[4] = {gd[i][j], 0, 0, 0}; put(c[j], i, r); }
        fit_nodes(3, order, c);
        solve(3, d.a, inv, d.pivot, c);
        coefficients(4, c, q);
        for (int j = 0; j < 3; ++j) memcpy(fields[j], q[j][0], sizeof fields[j]);
        traces(&d, &b, 3, (const double (*)[NH])fields, dg, ge);
        v = (const double (*)[3])gd;
        dv = (const double (*)[NV][3])dg;
        for (int h = 0; h < 3; ++h) {
            const int h1 = (h + 1)%3, h2 = (h + 2)%3;
            ve[h] = ge[h];
            for (int i = 0; i < 3*g; ++i) out->line[h][i] = dy[h1][i]*fe[h2][i] - dy[h2][i]*fe[h1][i];
            memcpy(out->line[3 + h], fe[h], 3*g*sizeof(double));
        }
    }
    const int at = ikernel == STO_DLPN ? 6 : 0;
    for (int i = 0; i < 3*g; ++i) {
        double t = 0, s = 0;
        for (int h = 0; h < 3; ++h) {
            const int h1 = (h + 1)%3, h2 = (h + 2)%3;
            t += dy[h][i]*(ne[h1][i]*ve[h2][i] - ne[h2][i]*ve[h1][i]);
            s += ne[h][i]*ve[h][i];
        }
        out->line[at][i] = t;
        out->line[at + 1][i] = s;
    }
    /* W, the three densities with y_m and the three with n */
    normal_density(&d, v, dv, (const double (*)[NV][3])dn, w);
    for (int k = 0; k < NV; ++k) {
        const int dl = ikernel == STO_DLPN;
        const double s = dot3(n[k], v[k]), t = dl ? 2 : 1;
        const double r[4] = {0, w[k][0], w[k][1], w[k][2]};
        put(c[6], k, r);
        for (int m = 0; m < 3; ++m) {
            double r1[4] = {0}, r2[4] = {0};
            const double h = v[k][m] - 2*t*n[k][m]*s;
            for (int l = 0; l < 3; ++l) {
                r1[l + 1] = t*y[k][m]*w[k][l] + h*n[k][l] - (dl ? df[m][k][l] : 0);
                r2[l + 1] = v[k][m]*n[k][l] - (dl ? df[m][k][l] : 0);
            }
            r1[m + 1] += t*s;
            put(c[m], k, r1);
            put(c[3 + m], k, r2);
        }
    }
    fit_nodes(7, order, c);
    solve(7, d.a, inv, d.pivot, c);
    static const int col[7][3] = {{0, 1, 2}, {3, 4, 5}, {6, 7, 8}, {0, 3, 6}, {1, 4, 7}, {2, 5, 8}, {9, 10, 11}};
    add_vectors(&b, 7, c, nb, col, coef);
    edge_fold(N, &b, 12, coef[0]);
    return 0;
}

/* The fits of the 36 Koornwinder modes, v(36,36) at the nodes. u(36,36) is the
 * inverse of v. The unit nodal densities have large coefficients on a thin
 * patch, which cancel in the sum over the nodes. Hence u acts on values at the
 * nodes, edge nodes and targets, not on coefficients. */
static int32_t build_fit_map(int ikernel, int g, const double *x, const double *nx, const double *order, const double *u,
                             const double *v, const double *edge, const double *deriv, qa8_sto3d_fit_map *out)
{
    static _Thread_local double F[4][NH][NV], P[4][NHMAX][NV], rhs[NV][NV][4], f[4][3*GMAX][NV], ph[4][3*GMAX][NV];
    static _Thread_local edge_basis b;
    const int slp = ikernel == STO_SLP, N = degree(ikernel), nb = (N + 1)*(N + 1), g3 = 3*g;
    for (int k = 0; k < NV; ++k)
        for (int i = 0; i < NV; ++i) {
            const double p = v[NV*k + i];
            rhs[k][i][0] = slp ? 0 : p;
            for (int c = 0; c < 3; ++c) rhs[k][i][c + 1] = slp ? p*nx[3*i + c] : 0;
        }
    const int32_t info = qa8_lap3d_fit(NV, slp, x, order, rhs[0][0], F[0][0], P[0][0]);
    if (info) return info;
    edge_basis_setup(g, N, edge, deriv, &b);
    for (int c = 0; c < 4; ++c) product(NV, NH, g3, F[c][0], b.s, 3*b.ne, f[c][0], NV);
    for (int c = 1; slp && c < 4; ++c) product(NV, NHMAX, g3, P[c][0], b.s, 3*b.ne, ph[c][0], NV);
    /* columns 4k: the scalar part or S, 4k+1 to 4k+3 the vector part or grad S */
    const double (*h)[3*GMAX][NV] = (const double (*)[3*GMAX][NV])(slp ? ph : f);
    for (int i = 0; i < nb; ++i) {
        const double *h0 = slp ? P[0][i] : F[0][i];
        double (*o)[4] = (double (*)[4])out->coef[i];
        if (i < NH) for (int k = 0; k < NV; ++k) { o[k][0] = h0[k]; o[k][1] = F[1][i][k]; o[k][2] = F[2][i][k]; o[k][3] = F[3][i][k]; }
        else for (int k = 0; k < NV; ++k) { o[k][0] = h0[k]; o[k][1] = o[k][2] = o[k][3] = 0; }
    }
    for (int i = 0; i < g3; ++i) {
        const double y1 = b.d[0][i/2][i%2], y2 = b.d[1][i/2][i%2], y3 = b.d[2][i/2][i%2];
        double (*o)[4] = (double (*)[4])out->coef[nb + i];
        for (int k = 0; k < NV; ++k) {
            const double f0 = f[0][i][k], f1 = f[1][i][k], f2 = f[2][i][k], f3 = f[3][i][k];
            o[k][0] = y1*h[1][i][k] + y2*h[2][i][k] + y3*h[3][i][k];
            o[k][1] = y3*f2 - y1*f0 - y2*f3;
            o[k][2] = y1*f3 - y2*f0 - y3*f1;
            o[k][3] = y2*f1 - y3*f0 - y1*f2;
        }
    }
    edge_fold(N, &b, 4*NV, out->coef[0]);
    if (slp) return 0;
    static _Thread_local fit_data d;
    d.x = x; d.n = nx; d.order = order;
    v2 p[3][NP];
    for (int i = 0; i < NV/2; ++i) for (int c = 0; c < 3; ++c) p[c][i] = (v2){x[6*i + c], x[6*i + 3 + c]};
    harmonics(NMAX - 2, NV/2, p[0], p[1], p[2], d.nodes);
    /* the traces of the modes, then of the nodal densities */
    static _Thread_local double mode[NG + 3*GMAX][NV], ut[NV*NV];
    for (int k = 0; k < NV; k += 4) {
        double q[4][NH], grad[4][NV][3];
        for (int c = 0; c < 4; ++c) for (int i = 0; i < NH; ++i) q[c][i] = F[0][i][k + c];
        traces(&d, &b, 4, (const double (*)[NH])q, grad, 0);
        for (int c = 0; c < 4; ++c) for (int i = 0; i < NG; ++i) mode[i][k + c] = grad[c][i/3][i%3];
    }
    memcpy(mode + NG, f[0], g3*sizeof *mode);
    for (int k = 0; k < NV; ++k) for (int j = 0; j < NV; ++j) ut[NV*k + j] = u[NV*j + k];
    qa8_gemm(NV, NG + g3, NV, ut, NV, mode[0], NV, out->trace[0], NV);
    if (ikernel == STO_DLP) return 0;
    /* the fit of [0,n] by those of the modes: F_k times (u n)_k from the right */
    double q[4][NH] = {{0}}, grad[3][NV][3], val[3][3*GMAX], modes[NV][3] = {{0}};
    for (int i = 0; i < NV; ++i) for (int k = 0; k < NV; ++k) for (int c = 0; c < 3; ++c) modes[k][c] += u[NV*i + k]*nx[3*i + c];
    for (int i = 0; i < NH; ++i)
        for (int k = 0; k < NV; ++k) {
            const double *n = modes[k], f0 = F[0][i][k], f1 = F[1][i][k], f2 = F[2][i][k], f3 = F[3][i][k];
            q[1][i] += f0*n[0] + f2*n[2] - f3*n[1];
            q[2][i] += f0*n[1] + f3*n[0] - f1*n[2];
            q[3][i] += f0*n[2] + f1*n[1] - f2*n[0];
        }
    traces(&d, &b, 3, (const double (*)[NH])q + 1, grad, val);
    for (int i = 0; i < NV; ++i) {
        for (int j = 0; j < 3; ++j) for (int c = 0; c < 3; ++c) out->dn[i][j][c] = grad[j][i][c];
        out->kappa[i] = grad[0][i][0] + grad[1][i][1] + grad[2][i][2];
    }
    for (int i = 0; i < 3*g; ++i) {
        const double s = 1/sqrt(val[0][i]*val[0][i] + val[1][i]*val[1][i] + val[2][i]*val[2][i]);
        for (int c = 0; c < 3; ++c) out->edge_n[i][c] = s*val[c][i];
    }
    return 0;
}

void qa8_sto3d_build_fit_r64(int ikernel, const double *sx, const double *snx, const double *order, const double *sigma, int64_t nbd,
                             const double *sxbd, const double *dsxbd, qa8_sto3d_fit *fit, int32_t *info)
{
    *info = build_fit(ikernel, (int)nbd/3, sx, snx, order, sigma, sxbd, dsxbd, fit);
}
void qa8_sto3d_build_fit_map_r64(int ikernel, const double *sx, const double *snx, const double *order, const double *koorn_u,
                                 const double *koorn_v, int64_t nbd, const double *sxbd, const double *dsxbd,
                                 qa8_sto3d_fit_map *fit_map, int32_t *info)
{
    *info = build_fit_map(ikernel, (int)nbd/3, sx, snx, order, koorn_u, koorn_v, sxbd, dsxbd, fit_map);
}
