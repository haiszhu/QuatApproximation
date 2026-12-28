/* The fits of order 4, FP64 AVX2: the quaternion fits of the DLP and SLPn, and the Stokes data with their harmonic fits. */
#include "vr4.h"

/* c(ldc,n) = a(lda,k) b(ldb,n), m rows. */
void qa4_gemm_r64(int64_t m, int64_t n, int64_t k, const double *a, int64_t lda, const double *b, int64_t ldb, double *c, int64_t ldc)
{
    for (int64_t j = 0; j < n; ++j) {
        double *restrict out = c + j*ldc;
        for (int64_t i = 0; i < m; ++i) out[i] = 0;
        for (int64_t l = 0; l < k; ++l)
            for (int64_t i = 0; i < m; ++i) out[i] += a[i + l*lda]*b[l + j*ldb];
    }
}

/* The columns of a quaternion at the ten nodes, in three vectors whose last two entries are zero. */
enum { QV = 3 };
typedef v4 nodal4[4][QV];
/* c -= l u for quaternions */
INLINE void minus_product(v4 *restrict c0, v4 *restrict c1, v4 *restrict c2, v4 *restrict c3, v4 l0, v4 l1, v4 l2, v4 l3, v4 u0, v4 u1, v4 u2, v4 u3)
{
    *c0 = MA(l3, u3, MA(l2, u2, MA(l1, u1, NMA(l0, u0, *c0))));
    *c1 = MA(l3, u2, NMA(l2, u3, NMA(l1, u0, NMA(l0, u1, *c1))));
    *c2 = NMA(l3, u1, NMA(l2, u0, MA(l1, u3, NMA(l0, u2, *c2))));
    *c3 = NMA(l3, u0, MA(l2, u1, NMA(l1, u2, NMA(l0, u3, *c3))));
}

/* The coefficients a(4,10,nc) with sum over k of g_k(x_s) a_k = f_s at the nodes x_s = sx(:,s) in the patch frame, quaternion
 * products with the vector quaternion g_k = grad Im(R_l^q) from md_poly(20,3,10), a polynomial of degree 0, 1, 1, 2, 2, 2, 3...
 * f holds the nc densities by nodes and is overwritten. Gauss elimination by columns; the pivots are the largest entries. No
 * refinement, as the order-4 work needs about 1e-6. Nonzero for a zero or nonfinite pivot. */
INLINE int quaternion_fit(const int nc, const double *sx, const double *md_poly, nodal4 *f, double *a)
{
    static const int terms[NS] = {1, 4, 4, 10, 10, 10, 20, 20, 20, 20}, lowest[NS] = {0, 1, 1, 4, 4, 4, 10, 10, 10, 10};
    nodal4 G[NS];
    v4 left[QV];
    int at[NS];
    double inverse[NS][4], y[4][NS];
    for (int v = 0; v < QV; ++v) {
        double p[3][4] = {{0}};
        const v4 on = _mm256_castsi256_pd(v == 2 ? _mm256_setr_epi64x(-1, -1, 0, 0) : _mm256_set1_epi64x(-1));
        for (int l = 0; l < (v == 2 ? 2 : 4); ++l) for (int c = 0; c < 3; ++c) p[c][l] = sx[3*(4*v + l) + c];
        const v4 x = LOAD(p[0]), Y = LOAD(p[1]), z = LOAD(p[2]), xx = x*x, xy = x*Y, xz = x*z, yy = Y*Y, yz = Y*z, zz = z*z;
        const v4 t[20] = {ALL(1), x, Y, z, xx, xy, xz, yy, yz, zz, xx*x, xx*Y, xx*z, xy*Y, xy*z, xz*z, yy*Y, yy*z, yz*z, zz*z};
        for (int k = 0; k < NS; ++k) {
            G[k][0][v] = ALL(0);
            for (int c = 0; c < 3; ++c) {
                const double *w = md_poly + 20*(c + 3*k);
                v4 g = ALL(0);
                for (int i = lowest[k]; i < terms[k]; ++i) g = MA(t[i], ALL(w[i]), g);
                G[k][1 + c][v] = _mm256_and_pd(on, g);
            }
        }
        left[v] = on;
    }
#define ENTRY(q, c, s) (((const double *)(q)[c])[s])
    for (int k = 0; k < NS; ++k) {
        double size[NS + 2], best = 0;
        v4 l[4][QV];
        for (int v = 0; v < QV; ++v) {
            v4 s = G[k][0][v]*G[k][0][v];
            UNROLL for (int c = 1; c < 4; ++c) s = MA(G[k][c][v], G[k][c][v], s);
            _mm256_storeu_pd(size + 4*v, _mm256_and_pd(left[v], s));
        }
        for (int s = 0; s < NS; ++s) if (size[s] > best) { best = size[s]; at[k] = s; }
        if (!(best > 1e-300) || !(best < INFINITY)) return k + 1;
        ((double *)left)[at[k]] = 0;
        for (int c = 0; c < 4; ++c) inverse[k][c] = (c ? -1 : 1)*ENTRY(G[k], c, at[k])/best;
        const v4 u0 = ALL(-inverse[k][0]), u1 = ALL(-inverse[k][1]), u2 = ALL(-inverse[k][2]), u3 = ALL(-inverse[k][3]);
        for (int v = 0; v < QV; ++v) {
            UNROLL for (int c = 0; c < 4; ++c) l[c][v] = ALL(0);
            minus_product(l[0] + v, l[1] + v, l[2] + v, l[3] + v, G[k][0][v], G[k][1][v], G[k][2][v], G[k][3][v], u0, u1, u2, u3);
            UNROLL for (int c = 0; c < 4; ++c) l[c][v] = _mm256_and_pd(left[v], l[c][v]);
        }
        for (int j = k + 1; j < NS + nc; ++j) {
            v4 (*q)[QV] = j < NS ? G[j] : f[j - NS];
            const v4 w0 = ALL(ENTRY(q, 0, at[k])), w1 = ALL(ENTRY(q, 1, at[k])), w2 = ALL(ENTRY(q, 2, at[k])), w3 = ALL(ENTRY(q, 3, at[k]));
            UNROLL for (int v = 0; v < QV; ++v) minus_product(q[0] + v, q[1] + v, q[2] + v, q[3] + v, l[0][v], l[1][v], l[2][v], l[3][v], w0, w1, w2, w3);
        }
    }
    /* a_k = p_k^-1 (f_k - sum over j > k of U_kj a_j), four components in a vector */
    for (int n = 0; n < nc; ++n) {
        v4 b[NS];
        for (int k = 0; k < NS; ++k) for (int c = 0; c < 4; ++c) y[c][k] = ENTRY(f[n], c, at[k]);
        for (int k = 0; k < NS; ++k) b[k] = _mm256_setr_pd(y[0][k], y[1][k], y[2][k], y[3][k]);
        for (int k = NS - 1; k >= 0; --k) {
            v4 x = ALL(0), s0, s1, s2, s3;
#define TURNED(x) \
            s0 = x; s1 = _mm256_xor_pd(_mm256_permute_pd(x, 5), _mm256_setr_pd(-0., 0, -0., 0)); \
            s2 = _mm256_xor_pd(_mm256_permute2f128_pd(x, x, 1), _mm256_setr_pd(-0., 0, 0, -0.)); \
            s3 = _mm256_xor_pd(_mm256_permute4x64_pd(x, 27), _mm256_setr_pd(-0., -0., 0, 0));
            TURNED(b[k])
            const double *p = inverse[k];
            x = MA(s3, ALL(p[3]), MA(s2, ALL(p[2]), MA(s1, ALL(p[1]), s0*p[0])));
            _mm256_storeu_pd(a + 4*(k + NS*n), x);
            TURNED(x)
            for (int i = 0; i < k; ++i) {
                const int r = at[i];
                b[i] = NMA(s3, ALL(ENTRY(G[k], 3, r)), NMA(s2, ALL(ENTRY(G[k], 2, r)), NMA(s1, ALL(ENTRY(G[k], 1, r)), NMA(s0, ALL(ENTRY(G[k], 0, r)), b[i]))));
            }
#undef TURNED
        }
    }
#undef ENTRY
    return 0;
}

/* The fit of a scalar density, those of the ten unit densities, and that of a vector density f(3,10). */
int qa4_lap3ddlp_build_fit(const double *sx, const double *md_poly, const double *sigma, double *a)
{
    need_tables();
    nodal4 f[1];
    memset(f, 0, sizeof f);
    memcpy(f[0][0], sigma, NS*sizeof *sigma);
    return quaternion_fit(1, sx, md_poly, f, a);
}
int qa4_lap3ddlp_build_fit_map(const double *sx, const double *md_poly, double *map)
{
    need_tables();
    nodal4 f[NS];
    memset(f, 0, sizeof f);
    for (int s = 0; s < NS; ++s) ((double *)f[s][0])[s] = 1;
    return quaternion_fit(NS, sx, md_poly, f, map);
}
int qa4_lap3dslpn_build_fit(const double *sx, const double *md_poly, int32_t nc, const double *v, double *a)
{
    if (nc != 1) return 1;
    need_tables();
    nodal4 f[1];
    memset(f, 0, sizeof f);
    for (int c = 0; c < 3; ++c) for (int s = 0; s < NS; ++s) ((double *)f[0][1 + c])[s] = v[3*s + c];
    return quaternion_fit(1, sx, md_poly, f, a);
}

/* out(c,k) = the sum over s of a(k,s) f(c,s), rows = 10 or 12. */
INLINE void nodal(const int rows, const double *a, const double f[3][NS], double (*out)[NB])
{
    for (int c = 0; c < 3; ++c) {
        double v[NB] = {0};
        for (int s = 0; s < NS; ++s) UNROLL for (int k = 0; k < rows; ++k) v[k] += a[k + rows*s]*f[c][s];
        memcpy(out[c], v, sizeof v);
    }
}
/* g(j,i,:) = component i of the surface gradient of f_j at the nodes, a d/du + b d/dv. */
static void surface_gradient(const double a[3][NS], const double b[3][NS], const double *du, const double *dv, const double f[3][NS], double g[3][3][NS])
{
    double fu[3][NB], fv[3][NB];
    nodal(NS, du, f, fu); nodal(NS, dv, f, fv);
    for (int j = 0; j < 3; ++j) for (int i = 0; i < 3; ++i) for (int s = 0; s < NS; ++s) g[j][i][s] = a[i][s]*fu[j][s] + b[i][s]*fv[j][s];
}

/* For the densities f(3,10,nc): the twelve functions c(3,0:3,25,nc), their terms e(3,0:3,12,nc) over R at the edge nodes and the
 * edge values v(5,12,nc), as qa4_sto3d_build_fit_r64 has them. Many densities share the fits to the 25 unit data. */
int qa4_sto3d_build_fit(int32_t ikernel, const double *sx, const double *snx, const double *rts, const double *rps,
                        const double *sxbd, const double *dsxbd, const double *du, const double *dv, const double *edge_p, int32_t nc,
                        const double *f, double *c, double *e, double *v)
{
    need_tables();
    const int velocity = ikernel == STO_SLP || ikernel == STO_DLP, twice = ikernel == STO_DLPN, nf = ikernel == STO_SLP ? 4 : 7;
    const double two = twice ? 2 : 1;
    double ne[3][NB], bend[NS], map[N][N];
    nodes4 nodes;
    patch4 patch;
    patch_at(sx, snx, rts, rps, &patch);
    const double (*x)[NS] = patch.x, (*n)[NS] = patch.n, (*a)[NS] = patch.a, (*b)[NS] = patch.b;
    if (!velocity) {
        double g[3][3][NS];
        nodal(NB, edge_p, n, ne);
        surface_gradient(a, b, du, dv, n, g);
        for (int s = 0; s < NS; ++s) bend[s] = g[0][0][s] + g[1][1][s] + g[2][2][s];
    }
    nodes_at(sxbd, dsxbd, &nodes);
    if (nc > 1) {
        double unit[N][N] = {{0}};
        for (int k = 0; k < N; ++k) unit[k][k] = 1;
        if (harmonic_fit(N, sx, snx, sxbd, unit[0], map[0])) return 1;
    }
    for (int k = 0; k < nc; ++k) {
        double fs[3][NS], fe[3][NB], h[3][NS], rhs[7][N] = {{0}}, phi[7][N], g[7][3][N], edge[7][3][NB];
        double *vk = v + 5*NB*k, *ck = c + 12*N*k, *ek = e + 12*NB*k;
        memset(vk, 0, 5*NB*sizeof *vk);
        for (int i = 0; i < 3; ++i) for (int s = 0; s < NS; ++s) fs[i][s] = f[3*(NS*k + s) + i];
        if (ikernel == STO_DLP || twice) {
            /* g_i = d_i f_j n_j - n_i div f */
            double d[3][3][NS];
            surface_gradient(a, b, du, dv, fs, d);
            for (int i = 0; i < 3; ++i)
                for (int s = 0; s < NS; ++s)
                    h[i][s] = d[0][i][s]*n[0][s] + d[1][i][s]*n[1][s] + d[2][i][s]*n[2][s] - n[i][s]*(d[0][0][s] + d[1][1][s] + d[2][2][s]);
            nodal(NB, edge_p, fs, fe);
            for (int i = 0; i < 3; ++i) for (int l = 0; l < NB; ++l) vk[5*l + i] = fe[i][l];
        }
        if (ikernel == STO_SLP) {
            for (int s = 0; s < NS; ++s) {
                for (int i = 0; i < 3; ++i) rhs[i][NS + s] = -fs[i][s];
                rhs[3][NS + s] = -(x[0][s]*fs[0][s] + x[1][s]*fs[1][s] + x[2][s]*fs[2][s]);
            }
        } else if (ikernel == STO_DLP) {
            for (int i = 0; i < 3; ++i) {
                for (int s = 0; s < NS; ++s) {
                    rhs[i][s] = fs[i][s];
                    rhs[3][s] += x[i][s]*fs[i][s];
                    rhs[3][NS + s] += n[i][s]*fs[i][s];
                    rhs[4 + i][NS + s] = -h[i][s];
                }
                for (int l = 0; l < 5; ++l) {
                    const int at = fit_node[l];
                    rhs[i][2*NS + l] = fe[i][at];
                    rhs[3][2*NS + l] += sxbd[3*at + i]*fe[i][at];
                }
            }
        } else {
            const double (*d)[NS] = twice ? (const double (*)[NS])h : (const double (*)[NS])fs;
            double de[3][NB], g[3][3][NS];
            nodal(NB, edge_p, d, de);
            surface_gradient(a, b, du, dv, d, g);
            for (int l = 0; l < NB; ++l) {
                const double *t = dsxbd + 3*l;
                double *o = vk + 5*l + (twice ? 3 : 0);
                o[0] = t[0]*(ne[1][l]*de[2][l] - ne[2][l]*de[1][l]) + t[1]*(ne[2][l]*de[0][l] - ne[0][l]*de[2][l])
                     + t[2]*(ne[0][l]*de[1][l] - ne[1][l]*de[0][l]);
                o[1] = ne[0][l]*de[0][l] + ne[1][l]*de[1][l] + ne[2][l]*de[2][l];
            }
            for (int s = 0; s < NS; ++s) {
                const double along = n[0][s]*d[0][s] + n[1][s]*d[1][s] + n[2][s]*d[2][s];
                const double slope = g[0][0][s] + g[1][1][s] + g[2][2][s] - bend[s]*along;
                rhs[0][s] = along;
                rhs[0][NS + s] = slope;
                for (int i = 0; i < 3; ++i) {
                    rhs[1 + i][s] = two*x[i][s]*along - (twice ? fs[i][s] : 0);
                    rhs[1 + i][NS + s] = two*x[i][s]*slope + d[i][s] - two*n[i][s]*along;
                    rhs[4 + i][s] = twice ? -fs[i][s] : 0;
                    rhs[4 + i][NS + s] = d[i][s];
                }
            }
            for (int l = 0; l < 5; ++l) {
                const int at = fit_node[l];
                const double along = vk[5*at + (twice ? 4 : 1)];
                rhs[0][2*NS + l] = along;
                for (int i = 0; i < 3; ++i) {
                    rhs[1 + i][2*NS + l] = two*sxbd[3*at + i]*along - (twice ? fe[i][at] : 0);
                    rhs[4 + i][2*NS + l] = twice ? -fe[i][at] : 0;
                }
            }
        }
        if (nc == 1) { if (harmonic_fit(nf, sx, snx, sxbd, rhs[0], phi[0])) return 1; }
        else for (int q = 0; q < nf; ++q) {
            v4 s[6];
            double last = 0;
            UNROLL for (int i = 0; i < 6; ++i) s[i] = ALL(0);
            for (int l = 0; l < N; ++l) {
                if (rhs[q][l] == 0) continue;
                UNROLL for (int i = 0; i < 6; ++i) s[i] = MA(ALL(rhs[q][l]), LOAD(map[l] + 4*i), s[i]);
                last += rhs[q][l]*map[l][N - 1];
            }
            UNROLL for (int i = 0; i < 6; ++i) _mm256_storeu_pd(phi[q] + 4*i, s[i]);
            phi[q][N - 1] = last;
        }
        for (int q = 0; q < nf; ++q) {
            double at[3][NB];
            harmonic_gradient(phi[q], g[q]);
            turned(dsxbd, &nodes, 3, g[q], at, edge[q]);
        }
        /* the functions of component i with weight q, from their gradients and from tau x grad at the nodes */
        for (int i = 0; i < 3; ++i) {
            const double *p = phi[ikernel == STO_SLP ? i : 4 + i];
            if (velocity) {
                for (int l = 0; l < N; ++l) ck[12*l + i] = p[l] + g[3][i][l];
                for (int l = 0; l < NB; ++l) ek[12*l + i] = edge[3][i][l];
                for (int q = 0; q < 3; ++q) {
                    for (int l = 0; l < N; ++l) ck[12*l + 3*(q + 1) + i] = -g[q][i][l];
                    for (int l = 0; l < NB; ++l) ek[12*l + 3*(q + 1) + i] = -edge[q][i][l];
                }
                if (ikernel == STO_SLP) continue;
                const int i1 = (i + 1)%3, i2 = (i + 2)%3;
                for (int l = 0; l < NB; ++l) ek[12*l + i] += fe[i1][l]*dsxbd[3*l + i2] - fe[i2][l]*dsxbd[3*l + i1];
            } else {
                for (int l = 0; l < N; ++l) ck[12*l + i] = g[0][i][l];
                for (int l = 0; l < NB; ++l) ek[12*l + i] = edge[0][i][l];
                for (int q = 0; q < 3; ++q) {
                    for (int l = 0; l < N; ++l) ck[12*l + 3*(q + 1) + i] = -g[1 + q][i][l] - g[4 + i][q][l];
                    for (int l = 0; l < NB; ++l) ek[12*l + 3*(q + 1) + i] = -edge[1 + q][i][l] - edge[4 + i][q][l];
                }
            }
        }
    }
    return 0;
}
