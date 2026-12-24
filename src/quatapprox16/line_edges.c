/* Laplace edge integrals with the 1/|r|^3 term integrated by parts, on every CPU. */
#include "edge_panel.h"

extern void dgemm_(const char *, const char *, const int *, const int *, const int *, const double *,
                   const double *, const int *, const double *, const int *, const double *, double *, const int *);

static double first[ORDER+1][ORDER+1], second[ORDER+1][ORDER+1];
static pthread_once_t harmonic_tables_once = PTHREAD_ONCE_INIT;

/* harmonic_recurrence in local_expansion_translation.f90. */
static void make_harmonic_tables(void)
{
    for (int p = 0; p <= ORDER; ++p) {
        if (p > 0) first[p][p] = sqrt((2.0*p-1)/(2*p));
        if (p < ORDER) first[p+1][p] = sqrt(2*p+1);
        for (int n = p+2; n <= ORDER; ++n) {
            const double scale = sqrt((n-p)*(n+p));
            first[n][p] = (2*n-1)/scale;
            second[n][p] = sqrt((n+p-1)*(n-p-1))/scale;
        }
    }
}

/* Regular harmonics of -x for one batch, in rows n*n:n*n+2n for degree n with
 * the real parts first. The last target fills an incomplete batch. */
static void displacement_modes(int count, const double *tx, vec *modes, int top)
{
    pthread_once(&harmonic_tables_once,make_harmonic_tables);
    for (int v = 0; v < GROUPS; ++v) {
        vec x[3];
        for (int c = 0; c < 3; ++c)
            for (int j = 0; j < 4; ++j) x[c][j] = -tx[3*(4*v+j < count ? 4*v+j : count-1)+(c+1)%3];
        const vec r2 = (x[0]*x[0]+x[1]*x[1])+x[2]*x[2];
        vec diagonal_re = vec_set(1), diagonal_im = vec_set(0);
        for (int p = 0; p <= top; ++p) {
            if (p) {
                const vec a = -first[p][p]*x[0], b = -first[p][p]*x[1], re = diagonal_re;
                diagonal_re = a*re-b*diagonal_im;
                diagonal_im = a*diagonal_im+b*re;
            }
            vec re = diagonal_re, im = diagonal_im, last_re = vec_set(0), last_im = vec_set(0);
            for (int n = p; n <= top; ++n) {
                if (n > p) {
                    const vec a = first[n][p]*x[2], b = second[n][p]*r2;
                    const vec next_re = a*re-b*last_re, next_im = a*im-b*last_im;
                    last_re = re;
                    last_im = im;
                    re = next_re;
                    im = next_im;
                }
                modes[(n*n+p)*GROUPS+v] = re;
                if (p) modes[(n*n+n+p)*GROUPS+v] = im;
            }
        }
    }
}

/* DLP and SLP with the 1/|r|^3 term integrated by parts. For r = y-x, the
 * edge tangent t = dy/ds and b = r(r.t)-t(r.r), closed edges give
 *   int b.phi/|r|^3 ds = int r.(d phi/ds)/|r| ds.
 * The DLP field phi is the gradient of the fit. The SLP adds (r x t).F and
 * subtracts the vector value of its first fit from phi. In both cases
 * V = t x F + d phi/ds is divergence-free in x, so the whole numerator
 * R = t.c + r.V is one harmonic polynomial of degree at most 16 in x.
 * Build one row of R per edge node, then a single product serves all targets. */
enum { SOURCE_MODES = ORDER*ORDER, ALL_MODES = (ORDER+1)*(ORDER+1), HT = ALL_MODES-1 };

/* Tangential derivatives of the real harmonics of degrees 1:16. */
static void tangent_basis(int n, const double *edge, const double *t, double *out)
{
    const double s = sqrt(0.5);
    for (int i = 0; i < n; ++i) {
        out[i] = t[3*i];
        out[n+i] = -s*t[3*i+1];
        out[2*n+i] = s*t[3*i+2];
    }
    for (int l = 2; l <= ORDER; ++l)
        for (int k = 0; k <= 2*l; ++k) {
            const double *g = edge+(harmonic_index(l,l-(k+1)/2)-3+(k && k%2 == 0 ? 150 : 0))*n;
            for (int i = 0; i < n; ++i)
                out[(l*l-1+k)*n+i] = t[3*i]*g[i]+t[3*i+1]*g[300*n+i]+t[3*i+2]*g[600*n+i];
        }
}

/* Degree-one part of one trace of a fit for one displacement mode: a
 * constant vector and the scalar that multiplies the solid angle. */
static inline double constant_field(const double *re, const double *im, int trace, double out[3])
{
    const double s = sqrt(0.5);
    double a[4], b[4], r[4];
    for (int c = 0; c < 4; ++c) {
        const int i = (4+trace_index[trace][c])*MODE_TILE;
        a[c] = trace_sign[trace][c]*re[i];
        b[c] = trace_sign[trace][c]*im[i];
        r[c] = trace_sign[trace][c]*re[i+4*MODE_TILE];
    }
    out[0] = (b[2]*s+a[3]*s)+r[0];
    out[1] = (-a[0]*s-b[1]*s)+r[3];
    out[2] = (b[0]*s-a[1]*s)-r[2];
    return (-a[2]*s+b[3]*s)+r[1];
}

/* Fill one map per trace in tiles of four edge nodes, and one row for the
 * solid angle. traces = 1 is DLP, or SLP with d. traces = 3 returns the
 * i, j and k parts of the fit for SLPn, whose fields share four scalars. */
static int line_maps(edge_panel *panel, int n, const double *y, const double *t, const double *edge, const double *a,
                     const double *d, int traces, double *map, double *angle)
{
    static const int part[4][3] = {{0,1,2}, {3,2,1}, {2,3,0}, {1,0,3}};
    static const double sign[4][3] = {{1,1,1}, {1,-1,1}, {1,1,-1}, {-1,1,1}};
    const int slp = d != NULL, fields = traces == 1 ? 3 : 4, cols = fields*MODE_TILE;
    mode_block block[SOURCE_MODES];
    int used = 0;
    for (int u = 0, e = 0; u < SOURCE_MODES; u += MODE_TILE) {
        while ((e+1)*(e+1) <= u) ++e;
        const int len = 4*harmonic_index(ORDER-e+1,0)*MODE_TILE;
        for (int j = 0; j < MODE_TILE; ++j) block[u+j] = (mode_block){used+j,used+len+j,ORDER-e};
        used += 2*len;
    }
    /* Degree zero of the value fit has its own four rows. */
    const size_t size = (1+slp)*used+(H+HT)*n+2*(size_t)HT*cols+2*cols*n+3*traces*SOURCE_MODES*n+8*SOURCES;
    double *storage = malloc((size+7)*sizeof(double));
    if (!storage) return 1;
    double *weights = (double *)(((uintptr_t)storage+63) & ~(uintptr_t)63);
    double *value_weights = weights+used, *basis = weights+(1+slp)*used, *tangent = basis+H*n;
    double *coef = tangent+HT*n, *value_coef = coef+HT*cols, *phi = value_coef+HT*cols, *grad = phi+cols*n;
    double *field = grad+cols*n, *constant = field+3*traces*SOURCE_MODES*n;
    edge_panel p = {.rows = n, .slots = 1, .fields = fields, .basis = basis};
    edge_basis(&p,edge,n);
    tangent_basis(n,edge,t,tangent);
    memset(weights,0,(1+slp)*used*sizeof(double));
    memset(constant,0,8*SOURCES*sizeof(double));
    memset(map,0,(size_t)traces*ALL_MODES*n*sizeof(double));
    memset(angle,0,traces*ALL_MODES*sizeof(double));
    translation_weights(a,0,4,constant,constant+4*SOURCES,(double complex *)weights,block);
    if (slp) translation_weights(d,1,4,constant,constant+4*SOURCES,(double complex *)value_weights,block);

    const double one = 1, zero = 0;
    for (int u = 0; u < SOURCE_MODES; u += MODE_TILE) {
        const int top = block[u].top, k = top*top-1;
        const double *re = weights+block[u].re, *im = weights+block[u].im;
        const double *vre = value_weights+block[u].re, *vim = value_weights+block[u].im;
        /* phi has degrees 1:top-1 from the gradient and 1:top from the value. */
        int terms = k;
        if (k) edge_coefficients(&p,(const vec *)re,(const vec *)im,(vec *)coef,2,top,MODE_TILE/4,1);
        if (slp) {
            if (k) edge_coefficients(&p,(const vec *)vre,(const vec *)vim,(vec *)value_coef,2,top,MODE_TILE/4,1);
            terms = (top+1)*(top+1)-1;
            memset(coef+k*cols,0,(terms-k)*cols*sizeof(double));
            for (int l = 1; l <= top; ++l)
                for (int q = 0; q <= l; ++q) {
                    const int row = (4*harmonic_index(l,l-q)+1)*MODE_TILE;
                    double *c = coef+(l*l-1+(q ? 2*q-1 : 0))*cols;
                    for (int j = 0; j < cols; ++j) {
                        c[j] -= vre[row+j];
                        if (q) c[cols+j] -= vim[row+j];
                    }
                }
        }
        if (terms) dgemm_("N","T",&n,&cols,&terms,&one,tangent,&n,coef,&cols,&zero,phi,&n);
        else memset(phi,0,cols*n*sizeof(double));
        if (slp && k) dgemm_("N","T",&n,&cols,&k,&one,basis,&n,value_coef,&cols,&zero,grad,&n);
        else memset(grad,0,cols*n*sizeof(double));

        double c[3][3][MODE_TILE], f[3][MODE_TILE] = {{0}};
        for (int j = 0; j < MODE_TILE; ++j) {
            double v[3];
            for (int s = 0; s < traces; ++s) {
                angle[s*ALL_MODES+u+j] = constant_field(re+j,im+j,traces == 1 ? 0 : s+1,v);
                for (int x = 0; x < 3; ++x) c[s][x][j] = v[x];
            }
            if (!slp) continue;
            constant_field(vre+j,vim+j,0,v);
            for (int x = 0; x < 3; ++x) f[x][j] = v[x];
        }
        for (int i = 0; i < n; i += TILE_ROWS) {
            vec yi[3], ti[3];
            for (int x = 0; x < 3; ++x) {
                yi[x] = VEC4(y[3*i+x],y[3*i+3+x],y[3*i+6+x],y[3*i+9+x]);
                ti[x] = VEC4(t[3*i+x],t[3*i+3+x],t[3*i+6+x],t[3*i+9+x]);
            }
            if (traces > 1) {
                for (int s = 0; s < traces; ++s) {
                    vec *v = (vec *)(field+3*(s*n+i)*SOURCE_MODES)+u, *out = (vec *)(map+(s*n+i)*ALL_MODES)+u;
                    for (int j = 0; j < MODE_TILE; ++j) {
                        vec w[3];
                        for (int x = 0; x < 3; ++x) {
                            w[x] = sign[s+1][x]*vec_load(phi+(part[s+1][x]*MODE_TILE+j)*n+i);
                            v[x*SOURCE_MODES+j] = w[x];
                        }
                        out[j] = dot4(yi,w)+(ti[0]*c[s][0][j]+ti[1]*c[s][1][j]+ti[2]*c[s][2][j]);
                    }
                }
                continue;
            }
            vec *v = (vec *)(field+3*i*SOURCE_MODES)+u, *out = (vec *)(map+i*ALL_MODES)+u;
            for (int j = 0; j < MODE_TILE; ++j) {
                vec w[3], g[3];
                for (int x = 0; x < 3; ++x) {
                    w[x] = vec_load(phi+(x*MODE_TILE+j)*n+i);
                    g[x] = vec_load(grad+(x*MODE_TILE+j)*n+i)+f[x][j];
                }
                if (slp) {
                    w[0] += ti[1]*g[2]-ti[2]*g[1];
                    w[1] += ti[2]*g[0]-ti[0]*g[2];
                    w[2] += ti[0]*g[1]-ti[1]*g[0];
                }
                for (int x = 0; x < 3; ++x) v[x*SOURCE_MODES+j] = w[x];
                out[j] = dot4(yi,w)+(ti[0]*c[0][0][j]+ti[1]*c[0][1][j]+ti[2]*c[0][2][j]);
            }
        }
    }
    for (int i = 0; i < traces*n; i += TILE_ROWS) {
        const double *v = field+3*i*SOURCE_MODES;
        raise_degree(&p,TILE_ROWS,ORDER-1+slp,0,v,v+4*SOURCE_MODES,v+8*SOURCE_MODES,map+i*ALL_MODES);
    }
    if (panel) *panel = p;
    if (slp)
        for (int e = 1; e <= ORDER; ++e)
            for (int q = 1; q <= e; ++q) {
                const double *w = constant+4*(e*(e-1)/2+q-1);
                const int k = e*e+e+q;
                angle[k] += w[0];
                for (int i = 0; i < n; ++i)
                    map[(i & ~3)*ALL_MODES+4*k+(i & 3)] -= t[3*i]*w[1]+t[3*i+1]*w[2]+t[3*i+2]*w[3];
            }
    free(storage);
    return 0;
}

int qa16_lap_line_integrand(int64_t m, const double *tx, int64_t nbd, const double *sxbd, const double *dsxbd,
                            const double *edge, const double *a, double *g1, double *gas, const double *d)
{
    if (m <= 0) return 0;
    if (nbd <= 0 || nbd%TILE_ROWS || nbd > INT32_MAX/(30*H)) return 1;
    const int n = (int)nbd, top = ORDER-1+(d != NULL), modes = (top+1)*(top+1);
    double *storage = malloc(((size_t)(n+1)*ALL_MODES+(size_t)(ALL_MODES+n)*BATCH+7)*sizeof(double));
    if (!storage) return 1;
    double *map = (double *)(((uintptr_t)storage+63) & ~(uintptr_t)63), *angle = map+(size_t)n*ALL_MODES;
    vec *z = (vec *)(angle+ALL_MODES), *value = z+ALL_MODES*GROUPS;
    if (line_maps(NULL,n,sxbd,dsxbd,edge,a,d,1,map,angle)) {
        free(storage);
        return 1;
    }
    for (int64_t j = 0; j < m; j += BATCH) {
        const int count = m-j < BATCH ? (int)(m-j) : BATCH;
        displacement_modes(count,tx+3*j,z,top);
        for (int i = 0; i < n; i += TILE_ROWS)
            target_product(TILE_ROWS,modes,map+(size_t)i*ALL_MODES,TILE_ROWS,z,value+i*GROUPS,0);
        vec sum[2][GROUPS] = {{{0}}};
        for (int k = 0; k < modes; ++k)
            for (int v = 0; v < GROUPS; ++v)
                sum[k & 1][v] = vec_fma(vec_set(angle[k]),z[k*GROUPS+v],sum[k & 1][v]);
        for (int v = 0; 4*v < count; ++v) {
            const int live = count-4*v;
            const int64_t first = j+4*v;
            vec x[3];
            for (int c = 0; c < 3; ++c) x[c] = load_targets(tx+3*first+c,3,live);
            store_targets(gas+first,1,live,sum[0][v]+sum[1][v]);
            for (int i = 0; i < n; i += 4) {
                vec q[4];
                for (int k = 0; k < 4; ++k) {
                    vec r[3];
                    for (int c = 0; c < 3; ++c) r[c] = sxbd[3*(i+k)+c]-x[c];
                    q[k] = value[(i+k)*GROUPS+v]/vec_sqrt(dot4(r,r));
                }
                vec column[4];
                vec_transpose(q[0],q[1],q[2],q[3],column);
                for (int k = 0; k < 4 && k < live; ++k) vec_store(g1+(first+k)*n+i,column[k]);
            }
        }
    }
    free(storage);
    return 0;
}

/* d/dx of sum_k u_k z_k, whose modes are regular harmonics of -x, for n
 * independent columns. This is the transpose of the raise_degree stencil
 * up to its degree weights. The results hold degrees 0:top-1. */
static inline __attribute__((always_inline))
void lower_degree(const edge_panel *p, int n, int top, const double *restrict u, double *restrict out)
{
    const int size = SOURCE_MODES*n;
    double *gx = out, *gy = out+size, *gz = out+2*size;
    for (int c = 0; c < 3; ++c) memset(out+c*size,0,(size_t)top*top*n*sizeof(double));
    for (int l = 1; l <= top; ++l) {
        const int d = l-1;
        for (int q = 0; q <= l; ++q) {
            const int k = (ORDER-1)*q+l-2;
            const double dz = l == 1 ? 1 : p->dz[k], up = (q ? 1 : 2)*(l == 1 ? 0 : p->up[k]);
            const double down = l == 1 ? sqrt(0.5) : p->down[k];
            for (int im = 0; im <= (q != 0); ++im) {
                const double *in = u+(l*l+q+im*l)*n;
                /* y keeps the real or imaginary part and z exchanges them. */
                const double sz = im ? 1 : -1;
                if (q < l) {
                    double *x = gx+(d*d+q+im*d)*n;
                    for (int i = 0; i < n; ++i) x[i] -= dz*in[i];
                }
                if (q+1 < l) {
                    double *y = gy+(d*d+q+1+im*d)*n, *z = gz+(d*d+q+1+(1-im)*d)*n;
                    for (int i = 0; i < n; ++i) y[i] -= up*in[i];
                    for (int i = 0; i < n; ++i) z[i] += sz*up*in[i];
                }
                if (q > 1) {
                    double *y = gy+(d*d+q-1+im*d)*n, *z = gz+(d*d+q-1+(1-im)*d)*n;
                    for (int i = 0; i < n; ++i) y[i] += down*in[i];
                    for (int i = 0; i < n; ++i) z[i] += sz*down*in[i];
                } else if (q == 1) {
                    double *g = (im ? gz : gy)+d*d*n;
                    for (int i = 0; i < n; ++i) g[i] += down*in[i];
                }
            }
        }
    }
}

/* Put the target index innermost, padding the last group with its first target. */
static void load_columns(int rows, int count, int64_t stride, const double *in, vec *out)
{
    for (int v = 0; v < GROUPS; ++v) {
        const int live = 4*v < count ? count-4*v : 1;
        const double *p = in+(4*v < count ? 4*v : 0)*stride;
        const int64_t s1 = live > 1 ? stride : 0, s2 = live > 2 ? 2*stride : 0, s3 = live > 3 ? 3*stride : 0;
        int i = 0;
        for (; i+3 < rows; i += 4) {
            vec column[4];
            vec_transpose(vec_load(p+i),vec_load(p+s1+i),vec_load(p+s2+i),vec_load(p+s3+i),column);
            for (int k = 0; k < 4; ++k) out[(i+k)*GROUPS+v] = column[k];
        }
        for (; i < rows; ++i) out[i*GROUPS+v] = VEC4(p[i],p[s1+i],p[s2+i],p[s3+i]);
    }
}

/* Sum of x.y over the rows, for each target. */
static inline void add_dots(int rows, const vec *restrict x, const vec *restrict y, vec sum[GROUPS])
{
    vec s[4][GROUPS] = {{{0}}};
    int k = 0;
    for (; k+3 < rows; k += 4)
        for (int r = 0; r < 4; ++r)
            for (int v = 0; v < GROUPS; ++v)
                s[r][v] = vec_fma(x[(k+r)*GROUPS+v],y[(k+r)*GROUPS+v],s[r][v]);
    for (; k < rows; ++k)
        for (int v = 0; v < GROUPS; ++v)
            s[0][v] = vec_fma(x[k*GROUPS+v],y[k*GROUPS+v],s[0][v]);
    for (int v = 0; v < GROUPS; ++v) sum[v] += (s[0][v]+s[1][v])+(s[2][v]+s[3][v]);
}

/* SLPn in the local frame, before the factor 1/(4 pi). The i, j and k parts
 * of the fit are three scalar DLPs that share the 1/|r| weights w1. */
int qa16_slpn_line(int64_t m, const double *tx, int64_t nbd, const double *sxbd, const double *dsxbd,
                   const double *edge, const double *a, const double *w1, const double *omega, double *grad)
{
    if (m <= 0) return 0;
    if (nbd <= 0 || nbd%TILE_ROWS || nbd > INT32_MAX/(30*H)) return 1;
    const int n = (int)nbd;
    double *storage = malloc((3*(size_t)(n+1)*ALL_MODES+(size_t)(SOURCE_MODES+2*n)*BATCH+7)*sizeof(double));
    if (!storage) return 1;
    double *map = (double *)(((uintptr_t)storage+63) & ~(uintptr_t)63), *angle = map+3*(size_t)n*ALL_MODES;
    vec *z = (vec *)(angle+3*ALL_MODES), *value = z+SOURCE_MODES*GROUPS, *w = value+n*GROUPS;
    if (line_maps(NULL,n,sxbd,dsxbd,edge,a,NULL,3,map,angle)) {
        free(storage);
        return 1;
    }
    for (int64_t j = 0; j < m; j += BATCH) {
        const int count = m-j < BATCH ? (int)(m-j) : BATCH;
        displacement_modes(count,tx+3*j,z,ORDER-1);
        load_columns(n,count,nbd,w1+j*nbd,w);
        for (int v = 0; 4*v < count; ++v) {
            const int live = count-4*v;
            vec x[3];
            for (int c = 0; c < 3; ++c) x[c] = load_targets(tx+3*(j+4*v)+c,3,live);
            for (int i = 0; i < n; ++i) {
                vec r[3];
                for (int c = 0; c < 3; ++c) r[c] = sxbd[3*i+c]-x[c];
                w[i*GROUPS+v] /= vec_sqrt(dot4(r,r));
            }
        }
        for (int s = 0; s < 3; ++s) {
            for (int i = 0; i < n; i += TILE_ROWS)
                target_product(TILE_ROWS,SOURCE_MODES,map+(size_t)(s*n+i)*ALL_MODES,TILE_ROWS,z,value+i*GROUPS,0);
            vec sum[GROUPS] = {{0}}, gas[2][GROUPS] = {{{0}}};
            add_dots(n,value,w,sum);
            for (int k = 0; k < SOURCE_MODES; ++k)
                for (int v = 0; v < GROUPS; ++v)
                    gas[k & 1][v] = vec_fma(vec_set(angle[s*ALL_MODES+k]),z[k*GROUPS+v],gas[k & 1][v]);
            for (int v = 0; 4*v < count; ++v)
                store_targets(grad+3*(j+4*v)+s,3,count-4*v,
                              sum[v]+(gas[0][v]+gas[1][v])*load_targets(omega+j+4*v,1,count-4*v));
        }
    }
    free(storage);
    return 0;
}

/* First or second derivatives of the scalar DLP u = int R/|r| ds + g Omega in
 * the local frame, before the factor -1/(4 pi). R and g are harmonic
 * polynomials in x, so their derivatives are exact and only 1/|r| gains
 * powers. Column 0 of w weights R by 1/|r|, columns 1:3 by its gradient and
 * columns 4:9 by its Hessian in xx, xy, xz, yy, yz, zz order. For P = grad,
 *   u_c  = sum_i (w0 P_c R + w_c R) + P_c g Omega + g Omega_c,
 *   u_cl = z.(P_l(q_c+P_c q_0/2) + P_c(q_l+P_l q_0/2)) + sum_i w_cl R + g Omega_cl,
 * where q_c = M^T w_c + g Omega_c are the modes of the edge sum. */
int qa16_dlp_line_derivatives(int64_t m, const double *tx, int64_t nbd, const double *sxbd, const double *dsxbd,
                              const double *edge, const double *a, int32_t order, const double *w,
                              const double *omega, const double *gradomega, const double *hessomega, double *out)
{
    enum { ROW = SOURCE_MODES*GROUPS };
    if (m <= 0) return 0;
    if (nbd <= 0 || nbd%TILE_ROWS || nbd > INT32_MAX/(30*H) || order < 1 || order > 2) return 1;
    const int n = (int)nbd, cols = order == 1 ? 4 : 10, sets = order == 1 ? 1 : 4, low = SOURCE_MODES-2*ORDER+1;
    double *storage = malloc(((size_t)(n+1)*ALL_MODES+(size_t)n*SOURCE_MODES
                              +(size_t)(SOURCE_MODES*(1+sets+3+(order == 2 ? 9 : 0))+(1+cols)*n)*BATCH+7)*sizeof(double));
    if (!storage) return 1;
    double *map = (double *)(((uintptr_t)storage+63) & ~(uintptr_t)63), *angle = map+(size_t)n*ALL_MODES;
    double *back = angle+ALL_MODES;
    vec *z = (vec *)(back+(size_t)n*SOURCE_MODES), *q = z+ROW, *p = q+sets*ROW, *t = p+3*ROW;
    vec *value = t+(order == 2 ? 9 : 0)*ROW, *weight = value+n*GROUPS;
    edge_panel panel;
    if (line_maps(&panel,n,sxbd,dsxbd,edge,a,NULL,1,map,angle)) {
        free(storage);
        return 1;
    }
    /* Four modes per tile for the products from the edge to the modes. */
    for (int k = 0; k < SOURCE_MODES; k += TILE_ROWS)
        for (int i = 0; i < n; ++i)
            for (int r = 0; r < TILE_ROWS; ++r)
                back[k*n+i*TILE_ROWS+r] = map[(i & ~3)*ALL_MODES+4*(k+r)+(i & 3)];

    for (int64_t j = 0; j < m; j += BATCH) {
        const int count = m-j < BATCH ? (int)(m-j) : BATCH;
        displacement_modes(count,tx+3*j,z,ORDER-1);
        load_columns(cols*n,count,(int64_t)cols*n,w+j*cols*n,weight);
        vec angular[4][GROUPS], gas[GROUPS] = {{0}};
        load_columns(1,count,1,omega+j,angular[0]);
        load_columns(3,count,3,gradomega+3*j,angular[1]);
        for (int i = 0; i < n; i += TILE_ROWS)
            target_product(TILE_ROWS,SOURCE_MODES,map+(size_t)i*ALL_MODES,TILE_ROWS,z,value+i*GROUPS,0);
        for (int s = 0; s < sets; ++s)
            for (int k = 0; k < SOURCE_MODES; k += TILE_ROWS) {
                vec *x = q+s*ROW+k*GROUPS;
                target_product(TILE_ROWS,n,back+(size_t)k*n,TILE_ROWS,weight+s*n*GROUPS,x,0);
                for (int r = 0; r < TILE_ROWS; ++r)
                    for (int v = 0; v < GROUPS; ++v)
                        x[r*GROUPS+v] = vec_fma(vec_set(angle[k+r]),angular[s][v],x[r*GROUPS+v]);
            }
        for (int k = 0; k < SOURCE_MODES; ++k)
            for (int v = 0; v < GROUPS; ++v)
                gas[v] = vec_fma(vec_set(angle[k]),z[k*GROUPS+v],gas[v]);
        lower_degree(&panel,BATCH,ORDER-1,(double *)q,(double *)p);
        if (order == 1) {
            for (int c = 0; c < 3; ++c) {
                vec sum[GROUPS];
                for (int v = 0; v < GROUPS; ++v) sum[v] = gas[v]*angular[1+c][v];
                add_dots(low,p+c*ROW,z,sum);
                add_dots(n,value,weight+(1+c)*n*GROUPS,sum);
                for (int v = 0; 4*v < count; ++v) store_targets(out+3*(j+4*v)+c,3,count-4*v,sum[v]);
            }
            continue;
        }
        for (int c = 0; c < 3; ++c) {
            vec *x = q+(1+c)*ROW;
            for (int k = 0; k < low*GROUPS; ++k) x[k] += 0.5*p[c*ROW+k];
            lower_degree(&panel,BATCH,ORDER-1,(double *)x,(double *)(t+3*c*ROW));
        }
        vec second[6][GROUPS];
        load_columns(6,count,6,hessomega+6*j,second[0]);
        for (int c = 0, k = 0; c < 3; ++c)
            for (int l = c; l < 3; ++l, ++k) {
                vec sum[GROUPS];
                for (int v = 0; v < GROUPS; ++v) sum[v] = gas[v]*second[k][v];
                add_dots(low,t+(3*c+l)*ROW,z,sum);
                add_dots(low,t+(3*l+c)*ROW,z,sum);
                add_dots(n,value,weight+(4+k)*n*GROUPS,sum);
                for (int v = 0; 4*v < count; ++v) store_targets(out+6*(j+4*v)+k,6,count-4*v,sum[v]);
            }
    }
    free(storage);
    return 0;
}
