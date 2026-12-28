// The launch of steps 4 and 7 at order 16. The kernels are in fit_vr16.metal and edges_vr16.metal, the densities of the
// Stokes fits in stokes_vr16.metal, and the Helmholtz edge sums in edge_weights_vr16.metal.
#import "patchgeom16/apple_metal/launch.h"
#import "launch.h"
#include "patchgeom16/apple_metal/pack.h"

extern const char qa16_stokes_source[], qa16_edge_weights_source[];
// linepot16's part of step 7, for the DLPn: levels gets swap, cubic and jacobian.
int linepot16_gpu_project_swaps_r64(const rrq16_metal_tables *t, int patches, const void *group, const void *frame,
                                    const void *levels, const void *z, const void *w1, const void *w3);

static qa16_metal_kernels *kernels(id<MTLDevice> device)
{
    static qa16_metal_kernels *qa;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ if (qa16_metal_create(&qa, device)) qa = NULL; });
    return qa;
}

// A call of quatapprox16, launched by itself.
#define LAUNCH(call)                                          \
    ({                                                        \
        id<MTLCommandBuffer> commands = pg_gpu_commands(@"fit16"); \
        const int info_ = commands ? (call) : 1;              \
        [commands commit];                                    \
        info_ ? -7 : 0;                                       \
    })

// rows of width floats, row i from src(first + i pitch) to dst(first + i pitch).
static int copy2d(id<MTLBuffer> dst, unsigned dst_first, unsigned dst_pitch, id<MTLBuffer> src, unsigned src_first,
                  unsigned src_pitch, unsigned width, unsigned rows)
{
    const unsigned copy[] = {width*rows, width, src_first, src_pitch, dst_first, dst_pitch};
    id<MTLComputeCommandEncoder> pass = pg_gpu_start(qa16_stokes_source, @"memcpy2d", 0);
    if (!pass) return -4;
    BIND(pass, src, dst);
    [pass setBytes:copy length:sizeof copy atIndex:2];
    [pass dispatchThreadgroups:MTLSizeMake((width*rows + 255)/256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    pg_gpu_end(pass);
    return 0;
}

// The Stokes fits of the density f(3,136,P), after encode_stokes of rrq's rrq16_metal.m. fit gets a0, a1 and a2, one for each
// component, and combined, four that step 7 weights by the target. The double layer and the tractions also take the surface
// gradients of f, of the DLPn's g and of the normal, and their values on the edges, ef, eg and en, for step 8.
static int fit_stokes(int ikernel, int P, const qa16_metal_kernels *qa, NSMutableDictionary<NSString *, id<MTLBuffer>> *a,
                      NSMutableDictionary<NSString *, id<MTLBuffer>> *c, id<MTLBuffer> f, id<MTLBuffer> q, id<MTLBuffer> lu,
                      id<MTLBuffer> pivots, id<MTLBuffer> fm)
{
    const bool S = ikernel == 11, D = ikernel == 10, Sn = ikernel == 12, Dn = ikernel == 13;
    const int nodes = NV16*P, op = S ? 1 : D ? 2 : Sn ? 4 : 8;
    const unsigned size = 8*nodes, edges = 5*NG16;
    id<MTLBuffer> bad = c[@"info"], frame = a[@"frame"], sx = a[@"sx"], snx = a[@"normal"], one = pg_gpu_new(size),
                  mu = pg_gpu_new(2.*nodes), g = Dn ? pg_gpu_new(6.*nodes) : nil, v[4], b[3], grad[3][3];
    __block int info = 0;
    c[@"combined"] = pg_gpu_new(4.*size);
    for (int i = 0; i < 4; ++i) v[i] = pg_gpu_new(6.*nodes);
    for (int i = 0; i < 3; ++i) {
        c[KEY("a", i)] = pg_gpu_new((S ? 2. : 1.)*size);
        b[i] = pg_gpu_new(size);
    }
    if (S || Sn) {
        for (int i = 0; i < 3 && !info; ++i) {
            info = STOKES16(qa16_stokes_source, @"component", 0, nodes, i, 0, 2, NULL, f, mu);
            if (S) {
                info = info || LAUNCH(qa16_metal_lap3dslp_fit_r64(qa, P, q, mu, lu, pivots, bad, snx, frame, fm, c[KEY("a", i)], commands));
                info = info || copy2d(c[@"combined"], i*size, 8*NV16, c[KEY("a", i)], 8*NV16, 16*NV16, 8*NV16, P);
            } else
                info = info || LAUNCH(qa16_metal_lap3dslpn_fit_r64(qa, P, q, mu, lu, pivots, bad, snx, frame, c[KEY("a", i)], commands));
        }
    }
    if (S) {
        // The other projections read 256 columns: the first 255 of the SLP's and one of zeros.
        const unsigned column = 6*NG16;
        a[@"h"] = pg_gpu_new(256.*column*P);
        info = info || copy2d(a[@"h"], 0, 256*column, a[@"harmonics"], 0, 288*column, 255*column, P);
        info = info || STOKES16(qa16_stokes_source, @"centered_density", 0, nodes, 0, 0, 3, NULL, sx, f, mu);
        info = info || LAUNCH(qa16_metal_lap3dslpn_fit_r64(qa, P, q, mu, lu, pivots, bad, snx, frame, one, commands));
        return info || copy2d(c[@"combined"], 3*size, size, one, 0, size, size, 1) ? -7 : 0;
    }
    // The first five panels of each edge.
    a[@"boundary"] = pg_gpu_new(18.*edges*P);
    a[@"tangent"] = pg_gpu_new(18.*edges*P);
    a[@"boundary low"] = pg_gpu_new(9.*edges*P);
    info = info || copy2d(a[@"boundary"], 0, 6*edges, a[@"sxbd"], 0, 6*NQ16, 6*edges, 3*P);
    info = info || copy2d(a[@"tangent"], 0, 6*edges, a[@"dsxbd"], 0, 6*NQ16, 6*edges, 3*P);
    info = info || copy2d(a[@"boundary low"], 0, 3*edges, a[@"sxbd low"], 0, 3*NQ16, 3*edges, 3*P);
    // The traces of a vector: of one vector fit for the normal and Sn's density, else of a fit of each component.
    enum { of_n, of_f, of_g };
    for (int k = D ? of_f : of_n; k <= (Dn ? of_g : of_f); ++k) {
        id<MTLBuffer> of = k == of_n ? snx : k == of_f ? f : g;
        const bool vector = k == of_n || Sn;
        if (k == of_g) {
            info = info || STOKES16(qa16_stokes_source, @"dlpn_density", 0, nodes, 0, 0, 9, NULL, frame, snx, grad[of_f][0], grad[of_f][1],
                                    grad[of_f][2], g, v[0], v[1], v[2]);
            for (int i = 0; i < 3; ++i)
                info = info || LAUNCH(qa16_metal_vector_fit_r64(qa, P, q, v[i], lu, pivots, bad, c[KEY("a", i)], commands));
        }
        if (vector) {
            info = info || STOKES16(qa16_stokes_source, @"rotate_density", 0, nodes, 0, 0, 3, NULL, frame, of, v[0]);
            info = info || LAUNCH(qa16_metal_vector_fit_r64(qa, P, q, v[0], lu, pivots, bad, one, commands));
            info = info || STOKES16(qa16_stokes_source, @"traction_coefficients", 0, nodes, 0, 0, 5, NULL, frame, one, b[0], b[1], b[2]);
        }
        for (int i = 0; i < 3; ++i) {
            id<MTLBuffer> fit = D ? c[KEY("a", i)] : b[i], values = pg_gpu_new(6.*edges*P);
            grad[k][i] = pg_gpu_new(6.*nodes);
            if (k == of_n) a[KEY("en", i)] = values;
            else c[k == of_f ? KEY("ef", i) : KEY("eg", i)] = values;
            if (!vector) {
                info = info || STOKES16(qa16_stokes_source, @"component", 0, nodes, i, 0, 2, NULL, of, mu);
                info = info || LAUNCH(qa16_metal_lap3ddlp_fit_r64(qa, P, q, mu, lu, pivots, bad, fit, commands));
            }
            info = info || LAUNCH(qa16_metal_fit_trace_r64(qa, P, NG16, frame, sx, snx, a[@"boundary"], fit, grad[k][i], values, commands));
        }
        if (k == of_n)
            info = info || STOKES16(qa16_stokes_source, @"normalize_trace", 0, 3*edges*P, 0, 0, 3, NULL, a[@"en0"], a[@"en1"], a[@"en2"]);
    }
    // The Maue density: four vector fits.
    id<MTLBuffer> __strong *df = grad[Dn ? of_g : of_f], *dn = grad[D ? of_f : of_n];
    info = info || STOKES16(qa16_stokes_source, @"surface_rhs", 0, nodes, op, 0, 14, NULL, frame, sx, snx, Dn ? g : f, df[0], df[1], df[2],
                            dn[0], dn[1], dn[2], v[0], v[1], v[2], v[3], nil, grad[of_f][0], grad[of_f][1], grad[of_f][2]);
    for (int i = 0; i < 4; ++i) {
        info = info || LAUNCH(qa16_metal_vector_fit_r64(qa, P, q, v[i], lu, pivots, bad, one, commands));
        info = info || copy2d(c[@"combined"], i*size, size, one, 0, size, size, 1);
    }
    return info ? -7 : 0;
}

// Step 4: the frame, the quaternion system with its LU, and the fit of the density f. frame gets what steps 7 and 8 take of the
// patch, and fit the coefficients a0(4,136,P), or (4,136,2,P) for the SLP, or fit_stokes'. Helmholtz only gets
// the LU: its fits are of the 136 modes, which the backward projection of step 7 makes.
int qa16_gpu_build_fit_r64(int ikernel, int patches, void *frame, const void *f, void *fit)
{
    const bool slp = ikernel == 3 || ikernel == 7 || ikernel == 11;
    if (ikernel == 5) return -3;                                 // no launch yet: Laplace DLPnn
    @autoreleasepool {
        id<MTLCommandBuffer> commands = pg_gpu_commands(@"fit16");
        qa16_metal_kernels *qa = commands ? kernels(commands.device) : NULL;
        if (!qa) return -4;
        const double P = patches, square = 2.*NV16*NV16;
        NSMutableDictionary<NSString *, id<MTLBuffer>> *a = pg_gpu_parts(frame), *c = pg_gpu_parts(fit);
        id<MTLBuffer> q = pg_gpu_new(4*square*P), lu = pg_gpu_new(4*square*P), pivots = pg_gpu_new(NV16*P),
                      fm = slp ? pg_gpu_new(square*P) : nil, sx = a[@"sx"], sw = a[@"sw"], sigma = ARRAY(f);
        a[@"frame"] = pg_gpu_new(26*P);
        a[@"local edge"] = pg_gpu_new(18*NG16*P);
        a[@"local deriv"] = pg_gpu_new(18*NG16*P);
        a[@"harmonics"] = pg_gpu_new(6.*NG16*(slp ? 288 : 256)*P);
        a[@"info"] = pg_gpu_new(P);
        c[@"info"] = pg_gpu_new(P);
        if (ikernel < 5) c[@"a0"] = pg_gpu_new((slp ? 16. : 8.)*NV16*P);
        int info = slp ? qa16_metal_lap3dslp_precompute_r64(qa, patches, NG16, sx, sw, a[@"vertices"], a[@"edge"], a[@"deriv"],
                                                            a[@"frame"], q, lu, fm, a[@"local edge"], a[@"local deriv"],
                                                            a[@"harmonics"], a[@"info"], commands)
                       : qa16_metal_lap3ddlp_precompute_r64(qa, patches, NG16, sx, sw, a[@"vertices"], a[@"edge"], a[@"deriv"],
                                                            a[@"frame"], q, lu, a[@"local edge"], a[@"local deriv"],
                                                            a[@"harmonics"], a[@"info"], commands);
        info = info || qa16_metal_quaternion_factor(qa, patches, lu, pivots, c[@"info"], commands);
        if (ikernel > 5) {
            c[@"lu"] = lu;
            c[@"pivots"] = pivots;
            c[@"fm"] = fm;
            [commands commit];
            return info ? -7 : ikernel < 10 ? 0 : fit_stokes(ikernel, patches, qa, a, c, sigma, q, lu, pivots, fm);
        }
        if (slp)
            info = info || qa16_metal_lap3dslp_fit_r64(qa, patches, q, sigma, lu, pivots, c[@"info"], a[@"normal"], a[@"frame"], fm,
                                                       c[@"a0"], commands);
        else if (ikernel == 2)
            info = info || qa16_metal_lap3dslpn_fit_r64(qa, patches, q, sigma, lu, pivots, c[@"info"], a[@"normal"], a[@"frame"],
                                                        c[@"a0"], commands);
        else
            info = info || qa16_metal_lap3ddlp_fit_r64(qa, patches, q, sigma, lu, pivots, c[@"info"], c[@"a0"], commands);
        [commands commit];
        return info ? -7 : 0;
    }
}

// The Helmholtz side of step 7, after create_rows of rrq's rrq16_metal.m: for each target near a patch the 136 entries of the
// Laplace rows, a window of patches at a time. uc gets laplace<w>(2,136,parts,targets) for window w, whose patches start at
// windows(w), parts 1, the SLPn's 3 or the DLPn's 4.
static int helmholtz_rows(int ikernel, int P, const qa16_metal_kernels *qa, const rrq16_metal_tables *t,
                          NSMutableDictionary<NSString *, id<MTLBuffer>> *a, NSMutableDictionary<NSString *, id<MTLBuffer>> *b,
                          NSMutableDictionary<NSString *, id<MTLBuffer>> *u, id<MTLBuffer> tx)
{
    enum { most_targets = 16384, most_patches = 256 };
    static NSString *const kernel[4] = {@"edge_weights16_dlp", @"edge_weights16_slp", @"edge_weights16_dlp", @"edge_weights16_dlpn"};
    const int layer = ikernel - 6, sets = layer == QA16_BACKWARD_DLPN ? 4 : layer == QA16_BACKWARD_SLP ? 2 : 1,
              parts = layer == QA16_BACKWARD_DLPN ? 4 : layer == QA16_BACKWARD_SLPN ? 3 : 1, *offsets = b[@"offsets"].contents;
    int windows = 0, chunk = 0, most = 0, info = 0;
    id<MTLBuffer> starts = [tx.device newBufferWithLength:(P + 1)*sizeof(int) options:MTLResourceStorageModeShared];
    int *start = starts.contents;
    for (int first = 0, last; first < P; first = last) {
        for (last = first + 1; last < P && last - first < most_patches && offsets[last + 1] - offsets[first] <= most_targets; ++last) {}
        start[windows++] = first;
        start[windows] = last;
        if (last - first > chunk) chunk = last - first;
        if (offsets[last] - offsets[first] > most) most = offsets[last] - offsets[first];
    }
    u[@"windows"] = starts;
    struct constants constants;
    memset(&constants, 0, sizeof constants);
    pack_constants(t->gl, t->wgl, NG16, &constants);
    id<MTLBuffer> weights = pg_gpu_new(18.*NG16*sets*most), linear = pg_gpu_new(8.*sets*most);
    qa16_metal_backward_plan *plan = NULL;
    if (qa16_metal_backward_create(qa, &plan, layer, P, NG16, b[@"near counts"].contents, chunk, most, t->koorn_v, t->koorn_u))
        return -7;
    for (int w = 0; w < windows && !info; ++w) {
        const int first = start[w], count = start[w + 1] - first, call[] = {first, offsets[first], 0};
        const double targets = offsets[first + count] - offsets[first];
        if (!targets) continue;
        id<MTLBuffer> laplace = u[KEY("laplace", w)] = pg_gpu_new(2.*NV16*parts*targets);
        id<MTLComputeCommandEncoder> pass = pg_gpu_start(qa16_edge_weights_source, kernel[layer], 0);
        if (!pass) return -4;
        BIND(pass, b[@"offsets"], b[@"near self"], u[@"w1"], u[@"w3"], u[@"w5"], u[@"omega"], u[@"roots"], u[@"levels"],
             a[@"local deriv"], a[@"frame"], a[@"root line"], a[@"root sx"], a[@"root sx low"], a[@"coeff"], a[@"coeff low"],
             b[@"near tx"], b[@"near low"], a[@"deriv"], a[@"deriv low"], u[@"swap"], u[@"cubic"], u[@"jacobian"], weights, linear);
        [pass setBytes:&constants length:sizeof constants atIndex:24];
        [pass setBytes:call length:sizeof call atIndex:25];
        [pass dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        pg_gpu_end(pass);
        info = LAUNCH(qa16_metal_backward_rows_r64(plan, first, count, tx, a[@"harmonics"], weights, linear, u[@"lu"], u[@"pivots"],
                                                   a[@"normal"], a[@"frame"], u[@"fm"], laplace, commands));
    }
    qa16_metal_backward_destroy(plan);
    return info;
}

// Step 7: the edge integrands of the density, for step 8 to sum with step 5's weights. uc gets g10, g30 and gas0, and f00 for the
// singularity swap, or the DLPn's field, dot and linear terms, or the SLPn's fields in g10 and linear terms in gas0. A Stokes sum
// has the DLP's, SLP's or SLPn's of its components 0 to 2, and the SLPn's of the combined fits, 3. Helmholtz has helmholtz_rows'.
int qa16_gpu_translate_edge_integrand_r64(int ikernel, int patches, const void *group, const void *frame, const void *fit,
                                          const void *levels, const void *omega, void *uc, const void *tnx, const void *roots,
                                          const void *w1, const void *w3, const rrq16_metal_tables *t)
{
    if (ikernel == 5) return -3;
    @autoreleasepool {
        const bool swap = ikernel == 4 || ikernel == 9;
        const int refused = swap ? linepot16_gpu_project_swaps_r64(t, patches, group, frame, levels, roots, w1, w3) : 0;
        if (refused) return refused;
        id<MTLCommandBuffer> commands = pg_gpu_commands(@"edges16");
        qa16_metal_kernels *qa = commands ? kernels(commands.device) : NULL;
        if (!qa) return -4;
        NSMutableDictionary<NSString *, id<MTLBuffer>> *a = pg_gpu_parts(frame), *b = pg_gpu_parts(group), *u = pg_gpu_parts(uc),
            *c = pg_gpu_parts(fit), *l = pg_gpu_parts(levels);
        const double near = ((const int *)b[@"offsets"].contents)[patches], rows = 3*NG16;
        // The Laplace kernel of a component, and how many there are. A Stokes sum has the combined SLPn too.
        const int stokes = ikernel > 9, layer = stokes ? (const int[]){1, 3, 2, 2}[ikernel - 10] : ikernel, components = stokes ? 3 : 1;
        const bool slpn = layer == 2, dlpn = layer == 4;
        id<MTLBuffer> tx = pg_gpu_new(6*near), edge = a[@"local edge"], deriv = a[@"local deriv"], h = a[@"harmonics"],
                      factors = stokes ? pg_gpu_new(8*near) : nil;
        // What step 8 sums them with.
        [u addEntriesFromDictionary:c];
        [u addEntriesFromDictionary:l];
        u[@"w1"] = pg_gpu_parts(w1)[@"w"];
        u[@"w3"] = pg_gpu_parts(w3)[@"w"];
        u[@"roots"] = pg_gpu_parts(roots)[@"roots"];
        u[@"omega"] = pg_gpu_parts(omega)[@"omega"];
        u[@"tnx"] = ARRAY(tnx);
        u[@"info fit"] = c[@"info"];
        u[@"info swap"] = l[@"info"];
        u[@"info angle"] = pg_gpu_parts(omega)[@"info"];
        if (ikernel > 5 && ikernel < 10) {
            const int bad = qa16_metal_local_targets_r64(qa, patches, b[@"offsets"], a[@"frame"], b[@"near tx"], tx, commands);
            [commands commit];
            return bad ? -7 : near ? helmholtz_rows(ikernel, patches, qa, t, a, b, u, tx) : 0;
        }
        const int *counts = b[@"near counts"].contents;
        qa16_metal_fused_plan *plan = NULL, *vector = NULL;
        int info = (slpn ? qa16_metal_slpn_fused_create : layer == 3 ? qa16_metal_slp_fused_create : qa16_metal_fused_create)(
                       qa, &plan, patches, NG16, counts) ||
                   qa16_metal_local_targets_r64(qa, patches, b[@"offsets"], a[@"frame"], b[@"near tx"], tx, commands) ||
                   (dlpn && qa16_metal_fused_bind_cubic(plan, l[@"swap"], l[@"cubic"]));
        for (int i = 0; i < components && !info; ++i) {
            id<MTLBuffer> fit = c[KEY("a", i)], g1 = pg_gpu_new(2*rows*near*(dlpn ? 3 : slpn ? 4 : 1)),
                          gas = pg_gpu_new(2*near*(dlpn ? 16 : slpn ? 4 : 1)), g3 = slpn ? nil : pg_gpu_new(2*rows*near*(dlpn ? 3 : 1)),
                          f0 = slpn || dlpn ? nil : pg_gpu_new(6*rows*near);
            if (layer == 1) info = qa16_metal_lap3ddlp_fused_r64(plan, tx, edge, deriv, h, fit, g1, g3, gas, f0, commands);
            if (layer == 2) info = qa16_metal_lap3dslpn_fused_r64(plan, tx, h, fit, g1, gas, commands);
            if (layer == 3) info = qa16_metal_lap3dslp_fused_r64(plan, tx, edge, deriv, h, fit, g1, g3, gas, f0, commands);
            if (layer == 4) info = qa16_metal_lap3ddlpn_fused_r64(plan, tx, edge, deriv, h, fit, g1, g3, gas, commands);
            u[KEY("g1", i)] = g1;
            u[KEY("g3", i)] = g3;
            u[KEY("gas", i)] = gas;
            u[KEY("f0", i)] = f0;
        }
        if (stokes && !info) {
            static const int op[] = {2, 1, 4, 8};
            u[@"g13"] = pg_gpu_new(8*rows*near);
            u[@"gas3"] = pg_gpu_new(8*near);
            info = STOKES16(qa16_stokes_source, @"combination", 0, (int)near, op[ikernel - 10], 0, 4, NULL, b[@"near tx"], ARRAY(tnx),
                            b[@"near"], factors) ||
                   (!slpn && qa16_metal_slpn_fused_create(qa, &vector, patches, NG16, counts)) ||
                   qa16_metal_combine_fused_r64(slpn ? plan : vector, tx, layer == 3 ? a[@"h"] : h, c[@"combined"], factors, u[@"g13"],
                                                u[@"gas3"], commands);
        }
        qa16_metal_fused_destroy(plan);
        qa16_metal_fused_destroy(vector);
        [commands commit];
        return info ? -7 : 0;
    }
}
