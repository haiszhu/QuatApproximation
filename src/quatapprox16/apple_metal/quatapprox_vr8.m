// The launch of steps 4 and 7 at orders 8 and 4. The kernels are in fit_vr8.metal and edges_vr8.metal, and in the files with a 4.
#import "patchgeom16/apple_metal/launch.h"

extern const char qa8_metal_source[], qa4_metal_source[];
int qa16_gpu_build_fit_r64(int ikernel, int patches, void *frame, const void *f, void *fit);
int qa16_gpu_translate_edge_integrand_r64(int ikernel, int patches, const void *group, const void *frame, const void *fit,
                                          const void *levels, const void *omega, void *uc, const void *tnx, const void *roots,
                                          const void *w1, const void *w3, const rrq16_metal_tables *t);

// 0, -3 where there is no code yet, or -4 without a GPU. patch is rrq_frame_r64's, and sigma the density to fit, which for
// Helmholtz are the 36 modes, at order 4 the ten nodes, without an array. fit(ngpu,P) is what step 7 takes, FIT of the .metal files.
int qa8_gpu_build_fit_r64(const int *ikernel, const int *nv, const int *patches, const void *patch, const void *sigma, void *fit,
                          const rrq8_metal_tables *tables)
{
    if (*nv == NV16) return qa16_gpu_build_fit_r64(*ikernel, *patches, (void *)patch, sigma, fit);
    const int layer = pg8_metal_layer(*ikernel), equation = layer/4;
    const NSUInteger P = *patches, top = layer%4 == RRQ8_SLP ? 8 : 7;
    static const int nc[4] = {88, 105, 264, 315};                  // NC of the Laplace layers
    static const double none[2];
    if (!tables || layer < 0) return -3;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> pass = nil;
        id<MTLBuffer> values = nil, modes = ARRAY(fit), t;
        const struct call call = {0};
        if (*nv == NV4) {
            pass = pg_gpu_start(qa4_metal_source, @"fit4", layer);
            if (!pass) return -4;
            t = [pass.device newBufferWithLength:sizeof(struct tables) options:MTLResourceStorageModeShared];
            pg8_metal_tables(tables, layer, 1, none, 1, t.contents);
            BIND(pass, ARRAY(patch), ARRAY(sigma), t, ARRAY(fit));
            [pass dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            pg_gpu_end(pass);
            return 0;
        }
        if (equation != STOKES) {
            pass = pg_gpu_start(qa8_metal_source, @"edge_tables", layer);
            if (!pass) return -4;
            values = [pass.device newBufferWithLength:8*(top + 1)*(top + 1)*NE*P options:MTLResourceStorageModePrivate];
            BIND(pass, ARRAY(patch), values, ARRAY(fit));
            [pass setBytes:&call length:sizeof call atIndex:3];
            [pass dispatchThreads:MTLSizeMake(NE, P, 1) threadsPerThreadgroup:MTLSizeMake(NE, 1, 1)];
            pg_gpu_end(pass);
        }
        // The fits of the 36 modes, by one quaternion LU.
        pass = pg_gpu_start(qa8_metal_source, @"fit", layer);
        if (!pass) return -4;
        t = [pass.device newBufferWithLength:sizeof(struct tables) options:MTLResourceStorageModeShared];
        pg8_metal_tables(tables, layer, 1, none, 1, t.contents);
        if (equation != HELMHOLTZ)
            modes = [pass.device newBufferWithLength:(equation == STOKES ? 16*NV : 4*nc[layer%4])*NV*P
                                             options:MTLResourceStorageModePrivate];
        BIND(pass, ARRAY(patch), values, t);
        [pass setBytes:&call length:sizeof call atIndex:3];
        [pass setBuffer:modes offset:0 atIndex:4];
        [pass setThreadgroupMemoryLength:16*NV*NV atIndex:0];
        [pass setThreadgroupMemoryLength:layer%4 == RRQ8_SLP && equation != STOKES ? 4*NV*NV : 16 atIndex:1];
        [pass setThreadgroupMemoryLength:4*NV atIndex:2];
        [pass dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(2*NV, 1, 1)];
        pg_gpu_end(pass);
        if (equation == HELMHOLTZ) return 0;
        // The density through them.
        pass = pg_gpu_start(qa8_metal_source, @"fit_density8", layer);
        if (!pass) return -4;
        if (equation == LAPLACE) {
            BIND(pass, modes, ARRAY(sigma), t, ARRAY(fit));
            [pass dispatchThreads:MTLSizeMake(nc[layer%4], P, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            BIND(pass, ARRAY(patch), modes, ARRAY(sigma), t, ARRAY(fit));
            [pass setThreadgroupMemoryLength:16*(layer == RRQ8_STO_SLP ? 3*(81 + NE) + 36*NE
                                                                       : 3*(64 + NE) + 4*NE + 7*(NV + 64)) atIndex:0];
            [pass dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        pg_gpu_end(pass);
    }
    return 0;
}

// Step 7. w1, line and roots are step 5's, angle step 6's. values has the results of the density in the patch's frame, (K,m), and
// for Helmholtz those of the modes, (36,K,m), at order 4 of the nodes, (10,K,m).
int qa8_gpu_translate_edge_integrand_r64(const int *ikernel, const int *nv, const int *patches, const int64_t *m,
                                         const void *start, const void *tx, const void *group, const void *patch, const void *fit,
                                         const void *levels, const void *angle, void *values, const void *tnx,
                                         const rrq8_metal_tables *tables, const void *roots, const void *w1, const void *line)
{
    if (*nv == NV16)
        return qa16_gpu_translate_edge_integrand_r64(*ikernel, *patches, group, patch, fit, levels, angle, values, tnx,
                                                     roots, w1, line, (const void *)tables);
    return pg8_gpu_targets(*nv == NV4 ? qa4_metal_source : qa8_metal_source,
                           *nv == NV4 ? @"translate_edge_integrand4" : @"translate_edge_integrand8", *ikernel, tables, *nv, 1,
                           NULL, 1, *m, patch, tx, start, group, 8,
                           (const void *[]){fit, w1, line, angle, roots, tnx, values, levels});
}
