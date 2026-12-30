// The sources of steps 4 and 7 at orders 8 and 4, and of the Stokes densities and the Helmholtz edge sums at 16, compiled on the device.
    .section __TEXT,__const
    .globl _qa8_metal_source
_qa8_metal_source:
    .incbin "patchgeom16/apple_metal/vr8_head.metal"
    .incbin "patchgeom16/apple_metal/vr8.metal"
    .incbin "layerpot16/apple_metal/layerpot_vr8.metal"
    .incbin "fit_vr8.metal"
    .incbin "rootfinder16/apple_metal/roots_vr8.metal"
    .incbin "ssqmoments16/apple_metal/ssq_vr8.metal"
    .incbin "edges_vr8.metal"
    .byte 0
    .globl _qa16_stokes_source
_qa16_stokes_source:
    .ascii "#define PAIRS\n"
    .incbin "linepot16/apple_metal/swap_vr16.metal"
    .incbin "stokes_vr16.metal"
    .byte 0
    .globl _qa16_edge_weights_source
_qa16_edge_weights_source:
    .incbin "linepot16/apple_metal/swap_vr16.metal"
    .incbin "edge_weights_vr16.metal"
    .byte 0
    .globl _qa4_metal_source
_qa4_metal_source:
    .ascii "#define ORDER 4\n"
    .incbin "patchgeom16/apple_metal/vr8_head.metal"
    .incbin "patchgeom16/apple_metal/vr4.metal"
    .incbin "patchgeom16/apple_metal/vr8.metal"
    .incbin "layerpot16/apple_metal/layerpot_vr8.metal"
    .incbin "fit_vr4.metal"
    .incbin "rootfinder16/apple_metal/roots_vr8.metal"
    .incbin "rootfinder16/apple_metal/roots_vr4.metal"
    .incbin "ssqmoments16/apple_metal/ssq_vr8.metal"
    .incbin "edges_vr8.metal"
    .incbin "edges_vr4.metal"
    .byte 0
