// The kernel sources, compiled when the kernels are created: the Command Line
// Tools carry no offline Metal compiler.
    .section __TEXT,__const
    .globl _qa16_metal_source
_qa16_metal_source:
    .incbin "quaternion_lu.metal"
    .incbin "quaternion_density_fit.metal"
    .incbin "quaternion_patch_precompute.metal"
    .incbin "quaternion_fused_edge.metal"
    .incbin "quaternion_backward_edge.metal"
    .byte 0
    .globl _qa16_metal_source_r32
_qa16_metal_source_r32:
    .incbin "quaternion_lu_r32.metal"
    .incbin "quaternion_density_fit_r32.metal"
    .incbin "quaternion_patch_precompute_r32.metal"
    .incbin "quaternion_fused_edge_r32.metal"
    .byte 0
