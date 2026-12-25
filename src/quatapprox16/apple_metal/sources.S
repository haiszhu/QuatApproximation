// The kernel sources, compiled when the kernels are created: the Command Line
// Tools carry no offline Metal compiler.
    .section __TEXT,__const
    .globl _qa16_metal_source
_qa16_metal_source:
    .incbin "fit_vr16.metal"
    .incbin "edges_vr16.metal"
    .byte 0
    .globl _qa16_metal_source_r32
_qa16_metal_source_r32:
    .incbin "fit_vr16_fp32.metal"
    .incbin "edges_vr16_fp32.metal"
    .byte 0
