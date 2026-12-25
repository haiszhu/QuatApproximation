/* Order 4's edge kernels, and the harmonic fit, which shares their tables: they decline, and the plain Fortran of
 * quatapprox.f90 runs. orders/vr4.f90 has their arguments. */
#define DECLINE(name) int name(void) { return 1; }
DECLINE(qa4_lap3d_build_fit)
DECLINE(qa4_slp_edge_integration)
DECLINE(qa4_dlpn_edge_integration)
DECLINE(qa4_dlpnn_edge_integration)
DECLINE(qa4_dlp_edge_integration)
DECLINE(qa4_slpn_edge_integration)
DECLINE(qa4_sto3d_edge_integration)
DECLINE(qa4_sto3d_edge_translate)
