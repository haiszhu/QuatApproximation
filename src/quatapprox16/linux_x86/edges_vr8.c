/* The vector C that serves every platform, with AVX2 products and fused multiply-adds. */
#pragma GCC target("avx2,fma")
#define PRODUCTS "../linux_x86/products_vr8.h"
#include "../portable/edges_vr8.c"
