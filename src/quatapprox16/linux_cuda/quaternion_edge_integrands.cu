// Scalar Laplace DLP edge integrands. See contract_harmonic_field in
// quaternion_edge_integrands.f90 for the sparse gradient transform.
#include "qa16_cuda.h"
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>

namespace {
constexpr int modes = 135;      // Nonpositive orders of degrees 1 through 15.
constexpr int width = 256;      // 255 real harmonics and one zero.
constexpr int coefficients = 153;
constexpr int higher = coefficients - 3;
constexpr int lanes = 16, targets = 8;
constexpr int components = 4 * 2;  // Four complex quaternion components.
enum { ar, ai, br, bi, cr, ci, dr, di };

struct Mode {
    int source, column, p;
    double dz, up, down;
};

const std::array<Mode,modes>& transform()
{
    // One writer per output harmonic. Gather orders p, p-1 and p+1 of
    // degree n instead of scattering into degree n-1 from three threads.
    static const auto table = [] {
        std::array<Mode,modes> result{};
        int j = 0;
        for (int n = 2; n <= 16; ++n) {
            for (int p = 0; p < n; ++p) {
                const int source = n*(n+1)/2 + n-p;
                const int column = (n-1)*(n-1) - 1 + (p ? 2*p-1 : 0);
                const double up = p ? (p == 1 ? 1.0 : 0.5)*std::sqrt((n-p+1)*(n-p)) : 0.0;
                result[j++] = {source, column, p, std::sqrt((n-p)*(n+p)),
                               up, 0.5*std::sqrt((n+p+1)*(n+p))};
            }
        }
        return result;
    }();
    return table;
}

bool supported(int order) { return order == 16 || order == 24; }

template<class T>
cudaError_t pack(int order, const double *basis, T *harmonics)
{
    if (!supported(order) || !basis || !harmonics) return cudaErrorInvalidValue;
    const int rows = 3*order;
    // The global x component is the harmonic z derivative. Recover the
    // real and imaginary parts from the first two 150-column blocks.
    for (const Mode &m : transform()) {
        for (int i = 0; i < rows; ++i) {
            const int src = (m.source-3)*rows + i;
            const int dst = m.column*rows + i;
            harmonics[dst] = T(basis[src]/m.dz);
            if (m.p) harmonics[dst+rows] = T(basis[src+higher*rows]/m.dz);
        }
    }
    for (int i = 0; i < rows; ++i) harmonics[(width-1)*rows+i] = 0;
    return cudaSuccess;
}

struct FloatQuaternion {
    float value[components];
    __device__ float operator[](int i) const { return value[i]; }
};

// Adjacent modes are eight floats apart. Load a whole quaternion in two
// 128-bit loads per lane instead of gathering each component separately.
template<bool vectorized, class T>
__device__ __forceinline__ auto coefficient(const T *p)
{
    if constexpr (vectorized) {
        const auto v = reinterpret_cast<const float4 *>(p);
        const float4 a = __ldg(v), b = __ldg(v+1);
        return FloatQuaternion{{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}};
    } else {
        return p;
    }
}

template<bool vectorized, class T>
__device__ __forceinline__ void transform_mode(const T *at, const Mode &m, T (*b)[width])
{
    const int k = m.column;
    const T *src = at + components*m.source;
    const auto q = coefficient<vectorized>(src);
    const auto v = coefficient<vectorized>(m.p ? src + components : src); // p-1
    const auto w = coefficient<vectorized>(src - components);            // p+1
    const T z = T(m.dz), u = T(m.up), d = T(m.down);

    // Order zero is real. At p=1 the table already doubles its weight.
    const T va = m.p == 1 ? T(0) : v[ai], vb = m.p == 1 ? T(0) : v[bi];
    const T vc = m.p == 1 ? T(0) : v[ci], vd = m.p == 1 ? T(0) : v[di];
    b[0][k] =  z*q[ar] + u*(-v[dr]+vc) - d*(-w[dr]-w[ci]);
    b[1][k] =  z*q[dr] + u*( v[ar]-vb) - d*( w[ar]+w[bi]);
    b[2][k] = -z*q[cr] + u*( v[br]+va) - d*( w[br]-w[ai]);
    if (m.p) {
        b[0][k+1] =  z*q[ai] + u*(-vd-v[cr]) - d*(-w[di]+w[cr]);
        b[1][k+1] =  z*q[di] + u*( va+v[br]) - d*( w[ai]-w[br]);
        b[2][k+1] = -z*q[ci] + u*( vb-v[ar]) - d*( w[bi]+w[ar]);
    }
}

template<class T, int rows, bool vectorized>
__global__ void evaluate(const int *__restrict__ offsets, const Mode *__restrict__ table,
    const T *__restrict__ tx, const T *__restrict__ sxbd, const T *__restrict__ dsxbd,
    const T *__restrict__ harmonics, const T *__restrict__ at,
    T *__restrict__ g1, T *__restrict__ g3, T *__restrict__ gas)
{
    // A block owns one source patch. Each half warp owns one target.
    __shared__ T packed[targets][3][width];
    constexpr int per_lane = (rows+lanes-1)/lanes;
    const int lane = threadIdx.x % lanes, team = threadIdx.x / lanes;
    const size_t patch = blockIdx.x;
    const size_t end = offsets[patch+1];
    const T *h = harmonics + patch*rows*width;
    const T *pos = sxbd + patch*rows*3, *tangent = dsxbd + patch*rows*3;
    auto b = packed[team];
    for (size_t j = offsets[patch]+size_t(team); j < end; j += targets) {
        const T *q = at + j*components*coefficients;
        if constexpr (vectorized) {
            // Fetch the next pass while this half warp processes the current
            // target. Each lane requests a different 128-byte cache line.
            constexpr int step = 128 / sizeof(float);
            if (j + targets < end) {
                const T *next = q + targets*components*coefficients;
                #pragma unroll
                for (int l = lane*step; l < components*coefficients; l += lanes*step)
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(next + l));
            }
        }
        // Only this half warp touches its coefficients. Synchronize before
        // overwriting a previous target and again before consuming the tile.
        const unsigned mask = 0xffffu << ((team % 2)*lanes);
        __syncwarp(mask);
        for (int i = lane; i < modes; i += lanes) transform_mode<vectorized>(q,table[i],b);
        if (!lane) b[0][width-1] = b[1][width-1] = b[2][width-1] = 0;
        __syncwarp(mask);

        T fx[per_lane] = {}, fy[per_lane] = {}, fz[per_lane] = {};
        constexpr int field_unroll = vectorized ? 16 : 8;
        #pragma unroll field_unroll
        for (int k = 0; k < width; ++k) {
            const T bx = b[0][k], by = b[1][k], bz = b[2][k];
            #pragma unroll
            for (int i = 0; i < per_lane; ++i) {
                const int r = lane+i*lanes;
                if (r >= rows) continue;
                const T a = h[k*rows+r];
                fx[i] += a*bx;
                fy[i] += a*by;
                fz[i] += a*bz;
            }
        }

        // Degree one uses the two analytic gradients instead of the matrix.
        const T *v = q + components, *w = v + components;
        const T scale = T(0.7071067811865475244);
        const T lx =  scale*(v[ci]+v[dr]) + w[ar];
        const T ly = -scale*(v[ar]+v[bi]) + w[dr];
        const T lz =  scale*(v[ai]-v[br]) - w[cr];
        if (!lane) gas[j] = scale*(-v[cr]+v[di]) + w[br];
        #pragma unroll
        for (int i = 0; i < per_lane; ++i) {
            const int r = lane+i*lanes;
            if (r >= rows) continue;
            const T x = pos[3*r]-tx[3*j], y = pos[3*r+1]-tx[3*j+1], z = pos[3*r+2]-tx[3*j+2];
            const T ax = tangent[3*r], ay = tangent[3*r+1], az = tangent[3*r+2];
            const T xx = x*x, yy = y*y, zz = z*z, xy = x*y, xz = x*z, yz = y*z;
            const T inv = rsqrt(xx+yy+zz);
            const T gx = -(yy+zz)*ax + xy*ay + xz*az;
            const T gy = xy*ax - (xx+zz)*ay + yz*az;
            const T gz = xz*ax + yz*ay - (xx+yy)*az;
            g1[j*rows+r] = inv*(lx*ax+ly*ay+lz*az);
            g3[j*rows+r] = inv*inv*inv*(gx*fx[i]+gy*fy[i]+gz*fz[i]);
        }
    }
}
} // namespace

struct qa16_cuda_edge_plan {
    int patches, order, pairs;
    const int *offsets = nullptr;
    int *owned_offsets = nullptr;
    Mode *table = nullptr;
};

extern "C" cudaError_t qa16_cuda_edge_destroy(qa16_cuda_edge_plan *plan)
{
    if (!plan) return cudaSuccess;
    cudaError_t a = plan->owned_offsets ? cudaFree(plan->owned_offsets) : cudaSuccess;
    cudaError_t b = plan->table ? cudaFree(plan->table) : cudaSuccess;
    delete plan;
    return a == cudaSuccess ? b : a;
}

extern "C" cudaError_t qa16_cuda_edge_create(qa16_cuda_edge_plan **out, int patches,
                                             int order, const int *counts)
{
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (patches < 0 || !supported(order) || (patches && !counts)) return cudaErrorInvalidValue;
    const size_t length = size_t(patches)+1;
    std::unique_ptr<int[]> offsets(new (std::nothrow) int[length]);
    if (!offsets) return cudaErrorMemoryAllocation;
    offsets[0] = 0;
    for (int i = 0; i < patches; ++i) {
        if (counts[i] < 0 || counts[i] > INT_MAX-offsets[i]) return cudaErrorInvalidValue;
        offsets[i+1] = offsets[i]+counts[i];
    }
    auto plan = new (std::nothrow) qa16_cuda_edge_plan{patches,order,offsets[patches]};
    if (!plan) return cudaErrorMemoryAllocation;
    if (plan->pairs) {
        const size_t bytes = length*sizeof(int);
        cudaError_t err = cudaMalloc(&plan->owned_offsets,bytes);
        plan->offsets = plan->owned_offsets;
        if (err == cudaSuccess) err = cudaMalloc(&plan->table,modes*sizeof(Mode));
        if (err == cudaSuccess)
            err = cudaMemcpy(plan->owned_offsets,offsets.get(),bytes,cudaMemcpyHostToDevice);
        if (err == cudaSuccess)
            err = cudaMemcpy(plan->table,transform().data(),modes*sizeof(Mode),cudaMemcpyHostToDevice);
        if (err == cudaSuccess) err = cudaStreamSynchronize(nullptr);
        if (err != cudaSuccess) {
            qa16_cuda_edge_destroy(plan);
            return err;
        }
    }
    *out = plan;
    return cudaSuccess;
}

extern "C" cudaError_t qa16_cuda_edge_pack_r64(int order, const double *basis, double *h)
{
    return pack(order,basis,h);
}

extern "C" cudaError_t qa16_cuda_edge_pack_r32(int order, const double *basis, float *h)
{
    return pack(order,basis,h);
}

namespace {
template<bool vectorized = false, class T>
cudaError_t launch(const qa16_cuda_edge_plan *plan, const T *tx, const T *sx, const T *ds,
    const T *h, const T *at, T *g1, T *g3, T *gas, cudaStream_t stream)
{
    if (!plan) return cudaErrorInvalidValue;
    if (!plan->pairs) return cudaSuccess;
    if (!tx || !sx || !ds || !h || !at || !g1 || !g3 || !gas) return cudaErrorInvalidValue;
    if (plan->order == 16)
        evaluate<T,48,vectorized><<<plan->patches,targets*lanes,0,stream>>>(
            plan->offsets,plan->table,tx,sx,ds,h,at,g1,g3,gas);
    else
        evaluate<T,72,vectorized><<<plan->patches,targets*lanes,0,stream>>>(
            plan->offsets,plan->table,tx,sx,ds,h,at,g1,g3,gas);
    return cudaGetLastError();
}
} // namespace

extern "C" cudaError_t qa16_cuda_lap3ddlp_edge_r64(const qa16_cuda_edge_plan *plan,
    const double *tx, const double *sx, const double *ds, const double *h,
    const double *at, double *g1, double *g3, double *gas, cudaStream_t stream)
{
    return launch(plan,tx,sx,ds,h,at,g1,g3,gas,stream);
}

extern "C" cudaError_t qa16_cuda_lap3ddlp_edge_r32(const qa16_cuda_edge_plan *plan,
    const float *tx, const float *sx, const float *ds, const float *h,
    const float *at, float *g1, float *g3, float *gas, cudaStream_t stream)
{
    // Each quaternion has a 32-byte stride. An offset device view can
    // be valid for scalar FP32 loads without meeting float4 alignment.
    if (reinterpret_cast<std::uintptr_t>(at) % alignof(float4) == 0)
        return launch<true>(plan,tx,sx,ds,h,at,g1,g3,gas,stream);
    return launch(plan,tx,sx,ds,h,at,g1,g3,gas,stream);
}


// Shares the order-16 derivative table and component convention above.
#include "quaternion_fused_edge.cuh"
#include "quaternion_backward.cuh"
