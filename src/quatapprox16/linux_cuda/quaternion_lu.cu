// FP32/FP64 partial-pivoting LU of Q^H. One block owns one 136-node RRQ patch.
#include "qa16_cuda.h"
#include <cub/block/block_reduce.cuh>
#include <type_traits>
#include <cstdint>

namespace {
constexpr int n = 136, width = 8;
static_assert(n % width == 0);

template<class T>
struct alignas(16) Q {
    T x,y,z,w;  // real, i, j, k
};

// Keep the FP64 Fortran component planes. FP32 uses packed row-major
// quaternions so that a warp loads four components in one instruction.
template<class T>
constexpr bool row_major = std::is_same_v<T,float>;

template<class T>
__device__ Q<T> load(const T *a, int i, int j)
{
    if constexpr (row_major<T>) {
        float4 v = reinterpret_cast<const float4 *>(a)[i*n+j];
        return {v.x,v.y,v.z,v.w};
    } else {
        a += j*n+i;
        return {a[0], a[n*n], a[2*n*n], a[3*n*n]};
    }
}

template<class T>
__device__ void store(T *a, int i, int j, Q<T> q)
{
    if constexpr (row_major<T>) {
        reinterpret_cast<float4 *>(a)[i*n+j] = {q.x,q.y,q.z,q.w};
    } else {
        a += j*n+i;
        a[0] = q.x;
        a[n*n] = q.y;
        a[2*n*n] = q.z;
        a[3*n*n] = q.w;
    }
}

template<class T>
__device__ Q<T> product(Q<T> a, Q<T> b)
{
    return {a.x*b.x - a.y*b.y - a.z*b.z - a.w*b.w,
            a.x*b.y + a.y*b.x + a.z*b.w - a.w*b.z,
            a.x*b.z - a.y*b.w + a.z*b.x + a.w*b.y,
            a.x*b.w + a.y*b.z - a.z*b.y + a.w*b.x};
}

template<class T>
__device__ Q<T> subtract_product(Q<T> c, Q<T> a, Q<T> b)
{
    return {c.x - a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w,
            c.y - a.x*b.y - a.y*b.x - a.z*b.w + a.w*b.z,
            c.z - a.x*b.z + a.y*b.w - a.z*b.x - a.w*b.y,
            c.w - a.x*b.w - a.y*b.z + a.z*b.y - a.w*b.x};
}

template<class T>
__device__ T max_abs(Q<T> a)
{
    return fmax(fmax(fabs(a.x),fabs(a.y)),fmax(fabs(a.z),fabs(a.w)));
}

template<class T>
__device__ Q<T> scaled(Q<T> a, T s)
{
    return {a.x*s, a.y*s, a.z*s, a.w*s};
}

template<class T>
__device__ T norm2(Q<T> a)
{
    return a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w;
}

// Multiply the entire column by a common power of two. Clamping the
// reciprocal exponent keeps the scale normal even at the finite extremes.
// For nonzero columns the scaled maximum is in [2^-22,4) or [2^-51,4).
__device__ float column_scale(float largest)
{
    const int exponent = __float_as_int(largest) >> 23;
    return largest == 0 ? 0 : __int_as_float(max(1,254-exponent) << 23);
}

__device__ double column_scale(double largest)
{
    const int exponent = __double2hiint(largest) >> 20;
    return largest == 0 ? 0 : __hiloint2double(max(1,2046-exponent) << 20,0);
}

template<class T>
struct Pivot {
    T score;
    int row;
};

struct MaxMagnitude {
    template<class T>
    __device__ T operator()(T a, T b) const
    {
        return b > a ? b : a;
    }
};

template<class T>
struct FirstMax {
    __device__ Pivot<T> operator()(Pivot<T> a, Pivot<T> b) const
    {
        return b.score > a.score || (b.score == a.score && b.row < a.row) ? b : a;
    }
};

template<class T, int threads>
__device__ bool factor_panel(int first, Q<T> panel[][n], int *swaps, int *pivots, int *info)
{
    const int t = threadIdx.x;
    using Max = cub::BlockReduce<T,threads>;
    using ArgMax = cub::BlockReduce<Pivot<T>,threads>;
    __shared__ typename Max::TempStorage max_storage;
    __shared__ typename ArgMax::TempStorage pivot_storage;
    __shared__ Q<T> inverse;
    __shared__ T scale;
    for (int h = 0; h < width; ++h) {
        const int k = first + h;
        // A common column scale preserves the modulus ordering at extreme
        // magnitudes. Inactive threads still participate in both reductions.
        T local = 0;
        for (int i = k+t; i < n; i += threads)
            local = fmax(local,max_abs(panel[h][i]));
        const T largest = Max(max_storage).Reduce(local,MaxMagnitude{});
        if (t == 0) scale = column_scale(largest);
        __syncthreads();
        if (scale == 0) {
            if (t == 0) *info = k+1;
            for (int i = k+t; i < n; i += threads) pivots[i] = 0;
            return false;
        }

        Pivot<T> best = {-1,n};
        for (int i = k+t; i < n; i += threads)
            best = FirstMax<T>{}(best,{norm2(scaled(panel[h][i],scale)),i});
        best = ArgMax(pivot_storage).Reduce(best,FirstMax<T>{});
        if (t == 0) {
            swaps[h] = best.row;
            pivots[k] = best.row+1;
            const Q<T> p = scaled(panel[h][best.row],scale);
            inverse = scaled({p.x,-p.y,-p.z,-p.w},T(1)/best.score);
        }
        __syncthreads();
        if (t < width) {
            const int p = swaps[h];
            Q<T> tmp = panel[t][k];
            panel[t][k] = panel[t][p];
            panel[t][p] = tmp;
        }
        __syncthreads();
        for (int i = k+1+t; i < n; i += threads) {
            // Quaternion right division: the inverse multiplies on the right.
            Q<T> l = product(scaled(panel[h][i],scale),inverse);
            panel[h][i] = l;
            for (int j = h+1; j < width; ++j)
                panel[j][i] = subtract_product(panel[j][i],l,panel[j][k]);
        }
        __syncthreads();
    }
    return true;
}

// Once only 104 rows remain, two live panels fit alongside U12. The upper
// buffer starts at panel_offset + first >= n. The lower ends before n.
constexpr int overlap_start = 32;
constexpr int panel_offset = n-overlap_start;
constexpr int panel_stride = n+panel_offset;

// A22 -= L21 * U12. Each thread reuses one column of U12 across output rows.
// During look-ahead, skip the columns already updated in the new panel.
template<int tile, int col_lanes, class T, int pitch>
__device__ __forceinline__ void update(T *lu, Q<T> (*panel)[pitch], Q<T> (*top)[n],
                                       int offset, int first_row, int first_col,
                                       int row_id, int col_id, int rows)
{
    #pragma unroll 1
    for (int j = first_col+col_id; j < n; j += col_lanes) {
        Q<T> upper[width];
        #pragma unroll
        for (int h = 0; h < width; ++h)
            upper[h] = row_major<T> ? top[h][j] : load(lu,first_row-width+h,j);
        #pragma unroll tile
        for (int i = first_row+row_id; i < n; i += rows) {
            Q<T> c = load(lu,i,j);
            #pragma unroll
            for (int h = 0; h < width; ++h)
                c = subtract_product(c,panel[h][offset+i],upper[h]);
            store(lu,i,j,c);
        }
    }
}

#if __CUDA_ARCH__ >= 800
// One thread owns a panel row in registers until it becomes the pivot.
// Only the logical row index changes when the pivot displaces another row.
// Barrier 1 joins just the panel warps. Other warps may still be updating
// the previous trailing matrix when the panel detects a singular column.
__device__ __forceinline__ void register_panel(int first, int active,
                                              Q<float> panel[][panel_stride], int offset,
                                              int *src, int *dst, int *pivots, int *info,
                                              float &scale)
{
    constexpr unsigned mask = 0xffffffffu;
    constexpr int warps = (n+31)/32;
    const int t = threadIdx.x, lane = t%32;
    __shared__ unsigned maxima[warps], scores[warps];
    __shared__ int rows[warps];
    __shared__ Q<float> inverse;
    int row = first+t;
    Q<float> r[width];
    #pragma unroll
    for (int j = 0; j < width; ++j)
        r[j] = row < n ? panel[j][offset+row] : Q<float>{};

    #pragma unroll
    for (int h = 0; h < width; ++h) {
        const int k = first+h;
        // For finite nonnegative floats, unsigned bit order is value order.
        // Reduce within each warp, then reduce the active warp winners.
        {
            unsigned v = row < n ? __float_as_uint(max_abs(r[h])) : 0;
            v = __reduce_max_sync(mask,v);
            if (lane == 0) maxima[t/32] = v;
        }
        __barrier_sync_count(1,active*32);
        float s;
        {
            const unsigned peak = __reduce_max_sync(mask,lane < active ? maxima[lane] : 0u);
            s = column_scale(__uint_as_float(peak));
            const unsigned v = row < n ? __float_as_uint(norm2(scaled(r[h],s))) : 0;
            const unsigned best = __reduce_max_sync(mask,v);
            const int idx = __reduce_min_sync(mask,v == best ? row : n);
            if (lane == 0) {
                scores[t/32] = best;
                rows[t/32] = idx;
            }
        }
        __barrier_sync_count(1,active*32);
        {
            const unsigned v = lane < active ? scores[lane] : 0u;
            const unsigned best = __reduce_max_sync(mask,v);
            const int p = __reduce_min_sync(mask,lane < active && v == best ? rows[lane] : n);
            if (row == p && row < n) {
                scale = s;
                src[h] = first+t;
                pivots[k] = p+1;
                const Q<float> val = scaled(r[h],s);
                const float reciprocal = best ? 1.f/__uint_as_float(best) : 0.f;
                inverse = scaled({val.x,-val.y,-val.z,-val.w},reciprocal);
                #pragma unroll
                for (int j = 0; j < width; ++j) panel[j][offset+k] = r[j];
                row = n;
            } else if (row == k) {
                row = p;
            }
        }
        __barrier_sync_count(1,active*32);
        if (scale == 0) {
            if (t == 0) *info = k+1;
            if (k+t < n) pivots[k+t] = 0;
            return;
        }
        if (row < n) {
            Q<float> l = product(scaled(r[h],scale),inverse);
            r[h] = l;
            #pragma unroll
            for (int j = h+1; j < width; ++j)
                r[j] = subtract_product(r[j],l,panel[j][offset+k]);
        }
    }
    if (row < n) {
        #pragma unroll
        for (int j = 0; j < width; ++j) panel[j][offset+row] = r[j];
    }
    // A selected row has already supplied src. Only destinations below
    // this panel are needed to scatter displaced rows in the other columns.
    if (t < width) dst[t] = row < n ? row : first;
}

template<int threads>
__device__ __forceinline__ bool advance_panel(int first, float *lu, Q<float> top[][n],
                                             Q<float> panel[][panel_stride], int &offset,
                                             int *src, int *dst, int *pivots, int *info)
{
    static_assert(threads % 32 == 0 && threads > ((n+31)/32)*32);
    const int t = threadIdx.x, col = t%width;
    const int previous = offset;
    __shared__ float scale;
    if (first >= overlap_start) {
        // Update just the incoming columns, directly into the other buffer.
        offset = panel_offset-previous;
        #pragma unroll 1
        for (int i = first+t/width; i < n; i += threads/width) {
            Q<float> c = load(lu,i,first+col);
            #pragma unroll
            for (int h = 0; h < width; ++h)
                c = subtract_product(c,panel[h][previous+i],top[h][first+col]);
            panel[col][offset+i] = c;
        }
    } else {
        #pragma unroll 1
        for (int i = first+t/width; i < n; i += threads/width)
            panel[col][i] = load(lu,i,first+col);
    }
    __syncthreads();

    const int active = (n-first+31)/32;
    if (t < 32*active) {
        register_panel(first,active,panel,offset,src,dst,pivots,info,scale);
    } else if (first == 0) {
        // While the first panel is being factored, the otherwise idle
        // warps prefetch two 128-byte lines per lane for the first update.
        constexpr int step = 128/sizeof(float);
        constexpr int idle = threads-32*((n+31)/32);
        static_assert(2*idle*step <= 4*n*n);
        #pragma unroll 1
        for (int line = t-(threads-idle); line < 2*idle; line += idle)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(lu+step*line));
    } else if (first >= overlap_start) {
        update<4,32>(lu,panel,top,previous,first,first+width,
                     t/32-active,t%32,threads/32-active);
    }
    // All columns must be updated before applying the new permutations.
    __syncthreads();
    return scale != 0;
}
#endif

template<class T, int threads, int row_lanes>
__global__ void __launch_bounds__(threads,2) factor(T *lu, int *pivots, int *info)
{
    static_assert(threads % row_lanes == 0 && 32 % row_lanes == 0);
    const int t = threadIdx.x;
    // After an upload, the most recently written matrices may still be in L2.
    const int patch = row_major<T> ? gridDim.x-1-blockIdx.x : blockIdx.x;
    lu += size_t(patch)*n*n*4;
    pivots += size_t(patch)*n;
    info += patch;
#if __CUDA_ARCH__ >= 800
    constexpr bool pipeline = row_major<T>;
#else
    constexpr bool pipeline = false;
#endif
    __shared__ Q<T> panel[width][(pipeline ? panel_stride : n)];
    __shared__ Q<T> top[row_major<T> ? width : 1][n];
    __shared__ int swaps[width], src[width], dst[width];

    int offset = 0;
    constexpr int cols = row_major<T> ? width : 1;
    for (int first = 0; first < n; first += width) {
        const int end = first + width;
#if __CUDA_ARCH__ >= 800
        if constexpr (pipeline) {
            if (!advance_panel<threads>(first,lu,top,panel,offset,src,dst,pivots,info)) return;
        } else
#endif
        {
            // Coalesce across the contiguous dimension of each input plane.
            for (int i = first+t/cols; i < n; i += threads/cols)
                for (int j = t%cols; j < width; j += cols)
                    panel[j][i] = load(lu,i,first+j);
            __syncthreads();
            if (!factor_panel<T,threads>(first,panel,swaps,pivots,info)) return;

            // Compose the swaps in both directions. The register path
            // produces these maps directly.
            if (t < width) {
                int from = first+t;
                int to = first+t;
                #pragma unroll
                for (int h = 0; h < width; ++h) {
                    const int b = width-1-h;
                    from = from == first+b ? swaps[b] : (from == swaps[b] ? first+b : from);
                    to = to == first+h ? swaps[h] : (to == swaps[h] ? first+h : to);
                }
                src[t] = from;
                dst[t] = to;
            }
            __syncthreads();
        }

        for (int i = first+t/cols; i < n; i += threads/cols)
            for (int j = t%cols; j < width; j += cols)
                store(lu,i,first+j,panel[j][offset+i]);

        // Each outside row either stays put or ends up in the panel. Gather
        // all upper rows first. Apply the same permutation to earlier L.
        for (int j = t; j < n; j += threads) {
            if (first <= j && j < end) continue;
            Q<T> upper[width];
            #pragma unroll
            for (int h = 0; h < width; ++h)
                upper[h] = load(lu,src[h],j);
            #pragma unroll
            for (int h = 0; h < width; ++h)
                if (dst[h] >= end) store(lu,dst[h],j,load(lu,first+h,j));
            // Only trailing columns solve L11 * U12 = A12.
            #pragma unroll
            for (int h = 0; h < width; ++h) {
                Q<T> u = upper[h];
                if (j >= end) {
                    #pragma unroll
                    for (int r = 0; r < h; ++r)
                        u = subtract_product(u,panel[r][offset+first+h],upper[r]);
                    upper[h] = u;
                }
                store(lu,first+h,j,u);
                if constexpr (row_major<T>) top[h][j] = u;
            }
        }
        __syncthreads();

        // A deferred update runs in the next iteration alongside its pivots.
        if (pipeline && end >= overlap_start) continue;
        if constexpr (row_major<T>) {
            update<4,32>(lu,panel,top,offset,end,end,t/32,t%32,threads/32);
        } else {
            update<1,threads/row_lanes>(lu,panel,top,offset,end,end,
                                        t%row_lanes,t/row_lanes,row_lanes);
        }
        __syncthreads();
    }
    if (t == 0) *info = 0;
}

template<class T, int threads, int row_lanes>
cudaError_t launch(int count, T *lu, int *pivots, int *info, cudaStream_t stream)
{
    if (count == 0) return cudaSuccess;
    if (count < 0 || !lu || !pivots || !info) return cudaErrorInvalidValue;
    if (row_major<T> && reinterpret_cast<std::uintptr_t>(lu)%alignof(float4)) return cudaErrorInvalidValue;
    factor<T,threads,row_lanes><<<count,threads,0,stream>>>(lu,pivots,info);
    return cudaGetLastError();
}
} // namespace

extern "C" cudaError_t qa16_cuda_quaternion_factor(int count, double *lu, int *pivots,
                                                  int *info, cudaStream_t stream)
{
    return launch<double,96,8>(count,lu,pivots,info,stream);
}

extern "C" cudaError_t qa16_cuda_quaternion_factor_f32_rows(int count, float *lu, int *pivots,
                                                      int *info, cudaStream_t stream)
{
    return launch<float,384,32>(count,lu,pivots,info,stream);
}
