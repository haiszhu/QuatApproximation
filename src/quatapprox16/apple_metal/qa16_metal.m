// Host side of the Metal kernels: compile them, and encode their passes.
#import "qa16_metal.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// quaternion_lu.metal: threads in a threadgroup, columns in a panel and row
// lanes of the trailing update. A panel takes 4,352 bytes per column of the
// 32 KiB of threadgroup memory.
#ifndef QA16_METAL_LU
#define QA16_METAL_LU 128, 4, 8
#endif

// quaternion_density_fit.metal: threads in a threadgroup, one per row.
#ifndef QA16_METAL_FIT
#define QA16_METAL_FIT 160
#endif

// quaternion_patch_precompute.metal: threads in a threadgroup for the setup,
// which keeps its edge nodes from thread 160 on, and for the target mapping.
#ifndef QA16_METAL_PREPARE
#define QA16_METAL_PREPARE 256, 128
#endif

// quaternion_fused_edge.metal: threads in a threadgroup, targets in a pass
// and patches in a dispatch. A target of a pass takes 2,048 bytes of the
// 32 KiB of threadgroup memory, 2,312 for SLP. A patch of a dispatch takes
// 412 KB of the plan's workspace at 12 targets a pass: the contracted fit and
// the translated rows of a pass. SLPn has the DLP's targets and 1,024 rows.
// The fits of a basis: threads in a threadgroup and the right-hand sides it
// holds, 4,352 bytes each.
#ifndef QA16_METAL_MODES
#define QA16_METAL_MODES 128, 4
#endif
// The rows of a matrix, a threadgroup a target: threads for its coefficients,
// for its moments and for its rows, the last at least one a node.
#ifndef QA16_METAL_BACKWARD
#define QA16_METAL_BACKWARD 256, 160, 160
#endif
#ifndef QA16_METAL_FUSED
#define QA16_METAL_FUSED 384, 12, 768
#endif

// The native FP32 kernels (the _r32 files) share the fit's and the setup's
// layouts and take their own for the LU and the fused kernel: a panel column
// takes 2,176 bytes and a target of a pass 1,024 bytes of threadgroup memory,
// 1,156 for SLP.
// The fused kernel reads the targets of a pass four at a time, so their
// number is a multiple of four.
#ifndef QA16_METAL_LU_R32
#define QA16_METAL_LU_R32 128, 8, 8
#endif

#ifndef QA16_METAL_FUSED_R32
#define QA16_METAL_FUSED_R32 576, 24, 768
#endif

extern const char qa16_metal_source[], qa16_metal_source_r32[];

enum { vr = 136 };

@interface QA16MetalKernels : NSObject {
@public
    id<MTLComputePipelineState> factor, fit, prepare, local_targets, fused, fit_slp, fused_slp, fit_slpn, fused_slpn,
        fused_dlpn, fit_vector, fit_trace, fused_combine, fused_components;
    id<MTLComputePipelineState> factor32, fit32, prepare32, local_targets32, fused32, fit_slp32, fused_slp32,
        fit_slpn32, fused_slpn32, fused_dlpn32, fit_vector32, fit_trace32, fused_combine32, fused_components32;
    // The recurrences, the composed translation of DLP [0], SLP [1] and SLPn
    // [2], and the terms of DLPn's edge gradients.
    id<MTLBuffer> factors, recurrence, groups[3], ranges[3], weights[3], gradients;
    int stride[3];
    // The backward kernels, their transposed maps of DLP [0] and SLP [1] and
    // DLPn's displacement gradients, made when a plan first asks for them.
    id<MTLLibrary> library;
    id<MTLComputePipelineState> coefficients[4], moments[4], mode_fits[4], mode_rows[4];
    id<MTLBuffer> back_edge_ranges[2], back_edge[2], back_slices[2], back_terms[2], back_order[2], back_gradient;
}
@end

@implementation QA16MetalKernels
@end

@interface QA16MetalFusedPlan : NSObject {
@public
    QA16MetalKernels *kernels;
    int patches, order, pairs, layer; // DLP 0, SLP 1, SLPn 2
    // gradient holds the edge gradients of a dispatch's patches, from the
    // first DLPn call on, and combine the four contracted fits and their
    // rows, from the first combined call on.
    id<MTLBuffer> offsets, work, gradient, combine;
    id<MTLBuffer> slot, cubic; // DLPn's projection on the swapped edges, borrowed
}
@end

@implementation QA16MetalFusedPlan
@end

// The composed translation of the fused kernel, after translation, compose,
// slp_rows, slpn_rows and make_map of src/linux_cuda/quaternion_fused_edge.cuh.
// The SLP rows are grad(g) - phi(d), padded to slp_grad, then grad(d); SLPn's
// are the DLP's four degree-one rows, then four fields per mode.
enum { fields = 4 + 3 * 255, groups = (fields + 31) / 32, coefficients = 153 };
enum { slp_modes = 288, slp_grad = (4 + 3 * slp_modes + 31) / 32 * 32, slp_groups = (slp_grad + fields + 31) / 32 };
enum { slpn_fields = 4 + 4 * 255 };
enum { ar, ai, br, bi, cr, ci, dr, di };

// factor times entry index of the fit times displacement harmonic mode.
typedef struct {
    int index, mode;
    double factor;
} Term;

typedef struct {
    Term *terms;
    int count, room, failed;
} Row;

typedef struct {
    int input;
    float h, l;
} Weight;

static void push(Row *row, int index, int mode, double factor)
{
    if (row->count == row->room) {
        const int room = row->room ? 2 * row->room : 16;
        Term *terms = realloc(row->terms, (size_t)room * sizeof *terms);
        if (!terms) {
            row->failed = 1;
            return;
        }
        row->terms = terms;
        row->room = room;
    }
    row->terms[row->count++] = (Term){index, mode, factor};
}

static void add(Row *result, const Row *raw, int dst, int src, double scale)
{
    if (scale == 0) return;
    for (int i = 0; i < raw[src].count; ++i)
        push(result + dst, raw[src].terms[i].index, raw[src].terms[i].mode, raw[src].terms[i].factor * scale);
}

static int by_mode(const void *a, const void *b)
{
    const Term *x = a, *y = b;
    return x->mode != y->mode ? x->mode - y->mode : x->index - y->index;
}

// The signs, axial permutation and factorial ratios of locloc_tables and
// translate_batched: each term of a translated real or imaginary quaternion
// component, for the DLP's degrees 1..16 or, with slp, the values' degrees
// 0..16 of the second fit, whose entries follow the first's.
static void translation(Row *raw, int slp)
{
    double fact[33] = {1}, root[33] = {1};
    for (int i = 1; i <= 32; ++i) {
        fact[i] = fact[i - 1] * i;
        root[i] = root[i - 1] * sqrt((double)i);
    }
    for (int l = slp ? 0 : 1; l <= 16; ++l)
        for (int m = 0; m <= l; ++m) {
            Row *row = raw + 8 * (l * (l + 1) / 2 + l - m);
            for (int n = l; n <= 16; ++n) {
                const int d = n - l;
                const double ratio = slp ? (l ? fact[l - 1] * fact[d] / fact[n] : 1.0)
                                         : (l == 1 ? 1.0 : fact[l - 2] * fact[d] / fact[n - 1]);
                for (int p = 1; p <= n; ++p)
                    for (int sign = -1; sign <= 1; sign += 2) {
                        if (!m && sign == 1) continue;
                        const int q = p - sign * m, r = abs(q);
                        if (r > d) continue;
                        const int parity = (p - r - m) / 2 + n + l;
                        const double factor = (parity % 2 ? -1.0 : 1.0) / (root[d - q] * root[d + q]) /
                                              (root[l - m] * root[l + m]) * (root[n - p] * root[n + p]) * ratio;
                        const int h = d * d + 2 * r;
                        for (int c = 0; c < 4; ++c) {
                            const int col = (slp ? 4 * vr : 0) + 4 * (n * (n - 1) / 2 + p - 1) + c;
                            const double v = c == 0 ? factor : -factor;
                            if (r) push(row + 2 * c, col, h, q > 0 ? v : -v);
                            if (m) push(row + 2 * c + 1, col, h - (r != 0), -sign * v);
                        }
                    }
            }
        }
}

// Compose with the sparse edge derivative of contract_harmonic_field. The
// first four rows give lx, ly, lz and gas.
static void compose(Row *rows, const Row *raw)
{
    const double s = sqrt(0.5);
    add(rows, raw, 0, 8 + ci, s), add(rows, raw, 0, 8 + dr, s), add(rows, raw, 0, 16 + ar, 1);
    add(rows, raw, 1, 8 + ar, -s), add(rows, raw, 1, 8 + bi, -s), add(rows, raw, 1, 16 + dr, 1);
    add(rows, raw, 2, 8 + ai, s), add(rows, raw, 2, 8 + br, -s), add(rows, raw, 2, 16 + cr, -1);
    add(rows, raw, 3, 8 + cr, -s), add(rows, raw, 3, 8 + di, s), add(rows, raw, 3, 16 + br, 1);
    for (int n = 2; n <= 16; ++n)
        for (int p = 0; p < n; ++p) {
            // Orders p, p-1 and p+1 of degree n give harmonic column of degree n-1.
            const int column = (n - 1) * (n - 1) - 1 + (p ? 2 * p - 1 : 0);
            const int e = 4 + 3 * column, q = 8 * (n * (n + 1) / 2 + n - p), v = q + 8, w = q - 8;
            const double z = sqrt((double)((n - p) * (n + p))), d = 0.5 * sqrt((double)((n + p + 1) * (n + p)));
            const double u = p ? (p == 1 ? 1.0 : 0.5) * sqrt((double)((n - p + 1) * (n - p))) : 0.0;
            // Order zero is real. At p=1 the factor already doubles its weight.
            const double ui = p == 1 ? 0.0 : u;
            const int src[6][5] = {{q + ar, v + dr, v + ci, w + dr, w + ci}, {q + dr, v + ar, v + bi, w + ar, w + bi},
                                   {q + cr, v + br, v + ai, w + br, w + ai}, {q + ai, v + di, v + cr, w + di, w + cr},
                                   {q + di, v + ai, v + br, w + ai, w + br}, {q + ci, v + bi, v + ar, w + bi, w + ar}};
            const double scale[6][5] = {{z, -u, ui, d, d},   {z, u, -ui, -d, -d}, {-z, u, ui, -d, d},
                                        {z, -ui, -u, d, -d}, {z, ui, u, -d, d},   {-z, ui, -u, -d, -d}};
            for (int c = 0; c < (p ? 6 : 3); ++c)
                for (int t = 0; t < 5; ++t) add(rows, raw, e + c, src[c][t], scale[c][t]);
        }
}

// The SLP's second fit: its gradient field, then its values. The constant
// translation row subtracts from the tangent term and adds to the solid
// angle's, and degrees 1..16 subtract from the first field.
static void compose_values(Row *rows, const Row *second)
{
    compose(rows + slp_grad, second);
    add(rows, second, 3, ar, 1);
    for (int c = 0; c < 3; ++c) add(rows, second, c, br + 2 * c, -1);
    for (int l = 1; l <= 16; ++l)
        for (int p = 0; p <= l; ++p) {
            const int row = 8 * (l * (l + 1) / 2 + l - p), column = l * l - 1 + (p ? 2 * p - 1 : 0);
            for (int c = 0; c < 3; ++c) {
                add(rows, second, 4 + 3 * column + c, row + br + 2 * c, -1);
                if (p) add(rows, second, 4 + 3 * (column + 1) + c, row + bi + 2 * c, -1);
            }
        }
}

// The device tables of a layer, DLP 0, SLP 1 or SLPn 2: for each group of 32
// rows its offset in a patch's stride entries and its number of harmonics,
// and the weights of entry offset + 32*harmonic + row. Returns nonzero when
// memory runs out.
static int fused_tables(QA16MetalKernels *k, id<MTLDevice> device, int slp)
{
    const int all = slp == 1 ? slp_grad + fields : slp == 2 ? slpn_fields : fields, count = (all + 31) / 32;
    // The terms of two translated fits, the layer's rows, and for SLPn the
    // two composed maps its rows are taken from.
    const int allocated = 16 * coefficients + all + 2 * fields;
    Row *raw = calloc(allocated, sizeof *raw), *second = raw + 8 * coefficients;
    if (!raw) return 1;
    Row *rows = second + 8 * coefficients, *spare = rows + all;
    translation(raw, 0);
    if (slp == 2) {
        // As edge_integrand_packed0123, the first three fields of a mode are
        // those of at. The fourth is the x field of i*at = (-b,a,-d,c).
        compose(spare, raw);
        for (int j = 0; j < 8 * coefficients; j += 4)
            for (int c = 0; c < 2; ++c) {
                const Row moved = raw[j + c];
                raw[j + c] = raw[j + c + 2];
                raw[j + c + 2] = moved;
                for (int i = 0; i < raw[j + c].count; ++i) raw[j + c].terms[i].factor = -raw[j + c].terms[i].factor;
            }
        compose(spare + fields, raw);
        for (int r = 0; r < slpn_fields; ++r) {
            // Rows 0..3, then mode m's three fields and its fourth.
            const int m = (r - 4) / 4, c = (r - 4) % 4;
            Row *from = r < 4 ? spare + r : c < 3 ? spare + 4 + 3 * m + c : spare + fields + 4 + 3 * m;
            rows[r] = *from;
            *from = (Row){0};
        }
    } else {
        compose(rows, raw);
    }
    if (slp == 1) {
        translation(second, 1);
        compose_values(rows, second);
    }
    // Merge the terms of each row that share a harmonic and a fit entry.
    int failed = 0, total = 0;
    for (int r = 0; r < allocated; ++r) failed |= raw[r].failed;
    for (int r = 0; r < all && !failed; ++r) {
        Term *t = rows[r].terms;
        int kept = 0;
        qsort(t, (size_t)rows[r].count, sizeof *t, by_mode);
        for (int i = 0; i < rows[r].count; ++i)
            if (kept && t[kept - 1].mode == t[i].mode && t[kept - 1].index == t[i].index)
                t[kept - 1].factor += t[i].factor;
            else
                t[kept++] = t[i];
        rows[r].count = 0;
        for (int i = 0; i < kept; ++i)
            if (t[i].factor != 0) t[rows[r].count++] = t[i];
        total += rows[r].count;
    }
    // A group of 32 consecutive rows shares an inner dimension: higher output
    // degrees need fewer displacement harmonics. Rows are adjacent within a
    // harmonic, so that the threads of a group read adjacent entries.
    int layout[2 * slp_groups], stride = 0;
    for (int g = 0; g < count && !failed; ++g) {
        int depth = 0;
        for (int r = 32 * g; r < 32 * g + 32 && r < all; ++r)
            if (rows[r].count && rows[r].terms[rows[r].count - 1].mode >= depth)
                depth = rows[r].terms[rows[r].count - 1].mode + 1;
        layout[2 * g] = stride;
        layout[2 * g + 1] = depth;
        stride += 32 * depth;
    }
    if (!failed) {
        const MTLResourceOptions shared = MTLResourceStorageModeShared;
        k->stride[slp] = stride;
        k->groups[slp] = [device newBufferWithBytes:layout length:2 * (size_t)count * sizeof(int) options:shared];
        k->ranges[slp] = [device newBufferWithLength:((size_t)stride + 1) * sizeof(int) options:shared];
        k->weights[slp] = [device newBufferWithLength:(size_t)total * sizeof(Weight) options:shared];
        failed = !k->groups[slp] || !k->ranges[slp] || !k->weights[slp];
    }
    if (!failed) {
        int *ranges = k->ranges[slp].contents, used = 0, entry = 0;
        Weight *weights = k->weights[slp].contents;
        for (int g = 0; g < count; ++g) {
            int cursor[32] = {0};
            for (int mode = 0; mode < layout[2 * g + 1]; ++mode)
                for (int lane = 0; lane < 32; ++lane) {
                    const Row *row = rows + 32 * g + lane;
                    ranges[entry++] = used;
                    if (32 * g + lane >= all) continue;
                    for (; cursor[lane] < row->count && row->terms[cursor[lane]].mode == mode; ++cursor[lane]) {
                        const Term t = row->terms[cursor[lane]];
                        const float high = (float)t.factor;
                        // The fit's entries are quaternions in float pairs.
                        weights[used++] = (Weight){8 * (t.index / 4) + t.index % 4, high, (float)(t.factor - high)};
                    }
                }
        }
        ranges[entry] = used;
    }
    for (int r = 0; r < allocated; ++r) free(raw[r].terms);
    free(raw);
    return failed;
}

// The terms of DLPn's edge gradients, after pack_gradient of
// src/linux_cuda/quaternion_fused_edge.cuh: t(2,3,255) has, for edge harmonic
// e of degree l >= 2 and component c, the at most two harmonics of degree l-1
// and their scales that make component c of grad(Y_l)/(l-1). Harmonics are in
// the edge input's order, without degree zero: the real order-zero term of a
// degree, then (real,imag) of each positive order.
static void gradient_terms(Weight *t)
{
    memset(t, 0, 6 * 255 * sizeof *t);
    for (int e = 3; e < 255; ++e) {
        const int k = e + 1, l = (int)sqrt((double)k), m = k - l * l, p = (m + 1) / 2, imag = p && !(m % 2);
        const int first = (l - 1) * (l - 1) - 1;
        const double inv = 1.0 / (l - 1);
        // (x: one term), (y: two), (z: two); order's real or imaginary part.
        int source[6] = {0};
        double scale[6] = {0};
#define READ(order, im) (first + ((order) ? 2 * (order) - 1 + (im) : 0))
        if (p < l) {
            source[0] = READ(p, imag);
            scale[0] = inv * sqrt((double)(l * l - p * p));
        }
        if (p + 1 < l) {
            const double u = inv * (p ? 0.5 : 1.0) * sqrt((double)((l - p) * (l - p - 1)));
            source[2] = READ(p + 1, imag);
            scale[2] = u;
            source[4] = READ(p + 1, !imag);
            scale[4] = imag ? u : -u;
        }
        if (p) {
            const double v = inv * 0.5 * sqrt((double)((l + p) * (l + p - 1)));
            if (!imag || p > 1) {
                source[3] = READ(p - 1, imag);
                scale[3] = -v;
            }
            if (imag || p > 1) {
                source[5] = READ(p - 1, !imag);
                scale[5] = imag ? v : -v;
            }
        }
#undef READ
        for (int i = 0; i < 6; ++i) {
            const float high = (float)scale[i];
            t[6 * e + i] = (Weight){source[i], high, (float)(scale[i] - high)};
        }
    }
}

// Rows of (index, mode, factor) as device entries, their index and mode packed
// in one int, and the ranges(count+1) of each row.
static int pack_rows(id<MTLDevice> device, const Row *rows, int count, id<MTLBuffer> __strong *ranges,
                     id<MTLBuffer> __strong *entries)
{
    size_t total = 0;
    for (int r = 0; r < count; ++r) {
        if (rows[r].failed) return 1;
        total += (size_t)rows[r].count;
    }
    *ranges = [device newBufferWithLength:((size_t)count + 1) * sizeof(int) options:MTLResourceStorageModeShared];
    *entries = [device newBufferWithLength:total * sizeof(Weight) options:MTLResourceStorageModeShared];
    if (!*ranges || !*entries) return 1;
    int *start = (*ranges).contents, used = 0;
    Weight *out = (*entries).contents;
    for (int r = 0; r < count; ++r) {
        start[r] = used;
        for (int i = 0; i < rows[r].count; ++i) {
            const Term t = rows[r].terms[i];
            const float high = (float)t.factor;
            out[used++] = (Weight){t.index | t.mode << 16, high, (float)(t.factor - high)};
        }
    }
    start[count] = used;
    return 0;
}

// A row of the coefficients in a target's weights, a displacement harmonic in
// the high half, and its factor, with a second harmonic's or none.
typedef struct {
    int input, second;
    float h, l, second_h, second_l;
} Joined;

typedef struct {
    int row, count;
} Length;

static int by_length(const void *a, const void *b)
{
    const Length *x = a, *y = b;
    return x->count != y->count ? y->count - x->count : x->row - y->row;
}

// The translation in transpose, for the device: quaternions of the fit with
// about as many terms form a slice of 32, whose terms are interleaved, short
// ones padded with zeros. Terms on one coefficient are joined in twos.
static int slice_rows(id<MTLDevice> device, const Row *rows, int count, id<MTLBuffer> __strong *slices,
                      id<MTLBuffer> __strong *terms, id<MTLBuffer> __strong *order)
{
    const int groups = (count + 31) / 32;
    int most = 0, total = 0, status = 1;
    for (int r = 0; r < count; ++r) {
        if (rows[r].failed) return 1;
        if (rows[r].count > most) most = rows[r].count;
    }
    Joined *all = calloc((size_t)count * most, sizeof *all);
    Length *length = calloc(count, sizeof *length);
    *slices = [device newBufferWithLength:2 * groups * sizeof(int) options:MTLResourceStorageModeShared];
    *order = [device newBufferWithLength:count * sizeof(int) options:MTLResourceStorageModeShared];
    if (!all || !length || !*slices || !*order) goto done;
    for (int r = 0; r < count; ++r) {
        Joined *t = all + (size_t)r * most;
        int used = 0;
        for (int i = 0; i < rows[r].count; ++i) {
            const Term term = rows[r].terms[i];
            const float high = (float)term.factor, low = (float)(term.factor - high);
            // The real parts of a coefficient's components, then the imaginary.
            const int input = 2 * (term.index / 8) + term.index % 8;
            int at = 0;
            while (at < used && ((t[at].input & 0xffff) != input || t[at].second_h != 0)) ++at;
            if (at < used) {
                t[at].second = term.mode;
                t[at].second_h = high;
                t[at].second_l = low;
            } else {
                t[used++] = (Joined){input | term.mode << 16, 0, high, low, 0, 0};
            }
        }
        length[r] = (Length){r, used};
    }
    qsort(length, (size_t)count, sizeof *length, by_length);
    int *slice = (*slices).contents;
    for (int g = 0; g < groups; ++g) {
        slice[2 * g] = total;
        slice[2 * g + 1] = length[32 * g].count;
        total += 32 * length[32 * g].count;
    }
    *terms = [device newBufferWithLength:total * sizeof(Joined) options:MTLResourceStorageModeShared];
    if (!*terms) goto done;
    memset((*terms).contents, 0, total * sizeof(Joined));
    for (int k = 0; k < count; ++k) {
        ((int *)(*order).contents)[k] = length[k].row;
        Joined *to = (Joined *)(*terms).contents + slice[2 * (k / 32)] + k % 32;
        for (int i = 0; i < length[k].count; ++i) to[32 * i] = all[(size_t)length[k].row * most + i];
    }
    status = 0;
done:
    free(all);
    free(length);
    return status;
}

// The two maps of the backward kernels, transposed from the DLP's (slp 0) or
// the SLP's: for each real entry of the translated coefficients the rows of
// the composed map that read it, and for each quaternion of the fits the
// translated entries and harmonics it reaches. The translation acts alike on
// the four components, up to the sign of the first, whose terms these are.
static int backward_tables(QA16MetalKernels *k, id<MTLDevice> device, int slp)
{
    const int inputs = 8 * coefficients * (slp ? 2 : 1), outputs = vr * (slp ? 2 : 1),
              all = slp ? slp_grad + fields : fields, allocated = 2 * inputs + outputs + all;
    Row *raw = calloc(allocated, sizeof *raw);
    if (!raw) return 1;
    Row *rows = raw + inputs, *edge = rows + all, *moments = edge + inputs;
    translation(raw, 0);
    if (slp) translation(raw + 8 * coefficients, 1);
    int failed = 0;
    for (int r = 0; r < inputs; ++r) {
        failed |= raw[r].failed;
        for (int i = 0; r % 8 < 2 && i < raw[r].count; ++i)
            push(moments + raw[r].terms[i].index / 4, r, raw[r].terms[i].mode, raw[r].terms[i].factor);
        raw[r].count = 0;
        push(raw + r, r, 0, 1);
    }
    compose(rows, raw);
    if (slp) compose_values(rows, raw + 8 * coefficients);
    for (int r = 0; r < all; ++r) {
        failed |= rows[r].failed;
        for (int i = 0; i < rows[r].count; ++i) push(edge + rows[r].terms[i].index, r, 0, rows[r].terms[i].factor);
    }
    if (!failed)
        failed = pack_rows(device, edge, inputs, &k->back_edge_ranges[slp], &k->back_edge[slp]) ||
                 slice_rows(device, moments, outputs, &k->back_slices[slp], &k->back_terms[slp], &k->back_order[slp]);
    for (int r = 0; r < allocated; ++r) free(raw[r].terms);
    free(raw);
    return failed;
}

// The target's gradient of the displacement harmonics through degree 15, two
// terms each: t(2,256,3) for axes x, y and z of the patch frame. displacement
// evaluates r^n P_n^p e^(ip phi), normalised by sqrt((n-p)!/(n+p)!) and without
// the sign (-1)^p, at (y, z, -x), the polar axis last.
static void displacement_gradients(Weight *t)
{
    memset(t, 0, 2 * 256 * 3 * sizeof *t);
#define AT(n, p, im) ((n) * (n) + 2 * (p) - ((p) && !(im)))
#define PUT(axis, slot, from, scale)                                          \
    do {                                                                      \
        const double v_ = scale;                                              \
        const float h_ = (float)v_;                                           \
        t[2 * (256 * (axis) + k) + (slot)] = (Weight){from, h_, (float)(v_ - h_)}; \
    } while (0)
    for (int n = 1; n <= 15; ++n)
        for (int p = 0; p <= n; ++p)
            for (int im = 0; im <= (p > 0); ++im) {
                const int k = AT(n, p, im);
                if (p < n) PUT(0, 0, AT(n - 1, p, im), -sqrt((double)((n - p) * (n + p))));
                if (p + 1 < n) {
                    // Order zero has no conjugate term, so the whole factor.
                    const double up = (p ? 0.5 : 1.0) * sqrt((double)((n - p) * (n - p - 1)));
                    PUT(1, 0, AT(n - 1, p + 1, im), -up);
                    PUT(2, 0, AT(n - 1, p + 1, !im), im ? up : -up);
                }
                if (p) {
                    const double down = 0.5 * sqrt((double)((n + p) * (n + p - 1)));
                    if (!im || p > 1) PUT(1, 1, AT(n - 1, p - 1, im), down);
                    if (im || p > 1) PUT(2, 1, AT(n - 1, p - 1, !im), im ? down : -down);
                }
            }
#undef PUT
#undef AT
}

int qa16_metal_create(qa16_metal_kernels **kernels, id<MTLDevice> device)
{
    static const int lu[] = {QA16_METAL_LU}, prepare[] = {QA16_METAL_PREPARE}, fused[] = {QA16_METAL_FUSED};
    static const int lu32[] = {QA16_METAL_LU_R32}, fused32[] = {QA16_METAL_FUSED_R32};
    static const int solve[] = {QA16_METAL_MODES}, backward[] = {QA16_METAL_BACKWARD};
    if (!kernels) return 1;
    *kernels = NULL;
    if (!device) return 1;
    if (lu[0] % 32 || lu[1] < 1 || lu[1] > 7 || lu[2] < 1 || lu[0] % lu[2] || QA16_METAL_FIT < vr ||
        prepare[0] % 32 || prepare[0] < 160 + 72 || prepare[1] < 1 || fused[0] < 1 || fused[1] < 1 ||
        fused[1] > 14 || fused[2] < 1 || lu32[0] % 32 || lu32[1] < 1 || lu32[1] > 14 || lu32[2] < 1 ||
        lu32[0] % lu32[2] || fused32[0] < 1 || fused32[1] < 4 || fused32[1] > 28 || fused32[1] % 4 || fused32[2] < 1 ||
        solve[0] < 1 || solve[1] < 1 || solve[1] > 7 || backward[0] < 1 || backward[1] % 32 || backward[1] < 1 ||
        backward[2] < vr)
        return 2;
    QA16MetalKernels *k = [QA16MetalKernels new];
    MTLCompileOptions *options = [MTLCompileOptions new];
    // The float pairs and the FP32 fit need every operation rounded as written.
    options.mathMode = MTLMathModeSafe;
    options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    // The float-pair kernels, then the FP32 ones under the same names.
    const char *source[] = {qa16_metal_source, qa16_metal_source_r32};
    enum { kernel_count = 14 };
    const int threads[2][kernel_count] = {
        {lu[0], QA16_METAL_FIT, prepare[0], prepare[1], fused[0], QA16_METAL_FIT, fused[0], QA16_METAL_FIT, fused[0],
         fused[0], QA16_METAL_FIT, prepare[0], fused[0], fused[0]},
        {lu32[0], QA16_METAL_FIT, prepare[0], prepare[1], fused32[0], QA16_METAL_FIT, fused32[0], QA16_METAL_FIT,
         fused32[0], fused32[0], QA16_METAL_FIT, prepare[0], fused32[0], fused32[0]}};
    const int width[] = {lu[1], lu32[1]}, lanes[] = {lu[2], lu32[2]}, tile[] = {fused[1], fused32[1]};
    id<MTLComputePipelineState> __strong *state[2][kernel_count] = {
        {&k->factor, &k->fit, &k->prepare, &k->local_targets, &k->fused, &k->fit_slp, &k->fused_slp, &k->fit_slpn,
         &k->fused_slpn, &k->fused_dlpn, &k->fit_vector, &k->fit_trace, &k->fused_combine, &k->fused_components},
        {&k->factor32, &k->fit32, &k->prepare32, &k->local_targets32, &k->fused32, &k->fit_slp32, &k->fused_slp32,
         &k->fit_slpn32, &k->fused_slpn32, &k->fused_dlpn32, &k->fit_vector32, &k->fit_trace32, &k->fused_combine32,
         &k->fused_components32}};
    NSString *name[] = {@"factor",     @"fit",       @"prepare",       @"local_targets",   @"fused",
                        @"fit_slp",    @"fused_slp", @"fit_slpn",      @"fused_slpn",      @"fused_dlpn",
                        @"fit_vector", @"fit_trace", @"fused_combine", @"fused_components"};
    for (int s = 0; s < 2; ++s) {
        options.preprocessorMacros = @{@"THREADS": @(threads[s][0]), @"WIDTH": @(width[s]), @"ROWS": @(lanes[s]),
                                       @"PREPARE_THREADS": @(prepare[0]), @"TARGET_THREADS": @(prepare[1]),
                                       @"FUSED_THREADS": @(threads[s][4]), @"TILE": @(tile[s]),
                                       @"SOLVE_THREADS": @(solve[0]), @"BATCH": @(solve[1]),
                                       @"COEFFICIENT_THREADS": @(backward[0]), @"MOMENT_THREADS": @(backward[1])};
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(source[s]) options:options error:&error];
        if (!library) {
            NSLog(@"quatapprox16 Metal kernels: %@", error.localizedDescription);
            return 2;
        }
        if (s == 0) k->library = library;
        for (int i = 0; i < kernel_count; ++i) {
            *state[s][i] = [device newComputePipelineStateWithFunction:[library newFunctionWithName:name[i]]
                                                                 error:&error];
            if (!*state[s][i] || (int)(*state[s][i]).maxTotalThreadsPerThreadgroup < threads[s][i]) {
                NSLog(@"quatapprox16 Metal %@: %@", name[i],
                      error ? error.localizedDescription : @"threadgroup too large");
                return 2;
            }
        }
    }
    // The two factors of the harmonic recurrence for each degree l and order
    // p, at l*(l+1)/2+p, as the CPU's harmonic_recurrence gives them.
    k->factors = [device newBufferWithLength:4 * 153 * sizeof(float) options:MTLResourceStorageModeShared];
    if (!k->factors) return 2;
    float *table = k->factors.contents;
    for (int l = 0; l <= 16; ++l)
        for (int p = 0; p <= l; ++p) {
            double first = 1, second = 0;
            if (p == l) {
                if (p) first = sqrt((2.0 * p - 1) / (2.0 * p));
            } else if (p + 1 == l) {
                first = sqrt(2.0 * p + 1);
            } else {
                const double den = sqrt((double)((l - p) * (l + p)));
                first = (2 * l - 1) / den;
                second = sqrt((double)((l + p - 1) * (l - p - 1))) / den;
            }
            float *t = table + 4 * (l * (l + 1) / 2 + p);
            t[0] = (float)first;
            t[1] = (float)(first - t[0]);
            t[2] = (float)second;
            t[3] = (float)(second - t[2]);
        }
    // The recurrence of the displacement harmonics, with the diagonal factors
    // multiplied out.
    k->recurrence = [device newBufferWithLength:4 * coefficients * sizeof(float) options:MTLResourceStorageModeShared];
    if (!k->recurrence) return 2;
    float *rec = k->recurrence.contents;
    double diag = 1;
    for (int p = 0; p <= 16; ++p) {
        if (p) diag *= sqrt((2.0 * p - 1) / (2.0 * p));
        for (int n = p; n <= 16; ++n) {
            const double den = sqrt((double)((n - p) * (n + p)));
            const double pair[] = {n == p ? diag : (2 * n - 1) / den,
                                   n <= p + 1 ? 0.0 : sqrt((double)((n + p - 1) * (n - p - 1))) / den};
            float *t = rec + 4 * (n * (n + 1) / 2 + p);
            for (int i = 0; i < 2; ++i) {
                t[2 * i] = (float)pair[i];
                t[2 * i + 1] = (float)(pair[i] - t[2 * i]);
            }
        }
    }
    if (fused_tables(k, device, 0) || fused_tables(k, device, 1) || fused_tables(k, device, 2)) return 2;
    k->gradients = [device newBufferWithLength:6 * 255 * sizeof(Weight) options:MTLResourceStorageModeShared];
    if (!k->gradients) return 2;
    gradient_terms(k->gradients.contents);
    *kernels = (qa16_metal_kernels *)(__bridge_retained void *)k;
    return 0;
}

int qa16_metal_destroy(qa16_metal_kernels *kernels)
{
    if (kernels) (void)(__bridge_transfer QA16MetalKernels *)(void *)kernels;
    return 0;
}

// Each launch serves both precisions, as the templates of src/linux_cuda do:
// a real is `floats` floats, two in float pairs and one in FP32.
static int launch(const qa16_metal_kernels *kernels, int floats, int count, id<MTLBuffer> lu, id<MTLBuffer> pivots,
                  id<MTLBuffer> info, id<MTLCommandBuffer> commands)
{
    static const int layout[2][3] = {{QA16_METAL_LU_R32}, {QA16_METAL_LU}};
    if (count == 0) return 0;
    if (!kernels || count < 0 || !commands || lu.length < (size_t)count * 4 * floats * vr * vr * sizeof(float) ||
        pivots.length < (size_t)count * vr * sizeof(int) || info.length < (size_t)count * sizeof(int))
        return 1;
    QA16MetalKernels *k = (__bridge QA16MetalKernels *)(void *)kernels;
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:floats == 2 ? k->factor : k->factor32];
    [pass setBuffer:lu offset:0 atIndex:0];
    [pass setBuffer:pivots offset:0 atIndex:1];
    [pass setBuffer:info offset:0 atIndex:2];
    [pass dispatchThreadgroups:MTLSizeMake(count, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(layout[floats - 1][0], 1, 1)];
    [pass endEncoding];
    return 0;
}

int qa16_metal_quaternion_factor(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> lu,
                                 id<MTLBuffer> pivots, id<MTLBuffer> info, id<MTLCommandBuffer> commands)
{
    return launch(kernels, 2, count, lu, pivots, info, commands);
}

int qa16_metal_quaternion_factor_f32_rows(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> lu,
                                          id<MTLBuffer> pivots, id<MTLBuffer> info, id<MTLCommandBuffer> commands)
{
    return launch(kernels, 1, count, lu, pivots, info, commands);
}

// The SLP (slp 1) takes three further inputs and fits both its right-hand
// sides; SLPn (slp 2) takes the first two of them and fits d alone.
static int launch_fit(const qa16_metal_kernels *kernels, int floats, int slp, int count, id<MTLBuffer> q,
                      id<MTLBuffer> sigma, id<MTLBuffer> lu, id<MTLBuffer> pivots, id<MTLBuffer> info,
                      id<MTLBuffer> normal, id<MTLBuffer> frame, id<MTLBuffer> fm, id<MTLBuffer> a,
                      id<MTLCommandBuffer> commands)
{
    if (count == 0) return 0;
    const size_t real = (size_t)floats * sizeof(float), matrix = (size_t)count * 4 * vr * vr * real;
    if (!kernels || count < 0 || !commands || q.length < matrix || lu.length < matrix ||
        sigma.length < (size_t)count * vr * real || a.length < (size_t)count * (slp == 1 ? 8 : 4) * vr * real ||
        pivots.length < (size_t)count * vr * sizeof(int) || info.length < (size_t)count * sizeof(int) ||
        a == q || a == sigma || a == lu)
        return 1;
    if (slp && (normal.length < (size_t)count * 3 * vr * real || frame.length < (size_t)count * 13 * real ||
                a == normal || a == frame))
        return 1;
    if (slp == 1 && (fm.length < (size_t)count * vr * vr * real || a == fm)) return 1;
    QA16MetalKernels *k = (__bridge QA16MetalKernels *)(void *)kernels;
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    id<MTLComputePipelineState> state[3][2] = {{k->fit32, k->fit}, {k->fit_slp32, k->fit_slp},
                                               {k->fit_slpn32, k->fit_slpn}};
    [pass setComputePipelineState:state[slp][floats - 1]];
    if (slp) {
        [pass setBuffer:normal offset:0 atIndex:6];
        [pass setBuffer:frame offset:0 atIndex:7];
    }
    if (slp == 1) [pass setBuffer:fm offset:0 atIndex:8];
    [pass setBuffer:q offset:0 atIndex:0];
    [pass setBuffer:sigma offset:0 atIndex:1];
    [pass setBuffer:lu offset:0 atIndex:2];
    [pass setBuffer:pivots offset:0 atIndex:3];
    [pass setBuffer:info offset:0 atIndex:4];
    [pass setBuffer:a offset:0 atIndex:5];
    [pass dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(QA16_METAL_FIT, 1, 1)];
    [pass endEncoding];
    return 0;
}

int qa16_metal_lap3dslpn_fit_r64(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> q,
                                 id<MTLBuffer> sigma, id<MTLBuffer> lu, id<MTLBuffer> pivots,
                                 id<MTLBuffer> info, id<MTLBuffer> normal, id<MTLBuffer> frame, id<MTLBuffer> a,
                                 id<MTLCommandBuffer> commands)
{
    return launch_fit(kernels, 2, 2, count, q, sigma, lu, pivots, info, normal, frame, nil, a, commands);
}

int qa16_metal_lap3dslpn_fit_r32(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> q,
                                 id<MTLBuffer> sigma, id<MTLBuffer> lu, id<MTLBuffer> pivots,
                                 id<MTLBuffer> info, id<MTLBuffer> normal, id<MTLBuffer> frame, id<MTLBuffer> a,
                                 id<MTLCommandBuffer> commands)
{
    return launch_fit(kernels, 1, 2, count, q, sigma, lu, pivots, info, normal, frame, nil, a, commands);
}

int qa16_metal_lap3ddlp_fit_r64(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> q,
                                id<MTLBuffer> sigma, id<MTLBuffer> lu, id<MTLBuffer> pivots,
                                id<MTLBuffer> info, id<MTLBuffer> a, id<MTLCommandBuffer> commands)
{
    return launch_fit(kernels, 2, 0, count, q, sigma, lu, pivots, info, nil, nil, nil, a, commands);
}

int qa16_metal_lap3dslp_fit_r64(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> q,
                                id<MTLBuffer> sigma, id<MTLBuffer> lu, id<MTLBuffer> pivots,
                                id<MTLBuffer> info, id<MTLBuffer> normal, id<MTLBuffer> frame,
                                id<MTLBuffer> fm, id<MTLBuffer> a, id<MTLCommandBuffer> commands)
{
    return launch_fit(kernels, 2, 1, count, q, sigma, lu, pivots, info, normal, frame, fm, a, commands);
}

int qa16_metal_lap3ddlp_fit_r32(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> q,
                                id<MTLBuffer> sigma, id<MTLBuffer> lu, id<MTLBuffer> pivots,
                                id<MTLBuffer> info, id<MTLBuffer> a, id<MTLCommandBuffer> commands)
{
    return launch_fit(kernels, 1, 0, count, q, sigma, lu, pivots, info, nil, nil, nil, a, commands);
}

int qa16_metal_lap3dslp_fit_r32(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> q,
                                id<MTLBuffer> sigma, id<MTLBuffer> lu, id<MTLBuffer> pivots,
                                id<MTLBuffer> info, id<MTLBuffer> normal, id<MTLBuffer> frame,
                                id<MTLBuffer> fm, id<MTLBuffer> a, id<MTLCommandBuffer> commands)
{
    return launch_fit(kernels, 1, 1, count, q, sigma, lu, pivots, info, normal, frame, fm, a, commands);
}

// The fit of a pure imaginary right-hand side: the DLP fit's arguments with
// three values a node in place of one.
static int launch_vector_fit(const qa16_metal_kernels *kernels, int floats, int count, id<MTLBuffer> q,
                             id<MTLBuffer> vector, id<MTLBuffer> lu, id<MTLBuffer> pivots, id<MTLBuffer> info,
                             id<MTLBuffer> a, id<MTLCommandBuffer> commands)
{
    if (count == 0) return 0;
    const size_t real = (size_t)floats * sizeof(float), matrix = (size_t)count * 4 * vr * vr * real;
    if (!kernels || count < 0 || !commands || q.length < matrix || lu.length < matrix ||
        vector.length < (size_t)count * 3 * vr * real || a.length < (size_t)count * 4 * vr * real ||
        pivots.length < (size_t)count * vr * sizeof(int) || info.length < (size_t)count * sizeof(int) ||
        a == q || a == vector || a == lu)
        return 1;
    QA16MetalKernels *k = (__bridge QA16MetalKernels *)(void *)kernels;
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:floats == 2 ? k->fit_vector : k->fit_vector32];
    id<MTLBuffer> buffers[] = {q, vector, lu, pivots, info, a};
    for (int i = 0; i < 6; ++i) [pass setBuffer:buffers[i] offset:0 atIndex:i];
    [pass dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(QA16_METAL_FIT, 1, 1)];
    [pass endEncoding];
    return 0;
}

int qa16_metal_vector_fit_r64(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> q, id<MTLBuffer> vector,
                              id<MTLBuffer> lu, id<MTLBuffer> pivots, id<MTLBuffer> info, id<MTLBuffer> a,
                              id<MTLCommandBuffer> commands)
{
    return launch_vector_fit(kernels, 2, count, q, vector, lu, pivots, info, a, commands);
}

int qa16_metal_vector_fit_r32(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> q, id<MTLBuffer> vector,
                              id<MTLBuffer> lu, id<MTLBuffer> pivots, id<MTLBuffer> info, id<MTLBuffer> a,
                              id<MTLCommandBuffer> commands)
{
    return launch_vector_fit(kernels, 1, count, q, vector, lu, pivots, info, a, commands);
}

// A scalar DLP fit's tangential gradient at the nodes and its values on the
// first five GL panels of each edge.
static int launch_fit_trace(const qa16_metal_kernels *kernels, int floats, int count, int order, id<MTLBuffer> frame,
                            id<MTLBuffer> sx, id<MTLBuffer> snx, id<MTLBuffer> boundary, id<MTLBuffer> a,
                            id<MTLBuffer> grad, id<MTLBuffer> edge_values, id<MTLCommandBuffer> commands)
{
    static const int layout[] = {QA16_METAL_PREPARE};
    if (count < 0 || (order != 16 && order != 24)) return 1;
    if (count == 0) return 0;
    const size_t real = (size_t)count * floats * sizeof(float);
    if (!kernels || !commands || frame.length < 13 * real || sx.length < 3 * vr * real ||
        snx.length < 3 * vr * real || boundary.length < 45 * (size_t)order * real || a.length < 4 * vr * real ||
        grad.length < 3 * vr * real || edge_values.length < 15 * (size_t)order * real || grad == a ||
        edge_values == a || grad == sx || grad == snx || grad == edge_values || edge_values == boundary)
        return 1;
    QA16MetalKernels *k = (__bridge QA16MetalKernels *)(void *)kernels;
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:floats == 2 ? k->fit_trace : k->fit_trace32];
    id<MTLBuffer> buffers[] = {frame, sx, snx, boundary, a, grad, edge_values, k->factors};
    for (int i = 0; i < 8; ++i) [pass setBuffer:buffers[i] offset:0 atIndex:i];
    [pass setBytes:&order length:sizeof order atIndex:8];
    [pass dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(layout[0], 1, 1)];
    [pass endEncoding];
    return 0;
}

int qa16_metal_fit_trace_r64(const qa16_metal_kernels *kernels, int count, int order, id<MTLBuffer> frame,
                             id<MTLBuffer> sx, id<MTLBuffer> snx, id<MTLBuffer> boundary, id<MTLBuffer> a,
                             id<MTLBuffer> grad, id<MTLBuffer> edge_values, id<MTLCommandBuffer> commands)
{
    return launch_fit_trace(kernels, 2, count, order, frame, sx, snx, boundary, a, grad, edge_values, commands);
}

int qa16_metal_fit_trace_r32(const qa16_metal_kernels *kernels, int count, int order, id<MTLBuffer> frame,
                             id<MTLBuffer> sx, id<MTLBuffer> snx, id<MTLBuffer> boundary, id<MTLBuffer> a,
                             id<MTLBuffer> grad, id<MTLBuffer> edge_values, id<MTLCommandBuffer> commands)
{
    return launch_fit_trace(kernels, 1, count, order, frame, sx, snx, boundary, a, grad, edge_values, commands);
}

// slp keeps the harmonics through degree 16 and returns fm.
static int launch_prepare(const qa16_metal_kernels *kernels, int floats, int slp, int count, int order,
                          id<MTLBuffer> sx, id<MTLBuffer> sw, id<MTLBuffer> vertices, id<MTLBuffer> edge,
                          id<MTLBuffer> deriv, id<MTLBuffer> frame, id<MTLBuffer> q, id<MTLBuffer> lu,
                          id<MTLBuffer> fm, id<MTLBuffer> local_edge, id<MTLBuffer> local_deriv,
                          id<MTLBuffer> harmonics, id<MTLBuffer> info, id<MTLCommandBuffer> commands)
{
    static const int layout[] = {QA16_METAL_PREPARE};
    if (count < 0 || (order != 16 && order != 24)) return 1;
    if (count == 0) return 0;
    const int rows = 3 * order;
    const size_t real = (size_t)count * floats * sizeof(float), matrix = 4 * vr * vr * real;
    if (!kernels || !commands || sx.length < 3 * vr * real || sw.length < vr * real || vertices.length < 9 * real ||
        edge.length < 3 * rows * real || deriv.length < 3 * rows * real || frame.length < 13 * real ||
        q.length < matrix || lu.length < matrix || local_edge.length < 3 * rows * real ||
        local_deriv.length < 3 * rows * real || harmonics.length < (slp ? slp_modes : 256) * rows * real ||
        info.length < (size_t)count * sizeof(int) || q == lu || (slp && (fm.length < vr * vr * real || fm == q || fm == lu)))
        return 1;
    QA16MetalKernels *k = (__bridge QA16MetalKernels *)(void *)kernels;
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:floats == 2 ? k->prepare : k->prepare32];
    id<MTLBuffer> buffers[] = {sx, sw, vertices, edge, deriv, frame, q, lu, local_edge, local_deriv, harmonics,
                               info, k->factors};
    for (int i = 0; i < 13; ++i) [pass setBuffer:buffers[i] offset:0 atIndex:i];
    const int call[] = {rows, slp};
    [pass setBytes:call length:sizeof call atIndex:13];
    // Without slp the kernel leaves its last buffer alone.
    [pass setBuffer:slp ? fm : q offset:0 atIndex:14];
    [pass dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(layout[0], 1, 1)];
    [pass endEncoding];
    return 0;
}

int qa16_metal_lap3ddlp_precompute_r64(const qa16_metal_kernels *kernels, int count, int order,
                                       id<MTLBuffer> sx, id<MTLBuffer> sw, id<MTLBuffer> vertices,
                                       id<MTLBuffer> edge, id<MTLBuffer> deriv, id<MTLBuffer> frame,
                                       id<MTLBuffer> q, id<MTLBuffer> lu, id<MTLBuffer> local_edge,
                                       id<MTLBuffer> local_deriv, id<MTLBuffer> harmonics, id<MTLBuffer> info,
                                       id<MTLCommandBuffer> commands)
{
    return launch_prepare(kernels, 2, 0, count, order, sx, sw, vertices, edge, deriv, frame, q, lu, nil, local_edge,
                          local_deriv, harmonics, info, commands);
}

int qa16_metal_lap3dslp_precompute_r64(const qa16_metal_kernels *kernels, int count, int order,
                                       id<MTLBuffer> sx, id<MTLBuffer> sw, id<MTLBuffer> vertices,
                                       id<MTLBuffer> edge, id<MTLBuffer> deriv, id<MTLBuffer> frame,
                                       id<MTLBuffer> q, id<MTLBuffer> lu, id<MTLBuffer> fm,
                                       id<MTLBuffer> local_edge, id<MTLBuffer> local_deriv,
                                       id<MTLBuffer> harmonics, id<MTLBuffer> info, id<MTLCommandBuffer> commands)
{
    return launch_prepare(kernels, 2, 1, count, order, sx, sw, vertices, edge, deriv, frame, q, lu, fm, local_edge,
                          local_deriv, harmonics, info, commands);
}

int qa16_metal_lap3ddlp_precompute_r32(const qa16_metal_kernels *kernels, int count, int order,
                                       id<MTLBuffer> sx, id<MTLBuffer> sw, id<MTLBuffer> vertices,
                                       id<MTLBuffer> edge, id<MTLBuffer> deriv, id<MTLBuffer> frame,
                                       id<MTLBuffer> q, id<MTLBuffer> lu, id<MTLBuffer> local_edge,
                                       id<MTLBuffer> local_deriv, id<MTLBuffer> harmonics, id<MTLBuffer> info,
                                       id<MTLCommandBuffer> commands)
{
    return launch_prepare(kernels, 1, 0, count, order, sx, sw, vertices, edge, deriv, frame, q, lu, nil, local_edge,
                          local_deriv, harmonics, info, commands);
}

int qa16_metal_lap3dslp_precompute_r32(const qa16_metal_kernels *kernels, int count, int order,
                                       id<MTLBuffer> sx, id<MTLBuffer> sw, id<MTLBuffer> vertices,
                                       id<MTLBuffer> edge, id<MTLBuffer> deriv, id<MTLBuffer> frame,
                                       id<MTLBuffer> q, id<MTLBuffer> lu, id<MTLBuffer> fm,
                                       id<MTLBuffer> local_edge, id<MTLBuffer> local_deriv,
                                       id<MTLBuffer> harmonics, id<MTLBuffer> info, id<MTLCommandBuffer> commands)
{
    return launch_prepare(kernels, 1, 1, count, order, sx, sw, vertices, edge, deriv, frame, q, lu, fm, local_edge,
                          local_deriv, harmonics, info, commands);
}

static int launch_targets(const qa16_metal_kernels *kernels, int floats, int count, id<MTLBuffer> offsets,
                          id<MTLBuffer> frame, id<MTLBuffer> tx, id<MTLBuffer> local_tx,
                          id<MTLCommandBuffer> commands)
{
    static const int layout[] = {QA16_METAL_PREPARE};
    if (count < 0) return 1;
    if (count == 0) return 0;
    if (!kernels || !commands || offsets.length < ((size_t)count + 1) * sizeof(int) ||
        frame.length < (size_t)count * 13 * floats * sizeof(float) || !tx || !local_tx || tx == local_tx)
        return 1;
    QA16MetalKernels *k = (__bridge QA16MetalKernels *)(void *)kernels;
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:floats == 2 ? k->local_targets : k->local_targets32];
    [pass setBuffer:offsets offset:0 atIndex:0];
    [pass setBuffer:frame offset:0 atIndex:1];
    [pass setBuffer:tx offset:0 atIndex:2];
    [pass setBuffer:local_tx offset:0 atIndex:3];
    [pass dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(layout[1], 1, 1)];
    [pass endEncoding];
    return 0;
}

int qa16_metal_local_targets_r64(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> offsets,
                                 id<MTLBuffer> frame, id<MTLBuffer> tx, id<MTLBuffer> local_tx,
                                 id<MTLCommandBuffer> commands)
{
    return launch_targets(kernels, 2, count, offsets, frame, tx, local_tx, commands);
}

int qa16_metal_local_targets_r32(const qa16_metal_kernels *kernels, int count, id<MTLBuffer> offsets,
                                 id<MTLBuffer> frame, id<MTLBuffer> tx, id<MTLBuffer> local_tx,
                                 id<MTLCommandBuffer> commands)
{
    return launch_targets(kernels, 1, count, offsets, frame, tx, local_tx, commands);
}

static int create_fused(const qa16_metal_kernels *kernels, qa16_metal_fused_plan **plan, int patches, int order,
                        const int *counts, int slp)
{
    static const int layout[2][3] = {{QA16_METAL_FUSED_R32}, {QA16_METAL_FUSED}};
    if (!plan) return 1;
    *plan = NULL;
    if (!kernels || patches < 0 || (order != 16 && order != 24) || (patches && !counts)) return 1;
    QA16MetalFusedPlan *p = [QA16MetalFusedPlan new];
    p->kernels = (__bridge QA16MetalKernels *)(void *)kernels;
    p->patches = patches;
    p->order = order;
    p->layer = slp;
    id<MTLDevice> device = p->kernels->fused.device;
    p->offsets = [device newBufferWithLength:((size_t)patches + 1) * sizeof(int) options:MTLResourceStorageModeShared];
    if (!p->offsets) return 2;
    int *offsets = p->offsets.contents;
    offsets[0] = 0;
    for (int i = 0; i < patches; ++i) {
        if (counts[i] < 0 || counts[i] > INT_MAX - offsets[i]) return 1;
        offsets[i + 1] = offsets[i] + counts[i];
    }
    p->pairs = offsets[patches];
    if (p->pairs) {
        // One workspace serves either precision: the larger of the two needs.
        size_t bytes = 0;
        for (int floats = 1; floats <= 2; ++floats) {
            const int *l = layout[floats - 1];
            const size_t chunk = patches < l[2] ? patches : l[2];
            // The FP32 kernel also keeps the patch's edge harmonics, repacked.
            const size_t need = chunk * (p->kernels->stride[slp] +
                                         l[1] * (slp == 1 ? slp_grad : slp == 2 ? slpn_fields : groups * 32) +
                                         (floats == 1 ? (slp == 1 ? slp_modes : 256) * 3 * order : 0)) * floats *
                                sizeof(float);
            if (need > bytes) bytes = need;
        }
        p->work = [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!p->work) return 2;
    }
    *plan = (qa16_metal_fused_plan *)(__bridge_retained void *)p;
    return 0;
}

int qa16_metal_fused_create(const qa16_metal_kernels *kernels, qa16_metal_fused_plan **plan, int patches, int order,
                            const int *counts)
{
    return create_fused(kernels, plan, patches, order, counts, 0);
}

int qa16_metal_slp_fused_create(const qa16_metal_kernels *kernels, qa16_metal_fused_plan **plan, int patches,
                                int order, const int *counts)
{
    return create_fused(kernels, plan, patches, order, counts, 1);
}

int qa16_metal_slpn_fused_create(const qa16_metal_kernels *kernels, qa16_metal_fused_plan **plan, int patches,
                                 int order, const int *counts)
{
    return create_fused(kernels, plan, patches, order, counts, 2);
}

int qa16_metal_fused_bind_cubic(qa16_metal_fused_plan *plan, id<MTLBuffer> slot, id<MTLBuffer> weights)
{
    if (!plan || !slot != !weights) return 1;
    QA16MetalFusedPlan *p = (__bridge QA16MetalFusedPlan *)(void *)plan;
    if (p->layer) return 1;
    p->slot = slot;
    p->cubic = weights;
    return 0;
}

int qa16_metal_fused_destroy(qa16_metal_fused_plan *plan)
{
    if (plan) (void)(__bridge_transfer QA16MetalFusedPlan *)(void *)plan;
    return 0;
}

// The plan's layer must be the call's. SLPn (slp 2) takes no edge geometry:
// g1 is its fields, four a node, gas its four linear terms, and g3 is nil.
static int launch_fused(const qa16_metal_fused_plan *plan, int floats, int slp, id<MTLBuffer> tx,
                        id<MTLBuffer> sxbd, id<MTLBuffer> dsxbd, id<MTLBuffer> harmonics, id<MTLBuffer> a,
                        id<MTLBuffer> g1, id<MTLBuffer> g3, id<MTLBuffer> gas, id<MTLBuffer> f0,
                        id<MTLCommandBuffer> commands)
{
    static const int layouts[2][3] = {{QA16_METAL_FUSED_R32}, {QA16_METAL_FUSED}};
    if (!plan) return 1;
    QA16MetalFusedPlan *p = (__bridge QA16MetalFusedPlan *)(void *)plan;
    if (p->layer != slp) return 1;
    if (!p->pairs) return 0;
    const int rows = 3 * p->order, *layout = layouts[floats - 1], parts = slp == 2 ? 4 : 1;
    const size_t real = (size_t)floats * sizeof(float), patches = (size_t)p->patches, pairs = (size_t)p->pairs;
    if (!commands || tx.length < pairs * 3 * real || harmonics.length < patches * (slp == 1 ? slp_modes : 256) * rows * real ||
        a.length < patches * (slp == 1 ? 8 : 4) * vr * real || g1.length < pairs * parts * rows * real ||
        gas.length < pairs * parts * real || (f0 && f0.length < pairs * 3 * rows * real))
        return 1;
    if (slp != 2 && (sxbd.length < patches * 3 * rows * real || dsxbd.length < patches * 3 * rows * real ||
                     g3.length < pairs * rows * real))
        return 1;
    QA16MetalKernels *k = p->kernels;
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    id<MTLComputePipelineState> state[3][2] = {{k->fused32, k->fused}, {k->fused_slp32, k->fused_slp},
                                               {k->fused_slpn32, k->fused_slpn}};
    [pass setComputePipelineState:state[slp][floats - 1]];
    id<MTLBuffer> buffers[] = {k->groups[slp], k->ranges[slp], k->weights[slp], k->recurrence, p->offsets, tx, sxbd,
                               dsxbd, harmonics, a, p->work, g1, g3, gas};
    for (int i = 0; i < 14; ++i)
        if (buffers[i]) [pass setBuffer:buffers[i] offset:0 atIndex:i];
    // Without f0 the DLP and SLP kernels leave their last buffer alone.
    if (slp != 2) [pass setBuffer:f0 ? f0 : gas offset:0 atIndex:15];
    // Each dispatch reuses the workspace; the dispatches of a pass run in order.
    for (int first = 0; first < p->patches; first += layout[2]) {
        const int call[] = {first, rows, k->stride[slp], f0 != nil};
        const int count = p->patches - first < layout[2] ? p->patches - first : layout[2];
        [pass setBytes:call length:sizeof call atIndex:14];
        [pass dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(layout[0], 1, 1)];
    }
    [pass endEncoding];
    return 0;
}

// DLPn on a DLP plan: the DLP's tables, workspace and dispatches, and the
// edge gradients of a dispatch's patches, 3*255*rows pairs or 768*rows floats
// each, in a workspace made on the first call for either precision.
static int launch_dlpn(const qa16_metal_fused_plan *plan, int floats, id<MTLBuffer> tx, id<MTLBuffer> sx,
                       id<MTLBuffer> ds, id<MTLBuffer> h, id<MTLBuffer> a, id<MTLBuffer> field, id<MTLBuffer> dot,
                       id<MTLBuffer> linear, id<MTLCommandBuffer> commands)
{
    static const int layouts[2][3] = {{QA16_METAL_FUSED_R32}, {QA16_METAL_FUSED}};
    if (!plan) return 1;
    QA16MetalFusedPlan *p = (__bridge QA16MetalFusedPlan *)(void *)plan;
    if (p->layer) return 1;
    if (!p->pairs) return 0;
    const int rows = 3 * p->order, *layout = layouts[floats - 1];
    const size_t real = (size_t)floats * sizeof(float), patches = (size_t)p->patches, pairs = (size_t)p->pairs;
    if (!commands || tx.length < pairs * 3 * real || sx.length < patches * 3 * rows * real ||
        ds.length < patches * 3 * rows * real || h.length < patches * 256 * rows * real ||
        a.length < patches * 4 * vr * real || field.length < pairs * 3 * rows * real ||
        dot.length < pairs * 3 * rows * real || linear.length < pairs * 16 * real ||
        (p->slot && p->slot.length < pairs * 3 * sizeof(int)))
        return 1;
    QA16MetalKernels *k = p->kernels;
    if (!p->gradient) {
        size_t chunk = 0;
        for (int i = 0; i < 2; ++i)
            if ((size_t)layouts[i][2] > chunk) chunk = (size_t)layouts[i][2];
        if (patches < chunk) chunk = patches;
        p->gradient = [k->fused.device newBufferWithLength:chunk * 3 * 255 * rows * 2 * sizeof(float)
                                                   options:MTLResourceStorageModePrivate];
        if (!p->gradient) return 2;
    }
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:floats == 1 ? k->fused_dlpn32 : k->fused_dlpn];
    id<MTLBuffer> buffers[] = {k->groups[0], k->ranges[0], k->weights[0], k->recurrence, p->offsets, tx, sx, ds, h,
                               a, p->work, field, dot, linear};
    for (int i = 0; i < 14; ++i) [pass setBuffer:buffers[i] offset:0 atIndex:i];
    [pass setBuffer:k->gradients offset:0 atIndex:15];
    [pass setBuffer:p->gradient offset:0 atIndex:16];
    // Without a projection the kernel reads neither of these.
    [pass setBuffer:p->slot ? p->slot : p->offsets offset:0 atIndex:17];
    [pass setBuffer:p->slot ? p->cubic : p->offsets offset:0 atIndex:18];
    for (int first = 0; first < p->patches; first += layout[2]) {
        const int call[] = {first, rows, k->stride[0], p->slot != nil};
        const int count = p->patches - first < layout[2] ? p->patches - first : layout[2];
        [pass setBytes:call length:sizeof call atIndex:14];
        [pass dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(layout[0], 1, 1)];
    }
    [pass endEncoding];
    return 0;
}

// Four fits on an SLPn plan, combined target by target: once (joint 0), or
// with fits 0, 1 and 2 projected alone too (joint 1). A dispatch takes a
// quarter of the SLPn's patches, and its workspace, made on the first call
// and enlarged when a later one needs more, holds for each of them the four
// contracted fits, the rows of a pass for each output and, in FP32, the
// packed edge harmonics.
static int launch_combine(const qa16_metal_fused_plan *plan, int floats, int joint, id<MTLBuffer> tx,
                          id<MTLBuffer> h, id<MTLBuffer> a, id<MTLBuffer> factors, id<MTLBuffer> field,
                          id<MTLBuffer> linear, id<MTLCommandBuffer> commands)
{
    static const int layouts[2][3] = {{QA16_METAL_FUSED_R32}, {QA16_METAL_FUSED}};
    if (!plan) return 1;
    QA16MetalFusedPlan *p = (__bridge QA16MetalFusedPlan *)(void *)plan;
    if (p->layer != 2) return 1;
    if (!p->pairs) return 0;
    const int rows = 3 * p->order, *layout = layouts[floats - 1], sets = joint ? 4 : 1;
    const int step = layout[2] / 4 > 0 ? layout[2] / 4 : 1;
    const size_t real = (size_t)floats * sizeof(float), patches = (size_t)p->patches, pairs = (size_t)p->pairs;
    if (!commands || tx.length < pairs * 3 * real || h.length < patches * 256 * rows * real ||
        a.length < 4 * patches * 4 * vr * real || factors.length < pairs * 4 * real ||
        field.length < sets * pairs * 4 * rows * real || linear.length < sets * pairs * 4 * real ||
        field == linear || field == a || linear == a || field == factors || linear == factors)
        return 1;
    QA16MetalKernels *k = p->kernels;
    const size_t chunk = patches < (size_t)step ? patches : (size_t)step;
    const size_t need = chunk * (4 * (size_t)k->stride[2] + (size_t)sets * layout[1] * slpn_fields +
                                 (floats == 1 ? 256 * rows : 0)) * real;
    if (p->combine.length < need) {
        p->combine = [k->fused.device newBufferWithLength:need options:MTLResourceStorageModePrivate];
        if (!p->combine) return 2;
    }
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    id<MTLComputePipelineState> state[2][2] = {{k->fused_combine32, k->fused_combine},
                                               {k->fused_components32, k->fused_components}};
    [pass setComputePipelineState:state[joint][floats - 1]];
    id<MTLBuffer> buffers[] = {k->groups[2], k->ranges[2], k->weights[2], k->recurrence, p->offsets, tx, nil, nil, h,
                               a, p->combine, field, factors, linear};
    for (int i = 0; i < 14; ++i)
        if (buffers[i]) [pass setBuffer:buffers[i] offset:0 atIndex:i];
    for (int first = 0; first < p->patches; first += step) {
        const int call[] = {first, rows, k->stride[2], p->patches, p->pairs};
        const int count = p->patches - first < step ? p->patches - first : step;
        [pass setBytes:call length:sizeof call atIndex:14];
        [pass dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(layout[0], 1, 1)];
    }
    [pass endEncoding];
    return 0;
}

int qa16_metal_combine_fused_r64(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> h,
                                 id<MTLBuffer> a, id<MTLBuffer> factors, id<MTLBuffer> field, id<MTLBuffer> linear,
                                 id<MTLCommandBuffer> commands)
{
    return launch_combine(plan, 2, 0, tx, h, a, factors, field, linear, commands);
}

int qa16_metal_combine_fused_r32(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> h,
                                 id<MTLBuffer> a, id<MTLBuffer> factors, id<MTLBuffer> field, id<MTLBuffer> linear,
                                 id<MTLCommandBuffer> commands)
{
    return launch_combine(plan, 1, 0, tx, h, a, factors, field, linear, commands);
}

int qa16_metal_combine_components_r64(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> h,
                                      id<MTLBuffer> a, id<MTLBuffer> factors, id<MTLBuffer> field,
                                      id<MTLBuffer> linear, id<MTLCommandBuffer> commands)
{
    return launch_combine(plan, 2, 1, tx, h, a, factors, field, linear, commands);
}

int qa16_metal_combine_components_r32(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> h,
                                      id<MTLBuffer> a, id<MTLBuffer> factors, id<MTLBuffer> field,
                                      id<MTLBuffer> linear, id<MTLCommandBuffer> commands)
{
    return launch_combine(plan, 1, 1, tx, h, a, factors, field, linear, commands);
}

int qa16_metal_lap3ddlpn_fused_r64(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> sx,
                                   id<MTLBuffer> ds, id<MTLBuffer> h, id<MTLBuffer> a, id<MTLBuffer> field,
                                   id<MTLBuffer> dot, id<MTLBuffer> linear, id<MTLCommandBuffer> commands)
{
    return launch_dlpn(plan, 2, tx, sx, ds, h, a, field, dot, linear, commands);
}

int qa16_metal_lap3ddlpn_fused_r32(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> sx,
                                   id<MTLBuffer> ds, id<MTLBuffer> h, id<MTLBuffer> a, id<MTLBuffer> field,
                                   id<MTLBuffer> dot, id<MTLBuffer> linear, id<MTLCommandBuffer> commands)
{
    return launch_dlpn(plan, 1, tx, sx, ds, h, a, field, dot, linear, commands);
}

int qa16_metal_lap3dslpn_fused_r64(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> harmonics,
                                   id<MTLBuffer> a, id<MTLBuffer> fields, id<MTLBuffer> linear,
                                   id<MTLCommandBuffer> commands)
{
    return launch_fused(plan, 2, 2, tx, nil, nil, harmonics, a, fields, nil, linear, nil, commands);
}

int qa16_metal_lap3dslpn_fused_r32(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> harmonics,
                                   id<MTLBuffer> a, id<MTLBuffer> fields, id<MTLBuffer> linear,
                                   id<MTLCommandBuffer> commands)
{
    return launch_fused(plan, 1, 2, tx, nil, nil, harmonics, a, fields, nil, linear, nil, commands);
}

int qa16_metal_lap3ddlp_fused_r64(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> sxbd,
                                  id<MTLBuffer> dsxbd, id<MTLBuffer> harmonics, id<MTLBuffer> a, id<MTLBuffer> g1,
                                  id<MTLBuffer> g3, id<MTLBuffer> gas, id<MTLBuffer> f0,
                                  id<MTLCommandBuffer> commands)
{
    return launch_fused(plan, 2, 0, tx, sxbd, dsxbd, harmonics, a, g1, g3, gas, f0, commands);
}

int qa16_metal_lap3dslp_fused_r64(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> sxbd,
                                  id<MTLBuffer> dsxbd, id<MTLBuffer> harmonics, id<MTLBuffer> a, id<MTLBuffer> g1,
                                  id<MTLBuffer> g3, id<MTLBuffer> gas, id<MTLBuffer> f0,
                                  id<MTLCommandBuffer> commands)
{
    return launch_fused(plan, 2, 1, tx, sxbd, dsxbd, harmonics, a, g1, g3, gas, f0, commands);
}

int qa16_metal_lap3ddlp_fused_r32(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> sxbd,
                                  id<MTLBuffer> dsxbd, id<MTLBuffer> harmonics, id<MTLBuffer> a, id<MTLBuffer> g1,
                                  id<MTLBuffer> g3, id<MTLBuffer> gas, id<MTLBuffer> f0,
                                  id<MTLCommandBuffer> commands)
{
    return launch_fused(plan, 1, 0, tx, sxbd, dsxbd, harmonics, a, g1, g3, gas, f0, commands);
}

int qa16_metal_lap3dslp_fused_r32(const qa16_metal_fused_plan *plan, id<MTLBuffer> tx, id<MTLBuffer> sxbd,
                                  id<MTLBuffer> dsxbd, id<MTLBuffer> harmonics, id<MTLBuffer> a, id<MTLBuffer> g1,
                                  id<MTLBuffer> g3, id<MTLBuffer> gas, id<MTLBuffer> f0,
                                  id<MTLCommandBuffer> commands)
{
    return launch_fused(plan, 1, 1, tx, sxbd, dsxbd, harmonics, a, g1, g3, gas, f0, commands);
}

@interface QA16MetalBackwardPlan : NSObject {
@public
    QA16MetalKernels *kernels;
    int patches, order, pairs, layer, most, held; // most patches and targets a call takes
    // A call's coefficients and moments, the basis at the nodes and the
    // patches' fits of it.
    id<MTLBuffer> offsets, coefficients, moments, values, inverse, fits;
}
@end

@implementation QA16MetalBackwardPlan
@end

static id<MTLComputePipelineState> backward_state(QA16MetalKernels *k, NSString *name, int threads)
{
    NSError *error = nil;
    id<MTLComputePipelineState> state =
        [k->fused.device newComputePipelineStateWithFunction:[k->library newFunctionWithName:name] error:&error];
    if (state && (int)state.maxTotalThreadsPerThreadgroup >= threads) return state;
    NSLog(@"quatapprox16 Metal %@: %@", name, error ? error.localizedDescription : @"threadgroup too large");
    return nil;
}

// count doubles as float pairs.
static id<MTLBuffer> pairs(id<MTLDevice> device, const double *x, size_t count)
{
    id<MTLBuffer> buffer = [device newBufferWithLength:2 * count * sizeof(float) options:MTLResourceStorageModeShared];
    float *t = buffer.contents;
    for (size_t i = 0; t && i < count; ++i) {
        t[2 * i] = (float)x[i];
        t[2 * i + 1] = (float)(x[i] - t[2 * i]);
    }
    return buffer;
}

int qa16_metal_backward_create(const qa16_metal_kernels *kernels, qa16_metal_backward_plan **plan, int layer,
                               int patches, int order, const int *counts, int most, int held, const double *values,
                               const double *inverse)
{
    static const int layout[] = {QA16_METAL_BACKWARD}, solve[] = {QA16_METAL_MODES};
    // SLPn takes the DLP's moments and DLPn the DLP's fits.
    static NSString *const name[][4] = {
        {@"backward_coefficients_dlp", @"backward_moments_dlp", @"backward_fits_dlp", @"backward_rows_dlp"},
        {@"backward_coefficients_slp", @"backward_moments_slp", @"backward_fits_slp", @"backward_rows_slp"},
        {@"backward_coefficients_dlp", @"backward_moments_dlp", @"backward_fits_slpn", @"backward_rows_slpn"},
        {@"backward_coefficients_dlpn", @"backward_moments_dlpn", @"backward_fits_dlp", @"backward_rows_dlpn"}};
    if (!plan) return 1;
    *plan = NULL;
    if (!kernels || layer < 0 || layer > 3 || patches < 0 || (order != 16 && order != 24) || (patches && !counts) ||
        most < 1 || held < 0 || !values || !inverse)
        return 1;
    QA16MetalKernels *k = (__bridge QA16MetalKernels *)(void *)kernels;
    id<MTLDevice> device = k->fused.device;
    const int slp = layer == QA16_BACKWARD_SLP;
    if (!k->back_terms[slp] && backward_tables(k, device, slp)) return 2;
    if (!k->back_gradient) {
        k->back_gradient = [device newBufferWithLength:2 * 256 * 3 * sizeof(Weight) options:MTLResourceStorageModeShared];
        if (!k->back_gradient) return 2;
        displacement_gradients(k->back_gradient.contents);
    }
    if (!k->coefficients[layer]) k->coefficients[layer] = backward_state(k, name[layer][0], layout[0]);
    if (!k->moments[layer]) k->moments[layer] = backward_state(k, name[layer][1], layout[1]);
    if (!k->mode_fits[layer]) k->mode_fits[layer] = backward_state(k, name[layer][2], solve[0]);
    if (!k->mode_rows[layer]) k->mode_rows[layer] = backward_state(k, name[layer][3], layout[2]);
    if (!k->coefficients[layer] || !k->moments[layer] || !k->mode_fits[layer] || !k->mode_rows[layer]) return 2;
    QA16MetalBackwardPlan *p = [QA16MetalBackwardPlan new];
    p->kernels = k;
    p->patches = patches;
    p->order = order;
    p->layer = layer;
    p->most = most < patches ? most : patches;
    p->held = held;
    p->offsets = [device newBufferWithLength:((size_t)patches + 1) * sizeof(int) options:MTLResourceStorageModeShared];
    if (!p->offsets) return 2;
    int *offsets = p->offsets.contents;
    offsets[0] = 0;
    for (int i = 0; i < patches; ++i) {
        if (counts[i] < 0 || counts[i] > INT_MAX - offsets[i]) return 1;
        offsets[i + 1] = offsets[i] + counts[i];
    }
    p->pairs = offsets[patches];
    if (p->pairs && held) {
        const size_t copies = layer == QA16_BACKWARD_DLPN ? 4 : 1, fits = slp ? 2 : 1, real = 2 * sizeof(float);
        p->coefficients = [device newBufferWithLength:(size_t)held * copies * fits * 8 * coefficients * real
                                              options:MTLResourceStorageModePrivate];
        p->moments = [device newBufferWithLength:(size_t)held * copies * fits * 4 * vr * real
                                         options:MTLResourceStorageModePrivate];
        p->fits = [device newBufferWithLength:(size_t)p->most * fits * 4 * vr * vr * real options:MTLResourceStorageModePrivate];
        p->values = pairs(device, values, vr * vr);
        p->inverse = pairs(device, inverse, vr * vr);
        if (!p->coefficients || !p->moments || !p->fits || !p->values || !p->inverse) return 2;
    }
    *plan = (qa16_metal_backward_plan *)(__bridge_retained void *)p;
    return 0;
}

int qa16_metal_backward_destroy(qa16_metal_backward_plan *plan)
{
    if (plan) (void)(__bridge_transfer QA16MetalBackwardPlan *)(void *)plan;
    return 0;
}

int qa16_metal_backward_rows_r64(const qa16_metal_backward_plan *plan, int first, int count, id<MTLBuffer> tx,
                                 id<MTLBuffer> harmonics, id<MTLBuffer> weights, id<MTLBuffer> linear,
                                 id<MTLBuffer> lu, id<MTLBuffer> pivots, id<MTLBuffer> normal, id<MTLBuffer> frame,
                                 id<MTLBuffer> fm, id<MTLBuffer> result, id<MTLCommandBuffer> commands)
{
    static const int layout[] = {QA16_METAL_BACKWARD}, threads[] = {QA16_METAL_MODES};
    if (!plan) return 1;
    QA16MetalBackwardPlan *p = (__bridge QA16MetalBackwardPlan *)(void *)plan;
    if (first < 0 || count < 0 || count > p->patches - first || count > p->most) return 1;
    const int *offsets = p->offsets.contents, rows = 3 * p->order;
    const size_t here = (size_t)(offsets[first + count] - offsets[first]);
    if (!here) return 0;
    const int slp = p->layer == QA16_BACKWARD_SLP;
    const bool rotated = slp || p->layer == QA16_BACKWARD_SLPN;
    const size_t real = 2 * sizeof(float), patches = (size_t)p->patches, sets = p->layer == QA16_BACKWARD_DLPN ? 4 : slp ? 2 : 1,
                 parts = p->layer == QA16_BACKWARD_DLPN ? 4 : p->layer == QA16_BACKWARD_SLPN ? 3 : 1;
    if (!commands || here > (size_t)p->held || tx.length < 3 * (size_t)p->pairs * real ||
        harmonics.length < patches * (slp ? slp_modes : 256) * rows * real || weights.length < 3 * rows * sets * here * real ||
        linear.length < 4 * sets * here * real || lu.length < patches * 4 * vr * vr * real ||
        pivots.length < patches * vr * sizeof(int) || result.length < here * parts * vr * real ||
        (rotated && (normal.length < patches * 3 * vr * real || frame.length < patches * 13 * real)) ||
        (slp && fm.length < patches * vr * vr * real))
        return 1;
    QA16MetalKernels *k = p->kernels;
    const int call[] = {first, rows, offsets[first], count};
    const MTLSize targets = MTLSizeMake(here, 1, 1);
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:k->coefficients[p->layer]];
    id<MTLBuffer> edge[] = {k->back_edge_ranges[slp], k->back_edge[slp], p->offsets, harmonics, weights, linear,
                            p->coefficients};
    for (int i = 0; i < 7; ++i) [pass setBuffer:edge[i] offset:0 atIndex:i];
    [pass setBytes:call length:sizeof call atIndex:7];
    [pass dispatchThreadgroups:targets threadsPerThreadgroup:MTLSizeMake(layout[0], 1, 1)];
    [pass setComputePipelineState:k->moments[p->layer]];
    id<MTLBuffer> translation[] = {k->back_slices[slp], k->back_terms[slp], k->back_order[slp], k->recurrence,
                                   k->back_gradient, tx, p->coefficients, p->moments};
    for (int i = 0; i < 8; ++i) [pass setBuffer:translation[i] offset:0 atIndex:i];
    [pass setBytes:call length:sizeof call atIndex:8];
    [pass dispatchThreadgroups:targets threadsPerThreadgroup:MTLSizeMake(layout[1], 1, 1)];
    // A layer without the normals or fm does not read what stands in for them.
    [pass setComputePipelineState:k->mode_fits[p->layer]];
    id<MTLBuffer> fit[] = {p->values, lu, pivots, rotated ? normal : lu, rotated ? frame : lu, slp ? fm : lu, p->fits};
    for (int i = 0; i < 7; ++i) [pass setBuffer:fit[i] offset:0 atIndex:i];
    [pass setBytes:call length:sizeof call atIndex:7];
    [pass dispatchThreadgroups:MTLSizeMake(count, (vr + threads[1] - 1) / threads[1], 1)
         threadsPerThreadgroup:MTLSizeMake(threads[0], 1, 1)];
    [pass setComputePipelineState:k->mode_rows[p->layer]];
    id<MTLBuffer> row[] = {p->offsets, p->moments, p->fits, p->inverse, result};
    for (int i = 0; i < 5; ++i) [pass setBuffer:row[i] offset:0 atIndex:i];
    [pass setBytes:call length:sizeof call atIndex:5];
    [pass dispatchThreadgroups:targets threadsPerThreadgroup:MTLSizeMake(layout[2], 1, 1)];
    [pass endEncoding];
    return 0;
}
