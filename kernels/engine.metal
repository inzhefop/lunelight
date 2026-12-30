// The fast forward pass. Weights are int4 / int4 + int2 / int8 tiles (src/model/quant.h), activations are int8 with one
// scale per 64 values, and the products run on the Neural Accelerators.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "engine_types.h"
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int kTileOut = 32, kTileIn = 64;
constant constexpr float kEps = 1e-6f;

// How a cooperative destination tile is spread over the 32 lanes: vectors of 4 adjacent columns. This is what the M5 does,
// not something Metal promises; the test engine_lane_layout checks it.
struct Lane {
    uint row, col;
    explicit Lane(uint lane) : row(((lane >> 1) & 3) | ((lane >> 4) << 2)), col((lane & 1) * 4 + ((lane >> 3) & 1) * 8) {}
};
template <int N> inline int vector_row(int j) { return (j & 1) * 8 + j / (N / 8) * 16; }
template <int N> inline int vector_col(int j) { return (j / 2 % (N / 16)) * 16; }
// Values of one row live in the 4 lanes that differ in bits 0 and 3.
inline float row_max(float v) { v = max(v, simd_shuffle_xor(v, 1)); return max(v, simd_shuffle_xor(v, 8)); }
inline float row_sum(float v) { v += simd_shuffle_xor(v, 1); return v + simd_shuffle_xor(v, 8); }

template <int M, int Bits, int Q>
inline void accumulate(device int8_t* x, device const float* xs, device uchar* tile, int in, Lane at, thread float4 (&total)[Q]) {
    constexpr auto desc = matmul2d_descriptor(M, kTileOut, kTileIn, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    using XT = tensor<device int8_t, extents<int, kTileIn, M>, tensor_inline>;
    using W4 = tensor<device int4b_format, extents<int, kTileIn, kTileOut>, tensor_inline>;
    using W2 = tensor<device int2b_format, extents<int, kTileIn, kTileOut>, tensor_inline>;
    using W8 = tensor<device int8_t, extents<int, kTileIn, kTileOut>, tensor_inline>;
    using WT = conditional_t<Bits == 8, W8, W4>;
    const array<int, 2> stride{1, kTileIn};
    XT X(x, extents<int, kTileIn, M>(), array<int, 2>{1, in});
    WT W((typename WT::data_handle_type)tile, extents<int, kTileIn, kTileOut>(), stride);
    auto acc = op.template get_destination_cooperative_tensor<XT, WT, int>();
    op.run(X, W, acc);
    if constexpr (Bits == 6) {
        W2 L(tile + kTileOut * kTileIn / 2, extents<int, kTileIn, kTileOut>(), stride);
        auto low = op.template get_destination_cooperative_tensor<XT, W2, int>();
        op.run(X, L, low);
        #pragma clang loop unroll(full)
        for (int i = 0; i < Q * 4; ++i) acc[i] = acc[i] * 4 + low[i];
    }
    device const half4* s = (device const half4*)(tile + kTileOut * Bits * 8 + at.col * 2);
    #pragma clang loop unroll(full)
    for (int j = 0; j < Q; ++j) {
        const float4 v = float4(acc[j * 4], acc[j * 4 + 1], acc[j * 4 + 2], acc[j * 4 + 3]);
        total[j] += v * (float4(s[vector_col<kTileOut>(j) / 4]) * xs[at.row + vector_row<kTileOut>(j)]);
    }
}

// Work is split over the inputs too: a threadgroup's simdgroups each take a share of the tiles, and their sums meet in
// threadgroup memory. Few long-running simdgroups would mostly wait for memory.
template <int Q>
inline void combine(thread float4 (&total)[Q], threadgroup float4* shared, uint sg, uint nsg, uint lane) {
    if (nsg == 1) return;
    #pragma clang loop unroll(full)
    for (int j = 0; j < Q; ++j) shared[(sg * 32 + lane) * Q + j] = total[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    for (uint i = 1; i < nsg; ++i)
        #pragma clang loop unroll(full)
        for (int j = 0; j < Q; ++j) total[j] += shared[(i * 32 + lane) * Q + j];
}

// y[row][out] = x * transpose(w). Threadgroup position: panel, tile of M rows. Bits 0: 4 bits, then 6 bits from tile a.coarse on.
template <int M, int Bits>
kernel void mm(device int8_t* x [[buffer(0)]], device const float* xs [[buffer(1)]], device uchar* w [[buffer(2)]],
               device float* y [[buffer(3)]], constant MatmulArgs& a [[buffer(4)]], constant PassArgs& pass [[buffer(5)]],
               threadgroup float4* shared [[threadgroup(0)]],
               uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
               uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    const int first = tg.y * M;
    if (first >= pass.rows) return;
    constexpr int Q = M * kTileOut / 128;
    const Lane at(lane);
    const int groups = a.in / kTileIn;
    float4 total[Q] = {};
    if constexpr (Bits == 0) {
        constexpr uint tile4 = kTileOut * (4 * 8 + 2), tile6 = kTileOut * (6 * 8 + 2);
        device uchar* p = w + ulong(tg.x) * (a.coarse * tile4 + (groups - a.coarse) * tile6);
        int g = sg;
        for (; g < a.coarse; g += nsg)
            accumulate<M, 4>(x + first * a.in + g * kTileIn, xs + g * LUNE_ROWS + first, p + g * tile4, a.in, at, total);
        for (; g < groups; g += nsg)
            accumulate<M, 6>(x + first * a.in + g * kTileIn, xs + g * LUNE_ROWS + first, p + a.coarse * tile4 + (g - a.coarse) * tile6, a.in, at, total);
    } else {
        constexpr uint tile = kTileOut * (Bits * 8 + 2);
        device uchar* p = w + ulong(tg.x) * groups * tile;
        for (int g = groups * sg / nsg, end = groups * (sg + 1) / nsg; g < end; ++g)
            accumulate<M, Bits>(x + first * a.in + g * kTileIn, xs + g * LUNE_ROWS + first, p + g * tile, a.in, at, total);
    }
    combine(total, shared, sg, nsg, lane);
    if (sg != 0) return;
    #pragma clang loop unroll(full)
    for (int j = 0; j < Q; ++j)
        *(device float4*)(y + ulong(first + at.row + vector_row<kTileOut>(j)) * a.out + tg.x * kTileOut + vector_col<kTileOut>(j) + at.col) = total[j];
}

inline float4 gelu(float4 x) {
    return 0.5f * x * (1 + tanh(clamp(0.7978845608f * (x + 0.044715f * x * x * x), -20.0f, 20.0f)));
}

// out = gelu(gate) * up for 64 outputs, quantized for the down projection.
// Four simdgroups compute gate and up of two panels; the first two then apply the activation.
template <int M, int Bits>
kernel void mm_geglu(device int8_t* x [[buffer(0)]], device const float* xs [[buffer(1)]], device uchar* gate [[buffer(2)]],
                     device uchar* up [[buffer(3)]], constant MatmulArgs& a [[buffer(4)]], constant PassArgs& pass [[buffer(5)]],
                     device int8_t* y [[buffer(6)]], device float* ys [[buffer(7)]], threadgroup float4* shared [[threadgroup(0)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    const int first = tg.y * M;
    if (first >= pass.rows) return;
    constexpr int Q = M * kTileOut / 128, R = M / 8;
    constexpr uint tile = kTileOut * (Bits * 8 + 2);
    threadgroup float* peaks = (threadgroup float*)(shared + 4 * 32 * Q);  // [2][M]
    const Lane at(lane);
    const int groups = a.in / kTileIn, h = sg & 1;
    device uchar* p = (sg < 2 ? gate : up) + ulong(tg.x * 2 + h) * groups * tile;
    float4 v[Q] = {};
    for (int g = 0; g < groups; ++g)
        accumulate<M, Bits>(x + first * a.in + g * kTileIn, xs + g * LUNE_ROWS + first, p + g * tile, a.in, at, v);
    if (sg >= 2)
        #pragma clang loop unroll(full)
        for (int j = 0; j < Q; ++j) shared[(h * 32 + lane) * Q + j] = v[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < Q; ++j) v[j] = gelu(v[j]) * shared[(h * 32 + lane) * Q + j];
        #pragma clang loop unroll(full)
        for (int r = 0; r < R; ++r) {
            const int j0 = r % 2 + r / 2 * 4;  // vectors j0 and j0 + 2 belong to one row
            const float4 m = max(abs(v[j0]), abs(v[j0 + 2]));
            const float peak = row_max(max(max(m.x, m.y), max(m.z, m.w)));
            if (at.col == 0) peaks[h * M + at.row + r * 8] = peak;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= 2) return;
    #pragma clang loop unroll(full)
    for (int r = 0; r < R; ++r) {
        const int j0 = r % 2 + r / 2 * 4, in_tile = at.row + r * 8;
        const float peak = max(peaks[in_tile], peaks[M + in_tile]), inverse = peak > 0 ? 127 / peak : 0;
        const ulong row = first + in_tile;
        if (at.col == 0 && h == 0) ys[(a.first + tg.x) * LUNE_ROWS + row] = peak / 127;
        #pragma clang loop unroll(full)
        for (int c = 0; c < 2; ++c)
            *(device char4*)(y + row * a.out + (a.first + tg.x) * 64 + h * 32 + c * 16 + at.col) = char4(rint(v[j0 + c * 2] * inverse));
    }
}

#define MM(M, B) \
    template [[host_name("mm_" #M "_" #B)]] kernel void mm<M, B>(device int8_t*, device const float*, device uchar*, device float*, constant MatmulArgs&, constant PassArgs&, threadgroup float4*, uint2, uint, uint, uint);
#define GEGLU(M, B) \
    template [[host_name("geglu_" #M "_" #B)]] kernel void mm_geglu<M, B>(device int8_t*, device const float*, device uchar*, device uchar*, constant MatmulArgs&, constant PassArgs&, device int8_t*, device float*, threadgroup float4*, uint2, uint, uint);
MM(16, 4) MM(16, 6) MM(16, 8) MM(32, 4) MM(32, 6) MM(32, 8) MM(64, 4) MM(64, 6) MM(64, 8) MM(16, 0) MM(32, 0)
GEGLU(16, 4) GEGLU(16, 6) GEGLU(16, 8) GEGLU(32, 4) GEGLU(32, 6) GEGLU(32, 8)

// Writes 64 floats as int8 with one scale.
inline void quantize64(thread const float4 (&v)[16], device int8_t* x, device float& scale) {
    float4 m = 0;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i) m = max(m, abs(v[i]));
    const float peak = max(max(m.x, m.y), max(m.z, m.w));
    const float inverse = peak > 0 ? 127 / peak : 0;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i) ((device char4*)x)[i] = char4(rint(v[i] * inverse));
    scale = peak / 127;
}

// h = (h + rmsnorm(r) * w1) * scale, then x = rmsnorm(h) * w2, quantized. One threadgroup of up to 128 threads per row,
// each thread owns groups of 64 dims.
kernel void residual(device float* h [[buffer(0)]], device const float* r [[buffer(1)]], device const float* w1 [[buffer(2)]],
                     device const float* w2 [[buffer(3)]], device int8_t* x [[buffer(4)]], device float* xs [[buffer(5)]],
                     device float* xf [[buffer(6)]], constant ResidualArgs& a [[buffer(7)]], constant PassArgs& pass [[buffer(8)]],
                     threadgroup float* sums [[threadgroup(0)]],
                     uint row [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    if (int(row) >= pass.rows) return;
    const int groups = a.dim / 64;
    const auto total = [&](float v) {
        v = simd_sum(v);
        if (nsg == 1) return v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sums[sg] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float t = 0;
        for (uint i = 0; i < nsg; ++i) t += sums[i];
        return t;
    };
    device float4* H = (device float4*)(h + ulong(row) * a.dim);
    device const float4* R = (device const float4*)(r + ulong(row) * a.dim);
    float residual_sum = 0;
    if (a.has_residual)
        for (int g = thread_id; g < groups; g += threads)
            for (int i = 0; i < 16; ++i) residual_sum += dot(R[g * 16 + i], R[g * 16 + i]);
    const float s1 = a.has_residual ? rsqrt(total(residual_sum) / a.dim + kEps) : 0;
    float sum = 0;
    for (int g = thread_id; g < groups; g += threads)
        for (int i = 0; i < 16; ++i) {
            const int k = g * 16 + i;
            float4 v = H[k];
            if (a.has_residual) H[k] = v = (v + R[k] * s1 * ((device const float4*)w1)[k]) * a.scale;
            sum += dot(v, v);
        }
    const float s = rsqrt(total(sum) / a.dim + kEps);
    for (int g = thread_id; g < groups; g += threads) {
        float4 v[16];
        for (int i = 0; i < 16; ++i) v[i] = H[g * 16 + i] * s * ((device const float4*)w2)[g * 16 + i];
        quantize64(v, x + ulong(row) * a.dim + g * 64, xs[g * LUNE_ROWS + row]);
        if (a.store_float)
            for (int i = 0; i < 16; ++i) ((device float4*)(xf + ulong(row) * a.dim))[g * 16 + i] = v[i];
    }
}

// Quantizes plain float rows (drafter input).
kernel void quantize_rows(device const float* v [[buffer(0)]], device int8_t* x [[buffer(1)]], device float* xs [[buffer(2)]],
                          constant int& dim [[buffer(3)]], uint2 id [[thread_position_in_grid]]) {  // group, row
    float4 t[16];
    for (int i = 0; i < 16; ++i) t[i] = ((device const float4*)(v + ulong(id.y) * dim + id.x * 64))[i];
    quantize64(t, x + ulong(id.y) * dim + id.x * 64, xs[id.x * LUNE_ROWS + id.y]);
}

// h[row] = weight row of tokens[row] * scale, read back out of the quantized head.
template <int Bits>
kernel void embed(device const int* tokens [[buffer(0)]], device const uchar* w [[buffer(1)]], device float* h [[buffer(2)]],
                  constant int& dim [[buffer(3)]], constant float& scale [[buffer(4)]], uint2 id [[thread_position_in_grid]]) {  // group, row
    const uint token = max(tokens[id.y], 0);
    constexpr uint tile = kTileOut * (Bits * 8 + 2);
    device const uchar* t = w + (ulong(token / 32) * (dim / 64) + id.x) * tile;
    const uint o = token % 32;
    const float s = float(((device const half*)(t + kTileOut * Bits * 8))[o]) * scale;
    device float* out = h + ulong(id.y) * dim + id.x * 64;
    for (int i = 0; i < 64; ++i) {
        int q;
        if (Bits == 8) {
            q = as_type<char>(t[o * 64 + i]);
        } else {
            q = extract_bits(int(t[o * 32 + i / 2]), (i & 1) * 4, 4);
            if (Bits == 6) q = q * 4 + extract_bits(int(t[1024 + o * 16 + i / 4]), (i & 3) * 2, 2);
        }
        out[i] = q * s;
    }
}
template [[host_name("embed_4")]] kernel void embed<4>(device const int*, device const uchar*, device float*, constant int&, constant float&, uint2);
template [[host_name("embed_6")]] kernel void embed<6>(device const int*, device const uchar*, device float*, constant int&, constant float&, uint2);
template [[host_name("embed_8")]] kernel void embed<8>(device const int*, device const uchar*, device float*, constant int&, constant float&, uint2);

// Rounds one vector, spread over the lanes, to 8 bits with one scale. v: this lane's values, dims lane, lane + 32, ...
// The MPP matmul multiplies signed by signed or unsigned by unsigned. Attention weights are unsigned, so what meets them is stored
// with 128 added, and the product is corrected with sums: sum(a * b) = sum(a' * b') - 128 * (sum(a') + sum(b')) + 128 * 128 * n.
template <int N>
inline float store_int8(thread const float (&v)[N], int dims, device int8_t* out, uint lane) {
    float peak = 0;
    for (int i = 0; i < dims / 32; ++i) peak = max(peak, abs(v[i]));
    peak = simd_max(peak);
    const float inverse = peak > 0 ? 127 / peak : 0;
    for (int i = 0; i < dims / 32; ++i) out[i * 32 + lane] = int8_t(rint(v[i] * inverse));
    return peak / 127;
}

// The same with 128 added. sum: of all stored values.
template <int N>
inline float store_uint8(thread const float (&v)[N], int dims, device uint8_t* out, uint lane, thread int& sum) {
    float peak = 0;
    for (int i = 0; i < dims / 32; ++i) peak = max(peak, abs(v[i]));
    peak = simd_max(peak);
    const float inverse = peak > 0 ? 127 / peak : 0;
    int total = 0;
    for (int i = 0; i < dims / 32; ++i) {
        const int q = int(rint(v[i] * inverse)) + 128;
        out[i * 32 + lane] = uint8_t(q);
        total += q;
    }
    sum = simd_sum(total);
    return peak / 127;
}

// Rotates the leading dims of a vector that is spread over the lanes. Pairs are (i, i + rotary / 2).
template <int N>
inline void rotate(thread float (&v)[N], int rotary, device const float2* rope, uint lane) {
    const int half_steps = rotary / 64;
    for (int i = 0; i < half_steps; ++i) {
        const float2 cs = rope[i * 32 + lane];
        const float a = v[i], b = v[i + half_steps];
        v[i] = a * cs.x - b * cs.y;
        v[i + half_steps] = b * cs.x + a * cs.y;
    }
}

// V is stored divided by a fixed factor per dim (kv_factors: [kv head][dim]), because a few dims are much larger than the others.
// Its readers multiply it back: the value kernel its sums, and global queries the dims that meet V.

// Per head: x / rms(x) * scale, then RoPE, then int8. One simdgroup per head and row. q[head][row][dim].
// qs[head][row]: scale of the rotated dims, scale of the others, sum of the others, which have 128 added.
kernel void prepare_queries(device const float* y [[buffer(0)]], device int8_t* q [[buffer(1)]], device const float2* rope [[buffer(2)]],
                            constant float& scale [[buffer(3)]], constant HeadArgs& a [[buffer(4)]], constant int& row_stride [[buffer(5)]],
                            constant PassArgs& pass [[buffer(6)]], device float4* qs [[buffer(7)]], device const float* factors [[buffer(8)]],
                            uint2 id [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {  // head, row
    if (int(id.y) >= pass.rows) return;
    device const float* x = y + (ulong(id.y) * a.heads + id.x) * a.dim;
    float v[16], sum = 0;
    for (int i = 0; i < a.dim / 32; ++i) { v[i] = x[i * 32 + lane]; sum += v[i] * v[i]; }
    const float s = rsqrt(simd_sum(sum) / a.dim + kEps) * scale;
    for (int i = 0; i < a.dim / 32; ++i) v[i] *= s;
    rotate(v, a.rotary, rope + pass.depth[id.y] * (a.rotary / 2), lane);
    const ulong at = ulong(id.x) * row_stride + id.y;
    const int stored = a.rotary / 32, others = a.dim / 32 - stored;
    float4 step = 0;
    step.x = store_int8(v, a.rotary, q + at * a.dim, lane);
    if (others > 0) {
        float w[16];
        device const float* f = factors + int(id.x) / (a.heads / 4) * a.dim + a.rotary;  // global layers have 4 KV heads
        for (int i = 0; i < others; ++i) w[i] = v[stored + i] * f[i * 32 + lane];
        int total;
        step.y = store_uint8(w, a.dim - a.rotary, (device uint8_t*)q + at * a.dim + a.rotary, lane, total);
        step.z = total;
    }
    if (lane == 0) qs[at] = step;
}

// Writes K (rotated, only the stored dims) and V (normalized) for this pass, in 8 bits with one scale per vector.
// k, v: [head][cell][dims], ks: [head][cell], vs[head][cell]: scale, sum of the stored dims that K lacks. Global layers pass the K projection as both inputs.
kernel void write_kv(device const float* yk [[buffer(0)]], device const float* yv [[buffer(1)]], device int8_t* k [[buffer(2)]],
                     device uint8_t* v [[buffer(3)]], device const float2* rope [[buffer(4)]], constant float& scale [[buffer(5)]],
                     constant HeadArgs& a [[buffer(6)]], constant PassArgs& pass [[buffer(7)]], device float* ks [[buffer(8)]], device float2* vs [[buffer(9)]],
                     device const float* factors [[buffer(10)]],
                     uint2 id [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {  // head, row
    if (int(id.y) >= pass.rows) return;
    const ulong cell = ulong(id.x) * a.cells + (pass.base + int(id.y)) % a.cells, from = (ulong(id.y) * a.heads + id.x) * a.dim;
    device const float* xk = yk + from;
    device const float* xv = yv + from;
    float K[16], V[16];
    float2 sum = 0;
    for (int i = 0; i < a.dim / 32; ++i) {
        K[i] = xk[i * 32 + lane], V[i] = xv[i * 32 + lane];
        sum += float2(K[i] * K[i], V[i] * V[i]);
    }
    const float2 s = rsqrt(simd_sum(sum) / a.dim + kEps) * float2(scale, 1);
    for (int i = 0; i < a.dim / 32; ++i) K[i] *= s.x, V[i] *= s.y / factors[int(id.x) * a.dim + i * 32 + lane];
    rotate(K, a.rotary, rope + pass.depth[id.y] * (a.rotary / 2), lane);
    int total;
    const float kstep = store_int8(K, a.stored, k + cell * a.stored, lane), vstep = store_uint8(V, a.dim, v + cell * a.dim, lane, total);
    int others = 0;
    for (int i = a.stored / 32; i < a.dim / 32; ++i) others += v[cell * a.dim + i * 32 + lane];
    others = simd_sum(others);
    if (lane == 0) ks[cell] = kstep, vs[cell] = float2(vstep, others);
}

// --- Attention in three steps, all products in 8 bits ---
// 1. scores: for 64 keys, e = exp(score - peak), and p[query][key] = e * (scale of V) as uint8, so that the scale of each value
//    vector is applied before the sum over keys. Stats per query: peak, sum of e as the rounded values represent it, scale of p, sum of p.
// 2. weights: over all chunks, weight[chunk][query] = exp(peak - highest) / total * scale of p, or 0 for negligible chunks, and the sum of p.
// 3. values: out = sum over chunks of weight * (p * V).
// A query is (head of its KV head) * row_stride + row. p: [kv head][chunk][query][64], stats and weights: [kv head][chunk][query].

// Which of the slots slot ... slot + 3 a row sees. mask, depth: the row's entries in PassArgs.
inline bool4 visible(int slot, int row, uint mask, int depth, constant AttentionArgs& a, constant PassArgs& pass) {
    const int4 slots = slot + int4(0, 1, 2, 3), offset = slots - pass.base;
    if (a.drafter) return offset < 0 && (a.window == 0 || offset >= -a.window);
    const bool4 written = pass.tree ? offset < 0 || (offset < 32 && (uint4(mask) >> uint4(offset & 31) & 1) != 0) : offset <= row;
    return written && (a.window == 0 || offset >= 0 || offset > depth - a.window);
}

// Whether every row sees all 64 slots of a chunk, which is true for nearly all of them. Testing each slot takes as long as the product.
inline bool chunk_visible(int slot0, constant AttentionArgs& a, constant PassArgs& pass) {
    if (slot0 + LUNE_CHUNK > pass.base) return false;
    return a.window == 0 || slot0 >= pass.base - a.window + (a.drafter ? 0 : LUNE_ROWS);
}

template <int M, bool Global>
kernel void attention_scores(device int8_t* q [[buffer(0)]], device int8_t* k [[buffer(1)]], device uint8_t* v [[buffer(2)]],
                             device uint8_t* p [[buffer(3)]], device float4* stats [[buffer(4)]], constant AttentionArgs& a [[buffer(5)]],
                             constant PassArgs& pass [[buffer(6)]], device const float4* qs [[buffer(7)]], device const float* ks [[buffer(8)]],
                             device const float2* vs [[buffer(9)]],
                             uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {  // query tiles, chunk, kv head
    if (pass.rows == 0) return;
    const int queries = a.heads_per_kv * a.row_stride, first = (tg.x * nsg + sg) * M;
    const int slot0 = (a.chunk_first + int(tg.y)) * LUNE_CHUNK;
    const ulong cell = ulong(tg.z) * a.cells + slot0 % a.cells;
    constexpr int D = Global ? 512 : 256, Stored = Global ? 128 : 256, Rest = 384;
    device int8_t* Qp = q + (ulong(tg.z) * queries + first) * D;
    device int8_t* Kp = k + cell * Stored;
    device uint8_t* Vp = v + cell * D + Stored;
    device const float4* Qs = qs + ulong(tg.z) * queries + first;
    const Lane at(lane);
    constexpr int Q = M * 32 / 128, R = M / 8;
    using QT = tensor<device int8_t, extents<int, Stored, M>, tensor_inline>;
    using KT = tensor<device int8_t, extents<int, Stored, 32>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(M, 32, Stored, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    float4 score[2][Q], vscale[2][2];
    int4 vsum[2][2];
    float4 qscale[R];
    #pragma clang loop unroll(full)
    for (int r = 0; r < R; ++r) {
        const int query = at.row + vector_row<32>(r % 2 + r / 2 * 4);
        qscale[r] = first + query < queries ? Qs[query] : 0;
    }
    #pragma clang loop unroll(full)
    for (int h = 0; h < 2; ++h) {
        QT Qt(Qp, extents<int, Stored, M>(), array<int, 2>{1, D});
        KT Kt(Kp + h * 32 * Stored, extents<int, Stored, 32>(), array<int, 2>{1, Stored});
        auto acc = op.template get_destination_cooperative_tensor<QT, KT, int>();
        op.run(Qt, Kt, acc);
        #pragma clang loop unroll(full)
        for (int c = 0; c < 2; ++c) {
            const float4 a01 = *(device const float4*)(vs + cell + h * 32 + c * 16 + at.col), a23 = *(device const float4*)(vs + cell + h * 32 + c * 16 + at.col + 2);
            vscale[h][c] = float4(a01.xz, a23.xz);
            vsum[h][c] = int4(float4(a01.yw, a23.yw));
        }
        #pragma clang loop unroll(full)
        for (int j = 0; j < Q; ++j)
            score[h][j] = float4(acc[j * 4], acc[j * 4 + 1], acc[j * 4 + 2], acc[j * 4 + 3]) * *(device const float4*)(ks + cell + h * 32 + vector_col<32>(j) + at.col) * qscale[(j & 1) + j / 4 * 2].x;
        if constexpr (Global) {
            using QR = tensor<device uint8_t, extents<int, Rest, M>, tensor_inline>;
            using VR = tensor<device uint8_t, extents<int, Rest, 32>, tensor_inline>;
            constexpr auto rest = matmul2d_descriptor(M, 32, Rest, false, true, false, matmul2d_descriptor::mode::multiply);
            matmul2d<rest, execution_simdgroup> rest_op;
            QR Qr((device uint8_t*)Qp + Stored, extents<int, Rest, M>(), array<int, 2>{1, D});
            VR Vr(Vp + h * 32 * D, extents<int, Rest, 32>(), array<int, 2>{1, D});
            auto more = rest_op.template get_destination_cooperative_tensor<QR, VR, int>();
            rest_op.run(Qr, Vr, more);
            #pragma clang loop unroll(full)
            for (int j = 0; j < Q; ++j) {
                const float4 q4 = qscale[(j & 1) + j / 4 * 2];
                const int c = vector_col<32>(j) / 16;
                const int4 sum = int4(more[j * 4], more[j * 4 + 1], more[j * 4 + 2], more[j * 4 + 3]) - 128 * (vsum[h][c] + int(q4.z)) + 128 * 128 * Rest;
                score[h][j] += a.key_scale * q4.y * vscale[h][c] * float4(sum);
            }
        }
    }
    const ulong unit = (ulong(tg.z) * a.chunks + tg.y) * queries + first;
    const bool all_visible = chunk_visible(slot0, a, pass);
    #pragma clang loop unroll(full)
    for (int r = 0; r < R; ++r) {
        const int j0 = r % 2 + r / 2 * 4;
        const int query = at.row + vector_row<32>(j0), row = (first + query) % a.row_stride;
        if (first + query >= queries) continue;
        const bool used = row < pass.rows;
        const uint mask = pass.mask[row];
        const int depth = pass.depth[row];
        float peak = -INFINITY;
        #pragma clang loop unroll(full)
        for (int h = 0; h < 2; ++h)
            for (int c = 0; c < 2; ++c) {
                thread float4& s = score[h][j0 + c * 2];
                const int slot = slot0 + h * 32 + c * 16 + at.col;
                const bool4 see = used && (all_visible || visible(slot, row, mask, depth, a, pass));
                s = select(float4(-INFINITY), s, see);
                peak = max(peak, max(max(s.x, s.y), max(s.z, s.w)));
            }
        peak = row_max(peak);
        const bool any = peak > -INFINITY;
        float most = 0;
        #pragma clang loop unroll(full)
        for (int h = 0; h < 2; ++h)
            for (int c = 0; c < 2; ++c) {
                thread float4& e = score[h][j0 + c * 2];
                e = any ? exp(e - peak) * vscale[h][c] : float4(0);
                most = max(most, max(max(e.x, e.y), max(e.z, e.w)));
            }
        most = row_max(most);
        const float inverse = most > 0 ? 255 / most : 0, step = most / 255;
        float sum = 0, plain = 0;
        #pragma clang loop unroll(full)
        for (int h = 0; h < 2; ++h)
            for (int c = 0; c < 2; ++c) {
                const float4 e = rint(score[h][j0 + c * 2] * inverse);
                *(device uchar4*)(p + (unit + query) * LUNE_CHUNK + h * 32 + c * 16 + at.col) = uchar4(e);
                plain += dot(e, float4(1));
                sum += dot(e, select(float4(0), step / vscale[h][c], vscale[h][c] > 0));
            }
        sum = row_sum(sum), plain = row_sum(plain);
        if (at.col == 0) stats[unit + query] = float4(any ? peak : -1e9f, sum, step, plain);
    }
}
#define SCORES(M, G, NAME) template [[host_name(NAME "_" #M)]] kernel void attention_scores<M, G>(device int8_t*, device int8_t*, device uint8_t*, device uint8_t*, device float4*, constant AttentionArgs&, constant PassArgs&, device const float4*, device const float*, device const float2*, uint3, uint, uint, uint);
SCORES(16, false, "scores_sliding") SCORES(16, true, "scores_global") SCORES(32, true, "scores_global")

// One simdgroup per query and KV head.
kernel void attention_weights(device const float4* stats [[buffer(0)]], device float2* weights [[buffer(1)]], constant AttentionArgs& a [[buffer(2)]],
                              constant PassArgs& pass [[buffer(3)]],
                              uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {  // query, kv head
    if (int(tg.x) % a.row_stride >= pass.rows) return;
    const int queries = a.heads_per_kv * a.row_stride;
    const ulong base = ulong(tg.y) * a.chunks * queries + tg.x;
    float top = -INFINITY;
    for (int c = lane; c < a.chunks; c += 32) top = max(top, stats[base + ulong(c) * queries].x);
    top = simd_max(top);
    float total = 0;
    for (int c = lane; c < a.chunks; c += 32) { const float4 s = stats[base + ulong(c) * queries]; total += exp(s.x - top) * s.y; }
    total = simd_sum(total);
    for (int c = lane; c < a.chunks; c += 32) {
        const float4 s = stats[base + ulong(c) * queries];
        const float w = exp(s.x - top) / total;
        weights[base + ulong(c) * queries] = float2(w * s.y < 1e-6f ? 0 : w * s.z, s.w);
    }
}

// Writes 64 dims of the attention output of M queries as int8, one scale per row.
template <int M, int Q>
inline void store_values(thread float4 (&total)[Q], device int8_t* x, device float* xs, constant AttentionArgs& a, constant PassArgs& pass,
                         device const float* factors, uint3 tg, int first, Lane at) {
    constexpr int N = 64, R = M / 8;
    const int queries = a.heads_per_kv * a.row_stride;
    #pragma clang loop unroll(full)
    for (int r = 0; r < R; ++r) {
        const int j0 = r % 2 + r / 2 * 8, query = first + at.row + r * 8;
        float peak = 0;
        #pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
            total[j0 + c * 2] *= *(device const float4*)(factors + tg.z * a.dim + tg.y * N + c * 16 + at.col);
            const float4 t = abs(total[j0 + c * 2]);
            peak = max(peak, max(max(t.x, t.y), max(t.z, t.w))); }
        peak = row_max(peak);
        const int row = query % a.row_stride, head = tg.z * a.heads_per_kv + query / a.row_stride;
        if (query >= queries || row >= pass.rows) continue;
        const float inverse = peak > 0 ? 127 / peak : 0;
        const int at_dim = head * a.dim + tg.y * N;
        if (at.col == 0) xs[ulong(at_dim / 64) * LUNE_ROWS + row] = peak / 127;
        #pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c)
            *(device char4*)(x + ulong(row) * (a.kv_heads * a.heads_per_kv * a.dim) + at_dim + c * 16 + at.col) = char4(rint(total[j0 + c * 2] * inverse));
    }
}

// out: int8 rows for the output projection, [row][head][dim], one scale per 64 dims.
template <int M>
kernel void attention_values(device uint8_t* p [[buffer(0)]], device const float2* weights [[buffer(1)]], device uint8_t* v [[buffer(2)]],
                             device int8_t* x [[buffer(3)]], device float* xs [[buffer(4)]], constant AttentionArgs& a [[buffer(5)]],
                             constant PassArgs& pass [[buffer(6)]], device const float* factors [[buffer(7)]], threadgroup float4* shared [[threadgroup(0)]],
                             uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {  // query tile, dims / 64, kv head
    if (pass.rows == 0) return;
    const int queries = a.heads_per_kv * a.row_stride, first = tg.x * M;
    const Lane at(lane);
    constexpr int N = 64, Q = M * N / 128, R = M / 8;
    using PT = tensor<device uint8_t, extents<int, LUNE_CHUNK, M>, tensor_inline>;
    using VT = tensor<device uint8_t, extents<int, N, LUNE_CHUNK>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(M, N, LUNE_CHUNK, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    float4 total[Q] = {};
    for (int c = a.chunks * sg / nsg, end = a.chunks * (sg + 1) / nsg; c < end; ++c) {
        const ulong unit = (ulong(tg.z) * a.chunks + c) * queries + first;
        float w[R], most = 0;
        int shift[R];
        #pragma clang loop unroll(full)
        for (int r = 0; r < R; ++r) {
            const int query = at.row + r * 8;
            const bool used = first + query < queries && (first + query) % a.row_stride < pass.rows;
            const float2 both = used ? weights[unit + query] : 0;
            w[r] = both.x, shift[r] = 128 * int(both.y);
            most = max(most, w[r]);
        }
        if (simd_max(most) == 0) continue;
        const int cell = (a.chunk_first + c) * LUNE_CHUNK % a.cells;
        PT Pt(p + unit * LUNE_CHUNK, extents<int, LUNE_CHUNK, M>(), array<int, 2>{1, LUNE_CHUNK});
        VT Vt(v + (ulong(tg.z) * a.cells + cell) * a.dim + tg.y * N, extents<int, N, LUNE_CHUNK>(), array<int, 2>{1, a.dim});
        auto acc = op.template get_destination_cooperative_tensor<PT, VT, int>();
        op.run(Pt, Vt, acc);
        #pragma clang loop unroll(full)
        for (int j = 0; j < Q; ++j)
            total[j] += float4(int4(acc[j * 4], acc[j * 4 + 1], acc[j * 4 + 2], acc[j * 4 + 3]) - shift[(j & 1) + j / 8 * 2]) * w[(j & 1) + j / 8 * 2];
    }
    combine(total, shared, sg, nsg, lane);
    if (sg != 0) return;
    store_values<M>(total, x, xs, a, pass, factors, tg, first, at);
}
// The same for long contexts, in two passes. The simdgroups of a threadgroup take different queries but the same values, which then
// come from the core's cache. Each threadgroup sums a part of the chunks; values_sum adds the parts.
// parts: [part][kv head][dims / 64][query tile][lane][Q].
template <int M>
kernel void attention_values_part(device uint8_t* p [[buffer(0)]], device const float2* weights [[buffer(1)]], device uint8_t* v [[buffer(2)]],
                                  device float4* parts [[buffer(3)]], constant AttentionArgs& a [[buffer(5)]], constant PassArgs& pass [[buffer(6)]],
                                  constant int& count [[buffer(8)]],
                                  uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {  // query tiles, part and dims / 64, kv head
    if (pass.rows == 0) return;
    constexpr int N = 64, Q = M * N / 128, R = M / 8;
    const int queries = a.heads_per_kv * a.row_stride, tile = tg.x * nsg + sg, first = tile * M;
    const int columns = a.dim / N, column = tg.y % columns, part = tg.y / columns;
    const Lane at(lane);
    using PT = tensor<device uint8_t, extents<int, LUNE_CHUNK, M>, tensor_inline>;
    using VT = tensor<device uint8_t, extents<int, N, LUNE_CHUNK>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(M, N, LUNE_CHUNK, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    float4 total[Q] = {};
    for (int c = a.chunks * part / count, end = a.chunks * (part + 1) / count; c < end; ++c) {
        const ulong unit = (ulong(tg.z) * a.chunks + c) * queries + first;
        float w[R], most = 0;
        int shift[R];
        #pragma clang loop unroll(full)
        for (int r = 0; r < R; ++r) {
            const int query = at.row + r * 8;
            const bool used = first + query < queries && (first + query) % a.row_stride < pass.rows;
            const float2 both = used ? weights[unit + query] : 0;
            w[r] = both.x, shift[r] = 128 * int(both.y);
            most = max(most, w[r]);
        }
        if (simd_max(most) == 0) continue;
        const int cell = (a.chunk_first + c) * LUNE_CHUNK % a.cells;
        PT Pt(p + unit * LUNE_CHUNK, extents<int, LUNE_CHUNK, M>(), array<int, 2>{1, LUNE_CHUNK});
        VT Vt(v + (ulong(tg.z) * a.cells + cell) * a.dim + column * N, extents<int, N, LUNE_CHUNK>(), array<int, 2>{1, a.dim});
        auto acc = op.template get_destination_cooperative_tensor<PT, VT, int>();
        op.run(Pt, Vt, acc);
        #pragma clang loop unroll(full)
        for (int j = 0; j < Q; ++j)
            total[j] += float4(int4(acc[j * 4], acc[j * 4 + 1], acc[j * 4 + 2], acc[j * 4 + 3]) - shift[(j & 1) + j / 8 * 2]) * w[(j & 1) + j / 8 * 2];
    }
    device float4* out = parts + ((((ulong(part) * a.kv_heads + tg.z) * columns + column) * (queries / M) + tile) * 32 + lane) * Q;
    #pragma clang loop unroll(full)
    for (int j = 0; j < Q; ++j) out[j] = total[j];
}
template [[host_name("values_part_16")]] kernel void attention_values_part<16>(device uint8_t*, device const float2*, device uint8_t*, device float4*, constant AttentionArgs&, constant PassArgs&, constant int&, uint3, uint, uint, uint);

// Adds the parts. Threadgroup position: query tile, dims / 64, kv head.
kernel void values_sum(device const float4* parts [[buffer(0)]], device int8_t* x [[buffer(3)]], device float* xs [[buffer(4)]],
                       constant AttentionArgs& a [[buffer(5)]], constant PassArgs& pass [[buffer(6)]], device const float* factors [[buffer(7)]],
                       constant int& count [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (pass.rows == 0) return;
    constexpr int M = 16, Q = M * 64 / 128;
    const int tiles = a.heads_per_kv * a.row_stride / M, columns = a.dim / 64;
    float4 total[Q] = {};
    for (int part = 0; part < count; ++part) {
        device const float4* from = parts + ((((ulong(part) * a.kv_heads + tg.z) * columns + tg.y) * tiles + tg.x) * 32 + lane) * Q;
        #pragma clang loop unroll(full)
        for (int j = 0; j < Q; ++j) total[j] += from[j];
    }
    store_values<M>(total, x, xs, a, pass, factors, tg, tg.x * M, Lane(lane));
}

template [[host_name("values_16")]] kernel void attention_values<16>(device uint8_t*, device const float2*, device uint8_t*, device int8_t*, device float*, constant AttentionArgs&, constant PassArgs&, device const float*, threadgroup float4*, uint3, uint, uint, uint);

// --- Speculative rounds ---

// Drafter input: [embedding of the token (target's table) * scale, state], quantized. id: group of 64 dims, row.
template <int Bits>
kernel void draft_input(device const uchar* w [[buffer(1)]], device const float* states [[buffer(2)]],
                        device int8_t* x [[buffer(3)]], device float* xs [[buffer(4)]], constant int& dim [[buffer(5)]],
                        constant float& scale [[buffer(6)]], constant DraftStep& step [[buffer(7)]], uint2 id [[thread_position_in_grid]]) {
    if (int(id.y) >= step.rows) return;
    float4 v[16];
    const int groups = dim / 64;
    if (int(id.x) < groups) {
        const uint token = step.token[id.y], o = token % 32;
        device const uchar* t = w + (ulong(token / 32) * groups + id.x) * (kTileOut * (Bits * 8 + 2));
        const float s = float(((device const half*)(t + kTileOut * Bits * 8))[o]) * scale;
        for (int i = 0; i < 64; ++i) {
            int q;
            if (Bits == 8) {
                q = as_type<char>(t[o * 64 + i]);
            } else {
                q = extract_bits(int(t[o * 32 + i / 2]), (i & 1) * 4, 4);
                if (Bits == 6) q = q * 4 + extract_bits(int(t[1024 + o * 16 + i / 4]), (i & 3) * 2, 2);
            }
            v[i / 4][i % 4] = q * s;
        }
    } else {
        device const float4* from = (device const float4*)(states + ulong(step.state_row[id.y]) * dim + (id.x - groups) * 64);
        for (int i = 0; i < 16; ++i) v[i] = from[i];
    }
    quantize64(v, x + ulong(id.y) * dim * 2 + id.x * 64, xs[id.x * LUNE_ROWS + id.y]);
}
template [[host_name("draft_input_4")]] kernel void draft_input<4>(device const uchar*, device const float*, device int8_t*, device float*, constant int&, constant float&, constant DraftStep&, uint2);
template [[host_name("draft_input_6")]] kernel void draft_input<6>(device const uchar*, device const float*, device int8_t*, device float*, constant int&, constant float&, constant DraftStep&, uint2);
template [[host_name("draft_input_8")]] kernel void draft_input<8>(device const uchar*, device const float*, device int8_t*, device float*, constant int&, constant float&, constant DraftStep&, uint2);

inline uint mix(uint a, uint b) {  // a well-mixed hash of two words
    uint h = a * 0x9E3779B1u ^ b;
    h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
    return h;
}

constant constexpr int kVocab = 262144;
constant constexpr int kLevels = 8;  // margins tried when too many candidates pass

// Estimated chance that the target accepts a guess drawn from q, given that `rank` earlier ones were rejected.
// top: largest probability in q. Fitted by lab/chance_fit.py.
inline float acceptance(int rank, float top) {
    const float t4 = top * top * top * top, t16 = t4 * t4 * t4 * t4;
    const float4 c = rank == 0 ? float4(0.12f, 0.72f, -0.40f, 0.50f) : rank == 1 ? float4(0.11f, 0.33f, 0.07f, 0.25f)
                   : rank == 2 ? float4(0.11f, 0.15f, 0.52f, -0.05f) : float4(0.11f, 0.05f, 0.90f, -0.40f);
    return dot(c, float4(1, top, t4, t16));
}

// One threadgroup of 1024 threads per row. Keeps candidates by min-p, then samples distinct tokens one after another without
// replacement (largest Gumbel-perturbed log probabilities).
kernel void draft_sample(device const float* logits [[buffer(0)]], device DraftChoice* choices [[buffer(1)]],
                         constant DraftStep& step [[buffer(2)]], constant RoundArgs& round [[buffer(3)]],
                         device const int* names [[buffer(4)]], constant int& tokens [[buffer(5)]],  // names[i]: token of logit i
                         uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int kThreads = 1024;
    if (int(row) >= step.rows) return;
    constant DraftSampling& how = round.draft;
    device const float* x = logits + ulong(row) * kVocab;
    const int index = step.step * LUNE_NODES + row;
    device DraftChoice& out = choices[index];
    threadgroup float maxima[32];
    threadgroup atomic_int counts[kLevels];
    threadgroup atomic_int used;
    threadgroup int ids[LUNE_DRAFT_KEEP];
    threadgroup float weight[LUNE_DRAFT_KEEP], key[LUNE_DRAFT_KEEP];

    float top = -INFINITY;
    for (int i = t; i < tokens; i += kThreads) top = max(top, x[i]);
    maxima[sg] = simd_max(top);
    if (sg == 0) atomic_store_explicit(&counts[lane % kLevels], 0, memory_order_relaxed);
    if (t == 0) atomic_store_explicit(&used, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    top = simd_max(maxima[lane]);
    // min-p without temperature: p >= min_p * p_max. Narrower margins are the fallback when more than the limit pass.
    const float margin = min(-log(max(how.min_p, 1e-6f)), 16.0f);
    int mine[kLevels] = {};
    for (int i = t; i < tokens; i += kThreads)
        if (x[i] >= top - margin)
            for (int l = 0; l < kLevels; ++l) mine[l] += x[i] >= top - margin * (kLevels - l) / kLevels;
    for (int l = 0; l < kLevels; ++l) if (mine[l]) atomic_fetch_add_explicit(&counts[l], mine[l], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int level = 0;
    while (level < kLevels - 1 && atomic_load_explicit(&counts[level], memory_order_relaxed) > LUNE_DRAFT_KEEP) ++level;
    const float low = top - margin * (kLevels - level) / kLevels;
    for (int i = t; i < tokens; i += kThreads)
        if (x[i] >= low) {
            const int at = atomic_fetch_add_explicit(&used, 1, memory_order_relaxed);
            if (at < LUNE_DRAFT_KEEP) {
                ids[at] = names[i];
                const float l = (x[i] - top) / how.temperature;
                weight[at] = exp(l);
                const float u = (float(mix(mix(how.seed, index), i) >> 9) + 0.5f) / 8388608.0f;
                key[at] = l - log(-log(u));
            }
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    const int count = min(atomic_load_explicit(&used, memory_order_relaxed), LUNE_DRAFT_KEEP);
    float total = 0, highest = 0;
    for (int i = lane; i < count; i += 32) { total += weight[i]; highest = max(highest, weight[i]); }
    total = simd_sum(total);
    highest = simd_max(highest);
    for (int i = lane; i < count; i += 32) { out.ids[i] = ids[i]; out.q[i] = weight[i] / total; }
    const int siblings = min(count, LUNE_SIBLINGS);
    if (lane == 0) { out.count = count; out.siblings = siblings; }
    float chance = 1, open = 1;  // open: chance that all earlier guesses were rejected
    for (int c = 0; c < siblings; ++c) {
        const float accept = acceptance(c, highest / total);
        chance = min(chance * 0.999f, open * accept);
        open *= 1 - accept;
        float best = -INFINITY;
        int at = -1;
        for (int i = lane; i < count; i += 32) if (key[i] > best) { best = key[i]; at = i; }
        const int winner = simd_max(best == simd_max(best) ? at : -1);
        if (lane == 0) { out.token[c] = ids[winner]; out.chance[c] = chance; }
        // What is left is the distribution of the next guess.
        total = max(total - weight[winner], 1e-20f);
        if (winner % 32 == int(lane)) { key[winner] = -INFINITY; weight[winner] = 0; }
        highest = 0;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = lane; i < count; i += 32) highest = max(highest, weight[i]);
        highest = simd_max(highest);
    }
}

// After each drafter step: adds the guesses to the pool, keeps the best LUNE_NODES nodes and prepares the next step. One thread.
kernel void draft_grow(device DraftPool& pool [[buffer(0)]], device const DraftChoice* choices [[buffer(1)]], device DraftStep& step [[buffer(2)]],
                       device PassArgs& pass [[buffer(3)]], constant RoundArgs& round [[buffer(4)]]) {
    if (step.rows == 0) return;
    constant DraftSampling& how = round.draft;
    const int first = pool.count;
    for (int r = 0; r < step.rows; ++r) {
        const int up = step.node[r], choice = step.step * LUNE_NODES + r;
        device const DraftChoice& from = choices[choice];
        pool.choice[up] = choice;
        for (int c = 0; c < from.siblings; ++c) {
            const float value = pool.value[up] * from.chance[c];
            if (pool.kept == LUNE_NODES && value <= pool.value[pool.best[LUNE_NODES - 1]]) break;
            const int node = pool.count++;
            pool.token[node] = from.token[c];
            pool.parent[node] = up;
            pool.choice[node] = -1;
            pool.depth[node] = pool.depth[up] + 1;
            pool.value[node] = value;
            int at = pool.kept < LUNE_NODES ? pool.kept++ : LUNE_NODES - 1;
            for (; at > 0 && pool.value[pool.best[at - 1]] < value; --at) pool.best[at] = pool.best[at - 1];
            pool.best[at] = node;
        }
    }
    int rows = 0;
    float promise = 0;
    for (int i = 0; i < pool.kept; ++i) {
        const int node = pool.best[i];
        if (node < first) continue;
        step.node[rows] = node;
        step.token[rows] = pool.token[node];
        step.state_row[rows] = pool.choice[pool.parent[node]] % LUNE_NODES;
        promise += pool.value[node];
        ++rows;
    }
    if (promise < how.worth) rows = 0;
    step.rows = rows;
    step.step += 1;
    pass.rows = rows;
}

// Turns the pool's best nodes into the rows of the target pass. One thread.
kernel void draft_finish(device const DraftPool& pool [[buffer(0)]], device DraftTree& tree [[buffer(1)]], device int* tokens [[buffer(2)]],
                         device PassArgs& pass [[buffer(3)]]) {
    const int count = pool.kept;
    for (int i = 0; i < count; ++i) {
        const int node = pool.best[i];
        int up = -1;
        for (int k = 0; k < i; ++k) if (pool.best[k] == pool.parent[node]) up = k;
        tokens[i] = pool.token[node];
        pass.depth[i] = pool.depth[node];
        pass.mask[i] = (up >= 0 ? pass.mask[up] : 0) | 1u << i;
        tree.token[i] = pool.token[node];
        tree.parent[i] = up;
        tree.choice[i] = pool.choice[node];
        tree.value[i] = pool.value[node];
    }
    tree.count = count;
    pass.rows = count;
}

// Applies the soft cap in place, then lists the best tokens. One threadgroup of 1024 threads per row.
kernel void shortlist(device float* logits [[buffer(0)]], device Shortlist* out [[buffer(1)]], constant RoundArgs& round [[buffer(2)]],
                      constant float& cap [[buffer(3)]], constant PassArgs& pass [[buffer(4)]],
                      uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int kThreads = 1024;
    if (int(row) >= pass.rows) return;
    device float* x = logits + ulong(row) * kVocab;
    threadgroup float maxima[32];
    threadgroup atomic_int used;
    float top = -INFINITY;
    for (int i = t; i < kVocab; i += kThreads) {
        x[i] = cap * tanh(x[i] / cap);
        top = max(top, x[i]);
    }
    maxima[sg] = simd_max(top);
    if (t == 0) atomic_store_explicit(&used, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    top = simd_max(maxima[lane]);
    for (int i = t; i < kVocab; i += kThreads)
        if (x[i] >= top - round.margin) {
            const int at = atomic_fetch_add_explicit(&used, 1, memory_order_relaxed);
            if (at < LUNE_SHORTLIST) { out[row].ids[at] = i; out[row].logits[at] = x[i]; }
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) { out[row].count = atomic_load_explicit(&used, memory_order_relaxed); out[row].top = top; }
}

// Moves the KV of the accepted tree path into consecutive slots. id: 4 bytes of a cell, head.
kernel void move_kv(device uint* kv [[buffer(0)]], constant MoveArgs& a [[buffer(1)]], constant RoundArgs& round [[buffer(2)]], uint2 id [[thread_position_in_grid]]) {
    const int parts = a.width / 4;
    for (int i = 0; i < round.move_count; ++i) {
        if (round.move_from[i] == i) continue;
        const ulong to = (ulong(id.y) * a.cells + (round.move_base + i) % a.cells) * parts, from = (ulong(id.y) * a.cells + (round.move_base + round.move_from[i]) % a.cells) * parts;
        kv[to + id.x] = kv[from + id.x];
    }
}

// Quantized rows back to float, for calibration. id: 4 dims, row.
kernel void dequantize_rows(device const packed_char4* x [[buffer(0)]], device const float* xs [[buffer(1)]], device packed_float4* out [[buffer(2)]],
                            constant int& dim [[buffer(3)]], uint2 id [[thread_position_in_grid]]) {
    const uint at = id.y * (dim / 4) + id.x;
    out[at] = float4(char4(x[at])) * xs[id.x / 16 * LUNE_ROWS + id.y];
}

// Copies the lane layout for the test.
kernel void lane_layout(device int* out [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    using XT = tensor<device int8_t, extents<int, 64, 32>, tensor_inline>;
    using WT = tensor<device int4b_format, extents<int, 64, 64>, tensor_inline>;
    auto t = op.get_destination_cooperative_tensor<XT, WT, int>();
    const Lane at(lane);
    int wrong = t.get_capacity() != 64;
    for (int i = 0; i < 64; ++i) {
        const auto id = t.get_multidimensional_index(i);
        const int j = i / 4;
        wrong += id[1] != int(at.row) + vector_row<64>(j) || id[0] != int(at.col) + vector_col<64>(j) + i % 4;
    }
    out[lane] = wrong;
}
