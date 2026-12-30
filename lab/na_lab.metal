// Speed only: which Neural Accelerator shapes and types are fastest for few rows? Panel of N outputs, blocks of 256 inputs.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct Args { int in, out, rows; };

// Lane layout of a destination tile, measured: 4 adjacent outputs per vector.
inline uint lane_row(uint lane) { return ((lane >> 1) & 3) | ((lane >> 4) << 2); }
inline uint lane_col(uint lane) { return (lane & 1) * 4 + ((lane >> 3) & 1) * 8; }


// Tile: N outputs x 64 inputs, int4 plane (32 bytes per output), optional 2-bit plane (16 bytes per output), N half scales.
// P: prefetch distance in tiles. weight = scale * (hi * 4 + lo) with the 2-bit plane, scale * hi without.
template <int M, int N, int Bits, int P>
kernel void nd(device int8_t* x [[buffer(0)]], device uchar* w [[buffer(1)]], device float* y [[buffer(2)]],
               device const half* xs [[buffer(3)]], constant Args& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
               uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint panel = tg * nsg + sg;
    if (int(panel) * N >= a.out) return;
    constexpr uint tile = N * (Bits * 8 + 2);
    const int ng = a.in / 64;
    device uchar* p = w + ulong(panel) * ng * tile;
    constexpr auto desc = matmul2d_descriptor(M, N, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    using XT = tensor<device int8_t, extents<int, 64, M>, tensor_inline>;
    using WT = tensor<device int4b_format, extents<int, 64, N>, tensor_inline>;
    using LT = tensor<device int2b_format, extents<int, 64, N>, tensor_inline>;
    constexpr int Q = M * N / 128;
    const uint row = lane_row(lane), col = lane_col(lane);
    float4 total[Q];
    #pragma clang loop unroll(full)
    for (int j = 0; j < Q; ++j) total[j] = 0;
    uint touch = 0;
    for (int g = 0; g < ng; ++g) {
        device uchar* b = p + g * tile;
        if (P > 0) touch |= *(device const uint*)(b + P * tile + lane * (tile / 32) / 4 * 4);
        WT W(b, extents<int, 64, N>(), array<int, 2>{1, 64});
        XT X(x + g * 64, extents<int, 64, M>(), array<int, 2>{1, a.in});
        auto acc = op.template get_destination_cooperative_tensor<XT, WT, int>();
        op.run(X, W, acc);
        if constexpr (Bits == 6) {
            LT L(b + N * 32, extents<int, 64, N>(), array<int, 2>{1, 64});
            auto low = op.template get_destination_cooperative_tensor<XT, LT, int>();
            op.run(X, L, low);
            #pragma clang loop unroll(full)
            for (int i = 0; i < Q * 4; ++i) acc[i] = acc[i] * 4 + low[i];
        }
        device const half4* s = (device const half4*)(b + N * Bits * 8 + col * 2);
        device const half* sx = xs + g * M;
        #pragma clang loop unroll(full)
        for (int j = 0; j < Q; ++j) {
            constexpr int C = N / 16;
            const int r = row + (j & 1) * 8 + j / (2 * C) * 16;
            total[j] += float4(acc[j * 4], acc[j * 4 + 1], acc[j * 4 + 2], acc[j * 4 + 3]) * (float4(s[(j / 2 % C) * 4]) * float(sx[r]));
        }
    }
    if (P > 0 && touch == 0x12345678) total[0] += 1;
    #pragma clang loop unroll(full)
    for (int j = 0; j < Q; ++j) {
        constexpr int C = N / 16;
        const int r = row + (j & 1) * 8 + j / (2 * C) * 16;
        *(device float4*)(y + r * a.out + panel * N + (j / 2 % C) * 16 + col) = total[j];
    }
}
#define V(M, N, B, P) template [[host_name("b" #B "_p" #P "_" #M "_" #N "_64")]] kernel void nd<M, N, B, P>(device int8_t*, device uchar*, device float*, device const half*, constant Args&, uint, uint, uint, uint);
V(8, 32, 4, 0) V(16, 32, 4, 0) V(16, 64, 4, 0) V(32, 32, 4, 0) V(64, 32, 4, 0) V(16, 32, 6, 0) V(32, 32, 6, 0) V(8, 32, 6, 0)
