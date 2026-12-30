// Speed of long-context attention products with fp16 and int8 keys / values. M queries at a time, 64-key chunks, D dims.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct Args { int queries, keys; };

// Scores: q [queries][D] x k [keys][D]. Threadgroup: query tile, chunk.
template <int M, int N, int D, typename QT, typename KT, typename AT>
kernel void scores(device QT* q [[buffer(0)]], device KT* k [[buffer(1)]], device half4* out [[buffer(2)]], constant Args& a [[buffer(3)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr auto desc = matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    using Q = tensor<device QT, extents<int, D, M>, tensor_inline>;
    using K = tensor<device KT, extents<int, D, N>, tensor_inline>;
    Q Qt(q + tg.x * M * D, extents<int, D, M>(), array<int, 2>{1, D});
    K Kt(k + ulong(tg.y) * N * D, extents<int, D, N>(), array<int, 2>{1, D});
    auto acc = op.template get_destination_cooperative_tensor<Q, K, AT>();
    op.run(Qt, Kt, acc);
    device half4* o = out + ((ulong(tg.y) * a.queries + tg.x * M) * N + lane * (M * N / 32)) / 4;
    for (int i = 0; i < M * N / 128; ++i) o[i] = half4(half(acc[i * 4]), half(acc[i * 4 + 1]), half(acc[i * 4 + 2]), half(acc[i * 4 + 3]));
}
#define S(M, N, D, Q, K, A, NAME) template [[host_name(NAME)]] kernel void scores<M, N, D, Q, K, A>(device Q*, device K*, device half4*, constant Args&, uint2, uint);
S(32, 32, 512, half, half, float, "s_half_32x32x512")
S(32, 64, 512, half, half, float, "s_half_32x64x512")
S(32, 32, 512, int8_t, int8_t, int, "s_int8_32x32x512")
S(32, 64, 512, int8_t, int8_t, int, "s_int8_32x64x512")
S(32, 32, 256, half, half, float, "s_half_32x32x256")
S(32, 32, 256, int8_t, int8_t, int, "s_int8_32x32x256")
S(16, 32, 512, int8_t, int8_t, int, "s_int8_16x32x512")
S(64, 32, 512, int8_t, int8_t, int, "s_int8_64x32x512")

// Values: p [chunk][queries][64] x v [keys][D]. Threadgroup: query tile, 64 dims.
template <int M, typename PT, typename VT, typename AT>
kernel void values(device PT* p [[buffer(0)]], device VT* v [[buffer(1)]], device float4* out [[buffer(2)]], constant Args& a [[buffer(3)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    constexpr int D = 512, N = 64;
    constexpr auto desc = matmul2d_descriptor(M, N, 64, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    using P = tensor<device PT, extents<int, 64, M>, tensor_inline>;
    using V = tensor<device VT, extents<int, N, 64>, tensor_inline>;
    float4 total[M * N / 128] = {};
    const int chunks = a.keys / 64;
    for (int c = chunks * sg / nsg; c < int(chunks * (sg + 1) / nsg); ++c) {
        P Pt(p + (ulong(c) * a.queries + tg.x * M) * 64, extents<int, 64, M>(), array<int, 2>{1, 64});
        V Vt(v + ulong(c) * 64 * D + tg.y * N, extents<int, N, 64>(), array<int, 2>{1, D});
        auto acc = op.template get_destination_cooperative_tensor<P, V, AT>();
        op.run(Pt, Vt, acc);
        for (int i = 0; i < M * N / 128; ++i) total[i] += float4(acc[i * 4], acc[i * 4 + 1], acc[i * 4 + 2], acc[i * 4 + 3]);
    }
    device float4* o = out + (tg.x * 8 + tg.y) * 8192 / 16 + sg * 32 + lane;
    float4 s = 0;
    for (int i = 0; i < M * N / 128; ++i) s += total[i];
    *o = s;
}
#define V(M, P, W, A, NAME) template [[host_name(NAME)]] kernel void values<M, P, W, A>(device P*, device W*, device float4*, constant Args&, uint2, uint, uint, uint);
V(32, half, half, float, "v_half_half") V(32, half, int8_t, float, "v_half_int8") V(32, uint8_t, uint8_t, int, "v_uint8_uint8")
V(32, int8_t, int8_t, int, "v_int8_int8")
