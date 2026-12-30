// Kernel experiments. Weight block: 32 outputs x 256 inputs, int4 plane (4096 bytes, 128 per output) then per group of
// 64 inputs 32 half scales and 32 half offsets (512 bytes). A panel is all blocks of 32 outputs, in input order.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Args { int in, out, rows; };
constant uint kBlock = 4608;

// A: native int4 on the Neural Accelerators, scale applied per block in the shader.
template <int M>
kernel void lab_na(device half* x [[buffer(0)]], device uchar* w [[buffer(1)]], device float* y [[buffer(2)]],
                   device const float* sums [[buffer(3)]], constant Args& a [[buffer(4)]],
                   uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint nsg [[simdgroups_per_threadgroup]]) {
    const int ng = a.in / 64;
    const uint panel = tg * nsg + sg;
    if (int(panel) * 32 >= a.out) return;
    device uchar* p = w + ulong(panel) * (ng / 4) * kBlock;
    constexpr auto desc = matmul2d_descriptor(M, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    using XE = extents<int, 64, M>;
    using WE = extents<int, 64, 32>;
    using XT = tensor<device half, XE, tensor_inline>;
    using WT = tensor<device int4b_format, WE, tensor_inline>;
    auto acc = op.template get_destination_cooperative_tensor<XT, WT, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;
    for (int g = 0; g < ng; ++g) {
        device uchar* b = p + (g / 4) * kBlock;
        WT W(b + g % 4 * 32, WE(), array<int, 2>{1, 256});
        XT X(x + g * 64, XE(), array<int, 2>{1, a.in});
        auto part = op.template get_destination_cooperative_tensor<XT, WT, float>();
        op.run(X, W, part);
        device const half* s = (device const half*)(b + 4096) + g % 4 * 64;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto id = acc.get_multidimensional_index(i);
            acc[i] += part[i] * float(s[id[0]]) + float(s[32 + id[0]]) * sums[id[1] * ng + g];
        }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto id = acc.get_multidimensional_index(i);
        if (id[1] < a.rows) y[id[1] * a.out + panel * 32 + id[0]] = acc[i];
    }
}
#define NA(M) template [[host_name("lab_na_" #M)]] kernel void lab_na<M>(device half*, device uchar*, device float*, device const float*, constant Args&, uint, uint, uint);
NA(8) NA(16) NA(32)


// Two output rows of 32 consecutive weights for this lane, group g.
struct Pair { int4 a, b; };
inline Pair load_pair(device const uchar* p, int g, uint lane) {
    device const int4* v = (device const int4*)(p + (g / 4) * kBlock);  // 8 vectors per output
    const uint at = (lane / 2) * 8 + (g % 4) * 2 + (lane & 1);
    return {v[at], v[at + 128]};
}
inline half4 lo(int v) { return half4(short4((int4(v) << int4(28, 24, 20, 16)) >> 28)); }
inline half4 hi(int v) { return half4(short4((int4(v) << int4(12, 8, 4, 0)) >> 28)); }

// B: simdgroup matrices on the shader cores, up to 8 rows. Each simdgroup owns a panel.
kernel void lab_simd(device const half* x [[buffer(0)]], device const uchar* w [[buffer(1)]], device float* y [[buffer(2)]],
                     device const float* sums [[buffer(3)]], constant Args& a [[buffer(4)]],
                     uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     threadgroup half* scratch [[threadgroup(0)]]) {
    const int ng = a.in / 64;
    const uint panel = tg * nsg + sg;
    if (int(panel) * 32 >= a.out) return;
    device const uchar* p = w + ulong(panel) * (ng / 4) * kBlock;
    threadgroup half* tile = scratch + sg * 32 * 64;
    simdgroup_float8x8 acc[4];
    for (int n = 0; n < 4; ++n) acc[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int g = 0; g < ng; ++g) {
        const Pair q = load_pair(p, g, lane);
        device const half* s = (device const half*)(p + (g / 4) * kBlock + 4096) + g % 4 * 64;
        for (int h = 0; h < 2; ++h) {
            const uint o = lane / 2 + h * 16;
            const half sc = s[o], of = s[32 + o];
            const int4 v = h ? q.b : q.a;
            threadgroup half4* t = (threadgroup half4*)(tile + o * 64 + (lane & 1) * 32);
            for (int c = 0; c < 4; ++c) {
                t[c * 2] = lo(v[c]) * sc + of;
                t[c * 2 + 1] = hi(v[c]) * sc + of;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int k = 0; k < 64; k += 8) {
            simdgroup_half8x8 X;
            simdgroup_load(X, x + g * 64 + k, a.in);
            #pragma clang loop unroll(full)
            for (int n = 0; n < 4; ++n) {
                simdgroup_half8x8 W;
                simdgroup_load(W, tile + n * 8 * 64 + k, 64, ulong2(0), true);
                simdgroup_multiply_accumulate(acc[n], X, W, acc[n]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* o = (threadgroup float*)tile;
    for (int n = 0; n < 4; ++n) simdgroup_store(acc[n], o + n * 8, 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = 0; r < a.rows; ++r) y[r * a.out + panel * 32 + lane] = o[r * 32 + lane];
}

// C: plain vector code. A lane covers 32 weights of two outputs per group.
template <int R>
kernel void lab_vec(device const half* x [[buffer(0)]], device const uchar* w [[buffer(1)]], device float* y [[buffer(2)]],
                    device const float* sums [[buffer(3)]], constant Args& a [[buffer(4)]],
                    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const int ng = a.in / 64;
    const uint panel = tg * nsg + sg;
    if (int(panel) * 32 >= a.out) return;
    device const uchar* p = w + ulong(panel) * (ng / 4) * kBlock;
    float2 acc[R] = {};
    for (int g = 0; g < ng; ++g) {
        const Pair q = load_pair(p, g, lane);
        device const half* s = (device const half*)(p + (g / 4) * kBlock + 4096) + g % 4 * 64;
        half4 a0[4], a1[4], b0[4], b1[4];
        #pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) { a0[c] = lo(q.a[c]); a1[c] = hi(q.a[c]); b0[c] = lo(q.b[c]); b1[c] = hi(q.b[c]); }
        const uint o = lane / 2;
        const float2 sc = float2(s[o], s[16 + o]), of = float2(s[32 + o], s[48 + o]) * 0.5f;
        #pragma clang loop unroll(full)
        for (int r = 0; r < R; ++r) {
            device const half4* xs = (device const half4*)(x + r * a.in + g * 64 + (lane & 1) * 32);
            float2 d = 0;
            #pragma clang loop unroll(full)
            for (int c = 0; c < 4; ++c) {
                const float4 xa = float4(xs[c * 2]), xb = float4(xs[c * 2 + 1]);
                d.x += dot(float4(a0[c]), xa) + dot(float4(a1[c]), xb);
                d.y += dot(float4(b0[c]), xa) + dot(float4(b1[c]), xb);
            }
            acc[r] += d * sc + of * sums[r * ng + g];
        }
    }
    for (int r = 0; r < R; ++r) {
        const float2 t = acc[r] + float2(simd_shuffle_xor(acc[r].x, 1), simd_shuffle_xor(acc[r].y, 1));
        if ((lane & 1) == 0) {
            y[r * a.out + panel * 32 + lane / 2] = t.x;
            y[r * a.out + panel * 32 + 16 + lane / 2] = t.y;
        }
    }
}
#define VEC(R) template [[host_name("lab_vec_" #R)]] kernel void lab_vec<R>(device const half*, device const uchar*, device float*, device const float*, constant Args&, uint, uint, uint, uint);
VEC(1) VEC(2) VEC(4)
