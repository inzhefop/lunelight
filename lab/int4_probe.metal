#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
template <int KS, bool STRIDE64>
kernel void probe(device half* x [[buffer(0)]], device uchar* w [[buffer(1)]], device float* y [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    constexpr auto desc = matmul2d_descriptor(16, 32, KS, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    using XE = extents<int, KS, 16>;
    using WE = extents<int, STRIDE64 ? 64 : 256, 32>;
    tensor<device int4b_format, WE, tensor_inline> W(w, WE(), array<int, 2>{1, STRIDE64 ? 64 : 256});
    tensor<device half, XE, tensor_inline> X(x, XE(), array<int, 2>{1, 256});
    tensor<device float, extents<int, 32, 16>, tensor_inline> Y(y, extents<int, 32, 16>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(X), decltype(W), float>();
    op.run(X, W, acc);
    acc.store(Y);
}
template [[host_name("k64")]] kernel void probe<64, false>(device half*, device uchar*, device float*, uint);
template [[host_name("k32")]] kernel void probe<32, false>(device half*, device uchar*, device float*, uint);
template [[host_name("k256")]] kernel void probe<256, false>(device half*, device uchar*, device float*, uint);
template [[host_name("s64")]] kernel void probe<64, true>(device half*, device uchar*, device float*, uint);
kernel void idx(device half* x [[buffer(0)]], device uchar* w [[buffer(1)]], device float* y [[buffer(2)]], uint t [[thread_index_in_simdgroup]]) {
    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device int4b_format, extents<int, 64, 32>, tensor_inline> W(w, extents<int, 64, 32>(), array<int, 2>{1, 256});
    tensor<device half, extents<int, 64, 16>, tensor_inline> X(x, extents<int, 64, 16>(), array<int, 2>{1, 256});
    auto acc = op.get_destination_cooperative_tensor<decltype(X), decltype(W), float>();
    op.run(X, W, acc);
    for (ushort i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) { auto id = acc.get_multidimensional_index(i); y[id[1] * 32 + id[0]] = acc[i]; }
    if (t < 8) y[512 + t] = acc.get_capacity() * 1000 + acc.get_multidimensional_index(1)[0] * 100 + acc.get_multidimensional_index(1)[1];
}
