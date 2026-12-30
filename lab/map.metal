#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
template <int M, int N, class X, class R>
kernel void m(device X* x [[buffer(0)]], device uchar* w [[buffer(1)]], device int* y [[buffer(2)]], uint t [[thread_index_in_simdgroup]]) {
    constexpr auto desc = matmul2d_descriptor(M, N, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    using WT = tensor<device int4b_format, extents<int, 64, N>, tensor_inline>;
    using XT = tensor<device X, extents<int, 64, M>, tensor_inline>;
    auto acc = op.template get_destination_cooperative_tensor<XT, WT, R>();
    if (t == 0) y[0] = acc.get_capacity();
    for (ushort i = 0; i < acc.get_capacity(); ++i) { auto id = acc.get_multidimensional_index(i); y[1 + t * 128 + i] = acc.is_valid_element(i) ? id[1] * 1000 + id[0] : -1; }
}
#define V(M, N) template [[host_name("i8_" #M "_" #N)]] kernel void m<M, N, int8_t, int>(device int8_t*, device uchar*, device int*, uint); template [[host_name("f_" #M "_" #N)]] kernel void m<M, N, half, float>(device half*, device uchar*, device int*, uint);
V(16, 32) V(16, 64) V(32, 32) V(32, 64) V(8, 64)
