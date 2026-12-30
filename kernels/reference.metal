// Reference kernels: float32 activations, bf16 weights, written for clarity. The fast kernels are tested against them.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct MatmulArgs {
    int rows, in, out;
};

// y[rows, out] = x[rows, in] * transpose(w[out, in]). One threadgroup computes a 32 x 64 tile.
kernel void ref_matmul(device float* x [[buffer(0)]],
                       device bfloat* w [[buffer(1)]],
                       device float* y [[buffer(2)]],
                       constant MatmulArgs& a [[buffer(3)]],
                       uint2 tg [[threadgroup_position_in_grid]]) {
    using Ext = dextents<int32_t, 2>;
    tensor<device float, Ext, tensor_inline> X(x, Ext(a.in, a.rows));
    tensor<device bfloat, Ext, tensor_inline> W(w, Ext(a.in, a.out));
    tensor<device float, Ext, tensor_inline> Y(y, Ext(a.out, a.rows));
    constexpr auto desc = matmul2d_descriptor(32, 64, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    const int row = tg.y * 32, col = tg.x * 64;
    auto xs = X.slice(0, row);
    auto ws = W.slice(0, col);
    auto ys = Y.slice(col, row);
    op.run(xs, ws, ys);
}

struct NormArgs {
    int dim;
    float eps;
    int scaled;
};

// y = x / rms(x) * weight, one thread per row.
kernel void ref_rmsnorm(device const float* x [[buffer(0)]],
                        device const bfloat* weight [[buffer(1)]],
                        device float* y [[buffer(2)]],
                        constant NormArgs& a [[buffer(3)]],
                        uint row [[thread_position_in_grid]]) {
    const ulong base = ulong(row) * a.dim;
    float sum = 0;
    for (int i = 0; i < a.dim; ++i) sum += x[base + i] * x[base + i];
    const float s = rsqrt(sum / a.dim + a.eps);
    for (int i = 0; i < a.dim; ++i) y[base + i] = x[base + i] * s * (a.scaled ? float(weight[i]) : 1.0f);
}

struct RopeArgs {
    int heads, head_dim, rotary_dims, position, position_step;
    float theta;
};

// Rotates x[row, head, head_dim] in place. Pairs are (i, i + head_dim / 2), as in Hugging Face's layout.
kernel void ref_rope(device float* x [[buffer(0)]],
                     constant RopeArgs& a [[buffer(1)]],
                     uint3 id [[thread_position_in_grid]]) {  // pair, head, row
    const float freq = exp(-log(a.theta) * (2.0f * id.x) / a.head_dim);
    const float angle = float(a.position + int(id.z) * a.position_step) * freq;
    const float c = cos(angle), s = sin(angle);
    device float* v = x + (ulong(id.z) * a.heads + id.y) * a.head_dim;
    const float p = v[id.x], q = v[id.x + a.head_dim / 2];
    v[id.x] = p * c - q * s;
    v[id.x + a.head_dim / 2] = q * c + p * s;
}

struct AttentionArgs {
    int heads, kv_heads, head_dim;
    int cells;       // KV ring size; position p lives in cell p % cells
    int window;      // 0: unlimited
    int position;    // position of query row 0
    int newest;      // -1: causal. Otherwise all rows see keys up to this position (drafter)
};

// out[row, head, head_dim]. Online softmax: rescales the running sum when a larger score appears.
kernel void ref_attention(device const float* q [[buffer(0)]],
                          device const float* k [[buffer(1)]],
                          device const float* v [[buffer(2)]],
                          device float* out [[buffer(3)]],
                          constant AttentionArgs& a [[buffer(4)]],
                          uint2 id [[thread_position_in_grid]]) {  // head, row
    const int position = a.position + int(id.y);
    const int last = a.newest < 0 ? position : a.newest;
    const int first = a.window ? max(0, position - a.window + 1) : 0;
    const int kv_head = id.x / (a.heads / a.kv_heads);
    device const float* query = q + (ulong(id.y) * a.heads + id.x) * a.head_dim;
    float acc[512];
    for (int d = 0; d < a.head_dim; ++d) acc[d] = 0;
    float top = -INFINITY, total = 0;
    for (int p = first; p <= last; ++p) {
        const ulong cell = (ulong(p % a.cells) * a.kv_heads + kv_head) * a.head_dim;
        float score = 0;
        for (int d = 0; d < a.head_dim; ++d) score += query[d] * k[cell + d];
        float keep = 1;
        if (score > top) {
            keep = exp(top - score);
            top = score;
        }
        const float weight = exp(score - top);
        total = total * keep + weight;
        for (int d = 0; d < a.head_dim; ++d) acc[d] = acc[d] * keep + weight * v[cell + d];
    }
    device float* o = out + (ulong(id.y) * a.heads + id.x) * a.head_dim;
    for (int d = 0; d < a.head_dim; ++d) o[d] = acc[d] / total;
}

// gate = gelu_tanh(gate) * up
kernel void ref_geglu(device float* gate [[buffer(0)]],
                      device const float* up [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    const float x = gate[i];
    const float inner = 0.7978845608f * (x + 0.044715f * x * x * x);
    gate[i] = 0.5f * x * (1.0f + tanh(clamp(inner, -20.0f, 20.0f))) * up[i];
}

// y = (x + r) * scale
kernel void ref_add_scale(device const float* x [[buffer(0)]],
                          device const float* r [[buffer(1)]],
                          device float* y [[buffer(2)]],
                          constant float& scale [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    y[i] = (x[i] + r[i]) * scale;
}

kernel void ref_softcap(device float* x [[buffer(0)]],
                        constant float& cap [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    x[i] = tanh(x[i] / cap) * cap;
}
