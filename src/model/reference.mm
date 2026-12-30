#include "model/reference.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace lune {
namespace {

struct MatmulArgs {
    int rows, in, out;
};
struct NormArgs {
    int dim;
    float eps;
    int scaled;
};
struct RopeArgs {
    int heads, head_dim, rotary_dims, position, position_step;
    float theta;
};
struct AttentionArgs {
    int heads, kv_heads, head_dim, cells, window, position, newest;
};

float bf16(const std::byte* p) {
    uint16_t half;
    std::memcpy(&half, p, 2);
    const uint32_t bits = uint32_t(half) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

std::string layer_name(int i) { return "model.language_model.layers." + std::to_string(i) + "."; }

float* floats(id<MTLBuffer> b) { return static_cast<float*>(b.contents); }

}  // namespace

ReferenceModel::ReferenceModel(const MetalContext& ctx, const Safetensors& target, const Safetensors& drafter,
                               int max_rows, int sliding_cells, int global_cells)
    : ctx_(ctx), target_(target), drafter_(drafter), max_rows_(max_rows) {
    for (int i = 0; i < cfg::kLayers; ++i) {
        const cfg::Attention& a = cfg::attention(i);
        const int cells = cfg::is_global(i) ? global_cells : sliding_cells;
        // A pass writes its KV before reading, so the ring must hold a full window plus the new rows.
        if (!cfg::is_global(i) && cells < cfg::kWindow + std::max(max_rows - 1, 1)) fatal("sliding ring too small for max_rows");
        kv_[i] = {activations(cells, a.kv_heads * a.head_dim), activations(cells, a.kv_heads * a.head_dim), cells};
    }
    normed_ = activations(max_rows, cfg::kHidden);
    residual_ = activations(max_rows, cfg::kHidden);
    q_ = activations(max_rows, cfg::kHeads * cfg::kGlobal.head_dim);
    attended_ = activations(max_rows, cfg::kHeads * cfg::kGlobal.head_dim);
    k_ = activations(max_rows, cfg::kSliding.kv_heads * cfg::kSliding.head_dim);
    v_ = activations(max_rows, cfg::kSliding.kv_heads * cfg::kSliding.head_dim);
    gate_ = activations(max_rows, cfg::kFfn);
    up_ = activations(max_rows, cfg::kFfn);
    draft_x_ = activations(1, cfg::kDraftHidden);
    draft_in_ = activations(1, 2 * cfg::kHidden);
    matmul_ = ctx.pipeline("ref_matmul");
    rmsnorm_ = ctx.pipeline("ref_rmsnorm");
    rope_ = ctx.pipeline("ref_rope");
    attention_ = ctx.pipeline("ref_attention");
    geglu_ = ctx.pipeline("ref_geglu");
    add_scale_ = ctx.pipeline("ref_add_scale");
    softcap_ = ctx.pipeline("ref_softcap");
}

id<MTLBuffer> ReferenceModel::activations(int rows, int width) const {
    return ctx_.buffer(size_t(rows) * size_t(width) * 4, MTLResourceStorageModeShared, "reference");
}

ReferenceModel::Slice ReferenceModel::weight(const Safetensors& from, const std::string& name) const {
    const Safetensors::Tensor& t = from.at(name);
    if (t.dtype != "BF16") fatal(("expected BF16: " + name).c_str());
    // Tensors are not page aligned in the file. Wrap the surrounding pages without copying.
    const uintptr_t page = uintptr_t(getpagesize());
    const uintptr_t start = reinterpret_cast<uintptr_t>(t.data), base = start / page * page;
    const size_t length = (start + t.bytes - base + page - 1) / page * page;
    id<MTLBuffer> b = [ctx_.device() newBufferWithBytesNoCopy:reinterpret_cast<void*>(base)
                                                       length:length
                                                      options:MTLResourceStorageModeShared
                                                  deallocator:nil];
    if (!b) fatal(("cannot wrap weights: " + name).c_str());
    return {b, start - base};
}

template <class F>
void ReferenceModel::run(F&& encode) const {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx_.queue() commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        encode(e);
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) fatal("reference pass failed", cb.error);
    }
}

void ReferenceModel::matmul(Encoder e, id<MTLBuffer> x, size_t x_offset, Slice w, id<MTLBuffer> y, int rows, int in,
                            int out) const {
    const MatmulArgs args{rows, in, out};
    [e setComputePipelineState:matmul_];
    [e setBuffer:x offset:x_offset atIndex:0];
    [e setBuffer:w.buffer offset:w.offset atIndex:1];
    [e setBuffer:y offset:0 atIndex:2];
    [e setBytes:&args length:sizeof args atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(NSUInteger(out + 63) / 64, NSUInteger(rows + 31) / 32, 1)
        threadsPerThreadgroup:MTLSizeMake(matmul_.threadExecutionWidth * 4, 1, 1)];
}

void ReferenceModel::rmsnorm(Encoder e, id<MTLBuffer> x, Slice w, id<MTLBuffer> y, int rows, int dim) const {
    const NormArgs args{dim, cfg::kNormEps, w.buffer != nil};
    [e setComputePipelineState:rmsnorm_];
    [e setBuffer:x offset:0 atIndex:0];
    [e setBuffer:w.buffer ? w.buffer : x offset:w.offset atIndex:1];
    [e setBuffer:y offset:0 atIndex:2];
    [e setBytes:&args length:sizeof args atIndex:3];
    [e dispatchThreads:MTLSizeMake(NSUInteger(rows), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void ReferenceModel::rope(Encoder e, id<MTLBuffer> x, const cfg::Attention& a, int heads, int rows, int position) const {
    const RopeArgs args{heads, a.head_dim, a.rotary_dims, position, 1, a.rope_theta};
    [e setComputePipelineState:rope_];
    [e setBuffer:x offset:0 atIndex:0];
    [e setBytes:&args length:sizeof args atIndex:1];
    [e dispatchThreads:MTLSizeMake(NSUInteger(a.rotary_dims) / 2, NSUInteger(heads), NSUInteger(rows))
        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
}

void ReferenceModel::attention(Encoder e, id<MTLBuffer> q, const KV& kv, id<MTLBuffer> out, const cfg::Attention& a,
                               int rows, int position, int newest) const {
    const AttentionArgs args{cfg::kHeads, a.kv_heads, a.head_dim, kv.cells, a.window, position, newest};
    [e setComputePipelineState:attention_];
    [e setBuffer:q offset:0 atIndex:0];
    [e setBuffer:kv.k offset:0 atIndex:1];
    [e setBuffer:kv.v offset:0 atIndex:2];
    [e setBuffer:out offset:0 atIndex:3];
    [e setBytes:&args length:sizeof args atIndex:4];
    [e dispatchThreads:MTLSizeMake(cfg::kHeads, NSUInteger(rows), 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void ReferenceModel::add_scale(Encoder e, id<MTLBuffer> x, id<MTLBuffer> r, int count, float scale) const {
    [e setComputePipelineState:add_scale_];
    [e setBuffer:x offset:0 atIndex:0];
    [e setBuffer:r offset:0 atIndex:1];
    [e setBuffer:x offset:0 atIndex:2];
    [e setBytes:&scale length:4 atIndex:3];
    [e dispatchThreads:MTLSizeMake(NSUInteger(count), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void ReferenceModel::ffn(Encoder e, const Safetensors& from, const std::string& p, id<MTLBuffer> x, int rows, int hidden,
                         int inner, float scale) const {
    rmsnorm(e, x, weight(from, p + "pre_feedforward_layernorm.weight"), normed_, rows, hidden);
    matmul(e, normed_, 0, weight(from, p + "mlp.gate_proj.weight"), gate_, rows, hidden, inner);
    matmul(e, normed_, 0, weight(from, p + "mlp.up_proj.weight"), up_, rows, hidden, inner);
    [e setComputePipelineState:geglu_];
    [e setBuffer:gate_ offset:0 atIndex:0];
    [e setBuffer:up_ offset:0 atIndex:1];
    [e dispatchThreads:MTLSizeMake(NSUInteger(rows) * NSUInteger(inner), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    matmul(e, gate_, 0, weight(from, p + "mlp.down_proj.weight"), residual_, rows, inner, hidden);
    rmsnorm(e, residual_, weight(from, p + "post_feedforward_layernorm.weight"), residual_, rows, hidden);
    add_scale(e, x, residual_, rows * hidden, scale);
}

void ReferenceModel::layer(int index, id<MTLBuffer> x, int rows, int position) {
    if (rows > max_rows_) fatal("too many rows");
    const cfg::Attention& a = cfg::attention(index);
    const std::string p = layer_name(index);
    const int kv_width = a.kv_heads * a.head_dim, q_width = cfg::kHeads * a.head_dim;
    const KV& kv = kv_[index];
    if (cfg::is_global(index) && position + rows > kv.cells) fatal("global KV is full");

    run([&](Encoder e) {
        rmsnorm(e, x, weight(target_, p + "input_layernorm.weight"), normed_, rows, cfg::kHidden);
        matmul(e, normed_, 0, weight(target_, p + "self_attn.q_proj.weight"), q_, rows, cfg::kHidden, q_width);
        matmul(e, normed_, 0, weight(target_, p + "self_attn.k_proj.weight"), k_, rows, cfg::kHidden, kv_width);
        // Global layers have no v_proj: values are the unscaled norm of the same projection.
        if (cfg::is_global(index)) {
            rmsnorm(e, k_, {nil, 0}, v_, rows * a.kv_heads, a.head_dim);
        } else {
            matmul(e, normed_, 0, weight(target_, p + "self_attn.v_proj.weight"), v_, rows, cfg::kHidden, kv_width);
            rmsnorm(e, v_, {nil, 0}, v_, rows * a.kv_heads, a.head_dim);
        }
        rmsnorm(e, q_, weight(target_, p + "self_attn.q_norm.weight"), q_, rows * cfg::kHeads, a.head_dim);
        rmsnorm(e, k_, weight(target_, p + "self_attn.k_norm.weight"), k_, rows * a.kv_heads, a.head_dim);
        rope(e, q_, a, cfg::kHeads, rows, position);
        rope(e, k_, a, a.kv_heads, rows, position);
    });
    for (int r = 0; r < rows; ++r) {
        const size_t cell = size_t((position + r) % kv.cells) * size_t(kv_width), row = size_t(r) * size_t(kv_width);
        std::memcpy(floats(kv.k) + cell, floats(k_) + row, size_t(kv_width) * 4);
        std::memcpy(floats(kv.v) + cell, floats(v_) + row, size_t(kv_width) * 4);
    }
    run([&](Encoder e) {
        attention(e, q_, kv, attended_, a, rows, position, -1);
        matmul(e, attended_, 0, weight(target_, p + "self_attn.o_proj.weight"), residual_, rows, q_width, cfg::kHidden);
        rmsnorm(e, residual_, weight(target_, p + "post_attention_layernorm.weight"), residual_, rows, cfg::kHidden);
        add_scale(e, x, residual_, rows * cfg::kHidden, 1.0f);
        ffn(e, target_, p, x, rows, cfg::kHidden, cfg::kFfn, bf16(target_.at(p + "layer_scalar").data));
    });
}

void ReferenceModel::final_norm(id<MTLBuffer> x, int rows) {
    run([&](Encoder e) { rmsnorm(e, x, weight(target_, "model.language_model.norm.weight"), x, rows, cfg::kHidden); });
}

void ReferenceModel::logits(id<MTLBuffer> hidden, int first_row, int rows, id<MTLBuffer> out) {
    run([&](Encoder e) {
        matmul(e, hidden, size_t(first_row) * cfg::kHidden * 4, weight(target_, "model.language_model.embed_tokens.weight"),
               out, rows, cfg::kHidden, cfg::kVocab);
        const float cap = cfg::kLogitCap;
        [e setComputePipelineState:softcap_];
        [e setBuffer:out offset:0 atIndex:0];
        [e setBytes:&cap length:4 atIndex:1];
        [e dispatchThreads:MTLSizeMake(NSUInteger(rows) * cfg::kVocab, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    });
}

void ReferenceModel::embed(const int32_t* tokens, int rows, id<MTLBuffer> out) const {
    const Safetensors::Tensor& t = target_.at("model.language_model.embed_tokens.weight");
    const float scale = std::sqrt(float(cfg::kHidden));
    for (int r = 0; r < rows; ++r) {
        const std::byte* row = t.data + size_t(tokens[r]) * cfg::kHidden * 2;
        for (int d = 0; d < cfg::kHidden; ++d) floats(out)[size_t(r) * cfg::kHidden + size_t(d)] = bf16(row + d * 2) * scale;
    }
}

void ReferenceModel::draft(int32_t token, id<MTLBuffer> state, int position, id<MTLBuffer> out_logits) {
    embed(&token, 1, draft_in_);
    std::memcpy(floats(draft_in_) + cfg::kHidden, state.contents, cfg::kHidden * 4);
    run([&](Encoder e) {
        matmul(e, draft_in_, 0, weight(drafter_, "pre_projection.weight"), draft_x_, 1, 2 * cfg::kHidden, cfg::kDraftHidden);
        for (int i = 0; i < cfg::kDraftLayers; ++i) {
            const bool global = cfg::is_draft_global(i);
            const cfg::Attention& a = global ? cfg::kGlobal : cfg::kDraftSliding;
            const KV& kv = kv_[global ? cfg::kSharedGlobal : cfg::kSharedSliding];
            const std::string p = "model.layers." + std::to_string(i) + ".";
            const int q_width = cfg::kHeads * a.head_dim;
            rmsnorm(e, draft_x_, weight(drafter_, p + "input_layernorm.weight"), normed_, 1, cfg::kDraftHidden);
            matmul(e, normed_, 0, weight(drafter_, p + "self_attn.q_proj.weight"), q_, 1, cfg::kDraftHidden, q_width);
            rmsnorm(e, q_, weight(drafter_, p + "self_attn.q_norm.weight"), q_, cfg::kHeads, a.head_dim);
            rope(e, q_, a, cfg::kHeads, 1, position);
            attention(e, q_, kv, attended_, a, 1, position, position - 1);
            matmul(e, attended_, 0, weight(drafter_, p + "self_attn.o_proj.weight"), residual_, 1, q_width, cfg::kDraftHidden);
            rmsnorm(e, residual_, weight(drafter_, p + "post_attention_layernorm.weight"), residual_, 1, cfg::kDraftHidden);
            add_scale(e, draft_x_, residual_, cfg::kDraftHidden, 1.0f);
            ffn(e, drafter_, p, draft_x_, 1, cfg::kDraftHidden, cfg::kDraftFfn, bf16(drafter_.at(p + "layer_scalar").data));
        }
        rmsnorm(e, draft_x_, weight(drafter_, "model.norm.weight"), draft_x_, 1, cfg::kDraftHidden);
        matmul(e, draft_x_, 0, weight(drafter_, "model.embed_tokens.weight"), out_logits, 1, cfg::kDraftHidden, cfg::kVocab);
        matmul(e, draft_x_, 0, weight(drafter_, "post_projection.weight"), state, 1, cfg::kDraftHidden, cfg::kHidden);
    });
}

}  // namespace lune
