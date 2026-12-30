#pragma once
#include "metal/context.h"
#include "model/config.h"
#include "model/safetensors.h"

namespace lune {

// Slow, simple forward pass over the original bf16 weights in float32. It exists to define correct behavior:
// fast kernels are compared with it, and it is compared with Hugging Face by tools/verify.mm.
// Weights are mapped from disk for one layer at a time, so the 61 GB model never has to fit in memory.
class ReferenceModel {
public:
    // KV rings hold `sliding_cells` and `global_cells` positions; position p lives in cell p % cells.
    // max_rows is the largest number of tokens per call.
    ReferenceModel(const MetalContext& ctx, const Safetensors& target, const Safetensors& drafter, int max_rows,
                   int sliding_cells, int global_cells);

    id<MTLBuffer> activations(int rows, int width) const;  // shared float buffer [rows, width]

    // x: [rows, kHidden], replaced by the layer's output. Writes KV for positions [position, position + rows).
    void layer(int index, id<MTLBuffer> x, int rows, int position);
    void final_norm(id<MTLBuffer> x, int rows);
    // logits: [rows, kVocab] for rows starting at first_row of the normalized hidden states.
    void logits(id<MTLBuffer> hidden, int first_row, int rows, id<MTLBuffer> out);
    void embed(const int32_t* tokens, int rows, id<MTLBuffer> out) const;  // scaled target embeddings

    // One drafter step for a token at `position`. state: [1, kHidden], replaced by the next state.
    void draft(int32_t token, id<MTLBuffer> state, int position, id<MTLBuffer> out_logits);

private:
    struct Slice {
        id<MTLBuffer> buffer;
        size_t offset;
    };
    struct KV {
        id<MTLBuffer> k, v;
        int cells;
    };
    using Encoder = id<MTLComputeCommandEncoder>;

    Slice weight(const Safetensors& from, const std::string& name) const;
    void matmul(Encoder e, id<MTLBuffer> x, size_t x_offset, Slice w, id<MTLBuffer> y, int rows, int in, int out) const;
    void rmsnorm(Encoder e, id<MTLBuffer> x, Slice w, id<MTLBuffer> y, int rows, int dim) const;
    void rope(Encoder e, id<MTLBuffer> x, const cfg::Attention& a, int heads, int rows, int position) const;
    void attention(Encoder e, id<MTLBuffer> q, const KV& kv, id<MTLBuffer> out, const cfg::Attention& a, int rows,
                   int position, int newest) const;
    void ffn(Encoder e, const Safetensors& from, const std::string& prefix, id<MTLBuffer> x, int rows, int hidden,
             int inner, float scale) const;
    void add_scale(Encoder e, id<MTLBuffer> x, id<MTLBuffer> r, int count, float scale) const;
    template <class F>
    void run(F&& encode) const;

    const MetalContext& ctx_;
    const Safetensors& target_;
    const Safetensors& drafter_;
    KV kv_[cfg::kLayers];
    int max_rows_;
    id<MTLBuffer> normed_, q_, k_, v_, attended_, gate_, up_, residual_, draft_x_, draft_in_;
    id<MTLComputePipelineState> matmul_, rmsnorm_, rope_, attention_, geglu_, add_scale_, softcap_;
};

}  // namespace lune
