#pragma once
#include <cstring>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "../kernels/engine_types.h"
#include "metal/context.h"
#include "model/config.h"
#include "model/weights.h"

namespace lune {

// The fast forward pass. All memory is reserved in the constructor.
// KV slot s holds the token at position s. A pass at `base` writes slots base ... base + rows - 1.
class Engine {
public:
    static constexpr int kMaxRows = LUNE_ROWS;  // prefill
    static constexpr int kDecodeRows = 16;      // same cost for 1 to 16 rows

    Engine(const MetalContext& ctx, const std::string& weights, int context_cells, int sliding_cells = 4096);
    ~Engine();  // gives all memory back
    Engine(const Engine&) = delete;

    // Runs tokens at positions base, base + 1, ... and waits. With Logits::All, logits(row) holds every row.
    enum class Logits { None, Last, All };
    void forward(std::span<const int32_t> tokens, int base, Logits want);
    const float* logits(int row = 0) const { return static_cast<const float*>(logits_.contents) + size_t(row) * cfg::kVocab; }

    // One speculative round: drafts a tree of guesses after last_token, then runs the target on all of them at slots base + node.
    //   last_token: the newest token, at position base; its KV does not exist yet.
    //   path: rows of the previous round that were accepted, path[0] = 0. Their KV moves to consecutive slots first, and the
    //   drafter continues from the hidden state of the last one. After forward(), pass {last row} and path_is_state_only.
    struct Drafting {
        int steps = 12;  // at most; 0: no drafting
        float min_p = 0.002f, temperature = 1.3f;
        uint32_t seed = 0;
        float margin = 3.0f;  // how far below the best logit the target shortlist reaches
        float worth = 0.2f;  // see DraftSampling
        bool common_only = false;  // score only draft_common() tokens, which is faster
    };
    void round(int32_t last_token, int base, std::span<const int> path, bool path_is_state_only, const Drafting& how);
    const DraftTree& tree() const { return *static_cast<const DraftTree*>(tree_.contents); }
    int steps_used() const { return static_cast<const DraftStep*>(draft_step_.contents)->step; }
    const DraftChoice& choice(int index) const { return static_cast<const DraftChoice*>(choices_.contents)[index]; }
    const Shortlist& shortlist(int node) const { return static_cast<const Shortlist*>(shortlists_.contents)[node]; }

    int context_cells() const { return global_cells_; }
    int sliding_cells() const { return sliding_cells_; }
    // The KV of a layer, [head][cell][cell_bytes]. Slot s lives in cell s % cells.
    struct KvView {
        std::byte* data;
        int heads, cells;
        size_t cell_bytes;
    };
    static constexpr int kKvParts = 4;  // K as int8, V / kv_factors as int8 + 128, float scale per K, float2 (scale, sum) per V
    KvView kv(int layer, int part) const;
    static constexpr size_t kv_bytes(const cfg::Attention& a, int part) { return part == 0 ? size_t(a.rotary_dims) : part == 1 ? size_t(a.head_dim) : part == 2 ? 4 : 8; }  // per vector
    void read_kv(int layer, bool value, int head, int first, int count, float* out) const;  // as floats, [slot][dim]
    // Fixed factors by which V is divided before it is stored, [head][dim].
    const float* kv_factors(int layer) const { return static_cast<const float*>(kv_factors_.contents) + size_t(layer) * cfg::kKvFactors; }
    // Published dim of each dim of the residual stream or of the neurons of a layer, see model/layout.h.
    std::vector<int> hidden_order() const { return order("order.hidden"); }
    std::vector<int> ffn_order(int layer) const { return order("layers." + std::to_string(layer) + ".order.ffn"); }
    // Tokens in the order of the drafter's logits. The first draft_common() cover English text.
    std::span<const int32_t> draft_tokens() const { return {static_cast<const int32_t*>(draft_tokens_.contents), size_t(cfg::kVocab)}; }
    int draft_common() const { return draft_common_; }
    size_t bytes_reserved() const { return reserved_; }
    double last_gpu_ms() const { return gpu_ms_; }

    // Runs every step between barriers on its own and returns GPU milliseconds per kind of step.
    std::map<std::string, double> profile(int rows, int base);
    std::map<std::string, double> profile_round(int steps, int base);

    // For tests: runs one layer on float rows instead of tokens and returns its output rows.
    void embed(std::span<const int32_t> tokens, float* out);
    // With a tap, also copies what one kind of matrix of the layer gets as input.
    enum class Tap { None, Attention, Output, Ffn, Down };
    void reserve_capture() { captured_ = reserve(size_t(kMaxRows) * cfg::kFfn * 4, "captured", true); }
    void run_layer(int index, const float* in, int rows, int base, float* out, Tap tap = Tap::None, float* tapped = nullptr);
    float key_scale(int layer) const { return layers_[size_t(layer)].k_scale; }
    void set_state(const float* hidden);  // hidden state row 0 for the next round()
    void clear_state() { std::memset(hidden_.contents, 0, cfg::kHidden * 4); }
    const float* hidden() const { return static_cast<const float*>(hidden_.contents); }  // normalized last states of the last pass
    const float* draft_logits(int row) const  /* in the order of draft_tokens() */ { return static_cast<const float*>(draft_logits_.contents) + size_t(row) * cfg::kVocab; }

private:
    using Encoder = id<MTLComputeCommandEncoder>;
    struct Slice {
        id<MTLBuffer> buffer;
        size_t offset = 0;
    };
    struct Matrix {
        size_t offset = 0;
        int out = 0, in = 0, bits = 0, fine_in = 0, fine_out = 0;
    };
    struct Block {  // a transformer layer of the target or the drafter
        Matrix q, k, v, o, gate, up, down;
        size_t pre_attn, post_attn, pre_ffn, post_ffn;
        float q_scale, k_scale, scalar;
        bool global, drafter;
        int kv_layer;         // layer of the target whose KV it uses
        id<MTLBuffer> kv[4];  // K, V, scales of K, scales of V
    };
    static constexpr size_t kPassStride = 1024;
    static constexpr int kValueParts = 16, kPartsFrom = 400;  // long contexts sum the values in parts, from this many chunks on (measured)
    struct Pass {
        int rows, base;
        int slot;  // index into pass_: 0 target, 1 drafter
        int slack = 0;  // the pass may really start up to this many slots after base
        int tile() const { return rows <= 16 ? 16 : 32; }
        int row_stride() const { return rows <= 8 ? 8 : (rows + 15) / 16 * 16; }  // attention takes 16 or 32 queries at a time
    };

    id<MTLBuffer> reserve(size_t bytes, const char* label, bool shared = false);
    Matrix matrix(const std::string& name) const;
    float scalar(const std::string& name) const;
    std::vector<int> order(const std::string& name) const;
    Block block(const std::string& prefix, bool global, bool drafter);
    id<MTLComputePipelineState> pso(const std::string& name);
    void set_pass(int base, int rows, bool tree = false);
    PassArgs& pass_args(int slot) const { return *reinterpret_cast<PassArgs*>(static_cast<std::byte*>(pass_.contents) + slot * kPassStride); }
    void barrier(__strong Encoder& e, const char* finished);
    void bind(Encoder e, int index, id<MTLBuffer> b, size_t offset = 0) const { [e setBuffer:b offset:offset atIndex:NSUInteger(index)]; }
    void bind_pass(Encoder e, int index, const Pass& p) const { bind(e, index, pass_, size_t(p.slot) * kPassStride); }

    void encode_matmul(__strong Encoder& e, const Matrix& w, Slice x, Slice xs, Slice y, const Pass& p, int outputs = 0);
    void encode_residual(__strong Encoder& e, id<MTLBuffer> h, id<MTLBuffer> residual, size_t w1, size_t w2, float scale, int dim, id<MTLBuffer> store, const Pass& p);
    void encode_embed(__strong Encoder& e, int rows);
    void encode_block(__strong Encoder& e, const Block& b, const Pass& p, id<MTLBuffer> h, size_t next_norm, id<MTLBuffer> store);
    void encode_attention(__strong Encoder& e, const Block& b, const cfg::Attention& a, const Pass& p);
    void capture(__strong Encoder& e, Tap at, Slice x, Slice xs, int dim, const Pass& p);
    void encode_target(__strong Encoder& e, const Pass& p);
    void encode_round(__strong Encoder& e, int steps, bool common_only, int base, int slack);
    void encode_draft_step(__strong Encoder& e, int step, int steps, bool common_only, int base, int slack);
    std::map<std::string, double> profiled(void (^prepare)(), void (^encode)(__strong Encoder& e));
    void prepare_round(int32_t last_token, int base, std::span<const int> path, bool path_is_state_only, const Drafting& how);
    template <class F>
    void run(F&& encode);
    void finish(id<MTLCommandBuffer> cb);
    struct Encoded {
        id<MTLCommandBuffer> commands;
        int steps = 0;
        bool common_only = false;
        int base = 0, slack = 0;
    };
    Encoded encoded_round(int steps, bool common_only, int base, int slack);

    const MetalContext& ctx_;
    WeightIndex index_;
    int global_cells_, sliding_cells_;
    int draft_common_ = 0;
    size_t reserved_ = 0;
    double gpu_ms_ = 0;
    std::map<std::string, double>* profile_ = nullptr;
    std::string profile_prefix_;
    id<MTLCommandBuffer> profiled_;
    id<MTLResidencySet> residency_;
    std::map<std::string, id<MTLComputePipelineState>> pipelines_;

    id<MTLBuffer> weights_, kv_factors_;
    std::vector<Block> layers_, draft_layers_;
    Matrix head_, draft_pre_, draft_post_, draft_head_;
    size_t final_norm_, draft_final_norm_;

    // Activations. x8 / xs: quantized rows and their scales.
    id<MTLBuffer> h_, x8_, xs_, yq_, yk_, yv_, q_, qs_, scores_, stats_, attn_weights_, value_parts_, attn8_, attns_, residual_, ffn8_, ffns_, hidden_, logits_;
    id<MTLBuffer> draft_h_, draft_states_, draft_logits_, draft_tokens_, draft_step_, round_args_, pool_, tree_, choices_, shortlists_;
    id<MTLBuffer> tokens_, pass_, rope_[2];
    id<MTLBuffer> captured_;
    Tap tap_ = Tap::None;
    Encoded next_;  // the next round, if it is encoded already
};

}  // namespace lune
