#include "engine/engine.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>

#include "model/quant.h"

namespace lune {

static NSUInteger ns(int v) { return NSUInteger(v); }
static MTLSize size3(int x, int y = 1, int z = 1) { return MTLSizeMake(ns(x), ns(y), ns(z)); }
static const MTLSize kSimd = MTLSizeMake(32, 1, 1);

id<MTLBuffer> Engine::reserve(size_t bytes, const char* label, bool shared) {
    const MTLResourceOptions mode = shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
    id<MTLBuffer> b = ctx_.buffer((bytes + 16383) / 16384 * 16384, mode | MTLResourceHazardTrackingModeUntracked, label);
    [residency_ addAllocation:b];
    reserved_ += b.length;
    return b;
}

Engine::Matrix Engine::matrix(const std::string& name) const {
    const WeightEntry& e = index_.at(name);
    return {e.offset, e.out, e.in, e.bits, e.fine_in, e.fine_out};
}

std::vector<int> Engine::order(const std::string& name) const {
    const WeightEntry& e = index_.at(name);
    const float* v = reinterpret_cast<const float*>(static_cast<const std::byte*>(weights_.contents) + e.offset);
    return std::vector<int>(v, v + e.in);
}

float Engine::scalar(const std::string& name) const {
    return *reinterpret_cast<const float*>(static_cast<const std::byte*>(weights_.contents) + index_.at(name).offset);
}

id<MTLComputePipelineState> Engine::pso(const std::string& name) {
    __strong id<MTLComputePipelineState>& p = pipelines_[name];
    if (!p) p = ctx_.pipeline(name);
    return p;
}

static void load_file(const std::string& path, size_t start, std::byte* to, size_t bytes) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) fatal(("cannot open " + path).c_str());
    fcntl(fd, F_NOCACHE, 1);  // the weights must not also fill the file cache
    constexpr size_t kPart = size_t(64) << 20;
    std::atomic<size_t> next = 0;
    std::atomic<bool> failed = false;
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) threads.emplace_back([&] {
        for (size_t at; (at = next.fetch_add(kPart)) < bytes;)
            for (size_t done = 0, n = std::min(kPart, bytes - at); done < n;) {
                const ssize_t got = pread(fd, to + at + done, n - done, off_t(start + at + done));
                if (got <= 0) return void(failed = true);
                done += size_t(got);
            }
    });
    for (auto& t : threads) t.join();
    close(fd);
    if (failed) fatal(("cannot read " + path).c_str());
}

Engine::Engine(const MetalContext& ctx, const std::string& path, int context_cells, int sliding_cells)
    : ctx_(ctx), index_(WeightIndex::read(path)), global_cells_(context_cells), sliding_cells_(sliding_cells) {
    if (context_cells % LUNE_CHUNK || sliding_cells % LUNE_CHUNK) fatal("KV sizes must be multiples of 64");
    static_assert(kMaxRows == LUNE_ROWS);
    NSError* error = nil;
    residency_ = [ctx.device() newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
    if (!residency_) fatal("cannot create a residency set", error);

    weights_ = reserve(index_.data_bytes, "weights", true);
    load_file(path, index_.data_start, static_cast<std::byte*>(weights_.contents), index_.data_bytes);

    kv_factors_ = reserve(size_t(cfg::kLayers) * cfg::kKvFactors * 4, "kv.factors", true);
    std::memcpy(kv_factors_.contents, static_cast<const std::byte*>(weights_.contents) + index_.at("kv_factors").offset, size_t(cfg::kLayers) * cfg::kKvFactors * 4);

    for (int i = 0; i < cfg::kLayers; ++i) layers_.push_back(block("layers." + std::to_string(i) + ".", cfg::is_global(i), false));
    for (int i = 0; i < cfg::kDraftLayers; ++i) draft_layers_.push_back(block("draft.layers." + std::to_string(i) + ".", cfg::is_draft_global(i), true));
    head_ = matrix("head");
    draft_pre_ = matrix("draft.pre");
    draft_post_ = matrix("draft.post");
    draft_head_ = matrix("draft.head");
    final_norm_ = index_.at("norm.final").offset;
    draft_final_norm_ = index_.at("draft.norm.final").offset;

    // Kernels work on whole tiles of rows, so every row buffer has 16 spare rows.
    const size_t rows = kMaxRows + kDecodeRows, hidden = cfg::kHidden, ffn = cfg::kFfn, heads = size_t(cfg::kHeads) * size_t(cfg::kGlobal.head_dim);
    h_ = reserve(rows * hidden * 4, "h", true);
    x8_ = reserve(rows * hidden * 2, "x8");  // the drafter's input is twice as wide
    xs_ = reserve(rows * hidden * 2 / 64 * 4 + 4096, "xs");
    yq_ = reserve(rows * heads * 4, "yq");
    yk_ = reserve(rows * 4096 * 4, "yk");
    yv_ = reserve(rows * 4096 * 4, "yv");
    q_ = reserve(rows * heads, "q");
    qs_ = reserve(rows * cfg::kHeads * 16, "qs");
    const size_t chunks = size_t(global_cells_ / LUNE_CHUNK) + 1, queries = 4 * 8 * kMaxRows;
    scores_ = reserve(chunks * queries * LUNE_CHUNK, "attention.p");
    stats_ = reserve(chunks * queries * 16, "attention.stats");
    attn_weights_ = reserve(chunks * queries * 8, "attention.weights");
    attn8_ = reserve(rows * heads, "attn8");
    value_parts_ = reserve(rows * heads * 4 * kValueParts, "value parts");
    attns_ = reserve(rows * heads / 64 * 4 + 4096, "attns");
    residual_ = reserve(rows * hidden * 4, "residual");
    ffn8_ = reserve(rows * ffn, "ffn8");
    ffns_ = reserve(rows * ffn / 64 * 4 + 4096, "ffns");
    hidden_ = reserve(rows * hidden * 4, "hidden", true);
    logits_ = reserve(size_t(kDecodeRows) * cfg::kVocab * 4, "logits", true);
    tokens_ = reserve(rows * 4, "tokens", true);
    pass_ = reserve(4096, "pass", true);
    static_assert(sizeof(PassArgs) <= kPassStride);
    rope_[0] = reserve(rows * size_t(cfg::kSliding.rotary_dims) / 2 * 8, "rope.sliding", true);
    rope_[1] = reserve(rows * size_t(cfg::kGlobal.rotary_dims) / 2 * 8, "rope.global", true);
    draft_h_ = reserve(size_t(kDecodeRows) * cfg::kDraftHidden * 4, "draft.h");
    draft_states_ = reserve(size_t(LUNE_DRAFT_STEPS) * kDecodeRows * hidden * 4, "draft.states");
    draft_logits_ = reserve(size_t(kDecodeRows) * cfg::kVocab * 4, "draft.logits", true);
    draft_tokens_ = reserve(size_t(cfg::kVocab) * 4, "draft.tokens", true);
    std::ranges::copy(order("draft.tokens"), static_cast<int32_t*>(draft_tokens_.contents));
    draft_common_ = int(scalar("draft.common"));
    draft_step_ = reserve(sizeof(DraftStep), "draft.step", true);
    round_args_ = reserve(sizeof(RoundArgs), "round", true);
    pool_ = reserve(sizeof(DraftPool), "draft.pool", true);
    tree_ = reserve(sizeof(DraftTree), "draft.tree", true);
    choices_ = reserve(LUNE_DRAFT_STEPS * LUNE_NODES * sizeof(DraftChoice), "draft.choices", true);
    shortlists_ = reserve(LUNE_NODES * sizeof(Shortlist), "shortlists", true);

    // Wiring nearly all memory panics the kernel, and Metal does not prevent it.
    if (reserved_ > size_t(36) << 30) fatal("the engine would reserve more than 36 GB");
    [residency_ commit];
    [residency_ requestResidency];
    [ctx.queue() addResidencySet:residency_];
}

Engine::~Engine() {
    next_ = {};
    [ctx_.queue() removeResidencySet:residency_];
    [residency_ endResidency];
    [residency_ removeAllAllocations];
    [residency_ commit];
}

Engine::Block Engine::block(const std::string& p, bool global, bool drafter) {
    const cfg::Attention& a = global ? cfg::kGlobal : cfg::kSliding;
    Block b{};
    b.global = global;
    b.drafter = drafter;
    b.q = matrix(p + "attn.q");
    b.o = matrix(p + "attn.o");
    b.gate = matrix(p + "ffn.gate");
    b.up = matrix(p + "ffn.up");
    b.down = matrix(p + "ffn.down");
    b.pre_attn = index_.at(p + "norm.pre_attn").offset;
    b.post_attn = index_.at(p + "norm.post_attn").offset;
    b.pre_ffn = index_.at(p + "norm.pre_ffn").offset;
    b.post_ffn = index_.at(p + "norm.post_ffn").offset;
    b.q_scale = scalar(p + "norm.q");
    b.scalar = scalar(p + "scalar");
    if (b.gate.bits != b.up.bits || b.gate.fine_out != b.up.fine_out || b.gate.fine_out % 2 || b.gate.fine_in || b.up.fine_in) fatal("gate and up must have the same bits");
    if (drafter) {  // reads the KV of the target's last layer of its kind
        const Block& target = layers_[size_t(global ? cfg::kSharedGlobal : cfg::kSharedSliding)];
        b.k_scale = target.k_scale;
        b.kv_layer = global ? cfg::kSharedGlobal : cfg::kSharedSliding;
        for (int i = 0; i < kKvParts; ++i) b.kv[i] = target.kv[i];
    } else {
        const size_t cells = size_t(global ? global_cells_ : sliding_cells_) * size_t(a.kv_heads);
        b.kv_layer = int(layers_.size());
        b.k = matrix(p + "attn.k");
        if (!global) b.v = matrix(p + "attn.v");
        b.k_scale = scalar(p + "norm.k");
        static const char* const names[kKvParts] = {"kv.k", "kv.v", "kv.k.scale", "kv.v.scale"};
        for (int i = 0; i < kKvParts; ++i) b.kv[i] = reserve(cells * kv_bytes(a, i), names[i], true);
    }
    return b;
}

static void fill_rope(id<MTLBuffer> table, const cfg::Attention& a, int base, int rows) {
    static std::map<const cfg::Attention*, std::vector<double>> cache;
    std::vector<double>& frequency = cache[&a];
    if (frequency.empty())
        for (int i = 0; i < a.rotary_dims / 2; ++i) frequency.push_back(std::pow(double(a.rope_theta), -2.0 * i / a.head_dim));
    float* out = static_cast<float*>(table.contents);
    for (int r = 0; r < rows; ++r)
        for (const double f : frequency) {
            *out++ = float(std::cos((base + r) * f));
            *out++ = float(std::sin((base + r) * f));
        }
}

void Engine::set_pass(int base, int rows, bool tree) {
    if (rows < 1 || rows > kMaxRows || base < 0 || base + rows > global_cells_) fatal("pass does not fit");
    PassArgs& args = pass_args(0);
    args.base = base, args.rows = rows, args.tree = tree;
    for (int r = 0; r < rows; ++r) args.depth[r] = r;
    fill_rope(rope_[0], cfg::kSliding, base, rows);
    fill_rope(rope_[1], cfg::kGlobal, base, rows);
}

// outputs: compute only the first ones, 0: all.
void Engine::encode_matmul(__strong Encoder& e, const Matrix& w, Slice x, Slice xs, Slice y, const Pass& p, int outputs) {
    const int tile = p.tile();
    if (w.fine_out) fatal("only gate and up can have fine outputs");
    const MatmulArgs args{w.in, w.out, w.in / 64 - w.fine_in, 0};
    [e setComputePipelineState:pso("mm_" + std::to_string(tile) + "_" + std::to_string(w.fine_in ? 0 : w.bits))];
    bind(e, 0, x.buffer, x.offset);
    bind(e, 1, xs.buffer, xs.offset);
    bind(e, 2, weights_, w.offset);
    bind(e, 3, y.buffer, y.offset);
    [e setBytes:&args length:sizeof args atIndex:4];
    bind_pass(e, 5, p);
    const int split = w.in > 5376 || (w.in == 5376 && w.out <= 16384) ? 4 : 1;  // measured: fewer, longer simdgroups wait for memory
    [e setThreadgroupMemoryLength:ns(split * 32 * tile / 4 * 16) atIndex:0];
    [e dispatchThreadgroups:size3((outputs ? outputs : w.out) / 32, (p.rows + tile - 1) / tile) threadsPerThreadgroup:size3(32 * split)];
}

void Engine::encode_residual(__strong Encoder& e, id<MTLBuffer> h, id<MTLBuffer> residual, size_t w1, size_t w2, float scale, int dim,
                             id<MTLBuffer> store, const Pass& p) {
    const ResidualArgs args{dim, residual != nil, store != nil, scale};
    [e setComputePipelineState:pso("residual")];
    bind(e, 0, h);
    bind(e, 1, residual ? residual : h);
    bind(e, 2, weights_, w1);
    bind(e, 3, weights_, w2);
    bind(e, 4, x8_);
    bind(e, 5, xs_);
    bind(e, 6, store ? store : h);
    [e setBytes:&args length:sizeof args atIndex:7];
    bind_pass(e, 8, p);
    [e setThreadgroupMemoryLength:16 atIndex:0];
    [e dispatchThreadgroups:size3(p.rows) threadsPerThreadgroup:size3(dim > 2048 ? 96 : 32)];
}

void Engine::encode_embed(__strong Encoder& e, int rows) {
    const int dim = cfg::kHidden;
    const float scale = std::sqrt(float(cfg::kHidden));
    [e setComputePipelineState:pso("embed_" + std::to_string(head_.bits))];
    bind(e, 0, tokens_);
    bind(e, 1, weights_, head_.offset);
    bind(e, 2, h_);
    [e setBytes:&dim length:4 atIndex:3];
    [e setBytes:&scale length:4 atIndex:4];
    [e dispatchThreads:size3(dim / 64, rows) threadsPerThreadgroup:size3(32)];
}

void Engine::encode_attention(__strong Encoder& e, const Block& b, const cfg::Attention& a, const Pass& p) {
    const int cells = b.global ? global_cells_ : sliding_cells_, stride = p.row_stride();
    const int window = b.global ? 0 : b.drafter ? cfg::kDraftSliding.window - 1 : a.window;
    const int lowest = b.global ? 0 : std::max(0, b.drafter ? p.base - window : p.base - window + 1), first = lowest / LUNE_CHUNK;
    const int end = std::min(p.base + p.slack + (b.drafter ? 0 : p.rows), global_cells_);
    const int chunks = (end + LUNE_CHUNK - 1) / LUNE_CHUNK - first;
    const int per_kv = cfg::kHeads / a.kv_heads, queries = per_kv * stride;
    // Queries per matmul (measured). Global scores: up to 4 simdgroups share a threadgroup, because they read the same keys.
    const int m = b.global ? std::min(32, queries) : 16, group = b.global ? std::min(4, queries / m) : 1;
    if (queries % m || queries % 16 || queries / m % group) fatal("attention rows do not fill a tile");
    const AttentionArgs args{a.kv_heads, per_kv, a.head_dim, a.rotary_dims, cells, window, stride, b.k_scale, first, chunks, b.drafter};

    [e setComputePipelineState:pso((b.global ? "scores_global_" : "scores_sliding_") + std::to_string(m))];
    bind(e, 0, q_);
    bind(e, 1, b.kv[0]);
    bind(e, 2, b.kv[1]);
    bind(e, 3, scores_);
    bind(e, 4, stats_);
    [e setBytes:&args length:sizeof args atIndex:5];
    bind_pass(e, 6, p);
    bind(e, 7, qs_);
    bind(e, 8, b.kv[2]);
    bind(e, 9, b.kv[3]);
    [e dispatchThreadgroups:size3(queries / m / group, chunks, a.kv_heads) threadsPerThreadgroup:size3(32 * group)];
    barrier(e, b.global ? "global_scores" : "scores");

    [e setComputePipelineState:pso("attention_weights")];
    bind(e, 0, stats_);
    bind(e, 1, attn_weights_);
    [e setBytes:&args length:sizeof args atIndex:2];
    bind_pass(e, 3, p);
    [e dispatchThreadgroups:size3(queries, a.kv_heads) threadsPerThreadgroup:kSimd];
    barrier(e, "weights");

    const int tiles = queries / 16, columns = a.head_dim / 64;
    const bool in_parts = b.global && chunks >= kPartsFrom;
    [e setComputePipelineState:pso(in_parts ? "values_part_16" : "values_16")];
    bind(e, 0, scores_);
    bind(e, 1, attn_weights_);
    bind(e, 2, b.kv[1]);
    bind(e, 3, in_parts ? value_parts_ : attn8_);
    bind(e, 4, attns_);
    [e setBytes:&args length:sizeof args atIndex:5];
    bind_pass(e, 6, p);
    bind(e, 7, kv_factors_, size_t(b.kv_layer) * cfg::kKvFactors * 4);
    if (!in_parts) {
        const int split = std::min(4, chunks);
        [e setThreadgroupMemoryLength:ns(split * 32 * 16 / 2 * 16) atIndex:0];
        [e dispatchThreadgroups:size3(tiles, columns, a.kv_heads) threadsPerThreadgroup:size3(32 * split)];
        return;
    }
    const int parts = kValueParts;
    [e setBytes:&parts length:4 atIndex:8];
    [e dispatchThreadgroups:size3(tiles / 4, columns * parts, a.kv_heads) threadsPerThreadgroup:size3(32 * 4)];
    barrier(e, "global_values");
    [e setComputePipelineState:pso("values_sum")];
    bind(e, 0, value_parts_);
    bind(e, 3, attn8_);
    [e dispatchThreadgroups:size3(tiles, columns, a.kv_heads) threadsPerThreadgroup:kSimd];
}

// Expects the normalized, quantized input in x8 / xs. Leaves the input of what follows there, normalized with next_norm.
void Engine::encode_block(__strong Encoder& e, const Block& b, const Pass& p, id<MTLBuffer> h, size_t next_norm, id<MTLBuffer> store) {
    const cfg::Attention& a = b.global ? cfg::kGlobal : cfg::kSliding;
    const int dim = b.o.out, stride = p.row_stride();
    const Slice x{x8_}, xs{xs_};
    capture(e, Tap::Attention, x, xs, dim, p);
    encode_matmul(e, b.q, x, xs, {yq_}, p);
    if (!b.drafter) encode_matmul(e, b.k, x, xs, {yk_}, p);
    if (!b.drafter && !b.global) encode_matmul(e, b.v, x, xs, {yv_}, p);
    barrier(e, "qkv");

    id<MTLBuffer> rope = rope_[b.global];
    HeadArgs head{cfg::kHeads, a.head_dim, a.rotary_dims, b.global ? global_cells_ : sliding_cells_, a.rotary_dims};
    [e setComputePipelineState:pso("prepare_queries")];
    bind(e, 0, yq_);
    bind(e, 1, q_);
    bind(e, 2, rope);
    [e setBytes:&b.q_scale length:4 atIndex:3];
    [e setBytes:&head length:sizeof head atIndex:4];
    [e setBytes:&stride length:4 atIndex:5];
    bind_pass(e, 6, p);
    bind(e, 7, qs_);
    bind(e, 8, kv_factors_, size_t(b.kv_layer) * cfg::kKvFactors * 4);
    [e dispatchThreadgroups:size3(cfg::kHeads, p.rows) threadsPerThreadgroup:kSimd];
    if (!b.drafter) {
        head.heads = a.kv_heads;
        [e setComputePipelineState:pso("write_kv")];
        bind(e, 0, yk_);
        bind(e, 1, b.global ? yk_ : yv_);
        bind(e, 2, b.kv[0]);
        bind(e, 3, b.kv[1]);
        bind(e, 4, rope);
        [e setBytes:&b.k_scale length:4 atIndex:5];
        [e setBytes:&head length:sizeof head atIndex:6];
        bind_pass(e, 7, p);
        bind(e, 8, b.kv[2]);
        bind(e, 9, b.kv[3]);
        bind(e, 10, kv_factors_, size_t(b.kv_layer) * cfg::kKvFactors * 4);
        [e dispatchThreadgroups:size3(a.kv_heads, p.rows) threadsPerThreadgroup:kSimd];
    }
    barrier(e, "prepare");

    encode_attention(e, b, a, p);
    barrier(e, b.global ? "global_values" : "values");
    capture(e, Tap::Output, {attn8_}, {attns_}, b.o.in, p);
    encode_matmul(e, b.o, {attn8_}, {attns_}, {residual_}, p);
    barrier(e, "o");
    encode_residual(e, h, residual_, b.post_attn, b.pre_ffn, 1.0f, dim, nil, p);
    barrier(e, "norms");

    capture(e, Tap::Ffn, x, xs, dim, p);
    const int tile = p.tile();
    [e setThreadgroupMemoryLength:ns(4 * 32 * tile / 4 * 16 + 2 * tile * 4) atIndex:0];
    const int units = b.gate.out / 64, coarse = units - b.gate.fine_out / 2;
    const auto dispatch = [&](int bits, int first, int count, size_t skip) {
        if (count == 0) return;
        const MatmulArgs args{b.gate.in, b.gate.out, 0, first};
        [e setComputePipelineState:pso("geglu_" + std::to_string(tile) + "_" + std::to_string(bits))];
        bind(e, 0, x8_);
        bind(e, 1, xs_);
        bind(e, 2, weights_, b.gate.offset + skip);
        bind(e, 3, weights_, b.up.offset + skip);
        [e setBytes:&args length:sizeof args atIndex:4];
        bind_pass(e, 5, p);
        bind(e, 6, ffn8_);
        bind(e, 7, ffns_);
        [e dispatchThreadgroups:size3(count, (p.rows + tile - 1) / tile) threadsPerThreadgroup:size3(128)];
    };
    dispatch(b.gate.bits, 0, coarse, 0);
    dispatch(6, coarse, units - coarse, quant::matrix_bytes(coarse * 64, b.gate.in, 4));
    barrier(e, "geglu");
    capture(e, Tap::Down, {ffn8_}, {ffns_}, b.down.in, p);
    encode_matmul(e, b.down, {ffn8_}, {ffns_}, {residual_}, p);
    barrier(e, "down");
    encode_residual(e, h, residual_, b.post_ffn, next_norm, b.scalar, dim, store, p);
    barrier(e, "norms");
}

void Engine::capture(__strong Encoder& e, Tap at, Slice x, Slice xs, int dim, const Pass& p) {
    if (tap_ != at) return;
    [e setComputePipelineState:pso("dequantize_rows")];
    bind(e, 0, x.buffer, x.offset);
    bind(e, 1, xs.buffer, xs.offset);
    bind(e, 2, captured_);
    [e setBytes:&dim length:4 atIndex:3];
    [e dispatchThreads:size3(dim / 4, p.rows) threadsPerThreadgroup:size3(32)];
}

// tokens_ -> all layers -> normalized last hidden states in x8 / xs and hidden_.
void Engine::encode_target(__strong Encoder& e, const Pass& p) {
    encode_embed(e, p.rows);
    barrier(e, "embed");
    encode_residual(e, h_, nil, 0, layers_[0].pre_attn, 1.0f, cfg::kHidden, nil, p);
    barrier(e, "embed");
    for (size_t i = 0; i < layers_.size(); ++i) {
        const bool last = i + 1 == layers_.size();
        encode_block(e, layers_[i], p, h_, last ? final_norm_ : layers_[i + 1].pre_attn, last ? hidden_ : nil);
    }
}

// --- Speculative rounds ---

void Engine::encode_draft_step(__strong Encoder& e, int step, int steps, bool common_only, int base, int slack) {
    // The GPU decides how many rows a step has, so everything is encoded for the most.
    const Pass p{step ? kDecodeRows : 1, base, 1, slack};
    const size_t state_bytes = size_t(kDecodeRows) * cfg::kHidden * 4;
    const int dim = cfg::kHidden;
    const float scale = std::sqrt(float(cfg::kHidden));
    [e setComputePipelineState:pso("draft_input_" + std::to_string(head_.bits))];
    bind(e, 1, weights_, head_.offset);
    bind(e, 2, step ? draft_states_ : hidden_, step ? size_t(step - 1) * state_bytes : 0);
    bind(e, 3, x8_);
    bind(e, 4, xs_);
    [e setBytes:&dim length:4 atIndex:5];
    [e setBytes:&scale length:4 atIndex:6];
    bind(e, 7, draft_step_);
    [e dispatchThreads:size3(2 * dim / 64, p.rows) threadsPerThreadgroup:size3(32)];
    barrier(e, "input");
    encode_matmul(e, draft_pre_, {x8_}, {xs_}, {draft_h_}, p);
    barrier(e, "input");
    encode_residual(e, draft_h_, nil, 0, draft_layers_[0].pre_attn, 1.0f, cfg::kDraftHidden, nil, p);
    barrier(e, "input");
    for (size_t i = 0; i < draft_layers_.size(); ++i)
        encode_block(e, draft_layers_[i], p, draft_h_, i + 1 == draft_layers_.size() ? draft_final_norm_ : draft_layers_[i + 1].pre_attn, nil);
    const int tokens = common_only ? draft_common_ : cfg::kVocab;
    encode_matmul(e, draft_head_, {x8_}, {xs_}, {draft_logits_}, p, tokens);
    if (step + 1 < steps) encode_matmul(e, draft_post_, {x8_}, {xs_}, {draft_states_, size_t(step) * state_bytes}, p);
    barrier(e, "head");

    [e setComputePipelineState:pso("draft_sample")];
    bind(e, 0, draft_logits_);
    bind(e, 1, choices_);
    bind(e, 2, draft_step_);
    bind(e, 3, round_args_);
    bind(e, 4, draft_tokens_);
    [e setBytes:&tokens length:4 atIndex:5];
    [e dispatchThreadgroups:size3(p.rows) threadsPerThreadgroup:size3(1024)];
    barrier(e, "sample");
    [e setComputePipelineState:pso("draft_grow")];
    bind(e, 0, pool_);
    bind(e, 1, choices_);
    bind(e, 2, draft_step_);
    bind_pass(e, 3, p);
    bind(e, 4, round_args_);
    [e dispatchThreads:size3(1) threadsPerThreadgroup:size3(1)];
    barrier(e, "sample");
}

void Engine::encode_round(__strong Encoder& e, int steps, bool common_only, int base, int slack) {
    [e setComputePipelineState:pso("move_kv")];
    bind(e, 2, round_args_);
    for (const Block& b : layers_) {
        const cfg::Attention& a = b.global ? cfg::kGlobal : cfg::kSliding;
        for (int part = 0; part < kKvParts; ++part) {
            const MoveArgs m{b.global ? global_cells_ : sliding_cells_, int(kv_bytes(a, part))};
            bind(e, 0, b.kv[part]);
            [e setBytes:&m length:sizeof m atIndex:1];
            [e dispatchThreads:size3(m.width / 4, a.kv_heads) threadsPerThreadgroup:size3(32)];
        }
    }
    barrier(e, "move");
    profile_prefix_ = "draft.";
    for (int s = 0; s < steps; ++s) encode_draft_step(e, s, steps, common_only, base, slack);
    profile_prefix_.clear();
    const Pass p{steps ? LUNE_NODES : 1, base, 0, slack};
    if (steps) {
        [e setComputePipelineState:pso("draft_finish")];
        bind(e, 0, pool_);
        bind(e, 1, tree_);
        bind(e, 2, tokens_);
        bind_pass(e, 3, p);
        [e dispatchThreads:size3(1) threadsPerThreadgroup:size3(1)];
        barrier(e, "sample");
    }
    encode_target(e, p);
    encode_matmul(e, head_, {x8_}, {xs_}, {logits_}, p);
    barrier(e, "head");
    const float cap = cfg::kLogitCap;
    [e setComputePipelineState:pso("shortlist")];
    bind(e, 0, logits_);
    bind(e, 1, shortlists_);
    bind(e, 2, round_args_);
    [e setBytes:&cap length:4 atIndex:3];
    bind_pass(e, 4, p);
    [e dispatchThreadgroups:size3(p.rows) threadsPerThreadgroup:size3(1024)];
    barrier(e, "shortlist");
}

// Fills the buffers from which the GPU takes everything that is not known when a round is encoded.
void Engine::prepare_round(int32_t last_token, int base, std::span<const int> path, bool path_is_state_only, const Drafting& how) {
    if (path.empty() || base < 1 || how.steps > LUNE_DRAFT_STEPS) fatal("invalid round");
    set_pass(base, LUNE_NODES, true);
    static_cast<int32_t*>(tokens_.contents)[0] = last_token;
    auto& pool = *static_cast<DraftPool*>(pool_.contents);
    pool.count = pool.kept = 1;
    pool.token[0] = last_token, pool.parent[0] = -1, pool.choice[0] = -1, pool.depth[0] = 0, pool.value[0] = 1, pool.best[0] = 0;
    auto& step = *static_cast<DraftStep*>(draft_step_.contents);
    step.rows = 1, step.step = 0, step.node[0] = 0, step.token[0] = last_token, step.state_row[0] = path.back();
    pass_args(1) = PassArgs{};
    pass_args(1).base = base, pass_args(1).rows = 1;
    if (how.steps == 0) {
        PassArgs& pass = pass_args(0);
        pass.rows = 1, pass.mask[0] = 1;
        auto& tree = *static_cast<DraftTree*>(tree_.contents);
        tree.count = 1, tree.token[0] = last_token, tree.parent[0] = -1, tree.choice[0] = -1;
    }

    auto& args = *static_cast<RoundArgs*>(round_args_.contents);
    args.draft = {how.min_p, how.temperature, how.seed, how.worth};
    args.margin = how.margin;
    args.move_count = 0;
    if (!path_is_state_only) {
        // The previous round started at base - path.size().
        args.move_base = base - int(path.size());
        for (size_t i = 0; i < path.size(); ++i) {
            args.move_from[i] = path[i];
            if (path[i] != int(i)) args.move_count = int(path.size());
        }
    }

}

void Engine::round(int32_t last_token, int base, std::span<const int> path, bool path_is_state_only, const Drafting& how) {
    prepare_round(last_token, base, path, path_is_state_only, how);
    // Encoding takes the CPU milliseconds, so the next round is encoded while the GPU works on this one. Where it will start is not
    // known yet, only the range, so it covers all KV chunks that any start needs. The kernels read the exact numbers from buffers.
    @autoreleasepool {
        if (!next_.commands || next_.steps != how.steps || next_.common_only != how.common_only || base < next_.base || base > next_.base + next_.slack) next_ = encoded_round(how.steps, how.common_only, base, 0);
        id<MTLCommandBuffer> cb = next_.commands;
        [cb commit];
        next_ = {};
        if (base + 2 * LUNE_NODES < global_cells_) next_ = encoded_round(how.steps, how.common_only, base + 1, LUNE_NODES - 1);
        finish(cb);
    }
}

Engine::Encoded Engine::encoded_round(int steps, bool common_only, int base, int slack) {
    id<MTLCommandBuffer> cb = [ctx_.queue() commandBufferWithUnretainedReferences];
    __strong Encoder e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    encode_round(e, steps, common_only, base, slack);
    [e endEncoding];
    return {cb, steps, common_only, base, slack};
}

void Engine::finish(id<MTLCommandBuffer> cb) {
    [cb waitUntilCompleted];
    if (cb.error) fatal("GPU pass failed", cb.error);
    gpu_ms_ = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
}

void Engine::barrier(__strong Encoder& e, const char* finished) {
    if (!profile_) return [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e endEncoding];
    [profiled_ commit];
    [profiled_ waitUntilCompleted];
    (*profile_)[profile_prefix_ + finished] += (profiled_.GPUEndTime - profiled_.GPUStartTime) * 1e3;
    profiled_ = [ctx_.queue() commandBufferWithUnretainedReferences];
    e = [profiled_ computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
}

std::map<std::string, double> Engine::profiled(void (^prepare)(), void (^encode)(__strong Encoder& e)) {
    std::map<std::string, double> times;
    for (int warm = 0; warm < 2; ++warm) {
        times.clear();
        prepare();
        profile_ = &times;
        profiled_ = [ctx_.queue() commandBufferWithUnretainedReferences];
        __strong Encoder e = [profiled_ computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode(e);
        [e endEncoding];
        profile_ = nullptr;
        profiled_ = nil;
    }
    return times;
}

std::map<std::string, double> Engine::profile(int rows, int base) {
    const Pass p{rows, base, 0};
    return profiled(^{ set_pass(base, rows); }, ^(__strong Encoder& e) { encode_target(e, p); });
}

std::map<std::string, double> Engine::profile_round(int steps, int base) {
    Drafting how;
    how.steps = steps;
    how.worth = 0;  // no early stop
    return profiled(^{ const int zero = 0; prepare_round(107, base, {&zero, 1}, true, how); }, ^(__strong Encoder& e) { encode_round(e, steps, false, base, 0); });
}

template <class F>
void Engine::run(F&& encode) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx_.queue() commandBufferWithUnretainedReferences];
        __strong Encoder e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode(e);
        [e endEncoding];
        [cb commit];
        finish(cb);
    }
}

void Engine::forward(std::span<const int32_t> tokens, int base, Logits want) {
    const int rows = int(tokens.size());
    if (want == Logits::All && rows > kDecodeRows) fatal("too many rows for logits");
    set_pass(base, rows);
    std::memcpy(tokens_.contents, tokens.data(), tokens.size_bytes());
    run([&](__strong Encoder& e) {
        encode_target(e, {rows, base, 0});
        if (want == Logits::None) return;
        const int count = want == Logits::All ? rows : 1;
        const size_t first = size_t(rows - count);
        encode_matmul(e, head_, {x8_, first * cfg::kHidden}, {xs_, first * 4}, {logits_}, {count, base, 0});
    });
}

void Engine::embed(std::span<const int32_t> tokens, float* out) {
    std::memcpy(tokens_.contents, tokens.data(), tokens.size_bytes());
    run([&](__strong Encoder& e) { encode_embed(e, int(tokens.size())); });
    std::memcpy(out, h_.contents, tokens.size() * cfg::kHidden * 4);
}

void Engine::run_layer(int i, const float* in, int rows, int base, float* out, Tap tap, float* tapped) {
    const Pass p{rows, base, 0};
    set_pass(base, rows);
    std::memcpy(h_.contents, in, size_t(rows) * cfg::kHidden * 4);
    tap_ = tap;
    run([&](__strong Encoder& e) {
        encode_residual(e, h_, nil, 0, layers_[size_t(i)].pre_attn, 1.0f, cfg::kHidden, nil, p);
        barrier(e, "test");
        encode_block(e, layers_[size_t(i)], p, h_, final_norm_, nil);
    });
    tap_ = Tap::None;
    std::memcpy(out, h_.contents, size_t(rows) * cfg::kHidden * 4);
    const int width = tap == Tap::Output ? layers_[size_t(i)].o.in : tap == Tap::Down ? cfg::kFfn : cfg::kHidden;
    if (tap != Tap::None) std::memcpy(tapped, captured_.contents, size_t(rows) * size_t(width) * 4);
}

Engine::KvView Engine::kv(int layer, int part) const {
    const Block& b = layers_[size_t(layer)];
    const cfg::Attention& a = b.global ? cfg::kGlobal : cfg::kSliding;
    return {static_cast<std::byte*>(b.kv[part].contents), a.kv_heads, b.global ? global_cells_ : sliding_cells_, kv_bytes(a, part)};
}

void Engine::read_kv(int layer, bool value, int head, int first, int count, float* out) const {
    const KvView data = kv(layer, value), scales = kv(layer, 2 + value);
    const float* factors = kv_factors(layer) + size_t(head) * data.cell_bytes;
    for (int i = 0; i < count; ++i) {
        const size_t cell = size_t(head) * size_t(data.cells) + size_t((first + i) % data.cells);
        const auto* q = reinterpret_cast<const uint8_t*>(data.data) + cell * data.cell_bytes;
        const float scale = *reinterpret_cast<const float*>(scales.data + cell * scales.cell_bytes);
        for (size_t d = 0; d < data.cell_bytes; ++d) *out++ = value ? float(int(q[d]) - 128) * scale * factors[d] : float(int8_t(q[d])) * scale;
    }
}

void Engine::set_state(const float* hidden) { std::memcpy(hidden_.contents, hidden, cfg::kHidden * 4); }

}  // namespace lune
