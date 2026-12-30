#include "model/source.h"

#include <cstring>
#include <stdexcept>

#include "model/config.h"

namespace lune {

static float bf16(const std::byte* p, size_t i) {
    uint16_t half;
    std::memcpy(&half, p + i * 2, 2);
    const uint32_t bits = uint32_t(half) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Global layers rotate only dims 0-63 and 256-319 of 512. Stored order puts the rotated ones first.
static int global_source_dim(int d) { return d < 64 ? d : d < 128 ? d + 192 : d < 320 ? d - 64 : d; }

static std::vector<int> global_heads(int dims) {
    std::vector<int> order;
    for (int d = 0; d < dims; ++d) order.push_back(d / 512 * 512 + global_source_dim(d % 512));
    return order;
}

void Source::read_row(const Matrix& m, int out, float* row) {
    if (!m.out_order.empty()) out = m.out_order[size_t(out)];
    const std::byte* data = m.data + size_t(out) * size_t(m.in) * 2;
    for (int i = 0; i < m.in; ++i) row[i] = bf16(data, size_t(m.in_order.empty() ? i : m.in_order[size_t(i)]));
}

void Source::add_matrix(const std::string& name, const Safetensors& from, const std::string& tensor, std::vector<int> outputs, std::vector<int> inputs) {
    const auto& t = from.at(tensor);
    matrices_.push_back({name, int(t.shape[0]), int(t.shape[1]), std::move(outputs), std::move(inputs), t.data});
}

void Source::add_vector(const std::string& name, const Safetensors& from, const std::string& tensor, const std::vector<int>& order) {
    const auto& t = from.at(tensor);
    std::vector<float> v(size_t(t.shape[0]));
    for (size_t i = 0; i < v.size(); ++i) v[i] = bf16(t.data, order.empty() ? i : size_t(order[i]));
    vectors_.push_back({name, std::move(v)});
}

void Source::add_layer(const std::string& to, const Safetensors& from, const std::string& p, int layer, bool global, bool draft) {
    // The drafter has its own, unsorted residual stream and neurons.
    const std::vector<int> hidden = draft ? std::vector<int>{} : layout_.hidden, neurons = draft ? std::vector<int>{} : layout_.ffn[size_t(layer)];
    const auto heads = [&](int dims) { return global ? global_heads(dims) : std::vector<int>{}; };
    add_matrix(to + "attn.q", from, p + "self_attn.q_proj.weight", heads(16384), hidden);
    if (!draft) add_matrix(to + "attn.k", from, p + "self_attn.k_proj.weight", heads(2048), hidden);
    if (!draft && !global) add_matrix(to + "attn.v", from, p + "self_attn.v_proj.weight", {}, hidden);
    add_matrix(to + "attn.o", from, p + "self_attn.o_proj.weight", hidden, heads(16384));
    add_matrix(to + "ffn.gate", from, p + "mlp.gate_proj.weight", neurons, hidden);
    add_matrix(to + "ffn.up", from, p + "mlp.up_proj.weight", neurons, hidden);
    add_matrix(to + "ffn.down", from, p + "mlp.down_proj.weight", hidden, neurons);
    add_vector(to + "norm.pre_attn", from, p + "input_layernorm.weight", hidden);
    add_vector(to + "norm.post_attn", from, p + "post_attention_layernorm.weight", hidden);
    add_vector(to + "norm.pre_ffn", from, p + "pre_feedforward_layernorm.weight", hidden);
    add_vector(to + "norm.post_ffn", from, p + "post_feedforward_layernorm.weight", hidden);
    add_vector(to + "norm.q", from, p + "self_attn.q_norm.weight");
    if (!draft) add_vector(to + "norm.k", from, p + "self_attn.k_norm.weight");
    add_vector(to + "scalar", from, p + "layer_scalar");
}

Source::Source(const std::string& drafter, const Layout& layout) : target_("models/G4-LuneLight-v1.1-31B"), drafter_(drafter), layout_(layout) {
    const auto vector_of = [](const std::vector<int>& v) { return std::vector<float>(v.begin(), v.end()); };
    for (int i = 0; i < cfg::kLayers; ++i) {
        const std::string name = "layers." + std::to_string(i) + ".";
        add_layer(name, target_, "model.language_model." + name, i, cfg::is_global(i), false);
        vectors_.push_back({name + "order.ffn", vector_of(layout.ffn[size_t(i)])});
    }
    add_vector("norm.final", target_, "model.language_model.norm.weight", layout.hidden);
    add_matrix("head", target_, "model.language_model.embed_tokens.weight", {}, layout.hidden);
    vectors_.push_back({"order.hidden", vector_of(layout.hidden)});
    vectors_.push_back({"kv_factors", layout.kv_factors});
    std::vector<int> twice = layout.hidden;  // the drafter's input: embedding, state
    for (const int d : layout.hidden) twice.push_back(d + cfg::kHidden);
    add_matrix("draft.pre", drafter_, "pre_projection.weight", {}, twice);
    for (int i = 0; i < cfg::kDraftLayers; ++i)
        add_layer("draft.layers." + std::to_string(i) + ".", drafter_, "model.layers." + std::to_string(i) + ".", i, cfg::is_draft_global(i), true);
    add_vector("draft.norm.final", drafter_, "model.norm.weight");
    add_matrix("draft.post", drafter_, "post_projection.weight", layout.hidden);
    add_matrix("draft.head", drafter_, "model.embed_tokens.weight", layout.draft_tokens);
    vectors_.push_back({"draft.tokens", vector_of(layout.draft_tokens)});
    vectors_.push_back({"draft.common", {float(layout.draft_common)}});
}

const Source::Matrix& Source::matrix(const std::string& name) const {
    for (const auto& m : matrices_)
        if (m.name == name) return m;
    throw std::runtime_error("no matrix " + name);
}

}  // namespace lune
