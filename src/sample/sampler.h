#pragma once
#include <cstdint>
#include <random>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../kernels/engine_types.h"

namespace lune {

struct SamplerSettings {
    enum class Stage { Penalties, TopK, TypicalP, TopP, MinP, Temperature };
    std::vector<Stage> order{Stage::Penalties, Stage::TopK, Stage::TypicalP, Stage::TopP, Stage::MinP, Stage::Temperature};
    float temperature = 1.0f;  // <= 0: always the most likely token
    int top_k = 0;
    float typical_p = 1.0f, top_p = 1.0f, min_p = 0.05f;
    float repeat_penalty = 1.0f, presence_penalty = 0.0f, frequency_penalty = 0.0f;
    int penalty_last_n = 64;                          // -1: whole context
    std::vector<std::pair<int32_t, float>> logit_bias;  // -infinity bans a token
};

struct Candidate {
    int32_t id;
    float logit;
    float p;
};
using Distribution = std::vector<Candidate>;  // sorted, most likely first, p sums to 1

// Turns target logits (soft cap applied) into the distribution to sample from.
class Sampler {
public:
    explicit Sampler(SamplerSettings settings);
    const SamplerSettings& settings() const { return s_; }

    // How far below the best logit the GPU shortlist must reach.
    float margin() const { return margin_; }
    // history: the tokens before this row, for the penalties. full: all logits of the row, read only when the shortlist cannot
    // contain every token that may pass.
    void distribution(std::span<const int32_t> history, const Shortlist& shortlist, const float* full, Distribution& out);
    int fallbacks() const { return fallbacks_; }

private:
    bool penalties() const { return s_.repeat_penalty != 1 || s_.presence_penalty != 0 || s_.frequency_penalty != 0; }
    float adjusted(int32_t id, float logit) const;

    SamplerSettings s_;
    float reach_ = 0, margin_ = 0;
    bool needs_full_ = false;
    int fallbacks_ = 0;
    std::unordered_map<int32_t, float> bias_;
    std::unordered_map<int32_t, int> counts_;
};

int32_t sample(const Distribution& d, double u);

}  // namespace lune
