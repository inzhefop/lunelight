#pragma once
#include <array>
#include <cstdio>
#include <functional>
#include <memory>
#include <random>
#include <vector>

#include "engine/engine.h"
#include "sample/sampler.h"
#include "sample/speculate.h"

namespace lune {

// A text and its KV outside the engine, so that the engine's memory can be freed in between.
struct ParkedChat {
    std::vector<int32_t> tokens;
    int first = 0;  // first sliding slot
    size_t bytes = 0;
    std::unique_ptr<std::byte[]> kv;
};

// Generates text one round at a time and keeps the KV cache between calls.
class Generator {
public:
    explicit Generator(Engine& engine);

    // Makes `prompt` the current text, reusing the longest prefix that the KV still holds. Returns how many tokens were reused.
    // progress(done, total) runs between prefill passes; returning false cancels and makes start() return -1.
    using Progress = std::function<bool(int done, int total)>;
    int start(std::span<const int32_t> prompt, SamplerSettings sampling, uint64_t seed, const Progress& progress = nullptr);
    // Runs one round and returns the new tokens (at least one). They are already part of the text.
    std::span<const int32_t> step();
    // Shortens the text, for example after a stop token in the middle of a round.
    void truncate(size_t length) { text_.resize(length); fresh_ = false; }

    // Copies the KV of the current text. Empty if the text is so short that reading it again is quick.
    ParkedChat park() const;
    // Continues from a parked chat, in a new generator whose engine has the same number of cells.
    void unpark(const ParkedChat& chat);

    const std::vector<int32_t>& text() const { return text_; }
    std::FILE* log = nullptr;  // for tuning the drafter: per visited node depth, |p|, |q|, then ids and probabilities of p and of q, as 32-bit words
    static constexpr int kDefaultSteps = 12;
    int draft_steps = kDefaultSteps;
    bool draft_common = true;  // score only the common tokens when they fit the text
    float draft_temperature = 1.3f, draft_min_p = 0.002f, draft_worth = 0.2f;
    struct Stats {
        int rounds = 0, tokens = 0, prefilled = 0;
        double gpu_ms = 0, wall_ms = 0, prefill_ms = 0;
        int nodes = 0;            // checked by the target
        int steps = 0;            // drafter steps that did something
        double expected = 0;      // tokens the GPU's estimates promised
        std::array<int, LUNE_NODES + 1> lengths{};  // rounds by number of new tokens
    } stats;

private:
    bool english() const;
    bool prefill(const Progress& progress = nullptr);

    int settled() const { return int(cached_.size()) - (state_only_ ? 0 : int(path_.size())); }  // slots in their final place
    void wrote(int end) { sliding_from_ = std::max(sliding_from_, end - engine_.sliding_cells()); }

    Engine& engine_;
    Sampler sampler_{SamplerSettings{}};
    std::mt19937_64 rng_;
    std::vector<int32_t> text_;    // everything so far; the KV lacks at least the last token
    std::vector<int32_t> cached_;  // tokens whose KV exists (after the pending move of path_)
    int sliding_from_ = 0;         // first slot that the sliding rings still hold
    std::vector<int> path_;        // accepted rows of the last pass
    bool state_only_ = true, fresh_ = false, common_only_ = false;
    std::vector<bool> common_;     // tokens that the drafter scores in English text
    // Scratch of step().
    Distribution p_;
    std::vector<std::pair<int32_t, double>> q_;
    std::vector<int32_t> drafted_;
    std::vector<int> children_;
};

}  // namespace lune
