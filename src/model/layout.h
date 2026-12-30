#pragma once
#include <string>
#include <vector>

#include "model/config.h"

// How the weight file differs from the published weights apart from rounding. Measured once by lune-layout.
namespace lune {

struct Layout {
    // order[stored dim] = published dim, sorted by importance, most important last. This gives groups of similar values, which round
    // better, and lets a matrix spend 6 bits on its important inputs only (see quant.h).
    std::vector<int> hidden;            // the residual stream, the same in all layers
    std::vector<std::vector<int>> ffn;  // the neurons of each layer
    // V is divided by a fixed factor per dim before its int8 rounding, [layer][cfg::kKvFactors] with [KV head][dim] in each.
    std::vector<float> kv_factors;
    // Tokens in the order of the drafter's output matrix. The first draft_common are the ones worth scoring in English text.
    std::vector<int> draft_tokens;
    int draft_common = cfg::kVocab;

    static Layout plain();
    static Layout read(const std::string& path);  // "": plain
    void write(const std::string& path) const;    // without the tokens
    void read_tokens(const std::string& path);    // from scripts/make_draft_words.py, "": plain
};

}  // namespace lune
