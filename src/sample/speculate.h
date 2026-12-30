#pragma once
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "sample/sampler.h"

namespace lune {

// Exact acceptance for one node of a draft tree. `drafted` are distinct tokens sampled one after another from q without
// replacement. Returns the index of the accepted one, or -1; then p has become the distribution the next token must be sampled
// from. Accepting, or sampling from that p, together gives exactly the original p.
// q: id and probability, sorted by id. It is changed.
int accept_draft(Distribution& p, std::vector<std::pair<int32_t, double>>& q, std::span<const int32_t> drafted, std::mt19937_64& rng);

}  // namespace lune
