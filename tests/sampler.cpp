#include <algorithm>
#include <cmath>
#include <random>

#include "model/config.h"
#include "sample/sampler.h"
#include "test.h"

using namespace lune;

namespace {
struct Row {
    std::vector<float> logits;
    Shortlist list(float margin) const {
        Shortlist s{};
        s.top = *std::max_element(logits.begin(), logits.end());
        for (int i = 0; i < cfg::kVocab; ++i)
            if (logits[size_t(i)] >= s.top - margin) {
                if (s.count < LUNE_SHORTLIST) s.ids[s.count] = i, s.logits[s.count] = logits[size_t(i)];
                ++s.count;
            }
        return s;
    }
};
Row random_row(unsigned seed) {
    Row r;
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0, 2.2f);
    for (int i = 0; i < cfg::kVocab; ++i) r.logits.push_back(normal(rng));
    return r;
}
}  // namespace

// The shortlist path must give the same distribution as looking at every token.
TEST(sampler_shortlist_equals_full_row) {
    const Row row = random_row(1);
    std::vector<int32_t> history;
    const Shortlist wide = row.list(1.0f);
    for (int i = 0; i < std::min(wide.count, 5); ++i) history.push_back(wide.ids[i]);
    for (int variant = 0; variant < 5; ++variant) {
        SamplerSettings s;
        s.temperature = variant == 1 ? 0.7f : 1.0f;
        if (variant == 2) s.order = {SamplerSettings::Stage::Temperature, SamplerSettings::Stage::MinP}, s.temperature = 1.4f;
        if (variant == 3) s.repeat_penalty = 1.1f;
        if (variant == 4) s.top_p = 0.9f;
        Sampler sampler(s);
        Distribution a, b;
        sampler.distribution(history, row.list(sampler.margin()), row.logits.data(), a);
        Shortlist overflow{};
        overflow.count = LUNE_SHORTLIST + 1;
        sampler.distribution(history, overflow, row.logits.data(), b);
        CHECK(a.size() == b.size());
        for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) CHECK(a[i].id == b[i].id && std::fabs(a[i].p - b[i].p) < 1e-5f);
    }
}

TEST(sampler_bans_and_greedy) {
    Row row = random_row(2);
    const int32_t best = int32_t(std::max_element(row.logits.begin(), row.logits.end()) - row.logits.begin());
    SamplerSettings s;
    s.temperature = 0;
    Distribution d;
    Sampler greedy(s);
    greedy.distribution({}, row.list(greedy.margin()), row.logits.data(), d);
    CHECK(d.size() == 1 && d[0].id == best);
    s.temperature = 1;
    s.logit_bias = {{best, -INFINITY}};
    Sampler banned(s);
    banned.distribution({}, row.list(banned.margin()), row.logits.data(), d);
    CHECK(std::none_of(d.begin(), d.end(), [&](const Candidate& c) { return c.id == best; }));
}
