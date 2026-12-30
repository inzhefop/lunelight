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
    history.insert(history.end(), {5000, 5001, 5002, wide.ids[0], 5000, 5001, 5002});  // the best token would continue a repeat
    for (int variant = 0; variant < 6; ++variant) {
        SamplerSettings s;
        s.temperature = variant == 1 ? 0.7f : 1.0f;
        if (variant == 2) s.order = {SamplerSettings::Stage::Temperature, SamplerSettings::Stage::MinP}, s.temperature = 1.4f;
        if (variant == 3) s.repeat_penalty = 1.1f;
        if (variant == 4) s.top_p = 0.9f;
        if (variant == 5) s.dry_multiplier = 0.8f;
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

// How much DRY takes from `next` after `history`, with token 1000 as the only breaker.
static float dry_penalty(std::vector<int32_t> history, int32_t next, int allowed = 2, int last_n = -1) {
    Row row;
    row.logits.assign(size_t(cfg::kVocab), 0.0f);
    SamplerSettings s;
    s.min_p = 0;
    s.dry_multiplier = 0.5f, s.dry_base = 2, s.dry_allowed_length = allowed, s.dry_last_n = last_n;
    s.dry_breaker = [](int32_t t) { return t == 1000; };
    Sampler sampler(s);
    Distribution d;
    sampler.distribution(history, row.list(sampler.margin()), row.logits.data(), d);
    for (const auto& c : d)
        if (c.id == next) return -c.logit;
    return INFINITY;
}

TEST(sampler_dry_finds_repeats) {
    const int a = 2001, b = 2002, c = 2003, d = 2004, e = 2005, stop = 1000;
    CHECK(dry_penalty({a, b, c, d, e, a, b}, c) == 0.5f && dry_penalty({a, b, c, d, e, a, b}, d) == 0);
    CHECK(dry_penalty({a, b, c, d, e, a, b, c}, d) == 1.0f);          // one more repeated token doubles it
    CHECK(dry_penalty({a, b, c, d, e, b, c, e, a, b, c}, d) == 1.0f);  // several places count by themselves
    CHECK(dry_penalty({a, b, c, d, e, b, c, e, a, b, c}, e) == 0.5f);
    CHECK(dry_penalty({a, b, c, d, e, b}, c) == 0 && dry_penalty({a, b, c, d, e, a, b, c}, d, 4) == 0);  // too short
    CHECK(dry_penalty({a, b, c, d, e, a, b}, c, 2, 6) == 0);           // the first one is out of range
    CHECK(dry_penalty({a, stop, c, d, e, a, stop, c}, d) == 0);        // a breaker cuts the repeat
    CHECK(dry_penalty({a, b, 106, d, e, a, b}, 106) == 0);             // a reply may always end
    CHECK(dry_penalty({105, 100, a, b, c, 101, a, b}, c) == 0);        // thoughts may be used in the reply
    CHECK(dry_penalty({a, b, c, 105, 100, a, b}, c) == 0);             // and are not penalized themselves
    CHECK(dry_penalty({a, b, c, 105, 100, d, 101, a, b}, c) == 0.5f);
    std::vector<int32_t> loop;
    for (int i = 0; i < 300; ++i) loop.push_back(i % 2 ? a : b);
    CHECK(dry_penalty(loop, b) == INFINITY && dry_penalty(loop, c) == 0);  // endless repeats are ruled out
}
