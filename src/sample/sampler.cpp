#include "sample/sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "model/config.h"
#include "text/tokenizer.h"

namespace lune {

static constexpr float kFullReach = 20.0f;  // tokens this far below the best have p < 2e-9

Sampler::Sampler(SamplerSettings settings) : s_(std::move(settings)), bias_(s_.logit_bias.begin(), s_.logit_bias.end()) {
    // Which logits can survive? Only min-p gives a bound, unless a stage before it needs the total probability mass.
    float t = 1;
    bool bounded = false, mass = false;
    for (const auto stage : s_.order) {
        using enum SamplerSettings::Stage;
        if (stage == Temperature && s_.temperature > 0) t *= s_.temperature;
        if (stage == TopP && s_.top_p < 1 && !bounded) mass = true;
        if (stage == TypicalP && s_.typical_p < 1 && !bounded) mass = true;
        if (stage == TopK && s_.top_k > 0 && !bounded) mass = true;
        if (stage == MinP && s_.min_p > 0 && !bounded) bounded = true, reach_ = -std::log(std::min(s_.min_p, 1.0f)) * t;
    }
    if (s_.temperature <= 0) reach_ = 0, bounded = true, mass = false;
    needs_full_ = mass || !bounded;
    margin_ = needs_full_ ? 1.0f : reach_ + 0.01f + (penalties() || s_.dry_multiplier > 0 || !bias_.empty() ? 2.0f : 0.0f);
}

float Sampler::adjusted(int32_t id, float logit) const {
    if (const auto c = counts_.find(id); c != counts_.end()) {
        logit = logit > 0 ? logit / s_.repeat_penalty : logit * s_.repeat_penalty;
        logit -= s_.presence_penalty + s_.frequency_penalty * float(c->second);
    }
    if (const auto d = dry_.find(id); d != dry_.end()) logit -= d->second;
    if (const auto b = bias_.find(id); b != bias_.end()) logit += b->second;
    return logit;
}

// Compares the end of the text with every earlier place, like llama.cpp. Two differences: control tokens are never penalized, so
// that a reply can always end, and thoughts are left out on both sides, because a reply is meant to use what was thought before.
void Sampler::find_repeats(std::span<const int32_t> history) {
    constexpr int kLongest = 64;
    constexpr float kMost = 100;
    dry_.clear();
    if (s_.dry_multiplier <= 0 || s_.dry_last_n == 0) return;
    for (size_t i = history.size(); i-- > 0 && history[i] != token::kChannelClose && history[i] != token::kTurnOpen;)
        if (history[i] == token::kChannelOpen) return;
    if (s_.dry_last_n > 0) history = history.last(std::min(history.size(), size_t(s_.dry_last_n)));
    const int n = int(history.size()), allowed = std::max(s_.dry_allowed_length, 1);
    const auto back = [&](int i) { return history[size_t(n - 1 - i)]; };
    int limit = 0;
    while (limit < std::min(n, kLongest) && back(limit) > token::kTurnClose && !(s_.dry_breaker && s_.dry_breaker(back(limit)))) ++limit;
    if (limit < allowed) return;
    bool thought = false;
    for (int i = 1; i < n; ++i) {
        const int32_t t = back(i), next = back(i - 1);
        if (t == token::kChannelClose || t == token::kChannelOpen) thought = t == token::kChannelClose;
        if (t != back(0) || thought || next <= token::kTurnClose) continue;
        int length = 1;
        while (length < limit && i + length < n && back(i + length) == back(length)) ++length;
        if (length < allowed) continue;
        float& penalty = dry_[next];
        penalty = std::max(penalty, std::min(kMost, s_.dry_multiplier * std::pow(s_.dry_base, float(length - allowed))));
    }
}

static void normalize(Distribution& d) {
    const float top = d.front().logit;
    double total = 0;
    for (auto& c : d) total += c.p = std::exp(c.logit - top);
    for (auto& c : d) c.p = float(c.p / total);
}

void Sampler::distribution(std::span<const int32_t> history, const Shortlist& list, const float* full, Distribution& out) {
    counts_.clear();
    if (penalties() && s_.penalty_last_n != 0) {
        const size_t n = s_.penalty_last_n < 0 ? history.size() : std::min(history.size(), size_t(s_.penalty_last_n));
        for (const int32_t t : history.last(n)) ++counts_[t];
    }
    find_repeats(history);
    const auto lower_first = [](const Candidate& a, const Candidate& b) { return a.logit > b.logit || (a.logit == b.logit && a.id < b.id); };
    out.clear();
    bool complete = !needs_full_ && list.count <= LUNE_SHORTLIST;
    if (complete) {
        const auto special = [&](int32_t id) { return counts_.contains(id) || bias_.contains(id) || dry_.contains(id); };
        float top = -std::numeric_limits<float>::infinity();
        const auto add = [&](int32_t id, float logit) { out.push_back({id, logit, 0}), top = std::max(top, logit); };
        for (int i = 0; i < list.count; ++i)
            if (!special(list.ids[i])) add(list.ids[i], list.logits[i]);
        for (const auto& [id, count] : counts_) add(id, adjusted(id, full[id]));
        for (const auto& [id, b] : bias_)
            if (!counts_.contains(id)) add(id, adjusted(id, full[id]));
        for (const auto& [id, penalty] : dry_)
            if (!counts_.contains(id) && !bias_.contains(id)) add(id, adjusted(id, full[id]));
        complete = top - reach_ >= list.top - margin_;  // otherwise unlisted tokens could pass too
    }
    if (!complete) {
        ++fallbacks_;
        out.clear();
        float top = -std::numeric_limits<float>::infinity();
        const bool plain = counts_.empty() && bias_.empty() && dry_.empty();
        for (int i = 0; i < cfg::kVocab; ++i) top = std::max(top, full[i]);
        for (int i = 0; i < cfg::kVocab; ++i) {
            // Penalties move single tokens only, so the untouched best token bounds what matters.
            if (full[i] < top - kFullReach - 10 && plain) continue;
            const float l = plain ? full[i] : adjusted(i, full[i]);
            if (l >= top - kFullReach - 10) out.push_back({i, l, 0});
        }
        if (out.empty()) out.push_back({int32_t(std::max_element(full, full + cfg::kVocab) - full), 0, 0});
    }
    const float best = std::max_element(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.logit < b.logit; })->logit;
    if (std::isinf(best)) {  // everything banned
        out.resize(1);
        out[0].logit = 0, out[0].p = 1;
        return;
    }
    std::erase_if(out, [&](const Candidate& c) { return c.logit < best - (needs_full_ ? kFullReach : reach_ + 1e-4f); });
    std::sort(out.begin(), out.end(), lower_first);
    if (s_.temperature <= 0) {
        out.resize(1);
        out[0].p = 1;
        return;
    }
    normalize(out);
    for (const auto stage : s_.order) {
        using enum SamplerSettings::Stage;
        size_t keep = out.size();
        if (stage == TopK && s_.top_k > 0) keep = std::min(keep, size_t(s_.top_k));
        if (stage == TopP && s_.top_p < 1) {
            double sum = 0;
            keep = 0;
            while (keep < out.size() && sum < s_.top_p) sum += out[keep++].p;
            keep = std::max<size_t>(keep, 1);
        }
        if (stage == MinP && s_.min_p > 0) {
            keep = 1;
            while (keep < out.size() && out[keep].p >= s_.min_p * out[0].p) ++keep;
        }
        if (stage == TypicalP && s_.typical_p < 1) {
            double entropy = 0, sum = 0;
            for (const auto& c : out) entropy -= c.p > 0 ? double(c.p) * std::log(c.p) : 0;
            const auto surprise = [&](const Candidate& c) { return std::fabs(-std::log(double(c.p)) - entropy); };
            std::sort(out.begin(), out.end(), [&](const auto& a, const auto& b) { return surprise(a) < surprise(b); });
            keep = 0;
            while (keep < out.size() && sum < s_.typical_p) sum += out[keep++].p;
            out.resize(std::max<size_t>(keep, 1));
            std::sort(out.begin(), out.end(), lower_first);
            keep = out.size();
            normalize(out);
        }
        if (stage == Temperature && s_.temperature != 1) {
            for (auto& c : out) c.logit /= s_.temperature;
            normalize(out);
        }
        if (keep < out.size()) {
            out.resize(keep);
            normalize(out);
        }
    }
}

int32_t sample(const Distribution& d, double u) {
    double sum = 0;
    for (const auto& c : d) sum += c.p;
    u *= sum;
    for (const auto& c : d)
        if ((u -= c.p) < 0) return c.id;
    return d.front().id;
}

}  // namespace lune
