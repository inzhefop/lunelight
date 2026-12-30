#include "engine/generator.h"

#include <algorithm>
#include <chrono>

namespace lune {

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

Generator::Generator(Engine& engine, KvStore* store) : engine_(engine), store_(store), common_(size_t(cfg::kVocab)) {
    for (const int32_t t : engine.draft_tokens().first(size_t(engine.draft_common()))) common_[size_t(t)] = true;
}

int Generator::start(std::span<const int32_t> prompt, SamplerSettings sampling, uint64_t seed, const Progress& progress) {
    if (prompt.empty() || int(prompt.size()) + LUNE_NODES >= engine_.context_cells()) fatal("prompt does not fit");
    sampler_ = Sampler(std::move(sampling));
    rng_.seed(seed);
    text_.assign(prompt.begin(), prompt.end());
    common_only_ = draft_common && english();
    if (!prefill(progress)) return -1;
    return int(text_.size()) - 1 - stats.prefilled;
}

// Whether the drafter can do without the rare tokens: a token it cannot suggest ends the draft, so nearly all must be covered.
bool Generator::english() const {
    const auto recent = std::span(text_).last(std::min(text_.size(), size_t(2000)));
    return std::ranges::count_if(recent, [&](int32_t t) { return common_[size_t(t)]; }) >= 0.98 * double(recent.size());
}

// Fills the KV for all tokens but the last and leaves the hidden state of the one before it.
bool Generator::prefill(const Progress& progress) {
    const double begin = now_ms();
    const int n = int(text_.size()) - 1;
    stats.load_ms = 0;
    int same = 0;
    while (same < std::min(n, int(cached_.size())) && cached_[size_t(same)] == text_[size_t(same)]) ++same;
    // A pending KV move leaves the accepted rows of the last round out of place. They are the last ones, so compute them again.
    same = std::min(same, settled());
    same = std::max(std::min(same, n - 1), 0);  // the hidden state of the last row is needed
    const int common = same;                    // still right in the global layers
    if (std::max(0, same - cfg::kWindow) < sliding_from_) same = 0;
    if (store_) {
        // Reading from SSD takes about as long as computing 500 tokens.
        const auto match = store_->find(std::span(text_).first(size_t(n)));
        const bool better = match.length > same + 1024;
        if (settled() - (better ? common : same) > 2048) save();  // this text is about to be overwritten
        if (better) {
            const auto again = store_->find(std::span(text_).first(size_t(n)));  // saving may have moved entries
            if (again.length > same && store_->load(again, common, sliding_from_)) same = std::min(again.length, n - 1);
            else same = 0;
            stats.load_ms = now_ms() - begin;
        }
    }
    cached_.resize(size_t(same));
    if (same == 0) sliding_from_ = 0;
    stats.prefilled = n - same;
    path_ = {0};
    if (n == 0) {
        engine_.clear_state();
    }
    for (int p = same; p < n;) {
        const int rows = std::min(n - p, Engine::kMaxRows);
        engine_.forward({&text_[size_t(p)], size_t(rows)}, p, Engine::Logits::None);
        p += rows;
        path_ = {rows - 1};
        wrote(p);
        cached_.assign(text_.begin(), text_.begin() + p);
        state_only_ = true;
        if (progress && !progress(p - same, n - same)) {
            fresh_ = false;
            return false;
        }
    }
    cached_.assign(text_.begin(), text_.end() - 1);
    state_only_ = true;
    fresh_ = true;
    stats.prefill_ms = now_ms() - begin;
    return true;
}

void Generator::save(const std::function<bool()>& stop) {
    if (store_ && settled() > 1024) store_->save(std::span(cached_).first(size_t(settled())), sliding_from_, stop);
}

static void dump(std::FILE* f, int depth, const Distribution& p, const DraftChoice& q) {
    const int head[3] = {depth, int(p.size()), q.count};
    std::fwrite(head, 4, 3, f);
    for (const auto& c : p) std::fwrite(&c.id, 4, 1, f);
    for (const auto& c : p) std::fwrite(&c.p, 4, 1, f);
    std::fwrite(q.ids, 4, size_t(q.count), f);
    std::fwrite(q.q, 4, size_t(q.count), f);
}

std::span<const int32_t> Generator::step() {
    if (!fresh_) prefill();
    const double begin = now_ms();
    const int base = int(text_.size()) - 1;
    const Engine::Drafting how{draft_steps, draft_min_p, draft_temperature, uint32_t(rng_()), sampler_.margin(), draft_worth, common_only_};
    engine_.round(text_.back(), base, path_, state_only_, how);
    const DraftTree& tree = engine_.tree();
    wrote(base + LUNE_NODES);

    const size_t before = text_.size();
    path_ = {0};
    int32_t next = -1;
    for (int node = 0; next < 0;) {
        sampler_.distribution(text_, engine_.shortlist(node), engine_.logits(node), p_);
        drafted_.clear(), children_.clear();
        for (int c = node + 1; c < tree.count; ++c)
            if (tree.parent[c] == node) children_.push_back(c), drafted_.push_back(tree.token[c]);
        int taken = -1;
        if (!children_.empty()) {
            const DraftChoice& choice = engine_.choice(tree.choice[node]);
            q_.clear();
            for (int i = 0; i < choice.count; ++i) q_.push_back({choice.ids[i], choice.q[i]});
            std::sort(q_.begin(), q_.end());
            if (log) dump(log, int(path_.size()) - 1, p_, choice);
            taken = accept_draft(p_, q_, drafted_, rng_);
        }
        if (taken < 0) {
            next = sample(p_, std::uniform_real_distribution<double>(0, 1)(rng_));
        } else {
            node = children_[size_t(taken)];
            path_.push_back(node);
            text_.push_back(tree.token[node]);
        }
    }
    cached_.assign(text_.begin(), text_.end());
    text_.push_back(next);
    state_only_ = false;
    ++stats.rounds;
    ++stats.lengths[text_.size() - before];
    stats.nodes += tree.count;
    stats.steps += engine_.steps_used();
    for (int i = 0; i < tree.count; ++i) stats.expected += i ? tree.value[i] : 1;
    stats.tokens += int(text_.size() - before);
    stats.gpu_ms += engine_.last_gpu_ms();
    stats.wall_ms += now_ms() - begin;
    return std::span(text_).subspan(before);
}

}  // namespace lune
