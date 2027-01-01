#include "engine/generator.h"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace lune {

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

Generator::Generator(Engine& engine) : engine_(engine), common_(size_t(cfg::kVocab)) {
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
    int same = 0;
    while (same < std::min(n, int(cached_.size())) && cached_[size_t(same)] == text_[size_t(same)]) ++same;
    // A pending KV move leaves the accepted rows of the last round out of place. They are the last ones, so compute them again.
    same = std::min(same, settled());
    same = std::max(std::min(same, n - 1), 0);  // the hidden state of the last row is needed
    if (std::max(0, same - cfg::kWindow) < sliding_from_) same = 0;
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

static constexpr int kParkedSliding = 2560;  // sliding slots to keep: the text can be continued up to 1536 tokens before its end

// Calls f(memory, bytes) for the KV of slots [0, count) of the global and [first, count) of the sliding layers, always in the same order.
template <class F>
static void each_kv_part(const Engine& engine, int first, int count, F&& f) {
    for (int layer = 0; layer < cfg::kLayers; ++layer)
        for (int part = 0; part < Engine::kKvParts; ++part) {
            const Engine::KvView kv = engine.kv(layer, part);
            for (int head = 0; head < kv.heads; ++head)
                for (int slot = cfg::is_global(layer) ? 0 : first; slot < count;) {  // a ring may wrap
                    const int cell = slot % kv.cells, n = std::min(count - slot, kv.cells - cell);
                    f(kv.data + (size_t(head) * size_t(kv.cells) + size_t(cell)) * kv.cell_bytes, size_t(n) * kv.cell_bytes);
                    slot += n;
                }
        }
}

ParkedChat Generator::park() const {
    const int n = settled(), first = std::max(sliding_from_, n - kParkedSliding);
    if (n <= 1024 || (first > 0 && n - first <= cfg::kWindow)) return {};
    ParkedChat chat{{cached_.begin(), cached_.begin() + n}, first, 0, nullptr};
    each_kv_part(engine_, first, n, [&](const std::byte*, size_t bytes) { chat.bytes += bytes; });
    chat.kv = std::make_unique_for_overwrite<std::byte[]>(chat.bytes);
    std::byte* to = chat.kv.get();
    each_kv_part(engine_, first, n, [&](const std::byte* from, size_t bytes) { std::memcpy(to, from, bytes), to += bytes; });
    return chat;
}

void Generator::unpark(const ParkedChat& chat) {
    if (chat.tokens.empty()) return;
    const std::byte* from = chat.kv.get();
    each_kv_part(engine_, chat.first, int(chat.tokens.size()), [&](std::byte* to, size_t bytes) { std::memcpy(to, from, bytes), from += bytes; });
    cached_ = chat.tokens;
    sliding_from_ = chat.first;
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
