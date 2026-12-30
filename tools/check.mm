// Compares the fast engine with the Hugging Face outputs in build/reference/ (scripts/reference.py).
// Usage: lune-check WEIGHTS.bin layers ROWS | trace ROWS | logits ROWS | kl 0     (run from the repository root)
//   draft: the drafter's logits. tree: tree passes against plain passes. ROWS is unused there.
//   Quantization makes real differences here: a few percent per layer is normal, 50% is a bug.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <string>
#include <thread>

#include "engine/engine.h"

using namespace lune;

template <class T>
static std::vector<T> load(const std::string& name) {
    std::ifstream f("build/reference/" + name, std::ios::binary | std::ios::ate);
    if (!f) fatal(("missing " + name + ", run scripts/reference.py").c_str());
    std::vector<T> v(size_t(f.tellg()) / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * sizeof(T)));
    return v;
}

static double kl(const float* ref, const float* ours, int n) {
    const auto log_z = [n](const float* x) {
        const float top = *std::max_element(x, x + n);
        double z = 0;
        for (int i = 0; i < n; ++i) z += std::exp(double(x[i]) - top);
        return std::log(z) + top;
    };
    const double a = log_z(ref), b = log_z(ours);
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += std::exp(ref[i] - a) * ((ref[i] - a) - (ours[i] - b));
    return sum;
}

static double surprise(const std::vector<float>& x, int32_t token) {
    const float top = *std::max_element(x.begin(), x.end());
    double z = 0;
    for (const float v : x) z += std::exp(double(v) - top);
    return std::log(z) + top - x[size_t(token)];
}

int main(int argc, char** argv) {
    if (argc != 4) return std::fprintf(stderr, "usage: lune-check WEIGHTS.bin kl WORST | layers ROWS | logits ROWS | trace ROWS | draft ROWS | repeat ROWS | tree ROWS | greedy TOKENS\n"), 2;
    const std::string mode = argv[2];
    const int step = std::atoi(argv[3]);
    const MetalContext ctx;
    Engine engine(ctx, argv[1], 8192);
    std::printf("%.1f GB reserved\n", double(engine.bytes_reserved()) / 1e9);
    const auto order = engine.hidden_order();
    const auto load_rows = [&](const std::string& name) {  // hidden states in the engine's order of dims
        const auto published = load<float>(name);
        std::vector<float> rows(published.size());
        for (size_t k = 0; k < rows.size(); ++k) rows[k] = published[k - k % cfg::kHidden + size_t(order[k % cfg::kHidden])];
        return rows;
    };
    if (mode == "kl") {  // against lune-teacher's logits in build/eval
        // The unquantized model itself stumbles at a few words, where any rounding changes the prediction completely (KL up to 20,
        // confirmed with Hugging Face's code). They dominate the mean, so compare versions by the mean of the best 95% as well.
        std::vector<double> every;
        double all = 0, all_top = 0, nll_ref = 0, nll_ours = 0;
        int rows_total = 0;
        for (int s = 0;; ++s) {
            char name[64];
            std::snprintf(name, sizeof name, "../eval/%02d.tokens.i32", s);
            if (!std::ifstream("build/reference/" + std::string(name))) break;
            const auto text = load<int32_t>(name);
            std::snprintf(name, sizeof name, "../eval/%02d.logits.f16", s);
            const auto ref = load<__fp16>(name);
            const int length = int(text.size());
            std::vector<double> kls(size_t((length + 3) / 4)), top(kls.size()), nr(kls.size()), no(kls.size());
            for (int p = 0; p < length; p += 16) {
                const int count = std::min(16, length - p);
                engine.forward({&text[size_t(p)], size_t(count)}, p, Engine::Logits::All);
                std::vector<std::thread> threads;
                for (int r = 0; r < count; r += 4) threads.emplace_back([&, r] {
                    const size_t row = size_t((p + r) / 4);
                    std::vector<float> a(cfg::kVocab), b(engine.logits(r), engine.logits(r) + cfg::kVocab);
                    for (size_t i = 0; i < a.size(); ++i) a[i] = ref[row * cfg::kVocab + i], b[i] = std::tanh(b[i] / cfg::kLogitCap) * cfg::kLogitCap;
                    kls[row] = kl(a.data(), b.data(), cfg::kVocab);
                    top[row] = std::max_element(a.begin(), a.end()) - a.begin() == std::max_element(b.begin(), b.end()) - b.begin();
                    if (p + r + 1 < length) nr[row] = surprise(a, text[size_t(p + r + 1)]), no[row] = surprise(b, text[size_t(p + r + 1)]);
                });
                for (auto& t : threads) t.join();
            }
            const auto sum = [](const std::vector<double>& v) { double t = 0; for (const double x : v) t += x; return t; };
            const double rows = double(kls.size()), agree = sum(top), total = sum(kls), a = sum(nr), b = sum(no);
            if (step > 0) {  // the worst rows
                std::vector<std::pair<double, size_t>> worst;
                for (size_t k = 0; k < kls.size(); ++k) worst.push_back({kls[k], k * 4});
                std::sort(worst.rbegin(), worst.rend());
                for (int k = 0; k < step; ++k) std::printf("  row %zu token %d: KL %.2f\n", worst[size_t(k)].second, text[worst[size_t(k)].second], worst[size_t(k)].first);
            }
            std::sort(kls.begin(), kls.end());
            std::printf("text %d, %5d tokens: KL %.4f, median %.4f, 90%% %.4f, same top token %.1f%%\n", s, length, total / rows, kls[kls.size() / 2], kls[kls.size() * 9 / 10], agree / rows * 100);
            every.insert(every.end(), kls.begin(), kls.end());
            all += total, all_top += agree, nll_ref += a, nll_ours += b, rows_total += int(kls.size());
        }
        std::sort(every.begin(), every.end());
        every.resize(every.size() * 95 / 100);
        std::printf("best 95%%: KL %.5f; all: KL %.4f, same top token %.1f%%, nats per token %.4f (unquantized %.4f)\n", std::accumulate(every.begin(), every.end(), 0.0) / double(every.size()), all / rows_total, all_top / rows_total * 100, nll_ours / rows_total, nll_ref / rows_total);
        return 0;
    }
    const auto tokens = load<int32_t>("tokens.i32");
    const int n = int(tokens.size());
    if (mode == "layers") {
        std::vector<float> input = load_rows("embed.f32"), out(input.size());
        for (int i = 0; i < cfg::kLayers; ++i) {
            char name[32];
            std::snprintf(name, sizeof name, "layer_%02d.f32", i);
            const auto ref = load_rows(name);
            for (int p = 0; p < n; p += step) engine.run_layer(i, &input[size_t(p) * cfg::kHidden], std::min(step, n - p), p, &out[size_t(p) * cfg::kHidden]);
            // Error of what the layer adds, relative to what it should add.
            const float scale = 1;
            double diff = 0, norm = 0;
            for (size_t k = 0; k < ref.size(); ++k) {
                diff += std::pow(double(out[k]) - ref[k], 2);
                norm += std::pow(double(ref[k]) - scale * input[k], 2);
            }
            std::vector<std::pair<double, int>> worst;
            for (int r = 0; r < n; ++r) {
                double d = 0, m = 0;
                for (size_t k = size_t(r) * cfg::kHidden; k < size_t(r + 1) * cfg::kHidden; ++k) d += std::pow(double(out[k]) - ref[k], 2), m += std::pow(double(ref[k]), 2);
                worst.push_back({std::sqrt(d / m), r});
            }
            std::sort(worst.rbegin(), worst.rend());
            std::printf("layer %2d  added %.3f  output: median %.4f  worst", i, std::sqrt(diff / norm), worst[worst.size() / 2].first);
            for (int k = 0; k < 4; ++k) {
                const size_t r = size_t(worst[size_t(k)].second);
                double rms = 0;
                float top = 0;
                for (size_t d = r * cfg::kHidden; d < (r + 1) * cfg::kHidden; ++d) rms += double(input[d]) * input[d], top = std::max(top, std::fabs(input[d]));
                std::printf("  %.3f (row %zu token %d, peak/rms %.0f)", worst[size_t(k)].first, r, tokens[r], top / std::sqrt(rms / cfg::kHidden));
            }
            std::puts("");
            input = ref;
        }
        return 0;
    }
    if (mode == "trace") {  // our own activations all the way
        std::vector<float> x(size_t(n) * cfg::kHidden), out(x.size());
        for (int p = 0; p < n; p += step) engine.embed({&tokens[size_t(p)], size_t(std::min(step, n - p))}, &x[size_t(p) * cfg::kHidden]);
        const auto report = [&](const char* name) {
            const auto ref = load_rows(name);
            std::vector<double> rows;
            for (int r = 0; r < n; ++r) {
                double diff = 0, norm = 0;
                for (size_t k = size_t(r) * cfg::kHidden; k < size_t(r + 1) * cfg::kHidden; ++k) diff += std::pow(double(x[k]) - ref[k], 2), norm += std::pow(double(ref[k]), 2);
                rows.push_back(std::sqrt(diff / norm));
            }
            const double last = rows.back(), first = rows.front();
            std::sort(rows.begin(), rows.end());
            std::printf("%s  median %.3f  worst %.3f  first row %.3f  last row %.3f\n", name, rows[rows.size() / 2], rows.back(), first, last);
        };
        report("embed.f32");
        for (int i = 0; i < cfg::kLayers; ++i) {
            for (int p = 0; p < n; p += step) engine.run_layer(i, &x[size_t(p) * cfg::kHidden], std::min(step, n - p), p, &out[size_t(p) * cfg::kHidden]);
            x.swap(out);
            char name[32];
            std::snprintf(name, sizeof name, "layer_%02d.f32", i);
            if (i % 4 == 3 || i < 3) report(name);
        }
        return 0;
    }
    if (mode == "draft") {  // greedy chains of growing length; the last step's logits against the reference
        const auto drafts = load<int32_t>("draft_tokens.i32");
        const auto expected = load<float>("draft_logits.f32");
        for (int p = 0; p < n; p += Engine::kMaxRows) engine.forward({&tokens[size_t(p)], size_t(std::min(Engine::kMaxRows, n - p))}, p, Engine::Logits::None);
        const int last = (n - 1) % Engine::kMaxRows;
        for (int length = 1; length <= 6; ++length) {
            engine.forward({&tokens[size_t(n - 1 - last)], size_t(last + 1)}, n - 1 - last, Engine::Logits::None);
            engine.round(drafts[0], n, {&last, 1}, true, {length, 0.99f, 0.001f, 1, 3.0f});
            std::vector<float> ours(static_cast<size_t>(cfg::kVocab));  // back in the order of token ids
            for (int k = 0; k < cfg::kVocab; ++k) ours[size_t(engine.draft_tokens()[size_t(k)])] = engine.draft_logits(0)[k];
            std::printf("step %d: KL %.5f, token %d, expected %d, %.1f ms, %d nodes\n", length, kl(&expected[size_t(length - 1) * cfg::kVocab], ours.data(), cfg::kVocab),
                        engine.tree().token[length], drafts[size_t(length)], engine.last_gpu_ms(), engine.tree().count);
        }
        return 0;
    }
    if (mode == "repeat") {  // identical passes must give identical bits
        for (int p = 0; p < n - step; p += Engine::kMaxRows) engine.forward({&tokens[size_t(p)], size_t(std::min(Engine::kMaxRows, n - step - p))}, p, Engine::Logits::None);
        std::vector<float> first;
        for (int i = 0; i < 6; ++i) {
            engine.forward({&tokens[size_t(n - step)], size_t(step)}, n - step, Engine::Logits::All);
            const std::vector<float> now(engine.logits(0), engine.logits(0) + size_t(step) * cfg::kVocab);
            if (first.empty()) first = now;
            float worst = 0;
            for (size_t k = 0; k < now.size(); ++k) worst = std::max(worst, std::fabs(now[k] - first[k]));
            std::printf("run %d: largest difference %g\n", i, worst);
        }
        const int last = step - 1;
        float value = 0;
        for (int i = 0; i < 6; ++i) {
            engine.forward({&tokens[size_t(n - step)], size_t(step)}, n - step, Engine::Logits::None);
            engine.round(108, n, {&last, 1}, true, {1 + i % 3, 0.05f, 1.0f, 1, 3.0f});
            if (i == 0) value = engine.choice(0).q[0];
            std::printf("round with %d steps: %d candidates, difference %g\n", 1 + i % 3, engine.choice(0).count, engine.choice(0).q[0] - value);
        }
        return 0;
    }
    if (mode == "greedy") {  // ROWS tokens at temperature 0, predicted in three ways: drafted rounds, single tokens, plain passes
        // All three see the same text (the greedy one of single tokens). They round differently, so the last two show how much
        // rounding alone changes; drafted rounds must not differ more than that.
        std::vector<int32_t> text(tokens.begin(), tokens.end());
        std::vector<std::vector<float>> single, drafted, plain;
        const auto keep = [&](std::vector<std::vector<float>>& to, int row, bool cap) {
            std::vector<float>& l = to.emplace_back(engine.logits(row), engine.logits(row) + cfg::kVocab);
            if (cap) for (float& v : l) v = std::tanh(v / cfg::kLogitCap) * cfg::kLogitCap;
        };
        const auto best = [](const std::vector<float>& l) { return int32_t(std::max_element(l.begin(), l.end()) - l.begin()); };
        const auto prefill = [&] { for (int p = 0; p < n - 1; p += Engine::kMaxRows) engine.forward({&text[size_t(p)], size_t(std::min(Engine::kMaxRows, n - 1 - p))}, p, Engine::Logits::None); };
        std::vector<int> path{(n - 2) % Engine::kMaxRows};
        prefill();
        for (int i = 0; i < step; ++i, path = {0}) {
            engine.round(text.back(), n - 1 + i, path, i == 0, {0});
            keep(single, 0, false);
            text.push_back(best(single.back()));
        }
        prefill();
        path = {(n - 2) % Engine::kMaxRows};
        int rounds = 0;
        for (; int(drafted.size()) < step; ++rounds) {
            const int base = n - 1 + int(drafted.size());
            engine.round(text[size_t(base)], base, path, rounds == 0, {8, 0.02f, 1.0f, 5, 3.0f});
            const DraftTree tree = engine.tree();
            path.clear();
            for (int node = 0; node >= 0 && int(drafted.size()) < step;) {
                path.push_back(node), keep(drafted, node, false);
                const int32_t wanted = text[size_t(n - 1) + drafted.size()];
                int next = -1;
                for (int i = node + 1; i < tree.count; ++i) if (tree.parent[i] == node && tree.token[i] == wanted) next = i;
                node = next;
            }
        }
        prefill();
        for (int p = 0; p < step; p += 16) {
            const int count = std::min(16, step - p);
            engine.forward({&text[size_t(n - 1 + p)], size_t(count)}, n - 1 + p, Engine::Logits::All);
            for (int r = 0; r < count; ++r) keep(plain, r, true);
        }
        const auto compare = [&](const char* what, const auto& a, const auto& b) {
            std::vector<double> every;
            int other = 0;
            float gap = 0;
            for (int i = 0; i < step; ++i) {
                const auto &x = a[size_t(i)], &y = b[size_t(i)];
                every.push_back(kl(x.data(), y.data(), cfg::kVocab));
                const int32_t bx = best(x), by = best(y);
                if (bx != by) ++other, gap = std::max(gap, std::max(x[size_t(bx)] - x[size_t(by)], y[size_t(by)] - y[size_t(bx)]));
                if (every.back() > 0.2) std::printf("  position %d: KL %.3f\n", n - 1 + i, every.back());
            }
            std::sort(every.begin(), every.end());
            double sum = 0;
            for (const double v : every) sum += v;
            std::printf("%s: mean KL %.5f, median %.5f, 95%% %.5f, highest %.3f, other best token %d times, at most %.2f apart\n", what, sum / step, every[size_t(step / 2)],
                        every[size_t(step * 95 / 100)], every.back(), other, gap);
        };
        std::printf("%d tokens in %d rounds\n", step, rounds);
        compare("single tokens to plain passes", single, plain);
        compare("drafted rounds to plain passes", drafted, plain);
        compare("drafted rounds to single tokens", drafted, single);
        return 0;
    }
    if (mode == "tree") {  // a tree pass and the KV move after it must equal plain passes
        const int base = n - 1;
        const auto prefill = [&] { for (int p = 0; p < base; p += Engine::kMaxRows) engine.forward({&tokens[size_t(p)], size_t(std::min(Engine::kMaxRows, base - p))}, p, Engine::Logits::None); };
        prefill();
        const int state = (base - 1) % Engine::kMaxRows;
        engine.round(tokens.back(), base, {&state, 1}, true, {8, 0.02f, 1.5f, 5, 3.0f});
        const DraftTree tree = engine.tree();
        const auto softmax_error = [&](const std::vector<float>& a, const std::vector<float>& b) { return kl(a.data(), b.data(), cfg::kVocab); };
        std::vector<int32_t> token(size_t(tree.count));
        std::vector<std::vector<float>> seen;
        for (int i = 0; i < tree.count; ++i) token[size_t(i)] = tree.token[i], seen.emplace_back(engine.logits(i), engine.logits(i) + cfg::kVocab);
        std::vector<int> path;  // ends at the last node, so rows really move
        for (int i = tree.count - 1; i >= 0; i = tree.parent[i]) path.insert(path.begin(), i);
        // Continue from the moved KV, then do the same from scratch.
        engine.round(107, base + int(path.size()), path, false, {0});
        const std::vector<float> moved(engine.logits(0), engine.logits(0) + cfg::kVocab);
        prefill();
        for (int leaf = 0; leaf < tree.count; ++leaf) {
            std::vector<int32_t> line;
            for (int i = leaf; i >= 0; i = tree.parent[i]) line.insert(line.begin(), token[size_t(i)]);
            engine.forward(line, base, Engine::Logits::Last);
            std::vector<float> plain(engine.logits(0), engine.logits(0) + cfg::kVocab);
            for (float& v : plain) v = std::tanh(v / cfg::kLogitCap) * cfg::kLogitCap;
            // The same words one after another with the round's kernels but no tree. They round differently from the plain pass, so
            // the last number shows how much this position reacts to rounding alone.
            const int none = 0;
            for (size_t k = 0; k < line.size(); ++k) engine.round(line[k], base + int(k), {&none, 1}, false, {0});
            const std::vector<float> chain(engine.logits(0), engine.logits(0) + cfg::kVocab);
            std::printf("node %2d token %6d depth %zu: KL to plain pass %.6f, tree to chain %.6f, plain pass to chain %.6f\n", leaf, token[size_t(leaf)], line.size() - 1,
                        softmax_error(plain, seen[size_t(leaf)]), softmax_error(chain, seen[size_t(leaf)]), softmax_error(plain, chain));
        }
        std::vector<int32_t> line;
        for (const int i : path) line.push_back(token[size_t(i)]);
        line.push_back(107);
        engine.forward(line, base, Engine::Logits::Last);
        std::vector<float> plain(engine.logits(0), engine.logits(0) + cfg::kVocab);
        for (float& v : plain) v = std::tanh(v / cfg::kLogitCap) * cfg::kLogitCap;
        std::printf("after moving KV: KL %.6f\n", softmax_error(plain, moved));
        return 0;
    }
    const auto ref = load<float>("logits.f32");
    const int rows = int(ref.size() / cfg::kVocab), start = n - rows;
    double total = 0, ms = 0;
    int passes = 0, agree = 0;
    for (int p = 0; p < start; p += Engine::kMaxRows) engine.forward({&tokens[size_t(p)], size_t(std::min(Engine::kMaxRows, start - p))}, p, Engine::Logits::None);
    std::printf("last prefill pass %.1f ms\n", engine.last_gpu_ms());
    for (int p = start; p < n; p += step) {
        const int count = std::min(step, n - p);
        engine.forward({&tokens[size_t(p)], size_t(count)}, p, Engine::Logits::All);
        ms += engine.last_gpu_ms(), ++passes;
        for (int r = 0; r < count; ++r) {
            std::vector<float> ours(engine.logits(r), engine.logits(r) + cfg::kVocab);
            for (float& v : ours) v = std::tanh(v / cfg::kLogitCap) * cfg::kLogitCap;
            const float* expected = &ref[size_t(p - start + r) * cfg::kVocab];
            total += kl(expected, ours.data(), cfg::kVocab);
            agree += std::max_element(ours.begin(), ours.end()) - ours.begin() == std::max_element(expected, expected + cfg::kVocab) - expected;
        }
    }
    std::printf("%d rows: mean KL %.4f, same top token %d, %.1f ms per pass of %d\n", rows, total / rows, agree, ms / passes, step);
}
