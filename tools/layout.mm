// Measures the layout of the weight file (src/model/layout.h): order of the dims and factors of V.
// Usage: lune-layout WEIGHTS.bin OUT.bin TOKENS.i32...   (run from the repository root; WEIGHTS may have any layout)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>

#include "engine/engine.h"
#include "model/layout.h"
#include "model/source.h"

using namespace lune;

// Stored positions sorted by importance, mapped to published dims.
static std::vector<int> sorted(const std::vector<double>& importance, const std::vector<int>& published) {
    std::vector<int> order(importance.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return importance[size_t(a)] < importance[size_t(b)]; });
    for (int& d : order) d = published[size_t(d)];
    return order;
}

int main(int argc, char** argv) {
    if (argc < 4) return std::fprintf(stderr, "usage: lune-layout WEIGHTS.bin OUT.bin TOKENS.i32...\n"), 2;
    constexpr size_t kHidden = cfg::kHidden, kFfn = cfg::kFfn, kRows = Engine::kMaxRows;
    const MetalContext ctx;
    Engine engine(ctx, argv[1], 2048, 2048);
    engine.reserve_capture();
    std::vector<std::vector<int32_t>> texts;
    std::vector<std::vector<float>> h;
    for (int i = 3; i < argc; ++i) {
        std::ifstream f(argv[i], std::ios::binary | std::ios::ate);
        auto& t = texts.emplace_back(std::min(size_t(f.tellg()) / 4, size_t(2048)) / kRows * kRows);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(t.data()), std::streamsize(t.size() * 4));
        auto& x = h.emplace_back(t.size() * kHidden);
        for (size_t p = 0; p < t.size(); p += kRows) engine.embed(std::span(t).subspan(p, kRows), &x[p * kHidden]);
    }

    const Source published("models/Scotoma-2-31B-MTP", Layout::plain());
    const auto hidden_order = engine.hidden_order();
    Layout layout = Layout::plain();
    std::vector<double> hidden(kHidden);
    std::vector<float> x(kRows * kFfn), out(kRows * kHidden), kv(2048 * 512);
    for (int l = 0; l < cfg::kLayers; ++l) {
        const auto measure = [&](Engine::Tap tap, size_t width, auto&& after) {
            std::vector<double> sums(width);
            for (size_t s = 0; s < texts.size(); ++s) {
                for (size_t p = 0; p < texts[s].size(); p += kRows) {
                    engine.run_layer(l, &h[s][p * kHidden], int(kRows), int(p), out.data(), tap, x.data());
                    for (size_t k = 0; k < kRows * width; ++k) sums[k % width] += double(x[k]) * double(x[k]);
                    if (tap == Engine::Tap::Down) std::copy(out.begin(), out.end(), &h[s][p * kHidden]);  // the last one: go on to the next layer
                }
                after(s);
            }
            double total = 0;
            for (const double v : sums) total += v;
            for (double& v : sums) v = std::sqrt(v / total * double(width));
            return sums;
        };
        // V of the texts, with the older factors taken out by read_kv.
        const auto view = engine.kv(l, 1);
        const size_t dim = view.cell_bytes;
        std::vector<double> v_sums(static_cast<size_t>(cfg::kKvFactors));
        double count = 0;
        const auto attention = measure(Engine::Tap::Attention, kHidden, [&](size_t s) {
            const size_t n = texts[s].size();
            count += double(n - 1);
            for (int head = 0; head < view.heads; ++head) {
                engine.read_kv(l, true, head, 0, int(n), kv.data());
                for (size_t k = dim; k < n * dim; ++k) v_sums[size_t(head) * dim + k % dim] += double(kv[k]) * double(kv[k]);  // the first token is an outlier that every text shares
            }
        });
        // The exponent balances the size of a dim against its share of the output. 2/3 gave the least total rounding error.
        for (size_t k = 0; k < v_sums.size(); ++k) layout.kv_factors[size_t(l) * cfg::kKvFactors + k] = float(std::pow(std::max(std::sqrt(v_sums[k] / count), 0.02), 2.0 / 3));
        const auto feed_forward = measure(Engine::Tap::Ffn, kHidden, [](size_t) {});
        for (size_t d = 0; d < kHidden; ++d) hidden[d] += attention[d] + feed_forward[d];
        // A neuron matters by how large it gets times how strongly ffn.down uses it.
        auto neurons = measure(Engine::Tap::Down, kFfn, [](size_t) {});
        const auto neuron_order = engine.ffn_order(l);
        const auto& down = published.matrix("layers." + std::to_string(l) + ".ffn.down");
        std::vector<double> use(kFfn);
        std::vector<float> row(kFfn);
        for (int o = 0; o < down.out; ++o) {
            Source::read_row(down, o, row.data());
            for (size_t i = 0; i < kFfn; ++i) use[i] += double(row[i]) * double(row[i]);
        }
        for (size_t i = 0; i < kFfn; ++i) neurons[i] *= std::sqrt(use[size_t(neuron_order[i])]);
        layout.ffn[size_t(l)] = sorted(neurons, neuron_order);
    }
    layout.hidden = sorted(hidden, hidden_order);
    layout.write(argv[2]);
    std::sort(hidden.begin(), hidden.end());
    std::printf("size of the residual dims against their mean: smallest %.2f, median %.2f, largest %.1f\n", hidden.front() / 2 / cfg::kLayers, hidden[kHidden / 2] / 2 / cfg::kLayers, hidden.back() / 2 / cfg::kLayers);
}
