// Saves what the drafter sees and what it should predict, the input of scripts/train_drafter.py.
// Usage: lune-export WEIGHTS.bin OUT_DIR TOKENS.i32...   One file per text (at most 2048 tokens), existing files are kept.
// Little-endian: int32 n; int32 tokens[n]; f16 hidden[n][5376]; layer 58: f16 k[16][n][256], v[16][n][256];
// layer 59 (stored dim order, see source.cpp): f16 k[4][n][128], v[4][n][512]; float key_scale;
// int32 start[n + 1]; int32 id[]; float p[]   the target's distribution after each row at temperature 1, min-p 0.05.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <thread>

#include "engine/engine.h"
#include "sample/sampler.h"

using namespace lune;

int main(int argc, char** argv) {
    if (argc < 4) return std::fprintf(stderr, "usage: lune-export WEIGHTS.bin OUT_DIR TOKENS.i32...\n"), 2;
    constexpr int kLongest = 2048;
    const std::string out = argv[2];
    std::filesystem::create_directories(out);
    const MetalContext ctx;
    Engine engine(ctx, argv[1], kLongest, kLongest);
    const auto order = engine.hidden_order();  // the file has the published order
    for (int i = 3; i < argc; ++i) {
        const std::string path = out + "/" + std::filesystem::path(argv[i]).stem().string() + ".bin";
        if (std::filesystem::exists(path)) continue;
        std::ifstream f(argv[i], std::ios::binary | std::ios::ate);
        std::vector<int32_t> tokens(size_t(f.tellg()) / 4);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(tokens.data()), std::streamsize(tokens.size() * 4));
        tokens.resize(std::min(tokens.size(), size_t(kLongest)));
        const int32_t n = int32_t(tokens.size());
        std::vector<__fp16> hidden(size_t(n) * cfg::kHidden);
        std::vector<Distribution> p(static_cast<size_t>(n));
        for (int at = 0; at < n; at += Engine::kDecodeRows) {
            const int rows = std::min(Engine::kDecodeRows, n - at);
            engine.forward({&tokens[size_t(at)], size_t(rows)}, at, Engine::Logits::All);
            for (size_t k = 0; k < size_t(rows) * cfg::kHidden; ++k) hidden[size_t(at) * cfg::kHidden + k - k % cfg::kHidden + size_t(order[k % cfg::kHidden])] = __fp16(engine.hidden()[k]);
            std::vector<std::thread> threads;
            for (int r = 0; r < rows; ++r) threads.emplace_back([&, r] {
                std::vector<float> l(engine.logits(r), engine.logits(r) + cfg::kVocab);
                for (float& v : l) v = std::tanh(v / cfg::kLogitCap) * cfg::kLogitCap;
                Shortlist incomplete{};
                incomplete.count = LUNE_SHORTLIST + 1;  // use all logits
                Sampler(SamplerSettings{}).distribution({}, incomplete, l.data(), p[size_t(at + r)]);
            });
            for (auto& t : threads) t.join();
        }
        std::ofstream o(path + ".part", std::ios::binary);
        const auto put = [&](const void* data, size_t bytes) { o.write(static_cast<const char*>(data), std::streamsize(bytes)); };
        put(&n, 4);
        put(tokens.data(), size_t(n) * 4);
        put(hidden.data(), hidden.size() * 2);
        for (const int layer : {cfg::kSharedSliding, cfg::kSharedGlobal}) {
            for (const bool value : {false, true}) {
                const auto kv = engine.kv(layer, value);
                std::vector<float> x(size_t(n) * kv.cell_bytes);
                std::vector<__fp16> half(x.size());
                for (int head = 0; head < kv.heads; ++head) {
                    engine.read_kv(layer, value, head, 0, n, x.data());
                    std::copy(x.begin(), x.end(), half.begin());
                    put(half.data(), half.size() * 2);
                }
            }
        }
        const float scale = engine.key_scale(cfg::kSharedGlobal);
        put(&scale, 4);
        std::vector<int32_t> start{0}, ids;
        std::vector<float> probability;
        for (const auto& d : p) {
            for (const auto& c : d) ids.push_back(c.id), probability.push_back(c.p);
            start.push_back(int32_t(ids.size()));
        }
        put(start.data(), start.size() * 4);
        put(ids.data(), ids.size() * 4);
        put(probability.data(), probability.size() * 4);
        o.close();
        std::filesystem::rename(path + ".part", path);
        std::printf("%s %d tokens\n", path.c_str(), n);
        std::fflush(stdout);
    }
}
