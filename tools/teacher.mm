// Computes the unquantized model's logits for a few texts, the reference for `lune-check WEIGHTS.bin kl`.
// Usage: lune-teacher OUT_DIR TOKENS.i32...   Saves NN.tokens.i32 and NN.logits.f16 (soft cap applied) for every 4th position.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

#include "model/reference.h"

using namespace lune;

int main(int argc, char** argv) {
    if (argc < 3) return std::fprintf(stderr, "usage: lune-teacher OUT_DIR TOKENS.i32...\n"), 2;
    const std::string out = argv[1];
    std::filesystem::create_directories(out);
    std::vector<std::vector<int32_t>> texts;
    int longest = 0;
    for (int i = 2; i < argc; ++i) {
        std::ifstream f(argv[i], std::ios::binary | std::ios::ate);
        if (!f) fatal("cannot read tokens");
        auto& t = texts.emplace_back(size_t(f.tellg()) / 4);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(t.data()), std::streamsize(t.size() * 4));
        longest = std::max(longest, int(t.size()));
    }
    const MetalContext ctx;
    const Safetensors target("models/G4-LuneLight-v1.1-31B"), drafter("models/Scotoma-2-31B-MTP");
    ReferenceModel model(ctx, target, drafter, longest, cfg::kWindow + longest, longest);
    std::vector<id<MTLBuffer>> x;
    for (const auto& t : texts) {
        x.push_back(model.activations(int(t.size()), cfg::kHidden));
        model.embed(t.data(), int(t.size()), x.back());
    }
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < cfg::kLayers; ++i) {
        for (size_t s = 0; s < texts.size(); ++s) @autoreleasepool { model.layer(i, x[s], int(texts[s].size()), 0); }
        std::printf("layer %d, %.0f s\n", i, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        std::fflush(stdout);
    }
    id<MTLBuffer> rows = model.activations(64, cfg::kHidden), logits = model.activations(64, cfg::kVocab);
    for (size_t s = 0; s < texts.size(); ++s) {
        const int n = int(texts[s].size());
        model.final_norm(x[s], n);
        char name[32];
        std::snprintf(name, sizeof name, "/%02zu", s);
        std::ofstream(out + name + ".tokens.i32", std::ios::binary).write(reinterpret_cast<const char*>(texts[s].data()), std::streamsize(texts[s].size() * 4));
        std::ofstream f(out + name + ".logits.f16", std::ios::binary);
        std::vector<__fp16> half(size_t(64) * cfg::kVocab);
        for (int p = 0; p < n; p += 256) {
            int count = 0;
            for (int r = p; r < std::min(p + 256, n); r += 4, ++count)
                std::memcpy(static_cast<float*>(rows.contents) + size_t(count) * cfg::kHidden, static_cast<const float*>(x[s].contents) + size_t(r) * cfg::kHidden, cfg::kHidden * 4);
            @autoreleasepool { model.logits(rows, 0, count, logits); }
            const float* l = static_cast<const float*>(logits.contents);
            for (size_t k = 0; k < size_t(count) * cfg::kVocab; ++k) half[k] = __fp16(l[k]);
            f.write(reinterpret_cast<const char*>(half.data()), std::streamsize(size_t(count) * cfg::kVocab * 2));
        }
    }
}
