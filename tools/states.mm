// Saves the unquantized model's outputs of the layers that the DFlash drafter reads, the input of lab/dflash.py.
// Usage: lune-states OUT_DIR TOKENS.i32...   One file per text (at most 2048 tokens): f16 [6][n][5376], published dim order.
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
    if (argc < 3) return std::fprintf(stderr, "usage: lune-states OUT_DIR TOKENS.i32...\n"), 2;
    const std::string out = argv[1];
    std::filesystem::create_directories(out);
    std::vector<std::vector<int32_t>> texts;
    int longest = 0;
    for (int i = 2; i < argc; ++i) {
        std::ifstream f(argv[i], std::ios::binary | std::ios::ate);
        if (!f) fatal("cannot read tokens");
        auto& t = texts.emplace_back(std::min<size_t>(size_t(f.tellg()) / 4, 2048));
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
    constexpr int kRead[] = {1, 12, 23, 35, 46, 57};
    std::vector<std::ofstream> files;
    for (int i = 2; i < argc; ++i) files.emplace_back(out + "/" + std::filesystem::path(argv[i]).stem().string() + ".states", std::ios::binary);
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < cfg::kLayers; ++i) {
        for (size_t s = 0; s < texts.size(); ++s) @autoreleasepool { model.layer(i, x[s], int(texts[s].size()), 0); }
        if (std::ranges::count(kRead, i)) {
            for (size_t s = 0; s < texts.size(); ++s) {
                const float* v = static_cast<const float*>(x[s].contents);
                const std::vector<__fp16> half(v, v + texts[s].size() * cfg::kHidden);
                files[s].write(reinterpret_cast<const char*>(half.data()), std::streamsize(half.size() * 2));
            }
        }
        if (i == kRead[5]) return 0;
        std::printf("layer %d, %.0f s\n", i, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        std::fflush(stdout);
    }
}
