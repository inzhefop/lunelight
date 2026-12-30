// Speed of the fast engine. Usage: lune-bench WEIGHTS.bin [CONTEXT_CELLS]
//   Timings do not depend on the token values, so the KV holds random numbers and the pass simply starts at a given position.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "engine/engine.h"

using namespace lune;

int main(int argc, char** argv) {
    if (argc < 2) return std::fprintf(stderr, "usage: lune-bench WEIGHTS.bin [CONTEXT_CELLS]\n"), 2;
    const int cells = argc > 2 ? std::atoi(argv[2]) : 65536;
    const MetalContext ctx;
    Engine engine(ctx, argv[1], cells);
    std::printf("%.1f GB reserved\n", double(engine.bytes_reserved()) / 1e9);
    // Attention skips chunks without weight, and an empty KV has none. Random keys give nearly even attention, as in a real long chat.
    std::minstd_rand random(1);
    for (int layer = 0; layer < cfg::kLayers; ++layer)
        for (int part = 0; part < Engine::kKvParts; ++part) {
            const auto kv = engine.kv(layer, part);
            const size_t bytes = size_t(kv.heads) * size_t(kv.cells) * kv.cell_bytes;
            if (part < 2) for (size_t i = 0; i + 4 <= bytes; i += 4) { const uint32_t v = uint32_t(random()) * 2654435761u; std::memcpy(kv.data + i, &v, 4); }
            else for (size_t i = 0; i < bytes / 4; ++i) reinterpret_cast<float*>(kv.data)[i] = part == 3 && i % 2 ? 128 * 128.0f : 0.005f;
        }
    const bool quick = std::getenv("QUICK");
    for (const int base : {2000, 16000, 60000}) {
        if (quick && base == 16000) continue;
        if (base + 64 > cells) continue;
        for (const int rows : {1, 8, 16, 32, 64}) {
            if (quick && rows != 16 && rows != 64) continue;
            const std::vector<int32_t> tokens(size_t(rows), 107);
            std::vector<double> ms;
            for (int i = 0; i < 6; ++i) engine.forward(tokens, base, rows <= 16 ? Engine::Logits::All : Engine::Logits::None), ms.push_back(engine.last_gpu_ms());
            std::sort(ms.begin(), ms.end());
            std::printf("position %5d  %2d rows  %6.1f ms   %6.0f rows/s\n", base, rows, ms[2], rows / ms[2] * 1e3);
        }
        for (const int rows : {16, 64}) {
            double total = 0;
            const auto times = engine.profile(rows, base);
            std::printf("  steps at %d rows:", rows);
            for (const auto& [name, t] : times) std::printf(" %s %.1f", name.c_str(), t), total += t;
            std::printf("  sum %.1f\n", total);
        }
        // Rounds with a fixed number of draft steps. A step's cost is the difference between two lines.
        for (const int steps : {0, 1, 2, 4, 6, 8}) {
            const int zero = 0;
            std::vector<double> ms;
            for (int i = 0; i < 8; ++i) engine.round(107, base, {&zero, 1}, true, {steps, 0.002f, 1.3f, uint32_t(i), 3.0f, 0.0f}), ms.push_back(engine.last_gpu_ms());
            std::sort(ms.begin(), ms.end());
            std::printf("  round with %d draft steps: %.1f ms\n", steps, ms[3]);
        }
        // The drafter with all tokens and with the common ones only, in turns, so that heat affects both alike.
        std::vector<double> all, common;
        for (int i = 0; i < 60; ++i) {
            const int zero = 0;
            const Engine::Drafting how{4, 0.002f, 1.3f, uint32_t(i / 2), 3.0f, 0.0f, i % 2 == 1};
            engine.round(107, base, {&zero, 1}, true, how), (i % 2 ? common : all).push_back(engine.last_gpu_ms());
        }
        std::ranges::sort(all), std::ranges::sort(common);
        std::printf("  4 draft steps: %.2f ms with all tokens, %.2f with the common ones\n", all[15], common[15]);
        // Each part alone, so without the waits between parts. Steps end early once the tree is full of better nodes.
        for (const int steps : {1, 2, 4}) {
            double total = 0;
            std::printf("  parts of %d draft steps:", steps);
            for (const auto& [name, t] : engine.profile_round(steps, base)) if (name.starts_with("draft.")) std::printf(" %s %.2f", name.c_str() + 6, t), total += t;
            std::printf("  sum %.2f, %d steps ran\n", total, engine.steps_used());
        }
    }
}
