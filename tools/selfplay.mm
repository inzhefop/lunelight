// Lets the model play both sides of the scenes in build/calibration/scenes.json and saves the token ids, one file per scene.
// Usage: lune-selfplay WEIGHTS.bin TOKENS_PER_SCENE [SCENES]   Existing files are kept, so it can be resumed.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>

#include "engine/generator.h"
#include "text/tokenizer.h"

using namespace lune;

int main(int argc, char** argv) {
    if (argc < 3) return std::fprintf(stderr, "usage: lune-selfplay WEIGHTS.bin TOKENS_PER_SCENE\n"), 2;
    const int length = std::atoi(argv[2]);
    const MetalContext ctx;
    Engine engine(ctx, argv[1], (length + 1024 + 63) / 64 * 64);
    const Tokenizer tokenizer("models/lunelight/tokenizer.bin");
    const auto scenes = nlohmann::json::parse(std::ifstream("build/calibration/scenes.json"));
    Generator g(engine);
    const size_t count = argc > 3 ? std::min(scenes.size(), size_t(std::atoi(argv[3]))) : scenes.size();
    for (size_t i = 0; i < count; ++i) {
        char name[64];
        std::snprintf(name, sizeof name, "build/calibration/scene_%03zu.i32", i);
        if (std::filesystem::exists(name)) continue;
        const auto& s = scenes[i];
        const bool think = s.at("think");
        bool user = s.at("user_starts");
        std::vector<int32_t> text = tokenizer.encode("<bos><|turn>system\n" + std::string(think ? "<|think|>\n" : "") + s.at("system").get<std::string>() + "<turn|>\n");
        while (int(text.size()) < length) {
            const auto open = tokenizer.encode(user ? "<|turn>user\n" : think ? "<|turn>model\n" : "<|turn>model\n<|channel>thought\n<channel|>");
            text.insert(text.end(), open.begin(), open.end());
            g.start(text, {}, i * 1000 + text.size());
            const size_t from = text.size(), limit = from + (user ? 200 : 700);
            bool done = false;
            while (!done && g.text().size() < limit) {
                const auto fresh = g.step();
                const size_t at = g.text().size() - fresh.size();
                for (size_t k = 0; k < fresh.size() && !done; ++k)
                    if (fresh[k] == token::kEos || fresh[k] == token::kTurnClose || fresh[k] == token::kToolResponse || fresh[k] == token::kTurnOpen)
                        g.truncate(at + k), done = true;
            }
            text = g.text();
            const auto close = tokenizer.encode("<turn|>\n");
            text.insert(text.end(), close.begin(), close.end());
            user = !user;
        }
        std::ofstream(name, std::ios::binary).write(reinterpret_cast<const char*>(text.data()), std::streamsize(text.size() * 4));
        std::printf("%s %zu tokens, %.1f tok/s, %.2f per round\n", name, text.size(), g.stats.tokens / g.stats.wall_ms * 1e3, double(g.stats.tokens) / g.stats.rounds);
        std::fflush(stdout);
    }
}
