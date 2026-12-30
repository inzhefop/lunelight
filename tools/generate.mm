// Generates replies for bench/prompts.json and reports speed. Usage: lune-generate WEIGHTS.bin SIZES [options]   (from the repo root)
//   SIZES: comma list of prompt name endings, e.g. 2k or 2k,16k,60k
//   --steps N  drafter steps per round, 0 for plain decoding
//   --tokens N  --seeds N  --think  --text  --natural (stop at the end of the reply; default: end tokens are banned, like in the llama.cpp baseline)
//   --cells N  --draft-temp T  --worth W  --draft-min-p P  --temp T  --all-words  --dump FILE (see Generator::log)  --profile (GPU time per part of one more round)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>

#include "engine/generator.h"
#include "text/tokenizer.h"

using namespace lune;

static std::string render(const std::string& system, const nlohmann::json& turns, bool think) {
    std::string s = "<bos><|turn>system\n" + std::string(think ? "<|think|>\n" : "") + system + "<turn|>\n";
    for (const auto& t : turns) s += "<|turn>" + t.at(0).get<std::string>() + "\n" + t.at(1).get<std::string>() + "<turn|>\n";
    return s + "<|turn>model\n" + (think ? "" : "<|channel>thought\n<channel|>");
}

int main(int argc, char** argv) {
    if (argc < 3) return std::fprintf(stderr, "usage: lune-generate WEIGHTS.bin SIZES [options]\n"), 2;
    int count = 256, seeds = 1, cells = 65536;
    bool all_words = false, think = false, show = false;
    int steps = Generator::kDefaultSteps;
    SamplerSettings sampling;
    bool natural = false;
    const char* dump = nullptr;
    bool profile = false;
    float draft_temp = 1.3f, draft_min_p = 0.002f, worth = 0.2f;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        const auto value = [&] { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--tokens") count = std::atoi(value());
        else if (a == "--seeds") seeds = std::atoi(value());
        else if (a == "--cells") cells = std::atoi(value());
        else if (a == "--think") think = true;
        else if (a == "--natural") natural = true;
        else if (a == "--text") show = true;
        else if (a == "--draft-temp") draft_temp = float(std::atof(value()));
        else if (a == "--draft-min-p") draft_min_p = float(std::atof(value()));
        else if (a == "--worth") worth = float(std::atof(value()));
        else if (a == "--all-words") all_words = true;
        else if (a == "--dump") dump = value();
        else if (a == "--profile") profile = true;
        else if (a == "--temp") sampling.temperature = float(std::atof(value()));
        else if (a == "--steps") steps = std::atoi(value());
        else return std::fprintf(stderr, "unknown option %s\n", a.c_str()), 2;
    }
    const auto is_end = [](int32_t t) { return t == token::kEos || t == token::kTurnClose || t == token::kToolResponse; };
    if (!natural) for (const int32_t end : {token::kEos, token::kTurnClose, token::kToolResponse}) sampling.logit_bias.push_back({end, -INFINITY});
    std::FILE* log = dump ? std::fopen(dump, "a") : nullptr;
    const MetalContext ctx;
    Engine engine(ctx, argv[1], cells);
    const Tokenizer tokenizer("models/lunelight/tokenizer.bin");
    const auto prompts = nlohmann::json::parse(std::ifstream("bench/prompts.json"));
    std::stringstream sizes(argv[2]);
    int all_tokens = 0, all_rounds = 0;
    double all_ms = 0;
    std::array<int, LUNE_NODES + 1> lengths{};
    double nodes = 0, expected = 0, used = 0;
    for (std::string size; std::getline(sizes, size, ',');)
        for (const auto& p : prompts) {
            const auto name = p.at("name").get<std::string>();
            if (!name.ends_with(size)) continue;
            const auto tokens = tokenizer.encode(render(p.at("system"), p.at("turns"), think));
            Generator g(engine);
            g.draft_temperature = draft_temp, g.draft_min_p = draft_min_p, g.draft_steps = steps, g.log = log, g.draft_worth = worth, g.draft_common = !all_words;
            for (int seed = 0; seed < seeds; ++seed) {
                g.stats = {};
                g.start(tokens, sampling, uint64_t(seed + 7));
                for (bool done = false; !done && g.stats.tokens < count;)
                    for (const int32_t t : g.step()) done |= is_end(t);
                const auto& s = g.stats;
                std::printf("%-12s %5zu tokens  prefill %5.0f tok/s  decode %5.1f tok/s  %.2f tokens/round  round %.1f ms (GPU %.1f)\n", name.c_str(), tokens.size(),
                            s.prefilled / s.prefill_ms * 1e3, s.tokens / s.wall_ms * 1e3, double(s.tokens) / s.rounds, s.wall_ms / s.rounds, s.gpu_ms / s.rounds);
                std::fflush(stdout);
                if (profile) {
                    double total = 0;
                    for (const auto& [part, ms] : engine.profile_round(steps, int(g.text().size()) - 1)) std::printf("  %s %.2f", part.c_str(), ms), total += ms;
                    std::printf("\n  sum %.1f ms, %d drafter steps\n", total, engine.steps_used());
                }
                all_tokens += s.tokens, all_rounds += s.rounds, all_ms += s.wall_ms;
                for (size_t i = 0; i < lengths.size(); ++i) lengths[i] += s.lengths[i];
                nodes += s.nodes, used += s.steps, expected += s.expected;
                if (show) {
                    Detokenizer d(tokenizer);
                    std::string text;
                    for (size_t i = tokens.size(); i < g.text().size(); ++i) text += d.push(g.text()[i]);
                    std::printf("---\n%s\n---\n", (text + d.flush()).c_str());
                }
            }
        }
    std::printf("all: %.1f tok/s, %.2f tokens/round (estimated %.2f), %.1f ms/round, %.1f nodes, %.1f drafter steps\nrounds by new tokens:", all_tokens / all_ms * 1e3, double(all_tokens) / all_rounds,
                expected / all_rounds, all_ms / all_rounds, nodes / all_rounds, used / all_rounds);
    for (size_t i = 1; i < lengths.size(); ++i) std::printf(" %.1f%%", 100.0 * lengths[i] / all_rounds);
    std::puts("");
}
