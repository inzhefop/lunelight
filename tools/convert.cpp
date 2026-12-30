// Quantizes the published bf16 weights into Lunelight's own file (see src/model/quant.h).
// Usage: lune-convert OUT.bin RECIPE.json   (run from the repository root)
//   The recipe gives bits per matrix: {"default": 4, "head": 6, "layers.0.attn.v": 6, "attn.v": 6, "draft": 8, ...}
//   [4, IN, OUT] means 4 bits, but 6 in the last IN tiles of 64 inputs or in the last OUT panels of 32 outputs (gate and up only).
//   The most specific key wins: full name, then name without the layer number, then "default" / "draft".
//   "layout": file from lune-layout, by default models/lunelight/layout.bin, "" for the published order.
//   "draft_words": file from scripts/make_draft_words.py, by default models/lunelight/draft_words.bin, "" for the published order.
//   "drafter": folder of the drafter's bf16 weights, by default models/Scotoma-2-31B-MTP.
//   "calibrated": a file made earlier. The target's matrices are copied when they have the same shape and bits.
#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <thread>
#include <vector>

#include "model/config.h"
#include "model/quant.h"
#include "model/source.h"
#include "nlohmann/json.hpp"

using namespace lune;

int main(int argc, char** argv) {
    if (argc != 3) return std::fprintf(stderr, "usage: lune-convert OUT.bin RECIPE.json\n"), 2;
    const auto start = std::chrono::steady_clock::now();
    const auto recipe = nlohmann::json::parse(std::ifstream(argv[2]));
    Layout layout = Layout::read(recipe.value("layout", "models/lunelight/layout.bin"));
    layout.read_tokens(recipe.value("draft_words", "models/lunelight/draft_words.bin"));
    const Source source(recipe.value("drafter", "models/Scotoma-2-31B-MTP"), layout);

    struct Bits {
        int base = 4, in = 0, out = 0;
    };
    const auto bits_for = [&](const std::string& name) -> Bits {
        std::string general = name;
        const size_t dot = name.find("layers.");
        if (dot != std::string::npos) general = name.substr(0, dot) + name.substr(name.find('.', dot + 7) + 1);
        const auto& v = recipe.contains(name) ? recipe[name] : recipe.contains(general) ? recipe[general] : recipe[name.starts_with("draft.") ? "draft" : "default"];
        if (v.is_array()) return {v.at(0), v.at(1), v.at(2)};
        return {v, 0, 0};
    };
    WeightIndex ready;
    int ready_fd = -1;
    if (recipe.contains("calibrated")) {
        const std::string path = recipe["calibrated"];
        ready = WeightIndex::read(path), ready_fd = open(path.c_str(), O_RDONLY);
    }

    WeightIndex index;
    for (const auto& m : source.matrices()) {
        const Bits b = bits_for(m.name);
        index.add(m.name, m.out, m.in, b.base, b.in, b.out);
    }
    for (const auto& v : source.vectors()) index.add(v.name, 1, int(v.values.size()), 32);

    const int fd = open(argv[1], O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0 || ftruncate(fd, off_t(index.data_start + index.data_bytes))) return std::perror(argv[1]), 1;
    index.write(fd);
    std::atomic<bool> failed = false;
    const auto put = [&](const void* data, size_t bytes, size_t offset) {
        if (pwrite(fd, data, bytes, off_t(index.data_start + offset)) != ssize_t(bytes)) failed = true;
    };
    for (const auto& v : source.vectors()) put(v.values.data(), v.values.size() * 4, index.at(v.name).offset);

    double error_sum = 0, weight_sum = 0;
    size_t params = 0, bytes = 0, copied = 0;
    for (const auto& m : source.matrices()) {
        const WeightEntry& e = index.at(m.name);
        const int panels = e.out / quant::kTileOut;
        const size_t groups = size_t(e.in / quant::kTileIn);
        params += size_t(e.out) * size_t(e.in), bytes += e.bytes;
        const auto r = ready.entries.find(m.name);
        const bool copy = r != ready.entries.end() && !m.name.starts_with("draft.") && r->second.bits == e.bits && r->second.fine_in == e.fine_in && r->second.fine_out == e.fine_out;
        copied += copy;
        std::atomic<int> next = 0;
        std::atomic<double> error = 0, energy = 0;
        std::vector<std::thread> threads;
        for (unsigned t = 0; t < std::thread::hardware_concurrency(); ++t) threads.emplace_back([&] {
            std::vector<std::byte> buffer;
            std::vector<float> row(size_t(e.in));
            double my_error = 0, my_energy = 0;
            for (int p; (p = next++) < panels;) {
                const auto at = [&](int panel, size_t group) { return quant::tile_at(e.bits, e.fine_in, e.fine_out, panel, panels, group, groups); };
                const size_t start = at(p, 0);
                buffer.resize(at(p + 1, 0) - start);
                if (copy && pread(ready_fd, buffer.data(), buffer.size(), off_t(ready.data_start + r->second.offset + start)) != ssize_t(buffer.size())) failed = true;
                for (int o = 0; o < quant::kTileOut && !copy; ++o) {
                    Source::read_row(m, p * quant::kTileOut + o, row.data());
                    for (size_t g = 0; g < groups; ++g) {
                        int8_t q[quant::kTileIn];
                        float back[quant::kTileIn];
                        const float* w = &row[g * quant::kTileIn];
                        const int bits = quant::bits_at(e.bits, e.fine_in, e.fine_out, p, panels, g, groups);
                        const float scale = quant::fit_group(w, nullptr, bits, q);
                        std::byte* tile = &buffer[at(p, g) - start];
                        quant::store_group(tile, o, bits, q, scale);
                        quant::load_group(tile, o, bits, back);
                        for (int i = 0; i < quant::kTileIn; ++i) {
                            my_error += double(back[i] - w[i]) * double(back[i] - w[i]);
                            my_energy += double(w[i]) * double(w[i]);
                        }
                    }
                }
                put(buffer.data(), buffer.size(), e.offset + start);
            }
            error += my_error;
            energy += my_energy;
        });
        for (auto& t : threads) t.join();
        error_sum += error, weight_sum += energy;
    }
    if (failed || close(fd)) return std::fprintf(stderr, "reading or writing failed\n"), 1;
    std::printf("%.2f GB, %.3f bits per weight, %zu matrices copied, relative error of the others %.2e, %.0f s\n", double(bytes) / 1e9,
                double(bytes) * 8 / double(params), copied, weight_sum > 0 ? error_sum / weight_sum : 0,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
}
