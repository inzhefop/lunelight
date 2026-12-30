// Calibrated quantization (src/model/calibrate.h) of all layers of the target.
// Usage (from the repository root):
//   lune-calibrate measure TEACHER.bin MAX_TOKENS TOKENS.i32...
//     Prints for every matrix the output error with 4 bits and with 6 bits for the most important 0, 1/16, 1/8, 1/4, 1/2 and all of
//     its inputs (gate and up together: of its neurons, error measured after ffn.down). Input of scripts/mix.py.
//   lune-calibrate write TEACHER.bin MAX_TOKENS TOKENS.i32... OUT.bin[,OUT.bin...]
//     Replaces the layer matrices of the files (from lune-convert, which decides the bits) by calibrated ones.
// TEACHER.bin runs the texts and provides the real inputs of every matrix; it must have the same layout.
// Environment: FIRST and LAST layer to work on, STRIDE: only every nth.
#include <Accelerate/Accelerate.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <thread>

#include "engine/engine.h"
#include "model/calibrate.h"
#include "model/layout.h"
#include "model/quant.h"
#include "model/source.h"

using namespace lune;
using Clock = std::chrono::steady_clock;
static double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

constexpr float kFractions[] = {0, 1 / 16.f, 1 / 8.f, 1 / 4.f, 1 / 2.f, 1};

static std::vector<float> times(const std::vector<float>& x, const std::vector<float>& w, int in) {  // x * w^T
    const int rows = int(x.size() / size_t(in)), out = int(w.size() / size_t(in));
    std::vector<float> y(size_t(rows) * size_t(out));
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, out, in, 1, x.data(), in, w.data(), in, 0, y.data(), out);
    return y;
}

static double energy(const std::vector<float>& x) {
    float e;
    vDSP_svesq(x.data(), 1, &e, x.size());
    return double(e);
}

static std::vector<float> minus(const std::vector<float>& a, const std::vector<float>& b) {
    std::vector<float> d(a.size());
    vDSP_vsub(b.data(), 1, a.data(), 1, d.data(), 1, d.size());
    return d;
}

static std::vector<float> read_matrix(const Source::Matrix& m, int step = 1, int first = 0) {  // every step-th output
    const int rows = (m.out - first + step - 1) / step;
    std::vector<float> w(size_t(rows) * size_t(m.in));
    std::atomic<int> next = 0;
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < std::thread::hardware_concurrency(); ++t) threads.emplace_back([&] {
        for (int r; (r = next++) < rows;) Source::read_row(m, first + r * step, &w[size_t(r) * size_t(m.in)]);
    });
    for (auto& t : threads) t.join();
    return w;
}

static std::vector<float> solved(const calibrate::Hessian& h, const std::vector<float>& w, int fine) {
    std::vector<float> q(w);
    const int out = int(w.size() / size_t(h.size()));
    std::vector<std::byte> tiles(quant::matrix_bytes(out, h.size(), 4, fine));
    h.solve(q, out, fine, tiles.data());
    return q;
}

static float gelu(float x) { return 0.5f * x * (1 + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x))); }

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    const bool measure = mode == "measure";
    if (argc < 5 || (!measure && mode != "write")) return std::fprintf(stderr, "usage: lune-calibrate measure TEACHER MAX_TOKENS TOKENS... | write TEACHER MAX_TOKENS TOKENS... OUT\n"), 2;
    const int max_tokens = std::atoi(argv[3]), kCheck = 2048;  // the last kCheck tokens only measure the result
    std::vector<int32_t> tokens;
    std::vector<std::pair<int, int>> texts;  // start, length
    constexpr int kLongest = 2048;
    for (int i = 4; i < argc - !measure && int(tokens.size()) < max_tokens; ++i) {
        std::ifstream f(argv[i], std::ios::binary | std::ios::ate);
        std::vector<int32_t> t(size_t(f.tellg()) / 4);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(t.data()), std::streamsize(t.size() * 4));
        t.resize(std::min(t.size(), size_t(kLongest)) / 64 * 64);
        texts.push_back({int(tokens.size()), int(t.size())});
        tokens.insert(tokens.end(), t.begin(), t.end());
    }
    const int n = int(tokens.size());
    std::printf("%d tokens in %zu texts\n", n, texts.size());

    struct Output {
        int fd;
        WeightIndex index;
    };
    std::vector<Output> outputs;
    std::stringstream names(measure ? "" : argv[argc - 1]);
    for (std::string name; std::getline(names, name, ',');) outputs.push_back({open(name.c_str(), O_RDWR), WeightIndex::read(name)});
    const MetalContext ctx;
    Engine engine(ctx, argv[2], kLongest, kLongest);
    engine.reserve_capture();
    std::printf("%.1f GB reserved\n", double(engine.bytes_reserved()) / 1e9);
    Layout layout = Layout::plain();
    layout.hidden = engine.hidden_order();
    for (int l = 0; l < cfg::kLayers; ++l) layout.ffn[size_t(l)] = engine.ffn_order(l);
    const Source source("models/Scotoma-2-31B-MTP", layout);
    for (const auto& [fd, index] : outputs) {  // same layout?
        const WeightEntry& e = index.at("order.hidden");
        std::vector<float> order(static_cast<size_t>(e.in));
        if (pread(fd, order.data(), e.bytes, off_t(index.data_start + e.offset)) != ssize_t(e.bytes) || !std::equal(order.begin(), order.end(), layout.hidden.begin())) fatal("teacher and output have different layouts");
    }

    std::vector<float> h(size_t(n) * cfg::kHidden), after(h.size());
    for (int p = 0; p < n; p += 64) engine.embed({&tokens[size_t(p)], 64}, &h[size_t(p) * cfg::kHidden]);
    const auto setting = [](const char* name, int otherwise) { return std::getenv(name) ? std::atoi(std::getenv(name)) : otherwise; };
    const int first = setting("FIRST", 0), last = setting("LAST", cfg::kLayers - 1), stride = setting("STRIDE", 1);

    for (int layer = 0; layer <= last; ++layer) {
        const auto start = Clock::now();
        const std::string prefix = "layers." + std::to_string(layer) + ".";
        const bool work = layer >= first && (layer - first) % stride == 0;
        std::string report;
        const auto say = [&](const std::string& name, const std::vector<double>& errors) {
            report += " " + name;
            for (const double e : errors) {
                char text[32];
                std::snprintf(text, sizeof text, " %.3g", e);
                report += text;
            }
        };
        // One matrix input at a time, so that only one Hessian exists.
        struct Input {
            Engine::Tap tap;
            std::vector<std::string> matrices;
        };
        const std::vector<Input> inputs = {{Engine::Tap::Attention, cfg::is_global(layer) ? std::vector<std::string>{"attn.q", "attn.k"} : std::vector<std::string>{"attn.q", "attn.k", "attn.v"}},
                                           {Engine::Tap::Output, {"attn.o"}},
                                           {Engine::Tap::Ffn, {"ffn.gate", "ffn.up"}},
                                           {Engine::Tap::Down, {"ffn.down"}}};
        for (const Input& input : inputs) {
            if (!work && input.tap != Engine::Tap::Attention) continue;
            const int in = source.matrix(prefix + input.matrices[0]).in, groups = in / 64;
            calibrate::Hessian hessian(work ? in : 0);
            constexpr int kBlock = 1024;
            std::vector<float> x(size_t(kBlock) * size_t(in)), check;
            int filled = 0;
            for (const auto& [begin, length] : texts)
                for (int p = 0; p < length; p += 64) {
                    const size_t at = size_t(begin + p);
                    engine.run_layer(layer, &h[at * cfg::kHidden], 64, p, &after[at * cfg::kHidden], input.tap, &x[size_t(filled) * size_t(in)]);
                    filled += 64;
                    if (work && (filled == kBlock || int(at) + 64 == n)) {
                        if (int(at) < n - kCheck) hessian.add(x.data(), filled);
                        else check.insert(check.end(), x.begin(), x.begin() + ptrdiff_t(filled) * in);
                    }
                    if (filled == kBlock) filled = 0;
                }
            if (!work) continue;
            hessian.factor(0.01f);
            if (measure && input.tap == Engine::Tap::Ffn) {
                // Every 4th neuron stands for its neighbours. The error is what it adds after ffn.down.
                constexpr int kSkip = 4;
                check.resize(size_t(kBlock) * size_t(in));
                const auto activate = [](std::vector<float> g, const std::vector<float>& u) {
                    for (size_t k = 0; k < g.size(); ++k) g[k] = gelu(g[k]) * u[k];
                    return g;
                };
                const auto& down = source.matrix(prefix + "ffn.down");
                const std::vector<float> d = read_matrix(down, 8);  // [672][neurons]
                const double all = energy(times(activate(times(check, read_matrix(source.matrix(prefix + "ffn.gate")), in), times(check, read_matrix(source.matrix(prefix + "ffn.up")), in)), d, cfg::kFfn));
                const auto gate = read_matrix(source.matrix(prefix + "ffn.gate"), kSkip), up = read_matrix(source.matrix(prefix + "ffn.up"), kSkip);
                const size_t count = size_t(cfg::kFfn / kSkip);
                std::vector<float> use(d.size() / kSkip);
                for (size_t k = 0; k < use.size(); ++k) use[k] = d[k / count * size_t(cfg::kFfn) + k % count * kSkip];
                const auto exact = activate(times(check, gate, in), times(check, up, in));
                const auto rough = minus(activate(times(check, solved(hessian, gate, 0), in), times(check, solved(hessian, up, 0), in)), exact);
                const auto good = minus(activate(times(check, solved(hessian, gate, groups), in), times(check, solved(hessian, up, groups), in)), exact);
                std::vector<double> errors;
                for (const float f : kFractions) {
                    std::vector<float> mixed(rough);
                    for (size_t k = 0; k < mixed.size(); ++k)
                        if (k % count >= size_t(float(count) * (1 - f))) mixed[k] = good[k];
                    errors.push_back(energy(times(mixed, use, int(count))) * kSkip / all);
                }
                say("ffn.gateup", errors);
                continue;
            }
            for (const std::string& name : input.matrices) {
                const auto& m = source.matrix(prefix + name);
                std::vector<double> errors;
                if (measure) {
                    const auto w = read_matrix(m, m.out / 1024);
                    const double all = energy(times(check, w, in));
                    for (const float f : kFractions) errors.push_back(energy(times(check, minus(solved(hessian, w, int(float(groups) * f)), w), in)) / all);
                } else {
                    const auto w = read_matrix(m);
                    for (const auto& [fd, index] : outputs) {
                        const WeightEntry& e = index.at(m.name);
                        if (e.bits != 4 || e.out != m.out || e.in != m.in) fatal("the output file must have 4 bits, partly 6, in all layers");
                        std::vector<std::byte> tiles(e.bytes);
                        std::vector<float> q(w);
                        const size_t coarse = size_t(m.out - e.fine_out * quant::kTileOut) * size_t(in);
                        for (const bool fine : {false, true}) {
                            std::vector<float> part(q.begin() + ptrdiff_t(fine ? coarse : 0), fine ? q.end() : q.begin() + ptrdiff_t(coarse));
                            if (part.empty()) continue;
                            hessian.solve(part, int(part.size() / size_t(in)), fine ? groups : e.fine_in, &tiles[fine ? quant::tile_at(4, e.fine_in, e.fine_out, m.out / 32 - e.fine_out, m.out / 32, 0, size_t(groups)) : 0]);
                            std::copy(part.begin(), part.end(), q.begin() + ptrdiff_t(fine ? coarse : 0));
                        }
                        errors.push_back(energy(times(check, minus(q, w), in)) / energy(times(check, w, in)));
                        if (pwrite(fd, tiles.data(), tiles.size(), off_t(index.data_start + e.offset)) != ssize_t(tiles.size())) fatal("write failed");
                    }
                }
                say(name, errors);
            }
        }
        h.swap(after);
        if (!work) continue;
        std::printf("layer %d (%.0f s):%s\n", layer, since(start), report.c_str());
        std::fflush(stdout);
    }
}
