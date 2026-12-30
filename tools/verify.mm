// Compares the reference model with Hugging Face outputs saved by scripts/reference.py.
// Usage: lune-verify layers | draft | full CHUNK   (run from the repository root)
//   draft: a few seconds. Runs only layers 58 and 59, whose KV the drafter reads, then the drafter.
//   layers: each layer gets Hugging Face's input, so errors do not accumulate. Also checks the drafter.
//   full CHUNK: runs our own activations end to end, CHUNK tokens at a time, with the smallest legal sliding ring.
#include "model/reference.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

using namespace lune;

static const std::string kDir = "build/reference/";

template <class T>
static std::vector<T> load(const std::string& name) {
    std::ifstream f(kDir + name, std::ios::binary | std::ios::ate);
    if (!f) fatal(("missing " + kDir + name + ", run scripts/reference.py").c_str());
    std::vector<T> v(size_t(f.tellg()) / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * sizeof(T)));
    return v;
}

// Largest error over rows, relative to that row's RMS in the reference.
static double row_error(const float* ours, const float* ref, size_t rows, size_t width) {
    double worst = 0;
    for (size_t r = 0; r < rows; ++r) {
        double diff = 0, norm = 0;
        for (size_t i = r * width; i < (r + 1) * width; ++i) {
            diff += (double(ours[i]) - ref[i]) * (double(ours[i]) - ref[i]);
            norm += double(ref[i]) * ref[i];
        }
        const double e = std::sqrt(diff / norm);
        worst = std::isfinite(e) ? std::max(worst, e) : INFINITY;
    }
    return worst;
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

static int failures = 0;
static void report(const std::string& what, double value, double limit) {
    const bool ok = value <= limit;  // false for NaN
    failures += !ok;
    std::printf("%-26s %.2e  %s\n", what.c_str(), value, ok ? "ok" : "FAIL");
}

static float* floats(id<MTLBuffer> b) { return static_cast<float*>(b.contents); }

static void check_logits(ReferenceModel& model, id<MTLBuffer> hidden, int last_rows_start) {
    const auto ref = load<float>("logits.f32");
    const int rows = int(ref.size() / cfg::kVocab);
    id<MTLBuffer> out = model.activations(rows, cfg::kVocab);
    model.logits(hidden, last_rows_start - rows, rows, out);
    report("logits", row_error(floats(out), ref.data(), size_t(rows), cfg::kVocab), 1e-2);
    double worst = 0;
    for (int r = 0; r < rows; ++r) worst = std::max(worst, kl(&ref[size_t(r) * cfg::kVocab], floats(out) + size_t(r) * cfg::kVocab, cfg::kVocab));
    report("logits, KL (nats)", worst, 1e-4);
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    const int chunk = argc > 2 ? std::atoi(argv[2]) : 0;
    if (mode != "layers" && mode != "draft" && !(mode == "full" && chunk > 0)) return std::fprintf(stderr, "usage: lune-verify layers | draft | full CHUNK\n"), 2;
    const MetalContext ctx;
    const Safetensors target("models/G4-LuneLight-v1.1-31B"), drafter("models/Scotoma-2-31B-MTP");
    const auto tokens = load<int32_t>("tokens.i32");
    const int n = int(tokens.size());
    const int rows = mode == "full" ? chunk : n;
    ReferenceModel model(ctx, target, drafter, rows, cfg::kWindow + std::max(rows - 1, 1), n);
    id<MTLBuffer> x = model.activations(n, cfg::kHidden);
    const size_t bytes = size_t(n) * cfg::kHidden * 4;

    model.embed(tokens.data(), n, x);
    report("embedding", row_error(floats(x), load<float>("embed.f32").data(), size_t(n), cfg::kHidden), 1e-6);

    if (mode != "full") {
        const int first = mode == "draft" ? cfg::kSharedSliding : 0;
        std::vector<float> input = load<float>(first ? "layer_57.f32" : "embed.f32");
        for (int i = first; i < cfg::kLayers; ++i) {
            char name[32];
            std::snprintf(name, sizeof name, "layer_%02d.f32", i);
            const auto ref = load<float>(name);
            std::memcpy(x.contents, input.data(), bytes);
            model.layer(i, x, n, 0);
            report(name, row_error(floats(x), ref.data(), size_t(n), cfg::kHidden), 5e-5);
            input = ref;
        }
        std::memcpy(x.contents, input.data(), bytes);
    } else {
        id<MTLBuffer> part = model.activations(chunk, cfg::kHidden);
        for (int i = 0; i < cfg::kLayers; ++i) {
            for (int p = 0; p < n; p += chunk) {
                const int count = std::min(chunk, n - p);
                float* at = floats(x) + size_t(p) * cfg::kHidden;
                std::memcpy(part.contents, at, size_t(count) * cfg::kHidden * 4);
                model.layer(i, part, count, p);
                std::memcpy(at, part.contents, size_t(count) * cfg::kHidden * 4);
            }
        }
        report("layer 59, accumulated", row_error(floats(x), load<float>("layer_59.f32").data(), size_t(n), cfg::kHidden), 1e-2);
    }
    model.final_norm(x, n);
    report("final norm", row_error(floats(x), load<float>("hidden.f32").data(), size_t(n), cfg::kHidden), 1e-2);
    check_logits(model, x, n);

    // End to end, the drafter starts from a state that carries the rounding of 60 layers.
    const double draft_limit = mode == "full" ? 5e-4 : 2e-5;
    const auto draft_tokens = load<int32_t>("draft_tokens.i32");
    const auto draft_logits = load<float>("draft_logits.f32"), draft_hidden = load<float>("draft_hidden.f32");
    id<MTLBuffer> state = model.activations(1, cfg::kHidden), out = model.activations(1, cfg::kVocab);
    std::memcpy(state.contents, floats(x) + size_t(n - 1) * cfg::kHidden, cfg::kHidden * 4);
    for (size_t s = 0; s + 1 < draft_tokens.size(); ++s) {
        model.draft(draft_tokens[s], state, n, out);
        report("draft step " + std::to_string(s) + " logits", row_error(floats(out), &draft_logits[s * cfg::kVocab], 1, cfg::kVocab), draft_limit);
        report("draft step " + std::to_string(s) + " state", row_error(floats(state), &draft_hidden[s * cfg::kHidden], 1, cfg::kHidden), draft_limit);
        const float* l = floats(out);
        if (std::max_element(l, l + cfg::kVocab) - l != draft_tokens[s + 1]) report("draft step argmax", 1, 0);
    }
    std::printf("%s\n", failures ? "FAILED" : "all checks passed");
    return failures != 0;
}
