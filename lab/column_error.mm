// How much of the 4-bit error sits in which columns, with the input dims sorted by size. Usage: column_error TEACHER LAYER TOKENS.i32...
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <thread>
#include "engine/engine.h"
#include "model/calibrate.h"
#include "model/quant.h"
#include "model/source.h"
using namespace lune;
int main(int argc, char** argv) {
    std::vector<int32_t> tokens;
    for (int i = 3; i < argc; ++i) {
        std::ifstream f(argv[i], std::ios::binary | std::ios::ate);
        std::vector<int32_t> t(size_t(f.tellg()) / 4); f.seekg(0); f.read((char*)t.data(), std::streamsize(t.size() * 4));
        t.resize(1856); tokens.insert(tokens.end(), t.begin(), t.end());
    }
    const int n = int(tokens.size()), target = std::atoi(argv[2]);
    const Source source; const MetalContext ctx; Engine engine(ctx, argv[1], 2048, 2048); engine.reserve_capture();
    std::vector<float> h(size_t(n) * cfg::kHidden), after(h.size()), check;
    for (int p = 0; p < n; p += 64) engine.embed({&tokens[size_t(p)], 64}, &h[size_t(p) * cfg::kHidden]);
    std::vector<float> dummy(64 * size_t(cfg::kFfn));
    for (int l = 0; l < target; ++l) { for (int p = 0; p < n; p += 64) engine.run_layer(l, &h[size_t(p) * cfg::kHidden], 64, p % 1856, &after[size_t(p) * cfg::kHidden]); h.swap(after); }
    struct Input { Engine::Tap tap; const char* name; };
    for (const Input input : {Input{Engine::Tap::Attention, "attn.v"}, Input{Engine::Tap::Attention, "attn.q"}, Input{Engine::Tap::Output, "attn.o"}, Input{Engine::Tap::Ffn, "ffn.up"}, Input{Engine::Tap::Down, "ffn.down"}}) {
        const std::string name = "layers." + std::to_string(target) + "." + input.name;
        const auto& m = source.matrix(name);
        const size_t in = size_t(m.in), out = 1024;
        std::vector<float> x(size_t(n) * in);
        for (int p = 0; p < n; p += 64) engine.run_layer(target, &h[size_t(p) * cfg::kHidden], 64, p % 1856, &after[size_t(p) * cfg::kHidden], input.tap, &x[size_t(p) * in]);
        std::vector<float> size(in); std::vector<size_t> order(in); std::iota(order.begin(), order.end(), 0);
        for (size_t d = 0; d < in; ++d) vDSP_rmsqv(&x[d], vDSP_Stride(in), &size[d], vDSP_Length(n));
        std::vector<float> w(out * in), row(in);
        for (size_t r = 0; r < out; ++r) Source::read_row(m, int(r * size_t(m.out) / out), &w[r * in]);
        const int groups = int(in / 64);
        for (int sorted = 0; sorted < 2; ++sorted) {
            if (sorted) {
                std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return size[a] < size[b]; });
                for (size_t r = 0; r < size_t(n); ++r) { for (size_t d = 0; d < in; ++d) row[d] = x[r * in + order[d]]; std::copy(row.begin(), row.end(), &x[r * in]); }
                for (size_t r = 0; r < out; ++r) { for (size_t d = 0; d < in; ++d) row[d] = w[r * in + order[d]]; std::copy(row.begin(), row.end(), &w[r * in]); }
            }
            calibrate::Hessian hessian{int(in)}; const int train = n - 2048;
            hessian.add(x.data(), train); hessian.factor(0.01f);
            std::vector<float> y(2048 * out); float norm;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 2048, int(out), int(in), 1, &x[size_t(train) * in], int(in), w.data(), int(in), 0, y.data(), int(out)); vDSP_svesq(y.data(), 1, &norm, y.size());
            std::printf("%s %s: error at 6 bits for 0, 1/16, 1/8, 1/4, 1/2, all:", name.c_str(), sorted ? "sorted" : "as is ");
            for (const int fine : {0, groups / 16, groups / 8, groups / 4, groups / 2, groups}) {
                if (!sorted && fine && fine < groups) continue;
                std::vector<float> q(w); std::vector<std::byte> tiles(quant::group_offset(size_t(groups), size_t(groups), fine) * out / 32);
                hessian.solve(q, int(out), fine, tiles.data());
                for (size_t k = 0; k < q.size(); ++k) q[k] -= w[k];
                float s;
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 2048, int(out), int(in), 1, &x[size_t(train) * in], int(in), q.data(), int(in), 0, y.data(), int(out)); vDSP_svesq(y.data(), 1, &s, y.size());
                std::printf(" %.2e", s / norm);
            }
            std::puts(""); std::fflush(stdout);
        }
    }
}
