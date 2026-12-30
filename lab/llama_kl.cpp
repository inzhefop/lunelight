// KL of a GGUF in llama.cpp against the unquantized logits in build/eval, measured like `lune-check kl`.
// Build: clang++ -std=c++23 -O2 -Ithird_party/llama.cpp/include -Ithird_party/llama.cpp/ggml/include lab/llama_kl.cpp
//        -Lthird_party/llama.cpp/build/bin -lllama -Wl,-rpath,$PWD/third_party/llama.cpp/build/bin -o build/work/llama_kl
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>
#include "llama.h"
constexpr int V = 262144;
template <class T> std::vector<T> load(const char* p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) return {};
    std::vector<T> t(size_t(f.tellg()) / sizeof(T));
    f.seekg(0), f.read((char*)t.data(), std::streamsize(t.size() * sizeof(T)));
    return t;
}
int main(int, char** v) {
    llama_log_set([](ggml_log_level l, const char* s, void*) { if (l >= GGML_LOG_LEVEL_ERROR) fputs(s, stderr); }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    auto* m = llama_model_load_from_file(v[1], mp);
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096, cp.n_batch = cp.n_ubatch = 64;
    auto* c = llama_init_from_model(m, cp);
    double all = 0, same = 0;
    int rows = 0;
    std::vector<double> every;
    for (int s = 0;; ++s) {
        char name[64];
        snprintf(name, sizeof name, "build/eval/%02d.tokens.i32", s);
        const auto t = load<int32_t>(name);
        if (t.empty()) break;
        snprintf(name, sizeof name, "build/eval/%02d.logits.f16", s);
        const auto ref = load<__fp16>(name);
        llama_memory_clear(llama_get_memory(c), true);
        double sum = 0;
        for (int p = 0; p < int(t.size()); p += 64) {
            llama_batch b = llama_batch_init(64, 0, 1);
            b.n_tokens = std::min(64, int(t.size()) - p);
            for (int i = 0; i < b.n_tokens; ++i) b.token[i] = t[p + i], b.pos[i] = p + i, b.n_seq_id[i] = 1, b.seq_id[i][0] = 0, b.logits[i] = i % 4 == 0;
            if (llama_decode(c, b)) return puts("decode failed"), 1;
            for (int i = 0; i < b.n_tokens; i += 4) {
                const float* y = llama_get_logits_ith(c, i);
                const __fp16* x = &ref[size_t((p + i) / 4) * V];
                double zx = 0, zy = 0, k = 0;
                const float tx = *std::max_element(x, x + V), ty = *std::max_element(y, y + V);
                for (int j = 0; j < V; ++j) zx += std::exp(double(x[j]) - tx), zy += std::exp(double(y[j]) - ty);
                zx = std::log(zx) + tx, zy = std::log(zy) + ty;
                for (int j = 0; j < V; ++j) k += std::exp(x[j] - zx) * ((x[j] - zx) - (y[j] - zy));
                every.push_back(k), sum += k, same += std::max_element(x, x + V) - x == std::max_element(y, y + V) - y, ++rows;
            }
            llama_batch_free(b);
        }
        printf("text %d: KL %.4f\n", s, sum / ((t.size() + 3) / 4)), all += sum;
    }
    std::sort(every.begin(), every.end()), every.resize(every.size() * 95 / 100);
    double best = 0;
    for (double k : every) best += k / every.size();
    printf("best 95%%: KL %.5f; all: KL %.4f, same top token %.1f%%\n", best, all / rows, same / rows * 100);
    llama_free(c), llama_model_free(m);
}
