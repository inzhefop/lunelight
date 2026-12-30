// Writes llama.cpp's logits for the last ROWS tokens. Usage: llama_logits MODEL.gguf TOKENS.i32 ROWS OUT.f32
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
#include "llama.h"
int main(int, char** v) {
    std::ifstream f(v[2], std::ios::binary | std::ios::ate); std::vector<llama_token> t(size_t(f.tellg()) / 4); f.seekg(0); f.read((char*)t.data(), t.size() * 4);
    const int n = int(t.size()), rows = atoi(v[3]);
    llama_log_set([](ggml_log_level l, const char* s, void*) { if (l >= GGML_LOG_LEVEL_WARN) fputs(s, stderr); }, nullptr);
    llama_backend_init(); auto mp = llama_model_default_params(); mp.n_gpu_layers = 999;
    auto* m = llama_model_load_from_file(v[1], mp); auto cp = llama_context_default_params(); cp.n_ctx = n + 64; cp.n_batch = 512; cp.n_ubatch = 512;
    auto* c = llama_init_from_model(m, cp); FILE* o = fopen(v[4], "wb"); const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(m));
    for (int p = 0; p < n; p += 512) {
        llama_batch b = llama_batch_init(512, 0, 1); b.n_tokens = std::min(512, n - p);
        for (int i = 0; i < b.n_tokens; ++i) { b.token[i] = t[p + i]; b.pos[i] = p + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = p + i >= n - rows; }
        if (llama_decode(c, b)) return puts("decode failed"), 1;
        for (int i = 0; i < b.n_tokens; ++i) if (b.logits[i]) fwrite(llama_get_logits_ith(c, i), 4, vocab, o);
        llama_batch_free(b);
    }
    fclose(o); llama_free(c); llama_model_free(m);
}
