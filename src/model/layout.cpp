#include "model/layout.h"

#include <fstream>
#include <numeric>
#include <stdexcept>

namespace lune {

Layout Layout::plain() {
    Layout l;
    l.hidden.resize(size_t(cfg::kHidden));
    std::iota(l.hidden.begin(), l.hidden.end(), 0);
    std::vector<int> neurons(static_cast<size_t>(cfg::kFfn));
    std::iota(neurons.begin(), neurons.end(), 0);
    l.ffn.assign(size_t(cfg::kLayers), neurons);
    l.kv_factors.assign(size_t(cfg::kLayers) * cfg::kKvFactors, 1.0f);
    l.draft_tokens.resize(size_t(cfg::kVocab));
    std::iota(l.draft_tokens.begin(), l.draft_tokens.end(), 0);
    return l;
}

Layout Layout::read(const std::string& path) {
    Layout l = plain();
    if (path.empty()) return l;
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char*>(l.hidden.data()), std::streamsize(l.hidden.size() * 4));
    for (auto& order : l.ffn) f.read(reinterpret_cast<char*>(order.data()), std::streamsize(order.size() * 4));
    if (!f.read(reinterpret_cast<char*>(l.kv_factors.data()), std::streamsize(l.kv_factors.size() * 4))) throw std::runtime_error("cannot read " + path + ", make it with lune-layout");
    return l;
}

void Layout::read_tokens(const std::string& path) {
    if (path.empty()) return;
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char*>(&draft_common), 4);
    if (!f.read(reinterpret_cast<char*>(draft_tokens.data()), std::streamsize(draft_tokens.size() * 4))) throw std::runtime_error("cannot read " + path + ", make it with scripts/make_draft_words.py");
}

void Layout::write(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(hidden.data()), std::streamsize(hidden.size() * 4));
    for (const auto& order : ffn) f.write(reinterpret_cast<const char*>(order.data()), std::streamsize(order.size() * 4));
    f.write(reinterpret_cast<const char*>(kv_factors.data()), std::streamsize(kv_factors.size() * 4));
    if (!f.flush()) throw std::runtime_error("cannot write " + path);
}

}  // namespace lune
