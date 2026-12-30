#include "model/weights.h"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>

#include "model/quant.h"
#include "nlohmann/json.hpp"

namespace lune {

static constexpr size_t kPage = 16384, kHeaderBytes = 16 * kPage;

[[noreturn]] static void fail(const std::string& what) {
    std::fprintf(stderr, "fatal: %s\n", what.c_str());
    std::exit(1);
}

WeightEntry& WeightIndex::add(const std::string& name, int out, int in, int bits, int fine_in, int fine_out) {
    WeightEntry e{data_bytes, bits == 32 ? size_t(out) * size_t(in) * 4 : quant::matrix_bytes(out, in, bits, fine_in, fine_out), out, in, bits, fine_in, fine_out};
    if (bits != 32 && (out % quant::kTileOut || in % quant::kTileIn)) fail("matrix does not fit the tiles: " + name);
    data_bytes += (e.bytes + kPage - 1) / kPage * kPage;
    data_start = kHeaderBytes;
    return entries[name] = e;
}

const WeightEntry& WeightIndex::at(const std::string& name) const {
    const auto it = entries.find(name);
    if (it == entries.end()) fail("no such weight: " + name);
    return it->second;
}

void WeightIndex::write(int fd) const {
    nlohmann::json j{{"format", "lunelight-2"}, {"data_bytes", data_bytes}};
    for (const auto& [name, e] : entries) j["tensors"][name] = {e.offset, e.bytes, e.out, e.in, e.bits, e.fine_in, e.fine_out};
    std::string text = j.dump();
    if (text.size() >= kHeaderBytes) fail("weight header is too large");
    text.resize(kHeaderBytes, '\n');
    if (pwrite(fd, text.data(), text.size(), 0) != ssize_t(text.size())) fail("cannot write the weight header");
}

WeightIndex WeightIndex::read(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::string text(kHeaderBytes, '\0');
    if (!f.read(text.data(), std::streamsize(text.size()))) fail("cannot read " + path + ", run lune-convert first");
    const auto j = nlohmann::json::parse(text, nullptr, false);
    if (j.is_discarded() || j.value("format", "") != "lunelight-2") fail("not a Lunelight weight file: " + path);
    WeightIndex index;
    index.data_start = kHeaderBytes;
    index.data_bytes = j["data_bytes"];
    for (const auto& [name, t] : j["tensors"].items()) index.entries[name] = {t[0], t[1], t[2], t[3], t[4], t[5], t[6]};
    return index;
}

}  // namespace lune
