#include "model/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <nlohmann/json.hpp>

namespace lune {
namespace {
[[noreturn]] void fail(const std::string& what) {
    std::fprintf(stderr, "fatal: %s\n", what.c_str());
    std::exit(1);
}
}  // namespace

Safetensors::Safetensors(const std::string& directory) {
    namespace fs = std::filesystem;
    if (!fs::is_directory(directory)) fail("no such model directory: " + directory);
    for (const auto& entry : fs::directory_iterator(directory)) {
        if (entry.path().extension() != ".safetensors") continue;
        const std::string path = entry.path();
        const int fd = open(path.c_str(), O_RDONLY);
        struct stat st {};
        if (fd < 0 || fstat(fd, &st) != 0 || st.st_size < 8) fail("cannot open " + path);
        const size_t size = size_t(st.st_size);
        void* base = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (base == MAP_FAILED) fail("cannot map " + path);
        mappings_.push_back({base, size});

        const auto* bytes = static_cast<const std::byte*>(base);
        uint64_t header = 0;
        std::memcpy(&header, bytes, 8);
        if (header > size - 8) fail("damaged header in " + path);
        const auto* text = reinterpret_cast<const char*>(bytes + 8);
        const auto json = nlohmann::json::parse(text, text + header, nullptr, false);
        if (!json.is_object()) fail("damaged header in " + path);
        for (const auto& [name, t] : json.items()) {
            if (name == "__metadata__") continue;
            const size_t begin = t.at("data_offsets").at(0), end = t.at("data_offsets").at(1);
            if (begin > end || end > size - 8 - header) fail("tensor outside file: " + name + " in " + path);
            tensors_[name] = {bytes + 8 + header + begin, end - begin, t.at("dtype"), t.at("shape")};
        }
    }
    if (tensors_.empty()) fail("no safetensors files in " + directory);
}

Safetensors::~Safetensors() {
    for (const Mapping& m : mappings_) munmap(m.base, m.bytes);
}

const Safetensors::Tensor& Safetensors::at(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) fail("missing tensor " + name);
    return it->second;
}

}  // namespace lune
