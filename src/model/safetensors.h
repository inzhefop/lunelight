#pragma once
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace lune {

// Read-only, memory-mapped view of a safetensors checkpoint (one file or a directory of shards).
class Safetensors {
public:
    struct Tensor {
        const std::byte* data;
        size_t bytes;
        std::string dtype;
        std::vector<int64_t> shape;
    };

    explicit Safetensors(const std::string& directory);
    ~Safetensors();
    Safetensors(const Safetensors&) = delete;
    Safetensors& operator=(const Safetensors&) = delete;

    const Tensor& at(const std::string& name) const;
    bool contains(const std::string& name) const { return tensors_.contains(name); }

private:
    struct Mapping {
        void* base;
        size_t bytes;
    };
    std::vector<Mapping> mappings_;
    std::unordered_map<std::string, Tensor> tensors_;
};

}  // namespace lune
