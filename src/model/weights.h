#pragma once
#include <map>
#include <string>

// Lunelight's own weight file: one JSON line with the tensor table, then page-aligned data.
namespace lune {

struct WeightEntry {
    size_t offset = 0, bytes = 0;  // offset is from the start of the data section
    int out = 0, in = 0;           // vectors have out = 1
    int bits = 32;                 // 32: float32 vector, otherwise see quant.h
    int fine_in = 0, fine_out = 0;
};

struct WeightIndex {
    std::map<std::string, WeightEntry> entries;
    size_t data_start = 0;  // file offset, a multiple of 16384
    size_t data_bytes = 0;

    static WeightIndex read(const std::string& path);
    void write(int fd) const;  // header only, padded to data_start
    WeightEntry& add(const std::string& name, int out, int in, int bits, int fine_in = 0, int fine_out = 0);
    const WeightEntry& at(const std::string& name) const;
};

}  // namespace lune
