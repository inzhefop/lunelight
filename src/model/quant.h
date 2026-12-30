#pragma once
#include <cstddef>
#include <cstdint>

// The weight format. A matrix [out, in] is cut into panels of 32 outputs, a panel into tiles of 64 inputs.
// One tile, in the order the Neural Accelerator kernels read it:
//   4 bits: int4 [32][64]                                      then 32 fp16 scales   1088 bytes, 4.25 bits per weight
//   6 bits: int4 [32][64] high part, int2 [32][64] low part    then 32 fp16 scales   1600 bytes, 6.25 bits per weight
//   8 bits: int8 [32][64]                                      then 32 fp16 scales   2112 bytes, 8.25 bits per weight
// A matrix of 4 bits can have 6 bits where it matters most: in the last `fine_in` tiles of every panel, or in its last `fine_out`
// panels. The dims are sorted so that the important ones come last (src/model/layout.h).
// weight = scale * q, and for 6 bits q = 4 * high + low with low in -2 ... 1. Scales may be negative.
namespace lune::quant {

inline constexpr int kTileOut = 32, kTileIn = 64;

constexpr size_t tile_bytes(int bits) { return size_t(kTileOut) * size_t(bits * 8 + 2); }
constexpr int group_bits(size_t group, size_t groups, int fine) { return group + size_t(fine) >= groups ? 6 : 4; }
constexpr size_t group_offset(size_t group, size_t groups, int fine) {
    const size_t coarse = groups - size_t(fine);
    return group * tile_bytes(4) + (group > coarse ? (group - coarse) * (tile_bytes(6) - tile_bytes(4)) : 0);
}
constexpr size_t matrix_bytes(int out, int in, int bits, int fine_in = 0, int fine_out = 0) {
    const size_t panels = size_t(out / kTileOut), groups = size_t(in / kTileIn);
    if (bits != 4) return panels * groups * tile_bytes(bits);
    return panels * group_offset(groups, groups, fine_in) + size_t(fine_out) * groups * (tile_bytes(6) - tile_bytes(4));
}
constexpr int bits_at(int bits, int fine_in, int fine_out, int panel, int panels, size_t group, size_t groups) {
    return bits != 4 ? bits : panel + fine_out >= panels ? 6 : group_bits(group, groups, fine_in);
}
// Start of a tile within its matrix.
constexpr size_t tile_at(int bits, int fine_in, int fine_out, int panel, int panels, size_t group, size_t groups) {
    if (bits != 4) return (size_t(panel) * groups + group) * tile_bytes(bits);
    const int coarse = panels - fine_out;
    const size_t start = size_t(panel < coarse ? panel : coarse) * group_offset(groups, groups, fine_in);
    return panel < coarse ? start + group_offset(group, groups, fine_in) : start + (size_t(panel - coarse) * groups + group) * tile_bytes(6);
}
constexpr int min_q(int bits) { return bits == 6 ? -34 : -(1 << (bits - 1)); }
constexpr int max_q(int bits) { return bits == 6 ? 29 : (1 << (bits - 1)) - 1; }

// Best scale and integers for one group of 64 weights, by weighted squared error. importance may be null.
float fit_group(const float* w, const float* importance, int bits, int8_t* q);

// Stores one group (64 inputs of one output) into its tile.
void store_group(std::byte* tile, int out_in_tile, int bits, const int8_t* q, float scale);
void load_group(const std::byte* tile, int out_in_tile, int bits, float* w);

}  // namespace lune::quant
