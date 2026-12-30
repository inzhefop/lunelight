#include <array>
#include <cmath>
#include <random>
#include <vector>

#include "model/calibrate.h"
#include "model/quant.h"
#include "test.h"

using namespace lune;

TEST(quant_store_load_round_trip) {
    for (const int bits : {4, 6, 8}) {
        std::vector<std::byte> tile(quant::tile_bytes(bits));
        std::mt19937 rng(1);
        for (int o = 0; o < quant::kTileOut; ++o) {
            int8_t q[64];
            float w[64];
            for (int8_t& v : q) v = int8_t(std::uniform_int_distribution<int>(quant::min_q(bits), quant::max_q(bits))(rng));
            quant::store_group(tile.data(), o, bits, q, -0.5f);
            quant::load_group(tile.data(), o, bits, w);
            for (int i = 0; i < 64; ++i) CHECK(w[i] == float(q[i]) * -0.5f);
        }
    }
}

// Calibrated rounding must keep the outputs for correlated inputs better than rounding each weight on its own.
TEST(calibrated_rounding_beats_plain_rounding) {
    constexpr int n = 192, out = 64, rows = 1024;
    std::mt19937 rng(2);
    std::normal_distribution<float> normal;
    std::vector<float> mix(n * n), x(rows * n), w(out * n);
    for (float& v : mix) v = normal(rng) * (rng() % 8 == 0 ? 3.0f : 0.1f);
    for (int r = 0; r < rows; ++r) {
        float z[24];
        for (float& v : z) v = normal(rng);
        for (int i = 0; i < n; ++i) {
            float& v = x[size_t(r * n + i)] = 0.3f * normal(rng);
            for (int k = 0; k < 24; ++k) v += mix[size_t(i * n + k)] * z[k];
        }
    }
    for (float& v : w) v = normal(rng);
    const auto error = [&](const std::vector<float>& q) {
        double sum = 0;
        for (int r = 0; r < rows; ++r)
            for (int o = 0; o < out; ++o) {
                double d = 0;
                for (int i = 0; i < n; ++i) d += double(q[size_t(o * n + i)] - w[size_t(o * n + i)]) * double(x[size_t(r * n + i)]);
                sum += d * d;
            }
        return sum;
    };
    calibrate::Hessian h(n);
    h.add(x.data(), rows);
    h.factor(0.01f);
    // All 4 bits, all 6 bits, and 6 bits in the last of three groups.
    for (const int fine : {0, 3, 1}) {
        std::vector<float> plain(w), ours(w);
        const auto bits = [&](size_t group) { return quant::group_bits(group, 3, fine); };
        for (size_t g = 0; g < plain.size(); g += 64) {
            int8_t q[64];
            const float s = quant::fit_group(&w[g], nullptr, bits(g / 64 % 3), q);
            for (size_t i = 0; i < 64; ++i) plain[g + i] = float(q[i]) * s;
        }
        std::vector<std::byte> tiles(quant::matrix_bytes(out, n, 4, fine));
        h.solve(ours, out, fine, tiles.data());
        CHECK(error(ours) < 0.5 * error(plain));
        for (size_t g = 0; g < 3; ++g) {
            float back[64];
            quant::load_group(tiles.data() + quant::tile_at(4, fine, 0, 1, out / 32, g, 3), 5, bits(g), back);
            for (size_t i = 0; i < 64; ++i) CHECK(back[i] == ours[37 * n + g * 64 + i]);
        }
    }
}

TEST(quant_tiles_fill_a_matrix_exactly) {
    for (const auto& [bits, in, out] : {std::array{4, 0, 0}, std::array{4, 3, 0}, std::array{4, 10, 0}, std::array{4, 0, 6}, std::array{6, 0, 0}, std::array{8, 0, 0}}) {
        constexpr int panels = 8, groups = 10;
        size_t at = 0;
        for (int p = 0; p < panels; ++p)
            for (size_t g = 0; g < groups; ++g) {
                CHECK(quant::tile_at(bits, in, out, p, panels, g, groups) == at);
                at += quant::tile_bytes(quant::bits_at(bits, in, out, p, panels, g, groups));
            }
        CHECK(at == quant::matrix_bytes(panels * 32, groups * 64, bits, in, out));
    }
}
