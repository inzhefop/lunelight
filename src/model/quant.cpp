#include "model/quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace lune::quant {

float fit_group(const float* w, const float* importance, int bits, int8_t* q) {
    const float lo = float(min_q(bits)), hi = float(max_q(bits));
    float peak = 0;
    for (int i = 0; i < kTileIn; ++i) peak = std::max(peak, std::fabs(w[i]));
    if (peak == 0) {
        std::memset(q, 0, kTileIn);
        return 0;
    }
    float best_gain = -1, best_scale = 0, best_step = 0;
    // The range has one more negative step than positive ones, so both signs of the scale are worth trying.
    const int steps = bits == 4 ? 20 : bits == 6 ? 12 : 4;
    const float widest = 1.06f, narrowest = bits == 4 ? 0.55f : bits == 6 ? 0.75f : 0.95f;
    for (int s = 0; s < steps; ++s) {
        const float size = peak / -lo * (widest + (narrowest - widest) * float(s) / float(steps - 1));
        for (const float step : {size, -size}) {
            const float inverse = 1 / step;
            float wq = 0, qq = 0;
            for (int i = 0; i < kTileIn; ++i) {
                const float v = std::clamp(std::nearbyintf(w[i] * inverse), lo, hi), m = importance ? importance[i] : 1.0f;
                wq += m * w[i] * v;
                qq += m * v * v;
            }
            // With the least-squares scale wq / qq, the error is sum(m w^2) - wq^2 / qq.
            const float gain = qq > 0 ? wq * wq / qq : 0;
            if (gain > best_gain) best_gain = gain, best_scale = qq > 0 ? wq / qq : 0, best_step = step;
        }
    }
    if (best_step == 0) best_step = peak / -lo;
    for (int i = 0; i < kTileIn; ++i) q[i] = int8_t(std::clamp(std::nearbyintf(w[i] / best_step), lo, hi));
    return best_scale;
}

void store_group(std::byte* tile, int o, int bits, const int8_t* q, float scale) {
    auto* bytes = reinterpret_cast<uint8_t*>(tile);
    if (bits == 8) {
        std::memcpy(bytes + o * kTileIn, q, kTileIn);
    } else {
        uint8_t* high = bytes + o * kTileIn / 2;
        uint8_t* low = bytes + kTileOut * kTileIn / 2 + o * kTileIn / 4;
        std::memset(high, 0, kTileIn / 2);
        if (bits == 6) std::memset(low, 0, kTileIn / 4);
        for (int i = 0; i < kTileIn; ++i) {
            int h = q[i];
            if (bits == 6) {
                const int l = ((h + 2) & 3) - 2;
                h = (h - l) / 4;
                low[i / 4] = uint8_t(low[i / 4] | (l & 3) << (2 * (i & 3)));
            }
            high[i / 2] = uint8_t(high[i / 2] | (h & 15) << (4 * (i & 1)));
        }
    }
    const __fp16 s = __fp16(scale);
    std::memcpy(bytes + size_t(kTileOut) * size_t(bits * 8) + size_t(o) * 2, &s, 2);
}

void load_group(const std::byte* tile, int o, int bits, float* w) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(tile);
    __fp16 s;
    std::memcpy(&s, bytes + size_t(kTileOut) * size_t(bits * 8) + size_t(o) * 2, 2);
    for (int i = 0; i < kTileIn; ++i) {
        int q;
        if (bits == 8) {
            q = int8_t(bytes[o * kTileIn + i]);
        } else {
            q = int8_t(uint8_t(bytes[o * kTileIn / 2 + i / 2] >> (4 * (i & 1)) << 4)) >> 4;
            if (bits == 6) {
                const uint8_t l = bytes[kTileOut * kTileIn / 2 + o * kTileIn / 4 + i / 4];
                q = q * 4 + (int8_t(uint8_t(l >> (2 * (i & 3)) << 6)) >> 6);
            }
        }
        w[i] = float(q) * float(s);
    }
}

}  // namespace lune::quant
