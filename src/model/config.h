#pragma once
#include <cstdint>

// LuneLight v1.1 31B and its MTP drafter. The engine supports exactly these shapes.
namespace lune::cfg {

inline constexpr int kLayers = 60;
inline constexpr int kHidden = 5376;
inline constexpr int kFfn = 21504;
inline constexpr int kVocab = 262144;
inline constexpr int kHeads = 32;
inline constexpr int kWindow = 1024;  // a sliding layer sees the current token and the 1023 before it
inline constexpr float kLogitCap = 30.0f;
inline constexpr float kNormEps = 1e-6f;

struct Attention {
    int kv_heads;
    int head_dim;
    int rotary_dims;  // how many of head_dim are rotated
    float rope_theta;
    int window;  // 0: unlimited
};
inline constexpr Attention kSliding{16, 256, 256, 1e4f, kWindow};
inline constexpr Attention kGlobal{4, 512, 128, 1e6f, 0};

constexpr bool is_global(int layer) { return layer % 6 == 5; }
constexpr const Attention& attention(int layer) { return is_global(layer) ? kGlobal : kSliding; }

inline constexpr int kDraftLayers = 4;
inline constexpr int kDraftHidden = 1024;
inline constexpr int kDraftFfn = 8192;
constexpr bool is_draft_global(int layer) { return layer == 3; }

// Hugging Face's drafter mask is inclusive (distance <= 1024) and measured from the newest key, so a drafter query at
// position p sees keys p - 1025 ... p - 1. The target's window at the same position would start at p - 1023.
inline constexpr Attention kDraftSliding{16, 256, 256, 1e4f, kWindow + 2};

// The drafter reads the KV of the target's last layer of each kind.
inline constexpr int kSharedSliding = 58;
inline constexpr int kSharedGlobal = 59;
inline constexpr int kKvFactors = 4096;  // floats per layer: KV heads x head_dim, global layers use half

}  // namespace lune::cfg
