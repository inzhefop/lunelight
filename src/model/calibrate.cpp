#include "model/calibrate.h"

#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "model/quant.h"

namespace lune::calibrate {

using quant::kTileIn, quant::kTileOut;

void Hessian::add(const float* x, int rows) {
    cblas_ssyrk(CblasColMajor, CblasLower, CblasNoTrans, n_, rows, 1, x, n_, 1, h_.data(), n_);
}

void Hessian::factor(float damping) {
    const size_t n = size_t(n_);
    double mean = 0;
    for (size_t i = 0; i < n; ++i) mean += h_[i * n + i];
    mean /= double(n);
    // The upper triangle is unused, so it keeps a copy for another attempt.
    std::vector<float> diagonal(n);
    const auto mirror = [&](bool save) {
        dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
            for (size_t r = c + 1; r < n; ++r) (save ? h_[r * n + c] : h_[c * n + r]) = save ? h_[c * n + r] : h_[r * n + c];
        });
    };
    for (size_t i = 0; i < n; ++i) diagonal[i] = h_[i * n + i];
    mirror(true);
    // Some inputs are thousands of times larger than others. In 32 bits, those need damping relative to their own size.
    for (float relative = 1e-4f; relative < 1; relative *= 4) {
        for (size_t i = 0; i < n; ++i) h_[i * n + i] = diagonal[i] * (1 + relative) + float(damping * mean);
        __LAPACK_int size = n_, info = 0;
        spotrf_("L", &size, h_.data(), &size, &info);
        if (info == 0) return;
        std::fprintf(stderr, "more damping needed (%g)\n", relative * 4);
        mirror(false);
    }
    std::fprintf(stderr, "Cholesky factorization failed\n"), std::abort();
}

// Rounds one group to target t. l: lower Cholesky block, row-major. Returns the scale, fills q.
static float round_group(const float* t, const float (*l)[kTileIn], const float* importance, int bits, int8_t* q) {
    const float lo = float(quant::min_q(bits)), hi = float(quant::max_q(bits));
    int8_t trial[kTileIn];
    float start = quant::fit_group(t, importance, bits, trial);
    if (start == 0) {
        std::memset(q, 0, kTileIn);
        return 0;
    }
    float z[kTileIn] = {};  // L^T t
    for (int i = 0; i < kTileIn; ++i)
        for (int j = 0; j <= i; ++j) z[j] += l[i][j] * t[i];
    float best = -1, best_scale = 0;
    const auto attempt = [&](float s) {
        float r[kTileIn] = {};  // sum over fixed i > j of L_ij e_i
        float v[kTileIn];
        const float inverse = 1 / s;
        for (int j = kTileIn - 1; j >= 0; --j) {
            v[j] = std::clamp(std::nearbyintf((t[j] - r[j] / l[j][j]) * inverse), lo, hi);
            const float e = v[j] * s - t[j];
            for (int k = 0; k < j; ++k) r[k] += l[j][k] * e;
        }
        float y[kTileIn] = {};  // L^T q, for the least-squares scale
        for (int i = 0; i < kTileIn; ++i)
            for (int j = 0; j <= i; ++j) y[j] += l[i][j] * v[i];
        float yz = 0, yy = 0;
        for (int j = 0; j < kTileIn; ++j) yz += y[j] * z[j], yy += y[j] * y[j];
        const float gain = yy > 0 ? yz * yz / yy : 0;
        if (gain > best) {
            best = gain;
            best_scale = yy > 0 ? yz / yy : 0;
            for (int j = 0; j < kTileIn; ++j) q[j] = int8_t(v[j]);
        }
    };
    if (bits == 4)
        for (const float f : {0.84f, 0.92f, 1.0f, 1.08f, 1.16f}) attempt(start * f), attempt(-start * f);
    else
        for (const float f : {0.95f, 1.0f, 1.05f}) attempt(start * f);
    attempt(best_scale);
    return best_scale;
}

void Hessian::solve(std::vector<float>& w, int out, int fine, std::byte* tiles) const {
    const size_t n = size_t(n_), m = size_t(out), groups = n / kTileIn, panel = quant::group_offset(groups, groups, fine);
    std::vector<float> error(m * n), shift(m * kTileIn), coupling(n * kTileIn);  // error = quantized - w
    const int cores = int(std::thread::hardware_concurrency());
    for (size_t b = n - kTileIn;; b -= kTileIn) {
        const int bits = quant::group_bits(b / kTileIn, groups, fine);
        const float* lb = &h_[b * n + b];
        alignas(64) float l[kTileIn][kTileIn] = {};
        float importance[kTileIn];
        for (int i = 0; i < kTileIn; ++i) {
            for (int j = 0; j <= i; ++j) l[i][j] = lb[size_t(j) * n + size_t(i)];
            importance[i] = l[i][i] * l[i][i];
        }
        const size_t later = n - b - kTileIn;
        if (later) {  // how errors of later columns move the best target of this block: L_later,b L_b,b^-1
            for (size_t j = 0; j < size_t(kTileIn); ++j) std::memcpy(&coupling[j * later], lb + j * n + kTileIn, later * 4);
            cblas_strsm(CblasColMajor, CblasRight, CblasLower, CblasNoTrans, CblasNonUnit, int(later), kTileIn, 1, lb, n_, coupling.data(), int(later));
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, out, kTileIn, int(later), 1, &error[b + kTileIn], n_, coupling.data(), int(later), 0, shift.data(), kTileIn);
        }
        std::atomic<int> next = 0;
        std::vector<std::thread> threads;
        for (int c = 0; c < cores; ++c) threads.emplace_back([&] {
            for (int p; (p = next++) < out / kTileOut;)
                for (int o = 0; o < kTileOut; ++o) {
                    const size_t row = size_t(p) * kTileOut + size_t(o);
                    float* wr = &w[row * n + b];
                    float t[kTileIn], back[kTileIn];
                    int8_t q[kTileIn];
                    for (int i = 0; i < kTileIn; ++i) t[i] = wr[i] - (later ? shift[row * kTileIn + size_t(i)] : 0);
                    const float scale = round_group(t, l, importance, bits, q);
                    std::byte* to = tiles + size_t(p) * panel + quant::group_offset(b / kTileIn, groups, fine);
                    quant::store_group(to, o, bits, q, scale);
                    quant::load_group(to, o, bits, back);
                    for (int i = 0; i < kTileIn; ++i) error[row * n + b + size_t(i)] = back[i] - wr[i], wr[i] = back[i];
                }
        });
        for (auto& t : threads) t.join();
        if (b == 0) break;
    }
}

}  // namespace lune::calibrate
