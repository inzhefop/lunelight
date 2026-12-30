#pragma once
#include <vector>

// Calibrated rounding. Finds quantized weights Q for W that keep W x for real inputs x, not W itself.
// With H = sum x x^T = L L^T, the output error of one row e = q - w is |L^T e|^2. Columns are rounded from last to first, each
// one correcting for the rounding of those after it (GPTQ, written with a single Cholesky factorization).
namespace lune::calibrate {

class Hessian {
public:
    explicit Hessian(int n) : n_(n), h_(size_t(n) * size_t(n)) {}
    void add(const float* x, int rows);     // rows of n inputs
    void factor(float damping);             // afterwards only solve() may be used
    // w: [out][n], overwritten by the quantized weights. tiles: quantized matrix in the format of quant.h.
    // The last `fine` groups of 64 columns get 6 bits, the others 4. They are rounded first, so the others absorb their error.
    void solve(std::vector<float>& w, int out, int fine, std::byte* tiles) const;
    int size() const { return n_; }

private:
    int n_;
    std::vector<float> h_;  // column-major, lower triangle
};

}  // namespace lune::calibrate
