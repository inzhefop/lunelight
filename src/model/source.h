#pragma once
#include <string>
#include <vector>

#include "model/layout.h"
#include "model/safetensors.h"
#include "model/weights.h"

namespace lune {

// The published bf16 weights of target and drafter under Lunelight's own tensor names.
class Source {
public:
    struct Matrix {
        std::string name;
        int out, in;
        std::vector<int> out_order, in_order;  // published dim of each stored dim, empty: the same
        const std::byte* data;
    };
    struct Vector {
        std::string name;
        std::vector<float> values;
    };

    Source(const std::string& drafter, const Layout& layout);
    const std::vector<Matrix>& matrices() const { return matrices_; }
    const std::vector<Vector>& vectors() const { return vectors_; }
    const Matrix& matrix(const std::string& name) const;
    // One stored output row of a matrix.
    static void read_row(const Matrix& m, int out, float* row);

private:
    void add_layer(const std::string& to, const Safetensors& from, const std::string& prefix, int layer, bool global, bool draft);
    void add_matrix(const std::string& name, const Safetensors& from, const std::string& tensor, std::vector<int> outputs = {}, std::vector<int> inputs = {});
    void add_vector(const std::string& name, const Safetensors& from, const std::string& tensor, const std::vector<int>& order = {});

    Safetensors target_, drafter_;
    Layout layout_;
    std::vector<Matrix> matrices_;
    std::vector<Vector> vectors_;
};

}  // namespace lune
