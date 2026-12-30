#include "sample/speculate.h"

#include <algorithm>

namespace lune {

int accept_draft(Distribution& p, std::vector<std::pair<int32_t, double>>& q, std::span<const int32_t> drafted, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> uniform(0, 1);
    const auto proposal = [&](int32_t id) { return std::lower_bound(q.begin(), q.end(), std::pair<int32_t, double>{id, -1.0}); };
    const auto proposed = [&](int32_t id) {
        const auto at = proposal(id);
        return at != q.end() && at->first == id ? at->second : 0.0;
    };
    for (size_t i = 0; i < drafted.size(); ++i) {
        const int32_t token = drafted[i];
        const auto found = std::find_if(p.begin(), p.end(), [&](const Candidate& c) { return c.id == token; });
        if (uniform(rng) * proposed(token) < (found == p.end() ? 0.0 : double(found->p))) return int(i);
        // Rejected: p loses what q covered, and the next draft came from q without this token.
        double total = 0;
        for (auto& c : p) total += c.p = float(std::max(0.0, c.p - proposed(c.id)));
        if (total <= 0) return int(i);  // p equals q up to rounding, so a rejection was only rounding too
        for (auto& c : p) c.p = float(c.p / total);
        if (const auto at = proposal(token); at != q.end() && at->first == token) at->second = 0;
        double left = 0;
        for (const auto& [id, v] : q) left += v;
        if (left > 0)
            for (auto& [id, v] : q) v /= left;
    }
    return -1;
}

}  // namespace lune
