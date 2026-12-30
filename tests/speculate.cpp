#include <algorithm>
#include <cmath>
#include <random>

#include "sample/speculate.h"
#include "test.h"

using namespace lune;

// Draws many tokens through drafting and acceptance and compares their frequencies with the target distribution.
TEST(accept_draft_keeps_the_target_distribution) {
    constexpr int kTokens = 9, kDraws = 400000;
    std::mt19937_64 rng(4);
    std::uniform_real_distribution<double> uniform(0, 1);
    for (int round = 0; round < 6; ++round) {
        std::vector<double> p(kTokens), q(kTokens);
        for (int i = 0; i < kTokens; ++i) {
            p[size_t(i)] = i % 4 == round % 4 ? 0 : std::pow(uniform(rng), 3);  // tokens that only one side proposes
            q[size_t(i)] = i % 5 == round % 5 ? 0 : std::pow(uniform(rng), 3);
        }
        for (auto* d : {&p, &q}) {
            double sum = 0;
            for (const double v : *d) sum += v;
            for (double& v : *d) v /= sum;
        }
        const int siblings = 1 + round % 4;
        std::vector<int> seen(kTokens);
        for (int n = 0; n < kDraws; ++n) {
            std::vector<double> left(q);
            std::vector<int32_t> drafted;
            for (int s = 0; s < siblings; ++s) {
                double sum = 0;
                for (const double v : left) sum += v;
                double u = uniform(rng) * sum;
                int pick = -1;
                for (int i = 0; i < kTokens && pick < 0; ++i)
                    if (left[size_t(i)] > 0 && (u -= left[size_t(i)]) < 0) pick = i;
                if (pick < 0) break;
                left[size_t(pick)] = 0;
                drafted.push_back(pick);
            }
            Distribution target;
            std::vector<std::pair<int32_t, double>> proposal;
            for (int i = 0; i < kTokens; ++i) {
                if (p[size_t(i)] > 0) target.push_back({i, 0, float(p[size_t(i)])});
                if (q[size_t(i)] > 0) proposal.push_back({i, q[size_t(i)]});
            }
            const int taken = accept_draft(target, proposal, drafted, rng);
            ++seen[size_t(taken >= 0 ? drafted[size_t(taken)] : sample(target, uniform(rng)))];
        }
        double chi = 0;
        for (int i = 0; i < kTokens; ++i) {
            const double expected = p[size_t(i)] * kDraws;
            if (expected == 0) CHECK(seen[size_t(i)] == 0);
            else chi += std::pow(seen[size_t(i)] - expected, 2) / expected;
        }
        CHECK(chi < 30);  // at most 8 degrees of freedom: p < 0.0003
    }
}
