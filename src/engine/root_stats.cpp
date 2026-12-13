// Copyright (c) 2026 Takehiro Yoshioka
// SPDX-License-Identifier: MIT

#include "root_stats.hpp"

#include <algorithm>

namespace digitalcurling::client {

std::vector<RootActionStats> CollectRootStats(std::vector<std::atomic<int>> const& visits,
                                              std::vector<std::atomic<float>> const& sums,
                                              std::vector<float> const& prior,
                                              std::vector<int> const& explore_visits)
{
    std::vector<RootActionStats> stats;
    for (int a = 0; a < static_cast<int>(visits.size()); ++a) {
        int const n = visits[a].load(std::memory_order_relaxed);
        if (n <= 0) continue;
        RootActionStats s;
        s.action = a;
        s.visits = n;
        s.explore_visits = a < static_cast<int>(explore_visits.size()) ? explore_visits[a] : 0;
        s.mean_value = a < static_cast<int>(sums.size()) ? sums[a].load(std::memory_order_relaxed) / n : 0.f;
        s.prior = a < static_cast<int>(prior.size()) ? prior[a] : 0.f;
        stats.push_back(s);
    }
    std::sort(stats.begin(), stats.end(), [](RootActionStats const& x, RootActionStats const& y) {
        return x.visits != y.visits ? x.visits > y.visits : x.action < y.action;
    });
    return stats;
}

} // namespace digitalcurling::client
