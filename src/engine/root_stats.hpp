// Copyright (c) 2026 Takehiro Yoshioka
// SPDX-License-Identifier: MIT

// Statistics of the root's shots after a search, shared by the verbose summary
// (diagnostics) and the search records (self-play). In a file of its own so a
// build with only one of them doesn't link the other.

#ifndef ROOT_STATS_HPP
#define ROOT_STATS_HPP

#include <atomic>
#include <vector>

namespace digitalcurling::client {

struct RootActionStats {
    int action = 0;          // index into the policy grid
    int visits = 0;          // all visits, including forced exploration
    int explore_visits = 0;  // the part of `visits` from forced root exploration
    float mean_value = 0.f;  // mean win probability of the searching team
    float prior = 0.f;       // the network's policy for this shot, before any root noise
};

// The root's visited shots, most-visited first (ties by action). Read once the
// search has stopped. `explore_visits` may be empty (counted as 0).
std::vector<RootActionStats> CollectRootStats(std::vector<std::atomic<int>> const& visits,
                                              std::vector<std::atomic<float>> const& sums,
                                              std::vector<float> const& prior,
                                              std::vector<int> const& explore_visits);

} // namespace digitalcurling::client

#endif // ROOT_STATS_HPP
