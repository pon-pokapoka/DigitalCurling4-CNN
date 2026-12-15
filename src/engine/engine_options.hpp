// Copyright (c) 2026 Takehiro Yoshioka
// SPDX-License-Identifier: MIT

// Run-time switches for the engine's diagnostics and self-play features, set from
// the command line or the environment in main.cpp. All are off by default, as
// tournaments run it, and a build without the feature (build_features.hpp) never
// sets or reads its fields.

#ifndef ENGINE_OPTIONS_HPP
#define ENGINE_OPTIONS_HPP

#include <filesystem>
#include <string>

namespace digitalcurling::client {

struct EngineOptions {
    // Diagnostics builds only.
    // After each search, print the most-visited root shots with their visits,
    // mean values and priors.
    bool verbose = false;

    // Print the search loop's timings every iteration. Verbose: one block of
    // lines per batch, so for profiling runs only.
    bool perf_log = false;

    // Self-play builds only, like the exploration options below.
    // Write one record per searched shot here (search_record.hpp); empty: none.
    std::filesystem::path record_dir;

    // Dirichlet noise mixed into the root prior of every search
    // (search_policy::MixDirichletNoise). epsilon 0 is off. The default alpha is
    // about 10 / legal shots (~630), the rule of thumb behind AlphaZero's values
    // (Go 0.03, shogi 0.15, chess 0.3).
    float dirichlet_epsilon = 0.f;
    float dirichlet_alpha = 0.016f;

    // On the first `temperature_shots` shots of each end, the
    // move is sampled from the search (search_policy::SampleFinalMove) among
    // moves at most `temperature_max_drop` win probability below the best.
    // temperature 0 is off.
    float temperature = 0.f;
    int temperature_shots = 4;
    float temperature_max_drop = 0.03f;

    // The first `opening_shots` shots of each end, explored wide. The opening
    // candidates are the legal shots, or only the draw-speed ones while the
    // sheet is empty (search_policy::DrawSpeedActions: faster shots just throw
    // through). `opening_explore_rate` replaces config::root_explore_rate on
    // those shots and forces its root visits onto the candidates, so they get
    // tested. With `opening_min_visits` positive the shot played is drawn
    // uniformly among candidates with at least that many visits and at most
    // `opening_max_drop` below the best (search_policy::SampleWideMove), in
    // place of temperature sampling. 0 is off for each.
    int opening_shots = 0;
    float opening_explore_rate = 0.f;
    int opening_min_visits = 0;
    float opening_max_drop = 0.03f;

    // Copied into each record, so records can be joined with the server's.
    std::string match_id;
    std::string build_id;
};

} // namespace digitalcurling::client

#endif // ENGINE_OPTIONS_HPP
