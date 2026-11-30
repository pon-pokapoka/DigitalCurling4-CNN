// Copyright (c) 2026 Takehiro Yoshioka
// SPDX-License-Identifier: MIT

// Run-time switches for the engine's diagnostics, set from the command line or
// the environment in main.cpp. All are off by default, as tournaments run it.

#ifndef ENGINE_OPTIONS_HPP
#define ENGINE_OPTIONS_HPP

#include <filesystem>
#include <string>

namespace digitalcurling::client {

struct EngineOptions {
    // After each search, print the most-visited root shots with their visits,
    // mean values and priors.
    bool verbose = false;

    // Print the search loop's timings every iteration. Verbose: one block of
    // lines per batch, so for profiling runs only.
    bool perf_log = false;

    // Write one record per searched shot here (search_record.hpp); empty: none.
    std::filesystem::path record_dir;

    // Copied into each record, so records can be joined with the server's.
    std::string match_id;
    std::string build_id;
};

} // namespace digitalcurling::client

#endif // ENGINE_OPTIONS_HPP
