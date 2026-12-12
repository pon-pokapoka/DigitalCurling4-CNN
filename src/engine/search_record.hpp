// Copyright (c) 2026 Takehiro Yoshioka
// SPDX-License-Identifier: MIT

// Records of the root search, as training targets for the network: one JSON
// line per searched shot, with the visit counts and mean values of the root's
// shots (see issue #27). The server records the shots and states but not the
// search, which only the client knows.

#ifndef SEARCH_RECORD_HPP
#define SEARCH_RECORD_HPP

#include <atomic>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "digitalcurling/digitalcurling.hpp"
#include "model_identity.hpp"
#include "worker_thread.hpp"

namespace digitalcurling::client {

// Bumped when a field changes meaning or is removed, so readers can tell.
constexpr int kSearchRecordVersion = 1;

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

struct SearchRecord {
    std::string match_id;
    std::string build_id;
    Team team = Team::k0;            // the searching team: every value is its win probability
    ModelIdentity model;
    GameState state;                 // the position searched
    float root_value = 0.f;          // the network's value of the position
    float search_value = 0.f;        // visit-weighted mean value of the root's shots
    std::vector<RootActionStats> actions;
    int chosen_action = -1;
    int best_action = -1;            // the search's own choice; differs when temperature sampled another
    moves::Shot shot;                // the shot sent for chosen_action
    int evaluations = 0;             // positions evaluated by the network
    long long time_ms = 0;           // search time
    float dirichlet_epsilon = 0.f;   // root noise of this search (EngineOptions); 0: none
    float dirichlet_alpha = 0.f;
    float temperature = 0.f;         // move sampling (EngineOptions); 0: none
    int temperature_shots = 0;
    float temperature_max_drop = 0.f;
};

// The record as one JSON object. Per-shot statistics are parallel arrays
// (actions.action[i], actions.visits[i], ...), which load straight into numpy.
nlohmann::json ToJson(SearchRecord const& record);

// "<match id>-team<0|1>.jsonl", with characters other than letters, digits,
// '.', '-' and '_' in the match ID replaced by '_'.
std::string RecordFileName(std::string const& match_id, Team team);

// Appends records to a JSON Lines file on its own thread, so writing never
// delays posting the shot.
class SearchRecorder {
public:
    // Creates `dir` if needed; throws if it can't, so a bad path stops the
    // client at start-up rather than losing a match's records.
    explicit SearchRecorder(std::filesystem::path dir);

    // Opens <dir>/RecordFileName(match_id, team) for appending; throws if it
    // can't. Waits for records already queued.
    void Open(std::string const& match_id, Team team);

    // Queues a record and returns at once. A write error is reported on stderr
    // (once); the game goes on.
    void Write(SearchRecord record);

    // Waits until every queued record is written.
    void Flush();

    std::filesystem::path const& File() const { return file_; }

private:
    std::filesystem::path dir_;
    std::filesystem::path file_;
    std::ofstream out_;              // used on worker_ only
    bool error_reported_ = false;    // likewise
    WorkerThread worker_;            // last: joined before the stream closes
};

} // namespace digitalcurling::client

#endif // SEARCH_RECORD_HPP
