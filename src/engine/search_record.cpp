// Copyright (c) 2026 Takehiro Yoshioka
// SPDX-License-Identifier: MIT

#include "search_record.hpp"

#include <algorithm>
#include <cctype>
#include <iostream>
#include <stdexcept>
#include <system_error>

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

nlohmann::json ToJson(SearchRecord const& r)
{
    nlohmann::json action = nlohmann::json::array();
    nlohmann::json visits = nlohmann::json::array();
    nlohmann::json explore_visits = nlohmann::json::array();
    nlohmann::json mean_value = nlohmann::json::array();
    nlohmann::json prior = nlohmann::json::array();
    for (auto const& s : r.actions) {
        action.push_back(s.action);
        visits.push_back(s.visits);
        explore_visits.push_back(s.explore_visits);
        mean_value.push_back(s.mean_value);
        prior.push_back(s.prior);
    }

    return {
        {"version", kSearchRecordVersion},
        {"match_id", r.match_id},
        {"build_id", r.build_id},
        {"team", static_cast<int>(r.team)},
        {"model", {{"file", r.model.model_file}, {"sha256", r.model.model_hash}}},
        {"win_table", {{"file", r.model.table_file}, {"sha256", r.model.table_hash}}},
        {"state", r.state},
        {"root_value", r.root_value},
        {"search_value", r.search_value},
        {"actions", {
            {"action", action},
            {"visits", visits},
            {"explore_visits", explore_visits},
            {"mean_value", mean_value},
            {"prior", prior},
        }},
        {"chosen_action", r.chosen_action},
        {"best_action", r.best_action},
        {"shot", r.shot},
        {"evaluations", r.evaluations},
        {"time_ms", r.time_ms},
        {"dirichlet", {{"epsilon", r.dirichlet_epsilon}, {"alpha", r.dirichlet_alpha}}},
        {"temperature", {{"value", r.temperature}, {"shots", r.temperature_shots},
                         {"max_drop", r.temperature_max_drop}}},
    };
}

std::string RecordFileName(std::string const& match_id, Team team)
{
    std::string name = match_id.empty() ? "unknown-match" : match_id;
    for (char& c : name) {
        unsigned char const u = static_cast<unsigned char>(c);
        if (!(std::isalnum(u) || c == '.' || c == '-' || c == '_')) c = '_';
    }
    // A name of only dots would be "." or "..".
    if (name.find_first_not_of('.') == std::string::npos) name = "unknown-match";
    return name + "-team" + std::to_string(static_cast<int>(team)) + ".jsonl";
}

SearchRecorder::SearchRecorder(std::filesystem::path dir) : dir_(std::move(dir))
{
    std::error_code ec;
    std::filesystem::create_directories(dir_, ec);
    if (ec || !std::filesystem::is_directory(dir_)) {
        throw std::runtime_error("cannot create the record directory " + dir_.string()
                                 + (ec ? ": " + ec.message() : ""));
    }
}

void SearchRecorder::Open(std::string const& match_id, Team team)
{
    auto const file = dir_ / RecordFileName(match_id, team);
    worker_.Submit([this, file] {
        if (out_.is_open()) out_.close();
        out_.clear();
        out_.open(file, std::ios::out | std::ios::app);
        if (!out_) throw std::runtime_error("cannot open the record file " + file.string());
        error_reported_ = false;
    }).get();
    file_ = file;
}

void SearchRecorder::Write(SearchRecord record)
{
    // The future is dropped on purpose: a packaged_task's future doesn't wait
    // when destroyed, and errors are reported on the worker.
    worker_.Submit([this, record = std::move(record)] {
        if (!out_.is_open()) return;
        try {
            out_ << ToJson(record).dump() << '\n';
            out_.flush();
        } catch (std::exception const& e) {
            // dump() throws on invalid UTF-8; the stream sets badbit instead.
            if (!error_reported_) std::cerr << "[Error] search record not written: " << e.what() << std::endl;
            error_reported_ = true;
            return;
        }
        if (!out_ && !error_reported_) {
            std::cerr << "[Error] cannot write the search record to " << file_.string() << std::endl;
            error_reported_ = true;
        }
    });
}

void SearchRecorder::Flush()
{
    worker_.Submit([] {}).get();
}

} // namespace digitalcurling::client
