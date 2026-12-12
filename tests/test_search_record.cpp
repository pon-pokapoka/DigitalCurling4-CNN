// Copyright (c) 2026 Takehiro Yoshioka
// SPDX-License-Identifier: MIT

#include <atomic>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "engine/search_record.hpp"

namespace {

using namespace digitalcurling;
using namespace digitalcurling::client;

std::vector<std::atomic<int>> Visits(std::vector<int> const& v)
{
    std::vector<std::atomic<int>> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i].store(v[i]);
    return out;
}

std::vector<std::atomic<float>> Sums(std::vector<float> const& v)
{
    std::vector<std::atomic<float>> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i].store(v[i]);
    return out;
}

// A fresh empty directory under the system temp directory.
std::filesystem::path TempDir(std::string const& name)
{
    auto dir = std::filesystem::temp_directory_path() / ("dc_search_record_" + name);
    std::filesystem::remove_all(dir);
    return dir;
}

std::vector<nlohmann::json> ReadLines(std::filesystem::path const& file)
{
    std::ifstream in(file);
    std::vector<nlohmann::json> lines;
    for (std::string line; std::getline(in, line);) lines.push_back(nlohmann::json::parse(line));
    return lines;
}

SearchRecord SampleRecord()
{
    SearchRecord r;
    r.match_id = "m1";
    r.build_id = "v1-2-gabc";
    r.team = Team::k1;
    r.model = {"gen0-588f425c.pt", "588f", "win_table-648e2603.csv", "648e"};
    GameSetting setting;
    setting.max_end = 8;
    r.state = GameState(setting);
    r.root_value = 0.25f;
    r.search_value = 0.5f;
    r.actions = {{7, 30, 2, 0.5f, 0.125f}, {3, 10, 1, 0.25f, 0.5f}};
    r.chosen_action = 7;
    r.best_action = 3;
    r.temperature = 1.f;
    r.temperature_shots = 4;
    r.temperature_max_drop = 0.03f;
    r.shot = moves::Shot(2.4f, 1.f, 1.5f);
    r.evaluations = 40;
    r.time_ms = 1234;
    r.dirichlet_epsilon = 0.25f;
    r.dirichlet_alpha = 0.5f;
    return r;
}

// --- CollectRootStats --------------------------------------------------------

TEST(CollectRootStats, KeepsVisitedActionsMostVisitedFirst) {
    auto visits = Visits({0, 5, 0, 9, 5});
    auto sums = Sums({0.f, 2.5f, 0.f, 4.5f, 1.f});
    std::vector<float> prior{0.1f, 0.2f, 0.3f, 0.25f, 0.15f};
    std::vector<int> explore{0, 1, 0, 0, 5};

    auto stats = CollectRootStats(visits, sums, prior, explore);

    ASSERT_EQ(stats.size(), 3u);
    EXPECT_EQ(stats[0].action, 3);
    EXPECT_EQ(stats[0].visits, 9);
    EXPECT_FLOAT_EQ(stats[0].mean_value, 0.5f);
    EXPECT_FLOAT_EQ(stats[0].prior, 0.25f);
    // Equal visits: lower action first.
    EXPECT_EQ(stats[1].action, 1);
    EXPECT_EQ(stats[1].explore_visits, 1);
    EXPECT_EQ(stats[2].action, 4);
    EXPECT_EQ(stats[2].explore_visits, 5);
    EXPECT_FLOAT_EQ(stats[2].mean_value, 0.2f);
}

TEST(CollectRootStats, MissingExploreCountsAreZero) {
    auto visits = Visits({2});
    auto sums = Sums({1.f});
    auto stats = CollectRootStats(visits, sums, {1.f}, {});
    ASSERT_EQ(stats.size(), 1u);
    EXPECT_EQ(stats[0].explore_visits, 0);
}

// --- ToJson -------------------------------------------------------------------

TEST(SearchRecordJson, HasTheFieldsTrainingReads) {
    auto j = ToJson(SampleRecord());

    EXPECT_EQ(j["version"], kSearchRecordVersion);
    EXPECT_EQ(j["match_id"], "m1");
    EXPECT_EQ(j["build_id"], "v1-2-gabc");
    EXPECT_EQ(j["team"], 1);
    EXPECT_EQ(j["model"]["file"], "gen0-588f425c.pt");
    EXPECT_EQ(j["win_table"]["sha256"], "648e");
    EXPECT_EQ(j["state"]["end"], 0);
    EXPECT_EQ(j["state"]["shot"], 0);
    EXPECT_FLOAT_EQ(j["root_value"].get<float>(), 0.25f);
    EXPECT_FLOAT_EQ(j["search_value"].get<float>(), 0.5f);
    EXPECT_EQ(j["actions"]["action"], nlohmann::json({7, 3}));
    EXPECT_EQ(j["actions"]["visits"], nlohmann::json({30, 10}));
    EXPECT_EQ(j["actions"]["explore_visits"], nlohmann::json({2, 1}));
    EXPECT_EQ(j["actions"]["mean_value"], nlohmann::json({0.5, 0.25}));
    EXPECT_EQ(j["actions"]["prior"], nlohmann::json({0.125, 0.5}));
    EXPECT_EQ(j["chosen_action"], 7);
    EXPECT_EQ(j["best_action"], 3);
    EXPECT_FLOAT_EQ(j["temperature"]["value"].get<float>(), 1.f);
    EXPECT_EQ(j["temperature"]["shots"], 4);
    EXPECT_FLOAT_EQ(j["temperature"]["max_drop"].get<float>(), 0.03f);
    EXPECT_FLOAT_EQ(j["shot"]["translational_velocity"].get<float>(), 2.4f);
    EXPECT_EQ(j["evaluations"], 40);
    EXPECT_EQ(j["time_ms"], 1234);
    EXPECT_FLOAT_EQ(j["dirichlet"]["epsilon"].get<float>(), 0.25f);
    EXPECT_FLOAT_EQ(j["dirichlet"]["alpha"].get<float>(), 0.5f);
}

// --- RecordFileName -----------------------------------------------------------

TEST(RecordFileName, KeepsSafeCharacters) {
    EXPECT_EQ(RecordFileName("0190a1b2-c3d4_e5.f6", Team::k0), "0190a1b2-c3d4_e5.f6-team0.jsonl");
}

TEST(RecordFileName, ReplacesPathCharacters) {
    EXPECT_EQ(RecordFileName("../a/b c", Team::k1), ".._a_b_c-team1.jsonl");
}

TEST(RecordFileName, EmptyOrDotsBecomeUnknown) {
    EXPECT_EQ(RecordFileName("", Team::k0), "unknown-match-team0.jsonl");
    EXPECT_EQ(RecordFileName("..", Team::k0), "unknown-match-team0.jsonl");
}

// --- SearchRecorder -------------------------------------------------------------

TEST(SearchRecorder, CreatesTheDirectoryAndAppendsOneLinePerRecord) {
    auto const dir = TempDir("append") / "nested";
    {
        SearchRecorder recorder(dir);
        EXPECT_TRUE(std::filesystem::is_directory(dir));
        recorder.Open("m1", Team::k1);
        EXPECT_EQ(recorder.File(), dir / "m1-team1.jsonl");
        recorder.Write(SampleRecord());
        auto second = SampleRecord();
        second.chosen_action = 3;
        recorder.Write(second);
        recorder.Flush();

        auto lines = ReadLines(recorder.File());
        ASSERT_EQ(lines.size(), 2u);
        EXPECT_EQ(lines[0]["chosen_action"], 7);
        EXPECT_EQ(lines[1]["chosen_action"], 3);
    }
    {
        // A restarted client appends to the same match's file.
        SearchRecorder recorder(dir);
        recorder.Open("m1", Team::k1);
        recorder.Write(SampleRecord());
    } // the destructor writes what is queued
    EXPECT_EQ(ReadLines(dir / "m1-team1.jsonl").size(), 3u);
    std::filesystem::remove_all(dir.parent_path());
}

TEST(SearchRecorder, ThrowsWhenTheDirectoryCantBeCreated) {
    auto const base = TempDir("blocked");
    std::filesystem::create_directories(base);
    auto const file = base / "file";
    std::ofstream(file) << "x";
    EXPECT_THROW(SearchRecorder(file / "sub"), std::runtime_error);
    std::filesystem::remove_all(base);
}

TEST(SearchRecorder, WriteBeforeOpenIsIgnored) {
    auto const dir = TempDir("unopened");
    {
        SearchRecorder recorder(dir);
        recorder.Write(SampleRecord());
        recorder.Flush();
    }
    EXPECT_TRUE(std::filesystem::is_empty(dir));
    std::filesystem::remove_all(dir);
}

} // namespace
