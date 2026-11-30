// Copyright (c) 2026 Takehiro Yoshioka
// SPDX-License-Identifier: MIT

// Unit tests for src/engine/backup.hpp: what the old tree-snapshot and
// win-rate debug prints of the search showed, checked instead of printed.

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "engine/backup.hpp"

namespace {

namespace dc = digitalcurling;
using namespace digitalcurling::client::search_backup;

constexpr int kActions = config::policy_weight * config::policy_width * config::policy_rotation;
constexpr int kStonesPerTeam = 8;

// root (team 0 to throw) -a=5-> child (team 1) -a=7-> grandchild (team 0).
struct Path {
    UctNode root;
    UctNode* child = nullptr;
    UctNode* grandchild = nullptr;

    Path() {
        dc::GameSetting setting;
        dc::GameState state(setting);
        state.hammer = dc::Team::k1;  // the team without the hammer throws first
        root.SetGameState(state);
        root.CreateChild({5, 0});
        child = root.GetChild({5, 0});
        state.shot = 1;
        child->SetGameState(state);
        child->CreateChild({7, 0});
        grandchild = child->GetChild({7, 0});
        state.shot = 2;
        grandchild->SetGameState(state);
    }
};

std::vector<float> UniformPolicy() { return std::vector<float>(kActions, 1.f / kActions); }

// --- Virtual loss -----------------------------------------------------------

TEST(AddVirtualVisits, ReachesEverySlotOnThePath) {
    Path p;
    AddVirtualVisits(p.grandchild, {9, 0}, 1, dc::Team::k0);

    EXPECT_EQ(p.grandchild->ChildVisits()[9].load(), 1);
    EXPECT_EQ(p.child->ChildVisits()[7].load(), 1);
    EXPECT_EQ(p.root.ChildVisits()[5].load(), 1);
    EXPECT_EQ(p.root.GetVisitCount(), 1);
    EXPECT_EQ(p.root.GetChildVisitCount().sum().item<int64_t>(), 1);
}

TEST(AddVirtualVisits, TakingThemBackLeavesNoTrace) {
    Path p;
    AddVirtualVisits(p.grandchild, {9, 0}, 1, dc::Team::k0);
    AddVirtualVisits(p.grandchild, {9, 0}, -1, dc::Team::k0);

    for (UctNode* node : {&p.root, p.child, p.grandchild}) {
        EXPECT_EQ(node->GetVisitCount(), 0);
        EXPECT_EQ(node->GetChildVisitCount().sum().item<int64_t>(), 0);
        EXPECT_NEAR(node->GetChildSumValue().abs().sum().item<float>(), 0.f, 1e-6f);
        // Virtual visits never touch the extremes.
        EXPECT_FLOAT_EQ(node->GetChildMaxValue().max().item<float>(), 0.f);
        EXPECT_FLOAT_EQ(node->GetChildMinValue().min().item<float>(), 1.f);
    }
}

TEST(AddVirtualVisits, MakesThePathLookWorseForEachChooser) {
    Path p;
    AddVirtualVisits(p.grandchild, {9, 0}, 1, dc::Team::k0);
    // Team 0 chooses at the root and the grandchild: a virtual loss is 0 for it.
    EXPECT_FLOAT_EQ(p.root.ChildSums()[5].load(), 0.f);
    EXPECT_FLOAT_EQ(p.grandchild->ChildSums()[9].load(), 0.f);
    // Team 1 chooses at the child: its loss is team 0's win, 1.
    EXPECT_FLOAT_EQ(p.child->ChildSums()[7].load(), 1.f);
}

// --- Value backup -------------------------------------------------------------

TEST(BackupLeaf, AddsOneRealVisitOfTheLeafValueToEveryAncestor) {
    Path p;
    auto const policy = UniformPolicy();
    p.grandchild->SetEvaluatedResults(policy.data(), 0.7f);
    BackupLeaf(p.grandchild);

    EXPECT_EQ(p.grandchild->GetVisitCount(), 1);
    for (auto [node, action] : {std::pair<UctNode*, int>{&p.root, 5}, {p.child, 7}}) {
        EXPECT_EQ(node->GetVisitCount(), 1);
        EXPECT_FLOAT_EQ(node->GetCountValue(), 0.7f);
        EXPECT_EQ(node->ChildVisits()[action].load(), 1);
        EXPECT_FLOAT_EQ(node->ChildSums()[action].load(), 0.7f);
        EXPECT_FLOAT_EQ(node->GetChildMaxValue()[0][action].item<float>(), 0.7f);
        EXPECT_FLOAT_EQ(node->GetChildMinValue()[0][action].item<float>(), 0.7f);
        EXPECT_EQ(node->GetChildVisitCount().sum().item<int64_t>(), 1);
    }
}

TEST(BackupLeaf, MeanMinAndMaxOverSeveralLeaves) {
    Path p;
    auto const policy = UniformPolicy();
    for (float value : {0.2f, 0.9f, 0.4f}) {
        p.child->CreateChild({3, 0});
        UctNode* leaf = p.child->GetChild({3, 0});
        leaf->SetEvaluatedResults(policy.data(), value);
        BackupLeaf(leaf);
    }
    EXPECT_EQ(p.child->ChildVisits()[3].load(), 3);
    EXPECT_NEAR(p.child->ChildSums()[3].load() / 3, 0.5f, 1e-6f);
    EXPECT_FLOAT_EQ(p.child->GetChildMaxValue()[0][3].item<float>(), 0.9f);
    EXPECT_FLOAT_EQ(p.child->GetChildMinValue()[0][3].item<float>(), 0.2f);
    EXPECT_EQ(p.root.ChildVisits()[5].load(), 3);
}

// The search's order for one descent: virtual loss while the leaf waits for the
// network, taken back when the result arrives, then the real backup.
TEST(BackupLeaf, PendingDescentEndsAsExactlyOneRealVisit) {
    Path p;
    AddVirtualVisits(p.child, {3, 0}, 1, dc::Team::k0);
    AddVirtualVisits(p.child, {3, 0}, -1, dc::Team::k0);
    p.child->CreateChild({3, 0});
    UctNode* leaf = p.child->GetChild({3, 0});
    auto const policy = UniformPolicy();
    leaf->SetEvaluatedResults(policy.data(), 0.6f);
    BackupLeaf(leaf);

    EXPECT_EQ(p.child->ChildVisits()[3].load(), 1);
    EXPECT_NEAR(p.child->ChildSums()[3].load(), 0.6f, 1e-6f);
    EXPECT_EQ(p.root.ChildVisits()[5].load(), 1);
    EXPECT_NEAR(p.root.ChildSums()[5].load(), 0.6f, 1e-6f);
    EXPECT_EQ(p.root.GetVisitCount(), 1);
}

// --- Win probability --------------------------------------------------------------

// A plausible table: the team with the hammer next end wins more with a bigger
// lead and, when ahead, more as fewer ends are left.
std::vector<std::vector<double>> RealisticTable()
{
    std::vector<std::vector<double>> table(19, std::vector<double>(11));
    for (int r = 0; r < 19; ++r) {
        for (int c = 0; c < 11; ++c) {
            double const lead = r - 9;
            double const ends_left = 10 - c + 1;
            table[r][c] = 1 / (1 + std::exp(-(lead + 0.5) * 2 / std::sqrt(ends_left)));
        }
    }
    return table;
}

// Every entry distinct, so a test can tell which cell was read.
std::vector<std::vector<double>> IndexTable()
{
    std::vector<std::vector<double>> table(19, std::vector<double>(11));
    for (int r = 0; r < 19; ++r) {
        for (int c = 0; c < 11; ++c) table[r][c] = (r * 11 + c) / 1000.0;
    }
    return table;
}

std::vector<float> OneHot(int i)
{
    std::vector<float> p(kStonesPerTeam * 2 + 1, 0.f);
    p[i] = 1.f;
    return p;
}

dc::GameState StateAt(int end, int shot, dc::Team hammer)
{
    dc::GameSetting setting;
    dc::GameState state(setting);
    state.end = static_cast<std::uint8_t>(end);
    state.shot = static_cast<std::uint8_t>(shot);
    state.hammer = hammer;
    return state;
}

TEST(WinProbability, FinishedGameIsOneForTheWinnerAndZeroOtherwise) {
    auto state = StateAt(10, 0, dc::Team::k1);
    state.game_result = dc::GameResult{dc::Team::k0, dc::GameResult::Reason::kScore};
    auto const table = IndexTable();
    auto const p = OneHot(kStonesPerTeam);
    EXPECT_EQ(WinProbability(state, dc::Team::k0, 0, 9, p.data(), kStonesPerTeam, 10, table), 1.f);
    EXPECT_EQ(WinProbability(state, dc::Team::k1, 0, 9, p.data(), kStonesPerTeam, 10, table), 0.f);
}

TEST(WinProbability, BetweenEndsReadsTheTableForTheHammerTeam) {
    auto const state = StateAt(3, 0, dc::Team::k1);
    auto const table = IndexTable();
    auto const p = OneHot(kStonesPerTeam);
    // Lead 2 -> row 11; 3 ends completed of 10 -> column 3.
    float const hammer = WinProbability(state, dc::Team::k1, 2, 3, p.data(), kStonesPerTeam, 10, table);
    float const other = WinProbability(state, dc::Team::k0, 2, 3, p.data(), kStonesPerTeam, 10, table);
    EXPECT_FLOAT_EQ(hammer, static_cast<float>(table[11][3]));
    EXPECT_FLOAT_EQ(other, static_cast<float>(1 - table[11][3]));
}

TEST(WinProbability, LeadBeyondNineIsClamped) {
    auto const state = StateAt(3, 0, dc::Team::k1);
    auto const table = IndexTable();
    auto const p = OneHot(kStonesPerTeam);
    EXPECT_FLOAT_EQ(WinProbability(state, dc::Team::k1, 15, 3, p.data(), kStonesPerTeam, 10, table),
                    static_cast<float>(table[18][3]));
    EXPECT_FLOAT_EQ(WinProbability(state, dc::Team::k1, -12, 3, p.data(), kStonesPerTeam, 10, table),
                    static_cast<float>(table[0][3]));
}

TEST(WinProbability, ShorterGamesUseTheTablesLastColumns) {
    auto const state = StateAt(0, 0, dc::Team::k1);
    auto const table = IndexTable();
    auto const p = OneHot(kStonesPerTeam);
    // An 8-end game at its start is a 10-end game with 2 ends done: column 2.
    EXPECT_FLOAT_EQ(WinProbability(state, dc::Team::k1, 0, 0, p.data(), kStonesPerTeam, 8, table),
                    static_cast<float>(table[9][2]));
}

TEST(WinProbability, ExtraEndUsesTheLastColumn) {
    auto const table = IndexTable();
    auto const blank = OneHot(kStonesPerTeam);
    auto const between = StateAt(10, 0, dc::Team::k1);
    EXPECT_FLOAT_EQ(WinProbability(between, dc::Team::k1, 0, 9, blank.data(), kStonesPerTeam, 10, table),
                    static_cast<float>(table[9][9]));
    auto const within = StateAt(10, 4, dc::Team::k1);
    EXPECT_FLOAT_EQ(WinProbability(within, dc::Team::k1, 0, 9, blank.data(), kStonesPerTeam, 10, table),
                    static_cast<float>(table[9][10]));
}

TEST(WinProbability, WithinAnEndEachScoreReadsItsCell) {
    auto const state = StateAt(3, 5, dc::Team::k1);
    auto const table = IndexTable();
    int const lead = 1;
    // next end: 3 ends completed before this one -> column 4 after it.
    int const col = 4;

    auto const blank = OneHot(kStonesPerTeam);
    EXPECT_FLOAT_EQ(WinProbability(state, dc::Team::k1, lead, 3, blank.data(), kStonesPerTeam, 10, table),
                    static_cast<float>(table[lead + 9][col]));

    // Hammer team scores 2: the other team gets the hammer, lead 3 seen from it is -3.
    auto const two = OneHot(kStonesPerTeam + 2);
    EXPECT_FLOAT_EQ(WinProbability(state, dc::Team::k1, lead, 3, two.data(), kStonesPerTeam, 10, table),
                    static_cast<float>(1 - table[9 - (lead + 2)][col]));

    // A steal of 1: the hammer team keeps the hammer with lead 0.
    auto const steal = OneHot(kStonesPerTeam - 1);
    EXPECT_FLOAT_EQ(WinProbability(state, dc::Team::k1, lead, 3, steal.data(), kStonesPerTeam, 10, table),
                    static_cast<float>(table[lead - 1 + 9][col]));
}

TEST(WinProbability, WithinAnEndIsTheExpectationOverScores) {
    auto const state = StateAt(3, 5, dc::Team::k1);
    auto const table = IndexTable();
    std::vector<float> p(kStonesPerTeam * 2 + 1, 0.f);
    p[kStonesPerTeam] = 0.5f;
    p[kStonesPerTeam + 2] = 0.5f;
    float const expected = 0.5f * static_cast<float>(table[9][4]) + 0.5f * static_cast<float>(1 - table[7][4]);
    EXPECT_NEAR(WinProbability(state, dc::Team::k1, 0, 3, p.data(), kStonesPerTeam, 10, table), expected, 1e-6f);
    EXPECT_NEAR(WinProbability(state, dc::Team::k0, 0, 3, p.data(), kStonesPerTeam, 10, table), 1 - expected, 1e-6f);
}

TEST(WinProbability, BothTeamsSumToOneAndMoreHammerPointsHelpTheHammerTeam) {
    auto const table = RealisticTable();
    auto const state = StateAt(5, 9, dc::Team::k0);
    float previous = -1.f;
    for (int i = 0; i < kStonesPerTeam * 2 + 1; ++i) {
        auto const p = OneHot(i);
        float const hammer = WinProbability(state, dc::Team::k0, 0, 5, p.data(), kStonesPerTeam, 10, table);
        float const other = WinProbability(state, dc::Team::k1, 0, 5, p.data(), kStonesPerTeam, 10, table);
        EXPECT_GE(hammer, 0.f);
        EXPECT_LE(hammer, 1.f);
        EXPECT_NEAR(hammer + other, 1.f, 1e-6f);
        // Scoring 1 gives up the hammer, so it is worth about a blank end;
        // every other extra point is strictly better.
        if (i != kStonesPerTeam + 1) {
            EXPECT_GT(hammer, previous) << "hammer score " << i - kStonesPerTeam;
        }
        previous = hammer;
    }
}

} // namespace
