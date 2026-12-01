// Copyright (c) 2026 Takehiro Yoshioka
// SPDX-License-Identifier: MIT

// Unit tests for src/engine/backup.hpp: what the old tree-snapshot and
// win-rate debug prints of the search showed, checked instead of printed.
// Single-node statistics are tested in test_uctnode.cpp and the virtual loss
// value in test_search_policy.cpp; these test the updates along a path.

#include <gtest/gtest.h>

#include <cmath>
#include <utility>
#include <vector>

#include "engine/backup.hpp"

namespace {

namespace dc = digitalcurling;
using namespace digitalcurling::client::search_backup;

constexpr int kActions = config::policy_weight * config::policy_width * config::policy_rotation;
constexpr int kStonesPerTeam = 8;
constexpr dc::Team kSearcher = dc::Team::k0;

dc::GameState StateAt(int end, int shot, dc::Team hammer)
{
    dc::GameSetting setting;
    dc::GameState state(setting);
    state.end = static_cast<std::uint8_t>(end);
    state.shot = static_cast<std::uint8_t>(shot);
    state.hammer = hammer;
    return state;
}

// root (team 0 to throw) -a=5-> child (team 1) -a=7-> grandchild (team 0).
struct Path {
    UctNode root;
    UctNode* child = nullptr;
    UctNode* grandchild = nullptr;

    Path() {
        // Team 1 has the hammer, so team 0 throws at even shots.
        root.SetGameState(StateAt(0, 0, dc::Team::k1));
        child = AddChild(&root, 5, 1);
        grandchild = AddChild(child, 7, 2);
    }

    static UctNode* AddChild(UctNode* parent, int action, int shot) {
        parent->CreateChild({action, 0});
        UctNode* node = parent->GetChild({action, 0});
        node->SetGameState(StateAt(0, shot, dc::Team::k1));
        return node;
    }

    // The ancestors of the grandchild with the action leading towards it.
    std::vector<std::pair<UctNode*, int>> Slots() { return {{&root, 5}, {child, 7}}; }
};

void Evaluate(UctNode* node, float value)
{
    std::vector<float> const policy(kActions, 1.f / kActions);
    node->SetEvaluatedResults(policy.data(), value);
}

int TotalChildVisits(UctNode const& node)
{
    int total = 0;
    for (auto const& v : node.ChildVisits()) total += v.load();
    return total;
}

// --- Virtual loss -----------------------------------------------------------

TEST(AddVirtualVisits, ReachesEverySlotOnThePath) {
    Path p;
    AddVirtualVisits(p.grandchild, {9, 0}, 1, kSearcher);

    EXPECT_EQ(p.grandchild->ChildVisits()[9].load(), 1);
    for (auto [node, action] : p.Slots()) {
        EXPECT_EQ(node->ChildVisits()[action].load(), 1);
        EXPECT_EQ(TotalChildVisits(*node), 1);
    }
    EXPECT_EQ(p.root.GetVisitCount(), 1);
}

TEST(AddVirtualVisits, TakingThemBackRestoresEveryNode) {
    Path p;
    AddVirtualVisits(p.grandchild, {9, 0}, 1, kSearcher);
    AddVirtualVisits(p.grandchild, {9, 0}, -1, kSearcher);

    for (UctNode* node : {&p.root, p.child, p.grandchild}) {
        EXPECT_EQ(node->GetVisitCount(), 0);
        EXPECT_EQ(TotalChildVisits(*node), 0);
        EXPECT_NEAR(node->GetChildSumValue().abs().sum().item<float>(), 0.f, 1e-6f);
    }
}

TEST(AddVirtualVisits, UsesTheChooserAtEachNode) {
    Path p;
    AddVirtualVisits(p.grandchild, {9, 0}, 1, kSearcher);
    // The searcher chooses at the root and the grandchild: a loss for it is 0.
    EXPECT_FLOAT_EQ(p.root.ChildSums()[5].load(), 0.f);
    EXPECT_FLOAT_EQ(p.grandchild->ChildSums()[9].load(), 0.f);
    // The opponent chooses at the child: a loss for it is the searcher's win, 1.
    EXPECT_FLOAT_EQ(p.child->ChildSums()[7].load(), 1.f);
}

// --- Value backup -------------------------------------------------------------

TEST(BackupLeaf, AddsOneRealVisitOfTheLeafValueToEveryAncestor) {
    Path p;
    Evaluate(p.grandchild, 0.7f);
    BackupLeaf(p.grandchild);

    EXPECT_EQ(p.grandchild->GetVisitCount(), 1);
    for (auto [node, action] : p.Slots()) {
        EXPECT_EQ(node->GetVisitCount(), 1);
        EXPECT_FLOAT_EQ(node->GetCountValue(), 0.7f);
        EXPECT_EQ(node->ChildVisits()[action].load(), 1);
        EXPECT_EQ(TotalChildVisits(*node), 1);
        EXPECT_FLOAT_EQ(node->ChildSums()[action].load(), 0.7f);
        EXPECT_FLOAT_EQ(node->GetChildMaxValue()[0][action].item<float>(), 0.7f);
        EXPECT_FLOAT_EQ(node->GetChildMinValue()[0][action].item<float>(), 0.7f);
    }
}

// The search's order for one descent: virtual loss while the leaf waits for the
// network, taken back when the result arrives, then the real backup.
TEST(BackupLeaf, PendingDescentEndsAsExactlyOneRealVisit) {
    Path p;
    AddVirtualVisits(p.child, {7, 0}, 1, kSearcher);
    AddVirtualVisits(p.child, {7, 0}, -1, kSearcher);
    Evaluate(p.grandchild, 0.6f);
    BackupLeaf(p.grandchild);

    for (auto [node, action] : p.Slots()) {
        EXPECT_EQ(node->ChildVisits()[action].load(), 1);
        EXPECT_NEAR(node->ChildSums()[action].load(), 0.6f, 1e-6f);
    }
    EXPECT_EQ(p.root.GetVisitCount(), 1);
}

// --- Win probability --------------------------------------------------------------

// Every entry distinct, so a test can tell which cell was read.
std::vector<std::vector<double>> IndexTable()
{
    std::vector<std::vector<double>> table(19, std::vector<double>(11));
    for (int r = 0; r < 19; ++r) {
        for (int c = 0; c < 11; ++c) table[r][c] = (r * 11 + c) / 1000.0;
    }
    return table;
}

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

// The network's score distribution with all its weight on the hammer team
// scoring `points` (negative: a steal).
std::vector<float> Scores(int points)
{
    std::vector<float> p(kStonesPerTeam * 2 + 1, 0.f);
    p[kStonesPerTeam + points] = 1.f;
    return p;
}

// WinProbability for a 10-end game unless `max_end` says otherwise.
struct Win {
    std::vector<std::vector<double>> table = IndexTable();
    int max_end = 10;

    float operator()(dc::GameState const& state, dc::Team team, int lead, int end_index,
                     std::vector<float> const& scores) const {
        return WinProbability(state, team, lead, end_index, scores.data(), kStonesPerTeam, max_end, table);
    }
    float Cell(int row, int col) const { return static_cast<float>(table[row][col]); }
};

TEST(WinProbability, FinishedGameIsOneForTheWinnerAndZeroOtherwise) {
    Win win;
    auto state = StateAt(10, 0, dc::Team::k1);
    state.game_result = dc::GameResult{dc::Team::k0, dc::GameResult::Reason::kScore};
    EXPECT_EQ(win(state, dc::Team::k0, 0, 9, Scores(0)), 1.f);
    EXPECT_EQ(win(state, dc::Team::k1, 0, 9, Scores(0)), 0.f);
}

TEST(WinProbability, BetweenEndsReadsTheTableForTheHammerTeam) {
    Win win;
    auto const state = StateAt(3, 0, dc::Team::k1);
    // Lead 2 -> row 11; 3 ends completed of 10 -> column 3.
    EXPECT_FLOAT_EQ(win(state, dc::Team::k1, 2, 3, Scores(0)), win.Cell(11, 3));
    EXPECT_FLOAT_EQ(win(state, dc::Team::k0, 2, 3, Scores(0)), 1 - win.Cell(11, 3));
}

TEST(WinProbability, LeadBeyondNineIsClamped) {
    Win win;
    auto const state = StateAt(3, 0, dc::Team::k1);
    EXPECT_FLOAT_EQ(win(state, dc::Team::k1, 15, 3, Scores(0)), win.Cell(18, 3));
    EXPECT_FLOAT_EQ(win(state, dc::Team::k1, -12, 3, Scores(0)), win.Cell(0, 3));
}

TEST(WinProbability, ShorterGamesUseTheTablesLastColumns) {
    Win win;
    win.max_end = 8;
    // An 8-end game at its start is a 10-end game with 2 ends done: column 2.
    EXPECT_FLOAT_EQ(win(StateAt(0, 0, dc::Team::k1), dc::Team::k1, 0, 0, Scores(0)), win.Cell(9, 2));
}

TEST(WinProbability, ExtraEndUsesTheLastColumn) {
    Win win;
    EXPECT_FLOAT_EQ(win(StateAt(10, 0, dc::Team::k1), dc::Team::k1, 0, 9, Scores(0)), win.Cell(9, 9));
    EXPECT_FLOAT_EQ(win(StateAt(10, 4, dc::Team::k1), dc::Team::k1, 0, 9, Scores(0)), win.Cell(9, 10));
}

TEST(WinProbability, WithinAnEndEachScoreReadsItsCell) {
    Win win;
    auto const state = StateAt(3, 5, dc::Team::k1);
    int const lead = 1;
    int const col = 4;  // the end after this one: 4 ends completed

    EXPECT_FLOAT_EQ(win(state, dc::Team::k1, lead, 3, Scores(0)), win.Cell(lead + 9, col));
    // Scoring 2 hands the hammer over: the other team trails by 3.
    EXPECT_FLOAT_EQ(win(state, dc::Team::k1, lead, 3, Scores(2)), 1 - win.Cell(9 - (lead + 2), col));
    // A steal of 1 keeps the hammer, with the lead down to 0.
    EXPECT_FLOAT_EQ(win(state, dc::Team::k1, lead, 3, Scores(-1)), win.Cell(lead - 1 + 9, col));
}

TEST(WinProbability, WithinAnEndIsTheExpectationOverScores) {
    Win win;
    auto const state = StateAt(3, 5, dc::Team::k1);
    std::vector<float> p(kStonesPerTeam * 2 + 1, 0.f);
    p[kStonesPerTeam] = 0.5f;      // blank
    p[kStonesPerTeam + 2] = 0.5f;  // hammer team scores 2
    float const expected = 0.5f * win.Cell(9, 4) + 0.5f * (1 - win.Cell(7, 4));
    EXPECT_NEAR(win(state, dc::Team::k1, 0, 3, p), expected, 1e-6f);
    EXPECT_NEAR(win(state, dc::Team::k0, 0, 3, p), 1 - expected, 1e-6f);
}

TEST(WinProbability, BothTeamsSumToOneAndMoreHammerPointsHelpTheHammerTeam) {
    Win win;
    win.table = RealisticTable();
    auto const state = StateAt(5, 9, dc::Team::k0);
    float previous = -1.f;
    for (int points = -kStonesPerTeam; points <= kStonesPerTeam; ++points) {
        float const hammer = win(state, dc::Team::k0, 0, 5, Scores(points));
        float const other = win(state, dc::Team::k1, 0, 5, Scores(points));
        EXPECT_GE(hammer, 0.f);
        EXPECT_LE(hammer, 1.f);
        EXPECT_NEAR(hammer + other, 1.f, 1e-6f);
        // Scoring 1 gives up the hammer, so it is worth about a blank end;
        // every other extra point is strictly better.
        if (points != 1) {
            EXPECT_GT(hammer, previous) << "hammer team scores " << points;
        }
        previous = hammer;
    }
}

} // namespace
