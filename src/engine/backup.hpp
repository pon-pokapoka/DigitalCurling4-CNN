// Copyright (c) 2023-2026 Takehiro Yoshioka
// SPDX-License-Identifier: MIT

// How the search updates the tree: virtual loss on the way down and value
// backup once a leaf is evaluated, plus the conversion of the network's
// output into the win probability that is backed up. Free of search state, so
// they can be unit-tested without a model.
//
// Every value is the win probability of the searching team (`team`), in [0, 1].

#ifndef BACKUP_HPP
#define BACKUP_HPP

#include <algorithm>
#include <utility>
#include <vector>

#include "digitalcurling/digitalcurling.hpp"
#include "search_policy.hpp"
#include "uctnode.hpp"

namespace digitalcurling::client::search_backup {

// Adds `count` visits (negative to take them back) to `node` and to its child
// slot `indices`, then to every ancestor's slot on the path, with the virtual
// loss value for whoever chooses there. Min and max are left alone.
inline void AddVirtualVisits(UctNode* node, std::pair<int, int> indices, int count, dc::Team team)
{
    node->SetCount(count);

    bool const my_turn = node->GetGameState().GetNextTeam() == team;
    node->SetChildCountValue(indices.first, count, search_policy::VirtualLossValue(my_turn, count), true);

    if (node->GetParent()) {
        AddVirtualVisits(node->GetParent(), node->GetIndices(), count, team);
    }
}

// Adds one real visit of `value` to every ancestor of `node` and to the
// ancestor's slot for the action leading towards `node`.
inline void BackupToAncestors(UctNode* node, float value)
{
    if (node->GetParent()) {
        node->GetParent()->SetValue(value);
        node->GetParent()->SetCount(1);
        node->GetParent()->SetChildCountValue(node->GetIndices().first, 1, value, false);

        BackupToAncestors(node->GetParent(), value);
    }
}

// Counts a newly evaluated leaf's visit and backs its value up the tree.
inline void BackupLeaf(UctNode* leaf)
{
    float const value = leaf->GetValue();
    leaf->SetCount(1);
    BackupToAncestors(leaf, value);
}

// The searching team's win probability for a position the network evaluated.
//
// - Between ends (shot 0), the win table gives it from the score difference
//   and the ends left; a finished game is 1 for a win and 0 otherwise.
// - Within an end, it is the expectation over the network's distribution of
//   the end's score, `score_prob[0 .. 2 * stones_per_team]`: entry i means the
//   hammer team scores i - stones_per_team (negative: the other team steals).
//
// `score_diff` is the hammer team's lead and `end_index` the end as the
// network sees it (ModelInput::score and ::end). Win table rows are score
// differences -9..9 for the team with the hammer in the next end; columns are
// the ends completed, 0..10.
inline float WinProbability(dc::GameState const& state, dc::Team team, int score_diff, int end_index,
                            float const* score_prob, int stones_per_team, int max_end,
                            std::vector<std::vector<double>> const& win_table)
{
    int next_end = 0;
    if (state.end >= max_end) {
        next_end = 10;
    } else {
        // The win table covers 10 ends: longer games start at its first column.
        next_end = std::max(1, 10 - max_end + end_index + 1);
    }

    if (state.shot % (stones_per_team * 2) == 0) {
        if (state.IsGameOver()) {
            return team == state.game_result->winner;
        }
        int const diff = std::clamp(score_diff, -9, 9);
        if (team == state.hammer) return win_table[diff + 9][next_end - 1];
        return 1 - win_table[diff + 9][next_end - 1];
    }

    float win = 0;
    for (int i = 0; i < stones_per_team * 2 + 1; ++i) {
        int const diff_after_end = std::clamp(score_diff + i - stones_per_team, -9, 9);
        // The hammer team scored: the other team has the hammer next end.
        float const after = i > stones_per_team
            ? 1 - win_table[9 - diff_after_end][next_end]
            : win_table[diff_after_end + 9][next_end];
        win += score_prob[i] * after;
    }
    if (team != state.hammer) win = 1 - win;
    return win;
}

} // namespace digitalcurling::client::search_backup

#endif // BACKUP_HPP
