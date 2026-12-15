// Copyright (c) 2023-2026 Takehiro Yoshioka
// SPDX-License-Identifier: MIT

// Move-selection rules used by the tree search, kept free of search state so
// they can be unit-tested without a model.
//
// Every value stored in the tree is the win probability of the searching team
// (Skip::team_), in [0, 1]. "my_turn" means the searching team chooses at the
// node; otherwise the opponent does and values are seen as 1 - v.

#ifndef SEARCH_POLICY_HPP
#define SEARCH_POLICY_HPP

#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include <torch/torch.h>

#include "config.hpp"
#include "utility.hpp"

namespace digitalcurling::client::search_policy {

constexpr int kNumActions = config::policy_rotation * config::policy_weight * config::policy_width;

// Legal shots over the policy grid as a {1, kNumActions} bool tensor.
inline torch::Tensor LegalMask()
{
    auto const filt = createFilter();
    auto mask = torch::zeros({1, kNumActions}, torch::kBool);
    auto acc = mask.accessor<bool, 2>();
    for (int a = 0; a < kNumActions; ++a) acc[0][a] = filt[a];
    return mask;
}

// Indices of the true entries of a {1, kNumActions} bool mask.
inline std::vector<int> LegalActions(torch::Tensor const& legal)
{
    auto mask = legal.to(torch::kBool).contiguous();
    bool const* data = mask.data_ptr<bool>();
    std::vector<int> actions;
    for (int a = 0; a < static_cast<int>(mask.numel()); ++a) {
        if (data[a]) actions.push_back(a);
    }
    return actions;
}

// PUCT score from the perspective of the side choosing at the node. This tensor
// form is the reference that BestPuctAction, used by the search, is tested against.
// An unvisited child counts as a loss (q = 0) for whoever is choosing, so both
// teams get the same pessimistic first-play value; the exploration term u is
// largest for unvisited children, so high-prior shots are still tried first.
// Illegal shots score -inf.
inline torch::Tensor PuctScore(torch::Tensor const& child_visits,
                               torch::Tensor const& child_sums,
                               torch::Tensor const& policy,
                               torch::Tensor const& legal,
                               bool my_turn,
                               float c_puct)
{
    auto n = child_visits.to(torch::kFloat);
    float const total = n.sum().item<float>();
    auto q = child_sums.to(torch::kFloat) / n;   // NaN where n == 0; replaced below
    if (!my_turn) q = 1 - q;
    q = torch::where(n > 0, q, torch::zeros_like(q));
    auto u = policy.to(torch::kFloat) * std::sqrt(total + 1) / (1 + n);
    auto score = q + c_puct * u;
    return torch::where(legal, score, torch::full_like(score, -std::numeric_limits<float>::infinity()));
}

// The legal action with the highest PuctScore, without tensors: this runs at
// every tree level of every descent. `child_visits` and `child_sums` are indexed
// by action and may be atomics. Returns -1 if no action is legal.
template <class Visits, class Sums>
inline int BestPuctAction(Visits const& child_visits,
                          Sums const& child_sums,
                          float const* policy,
                          std::vector<int> const& legal_actions,
                          bool my_turn,
                          float c_puct)
{
    int total = 0;
    for (int a : legal_actions) total += child_visits[a];
    float const sqrt_total = std::sqrt(static_cast<float>(total) + 1);

    int best = -1;
    float best_score = -std::numeric_limits<float>::infinity();
    for (int a : legal_actions) {
        float const n = static_cast<float>(int(child_visits[a]));
        float q = 0.f;
        if (n > 0) {
            q = float(child_sums[a]) / n;
            if (!my_turn) q = 1 - q;
        }
        float const score = q + c_puct * (policy[a] * sqrt_total / (1 + n));
        if (score > best_score) {
            best_score = score;
            best = a;
        }
    }
    return best;
}

// Value to add to a child's value sum for `count` virtual-loss visits
// (count < 0 undoes them). Virtual loss must look like a loss to the side
// choosing at the node, so other threads avoid the path: 0 (loss for us) at
// our nodes, 1 per visit (loss for the opponent) at opponent nodes.
inline float VirtualLossValue(bool my_turn, int count)
{
    return my_turn ? 0.f : static_cast<float>(count);
}

// Root exploration: the legal action with the fewest visits, ties broken
// uniformly at random, so every legal shot is tried once before any is tried
// twice. Returns -1 if no action is legal.
template <class Visits>
inline int LeastVisitedLegalAction(Visits const& child_visits,
                                   std::vector<int> const& legal_actions,
                                   std::mt19937& gen)
{
    int best = -1;
    int best_visits = INT_MAX;
    int ties = 0;
    for (int a : legal_actions) {
        int const visits = child_visits[a];
        if (visits < best_visits) {
            best_visits = visits;
            best = a;
            ties = 1;
        } else if (visits == best_visits) {
            // reservoir sampling: each tied action ends up chosen with probability 1/ties
            ++ties;
            if (std::uniform_int_distribution<int>(0, ties - 1)(gen) == 0) best = a;
        }
    }
    return best;
}

// Self-play exploration (AlphaGo Zero): mixes Dirichlet(alpha) noise into the
// root prior over the legal actions, p'(a) = (1 - epsilon) p(a) + epsilon eta(a).
// The legal actions' total prior is unchanged and illegal actions are left
// alone. Does nothing when epsilon or alpha is not positive, or nothing is legal.
// A small alpha puts most of the noise on a few actions, so a handful of
// low-prior shots get searched in earnest rather than all of them a little.
inline void MixDirichletNoise(std::vector<float>& policy,
                              std::vector<int> const& legal_actions,
                              float alpha,
                              float epsilon,
                              std::mt19937& gen)
{
    if (!(epsilon > 0.f) || !(alpha > 0.f) || legal_actions.empty()) return;
    epsilon = std::min(epsilon, 1.f);
    // Gamma(alpha) draws normalised to a Dirichlet draw. With alpha << 1 they can
    // all underflow to 0; then the noise goes to one action, Dirichlet's limit.
    std::gamma_distribution<double> gamma(alpha, 1.0);
    std::vector<double> eta(legal_actions.size());
    double sum = 0.;
    for (auto& e : eta) sum += (e = gamma(gen));
    if (!(sum > 0.)) {
        std::fill(eta.begin(), eta.end(), 0.);
        eta[std::uniform_int_distribution<std::size_t>(0, eta.size() - 1)(gen)] = 1.;
        sum = 1.;
    }
    double legal_mass = 0.;
    for (int a : legal_actions) legal_mass += policy[a];
    for (std::size_t i = 0; i < legal_actions.size(); ++i) {
        float& p = policy[legal_actions[i]];
        p = static_cast<float>((1. - epsilon) * p + epsilon * legal_mass * eta[i] / sum);
    }
}

// Minimum visits a root move needs to be chosen as the final move: at least
// config::min_visit_fraction of the root's visits and config::min_visit_ratio of
// the most-visited move's, but never more than the most-visited move has, so
// that move always qualifies. Returns at least 1 so unvisited moves
// (value sum / 0) never qualify.
inline int FinalVisitThreshold(int max_child_visits, int total_visits)
{
    int const of_total = static_cast<int>(std::ceil(config::min_visit_fraction * total_visits));
    int const of_best = static_cast<int>(std::ceil(config::min_visit_ratio * max_child_visits));
    int const threshold = std::max(of_total, of_best);
    return std::max(1, std::min(threshold, max_child_visits));
}

// The final move: the highest mean value among legal moves with at least
// FinalVisitThreshold visits; ties go to the move
// with more visits. Returns -1 if no legal move was visited.
template <class Visits, class Sums>
inline int FinalMove(Visits const& child_visits, Sums const& child_sums, std::vector<int> const& legal_actions)
{
    int max_visits = 0;
    int total_visits = 0;
    for (int a : legal_actions) {
        int const visits = child_visits[a];
        max_visits = std::max(max_visits, visits);
        total_visits += visits;
    }
    if (max_visits == 0) return -1;
    int const threshold = FinalVisitThreshold(max_visits, total_visits);

    int best = -1;
    float best_mean = 0.f;
    int best_visits = 0;
    for (int a : legal_actions) {
        int const visits = child_visits[a];
        if (visits < threshold) continue;
        float const mean = float(child_sums[a]) / visits;
        if (best < 0 || mean > best_mean || (mean == best_mean && visits > best_visits)) {
            best = a;
            best_mean = mean;
            best_visits = visits;
        }
    }
    return best;
}

// Self-play exploration: the final move sampled instead of taken greedily.
// Candidates are the legal moves FinalMove could choose (at least
// FinalVisitThreshold visits) whose mean value is at most `max_value_drop`
// below the best of them, so a sampled move is never clearly worse. Each is
// drawn with weight (visits - explore_visits)^(1 / temperature), as AlphaGo
// Zero did with visit counts, leaving forced root exploration out of the
// weights. `explore_visits` may be empty (counted as 0). With temperature not
// positive, or no candidate with a positive weight, returns FinalMove.
template <class Visits, class Sums>
inline int SampleFinalMove(Visits const& child_visits,
                           Sums const& child_sums,
                           std::vector<int> const& explore_visits,
                           std::vector<int> const& legal_actions,
                           float temperature,
                           float max_value_drop,
                           std::mt19937& gen)
{
    int const best = FinalMove(child_visits, child_sums, legal_actions);
    if (best < 0 || !(temperature > 0.f)) return best;

    int max_visits = 0;
    int total_visits = 0;
    for (int a : legal_actions) {
        int const visits = child_visits[a];
        max_visits = std::max(max_visits, visits);
        total_visits += visits;
    }
    int const threshold = FinalVisitThreshold(max_visits, total_visits);
    float const best_mean = float(child_sums[best]) / int(child_visits[best]);

    std::vector<int> candidates;
    std::vector<double> weights;
    for (int a : legal_actions) {
        int const visits = child_visits[a];
        if (visits < threshold) continue;
        if (float(child_sums[a]) / visits < best_mean - max_value_drop) continue;
        int const own = visits - (explore_visits.empty() ? 0 : explore_visits[a]);
        if (own <= 0) continue;
        // In logs, so large visit counts at low temperature don't overflow.
        candidates.push_back(a);
        weights.push_back(std::log(static_cast<double>(own)) / temperature);
    }
    if (candidates.empty()) return best;
    double const top = *std::max_element(weights.begin(), weights.end());
    for (auto& w : weights) w = std::exp(w - top);
    std::discrete_distribution<std::size_t> pick(weights.begin(), weights.end());
    return candidates[pick(gen)];
}

// Speed index of a policy action. Actions run angle-fastest, then speed, then
// rotation (Id3d1d in utility.hpp).
inline int ActionSpeed(int action)
{
    return (action / config::policy_width) % config::policy_weight;
}

// The fastest speed index that can stop in play (createFilter): every faster
// shot is a takeout, legal at every angle, and on an empty sheet they all just
// throw the stone through.
constexpr int kMaxDrawSpeed = 10;

// The legal actions at draw speed, in their order.
inline std::vector<int> DrawSpeedActions(std::vector<int> const& legal_actions)
{
    std::vector<int> draws;
    for (int a : legal_actions) {
        if (ActionSpeed(a) <= kMaxDrawSpeed) draws.push_back(a);
    }
    return draws;
}

// Self-play exploration of the opening shots of an end: there nearly every
// tested shot is within a few points of the best, so play any of them. Uniform
// among `candidates` (FinalMove's legal moves, or a subset such as the draws)
// with at least `min_visits` visits, forced ones included, whose mean value is
// at most `max_value_drop` below FinalMove's choice. Returns -1 if
// `min_visits` is not positive, nothing was searched, or no candidate qualifies.
template <class Visits, class Sums>
inline int SampleWideMove(Visits const& child_visits,
                          Sums const& child_sums,
                          std::vector<int> const& legal_actions,
                          std::vector<int> const& candidates,
                          int min_visits,
                          float max_value_drop,
                          std::mt19937& gen)
{
    if (min_visits <= 0) return -1;
    int const best = FinalMove(child_visits, child_sums, legal_actions);
    if (best < 0) return -1;
    float const best_mean = float(child_sums[best]) / int(child_visits[best]);

    std::vector<int> pool;
    for (int a : candidates) {
        int const visits = child_visits[a];
        if (visits < min_visits) continue;
        if (float(child_sums[a]) / visits < best_mean - max_value_drop) continue;
        pool.push_back(a);
    }
    if (pool.empty()) return -1;
    return pool[std::uniform_int_distribution<std::size_t>(0, pool.size() - 1)(gen)];
}

} // namespace digitalcurling::client::search_policy

#endif // SEARCH_POLICY_HPP
