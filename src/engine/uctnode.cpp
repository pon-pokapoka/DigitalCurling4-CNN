// Copyright (c) 2023-2026 Takehiro Yoshioka
// SPDX-License-Identifier: MIT

#include "uctnode.hpp"

#include <algorithm>
#include <memory>
#include <type_traits>

UctNode::UctNode():
parent_(nullptr),
game_state_(),
indices_(std::make_pair(-1, -1)),
evaluated_(false),
simulated_(false),
value_(-1),
visit_count_(0),
sum_value_(0),
child_nodes_(),
stats_(nullptr)
{}

namespace {
constexpr int kNumActions = policy_weight*policy_width*policy_rotation;
}  // namespace

UctNode::ChildStats::ChildStats():
child_node_addresses(kNumActions),
child_visit_count(kNumActions),
child_sum_value(kNumActions),
child_max_value(kNumActions, 0.f),
child_min_value(kNumActions, 1.f)
{}

void UctNode::Expand()
{
    Stats();
}

bool UctNode::IsExpanded() const
{
    return stats_.load(std::memory_order_acquire) != nullptr;
}

UctNode::ChildStats& UctNode::Stats()
{
    ChildStats* stats = stats_.load(std::memory_order_acquire);
    if (stats) return *stats;

    std::lock_guard<std::mutex> lock(child_reserve_mutex_);
    stats = stats_.load(std::memory_order_relaxed);
    if (!stats) {
        owned_stats_ = std::make_unique<ChildStats>();
        stats = owned_stats_.get();
        stats_.store(stats, std::memory_order_release);
    }
    return *stats;
}

UctNode::ChildStats const& UctNode::StatsOrEmpty() const
{
    static ChildStats const empty;
    ChildStats const* stats = stats_.load(std::memory_order_acquire);
    return stats ? *stats : empty;
}

void UctNode::CreateChild(std::pair<int, int> indices) {
    std::unique_ptr<UctNode> child(new UctNode());
    child->parent_ = this;
    child->indices_ = indices;

    auto& action_children = Stats().child_node_addresses[indices.first];
    if (indices.second >= static_cast<int>(action_children.size())) {
        action_children.resize(indices.second + 1, nullptr);
    }
    action_children[indices.second] = child.get();

    child_nodes_.push_back(std::move(child));
}

UctNode* UctNode::GetChild(std::pair<int, int> indices)
{
    auto const& addresses = StatsOrEmpty().child_node_addresses;
    if (indices.first < 0 || indices.first >= static_cast<int>(addresses.size())) {
        return nullptr;
    }

    auto const& action_children = addresses[indices.first];
    if (indices.second < 0 || indices.second >= static_cast<int>(action_children.size())) {
        return nullptr;
    }
    return action_children[indices.second];
}


UctNode* UctNode::GetParent()
{
    return parent_;
}

int UctNode::AllocateNextChildIndex(int action) {
    auto& addresses = Stats().child_node_addresses;
    std::lock_guard<std::mutex> lock(child_reserve_mutex_);
    if (action < 0) return 0;
    if (action >= static_cast<int>(addresses.size())) {
        addresses.resize(action + 1);
    }
    int idx = static_cast<int>(addresses[action].size());
    addresses[action].resize(idx + 1, nullptr);
    return idx;
}

void UctNode::SetGameState(dc::GameState game_state)
{
    game_state_ = game_state;
    simulated_ = true;
}

dc::GameState const& UctNode::GetGameState() const
{
    return game_state_;
}


void UctNode::SetPolicy(torch::Tensor policy)
{
    auto const flat = policy.to(torch::kCPU).to(torch::kFloat).contiguous().reshape({-1});
    float const* data = flat.data_ptr<float>();
    policy_.assign(data, data + flat.numel());
}


void UctNode::SetFilter(std::array<std::array<std::array<bool, policy_width>, policy_weight>, policy_rotation> filter)
{
    // from_blob only wraps the argument's storage, which dies on return: clone it.
    filter_ = torch::from_blob(filter.data(), {policy_rotation, policy_weight, policy_width}, torch::kBool).clone();
}


torch::Tensor UctNode::GetFilter()
{
    return filter_;
}

void UctNode::SetEvaluatedResults(float const* policy, float value)
{
    // A null policy for a node the search never chooses from.
    if (policy) {
        policy_.assign(policy, policy + policy_weight*policy_width*policy_rotation);
    } else {
        policy_.clear();
        policy_.shrink_to_fit();
    }
    value_ = value;
    evaluated_ = true;
}

void UctNode::SetSimulated()
{
    simulated_ = true;
}

void UctNode::SetEvaluated()
{
    evaluated_ = true;
}

bool UctNode::GetEvaluated()
{
    return evaluated_;
}

torch::Tensor UctNode::GetPolicy()
{
    return torch::tensor(policy_, torch::kFloat);
}

std::vector<float> const& UctNode::GetPolicyValues() const
{
    return policy_;
}

float UctNode::GetValue()
{
    return value_;
}

std::vector<std::vector<UctNode*>> const& UctNode::GetChildNodeAddresses() const
{
    return StatsOrEmpty().child_node_addresses;
}

void UctNode::SetValue(float value)
{
    sum_value_.fetch_add(value, std::memory_order_relaxed);
}

void UctNode::SetCount(int count)
{
    visit_count_.fetch_add(count, std::memory_order_relaxed);
}

float UctNode::GetCountValue()
{
    return sum_value_.load(std::memory_order_relaxed) / visit_count_.load(std::memory_order_relaxed);
}

int UctNode::GetVisitCount()
{
    return visit_count_.load(std::memory_order_relaxed);
}

void UctNode::SetChildCountValue(int index, int count, float value, bool update_virtual)
{
    auto& stats = Stats();
    stats.child_visit_count[index].fetch_add(count, std::memory_order_relaxed);
    stats.child_sum_value[index].fetch_add(value, std::memory_order_relaxed);

    if (!update_virtual) {
        stats.child_max_value[index] = std::max(stats.child_max_value[index], value);
        stats.child_min_value[index] = std::min(stats.child_min_value[index], value);
    }
}

std::vector<std::atomic<int>> const& UctNode::ChildVisits() const
{
    return StatsOrEmpty().child_visit_count;
}

std::vector<std::atomic<float>> const& UctNode::ChildSums() const
{
    return StatsOrEmpty().child_sum_value;
}

namespace {

// Copy per-action values into a {1, actions} tensor. Atomics convert on read.
template <class Values, class Element>
torch::Tensor ToTensor(Values const& values, torch::ScalarType type)
{
    std::vector<Element> copy(values.begin(), values.end());
    return torch::tensor(copy, type).reshape({1, static_cast<int64_t>(copy.size())});
}

}  // namespace

torch::Tensor UctNode::GetChildVisitCount()
{
    auto const& values = StatsOrEmpty().child_visit_count;
    return ToTensor<std::decay_t<decltype(values)>, int>(values, torch::kInt);
}

torch::Tensor UctNode::GetChildSumValue()
{
    auto const& values = StatsOrEmpty().child_sum_value;
    return ToTensor<std::decay_t<decltype(values)>, float>(values, torch::kFloat);
}

torch::Tensor UctNode::GetChildMaxValue()
{
    auto const& values = StatsOrEmpty().child_max_value;
    return ToTensor<std::decay_t<decltype(values)>, float>(values, torch::kFloat);
}

torch::Tensor UctNode::GetChildMinValue()
{
    auto const& values = StatsOrEmpty().child_min_value;
    return ToTensor<std::decay_t<decltype(values)>, float>(values, torch::kFloat);
}

std::pair<int, int> UctNode::GetIndices()
{
    return indices_;
}