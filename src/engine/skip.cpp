// Copyright (c) 2023-2026 Takehiro Yoshioka
// SPDX-License-Identifier: MIT

#include "skip.hpp"

#include <iostream>
#include <omp.h>
#include <tuple>
#include <atomic>
#include <algorithm>
#include <thread>
#include <random>
#include <cstdlib>
#include <chrono>
#include <mutex>
#include <exception>
#include <future>
#include <stdexcept>
#include <numeric>
#include <map>
#include <fstream>
#include <unordered_set>
#include <iomanip>

#include <torch/script.h>
#include <torch/cuda.h>
#include <torch/csrc/api/include/torch/nn/functional/activation.h>
#include <ATen/DeviceAccelerator.h>
#include <ATen/Parallel.h>

#include "readcsv.hpp"
#include "search_policy.hpp"
#include "backup.hpp"
#include "model_identity.hpp"
#include "build_features.hpp"
#include "profile.hpp"
#include <sstream>

namespace F = torch::nn::functional;

namespace {

// No stone of either team in play.
bool EmptySheet(dc::GameState const& state)
{
    for (dc::Team team : {dc::Team::k0, dc::Team::k1}) {
        for (std::size_t i = 0; i < 8; ++i) {
            if (state.stones[team][i]) return false;
        }
    }
    return true;
}

struct SearchProfile {
    std::atomic<long long> total_ns{0};
    std::atomic<long long> ucb_ns{0};
    std::atomic<long long> simulate_ns{0};
    std::atomic<long long> simulate_setup_ns{0};
    std::atomic<long long> apply_move_ns{0};
    std::atomic<long long> recurse_ns{0};
    std::atomic<long long> calls{0};
    std::atomic<long long> sim_calls{0};
    std::atomic<long long> recurse_calls{0};
};

SearchProfile g_search_profile;

inline void ResetSearchProfile() {
    g_search_profile.total_ns.store(0, std::memory_order_relaxed);
    g_search_profile.ucb_ns.store(0, std::memory_order_relaxed);
    g_search_profile.simulate_ns.store(0, std::memory_order_relaxed);
    g_search_profile.simulate_setup_ns.store(0, std::memory_order_relaxed);
    g_search_profile.apply_move_ns.store(0, std::memory_order_relaxed);
    g_search_profile.recurse_ns.store(0, std::memory_order_relaxed);
    g_search_profile.calls.store(0, std::memory_order_relaxed);
    g_search_profile.sim_calls.store(0, std::memory_order_relaxed);
    g_search_profile.recurse_calls.store(0, std::memory_order_relaxed);
}

inline void PrintSearchProfile() {
    long long total_ns = g_search_profile.total_ns.load(std::memory_order_relaxed);
    long long ucb_ns = g_search_profile.ucb_ns.load(std::memory_order_relaxed);
    long long simulate_ns = g_search_profile.simulate_ns.load(std::memory_order_relaxed);
    long long simulate_setup_ns = g_search_profile.simulate_setup_ns.load(std::memory_order_relaxed);
    long long apply_move_ns = g_search_profile.apply_move_ns.load(std::memory_order_relaxed);
    long long recurse_ns = g_search_profile.recurse_ns.load(std::memory_order_relaxed);
    long long calls = g_search_profile.calls.load(std::memory_order_relaxed);
    long long sim_calls = g_search_profile.sim_calls.load(std::memory_order_relaxed);
    long long recurse_calls = g_search_profile.recurse_calls.load(std::memory_order_relaxed);

    auto to_ms = [](long long ns) {
        return static_cast<double>(ns) / 1'000'000.0;
    };
    auto pct = [total_ns](long long ns) {
        if (total_ns <= 0) return 0.0;
        return 100.0 * static_cast<double>(ns) / static_cast<double>(total_ns);
    };

    std::cout
        << "SearchProfile: calls=" << calls
        << " sim_calls=" << sim_calls
        << " recurse_calls=" << recurse_calls
        << " total=" << to_ms(total_ns) << "ms"
        << " ucb=" << to_ms(ucb_ns) << "ms(" << pct(ucb_ns) << "%)"
        << " sim=" << to_ms(simulate_ns) << "ms(" << pct(simulate_ns) << "%)"
        << " sim_setup=" << to_ms(simulate_setup_ns) << "ms"
        << " apply_move=" << to_ms(apply_move_ns) << "ms"
        << " recurse=" << to_ms(recurse_ns) << "ms(" << pct(recurse_ns) << "%)"
        << std::endl;
}

int ResolveClientThreads() {
    if (const char* env = std::getenv("DC_CLIENT_THREADS"); env != nullptr) {
        int configured = std::atoi(env);
        if (configured > 0) {
            return configured;
        }
    }

    unsigned hw = std::thread::hardware_concurrency();
    int cores = hw > 0 ? static_cast<int>(hw) : omp_get_max_threads();
    return std::max(1, cores);
}

} // namespace

namespace digitalcurling::client {

Skip::Skip(EngineOptions options) : module_(),
game_setting_(),
simulators_(),
players_(),
win_table_(),
device_(torch::kCPU),
dtype_(torch::kBFloat16),
queue_evaluate_(),
queue_create_child_(),
queue_create_child_index_(),
flag_create_child_(),
temp_game_states_(),
simulator_pool_size_(1),
legal_mask_(search_policy::LegalMask()),
legal_actions_(search_policy::LegalActions(legal_mask_)),
draw_actions_(search_policy::DrawSpeedActions(legal_actions_)),
explore_rate_(root_explore_rate),
explore_actions_(&legal_actions_),
options_(std::move(options)),
root_action_(),
root_explored_(),
root_explore_visits_(search_policy::kNumActions, 0),
root_prior_(),
noise_gen_(std::random_device{}())
{
    // Before the model loads, so a bad path fails fast.
#ifdef DIGITALCURLING_CLIENT_SELFPLAY
    if (!options_.record_dir.empty()) {
        recorder_ = std::make_unique<SearchRecorder>(options_.record_dir);
    }
#endif
    profile::SetEnabled(PerfLog());

    int const client_threads = ResolveClientThreads();
    omp_set_dynamic(0);
    omp_set_num_threads(client_threads);
    at::set_num_threads(client_threads);
    at::set_num_interop_threads(1);

    #pragma omp parallel for
    for (auto i=0; i < nLoop; ++i) {
        flag_create_child_[i] = false;
    }

    // The win table and the model are required: a failure to load either stops the client.
    auto const modelPath = ModelPath();
    auto const winTablePath = WinTablePath();
    std::cout << "Model directory: " << ModelDir() << std::endl;
    win_table_ = readcsv(winTablePath);
    // Rows are score differences -9..9; columns are the ends completed, 0..10.
    requireTableShape(win_table_, 19, 11, winTablePath.string());


    torch::NoGradGuard no_grad; 
    device_ = torch::kCPU;
    if (torch::cuda::is_available()) {
        std::cout << "CUDA is available!" << std::endl;
        device_ = torch::kCUDA;
    }   
    else {
        std::cout << "CUDA is not available." << std::endl;
    }

    dtype_ = torch::kBFloat16;

    try {
        // Deserialize the ScriptModule from a file using torch::jit::load().
        std::cout << "model loading..." << std::endl;
        module_ = torch::jit::load(modelPath, device_);
        module_.to(dtype_);
        std::cout << "model loaded" << std::endl;
    }
    catch (const c10::Error& e) {
        throw std::runtime_error("cannot load the model " + modelPath.string() + ": " + e.what_without_backtrace());
    }

    // Record exactly which files were loaded, so results can be traced to them.
    auto const& identity = LoadedModelIdentity();
    std::cout << "Model: " << identity.model_file << " sha256 " << identity.model_hash << "\n"
              << "Win table: " << identity.table_file << " sha256 " << identity.table_hash << std::endl;

    // ここでCNNによる推論を行うことで、次回以降の速度が早くなる
    // 使うバッチサイズすべてで行っておく
    std::cout << "initial inference\n";
    for (auto i = 0; i < 10; ++i) {
        std::cout << "." << std::flush;
        std::vector<torch::jit::IValue> inputs;
        inputs.push_back(torch::rand({nBatchSize, nChannel, height, width}, dtype_).to(device_));

        // Execute the model and turn its output into a tensor.
        auto outputs = module_.forward(inputs).toTuple();
        torch::Tensor out1 = outputs->elements()[0].toTensor().reshape({nBatchSize, policy_weight * policy_width * policy_rotation}).to(torch::kCPU);
    }
    std::cout << std::endl;
    for (auto i = 0; i < 10; ++i) {
        std::cout << "." << std::flush;
        std::vector<torch::jit::IValue> inputs;
        inputs.push_back(torch::rand({1, nChannel, height, width}, dtype_).to(device_));

        // Execute the model and turn its output into a tensor.
        auto outputs = module_.forward(inputs).toTuple();
        torch::Tensor out1 = outputs->elements()[0].toTensor().reshape({1, policy_weight * policy_width * policy_rotation}).to(torch::kCPU);
    }
    if (device_.is_cuda()) at::accelerator::emptyCache();
    std::cout << std::endl;
}


void Skip::OnInit(
    dc::Team const g_team,
    GameRule const game_rule,
    dc::GameSetting const& game_setting,
    std::unique_ptr<simulators::ISimulatorFactory> simulator,
    std::vector<std::unique_ptr<players::IPlayerFactory>> const& players,
    int const kShotPerEnd
) {
    team_ = g_team;

    simulator_ = simulator->CreateSimulator();
    simulator_pool_size_ = std::max(1, std::min(nLoop, ResolveClientThreads()));
    for (int i = 0; i < simulator_pool_size_; ++i) {
        simulators_[i] = simulator->CreateSimulator();
    }
    for (int i = simulator_pool_size_; i < nLoop; ++i) {
        simulators_[i].reset();
    }

    game_rule_ = game_rule;
    game_setting_ = game_setting;

    players_ = {
        players[0] ? players[0]->CreatePlayer() : nullptr,
        players[1] ? players[1]->CreatePlayer() : nullptr,
        players[2] ? players[2]->CreatePlayer() : nullptr,
        players[3] ? players[3]->CreatePlayer() : nullptr
    };

    players_pool_.clear();
    players_pool_.resize(simulator_pool_size_);
    for (int t = 0; t < simulator_pool_size_; ++t) {
        for (int p = 0; p < 4; ++p) {
            players_pool_[t][p] = players[p] ? players[p]->CreatePlayer() : nullptr;
        }
    }

    kShotPerEnd_ = kShotPerEnd;

    dc::GameState temp_game_state(game_setting_);


#ifdef DIGITALCURLING_CLIENT_SELFPLAY
    if (recorder_) {
        recorder_->Open(options_.match_id, team_);
        std::cout << "Recording searches to " << recorder_->File().string() << std::endl;
    }
#endif

}

float Skip::search(UctNode* current_node, int k)
{
    auto const start_total = profile::Now();
    profile::Count(g_search_profile.calls);

    float result = current_node->GetValue();

    if (!((current_node->GetGameState().shot == 0) && (current_node->GetParent()))) {        
        thread_local std::mt19937 gen(std::random_device{}());
        std::uniform_real_distribution<> dis(0.0, 1.0);


        auto const start_ucb = profile::Now();

        bool const my_turn = current_node->GetGameState().GetNextTeam() == team_;
        bool const is_root = current_node->GetParent() == nullptr;

        // Root only: sometimes try the least-visited legal shot instead of the
        // PUCT choice, so shots the CNN rates low still get evaluated. Deeper
        // nodes use plain PUCT so random play doesn't leak into ancestor values.
        int explore_action = -1;
        if (is_root && dis(gen) < explore_rate_) {
            explore_action = search_policy::LeastVisitedLegalAction(current_node->ChildVisits(), *explore_actions_, gen);
        }

        int action = explore_action;
        if (action < 0) {
            action = search_policy::BestPuctAction(current_node->ChildVisits(), current_node->ChildSums(),
                                                   current_node->GetPolicyValues().data(), legal_actions_, my_turn, c_puct);
        }
        if (is_root) {
            root_action_[k] = action;
            root_explored_[k] = explore_action >= 0;
        }
        profile::AddSince(g_search_profile.ucb_ns, start_ucb);



        int action_visit_count = current_node->ChildVisits()[action];
        bool is_last_shot = (current_node->GetGameState().shot + 1) >= kShotPerEnd_ * 2;
        int sim_slot = action_visit_count % nSimulation;

        if (is_last_shot) {
            sim_slot = current_node->AllocateNextChildIndex(action);
        }

        // On the last shot every descent requests a new child, so the lookup isn't
        // needed; it would also race with AllocateNextChildIndex resizing the vector.
        UctNode* next_node = is_last_shot ? nullptr : current_node->GetChild(std::make_pair(action, sim_slot));


        if (!(next_node) || (action_visit_count < expand_threshold) || is_last_shot) {
            auto const start_sim = profile::Now();
            queue_create_child_[k] = current_node;
            queue_create_child_index_[k] = std::make_pair(action, sim_slot);
            flag_create_child_[k] = true;
            // Before the simulation, which is most of a descent: other workers
            // must see this path as taken for all of that time.
            updateCount(current_node, queue_create_child_index_[k], virtual_loss);
            SimulateMove(current_node, queue_create_child_index_[k], k);
            profile::Count(g_search_profile.sim_calls);
            profile::AddSince(g_search_profile.simulate_ns, start_sim);

        } else {
            
            if (next_node->GetEvaluated()) result = next_node->GetValue();

            if (next_node->GetEvaluated() & (next_node->GetGameState().shot > 0)) {
                auto const start_recurse = profile::Now();
                result = search(next_node, k);
                profile::Count(g_search_profile.recurse_calls);
                profile::AddSince(g_search_profile.recurse_ns, start_recurse);
            }
        }
    }

    profile::AddSince(g_search_profile.total_ns, start_total);
    return result;
}


void Skip::updateNodes()
{
    for (auto& node: queue_evaluate_) {
        search_backup::BackupLeaf(node);
    }
}


void Skip::updateCount(UctNode* node, std::pair<int, int> indices, int count)
{
    search_backup::AddVirtualVisits(node, indices, count, team_);
}


void Skip::SimulateMove(UctNode* current_node, std::pair<int, int> indices, int k)
{
    auto const start_setup = profile::Now();
    auto temp_move = moves::Move(PixelToShot(indices.first));

    temp_game_states_[k] = current_node->GetGameState();

    int sim_index = 0;
    if (omp_in_parallel()) {
        sim_index = omp_get_thread_num();
    } else if (k >= 0) {
        sim_index = k;
    }
    if (simulator_pool_size_ > 0) {
        sim_index %= simulator_pool_size_;
    }

    int player_index = temp_game_states_[k].shot / 4;
    dc::players::IPlayer* current_player = nullptr;
    if (sim_index >= 0 && sim_index < static_cast<int>(players_pool_.size())) {
        current_player = players_pool_[sim_index][player_index].get();
    }
    if (!current_player) {
        current_player = players_[player_index].get();
    }
    if (!current_player) {
        return;
    }

    auto& sim = (sim_index >= 0 && sim_index < nLoop && simulators_[sim_index])
        ? *simulators_[sim_index]
        : *simulator_;

    profile::AddSince(g_search_profile.simulate_setup_ns, start_setup);

    auto const start_apply = profile::Now();

    ApplyMove(
        game_rule_,
        game_setting_,
        sim,
        *current_player,
        temp_game_states_[k],
        temp_move,
        std::chrono::milliseconds(0)
    );

    profile::AddSince(g_search_profile.apply_move_ns, start_apply);

}


std::pair<torch::Tensor, std::vector<float>> Skip::EvaluateGameState(std::vector<GameState> game_states, GameSetting game_setting)
{
    torch::NoGradGuard no_grad; 
   
    auto start = std::chrono::system_clock::now();
    auto now = std::chrono::system_clock::now();

    ModelInput model_input = GameStateToInput(game_states, game_setting, device_, dtype_);
    now = std::chrono::system_clock::now();
    if (PerfLog()) {
        std::cout << "Evaluate: " << std::chrono::duration_cast<std::chrono::milliseconds>(now - start).count() << " msec" << std::endl;
    }

    auto outputs = module_.forward(model_input.inputs).toTuple();
    now = std::chrono::system_clock::now();
    if (PerfLog()) {
        std::cout << "Evaluate: " << std::chrono::duration_cast<std::chrono::milliseconds>(now - start).count() << " msec" << std::endl;
    }

    int size = static_cast<int>(game_states.size());

    // Softmax in float on the device: bf16 on the CPU is slow and rounds close moves to ties.
    auto policy = F::softmax(outputs->elements()[0].toTensor().to(torch::kFloat).reshape({size, policy_weight * policy_width * policy_rotation}), 1)
                      .to(torch::kCPU).contiguous();

    torch::Tensor score_prob = F::softmax(outputs->elements()[1].toTensor().to(torch::kFloat), 1).to(torch::kCPU).contiguous();
    float const* score_prob_data = score_prob.data_ptr<float>();
    int const score_stride = static_cast<int>(score_prob.size(1));
    std::vector<float> win_prob(size, 0);

    for (auto n=0; n < size; ++n){
        win_prob[n] = search_backup::WinProbability(game_states[n], team_, model_input.score[n], model_input.end[n],
                                                    score_prob_data + n * score_stride, kShotPerEnd_,
                                                    game_setting_.max_end, win_table_);
    }
    now = std::chrono::system_clock::now();
    if (PerfLog()) {
        std::cout << "Evaluate: " << std::chrono::duration_cast<std::chrono::milliseconds>(now - start).count() << " msec" << std::endl;
    }

    return std::make_pair(policy, win_prob);
}


dc::moves::Move Skip::command(dc::GameState const& game_state)
{
    // TODO AIを作る際はここを編集してください
    auto start = std::chrono::system_clock::now();

    // The previous shot's cleanup normally finished during the opponent's turn.
    if (cleanup_.valid()) cleanup_.get();

    // This shot's search time, from the clock left and the shots still to play on
    // it: the standard ends share one clock, the extra ends another.
    int const end = static_cast<int>(game_state.end);
    int const max_end = static_cast<int>(game_setting_.max_end);
    int const per_end = static_cast<int>(kShotPerEnd_);
    bool const extra_end = end >= max_end;
    int const shots_left = (extra_end ? 0 : (max_end - end - 1) * per_end) + per_end - game_state.shot / 2;
    auto const limit = shot_budget_.Next(
        std::chrono::duration_cast<ShotBudget::Duration>(game_state.thinking_time_remaining[team_]),
        shots_left, extra_end ? 1 : 0);
    if (Verbose()) {
        std::cout << "Search budget: " << std::chrono::duration_cast<std::chrono::milliseconds>(limit).count()
                  << " msec (" << shots_left << " shots left, overhead "
                  << std::chrono::duration_cast<std::chrono::milliseconds>(shot_budget_.Overhead()).count()
                  << " msec)" << std::endl;
    }

    // A search that failed on the previous shot may have left these set.
    queue_evaluate_.clear();
    flag_create_child_.fill(false);
    std::fill(root_explore_visits_.begin(), root_explore_visits_.end(), 0);

    dc::GameState current_game_state = game_state;

    // Self-play: the opening shots of an end explore wide, only the draws while
    // the sheet is empty.
    bool opening = false;
    if constexpr (kSelfPlayBuild) {
        opening = game_state.shot < options_.opening_shots;
    }
    std::vector<int> const& opening_actions = EmptySheet(game_state) ? draw_actions_ : legal_actions_;
    bool const wide_explore = opening && options_.opening_explore_rate > 0.f;
    explore_rate_ = wide_explore ? options_.opening_explore_rate : root_explore_rate;
    explore_actions_ = wide_explore ? &opening_actions : &legal_actions_;

    torch::NoGradGuard no_grad; 

    // 現在の局面を評価
    auto policy_value = EvaluateGameState({current_game_state}, game_setting_);


    // root node
    std::unique_ptr<UctNode> root_node(new UctNode());
    root_node->SetGameState(current_game_state);
    {
        float const* prior = policy_value.first.data_ptr<float>();
        root_prior_.assign(prior, prior + search_policy::kNumActions);
        std::vector<float> root_policy = root_prior_;
        if constexpr (kSelfPlayBuild) {
            search_policy::MixDirichletNoise(root_policy, legal_actions_, options_.dirichlet_alpha,
                                             options_.dirichlet_epsilon, noise_gen_);
        }
        root_node->SetEvaluatedResults(root_policy.data(), policy_value.second[0]);
    }
    // The CPU and the GPU work at the same time: while workers search, the batch
    // from the previous iteration is being evaluated. Its children join the tree
    // when the results arrive, and until then their virtual loss keeps the path
    // marked as taken.
    struct PendingChild {
        UctNode* parent;
        std::pair<int, int> indices;
        dc::GameState state;
    };
    std::vector<PendingChild> pending;
    std::future<std::pair<torch::Tensor, std::vector<float>>> pending_result;
    // If the search throws, don't return while the worker still evaluates this
    // shot's batch (a std::async future used to wait in its destructor).
    struct WaitPending {
        std::future<std::pair<torch::Tensor, std::vector<float>>>& result;
        ~WaitPending() { if (result.valid()) result.wait(); }
    } wait_pending{pending_result};

    auto finish_pending = [&]() {
        if (!pending_result.valid()) return;
        auto policy_value = pending_result.get();
        float const* policy_data = policy_value.first.data_ptr<float>();
        int const policy_stride = static_cast<int>(policy_value.first.size(1));
        for (size_t i = 0; i < pending.size(); ++i) {
            auto const& child = pending[i];
            updateCount(child.parent, child.indices, -1*virtual_loss);
            child.parent->CreateChild(child.indices);
            auto* node = child.parent->GetChild(child.indices);
            node->SetGameState(child.state);
            node->SetEvaluatedResults(policy_data + i * policy_stride, policy_value.second[i]);
            queue_evaluate_.push_back(node);
        }
        updateNodes();
        queue_evaluate_.clear();
        pending.clear();
    };

    int nthreads = ResolveClientThreads();
    if (nthreads < 1) nthreads = omp_get_max_threads();
    // Any tensor op in a worker must stay on that worker: with ATen threads inside
    // each OpenMP thread we'd get N^2 threads for N cores.
    at::set_num_threads(1);
    struct RestoreThreads {
        int count;
        ~RestoreThreads() { at::set_num_threads(count); }
    } restore_threads{nthreads};

    int count = 0;
    auto now = std::chrono::system_clock::now();
    auto a = std::chrono::system_clock::now();
    auto b = std::chrono::system_clock::now();
    int iterations = 0;
    auto elapsed = [&]() { return std::chrono::duration_cast<SearchClock::Duration>(now - start); };
    while (search_clock_.StartNext(elapsed(), limit, iterations)) {
        auto const iteration_start = std::chrono::system_clock::now();
        if constexpr (kDiagnosticsBuild) {
            if (PerfLog()) {
                ResetSearchProfile();
                ResetApplyMoveProfile();
            }
        }
        a = std::chrono::system_clock::now();
        {
            std::atomic<int> next_i(0);
            // Children simulated this iteration. Only nBatchSize of them can be
            // evaluated, so stop handing out descents once that many exist.
            std::atomic<int> children_created(0);
            // An exception must not leave the parallel region (that would
            // terminate the process): keep the first one and rethrow it after.
            std::exception_ptr search_error;
            std::mutex search_error_mutex;
            std::atomic<bool> search_failed(false);

            #pragma omp parallel num_threads(nthreads)
            {
                try {
                    while (true) {
                        if (search_failed.load()) break;
                        if (children_created.load(std::memory_order_relaxed) >= nBatchSize) break;
                        int i = next_i.fetch_add(1);
                        if (i >= nLoop) break;
                        search(root_node.get(), i);

                        if (flag_create_child_[i]) {
                            children_created.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lock(search_error_mutex);
                    if (!search_error) search_error = std::current_exception();
                    search_failed.store(true);
                }
            } // end parallel region

            if (search_error) std::rethrow_exception(search_error);
        }
        b = std::chrono::system_clock::now();
        if constexpr (kDiagnosticsBuild) {
            if (PerfLog()) {
                std::cout << "Search: " << std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count() << " msec" << "\n";
                PrintSearchProfile();
                PrintApplyMoveProfile();
            }
        }
        

        // Bring the previous batch into the tree, then queue this iteration's children.
        a = std::chrono::system_clock::now();
        finish_pending();
        b = std::chrono::system_clock::now();
        if (PerfLog()) {
            std::cout << "Wait: " << std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count() << " msec" << "\n";
        }

        std::vector<dc::GameState> batch_states;
        for (auto i = 0; i < nLoop; ++i) {
            if (!flag_create_child_[i]) continue;
            flag_create_child_[i] = false;
            if (static_cast<int>(pending.size()) < nBatchSize) {
                pending.push_back({queue_create_child_[i], queue_create_child_index_[i], temp_game_states_[i]});
                // Its leaf will be backed up, which adds a visit to root_action_[i].
                if constexpr (kSelfPlayBuild || kDiagnosticsBuild) {
                    if (root_explored_[i]) ++root_explore_visits_[root_action_[i]];
                }
                batch_states.push_back(temp_game_states_[i]);
            } else {
                updateCount(queue_create_child_[i], queue_create_child_index_[i], -1*virtual_loss);
            }
        }

        count += static_cast<int>(batch_states.size());
        pending_result = eval_worker_.Submit([this, states = std::move(batch_states)]() {
            return EvaluateGameState(states, game_setting_);
        });

        now = std::chrono::system_clock::now();
        search_clock_.RecordIteration(std::chrono::duration_cast<SearchClock::Duration>(now - iteration_start));
        ++iterations;
    }
    {
        auto const wait_start = std::chrono::system_clock::now();
        finish_pending();
        auto const searched = std::chrono::system_clock::now();
        search_clock_.RecordFinalWait(std::chrono::duration_cast<SearchClock::Duration>(searched - wait_start));
        shot_budget_.Finished(std::chrono::duration_cast<ShotBudget::Duration>(searched - start));
    }

    auto msec = std::chrono::duration_cast<std::chrono::milliseconds>(now - start).count();
    std::cout << count << "  " << root_node->GetVisitCount() << " simulations in " << msec << " msec" << std::endl;


    // The highest mean win rate among well-tested moves, as dlshogi does: a move
    // needs config::min_visit_fraction of the root's visits and min_visit_ratio
    // of the most-visited move's, so a move can't win on a few lucky outcomes.
    int best_id = search_policy::FinalMove(root_node->ChildVisits(), root_node->ChildSums(), legal_actions_);
    if (best_id < 0) {
        // Nothing was searched: play the network's favourite legal shot.
        auto const& prior = root_prior_;
        best_id = *std::max_element(legal_actions_.begin(), legal_actions_.end(),
                                    [&](int a, int b) { return prior[a] < prior[b]; });
    }
    // Self-play: early in the end, sometimes another well-tested move nearly as good.
    int pixel_id = best_id;
    if constexpr (kSelfPlayBuild) {
        int const wide = opening
            ? search_policy::SampleWideMove(root_node->ChildVisits(), root_node->ChildSums(), legal_actions_,
                                            opening_actions, options_.opening_min_visits,
                                            options_.opening_max_drop, noise_gen_)
            : -1;
        if (wide >= 0) {
            pixel_id = wide;
        } else if (options_.temperature > 0.f && current_game_state.shot < options_.temperature_shots) {
            int const sampled = search_policy::SampleFinalMove(
                root_node->ChildVisits(), root_node->ChildSums(), root_explore_visits_, legal_actions_,
                options_.temperature, options_.temperature_max_drop, noise_gen_);
            if (sampled >= 0) pixel_id = sampled;
        }
    }

    if constexpr (kSelfPlayBuild || kDiagnosticsBuild) {
        if (Verbose() || Recording()) {
            ReportSearch(*root_node, policy_value.second[0], pixel_id, best_id, count, msec);
        }
    }

    // Off the clock: free the tree and clear the GPU cache once the move is sent.
    cleanup_ = cleanup_worker_.Submit([tree = std::move(root_node), cuda = device_.is_cuda()]() mutable {
        tree.reset();
        if (cuda) at::accelerator::emptyCache();
    });

    return dc::moves::Move(PixelToShot(pixel_id));
}

void Skip::ReportSearch(UctNode& root, float root_value, int action, int best_action, int evaluations, long long msec)
{
    // Compiled only where something can call it, so the limited client links
    // neither the root statistics nor the recorder.
    if constexpr (kSelfPlayBuild || kDiagnosticsBuild) {
        auto stats = CollectRootStats(root.ChildVisits(), root.ChildSums(), root_prior_, root_explore_visits_);

        long long visits = 0;
        long long explore_visits = 0;
        double sum = 0.;
        for (auto const& s : stats) {
            visits += s.visits;
            explore_visits += s.explore_visits;
            sum += static_cast<double>(s.mean_value) * s.visits;
        }
        float const search_value = visits > 0 ? static_cast<float>(sum / visits) : root_value;

        if (Verbose()) {
            constexpr int kTop = 10;
            std::ostringstream os;
            os << std::fixed << std::setprecision(3)
               << "Root: value " << root_value << " (network) " << search_value << " (search), "
               << visits << " root visits, " << explore_visits << " forced\n"
               << "  action  visits  forced   mean  prior   speed   spin  angle\n";
            for (int i = 0; i < std::min(kTop, static_cast<int>(stats.size())); ++i) {
                auto const& s = stats[i];
                auto const shot = PixelToShot(s.action);
                os << (s.action == action ? "* " : "  ")
                   << std::setw(6) << s.action << std::setw(8) << s.visits << std::setw(8) << s.explore_visits
                   << std::setw(7) << s.mean_value << std::setw(7) << s.prior
                   << std::setw(8) << shot.translational_velocity << std::setw(7) << shot.angular_velocity
                   << std::setw(7) << shot.release_angle << "\n";
            }
            // The chosen shot may not be among the most visited (FinalMove picks by value).
            auto const chosen = std::find_if(stats.begin(), stats.end(),
                                             [action](RootActionStats const& s) { return s.action == action; });
            if (chosen == stats.end()) {
                os << "* " << std::setw(6) << action << " (not searched: the network's choice)\n";
            } else if (chosen - stats.begin() >= kTop) {
                os << "* " << std::setw(6) << action << std::setw(8) << chosen->visits << std::setw(8)
                   << chosen->explore_visits << std::setw(7) << chosen->mean_value << std::setw(7) << chosen->prior
                   << "  (rank " << (chosen - stats.begin() + 1) << ")\n";
            }
            std::cout << os.str() << std::flush;
        }

#ifdef DIGITALCURLING_CLIENT_SELFPLAY
        if (recorder_) {
            SearchRecord record;
            record.match_id = options_.match_id;
            record.build_id = options_.build_id;
            record.team = team_;
            record.model = LoadedModelIdentity();
            record.state = root.GetGameState();
            record.root_value = root_value;
            record.search_value = search_value;
            record.actions = std::move(stats);
            record.chosen_action = action;
            record.best_action = best_action;
            record.shot = PixelToShot(action);
            record.evaluations = evaluations;
            record.time_ms = msec;
            record.dirichlet_epsilon = options_.dirichlet_epsilon;
            record.dirichlet_alpha = options_.dirichlet_alpha;
            record.temperature = options_.temperature;
            record.temperature_shots = options_.temperature_shots;
            record.temperature_max_drop = options_.temperature_max_drop;
            record.opening_shots = options_.opening_shots;
            record.opening_explore_rate = options_.opening_explore_rate;
            record.opening_min_visits = options_.opening_min_visits;
            record.opening_max_drop = options_.opening_max_drop;
            recorder_->Write(std::move(record));
        }
#else
        (void)best_action;
#endif
    } else {
        (void)root; (void)root_value; (void)action; (void)best_action; (void)evaluations; (void)msec;
    }
}

} // namespace digitalcurling::client
