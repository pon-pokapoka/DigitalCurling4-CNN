// Copyright (c) 2023-2026 Takehiro Yoshioka
// SPDX-License-Identifier: MIT

#ifndef SKIP_HPP
#define SKIP_HPP

#include <random>
#include <vector>
#include <utility>

#include "config.hpp"
#include "uctnode.hpp"
#include "digitalcurling/digitalcurling.hpp"
#include "apply_move.hpp"
#include "utility.hpp"
#include "worker_thread.hpp"
#include "engine_options.hpp"
#include "search_record.hpp"
#include "build_features.hpp"
#include "search_clock.hpp"

namespace dc = digitalcurling;

using namespace config;

namespace digitalcurling::client {

class Skip
{
    public:
        explicit Skip(EngineOptions options = {});

        void OnInit(
            dc::Team const,
            GameRule const,
            dc::GameSetting const&,   
            std::unique_ptr<dc::simulators::ISimulatorFactory>,    
            std::vector<std::unique_ptr<dc::players::IPlayerFactory>> const&,
            int const
        );

        float search(UctNode*, int);

        void updateNodes();

        void updateCount(UctNode*, std::pair<int, int>, int);

        void SimulateMove(UctNode*, std::pair<int, int>, int);
        std::pair<torch::Tensor, std::vector<float>> EvaluateGameState(std::vector<dc::GameState>, dc::GameSetting);

        dc::moves::Move command(const dc::GameState&);

    private:
        dc::Team team_;
        torch::jit::script::Module module_;
        GameRule game_rule_;
        dc::GameSetting game_setting_;
        std::array<std::unique_ptr<dc::simulators::ISimulator>, nLoop> simulators_;
        std::unique_ptr<simulators::ISimulator> simulator_;
        std::array<std::unique_ptr<dc::players::IPlayer>, 4> players_;
        std::vector<std::array<std::unique_ptr<dc::players::IPlayer>, 4>> players_pool_;
        ShotBudget shot_budget_;   // how long each search may run (search_clock.hpp)
        SearchClock search_clock_; // when to stop it
        std::vector<std::vector<double>> win_table_;
        torch::Device device_;

        torch::ScalarType dtype_;

        std::vector<UctNode*> queue_evaluate_;

        std::array<UctNode*, nLoop> queue_create_child_;
        std::array<std::pair<int, int>, nLoop> queue_create_child_index_;
        std::array<bool, nLoop> flag_create_child_;

        std::array<dc::GameState, nLoop> temp_game_states_;
        int simulator_pool_size_;

        torch::Tensor legal_mask_; // legal shots, {1, policy size} bool
        std::vector<int> legal_actions_; // the same shots as indices, for the search loop

        int kShotPerEnd_;

        EngineOptions options_;
#ifdef DIGITALCURLING_CLIENT_SELFPLAY
        // A member can't be compiled out with `if constexpr`, so this is an #ifdef:
        // without it the limited client doesn't link the recorder at all.
        std::unique_ptr<SearchRecorder> recorder_; // set when options_.record_dir is
#endif

        // The optional features as this build and the options have them: always
        // false where the build leaves the feature out (build_features.hpp).
        bool Verbose() const
        {
            if constexpr (kDiagnosticsBuild) return options_.verbose; else return false;
        }
        bool PerfLog() const
        {
            if constexpr (kDiagnosticsBuild) return options_.perf_log; else return false;
        }
        bool Recording() const
        {
#ifdef DIGITALCURLING_CLIENT_SELFPLAY
            return recorder_ != nullptr;
#else
            return false;
#endif
        }

        // Per descent k: the root shot it took and whether forced exploration
        // chose it, so forced visits can be counted apart for the records, the
        // verbose summary and temperature sampling.
        std::array<int, nLoop> root_action_;
        std::array<bool, nLoop> root_explored_;
        std::vector<int> root_explore_visits_; // per action, this search

        // The network's root prior before any Dirichlet noise, for the records
        // (training targets are built on the network's own policy) and the summary.
        std::vector<float> root_prior_;
        std::mt19937 noise_gen_;

        // Verbose summary and the record of the search that chose `action`
        // (`best_action` unless temperature sampling picked another).
        void ReportSearch(UctNode& root, float root_value, int action, int best_action,
                          int evaluations, long long msec);

        // The network's output for a batch: the policy, {batch, actions} float on
        // the CPU, and each board's win probability for team_.
        using Evaluation = std::pair<torch::Tensor, std::vector<float>>;

        // A child simulated in one iteration, waiting for its batch's evaluation.
        struct PendingChild {
            UctNode* parent;
            std::pair<int, int> indices;
            dc::GameState state;
        };

        // The move to play (`action`) and the best move by value (`best`); they
        // differ only when self-play temperature sampling picks another.
        struct MoveChoice {
            int action;
            int best;
        };

        // Steps of command(), in the order it runs them.
        ShotBudget::Duration ShotTimeLimit(dc::GameState const& game_state);
        std::unique_ptr<UctNode> MakeRootNode(dc::GameState const& game_state, Evaluation const& evaluation);
        // One iteration's descents from the root, on nthreads OpenMP threads.
        void RunDescents(UctNode* root_node, int nthreads);
        // Moves the children simulated by the descents into `pending` (up to
        // nBatchSize; the rest give back their virtual loss) and returns their states.
        std::vector<dc::GameState> CollectBatch(std::vector<PendingChild>& pending);
        // Adds the evaluated `pending` children to the tree, backs them up and
        // clears `pending`.
        void AddEvaluatedChildren(std::vector<PendingChild>& pending, Evaluation const& evaluation);
        MoveChoice ChooseMove(UctNode const& root_node, int shot);

        // Evaluates the search's batches. Declared after the model and the other
        // members it uses, so it is joined before they are destroyed.
        WorkerThread eval_worker_;
        // Frees the last search's tree and empties the GPU cache after the move is
        // returned, so neither is on this team's clock; the next shot waits for it.
        WorkerThread cleanup_worker_;
        std::future<void> cleanup_;

};

} // namespace digitalcurling::client

#endif // SKIP_HPP
