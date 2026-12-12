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
        std::chrono::milliseconds limit_;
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
        std::unique_ptr<SearchRecorder> recorder_; // set when options_.record_dir is

        // Per descent k: the root shot it took and whether forced exploration
        // chose it, so forced visits can be counted apart for the records.
        std::array<int, nLoop> root_action_;
        std::array<bool, nLoop> root_explored_;
        std::vector<int> root_explore_visits_; // per action, this search

        // The network's root prior before any Dirichlet noise, for the records:
        // training targets are built on the network's own policy.
        std::vector<float> root_prior_;
        std::mt19937 noise_gen_;

        // Verbose summary and the record of the search that chose `action`
        // (`best_action` unless temperature sampling picked another).
        void ReportSearch(UctNode& root, float root_value, int action, int best_action,
                          int evaluations, long long msec);

        // Evaluates the search's batches. Declared last, so it is joined before
        // the model and the other members it uses are destroyed.
        WorkerThread eval_worker_;

};

} // namespace digitalcurling::client

#endif // SKIP_HPP
