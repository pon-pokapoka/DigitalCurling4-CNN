// Copyright (c) 2022-2026 UEC Takeshi Ito Laboratory
// Copyright (c) 2023-2026 Takehiro Yoshioka
// SPDX-License-Identifier: MIT

#include <iostream>
#include <thread>

#include "digitalcurling/client/client_helpers.hpp"
#include "cnn_engine.hpp"
#include "digitalcurling/digitalcurling.hpp"

namespace digitalcurling::client {

// --- CNNEngine ---
CNNEngine::CNNEngine(EngineOptions options)
    : IStandardThinkingEngine()
{
    skip_ = std::make_unique<Skip>(std::move(options));
}


std::vector<std::uint8_t> CNNEngine::OnInit(
    GameRule const& game_rule,
    GameSetting const& game_setting,
    std::unique_ptr<simulators::ISimulatorFactory> simulator,
    std::vector<std::unique_ptr<players::IPlayerFactory>> const& players
) {
    game_rule_ = game_rule;
    game_setting_ = game_setting;
    // store simulator and players for later initialization of curling-cnn
    simulator_factory_ = simulator->Clone();
    simulator_ = simulator->CreateSimulator();
    // save clones of player factories for forwarding to Skip::OnInit
    players_.clear();
    for (auto const& p : players) {
        players_.push_back(p ? p->Clone() : nullptr);
    }

    if (game_rule_.type == GameRuleType::kMixedDoubles) {
        kShotPerEnd = 5;
        return {0, 1};
    } else {
        kShotPerEnd = 8;
        return {0, 1, 2, 3};
    }

}

void CNNEngine::OnGameStart(
    Team const& team,
    std::vector<std::pair<GameState, std::optional<moves::Shot>>> states
) {
    team_ = team;
    std::array<size_t, 4> player_order{0,1,2,3};
    // A failure here propagates: without an initialised engine every turn would
    // be a fallback shot, so stopping with the error is better than playing on.
    std::vector<std::unique_ptr<dc::players::IPlayerFactory>> dc_players;
    for (auto const& p : players_) {
        dc_players.push_back(p ? p->Clone() : nullptr);
    }
    skip_->OnInit(team_, game_rule_, game_setting_, simulator_factory_->Clone(), std::move(dc_players), kShotPerEnd);
}

void CNNEngine::OnNextEnd(GameState const& game_state) {
    // Nothing to do
}

moves::Move CNNEngine::OnMyTurn(
    std::unique_ptr<players::IPlayerFactory> const& player_factory,
    GameState const& game_state,
    std::optional<moves::Shot> const& last_shot
) {
    // If curling-cnn is available and initialized, use it to decide the move
    if (skip_) {
        try {
                auto dc_move = skip_->command(game_state);
            if (std::holds_alternative<dc::moves::Shot>(dc_move)) {
                auto const& s = std::get<dc::moves::Shot>(dc_move);
                moves::Shot out(s.translational_velocity, s.angular_velocity, s.release_angle);
                return moves::Move(out);
            } else {
                // concede or other move: forward as concede
                return moves::Move(moves::Concede());
            }
        } catch (std::exception const& e) {
            std::cerr << "[Error] search failed, playing the fallback shot: " << e.what() << std::endl;
        } catch (...) {
            std::cerr << "[Error] search failed, playing the fallback shot: unknown exception" << std::endl;
        }
    }

    // fallback (simple default move)
    std::this_thread::sleep_for(std::chrono::microseconds(100));
    std::cout << "Shot decided (fallback)" << std::endl;
    return moves::Move(moves::Shot(2.4f, -1.57f, 1.6f));
}

void CNNEngine::OnOpponentTurn(GameState const& game_state,std::optional<moves::Shot> const& last_shot) {
    // Nothing to do
}

void CNNEngine::OnGameOver(GameState const& game_state) {
    // Nothing to do
}

} // namespace digitalcurling::client
