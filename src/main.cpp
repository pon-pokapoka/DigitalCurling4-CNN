// Copyright (c) 2022-2026 UEC Takeshi Ito Laboratory
// SPDX-License-Identifier: Unlicense

#include <memory>
#include <iostream>
#include <string>
#include <string_view>
#include <CLI/CLI.hpp>
#include "digitalcurling/client/client_factory.hpp"
#include "digitalcurling/client/client_base.hpp"
#include "digitalcurling/client/i_thinking_engine.hpp"
#include "engine/build_features.hpp"
#include "build_id.hpp"
#include "engine/engine_options.hpp"

#ifdef DIGITALCURLING_CLIENT_USE_LOADER
    #include <digitalcurling/plugins/plugin_manager.hpp>
#endif

using namespace digitalcurling::client;

std::unique_ptr<IFactoryCreator> CreateFactoryCreator();
std::unique_ptr<IThinkingEngine> CreateThinkingEngine(EngineOptions options);
ClientConnectSetting::Callback GetCallback();

// --- Main function ---
constexpr std::string_view CLIENT_NAME = DIGITALCURLING_CLIENT_NAME;
constexpr std::string_view PROGRESS_HEADER = "Game in progress...";

int main(int argc, char const* argv[])
{
    /* Command line arguments */
    // The version identifies a release even where the build ID is "unknown"
    // (a build from a source download has no git history).
    const std::string app_text = "Digital Curling Client: " + std::string(CLIENT_NAME)
        + " " + DIGITALCURLING_CLIENT_VERSION_STRING
        + " (build " + DIGITALCURLING_CLIENT_BUILD_ID
        + (kSelfPlayBuild ? ", self-play" : "")
        + (kDiagnosticsBuild ? ", diagnostics" : "")
        + ")";

    CLI::App app{app_text};
    app.set_version_flag("-v,--version",
        app_text + "\n"
        "Library Version: " + digitalcurling::LibraryVersion.ToString()
    );

    bool is_debug, is_enable_console;
    app.add_flag("-d,--debug", is_debug, "Enable debug mode")->default_val(false)->force_callback();
    app.add_flag("-c,--console", is_enable_console, "Enable console input")->default_val(false)->force_callback();

    std::string host, id, auth_id, auth_pw;
    int team_idx;
    // Each option can also come from an environment variable; a command-line flag
    // wins. DC_AUTH_PW keeps the password out of the process's command line.
    app.add_option("--host", host, "The URL of the server to connect to")->default_str("")->envname("DC_HOST");
    app.add_option("--id", id, "The game/competition ID")->default_str("")->envname("DC_MATCH_ID");
    app.add_option("--team", team_idx, "The team index (0 or 1)")->default_val(0)->check(CLI::Range(0,1))->force_callback()->envname("DC_TEAM");
    app.add_option("--auth-id", auth_id, "The authentication ID")->default_str("user")->force_callback()->envname("DC_AUTH_ID");
    app.add_option("--auth-pw", auth_pw, "The authentication password")->default_str("password")->force_callback()->envname("DC_AUTH_PW");

    // Optional features, each off by default and only in a build that has it
    // (build_features.hpp): without the build switch nothing can turn them on.
    // A flag's variable takes 1 or true.
    EngineOptions engine_options;
    std::string record_dir;
    if constexpr (kDiagnosticsBuild) {
        app.add_flag("--verbose", engine_options.verbose,
            "Print the most-visited shots of each search, with their visits, values and priors")->envname("DC_VERBOSE");
        app.add_flag("--perf-log", engine_options.perf_log,
            "Print the search loop's timings every batch (for profiling)")->envname("DC_PERF_LOG");
    }
    if constexpr (kSelfPlayBuild) {
        app.add_option("--record-dir", record_dir,
            "Write each search's root visit counts and values to this directory, one JSON Lines file per match and team")
            ->envname("DC_RECORD_DIR");
        app.add_option("--dirichlet-epsilon", engine_options.dirichlet_epsilon,
            "Self-play: weight of the Dirichlet noise mixed into the root prior of every search (0: off)")
            ->check(CLI::Range(0.f, 1.f))->envname("DC_DIRICHLET_EPSILON");
        app.add_option("--dirichlet-alpha", engine_options.dirichlet_alpha,
            "Self-play: concentration of that noise; smaller puts it on fewer shots")
            ->check(CLI::PositiveNumber)->envname("DC_DIRICHLET_ALPHA");
        app.add_option("--temperature", engine_options.temperature,
            "Self-play: sample the move from the search's visits at this temperature (0: off, always the best)")
            ->check(CLI::NonNegativeNumber)->envname("DC_TEMPERATURE");
        app.add_option("--temperature-shots", engine_options.temperature_shots,
            "Self-play: sample only on the first this many shots of each end")
            ->check(CLI::Range(0, 16))->envname("DC_TEMPERATURE_SHOTS");
        app.add_option("--temperature-max-drop", engine_options.temperature_max_drop,
            "Self-play: sample only among moves at most this much win probability below the best")
            ->check(CLI::Range(0.f, 1.f))->envname("DC_TEMPERATURE_MAX_DROP");
        app.add_option("--opening-shots", engine_options.opening_shots,
            "Self-play: explore the first this many shots of each end wide (0: off)")
            ->check(CLI::Range(0, 16))->envname("DC_OPENING_SHOTS");
        app.add_option("--opening-explore-rate", engine_options.opening_explore_rate,
            "Self-play: on those shots, the share of root visits forced onto the least-visited legal shot, "
            "draw-speed only on an empty sheet (0: the usual root exploration)")
            ->check(CLI::Range(0.f, 1.f))->envname("DC_OPENING_EXPLORE_RATE");
        app.add_option("--opening-min-visits", engine_options.opening_min_visits,
            "Self-play: play those shots uniformly among the shots with at least this many visits (0: off)")
            ->check(CLI::NonNegativeNumber)->envname("DC_OPENING_MIN_VISITS");
        app.add_option("--opening-max-drop", engine_options.opening_max_drop,
            "Self-play: and at most this much win probability below the best")
            ->check(CLI::Range(0.f, 1.f))->envname("DC_OPENING_MAX_DROP");
    }

#ifdef DIGITALCURLING_CLIENT_USE_LOADER
    std::string plugin_dir;
    app.add_option("--plugin-dir", plugin_dir, "The directory to load plugins from")->check(CLI::ExistingDirectory);
#endif

    CLI11_PARSE(app, argc, argv);

    if (host.empty() || id.empty()) {
        if (is_enable_console) {
            if (host.empty()) {
                id = "";
                std::cout << "Enter host: ";
                std::getline(std::cin, host);
            }
            if (id.empty()) {
                std::cout << "Enter ID: ";
                std::getline(std::cin, id);
            }
        } else {
            std::cerr << "[Error] Host and ID must be specified." << std::endl;
            std::cerr << app.help() << std::endl;
            return 1;
        }
    }

    engine_options.record_dir = record_dir;
    engine_options.match_id = id;
    engine_options.build_id = DIGITALCURLING_CLIENT_BUILD_ID;

    std::cout << "\n" << app_text << "\n" << std::endl;
    if (is_debug) {
        std::cout << "[Debug] Debug mode enabled." << std::endl;
    }

#ifdef DIGITALCURLING_CLIENT_USE_LOADER
    /* Load plugins */
    std::cout << "Loading plugins ... ";

    std::string player_plugins = "", simulator_plugins = "";
    int loaded = 0;

    // check static loaded plugins
    auto manager = &digitalcurling::plugins::PluginManager::GetInstance();
    auto ids = manager->GetLoadedPlugins();
    for (const auto& id : ids) {
        if (id.type == digitalcurling::plugins::PluginType::player) {
            if (!player_plugins.empty()) player_plugins += ", ";
            player_plugins += id.name + "(static)";
        } else if (id.type == digitalcurling::plugins::PluginType::simulator) {
            if (!simulator_plugins.empty()) simulator_plugins += ", ";
            simulator_plugins += id.name + "(static)";
        }
        loaded++;
    }

    // load file from plugin_dir
    if (app.count("--plugin-dir") > 0 ||
        (std::filesystem::exists((plugin_dir = "./plugins")) && std::filesystem::is_directory(plugin_dir))) {
        for (const auto& entry : std::filesystem::directory_iterator(plugin_dir)) {
            if (entry.is_regular_file()) {
                try {
                    auto result = manager->LoadPlugin(entry.path(), false);
                    if (result.has_value()) {
                        if (result->type == digitalcurling::plugins::PluginType::player) {
                            if (!player_plugins.empty()) player_plugins += ", ";
                            player_plugins += result->name;
                        } else if (result->type == digitalcurling::plugins::PluginType::simulator) {
                            if (!simulator_plugins.empty()) simulator_plugins += ", ";
                            simulator_plugins += result->name;
                        }
                        loaded++;
                    }
                } catch (const std::exception& e) {
                    std::cerr << "[Error] Failed to load plugin from " << entry.path() << ": " << e.what() << std::endl;
                }
            }
        }
    }

    if (loaded == 0) {
        std::cout << "ERROR" << std::endl;
        std::cerr << "[Error] No plugins loaded. The client cannot function properly." << std::endl;
        return 1;
    }

    std::cout << "OK" << std::endl;
    std::cout << "[Plugins Info]\n"
        << "  Player Plugins: " << (player_plugins.empty() ? "None" : player_plugins) << "\n"
        << "  Simulator Plugins: " << (simulator_plugins.empty() ? "None" : simulator_plugins) << "\n"
        << std::endl;
#endif

    std::unique_ptr<ClientBase> client;
    try {
        std::cout << "Creating client ... ";
        std::unique_ptr<IFactoryCreator> factory_creator = CreateFactoryCreator();
        std::unique_ptr<IThinkingEngine> engine = CreateThinkingEngine(std::move(engine_options));
        client = ClientFactory::CreateClient(host, id, std::move(engine), std::move(factory_creator));
        std::cout << "OK" << std::endl;

        std::cout << "Joining game ... ";
        auto team = client->JoinGame(static_cast<digitalcurling::Team>(team_idx), auth_id, auth_pw);
        std::cout << "OK\n\n[Game Info]\n"
            << "  Host: " << host << "\n"
            << "  Game ID: " << id << "\n"
            << "  Team: " << digitalcurling::ToString(team) << "\n"
            << std::endl;

        std::cout << "Connecting to server ... ";

        auto update_log = [](StateUpdateEventData const& event_data) {
            printf(
                "\033[1A\033[%zdG\033[K (end %d, shot %d)",
                PROGRESS_HEADER.size() + 1,
                event_data.game_state.end + 1,
                event_data.total_shot_number
            );
            std::cout << std::endl;
        };

        ClientConnectSetting setting;
        auto user_callback = GetCallback();
        setting.callback = {
            [&user_callback]() { // on_connected
                std::cout << "OK\n" << PROGRESS_HEADER << " (end 1, shot 0)" << std::endl;
                if (user_callback.on_connected) user_callback.on_connected();
            },
            [&user_callback, &update_log](StateUpdateEventData const& event_data) { // on_latest_state_update
                update_log(event_data);
                if (user_callback.on_latest_state_update) user_callback.on_latest_state_update(event_data);
            },
            [&user_callback, &update_log](StateUpdateEventData const& event_data) { // on_state_update
                update_log(event_data);
                if (user_callback.on_state_update) user_callback.on_state_update(event_data);
            },
            [is_debug, &user_callback](std::runtime_error const& e) { // on_event_process_error
                std::cout << "[Error] " << e.what() << std::endl;
                if (user_callback.on_event_process_error && user_callback.on_event_process_error(e)) {
                    std::cout << PROGRESS_HEADER << std::endl;
                    return true;
                }
                return false;
            }
        };

        client->Connect(setting);
    } catch (const std::exception& e) {
        std::cerr << "[Error] " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
