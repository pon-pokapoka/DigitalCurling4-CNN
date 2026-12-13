// Copyright (c) 2026 Takehiro Yoshioka
// SPDX-License-Identifier: MIT

// Which optional features this build has, from the CMake switches
// DIGITALCURLING_CLIENT_SELFPLAY and DIGITALCURLING_CLIENT_DIAGNOSTICS (both off
// by default: the limited client, for tournaments and releases).
//
// Code uses these with `if constexpr`, so a feature that is off is compiled out,
// yet still checked by the compiler in every build. Use #ifdef only where
// `if constexpr` can't work: a member or type that exists in one build only
// (Skip::recorder_, profile::TimePoint), or a function the other build must not
// define (the ApplyMove perf log). `if constexpr` outside a template still
// type-checks the branch it discards.

#ifndef BUILD_FEATURES_HPP
#define BUILD_FEATURES_HPP

namespace digitalcurling::client {

// Self-play: exploration (Dirichlet noise, temperature sampling), search records
// and the full team name.
#ifdef DIGITALCURLING_CLIENT_SELFPLAY
inline constexpr bool kSelfPlayBuild = true;
#else
inline constexpr bool kSelfPlayBuild = false;
#endif

// Diagnostics: verbose search summaries, the per-batch perf log and the
// profiling timers behind it.
#ifdef DIGITALCURLING_CLIENT_DIAGNOSTICS
inline constexpr bool kDiagnosticsBuild = true;
#else
inline constexpr bool kDiagnosticsBuild = false;
#endif

} // namespace digitalcurling::client

#endif // BUILD_FEATURES_HPP
