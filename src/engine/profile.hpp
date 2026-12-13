// Copyright (c) 2026 Takehiro Yoshioka
// SPDX-License-Identifier: MIT

// Profiling timers for the perf log (--perf-log).
//
//     auto const t = profile::Now();
//     ...work...
//     profile::AddSince(counters.work_ns, t);
//     profile::Count(counters.calls);
//
// Without diagnostics (DIGITALCURLING_CLIENT_DIAGNOSTICS) TimePoint is an empty
// type and every function here is empty, so the timers are compiled out. With
// diagnostics they read the clock only while profiling is enabled, which the
// engine sets from --perf-log: otherwise each costs one read of a flag that
// never changes.

#ifndef PROFILE_HPP
#define PROFILE_HPP

#include <atomic>
#include <chrono>

namespace digitalcurling::client::profile {

inline std::atomic<bool>& EnabledFlag()
{
    static std::atomic<bool> enabled{false};
    return enabled;
}

// Two versions, as their types differ: `if constexpr` outside a template still
// type-checks the branch it discards, so it can't hold code for the other type.
#ifdef DIGITALCURLING_CLIENT_DIAGNOSTICS

using TimePoint = std::chrono::steady_clock::time_point;

inline void SetEnabled(bool enabled) { EnabledFlag().store(enabled, std::memory_order_relaxed); }
inline bool Enabled() { return EnabledFlag().load(std::memory_order_relaxed); }

inline TimePoint Now() { return Enabled() ? std::chrono::steady_clock::now() : TimePoint{}; }

// Adds the nanoseconds since `begin` to `total`.
inline void AddSince(std::atomic<long long>& total, TimePoint begin)
{
    if (!Enabled()) return;
    total.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - begin).count(),
                    std::memory_order_relaxed);
}

inline void Count(std::atomic<long long>& counter, long long n = 1)
{
    if (Enabled()) counter.fetch_add(n, std::memory_order_relaxed);
}

#else

struct TimePoint {};

inline void SetEnabled(bool) {}
inline bool Enabled() { return false; }
inline TimePoint Now() { return {}; }
inline void AddSince(std::atomic<long long>&, TimePoint) {}
inline void Count(std::atomic<long long>&, long long = 1) {}

#endif

} // namespace digitalcurling::client::profile

#endif // PROFILE_HPP
