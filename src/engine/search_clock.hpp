// Copyright (c) 2026 Takehiro Yoshioka
// SPDX-License-Identifier: MIT

// How long each search may run, and when it stops.
//
// SearchClock: checking the elapsed time only between iterations ends every
// search part of an iteration past its limit, and then the batch still
// on the GPU is waited for: a fixed overrun per shot, which matters little in a
// long search but is a large share of a short one. Instead, another iteration
// starts only if it is expected to finish, final wait included, within the
// limit; the time saved stays on the clock for the last ends.

#ifndef SEARCH_CLOCK_HPP
#define SEARCH_CLOCK_HPP

#include <chrono>

namespace digitalcurling::client {

class SearchClock {
public:
    using Duration = std::chrono::nanoseconds;

    // Whether to start another iteration, `elapsed` into a shot with `limit`.
    // A shot always gets at least one iteration.
    bool StartNext(Duration elapsed, Duration limit, int iterations_done) const
    {
        if (iterations_done == 0) return true;
        return elapsed + iteration_ + final_wait_ < limit;
    }

    // Lengths measured by the search: one loop iteration, and the wait for the
    // last batch after the loop. Running means kept across shots, so the first
    // shot of a game behaves like the plain elapsed-time check.
    void RecordIteration(Duration d) { Update(iteration_, d); }
    void RecordFinalWait(Duration d) { Update(final_wait_, d); }

    Duration ExpectedIteration() const { return iteration_; }
    Duration ExpectedFinalWait() const { return final_wait_; }

private:
    // Exponential moving average; the first measurement replaces the zero start.
    static void Update(Duration& mean, Duration d)
    {
        mean = mean == Duration::zero() ? d : Duration(mean.count() - mean.count() / 8 + d.count() / 8);
    }

    Duration iteration_ = Duration::zero();
    Duration final_wait_ = Duration::zero();
};

// How long each shot may search, from the clock the server reports. The server
// charges a shot from when it stored the previous state to when it receives the
// move, so besides the search it pays for the server's own work, the network
// and the client's work outside the search: the overhead, measured each shot as
// the clock it lost minus the search's own time. Each shot then gets an equal
// share of what is left, less the overhead and a margin; a shot that ran long
// is made up by the ones after it. A reserve is never shared out: nothing comes
// after the last shot to make up for its overhead running long.
class ShotBudget {
public:
    using Duration = std::chrono::nanoseconds;

    // Overhead assumed until the first measurement.
    static constexpr Duration kInitialOverhead = std::chrono::milliseconds(250);
    // Left on the clock at the end, for an overhead above its mean on the last
    // shots (at 43.8 s per team the overhead's p90 is about 60 ms above its median).
    static constexpr Duration kReserve = std::chrono::milliseconds(300);

    // The search time for this shot, `remaining` on the clock with `shots_left`
    // shots of this team to play on it (this one included). `clock` names the
    // clock (0: standard ends, 1: extra ends), so no overhead is measured across
    // a switch. Never negative.
    Duration Next(Duration remaining, int shots_left, int clock)
    {
        if (has_previous_ && clock == previous_clock_) {
            Duration const sample = previous_remaining_ - remaining - previous_search_;
            if (sample >= Duration::zero()) {
                overhead_ = measured_ ? Duration(overhead_.count() - overhead_.count() / 4 + sample.count() / 4)
                                      : sample;
                measured_ = true;
            }
        }
        has_previous_ = false;
        previous_remaining_ = remaining;
        previous_clock_ = clock;

        if (shots_left < 1) shots_left = 1;
        Duration const share = (remaining - kReserve) / shots_left;
        Duration const budget = share - overhead_ - Margin(share);
        return budget > Duration::zero() ? budget : Duration::zero();
    }

    // The search time this shot took (from the start of the shot until the
    // search ended), measured by the caller.
    void Finished(Duration search)
    {
        previous_search_ = search;
        has_previous_ = true;
    }

    Duration Overhead() const { return overhead_; }

private:
    // 5 ms and 2% of the shot's share: room for the variation of the overhead.
    static Duration Margin(Duration share) { return std::chrono::milliseconds(5) + share / 50; }

    Duration overhead_ = kInitialOverhead;
    bool measured_ = false;
    bool has_previous_ = false;
    Duration previous_remaining_ = Duration::zero();
    Duration previous_search_ = Duration::zero();
    int previous_clock_ = 0;
};

}  // namespace digitalcurling::client

#endif  // SEARCH_CLOCK_HPP
