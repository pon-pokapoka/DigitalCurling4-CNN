// Copyright (c) 2026 Takehiro Yoshioka
// SPDX-License-Identifier: MIT

// When the search stops. Checking the elapsed time only between iterations ends
// every search part of an iteration past its limit, and then the batch still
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

}  // namespace digitalcurling::client

#endif  // SEARCH_CLOCK_HPP
