// Copyright (c) 2026 Takehiro Yoshioka
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "engine/search_clock.hpp"

using digitalcurling::client::SearchClock;
using std::chrono::milliseconds;

TEST(SearchClock, AlwaysOneIteration)
{
    SearchClock clock;
    clock.RecordIteration(milliseconds(50));
    EXPECT_TRUE(clock.StartNext(milliseconds(900), milliseconds(500), 0));
    EXPECT_FALSE(clock.StartNext(milliseconds(900), milliseconds(500), 1));
}

TEST(SearchClock, WithoutMeasurementsChecksElapsedOnly)
{
    SearchClock clock;
    EXPECT_TRUE(clock.StartNext(milliseconds(499), milliseconds(500), 3));
    EXPECT_FALSE(clock.StartNext(milliseconds(500), milliseconds(500), 3));
}

TEST(SearchClock, StopsWhenTheNextIterationAndTheFinalWaitWouldOverrun)
{
    SearchClock clock;
    clock.RecordIteration(milliseconds(55));
    clock.RecordFinalWait(milliseconds(20));
    EXPECT_TRUE(clock.StartNext(milliseconds(424), milliseconds(500), 5));   // 424 + 75 < 500
    EXPECT_FALSE(clock.StartNext(milliseconds(425), milliseconds(500), 5));  // ends at 500
}

TEST(SearchClock, RunningMean)
{
    SearchClock clock;
    clock.RecordIteration(milliseconds(80));
    EXPECT_EQ(clock.ExpectedIteration(), milliseconds(80));  // the first measurement replaces zero
    clock.RecordIteration(milliseconds(160));
    EXPECT_EQ(clock.ExpectedIteration(), milliseconds(90));  // 80 + (160 - 80) / 8
    for (int i = 0; i < 200; ++i) clock.RecordIteration(milliseconds(40));
    double const ms = std::chrono::duration<double, std::milli>(clock.ExpectedIteration()).count();
    EXPECT_NEAR(ms, 40.0, 0.01);
    EXPECT_EQ(clock.ExpectedFinalWait(), SearchClock::Duration::zero());
}
