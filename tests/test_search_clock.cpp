// Copyright (c) 2026 Takehiro Yoshioka
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "engine/search_clock.hpp"

using digitalcurling::client::SearchClock;
using digitalcurling::client::ShotBudget;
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

namespace {
double Ms(ShotBudget::Duration d) { return std::chrono::duration<double, std::milli>(d).count(); }
}  // namespace

TEST(ShotBudget, FirstShotAssumesTheInitialOverhead)
{
    ShotBudget budget;
    // 43.8 s less the 300 ms reserve for 80 shots: 543.75 ms each, less 250 ms
    // overhead and a 5 ms + 2% margin.
    double const share = (43800.0 - 300) / 80;
    EXPECT_NEAR(Ms(budget.Next(milliseconds(43800), 80, 0)), share - 250 - 5 - share / 50, 0.01);
}

TEST(ShotBudget, MeasuresTheOverheadFromTheClock)
{
    ShotBudget budget;
    budget.Next(milliseconds(43800), 80, 0);
    budget.Finished(milliseconds(300));
    // The clock lost 480 ms, 300 of them searching: 180 ms overhead.
    auto const next = budget.Next(milliseconds(43320), 79, 0);
    EXPECT_NEAR(Ms(budget.Overhead()), 180, 0.01);
    double const share = (43320.0 - 300) / 79;
    EXPECT_NEAR(Ms(next), share - 180 - 5 - share / 50, 0.01);
    // Later measurements move it a quarter of the way.
    budget.Finished(milliseconds(300));
    budget.Next(milliseconds(42800), 78, 0);  // lost 520 ms: 220 overhead
    EXPECT_NEAR(Ms(budget.Overhead()), 190, 0.01);
}

TEST(ShotBudget, NoMeasurementAcrossClocks)
{
    ShotBudget budget;
    budget.Next(milliseconds(1000), 1, 0);
    budget.Finished(milliseconds(300));
    // The extra ends' clock: its 21.9 s say nothing about the last shot's overhead.
    budget.Next(milliseconds(21900), 8, 1);
    EXPECT_EQ(budget.Overhead(), ShotBudget::kInitialOverhead);
}

TEST(ShotBudget, ALongShotIsMadeUpByTheNextOnes)
{
    ShotBudget budget;
    budget.Next(milliseconds(10000), 10, 0);
    budget.Finished(milliseconds(800));
    auto const after_long = budget.Next(milliseconds(9000), 9, 0);  // 200 ms overhead
    budget.Finished(milliseconds(500));
    auto const on_time = budget.Next(milliseconds(8300), 8, 0);  // 200 ms overhead again
    EXPECT_LT(Ms(after_long), 1000 - 200);
    EXPECT_GT(Ms(on_time), Ms(after_long));
}

TEST(ShotBudget, NeverNegative)
{
    ShotBudget budget;
    EXPECT_EQ(budget.Next(milliseconds(100), 8, 0), ShotBudget::Duration::zero());
    EXPECT_EQ(budget.Next(milliseconds(0), 0, 0), ShotBudget::Duration::zero());
}

TEST(ShotBudget, KeepsTheReserveForTheLastShot)
{
    ShotBudget budget;
    budget.Next(milliseconds(1000), 2, 0);
    budget.Finished(milliseconds(300));
    // 150 ms overhead measured; the last shot leaves the reserve on the clock.
    auto const last = budget.Next(milliseconds(550), 1, 0);
    double const share = 550.0 - 300;
    EXPECT_NEAR(Ms(last), share - 150 - 5 - share / 50, 0.01);
}
