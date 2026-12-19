#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "dpo/ordering.hpp"

namespace {
const std::string kHybrid = std::string(DPO_TEST_DATA) + "/hybrid.csv";

// Cost matrix for points in the plane (Euclidean distance).
dpo::TransitionMatrix plane(const std::vector<std::pair<double, double>>& points) {
    std::vector<std::vector<double>> cost(points.size(), std::vector<double>(points.size()));
    for (std::size_t i = 0; i < points.size(); ++i)
        for (std::size_t j = 0; j < points.size(); ++j)
            cost[i][j] = std::hypot(points[i].first - points[j].first, points[i].second - points[j].second);
    return dpo::TransitionMatrix(cost);
}

// Points on a line at positions 0, 1, 2, ...: the best order walks the line.
dpo::TransitionMatrix line(std::size_t m) {
    std::vector<std::pair<double, double>> points;
    for (std::size_t i = 0; i < m; ++i) points.emplace_back(static_cast<double>(i), 0.0);
    return plane(points);
}

dpo::TransitionMatrix random_plane(std::size_t m, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<std::pair<double, double>> points;
    for (std::size_t i = 0; i < m; ++i) points.emplace_back(u(rng), u(rng));
    return plane(points);
}

bool is_permutation_of_range(std::vector<std::size_t> order, std::size_t m) {
    std::sort(order.begin(), order.end());
    std::vector<std::size_t> expected(m);
    std::iota(expected.begin(), expected.end(), 0);
    return order == expected;
}

double brute_force_best(const dpo::TransitionMatrix& cost) {
    std::vector<std::size_t> order(cost.size());
    std::iota(order.begin(), order.end(), 0);
    double best = dpo::path_cost(cost, order);
    while (std::next_permutation(order.begin(), order.end())) best = std::min(best, dpo::path_cost(cost, order));
    return best;
}
}  // namespace

TEST(TransitionMatrix, IsSymmetricWithZeroDiagonal) {
    const auto cat = dpo::Catalog::load_csv(kHybrid);
    std::vector<std::size_t> songs(cat.size());
    std::iota(songs.begin(), songs.end(), 0);
    const dpo::TransitionMatrix cost(cat, songs);
    ASSERT_EQ(cost.size(), cat.size());
    for (std::size_t i = 0; i < cost.size(); ++i) {
        EXPECT_DOUBLE_EQ(cost(i, i), 0.0);
        for (std::size_t j = 0; j < cost.size(); ++j) {
            EXPECT_DOUBLE_EQ(cost(i, j), cost(j, i));
            EXPECT_GE(cost(i, j), 0.0);
        }
    }
}

TEST(Ordering, PathCostSumsConsecutiveTransitions) {
    const auto cost = line(4);
    EXPECT_DOUBLE_EQ(dpo::path_cost(cost, {0, 1, 2, 3}), 3.0);
    EXPECT_DOUBLE_EQ(dpo::path_cost(cost, {0, 2, 1, 3}), 5.0);
    EXPECT_DOUBLE_EQ(dpo::path_cost(cost, {2}), 0.0);
}

TEST(Ordering, RandomOrderCostIsTheMeanOverAllOrders) {
    const auto cost = random_plane(6, 1);
    std::vector<std::size_t> order(cost.size());
    std::iota(order.begin(), order.end(), 0);
    double sum = 0.0;
    int count = 0;
    do {
        sum += dpo::path_cost(cost, order);
        ++count;
    } while (std::next_permutation(order.begin(), order.end()));
    EXPECT_NEAR(dpo::random_order_cost(cost), sum / count, 1e-9);
}

TEST(Ordering, NearestNeighbourWalksALine) {
    EXPECT_EQ(dpo::nearest_neighbour_order(line(5), 0), (std::vector<std::size_t>{0, 1, 2, 3, 4}));
}

TEST(Ordering, NearestNeighbourCanBeFooled) {
    // From the middle, greedy goes to the nearer side first and must jump back.
    const auto cost = plane({{0, 0}, {1, 0}, {2.1, 0}, {-1.5, 0}});
    const auto order = dpo::nearest_neighbour_order(cost, 0);
    EXPECT_EQ(order, (std::vector<std::size_t>{0, 1, 2, 3}));
    EXPECT_GT(dpo::path_cost(cost, order), brute_force_best(cost) + 1.0);
}

TEST(Ordering, BestNearestNeighbourTriesEveryStart) {
    const auto cost = plane({{0, 0}, {1, 0}, {2.1, 0}, {-1.5, 0}});
    EXPECT_DOUBLE_EQ(dpo::path_cost(cost, dpo::best_nearest_neighbour_order(cost)), brute_force_best(cost));
}

TEST(Ordering, OptimalOrderMatchesBruteForce) {
    for (unsigned seed = 0; seed < 20; ++seed) {
        const auto cost = random_plane(7, seed);
        const auto order = dpo::optimal_order(cost);
        ASSERT_TRUE(is_permutation_of_range(order, cost.size()));
        EXPECT_NEAR(dpo::path_cost(cost, order), brute_force_best(cost), 1e-9) << "seed " << seed;
    }
}

// --- 2-opt ---------------------------------------------------------------

TEST(TwoOpt, UncrossesASegmentInTheMiddle) {
    std::vector<std::size_t> order = {0, 2, 1, 3};
    EXPECT_GE(dpo::two_opt(line(4), order), 1u);
    EXPECT_DOUBLE_EQ(dpo::path_cost(line(4), order), 3.0);
}

TEST(TwoOpt, ReversesASegmentAtTheStart) {
    std::vector<std::size_t> order = {1, 0, 2, 3};
    dpo::two_opt(line(4), order);
    EXPECT_DOUBLE_EQ(dpo::path_cost(line(4), order), 3.0);
}

TEST(TwoOpt, ReversesASegmentAtTheEnd) {
    std::vector<std::size_t> order = {0, 1, 3, 2};
    dpo::two_opt(line(4), order);
    EXPECT_DOUBLE_EQ(dpo::path_cost(line(4), order), 3.0);
}

TEST(TwoOpt, LeavesAnOptimalOrderAlone) {
    std::vector<std::size_t> order = {0, 1, 2, 3, 4};
    EXPECT_EQ(dpo::two_opt(line(5), order), 0u);
    EXPECT_EQ(order, (std::vector<std::size_t>{0, 1, 2, 3, 4}));
}

TEST(TwoOpt, HandlesTinyPlaylists) {
    std::vector<std::size_t> empty;
    std::vector<std::size_t> one = {0};
    std::vector<std::size_t> two = {1, 0};
    EXPECT_EQ(dpo::two_opt(line(0), empty), 0u);
    EXPECT_EQ(dpo::two_opt(line(1), one), 0u);
    EXPECT_EQ(dpo::two_opt(line(2), two), 0u);
}

TEST(TwoOpt, EndsAtALocalOptimumNoWorseThanItsStart) {
    for (unsigned seed = 0; seed < 20; ++seed) {
        const auto cost = random_plane(12, seed);
        std::vector<std::size_t> order(cost.size());
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), std::mt19937(seed));
        const double before = dpo::path_cost(cost, order);

        dpo::two_opt(cost, order);
        ASSERT_TRUE(is_permutation_of_range(order, cost.size()));
        const double after = dpo::path_cost(cost, order);
        EXPECT_LE(after, before + 1e-9);
        EXPECT_GE(after, dpo::path_cost(cost, dpo::optimal_order(cost)) - 1e-9);

        // No single segment reversal can improve the result.
        for (std::size_t i = 0; i < order.size(); ++i) {
            for (std::size_t j = i + 1; j < order.size(); ++j) {
                auto moved = order;
                std::reverse(moved.begin() + static_cast<std::ptrdiff_t>(i),
                             moved.begin() + static_cast<std::ptrdiff_t>(j) + 1);
                EXPECT_GE(dpo::path_cost(cost, moved), after - 1e-9) << "seed " << seed << " i " << i << " j " << j;
            }
        }
    }
}
