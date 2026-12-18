#include <gtest/gtest.h>

#include <algorithm>
#include <numeric>
#include <random>
#include <vector>

#include "dpo/ranker.hpp"

namespace {

// Reference answer: sort everything.
std::vector<std::size_t> brute_force_top(const std::vector<double>& scores, std::size_t k) {
    std::vector<std::size_t> items(scores.size());
    std::iota(items.begin(), items.end(), 0);
    std::sort(items.begin(), items.end(),
              [&](std::size_t a, std::size_t b) { return dpo::ranks_above(scores[a], a, scores[b], b); });
    items.resize(std::min(k, items.size()));
    return items;
}

template <typename T>
class RankerTest : public ::testing::Test {
protected:
    T ranker;
};

// Every Ranker implementation is added here and must pass the same tests.
using Rankers = ::testing::Types<dpo::ResortRanker, dpo::SetRanker, dpo::IndexedHeapRanker, dpo::SplayRanker>;
TYPED_TEST_SUITE(RankerTest, Rankers);

TYPED_TEST(RankerTest, EmptyHasNoTop) {
    this->ranker.build({});
    EXPECT_EQ(this->ranker.size(), 0u);
    EXPECT_TRUE(this->ranker.top(5).empty());
}

TYPED_TEST(RankerTest, BuildOrdersByScore) {
    this->ranker.build({0.2, 0.9, 0.5, 0.1});
    EXPECT_EQ(this->ranker.top(4), (std::vector<std::size_t>{1, 2, 0, 3}));
    EXPECT_EQ(this->ranker.top(2), (std::vector<std::size_t>{1, 2}));
}

TYPED_TEST(RankerTest, KLargerThanSizeReturnsAll) {
    this->ranker.build({0.3, 0.1});
    EXPECT_EQ(this->ranker.top(10), (std::vector<std::size_t>{0, 1}));
}

TYPED_TEST(RankerTest, TiesGoToSmallerItem) {
    this->ranker.build({0.5, 0.5, 0.5});
    EXPECT_EQ(this->ranker.top(3), (std::vector<std::size_t>{0, 1, 2}));
}

TYPED_TEST(RankerTest, UpdateUpAndDown) {
    this->ranker.build({0.2, 0.9, 0.5, 0.1});
    this->ranker.update(3, 1.0);  // last -> first
    EXPECT_EQ(this->ranker.top(1), (std::vector<std::size_t>{3}));
    this->ranker.update(1, 0.0);  // second -> last
    EXPECT_EQ(this->ranker.top(4), (std::vector<std::size_t>{3, 2, 0, 1}));
    EXPECT_DOUBLE_EQ(this->ranker.score(1), 0.0);
}

TYPED_TEST(RankerTest, UpdateToSameScoreKeepsOrder) {
    this->ranker.build({0.2, 0.9, 0.5});
    this->ranker.update(2, 0.5);
    EXPECT_EQ(this->ranker.top(3), (std::vector<std::size_t>{1, 2, 0}));
}

// Thousands of random updates, checked against brute force after each one.
TYPED_TEST(RankerTest, MatchesBruteForceUnderRandomUpdates) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> any_score(-1.0, 1.0);
    std::uniform_int_distribution<int> coarse(0, 4);  // few distinct values -> many ties

    for (std::size_t n : {1u, 2u, 3u, 17u, 200u}) {
        std::vector<double> scores(n);
        for (double& s : scores) s = any_score(rng);
        this->ranker.build(scores);
        std::uniform_int_distribution<std::size_t> pick(0, n - 1);

        for (int step = 0; step < 2000; ++step) {
            const std::size_t item = pick(rng);
            const double s = step % 2 ? any_score(rng) : coarse(rng) * 0.25;
            scores[item] = s;
            this->ranker.update(item, s);
            const std::size_t k = 1 + step % 12;
            ASSERT_EQ(this->ranker.top(k), brute_force_top(scores, k)) << "n=" << n << " step=" << step;
        }
    }
}

// The in-place splay design keeps rotating a node whose key changed without
// moving it in the order, so the tree stops being a valid BST.
TEST(SplayRanker, InPlaceKeyEditBreaksOrdering) {
    dpo::SplayRanker naive(/*in_place_updates=*/true);
    naive.build({0.1, 0.2, 0.3});
    ASSERT_TRUE(naive.is_ordered());
    naive.update(0, 0.4);  // item 0 becomes the best
    EXPECT_FALSE(naive.is_ordered());
    EXPECT_NE(naive.top(1), (std::vector<std::size_t>{0}));
    EXPECT_EQ(brute_force_top({0.4, 0.2, 0.3}, 1), (std::vector<std::size_t>{0}));
}

TEST(SplayRanker, ReinsertKeepsOrdering) {
    dpo::SplayRanker splay;
    splay.build({0.1, 0.2, 0.3});
    splay.update(0, 0.4);
    EXPECT_TRUE(splay.is_ordered());
    EXPECT_EQ(splay.top(3), (std::vector<std::size_t>{0, 2, 1}));
}

TEST(SplayRanker, StaysOrderedUnderRandomUpdates) {
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> any_score(-1.0, 1.0);
    std::vector<double> scores(300);
    for (double& s : scores) s = any_score(rng);
    dpo::SplayRanker splay;
    splay.build(scores);
    std::uniform_int_distribution<std::size_t> pick(0, scores.size() - 1);
    for (int step = 0; step < 3000; ++step) {
        splay.update(pick(rng), any_score(rng));
        ASSERT_TRUE(splay.is_ordered()) << "step " << step;
    }
}

}  // namespace
