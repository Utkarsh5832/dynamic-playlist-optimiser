#include <gtest/gtest.h>

#include "dpo/recommender.hpp"

namespace {
const std::string kMini = std::string(DPO_TEST_DATA) + "/mini.csv";

dpo::FeatureVector filled(double v) {
    dpo::FeatureVector x{};
    x.fill(v);
    return x;
}
}  // namespace

TEST(Cosine, IdenticalVectorsScoreOne) {
    EXPECT_NEAR(dpo::cosine_similarity(filled(0.3), filled(0.3)), 1.0, 1e-12);
}

TEST(Cosine, OppositeVectorsScoreMinusOne) {
    EXPECT_NEAR(dpo::cosine_similarity(filled(0.5), filled(-2.0)), -1.0, 1e-12);
}

TEST(Cosine, OrthogonalVectorsScoreZero) {
    dpo::FeatureVector a{}, b{};
    a[0] = 1.0;
    b[1] = 1.0;
    EXPECT_DOUBLE_EQ(dpo::cosine_similarity(a, b), 0.0);
}

TEST(Cosine, ZeroVectorScoresZero) {
    EXPECT_DOUBLE_EQ(dpo::cosine_similarity(filled(0.0), filled(1.0)), 0.0);
}

TEST(Recommend, ExcludesSeedsAndCapsAtCatalogSize) {
    const auto cat = dpo::Catalog::load_csv(kMini);
    const std::size_t a1 = *cat.find("a1");
    const auto recs = dpo::recommend(cat, {a1}, 10);
    ASSERT_EQ(recs.size(), 1u);  // only b2 is left
    EXPECT_EQ(recs[0].index, *cat.find("b2"));
}

TEST(Recommend, ReturnsBestFirst) {
    const auto cat = dpo::Catalog::load_csv(kMini);
    const auto recs = dpo::recommend(cat, {}, 10);
    for (std::size_t i = 1; i < recs.size(); ++i) EXPECT_GE(recs[i - 1].score, recs[i].score);
}
