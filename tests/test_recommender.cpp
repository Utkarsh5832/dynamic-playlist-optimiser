#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "dpo/recommender.hpp"

namespace {
const std::string kMini = std::string(DPO_TEST_DATA) + "/mini.csv";
const std::string kHybrid = std::string(DPO_TEST_DATA) + "/hybrid.csv";

std::vector<std::string> ids(const dpo::Catalog& cat, const std::vector<dpo::Recommendation>& recs) {
    std::vector<std::string> out;
    for (const auto& r : recs) out.push_back(cat.at(r.index).id);
    return out;
}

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

TEST(Recommender, MeanProfileMatchesFreeFunction) {
    const auto cat = dpo::Catalog::load_csv(kHybrid);
    const std::vector<std::size_t> seeds = {*cat.find("s1"), *cat.find("s2")};
    const dpo::Recommender rec(cat, {0, 0.0, false});
    const auto a = rec.recommend(seeds, 10);
    const auto b = dpo::recommend(cat, seeds, 10);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        EXPECT_EQ(a[i].index, b[i].index);
        EXPECT_NEAR(a[i].score, b[i].score, 1e-12);
    }
}

TEST(Recommender, NearestNeighbourWithOneSeedIsPlainCosine) {
    const auto cat = dpo::Catalog::load_csv(kHybrid);
    const std::size_t s1 = *cat.find("s1");
    const auto recs = dpo::Recommender(cat, {1, 0.0, false}).recommend({s1}, 10);
    const auto mean = dpo::feature_means(cat);
    auto centred = [&](std::size_t i) {
        auto v = cat.at(i).norm;
        for (std::size_t f = 0; f < dpo::kNumFeatures; ++f) v[f] -= mean[f];
        return v;
    };
    for (const auto& r : recs) EXPECT_NEAR(r.score, dpo::cosine_similarity(centred(s1), centred(r.index)), 1e-12);
}

TEST(Recommender, SoundAloneFavoursSimilarAudio) {
    const auto cat = dpo::Catalog::load_csv(kHybrid);
    const auto recs = dpo::Recommender(cat, {1, 0.0, true}).recommend({*cat.find("s1")}, 1);
    EXPECT_EQ(ids(cat, recs), std::vector<std::string>{"x1"});
}

TEST(Recommender, ArtistBonusLiftsSameArtist) {
    const auto cat = dpo::Catalog::load_csv(kHybrid);
    // r3 sounds nothing like s1 but shares its artist; a large weight puts it first.
    const auto recs = dpo::Recommender(cat, {1, 10.0, true}).recommend({*cat.find("s1")}, 2);
    ASSERT_EQ(recs.size(), 2u);
    EXPECT_EQ(cat.at(recs[0].index).artist, "Band R");
    EXPECT_EQ(cat.at(recs[1].index).artist, "Band R");
}

TEST(Recommender, DedupeDropsOtherVersionsOfSeeds) {
    const auto cat = dpo::Catalog::load_csv(kHybrid);
    const std::vector<std::size_t> seeds = {*cat.find("s1"), *cat.find("s2")};
    const auto kept = ids(cat, dpo::Recommender(cat, {2, 1.0, false}).recommend(seeds, 10));
    const auto deduped = ids(cat, dpo::Recommender(cat, {2, 1.0, true}).recommend(seeds, 10));
    EXPECT_NE(std::find(kept.begin(), kept.end(), "s2b"), kept.end());
    EXPECT_EQ(std::find(deduped.begin(), deduped.end(), "s2b"), deduped.end());
    EXPECT_EQ(deduped.size(), kept.size() - 1);
}

TEST(Recommender, DedupeKeepsOneVersionOfACandidate) {
    const auto cat = dpo::Catalog::load_csv(kHybrid);
    const auto recs = ids(cat, dpo::Recommender(cat, {1, 1.0, true}).recommend({*cat.find("s1")}, 10));
    const bool has_s2 = std::find(recs.begin(), recs.end(), "s2") != recs.end();
    const bool has_s2b = std::find(recs.begin(), recs.end(), "s2b") != recs.end();
    EXPECT_TRUE(has_s2 != has_s2b);  // exactly one version of "Rock Two"
}

TEST(Recommender, NoSeedsGivesZeroScores) {
    const auto cat = dpo::Catalog::load_csv(kHybrid);
    for (const auto& r : dpo::Recommender(cat).recommend({}, 10)) EXPECT_DOUBLE_EQ(r.score, 0.0);
}
