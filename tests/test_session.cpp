#include <gtest/gtest.h>

#include <set>
#include <string>
#include <vector>

#include "dpo/session.hpp"

namespace {
const std::string kHybrid = std::string(DPO_TEST_DATA) + "/hybrid.csv";

std::vector<std::size_t> drain(dpo::Session& s, std::size_t n) {
    std::vector<std::size_t> out;
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t song = s.next();
        if (song == n) break;
        out.push_back(song);
    }
    return out;
}
}  // namespace

TEST(Session, NeverRepeatsATitleOrPlaysASeed) {
    const auto cat = dpo::Catalog::load_csv(kHybrid);
    const dpo::Recommender rec(cat, {1, 10.0, true});
    dpo::NeighbourIndex nb(rec, 500);
    dpo::Session s(rec, nb, {*cat.find("s2")});
    const auto played = drain(s, cat.size());

    std::set<std::size_t> titles{cat.at(*cat.find("s2")).title_id};
    for (std::size_t song : played) EXPECT_TRUE(titles.insert(cat.at(song).title_id).second) << cat.at(song).id;
    EXPECT_EQ(played.size(), 4u);  // 6 songs, 5 titles, one title is the seed
    EXPECT_EQ(s.next(), cat.size());
}

TEST(Session, WithoutFeedbackMatchesTheRecommender) {
    const auto cat = dpo::Catalog::load_csv(kHybrid);
    const dpo::Recommender rec(cat, {1, 10.0, true});
    const std::vector<std::size_t> seeds = {*cat.find("s1")};
    dpo::NeighbourIndex nb(rec, 500);
    dpo::Session s(rec, nb, seeds, {false, 0.5, 0.0});

    std::vector<std::size_t> expected;
    for (const auto& r : rec.recommend(seeds, cat.size())) expected.push_back(r.index);
    std::vector<std::size_t> played;
    for (std::size_t song; (song = s.next()) != cat.size();) {
        played.push_back(song);
        s.react(song, true);  // ignored
    }
    EXPECT_EQ(played, expected);
}

TEST(Session, LikeReweightsArtistBonusAsIfItWereASeed) {
    const auto cat = dpo::Catalog::load_csv(kHybrid);
    const dpo::Recommender full(cat, {1, 10.0, true});
    const dpo::Recommender sound(cat, {1, 0.0, true});
    const std::vector<std::size_t> seeds = {*cat.find("s1")};
    dpo::NeighbourIndex nb(full, 0);
    dpo::Session s(full, nb, seeds, {true, 0.0, 0.0});  // no neighbour nudge

    const std::size_t liked = *cat.find("x1");
    s.react(liked, true);

    // Sound term from the original seeds, artist term from seeds + liked.
    const auto sound_before = sound.scores(seeds);
    const auto full_after = full.scores({seeds[0], liked});
    const auto sound_after = sound.scores({seeds[0], liked});
    for (const char* id : {"r3", "q1"}) {
        const std::size_t i = *cat.find(id);
        EXPECT_NEAR(s.score(i), sound_before[i] + (full_after[i] - sound_after[i]), 1e-12) << id;
    }
}

TEST(Session, LikeLiftsNeighbours) {
    const auto cat = dpo::Catalog::load_csv(kHybrid);
    const dpo::Recommender rec(cat, {1, 0.0, true});
    dpo::NeighbourIndex nb(rec, 1);
    dpo::Session s(rec, nb, {*cat.find("s1")}, {true, 1.0, 0.0});
    const std::size_t q1 = *cat.find("q1"), r3 = *cat.find("r3"), x1 = *cat.find("x1");
    const double before_r3 = s.score(r3), before_x1 = s.score(x1);

    s.react(q1, true);  // r3 sounds most like q1, x1 least
    EXPECT_NEAR(s.score(r3), before_r3 + rec.similarity(q1, r3), 1e-12);
    EXPECT_GT(s.score(r3), before_r3);
    EXPECT_DOUBLE_EQ(s.score(x1), before_x1);
    EXPECT_EQ(s.last_updates(), 1u);
}

TEST(Session, SkipWithZeroWeightChangesNothing) {
    const auto cat = dpo::Catalog::load_csv(kHybrid);
    const dpo::Recommender rec(cat, {1, 10.0, true});
    dpo::NeighbourIndex nb(rec, 500);
    dpo::Session s(rec, nb, {*cat.find("s1")});
    const std::size_t r3 = *cat.find("r3");
    const double before = s.score(r3);
    s.react(*cat.find("q1"), false);
    EXPECT_EQ(s.last_updates(), 0u);
    EXPECT_DOUBLE_EQ(s.score(r3), before);
}

TEST(Session, SkipWithWeightLowersNeighbours) {
    const auto cat = dpo::Catalog::load_csv(kHybrid);
    const dpo::Recommender rec(cat, {1, 0.0, true});
    dpo::NeighbourIndex nb(rec, 1);
    dpo::Session s(rec, nb, {*cat.find("s1")}, {true, 0.0, 1.0});
    const std::size_t r3 = *cat.find("r3");
    const double before = s.score(r3);
    s.react(*cat.find("q1"), false);
    EXPECT_LT(s.score(r3), before);
}

TEST(NeighbourIndex, MostSimilarFirstWithoutSelfAndCached) {
    const auto cat = dpo::Catalog::load_csv(kHybrid);
    const dpo::Recommender rec(cat);
    dpo::NeighbourIndex nb(rec, 3);
    const std::size_t q1 = *cat.find("q1");
    const auto& near = nb.nearest(q1);
    ASSERT_EQ(near.size(), 3u);
    EXPECT_EQ(near[0].second, *cat.find("r3"));
    for (std::size_t j = 0; j < near.size(); ++j) {
        EXPECT_NE(near[j].second, q1);
        EXPECT_DOUBLE_EQ(near[j].first, rec.similarity(q1, near[j].second));
        if (j) EXPECT_GE(near[j - 1].first, near[j].first);
    }
    EXPECT_EQ(&nb.nearest(q1), &near);                     // cached
    EXPECT_EQ(dpo::NeighbourIndex(rec, 99).nearest(q1).size(), 5u);  // capped at n - 1
}

TEST(Session, RebuildMatchesRecommenderWithLikedSongAsSeed) {
    const auto cat = dpo::Catalog::load_csv(kHybrid);
    const dpo::Recommender rec(cat, {1, 10.0, true});
    dpo::NeighbourIndex nb(rec, 500);
    dpo::SessionOptions options;
    options.rebuild = true;
    dpo::Session s(rec, nb, {*cat.find("s1")}, options);
    const std::size_t first = s.next();
    s.react(first, true);
    const auto expected = rec.scores({*cat.find("s1"), first});
    for (const char* id : {"r3", "q1", "x1"}) {
        const std::size_t i = *cat.find(id);
        if (i != first) EXPECT_DOUBLE_EQ(s.score(i), expected[i]) << id;
    }
}
