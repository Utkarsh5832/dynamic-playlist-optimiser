#include <gtest/gtest.h>

#include <stdexcept>

#include "dpo/catalog.hpp"

namespace {
const std::string kMini = std::string(DPO_TEST_DATA) + "/mini.csv";
}

TEST(Catalog, DeduplicatesTracks) {
    const auto cat = dpo::Catalog::load_csv(kMini);
    EXPECT_EQ(cat.rows_read(), 5u);
    EXPECT_EQ(cat.size(), 2u);  // a1 (twice) and b2
    EXPECT_EQ(cat.rows_skipped(), 2u);
}

TEST(Catalog, KeepsPlaylistMembership) {
    const auto cat = dpo::Catalog::load_csv(kMini);
    const auto a1 = cat.find("a1");
    ASSERT_TRUE(a1.has_value());
    EXPECT_EQ(cat.playlists().at("p1").size(), 2u);
    EXPECT_EQ(cat.playlists().at("p2"), (std::vector<std::size_t>{*a1}));
}

TEST(Catalog, ParsesQuotedNameAndNumbers) {
    const auto cat = dpo::Catalog::load_csv(kMini);
    const auto& b = cat.at(*cat.find("b2"));
    EXPECT_EQ(b.name, "Hello, World");
    EXPECT_EQ(b.popularity, 10);
    EXPECT_DOUBLE_EQ(b.raw[7], 90.0);  // tempo
}

TEST(Catalog, NormalisedFeaturesInUnitRange) {
    const auto cat = dpo::Catalog::load_csv(kMini);
    for (const auto& s : cat.songs())
        for (double v : s.norm) {
            EXPECT_GE(v, 0.0);
            EXPECT_LE(v, 1.0);
        }
}

TEST(Catalog, UnknownTrackNotFound) {
    const auto cat = dpo::Catalog::load_csv(kMini);
    EXPECT_FALSE(cat.find("zzz").has_value());
}

TEST(Catalog, MissingFileThrows) {
    EXPECT_THROW(dpo::Catalog::load_csv("does/not/exist.csv"), std::runtime_error);
}

TEST(FeatureScaler, ClampsOutsideFittedRange) {
    dpo::FeatureScaler s;
    s.lo[0] = 10.0;
    s.hi[0] = 20.0;
    EXPECT_DOUBLE_EQ(s.apply(0, 15.0), 0.5);
    EXPECT_DOUBLE_EQ(s.apply(0, 5.0), 0.0);
    EXPECT_DOUBLE_EQ(s.apply(0, 99.0), 1.0);
}

TEST(Catalog, GroupsArtistsAndTitles) {
    const auto cat = dpo::Catalog::load_csv(std::string(DPO_TEST_DATA) + "/hybrid.csv");
    const auto& s2 = cat.at(*cat.find("s2"));
    const auto& s2b = cat.at(*cat.find("s2b"));
    const auto& r3 = cat.at(*cat.find("r3"));
    const auto& x1 = cat.at(*cat.find("x1"));
    EXPECT_EQ(s2.title_id, s2b.title_id);  // same name and artist, different track_id
    EXPECT_NE(s2.title_id, r3.title_id);
    EXPECT_EQ(s2.artist_id, r3.artist_id);
    EXPECT_NE(s2.artist_id, x1.artist_id);
    EXPECT_EQ(cat.artist_count(), 3u);
    EXPECT_EQ(cat.songs_by_title(s2.title_id), (std::vector<std::size_t>{*cat.find("s2"), *cat.find("s2b")}));
    EXPECT_EQ(cat.songs_by_artist(x1.artist_id), (std::vector<std::size_t>{*cat.find("x1")}));
    EXPECT_EQ(cat.songs_by_artist(s2.artist_id).size(), 4u);
}
