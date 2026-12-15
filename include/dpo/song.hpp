#pragma once

#include <array>
#include <cstddef>
#include <string>

namespace dpo {

// Audio features used for similarity, in a fixed order.
inline constexpr std::size_t kNumFeatures = 10;
inline constexpr std::array<const char*, kNumFeatures> kFeatureNames = {
    "danceability", "energy",   "valence", "acousticness", "instrumentalness",
    "liveness",     "speechiness", "tempo", "loudness",    "duration_ms"};

using FeatureVector = std::array<double, kNumFeatures>;

struct Song {
    std::string id;
    std::string name;
    std::string artist;
    int popularity = 0;  // 0..100
    int key = 0;         // pitch class 0..11
    int mode = 0;        // 1 = major, 0 = minor
    std::size_t artist_id = 0;  // dense id; equal ids mean the same artist
    std::size_t title_id = 0;   // dense id of (name, artist); equal ids mean the same song
    FeatureVector raw{};   // values as in the dataset
    FeatureVector norm{};  // scaled to [0, 1] by FeatureScaler
};

}  // namespace dpo
