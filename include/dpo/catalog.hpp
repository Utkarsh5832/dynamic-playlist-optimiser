#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "dpo/song.hpp"

namespace dpo {

// Per-feature min-max scaling fitted on percentiles, so a few outliers
// cannot stretch the range. Values outside [lo, hi] are clamped.
struct FeatureScaler {
    FeatureVector lo{};
    FeatureVector hi{};

    static FeatureScaler fit(const std::vector<Song>& songs, double lo_q = 0.01, double hi_q = 0.99);
    double apply(std::size_t feature, double value) const;
};

// All unique songs, plus which songs each playlist contains.
class Catalog {
public:
    static Catalog load_csv(const std::string& path);

    std::size_t size() const { return songs_.size(); }
    const Song& at(std::size_t index) const { return songs_.at(index); }
    const std::vector<Song>& songs() const { return songs_; }
    std::optional<std::size_t> find(std::string_view track_id) const;

    const std::unordered_map<std::string, std::vector<std::size_t>>& playlists() const { return playlists_; }
    const FeatureScaler& scaler() const { return scaler_; }

    std::size_t artist_count() const { return by_artist_.size(); }
    // Songs with the given artist_id / title_id, in catalog order.
    const std::vector<std::size_t>& songs_by_artist(std::size_t artist_id) const { return by_artist_.at(artist_id); }
    const std::vector<std::size_t>& songs_by_title(std::size_t title_id) const { return by_title_.at(title_id); }

    std::size_t rows_read() const { return rows_read_; }
    std::size_t rows_skipped() const { return rows_skipped_; }

private:
    std::vector<Song> songs_;
    std::unordered_map<std::string, std::size_t> index_;  // track_id -> position in songs_
    std::unordered_map<std::string, std::vector<std::size_t>> playlists_;
    FeatureScaler scaler_;
    std::vector<std::vector<std::size_t>> by_artist_;
    std::vector<std::vector<std::size_t>> by_title_;
    std::size_t rows_read_ = 0;
    std::size_t rows_skipped_ = 0;
};

}  // namespace dpo
