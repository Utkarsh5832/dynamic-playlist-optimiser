#include "dpo/catalog.hpp"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <stdexcept>

#include "dpo/csv.hpp"

namespace dpo {
namespace {

// Locale-independent, exception-free number parsing.
template <typename T>
bool parse_number(std::string_view text, T& out) {
    if (text.empty()) return false;
    const char* first = text.data();
    const char* last = first + text.size();
    auto [ptr, ec] = std::from_chars(first, last, out);
    return ec == std::errc() && ptr == last;
}

std::size_t column_index(const std::vector<std::string>& header, std::string_view name) {
    auto it = std::find(header.begin(), header.end(), name);
    if (it == header.end()) throw std::runtime_error("missing column: " + std::string(name));
    return static_cast<std::size_t>(it - header.begin());
}

double quantile(std::vector<double> values, double q) {
    if (values.empty()) return 0.0;
    const auto k = static_cast<std::size_t>(q * static_cast<double>(values.size() - 1));
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(k), values.end());
    return values[k];
}

}  // namespace

FeatureScaler FeatureScaler::fit(const std::vector<Song>& songs, double lo_q, double hi_q) {
    FeatureScaler scaler;
    std::vector<double> column;
    column.reserve(songs.size());
    for (std::size_t f = 0; f < kNumFeatures; ++f) {
        column.clear();
        for (const Song& s : songs) column.push_back(s.raw[f]);
        scaler.lo[f] = quantile(column, lo_q);
        scaler.hi[f] = quantile(column, hi_q);
    }
    return scaler;
}

double FeatureScaler::apply(std::size_t feature, double value) const {
    const double range = hi[feature] - lo[feature];
    if (range <= 0.0) return 0.0;
    return std::clamp((value - lo[feature]) / range, 0.0, 1.0);
}

std::optional<std::size_t> Catalog::find(std::string_view track_id) const {
    auto it = index_.find(std::string(track_id));
    if (it == index_.end()) return std::nullopt;
    return it->second;
}

Catalog Catalog::load_csv(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);

    std::string line;
    if (!std::getline(in, line)) throw std::runtime_error("empty file: " + path);
    const auto header = csv::split_row(line);

    const std::size_t c_id = column_index(header, "track_id");
    const std::size_t c_name = column_index(header, "track_name");
    const std::size_t c_artist = column_index(header, "track_artist");
    const std::size_t c_pop = column_index(header, "track_popularity");
    const std::size_t c_playlist = column_index(header, "playlist_id");
    const std::size_t c_key = column_index(header, "key");
    const std::size_t c_mode = column_index(header, "mode");
    std::array<std::size_t, kNumFeatures> c_feat{};
    for (std::size_t f = 0; f < kNumFeatures; ++f) c_feat[f] = column_index(header, kFeatureNames[f]);

    Catalog cat;
    while (std::getline(in, line)) {
        if (line.empty() || line == "\r") continue;
        ++cat.rows_read_;
        const auto fields = csv::split_row(line);
        if (fields.size() != header.size()) {
            ++cat.rows_skipped_;
            continue;
        }

        const std::string& id = fields[c_id];
        auto [it, inserted] = cat.index_.try_emplace(id, cat.songs_.size());
        if (inserted) {
            Song s;
            s.id = id;
            s.name = fields[c_name];
            s.artist = fields[c_artist];
            bool ok = parse_number(fields[c_pop], s.popularity) && parse_number(fields[c_key], s.key) &&
                      parse_number(fields[c_mode], s.mode);
            for (std::size_t f = 0; f < kNumFeatures && ok; ++f) ok = parse_number(fields[c_feat[f]], s.raw[f]);
            if (!ok) {
                cat.index_.erase(it);
                ++cat.rows_skipped_;
                continue;
            }
            cat.songs_.push_back(std::move(s));
        }
        cat.playlists_[fields[c_playlist]].push_back(it->second);
    }

    cat.scaler_ = FeatureScaler::fit(cat.songs_);
    for (Song& s : cat.songs_)
        for (std::size_t f = 0; f < kNumFeatures; ++f) s.norm[f] = cat.scaler_.apply(f, s.raw[f]);

    // The same recording often appears under several track_ids, so songs are
    // also grouped by (name, artist). '\x1f' cannot occur in either field.
    std::unordered_map<std::string, std::size_t> artist_ids, title_ids;
    for (std::size_t i = 0; i < cat.songs_.size(); ++i) {
        Song& s = cat.songs_[i];
        s.artist_id = artist_ids.try_emplace(s.artist, artist_ids.size()).first->second;
        s.title_id = title_ids.try_emplace(s.name + '\x1f' + s.artist, title_ids.size()).first->second;
        if (s.artist_id == cat.by_artist_.size()) cat.by_artist_.emplace_back();
        if (s.title_id == cat.by_title_.size()) cat.by_title_.emplace_back();
        cat.by_artist_[s.artist_id].push_back(i);
        cat.by_title_[s.title_id].push_back(i);
    }
    return cat;
}

}  // namespace dpo
