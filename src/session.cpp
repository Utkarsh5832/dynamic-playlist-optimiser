#include "dpo/session.hpp"

#include <algorithm>
#include <limits>

namespace dpo {
namespace {
constexpr double kRemoved = -std::numeric_limits<double>::infinity();
}

const std::vector<std::pair<double, std::size_t>>& NeighbourIndex::nearest(std::size_t song) {
    auto [it, inserted] = cache_.try_emplace(song);
    if (!inserted) return it->second;

    const std::size_t n = rec_.catalog().size();
    std::vector<std::pair<double, std::size_t>> sims;
    sims.reserve(n);
    for (std::size_t i = 0; i < n; ++i)
        if (i != song) sims.emplace_back(rec_.similarity(song, i), i);
    const std::size_t k = std::min(k_, sims.size());
    auto more_similar = [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); };
    std::partial_sort(sims.begin(), sims.begin() + static_cast<std::ptrdiff_t>(k), sims.end(), more_similar);
    sims.resize(k);
    it->second = std::move(sims);
    return it->second;
}

Session::Session(const Recommender& recommender, NeighbourIndex& neighbours, const std::vector<std::size_t>& seeds,
                 SessionOptions options)
    : rec_(recommender), cat_(recommender.catalog()), neighbours_(neighbours), options_(options),
      removed_(cat_.size(), false), liked_(seeds) {
    ranker_.build(rec_.scores(seeds));
    for (std::size_t s : seeds) {
        ++artist_likes_[cat_.at(s).artist_id];
        ++likes_;
        remove_title(s);
    }
}

void Session::set(std::size_t song, double score) {
    ranker_.update(song, score);
    ++last_updates_;
}

void Session::remove_title(std::size_t song) {
    for (std::size_t v : cat_.songs_by_title(cat_.at(song).title_id)) {
        if (removed_[v]) continue;
        removed_[v] = true;
        set(v, kRemoved);
    }
}

std::size_t Session::next() {
    const auto best = ranker_.top(1);
    if (best.empty() || removed_[best[0]]) return cat_.size();
    last_updates_ = 0;
    remove_title(best[0]);
    return best[0];
}

void Session::nudge_neighbours(std::size_t song, double weight) {
    if (weight == 0.0) return;
    for (const auto& [sim, i] : neighbours_.nearest(song))
        if (!removed_[i]) set(i, ranker_.score(i) + weight * sim);
}

void Session::react(std::size_t song, bool liked) {
    last_updates_ = 0;
    if (!options_.feedback) return;
    if (!liked) {
        nudge_neighbours(song, -options_.skip_weight);
        return;
    }
    if (options_.rebuild) {
        liked_.push_back(song);
        std::vector<double> score = rec_.scores(liked_);
        for (std::size_t i = 0; i < score.size(); ++i)
            if (removed_[i]) score[i] = kRemoved;
        ranker_.build(score);
        last_updates_ = score.size();
        return;
    }

    // Artist bonus is w * (likes by artist) / (total likes). Re-weight it for
    // every artist with likes; other songs' bonus is unchanged (zero).
    const double w = rec_.options().artist_weight;
    if (w != 0.0) {
        std::unordered_map<std::size_t, double> before;
        for (const auto& [artist, n] : artist_likes_) before[artist] = w * static_cast<double>(n) / static_cast<double>(likes_);
        ++artist_likes_[cat_.at(song).artist_id];
        ++likes_;
        for (const auto& [artist, n] : artist_likes_) {
            const double delta = w * static_cast<double>(n) / static_cast<double>(likes_) - before[artist];
            for (std::size_t i : cat_.songs_by_artist(artist))
                if (!removed_[i]) set(i, ranker_.score(i) + delta);
        }
    }
    nudge_neighbours(song, options_.like_weight);
}

}  // namespace dpo
