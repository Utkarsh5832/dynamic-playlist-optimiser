#pragma once

#include <cstddef>
#include <unordered_map>
#include <vector>

#include "dpo/ranker.hpp"
#include "dpo/recommender.hpp"

namespace dpo {

// Lazily computed, cached k-nearest-neighbour lists (by audio similarity).
// The first query for a song costs O(n d); later ones are free. Shared by
// all sessions over the same Recommender.
class NeighbourIndex {
public:
    NeighbourIndex(const Recommender& recommender, std::size_t k) : rec_(recommender), k_(k) {}

    // Up to k (similarity, song) pairs, most similar first; excludes `song`.
    const std::vector<std::pair<double, std::size_t>>& nearest(std::size_t song);
    std::size_t k() const { return k_; }

private:
    const Recommender& rec_;
    std::size_t k_;
    std::unordered_map<std::size_t, std::vector<std::pair<double, std::size_t>>> cache_;
};

struct SessionOptions {
    bool feedback = true;            // false: ignore reactions (static list)
    double like_weight = 0.5;        // nudge = like_weight * similarity
    double skip_weight = 0.0;        // nudge down on a skip (0 = skips only remove the song)
    bool rebuild = false;            // on a like, re-score every song with the liked song as a seed
};

// One listening session. Scores live in an IndexedHeapRanker; each reaction
// changes only the scores it affects:
//   - the played song and its other versions drop out (score -inf);
//   - a like re-weights the artist bonus for the seed artists, exactly as if
//     the liked song had been a seed, and lifts its k nearest neighbours by
//     like_weight * similarity;
//   - a skip optionally lowers them by skip_weight * similarity.
// With options.rebuild, a like instead re-scores all n songs from scratch
// (the exact model, as a baseline for the incremental update).
class Session {
public:
    Session(const Recommender& recommender, NeighbourIndex& neighbours, const std::vector<std::size_t>& seeds,
            SessionOptions options = {});

    // Best song not yet played or seeded; marks it as played. Returns size()
    // of the catalog if nothing is left.
    std::size_t next();

    // Reaction to a song returned by next().
    void react(std::size_t song, bool liked);

    // Score updates made by the most recent react().
    std::size_t last_updates() const { return last_updates_; }
    double score(std::size_t song) const { return ranker_.score(song); }

private:
    void remove_title(std::size_t song);
    void nudge_neighbours(std::size_t song, double weight);
    void set(std::size_t song, double score);

    const Recommender& rec_;
    const Catalog& cat_;
    NeighbourIndex& neighbours_;
    SessionOptions options_;
    IndexedHeapRanker ranker_;
    std::vector<bool> removed_;
    std::vector<std::size_t> liked_;                            // seeds + likes, for rebuild
    std::unordered_map<std::size_t, std::size_t> artist_likes_;  // artist_id -> seeds + likes by them
    std::size_t likes_ = 0;                                     // seeds + likes
    std::size_t last_updates_ = 0;
};

}  // namespace dpo
