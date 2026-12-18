#pragma once

#include <cstddef>
#include <vector>

#include "dpo/catalog.hpp"

namespace dpo {

struct Recommendation {
    std::size_t index;  // position in Catalog::songs()
    double score;       // higher is better; see Recommender for the formula
};

struct RecommendOptions {
    // How a candidate's audio similarity to the seeds is measured:
    //   0  -> cosine to the mean seed profile ("one average taste")
    //   m  -> mean of the candidate's m highest cosines to individual seeds
    std::size_t neighbours = 20;
    // Bonus for sharing an artist with the seeds: weight * (fraction of seeds by that artist).
    double artist_weight = 20.0;
    // Skip other versions (same name and artist) of a seed or of a song already recommended.
    bool dedupe = true;
};

// Precomputes per-song vectors once, then answers many queries.
//
// score(c) = similarity(c, seeds) + artist_weight * share_of_seeds_by(artist(c))
//
// Similarity uses features centred on the catalog mean, so it measures
// direction away from the "average song" rather than absolute loudness etc.
class Recommender {
public:
    explicit Recommender(const Catalog& catalog, RecommendOptions options = {});

    // The k best songs for these seeds, best first; seeds are never returned.
    // O(n * s * d) to score n songs against s seeds with d features,
    // then O(n log k) to select (O(n log n) when deduplicating).
    std::vector<Recommendation> recommend(const std::vector<std::size_t>& seeds, std::size_t k) const;

    // score(c) for every song c, seeds included. O(n * s * d).
    std::vector<double> scores(const std::vector<std::size_t>& seeds) const;

    // Cosine of the centred feature vectors of songs a and b. O(d).
    double similarity(std::size_t a, std::size_t b) const;

    const Catalog& catalog() const { return catalog_; }
    const RecommendOptions& options() const { return options_; }

private:
    std::vector<double> similarities(const std::vector<std::size_t>& seeds) const;

    const Catalog& catalog_;
    RecommendOptions options_;
    FeatureVector mean_{};
    std::vector<FeatureVector> unit_;  // centred and scaled to length 1 (or all zeros)
};

// Average of each normalised feature over all songs.
FeatureVector feature_means(const Catalog& catalog);

// Average normalised feature vector of the seed songs, minus the catalog mean.
FeatureVector taste_profile(const Catalog& catalog, const std::vector<std::size_t>& seeds);

// cos(angle) between a and b; 0 if either vector is all zeros.
double cosine_similarity(const FeatureVector& a, const FeatureVector& b);

// Content-only baseline: cosine to the mean profile, no artist bonus, no dedupe.
std::vector<Recommendation> recommend(const Catalog& catalog, const std::vector<std::size_t>& seeds,
                                      std::size_t k);

}  // namespace dpo
