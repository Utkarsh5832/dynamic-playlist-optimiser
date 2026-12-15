#pragma once

#include <cstddef>
#include <vector>

#include "dpo/catalog.hpp"

namespace dpo {

struct Recommendation {
    std::size_t index;  // position in Catalog::songs()
    double score;       // cosine similarity to the taste profile, in [-1, 1]
};

// Average of each normalised feature over all songs.
FeatureVector feature_means(const Catalog& catalog);

// Average normalised feature vector of the seed songs, minus the catalog mean.
FeatureVector taste_profile(const Catalog& catalog, const std::vector<std::size_t>& seeds);

// cos(angle) between a and b; 0 if either vector is all zeros.
double cosine_similarity(const FeatureVector& a, const FeatureVector& b);

// The k songs most similar to the seeds' taste profile, best first.
// Seeds themselves are excluded. O(n log k) after scoring all n songs.
std::vector<Recommendation> recommend(const Catalog& catalog, const std::vector<std::size_t>& seeds,
                                      std::size_t k);

}  // namespace dpo
