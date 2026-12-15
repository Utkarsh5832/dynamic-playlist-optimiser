#include "dpo/recommender.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace dpo {

FeatureVector feature_means(const Catalog& catalog) {
    FeatureVector mean{};
    for (const Song& s : catalog.songs())
        for (std::size_t f = 0; f < kNumFeatures; ++f) mean[f] += s.norm[f];
    if (catalog.size() > 0)
        for (double& m : mean) m /= static_cast<double>(catalog.size());
    return mean;
}

FeatureVector taste_profile(const Catalog& catalog, const std::vector<std::size_t>& seeds) {
    FeatureVector profile{};
    if (seeds.empty()) return profile;
    for (std::size_t i : seeds)
        for (std::size_t f = 0; f < kNumFeatures; ++f) profile[f] += catalog.at(i).norm[f];

    const FeatureVector mean = feature_means(catalog);
    for (std::size_t f = 0; f < kNumFeatures; ++f)
        profile[f] = profile[f] / static_cast<double>(seeds.size()) - mean[f];
    return profile;
}

double cosine_similarity(const FeatureVector& a, const FeatureVector& b) {
    double dot = 0.0, norm_a = 0.0, norm_b = 0.0;
    for (std::size_t f = 0; f < kNumFeatures; ++f) {
        dot += a[f] * b[f];
        norm_a += a[f] * a[f];
        norm_b += b[f] * b[f];
    }
    if (norm_a == 0.0 || norm_b == 0.0) return 0.0;
    return dot / (std::sqrt(norm_a) * std::sqrt(norm_b));
}

std::vector<Recommendation> recommend(const Catalog& catalog, const std::vector<std::size_t>& seeds,
                                      std::size_t k) {
    const FeatureVector profile = taste_profile(catalog, seeds);
    const FeatureVector mean = feature_means(catalog);
    const std::unordered_set<std::size_t> seed_set(seeds.begin(), seeds.end());

    std::vector<Recommendation> scored;
    scored.reserve(catalog.size());
    for (std::size_t i = 0; i < catalog.size(); ++i) {
        if (seed_set.count(i)) continue;
        FeatureVector centred = catalog.at(i).norm;
        for (std::size_t f = 0; f < kNumFeatures; ++f) centred[f] -= mean[f];
        scored.push_back({i, cosine_similarity(profile, centred)});
    }

    k = std::min(k, scored.size());
    auto better = [](const Recommendation& x, const Recommendation& y) {
        if (x.score != y.score) return x.score > y.score;
        return x.index < y.index;  // deterministic tie-break
    };
    std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(k), scored.end(), better);
    scored.resize(k);
    return scored;
}

}  // namespace dpo
