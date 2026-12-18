#include "dpo/recommender.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <unordered_map>
#include <unordered_set>

namespace dpo {
namespace {

double dot(const FeatureVector& a, const FeatureVector& b) {
    double sum = 0.0;
    for (std::size_t f = 0; f < kNumFeatures; ++f) sum += a[f] * b[f];
    return sum;
}

FeatureVector unit(FeatureVector v) {
    const double length = std::sqrt(dot(v, v));
    if (length > 0.0)
        for (double& x : v) x /= length;
    return v;
}

bool better(const Recommendation& x, const Recommendation& y) {
    if (x.score != y.score) return x.score > y.score;
    return x.index < y.index;  // deterministic tie-break
}

}  // namespace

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
    const double norm_a = dot(a, a), norm_b = dot(b, b);
    if (norm_a == 0.0 || norm_b == 0.0) return 0.0;
    return dot(a, b) / (std::sqrt(norm_a) * std::sqrt(norm_b));
}

Recommender::Recommender(const Catalog& catalog, RecommendOptions options)
    : catalog_(catalog), options_(options), mean_(feature_means(catalog)) {
    unit_.reserve(catalog.size());
    for (const Song& s : catalog.songs()) {
        FeatureVector centred = s.norm;
        for (std::size_t f = 0; f < kNumFeatures; ++f) centred[f] -= mean_[f];
        unit_.push_back(unit(centred));
    }
}

std::vector<double> Recommender::similarities(const std::vector<std::size_t>& seeds) const {
    std::vector<double> sim(catalog_.size(), 0.0);
    if (seeds.empty()) return sim;

    if (options_.neighbours == 0) {
        // Cosine of unit vectors is their dot product.
        const FeatureVector profile = unit(taste_profile(catalog_, seeds));
        for (std::size_t i = 0; i < sim.size(); ++i) sim[i] = dot(unit_[i], profile);
        return sim;
    }

    const std::size_t m = std::min(options_.neighbours, seeds.size());
    std::vector<double> to_seeds(seeds.size());
    for (std::size_t i = 0; i < sim.size(); ++i) {
        for (std::size_t j = 0; j < seeds.size(); ++j) to_seeds[j] = dot(unit_[i], unit_[seeds[j]]);
        // Move the m largest values to the front (unordered), O(s).
        std::nth_element(to_seeds.begin(), to_seeds.begin() + static_cast<std::ptrdiff_t>(m - 1),
                         to_seeds.end(), std::greater<>());
        double sum = 0.0;
        for (std::size_t j = 0; j < m; ++j) sum += to_seeds[j];
        sim[i] = sum / static_cast<double>(m);
    }
    return sim;
}

double Recommender::similarity(std::size_t a, std::size_t b) const { return dot(unit_.at(a), unit_.at(b)); }

std::vector<double> Recommender::scores(const std::vector<std::size_t>& seeds) const {
    std::vector<double> score = similarities(seeds);
    if (options_.artist_weight == 0.0 || seeds.empty()) return score;

    std::unordered_map<std::size_t, double> artist_share;  // artist_id -> fraction of seeds
    for (std::size_t i : seeds) artist_share[catalog_.at(i).artist_id] += 1.0 / static_cast<double>(seeds.size());
    for (std::size_t i = 0; i < score.size(); ++i) {
        const auto it = artist_share.find(catalog_.at(i).artist_id);
        if (it != artist_share.end()) score[i] += options_.artist_weight * it->second;
    }
    return score;
}

std::vector<Recommendation> Recommender::recommend(const std::vector<std::size_t>& seeds,
                                                   std::size_t k) const {
    const std::vector<double> score = scores(seeds);
    const std::unordered_set<std::size_t> seed_set(seeds.begin(), seeds.end());
    std::vector<Recommendation> scored;
    scored.reserve(catalog_.size());
    for (std::size_t i = 0; i < catalog_.size(); ++i)
        if (!seed_set.count(i)) scored.push_back({i, score[i]});

    if (!options_.dedupe) {
        k = std::min(k, scored.size());
        std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(k), scored.end(), better);
        scored.resize(k);
        return scored;
    }

    // Walk candidates best-first, keeping one song per title_id.
    std::sort(scored.begin(), scored.end(), better);
    std::unordered_set<std::size_t> seen_titles;
    for (std::size_t i : seeds) seen_titles.insert(catalog_.at(i).title_id);
    std::vector<Recommendation> out;
    for (const Recommendation& r : scored) {
        if (out.size() == k) break;
        if (seen_titles.insert(catalog_.at(r.index).title_id).second) out.push_back(r);
    }
    return out;
}

std::vector<Recommendation> recommend(const Catalog& catalog, const std::vector<std::size_t>& seeds,
                                      std::size_t k) {
    return Recommender(catalog, {0, 0.0, false}).recommend(seeds, k);
}

}  // namespace dpo
