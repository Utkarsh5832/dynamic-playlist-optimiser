#include "dpo/ranker.hpp"

#include <algorithm>
#include <numeric>

namespace dpo {

std::vector<std::size_t> ResortRanker::top(std::size_t k) const {
    std::vector<std::size_t> items(scores_.size());
    std::iota(items.begin(), items.end(), 0);
    k = std::min(k, items.size());
    std::partial_sort(items.begin(), items.begin() + static_cast<std::ptrdiff_t>(k), items.end(),
                      [this](std::size_t a, std::size_t b) { return ranks_above(scores_[a], a, scores_[b], b); });
    items.resize(k);
    return items;
}

void SetRanker::build(const std::vector<double>& scores) {
    scores_ = scores;
    order_.clear();
    for (std::size_t i = 0; i < scores_.size(); ++i) order_.emplace(-scores_[i], i);
}

void SetRanker::update(std::size_t item, double score) {
    order_.erase({-scores_.at(item), item});
    scores_[item] = score;
    order_.emplace(-score, item);
}

std::vector<std::size_t> SetRanker::top(std::size_t k) const {
    std::vector<std::size_t> items;
    items.reserve(std::min(k, order_.size()));
    for (auto it = order_.begin(); it != order_.end() && items.size() < k; ++it) items.push_back(it->second);
    return items;
}

}  // namespace dpo
