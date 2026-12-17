#include "dpo/ranker.hpp"

#include <algorithm>
#include <numeric>
#include <queue>
#include <utility>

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

bool IndexedHeapRanker::above(std::size_t i, std::size_t j) const {
    const std::size_t a = heap_[i];
    const std::size_t b = heap_[j];
    return ranks_above(scores_[a], a, scores_[b], b);
}

void IndexedHeapRanker::swap_slots(std::size_t i, std::size_t j) {
    std::swap(heap_[i], heap_[j]);
    pos_[heap_[i]] = i;
    pos_[heap_[j]] = j;
}

void IndexedHeapRanker::sift_up(std::size_t i) {
    while (i > 0) {
        const std::size_t parent = (i - 1) / 2;
        if (!above(i, parent)) break;
        swap_slots(i, parent);
        i = parent;
    }
}

void IndexedHeapRanker::sift_down(std::size_t i) {
    const std::size_t n = heap_.size();
    while (true) {
        const std::size_t left = 2 * i + 1, right = 2 * i + 2;
        std::size_t best = i;
        if (left < n && above(left, best)) best = left;
        if (right < n && above(right, best)) best = right;
        if (best == i) break;
        swap_slots(i, best);
        i = best;
    }
}

void IndexedHeapRanker::build(const std::vector<double>& scores) {
    scores_ = scores;
    const std::size_t n = scores_.size();
    heap_.resize(n);
    pos_.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        heap_[i] = i;
        pos_[i] = i;
    }
    // Bottom-up heapify: O(n).
    for (std::size_t i = n / 2; i-- > 0;) sift_down(i);
}

void IndexedHeapRanker::update(std::size_t item, double score) {
    scores_.at(item) = score;
    sift_up(pos_[item]);
    sift_down(pos_[item]);
}

// Best-first search from the root: a slot can only be next once its parent
// has been output, so at most 2k slots are examined. O(k log k).
std::vector<std::size_t> IndexedHeapRanker::top(std::size_t k) const {
    std::vector<std::size_t> out;
    if (heap_.empty()) return out;
    // priority_queue keeps its largest element on top; below(a, b) means
    // slot a ranks below slot b, so the best slot is always on top.
    auto below = [this](std::size_t a, std::size_t b) { return above(b, a); };
    std::priority_queue<std::size_t, std::vector<std::size_t>, decltype(below)> frontier(below);
    frontier.push(0);
    while (!frontier.empty() && out.size() < k) {
        const std::size_t slot = frontier.top();
        frontier.pop();
        out.push_back(heap_[slot]);
        const std::size_t left = 2 * slot + 1, right = 2 * slot + 2;
        if (left < heap_.size()) frontier.push(left);
        if (right < heap_.size()) frontier.push(right);
    }
    return out;
}

}  // namespace dpo
