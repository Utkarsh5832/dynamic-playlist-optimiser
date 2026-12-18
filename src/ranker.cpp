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

std::size_t SplayRanker::build_range(const std::vector<std::size_t>& sorted, std::size_t lo, std::size_t hi,
                                     std::size_t parent) {
    if (lo >= hi) return kNil;
    const std::size_t mid = lo + (hi - lo) / 2;
    const std::size_t x = sorted[mid];
    nodes_[x].parent = parent;
    nodes_[x].left = build_range(sorted, lo, mid, x);
    nodes_[x].right = build_range(sorted, mid + 1, hi, x);
    return x;
}

// Starts from a perfectly balanced tree: sort once, then link the middle
// element of each range as its root. O(n log n).
void SplayRanker::build(const std::vector<double>& scores) {
    scores_ = scores;
    nodes_.assign(scores_.size(), Node{});
    std::vector<std::size_t> sorted(scores_.size());
    std::iota(sorted.begin(), sorted.end(), 0);
    std::sort(sorted.begin(), sorted.end(), [this](std::size_t a, std::size_t b) { return below(a, b); });
    root_ = build_range(sorted, 0, sorted.size(), kNil);
}

// Lifts x above its parent, keeping the in-order sequence unchanged.
void SplayRanker::rotate(std::size_t x) {
    const std::size_t p = nodes_[x].parent;
    const std::size_t g = nodes_[p].parent;
    if (nodes_[p].left == x) {
        nodes_[p].left = nodes_[x].right;
        if (nodes_[x].right != kNil) nodes_[nodes_[x].right].parent = p;
        nodes_[x].right = p;
    } else {
        nodes_[p].right = nodes_[x].left;
        if (nodes_[x].left != kNil) nodes_[nodes_[x].left].parent = p;
        nodes_[x].left = p;
    }
    nodes_[p].parent = x;
    nodes_[x].parent = g;
    if (g == kNil) {
        root_ = x;
    } else if (nodes_[g].left == p) {
        nodes_[g].left = x;
    } else {
        nodes_[g].right = x;
    }
}

void SplayRanker::splay(std::size_t x) {
    while (nodes_[x].parent != kNil) {
        const std::size_t p = nodes_[x].parent;
        const std::size_t g = nodes_[p].parent;
        if (g != kNil) {
            const bool zig_zig = (nodes_[g].left == p) == (nodes_[p].left == x);
            rotate(zig_zig ? p : x);
        }
        rotate(x);
    }
}

void SplayRanker::insert(std::size_t x) {
    nodes_[x] = Node{};
    if (root_ == kNil) {
        root_ = x;
        return;
    }
    std::size_t cur = root_;
    while (true) {
        std::size_t& next = below(x, cur) ? nodes_[cur].left : nodes_[cur].right;
        if (next == kNil) {
            next = x;
            nodes_[x].parent = cur;
            break;
        }
        cur = next;
    }
    splay(x);
}

void SplayRanker::erase(std::size_t x) {
    splay(x);
    const std::size_t left = nodes_[x].left, right = nodes_[x].right;
    if (left == kNil) {
        root_ = right;
        if (right != kNil) nodes_[right].parent = kNil;
        return;
    }
    // Join: splay the largest node of the left subtree to its top, then hang
    // the right subtree off it (it has no right child).
    nodes_[left].parent = kNil;
    root_ = left;
    std::size_t m = left;
    while (nodes_[m].right != kNil) m = nodes_[m].right;
    splay(m);
    nodes_[m].right = right;
    if (right != kNil) nodes_[right].parent = m;
}

void SplayRanker::update(std::size_t item, double score) {
    if (in_place_) {
        scores_.at(item) = score;
        splay(item);
        return;
    }
    erase(item);
    scores_.at(item) = score;
    insert(item);
}

std::size_t SplayRanker::predecessor(std::size_t x) const {
    if (nodes_[x].left != kNil) {
        x = nodes_[x].left;
        while (nodes_[x].right != kNil) x = nodes_[x].right;
        return x;
    }
    std::size_t p = nodes_[x].parent;
    while (p != kNil && nodes_[p].left == x) {
        x = p;
        p = nodes_[p].parent;
    }
    return p;
}

std::vector<std::size_t> SplayRanker::top(std::size_t k) const {
    std::vector<std::size_t> out;
    if (root_ == kNil) return out;
    std::size_t x = root_;
    while (nodes_[x].right != kNil) x = nodes_[x].right;
    for (; x != kNil && out.size() < k; x = predecessor(x)) out.push_back(x);
    return out;
}

bool SplayRanker::is_ordered() const {
    std::size_t prev = kNil, count = 0;
    std::vector<std::size_t> stack;
    for (std::size_t x = root_; x != kNil || !stack.empty();) {
        while (x != kNil) {
            stack.push_back(x);
            x = nodes_[x].left;
        }
        x = stack.back();
        stack.pop_back();
        if (prev != kNil && !below(prev, x)) return false;
        prev = x;
        ++count;
        x = nodes_[x].right;
    }
    return count == scores_.size();
}

}  // namespace dpo
