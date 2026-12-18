#pragma once

#include <cstddef>
#include <limits>
#include <set>
#include <utility>
#include <vector>

namespace dpo {

// Keeps a score for every item 0..n-1 and answers "which k items score
// highest?" while scores keep changing. Ties go to the smaller item id, so
// every implementation returns exactly the same answer.
class Ranker {
public:
    virtual ~Ranker() = default;

    // Replaces all items and scores.
    virtual void build(const std::vector<double>& scores) = 0;
    // Sets one item's score.
    virtual void update(std::size_t item, double score) = 0;
    // The k best items, best first (fewer if there are fewer items).
    virtual std::vector<std::size_t> top(std::size_t k) const = 0;

    virtual std::size_t size() const = 0;
    virtual double score(std::size_t item) const = 0;
    virtual const char* name() const = 0;
};

// Baseline: updates only write the score; every top(k) scans all items.
// update O(1), top O(n log k).
class ResortRanker : public Ranker {
public:
    void build(const std::vector<double>& scores) override { scores_ = scores; }
    void update(std::size_t item, double score) override { scores_.at(item) = score; }
    std::vector<std::size_t> top(std::size_t k) const override;
    std::size_t size() const override { return scores_.size(); }
    double score(std::size_t item) const override { return scores_.at(item); }
    const char* name() const override { return "re-sort"; }

private:
    std::vector<double> scores_;
};

// Balanced BST (std::set) ordered by (score, item). A score change must
// erase the entry under its old key and insert it under the new one;
// editing a key in place would break the tree's ordering.
// update O(log n), top O(k).
class SetRanker : public Ranker {
public:
    void build(const std::vector<double>& scores) override;
    void update(std::size_t item, double score) override;
    std::vector<std::size_t> top(std::size_t k) const override;
    std::size_t size() const override { return scores_.size(); }
    double score(std::size_t item) const override { return scores_.at(item); }
    const char* name() const override { return "std::set"; }

private:
    // Stored as (-score, item) so the set's natural ascending order is best first.
    std::set<std::pair<double, std::size_t>> order_;
    std::vector<double> scores_;
};

// True if item a ranks above item b.
inline bool ranks_above(double score_a, std::size_t a, double score_b, std::size_t b) {
    if (score_a != score_b) return score_a > score_b;
    return a < b;
}

// Array max-heap of item ids, plus pos_[item] = slot of item in heap_, so any
// item's score can change in O(log n) without searching for it.
// build O(n), update O(log n), top O(k log k).
class IndexedHeapRanker : public Ranker {
public:
    void build(const std::vector<double>& scores) override;
    void update(std::size_t item, double score) override;
    std::vector<std::size_t> top(std::size_t k) const override;
    std::size_t size() const override { return scores_.size(); }
    double score(std::size_t item) const override { return scores_.at(item); }
    const char* name() const override { return "indexed heap"; }

private:
    bool above(std::size_t i, std::size_t j) const;  // heap slot i ranks above slot j
    void swap_slots(std::size_t i, std::size_t j);   // swap AND fix pos_
    void sift_up(std::size_t i);
    void sift_down(std::size_t i);

    std::vector<double> scores_;      // scores_[item]
    std::vector<std::size_t> heap_;   // heap_[slot] = item
    std::vector<std::size_t> pos_;    // pos_[item] = slot
};

// Splay tree ordered by (score, item), best item rightmost. Nodes live in
// one array indexed by item. Each update splays the touched node to the root
// (amortised O(log n)); top(k) walks back from the rightmost node, O(k + depth).
//
// With in_place_updates (the naive design), update() writes the new score and
// splays the node without moving it in the order. Rotations preserve in-order
// position, so the tree stops being sorted and top(k) becomes wrong.
// Kept to demonstrate the bug; the default re-inserts the node instead.
class SplayRanker : public Ranker {
public:
    explicit SplayRanker(bool in_place_updates = false) : in_place_(in_place_updates) {}

    void build(const std::vector<double>& scores) override;
    void update(std::size_t item, double score) override;
    std::vector<std::size_t> top(std::size_t k) const override;
    std::size_t size() const override { return scores_.size(); }
    double score(std::size_t item) const override { return scores_.at(item); }
    const char* name() const override { return in_place_ ? "splay (in-place keys)" : "splay"; }

    // True if an in-order walk visits items in ranking order (worst to best).
    bool is_ordered() const;

private:
    static constexpr std::size_t kNil = std::numeric_limits<std::size_t>::max();
    struct Node {
        std::size_t parent = kNil, left = kNil, right = kNil;
    };

    bool below(std::size_t a, std::size_t b) const { return ranks_above(scores_[b], b, scores_[a], a); }
    std::size_t build_range(const std::vector<std::size_t>& sorted, std::size_t lo, std::size_t hi, std::size_t parent);
    void rotate(std::size_t x);
    void splay(std::size_t x);
    void insert(std::size_t x);
    void erase(std::size_t x);
    std::size_t predecessor(std::size_t x) const;

    bool in_place_;
    std::vector<double> scores_;
    std::vector<Node> nodes_;
    std::size_t root_ = kNil;
};

}  // namespace dpo
