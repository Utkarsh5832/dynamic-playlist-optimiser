#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "dpo/catalog.hpp"

namespace dpo {

// Features that shape how one song flows into the next: danceability, energy,
// valence, acousticness, tempo, loudness (indices into kFeatureNames).
inline constexpr std::array<std::size_t, 6> kFlowFeatures = {0, 1, 2, 3, 7, 8};

// Pairwise transition costs between the m songs of one playlist.
// cost(i, j) is the Euclidean distance between the songs' normalised flow
// features, so it is symmetric and cost(i, i) = 0. Songs are referred to by
// position 0..m-1 in the vector passed to the constructor.
class TransitionMatrix {
public:
    // O(m^2 * d).
    TransitionMatrix(const Catalog& catalog, const std::vector<std::size_t>& songs);
    // Row-major m x m matrix; used by tests.
    explicit TransitionMatrix(const std::vector<std::vector<double>>& cost);

    std::size_t size() const { return m_; }
    double operator()(std::size_t i, std::size_t j) const { return cost_[i * m_ + j]; }

private:
    std::size_t m_ = 0;
    std::vector<double> cost_;
};

// An order is a permutation of 0..m-1: order[p] is the song played at step p.

// Sum of cost(order[p], order[p+1]) over consecutive steps. O(m).
double path_cost(const TransitionMatrix& cost, const std::vector<std::size_t>& order);

// Expected path_cost of a uniformly random order: every consecutive pair is a
// uniformly random pair of distinct songs, so it is (m-1) * mean pairwise cost. O(m^2).
double random_order_cost(const TransitionMatrix& cost);

// Start at `start`, then always play the cheapest unplayed song next. O(m^2).
std::vector<std::size_t> nearest_neighbour_order(const TransitionMatrix& cost, std::size_t start);

// nearest_neighbour_order from every start; keeps the cheapest. O(m^3).
std::vector<std::size_t> best_nearest_neighbour_order(const TransitionMatrix& cost);

// Improves `order` in place by 2-opt moves (reversing a segment) until no
// move lowers path_cost. Returns the number of moves applied.
std::size_t two_opt(const TransitionMatrix& cost, std::vector<std::size_t>& order);

// Cheapest order by dynamic programming over subsets (Held-Karp).
// O(2^m * m^2) time and O(2^m * m) memory, so only for m <= kMaxExactSongs.
inline constexpr std::size_t kMaxExactSongs = 16;
std::vector<std::size_t> optimal_order(const TransitionMatrix& cost);

}  // namespace dpo
