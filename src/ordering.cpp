#include "dpo/ordering.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace dpo {

TransitionMatrix::TransitionMatrix(const Catalog& catalog, const std::vector<std::size_t>& songs)
    : m_(songs.size()), cost_(m_ * m_, 0.0) {
    for (std::size_t i = 0; i < m_; ++i) {
        const FeatureVector& a = catalog.at(songs[i]).norm;
        for (std::size_t j = i + 1; j < m_; ++j) {
            const FeatureVector& b = catalog.at(songs[j]).norm;
            double sum = 0.0;
            for (std::size_t f : kFlowFeatures) {
                const double diff = a[f] - b[f];
                sum += diff * diff;
            }
            cost_[i * m_ + j] = cost_[j * m_ + i] = std::sqrt(sum);
        }
    }
}

TransitionMatrix::TransitionMatrix(const std::vector<std::vector<double>>& cost)
    : m_(cost.size()), cost_(m_ * m_) {
    for (std::size_t i = 0; i < m_; ++i) {
        if (cost[i].size() != m_) throw std::invalid_argument("TransitionMatrix: matrix must be square");
        std::copy(cost[i].begin(), cost[i].end(), cost_.begin() + static_cast<std::ptrdiff_t>(i * m_));
    }
}

double path_cost(const TransitionMatrix& cost, const std::vector<std::size_t>& order) {
    double total = 0.0;
    for (std::size_t p = 0; p + 1 < order.size(); ++p) total += cost(order[p], order[p + 1]);
    return total;
}

double random_order_cost(const TransitionMatrix& cost) {
    const std::size_t m = cost.size();
    if (m < 2) return 0.0;
    double sum = 0.0;
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = i + 1; j < m; ++j) sum += cost(i, j);
    const double pairs = static_cast<double>(m) * static_cast<double>(m - 1) / 2.0;
    return static_cast<double>(m - 1) * sum / pairs;
}

std::vector<std::size_t> nearest_neighbour_order(const TransitionMatrix& cost, std::size_t start) {
    const std::size_t m = cost.size();
    std::vector<std::size_t> order;
    if (m == 0) return order;
    order.reserve(m);
    std::vector<bool> played(m, false);
    std::size_t current = start;
    for (;;) {
        order.push_back(current);
        played[current] = true;
        if (order.size() == m) break;
        std::size_t next = m;
        for (std::size_t j = 0; j < m; ++j) {
            if (played[j]) continue;
            if (next == m || cost(current, j) < cost(current, next)) next = j;  // ties: lowest index
        }
        current = next;
    }
    return order;
}

std::vector<std::size_t> best_nearest_neighbour_order(const TransitionMatrix& cost) {
    std::vector<std::size_t> best;
    double best_cost = std::numeric_limits<double>::infinity();
    for (std::size_t start = 0; start < cost.size(); ++start) {
        std::vector<std::size_t> order = nearest_neighbour_order(cost, start);
        const double c = path_cost(cost, order);
        if (c < best_cost) {
            best_cost = c;
            best = std::move(order);
        }
    }
    return best;
}

std::size_t two_opt(const TransitionMatrix& cost, std::vector<std::size_t>& order) {
    const std::size_t m = order.size();
    std::size_t moves = 0;
    bool improved = true;
    while (improved) {
        improved = false;
        for (std::size_t i = 0; i + 1 < m; ++i) {
            for (std::size_t j = i + 1; j < m; ++j) {
                // Reversing order[i..j] keeps every edge inside the segment
                // and changes only the edges at its two ends.
                double delta = 0.0;
                if (i > 0) delta += cost(order[i - 1], order[j]) - cost(order[i - 1], order[i]);
                if (j + 1 < m) delta += cost(order[i], order[j + 1]) - cost(order[j], order[j + 1]);
                if (delta < -1e-12) {
                    std::reverse(order.begin() + static_cast<std::ptrdiff_t>(i),
                                 order.begin() + static_cast<std::ptrdiff_t>(j) + 1);
                    ++moves;
                    improved = true;
                }
            }
        }
    }
    return moves;
}

std::vector<std::size_t> optimal_order(const TransitionMatrix& cost) {
    const std::size_t m = cost.size();
    if (m > kMaxExactSongs) throw std::invalid_argument("optimal_order: too many songs");
    if (m <= 1) return std::vector<std::size_t>(m, 0);

    // best[mask][j]: cheapest path that visits exactly the songs in `mask` and ends at j.
    const std::size_t full = (std::size_t{1} << m) - 1;
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> best((full + 1) * m, inf);
    std::vector<std::size_t> prev((full + 1) * m, m);
    for (std::size_t j = 0; j < m; ++j) best[(std::size_t{1} << j) * m + j] = 0.0;

    for (std::size_t mask = 1; mask <= full; ++mask) {
        for (std::size_t j = 0; j < m; ++j) {
            const double here = best[mask * m + j];
            if (here == inf) continue;
            for (std::size_t k = 0; k < m; ++k) {
                if (mask & (std::size_t{1} << k)) continue;
                const std::size_t next = mask | (std::size_t{1} << k);
                const double c = here + cost(j, k);
                if (c < best[next * m + k]) {
                    best[next * m + k] = c;
                    prev[next * m + k] = j;
                }
            }
        }
    }

    std::size_t end = 0;
    for (std::size_t j = 1; j < m; ++j)
        if (best[full * m + j] < best[full * m + end]) end = j;

    std::vector<std::size_t> order;
    for (std::size_t mask = full, j = end; j != m;) {
        order.push_back(j);
        const std::size_t p = prev[mask * m + j];
        mask &= ~(std::size_t{1} << j);
        j = p;
    }
    std::reverse(order.begin(), order.end());
    return order;
}

}  // namespace dpo
