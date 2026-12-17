// Benchmarks Ranker implementations on a live-session workload: each event
// (a like or skip) changes the scores of `u` random items, then the top 10
// is read. Prints a CSV row per (ranker, u) with mean microseconds per event.
//
//   dpo_bench [n=28356] [events=2000]

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "dpo/ranker.hpp"

namespace {

struct Event {
    std::vector<std::pair<std::size_t, double>> updates;
};

std::vector<Event> make_events(std::size_t n, std::size_t events, std::size_t u, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::size_t> pick(0, n - 1);
    std::uniform_real_distribution<double> score(-1.0, 1.0);
    std::vector<Event> out(events);
    for (Event& e : out) {
        e.updates.reserve(u);
        for (std::size_t i = 0; i < u; ++i) e.updates.emplace_back(pick(rng), score(rng));
    }
    return out;
}

// Mean microseconds per event, best of `repeats` runs.
double run(dpo::Ranker& ranker, const std::vector<double>& initial, const std::vector<Event>& events,
           std::size_t k, int repeats, std::size_t& checksum) {
    double best = 1e300;
    for (int r = 0; r < repeats; ++r) {
        ranker.build(initial);
        const auto start = std::chrono::steady_clock::now();
        for (const Event& e : events) {
            for (const auto& [item, s] : e.updates) ranker.update(item, s);
            checksum += ranker.top(k).front();  // keeps the work from being optimised away
        }
        const std::chrono::duration<double, std::micro> took = std::chrono::steady_clock::now() - start;
        best = std::min(best, took.count() / static_cast<double>(events.size()));
    }
    return best;
}

}  // namespace

int main(int argc, char** argv) {
    const std::size_t n = argc > 1 ? std::stoul(argv[1]) : 28356;
    const std::size_t events = argc > 2 ? std::stoul(argv[2]) : 2000;
    const std::size_t k = 10;

    std::vector<double> initial(n);
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> score(-1.0, 1.0);
    for (double& s : initial) s = score(rng);

    std::vector<std::unique_ptr<dpo::Ranker>> rankers;
    rankers.push_back(std::make_unique<dpo::ResortRanker>());
    rankers.push_back(std::make_unique<dpo::SetRanker>());
    rankers.push_back(std::make_unique<dpo::IndexedHeapRanker>());

    std::size_t checksum = 0;
    std::printf("ranker,n,updates_per_event,us_per_event\n");
    for (std::size_t u : {1u, 10u, 100u, 1000u}) {
        const auto ev = make_events(n, events, u, 42);
        for (auto& r : rankers)
            std::printf("%s,%zu,%zu,%.2f\n", r->name(), n, u, run(*r, initial, ev, k, 3, checksum));
    }
    std::fprintf(stderr, "checksum %zu\n", checksum);
    return 0;
}
