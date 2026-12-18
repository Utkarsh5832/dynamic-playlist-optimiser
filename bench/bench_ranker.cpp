// Benchmarks Ranker implementations on a live-session workload: each event
// (a like or skip) changes the scores of `u` random items, then the top 10
// is read. After one untimed warm-up pass, each event is timed individually
// over `repeats` passes. Prints a CSV row per (ranker, u) with the mean,
// median (p50) and 99th percentile (p99) microseconds per event.
//
//   dpo_bench [n=28356] [events=2000]

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <numeric>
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

struct Stats {
    double mean_us, p50_us, p99_us;
};

Stats run(dpo::Ranker& ranker, const std::vector<double>& initial, const std::vector<Event>& events,
          std::size_t k, int repeats, std::size_t& checksum) {
    using clock = std::chrono::steady_clock;
    std::vector<double> latency;
    latency.reserve(events.size() * static_cast<std::size_t>(repeats));
    for (int r = -1; r < repeats; ++r) {  // r = -1 is the warm-up pass
        ranker.build(initial);
        for (const Event& e : events) {
            const auto start = clock::now();
            for (const auto& [item, s] : e.updates) ranker.update(item, s);
            checksum += ranker.top(k).front();  // keeps the work from being optimised away
            const std::chrono::duration<double, std::micro> took = clock::now() - start;
            if (r >= 0) latency.push_back(took.count());
        }
    }
    const double mean = std::accumulate(latency.begin(), latency.end(), 0.0) / static_cast<double>(latency.size());
    auto pct = [&](double q) {
        auto it = latency.begin() + static_cast<std::ptrdiff_t>(q * static_cast<double>(latency.size() - 1));
        std::nth_element(latency.begin(), it, latency.end());
        return *it;
    };
    return {mean, pct(0.50), pct(0.99)};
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
    rankers.push_back(std::make_unique<dpo::SplayRanker>());

    std::size_t checksum = 0;
    std::printf("ranker,n,updates_per_event,mean_us,p50_us,p99_us\n");
    for (std::size_t u : {1u, 10u, 100u, 1000u}) {
        const auto ev = make_events(n, events, u, 42);
        for (auto& r : rankers) {
            const Stats st = run(*r, initial, ev, k, 3, checksum);
            std::printf("%s,%zu,%zu,%.2f,%.2f,%.2f\n", r->name(), n, u, st.mean_us, st.p50_us, st.p99_us);
        }
    }
    std::fprintf(stderr, "checksum %zu\n", checksum);
    return 0;
}
