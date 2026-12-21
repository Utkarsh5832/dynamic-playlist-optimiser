#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "dpo/catalog.hpp"
#include "dpo/ordering.hpp"
#include "dpo/recommender.hpp"
#include "dpo/session.hpp"

namespace {

void print_usage() {
    std::cerr << "usage:\n"
              << "  dpo stats <songs.csv>\n"
              << "  dpo recommend <songs.csv> <track_id>[,<track_id>...] [k=10] [options]\n"
              << "  dpo batch <songs.csv> [k=10] [options]\n"
              << "      stdin:  query_id<TAB>id,id,...\n"
              << "      stdout: query_id<TAB>id,id,...\n"
              << "  dpo session <songs.csv> [length=20] [options]\n"
              << "      stdin:  query_id<TAB>seed,ids<TAB>liked,ids   (a played song is liked if its title is listed)\n"
              << "      stdout: query_id<TAB>played,ids<TAB>1,0,...    stderr: completion rate and latency\n"
              << "  dpo order <songs.csv> [--exact]\n"
              << "      stdin:  playlist_id<TAB>id,id,...\n"
              << "      stdout: playlist_id<TAB>songs<TAB>random<TAB>greedy<TAB>two_opt<TAB>optimal<TAB>greedy_us<TAB>two_opt_us\n"
              << "      (path costs; optimal only with --exact and at most 16 songs, else -)\n"
              << "options:\n"
              << "  --neighbours N        similarity = mean of top-N seed cosines; 0 = mean profile (default 20)\n"
              << "  --artist-weight W     bonus per share of seeds by the same artist (default 20)\n"
              << "  --no-dedupe           allow several versions of the same song\n"
              << "  --no-feedback         session ignores reactions\n"
              << "  --like-weight W       neighbour lift per like (default 0.5)\n"
              << "  --like-neighbours K   songs lifted per like (default 500)\n"
              << "  --skip-weight W       neighbour drop per skip (default 0)\n"
              << "  --rebuild             on a like, re-score all songs instead of updating incrementally\n"
              << "  --warm                fill the neighbour cache before timing (as a precomputed index would)\n";
}

int cmd_stats(const std::string& path) {
    const dpo::Catalog cat = dpo::Catalog::load_csv(path);
    std::cout << "rows read:      " << cat.rows_read() << "\n"
              << "rows skipped:   " << cat.rows_skipped() << "\n"
              << "unique tracks:  " << cat.size() << "\n"
              << "playlists:      " << cat.playlists().size() << "\n\n"
              << "feature scaling (1st..99th percentile):\n";
    for (std::size_t f = 0; f < dpo::kNumFeatures; ++f) {
        std::printf("  %-17s %12.4f .. %12.4f\n", dpo::kFeatureNames[f], cat.scaler().lo[f], cat.scaler().hi[f]);
    }
    return 0;
}

int cmd_recommend(const std::string& path, const std::string& seed_list, std::size_t k,
                  const dpo::RecommendOptions& options) {
    const dpo::Catalog cat = dpo::Catalog::load_csv(path);
    const dpo::Recommender recommender(cat, options);

    std::vector<std::size_t> seeds;
    std::stringstream ss(seed_list);
    std::string id;
    while (std::getline(ss, id, ',')) {
        if (const auto index = cat.find(id)) {
            seeds.push_back(*index);
        } else {
            std::cerr << "unknown track_id: " << id << "\n";
            return 1;
        }
    }

    std::cout << "seeds:\n";
    for (std::size_t i : seeds) std::cout << "  " << cat.at(i).name << " - " << cat.at(i).artist << "\n";

    std::cout << "\nrecommendations:\n";
    int rank = 1;
    for (const auto& r : recommender.recommend(seeds, k)) {
        const dpo::Song& s = cat.at(r.index);
        std::printf("%3d. %.3f  %s - %s\n", rank++, r.score, s.name.c_str(), s.artist.c_str());
    }
    return 0;
}

std::vector<std::string> split(const std::string& text, char sep) {
    std::vector<std::string> parts;
    std::stringstream ss(text);
    std::string part;
    while (std::getline(ss, part, sep))
        if (!part.empty()) parts.push_back(part);
    return parts;
}

// Answers one query per input line, loading the catalog once.
int cmd_batch(const std::string& path, std::size_t k, const dpo::RecommendOptions& options) {
    const dpo::Catalog cat = dpo::Catalog::load_csv(path);
    const dpo::Recommender recommender(cat, options);
    std::string line;
    while (std::getline(std::cin, line)) {
        const auto tab = line.find('\t');
        if (tab == std::string::npos) continue;
        const std::string query_id = line.substr(0, tab);

        std::vector<std::size_t> seeds;
        for (const auto& id : split(line.substr(tab + 1), ','))
            if (const auto index = cat.find(id)) seeds.push_back(*index);

        std::cout << query_id << '\t';
        const auto recs = recommender.recommend(seeds, k);
        for (std::size_t i = 0; i < recs.size(); ++i)
            std::cout << (i ? "," : "") << cat.at(recs[i].index).id;
        std::cout << '\n';
    }
    return 0;
}

// Replays one listening session per input line: the session plays `length`
// songs; each is liked if its title is in the listener's liked list.
int cmd_session(const std::string& path, std::size_t length, const dpo::RecommendOptions& options,
                const dpo::SessionOptions& session_options, std::size_t like_neighbours, bool warm) {
    const dpo::Catalog cat = dpo::Catalog::load_csv(path);
    const dpo::Recommender recommender(cat, options);
    dpo::NeighbourIndex neighbours(recommender, like_neighbours);
    std::vector<double> latency_us;  // react() + next() per reaction
    std::size_t likes = 0, played_total = 0;

    std::vector<std::string> lines;
    for (std::string line; std::getline(std::cin, line);) lines.push_back(line);

    // With `warm`, a first untimed pass fills the neighbour cache, as a
    // precomputed index would; results and latencies come from the second pass.
    for (int pass = warm ? 0 : 1; pass < 2; ++pass) {
        const bool record = pass == 1;
        for (const auto& line : lines) {
            const auto fields = split(line, '\t');
            if (fields.size() != 3) continue;
            std::vector<std::size_t> seeds;
            for (const auto& id : split(fields[1], ','))
                if (const auto index = cat.find(id)) seeds.push_back(*index);
            std::vector<bool> liked_title(cat.size(), false);
            for (const auto& id : split(fields[2], ','))
                if (const auto index = cat.find(id)) liked_title[cat.at(*index).title_id] = true;

            dpo::Session session(recommender, neighbours, seeds, session_options);
            std::string played, outcomes;
            std::size_t song = session.next();
            for (std::size_t step = 0; step < length && song != cat.size(); ++step) {
                const bool liked = liked_title[cat.at(song).title_id];
                played += (step ? "," : "") + cat.at(song).id;
                outcomes += std::string(step ? "," : "") + (liked ? "1" : "0");

                const auto start = std::chrono::steady_clock::now();
                session.react(song, liked);
                song = session.next();
                const std::chrono::duration<double, std::micro> took = std::chrono::steady_clock::now() - start;
                if (record) {
                    latency_us.push_back(took.count());
                    likes += liked;
                    ++played_total;
                }
            }
            if (record) std::cout << fields[0] << '\t' << played << '\t' << outcomes << '\n';
        }
    }

    if (!latency_us.empty()) {
        std::sort(latency_us.begin(), latency_us.end());
        auto pct = [&](double q) { return latency_us[static_cast<std::size_t>(q * static_cast<double>(latency_us.size() - 1))]; };
        std::fprintf(stderr, "reactions %zu  completion %.4f  latency_us p50 %.1f  p99 %.1f  max %.1f\n",
                     latency_us.size(), static_cast<double>(likes) / static_cast<double>(played_total), pct(0.5),
                     pct(0.99), latency_us.back());
    }
    return 0;
}

// Splits argv into positional arguments and options.
// Returns false on an unknown or incomplete option.
bool parse_args(int argc, char** argv, std::vector<std::string>& positional, dpo::RecommendOptions& options,
                dpo::SessionOptions& session_options, std::size_t& like_neighbours, bool& warm) {
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--warm") {
            warm = true;
        } else if (arg == "--rebuild") {
            session_options.rebuild = true;
        } else if (arg == "--no-feedback") {
            session_options.feedback = false;
        } else if (arg == "--like-weight" && i + 1 < argc) {
            session_options.like_weight = std::stod(argv[++i]);
        } else if (arg == "--like-neighbours" && i + 1 < argc) {
            like_neighbours = std::stoul(argv[++i]);
        } else if (arg == "--skip-weight" && i + 1 < argc) {
            session_options.skip_weight = std::stod(argv[++i]);
        } else if (arg == "--no-dedupe") {
            options.dedupe = false;
        } else if (arg == "--neighbours" && i + 1 < argc) {
            options.neighbours = std::stoul(argv[++i]);
        } else if (arg == "--artist-weight" && i + 1 < argc) {
            options.artist_weight = std::stod(argv[++i]);
        } else if (arg.rfind("--", 0) == 0) {
            return false;
        } else {
            positional.push_back(arg);
        }
    }
    return true;
}

}  // namespace

int cmd_order(const std::string& path, bool exact) {
    using clock = std::chrono::steady_clock;
    const dpo::Catalog cat = dpo::Catalog::load_csv(path);
    for (std::string line; std::getline(std::cin, line);) {
        if (line.empty()) continue;
        const auto fields = split(line, '\t');
        if (fields.size() < 2) throw std::runtime_error("order: expected playlist_id<TAB>ids");
        std::vector<std::size_t> songs;
        for (const auto& id : split(fields[1], ','))
            if (const auto index = cat.find(id)) songs.push_back(*index);
        const dpo::TransitionMatrix cost(cat, songs);

        const auto t0 = clock::now();
        std::vector<std::size_t> order = dpo::best_nearest_neighbour_order(cost);
        const auto t1 = clock::now();
        const double greedy = dpo::path_cost(cost, order);
        dpo::two_opt(cost, order);
        const auto t2 = clock::now();

        std::string optimal = "-";
        if (exact && songs.size() <= dpo::kMaxExactSongs)
            optimal = std::to_string(dpo::path_cost(cost, dpo::optimal_order(cost)));
        const auto us = [](auto d) { return std::chrono::duration<double, std::micro>(d).count(); };
        std::cout << fields[0] << '\t' << songs.size() << '\t' << dpo::random_order_cost(cost) << '\t' << greedy
                  << '\t' << dpo::path_cost(cost, order) << '\t' << optimal << '\t' << us(t1 - t0) << '\t'
                  << us(t2 - t1) << '\n';
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 2;
    }
    const std::string command = argv[1];
    try {
        if (command == "order" && (argc == 3 || (argc == 4 && std::string(argv[3]) == "--exact"))) {
            return cmd_order(argv[2], argc == 4);
        }
        std::vector<std::string> pos;
        dpo::RecommendOptions options;
        dpo::SessionOptions session_options;
        std::size_t like_neighbours = 500;
        bool warm = false;
        if (!parse_args(argc, argv, pos, options, session_options, like_neighbours, warm)) {
            print_usage();
            return 2;
        }
        if (command == "stats" && pos.size() == 1) return cmd_stats(pos[0]);
        if (command == "recommend" && (pos.size() == 2 || pos.size() == 3)) {
            const std::size_t k = pos.size() == 3 ? std::stoul(pos[2]) : 10;
            return cmd_recommend(pos[0], pos[1], k, options);
        }
        if (command == "batch" && (pos.size() == 1 || pos.size() == 2)) {
            const std::size_t k = pos.size() == 2 ? std::stoul(pos[1]) : 10;
            return cmd_batch(pos[0], k, options);
        }
        if (command == "session" && (pos.size() == 1 || pos.size() == 2)) {
            const std::size_t length = pos.size() == 2 ? std::stoul(pos[1]) : 20;
            return cmd_session(pos[0], length, options, session_options, like_neighbours, warm);
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    print_usage();
    return 2;
}
