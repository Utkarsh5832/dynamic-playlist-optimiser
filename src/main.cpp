#include <cstdio>
#include <exception>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "dpo/catalog.hpp"
#include "dpo/recommender.hpp"

namespace {

void print_usage() {
    std::cerr << "usage:\n"
              << "  dpo stats <songs.csv>\n"
              << "  dpo recommend <songs.csv> <track_id>[,<track_id>...] [k=10] [options]\n"
              << "  dpo batch <songs.csv> [k=10] [options]\n"
              << "      stdin: query_id<TAB>id,id,...   stdout: query_id<TAB>id,id,...\n"
              << "options:\n"
              << "  --neighbours N      similarity = mean of top-N seed cosines; 0 = mean profile (default 20)\n"
              << "  --artist-weight W   bonus per share of seeds by the same artist (default 20)\n"
              << "  --no-dedupe         allow several versions of the same song\n";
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

// Splits argv into positional arguments and recommender options.
// Returns false on an unknown or incomplete option.
bool parse_args(int argc, char** argv, std::vector<std::string>& positional, dpo::RecommendOptions& options) {
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--no-dedupe") {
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

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 2;
    }
    const std::string command = argv[1];
    try {
        std::vector<std::string> pos;
        dpo::RecommendOptions options;
        if (!parse_args(argc, argv, pos, options)) {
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
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    print_usage();
    return 2;
}
