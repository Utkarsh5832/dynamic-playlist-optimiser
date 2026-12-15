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
              << "  dpo recommend <songs.csv> <track_id>[,<track_id>...] [k=10]\n"
              << "  dpo batch <songs.csv> [k=10]   (stdin: query_id<TAB>id,id,...  stdout: query_id<TAB>id,id,...)\n";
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

int cmd_recommend(const std::string& path, const std::string& seed_list, std::size_t k) {
    const dpo::Catalog cat = dpo::Catalog::load_csv(path);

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
    for (const auto& r : dpo::recommend(cat, seeds, k)) {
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
int cmd_batch(const std::string& path, std::size_t k) {
    const dpo::Catalog cat = dpo::Catalog::load_csv(path);
    std::string line;
    while (std::getline(std::cin, line)) {
        const auto tab = line.find('\t');
        if (tab == std::string::npos) continue;
        const std::string query_id = line.substr(0, tab);

        std::vector<std::size_t> seeds;
        for (const auto& id : split(line.substr(tab + 1), ','))
            if (const auto index = cat.find(id)) seeds.push_back(*index);

        std::cout << query_id << '\t';
        const auto recs = dpo::recommend(cat, seeds, k);
        for (std::size_t i = 0; i < recs.size(); ++i)
            std::cout << (i ? "," : "") << cat.at(recs[i].index).id;
        std::cout << '\n';
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 2;
    }
    const std::string command = argv[1];
    try {
        if (command == "stats" && argc == 3) return cmd_stats(argv[2]);
        if (command == "recommend" && (argc == 4 || argc == 5)) {
            const std::size_t k = argc == 5 ? std::stoul(argv[4]) : 10;
            return cmd_recommend(argv[2], argv[3], k);
        }
        if (command == "batch" && (argc == 3 || argc == 4)) {
            const std::size_t k = argc == 4 ? std::stoul(argv[3]) : 10;
            return cmd_batch(argv[2], k);
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    print_usage();
    return 2;
}
