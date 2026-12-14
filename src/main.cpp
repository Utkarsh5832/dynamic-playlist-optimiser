#include <cstdio>
#include <exception>
#include <iostream>
#include <string>

#include "dpo/catalog.hpp"

namespace {

void print_usage() {
    std::cerr << "usage: dpo stats <songs.csv>\n";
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

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 2;
    }
    const std::string command = argv[1];
    try {
        if (command == "stats" && argc == 3) return cmd_stats(argv[2]);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    print_usage();
    return 2;
}
