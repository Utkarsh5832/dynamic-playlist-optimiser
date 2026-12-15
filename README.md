# Dynamic Playlist Optimiser

A C++17 music recommendation engine that ranks ~28k Spotify tracks for a listener, updates rankings as they like or skip songs, and orders the final playlist for smooth transitions. A Python harness measures quality against baselines.

Work in progress. Results will be added here as they are measured.

## Build

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build            # unit tests (GoogleTest)
./build/dpo stats data/spotify_songs.csv
./build/dpo recommend data/spotify_songs.csv 5sICkBXVmaCQk5aISGR3x1 10
```

## Data

```bash
./scripts/download_data.sh
```

Downloads `spotify_songs.csv` (TidyTuesday, 21 Jan 2020) into `data/` and verifies its checksum.
