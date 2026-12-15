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

## Evaluation

Each playlist with 20+ tracks acts as a user: 80% of its tracks are the seeds and 20% are held out. Playlists are split into validation (tuning) and test (reported once at the end) sets.

```bash
pip install -r requirements.txt
python eval/evaluate.py --split val
```

Validation results, k = 10, 219 users:

| Method | P@10 | R@10 | NDCG@10 | Hit@10 |
| --- | --- | --- | --- | --- |
| Random | 0.0000 | 0.0000 | 0.0000 | 0.000 |
| Popularity | 0.0059 | 0.0033 | 0.0055 | 0.023 |
| Content (cosine) | 0.0146 | 0.0100 | 0.0157 | 0.119 |
